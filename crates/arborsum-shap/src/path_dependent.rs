//! Algorithm 1: 100% division-by-`z_k`-free exact Path-Dependent TreeSHAP (`O(T * L * D^2)`).
//!
//! Resolves `M7-Trap-SHAP-01` (repeated-feature hot-path `UNWIND + EXTEND` with immutable
//! per-depth stack frames) and `M7-Trap-SHAP-02` (unscaled polynomial formulation eliminating
//! all divisions by `zero_fraction` `z_k` in both `EXTEND` and leaf `UNWIND_SUM`).

use arborsum_core::kernels::dot;
use arborsum_core::kernels::shap_simd::{
    pd_accumulate_unwound_leaf_scalar, pd_accumulate_unwound_leaf_vec, pd_fused_leaf_weights,
    pd_poly_extend_cold, pd_poly_extend_hot, pd_poly_unwind_single, resolve_shap_backend,
};
use arborsum_core::{
    ArborError, KernelBackend, MAX_OBLIVIOUS_DEPTH, ObliviousSplit, Result, TreeNode,
};

use crate::routing::{
    BetaWeightTable, CompiledShapTree, CompiledTreeKind, RowHandle, eval_node_goes_left_finite,
    eval_numerical_node_goes_left_finite, eval_oblivious_levels_goes_left,
};

/// Maximum tree depth eligible for zero-allocation stack single-row Path-Dependent scratch.
pub(crate) const PD_STACK_MAX_DEPTH: usize = 16;

/// Maximum tree depth handled by the stack-resident in-place recursive Path-Dependent fast path
/// (with two-leaf parent fusion and `u64` active/hot bitmasks).
const PD_FAST_MAX_DEPTH: usize = 32;

/// Maximum per-tree distinct feature count handled by the `u64`-bitmask Path-Dependent fast path.
const PD_FAST_MAX_LOCAL_FEATS: usize = 64;

const PD_FLAG_DEFAULT_LEFT: u8 = 1 << 0;
const PD_FLAG_STRICT_LT: u8 = 1 << 1;
const PD_FLAG_LEFT_Z_ZERO: u8 = 1 << 2;
const PD_FLAG_RIGHT_Z_ZERO: u8 = 1 << 3;
const PD_FLAG_TWO_LEAF: u8 = 1 << 4;

/// Pre-flattened cache-compact internal node (`56` bytes, <= 1 cache line) for pure-numerical,
/// bounded-magnitude (`|leaf| <= 1e150`, `max_depth <= 32`) scalar `FlatTree` Path-Dependent
/// TreeSHAP.
///
/// Bundles split metadata, both child cover ratios, inline child leaf values, compact child
/// indices (`u32::MAX` for leaves), and static ancestor repeat slot `rep_slot` (`u8::MAX` if
/// first appearance of `feature` on the root-to-node path, else exact slot `k < m`), reducing
/// every internal node visit to ONE contiguous array index with zero `active_mask`, zero
/// `feat_pos`, zero per-tree `x_local`/`phi_local` zeroing, and zero finiteness checks.
#[derive(Clone, Copy, Debug)]
pub(crate) struct PdHotNode {
    threshold: f64,
    r_child: [f64; 2],
    leaf_val: [f64; 2],
    child: [u32; 2],
    feature: u32,
    rep_slot: u8,
    flags: u8,
}

impl PdHotNode {
    #[inline(always)]
    fn eval_goes_left(&self, raw_val: f64) -> bool {
        let cmp = if (self.flags & PD_FLAG_STRICT_LT) != 0 {
            raw_val < self.threshold
        } else {
            raw_val <= self.threshold
        };
        cmp | (((self.flags & PD_FLAG_DEFAULT_LEFT) != 0) & raw_val.is_nan())
    }
}

/// Pre-flattened Path-Dependent fast-path metadata stored on [`CompiledShapTree`].
#[derive(Clone, Debug, Default)]
pub(crate) struct FastPdTree {
    pub nodes: Vec<PdHotNode>,
    pub has_rep: bool,
    pub oblivious_bounded: bool,
}

/// Builds pre-flattened [`PdHotNode`]s for a pure-numerical, bounded-magnitude scalar `FlatTree`
/// (`max_depth in 1..=32`). Returns an empty [`FastPdTree`] if ineligible so callers fall back
/// cleanly to the general categorical / extreme-magnitude / deep walker.
#[allow(clippy::too_many_arguments)]
pub(crate) fn build_fast_pd_tree(
    nodes: &[TreeNode],
    internal_id: &[u32],
    r_left: &[f64],
    r_right: &[f64],
    local_feat: &[u32],
    num_local_feats: usize,
    max_depth: usize,
    leaf_dim: usize,
) -> FastPdTree {
    if leaf_dim != 1 || max_depth == 0 || max_depth > PD_FAST_MAX_DEPTH || nodes.is_empty() {
        return FastPdTree::default();
    }
    if nodes[0].is_leaf() || internal_id.len() != nodes.len() {
        return FastPdTree::default();
    }
    let eligible = nodes.iter().all(|n| {
        if n.is_leaf() {
            let v = n.leaf_value();
            v.is_finite() && v.abs() <= 1e150
        } else {
            !n.is_categorical() && !n.is_zero_as_missing()
        }
    });
    if !eligible {
        return FastPdTree::default();
    }

    let num_internal = nodes.iter().filter(|n| !n.is_leaf()).count();
    let mut out = vec![
        PdHotNode {
            threshold: 0.0,
            r_child: [0.0; 2],
            leaf_val: [0.0; 2],
            child: [u32::MAX; 2],
            feature: 0,
            rep_slot: u8::MAX,
            flags: 0,
        };
        num_internal
    ];

    // Static DFS to assign exact root-to-node `rep_slot` (slot index `k < m` when `lf` already
    // appeared as an ancestor, else `u8::MAX`).
    let mut slot_by_lf = vec![u8::MAX; num_local_feats.max(1)];
    let mut has_rep = false;
    // Stack entries: (node_idx, m_depth, prev_slot, stage)
    let mut stack: Vec<(usize, u8, u8, u8)> = Vec::with_capacity(max_depth + 1);
    stack.push((0, 0, u8::MAX, 0));

    while let Some((node_idx, m, prev_slot, stage)) = stack.last_mut() {
        let idx = *node_idx;
        let node = &nodes[idx];
        let lf = local_feat[idx] as usize;
        match *stage {
            0 => {
                let cur_m = *m;
                let existing = slot_by_lf[lf];
                *prev_slot = existing;
                if existing != u8::MAX {
                    has_rep = true;
                } else {
                    slot_by_lf[lf] = cur_m;
                }

                let id = internal_id[idx] as usize;
                let lc = node.left_child as usize;
                let rc = node.right_child() as usize;
                let lc_node = &nodes[lc];
                let rc_node = &nodes[rc];
                let (left_child, left_val) = if lc_node.is_leaf() {
                    (u32::MAX, lc_node.leaf_value())
                } else {
                    (internal_id[lc], 0.0)
                };
                let (right_child, right_val) = if rc_node.is_leaf() {
                    (u32::MAX, rc_node.leaf_value())
                } else {
                    (internal_id[rc], 0.0)
                };

                let mut flags = 0u8;
                if node.default_left() {
                    flags |= PD_FLAG_DEFAULT_LEFT;
                }
                if node.is_strict_lt() {
                    flags |= PD_FLAG_STRICT_LT;
                }
                if r_left[idx] == 0.0 {
                    flags |= PD_FLAG_LEFT_Z_ZERO;
                }
                if r_right[idx] == 0.0 {
                    flags |= PD_FLAG_RIGHT_Z_ZERO;
                }
                if left_child == u32::MAX && right_child == u32::MAX {
                    flags |= PD_FLAG_TWO_LEAF;
                }

                out[id] = PdHotNode {
                    threshold: node.threshold(),
                    r_child: [r_left[idx], r_right[idx]],
                    leaf_val: [left_val, right_val],
                    child: [left_child, right_child],
                    feature: node.feature,
                    rep_slot: existing,
                    flags,
                };

                *stage = 1;
                let next_m = if existing == u8::MAX {
                    cur_m + 1
                } else {
                    cur_m
                };
                if !lc_node.is_leaf() {
                    stack.push((lc, next_m, u8::MAX, 0));
                }
            }
            1 => {
                let cur_m = *m;
                let existing = *prev_slot;
                *stage = 2;
                let rc = node.right_child() as usize;
                if !nodes[rc].is_leaf() {
                    let next_m = if existing == u8::MAX {
                        cur_m + 1
                    } else {
                        cur_m
                    };
                    stack.push((rc, next_m, u8::MAX, 0));
                }
            }
            _ => {
                if *prev_slot == u8::MAX {
                    slot_by_lf[lf] = u8::MAX;
                }
                stack.pop();
            }
        }
    }

    FastPdTree {
        nodes: out,
        has_rep,
        oblivious_bounded: false,
    }
}

#[cold]
#[inline(never)]
fn dot_cold(a: &[f64], b: &[f64]) -> Result<f64> {
    dot(a, b)
}

#[inline(always)]
fn dot_small_finite(
    w: &[f64],
    c: &[f64],
    len: usize,
    err_slot: &mut Option<ArborError>,
) -> Option<f64> {
    let w = &w[..len];
    let c = &c[..len];
    let mut sum = 0.0_f64;
    for i in 0..len {
        sum += w[i] * c[i];
    }
    if sum.is_finite() {
        Some(sum)
    } else {
        match dot_cold(w, c) {
            Ok(v) => Some(v),
            Err(e) => {
                *err_slot = Some(e);
                None
            }
        }
    }
}

/// Iterative DFS stack entry for [`eval_tree_path_dependent`].
#[derive(Clone, Copy, Debug)]
pub(crate) struct PdStackEntry {
    node: u32,
    go_left: bool,
    stage: u8,
}

impl PdStackEntry {
    pub(crate) const EMPTY: Self = Self {
        node: 0,
        go_left: false,
        stage: 0,
    };
}

/// Borrowed slice workspace for zero-allocation Path-Dependent TreeSHAP (stack- or heap-backed).
pub(crate) struct PdScratchRef<'a> {
    pub coeff_stride: usize,
    pub feat_stride: usize,
    pub coeffs: &'a mut [f64],
    pub feats: &'a mut [u32],
    pub z_vals: &'a mut [f64],
    pub o_vals: &'a mut [bool],
    pub m_lens: &'a mut [usize],
    pub q_tmp: &'a mut [f64],
    pub stack: &'a mut [PdStackEntry],
}

/// Pre-allocated per-thread scratch buffers for zero-allocation Path-Dependent TreeSHAP.
#[derive(Clone, Debug)]
pub(crate) struct PathDependentScratch {
    max_depth: usize,
    coeff_stride: usize,
    feat_stride: usize,
    coeffs: Vec<f64>,
    feats: Vec<u32>,
    z_vals: Vec<f64>,
    o_vals: Vec<bool>,
    m_lens: Vec<usize>,
    q_tmp: Vec<f64>,
    stack: Vec<PdStackEntry>,
}

impl PathDependentScratch {
    /// Allocates reusable scratch sized for trees of maximum depth `<= max_depth`.
    pub(crate) fn new(max_depth: usize) -> Self {
        let frames = max_depth + 1;
        let coeff_stride = max_depth + 1;
        let feat_stride = max_depth.max(1);
        Self {
            max_depth,
            coeff_stride,
            feat_stride,
            coeffs: vec![0.0_f64; frames * coeff_stride],
            feats: vec![0u32; frames * feat_stride],
            z_vals: vec![0.0_f64; frames * feat_stride],
            o_vals: vec![false; frames * feat_stride],
            m_lens: vec![0usize; frames],
            q_tmp: vec![0.0_f64; frames],
            stack: vec![PdStackEntry::EMPTY; frames],
        }
    }

    #[inline]
    pub(crate) const fn max_depth(&self) -> usize {
        self.max_depth
    }

    #[inline]
    pub(crate) fn as_ref_mut(&mut self) -> PdScratchRef<'_> {
        PdScratchRef {
            coeff_stride: self.coeff_stride,
            feat_stride: self.feat_stride,
            coeffs: &mut self.coeffs,
            feats: &mut self.feats,
            z_vals: &mut self.z_vals,
            o_vals: &mut self.o_vals,
            m_lens: &mut self.m_lens,
            q_tmp: &mut self.q_tmp,
            stack: &mut self.stack,
        }
    }
}

/// Extends immutable parent frame `parent_depth` into `parent_depth + 1` along edge
/// `(feat, z_e, o_e)`. Returns `false` if the child branch has zero weight across all coalitions
/// (`!o_new && z_new == 0.0`) and should be pruned.
#[inline]
fn extend_child(
    scratch: &mut PdScratchRef<'_>,
    parent_depth: usize,
    feat: u32,
    z_e: f64,
    o_e: bool,
) -> bool {
    let cs = scratch.coeff_stride;
    let fs = scratch.feat_stride;
    let pd_c = parent_depth * cs;
    let cd_c = (parent_depth + 1) * cs;
    let pd_f = parent_depth * fs;
    let cd_f = (parent_depth + 1) * fs;
    let m = scratch.m_lens[parent_depth];

    // Check if `feat` is already active along the current root-to-node path (`M7-Trap-SHAP-01`).
    let mut found_idx = None;
    for k in 0..m {
        if scratch.feats[pd_f + k] == feat {
            found_idx = Some(k);
            break;
        }
    }

    match found_idx {
        None => {
            // Case A: new distinct feature on path.
            if !o_e && z_e == 0.0 {
                return false;
            }
            for k in 0..m {
                scratch.feats[cd_f + k] = scratch.feats[pd_f + k];
                scratch.z_vals[cd_f + k] = scratch.z_vals[pd_f + k];
                scratch.o_vals[cd_f + k] = scratch.o_vals[pd_f + k];
            }
            scratch.feats[cd_f + m] = feat;
            scratch.z_vals[cd_f + m] = z_e;
            scratch.o_vals[cd_f + m] = o_e;
            scratch.m_lens[parent_depth + 1] = m + 1;

            if o_e {
                scratch.coeffs[cd_c] = z_e * scratch.coeffs[pd_c];
                for i in 1..=m {
                    scratch.coeffs[cd_c + i] =
                        z_e * scratch.coeffs[pd_c + i] + scratch.coeffs[pd_c + i - 1];
                }
                scratch.coeffs[cd_c + m + 1] = scratch.coeffs[pd_c + m];
            } else {
                for i in 0..=m {
                    scratch.coeffs[cd_c + i] = z_e * scratch.coeffs[pd_c + i];
                }
                scratch.coeffs[cd_c + m + 1] = 0.0;
            }
            true
        }
        Some(k) => {
            // Case B: repeated feature on path (`M7-Trap-SHAP-01`, division-by-`z_k`-free).
            let z_old = scratch.z_vals[pd_f + k];
            let o_old = scratch.o_vals[pd_f + k];
            let z_new = z_old * z_e;
            let o_new = o_old && o_e;
            if !o_new && z_new == 0.0 {
                return false;
            }

            for j in 0..m {
                scratch.feats[cd_f + j] = scratch.feats[pd_f + j];
                scratch.z_vals[cd_f + j] = scratch.z_vals[pd_f + j];
                scratch.o_vals[cd_f + j] = scratch.o_vals[pd_f + j];
            }
            scratch.z_vals[cd_f + k] = z_new;
            scratch.o_vals[cd_f + k] = o_new;
            scratch.m_lens[parent_depth + 1] = m;

            if !o_old {
                // `Q_new(x, y) = z_e * Q_old(x, y)` identically (zero division by `z_old`).
                for i in 0..=m {
                    scratch.coeffs[cd_c + i] = z_e * scratch.coeffs[pd_c + i];
                }
            } else {
                // Unwind `(z_old * x + y)` via strictly contractive downward recurrence
                // (`|z_old| <= 1`, zero division).
                scratch.q_tmp[m - 1] = scratch.coeffs[pd_c + m];
                for i in (0..m - 1).rev() {
                    scratch.q_tmp[i] = scratch.coeffs[pd_c + i + 1] - z_old * scratch.q_tmp[i + 1];
                }
                // Re-extend `q_tmp[0..m]` by `(z_new * x + o_new * y)`.
                if o_new {
                    scratch.coeffs[cd_c] = z_new * scratch.q_tmp[0];
                    for i in 1..m {
                        scratch.coeffs[cd_c + i] = z_new * scratch.q_tmp[i] + scratch.q_tmp[i - 1];
                    }
                    scratch.coeffs[cd_c + m] = scratch.q_tmp[m - 1];
                } else {
                    for i in 0..m {
                        scratch.coeffs[cd_c + i] = z_new * scratch.q_tmp[i];
                    }
                    scratch.coeffs[cd_c + m] = 0.0;
                }
            }
            true
        }
    }
}

/// Accumulates exact leaf Shapley contributions into `phi` without dividing by `z_k`
/// (`M7-Trap-SHAP-02`).
#[inline]
fn accumulate_leaf(
    scratch: &PdScratchRef<'_>,
    depth: usize,
    v_leaf: f64,
    beta_weights: &BetaWeightTable,
    phi: &mut [f64],
) -> Result<()> {
    let m = scratch.m_lens[depth];
    if m == 0 {
        return Ok(());
    }
    let cs = scratch.coeff_stride;
    let fs = scratch.feat_stride;
    let c = &scratch.coeffs[depth * cs..depth * cs + m + 1];
    let feats = &scratch.feats[depth * fs..depth * fs + m];
    let z_vals = &scratch.z_vals[depth * fs..depth * fs + m];
    let o_vals = &scratch.o_vals[depth * fs..depth * fs + m];
    let w_row = beta_weights.row(m);

    // Precompute shared cold-feature sum `S_cold = -v_leaf * sum_{i=0}^{m-1} W_m(i) * c_i`
    // only if at least one active path feature has `o_k == false`.
    let has_cold = o_vals.iter().any(|&o| !o);
    let s_cold = if has_cold {
        let mut err_slot = None;
        let Some(d) = dot_small_finite(w_row, c, m, &mut err_slot) else {
            return Err(err_slot.unwrap_or(ArborError::InvalidData {
                context: "eval_tree_path_dependent",
                reason: "internal error: missing dot failure payload".to_string(),
            }));
        };
        -v_leaf * d
    } else {
        0.0
    };

    for k in 0..m {
        let feat = feats[k] as usize;
        if !o_vals[k] {
            phi[feat] += s_cold;
        } else {
            let z_k = z_vals[k];
            let mut q = c[m];
            let mut acc = w_row[m - 1] * q;
            for i in (0..m - 1).rev() {
                q = c[i + 1] - z_k * q;
                acc += w_row[i] * q;
            }
            phi[feat] += v_leaf * (1.0 - z_k) * acc;
        }
    }
    Ok(())
}

/// Accumulates exact multi-output (`K >= 2`) leaf Shapley contributions into `out_row`
/// (`out_row[k * out_stride + feat]`) via a single scalar polynomial unwind + outer-product FMA.
#[inline]
fn accumulate_leaf_vector(
    scratch: &PdScratchRef<'_>,
    depth: usize,
    v_leaf: &[f64],
    out_stride: usize,
    beta_weights: &BetaWeightTable,
    out_row: &mut [f64],
) -> Result<()> {
    let m = scratch.m_lens[depth];
    if m == 0 {
        return Ok(());
    }
    let cs = scratch.coeff_stride;
    let fs = scratch.feat_stride;
    let c = &scratch.coeffs[depth * cs..depth * cs + m + 1];
    let feats = &scratch.feats[depth * fs..depth * fs + m];
    let z_vals = &scratch.z_vals[depth * fs..depth * fs + m];
    let o_vals = &scratch.o_vals[depth * fs..depth * fs + m];
    let w_row = beta_weights.row(m);

    let has_cold = o_vals.iter().any(|&o| !o);
    let u_cold = if has_cold {
        let mut err_slot = None;
        let Some(d) = dot_small_finite(w_row, c, m, &mut err_slot) else {
            return Err(err_slot.unwrap_or(ArborError::InvalidData {
                context: "eval_tree_path_dependent_vec",
                reason: "internal error: missing dot failure payload".to_string(),
            }));
        };
        -d
    } else {
        0.0
    };

    for r in 0..m {
        let feat = feats[r] as usize;
        let u_r = if !o_vals[r] {
            u_cold
        } else {
            let z_r = z_vals[r];
            let mut q = c[m];
            let mut acc = w_row[m - 1] * q;
            for i in (0..m - 1).rev() {
                q = c[i + 1] - z_r * q;
                acc += w_row[i] * q;
            }
            (1.0 - z_r) * acc
        };
        for (k, &vk) in v_leaf.iter().enumerate() {
            out_row[k * out_stride + feat] += vk * u_r;
        }
    }
    Ok(())
}

/// Stack-resident state for the pre-flattened pure-numerical [`PdHotNode`] Path-Dependent
/// TreeSHAP walker (`max_depth < CAP`, bounded finite leaves `|v| <= 1e150`, zero `x_local` /
/// `phi_local` / `feat_pos` zeroing, zero `active_mask`, zero finiteness checks).
struct PdHotState<'a, const CAP: usize, R: RowHandle> {
    nodes: &'a [PdHotNode],
    beta_weights: &'a BetaWeightTable,
    row: R,
    phi: &'a mut [f64],
    path_feat: [u32; CAP],
    path_z: [f64; CAP],
    backend: KernelBackend,
}

/// Multi-feature SIMD downward polynomial unwind writing directly to `st.phi[path_feat[k]]`.
#[inline(always)]
fn accumulate_unwound_hot<const CAP: usize, R: RowHandle>(
    st: &mut PdHotState<'_, CAP, R>,
    m: usize,
    hot_mask: u64,
    s_cold: f64,
    scale: f64,
    w_vec: &[f64],
    coeffs: &[f64; CAP],
) {
    pd_accumulate_unwound_leaf_scalar(
        m,
        hot_mask,
        s_cold,
        scale,
        &st.path_feat,
        &st.path_z,
        w_vec,
        coeffs,
        st.phi,
        st.backend,
    );
}

#[inline(always)]
fn accumulate_leaf_hot<const CAP: usize, R: RowHandle>(
    st: &mut PdHotState<'_, CAP, R>,
    m: usize,
    hot_mask: u64,
    coeffs: &[f64; CAP],
    v_leaf: f64,
) {
    if m == 0 || v_leaf == 0.0 {
        return;
    }
    let w_row = st.beta_weights.row(m);
    let all_hot_mask = (1u64 << m) - 1;
    let s_cold = if hot_mask != all_hot_mask {
        -v_leaf * dot_small_inline(w_row, coeffs, m)
    } else {
        0.0
    };
    accumulate_unwound_hot(st, m, hot_mask, s_cold, v_leaf, w_row, coeffs);
}

/// Out-of-line repeated-feature handler (`n.rep_slot != u8::MAX`) that unwinds `(z_old * x + y)`
/// ONCE and reuses `q_tmp` across both hot and cold children.
#[inline(never)]
fn walk_pd_hot_repeated<const CAP: usize, R: RowHandle>(
    st: &mut PdHotState<'_, CAP, R>,
    n: &PdHotNode,
    hot_dir: usize,
    cold_dir: usize,
    m: usize,
    hot_mask: u64,
    coeffs: &[f64; CAP],
) {
    let k = n.rep_slot as usize;
    let z_old = st.path_z[k];
    let o_old = ((hot_mask >> k) & 1) != 0;
    let hot_child = n.child[hot_dir];
    let cold_child = n.child[cold_dir];
    let z_hot = n.r_child[hot_dir];
    let z_cold = n.r_child[cold_dir];

    if !o_old {
        let z_new_hot = z_old * z_hot;
        if z_new_hot != 0.0 {
            let mut c_child = [0.0_f64; CAP];
            for i in 0..=m {
                c_child[i] = z_hot * coeffs[i];
            }
            st.path_z[k] = z_new_hot;
            if hot_child == u32::MAX {
                accumulate_leaf_hot(st, m, hot_mask, &c_child, n.leaf_val[hot_dir]);
            } else {
                walk_pd_hot::<CAP, true, R>(st, hot_child as usize, m, hot_mask, &c_child);
            }
        }
        let z_new_cold = z_old * z_cold;
        if z_new_cold != 0.0 {
            let mut c_child = [0.0_f64; CAP];
            for i in 0..=m {
                c_child[i] = z_cold * coeffs[i];
            }
            st.path_z[k] = z_new_cold;
            if cold_child == u32::MAX {
                accumulate_leaf_hot(st, m, hot_mask, &c_child, n.leaf_val[cold_dir]);
            } else {
                walk_pd_hot::<CAP, true, R>(st, cold_child as usize, m, hot_mask, &c_child);
            }
        }
        st.path_z[k] = z_old;
        return;
    }

    // Unwind `(z_old * x + y)` ONCE and reuse `q_tmp[0..m]` for both hot and cold children.
    let mut q_tmp = [0.0_f64; CAP];
    pd_poly_unwind_single(coeffs, m, z_old, &mut q_tmp, st.backend);

    // Hot child: `o_new = true`, `z_new = z_old * z_hot`.
    let z_new_hot = z_old * z_hot;
    let mut c_hot = [0.0_f64; CAP];
    pd_poly_extend_hot(&q_tmp, m - 1, z_new_hot, &mut c_hot, st.backend);
    st.path_z[k] = z_new_hot;
    if hot_child == u32::MAX {
        accumulate_leaf_hot(st, m, hot_mask, &c_hot, n.leaf_val[hot_dir]);
    } else {
        walk_pd_hot::<CAP, true, R>(st, hot_child as usize, m, hot_mask, &c_hot);
    }

    // Cold child: `o_new = false`, `z_new = z_old * z_cold`.
    let z_new_cold = z_old * z_cold;
    if z_new_cold != 0.0 {
        let mut c_cold = [0.0_f64; CAP];
        pd_poly_extend_cold(&q_tmp, m - 1, z_new_cold, &mut c_cold, st.backend);
        let next_hot = hot_mask & !(1u64 << k);
        st.path_z[k] = z_new_cold;
        if cold_child == u32::MAX {
            accumulate_leaf_hot(st, m, next_hot, &c_cold, n.leaf_val[cold_dir]);
        } else {
            walk_pd_hot::<CAP, true, R>(st, cold_child as usize, m, next_hot, &c_cold);
        }
    }

    st.path_z[k] = z_old;
}

/// Pre-flattened branchless recursive Path-Dependent DFS on [`PdHotNode`]s:
/// - Single array index `st.nodes[id]` per internal node with inline leaf values.
/// - Branchless `hot_dir`/`cold_dir` with specialized `o_e == true` / `o_e == false` edges.
/// - Algebraic leaf fusion for two-leaf parents, hot-leaf children, AND cold-leaf children
///   (no leaf child ever extends a polynomial to degree `m + 1`).
fn walk_pd_hot<const CAP: usize, const HAS_REP: bool, R: RowHandle>(
    st: &mut PdHotState<'_, CAP, R>,
    id: usize,
    m: usize,
    hot_mask: u64,
    coeffs: &[f64; CAP],
) {
    let n = &st.nodes[id];
    let val = st.row.feature_f64(n.feature as usize);
    let hot_dir = usize::from(!n.eval_goes_left(val));
    let cold_dir = hot_dir ^ 1;

    if HAS_REP && n.rep_slot != u8::MAX {
        walk_pd_hot_repeated::<CAP, R>(st, n, hot_dir, cold_dir, m, hot_mask, coeffs);
        return;
    }

    let hot_child = n.child[hot_dir];
    let cold_child = n.child[cold_dir];
    let z_hot = n.r_child[hot_dir];
    let z_cold = n.r_child[cold_dir];
    let cold_z_zero = ((n.flags >> (2 + cold_dir)) & 1) != 0;

    // Case 1: Both children are leaves (Two-Leaf Parent Fusion, valid even when `z_cold == 0.0`).
    if (n.flags & PD_FLAG_TWO_LEAF) != 0 {
        let v_hot = n.leaf_val[hot_dir];
        let v_cold = n.leaf_val[cold_dir];
        let m_next = m + 1;
        let w_next = st.beta_weights.row(m_next);
        let all_hot_mask = (1u64 << m) - 1;
        let has_cold = hot_mask != all_hot_mask;

        if m == 0 {
            st.phi[n.feature as usize] += (v_hot * (1.0 - z_hot) - v_cold * z_cold) * coeffs[0];
            return;
        }

        let a = v_hot * z_hot + v_cold * z_cold;
        let b = v_hot;
        if hot_mask == 0 {
            let mut d_u = 0.0_f64;
            let mut d_shift = 0.0_f64;
            for i in 0..m {
                let ci = coeffs[i];
                d_u += w_next[i] * ci;
                d_shift += w_next[i + 1] * ci;
            }
            d_u += w_next[m] * coeffs[m];
            st.phi[n.feature as usize] += (v_hot * (1.0 - z_hot) - v_cold * z_cold) * d_u;
            let s_cold_fused = -(a * d_u + b * d_shift);
            for k in 0..m {
                st.phi[st.path_feat[k] as usize] += s_cold_fused;
            }
            return;
        }
        let mut w_eff = [0.0_f64; CAP];
        let (d_u, d_shift) =
            pd_fused_leaf_weights(w_next, coeffs, m, a, b, has_cold, &mut w_eff, st.backend);
        st.phi[n.feature as usize] += (v_hot * (1.0 - z_hot) - v_cold * z_cold) * d_u;

        let s_cold_fused = if has_cold {
            -(a * d_u + b * d_shift)
        } else {
            0.0
        };
        accumulate_unwound_hot(st, m, hot_mask, s_cold_fused, 1.0, &w_eff[..m], coeffs);
        return;
    }

    // Case 2: Hot child is a leaf, cold child is internal — accumulate hot leaf on degree-`m`.
    if hot_child == u32::MAX {
        let v_hot = n.leaf_val[hot_dir];
        if v_hot != 0.0 {
            if m == 0 {
                st.phi[n.feature as usize] += v_hot * (1.0 - z_hot) * coeffs[0];
            } else {
                let m_next = m + 1;
                let w_next = st.beta_weights.row(m_next);
                let a = v_hot * z_hot;
                let b = v_hot;
                if hot_mask == 0 {
                    let mut d_u = 0.0_f64;
                    let mut d_shift = 0.0_f64;
                    for i in 0..m {
                        let ci = coeffs[i];
                        d_u += w_next[i] * ci;
                        d_shift += w_next[i + 1] * ci;
                    }
                    d_u += w_next[m] * coeffs[m];
                    st.phi[n.feature as usize] += v_hot * (1.0 - z_hot) * d_u;
                    let s_cold_hot = -(a * d_u + b * d_shift);
                    for k in 0..m {
                        st.phi[st.path_feat[k] as usize] += s_cold_hot;
                    }
                } else {
                    let all_hot_mask = (1u64 << m) - 1;
                    let has_cold = hot_mask != all_hot_mask;
                    let mut w_eff = [0.0_f64; CAP];
                    let (d_u, d_shift) = pd_fused_leaf_weights(
                        w_next, coeffs, m, a, b, has_cold, &mut w_eff, st.backend,
                    );
                    st.phi[n.feature as usize] += v_hot * (1.0 - z_hot) * d_u;
                    let s_cold_hot = if has_cold {
                        -(a * d_u + b * d_shift)
                    } else {
                        0.0
                    };
                    accumulate_unwound_hot(st, m, hot_mask, s_cold_hot, 1.0, &w_eff[..m], coeffs);
                }
            }
        }
        if !cold_z_zero {
            let mut c_cold = [0.0_f64; CAP];
            pd_poly_extend_cold(coeffs, m, z_cold, &mut c_cold, st.backend);
            st.path_feat[m] = n.feature;
            st.path_z[m] = z_cold;
            walk_pd_hot::<CAP, HAS_REP, R>(st, cold_child as usize, m + 1, hot_mask, &c_cold);
        }
        return;
    }

    // Case 3: Cold child is a leaf, hot child is internal — accumulate cold leaf on degree-`m`.
    if cold_child == u32::MAX {
        if !cold_z_zero {
            let v_cold = n.leaf_val[cold_dir];
            if v_cold != 0.0 {
                let vz = v_cold * z_cold;
                let m_next = m + 1;
                let w_next = st.beta_weights.row(m_next);
                let s_cold = -vz * dot_small_inline(w_next, coeffs, m_next);
                st.phi[n.feature as usize] += s_cold;
                if m > 0 {
                    accumulate_unwound_hot(st, m, hot_mask, s_cold, vz, &w_next[..m], coeffs);
                }
            }
        }
        let mut c_hot = [0.0_f64; CAP];
        pd_poly_extend_hot(coeffs, m, z_hot, &mut c_hot, st.backend);
        st.path_feat[m] = n.feature;
        st.path_z[m] = z_hot;
        walk_pd_hot::<CAP, HAS_REP, R>(
            st,
            hot_child as usize,
            m + 1,
            hot_mask | (1u64 << m),
            &c_hot,
        );
        return;
    }

    // Case 4: Both children are internal.
    let mut c_hot = [0.0_f64; CAP];
    pd_poly_extend_hot(coeffs, m, z_hot, &mut c_hot, st.backend);
    st.path_feat[m] = n.feature;
    st.path_z[m] = z_hot;
    walk_pd_hot::<CAP, HAS_REP, R>(
        st,
        hot_child as usize,
        m + 1,
        hot_mask | (1u64 << m),
        &c_hot,
    );

    if !cold_z_zero {
        let mut c_cold = [0.0_f64; CAP];
        pd_poly_extend_cold(coeffs, m, z_cold, &mut c_cold, st.backend);
        st.path_z[m] = z_cold;
        walk_pd_hot::<CAP, HAS_REP, R>(st, cold_child as usize, m + 1, hot_mask, &c_cold);
    }
}

#[inline]
fn eval_tree_pd_hot_cap<const CAP: usize, R: RowHandle>(
    nodes: &[PdHotNode],
    has_rep: bool,
    row: R,
    beta_weights: &BetaWeightTable,
    phi: &mut [f64],
) {
    let mut st = PdHotState::<CAP, R> {
        nodes,
        beta_weights,
        row,
        phi,
        path_feat: [0u32; CAP],
        path_z: [0.0_f64; CAP],
        backend: if CAP <= 9 {
            KernelBackend::Scalar
        } else {
            resolve_shap_backend(KernelBackend::Auto)
        },
    };
    let mut root_coeffs = [0.0_f64; CAP];
    root_coeffs[0] = 1.0;
    if has_rep {
        walk_pd_hot::<CAP, true, R>(&mut st, 0, 0, 0, &root_coeffs);
    } else {
        walk_pd_hot::<CAP, false, R>(&mut st, 0, 0, 0, &root_coeffs);
    }
}

#[inline]
fn eval_tree_pd_hot<R: RowHandle>(
    tree: &CompiledShapTree,
    row: R,
    beta_weights: &BetaWeightTable,
    phi: &mut [f64],
) {
    let nodes = &tree.fast_pd.nodes;
    let has_rep = tree.fast_pd.has_rep;
    match tree.max_depth {
        0..=8 => eval_tree_pd_hot_cap::<9, R>(nodes, has_rep, row, beta_weights, phi),
        9..=16 => eval_tree_pd_hot_cap::<17, R>(nodes, has_rep, row, beta_weights, phi),
        _ => eval_tree_pd_hot_cap::<33, R>(nodes, has_rep, row, beta_weights, phi),
    }
}

/// Stack-resident state for fast scalar [`ObliviousTree`] Path-Dependent TreeSHAP with hoisted
/// level routing and penultimate-level two-leaf parent fusion.
struct ObliviousPdFastState<'a, const CAP: usize> {
    depth: usize,
    num_internal: usize,
    r_left: &'a [f64],
    r_right: &'a [f64],
    leaf_values: &'a [f64],
    beta_weights: &'a BetaWeightTable,
    level_go_left: [bool; MAX_OBLIVIOUS_DEPTH],
    level_feat: [u32; MAX_OBLIVIOUS_DEPTH],
    level_rep_slot: [u8; MAX_OBLIVIOUS_DEPTH],
    phi: &'a mut [f64],
    path_feat: [u32; CAP],
    path_z: [f64; CAP],
    backend: KernelBackend,
}

#[inline(always)]
fn accumulate_unwound_oblivious<const CAP: usize>(
    st: &mut ObliviousPdFastState<'_, CAP>,
    m: usize,
    hot_mask: u64,
    s_cold: f64,
    scale: f64,
    w_vec: &[f64],
    coeffs: &[f64; CAP],
) {
    pd_accumulate_unwound_leaf_scalar(
        m,
        hot_mask,
        s_cold,
        scale,
        &st.path_feat,
        &st.path_z,
        w_vec,
        coeffs,
        st.phi,
        st.backend,
    );
}

#[inline(always)]
fn accumulate_leaf_oblivious<const CAP: usize>(
    st: &mut ObliviousPdFastState<'_, CAP>,
    m: usize,
    hot_mask: u64,
    coeffs: &[f64; CAP],
    v_leaf: f64,
) {
    if m == 0 || v_leaf == 0.0 {
        return;
    }
    let w_row = st.beta_weights.row(m);
    let all_hot_mask = (1u64 << m) - 1;
    let s_cold = if hot_mask != all_hot_mask {
        -v_leaf * dot_small_inline(w_row, coeffs, m)
    } else {
        0.0
    };
    accumulate_unwound_oblivious(st, m, hot_mask, s_cold, v_leaf, w_row, coeffs);
}

fn walk_oblivious_pd_fast<const CAP: usize>(
    st: &mut ObliviousPdFastState<'_, CAP>,
    node_idx: usize,
    level: usize,
    m: usize,
    hot_mask: u64,
    coeffs: &[f64; CAP],
) {
    let go_left = st.level_go_left[level];
    let feat = st.level_feat[level];
    let rep_slot = st.level_rep_slot[level];
    let left_idx = 2 * node_idx + 1;
    let right_idx = 2 * node_idx + 2;
    let (hot_idx, cold_idx, z_hot, z_cold) = if go_left {
        (
            left_idx,
            right_idx,
            st.r_left[node_idx],
            st.r_right[node_idx],
        )
    } else {
        (
            right_idx,
            left_idx,
            st.r_right[node_idx],
            st.r_left[node_idx],
        )
    };
    let is_penultimate = level + 1 == st.depth;

    if rep_slot == u8::MAX {
        if is_penultimate {
            let v_hot = st.leaf_values[hot_idx - st.num_internal];
            let v_cold = st.leaf_values[cold_idx - st.num_internal];
            let m_next = m + 1;
            let w_next = st.beta_weights.row(m_next);
            if m == 0 {
                st.phi[feat as usize] += (v_hot * (1.0 - z_hot) - v_cold * z_cold) * coeffs[0];
                return;
            }
            let all_hot_mask = (1u64 << m) - 1;
            let has_cold = hot_mask != all_hot_mask;
            let a = v_hot * z_hot + v_cold * z_cold;
            let b = v_hot;
            if hot_mask == 0 {
                let mut d_u = 0.0_f64;
                let mut d_shift = 0.0_f64;
                for i in 0..m {
                    let ci = coeffs[i];
                    d_u += w_next[i] * ci;
                    d_shift += w_next[i + 1] * ci;
                }
                d_u += w_next[m] * coeffs[m];
                st.phi[feat as usize] += (v_hot * (1.0 - z_hot) - v_cold * z_cold) * d_u;
                let s_cold_fused = -(a * d_u + b * d_shift);
                for k in 0..m {
                    st.phi[st.path_feat[k] as usize] += s_cold_fused;
                }
                return;
            }
            let mut w_eff = [0.0_f64; CAP];
            let (d_u, d_shift) =
                pd_fused_leaf_weights(w_next, coeffs, m, a, b, has_cold, &mut w_eff, st.backend);
            st.phi[feat as usize] += (v_hot * (1.0 - z_hot) - v_cold * z_cold) * d_u;
            let s_cold_fused = if has_cold {
                -(a * d_u + b * d_shift)
            } else {
                0.0
            };
            accumulate_unwound_oblivious(st, m, hot_mask, s_cold_fused, 1.0, &w_eff[..m], coeffs);
            return;
        }

        let mut c_hot = [0.0_f64; CAP];
        pd_poly_extend_hot(coeffs, m, z_hot, &mut c_hot, st.backend);
        st.path_feat[m] = feat;
        st.path_z[m] = z_hot;
        walk_oblivious_pd_fast::<CAP>(
            st,
            hot_idx,
            level + 1,
            m + 1,
            hot_mask | (1u64 << m),
            &c_hot,
        );

        if z_cold != 0.0 {
            let mut c_cold = [0.0_f64; CAP];
            pd_poly_extend_cold(coeffs, m, z_cold, &mut c_cold, st.backend);
            st.path_z[m] = z_cold;
            walk_oblivious_pd_fast::<CAP>(st, cold_idx, level + 1, m + 1, hot_mask, &c_cold);
        }
        return;
    }

    // Repeated feature at `level` (slot `k = rep_slot`).
    let k = rep_slot as usize;
    let z_old = st.path_z[k];
    let o_old = ((hot_mask >> k) & 1) != 0;

    if !o_old {
        let z_new_hot = z_old * z_hot;
        if z_new_hot != 0.0 {
            let mut c_child = [0.0_f64; CAP];
            for i in 0..=m {
                c_child[i] = z_hot * coeffs[i];
            }
            st.path_z[k] = z_new_hot;
            if is_penultimate {
                accumulate_leaf_oblivious(
                    st,
                    m,
                    hot_mask,
                    &c_child,
                    st.leaf_values[hot_idx - st.num_internal],
                );
            } else {
                walk_oblivious_pd_fast::<CAP>(st, hot_idx, level + 1, m, hot_mask, &c_child);
            }
        }
        let z_new_cold = z_old * z_cold;
        if z_new_cold != 0.0 {
            let mut c_child = [0.0_f64; CAP];
            for i in 0..=m {
                c_child[i] = z_cold * coeffs[i];
            }
            st.path_z[k] = z_new_cold;
            if is_penultimate {
                accumulate_leaf_oblivious(
                    st,
                    m,
                    hot_mask,
                    &c_child,
                    st.leaf_values[cold_idx - st.num_internal],
                );
            } else {
                walk_oblivious_pd_fast::<CAP>(st, cold_idx, level + 1, m, hot_mask, &c_child);
            }
        }
        st.path_z[k] = z_old;
        return;
    }

    let mut q_tmp = [0.0_f64; CAP];
    pd_poly_unwind_single(coeffs, m, z_old, &mut q_tmp, st.backend);

    let z_new_hot = z_old * z_hot;
    let mut c_hot = [0.0_f64; CAP];
    pd_poly_extend_hot(&q_tmp, m - 1, z_new_hot, &mut c_hot, st.backend);
    st.path_z[k] = z_new_hot;
    if is_penultimate {
        accumulate_leaf_oblivious(
            st,
            m,
            hot_mask,
            &c_hot,
            st.leaf_values[hot_idx - st.num_internal],
        );
    } else {
        walk_oblivious_pd_fast::<CAP>(st, hot_idx, level + 1, m, hot_mask, &c_hot);
    }

    let z_new_cold = z_old * z_cold;
    if z_new_cold != 0.0 {
        let mut c_cold = [0.0_f64; CAP];
        pd_poly_extend_cold(&q_tmp, m - 1, z_new_cold, &mut c_cold, st.backend);
        let next_hot = hot_mask & !(1u64 << k);
        st.path_z[k] = z_new_cold;
        if is_penultimate {
            accumulate_leaf_oblivious(
                st,
                m,
                next_hot,
                &c_cold,
                st.leaf_values[cold_idx - st.num_internal],
            );
        } else {
            walk_oblivious_pd_fast::<CAP>(st, cold_idx, level + 1, m, next_hot, &c_cold);
        }
    }
    st.path_z[k] = z_old;
}

/// Maximum vector-leaf dimensionality handled by the stack-resident penultimate-fused
/// [`ObliviousTree`] Path-Dependent fast path (`16 * 16 = 256` `f64`s = 2 KiB, zero heap allocs).
const OBLIVIOUS_PD_VEC_STACK_MAX_DIM: usize = 16;

struct ObliviousPdVecState<'a, const CAP: usize> {
    depth: usize,
    num_internal: usize,
    k_dim: usize,
    r_left: &'a [f64],
    r_right: &'a [f64],
    leaf_values: &'a [f64],
    beta_weights: &'a BetaWeightTable,
    level_go_left: [bool; MAX_OBLIVIOUS_DEPTH],
    level_lf: [u32; MAX_OBLIVIOUS_DEPTH],
    level_rep_slot: [u8; MAX_OBLIVIOUS_DEPTH],
    phi_local: &'a mut [f64],
    path_lf: [u32; CAP],
    path_z: [f64; CAP],
    backend: KernelBackend,
}

#[inline(always)]
fn accumulate_leaf_oblivious_vec<const CAP: usize>(
    st: &mut ObliviousPdVecState<'_, CAP>,
    m: usize,
    hot_mask: u64,
    coeffs: &[f64; CAP],
    leaf_id: usize,
) {
    if m == 0 {
        return;
    }
    let k_dim = st.k_dim;
    let v_leaf = &st.leaf_values[leaf_id * k_dim..(leaf_id + 1) * k_dim];
    let w_row = st.beta_weights.row(m);
    let all_hot_mask = (1u64 << m) - 1;
    let u_cold = if hot_mask != all_hot_mask {
        -dot_small_inline(w_row, coeffs, m)
    } else {
        0.0
    };
    pd_accumulate_unwound_leaf_vec(
        m,
        hot_mask,
        u_cold,
        &st.path_lf,
        &st.path_z,
        w_row,
        coeffs,
        v_leaf,
        k_dim,
        st.phi_local,
        st.backend,
    );
}

fn walk_oblivious_pd_vec_fast<const CAP: usize>(
    st: &mut ObliviousPdVecState<'_, CAP>,
    node_idx: usize,
    level: usize,
    m: usize,
    hot_mask: u64,
    coeffs: &[f64; CAP],
) {
    let go_left = st.level_go_left[level];
    let lf = st.level_lf[level];
    let rep_slot = st.level_rep_slot[level];
    let left_idx = 2 * node_idx + 1;
    let right_idx = 2 * node_idx + 2;
    let (hot_idx, cold_idx, z_hot, z_cold) = if go_left {
        (
            left_idx,
            right_idx,
            st.r_left[node_idx],
            st.r_right[node_idx],
        )
    } else {
        (
            right_idx,
            left_idx,
            st.r_right[node_idx],
            st.r_left[node_idx],
        )
    };
    let is_penultimate = level + 1 == st.depth;
    let k_dim = st.k_dim;

    if rep_slot == u8::MAX {
        if is_penultimate {
            let v_hot = &st.leaf_values
                [(hot_idx - st.num_internal) * k_dim..(hot_idx - st.num_internal + 1) * k_dim];
            let v_cold = &st.leaf_values
                [(cold_idx - st.num_internal) * k_dim..(cold_idx - st.num_internal + 1) * k_dim];
            let m_next = m + 1;
            let w_next = st.beta_weights.row(m_next);
            let all_hot_mask = (1u64 << m) - 1;
            let has_cold = hot_mask != all_hot_mask;

            let mut d_u = 0.0_f64;
            let mut d_shift = 0.0_f64;
            if has_cold {
                for i in 0..m {
                    let ci = coeffs[i];
                    d_u += w_next[i] * ci;
                    d_shift += w_next[i + 1] * ci;
                }
                d_u += w_next[m] * coeffs[m];
            } else {
                d_u = dot_small_inline(w_next, coeffs, m_next);
            }

            let cur_base = (lf as usize) * k_dim;
            let s_hot_cur = (1.0 - z_hot) * d_u;
            let s_cold_cur = -z_cold * d_u;
            for k in 0..k_dim {
                st.phi_local[cur_base + k] += s_hot_cur * v_hot[k] + s_cold_cur * v_cold[k];
            }

            if m > 0 {
                // Cold ancestors (`!hot_mask`): reuse `(d_u, d_shift)`.
                if has_cold {
                    let u_hot_c = -(z_hot * d_u + d_shift);
                    let u_cold_c = -z_cold * d_u;
                    let mut cmask = (!hot_mask) & all_hot_mask;
                    while cmask != 0 {
                        let slot = cmask.trailing_zeros() as usize;
                        cmask &= cmask - 1;
                        let base = (st.path_lf[slot] as usize) * k_dim;
                        for k in 0..k_dim {
                            st.phi_local[base + k] += u_hot_c * v_hot[k] + u_cold_c * v_cold[k];
                        }
                    }
                }

                // Hot ancestors (`hot_mask`): fuse both hot & cold leaf weights in ONE unwind pass!
                if hot_mask != 0 {
                    let mut w_hot = [0.0_f64; CAP];
                    for i in 0..m {
                        w_hot[i] = z_hot * w_next[i] + w_next[i + 1];
                    }
                    pd_accumulate_unwound_leaf_vec(
                        m,
                        hot_mask,
                        0.0,
                        &st.path_lf,
                        &st.path_z,
                        &w_hot[..m],
                        coeffs,
                        v_hot,
                        k_dim,
                        st.phi_local,
                        st.backend,
                    );
                    if z_cold != 0.0 {
                        let mut w_cold = [0.0_f64; CAP];
                        for i in 0..m {
                            w_cold[i] = z_cold * w_next[i];
                        }
                        pd_accumulate_unwound_leaf_vec(
                            m,
                            hot_mask,
                            0.0,
                            &st.path_lf,
                            &st.path_z,
                            &w_cold[..m],
                            coeffs,
                            v_cold,
                            k_dim,
                            st.phi_local,
                            st.backend,
                        );
                    }
                }
            }
            return;
        }

        let mut c_hot = [0.0_f64; CAP];
        pd_poly_extend_hot(coeffs, m, z_hot, &mut c_hot, st.backend);
        st.path_lf[m] = lf;
        st.path_z[m] = z_hot;
        walk_oblivious_pd_vec_fast::<CAP>(
            st,
            hot_idx,
            level + 1,
            m + 1,
            hot_mask | (1u64 << m),
            &c_hot,
        );

        if z_cold != 0.0 {
            let mut c_cold = [0.0_f64; CAP];
            pd_poly_extend_cold(coeffs, m, z_cold, &mut c_cold, st.backend);
            st.path_z[m] = z_cold;
            walk_oblivious_pd_vec_fast::<CAP>(st, cold_idx, level + 1, m + 1, hot_mask, &c_cold);
        }
        return;
    }

    // Repeated feature at `level` (slot `k = rep_slot`).
    let k = rep_slot as usize;
    let z_old = st.path_z[k];
    let o_old = ((hot_mask >> k) & 1) != 0;

    if !o_old {
        let z_new_hot = z_old * z_hot;
        if z_new_hot != 0.0 {
            let mut c_child = [0.0_f64; CAP];
            for i in 0..=m {
                c_child[i] = z_hot * coeffs[i];
            }
            st.path_z[k] = z_new_hot;
            if is_penultimate {
                accumulate_leaf_oblivious_vec(st, m, hot_mask, &c_child, hot_idx - st.num_internal);
            } else {
                walk_oblivious_pd_vec_fast::<CAP>(st, hot_idx, level + 1, m, hot_mask, &c_child);
            }
        }
        let z_new_cold = z_old * z_cold;
        if z_new_cold != 0.0 {
            let mut c_child = [0.0_f64; CAP];
            for i in 0..=m {
                c_child[i] = z_cold * coeffs[i];
            }
            st.path_z[k] = z_new_cold;
            if is_penultimate {
                accumulate_leaf_oblivious_vec(
                    st,
                    m,
                    hot_mask,
                    &c_child,
                    cold_idx - st.num_internal,
                );
            } else {
                walk_oblivious_pd_vec_fast::<CAP>(st, cold_idx, level + 1, m, hot_mask, &c_child);
            }
        }
        st.path_z[k] = z_old;
        return;
    }

    let mut q_tmp = [0.0_f64; CAP];
    pd_poly_unwind_single(coeffs, m, z_old, &mut q_tmp, st.backend);

    let z_new_hot = z_old * z_hot;
    let mut c_hot = [0.0_f64; CAP];
    pd_poly_extend_hot(&q_tmp, m - 1, z_new_hot, &mut c_hot, st.backend);
    st.path_z[k] = z_new_hot;
    if is_penultimate {
        accumulate_leaf_oblivious_vec(st, m, hot_mask, &c_hot, hot_idx - st.num_internal);
    } else {
        walk_oblivious_pd_vec_fast::<CAP>(st, hot_idx, level + 1, m, hot_mask, &c_hot);
    }

    let z_new_cold = z_old * z_cold;
    if z_new_cold != 0.0 {
        let mut c_cold = [0.0_f64; CAP];
        pd_poly_extend_cold(&q_tmp, m - 1, z_new_cold, &mut c_cold, st.backend);
        let next_hot = hot_mask & !(1u64 << k);
        st.path_z[k] = z_new_cold;
        if is_penultimate {
            accumulate_leaf_oblivious_vec(st, m, next_hot, &c_cold, cold_idx - st.num_internal);
        } else {
            walk_oblivious_pd_vec_fast::<CAP>(st, cold_idx, level + 1, m, next_hot, &c_cold);
        }
    }
    st.path_z[k] = z_old;
}

#[allow(clippy::too_many_arguments)]
fn eval_oblivious_pd_vec_fast_cap<const CAP: usize, R: RowHandle>(
    tree_depth: usize,
    splits: &[ObliviousSplit],
    level_local_feat: &[u32],
    local_to_global: &[u32],
    leaf_values: &[f64],
    k_dim: usize,
    cat_bitsets: &[u64],
    r_left: &[f64],
    r_right: &[f64],
    row: R,
    beta_weights: &BetaWeightTable,
    out_stride: usize,
    out_row: &mut [f64],
) -> Result<bool> {
    let mut level_go_left = [false; MAX_OBLIVIOUS_DEPTH];
    eval_oblivious_levels_goes_left(splits, cat_bitsets, row, &mut level_go_left)?;

    let mut level_lf = [0u32; MAX_OBLIVIOUS_DEPTH];
    let mut level_rep_slot = [u8::MAX; MAX_OBLIVIOUS_DEPTH];
    let mut seen_lf = [u32::MAX; MAX_OBLIVIOUS_DEPTH];
    let mut seen_len = 0usize;
    for (lvl, &lf) in level_local_feat.iter().enumerate().take(tree_depth) {
        level_lf[lvl] = lf;
        let mut found = u8::MAX;
        for (slot, &sf) in seen_lf.iter().enumerate().take(seen_len) {
            if sf == lf {
                found = slot as u8;
                break;
            }
        }
        if found == u8::MAX {
            seen_lf[seen_len] = lf;
            seen_len += 1;
        }
        level_rep_slot[lvl] = found;
    }

    let u_t = local_to_global.len();
    let total_local = u_t * k_dim;
    let mut phi_local = [0.0_f64; MAX_OBLIVIOUS_DEPTH * OBLIVIOUS_PD_VEC_STACK_MAX_DIM];
    {
        let mut st = ObliviousPdVecState::<CAP> {
            depth: tree_depth,
            num_internal: (1usize << tree_depth) - 1,
            k_dim,
            r_left,
            r_right,
            leaf_values,
            beta_weights,
            level_go_left,
            level_lf,
            level_rep_slot,
            phi_local: &mut phi_local[..total_local],
            path_lf: [0u32; CAP],
            path_z: [0.0_f64; CAP],
            backend: resolve_shap_backend(KernelBackend::Auto),
        };
        let mut root_coeffs = [0.0_f64; CAP];
        root_coeffs[0] = 1.0;
        walk_oblivious_pd_vec_fast::<CAP>(&mut st, 0, 0, 0, 0, &root_coeffs);
    }

    if !phi_local[..total_local].iter().all(|v| v.is_finite()) {
        return Ok(false);
    }
    for (lf, &gf_u32) in local_to_global.iter().enumerate() {
        let gf = gf_u32 as usize;
        let base = lf * k_dim;
        for k in 0..k_dim {
            out_row[k * out_stride + gf] += phi_local[base + k];
        }
    }
    Ok(true)
}

#[allow(clippy::too_many_arguments)]
fn eval_oblivious_pd_vec_fast<R: RowHandle>(
    tree_depth: usize,
    splits: &[ObliviousSplit],
    level_local_feat: &[u32],
    local_to_global: &[u32],
    leaf_values: &[f64],
    k_dim: usize,
    cat_bitsets: &[u64],
    r_left: &[f64],
    r_right: &[f64],
    row: R,
    beta_weights: &BetaWeightTable,
    out_stride: usize,
    out_row: &mut [f64],
) -> Result<bool> {
    if tree_depth <= 8 {
        eval_oblivious_pd_vec_fast_cap::<9, R>(
            tree_depth,
            splits,
            level_local_feat,
            local_to_global,
            leaf_values,
            k_dim,
            cat_bitsets,
            r_left,
            r_right,
            row,
            beta_weights,
            out_stride,
            out_row,
        )
    } else {
        eval_oblivious_pd_vec_fast_cap::<17, R>(
            tree_depth,
            splits,
            level_local_feat,
            local_to_global,
            leaf_values,
            k_dim,
            cat_bitsets,
            r_left,
            r_right,
            row,
            beta_weights,
            out_stride,
            out_row,
        )
    }
}

#[allow(clippy::too_many_arguments)]
fn eval_oblivious_pd_fast_cap<const CAP: usize, R: RowHandle>(
    tree_depth: usize,
    splits: &[ObliviousSplit],
    leaf_values: &[f64],
    cat_bitsets: &[u64],
    r_left: &[f64],
    r_right: &[f64],
    row: R,
    beta_weights: &BetaWeightTable,
    phi: &mut [f64],
) -> Result<()> {
    let mut level_go_left = [false; MAX_OBLIVIOUS_DEPTH];
    eval_oblivious_levels_goes_left(splits, cat_bitsets, row, &mut level_go_left)?;

    let mut level_feat = [0u32; MAX_OBLIVIOUS_DEPTH];
    let mut level_rep_slot = [u8::MAX; MAX_OBLIVIOUS_DEPTH];
    let mut seen_feats = [0u32; MAX_OBLIVIOUS_DEPTH];
    let mut seen_len = 0usize;
    for (lvl, split) in splits.iter().enumerate() {
        let f = split.feature;
        level_feat[lvl] = f;
        let mut found = u8::MAX;
        for (slot, &sf) in seen_feats.iter().enumerate().take(seen_len) {
            if sf == f {
                found = slot as u8;
                break;
            }
        }
        if found == u8::MAX {
            seen_feats[seen_len] = f;
            seen_len += 1;
        }
        level_rep_slot[lvl] = found;
    }

    let mut st = ObliviousPdFastState::<CAP> {
        depth: tree_depth,
        num_internal: (1usize << tree_depth) - 1,
        r_left,
        r_right,
        leaf_values,
        beta_weights,
        level_go_left,
        level_feat,
        level_rep_slot,
        phi,
        path_feat: [0u32; CAP],
        path_z: [0.0_f64; CAP],
        backend: if CAP <= 9 {
            KernelBackend::Scalar
        } else {
            resolve_shap_backend(KernelBackend::Auto)
        },
    };
    let mut root_coeffs = [0.0_f64; CAP];
    root_coeffs[0] = 1.0;
    walk_oblivious_pd_fast::<CAP>(&mut st, 0, 0, 0, 0, &root_coeffs);
    Ok(())
}

/// Static identity slot index table `0..33` enabling one-pass coalesced unwound leaf deltas
/// into a stack buffer `[f64; CAP]` before fanning `+=` across `r in m_dir` (`0`-ULP exact).
const PD_SLOT_IDX: [u32; 33] = [
    0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16, 17, 18, 19, 20, 21, 22, 23, 24, 25,
    26, 27, 28, 29, 30, 31, 32,
];

/// Stack-resident state for 8-row coalesced `group_mask: u8` pre-flattened [`PdHotNode`]
/// Path-Dependent TreeSHAP (`0`-ULP exact vs 8× [`eval_tree_pd_hot`]).
struct PdHotBatch8State<'a, 'b, 'c, const CAP: usize, R: RowHandle> {
    nodes: &'a [PdHotNode],
    beta_weights: &'a BetaWeightTable,
    rows: [R; 8],
    phi_outs: &'b mut [&'c mut [f64]; 8],
    path_feat: [u32; CAP],
    path_z: [f64; CAP],
    backend: KernelBackend,
}

#[allow(clippy::too_many_arguments)]
#[inline(always)]
fn accumulate_unwound_hot_batch8<const CAP: usize, R: RowHandle>(
    st: &mut PdHotBatch8State<'_, '_, '_, CAP, R>,
    m_dir: u8,
    m: usize,
    hot_mask: u64,
    s_cold: f64,
    scale: f64,
    w_vec: &[f64],
    coeffs: &[f64; CAP],
) {
    if (m_dir & (m_dir - 1)) == 0 {
        let r = m_dir.trailing_zeros() as usize;
        pd_accumulate_unwound_leaf_scalar(
            m,
            hot_mask,
            s_cold,
            scale,
            &st.path_feat,
            &st.path_z,
            w_vec,
            coeffs,
            st.phi_outs[r],
            st.backend,
        );
        return;
    }
    // `-0.0` is the exact IEEE-754 additive identity (`-0.0 + x == x` for all `x` including `±0.0`).
    let mut delta_slot = [-0.0_f64; CAP];
    pd_accumulate_unwound_leaf_scalar(
        m,
        hot_mask,
        s_cold,
        scale,
        &PD_SLOT_IDX[..m],
        &st.path_z,
        w_vec,
        coeffs,
        &mut delta_slot,
        st.backend,
    );
    let mut mm = m_dir;
    while mm != 0 {
        let r = mm.trailing_zeros() as usize;
        mm &= mm - 1;
        let phi_r = &mut st.phi_outs[r];
        for k in 0..m {
            phi_r[st.path_feat[k] as usize] += delta_slot[k];
        }
    }
}

#[inline(always)]
fn accumulate_leaf_hot_batch8<const CAP: usize, R: RowHandle>(
    st: &mut PdHotBatch8State<'_, '_, '_, CAP, R>,
    m_dir: u8,
    m: usize,
    hot_mask: u64,
    coeffs: &[f64; CAP],
    v_leaf: f64,
) {
    if m == 0 || v_leaf == 0.0 {
        return;
    }
    let w_row = st.beta_weights.row(m);
    let all_hot_mask = (1u64 << m) - 1;
    let s_cold = if hot_mask != all_hot_mask {
        -v_leaf * dot_small_inline(w_row, coeffs, m)
    } else {
        0.0
    };
    accumulate_unwound_hot_batch8(st, m_dir, m, hot_mask, s_cold, v_leaf, w_row, coeffs);
}

#[inline(never)]
#[allow(clippy::too_many_arguments)]
fn walk_pd_hot_batch8_repeated<const CAP: usize, R: RowHandle>(
    st: &mut PdHotBatch8State<'_, '_, '_, CAP, R>,
    n: &PdHotNode,
    hot_dir: usize,
    cold_dir: usize,
    m_dir: u8,
    m: usize,
    hot_mask: u64,
    coeffs: &[f64; CAP],
) {
    let k = n.rep_slot as usize;
    let z_old = st.path_z[k];
    let o_old = ((hot_mask >> k) & 1) != 0;
    let hot_child = n.child[hot_dir];
    let cold_child = n.child[cold_dir];
    let z_hot = n.r_child[hot_dir];
    let z_cold = n.r_child[cold_dir];

    if !o_old {
        let z_new_hot = z_old * z_hot;
        if z_new_hot != 0.0 {
            let mut c_child = [0.0_f64; CAP];
            for i in 0..=m {
                c_child[i] = z_hot * coeffs[i];
            }
            st.path_z[k] = z_new_hot;
            if hot_child == u32::MAX {
                accumulate_leaf_hot_batch8(st, m_dir, m, hot_mask, &c_child, n.leaf_val[hot_dir]);
            } else {
                walk_pd_hot_batch8::<CAP, true, R>(
                    st,
                    hot_child as usize,
                    m_dir,
                    m,
                    hot_mask,
                    &c_child,
                );
            }
        }
        let z_new_cold = z_old * z_cold;
        if z_new_cold != 0.0 {
            let mut c_child = [0.0_f64; CAP];
            for i in 0..=m {
                c_child[i] = z_cold * coeffs[i];
            }
            st.path_z[k] = z_new_cold;
            if cold_child == u32::MAX {
                accumulate_leaf_hot_batch8(st, m_dir, m, hot_mask, &c_child, n.leaf_val[cold_dir]);
            } else {
                walk_pd_hot_batch8::<CAP, true, R>(
                    st,
                    cold_child as usize,
                    m_dir,
                    m,
                    hot_mask,
                    &c_child,
                );
            }
        }
        st.path_z[k] = z_old;
        return;
    }

    let mut q_tmp = [0.0_f64; CAP];
    pd_poly_unwind_single(coeffs, m, z_old, &mut q_tmp, st.backend);

    let z_new_hot = z_old * z_hot;
    let mut c_hot = [0.0_f64; CAP];
    pd_poly_extend_hot(&q_tmp, m - 1, z_new_hot, &mut c_hot, st.backend);
    st.path_z[k] = z_new_hot;
    if hot_child == u32::MAX {
        accumulate_leaf_hot_batch8(st, m_dir, m, hot_mask, &c_hot, n.leaf_val[hot_dir]);
    } else {
        walk_pd_hot_batch8::<CAP, true, R>(st, hot_child as usize, m_dir, m, hot_mask, &c_hot);
    }

    let z_new_cold = z_old * z_cold;
    if z_new_cold != 0.0 {
        let mut c_cold = [0.0_f64; CAP];
        pd_poly_extend_cold(&q_tmp, m - 1, z_new_cold, &mut c_cold, st.backend);
        let next_hot = hot_mask & !(1u64 << k);
        st.path_z[k] = z_new_cold;
        if cold_child == u32::MAX {
            accumulate_leaf_hot_batch8(st, m_dir, m, next_hot, &c_cold, n.leaf_val[cold_dir]);
        } else {
            walk_pd_hot_batch8::<CAP, true, R>(
                st,
                cold_child as usize,
                m_dir,
                m,
                next_hot,
                &c_cold,
            );
        }
    }

    st.path_z[k] = z_old;
}

fn walk_pd_hot_batch8<const CAP: usize, const HAS_REP: bool, R: RowHandle>(
    st: &mut PdHotBatch8State<'_, '_, '_, CAP, R>,
    id: usize,
    group_mask: u8,
    m: usize,
    hot_mask: u64,
    coeffs: &[f64; CAP],
) {
    let n = &st.nodes[id];
    let feat = n.feature as usize;
    let mut go_left_mask = 0u8;
    let mut gm = group_mask;
    while gm != 0 {
        let r = gm.trailing_zeros() as usize;
        gm &= gm - 1;
        if n.eval_goes_left(st.rows[r].feature_f64(feat)) {
            go_left_mask |= 1u8 << r;
        }
    }
    let split_masks = [go_left_mask, group_mask & !go_left_mask];

    for (hot_dir, &m_dir) in split_masks.iter().enumerate() {
        if m_dir == 0 {
            continue;
        }
        let cold_dir = hot_dir ^ 1;

        if HAS_REP && n.rep_slot != u8::MAX {
            walk_pd_hot_batch8_repeated::<CAP, R>(
                st, n, hot_dir, cold_dir, m_dir, m, hot_mask, coeffs,
            );
            continue;
        }

        let hot_child = n.child[hot_dir];
        let cold_child = n.child[cold_dir];
        let z_hot = n.r_child[hot_dir];
        let z_cold = n.r_child[cold_dir];
        let cold_z_zero = ((n.flags >> (2 + cold_dir)) & 1) != 0;

        if (n.flags & PD_FLAG_TWO_LEAF) != 0 {
            let v_hot = n.leaf_val[hot_dir];
            let v_cold = n.leaf_val[cold_dir];
            let m_next = m + 1;
            let w_next = st.beta_weights.row(m_next);

            if m == 0 {
                let delta = (v_hot * (1.0 - z_hot) - v_cold * z_cold) * coeffs[0];
                let mut mm = m_dir;
                while mm != 0 {
                    let r = mm.trailing_zeros() as usize;
                    mm &= mm - 1;
                    st.phi_outs[r][feat] += delta;
                }
                continue;
            }

            let all_hot_mask = (1u64 << m) - 1;
            let has_cold = hot_mask != all_hot_mask;
            let a = v_hot * z_hot + v_cold * z_cold;
            let b = v_hot;
            if hot_mask == 0 {
                let mut d_u = 0.0_f64;
                let mut d_shift = 0.0_f64;
                for i in 0..m {
                    let ci = coeffs[i];
                    d_u += w_next[i] * ci;
                    d_shift += w_next[i + 1] * ci;
                }
                d_u += w_next[m] * coeffs[m];
                let cur_delta = (v_hot * (1.0 - z_hot) - v_cold * z_cold) * d_u;
                let s_cold_fused = -(a * d_u + b * d_shift);
                let mut mm = m_dir;
                while mm != 0 {
                    let r = mm.trailing_zeros() as usize;
                    mm &= mm - 1;
                    let phi_r = &mut st.phi_outs[r];
                    phi_r[feat] += cur_delta;
                    for k in 0..m {
                        phi_r[st.path_feat[k] as usize] += s_cold_fused;
                    }
                }
                continue;
            }
            let mut w_eff = [0.0_f64; CAP];
            let (d_u, d_shift) =
                pd_fused_leaf_weights(w_next, coeffs, m, a, b, has_cold, &mut w_eff, st.backend);
            let cur_delta = (v_hot * (1.0 - z_hot) - v_cold * z_cold) * d_u;
            let mut mm = m_dir;
            while mm != 0 {
                let r = mm.trailing_zeros() as usize;
                mm &= mm - 1;
                st.phi_outs[r][feat] += cur_delta;
            }
            let s_cold_fused = if has_cold {
                -(a * d_u + b * d_shift)
            } else {
                0.0
            };
            accumulate_unwound_hot_batch8(
                st,
                m_dir,
                m,
                hot_mask,
                s_cold_fused,
                1.0,
                &w_eff[..m],
                coeffs,
            );
            continue;
        }

        if hot_child == u32::MAX {
            let v_hot = n.leaf_val[hot_dir];
            if v_hot != 0.0 {
                if m == 0 {
                    let cur_delta = v_hot * (1.0 - z_hot) * coeffs[0];
                    let mut mm = m_dir;
                    while mm != 0 {
                        let r = mm.trailing_zeros() as usize;
                        mm &= mm - 1;
                        st.phi_outs[r][feat] += cur_delta;
                    }
                } else {
                    let m_next = m + 1;
                    let w_next = st.beta_weights.row(m_next);
                    let a = v_hot * z_hot;
                    let b = v_hot;
                    if hot_mask == 0 {
                        let mut d_u = 0.0_f64;
                        let mut d_shift = 0.0_f64;
                        for i in 0..m {
                            let ci = coeffs[i];
                            d_u += w_next[i] * ci;
                            d_shift += w_next[i + 1] * ci;
                        }
                        d_u += w_next[m] * coeffs[m];
                        let cur_delta = v_hot * (1.0 - z_hot) * d_u;
                        let s_cold_hot = -(a * d_u + b * d_shift);
                        let mut mm = m_dir;
                        while mm != 0 {
                            let r = mm.trailing_zeros() as usize;
                            mm &= mm - 1;
                            let phi_r = &mut st.phi_outs[r];
                            phi_r[feat] += cur_delta;
                            for k in 0..m {
                                phi_r[st.path_feat[k] as usize] += s_cold_hot;
                            }
                        }
                    } else {
                        let all_hot_mask = (1u64 << m) - 1;
                        let has_cold = hot_mask != all_hot_mask;
                        let mut w_eff = [0.0_f64; CAP];
                        let (d_u, d_shift) = pd_fused_leaf_weights(
                            w_next, coeffs, m, a, b, has_cold, &mut w_eff, st.backend,
                        );
                        let cur_delta = v_hot * (1.0 - z_hot) * d_u;
                        let mut mm = m_dir;
                        while mm != 0 {
                            let r = mm.trailing_zeros() as usize;
                            mm &= mm - 1;
                            st.phi_outs[r][feat] += cur_delta;
                        }
                        let s_cold_hot = if has_cold {
                            -(a * d_u + b * d_shift)
                        } else {
                            0.0
                        };
                        accumulate_unwound_hot_batch8(
                            st,
                            m_dir,
                            m,
                            hot_mask,
                            s_cold_hot,
                            1.0,
                            &w_eff[..m],
                            coeffs,
                        );
                    }
                }
            }
            if !cold_z_zero {
                let mut c_cold = [0.0_f64; CAP];
                pd_poly_extend_cold(coeffs, m, z_cold, &mut c_cold, st.backend);
                st.path_feat[m] = n.feature;
                st.path_z[m] = z_cold;
                walk_pd_hot_batch8::<CAP, HAS_REP, R>(
                    st,
                    cold_child as usize,
                    m_dir,
                    m + 1,
                    hot_mask,
                    &c_cold,
                );
            }
            continue;
        }

        if cold_child == u32::MAX {
            if !cold_z_zero {
                let v_cold = n.leaf_val[cold_dir];
                if v_cold != 0.0 {
                    let vz = v_cold * z_cold;
                    let m_next = m + 1;
                    let w_next = st.beta_weights.row(m_next);
                    let s_cold = -vz * dot_small_inline(w_next, coeffs, m_next);
                    let mut mm = m_dir;
                    while mm != 0 {
                        let r = mm.trailing_zeros() as usize;
                        mm &= mm - 1;
                        st.phi_outs[r][feat] += s_cold;
                    }
                    if m > 0 {
                        accumulate_unwound_hot_batch8(
                            st,
                            m_dir,
                            m,
                            hot_mask,
                            s_cold,
                            vz,
                            &w_next[..m],
                            coeffs,
                        );
                    }
                }
            }
            let mut c_hot = [0.0_f64; CAP];
            pd_poly_extend_hot(coeffs, m, z_hot, &mut c_hot, st.backend);
            st.path_feat[m] = n.feature;
            st.path_z[m] = z_hot;
            walk_pd_hot_batch8::<CAP, HAS_REP, R>(
                st,
                hot_child as usize,
                m_dir,
                m + 1,
                hot_mask | (1u64 << m),
                &c_hot,
            );
            continue;
        }

        let mut c_hot = [0.0_f64; CAP];
        pd_poly_extend_hot(coeffs, m, z_hot, &mut c_hot, st.backend);
        st.path_feat[m] = n.feature;
        st.path_z[m] = z_hot;
        walk_pd_hot_batch8::<CAP, HAS_REP, R>(
            st,
            hot_child as usize,
            m_dir,
            m + 1,
            hot_mask | (1u64 << m),
            &c_hot,
        );

        if !cold_z_zero {
            let mut c_cold = [0.0_f64; CAP];
            pd_poly_extend_cold(coeffs, m, z_cold, &mut c_cold, st.backend);
            st.path_z[m] = z_cold;
            walk_pd_hot_batch8::<CAP, HAS_REP, R>(
                st,
                cold_child as usize,
                m_dir,
                m + 1,
                hot_mask,
                &c_cold,
            );
        }
    }
}

#[inline]
fn eval_tree_pd_hot_batch8_cap<const CAP: usize, R: RowHandle>(
    nodes: &[PdHotNode],
    has_rep: bool,
    rows: [R; 8],
    beta_weights: &BetaWeightTable,
    phi_outs: &mut [&mut [f64]; 8],
    backend: KernelBackend,
) {
    let mut st = PdHotBatch8State::<CAP, R> {
        nodes,
        beta_weights,
        rows,
        phi_outs,
        path_feat: [0u32; CAP],
        path_z: [0.0_f64; CAP],
        backend: if CAP <= 9 {
            KernelBackend::Scalar
        } else {
            backend
        },
    };
    let mut root_coeffs = [0.0_f64; CAP];
    root_coeffs[0] = 1.0;
    if has_rep {
        walk_pd_hot_batch8::<CAP, true, R>(&mut st, 0, 0xFF, 0, 0, &root_coeffs);
    } else {
        walk_pd_hot_batch8::<CAP, false, R>(&mut st, 0, 0xFF, 0, 0, &root_coeffs);
    }
}

/// Evaluates 8 foreground rows simultaneously on a pre-flattened pure-numerical scalar
/// [`CompiledShapTree`] using `group_mask: u8` coalescing (`0`-ULP exact vs 8× single-row).
#[inline]
pub(crate) fn eval_tree_pd_hot_batch8<R: RowHandle>(
    tree: &CompiledShapTree,
    rows: [R; 8],
    beta_weights: &BetaWeightTable,
    phi_outs: &mut [&mut [f64]; 8],
    backend: KernelBackend,
) {
    let nodes = &tree.fast_pd.nodes;
    let has_rep = tree.fast_pd.has_rep;
    match tree.max_depth {
        0..=8 => eval_tree_pd_hot_batch8_cap::<9, R>(
            nodes,
            has_rep,
            rows,
            beta_weights,
            phi_outs,
            backend,
        ),
        9..=16 => eval_tree_pd_hot_batch8_cap::<17, R>(
            nodes,
            has_rep,
            rows,
            beta_weights,
            phi_outs,
            backend,
        ),
        _ => eval_tree_pd_hot_batch8_cap::<33, R>(
            nodes,
            has_rep,
            rows,
            beta_weights,
            phi_outs,
            backend,
        ),
    }
}

/// Evaluates a single foreground row on a pre-flattened pure-numerical scalar [`CompiledShapTree`]
/// with hoisted `backend`.
#[inline]
pub(crate) fn eval_tree_pd_hot_with_backend<R: RowHandle>(
    tree: &CompiledShapTree,
    row: R,
    beta_weights: &BetaWeightTable,
    phi: &mut [f64],
    backend: KernelBackend,
) {
    #[inline]
    fn run_cap<const CAP: usize, R: RowHandle>(
        nodes: &[PdHotNode],
        has_rep: bool,
        row: R,
        beta_weights: &BetaWeightTable,
        phi: &mut [f64],
        backend: KernelBackend,
    ) {
        let mut st = PdHotState::<CAP, R> {
            nodes,
            beta_weights,
            row,
            phi,
            path_feat: [0u32; CAP],
            path_z: [0.0_f64; CAP],
            backend: if CAP <= 9 {
                KernelBackend::Scalar
            } else {
                backend
            },
        };
        let mut root_coeffs = [0.0_f64; CAP];
        root_coeffs[0] = 1.0;
        if has_rep {
            walk_pd_hot::<CAP, true, R>(&mut st, 0, 0, 0, &root_coeffs);
        } else {
            walk_pd_hot::<CAP, false, R>(&mut st, 0, 0, 0, &root_coeffs);
        }
    }
    let nodes = &tree.fast_pd.nodes;
    let has_rep = tree.fast_pd.has_rep;
    match tree.max_depth {
        0..=8 => run_cap::<9, R>(nodes, has_rep, row, beta_weights, phi, backend),
        9..=16 => run_cap::<17, R>(nodes, has_rep, row, beta_weights, phi, backend),
        _ => run_cap::<33, R>(nodes, has_rep, row, beta_weights, phi, backend),
    }
}

/// Stack-resident state for 8-row coalesced scalar [`ObliviousTree`] Path-Dependent TreeSHAP
/// (`0`-ULP exact vs 8× [`eval_oblivious_pd_fast_cap`]).
struct ObliviousPdBatch8State<'a, 'b, 'c, const CAP: usize> {
    depth: usize,
    num_internal: usize,
    r_left: &'a [f64],
    r_right: &'a [f64],
    leaf_values: &'a [f64],
    beta_weights: &'a BetaWeightTable,
    dir_masks: [u8; MAX_OBLIVIOUS_DEPTH],
    level_feat: [u32; MAX_OBLIVIOUS_DEPTH],
    level_rep_slot: [u8; MAX_OBLIVIOUS_DEPTH],
    phi_outs: &'b mut [&'c mut [f64]; 8],
    path_feat: [u32; CAP],
    path_z: [f64; CAP],
    backend: KernelBackend,
}

#[allow(clippy::too_many_arguments)]
#[inline(always)]
fn accumulate_unwound_obl_batch8<const CAP: usize>(
    st: &mut ObliviousPdBatch8State<'_, '_, '_, CAP>,
    m_dir: u8,
    m: usize,
    hot_mask: u64,
    s_cold: f64,
    scale: f64,
    w_vec: &[f64],
    coeffs: &[f64; CAP],
) {
    if (m_dir & (m_dir - 1)) == 0 {
        let r = m_dir.trailing_zeros() as usize;
        pd_accumulate_unwound_leaf_scalar(
            m,
            hot_mask,
            s_cold,
            scale,
            &st.path_feat,
            &st.path_z,
            w_vec,
            coeffs,
            st.phi_outs[r],
            st.backend,
        );
        return;
    }
    let mut delta_slot = [-0.0_f64; CAP];
    pd_accumulate_unwound_leaf_scalar(
        m,
        hot_mask,
        s_cold,
        scale,
        &PD_SLOT_IDX[..m],
        &st.path_z,
        w_vec,
        coeffs,
        &mut delta_slot,
        st.backend,
    );
    let mut mm = m_dir;
    while mm != 0 {
        let r = mm.trailing_zeros() as usize;
        mm &= mm - 1;
        let phi_r = &mut st.phi_outs[r];
        for k in 0..m {
            phi_r[st.path_feat[k] as usize] += delta_slot[k];
        }
    }
}

#[inline(always)]
fn accumulate_leaf_obl_batch8<const CAP: usize>(
    st: &mut ObliviousPdBatch8State<'_, '_, '_, CAP>,
    m_dir: u8,
    m: usize,
    hot_mask: u64,
    coeffs: &[f64; CAP],
    v_leaf: f64,
) {
    if m == 0 || v_leaf == 0.0 {
        return;
    }
    let w_row = st.beta_weights.row(m);
    let all_hot_mask = (1u64 << m) - 1;
    let s_cold = if hot_mask != all_hot_mask {
        -v_leaf * dot_small_inline(w_row, coeffs, m)
    } else {
        0.0
    };
    accumulate_unwound_obl_batch8(st, m_dir, m, hot_mask, s_cold, v_leaf, w_row, coeffs);
}

#[allow(clippy::too_many_arguments)]
fn walk_oblivious_pd_batch8<const CAP: usize>(
    st: &mut ObliviousPdBatch8State<'_, '_, '_, CAP>,
    node_idx: usize,
    level: usize,
    group_mask: u8,
    m: usize,
    hot_mask: u64,
    coeffs: &[f64; CAP],
) {
    let feat = st.level_feat[level];
    let rep_slot = st.level_rep_slot[level];
    let left_idx = 2 * node_idx + 1;
    let right_idx = 2 * node_idx + 2;
    let is_penultimate = level + 1 == st.depth;
    let gl = st.dir_masks[level] & group_mask;
    let split_masks = [gl, group_mask & !gl];

    for (hot_dir, &m_dir) in split_masks.iter().enumerate() {
        if m_dir == 0 {
            continue;
        }
        let (hot_idx, cold_idx, z_hot, z_cold) = if hot_dir == 0 {
            (
                left_idx,
                right_idx,
                st.r_left[node_idx],
                st.r_right[node_idx],
            )
        } else {
            (
                right_idx,
                left_idx,
                st.r_right[node_idx],
                st.r_left[node_idx],
            )
        };

        if rep_slot == u8::MAX {
            if is_penultimate {
                let v_hot = st.leaf_values[hot_idx - st.num_internal];
                let v_cold = st.leaf_values[cold_idx - st.num_internal];
                let m_next = m + 1;
                let w_next = st.beta_weights.row(m_next);
                if m == 0 {
                    let delta = (v_hot * (1.0 - z_hot) - v_cold * z_cold) * coeffs[0];
                    let mut mm = m_dir;
                    while mm != 0 {
                        let r = mm.trailing_zeros() as usize;
                        mm &= mm - 1;
                        st.phi_outs[r][feat as usize] += delta;
                    }
                    continue;
                }
                let all_hot_mask = (1u64 << m) - 1;
                let has_cold = hot_mask != all_hot_mask;
                let a = v_hot * z_hot + v_cold * z_cold;
                let b = v_hot;
                if hot_mask == 0 {
                    let mut d_u = 0.0_f64;
                    let mut d_shift = 0.0_f64;
                    for i in 0..m {
                        let ci = coeffs[i];
                        d_u += w_next[i] * ci;
                        d_shift += w_next[i + 1] * ci;
                    }
                    d_u += w_next[m] * coeffs[m];
                    let cur_delta = (v_hot * (1.0 - z_hot) - v_cold * z_cold) * d_u;
                    let s_cold_fused = -(a * d_u + b * d_shift);
                    let mut mm = m_dir;
                    while mm != 0 {
                        let r = mm.trailing_zeros() as usize;
                        mm &= mm - 1;
                        let phi_r = &mut st.phi_outs[r];
                        phi_r[feat as usize] += cur_delta;
                        for k in 0..m {
                            phi_r[st.path_feat[k] as usize] += s_cold_fused;
                        }
                    }
                    continue;
                }
                let mut w_eff = [0.0_f64; CAP];
                let (d_u, d_shift) = pd_fused_leaf_weights(
                    w_next, coeffs, m, a, b, has_cold, &mut w_eff, st.backend,
                );
                let cur_delta = (v_hot * (1.0 - z_hot) - v_cold * z_cold) * d_u;
                let mut mm = m_dir;
                while mm != 0 {
                    let r = mm.trailing_zeros() as usize;
                    mm &= mm - 1;
                    st.phi_outs[r][feat as usize] += cur_delta;
                }
                let s_cold_fused = if has_cold {
                    -(a * d_u + b * d_shift)
                } else {
                    0.0
                };
                accumulate_unwound_obl_batch8(
                    st,
                    m_dir,
                    m,
                    hot_mask,
                    s_cold_fused,
                    1.0,
                    &w_eff[..m],
                    coeffs,
                );
                continue;
            }

            let mut c_hot = [0.0_f64; CAP];
            pd_poly_extend_hot(coeffs, m, z_hot, &mut c_hot, st.backend);
            st.path_feat[m] = feat;
            st.path_z[m] = z_hot;
            walk_oblivious_pd_batch8::<CAP>(
                st,
                hot_idx,
                level + 1,
                m_dir,
                m + 1,
                hot_mask | (1u64 << m),
                &c_hot,
            );

            if z_cold != 0.0 {
                let mut c_cold = [0.0_f64; CAP];
                pd_poly_extend_cold(coeffs, m, z_cold, &mut c_cold, st.backend);
                st.path_z[m] = z_cold;
                walk_oblivious_pd_batch8::<CAP>(
                    st,
                    cold_idx,
                    level + 1,
                    m_dir,
                    m + 1,
                    hot_mask,
                    &c_cold,
                );
            }
            continue;
        }

        let k = rep_slot as usize;
        let z_old = st.path_z[k];
        let o_old = ((hot_mask >> k) & 1) != 0;

        if !o_old {
            let z_new_hot = z_old * z_hot;
            if z_new_hot != 0.0 {
                let mut c_child = [0.0_f64; CAP];
                for i in 0..=m {
                    c_child[i] = z_hot * coeffs[i];
                }
                st.path_z[k] = z_new_hot;
                if is_penultimate {
                    accumulate_leaf_obl_batch8(
                        st,
                        m_dir,
                        m,
                        hot_mask,
                        &c_child,
                        st.leaf_values[hot_idx - st.num_internal],
                    );
                } else {
                    walk_oblivious_pd_batch8::<CAP>(
                        st,
                        hot_idx,
                        level + 1,
                        m_dir,
                        m,
                        hot_mask,
                        &c_child,
                    );
                }
            }
            let z_new_cold = z_old * z_cold;
            if z_new_cold != 0.0 {
                let mut c_child = [0.0_f64; CAP];
                for i in 0..=m {
                    c_child[i] = z_cold * coeffs[i];
                }
                st.path_z[k] = z_new_cold;
                if is_penultimate {
                    accumulate_leaf_obl_batch8(
                        st,
                        m_dir,
                        m,
                        hot_mask,
                        &c_child,
                        st.leaf_values[cold_idx - st.num_internal],
                    );
                } else {
                    walk_oblivious_pd_batch8::<CAP>(
                        st,
                        cold_idx,
                        level + 1,
                        m_dir,
                        m,
                        hot_mask,
                        &c_child,
                    );
                }
            }
            st.path_z[k] = z_old;
            continue;
        }

        let mut q_tmp = [0.0_f64; CAP];
        pd_poly_unwind_single(coeffs, m, z_old, &mut q_tmp, st.backend);

        let z_new_hot = z_old * z_hot;
        let mut c_hot = [0.0_f64; CAP];
        pd_poly_extend_hot(&q_tmp, m - 1, z_new_hot, &mut c_hot, st.backend);
        st.path_z[k] = z_new_hot;
        if is_penultimate {
            accumulate_leaf_obl_batch8(
                st,
                m_dir,
                m,
                hot_mask,
                &c_hot,
                st.leaf_values[hot_idx - st.num_internal],
            );
        } else {
            walk_oblivious_pd_batch8::<CAP>(st, hot_idx, level + 1, m_dir, m, hot_mask, &c_hot);
        }

        let z_new_cold = z_old * z_cold;
        if z_new_cold != 0.0 {
            let mut c_cold = [0.0_f64; CAP];
            pd_poly_extend_cold(&q_tmp, m - 1, z_new_cold, &mut c_cold, st.backend);
            let next_hot = hot_mask & !(1u64 << k);
            st.path_z[k] = z_new_cold;
            if is_penultimate {
                accumulate_leaf_obl_batch8(
                    st,
                    m_dir,
                    m,
                    next_hot,
                    &c_cold,
                    st.leaf_values[cold_idx - st.num_internal],
                );
            } else {
                walk_oblivious_pd_batch8::<CAP>(
                    st,
                    cold_idx,
                    level + 1,
                    m_dir,
                    m,
                    next_hot,
                    &c_cold,
                );
            }
        }
        st.path_z[k] = z_old;
    }
}

/// Evaluates 8 foreground rows simultaneously on a bounded scalar [`ObliviousTree`]
/// (`0`-ULP exact vs 8× single-row). Returns `Err((lane_idx, err))` on categorical routing error.
#[allow(clippy::too_many_arguments)]
pub(crate) fn eval_oblivious_pd_fast_batch8<R: RowHandle>(
    tree: &CompiledShapTree,
    rows: [R; 8],
    beta_weights: &BetaWeightTable,
    phi_outs: &mut [&mut [f64]; 8],
    backend: KernelBackend,
) -> core::result::Result<(), (usize, ArborError)> {
    let CompiledTreeKind::Oblivious {
        depth,
        splits,
        leaf_values,
        ..
    } = &tree.kind
    else {
        unreachable!("eval_oblivious_pd_fast_batch8 requires Oblivious tree");
    };
    let tree_depth = *depth;
    if tree_depth == 0 {
        return Ok(());
    }
    let mut dir_masks = [0u8; MAX_OBLIVIOUS_DEPTH];
    for (r, &row) in rows.iter().enumerate() {
        let mut lgl = [false; MAX_OBLIVIOUS_DEPTH];
        if let Err(err) = eval_oblivious_levels_goes_left(splits, &tree.cat_bitsets, row, &mut lgl)
        {
            return Err((r, err));
        }
        for lvl in 0..tree_depth {
            if lgl[lvl] {
                dir_masks[lvl] |= 1u8 << r;
            }
        }
    }
    let mut level_feat = [0u32; MAX_OBLIVIOUS_DEPTH];
    let mut level_rep_slot = [u8::MAX; MAX_OBLIVIOUS_DEPTH];
    let mut seen_feats = [0u32; MAX_OBLIVIOUS_DEPTH];
    let mut seen_len = 0usize;
    for (lvl, split) in splits.iter().enumerate() {
        let f = split.feature;
        level_feat[lvl] = f;
        let mut found = u8::MAX;
        for (slot, &sf) in seen_feats.iter().enumerate().take(seen_len) {
            if sf == f {
                found = slot as u8;
                break;
            }
        }
        if found == u8::MAX {
            seen_feats[seen_len] = f;
            seen_len += 1;
        }
        level_rep_slot[lvl] = found;
    }

    #[inline]
    #[allow(clippy::too_many_arguments)]
    fn run_cap<const CAP: usize>(
        tree_depth: usize,
        r_left: &[f64],
        r_right: &[f64],
        leaf_values: &[f64],
        beta_weights: &BetaWeightTable,
        dir_masks: [u8; MAX_OBLIVIOUS_DEPTH],
        level_feat: [u32; MAX_OBLIVIOUS_DEPTH],
        level_rep_slot: [u8; MAX_OBLIVIOUS_DEPTH],
        phi_outs: &mut [&mut [f64]; 8],
        backend: KernelBackend,
    ) {
        let mut st = ObliviousPdBatch8State::<CAP> {
            depth: tree_depth,
            num_internal: (1usize << tree_depth) - 1,
            r_left,
            r_right,
            leaf_values,
            beta_weights,
            dir_masks,
            level_feat,
            level_rep_slot,
            phi_outs,
            path_feat: [0u32; CAP],
            path_z: [0.0_f64; CAP],
            backend: if CAP <= 9 {
                KernelBackend::Scalar
            } else {
                backend
            },
        };
        let mut root_coeffs = [0.0_f64; CAP];
        root_coeffs[0] = 1.0;
        walk_oblivious_pd_batch8::<CAP>(&mut st, 0, 0, 0xFF, 0, 0, &root_coeffs);
    }

    if tree_depth <= 8 {
        run_cap::<9>(
            tree_depth,
            &tree.r_left,
            &tree.r_right,
            leaf_values,
            beta_weights,
            dir_masks,
            level_feat,
            level_rep_slot,
            phi_outs,
            backend,
        );
    } else {
        run_cap::<17>(
            tree_depth,
            &tree.r_left,
            &tree.r_right,
            leaf_values,
            beta_weights,
            dir_masks,
            level_feat,
            level_rep_slot,
            phi_outs,
            backend,
        );
    }
    Ok(())
}

/// Stack-resident state for 8-row coalesced multi-output (`K <= 16`) [`ObliviousTree`]
/// Path-Dependent TreeSHAP (`0`-ULP exact vs 8× [`eval_oblivious_pd_vec_fast`]).
const OBLIVIOUS_PD_VEC_BATCH8_LOCAL_CAP: usize = 128;

struct ObliviousPdVecBatch8State<'a, const CAP: usize> {
    depth: usize,
    num_internal: usize,
    k_dim: usize,
    r_left: &'a [f64],
    r_right: &'a [f64],
    leaf_values: &'a [f64],
    beta_weights: &'a BetaWeightTable,
    dir_masks: [u8; MAX_OBLIVIOUS_DEPTH],
    level_lf: [u32; MAX_OBLIVIOUS_DEPTH],
    level_rep_slot: [u8; MAX_OBLIVIOUS_DEPTH],
    phi_locals: &'a mut [[f64; OBLIVIOUS_PD_VEC_BATCH8_LOCAL_CAP]; 8],
    path_lf: [u32; CAP],
    path_z: [f64; CAP],
    backend: KernelBackend,
}

#[inline(always)]
#[allow(clippy::too_many_arguments)]
fn accumulate_unwound_obl_vec_batch8<const CAP: usize>(
    st: &mut ObliviousPdVecBatch8State<'_, CAP>,
    m_dir: u8,
    m: usize,
    hot_mask: u64,
    u_cold: f64,
    w_vec: &[f64],
    coeffs: &[f64; CAP],
    v_leaf: &[f64],
) {
    let k_dim = st.k_dim;
    if (m_dir & (m_dir - 1)) == 0 {
        let r = m_dir.trailing_zeros() as usize;
        pd_accumulate_unwound_leaf_vec(
            m,
            hot_mask,
            u_cold,
            &st.path_lf,
            &st.path_z,
            w_vec,
            coeffs,
            v_leaf,
            k_dim,
            &mut st.phi_locals[r],
            st.backend,
        );
        return;
    }
    let mut u_slot = [-0.0_f64; CAP];
    pd_accumulate_unwound_leaf_vec(
        m,
        hot_mask,
        u_cold,
        &PD_SLOT_IDX[..m],
        &st.path_z,
        w_vec,
        coeffs,
        &[1.0_f64],
        1,
        &mut u_slot[..m],
        st.backend,
    );
    let use_fma = st.backend != KernelBackend::Scalar;
    let mut mm = m_dir;
    while mm != 0 {
        let r = mm.trailing_zeros() as usize;
        mm &= mm - 1;
        let phi_r = &mut st.phi_locals[r];
        if use_fma {
            for slot in 0..m {
                let u = u_slot[slot];
                let dst_base = (st.path_lf[slot] as usize) * k_dim;
                for k in 0..k_dim {
                    phi_r[dst_base + k] = u.mul_add(v_leaf[k], phi_r[dst_base + k]);
                }
            }
        } else {
            for slot in 0..m {
                let u = u_slot[slot];
                let dst_base = (st.path_lf[slot] as usize) * k_dim;
                for k in 0..k_dim {
                    phi_r[dst_base + k] += u * v_leaf[k];
                }
            }
        }
    }
}

#[inline(always)]
fn accumulate_leaf_obl_vec_batch8<const CAP: usize>(
    st: &mut ObliviousPdVecBatch8State<'_, CAP>,
    m_dir: u8,
    m: usize,
    hot_mask: u64,
    coeffs: &[f64; CAP],
    leaf_id: usize,
) {
    if m == 0 {
        return;
    }
    let k_dim = st.k_dim;
    let v_leaf = &st.leaf_values[leaf_id * k_dim..(leaf_id + 1) * k_dim];
    let w_row = st.beta_weights.row(m);
    let all_hot_mask = (1u64 << m) - 1;
    let u_cold = if hot_mask != all_hot_mask {
        -dot_small_inline(w_row, coeffs, m)
    } else {
        0.0
    };
    accumulate_unwound_obl_vec_batch8(st, m_dir, m, hot_mask, u_cold, w_row, coeffs, v_leaf);
}

#[allow(clippy::too_many_arguments)]
fn walk_oblivious_pd_vec_batch8<const CAP: usize>(
    st: &mut ObliviousPdVecBatch8State<'_, CAP>,
    node_idx: usize,
    level: usize,
    group_mask: u8,
    m: usize,
    hot_mask: u64,
    coeffs: &[f64; CAP],
) {
    let lf = st.level_lf[level];
    let rep_slot = st.level_rep_slot[level];
    let left_idx = 2 * node_idx + 1;
    let right_idx = 2 * node_idx + 2;
    let is_penultimate = level + 1 == st.depth;
    let k_dim = st.k_dim;
    let gl = st.dir_masks[level] & group_mask;
    let split_masks = [gl, group_mask & !gl];

    for (hot_dir, &m_dir) in split_masks.iter().enumerate() {
        if m_dir == 0 {
            continue;
        }
        let (hot_idx, cold_idx, z_hot, z_cold) = if hot_dir == 0 {
            (
                left_idx,
                right_idx,
                st.r_left[node_idx],
                st.r_right[node_idx],
            )
        } else {
            (
                right_idx,
                left_idx,
                st.r_right[node_idx],
                st.r_left[node_idx],
            )
        };

        if rep_slot == u8::MAX {
            if is_penultimate {
                let v_hot = &st.leaf_values
                    [(hot_idx - st.num_internal) * k_dim..(hot_idx - st.num_internal + 1) * k_dim];
                let v_cold = &st.leaf_values[(cold_idx - st.num_internal) * k_dim
                    ..(cold_idx - st.num_internal + 1) * k_dim];
                let m_next = m + 1;
                let w_next = st.beta_weights.row(m_next);
                let all_hot_mask = (1u64 << m) - 1;
                let has_cold = hot_mask != all_hot_mask;

                let mut d_u = 0.0_f64;
                let mut d_shift = 0.0_f64;
                if has_cold {
                    for i in 0..m {
                        let ci = coeffs[i];
                        d_u += w_next[i] * ci;
                        d_shift += w_next[i + 1] * ci;
                    }
                    d_u += w_next[m] * coeffs[m];
                } else {
                    d_u = dot_small_inline(w_next, coeffs, m_next);
                }

                let cur_base = (lf as usize) * k_dim;
                let s_hot_cur = (1.0 - z_hot) * d_u;
                let s_cold_cur = -z_cold * d_u;
                let mut cur_delta = [0.0_f64; OBLIVIOUS_PD_VEC_STACK_MAX_DIM];
                for k in 0..k_dim {
                    cur_delta[k] = s_hot_cur * v_hot[k] + s_cold_cur * v_cold[k];
                }
                let mut mm = m_dir;
                while mm != 0 {
                    let r = mm.trailing_zeros() as usize;
                    mm &= mm - 1;
                    let phi_r = &mut st.phi_locals[r];
                    for k in 0..k_dim {
                        phi_r[cur_base + k] += cur_delta[k];
                    }
                }

                if m > 0 {
                    if has_cold {
                        let u_hot_c = -(z_hot * d_u + d_shift);
                        let u_cold_c = -z_cold * d_u;
                        let mut cold_delta = [0.0_f64; OBLIVIOUS_PD_VEC_STACK_MAX_DIM];
                        for k in 0..k_dim {
                            cold_delta[k] = u_hot_c * v_hot[k] + u_cold_c * v_cold[k];
                        }
                        let mut cmask = (!hot_mask) & all_hot_mask;
                        while cmask != 0 {
                            let slot = cmask.trailing_zeros() as usize;
                            cmask &= cmask - 1;
                            let base = (st.path_lf[slot] as usize) * k_dim;
                            let mut rm = m_dir;
                            while rm != 0 {
                                let r = rm.trailing_zeros() as usize;
                                rm &= rm - 1;
                                let phi_r = &mut st.phi_locals[r];
                                for k in 0..k_dim {
                                    phi_r[base + k] += cold_delta[k];
                                }
                            }
                        }
                    }

                    if hot_mask != 0 {
                        let mut w_hot = [0.0_f64; CAP];
                        for i in 0..m {
                            w_hot[i] = z_hot * w_next[i] + w_next[i + 1];
                        }
                        accumulate_unwound_obl_vec_batch8(
                            st,
                            m_dir,
                            m,
                            hot_mask,
                            0.0,
                            &w_hot[..m],
                            coeffs,
                            v_hot,
                        );
                        if z_cold != 0.0 {
                            let mut w_cold = [0.0_f64; CAP];
                            for i in 0..m {
                                w_cold[i] = z_cold * w_next[i];
                            }
                            accumulate_unwound_obl_vec_batch8(
                                st,
                                m_dir,
                                m,
                                hot_mask,
                                0.0,
                                &w_cold[..m],
                                coeffs,
                                v_cold,
                            );
                        }
                    }
                }
                continue;
            }

            let mut c_hot = [0.0_f64; CAP];
            pd_poly_extend_hot(coeffs, m, z_hot, &mut c_hot, st.backend);
            st.path_lf[m] = lf;
            st.path_z[m] = z_hot;
            walk_oblivious_pd_vec_batch8::<CAP>(
                st,
                hot_idx,
                level + 1,
                m_dir,
                m + 1,
                hot_mask | (1u64 << m),
                &c_hot,
            );

            if z_cold != 0.0 {
                let mut c_cold = [0.0_f64; CAP];
                pd_poly_extend_cold(coeffs, m, z_cold, &mut c_cold, st.backend);
                st.path_z[m] = z_cold;
                walk_oblivious_pd_vec_batch8::<CAP>(
                    st,
                    cold_idx,
                    level + 1,
                    m_dir,
                    m + 1,
                    hot_mask,
                    &c_cold,
                );
            }
            continue;
        }

        let k = rep_slot as usize;
        let z_old = st.path_z[k];
        let o_old = ((hot_mask >> k) & 1) != 0;

        if !o_old {
            let z_new_hot = z_old * z_hot;
            if z_new_hot != 0.0 {
                let mut c_child = [0.0_f64; CAP];
                for i in 0..=m {
                    c_child[i] = z_hot * coeffs[i];
                }
                st.path_z[k] = z_new_hot;
                if is_penultimate {
                    accumulate_leaf_obl_vec_batch8(
                        st,
                        m_dir,
                        m,
                        hot_mask,
                        &c_child,
                        hot_idx - st.num_internal,
                    );
                } else {
                    walk_oblivious_pd_vec_batch8::<CAP>(
                        st,
                        hot_idx,
                        level + 1,
                        m_dir,
                        m,
                        hot_mask,
                        &c_child,
                    );
                }
            }
            let z_new_cold = z_old * z_cold;
            if z_new_cold != 0.0 {
                let mut c_child = [0.0_f64; CAP];
                for i in 0..=m {
                    c_child[i] = z_cold * coeffs[i];
                }
                st.path_z[k] = z_new_cold;
                if is_penultimate {
                    accumulate_leaf_obl_vec_batch8(
                        st,
                        m_dir,
                        m,
                        hot_mask,
                        &c_child,
                        cold_idx - st.num_internal,
                    );
                } else {
                    walk_oblivious_pd_vec_batch8::<CAP>(
                        st,
                        cold_idx,
                        level + 1,
                        m_dir,
                        m,
                        hot_mask,
                        &c_child,
                    );
                }
            }
            st.path_z[k] = z_old;
            continue;
        }

        let mut q_tmp = [0.0_f64; CAP];
        pd_poly_unwind_single(coeffs, m, z_old, &mut q_tmp, st.backend);

        let z_new_hot = z_old * z_hot;
        let mut c_hot = [0.0_f64; CAP];
        pd_poly_extend_hot(&q_tmp, m - 1, z_new_hot, &mut c_hot, st.backend);
        st.path_z[k] = z_new_hot;
        if is_penultimate {
            accumulate_leaf_obl_vec_batch8(
                st,
                m_dir,
                m,
                hot_mask,
                &c_hot,
                hot_idx - st.num_internal,
            );
        } else {
            walk_oblivious_pd_vec_batch8::<CAP>(st, hot_idx, level + 1, m_dir, m, hot_mask, &c_hot);
        }

        let z_new_cold = z_old * z_cold;
        if z_new_cold != 0.0 {
            let mut c_cold = [0.0_f64; CAP];
            pd_poly_extend_cold(&q_tmp, m - 1, z_new_cold, &mut c_cold, st.backend);
            let next_hot = hot_mask & !(1u64 << k);
            st.path_z[k] = z_new_cold;
            if is_penultimate {
                accumulate_leaf_obl_vec_batch8(
                    st,
                    m_dir,
                    m,
                    next_hot,
                    &c_cold,
                    cold_idx - st.num_internal,
                );
            } else {
                walk_oblivious_pd_vec_batch8::<CAP>(
                    st,
                    cold_idx,
                    level + 1,
                    m_dir,
                    m,
                    next_hot,
                    &c_cold,
                );
            }
        }
        st.path_z[k] = z_old;
    }
}

/// Evaluates 8 foreground rows simultaneously on a multi-output (`K <= 16`,
/// `u_t * K <= 128`) [`ObliviousTree`] via `group_mask: u8` coalescing (`0`-ULP exact vs 8×
/// single-row), falling back per-row to `eval_oblivious_path_dependent_impl` if extreme leaves
/// overflow.
#[allow(clippy::too_many_arguments)]
pub(crate) fn eval_oblivious_pd_vec_batch8<R: RowHandle>(
    tree: &CompiledShapTree,
    rows: [R; 8],
    beta_weights: &BetaWeightTable,
    scratch: &mut PdScratchRef<'_>,
    out_stride: usize,
    out_rows: &mut [&mut [f64]; 8],
    backend: KernelBackend,
) -> core::result::Result<(), (usize, ArborError)> {
    let CompiledTreeKind::Oblivious {
        depth,
        splits,
        level_local_feat,
        leaf_values,
    } = &tree.kind
    else {
        unreachable!("eval_oblivious_pd_vec_batch8 requires Oblivious tree");
    };
    let tree_depth = *depth;
    let k_dim = tree.leaf_dim;
    let u_t = tree.local_to_global.len();
    let total_local = u_t * k_dim;
    if tree_depth == 0 || total_local == 0 {
        return Ok(());
    }
    if k_dim > OBLIVIOUS_PD_VEC_STACK_MAX_DIM || total_local > OBLIVIOUS_PD_VEC_BATCH8_LOCAL_CAP {
        for r in 0..8 {
            if let Err(err) = eval_tree_path_dependent_vec_ref(
                tree,
                rows[r],
                beta_weights,
                scratch,
                out_stride,
                out_rows[r],
            ) {
                return Err((r, err));
            }
        }
        return Ok(());
    }

    let mut dir_masks = [0u8; MAX_OBLIVIOUS_DEPTH];
    for (r, &row) in rows.iter().enumerate() {
        let mut lgl = [false; MAX_OBLIVIOUS_DEPTH];
        if let Err(err) = eval_oblivious_levels_goes_left(splits, &tree.cat_bitsets, row, &mut lgl)
        {
            return Err((r, err));
        }
        for lvl in 0..tree_depth {
            if lgl[lvl] {
                dir_masks[lvl] |= 1u8 << r;
            }
        }
    }

    let mut level_lf = [0u32; MAX_OBLIVIOUS_DEPTH];
    let mut level_rep_slot = [u8::MAX; MAX_OBLIVIOUS_DEPTH];
    let mut seen_lf = [u32::MAX; MAX_OBLIVIOUS_DEPTH];
    let mut seen_len = 0usize;
    for (lvl, &lf) in level_local_feat.iter().enumerate().take(tree_depth) {
        level_lf[lvl] = lf;
        let mut found = u8::MAX;
        for (slot, &sf) in seen_lf.iter().enumerate().take(seen_len) {
            if sf == lf {
                found = slot as u8;
                break;
            }
        }
        if found == u8::MAX {
            seen_lf[seen_len] = lf;
            seen_len += 1;
        }
        level_rep_slot[lvl] = found;
    }

    let mut phi_locals = [[0.0_f64; OBLIVIOUS_PD_VEC_BATCH8_LOCAL_CAP]; 8];
    #[inline]
    #[allow(clippy::too_many_arguments)]
    fn run_cap<const CAP: usize>(
        tree_depth: usize,
        k_dim: usize,
        r_left: &[f64],
        r_right: &[f64],
        leaf_values: &[f64],
        beta_weights: &BetaWeightTable,
        dir_masks: [u8; MAX_OBLIVIOUS_DEPTH],
        level_lf: [u32; MAX_OBLIVIOUS_DEPTH],
        level_rep_slot: [u8; MAX_OBLIVIOUS_DEPTH],
        phi_locals: &mut [[f64; OBLIVIOUS_PD_VEC_BATCH8_LOCAL_CAP]; 8],
        backend: KernelBackend,
    ) {
        let mut st = ObliviousPdVecBatch8State::<CAP> {
            depth: tree_depth,
            num_internal: (1usize << tree_depth) - 1,
            k_dim,
            r_left,
            r_right,
            leaf_values,
            beta_weights,
            dir_masks,
            level_lf,
            level_rep_slot,
            phi_locals,
            path_lf: [0u32; CAP],
            path_z: [0.0_f64; CAP],
            backend,
        };
        let mut root_coeffs = [0.0_f64; CAP];
        root_coeffs[0] = 1.0;
        walk_oblivious_pd_vec_batch8::<CAP>(&mut st, 0, 0, 0xFF, 0, 0, &root_coeffs);
    }

    if tree_depth <= 8 {
        run_cap::<9>(
            tree_depth,
            k_dim,
            &tree.r_left,
            &tree.r_right,
            leaf_values,
            beta_weights,
            dir_masks,
            level_lf,
            level_rep_slot,
            &mut phi_locals,
            backend,
        );
    } else {
        run_cap::<17>(
            tree_depth,
            k_dim,
            &tree.r_left,
            &tree.r_right,
            leaf_values,
            beta_weights,
            dir_masks,
            level_lf,
            level_rep_slot,
            &mut phi_locals,
            backend,
        );
    }

    for r in 0..8 {
        if !phi_locals[r][..total_local].iter().all(|v| v.is_finite()) {
            if let Err(err) = eval_oblivious_path_dependent_impl::<true, R>(
                tree_depth,
                splits,
                leaf_values,
                k_dim,
                &tree.cat_bitsets,
                &tree.r_left,
                &tree.r_right,
                rows[r],
                beta_weights,
                scratch,
                out_stride,
                out_rows[r],
            ) {
                return Err((r, err));
            }
            continue;
        }
        let pl = &phi_locals[r];
        let out_r = &mut out_rows[r];
        for (lf, &gf_u32) in tree.local_to_global.iter().enumerate() {
            let gf = gf_u32 as usize;
            let base = lf * k_dim;
            for k in 0..k_dim {
                out_r[k * out_stride + gf] += pl[base + k];
            }
        }
    }
    Ok(())
}

/// Stack-resident `Copy`-clean mutable state for the const-sized recursive Path-Dependent TreeSHAP
/// walker (`max_depth < CAP`, `local_to_global.len() <= FEAT_CAP`, zero `Drop` glue, zero heap allocs).
struct PdFastState<'a, const CAP: usize, const FEAT_CAP: usize> {
    nodes: &'a [TreeNode],
    tree: &'a CompiledShapTree,
    beta_weights: &'a BetaWeightTable,
    x_local: [f64; FEAT_CAP],
    phi_local: [f64; FEAT_CAP],
    path_lf: [u8; CAP],
    path_z: [f64; CAP],
    feat_pos: [u8; FEAT_CAP],
}

#[inline(always)]
fn dot_small_inline(w: &[f64], c: &[f64], len: usize) -> f64 {
    let w = &w[..len];
    let c = &c[..len];
    let mut sum = 0.0_f64;
    for i in 0..len {
        sum += w[i] * c[i];
    }
    sum
}

/// Multi-feature ILP/SIMD downward polynomial unwind accumulating cold and hot Shapley
/// contributions into `st.phi_local` (`scale == v_leaf` for single leaves, `1.0` for fused pairs
/// where leaf values are already folded into `w_vec`).
#[inline(always)]
fn accumulate_unwound_features_fast<const CAP: usize, const FEAT_CAP: usize>(
    st: &mut PdFastState<'_, CAP, FEAT_CAP>,
    m: usize,
    hot_mask: u64,
    s_cold: f64,
    scale: f64,
    w_vec: &[f64],
    coeffs: &[f64; CAP],
) {
    let fmask = FEAT_CAP - 1;
    let mut cmask = (!hot_mask) & ((1u64 << m) - 1);
    while cmask != 0 {
        let k = cmask.trailing_zeros() as usize;
        st.phi_local[(st.path_lf[k] as usize) & fmask] += s_cold;
        cmask &= cmask - 1;
    }

    let mut hmask = hot_mask;
    if hmask == 0 {
        return;
    }

    let c_m = coeffs[m];
    let w_last = w_vec[m - 1];
    let c_inner = &coeffs[1..m];
    let w_inner = &w_vec[..m - 1];
    let mut rem = hmask.count_ones();

    while rem >= 4 {
        let k0 = hmask.trailing_zeros() as usize;
        hmask &= hmask - 1;
        let k1 = hmask.trailing_zeros() as usize;
        hmask &= hmask - 1;
        let k2 = hmask.trailing_zeros() as usize;
        hmask &= hmask - 1;
        let k3 = hmask.trailing_zeros() as usize;
        hmask &= hmask - 1;
        rem -= 4;

        let z0 = st.path_z[k0];
        let z1 = st.path_z[k1];
        let z2 = st.path_z[k2];
        let z3 = st.path_z[k3];
        let mut q0 = c_m;
        let mut q1 = c_m;
        let mut q2 = c_m;
        let mut q3 = c_m;
        let a_init = w_last * c_m;
        let mut a0 = a_init;
        let mut a1 = a_init;
        let mut a2 = a_init;
        let mut a3 = a_init;

        for (&ci1, &wi) in c_inner.iter().zip(w_inner).rev() {
            q0 = ci1 - z0 * q0;
            q1 = ci1 - z1 * q1;
            q2 = ci1 - z2 * q2;
            q3 = ci1 - z3 * q3;
            a0 += wi * q0;
            a1 += wi * q1;
            a2 += wi * q2;
            a3 += wi * q3;
        }

        st.phi_local[(st.path_lf[k0] as usize) & fmask] += scale * (1.0 - z0) * a0;
        st.phi_local[(st.path_lf[k1] as usize) & fmask] += scale * (1.0 - z1) * a1;
        st.phi_local[(st.path_lf[k2] as usize) & fmask] += scale * (1.0 - z2) * a2;
        st.phi_local[(st.path_lf[k3] as usize) & fmask] += scale * (1.0 - z3) * a3;
    }

    if rem == 3 {
        let k0 = hmask.trailing_zeros() as usize;
        hmask &= hmask - 1;
        let k1 = hmask.trailing_zeros() as usize;
        hmask &= hmask - 1;
        let k2 = hmask.trailing_zeros() as usize;

        let z0 = st.path_z[k0];
        let z1 = st.path_z[k1];
        let z2 = st.path_z[k2];
        let mut q0 = c_m;
        let mut q1 = c_m;
        let mut q2 = c_m;
        let a_init = w_last * c_m;
        let mut a0 = a_init;
        let mut a1 = a_init;
        let mut a2 = a_init;

        for (&ci1, &wi) in c_inner.iter().zip(w_inner).rev() {
            q0 = ci1 - z0 * q0;
            q1 = ci1 - z1 * q1;
            q2 = ci1 - z2 * q2;
            a0 += wi * q0;
            a1 += wi * q1;
            a2 += wi * q2;
        }

        st.phi_local[(st.path_lf[k0] as usize) & fmask] += scale * (1.0 - z0) * a0;
        st.phi_local[(st.path_lf[k1] as usize) & fmask] += scale * (1.0 - z1) * a1;
        st.phi_local[(st.path_lf[k2] as usize) & fmask] += scale * (1.0 - z2) * a2;
    } else if rem == 2 {
        let k0 = hmask.trailing_zeros() as usize;
        hmask &= hmask - 1;
        let k1 = hmask.trailing_zeros() as usize;

        let z0 = st.path_z[k0];
        let z1 = st.path_z[k1];
        let mut q0 = c_m;
        let mut q1 = c_m;
        let a_init = w_last * c_m;
        let mut a0 = a_init;
        let mut a1 = a_init;

        for (&ci1, &wi) in c_inner.iter().zip(w_inner).rev() {
            q0 = ci1 - z0 * q0;
            q1 = ci1 - z1 * q1;
            a0 += wi * q0;
            a1 += wi * q1;
        }

        st.phi_local[(st.path_lf[k0] as usize) & fmask] += scale * (1.0 - z0) * a0;
        st.phi_local[(st.path_lf[k1] as usize) & fmask] += scale * (1.0 - z1) * a1;
    } else if rem == 1 {
        let k0 = hmask.trailing_zeros() as usize;
        let z0 = st.path_z[k0];
        let mut q0 = c_m;
        let mut a0 = w_last * c_m;
        for (&ci1, &wi) in c_inner.iter().zip(w_inner).rev() {
            q0 = ci1 - z0 * q0;
            a0 += wi * q0;
        }
        st.phi_local[(st.path_lf[k0] as usize) & fmask] += scale * (1.0 - z0) * a0;
    }
}

/// Accumulates a single terminal leaf's Shapley contributions into `st.phi_local`.
#[inline(always)]
fn accumulate_leaf_fast<const CAP: usize, const FEAT_CAP: usize>(
    st: &mut PdFastState<'_, CAP, FEAT_CAP>,
    m: usize,
    hot_mask: u64,
    coeffs: &[f64; CAP],
    v_leaf: f64,
) -> bool {
    if m == 0 || v_leaf == 0.0 {
        return true;
    }
    let w_row = st.beta_weights.row(m);
    let all_hot_mask = (1u64 << m) - 1;
    let s_cold = if hot_mask != all_hot_mask {
        let d = dot_small_inline(w_row, coeffs, m);
        if !d.is_finite() {
            return false;
        }
        -v_leaf * d
    } else {
        0.0
    };

    accumulate_unwound_features_fast(st, m, hot_mask, s_cold, v_leaf, w_row, coeffs);
    true
}

/// Out-of-line repeated-feature edge handler (`((active_mask >> lf) & 1) != 0`) keeping
/// `walk_pd_fast`'s hot stack frame compact.
#[allow(clippy::too_many_arguments)]
#[inline(never)]
fn step_child_repeated_pd_fast<const CAP: usize, const FEAT_CAP: usize, const HAS_CAT: bool>(
    st: &mut PdFastState<'_, CAP, FEAT_CAP>,
    child_idx: usize,
    lf: usize,
    z_e: f64,
    o_e: bool,
    m: usize,
    active_mask: u64,
    hot_mask: u64,
    coeffs: &[f64; CAP],
) -> bool {
    let k = st.feat_pos[lf & (FEAT_CAP - 1)] as usize;
    let z_old = st.path_z[k];
    let o_old = ((hot_mask >> k) & 1) != 0;
    let z_new = z_old * z_e;
    let o_new = o_old && o_e;
    if !o_new && z_new == 0.0 {
        return true;
    }
    let mut c_child = [0.0_f64; CAP];
    if !o_old {
        for i in 0..=m {
            c_child[i] = z_e * coeffs[i];
        }
    } else {
        let mut q_tmp = [0.0_f64; CAP];
        q_tmp[m - 1] = coeffs[m];
        for i in (0..m - 1).rev() {
            q_tmp[i] = coeffs[i + 1] - z_old * q_tmp[i + 1];
        }
        if o_new {
            c_child[0] = z_new * q_tmp[0];
            for i in 1..m {
                c_child[i] = z_new * q_tmp[i] + q_tmp[i - 1];
            }
            c_child[m] = q_tmp[m - 1];
        } else {
            for i in 0..m {
                c_child[i] = z_new * q_tmp[i];
            }
            c_child[m] = 0.0;
        }
    }
    st.path_z[k] = z_new;
    let next_hot = if o_new {
        hot_mask
    } else {
        hot_mask & !(1u64 << k)
    };
    let child_node = &st.nodes[child_idx];
    let ok = if child_node.is_leaf() {
        accumulate_leaf_fast(st, m, next_hot, &c_child, child_node.leaf_value())
    } else {
        walk_pd_fast::<CAP, FEAT_CAP, HAS_CAT>(st, child_idx, m, active_mask, next_hot, &c_child)
    };
    st.path_z[k] = z_old;
    ok
}

/// Extends `coeffs[0..=m]` along a single child edge `(child_idx, lf, z_e, o_e)`
/// and either accumulates the leaf directly or recurses into `walk_pd_fast`.
#[allow(clippy::too_many_arguments)]
#[inline(always)]
fn step_child_pd_fast<const CAP: usize, const FEAT_CAP: usize, const HAS_CAT: bool>(
    st: &mut PdFastState<'_, CAP, FEAT_CAP>,
    child_idx: usize,
    lf: usize,
    z_e: f64,
    o_e: bool,
    m: usize,
    active_mask: u64,
    hot_mask: u64,
    coeffs: &[f64; CAP],
) -> bool {
    let lf_bit = 1u64 << lf;
    if (active_mask & lf_bit) == 0 {
        if !o_e && z_e == 0.0 {
            return true;
        }
        let mut c_child = [0.0_f64; CAP];
        if o_e {
            c_child[0] = z_e * coeffs[0];
            for i in 1..=m {
                c_child[i] = z_e * coeffs[i] + coeffs[i - 1];
            }
            c_child[m + 1] = coeffs[m];
        } else {
            for i in 0..=m {
                c_child[i] = z_e * coeffs[i];
            }
            c_child[m + 1] = 0.0;
        }
        st.path_lf[m] = lf as u8;
        st.path_z[m] = z_e;
        st.feat_pos[lf & (FEAT_CAP - 1)] = m as u8;
        let next_active = active_mask | lf_bit;
        let next_hot = if o_e {
            hot_mask | (1u64 << m)
        } else {
            hot_mask
        };
        let child_node = &st.nodes[child_idx];
        if child_node.is_leaf() {
            accumulate_leaf_fast(st, m + 1, next_hot, &c_child, child_node.leaf_value())
        } else {
            walk_pd_fast::<CAP, FEAT_CAP, HAS_CAT>(
                st,
                child_idx,
                m + 1,
                next_active,
                next_hot,
                &c_child,
            )
        }
    } else {
        step_child_repeated_pd_fast::<CAP, FEAT_CAP, HAS_CAT>(
            st,
            child_idx,
            lf,
            z_e,
            o_e,
            m,
            active_mask,
            hot_mask,
            coeffs,
        )
    }
}

/// Recursive division-free Path-Dependent DFS on internal node `node_idx` with algebraic
/// two-leaf parent fusion and 4-way vectorized hot-feature unwind.
fn walk_pd_fast<const CAP: usize, const FEAT_CAP: usize, const HAS_CAT: bool>(
    st: &mut PdFastState<'_, CAP, FEAT_CAP>,
    node_idx: usize,
    m: usize,
    active_mask: u64,
    hot_mask: u64,
    coeffs: &[f64; CAP],
) -> bool {
    let fmask = FEAT_CAP - 1;
    let node = &st.nodes[node_idx];
    let lf = st.tree.local_feat[node_idx] as usize;
    let val = st.x_local[lf & fmask];
    let go_left = if HAS_CAT {
        let Ok(b) = eval_node_goes_left_finite(node, &st.tree.cat_bitsets, val) else {
            return false;
        };
        b
    } else {
        eval_numerical_node_goes_left_finite(node, val)
    };

    let left_idx = node.left_child as usize;
    let right_idx = node.right_child() as usize;
    let left_node = &st.nodes[left_idx];
    let right_node = &st.nodes[right_idx];

    // Algebraic Two-Leaf Parent Fusion: combine both sibling leaves directly against parent
    // degree-`m` `coeffs` without extending polynomials to degree `m + 1`.
    if left_node.is_leaf() && right_node.is_leaf() && ((active_mask >> lf) & 1) == 0 {
        let (v_hot, v_cold, z_hot, z_cold) = if go_left {
            (
                left_node.leaf_value(),
                right_node.leaf_value(),
                st.tree.r_left[node_idx],
                st.tree.r_right[node_idx],
            )
        } else {
            (
                right_node.leaf_value(),
                left_node.leaf_value(),
                st.tree.r_right[node_idx],
                st.tree.r_left[node_idx],
            )
        };
        if z_cold != 0.0 {
            let m_next = m + 1;
            let w_next = st.beta_weights.row(m_next);
            let d_u = dot_small_inline(w_next, coeffs, m_next);
            if !d_u.is_finite() {
                return false;
            }
            st.phi_local[lf & fmask] += (v_hot * (1.0 - z_hot) - v_cold * z_cold) * d_u;

            if m > 0 {
                let a = v_hot * z_hot + v_cold * z_cold;
                let b = v_hot;
                let mut w_eff = [0.0_f64; CAP];
                for i in 0..m {
                    w_eff[i] = a * w_next[i] + b * w_next[i + 1];
                }

                let all_hot_mask = (1u64 << m) - 1;
                let s_cold_fused = if hot_mask != all_hot_mask {
                    let s_part = dot_small_inline(&w_eff, coeffs, m);
                    let fused = -(s_part + a * w_next[m] * coeffs[m]);
                    if !fused.is_finite() {
                        return false;
                    }
                    fused
                } else {
                    0.0
                };

                accumulate_unwound_features_fast(
                    st,
                    m,
                    hot_mask,
                    s_cold_fused,
                    1.0,
                    &w_eff[..m],
                    coeffs,
                );
            }
            return true;
        }
    }

    if !step_child_pd_fast::<CAP, FEAT_CAP, HAS_CAT>(
        st,
        left_idx,
        lf,
        st.tree.r_left[node_idx],
        go_left,
        m,
        active_mask,
        hot_mask,
        coeffs,
    ) {
        return false;
    }
    step_child_pd_fast::<CAP, FEAT_CAP, HAS_CAT>(
        st,
        right_idx,
        lf,
        st.tree.r_right[node_idx],
        !go_left,
        m,
        active_mask,
        hot_mask,
        coeffs,
    )
}

#[inline]
fn eval_tree_pd_fast_cap<const CAP: usize, const FEAT_CAP: usize, R: RowHandle>(
    nodes: &[TreeNode],
    tree: &CompiledShapTree,
    row: R,
    beta_weights: &BetaWeightTable,
    phi: &mut [f64],
) -> bool {
    if nodes[0].is_leaf() {
        return true;
    }
    let u_t = tree.local_to_global.len();
    let mut st = PdFastState::<CAP, FEAT_CAP> {
        nodes,
        tree,
        beta_weights,
        x_local: [0.0_f64; FEAT_CAP],
        phi_local: [0.0_f64; FEAT_CAP],
        path_lf: [0u8; CAP],
        path_z: [0.0_f64; CAP],
        feat_pos: [0u8; FEAT_CAP],
    };
    for (lf, &gf) in tree.local_to_global.iter().enumerate() {
        st.x_local[lf] = row.feature_f64(gf as usize);
    }
    let mut root_coeffs = [0.0_f64; CAP];
    root_coeffs[0] = 1.0;
    let ok = if tree.cat_bitsets.is_empty() {
        walk_pd_fast::<CAP, FEAT_CAP, false>(&mut st, 0, 0, 0, 0, &root_coeffs)
    } else {
        walk_pd_fast::<CAP, FEAT_CAP, true>(&mut st, 0, 0, 0, 0, &root_coeffs)
    };
    if ok && st.phi_local[..u_t].iter().all(|v| v.is_finite()) {
        for (lf, &gf) in tree.local_to_global.iter().enumerate().take(u_t) {
            phi[gf as usize] += st.phi_local[lf];
        }
        true
    } else {
        false
    }
}

#[inline]
fn eval_tree_pd_fast<R: RowHandle>(
    nodes: &[TreeNode],
    tree: &CompiledShapTree,
    row: R,
    beta_weights: &BetaWeightTable,
    phi: &mut [f64],
) -> bool {
    let small_feats = tree.local_to_global.len() <= 16;
    match (tree.max_depth, small_feats) {
        (0..=8, true) => eval_tree_pd_fast_cap::<9, 16, R>(nodes, tree, row, beta_weights, phi),
        (0..=8, false) => eval_tree_pd_fast_cap::<9, 64, R>(nodes, tree, row, beta_weights, phi),
        (9..=16, true) => eval_tree_pd_fast_cap::<17, 16, R>(nodes, tree, row, beta_weights, phi),
        (9..=16, false) => eval_tree_pd_fast_cap::<17, 64, R>(nodes, tree, row, beta_weights, phi),
        (_, true) => eval_tree_pd_fast_cap::<33, 16, R>(nodes, tree, row, beta_weights, phi),
        (_, false) => eval_tree_pd_fast_cap::<33, 64, R>(nodes, tree, row, beta_weights, phi),
    }
}

/// Evaluates exact Path-Dependent TreeSHAP on an [`ObliviousTree`] (`D in 1..=16`, `V == 1` or
/// `V >= 2`) using the `O(D)` hoisted `level_go_left` array and implicit complete binary tree.
#[allow(clippy::too_many_arguments)]
fn eval_oblivious_path_dependent_impl<const VECTOR: bool, R: RowHandle>(
    tree_depth: usize,
    splits: &[ObliviousSplit],
    leaf_values: &[f64],
    leaf_dim: usize,
    cat_bitsets: &[u64],
    r_left: &[f64],
    r_right: &[f64],
    row: R,
    beta_weights: &BetaWeightTable,
    scratch: &mut PdScratchRef<'_>,
    out_stride: usize,
    out_buf: &mut [f64],
) -> Result<()> {
    if tree_depth == 0 {
        return Ok(());
    }
    let mut level_go_left = [false; MAX_OBLIVIOUS_DEPTH];
    eval_oblivious_levels_goes_left(splits, cat_bitsets, row, &mut level_go_left)?;

    let num_internal = (1usize << tree_depth) - 1;
    scratch.m_lens[0] = 0;
    scratch.coeffs[0] = 1.0;
    scratch.stack[0] = PdStackEntry {
        node: 0,
        go_left: false,
        stage: 0,
    };
    let mut stack_len = 1usize;

    while stack_len > 0 {
        let depth = stack_len - 1;
        let top = scratch.stack[depth];
        let node_idx = top.node as usize;

        match top.stage {
            0 => {
                if depth == tree_depth {
                    let leaf_id = node_idx - num_internal;
                    if VECTOR {
                        let base = leaf_id * leaf_dim;
                        accumulate_leaf_vector(
                            scratch,
                            depth,
                            &leaf_values[base..base + leaf_dim],
                            out_stride,
                            beta_weights,
                            out_buf,
                        )?;
                    } else {
                        accumulate_leaf(
                            scratch,
                            depth,
                            leaf_values[leaf_id],
                            beta_weights,
                            out_buf,
                        )?;
                    }
                    stack_len -= 1;
                    continue;
                }
                let feat = splits[depth].feature;
                let go_left = level_go_left[depth];
                scratch.stack[depth].go_left = go_left;
                scratch.stack[depth].stage = 1;
                if extend_child(scratch, depth, feat, r_left[node_idx], go_left) {
                    scratch.stack[stack_len] = PdStackEntry {
                        node: (2 * node_idx + 1) as u32,
                        go_left: false,
                        stage: 0,
                    };
                    stack_len += 1;
                }
            }
            1 => {
                let feat = splits[depth].feature;
                scratch.stack[depth].stage = 2;
                if extend_child(scratch, depth, feat, r_right[node_idx], !top.go_left) {
                    scratch.stack[stack_len] = PdStackEntry {
                        node: (2 * node_idx + 2) as u32,
                        go_left: false,
                        stage: 0,
                    };
                    stack_len += 1;
                }
            }
            _ => {
                stack_len -= 1;
            }
        }
    }

    Ok(())
}

/// Evaluates exact scalar (`V == 1`) Path-Dependent TreeSHAP for a single compiled tree (`Flat`
/// or `Oblivious`) on validated row `row`, accumulating feature attributions into
/// `phi[0..n_features]` using borrowed scratch `scratch`.
pub(crate) fn eval_tree_path_dependent_ref<R: RowHandle>(
    tree: &CompiledShapTree,
    row: R,
    beta_weights: &BetaWeightTable,
    scratch: &mut PdScratchRef<'_>,
    phi: &mut [f64],
) -> Result<()> {
    debug_assert_eq!(tree.leaf_dim, 1);
    if tree.max_depth == 0 {
        return Ok(());
    }
    let nodes = match &tree.kind {
        CompiledTreeKind::Flat { nodes, .. } => nodes.as_slice(),
        CompiledTreeKind::Oblivious {
            depth,
            splits,
            leaf_values,
            ..
        } => {
            if tree.fast_pd.oblivious_bounded {
                return if *depth <= 8 {
                    eval_oblivious_pd_fast_cap::<9, R>(
                        *depth,
                        splits,
                        leaf_values,
                        &tree.cat_bitsets,
                        &tree.r_left,
                        &tree.r_right,
                        row,
                        beta_weights,
                        phi,
                    )
                } else {
                    eval_oblivious_pd_fast_cap::<17, R>(
                        *depth,
                        splits,
                        leaf_values,
                        &tree.cat_bitsets,
                        &tree.r_left,
                        &tree.r_right,
                        row,
                        beta_weights,
                        phi,
                    )
                };
            }
            return eval_oblivious_path_dependent_impl::<false, R>(
                *depth,
                splits,
                leaf_values,
                1,
                &tree.cat_bitsets,
                &tree.r_left,
                &tree.r_right,
                row,
                beta_weights,
                scratch,
                0,
                phi,
            );
        }
    };

    if !tree.fast_pd.nodes.is_empty() {
        eval_tree_pd_hot(tree, row, beta_weights, phi);
        return Ok(());
    }

    if tree.max_depth <= PD_FAST_MAX_DEPTH
        && tree.local_to_global.len() <= PD_FAST_MAX_LOCAL_FEATS
        && eval_tree_pd_fast(nodes, tree, row, beta_weights, phi)
    {
        return Ok(());
    }

    let cat_bitsets = &tree.cat_bitsets;
    let r_left = &tree.r_left;
    let r_right = &tree.r_right;

    scratch.m_lens[0] = 0;
    scratch.coeffs[0] = 1.0;
    scratch.stack[0] = PdStackEntry {
        node: 0,
        go_left: false,
        stage: 0,
    };
    let mut stack_len = 1usize;

    while stack_len > 0 {
        let depth = stack_len - 1;
        let top = scratch.stack[depth];
        let node_idx = top.node as usize;
        let node = &nodes[node_idx];

        match top.stage {
            0 => {
                if node.is_leaf() {
                    accumulate_leaf(scratch, depth, node.leaf_value(), beta_weights, phi)?;
                    stack_len -= 1;
                    continue;
                }
                let val = row.feature_f64(node.feature as usize);
                let go_left = eval_node_goes_left_finite(node, cat_bitsets, val)?;
                scratch.stack[depth].go_left = go_left;
                scratch.stack[depth].stage = 1;
                if extend_child(scratch, depth, node.feature, r_left[node_idx], go_left) {
                    scratch.stack[stack_len] = PdStackEntry {
                        node: node.left_child,
                        go_left: false,
                        stage: 0,
                    };
                    stack_len += 1;
                }
            }
            1 => {
                scratch.stack[depth].stage = 2;
                if extend_child(
                    scratch,
                    depth,
                    node.feature,
                    r_right[node_idx],
                    !top.go_left,
                ) {
                    scratch.stack[stack_len] = PdStackEntry {
                        node: node.right_child(),
                        go_left: false,
                        stage: 0,
                    };
                    stack_len += 1;
                }
            }
            _ => {
                stack_len -= 1;
            }
        }
    }

    Ok(())
}

/// Evaluates exact single-pass multi-output (`V == K >= 2`) Path-Dependent TreeSHAP for a single
/// compiled tree (`Flat` or `Oblivious`) on validated row `row`, accumulating attributions into
/// `out_row[k * out_stride + feat]` for all `k in 0..K`.
pub(crate) fn eval_tree_path_dependent_vec_ref<R: RowHandle>(
    tree: &CompiledShapTree,
    row: R,
    beta_weights: &BetaWeightTable,
    scratch: &mut PdScratchRef<'_>,
    out_stride: usize,
    out_row: &mut [f64],
) -> Result<()> {
    debug_assert!(tree.leaf_dim >= 2);
    if tree.max_depth == 0 {
        return Ok(());
    }
    let leaf_dim = tree.leaf_dim;
    let (nodes, leaf_values) = match &tree.kind {
        CompiledTreeKind::Flat { nodes, leaf_values } => (nodes.as_slice(), leaf_values.as_slice()),
        CompiledTreeKind::Oblivious {
            depth,
            splits,
            level_local_feat,
            leaf_values,
        } => {
            if *depth >= 1
                && leaf_dim <= OBLIVIOUS_PD_VEC_STACK_MAX_DIM
                && eval_oblivious_pd_vec_fast(
                    *depth,
                    splits,
                    level_local_feat,
                    &tree.local_to_global,
                    leaf_values,
                    leaf_dim,
                    &tree.cat_bitsets,
                    &tree.r_left,
                    &tree.r_right,
                    row,
                    beta_weights,
                    out_stride,
                    out_row,
                )?
            {
                return Ok(());
            }
            return eval_oblivious_path_dependent_impl::<true, R>(
                *depth,
                splits,
                leaf_values,
                leaf_dim,
                &tree.cat_bitsets,
                &tree.r_left,
                &tree.r_right,
                row,
                beta_weights,
                scratch,
                out_stride,
                out_row,
            );
        }
    };

    let cat_bitsets = &tree.cat_bitsets;
    let r_left = &tree.r_left;
    let r_right = &tree.r_right;

    scratch.m_lens[0] = 0;
    scratch.coeffs[0] = 1.0;
    scratch.stack[0] = PdStackEntry {
        node: 0,
        go_left: false,
        stage: 0,
    };
    let mut stack_len = 1usize;

    while stack_len > 0 {
        let depth = stack_len - 1;
        let top = scratch.stack[depth];
        let node_idx = top.node as usize;
        let node = &nodes[node_idx];

        match top.stage {
            0 => {
                if node.is_leaf() {
                    let lid = node.leaf_id() as usize;
                    let base = lid * leaf_dim;
                    accumulate_leaf_vector(
                        scratch,
                        depth,
                        &leaf_values[base..base + leaf_dim],
                        out_stride,
                        beta_weights,
                        out_row,
                    )?;
                    stack_len -= 1;
                    continue;
                }
                let val = row.feature_f64(node.feature as usize);
                let go_left = eval_node_goes_left_finite(node, cat_bitsets, val)?;
                scratch.stack[depth].go_left = go_left;
                scratch.stack[depth].stage = 1;
                if extend_child(scratch, depth, node.feature, r_left[node_idx], go_left) {
                    scratch.stack[stack_len] = PdStackEntry {
                        node: node.left_child,
                        go_left: false,
                        stage: 0,
                    };
                    stack_len += 1;
                }
            }
            1 => {
                scratch.stack[depth].stage = 2;
                if extend_child(
                    scratch,
                    depth,
                    node.feature,
                    r_right[node_idx],
                    !top.go_left,
                ) {
                    scratch.stack[stack_len] = PdStackEntry {
                        node: node.right_child(),
                        go_left: false,
                        stage: 0,
                    };
                    stack_len += 1;
                }
            }
            _ => {
                stack_len -= 1;
            }
        }
    }

    Ok(())
}

/// Evaluates exact Path-Dependent TreeSHAP using a [`PathDependentScratch`] workspace.
#[cfg(test)]
#[inline]
pub(crate) fn eval_tree_path_dependent<R: RowHandle>(
    tree: &CompiledShapTree,
    row: R,
    beta_weights: &BetaWeightTable,
    scratch: &mut PathDependentScratch,
    phi: &mut [f64],
) -> Result<()> {
    let mut sref = scratch.as_ref_mut();
    eval_tree_path_dependent_ref(tree, row, beta_weights, &mut sref, phi)
}

#[cfg(test)]
mod tests {
    use arborsum_core::{FlatTree, LEAF_NODE_INDEX, TreeNode, TreeNodeStat};

    use super::*;
    use crate::config::CoverSource;
    use crate::routing::compile_tree_from_stats;

    fn brute_force_path_shap(tree: &CompiledShapTree, x: &[f64]) -> Vec<f64> {
        let p = x.len();
        let n_masks = 1usize << p;
        let mut v = vec![0.0_f64; n_masks];

        fn eval_coalition(tree: &CompiledShapTree, x: &[f64], mask: usize, idx: usize) -> f64 {
            let CompiledTreeKind::Flat { nodes, .. } = &tree.kind else {
                unreachable!("flat test tree");
            };
            let node = &nodes[idx];
            if node.is_leaf() {
                return node.leaf_value();
            }
            let feat = node.feature as usize;
            if ((mask >> feat) & 1) != 0 {
                let go_left = eval_node_goes_left_finite(node, &tree.cat_bitsets, x[feat])
                    .expect("valid routing");
                let child = if go_left {
                    node.left_child as usize
                } else {
                    node.right_child() as usize
                };
                eval_coalition(tree, x, mask, child)
            } else {
                tree.r_left[idx] * eval_coalition(tree, x, mask, node.left_child as usize)
                    + tree.r_right[idx] * eval_coalition(tree, x, mask, node.right_child() as usize)
            }
        }

        for (mask, slot) in v.iter_mut().enumerate() {
            *slot = eval_coalition(tree, x, mask, 0);
        }

        let beta = BetaWeightTable::new(p);
        let w = beta.row(p);
        let mut phi = vec![0.0_f64; p];
        for (j, slot) in phi.iter_mut().enumerate() {
            let bit = 1usize << j;
            let mut sum = 0.0_f64;
            for mask in 0..n_masks {
                if (mask & bit) == 0 {
                    let s = mask.count_ones() as usize;
                    sum += w[s] * (v[mask | bit] - v[mask]);
                }
            }
            *slot = sum;
        }
        phi
    }

    #[test]
    fn repeated_feature_five_times_extreme_z_matches_brute_force_with_zero_nan() {
        // Depth-5 caterpillar splitting on feature 0 five times with extreme cover ratio 1e-15.
        let nodes = vec![
            TreeNode::numerical_split(0, 1.0, 1, 2, true, 0),
            TreeNode::numerical_split(0, 0.5, 3, 4, true, 1),
            TreeNode::leaf(10.0, 0, 1),
            TreeNode::numerical_split(0, 0.25, 5, 6, true, 2),
            TreeNode::leaf(20.0, 1, 2),
            TreeNode::numerical_split(0, 0.125, 7, 8, true, 3),
            TreeNode::leaf(30.0, 2, 3),
            TreeNode::numerical_split(0, 0.0625, 9, 10, true, 4),
            TreeNode::leaf(40.0, 3, 4),
            TreeNode::leaf(50.0, 4, 5),
            TreeNode::leaf(60.0, 5, 5),
        ];
        // Make leaf 9 cover = 1.0 and leaf 2 cover = 1e15 so z_e ratios hit ~1e-15!
        let stats = vec![
            TreeNodeStat {
                sum_hess: 1.0,
                base_value: 0.0,
                split_gain: 1.0,
                sample_count: 10,
                parent: LEAF_NODE_INDEX,
            },
            TreeNodeStat {
                sum_hess: 1.0,
                base_value: 0.0,
                split_gain: 1.0,
                sample_count: 5,
                parent: 0,
            },
            TreeNodeStat {
                sum_hess: 1e15,
                base_value: 10.0,
                split_gain: 0.0,
                sample_count: 5,
                parent: 0,
            },
            TreeNodeStat {
                sum_hess: 1.0,
                base_value: 0.0,
                split_gain: 1.0,
                sample_count: 4,
                parent: 1,
            },
            TreeNodeStat {
                sum_hess: 1e6,
                base_value: 20.0,
                split_gain: 0.0,
                sample_count: 1,
                parent: 1,
            },
            TreeNodeStat {
                sum_hess: 1.0,
                base_value: 0.0,
                split_gain: 1.0,
                sample_count: 3,
                parent: 3,
            },
            TreeNodeStat {
                sum_hess: 1e3,
                base_value: 30.0,
                split_gain: 0.0,
                sample_count: 1,
                parent: 3,
            },
            TreeNodeStat {
                sum_hess: 1.0,
                base_value: 0.0,
                split_gain: 1.0,
                sample_count: 2,
                parent: 5,
            },
            TreeNodeStat {
                sum_hess: 10.0,
                base_value: 40.0,
                split_gain: 0.0,
                sample_count: 1,
                parent: 5,
            },
            TreeNodeStat {
                sum_hess: 1.0,
                base_value: 50.0,
                split_gain: 0.0,
                sample_count: 1,
                parent: 7,
            },
            TreeNodeStat {
                sum_hess: 2.0,
                base_value: 60.0,
                split_gain: 0.0,
                sample_count: 1,
                parent: 7,
            },
        ];
        let tree = FlatTree::try_new(3, &nodes, Some(stats), Vec::new()).expect("tree");
        let compiled = compile_tree_from_stats(&tree, 0, CoverSource::SumHess).expect("compile");
        let beta = BetaWeightTable::new(compiled.max_depth);
        let mut scratch = PathDependentScratch::new(compiled.max_depth);

        for x0 in [0.01, 0.1, 0.2, 0.4, 0.8, 2.0] {
            let x = [x0, 99.0, -5.0];
            let mut phi = vec![0.0; 3];
            eval_tree_path_dependent(&compiled, x.as_slice(), &beta, &mut scratch, &mut phi)
                .expect("eval");
            let oracle = brute_force_path_shap(&compiled, &x);
            for j in 0..3 {
                assert!(phi[j].is_finite(), "NaN/inf for x0={x0}, feat {j}");
                assert!(
                    (phi[j] - oracle[j]).abs() < 1e-12,
                    "x0={x0}, feat {j}: got {}, oracle {}",
                    phi[j],
                    oracle[j]
                );
            }
            assert_eq!(phi[1].to_bits(), 0);
            assert_eq!(phi[2].to_bits(), 0);
        }
    }

    #[test]
    fn near_f64_max_two_leaf_parent_fails_closed_into_per_leaf_fallback_without_partial_mutation() {
        // Depth-2 tree with two-leaf parent under root (`f0 -> (leaf 0, f1 -> (leaf +1.5e308, leaf -1.5e308))`)
        // where fused `w_eff` / `v_hot*(1-z_hot) - v_cold*z_cold` can overflow `f64::MAX` (`1.797e308`),
        // verifying `eval_tree_pd_fast_cap` fails closed without partial `phi` mutation into the
        // iterative fallback.
        let big = 1.5e308_f64;
        let nodes = vec![
            TreeNode::numerical_split(0, 0.0, 1, 2, true, 0),
            TreeNode::leaf(0.0, 0, 1),
            TreeNode::numerical_split(1, 0.0, 3, 4, true, 1),
            TreeNode::leaf(big, 1, 2),
            TreeNode::leaf(-big, 2, 2),
        ];
        let stats = vec![
            TreeNodeStat {
                sum_hess: 10.0,
                base_value: 0.0,
                split_gain: 1.0,
                sample_count: 10,
                parent: LEAF_NODE_INDEX,
            },
            TreeNodeStat {
                sum_hess: 5.0,
                base_value: 0.0,
                split_gain: 0.0,
                sample_count: 5,
                parent: 0,
            },
            TreeNodeStat {
                sum_hess: 5.0,
                base_value: 0.0,
                split_gain: 1.0,
                sample_count: 5,
                parent: 0,
            },
            TreeNodeStat {
                sum_hess: 2.5,
                base_value: big,
                split_gain: 0.0,
                sample_count: 2,
                parent: 2,
            },
            TreeNodeStat {
                sum_hess: 2.5,
                base_value: -big,
                split_gain: 0.0,
                sample_count: 3,
                parent: 2,
            },
        ];
        let tree = FlatTree::try_new(2, &nodes, Some(stats), Vec::new()).expect("tree");
        let mut compiled = compile_tree_from_stats(&tree, 0, CoverSource::SumHess).expect("comp");
        let beta = BetaWeightTable::new(compiled.max_depth);
        let mut scratch = PathDependentScratch::new(compiled.max_depth);

        for x in [[-1.0_f64, -1.0], [1.0, -1.0], [1.0, 1.0]] {
            let mut phi = [0.0_f64; 2];
            eval_tree_path_dependent(&compiled, x.as_slice(), &beta, &mut scratch, &mut phi)
                .expect("eval near f64::MAX");
            let oracle = brute_force_path_shap(&compiled, &x);
            for j in 0..2 {
                assert!(phi[j].is_finite(), "x={x:?} j={j} got {}", phi[j]);
                assert!((phi[j] - oracle[j]).abs() <= 1e-12 * big);
            }
        }

        // Force intermediate fused overflow (`z_hot = 0.1, z_cold = 0.9` -> `2.7e308 > f64::MAX`)
        // while keeping `phi_0` prior accumulation to verify zero double-accumulation on fallback.
        compiled.r_left[2] = 0.1;
        compiled.r_right[2] = 0.9;
        let mut phi_fb = [1.0_f64, 2.0_f64];
        let CompiledTreeKind::Flat { nodes, .. } = &compiled.kind else {
            unreachable!("flat test tree");
        };
        assert!(
            !eval_tree_pd_fast(
                nodes,
                &compiled,
                [1.0_f64, -1.0].as_slice(),
                &beta,
                &mut phi_fb
            ),
            "must fail closed when fused sum overflows f64::MAX"
        );
        assert_eq!(
            phi_fb,
            [1.0_f64, 2.0_f64],
            "phi must remain untouched on fail-closed exit"
        );
    }
}
