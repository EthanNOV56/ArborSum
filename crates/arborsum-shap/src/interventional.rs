//! Algorithm 3: Exact Interventional TreeSHAP (Lundberg et al., Nature MI 2020 Alg. 3).
//!
//! Computes exact interventional Shapley values for the coalition game
//! `v_x^int(S) = (1 / M) * sum_{m=0}^{M-1} f(x_S, z^(m)_{~S})` over an empirical reference
//! background dataset `Z`, requiring zero `TreeNodeStat` metadata on `TreeEnsemble` (so imported
//! XGBoost `.json` trees with `stats == None` are explained natively with `< 1e-12` parity vs the
//! exact `2^p` coalition oracle).

use arborsum_core::{MAX_OBLIVIOUS_DEPTH, ObliviousSplit, Result};

use crate::routing::{
    BetaWeightTable, CompiledShapTree, CompiledTreeKind, RowHandle, eval_node_goes_left_finite,
    eval_oblivious_levels_goes_left, eval_oblivious_split_goes_left_finite,
};

/// Maximum tree depth eligible for zero-allocation stack single-row interventional scratch.
pub(crate) const INT_STACK_MAX_DEPTH: usize = 32;

/// Maximum per-tree distinct feature count eligible for stack single-row interventional scratch.
pub(crate) const INT_STACK_MAX_FEATS: usize = 128;

/// Maximum vector-leaf output dimension eligible for stack single-row oblivious interventional
/// scratch (`MAX_OBLIVIOUS_DEPTH * INT_VEC_STACK_MAX_DIM = 256` `f64`s = `2 KiB`).
pub(crate) const INT_VEC_STACK_MAX_DIM: usize = 16;

/// Iterative DFS stack frame for exact Interventional TreeSHAP.
#[derive(Clone, Copy, Debug)]
pub(crate) struct IntStackFrame {
    node: u32,
    local_feat: u32,
    c_z: u32,
    stage: u8,
}

impl IntStackFrame {
    pub(crate) const EMPTY: Self = Self {
        node: 0,
        local_feat: 0,
        c_z: 0,
        stage: 0,
    };
}

/// Borrowed slice workspace for zero-allocation Interventional TreeSHAP (stack- or heap-backed).
pub(crate) struct IntScratchRef<'a> {
    pub feat_state: &'a mut [u8],
    pub pos_feats: &'a mut [u32],
    pub neg_feats: &'a mut [u32],
    pub x_local: &'a mut [f64],
    pub phi_local: &'a mut [f64],
    pub stack: &'a mut [IntStackFrame],
}

/// Pre-allocated per-thread scratch workspace for zero-allocation batch Interventional TreeSHAP.
#[derive(Clone, Debug)]
pub(crate) struct InterventionalScratch {
    max_depth: usize,
    max_tree_features: usize,
    max_leaf_dim: usize,
    feat_state: Vec<u8>,
    pos_feats: Vec<u32>,
    neg_feats: Vec<u32>,
    x_local: Vec<f64>,
    phi_local: Vec<f64>,
    stack: Vec<IntStackFrame>,
}

impl InterventionalScratch {
    /// Allocates reusable buffers sized for `max_depth`, `max_tree_features`, and `max_leaf_dim`.
    pub(crate) fn new(max_depth: usize, max_tree_features: usize, max_leaf_dim: usize) -> Self {
        let frames = max_depth + 1;
        let feat_cap = max_tree_features.max(1);
        let leaf_dim = max_leaf_dim.max(1);
        let phi_local = if leaf_dim > 1 {
            vec![0.0_f64; feat_cap.clamp(1, MAX_OBLIVIOUS_DEPTH) * leaf_dim]
        } else {
            Vec::new()
        };
        Self {
            max_depth,
            max_tree_features,
            max_leaf_dim: leaf_dim,
            feat_state: vec![0u8; feat_cap],
            pos_feats: vec![0u32; frames],
            neg_feats: vec![0u32; frames],
            x_local: vec![0.0_f64; feat_cap],
            phi_local,
            stack: vec![IntStackFrame::EMPTY; frames],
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
            feat_state: &mut self.feat_state,
            pos_feats: &mut self.pos_feats,
            neg_feats: &mut self.neg_feats,
            x_local: &mut self.x_local,
            phi_local: &mut self.phi_local,
            stack: &mut self.stack,
        }
    }
}

/// Evaluates exact Interventional TreeSHAP on an [`ObliviousTree`] (`D in 1..=16`, `V == 1` or
/// `V >= 2`, requiring zero `ObliviousLeafStat`) via zero-allocation Gray-code coalition walk.
#[allow(clippy::too_many_arguments)]
fn eval_oblivious_interventional_impl<const VECTOR: bool, R: RowHandle>(
    depth: usize,
    splits: &[ObliviousSplit],
    level_local_feat: &[u32],
    leaf_values: &[f64],
    leaf_dim: usize,
    cat_bitsets: &[u64],
    local_to_global: &[u32],
    row: R,
    background_f64: &[f64],
    n_bg: usize,
    n_features: usize,
    beta_weights: &BetaWeightTable,
    phi_local_scratch: &mut [f64],
    out_stride: usize,
    out_buf: &mut [f64],
) -> Result<()> {
    let u_t = local_to_global.len();
    if depth == 0 || u_t == 0 {
        return Ok(());
    }

    let mut dir_x = [false; MAX_OBLIVIOUS_DEPTH];
    eval_oblivious_levels_goes_left(splits, cat_bitsets, row, &mut dir_x)?;

    let inv_m = 1.0 / (n_bg as f64);
    let mut scalar_phi_local = [0.0_f64; MAX_OBLIVIOUS_DEPTH];
    let phi_local: &mut [f64] = if VECTOR {
        let buf = &mut phi_local_scratch[..u_t * leaf_dim];
        buf.fill(0.0);
        buf
    } else {
        &mut scalar_phi_local[..u_t]
    };

    for m_idx in 0..n_bg {
        let z_row = &background_f64[m_idx * n_features..(m_idx + 1) * n_features];

        let mut mask_z = 0usize;
        let mut flip_lf = [0u16; MAX_OBLIVIOUS_DEPTH];
        for lvl in 0..depth {
            let split = &splits[lvl];
            let go_left_z = eval_oblivious_split_goes_left_finite(
                split,
                cat_bitsets,
                z_row[split.feature as usize],
            )?;
            let bit_pos = depth - 1 - lvl;
            if !go_left_z {
                mask_z |= 1usize << bit_pos;
            }
            if dir_x[lvl] != go_left_z {
                flip_lf[level_local_feat[lvl] as usize] |= 1u16 << bit_pos;
            }
        }

        let mut diff_lf = [0u8; MAX_OBLIVIOUS_DEPTH];
        let mut diff_flip = [0u16; MAX_OBLIVIOUS_DEPTH];
        let mut d = 0usize;
        for (lf, &fl) in flip_lf.iter().enumerate().take(u_t) {
            if fl != 0 {
                diff_lf[d] = lf as u8;
                diff_flip[d] = fl;
                d += 1;
            }
        }
        if d == 0 {
            continue;
        }

        let w_d = beta_weights.row(d);
        let full_mask: u32 = (1u32 << d) - 1;
        let total_states: u32 = 1u32 << d;
        let mut a_mask: u32 = 0;
        let mut leaf_idx = mask_z;
        let mut pop: usize = 0;

        for s in 0..total_states {
            if VECTOR {
                let v_slice = &leaf_values[leaf_idx * leaf_dim..(leaf_idx + 1) * leaf_dim];
                if pop > 0 {
                    let w_pos = inv_m * w_d[pop - 1];
                    let mut pmask = a_mask;
                    while pmask != 0 {
                        let r = pmask.trailing_zeros() as usize;
                        let base = (diff_lf[r] as usize) * leaf_dim;
                        for k in 0..leaf_dim {
                            phi_local[base + k] += v_slice[k] * w_pos;
                        }
                        pmask &= pmask - 1;
                    }
                }
                if pop < d {
                    let w_neg = -inv_m * w_d[pop];
                    let mut nmask = (!a_mask) & full_mask;
                    while nmask != 0 {
                        let r = nmask.trailing_zeros() as usize;
                        let base = (diff_lf[r] as usize) * leaf_dim;
                        for k in 0..leaf_dim {
                            phi_local[base + k] += v_slice[k] * w_neg;
                        }
                        nmask &= nmask - 1;
                    }
                }
            } else {
                let v = leaf_values[leaf_idx] * inv_m;
                if pop > 0 {
                    let contrib_pos = v * w_d[pop - 1];
                    let mut pmask = a_mask;
                    while pmask != 0 {
                        let r = pmask.trailing_zeros() as usize;
                        phi_local[diff_lf[r] as usize] += contrib_pos;
                        pmask &= pmask - 1;
                    }
                }
                if pop < d {
                    let contrib_neg = -v * w_d[pop];
                    let mut nmask = (!a_mask) & full_mask;
                    while nmask != 0 {
                        let r = nmask.trailing_zeros() as usize;
                        phi_local[diff_lf[r] as usize] += contrib_neg;
                        nmask &= nmask - 1;
                    }
                }
            }

            let next_s = s + 1;
            if next_s < total_states {
                let r = next_s.trailing_zeros() as usize;
                let bit = 1u32 << r;
                leaf_idx ^= diff_flip[r] as usize;
                if (a_mask & bit) == 0 {
                    a_mask |= bit;
                    pop += 1;
                } else {
                    a_mask &= !bit;
                    pop -= 1;
                }
            }
        }
    }

    if VECTOR {
        for (lf, &gf_u32) in local_to_global.iter().enumerate() {
            let gf = gf_u32 as usize;
            let base = lf * leaf_dim;
            for k in 0..leaf_dim {
                out_buf[k * out_stride + gf] += phi_local[base + k];
            }
        }
    } else {
        for (lf, &gf_u32) in local_to_global.iter().enumerate() {
            out_buf[gf_u32 as usize] += phi_local[lf];
        }
    }

    Ok(())
}

/// Evaluates exact scalar (`V == 1`) Interventional TreeSHAP for `tree` (`Flat` or `Oblivious`)
/// on validated foreground row `row` across all `n_bg` contiguous row-major `f64` background rows
/// `background_f64` (`len == n_bg * n_features`), accumulating attributions into `phi[0..n_features]`.
#[allow(clippy::too_many_arguments)]
pub(crate) fn eval_tree_interventional<R: RowHandle>(
    tree: &CompiledShapTree,
    row: R,
    background_f64: &[f64],
    n_bg: usize,
    n_features: usize,
    beta_weights: &BetaWeightTable,
    scratch: &mut IntScratchRef<'_>,
    phi: &mut [f64],
) -> Result<()> {
    debug_assert_eq!(tree.leaf_dim, 1);
    if tree.max_depth == 0 || tree.local_to_global.is_empty() {
        return Ok(());
    }

    let nodes = match &tree.kind {
        CompiledTreeKind::Flat { nodes, .. } => nodes.as_slice(),
        CompiledTreeKind::Oblivious {
            depth,
            splits,
            level_local_feat,
            leaf_values,
        } => {
            return eval_oblivious_interventional_impl::<false, R>(
                *depth,
                splits,
                level_local_feat,
                leaf_values,
                1,
                &tree.cat_bitsets,
                &tree.local_to_global,
                row,
                background_f64,
                n_bg,
                n_features,
                beta_weights,
                scratch.phi_local,
                0,
                phi,
            );
        }
    };

    let cat_bitsets = &tree.cat_bitsets;
    let local_feats = &tree.local_feat;
    let local_to_global = &tree.local_to_global;
    let inv_m = 1.0 / (n_bg as f64);

    // Gather foreground row values once for the tree's `U_t` active features so `ColMajor` / `Csr`
    // views perform at most one lookup per active feature across all `M` background rows.
    for (lf, &gf) in local_to_global.iter().enumerate() {
        scratch.x_local[lf] = row.feature_f64(gf as usize);
    }

    for m_idx in 0..n_bg {
        let z_row = &background_f64[m_idx * n_features..(m_idx + 1) * n_features];

        let mut stack_len = 1usize;
        let mut pos_len = 0usize;
        let mut neg_len = 0usize;
        scratch.stack[0] = IntStackFrame {
            node: 0,
            local_feat: 0,
            c_z: 0,
            stage: 0,
        };

        while stack_len > 0 {
            let top_idx = stack_len - 1;
            let top = scratch.stack[top_idx];

            match top.stage {
                0 => {
                    let mut cur = top.node as usize;
                    loop {
                        let node = &nodes[cur];
                        if node.is_leaf() {
                            let m = pos_len + neg_len;
                            if m > 0 {
                                let v = node.leaf_value() * inv_m;
                                let w_row = beta_weights.row(m);
                                if pos_len > 0 {
                                    let contrib_pos = v * w_row[pos_len - 1];
                                    for &lf in &scratch.pos_feats[..pos_len] {
                                        phi[local_to_global[lf as usize] as usize] += contrib_pos;
                                    }
                                }
                                if neg_len > 0 {
                                    let contrib_neg = -v * w_row[pos_len];
                                    for &lf in &scratch.neg_feats[..neg_len] {
                                        phi[local_to_global[lf as usize] as usize] += contrib_neg;
                                    }
                                }
                            }
                            stack_len -= 1;
                            break;
                        }

                        let lf = local_feats[cur];
                        let x_val = scratch.x_local[lf as usize];
                        let z_val = z_row[node.feature as usize];

                        let go_left_x = match eval_node_goes_left_finite(node, cat_bitsets, x_val) {
                            Ok(gl) => gl,
                            Err(e) => {
                                unwind_feat_state(scratch, pos_len, neg_len);
                                return Err(e);
                            }
                        };
                        let go_left_z = match eval_node_goes_left_finite(node, cat_bitsets, z_val) {
                            Ok(gl) => gl,
                            Err(e) => {
                                unwind_feat_state(scratch, pos_len, neg_len);
                                return Err(e);
                            }
                        };

                        let c_x = if go_left_x {
                            node.left_child
                        } else {
                            node.right_child()
                        };
                        let c_z = if go_left_z {
                            node.left_child
                        } else {
                            node.right_child()
                        };

                        if c_x == c_z {
                            cur = c_x as usize;
                            continue;
                        }

                        match scratch.feat_state[lf as usize] {
                            1 => {
                                cur = c_x as usize;
                                continue;
                            }
                            2 => {
                                cur = c_z as usize;
                                continue;
                            }
                            _ => {
                                scratch.feat_state[lf as usize] = 1;
                                scratch.pos_feats[pos_len] = lf;
                                pos_len += 1;

                                scratch.stack[top_idx].local_feat = lf;
                                scratch.stack[top_idx].c_z = c_z;
                                scratch.stack[top_idx].stage = 1;

                                scratch.stack[stack_len] = IntStackFrame {
                                    node: c_x,
                                    local_feat: 0,
                                    c_z: 0,
                                    stage: 0,
                                };
                                stack_len += 1;
                                break;
                            }
                        }
                    }
                }
                1 => {
                    pos_len -= 1;
                    let lf = top.local_feat;
                    scratch.feat_state[lf as usize] = 2;
                    scratch.neg_feats[neg_len] = lf;
                    neg_len += 1;

                    scratch.stack[top_idx].stage = 2;
                    scratch.stack[stack_len] = IntStackFrame {
                        node: top.c_z,
                        local_feat: 0,
                        c_z: 0,
                        stage: 0,
                    };
                    stack_len += 1;
                }
                _ => {
                    neg_len -= 1;
                    scratch.feat_state[top.local_feat as usize] = 0;
                    stack_len -= 1;
                }
            }
        }
    }

    Ok(())
}

/// Evaluates exact single-pass multi-output (`V == K >= 2`) Interventional TreeSHAP for `tree`
/// (`Flat` or `Oblivious`) on validated foreground row `row` across all `n_bg` background rows,
/// accumulating attributions into `out_row[k * out_stride + feat]` for all `k in 0..K`.
#[allow(clippy::too_many_arguments)]
pub(crate) fn eval_tree_interventional_vec<R: RowHandle>(
    tree: &CompiledShapTree,
    row: R,
    background_f64: &[f64],
    n_bg: usize,
    n_features: usize,
    beta_weights: &BetaWeightTable,
    scratch: &mut IntScratchRef<'_>,
    out_stride: usize,
    out_row: &mut [f64],
) -> Result<()> {
    debug_assert!(tree.leaf_dim >= 2);
    if tree.max_depth == 0 || tree.local_to_global.is_empty() {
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
            return eval_oblivious_interventional_impl::<true, R>(
                *depth,
                splits,
                level_local_feat,
                leaf_values,
                leaf_dim,
                &tree.cat_bitsets,
                &tree.local_to_global,
                row,
                background_f64,
                n_bg,
                n_features,
                beta_weights,
                scratch.phi_local,
                out_stride,
                out_row,
            );
        }
    };

    let cat_bitsets = &tree.cat_bitsets;
    let local_feats = &tree.local_feat;
    let local_to_global = &tree.local_to_global;
    let inv_m = 1.0 / (n_bg as f64);

    for (lf, &gf) in local_to_global.iter().enumerate() {
        scratch.x_local[lf] = row.feature_f64(gf as usize);
    }

    for m_idx in 0..n_bg {
        let z_row = &background_f64[m_idx * n_features..(m_idx + 1) * n_features];

        let mut stack_len = 1usize;
        let mut pos_len = 0usize;
        let mut neg_len = 0usize;
        scratch.stack[0] = IntStackFrame {
            node: 0,
            local_feat: 0,
            c_z: 0,
            stage: 0,
        };

        while stack_len > 0 {
            let top_idx = stack_len - 1;
            let top = scratch.stack[top_idx];

            match top.stage {
                0 => {
                    let mut cur = top.node as usize;
                    loop {
                        let node = &nodes[cur];
                        if node.is_leaf() {
                            let m = pos_len + neg_len;
                            if m > 0 {
                                let lid = node.leaf_id() as usize;
                                let v_slice = &leaf_values[lid * leaf_dim..(lid + 1) * leaf_dim];
                                let w_row = beta_weights.row(m);
                                if pos_len > 0 {
                                    let w_pos = inv_m * w_row[pos_len - 1];
                                    for &lf in &scratch.pos_feats[..pos_len] {
                                        let gf = local_to_global[lf as usize] as usize;
                                        for k in 0..leaf_dim {
                                            out_row[k * out_stride + gf] += v_slice[k] * w_pos;
                                        }
                                    }
                                }
                                if neg_len > 0 {
                                    let w_neg = -inv_m * w_row[pos_len];
                                    for &lf in &scratch.neg_feats[..neg_len] {
                                        let gf = local_to_global[lf as usize] as usize;
                                        for k in 0..leaf_dim {
                                            out_row[k * out_stride + gf] += v_slice[k] * w_neg;
                                        }
                                    }
                                }
                            }
                            stack_len -= 1;
                            break;
                        }

                        let lf = local_feats[cur];
                        let x_val = scratch.x_local[lf as usize];
                        let z_val = z_row[node.feature as usize];

                        let go_left_x = match eval_node_goes_left_finite(node, cat_bitsets, x_val) {
                            Ok(gl) => gl,
                            Err(e) => {
                                unwind_feat_state(scratch, pos_len, neg_len);
                                return Err(e);
                            }
                        };
                        let go_left_z = match eval_node_goes_left_finite(node, cat_bitsets, z_val) {
                            Ok(gl) => gl,
                            Err(e) => {
                                unwind_feat_state(scratch, pos_len, neg_len);
                                return Err(e);
                            }
                        };

                        let c_x = if go_left_x {
                            node.left_child
                        } else {
                            node.right_child()
                        };
                        let c_z = if go_left_z {
                            node.left_child
                        } else {
                            node.right_child()
                        };

                        if c_x == c_z {
                            cur = c_x as usize;
                            continue;
                        }

                        match scratch.feat_state[lf as usize] {
                            1 => {
                                cur = c_x as usize;
                                continue;
                            }
                            2 => {
                                cur = c_z as usize;
                                continue;
                            }
                            _ => {
                                scratch.feat_state[lf as usize] = 1;
                                scratch.pos_feats[pos_len] = lf;
                                pos_len += 1;

                                scratch.stack[top_idx].local_feat = lf;
                                scratch.stack[top_idx].c_z = c_z;
                                scratch.stack[top_idx].stage = 1;

                                scratch.stack[stack_len] = IntStackFrame {
                                    node: c_x,
                                    local_feat: 0,
                                    c_z: 0,
                                    stage: 0,
                                };
                                stack_len += 1;
                                break;
                            }
                        }
                    }
                }
                1 => {
                    pos_len -= 1;
                    let lf = top.local_feat;
                    scratch.feat_state[lf as usize] = 2;
                    scratch.neg_feats[neg_len] = lf;
                    neg_len += 1;

                    scratch.stack[top_idx].stage = 2;
                    scratch.stack[stack_len] = IntStackFrame {
                        node: top.c_z,
                        local_feat: 0,
                        c_z: 0,
                        stage: 0,
                    };
                    stack_len += 1;
                }
                _ => {
                    neg_len -= 1;
                    scratch.feat_state[top.local_feat as usize] = 0;
                    stack_len -= 1;
                }
            }
        }
    }

    Ok(())
}

/// Restores `feat_state` back to all-zeros on early error exit so scratch remains reusable.
#[cold]
fn unwind_feat_state(scratch: &mut IntScratchRef<'_>, pos_len: usize, neg_len: usize) {
    for &lf in &scratch.pos_feats[..pos_len] {
        scratch.feat_state[lf as usize] = 0;
    }
    for &lf in &scratch.neg_feats[..neg_len] {
        scratch.feat_state[lf as usize] = 0;
    }
}

#[cfg(test)]
mod tests {
    use arborsum_core::{FlatTree, PostTransform, TreeEnsemble, TreeNode};

    use super::*;
    use crate::routing::compile_tree_for_interventional;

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
        let compiled = compile_tree_for_interventional(&tree);
        let ens =
            TreeEnsemble::try_new(4, vec![0.25], PostTransform::Identity, vec![tree]).expect("ens");

        let bg = [
            0.0, -1.0, 0.5, 9.0, // row 0
            1.0, 2.0, -0.5, 8.0, // row 1
            2.0, 0.5, 1.0, 7.0, // row 2
            0.2, 0.1, 0.0, 6.0, // row 3
        ];
        let x = [1.8, -0.5, 0.3, -4.0];

        let beta = BetaWeightTable::new(compiled.max_depth);
        let mut scratch =
            InterventionalScratch::new(compiled.max_depth, compiled.local_to_global.len(), 1);
        let mut phi = vec![0.0_f64; 4];
        let mut sref = scratch.as_ref_mut();
        eval_tree_interventional(
            &compiled,
            x.as_slice(),
            &bg,
            4,
            4,
            &beta,
            &mut sref,
            &mut phi,
        )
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
