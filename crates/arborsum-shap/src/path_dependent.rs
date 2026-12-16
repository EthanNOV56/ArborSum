//! Algorithm 1: 100% division-by-`z_k`-free exact Path-Dependent TreeSHAP (`O(T * L * D^2)`).
//!
//! Resolves `M7-Trap-SHAP-01` (repeated-feature hot-path `UNWIND + EXTEND` with immutable
//! per-depth stack frames) and `M7-Trap-SHAP-02` (unscaled polynomial formulation eliminating
//! all divisions by `zero_fraction` `z_k` in both `EXTEND` and leaf `UNWIND_SUM`).

use arborsum_core::Result;

use crate::routing::{BetaWeightTable, CompiledShapTree, RowHandle, eval_node_goes_left_finite};

/// Maximum tree depth eligible for zero-allocation stack single-row Path-Dependent scratch.
pub(crate) const PD_STACK_MAX_DEPTH: usize = 16;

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
) {
    let m = scratch.m_lens[depth];
    if m == 0 {
        return;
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
        let mut dot = 0.0_f64;
        for i in 0..m {
            dot += w_row[i] * c[i];
        }
        -v_leaf * dot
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
}

/// Evaluates exact Path-Dependent TreeSHAP for a single compiled tree on validated row `row`,
/// accumulating feature attributions into `phi[0..n_features]` using borrowed scratch `scratch`.
pub(crate) fn eval_tree_path_dependent_ref<R: RowHandle>(
    tree: &CompiledShapTree,
    row: R,
    beta_weights: &BetaWeightTable,
    scratch: &mut PdScratchRef<'_>,
    phi: &mut [f64],
) -> Result<()> {
    if tree.max_depth == 0 {
        return Ok(());
    }

    let nodes = &tree.nodes;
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
                    accumulate_leaf(scratch, depth, node.leaf_value(), beta_weights, phi);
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
            let node = &tree.nodes[idx];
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
}
