//! Algorithm 2: Exact Gauss-Legendre Quadrature Linear TreeSHAP (`O(T * L * ceil(D / 2))`)
//! and Conditioned Linear TreeSHAP Pairwise Interactions (`O(T * U_f * L * ceil(D / 2))`).
//!
//! Resolves `M7-Trap-SHAP-03` by replacing ill-conditioned Vandermonde polynomial interpolation
//! (`kappa(V_D) ~ 2^(2D)`) with positive-weight Gauss-Legendre quadrature on `[0, 1]`
//! (`kappa = sum |w_q| / sum w_q = 1.0` across all depths `D >= 1`) and analytically cancelling
//! `z_prev * z_e` on hot-to-cold divergence edges (`delta_e[q] = -1 / ((1 - u_q) * g_prev)`).

use arborsum_core::kernels::dot;
use arborsum_core::kernels::shap_simd::{
    FixedGlSimdRule, LIN_SIMD_FLAG_DEFAULT_LEFT, LIN_SIMD_FLAG_LEFT_Z_ZERO,
    LIN_SIMD_FLAG_RIGHT_Z_ZERO, LIN_SIMD_FLAG_STRICT_LT, LinearSimdNode, ObliviousLinearSimdView,
    ShapFeatureCond, eval_linear_hot_interactions_simd, eval_linear_hot_tree_simd,
    eval_oblivious_linear_vec_batch4_simd, eval_oblivious_linear_vec_bounded_simd,
    eval_oblivious_linear_vec_simd, finalize_interactions_matrix_simd, resolve_shap_backend,
    shap_inter_propagate_ancestors, shap_quad_add_in_place, shap_quad_dot_checked,
    shap_quad_hadamard_into, shap_quad_scale_add_in_place, shap_quad_scale_into,
    shap_quad_scale_mul_into, shap_vec_contract_quad_add, shap_vec_outer_init,
};
use arborsum_core::{ArborError, KernelBackend, MAX_OBLIVIOUS_DEPTH, Result, TreeNode};

use crate::routing::{
    CompiledShapTree, CompiledTreeKind, MatrixRows, RowHandle, eval_node_goes_left_finite,
    eval_numerical_node_goes_left_finite, eval_oblivious_levels_goes_left,
};

// ---------------------------------------------------------------------------
// Exact 53-bit Gauss-Legendre Quadrature Tables on [0, 1] for D <= 64
// ---------------------------------------------------------------------------

/// Precomputed Gauss-Legendre rule on `[0, 1]` storing full-precision `u`, `1 - u`,
/// `-1 / (1 - u)`, and `w`.
type FixedGlRule<const N: usize> = FixedGlSimdRule<N>;

/// Expands the lower half (`u_half` in `(0, 0.5)`) of an even-order symmetric Gauss-Legendre rule
/// into full-precision `[u, 1 - u, -1 / (1 - u), w]` arrays without `1.0 - u_hi` cancellation
/// near `u = 1`.
const fn expand_even_gl<const HALF: usize, const FULL: usize>(
    u_half: [f64; HALF],
    w_half: [f64; HALF],
) -> FixedGlRule<FULL> {
    let mut u = [0.0_f64; FULL];
    let mut one_minus_u = [0.0_f64; FULL];
    let mut neg_inv_one_minus_u = [0.0_f64; FULL];
    let mut w = [0.0_f64; FULL];
    let mut i = 0usize;
    while i < HALF {
        let u_lo = u_half[i];
        let u_hi = 1.0 - u_lo;
        let wi = w_half[i];
        u[i] = u_lo;
        one_minus_u[i] = u_hi;
        neg_inv_one_minus_u[i] = -1.0 / u_hi;
        w[i] = wi;
        let mirror = FULL - 1 - i;
        u[mirror] = u_hi;
        one_minus_u[mirror] = u_lo;
        neg_inv_one_minus_u[mirror] = -1.0 / u_lo;
        w[mirror] = wi;
        i += 1;
    }
    FixedGlRule {
        u,
        one_minus_u,
        neg_inv_one_minus_u,
        w,
    }
}

const GL_1: FixedGlRule<1> = FixedGlRule {
    u: [0.5],
    one_minus_u: [0.5],
    neg_inv_one_minus_u: [-2.0],
    w: [1.0],
};

const GL_2: FixedGlRule<2> = expand_even_gl([2.113_248_654_051_871e-1], [0.5]);

const GL_4: FixedGlRule<4> = expand_even_gl(
    [6.943_184_420_297_371e-2, 3.300_094_782_075_718_7e-1],
    [1.739_274_225_687_269_2e-1, 3.260_725_774_312_730_5e-1],
);

const GL_8: FixedGlRule<8> = expand_even_gl(
    [
        1.985_507_175_123_188_4e-2,
        1.016_667_612_931_866_4e-1,
        2.372_337_950_418_355e-1,
        4.082_826_787_521_751e-1,
    ],
    [
        5.061_426_814_518_813e-2,
        1.111_905_172_266_872_4e-1,
        1.568_533_229_389_436_4e-1,
        1.813_418_916_891_81e-1,
    ],
);

const GL_16: FixedGlRule<16> = expand_even_gl(
    [
        5.299_532_504_175_033e-3,
        2.771_248_846_338_371e-2,
        6.718_439_880_608_412e-2,
        1.222_977_958_224_984_9e-1,
        1.910_618_777_986_781_2e-1,
        2.709_916_111_713_863e-1,
        3.591_982_246_103_705_4e-1,
        4.524_937_450_811_813e-1,
    ],
    [
        1.357_622_970_587_704_8e-2,
        3.112_676_196_932_394_7e-2,
        4.757_925_584_124_639e-2,
        6.231_448_562_776_694e-2,
        7.479_799_440_828_837e-2,
        8.457_825_969_750_127e-2,
        9.130_170_752_246_179e-2,
        9.472_530_522_753_425e-2,
    ],
);

const GL_32: FixedGlRule<32> = expand_even_gl(
    [
        1.368_069_075_259_218_3e-3,
        7.194_244_227_365_833e-3,
        1.761_887_220_624_678_4e-2,
        3.254_696_203_113_015e-2,
        5.183_942_211_697_394e-2,
        7.531_619_313_371_501e-2,
        1.027_581_020_160_288e-1,
        1.339_089_406_298_551_7e-1,
        1.684_778_665_348_924e-1,
        2.061_421_213_796_188_5e-1,
        2.465_500_455_338_853e-1,
        2.893_243_619_346_823e-1,
        3.340_656_988_589_361_7e-1,
        3.803_563_188_739_314_5e-1,
        4.277_640_192_086_017_4e-1,
        4.758_461_671_561_308e-1,
    ],
    [
        3.509_305_004_735_048e-3,
        8.137_197_365_452_835e-3,
        1.269_603_265_463_103e-2,
        1.713_693_145_651_071_6e-2,
        2.141_794_901_111_334e-2,
        2.549_902_963_118_808_7e-2,
        2.934_204_673_926_777_2e-2,
        3.291_111_138_818_092_5e-2,
        3.617_289_705_442_425e-2,
        3.909_694_789_353_515_6e-2,
        4.165_596_211_347_337e-2,
        4.382_604_650_220_190_5e-2,
        4.558_693_934_788_194_5e-2,
        4.692_219_954_040_228e-2,
        4.781_936_003_963_743e-2,
        4.827_004_425_736_39e-2,
    ],
);

/// Dynamically computed Gauss-Legendre rule on `[0, 1]` used for rare trees with `max_depth > 64`.
#[derive(Clone, Debug)]
pub(crate) struct DynamicGlRule {
    pub u: Vec<f64>,
    pub one_minus_u: Vec<f64>,
    pub neg_inv_one_minus_u: Vec<f64>,
    pub w: Vec<f64>,
}

/// Returns the required Gauss-Legendre quadrature order `N_q(D)` integrating all polynomials of
/// degree `<= D - 1` exactly (`2 * N_q - 1 >= D - 1`).
#[inline]
pub(crate) const fn quadrature_order_for_depth(max_depth: usize) -> usize {
    match max_depth {
        0..=2 => 1,
        3..=4 => 2,
        5..=8 => 4,
        9..=16 => 8,
        17..=32 => 16,
        33..=64 => 32,
        d => d.div_ceil(2),
    }
}

/// Computes an arbitrary-order `n`-point (`n >= 1`) Gauss-Legendre rule on `[0, 1]` via
/// cancellation-free `theta`-space Newton-Raphson (`x = cos(theta)`, `u = sin^2(theta / 2)`).
pub(crate) fn compute_dynamic_gl_rule(n: usize) -> DynamicGlRule {
    let n = n.max(1);
    let mut u = vec![0.0_f64; n];
    let mut one_minus_u = vec![0.0_f64; n];
    let mut w = vec![0.0_f64; n];

    let half_count = n.div_ceil(2);
    let n_f = n as f64;
    for i in 0..half_count {
        if n % 2 == 1 && i == half_count - 1 {
            // Exact midpoint root `x = 0.0` (`theta = pi / 2`, `u = 0.5`).
            let mut p0 = 1.0_f64;
            let mut p1 = 0.0_f64;
            for k in 2..=n {
                let kf = k as f64;
                let pk = -((kf - 1.0) * p0) / kf;
                p0 = p1;
                p1 = pk;
            }
            let dp_dtheta = -n_f * p0;
            u[i] = 0.5;
            one_minus_u[i] = 0.5;
            w[i] = 1.0 / (dp_dtheta * dp_dtheta);
            continue;
        }

        let mut theta = core::f64::consts::PI * ((i as f64) + 0.75) / (n_f + 0.5);
        for _ in 0..24 {
            let s_half = (0.5 * theta).sin();
            let c_half = (0.5 * theta).cos();
            let x = 1.0 - 2.0 * s_half * s_half;
            let sin_t = 2.0 * s_half * c_half;

            let mut p0 = 1.0_f64;
            let mut p1 = x;
            for k in 2..=n {
                let kf = k as f64;
                let pk = ((2.0 * kf - 1.0) * x * p1 - (kf - 1.0) * p0) / kf;
                p0 = p1;
                p1 = pk;
            }
            let dp_dtheta = n_f * (x * p1 - p0) / sin_t;
            let step = p1 / dp_dtheta;
            theta -= step;
            if step.abs() <= 1e-15 * theta.abs().max(1e-15) {
                break;
            }
        }

        let s_half = (0.5 * theta).sin();
        let c_half = (0.5 * theta).cos();
        let x = 1.0 - 2.0 * s_half * s_half;
        let sin_t = 2.0 * s_half * c_half;
        let mut p0 = 1.0_f64;
        let mut p1 = x;
        for k in 2..=n {
            let kf = k as f64;
            let pk = ((2.0 * kf - 1.0) * x * p1 - (kf - 1.0) * p0) / kf;
            p0 = p1;
            p1 = pk;
        }
        let dp_dtheta = n_f * (x * p1 - p0) / sin_t;
        let u_lo = s_half * s_half;
        let u_hi = c_half * c_half;
        let wi = 1.0 / (dp_dtheta * dp_dtheta);

        let mirror = n - 1 - i;
        u[i] = u_lo;
        one_minus_u[i] = u_hi;
        w[i] = wi;
        u[mirror] = u_hi;
        one_minus_u[mirror] = u_lo;
        w[mirror] = wi;
    }

    let neg_inv_one_minus_u = one_minus_u.iter().map(|&omu| -1.0 / omu).collect();

    DynamicGlRule {
        u,
        one_minus_u,
        neg_inv_one_minus_u,
        w,
    }
}

// ---------------------------------------------------------------------------
// Precomputed Division-Free Edge Quadrature Tables
// ---------------------------------------------------------------------------

/// Bitflag indicating the left child edge has `z_new == 0.0` (prune cold transitions).
const EDGE_FLAG_LEFT_Z_ZERO: u8 = 1 << 0;

/// Bitflag indicating the right child edge has `z_new == 0.0` (prune cold transitions).
const EDGE_FLAG_RIGHT_Z_ZERO: u8 = 1 << 1;

/// Pre-flattened cache-compact internal node bundling split metadata, inline child leaf values,
/// and precomputed division-free hot edge quadrature tables into one contiguous slice.
pub(crate) type LinearHotNode<const NQ: usize> = LinearSimdNode<NQ>;

/// Typed storage for pre-flattened pure-numerical Linear TreeSHAP nodes.
#[derive(Clone, Debug, Default)]
pub(crate) enum FastLinearNodes {
    #[default]
    None,
    N1(Vec<LinearHotNode<1>>),
    N2(Vec<LinearHotNode<2>>),
    N4(Vec<LinearHotNode<4>>),
    N8(Vec<LinearHotNode<8>>),
}

#[allow(clippy::too_many_arguments)]
fn build_fast_linear_nodes_const<const NQ: usize>(
    nodes: &[TreeNode],
    internal_id: &[u32],
    r_left: &[f64],
    r_right: &[f64],
    local_feat: &[u32],
    node_flags: &[u8],
    hot_quad: &[f64],
    rep_offset: &[u32],
    num_internal: usize,
) -> Vec<LinearHotNode<NQ>> {
    let mut out = Vec::with_capacity(num_internal);
    for (idx, node) in nodes.iter().enumerate() {
        if node.is_leaf() {
            continue;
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
        let mut hot_p_mult = [[0.0_f64; NQ]; 2];
        let mut hot_delta = [[0.0_f64; NQ]; 2];
        for dir in 0..2 {
            let base = (id * 2 + dir) * (2 * NQ);
            hot_p_mult[dir].copy_from_slice(&hot_quad[base..base + NQ]);
            hot_delta[dir].copy_from_slice(&hot_quad[base + NQ..base + 2 * NQ]);
        }
        let mut flags = 0u8;
        if node.default_left() {
            flags |= LIN_SIMD_FLAG_DEFAULT_LEFT;
        }
        if node.is_strict_lt() {
            flags |= LIN_SIMD_FLAG_STRICT_LT;
        }
        let nf = node_flags[id];
        if (nf & EDGE_FLAG_LEFT_Z_ZERO) != 0 {
            flags |= LIN_SIMD_FLAG_LEFT_Z_ZERO;
        }
        if (nf & EDGE_FLAG_RIGHT_Z_ZERO) != 0 {
            flags |= LIN_SIMD_FLAG_RIGHT_Z_ZERO;
        }
        out.push(LinearHotNode {
            threshold: node.threshold(),
            r_child: [r_left[idx], r_right[idx]],
            leaf_val: [left_val, right_val],
            hot_p_mult,
            hot_delta,
            child: [left_child, right_child],
            feature: node.feature,
            rep_offset: rep_offset[id],
            local_feat: local_feat[idx] as u16,
            flags,
        });
    }
    out
}

/// Because every internal node has a unique root-to-node path, both the ancestor repeated-feature
/// cover product `saved_z` and edge ratios `z_e` are independent of the explained input row `x`.
/// Precomputing `g_new / g_prev`, `delta_hot`, and repeated-feature cold scales once at explainer
/// compilation eliminates **all** `f64` divisions (`vdivsd`) from hot per-row TreeSHAP evaluation.
#[derive(Clone, Debug, Default)]
pub(crate) struct LinearEdgeTables {
    /// Quadrature order `NQ` for this tree (`0` when `max_depth == 0` or interventional-only).
    pub nq: usize,
    /// Total number of internal split nodes in this tree.
    pub num_internal: usize,
    /// Compact internal-node index `0..num_internal` per tree node (`u32::MAX` for leaves).
    pub internal_id: Vec<u32>,
    /// Per-node `u64` bitmask of active local features (`0..num_local_feats`) appearing anywhere
    /// inside `node`'s subtree (populated when `num_local_feats <= 64`, empty otherwise).
    pub subtree_feat_mask: Vec<u64>,
    /// `u64` bitmask of local features (`0..num_local_feats`) that split `>= 2` times along at
    /// least one root-to-leaf path in this tree (`0` when all path features are distinct).
    pub self_nested_mask: u64,
    /// Per-internal-node bitflags (`EDGE_FLAG_LEFT_Z_ZERO`, `EDGE_FLAG_RIGHT_Z_ZERO`).
    pub node_flags: Vec<u8>,
    /// Contiguous per-edge hot quadrature data of length `num_internal * 4 * nq`.
    /// For internal node `id` and direction `dir in {0=left, 1=right}`:
    /// `base = (id * 2 + dir) * (2 * nq)`:
    /// - `[base .. base + nq]`: `p_mult_hot[q] = g_new / g_prev` (or `g_new` when `saved_z == 1.0`),
    /// - `[base + nq .. base + 2*nq]`: `delta_hot[q] = saved_z * (1 - z_e) / (g_new * g_prev)`.
    pub hot_quad: Vec<f64>,
    /// Per-internal-node offset into [`Self::rep_cold_quad`], or `u32::MAX` when `saved_z == 1.0`.
    pub rep_offset: Vec<u32>,
    /// Compact side table for repeated-feature internal nodes (`saved_z != 1.0`).
    /// Each entry occupies `1 + 2 * nq` elements:
    /// `[saved_z, (1 - u_q) / g_prev[q] (len nq), -1 / ((1 - u_q) * g_prev[q]) (len nq)]`.
    pub rep_cold_quad: Vec<f64>,
    /// Pre-flattened pure-numerical hot node table for zero-overhead scalar `FlatTree` walks.
    pub fast_nodes: FastLinearNodes,
    /// Compact per-internal-node `u64` subtree feature bitmask aligned 1-to-1 with `fast_nodes`
    /// (`len == num_internal` when `fast_nodes` is active, empty otherwise).
    pub internal_subtree_mask: Vec<u64>,
    /// Per-tree precomputed dynamic Gauss-Legendre rule when `nq > 32` (`max_depth > 64`),
    /// eliminating hot-path `compute_dynamic_gl_rule` heap allocations on heterogeneous deep ensembles.
    pub dynamic_rule: Option<DynamicGlRule>,
    /// Compile-time certificate that `|leaf_values| <= 1e100`, `|hot_quad| <= 1e100`, and
    /// `|rep_cold_quad| <= 1e100` (unlocking zero-spill bounded AVX-512 oblivious vector-leaf walks).
    pub bounded_finite: bool,
}

/// Precomputes division-free Gauss-Legendre edge quadrature tables for a compiled tree.
pub(crate) fn precompute_linear_edge_tables(
    nodes: &[TreeNode],
    r_left: &[f64],
    r_right: &[f64],
    local_feat: &[u32],
    num_local_feats: usize,
    max_depth: usize,
) -> LinearEdgeTables {
    if max_depth == 0 || nodes.is_empty() || r_left.is_empty() {
        return LinearEdgeTables::default();
    }

    let nq = quadrature_order_for_depth(max_depth);
    let dyn_rule_opt: Option<DynamicGlRule> = if nq > 32 {
        Some(compute_dynamic_gl_rule(nq))
    } else {
        None
    };
    let (u, omu): (&[f64], &[f64]) = match nq {
        1 => (&GL_1.u, &GL_1.one_minus_u),
        2 => (&GL_2.u, &GL_2.one_minus_u),
        4 => (&GL_4.u, &GL_4.one_minus_u),
        8 => (&GL_8.u, &GL_8.one_minus_u),
        16 => (&GL_16.u, &GL_16.one_minus_u),
        32 => (&GL_32.u, &GL_32.one_minus_u),
        _ => {
            let r = dyn_rule_opt.as_ref().expect("nq > 32 dynamic rule");
            (&r.u, &r.one_minus_u)
        }
    };

    let mut internal_id = vec![u32::MAX; nodes.len()];
    let mut num_internal = 0usize;
    for (idx, node) in nodes.iter().enumerate() {
        if !node.is_leaf() {
            internal_id[idx] = num_internal as u32;
            num_internal += 1;
        }
    }
    if num_internal == 0 {
        return LinearEdgeTables::default();
    }

    let mut node_flags = vec![0u8; num_internal];
    let mut hot_quad = vec![0.0_f64; num_internal * 4 * nq];
    let mut rep_offset = vec![u32::MAX; num_internal];
    let mut rep_cold_quad = Vec::new();

    let mut feat_z = vec![1.0_f64; num_local_feats.max(1)];
    let mut stack: Vec<(usize, usize, f64, u8)> = Vec::with_capacity(max_depth + 1);
    stack.push((0, 0, 1.0, 0));

    while let Some(&mut (node_idx, lf, saved_z, ref mut stage)) = stack.last_mut() {
        let node = &nodes[node_idx];
        match *stage {
            0 => {
                if node.is_leaf() {
                    stack.pop();
                    continue;
                }
                let id = internal_id[node_idx] as usize;
                let cur_lf = local_feat[node_idx] as usize;
                let cur_saved_z = feat_z[cur_lf];

                if cur_saved_z != 1.0 {
                    let off = rep_cold_quad.len();
                    rep_offset[id] = off as u32;
                    rep_cold_quad.reserve(1 + 2 * nq);
                    rep_cold_quad.push(cur_saved_z);
                    for q in 0..nq {
                        let g_prev = omu[q] * cur_saved_z + u[q];
                        rep_cold_quad.push(omu[q] / g_prev);
                    }
                    for q in 0..nq {
                        let g_prev = omu[q] * cur_saved_z + u[q];
                        rep_cold_quad.push(-1.0 / (omu[q] * g_prev));
                    }
                }

                let edge_zs = [r_left[node_idx], r_right[node_idx]];
                for (dir, &z_e) in edge_zs.iter().enumerate() {
                    let z_new = cur_saved_z * z_e;
                    if z_new == 0.0 {
                        node_flags[id] |= if dir == 0 {
                            EDGE_FLAG_LEFT_Z_ZERO
                        } else {
                            EDGE_FLAG_RIGHT_Z_ZERO
                        };
                    }
                    let base = (id * 2 + dir) * (2 * nq);
                    if cur_saved_z == 1.0 {
                        let one_minus_ze = 1.0 - z_e;
                        for q in 0..nq {
                            let g_new = omu[q] * z_e + u[q];
                            hot_quad[base + q] = g_new;
                            hot_quad[base + nq + q] = one_minus_ze / g_new;
                        }
                    } else {
                        let num = cur_saved_z * (1.0 - z_e);
                        for q in 0..nq {
                            let g_prev = omu[q] * cur_saved_z + u[q];
                            let g_new = omu[q] * z_new + u[q];
                            hot_quad[base + q] = g_new / g_prev;
                            hot_quad[base + nq + q] = num / (g_new * g_prev);
                        }
                    }
                }

                if let Some(top) = stack.last_mut() {
                    top.1 = cur_lf;
                    top.2 = cur_saved_z;
                    top.3 = 1;
                }
                feat_z[cur_lf] = cur_saved_z * r_left[node_idx];
                stack.push((node.left_child as usize, 0, 1.0, 0));
            }
            1 => {
                feat_z[lf] = saved_z;
                *stage = 2;
                feat_z[lf] = saved_z * r_right[node_idx];
                stack.push((node.right_child() as usize, 0, 1.0, 0));
            }
            _ => {
                feat_z[lf] = saved_z;
                stack.pop();
            }
        }
    }

    let mut self_nested_mask = 0u64;
    let subtree_feat_mask = if num_local_feats <= 64 {
        let mut masks = vec![0u64; nodes.len()];
        for idx in (0..nodes.len()).rev() {
            let node = &nodes[idx];
            if !node.is_leaf() {
                let lc = node.left_child as usize;
                let rc = node.right_child() as usize;
                let child_union = masks[lc] | masks[rc];
                let bit = 1u64 << local_feat[idx];
                if (child_union & bit) != 0 {
                    self_nested_mask |= bit;
                }
                masks[idx] = bit | child_union;
            }
        }
        masks
    } else {
        Vec::new()
    };

    let fast_eligible = num_local_feats <= 64
        && matches!(nq, 1 | 2 | 4 | 8)
        && nodes.iter().all(|n| {
            if n.is_leaf() {
                let v = n.leaf_value();
                v.is_finite() && v.abs() <= 1e150
            } else {
                !n.is_categorical() && !n.is_zero_as_missing()
            }
        })
        && hot_quad.iter().all(|&v| v.is_finite() && v.abs() <= 1e100)
        && rep_cold_quad
            .iter()
            .all(|&v| v.is_finite() && v.abs() <= 1e100);

    let fast_nodes = if fast_eligible {
        match nq {
            1 => FastLinearNodes::N1(build_fast_linear_nodes_const::<1>(
                nodes,
                &internal_id,
                r_left,
                r_right,
                local_feat,
                &node_flags,
                &hot_quad,
                &rep_offset,
                num_internal,
            )),
            2 => FastLinearNodes::N2(build_fast_linear_nodes_const::<2>(
                nodes,
                &internal_id,
                r_left,
                r_right,
                local_feat,
                &node_flags,
                &hot_quad,
                &rep_offset,
                num_internal,
            )),
            4 => FastLinearNodes::N4(build_fast_linear_nodes_const::<4>(
                nodes,
                &internal_id,
                r_left,
                r_right,
                local_feat,
                &node_flags,
                &hot_quad,
                &rep_offset,
                num_internal,
            )),
            8 => FastLinearNodes::N8(build_fast_linear_nodes_const::<8>(
                nodes,
                &internal_id,
                r_left,
                r_right,
                local_feat,
                &node_flags,
                &hot_quad,
                &rep_offset,
                num_internal,
            )),
            _ => FastLinearNodes::None,
        }
    } else {
        FastLinearNodes::None
    };

    let internal_subtree_mask = if fast_eligible {
        let mut out = Vec::with_capacity(num_internal);
        for (idx, node) in nodes.iter().enumerate() {
            if !node.is_leaf() {
                out.push(subtree_feat_mask[idx]);
            }
        }
        out
    } else {
        Vec::new()
    };

    LinearEdgeTables {
        nq,
        num_internal,
        internal_id,
        subtree_feat_mask,
        self_nested_mask,
        node_flags,
        hot_quad,
        rep_offset,
        rep_cold_quad,
        fast_nodes,
        internal_subtree_mask,
        dynamic_rule: dyn_rule_opt,
        bounded_finite: false,
    }
}

/// Precomputes division-free Gauss-Legendre edge quadrature tables for an [`ObliviousTree`]
/// (`depth in 0..=16`, so `nq <= 8` unconditionally and internal node IDs are `0..(1 << depth) - 1`).
pub(crate) fn precompute_oblivious_linear_edge_tables(
    depth: usize,
    r_left: &[f64],
    r_right: &[f64],
    level_local_feat: &[u32],
    num_local_feats: usize,
    leaf_values: &[f64],
) -> LinearEdgeTables {
    if depth == 0 || r_left.is_empty() {
        return LinearEdgeTables::default();
    }

    let nq = quadrature_order_for_depth(depth);
    let (u, omu): (&[f64], &[f64]) = match nq {
        1 => (&GL_1.u, &GL_1.one_minus_u),
        2 => (&GL_2.u, &GL_2.one_minus_u),
        4 => (&GL_4.u, &GL_4.one_minus_u),
        _ => (&GL_8.u, &GL_8.one_minus_u),
    };

    let num_internal = (1usize << depth) - 1;
    let mut node_flags = vec![0u8; num_internal];
    let mut hot_quad = vec![0.0_f64; num_internal * 4 * nq];
    let mut rep_offset = vec![u32::MAX; num_internal];
    let mut rep_cold_quad = Vec::new();

    let mut feat_z = [1.0_f64; MAX_OBLIVIOUS_DEPTH];
    let mut stack: [(usize, usize, usize, f64, u8); MAX_OBLIVIOUS_DEPTH + 1] =
        [(0, 0, 0, 1.0, 0); MAX_OBLIVIOUS_DEPTH + 1];
    let mut stack_len = 1usize;

    while stack_len > 0 {
        let top_idx = stack_len - 1;
        let (node_u, lvl, lf, saved_z, stage) = stack[top_idx];
        match stage {
            0 => {
                let cur_lf = level_local_feat[lvl] as usize;
                let cur_saved_z = feat_z[cur_lf];

                if cur_saved_z != 1.0 {
                    let off = rep_cold_quad.len();
                    rep_offset[node_u] = off as u32;
                    rep_cold_quad.reserve(1 + 2 * nq);
                    rep_cold_quad.push(cur_saved_z);
                    for q in 0..nq {
                        let g_prev = omu[q] * cur_saved_z + u[q];
                        rep_cold_quad.push(omu[q] / g_prev);
                    }
                    for q in 0..nq {
                        let g_prev = omu[q] * cur_saved_z + u[q];
                        rep_cold_quad.push(-1.0 / (omu[q] * g_prev));
                    }
                }

                let edge_zs = [r_left[node_u], r_right[node_u]];
                for (dir, &z_e) in edge_zs.iter().enumerate() {
                    let z_new = cur_saved_z * z_e;
                    if z_new == 0.0 {
                        node_flags[node_u] |= if dir == 0 {
                            EDGE_FLAG_LEFT_Z_ZERO
                        } else {
                            EDGE_FLAG_RIGHT_Z_ZERO
                        };
                    }
                    let base = (node_u * 2 + dir) * (2 * nq);
                    if cur_saved_z == 1.0 {
                        let one_minus_ze = 1.0 - z_e;
                        for q in 0..nq {
                            let g_new = omu[q] * z_e + u[q];
                            hot_quad[base + q] = g_new;
                            hot_quad[base + nq + q] = one_minus_ze / g_new;
                        }
                    } else {
                        let num = cur_saved_z * (1.0 - z_e);
                        for q in 0..nq {
                            let g_prev = omu[q] * cur_saved_z + u[q];
                            let g_new = omu[q] * z_new + u[q];
                            hot_quad[base + q] = g_new / g_prev;
                            hot_quad[base + nq + q] = num / (g_new * g_prev);
                        }
                    }
                }

                if lvl + 1 < depth {
                    stack[top_idx] = (node_u, lvl, cur_lf, cur_saved_z, 1);
                    feat_z[cur_lf] = cur_saved_z * r_left[node_u];
                    stack[stack_len] = (2 * node_u + 1, lvl + 1, 0, 1.0, 0);
                    stack_len += 1;
                } else {
                    stack_len -= 1;
                }
            }
            1 => {
                feat_z[lf] = saved_z;
                stack[top_idx].4 = 2;
                feat_z[lf] = saved_z * r_right[node_u];
                stack[stack_len] = (2 * node_u + 2, lvl + 1, 0, 1.0, 0);
                stack_len += 1;
            }
            _ => {
                feat_z[lf] = saved_z;
                stack_len -= 1;
            }
        }
    }

    let mut seen_mask = 0u64;
    let mut self_nested_mask = 0u64;
    let _ = num_local_feats;
    for &lf in level_local_feat {
        let bit = 1u64 << lf;
        if (seen_mask & bit) != 0 {
            self_nested_mask |= bit;
        }
        seen_mask |= bit;
    }

    let bounded_finite = leaf_values
        .iter()
        .all(|v| v.is_finite() && v.abs() <= 1e100)
        && hot_quad.iter().all(|v| v.is_finite() && v.abs() <= 1e100)
        && rep_cold_quad
            .iter()
            .all(|v| v.is_finite() && v.abs() <= 1e100);

    LinearEdgeTables {
        nq,
        num_internal,
        internal_id: Vec::new(),
        subtree_feat_mask: Vec::new(),
        self_nested_mask,
        node_flags,
        hot_quad,
        rep_offset,
        rep_cold_quad,
        fast_nodes: FastLinearNodes::None,
        internal_subtree_mask: Vec::new(),
        dynamic_rule: None,
        bounded_finite,
    }
}

// ---------------------------------------------------------------------------
// Iterative Linear TreeSHAP Scratch & Core Recurrence
// ---------------------------------------------------------------------------

/// Optional feature conditioning for exact pairwise SHAP interaction values (§4.3.3).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum FeatureCondition {
    /// Unconditioned standard Linear TreeSHAP.
    None,
    /// Condition local feature `lf` to be in the coalition (`j in S`).
    InS(u32),
    /// Condition local feature `lf` to be excluded from the coalition (`j not in S`).
    NotInS(u32),
}

/// Encoded source of edge delta vector `delta_e[0..NQ]` when returning from a non-leaf child.
const DELTA_NONE: u8 = 0;
const DELTA_HOT_LEFT: u8 = 1;
const DELTA_HOT_RIGHT: u8 = 2;
const DELTA_COLD_UNREP: u8 = 3;
const DELTA_COLD_REP: u8 = 4;

/// Edge transition classification returned by edge preparation for non-leaf children.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum EdgeAction {
    /// Subtree contributes exact `0.0` across all coalitions; prune immediately.
    Prune,
    /// Visit child, updating `feat_o` if unconditioned, with `delta_e == 0`.
    VisitNoDelta { mutated_state: bool },
    /// Visit child, updating `feat_o`, and accumulate `dot(delta_e, B_child)` on return.
    VisitWithDelta { delta_kind: u8 },
}

/// Cold fallback delegating non-finite or overflowing dot products to `arborsum_core::kernels::dot`
/// so exact `ArborError::InvalidFloat` diagnostics and overflow retries match unconditionally.
#[cold]
#[inline(never)]
fn dot_cold(a: &[f64], b: &[f64]) -> Result<f64> {
    dot(a, b)
}

#[inline(always)]
fn contract_quad_fast<const NQ: usize>(delta: &[f64], b: &[f64; NQ]) -> Option<f64> {
    let delta = &delta[..NQ];
    let sum = if NQ >= 4 {
        let mut s0 = 0.0_f64;
        let mut s1 = 0.0_f64;
        let mut s2 = 0.0_f64;
        let mut s3 = 0.0_f64;
        let mut q = 0usize;
        while q < NQ {
            s0 += delta[q] * b[q];
            s1 += delta[q + 1] * b[q + 1];
            s2 += delta[q + 2] * b[q + 2];
            s3 += delta[q + 3] * b[q + 3];
            q += 4;
        }
        (s0 + s1) + (s2 + s3)
    } else if NQ == 3 {
        delta[0] * b[0] + delta[1] * b[1] + delta[2] * b[2]
    } else if NQ == 2 {
        delta[0] * b[0] + delta[1] * b[1]
    } else {
        delta[0] * b[0]
    };
    if sum.is_finite() { Some(sum) } else { None }
}

/// Inline compile-time-sized Gauss-Legendre quadrature contraction over `NQ` nodes using
/// 4-way parallel accumulators (breaking SSE2/AVX2 serial dependency chains) with cold exact
/// fallback to `arborsum_core::kernels::dot`.
#[inline(always)]
fn contract_quad_const<const NQ: usize>(delta: &[f64], b: &[f64; NQ]) -> Result<f64> {
    let delta = &delta[..NQ];
    let sum = if NQ >= 4 {
        let mut s0 = 0.0_f64;
        let mut s1 = 0.0_f64;
        let mut s2 = 0.0_f64;
        let mut s3 = 0.0_f64;
        let mut q = 0usize;
        while q < NQ {
            s0 += delta[q] * b[q];
            s1 += delta[q + 1] * b[q + 1];
            s2 += delta[q + 2] * b[q + 2];
            s3 += delta[q + 3] * b[q + 3];
            q += 4;
        }
        (s0 + s1) + (s2 + s3)
    } else if NQ == 3 {
        delta[0] * b[0] + delta[1] * b[1] + delta[2] * b[2]
    } else if NQ == 2 {
        delta[0] * b[0] + delta[1] * b[1]
    } else {
        delta[0] * b[0]
    };
    if sum.is_finite() {
        Ok(sum)
    } else {
        dot_cold(delta, b)
    }
}

/// Inline compile-time-sized quadrature sum over `NQ` nodes using 4-way parallel accumulators.
#[inline(always)]
fn sum_quad_const<const NQ: usize>(vals: &[f64; NQ]) -> f64 {
    if NQ >= 4 {
        let mut s0 = 0.0_f64;
        let mut s1 = 0.0_f64;
        let mut s2 = 0.0_f64;
        let mut s3 = 0.0_f64;
        let mut q = 0usize;
        while q < NQ {
            s0 += vals[q];
            s1 += vals[q + 1];
            s2 += vals[q + 2];
            s3 += vals[q + 3];
            q += 4;
        }
        (s0 + s1) + (s2 + s3)
    } else if NQ == 3 {
        vals[0] + vals[1] + vals[2]
    } else if NQ == 2 {
        vals[0] + vals[1]
    } else {
        vals[0]
    }
}

/// Abstraction over active-hot feature state `o_f` along the current root-to-node path.
///
/// Trees with `<= 64` distinct features use [`MaskFeatO`] (a single register `u64` bitmask with
/// zero memory loads, stores, restores, or bounds checks); wider trees fall back to [`SliceFeatO`].
trait FeatOAccess {
    fn is_hot(&self, lf: usize) -> bool;
    fn set_cold(&mut self, lf: usize) -> bool;
    fn restore(&mut self, lf: usize, prev: bool);
}

/// Register-resident `u64` bitmask for trees with `<= 64` distinct local features.
#[derive(Clone, Copy)]
struct MaskFeatO(u64);

impl FeatOAccess for MaskFeatO {
    #[inline(always)]
    fn is_hot(&self, lf: usize) -> bool {
        ((self.0 >> lf) & 1) != 0
    }

    #[inline(always)]
    fn set_cold(&mut self, lf: usize) -> bool {
        let prev = ((self.0 >> lf) & 1) != 0;
        self.0 &= !(1u64 << lf);
        prev
    }

    #[inline(always)]
    fn restore(&mut self, lf: usize, prev: bool) {
        if prev {
            self.0 |= 1u64 << lf;
        }
    }
}

/// Slice-backed `feat_o` fallback for trees with `> 64` distinct local features.
struct SliceFeatO<'a>(&'a mut [bool]);

impl FeatOAccess for SliceFeatO<'_> {
    #[inline(always)]
    fn is_hot(&self, lf: usize) -> bool {
        self.0[lf]
    }

    #[inline(always)]
    fn set_cold(&mut self, lf: usize) -> bool {
        let prev = self.0[lf];
        self.0[lf] = false;
        prev
    }

    #[inline(always)]
    fn restore(&mut self, lf: usize, prev: bool) {
        self.0[lf] = prev;
    }
}

/// Maximum tree depth eligible for zero-allocation stack single-row Linear TreeSHAP scratch.
pub(crate) const LINEAR_STACK_MAX_DEPTH: usize = 32;

/// Maximum quadrature order eligible for zero-allocation stack single-row Linear TreeSHAP scratch.
pub(crate) const LINEAR_STACK_MAX_NQ: usize = 16;

/// Maximum per-tree distinct feature count eligible for stack single-row Linear TreeSHAP scratch.
pub(crate) const LINEAR_STACK_MAX_FEATS: usize = 128;

/// Maximum depth eligible for zero-allocation stack single-row vector-leaf (`K >= 2`) Linear SHAP.
pub(crate) const LINEAR_VEC_STACK_MAX_DEPTH: usize = 16;

/// Maximum quadrature order for stack single-row vector-leaf (`K >= 2`) Linear SHAP (`D <= 16 => NQ <= 8`).
pub(crate) const LINEAR_VEC_STACK_MAX_NQ: usize = 8;

/// Maximum vector-leaf output dim for stack single-row vector-leaf Linear SHAP.
pub(crate) const LINEAR_VEC_STACK_MAX_DIM: usize = 8;

/// Maximum per-tree distinct feature count for stack single-row vector-leaf Linear SHAP.
pub(crate) const LINEAR_VEC_STACK_MAX_FEATS: usize = 128;

/// Iterative stack frame for two-pass top-down / bottom-up Linear TreeSHAP.
#[derive(Clone, Copy, Debug)]
pub(crate) struct LinearStackFrame {
    node: u32,
    internal_id: u32,
    local_feat: u32,
    global_feat: u32,
    saved_o: bool,
    go_left: bool,
    child_delta_kind: u8,
    child_mutated_state: bool,
    left_pruned: bool,
    stage: u8,
}

impl LinearStackFrame {
    pub(crate) const EMPTY: Self = Self {
        node: 0,
        internal_id: 0,
        local_feat: 0,
        global_feat: 0,
        saved_o: true,
        go_left: false,
        child_delta_kind: DELTA_NONE,
        child_mutated_state: false,
        left_pruned: false,
        stage: 0,
    };
}

/// Borrowed slice workspace for zero-allocation Linear TreeSHAP (stack- or heap-backed).
pub(crate) struct LinearScratchRef<'a> {
    pub stride: usize,
    pub p_buf: &'a mut [f64],
    pub b_buf: &'a mut [f64],
    pub b_aux: &'a mut [f64],
    pub phi_local: &'a mut [f64],
    pub feat_o: &'a mut [bool],
    pub stack: &'a mut [LinearStackFrame],
}

/// Pre-allocated per-thread scratch workspace for zero-allocation Gauss-Legendre Linear TreeSHAP.
#[derive(Clone, Debug)]
pub(crate) struct LinearScratch {
    max_depth: usize,
    max_nq: usize,
    max_tree_features: usize,
    max_leaf_dim: usize,
    p_buf: Vec<f64>,
    b_buf: Vec<f64>,
    b_aux: Vec<f64>,
    phi_local: Vec<f64>,
    feat_o: Vec<bool>,
    stack: Vec<LinearStackFrame>,
    x_local_1: Vec<f64>,
}

impl LinearScratch {
    /// Allocates reusable scratch sized for trees of `depth <= max_depth`,
    /// quadrature order `<= max_nq`, distinct per-tree features `<= max_tree_features`,
    /// and leaf vector dimensionality `<= max_leaf_dim`.
    pub(crate) fn new(
        max_depth: usize,
        max_nq: usize,
        max_tree_features: usize,
        max_leaf_dim: usize,
    ) -> Self {
        let frames = max_depth + 1;
        let stride = max_nq.max(1);
        let feat_cap = max_tree_features.max(1);
        let leaf_dim = max_leaf_dim.max(1);
        let (b_aux, phi_local) = if leaf_dim > 1 {
            (
                vec![0.0_f64; 4 * (frames + 1) * stride * leaf_dim],
                vec![0.0_f64; 4 * feat_cap * leaf_dim],
            )
        } else {
            (Vec::new(), Vec::new())
        };
        Self {
            max_depth,
            max_nq: stride,
            max_tree_features,
            max_leaf_dim: leaf_dim,
            p_buf: vec![0.0_f64; frames * stride],
            b_buf: vec![0.0_f64; frames * stride * leaf_dim],
            b_aux,
            phi_local,
            feat_o: vec![true; feat_cap],
            stack: vec![LinearStackFrame::EMPTY; frames],
            x_local_1: vec![0.0_f64; feat_cap],
        }
    }

    #[inline]
    pub(crate) const fn max_depth(&self) -> usize {
        self.max_depth
    }

    #[inline]
    pub(crate) const fn max_nq(&self) -> usize {
        self.max_nq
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
    pub(crate) fn x_local_1_mut(&mut self) -> &mut [f64] {
        &mut self.x_local_1
    }

    #[inline]
    pub(crate) fn b_aux_and_phi_local_mut(&mut self) -> (&mut [f64], &mut [f64]) {
        (&mut self.b_aux, &mut self.phi_local)
    }

    #[inline]
    pub(crate) fn as_ref_mut(&mut self) -> LinearScratchRef<'_> {
        LinearScratchRef {
            stride: self.max_nq,
            p_buf: &mut self.p_buf,
            b_buf: &mut self.b_buf,
            b_aux: &mut self.b_aux,
            phi_local: &mut self.phi_local,
            feat_o: &mut self.feat_o,
            stack: &mut self.stack,
        }
    }
}

/// Zero-branch borrowed view of a compiled [`FlatTree`] for hot `V == 1` scalar walks.
#[derive(Clone, Copy)]
struct FlatShapView<'a> {
    nodes: &'a [TreeNode],
    cat_bitsets: &'a [u64],
    r_left: &'a [f64],
    r_right: &'a [f64],
    local_feat: &'a [u32],
    local_to_global: &'a [u32],
    linear_tables: &'a LinearEdgeTables,
}

impl<'a> FlatShapView<'a> {
    #[inline(always)]
    fn from_compiled(tree: &'a CompiledShapTree, nodes: &'a [TreeNode]) -> Self {
        Self {
            nodes,
            cat_bitsets: &tree.cat_bitsets,
            r_left: &tree.r_left,
            r_right: &tree.r_right,
            local_feat: &tree.local_feat,
            local_to_global: &tree.local_to_global,
            linear_tables: &tree.linear_tables,
        }
    }
}

/// Evaluates a Cold->Cold child edge (Case 3: `saved_o == false`, division-free, no delta).
#[allow(clippy::too_many_arguments)]
#[inline(always)]
fn eval_cold_stay_cold_const<
    const NQ: usize,
    const LOCAL_OUT: bool,
    const CONDITIONED: bool,
    R: RowHandle,
    F: FeatOAccess,
>(
    tree: &FlatShapView<'_>,
    row: R,
    rule: &FixedGlRule<NQ>,
    cond: FeatureCondition,
    internal_id: usize,
    dir: usize,
    child_idx: usize,
    z_e: f64,
    p_parent: &[f64; NQ],
    b_out: &mut [f64; NQ],
    feat_o: &mut F,
    phi_out: &mut [f64],
    err_slot: &mut Option<ArborError>,
) -> bool {
    let z_zero_bit = if dir == 0 {
        EDGE_FLAG_LEFT_Z_ZERO
    } else {
        EDGE_FLAG_RIGHT_Z_ZERO
    };
    if (tree.linear_tables.node_flags[internal_id] & z_zero_bit) != 0 {
        *b_out = [0.0_f64; NQ];
        return true;
    }
    let child_node = &tree.nodes[child_idx];
    if child_node.is_leaf() {
        let vz = child_node.leaf_value() * z_e;
        for q in 0..NQ {
            b_out[q] = p_parent[q] * vz;
        }
        true
    } else {
        let mut p_child = [0.0_f64; NQ];
        for q in 0..NQ {
            p_child[q] = p_parent[q] * z_e;
        }
        eval_node_const::<NQ, LOCAL_OUT, CONDITIONED, R, F>(
            tree, row, rule, cond, child_idx, &p_child, b_out, feat_o, phi_out, err_slot,
        )
    }
}

/// Compact safe recursive two-pass Gauss-Legendre Linear TreeSHAP kernel (`max_depth <= 64`,
/// `<= 64` bounded stack frames, zero heap allocations, precomputed division-free edge tables,
/// and branchless hot/cold child pairing).
///
/// Writes `b_out` in-place and returns `true` on success (`false` after storing the error in
/// `err_slot`), avoiding per-frame `Result<[f64; NQ], ArborError>` `sret` copies and drop glue.
#[allow(clippy::too_many_arguments)]
fn eval_node_const<
    const NQ: usize,
    const LOCAL_OUT: bool,
    const CONDITIONED: bool,
    R: RowHandle,
    F: FeatOAccess,
>(
    tree: &FlatShapView<'_>,
    row: R,
    rule: &FixedGlRule<NQ>,
    cond: FeatureCondition,
    node_idx: usize,
    p_node: &[f64; NQ],
    b_out: &mut [f64; NQ],
    feat_o: &mut F,
    phi_out: &mut [f64],
    err_slot: &mut Option<ArborError>,
) -> bool {
    let node = &tree.nodes[node_idx];
    let val = row.feature_f64(node.feature as usize);
    let go_left = match eval_node_goes_left_finite(node, tree.cat_bitsets, val) {
        Ok(b) => b,
        Err(e) => {
            *err_slot = Some(e);
            return false;
        }
    };

    let lf = tree.local_feat[node_idx];
    let left_idx = node.left_child as usize;
    let right_idx = node.right_child() as usize;

    if CONDITIONED {
        match cond {
            FeatureCondition::InS(cf) if cf == lf => {
                let child_idx = if go_left { left_idx } else { right_idx };
                let child_node = &tree.nodes[child_idx];
                if child_node.is_leaf() {
                    let v = child_node.leaf_value();
                    for q in 0..NQ {
                        b_out[q] = p_node[q] * v;
                    }
                    return true;
                }
                return eval_node_const::<NQ, LOCAL_OUT, CONDITIONED, R, F>(
                    tree, row, rule, cond, child_idx, p_node, b_out, feat_o, phi_out, err_slot,
                );
            }
            FeatureCondition::NotInS(cf) if cf == lf => {
                let z_l = tree.r_left[node_idx];
                if z_l == 0.0 {
                    *b_out = [0.0_f64; NQ];
                } else {
                    let child_node = &tree.nodes[left_idx];
                    if child_node.is_leaf() {
                        let vz = child_node.leaf_value() * z_l;
                        for q in 0..NQ {
                            b_out[q] = p_node[q] * vz;
                        }
                    } else {
                        let mut p_child = [0.0_f64; NQ];
                        for q in 0..NQ {
                            p_child[q] = p_node[q] * z_l;
                        }
                        if !eval_node_const::<NQ, LOCAL_OUT, CONDITIONED, R, F>(
                            tree, row, rule, cond, left_idx, &p_child, b_out, feat_o, phi_out,
                            err_slot,
                        ) {
                            return false;
                        }
                    }
                }
                let z_r = tree.r_right[node_idx];
                if z_r != 0.0 {
                    let child_node = &tree.nodes[right_idx];
                    if child_node.is_leaf() {
                        let vz = child_node.leaf_value() * z_r;
                        for q in 0..NQ {
                            b_out[q] += p_node[q] * vz;
                        }
                    } else {
                        let mut p_child = [0.0_f64; NQ];
                        for q in 0..NQ {
                            p_child[q] = p_node[q] * z_r;
                        }
                        let mut b_right = [0.0_f64; NQ];
                        if !eval_node_const::<NQ, LOCAL_OUT, CONDITIONED, R, F>(
                            tree,
                            row,
                            rule,
                            cond,
                            right_idx,
                            &p_child,
                            &mut b_right,
                            feat_o,
                            phi_out,
                            err_slot,
                        ) {
                            return false;
                        }
                        for q in 0..NQ {
                            b_out[q] += b_right[q];
                        }
                    }
                }
                return true;
            }
            _ => {}
        }
    }

    let tables = &tree.linear_tables;
    let internal_id = tables.internal_id[node_idx] as usize;
    let lf_usize = lf as usize;

    if feat_o.is_hot(lf_usize) {
        let out_idx = if LOCAL_OUT {
            lf_usize
        } else {
            node.feature as usize
        };

        // Branchlessly pair the hot child (Case 1) and cold child (Case 2) using `go_left`
        // so neither child branches on `o_e`.
        let (hot_dir, hot_idx, cold_dir, cold_idx, z_cold) = if go_left {
            (0usize, left_idx, 1usize, right_idx, tree.r_right[node_idx])
        } else {
            (1usize, right_idx, 0usize, left_idx, tree.r_left[node_idx])
        };

        // --- Case 1: Hot child stays Hot (`feat_o[lf]` remains true), written into `b_out` ---
        let base = (internal_id * 2 + hot_dir) * (2 * NQ);
        let p_mult = &tables.hot_quad[base..base + NQ];
        let delta_hot = &tables.hot_quad[base + NQ..base + 2 * NQ];
        let hot_node = &tree.nodes[hot_idx];
        if hot_node.is_leaf() {
            let v = hot_node.leaf_value();
            for q in 0..NQ {
                b_out[q] = (p_node[q] * p_mult[q]) * v;
            }
        } else {
            let mut p_child = [0.0_f64; NQ];
            for q in 0..NQ {
                p_child[q] = p_node[q] * p_mult[q];
            }
            if !eval_node_const::<NQ, LOCAL_OUT, CONDITIONED, R, F>(
                tree, row, rule, cond, hot_idx, &p_child, b_out, feat_o, phi_out, err_slot,
            ) {
                return false;
            }
        }
        let mut phi_delta = match contract_quad_const::<NQ>(delta_hot, b_out) {
            Ok(v) => v,
            Err(e) => {
                *err_slot = Some(e);
                return false;
            }
        };

        // --- Case 2: Cold child diverges Hot -> Cold, accumulated directly into `b_out` ---
        let cold_z_zero_bit = if cold_dir == 0 {
            EDGE_FLAG_LEFT_Z_ZERO
        } else {
            EDGE_FLAG_RIGHT_Z_ZERO
        };
        if (tables.node_flags[internal_id] & cold_z_zero_bit) != 0 {
            phi_out[out_idx] += phi_delta;
            return true;
        }

        let cold_node = &tree.nodes[cold_idx];
        let rep_off = tables.rep_offset[internal_id];
        if rep_off == u32::MAX {
            if cold_node.is_leaf() {
                let vz = cold_node.leaf_value() * z_cold;
                let mut pvz = [0.0_f64; NQ];
                let mut b_cold = [0.0_f64; NQ];
                for q in 0..NQ {
                    let t = p_node[q] * vz;
                    pvz[q] = t;
                    let bq = t * rule.one_minus_u[q];
                    b_cold[q] = bq;
                    b_out[q] += bq;
                }
                let s = sum_quad_const::<NQ>(&pvz);
                if s.is_finite() {
                    phi_delta -= s;
                } else {
                    match dot_cold(&rule.neg_inv_one_minus_u, &b_cold) {
                        Ok(v) => phi_delta += v,
                        Err(e) => {
                            *err_slot = Some(e);
                            return false;
                        }
                    }
                }
            } else {
                let mut p_child = [0.0_f64; NQ];
                for q in 0..NQ {
                    p_child[q] = (p_node[q] * z_cold) * rule.one_minus_u[q];
                }
                let mut b_cold = [0.0_f64; NQ];
                let prev = feat_o.set_cold(lf_usize);
                let ok = eval_node_const::<NQ, LOCAL_OUT, CONDITIONED, R, F>(
                    tree,
                    row,
                    rule,
                    cond,
                    cold_idx,
                    &p_child,
                    &mut b_cold,
                    feat_o,
                    phi_out,
                    err_slot,
                );
                feat_o.restore(lf_usize, prev);
                if !ok {
                    return false;
                }
                match contract_quad_const::<NQ>(&rule.neg_inv_one_minus_u, &b_cold) {
                    Ok(v) => phi_delta += v,
                    Err(e) => {
                        *err_slot = Some(e);
                        return false;
                    }
                }
                for q in 0..NQ {
                    b_out[q] += b_cold[q];
                }
            }
        } else {
            let off = rep_off as usize;
            let z_new = tables.rep_cold_quad[off] * z_cold;
            let cold_p_scale = &tables.rep_cold_quad[off + 1..off + 1 + NQ];
            let delta_cold = &tables.rep_cold_quad[off + 1 + NQ..off + 1 + 2 * NQ];
            let mut b_cold = [0.0_f64; NQ];
            if cold_node.is_leaf() {
                let vz_new = z_new * cold_node.leaf_value();
                for q in 0..NQ {
                    b_cold[q] = (p_node[q] * vz_new) * cold_p_scale[q];
                }
            } else {
                let mut p_child = [0.0_f64; NQ];
                for q in 0..NQ {
                    p_child[q] = (p_node[q] * z_new) * cold_p_scale[q];
                }
                let prev = feat_o.set_cold(lf_usize);
                let ok = eval_node_const::<NQ, LOCAL_OUT, CONDITIONED, R, F>(
                    tree,
                    row,
                    rule,
                    cond,
                    cold_idx,
                    &p_child,
                    &mut b_cold,
                    feat_o,
                    phi_out,
                    err_slot,
                );
                feat_o.restore(lf_usize, prev);
                if !ok {
                    return false;
                }
            }
            match contract_quad_const::<NQ>(delta_cold, &b_cold) {
                Ok(v) => phi_delta += v,
                Err(e) => {
                    *err_slot = Some(e);
                    return false;
                }
            }
            for q in 0..NQ {
                b_out[q] += b_cold[q];
            }
        }

        phi_out[out_idx] += phi_delta;
        true
    } else {
        // --- Case 3: Both children stay Cold (no delta, no `feat_o` mutation) ---
        if !eval_cold_stay_cold_const::<NQ, LOCAL_OUT, CONDITIONED, R, F>(
            tree,
            row,
            rule,
            cond,
            internal_id,
            0,
            left_idx,
            tree.r_left[node_idx],
            p_node,
            b_out,
            feat_o,
            phi_out,
            err_slot,
        ) {
            return false;
        }
        let mut b_right = [0.0_f64; NQ];
        if !eval_cold_stay_cold_const::<NQ, LOCAL_OUT, CONDITIONED, R, F>(
            tree,
            row,
            rule,
            cond,
            internal_id,
            1,
            right_idx,
            tree.r_right[node_idx],
            p_node,
            &mut b_right,
            feat_o,
            phi_out,
            err_slot,
        ) {
            return false;
        }
        for q in 0..NQ {
            b_out[q] += b_right[q];
        }
        true
    }
}

#[inline]
#[allow(clippy::too_many_arguments)]
fn eval_flat_fast_tree<const NQ: usize, const LOCAL_OUT: bool, R: RowHandle>(
    nodes: &[LinearHotNode<NQ>],
    rep_cold_quad: &[f64],
    self_nested_mask: u64,
    local_to_global: &[u32],
    rule: &FixedGlRule<NQ>,
    row: R,
    phi_out: &mut [f64],
    backend: KernelBackend,
) {
    if nodes.is_empty() {
        return;
    }
    let u_t = local_to_global.len();
    let mut x_local = [0.0_f64; 64];
    for (lf, &gf) in local_to_global.iter().enumerate() {
        x_local[lf] = row.feature_f64(gf as usize);
    }
    eval_linear_hot_tree_simd::<NQ>(
        nodes,
        rep_cold_quad,
        self_nested_mask,
        rule,
        &x_local[..u_t],
        LOCAL_OUT,
        phi_out,
        backend,
    );
}

/// Entry point for compile-time `NQ <= 32` (`max_depth <= 64`) Gauss-Legendre Linear TreeSHAP.
#[inline]
fn eval_tree_linear_const<
    const NQ: usize,
    const LOCAL_OUT: bool,
    const CONDITIONED: bool,
    R: RowHandle,
>(
    tree: &FlatShapView<'_>,
    row: R,
    rule: &FixedGlRule<NQ>,
    cond: FeatureCondition,
    scratch: &mut LinearScratchRef<'_>,
    phi_out: &mut [f64],
) -> Result<()> {
    if tree.nodes[0].is_leaf() {
        return Ok(());
    }
    // Fold Gauss-Legendre weights `w[0..NQ]` into root `p` once (strict linearity in `p_root`).
    let p_root = rule.w;
    let mut b_root = [0.0_f64; NQ];
    let mut err_slot: Option<ArborError> = None;

    let ok = if tree.local_to_global.len() <= 64 {
        let mut mask = MaskFeatO(u64::MAX);
        eval_node_const::<NQ, LOCAL_OUT, CONDITIONED, R, MaskFeatO>(
            tree,
            row,
            rule,
            cond,
            0,
            &p_root,
            &mut b_root,
            &mut mask,
            phi_out,
            &mut err_slot,
        )
    } else {
        let mut slice_state = SliceFeatO(scratch.feat_o);
        eval_node_const::<NQ, LOCAL_OUT, CONDITIONED, R, SliceFeatO<'_>>(
            tree,
            row,
            rule,
            cond,
            0,
            &p_root,
            &mut b_root,
            &mut slice_state,
            phi_out,
            &mut err_slot,
        )
    };
    if ok {
        Ok(())
    } else {
        Err(err_slot.unwrap_or(ArborError::InvalidData {
            context: "eval_tree_linear_const",
            reason: "internal error: missing failure payload".to_string(),
        }))
    }
}

/// Dynamic-order fallback edge preparation for rare trees with `max_depth > 64` (`nq > 32`)
/// using precomputed [`LinearEdgeTables`] (`0` `f64` divisions per explained row).
#[allow(clippy::too_many_arguments)]
#[inline]
fn prepare_edge_dynamic(
    rule: &DynamicGlRule,
    tables: &LinearEdgeTables,
    cond: FeatureCondition,
    internal_id: usize,
    dir: usize,
    local_feat: u32,
    z_e: f64,
    o_e: bool,
    saved_o: bool,
    p_parent: &[f64],
    p_child: &mut [f64],
    feat_o: &mut [bool],
    backend: KernelBackend,
) -> EdgeAction {
    let nq = rule.u.len();
    match cond {
        FeatureCondition::InS(cf) if cf == local_feat => {
            if !o_e {
                return EdgeAction::Prune;
            }
            p_child[..nq].copy_from_slice(&p_parent[..nq]);
            return EdgeAction::VisitNoDelta {
                mutated_state: false,
            };
        }
        FeatureCondition::NotInS(cf) if cf == local_feat => {
            if z_e == 0.0 {
                return EdgeAction::Prune;
            }
            shap_quad_scale_into(&mut p_child[..nq], z_e, &p_parent[..nq], backend);
            return EdgeAction::VisitNoDelta {
                mutated_state: false,
            };
        }
        _ => {}
    }

    let lf = local_feat as usize;

    if saved_o && o_e {
        let base = (internal_id * 2 + dir) * (2 * nq);
        let p_mult = &tables.hot_quad[base..base + nq];
        shap_quad_hadamard_into(&mut p_child[..nq], &p_parent[..nq], p_mult, backend);
        feat_o[lf] = true;
        EdgeAction::VisitWithDelta {
            delta_kind: if dir == 0 {
                DELTA_HOT_LEFT
            } else {
                DELTA_HOT_RIGHT
            },
        }
    } else if saved_o {
        let z_zero_bit = if dir == 0 {
            EDGE_FLAG_LEFT_Z_ZERO
        } else {
            EDGE_FLAG_RIGHT_Z_ZERO
        };
        if (tables.node_flags[internal_id] & z_zero_bit) != 0 {
            return EdgeAction::Prune;
        }
        let rep_off = tables.rep_offset[internal_id];
        let delta_kind = if rep_off == u32::MAX {
            shap_quad_scale_mul_into(
                &mut p_child[..nq],
                &p_parent[..nq],
                z_e,
                &rule.one_minus_u[..nq],
                backend,
            );
            DELTA_COLD_UNREP
        } else {
            let off = rep_off as usize;
            let z_new = tables.rep_cold_quad[off] * z_e;
            let cold_p_scale = &tables.rep_cold_quad[off + 1..off + 1 + nq];
            shap_quad_scale_mul_into(
                &mut p_child[..nq],
                &p_parent[..nq],
                z_new,
                cold_p_scale,
                backend,
            );
            DELTA_COLD_REP
        };
        feat_o[lf] = false;
        EdgeAction::VisitWithDelta { delta_kind }
    } else {
        let z_zero_bit = if dir == 0 {
            EDGE_FLAG_LEFT_Z_ZERO
        } else {
            EDGE_FLAG_RIGHT_Z_ZERO
        };
        if (tables.node_flags[internal_id] & z_zero_bit) != 0 {
            return EdgeAction::Prune;
        }
        shap_quad_scale_into(&mut p_child[..nq], z_e, &p_parent[..nq], backend);
        feat_o[lf] = false;
        EdgeAction::VisitNoDelta {
            mutated_state: true,
        }
    }
}

/// Resolves the precomputed delta slice for dynamic quadrature order `nq > 32`.
#[inline]
fn delta_slice_dynamic<'a>(
    rule: &'a DynamicGlRule,
    tables: &'a LinearEdgeTables,
    internal_id: usize,
    delta_kind: u8,
) -> Option<&'a [f64]> {
    let nq = rule.u.len();
    match delta_kind {
        DELTA_NONE => None,
        DELTA_HOT_LEFT => {
            let base = (internal_id * 2) * (2 * nq) + nq;
            Some(&tables.hot_quad[base..base + nq])
        }
        DELTA_HOT_RIGHT => {
            let base = (internal_id * 2 + 1) * (2 * nq) + nq;
            Some(&tables.hot_quad[base..base + nq])
        }
        DELTA_COLD_UNREP => Some(&rule.neg_inv_one_minus_u),
        _ => {
            let off = tables.rep_offset[internal_id] as usize;
            Some(&tables.rep_cold_quad[off + 1 + nq..off + 1 + 2 * nq])
        }
    }
}

/// Dynamic-order Gauss-Legendre Linear TreeSHAP kernel for `max_depth > 64`.
fn eval_tree_linear_dynamic<const LOCAL_OUT: bool, R: RowHandle>(
    tree: &FlatShapView<'_>,
    row: R,
    rule: &DynamicGlRule,
    cond: FeatureCondition,
    scratch: &mut LinearScratchRef<'_>,
    phi_out: &mut [f64],
) -> Result<()> {
    let nq = rule.u.len();
    debug_assert_eq!(nq, tree.linear_tables.nq);
    let backend = resolve_shap_backend(KernelBackend::Auto);
    let nodes = &tree.nodes;
    let cat_bitsets = &tree.cat_bitsets;
    let r_left = &tree.r_left;
    let r_right = &tree.r_right;
    let local_feats = &tree.local_feat;
    let tables = &tree.linear_tables;
    let stride = scratch.stride;

    scratch.p_buf[..nq].copy_from_slice(&rule.w);
    scratch.stack[0] = LinearStackFrame::EMPTY;
    let mut stack_len = 1usize;

    while stack_len > 0 {
        let depth = stack_len - 1;
        let top = scratch.stack[depth];
        let node_idx = top.node as usize;
        let node = &nodes[node_idx];
        let d_off = depth * stride;

        match top.stage {
            0 => {
                if node.is_leaf() {
                    let v = node.leaf_value();
                    let p_slice = &scratch.p_buf[d_off..d_off + nq];
                    let b_slice = &mut scratch.b_buf[d_off..d_off + nq];
                    shap_quad_scale_into(b_slice, v, p_slice, backend);
                    stack_len -= 1;
                    continue;
                }

                let val = row.feature_f64(node.feature as usize);
                let go_left = eval_node_goes_left_finite(node, cat_bitsets, val)?;

                let internal_id = tables.internal_id[node_idx] as usize;
                let lf = local_feats[node_idx];
                let saved_o = scratch.feat_o[lf as usize];

                let c_off = (depth + 1) * stride;
                let (p_head, p_tail) = scratch.p_buf.split_at_mut(c_off);
                let p_parent = &p_head[d_off..d_off + nq];
                let p_child = &mut p_tail[..nq];

                let action = prepare_edge_dynamic(
                    rule,
                    tables,
                    cond,
                    internal_id,
                    0,
                    lf,
                    r_left[node_idx],
                    go_left,
                    saved_o,
                    p_parent,
                    p_child,
                    scratch.feat_o,
                    backend,
                );

                let left_idx = node.left_child as usize;
                let left_resolved = match action {
                    EdgeAction::Prune => {
                        scratch.b_buf[d_off..d_off + nq].fill(0.0);
                        true
                    }
                    EdgeAction::VisitNoDelta { mutated_state } => {
                        if nodes[left_idx].is_leaf() {
                            if mutated_state {
                                scratch.feat_o[lf as usize] = saved_o;
                            }
                            let v = nodes[left_idx].leaf_value();
                            shap_quad_scale_into(
                                &mut scratch.b_buf[d_off..d_off + nq],
                                v,
                                &scratch.p_buf[c_off..c_off + nq],
                                backend,
                            );
                            true
                        } else {
                            let frame = &mut scratch.stack[depth];
                            frame.internal_id = internal_id as u32;
                            frame.local_feat = lf;
                            frame.global_feat = node.feature;
                            frame.saved_o = saved_o;
                            frame.go_left = go_left;
                            frame.left_pruned = false;
                            frame.child_delta_kind = DELTA_NONE;
                            frame.child_mutated_state = mutated_state;
                            frame.stage = 1;
                            scratch.stack[stack_len] = LinearStackFrame {
                                node: node.left_child,
                                ..LinearStackFrame::EMPTY
                            };
                            stack_len += 1;
                            false
                        }
                    }
                    EdgeAction::VisitWithDelta { delta_kind } => {
                        if nodes[left_idx].is_leaf() {
                            scratch.feat_o[lf as usize] = saved_o;
                            let v = nodes[left_idx].leaf_value();
                            shap_quad_scale_into(
                                &mut scratch.b_buf[d_off..d_off + nq],
                                v,
                                &scratch.p_buf[c_off..c_off + nq],
                                backend,
                            );
                            if let Some(delta) =
                                delta_slice_dynamic(rule, tables, internal_id, delta_kind)
                            {
                                let b_parent = &scratch.b_buf[d_off..d_off + nq];
                                let out_idx = if LOCAL_OUT {
                                    lf as usize
                                } else {
                                    node.feature as usize
                                };
                                phi_out[out_idx] +=
                                    shap_quad_dot_checked(delta, b_parent, backend)?;
                            }
                            true
                        } else {
                            let frame = &mut scratch.stack[depth];
                            frame.internal_id = internal_id as u32;
                            frame.local_feat = lf;
                            frame.global_feat = node.feature;
                            frame.saved_o = saved_o;
                            frame.go_left = go_left;
                            frame.left_pruned = false;
                            frame.child_delta_kind = delta_kind;
                            frame.child_mutated_state = true;
                            frame.stage = 1;
                            scratch.stack[stack_len] = LinearStackFrame {
                                node: node.left_child,
                                ..LinearStackFrame::EMPTY
                            };
                            stack_len += 1;
                            false
                        }
                    }
                };

                if !left_resolved {
                    continue;
                }

                // Left child resolved inline (pruned or leaf): immediately process right child.
                let (p_head, p_tail) = scratch.p_buf.split_at_mut(c_off);
                let p_parent = &p_head[d_off..d_off + nq];
                let p_child = &mut p_tail[..nq];

                let right_action = prepare_edge_dynamic(
                    rule,
                    tables,
                    cond,
                    internal_id,
                    1,
                    lf,
                    r_right[node_idx],
                    !go_left,
                    saved_o,
                    p_parent,
                    p_child,
                    scratch.feat_o,
                    backend,
                );

                let right_idx = node.right_child() as usize;
                match right_action {
                    EdgeAction::Prune => {
                        stack_len -= 1;
                    }
                    EdgeAction::VisitNoDelta { mutated_state } => {
                        if nodes[right_idx].is_leaf() {
                            if mutated_state {
                                scratch.feat_o[lf as usize] = saved_o;
                            }
                            let v = nodes[right_idx].leaf_value();
                            shap_quad_scale_add_in_place(
                                &mut scratch.b_buf[d_off..d_off + nq],
                                v,
                                &scratch.p_buf[c_off..c_off + nq],
                                backend,
                            );
                            stack_len -= 1;
                        } else {
                            let frame = &mut scratch.stack[depth];
                            frame.internal_id = internal_id as u32;
                            frame.local_feat = lf;
                            frame.global_feat = node.feature;
                            frame.saved_o = saved_o;
                            frame.child_delta_kind = DELTA_NONE;
                            frame.child_mutated_state = mutated_state;
                            frame.stage = 2;
                            scratch.stack[stack_len] = LinearStackFrame {
                                node: node.right_child(),
                                ..LinearStackFrame::EMPTY
                            };
                            stack_len += 1;
                        }
                    }
                    EdgeAction::VisitWithDelta { delta_kind } => {
                        if nodes[right_idx].is_leaf() {
                            scratch.feat_o[lf as usize] = saved_o;
                            let v = nodes[right_idx].leaf_value();
                            if let Some(delta) =
                                delta_slice_dynamic(rule, tables, internal_id, delta_kind)
                            {
                                let p_child = &scratch.p_buf[c_off..c_off + nq];
                                let out_idx = if LOCAL_OUT {
                                    lf as usize
                                } else {
                                    node.feature as usize
                                };
                                let prod = v * shap_quad_dot_checked(delta, p_child, backend)?;
                                if prod.is_finite() {
                                    phi_out[out_idx] += prod;
                                } else {
                                    let b_child = &mut scratch.b_buf[c_off..c_off + nq];
                                    shap_quad_scale_into(b_child, v, p_child, backend);
                                    phi_out[out_idx] +=
                                        shap_quad_dot_checked(delta, b_child, backend)?;
                                }
                            }
                            shap_quad_scale_add_in_place(
                                &mut scratch.b_buf[d_off..d_off + nq],
                                v,
                                &scratch.p_buf[c_off..c_off + nq],
                                backend,
                            );
                            stack_len -= 1;
                        } else {
                            let frame = &mut scratch.stack[depth];
                            frame.internal_id = internal_id as u32;
                            frame.local_feat = lf;
                            frame.global_feat = node.feature;
                            frame.saved_o = saved_o;
                            frame.child_delta_kind = delta_kind;
                            frame.child_mutated_state = true;
                            frame.stage = 2;
                            scratch.stack[stack_len] = LinearStackFrame {
                                node: node.right_child(),
                                ..LinearStackFrame::EMPTY
                            };
                            stack_len += 1;
                        }
                    }
                }
            }
            1 => {
                let c_off = (depth + 1) * stride;
                let lf = top.local_feat;
                let internal_id = top.internal_id as usize;
                if top.child_mutated_state {
                    scratch.feat_o[lf as usize] = top.saved_o;
                }
                if let Some(delta) =
                    delta_slice_dynamic(rule, tables, internal_id, top.child_delta_kind)
                {
                    let b_child = &scratch.b_buf[c_off..c_off + nq];
                    let out_idx = if LOCAL_OUT {
                        lf as usize
                    } else {
                        top.global_feat as usize
                    };
                    phi_out[out_idx] += shap_quad_dot_checked(delta, b_child, backend)?;
                }
                let (b_head, b_tail) = scratch.b_buf.split_at_mut(c_off);
                b_head[d_off..d_off + nq].copy_from_slice(&b_tail[..nq]);

                let (p_head, p_tail) = scratch.p_buf.split_at_mut(c_off);
                let p_parent = &p_head[d_off..d_off + nq];
                let p_child = &mut p_tail[..nq];

                let action = prepare_edge_dynamic(
                    rule,
                    tables,
                    cond,
                    internal_id,
                    1,
                    lf,
                    r_right[node_idx],
                    !top.go_left,
                    top.saved_o,
                    p_parent,
                    p_child,
                    scratch.feat_o,
                    backend,
                );

                let right_idx = node.right_child() as usize;
                match action {
                    EdgeAction::Prune => {
                        stack_len -= 1;
                    }
                    EdgeAction::VisitNoDelta { mutated_state } => {
                        if nodes[right_idx].is_leaf() {
                            if mutated_state {
                                scratch.feat_o[lf as usize] = top.saved_o;
                            }
                            let v = nodes[right_idx].leaf_value();
                            shap_quad_scale_add_in_place(
                                &mut scratch.b_buf[d_off..d_off + nq],
                                v,
                                &scratch.p_buf[c_off..c_off + nq],
                                backend,
                            );
                            stack_len -= 1;
                        } else {
                            let frame = &mut scratch.stack[depth];
                            frame.child_delta_kind = DELTA_NONE;
                            frame.child_mutated_state = mutated_state;
                            frame.stage = 2;
                            scratch.stack[stack_len] = LinearStackFrame {
                                node: node.right_child(),
                                ..LinearStackFrame::EMPTY
                            };
                            stack_len += 1;
                        }
                    }
                    EdgeAction::VisitWithDelta { delta_kind } => {
                        if nodes[right_idx].is_leaf() {
                            scratch.feat_o[lf as usize] = top.saved_o;
                            let v = nodes[right_idx].leaf_value();
                            if let Some(delta) =
                                delta_slice_dynamic(rule, tables, internal_id, delta_kind)
                            {
                                let p_child = &scratch.p_buf[c_off..c_off + nq];
                                let out_idx = if LOCAL_OUT {
                                    lf as usize
                                } else {
                                    top.global_feat as usize
                                };
                                let prod = v * shap_quad_dot_checked(delta, p_child, backend)?;
                                if prod.is_finite() {
                                    phi_out[out_idx] += prod;
                                } else {
                                    let b_child = &mut scratch.b_buf[c_off..c_off + nq];
                                    shap_quad_scale_into(b_child, v, p_child, backend);
                                    phi_out[out_idx] +=
                                        shap_quad_dot_checked(delta, b_child, backend)?;
                                }
                            }
                            shap_quad_scale_add_in_place(
                                &mut scratch.b_buf[d_off..d_off + nq],
                                v,
                                &scratch.p_buf[c_off..c_off + nq],
                                backend,
                            );
                            stack_len -= 1;
                        } else {
                            let frame = &mut scratch.stack[depth];
                            frame.child_delta_kind = delta_kind;
                            frame.child_mutated_state = true;
                            frame.stage = 2;
                            scratch.stack[stack_len] = LinearStackFrame {
                                node: node.right_child(),
                                ..LinearStackFrame::EMPTY
                            };
                            stack_len += 1;
                        }
                    }
                }
            }
            _ => {
                let c_off = (depth + 1) * stride;
                let lf = top.local_feat;
                let internal_id = top.internal_id as usize;
                if top.child_mutated_state {
                    scratch.feat_o[lf as usize] = top.saved_o;
                }
                if let Some(delta) =
                    delta_slice_dynamic(rule, tables, internal_id, top.child_delta_kind)
                {
                    let b_child = &scratch.b_buf[c_off..c_off + nq];
                    let out_idx = if LOCAL_OUT {
                        lf as usize
                    } else {
                        top.global_feat as usize
                    };
                    phi_out[out_idx] += shap_quad_dot_checked(delta, b_child, backend)?;
                }
                let (b_head, b_tail) = scratch.b_buf.split_at_mut(c_off);
                let b_parent = &mut b_head[d_off..d_off + nq];
                let b_child = &b_tail[..nq];
                shap_quad_add_in_place(b_parent, b_child, backend);
                stack_len -= 1;
            }
        }
    }

    Ok(())
}

/// Evaluates a Cold->Cold child edge for a vector-leaf (`K >= 2`) [`FlatTree`] in
/// output-contiguous `[q * k_dim + k]` layout.
#[allow(clippy::too_many_arguments)]
#[inline(always)]
fn eval_flat_vec_cold_stay_cold_const<
    const NQ: usize,
    const CONDITIONED: bool,
    R: RowHandle,
    F: FeatOAccess,
>(
    view: &FlatShapView<'_>,
    leaf_values: &[f64],
    k_dim: usize,
    row: R,
    rule: &FixedGlRule<NQ>,
    cond: FeatureCondition,
    internal_id: usize,
    dir: usize,
    child_idx: usize,
    z_e: f64,
    p_parent: &[f64; NQ],
    b_out: &mut [f64],
    b_aux: &mut [f64],
    feat_o: &mut F,
    phi_local: &mut [f64],
    backend: KernelBackend,
    err_slot: &mut Option<ArborError>,
) -> bool {
    let k_nq = k_dim * NQ;
    let z_zero_bit = if dir == 0 {
        EDGE_FLAG_LEFT_Z_ZERO
    } else {
        EDGE_FLAG_RIGHT_Z_ZERO
    };
    if (view.linear_tables.node_flags[internal_id] & z_zero_bit) != 0 {
        b_out[..k_nq].fill(0.0);
        return true;
    }
    let child_node = &view.nodes[child_idx];
    if child_node.is_leaf() {
        let lid = child_node.leaf_id() as usize;
        let v_slice = &leaf_values[lid * k_dim..(lid + 1) * k_dim];
        let mut p_s = [0.0_f64; NQ];
        for q in 0..NQ {
            p_s[q] = p_parent[q] * z_e;
        }
        shap_vec_outer_init(&p_s, v_slice, NQ, k_dim, b_out, backend);
        true
    } else {
        let mut p_child = [0.0_f64; NQ];
        for q in 0..NQ {
            p_child[q] = p_parent[q] * z_e;
        }
        eval_flat_vec_node_const::<NQ, CONDITIONED, R, F>(
            view,
            leaf_values,
            k_dim,
            row,
            rule,
            cond,
            child_idx,
            &p_child,
            b_out,
            b_aux,
            feat_o,
            phi_local,
            backend,
            err_slot,
        )
    }
}

/// Single-pass multi-output (`K >= 2`) recursive Gauss-Legendre Linear TreeSHAP kernel for
/// vector-leaf [`FlatTree`] (`max_depth <= 64`, output-contiguous `[q * k_dim + k]` SIMD layout).
#[allow(clippy::too_many_arguments)]
fn eval_flat_vec_node_const<
    const NQ: usize,
    const CONDITIONED: bool,
    R: RowHandle,
    F: FeatOAccess,
>(
    view: &FlatShapView<'_>,
    leaf_values: &[f64],
    k_dim: usize,
    row: R,
    rule: &FixedGlRule<NQ>,
    cond: FeatureCondition,
    node_idx: usize,
    p_node: &[f64; NQ],
    b_out: &mut [f64],
    b_aux: &mut [f64],
    feat_o: &mut F,
    phi_local: &mut [f64],
    backend: KernelBackend,
    err_slot: &mut Option<ArborError>,
) -> bool {
    let k_nq = k_dim * NQ;
    let node = &view.nodes[node_idx];
    let val = row.feature_f64(node.feature as usize);
    let go_left = match eval_node_goes_left_finite(node, view.cat_bitsets, val) {
        Ok(b) => b,
        Err(e) => {
            *err_slot = Some(e);
            return false;
        }
    };

    let lf = view.local_feat[node_idx];
    let left_idx = node.left_child as usize;
    let right_idx = node.right_child() as usize;

    if CONDITIONED {
        match cond {
            FeatureCondition::InS(cf) if cf == lf => {
                let child_idx = if go_left { left_idx } else { right_idx };
                let child_node = &view.nodes[child_idx];
                if child_node.is_leaf() {
                    let lid = child_node.leaf_id() as usize;
                    let v_slice = &leaf_values[lid * k_dim..(lid + 1) * k_dim];
                    shap_vec_outer_init(p_node, v_slice, NQ, k_dim, b_out, backend);
                    return true;
                }
                return eval_flat_vec_node_const::<NQ, CONDITIONED, R, F>(
                    view,
                    leaf_values,
                    k_dim,
                    row,
                    rule,
                    cond,
                    child_idx,
                    p_node,
                    b_out,
                    b_aux,
                    feat_o,
                    phi_local,
                    backend,
                    err_slot,
                );
            }
            FeatureCondition::NotInS(cf) if cf == lf => {
                let (b_second, b_next_aux) = b_aux.split_at_mut(k_nq);
                let z_l = view.r_left[node_idx];
                if z_l == 0.0 {
                    b_out[..k_nq].fill(0.0);
                } else {
                    let child_node = &view.nodes[left_idx];
                    if child_node.is_leaf() {
                        let lid = child_node.leaf_id() as usize;
                        let v_slice = &leaf_values[lid * k_dim..(lid + 1) * k_dim];
                        let mut p_s = [0.0_f64; NQ];
                        for q in 0..NQ {
                            p_s[q] = p_node[q] * z_l;
                        }
                        shap_vec_outer_init(&p_s, v_slice, NQ, k_dim, b_out, backend);
                    } else {
                        let mut p_child = [0.0_f64; NQ];
                        for q in 0..NQ {
                            p_child[q] = p_node[q] * z_l;
                        }
                        if !eval_flat_vec_node_const::<NQ, CONDITIONED, R, F>(
                            view,
                            leaf_values,
                            k_dim,
                            row,
                            rule,
                            cond,
                            left_idx,
                            &p_child,
                            b_out,
                            b_next_aux,
                            feat_o,
                            phi_local,
                            backend,
                            err_slot,
                        ) {
                            return false;
                        }
                    }
                }
                let z_r = view.r_right[node_idx];
                if z_r != 0.0 {
                    let child_node = &view.nodes[right_idx];
                    if child_node.is_leaf() {
                        let lid = child_node.leaf_id() as usize;
                        let v_slice = &leaf_values[lid * k_dim..(lid + 1) * k_dim];
                        let mut p_s = [0.0_f64; NQ];
                        for q in 0..NQ {
                            p_s[q] = p_node[q] * z_r;
                        }
                        shap_vec_outer_init(&p_s, v_slice, NQ, k_dim, b_second, backend);
                        shap_quad_add_in_place(&mut b_out[..k_nq], &b_second[..k_nq], backend);
                    } else {
                        let mut p_child = [0.0_f64; NQ];
                        for q in 0..NQ {
                            p_child[q] = p_node[q] * z_r;
                        }
                        if !eval_flat_vec_node_const::<NQ, CONDITIONED, R, F>(
                            view,
                            leaf_values,
                            k_dim,
                            row,
                            rule,
                            cond,
                            right_idx,
                            &p_child,
                            b_second,
                            b_next_aux,
                            feat_o,
                            phi_local,
                            backend,
                            err_slot,
                        ) {
                            return false;
                        }
                        shap_quad_add_in_place(&mut b_out[..k_nq], &b_second[..k_nq], backend);
                    }
                }
                return true;
            }
            _ => {}
        }
    }

    let tables = view.linear_tables;
    let internal_id = tables.internal_id[node_idx] as usize;
    let lf_usize = lf as usize;
    let (b_second, b_next_aux) = b_aux.split_at_mut(k_nq);

    if feat_o.is_hot(lf_usize) {
        let phi_base = lf_usize * k_dim;
        let (hot_dir, hot_idx, cold_dir, cold_idx, z_cold) = if go_left {
            (0usize, left_idx, 1usize, right_idx, view.r_right[node_idx])
        } else {
            (1usize, right_idx, 0usize, left_idx, view.r_left[node_idx])
        };

        // --- Case 1: Hot child stays Hot ---
        let base = (internal_id * 2 + hot_dir) * (2 * NQ);
        let p_mult = &tables.hot_quad[base..base + NQ];
        let delta_hot = &tables.hot_quad[base + NQ..base + 2 * NQ];
        let hot_node = &view.nodes[hot_idx];
        if hot_node.is_leaf() {
            let lid = hot_node.leaf_id() as usize;
            let v_slice = &leaf_values[lid * k_dim..(lid + 1) * k_dim];
            let mut p_s = [0.0_f64; NQ];
            for q in 0..NQ {
                p_s[q] = p_node[q] * p_mult[q];
            }
            shap_vec_outer_init(&p_s, v_slice, NQ, k_dim, b_out, backend);
        } else {
            let mut p_child = [0.0_f64; NQ];
            for q in 0..NQ {
                p_child[q] = p_node[q] * p_mult[q];
            }
            if !eval_flat_vec_node_const::<NQ, CONDITIONED, R, F>(
                view,
                leaf_values,
                k_dim,
                row,
                rule,
                cond,
                hot_idx,
                &p_child,
                b_out,
                b_next_aux,
                feat_o,
                phi_local,
                backend,
                err_slot,
            ) {
                return false;
            }
        }
        if let Err(e) = shap_vec_contract_quad_add(
            delta_hot,
            b_out,
            NQ,
            k_dim,
            &mut phi_local[phi_base..phi_base + k_dim],
            backend,
        ) {
            *err_slot = Some(e);
            return false;
        }

        // --- Case 2: Cold child diverges Hot -> Cold ---
        let cold_z_zero_bit = if cold_dir == 0 {
            EDGE_FLAG_LEFT_Z_ZERO
        } else {
            EDGE_FLAG_RIGHT_Z_ZERO
        };
        if (tables.node_flags[internal_id] & cold_z_zero_bit) != 0 {
            return true;
        }

        let cold_node = &view.nodes[cold_idx];
        let rep_off = tables.rep_offset[internal_id];
        if rep_off == u32::MAX {
            if cold_node.is_leaf() {
                let lid = cold_node.leaf_id() as usize;
                let v_slice = &leaf_values[lid * k_dim..(lid + 1) * k_dim];
                for (k, &vk) in v_slice.iter().enumerate() {
                    let vz = vk * z_cold;
                    let mut pvz = [0.0_f64; NQ];
                    let mut b_cold_k = [0.0_f64; NQ];
                    for q in 0..NQ {
                        let t = p_node[q] * vz;
                        pvz[q] = t;
                        let bq = t * rule.one_minus_u[q];
                        b_cold_k[q] = bq;
                        b_out[q * k_dim + k] += bq;
                    }
                    let s = sum_quad_const::<NQ>(&pvz);
                    if s.is_finite() {
                        phi_local[phi_base + k] -= s;
                    } else {
                        match dot_cold(&rule.neg_inv_one_minus_u, &b_cold_k) {
                            Ok(v) => phi_local[phi_base + k] += v,
                            Err(e) => {
                                *err_slot = Some(e);
                                return false;
                            }
                        }
                    }
                }
            } else {
                let mut p_child = [0.0_f64; NQ];
                for q in 0..NQ {
                    p_child[q] = (p_node[q] * z_cold) * rule.one_minus_u[q];
                }
                let prev = feat_o.set_cold(lf_usize);
                let ok = eval_flat_vec_node_const::<NQ, CONDITIONED, R, F>(
                    view,
                    leaf_values,
                    k_dim,
                    row,
                    rule,
                    cond,
                    cold_idx,
                    &p_child,
                    b_second,
                    b_next_aux,
                    feat_o,
                    phi_local,
                    backend,
                    err_slot,
                );
                feat_o.restore(lf_usize, prev);
                if !ok {
                    return false;
                }
                if let Err(e) = shap_vec_contract_quad_add(
                    &rule.neg_inv_one_minus_u,
                    b_second,
                    NQ,
                    k_dim,
                    &mut phi_local[phi_base..phi_base + k_dim],
                    backend,
                ) {
                    *err_slot = Some(e);
                    return false;
                }
                shap_quad_add_in_place(&mut b_out[..k_nq], &b_second[..k_nq], backend);
            }
        } else {
            let off = rep_off as usize;
            let z_new = tables.rep_cold_quad[off] * z_cold;
            let cold_p_scale = &tables.rep_cold_quad[off + 1..off + 1 + NQ];
            let delta_cold = &tables.rep_cold_quad[off + 1 + NQ..off + 1 + 2 * NQ];
            if cold_node.is_leaf() {
                let lid = cold_node.leaf_id() as usize;
                let v_slice = &leaf_values[lid * k_dim..(lid + 1) * k_dim];
                let mut p_s = [0.0_f64; NQ];
                for q in 0..NQ {
                    p_s[q] = (p_node[q] * z_new) * cold_p_scale[q];
                }
                shap_vec_outer_init(&p_s, v_slice, NQ, k_dim, b_second, backend);
            } else {
                let mut p_child = [0.0_f64; NQ];
                for q in 0..NQ {
                    p_child[q] = (p_node[q] * z_new) * cold_p_scale[q];
                }
                let prev = feat_o.set_cold(lf_usize);
                let ok = eval_flat_vec_node_const::<NQ, CONDITIONED, R, F>(
                    view,
                    leaf_values,
                    k_dim,
                    row,
                    rule,
                    cond,
                    cold_idx,
                    &p_child,
                    b_second,
                    b_next_aux,
                    feat_o,
                    phi_local,
                    backend,
                    err_slot,
                );
                feat_o.restore(lf_usize, prev);
                if !ok {
                    return false;
                }
            }
            if let Err(e) = shap_vec_contract_quad_add(
                delta_cold,
                b_second,
                NQ,
                k_dim,
                &mut phi_local[phi_base..phi_base + k_dim],
                backend,
            ) {
                *err_slot = Some(e);
                return false;
            }
            shap_quad_add_in_place(&mut b_out[..k_nq], &b_second[..k_nq], backend);
        }

        true
    } else {
        // --- Case 3: Both children stay Cold ---
        if !eval_flat_vec_cold_stay_cold_const::<NQ, CONDITIONED, R, F>(
            view,
            leaf_values,
            k_dim,
            row,
            rule,
            cond,
            internal_id,
            0,
            left_idx,
            view.r_left[node_idx],
            p_node,
            b_out,
            b_next_aux,
            feat_o,
            phi_local,
            backend,
            err_slot,
        ) {
            return false;
        }
        if !eval_flat_vec_cold_stay_cold_const::<NQ, CONDITIONED, R, F>(
            view,
            leaf_values,
            k_dim,
            row,
            rule,
            cond,
            internal_id,
            1,
            right_idx,
            view.r_right[node_idx],
            p_node,
            b_second,
            b_next_aux,
            feat_o,
            phi_local,
            backend,
            err_slot,
        ) {
            return false;
        }
        shap_quad_add_in_place(&mut b_out[..k_nq], &b_second[..k_nq], backend);
        true
    }
}

/// Entry point for compile-time `NQ <= 32` (`max_depth <= 64`) vector-leaf (`K >= 2`) [`FlatTree`].
#[allow(clippy::too_many_arguments)]
#[inline]
fn eval_tree_linear_flat_vec_const<const NQ: usize, const CONDITIONED: bool, R: RowHandle>(
    view: &FlatShapView<'_>,
    leaf_values: &[f64],
    k_dim: usize,
    row: R,
    rule: &FixedGlRule<NQ>,
    cond: FeatureCondition,
    scratch: &mut LinearScratchRef<'_>,
    phi_local: &mut [f64],
) -> Result<()> {
    if view.nodes[0].is_leaf() {
        return Ok(());
    }
    let backend = resolve_shap_backend(KernelBackend::Auto);
    let k_nq = k_dim * NQ;
    let (b_root, b_aux) = scratch.b_aux.split_at_mut(k_nq);
    let p_root = rule.w;
    let mut err_slot: Option<ArborError> = None;

    let ok = if view.local_to_global.len() <= 64 {
        let mut mask = MaskFeatO(u64::MAX);
        eval_flat_vec_node_const::<NQ, CONDITIONED, R, MaskFeatO>(
            view,
            leaf_values,
            k_dim,
            row,
            rule,
            cond,
            0,
            &p_root,
            b_root,
            b_aux,
            &mut mask,
            phi_local,
            backend,
            &mut err_slot,
        )
    } else {
        let mut slice_state = SliceFeatO(scratch.feat_o);
        eval_flat_vec_node_const::<NQ, CONDITIONED, R, SliceFeatO<'_>>(
            view,
            leaf_values,
            k_dim,
            row,
            rule,
            cond,
            0,
            &p_root,
            b_root,
            b_aux,
            &mut slice_state,
            phi_local,
            backend,
            &mut err_slot,
        )
    };
    if ok {
        Ok(())
    } else {
        Err(err_slot.unwrap_or(ArborError::InvalidData {
            context: "eval_tree_linear_flat_vec_const",
            reason: "internal error: missing failure payload".to_string(),
        }))
    }
}

/// Dynamic-order Gauss-Legendre Linear TreeSHAP kernel for vector-leaf (`K >= 2`) [`FlatTree`]
/// with `max_depth > 64` (`nq > 32`), accumulating into `phi_local[lf * k_dim + k]`.
#[allow(clippy::too_many_arguments)]
fn eval_tree_linear_flat_vec_dynamic<R: RowHandle>(
    view: &FlatShapView<'_>,
    leaf_values: &[f64],
    k_dim: usize,
    row: R,
    rule: &DynamicGlRule,
    cond: FeatureCondition,
    scratch: &mut LinearScratchRef<'_>,
    phi_local: &mut [f64],
) -> Result<()> {
    let nq = rule.u.len();
    debug_assert_eq!(nq, view.linear_tables.nq);
    let backend = resolve_shap_backend(KernelBackend::Auto);
    let nodes = view.nodes;
    let cat_bitsets = view.cat_bitsets;
    let r_left = view.r_left;
    let r_right = view.r_right;
    let local_feats = view.local_feat;
    let tables = view.linear_tables;
    let p_stride = scratch.stride;
    let b_stride = p_stride * k_dim;
    let k_nq = k_dim * nq;

    scratch.p_buf[..nq].copy_from_slice(&rule.w);
    scratch.stack[0] = LinearStackFrame::EMPTY;
    let mut stack_len = 1usize;

    while stack_len > 0 {
        let depth = stack_len - 1;
        let top = scratch.stack[depth];
        let node_idx = top.node as usize;
        let node = &nodes[node_idx];
        let d_p = depth * p_stride;
        let d_b = depth * b_stride;

        match top.stage {
            0 => {
                if node.is_leaf() {
                    let lid = node.leaf_id() as usize;
                    let v_slice = &leaf_values[lid * k_dim..(lid + 1) * k_dim];
                    let p_slice = &scratch.p_buf[d_p..d_p + nq];
                    let b_slice = &mut scratch.b_buf[d_b..d_b + k_nq];
                    shap_vec_outer_init(p_slice, v_slice, nq, k_dim, b_slice, backend);
                    stack_len -= 1;
                    continue;
                }

                let val = row.feature_f64(node.feature as usize);
                let go_left = eval_node_goes_left_finite(node, cat_bitsets, val)?;

                let internal_id = tables.internal_id[node_idx] as usize;
                let lf = local_feats[node_idx];
                let saved_o = scratch.feat_o[lf as usize];

                let c_p = (depth + 1) * p_stride;
                let (p_head, p_tail) = scratch.p_buf.split_at_mut(c_p);
                let p_parent = &p_head[d_p..d_p + nq];
                let p_child = &mut p_tail[..nq];

                let action = prepare_edge_dynamic(
                    rule,
                    tables,
                    cond,
                    internal_id,
                    0,
                    lf,
                    r_left[node_idx],
                    go_left,
                    saved_o,
                    p_parent,
                    p_child,
                    scratch.feat_o,
                    backend,
                );

                let (left_pruned, delta_kind, mutated) = match action {
                    EdgeAction::Prune => (true, DELTA_NONE, false),
                    EdgeAction::VisitNoDelta { mutated_state } => {
                        (false, DELTA_NONE, mutated_state)
                    }
                    EdgeAction::VisitWithDelta { delta_kind } => (false, delta_kind, true),
                };

                let frame = &mut scratch.stack[depth];
                frame.internal_id = internal_id as u32;
                frame.local_feat = lf;
                frame.global_feat = node.feature;
                frame.saved_o = saved_o;
                frame.go_left = go_left;
                frame.left_pruned = left_pruned;
                frame.child_delta_kind = delta_kind;
                frame.child_mutated_state = mutated;
                frame.stage = 1;

                if !left_pruned {
                    scratch.stack[stack_len] = LinearStackFrame {
                        node: node.left_child,
                        ..LinearStackFrame::EMPTY
                    };
                    stack_len += 1;
                }
            }
            1 => {
                let c_p = (depth + 1) * p_stride;
                let c_b = (depth + 1) * b_stride;
                let lf = top.local_feat;
                let internal_id = top.internal_id as usize;
                if !top.left_pruned {
                    if top.child_mutated_state {
                        scratch.feat_o[lf as usize] = top.saved_o;
                    }
                    if let Some(delta) =
                        delta_slice_dynamic(rule, tables, internal_id, top.child_delta_kind)
                    {
                        let b_child = &scratch.b_buf[c_b..c_b + k_nq];
                        let phi_base = (lf as usize) * k_dim;
                        shap_vec_contract_quad_add(
                            delta,
                            b_child,
                            nq,
                            k_dim,
                            &mut phi_local[phi_base..phi_base + k_dim],
                            backend,
                        )?;
                    }
                    let (b_head, b_tail) = scratch.b_buf.split_at_mut(c_b);
                    b_head[d_b..d_b + k_nq].copy_from_slice(&b_tail[..k_nq]);
                } else {
                    scratch.b_buf[d_b..d_b + k_nq].fill(0.0);
                }

                let (p_head, p_tail) = scratch.p_buf.split_at_mut(c_p);
                let p_parent = &p_head[d_p..d_p + nq];
                let p_child = &mut p_tail[..nq];

                let action = prepare_edge_dynamic(
                    rule,
                    tables,
                    cond,
                    internal_id,
                    1,
                    lf,
                    r_right[node_idx],
                    !top.go_left,
                    top.saved_o,
                    p_parent,
                    p_child,
                    scratch.feat_o,
                    backend,
                );

                match action {
                    EdgeAction::Prune => {
                        stack_len -= 1;
                    }
                    EdgeAction::VisitNoDelta { mutated_state } => {
                        let frame = &mut scratch.stack[depth];
                        frame.child_delta_kind = DELTA_NONE;
                        frame.child_mutated_state = mutated_state;
                        frame.stage = 2;
                        scratch.stack[stack_len] = LinearStackFrame {
                            node: node.right_child(),
                            ..LinearStackFrame::EMPTY
                        };
                        stack_len += 1;
                    }
                    EdgeAction::VisitWithDelta { delta_kind } => {
                        let frame = &mut scratch.stack[depth];
                        frame.child_delta_kind = delta_kind;
                        frame.child_mutated_state = true;
                        frame.stage = 2;
                        scratch.stack[stack_len] = LinearStackFrame {
                            node: node.right_child(),
                            ..LinearStackFrame::EMPTY
                        };
                        stack_len += 1;
                    }
                }
            }
            _ => {
                let c_b = (depth + 1) * b_stride;
                let lf = top.local_feat;
                let internal_id = top.internal_id as usize;
                if top.child_mutated_state {
                    scratch.feat_o[lf as usize] = top.saved_o;
                }
                if let Some(delta) =
                    delta_slice_dynamic(rule, tables, internal_id, top.child_delta_kind)
                {
                    let b_child = &scratch.b_buf[c_b..c_b + k_nq];
                    let phi_base = (lf as usize) * k_dim;
                    shap_vec_contract_quad_add(
                        delta,
                        b_child,
                        nq,
                        k_dim,
                        &mut phi_local[phi_base..phi_base + k_dim],
                        backend,
                    )?;
                }
                let (b_head, b_tail) = scratch.b_buf.split_at_mut(c_b);
                let b_parent = &mut b_head[d_b..d_b + k_nq];
                let b_child = &b_tail[..k_nq];
                shap_quad_add_in_place(b_parent, b_child, backend);
                stack_len -= 1;
            }
        }
    }

    Ok(())
}

/// Borrowed view over a compiled [`ObliviousTree`] (`depth in 1..=16`, `NQ <= 8` always).
#[derive(Clone, Copy)]
struct ObliviousShapView<'a> {
    depth: usize,
    num_internal: usize,
    level_local_feat: &'a [u32],
    leaf_values: &'a [f64],
    r_left: &'a [f64],
    r_right: &'a [f64],
    linear_tables: &'a LinearEdgeTables,
}

/// Evaluates a Cold->Cold child edge for a scalar (`V == 1`) [`ObliviousTree`].
#[allow(clippy::too_many_arguments)]
#[inline(always)]
fn eval_oblivious_cold_stay_cold_const<const NQ: usize, const CONDITIONED: bool>(
    ov: &ObliviousShapView<'_>,
    level_go_left: &[bool; MAX_OBLIVIOUS_DEPTH],
    rule: &FixedGlRule<NQ>,
    cond: FeatureCondition,
    lvl: usize,
    u: usize,
    dir: usize,
    child_u: usize,
    z_e: f64,
    p_parent: &[f64; NQ],
    b_out: &mut [f64; NQ],
    feat_o: &mut MaskFeatO,
    phi_local: &mut [f64],
    err_slot: &mut Option<ArborError>,
) -> bool {
    let z_zero_bit = if dir == 0 {
        EDGE_FLAG_LEFT_Z_ZERO
    } else {
        EDGE_FLAG_RIGHT_Z_ZERO
    };
    if (ov.linear_tables.node_flags[u] & z_zero_bit) != 0 {
        *b_out = [0.0_f64; NQ];
        return true;
    }
    if lvl + 1 == ov.depth {
        let vz = ov.leaf_values[child_u - ov.num_internal] * z_e;
        for q in 0..NQ {
            b_out[q] = p_parent[q] * vz;
        }
        true
    } else {
        let mut p_child = [0.0_f64; NQ];
        for q in 0..NQ {
            p_child[q] = p_parent[q] * z_e;
        }
        eval_oblivious_node_const::<NQ, CONDITIONED>(
            ov,
            level_go_left,
            rule,
            cond,
            lvl + 1,
            child_u,
            &p_child,
            b_out,
            feat_o,
            phi_local,
            err_slot,
        )
    }
}

/// Scalar (`V == 1`) Gauss-Legendre Linear TreeSHAP over an implicit complete binary
/// [`ObliviousTree`] (`D <= 16`, `NQ <= 8`), reading hoisted `level_go_left[lvl]` with zero
/// `RowHandle` loads or split-flag branches.
#[allow(clippy::too_many_arguments)]
fn eval_oblivious_node_const<const NQ: usize, const CONDITIONED: bool>(
    ov: &ObliviousShapView<'_>,
    level_go_left: &[bool; MAX_OBLIVIOUS_DEPTH],
    rule: &FixedGlRule<NQ>,
    cond: FeatureCondition,
    lvl: usize,
    u: usize,
    p_node: &[f64; NQ],
    b_out: &mut [f64; NQ],
    feat_o: &mut MaskFeatO,
    phi_local: &mut [f64],
    err_slot: &mut Option<ArborError>,
) -> bool {
    let go_left = level_go_left[lvl];
    let lf = ov.level_local_feat[lvl];
    let left_u = 2 * u + 1;
    let right_u = 2 * u + 2;
    let children_are_leaves = lvl + 1 == ov.depth;

    if CONDITIONED {
        match cond {
            FeatureCondition::InS(cf) if cf == lf => {
                let child_u = if go_left { left_u } else { right_u };
                if children_are_leaves {
                    let v = ov.leaf_values[child_u - ov.num_internal];
                    for q in 0..NQ {
                        b_out[q] = p_node[q] * v;
                    }
                    return true;
                }
                return eval_oblivious_node_const::<NQ, CONDITIONED>(
                    ov,
                    level_go_left,
                    rule,
                    cond,
                    lvl + 1,
                    child_u,
                    p_node,
                    b_out,
                    feat_o,
                    phi_local,
                    err_slot,
                );
            }
            FeatureCondition::NotInS(cf) if cf == lf => {
                let z_l = ov.r_left[u];
                if z_l == 0.0 {
                    *b_out = [0.0_f64; NQ];
                } else if children_are_leaves {
                    let vz = ov.leaf_values[left_u - ov.num_internal] * z_l;
                    for q in 0..NQ {
                        b_out[q] = p_node[q] * vz;
                    }
                } else {
                    let mut p_child = [0.0_f64; NQ];
                    for q in 0..NQ {
                        p_child[q] = p_node[q] * z_l;
                    }
                    if !eval_oblivious_node_const::<NQ, CONDITIONED>(
                        ov,
                        level_go_left,
                        rule,
                        cond,
                        lvl + 1,
                        left_u,
                        &p_child,
                        b_out,
                        feat_o,
                        phi_local,
                        err_slot,
                    ) {
                        return false;
                    }
                }
                let z_r = ov.r_right[u];
                if z_r != 0.0 {
                    if children_are_leaves {
                        let vz = ov.leaf_values[right_u - ov.num_internal] * z_r;
                        for q in 0..NQ {
                            b_out[q] += p_node[q] * vz;
                        }
                    } else {
                        let mut p_child = [0.0_f64; NQ];
                        for q in 0..NQ {
                            p_child[q] = p_node[q] * z_r;
                        }
                        let mut b_right = [0.0_f64; NQ];
                        if !eval_oblivious_node_const::<NQ, CONDITIONED>(
                            ov,
                            level_go_left,
                            rule,
                            cond,
                            lvl + 1,
                            right_u,
                            &p_child,
                            &mut b_right,
                            feat_o,
                            phi_local,
                            err_slot,
                        ) {
                            return false;
                        }
                        for q in 0..NQ {
                            b_out[q] += b_right[q];
                        }
                    }
                }
                return true;
            }
            _ => {}
        }
    }

    let tables = ov.linear_tables;
    let lf_usize = lf as usize;

    if feat_o.is_hot(lf_usize) {
        let (hot_dir, hot_u, cold_dir, cold_u, z_cold) = if go_left {
            (0usize, left_u, 1usize, right_u, ov.r_right[u])
        } else {
            (1usize, right_u, 0usize, left_u, ov.r_left[u])
        };

        let base = (u * 2 + hot_dir) * (2 * NQ);
        let p_mult = &tables.hot_quad[base..base + NQ];
        let delta_hot = &tables.hot_quad[base + NQ..base + 2 * NQ];
        if children_are_leaves {
            let v = ov.leaf_values[hot_u - ov.num_internal];
            for q in 0..NQ {
                b_out[q] = (p_node[q] * p_mult[q]) * v;
            }
        } else {
            let mut p_child = [0.0_f64; NQ];
            for q in 0..NQ {
                p_child[q] = p_node[q] * p_mult[q];
            }
            if !eval_oblivious_node_const::<NQ, CONDITIONED>(
                ov,
                level_go_left,
                rule,
                cond,
                lvl + 1,
                hot_u,
                &p_child,
                b_out,
                feat_o,
                phi_local,
                err_slot,
            ) {
                return false;
            }
        }
        let mut phi_delta = match contract_quad_const::<NQ>(delta_hot, b_out) {
            Ok(v) => v,
            Err(e) => {
                *err_slot = Some(e);
                return false;
            }
        };

        let cold_z_zero_bit = if cold_dir == 0 {
            EDGE_FLAG_LEFT_Z_ZERO
        } else {
            EDGE_FLAG_RIGHT_Z_ZERO
        };
        if (tables.node_flags[u] & cold_z_zero_bit) != 0 {
            phi_local[lf_usize] += phi_delta;
            return true;
        }

        let rep_off = tables.rep_offset[u];
        if rep_off == u32::MAX {
            if children_are_leaves {
                let vz = ov.leaf_values[cold_u - ov.num_internal] * z_cold;
                let mut pvz = [0.0_f64; NQ];
                let mut b_cold = [0.0_f64; NQ];
                for q in 0..NQ {
                    let t = p_node[q] * vz;
                    pvz[q] = t;
                    let bq = t * rule.one_minus_u[q];
                    b_cold[q] = bq;
                    b_out[q] += bq;
                }
                let s = sum_quad_const::<NQ>(&pvz);
                if s.is_finite() {
                    phi_delta -= s;
                } else {
                    match dot_cold(&rule.neg_inv_one_minus_u, &b_cold) {
                        Ok(v) => phi_delta += v,
                        Err(e) => {
                            *err_slot = Some(e);
                            return false;
                        }
                    }
                }
            } else {
                let mut p_child = [0.0_f64; NQ];
                for q in 0..NQ {
                    p_child[q] = (p_node[q] * z_cold) * rule.one_minus_u[q];
                }
                let mut b_cold = [0.0_f64; NQ];
                let prev = feat_o.set_cold(lf_usize);
                let ok = eval_oblivious_node_const::<NQ, CONDITIONED>(
                    ov,
                    level_go_left,
                    rule,
                    cond,
                    lvl + 1,
                    cold_u,
                    &p_child,
                    &mut b_cold,
                    feat_o,
                    phi_local,
                    err_slot,
                );
                feat_o.restore(lf_usize, prev);
                if !ok {
                    return false;
                }
                match contract_quad_const::<NQ>(&rule.neg_inv_one_minus_u, &b_cold) {
                    Ok(v) => phi_delta += v,
                    Err(e) => {
                        *err_slot = Some(e);
                        return false;
                    }
                }
                for q in 0..NQ {
                    b_out[q] += b_cold[q];
                }
            }
        } else {
            let off = rep_off as usize;
            let z_new = tables.rep_cold_quad[off] * z_cold;
            let cold_p_scale = &tables.rep_cold_quad[off + 1..off + 1 + NQ];
            let delta_cold = &tables.rep_cold_quad[off + 1 + NQ..off + 1 + 2 * NQ];
            let mut b_cold = [0.0_f64; NQ];
            if children_are_leaves {
                let vz_new = z_new * ov.leaf_values[cold_u - ov.num_internal];
                for q in 0..NQ {
                    b_cold[q] = (p_node[q] * vz_new) * cold_p_scale[q];
                }
            } else {
                let mut p_child = [0.0_f64; NQ];
                for q in 0..NQ {
                    p_child[q] = (p_node[q] * z_new) * cold_p_scale[q];
                }
                let prev = feat_o.set_cold(lf_usize);
                let ok = eval_oblivious_node_const::<NQ, CONDITIONED>(
                    ov,
                    level_go_left,
                    rule,
                    cond,
                    lvl + 1,
                    cold_u,
                    &p_child,
                    &mut b_cold,
                    feat_o,
                    phi_local,
                    err_slot,
                );
                feat_o.restore(lf_usize, prev);
                if !ok {
                    return false;
                }
            }
            match contract_quad_const::<NQ>(delta_cold, &b_cold) {
                Ok(v) => phi_delta += v,
                Err(e) => {
                    *err_slot = Some(e);
                    return false;
                }
            }
            for q in 0..NQ {
                b_out[q] += b_cold[q];
            }
        }

        phi_local[lf_usize] += phi_delta;
        true
    } else {
        if !eval_oblivious_cold_stay_cold_const::<NQ, CONDITIONED>(
            ov,
            level_go_left,
            rule,
            cond,
            lvl,
            u,
            0,
            left_u,
            ov.r_left[u],
            p_node,
            b_out,
            feat_o,
            phi_local,
            err_slot,
        ) {
            return false;
        }
        let mut b_right = [0.0_f64; NQ];
        if !eval_oblivious_cold_stay_cold_const::<NQ, CONDITIONED>(
            ov,
            level_go_left,
            rule,
            cond,
            lvl,
            u,
            1,
            right_u,
            ov.r_right[u],
            p_node,
            &mut b_right,
            feat_o,
            phi_local,
            err_slot,
        ) {
            return false;
        }
        for q in 0..NQ {
            b_out[q] += b_right[q];
        }
        true
    }
}

/// Dispatches scalar (`V == 1`) [`ObliviousTree`] Linear TreeSHAP with pre-hoisted `level_go_left`
/// into `phi_local[0..U_t]`.
fn eval_oblivious_linear_scalar_with_levels(
    ov: &ObliviousShapView<'_>,
    level_go_left: &[bool; MAX_OBLIVIOUS_DEPTH],
    cond: FeatureCondition,
    phi_local: &mut [f64],
) -> Result<()> {
    if ov.depth == 0 {
        return Ok(());
    }
    let tree_nq = quadrature_order_for_depth(ov.depth);
    let mut err_slot: Option<ArborError> = None;
    let mut mask = MaskFeatO(u64::MAX);

    let ok = if matches!(cond, FeatureCondition::None) {
        match tree_nq {
            1 => {
                let mut b_root = [0.0_f64; 1];
                eval_oblivious_node_const::<1, false>(
                    ov,
                    level_go_left,
                    &GL_1,
                    cond,
                    0,
                    0,
                    &GL_1.w,
                    &mut b_root,
                    &mut mask,
                    phi_local,
                    &mut err_slot,
                )
            }
            2 => {
                let mut b_root = [0.0_f64; 2];
                eval_oblivious_node_const::<2, false>(
                    ov,
                    level_go_left,
                    &GL_2,
                    cond,
                    0,
                    0,
                    &GL_2.w,
                    &mut b_root,
                    &mut mask,
                    phi_local,
                    &mut err_slot,
                )
            }
            4 => {
                let mut b_root = [0.0_f64; 4];
                eval_oblivious_node_const::<4, false>(
                    ov,
                    level_go_left,
                    &GL_4,
                    cond,
                    0,
                    0,
                    &GL_4.w,
                    &mut b_root,
                    &mut mask,
                    phi_local,
                    &mut err_slot,
                )
            }
            _ => {
                let mut b_root = [0.0_f64; 8];
                eval_oblivious_node_const::<8, false>(
                    ov,
                    level_go_left,
                    &GL_8,
                    cond,
                    0,
                    0,
                    &GL_8.w,
                    &mut b_root,
                    &mut mask,
                    phi_local,
                    &mut err_slot,
                )
            }
        }
    } else {
        match tree_nq {
            1 => {
                let mut b_root = [0.0_f64; 1];
                eval_oblivious_node_const::<1, true>(
                    ov,
                    level_go_left,
                    &GL_1,
                    cond,
                    0,
                    0,
                    &GL_1.w,
                    &mut b_root,
                    &mut mask,
                    phi_local,
                    &mut err_slot,
                )
            }
            2 => {
                let mut b_root = [0.0_f64; 2];
                eval_oblivious_node_const::<2, true>(
                    ov,
                    level_go_left,
                    &GL_2,
                    cond,
                    0,
                    0,
                    &GL_2.w,
                    &mut b_root,
                    &mut mask,
                    phi_local,
                    &mut err_slot,
                )
            }
            4 => {
                let mut b_root = [0.0_f64; 4];
                eval_oblivious_node_const::<4, true>(
                    ov,
                    level_go_left,
                    &GL_4,
                    cond,
                    0,
                    0,
                    &GL_4.w,
                    &mut b_root,
                    &mut mask,
                    phi_local,
                    &mut err_slot,
                )
            }
            _ => {
                let mut b_root = [0.0_f64; 8];
                eval_oblivious_node_const::<8, true>(
                    ov,
                    level_go_left,
                    &GL_8,
                    cond,
                    0,
                    0,
                    &GL_8.w,
                    &mut b_root,
                    &mut mask,
                    phi_local,
                    &mut err_slot,
                )
            }
        }
    };

    if ok {
        Ok(())
    } else {
        Err(err_slot.unwrap_or(ArborError::InvalidData {
            context: "eval_oblivious_linear_scalar_with_levels",
            reason: "internal error: missing failure payload".to_string(),
        }))
    }
}

/// Dispatches multi-output (`K >= 2`) [`ObliviousTree`] Linear TreeSHAP with pre-hoisted
/// `level_go_left` into `phi_local[0 .. U_t * K]` via the isolated L0 SIMD kernel.
fn eval_oblivious_linear_vec_with_levels(
    ov: &ObliviousShapView<'_>,
    k_dim: usize,
    level_go_left: &[bool; MAX_OBLIVIOUS_DEPTH],
    cond: FeatureCondition,
    b_aux_buf: &mut [f64],
    phi_local: &mut [f64],
) -> Result<()> {
    if ov.depth == 0 {
        return Ok(());
    }
    let simd_view = ObliviousLinearSimdView {
        depth: ov.depth,
        level_local_feat: ov.level_local_feat,
        leaf_values: ov.leaf_values,
        r_left: ov.r_left,
        r_right: ov.r_right,
        node_flags: &ov.linear_tables.node_flags,
        hot_quad: &ov.linear_tables.hot_quad,
        rep_offset: &ov.linear_tables.rep_offset,
        rep_cold_quad: &ov.linear_tables.rep_cold_quad,
    };
    let simd_cond = match cond {
        FeatureCondition::None => ShapFeatureCond::None,
        FeatureCondition::InS(cf) => ShapFeatureCond::InS(cf),
        FeatureCondition::NotInS(cf) => ShapFeatureCond::NotInS(cf),
    };
    let backend = resolve_shap_backend(KernelBackend::Auto);
    if matches!(simd_cond, ShapFeatureCond::None) && ov.linear_tables.bounded_finite {
        eval_oblivious_linear_vec_bounded_simd(
            &simd_view,
            k_dim,
            true,
            level_go_left,
            b_aux_buf,
            phi_local,
            backend,
        )
    } else {
        eval_oblivious_linear_vec_simd(
            &simd_view,
            k_dim,
            level_go_left,
            simd_cond,
            b_aux_buf,
            phi_local,
            backend,
        )
    }
}

/// Evaluates a single foreground row on a pre-flattened pure-numerical scalar [`CompiledShapTree`]
/// using hoisted `backend` and pre-allocated `x_local_buf` (zero 512 B stack zeroing).
#[allow(clippy::too_many_arguments)]
#[inline]
pub(crate) fn eval_tree_linear_hot_single<const NQ: usize, R: RowHandle>(
    fast: &[LinearHotNode<NQ>],
    tree: &CompiledShapTree,
    row: R,
    x_local_buf: &mut [f64],
    phi_out: &mut [f64],
    backend: KernelBackend,
) {
    let u_t = tree.local_to_global.len();
    if fast.is_empty() || u_t == 0 {
        return;
    }
    for (lf, &gf) in tree.local_to_global.iter().enumerate() {
        x_local_buf[lf] = row.feature_f64(gf as usize);
    }
    let eff_backend = if NQ == 1 {
        KernelBackend::Scalar
    } else if NQ <= 4 && backend == KernelBackend::Avx512 {
        KernelBackend::Avx2
    } else {
        backend
    };
    match &tree.linear_tables.fast_nodes {
        FastLinearNodes::N1(v) => eval_linear_hot_tree_simd::<1>(
            v,
            &tree.linear_tables.rep_cold_quad,
            tree.linear_tables.self_nested_mask,
            &GL_1,
            &x_local_buf[..u_t],
            false,
            phi_out,
            KernelBackend::Scalar,
        ),
        FastLinearNodes::N2(v) => eval_linear_hot_tree_simd::<2>(
            v,
            &tree.linear_tables.rep_cold_quad,
            tree.linear_tables.self_nested_mask,
            &GL_2,
            &x_local_buf[..u_t],
            false,
            phi_out,
            eff_backend,
        ),
        FastLinearNodes::N4(v) => eval_linear_hot_tree_simd::<4>(
            v,
            &tree.linear_tables.rep_cold_quad,
            tree.linear_tables.self_nested_mask,
            &GL_4,
            &x_local_buf[..u_t],
            false,
            phi_out,
            eff_backend,
        ),
        FastLinearNodes::N8(v) => eval_linear_hot_tree_simd::<8>(
            v,
            &tree.linear_tables.rep_cold_quad,
            tree.linear_tables.self_nested_mask,
            &GL_8,
            &x_local_buf[..u_t],
            false,
            phi_out,
            eff_backend,
        ),
        FastLinearNodes::None => {}
    }
}

/// Evaluates 4 foreground rows simultaneously on a multi-output (`V == K >= 2`) [`ObliviousTree`]
/// via the coalesced L0 SIMD kernel (unlocking the zero-spill `K_PAD = 8` AVX-512 register path
/// when `bounded_finite && k_dim == 7 && depth <= 8`), returning `Err((lane_idx, err))` on the
/// earliest failing row in `0..4`.
#[allow(clippy::too_many_arguments)]
#[inline]
pub(crate) fn eval_oblivious_linear_vec_batch4<R: RowHandle>(
    tree: &CompiledShapTree,
    rows: [R; 4],
    b_scratch_batch4: &mut [f64],
    phi_local_4: &mut [f64],
    out_stride: usize,
    out_rows: &mut [&mut [f64]; 4],
    backend: KernelBackend,
) -> core::result::Result<(), (usize, ArborError)> {
    let u_t = tree.local_to_global.len();
    if tree.max_depth == 0 || u_t == 0 {
        return Ok(());
    }
    let CompiledTreeKind::Oblivious {
        depth,
        splits,
        level_local_feat,
        leaf_values,
    } = &tree.kind
    else {
        unreachable!("eval_oblivious_linear_vec_batch4 requires Oblivious tree");
    };
    let mut level_go_left_batch4 = [[false; MAX_OBLIVIOUS_DEPTH]; 4];
    for r in 0..4 {
        if let Err(err) = eval_oblivious_levels_goes_left(
            splits,
            &tree.cat_bitsets,
            rows[r],
            &mut level_go_left_batch4[r],
        ) {
            return Err((r, err));
        }
    }
    let k_dim = tree.leaf_dim;
    let total_local = u_t * k_dim;
    phi_local_4[..4 * total_local].fill(0.0);
    let (p0, rest) = phi_local_4[..4 * total_local].split_at_mut(total_local);
    let (p1, rest) = rest.split_at_mut(total_local);
    let (p2, p3) = rest.split_at_mut(total_local);
    let mut phi_locals = [p0, p1, p2, p3];

    let simd_view = ObliviousLinearSimdView {
        depth: *depth,
        level_local_feat,
        leaf_values,
        r_left: &tree.r_left,
        r_right: &tree.r_right,
        node_flags: &tree.linear_tables.node_flags,
        hot_quad: &tree.linear_tables.hot_quad,
        rep_offset: &tree.linear_tables.rep_offset,
        rep_cold_quad: &tree.linear_tables.rep_cold_quad,
    };
    if let Err(err) = eval_oblivious_linear_vec_batch4_simd(
        &simd_view,
        k_dim,
        tree.linear_tables.bounded_finite,
        &level_go_left_batch4,
        b_scratch_batch4,
        &mut phi_locals,
        backend,
    ) {
        return Err((0, err));
    }

    for r in 0..4 {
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

/// Evaluates a single foreground row on a multi-output (`V == K >= 2`) [`ObliviousTree`] with
/// hoisted `backend` and compile-time `bounded_finite` fast path.
#[allow(clippy::too_many_arguments)]
#[inline]
pub(crate) fn eval_oblivious_linear_vec_with_backend<R: RowHandle>(
    tree: &CompiledShapTree,
    row: R,
    b_aux: &mut [f64],
    phi_local: &mut [f64],
    out_stride: usize,
    out_row: &mut [f64],
    backend: KernelBackend,
) -> Result<()> {
    let u_t = tree.local_to_global.len();
    if tree.max_depth == 0 || u_t == 0 {
        return Ok(());
    }
    let CompiledTreeKind::Oblivious {
        depth,
        splits,
        level_local_feat,
        leaf_values,
    } = &tree.kind
    else {
        unreachable!("eval_oblivious_linear_vec_with_backend requires Oblivious tree");
    };
    let mut level_go_left = [false; MAX_OBLIVIOUS_DEPTH];
    eval_oblivious_levels_goes_left(splits, &tree.cat_bitsets, row, &mut level_go_left)?;
    let k_dim = tree.leaf_dim;
    let total_local = u_t * k_dim;
    let pl = &mut phi_local[..total_local];
    pl.fill(0.0);
    let simd_view = ObliviousLinearSimdView {
        depth: *depth,
        level_local_feat,
        leaf_values,
        r_left: &tree.r_left,
        r_right: &tree.r_right,
        node_flags: &tree.linear_tables.node_flags,
        hot_quad: &tree.linear_tables.hot_quad,
        rep_offset: &tree.linear_tables.rep_offset,
        rep_cold_quad: &tree.linear_tables.rep_cold_quad,
    };
    eval_oblivious_linear_vec_bounded_simd(
        &simd_view,
        k_dim,
        tree.linear_tables.bounded_finite,
        &level_go_left,
        b_aux,
        pl,
        backend,
    )?;
    for (lf, &gf_u32) in tree.local_to_global.iter().enumerate() {
        let gf = gf_u32 as usize;
        let base = lf * k_dim;
        for k in 0..k_dim {
            out_row[k * out_stride + gf] += pl[base + k];
        }
    }
    Ok(())
}

/// Dispatches exact scalar (`V == 1`) Gauss-Legendre Linear TreeSHAP for `tree` (`Flat` or
/// `Oblivious`) using the tightest exact rule `N_q(tree.max_depth)` on borrowed scratch `scratch`.
#[inline]
pub(crate) fn eval_tree_linear_dispatch_ref<const LOCAL_OUT: bool, R: RowHandle>(
    tree: &CompiledShapTree,
    row: R,
    dynamic_rule: Option<&DynamicGlRule>,
    cond: FeatureCondition,
    scratch: &mut LinearScratchRef<'_>,
    phi_out: &mut [f64],
) -> Result<()> {
    debug_assert_eq!(tree.leaf_dim, 1);
    if tree.max_depth == 0 {
        return Ok(());
    }
    let view = match &tree.kind {
        CompiledTreeKind::Flat { nodes, .. } => FlatShapView::from_compiled(tree, nodes),
        CompiledTreeKind::Oblivious {
            depth,
            splits,
            level_local_feat,
            leaf_values,
        } => {
            let mut level_go_left = [false; MAX_OBLIVIOUS_DEPTH];
            eval_oblivious_levels_goes_left(splits, &tree.cat_bitsets, row, &mut level_go_left)?;
            let ov = ObliviousShapView {
                depth: *depth,
                num_internal: (1usize << depth) - 1,
                level_local_feat,
                leaf_values,
                r_left: &tree.r_left,
                r_right: &tree.r_right,
                linear_tables: &tree.linear_tables,
            };
            if LOCAL_OUT {
                return eval_oblivious_linear_scalar_with_levels(
                    &ov,
                    &level_go_left,
                    cond,
                    phi_out,
                );
            }
            let u_t = tree.local_to_global.len();
            let mut phi_local = [0.0_f64; MAX_OBLIVIOUS_DEPTH];
            eval_oblivious_linear_scalar_with_levels(
                &ov,
                &level_go_left,
                cond,
                &mut phi_local[..u_t],
            )?;
            for (lf, &gf) in tree.local_to_global.iter().enumerate() {
                phi_out[gf as usize] += phi_local[lf];
            }
            return Ok(());
        }
    };
    let tree_nq = quadrature_order_for_depth(tree.max_depth);
    let result = if matches!(cond, FeatureCondition::None) {
        let backend = resolve_shap_backend(KernelBackend::Auto);
        let backend_nq_small = if backend == KernelBackend::Avx512 {
            KernelBackend::Avx2
        } else {
            backend
        };
        match &tree.linear_tables.fast_nodes {
            FastLinearNodes::N1(fast) => {
                eval_flat_fast_tree::<1, LOCAL_OUT, R>(
                    fast,
                    &tree.linear_tables.rep_cold_quad,
                    tree.linear_tables.self_nested_mask,
                    &tree.local_to_global,
                    &GL_1,
                    row,
                    phi_out,
                    KernelBackend::Scalar,
                );
                return Ok(());
            }
            FastLinearNodes::N2(fast) => {
                eval_flat_fast_tree::<2, LOCAL_OUT, R>(
                    fast,
                    &tree.linear_tables.rep_cold_quad,
                    tree.linear_tables.self_nested_mask,
                    &tree.local_to_global,
                    &GL_2,
                    row,
                    phi_out,
                    backend_nq_small,
                );
                return Ok(());
            }
            FastLinearNodes::N4(fast) => {
                eval_flat_fast_tree::<4, LOCAL_OUT, R>(
                    fast,
                    &tree.linear_tables.rep_cold_quad,
                    tree.linear_tables.self_nested_mask,
                    &tree.local_to_global,
                    &GL_4,
                    row,
                    phi_out,
                    backend_nq_small,
                );
                return Ok(());
            }
            FastLinearNodes::N8(fast) => {
                eval_flat_fast_tree::<8, LOCAL_OUT, R>(
                    fast,
                    &tree.linear_tables.rep_cold_quad,
                    tree.linear_tables.self_nested_mask,
                    &tree.local_to_global,
                    &GL_8,
                    row,
                    phi_out,
                    backend,
                );
                return Ok(());
            }
            FastLinearNodes::None => {}
        }
        match tree_nq {
            1 => eval_tree_linear_const::<1, LOCAL_OUT, false, R>(
                &view, row, &GL_1, cond, scratch, phi_out,
            ),
            2 => eval_tree_linear_const::<2, LOCAL_OUT, false, R>(
                &view, row, &GL_2, cond, scratch, phi_out,
            ),
            4 => eval_tree_linear_const::<4, LOCAL_OUT, false, R>(
                &view, row, &GL_4, cond, scratch, phi_out,
            ),
            8 => eval_tree_linear_const::<8, LOCAL_OUT, false, R>(
                &view, row, &GL_8, cond, scratch, phi_out,
            ),
            16 => eval_tree_linear_const::<16, LOCAL_OUT, false, R>(
                &view, row, &GL_16, cond, scratch, phi_out,
            ),
            32 => eval_tree_linear_const::<32, LOCAL_OUT, false, R>(
                &view, row, &GL_32, cond, scratch, phi_out,
            ),
            _ => {
                if let Some(rule) = tree
                    .linear_tables
                    .dynamic_rule
                    .as_ref()
                    .or_else(|| dynamic_rule.filter(|r| r.u.len() == tree_nq))
                {
                    eval_tree_linear_dynamic::<LOCAL_OUT, R>(
                        &view, row, rule, cond, scratch, phi_out,
                    )
                } else {
                    let fallback = compute_dynamic_gl_rule(tree_nq);
                    eval_tree_linear_dynamic::<LOCAL_OUT, R>(
                        &view, row, &fallback, cond, scratch, phi_out,
                    )
                }
            }
        }
    } else {
        match tree_nq {
            1 => eval_tree_linear_const::<1, LOCAL_OUT, true, R>(
                &view, row, &GL_1, cond, scratch, phi_out,
            ),
            2 => eval_tree_linear_const::<2, LOCAL_OUT, true, R>(
                &view, row, &GL_2, cond, scratch, phi_out,
            ),
            4 => eval_tree_linear_const::<4, LOCAL_OUT, true, R>(
                &view, row, &GL_4, cond, scratch, phi_out,
            ),
            8 => eval_tree_linear_const::<8, LOCAL_OUT, true, R>(
                &view, row, &GL_8, cond, scratch, phi_out,
            ),
            16 => eval_tree_linear_const::<16, LOCAL_OUT, true, R>(
                &view, row, &GL_16, cond, scratch, phi_out,
            ),
            32 => eval_tree_linear_const::<32, LOCAL_OUT, true, R>(
                &view, row, &GL_32, cond, scratch, phi_out,
            ),
            _ => {
                if let Some(rule) = tree
                    .linear_tables
                    .dynamic_rule
                    .as_ref()
                    .or_else(|| dynamic_rule.filter(|r| r.u.len() == tree_nq))
                {
                    eval_tree_linear_dynamic::<LOCAL_OUT, R>(
                        &view, row, rule, cond, scratch, phi_out,
                    )
                } else {
                    let fallback = compute_dynamic_gl_rule(tree_nq);
                    eval_tree_linear_dynamic::<LOCAL_OUT, R>(
                        &view, row, &fallback, cond, scratch, phi_out,
                    )
                }
            }
        }
    };
    if result.is_err() {
        // A routing or reduction error can skip ancestors' normal DFS unwind.
        // The next row must start with the empty path even when scratch is reused.
        scratch.feat_o.fill(true);
    }
    result
}

/// Dispatches exact multi-output (`V == K >= 2`) Gauss-Legendre Linear TreeSHAP for `tree`
/// (`Flat` or `Oblivious`) into local buffer `phi_local[0 .. U_t * K]`.
#[inline]
fn eval_tree_linear_vec_local_ref<R: RowHandle>(
    tree: &CompiledShapTree,
    row: R,
    dynamic_rule: Option<&DynamicGlRule>,
    cond: FeatureCondition,
    scratch: &mut LinearScratchRef<'_>,
    phi_local: &mut [f64],
) -> Result<()> {
    debug_assert!(tree.leaf_dim >= 2);
    if tree.max_depth == 0 {
        return Ok(());
    }
    let k_dim = tree.leaf_dim;
    let (view, leaf_values) = match &tree.kind {
        CompiledTreeKind::Flat { nodes, leaf_values } => (
            FlatShapView::from_compiled(tree, nodes),
            leaf_values.as_slice(),
        ),
        CompiledTreeKind::Oblivious {
            depth,
            splits,
            level_local_feat,
            leaf_values,
        } => {
            let mut level_go_left = [false; MAX_OBLIVIOUS_DEPTH];
            eval_oblivious_levels_goes_left(splits, &tree.cat_bitsets, row, &mut level_go_left)?;
            let ov = ObliviousShapView {
                depth: *depth,
                num_internal: (1usize << depth) - 1,
                level_local_feat,
                leaf_values,
                r_left: &tree.r_left,
                r_right: &tree.r_right,
                linear_tables: &tree.linear_tables,
            };
            return eval_oblivious_linear_vec_with_levels(
                &ov,
                k_dim,
                &level_go_left,
                cond,
                scratch.b_aux,
                phi_local,
            );
        }
    };

    let tree_nq = quadrature_order_for_depth(tree.max_depth);
    let result = if matches!(cond, FeatureCondition::None) {
        match tree_nq {
            1 => eval_tree_linear_flat_vec_const::<1, false, R>(
                &view,
                leaf_values,
                k_dim,
                row,
                &GL_1,
                cond,
                scratch,
                phi_local,
            ),
            2 => eval_tree_linear_flat_vec_const::<2, false, R>(
                &view,
                leaf_values,
                k_dim,
                row,
                &GL_2,
                cond,
                scratch,
                phi_local,
            ),
            4 => eval_tree_linear_flat_vec_const::<4, false, R>(
                &view,
                leaf_values,
                k_dim,
                row,
                &GL_4,
                cond,
                scratch,
                phi_local,
            ),
            8 => eval_tree_linear_flat_vec_const::<8, false, R>(
                &view,
                leaf_values,
                k_dim,
                row,
                &GL_8,
                cond,
                scratch,
                phi_local,
            ),
            16 => eval_tree_linear_flat_vec_const::<16, false, R>(
                &view,
                leaf_values,
                k_dim,
                row,
                &GL_16,
                cond,
                scratch,
                phi_local,
            ),
            32 => eval_tree_linear_flat_vec_const::<32, false, R>(
                &view,
                leaf_values,
                k_dim,
                row,
                &GL_32,
                cond,
                scratch,
                phi_local,
            ),
            _ => {
                if let Some(rule) = tree
                    .linear_tables
                    .dynamic_rule
                    .as_ref()
                    .or_else(|| dynamic_rule.filter(|r| r.u.len() == tree_nq))
                {
                    eval_tree_linear_flat_vec_dynamic(
                        &view,
                        leaf_values,
                        k_dim,
                        row,
                        rule,
                        cond,
                        scratch,
                        phi_local,
                    )
                } else {
                    let fallback = compute_dynamic_gl_rule(tree_nq);
                    eval_tree_linear_flat_vec_dynamic(
                        &view,
                        leaf_values,
                        k_dim,
                        row,
                        &fallback,
                        cond,
                        scratch,
                        phi_local,
                    )
                }
            }
        }
    } else {
        match tree_nq {
            1 => eval_tree_linear_flat_vec_const::<1, true, R>(
                &view,
                leaf_values,
                k_dim,
                row,
                &GL_1,
                cond,
                scratch,
                phi_local,
            ),
            2 => eval_tree_linear_flat_vec_const::<2, true, R>(
                &view,
                leaf_values,
                k_dim,
                row,
                &GL_2,
                cond,
                scratch,
                phi_local,
            ),
            4 => eval_tree_linear_flat_vec_const::<4, true, R>(
                &view,
                leaf_values,
                k_dim,
                row,
                &GL_4,
                cond,
                scratch,
                phi_local,
            ),
            8 => eval_tree_linear_flat_vec_const::<8, true, R>(
                &view,
                leaf_values,
                k_dim,
                row,
                &GL_8,
                cond,
                scratch,
                phi_local,
            ),
            16 => eval_tree_linear_flat_vec_const::<16, true, R>(
                &view,
                leaf_values,
                k_dim,
                row,
                &GL_16,
                cond,
                scratch,
                phi_local,
            ),
            32 => eval_tree_linear_flat_vec_const::<32, true, R>(
                &view,
                leaf_values,
                k_dim,
                row,
                &GL_32,
                cond,
                scratch,
                phi_local,
            ),
            _ => {
                if let Some(rule) = tree
                    .linear_tables
                    .dynamic_rule
                    .as_ref()
                    .or_else(|| dynamic_rule.filter(|r| r.u.len() == tree_nq))
                {
                    eval_tree_linear_flat_vec_dynamic(
                        &view,
                        leaf_values,
                        k_dim,
                        row,
                        rule,
                        cond,
                        scratch,
                        phi_local,
                    )
                } else {
                    let fallback = compute_dynamic_gl_rule(tree_nq);
                    eval_tree_linear_flat_vec_dynamic(
                        &view,
                        leaf_values,
                        k_dim,
                        row,
                        &fallback,
                        cond,
                        scratch,
                        phi_local,
                    )
                }
            }
        }
    };
    if result.is_err() {
        scratch.feat_o.fill(true);
    }
    result
}

/// Evaluates unconditioned multi-output (`V == K >= 2`) Gauss-Legendre Linear TreeSHAP for `tree`
/// (`Flat` or `Oblivious`), accumulating attributions into `out_row[k * out_stride + gf]`.
#[inline]
pub(crate) fn eval_tree_linear_vec_ref<R: RowHandle>(
    tree: &CompiledShapTree,
    row: R,
    dynamic_rule: Option<&DynamicGlRule>,
    scratch: &mut LinearScratchRef<'_>,
    out_stride: usize,
    out_row: &mut [f64],
) -> Result<()> {
    let u_t = tree.local_to_global.len();
    if tree.max_depth == 0 || u_t == 0 {
        return Ok(());
    }
    let k_dim = tree.leaf_dim;
    let total_local = u_t * k_dim;
    let phi_local = core::mem::take(&mut scratch.phi_local);
    phi_local[..total_local].fill(0.0);
    let res = eval_tree_linear_vec_local_ref(
        tree,
        row,
        dynamic_rule,
        FeatureCondition::None,
        scratch,
        &mut phi_local[..total_local],
    );
    if res.is_ok() {
        for (lf, &gf_u32) in tree.local_to_global.iter().enumerate() {
            let gf = gf_u32 as usize;
            let base = lf * k_dim;
            for k in 0..k_dim {
                out_row[k * out_stride + gf] += phi_local[base + k];
            }
        }
    }
    scratch.phi_local = phi_local;
    res
}

/// Evaluates unconditioned Gauss-Legendre Linear TreeSHAP into global `phi[0..n_features]`
/// using borrowed scratch `scratch`.
#[inline]
pub(crate) fn eval_tree_linear_ref<R: RowHandle>(
    tree: &CompiledShapTree,
    row: R,
    dynamic_rule: Option<&DynamicGlRule>,
    scratch: &mut LinearScratchRef<'_>,
    phi: &mut [f64],
) -> Result<()> {
    eval_tree_linear_dispatch_ref::<false, R>(
        tree,
        row,
        dynamic_rule,
        FeatureCondition::None,
        scratch,
        phi,
    )
}

/// Evaluates unconditioned Gauss-Legendre Linear TreeSHAP using a [`LinearScratch`] workspace.
#[cfg(test)]
#[inline]
pub(crate) fn eval_tree_linear<R: RowHandle>(
    tree: &CompiledShapTree,
    row: R,
    dynamic_rule: Option<&DynamicGlRule>,
    scratch: &mut LinearScratch,
    phi: &mut [f64],
) -> Result<()> {
    let mut sref = scratch.as_ref_mut();
    eval_tree_linear_ref(tree, row, dynamic_rule, &mut sref, phi)
}

/// Maximum row tile size for tree-outer L1d cache blocking in pairwise interactions.
pub(crate) const INTER_L1_TILE_MAX: usize = 8;

/// Maximum internal node count backed by stack-local zero-allocation interaction cache buffers.
pub(crate) const INTER_INLINE_INTERNAL_CAP: usize = 128;

/// Inline main-effect accumulator capacity (`8 rows * 32 features` = 2 KiB, zero `Vec` allocs).
pub(crate) const INTER_INLINE_MAIN_CAP: usize = 256;

/// Stack-local `p_cache` element capacity (`128 * 4 = 512` `f64`s = `4 KiB`) when `max_nq <= 4`.
pub(crate) const INTER_INLINE_PCACHE_NQ4: usize = INTER_INLINE_INTERNAL_CAP * 4;

/// Stack-local `p_cache` element capacity (`128 * 8 = 1024` `f64`s = `8 KiB`) when `max_nq == 8`.
pub(crate) const INTER_INLINE_PCACHE_NQ8: usize = INTER_INLINE_INTERNAL_CAP * 8;

/// Computes the L1d-resident inner row sub-tile size for tree-outer pairwise interactions,
/// targeting `<= 16 KiB` (`2048` `f64`s) of active interaction matrices (`K * P^2`) per worker
/// sub-tile so output matrices + active hot tree + worker-stack inline scratch fit cleanly inside
/// a `32 KiB` L1d cache (`P = 32, K = 1 -> 2` rows = `16.4 KiB`).
#[inline]
pub(crate) fn interaction_tile_rows(num_outputs: usize, n_features: usize) -> usize {
    let matrix_elems = num_outputs
        .saturating_mul(n_features.saturating_mul(n_features))
        .max(1);
    (2048 / matrix_elems).clamp(1, INTER_L1_TILE_MAX)
}

/// Tight worker-stack zero-heap workspace for pure-numerical bounded scalar `FlatTree`
/// pairwise interactions (`all_fast_inter && max_internal_nodes <= 128 && max_nq <= 8` and
/// `sub_tile * num_outputs * n_features <= INTER_INLINE_MAIN_CAP`).
///
/// Instantiated inside each active worker closure with `P_CAP = INTER_INLINE_PCACHE_NQ4`
/// (`4 KiB` `p_cache`) when `max_nq <= 4` or `P_CAP = INTER_INLINE_PCACHE_NQ8` (`8 KiB`
/// `p_cache`) when `max_nq == 8`, bypassing `PerThreadScratch` heap allocation completely.
pub(crate) struct FastInteractionInlineScratch<const P_CAP: usize> {
    main_phi: [f64; INTER_INLINE_MAIN_CAP],
    hot_dir: [u8; INTER_INLINE_INTERNAL_CAP],
    feat_o: [u64; INTER_INLINE_INTERNAL_CAP],
    p_cache: [f64; P_CAP],
}

impl<const P_CAP: usize> FastInteractionInlineScratch<P_CAP> {
    /// Initializes a zeroed stack-local interaction scratch buffer with zero heap allocations.
    #[inline]
    pub(crate) fn new() -> Self {
        Self {
            main_phi: [0.0_f64; INTER_INLINE_MAIN_CAP],
            hot_dir: [0u8; INTER_INLINE_INTERNAL_CAP],
            feat_o: [0u64; INTER_INLINE_INTERNAL_CAP],
            p_cache: [0.0_f64; P_CAP],
        }
    }
}

/// Pre-allocated per-thread fallback workspace for general SHAP pairwise interaction values
/// (non-`all_fast_inter`, deep/wide trees with `max_internal_nodes > 128` or `max_nq > 8`,
/// vector-leaf / oblivious / categorical ensembles, or `sub_tile * K * P > 256`).
#[derive(Clone, Debug)]
pub(crate) struct InteractionScratch {
    pub linear: Option<LinearScratch>,
    pub main_phi: Vec<f64>,
    pub phi_uncond: Vec<f64>,
    pub phi_in: Vec<f64>,
    pub phi_out: Vec<f64>,
    pub anc_delta: Vec<f64>,
    pub go_left_cache: Vec<u8>,
    pub feat_o_cache: Vec<u64>,
    pub p_cache: Vec<f64>,
}

impl InteractionScratch {
    /// Allocates reusable fallback buffers for an ensemble with `num_outputs`, `n_features`,
    /// `max_depth`, `max_nq`, `max_tree_features`, `max_internal_nodes`, `max_leaf_dim`,
    /// `tile_cap`, and `all_fast` (true iff every non-stump tree uses pre-flattened
    /// [`FastLinearNodes`]).
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn new(
        num_outputs: usize,
        n_features: usize,
        max_depth: usize,
        max_nq: usize,
        max_tree_features: usize,
        max_internal_nodes: usize,
        max_leaf_dim: usize,
        tile_cap: usize,
        all_fast: bool,
    ) -> Self {
        let leaf_dim = max_leaf_dim.max(1);
        let main_phi_len = tile_cap.max(1) * num_outputs * n_features;
        let local_cap = max_tree_features.max(1) * leaf_dim;
        let internal_cap = max_internal_nodes.max(1);
        let nq_cap = max_nq.max(1);
        let depth_cap = (max_depth + 1).max(1);
        let linear = if all_fast {
            None
        } else {
            Some(LinearScratch::new(
                max_depth,
                max_nq,
                max_tree_features,
                leaf_dim,
            ))
        };
        Self {
            linear,
            main_phi: vec![0.0_f64; main_phi_len],
            phi_uncond: if all_fast {
                Vec::new()
            } else {
                vec![0.0_f64; local_cap]
            },
            phi_in: if all_fast {
                Vec::new()
            } else {
                vec![0.0_f64; local_cap]
            },
            phi_out: if all_fast {
                Vec::new()
            } else {
                vec![0.0_f64; local_cap]
            },
            anc_delta: if all_fast {
                Vec::new()
            } else {
                vec![0.0_f64; depth_cap * nq_cap]
            },
            go_left_cache: vec![0u8; internal_cap],
            feat_o_cache: vec![0u64; internal_cap],
            p_cache: vec![0.0_f64; internal_cap * nq_cap],
        }
    }
}

/// Evaluates a Cold->Cold child edge using cached per-internal-node `go_left` routing.
#[allow(clippy::too_many_arguments)]
#[inline(always)]
fn eval_cached_cold_stay_cold_const<const NQ: usize, const CONDITIONED: bool>(
    tree: &FlatShapView<'_>,
    rule: &FixedGlRule<NQ>,
    cond: FeatureCondition,
    go_left_cache: &[u8],
    internal_id: usize,
    dir: usize,
    child_idx: usize,
    z_e: f64,
    p_parent: &[f64; NQ],
    b_out: &mut [f64; NQ],
    feat_o: &mut MaskFeatO,
    phi_out: &mut [f64],
    err_slot: &mut Option<ArborError>,
) -> bool {
    let z_zero_bit = if dir == 0 {
        EDGE_FLAG_LEFT_Z_ZERO
    } else {
        EDGE_FLAG_RIGHT_Z_ZERO
    };
    if (tree.linear_tables.node_flags[internal_id] & z_zero_bit) != 0 {
        *b_out = [0.0_f64; NQ];
        return true;
    }
    let child_node = &tree.nodes[child_idx];
    if child_node.is_leaf() {
        let vz = child_node.leaf_value() * z_e;
        for q in 0..NQ {
            b_out[q] = p_parent[q] * vz;
        }
        true
    } else {
        let mut p_child = [0.0_f64; NQ];
        for q in 0..NQ {
            p_child[q] = p_parent[q] * z_e;
        }
        eval_cached_subtree_const::<NQ, CONDITIONED>(
            tree,
            rule,
            cond,
            go_left_cache,
            child_idx,
            &p_child,
            b_out,
            feat_o,
            phi_out,
            err_slot,
        )
    }
}

/// Evaluates Gauss-Legendre Linear TreeSHAP on subtree `node_idx` into local `phi_out` reading
/// pre-evaluated `go_left_cache[internal_id]` (zero matrix feature loads or flag branches).
#[allow(clippy::too_many_arguments)]
fn eval_cached_subtree_const<const NQ: usize, const CONDITIONED: bool>(
    tree: &FlatShapView<'_>,
    rule: &FixedGlRule<NQ>,
    cond: FeatureCondition,
    go_left_cache: &[u8],
    node_idx: usize,
    p_node: &[f64; NQ],
    b_out: &mut [f64; NQ],
    feat_o: &mut MaskFeatO,
    phi_out: &mut [f64],
    err_slot: &mut Option<ArborError>,
) -> bool {
    let node = &tree.nodes[node_idx];
    let tables = &tree.linear_tables;
    let internal_id = tables.internal_id[node_idx] as usize;
    let go_left = go_left_cache[internal_id] != 0;
    let lf = tree.local_feat[node_idx];
    let left_idx = node.left_child as usize;
    let right_idx = node.right_child() as usize;

    if CONDITIONED {
        match cond {
            FeatureCondition::InS(cf) if cf == lf => {
                let child_idx = if go_left { left_idx } else { right_idx };
                let child_node = &tree.nodes[child_idx];
                if child_node.is_leaf() {
                    let v = child_node.leaf_value();
                    for q in 0..NQ {
                        b_out[q] = p_node[q] * v;
                    }
                    return true;
                }
                return eval_cached_subtree_const::<NQ, CONDITIONED>(
                    tree,
                    rule,
                    cond,
                    go_left_cache,
                    child_idx,
                    p_node,
                    b_out,
                    feat_o,
                    phi_out,
                    err_slot,
                );
            }
            FeatureCondition::NotInS(cf) if cf == lf => {
                let z_l = tree.r_left[node_idx];
                if z_l == 0.0 {
                    *b_out = [0.0_f64; NQ];
                } else {
                    let child_node = &tree.nodes[left_idx];
                    if child_node.is_leaf() {
                        let vz = child_node.leaf_value() * z_l;
                        for q in 0..NQ {
                            b_out[q] = p_node[q] * vz;
                        }
                    } else {
                        let mut p_child = [0.0_f64; NQ];
                        for q in 0..NQ {
                            p_child[q] = p_node[q] * z_l;
                        }
                        if !eval_cached_subtree_const::<NQ, CONDITIONED>(
                            tree,
                            rule,
                            cond,
                            go_left_cache,
                            left_idx,
                            &p_child,
                            b_out,
                            feat_o,
                            phi_out,
                            err_slot,
                        ) {
                            return false;
                        }
                    }
                }
                let z_r = tree.r_right[node_idx];
                if z_r != 0.0 {
                    let child_node = &tree.nodes[right_idx];
                    if child_node.is_leaf() {
                        let vz = child_node.leaf_value() * z_r;
                        for q in 0..NQ {
                            b_out[q] += p_node[q] * vz;
                        }
                    } else {
                        let mut p_child = [0.0_f64; NQ];
                        for q in 0..NQ {
                            p_child[q] = p_node[q] * z_r;
                        }
                        let mut b_right = [0.0_f64; NQ];
                        if !eval_cached_subtree_const::<NQ, CONDITIONED>(
                            tree,
                            rule,
                            cond,
                            go_left_cache,
                            right_idx,
                            &p_child,
                            &mut b_right,
                            feat_o,
                            phi_out,
                            err_slot,
                        ) {
                            return false;
                        }
                        for q in 0..NQ {
                            b_out[q] += b_right[q];
                        }
                    }
                }
                return true;
            }
            _ => {}
        }
    }

    let lf_usize = lf as usize;
    if feat_o.is_hot(lf_usize) {
        let (hot_dir, hot_idx, cold_dir, cold_idx, z_cold) = if go_left {
            (0usize, left_idx, 1usize, right_idx, tree.r_right[node_idx])
        } else {
            (1usize, right_idx, 0usize, left_idx, tree.r_left[node_idx])
        };

        let base = (internal_id * 2 + hot_dir) * (2 * NQ);
        let p_mult = &tables.hot_quad[base..base + NQ];
        let delta_hot = &tables.hot_quad[base + NQ..base + 2 * NQ];
        let hot_node = &tree.nodes[hot_idx];
        if hot_node.is_leaf() {
            let v = hot_node.leaf_value();
            for q in 0..NQ {
                b_out[q] = (p_node[q] * p_mult[q]) * v;
            }
        } else {
            let mut p_child = [0.0_f64; NQ];
            for q in 0..NQ {
                p_child[q] = p_node[q] * p_mult[q];
            }
            if !eval_cached_subtree_const::<NQ, CONDITIONED>(
                tree,
                rule,
                cond,
                go_left_cache,
                hot_idx,
                &p_child,
                b_out,
                feat_o,
                phi_out,
                err_slot,
            ) {
                return false;
            }
        }
        let mut phi_delta = match contract_quad_const::<NQ>(delta_hot, b_out) {
            Ok(v) => v,
            Err(e) => {
                *err_slot = Some(e);
                return false;
            }
        };

        let cold_z_zero_bit = if cold_dir == 0 {
            EDGE_FLAG_LEFT_Z_ZERO
        } else {
            EDGE_FLAG_RIGHT_Z_ZERO
        };
        if (tables.node_flags[internal_id] & cold_z_zero_bit) != 0 {
            phi_out[lf_usize] += phi_delta;
            return true;
        }

        let cold_node = &tree.nodes[cold_idx];
        let rep_off = tables.rep_offset[internal_id];
        if rep_off == u32::MAX {
            if cold_node.is_leaf() {
                let vz = cold_node.leaf_value() * z_cold;
                let mut pvz = [0.0_f64; NQ];
                let mut b_cold = [0.0_f64; NQ];
                for q in 0..NQ {
                    let t = p_node[q] * vz;
                    pvz[q] = t;
                    let bq = t * rule.one_minus_u[q];
                    b_cold[q] = bq;
                    b_out[q] += bq;
                }
                let s = sum_quad_const::<NQ>(&pvz);
                if s.is_finite() {
                    phi_delta -= s;
                } else {
                    match dot_cold(&rule.neg_inv_one_minus_u, &b_cold) {
                        Ok(v) => phi_delta += v,
                        Err(e) => {
                            *err_slot = Some(e);
                            return false;
                        }
                    }
                }
            } else {
                let mut p_child = [0.0_f64; NQ];
                for q in 0..NQ {
                    p_child[q] = (p_node[q] * z_cold) * rule.one_minus_u[q];
                }
                let mut b_cold = [0.0_f64; NQ];
                let prev = feat_o.set_cold(lf_usize);
                let ok = eval_cached_subtree_const::<NQ, CONDITIONED>(
                    tree,
                    rule,
                    cond,
                    go_left_cache,
                    cold_idx,
                    &p_child,
                    &mut b_cold,
                    feat_o,
                    phi_out,
                    err_slot,
                );
                feat_o.restore(lf_usize, prev);
                if !ok {
                    return false;
                }
                match contract_quad_const::<NQ>(&rule.neg_inv_one_minus_u, &b_cold) {
                    Ok(v) => phi_delta += v,
                    Err(e) => {
                        *err_slot = Some(e);
                        return false;
                    }
                }
                for q in 0..NQ {
                    b_out[q] += b_cold[q];
                }
            }
        } else {
            let off = rep_off as usize;
            let z_new = tables.rep_cold_quad[off] * z_cold;
            let cold_p_scale = &tables.rep_cold_quad[off + 1..off + 1 + NQ];
            let delta_cold = &tables.rep_cold_quad[off + 1 + NQ..off + 1 + 2 * NQ];
            let mut b_cold = [0.0_f64; NQ];
            if cold_node.is_leaf() {
                let vz_new = z_new * cold_node.leaf_value();
                for q in 0..NQ {
                    b_cold[q] = (p_node[q] * vz_new) * cold_p_scale[q];
                }
            } else {
                let mut p_child = [0.0_f64; NQ];
                for q in 0..NQ {
                    p_child[q] = (p_node[q] * z_new) * cold_p_scale[q];
                }
                let prev = feat_o.set_cold(lf_usize);
                let ok = eval_cached_subtree_const::<NQ, CONDITIONED>(
                    tree,
                    rule,
                    cond,
                    go_left_cache,
                    cold_idx,
                    &p_child,
                    &mut b_cold,
                    feat_o,
                    phi_out,
                    err_slot,
                );
                feat_o.restore(lf_usize, prev);
                if !ok {
                    return false;
                }
            }
            match contract_quad_const::<NQ>(delta_cold, &b_cold) {
                Ok(v) => phi_delta += v,
                Err(e) => {
                    *err_slot = Some(e);
                    return false;
                }
            }
            for q in 0..NQ {
                b_out[q] += b_cold[q];
            }
        }

        phi_out[lf_usize] += phi_delta;
        true
    } else {
        if !eval_cached_cold_stay_cold_const::<NQ, CONDITIONED>(
            tree,
            rule,
            cond,
            go_left_cache,
            internal_id,
            0,
            left_idx,
            tree.r_left[node_idx],
            p_node,
            b_out,
            feat_o,
            phi_out,
            err_slot,
        ) {
            return false;
        }
        let mut b_right = [0.0_f64; NQ];
        if !eval_cached_cold_stay_cold_const::<NQ, CONDITIONED>(
            tree,
            rule,
            cond,
            go_left_cache,
            internal_id,
            1,
            right_idx,
            tree.r_right[node_idx],
            p_node,
            &mut b_right,
            feat_o,
            phi_out,
            err_slot,
        ) {
            return false;
        }
        for q in 0..NQ {
            b_out[q] += b_right[q];
        }
        true
    }
}

/// Mutable state passed through the Step-1 single-pass main + non-self-nested interaction walk
/// with zero `Drop` glue and zero per-tree buffer zeroing.
struct SinglePassInterState<'a, const NQ: usize> {
    tree: &'a FlatShapView<'a>,
    rule: &'a FixedGlRule<NQ>,
    p: usize,
    self_nested_mask: u64,
    backend: KernelBackend,
    x_local: &'a [f64; 64],
    anc_gf: &'a mut [usize; 65],
    anc_delta: &'a mut [f64],
    phi_uncond: &'a mut [f64],
    out_k: &'a mut [f64],
    go_left_cache: &'a mut [u8],
    feat_o_cache: &'a mut [u64],
    p_cache: &'a mut [f64],
}

/// Cold->Cold helper for the Step-1 single-pass interaction walk, returning both `b_out` and
/// bottom-up quadrature transfer factor `mh_out[q] = z_e * H_child[q]` (`0` when pruned).
#[allow(clippy::too_many_arguments)]
#[inline(always)]
fn eval_uncond_cache_cold_stay_cold_const<
    const NQ: usize,
    const CACHE_NODES: bool,
    const HAS_CAT: bool,
>(
    st: &mut SinglePassInterState<'_, NQ>,
    internal_id: usize,
    dir: usize,
    child_idx: usize,
    z_e: f64,
    p_parent: &[f64; NQ],
    b_out: &mut [f64; NQ],
    mh_out: &mut [f64; NQ],
    feat_o: &mut MaskFeatO,
    anc_len: usize,
) -> bool {
    let z_zero_bit = if dir == 0 {
        EDGE_FLAG_LEFT_Z_ZERO
    } else {
        EDGE_FLAG_RIGHT_Z_ZERO
    };
    if (st.tree.linear_tables.node_flags[internal_id] & z_zero_bit) != 0 {
        *b_out = [0.0_f64; NQ];
        *mh_out = [0.0_f64; NQ];
        return true;
    }
    let child_node = &st.tree.nodes[child_idx];
    if child_node.is_leaf() {
        let vz = child_node.leaf_value() * z_e;
        for q in 0..NQ {
            b_out[q] = p_parent[q] * vz;
            mh_out[q] = vz;
        }
        true
    } else {
        let mut p_child = [0.0_f64; NQ];
        for q in 0..NQ {
            p_child[q] = p_parent[q] * z_e;
        }
        let mut h_child = [0.0_f64; NQ];
        if !eval_uncond_and_cache_node_const::<NQ, CACHE_NODES, HAS_CAT>(
            st,
            child_idx,
            &p_child,
            b_out,
            &mut h_child,
            feat_o,
            anc_len,
        ) {
            return false;
        }
        for q in 0..NQ {
            mh_out[q] = z_e * h_child[q];
        }
        true
    }
}

/// Step 1 of fast pairwise interactions: computes exact unconditioned main attributions `phi_uncond`,
/// bottom-up transfer vectors `h_out[0..NQ]`, AND accumulates all non-self-nested pairwise
/// interactions directly into `out_k[gi * p + gj]` and `out_k[gj * p + gi]` in a single `O(L * D * NQ)`
/// tree walk (zero `Drop` glue, zero `a_mat` zeroing, zero post-pass `O(u_t^2)` scan).
fn eval_uncond_and_cache_node_const<
    const NQ: usize,
    const CACHE_NODES: bool,
    const HAS_CAT: bool,
>(
    st: &mut SinglePassInterState<'_, NQ>,
    node_idx: usize,
    p_node: &[f64; NQ],
    b_out: &mut [f64; NQ],
    h_out: &mut [f64; NQ],
    feat_o: &mut MaskFeatO,
    anc_len: usize,
) -> bool {
    let tree = st.tree;
    let rule = st.rule;
    let node = &tree.nodes[node_idx];
    let lf_usize = tree.local_feat[node_idx] as usize;
    let val = st.x_local[lf_usize & 63];
    let go_left = if HAS_CAT {
        let Ok(b) = eval_node_goes_left_finite(node, tree.cat_bitsets, val) else {
            return false;
        };
        b
    } else {
        eval_numerical_node_goes_left_finite(node, val)
    };

    let tables = &tree.linear_tables;
    let internal_id = tables.internal_id[node_idx] as usize;
    if CACHE_NODES {
        st.go_left_cache[internal_id] = u8::from(go_left);
        st.feat_o_cache[internal_id] = feat_o.0;
        st.p_cache[internal_id * NQ..(internal_id + 1) * NQ].copy_from_slice(p_node);
    }

    let left_idx = node.left_child as usize;
    let right_idx = node.right_child() as usize;

    if feat_o.is_hot(lf_usize) {
        let (hot_dir, hot_idx, cold_dir, cold_idx, z_cold) = if go_left {
            (0usize, left_idx, 1usize, right_idx, tree.r_right[node_idx])
        } else {
            (1usize, right_idx, 0usize, left_idx, tree.r_left[node_idx])
        };

        let base = (internal_id * 2 + hot_dir) * (2 * NQ);
        let p_mult = &tables.hot_quad[base..base + NQ];
        let delta_hot = &tables.hot_quad[base + NQ..base + 2 * NQ];
        let push_anc = ((st.self_nested_mask >> lf_usize) & 1) == 0;

        let mut h_hot = [0.0_f64; NQ];
        let hot_node = &tree.nodes[hot_idx];
        if hot_node.is_leaf() {
            let v = hot_node.leaf_value();
            h_hot = [v; NQ];
            for q in 0..NQ {
                let pm = p_mult[q];
                b_out[q] = (p_node[q] * pm) * v;
                h_out[q] = pm * v;
            }
        } else {
            let mut p_child = [0.0_f64; NQ];
            for q in 0..NQ {
                p_child[q] = p_node[q] * p_mult[q];
            }
            let next_anc_len = if push_anc {
                st.anc_gf[anc_len] = tree.local_to_global[lf_usize] as usize;
                st.anc_delta[anc_len * NQ..(anc_len + 1) * NQ].copy_from_slice(delta_hot);
                anc_len + 1
            } else {
                anc_len
            };
            if !eval_uncond_and_cache_node_const::<NQ, CACHE_NODES, HAS_CAT>(
                st,
                hot_idx,
                &p_child,
                b_out,
                &mut h_hot,
                feat_o,
                next_anc_len,
            ) {
                return false;
            }
            for q in 0..NQ {
                h_out[q] = p_mult[q] * h_hot[q];
            }
        }
        let Some(mut phi_delta) = contract_quad_fast::<NQ>(delta_hot, b_out) else {
            return false;
        };

        let cold_z_zero_bit = if cold_dir == 0 {
            EDGE_FLAG_LEFT_Z_ZERO
        } else {
            EDGE_FLAG_RIGHT_Z_ZERO
        };
        if (tables.node_flags[internal_id] & cold_z_zero_bit) != 0 {
            st.phi_uncond[lf_usize] += phi_delta;
            return true;
        }

        let mut h_cold = [0.0_f64; NQ];
        let cold_node = &tree.nodes[cold_idx];
        let rep_off = tables.rep_offset[internal_id];
        if rep_off == u32::MAX {
            if cold_node.is_leaf() {
                let v = cold_node.leaf_value();
                h_cold = [v; NQ];
                let vz = v * z_cold;
                let mut pvz = [0.0_f64; NQ];
                for q in 0..NQ {
                    let t = p_node[q] * vz;
                    pvz[q] = t;
                    let omu = rule.one_minus_u[q];
                    let bq = t * omu;
                    b_out[q] += bq;
                    h_out[q] += vz * omu;
                }
                let s = sum_quad_const::<NQ>(&pvz);
                if !s.is_finite() {
                    return false;
                }
                phi_delta -= s;
            } else {
                let mut p_child = [0.0_f64; NQ];
                let mut m_cold = [0.0_f64; NQ];
                for q in 0..NQ {
                    let mc = z_cold * rule.one_minus_u[q];
                    m_cold[q] = mc;
                    p_child[q] = p_node[q] * mc;
                }
                let mut b_cold = [0.0_f64; NQ];
                let next_anc_len = if push_anc {
                    st.anc_gf[anc_len] = tree.local_to_global[lf_usize] as usize;
                    st.anc_delta[anc_len * NQ..(anc_len + 1) * NQ]
                        .copy_from_slice(&rule.neg_inv_one_minus_u);
                    anc_len + 1
                } else {
                    anc_len
                };
                let prev = feat_o.set_cold(lf_usize);
                let ok = eval_uncond_and_cache_node_const::<NQ, CACHE_NODES, HAS_CAT>(
                    st,
                    cold_idx,
                    &p_child,
                    &mut b_cold,
                    &mut h_cold,
                    feat_o,
                    next_anc_len,
                );
                feat_o.restore(lf_usize, prev);
                if !ok {
                    return false;
                }
                let Some(v_dot) = contract_quad_fast::<NQ>(&rule.neg_inv_one_minus_u, &b_cold)
                else {
                    return false;
                };
                phi_delta += v_dot;
                for q in 0..NQ {
                    b_out[q] += b_cold[q];
                    h_out[q] += m_cold[q] * h_cold[q];
                }
            }
        } else {
            let off = rep_off as usize;
            let z_new = tables.rep_cold_quad[off] * z_cold;
            let cold_p_scale = &tables.rep_cold_quad[off + 1..off + 1 + NQ];
            let delta_cold = &tables.rep_cold_quad[off + 1 + NQ..off + 1 + 2 * NQ];
            let mut b_cold = [0.0_f64; NQ];
            if cold_node.is_leaf() {
                let v = cold_node.leaf_value();
                h_cold = [v; NQ];
                let vz_new = z_new * v;
                for q in 0..NQ {
                    let cps = cold_p_scale[q];
                    b_cold[q] = (p_node[q] * vz_new) * cps;
                    h_out[q] += vz_new * cps;
                }
            } else {
                let mut p_child = [0.0_f64; NQ];
                let mut m_cold = [0.0_f64; NQ];
                for q in 0..NQ {
                    let mc = z_new * cold_p_scale[q];
                    m_cold[q] = mc;
                    p_child[q] = p_node[q] * mc;
                }
                let prev = feat_o.set_cold(lf_usize);
                let ok = eval_uncond_and_cache_node_const::<NQ, CACHE_NODES, HAS_CAT>(
                    st,
                    cold_idx,
                    &p_child,
                    &mut b_cold,
                    &mut h_cold,
                    feat_o,
                    anc_len,
                );
                feat_o.restore(lf_usize, prev);
                if !ok {
                    return false;
                }
                for q in 0..NQ {
                    h_out[q] += m_cold[q] * h_cold[q];
                }
            }
            let Some(v_dot) = contract_quad_fast::<NQ>(delta_cold, &b_cold) else {
                return false;
            };
            phi_delta += v_dot;
            for q in 0..NQ {
                b_out[q] += b_cold[q];
            }
        }

        st.phi_uncond[lf_usize] += phi_delta;

        // Propagate non-self-nested node `u`'s exact difference `d_b_u` directly up the active
        // non-self-nested hot ancestor stack (`anc_len <= D`) via batched L0 SIMD contractions.
        if push_anc && anc_len > 0 && z_cold != 0.0 {
            let scale = 0.5 * z_cold;
            let mut d_b = [0.0_f64; NQ];
            for q in 0..NQ {
                d_b[q] = (p_node[q] * scale) * (h_hot[q] - h_cold[q]);
            }
            let gj = tree.local_to_global[lf_usize] as usize;
            if !shap_inter_propagate_ancestors(
                st.anc_gf,
                st.anc_delta,
                anc_len,
                &d_b,
                NQ,
                gj,
                st.p,
                st.out_k,
                st.backend,
            ) {
                return false;
            }
        }
        true
    } else {
        let mut mh_left = [0.0_f64; NQ];
        if !eval_uncond_cache_cold_stay_cold_const::<NQ, CACHE_NODES, HAS_CAT>(
            st,
            internal_id,
            0,
            left_idx,
            tree.r_left[node_idx],
            p_node,
            b_out,
            &mut mh_left,
            feat_o,
            anc_len,
        ) {
            return false;
        }
        let mut b_right = [0.0_f64; NQ];
        let mut mh_right = [0.0_f64; NQ];
        if !eval_uncond_cache_cold_stay_cold_const::<NQ, CACHE_NODES, HAS_CAT>(
            st,
            internal_id,
            1,
            right_idx,
            tree.r_right[node_idx],
            p_node,
            &mut b_right,
            &mut mh_right,
            feat_o,
            anc_len,
        ) {
            return false;
        }
        for q in 0..NQ {
            b_out[q] += b_right[q];
            h_out[q] = mh_left[q] + mh_right[q];
        }
        true
    }
}

/// Step 2 of fast pairwise interactions: computes exact `d_phi = 0.5 * (phi^{InS(lj)} - phi^{NotInS(lj)})`
/// in `O(L * D * NQ)` by pruning every subtree not containing `lj` (`(subtree_feat_mask & bit) == 0`),
/// reusing cached `(go_left, feat_o, p_node)` above `lj`, and fusing `InS(lj) - NotInS(lj)` into a
/// single pass below `lj`.
#[allow(clippy::too_many_arguments)]
fn eval_diff_above_const<const NQ: usize>(
    tree: &FlatShapView<'_>,
    rule: &FixedGlRule<NQ>,
    lj: u32,
    lj_bit: u64,
    node_idx: usize,
    go_left_cache: &[u8],
    feat_o_cache: &[u64],
    p_cache: &[f64],
    d_b_out: &mut [f64; NQ],
    d_phi: &mut [f64],
    err_slot: &mut Option<ArborError>,
) -> bool {
    let node = &tree.nodes[node_idx];
    let tables = &tree.linear_tables;
    let internal_id = tables.internal_id[node_idx] as usize;
    let lf = tree.local_feat[node_idx];
    let go_left = go_left_cache[internal_id] != 0;
    let left_idx = node.left_child as usize;
    let right_idx = node.right_child() as usize;

    if lf == lj {
        // First split on `lj` along this root-to-node path: `p_node` and `feat_o` match Step 1.
        let mut p_u = [0.0_f64; NQ];
        p_u.copy_from_slice(&p_cache[internal_id * NQ..(internal_id + 1) * NQ]);
        let saved_mask = feat_o_cache[internal_id];

        let (hot_idx, cold_idx, z_hot, z_cold) = if go_left {
            (
                left_idx,
                right_idx,
                tree.r_left[node_idx],
                tree.r_right[node_idx],
            )
        } else {
            (
                right_idx,
                left_idx,
                tree.r_right[node_idx],
                tree.r_left[node_idx],
            )
        };

        // 1. Hot child difference: `0.5 * (InS(lj) - NotInS(lj))`.
        let mut d_b_hot = [0.0_f64; NQ];
        if (tables.subtree_feat_mask[hot_idx] & lj_bit) == 0 {
            let hot_node = &tree.nodes[hot_idx];
            if hot_node.is_leaf() {
                let s = 0.5 * z_cold * hot_node.leaf_value();
                for q in 0..NQ {
                    d_b_hot[q] = p_u[q] * s;
                }
            } else if z_cold != 0.0 {
                let s = 0.5 * z_cold;
                let mut p_in = [0.0_f64; NQ];
                for q in 0..NQ {
                    p_in[q] = p_u[q] * s;
                }
                let mut fo = MaskFeatO(saved_mask);
                if !eval_cached_subtree_const::<NQ, false>(
                    tree,
                    rule,
                    FeatureCondition::None,
                    go_left_cache,
                    hot_idx,
                    &p_in,
                    &mut d_b_hot,
                    &mut fo,
                    d_phi,
                    err_slot,
                ) {
                    return false;
                }
            }
        } else {
            // `lj` repeats inside `hot_idx`: run conditioned `InS(lj)` (+0.5 * p_u) and
            // `NotInS(lj)` (-0.5 * z_hot * p_u) on `hot_idx` only.
            let mut p_in = [0.0_f64; NQ];
            for q in 0..NQ {
                p_in[q] = 0.5 * p_u[q];
            }
            let mut fo = MaskFeatO(saved_mask);
            if !eval_cached_subtree_const::<NQ, true>(
                tree,
                rule,
                FeatureCondition::InS(lj),
                go_left_cache,
                hot_idx,
                &p_in,
                &mut d_b_hot,
                &mut fo,
                d_phi,
                err_slot,
            ) {
                return false;
            }
            if z_hot != 0.0 {
                let s_out = -0.5 * z_hot;
                let mut p_neg_out = [0.0_f64; NQ];
                for q in 0..NQ {
                    p_neg_out[q] = p_u[q] * s_out;
                }
                let mut b_neg_out = [0.0_f64; NQ];
                let mut fo_out = MaskFeatO(saved_mask);
                if !eval_cached_subtree_const::<NQ, true>(
                    tree,
                    rule,
                    FeatureCondition::NotInS(lj),
                    go_left_cache,
                    hot_idx,
                    &p_neg_out,
                    &mut b_neg_out,
                    &mut fo_out,
                    d_phi,
                    err_slot,
                ) {
                    return false;
                }
                for q in 0..NQ {
                    d_b_hot[q] += b_neg_out[q];
                }
            }
        }

        // 2. Cold child difference: `InS(lj)` prunes `cold_idx` identically, so even when `lj`
        //    repeats inside `cold_idx` only a single `-0.5 * z_cold * p_u` traversal is needed.
        let mut d_b_cold = [0.0_f64; NQ];
        if z_cold != 0.0 {
            let cold_node = &tree.nodes[cold_idx];
            if cold_node.is_leaf() {
                let s = -0.5 * z_cold * cold_node.leaf_value();
                for q in 0..NQ {
                    d_b_cold[q] = p_u[q] * s;
                }
            } else {
                let s = -0.5 * z_cold;
                let mut p_in = [0.0_f64; NQ];
                for q in 0..NQ {
                    p_in[q] = p_u[q] * s;
                }
                let mut fo = MaskFeatO(saved_mask);
                let ok = if (tables.subtree_feat_mask[cold_idx] & lj_bit) == 0 {
                    eval_cached_subtree_const::<NQ, false>(
                        tree,
                        rule,
                        FeatureCondition::None,
                        go_left_cache,
                        cold_idx,
                        &p_in,
                        &mut d_b_cold,
                        &mut fo,
                        d_phi,
                        err_slot,
                    )
                } else {
                    eval_cached_subtree_const::<NQ, true>(
                        tree,
                        rule,
                        FeatureCondition::NotInS(lj),
                        go_left_cache,
                        cold_idx,
                        &p_in,
                        &mut d_b_cold,
                        &mut fo,
                        d_phi,
                        err_slot,
                    )
                };
                if !ok {
                    return false;
                }
            }
        }

        for q in 0..NQ {
            d_b_out[q] = d_b_hot[q] + d_b_cold[q];
        }
        return true;
    }

    // Strict ancestor of `lj`: skip any child whose subtree contains no split on `lj`.
    let lf_usize = lf as usize;
    let is_hot = ((feat_o_cache[internal_id] >> lf_usize) & 1) != 0;

    if is_hot {
        let (hot_dir, hot_idx, cold_dir, cold_idx) = if go_left {
            (0usize, left_idx, 1usize, right_idx)
        } else {
            (1usize, right_idx, 0usize, left_idx)
        };
        let has_hot = (tables.subtree_feat_mask[hot_idx] & lj_bit) != 0;
        let cold_z_zero_bit = if cold_dir == 0 {
            EDGE_FLAG_LEFT_Z_ZERO
        } else {
            EDGE_FLAG_RIGHT_Z_ZERO
        };
        let has_cold = ((tables.node_flags[internal_id] & cold_z_zero_bit) == 0)
            && ((tables.subtree_feat_mask[cold_idx] & lj_bit) != 0);

        let mut phi_delta = 0.0_f64;
        if has_hot {
            if !eval_diff_above_const::<NQ>(
                tree,
                rule,
                lj,
                lj_bit,
                hot_idx,
                go_left_cache,
                feat_o_cache,
                p_cache,
                d_b_out,
                d_phi,
                err_slot,
            ) {
                return false;
            }
            let base = (internal_id * 2 + hot_dir) * (2 * NQ);
            let delta_hot = &tables.hot_quad[base + NQ..base + 2 * NQ];
            match contract_quad_const::<NQ>(delta_hot, d_b_out) {
                Ok(v) => phi_delta += v,
                Err(e) => {
                    *err_slot = Some(e);
                    return false;
                }
            }
        } else {
            *d_b_out = [0.0_f64; NQ];
        }

        if has_cold {
            let mut d_b_cold = [0.0_f64; NQ];
            if !eval_diff_above_const::<NQ>(
                tree,
                rule,
                lj,
                lj_bit,
                cold_idx,
                go_left_cache,
                feat_o_cache,
                p_cache,
                &mut d_b_cold,
                d_phi,
                err_slot,
            ) {
                return false;
            }
            let rep_off = tables.rep_offset[internal_id];
            let delta_cold = if rep_off == u32::MAX {
                &rule.neg_inv_one_minus_u[..]
            } else {
                let off = rep_off as usize;
                &tables.rep_cold_quad[off + 1 + NQ..off + 1 + 2 * NQ]
            };
            match contract_quad_const::<NQ>(delta_cold, &d_b_cold) {
                Ok(v) => phi_delta += v,
                Err(e) => {
                    *err_slot = Some(e);
                    return false;
                }
            }
            for q in 0..NQ {
                d_b_out[q] += d_b_cold[q];
            }
        }

        d_phi[lf_usize] += phi_delta;
        true
    } else {
        let has_left = ((tables.node_flags[internal_id] & EDGE_FLAG_LEFT_Z_ZERO) == 0)
            && ((tables.subtree_feat_mask[left_idx] & lj_bit) != 0);
        let has_right = ((tables.node_flags[internal_id] & EDGE_FLAG_RIGHT_Z_ZERO) == 0)
            && ((tables.subtree_feat_mask[right_idx] & lj_bit) != 0);

        if has_left {
            if !eval_diff_above_const::<NQ>(
                tree,
                rule,
                lj,
                lj_bit,
                left_idx,
                go_left_cache,
                feat_o_cache,
                p_cache,
                d_b_out,
                d_phi,
                err_slot,
            ) {
                return false;
            }
        } else {
            *d_b_out = [0.0_f64; NQ];
        }

        if has_right {
            let mut d_b_right = [0.0_f64; NQ];
            if !eval_diff_above_const::<NQ>(
                tree,
                rule,
                lj,
                lj_bit,
                right_idx,
                go_left_cache,
                feat_o_cache,
                p_cache,
                &mut d_b_right,
                d_phi,
                err_slot,
            ) {
                return false;
            }
            for q in 0..NQ {
                d_b_out[q] += d_b_right[q];
            }
        }
        true
    }
}

/// Evaluates all main effects and pairwise interactions for a single compiled tree (`u_t <= 64`,
/// `NQ <= 32`) in `O(L * D * NQ)`:
/// - Step 1 computes `phi_uncond` AND all non-self-nested pairwise interactions in a **single**
///   tree pass (`Phi_{i, j} == A_{i, j} + A_{j, i}` via leaf-linearity decomposition).
/// - Step 2 runs subtree-pruned difference walks **only** for the rare self-nested features
///   (`self_nested_mask != 0`, `0` walks when all root-to-leaf path features are distinct!).
#[allow(clippy::too_many_arguments)]
fn eval_tree_interactions_fast_const<const NQ: usize, R: RowHandle>(
    tree: &CompiledShapTree,
    nodes: &[TreeNode],
    row: R,
    rule: &FixedGlRule<NQ>,
    p: usize,
    main_base: usize,
    backend: KernelBackend,
    scratch: &mut InteractionScratch,
    out_k: &mut [f64],
) -> Result<()> {
    let view = FlatShapView::from_compiled(tree, nodes);
    let u_t = view.local_to_global.len();
    let num_internal = view.linear_tables.num_internal;
    let self_nested_mask = view.linear_tables.self_nested_mask;
    scratch.phi_uncond[..u_t].fill(0.0);

    let mut x_local = [0.0_f64; 64];
    for (lf, &gf) in view.local_to_global.iter().enumerate() {
        x_local[lf] = row.feature_f64(gf as usize);
    }
    let mut anc_lf = [0usize; 65];

    let p_root = rule.w;
    let mut b_root = [0.0_f64; NQ];
    let mut h_root = [0.0_f64; NQ];
    let mut mask = MaskFeatO(u64::MAX);

    let ok = {
        let has_cat = !view.cat_bitsets.is_empty();
        let cache_nodes = u_t >= 2 && self_nested_mask != 0;
        let mut st = SinglePassInterState::<NQ> {
            tree: &view,
            rule,
            p,
            self_nested_mask: if u_t < 2 { u64::MAX } else { self_nested_mask },
            backend,
            x_local: &x_local,
            anc_gf: &mut anc_lf,
            anc_delta: &mut scratch.anc_delta,
            phi_uncond: &mut scratch.phi_uncond[..u_t],
            out_k,
            go_left_cache: &mut scratch.go_left_cache[..num_internal],
            feat_o_cache: &mut scratch.feat_o_cache[..num_internal],
            p_cache: &mut scratch.p_cache[..num_internal * NQ],
        };
        match (cache_nodes, has_cat) {
            (false, false) => eval_uncond_and_cache_node_const::<NQ, false, false>(
                &mut st,
                0,
                &p_root,
                &mut b_root,
                &mut h_root,
                &mut mask,
                0,
            ),
            (false, true) => eval_uncond_and_cache_node_const::<NQ, false, true>(
                &mut st,
                0,
                &p_root,
                &mut b_root,
                &mut h_root,
                &mut mask,
                0,
            ),
            (true, false) => eval_uncond_and_cache_node_const::<NQ, true, false>(
                &mut st,
                0,
                &p_root,
                &mut b_root,
                &mut h_root,
                &mut mask,
                0,
            ),
            (true, true) => eval_uncond_and_cache_node_const::<NQ, true, true>(
                &mut st,
                0,
                &p_root,
                &mut b_root,
                &mut h_root,
                &mut mask,
                0,
            ),
        }
    };

    if !ok {
        let Some(lin) = scratch.linear.as_mut() else {
            return Err(ArborError::InvalidData {
                context: "eval_tree_interactions_fast_const",
                reason: "internal error: missing fallback linear scratch".to_string(),
            });
        };
        let mut lin_ref = lin.as_ref_mut();
        eval_tree_linear_dispatch_ref::<true, R>(
            tree,
            row,
            None,
            FeatureCondition::None,
            &mut lin_ref,
            &mut scratch.phi_uncond[..u_t],
        )?;
        return Err(ArborError::InvalidData {
            context: "eval_tree_interactions_fast_const",
            reason: "internal error: unexpected non-finite quadrature reduction".to_string(),
        });
    }

    for (li, &gi_u32) in tree.local_to_global.iter().enumerate() {
        scratch.main_phi[main_base + (gi_u32 as usize)] += scratch.phi_uncond[li];
    }

    if u_t < 2 || self_nested_mask == 0 {
        return Ok(());
    }

    // 2. Run subtree-pruned difference walks ONLY for self-nested features `lj` (`self_nested_mask`).
    let mut d_phi = [0.0_f64; 64];
    let mut d_b = [0.0_f64; NQ];
    let mut diff_err: Option<ArborError> = None;
    let mut nested_iter = self_nested_mask;

    while nested_iter != 0 {
        let lj = nested_iter.trailing_zeros() as usize;
        nested_iter &= nested_iter - 1;
        let gj = tree.local_to_global[lj] as usize;
        d_phi[..u_t].fill(0.0);

        if !eval_diff_above_const::<NQ>(
            &view,
            rule,
            lj as u32,
            1u64 << lj,
            0,
            &scratch.go_left_cache[..num_internal],
            &scratch.feat_o_cache[..num_internal],
            &scratch.p_cache[..num_internal * NQ],
            &mut d_b,
            &mut d_phi[..u_t],
            &mut diff_err,
        ) {
            return Err(diff_err.unwrap_or(ArborError::InvalidData {
                context: "eval_tree_interactions_fast_const",
                reason: "internal error: missing failure payload".to_string(),
            }));
        }

        for (li, &gi_u32) in tree.local_to_global.iter().enumerate() {
            if li != lj {
                let gi = gi_u32 as usize;
                let val = d_phi[li];
                out_k[gi * p + gj] += val;
                if ((self_nested_mask >> li) & 1) == 0 {
                    out_k[gj * p + gi] += val;
                }
            }
        }
    }

    Ok(())
}

/// Evaluates a single compiled tree's main effects (into `scratch.main_phi[row_main_off..]`)
/// and off-diagonal pairwise interactions (into `out_row`) for one row.
#[allow(clippy::too_many_arguments)]
#[inline]
fn eval_single_tree_interactions<R: RowHandle>(
    tree_idx: usize,
    tree: &CompiledShapTree,
    num_outputs: usize,
    p: usize,
    dynamic_rule: Option<&DynamicGlRule>,
    row: R,
    backend: KernelBackend,
    scratch: &mut InteractionScratch,
    row_main_off: usize,
    out_row: &mut [f64],
) -> Result<()> {
    let u_t = tree.local_to_global.len();
    if u_t == 0 || tree.max_depth == 0 {
        return Ok(());
    }
    let out_stride = p * p + 1;
    let k_dim = tree.leaf_dim;

    match &tree.kind {
        CompiledTreeKind::Flat { nodes, .. } if k_dim == 1 => {
            let k = tree_idx % num_outputs;
            let out_k = &mut out_row[k * out_stride..k * out_stride + p * p];
            let main_base = row_main_off + k * p;

            // Pre-flattened cache-compact hot path (`LinearHotNode<NQ>` + `internal_subtree_mask`).
            match &tree.linear_tables.fast_nodes {
                FastLinearNodes::N1(fast) => {
                    eval_tree_interactions_hot_dispatch::<1, R>(
                        tree,
                        fast,
                        row,
                        &GL_1,
                        p,
                        KernelBackend::Scalar,
                        scratch,
                        main_base,
                        out_k,
                    );
                    return Ok(());
                }
                FastLinearNodes::N2(fast) => {
                    eval_tree_interactions_hot_dispatch::<2, R>(
                        tree,
                        fast,
                        row,
                        &GL_2,
                        p,
                        KernelBackend::Scalar,
                        scratch,
                        main_base,
                        out_k,
                    );
                    return Ok(());
                }
                FastLinearNodes::N4(fast) => {
                    let backend_nq4 = if backend == KernelBackend::Avx512 {
                        KernelBackend::Avx2
                    } else {
                        backend
                    };
                    eval_tree_interactions_hot_dispatch::<4, R>(
                        tree,
                        fast,
                        row,
                        &GL_4,
                        p,
                        backend_nq4,
                        scratch,
                        main_base,
                        out_k,
                    );
                    return Ok(());
                }
                FastLinearNodes::N8(fast) => {
                    eval_tree_interactions_hot_dispatch::<8, R>(
                        tree, fast, row, &GL_8, p, backend, scratch, main_base, out_k,
                    );
                    return Ok(());
                }
                FastLinearNodes::None => {}
            }

            let tree_nq = quadrature_order_for_depth(tree.max_depth);

            if u_t <= 64 && tree_nq <= 32 {
                match tree_nq {
                    1 => eval_tree_interactions_fast_const::<1, R>(
                        tree, nodes, row, &GL_1, p, main_base, backend, scratch, out_k,
                    )?,
                    2 => eval_tree_interactions_fast_const::<2, R>(
                        tree, nodes, row, &GL_2, p, main_base, backend, scratch, out_k,
                    )?,
                    4 => eval_tree_interactions_fast_const::<4, R>(
                        tree, nodes, row, &GL_4, p, main_base, backend, scratch, out_k,
                    )?,
                    8 => eval_tree_interactions_fast_const::<8, R>(
                        tree, nodes, row, &GL_8, p, main_base, backend, scratch, out_k,
                    )?,
                    16 => eval_tree_interactions_fast_const::<16, R>(
                        tree, nodes, row, &GL_16, p, main_base, backend, scratch, out_k,
                    )?,
                    _ => eval_tree_interactions_fast_const::<32, R>(
                        tree, nodes, row, &GL_32, p, main_base, backend, scratch, out_k,
                    )?,
                }
                return Ok(());
            }

            // General fallback for wide/ultra-deep scalar FlatTree (`u_t > 64` or `max_depth > 64`).
            scratch.phi_uncond[..u_t].fill(0.0);
            {
                let Some(lin) = scratch.linear.as_mut() else {
                    return Err(ArborError::InvalidData {
                        context: "eval_single_tree_interactions",
                        reason: "internal error: missing fallback linear scratch".to_string(),
                    });
                };
                let mut lin_ref = lin.as_ref_mut();
                eval_tree_linear_dispatch_ref::<true, R>(
                    tree,
                    row,
                    dynamic_rule,
                    FeatureCondition::None,
                    &mut lin_ref,
                    &mut scratch.phi_uncond[..u_t],
                )?;
            }
            for (li, &gi_u32) in tree.local_to_global.iter().enumerate() {
                scratch.main_phi[main_base + (gi_u32 as usize)] += scratch.phi_uncond[li];
            }

            if u_t < 2 {
                return Ok(());
            }

            for (lj, &gj_u32) in tree.local_to_global.iter().enumerate() {
                let gj = gj_u32 as usize;
                scratch.phi_in[..u_t].fill(0.0);
                scratch.phi_out[..u_t].fill(0.0);

                {
                    let Some(lin) = scratch.linear.as_mut() else {
                        return Err(ArborError::InvalidData {
                            context: "eval_single_tree_interactions",
                            reason: "internal error: missing fallback linear scratch".to_string(),
                        });
                    };
                    let mut lin_ref = lin.as_ref_mut();
                    eval_tree_linear_dispatch_ref::<true, R>(
                        tree,
                        row,
                        dynamic_rule,
                        FeatureCondition::InS(lj as u32),
                        &mut lin_ref,
                        &mut scratch.phi_in[..u_t],
                    )?;
                    eval_tree_linear_dispatch_ref::<true, R>(
                        tree,
                        row,
                        dynamic_rule,
                        FeatureCondition::NotInS(lj as u32),
                        &mut lin_ref,
                        &mut scratch.phi_out[..u_t],
                    )?;
                }

                for (li, &gi_u32) in tree.local_to_global.iter().enumerate() {
                    if li != lj {
                        let gi = gi_u32 as usize;
                        out_k[gi * p + gj] += 0.5 * (scratch.phi_in[li] - scratch.phi_out[li]);
                    }
                }
            }
        }
        CompiledTreeKind::Flat { .. } => {
            // Vector-leaf FlatTree (`k_dim == num_outputs >= 2`).
            let total_local = u_t * k_dim;
            scratch.phi_uncond[..total_local].fill(0.0);
            {
                let Some(lin) = scratch.linear.as_mut() else {
                    return Err(ArborError::InvalidData {
                        context: "eval_single_tree_interactions",
                        reason: "internal error: missing fallback linear scratch".to_string(),
                    });
                };
                let mut lin_ref = lin.as_ref_mut();
                eval_tree_linear_vec_local_ref(
                    tree,
                    row,
                    dynamic_rule,
                    FeatureCondition::None,
                    &mut lin_ref,
                    &mut scratch.phi_uncond[..total_local],
                )?;
            }
            for (li, &gi_u32) in tree.local_to_global.iter().enumerate() {
                let gi = gi_u32 as usize;
                let base = li * k_dim;
                for k in 0..k_dim {
                    scratch.main_phi[row_main_off + k * p + gi] += scratch.phi_uncond[base + k];
                }
            }

            if u_t < 2 {
                return Ok(());
            }

            for (lj, &gj_u32) in tree.local_to_global.iter().enumerate() {
                let gj = gj_u32 as usize;
                scratch.phi_in[..total_local].fill(0.0);
                scratch.phi_out[..total_local].fill(0.0);
                {
                    let Some(lin) = scratch.linear.as_mut() else {
                        return Err(ArborError::InvalidData {
                            context: "eval_single_tree_interactions",
                            reason: "internal error: missing fallback linear scratch".to_string(),
                        });
                    };
                    let mut lin_ref = lin.as_ref_mut();
                    eval_tree_linear_vec_local_ref(
                        tree,
                        row,
                        dynamic_rule,
                        FeatureCondition::InS(lj as u32),
                        &mut lin_ref,
                        &mut scratch.phi_in[..total_local],
                    )?;
                    eval_tree_linear_vec_local_ref(
                        tree,
                        row,
                        dynamic_rule,
                        FeatureCondition::NotInS(lj as u32),
                        &mut lin_ref,
                        &mut scratch.phi_out[..total_local],
                    )?;
                }
                for (li, &gi_u32) in tree.local_to_global.iter().enumerate() {
                    if li != lj {
                        let gi = gi_u32 as usize;
                        let base = li * k_dim;
                        let cell = gi * p + gj;
                        for k in 0..k_dim {
                            out_row[k * out_stride + cell] +=
                                0.5 * (scratch.phi_in[base + k] - scratch.phi_out[base + k]);
                        }
                    }
                }
            }
        }
        CompiledTreeKind::Oblivious {
            depth,
            splits,
            level_local_feat,
            leaf_values,
        } => {
            // Hoist `level_go_left` ONCE per tree across unconditioned + all `2 * U_t` walks!
            let mut level_go_left = [false; MAX_OBLIVIOUS_DEPTH];
            eval_oblivious_levels_goes_left(splits, &tree.cat_bitsets, row, &mut level_go_left)?;
            let ov = ObliviousShapView {
                depth: *depth,
                num_internal: (1usize << depth) - 1,
                level_local_feat,
                leaf_values,
                r_left: &tree.r_left,
                r_right: &tree.r_right,
                linear_tables: &tree.linear_tables,
            };

            if k_dim == 1 {
                let k = tree_idx % num_outputs;
                let out_k = &mut out_row[k * out_stride..k * out_stride + p * p];
                scratch.phi_uncond[..u_t].fill(0.0);
                eval_oblivious_linear_scalar_with_levels(
                    &ov,
                    &level_go_left,
                    FeatureCondition::None,
                    &mut scratch.phi_uncond[..u_t],
                )?;
                for (li, &gi_u32) in tree.local_to_global.iter().enumerate() {
                    scratch.main_phi[row_main_off + k * p + (gi_u32 as usize)] +=
                        scratch.phi_uncond[li];
                }

                if u_t < 2 {
                    return Ok(());
                }

                for (lj, &gj_u32) in tree.local_to_global.iter().enumerate() {
                    let gj = gj_u32 as usize;
                    scratch.phi_in[..u_t].fill(0.0);
                    scratch.phi_out[..u_t].fill(0.0);
                    eval_oblivious_linear_scalar_with_levels(
                        &ov,
                        &level_go_left,
                        FeatureCondition::InS(lj as u32),
                        &mut scratch.phi_in[..u_t],
                    )?;
                    eval_oblivious_linear_scalar_with_levels(
                        &ov,
                        &level_go_left,
                        FeatureCondition::NotInS(lj as u32),
                        &mut scratch.phi_out[..u_t],
                    )?;
                    for (li, &gi_u32) in tree.local_to_global.iter().enumerate() {
                        if li != lj {
                            let gi = gi_u32 as usize;
                            out_k[gi * p + gj] += 0.5 * (scratch.phi_in[li] - scratch.phi_out[li]);
                        }
                    }
                }
            } else {
                let total_local = u_t * k_dim;
                scratch.phi_uncond[..total_local].fill(0.0);
                {
                    let Some(lin) = scratch.linear.as_mut() else {
                        return Err(ArborError::InvalidData {
                            context: "eval_single_tree_interactions",
                            reason: "internal error: missing fallback linear scratch".to_string(),
                        });
                    };
                    eval_oblivious_linear_vec_with_levels(
                        &ov,
                        k_dim,
                        &level_go_left,
                        FeatureCondition::None,
                        &mut lin.b_aux,
                        &mut scratch.phi_uncond[..total_local],
                    )?;
                }
                for (li, &gi_u32) in tree.local_to_global.iter().enumerate() {
                    let gi = gi_u32 as usize;
                    let base = li * k_dim;
                    for k in 0..k_dim {
                        scratch.main_phi[row_main_off + k * p + gi] += scratch.phi_uncond[base + k];
                    }
                }

                if u_t < 2 {
                    return Ok(());
                }

                for (lj, &gj_u32) in tree.local_to_global.iter().enumerate() {
                    let gj = gj_u32 as usize;
                    scratch.phi_in[..total_local].fill(0.0);
                    scratch.phi_out[..total_local].fill(0.0);
                    {
                        let Some(lin) = scratch.linear.as_mut() else {
                            return Err(ArborError::InvalidData {
                                context: "eval_single_tree_interactions",
                                reason: "internal error: missing fallback linear scratch"
                                    .to_string(),
                            });
                        };
                        eval_oblivious_linear_vec_with_levels(
                            &ov,
                            k_dim,
                            &level_go_left,
                            FeatureCondition::InS(lj as u32),
                            &mut lin.b_aux,
                            &mut scratch.phi_in[..total_local],
                        )?;
                        eval_oblivious_linear_vec_with_levels(
                            &ov,
                            k_dim,
                            &level_go_left,
                            FeatureCondition::NotInS(lj as u32),
                            &mut lin.b_aux,
                            &mut scratch.phi_out[..total_local],
                        )?;
                    }
                    for (li, &gi_u32) in tree.local_to_global.iter().enumerate() {
                        if li != lj {
                            let gi = gi_u32 as usize;
                            let base = li * k_dim;
                            let cell = gi * p + gj;
                            for k in 0..k_dim {
                                out_row[k * out_stride + cell] +=
                                    0.5 * (scratch.phi_in[base + k] - scratch.phi_out[base + k]);
                            }
                        }
                    }
                }
            }
        }
    }

    Ok(())
}

/// Dispatches pre-flattened interaction evaluation splitting disjoint borrows of `scratch`'s
/// `main_phi` and node-cache slices with zero aliasing and zero temporary copies.
#[allow(clippy::too_many_arguments)]
#[inline(always)]
fn eval_tree_interactions_hot_dispatch<const NQ: usize, R: RowHandle>(
    tree: &CompiledShapTree,
    fast: &[LinearHotNode<NQ>],
    row: R,
    rule: &FixedGlRule<NQ>,
    p: usize,
    backend: KernelBackend,
    scratch: &mut InteractionScratch,
    main_base: usize,
    out_k: &mut [f64],
) {
    let n_int = fast.len();
    eval_tree_interactions_hot_slices::<NQ, R>(
        tree,
        fast,
        row,
        rule,
        p,
        backend,
        &mut scratch.go_left_cache[..n_int],
        &mut scratch.feat_o_cache[..n_int],
        &mut scratch.p_cache[..n_int * NQ],
        &mut scratch.main_phi[main_base..main_base + p],
        out_k,
    );
}

#[allow(clippy::too_many_arguments)]
#[inline]
fn eval_tree_interactions_hot_slices<const NQ: usize, R: RowHandle>(
    tree: &CompiledShapTree,
    fast_nodes: &[LinearHotNode<NQ>],
    row: R,
    rule: &FixedGlRule<NQ>,
    p: usize,
    backend: KernelBackend,
    hot_dir_cache: &mut [u8],
    feat_o_cache: &mut [u64],
    p_cache: &mut [f64],
    main_k: &mut [f64],
    out_k: &mut [f64],
) {
    let u_t = tree.local_to_global.len();
    if fast_nodes.is_empty() || u_t == 0 {
        return;
    }
    let mut x_local = [0.0_f64; 64];
    for (lf, &gf) in tree.local_to_global.iter().enumerate() {
        x_local[lf] = row.feature_f64(gf as usize);
    }
    eval_linear_hot_interactions_simd::<NQ>(
        fast_nodes,
        &tree.linear_tables.internal_subtree_mask,
        &tree.linear_tables.rep_cold_quad,
        tree.linear_tables.self_nested_mask,
        &tree.local_to_global,
        rule,
        &x_local[..u_t],
        p,
        hot_dir_cache,
        feat_o_cache,
        p_cache,
        main_k,
        out_k,
        backend,
    );
}

/// Symmetrizes off-diagonals (`Sym Err == 0.00e0`) and sets exact main-effect diagonals strictly
/// on active features so dummy features remain exact `0.0` (`to_bits() == 0`).
#[inline]
fn finalize_row_interactions(
    active_feats_per_output: &[Vec<u32>],
    p: usize,
    main_row: &[f64],
    out_row: &mut [f64],
    backend: KernelBackend,
) {
    let out_stride = p * p + 1;
    for (k, active) in active_feats_per_output.iter().enumerate() {
        let out_k = &mut out_row[k * out_stride..k * out_stride + p * p];
        let main_k = &main_row[k * p..(k + 1) * p];
        finalize_interactions_matrix_simd(active, p, main_k, out_k, backend);
    }
}

/// Evaluates exact conditioned Linear TreeSHAP pairwise interactions for a single row across all
/// trees and outputs of a bounded fast-numerical scalar ensemble using a zero-heap stack-local
/// [`FastInteractionInlineScratch`].
#[allow(clippy::too_many_arguments)]
pub(crate) fn eval_row_interactions_fast_inline<const P_CAP: usize, R: RowHandle>(
    trees: &[CompiledShapTree],
    expected_values: &[f64],
    active_feats_per_output: &[Vec<u32>],
    n_features: usize,
    row: R,
    scratch: &mut FastInteractionInlineScratch<P_CAP>,
    out: &mut [f64],
) {
    let num_outputs = expected_values.len();
    let p = n_features;
    let out_stride = p * p + 1;
    let main_stride = num_outputs * p;
    let backend = resolve_shap_backend(KernelBackend::Auto);
    let backend_nq4 = if backend == KernelBackend::Avx512 {
        KernelBackend::Avx2
    } else {
        backend
    };

    out.fill(0.0);
    for (k, &ev) in expected_values.iter().enumerate() {
        out[k * out_stride + p * p] = ev;
    }
    scratch.main_phi[..main_stride].fill(0.0);

    for (tree_idx, tree) in trees.iter().enumerate() {
        if tree.local_to_global.is_empty() || tree.max_depth == 0 {
            continue;
        }
        let k = tree_idx % num_outputs;
        let k_out_off = k * out_stride;
        let k_main_off = k * p;
        match &tree.linear_tables.fast_nodes {
            FastLinearNodes::N1(fast) => {
                let n_int = fast.len();
                eval_tree_interactions_hot_slices::<1, R>(
                    tree,
                    fast,
                    row,
                    &GL_1,
                    p,
                    KernelBackend::Scalar,
                    &mut scratch.hot_dir[..n_int],
                    &mut scratch.feat_o[..n_int],
                    &mut scratch.p_cache[..n_int],
                    &mut scratch.main_phi[k_main_off..k_main_off + p],
                    &mut out[k_out_off..k_out_off + p * p],
                );
            }
            FastLinearNodes::N2(fast) => {
                let n_int = fast.len();
                eval_tree_interactions_hot_slices::<2, R>(
                    tree,
                    fast,
                    row,
                    &GL_2,
                    p,
                    KernelBackend::Scalar,
                    &mut scratch.hot_dir[..n_int],
                    &mut scratch.feat_o[..n_int],
                    &mut scratch.p_cache[..n_int * 2],
                    &mut scratch.main_phi[k_main_off..k_main_off + p],
                    &mut out[k_out_off..k_out_off + p * p],
                );
            }
            FastLinearNodes::N4(fast) => {
                let n_int = fast.len();
                eval_tree_interactions_hot_slices::<4, R>(
                    tree,
                    fast,
                    row,
                    &GL_4,
                    p,
                    backend_nq4,
                    &mut scratch.hot_dir[..n_int],
                    &mut scratch.feat_o[..n_int],
                    &mut scratch.p_cache[..n_int * 4],
                    &mut scratch.main_phi[k_main_off..k_main_off + p],
                    &mut out[k_out_off..k_out_off + p * p],
                );
            }
            FastLinearNodes::N8(fast) => {
                let n_int = fast.len();
                eval_tree_interactions_hot_slices::<8, R>(
                    tree,
                    fast,
                    row,
                    &GL_8,
                    p,
                    backend,
                    &mut scratch.hot_dir[..n_int],
                    &mut scratch.feat_o[..n_int],
                    &mut scratch.p_cache[..n_int * 8],
                    &mut scratch.main_phi[k_main_off..k_main_off + p],
                    &mut out[k_out_off..k_out_off + p * p],
                );
            }
            FastLinearNodes::None => {
                debug_assert!(
                    false,
                    "eval_row_interactions_fast_inline requires all_fast_inter"
                );
            }
        }
    }

    finalize_row_interactions(
        active_feats_per_output,
        p,
        &scratch.main_phi[..main_stride],
        out,
        backend,
    );
}

/// Evaluates an L1d-resident sub-tile of rows (`tile_rows <= sub_tile`) in tree-outer order using
/// a zero-heap worker-stack [`FastInteractionInlineScratch`], preserving strict ascending tree
/// accumulation order (`0`-ULP identical to [`eval_row_interactions_fast_inline`]).
#[allow(clippy::too_many_arguments)]
pub(crate) fn eval_tile_interactions_fast_inline<const P_CAP: usize, M: MatrixRows>(
    trees: &[CompiledShapTree],
    expected_values: &[f64],
    active_feats_per_output: &[Vec<u32>],
    n_features: usize,
    matrix: &M,
    tile_start: usize,
    tile_out: &mut [f64],
    scratch: &mut FastInteractionInlineScratch<P_CAP>,
) {
    let num_outputs = expected_values.len();
    let p = n_features;
    let out_stride = p * p + 1;
    let row_stride = num_outputs * out_stride;
    let tile_rows = tile_out.len() / row_stride;
    let main_stride = num_outputs * p;
    let backend = resolve_shap_backend(KernelBackend::Auto);
    let backend_nq4 = if backend == KernelBackend::Avx512 {
        KernelBackend::Avx2
    } else {
        backend
    };

    tile_out.fill(0.0);
    for out_row in tile_out.chunks_exact_mut(row_stride) {
        for (k, &ev) in expected_values.iter().enumerate() {
            out_row[k * out_stride + p * p] = ev;
        }
    }
    scratch.main_phi[..tile_rows * main_stride].fill(0.0);

    for (tree_idx, tree) in trees.iter().enumerate() {
        if tree.local_to_global.is_empty() || tree.max_depth == 0 {
            continue;
        }
        let k = tree_idx % num_outputs;
        let k_out_off = k * out_stride;
        let k_main_off = k * p;
        match &tree.linear_tables.fast_nodes {
            FastLinearNodes::N1(fast) => {
                let n_int = fast.len();
                for (local_r, out_row) in tile_out.chunks_exact_mut(row_stride).enumerate() {
                    let main_base = local_r * main_stride + k_main_off;
                    eval_tree_interactions_hot_slices::<1, _>(
                        tree,
                        fast,
                        matrix.row(tile_start + local_r),
                        &GL_1,
                        p,
                        KernelBackend::Scalar,
                        &mut scratch.hot_dir[..n_int],
                        &mut scratch.feat_o[..n_int],
                        &mut scratch.p_cache[..n_int],
                        &mut scratch.main_phi[main_base..main_base + p],
                        &mut out_row[k_out_off..k_out_off + p * p],
                    );
                }
            }
            FastLinearNodes::N2(fast) => {
                let n_int = fast.len();
                for (local_r, out_row) in tile_out.chunks_exact_mut(row_stride).enumerate() {
                    let main_base = local_r * main_stride + k_main_off;
                    eval_tree_interactions_hot_slices::<2, _>(
                        tree,
                        fast,
                        matrix.row(tile_start + local_r),
                        &GL_2,
                        p,
                        KernelBackend::Scalar,
                        &mut scratch.hot_dir[..n_int],
                        &mut scratch.feat_o[..n_int],
                        &mut scratch.p_cache[..n_int * 2],
                        &mut scratch.main_phi[main_base..main_base + p],
                        &mut out_row[k_out_off..k_out_off + p * p],
                    );
                }
            }
            FastLinearNodes::N4(fast) => {
                let n_int = fast.len();
                for (local_r, out_row) in tile_out.chunks_exact_mut(row_stride).enumerate() {
                    let main_base = local_r * main_stride + k_main_off;
                    eval_tree_interactions_hot_slices::<4, _>(
                        tree,
                        fast,
                        matrix.row(tile_start + local_r),
                        &GL_4,
                        p,
                        backend_nq4,
                        &mut scratch.hot_dir[..n_int],
                        &mut scratch.feat_o[..n_int],
                        &mut scratch.p_cache[..n_int * 4],
                        &mut scratch.main_phi[main_base..main_base + p],
                        &mut out_row[k_out_off..k_out_off + p * p],
                    );
                }
            }
            FastLinearNodes::N8(fast) => {
                let n_int = fast.len();
                for (local_r, out_row) in tile_out.chunks_exact_mut(row_stride).enumerate() {
                    let main_base = local_r * main_stride + k_main_off;
                    eval_tree_interactions_hot_slices::<8, _>(
                        tree,
                        fast,
                        matrix.row(tile_start + local_r),
                        &GL_8,
                        p,
                        backend,
                        &mut scratch.hot_dir[..n_int],
                        &mut scratch.feat_o[..n_int],
                        &mut scratch.p_cache[..n_int * 8],
                        &mut scratch.main_phi[main_base..main_base + p],
                        &mut out_row[k_out_off..k_out_off + p * p],
                    );
                }
            }
            FastLinearNodes::None => {
                debug_assert!(
                    false,
                    "eval_tile_interactions_fast_inline requires all_fast_inter"
                );
            }
        }
    }

    for (local_r, out_row) in tile_out.chunks_exact_mut(row_stride).enumerate() {
        let main_row = &scratch.main_phi[local_r * main_stride..(local_r + 1) * main_stride];
        finalize_row_interactions(active_feats_per_output, p, main_row, out_row, backend);
    }
}

/// Evaluates exact conditioned Linear TreeSHAP pairwise interactions for a single row across all
/// trees and outputs of an ensemble, writing `num_outputs * (p * p + 1)` elements into `out`.
#[allow(clippy::too_many_arguments)]
pub(crate) fn eval_row_interactions<R: RowHandle>(
    trees: &[CompiledShapTree],
    expected_values: &[f64],
    active_feats_per_output: &[Vec<u32>],
    n_features: usize,
    dynamic_rule: Option<&DynamicGlRule>,
    row: R,
    scratch: &mut InteractionScratch,
    out: &mut [f64],
) -> Result<()> {
    let num_outputs = expected_values.len();
    let p = n_features;
    let out_stride = p * p + 1;
    let main_stride = num_outputs * p;
    let backend = resolve_shap_backend(KernelBackend::Auto);

    out.fill(0.0);
    for (k, &ev) in expected_values.iter().enumerate() {
        out[k * out_stride + p * p] = ev;
    }
    scratch.main_phi[..main_stride].fill(0.0);

    for (tree_idx, tree) in trees.iter().enumerate() {
        eval_single_tree_interactions(
            tree_idx,
            tree,
            num_outputs,
            p,
            dynamic_rule,
            row,
            backend,
            scratch,
            0,
            out,
        )?;
    }

    finalize_row_interactions(
        active_feats_per_output,
        p,
        &scratch.main_phi[..main_stride],
        out,
        backend,
    );
    Ok(())
}

/// Evaluates a cache-resident tile of rows (`tile_rows <= tile_cap`) in tree-outer order so each
/// compiled tree stays L1d-resident across the tile while preserving strict ascending tree order
/// (`0`-ULP identical to [`eval_row_interactions`]).
///
/// Returns `Ok(())` on success or `Err((global_row, err))` on the first failing row.
#[allow(clippy::too_many_arguments)]
pub(crate) fn eval_tile_interactions<M: MatrixRows>(
    trees: &[CompiledShapTree],
    expected_values: &[f64],
    active_feats_per_output: &[Vec<u32>],
    n_features: usize,
    dynamic_rule: Option<&DynamicGlRule>,
    matrix: &M,
    tile_start: usize,
    tile_out: &mut [f64],
    scratch: &mut InteractionScratch,
) -> core::result::Result<(), (usize, ArborError)> {
    let num_outputs = expected_values.len();
    let p = n_features;
    let out_stride = p * p + 1;
    let row_stride = num_outputs * out_stride;
    let tile_rows = tile_out.len() / row_stride;
    let main_stride = num_outputs * p;
    let backend = resolve_shap_backend(KernelBackend::Auto);

    tile_out.fill(0.0);
    for out_row in tile_out.chunks_exact_mut(row_stride) {
        for (k, &ev) in expected_values.iter().enumerate() {
            out_row[k * out_stride + p * p] = ev;
        }
    }
    scratch.main_phi[..tile_rows * main_stride].fill(0.0);

    for (tree_idx, tree) in trees.iter().enumerate() {
        if tree.local_to_global.is_empty() || tree.max_depth == 0 {
            continue;
        }
        for (local_r, out_row) in tile_out.chunks_exact_mut(row_stride).enumerate() {
            let global_r = tile_start + local_r;
            if let Err(err) = eval_single_tree_interactions(
                tree_idx,
                tree,
                num_outputs,
                p,
                dynamic_rule,
                matrix.row(global_r),
                backend,
                scratch,
                local_r * main_stride,
                out_row,
            ) {
                return Err((global_r, err));
            }
        }
    }

    for (local_r, out_row) in tile_out.chunks_exact_mut(row_stride).enumerate() {
        let main_row = &scratch.main_phi[local_r * main_stride..(local_r + 1) * main_stride];
        finalize_row_interactions(active_feats_per_output, p, main_row, out_row, backend);
    }

    Ok(())
}

#[cfg(test)]
mod tests {
    use arborsum_core::{FlatTree, LEAF_NODE_INDEX, TreeNode, TreeNodeStat};

    use super::*;
    use crate::config::CoverSource;
    use crate::path_dependent::{PathDependentScratch, eval_tree_path_dependent};
    use crate::routing::{BetaWeightTable, compile_tree_from_stats};

    fn check_rule_exactness(u: &[f64], one_minus_u: &[f64], w: &[f64], label: &str) {
        let n = u.len();
        assert_eq!(one_minus_u.len(), n);
        assert_eq!(w.len(), n);

        // Positive weights summing to 1.0 -> condition number kappa == 1.0.
        let mut w_sum = 0.0_f64;
        let mut abs_sum = 0.0_f64;
        for q in 0..n {
            assert!(u[q] > 0.0 && u[q] < 1.0, "{label}: u[{q}] out of (0,1)");
            assert!(w[q] > 0.0, "{label}: w[{q}] not positive");
            assert!(
                ((u[q] + one_minus_u[q]) - 1.0).abs() <= 2.0 * f64::EPSILON,
                "{label}: u + (1-u) drift at {q}"
            );
            w_sum += w[q];
            abs_sum += w[q].abs();
        }
        assert!((w_sum - 1.0).abs() < 1e-14, "{label}: sum(w) = {w_sum}");
        assert!(
            ((abs_sum / w_sum) - 1.0).abs() < 1e-15,
            "{label}: kappa != 1.0"
        );

        // Exact integration of all monomials u^k for k = 0..2n-1.
        for k in 0..(2 * n) {
            let approx: f64 = u
                .iter()
                .zip(w)
                .map(|(&uq, &wq)| wq * uq.powi(k as i32))
                .sum();
            let exact = 1.0 / ((k + 1) as f64);
            assert!(
                (approx - exact).abs() < 1e-13,
                "{label} degree {k}: approx={approx}, exact={exact}, err={}",
                (approx - exact).abs()
            );
        }
    }

    #[test]
    fn gauss_legendre_tables_and_dynamic_newton_raphson_are_exact() {
        check_rule_exactness(&GL_1.u, &GL_1.one_minus_u, &GL_1.w, "GL_1");
        check_rule_exactness(&GL_2.u, &GL_2.one_minus_u, &GL_2.w, "GL_2");
        check_rule_exactness(&GL_4.u, &GL_4.one_minus_u, &GL_4.w, "GL_4");
        check_rule_exactness(&GL_8.u, &GL_8.one_minus_u, &GL_8.w, "GL_8");
        check_rule_exactness(&GL_16.u, &GL_16.one_minus_u, &GL_16.w, "GL_16");
        check_rule_exactness(&GL_32.u, &GL_32.one_minus_u, &GL_32.w, "GL_32");

        for &n in &[1usize, 2, 4, 8, 16, 32, 33, 40, 50] {
            let dyn_rule = compute_dynamic_gl_rule(n);
            check_rule_exactness(
                &dyn_rule.u,
                &dyn_rule.one_minus_u,
                &dyn_rule.w,
                &format!("Dyn_{n}"),
            );
        }
    }

    #[test]
    fn linear_matches_path_dependent_through_depth_70_including_dynamic_gl() {
        for &depth in &[1usize, 2, 4, 8, 16, 32, 48, 64, 70] {
            let n_features = 8usize;
            let n_nodes = 2 * depth + 1;
            let mut nodes = Vec::with_capacity(n_nodes);
            let mut stats = Vec::with_capacity(n_nodes);

            for d in 0..depth {
                let idx = (2 * d) as u32;
                let lc = idx + 1;
                let rc = idx + 2;
                let feat = (d % n_features) as u32;
                let thresh = ((d % 5) as f64 - 2.0) * 0.4;
                nodes.push(TreeNode::numerical_split(
                    feat,
                    thresh,
                    lc,
                    rc,
                    d % 2 == 0,
                    d.min(255) as u8,
                ));
                let parent = if d == 0 { LEAF_NODE_INDEX } else { idx - 2 };
                stats.push(TreeNodeStat {
                    sum_hess: 1.0,
                    base_value: 0.0,
                    split_gain: 0.1,
                    sample_count: 10,
                    parent,
                });
                // Left child is leaf `d`, right child continues caterpillar.
                nodes.push(TreeNode::leaf(
                    ((d as f64) * 0.37).sin() * 2.5,
                    d as u32,
                    (d + 1).min(255) as u8,
                ));
                stats.push(TreeNodeStat {
                    sum_hess: 1.0 + ((d * 7) % 11) as f64,
                    base_value: 0.0,
                    split_gain: 0.0,
                    sample_count: 3 + (d % 5) as u32,
                    parent: idx,
                });
            }
            // Final deepest leaf
            nodes.push(TreeNode::leaf(-1.75, depth as u32, depth.min(255) as u8));
            stats.push(TreeNodeStat {
                sum_hess: 2.5,
                base_value: -1.75,
                split_gain: 0.0,
                sample_count: 4,
                parent: (2 * (depth - 1)) as u32,
            });

            let tree = FlatTree::try_new(n_features, &nodes, Some(stats), Vec::new())
                .expect("valid deep caterpillar");
            let mut compiled =
                compile_tree_from_stats(&tree, 0, CoverSource::SumHess).expect("comp");
            let beta = BetaWeightTable::new(compiled.max_depth);
            let nq = quadrature_order_for_depth(compiled.max_depth);
            let dyn_rule = if nq > 32 {
                Some(compute_dynamic_gl_rule(nq))
            } else {
                None
            };

            let mut pd_scratch = PathDependentScratch::new(compiled.max_depth);
            let mut lin_scratch =
                LinearScratch::new(compiled.max_depth, nq, compiled.local_to_global.len(), 1);

            let x = [0.5, -0.1, 1.2, -1.5, 0.0, 0.9, -0.3, 2.0];
            let mut phi_pd = vec![0.0_f64; n_features];
            let mut phi_lin = vec![0.0_f64; n_features];

            if matches!(depth, 4 | 70) {
                // Force a dot-product error below the root in both dispatch paths.
                // Reuse this same scratch for the parity check below.
                let saved_fast = core::mem::take(&mut compiled.linear_tables.fast_nodes);
                let leaf = match &mut compiled.kind {
                    CompiledTreeKind::Flat { nodes, .. } => {
                        let old = nodes[3];
                        nodes[3] = TreeNode::leaf(f64::INFINITY, 1, 2);
                        old
                    }
                    CompiledTreeKind::Oblivious { .. } => unreachable!("flat test tree"),
                };
                let error = eval_tree_linear(
                    &compiled,
                    x.as_slice(),
                    dyn_rule.as_ref(),
                    &mut lin_scratch,
                    &mut phi_lin,
                )
                .unwrap_err();
                assert!(matches!(
                    error,
                    arborsum_core::ArborError::InvalidFloat { .. }
                ));
                assert!(lin_scratch.feat_o.iter().all(|&v| v));
                if let CompiledTreeKind::Flat { nodes, .. } = &mut compiled.kind {
                    nodes[3] = leaf;
                }
                compiled.linear_tables.fast_nodes = saved_fast;
                phi_lin.fill(0.0);
            }

            eval_tree_path_dependent(&compiled, x.as_slice(), &beta, &mut pd_scratch, &mut phi_pd)
                .expect("pd");
            eval_tree_linear(
                &compiled,
                x.as_slice(),
                dyn_rule.as_ref(),
                &mut lin_scratch,
                &mut phi_lin,
            )
            .expect("lin");

            let max_diff = phi_pd
                .iter()
                .zip(&phi_lin)
                .map(|(a, b)| (a - b).abs())
                .fold(0.0_f64, f64::max);
            assert!(
                max_diff < 1e-11,
                "depth={depth}: max_diff={max_diff} >= 1e-11"
            );
        }
    }
}
