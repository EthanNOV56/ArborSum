//! Algorithm 2: Exact Gauss-Legendre Quadrature Linear TreeSHAP (`O(T * L * ceil(D / 2))`)
//! and Conditioned Linear TreeSHAP Pairwise Interactions (`O(T * U_f * L * ceil(D / 2))`).
//!
//! Resolves `M7-Trap-SHAP-03` by replacing ill-conditioned Vandermonde polynomial interpolation
//! (`kappa(V_D) ~ 2^(2D)`) with positive-weight Gauss-Legendre quadrature on `[0, 1]`
//! (`kappa = sum |w_q| / sum w_q = 1.0` across all depths `D >= 1`) and analytically cancelling
//! `z_prev * z_e` on hot-to-cold divergence edges (`delta_e[q] = -1 / ((1 - u_q) * g_prev)`).

use arborsum_core::kernels::{axpy, dot};
use arborsum_core::{ArborError, Result, TreeNode};

use crate::routing::{CompiledShapTree, RowHandle, eval_node_goes_left_finite};

// ---------------------------------------------------------------------------
// Exact 53-bit Gauss-Legendre Quadrature Tables on [0, 1] for D <= 64
// ---------------------------------------------------------------------------

/// Precomputed Gauss-Legendre rule on `[0, 1]` storing full-precision `u`, `1 - u`,
/// `-1 / (1 - u)`, and `w`.
#[derive(Clone, Copy, Debug)]
struct FixedGlRule<const N: usize> {
    u: [f64; N],
    one_minus_u: [f64; N],
    neg_inv_one_minus_u: [f64; N],
    w: [f64; N],
}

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

/// Precomputed division-free Gauss-Legendre edge quadrature tables for a [`CompiledShapTree`].
///
/// Because every internal node has a unique root-to-node path, both the ancestor repeated-feature
/// cover product `saved_z` and edge ratios `z_e` are independent of the explained input row `x`.
/// Precomputing `g_new / g_prev`, `delta_hot`, and repeated-feature cold scales once at explainer
/// compilation eliminates **all** `f64` divisions (`vdivsd`) from hot per-row TreeSHAP evaluation.
#[derive(Clone, Debug, Default)]
pub(crate) struct LinearEdgeTables {
    /// Quadrature order `NQ` for this tree (`0` when `max_depth == 0` or interventional-only).
    pub nq: usize,
    /// Compact internal-node index `0..num_internal` per tree node (`u32::MAX` for leaves).
    pub internal_id: Vec<u32>,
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
    let dyn_rule_storage;
    let (u, omu): (&[f64], &[f64]) = match nq {
        1 => (&GL_1.u, &GL_1.one_minus_u),
        2 => (&GL_2.u, &GL_2.one_minus_u),
        4 => (&GL_4.u, &GL_4.one_minus_u),
        8 => (&GL_8.u, &GL_8.one_minus_u),
        16 => (&GL_16.u, &GL_16.one_minus_u),
        32 => (&GL_32.u, &GL_32.one_minus_u),
        _ => {
            dyn_rule_storage = compute_dynamic_gl_rule(nq);
            (&dyn_rule_storage.u, &dyn_rule_storage.one_minus_u)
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

    LinearEdgeTables {
        nq,
        internal_id,
        node_flags,
        hot_quad,
        rep_offset,
        rep_cold_quad,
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
    pub feat_o: &'a mut [bool],
    pub stack: &'a mut [LinearStackFrame],
}

/// Pre-allocated per-thread scratch workspace for zero-allocation Gauss-Legendre Linear TreeSHAP.
#[derive(Clone, Debug)]
pub(crate) struct LinearScratch {
    max_depth: usize,
    max_nq: usize,
    max_tree_features: usize,
    p_buf: Vec<f64>,
    b_buf: Vec<f64>,
    feat_o: Vec<bool>,
    stack: Vec<LinearStackFrame>,
}

impl LinearScratch {
    /// Allocates reusable scratch sized for trees of `depth <= max_depth`,
    /// quadrature order `<= max_nq`, and distinct per-tree features `<= max_tree_features`.
    pub(crate) fn new(max_depth: usize, max_nq: usize, max_tree_features: usize) -> Self {
        let frames = max_depth + 1;
        let stride = max_nq.max(1);
        let feat_cap = max_tree_features.max(1);
        Self {
            max_depth,
            max_nq: stride,
            max_tree_features,
            p_buf: vec![0.0_f64; frames * stride],
            b_buf: vec![0.0_f64; frames * stride],
            feat_o: vec![true; feat_cap],
            stack: vec![LinearStackFrame::EMPTY; frames],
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
    pub(crate) fn as_ref_mut(&mut self) -> LinearScratchRef<'_> {
        LinearScratchRef {
            stride: self.max_nq,
            p_buf: &mut self.p_buf,
            b_buf: &mut self.b_buf,
            feat_o: &mut self.feat_o,
            stack: &mut self.stack,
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
    tree: &CompiledShapTree,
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
    tree: &CompiledShapTree,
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
    let go_left = match eval_node_goes_left_finite(node, &tree.cat_bitsets, val) {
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

/// Entry point for compile-time `NQ <= 32` (`max_depth <= 64`) Gauss-Legendre Linear TreeSHAP.
#[inline]
fn eval_tree_linear_const<
    const NQ: usize,
    const LOCAL_OUT: bool,
    const CONDITIONED: bool,
    R: RowHandle,
>(
    tree: &CompiledShapTree,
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
            let _ = arborsum_core::kernels::scale_into(&mut p_child[..nq], z_e, &p_parent[..nq]);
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
        for q in 0..nq {
            p_child[q] = p_parent[q] * p_mult[q];
        }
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
            for q in 0..nq {
                p_child[q] = (p_parent[q] * z_e) * rule.one_minus_u[q];
            }
            DELTA_COLD_UNREP
        } else {
            let off = rep_off as usize;
            let z_new = tables.rep_cold_quad[off] * z_e;
            let cold_p_scale = &tables.rep_cold_quad[off + 1..off + 1 + nq];
            for q in 0..nq {
                p_child[q] = (p_parent[q] * z_new) * cold_p_scale[q];
            }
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
        for q in 0..nq {
            p_child[q] = p_parent[q] * z_e;
        }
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
    tree: &CompiledShapTree,
    row: R,
    rule: &DynamicGlRule,
    cond: FeatureCondition,
    scratch: &mut LinearScratchRef<'_>,
    phi_out: &mut [f64],
) -> Result<()> {
    let nq = rule.u.len();
    debug_assert_eq!(nq, tree.linear_tables.nq);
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
                    for q in 0..nq {
                        b_slice[q] = p_slice[q] * v;
                    }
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
                let c_off = (depth + 1) * stride;
                let lf = top.local_feat;
                let internal_id = top.internal_id as usize;
                if !top.left_pruned {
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
                        phi_out[out_idx] += dot(delta, b_child)?;
                    }
                    let (b_head, b_tail) = scratch.b_buf.split_at_mut(c_off);
                    b_head[d_off..d_off + nq].copy_from_slice(&b_tail[..nq]);
                } else {
                    for slot in &mut scratch.b_buf[d_off..d_off + nq] {
                        *slot = 0.0;
                    }
                }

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
                    phi_out[out_idx] += dot(delta, b_child)?;
                }
                let (b_head, b_tail) = scratch.b_buf.split_at_mut(c_off);
                let b_parent = &mut b_head[d_off..d_off + nq];
                let b_child = &b_tail[..nq];
                axpy(1.0, b_child, b_parent)?;
                stack_len -= 1;
            }
        }
    }

    Ok(())
}

/// Dispatches exact Gauss-Legendre Linear TreeSHAP for `tree` using the tightest exact rule
/// `N_q(tree.max_depth)` on borrowed scratch `scratch`.
#[inline]
pub(crate) fn eval_tree_linear_dispatch_ref<const LOCAL_OUT: bool, R: RowHandle>(
    tree: &CompiledShapTree,
    row: R,
    dynamic_rule: Option<&DynamicGlRule>,
    cond: FeatureCondition,
    scratch: &mut LinearScratchRef<'_>,
    phi_out: &mut [f64],
) -> Result<()> {
    if tree.max_depth == 0 {
        return Ok(());
    }
    let tree_nq = quadrature_order_for_depth(tree.max_depth);
    let result = if matches!(cond, FeatureCondition::None) {
        match tree_nq {
            1 => eval_tree_linear_const::<1, LOCAL_OUT, false, R>(
                tree, row, &GL_1, cond, scratch, phi_out,
            ),
            2 => eval_tree_linear_const::<2, LOCAL_OUT, false, R>(
                tree, row, &GL_2, cond, scratch, phi_out,
            ),
            4 => eval_tree_linear_const::<4, LOCAL_OUT, false, R>(
                tree, row, &GL_4, cond, scratch, phi_out,
            ),
            8 => eval_tree_linear_const::<8, LOCAL_OUT, false, R>(
                tree, row, &GL_8, cond, scratch, phi_out,
            ),
            16 => eval_tree_linear_const::<16, LOCAL_OUT, false, R>(
                tree, row, &GL_16, cond, scratch, phi_out,
            ),
            32 => eval_tree_linear_const::<32, LOCAL_OUT, false, R>(
                tree, row, &GL_32, cond, scratch, phi_out,
            ),
            _ => {
                if let Some(rule) = dynamic_rule.filter(|r| r.u.len() == tree_nq) {
                    eval_tree_linear_dynamic::<LOCAL_OUT, R>(
                        tree, row, rule, cond, scratch, phi_out,
                    )
                } else {
                    let fallback = compute_dynamic_gl_rule(tree_nq);
                    eval_tree_linear_dynamic::<LOCAL_OUT, R>(
                        tree, row, &fallback, cond, scratch, phi_out,
                    )
                }
            }
        }
    } else {
        match tree_nq {
            1 => eval_tree_linear_const::<1, LOCAL_OUT, true, R>(
                tree, row, &GL_1, cond, scratch, phi_out,
            ),
            2 => eval_tree_linear_const::<2, LOCAL_OUT, true, R>(
                tree, row, &GL_2, cond, scratch, phi_out,
            ),
            4 => eval_tree_linear_const::<4, LOCAL_OUT, true, R>(
                tree, row, &GL_4, cond, scratch, phi_out,
            ),
            8 => eval_tree_linear_const::<8, LOCAL_OUT, true, R>(
                tree, row, &GL_8, cond, scratch, phi_out,
            ),
            16 => eval_tree_linear_const::<16, LOCAL_OUT, true, R>(
                tree, row, &GL_16, cond, scratch, phi_out,
            ),
            32 => eval_tree_linear_const::<32, LOCAL_OUT, true, R>(
                tree, row, &GL_32, cond, scratch, phi_out,
            ),
            _ => {
                if let Some(rule) = dynamic_rule.filter(|r| r.u.len() == tree_nq) {
                    eval_tree_linear_dynamic::<LOCAL_OUT, R>(
                        tree, row, rule, cond, scratch, phi_out,
                    )
                } else {
                    let fallback = compute_dynamic_gl_rule(tree_nq);
                    eval_tree_linear_dynamic::<LOCAL_OUT, R>(
                        tree, row, &fallback, cond, scratch, phi_out,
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

/// Pre-allocated per-thread workspace for zero-per-row-allocation SHAP pairwise interaction values.
#[derive(Clone, Debug)]
pub(crate) struct InteractionScratch {
    pub linear: LinearScratch,
    pub main_phi: Vec<f64>,
    pub phi_uncond: Vec<f64>,
    pub phi_in: Vec<f64>,
    pub phi_out: Vec<f64>,
}

impl InteractionScratch {
    /// Allocates reusable buffers for an ensemble with `num_outputs`, `n_features`, `max_depth`,
    /// `max_nq`, and `max_tree_features`.
    pub(crate) fn new(
        num_outputs: usize,
        n_features: usize,
        max_depth: usize,
        max_nq: usize,
        max_tree_features: usize,
    ) -> Self {
        let local_cap = max_tree_features.max(1);
        Self {
            linear: LinearScratch::new(max_depth, max_nq, max_tree_features),
            main_phi: vec![0.0_f64; num_outputs * n_features],
            phi_uncond: vec![0.0_f64; local_cap],
            phi_in: vec![0.0_f64; local_cap],
            phi_out: vec![0.0_f64; local_cap],
        }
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

    out.fill(0.0);
    for (k, &ev) in expected_values.iter().enumerate() {
        out[k * out_stride + p * p] = ev;
    }
    scratch.main_phi.fill(0.0);

    for (tree_idx, tree) in trees.iter().enumerate() {
        let u_t = tree.local_to_global.len();
        if u_t == 0 || tree.max_depth == 0 {
            continue;
        }
        let k = tree_idx % num_outputs;
        let out_k = &mut out[k * out_stride..k * out_stride + p * p];
        let main_k = &mut scratch.main_phi[k * p..(k + 1) * p];

        // 1. Unconditioned main attributions for this tree.
        scratch.phi_uncond[..u_t].fill(0.0);
        {
            let mut lin_ref = scratch.linear.as_ref_mut();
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
            main_k[gi_u32 as usize] += scratch.phi_uncond[li];
        }

        // Single-feature trees have zero off-diagonal pairwise interactions.
        if u_t < 2 {
            continue;
        }

        // 2. Conditioned Linear TreeSHAP for each distinct feature `j` present in `tree`.
        for (lj, &gj_u32) in tree.local_to_global.iter().enumerate() {
            let gj = gj_u32 as usize;
            scratch.phi_in[..u_t].fill(0.0);
            scratch.phi_out[..u_t].fill(0.0);

            {
                let mut lin_ref = scratch.linear.as_ref_mut();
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

    // 3. Symmetrize off-diagonals and set exact main-effect diagonals strictly on active features
    // so dummy features remain exact `0.0` (`to_bits() == 0`).
    for (k, active) in active_feats_per_output.iter().enumerate() {
        let out_k = &mut out[k * out_stride..k * out_stride + p * p];
        let main_k = &scratch.main_phi[k * p..(k + 1) * p];
        let n_active = active.len();

        for a in 0..n_active {
            let gi = active[a] as usize;
            for &gj_u32 in &active[a + 1..] {
                let gj = gj_u32 as usize;
                let sym = 0.5 * (out_k[gi * p + gj] + out_k[gj * p + gi]);
                out_k[gi * p + gj] = sym;
                out_k[gj * p + gi] = sym;
            }
        }

        for &gi_u32 in active {
            let gi = gi_u32 as usize;
            let mut off_sum = 0.0_f64;
            for &gj_u32 in active {
                let gj = gj_u32 as usize;
                if gj != gi {
                    off_sum += out_k[gi * p + gj];
                }
            }
            out_k[gi * p + gi] = main_k[gi] - off_sum;
        }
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
                LinearScratch::new(compiled.max_depth, nq, compiled.local_to_global.len());

            let x = [0.5, -0.1, 1.2, -1.5, 0.0, 0.9, -0.3, 2.0];
            let mut phi_pd = vec![0.0_f64; n_features];
            let mut phi_lin = vec![0.0_f64; n_features];

            if matches!(depth, 4 | 70) {
                // Force a dot-product error below the root in both dispatch paths.
                // Reuse this same scratch for the parity check below.
                let leaf = compiled.nodes[3];
                compiled.nodes[3] = TreeNode::leaf(f64::INFINITY, 1, 2);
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
                compiled.nodes[3] = leaf;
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
