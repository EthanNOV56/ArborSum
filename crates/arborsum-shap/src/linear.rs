//! Algorithm 2: Exact Gauss-Legendre Quadrature Linear TreeSHAP (`O(T * L * ceil(D / 2))`)
//! and Conditioned Linear TreeSHAP Pairwise Interactions (`O(T * U_f * L * ceil(D / 2))`).
//!
//! Resolves `M7-Trap-SHAP-03` by replacing ill-conditioned Vandermonde polynomial interpolation
//! (`kappa(V_D) ~ 2^(2D)`) with positive-weight Gauss-Legendre quadrature on `[0, 1]`
//! (`kappa = sum |w_q| / sum w_q = 1.0` across all depths `D >= 1`) and analytically cancelling
//! `z_prev * z_e` on hot-to-cold divergence edges (`delta_e[q] = -1 / ((1 - u_q) * g_prev)`).

use arborsum_core::Result;

use crate::routing::{CompiledShapTree, RowHandle, eval_node_goes_left_finite};

// ---------------------------------------------------------------------------
// Exact 53-bit Gauss-Legendre Quadrature Tables on [0, 1] for D <= 64
// ---------------------------------------------------------------------------

/// Precomputed Gauss-Legendre rule on `[0, 1]` storing full-precision `u`, `1 - u`, and `w`.
#[derive(Clone, Copy, Debug)]
struct FixedGlRule<const N: usize> {
    u: [f64; N],
    one_minus_u: [f64; N],
    w: [f64; N],
}

/// Expands the lower half (`u_half` in `(0, 0.5)`) of an even-order symmetric Gauss-Legendre rule
/// into full-precision `[u, 1 - u, w]` arrays without `1.0 - u_hi` cancellation near `u = 1`.
const fn expand_even_gl<const HALF: usize, const FULL: usize>(
    u_half: [f64; HALF],
    w_half: [f64; HALF],
) -> FixedGlRule<FULL> {
    let mut u = [0.0_f64; FULL];
    let mut one_minus_u = [0.0_f64; FULL];
    let mut w = [0.0_f64; FULL];
    let mut i = 0usize;
    while i < HALF {
        let u_lo = u_half[i];
        let u_hi = 1.0 - u_lo;
        let wi = w_half[i];
        u[i] = u_lo;
        one_minus_u[i] = u_hi;
        w[i] = wi;
        let mirror = FULL - 1 - i;
        u[mirror] = u_hi;
        one_minus_u[mirror] = u_lo;
        w[mirror] = wi;
        i += 1;
    }
    FixedGlRule { u, one_minus_u, w }
}

const GL_1: FixedGlRule<1> = FixedGlRule {
    u: [0.5],
    one_minus_u: [0.5],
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

    DynamicGlRule { u, one_minus_u, w }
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

/// Edge transition classification returned by edge preparation.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum EdgeAction {
    /// Subtree contributes exact `0.0` across all coalitions; prune immediately.
    Prune,
    /// Visit child, updating `feat_state` if unconditioned, with `delta_e == 0`.
    VisitNoDelta { mutated_state: bool },
    /// Visit child, updating `feat_state`, and accumulate `dot(delta_e, B_child)` on return.
    VisitWithDelta,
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
    local_feat: u32,
    global_feat: u32,
    saved_z: f64,
    saved_o: bool,
    go_left: bool,
    child_has_delta: bool,
    child_mutated_state: bool,
    left_pruned: bool,
    stage: u8,
}

impl LinearStackFrame {
    pub(crate) const EMPTY: Self = Self {
        node: 0,
        local_feat: 0,
        global_feat: 0,
        saved_z: 1.0,
        saved_o: true,
        go_left: false,
        child_has_delta: false,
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
    pub delta_buf: &'a mut [f64],
    pub feat_z: &'a mut [f64],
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
    delta_buf: Vec<f64>,
    feat_z: Vec<f64>,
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
            delta_buf: vec![0.0_f64; frames * stride],
            feat_z: vec![1.0_f64; feat_cap],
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
            delta_buf: &mut self.delta_buf,
            feat_z: &mut self.feat_z,
            feat_o: &mut self.feat_o,
            stack: &mut self.stack,
        }
    }
}

/// Prepares top-down product vector `p_child[0..NQ]` and edge multiplier `delta[0..NQ]` for
/// fixed compile-time quadrature order `NQ` (unrolling cleanly into SIMD registers).
#[allow(clippy::too_many_arguments)]
#[inline(always)]
fn prepare_edge_const<const NQ: usize>(
    rule: &FixedGlRule<NQ>,
    cond: FeatureCondition,
    local_feat: u32,
    z_e: f64,
    o_e: bool,
    saved_z: f64,
    saved_o: bool,
    p_parent: &[f64],
    p_child: &mut [f64],
    delta: &mut [f64],
    feat_z: &mut [f64],
    feat_o: &mut [bool],
) -> EdgeAction {
    match cond {
        FeatureCondition::InS(cf) if cf == local_feat => {
            if !o_e {
                return EdgeAction::Prune;
            }
            p_child[..NQ].copy_from_slice(&p_parent[..NQ]);
            return EdgeAction::VisitNoDelta {
                mutated_state: false,
            };
        }
        FeatureCondition::NotInS(cf) if cf == local_feat => {
            if z_e == 0.0 {
                return EdgeAction::Prune;
            }
            for q in 0..NQ {
                p_child[q] = p_parent[q] * z_e;
            }
            return EdgeAction::VisitNoDelta {
                mutated_state: false,
            };
        }
        _ => {}
    }

    let z_new = saved_z * z_e;
    let lf = local_feat as usize;

    if saved_o && o_e {
        // Case 1: Hot stays Hot.
        if saved_z == 1.0 {
            let one_minus_ze = 1.0 - z_e;
            for q in 0..NQ {
                let g_new = rule.one_minus_u[q] * z_e + rule.u[q];
                p_child[q] = p_parent[q] * g_new;
                delta[q] = one_minus_ze / g_new;
            }
        } else {
            let num = saved_z * (1.0 - z_e);
            for q in 0..NQ {
                let g_prev = rule.one_minus_u[q] * saved_z + rule.u[q];
                let g_new = rule.one_minus_u[q] * z_new + rule.u[q];
                p_child[q] = p_parent[q] * (g_new / g_prev);
                delta[q] = num / (g_new * g_prev);
            }
        }
        feat_z[lf] = z_new;
        feat_o[lf] = true;
        EdgeAction::VisitWithDelta
    } else if saved_o {
        // Case 2: Hot diverges to Cold (`o_e == false`), `z_prev * z_e` cancelled analytically!
        if z_new == 0.0 {
            return EdgeAction::Prune;
        }
        if saved_z == 1.0 {
            for q in 0..NQ {
                let omu = rule.one_minus_u[q];
                p_child[q] = p_parent[q] * (omu * z_e);
                delta[q] = -1.0 / omu;
            }
        } else {
            for q in 0..NQ {
                let omu = rule.one_minus_u[q];
                let g_prev = omu * saved_z + rule.u[q];
                let g_new = omu * z_new;
                p_child[q] = p_parent[q] * (g_new / g_prev);
                delta[q] = -1.0 / (omu * g_prev);
            }
        }
        feat_z[lf] = z_new;
        feat_o[lf] = false;
        EdgeAction::VisitWithDelta
    } else {
        // Case 3: Cold stays Cold (division-free, `delta_e == 0`).
        if z_new == 0.0 {
            return EdgeAction::Prune;
        }
        for q in 0..NQ {
            p_child[q] = p_parent[q] * z_e;
        }
        feat_z[lf] = z_new;
        feat_o[lf] = false;
        EdgeAction::VisitNoDelta {
            mutated_state: true,
        }
    }
}

/// Core iterative two-pass Gauss-Legendre Linear TreeSHAP kernel specialized for compile-time `NQ`.
fn eval_tree_linear_const<const NQ: usize, const LOCAL_OUT: bool, R: RowHandle>(
    tree: &CompiledShapTree,
    row: R,
    rule: &FixedGlRule<NQ>,
    cond: FeatureCondition,
    scratch: &mut LinearScratchRef<'_>,
    phi_out: &mut [f64],
) -> Result<()> {
    let nodes = &tree.nodes;
    let cat_bitsets = &tree.cat_bitsets;
    let r_left = &tree.r_left;
    let r_right = &tree.r_right;
    let local_feats = &tree.local_feat;
    let stride = scratch.stride;

    scratch.p_buf[..NQ].fill(1.0);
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
                    let p_slice = &scratch.p_buf[d_off..d_off + NQ];
                    let b_slice = &mut scratch.b_buf[d_off..d_off + NQ];
                    for q in 0..NQ {
                        b_slice[q] = (rule.w[q] * v) * p_slice[q];
                    }
                    stack_len -= 1;
                    continue;
                }

                let val = row.feature_f64(node.feature as usize);
                let go_left = match eval_node_goes_left_finite(node, cat_bitsets, val) {
                    Ok(gl) => gl,
                    Err(e) => {
                        for frame in scratch.stack[..depth].iter().rev() {
                            if frame.child_mutated_state {
                                let lf = frame.local_feat as usize;
                                scratch.feat_z[lf] = frame.saved_z;
                                scratch.feat_o[lf] = frame.saved_o;
                            }
                        }
                        return Err(e);
                    }
                };

                let lf = local_feats[node_idx];
                let saved_z = scratch.feat_z[lf as usize];
                let saved_o = scratch.feat_o[lf as usize];

                let c_off = (depth + 1) * stride;
                let (p_head, p_tail) = scratch.p_buf.split_at_mut(c_off);
                let p_parent = &p_head[d_off..d_off + NQ];
                let p_child = &mut p_tail[..NQ];
                let delta = &mut scratch.delta_buf[d_off..d_off + NQ];

                let action = prepare_edge_const(
                    rule,
                    cond,
                    lf,
                    r_left[node_idx],
                    go_left,
                    saved_z,
                    saved_o,
                    p_parent,
                    p_child,
                    delta,
                    scratch.feat_z,
                    scratch.feat_o,
                );

                let (left_pruned, has_delta, mutated) = match action {
                    EdgeAction::Prune => (true, false, false),
                    EdgeAction::VisitNoDelta { mutated_state } => (false, false, mutated_state),
                    EdgeAction::VisitWithDelta => (false, true, true),
                };

                let frame = &mut scratch.stack[depth];
                frame.local_feat = lf;
                frame.global_feat = node.feature;
                frame.saved_z = saved_z;
                frame.saved_o = saved_o;
                frame.go_left = go_left;
                frame.left_pruned = left_pruned;
                frame.child_has_delta = has_delta;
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
                if !top.left_pruned {
                    if top.child_mutated_state {
                        scratch.feat_z[lf as usize] = top.saved_z;
                        scratch.feat_o[lf as usize] = top.saved_o;
                    }
                    if top.child_has_delta {
                        let delta = &scratch.delta_buf[d_off..d_off + NQ];
                        let b_child = &scratch.b_buf[c_off..c_off + NQ];
                        let mut dot = 0.0_f64;
                        for q in 0..NQ {
                            dot += delta[q] * b_child[q];
                        }
                        let out_idx = if LOCAL_OUT {
                            lf as usize
                        } else {
                            top.global_feat as usize
                        };
                        phi_out[out_idx] += dot;
                    }
                    let (b_head, b_tail) = scratch.b_buf.split_at_mut(c_off);
                    b_head[d_off..d_off + NQ].copy_from_slice(&b_tail[..NQ]);
                } else {
                    for slot in &mut scratch.b_buf[d_off..d_off + NQ] {
                        *slot = 0.0;
                    }
                }

                let (p_head, p_tail) = scratch.p_buf.split_at_mut(c_off);
                let p_parent = &p_head[d_off..d_off + NQ];
                let p_child = &mut p_tail[..NQ];
                let delta = &mut scratch.delta_buf[d_off..d_off + NQ];

                let action = prepare_edge_const(
                    rule,
                    cond,
                    lf,
                    r_right[node_idx],
                    !top.go_left,
                    top.saved_z,
                    top.saved_o,
                    p_parent,
                    p_child,
                    delta,
                    scratch.feat_z,
                    scratch.feat_o,
                );

                match action {
                    EdgeAction::Prune => {
                        stack_len -= 1;
                    }
                    EdgeAction::VisitNoDelta { mutated_state } => {
                        let frame = &mut scratch.stack[depth];
                        frame.child_has_delta = false;
                        frame.child_mutated_state = mutated_state;
                        frame.stage = 2;
                        scratch.stack[stack_len] = LinearStackFrame {
                            node: node.right_child(),
                            ..LinearStackFrame::EMPTY
                        };
                        stack_len += 1;
                    }
                    EdgeAction::VisitWithDelta => {
                        let frame = &mut scratch.stack[depth];
                        frame.child_has_delta = true;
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
                if top.child_mutated_state {
                    scratch.feat_z[lf as usize] = top.saved_z;
                    scratch.feat_o[lf as usize] = top.saved_o;
                }
                if top.child_has_delta {
                    let delta = &scratch.delta_buf[d_off..d_off + NQ];
                    let b_child = &scratch.b_buf[c_off..c_off + NQ];
                    let mut dot = 0.0_f64;
                    for q in 0..NQ {
                        dot += delta[q] * b_child[q];
                    }
                    let out_idx = if LOCAL_OUT {
                        lf as usize
                    } else {
                        top.global_feat as usize
                    };
                    phi_out[out_idx] += dot;
                }
                let (b_head, b_tail) = scratch.b_buf.split_at_mut(c_off);
                let b_parent = &mut b_head[d_off..d_off + NQ];
                let b_child = &b_tail[..NQ];
                for q in 0..NQ {
                    b_parent[q] += b_child[q];
                }
                stack_len -= 1;
            }
        }
    }

    Ok(())
}

/// Dynamic-order fallback edge preparation for rare trees with `max_depth > 64` (`nq > 32`).
#[allow(clippy::too_many_arguments)]
#[inline]
fn prepare_edge_dynamic(
    rule: &DynamicGlRule,
    cond: FeatureCondition,
    local_feat: u32,
    z_e: f64,
    o_e: bool,
    saved_z: f64,
    saved_o: bool,
    p_parent: &[f64],
    p_child: &mut [f64],
    delta: &mut [f64],
    feat_z: &mut [f64],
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
            for q in 0..nq {
                p_child[q] = p_parent[q] * z_e;
            }
            return EdgeAction::VisitNoDelta {
                mutated_state: false,
            };
        }
        _ => {}
    }

    let z_new = saved_z * z_e;
    let lf = local_feat as usize;

    if saved_o && o_e {
        if saved_z == 1.0 {
            let one_minus_ze = 1.0 - z_e;
            for q in 0..nq {
                let g_new = rule.one_minus_u[q] * z_e + rule.u[q];
                p_child[q] = p_parent[q] * g_new;
                delta[q] = one_minus_ze / g_new;
            }
        } else {
            let num = saved_z * (1.0 - z_e);
            for q in 0..nq {
                let g_prev = rule.one_minus_u[q] * saved_z + rule.u[q];
                let g_new = rule.one_minus_u[q] * z_new + rule.u[q];
                p_child[q] = p_parent[q] * (g_new / g_prev);
                delta[q] = num / (g_new * g_prev);
            }
        }
        feat_z[lf] = z_new;
        feat_o[lf] = true;
        EdgeAction::VisitWithDelta
    } else if saved_o {
        if z_new == 0.0 {
            return EdgeAction::Prune;
        }
        if saved_z == 1.0 {
            for q in 0..nq {
                let omu = rule.one_minus_u[q];
                p_child[q] = p_parent[q] * (omu * z_e);
                delta[q] = -1.0 / omu;
            }
        } else {
            for q in 0..nq {
                let omu = rule.one_minus_u[q];
                let g_prev = omu * saved_z + rule.u[q];
                let g_new = omu * z_new;
                p_child[q] = p_parent[q] * (g_new / g_prev);
                delta[q] = -1.0 / (omu * g_prev);
            }
        }
        feat_z[lf] = z_new;
        feat_o[lf] = false;
        EdgeAction::VisitWithDelta
    } else {
        if z_new == 0.0 {
            return EdgeAction::Prune;
        }
        for q in 0..nq {
            p_child[q] = p_parent[q] * z_e;
        }
        feat_z[lf] = z_new;
        feat_o[lf] = false;
        EdgeAction::VisitNoDelta {
            mutated_state: true,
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
    let nodes = &tree.nodes;
    let cat_bitsets = &tree.cat_bitsets;
    let r_left = &tree.r_left;
    let r_right = &tree.r_right;
    let local_feats = &tree.local_feat;
    let stride = scratch.stride;

    scratch.p_buf[..nq].fill(1.0);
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
                        b_slice[q] = (rule.w[q] * v) * p_slice[q];
                    }
                    stack_len -= 1;
                    continue;
                }

                let val = row.feature_f64(node.feature as usize);
                let go_left = match eval_node_goes_left_finite(node, cat_bitsets, val) {
                    Ok(gl) => gl,
                    Err(e) => {
                        for frame in scratch.stack[..depth].iter().rev() {
                            if frame.child_mutated_state {
                                let lf = frame.local_feat as usize;
                                scratch.feat_z[lf] = frame.saved_z;
                                scratch.feat_o[lf] = frame.saved_o;
                            }
                        }
                        return Err(e);
                    }
                };

                let lf = local_feats[node_idx];
                let saved_z = scratch.feat_z[lf as usize];
                let saved_o = scratch.feat_o[lf as usize];

                let c_off = (depth + 1) * stride;
                let (p_head, p_tail) = scratch.p_buf.split_at_mut(c_off);
                let p_parent = &p_head[d_off..d_off + nq];
                let p_child = &mut p_tail[..nq];
                let delta = &mut scratch.delta_buf[d_off..d_off + nq];

                let action = prepare_edge_dynamic(
                    rule,
                    cond,
                    lf,
                    r_left[node_idx],
                    go_left,
                    saved_z,
                    saved_o,
                    p_parent,
                    p_child,
                    delta,
                    scratch.feat_z,
                    scratch.feat_o,
                );

                let (left_pruned, has_delta, mutated) = match action {
                    EdgeAction::Prune => (true, false, false),
                    EdgeAction::VisitNoDelta { mutated_state } => (false, false, mutated_state),
                    EdgeAction::VisitWithDelta => (false, true, true),
                };

                let frame = &mut scratch.stack[depth];
                frame.local_feat = lf;
                frame.global_feat = node.feature;
                frame.saved_z = saved_z;
                frame.saved_o = saved_o;
                frame.go_left = go_left;
                frame.left_pruned = left_pruned;
                frame.child_has_delta = has_delta;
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
                if !top.left_pruned {
                    if top.child_mutated_state {
                        scratch.feat_z[lf as usize] = top.saved_z;
                        scratch.feat_o[lf as usize] = top.saved_o;
                    }
                    if top.child_has_delta {
                        let delta = &scratch.delta_buf[d_off..d_off + nq];
                        let b_child = &scratch.b_buf[c_off..c_off + nq];
                        let mut dot = 0.0_f64;
                        for q in 0..nq {
                            dot += delta[q] * b_child[q];
                        }
                        let out_idx = if LOCAL_OUT {
                            lf as usize
                        } else {
                            top.global_feat as usize
                        };
                        phi_out[out_idx] += dot;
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
                let delta = &mut scratch.delta_buf[d_off..d_off + nq];

                let action = prepare_edge_dynamic(
                    rule,
                    cond,
                    lf,
                    r_right[node_idx],
                    !top.go_left,
                    top.saved_z,
                    top.saved_o,
                    p_parent,
                    p_child,
                    delta,
                    scratch.feat_z,
                    scratch.feat_o,
                );

                match action {
                    EdgeAction::Prune => {
                        stack_len -= 1;
                    }
                    EdgeAction::VisitNoDelta { mutated_state } => {
                        let frame = &mut scratch.stack[depth];
                        frame.child_has_delta = false;
                        frame.child_mutated_state = mutated_state;
                        frame.stage = 2;
                        scratch.stack[stack_len] = LinearStackFrame {
                            node: node.right_child(),
                            ..LinearStackFrame::EMPTY
                        };
                        stack_len += 1;
                    }
                    EdgeAction::VisitWithDelta => {
                        let frame = &mut scratch.stack[depth];
                        frame.child_has_delta = true;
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
                if top.child_mutated_state {
                    scratch.feat_z[lf as usize] = top.saved_z;
                    scratch.feat_o[lf as usize] = top.saved_o;
                }
                if top.child_has_delta {
                    let delta = &scratch.delta_buf[d_off..d_off + nq];
                    let b_child = &scratch.b_buf[c_off..c_off + nq];
                    let mut dot = 0.0_f64;
                    for q in 0..nq {
                        dot += delta[q] * b_child[q];
                    }
                    let out_idx = if LOCAL_OUT {
                        lf as usize
                    } else {
                        top.global_feat as usize
                    };
                    phi_out[out_idx] += dot;
                }
                let (b_head, b_tail) = scratch.b_buf.split_at_mut(c_off);
                let b_parent = &mut b_head[d_off..d_off + nq];
                let b_child = &b_tail[..nq];
                for q in 0..nq {
                    b_parent[q] += b_child[q];
                }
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
    match quadrature_order_for_depth(tree.max_depth) {
        1 => eval_tree_linear_const::<1, LOCAL_OUT, R>(tree, row, &GL_1, cond, scratch, phi_out),
        2 => eval_tree_linear_const::<2, LOCAL_OUT, R>(tree, row, &GL_2, cond, scratch, phi_out),
        4 => eval_tree_linear_const::<4, LOCAL_OUT, R>(tree, row, &GL_4, cond, scratch, phi_out),
        8 => eval_tree_linear_const::<8, LOCAL_OUT, R>(tree, row, &GL_8, cond, scratch, phi_out),
        16 => eval_tree_linear_const::<16, LOCAL_OUT, R>(tree, row, &GL_16, cond, scratch, phi_out),
        32 => eval_tree_linear_const::<32, LOCAL_OUT, R>(tree, row, &GL_32, cond, scratch, phi_out),
        _ => {
            if let Some(rule) = dynamic_rule {
                eval_tree_linear_dynamic::<LOCAL_OUT, R>(tree, row, rule, cond, scratch, phi_out)
            } else {
                let fallback = compute_dynamic_gl_rule(quadrature_order_for_depth(tree.max_depth));
                eval_tree_linear_dynamic::<LOCAL_OUT, R>(
                    tree, row, &fallback, cond, scratch, phi_out,
                )
            }
        }
    }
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
            let compiled = compile_tree_from_stats(&tree, 0, CoverSource::SumHess).expect("comp");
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
