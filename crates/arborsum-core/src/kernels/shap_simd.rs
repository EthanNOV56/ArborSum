//! Isolated L0 SIMD kernels (`Scalar`, `AVX2+FMA`, `AVX-512`) for exact TreeSHAP.
//!
//! All `unsafe` SIMD intrinsics for TreeSHAP are strictly confined to this module so
//! `arborsum-shap` remains `#![forbid(unsafe_code)]`.
//!
//! # Guarantees
//! - **Single-entry `#[target_feature]` regions** for whole-tree flat and oblivious walks
//!   to avoid per-edge `vzeroupper` / ABI overhead.
//! - **Cross-ISA numerical parity contract (`Scalar` vs `AVX2+FMA` vs `AVX-512`):**
//!   - **Strict `0`-ULP bit identity (zero-FMA, identical lane reduction tree):**
//!     [`eval_linear_hot_tree_simd`] (`NQ in {1, 2, 4, 8}`),
//!     [`eval_linear_hot_interactions_simd`] (`NQ in {1, 2, 4, 8}`),
//!     [`shap_quad_hadamard_into`], [`shap_quad_scale_mul_into`], [`shap_quad_scale_into`],
//!     [`shap_quad_add_in_place`], [`shap_vec_outer_init`], [`pd_poly_extend_cold`], and
//!     [`shap_inter_propagate_ancestors`] for `nq in {1, 2, 4, 8}`.
//!   - **`<= 1e-14` relative tolerance (FMA-fused or SIMD-width-dependent reduction order):**
//!     [`eval_oblivious_linear_vec_simd`], [`shap_vec_contract_quad_add`] (`0`-ULP for `nq == 1`,
//!     `<= 1e-14` relative for `nq >= 2` due to vertical SIMD FMAs),
//!     [`shap_quad_dot_checked`] (`0`-ULP `Scalar == Avx2`, `<= 1e-14` relative vs `Avx512`
//!     8-wide reduction), [`pd_poly_extend_hot`], [`pd_poly_unwind_single`],
//!     [`pd_fused_leaf_weights`], [`pd_accumulate_unwound_leaf_scalar`],
//!     [`pd_accumulate_unwound_leaf_vec`] (hardware FMA for `m >= 8`; `0`-ULP for `m < 8`),
//!     [`shap_inter_propagate_ancestors`] (`nq >= 16`), and active diagonal recovery in
//!     [`finalize_interactions_matrix_simd`] (4-wide AVX2 vs 8-wide AVX-512 row sum).
//! - **Output-contiguous `[q * k_dim + k]`** vector-leaf layouts with `K in {2, 3, 4, 7}`
//!   register specializations (including `K = 7` in a single `0x7F`-masked AVX-512 ZMM).
//! - **Bit-exact `0.00e0` symmetry** (`out[i * p + j].to_bits() == out[j * p + i].to_bits()`),
//!   `0`-ULP off-diagonals, and exact `+0.0` (`to_bits() == 0`) on inactive dummy features in
//!   [`finalize_interactions_matrix_simd`].
//! - **Strict Miri Provenance** (`-Zmiri-strict-provenance`) with zero out-of-bounds tail
//!   overhangs and at most ONE unsafe operation per `unsafe` block.

#![deny(unsafe_code)]

use crate::error::{ArborError, Result};
use crate::kernels::dot;
use crate::kernels::histogram::{KernelBackend, is_avx512_available};

// ---------------------------------------------------------------------------
// Public Constants & Data Types
// ---------------------------------------------------------------------------

/// Flag on [`LinearSimdNode`]: route missing (`NaN`) values to the left child.
pub const LIN_SIMD_FLAG_DEFAULT_LEFT: u8 = 1 << 0;
/// Flag on [`LinearSimdNode`]: numerical comparison is strict `<` instead of `<=`.
pub const LIN_SIMD_FLAG_STRICT_LT: u8 = 1 << 1;
/// Flag on [`LinearSimdNode`]: left child cover product `z_new == 0.0` (prune cold edge).
pub const LIN_SIMD_FLAG_LEFT_Z_ZERO: u8 = 1 << 2;
/// Flag on [`LinearSimdNode`]: right child cover product `z_new == 0.0` (prune cold edge).
pub const LIN_SIMD_FLAG_RIGHT_Z_ZERO: u8 = 1 << 3;

/// Cache-compact pre-flattened pure-numerical internal node for zero-division Gauss-Legendre
/// Linear TreeSHAP.
#[repr(C)]
#[derive(Clone, Copy, Debug)]
pub struct LinearSimdNode<const NQ: usize> {
    pub threshold: f64,
    pub r_child: [f64; 2],
    pub leaf_val: [f64; 2],
    pub hot_p_mult: [[f64; NQ]; 2],
    pub hot_delta: [[f64; NQ]; 2],
    /// Compact child internal-node indices; `u32::MAX` denotes a terminal leaf using `leaf_val[dir]`.
    pub child: [u32; 2],
    pub feature: u32,
    /// Offset into `rep_cold_quad`, or `u32::MAX` when unrepeated (`saved_z == 1.0`).
    pub rep_offset: u32,
    pub local_feat: u16,
    pub flags: u8,
}

impl<const NQ: usize> LinearSimdNode<NQ> {
    /// Evaluates pure-numerical split direction (`true` => left child, `false` => right child).
    #[inline(always)]
    pub fn eval_goes_left(&self, raw_val: f64) -> bool {
        let cmp = if (self.flags & LIN_SIMD_FLAG_STRICT_LT) != 0 {
            raw_val < self.threshold
        } else {
            raw_val <= self.threshold
        };
        cmp | (((self.flags & LIN_SIMD_FLAG_DEFAULT_LEFT) != 0) & raw_val.is_nan())
    }
}

/// Read-only Gauss-Legendre quadrature rule on `[0, 1]` of fixed order `NQ`.
#[repr(C)]
#[derive(Clone, Copy, Debug)]
pub struct FixedGlSimdRule<const NQ: usize> {
    pub u: [f64; NQ],
    pub one_minus_u: [f64; NQ],
    pub neg_inv_one_minus_u: [f64; NQ],
    pub w: [f64; NQ],
}

/// Borrowed descriptor for a compiled [`crate::ObliviousTree`] in Linear TreeSHAP
/// (`depth in 1..=16`, `NQ in {1, 2, 4, 8}`).
#[derive(Clone, Copy, Debug)]
pub struct ObliviousLinearSimdView<'a> {
    pub depth: usize,
    pub level_local_feat: &'a [u32],
    /// Leaf vector values of length `(1 << depth) * k_dim`.
    pub leaf_values: &'a [f64],
    /// Left child cover ratios of length `(1 << depth) - 1`.
    pub r_left: &'a [f64],
    /// Right child cover ratios of length `(1 << depth) - 1`.
    pub r_right: &'a [f64],
    /// Per-internal-node flags: bit 0 = `LEFT_Z_ZERO`, bit 1 = `RIGHT_Z_ZERO`.
    pub node_flags: &'a [u8],
    /// Precomputed hot quadrature tables of length `((1 << depth) - 1) * 4 * nq`.
    pub hot_quad: &'a [f64],
    /// Per-internal-node offsets into `rep_cold_quad` (`u32::MAX` if unrepeated).
    pub rep_offset: &'a [u32],
    /// Repeated-feature cold quadrature table (stride `1 + 2 * nq` per entry).
    pub rep_cold_quad: &'a [f64],
}

/// Conditioned feature mode for exact pairwise SHAP interactions.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ShapFeatureCond {
    None,
    InS(u32),
    NotInS(u32),
}

/// Execution backend for bitmask-batched Interventional TreeSHAP leaf popcount kernels.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ShapPopcntBackend {
    Auto,
    Scalar,
    Avx2,
    Avx512Vpopcntdq,
}

// ---------------------------------------------------------------------------
// Internal Runtime Feature Detection & Fixed Gauss-Legendre Rules (D <= 16)
// ---------------------------------------------------------------------------

const OBLIVIOUS_EDGE_FLAG_LEFT_Z_ZERO: u8 = 1 << 0;
const OBLIVIOUS_EDGE_FLAG_RIGHT_Z_ZERO: u8 = 1 << 1;

/// Exact ancestor stack capacity for pre-flattened `LinearSimdNode<NQ>` (`NQ in {1, 2, 4, 8}`,
/// strictly built for `max_depth <= 16`). Keeping this at `17` instead of `65` shrinks per-call
/// stack zeroing on `NQ = 4` from `4,680 B` down to `680 B` (preventing L1d SMT thrash).
const HOT_INTER_MAX_ANC: usize = 17;

const fn expand_even_gl_simd<const HALF: usize, const FULL: usize>(
    u_half: [f64; HALF],
    w_half: [f64; HALF],
) -> FixedGlSimdRule<FULL> {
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
    FixedGlSimdRule {
        u,
        one_minus_u,
        neg_inv_one_minus_u,
        w,
    }
}

const GL_SIMD_1: FixedGlSimdRule<1> = FixedGlSimdRule {
    u: [0.5],
    one_minus_u: [0.5],
    neg_inv_one_minus_u: [-2.0],
    w: [1.0],
};

const GL_SIMD_2: FixedGlSimdRule<2> = expand_even_gl_simd([2.113_248_654_051_871e-1], [0.5]);

const GL_SIMD_4: FixedGlSimdRule<4> = expand_even_gl_simd(
    [6.943_184_420_297_371e-2, 3.300_094_782_075_718_7e-1],
    [1.739_274_225_687_269_2e-1, 3.260_725_774_312_730_5e-1],
);

const GL_SIMD_8: FixedGlSimdRule<8> = expand_even_gl_simd(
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

/// Returns `true` when the executing `x86_64` CPU supports both AVX2 and FMA at runtime.
#[inline]
pub fn is_shap_avx2_fma_available() -> bool {
    #[cfg(target_arch = "x86_64")]
    {
        std::arch::is_x86_feature_detected!("avx2") && std::arch::is_x86_feature_detected!("fma")
    }
    #[cfg(not(target_arch = "x86_64"))]
    {
        false
    }
}

/// Returns `true` when the executing `x86_64` CPU supports AVX-512 (`avx512f+avx512vl+avx512dq`)
/// together with `avx512vpopcntdq` at runtime.
#[inline]
pub fn is_shap_avx512_vpopcntdq_available() -> bool {
    #[cfg(target_arch = "x86_64")]
    {
        is_avx512_available() && std::arch::is_x86_feature_detected!("avx512vpopcntdq")
    }
    #[cfg(not(target_arch = "x86_64"))]
    {
        false
    }
}

/// Resolves a [`ShapPopcntBackend`] for interventional bitmask popcount kernels without erroring
/// (falling back to `Scalar` if an explicit ISA is unavailable on the host).
#[inline]
pub fn resolve_shap_popcnt_backend(backend: ShapPopcntBackend) -> ShapPopcntBackend {
    match backend {
        ShapPopcntBackend::Auto => {
            if is_shap_avx512_vpopcntdq_available() {
                ShapPopcntBackend::Avx512Vpopcntdq
            } else if is_shap_avx2_fma_available() {
                ShapPopcntBackend::Avx2
            } else {
                ShapPopcntBackend::Scalar
            }
        }
        ShapPopcntBackend::Scalar => ShapPopcntBackend::Scalar,
        ShapPopcntBackend::Avx2 => {
            if is_shap_avx2_fma_available() {
                ShapPopcntBackend::Avx2
            } else {
                ShapPopcntBackend::Scalar
            }
        }
        ShapPopcntBackend::Avx512Vpopcntdq => {
            if is_shap_avx512_vpopcntdq_available() {
                ShapPopcntBackend::Avx512Vpopcntdq
            } else {
                ShapPopcntBackend::Scalar
            }
        }
    }
}

/// Resolves a [`KernelBackend`] for SHAP SIMD kernels without erroring (falls back to `Scalar`
/// if an explicit ISA is requested on a host lacking it).
#[inline]
pub fn resolve_shap_backend(backend: KernelBackend) -> KernelBackend {
    match backend {
        KernelBackend::Auto => {
            if is_avx512_available() {
                KernelBackend::Avx512
            } else if is_shap_avx2_fma_available() {
                KernelBackend::Avx2
            } else {
                KernelBackend::Scalar
            }
        }
        KernelBackend::Scalar => KernelBackend::Scalar,
        KernelBackend::Avx2 => {
            if is_shap_avx2_fma_available() {
                KernelBackend::Avx2
            } else {
                KernelBackend::Scalar
            }
        }
        KernelBackend::Avx512 => {
            if is_avx512_available() {
                KernelBackend::Avx512
            } else {
                KernelBackend::Scalar
            }
        }
    }
}

/// Resolves a [`KernelBackend`] for fallible SHAP SIMD kernels, returning
/// [`ArborError::InvalidConfig`] when an explicit ISA is unavailable on the host.
#[inline]
fn resolve_shap_backend_checked(backend: KernelBackend) -> Result<KernelBackend> {
    match backend {
        KernelBackend::Auto => Ok(resolve_shap_backend(KernelBackend::Auto)),
        KernelBackend::Scalar => Ok(KernelBackend::Scalar),
        KernelBackend::Avx2 => {
            if is_shap_avx2_fma_available() {
                Ok(KernelBackend::Avx2)
            } else {
                Err(ArborError::InvalidConfig {
                    field: "backend",
                    reason: "KernelBackend::Avx2 requested, but runtime AVX2+FMA is unavailable"
                        .to_string(),
                })
            }
        }
        KernelBackend::Avx512 => {
            if is_avx512_available() {
                Ok(KernelBackend::Avx512)
            } else {
                Err(ArborError::InvalidConfig {
                    field: "backend",
                    reason: "KernelBackend::Avx512 requested, but runtime AVX-512 (avx512f+avx512vl+avx512dq) is unavailable"
                        .to_string(),
                })
            }
        }
    }
}

#[inline]
const fn oblivious_quadrature_order(depth: usize) -> usize {
    match depth {
        0..=2 => 1,
        3..=4 => 2,
        5..=8 => 4,
        _ => 8,
    }
}

// ---------------------------------------------------------------------------
// Scalar Reference Implementations (100% Safe Rust, Zero FMA in Quadrature)
// ---------------------------------------------------------------------------

mod scalar {
    use super::*;

    /// Exact zero-FMA quadrature contraction matching the AVX2 & AVX-512 lane reduction tree
    /// bit-for-bit (`0`-ULP) for `NQ in {1, 2, 4, 8}`.
    #[inline(always)]
    pub(super) fn contract_quad_exact<const NQ: usize>(delta: &[f64], b: &[f64; NQ]) -> f64 {
        let d = &delta[..NQ];
        if NQ == 8 {
            let s0 = d[0] * b[0] + d[4] * b[4];
            let s1 = d[1] * b[1] + d[5] * b[5];
            let s2 = d[2] * b[2] + d[6] * b[6];
            let s3 = d[3] * b[3] + d[7] * b[7];
            (s0 + s1) + (s2 + s3)
        } else if NQ == 4 {
            (d[0] * b[0] + d[1] * b[1]) + (d[2] * b[2] + d[3] * b[3])
        } else if NQ == 2 {
            d[0] * b[0] + d[1] * b[1]
        } else if NQ == 1 {
            d[0] * b[0]
        } else {
            let mut s0 = 0.0_f64;
            let mut s1 = 0.0_f64;
            let mut s2 = 0.0_f64;
            let mut s3 = 0.0_f64;
            let mut q = 0usize;
            while q + 4 <= NQ {
                s0 += d[q] * b[q];
                s1 += d[q + 1] * b[q + 1];
                s2 += d[q + 2] * b[q + 2];
                s3 += d[q + 3] * b[q + 3];
                q += 4;
            }
            let mut sum = (s0 + s1) + (s2 + s3);
            while q < NQ {
                sum += d[q] * b[q];
                q += 1;
            }
            sum
        }
    }

    /// Exact zero-FMA quadrature sum matching the AVX2 & AVX-512 lane reduction tree
    /// bit-for-bit (`0`-ULP) for `NQ in {1, 2, 4, 8}`.
    #[inline(always)]
    pub(super) fn sum_quad_exact<const NQ: usize>(v: &[f64; NQ]) -> f64 {
        if NQ == 8 {
            let s0 = v[0] + v[4];
            let s1 = v[1] + v[5];
            let s2 = v[2] + v[6];
            let s3 = v[3] + v[7];
            (s0 + s1) + (s2 + s3)
        } else if NQ == 4 {
            (v[0] + v[1]) + (v[2] + v[3])
        } else if NQ == 2 {
            v[0] + v[1]
        } else if NQ == 1 {
            v[0]
        } else {
            let mut sum = 0.0_f64;
            for &x in v {
                sum += x;
            }
            sum
        }
    }

    struct HotCtx<'a, const NQ: usize> {
        nodes: &'a [LinearSimdNode<NQ>],
        rep_cold_quad: &'a [f64],
        rule: &'a FixedGlSimdRule<NQ>,
        x_local: &'a [f64],
    }

    #[allow(clippy::too_many_arguments)]
    #[inline(always)]
    fn eval_hot_cold_stay_cold<const NQ: usize, const LOCAL_OUT: bool>(
        ctx: &HotCtx<'_, NQ>,
        child_id: u32,
        leaf_val: f64,
        z_e: f64,
        z_zero: bool,
        feat_o: u64,
        p_parent: &[f64; NQ],
        b_out: &mut [f64; NQ],
        phi_out: &mut [f64],
    ) {
        if z_zero {
            *b_out = [0.0_f64; NQ];
            return;
        }
        if child_id == u32::MAX {
            let vz = leaf_val * z_e;
            for q in 0..NQ {
                b_out[q] = p_parent[q] * vz;
            }
        } else {
            let mut p_child = [0.0_f64; NQ];
            for q in 0..NQ {
                p_child[q] = p_parent[q] * z_e;
            }
            eval_hot_node::<NQ, LOCAL_OUT, true>(
                ctx,
                child_id as usize,
                feat_o,
                &p_child,
                b_out,
                phi_out,
            );
        }
    }

    fn eval_hot_node<const NQ: usize, const LOCAL_OUT: bool, const HAS_REP: bool>(
        ctx: &HotCtx<'_, NQ>,
        id: usize,
        feat_o: u64,
        p_node: &[f64; NQ],
        b_out: &mut [f64; NQ],
        phi_out: &mut [f64],
    ) {
        let n = &ctx.nodes[id];
        let lf = usize::from(n.local_feat);

        if HAS_REP && ((feat_o >> lf) & 1) == 0 {
            eval_hot_cold_stay_cold::<NQ, LOCAL_OUT>(
                ctx,
                n.child[0],
                n.leaf_val[0],
                n.r_child[0],
                (n.flags & LIN_SIMD_FLAG_LEFT_Z_ZERO) != 0,
                feat_o,
                p_node,
                b_out,
                phi_out,
            );
            let mut b_right = [0.0_f64; NQ];
            eval_hot_cold_stay_cold::<NQ, LOCAL_OUT>(
                ctx,
                n.child[1],
                n.leaf_val[1],
                n.r_child[1],
                (n.flags & LIN_SIMD_FLAG_RIGHT_Z_ZERO) != 0,
                feat_o,
                p_node,
                &mut b_right,
                phi_out,
            );
            for q in 0..NQ {
                b_out[q] += b_right[q];
            }
            return;
        }

        let val = ctx.x_local[lf];
        let hot_dir = usize::from(!n.eval_goes_left(val));
        let cold_dir = hot_dir ^ 1;
        let out_idx = if LOCAL_OUT { lf } else { n.feature as usize };

        let hot_child = n.child[hot_dir];
        let cold_child = n.child[cold_dir];
        let hot_p_mult = &n.hot_p_mult[hot_dir];
        let z_cold = n.r_child[cold_dir];
        let cold_z_zero = ((n.flags >> (2 + cold_dir)) & 1) != 0;

        if (!HAS_REP || n.rep_offset == u32::MAX) && (hot_child & cold_child) == u32::MAX {
            let hot_val = n.leaf_val[hot_dir];
            for q in 0..NQ {
                b_out[q] = (p_node[q] * hot_p_mult[q]) * hot_val;
            }
            let mut phi_delta = contract_quad_exact::<NQ>(&n.hot_delta[hot_dir], b_out);
            if !cold_z_zero {
                let vz = n.leaf_val[cold_dir] * z_cold;
                let mut pvz = [0.0_f64; NQ];
                for q in 0..NQ {
                    let t = p_node[q] * vz;
                    pvz[q] = t;
                    b_out[q] += t * ctx.rule.one_minus_u[q];
                }
                phi_delta -= sum_quad_exact::<NQ>(&pvz);
            }
            phi_out[out_idx] += phi_delta;
            return;
        }

        if hot_child == u32::MAX {
            let hot_val = n.leaf_val[hot_dir];
            for q in 0..NQ {
                b_out[q] = (p_node[q] * hot_p_mult[q]) * hot_val;
            }
        } else {
            let mut p_child = [0.0_f64; NQ];
            for q in 0..NQ {
                p_child[q] = p_node[q] * hot_p_mult[q];
            }
            eval_hot_node::<NQ, LOCAL_OUT, HAS_REP>(
                ctx,
                hot_child as usize,
                feat_o,
                &p_child,
                b_out,
                phi_out,
            );
        }
        let mut phi_delta = contract_quad_exact::<NQ>(&n.hot_delta[hot_dir], b_out);

        if cold_z_zero {
            phi_out[out_idx] += phi_delta;
            return;
        }

        let cold_feat_o = if HAS_REP {
            feat_o & !(1u64 << lf)
        } else {
            feat_o
        };

        if !HAS_REP || n.rep_offset == u32::MAX {
            if cold_child == u32::MAX {
                let vz = n.leaf_val[cold_dir] * z_cold;
                let mut pvz = [0.0_f64; NQ];
                for q in 0..NQ {
                    let t = p_node[q] * vz;
                    pvz[q] = t;
                    b_out[q] += t * ctx.rule.one_minus_u[q];
                }
                phi_delta -= sum_quad_exact::<NQ>(&pvz);
            } else {
                let mut p_child = [0.0_f64; NQ];
                for q in 0..NQ {
                    p_child[q] = (p_node[q] * z_cold) * ctx.rule.one_minus_u[q];
                }
                let mut b_cold = [0.0_f64; NQ];
                eval_hot_node::<NQ, LOCAL_OUT, HAS_REP>(
                    ctx,
                    cold_child as usize,
                    cold_feat_o,
                    &p_child,
                    &mut b_cold,
                    phi_out,
                );
                phi_delta += contract_quad_exact::<NQ>(&ctx.rule.neg_inv_one_minus_u, &b_cold);
                for q in 0..NQ {
                    b_out[q] += b_cold[q];
                }
            }
        } else {
            let off = n.rep_offset as usize;
            let z_new = ctx.rep_cold_quad[off] * z_cold;
            let cold_p_scale = &ctx.rep_cold_quad[off + 1..off + 1 + NQ];
            let delta_cold = &ctx.rep_cold_quad[off + 1 + NQ..off + 1 + 2 * NQ];
            let mut b_cold = [0.0_f64; NQ];
            if cold_child == u32::MAX {
                let vz_new = z_new * n.leaf_val[cold_dir];
                for q in 0..NQ {
                    b_cold[q] = (p_node[q] * vz_new) * cold_p_scale[q];
                }
            } else {
                let mut p_child = [0.0_f64; NQ];
                for q in 0..NQ {
                    p_child[q] = (p_node[q] * z_new) * cold_p_scale[q];
                }
                eval_hot_node::<NQ, LOCAL_OUT, true>(
                    ctx,
                    cold_child as usize,
                    cold_feat_o,
                    &p_child,
                    &mut b_cold,
                    phi_out,
                );
            }
            phi_delta += contract_quad_exact::<NQ>(delta_cold, &b_cold);
            for q in 0..NQ {
                b_out[q] += b_cold[q];
            }
        }

        phi_out[out_idx] += phi_delta;
    }

    #[allow(clippy::too_many_arguments)]
    pub(super) fn eval_linear_hot_tree<const NQ: usize>(
        nodes: &[LinearSimdNode<NQ>],
        rep_cold_quad: &[f64],
        self_nested_mask: u64,
        rule: &FixedGlSimdRule<NQ>,
        x_local: &[f64],
        local_out: bool,
        phi_out: &mut [f64],
    ) {
        if nodes.is_empty() {
            return;
        }
        let ctx = HotCtx {
            nodes,
            rep_cold_quad,
            rule,
            x_local,
        };
        let mut b_root = [0.0_f64; NQ];
        match (local_out, self_nested_mask != 0) {
            (false, false) => {
                eval_hot_node::<NQ, false, false>(&ctx, 0, u64::MAX, &rule.w, &mut b_root, phi_out);
            }
            (false, true) => {
                eval_hot_node::<NQ, false, true>(&ctx, 0, u64::MAX, &rule.w, &mut b_root, phi_out);
            }
            (true, false) => {
                eval_hot_node::<NQ, true, false>(&ctx, 0, u64::MAX, &rule.w, &mut b_root, phi_out);
            }
            (true, true) => {
                eval_hot_node::<NQ, true, true>(&ctx, 0, u64::MAX, &rule.w, &mut b_root, phi_out);
            }
        }
    }

    struct HotBatch4Ctx<'a, const NQ: usize> {
        nodes: &'a [LinearSimdNode<NQ>],
        rep_cold_quad: &'a [f64],
        rule: &'a FixedGlSimdRule<NQ>,
        x_local_batch4: &'a [[f64; 4]],
    }

    #[allow(clippy::too_many_arguments)]
    #[inline(always)]
    fn eval_hot_batch4_cold<const NQ: usize, const LOCAL_OUT: bool>(
        ctx: &HotBatch4Ctx<'_, NQ>,
        child_id: u32,
        leaf_val: f64,
        z_e: f64,
        z_zero: bool,
        group_mask: u8,
        feat_o: u64,
        p_parent: &[f64; NQ],
        b_outs: &mut [[f64; NQ]; 4],
        phi_outs: &mut [&mut [f64]; 4],
    ) {
        if z_zero {
            let mut m = group_mask;
            while m != 0 {
                let r = m.trailing_zeros() as usize;
                m &= m - 1;
                b_outs[r] = [0.0_f64; NQ];
            }
            return;
        }
        if child_id == u32::MAX {
            let vz = leaf_val * z_e;
            let mut b_leaf = [0.0_f64; NQ];
            for q in 0..NQ {
                b_leaf[q] = p_parent[q] * vz;
            }
            let mut m = group_mask;
            while m != 0 {
                let r = m.trailing_zeros() as usize;
                m &= m - 1;
                b_outs[r] = b_leaf;
            }
        } else {
            let mut p_child = [0.0_f64; NQ];
            for q in 0..NQ {
                p_child[q] = p_parent[q] * z_e;
            }
            eval_hot_batch4_node::<NQ, LOCAL_OUT, true>(
                ctx,
                child_id as usize,
                group_mask,
                feat_o,
                &p_child,
                b_outs,
                phi_outs,
            );
        }
    }

    #[allow(clippy::too_many_arguments)]
    fn eval_hot_batch4_node<const NQ: usize, const LOCAL_OUT: bool, const HAS_REP: bool>(
        ctx: &HotBatch4Ctx<'_, NQ>,
        id: usize,
        group_mask: u8,
        feat_o: u64,
        p_node: &[f64; NQ],
        b_outs: &mut [[f64; NQ]; 4],
        phi_outs: &mut [&mut [f64]; 4],
    ) {
        let n = &ctx.nodes[id];
        let lf = usize::from(n.local_feat);

        if HAS_REP && ((feat_o >> lf) & 1) == 0 {
            eval_hot_batch4_cold::<NQ, LOCAL_OUT>(
                ctx,
                n.child[0],
                n.leaf_val[0],
                n.r_child[0],
                (n.flags & LIN_SIMD_FLAG_LEFT_Z_ZERO) != 0,
                group_mask,
                feat_o,
                p_node,
                b_outs,
                phi_outs,
            );
            let mut b_right = [[0.0_f64; NQ]; 4];
            eval_hot_batch4_cold::<NQ, LOCAL_OUT>(
                ctx,
                n.child[1],
                n.leaf_val[1],
                n.r_child[1],
                (n.flags & LIN_SIMD_FLAG_RIGHT_Z_ZERO) != 0,
                group_mask,
                feat_o,
                p_node,
                &mut b_right,
                phi_outs,
            );
            let mut m = group_mask;
            while m != 0 {
                let r = m.trailing_zeros() as usize;
                m &= m - 1;
                for q in 0..NQ {
                    b_outs[r][q] += b_right[r][q];
                }
            }
            return;
        }

        let x4 = &ctx.x_local_batch4[lf];
        let mut go_left_mask = 0u8;
        let mut m = group_mask;
        while m != 0 {
            let r = m.trailing_zeros() as usize;
            m &= m - 1;
            if n.eval_goes_left(x4[r]) {
                go_left_mask |= 1u8 << r;
            }
        }
        let dir_masks = [go_left_mask, group_mask & !go_left_mask];
        let out_idx = if LOCAL_OUT { lf } else { n.feature as usize };
        let two_leaf_unrep =
            (!HAS_REP || n.rep_offset == u32::MAX) && (n.child[0] & n.child[1]) == u32::MAX;

        for (hot_dir, &m_dir) in dir_masks.iter().enumerate() {
            if m_dir == 0 {
                continue;
            }
            let cold_dir = hot_dir ^ 1;
            let hot_child = n.child[hot_dir];
            let cold_child = n.child[cold_dir];
            let hot_p_mult = &n.hot_p_mult[hot_dir];
            let z_cold = n.r_child[cold_dir];
            let cold_z_zero = ((n.flags >> (2 + cold_dir)) & 1) != 0;

            if two_leaf_unrep {
                let hot_val = n.leaf_val[hot_dir];
                let mut b_val = [0.0_f64; NQ];
                for q in 0..NQ {
                    b_val[q] = (p_node[q] * hot_p_mult[q]) * hot_val;
                }
                let mut phi_delta = contract_quad_exact::<NQ>(&n.hot_delta[hot_dir], &b_val);
                if !cold_z_zero {
                    let vz = n.leaf_val[cold_dir] * z_cold;
                    let mut pvz = [0.0_f64; NQ];
                    for q in 0..NQ {
                        let t = p_node[q] * vz;
                        pvz[q] = t;
                        b_val[q] += t * ctx.rule.one_minus_u[q];
                    }
                    phi_delta -= sum_quad_exact::<NQ>(&pvz);
                }
                let mut mm = m_dir;
                while mm != 0 {
                    let r = mm.trailing_zeros() as usize;
                    mm &= mm - 1;
                    b_outs[r] = b_val;
                    phi_outs[r][out_idx] += phi_delta;
                }
                continue;
            }

            let mut phi_deltas = [0.0_f64; 4];
            if hot_child == u32::MAX {
                let hot_val = n.leaf_val[hot_dir];
                let mut b_hot = [0.0_f64; NQ];
                for q in 0..NQ {
                    b_hot[q] = (p_node[q] * hot_p_mult[q]) * hot_val;
                }
                let d_hot = contract_quad_exact::<NQ>(&n.hot_delta[hot_dir], &b_hot);
                let mut mm = m_dir;
                while mm != 0 {
                    let r = mm.trailing_zeros() as usize;
                    mm &= mm - 1;
                    b_outs[r] = b_hot;
                    phi_deltas[r] = d_hot;
                }
            } else {
                let mut p_child = [0.0_f64; NQ];
                for q in 0..NQ {
                    p_child[q] = p_node[q] * hot_p_mult[q];
                }
                eval_hot_batch4_node::<NQ, LOCAL_OUT, HAS_REP>(
                    ctx,
                    hot_child as usize,
                    m_dir,
                    feat_o,
                    &p_child,
                    b_outs,
                    phi_outs,
                );
                let mut mm = m_dir;
                while mm != 0 {
                    let r = mm.trailing_zeros() as usize;
                    mm &= mm - 1;
                    phi_deltas[r] = contract_quad_exact::<NQ>(&n.hot_delta[hot_dir], &b_outs[r]);
                }
            }

            if cold_z_zero {
                let mut mm = m_dir;
                while mm != 0 {
                    let r = mm.trailing_zeros() as usize;
                    mm &= mm - 1;
                    phi_outs[r][out_idx] += phi_deltas[r];
                }
                continue;
            }

            let cold_feat_o = if HAS_REP {
                feat_o & !(1u64 << lf)
            } else {
                feat_o
            };

            if !HAS_REP || n.rep_offset == u32::MAX {
                if cold_child == u32::MAX {
                    let vz = n.leaf_val[cold_dir] * z_cold;
                    let mut pvz = [0.0_f64; NQ];
                    let mut b_cold_leaf = [0.0_f64; NQ];
                    for q in 0..NQ {
                        let t = p_node[q] * vz;
                        pvz[q] = t;
                        b_cold_leaf[q] = t * ctx.rule.one_minus_u[q];
                    }
                    let sub_d = sum_quad_exact::<NQ>(&pvz);
                    let mut mm = m_dir;
                    while mm != 0 {
                        let r = mm.trailing_zeros() as usize;
                        mm &= mm - 1;
                        for q in 0..NQ {
                            b_outs[r][q] += b_cold_leaf[q];
                        }
                        phi_deltas[r] -= sub_d;
                    }
                } else {
                    let mut p_child = [0.0_f64; NQ];
                    for q in 0..NQ {
                        p_child[q] = (p_node[q] * z_cold) * ctx.rule.one_minus_u[q];
                    }
                    let mut b_cold = [[0.0_f64; NQ]; 4];
                    eval_hot_batch4_node::<NQ, LOCAL_OUT, HAS_REP>(
                        ctx,
                        cold_child as usize,
                        m_dir,
                        cold_feat_o,
                        &p_child,
                        &mut b_cold,
                        phi_outs,
                    );
                    let mut mm = m_dir;
                    while mm != 0 {
                        let r = mm.trailing_zeros() as usize;
                        mm &= mm - 1;
                        phi_deltas[r] +=
                            contract_quad_exact::<NQ>(&ctx.rule.neg_inv_one_minus_u, &b_cold[r]);
                        for q in 0..NQ {
                            b_outs[r][q] += b_cold[r][q];
                        }
                    }
                }
            } else {
                let off = n.rep_offset as usize;
                let z_new = ctx.rep_cold_quad[off] * z_cold;
                let cold_p_scale = &ctx.rep_cold_quad[off + 1..off + 1 + NQ];
                let delta_cold = &ctx.rep_cold_quad[off + 1 + NQ..off + 1 + 2 * NQ];
                if cold_child == u32::MAX {
                    let vz_new = z_new * n.leaf_val[cold_dir];
                    let mut b_cold_leaf = [0.0_f64; NQ];
                    for q in 0..NQ {
                        b_cold_leaf[q] = (p_node[q] * vz_new) * cold_p_scale[q];
                    }
                    let add_d = contract_quad_exact::<NQ>(delta_cold, &b_cold_leaf);
                    let mut mm = m_dir;
                    while mm != 0 {
                        let r = mm.trailing_zeros() as usize;
                        mm &= mm - 1;
                        phi_deltas[r] += add_d;
                        for q in 0..NQ {
                            b_outs[r][q] += b_cold_leaf[q];
                        }
                    }
                } else {
                    let mut p_child = [0.0_f64; NQ];
                    for q in 0..NQ {
                        p_child[q] = (p_node[q] * z_new) * cold_p_scale[q];
                    }
                    let mut b_cold = [[0.0_f64; NQ]; 4];
                    eval_hot_batch4_node::<NQ, LOCAL_OUT, true>(
                        ctx,
                        cold_child as usize,
                        m_dir,
                        cold_feat_o,
                        &p_child,
                        &mut b_cold,
                        phi_outs,
                    );
                    let mut mm = m_dir;
                    while mm != 0 {
                        let r = mm.trailing_zeros() as usize;
                        mm &= mm - 1;
                        phi_deltas[r] += contract_quad_exact::<NQ>(delta_cold, &b_cold[r]);
                        for q in 0..NQ {
                            b_outs[r][q] += b_cold[r][q];
                        }
                    }
                }
            }

            let mut mm = m_dir;
            while mm != 0 {
                let r = mm.trailing_zeros() as usize;
                mm &= mm - 1;
                phi_outs[r][out_idx] += phi_deltas[r];
            }
        }
    }

    #[allow(clippy::too_many_arguments)]
    pub(super) fn eval_linear_hot_tree_batch4<const NQ: usize>(
        nodes: &[LinearSimdNode<NQ>],
        rep_cold_quad: &[f64],
        self_nested_mask: u64,
        rule: &FixedGlSimdRule<NQ>,
        x_local_batch4: &[[f64; 4]],
        local_out: bool,
        phi_outs: &mut [&mut [f64]; 4],
    ) {
        if nodes.is_empty() {
            return;
        }
        let ctx = HotBatch4Ctx {
            nodes,
            rep_cold_quad,
            rule,
            x_local_batch4,
        };
        let mut b_roots = [[0.0_f64; NQ]; 4];
        match (local_out, self_nested_mask != 0) {
            (false, false) => {
                eval_hot_batch4_node::<NQ, false, false>(
                    &ctx,
                    0,
                    0x0F,
                    u64::MAX,
                    &rule.w,
                    &mut b_roots,
                    phi_outs,
                );
            }
            (false, true) => {
                eval_hot_batch4_node::<NQ, false, true>(
                    &ctx,
                    0,
                    0x0F,
                    u64::MAX,
                    &rule.w,
                    &mut b_roots,
                    phi_outs,
                );
            }
            (true, false) => {
                eval_hot_batch4_node::<NQ, true, false>(
                    &ctx,
                    0,
                    0x0F,
                    u64::MAX,
                    &rule.w,
                    &mut b_roots,
                    phi_outs,
                );
            }
            (true, true) => {
                eval_hot_batch4_node::<NQ, true, true>(
                    &ctx,
                    0,
                    0x0F,
                    u64::MAX,
                    &rule.w,
                    &mut b_roots,
                    phi_outs,
                );
            }
        }
    }

    #[inline]
    pub(super) fn quad_hadamard_into(dst: &mut [f64], a: &[f64], b: &[f64]) {
        for ((d, &av), &bv) in dst.iter_mut().zip(a).zip(b) {
            *d = av * bv;
        }
    }

    #[inline]
    pub(super) fn quad_scale_mul_into(dst: &mut [f64], p: &[f64], scalar: f64, scale_vec: &[f64]) {
        for ((d, &pv), &sv) in dst.iter_mut().zip(p).zip(scale_vec) {
            *d = (pv * scalar) * sv;
        }
    }

    #[inline]
    pub(super) fn quad_scale_into(dst: &mut [f64], alpha: f64, src: &[f64]) {
        for (d, &sv) in dst.iter_mut().zip(src) {
            *d = sv * alpha;
        }
    }

    #[inline]
    pub(super) fn quad_add_in_place(dst: &mut [f64], rhs: &[f64]) {
        for (d, &rv) in dst.iter_mut().zip(rhs) {
            *d += rv;
        }
    }

    #[inline]
    pub(super) fn quad_dot_checked(delta: &[f64], b: &[f64]) -> Result<f64> {
        let n = delta.len();
        let mut s0 = 0.0_f64;
        let mut s1 = 0.0_f64;
        let mut s2 = 0.0_f64;
        let mut s3 = 0.0_f64;
        let mut q = 0usize;
        while q + 4 <= n {
            s0 += delta[q] * b[q];
            s1 += delta[q + 1] * b[q + 1];
            s2 += delta[q + 2] * b[q + 2];
            s3 += delta[q + 3] * b[q + 3];
            q += 4;
        }
        let mut sum = (s0 + s1) + (s2 + s3);
        while q < n {
            sum += delta[q] * b[q];
            q += 1;
        }
        if sum.is_finite() {
            Ok(sum)
        } else {
            dot(delta, b)
        }
    }

    #[inline]
    pub(super) fn vec_outer_init(
        p_scaled: &[f64],
        v_leaf: &[f64],
        nq: usize,
        k_dim: usize,
        b_out: &mut [f64],
    ) {
        for (q, &ps) in p_scaled[..nq].iter().enumerate() {
            let row = &mut b_out[q * k_dim..(q + 1) * k_dim];
            for (dst, &vk) in row.iter_mut().zip(&v_leaf[..k_dim]) {
                *dst = ps * vk;
            }
        }
    }

    /// Cold fallback for non-finite vertical quadrature contraction: extracts each channel `k`
    /// into a contiguous slice and delegates to `kernels::dot` for exact overflow retry /
    /// `ArborError::InvalidFloat` diagnostics.
    #[cold]
    #[inline(never)]
    pub(super) fn vec_contract_quad_add_fallback(
        delta: &[f64],
        b_qk: &[f64],
        nq: usize,
        k_dim: usize,
        phi_k: &mut [f64],
    ) -> Result<()> {
        let mut col_stack = [0.0_f64; 64];
        let mut col_heap = Vec::new();
        let col: &mut [f64] = if nq <= 64 {
            &mut col_stack[..nq]
        } else {
            col_heap.resize(nq, 0.0);
            &mut col_heap[..nq]
        };
        for (k, phi_slot) in phi_k[..k_dim].iter_mut().enumerate() {
            for q in 0..nq {
                col[q] = b_qk[q * k_dim + k];
            }
            *phi_slot += dot(&delta[..nq], col)?;
        }
        Ok(())
    }

    #[inline]
    pub(super) fn vec_contract_quad_add(
        delta: &[f64],
        b_qk: &[f64],
        nq: usize,
        k_dim: usize,
        phi_k: &mut [f64],
    ) -> Result<()> {
        if nq == 0 || k_dim == 0 {
            return Ok(());
        }
        let mut all_finite = true;
        if nq == 1 {
            let d0 = delta[0];
            let b0 = &b_qk[..k_dim];
            for &bk in b0 {
                let prod = d0 * bk;
                all_finite &= prod.is_finite();
            }
            if all_finite {
                for k in 0..k_dim {
                    phi_k[k] += d0 * b0[k];
                }
                return Ok(());
            }
            return vec_contract_quad_add_fallback(delta, b_qk, nq, k_dim, phi_k);
        }

        for (k, phi_slot) in phi_k[..k_dim].iter_mut().enumerate() {
            let mut acc = delta[0] * b_qk[k];
            for (q, &dq) in delta[..nq].iter().enumerate().skip(1) {
                acc += dq * b_qk[q * k_dim + k];
            }
            if !acc.is_finite() {
                all_finite = false;
                break;
            }
            *phi_slot += acc;
        }
        if !all_finite {
            // Re-run cleanly per channel? Wait: to avoid double-adding channels before `k`,
            // compute into stack/in-place only after verifying or do per-channel fallback!
            // Recompute strictly for channels from the first non-finite `k` onward:
            return vec_contract_quad_add_fallback_from(delta, b_qk, nq, k_dim, phi_k);
        }
        Ok(())
    }

    #[cold]
    #[inline(never)]
    fn vec_contract_quad_add_fallback_from(
        delta: &[f64],
        b_qk: &[f64],
        nq: usize,
        k_dim: usize,
        phi_k: &mut [f64],
    ) -> Result<()> {
        let mut col_stack = [0.0_f64; 64];
        let mut col_heap = Vec::new();
        let col: &mut [f64] = if nq <= 64 {
            &mut col_stack[..nq]
        } else {
            col_heap.resize(nq, 0.0);
            &mut col_heap[..nq]
        };
        let mut seen_bad = false;
        for (k, phi_slot) in phi_k[..k_dim].iter_mut().enumerate() {
            if !seen_bad {
                let mut acc = delta[0] * b_qk[k];
                for (q, &dq) in delta[..nq].iter().enumerate().skip(1) {
                    acc += dq * b_qk[q * k_dim + k];
                }
                if acc.is_finite() {
                    continue;
                }
                seen_bad = true;
            }
            for q in 0..nq {
                col[q] = b_qk[q * k_dim + k];
            }
            *phi_slot += dot(&delta[..nq], col)?;
        }
        Ok(())
    }

    /// Cold fallback for penultimate oblivious fused leaf when `c_hot`/`c_cold` or `v_leaf`
    /// triggers overflow or non-finite values.
    #[cold]
    #[inline(never)]
    #[allow(clippy::too_many_arguments)]
    pub(super) fn oblivious_penultimate_fallback<const NQ: usize>(
        p_hot: &[f64; NQ],
        delta_hot: &[f64],
        v_hot: &[f64],
        has_cold: bool,
        ac_cold: &[f64; NQ],
        delta_cold: &[f64],
        v_cold: &[f64],
        k_dim: usize,
        b_out: &mut [f64],
        phi_k: &mut [f64],
    ) -> Result<()> {
        let mut b_hot_col = [0.0_f64; NQ];
        let mut b_cold_col = [0.0_f64; NQ];
        for k in 0..k_dim {
            let vh = v_hot[k];
            for q in 0..NQ {
                b_hot_col[q] = p_hot[q] * vh;
            }
            let mut d_phi = dot(&delta_hot[..NQ], &b_hot_col)?;
            if has_cold {
                let vc = v_cold[k];
                for q in 0..NQ {
                    let bc = ac_cold[q] * vc;
                    b_cold_col[q] = bc;
                    b_out[q * k_dim + k] = b_hot_col[q] + bc;
                }
                d_phi += dot(&delta_cold[..NQ], &b_cold_col)?;
            } else {
                for q in 0..NQ {
                    b_out[q * k_dim + k] = b_hot_col[q];
                }
            }
            phi_k[k] += d_phi;
        }
        Ok(())
    }

    #[allow(clippy::too_many_arguments)]
    fn eval_oblivious_vec_cold_stay_cold<const NQ: usize, const CONDITIONED: bool>(
        view: &ObliviousLinearSimdView<'_>,
        k_dim: usize,
        num_internal: usize,
        level_go_left: &[bool; 16],
        rule: &FixedGlSimdRule<NQ>,
        cond: ShapFeatureCond,
        lvl: usize,
        u: usize,
        dir: usize,
        child_u: usize,
        z_e: f64,
        p_parent: &[f64; NQ],
        b_out: &mut [f64],
        b_aux: &mut [f64],
        feat_o: u64,
        phi_local: &mut [f64],
        err_slot: &mut Option<ArborError>,
    ) -> bool {
        let k_nq = NQ * k_dim;
        let z_zero_bit = if dir == 0 {
            OBLIVIOUS_EDGE_FLAG_LEFT_Z_ZERO
        } else {
            OBLIVIOUS_EDGE_FLAG_RIGHT_Z_ZERO
        };
        if (view.node_flags[u] & z_zero_bit) != 0 {
            b_out[..k_nq].fill(0.0);
            return true;
        }
        if lvl + 1 == view.depth {
            let lid = child_u - num_internal;
            let v_slice = &view.leaf_values[lid * k_dim..(lid + 1) * k_dim];
            let mut p_s = [0.0_f64; NQ];
            for q in 0..NQ {
                p_s[q] = p_parent[q] * z_e;
            }
            vec_outer_init(&p_s, v_slice, NQ, k_dim, b_out);
            true
        } else {
            let mut p_child = [0.0_f64; NQ];
            for q in 0..NQ {
                p_child[q] = p_parent[q] * z_e;
            }
            eval_oblivious_vec_node::<NQ, CONDITIONED>(
                view,
                k_dim,
                num_internal,
                level_go_left,
                rule,
                cond,
                lvl + 1,
                child_u,
                &p_child,
                b_out,
                b_aux,
                feat_o,
                phi_local,
                err_slot,
            )
        }
    }

    #[allow(clippy::too_many_arguments)]
    fn eval_oblivious_vec_node<const NQ: usize, const CONDITIONED: bool>(
        view: &ObliviousLinearSimdView<'_>,
        k_dim: usize,
        num_internal: usize,
        level_go_left: &[bool; 16],
        rule: &FixedGlSimdRule<NQ>,
        cond: ShapFeatureCond,
        lvl: usize,
        u: usize,
        p_node: &[f64; NQ],
        b_out: &mut [f64],
        b_aux: &mut [f64],
        feat_o: u64,
        phi_local: &mut [f64],
        err_slot: &mut Option<ArborError>,
    ) -> bool {
        let k_nq = NQ * k_dim;
        let go_left = level_go_left[lvl];
        let lf = view.level_local_feat[lvl];
        let left_u = 2 * u + 1;
        let right_u = 2 * u + 2;
        let children_are_leaves = lvl + 1 == view.depth;

        if CONDITIONED {
            match cond {
                ShapFeatureCond::InS(cf) if cf == lf => {
                    let child_u = if go_left { left_u } else { right_u };
                    if children_are_leaves {
                        let lid = child_u - num_internal;
                        let v_slice = &view.leaf_values[lid * k_dim..(lid + 1) * k_dim];
                        vec_outer_init(p_node, v_slice, NQ, k_dim, b_out);
                        return true;
                    }
                    return eval_oblivious_vec_node::<NQ, CONDITIONED>(
                        view,
                        k_dim,
                        num_internal,
                        level_go_left,
                        rule,
                        cond,
                        lvl + 1,
                        child_u,
                        p_node,
                        b_out,
                        b_aux,
                        feat_o,
                        phi_local,
                        err_slot,
                    );
                }
                ShapFeatureCond::NotInS(cf) if cf == lf => {
                    let (b_second, b_next_aux) = b_aux.split_at_mut(k_nq);
                    let z_l = view.r_left[u];
                    if z_l == 0.0 {
                        b_out[..k_nq].fill(0.0);
                    } else if children_are_leaves {
                        let lid = left_u - num_internal;
                        let v_slice = &view.leaf_values[lid * k_dim..(lid + 1) * k_dim];
                        let mut p_s = [0.0_f64; NQ];
                        for q in 0..NQ {
                            p_s[q] = p_node[q] * z_l;
                        }
                        vec_outer_init(&p_s, v_slice, NQ, k_dim, b_out);
                    } else {
                        let mut p_child = [0.0_f64; NQ];
                        for q in 0..NQ {
                            p_child[q] = p_node[q] * z_l;
                        }
                        if !eval_oblivious_vec_node::<NQ, CONDITIONED>(
                            view,
                            k_dim,
                            num_internal,
                            level_go_left,
                            rule,
                            cond,
                            lvl + 1,
                            left_u,
                            &p_child,
                            b_out,
                            b_next_aux,
                            feat_o,
                            phi_local,
                            err_slot,
                        ) {
                            return false;
                        }
                    }
                    let z_r = view.r_right[u];
                    if z_r != 0.0 {
                        if children_are_leaves {
                            let lid = right_u - num_internal;
                            let v_slice = &view.leaf_values[lid * k_dim..(lid + 1) * k_dim];
                            for q in 0..NQ {
                                let ps = p_node[q] * z_r;
                                let row = &mut b_out[q * k_dim..(q + 1) * k_dim];
                                for k in 0..k_dim {
                                    row[k] += ps * v_slice[k];
                                }
                            }
                        } else {
                            let mut p_child = [0.0_f64; NQ];
                            for q in 0..NQ {
                                p_child[q] = p_node[q] * z_r;
                            }
                            if !eval_oblivious_vec_node::<NQ, CONDITIONED>(
                                view,
                                k_dim,
                                num_internal,
                                level_go_left,
                                rule,
                                cond,
                                lvl + 1,
                                right_u,
                                &p_child,
                                b_second,
                                b_next_aux,
                                feat_o,
                                phi_local,
                                err_slot,
                            ) {
                                return false;
                            }
                            quad_add_in_place(&mut b_out[..k_nq], &b_second[..k_nq]);
                        }
                    }
                    return true;
                }
                _ => {}
            }
        }

        let lf_usize = lf as usize;
        let (b_second, b_next_aux) = b_aux.split_at_mut(k_nq);

        if ((feat_o >> lf_usize) & 1) != 0 {
            let phi_base = lf_usize * k_dim;
            let (hot_dir, hot_u, cold_dir, cold_u, z_cold) = if go_left {
                (0usize, left_u, 1usize, right_u, view.r_right[u])
            } else {
                (1usize, right_u, 0usize, left_u, view.r_left[u])
            };
            let base = (u * 2 + hot_dir) * (2 * NQ);
            let p_mult = &view.hot_quad[base..base + NQ];
            let delta_hot = &view.hot_quad[base + NQ..base + 2 * NQ];
            let cold_z_zero_bit = if cold_dir == 0 {
                OBLIVIOUS_EDGE_FLAG_LEFT_Z_ZERO
            } else {
                OBLIVIOUS_EDGE_FLAG_RIGHT_Z_ZERO
            };
            let cold_z_zero = (view.node_flags[u] & cold_z_zero_bit) != 0;

            // Penultimate level fusion: factor scalar quadrature contractions outside `k in 0..K`.
            if children_are_leaves {
                let mut p_hot = [0.0_f64; NQ];
                for q in 0..NQ {
                    p_hot[q] = p_node[q] * p_mult[q];
                }
                let c_hot = contract_quad_exact::<NQ>(delta_hot, &p_hot);
                let v_hot = &view.leaf_values
                    [(hot_u - num_internal) * k_dim..(hot_u - num_internal + 1) * k_dim];
                let phi_k = &mut phi_local[phi_base..phi_base + k_dim];

                if cold_z_zero {
                    let ok = c_hot.is_finite() && v_hot.iter().all(|&v| (c_hot * v).is_finite());
                    if ok {
                        for k in 0..k_dim {
                            phi_k[k] += c_hot * v_hot[k];
                        }
                        vec_outer_init(&p_hot, v_hot, NQ, k_dim, b_out);
                        return true;
                    }
                    let zero_ac = [0.0_f64; NQ];
                    if let Err(e) = oblivious_penultimate_fallback::<NQ>(
                        &p_hot, delta_hot, v_hot, false, &zero_ac, delta_hot, v_hot, k_dim, b_out,
                        phi_k,
                    ) {
                        *err_slot = Some(e);
                        return false;
                    }
                    return true;
                }

                let v_cold = &view.leaf_values
                    [(cold_u - num_internal) * k_dim..(cold_u - num_internal + 1) * k_dim];
                let rep_off = view.rep_offset[u];
                let (c_cold, ac, delta_cold): (f64, [f64; NQ], &[f64]) = if rep_off == u32::MAX {
                    let c_cold = -(z_cold * sum_quad_exact::<NQ>(p_node));
                    let mut ac = [0.0_f64; NQ];
                    for q in 0..NQ {
                        ac[q] = (p_node[q] * z_cold) * rule.one_minus_u[q];
                    }
                    (c_cold, ac, &rule.neg_inv_one_minus_u)
                } else {
                    let off = rep_off as usize;
                    let z_new = view.rep_cold_quad[off] * z_cold;
                    let cold_p_scale = &view.rep_cold_quad[off + 1..off + 1 + NQ];
                    let delta_cold = &view.rep_cold_quad[off + 1 + NQ..off + 1 + 2 * NQ];
                    let mut ac = [0.0_f64; NQ];
                    for q in 0..NQ {
                        ac[q] = (p_node[q] * z_new) * cold_p_scale[q];
                    }
                    let c_cold = contract_quad_exact::<NQ>(delta_cold, &ac);
                    (c_cold, ac, delta_cold)
                };

                let ok = c_hot.is_finite()
                    && c_cold.is_finite()
                    && v_hot
                        .iter()
                        .zip(v_cold)
                        .all(|(&vh, &vc)| (c_hot * vh + c_cold * vc).is_finite());
                if ok {
                    for k in 0..k_dim {
                        phi_k[k] += c_hot * v_hot[k] + c_cold * v_cold[k];
                    }
                    for q in 0..NQ {
                        let ph = p_hot[q];
                        let pc = ac[q];
                        let row = &mut b_out[q * k_dim..(q + 1) * k_dim];
                        for k in 0..k_dim {
                            row[k] = ph * v_hot[k] + pc * v_cold[k];
                        }
                    }
                    return true;
                }
                if let Err(e) = oblivious_penultimate_fallback::<NQ>(
                    &p_hot, delta_hot, v_hot, true, &ac, delta_cold, v_cold, k_dim, b_out, phi_k,
                ) {
                    *err_slot = Some(e);
                    return false;
                }
                return true;
            }

            // Internal level (`!children_are_leaves`).
            let mut p_child = [0.0_f64; NQ];
            for q in 0..NQ {
                p_child[q] = p_node[q] * p_mult[q];
            }
            if !eval_oblivious_vec_node::<NQ, CONDITIONED>(
                view,
                k_dim,
                num_internal,
                level_go_left,
                rule,
                cond,
                lvl + 1,
                hot_u,
                &p_child,
                b_out,
                b_next_aux,
                feat_o,
                phi_local,
                err_slot,
            ) {
                return false;
            }
            if let Err(e) = vec_contract_quad_add(
                delta_hot,
                b_out,
                NQ,
                k_dim,
                &mut phi_local[phi_base..phi_base + k_dim],
            ) {
                *err_slot = Some(e);
                return false;
            }

            if cold_z_zero {
                return true;
            }

            let cold_feat_o = feat_o & !(1u64 << lf_usize);
            let rep_off = view.rep_offset[u];
            let delta_cold: &[f64] = if rep_off == u32::MAX {
                for q in 0..NQ {
                    p_child[q] = (p_node[q] * z_cold) * rule.one_minus_u[q];
                }
                &rule.neg_inv_one_minus_u
            } else {
                let off = rep_off as usize;
                let z_new = view.rep_cold_quad[off] * z_cold;
                let cold_p_scale = &view.rep_cold_quad[off + 1..off + 1 + NQ];
                for q in 0..NQ {
                    p_child[q] = (p_node[q] * z_new) * cold_p_scale[q];
                }
                &view.rep_cold_quad[off + 1 + NQ..off + 1 + 2 * NQ]
            };

            if !eval_oblivious_vec_node::<NQ, CONDITIONED>(
                view,
                k_dim,
                num_internal,
                level_go_left,
                rule,
                cond,
                lvl + 1,
                cold_u,
                &p_child,
                b_second,
                b_next_aux,
                cold_feat_o,
                phi_local,
                err_slot,
            ) {
                return false;
            }
            if let Err(e) = vec_contract_quad_add(
                delta_cold,
                b_second,
                NQ,
                k_dim,
                &mut phi_local[phi_base..phi_base + k_dim],
            ) {
                *err_slot = Some(e);
                return false;
            }
            quad_add_in_place(&mut b_out[..k_nq], &b_second[..k_nq]);
            true
        } else {
            if !eval_oblivious_vec_cold_stay_cold::<NQ, CONDITIONED>(
                view,
                k_dim,
                num_internal,
                level_go_left,
                rule,
                cond,
                lvl,
                u,
                0,
                left_u,
                view.r_left[u],
                p_node,
                b_out,
                b_next_aux,
                feat_o,
                phi_local,
                err_slot,
            ) {
                return false;
            }
            if !eval_oblivious_vec_cold_stay_cold::<NQ, CONDITIONED>(
                view,
                k_dim,
                num_internal,
                level_go_left,
                rule,
                cond,
                lvl,
                u,
                1,
                right_u,
                view.r_right[u],
                p_node,
                b_second,
                b_next_aux,
                feat_o,
                phi_local,
                err_slot,
            ) {
                return false;
            }
            quad_add_in_place(&mut b_out[..k_nq], &b_second[..k_nq]);
            true
        }
    }

    pub(super) fn eval_oblivious_linear_vec(
        view: &ObliviousLinearSimdView<'_>,
        k_dim: usize,
        level_go_left: &[bool; 16],
        cond: ShapFeatureCond,
        b_scratch: &mut [f64],
        phi_local: &mut [f64],
    ) -> Result<()> {
        let nq = oblivious_quadrature_order(view.depth);
        let num_internal = (1usize << view.depth) - 1;
        let k_nq = nq * k_dim;
        let (b_root, b_aux) = b_scratch.split_at_mut(k_nq);
        let mut err_slot = None;
        let ok = if matches!(cond, ShapFeatureCond::None) {
            match nq {
                1 => eval_oblivious_vec_node::<1, false>(
                    view,
                    k_dim,
                    num_internal,
                    level_go_left,
                    &GL_SIMD_1,
                    cond,
                    0,
                    0,
                    &GL_SIMD_1.w,
                    b_root,
                    b_aux,
                    u64::MAX,
                    phi_local,
                    &mut err_slot,
                ),
                2 => eval_oblivious_vec_node::<2, false>(
                    view,
                    k_dim,
                    num_internal,
                    level_go_left,
                    &GL_SIMD_2,
                    cond,
                    0,
                    0,
                    &GL_SIMD_2.w,
                    b_root,
                    b_aux,
                    u64::MAX,
                    phi_local,
                    &mut err_slot,
                ),
                4 => eval_oblivious_vec_node::<4, false>(
                    view,
                    k_dim,
                    num_internal,
                    level_go_left,
                    &GL_SIMD_4,
                    cond,
                    0,
                    0,
                    &GL_SIMD_4.w,
                    b_root,
                    b_aux,
                    u64::MAX,
                    phi_local,
                    &mut err_slot,
                ),
                _ => eval_oblivious_vec_node::<8, false>(
                    view,
                    k_dim,
                    num_internal,
                    level_go_left,
                    &GL_SIMD_8,
                    cond,
                    0,
                    0,
                    &GL_SIMD_8.w,
                    b_root,
                    b_aux,
                    u64::MAX,
                    phi_local,
                    &mut err_slot,
                ),
            }
        } else {
            match nq {
                1 => eval_oblivious_vec_node::<1, true>(
                    view,
                    k_dim,
                    num_internal,
                    level_go_left,
                    &GL_SIMD_1,
                    cond,
                    0,
                    0,
                    &GL_SIMD_1.w,
                    b_root,
                    b_aux,
                    u64::MAX,
                    phi_local,
                    &mut err_slot,
                ),
                2 => eval_oblivious_vec_node::<2, true>(
                    view,
                    k_dim,
                    num_internal,
                    level_go_left,
                    &GL_SIMD_2,
                    cond,
                    0,
                    0,
                    &GL_SIMD_2.w,
                    b_root,
                    b_aux,
                    u64::MAX,
                    phi_local,
                    &mut err_slot,
                ),
                4 => eval_oblivious_vec_node::<4, true>(
                    view,
                    k_dim,
                    num_internal,
                    level_go_left,
                    &GL_SIMD_4,
                    cond,
                    0,
                    0,
                    &GL_SIMD_4.w,
                    b_root,
                    b_aux,
                    u64::MAX,
                    phi_local,
                    &mut err_slot,
                ),
                _ => eval_oblivious_vec_node::<8, true>(
                    view,
                    k_dim,
                    num_internal,
                    level_go_left,
                    &GL_SIMD_8,
                    cond,
                    0,
                    0,
                    &GL_SIMD_8.w,
                    b_root,
                    b_aux,
                    u64::MAX,
                    phi_local,
                    &mut err_slot,
                ),
            }
        };
        if ok {
            Ok(())
        } else {
            Err(err_slot.unwrap_or(ArborError::InvalidData {
                context: "eval_oblivious_linear_vec_simd",
                reason: "internal error: missing failure payload".to_string(),
            }))
        }
    }

    pub(super) fn eval_oblivious_linear_vec_batch4(
        view: &ObliviousLinearSimdView<'_>,
        k_dim: usize,
        _bounded_finite: bool,
        level_go_left_batch4: &[[bool; 16]; 4],
        b_scratch_batch4: &mut [f64],
        phi_locals: &mut [&mut [f64]; 4],
    ) -> Result<()> {
        let nq = oblivious_quadrature_order(view.depth);
        let per_row_b = (view.depth + 2) * nq * k_dim;
        for r in 0..4 {
            let b_slice = &mut b_scratch_batch4[r * per_row_b..(r + 1) * per_row_b];
            eval_oblivious_linear_vec(
                view,
                k_dim,
                &level_go_left_batch4[r],
                ShapFeatureCond::None,
                b_slice,
                phi_locals[r],
            )?;
        }
        Ok(())
    }

    /// Safe scalar reference for bit-sliced interventional leaf bitmask weights (`0`-ULP exact
    /// across `Scalar`, `Avx2`, and `Avx512Vpopcntdq`).
    #[allow(clippy::too_many_arguments)]
    pub(super) fn interventional_leaf_bitmask_weights(
        alive_mask: u64,
        r: usize,
        pos_masks: &[u64],
        neg_beta_weights: &[f64],
        pos_beta_weights: &[f64],
        cnt_scratch: &mut [u64],
        nz_cnt_scratch: &mut [u64],
        nz_wpos_scratch: &mut [f64],
        pos_sums_out: &mut [f64],
    ) -> f64 {
        if r == 0 {
            return if neg_beta_weights.is_empty() {
                0.0
            } else {
                let k = alive_mask.count_ones();
                if k > 0 {
                    (k as f64) * neg_beta_weights[0]
                } else {
                    0.0
                }
            };
        }

        cnt_scratch[0] = alive_mask;
        for (i, &pi) in pos_masks.iter().enumerate().take(r) {
            let not_pi = !pi;
            cnt_scratch[i + 1] = cnt_scratch[i] & pi;
            for c in (1..=i).rev() {
                cnt_scratch[c] = (cnt_scratch[c] & not_pi) | (cnt_scratch[c - 1] & pi);
            }
            cnt_scratch[0] &= not_pi;
        }

        let mut neg_sum = 0.0_f64;
        if !neg_beta_weights.is_empty() {
            for (c, &mask_c) in cnt_scratch.iter().enumerate().take(r + 1) {
                let k = mask_c.count_ones();
                if k > 0 {
                    neg_sum += (k as f64) * neg_beta_weights[c];
                }
            }
        }

        let mut nz_len = 0usize;
        for (c, &mask_c) in cnt_scratch.iter().enumerate().take(r + 1).skip(1) {
            if mask_c != 0 {
                nz_cnt_scratch[nz_len] = mask_c;
                nz_wpos_scratch[nz_len] = pos_beta_weights[c - 1];
                nz_len += 1;
            }
        }

        if nz_len == 0 {
            pos_sums_out[..r].fill(0.0);
            return neg_sum;
        }

        for i in 0..r {
            let pi = pos_masks[i];
            let mut pos_sum = 0.0_f64;
            for j in 0..nz_len {
                let k = (nz_cnt_scratch[j] & pi).count_ones();
                pos_sum += (k as f64) * nz_wpos_scratch[j];
            }
            pos_sums_out[i] = pos_sum;
        }
        neg_sum
    }

    // --- PathDependent Scalar Primitives ---

    #[inline(always)]
    pub(super) fn poly_extend_hot(c_in: &[f64], m: usize, z_e: f64, c_out: &mut [f64]) {
        c_out[0] = z_e * c_in[0];
        for i in 1..=m {
            c_out[i] = z_e * c_in[i] + c_in[i - 1];
        }
        c_out[m + 1] = c_in[m];
    }

    #[inline(always)]
    pub(super) fn poly_extend_cold(c_in: &[f64], m: usize, z_e: f64, c_out: &mut [f64]) {
        for i in 0..=m {
            c_out[i] = z_e * c_in[i];
        }
        c_out[m + 1] = 0.0;
    }

    #[inline(always)]
    pub(super) fn poly_unwind_single(c_in: &[f64], m: usize, z_old: f64, q_out: &mut [f64]) {
        if m == 0 {
            return;
        }
        let mut q = c_in[m];
        q_out[m - 1] = q;
        for i in (0..m - 1).rev() {
            q = c_in[i + 1] - z_old * q;
            q_out[i] = q;
        }
    }

    #[inline(always)]
    #[allow(clippy::too_many_arguments)]
    pub(super) fn fused_leaf_weights(
        w_next: &[f64],
        coeffs: &[f64],
        m: usize,
        a: f64,
        b: f64,
        need_shift: bool,
        w_eff_out: &mut [f64],
    ) -> (f64, f64) {
        let mut d_u = 0.0_f64;
        let mut d_shift = 0.0_f64;
        if need_shift {
            for i in 0..m {
                let w0 = w_next[i];
                let w1 = w_next[i + 1];
                let ci = coeffs[i];
                w_eff_out[i] = a * w0 + b * w1;
                d_u += w0 * ci;
                d_shift += w1 * ci;
            }
        } else {
            for i in 0..m {
                let w0 = w_next[i];
                let w1 = w_next[i + 1];
                w_eff_out[i] = a * w0 + b * w1;
                d_u += w0 * coeffs[i];
            }
        }
        d_u += w_next[m] * coeffs[m];
        (d_u, d_shift)
    }

    #[inline(always)]
    #[allow(clippy::too_many_arguments)]
    pub(super) fn accumulate_unwound_leaf_scalar(
        m: usize,
        hot_mask: u64,
        s_cold: f64,
        scale: f64,
        path_feat: &[u32],
        path_z: &[f64],
        w_vec: &[f64],
        coeffs: &[f64],
        phi: &mut [f64],
    ) {
        if m == 0 {
            return;
        }
        let all_mask = if m == 64 { u64::MAX } else { (1u64 << m) - 1 };
        let mut cmask = (!hot_mask) & all_mask;
        while cmask != 0 {
            let k = cmask.trailing_zeros() as usize;
            phi[path_feat[k] as usize] += s_cold;
            cmask &= cmask - 1;
        }

        let mut hmask = hot_mask & all_mask;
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

            let z0 = path_z[k0];
            let z1 = path_z[k1];
            let z2 = path_z[k2];
            let z3 = path_z[k3];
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

            phi[path_feat[k0] as usize] += scale * (1.0 - z0) * a0;
            phi[path_feat[k1] as usize] += scale * (1.0 - z1) * a1;
            phi[path_feat[k2] as usize] += scale * (1.0 - z2) * a2;
            phi[path_feat[k3] as usize] += scale * (1.0 - z3) * a3;
        }

        while hmask != 0 {
            let k0 = hmask.trailing_zeros() as usize;
            hmask &= hmask - 1;
            let z0 = path_z[k0];
            let mut q0 = c_m;
            let mut a0 = w_last * c_m;
            for (&ci1, &wi) in c_inner.iter().zip(w_inner).rev() {
                q0 = ci1 - z0 * q0;
                a0 += wi * q0;
            }
            phi[path_feat[k0] as usize] += scale * (1.0 - z0) * a0;
        }
    }

    #[allow(clippy::too_many_arguments)]
    pub(super) fn accumulate_unwound_leaf_vec(
        m: usize,
        hot_mask: u64,
        u_cold: f64,
        path_lf: &[u32],
        path_z: &[f64],
        w_vec: &[f64],
        coeffs: &[f64],
        v_leaf: &[f64],
        k_dim: usize,
        phi_local: &mut [f64],
    ) {
        if m == 0 || k_dim == 0 {
            return;
        }
        let all_mask = if m == 64 { u64::MAX } else { (1u64 << m) - 1 };
        let mut cmask = (!hot_mask) & all_mask;
        while cmask != 0 {
            let slot = cmask.trailing_zeros() as usize;
            cmask &= cmask - 1;
            let base = (path_lf[slot] as usize) * k_dim;
            let dst = &mut phi_local[base..base + k_dim];
            for (d, &vk) in dst.iter_mut().zip(&v_leaf[..k_dim]) {
                *d += u_cold * vk;
            }
        }

        let mut hmask = hot_mask & all_mask;
        if hmask == 0 {
            return;
        }
        let c_m = coeffs[m];
        let w_last = w_vec[m - 1];
        let c_inner = &coeffs[1..m];
        let w_inner = &w_vec[..m - 1];

        while hmask != 0 {
            let slot = hmask.trailing_zeros() as usize;
            hmask &= hmask - 1;
            let z0 = path_z[slot];
            let mut q0 = c_m;
            let mut a0 = w_last * c_m;
            for (&ci1, &wi) in c_inner.iter().zip(w_inner).rev() {
                q0 = ci1 - z0 * q0;
                a0 += wi * q0;
            }
            let u_r = (1.0 - z0) * a0;
            let base = (path_lf[slot] as usize) * k_dim;
            let dst = &mut phi_local[base..base + k_dim];
            for (d, &vk) in dst.iter_mut().zip(&v_leaf[..k_dim]) {
                *d += u_r * vk;
            }
        }
    }

    // --- Interactions Scalar Reference ---

    struct HotInterState<'a, const NQ: usize> {
        nodes: &'a [LinearSimdNode<NQ>],
        rep_cold_quad: &'a [f64],
        rule: &'a FixedGlSimdRule<NQ>,
        x_local: &'a [f64],
        p: usize,
        self_nested_mask: u64,
        anc_gf: [usize; HOT_INTER_MAX_ANC],
        anc_delta: [[f64; NQ]; HOT_INTER_MAX_ANC],
        main_k: &'a mut [f64],
        out_k: &'a mut [f64],
        hot_dir_cache: &'a mut [u8],
        feat_o_cache: &'a mut [u64],
        p_cache: &'a mut [f64],
    }

    #[allow(clippy::too_many_arguments)]
    #[inline(always)]
    fn eval_inter_cold_stay_cold<const NQ: usize>(
        st: &mut HotInterState<'_, NQ>,
        child_id: u32,
        leaf_val: f64,
        z_e: f64,
        z_zero: bool,
        feat_o: u64,
        p_parent: &[f64; NQ],
        b_out: &mut [f64; NQ],
        mh_out: &mut [f64; NQ],
        anc_len: usize,
    ) {
        if z_zero {
            *b_out = [0.0_f64; NQ];
            *mh_out = [0.0_f64; NQ];
            return;
        }
        if child_id == u32::MAX {
            let vz = leaf_val * z_e;
            for q in 0..NQ {
                b_out[q] = p_parent[q] * vz;
                mh_out[q] = vz;
            }
        } else {
            let mut p_child = [0.0_f64; NQ];
            for q in 0..NQ {
                p_child[q] = p_parent[q] * z_e;
            }
            let mut h_child = [0.0_f64; NQ];
            eval_uncond_inter_node::<NQ, true>(
                st,
                child_id as usize,
                feat_o,
                &p_child,
                b_out,
                &mut h_child,
                anc_len,
            );
            for q in 0..NQ {
                mh_out[q] = z_e * h_child[q];
            }
        }
    }

    fn eval_uncond_inter_node<const NQ: usize, const HAS_REP: bool>(
        st: &mut HotInterState<'_, NQ>,
        id: usize,
        feat_o: u64,
        p_node: &[f64; NQ],
        b_out: &mut [f64; NQ],
        h_out: &mut [f64; NQ],
        anc_len: usize,
    ) {
        let n = &st.nodes[id];
        let lf = usize::from(n.local_feat);
        let val = st.x_local[lf];
        let hot_dir = usize::from(!n.eval_goes_left(val));
        let cold_dir = hot_dir ^ 1;

        if HAS_REP {
            st.hot_dir_cache[id] = hot_dir as u8;
            st.feat_o_cache[id] = feat_o;

            if ((feat_o >> lf) & 1) == 0 {
                let mut mh_left = [0.0_f64; NQ];
                eval_inter_cold_stay_cold::<NQ>(
                    st,
                    n.child[0],
                    n.leaf_val[0],
                    n.r_child[0],
                    (n.flags & LIN_SIMD_FLAG_LEFT_Z_ZERO) != 0,
                    feat_o,
                    p_node,
                    b_out,
                    &mut mh_left,
                    anc_len,
                );
                let mut b_right = [0.0_f64; NQ];
                let mut mh_right = [0.0_f64; NQ];
                eval_inter_cold_stay_cold::<NQ>(
                    st,
                    n.child[1],
                    n.leaf_val[1],
                    n.r_child[1],
                    (n.flags & LIN_SIMD_FLAG_RIGHT_Z_ZERO) != 0,
                    feat_o,
                    p_node,
                    &mut b_right,
                    &mut mh_right,
                    anc_len,
                );
                for q in 0..NQ {
                    b_out[q] += b_right[q];
                    h_out[q] = mh_left[q] + mh_right[q];
                }
                return;
            }
        }

        let hot_child = n.child[hot_dir];
        let cold_child = n.child[cold_dir];
        let hot_p_mult = &n.hot_p_mult[hot_dir];
        let hot_delta = &n.hot_delta[hot_dir];
        let z_cold = n.r_child[cold_dir];
        let cold_z_zero = ((n.flags >> (2 + cold_dir)) & 1) != 0;
        let push_anc = !HAS_REP || ((st.self_nested_mask >> lf) & 1) == 0;
        let gf = n.feature as usize;

        if HAS_REP && !push_anc {
            st.p_cache[id * NQ..(id + 1) * NQ].copy_from_slice(p_node);
        }

        if (!HAS_REP || n.rep_offset == u32::MAX) && (hot_child & cold_child) == u32::MAX {
            let hot_val = n.leaf_val[hot_dir];
            for q in 0..NQ {
                let pm = hot_p_mult[q];
                b_out[q] = (p_node[q] * pm) * hot_val;
                h_out[q] = pm * hot_val;
            }
            let mut phi_delta = contract_quad_exact::<NQ>(hot_delta, b_out);
            if !cold_z_zero {
                let cold_val = n.leaf_val[cold_dir];
                let vz = cold_val * z_cold;
                let mut pvz = [0.0_f64; NQ];
                for q in 0..NQ {
                    let t = p_node[q] * vz;
                    pvz[q] = t;
                    let omu = st.rule.one_minus_u[q];
                    b_out[q] += t * omu;
                    h_out[q] += vz * omu;
                }
                phi_delta -= sum_quad_exact::<NQ>(&pvz);
                st.main_k[gf] += phi_delta;
                if push_anc && anc_len > 0 {
                    let s = 0.5 * z_cold * (hot_val - cold_val);
                    let mut d_b = [0.0_f64; NQ];
                    for q in 0..NQ {
                        d_b[q] = p_node[q] * s;
                    }
                    let p = st.p;
                    for i in 0..anc_len {
                        let gi = st.anc_gf[i];
                        let v_dot = contract_quad_exact::<NQ>(&st.anc_delta[i], &d_b);
                        st.out_k[gi * p + gf] += v_dot;
                        st.out_k[gf * p + gi] += v_dot;
                    }
                }
            } else {
                st.main_k[gf] += phi_delta;
            }
            return;
        }

        let mut h_hot = [0.0_f64; NQ];
        if hot_child == u32::MAX {
            let v = n.leaf_val[hot_dir];
            h_hot = [v; NQ];
            for q in 0..NQ {
                let pm = hot_p_mult[q];
                b_out[q] = (p_node[q] * pm) * v;
                h_out[q] = pm * v;
            }
        } else {
            let mut p_child = [0.0_f64; NQ];
            for q in 0..NQ {
                p_child[q] = p_node[q] * hot_p_mult[q];
            }
            let next_anc_len = if push_anc {
                st.anc_gf[anc_len] = gf;
                st.anc_delta[anc_len] = *hot_delta;
                anc_len + 1
            } else {
                anc_len
            };
            eval_uncond_inter_node::<NQ, HAS_REP>(
                st,
                hot_child as usize,
                feat_o,
                &p_child,
                b_out,
                &mut h_hot,
                next_anc_len,
            );
            for q in 0..NQ {
                h_out[q] = hot_p_mult[q] * h_hot[q];
            }
        }
        let mut phi_delta = contract_quad_exact::<NQ>(hot_delta, b_out);

        if cold_z_zero {
            st.main_k[gf] += phi_delta;
            return;
        }

        let cold_feat_o = if HAS_REP {
            feat_o & !(1u64 << lf)
        } else {
            feat_o
        };

        let mut h_cold = [0.0_f64; NQ];
        if !HAS_REP || n.rep_offset == u32::MAX {
            if cold_child == u32::MAX {
                let v = n.leaf_val[cold_dir];
                h_cold = [v; NQ];
                let vz = v * z_cold;
                let mut pvz = [0.0_f64; NQ];
                for q in 0..NQ {
                    let t = p_node[q] * vz;
                    pvz[q] = t;
                    let omu = st.rule.one_minus_u[q];
                    b_out[q] += t * omu;
                    h_out[q] += vz * omu;
                }
                phi_delta -= sum_quad_exact::<NQ>(&pvz);
            } else {
                let mut p_child = [0.0_f64; NQ];
                let mut m_cold = [0.0_f64; NQ];
                for q in 0..NQ {
                    let mc = z_cold * st.rule.one_minus_u[q];
                    m_cold[q] = mc;
                    p_child[q] = p_node[q] * mc;
                }
                let mut b_cold = [0.0_f64; NQ];
                let next_anc_len = if push_anc {
                    st.anc_gf[anc_len] = gf;
                    st.anc_delta[anc_len] = st.rule.neg_inv_one_minus_u;
                    anc_len + 1
                } else {
                    anc_len
                };
                eval_uncond_inter_node::<NQ, HAS_REP>(
                    st,
                    cold_child as usize,
                    cold_feat_o,
                    &p_child,
                    &mut b_cold,
                    &mut h_cold,
                    next_anc_len,
                );
                phi_delta += contract_quad_exact::<NQ>(&st.rule.neg_inv_one_minus_u, &b_cold);
                for q in 0..NQ {
                    b_out[q] += b_cold[q];
                    h_out[q] += m_cold[q] * h_cold[q];
                }
            }
        } else {
            let off = n.rep_offset as usize;
            let z_new = st.rep_cold_quad[off] * z_cold;
            let cold_p_scale = &st.rep_cold_quad[off + 1..off + 1 + NQ];
            let delta_cold = &st.rep_cold_quad[off + 1 + NQ..off + 1 + 2 * NQ];
            let mut b_cold = [0.0_f64; NQ];
            if cold_child == u32::MAX {
                let v = n.leaf_val[cold_dir];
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
                eval_uncond_inter_node::<NQ, true>(
                    st,
                    cold_child as usize,
                    cold_feat_o,
                    &p_child,
                    &mut b_cold,
                    &mut h_cold,
                    anc_len,
                );
                for q in 0..NQ {
                    h_out[q] += m_cold[q] * h_cold[q];
                }
            }
            phi_delta += contract_quad_exact::<NQ>(delta_cold, &b_cold);
            for q in 0..NQ {
                b_out[q] += b_cold[q];
            }
        }

        st.main_k[gf] += phi_delta;

        if push_anc && anc_len > 0 {
            let scale = 0.5 * z_cold;
            let mut d_b = [0.0_f64; NQ];
            for q in 0..NQ {
                d_b[q] = (p_node[q] * scale) * (h_hot[q] - h_cold[q]);
            }
            let p = st.p;
            for i in 0..anc_len {
                let gi = st.anc_gf[i];
                let v_dot = contract_quad_exact::<NQ>(&st.anc_delta[i], &d_b);
                st.out_k[gi * p + gf] += v_dot;
                st.out_k[gf * p + gi] += v_dot;
            }
        }
    }

    struct HotDiffCtx<'a, const NQ: usize> {
        nodes: &'a [LinearSimdNode<NQ>],
        subtree_mask: &'a [u64],
        rep_cold_quad: &'a [f64],
        rule: &'a FixedGlSimdRule<NQ>,
        hot_dir_cache: &'a [u8],
        feat_o_cache: &'a [u64],
        p_cache: &'a [f64],
    }

    #[allow(clippy::too_many_arguments)]
    #[inline(always)]
    fn eval_cached_child<const NQ: usize, const COND_MODE: u8>(
        ctx: &HotDiffCtx<'_, NQ>,
        child_id: usize,
        cond_lf: u16,
        cond_bit: u64,
        feat_o: u64,
        p_child: &[f64; NQ],
        b_out: &mut [f64; NQ],
        d_phi: &mut [f64; 64],
    ) {
        if COND_MODE == 0 || (ctx.subtree_mask[child_id] & cond_bit) == 0 {
            eval_cached_subtree::<NQ, 0>(
                ctx, child_id, cond_lf, cond_bit, feat_o, p_child, b_out, d_phi,
            );
        } else {
            eval_cached_subtree::<NQ, COND_MODE>(
                ctx, child_id, cond_lf, cond_bit, feat_o, p_child, b_out, d_phi,
            );
        }
    }

    #[allow(clippy::too_many_arguments)]
    #[inline(always)]
    fn eval_cached_cold_stay_cold<const NQ: usize, const COND_MODE: u8>(
        ctx: &HotDiffCtx<'_, NQ>,
        child_id: u32,
        leaf_val: f64,
        z_e: f64,
        z_zero: bool,
        cond_lf: u16,
        cond_bit: u64,
        feat_o: u64,
        p_parent: &[f64; NQ],
        b_out: &mut [f64; NQ],
        d_phi: &mut [f64; 64],
    ) {
        if z_zero {
            *b_out = [0.0_f64; NQ];
            return;
        }
        if child_id == u32::MAX {
            let vz = leaf_val * z_e;
            for q in 0..NQ {
                b_out[q] = p_parent[q] * vz;
            }
        } else {
            let mut p_child = [0.0_f64; NQ];
            for q in 0..NQ {
                p_child[q] = p_parent[q] * z_e;
            }
            eval_cached_child::<NQ, COND_MODE>(
                ctx,
                child_id as usize,
                cond_lf,
                cond_bit,
                feat_o,
                &p_child,
                b_out,
                d_phi,
            );
        }
    }

    #[allow(clippy::too_many_arguments)]
    fn eval_cached_subtree<const NQ: usize, const COND_MODE: u8>(
        ctx: &HotDiffCtx<'_, NQ>,
        id: usize,
        cond_lf: u16,
        cond_bit: u64,
        feat_o: u64,
        p_node: &[f64; NQ],
        b_out: &mut [f64; NQ],
        d_phi: &mut [f64; 64],
    ) {
        let n = &ctx.nodes[id];
        let hot_dir = usize::from(ctx.hot_dir_cache[id]);

        if COND_MODE == 2 && n.local_feat == cond_lf {
            eval_cached_cold_stay_cold::<NQ, 2>(
                ctx,
                n.child[0],
                n.leaf_val[0],
                n.r_child[0],
                (n.flags & LIN_SIMD_FLAG_LEFT_Z_ZERO) != 0,
                cond_lf,
                cond_bit,
                feat_o,
                p_node,
                b_out,
                d_phi,
            );
            if (n.flags & LIN_SIMD_FLAG_RIGHT_Z_ZERO) == 0 {
                let mut b_right = [0.0_f64; NQ];
                eval_cached_cold_stay_cold::<NQ, 2>(
                    ctx,
                    n.child[1],
                    n.leaf_val[1],
                    n.r_child[1],
                    false,
                    cond_lf,
                    cond_bit,
                    feat_o,
                    p_node,
                    &mut b_right,
                    d_phi,
                );
                for q in 0..NQ {
                    b_out[q] += b_right[q];
                }
            }
            return;
        }

        let lf = usize::from(n.local_feat);
        if ((feat_o >> lf) & 1) == 0 {
            eval_cached_cold_stay_cold::<NQ, COND_MODE>(
                ctx,
                n.child[0],
                n.leaf_val[0],
                n.r_child[0],
                (n.flags & LIN_SIMD_FLAG_LEFT_Z_ZERO) != 0,
                cond_lf,
                cond_bit,
                feat_o,
                p_node,
                b_out,
                d_phi,
            );
            let mut b_right = [0.0_f64; NQ];
            eval_cached_cold_stay_cold::<NQ, COND_MODE>(
                ctx,
                n.child[1],
                n.leaf_val[1],
                n.r_child[1],
                (n.flags & LIN_SIMD_FLAG_RIGHT_Z_ZERO) != 0,
                cond_lf,
                cond_bit,
                feat_o,
                p_node,
                &mut b_right,
                d_phi,
            );
            for q in 0..NQ {
                b_out[q] += b_right[q];
            }
            return;
        }

        let cold_dir = hot_dir ^ 1;
        let hot_child = n.child[hot_dir];
        let cold_child = n.child[cold_dir];
        let hot_p_mult = &n.hot_p_mult[hot_dir];
        let z_cold = n.r_child[cold_dir];
        let cold_z_zero = ((n.flags >> (2 + cold_dir)) & 1) != 0;

        if n.rep_offset == u32::MAX && (hot_child & cold_child) == u32::MAX {
            let hot_val = n.leaf_val[hot_dir];
            for q in 0..NQ {
                b_out[q] = (p_node[q] * hot_p_mult[q]) * hot_val;
            }
            let mut phi_delta = contract_quad_exact::<NQ>(&n.hot_delta[hot_dir], b_out);
            if !cold_z_zero {
                let vz = n.leaf_val[cold_dir] * z_cold;
                let mut pvz = [0.0_f64; NQ];
                for q in 0..NQ {
                    let t = p_node[q] * vz;
                    pvz[q] = t;
                    b_out[q] += t * ctx.rule.one_minus_u[q];
                }
                phi_delta -= sum_quad_exact::<NQ>(&pvz);
            }
            d_phi[lf & 63] += phi_delta;
            return;
        }

        if hot_child == u32::MAX {
            let v = n.leaf_val[hot_dir];
            for q in 0..NQ {
                b_out[q] = (p_node[q] * hot_p_mult[q]) * v;
            }
        } else {
            let mut p_child = [0.0_f64; NQ];
            for q in 0..NQ {
                p_child[q] = p_node[q] * hot_p_mult[q];
            }
            eval_cached_child::<NQ, COND_MODE>(
                ctx,
                hot_child as usize,
                cond_lf,
                cond_bit,
                feat_o,
                &p_child,
                b_out,
                d_phi,
            );
        }
        let mut phi_delta = contract_quad_exact::<NQ>(&n.hot_delta[hot_dir], b_out);

        if cold_z_zero {
            d_phi[lf & 63] += phi_delta;
            return;
        }

        let cold_feat_o = feat_o & !(1u64 << lf);
        if n.rep_offset == u32::MAX {
            if cold_child == u32::MAX {
                let vz = n.leaf_val[cold_dir] * z_cold;
                let mut pvz = [0.0_f64; NQ];
                for q in 0..NQ {
                    let t = p_node[q] * vz;
                    pvz[q] = t;
                    b_out[q] += t * ctx.rule.one_minus_u[q];
                }
                phi_delta -= sum_quad_exact::<NQ>(&pvz);
            } else {
                let mut p_child = [0.0_f64; NQ];
                for q in 0..NQ {
                    p_child[q] = (p_node[q] * z_cold) * ctx.rule.one_minus_u[q];
                }
                let mut b_cold = [0.0_f64; NQ];
                eval_cached_child::<NQ, COND_MODE>(
                    ctx,
                    cold_child as usize,
                    cond_lf,
                    cond_bit,
                    cold_feat_o,
                    &p_child,
                    &mut b_cold,
                    d_phi,
                );
                phi_delta += contract_quad_exact::<NQ>(&ctx.rule.neg_inv_one_minus_u, &b_cold);
                for q in 0..NQ {
                    b_out[q] += b_cold[q];
                }
            }
        } else {
            let off = n.rep_offset as usize;
            let z_new = ctx.rep_cold_quad[off] * z_cold;
            let cold_p_scale = &ctx.rep_cold_quad[off + 1..off + 1 + NQ];
            let delta_cold = &ctx.rep_cold_quad[off + 1 + NQ..off + 1 + 2 * NQ];
            let mut b_cold = [0.0_f64; NQ];
            if cold_child == u32::MAX {
                let vz_new = z_new * n.leaf_val[cold_dir];
                for q in 0..NQ {
                    b_cold[q] = (p_node[q] * vz_new) * cold_p_scale[q];
                }
            } else {
                let mut p_child = [0.0_f64; NQ];
                for q in 0..NQ {
                    p_child[q] = (p_node[q] * z_new) * cold_p_scale[q];
                }
                eval_cached_child::<NQ, COND_MODE>(
                    ctx,
                    cold_child as usize,
                    cond_lf,
                    cond_bit,
                    cold_feat_o,
                    &p_child,
                    &mut b_cold,
                    d_phi,
                );
            }
            phi_delta += contract_quad_exact::<NQ>(delta_cold, &b_cold);
            for q in 0..NQ {
                b_out[q] += b_cold[q];
            }
        }

        d_phi[lf & 63] += phi_delta;
    }

    #[allow(clippy::too_many_arguments)]
    fn eval_fused_diff_in_hot<const NQ: usize>(
        ctx: &HotDiffCtx<'_, NQ>,
        id: usize,
        lj: u16,
        lj_bit: u64,
        feat_o: u64,
        p_in: &[f64; NQ],
        z_acc: f64,
        b_out: &mut [f64; NQ],
        d_phi: &mut [f64; 64],
    ) {
        let n = &ctx.nodes[id];
        let hot_dir = usize::from(ctx.hot_dir_cache[id]);
        let cold_dir = hot_dir ^ 1;

        if n.local_feat == lj {
            let hot_child = n.child[hot_dir];
            let cold_child = n.child[cold_dir];
            let z_hot2 = n.r_child[hot_dir];
            let z_cold2 = n.r_child[cold_dir];
            let z_acc_hot = z_acc * z_hot2;
            let diff_hot = 1.0 - z_acc_hot;

            let mut b_hot = [0.0_f64; NQ];
            if hot_child == u32::MAX {
                let s = diff_hot * n.leaf_val[hot_dir];
                for q in 0..NQ {
                    b_hot[q] = p_in[q] * s;
                }
            } else if (ctx.subtree_mask[hot_child as usize] & lj_bit) == 0 {
                if diff_hot != 0.0 {
                    let mut p_scaled = [0.0_f64; NQ];
                    for q in 0..NQ {
                        p_scaled[q] = p_in[q] * diff_hot;
                    }
                    eval_cached_subtree::<NQ, 0>(
                        ctx,
                        hot_child as usize,
                        lj,
                        lj_bit,
                        feat_o,
                        &p_scaled,
                        &mut b_hot,
                        d_phi,
                    );
                }
            } else {
                eval_fused_diff_in_hot::<NQ>(
                    ctx,
                    hot_child as usize,
                    lj,
                    lj_bit,
                    feat_o,
                    p_in,
                    z_acc_hot,
                    &mut b_hot,
                    d_phi,
                );
            }

            let mut b_cold = [0.0_f64; NQ];
            let s_cold = -z_acc * z_cold2;
            if s_cold != 0.0 {
                if cold_child == u32::MAX {
                    let s = s_cold * n.leaf_val[cold_dir];
                    for q in 0..NQ {
                        b_cold[q] = p_in[q] * s;
                    }
                } else {
                    let mut p_scaled = [0.0_f64; NQ];
                    for q in 0..NQ {
                        p_scaled[q] = p_in[q] * s_cold;
                    }
                    eval_cached_child::<NQ, 2>(
                        ctx,
                        cold_child as usize,
                        lj,
                        lj_bit,
                        feat_o,
                        &p_scaled,
                        &mut b_cold,
                        d_phi,
                    );
                }
            }

            for q in 0..NQ {
                b_out[q] = b_hot[q] + b_cold[q];
            }
            return;
        }

        let diff_scale = 1.0 - z_acc;
        let lf = usize::from(n.local_feat);
        if ((feat_o >> lf) & 1) == 0 {
            if (n.flags & LIN_SIMD_FLAG_LEFT_Z_ZERO) != 0 {
                *b_out = [0.0_f64; NQ];
            } else {
                let lc = n.child[0];
                let zl = n.r_child[0];
                if lc == u32::MAX {
                    let s = diff_scale * zl * n.leaf_val[0];
                    for q in 0..NQ {
                        b_out[q] = p_in[q] * s;
                    }
                } else if (ctx.subtree_mask[lc as usize] & lj_bit) == 0 {
                    if diff_scale != 0.0 {
                        let s = diff_scale * zl;
                        let mut p_child = [0.0_f64; NQ];
                        for q in 0..NQ {
                            p_child[q] = p_in[q] * s;
                        }
                        eval_cached_subtree::<NQ, 0>(
                            ctx,
                            lc as usize,
                            lj,
                            lj_bit,
                            feat_o,
                            &p_child,
                            b_out,
                            d_phi,
                        );
                    } else {
                        *b_out = [0.0_f64; NQ];
                    }
                } else {
                    let mut p_child = [0.0_f64; NQ];
                    for q in 0..NQ {
                        p_child[q] = p_in[q] * zl;
                    }
                    eval_fused_diff_in_hot::<NQ>(
                        ctx,
                        lc as usize,
                        lj,
                        lj_bit,
                        feat_o,
                        &p_child,
                        z_acc,
                        b_out,
                        d_phi,
                    );
                }
            }

            if (n.flags & LIN_SIMD_FLAG_RIGHT_Z_ZERO) == 0 {
                let rc = n.child[1];
                let zr = n.r_child[1];
                let mut b_right = [0.0_f64; NQ];
                if rc == u32::MAX {
                    let s = diff_scale * zr * n.leaf_val[1];
                    for q in 0..NQ {
                        b_right[q] = p_in[q] * s;
                    }
                } else if (ctx.subtree_mask[rc as usize] & lj_bit) == 0 {
                    if diff_scale != 0.0 {
                        let s = diff_scale * zr;
                        let mut p_child = [0.0_f64; NQ];
                        for q in 0..NQ {
                            p_child[q] = p_in[q] * s;
                        }
                        eval_cached_subtree::<NQ, 0>(
                            ctx,
                            rc as usize,
                            lj,
                            lj_bit,
                            feat_o,
                            &p_child,
                            &mut b_right,
                            d_phi,
                        );
                    }
                } else {
                    let mut p_child = [0.0_f64; NQ];
                    for q in 0..NQ {
                        p_child[q] = p_in[q] * zr;
                    }
                    eval_fused_diff_in_hot::<NQ>(
                        ctx,
                        rc as usize,
                        lj,
                        lj_bit,
                        feat_o,
                        &p_child,
                        z_acc,
                        &mut b_right,
                        d_phi,
                    );
                }
                for q in 0..NQ {
                    b_out[q] += b_right[q];
                }
            }
            return;
        }

        let hot_child = n.child[hot_dir];
        let cold_child = n.child[cold_dir];
        let hot_p_mult = &n.hot_p_mult[hot_dir];
        let z_cold = n.r_child[cold_dir];
        let cold_z_zero = ((n.flags >> (2 + cold_dir)) & 1) != 0;

        if hot_child == u32::MAX {
            let s = diff_scale * n.leaf_val[hot_dir];
            for q in 0..NQ {
                b_out[q] = (p_in[q] * hot_p_mult[q]) * s;
            }
        } else if (ctx.subtree_mask[hot_child as usize] & lj_bit) == 0 {
            if diff_scale != 0.0 {
                let mut p_child = [0.0_f64; NQ];
                for q in 0..NQ {
                    p_child[q] = (p_in[q] * diff_scale) * hot_p_mult[q];
                }
                eval_cached_subtree::<NQ, 0>(
                    ctx,
                    hot_child as usize,
                    lj,
                    lj_bit,
                    feat_o,
                    &p_child,
                    b_out,
                    d_phi,
                );
            } else {
                *b_out = [0.0_f64; NQ];
            }
        } else {
            let mut p_child = [0.0_f64; NQ];
            for q in 0..NQ {
                p_child[q] = p_in[q] * hot_p_mult[q];
            }
            eval_fused_diff_in_hot::<NQ>(
                ctx,
                hot_child as usize,
                lj,
                lj_bit,
                feat_o,
                &p_child,
                z_acc,
                b_out,
                d_phi,
            );
        }
        let mut phi_delta = contract_quad_exact::<NQ>(&n.hot_delta[hot_dir], b_out);

        if cold_z_zero {
            d_phi[lf & 63] += phi_delta;
            return;
        }

        let cold_feat_o = feat_o & !(1u64 << lf);
        if n.rep_offset == u32::MAX {
            if cold_child == u32::MAX {
                let vz = (diff_scale * z_cold) * n.leaf_val[cold_dir];
                let mut pvz = [0.0_f64; NQ];
                for q in 0..NQ {
                    let t = p_in[q] * vz;
                    pvz[q] = t;
                    b_out[q] += t * ctx.rule.one_minus_u[q];
                }
                phi_delta -= sum_quad_exact::<NQ>(&pvz);
            } else if (ctx.subtree_mask[cold_child as usize] & lj_bit) == 0 {
                if diff_scale != 0.0 {
                    let s = diff_scale * z_cold;
                    let mut p_child = [0.0_f64; NQ];
                    for q in 0..NQ {
                        p_child[q] = (p_in[q] * s) * ctx.rule.one_minus_u[q];
                    }
                    let mut b_cold = [0.0_f64; NQ];
                    eval_cached_subtree::<NQ, 0>(
                        ctx,
                        cold_child as usize,
                        lj,
                        lj_bit,
                        cold_feat_o,
                        &p_child,
                        &mut b_cold,
                        d_phi,
                    );
                    phi_delta += contract_quad_exact::<NQ>(&ctx.rule.neg_inv_one_minus_u, &b_cold);
                    for q in 0..NQ {
                        b_out[q] += b_cold[q];
                    }
                }
            } else {
                let mut p_child = [0.0_f64; NQ];
                for q in 0..NQ {
                    p_child[q] = (p_in[q] * z_cold) * ctx.rule.one_minus_u[q];
                }
                let mut b_cold = [0.0_f64; NQ];
                eval_fused_diff_in_hot::<NQ>(
                    ctx,
                    cold_child as usize,
                    lj,
                    lj_bit,
                    cold_feat_o,
                    &p_child,
                    z_acc,
                    &mut b_cold,
                    d_phi,
                );
                phi_delta += contract_quad_exact::<NQ>(&ctx.rule.neg_inv_one_minus_u, &b_cold);
                for q in 0..NQ {
                    b_out[q] += b_cold[q];
                }
            }
        } else {
            let off = n.rep_offset as usize;
            let z_new = ctx.rep_cold_quad[off] * z_cold;
            let cold_p_scale = &ctx.rep_cold_quad[off + 1..off + 1 + NQ];
            let delta_cold = &ctx.rep_cold_quad[off + 1 + NQ..off + 1 + 2 * NQ];
            let mut b_cold = [0.0_f64; NQ];
            if cold_child == u32::MAX {
                let vz_new = (diff_scale * z_new) * n.leaf_val[cold_dir];
                for q in 0..NQ {
                    b_cold[q] = (p_in[q] * vz_new) * cold_p_scale[q];
                }
                phi_delta += contract_quad_exact::<NQ>(delta_cold, &b_cold);
                for q in 0..NQ {
                    b_out[q] += b_cold[q];
                }
            } else if (ctx.subtree_mask[cold_child as usize] & lj_bit) == 0 {
                if diff_scale != 0.0 {
                    let s = diff_scale * z_new;
                    let mut p_child = [0.0_f64; NQ];
                    for q in 0..NQ {
                        p_child[q] = (p_in[q] * s) * cold_p_scale[q];
                    }
                    eval_cached_subtree::<NQ, 0>(
                        ctx,
                        cold_child as usize,
                        lj,
                        lj_bit,
                        cold_feat_o,
                        &p_child,
                        &mut b_cold,
                        d_phi,
                    );
                    phi_delta += contract_quad_exact::<NQ>(delta_cold, &b_cold);
                    for q in 0..NQ {
                        b_out[q] += b_cold[q];
                    }
                }
            } else {
                let mut p_child = [0.0_f64; NQ];
                for q in 0..NQ {
                    p_child[q] = (p_in[q] * z_new) * cold_p_scale[q];
                }
                eval_fused_diff_in_hot::<NQ>(
                    ctx,
                    cold_child as usize,
                    lj,
                    lj_bit,
                    cold_feat_o,
                    &p_child,
                    z_acc,
                    &mut b_cold,
                    d_phi,
                );
                phi_delta += contract_quad_exact::<NQ>(delta_cold, &b_cold);
                for q in 0..NQ {
                    b_out[q] += b_cold[q];
                }
            }
        }

        d_phi[lf & 63] += phi_delta;
    }

    fn eval_diff_above<const NQ: usize>(
        ctx: &HotDiffCtx<'_, NQ>,
        lj: u16,
        lj_bit: u64,
        id: usize,
        d_b_out: &mut [f64; NQ],
        d_phi: &mut [f64; 64],
    ) {
        let n = &ctx.nodes[id];
        let hot_dir = usize::from(ctx.hot_dir_cache[id]);
        let cold_dir = hot_dir ^ 1;
        let hot_child = n.child[hot_dir];
        let cold_child = n.child[cold_dir];

        if n.local_feat == lj {
            let mut p_u = [0.0_f64; NQ];
            p_u.copy_from_slice(&ctx.p_cache[id * NQ..(id + 1) * NQ]);
            let saved_mask = ctx.feat_o_cache[id];
            let z_hot = n.r_child[hot_dir];
            let z_cold = n.r_child[cold_dir];
            let cold_z_zero = ((n.flags >> (2 + cold_dir)) & 1) != 0;

            let mut d_b_hot = [0.0_f64; NQ];
            if hot_child == u32::MAX {
                let s = 0.5 * z_cold * n.leaf_val[hot_dir];
                for q in 0..NQ {
                    d_b_hot[q] = p_u[q] * s;
                }
            } else if (ctx.subtree_mask[hot_child as usize] & lj_bit) == 0 {
                if !cold_z_zero {
                    let s = 0.5 * z_cold;
                    let mut p_in = [0.0_f64; NQ];
                    for q in 0..NQ {
                        p_in[q] = p_u[q] * s;
                    }
                    eval_cached_subtree::<NQ, 0>(
                        ctx,
                        hot_child as usize,
                        lj,
                        lj_bit,
                        saved_mask,
                        &p_in,
                        &mut d_b_hot,
                        d_phi,
                    );
                }
            } else {
                let mut p_in = [0.0_f64; NQ];
                for q in 0..NQ {
                    p_in[q] = 0.5 * p_u[q];
                }
                eval_fused_diff_in_hot::<NQ>(
                    ctx,
                    hot_child as usize,
                    lj,
                    lj_bit,
                    saved_mask,
                    &p_in,
                    z_hot,
                    &mut d_b_hot,
                    d_phi,
                );
            }

            let mut d_b_cold = [0.0_f64; NQ];
            if !cold_z_zero {
                if cold_child == u32::MAX {
                    let s = -0.5 * z_cold * n.leaf_val[cold_dir];
                    for q in 0..NQ {
                        d_b_cold[q] = p_u[q] * s;
                    }
                } else {
                    let s = -0.5 * z_cold;
                    let mut p_in = [0.0_f64; NQ];
                    for q in 0..NQ {
                        p_in[q] = p_u[q] * s;
                    }
                    if (ctx.subtree_mask[cold_child as usize] & lj_bit) == 0 {
                        eval_cached_subtree::<NQ, 0>(
                            ctx,
                            cold_child as usize,
                            lj,
                            lj_bit,
                            saved_mask,
                            &p_in,
                            &mut d_b_cold,
                            d_phi,
                        );
                    } else {
                        eval_cached_subtree::<NQ, 2>(
                            ctx,
                            cold_child as usize,
                            lj,
                            lj_bit,
                            saved_mask,
                            &p_in,
                            &mut d_b_cold,
                            d_phi,
                        );
                    }
                }
            }

            for q in 0..NQ {
                d_b_out[q] = d_b_hot[q] + d_b_cold[q];
            }
            return;
        }

        let lf = usize::from(n.local_feat);
        let is_hot = ((ctx.feat_o_cache[id] >> lf) & 1) != 0;

        if is_hot {
            let has_hot =
                hot_child != u32::MAX && ((ctx.subtree_mask[hot_child as usize] & lj_bit) != 0);
            let cold_z_zero = ((n.flags >> (2 + cold_dir)) & 1) != 0;
            let has_cold = !cold_z_zero
                && cold_child != u32::MAX
                && ((ctx.subtree_mask[cold_child as usize] & lj_bit) != 0);

            let mut phi_delta = 0.0_f64;
            if has_hot {
                eval_diff_above::<NQ>(ctx, lj, lj_bit, hot_child as usize, d_b_out, d_phi);
                phi_delta += contract_quad_exact::<NQ>(&n.hot_delta[hot_dir], d_b_out);
            } else {
                *d_b_out = [0.0_f64; NQ];
            }

            if has_cold {
                let mut d_b_cold = [0.0_f64; NQ];
                eval_diff_above::<NQ>(ctx, lj, lj_bit, cold_child as usize, &mut d_b_cold, d_phi);
                if n.rep_offset == u32::MAX {
                    phi_delta +=
                        contract_quad_exact::<NQ>(&ctx.rule.neg_inv_one_minus_u, &d_b_cold);
                } else {
                    let off = n.rep_offset as usize;
                    let delta_cold = &ctx.rep_cold_quad[off + 1 + NQ..off + 1 + 2 * NQ];
                    phi_delta += contract_quad_exact::<NQ>(delta_cold, &d_b_cold);
                }
                for q in 0..NQ {
                    d_b_out[q] += d_b_cold[q];
                }
            }

            d_phi[lf & 63] += phi_delta;
        } else {
            let has_left = (n.flags & LIN_SIMD_FLAG_LEFT_Z_ZERO) == 0
                && n.child[0] != u32::MAX
                && ((ctx.subtree_mask[n.child[0] as usize] & lj_bit) != 0);
            let has_right = (n.flags & LIN_SIMD_FLAG_RIGHT_Z_ZERO) == 0
                && n.child[1] != u32::MAX
                && ((ctx.subtree_mask[n.child[1] as usize] & lj_bit) != 0);

            if has_left {
                eval_diff_above::<NQ>(ctx, lj, lj_bit, n.child[0] as usize, d_b_out, d_phi);
            } else {
                *d_b_out = [0.0_f64; NQ];
            }

            if has_right {
                let mut d_b_right = [0.0_f64; NQ];
                eval_diff_above::<NQ>(ctx, lj, lj_bit, n.child[1] as usize, &mut d_b_right, d_phi);
                for q in 0..NQ {
                    d_b_out[q] += d_b_right[q];
                }
            }
        }
    }

    #[allow(clippy::too_many_arguments)]
    pub(super) fn run_step2_diff<const NQ: usize>(
        nodes: &[LinearSimdNode<NQ>],
        internal_subtree_mask: &[u64],
        rep_cold_quad: &[f64],
        self_nested_mask: u64,
        local_to_global: &[u32],
        rule: &FixedGlSimdRule<NQ>,
        p_features: usize,
        hot_dir_cache: &[u8],
        feat_o_cache: &[u64],
        p_cache: &[f64],
        out_k: &mut [f64],
    ) {
        let u_t = local_to_global.len();
        let ctx = HotDiffCtx::<NQ> {
            nodes,
            subtree_mask: internal_subtree_mask,
            rep_cold_quad,
            rule,
            hot_dir_cache,
            feat_o_cache,
            p_cache,
        };
        let mut d_phi = [0.0_f64; 64];
        let mut d_b = [0.0_f64; NQ];
        let mut nested_iter = self_nested_mask;
        while nested_iter != 0 {
            let lj = nested_iter.trailing_zeros() as usize;
            nested_iter &= nested_iter - 1;
            let gj = local_to_global[lj] as usize;
            d_phi[..u_t].fill(0.0);

            eval_diff_above::<NQ>(&ctx, lj as u16, 1u64 << lj, 0, &mut d_b, &mut d_phi);

            for (li, &gi_u32) in local_to_global.iter().enumerate() {
                if li != lj {
                    let gi = gi_u32 as usize;
                    let val = d_phi[li];
                    out_k[gi * p_features + gj] += val;
                    if ((self_nested_mask >> li) & 1) == 0 {
                        out_k[gj * p_features + gi] += val;
                    }
                }
            }
        }
    }

    #[allow(clippy::too_many_arguments)]
    pub(super) fn eval_linear_hot_interactions<const NQ: usize>(
        nodes: &[LinearSimdNode<NQ>],
        internal_subtree_mask: &[u64],
        rep_cold_quad: &[f64],
        self_nested_mask: u64,
        local_to_global: &[u32],
        rule: &FixedGlSimdRule<NQ>,
        x_local: &[f64],
        p_features: usize,
        hot_dir_cache: &mut [u8],
        feat_o_cache: &mut [u64],
        p_cache: &mut [f64],
        main_k: &mut [f64],
        out_k: &mut [f64],
    ) {
        let u_t = local_to_global.len();
        if nodes.is_empty() || u_t == 0 {
            return;
        }
        if u_t < 2 {
            eval_linear_hot_tree::<NQ>(
                nodes,
                rep_cold_quad,
                self_nested_mask,
                rule,
                x_local,
                false,
                main_k,
            );
            return;
        }

        let mut b_root = [0.0_f64; NQ];
        let mut h_root = [0.0_f64; NQ];
        {
            let mut st = HotInterState::<NQ> {
                nodes,
                rep_cold_quad,
                rule,
                x_local,
                p: p_features,
                self_nested_mask,
                anc_gf: [0usize; HOT_INTER_MAX_ANC],
                anc_delta: [[0.0_f64; NQ]; HOT_INTER_MAX_ANC],
                main_k,
                out_k,
                hot_dir_cache,
                feat_o_cache,
                p_cache,
            };
            if self_nested_mask == 0 {
                eval_uncond_inter_node::<NQ, false>(
                    &mut st,
                    0,
                    u64::MAX,
                    &rule.w,
                    &mut b_root,
                    &mut h_root,
                    0,
                );
                return;
            }
            eval_uncond_inter_node::<NQ, true>(
                &mut st,
                0,
                u64::MAX,
                &rule.w,
                &mut b_root,
                &mut h_root,
                0,
            );
        }

        run_step2_diff::<NQ>(
            nodes,
            internal_subtree_mask,
            rep_cold_quad,
            self_nested_mask,
            local_to_global,
            rule,
            p_features,
            hot_dir_cache,
            feat_o_cache,
            p_cache,
            out_k,
        );
    }

    #[allow(clippy::too_many_arguments)]
    pub(super) fn inter_propagate_ancestors(
        anc_gf: &[usize],
        anc_delta: &[f64],
        anc_len: usize,
        d_b: &[f64],
        nq: usize,
        gf: usize,
        p: usize,
        out_k: &mut [f64],
    ) -> bool {
        let d_b = &d_b[..nq];
        for i in 0..anc_len {
            let delta = &anc_delta[i * nq..(i + 1) * nq];
            let v_dot = if nq == 8 {
                let s0 = delta[0] * d_b[0] + delta[4] * d_b[4];
                let s1 = delta[1] * d_b[1] + delta[5] * d_b[5];
                let s2 = delta[2] * d_b[2] + delta[6] * d_b[6];
                let s3 = delta[3] * d_b[3] + delta[7] * d_b[7];
                (s0 + s1) + (s2 + s3)
            } else if nq == 4 {
                (delta[0] * d_b[0] + delta[1] * d_b[1]) + (delta[2] * d_b[2] + delta[3] * d_b[3])
            } else if nq == 2 {
                delta[0] * d_b[0] + delta[1] * d_b[1]
            } else if nq == 1 {
                delta[0] * d_b[0]
            } else {
                let mut s0 = 0.0_f64;
                let mut s1 = 0.0_f64;
                let mut s2 = 0.0_f64;
                let mut s3 = 0.0_f64;
                let mut q = 0usize;
                while q + 4 <= nq {
                    s0 += delta[q] * d_b[q];
                    s1 += delta[q + 1] * d_b[q + 1];
                    s2 += delta[q + 2] * d_b[q + 2];
                    s3 += delta[q + 3] * d_b[q + 3];
                    q += 4;
                }
                let mut s = (s0 + s1) + (s2 + s3);
                while q < nq {
                    s += delta[q] * d_b[q];
                    q += 1;
                }
                s
            };
            if !v_dot.is_finite() {
                return false;
            }
            let gi = anc_gf[i];
            out_k[gi * p + gf] += v_dot;
            out_k[gf * p + gi] += v_dot;
        }
        true
    }

    pub(super) fn finalize_interactions_matrix(
        active_feats: &[u32],
        p: usize,
        main_k: &[f64],
        out_k: &mut [f64],
    ) {
        if p == 0 || active_feats.is_empty() {
            return;
        }
        let n_active = active_feats.len();
        for a in 0..n_active {
            let gi = active_feats[a] as usize;
            for &gj_u32 in &active_feats[a + 1..] {
                let gj = gj_u32 as usize;
                // Adding `+0.0` canonicalizes `-0.0` -> `+0.0` in IEEE-754 RNE without altering
                // any non-zero float.
                let sym = 0.5 * (out_k[gi * p + gj] + out_k[gj * p + gi]) + 0.0;
                out_k[gi * p + gj] = sym;
                out_k[gj * p + gi] = sym;
            }
        }
        for &gi_u32 in active_feats {
            let gi = gi_u32 as usize;
            out_k[gi * p + gi] = 0.0;
            let mut off_sum = 0.0_f64;
            for &gj_u32 in active_feats {
                let gj = gj_u32 as usize;
                if gj != gi {
                    off_sum += out_k[gi * p + gj];
                }
            }
            out_k[gi * p + gi] = (main_k[gi] - off_sum) + 0.0;
        }
    }
}

// ---------------------------------------------------------------------------
// x86_64 AVX2+FMA & AVX-512 Kernels (Strict Single-Op `unsafe`, Strict Provenance)
// ---------------------------------------------------------------------------

#[cfg(target_arch = "x86_64")]
mod simd_x86 {
    use super::*;

    // =========================================================================
    // AVX2 + FMA Submodule (`#[target_feature(enable = "avx2,fma")]`)
    // =========================================================================
    pub(super) mod avx2 {
        use core::arch::x86_64::{
            __m128d, __m256d, __m256i, _CMP_LE_OQ, _CMP_LT_OQ, _CMP_UNORD_Q, _mm_add_pd,
            _mm_cvtsd_f64, _mm_fmadd_pd, _mm_fnmadd_pd, _mm_hadd_pd, _mm_loadu_pd, _mm_mul_pd,
            _mm_set_pd, _mm_set1_pd, _mm_setzero_pd, _mm_storeu_pd, _mm_sub_pd, _mm_unpackhi_pd,
            _mm256_add_epi8, _mm256_add_pd, _mm256_and_si256, _mm256_andnot_si256,
            _mm256_castpd256_pd128, _mm256_castsi256_si128, _mm256_cmp_pd, _mm256_cvtepi32_pd,
            _mm256_extractf128_pd, _mm256_fmadd_pd, _mm256_fnmadd_pd, _mm256_hadd_pd,
            _mm256_loadu_pd, _mm256_loadu_si256, _mm256_movemask_pd, _mm256_mul_pd, _mm256_or_pd,
            _mm256_or_si256, _mm256_permute2f128_pd, _mm256_permutevar8x32_epi32, _mm256_sad_epu8,
            _mm256_set_pd, _mm256_set1_epi8, _mm256_set1_epi64x, _mm256_set1_pd, _mm256_setr_epi8,
            _mm256_setr_epi32, _mm256_setzero_pd, _mm256_setzero_si256, _mm256_shuffle_epi8,
            _mm256_srli_epi16, _mm256_storeu_pd, _mm256_storeu_si256, _mm256_sub_pd,
            _mm256_unpackhi_pd, _mm256_unpacklo_pd,
        };

        use super::*;

        #[inline]
        #[target_feature(enable = "avx2,fma")]
        #[allow(unsafe_code)]
        pub(in crate::kernels::shap_simd) fn load_u64x4(s: &[u64], off: usize) -> __m256i {
            let sub = &s[off..off + 4];
            let ptr = sub.as_ptr().cast::<__m256i>();
            // SAFETY: `sub` has length 4 (`32` initialized bytes with full 32-byte provenance);
            // `_mm256_loadu_si256` requires no alignment beyond 1 byte.
            unsafe { _mm256_loadu_si256(ptr) }
        }

        #[inline]
        #[target_feature(enable = "avx2,fma")]
        #[allow(unsafe_code)]
        pub(in crate::kernels::shap_simd) fn store_u64x4(s: &mut [u64], off: usize, v: __m256i) {
            let sub = &mut s[off..off + 4];
            let ptr = sub.as_mut_ptr().cast::<__m256i>();
            // SAFETY: `sub` has length 4 (`32` writable bytes with exclusive 32-byte provenance);
            // `_mm256_storeu_si256` requires no alignment beyond 1 byte.
            unsafe { _mm256_storeu_si256(ptr, v) };
        }

        #[inline]
        #[target_feature(enable = "avx2,fma")]
        pub(in crate::kernels::shap_simd) fn eval_goes_left_mask4<const NQ: usize>(
            n: &LinearSimdNode<NQ>,
            x4: &[f64; 4],
            group_mask: u8,
        ) -> u8 {
            let vx = load_f64x4(x4, 0);
            let vt = _mm256_set1_pd(n.threshold);
            let cmp = if (n.flags & LIN_SIMD_FLAG_STRICT_LT) != 0 {
                _mm256_cmp_pd::<_CMP_LT_OQ>(vx, vt)
            } else {
                _mm256_cmp_pd::<_CMP_LE_OQ>(vx, vt)
            };
            let gl = if (n.flags & LIN_SIMD_FLAG_DEFAULT_LEFT) != 0 {
                _mm256_or_pd(cmp, _mm256_cmp_pd::<_CMP_UNORD_Q>(vx, vt))
            } else {
                cmp
            };
            (_mm256_movemask_pd(gl) as u8) & group_mask
        }

        #[inline]
        #[target_feature(enable = "avx2,fma")]
        #[allow(unsafe_code)]
        pub(in crate::kernels::shap_simd) fn load_f64x2(s: &[f64], off: usize) -> __m128d {
            let sub = &s[off..off + 2];
            let ptr = sub.as_ptr();
            // SAFETY: `sub` has length 2 (`16` initialized bytes with full 16-byte provenance);
            // `_mm_loadu_pd` requires no alignment beyond 1 byte.
            unsafe { _mm_loadu_pd(ptr) }
        }

        #[inline]
        #[target_feature(enable = "avx2,fma")]
        #[allow(unsafe_code)]
        pub(in crate::kernels::shap_simd) fn store_f64x2(s: &mut [f64], off: usize, v: __m128d) {
            let sub = &mut s[off..off + 2];
            let ptr = sub.as_mut_ptr();
            // SAFETY: `sub` has length 2 (`16` writable bytes with exclusive 16-byte provenance);
            // `_mm_storeu_pd` requires no alignment beyond 1 byte.
            unsafe { _mm_storeu_pd(ptr, v) };
        }

        #[inline]
        #[target_feature(enable = "avx2,fma")]
        #[allow(unsafe_code)]
        pub(in crate::kernels::shap_simd) fn load_f64x4(s: &[f64], off: usize) -> __m256d {
            let sub = &s[off..off + 4];
            let ptr = sub.as_ptr();
            // SAFETY: `sub` has length 4 (`32` initialized bytes with full 32-byte provenance);
            // `_mm256_loadu_pd` requires no alignment beyond 1 byte.
            unsafe { _mm256_loadu_pd(ptr) }
        }

        #[inline]
        #[target_feature(enable = "avx2,fma")]
        #[allow(unsafe_code)]
        pub(in crate::kernels::shap_simd) fn store_f64x4(s: &mut [f64], off: usize, v: __m256d) {
            let sub = &mut s[off..off + 4];
            let ptr = sub.as_mut_ptr();
            // SAFETY: `sub` has length 4 (`32` writable bytes with exclusive 32-byte provenance);
            // `_mm256_storeu_pd` requires no alignment beyond 1 byte.
            unsafe { _mm256_storeu_pd(ptr, v) };
        }

        #[inline]
        #[target_feature(enable = "avx2,fma")]
        pub(in crate::kernels::shap_simd) fn hsum2_exact(v: __m128d) -> f64 {
            _mm_cvtsd_f64(v) + _mm_cvtsd_f64(_mm_unpackhi_pd(v, v))
        }

        /// Exact `(p0 + p1) + (p2 + p3)` horizontal reduction matching `contract_quad_exact::<4>` to 0 ULP.
        #[inline]
        #[target_feature(enable = "avx2,fma")]
        pub(in crate::kernels::shap_simd) fn hsum4_exact(v: __m256d) -> f64 {
            let lo = _mm256_castpd256_pd128(v);
            let hi = _mm256_extractf128_pd::<1>(v);
            let h = _mm_hadd_pd(lo, hi); // [p0 + p1, p2 + p3]
            _mm_cvtsd_f64(h) + _mm_cvtsd_f64(_mm_unpackhi_pd(h, h))
        }

        /// Batched 4-way `(p0 + p1) + (p2 + p3)` horizontal sum of 4 `__m256d` product vectors,
        /// returning `[sum(q0), sum(q1), sum(q2), sum(q3)]` exact to 0 ULP.
        #[inline]
        #[target_feature(enable = "avx2,fma")]
        pub(in crate::kernels::shap_simd) fn hsum4_batch4_exact(
            q0: __m256d,
            q1: __m256d,
            q2: __m256d,
            q3: __m256d,
        ) -> [f64; 4] {
            let h01 = _mm256_hadd_pd(q0, q1); // [q0_0+q0_1, q1_0+q1_1, q0_2+q0_3, q1_2+q1_3]
            let h23 = _mm256_hadd_pd(q2, q3); // [q2_0+q2_1, q3_0+q3_1, q2_2+q2_3, q3_2+q3_3]
            let s01 = _mm_add_pd(_mm256_castpd256_pd128(h01), _mm256_extractf128_pd::<1>(h01));
            let s23 = _mm_add_pd(_mm256_castpd256_pd128(h23), _mm256_extractf128_pd::<1>(h23));
            let mut out = [0.0_f64; 4];
            store_f64x2(&mut out, 0, s01);
            store_f64x2(&mut out, 2, s23);
            out
        }

        // --- (a) Linear Hot Tree (`NQ in {2, 4, 8}`, zero-FMA, 0-ULP vs Scalar) ---

        /// Register-resident quadrature state abstraction (`NQ = 2` XMM, `NQ = 4` YMM, `NQ = 8` 2x YMM).
        #[derive(Clone, Copy)]
        struct Q4(__m256d);

        #[derive(Clone, Copy)]
        struct Q8(__m256d, __m256d);

        #[derive(Clone, Copy)]
        struct Q2(__m128d);

        struct HotCtxAvx2<'a, const NQ: usize> {
            nodes: &'a [LinearSimdNode<NQ>],
            rep_cold_quad: &'a [f64],
            rule: &'a FixedGlSimdRule<NQ>,
            x_local: &'a [f64],
        }

        #[target_feature(enable = "avx2,fma")]
        #[allow(clippy::too_many_arguments)]
        fn eval_hot_nq2_cold<const NQ: usize, const LOCAL_OUT: bool>(
            ctx: &HotCtxAvx2<'_, NQ>,
            child_id: u32,
            leaf_val: f64,
            z_e: f64,
            z_zero: bool,
            feat_o: u64,
            p_parent: Q2,
            phi_out: &mut [f64],
        ) -> Q2 {
            if z_zero {
                return Q2(_mm_setzero_pd());
            }
            if child_id == u32::MAX {
                Q2(_mm_mul_pd(p_parent.0, _mm_set1_pd(leaf_val * z_e)))
            } else {
                let p_child = Q2(_mm_mul_pd(p_parent.0, _mm_set1_pd(z_e)));
                eval_hot_nq2::<NQ, LOCAL_OUT, true>(
                    ctx,
                    child_id as usize,
                    feat_o,
                    p_child,
                    phi_out,
                )
            }
        }

        #[target_feature(enable = "avx2,fma")]
        fn eval_hot_nq2<const NQ: usize, const LOCAL_OUT: bool, const HAS_REP: bool>(
            ctx: &HotCtxAvx2<'_, NQ>,
            id: usize,
            feat_o: u64,
            p_node: Q2,
            phi_out: &mut [f64],
        ) -> Q2 {
            let n = &ctx.nodes[id];
            let lf = usize::from(n.local_feat);

            if HAS_REP && ((feat_o >> lf) & 1) == 0 {
                let bl = eval_hot_nq2_cold::<NQ, LOCAL_OUT>(
                    ctx,
                    n.child[0],
                    n.leaf_val[0],
                    n.r_child[0],
                    (n.flags & LIN_SIMD_FLAG_LEFT_Z_ZERO) != 0,
                    feat_o,
                    p_node,
                    phi_out,
                );
                let br = eval_hot_nq2_cold::<NQ, LOCAL_OUT>(
                    ctx,
                    n.child[1],
                    n.leaf_val[1],
                    n.r_child[1],
                    (n.flags & LIN_SIMD_FLAG_RIGHT_Z_ZERO) != 0,
                    feat_o,
                    p_node,
                    phi_out,
                );
                return Q2(_mm_add_pd(bl.0, br.0));
            }

            let val = ctx.x_local[lf];
            let hot_dir = usize::from(!n.eval_goes_left(val));
            let cold_dir = hot_dir ^ 1;
            let out_idx = if LOCAL_OUT { lf } else { n.feature as usize };

            let hot_child = n.child[hot_dir];
            let cold_child = n.child[cold_dir];
            let hot_pm = load_f64x2(&n.hot_p_mult[hot_dir], 0);
            let hot_d = load_f64x2(&n.hot_delta[hot_dir], 0);
            let z_cold = n.r_child[cold_dir];
            let cold_z_zero = ((n.flags >> (2 + cold_dir)) & 1) != 0;
            let omu = load_f64x2(&ctx.rule.one_minus_u, 0);

            if (!HAS_REP || n.rep_offset == u32::MAX) && (hot_child & cold_child) == u32::MAX {
                let mut b_out = _mm_mul_pd(
                    _mm_mul_pd(p_node.0, hot_pm),
                    _mm_set1_pd(n.leaf_val[hot_dir]),
                );
                let mut phi_delta = hsum2_exact(_mm_mul_pd(hot_d, b_out));
                if !cold_z_zero {
                    let pvz = _mm_mul_pd(p_node.0, _mm_set1_pd(n.leaf_val[cold_dir] * z_cold));
                    b_out = _mm_add_pd(b_out, _mm_mul_pd(pvz, omu));
                    phi_delta -= hsum2_exact(pvz);
                }
                phi_out[out_idx] += phi_delta;
                return Q2(b_out);
            }

            let mut b_out = if hot_child == u32::MAX {
                _mm_mul_pd(
                    _mm_mul_pd(p_node.0, hot_pm),
                    _mm_set1_pd(n.leaf_val[hot_dir]),
                )
            } else {
                let p_child = Q2(_mm_mul_pd(p_node.0, hot_pm));
                eval_hot_nq2::<NQ, LOCAL_OUT, HAS_REP>(
                    ctx,
                    hot_child as usize,
                    feat_o,
                    p_child,
                    phi_out,
                )
                .0
            };
            let mut phi_delta = hsum2_exact(_mm_mul_pd(hot_d, b_out));

            if cold_z_zero {
                phi_out[out_idx] += phi_delta;
                return Q2(b_out);
            }

            let cold_feat_o = if HAS_REP {
                feat_o & !(1u64 << lf)
            } else {
                feat_o
            };

            if !HAS_REP || n.rep_offset == u32::MAX {
                if cold_child == u32::MAX {
                    let pvz = _mm_mul_pd(p_node.0, _mm_set1_pd(n.leaf_val[cold_dir] * z_cold));
                    b_out = _mm_add_pd(b_out, _mm_mul_pd(pvz, omu));
                    phi_delta -= hsum2_exact(pvz);
                } else {
                    let p_child = Q2(_mm_mul_pd(_mm_mul_pd(p_node.0, _mm_set1_pd(z_cold)), omu));
                    let b_cold = eval_hot_nq2::<NQ, LOCAL_OUT, HAS_REP>(
                        ctx,
                        cold_child as usize,
                        cold_feat_o,
                        p_child,
                        phi_out,
                    )
                    .0;
                    let neg_inv = load_f64x2(&ctx.rule.neg_inv_one_minus_u, 0);
                    phi_delta += hsum2_exact(_mm_mul_pd(neg_inv, b_cold));
                    b_out = _mm_add_pd(b_out, b_cold);
                }
            } else {
                let off = n.rep_offset as usize;
                let z_new = ctx.rep_cold_quad[off] * z_cold;
                let cps = load_f64x2(ctx.rep_cold_quad, off + 1);
                let dc = load_f64x2(ctx.rep_cold_quad, off + 1 + NQ);
                let b_cold = if cold_child == u32::MAX {
                    _mm_mul_pd(
                        _mm_mul_pd(p_node.0, _mm_set1_pd(z_new * n.leaf_val[cold_dir])),
                        cps,
                    )
                } else {
                    let p_child = Q2(_mm_mul_pd(_mm_mul_pd(p_node.0, _mm_set1_pd(z_new)), cps));
                    eval_hot_nq2::<NQ, LOCAL_OUT, true>(
                        ctx,
                        cold_child as usize,
                        cold_feat_o,
                        p_child,
                        phi_out,
                    )
                    .0
                };
                phi_delta += hsum2_exact(_mm_mul_pd(dc, b_cold));
                b_out = _mm_add_pd(b_out, b_cold);
            }

            phi_out[out_idx] += phi_delta;
            Q2(b_out)
        }

        #[target_feature(enable = "avx2,fma")]
        #[allow(clippy::too_many_arguments)]
        fn eval_hot_nq4_cold<const NQ: usize, const LOCAL_OUT: bool>(
            ctx: &HotCtxAvx2<'_, NQ>,
            child_id: u32,
            leaf_val: f64,
            z_e: f64,
            z_zero: bool,
            feat_o: u64,
            p_parent: Q4,
            phi_out: &mut [f64],
        ) -> Q4 {
            if z_zero {
                return Q4(_mm256_setzero_pd());
            }
            if child_id == u32::MAX {
                Q4(_mm256_mul_pd(p_parent.0, _mm256_set1_pd(leaf_val * z_e)))
            } else {
                let p_child = Q4(_mm256_mul_pd(p_parent.0, _mm256_set1_pd(z_e)));
                eval_hot_nq4::<NQ, LOCAL_OUT, true>(
                    ctx,
                    child_id as usize,
                    feat_o,
                    p_child,
                    phi_out,
                )
            }
        }

        #[target_feature(enable = "avx2,fma")]
        fn eval_hot_nq4<const NQ: usize, const LOCAL_OUT: bool, const HAS_REP: bool>(
            ctx: &HotCtxAvx2<'_, NQ>,
            id: usize,
            feat_o: u64,
            p_node: Q4,
            phi_out: &mut [f64],
        ) -> Q4 {
            let n = &ctx.nodes[id];
            let lf = usize::from(n.local_feat);

            if HAS_REP && ((feat_o >> lf) & 1) == 0 {
                let bl = eval_hot_nq4_cold::<NQ, LOCAL_OUT>(
                    ctx,
                    n.child[0],
                    n.leaf_val[0],
                    n.r_child[0],
                    (n.flags & LIN_SIMD_FLAG_LEFT_Z_ZERO) != 0,
                    feat_o,
                    p_node,
                    phi_out,
                );
                let br = eval_hot_nq4_cold::<NQ, LOCAL_OUT>(
                    ctx,
                    n.child[1],
                    n.leaf_val[1],
                    n.r_child[1],
                    (n.flags & LIN_SIMD_FLAG_RIGHT_Z_ZERO) != 0,
                    feat_o,
                    p_node,
                    phi_out,
                );
                return Q4(_mm256_add_pd(bl.0, br.0));
            }

            let val = ctx.x_local[lf];
            let hot_dir = usize::from(!n.eval_goes_left(val));
            let cold_dir = hot_dir ^ 1;
            let out_idx = if LOCAL_OUT { lf } else { n.feature as usize };

            let hot_child = n.child[hot_dir];
            let cold_child = n.child[cold_dir];
            let hot_pm = load_f64x4(&n.hot_p_mult[hot_dir], 0);
            let hot_d = load_f64x4(&n.hot_delta[hot_dir], 0);
            let z_cold = n.r_child[cold_dir];
            let cold_z_zero = ((n.flags >> (2 + cold_dir)) & 1) != 0;
            let omu = load_f64x4(&ctx.rule.one_minus_u, 0);

            if (!HAS_REP || n.rep_offset == u32::MAX) && (hot_child & cold_child) == u32::MAX {
                let mut b_out = _mm256_mul_pd(
                    _mm256_mul_pd(p_node.0, hot_pm),
                    _mm256_set1_pd(n.leaf_val[hot_dir]),
                );
                let mut phi_delta = hsum4_exact(_mm256_mul_pd(hot_d, b_out));
                if !cold_z_zero {
                    let pvz =
                        _mm256_mul_pd(p_node.0, _mm256_set1_pd(n.leaf_val[cold_dir] * z_cold));
                    b_out = _mm256_add_pd(b_out, _mm256_mul_pd(pvz, omu));
                    phi_delta -= hsum4_exact(pvz);
                }
                phi_out[out_idx] += phi_delta;
                return Q4(b_out);
            }

            let mut b_out = if hot_child == u32::MAX {
                _mm256_mul_pd(
                    _mm256_mul_pd(p_node.0, hot_pm),
                    _mm256_set1_pd(n.leaf_val[hot_dir]),
                )
            } else {
                let p_child = Q4(_mm256_mul_pd(p_node.0, hot_pm));
                eval_hot_nq4::<NQ, LOCAL_OUT, HAS_REP>(
                    ctx,
                    hot_child as usize,
                    feat_o,
                    p_child,
                    phi_out,
                )
                .0
            };
            let mut phi_delta = hsum4_exact(_mm256_mul_pd(hot_d, b_out));

            if cold_z_zero {
                phi_out[out_idx] += phi_delta;
                return Q4(b_out);
            }

            let cold_feat_o = if HAS_REP {
                feat_o & !(1u64 << lf)
            } else {
                feat_o
            };

            if !HAS_REP || n.rep_offset == u32::MAX {
                if cold_child == u32::MAX {
                    let pvz =
                        _mm256_mul_pd(p_node.0, _mm256_set1_pd(n.leaf_val[cold_dir] * z_cold));
                    b_out = _mm256_add_pd(b_out, _mm256_mul_pd(pvz, omu));
                    phi_delta -= hsum4_exact(pvz);
                } else {
                    let p_child = Q4(_mm256_mul_pd(
                        _mm256_mul_pd(p_node.0, _mm256_set1_pd(z_cold)),
                        omu,
                    ));
                    let b_cold = eval_hot_nq4::<NQ, LOCAL_OUT, HAS_REP>(
                        ctx,
                        cold_child as usize,
                        cold_feat_o,
                        p_child,
                        phi_out,
                    )
                    .0;
                    let neg_inv = load_f64x4(&ctx.rule.neg_inv_one_minus_u, 0);
                    phi_delta += hsum4_exact(_mm256_mul_pd(neg_inv, b_cold));
                    b_out = _mm256_add_pd(b_out, b_cold);
                }
            } else {
                let off = n.rep_offset as usize;
                let z_new = ctx.rep_cold_quad[off] * z_cold;
                let cps = load_f64x4(ctx.rep_cold_quad, off + 1);
                let dc = load_f64x4(ctx.rep_cold_quad, off + 1 + NQ);
                let b_cold = if cold_child == u32::MAX {
                    _mm256_mul_pd(
                        _mm256_mul_pd(p_node.0, _mm256_set1_pd(z_new * n.leaf_val[cold_dir])),
                        cps,
                    )
                } else {
                    let p_child = Q4(_mm256_mul_pd(
                        _mm256_mul_pd(p_node.0, _mm256_set1_pd(z_new)),
                        cps,
                    ));
                    eval_hot_nq4::<NQ, LOCAL_OUT, true>(
                        ctx,
                        cold_child as usize,
                        cold_feat_o,
                        p_child,
                        phi_out,
                    )
                    .0
                };
                phi_delta += hsum4_exact(_mm256_mul_pd(dc, b_cold));
                b_out = _mm256_add_pd(b_out, b_cold);
            }

            phi_out[out_idx] += phi_delta;
            Q4(b_out)
        }

        #[inline]
        #[target_feature(enable = "avx2,fma")]
        fn q8_load(s: &[f64], off: usize) -> Q8 {
            Q8(load_f64x4(s, off), load_f64x4(s, off + 4))
        }

        #[inline]
        #[target_feature(enable = "avx2,fma")]
        fn q8_mul(a: Q8, b: Q8) -> Q8 {
            Q8(_mm256_mul_pd(a.0, b.0), _mm256_mul_pd(a.1, b.1))
        }

        #[inline]
        #[target_feature(enable = "avx2,fma")]
        fn q8_scale(a: Q8, s: f64) -> Q8 {
            let sv = _mm256_set1_pd(s);
            Q8(_mm256_mul_pd(a.0, sv), _mm256_mul_pd(a.1, sv))
        }

        #[inline]
        #[target_feature(enable = "avx2,fma")]
        fn q8_add(a: Q8, b: Q8) -> Q8 {
            Q8(_mm256_add_pd(a.0, b.0), _mm256_add_pd(a.1, b.1))
        }

        #[inline]
        #[target_feature(enable = "avx2,fma")]
        fn q8_contract_exact(d: Q8, b: Q8) -> f64 {
            let sum4 = _mm256_add_pd(_mm256_mul_pd(d.0, b.0), _mm256_mul_pd(d.1, b.1));
            hsum4_exact(sum4)
        }

        #[inline]
        #[target_feature(enable = "avx2,fma")]
        fn q8_sum_exact(v: Q8) -> f64 {
            hsum4_exact(_mm256_add_pd(v.0, v.1))
        }

        #[target_feature(enable = "avx2,fma")]
        #[allow(clippy::too_many_arguments)]
        fn eval_hot_nq8_cold<const NQ: usize, const LOCAL_OUT: bool>(
            ctx: &HotCtxAvx2<'_, NQ>,
            child_id: u32,
            leaf_val: f64,
            z_e: f64,
            z_zero: bool,
            feat_o: u64,
            p_parent: Q8,
            phi_out: &mut [f64],
        ) -> Q8 {
            if z_zero {
                let z = _mm256_setzero_pd();
                return Q8(z, z);
            }
            if child_id == u32::MAX {
                q8_scale(p_parent, leaf_val * z_e)
            } else {
                let p_child = q8_scale(p_parent, z_e);
                eval_hot_nq8::<NQ, LOCAL_OUT, true>(
                    ctx,
                    child_id as usize,
                    feat_o,
                    p_child,
                    phi_out,
                )
            }
        }

        #[target_feature(enable = "avx2,fma")]
        fn eval_hot_nq8<const NQ: usize, const LOCAL_OUT: bool, const HAS_REP: bool>(
            ctx: &HotCtxAvx2<'_, NQ>,
            id: usize,
            feat_o: u64,
            p_node: Q8,
            phi_out: &mut [f64],
        ) -> Q8 {
            let n = &ctx.nodes[id];
            let lf = usize::from(n.local_feat);

            if HAS_REP && ((feat_o >> lf) & 1) == 0 {
                let bl = eval_hot_nq8_cold::<NQ, LOCAL_OUT>(
                    ctx,
                    n.child[0],
                    n.leaf_val[0],
                    n.r_child[0],
                    (n.flags & LIN_SIMD_FLAG_LEFT_Z_ZERO) != 0,
                    feat_o,
                    p_node,
                    phi_out,
                );
                let br = eval_hot_nq8_cold::<NQ, LOCAL_OUT>(
                    ctx,
                    n.child[1],
                    n.leaf_val[1],
                    n.r_child[1],
                    (n.flags & LIN_SIMD_FLAG_RIGHT_Z_ZERO) != 0,
                    feat_o,
                    p_node,
                    phi_out,
                );
                return q8_add(bl, br);
            }

            let val = ctx.x_local[lf];
            let hot_dir = usize::from(!n.eval_goes_left(val));
            let cold_dir = hot_dir ^ 1;
            let out_idx = if LOCAL_OUT { lf } else { n.feature as usize };

            let hot_child = n.child[hot_dir];
            let cold_child = n.child[cold_dir];
            let hot_pm = q8_load(&n.hot_p_mult[hot_dir], 0);
            let hot_d = q8_load(&n.hot_delta[hot_dir], 0);
            let z_cold = n.r_child[cold_dir];
            let cold_z_zero = ((n.flags >> (2 + cold_dir)) & 1) != 0;
            let omu = q8_load(&ctx.rule.one_minus_u, 0);

            if (!HAS_REP || n.rep_offset == u32::MAX) && (hot_child & cold_child) == u32::MAX {
                let mut b_out = q8_scale(q8_mul(p_node, hot_pm), n.leaf_val[hot_dir]);
                let mut phi_delta = q8_contract_exact(hot_d, b_out);
                if !cold_z_zero {
                    let pvz = q8_scale(p_node, n.leaf_val[cold_dir] * z_cold);
                    b_out = q8_add(b_out, q8_mul(pvz, omu));
                    phi_delta -= q8_sum_exact(pvz);
                }
                phi_out[out_idx] += phi_delta;
                return b_out;
            }

            let mut b_out = if hot_child == u32::MAX {
                q8_scale(q8_mul(p_node, hot_pm), n.leaf_val[hot_dir])
            } else {
                let p_child = q8_mul(p_node, hot_pm);
                eval_hot_nq8::<NQ, LOCAL_OUT, HAS_REP>(
                    ctx,
                    hot_child as usize,
                    feat_o,
                    p_child,
                    phi_out,
                )
            };
            let mut phi_delta = q8_contract_exact(hot_d, b_out);

            if cold_z_zero {
                phi_out[out_idx] += phi_delta;
                return b_out;
            }

            let cold_feat_o = if HAS_REP {
                feat_o & !(1u64 << lf)
            } else {
                feat_o
            };

            if !HAS_REP || n.rep_offset == u32::MAX {
                if cold_child == u32::MAX {
                    let pvz = q8_scale(p_node, n.leaf_val[cold_dir] * z_cold);
                    b_out = q8_add(b_out, q8_mul(pvz, omu));
                    phi_delta -= q8_sum_exact(pvz);
                } else {
                    let p_child = q8_mul(q8_scale(p_node, z_cold), omu);
                    let b_cold = eval_hot_nq8::<NQ, LOCAL_OUT, HAS_REP>(
                        ctx,
                        cold_child as usize,
                        cold_feat_o,
                        p_child,
                        phi_out,
                    );
                    let neg_inv = q8_load(&ctx.rule.neg_inv_one_minus_u, 0);
                    phi_delta += q8_contract_exact(neg_inv, b_cold);
                    b_out = q8_add(b_out, b_cold);
                }
            } else {
                let off = n.rep_offset as usize;
                let z_new = ctx.rep_cold_quad[off] * z_cold;
                let cps = q8_load(ctx.rep_cold_quad, off + 1);
                let dc = q8_load(ctx.rep_cold_quad, off + 1 + NQ);
                let b_cold = if cold_child == u32::MAX {
                    q8_mul(q8_scale(p_node, z_new * n.leaf_val[cold_dir]), cps)
                } else {
                    let p_child = q8_mul(q8_scale(p_node, z_new), cps);
                    eval_hot_nq8::<NQ, LOCAL_OUT, true>(
                        ctx,
                        cold_child as usize,
                        cold_feat_o,
                        p_child,
                        phi_out,
                    )
                };
                phi_delta += q8_contract_exact(dc, b_cold);
                b_out = q8_add(b_out, b_cold);
            }

            phi_out[out_idx] += phi_delta;
            b_out
        }

        #[allow(clippy::too_many_arguments)]
        #[target_feature(enable = "avx2,fma")]
        pub(in crate::kernels::shap_simd) fn eval_linear_hot_tree<const NQ: usize>(
            nodes: &[LinearSimdNode<NQ>],
            rep_cold_quad: &[f64],
            self_nested_mask: u64,
            rule: &FixedGlSimdRule<NQ>,
            x_local: &[f64],
            local_out: bool,
            phi_out: &mut [f64],
        ) {
            if nodes.is_empty() {
                return;
            }
            let ctx = HotCtxAvx2 {
                nodes,
                rep_cold_quad,
                rule,
                x_local,
            };
            let has_rep = self_nested_mask != 0;
            match NQ {
                2 => {
                    let p_root = Q2(load_f64x2(&rule.w, 0));
                    match (local_out, has_rep) {
                        (false, false) => {
                            let _ = eval_hot_nq2::<NQ, false, false>(
                                &ctx,
                                0,
                                u64::MAX,
                                p_root,
                                phi_out,
                            );
                        }
                        (false, true) => {
                            let _ =
                                eval_hot_nq2::<NQ, false, true>(&ctx, 0, u64::MAX, p_root, phi_out);
                        }
                        (true, false) => {
                            let _ =
                                eval_hot_nq2::<NQ, true, false>(&ctx, 0, u64::MAX, p_root, phi_out);
                        }
                        (true, true) => {
                            let _ =
                                eval_hot_nq2::<NQ, true, true>(&ctx, 0, u64::MAX, p_root, phi_out);
                        }
                    }
                }
                4 => {
                    let p_root = Q4(load_f64x4(&rule.w, 0));
                    match (local_out, has_rep) {
                        (false, false) => {
                            let _ = eval_hot_nq4::<NQ, false, false>(
                                &ctx,
                                0,
                                u64::MAX,
                                p_root,
                                phi_out,
                            );
                        }
                        (false, true) => {
                            let _ =
                                eval_hot_nq4::<NQ, false, true>(&ctx, 0, u64::MAX, p_root, phi_out);
                        }
                        (true, false) => {
                            let _ =
                                eval_hot_nq4::<NQ, true, false>(&ctx, 0, u64::MAX, p_root, phi_out);
                        }
                        (true, true) => {
                            let _ =
                                eval_hot_nq4::<NQ, true, true>(&ctx, 0, u64::MAX, p_root, phi_out);
                        }
                    }
                }
                8 => {
                    let p_root = q8_load(&rule.w, 0);
                    match (local_out, has_rep) {
                        (false, false) => {
                            let _ = eval_hot_nq8::<NQ, false, false>(
                                &ctx,
                                0,
                                u64::MAX,
                                p_root,
                                phi_out,
                            );
                        }
                        (false, true) => {
                            let _ =
                                eval_hot_nq8::<NQ, false, true>(&ctx, 0, u64::MAX, p_root, phi_out);
                        }
                        (true, false) => {
                            let _ =
                                eval_hot_nq8::<NQ, true, false>(&ctx, 0, u64::MAX, p_root, phi_out);
                        }
                        (true, true) => {
                            let _ =
                                eval_hot_nq8::<NQ, true, true>(&ctx, 0, u64::MAX, p_root, phi_out);
                        }
                    }
                }
                _ => scalar::eval_linear_hot_tree::<NQ>(
                    nodes,
                    rep_cold_quad,
                    self_nested_mask,
                    rule,
                    x_local,
                    local_out,
                    phi_out,
                ),
            }
        }

        // --- (a2) 4-Row Coalesced Linear Hot Tree (`NQ in {2, 4, 8}`, zero-FMA, 0-ULP) ---

        struct HotBatch4CtxAvx2<'a, const NQ: usize> {
            nodes: &'a [LinearSimdNode<NQ>],
            rep_cold_quad: &'a [f64],
            rule: &'a FixedGlSimdRule<NQ>,
            x_local_batch4: &'a [[f64; 4]],
        }

        #[target_feature(enable = "avx2,fma")]
        #[allow(clippy::too_many_arguments)]
        fn eval_hot_batch4_nq2_cold<const NQ: usize, const LOCAL_OUT: bool>(
            ctx: &HotBatch4CtxAvx2<'_, NQ>,
            child_id: u32,
            leaf_val: f64,
            z_e: f64,
            z_zero: bool,
            group_mask: u8,
            feat_o: u64,
            p_parent: Q2,
            b_outs: &mut [Q2; 4],
            phi_outs: &mut [&mut [f64]; 4],
        ) {
            if z_zero {
                let z = Q2(_mm_setzero_pd());
                let mut m = group_mask;
                while m != 0 {
                    let r = m.trailing_zeros() as usize;
                    m &= m - 1;
                    b_outs[r] = z;
                }
                return;
            }
            if child_id == u32::MAX {
                let b_leaf = Q2(_mm_mul_pd(p_parent.0, _mm_set1_pd(leaf_val * z_e)));
                let mut m = group_mask;
                while m != 0 {
                    let r = m.trailing_zeros() as usize;
                    m &= m - 1;
                    b_outs[r] = b_leaf;
                }
            } else {
                let p_child = Q2(_mm_mul_pd(p_parent.0, _mm_set1_pd(z_e)));
                eval_hot_batch4_nq2::<NQ, LOCAL_OUT, true>(
                    ctx,
                    child_id as usize,
                    group_mask,
                    feat_o,
                    p_child,
                    b_outs,
                    phi_outs,
                );
            }
        }

        #[target_feature(enable = "avx2,fma")]
        #[allow(clippy::too_many_arguments)]
        fn eval_hot_batch4_nq2<const NQ: usize, const LOCAL_OUT: bool, const HAS_REP: bool>(
            ctx: &HotBatch4CtxAvx2<'_, NQ>,
            id: usize,
            group_mask: u8,
            feat_o: u64,
            p_node: Q2,
            b_outs: &mut [Q2; 4],
            phi_outs: &mut [&mut [f64]; 4],
        ) {
            let n = &ctx.nodes[id];
            let lf = usize::from(n.local_feat);

            if HAS_REP && ((feat_o >> lf) & 1) == 0 {
                eval_hot_batch4_nq2_cold::<NQ, LOCAL_OUT>(
                    ctx,
                    n.child[0],
                    n.leaf_val[0],
                    n.r_child[0],
                    (n.flags & LIN_SIMD_FLAG_LEFT_Z_ZERO) != 0,
                    group_mask,
                    feat_o,
                    p_node,
                    b_outs,
                    phi_outs,
                );
                let z = Q2(_mm_setzero_pd());
                let mut b_right = [z; 4];
                eval_hot_batch4_nq2_cold::<NQ, LOCAL_OUT>(
                    ctx,
                    n.child[1],
                    n.leaf_val[1],
                    n.r_child[1],
                    (n.flags & LIN_SIMD_FLAG_RIGHT_Z_ZERO) != 0,
                    group_mask,
                    feat_o,
                    p_node,
                    &mut b_right,
                    phi_outs,
                );
                let mut m = group_mask;
                while m != 0 {
                    let r = m.trailing_zeros() as usize;
                    m &= m - 1;
                    b_outs[r] = Q2(_mm_add_pd(b_outs[r].0, b_right[r].0));
                }
                return;
            }

            let go_left_mask = eval_goes_left_mask4(n, &ctx.x_local_batch4[lf], group_mask);
            let dir_masks = [go_left_mask, group_mask & !go_left_mask];
            let out_idx = if LOCAL_OUT { lf } else { n.feature as usize };
            let omu = load_f64x2(&ctx.rule.one_minus_u, 0);
            let two_leaf_unrep =
                (!HAS_REP || n.rep_offset == u32::MAX) && (n.child[0] & n.child[1]) == u32::MAX;

            for (hot_dir, &m_dir) in dir_masks.iter().enumerate() {
                if m_dir == 0 {
                    continue;
                }
                let cold_dir = hot_dir ^ 1;
                let hot_child = n.child[hot_dir];
                let cold_child = n.child[cold_dir];
                let hot_pm = load_f64x2(&n.hot_p_mult[hot_dir], 0);
                let hot_d = load_f64x2(&n.hot_delta[hot_dir], 0);
                let z_cold = n.r_child[cold_dir];
                let cold_z_zero = ((n.flags >> (2 + cold_dir)) & 1) != 0;

                if two_leaf_unrep {
                    let mut b_val = _mm_mul_pd(
                        _mm_mul_pd(p_node.0, hot_pm),
                        _mm_set1_pd(n.leaf_val[hot_dir]),
                    );
                    let mut phi_delta = hsum2_exact(_mm_mul_pd(hot_d, b_val));
                    if !cold_z_zero {
                        let pvz = _mm_mul_pd(p_node.0, _mm_set1_pd(n.leaf_val[cold_dir] * z_cold));
                        b_val = _mm_add_pd(b_val, _mm_mul_pd(pvz, omu));
                        phi_delta -= hsum2_exact(pvz);
                    }
                    let bv = Q2(b_val);
                    let mut mm = m_dir;
                    while mm != 0 {
                        let r = mm.trailing_zeros() as usize;
                        mm &= mm - 1;
                        b_outs[r] = bv;
                        phi_outs[r][out_idx] += phi_delta;
                    }
                    continue;
                }

                let mut phi_deltas = [0.0_f64; 4];
                if hot_child == u32::MAX {
                    let b_hot = _mm_mul_pd(
                        _mm_mul_pd(p_node.0, hot_pm),
                        _mm_set1_pd(n.leaf_val[hot_dir]),
                    );
                    let d_hot = hsum2_exact(_mm_mul_pd(hot_d, b_hot));
                    let bh = Q2(b_hot);
                    let mut mm = m_dir;
                    while mm != 0 {
                        let r = mm.trailing_zeros() as usize;
                        mm &= mm - 1;
                        b_outs[r] = bh;
                        phi_deltas[r] = d_hot;
                    }
                } else {
                    let p_child = Q2(_mm_mul_pd(p_node.0, hot_pm));
                    eval_hot_batch4_nq2::<NQ, LOCAL_OUT, HAS_REP>(
                        ctx,
                        hot_child as usize,
                        m_dir,
                        feat_o,
                        p_child,
                        b_outs,
                        phi_outs,
                    );
                    let mut mm = m_dir;
                    while mm != 0 {
                        let r = mm.trailing_zeros() as usize;
                        mm &= mm - 1;
                        phi_deltas[r] = hsum2_exact(_mm_mul_pd(hot_d, b_outs[r].0));
                    }
                }

                if cold_z_zero {
                    let mut mm = m_dir;
                    while mm != 0 {
                        let r = mm.trailing_zeros() as usize;
                        mm &= mm - 1;
                        phi_outs[r][out_idx] += phi_deltas[r];
                    }
                    continue;
                }

                let cold_feat_o = if HAS_REP {
                    feat_o & !(1u64 << lf)
                } else {
                    feat_o
                };

                if !HAS_REP || n.rep_offset == u32::MAX {
                    if cold_child == u32::MAX {
                        let pvz = _mm_mul_pd(p_node.0, _mm_set1_pd(n.leaf_val[cold_dir] * z_cold));
                        let b_cl = _mm_mul_pd(pvz, omu);
                        let sub_d = hsum2_exact(pvz);
                        let mut mm = m_dir;
                        while mm != 0 {
                            let r = mm.trailing_zeros() as usize;
                            mm &= mm - 1;
                            b_outs[r] = Q2(_mm_add_pd(b_outs[r].0, b_cl));
                            phi_deltas[r] -= sub_d;
                        }
                    } else {
                        let p_child =
                            Q2(_mm_mul_pd(_mm_mul_pd(p_node.0, _mm_set1_pd(z_cold)), omu));
                        let z = Q2(_mm_setzero_pd());
                        let mut b_cold = [z; 4];
                        eval_hot_batch4_nq2::<NQ, LOCAL_OUT, HAS_REP>(
                            ctx,
                            cold_child as usize,
                            m_dir,
                            cold_feat_o,
                            p_child,
                            &mut b_cold,
                            phi_outs,
                        );
                        let neg_inv = load_f64x2(&ctx.rule.neg_inv_one_minus_u, 0);
                        let mut mm = m_dir;
                        while mm != 0 {
                            let r = mm.trailing_zeros() as usize;
                            mm &= mm - 1;
                            phi_deltas[r] += hsum2_exact(_mm_mul_pd(neg_inv, b_cold[r].0));
                            b_outs[r] = Q2(_mm_add_pd(b_outs[r].0, b_cold[r].0));
                        }
                    }
                } else {
                    let off = n.rep_offset as usize;
                    let z_new = ctx.rep_cold_quad[off] * z_cold;
                    let cps = load_f64x2(ctx.rep_cold_quad, off + 1);
                    let dc = load_f64x2(ctx.rep_cold_quad, off + 1 + NQ);
                    if cold_child == u32::MAX {
                        let b_cl = _mm_mul_pd(
                            _mm_mul_pd(p_node.0, _mm_set1_pd(z_new * n.leaf_val[cold_dir])),
                            cps,
                        );
                        let add_d = hsum2_exact(_mm_mul_pd(dc, b_cl));
                        let mut mm = m_dir;
                        while mm != 0 {
                            let r = mm.trailing_zeros() as usize;
                            mm &= mm - 1;
                            phi_deltas[r] += add_d;
                            b_outs[r] = Q2(_mm_add_pd(b_outs[r].0, b_cl));
                        }
                    } else {
                        let p_child = Q2(_mm_mul_pd(_mm_mul_pd(p_node.0, _mm_set1_pd(z_new)), cps));
                        let z = Q2(_mm_setzero_pd());
                        let mut b_cold = [z; 4];
                        eval_hot_batch4_nq2::<NQ, LOCAL_OUT, true>(
                            ctx,
                            cold_child as usize,
                            m_dir,
                            cold_feat_o,
                            p_child,
                            &mut b_cold,
                            phi_outs,
                        );
                        let mut mm = m_dir;
                        while mm != 0 {
                            let r = mm.trailing_zeros() as usize;
                            mm &= mm - 1;
                            phi_deltas[r] += hsum2_exact(_mm_mul_pd(dc, b_cold[r].0));
                            b_outs[r] = Q2(_mm_add_pd(b_outs[r].0, b_cold[r].0));
                        }
                    }
                }

                let mut mm = m_dir;
                while mm != 0 {
                    let r = mm.trailing_zeros() as usize;
                    mm &= mm - 1;
                    phi_outs[r][out_idx] += phi_deltas[r];
                }
            }
        }

        #[target_feature(enable = "avx2,fma")]
        #[allow(clippy::too_many_arguments)]
        fn eval_hot_batch4_nq4_cold<const NQ: usize, const LOCAL_OUT: bool>(
            ctx: &HotBatch4CtxAvx2<'_, NQ>,
            child_id: u32,
            leaf_val: f64,
            z_e: f64,
            z_zero: bool,
            group_mask: u8,
            feat_o: u64,
            p_parent: Q4,
            b_outs: &mut [Q4; 4],
            phi_outs: &mut [&mut [f64]; 4],
        ) {
            if z_zero {
                let z = Q4(_mm256_setzero_pd());
                let mut m = group_mask;
                while m != 0 {
                    let r = m.trailing_zeros() as usize;
                    m &= m - 1;
                    b_outs[r] = z;
                }
                return;
            }
            if child_id == u32::MAX {
                let b_leaf = Q4(_mm256_mul_pd(p_parent.0, _mm256_set1_pd(leaf_val * z_e)));
                let mut m = group_mask;
                while m != 0 {
                    let r = m.trailing_zeros() as usize;
                    m &= m - 1;
                    b_outs[r] = b_leaf;
                }
            } else {
                let p_child = Q4(_mm256_mul_pd(p_parent.0, _mm256_set1_pd(z_e)));
                eval_hot_batch4_nq4::<NQ, LOCAL_OUT, true>(
                    ctx,
                    child_id as usize,
                    group_mask,
                    feat_o,
                    p_child,
                    b_outs,
                    phi_outs,
                );
            }
        }

        #[target_feature(enable = "avx2,fma")]
        #[allow(clippy::too_many_arguments)]
        fn eval_hot_batch4_nq4<const NQ: usize, const LOCAL_OUT: bool, const HAS_REP: bool>(
            ctx: &HotBatch4CtxAvx2<'_, NQ>,
            id: usize,
            group_mask: u8,
            feat_o: u64,
            p_node: Q4,
            b_outs: &mut [Q4; 4],
            phi_outs: &mut [&mut [f64]; 4],
        ) {
            let n = &ctx.nodes[id];
            let lf = usize::from(n.local_feat);

            if HAS_REP && ((feat_o >> lf) & 1) == 0 {
                eval_hot_batch4_nq4_cold::<NQ, LOCAL_OUT>(
                    ctx,
                    n.child[0],
                    n.leaf_val[0],
                    n.r_child[0],
                    (n.flags & LIN_SIMD_FLAG_LEFT_Z_ZERO) != 0,
                    group_mask,
                    feat_o,
                    p_node,
                    b_outs,
                    phi_outs,
                );
                let z = Q4(_mm256_setzero_pd());
                let mut b_right = [z; 4];
                eval_hot_batch4_nq4_cold::<NQ, LOCAL_OUT>(
                    ctx,
                    n.child[1],
                    n.leaf_val[1],
                    n.r_child[1],
                    (n.flags & LIN_SIMD_FLAG_RIGHT_Z_ZERO) != 0,
                    group_mask,
                    feat_o,
                    p_node,
                    &mut b_right,
                    phi_outs,
                );
                let mut m = group_mask;
                while m != 0 {
                    let r = m.trailing_zeros() as usize;
                    m &= m - 1;
                    b_outs[r] = Q4(_mm256_add_pd(b_outs[r].0, b_right[r].0));
                }
                return;
            }

            let go_left_mask = eval_goes_left_mask4(n, &ctx.x_local_batch4[lf], group_mask);
            let dir_masks = [go_left_mask, group_mask & !go_left_mask];
            let out_idx = if LOCAL_OUT { lf } else { n.feature as usize };
            let omu = load_f64x4(&ctx.rule.one_minus_u, 0);
            let two_leaf_unrep =
                (!HAS_REP || n.rep_offset == u32::MAX) && (n.child[0] & n.child[1]) == u32::MAX;

            for (hot_dir, &m_dir) in dir_masks.iter().enumerate() {
                if m_dir == 0 {
                    continue;
                }
                let cold_dir = hot_dir ^ 1;
                let hot_child = n.child[hot_dir];
                let cold_child = n.child[cold_dir];
                let hot_pm = load_f64x4(&n.hot_p_mult[hot_dir], 0);
                let hot_d = load_f64x4(&n.hot_delta[hot_dir], 0);
                let z_cold = n.r_child[cold_dir];
                let cold_z_zero = ((n.flags >> (2 + cold_dir)) & 1) != 0;

                if two_leaf_unrep {
                    let mut b_val = _mm256_mul_pd(
                        _mm256_mul_pd(p_node.0, hot_pm),
                        _mm256_set1_pd(n.leaf_val[hot_dir]),
                    );
                    let mut phi_delta = hsum4_exact(_mm256_mul_pd(hot_d, b_val));
                    if !cold_z_zero {
                        let pvz =
                            _mm256_mul_pd(p_node.0, _mm256_set1_pd(n.leaf_val[cold_dir] * z_cold));
                        b_val = _mm256_add_pd(b_val, _mm256_mul_pd(pvz, omu));
                        phi_delta -= hsum4_exact(pvz);
                    }
                    let bv = Q4(b_val);
                    let mut mm = m_dir;
                    while mm != 0 {
                        let r = mm.trailing_zeros() as usize;
                        mm &= mm - 1;
                        b_outs[r] = bv;
                        phi_outs[r][out_idx] += phi_delta;
                    }
                    continue;
                }

                let mut phi_deltas = [0.0_f64; 4];
                if hot_child == u32::MAX {
                    let b_hot = _mm256_mul_pd(
                        _mm256_mul_pd(p_node.0, hot_pm),
                        _mm256_set1_pd(n.leaf_val[hot_dir]),
                    );
                    let d_hot = hsum4_exact(_mm256_mul_pd(hot_d, b_hot));
                    let bh = Q4(b_hot);
                    let mut mm = m_dir;
                    while mm != 0 {
                        let r = mm.trailing_zeros() as usize;
                        mm &= mm - 1;
                        b_outs[r] = bh;
                        phi_deltas[r] = d_hot;
                    }
                } else {
                    let p_child = Q4(_mm256_mul_pd(p_node.0, hot_pm));
                    eval_hot_batch4_nq4::<NQ, LOCAL_OUT, HAS_REP>(
                        ctx,
                        hot_child as usize,
                        m_dir,
                        feat_o,
                        p_child,
                        b_outs,
                        phi_outs,
                    );
                    if m_dir == 0x0F {
                        phi_deltas = hsum4_batch4_exact(
                            _mm256_mul_pd(hot_d, b_outs[0].0),
                            _mm256_mul_pd(hot_d, b_outs[1].0),
                            _mm256_mul_pd(hot_d, b_outs[2].0),
                            _mm256_mul_pd(hot_d, b_outs[3].0),
                        );
                    } else {
                        let mut mm = m_dir;
                        while mm != 0 {
                            let r = mm.trailing_zeros() as usize;
                            mm &= mm - 1;
                            phi_deltas[r] = hsum4_exact(_mm256_mul_pd(hot_d, b_outs[r].0));
                        }
                    }
                }

                if cold_z_zero {
                    let mut mm = m_dir;
                    while mm != 0 {
                        let r = mm.trailing_zeros() as usize;
                        mm &= mm - 1;
                        phi_outs[r][out_idx] += phi_deltas[r];
                    }
                    continue;
                }

                let cold_feat_o = if HAS_REP {
                    feat_o & !(1u64 << lf)
                } else {
                    feat_o
                };

                if !HAS_REP || n.rep_offset == u32::MAX {
                    if cold_child == u32::MAX {
                        let pvz =
                            _mm256_mul_pd(p_node.0, _mm256_set1_pd(n.leaf_val[cold_dir] * z_cold));
                        let b_cl = _mm256_mul_pd(pvz, omu);
                        let sub_d = hsum4_exact(pvz);
                        let mut mm = m_dir;
                        while mm != 0 {
                            let r = mm.trailing_zeros() as usize;
                            mm &= mm - 1;
                            b_outs[r] = Q4(_mm256_add_pd(b_outs[r].0, b_cl));
                            phi_deltas[r] -= sub_d;
                        }
                    } else {
                        let p_child = Q4(_mm256_mul_pd(
                            _mm256_mul_pd(p_node.0, _mm256_set1_pd(z_cold)),
                            omu,
                        ));
                        let z = Q4(_mm256_setzero_pd());
                        let mut b_cold = [z; 4];
                        eval_hot_batch4_nq4::<NQ, LOCAL_OUT, HAS_REP>(
                            ctx,
                            cold_child as usize,
                            m_dir,
                            cold_feat_o,
                            p_child,
                            &mut b_cold,
                            phi_outs,
                        );
                        let neg_inv = load_f64x4(&ctx.rule.neg_inv_one_minus_u, 0);
                        if m_dir == 0x0F {
                            let cd = hsum4_batch4_exact(
                                _mm256_mul_pd(neg_inv, b_cold[0].0),
                                _mm256_mul_pd(neg_inv, b_cold[1].0),
                                _mm256_mul_pd(neg_inv, b_cold[2].0),
                                _mm256_mul_pd(neg_inv, b_cold[3].0),
                            );
                            for r in 0..4 {
                                phi_deltas[r] += cd[r];
                                b_outs[r] = Q4(_mm256_add_pd(b_outs[r].0, b_cold[r].0));
                            }
                        } else {
                            let mut mm = m_dir;
                            while mm != 0 {
                                let r = mm.trailing_zeros() as usize;
                                mm &= mm - 1;
                                phi_deltas[r] += hsum4_exact(_mm256_mul_pd(neg_inv, b_cold[r].0));
                                b_outs[r] = Q4(_mm256_add_pd(b_outs[r].0, b_cold[r].0));
                            }
                        }
                    }
                } else {
                    let off = n.rep_offset as usize;
                    let z_new = ctx.rep_cold_quad[off] * z_cold;
                    let cps = load_f64x4(ctx.rep_cold_quad, off + 1);
                    let dc = load_f64x4(ctx.rep_cold_quad, off + 1 + NQ);
                    if cold_child == u32::MAX {
                        let b_cl = _mm256_mul_pd(
                            _mm256_mul_pd(p_node.0, _mm256_set1_pd(z_new * n.leaf_val[cold_dir])),
                            cps,
                        );
                        let add_d = hsum4_exact(_mm256_mul_pd(dc, b_cl));
                        let mut mm = m_dir;
                        while mm != 0 {
                            let r = mm.trailing_zeros() as usize;
                            mm &= mm - 1;
                            phi_deltas[r] += add_d;
                            b_outs[r] = Q4(_mm256_add_pd(b_outs[r].0, b_cl));
                        }
                    } else {
                        let p_child = Q4(_mm256_mul_pd(
                            _mm256_mul_pd(p_node.0, _mm256_set1_pd(z_new)),
                            cps,
                        ));
                        let z = Q4(_mm256_setzero_pd());
                        let mut b_cold = [z; 4];
                        eval_hot_batch4_nq4::<NQ, LOCAL_OUT, true>(
                            ctx,
                            cold_child as usize,
                            m_dir,
                            cold_feat_o,
                            p_child,
                            &mut b_cold,
                            phi_outs,
                        );
                        if m_dir == 0x0F {
                            let cd = hsum4_batch4_exact(
                                _mm256_mul_pd(dc, b_cold[0].0),
                                _mm256_mul_pd(dc, b_cold[1].0),
                                _mm256_mul_pd(dc, b_cold[2].0),
                                _mm256_mul_pd(dc, b_cold[3].0),
                            );
                            for r in 0..4 {
                                phi_deltas[r] += cd[r];
                                b_outs[r] = Q4(_mm256_add_pd(b_outs[r].0, b_cold[r].0));
                            }
                        } else {
                            let mut mm = m_dir;
                            while mm != 0 {
                                let r = mm.trailing_zeros() as usize;
                                mm &= mm - 1;
                                phi_deltas[r] += hsum4_exact(_mm256_mul_pd(dc, b_cold[r].0));
                                b_outs[r] = Q4(_mm256_add_pd(b_outs[r].0, b_cold[r].0));
                            }
                        }
                    }
                }

                let mut mm = m_dir;
                while mm != 0 {
                    let r = mm.trailing_zeros() as usize;
                    mm &= mm - 1;
                    phi_outs[r][out_idx] += phi_deltas[r];
                }
            }
        }

        #[target_feature(enable = "avx2,fma")]
        #[allow(clippy::too_many_arguments)]
        fn eval_hot_batch4_nq8_cold<const NQ: usize, const LOCAL_OUT: bool>(
            ctx: &HotBatch4CtxAvx2<'_, NQ>,
            child_id: u32,
            leaf_val: f64,
            z_e: f64,
            z_zero: bool,
            group_mask: u8,
            feat_o: u64,
            p_parent: Q8,
            b_outs: &mut [Q8; 4],
            phi_outs: &mut [&mut [f64]; 4],
        ) {
            if z_zero {
                let z = Q8(_mm256_setzero_pd(), _mm256_setzero_pd());
                let mut m = group_mask;
                while m != 0 {
                    let r = m.trailing_zeros() as usize;
                    m &= m - 1;
                    b_outs[r] = z;
                }
                return;
            }
            if child_id == u32::MAX {
                let b_leaf = q8_scale(p_parent, leaf_val * z_e);
                let mut m = group_mask;
                while m != 0 {
                    let r = m.trailing_zeros() as usize;
                    m &= m - 1;
                    b_outs[r] = b_leaf;
                }
            } else {
                let p_child = q8_scale(p_parent, z_e);
                eval_hot_batch4_nq8::<NQ, LOCAL_OUT, true>(
                    ctx,
                    child_id as usize,
                    group_mask,
                    feat_o,
                    p_child,
                    b_outs,
                    phi_outs,
                );
            }
        }

        #[target_feature(enable = "avx2,fma")]
        #[allow(clippy::too_many_arguments)]
        fn eval_hot_batch4_nq8<const NQ: usize, const LOCAL_OUT: bool, const HAS_REP: bool>(
            ctx: &HotBatch4CtxAvx2<'_, NQ>,
            id: usize,
            group_mask: u8,
            feat_o: u64,
            p_node: Q8,
            b_outs: &mut [Q8; 4],
            phi_outs: &mut [&mut [f64]; 4],
        ) {
            let n = &ctx.nodes[id];
            let lf = usize::from(n.local_feat);

            if HAS_REP && ((feat_o >> lf) & 1) == 0 {
                eval_hot_batch4_nq8_cold::<NQ, LOCAL_OUT>(
                    ctx,
                    n.child[0],
                    n.leaf_val[0],
                    n.r_child[0],
                    (n.flags & LIN_SIMD_FLAG_LEFT_Z_ZERO) != 0,
                    group_mask,
                    feat_o,
                    p_node,
                    b_outs,
                    phi_outs,
                );
                let z = Q8(_mm256_setzero_pd(), _mm256_setzero_pd());
                let mut b_right = [z; 4];
                eval_hot_batch4_nq8_cold::<NQ, LOCAL_OUT>(
                    ctx,
                    n.child[1],
                    n.leaf_val[1],
                    n.r_child[1],
                    (n.flags & LIN_SIMD_FLAG_RIGHT_Z_ZERO) != 0,
                    group_mask,
                    feat_o,
                    p_node,
                    &mut b_right,
                    phi_outs,
                );
                let mut m = group_mask;
                while m != 0 {
                    let r = m.trailing_zeros() as usize;
                    m &= m - 1;
                    b_outs[r] = q8_add(b_outs[r], b_right[r]);
                }
                return;
            }

            let go_left_mask = eval_goes_left_mask4(n, &ctx.x_local_batch4[lf], group_mask);
            let dir_masks = [go_left_mask, group_mask & !go_left_mask];
            let out_idx = if LOCAL_OUT { lf } else { n.feature as usize };
            let omu = q8_load(&ctx.rule.one_minus_u, 0);
            let two_leaf_unrep =
                (!HAS_REP || n.rep_offset == u32::MAX) && (n.child[0] & n.child[1]) == u32::MAX;

            for (hot_dir, &m_dir) in dir_masks.iter().enumerate() {
                if m_dir == 0 {
                    continue;
                }
                let cold_dir = hot_dir ^ 1;
                let hot_child = n.child[hot_dir];
                let cold_child = n.child[cold_dir];
                let hot_pm = q8_load(&n.hot_p_mult[hot_dir], 0);
                let hot_d = q8_load(&n.hot_delta[hot_dir], 0);
                let z_cold = n.r_child[cold_dir];
                let cold_z_zero = ((n.flags >> (2 + cold_dir)) & 1) != 0;

                if two_leaf_unrep {
                    let mut b_val = q8_scale(q8_mul(p_node, hot_pm), n.leaf_val[hot_dir]);
                    let mut phi_delta = q8_contract_exact(hot_d, b_val);
                    if !cold_z_zero {
                        let pvz = q8_scale(p_node, n.leaf_val[cold_dir] * z_cold);
                        b_val = q8_add(b_val, q8_mul(pvz, omu));
                        phi_delta -= q8_sum_exact(pvz);
                    }
                    let mut mm = m_dir;
                    while mm != 0 {
                        let r = mm.trailing_zeros() as usize;
                        mm &= mm - 1;
                        b_outs[r] = b_val;
                        phi_outs[r][out_idx] += phi_delta;
                    }
                    continue;
                }

                let mut phi_deltas = [0.0_f64; 4];
                if hot_child == u32::MAX {
                    let b_hot = q8_scale(q8_mul(p_node, hot_pm), n.leaf_val[hot_dir]);
                    let d_hot = q8_contract_exact(hot_d, b_hot);
                    let mut mm = m_dir;
                    while mm != 0 {
                        let r = mm.trailing_zeros() as usize;
                        mm &= mm - 1;
                        b_outs[r] = b_hot;
                        phi_deltas[r] = d_hot;
                    }
                } else {
                    let p_child = q8_mul(p_node, hot_pm);
                    eval_hot_batch4_nq8::<NQ, LOCAL_OUT, HAS_REP>(
                        ctx,
                        hot_child as usize,
                        m_dir,
                        feat_o,
                        p_child,
                        b_outs,
                        phi_outs,
                    );
                    let mut mm = m_dir;
                    while mm != 0 {
                        let r = mm.trailing_zeros() as usize;
                        mm &= mm - 1;
                        phi_deltas[r] = q8_contract_exact(hot_d, b_outs[r]);
                    }
                }

                if cold_z_zero {
                    let mut mm = m_dir;
                    while mm != 0 {
                        let r = mm.trailing_zeros() as usize;
                        mm &= mm - 1;
                        phi_outs[r][out_idx] += phi_deltas[r];
                    }
                    continue;
                }

                let cold_feat_o = if HAS_REP {
                    feat_o & !(1u64 << lf)
                } else {
                    feat_o
                };

                if !HAS_REP || n.rep_offset == u32::MAX {
                    if cold_child == u32::MAX {
                        let pvz = q8_scale(p_node, n.leaf_val[cold_dir] * z_cold);
                        let b_cl = q8_mul(pvz, omu);
                        let sub_d = q8_sum_exact(pvz);
                        let mut mm = m_dir;
                        while mm != 0 {
                            let r = mm.trailing_zeros() as usize;
                            mm &= mm - 1;
                            b_outs[r] = q8_add(b_outs[r], b_cl);
                            phi_deltas[r] -= sub_d;
                        }
                    } else {
                        let p_child = q8_mul(q8_scale(p_node, z_cold), omu);
                        let z = Q8(_mm256_setzero_pd(), _mm256_setzero_pd());
                        let mut b_cold = [z; 4];
                        eval_hot_batch4_nq8::<NQ, LOCAL_OUT, HAS_REP>(
                            ctx,
                            cold_child as usize,
                            m_dir,
                            cold_feat_o,
                            p_child,
                            &mut b_cold,
                            phi_outs,
                        );
                        let neg_inv = q8_load(&ctx.rule.neg_inv_one_minus_u, 0);
                        let mut mm = m_dir;
                        while mm != 0 {
                            let r = mm.trailing_zeros() as usize;
                            mm &= mm - 1;
                            phi_deltas[r] += q8_contract_exact(neg_inv, b_cold[r]);
                            b_outs[r] = q8_add(b_outs[r], b_cold[r]);
                        }
                    }
                } else {
                    let off = n.rep_offset as usize;
                    let z_new = ctx.rep_cold_quad[off] * z_cold;
                    let cps = q8_load(ctx.rep_cold_quad, off + 1);
                    let dc = q8_load(ctx.rep_cold_quad, off + 1 + NQ);
                    if cold_child == u32::MAX {
                        let b_cl = q8_mul(q8_scale(p_node, z_new * n.leaf_val[cold_dir]), cps);
                        let add_d = q8_contract_exact(dc, b_cl);
                        let mut mm = m_dir;
                        while mm != 0 {
                            let r = mm.trailing_zeros() as usize;
                            mm &= mm - 1;
                            phi_deltas[r] += add_d;
                            b_outs[r] = q8_add(b_outs[r], b_cl);
                        }
                    } else {
                        let p_child = q8_mul(q8_scale(p_node, z_new), cps);
                        let z = Q8(_mm256_setzero_pd(), _mm256_setzero_pd());
                        let mut b_cold = [z; 4];
                        eval_hot_batch4_nq8::<NQ, LOCAL_OUT, true>(
                            ctx,
                            cold_child as usize,
                            m_dir,
                            cold_feat_o,
                            p_child,
                            &mut b_cold,
                            phi_outs,
                        );
                        let mut mm = m_dir;
                        while mm != 0 {
                            let r = mm.trailing_zeros() as usize;
                            mm &= mm - 1;
                            phi_deltas[r] += q8_contract_exact(dc, b_cold[r]);
                            b_outs[r] = q8_add(b_outs[r], b_cold[r]);
                        }
                    }
                }

                let mut mm = m_dir;
                while mm != 0 {
                    let r = mm.trailing_zeros() as usize;
                    mm &= mm - 1;
                    phi_outs[r][out_idx] += phi_deltas[r];
                }
            }
        }

        #[allow(clippy::too_many_arguments)]
        #[target_feature(enable = "avx2,fma")]
        pub(in crate::kernels::shap_simd) fn eval_linear_hot_tree_batch4<const NQ: usize>(
            nodes: &[LinearSimdNode<NQ>],
            rep_cold_quad: &[f64],
            self_nested_mask: u64,
            rule: &FixedGlSimdRule<NQ>,
            x_local_batch4: &[[f64; 4]],
            local_out: bool,
            phi_outs: &mut [&mut [f64]; 4],
        ) {
            if nodes.is_empty() {
                return;
            }
            let ctx = HotBatch4CtxAvx2 {
                nodes,
                rep_cold_quad,
                rule,
                x_local_batch4,
            };
            let has_rep = self_nested_mask != 0;
            match NQ {
                2 => {
                    let p_root = Q2(load_f64x2(&rule.w, 0));
                    let mut b_roots = [Q2(_mm_setzero_pd()); 4];
                    match (local_out, has_rep) {
                        (false, false) => eval_hot_batch4_nq2::<NQ, false, false>(
                            &ctx,
                            0,
                            0x0F,
                            u64::MAX,
                            p_root,
                            &mut b_roots,
                            phi_outs,
                        ),
                        (false, true) => eval_hot_batch4_nq2::<NQ, false, true>(
                            &ctx,
                            0,
                            0x0F,
                            u64::MAX,
                            p_root,
                            &mut b_roots,
                            phi_outs,
                        ),
                        (true, false) => eval_hot_batch4_nq2::<NQ, true, false>(
                            &ctx,
                            0,
                            0x0F,
                            u64::MAX,
                            p_root,
                            &mut b_roots,
                            phi_outs,
                        ),
                        (true, true) => eval_hot_batch4_nq2::<NQ, true, true>(
                            &ctx,
                            0,
                            0x0F,
                            u64::MAX,
                            p_root,
                            &mut b_roots,
                            phi_outs,
                        ),
                    }
                }
                4 => {
                    let p_root = Q4(load_f64x4(&rule.w, 0));
                    let mut b_roots = [Q4(_mm256_setzero_pd()); 4];
                    match (local_out, has_rep) {
                        (false, false) => eval_hot_batch4_nq4::<NQ, false, false>(
                            &ctx,
                            0,
                            0x0F,
                            u64::MAX,
                            p_root,
                            &mut b_roots,
                            phi_outs,
                        ),
                        (false, true) => eval_hot_batch4_nq4::<NQ, false, true>(
                            &ctx,
                            0,
                            0x0F,
                            u64::MAX,
                            p_root,
                            &mut b_roots,
                            phi_outs,
                        ),
                        (true, false) => eval_hot_batch4_nq4::<NQ, true, false>(
                            &ctx,
                            0,
                            0x0F,
                            u64::MAX,
                            p_root,
                            &mut b_roots,
                            phi_outs,
                        ),
                        (true, true) => eval_hot_batch4_nq4::<NQ, true, true>(
                            &ctx,
                            0,
                            0x0F,
                            u64::MAX,
                            p_root,
                            &mut b_roots,
                            phi_outs,
                        ),
                    }
                }
                8 => {
                    let p_root = q8_load(&rule.w, 0);
                    let z = _mm256_setzero_pd();
                    let mut b_roots = [Q8(z, z); 4];
                    match (local_out, has_rep) {
                        (false, false) => eval_hot_batch4_nq8::<NQ, false, false>(
                            &ctx,
                            0,
                            0x0F,
                            u64::MAX,
                            p_root,
                            &mut b_roots,
                            phi_outs,
                        ),
                        (false, true) => eval_hot_batch4_nq8::<NQ, false, true>(
                            &ctx,
                            0,
                            0x0F,
                            u64::MAX,
                            p_root,
                            &mut b_roots,
                            phi_outs,
                        ),
                        (true, false) => eval_hot_batch4_nq8::<NQ, true, false>(
                            &ctx,
                            0,
                            0x0F,
                            u64::MAX,
                            p_root,
                            &mut b_roots,
                            phi_outs,
                        ),
                        (true, true) => eval_hot_batch4_nq8::<NQ, true, true>(
                            &ctx,
                            0,
                            0x0F,
                            u64::MAX,
                            p_root,
                            &mut b_roots,
                            phi_outs,
                        ),
                    }
                }
                _ => scalar::eval_linear_hot_tree_batch4::<NQ>(
                    nodes,
                    rep_cold_quad,
                    self_nested_mask,
                    rule,
                    x_local_batch4,
                    local_out,
                    phi_outs,
                ),
            }
        }

        // --- General-NQ Quadrature Primitives ---

        #[target_feature(enable = "avx2,fma")]
        pub(in crate::kernels::shap_simd) fn quad_hadamard_into(
            dst: &mut [f64],
            a: &[f64],
            b: &[f64],
        ) {
            let n = dst.len();
            let mut i = 0usize;
            while i + 4 <= n {
                store_f64x4(dst, i, _mm256_mul_pd(load_f64x4(a, i), load_f64x4(b, i)));
                i += 4;
            }
            if i + 2 <= n {
                store_f64x2(dst, i, _mm_mul_pd(load_f64x2(a, i), load_f64x2(b, i)));
                i += 2;
            }
            while i < n {
                dst[i] = a[i] * b[i];
                i += 1;
            }
        }

        #[target_feature(enable = "avx2,fma")]
        pub(in crate::kernels::shap_simd) fn quad_scale_mul_into(
            dst: &mut [f64],
            p: &[f64],
            scalar: f64,
            scale_vec: &[f64],
        ) {
            let n = dst.len();
            let sv4 = _mm256_set1_pd(scalar);
            let mut i = 0usize;
            while i + 4 <= n {
                let prod = _mm256_mul_pd(
                    _mm256_mul_pd(load_f64x4(p, i), sv4),
                    load_f64x4(scale_vec, i),
                );
                store_f64x4(dst, i, prod);
                i += 4;
            }
            if i + 2 <= n {
                let sv2 = _mm_set1_pd(scalar);
                let prod = _mm_mul_pd(_mm_mul_pd(load_f64x2(p, i), sv2), load_f64x2(scale_vec, i));
                store_f64x2(dst, i, prod);
                i += 2;
            }
            while i < n {
                dst[i] = (p[i] * scalar) * scale_vec[i];
                i += 1;
            }
        }

        #[target_feature(enable = "avx2,fma")]
        pub(in crate::kernels::shap_simd) fn quad_scale_into(
            dst: &mut [f64],
            alpha: f64,
            src: &[f64],
        ) {
            let n = dst.len();
            let av4 = _mm256_set1_pd(alpha);
            let mut i = 0usize;
            while i + 4 <= n {
                store_f64x4(dst, i, _mm256_mul_pd(load_f64x4(src, i), av4));
                i += 4;
            }
            if i + 2 <= n {
                let av2 = _mm_set1_pd(alpha);
                store_f64x2(dst, i, _mm_mul_pd(load_f64x2(src, i), av2));
                i += 2;
            }
            while i < n {
                dst[i] = src[i] * alpha;
                i += 1;
            }
        }

        #[target_feature(enable = "avx2,fma")]
        pub(in crate::kernels::shap_simd) fn quad_add_in_place(dst: &mut [f64], rhs: &[f64]) {
            let n = dst.len();
            let mut i = 0usize;
            while i + 4 <= n {
                store_f64x4(
                    dst,
                    i,
                    _mm256_add_pd(load_f64x4(dst, i), load_f64x4(rhs, i)),
                );
                i += 4;
            }
            if i + 2 <= n {
                store_f64x2(dst, i, _mm_add_pd(load_f64x2(dst, i), load_f64x2(rhs, i)));
                i += 2;
            }
            while i < n {
                dst[i] += rhs[i];
                i += 1;
            }
        }

        #[target_feature(enable = "avx2,fma")]
        pub(in crate::kernels::shap_simd) fn quad_dot_checked(
            delta: &[f64],
            b: &[f64],
        ) -> Result<f64> {
            let n = delta.len();
            let mut acc = _mm256_setzero_pd();
            let mut i = 0usize;
            while i + 4 <= n {
                acc = _mm256_add_pd(acc, _mm256_mul_pd(load_f64x4(delta, i), load_f64x4(b, i)));
                i += 4;
            }
            let mut sum = hsum4_exact(acc);
            while i < n {
                sum += delta[i] * b[i];
                i += 1;
            }
            if sum.is_finite() {
                Ok(sum)
            } else {
                dot(delta, b)
            }
        }

        // --- (b) Output-Vectorized `[q * k_dim + k]` Helpers & Oblivious VL ---

        #[inline]
        #[target_feature(enable = "avx2,fma")]
        fn axpy_k_avx2(alpha: f64, src: &[f64], dst: &mut [f64], k_dim: usize) {
            match k_dim {
                2 => {
                    let a2 = _mm_set1_pd(alpha);
                    let r = _mm_fmadd_pd(a2, load_f64x2(src, 0), load_f64x2(dst, 0));
                    store_f64x2(dst, 0, r);
                }
                3 => {
                    let a2 = _mm_set1_pd(alpha);
                    let r = _mm_fmadd_pd(a2, load_f64x2(src, 0), load_f64x2(dst, 0));
                    store_f64x2(dst, 0, r);
                    dst[2] = alpha.mul_add(src[2], dst[2]);
                }
                4 => {
                    let a4 = _mm256_set1_pd(alpha);
                    let r = _mm256_fmadd_pd(a4, load_f64x4(src, 0), load_f64x4(dst, 0));
                    store_f64x4(dst, 0, r);
                }
                7 => {
                    let a4 = _mm256_set1_pd(alpha);
                    let a2 = _mm_set1_pd(alpha);
                    store_f64x4(
                        dst,
                        0,
                        _mm256_fmadd_pd(a4, load_f64x4(src, 0), load_f64x4(dst, 0)),
                    );
                    store_f64x2(
                        dst,
                        4,
                        _mm_fmadd_pd(a2, load_f64x2(src, 4), load_f64x2(dst, 4)),
                    );
                    dst[6] = alpha.mul_add(src[6], dst[6]);
                }
                _ => {
                    let a4 = _mm256_set1_pd(alpha);
                    let mut k = 0usize;
                    while k + 4 <= k_dim {
                        store_f64x4(
                            dst,
                            k,
                            _mm256_fmadd_pd(a4, load_f64x4(src, k), load_f64x4(dst, k)),
                        );
                        k += 4;
                    }
                    if k + 2 <= k_dim {
                        let a2 = _mm_set1_pd(alpha);
                        store_f64x2(
                            dst,
                            k,
                            _mm_fmadd_pd(a2, load_f64x2(src, k), load_f64x2(dst, k)),
                        );
                        k += 2;
                    }
                    while k < k_dim {
                        dst[k] = alpha.mul_add(src[k], dst[k]);
                        k += 1;
                    }
                }
            }
        }

        #[inline]
        #[target_feature(enable = "avx2,fma")]
        fn lincomb2_k_avx2(a: f64, va: &[f64], b: f64, vb: &[f64], dst: &mut [f64], k_dim: usize) {
            match k_dim {
                2 => {
                    let v = _mm_fmadd_pd(
                        _mm_set1_pd(b),
                        load_f64x2(vb, 0),
                        _mm_mul_pd(_mm_set1_pd(a), load_f64x2(va, 0)),
                    );
                    store_f64x2(dst, 0, v);
                }
                3 => {
                    let v = _mm_fmadd_pd(
                        _mm_set1_pd(b),
                        load_f64x2(vb, 0),
                        _mm_mul_pd(_mm_set1_pd(a), load_f64x2(va, 0)),
                    );
                    store_f64x2(dst, 0, v);
                    dst[2] = b.mul_add(vb[2], a * va[2]);
                }
                4 => {
                    let v = _mm256_fmadd_pd(
                        _mm256_set1_pd(b),
                        load_f64x4(vb, 0),
                        _mm256_mul_pd(_mm256_set1_pd(a), load_f64x4(va, 0)),
                    );
                    store_f64x4(dst, 0, v);
                }
                7 => {
                    let a4 = _mm256_set1_pd(a);
                    let b4 = _mm256_set1_pd(b);
                    let a2 = _mm_set1_pd(a);
                    let b2 = _mm_set1_pd(b);
                    store_f64x4(
                        dst,
                        0,
                        _mm256_fmadd_pd(
                            b4,
                            load_f64x4(vb, 0),
                            _mm256_mul_pd(a4, load_f64x4(va, 0)),
                        ),
                    );
                    store_f64x2(
                        dst,
                        4,
                        _mm_fmadd_pd(b2, load_f64x2(vb, 4), _mm_mul_pd(a2, load_f64x2(va, 4))),
                    );
                    dst[6] = b.mul_add(vb[6], a * va[6]);
                }
                _ => {
                    let a4 = _mm256_set1_pd(a);
                    let b4 = _mm256_set1_pd(b);
                    let mut k = 0usize;
                    while k + 4 <= k_dim {
                        store_f64x4(
                            dst,
                            k,
                            _mm256_fmadd_pd(
                                b4,
                                load_f64x4(vb, k),
                                _mm256_mul_pd(a4, load_f64x4(va, k)),
                            ),
                        );
                        k += 4;
                    }
                    if k + 2 <= k_dim {
                        let a2 = _mm_set1_pd(a);
                        let b2 = _mm_set1_pd(b);
                        store_f64x2(
                            dst,
                            k,
                            _mm_fmadd_pd(b2, load_f64x2(vb, k), _mm_mul_pd(a2, load_f64x2(va, k))),
                        );
                        k += 2;
                    }
                    while k < k_dim {
                        dst[k] = b.mul_add(vb[k], a * va[k]);
                        k += 1;
                    }
                }
            }
        }

        #[target_feature(enable = "avx2,fma")]
        pub(in crate::kernels::shap_simd) fn vec_outer_init(
            p_scaled: &[f64],
            v_leaf: &[f64],
            nq: usize,
            k_dim: usize,
            b_out: &mut [f64],
        ) {
            match k_dim {
                2 => {
                    let v0 = load_f64x2(v_leaf, 0);
                    for (q, &ps) in p_scaled[..nq].iter().enumerate() {
                        store_f64x2(b_out, q * 2, _mm_mul_pd(_mm_set1_pd(ps), v0));
                    }
                }
                3 => {
                    let v0 = load_f64x2(v_leaf, 0);
                    let v2 = v_leaf[2];
                    for (q, &ps) in p_scaled[..nq].iter().enumerate() {
                        store_f64x2(b_out, q * 3, _mm_mul_pd(_mm_set1_pd(ps), v0));
                        b_out[q * 3 + 2] = ps * v2;
                    }
                }
                4 => {
                    let v0 = load_f64x4(v_leaf, 0);
                    for (q, &ps) in p_scaled[..nq].iter().enumerate() {
                        store_f64x4(b_out, q * 4, _mm256_mul_pd(_mm256_set1_pd(ps), v0));
                    }
                }
                7 => {
                    let v0 = load_f64x4(v_leaf, 0);
                    let v4 = load_f64x2(v_leaf, 4);
                    let v6 = v_leaf[6];
                    for (q, &ps) in p_scaled[..nq].iter().enumerate() {
                        let base = q * 7;
                        store_f64x4(b_out, base, _mm256_mul_pd(_mm256_set1_pd(ps), v0));
                        store_f64x2(b_out, base + 4, _mm_mul_pd(_mm_set1_pd(ps), v4));
                        b_out[base + 6] = ps * v6;
                    }
                }
                _ => {
                    for (q, &ps) in p_scaled[..nq].iter().enumerate() {
                        quad_scale_into(
                            &mut b_out[q * k_dim..(q + 1) * k_dim],
                            ps,
                            &v_leaf[..k_dim],
                        );
                    }
                }
            }
        }

        #[target_feature(enable = "avx2,fma")]
        pub(in crate::kernels::shap_simd) fn vec_contract_quad_add(
            delta: &[f64],
            b_qk: &[f64],
            nq: usize,
            k_dim: usize,
            phi_k: &mut [f64],
        ) -> Result<()> {
            if nq == 0 || k_dim == 0 {
                return Ok(());
            }
            let mut k = 0usize;
            while k + 4 <= k_dim {
                let mut acc = _mm256_mul_pd(_mm256_set1_pd(delta[0]), load_f64x4(b_qk, k));
                for (q, &dq) in delta[..nq].iter().enumerate().skip(1) {
                    acc = _mm256_fmadd_pd(_mm256_set1_pd(dq), load_f64x4(b_qk, q * k_dim + k), acc);
                }
                let mut tmp = [0.0_f64; 4];
                store_f64x4(&mut tmp, 0, acc);
                if !(tmp[0].is_finite()
                    && tmp[1].is_finite()
                    && tmp[2].is_finite()
                    && tmp[3].is_finite())
                {
                    return vec_contract_quad_add_tail_fallback(delta, b_qk, nq, k_dim, k, phi_k);
                }
                store_f64x4(phi_k, k, _mm256_add_pd(load_f64x4(phi_k, k), acc));
                k += 4;
            }
            if k + 2 <= k_dim {
                let mut acc = _mm_mul_pd(_mm_set1_pd(delta[0]), load_f64x2(b_qk, k));
                for (q, &dq) in delta[..nq].iter().enumerate().skip(1) {
                    acc = _mm_fmadd_pd(_mm_set1_pd(dq), load_f64x2(b_qk, q * k_dim + k), acc);
                }
                let mut tmp = [0.0_f64; 2];
                store_f64x2(&mut tmp, 0, acc);
                if !(tmp[0].is_finite() && tmp[1].is_finite()) {
                    return vec_contract_quad_add_tail_fallback(delta, b_qk, nq, k_dim, k, phi_k);
                }
                store_f64x2(phi_k, k, _mm_add_pd(load_f64x2(phi_k, k), acc));
                k += 2;
            }
            while k < k_dim {
                let mut acc = delta[0] * b_qk[k];
                for (q, &dq) in delta[..nq].iter().enumerate().skip(1) {
                    acc = dq.mul_add(b_qk[q * k_dim + k], acc);
                }
                if !acc.is_finite() {
                    return vec_contract_quad_add_tail_fallback(delta, b_qk, nq, k_dim, k, phi_k);
                }
                phi_k[k] += acc;
                k += 1;
            }
            Ok(())
        }

        #[cold]
        #[inline(never)]
        fn vec_contract_quad_add_tail_fallback(
            delta: &[f64],
            b_qk: &[f64],
            nq: usize,
            k_dim: usize,
            start_k: usize,
            phi_k: &mut [f64],
        ) -> Result<()> {
            let mut col_stack = [0.0_f64; 64];
            let mut col_heap = Vec::new();
            let col: &mut [f64] = if nq <= 64 {
                &mut col_stack[..nq]
            } else {
                col_heap.resize(nq, 0.0);
                &mut col_heap[..nq]
            };
            for (k, phi_slot) in phi_k[..k_dim].iter_mut().enumerate().skip(start_k) {
                for q in 0..nq {
                    col[q] = b_qk[q * k_dim + k];
                }
                *phi_slot += dot(&delta[..nq], col)?;
            }
            Ok(())
        }

        #[allow(clippy::too_many_arguments)]
        #[target_feature(enable = "avx2,fma")]
        fn eval_oblivious_vec_cold<const NQ: usize, const CONDITIONED: bool>(
            view: &ObliviousLinearSimdView<'_>,
            k_dim: usize,
            num_internal: usize,
            level_go_left: &[bool; 16],
            rule: &FixedGlSimdRule<NQ>,
            cond: ShapFeatureCond,
            lvl: usize,
            u: usize,
            dir: usize,
            child_u: usize,
            z_e: f64,
            p_parent: &[f64; NQ],
            b_out: &mut [f64],
            b_aux: &mut [f64],
            feat_o: u64,
            phi_local: &mut [f64],
            err_slot: &mut Option<ArborError>,
        ) -> bool {
            let k_nq = NQ * k_dim;
            let z_zero_bit = if dir == 0 {
                OBLIVIOUS_EDGE_FLAG_LEFT_Z_ZERO
            } else {
                OBLIVIOUS_EDGE_FLAG_RIGHT_Z_ZERO
            };
            if (view.node_flags[u] & z_zero_bit) != 0 {
                b_out[..k_nq].fill(0.0);
                return true;
            }
            if lvl + 1 == view.depth {
                let lid = child_u - num_internal;
                let v_slice = &view.leaf_values[lid * k_dim..(lid + 1) * k_dim];
                let mut p_s = [0.0_f64; NQ];
                for q in 0..NQ {
                    p_s[q] = p_parent[q] * z_e;
                }
                vec_outer_init(&p_s, v_slice, NQ, k_dim, b_out);
                true
            } else {
                let mut p_child = [0.0_f64; NQ];
                for q in 0..NQ {
                    p_child[q] = p_parent[q] * z_e;
                }
                eval_oblivious_vec_node::<NQ, CONDITIONED>(
                    view,
                    k_dim,
                    num_internal,
                    level_go_left,
                    rule,
                    cond,
                    lvl + 1,
                    child_u,
                    &p_child,
                    b_out,
                    b_aux,
                    feat_o,
                    phi_local,
                    err_slot,
                )
            }
        }

        #[allow(clippy::too_many_arguments)]
        #[target_feature(enable = "avx2,fma")]
        fn eval_oblivious_vec_node<const NQ: usize, const CONDITIONED: bool>(
            view: &ObliviousLinearSimdView<'_>,
            k_dim: usize,
            num_internal: usize,
            level_go_left: &[bool; 16],
            rule: &FixedGlSimdRule<NQ>,
            cond: ShapFeatureCond,
            lvl: usize,
            u: usize,
            p_node: &[f64; NQ],
            b_out: &mut [f64],
            b_aux: &mut [f64],
            feat_o: u64,
            phi_local: &mut [f64],
            err_slot: &mut Option<ArborError>,
        ) -> bool {
            let k_nq = NQ * k_dim;
            let go_left = level_go_left[lvl];
            let lf = view.level_local_feat[lvl];
            let left_u = 2 * u + 1;
            let right_u = 2 * u + 2;
            let children_are_leaves = lvl + 1 == view.depth;

            if CONDITIONED {
                match cond {
                    ShapFeatureCond::InS(cf) if cf == lf => {
                        let child_u = if go_left { left_u } else { right_u };
                        if children_are_leaves {
                            let lid = child_u - num_internal;
                            let v_slice = &view.leaf_values[lid * k_dim..(lid + 1) * k_dim];
                            vec_outer_init(p_node, v_slice, NQ, k_dim, b_out);
                            return true;
                        }
                        return eval_oblivious_vec_node::<NQ, CONDITIONED>(
                            view,
                            k_dim,
                            num_internal,
                            level_go_left,
                            rule,
                            cond,
                            lvl + 1,
                            child_u,
                            p_node,
                            b_out,
                            b_aux,
                            feat_o,
                            phi_local,
                            err_slot,
                        );
                    }
                    ShapFeatureCond::NotInS(cf) if cf == lf => {
                        let (b_second, b_next_aux) = b_aux.split_at_mut(k_nq);
                        let z_l = view.r_left[u];
                        if z_l == 0.0 {
                            b_out[..k_nq].fill(0.0);
                        } else if children_are_leaves {
                            let lid = left_u - num_internal;
                            let v_slice = &view.leaf_values[lid * k_dim..(lid + 1) * k_dim];
                            let mut p_s = [0.0_f64; NQ];
                            for q in 0..NQ {
                                p_s[q] = p_node[q] * z_l;
                            }
                            vec_outer_init(&p_s, v_slice, NQ, k_dim, b_out);
                        } else {
                            let mut p_child = [0.0_f64; NQ];
                            for q in 0..NQ {
                                p_child[q] = p_node[q] * z_l;
                            }
                            if !eval_oblivious_vec_node::<NQ, CONDITIONED>(
                                view,
                                k_dim,
                                num_internal,
                                level_go_left,
                                rule,
                                cond,
                                lvl + 1,
                                left_u,
                                &p_child,
                                b_out,
                                b_next_aux,
                                feat_o,
                                phi_local,
                                err_slot,
                            ) {
                                return false;
                            }
                        }
                        let z_r = view.r_right[u];
                        if z_r != 0.0 {
                            if children_are_leaves {
                                let lid = right_u - num_internal;
                                let v_slice = &view.leaf_values[lid * k_dim..(lid + 1) * k_dim];
                                for q in 0..NQ {
                                    axpy_k_avx2(
                                        p_node[q] * z_r,
                                        v_slice,
                                        &mut b_out[q * k_dim..(q + 1) * k_dim],
                                        k_dim,
                                    );
                                }
                            } else {
                                let mut p_child = [0.0_f64; NQ];
                                for q in 0..NQ {
                                    p_child[q] = p_node[q] * z_r;
                                }
                                if !eval_oblivious_vec_node::<NQ, CONDITIONED>(
                                    view,
                                    k_dim,
                                    num_internal,
                                    level_go_left,
                                    rule,
                                    cond,
                                    lvl + 1,
                                    right_u,
                                    &p_child,
                                    b_second,
                                    b_next_aux,
                                    feat_o,
                                    phi_local,
                                    err_slot,
                                ) {
                                    return false;
                                }
                                quad_add_in_place(&mut b_out[..k_nq], &b_second[..k_nq]);
                            }
                        }
                        return true;
                    }
                    _ => {}
                }
            }

            let lf_usize = lf as usize;
            let (b_second, b_next_aux) = b_aux.split_at_mut(k_nq);

            if ((feat_o >> lf_usize) & 1) != 0 {
                let phi_base = lf_usize * k_dim;
                let (hot_dir, hot_u, cold_dir, cold_u, z_cold) = if go_left {
                    (0usize, left_u, 1usize, right_u, view.r_right[u])
                } else {
                    (1usize, right_u, 0usize, left_u, view.r_left[u])
                };
                let base = (u * 2 + hot_dir) * (2 * NQ);
                let p_mult = &view.hot_quad[base..base + NQ];
                let delta_hot = &view.hot_quad[base + NQ..base + 2 * NQ];
                let cold_z_zero_bit = if cold_dir == 0 {
                    OBLIVIOUS_EDGE_FLAG_LEFT_Z_ZERO
                } else {
                    OBLIVIOUS_EDGE_FLAG_RIGHT_Z_ZERO
                };
                let cold_z_zero = (view.node_flags[u] & cold_z_zero_bit) != 0;

                if children_are_leaves {
                    let mut p_hot = [0.0_f64; NQ];
                    for q in 0..NQ {
                        p_hot[q] = p_node[q] * p_mult[q];
                    }
                    let c_hot = scalar::contract_quad_exact::<NQ>(delta_hot, &p_hot);
                    let v_hot = &view.leaf_values
                        [(hot_u - num_internal) * k_dim..(hot_u - num_internal + 1) * k_dim];
                    let phi_k = &mut phi_local[phi_base..phi_base + k_dim];

                    if cold_z_zero {
                        let ok =
                            c_hot.is_finite() && v_hot.iter().all(|&v| (c_hot * v).is_finite());
                        if ok {
                            axpy_k_avx2(c_hot, v_hot, phi_k, k_dim);
                            vec_outer_init(&p_hot, v_hot, NQ, k_dim, b_out);
                            return true;
                        }
                        let zero_ac = [0.0_f64; NQ];
                        if let Err(e) = scalar::oblivious_penultimate_fallback::<NQ>(
                            &p_hot, delta_hot, v_hot, false, &zero_ac, delta_hot, v_hot, k_dim,
                            b_out, phi_k,
                        ) {
                            *err_slot = Some(e);
                            return false;
                        }
                        return true;
                    }

                    let v_cold = &view.leaf_values
                        [(cold_u - num_internal) * k_dim..(cold_u - num_internal + 1) * k_dim];
                    let rep_off = view.rep_offset[u];
                    let (c_cold, ac, delta_cold): (f64, [f64; NQ], &[f64]) = if rep_off == u32::MAX
                    {
                        let c_cold = -(z_cold * scalar::sum_quad_exact::<NQ>(p_node));
                        let mut ac = [0.0_f64; NQ];
                        for q in 0..NQ {
                            ac[q] = (p_node[q] * z_cold) * rule.one_minus_u[q];
                        }
                        (c_cold, ac, &rule.neg_inv_one_minus_u)
                    } else {
                        let off = rep_off as usize;
                        let z_new = view.rep_cold_quad[off] * z_cold;
                        let cold_p_scale = &view.rep_cold_quad[off + 1..off + 1 + NQ];
                        let delta_cold = &view.rep_cold_quad[off + 1 + NQ..off + 1 + 2 * NQ];
                        let mut ac = [0.0_f64; NQ];
                        for q in 0..NQ {
                            ac[q] = (p_node[q] * z_new) * cold_p_scale[q];
                        }
                        let c_cold = scalar::contract_quad_exact::<NQ>(delta_cold, &ac);
                        (c_cold, ac, delta_cold)
                    };

                    let ok = c_hot.is_finite()
                        && c_cold.is_finite()
                        && v_hot
                            .iter()
                            .zip(v_cold)
                            .all(|(&vh, &vc)| (c_hot * vh + c_cold * vc).is_finite());
                    if ok {
                        axpy_k_avx2(c_hot, v_hot, phi_k, k_dim);
                        axpy_k_avx2(c_cold, v_cold, phi_k, k_dim);
                        for q in 0..NQ {
                            lincomb2_k_avx2(
                                p_hot[q],
                                v_hot,
                                ac[q],
                                v_cold,
                                &mut b_out[q * k_dim..(q + 1) * k_dim],
                                k_dim,
                            );
                        }
                        return true;
                    }
                    if let Err(e) = scalar::oblivious_penultimate_fallback::<NQ>(
                        &p_hot, delta_hot, v_hot, true, &ac, delta_cold, v_cold, k_dim, b_out,
                        phi_k,
                    ) {
                        *err_slot = Some(e);
                        return false;
                    }
                    return true;
                }

                let mut p_child = [0.0_f64; NQ];
                for q in 0..NQ {
                    p_child[q] = p_node[q] * p_mult[q];
                }
                if !eval_oblivious_vec_node::<NQ, CONDITIONED>(
                    view,
                    k_dim,
                    num_internal,
                    level_go_left,
                    rule,
                    cond,
                    lvl + 1,
                    hot_u,
                    &p_child,
                    b_out,
                    b_next_aux,
                    feat_o,
                    phi_local,
                    err_slot,
                ) {
                    return false;
                }
                if let Err(e) = vec_contract_quad_add(
                    delta_hot,
                    b_out,
                    NQ,
                    k_dim,
                    &mut phi_local[phi_base..phi_base + k_dim],
                ) {
                    *err_slot = Some(e);
                    return false;
                }

                if cold_z_zero {
                    return true;
                }

                let cold_feat_o = feat_o & !(1u64 << lf_usize);
                let rep_off = view.rep_offset[u];
                let delta_cold: &[f64] = if rep_off == u32::MAX {
                    for q in 0..NQ {
                        p_child[q] = (p_node[q] * z_cold) * rule.one_minus_u[q];
                    }
                    &rule.neg_inv_one_minus_u
                } else {
                    let off = rep_off as usize;
                    let z_new = view.rep_cold_quad[off] * z_cold;
                    let cold_p_scale = &view.rep_cold_quad[off + 1..off + 1 + NQ];
                    for q in 0..NQ {
                        p_child[q] = (p_node[q] * z_new) * cold_p_scale[q];
                    }
                    &view.rep_cold_quad[off + 1 + NQ..off + 1 + 2 * NQ]
                };

                if !eval_oblivious_vec_node::<NQ, CONDITIONED>(
                    view,
                    k_dim,
                    num_internal,
                    level_go_left,
                    rule,
                    cond,
                    lvl + 1,
                    cold_u,
                    &p_child,
                    b_second,
                    b_next_aux,
                    cold_feat_o,
                    phi_local,
                    err_slot,
                ) {
                    return false;
                }
                if let Err(e) = vec_contract_quad_add(
                    delta_cold,
                    b_second,
                    NQ,
                    k_dim,
                    &mut phi_local[phi_base..phi_base + k_dim],
                ) {
                    *err_slot = Some(e);
                    return false;
                }
                quad_add_in_place(&mut b_out[..k_nq], &b_second[..k_nq]);
                true
            } else {
                if !eval_oblivious_vec_cold::<NQ, CONDITIONED>(
                    view,
                    k_dim,
                    num_internal,
                    level_go_left,
                    rule,
                    cond,
                    lvl,
                    u,
                    0,
                    left_u,
                    view.r_left[u],
                    p_node,
                    b_out,
                    b_next_aux,
                    feat_o,
                    phi_local,
                    err_slot,
                ) {
                    return false;
                }
                if !eval_oblivious_vec_cold::<NQ, CONDITIONED>(
                    view,
                    k_dim,
                    num_internal,
                    level_go_left,
                    rule,
                    cond,
                    lvl,
                    u,
                    1,
                    right_u,
                    view.r_right[u],
                    p_node,
                    b_second,
                    b_next_aux,
                    feat_o,
                    phi_local,
                    err_slot,
                ) {
                    return false;
                }
                quad_add_in_place(&mut b_out[..k_nq], &b_second[..k_nq]);
                true
            }
        }

        #[target_feature(enable = "avx2,fma")]
        pub(in crate::kernels::shap_simd) fn eval_oblivious_linear_vec(
            view: &ObliviousLinearSimdView<'_>,
            k_dim: usize,
            level_go_left: &[bool; 16],
            cond: ShapFeatureCond,
            b_scratch: &mut [f64],
            phi_local: &mut [f64],
        ) -> Result<()> {
            let nq = oblivious_quadrature_order(view.depth);
            let num_internal = (1usize << view.depth) - 1;
            let k_nq = nq * k_dim;
            let (b_root, b_aux) = b_scratch.split_at_mut(k_nq);
            let mut err_slot = None;
            let ok = if matches!(cond, ShapFeatureCond::None) {
                match nq {
                    1 => eval_oblivious_vec_node::<1, false>(
                        view,
                        k_dim,
                        num_internal,
                        level_go_left,
                        &GL_SIMD_1,
                        cond,
                        0,
                        0,
                        &GL_SIMD_1.w,
                        b_root,
                        b_aux,
                        u64::MAX,
                        phi_local,
                        &mut err_slot,
                    ),
                    2 => eval_oblivious_vec_node::<2, false>(
                        view,
                        k_dim,
                        num_internal,
                        level_go_left,
                        &GL_SIMD_2,
                        cond,
                        0,
                        0,
                        &GL_SIMD_2.w,
                        b_root,
                        b_aux,
                        u64::MAX,
                        phi_local,
                        &mut err_slot,
                    ),
                    4 => eval_oblivious_vec_node::<4, false>(
                        view,
                        k_dim,
                        num_internal,
                        level_go_left,
                        &GL_SIMD_4,
                        cond,
                        0,
                        0,
                        &GL_SIMD_4.w,
                        b_root,
                        b_aux,
                        u64::MAX,
                        phi_local,
                        &mut err_slot,
                    ),
                    _ => eval_oblivious_vec_node::<8, false>(
                        view,
                        k_dim,
                        num_internal,
                        level_go_left,
                        &GL_SIMD_8,
                        cond,
                        0,
                        0,
                        &GL_SIMD_8.w,
                        b_root,
                        b_aux,
                        u64::MAX,
                        phi_local,
                        &mut err_slot,
                    ),
                }
            } else {
                match nq {
                    1 => eval_oblivious_vec_node::<1, true>(
                        view,
                        k_dim,
                        num_internal,
                        level_go_left,
                        &GL_SIMD_1,
                        cond,
                        0,
                        0,
                        &GL_SIMD_1.w,
                        b_root,
                        b_aux,
                        u64::MAX,
                        phi_local,
                        &mut err_slot,
                    ),
                    2 => eval_oblivious_vec_node::<2, true>(
                        view,
                        k_dim,
                        num_internal,
                        level_go_left,
                        &GL_SIMD_2,
                        cond,
                        0,
                        0,
                        &GL_SIMD_2.w,
                        b_root,
                        b_aux,
                        u64::MAX,
                        phi_local,
                        &mut err_slot,
                    ),
                    4 => eval_oblivious_vec_node::<4, true>(
                        view,
                        k_dim,
                        num_internal,
                        level_go_left,
                        &GL_SIMD_4,
                        cond,
                        0,
                        0,
                        &GL_SIMD_4.w,
                        b_root,
                        b_aux,
                        u64::MAX,
                        phi_local,
                        &mut err_slot,
                    ),
                    _ => eval_oblivious_vec_node::<8, true>(
                        view,
                        k_dim,
                        num_internal,
                        level_go_left,
                        &GL_SIMD_8,
                        cond,
                        0,
                        0,
                        &GL_SIMD_8.w,
                        b_root,
                        b_aux,
                        u64::MAX,
                        phi_local,
                        &mut err_slot,
                    ),
                }
            };
            if ok {
                Ok(())
            } else {
                Err(err_slot.unwrap_or(ArborError::InvalidData {
                    context: "eval_oblivious_linear_vec_simd",
                    reason: "internal error: missing failure payload".to_string(),
                }))
            }
        }

        #[inline]
        #[target_feature(enable = "avx2,fma")]
        fn vec_contract_quad_add_bounded(
            delta: &[f64],
            b_qk: &[f64],
            nq: usize,
            k_dim: usize,
            phi_k: &mut [f64],
        ) {
            if nq == 0 || k_dim == 0 {
                return;
            }
            match k_dim {
                4 => {
                    let mut acc = _mm256_mul_pd(_mm256_set1_pd(delta[0]), load_f64x4(b_qk, 0));
                    for (q, &dq) in delta[..nq].iter().enumerate().skip(1) {
                        acc = _mm256_fmadd_pd(_mm256_set1_pd(dq), load_f64x4(b_qk, q * 4), acc);
                    }
                    store_f64x4(phi_k, 0, _mm256_add_pd(load_f64x4(phi_k, 0), acc));
                }
                2 => {
                    let mut acc = _mm_mul_pd(_mm_set1_pd(delta[0]), load_f64x2(b_qk, 0));
                    for (q, &dq) in delta[..nq].iter().enumerate().skip(1) {
                        acc = _mm_fmadd_pd(_mm_set1_pd(dq), load_f64x2(b_qk, q * 2), acc);
                    }
                    store_f64x2(phi_k, 0, _mm_add_pd(load_f64x2(phi_k, 0), acc));
                }
                _ => {
                    let mut k = 0usize;
                    while k + 4 <= k_dim {
                        let mut acc = _mm256_mul_pd(_mm256_set1_pd(delta[0]), load_f64x4(b_qk, k));
                        for (q, &dq) in delta[..nq].iter().enumerate().skip(1) {
                            acc = _mm256_fmadd_pd(
                                _mm256_set1_pd(dq),
                                load_f64x4(b_qk, q * k_dim + k),
                                acc,
                            );
                        }
                        store_f64x4(phi_k, k, _mm256_add_pd(load_f64x4(phi_k, k), acc));
                        k += 4;
                    }
                    if k + 2 <= k_dim {
                        let mut acc = _mm_mul_pd(_mm_set1_pd(delta[0]), load_f64x2(b_qk, k));
                        for (q, &dq) in delta[..nq].iter().enumerate().skip(1) {
                            acc =
                                _mm_fmadd_pd(_mm_set1_pd(dq), load_f64x2(b_qk, q * k_dim + k), acc);
                        }
                        store_f64x2(phi_k, k, _mm_add_pd(load_f64x2(phi_k, k), acc));
                        k += 2;
                    }
                    while k < k_dim {
                        let mut acc = delta[0] * b_qk[k];
                        for (q, &dq) in delta[..nq].iter().enumerate().skip(1) {
                            acc = dq.mul_add(b_qk[q * k_dim + k], acc);
                        }
                        phi_k[k] += acc;
                        k += 1;
                    }
                }
            }
        }

        #[allow(clippy::too_many_arguments)]
        #[target_feature(enable = "avx2,fma")]
        fn eval_oblivious_vec_batch4_cold<const NQ: usize, const BOUNDED: bool>(
            view: &ObliviousLinearSimdView<'_>,
            k_dim: usize,
            num_internal: usize,
            dir_masks: &[u8; 16],
            rule: &FixedGlSimdRule<NQ>,
            lvl: usize,
            u: usize,
            dir: usize,
            child_u: usize,
            z_e: f64,
            group_mask: u8,
            p_parent: &[f64; NQ],
            b_out_4: &mut [f64],
            b_aux_4: &mut [f64],
            feat_o: u64,
            phi_locals: &mut [&mut [f64]; 4],
            err_slot: &mut Option<ArborError>,
        ) -> bool {
            let k_nq = NQ * k_dim;
            let z_zero_bit = if dir == 0 {
                OBLIVIOUS_EDGE_FLAG_LEFT_Z_ZERO
            } else {
                OBLIVIOUS_EDGE_FLAG_RIGHT_Z_ZERO
            };
            if (view.node_flags[u] & z_zero_bit) != 0 {
                let mut m = group_mask;
                while m != 0 {
                    let r = m.trailing_zeros() as usize;
                    m &= m - 1;
                    b_out_4[r * k_nq..(r + 1) * k_nq].fill(0.0);
                }
                return true;
            }
            if lvl + 1 == view.depth {
                let lid = child_u - num_internal;
                let v_slice = &view.leaf_values[lid * k_dim..(lid + 1) * k_dim];
                let mut p_s = [0.0_f64; NQ];
                for q in 0..NQ {
                    p_s[q] = p_parent[q] * z_e;
                }
                let r0 = group_mask.trailing_zeros() as usize;
                vec_outer_init(
                    &p_s,
                    v_slice,
                    NQ,
                    k_dim,
                    &mut b_out_4[r0 * k_nq..(r0 + 1) * k_nq],
                );
                let mut m = group_mask & !(1u8 << r0);
                while m != 0 {
                    let r = m.trailing_zeros() as usize;
                    m &= m - 1;
                    b_out_4.copy_within(r0 * k_nq..(r0 + 1) * k_nq, r * k_nq);
                }
                true
            } else {
                let mut p_child = [0.0_f64; NQ];
                for q in 0..NQ {
                    p_child[q] = p_parent[q] * z_e;
                }
                eval_oblivious_vec_batch4_node::<NQ, BOUNDED>(
                    view,
                    k_dim,
                    num_internal,
                    dir_masks,
                    rule,
                    lvl + 1,
                    child_u,
                    group_mask,
                    &p_child,
                    b_out_4,
                    b_aux_4,
                    feat_o,
                    phi_locals,
                    err_slot,
                )
            }
        }

        #[allow(clippy::too_many_arguments)]
        #[target_feature(enable = "avx2,fma")]
        fn eval_oblivious_vec_batch4_node<const NQ: usize, const BOUNDED: bool>(
            view: &ObliviousLinearSimdView<'_>,
            k_dim: usize,
            num_internal: usize,
            dir_masks: &[u8; 16],
            rule: &FixedGlSimdRule<NQ>,
            lvl: usize,
            u: usize,
            group_mask: u8,
            p_node: &[f64; NQ],
            b_out_4: &mut [f64],
            b_aux_4: &mut [f64],
            feat_o: u64,
            phi_locals: &mut [&mut [f64]; 4],
            err_slot: &mut Option<ArborError>,
        ) -> bool {
            let k_nq = NQ * k_dim;
            let stride4 = 4 * k_nq;
            let lf_usize = view.level_local_feat[lvl] as usize;
            let left_u = 2 * u + 1;
            let right_u = 2 * u + 2;
            let children_are_leaves = lvl + 1 == view.depth;
            let (b_second_4, b_next_aux_4) = b_aux_4.split_at_mut(stride4);

            if ((feat_o >> lf_usize) & 1) == 0 {
                if !eval_oblivious_vec_batch4_cold::<NQ, BOUNDED>(
                    view,
                    k_dim,
                    num_internal,
                    dir_masks,
                    rule,
                    lvl,
                    u,
                    0,
                    left_u,
                    view.r_left[u],
                    group_mask,
                    p_node,
                    b_out_4,
                    b_next_aux_4,
                    feat_o,
                    phi_locals,
                    err_slot,
                ) {
                    return false;
                }
                if !eval_oblivious_vec_batch4_cold::<NQ, BOUNDED>(
                    view,
                    k_dim,
                    num_internal,
                    dir_masks,
                    rule,
                    lvl,
                    u,
                    1,
                    right_u,
                    view.r_right[u],
                    group_mask,
                    p_node,
                    b_second_4,
                    b_next_aux_4,
                    feat_o,
                    phi_locals,
                    err_slot,
                ) {
                    return false;
                }
                let mut m = group_mask;
                while m != 0 {
                    let r = m.trailing_zeros() as usize;
                    m &= m - 1;
                    let off = r * k_nq;
                    quad_add_in_place(&mut b_out_4[off..off + k_nq], &b_second_4[off..off + k_nq]);
                }
                return true;
            }

            let phi_base = lf_usize * k_dim;
            let gl = dir_masks[lvl] & group_mask;
            let split_masks = [gl, group_mask & !gl];

            for (hot_dir, &m_dir) in split_masks.iter().enumerate() {
                if m_dir == 0 {
                    continue;
                }
                let (hot_u, cold_dir, cold_u, z_cold) = if hot_dir == 0 {
                    (left_u, 1usize, right_u, view.r_right[u])
                } else {
                    (right_u, 0usize, left_u, view.r_left[u])
                };
                let base = (u * 2 + hot_dir) * (2 * NQ);
                let p_mult = &view.hot_quad[base..base + NQ];
                let delta_hot = &view.hot_quad[base + NQ..base + 2 * NQ];
                let cold_z_zero_bit = if cold_dir == 0 {
                    OBLIVIOUS_EDGE_FLAG_LEFT_Z_ZERO
                } else {
                    OBLIVIOUS_EDGE_FLAG_RIGHT_Z_ZERO
                };
                let cold_z_zero = (view.node_flags[u] & cold_z_zero_bit) != 0;

                if children_are_leaves {
                    let mut p_hot = [0.0_f64; NQ];
                    for q in 0..NQ {
                        p_hot[q] = p_node[q] * p_mult[q];
                    }
                    let c_hot = scalar::contract_quad_exact::<NQ>(delta_hot, &p_hot);
                    let v_hot = &view.leaf_values
                        [(hot_u - num_internal) * k_dim..(hot_u - num_internal + 1) * k_dim];

                    if cold_z_zero {
                        let ok = BOUNDED
                            || (c_hot.is_finite()
                                && v_hot.iter().all(|&v| (c_hot * v).is_finite()));
                        if ok {
                            let r0 = m_dir.trailing_zeros() as usize;
                            vec_outer_init(
                                &p_hot,
                                v_hot,
                                NQ,
                                k_dim,
                                &mut b_out_4[r0 * k_nq..(r0 + 1) * k_nq],
                            );
                            axpy_k_avx2(
                                c_hot,
                                v_hot,
                                &mut phi_locals[r0][phi_base..phi_base + k_dim],
                                k_dim,
                            );
                            let mut mm = m_dir & !(1u8 << r0);
                            while mm != 0 {
                                let r = mm.trailing_zeros() as usize;
                                mm &= mm - 1;
                                b_out_4.copy_within(r0 * k_nq..(r0 + 1) * k_nq, r * k_nq);
                                axpy_k_avx2(
                                    c_hot,
                                    v_hot,
                                    &mut phi_locals[r][phi_base..phi_base + k_dim],
                                    k_dim,
                                );
                            }
                            continue;
                        }
                        let zero_ac = [0.0_f64; NQ];
                        let mut mm = m_dir;
                        while mm != 0 {
                            let r = mm.trailing_zeros() as usize;
                            mm &= mm - 1;
                            if let Err(e) = scalar::oblivious_penultimate_fallback::<NQ>(
                                &p_hot,
                                delta_hot,
                                v_hot,
                                false,
                                &zero_ac,
                                delta_hot,
                                v_hot,
                                k_dim,
                                &mut b_out_4[r * k_nq..(r + 1) * k_nq],
                                &mut phi_locals[r][phi_base..phi_base + k_dim],
                            ) {
                                *err_slot = Some(e);
                                return false;
                            }
                        }
                        continue;
                    }

                    let v_cold = &view.leaf_values
                        [(cold_u - num_internal) * k_dim..(cold_u - num_internal + 1) * k_dim];
                    let rep_off = view.rep_offset[u];
                    let (c_cold, ac, delta_cold): (f64, [f64; NQ], &[f64]) = if rep_off == u32::MAX
                    {
                        let c_cold = -(z_cold * scalar::sum_quad_exact::<NQ>(p_node));
                        let mut ac = [0.0_f64; NQ];
                        for q in 0..NQ {
                            ac[q] = (p_node[q] * z_cold) * rule.one_minus_u[q];
                        }
                        (c_cold, ac, &rule.neg_inv_one_minus_u)
                    } else {
                        let off = rep_off as usize;
                        let z_new = view.rep_cold_quad[off] * z_cold;
                        let cold_p_scale = &view.rep_cold_quad[off + 1..off + 1 + NQ];
                        let delta_cold = &view.rep_cold_quad[off + 1 + NQ..off + 1 + 2 * NQ];
                        let mut ac = [0.0_f64; NQ];
                        for q in 0..NQ {
                            ac[q] = (p_node[q] * z_new) * cold_p_scale[q];
                        }
                        let c_cold = scalar::contract_quad_exact::<NQ>(delta_cold, &ac);
                        (c_cold, ac, delta_cold)
                    };

                    let ok = BOUNDED
                        || (c_hot.is_finite()
                            && c_cold.is_finite()
                            && v_hot
                                .iter()
                                .zip(v_cold)
                                .all(|(&vh, &vc)| (c_hot * vh + c_cold * vc).is_finite()));
                    if ok {
                        let r0 = m_dir.trailing_zeros() as usize;
                        let b0 = &mut b_out_4[r0 * k_nq..(r0 + 1) * k_nq];
                        for q in 0..NQ {
                            lincomb2_k_avx2(
                                p_hot[q],
                                v_hot,
                                ac[q],
                                v_cold,
                                &mut b0[q * k_dim..(q + 1) * k_dim],
                                k_dim,
                            );
                        }
                        let phi0 = &mut phi_locals[r0][phi_base..phi_base + k_dim];
                        axpy_k_avx2(c_hot, v_hot, phi0, k_dim);
                        axpy_k_avx2(c_cold, v_cold, phi0, k_dim);
                        let mut mm = m_dir & !(1u8 << r0);
                        while mm != 0 {
                            let r = mm.trailing_zeros() as usize;
                            mm &= mm - 1;
                            b_out_4.copy_within(r0 * k_nq..(r0 + 1) * k_nq, r * k_nq);
                            let phi_r = &mut phi_locals[r][phi_base..phi_base + k_dim];
                            axpy_k_avx2(c_hot, v_hot, phi_r, k_dim);
                            axpy_k_avx2(c_cold, v_cold, phi_r, k_dim);
                        }
                        continue;
                    }
                    let mut mm = m_dir;
                    while mm != 0 {
                        let r = mm.trailing_zeros() as usize;
                        mm &= mm - 1;
                        if let Err(e) = scalar::oblivious_penultimate_fallback::<NQ>(
                            &p_hot,
                            delta_hot,
                            v_hot,
                            true,
                            &ac,
                            delta_cold,
                            v_cold,
                            k_dim,
                            &mut b_out_4[r * k_nq..(r + 1) * k_nq],
                            &mut phi_locals[r][phi_base..phi_base + k_dim],
                        ) {
                            *err_slot = Some(e);
                            return false;
                        }
                    }
                    continue;
                }

                let mut p_child = [0.0_f64; NQ];
                for q in 0..NQ {
                    p_child[q] = p_node[q] * p_mult[q];
                }
                if !eval_oblivious_vec_batch4_node::<NQ, BOUNDED>(
                    view,
                    k_dim,
                    num_internal,
                    dir_masks,
                    rule,
                    lvl + 1,
                    hot_u,
                    m_dir,
                    &p_child,
                    b_out_4,
                    b_next_aux_4,
                    feat_o,
                    phi_locals,
                    err_slot,
                ) {
                    return false;
                }
                let mut mm = m_dir;
                while mm != 0 {
                    let r = mm.trailing_zeros() as usize;
                    mm &= mm - 1;
                    let br = &b_out_4[r * k_nq..(r + 1) * k_nq];
                    let phi_r = &mut phi_locals[r][phi_base..phi_base + k_dim];
                    if BOUNDED {
                        vec_contract_quad_add_bounded(delta_hot, br, NQ, k_dim, phi_r);
                    } else if let Err(e) = vec_contract_quad_add(delta_hot, br, NQ, k_dim, phi_r) {
                        *err_slot = Some(e);
                        return false;
                    }
                }

                if cold_z_zero {
                    continue;
                }

                let cold_feat_o = feat_o & !(1u64 << lf_usize);
                let rep_off = view.rep_offset[u];
                let delta_cold: &[f64] = if rep_off == u32::MAX {
                    for q in 0..NQ {
                        p_child[q] = (p_node[q] * z_cold) * rule.one_minus_u[q];
                    }
                    &rule.neg_inv_one_minus_u
                } else {
                    let off = rep_off as usize;
                    let z_new = view.rep_cold_quad[off] * z_cold;
                    let cold_p_scale = &view.rep_cold_quad[off + 1..off + 1 + NQ];
                    for q in 0..NQ {
                        p_child[q] = (p_node[q] * z_new) * cold_p_scale[q];
                    }
                    &view.rep_cold_quad[off + 1 + NQ..off + 1 + 2 * NQ]
                };

                if !eval_oblivious_vec_batch4_node::<NQ, BOUNDED>(
                    view,
                    k_dim,
                    num_internal,
                    dir_masks,
                    rule,
                    lvl + 1,
                    cold_u,
                    m_dir,
                    &p_child,
                    b_second_4,
                    b_next_aux_4,
                    cold_feat_o,
                    phi_locals,
                    err_slot,
                ) {
                    return false;
                }
                let mut mm = m_dir;
                while mm != 0 {
                    let r = mm.trailing_zeros() as usize;
                    mm &= mm - 1;
                    let off = r * k_nq;
                    let bc = &b_second_4[off..off + k_nq];
                    let phi_r = &mut phi_locals[r][phi_base..phi_base + k_dim];
                    if BOUNDED {
                        vec_contract_quad_add_bounded(delta_cold, bc, NQ, k_dim, phi_r);
                    } else if let Err(e) = vec_contract_quad_add(delta_cold, bc, NQ, k_dim, phi_r) {
                        *err_slot = Some(e);
                        return false;
                    }
                    quad_add_in_place(&mut b_out_4[off..off + k_nq], bc);
                }
            }
            true
        }

        #[target_feature(enable = "avx2,fma")]
        pub(in crate::kernels::shap_simd) fn eval_oblivious_linear_vec_batch4(
            view: &ObliviousLinearSimdView<'_>,
            k_dim: usize,
            bounded_finite: bool,
            level_go_left_batch4: &[[bool; 16]; 4],
            b_scratch_batch4: &mut [f64],
            phi_locals: &mut [&mut [f64]; 4],
        ) -> Result<()> {
            let nq = oblivious_quadrature_order(view.depth);
            let num_internal = (1usize << view.depth) - 1;
            let stride4 = 4 * nq * k_dim;
            let (b_root_4, b_aux_4) = b_scratch_batch4.split_at_mut(stride4);
            let mut dir_masks = [0u8; 16];
            for (lvl, slot) in dir_masks.iter_mut().enumerate().take(view.depth) {
                let mut m = 0u8;
                for (r, row_dirs) in level_go_left_batch4.iter().enumerate() {
                    if row_dirs[lvl] {
                        m |= 1u8 << r;
                    }
                }
                *slot = m;
            }
            let mut err_slot = None;
            let ok = if bounded_finite {
                match nq {
                    1 => eval_oblivious_vec_batch4_node::<1, true>(
                        view,
                        k_dim,
                        num_internal,
                        &dir_masks,
                        &GL_SIMD_1,
                        0,
                        0,
                        0x0F,
                        &GL_SIMD_1.w,
                        b_root_4,
                        b_aux_4,
                        u64::MAX,
                        phi_locals,
                        &mut err_slot,
                    ),
                    2 => eval_oblivious_vec_batch4_node::<2, true>(
                        view,
                        k_dim,
                        num_internal,
                        &dir_masks,
                        &GL_SIMD_2,
                        0,
                        0,
                        0x0F,
                        &GL_SIMD_2.w,
                        b_root_4,
                        b_aux_4,
                        u64::MAX,
                        phi_locals,
                        &mut err_slot,
                    ),
                    4 => eval_oblivious_vec_batch4_node::<4, true>(
                        view,
                        k_dim,
                        num_internal,
                        &dir_masks,
                        &GL_SIMD_4,
                        0,
                        0,
                        0x0F,
                        &GL_SIMD_4.w,
                        b_root_4,
                        b_aux_4,
                        u64::MAX,
                        phi_locals,
                        &mut err_slot,
                    ),
                    _ => eval_oblivious_vec_batch4_node::<8, true>(
                        view,
                        k_dim,
                        num_internal,
                        &dir_masks,
                        &GL_SIMD_8,
                        0,
                        0,
                        0x0F,
                        &GL_SIMD_8.w,
                        b_root_4,
                        b_aux_4,
                        u64::MAX,
                        phi_locals,
                        &mut err_slot,
                    ),
                }
            } else {
                match nq {
                    1 => eval_oblivious_vec_batch4_node::<1, false>(
                        view,
                        k_dim,
                        num_internal,
                        &dir_masks,
                        &GL_SIMD_1,
                        0,
                        0,
                        0x0F,
                        &GL_SIMD_1.w,
                        b_root_4,
                        b_aux_4,
                        u64::MAX,
                        phi_locals,
                        &mut err_slot,
                    ),
                    2 => eval_oblivious_vec_batch4_node::<2, false>(
                        view,
                        k_dim,
                        num_internal,
                        &dir_masks,
                        &GL_SIMD_2,
                        0,
                        0,
                        0x0F,
                        &GL_SIMD_2.w,
                        b_root_4,
                        b_aux_4,
                        u64::MAX,
                        phi_locals,
                        &mut err_slot,
                    ),
                    4 => eval_oblivious_vec_batch4_node::<4, false>(
                        view,
                        k_dim,
                        num_internal,
                        &dir_masks,
                        &GL_SIMD_4,
                        0,
                        0,
                        0x0F,
                        &GL_SIMD_4.w,
                        b_root_4,
                        b_aux_4,
                        u64::MAX,
                        phi_locals,
                        &mut err_slot,
                    ),
                    _ => eval_oblivious_vec_batch4_node::<8, false>(
                        view,
                        k_dim,
                        num_internal,
                        &dir_masks,
                        &GL_SIMD_8,
                        0,
                        0,
                        0x0F,
                        &GL_SIMD_8.w,
                        b_root_4,
                        b_aux_4,
                        u64::MAX,
                        phi_locals,
                        &mut err_slot,
                    ),
                }
            };
            if ok {
                Ok(())
            } else {
                Err(err_slot.unwrap_or(ArborError::InvalidData {
                    context: "eval_oblivious_linear_vec_batch4_simd",
                    reason: "internal error: missing failure payload".to_string(),
                }))
            }
        }

        // --- (b2) AVX2 Harley-Seal / Muła `pshufb` Interventional Bitmask Popcnt (`0`-ULP) ---

        #[inline]
        #[target_feature(enable = "avx2,fma")]
        fn popcnt_u64x4_avx2(v: __m256i) -> __m256d {
            let lut = _mm256_setr_epi8(
                0, 1, 1, 2, 1, 2, 2, 3, 1, 2, 2, 3, 2, 3, 3, 4, 0, 1, 1, 2, 1, 2, 2, 3, 1, 2, 2, 3,
                2, 3, 3, 4,
            );
            let mask_lo = _mm256_set1_epi8(0x0F);
            let zero = _mm256_setzero_si256();
            let lo = _mm256_and_si256(v, mask_lo);
            let hi = _mm256_and_si256(_mm256_srli_epi16::<4>(v), mask_lo);
            let pop_bytes =
                _mm256_add_epi8(_mm256_shuffle_epi8(lut, lo), _mm256_shuffle_epi8(lut, hi));
            let pop_u64 = _mm256_sad_epu8(pop_bytes, zero);
            let perm_idx = _mm256_setr_epi32(0, 2, 4, 6, 0, 0, 0, 0);
            let packed = _mm256_permutevar8x32_epi32(pop_u64, perm_idx);
            _mm256_cvtepi32_pd(_mm256_castsi256_si128(packed))
        }

        #[allow(clippy::too_many_arguments)]
        #[target_feature(enable = "avx2,fma")]
        pub(in crate::kernels::shap_simd) fn interventional_leaf_bitmask_weights(
            alive_mask: u64,
            r: usize,
            pos_masks: &[u64],
            neg_beta_weights: &[f64],
            pos_beta_weights: &[f64],
            cnt_scratch: &mut [u64],
            nz_cnt_scratch: &mut [u64],
            nz_wpos_scratch: &mut [f64],
            pos_sums_out: &mut [f64],
        ) -> f64 {
            if r == 0 {
                return scalar::interventional_leaf_bitmask_weights(
                    alive_mask,
                    0,
                    pos_masks,
                    neg_beta_weights,
                    pos_beta_weights,
                    cnt_scratch,
                    nz_cnt_scratch,
                    nz_wpos_scratch,
                    pos_sums_out,
                );
            }

            // Step 1: Bit-sliced DP `cnt_scratch[0..=r]` with 4-wide YMM downward blocks.
            cnt_scratch[0] = alive_mask;
            for (i, &pi) in pos_masks.iter().enumerate().take(r) {
                let not_pi = !pi;
                cnt_scratch[i + 1] = cnt_scratch[i] & pi;
                let mut c = i;
                if c >= 4 {
                    let v_pi = _mm256_set1_epi64x(pi as i64);
                    while c >= 4 {
                        let base = c - 3;
                        let v_cur = load_u64x4(cnt_scratch, base);
                        let v_prev = load_u64x4(cnt_scratch, base - 1);
                        let v_res = _mm256_or_si256(
                            _mm256_andnot_si256(v_pi, v_cur),
                            _mm256_and_si256(v_pi, v_prev),
                        );
                        store_u64x4(cnt_scratch, base, v_res);
                        c -= 4;
                    }
                }
                while c >= 1 {
                    cnt_scratch[c] = (cnt_scratch[c] & not_pi) | (cnt_scratch[c - 1] & pi);
                    c -= 1;
                }
                cnt_scratch[0] &= not_pi;
            }

            // Step 2: Popcount `cnt_scratch[0..=r]` for exact left-to-right `neg_sum` & compaction.
            let mut neg_sum = 0.0_f64;
            if !neg_beta_weights.is_empty() {
                let total = r + 1;
                let mut c = 0usize;
                let mut tmp = [0.0_f64; 4];
                while c + 4 <= total {
                    let v_kf = popcnt_u64x4_avx2(load_u64x4(cnt_scratch, c));
                    store_f64x4(&mut tmp, 0, v_kf);
                    for lane in 0..4 {
                        if tmp[lane] > 0.0 {
                            neg_sum += tmp[lane] * neg_beta_weights[c + lane];
                        }
                    }
                    c += 4;
                }
                while c < total {
                    let k = cnt_scratch[c].count_ones();
                    if k > 0 {
                        neg_sum += (k as f64) * neg_beta_weights[c];
                    }
                    c += 1;
                }
            }

            let mut nz_len = 0usize;
            for (c, &mask_c) in cnt_scratch.iter().enumerate().take(r + 1).skip(1) {
                if mask_c != 0 {
                    nz_cnt_scratch[nz_len] = mask_c;
                    nz_wpos_scratch[nz_len] = pos_beta_weights[c - 1];
                    nz_len += 1;
                }
            }

            if nz_len == 0 {
                pos_sums_out[..r].fill(0.0);
                return neg_sum;
            }

            // Step 3: 4-feature-parallel non-FMA `pos_sums_out[0..r]` (`0`-ULP vs Scalar).
            let mut i = 0usize;
            while i + 4 <= r {
                let v_pi = load_u64x4(pos_masks, i);
                let mut pos_acc = _mm256_setzero_pd();
                for j in 0..nz_len {
                    let v_and =
                        _mm256_and_si256(v_pi, _mm256_set1_epi64x(nz_cnt_scratch[j] as i64));
                    let v_kf = popcnt_u64x4_avx2(v_and);
                    pos_acc = _mm256_add_pd(
                        pos_acc,
                        _mm256_mul_pd(v_kf, _mm256_set1_pd(nz_wpos_scratch[j])),
                    );
                }
                store_f64x4(pos_sums_out, i, pos_acc);
                i += 4;
            }
            while i < r {
                let pi = pos_masks[i];
                let mut pos_sum = 0.0_f64;
                for j in 0..nz_len {
                    let k = (nz_cnt_scratch[j] & pi).count_ones();
                    pos_sum += (k as f64) * nz_wpos_scratch[j];
                }
                pos_sums_out[i] = pos_sum;
                i += 1;
            }
            neg_sum
        }

        // --- (c) PathDependent Polynomial & Multi-Feature Leaf Kernels ---

        #[target_feature(enable = "avx2,fma")]
        pub(in crate::kernels::shap_simd) fn poly_extend_hot(
            c_in: &[f64],
            m: usize,
            z_e: f64,
            c_out: &mut [f64],
        ) {
            c_out[0] = z_e * c_in[0];
            let zv4 = _mm256_set1_pd(z_e);
            let mut i = 1usize;
            while i + 4 <= m + 1 {
                let r = _mm256_fmadd_pd(zv4, load_f64x4(c_in, i), load_f64x4(c_in, i - 1));
                store_f64x4(c_out, i, r);
                i += 4;
            }
            if i + 2 <= m + 1 {
                let zv2 = _mm_set1_pd(z_e);
                let r = _mm_fmadd_pd(zv2, load_f64x2(c_in, i), load_f64x2(c_in, i - 1));
                store_f64x2(c_out, i, r);
                i += 2;
            }
            while i <= m {
                c_out[i] = z_e.mul_add(c_in[i], c_in[i - 1]);
                i += 1;
            }
            c_out[m + 1] = c_in[m];
        }

        #[target_feature(enable = "avx2,fma")]
        pub(in crate::kernels::shap_simd) fn poly_extend_cold(
            c_in: &[f64],
            m: usize,
            z_e: f64,
            c_out: &mut [f64],
        ) {
            quad_scale_into(&mut c_out[..=m], z_e, &c_in[..=m]);
            c_out[m + 1] = 0.0;
        }

        #[target_feature(enable = "avx2,fma")]
        pub(in crate::kernels::shap_simd) fn poly_unwind_single(
            c_in: &[f64],
            m: usize,
            z_old: f64,
            q_out: &mut [f64],
        ) {
            if m == 0 {
                return;
            }
            let mut q = c_in[m];
            q_out[m - 1] = q;
            for i in (0..m - 1).rev() {
                q = (-z_old).mul_add(q, c_in[i + 1]);
                q_out[i] = q;
            }
        }

        #[allow(clippy::too_many_arguments)]
        #[target_feature(enable = "avx2,fma")]
        pub(in crate::kernels::shap_simd) fn fused_leaf_weights(
            w_next: &[f64],
            coeffs: &[f64],
            m: usize,
            a: f64,
            b: f64,
            need_shift: bool,
            w_eff_out: &mut [f64],
        ) -> (f64, f64) {
            let av = _mm256_set1_pd(a);
            let bv = _mm256_set1_pd(b);
            let mut acc_u = _mm256_setzero_pd();
            let mut acc_s = _mm256_setzero_pd();
            let mut i = 0usize;
            if need_shift {
                while i + 4 <= m {
                    let w0 = load_f64x4(w_next, i);
                    let w1 = load_f64x4(w_next, i + 1);
                    let cv = load_f64x4(coeffs, i);
                    store_f64x4(w_eff_out, i, _mm256_fmadd_pd(bv, w1, _mm256_mul_pd(av, w0)));
                    acc_u = _mm256_fmadd_pd(w0, cv, acc_u);
                    acc_s = _mm256_fmadd_pd(w1, cv, acc_s);
                    i += 4;
                }
            } else {
                while i + 4 <= m {
                    let w0 = load_f64x4(w_next, i);
                    let w1 = load_f64x4(w_next, i + 1);
                    let cv = load_f64x4(coeffs, i);
                    store_f64x4(w_eff_out, i, _mm256_fmadd_pd(bv, w1, _mm256_mul_pd(av, w0)));
                    acc_u = _mm256_fmadd_pd(w0, cv, acc_u);
                    i += 4;
                }
            }
            let mut d_u = hsum4_exact(acc_u);
            let mut d_shift = if need_shift { hsum4_exact(acc_s) } else { 0.0 };
            while i < m {
                let w0 = w_next[i];
                let w1 = w_next[i + 1];
                let ci = coeffs[i];
                w_eff_out[i] = b.mul_add(w1, a * w0);
                d_u = w0.mul_add(ci, d_u);
                if need_shift {
                    d_shift = w1.mul_add(ci, d_shift);
                }
                i += 1;
            }
            d_u = w_next[m].mul_add(coeffs[m], d_u);
            (d_u, d_shift)
        }

        #[allow(clippy::too_many_arguments)]
        #[target_feature(enable = "avx2,fma")]
        pub(in crate::kernels::shap_simd) fn accumulate_unwound_leaf_scalar(
            m: usize,
            hot_mask: u64,
            s_cold: f64,
            scale: f64,
            path_feat: &[u32],
            path_z: &[f64],
            w_vec: &[f64],
            coeffs: &[f64],
            phi: &mut [f64],
        ) {
            if m == 0 {
                return;
            }
            let all_mask = if m == 64 { u64::MAX } else { (1u64 << m) - 1 };
            let mut cmask = (!hot_mask) & all_mask;
            while cmask != 0 {
                let k = cmask.trailing_zeros() as usize;
                phi[path_feat[k] as usize] += s_cold;
                cmask &= cmask - 1;
            }

            let mut hmask = hot_mask & all_mask;
            if hmask == 0 {
                return;
            }
            let mut slots = [0u8; 64];
            let mut h_cnt = 0usize;
            while hmask != 0 {
                slots[h_cnt] = hmask.trailing_zeros() as u8;
                h_cnt += 1;
                hmask &= hmask - 1;
            }

            let c_m = coeffs[m];
            let w_last = w_vec[m - 1];
            let c_inner = &coeffs[1..m];
            let w_inner = &w_vec[..m - 1];
            let mut pos = 0usize;

            let one4 = _mm256_set1_pd(1.0);
            let scale4 = _mm256_set1_pd(scale);
            let cm4 = _mm256_set1_pd(c_m);
            let a_init4 = _mm256_set1_pd(w_last * c_m);

            while pos + 4 <= h_cnt {
                let s0 = usize::from(slots[pos]);
                let s1 = usize::from(slots[pos + 1]);
                let s2 = usize::from(slots[pos + 2]);
                let s3 = usize::from(slots[pos + 3]);
                let z_vec = _mm256_set_pd(path_z[s3], path_z[s2], path_z[s1], path_z[s0]);
                let mut q_vec = cm4;
                let mut acc_vec = a_init4;
                for (&ci1, &wi) in c_inner.iter().zip(w_inner).rev() {
                    q_vec = _mm256_fnmadd_pd(z_vec, q_vec, _mm256_set1_pd(ci1));
                    acc_vec = _mm256_fmadd_pd(_mm256_set1_pd(wi), q_vec, acc_vec);
                }
                let res = _mm256_mul_pd(_mm256_mul_pd(scale4, _mm256_sub_pd(one4, z_vec)), acc_vec);
                let mut tmp = [0.0_f64; 4];
                store_f64x4(&mut tmp, 0, res);
                phi[path_feat[s0] as usize] += tmp[0];
                phi[path_feat[s1] as usize] += tmp[1];
                phi[path_feat[s2] as usize] += tmp[2];
                phi[path_feat[s3] as usize] += tmp[3];
                pos += 4;
            }

            if pos + 2 <= h_cnt {
                let s0 = usize::from(slots[pos]);
                let s1 = usize::from(slots[pos + 1]);
                let z_vec = _mm_set_pd(path_z[s1], path_z[s0]);
                let mut q_vec = _mm_set1_pd(c_m);
                let mut acc_vec = _mm_set1_pd(w_last * c_m);
                for (&ci1, &wi) in c_inner.iter().zip(w_inner).rev() {
                    q_vec = _mm_fnmadd_pd(z_vec, q_vec, _mm_set1_pd(ci1));
                    acc_vec = _mm_fmadd_pd(_mm_set1_pd(wi), q_vec, acc_vec);
                }
                let res = _mm_mul_pd(
                    _mm_mul_pd(_mm_set1_pd(scale), _mm_sub_pd(_mm_set1_pd(1.0), z_vec)),
                    acc_vec,
                );
                let mut tmp = [0.0_f64; 2];
                store_f64x2(&mut tmp, 0, res);
                phi[path_feat[s0] as usize] += tmp[0];
                phi[path_feat[s1] as usize] += tmp[1];
                pos += 2;
            }

            if pos < h_cnt {
                let s0 = usize::from(slots[pos]);
                let z0 = path_z[s0];
                let mut q0 = c_m;
                let mut a0 = w_last * c_m;
                for (&ci1, &wi) in c_inner.iter().zip(w_inner).rev() {
                    q0 = (-z0).mul_add(q0, ci1);
                    a0 = wi.mul_add(q0, a0);
                }
                phi[path_feat[s0] as usize] += scale * (1.0 - z0) * a0;
            }
        }

        #[allow(clippy::too_many_arguments)]
        #[target_feature(enable = "avx2,fma")]
        pub(in crate::kernels::shap_simd) fn accumulate_unwound_leaf_vec(
            m: usize,
            hot_mask: u64,
            u_cold: f64,
            path_lf: &[u32],
            path_z: &[f64],
            w_vec: &[f64],
            coeffs: &[f64],
            v_leaf: &[f64],
            k_dim: usize,
            phi_local: &mut [f64],
        ) {
            if m == 0 || k_dim == 0 {
                return;
            }
            let all_mask = if m == 64 { u64::MAX } else { (1u64 << m) - 1 };
            let mut cmask = (!hot_mask) & all_mask;
            while cmask != 0 {
                let slot = cmask.trailing_zeros() as usize;
                cmask &= cmask - 1;
                let base = (path_lf[slot] as usize) * k_dim;
                axpy_k_avx2(u_cold, v_leaf, &mut phi_local[base..base + k_dim], k_dim);
            }

            let mut hmask = hot_mask & all_mask;
            if hmask == 0 {
                return;
            }
            let mut slots = [0u8; 64];
            let mut h_cnt = 0usize;
            while hmask != 0 {
                slots[h_cnt] = hmask.trailing_zeros() as u8;
                h_cnt += 1;
                hmask &= hmask - 1;
            }

            let c_m = coeffs[m];
            let w_last = w_vec[m - 1];
            let c_inner = &coeffs[1..m];
            let w_inner = &w_vec[..m - 1];
            let mut pos = 0usize;

            let one4 = _mm256_set1_pd(1.0);
            let cm4 = _mm256_set1_pd(c_m);
            let a_init4 = _mm256_set1_pd(w_last * c_m);

            while pos + 4 <= h_cnt {
                let s0 = usize::from(slots[pos]);
                let s1 = usize::from(slots[pos + 1]);
                let s2 = usize::from(slots[pos + 2]);
                let s3 = usize::from(slots[pos + 3]);
                let z_vec = _mm256_set_pd(path_z[s3], path_z[s2], path_z[s1], path_z[s0]);
                let mut q_vec = cm4;
                let mut acc_vec = a_init4;
                for (&ci1, &wi) in c_inner.iter().zip(w_inner).rev() {
                    q_vec = _mm256_fnmadd_pd(z_vec, q_vec, _mm256_set1_pd(ci1));
                    acc_vec = _mm256_fmadd_pd(_mm256_set1_pd(wi), q_vec, acc_vec);
                }
                let u_vec = _mm256_mul_pd(_mm256_sub_pd(one4, z_vec), acc_vec);
                let mut u_arr = [0.0_f64; 4];
                store_f64x4(&mut u_arr, 0, u_vec);
                for (lane, &slot_idx) in [s0, s1, s2, s3].iter().enumerate() {
                    let base = (path_lf[slot_idx] as usize) * k_dim;
                    axpy_k_avx2(
                        u_arr[lane],
                        v_leaf,
                        &mut phi_local[base..base + k_dim],
                        k_dim,
                    );
                }
                pos += 4;
            }

            while pos < h_cnt {
                let s0 = usize::from(slots[pos]);
                let z0 = path_z[s0];
                let mut q0 = c_m;
                let mut a0 = w_last * c_m;
                for (&ci1, &wi) in c_inner.iter().zip(w_inner).rev() {
                    q0 = (-z0).mul_add(q0, ci1);
                    a0 = wi.mul_add(q0, a0);
                }
                let base = (path_lf[s0] as usize) * k_dim;
                axpy_k_avx2(
                    (1.0 - z0) * a0,
                    v_leaf,
                    &mut phi_local[base..base + k_dim],
                    k_dim,
                );
                pos += 1;
            }
        }

        // --- (d) Pairwise Interactions & 4x4 Tile-Transpose Symmetrization ---

        #[allow(clippy::too_many_arguments)]
        #[target_feature(enable = "avx2,fma")]
        pub(in crate::kernels::shap_simd) fn inter_propagate_ancestors(
            anc_gf: &[usize],
            anc_delta: &[f64],
            anc_len: usize,
            d_b: &[f64],
            nq: usize,
            gf: usize,
            p: usize,
            out_k: &mut [f64],
        ) -> bool {
            match nq {
                4 => {
                    let db = load_f64x4(d_b, 0);
                    let mut i = 0usize;
                    while i + 4 <= anc_len {
                        let p0 = _mm256_mul_pd(load_f64x4(anc_delta, i * 4), db);
                        let p1 = _mm256_mul_pd(load_f64x4(anc_delta, (i + 1) * 4), db);
                        let p2 = _mm256_mul_pd(load_f64x4(anc_delta, (i + 2) * 4), db);
                        let p3 = _mm256_mul_pd(load_f64x4(anc_delta, (i + 3) * 4), db);
                        let dots = hsum4_batch4_exact(p0, p1, p2, p3);
                        for (lane, &v_dot) in dots.iter().enumerate() {
                            if !v_dot.is_finite() {
                                return false;
                            }
                            let gi = anc_gf[i + lane];
                            out_k[gi * p + gf] += v_dot;
                            out_k[gf * p + gi] += v_dot;
                        }
                        i += 4;
                    }
                    while i < anc_len {
                        let v_dot = hsum4_exact(_mm256_mul_pd(load_f64x4(anc_delta, i * 4), db));
                        if !v_dot.is_finite() {
                            return false;
                        }
                        let gi = anc_gf[i];
                        out_k[gi * p + gf] += v_dot;
                        out_k[gf * p + gi] += v_dot;
                        i += 1;
                    }
                    true
                }
                8 => {
                    let db_lo = load_f64x4(d_b, 0);
                    let db_hi = load_f64x4(d_b, 4);
                    let mut i = 0usize;
                    while i + 4 <= anc_len {
                        let q0 = _mm256_add_pd(
                            _mm256_mul_pd(load_f64x4(anc_delta, i * 8), db_lo),
                            _mm256_mul_pd(load_f64x4(anc_delta, i * 8 + 4), db_hi),
                        );
                        let q1 = _mm256_add_pd(
                            _mm256_mul_pd(load_f64x4(anc_delta, (i + 1) * 8), db_lo),
                            _mm256_mul_pd(load_f64x4(anc_delta, (i + 1) * 8 + 4), db_hi),
                        );
                        let q2 = _mm256_add_pd(
                            _mm256_mul_pd(load_f64x4(anc_delta, (i + 2) * 8), db_lo),
                            _mm256_mul_pd(load_f64x4(anc_delta, (i + 2) * 8 + 4), db_hi),
                        );
                        let q3 = _mm256_add_pd(
                            _mm256_mul_pd(load_f64x4(anc_delta, (i + 3) * 8), db_lo),
                            _mm256_mul_pd(load_f64x4(anc_delta, (i + 3) * 8 + 4), db_hi),
                        );
                        let dots = hsum4_batch4_exact(q0, q1, q2, q3);
                        for (lane, &v_dot) in dots.iter().enumerate() {
                            if !v_dot.is_finite() {
                                return false;
                            }
                            let gi = anc_gf[i + lane];
                            out_k[gi * p + gf] += v_dot;
                            out_k[gf * p + gi] += v_dot;
                        }
                        i += 4;
                    }
                    while i < anc_len {
                        let q0 = _mm256_add_pd(
                            _mm256_mul_pd(load_f64x4(anc_delta, i * 8), db_lo),
                            _mm256_mul_pd(load_f64x4(anc_delta, i * 8 + 4), db_hi),
                        );
                        let v_dot = hsum4_exact(q0);
                        if !v_dot.is_finite() {
                            return false;
                        }
                        let gi = anc_gf[i];
                        out_k[gi * p + gf] += v_dot;
                        out_k[gf * p + gi] += v_dot;
                        i += 1;
                    }
                    true
                }
                2 => {
                    let db = load_f64x2(d_b, 0);
                    let mut i = 0usize;
                    while i + 2 <= anc_len {
                        let p0 = _mm_mul_pd(load_f64x2(anc_delta, i * 2), db);
                        let p1 = _mm_mul_pd(load_f64x2(anc_delta, (i + 1) * 2), db);
                        let h = _mm_hadd_pd(p0, p1);
                        let mut dots = [0.0_f64; 2];
                        store_f64x2(&mut dots, 0, h);
                        for (lane, &v_dot) in dots.iter().enumerate() {
                            if !v_dot.is_finite() {
                                return false;
                            }
                            let gi = anc_gf[i + lane];
                            out_k[gi * p + gf] += v_dot;
                            out_k[gf * p + gi] += v_dot;
                        }
                        i += 2;
                    }
                    if i < anc_len {
                        let v_dot = hsum2_exact(_mm_mul_pd(load_f64x2(anc_delta, i * 2), db));
                        if !v_dot.is_finite() {
                            return false;
                        }
                        let gi = anc_gf[i];
                        out_k[gi * p + gf] += v_dot;
                        out_k[gf * p + gi] += v_dot;
                    }
                    true
                }
                _ => {
                    for i in 0..anc_len {
                        let delta = &anc_delta[i * nq..(i + 1) * nq];
                        let mut acc = _mm256_setzero_pd();
                        let mut q = 0usize;
                        while q + 4 <= nq {
                            acc = _mm256_add_pd(
                                acc,
                                _mm256_mul_pd(load_f64x4(delta, q), load_f64x4(d_b, q)),
                            );
                            q += 4;
                        }
                        let mut v_dot = hsum4_exact(acc);
                        while q < nq {
                            v_dot += delta[q] * d_b[q];
                            q += 1;
                        }
                        if !v_dot.is_finite() {
                            return false;
                        }
                        let gi = anc_gf[i];
                        out_k[gi * p + gf] += v_dot;
                        out_k[gf * p + gi] += v_dot;
                    }
                    true
                }
            }
        }

        // Single-entry pre-flattened Step-1 + Step-2 interactions walk for `NQ in {2, 4, 8}`.
        struct HotInterStateAvx2<'a, const NQ: usize> {
            nodes: &'a [LinearSimdNode<NQ>],
            rep_cold_quad: &'a [f64],
            rule: &'a FixedGlSimdRule<NQ>,
            x_local: &'a [f64],
            p: usize,
            self_nested_mask: u64,
            anc_gf: [usize; HOT_INTER_MAX_ANC],
            anc_delta: [[f64; NQ]; HOT_INTER_MAX_ANC],
            main_k: &'a mut [f64],
            out_k: &'a mut [f64],
            hot_dir_cache: &'a mut [u8],
            feat_o_cache: &'a mut [u64],
            p_cache: &'a mut [f64],
        }

        #[inline]
        #[target_feature(enable = "avx2,fma")]
        fn propagate_anc_nq4_avx2<const NQ: usize>(
            anc_gf: &[usize],
            anc_delta: &[[f64; NQ]],
            anc_len: usize,
            db: __m256d,
            gf: usize,
            p: usize,
            out_k: &mut [f64],
        ) {
            let mut i = 0usize;
            while i + 4 <= anc_len {
                let p0 = _mm256_mul_pd(load_f64x4(&anc_delta[i], 0), db);
                let p1 = _mm256_mul_pd(load_f64x4(&anc_delta[i + 1], 0), db);
                let p2 = _mm256_mul_pd(load_f64x4(&anc_delta[i + 2], 0), db);
                let p3 = _mm256_mul_pd(load_f64x4(&anc_delta[i + 3], 0), db);
                let dots = hsum4_batch4_exact(p0, p1, p2, p3);
                for (lane, &v_dot) in dots.iter().enumerate() {
                    let gi = anc_gf[i + lane];
                    out_k[gi * p + gf] += v_dot;
                    out_k[gf * p + gi] += v_dot;
                }
                i += 4;
            }
            while i < anc_len {
                let v_dot = hsum4_exact(_mm256_mul_pd(load_f64x4(&anc_delta[i], 0), db));
                let gi = anc_gf[i];
                out_k[gi * p + gf] += v_dot;
                out_k[gf * p + gi] += v_dot;
                i += 1;
            }
        }

        #[inline]
        #[target_feature(enable = "avx2,fma")]
        fn propagate_anc_nq8_avx2<const NQ: usize>(
            anc_gf: &[usize],
            anc_delta: &[[f64; NQ]],
            anc_len: usize,
            db: Q8,
            gf: usize,
            p: usize,
            out_k: &mut [f64],
        ) {
            let mut i = 0usize;
            while i + 4 <= anc_len {
                let q0 = _mm256_add_pd(
                    _mm256_mul_pd(load_f64x4(&anc_delta[i], 0), db.0),
                    _mm256_mul_pd(load_f64x4(&anc_delta[i], 4), db.1),
                );
                let q1 = _mm256_add_pd(
                    _mm256_mul_pd(load_f64x4(&anc_delta[i + 1], 0), db.0),
                    _mm256_mul_pd(load_f64x4(&anc_delta[i + 1], 4), db.1),
                );
                let q2 = _mm256_add_pd(
                    _mm256_mul_pd(load_f64x4(&anc_delta[i + 2], 0), db.0),
                    _mm256_mul_pd(load_f64x4(&anc_delta[i + 2], 4), db.1),
                );
                let q3 = _mm256_add_pd(
                    _mm256_mul_pd(load_f64x4(&anc_delta[i + 3], 0), db.0),
                    _mm256_mul_pd(load_f64x4(&anc_delta[i + 3], 4), db.1),
                );
                let dots = hsum4_batch4_exact(q0, q1, q2, q3);
                for (lane, &v_dot) in dots.iter().enumerate() {
                    let gi = anc_gf[i + lane];
                    out_k[gi * p + gf] += v_dot;
                    out_k[gf * p + gi] += v_dot;
                }
                i += 4;
            }
            while i < anc_len {
                let q0 = _mm256_add_pd(
                    _mm256_mul_pd(load_f64x4(&anc_delta[i], 0), db.0),
                    _mm256_mul_pd(load_f64x4(&anc_delta[i], 4), db.1),
                );
                let v_dot = hsum4_exact(q0);
                let gi = anc_gf[i];
                out_k[gi * p + gf] += v_dot;
                out_k[gf * p + gi] += v_dot;
                i += 1;
            }
        }

        #[allow(clippy::too_many_arguments)]
        #[target_feature(enable = "avx2,fma")]
        fn eval_inter_nq4_cold<const NQ: usize>(
            st: &mut HotInterStateAvx2<'_, NQ>,
            child_id: u32,
            leaf_val: f64,
            z_e: f64,
            z_zero: bool,
            feat_o: u64,
            p_parent: __m256d,
            anc_len: usize,
        ) -> (__m256d, __m256d) {
            if z_zero {
                let z = _mm256_setzero_pd();
                return (z, z);
            }
            if child_id == u32::MAX {
                let vz = _mm256_set1_pd(leaf_val * z_e);
                (_mm256_mul_pd(p_parent, vz), vz)
            } else {
                let zv = _mm256_set1_pd(z_e);
                let (b, h) = eval_inter_nq4::<NQ, true>(
                    st,
                    child_id as usize,
                    feat_o,
                    _mm256_mul_pd(p_parent, zv),
                    anc_len,
                );
                (b, _mm256_mul_pd(zv, h))
            }
        }

        #[target_feature(enable = "avx2,fma")]
        fn eval_inter_nq4<const NQ: usize, const HAS_REP: bool>(
            st: &mut HotInterStateAvx2<'_, NQ>,
            id: usize,
            feat_o: u64,
            p_node: __m256d,
            anc_len: usize,
        ) -> (__m256d, __m256d) {
            let n = &st.nodes[id];
            let lf = usize::from(n.local_feat);
            let val = st.x_local[lf];
            let hot_dir = usize::from(!n.eval_goes_left(val));
            let cold_dir = hot_dir ^ 1;

            if HAS_REP {
                st.hot_dir_cache[id] = hot_dir as u8;
                st.feat_o_cache[id] = feat_o;
                if ((feat_o >> lf) & 1) == 0 {
                    let (bl, mhl) = eval_inter_nq4_cold::<NQ>(
                        st,
                        n.child[0],
                        n.leaf_val[0],
                        n.r_child[0],
                        (n.flags & LIN_SIMD_FLAG_LEFT_Z_ZERO) != 0,
                        feat_o,
                        p_node,
                        anc_len,
                    );
                    let (br, mhr) = eval_inter_nq4_cold::<NQ>(
                        st,
                        n.child[1],
                        n.leaf_val[1],
                        n.r_child[1],
                        (n.flags & LIN_SIMD_FLAG_RIGHT_Z_ZERO) != 0,
                        feat_o,
                        p_node,
                        anc_len,
                    );
                    return (_mm256_add_pd(bl, br), _mm256_add_pd(mhl, mhr));
                }
            }

            let hot_child = n.child[hot_dir];
            let cold_child = n.child[cold_dir];
            let hot_pm = load_f64x4(&n.hot_p_mult[hot_dir], 0);
            let hot_d = load_f64x4(&n.hot_delta[hot_dir], 0);
            let z_cold = n.r_child[cold_dir];
            let cold_z_zero = ((n.flags >> (2 + cold_dir)) & 1) != 0;
            let push_anc = !HAS_REP || ((st.self_nested_mask >> lf) & 1) == 0;
            let gf = n.feature as usize;
            let omu = load_f64x4(&st.rule.one_minus_u, 0);

            if HAS_REP && !push_anc {
                store_f64x4(st.p_cache, id * 4, p_node);
            }

            if (!HAS_REP || n.rep_offset == u32::MAX) && (hot_child & cold_child) == u32::MAX {
                let hv = _mm256_set1_pd(n.leaf_val[hot_dir]);
                let mut b_out = _mm256_mul_pd(_mm256_mul_pd(p_node, hot_pm), hv);
                let mut h_out = _mm256_mul_pd(hot_pm, hv);
                let mut phi_delta = hsum4_exact(_mm256_mul_pd(hot_d, b_out));
                if !cold_z_zero {
                    let cold_val = n.leaf_val[cold_dir];
                    let vz = _mm256_set1_pd(cold_val * z_cold);
                    let pvz = _mm256_mul_pd(p_node, vz);
                    b_out = _mm256_add_pd(b_out, _mm256_mul_pd(pvz, omu));
                    h_out = _mm256_add_pd(h_out, _mm256_mul_pd(vz, omu));
                    phi_delta -= hsum4_exact(pvz);
                    st.main_k[gf] += phi_delta;
                    if push_anc && anc_len > 0 {
                        let s = _mm256_set1_pd(0.5 * z_cold * (n.leaf_val[hot_dir] - cold_val));
                        let db = _mm256_mul_pd(p_node, s);
                        propagate_anc_nq4_avx2(
                            &st.anc_gf,
                            &st.anc_delta,
                            anc_len,
                            db,
                            gf,
                            st.p,
                            st.out_k,
                        );
                    }
                } else {
                    st.main_k[gf] += phi_delta;
                }
                return (b_out, h_out);
            }

            let (mut b_out, mut h_out, h_hot) = if hot_child == u32::MAX {
                let v = _mm256_set1_pd(n.leaf_val[hot_dir]);
                (
                    _mm256_mul_pd(_mm256_mul_pd(p_node, hot_pm), v),
                    _mm256_mul_pd(hot_pm, v),
                    v,
                )
            } else {
                let p_child = _mm256_mul_pd(p_node, hot_pm);
                let next_anc = if push_anc {
                    st.anc_gf[anc_len] = gf;
                    store_f64x4(&mut st.anc_delta[anc_len], 0, hot_d);
                    anc_len + 1
                } else {
                    anc_len
                };
                let (b, hh) = eval_inter_nq4::<NQ, HAS_REP>(
                    st,
                    hot_child as usize,
                    feat_o,
                    p_child,
                    next_anc,
                );
                (b, _mm256_mul_pd(hot_pm, hh), hh)
            };
            let mut phi_delta = hsum4_exact(_mm256_mul_pd(hot_d, b_out));

            if cold_z_zero {
                st.main_k[gf] += phi_delta;
                return (b_out, h_out);
            }

            let cold_feat_o = if HAS_REP {
                feat_o & !(1u64 << lf)
            } else {
                feat_o
            };

            let h_cold = if !HAS_REP || n.rep_offset == u32::MAX {
                if cold_child == u32::MAX {
                    let v = _mm256_set1_pd(n.leaf_val[cold_dir]);
                    let vz = _mm256_set1_pd(n.leaf_val[cold_dir] * z_cold);
                    let pvz = _mm256_mul_pd(p_node, vz);
                    b_out = _mm256_add_pd(b_out, _mm256_mul_pd(pvz, omu));
                    h_out = _mm256_add_pd(h_out, _mm256_mul_pd(vz, omu));
                    phi_delta -= hsum4_exact(pvz);
                    v
                } else {
                    let mc = _mm256_mul_pd(_mm256_set1_pd(z_cold), omu);
                    let p_child = _mm256_mul_pd(p_node, mc);
                    let neg_inv = load_f64x4(&st.rule.neg_inv_one_minus_u, 0);
                    let next_anc = if push_anc {
                        st.anc_gf[anc_len] = gf;
                        store_f64x4(&mut st.anc_delta[anc_len], 0, neg_inv);
                        anc_len + 1
                    } else {
                        anc_len
                    };
                    let (b_cold, hc) = eval_inter_nq4::<NQ, HAS_REP>(
                        st,
                        cold_child as usize,
                        cold_feat_o,
                        p_child,
                        next_anc,
                    );
                    phi_delta += hsum4_exact(_mm256_mul_pd(neg_inv, b_cold));
                    b_out = _mm256_add_pd(b_out, b_cold);
                    h_out = _mm256_add_pd(h_out, _mm256_mul_pd(mc, hc));
                    hc
                }
            } else {
                let off = n.rep_offset as usize;
                let z_new = st.rep_cold_quad[off] * z_cold;
                let cps = load_f64x4(st.rep_cold_quad, off + 1);
                let dc = load_f64x4(st.rep_cold_quad, off + 1 + NQ);
                let (b_cold, hc) = if cold_child == u32::MAX {
                    let v = _mm256_set1_pd(n.leaf_val[cold_dir]);
                    let vz_new = _mm256_set1_pd(z_new * n.leaf_val[cold_dir]);
                    let bc = _mm256_mul_pd(_mm256_mul_pd(p_node, vz_new), cps);
                    h_out = _mm256_add_pd(h_out, _mm256_mul_pd(vz_new, cps));
                    (bc, v)
                } else {
                    let mc = _mm256_mul_pd(_mm256_set1_pd(z_new), cps);
                    let p_child = _mm256_mul_pd(p_node, mc);
                    let (bc, hc) = eval_inter_nq4::<NQ, true>(
                        st,
                        cold_child as usize,
                        cold_feat_o,
                        p_child,
                        anc_len,
                    );
                    h_out = _mm256_add_pd(h_out, _mm256_mul_pd(mc, hc));
                    (bc, hc)
                };
                phi_delta += hsum4_exact(_mm256_mul_pd(dc, b_cold));
                b_out = _mm256_add_pd(b_out, b_cold);
                hc
            };

            st.main_k[gf] += phi_delta;

            if push_anc && anc_len > 0 {
                let db = _mm256_mul_pd(
                    _mm256_mul_pd(p_node, _mm256_set1_pd(0.5 * z_cold)),
                    _mm256_sub_pd(h_hot, h_cold),
                );
                propagate_anc_nq4_avx2(&st.anc_gf, &st.anc_delta, anc_len, db, gf, st.p, st.out_k);
            }
            (b_out, h_out)
        }

        #[allow(clippy::too_many_arguments)]
        #[target_feature(enable = "avx2,fma")]
        fn eval_inter_nq8_cold<const NQ: usize>(
            st: &mut HotInterStateAvx2<'_, NQ>,
            child_id: u32,
            leaf_val: f64,
            z_e: f64,
            z_zero: bool,
            feat_o: u64,
            p_parent: Q8,
            anc_len: usize,
        ) -> (Q8, Q8) {
            if z_zero {
                let z = _mm256_setzero_pd();
                return (Q8(z, z), Q8(z, z));
            }
            if child_id == u32::MAX {
                let vz = _mm256_set1_pd(leaf_val * z_e);
                (
                    Q8(_mm256_mul_pd(p_parent.0, vz), _mm256_mul_pd(p_parent.1, vz)),
                    Q8(vz, vz),
                )
            } else {
                let (b, h) = eval_inter_nq8::<NQ, true>(
                    st,
                    child_id as usize,
                    feat_o,
                    q8_scale(p_parent, z_e),
                    anc_len,
                );
                (b, q8_scale(h, z_e))
            }
        }

        #[target_feature(enable = "avx2,fma")]
        fn eval_inter_nq8<const NQ: usize, const HAS_REP: bool>(
            st: &mut HotInterStateAvx2<'_, NQ>,
            id: usize,
            feat_o: u64,
            p_node: Q8,
            anc_len: usize,
        ) -> (Q8, Q8) {
            let n = &st.nodes[id];
            let lf = usize::from(n.local_feat);
            let val = st.x_local[lf];
            let hot_dir = usize::from(!n.eval_goes_left(val));
            let cold_dir = hot_dir ^ 1;

            if HAS_REP {
                st.hot_dir_cache[id] = hot_dir as u8;
                st.feat_o_cache[id] = feat_o;
                if ((feat_o >> lf) & 1) == 0 {
                    let (bl, mhl) = eval_inter_nq8_cold::<NQ>(
                        st,
                        n.child[0],
                        n.leaf_val[0],
                        n.r_child[0],
                        (n.flags & LIN_SIMD_FLAG_LEFT_Z_ZERO) != 0,
                        feat_o,
                        p_node,
                        anc_len,
                    );
                    let (br, mhr) = eval_inter_nq8_cold::<NQ>(
                        st,
                        n.child[1],
                        n.leaf_val[1],
                        n.r_child[1],
                        (n.flags & LIN_SIMD_FLAG_RIGHT_Z_ZERO) != 0,
                        feat_o,
                        p_node,
                        anc_len,
                    );
                    return (q8_add(bl, br), q8_add(mhl, mhr));
                }
            }

            let hot_child = n.child[hot_dir];
            let cold_child = n.child[cold_dir];
            let hot_pm = q8_load(&n.hot_p_mult[hot_dir], 0);
            let hot_d = q8_load(&n.hot_delta[hot_dir], 0);
            let z_cold = n.r_child[cold_dir];
            let cold_z_zero = ((n.flags >> (2 + cold_dir)) & 1) != 0;
            let push_anc = !HAS_REP || ((st.self_nested_mask >> lf) & 1) == 0;
            let gf = n.feature as usize;
            let omu = q8_load(&st.rule.one_minus_u, 0);

            if HAS_REP && !push_anc {
                store_f64x4(st.p_cache, id * 8, p_node.0);
                store_f64x4(st.p_cache, id * 8 + 4, p_node.1);
            }

            if (!HAS_REP || n.rep_offset == u32::MAX) && (hot_child & cold_child) == u32::MAX {
                let hv = n.leaf_val[hot_dir];
                let mut b_out = q8_scale(q8_mul(p_node, hot_pm), hv);
                let mut h_out = q8_scale(hot_pm, hv);
                let mut phi_delta = q8_contract_exact(hot_d, b_out);
                if !cold_z_zero {
                    let cold_val = n.leaf_val[cold_dir];
                    let vz = cold_val * z_cold;
                    let pvz = q8_scale(p_node, vz);
                    b_out = q8_add(b_out, q8_mul(pvz, omu));
                    h_out = q8_add(h_out, q8_scale(omu, vz));
                    phi_delta -= q8_sum_exact(pvz);
                    st.main_k[gf] += phi_delta;
                    if push_anc && anc_len > 0 {
                        let db = q8_scale(p_node, 0.5 * z_cold * (hv - cold_val));
                        propagate_anc_nq8_avx2(
                            &st.anc_gf,
                            &st.anc_delta,
                            anc_len,
                            db,
                            gf,
                            st.p,
                            st.out_k,
                        );
                    }
                } else {
                    st.main_k[gf] += phi_delta;
                }
                return (b_out, h_out);
            }

            let (mut b_out, mut h_out, h_hot) = if hot_child == u32::MAX {
                let v = n.leaf_val[hot_dir];
                let vv = _mm256_set1_pd(v);
                (
                    q8_scale(q8_mul(p_node, hot_pm), v),
                    q8_scale(hot_pm, v),
                    Q8(vv, vv),
                )
            } else {
                let p_child = q8_mul(p_node, hot_pm);
                let next_anc = if push_anc {
                    st.anc_gf[anc_len] = gf;
                    store_f64x4(&mut st.anc_delta[anc_len], 0, hot_d.0);
                    store_f64x4(&mut st.anc_delta[anc_len], 4, hot_d.1);
                    anc_len + 1
                } else {
                    anc_len
                };
                let (b, hh) = eval_inter_nq8::<NQ, HAS_REP>(
                    st,
                    hot_child as usize,
                    feat_o,
                    p_child,
                    next_anc,
                );
                (b, q8_mul(hot_pm, hh), hh)
            };
            let mut phi_delta = q8_contract_exact(hot_d, b_out);

            if cold_z_zero {
                st.main_k[gf] += phi_delta;
                return (b_out, h_out);
            }

            let cold_feat_o = if HAS_REP {
                feat_o & !(1u64 << lf)
            } else {
                feat_o
            };

            let h_cold = if !HAS_REP || n.rep_offset == u32::MAX {
                if cold_child == u32::MAX {
                    let v = n.leaf_val[cold_dir];
                    let vv = _mm256_set1_pd(v);
                    let vz = v * z_cold;
                    let pvz = q8_scale(p_node, vz);
                    b_out = q8_add(b_out, q8_mul(pvz, omu));
                    h_out = q8_add(h_out, q8_scale(omu, vz));
                    phi_delta -= q8_sum_exact(pvz);
                    Q8(vv, vv)
                } else {
                    let mc = q8_scale(omu, z_cold);
                    let p_child = q8_mul(p_node, mc);
                    let neg_inv = q8_load(&st.rule.neg_inv_one_minus_u, 0);
                    let next_anc = if push_anc {
                        st.anc_gf[anc_len] = gf;
                        store_f64x4(&mut st.anc_delta[anc_len], 0, neg_inv.0);
                        store_f64x4(&mut st.anc_delta[anc_len], 4, neg_inv.1);
                        anc_len + 1
                    } else {
                        anc_len
                    };
                    let (b_cold, hc) = eval_inter_nq8::<NQ, HAS_REP>(
                        st,
                        cold_child as usize,
                        cold_feat_o,
                        p_child,
                        next_anc,
                    );
                    phi_delta += q8_contract_exact(neg_inv, b_cold);
                    b_out = q8_add(b_out, b_cold);
                    h_out = q8_add(h_out, q8_mul(mc, hc));
                    hc
                }
            } else {
                let off = n.rep_offset as usize;
                let z_new = st.rep_cold_quad[off] * z_cold;
                let cps = q8_load(st.rep_cold_quad, off + 1);
                let dc = q8_load(st.rep_cold_quad, off + 1 + NQ);
                let (b_cold, hc) = if cold_child == u32::MAX {
                    let v = n.leaf_val[cold_dir];
                    let vv = _mm256_set1_pd(v);
                    let vz_new = z_new * v;
                    let bc = q8_mul(q8_scale(p_node, vz_new), cps);
                    h_out = q8_add(h_out, q8_scale(cps, vz_new));
                    (bc, Q8(vv, vv))
                } else {
                    let mc = q8_scale(cps, z_new);
                    let p_child = q8_mul(p_node, mc);
                    let (bc, hc) = eval_inter_nq8::<NQ, true>(
                        st,
                        cold_child as usize,
                        cold_feat_o,
                        p_child,
                        anc_len,
                    );
                    h_out = q8_add(h_out, q8_mul(mc, hc));
                    (bc, hc)
                };
                phi_delta += q8_contract_exact(dc, b_cold);
                b_out = q8_add(b_out, b_cold);
                hc
            };

            st.main_k[gf] += phi_delta;

            if push_anc && anc_len > 0 {
                let diff = Q8(
                    _mm256_sub_pd(h_hot.0, h_cold.0),
                    _mm256_sub_pd(h_hot.1, h_cold.1),
                );
                let db = q8_mul(q8_scale(p_node, 0.5 * z_cold), diff);
                propagate_anc_nq8_avx2(&st.anc_gf, &st.anc_delta, anc_len, db, gf, st.p, st.out_k);
            }
            (b_out, h_out)
        }

        #[allow(clippy::too_many_arguments)]
        #[target_feature(enable = "avx2,fma")]
        pub(in crate::kernels::shap_simd) fn eval_linear_hot_interactions<const NQ: usize>(
            nodes: &[LinearSimdNode<NQ>],
            internal_subtree_mask: &[u64],
            rep_cold_quad: &[f64],
            self_nested_mask: u64,
            local_to_global: &[u32],
            rule: &FixedGlSimdRule<NQ>,
            x_local: &[f64],
            p_features: usize,
            hot_dir_cache: &mut [u8],
            feat_o_cache: &mut [u64],
            p_cache: &mut [f64],
            main_k: &mut [f64],
            out_k: &mut [f64],
        ) {
            let u_t = local_to_global.len();
            if nodes.is_empty() || u_t == 0 {
                return;
            }
            if u_t < 2 {
                eval_linear_hot_tree::<NQ>(
                    nodes,
                    rep_cold_quad,
                    self_nested_mask,
                    rule,
                    x_local,
                    false,
                    main_k,
                );
                return;
            }
            if NQ != 4 && NQ != 8 {
                scalar::eval_linear_hot_interactions::<NQ>(
                    nodes,
                    internal_subtree_mask,
                    rep_cold_quad,
                    self_nested_mask,
                    local_to_global,
                    rule,
                    x_local,
                    p_features,
                    hot_dir_cache,
                    feat_o_cache,
                    p_cache,
                    main_k,
                    out_k,
                );
                return;
            }

            {
                let mut st = HotInterStateAvx2::<NQ> {
                    nodes,
                    rep_cold_quad,
                    rule,
                    x_local,
                    p: p_features,
                    self_nested_mask,
                    anc_gf: [0usize; HOT_INTER_MAX_ANC],
                    anc_delta: [[0.0_f64; NQ]; HOT_INTER_MAX_ANC],
                    main_k,
                    out_k,
                    hot_dir_cache,
                    feat_o_cache,
                    p_cache,
                };
                if NQ == 4 {
                    let p_root = load_f64x4(&rule.w, 0);
                    if self_nested_mask == 0 {
                        let _ = eval_inter_nq4::<NQ, false>(&mut st, 0, u64::MAX, p_root, 0);
                        return;
                    }
                    let _ = eval_inter_nq4::<NQ, true>(&mut st, 0, u64::MAX, p_root, 0);
                } else {
                    let p_root = q8_load(&rule.w, 0);
                    if self_nested_mask == 0 {
                        let _ = eval_inter_nq8::<NQ, false>(&mut st, 0, u64::MAX, p_root, 0);
                        return;
                    }
                    let _ = eval_inter_nq8::<NQ, true>(&mut st, 0, u64::MAX, p_root, 0);
                }
            }

            // Step 2 (rare self-nested features): reuse exact 0-ULP Step-2 diff walk.
            run_step2_diff_scalar::<NQ>(
                nodes,
                internal_subtree_mask,
                rep_cold_quad,
                self_nested_mask,
                local_to_global,
                rule,
                p_features,
                hot_dir_cache,
                feat_o_cache,
                p_cache,
                out_k,
            );
        }

        #[inline]
        #[target_feature(enable = "avx2,fma")]
        fn transpose_4x4_f64(r0: __m256d, r1: __m256d, r2: __m256d, r3: __m256d) -> [__m256d; 4] {
            let t0 = _mm256_unpacklo_pd(r0, r1);
            let t1 = _mm256_unpackhi_pd(r0, r1);
            let t2 = _mm256_unpacklo_pd(r2, r3);
            let t3 = _mm256_unpackhi_pd(r2, r3);
            [
                _mm256_permute2f128_pd::<0x20>(t0, t2),
                _mm256_permute2f128_pd::<0x20>(t1, t3),
                _mm256_permute2f128_pd::<0x31>(t0, t2),
                _mm256_permute2f128_pd::<0x31>(t1, t3),
            ]
        }

        #[target_feature(enable = "avx2,fma")]
        pub(in crate::kernels::shap_simd) fn finalize_interactions_matrix(
            active_feats: &[u32],
            p: usize,
            main_k: &[f64],
            out_k: &mut [f64],
        ) {
            if p == 0 || active_feats.is_empty() {
                return;
            }
            if active_feats.len() * 4 < p || p < 8 {
                scalar::finalize_interactions_matrix(active_feats, p, main_k, out_k);
                return;
            }

            let nb = p / 4;
            let full = nb * 4;
            let half = _mm256_set1_pd(0.5);
            let zero = _mm256_setzero_pd();

            for bi in 0..nb {
                let r0 = bi * 4;
                // Diagonal 4x4 tile (strictly upper triangle).
                for r in r0..r0 + 4 {
                    for c in (r + 1)..r0 + 4 {
                        let sym = 0.5 * (out_k[r * p + c] + out_k[c * p + r]) + 0.0;
                        out_k[r * p + c] = sym;
                        out_k[c * p + r] = sym;
                    }
                }
                // Off-diagonal 4x4 tile pairs (bi < bj).
                for bj in (bi + 1)..nb {
                    let c0 = bj * 4;
                    let a0 = load_f64x4(out_k, r0 * p + c0);
                    let a1 = load_f64x4(out_k, (r0 + 1) * p + c0);
                    let a2 = load_f64x4(out_k, (r0 + 2) * p + c0);
                    let a3 = load_f64x4(out_k, (r0 + 3) * p + c0);

                    let b0 = load_f64x4(out_k, c0 * p + r0);
                    let b1 = load_f64x4(out_k, (c0 + 1) * p + r0);
                    let b2 = load_f64x4(out_k, (c0 + 2) * p + r0);
                    let b3 = load_f64x4(out_k, (c0 + 3) * p + r0);

                    let bt = transpose_4x4_f64(b0, b1, b2, b3);
                    let s0 = _mm256_add_pd(_mm256_mul_pd(half, _mm256_add_pd(a0, bt[0])), zero);
                    let s1 = _mm256_add_pd(_mm256_mul_pd(half, _mm256_add_pd(a1, bt[1])), zero);
                    let s2 = _mm256_add_pd(_mm256_mul_pd(half, _mm256_add_pd(a2, bt[2])), zero);
                    let s3 = _mm256_add_pd(_mm256_mul_pd(half, _mm256_add_pd(a3, bt[3])), zero);

                    store_f64x4(out_k, r0 * p + c0, s0);
                    store_f64x4(out_k, (r0 + 1) * p + c0, s1);
                    store_f64x4(out_k, (r0 + 2) * p + c0, s2);
                    store_f64x4(out_k, (r0 + 3) * p + c0, s3);

                    let st = transpose_4x4_f64(s0, s1, s2, s3);
                    store_f64x4(out_k, c0 * p + r0, st[0]);
                    store_f64x4(out_k, (c0 + 1) * p + r0, st[1]);
                    store_f64x4(out_k, (c0 + 2) * p + r0, st[2]);
                    store_f64x4(out_k, (c0 + 3) * p + r0, st[3]);
                }
            }

            // Remainder border rows/columns `[full..p)`.
            for r in 0..full {
                for c in full..p {
                    let sym = 0.5 * (out_k[r * p + c] + out_k[c * p + r]) + 0.0;
                    out_k[r * p + c] = sym;
                    out_k[c * p + r] = sym;
                }
            }
            for r in full..p {
                for c in (r + 1)..p {
                    let sym = 0.5 * (out_k[r * p + c] + out_k[c * p + r]) + 0.0;
                    out_k[r * p + c] = sym;
                    out_k[c * p + r] = sym;
                }
            }

            // Diagonal main-effect recovery strictly on active features.
            for &gi_u32 in active_feats {
                let gi = gi_u32 as usize;
                let row_off = gi * p;
                out_k[row_off + gi] = 0.0;
                let row = &out_k[row_off..row_off + p];
                let mut acc = _mm256_setzero_pd();
                let mut c = 0usize;
                while c + 4 <= p {
                    acc = _mm256_add_pd(acc, load_f64x4(row, c));
                    c += 4;
                }
                let mut off_sum = hsum4_exact(acc);
                while c < p {
                    off_sum += row[c];
                    c += 1;
                }
                out_k[row_off + gi] = (main_k[gi] - off_sum) + 0.0;
            }
        }
    }

    // =========================================================================
    // AVX-512 Submodule (`#[target_feature(enable = "avx512f,avx512vl,avx512dq")]`)
    // =========================================================================
    pub(super) mod avx512 {
        use core::arch::x86_64::{
            __m128d, __m256d, __m512d, __mmask8, _mm_add_pd, _mm_cvtsd_f64, _mm_fmadd_pd,
            _mm_fnmadd_pd, _mm_loadu_pd, _mm_mul_pd, _mm_set_pd, _mm_set1_pd, _mm_storeu_pd,
            _mm_sub_pd, _mm256_add_pd, _mm256_castpd256_pd128, _mm256_extractf128_pd,
            _mm256_fmadd_pd, _mm256_fnmadd_pd, _mm256_loadu_pd, _mm256_maskz_loadu_pd,
            _mm256_mul_pd, _mm256_set_pd, _mm256_set1_pd, _mm256_storeu_pd, _mm256_sub_pd,
            _mm512_add_pd, _mm512_castpd512_pd256, _mm512_extractf64x4_pd, _mm512_fmadd_pd,
            _mm512_fnmadd_pd, _mm512_loadu_pd, _mm512_maskz_loadu_pd, _mm512_mul_pd, _mm512_set_pd,
            _mm512_set1_pd, _mm512_setzero_pd, _mm512_shuffle_f64x2, _mm512_storeu_pd,
            _mm512_sub_pd, _mm512_unpackhi_pd, _mm512_unpacklo_pd,
        };

        use super::avx2::{eval_goes_left_mask4, hsum4_batch4_exact, hsum4_exact};
        use super::*;

        #[inline]
        #[target_feature(enable = "avx512f,avx512vl,avx512dq")]
        #[allow(unsafe_code)]
        fn load_f64x2(s: &[f64], off: usize) -> __m128d {
            let sub = &s[off..off + 2];
            let ptr = sub.as_ptr();
            // SAFETY: `sub` has length 2 (`16` initialized bytes with full 16-byte provenance);
            // `_mm_loadu_pd` requires no alignment beyond 1 byte.
            unsafe { _mm_loadu_pd(ptr) }
        }

        #[inline]
        #[target_feature(enable = "avx512f,avx512vl,avx512dq")]
        #[allow(unsafe_code)]
        fn store_f64x2(s: &mut [f64], off: usize, v: __m128d) {
            let sub = &mut s[off..off + 2];
            let ptr = sub.as_mut_ptr();
            // SAFETY: `sub` has length 2 (`16` writable bytes with exclusive 16-byte provenance);
            // `_mm_storeu_pd` requires no alignment beyond 1 byte.
            unsafe { _mm_storeu_pd(ptr, v) };
        }

        #[inline]
        #[target_feature(enable = "avx512f,avx512vl,avx512dq")]
        #[allow(unsafe_code)]
        fn load_f64x4(s: &[f64], off: usize) -> __m256d {
            let sub = &s[off..off + 4];
            let ptr = sub.as_ptr();
            // SAFETY: `sub` has length 4 (`32` initialized bytes with full 32-byte provenance);
            // `_mm256_loadu_pd` requires no alignment beyond 1 byte.
            unsafe { _mm256_loadu_pd(ptr) }
        }

        #[inline]
        #[target_feature(enable = "avx512f,avx512vl,avx512dq")]
        #[allow(unsafe_code)]
        fn store_f64x4(s: &mut [f64], off: usize, v: __m256d) {
            let sub = &mut s[off..off + 4];
            let ptr = sub.as_mut_ptr();
            // SAFETY: `sub` has length 4 (`32` writable bytes with exclusive 32-byte provenance);
            // `_mm256_storeu_pd` requires no alignment beyond 1 byte.
            unsafe { _mm256_storeu_pd(ptr, v) };
        }

        #[inline]
        #[target_feature(enable = "avx512f,avx512vl,avx512dq")]
        #[allow(unsafe_code)]
        fn maskz_load_f64x4(s: &[f64], off: usize, rem: usize) -> __m256d {
            debug_assert!((1..=4).contains(&rem));
            let sub = &s[off..off + rem];
            let mask = ((1u16 << rem) - 1) as __mmask8;
            let ptr = sub.as_ptr();
            // SAFETY: `mask` has only the low `rem` bits set (`mask == (1 << rem) - 1`) and
            // `sub` has length `rem` (`off + rem <= s.len()`), so every enabled lane lies strictly
            // within `s`'s live allocation and provenance.
            unsafe { _mm256_maskz_loadu_pd(mask, ptr) }
        }

        /// Unmasked width-decomposed tail store (`128b + 64b`) avoiding `_mm256_mask_storeu_pd`
        /// store-forwarding stalls on cache-line-splitting rows (e.g. `K = 3`).
        #[inline]
        #[target_feature(enable = "avx512f,avx512vl,avx512dq")]
        fn store_f64x4_tail(s: &mut [f64], off: usize, rem: usize, v: __m256d) {
            debug_assert!((1..=3).contains(&rem));
            let mut pos = off;
            let tail2 = if rem >= 2 {
                store_f64x2(s, pos, _mm256_castpd256_pd128(v));
                pos += 2;
                if rem == 2 {
                    return;
                }
                _mm256_extractf128_pd::<1>(v)
            } else {
                _mm256_castpd256_pd128(v)
            };
            s[pos] = _mm_cvtsd_f64(tail2);
        }

        #[inline]
        #[target_feature(enable = "avx512f,avx512vl,avx512dq")]
        #[allow(unsafe_code)]
        fn load_f64x8(s: &[f64], off: usize) -> __m512d {
            let sub = &s[off..off + 8];
            let ptr = sub.as_ptr();
            // SAFETY: `sub` has length 8 (`64` initialized bytes with full 64-byte provenance);
            // `_mm512_loadu_pd` requires no alignment beyond 1 byte.
            unsafe { _mm512_loadu_pd(ptr) }
        }

        #[inline]
        #[target_feature(enable = "avx512f,avx512vl,avx512dq")]
        #[allow(unsafe_code)]
        fn store_f64x8(s: &mut [f64], off: usize, v: __m512d) {
            let sub = &mut s[off..off + 8];
            let ptr = sub.as_mut_ptr();
            // SAFETY: `sub` has length 8 (`64` writable bytes with exclusive 64-byte provenance);
            // `_mm512_storeu_pd` requires no alignment beyond 1 byte.
            unsafe { _mm512_storeu_pd(ptr, v) };
        }

        #[inline]
        #[target_feature(enable = "avx512f,avx512vl,avx512dq")]
        #[allow(unsafe_code)]
        fn maskz_load_f64x8(s: &[f64], off: usize, rem: usize) -> __m512d {
            debug_assert!((1..=8).contains(&rem));
            let sub = &s[off..off + rem];
            let mask = ((1u16 << rem) - 1) as __mmask8;
            let ptr = sub.as_ptr();
            // SAFETY: `mask` has only the low `rem` bits set (`mask == (1 << rem) - 1`) and
            // `sub` has length `rem` (`off + rem <= s.len()`), so every enabled lane lies strictly
            // within `s`'s live allocation and provenance.
            unsafe { _mm512_maskz_loadu_pd(mask, ptr) }
        }

        /// Unmasked width-decomposed tail store (`256b + 128b + 64b`) avoiding
        /// `_mm512_mask_storeu_pd` store-forwarding stalls on cache-line-splitting rows
        /// (e.g. `K = 7` and `rem in 1..=7` tails).
        #[inline]
        #[target_feature(enable = "avx512f,avx512vl,avx512dq")]
        fn store_f64x8_tail(s: &mut [f64], off: usize, rem: usize, v: __m512d) {
            debug_assert!((1..=7).contains(&rem));
            let mut pos = off;
            let tail4 = if rem >= 4 {
                store_f64x4(s, pos, _mm512_castpd512_pd256(v));
                pos += 4;
                if rem == 4 {
                    return;
                }
                _mm512_extractf64x4_pd::<1>(v)
            } else {
                _mm512_castpd512_pd256(v)
            };
            let r4 = rem & 3;
            let tail2 = if r4 >= 2 {
                store_f64x2(s, pos, _mm256_castpd256_pd128(tail4));
                pos += 2;
                if r4 == 2 {
                    return;
                }
                _mm256_extractf128_pd::<1>(tail4)
            } else {
                _mm256_castpd256_pd128(tail4)
            };
            s[pos] = _mm_cvtsd_f64(tail2);
        }

        /// Exact `((p0+p4)+(p1+p5)) + ((p2+p6)+(p3+p7))` horizontal reduction matching
        /// `Scalar` and `AVX2` to `0` ULP!
        #[inline]
        #[target_feature(enable = "avx512f,avx512vl,avx512dq")]
        fn hsum8_exact(v: __m512d) -> f64 {
            let lo4 = _mm512_castpd512_pd256(v);
            let hi4 = _mm512_extractf64x4_pd::<1>(v);
            let sum4 = _mm256_add_pd(lo4, hi4);
            hsum4_exact(sum4)
        }

        // --- (a) Linear Hot Tree (`NQ = 8` in 1 ZMM; `NQ in {2, 4}` reuse AVX2 XMM/YMM) ---

        struct HotCtx512<'a, const NQ: usize> {
            nodes: &'a [LinearSimdNode<NQ>],
            rep_cold_quad: &'a [f64],
            rule: &'a FixedGlSimdRule<NQ>,
            x_local: &'a [f64],
        }

        #[target_feature(enable = "avx512f,avx512vl,avx512dq")]
        #[allow(clippy::too_many_arguments)]
        fn eval_hot_nq8_cold<const NQ: usize, const LOCAL_OUT: bool>(
            ctx: &HotCtx512<'_, NQ>,
            child_id: u32,
            leaf_val: f64,
            z_e: f64,
            z_zero: bool,
            feat_o: u64,
            p_parent: __m512d,
            phi_out: &mut [f64],
        ) -> __m512d {
            if z_zero {
                return _mm512_setzero_pd();
            }
            if child_id == u32::MAX {
                _mm512_mul_pd(p_parent, _mm512_set1_pd(leaf_val * z_e))
            } else {
                let p_child = _mm512_mul_pd(p_parent, _mm512_set1_pd(z_e));
                eval_hot_nq8::<NQ, LOCAL_OUT, true>(
                    ctx,
                    child_id as usize,
                    feat_o,
                    p_child,
                    phi_out,
                )
            }
        }

        #[target_feature(enable = "avx512f,avx512vl,avx512dq")]
        fn eval_hot_nq8<const NQ: usize, const LOCAL_OUT: bool, const HAS_REP: bool>(
            ctx: &HotCtx512<'_, NQ>,
            id: usize,
            feat_o: u64,
            p_node: __m512d,
            phi_out: &mut [f64],
        ) -> __m512d {
            let n = &ctx.nodes[id];
            let lf = usize::from(n.local_feat);

            if HAS_REP && ((feat_o >> lf) & 1) == 0 {
                let bl = eval_hot_nq8_cold::<NQ, LOCAL_OUT>(
                    ctx,
                    n.child[0],
                    n.leaf_val[0],
                    n.r_child[0],
                    (n.flags & LIN_SIMD_FLAG_LEFT_Z_ZERO) != 0,
                    feat_o,
                    p_node,
                    phi_out,
                );
                let br = eval_hot_nq8_cold::<NQ, LOCAL_OUT>(
                    ctx,
                    n.child[1],
                    n.leaf_val[1],
                    n.r_child[1],
                    (n.flags & LIN_SIMD_FLAG_RIGHT_Z_ZERO) != 0,
                    feat_o,
                    p_node,
                    phi_out,
                );
                return _mm512_add_pd(bl, br);
            }

            let val = ctx.x_local[lf];
            let hot_dir = usize::from(!n.eval_goes_left(val));
            let cold_dir = hot_dir ^ 1;
            let out_idx = if LOCAL_OUT { lf } else { n.feature as usize };

            let hot_child = n.child[hot_dir];
            let cold_child = n.child[cold_dir];
            let hot_pm = load_f64x8(&n.hot_p_mult[hot_dir], 0);
            let hot_d = load_f64x8(&n.hot_delta[hot_dir], 0);
            let z_cold = n.r_child[cold_dir];
            let cold_z_zero = ((n.flags >> (2 + cold_dir)) & 1) != 0;
            let omu = load_f64x8(&ctx.rule.one_minus_u, 0);

            if (!HAS_REP || n.rep_offset == u32::MAX) && (hot_child & cold_child) == u32::MAX {
                let mut b_out = _mm512_mul_pd(
                    _mm512_mul_pd(p_node, hot_pm),
                    _mm512_set1_pd(n.leaf_val[hot_dir]),
                );
                let mut phi_delta = hsum8_exact(_mm512_mul_pd(hot_d, b_out));
                if !cold_z_zero {
                    let pvz = _mm512_mul_pd(p_node, _mm512_set1_pd(n.leaf_val[cold_dir] * z_cold));
                    b_out = _mm512_add_pd(b_out, _mm512_mul_pd(pvz, omu));
                    phi_delta -= hsum8_exact(pvz);
                }
                phi_out[out_idx] += phi_delta;
                return b_out;
            }

            let mut b_out = if hot_child == u32::MAX {
                _mm512_mul_pd(
                    _mm512_mul_pd(p_node, hot_pm),
                    _mm512_set1_pd(n.leaf_val[hot_dir]),
                )
            } else {
                let p_child = _mm512_mul_pd(p_node, hot_pm);
                eval_hot_nq8::<NQ, LOCAL_OUT, HAS_REP>(
                    ctx,
                    hot_child as usize,
                    feat_o,
                    p_child,
                    phi_out,
                )
            };
            let mut phi_delta = hsum8_exact(_mm512_mul_pd(hot_d, b_out));

            if cold_z_zero {
                phi_out[out_idx] += phi_delta;
                return b_out;
            }

            let cold_feat_o = if HAS_REP {
                feat_o & !(1u64 << lf)
            } else {
                feat_o
            };

            if !HAS_REP || n.rep_offset == u32::MAX {
                if cold_child == u32::MAX {
                    let pvz = _mm512_mul_pd(p_node, _mm512_set1_pd(n.leaf_val[cold_dir] * z_cold));
                    b_out = _mm512_add_pd(b_out, _mm512_mul_pd(pvz, omu));
                    phi_delta -= hsum8_exact(pvz);
                } else {
                    let p_child = _mm512_mul_pd(_mm512_mul_pd(p_node, _mm512_set1_pd(z_cold)), omu);
                    let b_cold = eval_hot_nq8::<NQ, LOCAL_OUT, HAS_REP>(
                        ctx,
                        cold_child as usize,
                        cold_feat_o,
                        p_child,
                        phi_out,
                    );
                    let neg_inv = load_f64x8(&ctx.rule.neg_inv_one_minus_u, 0);
                    phi_delta += hsum8_exact(_mm512_mul_pd(neg_inv, b_cold));
                    b_out = _mm512_add_pd(b_out, b_cold);
                }
            } else {
                let off = n.rep_offset as usize;
                let z_new = ctx.rep_cold_quad[off] * z_cold;
                let cps = load_f64x8(ctx.rep_cold_quad, off + 1);
                let dc = load_f64x8(ctx.rep_cold_quad, off + 1 + NQ);
                let b_cold = if cold_child == u32::MAX {
                    _mm512_mul_pd(
                        _mm512_mul_pd(p_node, _mm512_set1_pd(z_new * n.leaf_val[cold_dir])),
                        cps,
                    )
                } else {
                    let p_child = _mm512_mul_pd(_mm512_mul_pd(p_node, _mm512_set1_pd(z_new)), cps);
                    eval_hot_nq8::<NQ, LOCAL_OUT, true>(
                        ctx,
                        cold_child as usize,
                        cold_feat_o,
                        p_child,
                        phi_out,
                    )
                };
                phi_delta += hsum8_exact(_mm512_mul_pd(dc, b_cold));
                b_out = _mm512_add_pd(b_out, b_cold);
            }

            phi_out[out_idx] += phi_delta;
            b_out
        }

        #[allow(clippy::too_many_arguments)]
        #[target_feature(enable = "avx512f,avx512vl,avx512dq")]
        pub(in crate::kernels::shap_simd) fn eval_linear_hot_tree<const NQ: usize>(
            nodes: &[LinearSimdNode<NQ>],
            rep_cold_quad: &[f64],
            self_nested_mask: u64,
            rule: &FixedGlSimdRule<NQ>,
            x_local: &[f64],
            local_out: bool,
            phi_out: &mut [f64],
        ) {
            if nodes.is_empty() {
                return;
            }
            if NQ == 8 {
                let ctx = HotCtx512 {
                    nodes,
                    rep_cold_quad,
                    rule,
                    x_local,
                };
                let p_root = load_f64x8(&rule.w, 0);
                match (local_out, self_nested_mask != 0) {
                    (false, false) => {
                        let _ =
                            eval_hot_nq8::<NQ, false, false>(&ctx, 0, u64::MAX, p_root, phi_out);
                    }
                    (false, true) => {
                        let _ = eval_hot_nq8::<NQ, false, true>(&ctx, 0, u64::MAX, p_root, phi_out);
                    }
                    (true, false) => {
                        let _ = eval_hot_nq8::<NQ, true, false>(&ctx, 0, u64::MAX, p_root, phi_out);
                    }
                    (true, true) => {
                        let _ = eval_hot_nq8::<NQ, true, true>(&ctx, 0, u64::MAX, p_root, phi_out);
                    }
                }
            } else {
                avx2::eval_linear_hot_tree::<NQ>(
                    nodes,
                    rep_cold_quad,
                    self_nested_mask,
                    rule,
                    x_local,
                    local_out,
                    phi_out,
                );
            }
        }

        // --- (a2) 4-Row Coalesced Linear Hot Tree (`NQ = 8` in ZMM; `NQ <= 4` via AVX2) ---

        struct HotBatch4Ctx512<'a, const NQ: usize> {
            nodes: &'a [LinearSimdNode<NQ>],
            rep_cold_quad: &'a [f64],
            rule: &'a FixedGlSimdRule<NQ>,
            x_local_batch4: &'a [[f64; 4]],
        }

        #[target_feature(enable = "avx512f,avx512vl,avx512dq")]
        #[allow(clippy::too_many_arguments)]
        fn eval_hot_batch4_nq8_cold<const NQ: usize, const LOCAL_OUT: bool>(
            ctx: &HotBatch4Ctx512<'_, NQ>,
            child_id: u32,
            leaf_val: f64,
            z_e: f64,
            z_zero: bool,
            group_mask: u8,
            feat_o: u64,
            p_parent: __m512d,
            b_outs: &mut [__m512d; 4],
            phi_outs: &mut [&mut [f64]; 4],
        ) {
            if z_zero {
                let z = _mm512_setzero_pd();
                let mut m = group_mask;
                while m != 0 {
                    let r = m.trailing_zeros() as usize;
                    m &= m - 1;
                    b_outs[r] = z;
                }
                return;
            }
            if child_id == u32::MAX {
                let b_leaf = _mm512_mul_pd(p_parent, _mm512_set1_pd(leaf_val * z_e));
                let mut m = group_mask;
                while m != 0 {
                    let r = m.trailing_zeros() as usize;
                    m &= m - 1;
                    b_outs[r] = b_leaf;
                }
            } else {
                let p_child = _mm512_mul_pd(p_parent, _mm512_set1_pd(z_e));
                eval_hot_batch4_nq8::<NQ, LOCAL_OUT, true>(
                    ctx,
                    child_id as usize,
                    group_mask,
                    feat_o,
                    p_child,
                    b_outs,
                    phi_outs,
                );
            }
        }

        #[target_feature(enable = "avx512f,avx512vl,avx512dq")]
        #[allow(clippy::too_many_arguments)]
        fn eval_hot_batch4_nq8<const NQ: usize, const LOCAL_OUT: bool, const HAS_REP: bool>(
            ctx: &HotBatch4Ctx512<'_, NQ>,
            id: usize,
            group_mask: u8,
            feat_o: u64,
            p_node: __m512d,
            b_outs: &mut [__m512d; 4],
            phi_outs: &mut [&mut [f64]; 4],
        ) {
            let n = &ctx.nodes[id];
            let lf = usize::from(n.local_feat);

            if HAS_REP && ((feat_o >> lf) & 1) == 0 {
                eval_hot_batch4_nq8_cold::<NQ, LOCAL_OUT>(
                    ctx,
                    n.child[0],
                    n.leaf_val[0],
                    n.r_child[0],
                    (n.flags & LIN_SIMD_FLAG_LEFT_Z_ZERO) != 0,
                    group_mask,
                    feat_o,
                    p_node,
                    b_outs,
                    phi_outs,
                );
                let mut b_right = [_mm512_setzero_pd(); 4];
                eval_hot_batch4_nq8_cold::<NQ, LOCAL_OUT>(
                    ctx,
                    n.child[1],
                    n.leaf_val[1],
                    n.r_child[1],
                    (n.flags & LIN_SIMD_FLAG_RIGHT_Z_ZERO) != 0,
                    group_mask,
                    feat_o,
                    p_node,
                    &mut b_right,
                    phi_outs,
                );
                let mut m = group_mask;
                while m != 0 {
                    let r = m.trailing_zeros() as usize;
                    m &= m - 1;
                    b_outs[r] = _mm512_add_pd(b_outs[r], b_right[r]);
                }
                return;
            }

            let go_left_mask = eval_goes_left_mask4(n, &ctx.x_local_batch4[lf], group_mask);
            let dir_masks = [go_left_mask, group_mask & !go_left_mask];
            let out_idx = if LOCAL_OUT { lf } else { n.feature as usize };
            let omu = load_f64x8(&ctx.rule.one_minus_u, 0);
            let two_leaf_unrep =
                (!HAS_REP || n.rep_offset == u32::MAX) && (n.child[0] & n.child[1]) == u32::MAX;

            for (hot_dir, &m_dir) in dir_masks.iter().enumerate() {
                if m_dir == 0 {
                    continue;
                }
                let cold_dir = hot_dir ^ 1;
                let hot_child = n.child[hot_dir];
                let cold_child = n.child[cold_dir];
                let hot_pm = load_f64x8(&n.hot_p_mult[hot_dir], 0);
                let hot_d = load_f64x8(&n.hot_delta[hot_dir], 0);
                let z_cold = n.r_child[cold_dir];
                let cold_z_zero = ((n.flags >> (2 + cold_dir)) & 1) != 0;

                if two_leaf_unrep {
                    let mut b_val = _mm512_mul_pd(
                        _mm512_mul_pd(p_node, hot_pm),
                        _mm512_set1_pd(n.leaf_val[hot_dir]),
                    );
                    let mut phi_delta = hsum8_exact(_mm512_mul_pd(hot_d, b_val));
                    if !cold_z_zero {
                        let pvz =
                            _mm512_mul_pd(p_node, _mm512_set1_pd(n.leaf_val[cold_dir] * z_cold));
                        b_val = _mm512_add_pd(b_val, _mm512_mul_pd(pvz, omu));
                        phi_delta -= hsum8_exact(pvz);
                    }
                    let mut mm = m_dir;
                    while mm != 0 {
                        let r = mm.trailing_zeros() as usize;
                        mm &= mm - 1;
                        b_outs[r] = b_val;
                        phi_outs[r][out_idx] += phi_delta;
                    }
                    continue;
                }

                let mut phi_deltas = [0.0_f64; 4];
                if hot_child == u32::MAX {
                    let b_hot = _mm512_mul_pd(
                        _mm512_mul_pd(p_node, hot_pm),
                        _mm512_set1_pd(n.leaf_val[hot_dir]),
                    );
                    let d_hot = hsum8_exact(_mm512_mul_pd(hot_d, b_hot));
                    let mut mm = m_dir;
                    while mm != 0 {
                        let r = mm.trailing_zeros() as usize;
                        mm &= mm - 1;
                        b_outs[r] = b_hot;
                        phi_deltas[r] = d_hot;
                    }
                } else {
                    let p_child = _mm512_mul_pd(p_node, hot_pm);
                    eval_hot_batch4_nq8::<NQ, LOCAL_OUT, HAS_REP>(
                        ctx,
                        hot_child as usize,
                        m_dir,
                        feat_o,
                        p_child,
                        b_outs,
                        phi_outs,
                    );
                    let mut mm = m_dir;
                    while mm != 0 {
                        let r = mm.trailing_zeros() as usize;
                        mm &= mm - 1;
                        phi_deltas[r] = hsum8_exact(_mm512_mul_pd(hot_d, b_outs[r]));
                    }
                }

                if cold_z_zero {
                    let mut mm = m_dir;
                    while mm != 0 {
                        let r = mm.trailing_zeros() as usize;
                        mm &= mm - 1;
                        phi_outs[r][out_idx] += phi_deltas[r];
                    }
                    continue;
                }

                let cold_feat_o = if HAS_REP {
                    feat_o & !(1u64 << lf)
                } else {
                    feat_o
                };

                if !HAS_REP || n.rep_offset == u32::MAX {
                    if cold_child == u32::MAX {
                        let pvz =
                            _mm512_mul_pd(p_node, _mm512_set1_pd(n.leaf_val[cold_dir] * z_cold));
                        let b_cl = _mm512_mul_pd(pvz, omu);
                        let sub_d = hsum8_exact(pvz);
                        let mut mm = m_dir;
                        while mm != 0 {
                            let r = mm.trailing_zeros() as usize;
                            mm &= mm - 1;
                            b_outs[r] = _mm512_add_pd(b_outs[r], b_cl);
                            phi_deltas[r] -= sub_d;
                        }
                    } else {
                        let p_child =
                            _mm512_mul_pd(_mm512_mul_pd(p_node, _mm512_set1_pd(z_cold)), omu);
                        let mut b_cold = [_mm512_setzero_pd(); 4];
                        eval_hot_batch4_nq8::<NQ, LOCAL_OUT, HAS_REP>(
                            ctx,
                            cold_child as usize,
                            m_dir,
                            cold_feat_o,
                            p_child,
                            &mut b_cold,
                            phi_outs,
                        );
                        let neg_inv = load_f64x8(&ctx.rule.neg_inv_one_minus_u, 0);
                        let mut mm = m_dir;
                        while mm != 0 {
                            let r = mm.trailing_zeros() as usize;
                            mm &= mm - 1;
                            phi_deltas[r] += hsum8_exact(_mm512_mul_pd(neg_inv, b_cold[r]));
                            b_outs[r] = _mm512_add_pd(b_outs[r], b_cold[r]);
                        }
                    }
                } else {
                    let off = n.rep_offset as usize;
                    let z_new = ctx.rep_cold_quad[off] * z_cold;
                    let cps = load_f64x8(ctx.rep_cold_quad, off + 1);
                    let dc = load_f64x8(ctx.rep_cold_quad, off + 1 + NQ);
                    if cold_child == u32::MAX {
                        let b_cl = _mm512_mul_pd(
                            _mm512_mul_pd(p_node, _mm512_set1_pd(z_new * n.leaf_val[cold_dir])),
                            cps,
                        );
                        let add_d = hsum8_exact(_mm512_mul_pd(dc, b_cl));
                        let mut mm = m_dir;
                        while mm != 0 {
                            let r = mm.trailing_zeros() as usize;
                            mm &= mm - 1;
                            phi_deltas[r] += add_d;
                            b_outs[r] = _mm512_add_pd(b_outs[r], b_cl);
                        }
                    } else {
                        let p_child =
                            _mm512_mul_pd(_mm512_mul_pd(p_node, _mm512_set1_pd(z_new)), cps);
                        let mut b_cold = [_mm512_setzero_pd(); 4];
                        eval_hot_batch4_nq8::<NQ, LOCAL_OUT, true>(
                            ctx,
                            cold_child as usize,
                            m_dir,
                            cold_feat_o,
                            p_child,
                            &mut b_cold,
                            phi_outs,
                        );
                        let mut mm = m_dir;
                        while mm != 0 {
                            let r = mm.trailing_zeros() as usize;
                            mm &= mm - 1;
                            phi_deltas[r] += hsum8_exact(_mm512_mul_pd(dc, b_cold[r]));
                            b_outs[r] = _mm512_add_pd(b_outs[r], b_cold[r]);
                        }
                    }
                }

                let mut mm = m_dir;
                while mm != 0 {
                    let r = mm.trailing_zeros() as usize;
                    mm &= mm - 1;
                    phi_outs[r][out_idx] += phi_deltas[r];
                }
            }
        }

        #[allow(clippy::too_many_arguments)]
        #[target_feature(enable = "avx512f,avx512vl,avx512dq")]
        pub(in crate::kernels::shap_simd) fn eval_linear_hot_tree_batch4<const NQ: usize>(
            nodes: &[LinearSimdNode<NQ>],
            rep_cold_quad: &[f64],
            self_nested_mask: u64,
            rule: &FixedGlSimdRule<NQ>,
            x_local_batch4: &[[f64; 4]],
            local_out: bool,
            phi_outs: &mut [&mut [f64]; 4],
        ) {
            if nodes.is_empty() {
                return;
            }
            if NQ == 8 {
                let ctx = HotBatch4Ctx512 {
                    nodes,
                    rep_cold_quad,
                    rule,
                    x_local_batch4,
                };
                let p_root = load_f64x8(&rule.w, 0);
                let mut b_roots = [_mm512_setzero_pd(); 4];
                match (local_out, self_nested_mask != 0) {
                    (false, false) => eval_hot_batch4_nq8::<NQ, false, false>(
                        &ctx,
                        0,
                        0x0F,
                        u64::MAX,
                        p_root,
                        &mut b_roots,
                        phi_outs,
                    ),
                    (false, true) => eval_hot_batch4_nq8::<NQ, false, true>(
                        &ctx,
                        0,
                        0x0F,
                        u64::MAX,
                        p_root,
                        &mut b_roots,
                        phi_outs,
                    ),
                    (true, false) => eval_hot_batch4_nq8::<NQ, true, false>(
                        &ctx,
                        0,
                        0x0F,
                        u64::MAX,
                        p_root,
                        &mut b_roots,
                        phi_outs,
                    ),
                    (true, true) => eval_hot_batch4_nq8::<NQ, true, true>(
                        &ctx,
                        0,
                        0x0F,
                        u64::MAX,
                        p_root,
                        &mut b_roots,
                        phi_outs,
                    ),
                }
            } else {
                avx2::eval_linear_hot_tree_batch4::<NQ>(
                    nodes,
                    rep_cold_quad,
                    self_nested_mask,
                    rule,
                    x_local_batch4,
                    local_out,
                    phi_outs,
                );
            }
        }

        // --- General-NQ Quadrature Primitives (8-wide ZMM + hardware masked tail) ---

        #[target_feature(enable = "avx512f,avx512vl,avx512dq")]
        pub(in crate::kernels::shap_simd) fn quad_hadamard_into(
            dst: &mut [f64],
            a: &[f64],
            b: &[f64],
        ) {
            let n = dst.len();
            let mut i = 0usize;
            while i + 8 <= n {
                store_f64x8(dst, i, _mm512_mul_pd(load_f64x8(a, i), load_f64x8(b, i)));
                i += 8;
            }
            let rem = n - i;
            if rem > 0 {
                let prod = _mm512_mul_pd(maskz_load_f64x8(a, i, rem), maskz_load_f64x8(b, i, rem));
                store_f64x8_tail(dst, i, rem, prod);
            }
        }

        #[target_feature(enable = "avx512f,avx512vl,avx512dq")]
        pub(in crate::kernels::shap_simd) fn quad_scale_mul_into(
            dst: &mut [f64],
            p: &[f64],
            scalar: f64,
            scale_vec: &[f64],
        ) {
            let n = dst.len();
            let sv = _mm512_set1_pd(scalar);
            let mut i = 0usize;
            while i + 8 <= n {
                let prod = _mm512_mul_pd(
                    _mm512_mul_pd(load_f64x8(p, i), sv),
                    load_f64x8(scale_vec, i),
                );
                store_f64x8(dst, i, prod);
                i += 8;
            }
            let rem = n - i;
            if rem > 0 {
                let prod = _mm512_mul_pd(
                    _mm512_mul_pd(maskz_load_f64x8(p, i, rem), sv),
                    maskz_load_f64x8(scale_vec, i, rem),
                );
                store_f64x8_tail(dst, i, rem, prod);
            }
        }

        #[target_feature(enable = "avx512f,avx512vl,avx512dq")]
        pub(in crate::kernels::shap_simd) fn quad_scale_into(
            dst: &mut [f64],
            alpha: f64,
            src: &[f64],
        ) {
            let n = dst.len();
            let av = _mm512_set1_pd(alpha);
            let mut i = 0usize;
            while i + 8 <= n {
                store_f64x8(dst, i, _mm512_mul_pd(load_f64x8(src, i), av));
                i += 8;
            }
            let rem = n - i;
            if rem > 0 {
                let prod = _mm512_mul_pd(maskz_load_f64x8(src, i, rem), av);
                store_f64x8_tail(dst, i, rem, prod);
            }
        }

        #[target_feature(enable = "avx512f,avx512vl,avx512dq")]
        pub(in crate::kernels::shap_simd) fn quad_add_in_place(dst: &mut [f64], rhs: &[f64]) {
            let n = dst.len();
            let mut i = 0usize;
            while i + 8 <= n {
                store_f64x8(
                    dst,
                    i,
                    _mm512_add_pd(load_f64x8(dst, i), load_f64x8(rhs, i)),
                );
                i += 8;
            }
            let rem = n - i;
            if rem > 0 {
                let sum =
                    _mm512_add_pd(maskz_load_f64x8(dst, i, rem), maskz_load_f64x8(rhs, i, rem));
                store_f64x8_tail(dst, i, rem, sum);
            }
        }

        #[target_feature(enable = "avx512f,avx512vl,avx512dq")]
        pub(in crate::kernels::shap_simd) fn quad_dot_checked(
            delta: &[f64],
            b: &[f64],
        ) -> Result<f64> {
            let n = delta.len();
            let mut acc8 = _mm512_setzero_pd();
            let mut i = 0usize;
            while i + 8 <= n {
                acc8 = _mm512_add_pd(acc8, _mm512_mul_pd(load_f64x8(delta, i), load_f64x8(b, i)));
                i += 8;
            }
            let mut sum = hsum8_exact(acc8);
            while i < n {
                sum += delta[i] * b[i];
                i += 1;
            }
            if sum.is_finite() {
                Ok(sum)
            } else {
                dot(delta, b)
            }
        }

        // --- (b) Output-Vectorized `[q * k_dim + k]` Helpers & Oblivious VL (K=7 in 1 0x7F ZMM!) ---

        #[inline]
        #[target_feature(enable = "avx512f,avx512vl,avx512dq")]
        fn axpy_k_512(alpha: f64, src: &[f64], dst: &mut [f64], k_dim: usize) {
            match k_dim {
                2 => {
                    let r =
                        _mm_fmadd_pd(_mm_set1_pd(alpha), load_f64x2(src, 0), load_f64x2(dst, 0));
                    store_f64x2(dst, 0, r);
                }
                3 => {
                    let r = _mm256_fmadd_pd(
                        _mm256_set1_pd(alpha),
                        maskz_load_f64x4(src, 0, 3),
                        maskz_load_f64x4(dst, 0, 3),
                    );
                    store_f64x4_tail(dst, 0, 3, r);
                }
                4 => {
                    let r = _mm256_fmadd_pd(
                        _mm256_set1_pd(alpha),
                        load_f64x4(src, 0),
                        load_f64x4(dst, 0),
                    );
                    store_f64x4(dst, 0, r);
                }
                7 => {
                    let r = _mm512_fmadd_pd(
                        _mm512_set1_pd(alpha),
                        maskz_load_f64x8(src, 0, 7),
                        maskz_load_f64x8(dst, 0, 7),
                    );
                    store_f64x8_tail(dst, 0, 7, r);
                }
                _ => {
                    let av = _mm512_set1_pd(alpha);
                    let mut k = 0usize;
                    while k + 8 <= k_dim {
                        store_f64x8(
                            dst,
                            k,
                            _mm512_fmadd_pd(av, load_f64x8(src, k), load_f64x8(dst, k)),
                        );
                        k += 8;
                    }
                    let rem = k_dim - k;
                    if rem > 0 {
                        let r = _mm512_fmadd_pd(
                            av,
                            maskz_load_f64x8(src, k, rem),
                            maskz_load_f64x8(dst, k, rem),
                        );
                        store_f64x8_tail(dst, k, rem, r);
                    }
                }
            }
        }

        #[inline]
        #[target_feature(enable = "avx512f,avx512vl,avx512dq")]
        fn lincomb2_k_512(a: f64, va: &[f64], b: f64, vb: &[f64], dst: &mut [f64], k_dim: usize) {
            match k_dim {
                2 => {
                    let r = _mm_fmadd_pd(
                        _mm_set1_pd(b),
                        load_f64x2(vb, 0),
                        _mm_mul_pd(_mm_set1_pd(a), load_f64x2(va, 0)),
                    );
                    store_f64x2(dst, 0, r);
                }
                3 => {
                    let r = _mm256_fmadd_pd(
                        _mm256_set1_pd(b),
                        maskz_load_f64x4(vb, 0, 3),
                        _mm256_mul_pd(_mm256_set1_pd(a), maskz_load_f64x4(va, 0, 3)),
                    );
                    store_f64x4_tail(dst, 0, 3, r);
                }
                4 => {
                    let r = _mm256_fmadd_pd(
                        _mm256_set1_pd(b),
                        load_f64x4(vb, 0),
                        _mm256_mul_pd(_mm256_set1_pd(a), load_f64x4(va, 0)),
                    );
                    store_f64x4(dst, 0, r);
                }
                7 => {
                    let r = _mm512_fmadd_pd(
                        _mm512_set1_pd(b),
                        maskz_load_f64x8(vb, 0, 7),
                        _mm512_mul_pd(_mm512_set1_pd(a), maskz_load_f64x8(va, 0, 7)),
                    );
                    store_f64x8_tail(dst, 0, 7, r);
                }
                _ => {
                    let av = _mm512_set1_pd(a);
                    let bv = _mm512_set1_pd(b);
                    let mut k = 0usize;
                    while k + 8 <= k_dim {
                        let r = _mm512_fmadd_pd(
                            bv,
                            load_f64x8(vb, k),
                            _mm512_mul_pd(av, load_f64x8(va, k)),
                        );
                        store_f64x8(dst, k, r);
                        k += 8;
                    }
                    let rem = k_dim - k;
                    if rem > 0 {
                        let r = _mm512_fmadd_pd(
                            bv,
                            maskz_load_f64x8(vb, k, rem),
                            _mm512_mul_pd(av, maskz_load_f64x8(va, k, rem)),
                        );
                        store_f64x8_tail(dst, k, rem, r);
                    }
                }
            }
        }

        #[target_feature(enable = "avx512f,avx512vl,avx512dq")]
        pub(in crate::kernels::shap_simd) fn vec_outer_init(
            p_scaled: &[f64],
            v_leaf: &[f64],
            nq: usize,
            k_dim: usize,
            b_out: &mut [f64],
        ) {
            match k_dim {
                2 => {
                    let v0 = load_f64x2(v_leaf, 0);
                    for (q, &ps) in p_scaled[..nq].iter().enumerate() {
                        store_f64x2(b_out, q * 2, _mm_mul_pd(_mm_set1_pd(ps), v0));
                    }
                }
                3 => {
                    let v0 = maskz_load_f64x4(v_leaf, 0, 3);
                    for (q, &ps) in p_scaled[..nq].iter().enumerate() {
                        store_f64x4_tail(b_out, q * 3, 3, _mm256_mul_pd(_mm256_set1_pd(ps), v0));
                    }
                }
                4 => {
                    let v0 = load_f64x4(v_leaf, 0);
                    for (q, &ps) in p_scaled[..nq].iter().enumerate() {
                        store_f64x4(b_out, q * 4, _mm256_mul_pd(_mm256_set1_pd(ps), v0));
                    }
                }
                7 => {
                    let v0 = maskz_load_f64x8(v_leaf, 0, 7);
                    for (q, &ps) in p_scaled[..nq].iter().enumerate() {
                        store_f64x8_tail(b_out, q * 7, 7, _mm512_mul_pd(_mm512_set1_pd(ps), v0));
                    }
                }
                _ => {
                    for (q, &ps) in p_scaled[..nq].iter().enumerate() {
                        quad_scale_into(
                            &mut b_out[q * k_dim..(q + 1) * k_dim],
                            ps,
                            &v_leaf[..k_dim],
                        );
                    }
                }
            }
        }

        #[target_feature(enable = "avx512f,avx512vl,avx512dq")]
        pub(in crate::kernels::shap_simd) fn vec_contract_quad_add(
            delta: &[f64],
            b_qk: &[f64],
            nq: usize,
            k_dim: usize,
            phi_k: &mut [f64],
        ) -> Result<()> {
            if nq == 0 || k_dim == 0 {
                return Ok(());
            }
            match k_dim {
                7 => {
                    let mut acc =
                        _mm512_mul_pd(_mm512_set1_pd(delta[0]), maskz_load_f64x8(b_qk, 0, 7));
                    for (q, &dq) in delta[..nq].iter().enumerate().skip(1) {
                        acc = _mm512_fmadd_pd(
                            _mm512_set1_pd(dq),
                            maskz_load_f64x8(b_qk, q * 7, 7),
                            acc,
                        );
                    }
                    let mut tmp = [0.0_f64; 8];
                    store_f64x8(&mut tmp, 0, acc);
                    if !tmp[..7].iter().all(|v| v.is_finite()) {
                        return scalar::vec_contract_quad_add_fallback(delta, b_qk, nq, 7, phi_k);
                    }
                    let updated = _mm512_add_pd(maskz_load_f64x8(phi_k, 0, 7), acc);
                    store_f64x8_tail(phi_k, 0, 7, updated);
                    Ok(())
                }
                4 => {
                    let mut acc = _mm256_mul_pd(_mm256_set1_pd(delta[0]), load_f64x4(b_qk, 0));
                    for (q, &dq) in delta[..nq].iter().enumerate().skip(1) {
                        acc = _mm256_fmadd_pd(_mm256_set1_pd(dq), load_f64x4(b_qk, q * 4), acc);
                    }
                    let mut tmp = [0.0_f64; 4];
                    store_f64x4(&mut tmp, 0, acc);
                    if !tmp.iter().all(|v| v.is_finite()) {
                        return scalar::vec_contract_quad_add_fallback(delta, b_qk, nq, 4, phi_k);
                    }
                    store_f64x4(phi_k, 0, _mm256_add_pd(load_f64x4(phi_k, 0), acc));
                    Ok(())
                }
                3 => {
                    let mut acc =
                        _mm256_mul_pd(_mm256_set1_pd(delta[0]), maskz_load_f64x4(b_qk, 0, 3));
                    for (q, &dq) in delta[..nq].iter().enumerate().skip(1) {
                        acc = _mm256_fmadd_pd(
                            _mm256_set1_pd(dq),
                            maskz_load_f64x4(b_qk, q * 3, 3),
                            acc,
                        );
                    }
                    let mut tmp = [0.0_f64; 4];
                    store_f64x4(&mut tmp, 0, acc);
                    if !tmp[..3].iter().all(|v| v.is_finite()) {
                        return scalar::vec_contract_quad_add_fallback(delta, b_qk, nq, 3, phi_k);
                    }
                    store_f64x4_tail(
                        phi_k,
                        0,
                        3,
                        _mm256_add_pd(maskz_load_f64x4(phi_k, 0, 3), acc),
                    );
                    Ok(())
                }
                2 => {
                    let mut acc = _mm_mul_pd(_mm_set1_pd(delta[0]), load_f64x2(b_qk, 0));
                    for (q, &dq) in delta[..nq].iter().enumerate().skip(1) {
                        acc = _mm_fmadd_pd(_mm_set1_pd(dq), load_f64x2(b_qk, q * 2), acc);
                    }
                    let mut tmp = [0.0_f64; 2];
                    store_f64x2(&mut tmp, 0, acc);
                    if !(tmp[0].is_finite() && tmp[1].is_finite()) {
                        return scalar::vec_contract_quad_add_fallback(delta, b_qk, nq, 2, phi_k);
                    }
                    store_f64x2(phi_k, 0, _mm_add_pd(load_f64x2(phi_k, 0), acc));
                    Ok(())
                }
                _ => {
                    let mut k = 0usize;
                    while k + 8 <= k_dim {
                        let mut acc = _mm512_mul_pd(_mm512_set1_pd(delta[0]), load_f64x8(b_qk, k));
                        for (q, &dq) in delta[..nq].iter().enumerate().skip(1) {
                            acc = _mm512_fmadd_pd(
                                _mm512_set1_pd(dq),
                                load_f64x8(b_qk, q * k_dim + k),
                                acc,
                            );
                        }
                        let mut tmp = [0.0_f64; 8];
                        store_f64x8(&mut tmp, 0, acc);
                        if !tmp.iter().all(|v| v.is_finite()) {
                            return vec_contract_quad_add_tail_fallback_512(
                                delta, b_qk, nq, k_dim, k, phi_k,
                            );
                        }
                        store_f64x8(phi_k, k, _mm512_add_pd(load_f64x8(phi_k, k), acc));
                        k += 8;
                    }
                    let rem = k_dim - k;
                    if rem > 0 {
                        let mut acc =
                            _mm512_mul_pd(_mm512_set1_pd(delta[0]), maskz_load_f64x8(b_qk, k, rem));
                        for (q, &dq) in delta[..nq].iter().enumerate().skip(1) {
                            acc = _mm512_fmadd_pd(
                                _mm512_set1_pd(dq),
                                maskz_load_f64x8(b_qk, q * k_dim + k, rem),
                                acc,
                            );
                        }
                        let mut tmp = [0.0_f64; 8];
                        store_f64x8(&mut tmp, 0, acc);
                        if !tmp[..rem].iter().all(|v| v.is_finite()) {
                            return vec_contract_quad_add_tail_fallback_512(
                                delta, b_qk, nq, k_dim, k, phi_k,
                            );
                        }
                        store_f64x8_tail(
                            phi_k,
                            k,
                            rem,
                            _mm512_add_pd(maskz_load_f64x8(phi_k, k, rem), acc),
                        );
                    }
                    Ok(())
                }
            }
        }

        #[cold]
        #[inline(never)]
        fn vec_contract_quad_add_tail_fallback_512(
            delta: &[f64],
            b_qk: &[f64],
            nq: usize,
            k_dim: usize,
            start_k: usize,
            phi_k: &mut [f64],
        ) -> Result<()> {
            let mut col_stack = [0.0_f64; 64];
            let mut col_heap = Vec::new();
            let col: &mut [f64] = if nq <= 64 {
                &mut col_stack[..nq]
            } else {
                col_heap.resize(nq, 0.0);
                &mut col_heap[..nq]
            };
            for (k, phi_slot) in phi_k[..k_dim].iter_mut().enumerate().skip(start_k) {
                for q in 0..nq {
                    col[q] = b_qk[q * k_dim + k];
                }
                *phi_slot += dot(&delta[..nq], col)?;
            }
            Ok(())
        }

        #[allow(clippy::too_many_arguments)]
        #[target_feature(enable = "avx512f,avx512vl,avx512dq")]
        fn eval_oblivious_vec_cold<const NQ: usize, const CONDITIONED: bool>(
            view: &ObliviousLinearSimdView<'_>,
            k_dim: usize,
            num_internal: usize,
            level_go_left: &[bool; 16],
            rule: &FixedGlSimdRule<NQ>,
            cond: ShapFeatureCond,
            lvl: usize,
            u: usize,
            dir: usize,
            child_u: usize,
            z_e: f64,
            p_parent: &[f64; NQ],
            b_out: &mut [f64],
            b_aux: &mut [f64],
            feat_o: u64,
            phi_local: &mut [f64],
            err_slot: &mut Option<ArborError>,
        ) -> bool {
            let k_nq = NQ * k_dim;
            let z_zero_bit = if dir == 0 {
                OBLIVIOUS_EDGE_FLAG_LEFT_Z_ZERO
            } else {
                OBLIVIOUS_EDGE_FLAG_RIGHT_Z_ZERO
            };
            if (view.node_flags[u] & z_zero_bit) != 0 {
                b_out[..k_nq].fill(0.0);
                return true;
            }
            if lvl + 1 == view.depth {
                let lid = child_u - num_internal;
                let v_slice = &view.leaf_values[lid * k_dim..(lid + 1) * k_dim];
                let mut p_s = [0.0_f64; NQ];
                for q in 0..NQ {
                    p_s[q] = p_parent[q] * z_e;
                }
                vec_outer_init(&p_s, v_slice, NQ, k_dim, b_out);
                true
            } else {
                let mut p_child = [0.0_f64; NQ];
                for q in 0..NQ {
                    p_child[q] = p_parent[q] * z_e;
                }
                eval_oblivious_vec_node::<NQ, CONDITIONED>(
                    view,
                    k_dim,
                    num_internal,
                    level_go_left,
                    rule,
                    cond,
                    lvl + 1,
                    child_u,
                    &p_child,
                    b_out,
                    b_aux,
                    feat_o,
                    phi_local,
                    err_slot,
                )
            }
        }

        #[allow(clippy::too_many_arguments)]
        #[target_feature(enable = "avx512f,avx512vl,avx512dq")]
        fn eval_oblivious_vec_node<const NQ: usize, const CONDITIONED: bool>(
            view: &ObliviousLinearSimdView<'_>,
            k_dim: usize,
            num_internal: usize,
            level_go_left: &[bool; 16],
            rule: &FixedGlSimdRule<NQ>,
            cond: ShapFeatureCond,
            lvl: usize,
            u: usize,
            p_node: &[f64; NQ],
            b_out: &mut [f64],
            b_aux: &mut [f64],
            feat_o: u64,
            phi_local: &mut [f64],
            err_slot: &mut Option<ArborError>,
        ) -> bool {
            let k_nq = NQ * k_dim;
            let go_left = level_go_left[lvl];
            let lf = view.level_local_feat[lvl];
            let left_u = 2 * u + 1;
            let right_u = 2 * u + 2;
            let children_are_leaves = lvl + 1 == view.depth;

            if CONDITIONED {
                match cond {
                    ShapFeatureCond::InS(cf) if cf == lf => {
                        let child_u = if go_left { left_u } else { right_u };
                        if children_are_leaves {
                            let lid = child_u - num_internal;
                            let v_slice = &view.leaf_values[lid * k_dim..(lid + 1) * k_dim];
                            vec_outer_init(p_node, v_slice, NQ, k_dim, b_out);
                            return true;
                        }
                        return eval_oblivious_vec_node::<NQ, CONDITIONED>(
                            view,
                            k_dim,
                            num_internal,
                            level_go_left,
                            rule,
                            cond,
                            lvl + 1,
                            child_u,
                            p_node,
                            b_out,
                            b_aux,
                            feat_o,
                            phi_local,
                            err_slot,
                        );
                    }
                    ShapFeatureCond::NotInS(cf) if cf == lf => {
                        let (b_second, b_next_aux) = b_aux.split_at_mut(k_nq);
                        let z_l = view.r_left[u];
                        if z_l == 0.0 {
                            b_out[..k_nq].fill(0.0);
                        } else if children_are_leaves {
                            let lid = left_u - num_internal;
                            let v_slice = &view.leaf_values[lid * k_dim..(lid + 1) * k_dim];
                            let mut p_s = [0.0_f64; NQ];
                            for q in 0..NQ {
                                p_s[q] = p_node[q] * z_l;
                            }
                            vec_outer_init(&p_s, v_slice, NQ, k_dim, b_out);
                        } else {
                            let mut p_child = [0.0_f64; NQ];
                            for q in 0..NQ {
                                p_child[q] = p_node[q] * z_l;
                            }
                            if !eval_oblivious_vec_node::<NQ, CONDITIONED>(
                                view,
                                k_dim,
                                num_internal,
                                level_go_left,
                                rule,
                                cond,
                                lvl + 1,
                                left_u,
                                &p_child,
                                b_out,
                                b_next_aux,
                                feat_o,
                                phi_local,
                                err_slot,
                            ) {
                                return false;
                            }
                        }
                        let z_r = view.r_right[u];
                        if z_r != 0.0 {
                            if children_are_leaves {
                                let lid = right_u - num_internal;
                                let v_slice = &view.leaf_values[lid * k_dim..(lid + 1) * k_dim];
                                for q in 0..NQ {
                                    axpy_k_512(
                                        p_node[q] * z_r,
                                        v_slice,
                                        &mut b_out[q * k_dim..(q + 1) * k_dim],
                                        k_dim,
                                    );
                                }
                            } else {
                                let mut p_child = [0.0_f64; NQ];
                                for q in 0..NQ {
                                    p_child[q] = p_node[q] * z_r;
                                }
                                if !eval_oblivious_vec_node::<NQ, CONDITIONED>(
                                    view,
                                    k_dim,
                                    num_internal,
                                    level_go_left,
                                    rule,
                                    cond,
                                    lvl + 1,
                                    right_u,
                                    &p_child,
                                    b_second,
                                    b_next_aux,
                                    feat_o,
                                    phi_local,
                                    err_slot,
                                ) {
                                    return false;
                                }
                                quad_add_in_place(&mut b_out[..k_nq], &b_second[..k_nq]);
                            }
                        }
                        return true;
                    }
                    _ => {}
                }
            }

            let lf_usize = lf as usize;
            let (b_second, b_next_aux) = b_aux.split_at_mut(k_nq);

            if ((feat_o >> lf_usize) & 1) != 0 {
                let phi_base = lf_usize * k_dim;
                let (hot_dir, hot_u, cold_dir, cold_u, z_cold) = if go_left {
                    (0usize, left_u, 1usize, right_u, view.r_right[u])
                } else {
                    (1usize, right_u, 0usize, left_u, view.r_left[u])
                };
                let base = (u * 2 + hot_dir) * (2 * NQ);
                let p_mult = &view.hot_quad[base..base + NQ];
                let delta_hot = &view.hot_quad[base + NQ..base + 2 * NQ];
                let cold_z_zero_bit = if cold_dir == 0 {
                    OBLIVIOUS_EDGE_FLAG_LEFT_Z_ZERO
                } else {
                    OBLIVIOUS_EDGE_FLAG_RIGHT_Z_ZERO
                };
                let cold_z_zero = (view.node_flags[u] & cold_z_zero_bit) != 0;

                if children_are_leaves {
                    let mut p_hot = [0.0_f64; NQ];
                    for q in 0..NQ {
                        p_hot[q] = p_node[q] * p_mult[q];
                    }
                    let c_hot = scalar::contract_quad_exact::<NQ>(delta_hot, &p_hot);
                    let v_hot = &view.leaf_values
                        [(hot_u - num_internal) * k_dim..(hot_u - num_internal + 1) * k_dim];
                    let phi_k = &mut phi_local[phi_base..phi_base + k_dim];

                    if cold_z_zero {
                        let ok =
                            c_hot.is_finite() && v_hot.iter().all(|&v| (c_hot * v).is_finite());
                        if ok {
                            axpy_k_512(c_hot, v_hot, phi_k, k_dim);
                            vec_outer_init(&p_hot, v_hot, NQ, k_dim, b_out);
                            return true;
                        }
                        let zero_ac = [0.0_f64; NQ];
                        if let Err(e) = scalar::oblivious_penultimate_fallback::<NQ>(
                            &p_hot, delta_hot, v_hot, false, &zero_ac, delta_hot, v_hot, k_dim,
                            b_out, phi_k,
                        ) {
                            *err_slot = Some(e);
                            return false;
                        }
                        return true;
                    }

                    let v_cold = &view.leaf_values
                        [(cold_u - num_internal) * k_dim..(cold_u - num_internal + 1) * k_dim];
                    let rep_off = view.rep_offset[u];
                    let (c_cold, ac, delta_cold): (f64, [f64; NQ], &[f64]) = if rep_off == u32::MAX
                    {
                        let c_cold = -(z_cold * scalar::sum_quad_exact::<NQ>(p_node));
                        let mut ac = [0.0_f64; NQ];
                        for q in 0..NQ {
                            ac[q] = (p_node[q] * z_cold) * rule.one_minus_u[q];
                        }
                        (c_cold, ac, &rule.neg_inv_one_minus_u)
                    } else {
                        let off = rep_off as usize;
                        let z_new = view.rep_cold_quad[off] * z_cold;
                        let cold_p_scale = &view.rep_cold_quad[off + 1..off + 1 + NQ];
                        let delta_cold = &view.rep_cold_quad[off + 1 + NQ..off + 1 + 2 * NQ];
                        let mut ac = [0.0_f64; NQ];
                        for q in 0..NQ {
                            ac[q] = (p_node[q] * z_new) * cold_p_scale[q];
                        }
                        let c_cold = scalar::contract_quad_exact::<NQ>(delta_cold, &ac);
                        (c_cold, ac, delta_cold)
                    };

                    let ok = c_hot.is_finite()
                        && c_cold.is_finite()
                        && v_hot
                            .iter()
                            .zip(v_cold)
                            .all(|(&vh, &vc)| (c_hot * vh + c_cold * vc).is_finite());
                    if ok {
                        axpy_k_512(c_hot, v_hot, phi_k, k_dim);
                        axpy_k_512(c_cold, v_cold, phi_k, k_dim);
                        for q in 0..NQ {
                            lincomb2_k_512(
                                p_hot[q],
                                v_hot,
                                ac[q],
                                v_cold,
                                &mut b_out[q * k_dim..(q + 1) * k_dim],
                                k_dim,
                            );
                        }
                        return true;
                    }
                    if let Err(e) = scalar::oblivious_penultimate_fallback::<NQ>(
                        &p_hot, delta_hot, v_hot, true, &ac, delta_cold, v_cold, k_dim, b_out,
                        phi_k,
                    ) {
                        *err_slot = Some(e);
                        return false;
                    }
                    return true;
                }

                let mut p_child = [0.0_f64; NQ];
                for q in 0..NQ {
                    p_child[q] = p_node[q] * p_mult[q];
                }
                if !eval_oblivious_vec_node::<NQ, CONDITIONED>(
                    view,
                    k_dim,
                    num_internal,
                    level_go_left,
                    rule,
                    cond,
                    lvl + 1,
                    hot_u,
                    &p_child,
                    b_out,
                    b_next_aux,
                    feat_o,
                    phi_local,
                    err_slot,
                ) {
                    return false;
                }
                if let Err(e) = vec_contract_quad_add(
                    delta_hot,
                    b_out,
                    NQ,
                    k_dim,
                    &mut phi_local[phi_base..phi_base + k_dim],
                ) {
                    *err_slot = Some(e);
                    return false;
                }

                if cold_z_zero {
                    return true;
                }

                let cold_feat_o = feat_o & !(1u64 << lf_usize);
                let rep_off = view.rep_offset[u];
                let delta_cold: &[f64] = if rep_off == u32::MAX {
                    for q in 0..NQ {
                        p_child[q] = (p_node[q] * z_cold) * rule.one_minus_u[q];
                    }
                    &rule.neg_inv_one_minus_u
                } else {
                    let off = rep_off as usize;
                    let z_new = view.rep_cold_quad[off] * z_cold;
                    let cold_p_scale = &view.rep_cold_quad[off + 1..off + 1 + NQ];
                    for q in 0..NQ {
                        p_child[q] = (p_node[q] * z_new) * cold_p_scale[q];
                    }
                    &view.rep_cold_quad[off + 1 + NQ..off + 1 + 2 * NQ]
                };

                if !eval_oblivious_vec_node::<NQ, CONDITIONED>(
                    view,
                    k_dim,
                    num_internal,
                    level_go_left,
                    rule,
                    cond,
                    lvl + 1,
                    cold_u,
                    &p_child,
                    b_second,
                    b_next_aux,
                    cold_feat_o,
                    phi_local,
                    err_slot,
                ) {
                    return false;
                }
                if let Err(e) = vec_contract_quad_add(
                    delta_cold,
                    b_second,
                    NQ,
                    k_dim,
                    &mut phi_local[phi_base..phi_base + k_dim],
                ) {
                    *err_slot = Some(e);
                    return false;
                }
                quad_add_in_place(&mut b_out[..k_nq], &b_second[..k_nq]);
                true
            } else {
                if !eval_oblivious_vec_cold::<NQ, CONDITIONED>(
                    view,
                    k_dim,
                    num_internal,
                    level_go_left,
                    rule,
                    cond,
                    lvl,
                    u,
                    0,
                    left_u,
                    view.r_left[u],
                    p_node,
                    b_out,
                    b_next_aux,
                    feat_o,
                    phi_local,
                    err_slot,
                ) {
                    return false;
                }
                if !eval_oblivious_vec_cold::<NQ, CONDITIONED>(
                    view,
                    k_dim,
                    num_internal,
                    level_go_left,
                    rule,
                    cond,
                    lvl,
                    u,
                    1,
                    right_u,
                    view.r_right[u],
                    p_node,
                    b_second,
                    b_next_aux,
                    feat_o,
                    phi_local,
                    err_slot,
                ) {
                    return false;
                }
                quad_add_in_place(&mut b_out[..k_nq], &b_second[..k_nq]);
                true
            }
        }

        #[target_feature(enable = "avx512f,avx512vl,avx512dq")]
        pub(in crate::kernels::shap_simd) fn eval_oblivious_linear_vec(
            view: &ObliviousLinearSimdView<'_>,
            k_dim: usize,
            level_go_left: &[bool; 16],
            cond: ShapFeatureCond,
            b_scratch: &mut [f64],
            phi_local: &mut [f64],
        ) -> Result<()> {
            let nq = oblivious_quadrature_order(view.depth);
            let num_internal = (1usize << view.depth) - 1;
            let k_nq = nq * k_dim;
            let (b_root, b_aux) = b_scratch.split_at_mut(k_nq);
            let mut err_slot = None;
            let ok = if matches!(cond, ShapFeatureCond::None) {
                match nq {
                    1 => eval_oblivious_vec_node::<1, false>(
                        view,
                        k_dim,
                        num_internal,
                        level_go_left,
                        &GL_SIMD_1,
                        cond,
                        0,
                        0,
                        &GL_SIMD_1.w,
                        b_root,
                        b_aux,
                        u64::MAX,
                        phi_local,
                        &mut err_slot,
                    ),
                    2 => eval_oblivious_vec_node::<2, false>(
                        view,
                        k_dim,
                        num_internal,
                        level_go_left,
                        &GL_SIMD_2,
                        cond,
                        0,
                        0,
                        &GL_SIMD_2.w,
                        b_root,
                        b_aux,
                        u64::MAX,
                        phi_local,
                        &mut err_slot,
                    ),
                    4 => eval_oblivious_vec_node::<4, false>(
                        view,
                        k_dim,
                        num_internal,
                        level_go_left,
                        &GL_SIMD_4,
                        cond,
                        0,
                        0,
                        &GL_SIMD_4.w,
                        b_root,
                        b_aux,
                        u64::MAX,
                        phi_local,
                        &mut err_slot,
                    ),
                    _ => eval_oblivious_vec_node::<8, false>(
                        view,
                        k_dim,
                        num_internal,
                        level_go_left,
                        &GL_SIMD_8,
                        cond,
                        0,
                        0,
                        &GL_SIMD_8.w,
                        b_root,
                        b_aux,
                        u64::MAX,
                        phi_local,
                        &mut err_slot,
                    ),
                }
            } else {
                match nq {
                    1 => eval_oblivious_vec_node::<1, true>(
                        view,
                        k_dim,
                        num_internal,
                        level_go_left,
                        &GL_SIMD_1,
                        cond,
                        0,
                        0,
                        &GL_SIMD_1.w,
                        b_root,
                        b_aux,
                        u64::MAX,
                        phi_local,
                        &mut err_slot,
                    ),
                    2 => eval_oblivious_vec_node::<2, true>(
                        view,
                        k_dim,
                        num_internal,
                        level_go_left,
                        &GL_SIMD_2,
                        cond,
                        0,
                        0,
                        &GL_SIMD_2.w,
                        b_root,
                        b_aux,
                        u64::MAX,
                        phi_local,
                        &mut err_slot,
                    ),
                    4 => eval_oblivious_vec_node::<4, true>(
                        view,
                        k_dim,
                        num_internal,
                        level_go_left,
                        &GL_SIMD_4,
                        cond,
                        0,
                        0,
                        &GL_SIMD_4.w,
                        b_root,
                        b_aux,
                        u64::MAX,
                        phi_local,
                        &mut err_slot,
                    ),
                    _ => eval_oblivious_vec_node::<8, true>(
                        view,
                        k_dim,
                        num_internal,
                        level_go_left,
                        &GL_SIMD_8,
                        cond,
                        0,
                        0,
                        &GL_SIMD_8.w,
                        b_root,
                        b_aux,
                        u64::MAX,
                        phi_local,
                        &mut err_slot,
                    ),
                }
            };
            if ok {
                Ok(())
            } else {
                Err(err_slot.unwrap_or(ArborError::InvalidData {
                    context: "eval_oblivious_linear_vec_simd",
                    reason: "internal error: missing failure payload".to_string(),
                }))
            }
        }

        #[inline]
        #[target_feature(enable = "avx512f,avx512vl,avx512dq")]
        fn vec_contract_quad_add_bounded(
            delta: &[f64],
            b_qk: &[f64],
            nq: usize,
            k_dim: usize,
            phi_k: &mut [f64],
        ) {
            if nq == 0 || k_dim == 0 {
                return;
            }
            match k_dim {
                7 => {
                    let mut acc =
                        _mm512_mul_pd(_mm512_set1_pd(delta[0]), maskz_load_f64x8(b_qk, 0, 7));
                    for (q, &dq) in delta[..nq].iter().enumerate().skip(1) {
                        acc = _mm512_fmadd_pd(
                            _mm512_set1_pd(dq),
                            maskz_load_f64x8(b_qk, q * 7, 7),
                            acc,
                        );
                    }
                    let updated = _mm512_add_pd(maskz_load_f64x8(phi_k, 0, 7), acc);
                    store_f64x8_tail(phi_k, 0, 7, updated);
                }
                4 => {
                    let mut acc = _mm256_mul_pd(_mm256_set1_pd(delta[0]), load_f64x4(b_qk, 0));
                    for (q, &dq) in delta[..nq].iter().enumerate().skip(1) {
                        acc = _mm256_fmadd_pd(_mm256_set1_pd(dq), load_f64x4(b_qk, q * 4), acc);
                    }
                    store_f64x4(phi_k, 0, _mm256_add_pd(load_f64x4(phi_k, 0), acc));
                }
                3 => {
                    let mut acc =
                        _mm256_mul_pd(_mm256_set1_pd(delta[0]), maskz_load_f64x4(b_qk, 0, 3));
                    for (q, &dq) in delta[..nq].iter().enumerate().skip(1) {
                        acc = _mm256_fmadd_pd(
                            _mm256_set1_pd(dq),
                            maskz_load_f64x4(b_qk, q * 3, 3),
                            acc,
                        );
                    }
                    store_f64x4_tail(
                        phi_k,
                        0,
                        3,
                        _mm256_add_pd(maskz_load_f64x4(phi_k, 0, 3), acc),
                    );
                }
                2 => {
                    let mut acc = _mm_mul_pd(_mm_set1_pd(delta[0]), load_f64x2(b_qk, 0));
                    for (q, &dq) in delta[..nq].iter().enumerate().skip(1) {
                        acc = _mm_fmadd_pd(_mm_set1_pd(dq), load_f64x2(b_qk, q * 2), acc);
                    }
                    store_f64x2(phi_k, 0, _mm_add_pd(load_f64x2(phi_k, 0), acc));
                }
                _ => {
                    let mut k = 0usize;
                    while k + 8 <= k_dim {
                        let mut acc = _mm512_mul_pd(_mm512_set1_pd(delta[0]), load_f64x8(b_qk, k));
                        for (q, &dq) in delta[..nq].iter().enumerate().skip(1) {
                            acc = _mm512_fmadd_pd(
                                _mm512_set1_pd(dq),
                                load_f64x8(b_qk, q * k_dim + k),
                                acc,
                            );
                        }
                        store_f64x8(phi_k, k, _mm512_add_pd(load_f64x8(phi_k, k), acc));
                        k += 8;
                    }
                    let rem = k_dim - k;
                    if rem > 0 {
                        let mut acc =
                            _mm512_mul_pd(_mm512_set1_pd(delta[0]), maskz_load_f64x8(b_qk, k, rem));
                        for (q, &dq) in delta[..nq].iter().enumerate().skip(1) {
                            acc = _mm512_fmadd_pd(
                                _mm512_set1_pd(dq),
                                maskz_load_f64x8(b_qk, q * k_dim + k, rem),
                                acc,
                            );
                        }
                        store_f64x8_tail(
                            phi_k,
                            k,
                            rem,
                            _mm512_add_pd(maskz_load_f64x8(phi_k, k, rem), acc),
                        );
                    }
                }
            }
        }

        /// 64-byte aligned stride-8 local attribution accumulator for `k_dim == 7, depth <= 8`
        /// (`u_t <= 8`, `4 * 8 * 8 = 256` `f64`s = `2 KiB`), eliminating all split stores and
        /// store-to-load forwarding stalls inside AVX-512 oblivious vector-leaf walks.
        #[repr(C, align(64))]
        struct AlignedPhiPad4([[f64; 64]; 4]);

        #[repr(C, align(64))]
        struct AlignedPhiPad1([f64; 64]);

        #[allow(clippy::too_many_arguments)]
        #[target_feature(enable = "avx512f,avx512vl,avx512dq")]
        fn eval_oblivious_k7_pad8_cold<const NQ: usize>(
            view: &ObliviousLinearSimdView<'_>,
            num_internal: usize,
            dir_masks: &[u8; 16],
            rule: &FixedGlSimdRule<NQ>,
            lvl: usize,
            u: usize,
            dir: usize,
            child_u: usize,
            z_e: f64,
            group_mask: u8,
            p_parent: &[f64; NQ],
            b_outs: &mut [[__m512d; NQ]; 4],
            feat_o: u64,
            phi_pad: &mut [[f64; 64]; 4],
        ) {
            let z_zero_bit = if dir == 0 {
                OBLIVIOUS_EDGE_FLAG_LEFT_Z_ZERO
            } else {
                OBLIVIOUS_EDGE_FLAG_RIGHT_Z_ZERO
            };
            if (view.node_flags[u] & z_zero_bit) != 0 {
                let z = [_mm512_setzero_pd(); NQ];
                let mut m = group_mask;
                while m != 0 {
                    let r = m.trailing_zeros() as usize;
                    m &= m - 1;
                    b_outs[r] = z;
                }
                return;
            }
            if lvl + 1 == view.depth {
                let lid = child_u - num_internal;
                let vl = maskz_load_f64x8(view.leaf_values, lid * 7, 7);
                let mut b_leaf = [_mm512_setzero_pd(); NQ];
                for q in 0..NQ {
                    b_leaf[q] = _mm512_mul_pd(_mm512_set1_pd(p_parent[q] * z_e), vl);
                }
                let mut m = group_mask;
                while m != 0 {
                    let r = m.trailing_zeros() as usize;
                    m &= m - 1;
                    b_outs[r] = b_leaf;
                }
            } else {
                let mut p_child = [0.0_f64; NQ];
                for q in 0..NQ {
                    p_child[q] = p_parent[q] * z_e;
                }
                eval_oblivious_k7_pad8_node::<NQ>(
                    view,
                    num_internal,
                    dir_masks,
                    rule,
                    lvl + 1,
                    child_u,
                    group_mask,
                    &p_child,
                    b_outs,
                    feat_o,
                    phi_pad,
                );
            }
        }

        #[allow(clippy::too_many_arguments)]
        #[target_feature(enable = "avx512f,avx512vl,avx512dq")]
        fn eval_oblivious_k7_pad8_node<const NQ: usize>(
            view: &ObliviousLinearSimdView<'_>,
            num_internal: usize,
            dir_masks: &[u8; 16],
            rule: &FixedGlSimdRule<NQ>,
            lvl: usize,
            u: usize,
            group_mask: u8,
            p_node: &[f64; NQ],
            b_outs: &mut [[__m512d; NQ]; 4],
            feat_o: u64,
            phi_pad: &mut [[f64; 64]; 4],
        ) {
            let lf_usize = view.level_local_feat[lvl] as usize;
            let left_u = 2 * u + 1;
            let right_u = 2 * u + 2;
            let children_are_leaves = lvl + 1 == view.depth;

            if ((feat_o >> lf_usize) & 1) == 0 {
                eval_oblivious_k7_pad8_cold::<NQ>(
                    view,
                    num_internal,
                    dir_masks,
                    rule,
                    lvl,
                    u,
                    0,
                    left_u,
                    view.r_left[u],
                    group_mask,
                    p_node,
                    b_outs,
                    feat_o,
                    phi_pad,
                );
                let mut b_right = [[_mm512_setzero_pd(); NQ]; 4];
                eval_oblivious_k7_pad8_cold::<NQ>(
                    view,
                    num_internal,
                    dir_masks,
                    rule,
                    lvl,
                    u,
                    1,
                    right_u,
                    view.r_right[u],
                    group_mask,
                    p_node,
                    &mut b_right,
                    feat_o,
                    phi_pad,
                );
                let mut m = group_mask;
                while m != 0 {
                    let r = m.trailing_zeros() as usize;
                    m &= m - 1;
                    for q in 0..NQ {
                        b_outs[r][q] = _mm512_add_pd(b_outs[r][q], b_right[r][q]);
                    }
                }
                return;
            }

            let phi_off = lf_usize * 8;
            let gl = dir_masks[lvl] & group_mask;
            let split_masks = [gl, group_mask & !gl];

            for (hot_dir, &m_dir) in split_masks.iter().enumerate() {
                if m_dir == 0 {
                    continue;
                }
                let (hot_u, cold_dir, cold_u, z_cold) = if hot_dir == 0 {
                    (left_u, 1usize, right_u, view.r_right[u])
                } else {
                    (right_u, 0usize, left_u, view.r_left[u])
                };
                let base = (u * 2 + hot_dir) * (2 * NQ);
                let p_mult = &view.hot_quad[base..base + NQ];
                let delta_hot = &view.hot_quad[base + NQ..base + 2 * NQ];
                let cold_z_zero_bit = if cold_dir == 0 {
                    OBLIVIOUS_EDGE_FLAG_LEFT_Z_ZERO
                } else {
                    OBLIVIOUS_EDGE_FLAG_RIGHT_Z_ZERO
                };
                let cold_z_zero = (view.node_flags[u] & cold_z_zero_bit) != 0;

                if children_are_leaves {
                    let mut p_hot = [0.0_f64; NQ];
                    for q in 0..NQ {
                        p_hot[q] = p_node[q] * p_mult[q];
                    }
                    let c_hot = scalar::contract_quad_exact::<NQ>(delta_hot, &p_hot);
                    let vh = maskz_load_f64x8(view.leaf_values, (hot_u - num_internal) * 7, 7);
                    let v_ch = _mm512_set1_pd(c_hot);

                    if cold_z_zero {
                        let mut b_leaf = [_mm512_setzero_pd(); NQ];
                        for q in 0..NQ {
                            b_leaf[q] = _mm512_mul_pd(_mm512_set1_pd(p_hot[q]), vh);
                        }
                        let mut mm = m_dir;
                        while mm != 0 {
                            let r = mm.trailing_zeros() as usize;
                            mm &= mm - 1;
                            b_outs[r] = b_leaf;
                            let cur = load_f64x8(&phi_pad[r], phi_off);
                            store_f64x8(&mut phi_pad[r], phi_off, _mm512_fmadd_pd(v_ch, vh, cur));
                        }
                        continue;
                    }

                    let vc = maskz_load_f64x8(view.leaf_values, (cold_u - num_internal) * 7, 7);
                    let rep_off = view.rep_offset[u];
                    let (c_cold, ac): (f64, [f64; NQ]) = if rep_off == u32::MAX {
                        let c_cold = -(z_cold * scalar::sum_quad_exact::<NQ>(p_node));
                        let mut ac = [0.0_f64; NQ];
                        for q in 0..NQ {
                            ac[q] = (p_node[q] * z_cold) * rule.one_minus_u[q];
                        }
                        (c_cold, ac)
                    } else {
                        let off = rep_off as usize;
                        let z_new = view.rep_cold_quad[off] * z_cold;
                        let cold_p_scale = &view.rep_cold_quad[off + 1..off + 1 + NQ];
                        let delta_cold = &view.rep_cold_quad[off + 1 + NQ..off + 1 + 2 * NQ];
                        let mut ac = [0.0_f64; NQ];
                        for q in 0..NQ {
                            ac[q] = (p_node[q] * z_new) * cold_p_scale[q];
                        }
                        let c_cold = scalar::contract_quad_exact::<NQ>(delta_cold, &ac);
                        (c_cold, ac)
                    };

                    let mut b_leaf = [_mm512_setzero_pd(); NQ];
                    for q in 0..NQ {
                        b_leaf[q] = _mm512_fmadd_pd(
                            _mm512_set1_pd(ac[q]),
                            vc,
                            _mm512_mul_pd(_mm512_set1_pd(p_hot[q]), vh),
                        );
                    }
                    let v_cc = _mm512_set1_pd(c_cold);
                    let mut mm = m_dir;
                    while mm != 0 {
                        let r = mm.trailing_zeros() as usize;
                        mm &= mm - 1;
                        b_outs[r] = b_leaf;
                        let cur = load_f64x8(&phi_pad[r], phi_off);
                        let t1 = _mm512_fmadd_pd(v_ch, vh, cur);
                        let t2 = _mm512_fmadd_pd(v_cc, vc, t1);
                        store_f64x8(&mut phi_pad[r], phi_off, t2);
                    }
                    continue;
                }

                let mut p_child = [0.0_f64; NQ];
                for q in 0..NQ {
                    p_child[q] = p_node[q] * p_mult[q];
                }
                eval_oblivious_k7_pad8_node::<NQ>(
                    view,
                    num_internal,
                    dir_masks,
                    rule,
                    lvl + 1,
                    hot_u,
                    m_dir,
                    &p_child,
                    b_outs,
                    feat_o,
                    phi_pad,
                );
                let mut mm = m_dir;
                while mm != 0 {
                    let r = mm.trailing_zeros() as usize;
                    mm &= mm - 1;
                    let mut acc = _mm512_mul_pd(_mm512_set1_pd(delta_hot[0]), b_outs[r][0]);
                    for q in 1..NQ {
                        acc = _mm512_fmadd_pd(_mm512_set1_pd(delta_hot[q]), b_outs[r][q], acc);
                    }
                    let cur = load_f64x8(&phi_pad[r], phi_off);
                    store_f64x8(&mut phi_pad[r], phi_off, _mm512_add_pd(cur, acc));
                }

                if cold_z_zero {
                    continue;
                }

                let cold_feat_o = feat_o & !(1u64 << lf_usize);
                let rep_off = view.rep_offset[u];
                let delta_cold: &[f64] = if rep_off == u32::MAX {
                    for q in 0..NQ {
                        p_child[q] = (p_node[q] * z_cold) * rule.one_minus_u[q];
                    }
                    &rule.neg_inv_one_minus_u
                } else {
                    let off = rep_off as usize;
                    let z_new = view.rep_cold_quad[off] * z_cold;
                    let cold_p_scale = &view.rep_cold_quad[off + 1..off + 1 + NQ];
                    for q in 0..NQ {
                        p_child[q] = (p_node[q] * z_new) * cold_p_scale[q];
                    }
                    &view.rep_cold_quad[off + 1 + NQ..off + 1 + 2 * NQ]
                };

                let mut b_cold = [[_mm512_setzero_pd(); NQ]; 4];
                eval_oblivious_k7_pad8_node::<NQ>(
                    view,
                    num_internal,
                    dir_masks,
                    rule,
                    lvl + 1,
                    cold_u,
                    m_dir,
                    &p_child,
                    &mut b_cold,
                    cold_feat_o,
                    phi_pad,
                );
                let mut mm = m_dir;
                while mm != 0 {
                    let r = mm.trailing_zeros() as usize;
                    mm &= mm - 1;
                    let mut acc = _mm512_mul_pd(_mm512_set1_pd(delta_cold[0]), b_cold[r][0]);
                    for q in 1..NQ {
                        acc = _mm512_fmadd_pd(_mm512_set1_pd(delta_cold[q]), b_cold[r][q], acc);
                    }
                    let cur = load_f64x8(&phi_pad[r], phi_off);
                    store_f64x8(&mut phi_pad[r], phi_off, _mm512_add_pd(cur, acc));
                    for q in 0..NQ {
                        b_outs[r][q] = _mm512_add_pd(b_outs[r][q], b_cold[r][q]);
                    }
                }
            }
        }

        #[allow(clippy::too_many_arguments)]
        #[target_feature(enable = "avx512f,avx512vl,avx512dq")]
        fn eval_oblivious_k7_pad8_1row_cold<const NQ: usize>(
            view: &ObliviousLinearSimdView<'_>,
            num_internal: usize,
            level_go_left: &[bool; 16],
            rule: &FixedGlSimdRule<NQ>,
            lvl: usize,
            u: usize,
            dir: usize,
            child_u: usize,
            z_e: f64,
            p_parent: &[f64; NQ],
            feat_o: u64,
            phi_pad: &mut [f64; 64],
        ) -> [__m512d; NQ] {
            let z_zero_bit = if dir == 0 {
                OBLIVIOUS_EDGE_FLAG_LEFT_Z_ZERO
            } else {
                OBLIVIOUS_EDGE_FLAG_RIGHT_Z_ZERO
            };
            if (view.node_flags[u] & z_zero_bit) != 0 {
                return [_mm512_setzero_pd(); NQ];
            }
            if lvl + 1 == view.depth {
                let lid = child_u - num_internal;
                let vl = maskz_load_f64x8(view.leaf_values, lid * 7, 7);
                let mut b_leaf = [_mm512_setzero_pd(); NQ];
                for q in 0..NQ {
                    b_leaf[q] = _mm512_mul_pd(_mm512_set1_pd(p_parent[q] * z_e), vl);
                }
                b_leaf
            } else {
                let mut p_child = [0.0_f64; NQ];
                for q in 0..NQ {
                    p_child[q] = p_parent[q] * z_e;
                }
                eval_oblivious_k7_pad8_1row_node::<NQ>(
                    view,
                    num_internal,
                    level_go_left,
                    rule,
                    lvl + 1,
                    child_u,
                    &p_child,
                    feat_o,
                    phi_pad,
                )
            }
        }

        #[allow(clippy::too_many_arguments)]
        #[target_feature(enable = "avx512f,avx512vl,avx512dq")]
        fn eval_oblivious_k7_pad8_1row_node<const NQ: usize>(
            view: &ObliviousLinearSimdView<'_>,
            num_internal: usize,
            level_go_left: &[bool; 16],
            rule: &FixedGlSimdRule<NQ>,
            lvl: usize,
            u: usize,
            p_node: &[f64; NQ],
            feat_o: u64,
            phi_pad: &mut [f64; 64],
        ) -> [__m512d; NQ] {
            let lf_usize = view.level_local_feat[lvl] as usize;
            let left_u = 2 * u + 1;
            let right_u = 2 * u + 2;
            let children_are_leaves = lvl + 1 == view.depth;

            if ((feat_o >> lf_usize) & 1) == 0 {
                let mut b_out = eval_oblivious_k7_pad8_1row_cold::<NQ>(
                    view,
                    num_internal,
                    level_go_left,
                    rule,
                    lvl,
                    u,
                    0,
                    left_u,
                    view.r_left[u],
                    p_node,
                    feat_o,
                    phi_pad,
                );
                let b_right = eval_oblivious_k7_pad8_1row_cold::<NQ>(
                    view,
                    num_internal,
                    level_go_left,
                    rule,
                    lvl,
                    u,
                    1,
                    right_u,
                    view.r_right[u],
                    p_node,
                    feat_o,
                    phi_pad,
                );
                for q in 0..NQ {
                    b_out[q] = _mm512_add_pd(b_out[q], b_right[q]);
                }
                return b_out;
            }

            let phi_off = lf_usize * 8;
            let go_left = level_go_left[lvl];
            let (hot_dir, hot_u, cold_dir, cold_u, z_cold) = if go_left {
                (0usize, left_u, 1usize, right_u, view.r_right[u])
            } else {
                (1usize, right_u, 0usize, left_u, view.r_left[u])
            };
            let base = (u * 2 + hot_dir) * (2 * NQ);
            let p_mult = &view.hot_quad[base..base + NQ];
            let delta_hot = &view.hot_quad[base + NQ..base + 2 * NQ];
            let cold_z_zero_bit = if cold_dir == 0 {
                OBLIVIOUS_EDGE_FLAG_LEFT_Z_ZERO
            } else {
                OBLIVIOUS_EDGE_FLAG_RIGHT_Z_ZERO
            };
            let cold_z_zero = (view.node_flags[u] & cold_z_zero_bit) != 0;

            if children_are_leaves {
                let mut p_hot = [0.0_f64; NQ];
                for q in 0..NQ {
                    p_hot[q] = p_node[q] * p_mult[q];
                }
                let c_hot = scalar::contract_quad_exact::<NQ>(delta_hot, &p_hot);
                let vh = maskz_load_f64x8(view.leaf_values, (hot_u - num_internal) * 7, 7);
                let cur = load_f64x8(phi_pad, phi_off);

                if cold_z_zero {
                    store_f64x8(
                        phi_pad,
                        phi_off,
                        _mm512_fmadd_pd(_mm512_set1_pd(c_hot), vh, cur),
                    );
                    let mut b_leaf = [_mm512_setzero_pd(); NQ];
                    for q in 0..NQ {
                        b_leaf[q] = _mm512_mul_pd(_mm512_set1_pd(p_hot[q]), vh);
                    }
                    return b_leaf;
                }

                let vc = maskz_load_f64x8(view.leaf_values, (cold_u - num_internal) * 7, 7);
                let rep_off = view.rep_offset[u];
                let (c_cold, ac): (f64, [f64; NQ]) = if rep_off == u32::MAX {
                    let c_cold = -(z_cold * scalar::sum_quad_exact::<NQ>(p_node));
                    let mut ac = [0.0_f64; NQ];
                    for q in 0..NQ {
                        ac[q] = (p_node[q] * z_cold) * rule.one_minus_u[q];
                    }
                    (c_cold, ac)
                } else {
                    let off = rep_off as usize;
                    let z_new = view.rep_cold_quad[off] * z_cold;
                    let cold_p_scale = &view.rep_cold_quad[off + 1..off + 1 + NQ];
                    let delta_cold = &view.rep_cold_quad[off + 1 + NQ..off + 1 + 2 * NQ];
                    let mut ac = [0.0_f64; NQ];
                    for q in 0..NQ {
                        ac[q] = (p_node[q] * z_new) * cold_p_scale[q];
                    }
                    let c_cold = scalar::contract_quad_exact::<NQ>(delta_cold, &ac);
                    (c_cold, ac)
                };

                let t1 = _mm512_fmadd_pd(_mm512_set1_pd(c_hot), vh, cur);
                let t2 = _mm512_fmadd_pd(_mm512_set1_pd(c_cold), vc, t1);
                store_f64x8(phi_pad, phi_off, t2);
                let mut b_leaf = [_mm512_setzero_pd(); NQ];
                for q in 0..NQ {
                    b_leaf[q] = _mm512_fmadd_pd(
                        _mm512_set1_pd(ac[q]),
                        vc,
                        _mm512_mul_pd(_mm512_set1_pd(p_hot[q]), vh),
                    );
                }
                return b_leaf;
            }

            let mut p_child = [0.0_f64; NQ];
            for q in 0..NQ {
                p_child[q] = p_node[q] * p_mult[q];
            }
            let mut b_out = eval_oblivious_k7_pad8_1row_node::<NQ>(
                view,
                num_internal,
                level_go_left,
                rule,
                lvl + 1,
                hot_u,
                &p_child,
                feat_o,
                phi_pad,
            );
            let mut acc_h = _mm512_mul_pd(_mm512_set1_pd(delta_hot[0]), b_out[0]);
            for q in 1..NQ {
                acc_h = _mm512_fmadd_pd(_mm512_set1_pd(delta_hot[q]), b_out[q], acc_h);
            }
            let cur = load_f64x8(phi_pad, phi_off);
            store_f64x8(phi_pad, phi_off, _mm512_add_pd(cur, acc_h));

            if cold_z_zero {
                return b_out;
            }

            let cold_feat_o = feat_o & !(1u64 << lf_usize);
            let rep_off = view.rep_offset[u];
            let delta_cold: &[f64] = if rep_off == u32::MAX {
                for q in 0..NQ {
                    p_child[q] = (p_node[q] * z_cold) * rule.one_minus_u[q];
                }
                &rule.neg_inv_one_minus_u
            } else {
                let off = rep_off as usize;
                let z_new = view.rep_cold_quad[off] * z_cold;
                let cold_p_scale = &view.rep_cold_quad[off + 1..off + 1 + NQ];
                for q in 0..NQ {
                    p_child[q] = (p_node[q] * z_new) * cold_p_scale[q];
                }
                &view.rep_cold_quad[off + 1 + NQ..off + 1 + 2 * NQ]
            };

            let b_cold = eval_oblivious_k7_pad8_1row_node::<NQ>(
                view,
                num_internal,
                level_go_left,
                rule,
                lvl + 1,
                cold_u,
                &p_child,
                cold_feat_o,
                phi_pad,
            );
            let mut acc_c = _mm512_mul_pd(_mm512_set1_pd(delta_cold[0]), b_cold[0]);
            for q in 1..NQ {
                acc_c = _mm512_fmadd_pd(_mm512_set1_pd(delta_cold[q]), b_cold[q], acc_c);
            }
            let cur2 = load_f64x8(phi_pad, phi_off);
            store_f64x8(phi_pad, phi_off, _mm512_add_pd(cur2, acc_c));
            for q in 0..NQ {
                b_out[q] = _mm512_add_pd(b_out[q], b_cold[q]);
            }
            b_out
        }

        #[allow(clippy::too_many_arguments)]
        #[target_feature(enable = "avx512f,avx512vl,avx512dq")]
        fn eval_oblivious_vec_batch4_cold<const NQ: usize, const BOUNDED: bool>(
            view: &ObliviousLinearSimdView<'_>,
            k_dim: usize,
            num_internal: usize,
            dir_masks: &[u8; 16],
            rule: &FixedGlSimdRule<NQ>,
            lvl: usize,
            u: usize,
            dir: usize,
            child_u: usize,
            z_e: f64,
            group_mask: u8,
            p_parent: &[f64; NQ],
            b_out_4: &mut [f64],
            b_aux_4: &mut [f64],
            feat_o: u64,
            phi_locals: &mut [&mut [f64]; 4],
            err_slot: &mut Option<ArborError>,
        ) -> bool {
            let k_nq = NQ * k_dim;
            let z_zero_bit = if dir == 0 {
                OBLIVIOUS_EDGE_FLAG_LEFT_Z_ZERO
            } else {
                OBLIVIOUS_EDGE_FLAG_RIGHT_Z_ZERO
            };
            if (view.node_flags[u] & z_zero_bit) != 0 {
                let mut m = group_mask;
                while m != 0 {
                    let r = m.trailing_zeros() as usize;
                    m &= m - 1;
                    b_out_4[r * k_nq..(r + 1) * k_nq].fill(0.0);
                }
                return true;
            }
            if lvl + 1 == view.depth {
                let lid = child_u - num_internal;
                let v_slice = &view.leaf_values[lid * k_dim..(lid + 1) * k_dim];
                let mut p_s = [0.0_f64; NQ];
                for q in 0..NQ {
                    p_s[q] = p_parent[q] * z_e;
                }
                let r0 = group_mask.trailing_zeros() as usize;
                vec_outer_init(
                    &p_s,
                    v_slice,
                    NQ,
                    k_dim,
                    &mut b_out_4[r0 * k_nq..(r0 + 1) * k_nq],
                );
                let mut m = group_mask & !(1u8 << r0);
                while m != 0 {
                    let r = m.trailing_zeros() as usize;
                    m &= m - 1;
                    b_out_4.copy_within(r0 * k_nq..(r0 + 1) * k_nq, r * k_nq);
                }
                true
            } else {
                let mut p_child = [0.0_f64; NQ];
                for q in 0..NQ {
                    p_child[q] = p_parent[q] * z_e;
                }
                eval_oblivious_vec_batch4_node::<NQ, BOUNDED>(
                    view,
                    k_dim,
                    num_internal,
                    dir_masks,
                    rule,
                    lvl + 1,
                    child_u,
                    group_mask,
                    &p_child,
                    b_out_4,
                    b_aux_4,
                    feat_o,
                    phi_locals,
                    err_slot,
                )
            }
        }

        #[allow(clippy::too_many_arguments)]
        #[target_feature(enable = "avx512f,avx512vl,avx512dq")]
        fn eval_oblivious_vec_batch4_node<const NQ: usize, const BOUNDED: bool>(
            view: &ObliviousLinearSimdView<'_>,
            k_dim: usize,
            num_internal: usize,
            dir_masks: &[u8; 16],
            rule: &FixedGlSimdRule<NQ>,
            lvl: usize,
            u: usize,
            group_mask: u8,
            p_node: &[f64; NQ],
            b_out_4: &mut [f64],
            b_aux_4: &mut [f64],
            feat_o: u64,
            phi_locals: &mut [&mut [f64]; 4],
            err_slot: &mut Option<ArborError>,
        ) -> bool {
            let k_nq = NQ * k_dim;
            let stride4 = 4 * k_nq;
            let lf_usize = view.level_local_feat[lvl] as usize;
            let left_u = 2 * u + 1;
            let right_u = 2 * u + 2;
            let children_are_leaves = lvl + 1 == view.depth;
            let (b_second_4, b_next_aux_4) = b_aux_4.split_at_mut(stride4);

            if ((feat_o >> lf_usize) & 1) == 0 {
                if !eval_oblivious_vec_batch4_cold::<NQ, BOUNDED>(
                    view,
                    k_dim,
                    num_internal,
                    dir_masks,
                    rule,
                    lvl,
                    u,
                    0,
                    left_u,
                    view.r_left[u],
                    group_mask,
                    p_node,
                    b_out_4,
                    b_next_aux_4,
                    feat_o,
                    phi_locals,
                    err_slot,
                ) {
                    return false;
                }
                if !eval_oblivious_vec_batch4_cold::<NQ, BOUNDED>(
                    view,
                    k_dim,
                    num_internal,
                    dir_masks,
                    rule,
                    lvl,
                    u,
                    1,
                    right_u,
                    view.r_right[u],
                    group_mask,
                    p_node,
                    b_second_4,
                    b_next_aux_4,
                    feat_o,
                    phi_locals,
                    err_slot,
                ) {
                    return false;
                }
                let mut m = group_mask;
                while m != 0 {
                    let r = m.trailing_zeros() as usize;
                    m &= m - 1;
                    let off = r * k_nq;
                    quad_add_in_place(&mut b_out_4[off..off + k_nq], &b_second_4[off..off + k_nq]);
                }
                return true;
            }

            let phi_base = lf_usize * k_dim;
            let gl = dir_masks[lvl] & group_mask;
            let split_masks = [gl, group_mask & !gl];

            for (hot_dir, &m_dir) in split_masks.iter().enumerate() {
                if m_dir == 0 {
                    continue;
                }
                let (hot_u, cold_dir, cold_u, z_cold) = if hot_dir == 0 {
                    (left_u, 1usize, right_u, view.r_right[u])
                } else {
                    (right_u, 0usize, left_u, view.r_left[u])
                };
                let base = (u * 2 + hot_dir) * (2 * NQ);
                let p_mult = &view.hot_quad[base..base + NQ];
                let delta_hot = &view.hot_quad[base + NQ..base + 2 * NQ];
                let cold_z_zero_bit = if cold_dir == 0 {
                    OBLIVIOUS_EDGE_FLAG_LEFT_Z_ZERO
                } else {
                    OBLIVIOUS_EDGE_FLAG_RIGHT_Z_ZERO
                };
                let cold_z_zero = (view.node_flags[u] & cold_z_zero_bit) != 0;

                if children_are_leaves {
                    let mut p_hot = [0.0_f64; NQ];
                    for q in 0..NQ {
                        p_hot[q] = p_node[q] * p_mult[q];
                    }
                    let c_hot = scalar::contract_quad_exact::<NQ>(delta_hot, &p_hot);
                    let v_hot = &view.leaf_values
                        [(hot_u - num_internal) * k_dim..(hot_u - num_internal + 1) * k_dim];

                    if cold_z_zero {
                        let ok = BOUNDED
                            || (c_hot.is_finite()
                                && v_hot.iter().all(|&v| (c_hot * v).is_finite()));
                        if ok {
                            let r0 = m_dir.trailing_zeros() as usize;
                            vec_outer_init(
                                &p_hot,
                                v_hot,
                                NQ,
                                k_dim,
                                &mut b_out_4[r0 * k_nq..(r0 + 1) * k_nq],
                            );
                            axpy_k_512(
                                c_hot,
                                v_hot,
                                &mut phi_locals[r0][phi_base..phi_base + k_dim],
                                k_dim,
                            );
                            let mut mm = m_dir & !(1u8 << r0);
                            while mm != 0 {
                                let r = mm.trailing_zeros() as usize;
                                mm &= mm - 1;
                                b_out_4.copy_within(r0 * k_nq..(r0 + 1) * k_nq, r * k_nq);
                                axpy_k_512(
                                    c_hot,
                                    v_hot,
                                    &mut phi_locals[r][phi_base..phi_base + k_dim],
                                    k_dim,
                                );
                            }
                            continue;
                        }
                        let zero_ac = [0.0_f64; NQ];
                        let mut mm = m_dir;
                        while mm != 0 {
                            let r = mm.trailing_zeros() as usize;
                            mm &= mm - 1;
                            if let Err(e) = scalar::oblivious_penultimate_fallback::<NQ>(
                                &p_hot,
                                delta_hot,
                                v_hot,
                                false,
                                &zero_ac,
                                delta_hot,
                                v_hot,
                                k_dim,
                                &mut b_out_4[r * k_nq..(r + 1) * k_nq],
                                &mut phi_locals[r][phi_base..phi_base + k_dim],
                            ) {
                                *err_slot = Some(e);
                                return false;
                            }
                        }
                        continue;
                    }

                    let v_cold = &view.leaf_values
                        [(cold_u - num_internal) * k_dim..(cold_u - num_internal + 1) * k_dim];
                    let rep_off = view.rep_offset[u];
                    let (c_cold, ac, delta_cold): (f64, [f64; NQ], &[f64]) = if rep_off == u32::MAX
                    {
                        let c_cold = -(z_cold * scalar::sum_quad_exact::<NQ>(p_node));
                        let mut ac = [0.0_f64; NQ];
                        for q in 0..NQ {
                            ac[q] = (p_node[q] * z_cold) * rule.one_minus_u[q];
                        }
                        (c_cold, ac, &rule.neg_inv_one_minus_u)
                    } else {
                        let off = rep_off as usize;
                        let z_new = view.rep_cold_quad[off] * z_cold;
                        let cold_p_scale = &view.rep_cold_quad[off + 1..off + 1 + NQ];
                        let delta_cold = &view.rep_cold_quad[off + 1 + NQ..off + 1 + 2 * NQ];
                        let mut ac = [0.0_f64; NQ];
                        for q in 0..NQ {
                            ac[q] = (p_node[q] * z_new) * cold_p_scale[q];
                        }
                        let c_cold = scalar::contract_quad_exact::<NQ>(delta_cold, &ac);
                        (c_cold, ac, delta_cold)
                    };

                    let ok = BOUNDED
                        || (c_hot.is_finite()
                            && c_cold.is_finite()
                            && v_hot
                                .iter()
                                .zip(v_cold)
                                .all(|(&vh, &vc)| (c_hot * vh + c_cold * vc).is_finite()));
                    if ok {
                        let r0 = m_dir.trailing_zeros() as usize;
                        let b0 = &mut b_out_4[r0 * k_nq..(r0 + 1) * k_nq];
                        for q in 0..NQ {
                            lincomb2_k_512(
                                p_hot[q],
                                v_hot,
                                ac[q],
                                v_cold,
                                &mut b0[q * k_dim..(q + 1) * k_dim],
                                k_dim,
                            );
                        }
                        let phi0 = &mut phi_locals[r0][phi_base..phi_base + k_dim];
                        axpy_k_512(c_hot, v_hot, phi0, k_dim);
                        axpy_k_512(c_cold, v_cold, phi0, k_dim);
                        let mut mm = m_dir & !(1u8 << r0);
                        while mm != 0 {
                            let r = mm.trailing_zeros() as usize;
                            mm &= mm - 1;
                            b_out_4.copy_within(r0 * k_nq..(r0 + 1) * k_nq, r * k_nq);
                            let phi_r = &mut phi_locals[r][phi_base..phi_base + k_dim];
                            axpy_k_512(c_hot, v_hot, phi_r, k_dim);
                            axpy_k_512(c_cold, v_cold, phi_r, k_dim);
                        }
                        continue;
                    }
                    let mut mm = m_dir;
                    while mm != 0 {
                        let r = mm.trailing_zeros() as usize;
                        mm &= mm - 1;
                        if let Err(e) = scalar::oblivious_penultimate_fallback::<NQ>(
                            &p_hot,
                            delta_hot,
                            v_hot,
                            true,
                            &ac,
                            delta_cold,
                            v_cold,
                            k_dim,
                            &mut b_out_4[r * k_nq..(r + 1) * k_nq],
                            &mut phi_locals[r][phi_base..phi_base + k_dim],
                        ) {
                            *err_slot = Some(e);
                            return false;
                        }
                    }
                    continue;
                }

                let mut p_child = [0.0_f64; NQ];
                for q in 0..NQ {
                    p_child[q] = p_node[q] * p_mult[q];
                }
                if !eval_oblivious_vec_batch4_node::<NQ, BOUNDED>(
                    view,
                    k_dim,
                    num_internal,
                    dir_masks,
                    rule,
                    lvl + 1,
                    hot_u,
                    m_dir,
                    &p_child,
                    b_out_4,
                    b_next_aux_4,
                    feat_o,
                    phi_locals,
                    err_slot,
                ) {
                    return false;
                }
                let mut mm = m_dir;
                while mm != 0 {
                    let r = mm.trailing_zeros() as usize;
                    mm &= mm - 1;
                    let br = &b_out_4[r * k_nq..(r + 1) * k_nq];
                    let phi_r = &mut phi_locals[r][phi_base..phi_base + k_dim];
                    if BOUNDED {
                        vec_contract_quad_add_bounded(delta_hot, br, NQ, k_dim, phi_r);
                    } else if let Err(e) = vec_contract_quad_add(delta_hot, br, NQ, k_dim, phi_r) {
                        *err_slot = Some(e);
                        return false;
                    }
                }

                if cold_z_zero {
                    continue;
                }

                let cold_feat_o = feat_o & !(1u64 << lf_usize);
                let rep_off = view.rep_offset[u];
                let delta_cold: &[f64] = if rep_off == u32::MAX {
                    for q in 0..NQ {
                        p_child[q] = (p_node[q] * z_cold) * rule.one_minus_u[q];
                    }
                    &rule.neg_inv_one_minus_u
                } else {
                    let off = rep_off as usize;
                    let z_new = view.rep_cold_quad[off] * z_cold;
                    let cold_p_scale = &view.rep_cold_quad[off + 1..off + 1 + NQ];
                    for q in 0..NQ {
                        p_child[q] = (p_node[q] * z_new) * cold_p_scale[q];
                    }
                    &view.rep_cold_quad[off + 1 + NQ..off + 1 + 2 * NQ]
                };

                if !eval_oblivious_vec_batch4_node::<NQ, BOUNDED>(
                    view,
                    k_dim,
                    num_internal,
                    dir_masks,
                    rule,
                    lvl + 1,
                    cold_u,
                    m_dir,
                    &p_child,
                    b_second_4,
                    b_next_aux_4,
                    cold_feat_o,
                    phi_locals,
                    err_slot,
                ) {
                    return false;
                }
                let mut mm = m_dir;
                while mm != 0 {
                    let r = mm.trailing_zeros() as usize;
                    mm &= mm - 1;
                    let off = r * k_nq;
                    let bc = &b_second_4[off..off + k_nq];
                    let phi_r = &mut phi_locals[r][phi_base..phi_base + k_dim];
                    if BOUNDED {
                        vec_contract_quad_add_bounded(delta_cold, bc, NQ, k_dim, phi_r);
                    } else if let Err(e) = vec_contract_quad_add(delta_cold, bc, NQ, k_dim, phi_r) {
                        *err_slot = Some(e);
                        return false;
                    }
                    quad_add_in_place(&mut b_out_4[off..off + k_nq], bc);
                }
            }
            true
        }

        #[target_feature(enable = "avx512f,avx512vl,avx512dq")]
        pub(in crate::kernels::shap_simd) fn eval_oblivious_linear_vec_bounded(
            view: &ObliviousLinearSimdView<'_>,
            k_dim: usize,
            bounded_finite: bool,
            level_go_left: &[bool; 16],
            b_scratch: &mut [f64],
            phi_local: &mut [f64],
        ) -> Result<()> {
            let nq = oblivious_quadrature_order(view.depth);
            let num_internal = (1usize << view.depth) - 1;
            if bounded_finite && k_dim == 7 && view.depth <= 8 {
                let mut max_lf = 0usize;
                let mut fits_pad = true;
                for &lf in &view.level_local_feat[..view.depth] {
                    let lfu = lf as usize;
                    if lfu >= 8 {
                        fits_pad = false;
                        break;
                    }
                    if lfu > max_lf {
                        max_lf = lfu;
                    }
                }
                if fits_pad {
                    let u_t = max_lf + 1;
                    let mut phi_pad = AlignedPhiPad1([0.0_f64; 64]);
                    for lf in 0..u_t {
                        store_f64x8(
                            &mut phi_pad.0,
                            lf * 8,
                            maskz_load_f64x8(phi_local, lf * 7, 7),
                        );
                    }
                    match nq {
                        1 => {
                            let _ = eval_oblivious_k7_pad8_1row_node::<1>(
                                view,
                                num_internal,
                                level_go_left,
                                &GL_SIMD_1,
                                0,
                                0,
                                &GL_SIMD_1.w,
                                u64::MAX,
                                &mut phi_pad.0,
                            );
                        }
                        2 => {
                            let _ = eval_oblivious_k7_pad8_1row_node::<2>(
                                view,
                                num_internal,
                                level_go_left,
                                &GL_SIMD_2,
                                0,
                                0,
                                &GL_SIMD_2.w,
                                u64::MAX,
                                &mut phi_pad.0,
                            );
                        }
                        _ => {
                            let _ = eval_oblivious_k7_pad8_1row_node::<4>(
                                view,
                                num_internal,
                                level_go_left,
                                &GL_SIMD_4,
                                0,
                                0,
                                &GL_SIMD_4.w,
                                u64::MAX,
                                &mut phi_pad.0,
                            );
                        }
                    }
                    for lf in 0..u_t {
                        phi_local[lf * 7..lf * 7 + 7]
                            .copy_from_slice(&phi_pad.0[lf * 8..lf * 8 + 7]);
                    }
                    return Ok(());
                }
            }
            eval_oblivious_linear_vec(
                view,
                k_dim,
                level_go_left,
                ShapFeatureCond::None,
                b_scratch,
                phi_local,
            )
        }

        #[target_feature(enable = "avx512f,avx512vl,avx512dq")]
        pub(in crate::kernels::shap_simd) fn eval_oblivious_linear_vec_batch4(
            view: &ObliviousLinearSimdView<'_>,
            k_dim: usize,
            bounded_finite: bool,
            level_go_left_batch4: &[[bool; 16]; 4],
            b_scratch_batch4: &mut [f64],
            phi_locals: &mut [&mut [f64]; 4],
        ) -> Result<()> {
            let nq = oblivious_quadrature_order(view.depth);
            let num_internal = (1usize << view.depth) - 1;
            let mut dir_masks = [0u8; 16];
            for (lvl, slot) in dir_masks.iter_mut().enumerate().take(view.depth) {
                let mut m = 0u8;
                for (r, row_dirs) in level_go_left_batch4.iter().enumerate() {
                    if row_dirs[lvl] {
                        m |= 1u8 << r;
                    }
                }
                *slot = m;
            }

            if bounded_finite && k_dim == 7 && view.depth <= 8 {
                let mut max_lf = 0usize;
                let mut fits_pad = true;
                for &lf in &view.level_local_feat[..view.depth] {
                    let lfu = lf as usize;
                    if lfu >= 8 {
                        fits_pad = false;
                        break;
                    }
                    if lfu > max_lf {
                        max_lf = lfu;
                    }
                }
                if fits_pad {
                    let u_t = max_lf + 1;
                    let mut phi_pad = AlignedPhiPad4([[0.0_f64; 64]; 4]);
                    for r in 0..4 {
                        for lf in 0..u_t {
                            store_f64x8(
                                &mut phi_pad.0[r],
                                lf * 8,
                                maskz_load_f64x8(phi_locals[r], lf * 7, 7),
                            );
                        }
                    }
                    match nq {
                        1 => {
                            let mut b_roots = [[_mm512_setzero_pd(); 1]; 4];
                            eval_oblivious_k7_pad8_node::<1>(
                                view,
                                num_internal,
                                &dir_masks,
                                &GL_SIMD_1,
                                0,
                                0,
                                0x0F,
                                &GL_SIMD_1.w,
                                &mut b_roots,
                                u64::MAX,
                                &mut phi_pad.0,
                            );
                        }
                        2 => {
                            let mut b_roots = [[_mm512_setzero_pd(); 2]; 4];
                            eval_oblivious_k7_pad8_node::<2>(
                                view,
                                num_internal,
                                &dir_masks,
                                &GL_SIMD_2,
                                0,
                                0,
                                0x0F,
                                &GL_SIMD_2.w,
                                &mut b_roots,
                                u64::MAX,
                                &mut phi_pad.0,
                            );
                        }
                        _ => {
                            let mut b_roots = [[_mm512_setzero_pd(); 4]; 4];
                            eval_oblivious_k7_pad8_node::<4>(
                                view,
                                num_internal,
                                &dir_masks,
                                &GL_SIMD_4,
                                0,
                                0,
                                0x0F,
                                &GL_SIMD_4.w,
                                &mut b_roots,
                                u64::MAX,
                                &mut phi_pad.0,
                            );
                        }
                    }
                    for r in 0..4 {
                        for lf in 0..u_t {
                            phi_locals[r][lf * 7..lf * 7 + 7]
                                .copy_from_slice(&phi_pad.0[r][lf * 8..lf * 8 + 7]);
                        }
                    }
                    return Ok(());
                }
            }

            let stride4 = 4 * nq * k_dim;
            let (b_root_4, b_aux_4) = b_scratch_batch4.split_at_mut(stride4);
            let mut err_slot = None;
            let ok = if bounded_finite {
                match nq {
                    1 => eval_oblivious_vec_batch4_node::<1, true>(
                        view,
                        k_dim,
                        num_internal,
                        &dir_masks,
                        &GL_SIMD_1,
                        0,
                        0,
                        0x0F,
                        &GL_SIMD_1.w,
                        b_root_4,
                        b_aux_4,
                        u64::MAX,
                        phi_locals,
                        &mut err_slot,
                    ),
                    2 => eval_oblivious_vec_batch4_node::<2, true>(
                        view,
                        k_dim,
                        num_internal,
                        &dir_masks,
                        &GL_SIMD_2,
                        0,
                        0,
                        0x0F,
                        &GL_SIMD_2.w,
                        b_root_4,
                        b_aux_4,
                        u64::MAX,
                        phi_locals,
                        &mut err_slot,
                    ),
                    4 => eval_oblivious_vec_batch4_node::<4, true>(
                        view,
                        k_dim,
                        num_internal,
                        &dir_masks,
                        &GL_SIMD_4,
                        0,
                        0,
                        0x0F,
                        &GL_SIMD_4.w,
                        b_root_4,
                        b_aux_4,
                        u64::MAX,
                        phi_locals,
                        &mut err_slot,
                    ),
                    _ => eval_oblivious_vec_batch4_node::<8, true>(
                        view,
                        k_dim,
                        num_internal,
                        &dir_masks,
                        &GL_SIMD_8,
                        0,
                        0,
                        0x0F,
                        &GL_SIMD_8.w,
                        b_root_4,
                        b_aux_4,
                        u64::MAX,
                        phi_locals,
                        &mut err_slot,
                    ),
                }
            } else {
                match nq {
                    1 => eval_oblivious_vec_batch4_node::<1, false>(
                        view,
                        k_dim,
                        num_internal,
                        &dir_masks,
                        &GL_SIMD_1,
                        0,
                        0,
                        0x0F,
                        &GL_SIMD_1.w,
                        b_root_4,
                        b_aux_4,
                        u64::MAX,
                        phi_locals,
                        &mut err_slot,
                    ),
                    2 => eval_oblivious_vec_batch4_node::<2, false>(
                        view,
                        k_dim,
                        num_internal,
                        &dir_masks,
                        &GL_SIMD_2,
                        0,
                        0,
                        0x0F,
                        &GL_SIMD_2.w,
                        b_root_4,
                        b_aux_4,
                        u64::MAX,
                        phi_locals,
                        &mut err_slot,
                    ),
                    4 => eval_oblivious_vec_batch4_node::<4, false>(
                        view,
                        k_dim,
                        num_internal,
                        &dir_masks,
                        &GL_SIMD_4,
                        0,
                        0,
                        0x0F,
                        &GL_SIMD_4.w,
                        b_root_4,
                        b_aux_4,
                        u64::MAX,
                        phi_locals,
                        &mut err_slot,
                    ),
                    _ => eval_oblivious_vec_batch4_node::<8, false>(
                        view,
                        k_dim,
                        num_internal,
                        &dir_masks,
                        &GL_SIMD_8,
                        0,
                        0,
                        0x0F,
                        &GL_SIMD_8.w,
                        b_root_4,
                        b_aux_4,
                        u64::MAX,
                        phi_locals,
                        &mut err_slot,
                    ),
                }
            };
            if ok {
                Ok(())
            } else {
                Err(err_slot.unwrap_or(ArborError::InvalidData {
                    context: "eval_oblivious_linear_vec_batch4_simd",
                    reason: "internal error: missing failure payload".to_string(),
                }))
            }
        }

        // --- (c) PathDependent Polynomial & 8-Feature Parallel Unwind Kernels ---

        #[target_feature(enable = "avx512f,avx512vl,avx512dq")]
        pub(in crate::kernels::shap_simd) fn poly_extend_hot(
            c_in: &[f64],
            m: usize,
            z_e: f64,
            c_out: &mut [f64],
        ) {
            c_out[0] = z_e * c_in[0];
            let zv = _mm512_set1_pd(z_e);
            let mut i = 1usize;
            while i + 8 <= m + 1 {
                let r = _mm512_fmadd_pd(zv, load_f64x8(c_in, i), load_f64x8(c_in, i - 1));
                store_f64x8(c_out, i, r);
                i += 8;
            }
            let rem = (m + 1) - i;
            if rem > 0 {
                let r = _mm512_fmadd_pd(
                    zv,
                    maskz_load_f64x8(c_in, i, rem),
                    maskz_load_f64x8(c_in, i - 1, rem),
                );
                store_f64x8_tail(c_out, i, rem, r);
            }
            c_out[m + 1] = c_in[m];
        }

        #[target_feature(enable = "avx512f,avx512vl,avx512dq")]
        pub(in crate::kernels::shap_simd) fn poly_extend_cold(
            c_in: &[f64],
            m: usize,
            z_e: f64,
            c_out: &mut [f64],
        ) {
            quad_scale_into(&mut c_out[..=m], z_e, &c_in[..=m]);
            c_out[m + 1] = 0.0;
        }

        #[target_feature(enable = "avx512f,avx512vl,avx512dq")]
        pub(in crate::kernels::shap_simd) fn poly_unwind_single(
            c_in: &[f64],
            m: usize,
            z_old: f64,
            q_out: &mut [f64],
        ) {
            if m == 0 {
                return;
            }
            let mut q = c_in[m];
            q_out[m - 1] = q;
            for i in (0..m - 1).rev() {
                q = (-z_old).mul_add(q, c_in[i + 1]);
                q_out[i] = q;
            }
        }

        #[allow(clippy::too_many_arguments)]
        #[target_feature(enable = "avx512f,avx512vl,avx512dq")]
        pub(in crate::kernels::shap_simd) fn fused_leaf_weights(
            w_next: &[f64],
            coeffs: &[f64],
            m: usize,
            a: f64,
            b: f64,
            need_shift: bool,
            w_eff_out: &mut [f64],
        ) -> (f64, f64) {
            let av = _mm512_set1_pd(a);
            let bv = _mm512_set1_pd(b);
            let mut acc_u = _mm512_setzero_pd();
            let mut acc_s = _mm512_setzero_pd();
            let mut i = 0usize;
            if need_shift {
                while i + 8 <= m {
                    let w0 = load_f64x8(w_next, i);
                    let w1 = load_f64x8(w_next, i + 1);
                    let cv = load_f64x8(coeffs, i);
                    store_f64x8(w_eff_out, i, _mm512_fmadd_pd(bv, w1, _mm512_mul_pd(av, w0)));
                    acc_u = _mm512_fmadd_pd(w0, cv, acc_u);
                    acc_s = _mm512_fmadd_pd(w1, cv, acc_s);
                    i += 8;
                }
                let rem = m - i;
                if rem > 0 {
                    let w0 = maskz_load_f64x8(w_next, i, rem);
                    let w1 = maskz_load_f64x8(w_next, i + 1, rem);
                    let cv = maskz_load_f64x8(coeffs, i, rem);
                    store_f64x8_tail(
                        w_eff_out,
                        i,
                        rem,
                        _mm512_fmadd_pd(bv, w1, _mm512_mul_pd(av, w0)),
                    );
                    acc_u = _mm512_fmadd_pd(w0, cv, acc_u);
                    acc_s = _mm512_fmadd_pd(w1, cv, acc_s);
                }
            } else {
                while i + 8 <= m {
                    let w0 = load_f64x8(w_next, i);
                    let w1 = load_f64x8(w_next, i + 1);
                    let cv = load_f64x8(coeffs, i);
                    store_f64x8(w_eff_out, i, _mm512_fmadd_pd(bv, w1, _mm512_mul_pd(av, w0)));
                    acc_u = _mm512_fmadd_pd(w0, cv, acc_u);
                    i += 8;
                }
                let rem = m - i;
                if rem > 0 {
                    let w0 = maskz_load_f64x8(w_next, i, rem);
                    let w1 = maskz_load_f64x8(w_next, i + 1, rem);
                    let cv = maskz_load_f64x8(coeffs, i, rem);
                    store_f64x8_tail(
                        w_eff_out,
                        i,
                        rem,
                        _mm512_fmadd_pd(bv, w1, _mm512_mul_pd(av, w0)),
                    );
                    acc_u = _mm512_fmadd_pd(w0, cv, acc_u);
                }
            }
            let d_u = w_next[m].mul_add(coeffs[m], hsum8_exact(acc_u));
            let d_shift = if need_shift { hsum8_exact(acc_s) } else { 0.0 };
            (d_u, d_shift)
        }

        #[allow(clippy::too_many_arguments)]
        #[target_feature(enable = "avx512f,avx512vl,avx512dq")]
        pub(in crate::kernels::shap_simd) fn accumulate_unwound_leaf_scalar(
            m: usize,
            hot_mask: u64,
            s_cold: f64,
            scale: f64,
            path_feat: &[u32],
            path_z: &[f64],
            w_vec: &[f64],
            coeffs: &[f64],
            phi: &mut [f64],
        ) {
            if m == 0 {
                return;
            }
            let all_mask = if m == 64 { u64::MAX } else { (1u64 << m) - 1 };
            let mut cmask = (!hot_mask) & all_mask;
            while cmask != 0 {
                let k = cmask.trailing_zeros() as usize;
                phi[path_feat[k] as usize] += s_cold;
                cmask &= cmask - 1;
            }

            let mut hmask = hot_mask & all_mask;
            if hmask == 0 {
                return;
            }
            let mut slots = [0u8; 64];
            let mut h_cnt = 0usize;
            while hmask != 0 {
                slots[h_cnt] = hmask.trailing_zeros() as u8;
                h_cnt += 1;
                hmask &= hmask - 1;
            }

            let c_m = coeffs[m];
            let w_last = w_vec[m - 1];
            let c_inner = &coeffs[1..m];
            let w_inner = &w_vec[..m - 1];
            let mut pos = 0usize;

            let one8 = _mm512_set1_pd(1.0);
            let scale8 = _mm512_set1_pd(scale);
            let cm8 = _mm512_set1_pd(c_m);
            let a_init8 = _mm512_set1_pd(w_last * c_m);

            while pos + 8 <= h_cnt {
                let s0 = usize::from(slots[pos]);
                let s1 = usize::from(slots[pos + 1]);
                let s2 = usize::from(slots[pos + 2]);
                let s3 = usize::from(slots[pos + 3]);
                let s4 = usize::from(slots[pos + 4]);
                let s5 = usize::from(slots[pos + 5]);
                let s6 = usize::from(slots[pos + 6]);
                let s7 = usize::from(slots[pos + 7]);
                let z_vec = _mm512_set_pd(
                    path_z[s7], path_z[s6], path_z[s5], path_z[s4], path_z[s3], path_z[s2],
                    path_z[s1], path_z[s0],
                );
                let mut q_vec = cm8;
                let mut acc_vec = a_init8;
                for (&ci1, &wi) in c_inner.iter().zip(w_inner).rev() {
                    q_vec = _mm512_fnmadd_pd(z_vec, q_vec, _mm512_set1_pd(ci1));
                    acc_vec = _mm512_fmadd_pd(_mm512_set1_pd(wi), q_vec, acc_vec);
                }
                let res = _mm512_mul_pd(_mm512_mul_pd(scale8, _mm512_sub_pd(one8, z_vec)), acc_vec);
                let mut tmp = [0.0_f64; 8];
                store_f64x8(&mut tmp, 0, res);
                for (lane, &slot_idx) in [s0, s1, s2, s3, s4, s5, s6, s7].iter().enumerate() {
                    phi[path_feat[slot_idx] as usize] += tmp[lane];
                }
                pos += 8;
            }

            if pos + 4 <= h_cnt {
                let s0 = usize::from(slots[pos]);
                let s1 = usize::from(slots[pos + 1]);
                let s2 = usize::from(slots[pos + 2]);
                let s3 = usize::from(slots[pos + 3]);
                let z_vec = _mm256_set_pd(path_z[s3], path_z[s2], path_z[s1], path_z[s0]);
                let mut q_vec = _mm256_set1_pd(c_m);
                let mut acc_vec = _mm256_set1_pd(w_last * c_m);
                for (&ci1, &wi) in c_inner.iter().zip(w_inner).rev() {
                    q_vec = _mm256_fnmadd_pd(z_vec, q_vec, _mm256_set1_pd(ci1));
                    acc_vec = _mm256_fmadd_pd(_mm256_set1_pd(wi), q_vec, acc_vec);
                }
                let res = _mm256_mul_pd(
                    _mm256_mul_pd(
                        _mm256_set1_pd(scale),
                        _mm256_sub_pd(_mm256_set1_pd(1.0), z_vec),
                    ),
                    acc_vec,
                );
                let mut tmp = [0.0_f64; 4];
                store_f64x4(&mut tmp, 0, res);
                phi[path_feat[s0] as usize] += tmp[0];
                phi[path_feat[s1] as usize] += tmp[1];
                phi[path_feat[s2] as usize] += tmp[2];
                phi[path_feat[s3] as usize] += tmp[3];
                pos += 4;
            }

            if pos + 2 <= h_cnt {
                let s0 = usize::from(slots[pos]);
                let s1 = usize::from(slots[pos + 1]);
                let z_vec = _mm_set_pd(path_z[s1], path_z[s0]);
                let mut q_vec = _mm_set1_pd(c_m);
                let mut acc_vec = _mm_set1_pd(w_last * c_m);
                for (&ci1, &wi) in c_inner.iter().zip(w_inner).rev() {
                    q_vec = _mm_fnmadd_pd(z_vec, q_vec, _mm_set1_pd(ci1));
                    acc_vec = _mm_fmadd_pd(_mm_set1_pd(wi), q_vec, acc_vec);
                }
                let res = _mm_mul_pd(
                    _mm_mul_pd(_mm_set1_pd(scale), _mm_sub_pd(_mm_set1_pd(1.0), z_vec)),
                    acc_vec,
                );
                let mut tmp = [0.0_f64; 2];
                store_f64x2(&mut tmp, 0, res);
                phi[path_feat[s0] as usize] += tmp[0];
                phi[path_feat[s1] as usize] += tmp[1];
                pos += 2;
            }

            if pos < h_cnt {
                let s0 = usize::from(slots[pos]);
                let z0 = path_z[s0];
                let mut q0 = c_m;
                let mut a0 = w_last * c_m;
                for (&ci1, &wi) in c_inner.iter().zip(w_inner).rev() {
                    q0 = (-z0).mul_add(q0, ci1);
                    a0 = wi.mul_add(q0, a0);
                }
                phi[path_feat[s0] as usize] += scale * (1.0 - z0) * a0;
            }
        }

        #[allow(clippy::too_many_arguments)]
        #[target_feature(enable = "avx512f,avx512vl,avx512dq")]
        pub(in crate::kernels::shap_simd) fn accumulate_unwound_leaf_vec(
            m: usize,
            hot_mask: u64,
            u_cold: f64,
            path_lf: &[u32],
            path_z: &[f64],
            w_vec: &[f64],
            coeffs: &[f64],
            v_leaf: &[f64],
            k_dim: usize,
            phi_local: &mut [f64],
        ) {
            if m == 0 || k_dim == 0 {
                return;
            }
            let all_mask = if m == 64 { u64::MAX } else { (1u64 << m) - 1 };
            let mut cmask = (!hot_mask) & all_mask;
            while cmask != 0 {
                let slot = cmask.trailing_zeros() as usize;
                cmask &= cmask - 1;
                let base = (path_lf[slot] as usize) * k_dim;
                axpy_k_512(u_cold, v_leaf, &mut phi_local[base..base + k_dim], k_dim);
            }

            let mut hmask = hot_mask & all_mask;
            if hmask == 0 {
                return;
            }
            let mut slots = [0u8; 64];
            let mut h_cnt = 0usize;
            while hmask != 0 {
                slots[h_cnt] = hmask.trailing_zeros() as u8;
                h_cnt += 1;
                hmask &= hmask - 1;
            }

            let c_m = coeffs[m];
            let w_last = w_vec[m - 1];
            let c_inner = &coeffs[1..m];
            let w_inner = &w_vec[..m - 1];
            let mut pos = 0usize;

            let one8 = _mm512_set1_pd(1.0);
            let cm8 = _mm512_set1_pd(c_m);
            let a_init8 = _mm512_set1_pd(w_last * c_m);

            while pos + 8 <= h_cnt {
                let s = [
                    usize::from(slots[pos]),
                    usize::from(slots[pos + 1]),
                    usize::from(slots[pos + 2]),
                    usize::from(slots[pos + 3]),
                    usize::from(slots[pos + 4]),
                    usize::from(slots[pos + 5]),
                    usize::from(slots[pos + 6]),
                    usize::from(slots[pos + 7]),
                ];
                let z_vec = _mm512_set_pd(
                    path_z[s[7]],
                    path_z[s[6]],
                    path_z[s[5]],
                    path_z[s[4]],
                    path_z[s[3]],
                    path_z[s[2]],
                    path_z[s[1]],
                    path_z[s[0]],
                );
                let mut q_vec = cm8;
                let mut acc_vec = a_init8;
                for (&ci1, &wi) in c_inner.iter().zip(w_inner).rev() {
                    q_vec = _mm512_fnmadd_pd(z_vec, q_vec, _mm512_set1_pd(ci1));
                    acc_vec = _mm512_fmadd_pd(_mm512_set1_pd(wi), q_vec, acc_vec);
                }
                let u_vec = _mm512_mul_pd(_mm512_sub_pd(one8, z_vec), acc_vec);
                let mut u_arr = [0.0_f64; 8];
                store_f64x8(&mut u_arr, 0, u_vec);
                for (lane, &slot_idx) in s.iter().enumerate() {
                    let base = (path_lf[slot_idx] as usize) * k_dim;
                    axpy_k_512(
                        u_arr[lane],
                        v_leaf,
                        &mut phi_local[base..base + k_dim],
                        k_dim,
                    );
                }
                pos += 8;
            }

            if pos + 4 <= h_cnt {
                let s = [
                    usize::from(slots[pos]),
                    usize::from(slots[pos + 1]),
                    usize::from(slots[pos + 2]),
                    usize::from(slots[pos + 3]),
                ];
                let z_vec = _mm256_set_pd(path_z[s[3]], path_z[s[2]], path_z[s[1]], path_z[s[0]]);
                let mut q_vec = _mm256_set1_pd(c_m);
                let mut acc_vec = _mm256_set1_pd(w_last * c_m);
                for (&ci1, &wi) in c_inner.iter().zip(w_inner).rev() {
                    q_vec = _mm256_fnmadd_pd(z_vec, q_vec, _mm256_set1_pd(ci1));
                    acc_vec = _mm256_fmadd_pd(_mm256_set1_pd(wi), q_vec, acc_vec);
                }
                let u_vec = _mm256_mul_pd(_mm256_sub_pd(_mm256_set1_pd(1.0), z_vec), acc_vec);
                let mut u_arr = [0.0_f64; 4];
                store_f64x4(&mut u_arr, 0, u_vec);
                for (lane, &slot_idx) in s.iter().enumerate() {
                    let base = (path_lf[slot_idx] as usize) * k_dim;
                    axpy_k_512(
                        u_arr[lane],
                        v_leaf,
                        &mut phi_local[base..base + k_dim],
                        k_dim,
                    );
                }
                pos += 4;
            }

            while pos < h_cnt {
                let s0 = usize::from(slots[pos]);
                let z0 = path_z[s0];
                let mut q0 = c_m;
                let mut a0 = w_last * c_m;
                for (&ci1, &wi) in c_inner.iter().zip(w_inner).rev() {
                    q0 = (-z0).mul_add(q0, ci1);
                    a0 = wi.mul_add(q0, a0);
                }
                let base = (path_lf[s0] as usize) * k_dim;
                axpy_k_512(
                    (1.0 - z0) * a0,
                    v_leaf,
                    &mut phi_local[base..base + k_dim],
                    k_dim,
                );
                pos += 1;
            }
        }

        // --- (d) Pairwise Interactions (NQ=8 ZMM) & 8x8 Tile-Transpose Symmetrization ---

        #[inline]
        #[target_feature(enable = "avx512f,avx512vl,avx512dq")]
        fn propagate_anc_nq8_512<const NQ: usize>(
            anc_gf: &[usize],
            anc_delta: &[[f64; NQ]],
            anc_len: usize,
            db: __m512d,
            gf: usize,
            p: usize,
            out_k: &mut [f64],
        ) {
            let mut i = 0usize;
            while i + 4 <= anc_len {
                let p0 = _mm512_mul_pd(load_f64x8(&anc_delta[i], 0), db);
                let p1 = _mm512_mul_pd(load_f64x8(&anc_delta[i + 1], 0), db);
                let p2 = _mm512_mul_pd(load_f64x8(&anc_delta[i + 2], 0), db);
                let p3 = _mm512_mul_pd(load_f64x8(&anc_delta[i + 3], 0), db);
                let q0 = _mm256_add_pd(_mm512_castpd512_pd256(p0), _mm512_extractf64x4_pd::<1>(p0));
                let q1 = _mm256_add_pd(_mm512_castpd512_pd256(p1), _mm512_extractf64x4_pd::<1>(p1));
                let q2 = _mm256_add_pd(_mm512_castpd512_pd256(p2), _mm512_extractf64x4_pd::<1>(p2));
                let q3 = _mm256_add_pd(_mm512_castpd512_pd256(p3), _mm512_extractf64x4_pd::<1>(p3));
                let dots = hsum4_batch4_exact(q0, q1, q2, q3);
                for (lane, &v_dot) in dots.iter().enumerate() {
                    let gi = anc_gf[i + lane];
                    out_k[gi * p + gf] += v_dot;
                    out_k[gf * p + gi] += v_dot;
                }
                i += 4;
            }
            while i < anc_len {
                let v_dot = hsum8_exact(_mm512_mul_pd(load_f64x8(&anc_delta[i], 0), db));
                let gi = anc_gf[i];
                out_k[gi * p + gf] += v_dot;
                out_k[gf * p + gi] += v_dot;
                i += 1;
            }
        }

        #[allow(clippy::too_many_arguments)]
        #[target_feature(enable = "avx512f,avx512vl,avx512dq")]
        pub(in crate::kernels::shap_simd) fn inter_propagate_ancestors(
            anc_gf: &[usize],
            anc_delta: &[f64],
            anc_len: usize,
            d_b: &[f64],
            nq: usize,
            gf: usize,
            p: usize,
            out_k: &mut [f64],
        ) -> bool {
            if nq == 8 {
                let db = load_f64x8(d_b, 0);
                let mut i = 0usize;
                while i + 4 <= anc_len {
                    let p0 = _mm512_mul_pd(load_f64x8(anc_delta, i * 8), db);
                    let p1 = _mm512_mul_pd(load_f64x8(anc_delta, (i + 1) * 8), db);
                    let p2 = _mm512_mul_pd(load_f64x8(anc_delta, (i + 2) * 8), db);
                    let p3 = _mm512_mul_pd(load_f64x8(anc_delta, (i + 3) * 8), db);
                    let q0 =
                        _mm256_add_pd(_mm512_castpd512_pd256(p0), _mm512_extractf64x4_pd::<1>(p0));
                    let q1 =
                        _mm256_add_pd(_mm512_castpd512_pd256(p1), _mm512_extractf64x4_pd::<1>(p1));
                    let q2 =
                        _mm256_add_pd(_mm512_castpd512_pd256(p2), _mm512_extractf64x4_pd::<1>(p2));
                    let q3 =
                        _mm256_add_pd(_mm512_castpd512_pd256(p3), _mm512_extractf64x4_pd::<1>(p3));
                    let dots = hsum4_batch4_exact(q0, q1, q2, q3);
                    for (lane, &v_dot) in dots.iter().enumerate() {
                        if !v_dot.is_finite() {
                            return false;
                        }
                        let gi = anc_gf[i + lane];
                        out_k[gi * p + gf] += v_dot;
                        out_k[gf * p + gi] += v_dot;
                    }
                    i += 4;
                }
                while i < anc_len {
                    let v_dot = hsum8_exact(_mm512_mul_pd(load_f64x8(anc_delta, i * 8), db));
                    if !v_dot.is_finite() {
                        return false;
                    }
                    let gi = anc_gf[i];
                    out_k[gi * p + gf] += v_dot;
                    out_k[gf * p + gi] += v_dot;
                    i += 1;
                }
                true
            } else if nq >= 16 {
                for i in 0..anc_len {
                    let delta = &anc_delta[i * nq..(i + 1) * nq];
                    let mut acc8 = _mm512_setzero_pd();
                    let mut q = 0usize;
                    while q + 8 <= nq {
                        acc8 = _mm512_add_pd(
                            acc8,
                            _mm512_mul_pd(load_f64x8(delta, q), load_f64x8(d_b, q)),
                        );
                        q += 8;
                    }
                    let mut v_dot = hsum8_exact(acc8);
                    while q < nq {
                        v_dot += delta[q] * d_b[q];
                        q += 1;
                    }
                    if !v_dot.is_finite() {
                        return false;
                    }
                    let gi = anc_gf[i];
                    out_k[gi * p + gf] += v_dot;
                    out_k[gf * p + gi] += v_dot;
                }
                true
            } else {
                avx2::inter_propagate_ancestors(anc_gf, anc_delta, anc_len, d_b, nq, gf, p, out_k)
            }
        }

        struct HotInterState512<'a, const NQ: usize> {
            nodes: &'a [LinearSimdNode<NQ>],
            rep_cold_quad: &'a [f64],
            rule: &'a FixedGlSimdRule<NQ>,
            x_local: &'a [f64],
            p: usize,
            self_nested_mask: u64,
            anc_gf: [usize; HOT_INTER_MAX_ANC],
            anc_delta: [[f64; NQ]; HOT_INTER_MAX_ANC],
            main_k: &'a mut [f64],
            out_k: &'a mut [f64],
            hot_dir_cache: &'a mut [u8],
            feat_o_cache: &'a mut [u64],
            p_cache: &'a mut [f64],
        }

        #[allow(clippy::too_many_arguments)]
        #[target_feature(enable = "avx512f,avx512vl,avx512dq")]
        fn eval_inter_nq8_cold<const NQ: usize>(
            st: &mut HotInterState512<'_, NQ>,
            child_id: u32,
            leaf_val: f64,
            z_e: f64,
            z_zero: bool,
            feat_o: u64,
            p_parent: __m512d,
            anc_len: usize,
        ) -> (__m512d, __m512d) {
            if z_zero {
                let z = _mm512_setzero_pd();
                return (z, z);
            }
            if child_id == u32::MAX {
                let vz = _mm512_set1_pd(leaf_val * z_e);
                (_mm512_mul_pd(p_parent, vz), vz)
            } else {
                let zv = _mm512_set1_pd(z_e);
                let (b, h) = eval_inter_nq8::<NQ, true>(
                    st,
                    child_id as usize,
                    feat_o,
                    _mm512_mul_pd(p_parent, zv),
                    anc_len,
                );
                (b, _mm512_mul_pd(zv, h))
            }
        }

        #[target_feature(enable = "avx512f,avx512vl,avx512dq")]
        fn eval_inter_nq8<const NQ: usize, const HAS_REP: bool>(
            st: &mut HotInterState512<'_, NQ>,
            id: usize,
            feat_o: u64,
            p_node: __m512d,
            anc_len: usize,
        ) -> (__m512d, __m512d) {
            let n = &st.nodes[id];
            let lf = usize::from(n.local_feat);
            let val = st.x_local[lf];
            let hot_dir = usize::from(!n.eval_goes_left(val));
            let cold_dir = hot_dir ^ 1;

            if HAS_REP {
                st.hot_dir_cache[id] = hot_dir as u8;
                st.feat_o_cache[id] = feat_o;
                if ((feat_o >> lf) & 1) == 0 {
                    let (bl, mhl) = eval_inter_nq8_cold::<NQ>(
                        st,
                        n.child[0],
                        n.leaf_val[0],
                        n.r_child[0],
                        (n.flags & LIN_SIMD_FLAG_LEFT_Z_ZERO) != 0,
                        feat_o,
                        p_node,
                        anc_len,
                    );
                    let (br, mhr) = eval_inter_nq8_cold::<NQ>(
                        st,
                        n.child[1],
                        n.leaf_val[1],
                        n.r_child[1],
                        (n.flags & LIN_SIMD_FLAG_RIGHT_Z_ZERO) != 0,
                        feat_o,
                        p_node,
                        anc_len,
                    );
                    return (_mm512_add_pd(bl, br), _mm512_add_pd(mhl, mhr));
                }
            }

            let hot_child = n.child[hot_dir];
            let cold_child = n.child[cold_dir];
            let hot_pm = load_f64x8(&n.hot_p_mult[hot_dir], 0);
            let hot_d = load_f64x8(&n.hot_delta[hot_dir], 0);
            let z_cold = n.r_child[cold_dir];
            let cold_z_zero = ((n.flags >> (2 + cold_dir)) & 1) != 0;
            let push_anc = !HAS_REP || ((st.self_nested_mask >> lf) & 1) == 0;
            let gf = n.feature as usize;
            let omu = load_f64x8(&st.rule.one_minus_u, 0);

            if HAS_REP && !push_anc {
                store_f64x8(st.p_cache, id * 8, p_node);
            }

            if (!HAS_REP || n.rep_offset == u32::MAX) && (hot_child & cold_child) == u32::MAX {
                let hv = _mm512_set1_pd(n.leaf_val[hot_dir]);
                let mut b_out = _mm512_mul_pd(_mm512_mul_pd(p_node, hot_pm), hv);
                let mut h_out = _mm512_mul_pd(hot_pm, hv);
                let mut phi_delta = hsum8_exact(_mm512_mul_pd(hot_d, b_out));
                if !cold_z_zero {
                    let cold_val = n.leaf_val[cold_dir];
                    let vz = _mm512_set1_pd(cold_val * z_cold);
                    let pvz = _mm512_mul_pd(p_node, vz);
                    b_out = _mm512_add_pd(b_out, _mm512_mul_pd(pvz, omu));
                    h_out = _mm512_add_pd(h_out, _mm512_mul_pd(vz, omu));
                    phi_delta -= hsum8_exact(pvz);
                    st.main_k[gf] += phi_delta;
                    if push_anc && anc_len > 0 {
                        let s = _mm512_set1_pd(0.5 * z_cold * (n.leaf_val[hot_dir] - cold_val));
                        let db = _mm512_mul_pd(p_node, s);
                        propagate_anc_nq8_512(
                            &st.anc_gf,
                            &st.anc_delta,
                            anc_len,
                            db,
                            gf,
                            st.p,
                            st.out_k,
                        );
                    }
                } else {
                    st.main_k[gf] += phi_delta;
                }
                return (b_out, h_out);
            }

            let (mut b_out, mut h_out, h_hot) = if hot_child == u32::MAX {
                let v = _mm512_set1_pd(n.leaf_val[hot_dir]);
                (
                    _mm512_mul_pd(_mm512_mul_pd(p_node, hot_pm), v),
                    _mm512_mul_pd(hot_pm, v),
                    v,
                )
            } else {
                let p_child = _mm512_mul_pd(p_node, hot_pm);
                let next_anc = if push_anc {
                    st.anc_gf[anc_len] = gf;
                    store_f64x8(&mut st.anc_delta[anc_len], 0, hot_d);
                    anc_len + 1
                } else {
                    anc_len
                };
                let (b, hh) = eval_inter_nq8::<NQ, HAS_REP>(
                    st,
                    hot_child as usize,
                    feat_o,
                    p_child,
                    next_anc,
                );
                (b, _mm512_mul_pd(hot_pm, hh), hh)
            };
            let mut phi_delta = hsum8_exact(_mm512_mul_pd(hot_d, b_out));

            if cold_z_zero {
                st.main_k[gf] += phi_delta;
                return (b_out, h_out);
            }

            let cold_feat_o = if HAS_REP {
                feat_o & !(1u64 << lf)
            } else {
                feat_o
            };

            let h_cold = if !HAS_REP || n.rep_offset == u32::MAX {
                if cold_child == u32::MAX {
                    let v = _mm512_set1_pd(n.leaf_val[cold_dir]);
                    let vz = _mm512_set1_pd(n.leaf_val[cold_dir] * z_cold);
                    let pvz = _mm512_mul_pd(p_node, vz);
                    b_out = _mm512_add_pd(b_out, _mm512_mul_pd(pvz, omu));
                    h_out = _mm512_add_pd(h_out, _mm512_mul_pd(vz, omu));
                    phi_delta -= hsum8_exact(pvz);
                    v
                } else {
                    let mc = _mm512_mul_pd(_mm512_set1_pd(z_cold), omu);
                    let p_child = _mm512_mul_pd(p_node, mc);
                    let neg_inv = load_f64x8(&st.rule.neg_inv_one_minus_u, 0);
                    let next_anc = if push_anc {
                        st.anc_gf[anc_len] = gf;
                        store_f64x8(&mut st.anc_delta[anc_len], 0, neg_inv);
                        anc_len + 1
                    } else {
                        anc_len
                    };
                    let (b_cold, hc) = eval_inter_nq8::<NQ, HAS_REP>(
                        st,
                        cold_child as usize,
                        cold_feat_o,
                        p_child,
                        next_anc,
                    );
                    phi_delta += hsum8_exact(_mm512_mul_pd(neg_inv, b_cold));
                    b_out = _mm512_add_pd(b_out, b_cold);
                    h_out = _mm512_add_pd(h_out, _mm512_mul_pd(mc, hc));
                    hc
                }
            } else {
                let off = n.rep_offset as usize;
                let z_new = st.rep_cold_quad[off] * z_cold;
                let cps = load_f64x8(st.rep_cold_quad, off + 1);
                let dc = load_f64x8(st.rep_cold_quad, off + 1 + NQ);
                let (b_cold, hc) = if cold_child == u32::MAX {
                    let v = _mm512_set1_pd(n.leaf_val[cold_dir]);
                    let vz_new = _mm512_set1_pd(z_new * n.leaf_val[cold_dir]);
                    let bc = _mm512_mul_pd(_mm512_mul_pd(p_node, vz_new), cps);
                    h_out = _mm512_add_pd(h_out, _mm512_mul_pd(vz_new, cps));
                    (bc, v)
                } else {
                    let mc = _mm512_mul_pd(_mm512_set1_pd(z_new), cps);
                    let p_child = _mm512_mul_pd(p_node, mc);
                    let (bc, hc) = eval_inter_nq8::<NQ, true>(
                        st,
                        cold_child as usize,
                        cold_feat_o,
                        p_child,
                        anc_len,
                    );
                    h_out = _mm512_add_pd(h_out, _mm512_mul_pd(mc, hc));
                    (bc, hc)
                };
                phi_delta += hsum8_exact(_mm512_mul_pd(dc, b_cold));
                b_out = _mm512_add_pd(b_out, b_cold);
                hc
            };

            st.main_k[gf] += phi_delta;

            if push_anc && anc_len > 0 {
                let db = _mm512_mul_pd(
                    _mm512_mul_pd(p_node, _mm512_set1_pd(0.5 * z_cold)),
                    _mm512_sub_pd(h_hot, h_cold),
                );
                propagate_anc_nq8_512(&st.anc_gf, &st.anc_delta, anc_len, db, gf, st.p, st.out_k);
            }
            (b_out, h_out)
        }

        #[allow(clippy::too_many_arguments)]
        #[target_feature(enable = "avx512f,avx512vl,avx512dq")]
        pub(in crate::kernels::shap_simd) fn eval_linear_hot_interactions<const NQ: usize>(
            nodes: &[LinearSimdNode<NQ>],
            internal_subtree_mask: &[u64],
            rep_cold_quad: &[f64],
            self_nested_mask: u64,
            local_to_global: &[u32],
            rule: &FixedGlSimdRule<NQ>,
            x_local: &[f64],
            p_features: usize,
            hot_dir_cache: &mut [u8],
            feat_o_cache: &mut [u64],
            p_cache: &mut [f64],
            main_k: &mut [f64],
            out_k: &mut [f64],
        ) {
            let u_t = local_to_global.len();
            if nodes.is_empty() || u_t == 0 {
                return;
            }
            if u_t < 2 {
                eval_linear_hot_tree::<NQ>(
                    nodes,
                    rep_cold_quad,
                    self_nested_mask,
                    rule,
                    x_local,
                    false,
                    main_k,
                );
                return;
            }
            if NQ != 8 {
                avx2::eval_linear_hot_interactions::<NQ>(
                    nodes,
                    internal_subtree_mask,
                    rep_cold_quad,
                    self_nested_mask,
                    local_to_global,
                    rule,
                    x_local,
                    p_features,
                    hot_dir_cache,
                    feat_o_cache,
                    p_cache,
                    main_k,
                    out_k,
                );
                return;
            }

            {
                let mut st = HotInterState512::<NQ> {
                    nodes,
                    rep_cold_quad,
                    rule,
                    x_local,
                    p: p_features,
                    self_nested_mask,
                    anc_gf: [0usize; HOT_INTER_MAX_ANC],
                    anc_delta: [[0.0_f64; NQ]; HOT_INTER_MAX_ANC],
                    main_k,
                    out_k,
                    hot_dir_cache,
                    feat_o_cache,
                    p_cache,
                };
                let p_root = load_f64x8(&rule.w, 0);
                if self_nested_mask == 0 {
                    let _ = eval_inter_nq8::<NQ, false>(&mut st, 0, u64::MAX, p_root, 0);
                    return;
                }
                let _ = eval_inter_nq8::<NQ, true>(&mut st, 0, u64::MAX, p_root, 0);
            }

            run_step2_diff_scalar::<NQ>(
                nodes,
                internal_subtree_mask,
                rep_cold_quad,
                self_nested_mask,
                local_to_global,
                rule,
                p_features,
                hot_dir_cache,
                feat_o_cache,
                p_cache,
                out_k,
            );
        }

        /// In-register 8x8 `f64` pure bitwise transpose (3 stages, 24 shuffle instructions).
        #[inline]
        #[target_feature(enable = "avx512f,avx512vl,avx512dq")]
        fn transpose_8x8_f64(r: [__m512d; 8]) -> [__m512d; 8] {
            // Stage 1: pair adjacent rows within 128-bit lanes.
            let t0 = _mm512_unpacklo_pd(r[0], r[1]);
            let t1 = _mm512_unpackhi_pd(r[0], r[1]);
            let t2 = _mm512_unpacklo_pd(r[2], r[3]);
            let t3 = _mm512_unpackhi_pd(r[2], r[3]);
            let t4 = _mm512_unpacklo_pd(r[4], r[5]);
            let t5 = _mm512_unpackhi_pd(r[4], r[5]);
            let t6 = _mm512_unpacklo_pd(r[6], r[7]);
            let t7 = _mm512_unpackhi_pd(r[6], r[7]);

            // Stage 2: interleave 128-bit lanes across row quads.
            let s0 = _mm512_shuffle_f64x2::<0x88>(t0, t2);
            let s1 = _mm512_shuffle_f64x2::<0x88>(t1, t3);
            let s2 = _mm512_shuffle_f64x2::<0xDD>(t0, t2);
            let s3 = _mm512_shuffle_f64x2::<0xDD>(t1, t3);
            let s4 = _mm512_shuffle_f64x2::<0x88>(t4, t6);
            let s5 = _mm512_shuffle_f64x2::<0x88>(t5, t7);
            let s6 = _mm512_shuffle_f64x2::<0xDD>(t4, t6);
            let s7 = _mm512_shuffle_f64x2::<0xDD>(t5, t7);

            // Stage 3: assemble final 8 transposed rows.
            [
                _mm512_shuffle_f64x2::<0x88>(s0, s4),
                _mm512_shuffle_f64x2::<0x88>(s1, s5),
                _mm512_shuffle_f64x2::<0x88>(s2, s6),
                _mm512_shuffle_f64x2::<0x88>(s3, s7),
                _mm512_shuffle_f64x2::<0xDD>(s0, s4),
                _mm512_shuffle_f64x2::<0xDD>(s1, s5),
                _mm512_shuffle_f64x2::<0xDD>(s2, s6),
                _mm512_shuffle_f64x2::<0xDD>(s3, s7),
            ]
        }

        #[target_feature(enable = "avx512f,avx512vl,avx512dq")]
        pub(in crate::kernels::shap_simd) fn finalize_interactions_matrix(
            active_feats: &[u32],
            p: usize,
            main_k: &[f64],
            out_k: &mut [f64],
        ) {
            if p == 0 || active_feats.is_empty() {
                return;
            }
            if active_feats.len() * 4 < p || p < 8 {
                scalar::finalize_interactions_matrix(active_feats, p, main_k, out_k);
                return;
            }

            let nb = p / 8;
            let full = nb * 8;
            let half = _mm512_set1_pd(0.5);
            let zero = _mm512_setzero_pd();

            for bi in 0..nb {
                let r0 = bi * 8;
                // Diagonal 8x8 tile (strictly upper triangle).
                for r in r0..r0 + 8 {
                    for c in (r + 1)..r0 + 8 {
                        let sym = 0.5 * (out_k[r * p + c] + out_k[c * p + r]) + 0.0;
                        out_k[r * p + c] = sym;
                        out_k[c * p + r] = sym;
                    }
                }
                // Off-diagonal 8x8 tile pairs (bi < bj).
                for bj in (bi + 1)..nb {
                    let c0 = bj * 8;
                    let a = [
                        load_f64x8(out_k, r0 * p + c0),
                        load_f64x8(out_k, (r0 + 1) * p + c0),
                        load_f64x8(out_k, (r0 + 2) * p + c0),
                        load_f64x8(out_k, (r0 + 3) * p + c0),
                        load_f64x8(out_k, (r0 + 4) * p + c0),
                        load_f64x8(out_k, (r0 + 5) * p + c0),
                        load_f64x8(out_k, (r0 + 6) * p + c0),
                        load_f64x8(out_k, (r0 + 7) * p + c0),
                    ];
                    let b = [
                        load_f64x8(out_k, c0 * p + r0),
                        load_f64x8(out_k, (c0 + 1) * p + r0),
                        load_f64x8(out_k, (c0 + 2) * p + r0),
                        load_f64x8(out_k, (c0 + 3) * p + r0),
                        load_f64x8(out_k, (c0 + 4) * p + r0),
                        load_f64x8(out_k, (c0 + 5) * p + r0),
                        load_f64x8(out_k, (c0 + 6) * p + r0),
                        load_f64x8(out_k, (c0 + 7) * p + r0),
                    ];
                    let bt = transpose_8x8_f64(b);
                    let s = [
                        _mm512_add_pd(_mm512_mul_pd(half, _mm512_add_pd(a[0], bt[0])), zero),
                        _mm512_add_pd(_mm512_mul_pd(half, _mm512_add_pd(a[1], bt[1])), zero),
                        _mm512_add_pd(_mm512_mul_pd(half, _mm512_add_pd(a[2], bt[2])), zero),
                        _mm512_add_pd(_mm512_mul_pd(half, _mm512_add_pd(a[3], bt[3])), zero),
                        _mm512_add_pd(_mm512_mul_pd(half, _mm512_add_pd(a[4], bt[4])), zero),
                        _mm512_add_pd(_mm512_mul_pd(half, _mm512_add_pd(a[5], bt[5])), zero),
                        _mm512_add_pd(_mm512_mul_pd(half, _mm512_add_pd(a[6], bt[6])), zero),
                        _mm512_add_pd(_mm512_mul_pd(half, _mm512_add_pd(a[7], bt[7])), zero),
                    ];
                    for (k, &sv) in s.iter().enumerate() {
                        store_f64x8(out_k, (r0 + k) * p + c0, sv);
                    }
                    let st = transpose_8x8_f64(s);
                    for (k, &stv) in st.iter().enumerate() {
                        store_f64x8(out_k, (c0 + k) * p + r0, stv);
                    }
                }
            }

            // Remainder border rows/columns `[full..p)`.
            for r in 0..full {
                for c in full..p {
                    let sym = 0.5 * (out_k[r * p + c] + out_k[c * p + r]) + 0.0;
                    out_k[r * p + c] = sym;
                    out_k[c * p + r] = sym;
                }
            }
            for r in full..p {
                for c in (r + 1)..p {
                    let sym = 0.5 * (out_k[r * p + c] + out_k[c * p + r]) + 0.0;
                    out_k[r * p + c] = sym;
                    out_k[c * p + r] = sym;
                }
            }

            // Diagonal main-effect recovery strictly on active features.
            for &gi_u32 in active_feats {
                let gi = gi_u32 as usize;
                let row_off = gi * p;
                out_k[row_off + gi] = 0.0;
                let row = &out_k[row_off..row_off + p];
                let mut acc = _mm512_setzero_pd();
                let mut c = 0usize;
                while c + 8 <= p {
                    acc = _mm512_add_pd(acc, load_f64x8(row, c));
                    c += 8;
                }
                let mut off_sum = hsum8_exact(acc);
                while c < p {
                    off_sum += row[c];
                    c += 1;
                }
                out_k[row_off + gi] = (main_k[gi] - off_sum) + 0.0;
            }
        }
    }

    // =========================================================================
    // AVX-512 VPOPCNTDQ Submodule
    // (`#[target_feature(enable = "avx512f,avx512vl,avx512dq,avx512vpopcntdq")]`)
    // =========================================================================
    pub(super) mod avx512_vpopcntdq {
        use core::arch::x86_64::{
            __m256d, __m256i, __m512d, __m512i, _mm256_add_pd, _mm256_and_si256,
            _mm256_loadu_si256, _mm256_mul_pd, _mm256_popcnt_epi64, _mm256_set1_epi64x,
            _mm256_set1_pd, _mm256_setzero_pd, _mm256_storeu_pd, _mm512_add_pd,
            _mm512_alignr_epi64, _mm512_and_si512, _mm512_loadu_epi64, _mm512_mul_pd,
            _mm512_popcnt_epi64, _mm512_set1_epi64, _mm512_set1_pd, _mm512_setzero_pd,
            _mm512_setzero_si512, _mm512_storeu_epi64, _mm512_storeu_pd, _mm512_ternarylogic_epi64,
        };
        #[cfg(not(miri))]
        use core::arch::x86_64::{_mm256_cvtepu64_pd, _mm512_cvtepu64_pd};
        #[cfg(miri)]
        use core::arch::x86_64::{_mm256_set_pd, _mm256_storeu_si256, _mm512_set_pd};

        use super::*;

        #[inline]
        #[target_feature(enable = "avx512f,avx512vl,avx512dq,avx512vpopcntdq")]
        #[allow(unsafe_code)]
        fn load_u64x8(s: &[u64], off: usize) -> __m512i {
            let sub = &s[off..off + 8];
            let ptr = sub.as_ptr().cast::<i64>();
            // SAFETY: `sub` has length 8 (`64` initialized bytes with full 64-byte provenance);
            // `_mm512_loadu_epi64` requires no alignment beyond 1 byte.
            unsafe { _mm512_loadu_epi64(ptr) }
        }

        #[inline]
        #[target_feature(enable = "avx512f,avx512vl,avx512dq,avx512vpopcntdq")]
        #[allow(unsafe_code)]
        fn store_u64x8(s: &mut [u64], off: usize, v: __m512i) {
            let sub = &mut s[off..off + 8];
            let ptr = sub.as_mut_ptr().cast::<i64>();
            // SAFETY: `sub` has length 8 (`64` writable bytes with exclusive 64-byte provenance);
            // `_mm512_storeu_epi64` requires no alignment beyond 1 byte.
            unsafe { _mm512_storeu_epi64(ptr, v) };
        }

        #[inline]
        #[target_feature(enable = "avx512f,avx512vl,avx512dq,avx512vpopcntdq")]
        #[allow(unsafe_code)]
        fn load_u64x4(s: &[u64], off: usize) -> __m256i {
            let sub = &s[off..off + 4];
            let ptr = sub.as_ptr().cast::<__m256i>();
            // SAFETY: `sub` has length 4 (`32` initialized bytes with full 32-byte provenance);
            // `_mm256_loadu_si256` requires no alignment beyond 1 byte.
            unsafe { _mm256_loadu_si256(ptr) }
        }

        #[inline]
        #[target_feature(enable = "avx512f,avx512vl,avx512dq,avx512vpopcntdq")]
        #[allow(unsafe_code)]
        fn store_f64x8(s: &mut [f64], off: usize, v: __m512d) {
            let sub = &mut s[off..off + 8];
            let ptr = sub.as_mut_ptr();
            // SAFETY: `sub` has length 8 (`64` writable bytes with exclusive 64-byte provenance);
            // `_mm512_storeu_pd` requires no alignment beyond 1 byte.
            unsafe { _mm512_storeu_pd(ptr, v) };
        }

        #[inline]
        #[target_feature(enable = "avx512f,avx512vl,avx512dq,avx512vpopcntdq")]
        #[allow(unsafe_code)]
        fn store_f64x4(s: &mut [f64], off: usize, v: __m256d) {
            let sub = &mut s[off..off + 4];
            let ptr = sub.as_mut_ptr();
            // SAFETY: `sub` has length 4 (`32` writable bytes with exclusive 32-byte provenance);
            // `_mm256_storeu_pd` requires no alignment beyond 1 byte.
            unsafe { _mm256_storeu_pd(ptr, v) };
        }

        #[cfg(miri)]
        #[inline]
        #[target_feature(enable = "avx512f,avx512vl,avx512dq,avx512vpopcntdq")]
        #[allow(unsafe_code)]
        fn store_u64x4(s: &mut [u64], off: usize, v: __m256i) {
            let sub = &mut s[off..off + 4];
            let ptr = sub.as_mut_ptr().cast::<__m256i>();
            // SAFETY: `sub` has length 4 (`32` writable bytes with exclusive 32-byte provenance);
            // `_mm256_storeu_si256` requires no alignment beyond 1 byte.
            unsafe { _mm256_storeu_si256(ptr, v) };
        }

        #[inline]
        #[target_feature(enable = "avx512f,avx512vl,avx512dq,avx512vpopcntdq")]
        fn cvtepu64_pd_512(v: __m512i) -> __m512d {
            #[cfg(not(miri))]
            {
                _mm512_cvtepu64_pd(v)
            }
            #[cfg(miri)]
            {
                let mut lanes = [0u64; 8];
                store_u64x8(&mut lanes, 0, v);
                _mm512_set_pd(
                    lanes[7] as f64,
                    lanes[6] as f64,
                    lanes[5] as f64,
                    lanes[4] as f64,
                    lanes[3] as f64,
                    lanes[2] as f64,
                    lanes[1] as f64,
                    lanes[0] as f64,
                )
            }
        }

        #[inline]
        #[target_feature(enable = "avx512f,avx512vl,avx512dq,avx512vpopcntdq")]
        fn cvtepu64_pd_256(v: __m256i) -> __m256d {
            #[cfg(not(miri))]
            {
                _mm256_cvtepu64_pd(v)
            }
            #[cfg(miri)]
            {
                let mut lanes = [0u64; 4];
                store_u64x4(&mut lanes, 0, v);
                _mm256_set_pd(
                    lanes[3] as f64,
                    lanes[2] as f64,
                    lanes[1] as f64,
                    lanes[0] as f64,
                )
            }
        }

        #[inline]
        #[target_feature(enable = "avx512f,avx512vl,avx512dq,avx512vpopcntdq")]
        fn popcnt_epi64x8(v: __m512i) -> __m512i {
            _mm512_popcnt_epi64(v)
        }

        #[inline]
        #[target_feature(enable = "avx512f,avx512vl,avx512dq,avx512vpopcntdq")]
        fn popcnt_epi64x4_vl(v: __m256i) -> __m256i {
            _mm256_popcnt_epi64(v)
        }

        #[allow(clippy::too_many_arguments)]
        #[target_feature(enable = "avx512f,avx512vl,avx512dq,avx512vpopcntdq")]
        pub(in crate::kernels::shap_simd) fn interventional_leaf_bitmask_weights(
            alive_mask: u64,
            r: usize,
            pos_masks: &[u64],
            neg_beta_weights: &[f64],
            pos_beta_weights: &[f64],
            cnt_scratch: &mut [u64],
            nz_cnt_scratch: &mut [u64],
            nz_wpos_scratch: &mut [f64],
            pos_sums_out: &mut [f64],
        ) -> f64 {
            if r == 0 {
                return scalar::interventional_leaf_bitmask_weights(
                    alive_mask,
                    0,
                    pos_masks,
                    neg_beta_weights,
                    pos_beta_weights,
                    cnt_scratch,
                    nz_cnt_scratch,
                    nz_wpos_scratch,
                    pos_sums_out,
                );
            }

            let mut neg_sum = 0.0_f64;

            if r <= 8 {
                let mut c0 = alive_mask;
                let mut cnt_hi = _mm512_setzero_si512();
                for &pi in pos_masks.iter().take(r) {
                    let v_pi = _mm512_set1_epi64(pi as i64);
                    let v_prev = _mm512_alignr_epi64::<7>(cnt_hi, _mm512_set1_epi64(c0 as i64));
                    cnt_hi = _mm512_ternarylogic_epi64::<0xCA>(v_pi, v_prev, cnt_hi);
                    c0 &= !pi;
                }
                let mut hi_arr = [0u64; 8];
                store_u64x8(&mut hi_arr, 0, cnt_hi);
                cnt_scratch[0] = c0;
                cnt_scratch[1..=r].copy_from_slice(&hi_arr[..r]);

                if !neg_beta_weights.is_empty() {
                    let k0 = c0.count_ones();
                    if k0 > 0 {
                        neg_sum += (k0 as f64) * neg_beta_weights[0];
                    }
                    let mut pop_arr = [0u64; 8];
                    store_u64x8(&mut pop_arr, 0, popcnt_epi64x8(cnt_hi));
                    for idx in 0..r {
                        let k = pop_arr[idx];
                        if k > 0 {
                            neg_sum += (k as f64) * neg_beta_weights[idx + 1];
                        }
                    }
                }
            } else {
                cnt_scratch[0] = alive_mask;
                for (i, &pi) in pos_masks.iter().enumerate().take(r) {
                    let not_pi = !pi;
                    cnt_scratch[i + 1] = cnt_scratch[i] & pi;
                    let mut c = i;
                    if c >= 8 {
                        let v_pi = _mm512_set1_epi64(pi as i64);
                        while c >= 8 {
                            let base = c - 7;
                            let v_cur = load_u64x8(cnt_scratch, base);
                            let v_prev = load_u64x8(cnt_scratch, base - 1);
                            let v_res = _mm512_ternarylogic_epi64::<0xCA>(v_pi, v_prev, v_cur);
                            store_u64x8(cnt_scratch, base, v_res);
                            c -= 8;
                        }
                    }
                    while c >= 1 {
                        cnt_scratch[c] = (cnt_scratch[c] & not_pi) | (cnt_scratch[c - 1] & pi);
                        c -= 1;
                    }
                    cnt_scratch[0] &= not_pi;
                }

                if !neg_beta_weights.is_empty() {
                    let total = r + 1;
                    let mut c = 0usize;
                    let mut pop_arr = [0u64; 8];
                    while c + 8 <= total {
                        let v_pop = popcnt_epi64x8(load_u64x8(cnt_scratch, c));
                        store_u64x8(&mut pop_arr, 0, v_pop);
                        for lane in 0..8 {
                            let k = pop_arr[lane];
                            if k > 0 {
                                neg_sum += (k as f64) * neg_beta_weights[c + lane];
                            }
                        }
                        c += 8;
                    }
                    while c < total {
                        let k = cnt_scratch[c].count_ones();
                        if k > 0 {
                            neg_sum += (k as f64) * neg_beta_weights[c];
                        }
                        c += 1;
                    }
                }
            }

            let mut nz_len = 0usize;
            for (c, &mask_c) in cnt_scratch.iter().enumerate().take(r + 1).skip(1) {
                if mask_c != 0 {
                    nz_cnt_scratch[nz_len] = mask_c;
                    nz_wpos_scratch[nz_len] = pos_beta_weights[c - 1];
                    nz_len += 1;
                }
            }

            if nz_len == 0 {
                pos_sums_out[..r].fill(0.0);
                return neg_sum;
            }

            let mut i = 0usize;
            while i + 8 <= r {
                let v_pi = load_u64x8(pos_masks, i);
                let mut pos_acc = _mm512_setzero_pd();
                for j in 0..nz_len {
                    let v_and = _mm512_and_si512(v_pi, _mm512_set1_epi64(nz_cnt_scratch[j] as i64));
                    let v_pop = popcnt_epi64x8(v_and);
                    let v_kf = cvtepu64_pd_512(v_pop);
                    pos_acc = _mm512_add_pd(
                        pos_acc,
                        _mm512_mul_pd(v_kf, _mm512_set1_pd(nz_wpos_scratch[j])),
                    );
                }
                store_f64x8(pos_sums_out, i, pos_acc);
                i += 8;
            }
            if i + 4 <= r {
                let v_pi = load_u64x4(pos_masks, i);
                let mut pos_acc = _mm256_setzero_pd();
                for j in 0..nz_len {
                    let v_and =
                        _mm256_and_si256(v_pi, _mm256_set1_epi64x(nz_cnt_scratch[j] as i64));
                    let v_pop = popcnt_epi64x4_vl(v_and);
                    let v_kf = cvtepu64_pd_256(v_pop);
                    pos_acc = _mm256_add_pd(
                        pos_acc,
                        _mm256_mul_pd(v_kf, _mm256_set1_pd(nz_wpos_scratch[j])),
                    );
                }
                store_f64x4(pos_sums_out, i, pos_acc);
                i += 4;
            }
            while i < r {
                let pi = pos_masks[i];
                let mut pos_sum = 0.0_f64;
                for j in 0..nz_len {
                    let k = (nz_cnt_scratch[j] & pi).count_ones();
                    pos_sum += (k as f64) * nz_wpos_scratch[j];
                }
                pos_sums_out[i] = pos_sum;
                i += 1;
            }
            neg_sum
        }
    }

    /// Shared Step-2 self-nested difference walk invoked after Step-1 SIMD pass when
    /// `self_nested_mask != 0`.
    #[allow(clippy::too_many_arguments)]
    fn run_step2_diff_scalar<const NQ: usize>(
        nodes: &[LinearSimdNode<NQ>],
        internal_subtree_mask: &[u64],
        rep_cold_quad: &[f64],
        self_nested_mask: u64,
        local_to_global: &[u32],
        rule: &FixedGlSimdRule<NQ>,
        p_features: usize,
        hot_dir_cache: &[u8],
        feat_o_cache: &[u64],
        p_cache: &[f64],
        out_k: &mut [f64],
    ) {
        scalar::run_step2_diff::<NQ>(
            nodes,
            internal_subtree_mask,
            rep_cold_quad,
            self_nested_mask,
            local_to_global,
            rule,
            p_features,
            hot_dir_cache,
            feat_o_cache,
            p_cache,
            out_k,
        );
    }
}

// ---------------------------------------------------------------------------
// Public Safe Zero-Allocation L0 APIs
// ---------------------------------------------------------------------------

// --- (a) LinearTreeShap Fixed-Order (`NQ in {1, 2, 4, 8}`) & General-`NQ` Kernels ---

/// Single-entry whole-tree pure-numerical Linear TreeSHAP (`NQ in {1, 2, 4, 8}`).
///
/// `x_local` contains the tree's `U_t <= 64` local feature values
/// (`x_local[lf] = row.feature_f64(local_to_global[lf])`); accumulates attributions into
/// `phi_out` (indexed by `lf` if `local_out`, else `node.feature`).
///
/// Guarantees `0`-ULP `Scalar == Avx2 == Avx512` parity.
#[allow(clippy::too_many_arguments)]
#[inline]
pub fn eval_linear_hot_tree_simd<const NQ: usize>(
    nodes: &[LinearSimdNode<NQ>],
    rep_cold_quad: &[f64],
    self_nested_mask: u64,
    rule: &FixedGlSimdRule<NQ>,
    x_local: &[f64],
    local_out: bool,
    phi_out: &mut [f64],
    backend: KernelBackend,
) {
    if NQ == 1 {
        scalar::eval_linear_hot_tree::<NQ>(
            nodes,
            rep_cold_quad,
            self_nested_mask,
            rule,
            x_local,
            local_out,
            phi_out,
        );
        return;
    }
    #[cfg(target_arch = "x86_64")]
    {
        if NQ <= 4 {
            let use_avx2 = match backend {
                KernelBackend::Scalar => false,
                KernelBackend::Auto | KernelBackend::Avx2 => is_shap_avx2_fma_available(),
                KernelBackend::Avx512 => is_avx512_available() && is_shap_avx2_fma_available(),
            };
            if use_avx2 {
                #[allow(unsafe_code)]
                // SAFETY: `is_shap_avx2_fma_available()` verified runtime AVX2+FMA support on
                // x86_64 immediately prior to this call.
                unsafe {
                    simd_x86::avx2::eval_linear_hot_tree::<NQ>(
                        nodes,
                        rep_cold_quad,
                        self_nested_mask,
                        rule,
                        x_local,
                        local_out,
                        phi_out,
                    );
                }
                return;
            }
        } else {
            match resolve_shap_backend(backend) {
                KernelBackend::Avx512 => {
                    #[allow(unsafe_code)]
                    // SAFETY: `resolve_shap_backend` verified runtime support for
                    // avx512f+avx512vl+avx512dq on x86_64 before returning `KernelBackend::Avx512`.
                    unsafe {
                        simd_x86::avx512::eval_linear_hot_tree::<NQ>(
                            nodes,
                            rep_cold_quad,
                            self_nested_mask,
                            rule,
                            x_local,
                            local_out,
                            phi_out,
                        );
                    }
                    return;
                }
                KernelBackend::Avx2 => {
                    #[allow(unsafe_code)]
                    // SAFETY: `resolve_shap_backend` verified runtime support for avx2+fma on
                    // x86_64 before returning `KernelBackend::Avx2`.
                    unsafe {
                        simd_x86::avx2::eval_linear_hot_tree::<NQ>(
                            nodes,
                            rep_cold_quad,
                            self_nested_mask,
                            rule,
                            x_local,
                            local_out,
                            phi_out,
                        );
                    }
                    return;
                }
                _ => {}
            }
        }
    }
    #[cfg(not(target_arch = "x86_64"))]
    let _ = backend;

    scalar::eval_linear_hot_tree::<NQ>(
        nodes,
        rep_cold_quad,
        self_nested_mask,
        rule,
        x_local,
        local_out,
        phi_out,
    );
}

/// 4-row coalesced single-entry whole-tree pure-numerical Linear TreeSHAP (`NQ in {1, 2, 4, 8}`).
///
/// Shares top-down `(p_node, feat_o)` across active rows via a 4-bit `group_mask`, splitting
/// only when rows diverge on a node threshold and coalescing two-leaf parents (`> 50%` of nodes).
/// Guarantees **`0`-ULP bit identity** vs `4 × eval_linear_hot_tree_simd` across `Scalar`,
/// `Avx2`, and `Avx512`.
#[allow(clippy::too_many_arguments)]
#[inline]
pub fn eval_linear_hot_tree_batch4_simd<const NQ: usize>(
    nodes: &[LinearSimdNode<NQ>],
    rep_cold_quad: &[f64],
    self_nested_mask: u64,
    rule: &FixedGlSimdRule<NQ>,
    x_local_batch4: &[[f64; 4]],
    local_out: bool,
    phi_outs: &mut [&mut [f64]; 4],
    backend: KernelBackend,
) {
    if NQ == 1 {
        scalar::eval_linear_hot_tree_batch4::<NQ>(
            nodes,
            rep_cold_quad,
            self_nested_mask,
            rule,
            x_local_batch4,
            local_out,
            phi_outs,
        );
        return;
    }
    #[cfg(target_arch = "x86_64")]
    {
        if NQ <= 4 {
            let use_avx2 = match backend {
                KernelBackend::Scalar => false,
                KernelBackend::Auto | KernelBackend::Avx2 => is_shap_avx2_fma_available(),
                KernelBackend::Avx512 => is_avx512_available() && is_shap_avx2_fma_available(),
            };
            if use_avx2 {
                #[allow(unsafe_code)]
                // SAFETY: `is_shap_avx2_fma_available()` verified runtime AVX2+FMA support on
                // x86_64 immediately prior to this call.
                unsafe {
                    simd_x86::avx2::eval_linear_hot_tree_batch4::<NQ>(
                        nodes,
                        rep_cold_quad,
                        self_nested_mask,
                        rule,
                        x_local_batch4,
                        local_out,
                        phi_outs,
                    );
                }
                return;
            }
        } else {
            match resolve_shap_backend(backend) {
                KernelBackend::Avx512 => {
                    #[allow(unsafe_code)]
                    // SAFETY: `resolve_shap_backend` verified runtime support for
                    // avx512f+avx512vl+avx512dq on x86_64 before returning `KernelBackend::Avx512`.
                    unsafe {
                        simd_x86::avx512::eval_linear_hot_tree_batch4::<NQ>(
                            nodes,
                            rep_cold_quad,
                            self_nested_mask,
                            rule,
                            x_local_batch4,
                            local_out,
                            phi_outs,
                        );
                    }
                    return;
                }
                KernelBackend::Avx2 => {
                    #[allow(unsafe_code)]
                    // SAFETY: `resolve_shap_backend` verified runtime support for avx2+fma on
                    // x86_64 before returning `KernelBackend::Avx2`.
                    unsafe {
                        simd_x86::avx2::eval_linear_hot_tree_batch4::<NQ>(
                            nodes,
                            rep_cold_quad,
                            self_nested_mask,
                            rule,
                            x_local_batch4,
                            local_out,
                            phi_outs,
                        );
                    }
                    return;
                }
                _ => {}
            }
        }
    }
    #[cfg(not(target_arch = "x86_64"))]
    let _ = backend;

    scalar::eval_linear_hot_tree_batch4::<NQ>(
        nodes,
        rep_cold_quad,
        self_nested_mask,
        rule,
        x_local_batch4,
        local_out,
        phi_outs,
    );
}

/// Elementwise Hadamard product `dst[q] = a[q] * b[q]` for general-`NQ` quadrature vectors.
///
/// Guarantees `0`-ULP `Scalar == Avx2 == Avx512` bit identity (non-FMA).
#[inline]
pub fn shap_quad_hadamard_into(dst: &mut [f64], a: &[f64], b: &[f64], backend: KernelBackend) {
    assert_eq!(dst.len(), a.len());
    assert_eq!(dst.len(), b.len());
    #[cfg(target_arch = "x86_64")]
    {
        match resolve_shap_backend(backend) {
            KernelBackend::Avx512 => {
                #[allow(unsafe_code)]
                // SAFETY: `resolve_shap_backend` verified runtime support for
                // avx512f+avx512vl+avx512dq on x86_64 before returning `KernelBackend::Avx512`.
                unsafe {
                    simd_x86::avx512::quad_hadamard_into(dst, a, b);
                }
                return;
            }
            KernelBackend::Avx2 => {
                #[allow(unsafe_code)]
                // SAFETY: `resolve_shap_backend` verified runtime support for avx2+fma on x86_64
                // before returning `KernelBackend::Avx2`.
                unsafe {
                    simd_x86::avx2::quad_hadamard_into(dst, a, b);
                }
                return;
            }
            _ => {}
        }
    }
    #[cfg(not(target_arch = "x86_64"))]
    let _ = backend;

    scalar::quad_hadamard_into(dst, a, b);
}

/// Computes `dst[q] = (p[q] * scalar) * scale_vec[q]` for general-`NQ` quadrature vectors.
///
/// Guarantees `0`-ULP `Scalar == Avx2 == Avx512` bit identity (non-FMA).
#[inline]
pub fn shap_quad_scale_mul_into(
    dst: &mut [f64],
    p: &[f64],
    scalar: f64,
    scale_vec: &[f64],
    backend: KernelBackend,
) {
    assert_eq!(dst.len(), p.len());
    assert_eq!(dst.len(), scale_vec.len());
    #[cfg(target_arch = "x86_64")]
    {
        match resolve_shap_backend(backend) {
            KernelBackend::Avx512 => {
                #[allow(unsafe_code)]
                // SAFETY: `resolve_shap_backend` verified runtime support for
                // avx512f+avx512vl+avx512dq on x86_64 before returning `KernelBackend::Avx512`.
                unsafe {
                    simd_x86::avx512::quad_scale_mul_into(dst, p, scalar, scale_vec);
                }
                return;
            }
            KernelBackend::Avx2 => {
                #[allow(unsafe_code)]
                // SAFETY: `resolve_shap_backend` verified runtime support for avx2+fma on x86_64
                // before returning `KernelBackend::Avx2`.
                unsafe {
                    simd_x86::avx2::quad_scale_mul_into(dst, p, scalar, scale_vec);
                }
                return;
            }
            _ => {}
        }
    }
    #[cfg(not(target_arch = "x86_64"))]
    let _ = backend;

    scalar::quad_scale_mul_into(dst, p, scalar, scale_vec);
}

/// Computes `dst[q] = src[q] * alpha` for general-`NQ` quadrature vectors.
///
/// Guarantees `0`-ULP `Scalar == Avx2 == Avx512` bit identity (non-FMA).
#[inline]
pub fn shap_quad_scale_into(dst: &mut [f64], alpha: f64, src: &[f64], backend: KernelBackend) {
    assert_eq!(dst.len(), src.len());
    #[cfg(target_arch = "x86_64")]
    {
        match resolve_shap_backend(backend) {
            KernelBackend::Avx512 => {
                #[allow(unsafe_code)]
                // SAFETY: `resolve_shap_backend` verified runtime support for
                // avx512f+avx512vl+avx512dq on x86_64 before returning `KernelBackend::Avx512`.
                unsafe {
                    simd_x86::avx512::quad_scale_into(dst, alpha, src);
                }
                return;
            }
            KernelBackend::Avx2 => {
                #[allow(unsafe_code)]
                // SAFETY: `resolve_shap_backend` verified runtime support for avx2+fma on x86_64
                // before returning `KernelBackend::Avx2`.
                unsafe {
                    simd_x86::avx2::quad_scale_into(dst, alpha, src);
                }
                return;
            }
            _ => {}
        }
    }
    #[cfg(not(target_arch = "x86_64"))]
    let _ = backend;

    scalar::quad_scale_into(dst, alpha, src);
}

/// Computes `dst[q] += rhs[q]` in-place for general-`NQ` or `[q * k_dim + k]` vectors.
///
/// Guarantees `0`-ULP `Scalar == Avx2 == Avx512` bit identity (non-FMA).
#[inline]
pub fn shap_quad_add_in_place(dst: &mut [f64], rhs: &[f64], backend: KernelBackend) {
    assert_eq!(dst.len(), rhs.len());
    #[cfg(target_arch = "x86_64")]
    {
        match resolve_shap_backend(backend) {
            KernelBackend::Avx512 => {
                #[allow(unsafe_code)]
                // SAFETY: `resolve_shap_backend` verified runtime support for
                // avx512f+avx512vl+avx512dq on x86_64 before returning `KernelBackend::Avx512`.
                unsafe {
                    simd_x86::avx512::quad_add_in_place(dst, rhs);
                }
                return;
            }
            KernelBackend::Avx2 => {
                #[allow(unsafe_code)]
                // SAFETY: `resolve_shap_backend` verified runtime support for avx2+fma on x86_64
                // before returning `KernelBackend::Avx2`.
                unsafe {
                    simd_x86::avx2::quad_add_in_place(dst, rhs);
                }
                return;
            }
            _ => {}
        }
    }
    #[cfg(not(target_arch = "x86_64"))]
    let _ = backend;

    scalar::quad_add_in_place(dst, rhs);
}

/// Checked general-`NQ` quadrature dot product with cold exact `kernels::dot` fallback
/// on overflow or non-finite inputs.
///
/// Cross-ISA contract: `0`-ULP `Scalar == Avx2` (4-wide non-FMA reduction tree) and
/// `<= 1e-14` relative vs `Avx512` (8-wide reduction tree).
#[inline]
pub fn shap_quad_dot_checked(delta: &[f64], b: &[f64], backend: KernelBackend) -> Result<f64> {
    if delta.len() != b.len() {
        return Err(ArborError::ShapeMismatch {
            context: "shap_quad_dot_checked",
            expected: delta.len(),
            actual: b.len(),
        });
    }
    let resolved = resolve_shap_backend_checked(backend)?;
    #[cfg(target_arch = "x86_64")]
    {
        match resolved {
            KernelBackend::Avx512 => {
                #[allow(unsafe_code)]
                // SAFETY: `resolve_shap_backend_checked` verified runtime support for
                // avx512f+avx512vl+avx512dq on x86_64 before returning `KernelBackend::Avx512`.
                return unsafe { simd_x86::avx512::quad_dot_checked(delta, b) };
            }
            KernelBackend::Avx2 => {
                #[allow(unsafe_code)]
                // SAFETY: `resolve_shap_backend_checked` verified runtime support for avx2+fma on
                // x86_64 before returning `KernelBackend::Avx2`.
                return unsafe { simd_x86::avx2::quad_dot_checked(delta, b) };
            }
            _ => {}
        }
    }
    #[cfg(not(target_arch = "x86_64"))]
    let _ = resolved;

    scalar::quad_dot_checked(delta, b)
}

// --- (b) ObliviousTree & FlatTree VectorLeaf (`K >= 2`) Output-Vectorized SHAP Kernels ---

/// Single-entry output-vectorized Linear TreeSHAP for multi-output (`k_dim >= 2`)
/// [`crate::ObliviousTree`] (`depth in 1..=16`).
///
/// Uses `[q * k_dim + k]` quadrature-outer, output-inner layout in `b_scratch`
/// (`len >= (depth + 2) * nq * k_dim`) and accumulates into `phi_local[0 .. u_t * k_dim]`.
/// Specializes `k_dim in {2, 3, 4, 7}` (including `k_dim = 7` in a single `0x7F`-masked ZMM)
/// plus general `k_dim`.
///
/// Cross-ISA contract: `<= 1e-14` relative tolerance across `Scalar`, `Avx2`, and `Avx512`
/// due to hardware FMA fusion in vertical quadrature contraction and output-vector updates.
pub fn eval_oblivious_linear_vec_simd(
    view: &ObliviousLinearSimdView<'_>,
    k_dim: usize,
    level_go_left: &[bool; 16],
    cond: ShapFeatureCond,
    b_scratch: &mut [f64],
    phi_local: &mut [f64],
    backend: KernelBackend,
) -> Result<()> {
    const CTX: &str = "eval_oblivious_linear_vec_simd";
    let resolved = resolve_shap_backend_checked(backend)?;
    if view.depth == 0 || k_dim == 0 {
        return Ok(());
    }
    if view.depth > 16 {
        return Err(ArborError::InvalidConfig {
            field: "depth",
            reason: format!(
                "oblivious depth {} exceeds MAX_OBLIVIOUS_DEPTH (16)",
                view.depth
            ),
        });
    }
    let nq = oblivious_quadrature_order(view.depth);
    let num_leaves = 1usize << view.depth;
    let num_internal = num_leaves - 1;
    let req_b = (view.depth + 2) * nq * k_dim;
    if view.level_local_feat.len() < view.depth {
        return Err(ArborError::ShapeMismatch {
            context: CTX,
            expected: view.depth,
            actual: view.level_local_feat.len(),
        });
    }
    if view.leaf_values.len() < num_leaves * k_dim {
        return Err(ArborError::ShapeMismatch {
            context: CTX,
            expected: num_leaves * k_dim,
            actual: view.leaf_values.len(),
        });
    }
    if view.r_left.len() < num_internal || view.r_right.len() < num_internal {
        return Err(ArborError::ShapeMismatch {
            context: CTX,
            expected: num_internal,
            actual: view.r_left.len().min(view.r_right.len()),
        });
    }
    if view.node_flags.len() < num_internal || view.rep_offset.len() < num_internal {
        return Err(ArborError::ShapeMismatch {
            context: CTX,
            expected: num_internal,
            actual: view.node_flags.len().min(view.rep_offset.len()),
        });
    }
    if view.hot_quad.len() < num_internal * 4 * nq {
        return Err(ArborError::ShapeMismatch {
            context: CTX,
            expected: num_internal * 4 * nq,
            actual: view.hot_quad.len(),
        });
    }
    if b_scratch.len() < req_b {
        return Err(ArborError::ShapeMismatch {
            context: CTX,
            expected: req_b,
            actual: b_scratch.len(),
        });
    }
    for &lf in &view.level_local_feat[..view.depth] {
        let req_phi = (lf as usize + 1).saturating_mul(k_dim);
        if req_phi > phi_local.len() {
            return Err(ArborError::ShapeMismatch {
                context: CTX,
                expected: req_phi,
                actual: phi_local.len(),
            });
        }
    }

    #[cfg(target_arch = "x86_64")]
    {
        match resolved {
            KernelBackend::Avx512 => {
                #[allow(unsafe_code)]
                // SAFETY: `resolve_shap_backend_checked` verified runtime support for
                // avx512f+avx512vl+avx512dq on x86_64 before returning `KernelBackend::Avx512`.
                return unsafe {
                    simd_x86::avx512::eval_oblivious_linear_vec(
                        view,
                        k_dim,
                        level_go_left,
                        cond,
                        b_scratch,
                        phi_local,
                    )
                };
            }
            KernelBackend::Avx2 => {
                #[allow(unsafe_code)]
                // SAFETY: `resolve_shap_backend_checked` verified runtime support for avx2+fma on
                // x86_64 before returning `KernelBackend::Avx2`.
                return unsafe {
                    simd_x86::avx2::eval_oblivious_linear_vec(
                        view,
                        k_dim,
                        level_go_left,
                        cond,
                        b_scratch,
                        phi_local,
                    )
                };
            }
            _ => {}
        }
    }
    #[cfg(not(target_arch = "x86_64"))]
    let _ = resolved;

    scalar::eval_oblivious_linear_vec(view, k_dim, level_go_left, cond, b_scratch, phi_local)
}

/// Unconditioned single-row output-vectorized Linear TreeSHAP for multi-output (`k_dim >= 2`)
/// [`crate::ObliviousTree`] accepting a compile-time `bounded_finite` certificate (`|leaf_values| <= 1e100`,
/// `|hot_quad| <= 1e100`, `|rep_cold_quad| <= 1e100`) to unlock the zero-spill `K_PAD = 8` AVX-512
/// register path for `k_dim == 7, depth <= 8` while preserving `0`-ULP parity with
/// [`eval_oblivious_linear_vec_simd`].
#[allow(clippy::too_many_arguments)]
pub fn eval_oblivious_linear_vec_bounded_simd(
    view: &ObliviousLinearSimdView<'_>,
    k_dim: usize,
    bounded_finite: bool,
    level_go_left: &[bool; 16],
    b_scratch: &mut [f64],
    phi_local: &mut [f64],
    backend: KernelBackend,
) -> Result<()> {
    if !bounded_finite {
        return eval_oblivious_linear_vec_simd(
            view,
            k_dim,
            level_go_left,
            ShapFeatureCond::None,
            b_scratch,
            phi_local,
            backend,
        );
    }
    const CTX: &str = "eval_oblivious_linear_vec_bounded_simd";
    let resolved = resolve_shap_backend_checked(backend)?;
    if view.depth == 0 || k_dim == 0 {
        return Ok(());
    }
    if view.depth > 16 {
        return Err(ArborError::InvalidConfig {
            field: "depth",
            reason: format!(
                "oblivious depth {} exceeds MAX_OBLIVIOUS_DEPTH (16)",
                view.depth
            ),
        });
    }
    let nq = oblivious_quadrature_order(view.depth);
    let num_leaves = 1usize << view.depth;
    let num_internal = num_leaves - 1;
    let req_b = (view.depth + 2) * nq * k_dim;
    if view.level_local_feat.len() < view.depth {
        return Err(ArborError::ShapeMismatch {
            context: CTX,
            expected: view.depth,
            actual: view.level_local_feat.len(),
        });
    }
    if view.leaf_values.len() < num_leaves * k_dim {
        return Err(ArborError::ShapeMismatch {
            context: CTX,
            expected: num_leaves * k_dim,
            actual: view.leaf_values.len(),
        });
    }
    if view.r_left.len() < num_internal || view.r_right.len() < num_internal {
        return Err(ArborError::ShapeMismatch {
            context: CTX,
            expected: num_internal,
            actual: view.r_left.len().min(view.r_right.len()),
        });
    }
    if view.node_flags.len() < num_internal || view.rep_offset.len() < num_internal {
        return Err(ArborError::ShapeMismatch {
            context: CTX,
            expected: num_internal,
            actual: view.node_flags.len().min(view.rep_offset.len()),
        });
    }
    if view.hot_quad.len() < num_internal * 4 * nq {
        return Err(ArborError::ShapeMismatch {
            context: CTX,
            expected: num_internal * 4 * nq,
            actual: view.hot_quad.len(),
        });
    }
    if b_scratch.len() < req_b {
        return Err(ArborError::ShapeMismatch {
            context: CTX,
            expected: req_b,
            actual: b_scratch.len(),
        });
    }
    for &lf in &view.level_local_feat[..view.depth] {
        let req_phi = (lf as usize + 1).saturating_mul(k_dim);
        if req_phi > phi_local.len() {
            return Err(ArborError::ShapeMismatch {
                context: CTX,
                expected: req_phi,
                actual: phi_local.len(),
            });
        }
    }

    #[cfg(target_arch = "x86_64")]
    {
        if resolved == KernelBackend::Avx512 {
            #[allow(unsafe_code)]
            // SAFETY: `resolve_shap_backend_checked` verified runtime support for
            // avx512f+avx512vl+avx512dq on x86_64 before returning `KernelBackend::Avx512`.
            return unsafe {
                simd_x86::avx512::eval_oblivious_linear_vec_bounded(
                    view,
                    k_dim,
                    bounded_finite,
                    level_go_left,
                    b_scratch,
                    phi_local,
                )
            };
        }
    }
    let _ = resolved;
    eval_oblivious_linear_vec_simd(
        view,
        k_dim,
        level_go_left,
        ShapFeatureCond::None,
        b_scratch,
        phi_local,
        backend,
    )
}

/// 4-row coalesced output-vectorized Linear TreeSHAP for multi-output (`k_dim >= 2`)
/// [`crate::ObliviousTree`] (`depth in 1..=16`).
///
/// Shares top-down quadrature weights across coalesced rows (`group_mask: u8`) and uses an
/// unmasked stride-8 ZMM register fast path (`K_PAD = 8`) on AVX-512 when
/// `bounded_finite && k_dim == 7 && depth <= 8`.
/// Guarantees **`0`-ULP bit identity** vs `4 × eval_oblivious_linear_vec_simd` within each ISA.
#[allow(clippy::too_many_arguments)]
pub fn eval_oblivious_linear_vec_batch4_simd(
    view: &ObliviousLinearSimdView<'_>,
    k_dim: usize,
    bounded_finite: bool,
    level_go_left_batch4: &[[bool; 16]; 4],
    b_scratch_batch4: &mut [f64],
    phi_locals: &mut [&mut [f64]; 4],
    backend: KernelBackend,
) -> Result<()> {
    const CTX: &str = "eval_oblivious_linear_vec_batch4_simd";
    let resolved = resolve_shap_backend_checked(backend)?;
    if view.depth == 0 || k_dim == 0 {
        return Ok(());
    }
    if view.depth > 16 {
        return Err(ArborError::InvalidConfig {
            field: "depth",
            reason: format!(
                "oblivious depth {} exceeds MAX_OBLIVIOUS_DEPTH (16)",
                view.depth
            ),
        });
    }
    let nq = oblivious_quadrature_order(view.depth);
    let num_leaves = 1usize << view.depth;
    let num_internal = num_leaves - 1;
    let req_b = 4 * (view.depth + 2) * nq * k_dim;
    if view.level_local_feat.len() < view.depth {
        return Err(ArborError::ShapeMismatch {
            context: CTX,
            expected: view.depth,
            actual: view.level_local_feat.len(),
        });
    }
    if view.leaf_values.len() < num_leaves * k_dim {
        return Err(ArborError::ShapeMismatch {
            context: CTX,
            expected: num_leaves * k_dim,
            actual: view.leaf_values.len(),
        });
    }
    if view.r_left.len() < num_internal || view.r_right.len() < num_internal {
        return Err(ArborError::ShapeMismatch {
            context: CTX,
            expected: num_internal,
            actual: view.r_left.len().min(view.r_right.len()),
        });
    }
    if view.node_flags.len() < num_internal || view.rep_offset.len() < num_internal {
        return Err(ArborError::ShapeMismatch {
            context: CTX,
            expected: num_internal,
            actual: view.node_flags.len().min(view.rep_offset.len()),
        });
    }
    if view.hot_quad.len() < num_internal * 4 * nq {
        return Err(ArborError::ShapeMismatch {
            context: CTX,
            expected: num_internal * 4 * nq,
            actual: view.hot_quad.len(),
        });
    }
    if b_scratch_batch4.len() < req_b {
        return Err(ArborError::ShapeMismatch {
            context: CTX,
            expected: req_b,
            actual: b_scratch_batch4.len(),
        });
    }
    for &lf in &view.level_local_feat[..view.depth] {
        let req_phi = (lf as usize + 1).saturating_mul(k_dim);
        for phi_r in phi_locals.iter() {
            if req_phi > phi_r.len() {
                return Err(ArborError::ShapeMismatch {
                    context: CTX,
                    expected: req_phi,
                    actual: phi_r.len(),
                });
            }
        }
    }

    #[cfg(target_arch = "x86_64")]
    {
        match resolved {
            KernelBackend::Avx512 => {
                #[allow(unsafe_code)]
                // SAFETY: `resolve_shap_backend_checked` verified runtime support for
                // avx512f+avx512vl+avx512dq on x86_64 before returning `KernelBackend::Avx512`.
                return unsafe {
                    simd_x86::avx512::eval_oblivious_linear_vec_batch4(
                        view,
                        k_dim,
                        bounded_finite,
                        level_go_left_batch4,
                        b_scratch_batch4,
                        phi_locals,
                    )
                };
            }
            KernelBackend::Avx2 => {
                #[allow(unsafe_code)]
                // SAFETY: `resolve_shap_backend_checked` verified runtime support for avx2+fma on
                // x86_64 before returning `KernelBackend::Avx2`.
                return unsafe {
                    simd_x86::avx2::eval_oblivious_linear_vec_batch4(
                        view,
                        k_dim,
                        bounded_finite,
                        level_go_left_batch4,
                        b_scratch_batch4,
                        phi_locals,
                    )
                };
            }
            _ => {}
        }
    }
    #[cfg(not(target_arch = "x86_64"))]
    let _ = resolved;

    scalar::eval_oblivious_linear_vec_batch4(
        view,
        k_dim,
        bounded_finite,
        level_go_left_batch4,
        b_scratch_batch4,
        phi_locals,
    )
}

/// Bit-sliced population-count histogram & Shapley weight reduction for Interventional TreeSHAP
/// leaves (`r >= 3` positive-candidate features, up to 64 active background rows per bitmask).
///
/// Writes unscaled `pos_sums_out[0..r]` (caller multiplies by `inv_m` iff non-zero) and returns
/// unscaled `neg_sum` (`0.0` when `neg_beta_weights.is_empty()`).
/// Guarantees **`0`-ULP bit identity** across `Scalar`, `Avx2` (Harley-Seal / Muła `pshufb`),
/// and `Avx512Vpopcntdq` (`vpopcntq` + `vpternlogq`).
#[allow(clippy::too_many_arguments)]
#[inline]
pub fn interventional_leaf_bitmask_weights_simd(
    alive_mask: u64,
    r: usize,
    pos_masks: &[u64],
    neg_beta_weights: &[f64],
    pos_beta_weights: &[f64],
    cnt_scratch: &mut [u64],
    nz_cnt_scratch: &mut [u64],
    nz_wpos_scratch: &mut [f64],
    pos_sums_out: &mut [f64],
    backend: ShapPopcntBackend,
) -> f64 {
    assert!(pos_masks.len() >= r);
    assert!(neg_beta_weights.is_empty() || neg_beta_weights.len() > r);
    assert!(pos_beta_weights.len() >= r);
    assert!(cnt_scratch.len() > r);
    assert!(nz_cnt_scratch.len() >= r);
    assert!(nz_wpos_scratch.len() >= r);
    assert!(pos_sums_out.len() >= r);

    #[cfg(target_arch = "x86_64")]
    {
        match resolve_shap_popcnt_backend(backend) {
            ShapPopcntBackend::Avx512Vpopcntdq => {
                #[allow(unsafe_code)]
                // SAFETY: `resolve_shap_popcnt_backend` verified runtime support for
                // avx512f+avx512vl+avx512dq+avx512vpopcntdq on x86_64 immediately prior.
                return unsafe {
                    simd_x86::avx512_vpopcntdq::interventional_leaf_bitmask_weights(
                        alive_mask,
                        r,
                        pos_masks,
                        neg_beta_weights,
                        pos_beta_weights,
                        cnt_scratch,
                        nz_cnt_scratch,
                        nz_wpos_scratch,
                        pos_sums_out,
                    )
                };
            }
            ShapPopcntBackend::Avx2 => {
                #[allow(unsafe_code)]
                // SAFETY: `resolve_shap_popcnt_backend` verified runtime support for avx2+fma on
                // x86_64 immediately prior.
                return unsafe {
                    simd_x86::avx2::interventional_leaf_bitmask_weights(
                        alive_mask,
                        r,
                        pos_masks,
                        neg_beta_weights,
                        pos_beta_weights,
                        cnt_scratch,
                        nz_cnt_scratch,
                        nz_wpos_scratch,
                        pos_sums_out,
                    )
                };
            }
            _ => {}
        }
    }
    #[cfg(not(target_arch = "x86_64"))]
    let _ = backend;

    scalar::interventional_leaf_bitmask_weights(
        alive_mask,
        r,
        pos_masks,
        neg_beta_weights,
        pos_beta_weights,
        cnt_scratch,
        nz_cnt_scratch,
        nz_wpos_scratch,
        pos_sums_out,
    )
}

/// Computes `b_out[q * k_dim + k] = p_scaled[q] * v_leaf[k]` (`0 <= q < nq`, `0 <= k < k_dim`).
///
/// Guarantees `0`-ULP `Scalar == Avx2 == Avx512` bit identity (non-FMA).
#[inline]
pub fn shap_vec_outer_init(
    p_scaled: &[f64],
    v_leaf: &[f64],
    nq: usize,
    k_dim: usize,
    b_out: &mut [f64],
    backend: KernelBackend,
) {
    assert!(p_scaled.len() >= nq && v_leaf.len() >= k_dim && b_out.len() >= nq * k_dim);
    #[cfg(target_arch = "x86_64")]
    {
        match resolve_shap_backend(backend) {
            KernelBackend::Avx512 => {
                #[allow(unsafe_code)]
                // SAFETY: `resolve_shap_backend` verified runtime support for
                // avx512f+avx512vl+avx512dq on x86_64 before returning `KernelBackend::Avx512`.
                unsafe {
                    simd_x86::avx512::vec_outer_init(p_scaled, v_leaf, nq, k_dim, b_out);
                }
                return;
            }
            KernelBackend::Avx2 => {
                #[allow(unsafe_code)]
                // SAFETY: `resolve_shap_backend` verified runtime support for avx2+fma on x86_64
                // before returning `KernelBackend::Avx2`.
                unsafe {
                    simd_x86::avx2::vec_outer_init(p_scaled, v_leaf, nq, k_dim, b_out);
                }
                return;
            }
            _ => {}
        }
    }
    #[cfg(not(target_arch = "x86_64"))]
    let _ = backend;

    scalar::vec_outer_init(p_scaled, v_leaf, nq, k_dim, b_out);
}

/// Contracts `phi_k[0..k_dim] += sum_{q=0}^{nq-1} delta[q] * b_qk[q * k_dim + k]` via vertical
/// SIMD FMAs with zero horizontal shuffles and cold per-channel checked `kernels::dot` fallback.
///
/// Cross-ISA contract: `0`-ULP for `nq == 1`; `<= 1e-14` relative tolerance across `Scalar`,
/// `Avx2`, and `Avx512` for `nq >= 2` due to vertical FMA fusion (`_mm256_fmadd_pd` /
/// `_mm512_fmadd_pd`).
#[inline]
pub fn shap_vec_contract_quad_add(
    delta: &[f64],
    b_qk: &[f64],
    nq: usize,
    k_dim: usize,
    phi_k: &mut [f64],
    backend: KernelBackend,
) -> Result<()> {
    const CTX: &str = "shap_vec_contract_quad_add";
    let resolved = resolve_shap_backend_checked(backend)?;
    if delta.len() < nq {
        return Err(ArborError::ShapeMismatch {
            context: CTX,
            expected: nq,
            actual: delta.len(),
        });
    }
    if b_qk.len() < nq.saturating_mul(k_dim) {
        return Err(ArborError::ShapeMismatch {
            context: CTX,
            expected: nq.saturating_mul(k_dim),
            actual: b_qk.len(),
        });
    }
    if phi_k.len() < k_dim {
        return Err(ArborError::ShapeMismatch {
            context: CTX,
            expected: k_dim,
            actual: phi_k.len(),
        });
    }

    #[cfg(target_arch = "x86_64")]
    {
        match resolved {
            KernelBackend::Avx512 => {
                #[allow(unsafe_code)]
                // SAFETY: `resolve_shap_backend_checked` verified runtime support for
                // avx512f+avx512vl+avx512dq on x86_64 before returning `KernelBackend::Avx512`.
                return unsafe {
                    simd_x86::avx512::vec_contract_quad_add(delta, b_qk, nq, k_dim, phi_k)
                };
            }
            KernelBackend::Avx2 => {
                #[allow(unsafe_code)]
                // SAFETY: `resolve_shap_backend_checked` verified runtime support for avx2+fma on
                // x86_64 before returning `KernelBackend::Avx2`.
                return unsafe {
                    simd_x86::avx2::vec_contract_quad_add(delta, b_qk, nq, k_dim, phi_k)
                };
            }
            _ => {}
        }
    }
    #[cfg(not(target_arch = "x86_64"))]
    let _ = resolved;

    scalar::vec_contract_quad_add(delta, b_qk, nq, k_dim, phi_k)
}

// --- (c) PathDependent `extend` / `unwind` Polynomial & Multi-Feature Leaf Kernels ---

/// `EXTEND_HOT`: writes `c_out[0] = z_e * c_in[0]`, `c_out[i] = z_e * c_in[i] + c_in[i - 1]`
/// (`1 <= i <= m`), `c_out[m + 1] = c_in[m]`. Zero divisions.
///
/// Cross-ISA contract: `0`-ULP for `m < 8`; `<= 1e-14` relative tolerance across `Scalar`,
/// `Avx2`, and `Avx512` for `m >= 8` due to hardware FMA fusion.
#[inline(always)]
pub fn pd_poly_extend_hot(
    c_in: &[f64],
    m: usize,
    z_e: f64,
    c_out: &mut [f64],
    backend: KernelBackend,
) {
    assert!(c_in.len() > m && c_out.len() > m + 1);
    if m < 8 {
        scalar::poly_extend_hot(c_in, m, z_e, c_out);
        return;
    }
    #[cfg(target_arch = "x86_64")]
    {
        match resolve_shap_backend(backend) {
            KernelBackend::Avx512 => {
                #[allow(unsafe_code)]
                // SAFETY: `resolve_shap_backend` verified runtime support for
                // avx512f+avx512vl+avx512dq on x86_64 before returning `KernelBackend::Avx512`.
                unsafe {
                    simd_x86::avx512::poly_extend_hot(c_in, m, z_e, c_out);
                }
                return;
            }
            KernelBackend::Avx2 => {
                #[allow(unsafe_code)]
                // SAFETY: `resolve_shap_backend` verified runtime support for avx2+fma on x86_64
                // before returning `KernelBackend::Avx2`.
                unsafe {
                    simd_x86::avx2::poly_extend_hot(c_in, m, z_e, c_out);
                }
                return;
            }
            _ => {}
        }
    }
    #[cfg(not(target_arch = "x86_64"))]
    let _ = backend;

    scalar::poly_extend_hot(c_in, m, z_e, c_out);
}

/// `EXTEND_COLD`: writes `c_out[0..=m] = z_e * c_in[0..=m]`, `c_out[m + 1] = 0.0`. Zero divisions.
///
/// Guarantees `0`-ULP `Scalar == Avx2 == Avx512` bit identity (non-FMA).
#[inline(always)]
pub fn pd_poly_extend_cold(
    c_in: &[f64],
    m: usize,
    z_e: f64,
    c_out: &mut [f64],
    backend: KernelBackend,
) {
    assert!(c_in.len() > m && c_out.len() > m + 1);
    if m < 8 {
        scalar::poly_extend_cold(c_in, m, z_e, c_out);
        return;
    }
    #[cfg(target_arch = "x86_64")]
    {
        match resolve_shap_backend(backend) {
            KernelBackend::Avx512 => {
                #[allow(unsafe_code)]
                // SAFETY: `resolve_shap_backend` verified runtime support for
                // avx512f+avx512vl+avx512dq on x86_64 before returning `KernelBackend::Avx512`.
                unsafe {
                    simd_x86::avx512::poly_extend_cold(c_in, m, z_e, c_out);
                }
                return;
            }
            KernelBackend::Avx2 => {
                #[allow(unsafe_code)]
                // SAFETY: `resolve_shap_backend` verified runtime support for avx2+fma on x86_64
                // before returning `KernelBackend::Avx2`.
                unsafe {
                    simd_x86::avx2::poly_extend_cold(c_in, m, z_e, c_out);
                }
                return;
            }
            _ => {}
        }
    }
    #[cfg(not(target_arch = "x86_64"))]
    let _ = backend;

    scalar::poly_extend_cold(c_in, m, z_e, c_out);
}

/// Contractive division-free downward single-feature `UNWIND`:
/// given degree-`m` (`m >= 1`) `c_in[0..=m]` and `z_old in [0, 1]`, writes degree-`(m - 1)`
/// quotient `q_out[m - 1] = c_in[m]`, `q_out[i] = c_in[i + 1] - z_old * q_out[i + 1]`.
///
/// Cross-ISA contract: `0`-ULP for `m < 8`; `<= 1e-14` relative tolerance across `Scalar`,
/// `Avx2`, and `Avx512` for `m >= 8` due to hardware FMA fusion.
#[inline(always)]
pub fn pd_poly_unwind_single(
    c_in: &[f64],
    m: usize,
    z_old: f64,
    q_out: &mut [f64],
    backend: KernelBackend,
) {
    if m == 0 {
        return;
    }
    assert!(c_in.len() > m && q_out.len() >= m);
    if m < 8 {
        scalar::poly_unwind_single(c_in, m, z_old, q_out);
        return;
    }
    #[cfg(target_arch = "x86_64")]
    {
        match resolve_shap_backend(backend) {
            KernelBackend::Avx512 => {
                #[allow(unsafe_code)]
                // SAFETY: `resolve_shap_backend` verified runtime support for
                // avx512f+avx512vl+avx512dq on x86_64 before returning `KernelBackend::Avx512`.
                unsafe {
                    simd_x86::avx512::poly_unwind_single(c_in, m, z_old, q_out);
                }
                return;
            }
            KernelBackend::Avx2 => {
                #[allow(unsafe_code)]
                // SAFETY: `resolve_shap_backend` verified runtime support for avx2+fma on x86_64
                // before returning `KernelBackend::Avx2`.
                unsafe {
                    simd_x86::avx2::poly_unwind_single(c_in, m, z_old, q_out);
                }
                return;
            }
            _ => {}
        }
    }
    #[cfg(not(target_arch = "x86_64"))]
    let _ = backend;

    scalar::poly_unwind_single(c_in, m, z_old, q_out);
}

/// Fused two-leaf parent weight preparation: in one SIMD pass over `0..m`, computes
/// `(d_u, d_shift)` (`d_u = sum_{i=0}^m w_next[i] * coeffs[i]`,
/// `d_shift = sum_{i=0}^{m-1} w_next[i+1] * coeffs[i]`) and writes
/// `w_eff_out[i] = a * w_next[i] + b * w_next[i + 1]` (`0 <= i < m`).
///
/// Cross-ISA contract: `0`-ULP for `m < 8`; `<= 1e-14` relative tolerance across `Scalar`,
/// `Avx2`, and `Avx512` for `m >= 8` due to hardware FMA fusion and SIMD reduction width.
#[allow(clippy::too_many_arguments)]
#[inline(always)]
pub fn pd_fused_leaf_weights(
    w_next: &[f64],
    coeffs: &[f64],
    m: usize,
    a: f64,
    b: f64,
    need_shift: bool,
    w_eff_out: &mut [f64],
    backend: KernelBackend,
) -> (f64, f64) {
    assert!(w_next.len() > m && coeffs.len() > m && w_eff_out.len() >= m);
    if m < 8 {
        return scalar::fused_leaf_weights(w_next, coeffs, m, a, b, need_shift, w_eff_out);
    }
    #[cfg(target_arch = "x86_64")]
    {
        match resolve_shap_backend(backend) {
            KernelBackend::Avx512 => {
                #[allow(unsafe_code)]
                // SAFETY: `resolve_shap_backend` verified runtime support for
                // avx512f+avx512vl+avx512dq on x86_64 before returning `KernelBackend::Avx512`.
                return unsafe {
                    simd_x86::avx512::fused_leaf_weights(
                        w_next, coeffs, m, a, b, need_shift, w_eff_out,
                    )
                };
            }
            KernelBackend::Avx2 => {
                #[allow(unsafe_code)]
                // SAFETY: `resolve_shap_backend` verified runtime support for avx2+fma on x86_64
                // before returning `KernelBackend::Avx2`.
                return unsafe {
                    simd_x86::avx2::fused_leaf_weights(
                        w_next, coeffs, m, a, b, need_shift, w_eff_out,
                    )
                };
            }
            _ => {}
        }
    }
    #[cfg(not(target_arch = "x86_64"))]
    let _ = backend;

    scalar::fused_leaf_weights(w_next, coeffs, m, a, b, need_shift, w_eff_out)
}

/// Multi-feature parallel downward `UNWIND + DOT` (`8` hot features/pass on AVX-512,
/// `4` on AVX2, `2` on XMM).
///
/// Cross-ISA contract: `0`-ULP when `m < 8` or `< 4` hot features; `<= 1e-14` relative tolerance
/// across `Scalar`, `Avx2`, and `Avx512` otherwise due to hardware FMA fusion (`fnmadd`/`fmadd`).
#[allow(clippy::too_many_arguments)]
#[inline(always)]
pub fn pd_accumulate_unwound_leaf_scalar(
    m: usize,
    hot_mask: u64,
    s_cold: f64,
    scale: f64,
    path_feat: &[u32],
    path_z: &[f64],
    w_vec: &[f64],
    coeffs: &[f64],
    phi: &mut [f64],
    backend: KernelBackend,
) {
    if m == 0 {
        return;
    }
    assert!(
        m <= 64
            && path_feat.len() >= m
            && path_z.len() >= m
            && w_vec.len() >= m
            && coeffs.len() > m
    );
    let all_mask = if m == 64 { u64::MAX } else { (1u64 << m) - 1 };
    if m < 8 || (hot_mask & all_mask).count_ones() < 4 {
        scalar::accumulate_unwound_leaf_scalar(
            m, hot_mask, s_cold, scale, path_feat, path_z, w_vec, coeffs, phi,
        );
        return;
    }
    #[cfg(target_arch = "x86_64")]
    {
        match resolve_shap_backend(backend) {
            KernelBackend::Avx512 => {
                #[allow(unsafe_code)]
                // SAFETY: `resolve_shap_backend` verified runtime support for
                // avx512f+avx512vl+avx512dq on x86_64 before returning `KernelBackend::Avx512`.
                unsafe {
                    simd_x86::avx512::accumulate_unwound_leaf_scalar(
                        m, hot_mask, s_cold, scale, path_feat, path_z, w_vec, coeffs, phi,
                    );
                }
                return;
            }
            KernelBackend::Avx2 => {
                #[allow(unsafe_code)]
                // SAFETY: `resolve_shap_backend` verified runtime support for avx2+fma on x86_64
                // before returning `KernelBackend::Avx2`.
                unsafe {
                    simd_x86::avx2::accumulate_unwound_leaf_scalar(
                        m, hot_mask, s_cold, scale, path_feat, path_z, w_vec, coeffs, phi,
                    );
                }
                return;
            }
            _ => {}
        }
    }
    #[cfg(not(target_arch = "x86_64"))]
    let _ = backend;

    scalar::accumulate_unwound_leaf_scalar(
        m, hot_mask, s_cold, scale, path_feat, path_z, w_vec, coeffs, phi,
    );
}

/// Multi-output `VectorLeaf` (`k_dim >= 2`) counterpart accumulating `u_k * v_leaf[0..k_dim]`
/// into contiguous `phi_local[lf * k_dim .. + k_dim]`.
///
/// Cross-ISA contract: `<= 1e-14` relative tolerance across `Scalar`, `Avx2`, and `Avx512`
/// due to hardware FMA fusion in unwind recurrence and output accumulation.
#[allow(clippy::too_many_arguments)]
#[inline]
pub fn pd_accumulate_unwound_leaf_vec(
    m: usize,
    hot_mask: u64,
    u_cold: f64,
    path_lf: &[u32],
    path_z: &[f64],
    w_vec: &[f64],
    coeffs: &[f64],
    v_leaf: &[f64],
    k_dim: usize,
    phi_local: &mut [f64],
    backend: KernelBackend,
) {
    if m == 0 || k_dim == 0 {
        return;
    }
    assert!(
        m <= 64
            && path_lf.len() >= m
            && path_z.len() >= m
            && w_vec.len() >= m
            && coeffs.len() > m
            && v_leaf.len() >= k_dim
    );
    #[cfg(target_arch = "x86_64")]
    {
        match resolve_shap_backend(backend) {
            KernelBackend::Avx512 => {
                #[allow(unsafe_code)]
                // SAFETY: `resolve_shap_backend` verified runtime support for
                // avx512f+avx512vl+avx512dq on x86_64 before returning `KernelBackend::Avx512`.
                unsafe {
                    simd_x86::avx512::accumulate_unwound_leaf_vec(
                        m, hot_mask, u_cold, path_lf, path_z, w_vec, coeffs, v_leaf, k_dim,
                        phi_local,
                    );
                }
                return;
            }
            KernelBackend::Avx2 => {
                #[allow(unsafe_code)]
                // SAFETY: `resolve_shap_backend` verified runtime support for avx2+fma on x86_64
                // before returning `KernelBackend::Avx2`.
                unsafe {
                    simd_x86::avx2::accumulate_unwound_leaf_vec(
                        m, hot_mask, u_cold, path_lf, path_z, w_vec, coeffs, v_leaf, k_dim,
                        phi_local,
                    );
                }
                return;
            }
            _ => {}
        }
    }
    #[cfg(not(target_arch = "x86_64"))]
    let _ = backend;

    scalar::accumulate_unwound_leaf_vec(
        m, hot_mask, u_cold, path_lf, path_z, w_vec, coeffs, v_leaf, k_dim, phi_local,
    );
}

// --- (d) Pairwise Interactions Inner-Loop & Exact `0.00e0`-Symmetric Finalization Kernels ---

/// Single-entry pre-flattened Step-1 + Step-2 pairwise interactions walk for pure-numerical
/// [`crate::FlatTree`] (`NQ in {1, 2, 4, 8}`).
///
/// Guarantees `0`-ULP `Scalar == Avx2 == Avx512` bit identity (zero-FMA, identical lane
/// reduction tree).
#[allow(clippy::too_many_arguments)]
#[inline]
pub fn eval_linear_hot_interactions_simd<const NQ: usize>(
    nodes: &[LinearSimdNode<NQ>],
    internal_subtree_mask: &[u64],
    rep_cold_quad: &[f64],
    self_nested_mask: u64,
    local_to_global: &[u32],
    rule: &FixedGlSimdRule<NQ>,
    x_local: &[f64],
    p_features: usize,
    hot_dir_cache: &mut [u8],
    feat_o_cache: &mut [u64],
    p_cache: &mut [f64],
    main_k: &mut [f64],
    out_k: &mut [f64],
    backend: KernelBackend,
) {
    if NQ != 4 && NQ != 8 {
        scalar::eval_linear_hot_interactions::<NQ>(
            nodes,
            internal_subtree_mask,
            rep_cold_quad,
            self_nested_mask,
            local_to_global,
            rule,
            x_local,
            p_features,
            hot_dir_cache,
            feat_o_cache,
            p_cache,
            main_k,
            out_k,
        );
        return;
    }
    #[cfg(target_arch = "x86_64")]
    {
        if NQ <= 4 {
            let use_avx2 = match backend {
                KernelBackend::Scalar => false,
                KernelBackend::Auto | KernelBackend::Avx2 => is_shap_avx2_fma_available(),
                KernelBackend::Avx512 => is_avx512_available() && is_shap_avx2_fma_available(),
            };
            if use_avx2 {
                #[allow(unsafe_code)]
                // SAFETY: `is_shap_avx2_fma_available()` verified runtime AVX2+FMA support on
                // x86_64 immediately prior to this call.
                unsafe {
                    simd_x86::avx2::eval_linear_hot_interactions::<NQ>(
                        nodes,
                        internal_subtree_mask,
                        rep_cold_quad,
                        self_nested_mask,
                        local_to_global,
                        rule,
                        x_local,
                        p_features,
                        hot_dir_cache,
                        feat_o_cache,
                        p_cache,
                        main_k,
                        out_k,
                    );
                }
                return;
            }
        } else {
            match resolve_shap_backend(backend) {
                KernelBackend::Avx512 => {
                    #[allow(unsafe_code)]
                    // SAFETY: `resolve_shap_backend` verified runtime support for
                    // avx512f+avx512vl+avx512dq on x86_64 before returning `KernelBackend::Avx512`.
                    unsafe {
                        simd_x86::avx512::eval_linear_hot_interactions::<NQ>(
                            nodes,
                            internal_subtree_mask,
                            rep_cold_quad,
                            self_nested_mask,
                            local_to_global,
                            rule,
                            x_local,
                            p_features,
                            hot_dir_cache,
                            feat_o_cache,
                            p_cache,
                            main_k,
                            out_k,
                        );
                    }
                    return;
                }
                KernelBackend::Avx2 => {
                    #[allow(unsafe_code)]
                    // SAFETY: `resolve_shap_backend` verified runtime support for avx2+fma on
                    // x86_64 before returning `KernelBackend::Avx2`.
                    unsafe {
                        simd_x86::avx2::eval_linear_hot_interactions::<NQ>(
                            nodes,
                            internal_subtree_mask,
                            rep_cold_quad,
                            self_nested_mask,
                            local_to_global,
                            rule,
                            x_local,
                            p_features,
                            hot_dir_cache,
                            feat_o_cache,
                            p_cache,
                            main_k,
                            out_k,
                        );
                    }
                    return;
                }
                _ => {}
            }
        }
    }
    #[cfg(not(target_arch = "x86_64"))]
    let _ = backend;

    scalar::eval_linear_hot_interactions::<NQ>(
        nodes,
        internal_subtree_mask,
        rep_cold_quad,
        self_nested_mask,
        local_to_global,
        rule,
        x_local,
        p_features,
        hot_dir_cache,
        feat_o_cache,
        p_cache,
        main_k,
        out_k,
    );
}

/// Batched ancestor interaction propagation for general [`crate::FlatTree`] Step-1 walks.
///
/// Contracts `d_b[0..nq]` against `anc_len` ancestors `anc_delta[i * nq .. (i + 1) * nq]`
/// (4 ancestors per pass) and updates `out_k[gi * p + gf] += v` and `out_k[gf * p + gi] += v`.
/// Returns `false` if any contraction produces a non-finite value.
///
/// Cross-ISA contract: `0`-ULP `Scalar == Avx2 == Avx512` for `nq in {1, 2, 4, 8}`;
/// `<= 1e-14` relative for `nq >= 16` due to 4-wide (AVX2) vs 8-wide (AVX-512) reduction order.
#[allow(clippy::too_many_arguments)]
#[inline]
pub fn shap_inter_propagate_ancestors(
    anc_gf: &[usize],
    anc_delta: &[f64],
    anc_len: usize,
    d_b: &[f64],
    nq: usize,
    gf: usize,
    p: usize,
    out_k: &mut [f64],
    backend: KernelBackend,
) -> bool {
    if anc_len == 0 || nq == 0 {
        return true;
    }
    assert!(
        anc_gf.len() >= anc_len
            && anc_delta.len() >= anc_len * nq
            && d_b.len() >= nq
            && gf < p
            && out_k.len() >= p * p
    );
    #[cfg(target_arch = "x86_64")]
    {
        match resolve_shap_backend(backend) {
            KernelBackend::Avx512 => {
                #[allow(unsafe_code)]
                // SAFETY: `resolve_shap_backend` verified runtime support for
                // avx512f+avx512vl+avx512dq on x86_64 before returning `KernelBackend::Avx512`.
                return unsafe {
                    simd_x86::avx512::inter_propagate_ancestors(
                        anc_gf, anc_delta, anc_len, d_b, nq, gf, p, out_k,
                    )
                };
            }
            KernelBackend::Avx2 => {
                #[allow(unsafe_code)]
                // SAFETY: `resolve_shap_backend` verified runtime support for avx2+fma on x86_64
                // before returning `KernelBackend::Avx2`.
                return unsafe {
                    simd_x86::avx2::inter_propagate_ancestors(
                        anc_gf, anc_delta, anc_len, d_b, nq, gf, p, out_k,
                    )
                };
            }
            _ => {}
        }
    }
    #[cfg(not(target_arch = "x86_64"))]
    let _ = backend;

    scalar::inter_propagate_ancestors(anc_gf, anc_delta, anc_len, d_b, nq, gf, p, out_k)
}

/// Symmetrizes `out_k[0 .. p * p]` and populates active diagonals
/// `out_k[gi * p + gi] = main_k[gi] - sum_{gj != gi} out_k[gi * p + gj]`.
///
/// Guarantees bit-exact symmetry (`out_k[i * p + j].to_bits() == out_k[j * p + i].to_bits()`),
/// `0`-ULP off-diagonals across all ISAs, and exact `+0.0` (`to_bits() == 0`) on inactive dummy
/// features. Active diagonal entries match within `<= 1e-14` relative across `Scalar`, `Avx2`,
/// and `Avx512` due to 4-wide vs 8-wide row-sum reduction order.
#[inline]
pub fn finalize_interactions_matrix_simd(
    active_feats: &[u32],
    p: usize,
    main_k: &[f64],
    out_k: &mut [f64],
    backend: KernelBackend,
) {
    assert!(main_k.len() >= p && out_k.len() >= p * p);
    #[cfg(target_arch = "x86_64")]
    {
        match resolve_shap_backend(backend) {
            KernelBackend::Avx512 => {
                #[allow(unsafe_code)]
                // SAFETY: `resolve_shap_backend` verified runtime support for
                // avx512f+avx512vl+avx512dq on x86_64 before returning `KernelBackend::Avx512`.
                unsafe {
                    simd_x86::avx512::finalize_interactions_matrix(active_feats, p, main_k, out_k);
                }
                return;
            }
            KernelBackend::Avx2 => {
                #[allow(unsafe_code)]
                // SAFETY: `resolve_shap_backend` verified runtime support for avx2+fma on x86_64
                // before returning `KernelBackend::Avx2`.
                unsafe {
                    simd_x86::avx2::finalize_interactions_matrix(active_feats, p, main_k, out_k);
                }
                return;
            }
            _ => {}
        }
    }
    #[cfg(not(target_arch = "x86_64"))]
    let _ = backend;

    scalar::finalize_interactions_matrix(active_feats, p, main_k, out_k);
}

// ---------------------------------------------------------------------------
// Independent Scalar & 2^p Brute-Force Coalition Enumeration Oracle Tests
// ---------------------------------------------------------------------------

#[cfg(test)]
mod tests {
    use super::*;
    use crate::rng::Xoshiro256PlusPlus;

    fn available_backends() -> Vec<KernelBackend> {
        let mut out = vec![KernelBackend::Scalar];
        if is_shap_avx2_fma_available() {
            out.push(KernelBackend::Avx2);
        }
        if is_avx512_available() {
            out.push(KernelBackend::Avx512);
        }
        out
    }

    fn factorial(n: usize) -> f64 {
        let mut acc = 1.0_f64;
        for i in 2..=n {
            acc *= i as f64;
        }
        acc
    }

    /// Standalone independent `O(2^p)` brute-force coalition enumeration oracle for a pure-numerical
    /// tree represented by `LinearSimdNode<NQ>` (ZERO shared helpers with production code).
    fn oracle_2p_hot_tree<const NQ: usize>(
        nodes: &[LinearSimdNode<NQ>],
        x_global: &[f64],
    ) -> (f64, Vec<f64>, Vec<f64>) {
        let p = x_global.len();
        assert!(p <= 10);
        let n_masks = 1usize << p;

        fn eval_coalition<const NQ: usize>(
            nodes: &[LinearSimdNode<NQ>],
            x: &[f64],
            mask: usize,
            id: usize,
        ) -> f64 {
            let n = &nodes[id];
            let f = n.feature as usize;
            let eval_child = |dir: usize| -> f64 {
                if n.child[dir] == u32::MAX {
                    n.leaf_val[dir]
                } else {
                    eval_coalition(nodes, x, mask, n.child[dir] as usize)
                }
            };
            if ((mask >> f) & 1) != 0 {
                let go_left = if x[f].is_nan() {
                    (n.flags & LIN_SIMD_FLAG_DEFAULT_LEFT) != 0
                } else if (n.flags & LIN_SIMD_FLAG_STRICT_LT) != 0 {
                    x[f] < n.threshold
                } else {
                    x[f] <= n.threshold
                };
                eval_child(usize::from(!go_left))
            } else {
                n.r_child[0] * eval_child(0) + n.r_child[1] * eval_child(1)
            }
        }

        let mut v = vec![0.0_f64; n_masks];
        for (mask, slot) in v.iter_mut().enumerate() {
            *slot = eval_coalition(nodes, x_global, mask, 0);
        }
        let bias = v[0];
        let fact_p = factorial(p);
        let fact_pm1 = if p >= 1 { factorial(p - 1) } else { 1.0 };

        let mut phi = vec![0.0_f64; p];
        for (i, slot) in phi.iter_mut().enumerate() {
            let bi = 1usize << i;
            let mut sum = 0.0_f64;
            for mask in 0..n_masks {
                if (mask & bi) == 0 {
                    let s = mask.count_ones() as usize;
                    let w = factorial(s) * factorial(p - 1 - s) / fact_p;
                    sum += w * (v[mask | bi] - v[mask]);
                }
            }
            *slot = sum;
        }

        let mut inter = vec![0.0_f64; p * p];
        for i in 0..p {
            let mut off = 0.0_f64;
            for j in 0..p {
                if i == j {
                    continue;
                }
                let bi = 1usize << i;
                let bj = 1usize << j;
                let mut sum = 0.0_f64;
                for mask in 0..n_masks {
                    if (mask & (bi | bj)) == 0 {
                        let s = mask.count_ones() as usize;
                        let w = factorial(s) * factorial(p - 2 - s) / (2.0 * fact_pm1);
                        let d = v[mask | bi | bj] - v[mask | bi] - v[mask | bj] + v[mask];
                        sum += w * d;
                    }
                }
                inter[i * p + j] = sum;
                off += sum;
            }
            inter[i * p + i] = phi[i] - off;
        }
        (bias, phi, inter)
    }

    /// Standalone independent `O(2^p)` brute-force coalition enumeration oracle for an `ObliviousTree`
    /// with multi-output `k_dim` leaves.
    #[allow(clippy::too_many_arguments)]
    fn oracle_2p_oblivious_vec(
        depth: usize,
        level_feat: &[u32],
        level_go_left: &[bool; 16],
        r_left: &[f64],
        r_right: &[f64],
        leaf_values: &[f64],
        k_dim: usize,
        p: usize,
    ) -> (Vec<f64>, Vec<Vec<f64>>) {
        let num_internal = (1usize << depth) - 1;
        let n_masks = 1usize << p;

        #[allow(clippy::too_many_arguments)]
        fn eval_rec(
            depth: usize,
            num_internal: usize,
            level_feat: &[u32],
            level_go_left: &[bool; 16],
            r_left: &[f64],
            r_right: &[f64],
            leaf_values: &[f64],
            k_dim: usize,
            mask: usize,
            lvl: usize,
            u: usize,
            out: &mut [f64],
        ) {
            if lvl == depth {
                let lid = u - num_internal;
                out.copy_from_slice(&leaf_values[lid * k_dim..(lid + 1) * k_dim]);
                return;
            }
            let f = level_feat[lvl] as usize;
            let lu = 2 * u + 1;
            let ru = 2 * u + 2;
            if ((mask >> f) & 1) != 0 {
                let cu = if level_go_left[lvl] { lu } else { ru };
                eval_rec(
                    depth,
                    num_internal,
                    level_feat,
                    level_go_left,
                    r_left,
                    r_right,
                    leaf_values,
                    k_dim,
                    mask,
                    lvl + 1,
                    cu,
                    out,
                );
            } else {
                let mut left_v = vec![0.0_f64; k_dim];
                let mut right_v = vec![0.0_f64; k_dim];
                eval_rec(
                    depth,
                    num_internal,
                    level_feat,
                    level_go_left,
                    r_left,
                    r_right,
                    leaf_values,
                    k_dim,
                    mask,
                    lvl + 1,
                    lu,
                    &mut left_v,
                );
                eval_rec(
                    depth,
                    num_internal,
                    level_feat,
                    level_go_left,
                    r_left,
                    r_right,
                    leaf_values,
                    k_dim,
                    mask,
                    lvl + 1,
                    ru,
                    &mut right_v,
                );
                let zl = r_left[u];
                let zr = r_right[u];
                for k in 0..k_dim {
                    out[k] = zl * left_v[k] + zr * right_v[k];
                }
            }
        }

        let mut v = vec![0.0_f64; n_masks * k_dim];
        for mask in 0..n_masks {
            eval_rec(
                depth,
                num_internal,
                level_feat,
                level_go_left,
                r_left,
                r_right,
                leaf_values,
                k_dim,
                mask,
                0,
                0,
                &mut v[mask * k_dim..(mask + 1) * k_dim],
            );
        }
        let bias = v[..k_dim].to_vec();
        let fact_p = factorial(p);
        let mut phi = vec![vec![0.0_f64; p]; k_dim];
        for (k, phi_k) in phi.iter_mut().enumerate() {
            for (i, slot) in phi_k.iter_mut().enumerate() {
                let bi = 1usize << i;
                let mut sum = 0.0_f64;
                for mask in 0..n_masks {
                    if (mask & bi) == 0 {
                        let s = mask.count_ones() as usize;
                        let w = factorial(s) * factorial(p - 1 - s) / fact_p;
                        sum += w * (v[(mask | bi) * k_dim + k] - v[mask * k_dim + k]);
                    }
                }
                *slot = sum;
            }
        }
        (bias, phi)
    }

    /// Helper to build a synthetic precomputed `LinearSimdNode<NQ>` tree of given `depth` with
    /// optional repeated features and zero-cover branches.
    struct BuiltHotTree<const NQ: usize> {
        nodes: Vec<LinearSimdNode<NQ>>,
        subtree_mask: Vec<u64>,
        rep_cold_quad: Vec<f64>,
        self_nested_mask: u64,
        local_to_global: Vec<u32>,
    }

    fn build_synthetic_hot_tree<const NQ: usize>(
        depth: usize,
        n_active: usize,
        p_total: usize,
        rule: &FixedGlSimdRule<NQ>,
        seed: u64,
        include_zero_cover: bool,
        leaf_scale: f64,
    ) -> BuiltHotTree<NQ> {
        let mut rng = Xoshiro256PlusPlus::from_seed(seed);
        // Build a compact tree (depth up to 10; limit nodes so tests stay fast under Miri).
        #[derive(Clone)]
        struct RawNode {
            feat: u32,
            lf: u16,
            thr: f64,
            strict_lt: bool,
            default_left: bool,
            r_l: f64,
            r_r: f64,
            child_l: u32,
            child_r: u32,
            leaf_l: f64,
            leaf_r: f64,
        }
        let local_to_global: Vec<u32> = (0..n_active).map(|i| (i % p_total) as u32).collect();
        let mut raw: Vec<RawNode> = Vec::new();

        #[allow(clippy::too_many_arguments, clippy::manual_is_multiple_of)]
        fn build_rec(
            lvl: usize,
            max_depth: usize,
            n_active: usize,
            local_to_global: &[u32],
            rng: &mut Xoshiro256PlusPlus,
            include_zero_cover: bool,
            leaf_scale: f64,
            raw: &mut Vec<RawNode>,
            branch_limit: usize,
        ) -> u32 {
            let id = raw.len() as u32;
            let lf = ((rng.next_u64() as usize) % n_active) as u16;
            let feat = local_to_global[usize::from(lf)];
            let thr = rng.next_f64() * 2.0 - 1.0;
            let strict_lt = (rng.next_u64() & 1) != 0;
            let default_left = (rng.next_u64() & 1) != 0;
            let r_l = if include_zero_cover && (rng.next_u64() % 7 == 0) {
                0.0
            } else if include_zero_cover && (rng.next_u64() % 7 == 1) {
                1.0
            } else {
                0.15 + 0.7 * rng.next_f64()
            };
            let r_r = 1.0 - r_l;
            raw.push(RawNode {
                feat,
                lf,
                thr,
                strict_lt,
                default_left,
                r_l,
                r_r,
                child_l: u32::MAX,
                child_r: u32::MAX,
                leaf_l: (rng.next_f64() * 4.0 - 2.0) * leaf_scale,
                leaf_r: (rng.next_f64() * 4.0 - 2.0) * leaf_scale,
            });
            if lvl + 1 < max_depth {
                // Keep deep trees lean (caterpillar + sparse branches) so depth 9..10 runs fast.
                let expand_l = lvl < branch_limit || (rng.next_u64() & 1) == 0;
                let expand_r = lvl < branch_limit || !expand_l;
                if expand_l {
                    let cl = build_rec(
                        lvl + 1,
                        max_depth,
                        n_active,
                        local_to_global,
                        rng,
                        include_zero_cover,
                        leaf_scale,
                        raw,
                        branch_limit,
                    );
                    raw[id as usize].child_l = cl;
                }
                if expand_r {
                    let cr = build_rec(
                        lvl + 1,
                        max_depth,
                        n_active,
                        local_to_global,
                        rng,
                        include_zero_cover,
                        leaf_scale,
                        raw,
                        branch_limit,
                    );
                    raw[id as usize].child_r = cr;
                }
            }
            id
        }

        let branch_limit = if depth <= 4 { depth } else { 2 };
        let _ = build_rec(
            0,
            depth,
            n_active,
            &local_to_global,
            &mut rng,
            include_zero_cover,
            leaf_scale,
            &mut raw,
            branch_limit,
        );

        let n_int = raw.len();
        let mut nodes = vec![
            LinearSimdNode::<NQ> {
                threshold: 0.0,
                r_child: [0.0; 2],
                leaf_val: [0.0; 2],
                hot_p_mult: [[0.0; NQ]; 2],
                hot_delta: [[0.0; NQ]; 2],
                child: [u32::MAX; 2],
                feature: 0,
                rep_offset: u32::MAX,
                local_feat: 0,
                flags: 0,
            };
            n_int
        ];
        let mut rep_cold_quad = Vec::new();
        let mut feat_z = vec![1.0_f64; n_active];

        #[allow(clippy::too_many_arguments)]
        fn fill_tables<const NQ: usize>(
            id: usize,
            raw: &[RawNode],
            rule: &FixedGlSimdRule<NQ>,
            feat_z: &mut [f64],
            nodes: &mut [LinearSimdNode<NQ>],
            rep_cold_quad: &mut Vec<f64>,
        ) {
            let rn = &raw[id];
            let lf = usize::from(rn.lf);
            let saved_z = feat_z[lf];
            let mut rep_off = u32::MAX;
            if saved_z != 1.0 {
                rep_off = rep_cold_quad.len() as u32;
                rep_cold_quad.push(saved_z);
                for q in 0..NQ {
                    let gp = rule.one_minus_u[q] * saved_z + rule.u[q];
                    rep_cold_quad.push(rule.one_minus_u[q] / gp);
                }
                for q in 0..NQ {
                    let gp = rule.one_minus_u[q] * saved_z + rule.u[q];
                    rep_cold_quad.push(-1.0 / (rule.one_minus_u[q] * gp));
                }
            }
            let mut flags = 0u8;
            if rn.default_left {
                flags |= LIN_SIMD_FLAG_DEFAULT_LEFT;
            }
            if rn.strict_lt {
                flags |= LIN_SIMD_FLAG_STRICT_LT;
            }
            let zs = [rn.r_l, rn.r_r];
            let mut hot_p_mult = [[0.0_f64; NQ]; 2];
            let mut hot_delta = [[0.0_f64; NQ]; 2];
            for (dir, &z_e) in zs.iter().enumerate() {
                let z_new = saved_z * z_e;
                if z_new == 0.0 {
                    flags |= if dir == 0 {
                        LIN_SIMD_FLAG_LEFT_Z_ZERO
                    } else {
                        LIN_SIMD_FLAG_RIGHT_Z_ZERO
                    };
                }
                if saved_z == 1.0 {
                    for q in 0..NQ {
                        let gn = rule.one_minus_u[q] * z_e + rule.u[q];
                        hot_p_mult[dir][q] = gn;
                        hot_delta[dir][q] = (1.0 - z_e) / gn;
                    }
                } else {
                    let num = saved_z * (1.0 - z_e);
                    for q in 0..NQ {
                        let gp = rule.one_minus_u[q] * saved_z + rule.u[q];
                        let gn = rule.one_minus_u[q] * z_new + rule.u[q];
                        hot_p_mult[dir][q] = gn / gp;
                        hot_delta[dir][q] = num / (gn * gp);
                    }
                }
            }
            nodes[id] = LinearSimdNode {
                threshold: rn.thr,
                r_child: zs,
                leaf_val: [rn.leaf_l, rn.leaf_r],
                hot_p_mult,
                hot_delta,
                child: [rn.child_l, rn.child_r],
                feature: rn.feat,
                rep_offset: rep_off,
                local_feat: rn.lf,
                flags,
            };
            if rn.child_l != u32::MAX {
                feat_z[lf] = saved_z * rn.r_l;
                fill_tables(rn.child_l as usize, raw, rule, feat_z, nodes, rep_cold_quad);
                feat_z[lf] = saved_z;
            }
            if rn.child_r != u32::MAX {
                feat_z[lf] = saved_z * rn.r_r;
                fill_tables(rn.child_r as usize, raw, rule, feat_z, nodes, rep_cold_quad);
                feat_z[lf] = saved_z;
            }
        }

        fill_tables(0, &raw, rule, &mut feat_z, &mut nodes, &mut rep_cold_quad);

        let mut subtree_mask = vec![0u64; n_int];
        let mut self_nested_mask = 0u64;
        for id in (0..n_int).rev() {
            let mut u = 0u64;
            if nodes[id].child[0] != u32::MAX {
                u |= subtree_mask[nodes[id].child[0] as usize];
            }
            if nodes[id].child[1] != u32::MAX {
                u |= subtree_mask[nodes[id].child[1] as usize];
            }
            let bit = 1u64 << nodes[id].local_feat;
            if (u & bit) != 0 {
                self_nested_mask |= bit;
            }
            subtree_mask[id] = bit | u;
        }

        BuiltHotTree {
            nodes,
            subtree_mask,
            rep_cold_quad,
            self_nested_mask,
            local_to_global,
        }
    }

    #[test]
    fn eval_linear_hot_tree_zero_ulp_and_2p_oracle() {
        let backends = available_backends();

        fn check_nq<const NQ: usize>(
            depth: usize,
            rule: &FixedGlSimdRule<NQ>,
            backends: &[KernelBackend],
            seed: u64,
        ) {
            let p = 6usize;
            let n_active = 5usize; // feature 5 is dummy
            let tree = build_synthetic_hot_tree::<NQ>(depth, n_active, p, rule, seed, true, 1.0);
            let test_rows: [[f64; 6]; 3] = [
                [-0.4, 0.25, 0.9, -0.8, 0.1, 42.0],
                [f64::NAN, 0.0, -0.0, 1e-9, -1e-9, -99.0],
                [1.5, -1.5, 0.0, 0.5, -0.5, 0.0],
            ];
            for row in &test_rows {
                let x_local = &row[..n_active];
                let (_bias, oracle_phi, _) = oracle_2p_hot_tree(&tree.nodes, row);

                for local_out in [false, true] {
                    let out_len = if local_out { n_active } else { p };
                    let mut ref_phi = vec![0.0_f64; out_len];
                    eval_linear_hot_tree_simd::<NQ>(
                        &tree.nodes,
                        &tree.rep_cold_quad,
                        tree.self_nested_mask,
                        rule,
                        x_local,
                        local_out,
                        &mut ref_phi,
                        KernelBackend::Scalar,
                    );
                    for i in 0..out_len {
                        assert!(
                            (ref_phi[i] - oracle_phi[i]).abs() <= 1e-12,
                            "NQ={NQ} scalar vs 2^p mismatch at i={i}: {} vs {}",
                            ref_phi[i],
                            oracle_phi[i]
                        );
                    }
                    if !local_out {
                        assert_eq!(ref_phi[p - 1].to_bits(), 0, "dummy feature must stay +0.0");
                    }
                    for &backend in backends {
                        let mut got = vec![0.0_f64; out_len];
                        eval_linear_hot_tree_simd::<NQ>(
                            &tree.nodes,
                            &tree.rep_cold_quad,
                            tree.self_nested_mask,
                            rule,
                            x_local,
                            local_out,
                            &mut got,
                            backend,
                        );
                        for i in 0..out_len {
                            assert_eq!(
                                got[i].to_bits(),
                                ref_phi[i].to_bits(),
                                "NQ={NQ} backend={backend:?} local_out={local_out} 0-ULP mismatch at {i}: {} vs {}",
                                got[i],
                                ref_phi[i]
                            );
                        }
                    }
                }
            }
        }

        check_nq::<1>(2, &GL_SIMD_1, &backends, 0x101);
        check_nq::<2>(4, &GL_SIMD_2, &backends, 0x202);
        check_nq::<4>(6, &GL_SIMD_4, &backends, 0x404);
        check_nq::<8>(9, &GL_SIMD_8, &backends, 0x808);
    }

    #[test]
    fn general_nq_quad_primitives_and_adversarial_vectors() {
        let backends = available_backends();
        let mut rng = Xoshiro256PlusPlus::from_seed(0xA5A5);
        for &nq in &[1usize, 2, 4, 8, 16, 32, 36] {
            let a: Vec<f64> = (0..nq).map(|_| rng.next_f64() * 2.0 - 1.0).collect();
            let b: Vec<f64> = (0..nq).map(|_| rng.next_f64() * 2.0 - 1.0).collect();
            let s = 0.37_f64;

            let mut ref_had = vec![0.0; nq];
            let mut ref_sm = vec![0.0; nq];
            let mut ref_sc = vec![0.0; nq];
            let mut ref_add = a.clone();
            for q in 0..nq {
                ref_had[q] = a[q] * b[q];
                ref_sm[q] = (a[q] * s) * b[q];
                ref_sc[q] = a[q] * s;
                ref_add[q] += b[q];
            }
            let ref_dot = shap_quad_dot_checked(&a, &b, KernelBackend::Scalar).unwrap();

            for &backend in &backends {
                let mut had = vec![0.0; nq];
                let mut sm = vec![0.0; nq];
                let mut sc = vec![0.0; nq];
                let mut add = a.clone();
                shap_quad_hadamard_into(&mut had, &a, &b, backend);
                shap_quad_scale_mul_into(&mut sm, &a, s, &b, backend);
                shap_quad_scale_into(&mut sc, s, &a, backend);
                shap_quad_add_in_place(&mut add, &b, backend);
                let got_dot = shap_quad_dot_checked(&a, &b, backend).unwrap();

                for q in 0..nq {
                    assert_eq!(had[q].to_bits(), ref_had[q].to_bits());
                    assert_eq!(sm[q].to_bits(), ref_sm[q].to_bits());
                    assert_eq!(sc[q].to_bits(), ref_sc[q].to_bits());
                    assert_eq!(add[q].to_bits(), ref_add[q].to_bits());
                }
                assert!(
                    (got_dot - ref_dot).abs() <= 1e-14,
                    "nq={nq} backend={backend:?} dot diff: {got_dot} vs {ref_dot}"
                );
            }
        }

        // Adversarial vectors: extreme scales, subnormals, overflow retry, NaN/Inf rejection.
        for &scale in &[1e-50, 1e-9, 1.0, 1e8, 1e13, f64::from_bits(1)] {
            let a = [
                scale,
                -scale,
                0.0,
                -0.0,
                scale * 0.5,
                scale,
                -scale,
                0.0,
                scale,
            ];
            let b = [1.0, 0.5, -0.0, 0.0, 2.0, -1.0, 1.0, 1.0, 0.25];
            let ref_d = shap_quad_dot_checked(&a, &b, KernelBackend::Scalar).unwrap();
            for &backend in &backends {
                let got = shap_quad_dot_checked(&a, &b, backend).unwrap();
                let tol = 1e-14 * ref_d.abs().max(1e-300);
                assert!((got - ref_d).abs() <= tol);
            }
        }
        // Overflow cancellation retry via LinearSpan fallback:
        for &backend in &backends {
            let d = shap_quad_dot_checked(
                &[f64::MAX, f64::MAX, 3.0, 0.0, 0.0, 0.0, 0.0, 0.0],
                &[2.0, -2.0, 1.0, 0.0, 0.0, 0.0, 0.0, 0.0],
                backend,
            )
            .unwrap();
            assert_eq!(d, 3.0);
            assert!(matches!(
                shap_quad_dot_checked(&[1.0, f64::NAN], &[1.0, 1.0], backend),
                Err(ArborError::InvalidFloat { index: 1, .. })
            ));
            assert!(matches!(
                shap_quad_dot_checked(&[1.0, f64::INFINITY], &[1.0, 1.0], backend),
                Err(ArborError::InvalidFloat { index: 1, .. })
            ));
        }
    }

    #[test]
    fn oblivious_vector_leaf_simd_matches_scalar_and_2p_oracle() {
        let backends = available_backends();
        let mut rng = Xoshiro256PlusPlus::from_seed(0x0B11_0001);

        let depths: &[usize] = if cfg!(miri) { &[3, 5] } else { &[2, 3, 5, 6] };
        for &depth in depths {
            let nq = oblivious_quadrature_order(depth);
            let num_leaves = 1usize << depth;
            let num_internal = num_leaves - 1;
            let p = 5usize; // feature 4 is dummy
            let u_t = 4usize;
            // Deliberately repeat feature 0 across two levels when depth >= 3.
            let mut level_local_feat = Vec::with_capacity(depth);
            for lvl in 0..depth {
                level_local_feat.push(if lvl == 2 { 0 } else { (lvl % u_t) as u32 });
            }

            // Build cover-conserved r_left / r_right with ~30% empty symmetric cells.
            let mut cover = vec![0.0_f64; num_internal + num_leaves];
            for l in 0..num_leaves {
                cover[num_internal + l] = if l % 3 == 1 && l + 1 < num_leaves {
                    0.0
                } else {
                    1.0 + 10.0 * rng.next_f64()
                };
            }
            let mut r_left = vec![0.0_f64; num_internal];
            let mut r_right = vec![0.0_f64; num_internal];
            for u in (0..num_internal).rev() {
                let cl = cover[2 * u + 1];
                let cr = cover[2 * u + 2];
                let ct = cl + cr;
                cover[u] = ct;
                if ct > 0.0 {
                    r_left[u] = cl / ct;
                    r_right[u] = cr / ct;
                } else {
                    r_left[u] = 0.5;
                    r_right[u] = 0.5;
                }
            }

            // Precompute edge quadrature tables for the oblivious tree.
            let (gl_u, gl_omu): (&[f64], &[f64]) = match nq {
                1 => (&GL_SIMD_1.u, &GL_SIMD_1.one_minus_u),
                2 => (&GL_SIMD_2.u, &GL_SIMD_2.one_minus_u),
                4 => (&GL_SIMD_4.u, &GL_SIMD_4.one_minus_u),
                _ => (&GL_SIMD_8.u, &GL_SIMD_8.one_minus_u),
            };
            let mut node_flags = vec![0u8; num_internal];
            let mut hot_quad = vec![0.0_f64; num_internal * 4 * nq];
            let mut rep_offset = vec![u32::MAX; num_internal];
            let mut rep_cold_quad = Vec::new();
            let mut feat_z = [1.0_f64; 16];
            #[allow(clippy::too_many_arguments)]
            fn fill_ov(
                u: usize,
                lvl: usize,
                depth: usize,
                nq: usize,
                gl_u: &[f64],
                gl_omu: &[f64],
                llf: &[u32],
                r_left: &[f64],
                r_right: &[f64],
                feat_z: &mut [f64; 16],
                node_flags: &mut [u8],
                hot_quad: &mut [f64],
                rep_offset: &mut [u32],
                rep_cold_quad: &mut Vec<f64>,
            ) {
                let lf = llf[lvl] as usize;
                let saved_z = feat_z[lf];
                if saved_z != 1.0 {
                    rep_offset[u] = rep_cold_quad.len() as u32;
                    rep_cold_quad.push(saved_z);
                    for q in 0..nq {
                        let gp = gl_omu[q] * saved_z + gl_u[q];
                        rep_cold_quad.push(gl_omu[q] / gp);
                    }
                    for q in 0..nq {
                        let gp = gl_omu[q] * saved_z + gl_u[q];
                        rep_cold_quad.push(-1.0 / (gl_omu[q] * gp));
                    }
                }
                for (dir, &ze) in [r_left[u], r_right[u]].iter().enumerate() {
                    let zn = saved_z * ze;
                    if zn == 0.0 {
                        node_flags[u] |= 1u8 << dir;
                    }
                    let base = (u * 2 + dir) * (2 * nq);
                    if saved_z == 1.0 {
                        for q in 0..nq {
                            let gn = gl_omu[q] * ze + gl_u[q];
                            hot_quad[base + q] = gn;
                            hot_quad[base + nq + q] = (1.0 - ze) / gn;
                        }
                    } else {
                        let num = saved_z * (1.0 - ze);
                        for q in 0..nq {
                            let gp = gl_omu[q] * saved_z + gl_u[q];
                            let gn = gl_omu[q] * zn + gl_u[q];
                            hot_quad[base + q] = gn / gp;
                            hot_quad[base + nq + q] = num / (gn * gp);
                        }
                    }
                }
                if lvl + 1 < depth {
                    feat_z[lf] = saved_z * r_left[u];
                    fill_ov(
                        2 * u + 1,
                        lvl + 1,
                        depth,
                        nq,
                        gl_u,
                        gl_omu,
                        llf,
                        r_left,
                        r_right,
                        feat_z,
                        node_flags,
                        hot_quad,
                        rep_offset,
                        rep_cold_quad,
                    );
                    feat_z[lf] = saved_z * r_right[u];
                    fill_ov(
                        2 * u + 2,
                        lvl + 1,
                        depth,
                        nq,
                        gl_u,
                        gl_omu,
                        llf,
                        r_left,
                        r_right,
                        feat_z,
                        node_flags,
                        hot_quad,
                        rep_offset,
                        rep_cold_quad,
                    );
                    feat_z[lf] = saved_z;
                }
            }
            fill_ov(
                0,
                0,
                depth,
                nq,
                gl_u,
                gl_omu,
                &level_local_feat,
                &r_left,
                &r_right,
                &mut feat_z,
                &mut node_flags,
                &mut hot_quad,
                &mut rep_offset,
                &mut rep_cold_quad,
            );

            let mut level_go_left = [false; 16];
            for slot in level_go_left.iter_mut().take(depth) {
                *slot = (rng.next_u64() & 1) != 0;
            }

            for &k_dim in &[2usize, 3, 4, 7, 11] {
                let leaf_values: Vec<f64> = (0..num_leaves * k_dim)
                    .map(|_| rng.next_f64() * 6.0 - 3.0)
                    .collect();
                let view = ObliviousLinearSimdView {
                    depth,
                    level_local_feat: &level_local_feat,
                    leaf_values: &leaf_values,
                    r_left: &r_left,
                    r_right: &r_right,
                    node_flags: &node_flags,
                    hot_quad: &hot_quad,
                    rep_offset: &rep_offset,
                    rep_cold_quad: &rep_cold_quad,
                };

                let (_bias, oracle_phi) = oracle_2p_oblivious_vec(
                    depth,
                    &level_local_feat,
                    &level_go_left,
                    &r_left,
                    &r_right,
                    &leaf_values,
                    k_dim,
                    p,
                );

                let mut b_scratch = vec![0.0_f64; (depth + 2) * nq * k_dim];
                let mut ref_phi = vec![0.0_f64; u_t * k_dim];
                eval_oblivious_linear_vec_simd(
                    &view,
                    k_dim,
                    &level_go_left,
                    ShapFeatureCond::None,
                    &mut b_scratch,
                    &mut ref_phi,
                    KernelBackend::Scalar,
                )
                .unwrap();

                for lf in 0..u_t {
                    for k in 0..k_dim {
                        assert!(
                            (ref_phi[lf * k_dim + k] - oracle_phi[k][lf]).abs() <= 1e-13,
                            "oblivious VL depth={depth} K={k_dim} scalar vs 2^p mismatch at lf={lf} k={k}"
                        );
                    }
                }

                for &backend in &backends {
                    for cond in [
                        ShapFeatureCond::None,
                        ShapFeatureCond::InS(0),
                        ShapFeatureCond::NotInS(0),
                    ] {
                        let mut got = vec![0.0_f64; u_t * k_dim];
                        eval_oblivious_linear_vec_simd(
                            &view,
                            k_dim,
                            &level_go_left,
                            cond,
                            &mut b_scratch,
                            &mut got,
                            backend,
                        )
                        .unwrap();
                        let mut sc = vec![0.0_f64; u_t * k_dim];
                        eval_oblivious_linear_vec_simd(
                            &view,
                            k_dim,
                            &level_go_left,
                            cond,
                            &mut b_scratch,
                            &mut sc,
                            KernelBackend::Scalar,
                        )
                        .unwrap();
                        for idx in 0..u_t * k_dim {
                            assert!(
                                (got[idx] - sc[idx]).abs() <= 1e-14,
                                "oblivious VL depth={depth} K={k_dim} cond={cond:?} backend={backend:?} mismatch at {idx}: {} vs {}",
                                got[idx],
                                sc[idx]
                            );
                        }
                    }
                }
            }
        }
    }

    #[test]
    fn path_dependent_primitives_and_pathological_repeated_cover_oracle() {
        let backends = available_backends();
        let mut rng = Xoshiro256PlusPlus::from_seed(0x9D01);

        // 1. Differential parity of extend_hot, extend_cold, unwind_single, fused_leaf_weights,
        //    accumulate_unwound_leaf_scalar, and accumulate_unwound_leaf_vec across m = 1..=18.
        let m_values: &[usize] = if cfg!(miri) {
            &[1, 3, 4, 7, 8, 9, 13]
        } else {
            &[1, 2, 3, 4, 5, 7, 8, 9, 12, 16, 18]
        };
        for &m in m_values {
            let c_in: Vec<f64> = (0..=m).map(|_| rng.next_f64() * 2.0 - 1.0).collect();
            let w_next: Vec<f64> = (0..=m).map(|_| rng.next_f64() + 0.05).collect();
            let z_e = 0.31_f64;
            let a = 1.7_f64;
            let b = -0.9_f64;

            let mut ref_hot = vec![0.0; m + 2];
            let mut ref_cold = vec![0.0; m + 2];
            let mut ref_unw = vec![0.0; m];
            let mut ref_weff = vec![0.0; m];
            pd_poly_extend_hot(&c_in, m, z_e, &mut ref_hot, KernelBackend::Scalar);
            pd_poly_extend_cold(&c_in, m, z_e, &mut ref_cold, KernelBackend::Scalar);
            pd_poly_unwind_single(&c_in, m, z_e, &mut ref_unw, KernelBackend::Scalar);
            let (ref_du, ref_ds) = pd_fused_leaf_weights(
                &w_next,
                &c_in,
                m,
                a,
                b,
                true,
                &mut ref_weff,
                KernelBackend::Scalar,
            );

            let path_feat: Vec<u32> = (0..m).map(|i| i as u32).collect();
            let path_z: Vec<f64> = (0..m).map(|_| rng.next_f64()).collect();
            let hot_mask: u64 = if m == 64 {
                0xAAAA_AAAA_AAAA_AAAA
            } else {
                ((1u64 << m) - 1) & 0x5B5B_5B5B_5B5B_5B5B
            };
            let mut ref_phi = vec![0.0_f64; m];
            pd_accumulate_unwound_leaf_scalar(
                m,
                hot_mask,
                -0.25,
                2.5,
                &path_feat,
                &path_z,
                &w_next[..m],
                &c_in,
                &mut ref_phi,
                KernelBackend::Scalar,
            );

            for &backend in &backends {
                let mut got_hot = vec![0.0; m + 2];
                let mut got_cold = vec![0.0; m + 2];
                let mut got_unw = vec![0.0; m];
                let mut got_weff = vec![0.0; m];
                pd_poly_extend_hot(&c_in, m, z_e, &mut got_hot, backend);
                pd_poly_extend_cold(&c_in, m, z_e, &mut got_cold, backend);
                pd_poly_unwind_single(&c_in, m, z_e, &mut got_unw, backend);
                let (got_du, got_ds) =
                    pd_fused_leaf_weights(&w_next, &c_in, m, a, b, true, &mut got_weff, backend);
                let mut got_phi = vec![0.0_f64; m];
                pd_accumulate_unwound_leaf_scalar(
                    m,
                    hot_mask,
                    -0.25,
                    2.5,
                    &path_feat,
                    &path_z,
                    &w_next[..m],
                    &c_in,
                    &mut got_phi,
                    backend,
                );

                for i in 0..=m + 1 {
                    assert!((got_hot[i] - ref_hot[i]).abs() <= 1e-14);
                    assert_eq!(got_cold[i].to_bits(), ref_cold[i].to_bits());
                }
                for i in 0..m {
                    assert!((got_unw[i] - ref_unw[i]).abs() <= 1e-14);
                    assert!((got_weff[i] - ref_weff[i]).abs() <= 1e-14);
                    assert!((got_phi[i] - ref_phi[i]).abs() <= 1e-14);
                }
                assert!((got_du - ref_du).abs() <= 1e-14);
                assert!((got_ds - ref_ds).abs() <= 1e-14);

                for &k_dim in &[2usize, 3, 4, 7, 11] {
                    let v_leaf: Vec<f64> = (0..k_dim).map(|k| (k as f64) * 0.7 - 1.5).collect();
                    let mut ref_vl = vec![0.0_f64; m * k_dim];
                    let mut got_vl = vec![0.0_f64; m * k_dim];
                    pd_accumulate_unwound_leaf_vec(
                        m,
                        hot_mask,
                        -0.25,
                        &path_feat,
                        &path_z,
                        &w_next[..m],
                        &c_in,
                        &v_leaf,
                        k_dim,
                        &mut ref_vl,
                        KernelBackend::Scalar,
                    );
                    pd_accumulate_unwound_leaf_vec(
                        m,
                        hot_mask,
                        -0.25,
                        &path_feat,
                        &path_z,
                        &w_next[..m],
                        &c_in,
                        &v_leaf,
                        k_dim,
                        &mut got_vl,
                        backend,
                    );
                    for idx in 0..m * k_dim {
                        assert!(
                            (got_vl[idx] - ref_vl[idx]).abs() <= 1e-14,
                            "pd_vec m={m} K={k_dim} backend={backend:?} mismatch"
                        );
                    }
                }
            }
        }

        // 2. Pathological PathDependent cover vector: repeated feature splitting 5x along one
        //    root-to-leaf path with z_e in {0.0, 1e-15, 1e-300, 1.0 - 1e-15, 1.0}.
        let pathological_zs = [0.0_f64, 1e-15, 1e-300, 1.0 - 1e-15, 1.0];
        for &z_edge in &pathological_zs {
            // 5-split caterpillar on feature 0 + 1 split on feature 1.
            // Evaluate exact Shapley via pd_poly_extend_hot / pd_poly_unwind_single /
            // pd_accumulate_unwound_leaf_scalar and compare against 2^2 brute-force!
            let z_other = 1.0 - z_edge;
            let leaf_vals = [10.0, 20.0, 30.0, 40.0, 50.0, 60.0];
            // Tree: 5 splits on feat 0 (going left along path -> depth 5), then feat 1 split
            // at node 4? Even cleaner: 5 splits on feat 0, right leaves are leaf_vals[0..5],
            // deepest left leaf is leaf_vals[5].
            let v_s0 = {
                // S = {} (neither feat 0 in S)
                let mut acc = leaf_vals[5];
                for lvl in (0..5).rev() {
                    acc = z_edge * acc + z_other * leaf_vals[lvl];
                }
                acc
            };
            let v_s1 = leaf_vals[5]; // x[0] routes left at all 5 splits
            let oracle_phi0 = v_s1 - v_s0;

            for &backend in &backends {
                let mut phi = [0.0_f64; 2];
                let mut c_cur = [0.0_f64; 8];
                c_cur[0] = 1.0;
                let mut z_cur = 1.0_f64;
                let mut o_cur = true;
                for (lvl, &v_right) in leaf_vals[..5].iter().enumerate() {
                    if lvl == 0 {
                        // Right (cold) leaf: z = z_other, o = false
                        if z_other != 0.0 {
                            let mut c_r = [0.0_f64; 8];
                            pd_poly_extend_cold(&c_cur, 0, z_other, &mut c_r, backend);
                            let s_cold = -v_right * c_r[0];
                            pd_accumulate_unwound_leaf_scalar(
                                1,
                                0,
                                s_cold,
                                v_right,
                                &[0],
                                &[z_other],
                                &[1.0],
                                &c_r,
                                &mut phi,
                                backend,
                            );
                        }
                        // Left (hot) child: extend degree 0 -> 1
                        let mut c_next = [0.0_f64; 8];
                        pd_poly_extend_hot(&c_cur, 0, z_edge, &mut c_next, backend);
                        c_cur = c_next;
                        z_cur = z_edge;
                        o_cur = true;
                    } else {
                        // Repeated feature 0: unwind degree 1 -> 0, then re-extend!
                        let mut q_tmp = [0.0_f64; 8];
                        pd_poly_unwind_single(&c_cur, 1, z_cur, &mut q_tmp, backend);
                        // Right (cold) leaf: z_new = z_cur * z_other, o_new = false
                        let z_new_r = z_cur * z_other;
                        if z_new_r != 0.0 {
                            let mut c_r = [0.0_f64; 8];
                            pd_poly_extend_cold(&q_tmp, 0, z_new_r, &mut c_r, backend);
                            let s_cold = -v_right * c_r[0];
                            pd_accumulate_unwound_leaf_scalar(
                                1,
                                0,
                                s_cold,
                                v_right,
                                &[0],
                                &[z_new_r],
                                &[1.0],
                                &c_r,
                                &mut phi,
                                backend,
                            );
                        }
                        // Left (hot) child: z_new = z_cur * z_edge, o_new = true
                        let z_new_l = z_cur * z_edge;
                        let mut c_next = [0.0_f64; 8];
                        pd_poly_extend_hot(&q_tmp, 0, z_new_l, &mut c_next, backend);
                        c_cur = c_next;
                        z_cur = z_new_l;
                        o_cur = true;
                    }
                }
                // Deepest left leaf
                let hot_mask = if o_cur { 1u64 } else { 0u64 };
                pd_accumulate_unwound_leaf_scalar(
                    1,
                    hot_mask,
                    0.0,
                    leaf_vals[5],
                    &[0],
                    &[z_cur],
                    &[1.0],
                    &c_cur,
                    &mut phi,
                    backend,
                );
                assert!(phi[0].is_finite(), "NaN/Inf for z_edge={z_edge}");
                assert!(
                    (phi[0] - oracle_phi0).abs() <= 1e-13,
                    "pathological 5x repeat z_edge={z_edge} backend={backend:?}: {} vs {}",
                    phi[0],
                    oracle_phi0
                );
                assert_eq!(phi[1].to_bits(), 0);
            }
        }
    }

    #[test]
    fn interactions_simd_symmetry_dummy_zero_efficiency_and_2p_oracle() {
        let backends = available_backends();

        // 1. Hot tree interactions (`NQ in {1, 2, 4, 8}`) vs 2^p brute-force oracle + 0.00e0 symmetry.
        fn check_inter_nq<const NQ: usize>(
            depth: usize,
            rule: &FixedGlSimdRule<NQ>,
            backends: &[KernelBackend],
            seed: u64,
        ) {
            let p = 6usize;
            let n_active = 5usize; // feature 5 is dummy
            let tree = build_synthetic_hot_tree::<NQ>(depth, n_active, p, rule, seed, true, 1.0);
            let row = [-0.35, 0.4, 0.75, -0.6, 0.15, 123.0];
            let (bias, oracle_phi, oracle_inter) = oracle_2p_hot_tree(&tree.nodes, &row);
            let active_feats: Vec<u32> = (0..n_active as u32).collect();
            let n_int = tree.nodes.len();

            // Compute raw prediction directly on tree.
            let mut id = 0usize;
            let raw_pred = loop {
                let n = &tree.nodes[id];
                let dir = usize::from(!n.eval_goes_left(row[n.feature as usize]));
                if n.child[dir] == u32::MAX {
                    break n.leaf_val[dir];
                }
                id = n.child[dir] as usize;
            };

            let mut ref_out = vec![0.0_f64; p * p];
            let mut ref_main = vec![0.0_f64; p];
            {
                let mut hdc = vec![0u8; n_int];
                let mut foc = vec![0u64; n_int];
                let mut pc = vec![0.0_f64; n_int * NQ];
                eval_linear_hot_interactions_simd::<NQ>(
                    &tree.nodes,
                    &tree.subtree_mask,
                    &tree.rep_cold_quad,
                    tree.self_nested_mask,
                    &tree.local_to_global,
                    rule,
                    &row[..n_active],
                    p,
                    &mut hdc,
                    &mut foc,
                    &mut pc,
                    &mut ref_main,
                    &mut ref_out,
                    KernelBackend::Scalar,
                );
                finalize_interactions_matrix_simd(
                    &active_feats,
                    p,
                    &ref_main,
                    &mut ref_out,
                    KernelBackend::Scalar,
                );
            }

            for &backend in backends {
                let mut hdc = vec![0u8; n_int];
                let mut foc = vec![0u64; n_int];
                let mut pc = vec![0.0_f64; n_int * NQ];
                let mut main_k = vec![0.0_f64; p];
                let mut out_k = vec![0.0_f64; p * p];
                eval_linear_hot_interactions_simd::<NQ>(
                    &tree.nodes,
                    &tree.subtree_mask,
                    &tree.rep_cold_quad,
                    tree.self_nested_mask,
                    &tree.local_to_global,
                    rule,
                    &row[..n_active],
                    p,
                    &mut hdc,
                    &mut foc,
                    &mut pc,
                    &mut main_k,
                    &mut out_k,
                    backend,
                );
                finalize_interactions_matrix_simd(&active_feats, p, &main_k, &mut out_k, backend);

                // Exact 0.00e0 bit symmetry + dummy exact +0.0 + row-sum + efficiency + 2^p parity.
                let mut grand_sum = 0.0_f64;
                for i in 0..p {
                    let mut row_sum = 0.0_f64;
                    for j in 0..p {
                        assert_eq!(
                            out_k[i * p + j].to_bits(),
                            out_k[j * p + i].to_bits(),
                            "bit-exact symmetry violated NQ={NQ} backend={backend:?} ({i},{j})"
                        );
                        assert!(
                            (out_k[i * p + j] - ref_out[i * p + j]).abs() <= 1e-14,
                            "SIMD vs scalar inter mismatch NQ={NQ} backend={backend:?} ({i},{j})"
                        );
                        assert!(
                            (out_k[i * p + j] - oracle_inter[i * p + j]).abs() <= 1e-12,
                            "inter vs 2^p mismatch NQ={NQ} backend={backend:?} ({i},{j}): {} vs {}",
                            out_k[i * p + j],
                            oracle_inter[i * p + j]
                        );
                        if i == p - 1 || j == p - 1 {
                            assert_eq!(
                                out_k[i * p + j].to_bits(),
                                0,
                                "dummy feature must be exact +0.0"
                            );
                        }
                        row_sum += out_k[i * p + j];
                    }
                    assert!(
                        (row_sum - oracle_phi[i]).abs() <= 1e-12,
                        "row sum vs phi_main mismatch at i={i}: {row_sum} vs {}",
                        oracle_phi[i]
                    );
                    assert!(
                        (row_sum - main_k[i]).abs() <= 1e-14,
                        "row sum vs main_k mismatch at i={i}: {row_sum} vs {}",
                        main_k[i]
                    );
                    grand_sum += row_sum;
                }
                assert!(
                    (grand_sum + bias - raw_pred).abs() <= 1e-13,
                    "efficiency violated NQ={NQ}: {} + {} != {}",
                    grand_sum,
                    bias,
                    raw_pred
                );
            }
        }

        check_inter_nq::<1>(2, &GL_SIMD_1, &backends, 0x301);
        check_inter_nq::<2>(4, &GL_SIMD_2, &backends, 0x302);
        check_inter_nq::<4>(6, &GL_SIMD_4, &backends, 0x304);
        check_inter_nq::<8>(9, &GL_SIMD_8, &backends, 0x308);

        // 2. Tile-transpose `finalize_interactions_matrix_simd` across all required dimensions
        //    `p in {1, 2, 7, 8, 9, 16, 32, 35}` (dense + sparse active features + dummy + `-0.0`).
        let mut rng = Xoshiro256PlusPlus::from_seed(0xF1FA);
        let p_list: &[usize] = if cfg!(miri) {
            &[1, 2, 7, 8, 9, 16, 17]
        } else {
            &[1, 2, 7, 8, 9, 16, 32, 35]
        };
        for &p in p_list {
            for dense in [true, false] {
                let active: Vec<u32> = if dense {
                    // Leave last feature dummy when p >= 2 to prove dummy stays exact +0.0!
                    let active_cnt = if p >= 2 { p - 1 } else { 1 };
                    (0..active_cnt as u32).collect()
                } else {
                    (0..p).step_by(5).map(|i| i as u32).collect()
                };
                let mut base_mat = vec![0.0_f64; p * p];
                let mut main_k = vec![0.0_f64; p];
                for &gi_u in &active {
                    let gi = gi_u as usize;
                    main_k[gi] = rng.next_f64() * 4.0 - 2.0;
                    for &gj_u in &active {
                        let gj = gj_u as usize;
                        if gi != gj {
                            #[allow(clippy::manual_is_multiple_of)]
                            let is_neg_zero = (gi + gj) % 11 == 0;
                            base_mat[gi * p + gj] = if is_neg_zero {
                                -0.0
                            } else {
                                rng.next_f64() * 2.0 - 1.0
                            };
                        }
                    }
                }

                let mut ref_mat = base_mat.clone();
                finalize_interactions_matrix_simd(
                    &active,
                    p,
                    &main_k,
                    &mut ref_mat,
                    KernelBackend::Scalar,
                );

                for &backend in &backends {
                    let mut got = base_mat.clone();
                    finalize_interactions_matrix_simd(&active, p, &main_k, &mut got, backend);
                    for i in 0..p {
                        for j in 0..p {
                            assert_eq!(
                                got[i * p + j].to_bits(),
                                got[j * p + i].to_bits(),
                                "finalize bit-exact symmetry failed p={p} dense={dense} backend={backend:?} ({i},{j})"
                            );
                            assert!(
                                (got[i * p + j] - ref_mat[i * p + j]).abs() <= 1e-14,
                                "finalize vs scalar mismatch p={p} dense={dense} backend={backend:?} ({i},{j})"
                            );
                            let i_active = active.binary_search(&(i as u32)).is_ok();
                            let j_active = active.binary_search(&(j as u32)).is_ok();
                            if !i_active || !j_active {
                                assert_eq!(
                                    got[i * p + j].to_bits(),
                                    0,
                                    "dummy feature not exact +0.0 at p={p} ({i},{j})"
                                );
                            }
                        }
                    }
                    for &gi_u in &active {
                        let gi = gi_u as usize;
                        let rsum: f64 = (0..p).map(|j| got[gi * p + j]).sum();
                        assert!(
                            (rsum - main_k[gi]).abs() <= 1e-14,
                            "finalize row-sum mismatch p={p} gi={gi}"
                        );
                    }
                }
            }
        }

        // 3. `shap_inter_propagate_ancestors` parity across `nq in {1, 2, 4, 8, 16, 32}`.
        for &nq in &[1usize, 2, 4, 8, 16, 32] {
            let p = 12usize;
            let anc_len = 7usize;
            let anc_gf: Vec<usize> = (0..anc_len).collect();
            let anc_delta: Vec<f64> = (0..anc_len * nq)
                .map(|_| rng.next_f64() * 2.0 - 1.0)
                .collect();
            let d_b: Vec<f64> = (0..nq).map(|_| rng.next_f64() * 2.0 - 1.0).collect();
            let mut ref_out = vec![0.0_f64; p * p];
            assert!(shap_inter_propagate_ancestors(
                &anc_gf,
                &anc_delta,
                anc_len,
                &d_b,
                nq,
                9,
                p,
                &mut ref_out,
                KernelBackend::Scalar,
            ));
            for &backend in &backends {
                let mut got = vec![0.0_f64; p * p];
                assert!(shap_inter_propagate_ancestors(
                    &anc_gf, &anc_delta, anc_len, &d_b, nq, 9, p, &mut got, backend,
                ));
                for idx in 0..p * p {
                    assert!((got[idx] - ref_out[idx]).abs() <= 1e-14);
                }
            }
        }
    }

    fn available_popcnt_backends() -> Vec<ShapPopcntBackend> {
        let mut out = vec![ShapPopcntBackend::Scalar];
        if is_shap_avx2_fma_available() {
            out.push(ShapPopcntBackend::Avx2);
        }
        if is_shap_avx512_vpopcntdq_available() {
            out.push(ShapPopcntBackend::Avx512Vpopcntdq);
        }
        out
    }

    fn test_beta_weight(m: usize, i: usize) -> f64 {
        let mut val = 1.0 / (m as f64);
        let k = i.min(m - 1 - i);
        for step in 0..k {
            val *= ((step + 1) as f64) / ((m - 1 - step) as f64);
        }
        val
    }

    #[test]
    fn interventional_leaf_bitmask_weights_zero_ulp_all_backends() {
        let backends = available_popcnt_backends();
        let mut rng = Xoshiro256PlusPlus::from_seed(0x909C_7711);
        let r_values: Vec<usize> = if cfg!(miri) {
            vec![3, 4, 7, 8, 9, 12, 16, 17, 23, 35]
        } else {
            (3..=35).collect()
        };
        let n_neg_values: &[usize] = if cfg!(miri) {
            &[0, 1, 5]
        } else {
            &[0, 1, 5, 19]
        };

        for &r in &r_values {
            for &n_neg in n_neg_values {
                let pos_beta: Vec<f64> = (1..=r)
                    .map(|c| test_beta_weight(c + n_neg, c - 1))
                    .collect();
                let neg_beta: Vec<f64> = if n_neg == 0 {
                    Vec::new()
                } else {
                    (0..=r).map(|c| test_beta_weight(c + n_neg, c)).collect()
                };

                // Exercise all-ones, single-bit, sparse, dense, and zero `alive_mask` / `pos_masks`.
                let alive_cases: &[u64] = if cfg!(miri) {
                    &[u64::MAX, 1u64 << 63, 0x5555_0000_AAAA_00FF]
                } else {
                    &[
                        u64::MAX,
                        1u64,
                        1u64 << 63,
                        0x5555_0000_AAAA_00FF,
                        0x0000_0000_0000_0000,
                        rng.next_u64() | 1,
                    ]
                };

                for (case_idx, &alive_mask) in alive_cases.iter().enumerate() {
                    let pos_masks: Vec<u64> = (0..r)
                        .map(|i| match case_idx {
                            0 => rng.next_u64() & alive_mask,
                            1 => {
                                if i % 2 == 0 {
                                    alive_mask
                                } else {
                                    0
                                }
                            }
                            2 => alive_mask,
                            _ => (rng.next_u64() & rng.next_u64()) & alive_mask,
                        })
                        .collect();

                    // Completely independent per-background-bit reference (zero bit-sliced DP!).
                    let mut ref_neg_sum = 0.0_f64;
                    let mut ref_pos_sums = vec![0.0_f64; r];
                    for b in 0..64 {
                        let bit = 1u64 << b;
                        if (alive_mask & bit) == 0 {
                            continue;
                        }
                        let mut c_b = 0usize;
                        for &pm in &pos_masks {
                            if (pm & bit) != 0 {
                                c_b += 1;
                            }
                        }
                        if n_neg > 0 {
                            ref_neg_sum += neg_beta[c_b];
                        }
                        if c_b > 0 {
                            let wp = pos_beta[c_b - 1];
                            for (i, &pm) in pos_masks.iter().enumerate() {
                                if (pm & bit) != 0 {
                                    ref_pos_sums[i] += wp;
                                }
                            }
                        }
                    }

                    let mut cnt_s = vec![0u64; r + 1];
                    let mut nz_cnt_s = vec![0u64; r];
                    let mut nz_wpos_s = vec![0.0_f64; r];
                    let mut scalar_pos = vec![0.0_f64; r];
                    let scalar_neg = interventional_leaf_bitmask_weights_simd(
                        alive_mask,
                        r,
                        &pos_masks,
                        &neg_beta,
                        &pos_beta,
                        &mut cnt_s,
                        &mut nz_cnt_s,
                        &mut nz_wpos_s,
                        &mut scalar_pos,
                        ShapPopcntBackend::Scalar,
                    );

                    assert!(
                        (scalar_neg - ref_neg_sum).abs() <= 1e-13,
                        "r={r} n_neg={n_neg} case={case_idx}: scalar_neg={scalar_neg} vs ref={ref_neg_sum}"
                    );
                    for i in 0..r {
                        assert!(
                            (scalar_pos[i] - ref_pos_sums[i]).abs() <= 1e-13,
                            "r={r} n_neg={n_neg} i={i}: scalar_pos={} vs ref={}",
                            scalar_pos[i],
                            ref_pos_sums[i]
                        );
                    }

                    for &backend in &backends {
                        let mut cnt = vec![0u64; r + 1];
                        let mut nz_cnt = vec![0u64; r];
                        let mut nz_wpos = vec![0.0_f64; r];
                        let mut got_pos = vec![f64::NAN; r];
                        let got_neg = interventional_leaf_bitmask_weights_simd(
                            alive_mask,
                            r,
                            &pos_masks,
                            &neg_beta,
                            &pos_beta,
                            &mut cnt,
                            &mut nz_cnt,
                            &mut nz_wpos,
                            &mut got_pos,
                            backend,
                        );
                        assert_eq!(
                            got_neg.to_bits(),
                            scalar_neg.to_bits(),
                            "0-ULP neg_sum mismatch backend={backend:?} r={r} n_neg={n_neg}"
                        );
                        for i in 0..r {
                            assert_eq!(
                                got_pos[i].to_bits(),
                                scalar_pos[i].to_bits(),
                                "0-ULP pos_sum[{i}] mismatch backend={backend:?} r={r} n_neg={n_neg}"
                            );
                        }
                    }
                }
            }
        }
    }

    #[test]
    fn eval_linear_hot_tree_batch4_zero_ulp_all_backends() {
        let backends = available_backends();
        let mut rng = Xoshiro256PlusPlus::from_seed(0xB47C_4001);

        fn check_nq<const NQ: usize>(
            depth: usize,
            rule: &FixedGlSimdRule<NQ>,
            backends: &[KernelBackend],
            rng: &mut Xoshiro256PlusPlus,
        ) {
            let scales: &[f64] = if cfg!(miri) {
                &[1.0, 1e-50, 1e13]
            } else {
                &[1e-50, 1e-9, 1.0, 1e8, 1e13, f64::MIN_POSITIVE * 0.25]
            };
            for &include_zero_cover in &[false, true] {
                for &n_active in &[2usize, 6] {
                    for &scale in scales {
                        let built = build_synthetic_hot_tree::<NQ>(
                            depth,
                            n_active,
                            8,
                            rule,
                            rng.next_u64(),
                            include_zero_cover,
                            scale,
                        );
                        let nodes = built.nodes;
                        let rep_cold = built.rep_cold_quad;
                        let self_nested = built.self_nested_mask;
                        let local_to_global = built.local_to_global;
                        let u_t = local_to_global.len();
                        let p = 8usize;

                        // 4 diverse rows: normal, exact threshold tie, NaNs, and opposite signs.
                        let mut x_rows = [[0.0_f64; 8]; 4];
                        for (r, row) in x_rows.iter_mut().enumerate() {
                            for (c, slot) in row.iter_mut().enumerate() {
                                *slot = if r == 2 && c % 2 == 0 {
                                    f64::NAN
                                } else if r == 1 && !nodes.is_empty() {
                                    nodes[c % nodes.len()].threshold
                                } else {
                                    rng.next_f64() * 4.0 - 2.0
                                };
                            }
                        }
                        let mut x_local_rows = vec![vec![0.0_f64; u_t]; 4];
                        let mut x_local_batch4 = vec![[0.0_f64; 4]; u_t];
                        for r in 0..4 {
                            for (lf, &gf) in local_to_global.iter().enumerate() {
                                let v = x_rows[r][gf as usize];
                                x_local_rows[r][lf] = v;
                                x_local_batch4[lf][r] = v;
                            }
                        }

                        for &local_out in &[false, true] {
                            let out_len = if local_out { u_t } else { p };
                            let mut ref_outs = vec![vec![0.0_f64; out_len]; 4];
                            for r in 0..4 {
                                eval_linear_hot_tree_simd::<NQ>(
                                    &nodes,
                                    &rep_cold,
                                    self_nested,
                                    rule,
                                    &x_local_rows[r],
                                    local_out,
                                    &mut ref_outs[r],
                                    KernelBackend::Scalar,
                                );
                            }

                            for &backend in backends {
                                let mut p0 = vec![0.0_f64; out_len];
                                let mut p1 = vec![0.0_f64; out_len];
                                let mut p2 = vec![0.0_f64; out_len];
                                let mut p3 = vec![0.0_f64; out_len];
                                {
                                    let mut outs = [
                                        p0.as_mut_slice(),
                                        p1.as_mut_slice(),
                                        p2.as_mut_slice(),
                                        p3.as_mut_slice(),
                                    ];
                                    eval_linear_hot_tree_batch4_simd::<NQ>(
                                        &nodes,
                                        &rep_cold,
                                        self_nested,
                                        rule,
                                        &x_local_batch4,
                                        local_out,
                                        &mut outs,
                                        backend,
                                    );
                                }
                                let got = [&p0, &p1, &p2, &p3];
                                for r in 0..4 {
                                    for c in 0..out_len {
                                        assert_eq!(
                                            got[r][c].to_bits(),
                                            ref_outs[r][c].to_bits(),
                                            "0-ULP batch4 mismatch NQ={NQ} zero_cov={include_zero_cover} n_active={n_active} scale={scale:e} local_out={local_out} backend={backend:?} r={r} c={c}"
                                        );
                                    }
                                }
                            }
                        }
                    }
                }
            }
        }

        check_nq::<1>(2, &GL_SIMD_1, &backends, &mut rng);
        check_nq::<2>(4, &GL_SIMD_2, &backends, &mut rng);
        check_nq::<4>(6, &GL_SIMD_4, &backends, &mut rng);
        if !cfg!(miri) {
            check_nq::<8>(9, &GL_SIMD_8, &backends, &mut rng);
        } else {
            check_nq::<8>(5, &GL_SIMD_8, &backends, &mut rng);
        }
    }

    #[test]
    fn eval_oblivious_linear_vec_batch4_zero_ulp_and_overflow_fallback() {
        let backends = available_backends();
        let mut rng = Xoshiro256PlusPlus::from_seed(0x0B14_BEEF);

        let depths: &[usize] = if cfg!(miri) {
            &[1, 4, 6]
        } else {
            &[1, 4, 6, 9]
        };
        let ks: &[usize] = if cfg!(miri) {
            &[2, 7, 11]
        } else {
            &[2, 3, 4, 7, 11]
        };

        for &depth in depths {
            let nq = oblivious_quadrature_order(depth);
            let num_leaves = 1usize << depth;
            let num_internal = num_leaves - 1;
            let u_t = depth.min(5);
            let mut level_local_feat = Vec::with_capacity(depth);
            for lvl in 0..depth {
                level_local_feat.push(if lvl == 3 { 0 } else { (lvl % u_t) as u32 });
            }

            let mut cover = vec![0.0_f64; num_internal + num_leaves];
            for l in 0..num_leaves {
                cover[num_internal + l] = if l % 5 == 2 && l + 1 < num_leaves {
                    0.0
                } else {
                    1.0 + 8.0 * rng.next_f64()
                };
            }
            let mut r_left = vec![0.0_f64; num_internal];
            let mut r_right = vec![0.0_f64; num_internal];
            for u in (0..num_internal).rev() {
                let cl = cover[2 * u + 1];
                let cr = cover[2 * u + 2];
                let ct = cl + cr;
                cover[u] = ct;
                if ct > 0.0 {
                    r_left[u] = cl / ct;
                    r_right[u] = cr / ct;
                } else {
                    r_left[u] = 0.5;
                    r_right[u] = 0.5;
                }
            }

            let (gl_u, gl_omu): (&[f64], &[f64]) = match nq {
                1 => (&GL_SIMD_1.u, &GL_SIMD_1.one_minus_u),
                2 => (&GL_SIMD_2.u, &GL_SIMD_2.one_minus_u),
                4 => (&GL_SIMD_4.u, &GL_SIMD_4.one_minus_u),
                _ => (&GL_SIMD_8.u, &GL_SIMD_8.one_minus_u),
            };
            let mut node_flags = vec![0u8; num_internal];
            let mut hot_quad = vec![0.0_f64; num_internal * 4 * nq];
            let mut rep_offset = vec![u32::MAX; num_internal];
            let mut rep_cold_quad = Vec::new();
            let mut feat_z = [1.0_f64; 16];
            #[allow(clippy::too_many_arguments)]
            fn fill_tables(
                u: usize,
                lvl: usize,
                depth: usize,
                nq: usize,
                gl_u: &[f64],
                gl_omu: &[f64],
                llf: &[u32],
                r_left: &[f64],
                r_right: &[f64],
                feat_z: &mut [f64; 16],
                node_flags: &mut [u8],
                hot_quad: &mut [f64],
                rep_offset: &mut [u32],
                rep_cold_quad: &mut Vec<f64>,
            ) {
                let lf = llf[lvl] as usize;
                let saved_z = feat_z[lf];
                if saved_z != 1.0 {
                    rep_offset[u] = rep_cold_quad.len() as u32;
                    rep_cold_quad.push(saved_z);
                    for q in 0..nq {
                        let gp = gl_omu[q] * saved_z + gl_u[q];
                        rep_cold_quad.push(gl_omu[q] / gp);
                    }
                    for q in 0..nq {
                        let gp = gl_omu[q] * saved_z + gl_u[q];
                        rep_cold_quad.push(-1.0 / (gl_omu[q] * gp));
                    }
                }
                for (dir, &ze) in [r_left[u], r_right[u]].iter().enumerate() {
                    let zn = saved_z * ze;
                    if zn == 0.0 {
                        node_flags[u] |= 1u8 << dir;
                    }
                    let base = (u * 2 + dir) * (2 * nq);
                    if saved_z == 1.0 {
                        for q in 0..nq {
                            let gn = gl_omu[q] * ze + gl_u[q];
                            hot_quad[base + q] = gn;
                            hot_quad[base + nq + q] = (1.0 - ze) / gn;
                        }
                    } else {
                        let num = saved_z * (1.0 - ze);
                        for q in 0..nq {
                            let gp = gl_omu[q] * saved_z + gl_u[q];
                            let gn = gl_omu[q] * zn + gl_u[q];
                            hot_quad[base + q] = gn / gp;
                            hot_quad[base + nq + q] = num / (gn * gp);
                        }
                    }
                }
                if lvl + 1 < depth {
                    feat_z[lf] = saved_z * r_left[u];
                    fill_tables(
                        2 * u + 1,
                        lvl + 1,
                        depth,
                        nq,
                        gl_u,
                        gl_omu,
                        llf,
                        r_left,
                        r_right,
                        feat_z,
                        node_flags,
                        hot_quad,
                        rep_offset,
                        rep_cold_quad,
                    );
                    feat_z[lf] = saved_z * r_right[u];
                    fill_tables(
                        2 * u + 2,
                        lvl + 1,
                        depth,
                        nq,
                        gl_u,
                        gl_omu,
                        llf,
                        r_left,
                        r_right,
                        feat_z,
                        node_flags,
                        hot_quad,
                        rep_offset,
                        rep_cold_quad,
                    );
                    feat_z[lf] = saved_z;
                }
            }
            fill_tables(
                0,
                0,
                depth,
                nq,
                gl_u,
                gl_omu,
                &level_local_feat,
                &r_left,
                &r_right,
                &mut feat_z,
                &mut node_flags,
                &mut hot_quad,
                &mut rep_offset,
                &mut rep_cold_quad,
            );

            let mut dir_batch4 = [[false; 16]; 4];
            for (r, row_dirs) in dir_batch4.iter_mut().enumerate() {
                for (lvl, slot) in row_dirs.iter_mut().take(depth).enumerate() {
                    *slot = ((r + lvl) & 1) == 0;
                }
            }

            for &k_dim in ks {
                let leaf_values: Vec<f64> = (0..num_leaves * k_dim)
                    .map(|_| (rng.next_f64() - 0.5) * 6.0)
                    .collect();
                let view = ObliviousLinearSimdView {
                    depth,
                    level_local_feat: &level_local_feat,
                    leaf_values: &leaf_values,
                    r_left: &r_left,
                    r_right: &r_right,
                    node_flags: &node_flags,
                    hot_quad: &hot_quad,
                    rep_offset: &rep_offset,
                    rep_cold_quad: &rep_cold_quad,
                };

                // 2^u_t brute-force oracle for depth <= 6 (`phi_o[k][lf]` flattened to `[lf * k_dim + k]`).
                let oracle_2p: Option<Vec<Vec<f64>>> = if depth <= 6 {
                    Some(
                        (0..4)
                            .map(|r| {
                                let (_, phi_o) = oracle_2p_oblivious_vec(
                                    depth,
                                    &level_local_feat,
                                    &dir_batch4[r],
                                    &r_left,
                                    &r_right,
                                    &leaf_values,
                                    k_dim,
                                    u_t,
                                );
                                let mut flat = vec![0.0_f64; u_t * k_dim];
                                for lf in 0..u_t {
                                    for k in 0..k_dim {
                                        flat[lf * k_dim + k] = phi_o[k][lf];
                                    }
                                }
                                flat
                            })
                            .collect(),
                    )
                } else {
                    None
                };

                let per_row_b = (depth + 2) * nq * k_dim;
                for &backend in &backends {
                    let mut single_refs = vec![vec![0.0_f64; u_t * k_dim]; 4];
                    let mut b_single = vec![0.0_f64; per_row_b];
                    for r in 0..4 {
                        eval_oblivious_linear_vec_simd(
                            &view,
                            k_dim,
                            &dir_batch4[r],
                            ShapFeatureCond::None,
                            &mut b_single,
                            &mut single_refs[r],
                            backend,
                        )
                        .expect("single oblivious vec");
                        let mut bounded_1row = vec![0.0_f64; u_t * k_dim];
                        eval_oblivious_linear_vec_bounded_simd(
                            &view,
                            k_dim,
                            true,
                            &dir_batch4[r],
                            &mut b_single,
                            &mut bounded_1row,
                            backend,
                        )
                        .expect("bounded 1-row");
                        for idx in 0..u_t * k_dim {
                            assert_eq!(
                                bounded_1row[idx].to_bits(),
                                single_refs[r][idx].to_bits(),
                                "0-ULP bounded 1-row mismatch depth={depth} K={k_dim} backend={backend:?}"
                            );
                        }
                    }

                    for &bounded_finite in &[false, true] {
                        let mut p0 = vec![0.0_f64; u_t * k_dim];
                        let mut p1 = vec![0.0_f64; u_t * k_dim];
                        let mut p2 = vec![0.0_f64; u_t * k_dim];
                        let mut p3 = vec![0.0_f64; u_t * k_dim];
                        let mut b4 = vec![0.0_f64; 4 * per_row_b];
                        {
                            let mut outs = [
                                p0.as_mut_slice(),
                                p1.as_mut_slice(),
                                p2.as_mut_slice(),
                                p3.as_mut_slice(),
                            ];
                            eval_oblivious_linear_vec_batch4_simd(
                                &view,
                                k_dim,
                                bounded_finite,
                                &dir_batch4,
                                &mut b4,
                                &mut outs,
                                backend,
                            )
                            .expect("batch4 oblivious vec");
                        }
                        let got = [&p0, &p1, &p2, &p3];
                        for r in 0..4 {
                            for idx in 0..u_t * k_dim {
                                assert_eq!(
                                    got[r][idx].to_bits(),
                                    single_refs[r][idx].to_bits(),
                                    "0-ULP batch4 oblivious mismatch depth={depth} K={k_dim} bounded={bounded_finite} backend={backend:?} r={r} idx={idx}"
                                );
                                if let Some(ref oracles) = oracle_2p {
                                    assert!(
                                        (got[r][idx] - oracles[r][idx]).abs() <= 1e-13,
                                        "2^p oracle mismatch depth={depth} K={k_dim} r={r} idx={idx}"
                                    );
                                }
                            }
                        }
                    }
                }
            }
        }

        // Overflow fallback verification (`1e305` leaves, `bounded_finite == false`).
        {
            let depth = 4usize;
            let nq = oblivious_quadrature_order(depth);
            let num_leaves = 1usize << depth;
            let num_internal = num_leaves - 1;
            let k_dim = 7usize;
            let level_local_feat = [0u32, 1, 2, 3];
            let r_left = vec![0.5_f64; num_internal];
            let r_right = vec![0.5_f64; num_internal];
            let node_flags = vec![0u8; num_internal];
            let mut hot_quad = vec![0.0_f64; num_internal * 4 * nq];
            for u in 0..num_internal {
                for dir in 0..2 {
                    let base = (u * 2 + dir) * (2 * nq);
                    for q in 0..nq {
                        let g = GL_SIMD_2.one_minus_u[q] * 0.5 + GL_SIMD_2.u[q];
                        hot_quad[base + q] = g;
                        hot_quad[base + nq + q] = 0.5 / g;
                    }
                }
            }
            let rep_offset = vec![u32::MAX; num_internal];
            let leaf_values: Vec<f64> = (0..num_leaves * k_dim)
                .map(|i| if i % 2 == 0 { 1e305_f64 } else { -1e305_f64 })
                .collect();
            let view = ObliviousLinearSimdView {
                depth,
                level_local_feat: &level_local_feat,
                leaf_values: &leaf_values,
                r_left: &r_left,
                r_right: &r_right,
                node_flags: &node_flags,
                hot_quad: &hot_quad,
                rep_offset: &rep_offset,
                rep_cold_quad: &[],
            };
            let dir_batch4 = [[true; 16], [false; 16], [true; 16], [false; 16]];
            let per_row_b = (depth + 2) * nq * k_dim;
            for &backend in &backends {
                let mut p0 = vec![0.0_f64; 4 * k_dim];
                let mut p1 = vec![0.0_f64; 4 * k_dim];
                let mut p2 = vec![0.0_f64; 4 * k_dim];
                let mut p3 = vec![0.0_f64; 4 * k_dim];
                let mut b4 = vec![0.0_f64; 4 * per_row_b];
                let mut outs = [
                    p0.as_mut_slice(),
                    p1.as_mut_slice(),
                    p2.as_mut_slice(),
                    p3.as_mut_slice(),
                ];
                eval_oblivious_linear_vec_batch4_simd(
                    &view,
                    k_dim,
                    false,
                    &dir_batch4,
                    &mut b4,
                    &mut outs,
                    backend,
                )
                .expect("1e305 overflow fallback must succeed cleanly");
                for row_out in [&p0, &p1, &p2, &p3] {
                    assert!(
                        row_out.iter().all(|v| v.is_finite()),
                        "non-finite output on 1e305 fallback backend={backend:?}"
                    );
                }
            }
        }
    }
}
