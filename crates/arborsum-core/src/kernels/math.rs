//! L1d-tiled self-contained SIMD elementary math kernels (`exp_f64`, `ln_f64`, `ln_1p_f64`,
//! and fused objective/metric tile kernels).
//!
//! All public APIs are 100% safe and perform zero heap allocations. Targeted `#[allow(unsafe_code)]`
//! is strictly confined to minimal private `x86_64` SIMD load/store helpers and verified
//! runtime-dispatched entry calls, with at most one unsafe operation per `unsafe` block and
//! strict-provenance pointer derivation from typed array chunks or masked tail slices.
//!
//! # Guarantees
//! - **`<= 1.0 ULP` accuracy** across the full IEEE-754 `f64` domain (including subnormal
//!   gradual underflow and extreme boundary points).
//! - **`0`-ULP (`to_bits()`) bit-exact parity** across `MathBackend::Scalar`,
//!   `MathBackend::Avx2Fma`, and `MathBackend::Avx512` on every `u64` bit pattern (including
//!   `±0.0`, `±inf`, subnormals, qNaN, sNaN, and payload NaNs) and every slice length.

#![deny(unsafe_code)]

use crate::error::{ArborError, Result};
use crate::kernels::histogram::is_avx512_available;

/// L1d-resident stack tile length: 256 `f64`s = 2,048 B (`2 KiB` = 32 cache lines).
/// Up to 4 concurrent tiles (`8 KiB`) fit comfortably inside 32 KiB / 48 KiB L1d with zero heap allocs.
pub const MATH_TILE_LEN: usize = 256;

/// Execution backend selector for FMA-enabled elementary math kernels.
///
/// (`Avx2Fma` requires BOTH runtime `"avx2"` and `"fma"`, keeping `miri-avx2` sound even if
/// invoked without `+fma`.)
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum MathBackend {
    /// Automatically selects `Avx512` -> `Avx2Fma` -> `Scalar`.
    #[default]
    Auto,
    /// Portable scalar IEEE-754 FMA implementation.
    Scalar,
    /// `x86_64` 4-wide `f64` AVX2 + FMA implementation.
    Avx2Fma,
    /// `x86_64` 8-wide `f64` AVX-512 (`avx512f + avx512dq + avx512vl`) implementation.
    Avx512,
}

/// Returns `true` when runtime `x86_64` AVX2 and FMA instruction sets are both available.
#[inline]
pub fn is_avx2_fma_available() -> bool {
    #[cfg(target_arch = "x86_64")]
    {
        std::arch::is_x86_feature_detected!("avx2") && std::arch::is_x86_feature_detected!("fma")
    }
    #[cfg(not(target_arch = "x86_64"))]
    {
        false
    }
}

impl MathBackend {
    /// Resolves `Auto` to the fastest runtime-supported backend (`Avx512 -> Avx2Fma -> Scalar`),
    /// or validates that an explicitly requested SIMD backend is supported on the current host.
    #[inline]
    pub fn resolve(self) -> Result<Self> {
        match self {
            Self::Auto => {
                if is_avx512_available() {
                    Ok(Self::Avx512)
                } else if is_avx2_fma_available() {
                    Ok(Self::Avx2Fma)
                } else {
                    Ok(Self::Scalar)
                }
            }
            Self::Scalar => Ok(Self::Scalar),
            Self::Avx2Fma => {
                if is_avx2_fma_available() {
                    Ok(Self::Avx2Fma)
                } else {
                    Err(ArborError::InvalidConfig {
                        field: "backend",
                        reason: "MathBackend::Avx2Fma requested on CPU without AVX2+FMA support"
                            .to_string(),
                    })
                }
            }
            Self::Avx512 => {
                if is_avx512_available() {
                    Ok(Self::Avx512)
                } else {
                    Err(ArborError::InvalidConfig {
                        field: "backend",
                        reason:
                            "MathBackend::Avx512 requested on CPU without AVX-512 (F+DQ+VL) support"
                                .to_string(),
                    })
                }
            }
        }
    }
}

// ============================================================================
// Exact IEEE-754 Constants
// ============================================================================

const EXP_MIN_CLAMP: f64 = f64::from_bits(0xC087_5000_0000_0000); // -746.0
const EXP_MAX_CLAMP: f64 = f64::from_bits(0x4086_3000_0000_0000); // +710.0
const INV_LN2: f64 = f64::from_bits(0x3FF7_1547_652B_82FE); // 1.4426950408889634 (RN(1/ln 2))
const MAGIC_ROUND: f64 = f64::from_bits(0x4338_0000_0000_0000); // 6_755_399_441_055_744.0 (1.5 * 2^52)
const BIAS_M2046: u64 = 0x4337_FFFF_FFFF_F802; // MAGIC_ROUND.to_bits() - 2046
const SIGN_MASK_U64: u64 = 0x8000_0000_0000_0000;
const ABS_MASK_U64: u64 = 0x7FFF_FFFF_FFFF_FFFF;
const POS_INF_BITS: u64 = 0x7FF0_0000_0000_0000;
const QNAN_F64: f64 = f64::from_bits(0x7FF8_0000_0000_0000);

// 108-bit split of ln(2): LN2_HI + LN2_LO = ln(2) + delta, |delta| < 2^-109
const LN2_HI: f64 = f64::from_bits(0x3FE6_2E42_FEFA_39EF); // 0.6931471805599453
const LN2_LO: f64 = f64::from_bits(0x3C7A_BC9E_3B39_803F); // 2.3190468138462996e-17

// Exact RN(1 / k!) coefficients k = 2..=13 (all k! <= 6_227_020_800 < 2^53 are exact in f64):
const EXP_C2: f64 = f64::from_bits(0x3FE0_0000_0000_0000); // 1.0 / 2.0
const EXP_C3: f64 = 1.0 / 6.0;
const EXP_C4: f64 = 1.0 / 24.0;
const EXP_C5: f64 = 1.0 / 120.0;
const EXP_C6: f64 = 1.0 / 720.0;
const EXP_C7: f64 = 1.0 / 5_040.0;
const EXP_C8: f64 = 1.0 / 40_320.0;
const EXP_C9: f64 = 1.0 / 362_880.0;
const EXP_C10: f64 = 1.0 / 3_628_800.0;
const EXP_C11: f64 = 1.0 / 39_916_800.0;
const EXP_C12: f64 = 1.0 / 479_001_600.0;
const EXP_C13: f64 = 1.0 / 6_227_020_800.0;
// Additional terms for cancellation-free `exp_m1(u) - u` on `|u| < 0.5` (`15! < 2^53` exact):
const EXP_C14: f64 = 1.0 / 87_178_291_200.0;
const EXP_C15: f64 = 1.0 / 1_307_674_368_000.0;

// `ln_f64` / `ln_1p_f64` constants:
const LN_SQRT2_HALF_BITS: u64 = 0x3FE6_A09E_667F_3BCD; // ~sqrt(2)/2
const LN_MANT_OFFSET: u64 = 0x0009_5F61_9980_C433; // 0x3FF0_0000_0000_0000 - LN_SQRT2_HALF_BITS
const LN_MANT_MASK: u64 = 0x000F_FFFF_FFFF_FFFF;
const LN_MIN_NORMAL_BITS: u64 = 0x0010_0000_0000_0000; // f64::MIN_POSITIVE
const LN_NORMAL_SPAN_BITS: u64 = 0x7FE0_0000_0000_0000; // 0x7FF0_... - 0x0010_...
const LN_MBIAS_NORM: u64 = 0x4337_FFFF_FFFF_FC01; // MAGIC_ROUND.to_bits() - 1023
const LN_MBIAS_SUB: u64 = 0x4337_FFFF_FFFF_FBCB; // MAGIC_ROUND.to_bits() - 1077
const TWO_POW_54: f64 = f64::from_bits(0x4350_0000_0000_0000); // 2^54

// 41-bit + 53-bit exact-product split of ln(2): m_d * LN2_SPLIT_HI is 100% EXACT for all |m| <= 2048!
const LN2_SPLIT_HI: f64 = f64::from_bits(0x3FE6_2E42_FEFA_3000); // 0.6931471805596629
const LN2_SPLIT_LO: f64 = f64::from_bits(0x3D53_DE6A_F278_ECE6); // 2.8235290563031577e-13

// Odd-series rational coefficients L_k = RN(2 / (2k + 1)) for k = 1..=10:
const LN_L1: f64 = 2.0 / 3.0;
const LN_L2: f64 = 2.0 / 5.0;
const LN_L3: f64 = 2.0 / 7.0;
const LN_L4: f64 = 2.0 / 9.0;
const LN_L5: f64 = 2.0 / 11.0;
const LN_L6: f64 = 2.0 / 13.0;
const LN_L7: f64 = 2.0 / 15.0;
const LN_L8: f64 = 2.0 / 17.0;
const LN_L9: f64 = 2.0 / 19.0;
const LN_L10: f64 = 2.0 / 21.0;

// ============================================================================
// Single-Value Exact Scalar Kernels (0-ULP Reference Sequence)
// ============================================================================

/// Computes `e^x` using compensated Cody-Waite FMA range reduction and a degree-13 even/odd
/// Estrin-Horner polynomial (`< 0.79 ULP` on all normal outputs, `<= 1.0 ULP` across gradual
/// subnormal underflow, and `0`-ULP identical to [`exp_f64_into`]).
#[inline]
pub fn exp_f64(x: f64) -> f64 {
    let x1 = if EXP_MIN_CLAMP > x { EXP_MIN_CLAMP } else { x };
    let x_c = if EXP_MAX_CLAMP < x1 {
        EXP_MAX_CLAMP
    } else {
        x1
    };
    let kd_biased = x_c.mul_add(INV_LN2, MAGIC_ROUND);
    let kd = kd_biased - MAGIC_ROUND;
    let neg_kd = f64::from_bits(kd.to_bits() ^ SIGN_MASK_U64);

    let t = neg_kd.mul_add(LN2_HI, x_c);
    let hi = neg_kd.mul_add(LN2_LO, t);
    let lo = neg_kd.mul_add(LN2_LO, t - hi);

    let hi2 = hi * hi;
    let p_even = EXP_C12
        .mul_add(hi2, EXP_C10)
        .mul_add(hi2, EXP_C8)
        .mul_add(hi2, EXP_C6)
        .mul_add(hi2, EXP_C4)
        .mul_add(hi2, EXP_C2);
    let p_odd = EXP_C13
        .mul_add(hi2, EXP_C11)
        .mul_add(hi2, EXP_C9)
        .mul_add(hi2, EXP_C7)
        .mul_add(hi2, EXP_C5)
        .mul_add(hi2, EXP_C3);
    let p = hi.mul_add(p_odd, p_even);
    let corr = lo.mul_add(hi, lo);
    let tail = hi2.mul_add(p, corr);

    let s = 1.0 + hi;
    let e = hi - (s - 1.0);
    let exp_r = s + (e + tail);

    let u = kd_biased.to_bits().wrapping_sub(BIAS_M2046);
    let eb1 = u >> 1;
    let eb2 = u.wrapping_sub(eb1);
    let scale1 = f64::from_bits(eb1 << 52);
    let scale2 = f64::from_bits(eb2 << 52);
    let raw_y = (exp_r * scale1) * scale2;

    if x.is_nan() { QNAN_F64 } else { raw_y }
}

/// Evaluates `exp(u) - 1.0 - u = u^2 * sum_{k=2}^{15} u^{k-2} / k!` directly for `|u| < 0.5`
/// without cancellation or `libm::exp_m1` calls (`<= 1.0 ULP`, used by `gamma_deviance_sample`).
#[inline]
pub(crate) fn exp_m1_minus_x_small_f64(u: f64) -> f64 {
    let u2 = u * u;
    let u2_lo = u.mul_add(u, -u2);
    let p_even = EXP_C14
        .mul_add(u2, EXP_C12)
        .mul_add(u2, EXP_C10)
        .mul_add(u2, EXP_C8)
        .mul_add(u2, EXP_C6)
        .mul_add(u2, EXP_C4);
    let p_odd = EXP_C15
        .mul_add(u2, EXP_C13)
        .mul_add(u2, EXP_C11)
        .mul_add(u2, EXP_C9)
        .mul_add(u2, EXP_C7)
        .mul_add(u2, EXP_C5)
        .mul_add(u2, EXP_C3);
    let h = 0.5 * u2;
    let rem = u2.mul_add(u * u.mul_add(p_even, p_odd), 0.5 * u2_lo);
    h + rem
}

/// Core `ln(x)` polynomial evaluation given already-normalized bits `u_norm` and bias `mbias`.
#[inline(always)]
fn ln_f64_from_norm_bits(u_norm: u64, mbias: u64) -> f64 {
    let u_adj = u_norm.wrapping_add(LN_MANT_OFFSET);
    let m_bits = (u_adj >> 52).wrapping_add(mbias);
    let m_d = f64::from_bits(m_bits) - MAGIC_ROUND;
    let f_bits = (u_adj & LN_MANT_MASK).wrapping_add(LN_SQRT2_HALF_BITS);
    let f = f64::from_bits(f_bits);

    let d = f - 1.0;
    let s = d / (2.0 + d);
    let z = s * s;
    let w = z * z;
    let hfsq = 0.5 * (d * d);
    let p_odd = LN_L9
        .mul_add(w, LN_L7)
        .mul_add(w, LN_L5)
        .mul_add(w, LN_L3)
        .mul_add(w, LN_L1);
    let p_even = LN_L10
        .mul_add(w, LN_L8)
        .mul_add(w, LN_L6)
        .mul_add(w, LN_L4)
        .mul_add(w, LN_L2);
    let r_poly = z.mul_add(p_odd, w * p_even);
    let t_poly = s.mul_add(hfsq + r_poly, m_d * LN2_SPLIT_LO);
    let p_hi = m_d * LN2_SPLIT_HI;

    let s1 = d - hfsq;
    let e1 = (d - s1) - hfsq;
    let s2 = p_hi + s1;
    let e2 = s1 - (s2 - p_hi);
    s2 + ((e1 + e2) + t_poly)
}

/// Computes the natural logarithm `ln(x)` using centered decomposition onto `[sqrt(2)/2, sqrt(2))`
/// and the `fdlibm` second-order Padé identity with double Fast2Sum (`< 0.86 ULP` everywhere on
/// `(0.0, f64::MAX]` and `0`-ULP identical to [`ln_f64_into`]).
#[inline]
pub fn ln_f64(x: f64) -> f64 {
    let u = x.to_bits();
    if u.wrapping_sub(LN_MIN_NORMAL_BITS) < LN_NORMAL_SPAN_BITS {
        return ln_f64_from_norm_bits(u, LN_MBIAS_NORM);
    }
    ln_f64_cold(x, u)
}

#[cold]
#[inline(never)]
fn ln_f64_cold(x: f64, u: u64) -> f64 {
    if (u & ABS_MASK_U64) == 0 {
        return f64::NEG_INFINITY;
    }
    if u == POS_INF_BITS {
        return f64::INFINITY;
    }
    if u > SIGN_MASK_U64 || (u & ABS_MASK_U64) > POS_INF_BITS {
        return QNAN_F64;
    }
    // Positive subnormal: `0 < u < LN_MIN_NORMAL_BITS`.
    let u_norm = (x * TWO_POW_54).to_bits();
    ln_f64_from_norm_bits(u_norm, LN_MBIAS_SUB)
}

/// Computes `ln(1.0 + x)` without cancellation near `0.0` (`< 0.86 ULP` on `(-1.0, f64::MAX]`,
/// `0` ULP on `±0.0` & subnormals, and `0`-ULP identical to [`ln_1p_f64_into`]).
#[inline]
pub fn ln_1p_f64(x: f64) -> f64 {
    if x == 0.0 {
        return x;
    }
    if !(x > -1.0 && x < f64::INFINITY) {
        if x == -1.0 {
            return f64::NEG_INFINITY;
        }
        if x == f64::INFINITY {
            return f64::INFINITY;
        }
        return QNAN_F64;
    }
    ln_1p_f64_finite_in_domain(x)
}

/// Core `ln(1 + x)` sequence for `x in (-1.0, +inf)` with `x != -0.0`.
#[inline(always)]
fn ln_1p_f64_finite_in_domain(x: f64) -> f64 {
    let u_val = 1.0 + x;
    let abs_x = f64::from_bits(x.to_bits() & ABS_MASK_U64);
    let c = if abs_x < 1.0 {
        x - (u_val - 1.0)
    } else {
        1.0 - (u_val - x)
    };

    let u_norm = u_val.to_bits();
    let u_adj = u_norm.wrapping_add(LN_MANT_OFFSET);
    let m_bits = (u_adj >> 52).wrapping_add(LN_MBIAS_NORM);
    let m_d = f64::from_bits(m_bits) - MAGIC_ROUND;
    let f_bits = (u_adj & LN_MANT_MASK).wrapping_add(LN_SQRT2_HALF_BITS);
    let f = f64::from_bits(f_bits);

    let (d, c_over_u) = if m_d == 0.0 {
        (x, 0.0)
    } else {
        (f - 1.0, c / u_val)
    };

    let s = d / (2.0 + d);
    let z = s * s;
    let w = z * z;
    let hfsq = 0.5 * (d * d);
    let p_odd = LN_L9
        .mul_add(w, LN_L7)
        .mul_add(w, LN_L5)
        .mul_add(w, LN_L3)
        .mul_add(w, LN_L1);
    let p_even = LN_L10
        .mul_add(w, LN_L8)
        .mul_add(w, LN_L6)
        .mul_add(w, LN_L4)
        .mul_add(w, LN_L2);
    let r_poly = z.mul_add(p_odd, w * p_even);
    let t_poly = s.mul_add(hfsq + r_poly, m_d * LN2_SPLIT_LO) + c_over_u;
    let p_hi = m_d * LN2_SPLIT_HI;

    let s1 = d - hfsq;
    let e1 = (d - s1) - hfsq;
    let s2 = p_hi + s1;
    let e2 = s1 - (s2 - p_hi);
    s2 + ((e1 + e2) + t_poly)
}

#[inline(always)]
fn exp_clamped_scaled_scalar_one(x: f64, lo: f64, hi: f64, scale: f64) -> f64 {
    let c1 = if lo > x { lo } else { x };
    let clamped = if hi < c1 { hi } else { c1 };
    exp_f64(scale * clamped)
}

#[inline(always)]
fn sigmoid_pair_scalar_one(x: f64) -> (f64, f64) {
    if x.is_nan() {
        return (QNAN_F64, QNAN_F64);
    }
    let neg_abs = f64::from_bits(x.to_bits() | SIGN_MASK_U64);
    let e = exp_f64(neg_abs);
    let denom = 1.0 + e;
    let maj = 1.0 / denom;
    let min = e / denom;
    if x < 0.0 { (min, maj) } else { (maj, min) }
}

// ============================================================================
// Private x86_64 AVX2+FMA & AVX-512 SIMD Kernels
// ============================================================================

#[cfg(target_arch = "x86_64")]
mod simd_x86_math {
    use core::arch::x86_64::{
        __m128d, __m256d, __m512d, __mmask8, _CMP_EQ_OQ, _CMP_GT_OQ, _CMP_LT_OQ, _CMP_UNORD_Q,
        _mm_cvtsd_f64, _mm_storeu_pd, _mm256_add_epi64, _mm256_add_pd, _mm256_and_pd,
        _mm256_and_si256, _mm256_andnot_pd, _mm256_blendv_pd, _mm256_castpd_si256,
        _mm256_castpd256_pd128, _mm256_castsi256_pd, _mm256_cmp_pd, _mm256_cmpeq_epi64,
        _mm256_cmpgt_epi64, _mm256_div_pd, _mm256_extractf128_pd, _mm256_fmadd_pd, _mm256_loadu_pd,
        _mm256_max_pd, _mm256_min_pd, _mm256_movemask_pd, _mm256_mul_pd, _mm256_or_pd,
        _mm256_set1_epi64x, _mm256_set1_pd, _mm256_slli_epi64, _mm256_srli_epi64, _mm256_storeu_pd,
        _mm256_sub_epi64, _mm256_sub_pd, _mm256_xor_pd, _mm256_xor_si256, _mm512_add_epi64,
        _mm512_add_pd, _mm512_and_si512, _mm512_andnot_pd, _mm512_castpd_si512,
        _mm512_castpd512_pd256, _mm512_castsi512_pd, _mm512_cmplt_epu64_mask,
        _mm512_cmpneq_epi64_mask, _mm512_div_pd, _mm512_extractf64x4_pd, _mm512_fmadd_pd,
        _mm512_loadu_pd, _mm512_mask_blend_pd, _mm512_maskz_loadu_pd, _mm512_mul_pd, _mm512_or_pd,
        _mm512_set1_epi64, _mm512_set1_pd, _mm512_slli_epi64, _mm512_srli_epi64, _mm512_storeu_pd,
        _mm512_sub_epi64, _mm512_sub_pd, _mm512_xor_pd,
    };
    #[cfg(miri)]
    use core::arch::x86_64::{_mm512_castpd256_pd512, _mm512_insertf64x4};
    #[cfg(not(miri))]
    use core::arch::x86_64::{_mm512_cmp_pd_mask, _mm512_max_pd, _mm512_min_pd};

    use super::{
        BIAS_M2046, EXP_C2, EXP_C3, EXP_C4, EXP_C5, EXP_C6, EXP_C7, EXP_C8, EXP_C9, EXP_C10,
        EXP_C11, EXP_C12, EXP_C13, EXP_MAX_CLAMP, EXP_MIN_CLAMP, INV_LN2, LN_L1, LN_L2, LN_L3,
        LN_L4, LN_L5, LN_L6, LN_L7, LN_L8, LN_L9, LN_L10, LN_MANT_MASK, LN_MANT_OFFSET,
        LN_MBIAS_NORM, LN_MIN_NORMAL_BITS, LN_NORMAL_SPAN_BITS, LN_SQRT2_HALF_BITS, LN2_HI, LN2_LO,
        LN2_SPLIT_HI, LN2_SPLIT_LO, MAGIC_ROUND, QNAN_F64, SIGN_MASK_U64,
        exp_clamped_scaled_scalar_one, exp_f64, ln_1p_f64, ln_f64, sigmoid_pair_scalar_one,
    };

    // ------------------------------------------------------------------------
    // Minimal Strict-Provenance Load/Store Primitives (1 unsafe op per block)
    // ------------------------------------------------------------------------

    #[inline]
    #[target_feature(enable = "avx2,fma")]
    #[allow(unsafe_code)]
    fn load_f64x4(chunk: &[f64; 4]) -> __m256d {
        let ptr = core::ptr::from_ref(chunk).cast::<f64>();
        // SAFETY: `chunk` is a live shared reference to `[f64; 4]` (4 contiguous initialized
        // `f64` values = 32 bytes with full 32B provenance); `_mm256_loadu_pd` requires 1-byte alignment.
        unsafe { _mm256_loadu_pd(ptr) }
    }

    #[inline]
    #[target_feature(enable = "avx2,fma")]
    #[allow(unsafe_code)]
    fn store_f64x4(chunk: &mut [f64; 4], v: __m256d) {
        let ptr = core::ptr::from_mut(chunk).cast::<f64>();
        // SAFETY: `chunk` is a live exclusive mutable reference to `[f64; 4]` (4 contiguous
        // writable `f64` values = 32 bytes with full 32B provenance); `_mm256_storeu_pd` requires 1-byte alignment.
        unsafe { _mm256_storeu_pd(ptr, v) };
    }

    #[inline]
    #[target_feature(enable = "avx512f,avx512dq,avx512vl")]
    #[allow(unsafe_code)]
    fn load_f64x8(chunk: &[f64; 8]) -> __m512d {
        let ptr = core::ptr::from_ref(chunk).cast::<f64>();
        // SAFETY: `chunk` is a live shared reference to `[f64; 8]` (8 contiguous initialized
        // `f64` values = 64 bytes with full 64B provenance); `_mm512_loadu_pd` requires 1-byte alignment.
        unsafe { _mm512_loadu_pd(ptr) }
    }

    #[inline]
    #[target_feature(enable = "avx512f,avx512dq,avx512vl")]
    #[allow(unsafe_code)]
    fn store_f64x8(chunk: &mut [f64; 8], v: __m512d) {
        let ptr = core::ptr::from_mut(chunk).cast::<f64>();
        // SAFETY: `chunk` is a live exclusive mutable reference to `[f64; 8]` (8 contiguous
        // writable `f64` values = 64 bytes with full 64B provenance); `_mm512_storeu_pd` requires 1-byte alignment.
        unsafe { _mm512_storeu_pd(ptr, v) };
    }

    #[inline]
    #[target_feature(enable = "avx512f,avx512dq,avx512vl")]
    #[allow(unsafe_code)]
    fn maskz_load_f64_tail(tail: &[f64], k_tail: __mmask8) -> __m512d {
        debug_assert!(!tail.is_empty() && tail.len() < 8);
        debug_assert_eq!(k_tail, ((1u16 << tail.len()) - 1) as __mmask8);
        let ptr = tail.as_ptr();
        // SAFETY: `k_tail` enables strictly lanes `0..rem` where `rem == tail.len()` (`1 <= rem < 8`),
        // so only bytes `0..(rem * 8)` within `tail`'s live allocation and provenance are accessed;
        // `_mm512_maskz_loadu_pd` requires 1-byte alignment.
        unsafe { _mm512_maskz_loadu_pd(k_tail, ptr) }
    }

    #[inline]
    #[target_feature(enable = "avx512f,avx512dq,avx512vl")]
    #[allow(unsafe_code)]
    fn store_f64x4_512(chunk: &mut [f64; 4], v: __m256d) {
        let ptr = core::ptr::from_mut(chunk).cast::<f64>();
        // SAFETY: `chunk` is a live exclusive mutable reference to `[f64; 4]` (4 contiguous
        // writable `f64` values = 32 bytes with full 32B provenance); `_mm256_storeu_pd` requires 1-byte alignment.
        unsafe { _mm256_storeu_pd(ptr, v) };
    }

    #[inline]
    #[target_feature(enable = "avx512f,avx512dq,avx512vl")]
    #[allow(unsafe_code)]
    fn store_f64x2_512(chunk: &mut [f64; 2], v: __m128d) {
        let ptr = core::ptr::from_mut(chunk).cast::<f64>();
        // SAFETY: `chunk` is a live exclusive mutable reference to `[f64; 2]` (2 contiguous
        // writable `f64` values = 16 bytes with full 16B provenance); `_mm_storeu_pd` requires 1-byte alignment.
        unsafe { _mm_storeu_pd(ptr, v) };
    }

    /// Stores `1..=7` low lanes of `v` into `dst_tail` using 100% unmasked width-decomposed
    /// `256b (4) + 128b (2) + 64b (1)` stores, avoiding byte-strobed `_mm512_mask_storeu_pd`
    /// store-to-load forwarding stalls on immediate scalar readbacks.
    #[inline]
    #[target_feature(enable = "avx512f,avx512dq,avx512vl")]
    fn store_f64_tail_avx512(dst_tail: &mut [f64], v: __m512d) {
        debug_assert!(!dst_tail.is_empty() && dst_tail.len() < 8);
        let (c4, rem4) = dst_tail.as_chunks_mut::<4>();
        let (rest, half): (&mut [f64], __m256d) = if let Some(lo4) = c4.first_mut() {
            store_f64x4_512(lo4, _mm512_castpd512_pd256(v));
            (rem4, _mm512_extractf64x4_pd::<1>(v))
        } else {
            (rem4, _mm512_castpd512_pd256(v))
        };
        let (c2, rem2) = rest.as_chunks_mut::<2>();
        let q = if let Some(lo2) = c2.first_mut() {
            store_f64x2_512(lo2, _mm256_castpd256_pd128(half));
            _mm256_extractf128_pd::<1>(half)
        } else {
            _mm256_castpd256_pd128(half)
        };
        if let Some(last) = rem2.first_mut() {
            *last = _mm_cvtsd_f64(q);
        }
    }

    // ------------------------------------------------------------------------
    // AVX2 + FMA Register Evaluators (4x f64)
    // ------------------------------------------------------------------------

    #[inline]
    #[target_feature(enable = "avx2,fma")]
    fn exp_pd_avx2(vx: __m256d) -> __m256d {
        let v_min = _mm256_set1_pd(EXP_MIN_CLAMP);
        let v_max = _mm256_set1_pd(EXP_MAX_CLAMP);
        let v_inv_ln2 = _mm256_set1_pd(INV_LN2);
        let v_magic = _mm256_set1_pd(MAGIC_ROUND);
        let v_sign = _mm256_set1_pd(f64::from_bits(SIGN_MASK_U64));
        let v_ln2_hi = _mm256_set1_pd(LN2_HI);
        let v_ln2_lo = _mm256_set1_pd(LN2_LO);
        let v_one = _mm256_set1_pd(1.0);
        let v_bias = _mm256_set1_epi64x(BIAS_M2046 as i64);

        // NaN-preserving clamp: constant bound FIRST matches `if bound >/< x { bound } else { x }`.
        let vx1 = _mm256_max_pd(v_min, vx);
        let vxc = _mm256_min_pd(v_max, vx1);

        let v_kd_biased = _mm256_fmadd_pd(vxc, v_inv_ln2, v_magic);
        let v_kd = _mm256_sub_pd(v_kd_biased, v_magic);
        let v_neg_kd = _mm256_xor_pd(v_kd, v_sign);

        let vt = _mm256_fmadd_pd(v_neg_kd, v_ln2_hi, vxc);
        let v_hi = _mm256_fmadd_pd(v_neg_kd, v_ln2_lo, vt);
        let v_lo = _mm256_fmadd_pd(v_neg_kd, v_ln2_lo, _mm256_sub_pd(vt, v_hi));

        let v_hi2 = _mm256_mul_pd(v_hi, v_hi);
        let mut p_even = _mm256_set1_pd(EXP_C12);
        p_even = _mm256_fmadd_pd(p_even, v_hi2, _mm256_set1_pd(EXP_C10));
        p_even = _mm256_fmadd_pd(p_even, v_hi2, _mm256_set1_pd(EXP_C8));
        p_even = _mm256_fmadd_pd(p_even, v_hi2, _mm256_set1_pd(EXP_C6));
        p_even = _mm256_fmadd_pd(p_even, v_hi2, _mm256_set1_pd(EXP_C4));
        p_even = _mm256_fmadd_pd(p_even, v_hi2, _mm256_set1_pd(EXP_C2));

        let mut p_odd = _mm256_set1_pd(EXP_C13);
        p_odd = _mm256_fmadd_pd(p_odd, v_hi2, _mm256_set1_pd(EXP_C11));
        p_odd = _mm256_fmadd_pd(p_odd, v_hi2, _mm256_set1_pd(EXP_C9));
        p_odd = _mm256_fmadd_pd(p_odd, v_hi2, _mm256_set1_pd(EXP_C7));
        p_odd = _mm256_fmadd_pd(p_odd, v_hi2, _mm256_set1_pd(EXP_C5));
        p_odd = _mm256_fmadd_pd(p_odd, v_hi2, _mm256_set1_pd(EXP_C3));

        let vp = _mm256_fmadd_pd(v_hi, p_odd, p_even);
        let v_corr = _mm256_fmadd_pd(v_lo, v_hi, v_lo);
        let v_tail = _mm256_fmadd_pd(v_hi2, vp, v_corr);

        let vs = _mm256_add_pd(v_one, v_hi);
        let ve = _mm256_sub_pd(v_hi, _mm256_sub_pd(vs, v_one));
        let v_exp_r = _mm256_add_pd(vs, _mm256_add_pd(ve, v_tail));

        let vu = _mm256_sub_epi64(_mm256_castpd_si256(v_kd_biased), v_bias);
        let v_eb1 = _mm256_srli_epi64::<1>(vu);
        let v_eb2 = _mm256_sub_epi64(vu, v_eb1);
        let v_scale1 = _mm256_castsi256_pd(_mm256_slli_epi64::<52>(v_eb1));
        let v_scale2 = _mm256_castsi256_pd(_mm256_slli_epi64::<52>(v_eb2));
        let mut v_y = _mm256_mul_pd(_mm256_mul_pd(v_exp_r, v_scale1), v_scale2);

        let nan_mask = _mm256_cmp_pd::<_CMP_UNORD_Q>(vx, vx);
        if _mm256_movemask_pd(nan_mask) != 0 {
            v_y = _mm256_blendv_pd(v_y, _mm256_set1_pd(QNAN_F64), nan_mask);
        }
        v_y
    }

    #[inline]
    #[target_feature(enable = "avx2,fma")]
    fn ln_pd_avx2_normal(vx: __m256d) -> __m256d {
        let vu = _mm256_castpd_si256(vx);
        let v_u_adj = _mm256_add_epi64(vu, _mm256_set1_epi64x(LN_MANT_OFFSET as i64));
        let v_m_bits = _mm256_add_epi64(
            _mm256_srli_epi64::<52>(v_u_adj),
            _mm256_set1_epi64x(LN_MBIAS_NORM as i64),
        );
        let v_md = _mm256_sub_pd(_mm256_castsi256_pd(v_m_bits), _mm256_set1_pd(MAGIC_ROUND));
        let v_f_bits = _mm256_add_epi64(
            _mm256_and_si256(v_u_adj, _mm256_set1_epi64x(LN_MANT_MASK as i64)),
            _mm256_set1_epi64x(LN_SQRT2_HALF_BITS as i64),
        );
        let vf = _mm256_castsi256_pd(v_f_bits);

        let v_one = _mm256_set1_pd(1.0);
        let v_two = _mm256_set1_pd(2.0);
        let v_half = _mm256_set1_pd(0.5);

        let vd = _mm256_sub_pd(vf, v_one);
        let vs = _mm256_div_pd(vd, _mm256_add_pd(v_two, vd));
        let vz = _mm256_mul_pd(vs, vs);
        let vw = _mm256_mul_pd(vz, vz);
        let v_hfsq = _mm256_mul_pd(v_half, _mm256_mul_pd(vd, vd));

        let mut p_odd = _mm256_set1_pd(LN_L9);
        p_odd = _mm256_fmadd_pd(p_odd, vw, _mm256_set1_pd(LN_L7));
        p_odd = _mm256_fmadd_pd(p_odd, vw, _mm256_set1_pd(LN_L5));
        p_odd = _mm256_fmadd_pd(p_odd, vw, _mm256_set1_pd(LN_L3));
        p_odd = _mm256_fmadd_pd(p_odd, vw, _mm256_set1_pd(LN_L1));

        let mut p_even = _mm256_set1_pd(LN_L10);
        p_even = _mm256_fmadd_pd(p_even, vw, _mm256_set1_pd(LN_L8));
        p_even = _mm256_fmadd_pd(p_even, vw, _mm256_set1_pd(LN_L6));
        p_even = _mm256_fmadd_pd(p_even, vw, _mm256_set1_pd(LN_L4));
        p_even = _mm256_fmadd_pd(p_even, vw, _mm256_set1_pd(LN_L2));

        let v_r_poly = _mm256_fmadd_pd(vz, p_odd, _mm256_mul_pd(vw, p_even));
        let v_t_poly = _mm256_fmadd_pd(
            vs,
            _mm256_add_pd(v_hfsq, v_r_poly),
            _mm256_mul_pd(v_md, _mm256_set1_pd(LN2_SPLIT_LO)),
        );
        let v_p_hi = _mm256_mul_pd(v_md, _mm256_set1_pd(LN2_SPLIT_HI));

        let vs1 = _mm256_sub_pd(vd, v_hfsq);
        let ve1 = _mm256_sub_pd(_mm256_sub_pd(vd, vs1), v_hfsq);
        let vs2 = _mm256_add_pd(v_p_hi, vs1);
        let ve2 = _mm256_sub_pd(vs1, _mm256_sub_pd(vs2, v_p_hi));
        _mm256_add_pd(vs2, _mm256_add_pd(_mm256_add_pd(ve1, ve2), v_t_poly))
    }

    #[inline]
    #[target_feature(enable = "avx2,fma")]
    fn ln_1p_pd_avx2_in_domain(vx: __m256d) -> __m256d {
        let v_one = _mm256_set1_pd(1.0);
        let v_two = _mm256_set1_pd(2.0);
        let v_half = _mm256_set1_pd(0.5);
        let v_zero = _mm256_set1_pd(0.0);
        let v_sign = _mm256_set1_pd(f64::from_bits(SIGN_MASK_U64));

        let v_u_val = _mm256_add_pd(v_one, vx);
        let v_abs_x = _mm256_andnot_pd(v_sign, vx);
        let v_c_small = _mm256_sub_pd(vx, _mm256_sub_pd(v_u_val, v_one));
        let v_c_large = _mm256_sub_pd(v_one, _mm256_sub_pd(v_u_val, vx));
        let mask_small = _mm256_cmp_pd::<_CMP_LT_OQ>(v_abs_x, v_one);
        let vc = _mm256_blendv_pd(v_c_large, v_c_small, mask_small);

        let vu = _mm256_castpd_si256(v_u_val);
        let v_u_adj = _mm256_add_epi64(vu, _mm256_set1_epi64x(LN_MANT_OFFSET as i64));
        let v_m_bits = _mm256_add_epi64(
            _mm256_srli_epi64::<52>(v_u_adj),
            _mm256_set1_epi64x(LN_MBIAS_NORM as i64),
        );
        let v_md = _mm256_sub_pd(_mm256_castsi256_pd(v_m_bits), _mm256_set1_pd(MAGIC_ROUND));
        let v_f_bits = _mm256_add_epi64(
            _mm256_and_si256(v_u_adj, _mm256_set1_epi64x(LN_MANT_MASK as i64)),
            _mm256_set1_epi64x(LN_SQRT2_HALF_BITS as i64),
        );
        let vf = _mm256_castsi256_pd(v_f_bits);

        let mask_m0 = _mm256_cmp_pd::<_CMP_EQ_OQ>(v_md, v_zero);
        let vd = _mm256_blendv_pd(_mm256_sub_pd(vf, v_one), vx, mask_m0);
        let v_c_over_u = _mm256_blendv_pd(_mm256_div_pd(vc, v_u_val), v_zero, mask_m0);

        let vs = _mm256_div_pd(vd, _mm256_add_pd(v_two, vd));
        let vz = _mm256_mul_pd(vs, vs);
        let vw = _mm256_mul_pd(vz, vz);
        let v_hfsq = _mm256_mul_pd(v_half, _mm256_mul_pd(vd, vd));

        let mut p_odd = _mm256_set1_pd(LN_L9);
        p_odd = _mm256_fmadd_pd(p_odd, vw, _mm256_set1_pd(LN_L7));
        p_odd = _mm256_fmadd_pd(p_odd, vw, _mm256_set1_pd(LN_L5));
        p_odd = _mm256_fmadd_pd(p_odd, vw, _mm256_set1_pd(LN_L3));
        p_odd = _mm256_fmadd_pd(p_odd, vw, _mm256_set1_pd(LN_L1));

        let mut p_even = _mm256_set1_pd(LN_L10);
        p_even = _mm256_fmadd_pd(p_even, vw, _mm256_set1_pd(LN_L8));
        p_even = _mm256_fmadd_pd(p_even, vw, _mm256_set1_pd(LN_L6));
        p_even = _mm256_fmadd_pd(p_even, vw, _mm256_set1_pd(LN_L4));
        p_even = _mm256_fmadd_pd(p_even, vw, _mm256_set1_pd(LN_L2));

        let v_r_poly = _mm256_fmadd_pd(vz, p_odd, _mm256_mul_pd(vw, p_even));
        let v_t_poly = _mm256_add_pd(
            _mm256_fmadd_pd(
                vs,
                _mm256_add_pd(v_hfsq, v_r_poly),
                _mm256_mul_pd(v_md, _mm256_set1_pd(LN2_SPLIT_LO)),
            ),
            v_c_over_u,
        );
        let v_p_hi = _mm256_mul_pd(v_md, _mm256_set1_pd(LN2_SPLIT_HI));

        let vs1 = _mm256_sub_pd(vd, v_hfsq);
        let ve1 = _mm256_sub_pd(_mm256_sub_pd(vd, vs1), v_hfsq);
        let vs2 = _mm256_add_pd(v_p_hi, vs1);
        let ve2 = _mm256_sub_pd(vs1, _mm256_sub_pd(vs2, v_p_hi));
        _mm256_add_pd(vs2, _mm256_add_pd(_mm256_add_pd(ve1, ve2), v_t_poly))
    }

    // ------------------------------------------------------------------------
    // AVX2 + FMA Slice Batch Kernels
    // ------------------------------------------------------------------------

    #[target_feature(enable = "avx2,fma")]
    pub(super) fn exp_f64_into_avx2_fma(src: &[f64], dst: &mut [f64]) {
        let (src_chunks, src_tail) = src.as_chunks::<4>();
        let (dst_chunks, dst_tail) = dst.as_chunks_mut::<4>();
        for (sc, dc) in src_chunks.iter().zip(dst_chunks.iter_mut()) {
            let vx = load_f64x4(sc);
            store_f64x4(dc, exp_pd_avx2(vx));
        }
        for (&x, d) in src_tail.iter().zip(dst_tail.iter_mut()) {
            *d = exp_f64(x);
        }
    }

    #[target_feature(enable = "avx2,fma")]
    pub(super) fn ln_f64_into_avx2_fma(src: &[f64], dst: &mut [f64]) {
        let v_min = _mm256_set1_epi64x(LN_MIN_NORMAL_BITS as i64);
        let v_sign64 = _mm256_set1_epi64x(SIGN_MASK_U64 as i64);
        let v_span_signed = _mm256_set1_epi64x((LN_NORMAL_SPAN_BITS ^ SIGN_MASK_U64) as i64);

        let (src_chunks, src_tail) = src.as_chunks::<4>();
        let (dst_chunks, dst_tail) = dst.as_chunks_mut::<4>();
        for (sc, dc) in src_chunks.iter().zip(dst_chunks.iter_mut()) {
            let vx = load_f64x4(sc);
            let vu = _mm256_castpd_si256(vx);
            let vd_signed = _mm256_xor_si256(_mm256_sub_epi64(vu, v_min), v_sign64);
            let ok = _mm256_cmpgt_epi64(v_span_signed, vd_signed);
            if _mm256_movemask_pd(_mm256_castsi256_pd(ok)) == 0xF {
                store_f64x4(dc, ln_pd_avx2_normal(vx));
            } else {
                for i in 0..4 {
                    dc[i] = ln_f64(sc[i]);
                }
            }
        }
        for (&x, d) in src_tail.iter().zip(dst_tail.iter_mut()) {
            *d = ln_f64(x);
        }
    }

    #[target_feature(enable = "avx2,fma")]
    pub(super) fn ln_1p_f64_into_avx2_fma(src: &[f64], dst: &mut [f64]) {
        let v_neg_one = _mm256_set1_pd(-1.0);
        let v_pos_inf = _mm256_set1_pd(f64::INFINITY);
        let v_sign64 = _mm256_set1_epi64x(SIGN_MASK_U64 as i64);

        let (src_chunks, src_tail) = src.as_chunks::<4>();
        let (dst_chunks, dst_tail) = dst.as_chunks_mut::<4>();
        for (sc, dc) in src_chunks.iter().zip(dst_chunks.iter_mut()) {
            let vx = load_f64x4(sc);
            let gt_m1 = _mm256_cmp_pd::<_CMP_GT_OQ>(vx, v_neg_one);
            let lt_inf = _mm256_cmp_pd::<_CMP_LT_OQ>(vx, v_pos_inf);
            let is_neg0 =
                _mm256_castsi256_pd(_mm256_cmpeq_epi64(_mm256_castpd_si256(vx), v_sign64));
            let in_domain = _mm256_andnot_pd(is_neg0, _mm256_and_pd(gt_m1, lt_inf));
            if _mm256_movemask_pd(in_domain) == 0xF {
                store_f64x4(dc, ln_1p_pd_avx2_in_domain(vx));
            } else {
                for i in 0..4 {
                    dc[i] = ln_1p_f64(sc[i]);
                }
            }
        }
        for (&x, d) in src_tail.iter().zip(dst_tail.iter_mut()) {
            *d = ln_1p_f64(x);
        }
    }

    #[target_feature(enable = "avx2,fma")]
    pub(super) fn exp_clamped_scaled_f64_into_avx2_fma(
        src: &[f64],
        lo: f64,
        hi: f64,
        scale: f64,
        dst: &mut [f64],
    ) {
        let v_lo = _mm256_set1_pd(lo);
        let v_hi = _mm256_set1_pd(hi);
        let v_scale = _mm256_set1_pd(scale);
        let (src_chunks, src_tail) = src.as_chunks::<4>();
        let (dst_chunks, dst_tail) = dst.as_chunks_mut::<4>();
        for (sc, dc) in src_chunks.iter().zip(dst_chunks.iter_mut()) {
            let vx = load_f64x4(sc);
            let vc1 = _mm256_max_pd(v_lo, vx);
            let v_clamped = _mm256_min_pd(v_hi, vc1);
            let v_scaled = _mm256_mul_pd(v_scale, v_clamped);
            store_f64x4(dc, exp_pd_avx2(v_scaled));
        }
        for (&x, d) in src_tail.iter().zip(dst_tail.iter_mut()) {
            *d = exp_clamped_scaled_scalar_one(x, lo, hi, scale);
        }
    }

    #[target_feature(enable = "avx2,fma")]
    pub(super) fn sigmoid_pair_f64_into_avx2_fma(
        raw_scores: &[f64],
        out_p: &mut [f64],
        out_q: &mut [f64],
    ) {
        let v_sign = _mm256_set1_pd(f64::from_bits(SIGN_MASK_U64));
        let v_one = _mm256_set1_pd(1.0);
        let v_zero = _mm256_set1_pd(0.0);

        let (src_chunks, src_tail) = raw_scores.as_chunks::<4>();
        let (p_chunks, p_tail) = out_p.as_chunks_mut::<4>();
        let (q_chunks, q_tail) = out_q.as_chunks_mut::<4>();
        for ((sc, pc), qc) in src_chunks
            .iter()
            .zip(p_chunks.iter_mut())
            .zip(q_chunks.iter_mut())
        {
            let vx = load_f64x4(sc);
            let v_neg_abs = _mm256_or_pd(vx, v_sign);
            let ve = exp_pd_avx2(v_neg_abs);
            let v_denom = _mm256_add_pd(v_one, ve);
            let v_maj = _mm256_div_pd(v_one, v_denom);
            let v_min = _mm256_div_pd(ve, v_denom);
            let is_neg = _mm256_cmp_pd::<_CMP_LT_OQ>(vx, v_zero);
            let mut vp = _mm256_blendv_pd(v_maj, v_min, is_neg);
            let mut vq = _mm256_blendv_pd(v_min, v_maj, is_neg);
            let nan_mask = _mm256_cmp_pd::<_CMP_UNORD_Q>(vx, vx);
            if _mm256_movemask_pd(nan_mask) != 0 {
                let v_qnan = _mm256_set1_pd(QNAN_F64);
                vp = _mm256_blendv_pd(vp, v_qnan, nan_mask);
                vq = _mm256_blendv_pd(vq, v_qnan, nan_mask);
            }
            store_f64x4(pc, vp);
            store_f64x4(qc, vq);
        }
        for ((&x, p), q) in src_tail
            .iter()
            .zip(p_tail.iter_mut())
            .zip(q_tail.iter_mut())
        {
            let (pv, qv) = sigmoid_pair_scalar_one(x);
            *p = pv;
            *q = qv;
        }
    }

    #[target_feature(enable = "avx2,fma")]
    pub(super) fn exp_shifted_f64_into_avx2_fma(src: &[f64], shift: f64, dst: &mut [f64]) {
        let v_shift = _mm256_set1_pd(shift);
        let (src_chunks, src_tail) = src.as_chunks::<4>();
        let (dst_chunks, dst_tail) = dst.as_chunks_mut::<4>();
        for (sc, dc) in src_chunks.iter().zip(dst_chunks.iter_mut()) {
            let vx = load_f64x4(sc);
            let v_diff = _mm256_sub_pd(vx, v_shift);
            store_f64x4(dc, exp_pd_avx2(v_diff));
        }
        for (&x, d) in src_tail.iter().zip(dst_tail.iter_mut()) {
            *d = exp_f64(x - shift);
        }
    }

    // ------------------------------------------------------------------------
    // AVX-512 (F + DQ + VL) Register Evaluators (8x f64)
    // ------------------------------------------------------------------------

    #[inline]
    #[target_feature(enable = "avx512f,avx512dq,avx512vl")]
    fn max_pd_512(bound: __m512d, vx: __m512d) -> __m512d {
        #[cfg(not(miri))]
        {
            _mm512_max_pd(bound, vx)
        }
        #[cfg(miri)]
        {
            // Miri does not yet implement `llvm.x86.avx512.max.pd.512`; split into two exact
            // 256-bit AVX2 `vmaxpd` halves (bit-identical semantics, zero memory ops).
            let lo = _mm256_max_pd(_mm512_castpd512_pd256(bound), _mm512_castpd512_pd256(vx));
            let hi = _mm256_max_pd(
                _mm512_extractf64x4_pd::<1>(bound),
                _mm512_extractf64x4_pd::<1>(vx),
            );
            _mm512_insertf64x4::<1>(_mm512_castpd256_pd512(lo), hi)
        }
    }

    #[inline]
    #[target_feature(enable = "avx512f,avx512dq,avx512vl")]
    fn min_pd_512(bound: __m512d, vx: __m512d) -> __m512d {
        #[cfg(not(miri))]
        {
            _mm512_min_pd(bound, vx)
        }
        #[cfg(miri)]
        {
            // Miri does not yet implement `llvm.x86.avx512.min.pd.512`; split into two exact
            // 256-bit AVX2 `vminpd` halves (bit-identical semantics, zero memory ops).
            let lo = _mm256_min_pd(_mm512_castpd512_pd256(bound), _mm512_castpd512_pd256(vx));
            let hi = _mm256_min_pd(
                _mm512_extractf64x4_pd::<1>(bound),
                _mm512_extractf64x4_pd::<1>(vx),
            );
            _mm512_insertf64x4::<1>(_mm512_castpd256_pd512(lo), hi)
        }
    }

    #[inline]
    #[target_feature(enable = "avx512f,avx512dq,avx512vl")]
    fn cmp_pd_mask_512<const IMM8: i32>(a: __m512d, b: __m512d) -> __mmask8 {
        #[cfg(not(miri))]
        {
            _mm512_cmp_pd_mask::<IMM8>(a, b)
        }
        #[cfg(miri)]
        {
            // Miri does not yet implement `llvm.x86.avx512.mask.cmp.pd.512`; split into two exact
            // 256-bit AVX2 `vcmppd` + `vmovmskpd` halves (bit-identical semantics).
            let lo = _mm256_movemask_pd(_mm256_cmp_pd::<IMM8>(
                _mm512_castpd512_pd256(a),
                _mm512_castpd512_pd256(b),
            )) as u8;
            let hi = _mm256_movemask_pd(_mm256_cmp_pd::<IMM8>(
                _mm512_extractf64x4_pd::<1>(a),
                _mm512_extractf64x4_pd::<1>(b),
            )) as u8;
            lo | (hi << 4)
        }
    }

    #[inline]
    #[target_feature(enable = "avx512f,avx512dq,avx512vl")]
    fn exp_pd_avx512(vx: __m512d) -> __m512d {
        let v_min = _mm512_set1_pd(EXP_MIN_CLAMP);
        let v_max = _mm512_set1_pd(EXP_MAX_CLAMP);
        let v_inv_ln2 = _mm512_set1_pd(INV_LN2);
        let v_magic = _mm512_set1_pd(MAGIC_ROUND);
        let v_sign = _mm512_set1_pd(f64::from_bits(SIGN_MASK_U64));
        let v_ln2_hi = _mm512_set1_pd(LN2_HI);
        let v_ln2_lo = _mm512_set1_pd(LN2_LO);
        let v_one = _mm512_set1_pd(1.0);
        let v_bias = _mm512_set1_epi64(BIAS_M2046 as i64);

        let vx1 = max_pd_512(v_min, vx);
        let vxc = min_pd_512(v_max, vx1);

        let v_kd_biased = _mm512_fmadd_pd(vxc, v_inv_ln2, v_magic);
        let v_kd = _mm512_sub_pd(v_kd_biased, v_magic);
        let v_neg_kd = _mm512_xor_pd(v_kd, v_sign);

        let vt = _mm512_fmadd_pd(v_neg_kd, v_ln2_hi, vxc);
        let v_hi = _mm512_fmadd_pd(v_neg_kd, v_ln2_lo, vt);
        let v_lo = _mm512_fmadd_pd(v_neg_kd, v_ln2_lo, _mm512_sub_pd(vt, v_hi));

        let v_hi2 = _mm512_mul_pd(v_hi, v_hi);
        let mut p_even = _mm512_set1_pd(EXP_C12);
        p_even = _mm512_fmadd_pd(p_even, v_hi2, _mm512_set1_pd(EXP_C10));
        p_even = _mm512_fmadd_pd(p_even, v_hi2, _mm512_set1_pd(EXP_C8));
        p_even = _mm512_fmadd_pd(p_even, v_hi2, _mm512_set1_pd(EXP_C6));
        p_even = _mm512_fmadd_pd(p_even, v_hi2, _mm512_set1_pd(EXP_C4));
        p_even = _mm512_fmadd_pd(p_even, v_hi2, _mm512_set1_pd(EXP_C2));

        let mut p_odd = _mm512_set1_pd(EXP_C13);
        p_odd = _mm512_fmadd_pd(p_odd, v_hi2, _mm512_set1_pd(EXP_C11));
        p_odd = _mm512_fmadd_pd(p_odd, v_hi2, _mm512_set1_pd(EXP_C9));
        p_odd = _mm512_fmadd_pd(p_odd, v_hi2, _mm512_set1_pd(EXP_C7));
        p_odd = _mm512_fmadd_pd(p_odd, v_hi2, _mm512_set1_pd(EXP_C5));
        p_odd = _mm512_fmadd_pd(p_odd, v_hi2, _mm512_set1_pd(EXP_C3));

        let vp = _mm512_fmadd_pd(v_hi, p_odd, p_even);
        let v_corr = _mm512_fmadd_pd(v_lo, v_hi, v_lo);
        let v_tail = _mm512_fmadd_pd(v_hi2, vp, v_corr);

        let vs = _mm512_add_pd(v_one, v_hi);
        let ve = _mm512_sub_pd(v_hi, _mm512_sub_pd(vs, v_one));
        let v_exp_r = _mm512_add_pd(vs, _mm512_add_pd(ve, v_tail));

        let vu = _mm512_sub_epi64(_mm512_castpd_si512(v_kd_biased), v_bias);
        let v_eb1 = _mm512_srli_epi64::<1>(vu);
        let v_eb2 = _mm512_sub_epi64(vu, v_eb1);
        let v_scale1 = _mm512_castsi512_pd(_mm512_slli_epi64::<52>(v_eb1));
        let v_scale2 = _mm512_castsi512_pd(_mm512_slli_epi64::<52>(v_eb2));
        let mut v_y = _mm512_mul_pd(_mm512_mul_pd(v_exp_r, v_scale1), v_scale2);

        let nan_mask = cmp_pd_mask_512::<_CMP_UNORD_Q>(vx, vx);
        if nan_mask != 0 {
            v_y = _mm512_mask_blend_pd(nan_mask, v_y, _mm512_set1_pd(QNAN_F64));
        }
        v_y
    }

    #[inline]
    #[target_feature(enable = "avx512f,avx512dq,avx512vl")]
    fn ln_pd_avx512_normal(vx: __m512d) -> __m512d {
        let vu = _mm512_castpd_si512(vx);
        let v_u_adj = _mm512_add_epi64(vu, _mm512_set1_epi64(LN_MANT_OFFSET as i64));
        let v_m_bits = _mm512_add_epi64(
            _mm512_srli_epi64::<52>(v_u_adj),
            _mm512_set1_epi64(LN_MBIAS_NORM as i64),
        );
        let v_md = _mm512_sub_pd(_mm512_castsi512_pd(v_m_bits), _mm512_set1_pd(MAGIC_ROUND));
        let v_f_bits = _mm512_add_epi64(
            _mm512_and_si512(v_u_adj, _mm512_set1_epi64(LN_MANT_MASK as i64)),
            _mm512_set1_epi64(LN_SQRT2_HALF_BITS as i64),
        );
        let vf = _mm512_castsi512_pd(v_f_bits);

        let v_one = _mm512_set1_pd(1.0);
        let v_two = _mm512_set1_pd(2.0);
        let v_half = _mm512_set1_pd(0.5);

        let vd = _mm512_sub_pd(vf, v_one);
        let vs = _mm512_div_pd(vd, _mm512_add_pd(v_two, vd));
        let vz = _mm512_mul_pd(vs, vs);
        let vw = _mm512_mul_pd(vz, vz);
        let v_hfsq = _mm512_mul_pd(v_half, _mm512_mul_pd(vd, vd));

        let mut p_odd = _mm512_set1_pd(LN_L9);
        p_odd = _mm512_fmadd_pd(p_odd, vw, _mm512_set1_pd(LN_L7));
        p_odd = _mm512_fmadd_pd(p_odd, vw, _mm512_set1_pd(LN_L5));
        p_odd = _mm512_fmadd_pd(p_odd, vw, _mm512_set1_pd(LN_L3));
        p_odd = _mm512_fmadd_pd(p_odd, vw, _mm512_set1_pd(LN_L1));

        let mut p_even = _mm512_set1_pd(LN_L10);
        p_even = _mm512_fmadd_pd(p_even, vw, _mm512_set1_pd(LN_L8));
        p_even = _mm512_fmadd_pd(p_even, vw, _mm512_set1_pd(LN_L6));
        p_even = _mm512_fmadd_pd(p_even, vw, _mm512_set1_pd(LN_L4));
        p_even = _mm512_fmadd_pd(p_even, vw, _mm512_set1_pd(LN_L2));

        let v_r_poly = _mm512_fmadd_pd(vz, p_odd, _mm512_mul_pd(vw, p_even));
        let v_t_poly = _mm512_fmadd_pd(
            vs,
            _mm512_add_pd(v_hfsq, v_r_poly),
            _mm512_mul_pd(v_md, _mm512_set1_pd(LN2_SPLIT_LO)),
        );
        let v_p_hi = _mm512_mul_pd(v_md, _mm512_set1_pd(LN2_SPLIT_HI));

        let vs1 = _mm512_sub_pd(vd, v_hfsq);
        let ve1 = _mm512_sub_pd(_mm512_sub_pd(vd, vs1), v_hfsq);
        let vs2 = _mm512_add_pd(v_p_hi, vs1);
        let ve2 = _mm512_sub_pd(vs1, _mm512_sub_pd(vs2, v_p_hi));
        _mm512_add_pd(vs2, _mm512_add_pd(_mm512_add_pd(ve1, ve2), v_t_poly))
    }

    #[inline]
    #[target_feature(enable = "avx512f,avx512dq,avx512vl")]
    fn ln_1p_pd_avx512_in_domain(vx: __m512d) -> __m512d {
        let v_one = _mm512_set1_pd(1.0);
        let v_two = _mm512_set1_pd(2.0);
        let v_half = _mm512_set1_pd(0.5);
        let v_zero = _mm512_set1_pd(0.0);
        let v_sign = _mm512_set1_pd(f64::from_bits(SIGN_MASK_U64));

        let v_u_val = _mm512_add_pd(v_one, vx);
        let v_abs_x = _mm512_andnot_pd(v_sign, vx);
        let v_c_small = _mm512_sub_pd(vx, _mm512_sub_pd(v_u_val, v_one));
        let v_c_large = _mm512_sub_pd(v_one, _mm512_sub_pd(v_u_val, vx));
        let mask_small = cmp_pd_mask_512::<_CMP_LT_OQ>(v_abs_x, v_one);
        let vc = _mm512_mask_blend_pd(mask_small, v_c_large, v_c_small);

        let vu = _mm512_castpd_si512(v_u_val);
        let v_u_adj = _mm512_add_epi64(vu, _mm512_set1_epi64(LN_MANT_OFFSET as i64));
        let v_m_bits = _mm512_add_epi64(
            _mm512_srli_epi64::<52>(v_u_adj),
            _mm512_set1_epi64(LN_MBIAS_NORM as i64),
        );
        let v_md = _mm512_sub_pd(_mm512_castsi512_pd(v_m_bits), _mm512_set1_pd(MAGIC_ROUND));
        let v_f_bits = _mm512_add_epi64(
            _mm512_and_si512(v_u_adj, _mm512_set1_epi64(LN_MANT_MASK as i64)),
            _mm512_set1_epi64(LN_SQRT2_HALF_BITS as i64),
        );
        let vf = _mm512_castsi512_pd(v_f_bits);

        let mask_m0 = cmp_pd_mask_512::<_CMP_EQ_OQ>(v_md, v_zero);
        let vd = _mm512_mask_blend_pd(mask_m0, _mm512_sub_pd(vf, v_one), vx);
        let v_c_over_u = _mm512_mask_blend_pd(mask_m0, _mm512_div_pd(vc, v_u_val), v_zero);

        let vs = _mm512_div_pd(vd, _mm512_add_pd(v_two, vd));
        let vz = _mm512_mul_pd(vs, vs);
        let vw = _mm512_mul_pd(vz, vz);
        let v_hfsq = _mm512_mul_pd(v_half, _mm512_mul_pd(vd, vd));

        let mut p_odd = _mm512_set1_pd(LN_L9);
        p_odd = _mm512_fmadd_pd(p_odd, vw, _mm512_set1_pd(LN_L7));
        p_odd = _mm512_fmadd_pd(p_odd, vw, _mm512_set1_pd(LN_L5));
        p_odd = _mm512_fmadd_pd(p_odd, vw, _mm512_set1_pd(LN_L3));
        p_odd = _mm512_fmadd_pd(p_odd, vw, _mm512_set1_pd(LN_L1));

        let mut p_even = _mm512_set1_pd(LN_L10);
        p_even = _mm512_fmadd_pd(p_even, vw, _mm512_set1_pd(LN_L8));
        p_even = _mm512_fmadd_pd(p_even, vw, _mm512_set1_pd(LN_L6));
        p_even = _mm512_fmadd_pd(p_even, vw, _mm512_set1_pd(LN_L4));
        p_even = _mm512_fmadd_pd(p_even, vw, _mm512_set1_pd(LN_L2));

        let v_r_poly = _mm512_fmadd_pd(vz, p_odd, _mm512_mul_pd(vw, p_even));
        let v_t_poly = _mm512_add_pd(
            _mm512_fmadd_pd(
                vs,
                _mm512_add_pd(v_hfsq, v_r_poly),
                _mm512_mul_pd(v_md, _mm512_set1_pd(LN2_SPLIT_LO)),
            ),
            v_c_over_u,
        );
        let v_p_hi = _mm512_mul_pd(v_md, _mm512_set1_pd(LN2_SPLIT_HI));

        let vs1 = _mm512_sub_pd(vd, v_hfsq);
        let ve1 = _mm512_sub_pd(_mm512_sub_pd(vd, vs1), v_hfsq);
        let vs2 = _mm512_add_pd(v_p_hi, vs1);
        let ve2 = _mm512_sub_pd(vs1, _mm512_sub_pd(vs2, v_p_hi));
        _mm512_add_pd(vs2, _mm512_add_pd(_mm512_add_pd(ve1, ve2), v_t_poly))
    }

    // ------------------------------------------------------------------------
    // AVX-512 Slice Batch Kernels (8-wide + Masked Tail)
    // ------------------------------------------------------------------------

    #[target_feature(enable = "avx512f,avx512dq,avx512vl")]
    pub(super) fn exp_f64_into_avx512(src: &[f64], dst: &mut [f64]) {
        let (src_chunks, src_tail) = src.as_chunks::<8>();
        let (dst_chunks, dst_tail) = dst.as_chunks_mut::<8>();
        for (sc, dc) in src_chunks.iter().zip(dst_chunks.iter_mut()) {
            let vx = load_f64x8(sc);
            store_f64x8(dc, exp_pd_avx512(vx));
        }
        let rem = src_tail.len();
        if rem > 0 {
            let k_tail = ((1u16 << rem) - 1) as __mmask8;
            let vx = maskz_load_f64_tail(src_tail, k_tail);
            store_f64_tail_avx512(dst_tail, exp_pd_avx512(vx));
        }
    }

    #[target_feature(enable = "avx512f,avx512dq,avx512vl")]
    pub(super) fn ln_f64_into_avx512(src: &[f64], dst: &mut [f64]) {
        let v_min = _mm512_set1_epi64(LN_MIN_NORMAL_BITS as i64);
        let v_span = _mm512_set1_epi64(LN_NORMAL_SPAN_BITS as i64);

        let (src_chunks, src_tail) = src.as_chunks::<8>();
        let (dst_chunks, dst_tail) = dst.as_chunks_mut::<8>();
        for (sc, dc) in src_chunks.iter().zip(dst_chunks.iter_mut()) {
            let vx = load_f64x8(sc);
            let vu = _mm512_castpd_si512(vx);
            let ok_mask = _mm512_cmplt_epu64_mask(_mm512_sub_epi64(vu, v_min), v_span);
            if ok_mask == 0xFF {
                store_f64x8(dc, ln_pd_avx512_normal(vx));
            } else {
                for i in 0..8 {
                    dc[i] = ln_f64(sc[i]);
                }
            }
        }
        let rem = src_tail.len();
        if rem > 0 {
            let k_tail = ((1u16 << rem) - 1) as __mmask8;
            let vx = maskz_load_f64_tail(src_tail, k_tail);
            let vu = _mm512_castpd_si512(vx);
            let ok_mask = _mm512_cmplt_epu64_mask(_mm512_sub_epi64(vu, v_min), v_span);
            if (ok_mask & k_tail) == k_tail {
                store_f64_tail_avx512(dst_tail, ln_pd_avx512_normal(vx));
            } else {
                for i in 0..rem {
                    dst_tail[i] = ln_f64(src_tail[i]);
                }
            }
        }
    }

    #[target_feature(enable = "avx512f,avx512dq,avx512vl")]
    pub(super) fn ln_1p_f64_into_avx512(src: &[f64], dst: &mut [f64]) {
        let v_neg_one = _mm512_set1_pd(-1.0);
        let v_pos_inf = _mm512_set1_pd(f64::INFINITY);
        let v_sign64 = _mm512_set1_epi64(SIGN_MASK_U64 as i64);

        let (src_chunks, src_tail) = src.as_chunks::<8>();
        let (dst_chunks, dst_tail) = dst.as_chunks_mut::<8>();
        for (sc, dc) in src_chunks.iter().zip(dst_chunks.iter_mut()) {
            let vx = load_f64x8(sc);
            let gt_m1 = cmp_pd_mask_512::<_CMP_GT_OQ>(vx, v_neg_one);
            let lt_inf = cmp_pd_mask_512::<_CMP_LT_OQ>(vx, v_pos_inf);
            let not_neg0 = _mm512_cmpneq_epi64_mask(_mm512_castpd_si512(vx), v_sign64);
            if (gt_m1 & lt_inf & not_neg0) == 0xFF {
                store_f64x8(dc, ln_1p_pd_avx512_in_domain(vx));
            } else {
                for i in 0..8 {
                    dc[i] = ln_1p_f64(sc[i]);
                }
            }
        }
        let rem = src_tail.len();
        if rem > 0 {
            let k_tail = ((1u16 << rem) - 1) as __mmask8;
            let vx = maskz_load_f64_tail(src_tail, k_tail);
            let gt_m1 = cmp_pd_mask_512::<_CMP_GT_OQ>(vx, v_neg_one);
            let lt_inf = cmp_pd_mask_512::<_CMP_LT_OQ>(vx, v_pos_inf);
            let not_neg0 = _mm512_cmpneq_epi64_mask(_mm512_castpd_si512(vx), v_sign64);
            if (gt_m1 & lt_inf & not_neg0 & k_tail) == k_tail {
                store_f64_tail_avx512(dst_tail, ln_1p_pd_avx512_in_domain(vx));
            } else {
                for i in 0..rem {
                    dst_tail[i] = ln_1p_f64(src_tail[i]);
                }
            }
        }
    }

    #[target_feature(enable = "avx512f,avx512dq,avx512vl")]
    pub(super) fn exp_clamped_scaled_f64_into_avx512(
        src: &[f64],
        lo: f64,
        hi: f64,
        scale: f64,
        dst: &mut [f64],
    ) {
        let v_lo = _mm512_set1_pd(lo);
        let v_hi = _mm512_set1_pd(hi);
        let v_scale = _mm512_set1_pd(scale);
        let (src_chunks, src_tail) = src.as_chunks::<8>();
        let (dst_chunks, dst_tail) = dst.as_chunks_mut::<8>();
        for (sc, dc) in src_chunks.iter().zip(dst_chunks.iter_mut()) {
            let vx = load_f64x8(sc);
            let vc1 = max_pd_512(v_lo, vx);
            let v_clamped = min_pd_512(v_hi, vc1);
            let v_scaled = _mm512_mul_pd(v_scale, v_clamped);
            store_f64x8(dc, exp_pd_avx512(v_scaled));
        }
        let rem = src_tail.len();
        if rem > 0 {
            let k_tail = ((1u16 << rem) - 1) as __mmask8;
            let vx = maskz_load_f64_tail(src_tail, k_tail);
            let vc1 = max_pd_512(v_lo, vx);
            let v_clamped = min_pd_512(v_hi, vc1);
            let v_scaled = _mm512_mul_pd(v_scale, v_clamped);
            store_f64_tail_avx512(dst_tail, exp_pd_avx512(v_scaled));
        }
    }

    #[target_feature(enable = "avx512f,avx512dq,avx512vl")]
    pub(super) fn sigmoid_pair_f64_into_avx512(
        raw_scores: &[f64],
        out_p: &mut [f64],
        out_q: &mut [f64],
    ) {
        let v_sign = _mm512_set1_pd(f64::from_bits(SIGN_MASK_U64));
        let v_one = _mm512_set1_pd(1.0);
        let v_zero = _mm512_set1_pd(0.0);

        let (src_chunks, src_tail) = raw_scores.as_chunks::<8>();
        let (p_chunks, p_tail) = out_p.as_chunks_mut::<8>();
        let (q_chunks, q_tail) = out_q.as_chunks_mut::<8>();
        for ((sc, pc), qc) in src_chunks
            .iter()
            .zip(p_chunks.iter_mut())
            .zip(q_chunks.iter_mut())
        {
            let vx = load_f64x8(sc);
            let v_neg_abs = _mm512_or_pd(vx, v_sign);
            let ve = exp_pd_avx512(v_neg_abs);
            let v_denom = _mm512_add_pd(v_one, ve);
            let v_maj = _mm512_div_pd(v_one, v_denom);
            let v_min = _mm512_div_pd(ve, v_denom);
            let is_neg = cmp_pd_mask_512::<_CMP_LT_OQ>(vx, v_zero);
            let mut vp = _mm512_mask_blend_pd(is_neg, v_maj, v_min);
            let mut vq = _mm512_mask_blend_pd(is_neg, v_min, v_maj);
            let nan_mask = cmp_pd_mask_512::<_CMP_UNORD_Q>(vx, vx);
            if nan_mask != 0 {
                let v_qnan = _mm512_set1_pd(QNAN_F64);
                vp = _mm512_mask_blend_pd(nan_mask, vp, v_qnan);
                vq = _mm512_mask_blend_pd(nan_mask, vq, v_qnan);
            }
            store_f64x8(pc, vp);
            store_f64x8(qc, vq);
        }
        let rem = src_tail.len();
        if rem > 0 {
            let k_tail = ((1u16 << rem) - 1) as __mmask8;
            let vx = maskz_load_f64_tail(src_tail, k_tail);
            let v_neg_abs = _mm512_or_pd(vx, v_sign);
            let ve = exp_pd_avx512(v_neg_abs);
            let v_denom = _mm512_add_pd(v_one, ve);
            let v_maj = _mm512_div_pd(v_one, v_denom);
            let v_min = _mm512_div_pd(ve, v_denom);
            let is_neg = cmp_pd_mask_512::<_CMP_LT_OQ>(vx, v_zero);
            let mut vp = _mm512_mask_blend_pd(is_neg, v_maj, v_min);
            let mut vq = _mm512_mask_blend_pd(is_neg, v_min, v_maj);
            let nan_mask = cmp_pd_mask_512::<_CMP_UNORD_Q>(vx, vx) & k_tail;
            if nan_mask != 0 {
                let v_qnan = _mm512_set1_pd(QNAN_F64);
                vp = _mm512_mask_blend_pd(nan_mask, vp, v_qnan);
                vq = _mm512_mask_blend_pd(nan_mask, vq, v_qnan);
            }
            store_f64_tail_avx512(p_tail, vp);
            store_f64_tail_avx512(q_tail, vq);
        }
    }

    #[target_feature(enable = "avx512f,avx512dq,avx512vl")]
    pub(super) fn exp_shifted_f64_into_avx512(src: &[f64], shift: f64, dst: &mut [f64]) {
        let v_shift = _mm512_set1_pd(shift);
        let (src_chunks, src_tail) = src.as_chunks::<8>();
        let (dst_chunks, dst_tail) = dst.as_chunks_mut::<8>();
        for (sc, dc) in src_chunks.iter().zip(dst_chunks.iter_mut()) {
            let vx = load_f64x8(sc);
            let v_diff = _mm512_sub_pd(vx, v_shift);
            store_f64x8(dc, exp_pd_avx512(v_diff));
        }
        let rem = src_tail.len();
        if rem > 0 {
            let k_tail = ((1u16 << rem) - 1) as __mmask8;
            let vx = maskz_load_f64_tail(src_tail, k_tail);
            let v_diff = _mm512_sub_pd(vx, v_shift);
            store_f64_tail_avx512(dst_tail, exp_pd_avx512(v_diff));
        }
    }

    // ------------------------------------------------------------------------
    // Safe Internal Dispatch Wrappers (Runtime Feature Verification Gate)
    // ------------------------------------------------------------------------

    #[inline]
    #[allow(unsafe_code)]
    pub(super) fn call_exp_avx2_fma(src: &[f64], dst: &mut [f64]) {
        debug_assert!(super::is_avx2_fma_available());
        // SAFETY: Runtime support for `avx2+fma` on `x86_64` was verified by `MathBackend::resolve`
        // via `is_x86_feature_detected!` prior to invoking this wrapper.
        unsafe { exp_f64_into_avx2_fma(src, dst) };
    }

    #[inline]
    #[allow(unsafe_code)]
    pub(super) fn call_exp_avx512(src: &[f64], dst: &mut [f64]) {
        debug_assert!(super::is_avx512_available());
        // SAFETY: Runtime support for `avx512f+avx512dq+avx512vl` on `x86_64` was verified by
        // `MathBackend::resolve` via `is_x86_feature_detected!` prior to invoking this wrapper.
        unsafe { exp_f64_into_avx512(src, dst) };
    }

    #[inline]
    #[allow(unsafe_code)]
    pub(super) fn call_ln_avx2_fma(src: &[f64], dst: &mut [f64]) {
        debug_assert!(super::is_avx2_fma_available());
        // SAFETY: Runtime support for `avx2+fma` on `x86_64` was verified by `MathBackend::resolve`
        // via `is_x86_feature_detected!` prior to invoking this wrapper.
        unsafe { ln_f64_into_avx2_fma(src, dst) };
    }

    #[inline]
    #[allow(unsafe_code)]
    pub(super) fn call_ln_avx512(src: &[f64], dst: &mut [f64]) {
        debug_assert!(super::is_avx512_available());
        // SAFETY: Runtime support for `avx512f+avx512dq+avx512vl` on `x86_64` was verified by
        // `MathBackend::resolve` via `is_x86_feature_detected!` prior to invoking this wrapper.
        unsafe { ln_f64_into_avx512(src, dst) };
    }

    #[inline]
    #[allow(unsafe_code)]
    pub(super) fn call_ln_1p_avx2_fma(src: &[f64], dst: &mut [f64]) {
        debug_assert!(super::is_avx2_fma_available());
        // SAFETY: Runtime support for `avx2+fma` on `x86_64` was verified by `MathBackend::resolve`
        // via `is_x86_feature_detected!` prior to invoking this wrapper.
        unsafe { ln_1p_f64_into_avx2_fma(src, dst) };
    }

    #[inline]
    #[allow(unsafe_code)]
    pub(super) fn call_ln_1p_avx512(src: &[f64], dst: &mut [f64]) {
        debug_assert!(super::is_avx512_available());
        // SAFETY: Runtime support for `avx512f+avx512dq+avx512vl` on `x86_64` was verified by
        // `MathBackend::resolve` via `is_x86_feature_detected!` prior to invoking this wrapper.
        unsafe { ln_1p_f64_into_avx512(src, dst) };
    }

    #[inline]
    #[allow(unsafe_code)]
    pub(super) fn call_exp_clamped_scaled_avx2_fma(
        src: &[f64],
        lo: f64,
        hi: f64,
        scale: f64,
        dst: &mut [f64],
    ) {
        debug_assert!(super::is_avx2_fma_available());
        // SAFETY: Runtime support for `avx2+fma` on `x86_64` was verified by `MathBackend::resolve`
        // via `is_x86_feature_detected!` prior to invoking this wrapper.
        unsafe { exp_clamped_scaled_f64_into_avx2_fma(src, lo, hi, scale, dst) };
    }

    #[inline]
    #[allow(unsafe_code)]
    pub(super) fn call_exp_clamped_scaled_avx512(
        src: &[f64],
        lo: f64,
        hi: f64,
        scale: f64,
        dst: &mut [f64],
    ) {
        debug_assert!(super::is_avx512_available());
        // SAFETY: Runtime support for `avx512f+avx512dq+avx512vl` on `x86_64` was verified by
        // `MathBackend::resolve` via `is_x86_feature_detected!` prior to invoking this wrapper.
        unsafe { exp_clamped_scaled_f64_into_avx512(src, lo, hi, scale, dst) };
    }

    #[inline]
    #[allow(unsafe_code)]
    pub(super) fn call_sigmoid_pair_avx2_fma(
        raw_scores: &[f64],
        out_p: &mut [f64],
        out_q: &mut [f64],
    ) {
        debug_assert!(super::is_avx2_fma_available());
        // SAFETY: Runtime support for `avx2+fma` on `x86_64` was verified by `MathBackend::resolve`
        // via `is_x86_feature_detected!` prior to invoking this wrapper.
        unsafe { sigmoid_pair_f64_into_avx2_fma(raw_scores, out_p, out_q) };
    }

    #[inline]
    #[allow(unsafe_code)]
    pub(super) fn call_sigmoid_pair_avx512(
        raw_scores: &[f64],
        out_p: &mut [f64],
        out_q: &mut [f64],
    ) {
        debug_assert!(super::is_avx512_available());
        // SAFETY: Runtime support for `avx512f+avx512dq+avx512vl` on `x86_64` was verified by
        // `MathBackend::resolve` via `is_x86_feature_detected!` prior to invoking this wrapper.
        unsafe { sigmoid_pair_f64_into_avx512(raw_scores, out_p, out_q) };
    }

    #[inline]
    #[allow(unsafe_code)]
    pub(super) fn call_exp_shifted_avx2_fma(src: &[f64], shift: f64, dst: &mut [f64]) {
        debug_assert!(super::is_avx2_fma_available());
        // SAFETY: Runtime support for `avx2+fma` on `x86_64` was verified by `MathBackend::resolve`
        // via `is_x86_feature_detected!` prior to invoking this wrapper.
        unsafe { exp_shifted_f64_into_avx2_fma(src, shift, dst) };
    }

    #[inline]
    #[allow(unsafe_code)]
    pub(super) fn call_exp_shifted_avx512(src: &[f64], shift: f64, dst: &mut [f64]) {
        debug_assert!(super::is_avx512_available());
        // SAFETY: Runtime support for `avx512f+avx512dq+avx512vl` on `x86_64` was verified by
        // `MathBackend::resolve` via `is_x86_feature_detected!` prior to invoking this wrapper.
        unsafe { exp_shifted_f64_into_avx512(src, shift, dst) };
    }
}

// ============================================================================
// Resolved Internal Dispatch Helpers (for zero-overhead tile loops)
// ============================================================================

#[inline]
pub(crate) fn exp_f64_into_resolved(src: &[f64], dst: &mut [f64], resolved: MathBackend) {
    debug_assert_eq!(src.len(), dst.len());
    let n = src.len();
    match resolved {
        MathBackend::Scalar => {
            for (&x, d) in src.iter().zip(dst.iter_mut()) {
                *d = exp_f64(x);
            }
        }
        #[cfg(target_arch = "x86_64")]
        MathBackend::Avx2Fma => {
            if n < 4 {
                for (&x, d) in src.iter().zip(dst.iter_mut()) {
                    *d = exp_f64(x);
                }
            } else {
                simd_x86_math::call_exp_avx2_fma(src, dst);
            }
        }
        #[cfg(target_arch = "x86_64")]
        MathBackend::Avx512 => {
            if n < 4 {
                for (&x, d) in src.iter().zip(dst.iter_mut()) {
                    *d = exp_f64(x);
                }
            } else if n < 8 && is_avx2_fma_available() {
                simd_x86_math::call_exp_avx2_fma(src, dst);
            } else {
                simd_x86_math::call_exp_avx512(src, dst);
            }
        }
        #[cfg(not(target_arch = "x86_64"))]
        MathBackend::Avx2Fma | MathBackend::Avx512 => {
            for (&x, d) in src.iter().zip(dst.iter_mut()) {
                *d = exp_f64(x);
            }
        }
        MathBackend::Auto => unreachable!("backend must be resolved before dispatch"),
    }
}

#[inline]
pub(crate) fn ln_f64_into_resolved(src: &[f64], dst: &mut [f64], resolved: MathBackend) {
    debug_assert_eq!(src.len(), dst.len());
    let n = src.len();
    match resolved {
        MathBackend::Scalar => {
            for (&x, d) in src.iter().zip(dst.iter_mut()) {
                *d = ln_f64(x);
            }
        }
        #[cfg(target_arch = "x86_64")]
        MathBackend::Avx2Fma => {
            if n < 4 {
                for (&x, d) in src.iter().zip(dst.iter_mut()) {
                    *d = ln_f64(x);
                }
            } else {
                simd_x86_math::call_ln_avx2_fma(src, dst);
            }
        }
        #[cfg(target_arch = "x86_64")]
        MathBackend::Avx512 => {
            if n < 4 {
                for (&x, d) in src.iter().zip(dst.iter_mut()) {
                    *d = ln_f64(x);
                }
            } else if n < 8 && is_avx2_fma_available() {
                simd_x86_math::call_ln_avx2_fma(src, dst);
            } else {
                simd_x86_math::call_ln_avx512(src, dst);
            }
        }
        #[cfg(not(target_arch = "x86_64"))]
        MathBackend::Avx2Fma | MathBackend::Avx512 => {
            for (&x, d) in src.iter().zip(dst.iter_mut()) {
                *d = ln_f64(x);
            }
        }
        MathBackend::Auto => unreachable!("backend must be resolved before dispatch"),
    }
}

#[inline]
pub(crate) fn ln_1p_f64_into_resolved(src: &[f64], dst: &mut [f64], resolved: MathBackend) {
    debug_assert_eq!(src.len(), dst.len());
    let n = src.len();
    match resolved {
        MathBackend::Scalar => {
            for (&x, d) in src.iter().zip(dst.iter_mut()) {
                *d = ln_1p_f64(x);
            }
        }
        #[cfg(target_arch = "x86_64")]
        MathBackend::Avx2Fma => {
            if n < 4 {
                for (&x, d) in src.iter().zip(dst.iter_mut()) {
                    *d = ln_1p_f64(x);
                }
            } else {
                simd_x86_math::call_ln_1p_avx2_fma(src, dst);
            }
        }
        #[cfg(target_arch = "x86_64")]
        MathBackend::Avx512 => {
            if n < 4 {
                for (&x, d) in src.iter().zip(dst.iter_mut()) {
                    *d = ln_1p_f64(x);
                }
            } else if n < 8 && is_avx2_fma_available() {
                simd_x86_math::call_ln_1p_avx2_fma(src, dst);
            } else {
                simd_x86_math::call_ln_1p_avx512(src, dst);
            }
        }
        #[cfg(not(target_arch = "x86_64"))]
        MathBackend::Avx2Fma | MathBackend::Avx512 => {
            for (&x, d) in src.iter().zip(dst.iter_mut()) {
                *d = ln_1p_f64(x);
            }
        }
        MathBackend::Auto => unreachable!("backend must be resolved before dispatch"),
    }
}

#[inline]
pub(crate) fn exp_clamped_scaled_f64_into_resolved(
    src: &[f64],
    lo: f64,
    hi: f64,
    scale: f64,
    dst: &mut [f64],
    resolved: MathBackend,
) {
    debug_assert_eq!(src.len(), dst.len());
    debug_assert!(!lo.is_nan() && !hi.is_nan() && lo <= hi);
    let n = src.len();
    match resolved {
        MathBackend::Scalar => {
            for (&x, d) in src.iter().zip(dst.iter_mut()) {
                *d = exp_clamped_scaled_scalar_one(x, lo, hi, scale);
            }
        }
        #[cfg(target_arch = "x86_64")]
        MathBackend::Avx2Fma => {
            if n < 4 {
                for (&x, d) in src.iter().zip(dst.iter_mut()) {
                    *d = exp_clamped_scaled_scalar_one(x, lo, hi, scale);
                }
            } else {
                simd_x86_math::call_exp_clamped_scaled_avx2_fma(src, lo, hi, scale, dst);
            }
        }
        #[cfg(target_arch = "x86_64")]
        MathBackend::Avx512 => {
            if n < 4 {
                for (&x, d) in src.iter().zip(dst.iter_mut()) {
                    *d = exp_clamped_scaled_scalar_one(x, lo, hi, scale);
                }
            } else if n < 8 && is_avx2_fma_available() {
                simd_x86_math::call_exp_clamped_scaled_avx2_fma(src, lo, hi, scale, dst);
            } else {
                simd_x86_math::call_exp_clamped_scaled_avx512(src, lo, hi, scale, dst);
            }
        }
        #[cfg(not(target_arch = "x86_64"))]
        MathBackend::Avx2Fma | MathBackend::Avx512 => {
            for (&x, d) in src.iter().zip(dst.iter_mut()) {
                *d = exp_clamped_scaled_scalar_one(x, lo, hi, scale);
            }
        }
        MathBackend::Auto => unreachable!("backend must be resolved before dispatch"),
    }
}

#[inline]
pub(crate) fn sigmoid_pair_f64_into_resolved(
    raw_scores: &[f64],
    out_p: &mut [f64],
    out_q: &mut [f64],
    resolved: MathBackend,
) {
    debug_assert_eq!(raw_scores.len(), out_p.len());
    debug_assert_eq!(raw_scores.len(), out_q.len());
    let n = raw_scores.len();
    match resolved {
        MathBackend::Scalar => {
            for ((&x, p), q) in raw_scores
                .iter()
                .zip(out_p.iter_mut())
                .zip(out_q.iter_mut())
            {
                let (pv, qv) = sigmoid_pair_scalar_one(x);
                *p = pv;
                *q = qv;
            }
        }
        #[cfg(target_arch = "x86_64")]
        MathBackend::Avx2Fma => {
            if n < 4 {
                for ((&x, p), q) in raw_scores
                    .iter()
                    .zip(out_p.iter_mut())
                    .zip(out_q.iter_mut())
                {
                    let (pv, qv) = sigmoid_pair_scalar_one(x);
                    *p = pv;
                    *q = qv;
                }
            } else {
                simd_x86_math::call_sigmoid_pair_avx2_fma(raw_scores, out_p, out_q);
            }
        }
        #[cfg(target_arch = "x86_64")]
        MathBackend::Avx512 => {
            if n < 4 {
                for ((&x, p), q) in raw_scores
                    .iter()
                    .zip(out_p.iter_mut())
                    .zip(out_q.iter_mut())
                {
                    let (pv, qv) = sigmoid_pair_scalar_one(x);
                    *p = pv;
                    *q = qv;
                }
            } else if n < 8 && is_avx2_fma_available() {
                simd_x86_math::call_sigmoid_pair_avx2_fma(raw_scores, out_p, out_q);
            } else {
                simd_x86_math::call_sigmoid_pair_avx512(raw_scores, out_p, out_q);
            }
        }
        #[cfg(not(target_arch = "x86_64"))]
        MathBackend::Avx2Fma | MathBackend::Avx512 => {
            for ((&x, p), q) in raw_scores
                .iter()
                .zip(out_p.iter_mut())
                .zip(out_q.iter_mut())
            {
                let (pv, qv) = sigmoid_pair_scalar_one(x);
                *p = pv;
                *q = qv;
            }
        }
        MathBackend::Auto => unreachable!("backend must be resolved before dispatch"),
    }
}

#[inline]
pub(crate) fn exp_shifted_f64_into_resolved(
    src: &[f64],
    shift: f64,
    dst: &mut [f64],
    resolved: MathBackend,
) {
    debug_assert_eq!(src.len(), dst.len());
    let n = src.len();
    match resolved {
        MathBackend::Scalar => {
            for (&x, d) in src.iter().zip(dst.iter_mut()) {
                *d = exp_f64(x - shift);
            }
        }
        #[cfg(target_arch = "x86_64")]
        MathBackend::Avx2Fma => {
            if n < 4 {
                for (&x, d) in src.iter().zip(dst.iter_mut()) {
                    *d = exp_f64(x - shift);
                }
            } else {
                simd_x86_math::call_exp_shifted_avx2_fma(src, shift, dst);
            }
        }
        #[cfg(target_arch = "x86_64")]
        MathBackend::Avx512 => {
            if n < 4 {
                for (&x, d) in src.iter().zip(dst.iter_mut()) {
                    *d = exp_f64(x - shift);
                }
            } else if n < 8 && is_avx2_fma_available() {
                simd_x86_math::call_exp_shifted_avx2_fma(src, shift, dst);
            } else {
                simd_x86_math::call_exp_shifted_avx512(src, shift, dst);
            }
        }
        #[cfg(not(target_arch = "x86_64"))]
        MathBackend::Avx2Fma | MathBackend::Avx512 => {
            for (&x, d) in src.iter().zip(dst.iter_mut()) {
                *d = exp_f64(x - shift);
            }
        }
        MathBackend::Auto => unreachable!("backend must be resolved before dispatch"),
    }
}

// ============================================================================
// Public Safe Slice / Tile Batch API
// ============================================================================

/// Computes `dst[i] = exp(src[i])` using the fastest available SIMD backend (`Auto`) with zero
/// heap allocations.
pub fn exp_f64_into(src: &[f64], dst: &mut [f64]) -> Result<()> {
    exp_f64_into_with_backend(src, dst, MathBackend::Auto)
}

/// Computes `dst[i] = exp(src[i])` using an explicit [`MathBackend`] with zero heap allocations.
pub fn exp_f64_into_with_backend(src: &[f64], dst: &mut [f64], backend: MathBackend) -> Result<()> {
    if src.len() != dst.len() {
        return Err(ArborError::ShapeMismatch {
            context: "kernels::math::exp_f64_into",
            expected: src.len(),
            actual: dst.len(),
        });
    }
    let resolved = backend.resolve()?;
    exp_f64_into_resolved(src, dst, resolved);
    Ok(())
}

/// Computes `dst[i] = ln(src[i])` using the fastest available SIMD backend (`Auto`) with zero
/// heap allocations.
pub fn ln_f64_into(src: &[f64], dst: &mut [f64]) -> Result<()> {
    ln_f64_into_with_backend(src, dst, MathBackend::Auto)
}

/// Computes `dst[i] = ln(src[i])` using an explicit [`MathBackend`] with zero heap allocations.
pub fn ln_f64_into_with_backend(src: &[f64], dst: &mut [f64], backend: MathBackend) -> Result<()> {
    if src.len() != dst.len() {
        return Err(ArborError::ShapeMismatch {
            context: "kernels::math::ln_f64_into",
            expected: src.len(),
            actual: dst.len(),
        });
    }
    let resolved = backend.resolve()?;
    ln_f64_into_resolved(src, dst, resolved);
    Ok(())
}

/// Computes `dst[i] = ln(1.0 + src[i])` using the fastest available SIMD backend (`Auto`) with zero
/// heap allocations.
pub fn ln_1p_f64_into(src: &[f64], dst: &mut [f64]) -> Result<()> {
    ln_1p_f64_into_with_backend(src, dst, MathBackend::Auto)
}

/// Computes `dst[i] = ln(1.0 + src[i])` using an explicit [`MathBackend`] with zero heap allocations.
pub fn ln_1p_f64_into_with_backend(
    src: &[f64],
    dst: &mut [f64],
    backend: MathBackend,
) -> Result<()> {
    if src.len() != dst.len() {
        return Err(ArborError::ShapeMismatch {
            context: "kernels::math::ln_1p_f64_into",
            expected: src.len(),
            actual: dst.len(),
        });
    }
    let resolved = backend.resolve()?;
    ln_1p_f64_into_resolved(src, dst, resolved);
    Ok(())
}

/// Computes `dst[i] = exp(scale * clamp(src[i], lo, hi))` in a single streaming pass
/// (covers Poisson `scale=1, [-50,50]`/`[-500,500]`, Gamma `scale=-1, [-50,50]`,
/// Tweedie `scale=(1-p)` & `(2-p), [-50,50]`, NormalNLL `scale=-1, [-15,15]`).
///
/// Rejects `lo > hi` or `NaN` bounds with [`ArborError::InvalidConfig`], and length mismatches
/// with [`ArborError::ShapeMismatch`].
pub fn exp_clamped_scaled_f64_into(
    src: &[f64],
    lo: f64,
    hi: f64,
    scale: f64,
    dst: &mut [f64],
    backend: MathBackend,
) -> Result<()> {
    if lo.is_nan() || hi.is_nan() || lo > hi {
        return Err(ArborError::InvalidConfig {
            field: "bounds",
            reason: format!("invalid clamp bounds [lo={lo}, hi={hi}]: require !NaN and lo <= hi"),
        });
    }
    if src.len() != dst.len() {
        return Err(ArborError::ShapeMismatch {
            context: "kernels::math::exp_clamped_scaled_f64_into",
            expected: src.len(),
            actual: dst.len(),
        });
    }
    let resolved = backend.resolve()?;
    exp_clamped_scaled_f64_into_resolved(src, lo, hi, scale, dst, resolved);
    Ok(())
}

/// Overflow- and cancellation-free branchless `(p, q) = (sigmoid(x), 1 - sigmoid(x))` tile kernel
/// preserving full 53-bit minority-tail precision for arbitrary `|x|` up to `f64::MAX`
/// (covers BinaryLogLoss, MulticlassOva, and LambdaRank pair tiles in 1 `exp` + 2 `div` per element).
pub fn sigmoid_pair_f64_into(
    raw_scores: &[f64],
    out_p: &mut [f64],
    out_q: &mut [f64],
    backend: MathBackend,
) -> Result<()> {
    if raw_scores.len() != out_p.len() {
        return Err(ArborError::ShapeMismatch {
            context: "kernels::math::sigmoid_pair_f64_into(out_p)",
            expected: raw_scores.len(),
            actual: out_p.len(),
        });
    }
    if raw_scores.len() != out_q.len() {
        return Err(ArborError::ShapeMismatch {
            context: "kernels::math::sigmoid_pair_f64_into(out_q)",
            expected: raw_scores.len(),
            actual: out_q.len(),
        });
    }
    let resolved = backend.resolve()?;
    sigmoid_pair_f64_into_resolved(raw_scores, out_p, out_q, resolved);
    Ok(())
}

/// Fused shifted exponential `dst[i] = exp(src[i] - shift)` in a single streaming pass
/// (covers MulticlassSoftmax `K >= 8` and XeNdcg query `e_buf` in one pass).
pub fn exp_shifted_f64_into(
    src: &[f64],
    shift: f64,
    dst: &mut [f64],
    backend: MathBackend,
) -> Result<()> {
    if src.len() != dst.len() {
        return Err(ArborError::ShapeMismatch {
            context: "kernels::math::exp_shifted_f64_into",
            expected: src.len(),
            actual: dst.len(),
        });
    }
    let resolved = backend.resolve()?;
    exp_shifted_f64_into_resolved(src, shift, dst, resolved);
    Ok(())
}

// ============================================================================
// Independent Double-Double Oracle & Adversarial Parity Tests
// ============================================================================

#[cfg(test)]
mod tests {
    use super::*;

    /// Independent 106-bit double-double `(hi, lo)` arithmetic (zero shared helpers with `math.rs`).
    #[derive(Clone, Copy, Debug)]
    struct Dd {
        hi: f64,
        lo: f64,
    }

    impl Dd {
        const ZERO: Self = Self { hi: 0.0, lo: 0.0 };
        const ONE: Self = Self { hi: 1.0, lo: 0.0 };

        #[inline]
        fn from_f64(x: f64) -> Self {
            Self { hi: x, lo: 0.0 }
        }

        #[inline]
        fn two_sum(a: f64, b: f64) -> Self {
            let s = a + b;
            let bb = s - a;
            let err = (a - (s - bb)) + (b - bb);
            Self { hi: s, lo: err }
        }

        #[inline]
        fn quick_two_sum(a: f64, b: f64) -> Self {
            let s = a + b;
            let err = b - (s - a);
            Self { hi: s, lo: err }
        }

        #[inline]
        fn two_prod(a: f64, b: f64) -> Self {
            let p = a * b;
            let err = a.mul_add(b, -p);
            Self { hi: p, lo: err }
        }

        #[inline]
        fn add(self, rhs: Self) -> Self {
            let s = Self::two_sum(self.hi, rhs.hi);
            let t = Self::two_sum(self.lo, rhs.lo);
            let c = Self::quick_two_sum(s.hi, s.lo + t.hi);
            Self::quick_two_sum(c.hi, c.lo + t.lo)
        }

        #[inline]
        fn sub(self, rhs: Self) -> Self {
            self.add(Self {
                hi: -rhs.hi,
                lo: -rhs.lo,
            })
        }

        #[inline]
        fn mul(self, rhs: Self) -> Self {
            let p = Self::two_prod(self.hi, rhs.hi);
            let err = self.hi.mul_add(rhs.lo, self.lo * rhs.hi) + p.lo;
            Self::quick_two_sum(p.hi, err)
        }

        #[inline]
        fn mul_f64(self, rhs: f64) -> Self {
            self.mul(Self::from_f64(rhs))
        }

        #[inline]
        fn div(self, rhs: Self) -> Self {
            let q1 = self.hi / rhs.hi;
            let r1 = self.sub(rhs.mul_f64(q1));
            let q2 = r1.hi / rhs.hi;
            let r2 = r1.sub(rhs.mul_f64(q2));
            let q3 = r2.hi / rhs.hi;
            let s = Self::quick_two_sum(q1, q2);
            s.add(Self::from_f64(q3))
        }

        #[inline]
        fn div_f64(self, rhs: f64) -> Self {
            self.div(Self::from_f64(rhs))
        }

        #[inline]
        fn scale_pow2(self, k: i32) -> Self {
            // Split 2^k into two normal power-of-two factors so extreme exponents stay exact.
            let k1 = k / 2;
            let k2 = k - k1;
            let f1 = f64::from_bits(((k1 + 1023) as u64) << 52);
            let f2 = f64::from_bits(((k2 + 1023) as u64) << 52);
            Self {
                hi: (self.hi * f1) * f2,
                lo: (self.lo * f1) * f2,
            }
        }
    }

    /// Computes `ln(2)` to ~106 bits directly from `2 * sum_{k=0}^{35} 1 / ((2k+1) * 3^(2k+1))`
    /// without sharing any hardcoded `LN2_HI`/`LN2_LO` constant with the implementation.
    fn oracle_dd_ln2() -> Dd {
        let mut sum = Dd::ZERO;
        let inv9 = Dd::ONE.div_f64(9.0);
        let mut pow = Dd::ONE.div_f64(3.0);
        for k in 0..36 {
            let denom = (2 * k + 1) as f64;
            sum = sum.add(pow.div_f64(denom));
            pow = pow.mul(inv9);
        }
        sum.mul_f64(2.0)
    }

    /// Independent double-double `exp(x)` oracle via `exp(x) = 2^k * exp(r/16)^16` with degree-22
    /// Taylor series around 0 (`< 2^-100` relative error, completely independent of Cody-Waite
    /// and `std` libm).
    fn oracle_exp_dd(x: f64) -> Dd {
        let ln2 = oracle_dd_ln2();
        let k = (x / ln2.hi).round() as i32;
        let r = Dd::from_f64(x).sub(ln2.mul_f64(f64::from(k)));
        let u = r.mul_f64(1.0 / 16.0);

        let mut term = Dd::ONE;
        let mut acc = Dd::ONE;
        for n in 1..=22 {
            term = term.mul(u).div_f64(n as f64);
            acc = acc.add(term);
        }
        // Square 4 times: exp(r/16)^16 = exp(r)
        for _ in 0..4 {
            acc = acc.mul(acc);
        }
        acc.scale_pow2(k)
    }

    /// Independent double-double `ln(u)` oracle for positive double-double `u` using range
    /// `[0.75, 1.5]` and degree-57 artanh series (`2 * t * sum_{k=0}^{28} t^(2k)/(2k+1)`).
    fn oracle_ln_from_dd(mut u: Dd) -> Dd {
        let ln2 = oracle_dd_ln2();
        let mut m: i32 = 0;
        while u.hi < 0.75 {
            u = u.mul_f64(2.0);
            m -= 1;
        }
        while u.hi >= 1.5 {
            u = u.mul_f64(0.5);
            m += 1;
        }
        let num = u.sub(Dd::ONE);
        let den = u.add(Dd::ONE);
        let t = num.div(den);
        let t2 = t.mul(t);
        let mut pow = t;
        let mut acc = Dd::ZERO;
        for k in 0..29 {
            let denom = (2 * k + 1) as f64;
            acc = acc.add(pow.div_f64(denom));
            pow = pow.mul(t2);
        }
        let ln_f = acc.mul_f64(2.0);
        ln_f.add(ln2.mul_f64(f64::from(m)))
    }

    fn oracle_ln_dd(x: f64) -> Dd {
        oracle_ln_from_dd(Dd::from_f64(x))
    }

    /// Independent double-double `ln(1 + x)` oracle for `x > -1.0`.
    fn oracle_ln_1p_dd(x: f64) -> Dd {
        if x.abs() <= 0.25 {
            let x_dd = Dd::from_f64(x);
            let t = x_dd.div(Dd::from_f64(2.0).add(x_dd));
            let t2 = t.mul(t);
            let mut pow = t;
            let mut acc = Dd::ZERO;
            for k in 0..29 {
                let denom = (2 * k + 1) as f64;
                acc = acc.add(pow.div_f64(denom));
                pow = pow.mul(t2);
            }
            acc.mul_f64(2.0)
        } else {
            let u = Dd::two_sum(1.0, x);
            oracle_ln_from_dd(u)
        }
    }

    /// Computes exact ULP spacing of `y` (using `f64::from_bits(1)` in the subnormal range).
    fn ulp_of(y: f64) -> f64 {
        let ay = y.abs();
        if ay == 0.0 {
            return f64::from_bits(1);
        }
        if ay < f64::MIN_POSITIVE {
            return f64::from_bits(1);
        }
        let next = ay.next_up();
        if next.is_finite() {
            next - ay
        } else {
            ay - ay.next_down()
        }
    }

    /// Computes `|actual - (exact.hi + exact.lo)| / ulp(exact.hi)` in double-double precision.
    fn ulp_err_dd(actual: f64, exact: Dd) -> f64 {
        if exact.hi == 0.0 && exact.lo == 0.0 {
            return if actual == 0.0 {
                0.0
            } else {
                (actual / f64::from_bits(1)).abs()
            };
        }
        let diff = Dd::from_f64(actual).sub(exact);
        let abs_diff = (diff.hi + diff.lo).abs();
        abs_diff / ulp_of(exact.hi)
    }

    fn available_backends() -> Vec<MathBackend> {
        let mut backends = vec![MathBackend::Scalar];
        if is_avx2_fma_available() {
            backends.push(MathBackend::Avx2Fma);
        }
        if is_avx512_available() {
            backends.push(MathBackend::Avx512);
        }
        backends
    }

    fn build_adversarial_exp_inputs() -> Vec<f64> {
        let mut xs = vec![
            // Scales ±1e-50..±1e13
            -1e13,
            -1e8,
            -1.0,
            -1e-9,
            -1e-50,
            1e-50,
            1e-9,
            1.0,
            1e8,
            1e13,
            // Subnormals, ±0.0, ±inf, NaNs
            f64::from_bits(1),
            -f64::from_bits(1),
            f64::from_bits(0x000F_FFFF_FFFF_FFFF),
            -f64::from_bits(0x000F_FFFF_FFFF_FFFF),
            0.0,
            -0.0,
            f64::INFINITY,
            f64::NEG_INFINITY,
            f64::NAN,
            f64::from_bits(0x7FF0_0000_0000_0001), // sNaN
            f64::from_bits(0xFFF8_1234_5678_9ABC), // negative payload NaN
            // Exact exp boundaries from #16 §3.2
            f64::from_bits(0x4086_2E42_FEFA_39EE),
            f64::from_bits(0x4086_2E42_FEFA_39EF),
            f64::from_bits(0x4086_2E42_FEFA_39F0),
            -708.396_418_532_264_1,
            -708.396_418_532_264_2,
            -745.133_219_101_941_2,
            -745.133_219_101_941_3,
            -746.0,
            -746.0_f64.next_down(),
            710.0,
            710.0_f64.next_up(),
            f64::MIN_POSITIVE,
            -f64::MIN_POSITIVE,
            f64::MAX,
            f64::MIN,
        ];
        // k * ln(2) near-ties (reduced sweep under Miri to stay fast).
        let ln2 = core::f64::consts::LN_2;
        #[cfg(not(miri))]
        let k_range: Vec<i32> = (-1075..=1024).collect();
        #[cfg(miri)]
        let k_range: Vec<i32> = vec![
            -1075, -1074, -1023, -1022, -512, -10, -2, -1, 0, 1, 2, 10, 512, 1022, 1023, 1024,
        ];
        for k in k_range {
            let base = f64::from(k) * ln2;
            xs.push(base.next_down());
            xs.push(base);
            xs.push(base.next_up());
            let half = (f64::from(k) + 0.5) * ln2;
            xs.push(half.next_down());
            xs.push(half);
            xs.push(half.next_up());
        }
        xs
    }

    fn build_adversarial_ln_inputs() -> Vec<f64> {
        let s2h = f64::from_bits(LN_SQRT2_HALF_BITS);
        let s2 = f64::from_bits(LN_SQRT2_HALF_BITS + (1u64 << 52));
        let mut xs = vec![
            // Scales
            1e-50,
            1e-9,
            1.0,
            1e8,
            1e13,
            -1e-50,
            -1e-9,
            -1.0,
            -1e8,
            -1e13,
            // Exact ln boundaries
            1.0_f64.next_down().next_down(),
            1.0_f64.next_down(),
            1.0,
            1.0_f64.next_up(),
            1.0_f64.next_up().next_up(),
            s2h.next_down().next_down(),
            s2h.next_down(),
            s2h,
            s2h.next_up(),
            s2h.next_up().next_up(),
            s2.next_down().next_down(),
            s2.next_down(),
            s2,
            s2.next_up(),
            s2.next_up().next_up(),
            f64::MIN_POSITIVE.next_down().next_down(),
            f64::MIN_POSITIVE.next_down(),
            f64::MIN_POSITIVE,
            f64::MIN_POSITIVE.next_up(),
            f64::MIN_POSITIVE.next_up().next_up(),
            f64::MAX.next_down(),
            f64::MAX,
            // Subnormals, ±0.0, ±inf, NaNs, negatives
            f64::from_bits(1),
            f64::from_bits(2),
            f64::from_bits(0x000F_FFFF_FFFF_FFFF),
            -f64::from_bits(1),
            -f64::from_bits(0x000F_FFFF_FFFF_FFFF),
            0.0,
            -0.0,
            f64::INFINITY,
            f64::NEG_INFINITY,
            f64::NAN,
            f64::from_bits(0x7FF0_0000_0000_0001),
            f64::from_bits(0xFFF8_1234_5678_9ABC),
        ];
        // Powers of two and neighbors across the full exponent range
        #[cfg(not(miri))]
        let exps: Vec<i32> = (-1074..=1023).step_by(7).collect();
        #[cfg(miri)]
        let exps: Vec<i32> = vec![-1074, -1023, -1022, -53, -1, 0, 1, 53, 512, 1023];
        for e in exps {
            let v = if e >= -1022 {
                f64::from_bits(((e + 1023) as u64) << 52)
            } else {
                f64::from_bits(1u64 << (e + 1074))
            };
            xs.push(v);
            if v.next_up().is_finite() {
                xs.push(v.next_up());
            }
            if v.next_down() > 0.0 {
                xs.push(v.next_down());
            }
        }
        xs
    }

    fn build_adversarial_ln_1p_inputs() -> Vec<f64> {
        let s2h_m1 = f64::from_bits(LN_SQRT2_HALF_BITS) - 1.0;
        let s2_m1 = f64::from_bits(LN_SQRT2_HALF_BITS + (1u64 << 52)) - 1.0;
        vec![
            // Scales
            -1e-50,
            -1e-9,
            -0.5,
            -0.999_999_999,
            (-1.0_f64).next_up(),
            -1.0,
            (-1.0_f64).next_down(),
            -1e8,
            -1e13,
            1e-50,
            1e-9,
            1.0,
            1e8,
            1e13,
            // Boundaries around 0, sqrt(2)/2 - 1, sqrt(2) - 1, 1, MIN_POSITIVE, MAX
            0.0,
            -0.0,
            f64::from_bits(1),
            -f64::from_bits(1),
            f64::from_bits(0x000F_FFFF_FFFF_FFFF),
            -f64::from_bits(0x000F_FFFF_FFFF_FFFF),
            f64::MIN_POSITIVE.next_down(),
            f64::MIN_POSITIVE,
            f64::MIN_POSITIVE.next_up(),
            -f64::MIN_POSITIVE,
            s2h_m1.next_down().next_down(),
            s2h_m1.next_down(),
            s2h_m1,
            s2h_m1.next_up(),
            s2h_m1.next_up().next_up(),
            s2_m1.next_down().next_down(),
            s2_m1.next_down(),
            s2_m1,
            s2_m1.next_up(),
            s2_m1.next_up().next_up(),
            1.0_f64.next_down(),
            1.0,
            1.0_f64.next_up(),
            f64::from_bits(0x3CA0_0000_0000_0000),  // 2^-53
            -f64::from_bits(0x3CA0_0000_0000_0000), // -2^-53
            f64::MAX.next_down(),
            f64::MAX,
            f64::INFINITY,
            f64::NEG_INFINITY,
            f64::NAN,
            f64::from_bits(0x7FF0_0000_0000_0001),
            f64::from_bits(0xFFF8_1234_5678_9ABC),
        ]
    }

    #[test]
    fn exp_f64_oracle_accuracy_and_ieee_boundaries() {
        // Verify exact IEEE-754 boundary contract from #16 §1.2
        assert_eq!(exp_f64(0.0).to_bits(), 1.0_f64.to_bits());
        assert_eq!(exp_f64(-0.0).to_bits(), 1.0_f64.to_bits());
        assert_eq!(exp_f64(f64::from_bits(1)).to_bits(), 1.0_f64.to_bits());
        assert_eq!(exp_f64(-f64::from_bits(1)).to_bits(), 1.0_f64.to_bits());

        let last_finite = f64::from_bits(0x4086_2E42_FEFA_39EF);
        let first_inf = f64::from_bits(0x4086_2E42_FEFA_39F0);
        assert!(exp_f64(last_finite).is_finite());
        assert!(exp_f64(last_finite) <= f64::MAX);
        assert_eq!(exp_f64(first_inf).to_bits(), f64::INFINITY.to_bits());
        assert_eq!(exp_f64(f64::INFINITY).to_bits(), f64::INFINITY.to_bits());

        assert!(exp_f64((-745.133_219_101_941_2_f64).next_up()) >= f64::from_bits(1));
        assert_eq!(exp_f64(-745.133_219_101_941_3).to_bits(), 0.0_f64.to_bits());
        assert_eq!(exp_f64(f64::NEG_INFINITY).to_bits(), 0.0_f64.to_bits());

        for nan_bits in [
            f64::NAN.to_bits(),
            0x7FF0_0000_0000_0001,
            0xFFF8_1234_5678_9ABC,
        ] {
            assert_eq!(
                exp_f64(f64::from_bits(nan_bits)).to_bits(),
                QNAN_F64.to_bits()
            );
        }

        // Verify <= 1.0 ULP vs independent double-double oracle across adversarial inputs
        let mut max_ulp = 0.0_f64;
        for &x in &build_adversarial_exp_inputs() {
            let y = exp_f64(x);
            if x.is_nan() {
                assert_eq!(y.to_bits(), QNAN_F64.to_bits());
            } else if x >= first_inf {
                assert_eq!(y.to_bits(), f64::INFINITY.to_bits());
            } else if x <= -745.133_219_101_941_3 {
                assert_eq!(y.to_bits(), 0.0_f64.to_bits());
            } else {
                let exact = oracle_exp_dd(x);
                let ulp = ulp_err_dd(y, exact);
                assert!(
                    ulp <= 1.0,
                    "exp_f64({x:e} / 0x{:016X}): got {y:e}, oracle ({:e}, {:e}), err = {ulp} ULP",
                    x.to_bits(),
                    exact.hi,
                    exact.lo
                );
                if ulp > max_ulp {
                    max_ulp = ulp;
                }
            }
        }
        assert!(max_ulp <= 1.0);
    }

    #[test]
    fn ln_f64_oracle_accuracy_and_ieee_boundaries() {
        assert_eq!(ln_f64(1.0).to_bits(), 0.0_f64.to_bits());
        assert_eq!(ln_f64(0.0).to_bits(), f64::NEG_INFINITY.to_bits());
        assert_eq!(ln_f64(-0.0).to_bits(), f64::NEG_INFINITY.to_bits());
        assert_eq!(ln_f64(f64::INFINITY).to_bits(), f64::INFINITY.to_bits());
        assert_eq!(ln_f64(f64::NEG_INFINITY).to_bits(), QNAN_F64.to_bits());
        assert_eq!(ln_f64(-1.0).to_bits(), QNAN_F64.to_bits());
        assert_eq!(ln_f64(-f64::from_bits(1)).to_bits(), QNAN_F64.to_bits());
        for nan_bits in [
            f64::NAN.to_bits(),
            0x7FF0_0000_0000_0001,
            0xFFF8_1234_5678_9ABC,
        ] {
            assert_eq!(
                ln_f64(f64::from_bits(nan_bits)).to_bits(),
                QNAN_F64.to_bits()
            );
        }

        let mut max_ulp = 0.0_f64;
        for &x in &build_adversarial_ln_inputs() {
            let y = ln_f64(x);
            if x.is_nan() || x < 0.0 {
                assert_eq!(y.to_bits(), QNAN_F64.to_bits());
            } else if x == 0.0 {
                assert_eq!(y.to_bits(), f64::NEG_INFINITY.to_bits());
            } else if x == f64::INFINITY {
                assert_eq!(y.to_bits(), f64::INFINITY.to_bits());
            } else {
                let exact = oracle_ln_dd(x);
                let ulp = ulp_err_dd(y, exact);
                assert!(
                    ulp <= 1.0,
                    "ln_f64({x:e} / 0x{:016X}): got {y:e}, oracle ({:e}, {:e}), err = {ulp} ULP",
                    x.to_bits(),
                    exact.hi,
                    exact.lo
                );
                if ulp > max_ulp {
                    max_ulp = ulp;
                }
            }
        }
        assert!(max_ulp <= 1.0);
    }

    #[test]
    fn ln_1p_f64_oracle_accuracy_and_ieee_boundaries() {
        assert_eq!(ln_1p_f64(0.0).to_bits(), 0.0_f64.to_bits());
        assert_eq!(ln_1p_f64(-0.0).to_bits(), (-0.0_f64).to_bits());
        assert_eq!(ln_1p_f64(-1.0).to_bits(), f64::NEG_INFINITY.to_bits());
        assert_eq!(ln_1p_f64(f64::INFINITY).to_bits(), f64::INFINITY.to_bits());
        assert_eq!(ln_1p_f64(f64::NEG_INFINITY).to_bits(), QNAN_F64.to_bits());
        assert_eq!(
            ln_1p_f64((-1.0_f64).next_down()).to_bits(),
            QNAN_F64.to_bits()
        );
        assert_eq!(ln_1p_f64(f64::from_bits(1)).to_bits(), 1u64);
        assert_eq!(
            ln_1p_f64(-f64::from_bits(1)).to_bits(),
            (-f64::from_bits(1)).to_bits()
        );

        let mut max_ulp = 0.0_f64;
        for &x in &build_adversarial_ln_1p_inputs() {
            let y = ln_1p_f64(x);
            if x.is_nan() || x < -1.0 {
                assert_eq!(y.to_bits(), QNAN_F64.to_bits());
            } else if x == -1.0 {
                assert_eq!(y.to_bits(), f64::NEG_INFINITY.to_bits());
            } else if x == f64::INFINITY {
                assert_eq!(y.to_bits(), f64::INFINITY.to_bits());
            } else if x == 0.0 {
                assert_eq!(y.to_bits(), x.to_bits());
            } else {
                let exact = oracle_ln_1p_dd(x);
                let ulp = ulp_err_dd(y, exact);
                assert!(
                    ulp <= 1.0,
                    "ln_1p_f64({x:e} / 0x{:016X}): got {y:e}, oracle ({:e}, {:e}), err = {ulp} ULP",
                    x.to_bits(),
                    exact.hi,
                    exact.lo
                );
                if ulp > max_ulp {
                    max_ulp = ulp;
                }
            }
        }
        assert!(max_ulp <= 1.0);
    }

    #[test]
    fn exp_m1_minus_x_small_oracle_accuracy() {
        let test_us = [
            0.0,
            -0.0,
            1e-150,
            -1e-150,
            1e-50,
            -1e-50,
            1e-12,
            -1e-12,
            1e-8,
            -1e-8,
            1e-4,
            -1e-4,
            0.1,
            -0.1,
            0.35,
            -0.35,
            0.499_999_9,
            -0.499_999_9,
        ];
        for &u in &test_us {
            let got = exp_m1_minus_x_small_f64(u);
            if u == 0.0 {
                assert_eq!(got.to_bits(), 0.0_f64.to_bits());
            } else {
                // Exact double-double Taylor series: sum_{k=2}^{22} u^k / k!
                let u_dd = Dd::from_f64(u);
                let mut term = u_dd.mul(u_dd).div_f64(2.0);
                let mut exact = term;
                for k in 3..=22 {
                    term = term.mul(u_dd).div_f64(k as f64);
                    exact = exact.add(term);
                }
                let ulp = ulp_err_dd(got, exact);
                assert!(
                    ulp <= 1.0,
                    "exp_m1_minus_x_small({u:e}): got {got:e}, oracle ({:e}, {:e}), err={ulp} ULP",
                    exact.hi,
                    exact.lo
                );
            }
        }
    }

    #[test]
    fn zero_ulp_cross_backend_parity_all_lengths_and_adversarial_vectors() {
        let backends = available_backends();
        let exp_pool = build_adversarial_exp_inputs();
        let ln_pool = build_adversarial_ln_inputs();
        let ln1p_pool = build_adversarial_ln_1p_inputs();

        #[cfg(not(miri))]
        let lengths: Vec<usize> = (0..=35).chain([255, 256, 257, 1025]).collect();
        #[cfg(miri)]
        let lengths: Vec<usize> =
            vec![0, 1, 2, 3, 4, 5, 7, 8, 9, 15, 16, 17, 33, 35, 255, 256, 257];

        for &n in &lengths {
            // 1. exp_f64_into + exp_clamped_scaled + exp_shifted + sigmoid_pair
            let src_exp: Vec<f64> = (0..n).map(|i| exp_pool[i % exp_pool.len()]).collect();
            let mut ref_exp = vec![0.0; n];
            let mut ref_cs = vec![0.0; n];
            let mut ref_sh = vec![0.0; n];
            let mut ref_p = vec![0.0; n];
            let mut ref_q = vec![0.0; n];
            exp_f64_into_with_backend(&src_exp, &mut ref_exp, MathBackend::Scalar).unwrap();
            exp_clamped_scaled_f64_into(
                &src_exp,
                -50.0,
                50.0,
                -0.5,
                &mut ref_cs,
                MathBackend::Scalar,
            )
            .unwrap();
            exp_shifted_f64_into(&src_exp, 3.25, &mut ref_sh, MathBackend::Scalar).unwrap();
            sigmoid_pair_f64_into(&src_exp, &mut ref_p, &mut ref_q, MathBackend::Scalar).unwrap();

            // 2. ln_f64_into (both all-normal fast path and mixed adversarial cold path)
            let src_ln_norm: Vec<f64> = (0..n)
                .map(|i| 1e-4 + (i as f64 + 1.0) * 0.371_234_5)
                .collect();
            let src_ln_adv: Vec<f64> = (0..n).map(|i| ln_pool[i % ln_pool.len()]).collect();
            let mut ref_ln_norm = vec![0.0; n];
            let mut ref_ln_adv = vec![0.0; n];
            ln_f64_into_with_backend(&src_ln_norm, &mut ref_ln_norm, MathBackend::Scalar).unwrap();
            ln_f64_into_with_backend(&src_ln_adv, &mut ref_ln_adv, MathBackend::Scalar).unwrap();

            // 3. ln_1p_f64_into (both in-domain fast path and mixed adversarial cold path)
            let src_ln1p_fast: Vec<f64> = (0..n)
                .map(|i| {
                    if i % 3 == 0 {
                        (i as f64) * 1e-12
                    } else if i % 3 == 1 {
                        -0.25 + (i as f64 % 5.0) * 0.1
                    } else {
                        (i as f64) * 0.75
                    }
                })
                .collect();
            let src_ln1p_adv: Vec<f64> = (0..n).map(|i| ln1p_pool[i % ln1p_pool.len()]).collect();
            let mut ref_ln1p_fast = vec![0.0; n];
            let mut ref_ln1p_adv = vec![0.0; n];
            ln_1p_f64_into_with_backend(&src_ln1p_fast, &mut ref_ln1p_fast, MathBackend::Scalar)
                .unwrap();
            ln_1p_f64_into_with_backend(&src_ln1p_adv, &mut ref_ln1p_adv, MathBackend::Scalar)
                .unwrap();

            for &backend in &backends {
                let mut got = vec![0.0; n];
                let mut got_p = vec![0.0; n];
                let mut got_q = vec![0.0; n];

                exp_f64_into_with_backend(&src_exp, &mut got, backend).unwrap();
                for i in 0..n {
                    assert_eq!(
                        got[i].to_bits(),
                        ref_exp[i].to_bits(),
                        "exp mismatch n={n} i={i} backend={backend:?} x={:e}",
                        src_exp[i]
                    );
                }

                exp_clamped_scaled_f64_into(&src_exp, -50.0, 50.0, -0.5, &mut got, backend)
                    .unwrap();
                for i in 0..n {
                    assert_eq!(
                        got[i].to_bits(),
                        ref_cs[i].to_bits(),
                        "exp_clamped_scaled mismatch n={n} i={i} backend={backend:?}"
                    );
                }

                exp_shifted_f64_into(&src_exp, 3.25, &mut got, backend).unwrap();
                for i in 0..n {
                    assert_eq!(
                        got[i].to_bits(),
                        ref_sh[i].to_bits(),
                        "exp_shifted mismatch n={n} i={i} backend={backend:?}"
                    );
                }

                sigmoid_pair_f64_into(&src_exp, &mut got_p, &mut got_q, backend).unwrap();
                for i in 0..n {
                    assert_eq!(
                        got_p[i].to_bits(),
                        ref_p[i].to_bits(),
                        "sigmoid_pair p mismatch n={n} i={i} backend={backend:?}"
                    );
                    assert_eq!(
                        got_q[i].to_bits(),
                        ref_q[i].to_bits(),
                        "sigmoid_pair q mismatch n={n} i={i} backend={backend:?}"
                    );
                }

                ln_f64_into_with_backend(&src_ln_norm, &mut got, backend).unwrap();
                for i in 0..n {
                    assert_eq!(
                        got[i].to_bits(),
                        ref_ln_norm[i].to_bits(),
                        "ln(normal) mismatch n={n} i={i} backend={backend:?}"
                    );
                }

                ln_f64_into_with_backend(&src_ln_adv, &mut got, backend).unwrap();
                for i in 0..n {
                    assert_eq!(
                        got[i].to_bits(),
                        ref_ln_adv[i].to_bits(),
                        "ln(adv) mismatch n={n} i={i} backend={backend:?} x={:e}",
                        src_ln_adv[i]
                    );
                }

                ln_1p_f64_into_with_backend(&src_ln1p_fast, &mut got, backend).unwrap();
                for i in 0..n {
                    assert_eq!(
                        got[i].to_bits(),
                        ref_ln1p_fast[i].to_bits(),
                        "ln_1p(fast) mismatch n={n} i={i} backend={backend:?}"
                    );
                }

                ln_1p_f64_into_with_backend(&src_ln1p_adv, &mut got, backend).unwrap();
                for i in 0..n {
                    assert_eq!(
                        got[i].to_bits(),
                        ref_ln1p_adv[i].to_bits(),
                        "ln_1p(adv) mismatch n={n} i={i} backend={backend:?} x={:e}",
                        src_ln1p_adv[i]
                    );
                }
            }
        }
    }

    #[test]
    fn exp_clamped_scaled_f64_into_dd_oracle_and_boundaries() {
        let backends = available_backends();
        let first_inf = f64::from_bits(0x4086_2E42_FEFA_39F0);
        let underflow_zero = -745.133_219_101_941_3_f64;

        let base_xs = vec![
            -1e13,
            -1e8,
            -750.0,
            -746.0,
            -745.133_219_101_941_3,
            -745.133_219_101_941_2,
            -720.0,
            -708.396_418_532_264_2,
            -708.396_418_532_264_1,
            -700.0,
            -50.0_f64.next_down(),
            -50.0,
            -50.0_f64.next_up(),
            -15.0,
            -1.0,
            -1e-9,
            -1e-50,
            -f64::MIN_POSITIVE,
            -f64::from_bits(1),
            -0.0,
            0.0,
            f64::from_bits(1),
            f64::MIN_POSITIVE,
            1e-50,
            1e-9,
            1.0,
            15.0,
            50.0_f64.next_down(),
            50.0,
            50.0_f64.next_up(),
            700.0,
            f64::from_bits(0x4086_2E42_FEFA_39EF),
            first_inf,
            750.0,
            1e8,
            1e13,
            f64::MAX,
            f64::MIN,
            f64::INFINITY,
            f64::NEG_INFINITY,
            f64::NAN,
            f64::from_bits(0x7FF0_0000_0000_0001),
            f64::from_bits(0xFFF8_1234_5678_9ABC),
        ];

        // Cover Poisson, Gamma, Tweedie (dyadic & non-dyadic), NormalNLL, extreme ±750 bounds,
        // point clamp (lo == hi), and negative/tiny scales.
        let configs: [(f64, f64, f64, bool); 8] = [
            (-50.0, 50.0, 1.0, true),   // Poisson
            (-500.0, 500.0, 1.0, true), // Wide Poisson
            (-50.0, 50.0, -1.0, true),  // Gamma
            (-50.0, 50.0, 0.5, true),   // Tweedie p = 1.5 (2 - p)
            (-50.0, 50.0, -0.5, true),  // Tweedie p = 1.5 (1 - p)
            (-50.0, 50.0, 0.7, false),  // Tweedie p = 1.3 (non-dyadic)
            (-750.0, 750.0, 1.0, true), // Overflow + subnormal gradual underflow
            (-3.25, -3.25, -2.0, true), // Point clamp lo == hi
        ];

        for &(lo, hi, scale, is_dyadic) in &configs {
            let mut xs = base_xs.clone();
            xs.push(lo.next_down());
            xs.push(lo);
            xs.push(lo.next_up());
            xs.push(hi.next_down());
            xs.push(hi);
            xs.push(hi.next_up());
            let n = xs.len();

            let mut ref_scalar = vec![0.0; n];
            exp_clamped_scaled_f64_into(&xs, lo, hi, scale, &mut ref_scalar, MathBackend::Scalar)
                .unwrap();

            for (i, (&x, &got)) in xs.iter().zip(ref_scalar.iter()).enumerate() {
                if x.is_nan() {
                    assert_eq!(
                        got.to_bits(),
                        QNAN_F64.to_bits(),
                        "exp_clamped_scaled NaN mismatch at i={i}"
                    );
                    continue;
                }
                let clamped = x.clamp(lo, hi);
                let arg = scale * clamped;
                if arg >= first_inf {
                    assert_eq!(got.to_bits(), f64::INFINITY.to_bits());
                } else if arg <= underflow_zero {
                    assert_eq!(got.to_bits(), 0.0_f64.to_bits());
                } else {
                    let exact = oracle_exp_dd(arg);
                    let ulp = ulp_err_dd(got, exact);
                    assert!(
                        ulp <= 1.0,
                        "exp_clamped_scaled(x={x:e}, [{lo},{hi}], s={scale}): got={got:e}, exact=({:e},{:e}), err={ulp} ULP",
                        exact.hi,
                        exact.lo
                    );
                    if is_dyadic && clamped.is_finite() {
                        let prod = Dd::two_prod(scale, clamped);
                        if prod.lo == 0.0 {
                            let ulp2 = ulp_err_dd(got, oracle_exp_dd(prod.hi));
                            assert!(ulp2 <= 1.0);
                        }
                    }
                }
            }

            // 0-ULP Scalar == Avx2Fma == Avx512 across all available backends & tail lengths
            for &bk in &backends {
                let mut got = vec![0.0; n];
                exp_clamped_scaled_f64_into(&xs, lo, hi, scale, &mut got, bk).unwrap();
                for i in 0..n {
                    assert_eq!(
                        got[i].to_bits(),
                        ref_scalar[i].to_bits(),
                        "exp_clamped_scaled backend {bk:?} mismatch at i={i} (lo={lo}, hi={hi}, s={scale})"
                    );
                }
            }
        }
    }

    #[test]
    fn exp_shifted_f64_into_dd_oracle_and_boundaries() {
        let backends = available_backends();
        let first_inf = f64::from_bits(0x4086_2E42_FEFA_39F0);
        let underflow_zero = -745.133_219_101_941_3_f64;

        let shifts = [
            0.0_f64,
            -0.0,
            3.25,
            -700.0,
            700.0,
            1e-50,
            1e-9,
            1e8,
            1e13,
            f64::MIN_POSITIVE,
            f64::INFINITY,
            f64::NEG_INFINITY,
            f64::NAN,
        ];
        let deltas = [
            -750.0_f64,
            -746.0,
            -745.133_219_101_941_3,
            -745.133_219_101_941_2,
            -720.0,
            -708.396_418_532_264_2,
            -708.396_418_532_264_1,
            -700.0,
            -50.0,
            -1.0,
            -1e-9,
            -1e-50,
            -f64::from_bits(1),
            -0.0,
            0.0,
            f64::from_bits(1),
            1e-50,
            1e-9,
            1.0,
            50.0,
            700.0,
            f64::from_bits(0x4086_2E42_FEFA_39EF),
            first_inf,
            750.0,
        ];

        for &shift in &shifts {
            let mut xs = vec![
                -1e13,
                -1e8,
                -1.0,
                -1e-9,
                -1e-50,
                -f64::from_bits(1),
                -0.0,
                0.0,
                f64::from_bits(1),
                f64::MIN_POSITIVE,
                1e-50,
                1e-9,
                1.0,
                1e8,
                1e13,
                f64::INFINITY,
                f64::NEG_INFINITY,
                f64::NAN,
                f64::from_bits(0x7FF0_0000_0000_0001),
                f64::from_bits(0xFFF8_1234_5678_9ABC),
            ];
            if shift.is_finite() {
                for &d in &deltas {
                    xs.push(shift + d);
                }
            }
            let n = xs.len();

            let mut ref_scalar = vec![0.0; n];
            exp_shifted_f64_into(&xs, shift, &mut ref_scalar, MathBackend::Scalar).unwrap();

            for (i, (&x, &got)) in xs.iter().zip(ref_scalar.iter()).enumerate() {
                let diff = x - shift;
                if diff.is_nan() {
                    assert_eq!(
                        got.to_bits(),
                        QNAN_F64.to_bits(),
                        "exp_shifted NaN mismatch at i={i} x={x:e} shift={shift:e}"
                    );
                } else if diff >= first_inf {
                    assert_eq!(
                        got.to_bits(),
                        f64::INFINITY.to_bits(),
                        "exp_shifted +inf mismatch at i={i} diff={diff:e}"
                    );
                } else if diff <= underflow_zero {
                    assert_eq!(
                        got.to_bits(),
                        0.0_f64.to_bits(),
                        "exp_shifted underflow 0.0 mismatch at i={i} diff={diff:e}"
                    );
                } else {
                    let exact = oracle_exp_dd(diff);
                    let ulp = ulp_err_dd(got, exact);
                    assert!(
                        ulp <= 1.0,
                        "exp_shifted(x={x:e}, shift={shift:e}, diff={diff:e}): got={got:e}, exact=({:e},{:e}), err={ulp} ULP",
                        exact.hi,
                        exact.lo
                    );
                }
            }

            // 0-ULP Scalar == Avx2Fma == Avx512 across all available backends
            for &bk in &backends {
                let mut got = vec![0.0; n];
                exp_shifted_f64_into(&xs, shift, &mut got, bk).unwrap();
                for i in 0..n {
                    assert_eq!(
                        got[i].to_bits(),
                        ref_scalar[i].to_bits(),
                        "exp_shifted backend {bk:?} mismatch at i={i} shift={shift:e}"
                    );
                }
            }
        }
    }

    #[test]
    fn sigmoid_pair_f64_into_dd_oracle_and_boundaries() {
        let backends = available_backends();
        let underflow_zero = 745.133_219_101_941_3_f64;

        let mut xs = vec![
            0.0,
            -0.0,
            f64::from_bits(1),
            -f64::from_bits(1),
            f64::from_bits(0x000F_FFFF_FFFF_FFFF),
            -f64::from_bits(0x000F_FFFF_FFFF_FFFF),
            f64::MIN_POSITIVE,
            -f64::MIN_POSITIVE,
            1e-50,
            -1e-50,
            1e-16,
            -1e-16,
            1e-9,
            -1e-9,
            1e-4,
            -1e-4,
            0.25,
            -0.25,
            0.5,
            -0.5,
            1.0,
            -1.0,
            2.5,
            -2.5,
            10.0,
            -10.0,
            36.0,
            -36.0,
            37.0,
            -37.0,
            50.0,
            -50.0,
            100.0,
            -100.0,
            500.0,
            -500.0,
            700.0,
            -700.0,
            708.396_418_532_264_1,
            -708.396_418_532_264_1,
            708.396_418_532_264_2,
            -708.396_418_532_264_2,
            720.0,
            -720.0,
            744.0,
            -744.0,
            745.133_219_101_941_2,
            -745.133_219_101_941_2,
            underflow_zero,
            -underflow_zero,
            746.0,
            -746.0,
            1e8,
            -1e8,
            1e13,
            -1e13,
            f64::MAX,
            f64::MIN,
            f64::INFINITY,
            f64::NEG_INFINITY,
            f64::NAN,
            f64::from_bits(0x7FF0_0000_0000_0001),
            f64::from_bits(0xFFF8_1234_5678_9ABC),
        ];

        // Dense sweep across [-40, 40] (trimmed under Miri so 3-mode Miri stays fast).
        #[cfg(not(miri))]
        let sweep_steps = 400i32;
        #[cfg(miri)]
        let sweep_steps = 24i32;
        for s in -sweep_steps..=sweep_steps {
            xs.push(f64::from(s) * 0.1);
        }

        let n = xs.len();
        let mut ref_p = vec![0.0; n];
        let mut ref_q = vec![0.0; n];
        sigmoid_pair_f64_into(&xs, &mut ref_p, &mut ref_q, MathBackend::Scalar).unwrap();

        // Explicit IEEE boundary contracts
        assert_eq!(ref_p[0].to_bits(), 0.5_f64.to_bits());
        assert_eq!(ref_q[0].to_bits(), 0.5_f64.to_bits());
        assert_eq!(ref_p[1].to_bits(), 0.5_f64.to_bits());
        assert_eq!(ref_q[1].to_bits(), 0.5_f64.to_bits());

        // Check +/-700 minority tail preservation (no 1.0 - p catastrophic cancellation)
        let (mut p_ext, mut q_ext) = ([0.0; 4], [0.0; 4]);
        sigmoid_pair_f64_into(
            &[700.0, -700.0, 720.0, -720.0],
            &mut p_ext,
            &mut q_ext,
            MathBackend::Scalar,
        )
        .unwrap();
        assert_eq!(p_ext[0], 1.0);
        assert!(q_ext[0] > 0.0 && q_ext[0] < 1e-300);
        assert!(p_ext[1] > 0.0 && p_ext[1] < 1e-300);
        assert_eq!(q_ext[1], 1.0);
        assert_eq!(p_ext[2], 1.0);
        assert!(q_ext[2] > 0.0 && q_ext[2] < f64::MIN_POSITIVE); // positive subnormal tail
        assert!(p_ext[3] > 0.0 && p_ext[3] < f64::MIN_POSITIVE);
        assert_eq!(q_ext[3], 1.0);

        for (i, ((&x, &p), &q)) in xs.iter().zip(ref_p.iter()).zip(ref_q.iter()).enumerate() {
            if x.is_nan() {
                assert_eq!(p.to_bits(), QNAN_F64.to_bits(), "sigmoid NaN p at i={i}");
                assert_eq!(q.to_bits(), QNAN_F64.to_bits(), "sigmoid NaN q at i={i}");
                continue;
            }
            // Partition of unity: `maj = RN(1 / RN(1 + e))` and `min = RN(e / RN(1 + e))` satisfy
            // `(1 + e) / (1 + e + delta_d) = 1 - delta_d / (1 + e)` with `|delta_d| <= 2^-53` plus
            // at most 0.5 ULP from the division, so `p + q` is strictly within 1 ULP of `1.0`
            // (`1.0_f64.next_down() <= p + q <= 1.0_f64.next_up()`, i.e. `|p + q - 1.0| <= f64::EPSILON`),
            // and bit-exact `1.0` whenever `x == ±0.0` or `|x| >= 38.0` (`1 + e == 1`).
            assert!(
                (0.0..=1.0).contains(&p) && (0.0..=1.0).contains(&q),
                "sigmoid out of [0,1] at x={x:e}: p={p:e} q={q:e}"
            );
            let sum = p + q;
            assert!(
                (1.0_f64.next_down()..=1.0_f64.next_up()).contains(&sum),
                "sigmoid p + q not within 1 ULP of 1.0 at x={x:e}: p={p:.17e} q={q:.17e} sum={sum:.17e}"
            );
            if x == 0.0 || x.abs() >= 38.0 {
                assert_eq!(sum, 1.0, "sigmoid p + q != 1.0 at x={x:e}: sum={sum:.17e}");
            }

            // Exact odd symmetry: sigmoid(-x) == 1 - sigmoid(x) bit-for-bit
            let (mut np, mut nq) = ([0.0; 1], [0.0; 1]);
            sigmoid_pair_f64_into(&[-x], &mut np, &mut nq, MathBackend::Scalar).unwrap();
            assert_eq!(
                np[0].to_bits(),
                q.to_bits(),
                "sigmoid symmetry p(-x)==q(x) at x={x:e}"
            );
            assert_eq!(
                nq[0].to_bits(),
                p.to_bits(),
                "sigmoid symmetry q(-x)==p(x) at x={x:e}"
            );

            // Independent 106-bit Double-Double oracle accuracy (<= 2.0 ULP everywhere!)
            let ax = x.abs();
            if ax >= underflow_zero {
                if x < 0.0 {
                    assert_eq!(p.to_bits(), 0.0_f64.to_bits());
                    assert_eq!(q.to_bits(), 1.0_f64.to_bits());
                } else {
                    assert_eq!(p.to_bits(), 1.0_f64.to_bits());
                    assert_eq!(q.to_bits(), 0.0_f64.to_bits());
                }
            } else {
                let e_dd = oracle_exp_dd(-ax);
                let denom_dd = Dd::ONE.add(e_dd);
                let maj_dd = Dd::ONE.div(denom_dd);
                let min_dd = e_dd.div(denom_dd);
                let (p_dd, q_dd) = if x < 0.0 {
                    (min_dd, maj_dd)
                } else {
                    (maj_dd, min_dd)
                };
                let ulp_p = ulp_err_dd(p, p_dd);
                let ulp_q = ulp_err_dd(q, q_dd);
                assert!(
                    ulp_p <= 2.0,
                    "sigmoid_pair p({x:e}): got={p:.17e}, oracle=({:e},{:e}), err={ulp_p} ULP",
                    p_dd.hi,
                    p_dd.lo
                );
                assert!(
                    ulp_q <= 2.0,
                    "sigmoid_pair q({x:e}): got={q:.17e}, oracle=({:e},{:e}), err={ulp_q} ULP",
                    q_dd.hi,
                    q_dd.lo
                );
            }
        }

        // 0-ULP Scalar == Avx2Fma == Avx512 across all available backends & unaligned tails
        for &bk in &backends {
            let mut got_p = vec![0.0; n];
            let mut got_q = vec![0.0; n];
            sigmoid_pair_f64_into(&xs, &mut got_p, &mut got_q, bk).unwrap();
            for i in 0..n {
                assert_eq!(
                    got_p[i].to_bits(),
                    ref_p[i].to_bits(),
                    "sigmoid_pair p backend {bk:?} mismatch at i={i}"
                );
                assert_eq!(
                    got_q[i].to_bits(),
                    ref_q[i].to_bits(),
                    "sigmoid_pair q backend {bk:?} mismatch at i={i}"
                );
            }
        }
    }

    #[test]
    fn math_validation_and_backend_resolution_errors() {
        let mut dst = [0.0; 2];
        assert!(matches!(
            exp_f64_into(&[1.0], &mut dst),
            Err(ArborError::ShapeMismatch { .. })
        ));
        assert!(matches!(
            ln_f64_into(&[1.0], &mut dst),
            Err(ArborError::ShapeMismatch { .. })
        ));
        assert!(matches!(
            ln_1p_f64_into(&[1.0], &mut dst),
            Err(ArborError::ShapeMismatch { .. })
        ));
        assert!(matches!(
            exp_shifted_f64_into(&[1.0], 0.0, &mut dst, MathBackend::Auto),
            Err(ArborError::ShapeMismatch { .. })
        ));
        assert!(matches!(
            exp_clamped_scaled_f64_into(&[1.0, 2.0], 5.0, -5.0, 1.0, &mut dst, MathBackend::Auto),
            Err(ArborError::InvalidConfig {
                field: "bounds",
                ..
            })
        ));
        assert!(matches!(
            exp_clamped_scaled_f64_into(
                &[1.0, 2.0],
                f64::NAN,
                5.0,
                1.0,
                &mut dst,
                MathBackend::Auto
            ),
            Err(ArborError::InvalidConfig {
                field: "bounds",
                ..
            })
        ));
        assert!(matches!(
            exp_clamped_scaled_f64_into(
                &[1.0, 2.0],
                -5.0,
                f64::NAN,
                1.0,
                &mut dst,
                MathBackend::Auto
            ),
            Err(ArborError::InvalidConfig {
                field: "bounds",
                ..
            })
        ));
        let mut p = [0.0; 1];
        let mut q = [0.0; 2];
        assert!(matches!(
            sigmoid_pair_f64_into(&[0.0, 1.0], &mut p, &mut q, MathBackend::Auto),
            Err(ArborError::ShapeMismatch { .. })
        ));
        assert!(matches!(
            sigmoid_pair_f64_into(&[0.0], &mut p, &mut q, MathBackend::Auto),
            Err(ArborError::ShapeMismatch { .. })
        ));

        let resolved = MathBackend::Auto.resolve().unwrap();
        if is_avx512_available() {
            assert_eq!(resolved, MathBackend::Avx512);
        } else if is_avx2_fma_available() {
            assert_eq!(resolved, MathBackend::Avx2Fma);
        } else {
            assert_eq!(resolved, MathBackend::Scalar);
        }
        if !is_avx512_available() {
            assert!(matches!(
                MathBackend::Avx512.resolve(),
                Err(ArborError::InvalidConfig {
                    field: "backend",
                    ..
                })
            ));
        }
        if !is_avx2_fma_available() {
            assert!(matches!(
                MathBackend::Avx2Fma.resolve(),
                Err(ArborError::InvalidConfig {
                    field: "backend",
                    ..
                })
            ));
        }
    }
}
