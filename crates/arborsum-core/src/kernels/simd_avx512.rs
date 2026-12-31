//! Runtime-dispatched `x86_64` AVX-512 (`avx512f + avx512dq + avx512vl`) histogram
//! unconstrained numerical split-scan, merge, and guarded subtraction kernels.
//!
//! All `unsafe` code in this module is strictly isolated to single-operation `unsafe` blocks
//! with local `// SAFETY:` proofs. Fixed-width SIMD pointers are derived exclusively from
//! typed array chunk references (`&HistBin`, `&[HistBin; 4]`, `&[f64; 8]`, `&[u32; 8]`,
//! `&[u32; 16]`) to preserve full Miri Strict Provenance, and every kernel produces `0`-ULP
//! IEEE-754 bit-exact output matching the safe scalar reference implementation.

#![deny(unsafe_code)]

use core::arch::x86_64::_mm512_and_si512;
#[cfg(miri)]
use core::arch::x86_64::_mm512_extractf64x4_pd;
use core::arch::x86_64::{
    __m128d, __m256d, __m256i, __m512d, __m512i, __mmask8, __mmask16, _CMP_GE_OQ, _CMP_GT_OQ,
    _CMP_LE_OQ, _CMP_LT_OQ, _mm_add_pd, _mm_cvtsd_f64, _mm_load_pd, _mm_setzero_pd,
    _mm_unpackhi_pd, _mm_unpacklo_pd, _mm256_add_pd, _mm256_and_pd, _mm256_castpd128_pd256,
    _mm256_cmp_pd, _mm256_cmpeq_epi32_mask, _mm256_cmpneq_epi32_mask, _mm256_div_pd,
    _mm256_insertf128_pd, _mm256_loadu_pd, _mm256_loadu_si256, _mm256_max_pd, _mm256_movemask_pd,
    _mm256_mul_pd, _mm256_or_pd, _mm256_set1_pd, _mm256_setzero_si256, _mm256_storeu_pd,
    _mm256_storeu_si256, _mm256_sub_epi32, _mm256_sub_pd, _mm512_add_epi32, _mm512_add_pd,
    _mm512_and_pd, _mm512_castpd256_pd512, _mm512_castpd512_pd256, _mm512_castsi512_pd,
    _mm512_cmplt_epu32_mask, _mm512_div_pd, _mm512_insertf64x4, _mm512_loadu_epi32,
    _mm512_loadu_pd, _mm512_maskz_sub_pd, _mm512_mul_pd, _mm512_set_epi64, _mm512_set1_epi32,
    _mm512_set1_epi64, _mm512_set1_pd, _mm512_setzero_pd, _mm512_setzero_si512,
    _mm512_storeu_epi32, _mm512_storeu_pd, _mm512_sub_pd,
};
#[cfg(not(miri))]
use core::arch::x86_64::{
    _mm512_cmp_pd_mask, _mm512_mask_cmp_pd_mask, _mm512_max_epu32, _mm512_max_epu64, _mm512_max_pd,
};

use crate::error::Result;
use crate::kernels::histogram::{
    CANCELLATION_MG_SQ_LIMIT, CANCELLATION_R2_SAFE, CANCELLATION_RATIO_LIMIT, SubtractionStatus,
    UnconstrainedSplitWinner, check_bin_cancellation, child_sum_valid, count_overflow_error,
    count_underflow_error, is_avx512_available, right_sum_exact_suffix,
};
use crate::types::HistBin;

/// Expands a 4-bit per-bin non-empty mask (`b3 b2 b1 b0`) into an 8-bit `f64` lane mask
/// duplicating each bin bit across its `(sum_grad, sum_hess)` pair (`b3 b3 b2 b2 b1 b1 b0 b0`).
const EXPAND_4_TO_8: [u8; 16] = [
    0b00_00_00_00,
    0b00_00_00_11,
    0b00_00_11_00,
    0b00_00_11_11,
    0b00_11_00_00,
    0b00_11_00_11,
    0b00_11_11_00,
    0b00_11_11_11,
    0b11_00_00_00,
    0b11_00_00_11,
    0b11_00_11_00,
    0b11_00_11_11,
    0b11_11_00_00,
    0b11_11_00_11,
    0b11_11_11_00,
    0b11_11_11_11,
];

/// Lane-wise `vmaxpd` (`if a > b { a } else { b }`) with a bit-identical AVX2-split Miri
/// fallback because Miri does not yet implement `llvm.x86.avx512.max.pd.512`.
#[inline]
#[target_feature(enable = "avx512f,avx512dq,avx512vl")]
fn max_pd_512(a: __m512d, b: __m512d) -> __m512d {
    #[cfg(not(miri))]
    {
        _mm512_max_pd(a, b)
    }
    #[cfg(miri)]
    {
        let lo = _mm256_max_pd(_mm512_castpd512_pd256(a), _mm512_castpd512_pd256(b));
        let hi = _mm256_max_pd(
            _mm512_extractf64x4_pd::<1>(a),
            _mm512_extractf64x4_pd::<1>(b),
        );
        _mm512_insertf64x4::<1>(_mm512_castpd256_pd512(lo), hi)
    }
}

/// Lane-wise `vcmppd` returning an 8-bit `__mmask8` with a bit-identical AVX2-split Miri
/// fallback because Miri does not yet implement `llvm.x86.avx512.mask.cmp.pd.512`.
#[inline]
#[target_feature(enable = "avx512f,avx512dq,avx512vl")]
fn cmp_pd_mask_512<const IMM8: i32>(a: __m512d, b: __m512d) -> __mmask8 {
    #[cfg(not(miri))]
    {
        _mm512_cmp_pd_mask::<IMM8>(a, b)
    }
    #[cfg(miri)]
    {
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

/// Masked `vcmppd` returning `k & cmp_pd_mask_512::<IMM8>(a, b)` with a bit-identical Miri fallback.
#[inline]
#[target_feature(enable = "avx512f,avx512dq,avx512vl")]
fn mask_cmp_pd_mask_512<const IMM8: i32>(k: __mmask8, a: __m512d, b: __m512d) -> __mmask8 {
    #[cfg(not(miri))]
    {
        _mm512_mask_cmp_pd_mask::<IMM8>(k, a, b)
    }
    #[cfg(miri)]
    {
        k & cmp_pd_mask_512::<IMM8>(a, b)
    }
}

/// Loads a single 16-byte aligned [`HistBin`] into a 128-bit `__m128d` register `[sum_grad, sum_hess]`.
#[inline]
#[target_feature(enable = "avx512f,avx512dq,avx512vl")]
#[allow(unsafe_code)]
fn load_hist_bin(bin: &HistBin) -> __m128d {
    let ptr = core::ptr::from_ref(bin).cast::<f64>();
    // SAFETY: `bin` is a live shared reference to `HistBin` (`#[repr(C, align(16))]`,
    // 16-byte aligned, two contiguous initialized `f64` fields = 16 bytes with full 16B provenance).
    unsafe { _mm_load_pd(ptr) }
}

/// Loads 4 contiguous [`HistBin`]s (8 `f64` lanes = 64 bytes) into a 512-bit `__m512d` register.
#[inline]
#[target_feature(enable = "avx512f,avx512dq,avx512vl")]
#[allow(unsafe_code)]
fn load_hist_quad(quad: &[HistBin; 4]) -> __m512d {
    let ptr = core::ptr::from_ref(quad).cast::<f64>();
    // SAFETY: `quad` is a live shared reference to `[HistBin; 4]` (8 contiguous initialized `f64`
    // values = 64 bytes with full 64B provenance); `_mm512_loadu_pd` requires 1-byte alignment.
    unsafe { _mm512_loadu_pd(ptr) }
}

/// Stores a 512-bit `__m512d` register into 4 contiguous [`HistBin`]s (64 bytes).
#[inline]
#[target_feature(enable = "avx512f,avx512dq,avx512vl")]
#[allow(unsafe_code)]
fn store_hist_quad(quad: &mut [HistBin; 4], v: __m512d) {
    let ptr = core::ptr::from_mut(quad).cast::<f64>();
    // SAFETY: `quad` is a live exclusive mutable reference to `[HistBin; 4]` (8 contiguous
    // writable `f64` values = 64 bytes with full 64B provenance); `_mm512_storeu_pd` requires 1-byte alignment.
    unsafe { _mm512_storeu_pd(ptr, v) };
}

/// Loads 4 contiguous `f64` lanes (32 bytes) into a 256-bit `__m256d` register with full 32B provenance.
#[inline]
#[target_feature(enable = "avx512f,avx512dq,avx512vl")]
#[allow(unsafe_code)]
fn load_f64x4(chunk: &[f64; 4]) -> __m256d {
    let ptr = core::ptr::from_ref(chunk).cast::<f64>();
    // SAFETY: `chunk` is a live shared reference to `[f64; 4]` (4 contiguous initialized `f64`
    // values = 32 bytes with full 32B provenance); `_mm256_loadu_pd` requires 1-byte alignment.
    unsafe { _mm256_loadu_pd(ptr) }
}

/// Stores a 256-bit `__m256d` register into 4 contiguous `f64` lanes (32 bytes) with full 32B provenance.
#[inline]
#[target_feature(enable = "avx512f,avx512dq,avx512vl")]
#[allow(unsafe_code)]
fn store_f64x4(chunk: &mut [f64; 4], v: __m256d) {
    let ptr = core::ptr::from_mut(chunk).cast::<f64>();
    // SAFETY: `chunk` is a live exclusive mutable reference to `[f64; 4]` (4 contiguous writable
    // `f64` values = 32 bytes with full 32B provenance); `_mm256_storeu_pd` requires 1-byte alignment.
    unsafe { _mm256_storeu_pd(ptr, v) };
}

/// Loads 8 contiguous `f64` lanes (64 bytes) into a 512-bit `__m512d` register with full 64B provenance.
#[inline]
#[target_feature(enable = "avx512f,avx512dq,avx512vl")]
#[allow(unsafe_code)]
fn load_f64x8(chunk: &[f64; 8]) -> __m512d {
    let ptr = core::ptr::from_ref(chunk).cast::<f64>();
    // SAFETY: `chunk` is a live shared reference to `[f64; 8]` (8 contiguous initialized `f64`
    // values = 64 bytes with full 64B provenance); `_mm512_loadu_pd` requires 1-byte alignment.
    unsafe { _mm512_loadu_pd(ptr) }
}

/// Stores a 512-bit `__m512d` register into 8 contiguous `f64` lanes (64 bytes) with full 64B provenance.
#[inline]
#[target_feature(enable = "avx512f,avx512dq,avx512vl")]
#[allow(unsafe_code)]
fn store_f64x8(chunk: &mut [f64; 8], v: __m512d) {
    let ptr = core::ptr::from_mut(chunk).cast::<f64>();
    // SAFETY: `chunk` is a live exclusive mutable reference to `[f64; 8]` (8 contiguous writable
    // `f64` values = 64 bytes with full 64B provenance); `_mm512_storeu_pd` requires 1-byte alignment.
    unsafe { _mm512_storeu_pd(ptr, v) };
}

/// Loads 8 contiguous `u32` counts (32 bytes) into a 256-bit `__m256i` register.
#[inline]
#[target_feature(enable = "avx512f,avx512dq,avx512vl")]
#[allow(unsafe_code)]
fn load_u32x8(chunk: &[u32; 8]) -> __m256i {
    let ptr = core::ptr::from_ref(chunk).cast::<__m256i>();
    // SAFETY: `chunk` is a live shared reference to `[u32; 8]` (32 contiguous initialized bytes
    // with full 32B provenance); `_mm256_loadu_si256` imposes no 32B alignment requirement.
    unsafe { _mm256_loadu_si256(ptr) }
}

/// Stores a 256-bit `__m256i` register into 8 contiguous `u32` counts (32 bytes).
#[inline]
#[target_feature(enable = "avx512f,avx512dq,avx512vl")]
#[allow(unsafe_code)]
fn store_u32x8(chunk: &mut [u32; 8], v: __m256i) {
    let ptr = core::ptr::from_mut(chunk).cast::<__m256i>();
    // SAFETY: `chunk` is a live exclusive mutable reference to `[u32; 8]` (32 contiguous writable
    // bytes with full 32B provenance); `_mm256_storeu_si256` imposes no 32B alignment requirement.
    unsafe { _mm256_storeu_si256(ptr, v) };
}

/// Loads 16 contiguous `u32` counts (64 bytes) into a 512-bit `__m512i` register.
#[inline]
#[target_feature(enable = "avx512f,avx512dq,avx512vl")]
#[allow(unsafe_code)]
fn load_u32x16(chunk: &[u32; 16]) -> __m512i {
    let ptr = core::ptr::from_ref(chunk).cast::<i32>();
    // SAFETY: `chunk` is a live shared reference to `[u32; 16]` (64 contiguous initialized bytes
    // with full 64B provenance); `_mm512_loadu_epi32` requires 1-byte alignment.
    unsafe { _mm512_loadu_epi32(ptr) }
}

/// Stores a 512-bit `__m512i` register into 16 contiguous `u32` counts (64 bytes).
#[inline]
#[target_feature(enable = "avx512f,avx512dq,avx512vl")]
#[allow(unsafe_code)]
fn store_u32x16(chunk: &mut [u32; 16], v: __m512i) {
    let ptr = core::ptr::from_mut(chunk).cast::<i32>();
    // SAFETY: `chunk` is a live exclusive mutable reference to `[u32; 16]` (64 contiguous writable
    // bytes with full 64B provenance); `_mm512_storeu_epi32` requires 1-byte alignment.
    unsafe { _mm512_storeu_epi32(ptr, v) };
}

/// Single-entry `#[target_feature(enable = "avx512f,avx512dq,avx512vl")]` full-feature
/// unconstrained numerical split scanner using 8-wide `_mm512_div_pd` (with 4-wide `_mm256_div_pd`
/// and scalar fast paths for sparse-packed tails `packed <= 4`), exact sequential prefix-sum
/// associativity, and `0`-ULP IEEE-754 bit identity against the safe scalar oracle.
#[target_feature(enable = "avx512f,avx512dq,avx512vl")]
#[allow(clippy::too_many_arguments)]
fn scan_unconstrained_numerical_split_avx512_inner(
    hist: &[HistBin],
    counts: &[u32],
    start_t: usize,
    k_fin: usize,
    parent_sum: HistBin,
    parent_count: u32,
    parent_gain: f64,
    gain_threshold: f64,
    min_child_samples: u32,
    min_child_weight: f64,
    reg_lambda: f64,
) -> Option<UnconstrainedSplitWinner> {
    let hist = &hist[..k_fin];
    let counts = &counts[..k_fin];

    let eff_min_samples = min_child_samples.max(1);
    if parent_count
        .checked_sub(eff_min_samples)
        .is_none_or(|rem| rem < eff_min_samples)
    {
        return None;
    }
    let max_left_cnt = parent_count - eff_min_samples;
    let scan_len = k_fin - 1;

    let mut fin_l_vec = _mm_setzero_pd();
    let mut fin_l_cnt = 0u32;
    let mut t = start_t;

    // Prefix fast-forward: advance over empty bins and bins staying below `eff_min_samples`,
    // stopping before the first non-empty bin reaching `eff_min_samples`.
    while t < scan_len {
        let c = counts[t];
        if c == 0 {
            t += 1;
            continue;
        }
        let next_cnt = fin_l_cnt.saturating_add(c);
        if next_cnt >= eff_min_samples {
            break;
        }
        fin_l_vec = _mm_add_pd(fin_l_vec, load_hist_bin(&hist[t]));
        fin_l_cnt = next_cnt;
        t += 1;
    }

    if t >= scan_len {
        return None;
    }

    let v_zero256_i = _mm256_setzero_si256();
    let v_abs_mask = _mm512_set1_pd(f64::from_bits(0x7FFF_FFFF_FFFF_FFFF));
    let v_inf = _mm512_set1_pd(f64::INFINITY);
    let v_zero = _mm512_setzero_pd();
    let v_pg = _mm512_set1_pd(parent_sum.sum_grad);
    let v_ph = _mm512_set1_pd(parent_sum.sum_hess);
    let v_abs_pg = _mm512_set1_pd(parent_sum.sum_grad.abs());
    let v_r = _mm512_set1_pd(CANCELLATION_RATIO_LIMIT);
    let v_mg_sq_limit = _mm512_set1_pd(CANCELLATION_MG_SQ_LIMIT);
    let v_min_pos = _mm512_set1_pd(f64::MIN_POSITIVE);
    let v_r2_safe = _mm512_set1_pd(CANCELLATION_R2_SAFE);
    let v_min_weight = _mm512_set1_pd(min_child_weight);
    let v_lambda = _mm512_set1_pd(reg_lambda);
    let v_parent_gain = _mm512_set1_pd(parent_gain);

    let mut best_gain = gain_threshold;
    let mut v_best_gain = _mm512_set1_pd(best_gain);
    let mut best_tb = 0u16;
    let mut best_lcnt = 0u32;
    let mut best_lsum = HistBin::zero();
    let mut best_rsum = HistBin::zero();
    let mut has_best = false;

    while t < scan_len {
        // Hybrid 8-candidate octuple feeder preserving strict sequential left-to-right
        // prefix-sum associativity (`v_j = v_{j-1} + hist[t + j]`).
        let dense_octuple = if t + 8 <= scan_len {
            let c8_ref: &[u32; 8] = counts[t..t + 8]
                .try_into()
                .expect("t + 8 <= scan_len < k_fin");
            let has_zero = _mm256_cmpeq_epi32_mask(load_u32x8(c8_ref), v_zero256_i) != 0;
            if !has_zero {
                let sum8_u64 = u64::from(c8_ref[0])
                    + u64::from(c8_ref[1])
                    + u64::from(c8_ref[2])
                    + u64::from(c8_ref[3])
                    + u64::from(c8_ref[4])
                    + u64::from(c8_ref[5])
                    + u64::from(c8_ref[6])
                    + u64::from(c8_ref[7]);
                if u64::from(fin_l_cnt) + sum8_u64 <= u64::from(max_left_cnt) {
                    Some(c8_ref)
                } else {
                    None
                }
            } else {
                None
            }
        } else {
            None
        };

        let (len, active_mask, l_vecs, tb8, lcnt8) = if let Some(c8) = dense_octuple {
            let cnt0 = fin_l_cnt + c8[0];
            let cnt1 = cnt0 + c8[1];
            let cnt2 = cnt1 + c8[2];
            let cnt3 = cnt2 + c8[3];
            let cnt4 = cnt3 + c8[4];
            let cnt5 = cnt4 + c8[5];
            let cnt6 = cnt5 + c8[6];
            let cnt7 = cnt6 + c8[7];
            let v0 = _mm_add_pd(fin_l_vec, load_hist_bin(&hist[t]));
            let v1 = _mm_add_pd(v0, load_hist_bin(&hist[t + 1]));
            let v2 = _mm_add_pd(v1, load_hist_bin(&hist[t + 2]));
            let v3 = _mm_add_pd(v2, load_hist_bin(&hist[t + 3]));
            let v4 = _mm_add_pd(v3, load_hist_bin(&hist[t + 4]));
            let v5 = _mm_add_pd(v4, load_hist_bin(&hist[t + 5]));
            let v6 = _mm_add_pd(v5, load_hist_bin(&hist[t + 6]));
            let v7 = _mm_add_pd(v6, load_hist_bin(&hist[t + 7]));
            fin_l_vec = v7;
            fin_l_cnt = cnt7;
            let tbs = [
                t as u16,
                (t + 1) as u16,
                (t + 2) as u16,
                (t + 3) as u16,
                (t + 4) as u16,
                (t + 5) as u16,
                (t + 6) as u16,
                (t + 7) as u16,
            ];
            t += 8;
            (
                8usize,
                0xFF_u8 as __mmask8,
                [v0, v1, v2, v3, v4, v5, v6, v7],
                tbs,
                [cnt0, cnt1, cnt2, cnt3, cnt4, cnt5, cnt6, cnt7],
            )
        } else {
            let mut l_vecs = [_mm_setzero_pd(); 8];
            let mut tbs = [0u16; 8];
            let mut cnts = [0u32; 8];
            let mut packed = 0usize;
            while packed < 8 && t < scan_len {
                let c = counts[t];
                if c == 0 {
                    t += 1;
                    continue;
                }
                let next_cnt = fin_l_cnt.saturating_add(c);
                if next_cnt > max_left_cnt {
                    t = scan_len;
                    break;
                }
                fin_l_vec = _mm_add_pd(fin_l_vec, load_hist_bin(&hist[t]));
                fin_l_cnt = next_cnt;
                l_vecs[packed] = fin_l_vec;
                tbs[packed] = t as u16;
                cnts[packed] = fin_l_cnt;
                packed += 1;
                t += 1;
            }
            if packed == 0 {
                break;
            }
            // Sparse-packed single candidate: evaluate directly in scalar `f64` (`0` ZMM ops,
            // `0` 512b FP divider contention).
            if packed == 1 {
                let gl = _mm_cvtsd_f64(l_vecs[0]);
                let hl = _mm_cvtsd_f64(_mm_unpackhi_pd(l_vecs[0], l_vecs[0]));
                if child_sum_valid(gl, hl, min_child_weight) {
                    let left_bin = HistBin {
                        sum_grad: gl,
                        sum_hess: hl,
                    };
                    let diff = HistBin::subtract(parent_sum, left_bin);
                    let right_sum = if !check_bin_cancellation(parent_sum, left_bin, diff) {
                        diff
                    } else {
                        right_sum_exact_suffix(hist, counts, usize::from(tbs[0]) + 1, k_fin)
                    };
                    let gr = right_sum.sum_grad;
                    let hr = right_sum.sum_hess;
                    if child_sum_valid(gr, hr, min_child_weight) {
                        let dl = hl + reg_lambda;
                        let dr = hr + reg_lambda;
                        let g = (gl * gl) / dl + (gr * gr) / dr - parent_gain;
                        if g > best_gain
                            && g.is_finite()
                            && ((dl >= 1.0 && dr >= 1.0)
                                || ((-gl / dl).is_finite() && (-gr / dr).is_finite()))
                        {
                            best_gain = g;
                            v_best_gain = _mm512_set1_pd(best_gain);
                            best_tb = tbs[0];
                            best_lcnt = cnts[0];
                            best_lsum = left_bin;
                            best_rsum = right_sum;
                            has_best = true;
                        }
                    }
                }
                continue;
            }
            // Sparse-packed `2..=4` tail: evaluate with 256-bit `_mm256_div_pd` instead of
            // 512-bit `_mm512_div_pd` to avoid 512b FP divider contention across SMT threads.
            if packed <= 4 {
                for j in packed..4 {
                    l_vecs[j] = l_vecs[0];
                }
                let active_mask4 = (1u8 << packed) - 1;
                let gl01 = _mm_unpacklo_pd(l_vecs[0], l_vecs[1]);
                let hl01 = _mm_unpackhi_pd(l_vecs[0], l_vecs[1]);
                let gl23 = _mm_unpacklo_pd(l_vecs[2], l_vecs[3]);
                let hl23 = _mm_unpackhi_pd(l_vecs[2], l_vecs[3]);
                let gl4 = _mm256_insertf128_pd::<1>(_mm256_castpd128_pd256(gl01), gl23);
                let hl4 = _mm256_insertf128_pd::<1>(_mm256_castpd128_pd256(hl01), hl23);

                let v_abs_mask4 = _mm512_castpd512_pd256(v_abs_mask);
                let v_inf4 = _mm512_castpd512_pd256(v_inf);
                let v_zero4 = _mm512_castpd512_pd256(v_zero);
                let v_pg4 = _mm512_castpd512_pd256(v_pg);
                let v_ph4 = _mm512_castpd512_pd256(v_ph);
                let v_abs_pg4 = _mm512_castpd512_pd256(v_abs_pg);
                let v_r4 = _mm512_castpd512_pd256(v_r);
                let v_mg_sq_limit4 = _mm512_castpd512_pd256(v_mg_sq_limit);
                let v_min_pos4 = _mm512_castpd512_pd256(v_min_pos);
                let v_r2_safe4 = _mm512_castpd512_pd256(v_r2_safe);
                let v_min_weight4 = _mm512_castpd512_pd256(v_min_weight);
                let v_lambda4 = _mm512_castpd512_pd256(v_lambda);
                let v_parent_gain4 = _mm512_castpd512_pd256(v_parent_gain);

                let mut gr4 = _mm256_sub_pd(v_pg4, gl4);
                let mut hr4 = _mm256_sub_pd(v_ph4, hl4);
                let mut patched4 = false;

                let abs_gl4 = _mm256_and_pd(gl4, v_abs_mask4);
                let abs_gr4 = _mm256_and_pd(gr4, v_abs_mask4);
                let m_gr_fin = _mm256_cmp_pd::<_CMP_LT_OQ>(abs_gr4, v_inf4);
                let m_hr_fin = _mm256_cmp_pd::<_CMP_LT_OQ>(_mm256_and_pd(hr4, v_abs_mask4), v_inf4);
                let m_hr_nonneg = _mm256_cmp_pd::<_CMP_LE_OQ>(v_zero4, hr4);
                let m_hess_ok = _mm256_cmp_pd::<_CMP_LE_OQ>(v_ph4, _mm256_mul_pd(v_r4, hr4));
                let mg4 = _mm256_max_pd(v_abs_pg4, abs_gl4);
                let m_lin_ok = _mm256_cmp_pd::<_CMP_LE_OQ>(mg4, _mm256_mul_pd(v_r4, abs_gr4));
                let m_sq_ok = _mm256_and_pd(
                    _mm256_and_pd(
                        _mm256_cmp_pd::<_CMP_LE_OQ>(mg4, v_mg_sq_limit4),
                        _mm256_cmp_pd::<_CMP_GE_OQ>(hr4, v_min_pos4),
                    ),
                    _mm256_cmp_pd::<_CMP_LE_OQ>(
                        _mm256_mul_pd(mg4, mg4),
                        _mm256_mul_pd(v_r2_safe4, hr4),
                    ),
                );
                let m_fast_ok = _mm256_and_pd(
                    _mm256_and_pd(
                        _mm256_and_pd(m_gr_fin, m_hr_fin),
                        _mm256_and_pd(m_hr_nonneg, m_hess_ok),
                    ),
                    _mm256_or_pd(m_lin_ok, m_sq_ok),
                );
                let k_fast_ok4 = _mm256_movemask_pd(m_fast_ok) as u8;

                if (k_fast_ok4 & active_mask4) != active_mask4 {
                    let mut gl_arr = [0.0_f64; 4];
                    let mut hl_arr = [0.0_f64; 4];
                    let mut gr_arr = [0.0_f64; 4];
                    let mut hr_arr = [0.0_f64; 4];
                    store_f64x4(&mut gl_arr, gl4);
                    store_f64x4(&mut hl_arr, hl4);
                    store_f64x4(&mut gr_arr, gr4);
                    store_f64x4(&mut hr_arr, hr4);

                    for j in 0..packed {
                        if (k_fast_ok4 & (1u8 << j)) != 0 {
                            continue;
                        }
                        let gl = gl_arr[j];
                        let hl = hl_arr[j];
                        if !child_sum_valid(gl, hl, min_child_weight) {
                            hr_arr[j] = -1.0;
                            patched4 = true;
                            continue;
                        }
                        let left_bin = HistBin {
                            sum_grad: gl,
                            sum_hess: hl,
                        };
                        let diff = HistBin {
                            sum_grad: gr_arr[j],
                            sum_hess: hr_arr[j],
                        };
                        if check_bin_cancellation(parent_sum, left_bin, diff) {
                            let exact = right_sum_exact_suffix(
                                hist,
                                counts,
                                usize::from(tbs[j]) + 1,
                                k_fin,
                            );
                            gr_arr[j] = exact.sum_grad;
                            hr_arr[j] = exact.sum_hess;
                            patched4 = true;
                        }
                    }
                    if patched4 {
                        gr4 = load_f64x4(&gr_arr);
                        hr4 = load_f64x4(&hr_arr);
                    }
                }

                let m_valid4 = _mm256_and_pd(
                    _mm256_and_pd(
                        _mm256_and_pd(
                            _mm256_cmp_pd::<_CMP_LT_OQ>(abs_gl4, v_inf4),
                            _mm256_cmp_pd::<_CMP_LT_OQ>(_mm256_and_pd(hl4, v_abs_mask4), v_inf4),
                        ),
                        _mm256_and_pd(
                            _mm256_cmp_pd::<_CMP_LT_OQ>(_mm256_and_pd(gr4, v_abs_mask4), v_inf4),
                            _mm256_cmp_pd::<_CMP_LT_OQ>(_mm256_and_pd(hr4, v_abs_mask4), v_inf4),
                        ),
                    ),
                    _mm256_and_pd(
                        _mm256_and_pd(
                            _mm256_cmp_pd::<_CMP_GT_OQ>(hl4, v_zero4),
                            _mm256_cmp_pd::<_CMP_GE_OQ>(hl4, v_min_weight4),
                        ),
                        _mm256_and_pd(
                            _mm256_cmp_pd::<_CMP_GT_OQ>(hr4, v_zero4),
                            _mm256_cmp_pd::<_CMP_GE_OQ>(hr4, v_min_weight4),
                        ),
                    ),
                );
                let k_valid4 = active_mask4 & (_mm256_movemask_pd(m_valid4) as u8);
                if k_valid4 == 0 {
                    continue;
                }

                let dl4 = _mm256_add_pd(hl4, v_lambda4);
                let dr4 = _mm256_add_pd(hr4, v_lambda4);
                let gain4 = _mm256_sub_pd(
                    _mm256_add_pd(
                        _mm256_div_pd(_mm256_mul_pd(gl4, gl4), dl4),
                        _mm256_div_pd(_mm256_mul_pd(gr4, gr4), dr4),
                    ),
                    v_parent_gain4,
                );
                let m_beats4 = _mm256_and_pd(
                    _mm256_cmp_pd::<_CMP_LT_OQ>(_mm256_and_pd(gain4, v_abs_mask4), v_inf4),
                    _mm256_cmp_pd::<_CMP_GT_OQ>(gain4, _mm512_castpd512_pd256(v_best_gain)),
                );
                let k_beats4 = k_valid4 & (_mm256_movemask_pd(m_beats4) as u8);

                if k_beats4 != 0 {
                    let mut gains4 = [0.0_f64; 4];
                    store_f64x4(&mut gains4, gain4);

                    let v_one4 = _mm256_set1_pd(1.0);
                    let m_safe4 = _mm256_and_pd(
                        _mm256_cmp_pd::<_CMP_GE_OQ>(dl4, v_one4),
                        _mm256_cmp_pd::<_CMP_GE_OQ>(dr4, v_one4),
                    );
                    let k_safe4 = k_beats4 & (_mm256_movemask_pd(m_safe4) as u8);
                    if k_safe4 == k_beats4 {
                        let mut win_gain = best_gain;
                        let mut win_j = 0usize;
                        let mut m = k_beats4;
                        while m != 0 {
                            let j = m.trailing_zeros() as usize;
                            m &= m - 1;
                            let g = gains4[j];
                            if g > win_gain {
                                win_gain = g;
                                win_j = j;
                            }
                        }
                        let gl = _mm_cvtsd_f64(l_vecs[win_j]);
                        let hl = _mm_cvtsd_f64(_mm_unpackhi_pd(l_vecs[win_j], l_vecs[win_j]));
                        let (gr, hr) = if !patched4 {
                            (parent_sum.sum_grad - gl, parent_sum.sum_hess - hl)
                        } else {
                            let mut grs = [0.0_f64; 4];
                            let mut hrs = [0.0_f64; 4];
                            store_f64x4(&mut grs, gr4);
                            store_f64x4(&mut hrs, hr4);
                            (grs[win_j], hrs[win_j])
                        };
                        best_gain = win_gain;
                        best_tb = tbs[win_j];
                        best_lcnt = cnts[win_j];
                        best_lsum = HistBin {
                            sum_grad: gl,
                            sum_hess: hl,
                        };
                        best_rsum = HistBin {
                            sum_grad: gr,
                            sum_hess: hr,
                        };
                        has_best = true;
                    } else {
                        let mut gls = [0.0_f64; 4];
                        let mut hls = [0.0_f64; 4];
                        let mut grs = [0.0_f64; 4];
                        let mut hrs = [0.0_f64; 4];
                        store_f64x4(&mut gls, gl4);
                        store_f64x4(&mut hls, hl4);
                        store_f64x4(&mut grs, gr4);
                        store_f64x4(&mut hrs, hr4);
                        let mut m = k_beats4;
                        while m != 0 {
                            let j = m.trailing_zeros() as usize;
                            m &= m - 1;
                            let g = gains4[j];
                            if g > best_gain {
                                let gl = gls[j];
                                let hl = hls[j];
                                let gr = grs[j];
                                let hr = hrs[j];
                                let dl = hl + reg_lambda;
                                let dr = hr + reg_lambda;
                                if (dl >= 1.0 && dr >= 1.0)
                                    || ((-gl / dl).is_finite() && (-gr / dr).is_finite())
                                {
                                    best_gain = g;
                                    best_tb = tbs[j];
                                    best_lcnt = cnts[j];
                                    best_lsum = HistBin {
                                        sum_grad: gl,
                                        sum_hess: hl,
                                    };
                                    best_rsum = HistBin {
                                        sum_grad: gr,
                                        sum_hess: hr,
                                    };
                                    has_best = true;
                                }
                            }
                        }
                    }
                    v_best_gain = _mm512_set1_pd(best_gain);
                }
                continue;
            }
            for j in packed..8 {
                l_vecs[j] = l_vecs[0];
            }
            let mask: __mmask8 = ((1u16 << packed) - 1) as u8;
            (packed, mask, l_vecs, tbs, cnts)
        };

        // Pipelined 8-bin AoS -> SoA register transpose into ascending lane order `0..7`.
        let gl01 = _mm_unpacklo_pd(l_vecs[0], l_vecs[1]);
        let hl01 = _mm_unpackhi_pd(l_vecs[0], l_vecs[1]);
        let gl23 = _mm_unpacklo_pd(l_vecs[2], l_vecs[3]);
        let hl23 = _mm_unpackhi_pd(l_vecs[2], l_vecs[3]);
        let gl45 = _mm_unpacklo_pd(l_vecs[4], l_vecs[5]);
        let hl45 = _mm_unpackhi_pd(l_vecs[4], l_vecs[5]);
        let gl67 = _mm_unpacklo_pd(l_vecs[6], l_vecs[7]);
        let hl67 = _mm_unpackhi_pd(l_vecs[6], l_vecs[7]);

        let gl03 = _mm256_insertf128_pd::<1>(_mm256_castpd128_pd256(gl01), gl23);
        let gl47 = _mm256_insertf128_pd::<1>(_mm256_castpd128_pd256(gl45), gl67);
        let gl8 = _mm512_insertf64x4::<1>(_mm512_castpd256_pd512(gl03), gl47);

        let hl03 = _mm256_insertf128_pd::<1>(_mm256_castpd128_pd256(hl01), hl23);
        let hl47 = _mm256_insertf128_pd::<1>(_mm256_castpd128_pd256(hl45), hl67);
        let hl8 = _mm512_insertf64x4::<1>(_mm512_castpd256_pd512(hl03), hl47);

        // 8-wide guarded `right_sum = parent_sum - left_sum`.
        let mut gr8 = _mm512_sub_pd(v_pg, gl8);
        let mut hr8 = _mm512_sub_pd(v_ph, hl8);
        let mut patched = false;

        let abs_gl8 = _mm512_and_pd(gl8, v_abs_mask);
        let abs_gr8 = _mm512_and_pd(gr8, v_abs_mask);
        let k_gr_fin = cmp_pd_mask_512::<_CMP_LT_OQ>(abs_gr8, v_inf);
        let k_hr_fin = cmp_pd_mask_512::<_CMP_LT_OQ>(_mm512_and_pd(hr8, v_abs_mask), v_inf);
        let k_hr_nonneg = cmp_pd_mask_512::<_CMP_LE_OQ>(v_zero, hr8);
        let k_hess_ok = cmp_pd_mask_512::<_CMP_LE_OQ>(v_ph, _mm512_mul_pd(v_r, hr8));
        let mg8 = max_pd_512(v_abs_pg, abs_gl8);
        let k_lin_ok = cmp_pd_mask_512::<_CMP_LE_OQ>(mg8, _mm512_mul_pd(v_r, abs_gr8));
        let k_sq_ok = cmp_pd_mask_512::<_CMP_LE_OQ>(mg8, v_mg_sq_limit)
            & cmp_pd_mask_512::<_CMP_GE_OQ>(hr8, v_min_pos)
            & cmp_pd_mask_512::<_CMP_LE_OQ>(_mm512_mul_pd(mg8, mg8), _mm512_mul_pd(v_r2_safe, hr8));
        let k_fast_ok = k_gr_fin & k_hr_fin & k_hr_nonneg & k_hess_ok & (k_lin_ok | k_sq_ok);

        if (k_fast_ok & active_mask) != active_mask {
            let mut gl_arr = [0.0_f64; 8];
            let mut hl_arr = [0.0_f64; 8];
            let mut gr_arr = [0.0_f64; 8];
            let mut hr_arr = [0.0_f64; 8];
            store_f64x8(&mut gl_arr, gl8);
            store_f64x8(&mut hl_arr, hl8);
            store_f64x8(&mut gr_arr, gr8);
            store_f64x8(&mut hr_arr, hr8);

            for j in 0..len {
                if (k_fast_ok & (1u8 << j)) != 0 {
                    continue;
                }
                let gl = gl_arr[j];
                let hl = hl_arr[j];
                if !child_sum_valid(gl, hl, min_child_weight) {
                    hr_arr[j] = -1.0;
                    patched = true;
                    continue;
                }
                let left_bin = HistBin {
                    sum_grad: gl,
                    sum_hess: hl,
                };
                let diff = HistBin {
                    sum_grad: gr_arr[j],
                    sum_hess: hr_arr[j],
                };
                if check_bin_cancellation(parent_sum, left_bin, diff) {
                    let exact =
                        right_sum_exact_suffix(hist, counts, usize::from(tb8[j]) + 1, k_fin);
                    gr_arr[j] = exact.sum_grad;
                    hr_arr[j] = exact.sum_hess;
                    patched = true;
                }
            }
            if patched {
                gr8 = load_f64x8(&gr_arr);
                hr8 = load_f64x8(&hr_arr);
            }
        }

        // 8-wide validity mask with early division skip when no candidate meets `min_child_weight`.
        let k_gl_fin = cmp_pd_mask_512::<_CMP_LT_OQ>(abs_gl8, v_inf);
        let k_hl_fin = cmp_pd_mask_512::<_CMP_LT_OQ>(_mm512_and_pd(hl8, v_abs_mask), v_inf);
        let k_gr_fin2 = cmp_pd_mask_512::<_CMP_LT_OQ>(_mm512_and_pd(gr8, v_abs_mask), v_inf);
        let k_hr_fin2 = cmp_pd_mask_512::<_CMP_LT_OQ>(_mm512_and_pd(hr8, v_abs_mask), v_inf);
        let k_hl_pos = cmp_pd_mask_512::<_CMP_GT_OQ>(hl8, v_zero);
        let k_hl_minw = cmp_pd_mask_512::<_CMP_GE_OQ>(hl8, v_min_weight);
        let k_hr_pos = cmp_pd_mask_512::<_CMP_GT_OQ>(hr8, v_zero);
        let k_hr_minw = cmp_pd_mask_512::<_CMP_GE_OQ>(hr8, v_min_weight);
        let k_valid = active_mask
            & k_gl_fin
            & k_hl_fin
            & k_gr_fin2
            & k_hr_fin2
            & k_hl_pos
            & k_hl_minw
            & k_hr_pos
            & k_hr_minw;
        if k_valid == 0 {
            continue;
        }

        // Exact IEEE-754 non-FMA gain evaluation (`0`-ULP identical to scalar and AVX2).
        let dl8 = _mm512_add_pd(hl8, v_lambda);
        let dr8 = _mm512_add_pd(hr8, v_lambda);
        let gain8 = _mm512_sub_pd(
            _mm512_add_pd(
                _mm512_div_pd(_mm512_mul_pd(gl8, gl8), dl8),
                _mm512_div_pd(_mm512_mul_pd(gr8, gr8), dr8),
            ),
            v_parent_gain,
        );
        let k_gain_fin = cmp_pd_mask_512::<_CMP_LT_OQ>(_mm512_and_pd(gain8, v_abs_mask), v_inf);
        let k_beats = k_valid & k_gain_fin & cmp_pd_mask_512::<_CMP_GT_OQ>(gain8, v_best_gain);

        if k_beats != 0 {
            // Spill ONLY `gains` (64 B) first to identify the winning lane; avoid spilling
            // `gl8/hl8/gr8/hr8` (256 B) on the common `dl >= 1.0 && dr >= 1.0` path.
            let mut gains = [0.0_f64; 8];
            store_f64x8(&mut gains, gain8);

            let v_one = _mm512_set1_pd(1.0);
            let k_safe_w = k_beats
                & cmp_pd_mask_512::<_CMP_GE_OQ>(dl8, v_one)
                & cmp_pd_mask_512::<_CMP_GE_OQ>(dr8, v_one);

            if k_safe_w == k_beats {
                let mut win_gain = best_gain;
                let mut win_j = 0usize;
                let mut m = k_beats;
                while m != 0 {
                    let j = m.trailing_zeros() as usize;
                    m &= m - 1;
                    let g = gains[j];
                    if g > win_gain {
                        win_gain = g;
                        win_j = j;
                    }
                }
                let gl = _mm_cvtsd_f64(l_vecs[win_j]);
                let hl = _mm_cvtsd_f64(_mm_unpackhi_pd(l_vecs[win_j], l_vecs[win_j]));
                let (gr, hr) = if !patched {
                    (parent_sum.sum_grad - gl, parent_sum.sum_hess - hl)
                } else {
                    let mut grs = [0.0_f64; 8];
                    let mut hrs = [0.0_f64; 8];
                    store_f64x8(&mut grs, gr8);
                    store_f64x8(&mut hrs, hr8);
                    (grs[win_j], hrs[win_j])
                };
                best_gain = win_gain;
                best_tb = tb8[win_j];
                best_lcnt = lcnt8[win_j];
                best_lsum = HistBin {
                    sum_grad: gl,
                    sum_hess: hl,
                };
                best_rsum = HistBin {
                    sum_grad: gr,
                    sum_hess: hr,
                };
                has_best = true;
            } else {
                let mut gls = [0.0_f64; 8];
                let mut hls = [0.0_f64; 8];
                let mut grs = [0.0_f64; 8];
                let mut hrs = [0.0_f64; 8];
                store_f64x8(&mut gls, gl8);
                store_f64x8(&mut hls, hl8);
                store_f64x8(&mut grs, gr8);
                store_f64x8(&mut hrs, hr8);

                let mut m = k_beats;
                while m != 0 {
                    let j = m.trailing_zeros() as usize;
                    m &= m - 1;
                    let g = gains[j];
                    if g > best_gain {
                        let gl = gls[j];
                        let hl = hls[j];
                        let gr = grs[j];
                        let hr = hrs[j];
                        let dl = hl + reg_lambda;
                        let dr = hr + reg_lambda;
                        if (dl >= 1.0 && dr >= 1.0)
                            || ((-gl / dl).is_finite() && (-gr / dr).is_finite())
                        {
                            best_gain = g;
                            best_tb = tb8[j];
                            best_lcnt = lcnt8[j];
                            best_lsum = HistBin {
                                sum_grad: gl,
                                sum_hess: hl,
                            };
                            best_rsum = HistBin {
                                sum_grad: gr,
                                sum_hess: hr,
                            };
                            has_best = true;
                        }
                    }
                }
            }
            v_best_gain = _mm512_set1_pd(best_gain);
        }
    }

    if !has_best {
        return None;
    }
    Some(UnconstrainedSplitWinner {
        gain: best_gain,
        threshold_bin: best_tb,
        left_count: best_lcnt,
        left_sum: best_lsum,
        right_sum: best_rsum,
    })
}

/// Vectorized AVX-512 in-place histogram merge (`dst_hist += src_hist`, `dst_counts += src_counts`),
/// pre-validating `u32` count overflow via native unsigned `_mm512_cmplt_epu32_mask`.
#[target_feature(enable = "avx512f,avx512dq,avx512vl")]
fn merge_histograms_avx512_inner(
    dst_hist: &mut [HistBin],
    dst_counts: &mut [u32],
    src_hist: &[HistBin],
    src_counts: &[u32],
) -> Result<()> {
    // Pass 1: validate no `u32` count overflow across all lanes before mutating destination.
    let mut ov_mask: __mmask16 = 0;
    let (dc16_ro, dcrem_ro) = dst_counts.as_chunks::<16>();
    let (sc16, screm) = src_counts.as_chunks::<16>();
    for (dc, sc) in dc16_ro.iter().zip(sc16.iter()) {
        let va = load_u32x16(dc);
        let vb = load_u32x16(sc);
        let vsum = _mm512_add_epi32(va, vb);
        ov_mask |= _mm512_cmplt_epu32_mask(vsum, va);
    }
    if ov_mask != 0 {
        for (idx, (&a, &b)) in dst_counts.iter().zip(src_counts.iter()).enumerate() {
            if a.checked_add(b).is_none() {
                return Err(count_overflow_error("merge_histograms", idx, a, b));
            }
        }
    }
    let tail_base = dc16_ro.len() * 16;
    for (k, (&a, &b)) in dcrem_ro.iter().zip(screm.iter()).enumerate() {
        if a.checked_add(b).is_none() {
            return Err(count_overflow_error(
                "merge_histograms",
                tail_base + k,
                a,
                b,
            ));
        }
    }

    // Pass 2: exact AVX-512 accumulation of bins (4 per `__m512d`) and counts (16 per `__m512i`).
    let (dst_quads, dst_rem) = dst_hist.as_chunks_mut::<4>();
    let (src_quads, src_rem) = src_hist.as_chunks::<4>();
    for (d, s) in dst_quads.iter_mut().zip(src_quads.iter()) {
        let sum = _mm512_add_pd(load_hist_quad(d), load_hist_quad(s));
        store_hist_quad(d, sum);
    }
    for (d, &s) in dst_rem.iter_mut().zip(src_rem.iter()) {
        d.add_assign(s);
    }

    let (dc16_mut, dcrem_mut) = dst_counts.as_chunks_mut::<16>();
    for (d, s) in dc16_mut.iter_mut().zip(sc16.iter()) {
        let sum = _mm512_add_epi32(load_u32x16(d), load_u32x16(s));
        store_u32x16(d, sum);
    }
    for (d, &s) in dcrem_mut.iter_mut().zip(screm.iter()) {
        *d += s;
    }

    Ok(())
}

/// Validates `parent_counts[i] >= built_counts[i]` across all elements using native AVX-512
/// unsigned 32-bit comparison (`_mm512_cmplt_epu32_mask`).
#[target_feature(enable = "avx512f,avx512dq,avx512vl")]
fn validate_counts_ge_avx512(
    context: &'static str,
    parent_counts: &[u32],
    built_counts: &[u32],
) -> Result<()> {
    let mut uf_mask: __mmask16 = 0;
    let (pc16, pcrem) = parent_counts.as_chunks::<16>();
    let (bc16, bcrem) = built_counts.as_chunks::<16>();
    for (pc, bc) in pc16.iter().zip(bc16.iter()) {
        let vp = load_u32x16(pc);
        let vb = load_u32x16(bc);
        uf_mask |= _mm512_cmplt_epu32_mask(vp, vb);
    }
    if uf_mask != 0 {
        for (idx, (&p, &b)) in parent_counts.iter().zip(built_counts.iter()).enumerate() {
            if p < b {
                return Err(count_underflow_error(context, idx, p, b));
            }
        }
    }
    let tail_base = pc16.len() * 16;
    for (k, (&p, &b)) in pcrem.iter().zip(bcrem.iter()).enumerate() {
        if p < b {
            return Err(count_underflow_error(context, tail_base + k, p, b));
        }
    }
    Ok(())
}

/// Hoisted AVX-512 cancellation guard constants (`abs_mask`, `abs_g_mask`, `r`, `inf`).
#[derive(Clone, Copy)]
struct SubtractGuardConstsAvx512 {
    abs_mask: __m512d,
    abs_g_mask: __m512d,
    r: __m512d,
    inf: __m512d,
    zero_pd: __m512d,
    zero_i: __m256i,
}

impl SubtractGuardConstsAvx512 {
    #[inline]
    #[target_feature(enable = "avx512f,avx512dq,avx512vl")]
    fn new() -> Self {
        Self {
            abs_mask: _mm512_set1_pd(f64::from_bits(0x7FFF_FFFF_FFFF_FFFF)),
            // Even lanes (`g`): clear sign bit (`|dg|`); odd lanes (`h`): preserve sign (`dh`).
            abs_g_mask: _mm512_castsi512_pd(_mm512_set_epi64(
                -1i64,
                i64::MAX,
                -1i64,
                i64::MAX,
                -1i64,
                i64::MAX,
                -1i64,
                i64::MAX,
            )),
            r: _mm512_set1_pd(CANCELLATION_RATIO_LIMIT),
            inf: _mm512_set1_pd(f64::INFINITY),
            zero_pd: _mm512_setzero_pd(),
            zero_i: _mm256_setzero_si256(),
        }
    }

    /// Zero-shuffle, 5-op provably sound linear fast-accept check over 4 `HistBin`s
    /// `[g0, h0, g1, h1, g2, h2, g3, h3]`, given `d_masked = maskz_sub(km, p, s)`.
    ///
    /// Returns `(ok_mask, d_abs_g)` where:
    /// - `d_abs_g = [|dg0|, dh0, ..., |dg3|, dh3]` on non-empty lanes and `+0.0` on empty lanes,
    /// - `ok_mask` has bit `i == 1` iff lane `i` is empty (`km` bit == 0) OR non-empty and
    ///   satisfies `max(|p|, |s|) <= R * d_abs_g` (rejecting `NaN`, `dh < 0`, `dh = -inf`,
    ///   and Triggers 2/3).
    ///
    /// Combining `ok_mask` with `d_abs_g < +inf` also rejects `+inf` on any non-empty lane.
    #[inline]
    #[target_feature(enable = "avx512f,avx512dq,avx512vl")]
    fn fast_lin_quad(
        &self,
        p: __m512d,
        s: __m512d,
        d_masked: __m512d,
        km: __mmask8,
    ) -> (__mmask8, __m512d) {
        let m = max_pd_512(
            _mm512_and_pd(p, self.abs_mask),
            _mm512_and_pd(s, self.abs_mask),
        );
        let d_abs_g = _mm512_and_pd(d_masked, self.abs_g_mask);
        let lin_ok = mask_cmp_pd_mask_512::<_CMP_LE_OQ>(km, m, _mm512_mul_pd(self.r, d_abs_g));
        (lin_ok | !km, d_abs_g)
    }
}

/// Secondary squared-guard / exact-fallback check over an 8-bin block for out-of-place subtraction.
#[cold]
#[inline(never)]
fn check_8bins_cancellation_fallback(
    parent: &[HistBin; 8],
    sibling: &[HistBin; 8],
    diff: &[HistBin; 8],
    dc: &[u32; 8],
) -> bool {
    for k in 0..8 {
        if dc[k] != 0 && check_bin_cancellation(parent[k], sibling[k], diff[k]) {
            return true;
        }
    }
    false
}

/// Secondary squared-guard / exact-fallback check over a 4-bin quad for in-place subtraction
/// before overwriting `parent`.
#[cold]
#[inline(never)]
#[target_feature(enable = "avx512f,avx512dq,avx512vl")]
fn check_4bins_cancellation_fallback(
    parent: &[HistBin; 4],
    sibling: &[HistBin; 4],
    d_quad: __m512d,
    dc: [u32; 4],
) -> bool {
    let mut diff = [HistBin::zero(); 4];
    store_hist_quad(&mut diff, d_quad);
    for k in 0..4 {
        if dc[k] != 0 && check_bin_cancellation(parent[k], sibling[k], diff[k]) {
            return true;
        }
    }
    false
}

/// Out-of-place guarded AVX-512 histogram subtraction (`dst = parent - built`).
///
/// Streams 8 bins per iteration (2 ZMM quads) with zero-shuffle `EXPAND_4_TO_8` mask expansion,
/// fused `_mm512_maskz_sub_pd` subtraction + ghost-bin zeroing, 8-wide `fast_lin_quad`
/// cancellation fast-accept, and squared-guard + exact `sqrt()` cold fallback.
#[target_feature(enable = "avx512f,avx512dq,avx512vl")]
fn subtract_histograms_avx512_inner(
    parent_hist: &[HistBin],
    parent_counts: &[u32],
    built_hist: &[HistBin],
    built_counts: &[u32],
    dst_hist: &mut [HistBin],
    dst_counts: &mut [u32],
) -> Result<SubtractionStatus> {
    validate_counts_ge_avx512("subtract_histograms", parent_counts, built_counts)?;

    let g = SubtractGuardConstsAvx512::new();
    let mut needs_recompute = false;

    let (pc8, pcrem) = parent_counts.as_chunks::<8>();
    let (bc8, bcrem) = built_counts.as_chunks::<8>();
    let (dc8, dcrem) = dst_counts.as_chunks_mut::<8>();
    let (ph8, phrem) = parent_hist.as_chunks::<8>();
    let (bh8, bhrem) = built_hist.as_chunks::<8>();
    let (dh8, dhrem) = dst_hist.as_chunks_mut::<8>();

    let n_blk = pc8
        .len()
        .min(bc8.len())
        .min(dc8.len())
        .min(ph8.len())
        .min(bh8.len())
        .min(dh8.len());
    let pc8 = &pc8[..n_blk];
    let bc8 = &bc8[..n_blk];
    let dc8 = &mut dc8[..n_blk];
    let ph8 = &ph8[..n_blk];
    let bh8 = &bh8[..n_blk];
    let dh8 = &mut dh8[..n_blk];

    // Phase 1: stream guarded 8-bin blocks while `needs_recompute == false`.
    let mut blk = 0usize;
    while blk < n_blk && !needs_recompute {
        let vp_cnt = load_u32x8(&pc8[blk]);
        let vb_cnt = load_u32x8(&bc8[blk]);
        let vd_cnt = _mm256_sub_epi32(vp_cnt, vb_cnt);
        store_u32x8(&mut dc8[blk], vd_cnt);

        let (d_quads, _) = dh8[blk].as_chunks_mut::<4>();
        let k_nz: __mmask8 = _mm256_cmpneq_epi32_mask(vd_cnt, g.zero_i);
        if k_nz == 0 {
            store_hist_quad(&mut d_quads[0], g.zero_pd);
            store_hist_quad(&mut d_quads[1], g.zero_pd);
            blk += 1;
            continue;
        }

        let km03: __mmask8 = EXPAND_4_TO_8[(k_nz & 0x0F) as usize];
        let km47: __mmask8 = EXPAND_4_TO_8[(k_nz >> 4) as usize];
        let (p_quads, _) = ph8[blk].as_chunks::<4>();
        let (s_quads, _) = bh8[blk].as_chunks::<4>();

        let p03 = load_hist_quad(&p_quads[0]);
        let s03 = load_hist_quad(&s_quads[0]);
        let d03 = _mm512_maskz_sub_pd(km03, p03, s03);
        store_hist_quad(&mut d_quads[0], d03);
        let (ok03, da03) = g.fast_lin_quad(p03, s03, d03, km03);

        let p47 = load_hist_quad(&p_quads[1]);
        let s47 = load_hist_quad(&s_quads[1]);
        let d47 = _mm512_maskz_sub_pd(km47, p47, s47);
        store_hist_quad(&mut d_quads[1], d47);
        let (ok47, da47) = g.fast_lin_quad(p47, s47, d47, km47);

        let max_d = max_pd_512(da03, da47);
        let fin_ok = cmp_pd_mask_512::<_CMP_LT_OQ>(max_d, g.inf);
        if (ok03 & ok47 & fin_ok) != 0xFF
            && check_8bins_cancellation_fallback(&ph8[blk], &bh8[blk], &dh8[blk], &dc8[blk])
        {
            needs_recompute = true;
        }
        blk += 1;
    }

    // Phase 2: once cancellation is flagged, finish remaining blocks without guard checks.
    while blk < n_blk {
        let vp_cnt = load_u32x8(&pc8[blk]);
        let vb_cnt = load_u32x8(&bc8[blk]);
        let vd_cnt = _mm256_sub_epi32(vp_cnt, vb_cnt);
        store_u32x8(&mut dc8[blk], vd_cnt);

        let (d_quads, _) = dh8[blk].as_chunks_mut::<4>();
        let k_nz: __mmask8 = _mm256_cmpneq_epi32_mask(vd_cnt, g.zero_i);
        if k_nz == 0 {
            store_hist_quad(&mut d_quads[0], g.zero_pd);
            store_hist_quad(&mut d_quads[1], g.zero_pd);
        } else {
            let km03: __mmask8 = EXPAND_4_TO_8[(k_nz & 0x0F) as usize];
            let km47: __mmask8 = EXPAND_4_TO_8[(k_nz >> 4) as usize];
            let (p_quads, _) = ph8[blk].as_chunks::<4>();
            let (s_quads, _) = bh8[blk].as_chunks::<4>();
            store_hist_quad(
                &mut d_quads[0],
                _mm512_maskz_sub_pd(
                    km03,
                    load_hist_quad(&p_quads[0]),
                    load_hist_quad(&s_quads[0]),
                ),
            );
            store_hist_quad(
                &mut d_quads[1],
                _mm512_maskz_sub_pd(
                    km47,
                    load_hist_quad(&p_quads[1]),
                    load_hist_quad(&s_quads[1]),
                ),
            );
        }
        blk += 1;
    }

    // Exact scalar tail for remaining `0..7` bins.
    for idx in 0..dcrem.len() {
        let dc = pcrem[idx] - bcrem[idx];
        dcrem[idx] = dc;
        if dc == 0 {
            dhrem[idx] = HistBin::zero();
        } else {
            let diff = HistBin::subtract(phrem[idx], bhrem[idx]);
            dhrem[idx] = diff;
            if !needs_recompute && check_bin_cancellation(phrem[idx], bhrem[idx], diff) {
                needs_recompute = true;
            }
        }
    }

    Ok(if needs_recompute {
        SubtractionStatus::NeedsRecompute
    } else {
        SubtractionStatus::Exact
    })
}

/// In-place guarded AVX-512 histogram subtraction (`parent_in_out -= built`).
#[target_feature(enable = "avx512f,avx512dq,avx512vl")]
fn subtract_histograms_in_place_avx512_inner(
    parent_hist: &mut [HistBin],
    parent_counts: &mut [u32],
    built_hist: &[HistBin],
    built_counts: &[u32],
) -> Result<SubtractionStatus> {
    validate_counts_ge_avx512("subtract_histograms_in_place", parent_counts, built_counts)?;

    let g = SubtractGuardConstsAvx512::new();
    let mut needs_recompute = false;

    let (pc8, pcrem) = parent_counts.as_chunks_mut::<8>();
    let (bc8, bcrem) = built_counts.as_chunks::<8>();
    let (ph8, phrem) = parent_hist.as_chunks_mut::<8>();
    let (bh8, bhrem) = built_hist.as_chunks::<8>();

    let n_blk = pc8.len().min(bc8.len()).min(ph8.len()).min(bh8.len());
    let pc8 = &mut pc8[..n_blk];
    let bc8 = &bc8[..n_blk];
    let ph8 = &mut ph8[..n_blk];
    let bh8 = &bh8[..n_blk];

    let mut blk = 0usize;
    while blk < n_blk && !needs_recompute {
        let vp_cnt = load_u32x8(&pc8[blk]);
        let vb_cnt = load_u32x8(&bc8[blk]);
        let vd_cnt = _mm256_sub_epi32(vp_cnt, vb_cnt);
        store_u32x8(&mut pc8[blk], vd_cnt);

        let (p_quads, _) = ph8[blk].as_chunks_mut::<4>();
        let k_nz: __mmask8 = _mm256_cmpneq_epi32_mask(vd_cnt, g.zero_i);
        if k_nz == 0 {
            store_hist_quad(&mut p_quads[0], g.zero_pd);
            store_hist_quad(&mut p_quads[1], g.zero_pd);
            blk += 1;
            continue;
        }

        let km03: __mmask8 = EXPAND_4_TO_8[(k_nz & 0x0F) as usize];
        let km47: __mmask8 = EXPAND_4_TO_8[(k_nz >> 4) as usize];
        let (s_quads, _) = bh8[blk].as_chunks::<4>();

        let p03 = load_hist_quad(&p_quads[0]);
        let s03 = load_hist_quad(&s_quads[0]);
        let d03 = _mm512_maskz_sub_pd(km03, p03, s03);
        let (ok03, da03) = g.fast_lin_quad(p03, s03, d03, km03);
        let fin03 = cmp_pd_mask_512::<_CMP_LT_OQ>(da03, g.inf);
        if (ok03 & fin03) != 0xFF {
            let dc_q = [pc8[blk][0], pc8[blk][1], pc8[blk][2], pc8[blk][3]];
            if check_4bins_cancellation_fallback(&p_quads[0], &s_quads[0], d03, dc_q) {
                needs_recompute = true;
            }
        }
        store_hist_quad(&mut p_quads[0], d03);

        let p47 = load_hist_quad(&p_quads[1]);
        let s47 = load_hist_quad(&s_quads[1]);
        let d47 = _mm512_maskz_sub_pd(km47, p47, s47);
        if !needs_recompute {
            let (ok47, da47) = g.fast_lin_quad(p47, s47, d47, km47);
            let fin47 = cmp_pd_mask_512::<_CMP_LT_OQ>(da47, g.inf);
            if (ok47 & fin47) != 0xFF {
                let dc_q = [pc8[blk][4], pc8[blk][5], pc8[blk][6], pc8[blk][7]];
                if check_4bins_cancellation_fallback(&p_quads[1], &s_quads[1], d47, dc_q) {
                    needs_recompute = true;
                }
            }
        }
        store_hist_quad(&mut p_quads[1], d47);

        blk += 1;
    }

    while blk < n_blk {
        let vp_cnt = load_u32x8(&pc8[blk]);
        let vb_cnt = load_u32x8(&bc8[blk]);
        let vd_cnt = _mm256_sub_epi32(vp_cnt, vb_cnt);
        store_u32x8(&mut pc8[blk], vd_cnt);

        let (p_quads, _) = ph8[blk].as_chunks_mut::<4>();
        let k_nz: __mmask8 = _mm256_cmpneq_epi32_mask(vd_cnt, g.zero_i);
        if k_nz == 0 {
            store_hist_quad(&mut p_quads[0], g.zero_pd);
            store_hist_quad(&mut p_quads[1], g.zero_pd);
        } else {
            let km03: __mmask8 = EXPAND_4_TO_8[(k_nz & 0x0F) as usize];
            let km47: __mmask8 = EXPAND_4_TO_8[(k_nz >> 4) as usize];
            let (s_quads, _) = bh8[blk].as_chunks::<4>();
            let d03 = _mm512_maskz_sub_pd(
                km03,
                load_hist_quad(&p_quads[0]),
                load_hist_quad(&s_quads[0]),
            );
            store_hist_quad(&mut p_quads[0], d03);
            let d47 = _mm512_maskz_sub_pd(
                km47,
                load_hist_quad(&p_quads[1]),
                load_hist_quad(&s_quads[1]),
            );
            store_hist_quad(&mut p_quads[1], d47);
        }
        blk += 1;
    }

    for idx in 0..pcrem.len() {
        let dc = pcrem[idx] - bcrem[idx];
        pcrem[idx] = dc;
        if dc == 0 {
            phrem[idx] = HistBin::zero();
        } else {
            let orig_p = phrem[idx];
            let diff = HistBin::subtract(orig_p, bhrem[idx]);
            phrem[idx] = diff;
            if !needs_recompute && check_bin_cancellation(orig_p, bhrem[idx], diff) {
                needs_recompute = true;
            }
        }
    }

    Ok(if needs_recompute {
        SubtractionStatus::NeedsRecompute
    } else {
        SubtractionStatus::Exact
    })
}

/// Safe runtime-dispatched single-entry AVX-512 unconstrained numerical split scanner.
#[inline]
#[allow(unsafe_code, clippy::too_many_arguments)]
pub(crate) fn scan_unconstrained_numerical_split_avx512(
    hist: &[HistBin],
    counts: &[u32],
    start_t: usize,
    k_fin: usize,
    parent_sum: HistBin,
    parent_count: u32,
    parent_gain: f64,
    gain_threshold: f64,
    min_child_samples: u32,
    min_child_weight: f64,
    reg_lambda: f64,
) -> Option<UnconstrainedSplitWinner> {
    debug_assert!(
        is_avx512_available(),
        "AVX-512 unconstrained split scanner requires runtime avx512f+avx512dq+avx512vl support"
    );
    // SAFETY: Runtime support for `avx512f+avx512dq+avx512vl` on `x86_64` was verified by
    // `KernelBackend::resolve` via `is_avx512_available()` (`is_x86_feature_detected!`) in
    // `histogram::scan_unconstrained_numerical_split` prior to invoking this `pub(crate)` entry.
    unsafe {
        scan_unconstrained_numerical_split_avx512_inner(
            hist,
            counts,
            start_t,
            k_fin,
            parent_sum,
            parent_count,
            parent_gain,
            gain_threshold,
            min_child_samples,
            min_child_weight,
            reg_lambda,
        )
    }
}

/// Safe runtime-dispatched AVX-512 histogram merge entry point.
#[inline]
#[allow(unsafe_code)]
pub(crate) fn merge_histograms_avx512(
    dst_hist: &mut [HistBin],
    dst_counts: &mut [u32],
    src_hist: &[HistBin],
    src_counts: &[u32],
) -> Result<()> {
    assert!(
        is_avx512_available(),
        "AVX-512 histogram merge requires runtime avx512f+avx512dq+avx512vl support"
    );
    // SAFETY: Runtime support for avx512f+avx512dq+avx512vl on x86_64 was verified immediately
    // above via `is_avx512_available()` (`is_x86_feature_detected!`).
    unsafe { merge_histograms_avx512_inner(dst_hist, dst_counts, src_hist, src_counts) }
}

/// Safe runtime-dispatched out-of-place guarded AVX-512 histogram subtraction entry point.
#[inline]
#[allow(unsafe_code)]
pub(crate) fn subtract_histograms_avx512(
    parent_hist: &[HistBin],
    parent_counts: &[u32],
    built_hist: &[HistBin],
    built_counts: &[u32],
    dst_hist: &mut [HistBin],
    dst_counts: &mut [u32],
) -> Result<SubtractionStatus> {
    assert!(
        is_avx512_available(),
        "AVX-512 histogram subtraction requires runtime avx512f+avx512dq+avx512vl support"
    );
    // SAFETY: Runtime support for avx512f+avx512dq+avx512vl on x86_64 was verified immediately
    // above via `is_avx512_available()` (`is_x86_feature_detected!`).
    unsafe {
        subtract_histograms_avx512_inner(
            parent_hist,
            parent_counts,
            built_hist,
            built_counts,
            dst_hist,
            dst_counts,
        )
    }
}

/// Safe runtime-dispatched in-place guarded AVX-512 histogram subtraction entry point.
#[inline]
#[allow(unsafe_code)]
pub(crate) fn subtract_histograms_in_place_avx512(
    parent_hist: &mut [HistBin],
    parent_counts: &mut [u32],
    built_hist: &[HistBin],
    built_counts: &[u32],
) -> Result<SubtractionStatus> {
    assert!(
        is_avx512_available(),
        "AVX-512 in-place histogram subtraction requires runtime avx512f+avx512dq+avx512vl support"
    );
    // SAFETY: Runtime support for avx512f+avx512dq+avx512vl on x86_64 was verified immediately
    // above via `is_avx512_available()` (`is_x86_feature_detected!`).
    unsafe {
        subtract_histograms_in_place_avx512_inner(
            parent_hist,
            parent_counts,
            built_hist,
            built_counts,
        )
    }
}

// ============================================================================
// Risk L2: 2-Op Unsigned Integer Max-Abs Finiteness Scan (`AVX-512F`, zero sNaN traps)
// ============================================================================

#[inline]
#[target_feature(enable = "avx512f,avx512dq,avx512vl")]
#[allow(unsafe_code)]
fn load_f32_bits_x16_512(chunk: &[f32; 16]) -> __m512i {
    let ptr = core::ptr::from_ref(chunk).cast::<i32>();
    // SAFETY: `chunk` is a live shared reference to `[f32; 16]` (64 contiguous initialized bytes
    // with full 64B provenance); `_mm512_loadu_epi32` imposes no 64-byte alignment requirement.
    unsafe { _mm512_loadu_epi32(ptr) }
}

#[inline]
#[target_feature(enable = "avx512f,avx512dq,avx512vl")]
#[allow(unsafe_code)]
fn load_f64_bits_x8_512(chunk: &[f64; 8]) -> __m512i {
    let ptr = core::ptr::from_ref(chunk).cast::<i32>();
    // SAFETY: `chunk` is a live shared reference to `[f64; 8]` (64 contiguous initialized bytes
    // with full 64B provenance); `_mm512_loadu_epi32` imposes no 64-byte alignment requirement.
    unsafe { _mm512_loadu_epi32(ptr) }
}

#[inline]
#[target_feature(enable = "avx512f,avx512dq,avx512vl")]
#[allow(unsafe_code)]
fn store_u32_x16_512(dst: &mut [u32; 16], v: __m512i) {
    let ptr = core::ptr::from_mut(dst).cast::<i32>();
    // SAFETY: `dst` is a live exclusive reference to `[u32; 16]` (64 contiguous writable bytes
    // with full 64B provenance); `_mm512_storeu_epi32` imposes no 64-byte alignment requirement.
    unsafe { _mm512_storeu_epi32(ptr, v) };
}

#[inline]
#[target_feature(enable = "avx512f,avx512dq,avx512vl")]
#[allow(unsafe_code)]
fn store_u64_x8_512(dst: &mut [u64; 8], v: __m512i) {
    let ptr = core::ptr::from_mut(dst).cast::<i32>();
    // SAFETY: `dst` is a live exclusive reference to `[u64; 8]` (64 contiguous writable bytes
    // with full 64B provenance); `_mm512_storeu_epi32` imposes no 64-byte alignment requirement.
    unsafe { _mm512_storeu_epi32(ptr, v) };
}

#[inline]
#[target_feature(enable = "avx512f,avx512dq,avx512vl")]
fn max_epu32_512(a: __m512i, b: __m512i) -> __m512i {
    #[cfg(not(miri))]
    {
        _mm512_max_epu32(a, b)
    }
    #[cfg(miri)]
    {
        let mut va = [0u32; 16];
        let mut vb = [0u32; 16];
        store_u32_x16_512(&mut va, a);
        store_u32_x16_512(&mut vb, b);
        for i in 0..16 {
            if vb[i] > va[i] {
                va[i] = vb[i];
            }
        }
        let ptr = core::ptr::from_ref(&va).cast::<i32>();
        // SAFETY: `va` is a live `[u32; 16]` (64 initialized bytes, full 64B provenance).
        #[allow(unsafe_code)]
        unsafe {
            _mm512_loadu_epi32(ptr)
        }
    }
}

#[inline]
#[target_feature(enable = "avx512f,avx512dq,avx512vl")]
fn max_epu64_512(a: __m512i, b: __m512i) -> __m512i {
    #[cfg(not(miri))]
    {
        _mm512_max_epu64(a, b)
    }
    #[cfg(miri)]
    {
        let mut va = [0u64; 8];
        let mut vb = [0u64; 8];
        store_u64_x8_512(&mut va, a);
        store_u64_x8_512(&mut vb, b);
        for i in 0..8 {
            if vb[i] > va[i] {
                va[i] = vb[i];
            }
        }
        let ptr = core::ptr::from_ref(&va).cast::<i32>();
        // SAFETY: `va` is a live `[u64; 8]` (64 initialized bytes, full 64B provenance).
        #[allow(unsafe_code)]
        unsafe {
            _mm512_loadu_epi32(ptr)
        }
    }
}

#[target_feature(enable = "avx512f,avx512dq,avx512vl")]
fn block_all_finite_f32_avx512_inner(values: &[f32]) -> bool {
    const ABS_MASK_F32: i32 = 0x7FFF_FFFF;
    const MAX_FINITE_F32: u32 = 0x7F7F_FFFF;

    let mask = _mm512_set1_epi32(ABS_MASK_F32);
    let mut m0 = _mm512_setzero_si512();
    let mut m1 = _mm512_setzero_si512();
    let mut m2 = _mm512_setzero_si512();
    let mut m3 = _mm512_setzero_si512();

    let (chunks64, rem64) = values.as_chunks::<64>();
    for c in chunks64 {
        let v0 = _mm512_and_si512(load_f32_bits_x16_512((&c[0..16]).try_into().unwrap()), mask);
        let v1 = _mm512_and_si512(
            load_f32_bits_x16_512((&c[16..32]).try_into().unwrap()),
            mask,
        );
        let v2 = _mm512_and_si512(
            load_f32_bits_x16_512((&c[32..48]).try_into().unwrap()),
            mask,
        );
        let v3 = _mm512_and_si512(
            load_f32_bits_x16_512((&c[48..64]).try_into().unwrap()),
            mask,
        );
        m0 = max_epu32_512(m0, v0);
        m1 = max_epu32_512(m1, v1);
        m2 = max_epu32_512(m2, v2);
        m3 = max_epu32_512(m3, v3);
    }

    let (chunks16, tail) = rem64.as_chunks::<16>();
    for c in chunks16 {
        let v = _mm512_and_si512(load_f32_bits_x16_512(c), mask);
        m0 = max_epu32_512(m0, v);
    }

    let m = max_epu32_512(max_epu32_512(m0, m1), max_epu32_512(m2, m3));
    let mut lanes = [0u32; 16];
    store_u32_x16_512(&mut lanes, m);
    for lane in lanes {
        if lane > MAX_FINITE_F32 {
            return false;
        }
    }
    tail.iter()
        .all(|&v| (v.to_bits() & 0x7FFF_FFFF) <= MAX_FINITE_F32)
}

#[target_feature(enable = "avx512f,avx512dq,avx512vl")]
fn block_all_finite_f64_avx512_inner(values: &[f64]) -> bool {
    const ABS_MASK_F64: i64 = 0x7FFF_FFFF_FFFF_FFFF_u64 as i64;
    const MAX_FINITE_F64: u64 = 0x7FEF_FFFF_FFFF_FFFF;

    let mask = _mm512_set1_epi64(ABS_MASK_F64);
    let mut m0 = _mm512_setzero_si512();
    let mut m1 = _mm512_setzero_si512();
    let mut m2 = _mm512_setzero_si512();
    let mut m3 = _mm512_setzero_si512();

    let (chunks32, rem32) = values.as_chunks::<32>();
    for c in chunks32 {
        let v0 = _mm512_and_si512(load_f64_bits_x8_512((&c[0..8]).try_into().unwrap()), mask);
        let v1 = _mm512_and_si512(load_f64_bits_x8_512((&c[8..16]).try_into().unwrap()), mask);
        let v2 = _mm512_and_si512(load_f64_bits_x8_512((&c[16..24]).try_into().unwrap()), mask);
        let v3 = _mm512_and_si512(load_f64_bits_x8_512((&c[24..32]).try_into().unwrap()), mask);
        m0 = max_epu64_512(m0, v0);
        m1 = max_epu64_512(m1, v1);
        m2 = max_epu64_512(m2, v2);
        m3 = max_epu64_512(m3, v3);
    }

    let (chunks8, tail) = rem32.as_chunks::<8>();
    for c in chunks8 {
        let v = _mm512_and_si512(load_f64_bits_x8_512(c), mask);
        m0 = max_epu64_512(m0, v);
    }

    let m = max_epu64_512(max_epu64_512(m0, m1), max_epu64_512(m2, m3));
    let mut lanes = [0u64; 8];
    store_u64_x8_512(&mut lanes, m);
    for lane in lanes {
        if lane > MAX_FINITE_F64 {
            return false;
        }
    }
    tail.iter().all(|&v| v.is_finite())
}

/// Safe runtime-dispatched AVX-512 `f32` finiteness scan over a block.
#[inline]
#[allow(unsafe_code)]
pub(crate) fn block_all_finite_f32_avx512(values: &[f32]) -> bool {
    assert!(is_avx512_available());
    // SAFETY: Runtime `avx512f+dq+vl` support was verified by the immediately preceding `assert!`.
    unsafe { block_all_finite_f32_avx512_inner(values) }
}

/// Safe runtime-dispatched AVX-512 `f64` finiteness scan over a block.
#[inline]
#[allow(unsafe_code)]
pub(crate) fn block_all_finite_f64_avx512(values: &[f64]) -> bool {
    assert!(is_avx512_available());
    // SAFETY: Runtime `avx512f+dq+vl` support was verified by the immediately preceding `assert!`.
    unsafe { block_all_finite_f64_avx512_inner(values) }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::error::ArborError;
    use crate::kernels::histogram::{
        KernelBackend, merge_histograms, scan_unconstrained_numerical_split, subtract_histograms,
        subtract_histograms_in_place,
    };
    use crate::partition::is_avx2_available;
    use crate::rng::SplitMix64;

    /// Independent brute-force split-scan oracle computing exact prefix sum `sum_{b=0..=t}`
    /// AND exact brute-force suffix sum `sum_{b=(t+1)..k_fin}` from scratch for every threshold
    /// `t` — zero `parent - left` subtraction shortcut, zero shared helper calls (`AGENTS.md` §4).
    #[allow(clippy::too_many_arguments)]
    fn independent_bruteforce_suffix_split_oracle(
        hist: &[HistBin],
        counts: &[u32],
        k_fin: usize,
        parent_count: u32,
        parent_gain: f64,
        gain_threshold: f64,
        min_child_samples: u32,
        min_child_weight: f64,
        reg_lambda: f64,
    ) -> Option<UnconstrainedSplitWinner> {
        if k_fin <= 1 || k_fin > usize::from(u16::MAX) + 1 {
            return None;
        }
        let eff_min_samples = min_child_samples.max(1);
        if parent_count
            .checked_sub(eff_min_samples)
            .is_none_or(|rem| rem < eff_min_samples)
        {
            return None;
        }

        let mut best: Option<UnconstrainedSplitWinner> = None;
        let mut best_gain = gain_threshold;

        for t in 0..(k_fin - 1) {
            if counts[t] == 0 {
                continue;
            }
            // Exact prefix sum `0..=t` over non-empty bins.
            let mut l_grad = 0.0_f64;
            let mut l_hess = 0.0_f64;
            let mut l_cnt = 0u32;
            for b in 0..=t {
                if counts[b] > 0 {
                    l_grad += hist[b].sum_grad;
                    l_hess += hist[b].sum_hess;
                    l_cnt = l_cnt.saturating_add(counts[b]);
                }
            }
            if l_cnt < eff_min_samples {
                continue;
            }
            let Some(r_cnt) = parent_count.checked_sub(l_cnt) else {
                break;
            };
            if r_cnt < eff_min_samples {
                break;
            }

            // Exact brute-force suffix sum `(t+1)..k_fin` over non-empty bins (ZERO subtraction).
            let mut r_grad = 0.0_f64;
            let mut r_hess = 0.0_f64;
            for b in (t + 1)..k_fin {
                if counts[b] > 0 {
                    r_grad += hist[b].sum_grad;
                    r_hess += hist[b].sum_hess;
                }
            }

            if !(l_grad.is_finite()
                && l_hess.is_finite()
                && l_hess > 0.0
                && l_hess >= min_child_weight
                && r_grad.is_finite()
                && r_hess.is_finite()
                && r_hess > 0.0
                && r_hess >= min_child_weight)
            {
                continue;
            }

            let dl = l_hess + reg_lambda;
            let dr = r_hess + reg_lambda;
            let g = (l_grad * l_grad) / dl + (r_grad * r_grad) / dr - parent_gain;
            if g > best_gain
                && g.is_finite()
                && ((dl >= 1.0 && dr >= 1.0)
                    || ((-l_grad / dl).is_finite() && (-r_grad / dr).is_finite()))
            {
                best_gain = g;
                best = Some(UnconstrainedSplitWinner {
                    gain: g,
                    threshold_bin: t as u16,
                    left_count: l_cnt,
                    left_sum: HistBin {
                        sum_grad: l_grad,
                        sum_hess: l_hess,
                    },
                    right_sum: HistBin {
                        sum_grad: r_grad,
                        sum_hess: r_hess,
                    },
                });
            }
        }

        best
    }

    /// Independent exact 3-trigger cancellation oracle without calling `check_bin_cancellation`.
    fn independent_exact_cancellation_oracle(
        parent: HistBin,
        built: HistBin,
        diff: HistBin,
    ) -> bool {
        const R: f64 = 1_048_576.0;
        let dg = diff.sum_grad;
        let dh = diff.sum_hess;
        if !dg.is_finite() || !dh.is_finite() || dh < 0.0 {
            return true;
        }
        if parent.sum_hess > 0.0 && parent.sum_hess > R * dh {
            return true;
        }
        let mg = parent.sum_grad.abs().max(built.sum_grad.abs());
        mg > R * dg.abs().max(dh.max(0.0).sqrt())
    }

    fn assert_winner_bit_exact(
        lhs: Option<UnconstrainedSplitWinner>,
        rhs: Option<UnconstrainedSplitWinner>,
        ctx: &str,
    ) {
        match (lhs, rhs) {
            (None, None) => {}
            (Some(a), Some(b)) => {
                assert_eq!(a.gain.to_bits(), b.gain.to_bits(), "{ctx}: gain.to_bits()");
                assert_eq!(a.threshold_bin, b.threshold_bin, "{ctx}: threshold_bin");
                assert_eq!(a.left_count, b.left_count, "{ctx}: left_count");
                assert_eq!(
                    a.left_sum.sum_grad.to_bits(),
                    b.left_sum.sum_grad.to_bits(),
                    "{ctx}: left_sum.sum_grad"
                );
                assert_eq!(
                    a.left_sum.sum_hess.to_bits(),
                    b.left_sum.sum_hess.to_bits(),
                    "{ctx}: left_sum.sum_hess"
                );
                assert_eq!(
                    a.right_sum.sum_grad.to_bits(),
                    b.right_sum.sum_grad.to_bits(),
                    "{ctx}: right_sum.sum_grad"
                );
                assert_eq!(
                    a.right_sum.sum_hess.to_bits(),
                    b.right_sum.sum_hess.to_bits(),
                    "{ctx}: right_sum.sum_hess"
                );
            }
            (l, r) => panic!("{ctx}: winner mismatch: lhs={l:?}, rhs={r:?}"),
        }
    }

    #[allow(clippy::too_many_arguments)]
    fn assert_split_all_backends_zero_ulp(
        hist: &[HistBin],
        counts: &[u32],
        k_fin: usize,
        parent_sum: HistBin,
        parent_count: u32,
        parent_gain: f64,
        gain_threshold: f64,
        min_child_samples: u32,
        min_child_weight: f64,
        reg_lambda: f64,
        ctx: &str,
    ) -> Option<UnconstrainedSplitWinner> {
        let scalar = scan_unconstrained_numerical_split(
            hist,
            counts,
            k_fin,
            parent_sum,
            parent_count,
            parent_gain,
            gain_threshold,
            min_child_samples,
            min_child_weight,
            reg_lambda,
            KernelBackend::Scalar,
        )
        .unwrap();
        let auto = scan_unconstrained_numerical_split(
            hist,
            counts,
            k_fin,
            parent_sum,
            parent_count,
            parent_gain,
            gain_threshold,
            min_child_samples,
            min_child_weight,
            reg_lambda,
            KernelBackend::Auto,
        )
        .unwrap();
        assert_winner_bit_exact(scalar, auto, &format!("{ctx} (Auto vs Scalar)"));

        if is_avx2_available() {
            let avx2 = scan_unconstrained_numerical_split(
                hist,
                counts,
                k_fin,
                parent_sum,
                parent_count,
                parent_gain,
                gain_threshold,
                min_child_samples,
                min_child_weight,
                reg_lambda,
                KernelBackend::Avx2,
            )
            .unwrap();
            assert_winner_bit_exact(scalar, avx2, &format!("{ctx} (Avx2 vs Scalar)"));
        }
        if is_avx512_available() {
            let avx512 = scan_unconstrained_numerical_split(
                hist,
                counts,
                k_fin,
                parent_sum,
                parent_count,
                parent_gain,
                gain_threshold,
                min_child_samples,
                min_child_weight,
                reg_lambda,
                KernelBackend::Avx512,
            )
            .unwrap();
            assert_winner_bit_exact(scalar, avx512, &format!("{ctx} (Avx512 vs Scalar)"));
            if is_avx2_available() {
                let avx2 = scan_unconstrained_numerical_split(
                    hist,
                    counts,
                    k_fin,
                    parent_sum,
                    parent_count,
                    parent_gain,
                    gain_threshold,
                    min_child_samples,
                    min_child_weight,
                    reg_lambda,
                    KernelBackend::Avx2,
                )
                .unwrap();
                assert_winner_bit_exact(avx2, avx512, &format!("{ctx} (Avx512 vs Avx2)"));
            }
        }
        scalar
    }

    #[test]
    fn split_scan_avx512_zero_ulp_vs_bruteforce_suffix_oracle_and_k_fin_grid() {
        let mut rng = SplitMix64::new(0x512A_B0C1_2026_0001);
        let k_grid: &[usize] = &[2, 3, 4, 7, 8, 9, 15, 16, 17, 63, 64, 65, 255, 256];

        // 1. Exact-dyadic integer bins: zero floating-point rounding drift, so `Scalar == Avx2 ==
        //    Avx512 == independent_bruteforce_suffix_split_oracle` bit-for-bit (0-ULP)!
        for &k_fin in k_grid {
            for sparse_mode in 0..3 {
                let mut hist = vec![HistBin::zero(); k_fin];
                let mut counts = vec![0u32; k_fin];
                let mut psum = HistBin::zero();
                let mut pcnt = 0u32;

                for b in 0..k_fin {
                    let is_empty = match sparse_mode {
                        0 => false,                                       // dense octuples
                        1 => b % 3 == 1 && b + 1 < k_fin,                 // sparse holes
                        _ => (b % 8 == 0 || b % 8 == 7) && b + 2 < k_fin, // octuple-edge holes
                    };
                    if is_empty {
                        continue;
                    }
                    let c = ((rng.next_u64() % 5) + 1) as u32;
                    let gi = ((rng.next_u64() % 33) as i64) - 16;
                    let hi = ((rng.next_u64() % 16) + 1) as i64;
                    hist[b] = HistBin {
                        sum_grad: (gi as f64) * 0.25,
                        sum_hess: (hi as f64) * 0.25,
                    };
                    counts[b] = c;
                    psum.add_assign(hist[b]);
                    pcnt += c;
                }

                let reg_lambda = if k_fin % 2 == 0 { 1.0 } else { 0.0 };
                let min_child_samples = ((k_fin as u32) % 3) + 1;
                let min_child_weight = if sparse_mode == 2 { 1.5 } else { 0.0 };
                let parent_gain = if psum.sum_hess + reg_lambda > 0.0 {
                    (psum.sum_grad * psum.sum_grad) / (psum.sum_hess + reg_lambda)
                } else {
                    0.0
                };

                let ctx = format!("dyadic k_fin={k_fin} sparse={sparse_mode}");
                let w = assert_split_all_backends_zero_ulp(
                    &hist,
                    &counts,
                    k_fin,
                    psum,
                    pcnt,
                    parent_gain,
                    0.0,
                    min_child_samples,
                    min_child_weight,
                    reg_lambda,
                    &ctx,
                );
                let oracle = independent_bruteforce_suffix_split_oracle(
                    &hist,
                    &counts,
                    k_fin,
                    pcnt,
                    parent_gain,
                    0.0,
                    min_child_samples,
                    min_child_weight,
                    reg_lambda,
                );
                assert_winner_bit_exact(w, oracle, &format!("{ctx} vs brute-force suffix oracle"));
            }
        }
    }

    #[test]
    fn split_scan_avx512_adversarial_scales_ties_cancellation_subnormal_and_nan() {
        let mut rng = SplitMix64::new(0x512A_D7E5_2026_0002);

        // 1. Exact intra-vector ties across all 8 lanes of an AVX-512 octuple and across
        //    the octuple boundary (lanes 0..=15 all yielding identical gain).
        {
            let k_fin = 18;
            let mut hist = vec![HistBin::zero(); k_fin];
            let mut counts = vec![1u32; k_fin];
            hist[0] = HistBin {
                sum_grad: 4.0,
                sum_hess: 2.0,
            };
            // Bins 1..17 have (0, 0) grad/hess with non-zero counts, so every threshold t in 0..=16
            // yields identical left=(4, 2) and right=(-4, 2) -> earliest bin 0 MUST win.
            hist[k_fin - 1] = HistBin {
                sum_grad: -4.0,
                sum_hess: 2.0,
            };
            counts[5] = 0; // interspersed empty bin inside first octuple
            counts[9] = 0; // interspersed empty bin inside second octuple
            let psum = HistBin {
                sum_grad: 0.0,
                sum_hess: 4.0,
            };
            let pcnt: u32 = counts.iter().sum();
            let w = assert_split_all_backends_zero_ulp(
                &hist,
                &counts,
                k_fin,
                psum,
                pcnt,
                0.0,
                0.0,
                1,
                0.0,
                1.0,
                "intra-octuple exact tie",
            );
            let oracle = independent_bruteforce_suffix_split_oracle(
                &hist, &counts, k_fin, pcnt, 0.0, 0.0, 1, 0.0, 1.0,
            );
            assert_winner_bit_exact(w, oracle, "intra-octuple exact tie vs oracle");
            assert_eq!(w.unwrap().threshold_bin, 0);

            // Also test tie where winning lane is lane 3 of octuple 0 (bins 3, 4, 5, 6, 7 tie).
            let mut hist2 = vec![HistBin::zero(); 16];
            let counts2 = vec![1u32; 16];
            hist2[0] = HistBin {
                sum_grad: 1.0,
                sum_hess: 1.0,
            };
            hist2[3] = HistBin {
                sum_grad: 8.0,
                sum_hess: 1.0,
            };
            hist2[15] = HistBin {
                sum_grad: -9.0,
                sum_hess: 2.0,
            };
            let psum2 = HistBin {
                sum_grad: 0.0,
                sum_hess: 4.0,
            };
            let w2 = assert_split_all_backends_zero_ulp(
                &hist2,
                &counts2,
                16,
                psum2,
                16,
                0.0,
                0.0,
                1,
                0.0,
                1.0,
                "mid-octuple exact tie at lane 3",
            );
            let o2 = independent_bruteforce_suffix_split_oracle(
                &hist2, &counts2, 16, 16, 0.0, 0.0, 1, 0.0, 1.0,
            );
            assert_winner_bit_exact(w2, o2, "mid-octuple exact tie vs oracle");
            assert_eq!(w2.unwrap().threshold_bin, 3);
        }

        // 2. Extreme target/weight scales `1e-50..1e13` across non-8-aligned `k_fin`.
        for &scale in &[1e-50_f64, 1e-9, 1.0, 1e8, 1e13] {
            for &k_fin in &[9usize, 17, 65] {
                let mut hist = vec![HistBin::zero(); k_fin];
                let mut counts = vec![0u32; k_fin];
                let mut psum = HistBin::zero();
                let mut pcnt = 0u32;
                for b in 0..k_fin {
                    let g = if b < k_fin / 2 {
                        scale * (1.0 + (rng.next_u64() % 10) as f64 * 0.1)
                    } else {
                        -scale * (1.0 + (rng.next_u64() % 10) as f64 * 0.1)
                    };
                    let h = scale * (0.5 + (rng.next_u64() % 10) as f64 * 0.1);
                    hist[b] = HistBin {
                        sum_grad: g,
                        sum_hess: h,
                    };
                    counts[b] = 2;
                    psum.add_assign(hist[b]);
                    pcnt += 2;
                }
                let reg_lambda = scale * 1e-2;
                let parent_gain = (psum.sum_grad * psum.sum_grad) / (psum.sum_hess + reg_lambda);
                let ctx = format!("scale={scale:e} k_fin={k_fin}");
                let w = assert_split_all_backends_zero_ulp(
                    &hist,
                    &counts,
                    k_fin,
                    psum,
                    pcnt,
                    parent_gain,
                    0.0,
                    1,
                    0.0,
                    reg_lambda,
                    &ctx,
                );
                let oracle = independent_bruteforce_suffix_split_oracle(
                    &hist,
                    &counts,
                    k_fin,
                    pcnt,
                    parent_gain,
                    0.0,
                    1,
                    0.0,
                    reg_lambda,
                );
                assert!(w.is_some() && oracle.is_some(), "{ctx}: expected winner");
                let (wa, wo) = (w.unwrap(), oracle.unwrap());
                assert_eq!(wa.threshold_bin, wo.threshold_bin, "{ctx}: threshold_bin");
                let rel_err = (wa.gain - wo.gain).abs() / wo.gain.abs().max(1e-300);
                assert!(
                    rel_err <= 1e-11,
                    "{ctx}: gain drift vs brute-force suffix oracle: {rel_err:e}"
                );
            }
        }

        // 3. `+2^40 / 1.0 / -2^40` catastrophic cancellation across an octuple boundary:
        //    forces exact suffix fallback inside AVX-512 and MUST match the brute-force suffix
        //    oracle bit-for-bit (0-ULP)!
        {
            const BIG: f64 = (1u64 << 40) as f64;
            let k_fin = 17;
            let mut hist = vec![HistBin::zero(); k_fin];
            let counts = vec![2u32; k_fin];
            hist[0] = HistBin {
                sum_grad: BIG,
                sum_hess: BIG,
            };
            hist[1] = HistBin {
                sum_grad: 1.0,
                sum_hess: 1.0,
            };
            hist[2] = HistBin {
                sum_grad: -BIG,
                sum_hess: 1.0,
            };
            for (b, slot) in hist.iter_mut().enumerate().skip(3) {
                *slot = HistBin {
                    sum_grad: if b < 11 { 2.0 } else { -2.0 },
                    sum_hess: 0.5,
                };
            }
            let mut psum = HistBin::zero();
            for &h in &hist {
                psum.add_assign(h);
            }
            let pcnt: u32 = counts.iter().sum();
            let pg = (psum.sum_grad * psum.sum_grad) / (psum.sum_hess + 1.0);
            let w = assert_split_all_backends_zero_ulp(
                &hist,
                &counts,
                k_fin,
                psum,
                pcnt,
                pg,
                0.0,
                1,
                0.0,
                1.0,
                "+2^40 / 1.0 / -2^40 cancellation",
            );
            let oracle = independent_bruteforce_suffix_split_oracle(
                &hist, &counts, k_fin, pcnt, pg, 0.0, 1, 0.0, 1.0,
            );
            assert_winner_bit_exact(
                w,
                oracle,
                "+2^40 / 1.0 / -2^40 vs brute-force suffix oracle",
            );
        }

        // 4. Subnormal `dl < 1.0` leaf-weight overflow vector inside a 9-bin octuple + tail.
        {
            let mut hist_ok = vec![
                HistBin {
                    sum_grad: 1e-160,
                    sum_hess: 1e-320,
                };
                9
            ];
            hist_ok[8] = HistBin {
                sum_grad: -1.0,
                sum_hess: 1.0,
            };
            let cnt = [1u32; 9];
            let mut psum_ok = HistBin::zero();
            for &h in &hist_ok {
                psum_ok.add_assign(h);
            }
            let w_ok = assert_split_all_backends_zero_ulp(
                &hist_ok,
                &cnt,
                9,
                psum_ok,
                9,
                0.0,
                0.0,
                1,
                0.0,
                0.0,
                "subnormal dl finite leaf weight (9 bins)",
            );
            let o_ok = independent_bruteforce_suffix_split_oracle(
                &hist_ok, &cnt, 9, 9, 0.0, 0.0, 1, 0.0, 0.0,
            );
            assert!(w_ok.is_some());
            assert_winner_bit_exact(w_ok, o_ok, "subnormal dl finite vs oracle");

            // Overflowing leaf weight (-gl / dl == -inf) MUST be rejected across all backends.
            let mut hist_ov = vec![
                HistBin {
                    sum_grad: 1e-10,
                    sum_hess: 1e-320,
                };
                9
            ];
            hist_ov[8] = HistBin {
                sum_grad: -1.0,
                sum_hess: 1.0,
            };
            let mut psum_ov = HistBin::zero();
            for &h in &hist_ov {
                psum_ov.add_assign(h);
            }
            let w_ov = assert_split_all_backends_zero_ulp(
                &hist_ov,
                &cnt,
                9,
                psum_ov,
                9,
                0.0,
                0.0,
                1,
                0.0,
                0.0,
                "subnormal dl infinite leaf weight (9 bins)",
            );
            let o_ov = independent_bruteforce_suffix_split_oracle(
                &hist_ov, &cnt, 9, 9, 0.0, 0.0, 1, 0.0, 0.0,
            );
            assert_eq!(w_ov, None);
            assert_winner_bit_exact(w_ov, o_ov, "subnormal dl infinite vs oracle");
        }

        // 5. NaN / zero-Hessian / ±inf / negative `reg_lambda` adversarial matrix across 17 bins.
        {
            let vals = [
                0.0_f64,
                -0.0,
                1.0,
                -2.0,
                1e-320,
                f64::MIN_POSITIVE,
                1e150,
                f64::INFINITY,
                f64::NEG_INFINITY,
                f64::NAN,
            ];
            let k_fin = 17;
            let mut hist = Vec::with_capacity(k_fin);
            let mut counts = Vec::with_capacity(k_fin);
            for b in 0..k_fin {
                hist.push(HistBin {
                    sum_grad: vals[b % vals.len()],
                    sum_hess: if b % 5 == 0 {
                        0.0
                    } else {
                        vals[(b * 3 + 1) % vals.len()]
                    },
                });
                counts.push(if b % 6 == 2 { 0 } else { 2 });
            }
            let pcnt: u32 = counts.iter().sum();
            for &pg in &[0.0, -0.0, 1.0, f64::INFINITY, f64::NAN] {
                for &lam in &[0.0, 1.0, -0.5, f64::NAN] {
                    for &mcw in &[0.0, 1.0, f64::NAN] {
                        let psum = HistBin {
                            sum_grad: pg,
                            sum_hess: if pg.is_finite() { 10.0 } else { pg },
                        };
                        let _ = assert_split_all_backends_zero_ulp(
                            &hist,
                            &counts,
                            k_fin,
                            psum,
                            pcnt,
                            pg,
                            0.0,
                            1,
                            mcw,
                            lam,
                            "adversarial NaN/zero-hess/neg-lambda",
                        );
                    }
                }
            }
        }
    }

    #[test]
    fn merge_and_subtract_avx512_zero_ulp_parity_and_error_precedence() {
        if !is_avx512_available() {
            return;
        }
        let mut rng = SplitMix64::new(0x512F_CAFE_2026_0003);

        // Cover every chunk/tail boundary for 16-wide u32, 8-wide blocks, and 4-wide HistBin quads.
        let lengths: &[usize] = if cfg!(miri) {
            &[0, 1, 3, 4, 7, 8, 9, 15, 16, 17, 25]
        } else {
            &[
                0, 1, 2, 3, 4, 7, 8, 9, 15, 16, 17, 23, 24, 25, 31, 32, 33, 63, 64, 65, 255, 256,
            ]
        };

        for &len in lengths {
            let mut a_hist = vec![HistBin::zero(); len];
            let mut a_cnt = vec![0u32; len];
            let mut b_hist = vec![HistBin::zero(); len];
            let mut b_cnt = vec![0u32; len];

            for i in 0..len {
                let scale = match i % 5 {
                    0 => 1e-50,
                    1 => 1e-9,
                    2 => 1.0,
                    3 => 1e8,
                    _ => 1e13,
                };
                let cb = (rng.next_u64() % 7) as u32;
                let ca = cb + (rng.next_u64() % 5) as u32;
                let bg = ((rng.next_u64() % 21) as f64 - 10.0) * scale;
                let bh = ((rng.next_u64() % 10) as f64 + 1.0) * scale;
                let ag = bg + ((rng.next_u64() % 21) as f64 - 10.0) * scale;
                let ah = bh + ((rng.next_u64() % 10) as f64 + 1.0) * scale;
                a_hist[i] = HistBin {
                    sum_grad: ag,
                    sum_hess: ah,
                };
                b_hist[i] = HistBin {
                    sum_grad: bg,
                    sum_hess: bh,
                };
                a_cnt[i] = ca;
                b_cnt[i] = cb;
            }

            // 1. Merge 0-ULP parity: Scalar == Avx2 == Avx512.
            let (mut ms, mut mcs) = (a_hist.clone(), a_cnt.clone());
            let (mut m2, mut mc2) = (a_hist.clone(), a_cnt.clone());
            let (mut m5, mut mc5) = (a_hist.clone(), a_cnt.clone());
            merge_histograms(&mut ms, &mut mcs, &b_hist, &b_cnt, KernelBackend::Scalar).unwrap();
            merge_histograms(&mut m2, &mut mc2, &b_hist, &b_cnt, KernelBackend::Avx2).unwrap();
            merge_histograms(&mut m5, &mut mc5, &b_hist, &b_cnt, KernelBackend::Avx512).unwrap();
            assert_eq!(mcs, mc5, "merge counts len={len}");
            assert_eq!(mc2, mc5, "merge counts avx2 vs avx512 len={len}");
            for i in 0..len {
                assert_eq!(
                    ms[i].sum_grad.to_bits(),
                    m5[i].sum_grad.to_bits(),
                    "merge grad len={len} i={i}"
                );
                assert_eq!(
                    ms[i].sum_hess.to_bits(),
                    m5[i].sum_hess.to_bits(),
                    "merge hess len={len} i={i}"
                );
                assert_eq!(m2[i].sum_grad.to_bits(), m5[i].sum_grad.to_bits());
                assert_eq!(m2[i].sum_hess.to_bits(), m5[i].sum_hess.to_bits());
            }

            // 2. Out-of-place subtract 0-ULP parity + independent cancellation oracle.
            let (mut ss, mut scs) = (vec![HistBin::zero(); len], vec![0u32; len]);
            let (mut s2, mut sc2) = (vec![HistBin::zero(); len], vec![0u32; len]);
            let (mut s5, mut sc5) = (vec![HistBin::zero(); len], vec![0u32; len]);
            let st_s = subtract_histograms(
                &a_hist,
                &a_cnt,
                &b_hist,
                &b_cnt,
                &mut ss,
                &mut scs,
                KernelBackend::Scalar,
            )
            .unwrap();
            let st_2 = subtract_histograms(
                &a_hist,
                &a_cnt,
                &b_hist,
                &b_cnt,
                &mut s2,
                &mut sc2,
                KernelBackend::Avx2,
            )
            .unwrap();
            let st_5 = subtract_histograms(
                &a_hist,
                &a_cnt,
                &b_hist,
                &b_cnt,
                &mut s5,
                &mut sc5,
                KernelBackend::Avx512,
            )
            .unwrap();

            let mut oracle_needs_recompute = false;
            for i in 0..len {
                let dc = a_cnt[i] - b_cnt[i];
                assert_eq!(sc5[i], dc);
                if dc == 0 {
                    assert_eq!(s5[i].sum_grad.to_bits(), 0.0_f64.to_bits());
                    assert_eq!(s5[i].sum_hess.to_bits(), 0.0_f64.to_bits());
                } else {
                    let expected = HistBin {
                        sum_grad: a_hist[i].sum_grad - b_hist[i].sum_grad,
                        sum_hess: a_hist[i].sum_hess - b_hist[i].sum_hess,
                    };
                    assert_eq!(s5[i].sum_grad.to_bits(), expected.sum_grad.to_bits());
                    assert_eq!(s5[i].sum_hess.to_bits(), expected.sum_hess.to_bits());
                    if independent_exact_cancellation_oracle(a_hist[i], b_hist[i], expected) {
                        oracle_needs_recompute = true;
                    }
                }
            }
            let expected_status = if oracle_needs_recompute {
                SubtractionStatus::NeedsRecompute
            } else {
                SubtractionStatus::Exact
            };
            assert_eq!(st_5, expected_status, "subtract oracle status len={len}");
            assert_eq!(st_s, st_5);
            assert_eq!(st_2, st_5);
            assert_eq!(scs, sc5);
            assert_eq!(sc2, sc5);
            for i in 0..len {
                assert_eq!(ss[i].sum_grad.to_bits(), s5[i].sum_grad.to_bits());
                assert_eq!(ss[i].sum_hess.to_bits(), s5[i].sum_hess.to_bits());
                assert_eq!(s2[i].sum_grad.to_bits(), s5[i].sum_grad.to_bits());
                assert_eq!(s2[i].sum_hess.to_bits(), s5[i].sum_hess.to_bits());
            }

            // 3. In-place subtract 0-ULP parity.
            let (mut ips, mut ipcs) = (a_hist.clone(), a_cnt.clone());
            let (mut ip2, mut ipc2) = (a_hist.clone(), a_cnt.clone());
            let (mut ip5, mut ipc5) = (a_hist.clone(), a_cnt.clone());
            let ip_st_s = subtract_histograms_in_place(
                &mut ips,
                &mut ipcs,
                &b_hist,
                &b_cnt,
                KernelBackend::Scalar,
            )
            .unwrap();
            let ip_st_2 = subtract_histograms_in_place(
                &mut ip2,
                &mut ipc2,
                &b_hist,
                &b_cnt,
                KernelBackend::Avx2,
            )
            .unwrap();
            let ip_st_5 = subtract_histograms_in_place(
                &mut ip5,
                &mut ipc5,
                &b_hist,
                &b_cnt,
                KernelBackend::Avx512,
            )
            .unwrap();
            assert_eq!(ip_st_5, expected_status);
            assert_eq!(ip_st_s, ip_st_5);
            assert_eq!(ip_st_2, ip_st_5);
            assert_eq!(ipcs, ipc5);
            assert_eq!(ipc2, ipc5);
            for i in 0..len {
                assert_eq!(ips[i].sum_grad.to_bits(), ip5[i].sum_grad.to_bits());
                assert_eq!(ips[i].sum_hess.to_bits(), ip5[i].sum_hess.to_bits());
                assert_eq!(ip2[i].sum_grad.to_bits(), ip5[i].sum_grad.to_bits());
                assert_eq!(ip2[i].sum_hess.to_bits(), ip5[i].sum_hess.to_bits());
            }
        }

        // 4. Adversarial subtraction triggers: all-empty 8-bin block, ghost-bin NaN/inf zeroing,
        //    Trigger 1 (negative hessian / NaN / +inf), Trigger 2 (hessian cancellation),
        //    Trigger 3 (zero-mean squared fast-accept vs true outlier cancellation),
        //    and Phase-1 -> Phase-2 transition across 25 bins.
        let trigger_cases: Vec<(&str, usize, HistBin, HistBin, u32, u32, SubtractionStatus)> = vec![
            (
                "ghost bin NaN zeroing",
                3,
                HistBin {
                    sum_grad: f64::NAN,
                    sum_hess: f64::INFINITY,
                },
                HistBin {
                    sum_grad: f64::NEG_INFINITY,
                    sum_hess: -0.0,
                },
                5,
                5,
                SubtractionStatus::Exact,
            ),
            (
                "trigger 1 negative hessian",
                2,
                HistBin {
                    sum_grad: 1.0,
                    sum_hess: 1.0,
                },
                HistBin {
                    sum_grad: 0.5,
                    sum_hess: 1.5,
                },
                4,
                2,
                SubtractionStatus::NeedsRecompute,
            ),
            (
                "trigger 1 NaN grad",
                6,
                HistBin {
                    sum_grad: f64::NAN,
                    sum_hess: 10.0,
                },
                HistBin {
                    sum_grad: 0.0,
                    sum_hess: 2.0,
                },
                4,
                2,
                SubtractionStatus::NeedsRecompute,
            ),
            (
                "trigger 1 +inf grad",
                9,
                HistBin {
                    sum_grad: f64::INFINITY,
                    sum_hess: 10.0,
                },
                HistBin {
                    sum_grad: 1.0,
                    sum_hess: 2.0,
                },
                4,
                2,
                SubtractionStatus::NeedsRecompute,
            ),
            (
                "trigger 2 hessian cancellation",
                4,
                HistBin {
                    sum_grad: 1.0,
                    sum_hess: 1e8,
                },
                HistBin {
                    sum_grad: 0.0,
                    sum_hess: 1e8 - 1.0,
                },
                4,
                2,
                SubtractionStatus::NeedsRecompute,
            ),
            (
                "trigger 3 zero-mean squared fast-accept (exact)",
                5,
                HistBin {
                    sum_grad: 10.0,
                    sum_hess: 100.0,
                },
                HistBin {
                    sum_grad: 10.0,
                    sum_hess: 50.0,
                },
                4,
                2,
                SubtractionStatus::Exact,
            ),
            (
                "trigger 3 outlier gradient cancellation",
                12,
                HistBin {
                    sum_grad: 1e12,
                    sum_hess: 10.0,
                },
                HistBin {
                    sum_grad: 1e12 - 1.0,
                    sum_hess: 5.0,
                },
                4,
                2,
                SubtractionStatus::NeedsRecompute,
            ),
            (
                "tail trigger 3 cancellation",
                24,
                HistBin {
                    sum_grad: 1e12,
                    sum_hess: 10.0,
                },
                HistBin {
                    sum_grad: 1e12,
                    sum_hess: 5.0,
                },
                4,
                2,
                SubtractionStatus::NeedsRecompute,
            ),
        ];

        for (label, pos, p_bin, b_bin, p_c, b_c, expected_st) in trigger_cases {
            let len = 25;
            let mut ph = vec![
                HistBin {
                    sum_grad: 20.0,
                    sum_hess: 10.0,
                };
                len
            ];
            let mut bh = vec![
                HistBin {
                    sum_grad: 10.0,
                    sum_hess: 4.0,
                };
                len
            ];
            let mut pc = vec![5u32; len];
            let mut bc = vec![2u32; len];
            // Make block 1 (bins 8..16) all-empty unless `pos` is inside it.
            if !(8..16).contains(&pos) {
                for i in 8..16 {
                    pc[i] = 3;
                    bc[i] = 3;
                    ph[i] = HistBin {
                        sum_grad: -0.0,
                        sum_hess: f64::NAN,
                    };
                }
            }
            ph[pos] = p_bin;
            bh[pos] = b_bin;
            pc[pos] = p_c;
            bc[pos] = b_c;

            let (mut ds, mut dcs) = (vec![HistBin::zero(); len], vec![0u32; len]);
            let (mut d5, mut dc5) = (vec![HistBin::zero(); len], vec![0u32; len]);
            let st_s =
                subtract_histograms(&ph, &pc, &bh, &bc, &mut ds, &mut dcs, KernelBackend::Scalar)
                    .unwrap();
            let st_5 =
                subtract_histograms(&ph, &pc, &bh, &bc, &mut d5, &mut dc5, KernelBackend::Avx512)
                    .unwrap();
            assert_eq!(st_s, expected_st, "{label}: scalar status");
            assert_eq!(st_5, expected_st, "{label}: avx512 status");
            assert_eq!(dcs, dc5, "{label}: out-of-place counts");
            for i in 0..len {
                if cfg!(miri) && ds[i].sum_grad.is_nan() {
                    assert!(d5[i].sum_grad.is_nan(), "{label}: out-of-place grad[{i}]");
                } else {
                    assert_eq!(
                        ds[i].sum_grad.to_bits(),
                        d5[i].sum_grad.to_bits(),
                        "{label}: out-of-place grad[{i}]"
                    );
                }
                if cfg!(miri) && ds[i].sum_hess.is_nan() {
                    assert!(d5[i].sum_hess.is_nan(), "{label}: out-of-place hess[{i}]");
                } else {
                    assert_eq!(
                        ds[i].sum_hess.to_bits(),
                        d5[i].sum_hess.to_bits(),
                        "{label}: out-of-place hess[{i}]"
                    );
                }
            }

            let (mut ips, mut ipcs) = (ph.clone(), pc.clone());
            let (mut ip5, mut ipc5) = (ph.clone(), pc.clone());
            let ip_st_s =
                subtract_histograms_in_place(&mut ips, &mut ipcs, &bh, &bc, KernelBackend::Scalar)
                    .unwrap();
            let ip_st_5 =
                subtract_histograms_in_place(&mut ip5, &mut ipc5, &bh, &bc, KernelBackend::Avx512)
                    .unwrap();
            assert_eq!(ip_st_s, expected_st, "{label}: in-place scalar status");
            assert_eq!(ip_st_5, expected_st, "{label}: in-place avx512 status");
            assert_eq!(ipcs, ipc5, "{label}: in-place counts");
            for i in 0..len {
                if cfg!(miri) && ips[i].sum_grad.is_nan() {
                    assert!(ip5[i].sum_grad.is_nan(), "{label}: in-place grad[{i}]");
                } else {
                    assert_eq!(
                        ips[i].sum_grad.to_bits(),
                        ip5[i].sum_grad.to_bits(),
                        "{label}: in-place grad[{i}]"
                    );
                }
                if cfg!(miri) && ips[i].sum_hess.is_nan() {
                    assert!(ip5[i].sum_hess.is_nan(), "{label}: in-place hess[{i}]");
                } else {
                    assert_eq!(
                        ips[i].sum_hess.to_bits(),
                        ip5[i].sum_hess.to_bits(),
                        "{label}: in-place hess[{i}]"
                    );
                }
            }
        }

        // 5. Merge overflow & subtract underflow error precedence (chunk 0, chunk 1, and tail)
        //    with zero destination mutation on error.
        for &bad_idx in &[0usize, 15, 16, 20] {
            let len = 21;
            let orig_h = vec![
                HistBin {
                    sum_grad: 3.0,
                    sum_hess: 2.0,
                };
                len
            ];
            let mut dst_c = vec![10u32; len];
            let mut src_c = vec![5u32; len];
            dst_c[bad_idx] = u32::MAX - 2;
            src_c[bad_idx] = 3;

            let (mut hs, mut cs) = (orig_h.clone(), dst_c.clone());
            let (mut h5, mut c5) = (orig_h.clone(), dst_c.clone());
            let err_s = merge_histograms(&mut hs, &mut cs, &orig_h, &src_c, KernelBackend::Scalar)
                .unwrap_err();
            let err_5 = merge_histograms(&mut h5, &mut c5, &orig_h, &src_c, KernelBackend::Avx512)
                .unwrap_err();
            assert_eq!(err_s, err_5, "merge overflow error mismatch at {bad_idx}");
            assert!(matches!(err_5, ArborError::InvalidData { .. }));
            assert_eq!(c5, dst_c, "merge overflow must not mutate dst_counts");
            for i in 0..len {
                assert_eq!(h5[i].sum_grad.to_bits(), orig_h[i].sum_grad.to_bits());
                assert_eq!(h5[i].sum_hess.to_bits(), orig_h[i].sum_hess.to_bits());
            }

            // Subtract underflow (out-of-place and in-place).
            let mut pc = vec![10u32; len];
            let mut bc = vec![5u32; len];
            pc[bad_idx] = 4;
            bc[bad_idx] = 5;
            let (mut d_out_h, mut d_out_c) = (orig_h.clone(), vec![99u32; len]);
            let err_sub_s = subtract_histograms(
                &orig_h,
                &pc,
                &orig_h,
                &bc,
                &mut orig_h.clone(),
                &mut vec![99u32; len],
                KernelBackend::Scalar,
            )
            .unwrap_err();
            let err_sub_5 = subtract_histograms(
                &orig_h,
                &pc,
                &orig_h,
                &bc,
                &mut d_out_h,
                &mut d_out_c,
                KernelBackend::Avx512,
            )
            .unwrap_err();
            assert_eq!(err_sub_s, err_sub_5, "subtract underflow at {bad_idx}");
            assert_eq!(d_out_c, vec![99u32; len], "must not mutate dst_counts");

            let (mut ip_h5, mut ip_c5) = (orig_h.clone(), pc.clone());
            let err_ip_s = subtract_histograms_in_place(
                &mut orig_h.clone(),
                &mut pc.clone(),
                &orig_h,
                &bc,
                KernelBackend::Scalar,
            )
            .unwrap_err();
            let err_ip_5 = subtract_histograms_in_place(
                &mut ip_h5,
                &mut ip_c5,
                &orig_h,
                &bc,
                KernelBackend::Avx512,
            )
            .unwrap_err();
            assert_eq!(err_ip_s, err_ip_5, "in-place underflow at {bad_idx}");
            assert_eq!(ip_c5, pc, "in-place underflow must not mutate counts");
        }
    }

    #[test]
    fn split_scan_avx512_sparse_packed_tails_1_to_4_and_subnormal_winning_lanes() {
        // Specifically exercises `packed in 1..=4` inside `scan_unconstrained_numerical_split_avx512`
        // (with `k_fin = 24` and `parent_count >= 2 * eff_min_samples + 4` so the inline scalar
        // short-tail fast path in `histogram.rs` is bypassed and AVX-512 executes sparse packing).
        for active_cuts in 1..=4usize {
            let k_fin = 24usize;
            let mut hist = vec![HistBin::zero(); k_fin];
            let mut counts = vec![0u32; k_fin];
            // Place `active_cuts` active bins spaced apart in `0..k_fin - 1` plus a tail bin at `k_fin - 1`.
            for j in 0..active_cuts {
                let idx = j * 3;
                hist[idx] = HistBin {
                    sum_grad: 2.0 + (j as f64) * 1.5,
                    sum_hess: 1.5,
                };
                counts[idx] = 3;
            }
            hist[k_fin - 1] = HistBin {
                sum_grad: -12.0,
                sum_hess: 4.0,
            };
            counts[k_fin - 1] = 10;

            let mut psum = HistBin::zero();
            let mut pcnt = 0u32;
            for b in 0..k_fin {
                psum.add_assign(hist[b]);
                pcnt += counts[b];
            }
            let pg = (psum.sum_grad * psum.sum_grad) / (psum.sum_hess + 1.0);
            let ctx = format!("sparse packed={active_cuts} normal");
            let w = assert_split_all_backends_zero_ulp(
                &hist, &counts, k_fin, psum, pcnt, pg, 0.0, 2, 0.0, 1.0, &ctx,
            );
            let oracle = independent_bruteforce_suffix_split_oracle(
                &hist, &counts, k_fin, pcnt, pg, 0.0, 2, 0.0, 1.0,
            );
            assert_winner_bit_exact(w, oracle, &format!("{ctx} vs oracle"));

            // Cancellation trigger inside sparse-packed `1..=4` path (`+2^40 / -2^40`).
            const BIG: f64 = (1u64 << 40) as f64;
            let mut chist = hist.clone();
            chist[0] = HistBin {
                sum_grad: BIG,
                sum_hess: BIG,
            };
            if active_cuts >= 2 {
                chist[3] = HistBin {
                    sum_grad: -BIG + 2.0,
                    sum_hess: 1.0,
                };
            }
            let mut cpsum = HistBin::zero();
            for &h in &chist {
                cpsum.add_assign(h);
            }
            let cpg = (cpsum.sum_grad * cpsum.sum_grad) / (cpsum.sum_hess + 1.0);
            let cctx = format!("sparse packed={active_cuts} cancellation");
            let cw = assert_split_all_backends_zero_ulp(
                &chist, &counts, k_fin, cpsum, pcnt, cpg, 0.0, 2, 0.0, 1.0, &cctx,
            );
            let coracle = independent_bruteforce_suffix_split_oracle(
                &chist, &counts, k_fin, pcnt, cpg, 0.0, 2, 0.0, 1.0,
            );
            assert_winner_bit_exact(cw, coracle, &format!("{cctx} vs oracle"));

            // Subnormal `dl < 1.0` leaf-weight overflow mixed with finite lane inside `packed in 1..=4`.
            let mut shist = vec![HistBin::zero(); k_fin];
            for j in 0..active_cuts {
                let idx = j * 3;
                shist[idx] = if j == 0 {
                    HistBin {
                        sum_grad: 1e-10,
                        sum_hess: 1e-320,
                    }
                } else {
                    HistBin {
                        sum_grad: 1.0,
                        sum_hess: 0.25,
                    }
                };
            }
            shist[k_fin - 1] = HistBin {
                sum_grad: -4.0,
                sum_hess: 0.5,
            };
            let mut spsum = HistBin::zero();
            for &h in &shist {
                spsum.add_assign(h);
            }
            let sctx = format!("sparse packed={active_cuts} subnormal dl<1");
            let sw = assert_split_all_backends_zero_ulp(
                &shist, &counts, k_fin, spsum, pcnt, 0.0, 0.0, 2, 0.0, 0.0, &sctx,
            );
            let soracle = independent_bruteforce_suffix_split_oracle(
                &shist, &counts, k_fin, pcnt, 0.0, 0.0, 2, 0.0, 0.0,
            );
            assert_winner_bit_exact(sw, soracle, &format!("{sctx} vs oracle"));
        }
    }
}
