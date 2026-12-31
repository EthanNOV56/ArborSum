//! Runtime-dispatched `x86_64` AVX-512 (`avx512f + avx512dq + avx512vl`) `16x f32` CPU tree
//! inference kernels.
//!
//! All `unsafe` code in this module is strictly isolated behind `#![deny(unsafe_code)]` with
//! localized `#[allow(unsafe_code)]`, at most ONE unsafe operation per `unsafe { ... }` block,
//! explicit `// SAFETY:` proofs, and `0`-ULP (`to_bits()`) IEEE-754 parity with the safe scalar
//! oracle and AVX2 kernels:
//! - [`FlatArrayTreeF32`] `16x f32` ZMM-table traversal (`D in 1..=6` using `vpermd`/`vpermps`
//!   for levels `1..=4` and single-instruction `vpermt2d`/`vpermt2ps` for level `5`, plus masked
//!   `1..=15` row-tail evaluation and Hybrid Top-6 `d > 6` continuation via 16-way
//!   [`CompactNodeF32`] / [`TreeNode`] lockstep bursts).
//! - [`ObliviousTreeF32`] `16x f32` kernels for `RowMajor<f32>` (8-tree L1d batching, dual-chain
//!   `2x8` YMM gathers, unmasked 8-row YMM fast path) and `ColMajor<f32>` (zero-gather streaming),
//!   supporting scalar (`K == 1`), multi-channel, and vector-leaf (`K = 1..=8, >8` unmasked
//!   `512b/256b/128b/scalar`) accumulation in strict ascending tree order with `_mm512_add_pd` /
//!   `_mm256_add_pd` / `_mm_add_pd` (no FMA, zero `_mm512_mask_storeu_pd`).
//! - `predict_leaf_matrix` `16x16` in-register `u32` transpose for [`FlatTree`] (`d in 1..=6`),
//!   Hybrid Top-6 + [`CompactNodeF32`] leaf-ID continuation for [`FlatTree`] (`d > 6`), and
//!   [`ObliviousTree`] (`RowMajor<f32>` and `ColMajor<f32>`).

#![deny(unsafe_code)]

use core::arch::x86_64::{
    __m128d, __m128i, __m256, __m256d, __m256i, __m512, __m512d, __m512i, __mmask8, __mmask16,
    _CMP_GT_OQ, _CMP_NLE_UQ, _CMP_UNORD_Q, _mm_add_pd, _mm_cvtsi128_si32, _mm_extract_epi32,
    _mm_loadu_pd, _mm_set_pd, _mm_storeu_pd, _mm_storeu_si128, _mm256_add_epi32, _mm256_add_pd,
    _mm256_and_ps, _mm256_and_si256, _mm256_castps_si256, _mm256_castsi256_ps,
    _mm256_castsi256_si128, _mm256_cmp_ps, _mm256_div_pd, _mm256_extracti128_si256,
    _mm256_i32gather_pd, _mm256_i32gather_ps, _mm256_loadu_pd, _mm256_loadu_ps, _mm256_loadu_si256,
    _mm256_maskz_mov_epi32, _mm256_or_ps, _mm256_permute2x128_si256, _mm256_permutevar8x32_epi32,
    _mm256_permutevar8x32_ps, _mm256_set1_epi32, _mm256_set1_pd, _mm256_set1_ps, _mm256_setr_epi32,
    _mm256_setzero_ps, _mm256_setzero_si256, _mm256_slli_epi32, _mm256_storeu_pd,
    _mm256_storeu_si256, _mm256_sub_epi32, _mm256_unpackhi_epi32, _mm256_unpackhi_epi64,
    _mm256_unpacklo_epi32, _mm256_unpacklo_epi64, _mm512_add_pd, _mm512_castps_si512,
    _mm512_castps512_ps256, _mm512_castsi512_si256, _mm512_div_pd, _mm512_extracti64x4_epi64,
    _mm512_inserti64x4, _mm512_loadu_epi32, _mm512_loadu_pd, _mm512_loadu_ps,
    _mm512_mask_add_epi32, _mm512_maskz_loadu_ps, _mm512_set1_epi32, _mm512_set1_pd,
    _mm512_set1_ps, _mm512_setr_epi32, _mm512_setzero_ps, _mm512_setzero_si512,
    _mm512_shuffle_i32x4, _mm512_slli_epi32, _mm512_storeu_epi32, _mm512_storeu_pd,
    _mm512_unpackhi_epi32, _mm512_unpackhi_epi64, _mm512_unpacklo_epi32, _mm512_unpacklo_epi64,
};
#[cfg(not(miri))]
use core::arch::x86_64::{
    _mm256_maskz_loadu_ps, _mm256_mmask_i32gather_ps, _mm256_permutex2var_epi32,
    _mm256_permutex2var_ps, _mm512_cmp_ps_mask, _mm512_i32gather_epi32, _mm512_i32gather_pd,
    _mm512_mask_blend_ps, _mm512_mask_i32gather_epi32, _mm512_permutex2var_epi32,
    _mm512_permutex2var_ps,
};
#[cfg(miri)]
use core::arch::x86_64::{_mm256_movemask_ps, _mm512_castsi512_ps, _mm512_extractf32x8_ps};
use core::mem::MaybeUninit;

use crate::dataset::ColMajorView;
use crate::error::Result;
use crate::kernels::math::exp_shifted_f64_into_resolved;
use crate::kernels::{MathBackend, is_avx512_available};
use crate::parallel::CacheLineAligned;
use crate::tree::ir::{FlatTree, MAX_OBLIVIOUS_DEPTH, ObliviousTree, PostTransform, TreeNode};
use crate::tree::predict::{
    ARRAY_TREE_INTERNAL_SLOTS, ARRAY_TREE_MAX_DEPTH, ARRAY_TREE_MAX_HEAP_NODES,
    ARRAY_TREE_MAX_LEAVES, AVX2_F32_TREE_BATCH, ArrayTreeScratch, Avx2BatchTreeMeta,
    COL_MAJOR_TILE_MAX_COLS, COMPACT_DEEP_MAX_NODES, COMPACT_FLAG_IS_LEAF, CompactNodeF32,
    CompiledFlatPlan, CompiledFlatTreeMeta, FLAT_TOP3_TRANSPOSE_ROWS, FUSED_SOFTMAX_BUF_F64,
    FlatArrayTreeF32, HYBRID_DENSE_FRONTIER_MIN_SLOTS, HYBRID_SUB_TILE, HybridScalarScratchRef,
    HybridSharedScratchRef, L1D_TREE_BATCH_BUDGET_BYTES, L2_FLAT_TRANSPOSE_TREE_BUDGET,
    LOCKSTEP_BURST_LEVELS, MatrixRows, NUM_CMP_LE, NUM_CMP_LT, NUM_CMP_MIXED,
    OBLIVIOUS_AVX2_TREE_BATCH, ObliviousTreeF32, RowMajorSource, acc_shared_probs_1,
    apply_post_transform_row, apply_post_transform_scalar, avx2_f32_l1d_sub_tile,
    build_compact_leaf_id_nodes, build_compact_nodes, compact_deep_min_rows,
    eval_oblivious_tree_tile_portable, eval_pointer_tree_tile_scalar_auto_mode,
    finish_f32_1_leaf_node_from_internal_mode, finish_f32_4_leaf_nodes_rows_mode,
    finish_f32_8_leaf_nodes_rows_mode, finish_f32_16_leaf_nodes_rows_mode,
    flat_top3_transpose_sub_tile_rows, flat_tree_min_simd_tile_rows, fused_softmax_sub_tile_cap,
    oblivious_col_major_f32_l1d_sub_tile, oblivious_tree_active_bytes,
    populate_slot_leaf_ids_complete, populate_slot_leaf_ids_hybrid, step_compact_f32,
    tree_batch_active_bytes, tree_num_cmp_mode,
};

/// Maximum `n_cols` for 16-row `RowMajor<f32>` AVX-512 signed `i32` gather indexing:
/// `15 * n_cols + (n_cols - 1) = 16 * n_cols - 1 <= i32::MAX`.
pub(super) const AVX512_MAX_GATHER_COLS: usize = (i32::MAX as usize) / 16;

// ============================================================================
// Low-level 1-op-per-unsafe-block AVX-512 load / store / gather helpers
// ============================================================================

/// Pure-register 16-lane `f32` comparison returning `__mmask16`.
/// Emits native `_mm512_cmp_ps_mask::<IMM8>` on all native builds; uses a zero-overhead
/// AVX2-split pure-register shim solely under `#[cfg(miri)]` where Miri does not yet implement
/// `llvm.x86.avx512.mask.cmp.ps.512`.
#[inline]
#[target_feature(enable = "avx512f,avx512dq,avx512vl")]
fn cmp_ps_mask_512<const IMM8: i32>(a: __m512, b: __m512) -> __mmask16 {
    #[cfg(not(miri))]
    {
        _mm512_cmp_ps_mask::<IMM8>(a, b)
    }
    #[cfg(miri)]
    {
        let a_lo = _mm512_castps512_ps256(a);
        let a_hi = _mm512_extractf32x8_ps::<1>(a);
        let b_lo = _mm512_castps512_ps256(b);
        let b_hi = _mm512_extractf32x8_ps::<1>(b);
        let lo = _mm256_movemask_ps(_mm256_cmp_ps::<IMM8>(a_lo, b_lo)) as u16;
        let hi = _mm256_movemask_ps(_mm256_cmp_ps::<IMM8>(a_hi, b_hi)) as u16;
        lo | (hi << 8)
    }
}

#[inline]
#[target_feature(enable = "avx512f,avx512dq,avx512vl")]
fn mask_blend_ps_512(k: __mmask16, a: __m512, b: __m512) -> __m512 {
    #[cfg(not(miri))]
    {
        _mm512_mask_blend_ps(k, a, b)
    }
    #[cfg(miri)]
    {
        let mut va = [0u32; 16];
        let mut vb = [0u32; 16];
        storeu_u32x16(&mut va, _mm512_castps_si512(a));
        storeu_u32x16(&mut vb, _mm512_castps_si512(b));
        let mut out = [0u32; 16];
        for lane in 0..16 {
            out[lane] = if ((k >> lane) & 1) != 0 {
                vb[lane]
            } else {
                va[lane]
            };
        }
        _mm512_castsi512_ps(loadu_u32x16(&out))
    }
}

#[inline]
#[target_feature(enable = "avx512f,avx512dq,avx512vl")]
fn cmp_go_right_mask_const_512<const MIXED_DEF: bool>(
    v: __m512,
    thr: __m512,
    dr: bool,
) -> __mmask16 {
    if MIXED_DEF && dr {
        cmp_ps_mask_512::<_CMP_NLE_UQ>(v, thr)
    } else {
        cmp_ps_mask_512::<_CMP_GT_OQ>(v, thr)
    }
}

#[inline]
#[target_feature(enable = "avx512f,avx512dq,avx512vl")]
fn cmp_go_right_mask_var_512<const MIXED_DEF: bool>(
    v: __m512,
    thr: __m512,
    dr_mask: __mmask16,
) -> __mmask16 {
    let gt = cmp_ps_mask_512::<_CMP_GT_OQ>(v, thr);
    if MIXED_DEF {
        let unord = cmp_ps_mask_512::<_CMP_UNORD_Q>(v, thr);
        gt | (unord & dr_mask)
    } else {
        gt
    }
}

/// Normalizes `dst_row` in place via exact IEEE-754 division (`*v /= sum`) using 100% unmasked
/// 512-bit (`8 f64`) -> 256-bit (`4 f64`) -> scalar division (zero `_mm512_mask_storeu_pd`,
/// `0`-ULP identical to scalar `for v in dst_row { *v /= sum; }`).
#[inline]
#[target_feature(enable = "avx512f,avx512dq,avx512vl")]
fn div_row_f64_avx512(dst_row: &mut [f64], sum: f64) {
    let v_sum8 = _mm512_set1_pd(sum);
    let (chunks8, rem) = dst_row.as_chunks_mut::<8>();
    for chunk in chunks8 {
        let v = loadu_f64x8(chunk);
        let q = _mm512_div_pd(v, v_sum8);
        storeu_f64x8(chunk, q);
    }
    let mut off = 0usize;
    if rem.len() >= 4 {
        let v_sum4 = _mm256_set1_pd(sum);
        let c4: &mut [f64; 4] = (&mut rem[0..4]).try_into().unwrap();
        let v = loadu_f64x4(c4);
        let q = _mm256_div_pd(v, v_sum4);
        storeu_f64x4(c4, q);
        off = 4;
    }
    for v in &mut rem[off..] {
        *v /= sum;
    }
}

/// Finalizes one L1d-accumulated vector-leaf sub-tile (`acc_buf[..sub_len * K]`) into `sub_out`
/// with a single write pass: fused `Softmax` via `exp_shifted_f64_into_resolved` + unmasked
/// AVX-512 IEEE division (`div_row_f64_avx512`), or L1d post-transform + contiguous copy.
#[inline]
#[allow(unsafe_code)]
pub(super) fn finalize_fused_vector_subtile_avx512(
    acc_buf: &mut [f64],
    sub_out: &mut [f64],
    sub_len: usize,
    num_outputs: usize,
    post_transform: PostTransform,
    raw_margin: bool,
    math_backend: MathBackend,
) {
    debug_assert!(is_avx512_available());
    let total = sub_len * num_outputs;
    debug_assert_eq!(sub_out.len(), total);
    debug_assert!(acc_buf.len() >= total);
    if !raw_margin && post_transform == PostTransform::Softmax {
        for r in 0..sub_len {
            let off = r * num_outputs;
            let src_row = &acc_buf[off..off + num_outputs];
            let dst_row = &mut sub_out[off..off + num_outputs];
            let mut max_val = f64::NEG_INFINITY;
            for &s in src_row {
                if s > max_val {
                    max_val = s;
                }
            }
            exp_shifted_f64_into_resolved(src_row, max_val, dst_row, math_backend);
            let mut sum = 0.0_f64;
            for &e in dst_row.iter() {
                sum += e;
            }
            if sum > 0.0 && sum.is_finite() {
                // SAFETY: Runtime support for `avx512f+avx512dq+avx512vl` on `x86_64` was
                // verified by caller prior to dispatch.
                unsafe { div_row_f64_avx512(dst_row, sum) };
            }
        }
    } else {
        if !raw_margin {
            for row in acc_buf[..total].chunks_exact_mut(num_outputs) {
                apply_post_transform_row(post_transform, row);
            }
        }
        sub_out.copy_from_slice(&acc_buf[..total]);
    }
}

#[inline]
#[target_feature(enable = "avx512f,avx512dq,avx512vl")]
fn zext_si256_to_si512(v: __m256i) -> __m512i {
    _mm512_inserti64x4::<0>(_mm512_setzero_si512(), v)
}

#[inline]
#[target_feature(enable = "avx512f,avx512dq,avx512vl")]
fn combine_si256_to_si512(lo: __m256i, hi: __m256i) -> __m512i {
    _mm512_inserti64x4::<1>(zext_si256_to_si512(lo), hi)
}

#[inline]
#[target_feature(enable = "avx512f,avx512dq,avx512vl")]
fn permutex2var_epi32_256(a: __m256i, idx: __m256i, b: __m256i) -> __m256i {
    #[cfg(not(miri))]
    {
        _mm256_permutex2var_epi32(a, idx, b)
    }
    #[cfg(miri)]
    {
        let mut va = [0u32; 8];
        let mut vb = [0u32; 8];
        let mut vi = [0u32; 8];
        storeu_u32x8(&mut va, a);
        storeu_u32x8(&mut vb, b);
        storeu_u32x8(&mut vi, idx);
        let mut out = [0u32; 8];
        for lane in 0..8 {
            let sel = (vi[lane] & 15) as usize;
            out[lane] = if sel < 8 { va[sel] } else { vb[sel - 8] };
        }
        loadu_u32x8(&out)
    }
}

#[inline]
#[target_feature(enable = "avx512f,avx512dq,avx512vl")]
fn permutex2var_ps_256(a: __m256, idx: __m256i, b: __m256) -> __m256 {
    #[cfg(not(miri))]
    {
        _mm256_permutex2var_ps(a, idx, b)
    }
    #[cfg(miri)]
    {
        _mm256_castsi256_ps(permutex2var_epi32_256(
            _mm256_castps_si256(a),
            idx,
            _mm256_castps_si256(b),
        ))
    }
}

#[inline]
#[target_feature(enable = "avx512f,avx512dq,avx512vl")]
fn permutex2var_epi32_512(a: __m512i, idx: __m512i, b: __m512i) -> __m512i {
    #[cfg(not(miri))]
    {
        _mm512_permutex2var_epi32(a, idx, b)
    }
    #[cfg(miri)]
    {
        let mut va = [0u32; 16];
        let mut vb = [0u32; 16];
        let mut vi = [0u32; 16];
        storeu_u32x16(&mut va, a);
        storeu_u32x16(&mut vb, b);
        storeu_u32x16(&mut vi, idx);
        let mut out = [0u32; 16];
        for lane in 0..16 {
            let sel = (vi[lane] & 31) as usize;
            out[lane] = if sel < 16 { va[sel] } else { vb[sel - 16] };
        }
        loadu_u32x16(&out)
    }
}

#[inline]
#[target_feature(enable = "avx512f,avx512dq,avx512vl")]
fn permutex2var_ps_512(a: __m512, idx: __m512i, b: __m512) -> __m512 {
    #[cfg(not(miri))]
    {
        _mm512_permutex2var_ps(a, idx, b)
    }
    #[cfg(miri)]
    {
        _mm512_castsi512_ps(permutex2var_epi32_512(
            _mm512_castps_si512(a),
            idx,
            _mm512_castps_si512(b),
        ))
    }
}

#[inline]
#[target_feature(enable = "avx512f,avx512dq,avx512vl")]
#[allow(unsafe_code)]
fn loadu_f32x16(ptr: *const f32) -> __m512 {
    // SAFETY: Caller guarantees `ptr` points to 16 contiguous initialized `f32` values within
    // a live slice; `_mm512_loadu_ps` imposes no 64-byte alignment requirement.
    unsafe { _mm512_loadu_ps(ptr) }
}

#[inline]
#[target_feature(enable = "avx512f,avx512dq,avx512vl")]
#[allow(unsafe_code)]
unsafe fn maskz_loadu_f32x16(k: __mmask16, ptr: *const f32) -> __m512 {
    // SAFETY: Caller guarantees every enabled lane `i` in `k` addresses an initialized `f32` at
    // `ptr.add(i)` within live slice provenance; disabled lanes are zeroed without faulting.
    unsafe { _mm512_maskz_loadu_ps(k, ptr) }
}

#[inline]
#[target_feature(enable = "avx512f,avx512dq,avx512vl")]
#[allow(unsafe_code)]
fn loadu_u32x16(chunk: &[u32; 16]) -> __m512i {
    let ptr = core::ptr::from_ref(chunk).cast::<i32>();
    // SAFETY: `chunk` is a live shared reference to `[u32; 16]` (64 contiguous initialized bytes
    // with full 64B provenance); `_mm512_loadu_epi32` imposes no 64-byte alignment requirement.
    unsafe { _mm512_loadu_epi32(ptr) }
}

#[inline]
#[target_feature(enable = "avx512f,avx512dq,avx512vl")]
#[allow(unsafe_code)]
fn loadu_f32x16_arr(chunk: &[f32; 16]) -> __m512 {
    let ptr = core::ptr::from_ref(chunk).cast::<f32>();
    // SAFETY: `chunk` is a live shared reference to `[f32; 16]` (64 contiguous initialized bytes
    // with full 64B provenance); `_mm512_loadu_ps` imposes no 64-byte alignment requirement.
    unsafe { _mm512_loadu_ps(ptr) }
}

#[inline]
#[target_feature(enable = "avx512f,avx512dq,avx512vl")]
#[allow(unsafe_code)]
fn storeu_u32x16(dst: &mut [u32; 16], v: __m512i) {
    let ptr = core::ptr::from_mut(dst).cast::<i32>();
    // SAFETY: `dst` is a live exclusive reference to `[u32; 16]` (64 contiguous writable bytes
    // with full 64B provenance); `_mm512_storeu_epi32` imposes no 64-byte alignment requirement.
    unsafe { _mm512_storeu_epi32(ptr, v) };
}

#[inline]
#[target_feature(enable = "avx512f,avx512dq,avx512vl")]
#[allow(unsafe_code)]
fn storeu_u32x4(dst: &mut [u32; 4], v: __m128i) {
    let ptr = core::ptr::from_mut(dst).cast::<__m128i>();
    // SAFETY: `dst` is a live exclusive reference to `[u32; 4]` (16 contiguous writable bytes
    // with full 16B provenance); `_mm_storeu_si128` imposes no 16-byte alignment requirement.
    unsafe { _mm_storeu_si128(ptr, v) };
}

#[inline]
#[target_feature(enable = "avx512f,avx512dq,avx512vl")]
#[allow(unsafe_code)]
fn loadu_u32x8(chunk: &[u32; 8]) -> __m256i {
    let ptr = core::ptr::from_ref(chunk).cast::<__m256i>();
    // SAFETY: `chunk` is a live shared reference to `[u32; 8]` (32 contiguous initialized bytes
    // with full 32B provenance); `_mm256_loadu_si256` imposes no 32-byte alignment requirement.
    unsafe { _mm256_loadu_si256(ptr) }
}

#[inline]
#[target_feature(enable = "avx512f,avx512dq,avx512vl")]
#[allow(unsafe_code)]
fn loadu_f32x8_arr(chunk: &[f32; 8]) -> __m256 {
    let ptr = core::ptr::from_ref(chunk).cast::<f32>();
    // SAFETY: `chunk` is a live shared reference to `[f32; 8]` (32 contiguous initialized bytes
    // with full 32B provenance); `_mm256_loadu_ps` imposes no 32-byte alignment requirement.
    unsafe { _mm256_loadu_ps(ptr) }
}

#[inline]
#[target_feature(enable = "avx512f,avx512dq,avx512vl")]
#[allow(unsafe_code)]
fn loadu_f32x8(ptr: *const f32) -> __m256 {
    // SAFETY: Caller guarantees `ptr` points to 8 contiguous initialized `f32` values within
    // a live slice; `_mm256_loadu_ps` imposes no 32-byte alignment requirement.
    unsafe { _mm256_loadu_ps(ptr) }
}

#[inline]
#[target_feature(enable = "avx512f,avx512dq,avx512vl")]
#[allow(unsafe_code)]
fn storeu_u32x8(dst: &mut [u32; 8], v: __m256i) {
    let ptr = core::ptr::from_mut(dst).cast::<__m256i>();
    // SAFETY: `dst` is a live exclusive reference to `[u32; 8]` (32 contiguous writable bytes
    // with full 32B provenance); `_mm256_storeu_si256` imposes no 32-byte alignment requirement.
    unsafe { _mm256_storeu_si256(ptr, v) };
}

#[inline]
#[target_feature(enable = "avx512f,avx512dq,avx512vl")]
#[allow(unsafe_code)]
unsafe fn gather_f32x8(indices: __m256i, base: *const f32) -> __m256 {
    // SAFETY: Caller guarantees every `i32` lane in `indices` is non-negative and lies strictly
    // within the live `&[f32]` slice from which `base` was derived.
    unsafe { _mm256_i32gather_ps::<4>(base, indices) }
}

#[inline]
#[target_feature(enable = "avx512f,avx512dq,avx512vl")]
#[allow(unsafe_code)]
unsafe fn mask_gather_f32x8(k: __mmask8, indices: __m256i, base: *const f32) -> __m256 {
    #[cfg(not(miri))]
    {
        let zero = _mm256_setzero_ps();
        // SAFETY: `k` enables strictly lanes whose signed `i32` offsets lie within `base`'s live
        // slice bounds and provenance.
        unsafe { _mm256_mmask_i32gather_ps::<4>(zero, k, indices, base) }
    }
    #[cfg(miri)]
    {
        let mut idx = [0u32; 8];
        storeu_u32x8(&mut idx, indices);
        let mut out = [0.0f32; 8];
        for lane in 0..8 {
            if ((k >> lane) & 1) != 0 {
                let off = (idx[lane] as i32) as isize;
                // SAFETY: Enabled lane in `k` lies strictly within `base`'s live slice.
                let p = unsafe { base.offset(off) };
                // SAFETY: `p` points to an initialized `f32` within `base`'s live provenance.
                out[lane] = unsafe { *p };
            }
        }
        loadu_f32x8_arr(&out)
    }
}

#[inline]
#[target_feature(enable = "avx512f,avx512dq,avx512vl")]
#[allow(unsafe_code)]
unsafe fn gather_f64x4(indices: __m128i, base: *const f64) -> __m256d {
    // SAFETY: Caller guarantees every `i32` lane in `indices` lies within the live `&[f64]` leaf
    // table from which `base` was derived.
    unsafe { _mm256_i32gather_pd::<8>(base, indices) }
}

#[inline]
#[target_feature(enable = "avx512f,avx512dq,avx512vl")]
#[allow(unsafe_code)]
unsafe fn gather_f64x8(indices: __m256i, base: *const f64) -> __m512d {
    #[cfg(not(miri))]
    {
        // SAFETY: Caller guarantees every `i32` lane in `indices` lies within the live `&[f64]` leaf
        // table from which `base` was derived.
        unsafe { _mm512_i32gather_pd::<8>(indices, base) }
    }
    #[cfg(miri)]
    {
        let mut idx = [0i32; 8];
        let idx_ptr = idx.as_mut_ptr().cast::<__m256i>();
        // SAFETY: `idx` is a live `[i32; 8]` (32 writable bytes, full provenance).
        unsafe { _mm256_storeu_si256(idx_ptr, indices) };
        let mut out = [0.0f64; 8];
        for lane in 0..8 {
            // SAFETY: Caller guarantees every lane lies within `base`'s live `&[f64]` slice.
            let p = unsafe { base.offset(idx[lane] as isize) };
            // SAFETY: `p` points to an initialized `f64` within `base`'s live provenance.
            out[lane] = unsafe { *p };
        }
        loadu_f64x8(&out)
    }
}

#[inline]
#[target_feature(enable = "avx512f,avx512dq,avx512vl")]
#[allow(unsafe_code)]
unsafe fn gather_u32x16(indices: __m512i, base: *const i32) -> __m512i {
    #[cfg(not(miri))]
    {
        // SAFETY: Caller guarantees every `i32` lane in `indices` lies within the live `&[u32]`
        // leaf-ID table from which `base` was derived.
        unsafe { _mm512_i32gather_epi32::<4>(indices, base) }
    }
    #[cfg(miri)]
    {
        let mut idx = [0u32; 16];
        storeu_u32x16(&mut idx, indices);
        let mut out = [0u32; 16];
        for lane in 0..16 {
            let off = (idx[lane] as i32) as isize;
            // SAFETY: Caller guarantees every lane lies within `base`'s live `&[u32]` slice.
            let p = unsafe { base.offset(off) };
            // SAFETY: `p` points to an initialized `i32` within `base`'s live provenance.
            out[lane] = (unsafe { *p }) as u32;
        }
        loadu_u32x16(&out)
    }
}

#[inline]
#[target_feature(enable = "avx512f,avx512dq,avx512vl")]
#[allow(unsafe_code)]
unsafe fn mask_gather_u32x16(k: __mmask16, indices: __m512i, base: *const i32) -> __m512i {
    #[cfg(not(miri))]
    {
        let zero = _mm512_setzero_si512();
        // SAFETY: Caller guarantees every enabled lane in `k` indexes strictly within the live
        // `&[u32]` leaf-ID table from which `base` was derived.
        unsafe { _mm512_mask_i32gather_epi32::<4>(zero, k, indices, base) }
    }
    #[cfg(miri)]
    {
        let mut idx = [0u32; 16];
        storeu_u32x16(&mut idx, indices);
        let mut out = [0u32; 16];
        for lane in 0..16 {
            if ((k >> lane) & 1) != 0 {
                let off = (idx[lane] as i32) as isize;
                // SAFETY: Enabled lane in `k` lies strictly within `base`'s live `&[u32]` slice.
                let p = unsafe { base.offset(off) };
                // SAFETY: `p` points to an initialized `i32` within `base`'s live provenance.
                out[lane] = (unsafe { *p }) as u32;
            }
        }
        loadu_u32x16(&out)
    }
}

#[inline]
#[target_feature(enable = "avx512f,avx512dq,avx512vl")]
#[allow(unsafe_code)]
fn loadu_f64x8(chunk: &[f64; 8]) -> __m512d {
    let ptr = core::ptr::from_ref(chunk).cast::<f64>();
    // SAFETY: `chunk` is a live shared reference to `[f64; 8]` (64 contiguous initialized bytes
    // with full 64B provenance); `_mm512_loadu_pd` imposes no 64-byte alignment requirement.
    unsafe { _mm512_loadu_pd(ptr) }
}

#[inline]
#[target_feature(enable = "avx512f,avx512dq,avx512vl")]
#[allow(unsafe_code)]
fn storeu_f64x8(dst: &mut [f64; 8], v: __m512d) {
    let ptr = core::ptr::from_mut(dst).cast::<f64>();
    // SAFETY: `dst` is a live exclusive reference to `[f64; 8]` (64 contiguous writable bytes
    // with full 64B provenance); `_mm512_storeu_pd` imposes no 64-byte alignment requirement.
    unsafe { _mm512_storeu_pd(ptr, v) };
}

#[inline]
#[target_feature(enable = "avx512f,avx512dq,avx512vl")]
#[allow(unsafe_code)]
fn add_store_f64x8(dst: &mut [f64; 8], vals: __m512d) {
    let ptr = core::ptr::from_mut(dst).cast::<f64>();
    // SAFETY: `dst` is a live exclusive reference to `[f64; 8]` (64 contiguous bytes, full provenance).
    let cur = unsafe { _mm512_loadu_pd(ptr) };
    let sum = _mm512_add_pd(cur, vals);
    // SAFETY: `dst` is a live exclusive reference to `[f64; 8]` (64 contiguous bytes, full provenance).
    unsafe { _mm512_storeu_pd(ptr, sum) };
}

#[inline]
#[target_feature(enable = "avx512f,avx512dq,avx512vl")]
#[allow(unsafe_code)]
fn loadu_f64x4(chunk: &[f64; 4]) -> __m256d {
    let ptr = core::ptr::from_ref(chunk).cast::<f64>();
    // SAFETY: `chunk` is a live shared reference to `[f64; 4]` (32 contiguous initialized bytes
    // with full 32B provenance); `_mm256_loadu_pd` imposes no 32-byte alignment requirement.
    unsafe { _mm256_loadu_pd(ptr) }
}

#[inline]
#[target_feature(enable = "avx512f,avx512dq,avx512vl")]
#[allow(unsafe_code)]
fn storeu_f64x4(dst: &mut [f64; 4], v: __m256d) {
    let ptr = core::ptr::from_mut(dst).cast::<f64>();
    // SAFETY: `dst` is a live exclusive reference to `[f64; 4]` (32 contiguous writable bytes
    // with full 32B provenance); `_mm256_storeu_pd` imposes no 32-byte alignment requirement.
    unsafe { _mm256_storeu_pd(ptr, v) };
}

#[inline]
#[target_feature(enable = "avx512f,avx512dq,avx512vl")]
#[allow(unsafe_code)]
fn add_store_f64x4(dst: &mut [f64; 4], vals: __m256d) {
    let ptr = core::ptr::from_mut(dst).cast::<f64>();
    // SAFETY: `dst` is a live exclusive reference to `[f64; 4]` (32 contiguous bytes, full provenance).
    let cur = unsafe { _mm256_loadu_pd(ptr) };
    let sum = _mm256_add_pd(cur, vals);
    // SAFETY: `dst` is a live exclusive reference to `[f64; 4]` (32 contiguous bytes, full provenance).
    unsafe { _mm256_storeu_pd(ptr, sum) };
}

#[inline]
#[target_feature(enable = "avx512f,avx512dq,avx512vl")]
#[allow(unsafe_code)]
fn loadu_f64x2(chunk: &[f64; 2]) -> __m128d {
    let ptr = core::ptr::from_ref(chunk).cast::<f64>();
    // SAFETY: `chunk` is a live shared reference to `[f64; 2]` (16 contiguous initialized bytes
    // with full 16B provenance); `_mm_loadu_pd` imposes no 16-byte alignment requirement.
    unsafe { _mm_loadu_pd(ptr) }
}

#[inline]
#[target_feature(enable = "avx512f,avx512dq,avx512vl")]
#[allow(unsafe_code)]
fn storeu_f64x2(dst: &mut [f64; 2], v: __m128d) {
    let ptr = core::ptr::from_mut(dst).cast::<f64>();
    // SAFETY: `dst` is a live exclusive reference to `[f64; 2]` (16 contiguous writable bytes
    // with full 16B provenance); `_mm_storeu_pd` imposes no 16-byte alignment requirement.
    unsafe { _mm_storeu_pd(ptr, v) };
}

#[inline]
#[target_feature(enable = "avx512f,avx512dq,avx512vl")]
#[allow(unsafe_code)]
fn add_store_f64x2(dst: &mut [f64; 2], vals: __m128d) {
    let ptr = core::ptr::from_mut(dst).cast::<f64>();
    // SAFETY: `dst` is a live exclusive reference to `[f64; 2]` (16 contiguous bytes, full provenance).
    let cur = unsafe { _mm_loadu_pd(ptr) };
    let sum = _mm_add_pd(cur, vals);
    // SAFETY: `dst` is a live exclusive reference to `[f64; 2]` (16 contiguous bytes, full provenance).
    unsafe { _mm_storeu_pd(ptr, sum) };
}

/// Accumulates `src[0..rem]` (`1 <= rem <= 7`) into `dst[0..rem]` via 100% unmasked
/// `256b (4 f64) + 128b (2 f64) + scalar (1 f64)` operations (zero `_mm512_mask_storeu_pd`).
#[inline]
#[target_feature(enable = "avx512f,avx512dq,avx512vl")]
fn add_f64_tail_unmasked(dst: &mut [f64], src: &[f64]) {
    let len = dst.len();
    debug_assert_eq!(len, src.len());
    debug_assert!(len < 8);
    let mut c = 0usize;
    if c + 4 <= len {
        let v = loadu_f64x4((&src[c..c + 4]).try_into().unwrap());
        add_store_f64x4((&mut dst[c..c + 4]).try_into().unwrap(), v);
        c += 4;
    }
    if c + 2 <= len {
        let v = loadu_f64x2((&src[c..c + 2]).try_into().unwrap());
        add_store_f64x2((&mut dst[c..c + 2]).try_into().unwrap(), v);
        c += 2;
    }
    if c < len {
        dst[c] += src[c];
    }
}

#[inline]
#[target_feature(enable = "avx512f,avx512dq,avx512vl")]
#[allow(unsafe_code)]
fn add_f64x16_in_place(dst: &mut [f64; 16], vals: &[f64; 16]) {
    let v0 = loadu_f64x8((&vals[0..8]).try_into().unwrap());
    let v1 = loadu_f64x8((&vals[8..16]).try_into().unwrap());
    add_store_f64x8((&mut dst[0..8]).try_into().unwrap(), v0);
    add_store_f64x8((&mut dst[8..16]).try_into().unwrap(), v1);
}

#[inline]
#[target_feature(enable = "avx512f,avx512dq,avx512vl")]
#[allow(unsafe_code)]
fn add_f64x8_in_place(dst: &mut [f64; 8], vals: &[f64; 8]) {
    let v = loadu_f64x8(vals);
    add_store_f64x8(dst, v);
}

/// Accumulates one 16-row `__m512i` of leaf indices (`0..leaf_table.len()`) into `dst[0..16]`.
#[inline]
#[target_feature(enable = "avx512f,avx512dq,avx512vl")]
#[allow(unsafe_code)]
unsafe fn acc_leaves_16(leaves_ptr: *const f64, leaf_slots: __m512i, dst: &mut [f64; 16]) {
    let lo8 = _mm512_castsi512_si256(leaf_slots);
    let hi8 = _mm512_extracti64x4_epi64::<1>(leaf_slots);
    // SAFETY: Every lane of `lo8` lies strictly within `leaves_ptr`'s live leaf table.
    let v_lo = unsafe { gather_f64x8(lo8, leaves_ptr) };
    // SAFETY: Every lane of `hi8` lies strictly within `leaves_ptr`'s live leaf table.
    let v_hi = unsafe { gather_f64x8(hi8, leaves_ptr) };
    add_store_f64x8((&mut dst[0..8]).try_into().unwrap(), v_lo);
    add_store_f64x8((&mut dst[8..16]).try_into().unwrap(), v_hi);
}

/// Accumulates 8 lanes of leaf indices (`0..leaf_table.len()`) into `dst[0..8]` via unmasked
/// 256-bit gathers and stores (zero ZMM transition, zero masked stores).
#[inline]
#[target_feature(enable = "avx512f,avx512dq,avx512vl")]
#[allow(unsafe_code)]
unsafe fn acc_leaves_8(leaves_ptr: *const f64, idx8: __m256i, dst: &mut [f64; 8]) {
    let lo4 = _mm256_castsi256_si128(idx8);
    let hi4 = _mm256_extracti128_si256::<1>(idx8);
    // SAFETY: Every lane of `lo4` lies strictly within `leaves_ptr`'s live leaf table.
    let v0 = unsafe { gather_f64x4(lo4, leaves_ptr) };
    // SAFETY: Every lane of `hi4` lies strictly within `leaves_ptr`'s live leaf table.
    let v1 = unsafe { gather_f64x4(hi4, leaves_ptr) };
    add_store_f64x4((&mut dst[0..4]).try_into().unwrap(), v0);
    add_store_f64x4((&mut dst[4..8]).try_into().unwrap(), v1);
}

/// Accumulates `rem` (`1..=7`) lanes of `idx8` into `dst[0..rem]` via 100% unmasked
/// `256b (4) -> 128b (2) -> scalar (1)` operations (zero `_mm512_mask_storeu_pd`).
#[inline]
#[target_feature(enable = "avx512f,avx512dq,avx512vl")]
#[allow(unsafe_code)]
unsafe fn acc_leaves_tail_lt8(leaves_ptr: *const f64, idx8: __m256i, rem: usize, dst: &mut [f64]) {
    debug_assert!((1..8).contains(&rem) && dst.len() >= rem);
    let mut off = 0usize;
    let rem_lanes = if rem >= 4 {
        let lo4 = _mm256_castsi256_si128(idx8);
        // SAFETY: Lanes `0..4` of `lo4` index strictly within `leaves_ptr`'s live leaf table.
        let v4 = unsafe { gather_f64x4(lo4, leaves_ptr) };
        add_store_f64x4((&mut dst[0..4]).try_into().unwrap(), v4);
        off = 4;
        _mm256_extracti128_si256::<1>(idx8)
    } else {
        _mm256_castsi256_si128(idx8)
    };
    let tail = rem - off;
    if tail >= 2 {
        let s0 = _mm_cvtsi128_si32(rem_lanes) as u32 as usize;
        let s1 = _mm_extract_epi32::<1>(rem_lanes) as u32 as usize;
        // SAFETY: Enabled lane `off` indexes strictly within `leaves_ptr`'s live leaf table.
        let p0 = unsafe { leaves_ptr.add(s0) };
        // SAFETY: `p0` points to an initialized `f64` within `leaves_ptr`'s live provenance.
        let l0 = unsafe { *p0 };
        // SAFETY: Enabled lane `off + 1` indexes strictly within `leaves_ptr`'s live leaf table.
        let p1 = unsafe { leaves_ptr.add(s1) };
        // SAFETY: `p1` points to an initialized `f64` within `leaves_ptr`'s live provenance.
        let l1 = unsafe { *p1 };
        let v2 = _mm_set_pd(l1, l0);
        add_store_f64x2((&mut dst[off..off + 2]).try_into().unwrap(), v2);
        if tail == 3 {
            let s2 = _mm_extract_epi32::<2>(rem_lanes) as u32 as usize;
            // SAFETY: Enabled lane `off + 2` indexes strictly within `leaves_ptr`'s live leaf table.
            let p2 = unsafe { leaves_ptr.add(s2) };
            // SAFETY: `p2` points to an initialized `f64` within `leaves_ptr`'s live provenance.
            dst[off + 2] += unsafe { *p2 };
        }
    } else if tail == 1 {
        let s0 = _mm_cvtsi128_si32(rem_lanes) as u32 as usize;
        // SAFETY: Enabled lane `off` indexes strictly within `leaves_ptr`'s live leaf table.
        let p0 = unsafe { leaves_ptr.add(s0) };
        // SAFETY: `p0` points to an initialized `f64` within `leaves_ptr`'s live provenance.
        dst[off] += unsafe { *p0 };
    }
}

/// Accumulates `rem` (`1..=15`) lanes of `leaf_slots` into `dst[0..rem]` via 100% unmasked
/// `512b (8) -> 256b (4) -> 128b (2) -> scalar (1)` operations (zero `_mm512_mask_storeu_pd`).
#[inline]
#[target_feature(enable = "avx512f,avx512dq,avx512vl")]
#[allow(unsafe_code)]
unsafe fn acc_leaves_tail(
    leaves_ptr: *const f64,
    leaf_slots: __m512i,
    rem: usize,
    dst: &mut [f64],
) {
    debug_assert!((1..16).contains(&rem) && dst.len() >= rem);
    let lo8 = _mm512_castsi512_si256(leaf_slots);
    if rem >= 8 {
        // SAFETY: Lanes `0..8` of `lo8` index strictly within `leaves_ptr`'s live leaf table.
        let v_lo = unsafe { gather_f64x8(lo8, leaves_ptr) };
        add_store_f64x8((&mut dst[0..8]).try_into().unwrap(), v_lo);
        if rem > 8 {
            let hi8 = _mm512_extracti64x4_epi64::<1>(leaf_slots);
            // SAFETY: Lanes `0..(rem - 8)` of `hi8` index strictly within `leaves_ptr`.
            unsafe { acc_leaves_tail_lt8(leaves_ptr, hi8, rem - 8, &mut dst[8..rem]) };
        }
    } else {
        // SAFETY: Lanes `0..rem` of `lo8` index strictly within `leaves_ptr`.
        unsafe { acc_leaves_tail_lt8(leaves_ptr, lo8, rem, &mut dst[..rem]) };
    }
}

/// Stores `rem` (`1..=7`) lanes of `idx8` from `leaves_ptr` into `dst[0..rem]` via 100% unmasked
/// `256b (4) -> 128b (2) -> scalar (1)` operations (zero `_mm512_mask_storeu_pd`).
#[inline]
#[target_feature(enable = "avx512f,avx512dq,avx512vl")]
#[allow(unsafe_code)]
unsafe fn store_leaves_tail_lt8(
    leaves_ptr: *const f64,
    idx8: __m256i,
    rem: usize,
    dst: &mut [f64],
) {
    debug_assert!((1..8).contains(&rem) && dst.len() >= rem);
    let mut off = 0usize;
    let rem_lanes = if rem >= 4 {
        let lo4 = _mm256_castsi256_si128(idx8);
        // SAFETY: Lanes `0..4` of `lo4` index strictly within `leaves_ptr`'s live leaf table.
        let v4 = unsafe { gather_f64x4(lo4, leaves_ptr) };
        storeu_f64x4((&mut dst[0..4]).try_into().unwrap(), v4);
        off = 4;
        _mm256_extracti128_si256::<1>(idx8)
    } else {
        _mm256_castsi256_si128(idx8)
    };
    let tail = rem - off;
    if tail >= 2 {
        let s0 = _mm_cvtsi128_si32(rem_lanes) as u32 as usize;
        let s1 = _mm_extract_epi32::<1>(rem_lanes) as u32 as usize;
        // SAFETY: Enabled lane `off` indexes strictly within `leaves_ptr`'s live leaf table.
        let p0 = unsafe { leaves_ptr.add(s0) };
        // SAFETY: `p0` points to an initialized `f64` within `leaves_ptr`'s live provenance.
        let l0 = unsafe { *p0 };
        // SAFETY: Enabled lane `off + 1` indexes strictly within `leaves_ptr`'s live leaf table.
        let p1 = unsafe { leaves_ptr.add(s1) };
        // SAFETY: `p1` points to an initialized `f64` within `leaves_ptr`'s live provenance.
        let l1 = unsafe { *p1 };
        let v2 = _mm_set_pd(l1, l0);
        storeu_f64x2((&mut dst[off..off + 2]).try_into().unwrap(), v2);
        if tail == 3 {
            let s2 = _mm_extract_epi32::<2>(rem_lanes) as u32 as usize;
            // SAFETY: Enabled lane `off + 2` indexes strictly within `leaves_ptr`'s live leaf table.
            let p2 = unsafe { leaves_ptr.add(s2) };
            // SAFETY: `p2` points to an initialized `f64` within `leaves_ptr`'s live provenance.
            dst[off + 2] = unsafe { *p2 };
        }
    } else if tail == 1 {
        let s0 = _mm_cvtsi128_si32(rem_lanes) as u32 as usize;
        // SAFETY: Enabled lane `off` indexes strictly within `leaves_ptr`'s live leaf table.
        let p0 = unsafe { leaves_ptr.add(s0) };
        // SAFETY: `p0` points to an initialized `f64` within `leaves_ptr`'s live provenance.
        dst[off] = unsafe { *p0 };
    }
}

/// Stores `rem` (`1..=15`) lanes of `leaf_slots` from `leaves_ptr` into `dst[0..rem]` via 100%
/// unmasked `512b (8) -> 256b (4) -> 128b (2) -> scalar (1)` operations.
#[inline]
#[target_feature(enable = "avx512f,avx512dq,avx512vl")]
#[allow(unsafe_code)]
unsafe fn store_leaves_tail(
    leaves_ptr: *const f64,
    leaf_slots: __m512i,
    rem: usize,
    dst: &mut [f64],
) {
    debug_assert!((1..16).contains(&rem) && dst.len() >= rem);
    let lo8 = _mm512_castsi512_si256(leaf_slots);
    if rem >= 8 {
        // SAFETY: Lanes `0..8` of `lo8` index strictly within `leaves_ptr`'s live leaf table.
        let v_lo = unsafe { gather_f64x8(lo8, leaves_ptr) };
        storeu_f64x8((&mut dst[0..8]).try_into().unwrap(), v_lo);
        if rem > 8 {
            let hi8 = _mm512_extracti64x4_epi64::<1>(leaf_slots);
            // SAFETY: Lanes `0..(rem - 8)` of `hi8` index strictly within `leaves_ptr`.
            unsafe { store_leaves_tail_lt8(leaves_ptr, hi8, rem - 8, &mut dst[8..rem]) };
        }
    } else {
        // SAFETY: Lanes `0..rem` of `lo8` index strictly within `leaves_ptr`.
        unsafe { store_leaves_tail_lt8(leaves_ptr, lo8, rem, &mut dst[..rem]) };
    }
}

/// Accumulates one vector-leaf row `dst[0..K] += leaf_values[lid * K .. (lid + 1) * K]` using
/// 100% unmasked width-decomposed `512b (8) + 256b (4) + 128b (2) + scalar (1)` IEEE-754
/// additions (zero `_mm512_mask_storeu_pd`, zero FMA, zero OOB access).
#[inline]
#[target_feature(enable = "avx512f,avx512dq,avx512vl")]
fn acc_vector_leaf_row_avx512(
    dst_row: &mut [f64],
    lid: u32,
    leaf_values: &[f64],
    num_outputs: usize,
) {
    let base = (lid as usize) * num_outputs;
    let src_row = &leaf_values[base..base + num_outputs];
    debug_assert_eq!(dst_row.len(), num_outputs);
    match num_outputs {
        1 => {
            dst_row[0] += src_row[0];
        }
        2 => {
            let v = loadu_f64x2(src_row.try_into().unwrap());
            add_store_f64x2(dst_row.try_into().unwrap(), v);
        }
        3 => {
            let v = loadu_f64x2((&src_row[0..2]).try_into().unwrap());
            add_store_f64x2((&mut dst_row[0..2]).try_into().unwrap(), v);
            dst_row[2] += src_row[2];
        }
        4 => {
            let v = loadu_f64x4(src_row.try_into().unwrap());
            add_store_f64x4(dst_row.try_into().unwrap(), v);
        }
        5 => {
            let v = loadu_f64x4((&src_row[0..4]).try_into().unwrap());
            add_store_f64x4((&mut dst_row[0..4]).try_into().unwrap(), v);
            dst_row[4] += src_row[4];
        }
        6 => {
            let v4 = loadu_f64x4((&src_row[0..4]).try_into().unwrap());
            add_store_f64x4((&mut dst_row[0..4]).try_into().unwrap(), v4);
            let v2 = loadu_f64x2((&src_row[4..6]).try_into().unwrap());
            add_store_f64x2((&mut dst_row[4..6]).try_into().unwrap(), v2);
        }
        7 => {
            let v4 = loadu_f64x4((&src_row[0..4]).try_into().unwrap());
            add_store_f64x4((&mut dst_row[0..4]).try_into().unwrap(), v4);
            let v2 = loadu_f64x2((&src_row[4..6]).try_into().unwrap());
            add_store_f64x2((&mut dst_row[4..6]).try_into().unwrap(), v2);
            dst_row[6] += src_row[6];
        }
        8 => {
            let v = loadu_f64x8(src_row.try_into().unwrap());
            add_store_f64x8(dst_row.try_into().unwrap(), v);
        }
        _ => {
            let mut c = 0usize;
            while c + 8 <= num_outputs {
                let v = loadu_f64x8((&src_row[c..c + 8]).try_into().unwrap());
                add_store_f64x8((&mut dst_row[c..c + 8]).try_into().unwrap(), v);
                c += 8;
            }
            if c < num_outputs {
                add_f64_tail_unmasked(&mut dst_row[c..], &src_row[c..]);
            }
        }
    }
}

#[inline]
#[target_feature(enable = "avx512f,avx512dq,avx512vl")]
fn acc_vector_leaf_rows_avx512(
    out_rows: &mut [f64],
    lids: &[u32],
    leaf_values: &[f64],
    num_outputs: usize,
) {
    for (lane, &lid) in lids.iter().enumerate() {
        let off = lane * num_outputs;
        acc_vector_leaf_row_avx512(
            &mut out_rows[off..off + num_outputs],
            lid,
            leaf_values,
            num_outputs,
        );
    }
}

// ============================================================================
// AVX-512 NaN Scanner & 16x16 In-Register u32 Matrix Transpose
// ============================================================================

#[target_feature(enable = "avx512f,avx512dq,avx512vl")]
#[allow(unsafe_code)]
fn slice_has_nan_f32_impl(slice: &[f32]) -> bool {
    let ptr = slice.as_ptr();
    let len = slice.len();
    let mut i = 0usize;
    while i + 32 <= len {
        // SAFETY: `i + 32 <= len`, so `ptr.add(i)` covers 16 live `f32`s.
        let p0 = unsafe { ptr.add(i) };
        let v0 = loadu_f32x16(p0);
        // SAFETY: `i + 32 <= len`, so `ptr.add(i + 16)` covers 16 live `f32`s.
        let p1 = unsafe { ptr.add(i + 16) };
        let v1 = loadu_f32x16(p1);
        let m0 = cmp_ps_mask_512::<_CMP_UNORD_Q>(v0, v0);
        let m1 = cmp_ps_mask_512::<_CMP_UNORD_Q>(v1, v1);
        if (m0 | m1) != 0 {
            return true;
        }
        i += 32;
    }
    if i + 16 <= len {
        // SAFETY: `i + 16 <= len`, so `ptr.add(i)` covers 16 live `f32`s.
        let p = unsafe { ptr.add(i) };
        let v = loadu_f32x16(p);
        if cmp_ps_mask_512::<_CMP_UNORD_Q>(v, v) != 0 {
            return true;
        }
        i += 16;
    }
    let rem = len - i;
    if rem > 0 {
        let k_tail: __mmask16 = (1u16 << rem) - 1;
        // SAFETY: `i < len`, so `ptr.add(i)` covers `rem` live `f32`s.
        let p = unsafe { ptr.add(i) };
        // SAFETY: `k_tail` enables strictly lanes `0..rem` within `slice[i..]`; disabled lanes
        // are zeroed to `0.0` (never `NaN`).
        let v = unsafe { maskz_loadu_f32x16(k_tail, p) };
        if cmp_ps_mask_512::<_CMP_UNORD_Q>(v, v) != 0 {
            return true;
        }
    }
    false
}

#[inline]
#[allow(unsafe_code)]
pub(super) fn slice_has_nan_f32(slice: &[f32]) -> bool {
    assert!(
        is_avx512_available(),
        "AVX-512 NaN scan invoked without CPU support"
    );
    // SAFETY: Runtime support for avx512f+avx512dq+avx512vl on x86_64 was verified via
    // is_avx512_available() prior to dispatch.
    unsafe { slice_has_nan_f32_impl(slice) }
}

/// 4-stage AVX-512 `16x16` 32-bit in-register matrix transpose (`c[tree][row]` -> `c[row][tree]`).
///
/// Stage 1: `_mm512_unpacklo/hi_epi32` (interleave pairs of columns inside each 128-bit lane).
/// Stage 2: `_mm512_unpacklo/hi_epi64` (form 4-element contiguous row segments per 128-bit lane).
/// Stage 3: `_mm512_shuffle_i32x4::<0x44 / 0xEE>` (group row blocks `0..8` and `8..16` by 8 trees).
/// Stage 4: `_mm512_shuffle_i32x4::<0x88 / 0xDD>` (assemble full 16-tree row vectors `0..16`).
#[inline]
#[target_feature(enable = "avx512f,avx512dq,avx512vl")]
pub(super) fn transpose_u32_16x16(c: &mut [__m512i; 16]) {
    let t0 = _mm512_unpacklo_epi32(c[0], c[1]);
    let t1 = _mm512_unpackhi_epi32(c[0], c[1]);
    let t2 = _mm512_unpacklo_epi32(c[2], c[3]);
    let t3 = _mm512_unpackhi_epi32(c[2], c[3]);
    let t4 = _mm512_unpacklo_epi32(c[4], c[5]);
    let t5 = _mm512_unpackhi_epi32(c[4], c[5]);
    let t6 = _mm512_unpacklo_epi32(c[6], c[7]);
    let t7 = _mm512_unpackhi_epi32(c[6], c[7]);
    let t8 = _mm512_unpacklo_epi32(c[8], c[9]);
    let t9 = _mm512_unpackhi_epi32(c[8], c[9]);
    let t10 = _mm512_unpacklo_epi32(c[10], c[11]);
    let t11 = _mm512_unpackhi_epi32(c[10], c[11]);
    let t12 = _mm512_unpacklo_epi32(c[12], c[13]);
    let t13 = _mm512_unpackhi_epi32(c[12], c[13]);
    let t14 = _mm512_unpacklo_epi32(c[14], c[15]);
    let t15 = _mm512_unpackhi_epi32(c[14], c[15]);

    let s0 = _mm512_unpacklo_epi64(t0, t2);
    let s1 = _mm512_unpackhi_epi64(t0, t2);
    let s2 = _mm512_unpacklo_epi64(t1, t3);
    let s3 = _mm512_unpackhi_epi64(t1, t3);
    let s4 = _mm512_unpacklo_epi64(t4, t6);
    let s5 = _mm512_unpackhi_epi64(t4, t6);
    let s6 = _mm512_unpacklo_epi64(t5, t7);
    let s7 = _mm512_unpackhi_epi64(t5, t7);
    let s8 = _mm512_unpacklo_epi64(t8, t10);
    let s9 = _mm512_unpackhi_epi64(t8, t10);
    let s10 = _mm512_unpacklo_epi64(t9, t11);
    let s11 = _mm512_unpackhi_epi64(t9, t11);
    let s12 = _mm512_unpacklo_epi64(t12, t14);
    let s13 = _mm512_unpackhi_epi64(t12, t14);
    let s14 = _mm512_unpacklo_epi64(t13, t15);
    let s15 = _mm512_unpackhi_epi64(t13, t15);

    let u0 = _mm512_shuffle_i32x4::<0x44>(s0, s4);
    let u1 = _mm512_shuffle_i32x4::<0x44>(s1, s5);
    let u2 = _mm512_shuffle_i32x4::<0x44>(s2, s6);
    let u3 = _mm512_shuffle_i32x4::<0x44>(s3, s7);
    let u4 = _mm512_shuffle_i32x4::<0xEE>(s0, s4);
    let u5 = _mm512_shuffle_i32x4::<0xEE>(s1, s5);
    let u6 = _mm512_shuffle_i32x4::<0xEE>(s2, s6);
    let u7 = _mm512_shuffle_i32x4::<0xEE>(s3, s7);
    let u8 = _mm512_shuffle_i32x4::<0x44>(s8, s12);
    let u9 = _mm512_shuffle_i32x4::<0x44>(s9, s13);
    let u10 = _mm512_shuffle_i32x4::<0x44>(s10, s14);
    let u11 = _mm512_shuffle_i32x4::<0x44>(s11, s15);
    let u12 = _mm512_shuffle_i32x4::<0xEE>(s8, s12);
    let u13 = _mm512_shuffle_i32x4::<0xEE>(s9, s13);
    let u14 = _mm512_shuffle_i32x4::<0xEE>(s10, s14);
    let u15 = _mm512_shuffle_i32x4::<0xEE>(s11, s15);

    c[0] = _mm512_shuffle_i32x4::<0x88>(u0, u8);
    c[1] = _mm512_shuffle_i32x4::<0x88>(u1, u9);
    c[2] = _mm512_shuffle_i32x4::<0x88>(u2, u10);
    c[3] = _mm512_shuffle_i32x4::<0x88>(u3, u11);
    c[4] = _mm512_shuffle_i32x4::<0xDD>(u0, u8);
    c[5] = _mm512_shuffle_i32x4::<0xDD>(u1, u9);
    c[6] = _mm512_shuffle_i32x4::<0xDD>(u2, u10);
    c[7] = _mm512_shuffle_i32x4::<0xDD>(u3, u11);
    c[8] = _mm512_shuffle_i32x4::<0x88>(u4, u12);
    c[9] = _mm512_shuffle_i32x4::<0x88>(u5, u13);
    c[10] = _mm512_shuffle_i32x4::<0x88>(u6, u14);
    c[11] = _mm512_shuffle_i32x4::<0x88>(u7, u15);
    c[12] = _mm512_shuffle_i32x4::<0xDD>(u4, u12);
    c[13] = _mm512_shuffle_i32x4::<0xDD>(u5, u13);
    c[14] = _mm512_shuffle_i32x4::<0xDD>(u6, u14);
    c[15] = _mm512_shuffle_i32x4::<0xDD>(u7, u15);
}

/// 3-stage AVX2 `8x8` 32-bit in-register matrix transpose (`r[i][j]` -> `r[j][i]`), preserving raw
/// IEEE-754 bit patterns across `-0.0`, subnormals, and quiet/signaling `NaN` payloads.
#[inline]
#[target_feature(enable = "avx512f,avx512dq,avx512vl")]
fn transpose_u32_8x8(r: &mut [__m256i; 8]) {
    let t0 = _mm256_unpacklo_epi32(r[0], r[1]);
    let t1 = _mm256_unpackhi_epi32(r[0], r[1]);
    let t2 = _mm256_unpacklo_epi32(r[2], r[3]);
    let t3 = _mm256_unpackhi_epi32(r[2], r[3]);
    let t4 = _mm256_unpacklo_epi32(r[4], r[5]);
    let t5 = _mm256_unpackhi_epi32(r[4], r[5]);
    let t6 = _mm256_unpacklo_epi32(r[6], r[7]);
    let t7 = _mm256_unpackhi_epi32(r[6], r[7]);

    let s0 = _mm256_unpacklo_epi64(t0, t2);
    let s1 = _mm256_unpackhi_epi64(t0, t2);
    let s2 = _mm256_unpacklo_epi64(t1, t3);
    let s3 = _mm256_unpackhi_epi64(t1, t3);
    let s4 = _mm256_unpacklo_epi64(t4, t6);
    let s5 = _mm256_unpackhi_epi64(t4, t6);
    let s6 = _mm256_unpacklo_epi64(t5, t7);
    let s7 = _mm256_unpackhi_epi64(t5, t7);

    r[0] = _mm256_permute2x128_si256::<0x20>(s0, s4);
    r[1] = _mm256_permute2x128_si256::<0x20>(s1, s5);
    r[2] = _mm256_permute2x128_si256::<0x20>(s2, s6);
    r[3] = _mm256_permute2x128_si256::<0x20>(s3, s7);
    r[4] = _mm256_permute2x128_si256::<0x31>(s0, s4);
    r[5] = _mm256_permute2x128_si256::<0x31>(s1, s5);
    r[6] = _mm256_permute2x128_si256::<0x31>(s2, s6);
    r[7] = _mm256_permute2x128_si256::<0x31>(s3, s7);
}

#[inline]
#[target_feature(enable = "avx512f,avx512dq,avx512vl")]
#[allow(unsafe_code)]
fn loadu_f32_bits_x16(chunk: &[f32; 16]) -> __m512i {
    let ptr = core::ptr::from_ref(chunk).cast::<i32>();
    // SAFETY: `chunk` is a live shared reference to `[f32; 16]` (64 initialized bytes with full
    // 64B provenance); `_mm512_loadu_epi32` requires only 1-byte alignment and preserves raw bits.
    unsafe { _mm512_loadu_epi32(ptr) }
}

#[inline]
#[target_feature(enable = "avx512f,avx512dq,avx512vl")]
#[allow(unsafe_code)]
fn storeu_f32_bits_x16(dst: &mut [f32; 16], v: __m512i) {
    let ptr = core::ptr::from_mut(dst).cast::<i32>();
    // SAFETY: `dst` is a live exclusive reference to `[f32; 16]` (64 writable bytes with full
    // 64B provenance); `_mm512_storeu_epi32` requires only 1-byte alignment and preserves raw bits.
    unsafe { _mm512_storeu_epi32(ptr, v) };
}

#[inline]
#[target_feature(enable = "avx512f,avx512dq,avx512vl")]
#[allow(unsafe_code)]
fn loadu_f32_bits_x8(chunk: &[f32; 8]) -> __m256i {
    let ptr = core::ptr::from_ref(chunk).cast::<__m256i>();
    // SAFETY: `chunk` is a live shared reference to `[f32; 8]` (32 initialized bytes with full
    // 32B provenance); `_mm256_loadu_si256` requires only 1-byte alignment.
    unsafe { _mm256_loadu_si256(ptr) }
}

#[inline]
#[target_feature(enable = "avx512f,avx512dq,avx512vl")]
#[allow(unsafe_code)]
fn storeu_f32_bits_x8(dst: &mut [f32; 8], v: __m256i) {
    let ptr = core::ptr::from_mut(dst).cast::<__m256i>();
    // SAFETY: `dst` is a live exclusive reference to `[f32; 8]` (32 writable bytes with full
    // 32B provenance); `_mm256_storeu_si256` requires only 1-byte alignment.
    unsafe { _mm256_storeu_si256(ptr, v) };
}

#[inline]
#[target_feature(enable = "avx512f,avx512dq,avx512vl")]
#[allow(unsafe_code)]
fn storeu_f32_bits_x4(dst: &mut [f32; 4], v: __m128i) {
    let ptr = core::ptr::from_mut(dst).cast::<__m128i>();
    // SAFETY: `dst` is a live exclusive reference to `[f32; 4]` (16 writable bytes with full
    // 16B provenance); `_mm_storeu_si128` requires only 1-byte alignment.
    unsafe { _mm_storeu_si128(ptr, v) };
}

/// Zero-masked 16-lane `f32` bit load for `1 <= slice.len() <= 15` (STLF-free; Miri-safe).
#[inline]
#[target_feature(enable = "avx512f,avx512dq,avx512vl")]
#[allow(unsafe_code)]
fn maskz_loadu_f32_bits_x16(slice: &[f32]) -> __m512i {
    debug_assert!((1..16).contains(&slice.len()));
    #[cfg(not(miri))]
    {
        let k: __mmask16 = (1u16 << slice.len()) - 1;
        let ptr = slice.as_ptr();
        // SAFETY: `slice` is a live `&[f32]` of exact length `1..=15`, and `k == (1 << len) - 1`
        // enables strictly lanes `0..slice.len()`, so disabled lanes are zeroed without memory reads.
        _mm512_castps_si512(unsafe { _mm512_maskz_loadu_ps(k, ptr) })
    }
    #[cfg(miri)]
    {
        let mut tmp = [0.0f32; 16];
        tmp[..slice.len()].copy_from_slice(slice);
        loadu_f32_bits_x16(&tmp)
    }
}

/// Zero-masked 8-lane `f32` bit load for `1 <= slice.len() <= 8` (unmasked when `len == 8`).
#[inline]
#[target_feature(enable = "avx512f,avx512dq,avx512vl")]
#[allow(unsafe_code)]
fn load_or_maskz_f32_bits_x8(slice: &[f32]) -> __m256i {
    debug_assert!((1..=8).contains(&slice.len()));
    if let Some(arr) = slice.first_chunk::<8>() {
        return loadu_f32_bits_x8(arr);
    }
    #[cfg(not(miri))]
    {
        let k: __mmask8 = ((1u16 << slice.len()) - 1) as __mmask8;
        let ptr = slice.as_ptr();
        // SAFETY: `slice` is a live `&[f32]` of exact length `1..=7`, and `k == (1 << len) - 1`
        // enables strictly lanes `0..slice.len()`, so disabled lanes are zeroed without memory reads.
        _mm256_castps_si256(unsafe { _mm256_maskz_loadu_ps(k, ptr) })
    }
    #[cfg(miri)]
    {
        let mut tmp = [0.0f32; 8];
        tmp[..slice.len()].copy_from_slice(slice);
        loadu_f32_bits_x8(&tmp)
    }
}

/// Unmasked width-decomposed `f32` tail store (`1 <= dst.len() <= 15`):
/// `256b (8 f32) -> 128b (4 f32) -> [f32; 4] (0..3)` — zero masked stores, zero padding writes.
#[inline]
#[target_feature(enable = "avx512f,avx512dq,avx512vl")]
fn store_f32_bits_tail_unmasked(dst: &mut [f32], v: __m512i) {
    let k = dst.len();
    debug_assert!((1..16).contains(&k));
    let mut off = 0usize;
    let rem256 = if k >= 8 {
        storeu_f32_bits_x8(
            (&mut dst[0..8]).try_into().unwrap(),
            _mm512_castsi512_si256(v),
        );
        off = 8;
        _mm512_extracti64x4_epi64::<1>(v)
    } else {
        _mm512_castsi512_si256(v)
    };
    let rem8 = k - off;
    if rem8 == 0 {
        return;
    }
    let rem128 = if rem8 >= 4 {
        storeu_f32_bits_x4(
            (&mut dst[off..off + 4]).try_into().unwrap(),
            _mm256_castsi256_si128(rem256),
        );
        off += 4;
        _mm256_extracti128_si256::<1>(rem256)
    } else {
        _mm256_castsi256_si128(rem256)
    };
    let tail = k - off;
    if tail > 0 {
        let mut tmp4 = [0.0f32; 4];
        storeu_f32_bits_x4(&mut tmp4, rem128);
        dst[off..off + tail].copy_from_slice(&tmp4[..tail]);
    }
}

/// Unmasked width-decomposed 8-lane `f32` tail store (`1 <= dst.len() <= 7`).
#[inline]
#[target_feature(enable = "avx512f,avx512dq,avx512vl")]
fn store_f32_bits_tail8_unmasked(dst: &mut [f32], v: __m256i) {
    let k = dst.len();
    debug_assert!((1..8).contains(&k));
    let mut off = 0usize;
    let rem128 = if k >= 4 {
        storeu_f32_bits_x4(
            (&mut dst[0..4]).try_into().unwrap(),
            _mm256_castsi256_si128(v),
        );
        off = 4;
        _mm256_extracti128_si256::<1>(v)
    } else {
        _mm256_castsi256_si128(v)
    };
    let tail = k - off;
    if tail > 0 {
        let mut tmp4 = [0.0f32; 4];
        storeu_f32_bits_x4(&mut tmp4, rem128);
        dst[off..off + tail].copy_from_slice(&tmp4[..tail]);
    }
}

#[target_feature(enable = "avx512f,avx512dq,avx512vl")]
fn transpose_rm_to_cm_f32_avx512_strided_inner(
    src: &[f32],
    n_rows: usize,
    n_cols: usize,
    src_row_stride: usize,
    dst: &mut [f32],
) {
    let r_body16 = n_rows & !15;
    let c_body16 = n_cols & !15;
    let c_rem = n_cols - c_body16;

    let mut r0 = 0usize;
    while r0 < r_body16 {
        let mut c0 = 0usize;
        while c0 < c_body16 {
            let mut regs = [_mm512_setzero_si512(); 16];
            for (k, reg) in regs.iter_mut().enumerate() {
                let off = (r0 + k) * src_row_stride + c0;
                *reg = loadu_f32_bits_x16((&src[off..off + 16]).try_into().unwrap());
            }
            transpose_u32_16x16(&mut regs);
            for (j, &reg) in regs.iter().enumerate() {
                let off = (c0 + j) * n_rows + r0;
                storeu_f32_bits_x16((&mut dst[off..off + 16]).try_into().unwrap(), reg);
            }
            c0 += 16;
        }

        if c_rem > 8 {
            let mut regs = [_mm512_setzero_si512(); 16];
            for (k, reg) in regs.iter_mut().enumerate() {
                let off = (r0 + k) * src_row_stride + c_body16;
                *reg = maskz_loadu_f32_bits_x16(&src[off..off + c_rem]);
            }
            transpose_u32_16x16(&mut regs);
            for (j, &reg) in regs.iter().take(c_rem).enumerate() {
                let off = (c_body16 + j) * n_rows + r0;
                storeu_f32_bits_x16((&mut dst[off..off + 16]).try_into().unwrap(), reg);
            }
        } else if c_rem > 0 {
            let mut lo8 = [_mm256_setzero_si256(); 8];
            let mut hi8 = [_mm256_setzero_si256(); 8];
            for k in 0..8 {
                let off_lo = (r0 + k) * src_row_stride + c_body16;
                lo8[k] = load_or_maskz_f32_bits_x8(&src[off_lo..off_lo + c_rem]);
                let off_hi = (r0 + 8 + k) * src_row_stride + c_body16;
                hi8[k] = load_or_maskz_f32_bits_x8(&src[off_hi..off_hi + c_rem]);
            }
            transpose_u32_8x8(&mut lo8);
            transpose_u32_8x8(&mut hi8);
            for j in 0..c_rem {
                let off = (c_body16 + j) * n_rows + r0;
                storeu_f32_bits_x8((&mut dst[off..off + 8]).try_into().unwrap(), lo8[j]);
                storeu_f32_bits_x8((&mut dst[off + 8..off + 16]).try_into().unwrap(), hi8[j]);
            }
        }
        r0 += 16;
    }

    let mut r_cur = r_body16;
    if n_rows - r_cur >= 8 {
        let c_body8 = n_cols & !7;
        let c_rem8 = n_cols - c_body8;
        let mut c0 = 0usize;
        while c0 < c_body8 {
            let mut regs = [_mm256_setzero_si256(); 8];
            for (k, reg) in regs.iter_mut().enumerate() {
                let off = (r_cur + k) * src_row_stride + c0;
                *reg = loadu_f32_bits_x8((&src[off..off + 8]).try_into().unwrap());
            }
            transpose_u32_8x8(&mut regs);
            for (j, &reg) in regs.iter().enumerate() {
                let off = (c0 + j) * n_rows + r_cur;
                storeu_f32_bits_x8((&mut dst[off..off + 8]).try_into().unwrap(), reg);
            }
            c0 += 8;
        }
        if c_rem8 > 0 {
            let mut regs = [_mm256_setzero_si256(); 8];
            for (k, reg) in regs.iter_mut().enumerate() {
                let off = (r_cur + k) * src_row_stride + c_body8;
                *reg = load_or_maskz_f32_bits_x8(&src[off..off + c_rem8]);
            }
            transpose_u32_8x8(&mut regs);
            for (j, &reg) in regs.iter().take(c_rem8).enumerate() {
                let off = (c_body8 + j) * n_rows + r_cur;
                storeu_f32_bits_x8((&mut dst[off..off + 8]).try_into().unwrap(), reg);
            }
        }
        r_cur += 8;
    }

    while r_cur < n_rows {
        let row_base = r_cur * src_row_stride;
        for c in 0..n_cols {
            dst[c * n_rows + r_cur] = src[row_base + c];
        }
        r_cur += 1;
    }
}

/// Bit-exact `0`-ULP AVX-512 `16x16` ZMM strided `RowMajor<f32>` -> contiguous `ColMajor<f32>`
/// transpose (`dst[c * n_rows + r] = src[r * src_row_stride + c]`, zero masked stores).
#[inline]
#[allow(unsafe_code)]
pub(super) fn transpose_rm_to_cm_f32_avx512_strided(
    src: &[f32],
    n_rows: usize,
    n_cols: usize,
    src_row_stride: usize,
    dst: &mut [f32],
) {
    assert!(is_avx512_available());
    if n_rows == 0 || n_cols == 0 {
        return;
    }
    assert!(src_row_stride >= n_cols);
    assert!(src.len() >= (n_rows - 1) * src_row_stride + n_cols);
    assert!(dst.len() >= n_rows * n_cols);
    // SAFETY: Runtime `avx512f+dq+vl` and all slice bounds were verified above.
    unsafe {
        transpose_rm_to_cm_f32_avx512_strided_inner(src, n_rows, n_cols, src_row_stride, dst);
    }
}

/// Bit-exact `0`-ULP AVX-512 `16x16` ZMM packed `RowMajor<f32>` -> `ColMajor<f32>` transpose.
#[inline]
pub(super) fn transpose_rm_to_cm_f32_avx512(
    src: &[f32],
    n_rows: usize,
    n_cols: usize,
    dst: &mut [f32],
) {
    transpose_rm_to_cm_f32_avx512_strided(src, n_rows, n_cols, n_cols, dst);
}

#[target_feature(enable = "avx512f,avx512dq,avx512vl")]
fn transpose_cm_to_rm_strided_f32_avx512_inner(
    cols: &[&[f32]],
    count: usize,
    row_stride: usize,
    dst: &mut [f32],
) {
    let n_cols = cols.len();
    let r_body16 = count & !15;
    let c_body16 = n_cols & !15;
    let c_rem = n_cols - c_body16;

    let mut r0 = 0usize;
    while r0 < r_body16 {
        let mut c0 = 0usize;
        while c0 < c_body16 {
            let mut regs = [_mm512_setzero_si512(); 16];
            for (j, reg) in regs.iter_mut().enumerate() {
                let col = cols[c0 + j];
                *reg = loadu_f32_bits_x16((&col[r0..r0 + 16]).try_into().unwrap());
            }
            transpose_u32_16x16(&mut regs);
            for (k, &reg) in regs.iter().enumerate() {
                let off = (r0 + k) * row_stride + c0;
                storeu_f32_bits_x16((&mut dst[off..off + 16]).try_into().unwrap(), reg);
            }
            c0 += 16;
        }
        if c_rem > 0 {
            let mut regs = [_mm512_setzero_si512(); 16];
            for (j, reg) in regs.iter_mut().take(c_rem).enumerate() {
                let col = cols[c_body16 + j];
                *reg = loadu_f32_bits_x16((&col[r0..r0 + 16]).try_into().unwrap());
            }
            transpose_u32_16x16(&mut regs);
            for (k, &reg) in regs.iter().enumerate() {
                let off = (r0 + k) * row_stride + c_body16;
                store_f32_bits_tail_unmasked(&mut dst[off..off + c_rem], reg);
            }
        }
        r0 += 16;
    }

    let mut r_cur = r_body16;
    if count - r_cur >= 8 {
        let c_body8 = n_cols & !7;
        let c_rem8 = n_cols - c_body8;
        let mut c0 = 0usize;
        while c0 < c_body8 {
            let mut regs = [_mm256_setzero_si256(); 8];
            for (j, reg) in regs.iter_mut().enumerate() {
                let col = cols[c0 + j];
                *reg = loadu_f32_bits_x8((&col[r_cur..r_cur + 8]).try_into().unwrap());
            }
            transpose_u32_8x8(&mut regs);
            for (k, &reg) in regs.iter().enumerate() {
                let off = (r_cur + k) * row_stride + c0;
                storeu_f32_bits_x8((&mut dst[off..off + 8]).try_into().unwrap(), reg);
            }
            c0 += 8;
        }
        if c_rem8 > 0 {
            let mut regs = [_mm256_setzero_si256(); 8];
            for (j, reg) in regs.iter_mut().take(c_rem8).enumerate() {
                let col = cols[c_body8 + j];
                *reg = loadu_f32_bits_x8((&col[r_cur..r_cur + 8]).try_into().unwrap());
            }
            transpose_u32_8x8(&mut regs);
            for (k, &reg) in regs.iter().enumerate() {
                let off = (r_cur + k) * row_stride + c_body8;
                store_f32_bits_tail8_unmasked(&mut dst[off..off + c_rem8], reg);
            }
        }
        r_cur += 8;
    }

    while r_cur < count {
        let row_base = r_cur * row_stride;
        for (c, col) in cols.iter().enumerate() {
            dst[row_base + c] = col[r_cur];
        }
        r_cur += 1;
    }
}

/// Bit-exact `0`-ULP AVX-512 `16x16` ZMM `ColMajorView<f32>` -> strided `RowMajor<f32>` staging
/// transpose (`dst[r * row_stride + c] = view.col(c)[row_start + r]`), consuming full `64 B`
/// input cache lines per column (defeating power-of-2 `ld` set eviction) without touching padding
/// columns `n_cols..row_stride` or emitting masked stores.
#[inline]
#[allow(unsafe_code)]
pub(super) fn transpose_cm_to_rm_strided_f32_avx512(
    view: ColMajorView<'_, f32>,
    row_start: usize,
    count: usize,
    row_stride: usize,
    dst: &mut [f32],
) -> Result<()> {
    assert!(is_avx512_available());
    let n_cols = view.n_cols();
    if count == 0 || n_cols == 0 {
        return Ok(());
    }
    assert!(row_stride >= n_cols);
    assert!(dst.len() >= (count - 1) * row_stride + n_cols);

    // Zero-alloc stack staging of up to `COL_MAJOR_TILE_MAX_COLS` (`64`) column slices per wave.
    let mut col_start = 0usize;
    while col_start < n_cols {
        let chunk_cols = (n_cols - col_start).min(COL_MAJOR_TILE_MAX_COLS);
        let mut slices: [&[f32]; COL_MAJOR_TILE_MAX_COLS] = [&[]; COL_MAJOR_TILE_MAX_COLS];
        for (j, slot) in slices.iter_mut().take(chunk_cols).enumerate() {
            *slot = view.col_slice(col_start + j, row_start..row_start + count)?;
        }
        let dst_sub = &mut dst[col_start..];
        // SAFETY: Runtime `avx512f+dq+vl`, exact slice lengths (`== count`), and `dst_sub` bounds
        // were verified above.
        unsafe {
            transpose_cm_to_rm_strided_f32_avx512_inner(
                &slices[..chunk_cols],
                count,
                row_stride,
                dst_sub,
            );
        }
        col_start += chunk_cols;
    }
    Ok(())
}

// ============================================================================
// FlatArrayTreeF32 16x f32 ZMM-Table Traversal (D in 1..=6 + Masked 1..=15 Tail)
// ============================================================================

#[inline]
#[target_feature(enable = "avx512f,avx512dq,avx512vl")]
fn row_offsets_16(n_cols: usize) -> __m512i {
    let s = n_cols as i32;
    _mm512_setr_epi32(
        0,
        s,
        2 * s,
        3 * s,
        4 * s,
        5 * s,
        6 * s,
        7 * s,
        8 * s,
        9 * s,
        10 * s,
        11 * s,
        12 * s,
        13 * s,
        14 * s,
        15 * s,
    )
}

#[inline]
#[target_feature(enable = "avx512f,avx512dq,avx512vl")]
fn row_offsets_8(n_cols: usize) -> __m256i {
    let s = n_cols as i32;
    _mm256_setr_epi32(0, s, 2 * s, 3 * s, 4 * s, 5 * s, 6 * s, 7 * s)
}

#[inline]
#[target_feature(enable = "avx512f,avx512dq,avx512vl")]
fn cmp_root_256<const MIXED_DEF: bool>(vals: __m256, thr: __m256, dr: bool) -> __m256i {
    let mask = if MIXED_DEF && dr {
        _mm256_cmp_ps::<_CMP_NLE_UQ>(vals, thr)
    } else {
        _mm256_cmp_ps::<_CMP_GT_OQ>(vals, thr)
    };
    _mm256_castps_si256(mask)
}

#[inline]
#[target_feature(enable = "avx512f,avx512dq,avx512vl")]
fn cmp_go_right_256<const MIXED_DEF: bool>(vals: __m256, thr: __m256, dr: __m256) -> __m256i {
    let gt = _mm256_cmp_ps::<_CMP_GT_OQ>(vals, thr);
    let mask = if MIXED_DEF {
        let unord = _mm256_cmp_ps::<_CMP_UNORD_Q>(vals, thr);
        _mm256_or_ps(gt, _mm256_and_ps(unord, dr))
    } else {
        gt
    };
    _mm256_castps_si256(mask)
}

/// Preloaded YMM/ZMM register tables for dual-chain `2x8` [`FlatArrayTreeF32`] traversal
/// (`1 <= D <= 6`), issuing two independent 8-lane `_mm256_i32gather_ps` chains (`idx_lo`,
/// `idx_hi`) with 1-op permutes at every level (`vpermd/ps` levels 1–3, `vpermt2d/ps ymm`
/// level 4, `vpermt2d/ps zmm` level 5) and combining the 16 leaf indices for unmasked 512-bit
/// `f64` leaf accumulation.
struct ArrayTables512 {
    twos_8: __m256i,
    leaf_mask_8: __m256i,
    feat0_bcast_8: __m256i,
    elem0_lo: __m256i,
    elem0_hi: __m256i,
    thr0_8: __m256,
    dr0: bool,
    feat0_7: __m256i,
    thr0_7: __m256,
    dr0_7: __m256,
    feat8_15: __m256i,
    thr8_15: __m256,
    dr8_15: __m256,
    feat16_23: __m256i,
    feat24_31: __m256i,
    thr16_23: __m256,
    thr24_31: __m256,
    dr16_23: __m256,
    dr24_31: __m256,
    feat32_47: __m512i,
    feat48_63: __m512i,
    thr32_47: __m512,
    thr48_63: __m512,
    dr32_47: __m512i,
    dr48_63: __m512i,
}

impl ArrayTables512 {
    #[inline]
    #[target_feature(enable = "avx512f,avx512dq,avx512vl")]
    fn load<const D: usize, const MIXED_DEF: bool>(
        arr: &FlatArrayTreeF32,
        row_offsets: __m512i,
    ) -> Self {
        let zero_i8 = _mm256_setzero_si256();
        let zero_f8 = _mm256_setzero_ps();
        let zero_i16 = _mm512_setzero_si512();
        let zero_f16 = _mm512_setzero_ps();
        let row_offsets_lo = _mm512_castsi512_si256(row_offsets);
        let row_offsets_hi = _mm512_extracti64x4_epi64::<1>(row_offsets);
        let feat0_bcast_8 = _mm256_set1_epi32(arr.features[1] as i32);
        let elem0_lo = _mm256_add_epi32(row_offsets_lo, feat0_bcast_8);
        let elem0_hi = _mm256_add_epi32(row_offsets_hi, feat0_bcast_8);
        let thr0_8 = _mm256_set1_ps(arr.thresholds[1]);
        let dr0 = MIXED_DEF && arr.def_right_mask[1] != 0;

        let (feat0_7, thr0_7, dr0_7) = if D >= 2 {
            (
                loadu_u32x8((&arr.features[0..8]).try_into().unwrap()),
                loadu_f32x8_arr((&arr.thresholds[0..8]).try_into().unwrap()),
                if MIXED_DEF {
                    _mm256_castsi256_ps(loadu_u32x8(
                        (&arr.def_right_mask[0..8]).try_into().unwrap(),
                    ))
                } else {
                    zero_f8
                },
            )
        } else {
            (zero_i8, zero_f8, zero_f8)
        };

        let (feat8_15, thr8_15, dr8_15) = if D >= 4 {
            (
                loadu_u32x8((&arr.features[8..16]).try_into().unwrap()),
                loadu_f32x8_arr((&arr.thresholds[8..16]).try_into().unwrap()),
                if MIXED_DEF {
                    _mm256_castsi256_ps(loadu_u32x8(
                        (&arr.def_right_mask[8..16]).try_into().unwrap(),
                    ))
                } else {
                    zero_f8
                },
            )
        } else {
            (zero_i8, zero_f8, zero_f8)
        };

        let (feat16_23, feat24_31, thr16_23, thr24_31, dr16_23, dr24_31) = if D >= 5 {
            (
                loadu_u32x8((&arr.features[16..24]).try_into().unwrap()),
                loadu_u32x8((&arr.features[24..32]).try_into().unwrap()),
                loadu_f32x8_arr((&arr.thresholds[16..24]).try_into().unwrap()),
                loadu_f32x8_arr((&arr.thresholds[24..32]).try_into().unwrap()),
                if MIXED_DEF {
                    _mm256_castsi256_ps(loadu_u32x8(
                        (&arr.def_right_mask[16..24]).try_into().unwrap(),
                    ))
                } else {
                    zero_f8
                },
                if MIXED_DEF {
                    _mm256_castsi256_ps(loadu_u32x8(
                        (&arr.def_right_mask[24..32]).try_into().unwrap(),
                    ))
                } else {
                    zero_f8
                },
            )
        } else {
            (zero_i8, zero_i8, zero_f8, zero_f8, zero_f8, zero_f8)
        };

        let (feat32_47, feat48_63, thr32_47, thr48_63, dr32_47, dr48_63) = if D == 6 {
            (
                loadu_u32x16((&arr.features[32..48]).try_into().unwrap()),
                loadu_u32x16((&arr.features[48..64]).try_into().unwrap()),
                loadu_f32x16_arr((&arr.thresholds[32..48]).try_into().unwrap()),
                loadu_f32x16_arr((&arr.thresholds[48..64]).try_into().unwrap()),
                if MIXED_DEF {
                    loadu_u32x16((&arr.def_right_mask[32..48]).try_into().unwrap())
                } else {
                    zero_i16
                },
                if MIXED_DEF {
                    loadu_u32x16((&arr.def_right_mask[48..64]).try_into().unwrap())
                } else {
                    zero_i16
                },
            )
        } else {
            (zero_i16, zero_i16, zero_f16, zero_f16, zero_i16, zero_i16)
        };

        Self {
            twos_8: _mm256_set1_epi32(2),
            leaf_mask_8: _mm256_set1_epi32((1i32 << D) - 1),
            feat0_bcast_8,
            elem0_lo,
            elem0_hi,
            thr0_8,
            dr0,
            feat0_7,
            thr0_7,
            dr0_7,
            feat8_15,
            thr8_15,
            dr8_15,
            feat16_23,
            feat24_31,
            thr16_23,
            thr24_31,
            dr16_23,
            dr24_31,
            feat32_47,
            feat48_63,
            thr32_47,
            thr48_63,
            dr32_47,
            dr48_63,
        }
    }

    /// Evaluates 16 consecutive `RowMajor<f32>` rows across levels `0..D` (`1 <= D <= 6`) via
    /// two independent 8-lane `_mm256_i32gather_ps` chains (`idx_lo`, `idx_hi`), returning the
    /// combined 16 terminal leaf slot indices in `0..(1 << D)`.
    ///
    /// # Safety
    /// Caller guarantees `base_ptr` derives from a live `&[f32]` covering at least `16 * n_cols`
    /// elements, `16 * n_cols <= i32::MAX as usize`, and every materialized `arr.features < n_cols`.
    #[inline]
    #[target_feature(enable = "avx512f,avx512dq,avx512vl")]
    #[allow(unsafe_code)]
    unsafe fn eval_16_leaves<const D: usize, const MIXED_DEF: bool>(
        &self,
        base_ptr: *const f32,
        row_offsets: __m512i,
    ) -> __m512i {
        let row_offsets_lo = _mm512_castsi512_si256(row_offsets);
        let row_offsets_hi = _mm512_extracti64x4_epi64::<1>(row_offsets);

        // Level 0 (idx = 1 -> idx in {2, 3}): dual independent 8-lane YMM gathers.
        // SAFETY: Validated `feature < n_cols`, `16 * n_cols <= i32::MAX`, `base_ptr` covers 16 rows.
        let vals0_lo = unsafe { gather_f32x8(self.elem0_lo, base_ptr) };
        // SAFETY: Same contract for rows `8..16`.
        let vals0_hi = unsafe { gather_f32x8(self.elem0_hi, base_ptr) };
        let gr0_lo = cmp_root_256::<MIXED_DEF>(vals0_lo, self.thr0_8, self.dr0);
        let gr0_hi = cmp_root_256::<MIXED_DEF>(vals0_hi, self.thr0_8, self.dr0);
        let mut idx_lo = _mm256_sub_epi32(self.twos_8, gr0_lo);
        let mut idx_hi = _mm256_sub_epi32(self.twos_8, gr0_hi);

        // Level 1 (idx in {2, 3}): 1-op YMM permute over [0..8].
        if D >= 2 {
            let fa = _mm256_permutevar8x32_epi32(self.feat0_7, idx_lo);
            let fb = _mm256_permutevar8x32_epi32(self.feat0_7, idx_hi);
            let ea = _mm256_add_epi32(row_offsets_lo, fa);
            let eb = _mm256_add_epi32(row_offsets_hi, fb);
            // SAFETY: Validated `feature < n_cols` and `base_ptr` covers 16 rows.
            let va = unsafe { gather_f32x8(ea, base_ptr) };
            // SAFETY: Same contract for rows `8..16`.
            let vb = unsafe { gather_f32x8(eb, base_ptr) };
            let ta = _mm256_permutevar8x32_ps(self.thr0_7, idx_lo);
            let tb = _mm256_permutevar8x32_ps(self.thr0_7, idx_hi);
            let (dra, drb) = if MIXED_DEF {
                (
                    _mm256_permutevar8x32_ps(self.dr0_7, idx_lo),
                    _mm256_permutevar8x32_ps(self.dr0_7, idx_hi),
                )
            } else {
                (self.thr0_8, self.thr0_8)
            };
            idx_lo = _mm256_sub_epi32(
                _mm256_slli_epi32::<1>(idx_lo),
                cmp_go_right_256::<MIXED_DEF>(va, ta, dra),
            );
            idx_hi = _mm256_sub_epi32(
                _mm256_slli_epi32::<1>(idx_hi),
                cmp_go_right_256::<MIXED_DEF>(vb, tb, drb),
            );
        }

        // Level 2 (idx in 4..8): 1-op YMM permute over [0..8].
        if D >= 3 {
            let fa = _mm256_permutevar8x32_epi32(self.feat0_7, idx_lo);
            let fb = _mm256_permutevar8x32_epi32(self.feat0_7, idx_hi);
            let ea = _mm256_add_epi32(row_offsets_lo, fa);
            let eb = _mm256_add_epi32(row_offsets_hi, fb);
            // SAFETY: Validated `feature < n_cols` and `base_ptr` covers 16 rows.
            let va = unsafe { gather_f32x8(ea, base_ptr) };
            // SAFETY: Same contract for rows `8..16`.
            let vb = unsafe { gather_f32x8(eb, base_ptr) };
            let ta = _mm256_permutevar8x32_ps(self.thr0_7, idx_lo);
            let tb = _mm256_permutevar8x32_ps(self.thr0_7, idx_hi);
            let (dra, drb) = if MIXED_DEF {
                (
                    _mm256_permutevar8x32_ps(self.dr0_7, idx_lo),
                    _mm256_permutevar8x32_ps(self.dr0_7, idx_hi),
                )
            } else {
                (self.thr0_8, self.thr0_8)
            };
            idx_lo = _mm256_sub_epi32(
                _mm256_slli_epi32::<1>(idx_lo),
                cmp_go_right_256::<MIXED_DEF>(va, ta, dra),
            );
            idx_hi = _mm256_sub_epi32(
                _mm256_slli_epi32::<1>(idx_hi),
                cmp_go_right_256::<MIXED_DEF>(vb, tb, drb),
            );
        }

        // Level 3 (idx in 8..16): 1-op YMM permute over [8..16] (bits [2:0] == idx - 8).
        if D >= 4 {
            let fa = _mm256_permutevar8x32_epi32(self.feat8_15, idx_lo);
            let fb = _mm256_permutevar8x32_epi32(self.feat8_15, idx_hi);
            let ea = _mm256_add_epi32(row_offsets_lo, fa);
            let eb = _mm256_add_epi32(row_offsets_hi, fb);
            // SAFETY: Validated `feature < n_cols` and `base_ptr` covers 16 rows.
            let va = unsafe { gather_f32x8(ea, base_ptr) };
            // SAFETY: Same contract for rows `8..16`.
            let vb = unsafe { gather_f32x8(eb, base_ptr) };
            let ta = _mm256_permutevar8x32_ps(self.thr8_15, idx_lo);
            let tb = _mm256_permutevar8x32_ps(self.thr8_15, idx_hi);
            let (dra, drb) = if MIXED_DEF {
                (
                    _mm256_permutevar8x32_ps(self.dr8_15, idx_lo),
                    _mm256_permutevar8x32_ps(self.dr8_15, idx_hi),
                )
            } else {
                (self.thr0_8, self.thr0_8)
            };
            idx_lo = _mm256_sub_epi32(
                _mm256_slli_epi32::<1>(idx_lo),
                cmp_go_right_256::<MIXED_DEF>(va, ta, dra),
            );
            idx_hi = _mm256_sub_epi32(
                _mm256_slli_epi32::<1>(idx_hi),
                cmp_go_right_256::<MIXED_DEF>(vb, tb, drb),
            );
        }

        // Level 4 (idx in 16..32): 1-op AVX-512VL `vpermt2d/ps ymm` (bits [3:0] == idx - 16).
        if D >= 5 {
            let fa = permutex2var_epi32_256(self.feat16_23, idx_lo, self.feat24_31);
            let fb = permutex2var_epi32_256(self.feat16_23, idx_hi, self.feat24_31);
            let ea = _mm256_add_epi32(row_offsets_lo, fa);
            let eb = _mm256_add_epi32(row_offsets_hi, fb);
            // SAFETY: Validated `feature < n_cols` and `base_ptr` covers 16 rows.
            let va = unsafe { gather_f32x8(ea, base_ptr) };
            // SAFETY: Same contract for rows `8..16`.
            let vb = unsafe { gather_f32x8(eb, base_ptr) };
            let ta = permutex2var_ps_256(self.thr16_23, idx_lo, self.thr24_31);
            let tb = permutex2var_ps_256(self.thr16_23, idx_hi, self.thr24_31);
            let (dra, drb) = if MIXED_DEF {
                (
                    permutex2var_ps_256(self.dr16_23, idx_lo, self.dr24_31),
                    permutex2var_ps_256(self.dr16_23, idx_hi, self.dr24_31),
                )
            } else {
                (self.thr0_8, self.thr0_8)
            };
            idx_lo = _mm256_sub_epi32(
                _mm256_slli_epi32::<1>(idx_lo),
                cmp_go_right_256::<MIXED_DEF>(va, ta, dra),
            );
            idx_hi = _mm256_sub_epi32(
                _mm256_slli_epi32::<1>(idx_hi),
                cmp_go_right_256::<MIXED_DEF>(vb, tb, drb),
            );
        }

        // Level 5 (idx in 32..64): 1-op AVX-512F `vpermt2d/ps zmm` (bits [4:0] == idx - 32)
        // per independent 8-lane chain, issuing dual independent 8-lane YMM gathers.
        if D == 6 {
            let z_lo = zext_si256_to_si512(idx_lo);
            let z_hi = zext_si256_to_si512(idx_hi);
            let fa = _mm512_castsi512_si256(permutex2var_epi32_512(
                self.feat32_47,
                z_lo,
                self.feat48_63,
            ));
            let fb = _mm512_castsi512_si256(permutex2var_epi32_512(
                self.feat32_47,
                z_hi,
                self.feat48_63,
            ));
            let ea = _mm256_add_epi32(row_offsets_lo, fa);
            let eb = _mm256_add_epi32(row_offsets_hi, fb);
            // SAFETY: Validated `feature < n_cols` and `base_ptr` covers 16 rows.
            let va = unsafe { gather_f32x8(ea, base_ptr) };
            // SAFETY: Same contract for rows `8..16`.
            let vb = unsafe { gather_f32x8(eb, base_ptr) };
            let ta =
                _mm512_castps512_ps256(permutex2var_ps_512(self.thr32_47, z_lo, self.thr48_63));
            let tb =
                _mm512_castps512_ps256(permutex2var_ps_512(self.thr32_47, z_hi, self.thr48_63));
            let (dra, drb) = if MIXED_DEF {
                (
                    _mm256_castsi256_ps(_mm512_castsi512_si256(permutex2var_epi32_512(
                        self.dr32_47,
                        z_lo,
                        self.dr48_63,
                    ))),
                    _mm256_castsi256_ps(_mm512_castsi512_si256(permutex2var_epi32_512(
                        self.dr32_47,
                        z_hi,
                        self.dr48_63,
                    ))),
                )
            } else {
                (self.thr0_8, self.thr0_8)
            };
            idx_lo = _mm256_sub_epi32(
                _mm256_slli_epi32::<1>(idx_lo),
                cmp_go_right_256::<MIXED_DEF>(va, ta, dra),
            );
            idx_hi = _mm256_sub_epi32(
                _mm256_slli_epi32::<1>(idx_hi),
                cmp_go_right_256::<MIXED_DEF>(vb, tb, drb),
            );
        }

        let out_lo = _mm256_and_si256(idx_lo, self.leaf_mask_8);
        let out_hi = _mm256_and_si256(idx_hi, self.leaf_mask_8);
        combine_si256_to_si512(out_lo, out_hi)
    }

    /// Evaluates levels `3..D` (`4 <= D <= 6`) starting from 1-indexed depth-3 heap node indices
    /// `idx_lo, idx_hi` in `8..16`, issuing dual independent 8-lane YMM gathers directly from
    /// 64B-aligned transposed `cm_lr_ptr = cm_ptr.add(lr)` (`col_stride == 1 << SHIFT` in
    /// `{16, 32, 64}`), guaranteeing bijective 16-bank distribution (zero L1d bank conflicts
    /// for all `n_cols`) and cache-line coalescing.
    ///
    /// # Safety
    /// Caller guarantees:
    /// - `cm_lr_ptr` points to `cm_buf[lr]` where `cm_buf` has `>= n_cols * (1 << SHIFT)` live
    ///   `f32`s and `lr + 16 <= (1 << SHIFT)`.
    /// - Every materialized `arr.features[8..(1 << D)] < n_cols`.
    /// - Every lane of `idx_lo`/`idx_hi` lies in `8..16`.
    #[inline]
    #[target_feature(enable = "avx512f,avx512dq,avx512vl")]
    #[allow(unsafe_code)]
    unsafe fn eval_16_leaves_from_lvl3_cm<
        const D: usize,
        const MIXED_DEF: bool,
        const SHIFT: i32,
    >(
        &self,
        cm_lr_ptr: *const f32,
        mut idx_lo: __m256i,
        mut idx_hi: __m256i,
    ) -> __m512i {
        let lane_0_7 = _mm256_setr_epi32(0, 1, 2, 3, 4, 5, 6, 7);
        // SAFETY: Caller guarantees `lr + 16 <= (1 << SHIFT)`, so `cm_lr_ptr.add(8)` lies
        // strictly inside the same live `cm_buf` allocation.
        let cm_lr_hi_ptr = unsafe { cm_lr_ptr.add(8) };

        if D >= 4 {
            let fa = _mm256_permutevar8x32_epi32(self.feat8_15, idx_lo);
            let fb = _mm256_permutevar8x32_epi32(self.feat8_15, idx_hi);
            let ea = _mm256_add_epi32(_mm256_slli_epi32::<SHIFT>(fa), lane_0_7);
            let eb = _mm256_add_epi32(_mm256_slli_epi32::<SHIFT>(fb), lane_0_7);
            // SAFETY: Validated `feature < n_cols` and `lr + 8 <= (1 << SHIFT)` within `cm_buf`.
            let va = unsafe { gather_f32x8(ea, cm_lr_ptr) };
            // SAFETY: Validated `feature < n_cols` and `lr + 16 <= (1 << SHIFT)` within `cm_buf`.
            let vb = unsafe { gather_f32x8(eb, cm_lr_hi_ptr) };
            let ta = _mm256_permutevar8x32_ps(self.thr8_15, idx_lo);
            let tb = _mm256_permutevar8x32_ps(self.thr8_15, idx_hi);
            let (dra, drb) = if MIXED_DEF {
                (
                    _mm256_permutevar8x32_ps(self.dr8_15, idx_lo),
                    _mm256_permutevar8x32_ps(self.dr8_15, idx_hi),
                )
            } else {
                (self.thr0_8, self.thr0_8)
            };
            idx_lo = _mm256_sub_epi32(
                _mm256_slli_epi32::<1>(idx_lo),
                cmp_go_right_256::<MIXED_DEF>(va, ta, dra),
            );
            idx_hi = _mm256_sub_epi32(
                _mm256_slli_epi32::<1>(idx_hi),
                cmp_go_right_256::<MIXED_DEF>(vb, tb, drb),
            );
        }

        if D >= 5 {
            let fa = permutex2var_epi32_256(self.feat16_23, idx_lo, self.feat24_31);
            let fb = permutex2var_epi32_256(self.feat16_23, idx_hi, self.feat24_31);
            let ea = _mm256_add_epi32(_mm256_slli_epi32::<SHIFT>(fa), lane_0_7);
            let eb = _mm256_add_epi32(_mm256_slli_epi32::<SHIFT>(fb), lane_0_7);
            // SAFETY: Validated `feature < n_cols` and `lr + 8 <= (1 << SHIFT)` within `cm_buf`.
            let va = unsafe { gather_f32x8(ea, cm_lr_ptr) };
            // SAFETY: Validated `feature < n_cols` and `lr + 16 <= (1 << SHIFT)` within `cm_buf`.
            let vb = unsafe { gather_f32x8(eb, cm_lr_hi_ptr) };
            let ta = permutex2var_ps_256(self.thr16_23, idx_lo, self.thr24_31);
            let tb = permutex2var_ps_256(self.thr16_23, idx_hi, self.thr24_31);
            let (dra, drb) = if MIXED_DEF {
                (
                    permutex2var_ps_256(self.dr16_23, idx_lo, self.dr24_31),
                    permutex2var_ps_256(self.dr16_23, idx_hi, self.dr24_31),
                )
            } else {
                (self.thr0_8, self.thr0_8)
            };
            idx_lo = _mm256_sub_epi32(
                _mm256_slli_epi32::<1>(idx_lo),
                cmp_go_right_256::<MIXED_DEF>(va, ta, dra),
            );
            idx_hi = _mm256_sub_epi32(
                _mm256_slli_epi32::<1>(idx_hi),
                cmp_go_right_256::<MIXED_DEF>(vb, tb, drb),
            );
        }

        if D == 6 {
            let z_lo = zext_si256_to_si512(idx_lo);
            let z_hi = zext_si256_to_si512(idx_hi);
            let fa = _mm512_castsi512_si256(permutex2var_epi32_512(
                self.feat32_47,
                z_lo,
                self.feat48_63,
            ));
            let fb = _mm512_castsi512_si256(permutex2var_epi32_512(
                self.feat32_47,
                z_hi,
                self.feat48_63,
            ));
            let ea = _mm256_add_epi32(_mm256_slli_epi32::<SHIFT>(fa), lane_0_7);
            let eb = _mm256_add_epi32(_mm256_slli_epi32::<SHIFT>(fb), lane_0_7);
            // SAFETY: Validated `feature < n_cols` and `lr + 8 <= (1 << SHIFT)` within `cm_buf`.
            let va = unsafe { gather_f32x8(ea, cm_lr_ptr) };
            // SAFETY: Validated `feature < n_cols` and `lr + 16 <= (1 << SHIFT)` within `cm_buf`.
            let vb = unsafe { gather_f32x8(eb, cm_lr_hi_ptr) };
            let ta =
                _mm512_castps512_ps256(permutex2var_ps_512(self.thr32_47, z_lo, self.thr48_63));
            let tb =
                _mm512_castps512_ps256(permutex2var_ps_512(self.thr32_47, z_hi, self.thr48_63));
            let (dra, drb) = if MIXED_DEF {
                (
                    _mm256_castsi256_ps(_mm512_castsi512_si256(permutex2var_epi32_512(
                        self.dr32_47,
                        z_lo,
                        self.dr48_63,
                    ))),
                    _mm256_castsi256_ps(_mm512_castsi512_si256(permutex2var_epi32_512(
                        self.dr32_47,
                        z_hi,
                        self.dr48_63,
                    ))),
                )
            } else {
                (self.thr0_8, self.thr0_8)
            };
            idx_lo = _mm256_sub_epi32(
                _mm256_slli_epi32::<1>(idx_lo),
                cmp_go_right_256::<MIXED_DEF>(va, ta, dra),
            );
            idx_hi = _mm256_sub_epi32(
                _mm256_slli_epi32::<1>(idx_hi),
                cmp_go_right_256::<MIXED_DEF>(vb, tb, drb),
            );
        }

        let out_lo = _mm256_and_si256(idx_lo, self.leaf_mask_8);
        let out_hi = _mm256_and_si256(idx_hi, self.leaf_mask_8);
        combine_si256_to_si512(out_lo, out_hi)
    }

    /// Evaluates 16 consecutive rows purely from the 64B-aligned transposed column-major buffer
    /// `cm_ptr` (`col_stride == 1 << SHIFT` in `{16, 32, 64}`): gather-free contiguous loads for
    /// levels `0..min(D, 3)` and bank-conflict-free `cm_buf` gathers for levels `3..D` (`D >= 4`).
    ///
    /// # Safety
    /// Caller guarantees:
    /// - Upfront assert verified every materialized `arr.features[1..(1 << D)] < n_cols`.
    /// - `cm_ptr` derives from a live `&[f32]` of length `>= n_cols * (1 << SHIFT)` with
    ///   `lr + 16 <= (1 << SHIFT)`.
    #[inline]
    #[target_feature(enable = "avx512f,avx512dq,avx512vl")]
    #[allow(unsafe_code)]
    unsafe fn eval_16_leaves_top3_cm<const D: usize, const MIXED_DEF: bool, const SHIFT: i32>(
        &self,
        arr: &FlatArrayTreeF32,
        cm_ptr: *const f32,
        lr: usize,
    ) -> __m512i {
        let vec_rows = 1usize << (SHIFT as u32);
        // Level 0 (h = 1): single contiguous 512-bit column load.
        let f1 = arr.features[1] as usize;
        // SAFETY: Upfront assert verified every materialized arr.features[1..8] < n_cols; cm_buf
        // was initialized for n_cols * vec_rows f32s, and lr + 16 <= vec_rows, so
        // feat * vec_rows + lr .. + 16 lies strictly within cm_buf's live provenance.
        let p1 = unsafe { cm_ptr.add(f1 * vec_rows + lr) };
        let v0 = loadu_f32x16(p1);
        let k0 = cmp_go_right_mask_const_512::<MIXED_DEF>(
            v0,
            _mm512_set1_ps(arr.thresholds[1]),
            arr.def_right_mask[1] != 0,
        );
        if D == 1 {
            let zero = _mm512_setzero_si512();
            return _mm512_mask_add_epi32(zero, k0, zero, _mm512_set1_epi32(1));
        }

        // Level 1 (h = 2, 3): two contiguous column loads + 1 masked blend.
        let f2 = arr.features[2] as usize;
        let f3 = arr.features[3] as usize;
        // SAFETY: Upfront assert verified arr.features[2] < n_cols and lr + 16 <= vec_rows within cm_buf.
        let p2 = unsafe { cm_ptr.add(f2 * vec_rows + lr) };
        let v2 = loadu_f32x16(p2);
        let v3 = if f3 == f2 {
            v2
        } else {
            // SAFETY: Upfront assert verified arr.features[3] < n_cols and lr + 16 <= vec_rows within cm_buf.
            let p3 = unsafe { cm_ptr.add(f3 * vec_rows + lr) };
            loadu_f32x16(p3)
        };
        let v1 = mask_blend_ps_512(k0, v2, v3);
        let t_l1 = mask_blend_ps_512(
            k0,
            _mm512_set1_ps(arr.thresholds[2]),
            _mm512_set1_ps(arr.thresholds[3]),
        );
        let dr_l1: __mmask16 = if MIXED_DEF {
            (if arr.def_right_mask[2] != 0 { !k0 } else { 0 })
                | (if arr.def_right_mask[3] != 0 { k0 } else { 0 })
        } else {
            0
        };
        let k1 = cmp_go_right_mask_var_512::<MIXED_DEF>(v1, t_l1, dr_l1);
        if D == 2 {
            let zero = _mm512_setzero_si512();
            let s = _mm512_mask_add_epi32(zero, k0, zero, _mm512_set1_epi32(2));
            return _mm512_mask_add_epi32(s, k1, s, _mm512_set1_epi32(1));
        }

        // Level 2 (h = 4, 5, 6, 7): four contiguous column loads + 3 binary blends.
        let f4 = arr.features[4] as usize;
        let f5 = arr.features[5] as usize;
        let f6 = arr.features[6] as usize;
        let f7 = arr.features[7] as usize;
        // SAFETY: Upfront assert verified arr.features[4] < n_cols and lr + 16 <= vec_rows within cm_buf.
        let p4 = unsafe { cm_ptr.add(f4 * vec_rows + lr) };
        let v4 = loadu_f32x16(p4);
        let v5 = if f5 == f4 {
            v4
        } else {
            // SAFETY: Upfront assert verified arr.features[5] < n_cols and lr + 16 <= vec_rows within cm_buf.
            let p5 = unsafe { cm_ptr.add(f5 * vec_rows + lr) };
            loadu_f32x16(p5)
        };
        let v6 = if f6 == f4 {
            v4
        } else if f6 == f5 {
            v5
        } else {
            // SAFETY: Upfront assert verified arr.features[6] < n_cols and lr + 16 <= vec_rows within cm_buf.
            let p6 = unsafe { cm_ptr.add(f6 * vec_rows + lr) };
            loadu_f32x16(p6)
        };
        let v7 = if f7 == f6 {
            v6
        } else if f7 == f4 {
            v4
        } else if f7 == f5 {
            v5
        } else {
            // SAFETY: Upfront assert verified arr.features[7] < n_cols and lr + 16 <= vec_rows within cm_buf.
            let p7 = unsafe { cm_ptr.add(f7 * vec_rows + lr) };
            loadu_f32x16(p7)
        };
        let v45 = mask_blend_ps_512(k1, v4, v5);
        let v67 = mask_blend_ps_512(k1, v6, v7);
        let v2_sel = mask_blend_ps_512(k0, v45, v67);
        let t45 = mask_blend_ps_512(
            k1,
            _mm512_set1_ps(arr.thresholds[4]),
            _mm512_set1_ps(arr.thresholds[5]),
        );
        let t67 = mask_blend_ps_512(
            k1,
            _mm512_set1_ps(arr.thresholds[6]),
            _mm512_set1_ps(arr.thresholds[7]),
        );
        let t_l2 = mask_blend_ps_512(k0, t45, t67);
        let dr_l2: __mmask16 = if MIXED_DEF {
            let dr45 = (if arr.def_right_mask[4] != 0 { !k1 } else { 0 })
                | (if arr.def_right_mask[5] != 0 { k1 } else { 0 });
            let dr67 = (if arr.def_right_mask[6] != 0 { !k1 } else { 0 })
                | (if arr.def_right_mask[7] != 0 { k1 } else { 0 });
            (dr45 & !k0) | (dr67 & k0)
        } else {
            0
        };
        let k2 = cmp_go_right_mask_var_512::<MIXED_DEF>(v2_sel, t_l2, dr_l2);

        if D == 3 {
            let zero = _mm512_setzero_si512();
            let mut slot = _mm512_mask_add_epi32(zero, k0, zero, _mm512_set1_epi32(4));
            slot = _mm512_mask_add_epi32(slot, k1, slot, _mm512_set1_epi32(2));
            slot = _mm512_mask_add_epi32(slot, k2, slot, _mm512_set1_epi32(1));
            return slot;
        }

        let mut idx = _mm512_set1_epi32(8);
        idx = _mm512_mask_add_epi32(idx, k0, idx, _mm512_set1_epi32(4));
        idx = _mm512_mask_add_epi32(idx, k1, idx, _mm512_set1_epi32(2));
        idx = _mm512_mask_add_epi32(idx, k2, idx, _mm512_set1_epi32(1));
        let idx_lo = _mm512_castsi512_si256(idx);
        let idx_hi = _mm512_extracti64x4_epi64::<1>(idx);
        // SAFETY: `lr + 16 <= vec_rows`, so `cm_ptr.add(lr)` lies strictly within `cm_buf`.
        let cm_lr_ptr = unsafe { cm_ptr.add(lr) };
        // SAFETY: `idx_lo` and `idx_hi` hold lanes in `8..16`, and caller verified `cm_buf`
        // covers `n_cols * (1 << SHIFT)` with every materialized `arr.features < n_cols`.
        unsafe {
            self.eval_16_leaves_from_lvl3_cm::<D, MIXED_DEF, SHIFT>(cm_lr_ptr, idx_lo, idx_hi)
        }
    }

    /// Evaluates 8 consecutive `RowMajor<f32>` rows across levels `0..D` (`1 <= D <= 6`) via
    /// unmasked 8-lane YMM gathers.
    #[inline]
    #[target_feature(enable = "avx512f,avx512dq,avx512vl")]
    #[allow(unsafe_code)]
    unsafe fn eval_8_leaves<const D: usize, const MIXED_DEF: bool>(
        &self,
        base_ptr: *const f32,
        row_offsets_8: __m256i,
        elem0: __m256i,
    ) -> __m256i {
        // SAFETY: Caller guarantees `base_ptr` covers all 8 rows addressed by `elem0`.
        let vals0 = unsafe { gather_f32x8(elem0, base_ptr) };
        let mut idx = _mm256_sub_epi32(
            self.twos_8,
            cmp_root_256::<MIXED_DEF>(vals0, self.thr0_8, self.dr0),
        );

        if D >= 2 {
            let f = _mm256_permutevar8x32_epi32(self.feat0_7, idx);
            let e = _mm256_add_epi32(row_offsets_8, f);
            // SAFETY: Validated `feature < n_cols` and `base_ptr` covers 8 rows.
            let v = unsafe { gather_f32x8(e, base_ptr) };
            let t = _mm256_permutevar8x32_ps(self.thr0_7, idx);
            let dr = if MIXED_DEF {
                _mm256_permutevar8x32_ps(self.dr0_7, idx)
            } else {
                self.thr0_8
            };
            idx = _mm256_sub_epi32(
                _mm256_slli_epi32::<1>(idx),
                cmp_go_right_256::<MIXED_DEF>(v, t, dr),
            );
        }
        if D >= 3 {
            let f = _mm256_permutevar8x32_epi32(self.feat0_7, idx);
            let e = _mm256_add_epi32(row_offsets_8, f);
            // SAFETY: Validated `feature < n_cols` and `base_ptr` covers 8 rows.
            let v = unsafe { gather_f32x8(e, base_ptr) };
            let t = _mm256_permutevar8x32_ps(self.thr0_7, idx);
            let dr = if MIXED_DEF {
                _mm256_permutevar8x32_ps(self.dr0_7, idx)
            } else {
                self.thr0_8
            };
            idx = _mm256_sub_epi32(
                _mm256_slli_epi32::<1>(idx),
                cmp_go_right_256::<MIXED_DEF>(v, t, dr),
            );
        }
        if D >= 4 {
            let f = _mm256_permutevar8x32_epi32(self.feat8_15, idx);
            let e = _mm256_add_epi32(row_offsets_8, f);
            // SAFETY: Validated `feature < n_cols` and `base_ptr` covers 8 rows.
            let v = unsafe { gather_f32x8(e, base_ptr) };
            let t = _mm256_permutevar8x32_ps(self.thr8_15, idx);
            let dr = if MIXED_DEF {
                _mm256_permutevar8x32_ps(self.dr8_15, idx)
            } else {
                self.thr0_8
            };
            idx = _mm256_sub_epi32(
                _mm256_slli_epi32::<1>(idx),
                cmp_go_right_256::<MIXED_DEF>(v, t, dr),
            );
        }
        if D >= 5 {
            let f = permutex2var_epi32_256(self.feat16_23, idx, self.feat24_31);
            let e = _mm256_add_epi32(row_offsets_8, f);
            // SAFETY: Validated `feature < n_cols` and `base_ptr` covers 8 rows.
            let v = unsafe { gather_f32x8(e, base_ptr) };
            let t = permutex2var_ps_256(self.thr16_23, idx, self.thr24_31);
            let dr = if MIXED_DEF {
                permutex2var_ps_256(self.dr16_23, idx, self.dr24_31)
            } else {
                self.thr0_8
            };
            idx = _mm256_sub_epi32(
                _mm256_slli_epi32::<1>(idx),
                cmp_go_right_256::<MIXED_DEF>(v, t, dr),
            );
        }
        if D == 6 {
            let z = zext_si256_to_si512(idx);
            let f =
                _mm512_castsi512_si256(permutex2var_epi32_512(self.feat32_47, z, self.feat48_63));
            let e = _mm256_add_epi32(row_offsets_8, f);
            // SAFETY: Validated `feature < n_cols` and `base_ptr` covers 8 rows.
            let v = unsafe { gather_f32x8(e, base_ptr) };
            let t = _mm512_castps512_ps256(permutex2var_ps_512(self.thr32_47, z, self.thr48_63));
            let dr = if MIXED_DEF {
                _mm256_castsi256_ps(_mm512_castsi512_si256(permutex2var_epi32_512(
                    self.dr32_47,
                    z,
                    self.dr48_63,
                )))
            } else {
                self.thr0_8
            };
            idx = _mm256_sub_epi32(
                _mm256_slli_epi32::<1>(idx),
                cmp_go_right_256::<MIXED_DEF>(v, t, dr),
            );
        }
        _mm256_and_si256(idx, self.leaf_mask_8)
    }

    /// Evaluates `1..=7` masked lanes via 8-lane YMM `mask_gather_f32x8`.
    #[inline]
    #[target_feature(enable = "avx512f,avx512dq,avx512vl")]
    #[allow(unsafe_code)]
    unsafe fn eval_tail_8_leaves<const D: usize, const MIXED_DEF: bool>(
        &self,
        base_ptr: *const f32,
        row_offsets_8: __m256i,
        k8: __mmask8,
    ) -> __m256i {
        let masked_offsets = _mm256_maskz_mov_epi32(k8, row_offsets_8);
        let elem0 = _mm256_add_epi32(masked_offsets, self.feat0_bcast_8);
        // SAFETY: `k8` enables strictly valid lanes within `base_ptr`'s live slice.
        let vals0 = unsafe { mask_gather_f32x8(k8, elem0, base_ptr) };
        let mut idx = _mm256_sub_epi32(
            self.twos_8,
            cmp_root_256::<MIXED_DEF>(vals0, self.thr0_8, self.dr0),
        );

        if D >= 2 {
            let f = _mm256_permutevar8x32_epi32(self.feat0_7, idx);
            let e = _mm256_add_epi32(masked_offsets, f);
            // SAFETY: `k8` enables strictly valid lanes within `base_ptr`'s live slice.
            let v = unsafe { mask_gather_f32x8(k8, e, base_ptr) };
            let t = _mm256_permutevar8x32_ps(self.thr0_7, idx);
            let dr = if MIXED_DEF {
                _mm256_permutevar8x32_ps(self.dr0_7, idx)
            } else {
                self.thr0_8
            };
            idx = _mm256_sub_epi32(
                _mm256_slli_epi32::<1>(idx),
                cmp_go_right_256::<MIXED_DEF>(v, t, dr),
            );
        }
        if D >= 3 {
            let f = _mm256_permutevar8x32_epi32(self.feat0_7, idx);
            let e = _mm256_add_epi32(masked_offsets, f);
            // SAFETY: `k8` enables strictly valid lanes within `base_ptr`'s live slice.
            let v = unsafe { mask_gather_f32x8(k8, e, base_ptr) };
            let t = _mm256_permutevar8x32_ps(self.thr0_7, idx);
            let dr = if MIXED_DEF {
                _mm256_permutevar8x32_ps(self.dr0_7, idx)
            } else {
                self.thr0_8
            };
            idx = _mm256_sub_epi32(
                _mm256_slli_epi32::<1>(idx),
                cmp_go_right_256::<MIXED_DEF>(v, t, dr),
            );
        }
        if D >= 4 {
            let f = _mm256_permutevar8x32_epi32(self.feat8_15, idx);
            let e = _mm256_add_epi32(masked_offsets, f);
            // SAFETY: `k8` enables strictly valid lanes within `base_ptr`'s live slice.
            let v = unsafe { mask_gather_f32x8(k8, e, base_ptr) };
            let t = _mm256_permutevar8x32_ps(self.thr8_15, idx);
            let dr = if MIXED_DEF {
                _mm256_permutevar8x32_ps(self.dr8_15, idx)
            } else {
                self.thr0_8
            };
            idx = _mm256_sub_epi32(
                _mm256_slli_epi32::<1>(idx),
                cmp_go_right_256::<MIXED_DEF>(v, t, dr),
            );
        }
        if D >= 5 {
            let f = permutex2var_epi32_256(self.feat16_23, idx, self.feat24_31);
            let e = _mm256_add_epi32(masked_offsets, f);
            // SAFETY: `k8` enables strictly valid lanes within `base_ptr`'s live slice.
            let v = unsafe { mask_gather_f32x8(k8, e, base_ptr) };
            let t = permutex2var_ps_256(self.thr16_23, idx, self.thr24_31);
            let dr = if MIXED_DEF {
                permutex2var_ps_256(self.dr16_23, idx, self.dr24_31)
            } else {
                self.thr0_8
            };
            idx = _mm256_sub_epi32(
                _mm256_slli_epi32::<1>(idx),
                cmp_go_right_256::<MIXED_DEF>(v, t, dr),
            );
        }
        if D == 6 {
            let z = zext_si256_to_si512(idx);
            let f =
                _mm512_castsi512_si256(permutex2var_epi32_512(self.feat32_47, z, self.feat48_63));
            let e = _mm256_add_epi32(masked_offsets, f);
            // SAFETY: `k8` enables strictly valid lanes within `base_ptr`'s live slice.
            let v = unsafe { mask_gather_f32x8(k8, e, base_ptr) };
            let t = _mm512_castps512_ps256(permutex2var_ps_512(self.thr32_47, z, self.thr48_63));
            let dr = if MIXED_DEF {
                _mm256_castsi256_ps(_mm512_castsi512_si256(permutex2var_epi32_512(
                    self.dr32_47,
                    z,
                    self.dr48_63,
                )))
            } else {
                self.thr0_8
            };
            idx = _mm256_sub_epi32(
                _mm256_slli_epi32::<1>(idx),
                cmp_go_right_256::<MIXED_DEF>(v, t, dr),
            );
        }
        _mm256_and_si256(idx, self.leaf_mask_8)
    }

    /// Evaluates a `1..=15` row tail via unmasked 8-row YMM (`rem >= 8`) + masked 8-row YMM
    /// (`rem % 8`), returning a `__m512i` whose lanes `0..rem` hold terminal leaf slot indices.
    ///
    /// # Safety
    /// Caller guarantees `1 <= rem <= 15`, `k_tail == (1u16 << rem) - 1`, `base_ptr` covers at
    /// least `rem * n_cols` live `f32`s, `16 * n_cols <= i32::MAX as usize`, and every
    /// materialized `arr.features < n_cols`.
    #[inline]
    #[target_feature(enable = "avx512f,avx512dq,avx512vl")]
    #[allow(unsafe_code)]
    unsafe fn eval_tail_leaves<const D: usize, const MIXED_DEF: bool>(
        &self,
        base_ptr: *const f32,
        row_offsets: __m512i,
        k_tail: __mmask16,
    ) -> __m512i {
        let row_offsets_lo = _mm512_castsi512_si256(row_offsets);
        let k_lo = (k_tail & 0xFF) as __mmask8;
        let k_hi = (k_tail >> 8) as __mmask8;
        if k_lo == 0xFF {
            // SAFETY: `k_lo == 0xFF` means `rem >= 8`, so rows `0..8` are live in `base_ptr`.
            let out_lo = unsafe {
                self.eval_8_leaves::<D, MIXED_DEF>(base_ptr, row_offsets_lo, self.elem0_lo)
            };
            if k_hi != 0 {
                let row_offsets_hi = _mm512_extracti64x4_epi64::<1>(row_offsets);
                // SAFETY: `k_hi` enables strictly lanes `0..(rem - 8)` at rows `8..rem` in `base_ptr`.
                let out_hi = unsafe {
                    self.eval_tail_8_leaves::<D, MIXED_DEF>(base_ptr, row_offsets_hi, k_hi)
                };
                combine_si256_to_si512(out_lo, out_hi)
            } else {
                zext_si256_to_si512(out_lo)
            }
        } else {
            // SAFETY: `k_lo` enables strictly lanes `0..rem` within `base_ptr`.
            let out_lo =
                unsafe { self.eval_tail_8_leaves::<D, MIXED_DEF>(base_ptr, row_offsets_lo, k_lo) };
            zext_si256_to_si512(out_lo)
        }
    }
}

#[inline(always)]
const fn any_cont_u32x16(cont_mask: u64, slots: &[u32; 16]) -> bool {
    let bits = ((cont_mask >> slots[0])
        | (cont_mask >> slots[1])
        | (cont_mask >> slots[2])
        | (cont_mask >> slots[3])
        | (cont_mask >> slots[4])
        | (cont_mask >> slots[5])
        | (cont_mask >> slots[6])
        | (cont_mask >> slots[7])
        | (cont_mask >> slots[8])
        | (cont_mask >> slots[9])
        | (cont_mask >> slots[10])
        | (cont_mask >> slots[11])
        | (cont_mask >> slots[12])
        | (cont_mask >> slots[13])
        | (cont_mask >> slots[14])
        | (cont_mask >> slots[15]))
        & 1;
    bits != 0
}

#[inline(always)]
fn any_cont_u32x16_prefix(cont_mask: u64, slots: &[u32; 16], len: usize) -> bool {
    let mut bits = 0u64;
    let mut k = 0usize;
    while k < len {
        bits |= cont_mask >> slots[k];
        k += 1;
    }
    (bits & 1) != 0
}

#[inline(always)]
#[allow(unsafe_code)]
unsafe fn contiguous_row_ptrs16(base: *const f32, n_cols: usize) -> [*const f32; 16] {
    core::array::from_fn(|k| {
        // SAFETY: Caller guarantees `base` covers `16 * n_cols` live `f32` elements.
        unsafe { base.add(k * n_cols) }
    })
}

#[inline(always)]
#[allow(unsafe_code)]
unsafe fn contiguous_row_ptrs8(base: *const f32, n_cols: usize) -> [*const f32; 8] {
    core::array::from_fn(|k| {
        // SAFETY: Caller guarantees `base` covers `8 * n_cols` live `f32` elements.
        unsafe { base.add(k * n_cols) }
    })
}

// ============================================================================
// CompactNodeF32 Deep Continuation (16-row / 8-row / 4-row / 1-row)
// ============================================================================

#[inline]
#[target_feature(enable = "avx512f,avx512dq,avx512vl")]
#[allow(unsafe_code)]
unsafe fn finish_compact_1_payload<const NO_NAN: bool>(
    compact: &[CompactNodeF32],
    mut idx: usize,
    row_ptr: *const f32,
) -> u64 {
    loop {
        debug_assert!(idx < compact.len());
        // SAFETY: Validated `FlatTree` child indices and self-loops preserve `idx < compact.len()`.
        let node = unsafe { compact.get_unchecked(idx) };
        if (node.flags & COMPACT_FLAG_IS_LEAF) != 0 {
            return node.payload;
        }
        // SAFETY: `node.feature < tree.n_features() <= n_cols` within `row_ptr`.
        let elem_ptr = unsafe { row_ptr.add(node.feature as usize) };
        // SAFETY: `elem_ptr` points to a live initialized `f32` inside `tile_data`.
        let val = unsafe { *elem_ptr };
        idx = step_compact_f32::<NO_NAN>(node, val);
    }
}

#[inline]
#[target_feature(enable = "avx512f,avx512dq,avx512vl")]
#[allow(unsafe_code)]
unsafe fn finish_compact_1_row<const NO_NAN: bool>(
    compact: &[CompactNodeF32],
    idx: usize,
    row_ptr: *const f32,
) -> f64 {
    // SAFETY: Caller upholds `finish_compact_1_payload` bounds and `f64` leaf payload encoding.
    f64::from_bits(unsafe { finish_compact_1_payload::<NO_NAN>(compact, idx, row_ptr) })
}

#[inline]
#[target_feature(enable = "avx512f,avx512dq,avx512vl")]
#[allow(unsafe_code)]
unsafe fn finish_compact_1_leaf_id<const NO_NAN: bool>(
    compact: &[CompactNodeF32],
    idx: usize,
    row_ptr: *const f32,
) -> u32 {
    // SAFETY: Caller upholds `finish_compact_1_payload` bounds and `u32` leaf-ID encoding.
    (unsafe { finish_compact_1_payload::<NO_NAN>(compact, idx, row_ptr) }) as u32
}

#[inline]
#[target_feature(enable = "avx512f,avx512dq,avx512vl")]
#[allow(unsafe_code)]
unsafe fn finish_compact_4_payloads<const NO_NAN: bool, const KNOWN_INTERNAL: bool>(
    compact: &[CompactNodeF32],
    mut idx: [usize; 4],
    row_ptrs: [*const f32; 4],
) -> [u64; 4] {
    if KNOWN_INTERNAL {
        for k in 0..4 {
            // SAFETY: Caller guarantees `idx[k] < compact.len()`.
            let node = unsafe { compact.get_unchecked(idx[k]) };
            // SAFETY: `node.feature < n_cols`.
            let elem_ptr = unsafe { row_ptrs[k].add(node.feature as usize) };
            // SAFETY: `elem_ptr` points to a live initialized `f32` inside `tile_data`.
            let val = unsafe { *elem_ptr };
            idx[k] = step_compact_f32::<NO_NAN>(node, val);
        }
    }
    let burst_checks = LOCKSTEP_BURST_LEVELS + usize::from(!KNOWN_INTERNAL);
    for _ in 0..burst_checks {
        let ns: [&CompactNodeF32; 4] = core::array::from_fn(|k| {
            // SAFETY: Validated child indices and leaf self-loops keep `idx[k] < compact.len()`.
            unsafe { compact.get_unchecked(idx[k]) }
        });
        let all_leaf = ns[0].flags & ns[1].flags & ns[2].flags & ns[3].flags;
        if (all_leaf & COMPACT_FLAG_IS_LEAF) != 0 {
            return [ns[0].payload, ns[1].payload, ns[2].payload, ns[3].payload];
        }
        for k in 0..4 {
            let node = ns[k];
            // SAFETY: `node.feature == 0` on leaves and `< n_cols` on internal nodes.
            let elem_ptr = unsafe { row_ptrs[k].add(node.feature as usize) };
            // SAFETY: `elem_ptr` points to a live initialized `f32` inside `tile_data`.
            let val = unsafe { *elem_ptr };
            idx[k] = step_compact_f32::<NO_NAN>(node, val);
        }
    }
    core::array::from_fn(|k| {
        // SAFETY: `idx[k] < compact.len()` and `row_ptrs[k]` covers `n_cols` live `f32`s.
        unsafe { finish_compact_1_payload::<NO_NAN>(compact, idx[k], row_ptrs[k]) }
    })
}

#[inline]
#[target_feature(enable = "avx512f,avx512dq,avx512vl")]
#[allow(unsafe_code)]
unsafe fn finish_compact_4_rows<const NO_NAN: bool, const KNOWN_INTERNAL: bool>(
    compact: &[CompactNodeF32],
    idx: [usize; 4],
    row_ptrs: [*const f32; 4],
) -> [f64; 4] {
    // SAFETY: Caller upholds `finish_compact_4_payloads` contract and `f64` leaf payload encoding.
    let raw =
        unsafe { finish_compact_4_payloads::<NO_NAN, KNOWN_INTERNAL>(compact, idx, row_ptrs) };
    raw.map(f64::from_bits)
}

#[inline]
#[target_feature(enable = "avx512f,avx512dq,avx512vl")]
#[allow(unsafe_code)]
unsafe fn finish_compact_4_leaf_ids<const NO_NAN: bool, const KNOWN_INTERNAL: bool>(
    compact: &[CompactNodeF32],
    idx: [usize; 4],
    row_ptrs: [*const f32; 4],
) -> [u32; 4] {
    // SAFETY: Caller upholds `finish_compact_4_payloads` contract and `u32` leaf-ID encoding.
    let raw =
        unsafe { finish_compact_4_payloads::<NO_NAN, KNOWN_INTERNAL>(compact, idx, row_ptrs) };
    raw.map(|b| b as u32)
}

#[inline]
#[target_feature(enable = "avx512f,avx512dq,avx512vl")]
#[allow(unsafe_code)]
unsafe fn finish_compact_8_payloads<const NO_NAN: bool, const KNOWN_INTERNAL: bool>(
    compact: &[CompactNodeF32],
    mut idx: [usize; 8],
    row_ptrs: [*const f32; 8],
) -> [u64; 8] {
    if KNOWN_INTERNAL {
        for k in 0..8 {
            // SAFETY: Caller guarantees `idx[k] < compact.len()`.
            let node = unsafe { compact.get_unchecked(idx[k]) };
            // SAFETY: `node.feature < n_cols`.
            let elem_ptr = unsafe { row_ptrs[k].add(node.feature as usize) };
            // SAFETY: `elem_ptr` points to a live initialized `f32` inside `tile_data`.
            let val = unsafe { *elem_ptr };
            idx[k] = step_compact_f32::<NO_NAN>(node, val);
        }
    }
    let burst_checks = LOCKSTEP_BURST_LEVELS + usize::from(!KNOWN_INTERNAL);
    for _ in 0..burst_checks {
        let ns: [&CompactNodeF32; 8] = core::array::from_fn(|k| {
            // SAFETY: Validated child indices and leaf self-loops keep `idx[k] < compact.len()`.
            unsafe { compact.get_unchecked(idx[k]) }
        });
        let all_leaf = ns[0].flags
            & ns[1].flags
            & ns[2].flags
            & ns[3].flags
            & ns[4].flags
            & ns[5].flags
            & ns[6].flags
            & ns[7].flags;
        if (all_leaf & COMPACT_FLAG_IS_LEAF) != 0 {
            return core::array::from_fn(|k| ns[k].payload);
        }
        for k in 0..8 {
            let node = ns[k];
            // SAFETY: `node.feature == 0` on leaves and `< n_cols` on internal nodes.
            let elem_ptr = unsafe { row_ptrs[k].add(node.feature as usize) };
            // SAFETY: `elem_ptr` points to a live initialized `f32` inside `tile_data`.
            let val = unsafe { *elem_ptr };
            idx[k] = step_compact_f32::<NO_NAN>(node, val);
        }
    }
    core::array::from_fn(|k| {
        // SAFETY: `idx[k] < compact.len()` and `row_ptrs[k]` covers `n_cols` live `f32`s.
        unsafe { finish_compact_1_payload::<NO_NAN>(compact, idx[k], row_ptrs[k]) }
    })
}

#[inline]
#[target_feature(enable = "avx512f,avx512dq,avx512vl")]
#[allow(unsafe_code)]
unsafe fn finish_compact_8_rows<const NO_NAN: bool, const KNOWN_INTERNAL: bool>(
    compact: &[CompactNodeF32],
    idx: [usize; 8],
    row_ptrs: [*const f32; 8],
) -> [f64; 8] {
    // SAFETY: Caller upholds `finish_compact_8_payloads` contract and `f64` leaf payload encoding.
    let raw =
        unsafe { finish_compact_8_payloads::<NO_NAN, KNOWN_INTERNAL>(compact, idx, row_ptrs) };
    raw.map(f64::from_bits)
}

#[inline]
#[target_feature(enable = "avx512f,avx512dq,avx512vl")]
#[allow(unsafe_code)]
unsafe fn finish_compact_8_leaf_ids<const NO_NAN: bool, const KNOWN_INTERNAL: bool>(
    compact: &[CompactNodeF32],
    idx: [usize; 8],
    row_ptrs: [*const f32; 8],
) -> [u32; 8] {
    // SAFETY: Caller upholds `finish_compact_8_payloads` contract and `u32` leaf-ID encoding.
    let raw =
        unsafe { finish_compact_8_payloads::<NO_NAN, KNOWN_INTERNAL>(compact, idx, row_ptrs) };
    raw.map(|b| b as u32)
}

/// 16-row lockstep [`CompactNodeF32`] continuation burst (maximizing L2/L3 memory-level
/// parallelism across 16 independent traversal chains).
#[inline]
#[target_feature(enable = "avx512f,avx512dq,avx512vl")]
#[allow(unsafe_code)]
unsafe fn finish_compact_16_payloads<const NO_NAN: bool, const KNOWN_INTERNAL: bool>(
    compact: &[CompactNodeF32],
    mut idx: [usize; 16],
    row_ptrs: [*const f32; 16],
) -> [u64; 16] {
    if KNOWN_INTERNAL {
        for k in 0..16 {
            // SAFETY: Caller guarantees `idx[k] < compact.len()`.
            let node = unsafe { compact.get_unchecked(idx[k]) };
            // SAFETY: `node.feature < n_cols`.
            let elem_ptr = unsafe { row_ptrs[k].add(node.feature as usize) };
            // SAFETY: `elem_ptr` points to a live initialized `f32` inside `tile_data`.
            let val = unsafe { *elem_ptr };
            idx[k] = step_compact_f32::<NO_NAN>(node, val);
        }
    }
    let burst_checks = LOCKSTEP_BURST_LEVELS + usize::from(!KNOWN_INTERNAL);
    for _ in 0..burst_checks {
        let ns: [&CompactNodeF32; 16] = core::array::from_fn(|k| {
            // SAFETY: Validated child indices and leaf self-loops keep `idx[k] < compact.len()`.
            unsafe { compact.get_unchecked(idx[k]) }
        });
        let all_leaf = ns[0].flags
            & ns[1].flags
            & ns[2].flags
            & ns[3].flags
            & ns[4].flags
            & ns[5].flags
            & ns[6].flags
            & ns[7].flags
            & ns[8].flags
            & ns[9].flags
            & ns[10].flags
            & ns[11].flags
            & ns[12].flags
            & ns[13].flags
            & ns[14].flags
            & ns[15].flags;
        if (all_leaf & COMPACT_FLAG_IS_LEAF) != 0 {
            return core::array::from_fn(|k| ns[k].payload);
        }
        for k in 0..16 {
            let node = ns[k];
            // SAFETY: `node.feature == 0` on leaves and `< n_cols` on internal nodes.
            let elem_ptr = unsafe { row_ptrs[k].add(node.feature as usize) };
            // SAFETY: `elem_ptr` points to a live initialized `f32` inside `tile_data`.
            let val = unsafe { *elem_ptr };
            idx[k] = step_compact_f32::<NO_NAN>(node, val);
        }
    }
    core::array::from_fn(|k| {
        // SAFETY: `idx[k] < compact.len()` and `row_ptrs[k]` covers `n_cols` live `f32`s.
        unsafe { finish_compact_1_payload::<NO_NAN>(compact, idx[k], row_ptrs[k]) }
    })
}

#[inline]
#[target_feature(enable = "avx512f,avx512dq,avx512vl")]
#[allow(unsafe_code)]
unsafe fn finish_compact_16_rows<const NO_NAN: bool, const KNOWN_INTERNAL: bool>(
    compact: &[CompactNodeF32],
    idx: [usize; 16],
    row_ptrs: [*const f32; 16],
) -> [f64; 16] {
    // SAFETY: Caller upholds `finish_compact_16_payloads` contract and `f64` leaf payload encoding.
    let raw =
        unsafe { finish_compact_16_payloads::<NO_NAN, KNOWN_INTERNAL>(compact, idx, row_ptrs) };
    raw.map(f64::from_bits)
}

#[inline]
#[target_feature(enable = "avx512f,avx512dq,avx512vl")]
#[allow(unsafe_code)]
unsafe fn finish_compact_16_leaf_ids<const NO_NAN: bool, const KNOWN_INTERNAL: bool>(
    compact: &[CompactNodeF32],
    idx: [usize; 16],
    row_ptrs: [*const f32; 16],
) -> [u32; 16] {
    // SAFETY: Caller upholds `finish_compact_16_payloads` contract and `u32` leaf-ID encoding.
    let raw =
        unsafe { finish_compact_16_payloads::<NO_NAN, KNOWN_INTERNAL>(compact, idx, row_ptrs) };
    raw.map(|b| b as u32)
}

// ============================================================================
// FlatArrayTreeF32 Complete (D in 1..=6) Scalar / Multi / Shared Evaluators
// ============================================================================

#[inline]
#[target_feature(enable = "avx512f,avx512dq,avx512vl")]
#[allow(unsafe_code)]
unsafe fn eval_tile_scalar_inlined<const D: usize, const MIXED_DEF: bool>(
    arr: &FlatArrayTreeF32,
    tile_data: &[f32],
    n_cols: usize,
    row_offsets: __m512i,
    tile_out: &mut [f64],
) {
    let tile_rows = tile_out.len();
    let tile_ptr = tile_data.as_ptr();
    let leaves_ptr = arr.leaves.as_ptr();
    let tables = ArrayTables512::load::<D, MIXED_DEF>(arr, row_offsets);

    let mut lr = 0usize;
    let mut row_off = 0usize;
    while lr + 16 <= tile_rows {
        // SAFETY: `row_off + 16 * n_cols <= tile_data.len()`.
        let base = unsafe { tile_ptr.add(row_off) };
        // SAFETY: Caller verified `16 * n_cols <= i32::MAX` and `arr.features < n_cols`.
        let leaf_slots = unsafe { tables.eval_16_leaves::<D, MIXED_DEF>(base, row_offsets) };
        // SAFETY: All 16 lanes are masked to `0..(1 << D) <= arr.leaves.len()`.
        unsafe {
            acc_leaves_16(
                leaves_ptr,
                leaf_slots,
                (&mut tile_out[lr..lr + 16]).try_into().unwrap(),
            );
        }
        lr += 16;
        row_off += 16 * n_cols;
    }
    let rem = tile_rows - lr;
    if rem > 0 {
        let k_tail: __mmask16 = (1u16 << rem) - 1;
        // SAFETY: `row_off + rem * n_cols <= tile_data.len()`.
        let base = unsafe { tile_ptr.add(row_off) };
        // SAFETY: `k_tail` enables strictly lanes `0..rem` within `tile_data[row_off..]`.
        let leaf_slots =
            unsafe { tables.eval_tail_leaves::<D, MIXED_DEF>(base, row_offsets, k_tail) };
        // SAFETY: Lanes `0..rem` index valid leaf slots and `tile_out[lr..]` has length `rem`.
        unsafe { acc_leaves_tail(leaves_ptr, leaf_slots, rem, &mut tile_out[lr..]) };
    }
}

#[target_feature(enable = "avx512f,avx512dq,avx512vl")]
#[inline(never)]
#[allow(unsafe_code)]
unsafe fn eval_tile_scalar_const<const D: usize, const MIXED_DEF: bool>(
    arr: &FlatArrayTreeF32,
    data: &[f32],
    n_cols: usize,
    row_start: usize,
    tile_out: &mut [f64],
) {
    let tile_rows = tile_out.len();
    let tile_data = &data[row_start * n_cols..(row_start + tile_rows) * n_cols];
    let row_offsets = row_offsets_16(n_cols);
    // SAFETY: Caller verified `16 * n_cols <= i32::MAX`, row bounds, and feature bounds.
    unsafe {
        eval_tile_scalar_inlined::<D, MIXED_DEF>(arr, tile_data, n_cols, row_offsets, tile_out)
    };
}

#[target_feature(enable = "avx512f,avx512dq,avx512vl")]
#[inline(never)]
#[allow(unsafe_code, clippy::too_many_arguments)]
unsafe fn eval_tile_multi_const<const D: usize, const MIXED_DEF: bool>(
    arr: &FlatArrayTreeF32,
    data: &[f32],
    n_cols: usize,
    row_start: usize,
    tile_out: &mut [f64],
    num_outputs: usize,
    out_idx: usize,
) {
    let tile_rows = tile_out.len() / num_outputs;
    let tile_data = &data[row_start * n_cols..(row_start + tile_rows) * n_cols];
    let tile_ptr = tile_data.as_ptr();
    let row_offsets = row_offsets_16(n_cols);
    let tables = ArrayTables512::load::<D, MIXED_DEF>(arr, row_offsets);
    let mut slots = [0u32; 16];

    let mut lr = 0usize;
    let mut row_off = 0usize;
    while lr + 16 <= tile_rows {
        // SAFETY: `row_off + 16 * n_cols <= tile_data.len()`.
        let base = unsafe { tile_ptr.add(row_off) };
        // SAFETY: Caller verified `16 * n_cols <= i32::MAX` and `arr.features < n_cols`.
        let leaf_slots = unsafe { tables.eval_16_leaves::<D, MIXED_DEF>(base, row_offsets) };
        storeu_u32x16(&mut slots, leaf_slots);
        for (lane, &s) in slots.iter().enumerate() {
            tile_out[(lr + lane) * num_outputs + out_idx] += arr.leaves[s as usize];
        }
        lr += 16;
        row_off += 16 * n_cols;
    }
    let rem = tile_rows - lr;
    if rem > 0 {
        let k_tail: __mmask16 = (1u16 << rem) - 1;
        // SAFETY: `row_off + rem * n_cols <= tile_data.len()`.
        let base = unsafe { tile_ptr.add(row_off) };
        // SAFETY: `k_tail` enables strictly lanes `0..rem` within `tile_data[row_off..]`.
        let leaf_slots =
            unsafe { tables.eval_tail_leaves::<D, MIXED_DEF>(base, row_offsets, k_tail) };
        storeu_u32x16(&mut slots, leaf_slots);
        for (lane, &s) in slots[..rem].iter().enumerate() {
            tile_out[(lr + lane) * num_outputs + out_idx] += arr.leaves[s as usize];
        }
    }
}

#[target_feature(enable = "avx512f,avx512dq,avx512vl")]
#[inline(never)]
#[allow(unsafe_code, clippy::too_many_arguments)]
unsafe fn eval_tile_shared_const<const D: usize, const MIXED_DEF: bool>(
    arr: &FlatArrayTreeF32,
    slot_lids: &[u32; ARRAY_TREE_MAX_LEAVES],
    tree_probs: &[f64],
    data: &[f32],
    n_cols: usize,
    row_start: usize,
    tile_out: &mut [f64],
    num_outputs: usize,
) {
    let tile_rows = tile_out.len() / num_outputs;
    let tile_data = &data[row_start * n_cols..(row_start + tile_rows) * n_cols];
    let tile_ptr = tile_data.as_ptr();
    let row_offsets = row_offsets_16(n_cols);
    let tables = ArrayTables512::load::<D, MIXED_DEF>(arr, row_offsets);
    let lid_ptr = slot_lids.as_ptr().cast::<i32>();
    let mut lids = [0u32; 16];

    let mut lr = 0usize;
    let mut row_off = 0usize;
    while lr + 16 <= tile_rows {
        // SAFETY: `row_off + 16 * n_cols <= tile_data.len()`.
        let base = unsafe { tile_ptr.add(row_off) };
        // SAFETY: Caller verified `16 * n_cols <= i32::MAX` and `arr.features < n_cols`.
        let leaf_slots = unsafe { tables.eval_16_leaves::<D, MIXED_DEF>(base, row_offsets) };
        // SAFETY: Every lane of `leaf_slots` is masked to `0..(1 << D) <= slot_lids.len()`.
        let gathered_lids = unsafe { gather_u32x16(leaf_slots, lid_ptr) };
        storeu_u32x16(&mut lids, gathered_lids);
        acc_vector_leaf_rows_avx512(
            &mut tile_out[lr * num_outputs..(lr + 16) * num_outputs],
            &lids,
            tree_probs,
            num_outputs,
        );
        lr += 16;
        row_off += 16 * n_cols;
    }
    let rem = tile_rows - lr;
    if rem > 0 {
        let k_tail: __mmask16 = (1u16 << rem) - 1;
        // SAFETY: `row_off + rem * n_cols <= tile_data.len()`.
        let base = unsafe { tile_ptr.add(row_off) };
        // SAFETY: `k_tail` enables strictly lanes `0..rem` within `tile_data[row_off..]`.
        let leaf_slots =
            unsafe { tables.eval_tail_leaves::<D, MIXED_DEF>(base, row_offsets, k_tail) };
        // SAFETY: `k_tail` enables strictly lanes `0..rem` indexing `slot_lids`.
        let gathered_lids = unsafe { mask_gather_u32x16(k_tail, leaf_slots, lid_ptr) };
        storeu_u32x16(&mut lids, gathered_lids);
        acc_vector_leaf_rows_avx512(
            &mut tile_out[lr * num_outputs..(lr + rem) * num_outputs],
            &lids[..rem],
            tree_probs,
            num_outputs,
        );
    }
}

type EvalScalarFn = unsafe fn(&FlatArrayTreeF32, &[f32], usize, usize, &mut [f64]);
type EvalMultiFn = unsafe fn(&FlatArrayTreeF32, &[f32], usize, usize, &mut [f64], usize, usize);
type EvalSharedFn = unsafe fn(
    &FlatArrayTreeF32,
    &[u32; ARRAY_TREE_MAX_LEAVES],
    &[f64],
    &[f32],
    usize,
    usize,
    &mut [f64],
    usize,
);

#[allow(unsafe_code, clippy::too_many_arguments)]
pub(super) fn eval_loaded_scalar(
    arr: &FlatArrayTreeF32,
    depth: usize,
    any_default_right: bool,
    data: &[f32],
    n_cols: usize,
    row_start: usize,
    tile_out: &mut [f64],
) {
    debug_assert!(is_avx512_available());
    assert!((1..=ARRAY_TREE_MAX_DEPTH).contains(&depth));
    assert!(n_cols <= AVX512_MAX_GATHER_COLS);
    assert!(
        row_start
            .checked_add(tile_out.len())
            .and_then(|end| end.checked_mul(n_cols))
            .is_some_and(|n| n <= data.len())
    );
    let f: EvalScalarFn = match (depth, any_default_right) {
        (1, false) => eval_tile_scalar_const::<1, false>,
        (1, true) => eval_tile_scalar_const::<1, true>,
        (2, false) => eval_tile_scalar_const::<2, false>,
        (2, true) => eval_tile_scalar_const::<2, true>,
        (3, false) => eval_tile_scalar_const::<3, false>,
        (3, true) => eval_tile_scalar_const::<3, true>,
        (4, false) => eval_tile_scalar_const::<4, false>,
        (4, true) => eval_tile_scalar_const::<4, true>,
        (5, false) => eval_tile_scalar_const::<5, false>,
        (5, true) => eval_tile_scalar_const::<5, true>,
        (_, false) => eval_tile_scalar_const::<6, false>,
        (_, true) => eval_tile_scalar_const::<6, true>,
    };
    // SAFETY: Runtime support for avx512f+avx512dq+avx512vl on x86_64 was verified via
    // is_avx512_available() prior to dispatch, and upfront asserts verify depth and bounds.
    unsafe { f(arr, data, n_cols, row_start, tile_out) };
}

#[allow(unsafe_code, clippy::too_many_arguments)]
pub(super) fn eval_loaded_multi(
    arr: &FlatArrayTreeF32,
    depth: usize,
    any_default_right: bool,
    data: &[f32],
    n_cols: usize,
    row_start: usize,
    tile_out: &mut [f64],
    num_outputs: usize,
    out_idx: usize,
) {
    debug_assert!(is_avx512_available());
    assert!((1..=ARRAY_TREE_MAX_DEPTH).contains(&depth));
    assert!(n_cols <= AVX512_MAX_GATHER_COLS);
    assert!(
        num_outputs >= 2 && out_idx < num_outputs && tile_out.len().is_multiple_of(num_outputs)
    );
    let tile_rows = tile_out.len() / num_outputs;
    assert!(
        row_start
            .checked_add(tile_rows)
            .and_then(|end| end.checked_mul(n_cols))
            .is_some_and(|n| n <= data.len())
    );
    let f: EvalMultiFn = match (depth, any_default_right) {
        (1, false) => eval_tile_multi_const::<1, false>,
        (1, true) => eval_tile_multi_const::<1, true>,
        (2, false) => eval_tile_multi_const::<2, false>,
        (2, true) => eval_tile_multi_const::<2, true>,
        (3, false) => eval_tile_multi_const::<3, false>,
        (3, true) => eval_tile_multi_const::<3, true>,
        (4, false) => eval_tile_multi_const::<4, false>,
        (4, true) => eval_tile_multi_const::<4, true>,
        (5, false) => eval_tile_multi_const::<5, false>,
        (5, true) => eval_tile_multi_const::<5, true>,
        (_, false) => eval_tile_multi_const::<6, false>,
        (_, true) => eval_tile_multi_const::<6, true>,
    };
    // SAFETY: Runtime support for avx512f+avx512dq+avx512vl on x86_64 was verified via
    // is_avx512_available() prior to dispatch, and upfront asserts verify bounds.
    unsafe { f(arr, data, n_cols, row_start, tile_out, num_outputs, out_idx) };
}

#[allow(unsafe_code, clippy::too_many_arguments)]
pub(super) fn eval_loaded_shared(
    arr: &FlatArrayTreeF32,
    slot_lids: &[u32; ARRAY_TREE_MAX_LEAVES],
    depth: usize,
    any_default_right: bool,
    tree_probs: &[f64],
    data: &[f32],
    n_cols: usize,
    row_start: usize,
    tile_out: &mut [f64],
    num_outputs: usize,
) {
    debug_assert!(is_avx512_available());
    assert!((1..=ARRAY_TREE_MAX_DEPTH).contains(&depth));
    assert!(n_cols <= AVX512_MAX_GATHER_COLS);
    assert!(num_outputs >= 2 && tile_out.len().is_multiple_of(num_outputs));
    let tile_rows = tile_out.len() / num_outputs;
    assert!(
        row_start
            .checked_add(tile_rows)
            .and_then(|end| end.checked_mul(n_cols))
            .is_some_and(|n| n <= data.len())
    );
    let f: EvalSharedFn = match (depth, any_default_right) {
        (1, false) => eval_tile_shared_const::<1, false>,
        (1, true) => eval_tile_shared_const::<1, true>,
        (2, false) => eval_tile_shared_const::<2, false>,
        (2, true) => eval_tile_shared_const::<2, true>,
        (3, false) => eval_tile_shared_const::<3, false>,
        (3, true) => eval_tile_shared_const::<3, true>,
        (4, false) => eval_tile_shared_const::<4, false>,
        (4, true) => eval_tile_shared_const::<4, true>,
        (5, false) => eval_tile_shared_const::<5, false>,
        (5, true) => eval_tile_shared_const::<5, true>,
        (_, false) => eval_tile_shared_const::<6, false>,
        (_, true) => eval_tile_shared_const::<6, true>,
    };
    // SAFETY: Runtime support for avx512f+avx512dq+avx512vl on x86_64 was verified via
    // is_avx512_available() prior to dispatch, and upfront asserts verify bounds.
    unsafe {
        f(
            arr,
            slot_lids,
            tree_probs,
            data,
            n_cols,
            row_start,
            tile_out,
            num_outputs,
        );
    }
}

// ============================================================================
// Hybrid Top-6 (d > 6) AVX-512 Evaluators (CompactNodeF32 & Direct TreeNode)
// ============================================================================

#[target_feature(enable = "avx512f,avx512dq,avx512vl")]
#[inline(never)]
#[allow(unsafe_code, clippy::too_many_arguments)]
unsafe fn eval_hybrid_dense_compact_scalar<const MIXED_DEF: bool, const NO_NAN: bool>(
    arr: &FlatArrayTreeF32,
    cont_nodes: &[u32; ARRAY_TREE_MAX_LEAVES],
    compact: &[CompactNodeF32],
    data: &[f32],
    n_cols: usize,
    row_start: usize,
    tile_out: &mut [f64],
) {
    let tile_rows = tile_out.len();
    let tile_data = &data[row_start * n_cols..(row_start + tile_rows) * n_cols];
    let tile_ptr = tile_data.as_ptr();
    let row_offsets = row_offsets_16(n_cols);
    let tables = ArrayTables512::load::<6, MIXED_DEF>(arr, row_offsets);
    let mut slots = [0u32; 16];

    let mut lr = 0usize;
    let mut row_off = 0usize;
    while lr + 16 <= tile_rows {
        // SAFETY: `row_off + 16 * n_cols <= tile_data.len()`.
        let base = unsafe { tile_ptr.add(row_off) };
        // SAFETY: Caller verified `16 * n_cols <= i32::MAX` and `arr.features < n_cols`.
        let leaf_slots = unsafe { tables.eval_16_leaves::<6, MIXED_DEF>(base, row_offsets) };
        storeu_u32x16(&mut slots, leaf_slots);
        // SAFETY: `base` covers `16 * n_cols` live `f32` elements inside `tile_data`.
        let ptrs = unsafe { contiguous_row_ptrs16(base, n_cols) };
        let node_ids: [usize; 16] =
            core::array::from_fn(|k| cont_nodes[slots[k] as usize] as usize);
        // SAFETY: Every `cont_nodes[0..64]` is a validated internal node `< compact.len()`.
        let vals = unsafe { finish_compact_16_rows::<NO_NAN, true>(compact, node_ids, ptrs) };
        add_f64x16_in_place((&mut tile_out[lr..lr + 16]).try_into().unwrap(), &vals);
        lr += 16;
        row_off += 16 * n_cols;
    }
    let rem = tile_rows - lr;
    if rem > 0 {
        let k_tail: __mmask16 = (1u16 << rem) - 1;
        // SAFETY: `row_off + rem * n_cols <= tile_data.len()`.
        let base = unsafe { tile_ptr.add(row_off) };
        // SAFETY: `k_tail` enables strictly lanes `0..rem` within `tile_data[row_off..]`.
        let leaf_slots =
            unsafe { tables.eval_tail_leaves::<6, MIXED_DEF>(base, row_offsets, k_tail) };
        storeu_u32x16(&mut slots, leaf_slots);
        let mut ti = 0usize;
        if rem >= 8 {
            // SAFETY: `rem >= 8` guarantees `base` covers `8 * n_cols` live `f32`s.
            let ptrs8 = unsafe { contiguous_row_ptrs8(base, n_cols) };
            let ids8: [usize; 8] = core::array::from_fn(|k| cont_nodes[slots[k] as usize] as usize);
            // SAFETY: Every `cont_nodes[0..64]` is a validated internal node `< compact.len()`.
            let vals8 = unsafe { finish_compact_8_rows::<NO_NAN, true>(compact, ids8, ptrs8) };
            add_f64x8_in_place((&mut tile_out[lr..lr + 8]).try_into().unwrap(), &vals8);
            ti = 8;
        }
        while ti < rem {
            // SAFETY: `ti < rem`, so `base.add(ti * n_cols)` covers `n_cols` live `f32`s.
            let row_ptr = unsafe { base.add(ti * n_cols) };
            // SAFETY: `cont_nodes[slots[ti]]` is a validated node `< compact.len()`.
            let val = unsafe {
                finish_compact_1_row::<NO_NAN>(
                    compact,
                    cont_nodes[slots[ti] as usize] as usize,
                    row_ptr,
                )
            };
            tile_out[lr + ti] += val;
            ti += 1;
        }
    }
}

#[target_feature(enable = "avx512f,avx512dq,avx512vl")]
#[inline(never)]
#[allow(unsafe_code, clippy::too_many_arguments)]
unsafe fn eval_hybrid_mostly_dense_compact_scalar<const MIXED_DEF: bool, const NO_NAN: bool>(
    arr: &FlatArrayTreeF32,
    cont_nodes: &[u32; ARRAY_TREE_MAX_LEAVES],
    cont_mask: u64,
    compact: &[CompactNodeF32],
    data: &[f32],
    n_cols: usize,
    row_start: usize,
    tile_out: &mut [f64],
) {
    let tile_rows = tile_out.len();
    let tile_data = &data[row_start * n_cols..(row_start + tile_rows) * n_cols];
    let tile_ptr = tile_data.as_ptr();
    let leaves_ptr = arr.leaves.as_ptr();
    let row_offsets = row_offsets_16(n_cols);
    let tables = ArrayTables512::load::<6, MIXED_DEF>(arr, row_offsets);
    let mut slots = [0u32; 16];

    let mut lr = 0usize;
    let mut row_off = 0usize;
    while lr + 16 <= tile_rows {
        // SAFETY: `row_off + 16 * n_cols <= tile_data.len()`.
        let base = unsafe { tile_ptr.add(row_off) };
        // SAFETY: Caller verified `16 * n_cols <= i32::MAX` and `arr.features < n_cols`.
        let leaf_slots = unsafe { tables.eval_16_leaves::<6, MIXED_DEF>(base, row_offsets) };
        storeu_u32x16(&mut slots, leaf_slots);
        if !any_cont_u32x16(cont_mask, &slots) {
            // SAFETY: All 16 lanes are masked to `0..64 == arr.leaves.len()`.
            unsafe {
                acc_leaves_16(
                    leaves_ptr,
                    leaf_slots,
                    (&mut tile_out[lr..lr + 16]).try_into().unwrap(),
                );
            }
        } else {
            // SAFETY: `base` covers `16 * n_cols` live `f32` elements inside `tile_data`.
            let ptrs = unsafe { contiguous_row_ptrs16(base, n_cols) };
            let node_ids: [usize; 16] =
                core::array::from_fn(|k| cont_nodes[slots[k] as usize] as usize);
            // SAFETY: Every `cont_nodes[0..64]` is a validated node `< compact.len()`.
            let vals = unsafe { finish_compact_16_rows::<NO_NAN, false>(compact, node_ids, ptrs) };
            add_f64x16_in_place((&mut tile_out[lr..lr + 16]).try_into().unwrap(), &vals);
        }
        lr += 16;
        row_off += 16 * n_cols;
    }
    let rem = tile_rows - lr;
    if rem > 0 {
        let k_tail: __mmask16 = (1u16 << rem) - 1;
        // SAFETY: `row_off + rem * n_cols <= tile_data.len()`.
        let base = unsafe { tile_ptr.add(row_off) };
        // SAFETY: `k_tail` enables strictly lanes `0..rem` within `tile_data[row_off..]`.
        let leaf_slots =
            unsafe { tables.eval_tail_leaves::<6, MIXED_DEF>(base, row_offsets, k_tail) };
        storeu_u32x16(&mut slots, leaf_slots);
        if !any_cont_u32x16_prefix(cont_mask, &slots, rem) {
            // SAFETY: Lanes `0..rem` index valid leaf slots and `tile_out[lr..]` has length `rem`.
            unsafe { acc_leaves_tail(leaves_ptr, leaf_slots, rem, &mut tile_out[lr..]) };
        } else {
            for ti in 0..rem {
                let slot = slots[ti] as usize;
                let val = if ((cont_mask >> slot) & 1) == 0 {
                    arr.leaves[slot]
                } else {
                    // SAFETY: `ti < rem`, so `base.add(ti * n_cols)` covers `n_cols` live `f32`s.
                    let row_ptr = unsafe { base.add(ti * n_cols) };
                    // SAFETY: `cont_nodes[slot]` is a validated node `< compact.len()`.
                    unsafe {
                        finish_compact_1_row::<NO_NAN>(compact, cont_nodes[slot] as usize, row_ptr)
                    }
                };
                tile_out[lr + ti] += val;
            }
        }
    }
}

#[target_feature(enable = "avx512f,avx512dq,avx512vl")]
#[inline(never)]
#[allow(unsafe_code, clippy::too_many_arguments)]
unsafe fn eval_hybrid_sparse_compact_scalar<const MIXED_DEF: bool, const NO_NAN: bool>(
    arr: &FlatArrayTreeF32,
    cont_nodes: &[u32; ARRAY_TREE_MAX_LEAVES],
    cont_mask: u64,
    compact: &[CompactNodeF32],
    data: &[f32],
    n_cols: usize,
    row_start: usize,
    tile_out: &mut [f64],
    tile_vals: &mut [f64; HYBRID_SUB_TILE],
    tail_rows: &mut [u16; HYBRID_SUB_TILE],
    tail_nodes: &mut [u32; HYBRID_SUB_TILE],
) {
    const MASK: usize = HYBRID_SUB_TILE - 1;
    let tile_rows = tile_out.len();
    let tile_data = &data[row_start * n_cols..(row_start + tile_rows) * n_cols];
    let row_offsets = row_offsets_16(n_cols);
    let tables = ArrayTables512::load::<6, MIXED_DEF>(arr, row_offsets);
    let leaves_ptr = arr.leaves.as_ptr();
    let mut slots = [0u32; 16];

    let mut sub_off = 0usize;
    while sub_off < tile_rows {
        let sub_len = (tile_rows - sub_off).min(HYBRID_SUB_TILE);
        let sub_data = &tile_data[sub_off * n_cols..(sub_off + sub_len) * n_cols];
        let sub_ptr = sub_data.as_ptr();
        let mut tail_count = 0usize;
        let mut lr = 0usize;
        let mut row_off = 0usize;

        while lr + 16 <= sub_len {
            // SAFETY: `row_off + 16 * n_cols <= sub_data.len()`.
            let base = unsafe { sub_ptr.add(row_off) };
            // SAFETY: Caller verified `16 * n_cols <= i32::MAX` and `arr.features < n_cols`.
            let leaf_slots = unsafe { tables.eval_16_leaves::<6, MIXED_DEF>(base, row_offsets) };
            storeu_u32x16(&mut slots, leaf_slots);
            if !any_cont_u32x16(cont_mask, &slots) {
                let lo8 = _mm512_castsi512_si256(leaf_slots);
                let hi8 = _mm512_extracti64x4_epi64::<1>(leaf_slots);
                // SAFETY: Every lane of `lo8` is masked to `0..64`.
                let v_lo = unsafe { gather_f64x8(lo8, leaves_ptr) };
                // SAFETY: Every lane of `hi8` is masked to `0..64`.
                let v_hi = unsafe { gather_f64x8(hi8, leaves_ptr) };
                storeu_f64x8((&mut tile_vals[lr..lr + 8]).try_into().unwrap(), v_lo);
                storeu_f64x8((&mut tile_vals[lr + 8..lr + 16]).try_into().unwrap(), v_hi);
            } else {
                for (lane, &s) in slots.iter().enumerate() {
                    let slot = s as usize;
                    tile_vals[lr + lane] = arr.leaves[slot];
                    let is_cont = ((cont_mask >> slot) & 1) as usize;
                    tail_rows[tail_count & MASK] = (lr + lane) as u16;
                    tail_nodes[tail_count & MASK] = cont_nodes[slot];
                    tail_count += is_cont;
                }
            }
            lr += 16;
            row_off += 16 * n_cols;
        }
        let rem = sub_len - lr;
        if rem > 0 {
            let k_tail: __mmask16 = (1u16 << rem) - 1;
            // SAFETY: `row_off + rem * n_cols <= sub_data.len()`.
            let base = unsafe { sub_ptr.add(row_off) };
            // SAFETY: `k_tail` enables strictly lanes `0..rem` within `sub_data[row_off..]`.
            let leaf_slots =
                unsafe { tables.eval_tail_leaves::<6, MIXED_DEF>(base, row_offsets, k_tail) };
            storeu_u32x16(&mut slots, leaf_slots);
            if !any_cont_u32x16_prefix(cont_mask, &slots, rem) {
                // SAFETY: Lanes `0..rem` index valid leaf slots and `tile_vals[lr..]` covers `rem`.
                unsafe {
                    store_leaves_tail(leaves_ptr, leaf_slots, rem, &mut tile_vals[lr..]);
                }
            } else {
                for (lane, &s) in slots[..rem].iter().enumerate() {
                    let slot = s as usize;
                    tile_vals[lr + lane] = arr.leaves[slot];
                    let is_cont = ((cont_mask >> slot) & 1) as usize;
                    tail_rows[tail_count & MASK] = (lr + lane) as u16;
                    tail_nodes[tail_count & MASK] = cont_nodes[slot];
                    tail_count += is_cont;
                }
            }
        }

        let mut ti = 0usize;
        while ti + 16 <= tail_count {
            let local_rows: [usize; 16] = core::array::from_fn(|k| tail_rows[ti + k] as usize);
            let node_ids: [usize; 16] = core::array::from_fn(|k| tail_nodes[ti + k] as usize);
            let row_ptrs: [*const f32; 16] = core::array::from_fn(|k| {
                // SAFETY: Every compacted `local_rows[k] < sub_len`.
                unsafe { sub_ptr.add(local_rows[k] * n_cols) }
            });
            // SAFETY: Every compacted `node_ids[k]` is a validated internal node `< compact.len()`.
            let vals =
                unsafe { finish_compact_16_rows::<NO_NAN, true>(compact, node_ids, row_ptrs) };
            for k in 0..16 {
                tile_vals[local_rows[k] & MASK] = vals[k];
            }
            ti += 16;
        }
        if ti + 8 <= tail_count {
            let local_rows: [usize; 8] = core::array::from_fn(|k| tail_rows[ti + k] as usize);
            let node_ids: [usize; 8] = core::array::from_fn(|k| tail_nodes[ti + k] as usize);
            let row_ptrs: [*const f32; 8] = core::array::from_fn(|k| {
                // SAFETY: Every compacted `local_rows[k] < sub_len`.
                unsafe { sub_ptr.add(local_rows[k] * n_cols) }
            });
            // SAFETY: Every compacted `node_ids[k]` is a validated internal node `< compact.len()`.
            let vals =
                unsafe { finish_compact_8_rows::<NO_NAN, true>(compact, node_ids, row_ptrs) };
            for k in 0..8 {
                tile_vals[local_rows[k] & MASK] = vals[k];
            }
            ti += 8;
        }
        if ti + 4 <= tail_count {
            let local_rows: [usize; 4] = core::array::from_fn(|k| tail_rows[ti + k] as usize);
            let node_ids: [usize; 4] = core::array::from_fn(|k| tail_nodes[ti + k] as usize);
            let row_ptrs: [*const f32; 4] = core::array::from_fn(|k| {
                // SAFETY: Every compacted `local_rows[k] < sub_len`.
                unsafe { sub_ptr.add(local_rows[k] * n_cols) }
            });
            // SAFETY: Every compacted `node_ids[k]` is a validated internal node `< compact.len()`.
            let vals =
                unsafe { finish_compact_4_rows::<NO_NAN, true>(compact, node_ids, row_ptrs) };
            for k in 0..4 {
                tile_vals[local_rows[k] & MASK] = vals[k];
            }
            ti += 4;
        }
        while ti < tail_count {
            let r = tail_rows[ti] as usize;
            // SAFETY: `r < sub_len`.
            let row_ptr = unsafe { sub_ptr.add(r * n_cols) };
            // SAFETY: `tail_nodes[ti]` is a validated internal node `< compact.len()`.
            let val = unsafe {
                finish_compact_1_row::<NO_NAN>(compact, tail_nodes[ti] as usize, row_ptr)
            };
            tile_vals[r & MASK] = val;
            ti += 1;
        }

        let dst_sub = &mut tile_out[sub_off..sub_off + sub_len];
        let mut j = 0usize;
        while j + 8 <= sub_len {
            let v = loadu_f64x8((&tile_vals[j..j + 8]).try_into().unwrap());
            add_store_f64x8((&mut dst_sub[j..j + 8]).try_into().unwrap(), v);
            j += 8;
        }
        if j < sub_len {
            add_f64_tail_unmasked(&mut dst_sub[j..], &tile_vals[j..sub_len]);
        }
        sub_off += sub_len;
    }
}

/// Evaluates a [`CompactNodeF32`]-backed Hybrid Top-6 scalar tree over `tile_out` (isolating
/// the `256 KiB` native stack buffer inside `#[inline(never)]`).
#[inline(never)]
#[allow(unsafe_code, clippy::too_many_arguments)]
fn eval_loaded_hybrid_compact_scalar(
    arr: &FlatArrayTreeF32,
    cont_nodes: &[u32; ARRAY_TREE_MAX_LEAVES],
    cont_mask: u64,
    any_default_right: bool,
    no_nan: bool,
    tail_cmp_mode: u8,
    nodes: &[TreeNode],
    data: &[f32],
    n_cols: usize,
    row_start: usize,
    tile_out: &mut [f64],
    tile_vals: &mut [f64; HYBRID_SUB_TILE],
    tail_rows: &mut [u16; HYBRID_SUB_TILE],
    tail_nodes: &mut [u32; HYBRID_SUB_TILE],
) {
    let mut buf = [MaybeUninit::<CompactNodeF32>::uninit(); COMPACT_DEEP_MAX_NODES];
    match tail_cmp_mode {
        NUM_CMP_LE => build_compact_nodes::<NUM_CMP_LE>(nodes, &mut buf),
        NUM_CMP_LT => build_compact_nodes::<NUM_CMP_LT>(nodes, &mut buf),
        _ => build_compact_nodes::<NUM_CMP_MIXED>(nodes, &mut buf),
    }
    // SAFETY: `build_compact_nodes` initialized `buf[0..nodes.len()]` completely.
    let compact =
        unsafe { core::slice::from_raw_parts(buf.as_ptr().cast::<CompactNodeF32>(), nodes.len()) };
    let mixed_def = any_default_right && !no_nan;

    if cont_mask == u64::MAX {
        match (mixed_def, no_nan) {
            // SAFETY: Runtime AVX-512 support and all bounds verified by caller.
            (false, true) => unsafe {
                eval_hybrid_dense_compact_scalar::<false, true>(
                    arr, cont_nodes, compact, data, n_cols, row_start, tile_out,
                );
            },
            // SAFETY: Same contract.
            (false, false) => unsafe {
                eval_hybrid_dense_compact_scalar::<false, false>(
                    arr, cont_nodes, compact, data, n_cols, row_start, tile_out,
                );
            },
            // SAFETY: Same contract.
            (true, _) => unsafe {
                eval_hybrid_dense_compact_scalar::<true, false>(
                    arr, cont_nodes, compact, data, n_cols, row_start, tile_out,
                );
            },
        }
    } else if cont_mask.count_ones() >= HYBRID_DENSE_FRONTIER_MIN_SLOTS {
        match (mixed_def, no_nan) {
            // SAFETY: Runtime AVX-512 support and all bounds verified by caller.
            (false, true) => unsafe {
                eval_hybrid_mostly_dense_compact_scalar::<false, true>(
                    arr, cont_nodes, cont_mask, compact, data, n_cols, row_start, tile_out,
                );
            },
            // SAFETY: Same contract.
            (false, false) => unsafe {
                eval_hybrid_mostly_dense_compact_scalar::<false, false>(
                    arr, cont_nodes, cont_mask, compact, data, n_cols, row_start, tile_out,
                );
            },
            // SAFETY: Same contract.
            (true, _) => unsafe {
                eval_hybrid_mostly_dense_compact_scalar::<true, false>(
                    arr, cont_nodes, cont_mask, compact, data, n_cols, row_start, tile_out,
                );
            },
        }
    } else {
        match (mixed_def, no_nan) {
            // SAFETY: Runtime AVX-512 support and all bounds verified by caller.
            (false, true) => unsafe {
                eval_hybrid_sparse_compact_scalar::<false, true>(
                    arr, cont_nodes, cont_mask, compact, data, n_cols, row_start, tile_out,
                    tile_vals, tail_rows, tail_nodes,
                );
            },
            // SAFETY: Same contract.
            (false, false) => unsafe {
                eval_hybrid_sparse_compact_scalar::<false, false>(
                    arr, cont_nodes, cont_mask, compact, data, n_cols, row_start, tile_out,
                    tile_vals, tail_rows, tail_nodes,
                );
            },
            // SAFETY: Same contract.
            (true, _) => unsafe {
                eval_hybrid_sparse_compact_scalar::<true, false>(
                    arr, cont_nodes, cont_mask, compact, data, n_cols, row_start, tile_out,
                    tile_vals, tail_rows, tail_nodes,
                );
            },
        }
    }
}

#[target_feature(enable = "avx512f,avx512dq,avx512vl")]
#[allow(unsafe_code, clippy::too_many_arguments)]
unsafe fn eval_hybrid_subtile_vals<
    const MIXED_DEF: bool,
    const TAIL_CMP: u8,
    const NO_NAN: bool,
>(
    arr: &FlatArrayTreeF32,
    cont_nodes: &[u32; ARRAY_TREE_MAX_LEAVES],
    cont_mask: u64,
    nodes: &[TreeNode],
    sub_data: &[f32],
    n_cols: usize,
    sub_len: usize,
    row_offsets: __m512i,
    tables: &ArrayTables512,
    tile_vals: &mut [f64; HYBRID_SUB_TILE],
    tail_rows: &mut [u16; HYBRID_SUB_TILE],
    tail_nodes: &mut [u32; HYBRID_SUB_TILE],
) {
    debug_assert!(sub_len <= HYBRID_SUB_TILE);
    const MASK: usize = HYBRID_SUB_TILE - 1;
    let sub_ptr = sub_data.as_ptr();
    let leaves_ptr = arr.leaves.as_ptr();
    let mut tail_count = 0usize;
    let mut slots = [0u32; 16];

    let mut lr = 0usize;
    let mut row_off = 0usize;
    while lr + 16 <= sub_len {
        // SAFETY: `row_off + 16 * n_cols <= sub_data.len()`.
        let base = unsafe { sub_ptr.add(row_off) };
        // SAFETY: Caller verified `16 * n_cols <= i32::MAX` and feature bounds.
        let leaf_slots = unsafe { tables.eval_16_leaves::<6, MIXED_DEF>(base, row_offsets) };
        storeu_u32x16(&mut slots, leaf_slots);
        if !any_cont_u32x16(cont_mask, &slots) {
            let lo8 = _mm512_castsi512_si256(leaf_slots);
            let hi8 = _mm512_extracti64x4_epi64::<1>(leaf_slots);
            // SAFETY: Every lane of `lo8` is masked to `0..64`.
            let v_lo = unsafe { gather_f64x8(lo8, leaves_ptr) };
            // SAFETY: Every lane of `hi8` is masked to `0..64`.
            let v_hi = unsafe { gather_f64x8(hi8, leaves_ptr) };
            storeu_f64x8((&mut tile_vals[lr..lr + 8]).try_into().unwrap(), v_lo);
            storeu_f64x8((&mut tile_vals[lr + 8..lr + 16]).try_into().unwrap(), v_hi);
        } else {
            for (lane, &s) in slots.iter().enumerate() {
                let slot = s as usize;
                tile_vals[lr + lane] = arr.leaves[slot];
                let is_cont = ((cont_mask >> slot) & 1) as usize;
                tail_rows[tail_count & MASK] = (lr + lane) as u16;
                tail_nodes[tail_count & MASK] = cont_nodes[slot];
                tail_count += is_cont;
            }
        }
        lr += 16;
        row_off += 16 * n_cols;
    }
    let rem = sub_len - lr;
    if rem > 0 {
        let k_tail: __mmask16 = (1u16 << rem) - 1;
        // SAFETY: `row_off + rem * n_cols <= sub_data.len()`.
        let base = unsafe { sub_ptr.add(row_off) };
        // SAFETY: `k_tail` enables strictly lanes `0..rem` within `sub_data[row_off..]`.
        let leaf_slots =
            unsafe { tables.eval_tail_leaves::<6, MIXED_DEF>(base, row_offsets, k_tail) };
        storeu_u32x16(&mut slots, leaf_slots);
        if !any_cont_u32x16_prefix(cont_mask, &slots, rem) {
            // SAFETY: Lanes `0..rem` index valid leaf slots and `tile_vals[lr..]` covers `rem`.
            unsafe { store_leaves_tail(leaves_ptr, leaf_slots, rem, &mut tile_vals[lr..]) };
        } else {
            for (lane, &s) in slots[..rem].iter().enumerate() {
                let slot = s as usize;
                tile_vals[lr + lane] = arr.leaves[slot];
                let is_cont = ((cont_mask >> slot) & 1) as usize;
                tail_rows[tail_count & MASK] = (lr + lane) as u16;
                tail_nodes[tail_count & MASK] = cont_nodes[slot];
                tail_count += is_cont;
            }
        }
    }

    let mut ti = 0usize;
    while ti + 16 <= tail_count {
        let local_rows: [usize; 16] = core::array::from_fn(|k| tail_rows[ti + k] as usize);
        let node_ids: [usize; 16] = core::array::from_fn(|k| tail_nodes[ti + k] as usize);
        let row_ptrs: [*const f32; 16] = core::array::from_fn(|k| {
            // SAFETY: Every compacted `local_rows[k] < sub_len`.
            unsafe { sub_ptr.add(local_rows[k] * n_cols) }
        });
        // SAFETY: Every compacted `node_ids[k]` is a validated internal node `< nodes.len()`.
        let leaves = unsafe {
            finish_f32_16_leaf_nodes_rows_mode::<TAIL_CMP, true, NO_NAN>(nodes, node_ids, row_ptrs)
        };
        for k in 0..16 {
            tile_vals[local_rows[k] & MASK] = leaves[k].threshold_or_value;
        }
        ti += 16;
    }
    if ti + 8 <= tail_count {
        let local_rows: [usize; 8] = core::array::from_fn(|k| tail_rows[ti + k] as usize);
        let node_ids: [usize; 8] = core::array::from_fn(|k| tail_nodes[ti + k] as usize);
        let row_ptrs: [*const f32; 8] = core::array::from_fn(|k| {
            // SAFETY: Every compacted `local_rows[k] < sub_len`.
            unsafe { sub_ptr.add(local_rows[k] * n_cols) }
        });
        // SAFETY: Every compacted `node_ids[k]` is a validated internal node `< nodes.len()`.
        let leaves = unsafe {
            finish_f32_8_leaf_nodes_rows_mode::<TAIL_CMP, true, NO_NAN>(nodes, node_ids, row_ptrs)
        };
        for k in 0..8 {
            tile_vals[local_rows[k] & MASK] = leaves[k].threshold_or_value;
        }
        ti += 8;
    }
    if ti + 4 <= tail_count {
        let local_rows: [usize; 4] = core::array::from_fn(|k| tail_rows[ti + k] as usize);
        let node_ids: [usize; 4] = core::array::from_fn(|k| tail_nodes[ti + k] as usize);
        let row_ptrs: [*const f32; 4] = core::array::from_fn(|k| {
            // SAFETY: Every compacted `local_rows[k] < sub_len`.
            unsafe { sub_ptr.add(local_rows[k] * n_cols) }
        });
        // SAFETY: Every compacted `node_ids[k]` is a validated internal node `< nodes.len()`.
        let leaves = unsafe {
            finish_f32_4_leaf_nodes_rows_mode::<TAIL_CMP, true, NO_NAN>(nodes, node_ids, row_ptrs)
        };
        for k in 0..4 {
            tile_vals[local_rows[k] & MASK] = leaves[k].threshold_or_value;
        }
        ti += 4;
    }
    while ti < tail_count {
        let r = tail_rows[ti] as usize;
        // SAFETY: `r < sub_len`.
        let row_ptr = unsafe { sub_ptr.add(r * n_cols) };
        // SAFETY: `tail_nodes[ti]` is a validated internal node `< nodes.len()`.
        let leaf = unsafe {
            finish_f32_1_leaf_node_from_internal_mode::<TAIL_CMP, NO_NAN>(
                nodes,
                tail_nodes[ti] as usize,
                row_ptr,
            )
        };
        tile_vals[r & MASK] = leaf.threshold_or_value;
        ti += 1;
    }
}

#[target_feature(enable = "avx512f,avx512dq,avx512vl")]
#[inline(never)]
#[allow(unsafe_code, clippy::too_many_arguments)]
unsafe fn eval_hybrid_dense_scalar<
    const MIXED_DEF: bool,
    const TAIL_CMP: u8,
    const NO_NAN: bool,
>(
    arr: &FlatArrayTreeF32,
    cont_nodes: &[u32; ARRAY_TREE_MAX_LEAVES],
    nodes: &[TreeNode],
    data: &[f32],
    n_cols: usize,
    row_start: usize,
    tile_out: &mut [f64],
) {
    let tile_rows = tile_out.len();
    let tile_data = &data[row_start * n_cols..(row_start + tile_rows) * n_cols];
    let tile_ptr = tile_data.as_ptr();
    let row_offsets = row_offsets_16(n_cols);
    let tables = ArrayTables512::load::<6, MIXED_DEF>(arr, row_offsets);
    let mut slots = [0u32; 16];

    let mut lr = 0usize;
    let mut row_off = 0usize;
    while lr + 16 <= tile_rows {
        // SAFETY: `row_off + 16 * n_cols <= tile_data.len()`.
        let base = unsafe { tile_ptr.add(row_off) };
        // SAFETY: Caller verified `16 * n_cols <= i32::MAX` and `arr.features < n_cols`.
        let leaf_slots = unsafe { tables.eval_16_leaves::<6, MIXED_DEF>(base, row_offsets) };
        storeu_u32x16(&mut slots, leaf_slots);
        // SAFETY: `base` covers `16 * n_cols` live `f32`s.
        let ptrs = unsafe { contiguous_row_ptrs16(base, n_cols) };
        let ids: [usize; 16] = core::array::from_fn(|k| cont_nodes[slots[k] as usize] as usize);
        // SAFETY: Validated internal nodes `< nodes.len()`.
        let leaves = unsafe {
            finish_f32_16_leaf_nodes_rows_mode::<TAIL_CMP, true, NO_NAN>(nodes, ids, ptrs)
        };
        let vals = leaves.map(|n| n.threshold_or_value);
        add_f64x16_in_place((&mut tile_out[lr..lr + 16]).try_into().unwrap(), &vals);
        lr += 16;
        row_off += 16 * n_cols;
    }
    let rem = tile_rows - lr;
    if rem > 0 {
        let k_tail: __mmask16 = (1u16 << rem) - 1;
        // SAFETY: `row_off + rem * n_cols <= tile_data.len()`.
        let base = unsafe { tile_ptr.add(row_off) };
        // SAFETY: `k_tail` enables strictly lanes `0..rem`.
        let leaf_slots =
            unsafe { tables.eval_tail_leaves::<6, MIXED_DEF>(base, row_offsets, k_tail) };
        storeu_u32x16(&mut slots, leaf_slots);
        let mut ti = 0usize;
        if rem >= 8 {
            // SAFETY: `rem >= 8` guarantees `base` covers `8 * n_cols` live `f32`s.
            let ptrs8 = unsafe { contiguous_row_ptrs8(base, n_cols) };
            let ids8: [usize; 8] = core::array::from_fn(|k| cont_nodes[slots[k] as usize] as usize);
            // SAFETY: Validated internal nodes `< nodes.len()`.
            let leaves8 = unsafe {
                finish_f32_8_leaf_nodes_rows_mode::<TAIL_CMP, true, NO_NAN>(nodes, ids8, ptrs8)
            };
            let vals8 = leaves8.map(|n| n.threshold_or_value);
            add_f64x8_in_place((&mut tile_out[lr..lr + 8]).try_into().unwrap(), &vals8);
            ti = 8;
        }
        while ti < rem {
            // SAFETY: `ti < rem`.
            let row_ptr = unsafe { base.add(ti * n_cols) };
            // SAFETY: Validated internal node `< nodes.len()`.
            let leaf = unsafe {
                finish_f32_1_leaf_node_from_internal_mode::<TAIL_CMP, NO_NAN>(
                    nodes,
                    cont_nodes[slots[ti] as usize] as usize,
                    row_ptr,
                )
            };
            tile_out[lr + ti] += leaf.threshold_or_value;
            ti += 1;
        }
    }
}

#[target_feature(enable = "avx512f,avx512dq,avx512vl")]
#[inline(never)]
#[allow(unsafe_code, clippy::too_many_arguments)]
unsafe fn eval_hybrid_mostly_dense_scalar<
    const MIXED_DEF: bool,
    const TAIL_CMP: u8,
    const NO_NAN: bool,
>(
    arr: &FlatArrayTreeF32,
    cont_nodes: &[u32; ARRAY_TREE_MAX_LEAVES],
    cont_mask: u64,
    nodes: &[TreeNode],
    data: &[f32],
    n_cols: usize,
    row_start: usize,
    tile_out: &mut [f64],
) {
    let tile_rows = tile_out.len();
    let tile_data = &data[row_start * n_cols..(row_start + tile_rows) * n_cols];
    let tile_ptr = tile_data.as_ptr();
    let leaves_ptr = arr.leaves.as_ptr();
    let row_offsets = row_offsets_16(n_cols);
    let tables = ArrayTables512::load::<6, MIXED_DEF>(arr, row_offsets);
    let mut slots = [0u32; 16];

    let mut lr = 0usize;
    let mut row_off = 0usize;
    while lr + 16 <= tile_rows {
        // SAFETY: `row_off + 16 * n_cols <= tile_data.len()`.
        let base = unsafe { tile_ptr.add(row_off) };
        // SAFETY: Caller verified `16 * n_cols <= i32::MAX` and `arr.features < n_cols`.
        let leaf_slots = unsafe { tables.eval_16_leaves::<6, MIXED_DEF>(base, row_offsets) };
        storeu_u32x16(&mut slots, leaf_slots);
        if !any_cont_u32x16(cont_mask, &slots) {
            // SAFETY: All 16 lanes are masked to `0..64`.
            unsafe {
                acc_leaves_16(
                    leaves_ptr,
                    leaf_slots,
                    (&mut tile_out[lr..lr + 16]).try_into().unwrap(),
                );
            }
        } else {
            // SAFETY: `base` covers `16 * n_cols` live `f32`s.
            let ptrs = unsafe { contiguous_row_ptrs16(base, n_cols) };
            let ids: [usize; 16] = core::array::from_fn(|k| cont_nodes[slots[k] as usize] as usize);
            // SAFETY: Validated nodes `< nodes.len()`.
            let leaves = unsafe {
                finish_f32_16_leaf_nodes_rows_mode::<TAIL_CMP, false, NO_NAN>(nodes, ids, ptrs)
            };
            let vals = leaves.map(|n| n.threshold_or_value);
            add_f64x16_in_place((&mut tile_out[lr..lr + 16]).try_into().unwrap(), &vals);
        }
        lr += 16;
        row_off += 16 * n_cols;
    }
    let rem = tile_rows - lr;
    if rem > 0 {
        let k_tail: __mmask16 = (1u16 << rem) - 1;
        // SAFETY: `row_off + rem * n_cols <= tile_data.len()`.
        let base = unsafe { tile_ptr.add(row_off) };
        // SAFETY: `k_tail` enables strictly lanes `0..rem`.
        let leaf_slots =
            unsafe { tables.eval_tail_leaves::<6, MIXED_DEF>(base, row_offsets, k_tail) };
        storeu_u32x16(&mut slots, leaf_slots);
        if !any_cont_u32x16_prefix(cont_mask, &slots, rem) {
            // SAFETY: Lanes `0..rem` index valid leaf slots and `tile_out[lr..]` has length `rem`.
            unsafe { acc_leaves_tail(leaves_ptr, leaf_slots, rem, &mut tile_out[lr..]) };
        } else {
            for ti in 0..rem {
                let slot = slots[ti] as usize;
                let val = if ((cont_mask >> slot) & 1) == 0 {
                    arr.leaves[slot]
                } else {
                    // SAFETY: `ti < rem`.
                    let row_ptr = unsafe { base.add(ti * n_cols) };
                    // SAFETY: Set bit of `cont_mask` guarantees `cont_nodes[slot]` is internal `< nodes.len()`.
                    let leaf = unsafe {
                        finish_f32_1_leaf_node_from_internal_mode::<TAIL_CMP, NO_NAN>(
                            nodes,
                            cont_nodes[slot] as usize,
                            row_ptr,
                        )
                    };
                    leaf.threshold_or_value
                };
                tile_out[lr + ti] += val;
            }
        }
    }
}

#[target_feature(enable = "avx512f,avx512dq,avx512vl")]
#[inline(never)]
#[allow(unsafe_code, clippy::too_many_arguments)]
unsafe fn eval_hybrid_sparse_scalar<
    const MIXED_DEF: bool,
    const TAIL_CMP: u8,
    const NO_NAN: bool,
>(
    arr: &FlatArrayTreeF32,
    cont_nodes: &[u32; ARRAY_TREE_MAX_LEAVES],
    cont_mask: u64,
    nodes: &[TreeNode],
    data: &[f32],
    n_cols: usize,
    row_start: usize,
    tile_out: &mut [f64],
    tile_vals: &mut [f64; HYBRID_SUB_TILE],
    tail_rows: &mut [u16; HYBRID_SUB_TILE],
    tail_nodes: &mut [u32; HYBRID_SUB_TILE],
) {
    let tile_rows = tile_out.len();
    let tile_data = &data[row_start * n_cols..(row_start + tile_rows) * n_cols];
    let row_offsets = row_offsets_16(n_cols);
    let tables = ArrayTables512::load::<6, MIXED_DEF>(arr, row_offsets);

    let mut sub_off = 0usize;
    while sub_off < tile_rows {
        let sub_len = (tile_rows - sub_off).min(HYBRID_SUB_TILE);
        let sub_data = &tile_data[sub_off * n_cols..(sub_off + sub_len) * n_cols];
        // SAFETY: `sub_len <= HYBRID_SUB_TILE`, `sub_data.len() == sub_len * n_cols`, and caller
        // verified AVX-512 support and validated tree/feature bounds.
        unsafe {
            eval_hybrid_subtile_vals::<MIXED_DEF, TAIL_CMP, NO_NAN>(
                arr,
                cont_nodes,
                cont_mask,
                nodes,
                sub_data,
                n_cols,
                sub_len,
                row_offsets,
                &tables,
                tile_vals,
                tail_rows,
                tail_nodes,
            );
        }
        let dst_sub = &mut tile_out[sub_off..sub_off + sub_len];
        let mut j = 0usize;
        while j + 8 <= sub_len {
            let v = loadu_f64x8((&tile_vals[j..j + 8]).try_into().unwrap());
            add_store_f64x8((&mut dst_sub[j..j + 8]).try_into().unwrap(), v);
            j += 8;
        }
        if j < sub_len {
            add_f64_tail_unmasked(&mut dst_sub[j..], &tile_vals[j..sub_len]);
        }
        sub_off += sub_len;
    }
}

type HybridDenseScalarFn = unsafe fn(
    &FlatArrayTreeF32,
    &[u32; ARRAY_TREE_MAX_LEAVES],
    &[TreeNode],
    &[f32],
    usize,
    usize,
    &mut [f64],
);
type HybridMostlyDenseScalarFn = unsafe fn(
    &FlatArrayTreeF32,
    &[u32; ARRAY_TREE_MAX_LEAVES],
    u64,
    &[TreeNode],
    &[f32],
    usize,
    usize,
    &mut [f64],
);
type HybridSparseScalarFn = unsafe fn(
    &FlatArrayTreeF32,
    &[u32; ARRAY_TREE_MAX_LEAVES],
    u64,
    &[TreeNode],
    &[f32],
    usize,
    usize,
    &mut [f64],
    &mut [f64; HYBRID_SUB_TILE],
    &mut [u16; HYBRID_SUB_TILE],
    &mut [u32; HYBRID_SUB_TILE],
);

#[allow(unsafe_code, clippy::too_many_arguments)]
fn eval_loaded_hybrid_scalar_inner(
    arr: &FlatArrayTreeF32,
    cont_nodes: &[u32; ARRAY_TREE_MAX_LEAVES],
    cont_mask: u64,
    mixed_def: bool,
    no_nan: bool,
    tail_cmp_mode: u8,
    nodes: &[TreeNode],
    data: &[f32],
    n_cols: usize,
    row_start: usize,
    tile_out: &mut [f64],
    tile_vals: &mut [f64; HYBRID_SUB_TILE],
    tail_rows: &mut [u16; HYBRID_SUB_TILE],
    tail_nodes: &mut [u32; HYBRID_SUB_TILE],
) {
    if cont_mask == u64::MAX {
        let f: HybridDenseScalarFn = match (mixed_def, tail_cmp_mode, no_nan) {
            (false, NUM_CMP_LE, true) => eval_hybrid_dense_scalar::<false, NUM_CMP_LE, true>,
            (false, NUM_CMP_LE, false) => eval_hybrid_dense_scalar::<false, NUM_CMP_LE, false>,
            (true, NUM_CMP_LE, _) => eval_hybrid_dense_scalar::<true, NUM_CMP_LE, false>,
            (false, NUM_CMP_LT, true) => eval_hybrid_dense_scalar::<false, NUM_CMP_LT, true>,
            (false, NUM_CMP_LT, false) => eval_hybrid_dense_scalar::<false, NUM_CMP_LT, false>,
            (true, NUM_CMP_LT, _) => eval_hybrid_dense_scalar::<true, NUM_CMP_LT, false>,
            (false, _, true) => eval_hybrid_dense_scalar::<false, NUM_CMP_MIXED, true>,
            (false, _, false) => eval_hybrid_dense_scalar::<false, NUM_CMP_MIXED, false>,
            (true, _, _) => eval_hybrid_dense_scalar::<true, NUM_CMP_MIXED, false>,
        };
        // SAFETY: Runtime AVX-512 support and all bounds verified by caller.
        unsafe { f(arr, cont_nodes, nodes, data, n_cols, row_start, tile_out) };
    } else if cont_mask.count_ones() >= HYBRID_DENSE_FRONTIER_MIN_SLOTS {
        let f: HybridMostlyDenseScalarFn = match (mixed_def, tail_cmp_mode, no_nan) {
            (false, NUM_CMP_LE, true) => eval_hybrid_mostly_dense_scalar::<false, NUM_CMP_LE, true>,
            (false, NUM_CMP_LE, false) => {
                eval_hybrid_mostly_dense_scalar::<false, NUM_CMP_LE, false>
            }
            (true, NUM_CMP_LE, _) => eval_hybrid_mostly_dense_scalar::<true, NUM_CMP_LE, false>,
            (false, NUM_CMP_LT, true) => eval_hybrid_mostly_dense_scalar::<false, NUM_CMP_LT, true>,
            (false, NUM_CMP_LT, false) => {
                eval_hybrid_mostly_dense_scalar::<false, NUM_CMP_LT, false>
            }
            (true, NUM_CMP_LT, _) => eval_hybrid_mostly_dense_scalar::<true, NUM_CMP_LT, false>,
            (false, _, true) => eval_hybrid_mostly_dense_scalar::<false, NUM_CMP_MIXED, true>,
            (false, _, false) => eval_hybrid_mostly_dense_scalar::<false, NUM_CMP_MIXED, false>,
            (true, _, _) => eval_hybrid_mostly_dense_scalar::<true, NUM_CMP_MIXED, false>,
        };
        // SAFETY: Runtime AVX-512 support and all bounds verified by caller.
        unsafe {
            f(
                arr, cont_nodes, cont_mask, nodes, data, n_cols, row_start, tile_out,
            );
        }
    } else {
        let f: HybridSparseScalarFn = match (mixed_def, tail_cmp_mode, no_nan) {
            (false, NUM_CMP_LE, true) => eval_hybrid_sparse_scalar::<false, NUM_CMP_LE, true>,
            (false, NUM_CMP_LE, false) => eval_hybrid_sparse_scalar::<false, NUM_CMP_LE, false>,
            (true, NUM_CMP_LE, _) => eval_hybrid_sparse_scalar::<true, NUM_CMP_LE, false>,
            (false, NUM_CMP_LT, true) => eval_hybrid_sparse_scalar::<false, NUM_CMP_LT, true>,
            (false, NUM_CMP_LT, false) => eval_hybrid_sparse_scalar::<false, NUM_CMP_LT, false>,
            (true, NUM_CMP_LT, _) => eval_hybrid_sparse_scalar::<true, NUM_CMP_LT, false>,
            (false, _, true) => eval_hybrid_sparse_scalar::<false, NUM_CMP_MIXED, true>,
            (false, _, false) => eval_hybrid_sparse_scalar::<false, NUM_CMP_MIXED, false>,
            (true, _, _) => eval_hybrid_sparse_scalar::<true, NUM_CMP_MIXED, false>,
        };
        // SAFETY: Runtime AVX-512 support and all bounds verified by caller.
        unsafe {
            f(
                arr, cont_nodes, cont_mask, nodes, data, n_cols, row_start, tile_out, tile_vals,
                tail_rows, tail_nodes,
            );
        }
    }
}

#[allow(clippy::too_many_arguments)]
fn eval_loaded_hybrid_scalar_mode(
    arr: &FlatArrayTreeF32,
    cont_nodes: &[u32; ARRAY_TREE_MAX_LEAVES],
    cont_mask: u64,
    any_default_right: bool,
    no_nan: bool,
    tail_cmp_mode: u8,
    tree_n_features: usize,
    nodes: &[TreeNode],
    data: &[f32],
    n_cols: usize,
    row_start: usize,
    tile_out: &mut [f64],
    tile_vals: &mut [f64; HYBRID_SUB_TILE],
    tail_rows: &mut [u16; HYBRID_SUB_TILE],
    tail_nodes: &mut [u32; HYBRID_SUB_TILE],
) {
    debug_assert!(is_avx512_available());
    assert!(n_cols <= AVX512_MAX_GATHER_COLS);
    assert!(
        row_start
            .checked_add(tile_out.len())
            .and_then(|end| end.checked_mul(n_cols))
            .is_some_and(|n| n <= data.len())
    );
    if nodes.len() <= COMPACT_DEEP_MAX_NODES
        && tree_n_features <= (u16::MAX as usize) + 1
        && tile_out.len() >= compact_deep_min_rows(nodes.len())
    {
        eval_loaded_hybrid_compact_scalar(
            arr,
            cont_nodes,
            cont_mask,
            any_default_right,
            no_nan,
            tail_cmp_mode,
            nodes,
            data,
            n_cols,
            row_start,
            tile_out,
            tile_vals,
            tail_rows,
            tail_nodes,
        );
        return;
    }
    eval_loaded_hybrid_scalar_inner(
        arr,
        cont_nodes,
        cont_mask,
        any_default_right && !no_nan,
        no_nan,
        tail_cmp_mode,
        nodes,
        data,
        n_cols,
        row_start,
        tile_out,
        tile_vals,
        tail_rows,
        tail_nodes,
    );
}

#[target_feature(enable = "avx512f,avx512dq,avx512vl")]
#[inline(never)]
#[allow(unsafe_code, clippy::too_many_arguments)]
unsafe fn eval_hybrid_multi_impl<const MIXED_DEF: bool, const TAIL_CMP: u8>(
    arr: &FlatArrayTreeF32,
    cont_nodes: &[u32; ARRAY_TREE_MAX_LEAVES],
    cont_mask: u64,
    nodes: &[TreeNode],
    data: &[f32],
    n_cols: usize,
    row_start: usize,
    tile_out: &mut [f64],
    num_outputs: usize,
    out_idx: usize,
    tile_vals: &mut [f64; HYBRID_SUB_TILE],
    tail_rows: &mut [u16; HYBRID_SUB_TILE],
    tail_nodes: &mut [u32; HYBRID_SUB_TILE],
) {
    let tile_rows = tile_out.len() / num_outputs;
    let tile_data = &data[row_start * n_cols..(row_start + tile_rows) * n_cols];
    let row_offsets = row_offsets_16(n_cols);
    let tables = ArrayTables512::load::<6, MIXED_DEF>(arr, row_offsets);

    let mut sub_off = 0usize;
    while sub_off < tile_rows {
        let sub_len = (tile_rows - sub_off).min(HYBRID_SUB_TILE);
        let sub_data = &tile_data[sub_off * n_cols..(sub_off + sub_len) * n_cols];
        // SAFETY: `sub_len <= HYBRID_SUB_TILE` and caller verified AVX-512 and bounds.
        unsafe {
            eval_hybrid_subtile_vals::<MIXED_DEF, TAIL_CMP, false>(
                arr,
                cont_nodes,
                cont_mask,
                nodes,
                sub_data,
                n_cols,
                sub_len,
                row_offsets,
                &tables,
                tile_vals,
                tail_rows,
                tail_nodes,
            );
        }
        for (i, &val) in tile_vals[..sub_len].iter().enumerate() {
            tile_out[(sub_off + i) * num_outputs + out_idx] += val;
        }
        sub_off += sub_len;
    }
}

type HybridMultiFn = unsafe fn(
    &FlatArrayTreeF32,
    &[u32; ARRAY_TREE_MAX_LEAVES],
    u64,
    &[TreeNode],
    &[f32],
    usize,
    usize,
    &mut [f64],
    usize,
    usize,
    &mut [f64; HYBRID_SUB_TILE],
    &mut [u16; HYBRID_SUB_TILE],
    &mut [u32; HYBRID_SUB_TILE],
);

#[allow(unsafe_code, clippy::too_many_arguments)]
pub(super) fn eval_loaded_hybrid_multi(
    arr: &FlatArrayTreeF32,
    cont_nodes: &[u32; ARRAY_TREE_MAX_LEAVES],
    cont_mask: u64,
    any_default_right: bool,
    tail_cmp_mode: u8,
    nodes: &[TreeNode],
    data: &[f32],
    n_cols: usize,
    row_start: usize,
    tile_out: &mut [f64],
    num_outputs: usize,
    out_idx: usize,
    tile_vals: &mut [f64; HYBRID_SUB_TILE],
    tail_rows: &mut [u16; HYBRID_SUB_TILE],
    tail_nodes: &mut [u32; HYBRID_SUB_TILE],
) {
    debug_assert!(is_avx512_available());
    assert!(n_cols <= AVX512_MAX_GATHER_COLS);
    assert!(
        num_outputs >= 2 && out_idx < num_outputs && tile_out.len().is_multiple_of(num_outputs)
    );
    let tile_rows = tile_out.len() / num_outputs;
    assert!(
        row_start
            .checked_add(tile_rows)
            .and_then(|end| end.checked_mul(n_cols))
            .is_some_and(|n| n <= data.len())
    );
    let f: HybridMultiFn = match (any_default_right, tail_cmp_mode) {
        (false, NUM_CMP_LE) => eval_hybrid_multi_impl::<false, NUM_CMP_LE>,
        (true, NUM_CMP_LE) => eval_hybrid_multi_impl::<true, NUM_CMP_LE>,
        (false, NUM_CMP_LT) => eval_hybrid_multi_impl::<false, NUM_CMP_LT>,
        (true, NUM_CMP_LT) => eval_hybrid_multi_impl::<true, NUM_CMP_LT>,
        (false, _) => eval_hybrid_multi_impl::<false, NUM_CMP_MIXED>,
        (true, _) => eval_hybrid_multi_impl::<true, NUM_CMP_MIXED>,
    };
    // SAFETY: Runtime support for avx512f+avx512dq+avx512vl on x86_64 was verified via
    // is_avx512_available() prior to dispatch, and upfront asserts verify bounds.
    unsafe {
        f(
            arr,
            cont_nodes,
            cont_mask,
            nodes,
            data,
            n_cols,
            row_start,
            tile_out,
            num_outputs,
            out_idx,
            tile_vals,
            tail_rows,
            tail_nodes,
        );
    }
}

#[target_feature(enable = "avx512f,avx512dq,avx512vl")]
#[inline(never)]
#[allow(unsafe_code, clippy::too_many_arguments)]
unsafe fn eval_hybrid_shared_impl<const MIXED_DEF: bool, const TAIL_CMP: u8>(
    arr: &FlatArrayTreeF32,
    cont_nodes: &[u32; ARRAY_TREE_MAX_LEAVES],
    slot_lids: &[u32; ARRAY_TREE_MAX_LEAVES],
    cont_mask: u64,
    nodes: &[TreeNode],
    tree_probs: &[f64],
    data: &[f32],
    n_cols: usize,
    row_start: usize,
    tile_out: &mut [f64],
    num_outputs: usize,
    tile_lids: &mut [u32; HYBRID_SUB_TILE],
    tail_rows: &mut [u16; HYBRID_SUB_TILE],
    tail_nodes: &mut [u32; HYBRID_SUB_TILE],
) {
    const MASK: usize = HYBRID_SUB_TILE - 1;
    let tile_rows = tile_out.len() / num_outputs;
    let tile_data = &data[row_start * n_cols..(row_start + tile_rows) * n_cols];
    let row_offsets = row_offsets_16(n_cols);
    let tables = ArrayTables512::load::<6, MIXED_DEF>(arr, row_offsets);
    let lid_ptr = slot_lids.as_ptr().cast::<i32>();
    let mut slots = [0u32; 16];

    let mut sub_off = 0usize;
    while sub_off < tile_rows {
        let sub_len = (tile_rows - sub_off).min(HYBRID_SUB_TILE);
        let sub_data = &tile_data[sub_off * n_cols..(sub_off + sub_len) * n_cols];
        let sub_ptr = sub_data.as_ptr();
        let mut tail_count = 0usize;
        let mut lr = 0usize;
        let mut row_off = 0usize;

        while lr + 16 <= sub_len {
            // SAFETY: `row_off + 16 * n_cols <= sub_data.len()`.
            let base = unsafe { sub_ptr.add(row_off) };
            // SAFETY: Caller verified `16 * n_cols <= i32::MAX` and `arr.features < n_cols`.
            let leaf_slots = unsafe { tables.eval_16_leaves::<6, MIXED_DEF>(base, row_offsets) };
            storeu_u32x16(&mut slots, leaf_slots);
            if !any_cont_u32x16(cont_mask, &slots) {
                // SAFETY: Every lane of `leaf_slots` is masked to `0..64`.
                let gl = unsafe { gather_u32x16(leaf_slots, lid_ptr) };
                storeu_u32x16((&mut tile_lids[lr..lr + 16]).try_into().unwrap(), gl);
            } else {
                for (lane, &s) in slots.iter().enumerate() {
                    let slot = s as usize;
                    tile_lids[lr + lane] = slot_lids[slot];
                    let is_cont = ((cont_mask >> slot) & 1) as usize;
                    tail_rows[tail_count & MASK] = (lr + lane) as u16;
                    tail_nodes[tail_count & MASK] = cont_nodes[slot];
                    tail_count += is_cont;
                }
            }
            lr += 16;
            row_off += 16 * n_cols;
        }
        let rem = sub_len - lr;
        if rem > 0 {
            let k_tail: __mmask16 = (1u16 << rem) - 1;
            // SAFETY: `row_off + rem * n_cols <= sub_data.len()`.
            let base = unsafe { sub_ptr.add(row_off) };
            // SAFETY: `k_tail` enables strictly lanes `0..rem`.
            let leaf_slots =
                unsafe { tables.eval_tail_leaves::<6, MIXED_DEF>(base, row_offsets, k_tail) };
            storeu_u32x16(&mut slots, leaf_slots);
            for (lane, &s) in slots[..rem].iter().enumerate() {
                let slot = s as usize;
                tile_lids[lr + lane] = slot_lids[slot];
                let is_cont = ((cont_mask >> slot) & 1) as usize;
                tail_rows[tail_count & MASK] = (lr + lane) as u16;
                tail_nodes[tail_count & MASK] = cont_nodes[slot];
                tail_count += is_cont;
            }
        }

        let mut ti = 0usize;
        while ti + 16 <= tail_count {
            let local_rows: [usize; 16] = core::array::from_fn(|k| tail_rows[ti + k] as usize);
            let node_ids: [usize; 16] = core::array::from_fn(|k| tail_nodes[ti + k] as usize);
            let row_ptrs: [*const f32; 16] = core::array::from_fn(|k| {
                // SAFETY: Every compacted `local_rows[k] < sub_len`.
                unsafe { sub_ptr.add(local_rows[k] * n_cols) }
            });
            // SAFETY: Validated internal nodes `< nodes.len()`.
            let leaves = unsafe {
                finish_f32_16_leaf_nodes_rows_mode::<TAIL_CMP, true, false>(
                    nodes, node_ids, row_ptrs,
                )
            };
            for k in 0..16 {
                tile_lids[local_rows[k] & MASK] = leaves[k].leaf_id();
            }
            ti += 16;
        }
        if ti + 8 <= tail_count {
            let local_rows: [usize; 8] = core::array::from_fn(|k| tail_rows[ti + k] as usize);
            let node_ids: [usize; 8] = core::array::from_fn(|k| tail_nodes[ti + k] as usize);
            let row_ptrs: [*const f32; 8] = core::array::from_fn(|k| {
                // SAFETY: Every compacted `local_rows[k] < sub_len`.
                unsafe { sub_ptr.add(local_rows[k] * n_cols) }
            });
            // SAFETY: Validated internal nodes `< nodes.len()`.
            let leaves = unsafe {
                finish_f32_8_leaf_nodes_rows_mode::<TAIL_CMP, true, false>(
                    nodes, node_ids, row_ptrs,
                )
            };
            for k in 0..8 {
                tile_lids[local_rows[k] & MASK] = leaves[k].leaf_id();
            }
            ti += 8;
        }
        if ti + 4 <= tail_count {
            let local_rows: [usize; 4] = core::array::from_fn(|k| tail_rows[ti + k] as usize);
            let node_ids: [usize; 4] = core::array::from_fn(|k| tail_nodes[ti + k] as usize);
            let row_ptrs: [*const f32; 4] = core::array::from_fn(|k| {
                // SAFETY: Every compacted `local_rows[k] < sub_len`.
                unsafe { sub_ptr.add(local_rows[k] * n_cols) }
            });
            // SAFETY: Validated internal nodes `< nodes.len()`.
            let leaves = unsafe {
                finish_f32_4_leaf_nodes_rows_mode::<TAIL_CMP, true, false>(
                    nodes, node_ids, row_ptrs,
                )
            };
            for k in 0..4 {
                tile_lids[local_rows[k] & MASK] = leaves[k].leaf_id();
            }
            ti += 4;
        }
        while ti < tail_count {
            let r = tail_rows[ti] as usize;
            // SAFETY: `r < sub_len`.
            let row_ptr = unsafe { sub_ptr.add(r * n_cols) };
            // SAFETY: Validated internal node `< nodes.len()`.
            let leaf = unsafe {
                finish_f32_1_leaf_node_from_internal_mode::<TAIL_CMP, false>(
                    nodes,
                    tail_nodes[ti] as usize,
                    row_ptr,
                )
            };
            tile_lids[r & MASK] = leaf.leaf_id();
            ti += 1;
        }

        acc_vector_leaf_rows_avx512(
            &mut tile_out[sub_off * num_outputs..(sub_off + sub_len) * num_outputs],
            &tile_lids[..sub_len],
            tree_probs,
            num_outputs,
        );
        sub_off += sub_len;
    }
}

type HybridSharedFn = unsafe fn(
    &FlatArrayTreeF32,
    &[u32; ARRAY_TREE_MAX_LEAVES],
    &[u32; ARRAY_TREE_MAX_LEAVES],
    u64,
    &[TreeNode],
    &[f64],
    &[f32],
    usize,
    usize,
    &mut [f64],
    usize,
    &mut [u32; HYBRID_SUB_TILE],
    &mut [u16; HYBRID_SUB_TILE],
    &mut [u32; HYBRID_SUB_TILE],
);

#[allow(unsafe_code, clippy::too_many_arguments)]
pub(super) fn eval_loaded_hybrid_shared(
    arr: &FlatArrayTreeF32,
    cont_nodes: &[u32; ARRAY_TREE_MAX_LEAVES],
    slot_lids: &[u32; ARRAY_TREE_MAX_LEAVES],
    cont_mask: u64,
    any_default_right: bool,
    tail_cmp_mode: u8,
    nodes: &[TreeNode],
    tree_probs: &[f64],
    data: &[f32],
    n_cols: usize,
    row_start: usize,
    tile_out: &mut [f64],
    num_outputs: usize,
    tile_lids: &mut [u32; HYBRID_SUB_TILE],
    tail_rows: &mut [u16; HYBRID_SUB_TILE],
    tail_nodes: &mut [u32; HYBRID_SUB_TILE],
) {
    debug_assert!(is_avx512_available());
    assert!(n_cols <= AVX512_MAX_GATHER_COLS);
    assert!(num_outputs >= 2 && tile_out.len().is_multiple_of(num_outputs));
    let tile_rows = tile_out.len() / num_outputs;
    assert!(
        row_start
            .checked_add(tile_rows)
            .and_then(|end| end.checked_mul(n_cols))
            .is_some_and(|n| n <= data.len())
    );
    let f: HybridSharedFn = match (any_default_right, tail_cmp_mode) {
        (false, NUM_CMP_LE) => eval_hybrid_shared_impl::<false, NUM_CMP_LE>,
        (true, NUM_CMP_LE) => eval_hybrid_shared_impl::<true, NUM_CMP_LE>,
        (false, NUM_CMP_LT) => eval_hybrid_shared_impl::<false, NUM_CMP_LT>,
        (true, NUM_CMP_LT) => eval_hybrid_shared_impl::<true, NUM_CMP_LT>,
        (false, _) => eval_hybrid_shared_impl::<false, NUM_CMP_MIXED>,
        (true, _) => eval_hybrid_shared_impl::<true, NUM_CMP_MIXED>,
    };
    // SAFETY: Runtime support for avx512f+avx512dq+avx512vl on x86_64 was verified via
    // is_avx512_available() prior to dispatch, and upfront asserts verify bounds.
    unsafe {
        f(
            arr,
            cont_nodes,
            slot_lids,
            cont_mask,
            nodes,
            tree_probs,
            data,
            n_cols,
            row_start,
            tile_out,
            num_outputs,
            tile_lids,
            tail_rows,
            tail_nodes,
        );
    }
}

// ============================================================================
// Single-Tree Dispatch Wrappers (called from eval_numerical_tree_tile_*)
// ============================================================================

#[allow(clippy::too_many_arguments)]
pub(super) fn dispatch_scalar(
    scratch: &mut ArrayTreeScratch,
    nodes: &[TreeNode],
    max_depth: usize,
    data: &[f32],
    n_cols: usize,
    row_start: usize,
    tile_out: &mut [f64],
) {
    assert!(is_avx512_available());
    let any_dr = scratch
        .tree_f32
        .load_from_flat_tree(nodes, max_depth, &mut scratch.src_nodes);
    eval_loaded_scalar(
        &scratch.tree_f32,
        max_depth,
        any_dr,
        data,
        n_cols,
        row_start,
        tile_out,
    );
}

#[allow(clippy::too_many_arguments)]
pub(super) fn dispatch_hybrid_scalar(
    scratch: &mut ArrayTreeScratch,
    tree_n_features: usize,
    nodes: &[TreeNode],
    tail_cmp_mode: u8,
    data: &[f32],
    n_cols: usize,
    row_start: usize,
    tile_out: &mut [f64],
) {
    assert!(is_avx512_available());
    let (cont_mask, any_dr) = scratch
        .tree_f32
        .load_from_flat_tree_hybrid(nodes, &mut scratch.src_nodes);
    let cont_nodes: [u32; ARRAY_TREE_MAX_LEAVES] = scratch.src_nodes
        [ARRAY_TREE_INTERNAL_SLOTS..ARRAY_TREE_MAX_HEAP_NODES]
        .try_into()
        .expect("depth-6 continuation slice has exact length ARRAY_TREE_MAX_LEAVES");
    eval_loaded_hybrid_scalar_mode(
        &scratch.tree_f32,
        &cont_nodes,
        cont_mask,
        any_dr,
        false,
        tail_cmp_mode,
        tree_n_features,
        nodes,
        data,
        n_cols,
        row_start,
        tile_out,
        &mut scratch.tile_vals,
        &mut scratch.tail_rows,
        &mut scratch.tail_nodes,
    );
}

#[allow(clippy::too_many_arguments)]
pub(super) fn dispatch_multi(
    scratch: &mut ArrayTreeScratch,
    nodes: &[TreeNode],
    max_depth: usize,
    data: &[f32],
    n_cols: usize,
    row_start: usize,
    tile_out: &mut [f64],
    num_outputs: usize,
    out_idx: usize,
) {
    assert!(is_avx512_available());
    let any_dr = scratch
        .tree_f32
        .load_from_flat_tree(nodes, max_depth, &mut scratch.src_nodes);
    eval_loaded_multi(
        &scratch.tree_f32,
        max_depth,
        any_dr,
        data,
        n_cols,
        row_start,
        tile_out,
        num_outputs,
        out_idx,
    );
}

#[allow(clippy::too_many_arguments)]
pub(super) fn dispatch_hybrid_multi(
    scratch: &mut ArrayTreeScratch,
    nodes: &[TreeNode],
    tail_cmp_mode: u8,
    data: &[f32],
    n_cols: usize,
    row_start: usize,
    tile_out: &mut [f64],
    num_outputs: usize,
    out_idx: usize,
) {
    assert!(is_avx512_available());
    let (cont_mask, any_dr) = scratch
        .tree_f32
        .load_from_flat_tree_hybrid(nodes, &mut scratch.src_nodes);
    let cont_nodes: [u32; ARRAY_TREE_MAX_LEAVES] = scratch.src_nodes
        [ARRAY_TREE_INTERNAL_SLOTS..ARRAY_TREE_MAX_HEAP_NODES]
        .try_into()
        .expect("depth-6 continuation slice has exact length ARRAY_TREE_MAX_LEAVES");
    eval_loaded_hybrid_multi(
        &scratch.tree_f32,
        &cont_nodes,
        cont_mask,
        any_dr,
        tail_cmp_mode,
        nodes,
        data,
        n_cols,
        row_start,
        tile_out,
        num_outputs,
        out_idx,
        &mut scratch.tile_vals,
        &mut scratch.tail_rows,
        &mut scratch.tail_nodes,
    );
}

#[allow(clippy::too_many_arguments)]
pub(super) fn dispatch_shared(
    scratch: &mut ArrayTreeScratch,
    nodes: &[TreeNode],
    max_depth: usize,
    tree_probs: &[f64],
    data: &[f32],
    n_cols: usize,
    row_start: usize,
    tile_out: &mut [f64],
    num_outputs: usize,
) {
    assert!(is_avx512_available());
    let any_dr = scratch
        .tree_f32
        .load_from_flat_tree(nodes, max_depth, &mut scratch.src_nodes);
    populate_slot_leaf_ids_complete(nodes, max_depth, &scratch.src_nodes, &mut scratch.slot_lids);
    eval_loaded_shared(
        &scratch.tree_f32,
        &scratch.slot_lids,
        max_depth,
        any_dr,
        tree_probs,
        data,
        n_cols,
        row_start,
        tile_out,
        num_outputs,
    );
}

#[allow(clippy::too_many_arguments)]
pub(super) fn dispatch_hybrid_shared(
    scratch: &mut ArrayTreeScratch,
    nodes: &[TreeNode],
    tail_cmp_mode: u8,
    tree_probs: &[f64],
    data: &[f32],
    n_cols: usize,
    row_start: usize,
    tile_out: &mut [f64],
    num_outputs: usize,
) {
    assert!(is_avx512_available());
    let (cont_mask, any_dr) = scratch
        .tree_f32
        .load_from_flat_tree_hybrid(nodes, &mut scratch.src_nodes);
    let cont_nodes: [u32; ARRAY_TREE_MAX_LEAVES] = scratch.src_nodes
        [ARRAY_TREE_INTERNAL_SLOTS..ARRAY_TREE_MAX_HEAP_NODES]
        .try_into()
        .expect("depth-6 continuation slice has exact length ARRAY_TREE_MAX_LEAVES");
    populate_slot_leaf_ids_hybrid(nodes, cont_mask, &cont_nodes, &mut scratch.slot_lids);
    eval_loaded_hybrid_shared(
        &scratch.tree_f32,
        &cont_nodes,
        &scratch.slot_lids,
        cont_mask,
        any_dr,
        tail_cmp_mode,
        nodes,
        tree_probs,
        data,
        n_cols,
        row_start,
        tile_out,
        num_outputs,
        &mut scratch.tile_lids,
        &mut scratch.tail_rows,
        &mut scratch.tail_nodes,
    );
}

// ============================================================================
// Item 3.1: Stack-Allocated Micro-Batch Scalar AVX-512 (B in 16..128, d <= 6 & Hybrid Top-6)
// ============================================================================

/// Stack-resident scratch for micro-batch (`16 <= B < 128`) AVX-512 evaluation including
/// Hybrid Top-6 (`d > 6`) leaf-wise trees without allocating an unused `f64` [`FlatArrayTree`].
pub(super) struct MicroBatchAvx512Scratch {
    arr: FlatArrayTreeF32,
    src_nodes: [u32; ARRAY_TREE_MAX_HEAP_NODES],
    cont_nodes: [u32; ARRAY_TREE_MAX_LEAVES],
    tile_vals: [f64; HYBRID_SUB_TILE],
    tail_rows: [u16; HYBRID_SUB_TILE],
    tail_nodes: [u32; HYBRID_SUB_TILE],
}

impl MicroBatchAvx512Scratch {
    #[inline]
    pub(super) const fn new() -> Self {
        Self {
            arr: FlatArrayTreeF32::empty(),
            src_nodes: [0; ARRAY_TREE_MAX_HEAP_NODES],
            cont_nodes: [0; ARRAY_TREE_MAX_LEAVES],
            tile_vals: [0.0; HYBRID_SUB_TILE],
            tail_rows: [0; HYBRID_SUB_TILE],
            tail_nodes: [0; HYBRID_SUB_TILE],
        }
    }
}

#[target_feature(enable = "avx512f,avx512dq,avx512vl")]
#[inline(never)]
#[allow(unsafe_code, clippy::too_many_arguments)]
unsafe fn eval_micro_batch_scalar_impl<const NO_NAN: bool>(
    trees: &[FlatTree],
    base_score: f64,
    post_transform: PostTransform,
    raw_margin: bool,
    data: &[f32],
    n_cols: usize,
    row_start: usize,
    tile_out: &mut [f64],
    ms: &mut MicroBatchAvx512Scratch,
) {
    let tile_rows = tile_out.len();
    tile_out.fill(base_score);
    let tile_data = &data[row_start * n_cols..(row_start + tile_rows) * n_cols];
    let row_offsets = row_offsets_16(n_cols);
    let rm_src = RowMajorSource {
        data,
        n_rows: data.len() / n_cols,
        n_cols,
    };

    for tree in trees {
        let nodes = tree.nodes();
        let d = tree.max_depth();
        if d == 0 {
            let leaf_val = nodes[0].threshold_or_value;
            for acc in tile_out.iter_mut() {
                *acc += leaf_val;
            }
            continue;
        }
        let min_rows = flat_tree_min_simd_tile_rows(d, tree.num_leaves(), 16);
        if d <= ARRAY_TREE_MAX_DEPTH as u32 && tile_rows >= min_rows {
            let du = d as usize;
            let any_dr = match tree_num_cmp_mode(tree) {
                // SAFETY: `tree` is validated fast-numerical with `1 <= d <= 6`.
                NUM_CMP_LE => unsafe {
                    ms.arr.load_from_flat_tree_fast::<NUM_CMP_LE, NO_NAN>(
                        nodes,
                        du,
                        &mut ms.src_nodes,
                    )
                },
                // SAFETY: Same contract.
                NUM_CMP_LT => unsafe {
                    ms.arr.load_from_flat_tree_fast::<NUM_CMP_LT, NO_NAN>(
                        nodes,
                        du,
                        &mut ms.src_nodes,
                    )
                },
                // SAFETY: Same contract.
                _ => unsafe {
                    ms.arr.load_from_flat_tree_fast::<NUM_CMP_MIXED, NO_NAN>(
                        nodes,
                        du,
                        &mut ms.src_nodes,
                    )
                },
            };
            if NO_NAN || !any_dr {
                match du {
                    // SAFETY: Caller verified bounds and `16 * n_cols <= i32::MAX`.
                    1 => unsafe {
                        eval_tile_scalar_inlined::<1, false>(
                            &ms.arr,
                            tile_data,
                            n_cols,
                            row_offsets,
                            tile_out,
                        );
                    },
                    // SAFETY: Same contract.
                    2 => unsafe {
                        eval_tile_scalar_inlined::<2, false>(
                            &ms.arr,
                            tile_data,
                            n_cols,
                            row_offsets,
                            tile_out,
                        );
                    },
                    // SAFETY: Same contract.
                    3 => unsafe {
                        eval_tile_scalar_inlined::<3, false>(
                            &ms.arr,
                            tile_data,
                            n_cols,
                            row_offsets,
                            tile_out,
                        );
                    },
                    // SAFETY: Same contract.
                    4 => unsafe {
                        eval_tile_scalar_inlined::<4, false>(
                            &ms.arr,
                            tile_data,
                            n_cols,
                            row_offsets,
                            tile_out,
                        );
                    },
                    // SAFETY: Same contract.
                    5 => unsafe {
                        eval_tile_scalar_inlined::<5, false>(
                            &ms.arr,
                            tile_data,
                            n_cols,
                            row_offsets,
                            tile_out,
                        );
                    },
                    // SAFETY: Same contract.
                    _ => unsafe {
                        eval_tile_scalar_inlined::<6, false>(
                            &ms.arr,
                            tile_data,
                            n_cols,
                            row_offsets,
                            tile_out,
                        );
                    },
                }
            } else {
                match du {
                    // SAFETY: Same contract.
                    1 => unsafe {
                        eval_tile_scalar_inlined::<1, true>(
                            &ms.arr,
                            tile_data,
                            n_cols,
                            row_offsets,
                            tile_out,
                        );
                    },
                    // SAFETY: Same contract.
                    2 => unsafe {
                        eval_tile_scalar_inlined::<2, true>(
                            &ms.arr,
                            tile_data,
                            n_cols,
                            row_offsets,
                            tile_out,
                        );
                    },
                    // SAFETY: Same contract.
                    3 => unsafe {
                        eval_tile_scalar_inlined::<3, true>(
                            &ms.arr,
                            tile_data,
                            n_cols,
                            row_offsets,
                            tile_out,
                        );
                    },
                    // SAFETY: Same contract.
                    4 => unsafe {
                        eval_tile_scalar_inlined::<4, true>(
                            &ms.arr,
                            tile_data,
                            n_cols,
                            row_offsets,
                            tile_out,
                        );
                    },
                    // SAFETY: Same contract.
                    5 => unsafe {
                        eval_tile_scalar_inlined::<5, true>(
                            &ms.arr,
                            tile_data,
                            n_cols,
                            row_offsets,
                            tile_out,
                        );
                    },
                    // SAFETY: Same contract.
                    _ => unsafe {
                        eval_tile_scalar_inlined::<6, true>(
                            &ms.arr,
                            tile_data,
                            n_cols,
                            row_offsets,
                            tile_out,
                        );
                    },
                }
            }
        } else if d > ARRAY_TREE_MAX_DEPTH as u32 && tile_rows >= min_rows {
            let cmp_mode = tree_num_cmp_mode(tree);
            let (cont_mask, any_dr) = match cmp_mode {
                // SAFETY: `tree` is validated fast-numerical with `d > 6`.
                NUM_CMP_LE => unsafe {
                    ms.arr
                        .load_from_flat_tree_hybrid_fast::<NUM_CMP_LE, NO_NAN>(
                            nodes,
                            &mut ms.src_nodes,
                            &mut ms.cont_nodes,
                        )
                },
                // SAFETY: Same contract.
                NUM_CMP_LT => unsafe {
                    ms.arr
                        .load_from_flat_tree_hybrid_fast::<NUM_CMP_LT, NO_NAN>(
                            nodes,
                            &mut ms.src_nodes,
                            &mut ms.cont_nodes,
                        )
                },
                // SAFETY: Same contract.
                _ => unsafe {
                    ms.arr
                        .load_from_flat_tree_hybrid_fast::<NUM_CMP_MIXED, NO_NAN>(
                            nodes,
                            &mut ms.src_nodes,
                            &mut ms.cont_nodes,
                        )
                },
            };
            eval_loaded_hybrid_scalar_mode(
                &ms.arr,
                &ms.cont_nodes,
                cont_mask,
                any_dr && !NO_NAN,
                NO_NAN,
                cmp_mode,
                tree.n_features(),
                nodes,
                data,
                n_cols,
                row_start,
                tile_out,
                &mut ms.tile_vals,
                &mut ms.tail_rows,
                &mut ms.tail_nodes,
            );
        } else {
            // SAFETY: Caller verified row/feature bounds and `NO_NAN` accuracy.
            unsafe {
                eval_pointer_tree_tile_scalar_auto_mode::<NO_NAN, _>(
                    tree, &rm_src, row_start, tile_out,
                );
            }
        }
    }
    if !raw_margin {
        apply_post_transform_scalar(post_transform, tile_out);
    }
}

#[allow(unsafe_code, clippy::too_many_arguments)]
pub(super) fn eval_micro_batch_scalar(
    trees: &[FlatTree],
    base_score: f64,
    post_transform: PostTransform,
    raw_margin: bool,
    data: &[f32],
    n_cols: usize,
    row_start: usize,
    tile_out: &mut [f64],
    ms: &mut MicroBatchAvx512Scratch,
) {
    assert!(
        is_avx512_available(),
        "AVX-512 micro-batch invoked without CPU support"
    );
    let tile_rows = tile_out.len();
    if tile_rows == 0 {
        return;
    }
    assert!(n_cols <= AVX512_MAX_GATHER_COLS);
    assert!(
        row_start
            .checked_add(tile_rows)
            .and_then(|end| end.checked_mul(n_cols))
            .is_some_and(|n| n <= data.len()),
        "validated AVX-512 micro-batch row bounds violated"
    );
    for tree in trees {
        if tree.max_depth() > 0 {
            assert!(
                tree.n_features() <= n_cols,
                "validated AVX-512 micro-batch feature bounds violated"
            );
        }
    }
    let tile_data = &data[row_start * n_cols..(row_start + tile_rows) * n_cols];
    // SAFETY: Runtime support for avx512f+avx512dq+avx512vl on x86_64 was verified via
    // is_avx512_available() prior to dispatch.
    let has_nan = unsafe { slice_has_nan_f32_impl(tile_data) };
    if !has_nan {
        // SAFETY: Preceding asserts verified AVX-512 support, bounds, and `has_nan == false`.
        unsafe {
            eval_micro_batch_scalar_impl::<true>(
                trees,
                base_score,
                post_transform,
                raw_margin,
                data,
                n_cols,
                row_start,
                tile_out,
                ms,
            );
        }
    } else {
        // SAFETY: Preceding asserts verified AVX-512 support and all row/feature bounds.
        unsafe {
            eval_micro_batch_scalar_impl::<false>(
                trees,
                base_score,
                post_transform,
                raw_margin,
                data,
                n_cols,
                row_start,
                tile_out,
                ms,
            );
        }
    }
}

// ============================================================================
// 2D L1d-Batched FlatTree AVX-512 Tile Evaluators
// ============================================================================

/// Evaluates one scalar (`num_outputs == 1`) pure-numerical [`FlatTree`] tile on `RowMajor<f32>`
/// via 2D L1d-batched AVX-512 `16x f32` kernels.
#[allow(unsafe_code, clippy::too_many_arguments)]
pub(super) fn eval_tile_scalar_avx512(
    trees: &[FlatTree],
    base_score: f64,
    post_transform: PostTransform,
    raw_margin: bool,
    data: &[f32],
    n_cols: usize,
    row_start: usize,
    tile_out: &mut [f64],
    scratch: &mut ArrayTreeScratch,
) {
    assert!(is_avx512_available());
    assert!(n_cols <= AVX512_MAX_GATHER_COLS);
    let tile_rows = tile_out.len();
    if tile_rows == 0 {
        return;
    }
    tile_out.fill(base_score);
    assert!(
        row_start
            .checked_add(tile_rows)
            .and_then(|end| end.checked_mul(n_cols))
            .is_some_and(|n| n <= data.len()),
        "validated AVX-512 scalar tile row bounds violated"
    );

    let sub_tile = avx2_f32_l1d_sub_tile(n_cols, 1);
    let chunk_has_nan =
        slice_has_nan_f32(&data[row_start * n_cols..(row_start + tile_rows) * n_cols]);

    let mut batch_trees = [const { FlatArrayTreeF32::empty() }; AVX2_F32_TREE_BATCH];
    let mut batch_cont = [[0u32; ARRAY_TREE_MAX_LEAVES]; AVX2_F32_TREE_BATCH];
    let mut batch_meta = [Avx2BatchTreeMeta::EMPTY; AVX2_F32_TREE_BATCH];
    let mut t_idx = 0usize;
    while t_idx < trees.len() {
        if trees[t_idx].max_depth() >= 1 {
            let mut batch_len = 0usize;
            let mut batch_bytes = 0usize;
            while batch_len < AVX2_F32_TREE_BATCH && t_idx + batch_len < trees.len() {
                let tree_idx = t_idx + batch_len;
                let tree = &trees[tree_idx];
                let d = tree.max_depth();
                if d == 0 {
                    break;
                }
                let next_bytes =
                    tree_batch_active_bytes(tree, core::mem::size_of::<FlatArrayTreeF32>(), 0);
                if batch_len > 0
                    && batch_bytes.saturating_add(next_bytes) > L1D_TREE_BATCH_BUDGET_BYTES
                {
                    break;
                }
                assert!(
                    tree.n_features() <= n_cols,
                    "validated AVX-512 scalar tile feature bounds violated"
                );
                if d <= ARRAY_TREE_MAX_DEPTH as u32 {
                    let any_dr = if !chunk_has_nan {
                        match tree_num_cmp_mode(tree) {
                            // SAFETY: `tree` is validated fast-numerical with `1 <= d <= 6`.
                            NUM_CMP_LE => unsafe {
                                batch_trees[batch_len].load_from_flat_tree_fast::<NUM_CMP_LE, true>(
                                    tree.nodes(),
                                    d as usize,
                                    &mut scratch.src_nodes,
                                )
                            },
                            // SAFETY: Same contract.
                            NUM_CMP_LT => unsafe {
                                batch_trees[batch_len].load_from_flat_tree_fast::<NUM_CMP_LT, true>(
                                    tree.nodes(),
                                    d as usize,
                                    &mut scratch.src_nodes,
                                )
                            },
                            // SAFETY: Same contract.
                            _ => unsafe {
                                batch_trees[batch_len]
                                    .load_from_flat_tree_fast::<NUM_CMP_MIXED, true>(
                                        tree.nodes(),
                                        d as usize,
                                        &mut scratch.src_nodes,
                                    )
                            },
                        }
                    } else {
                        batch_trees[batch_len].load_from_flat_tree(
                            tree.nodes(),
                            d as usize,
                            &mut scratch.src_nodes,
                        )
                    };
                    batch_meta[batch_len] = Avx2BatchTreeMeta {
                        tree_idx,
                        depth_tag: d as u8,
                        any_default_right: any_dr && chunk_has_nan,
                        tail_cmp_mode: 0,
                        cont_mask: 0,
                    };
                } else {
                    let cmp_mode = tree_num_cmp_mode(tree);
                    let (cont_mask, any_dr) = if !chunk_has_nan {
                        match cmp_mode {
                            // SAFETY: `tree` is validated fast-numerical with `d > 6`.
                            NUM_CMP_LE => unsafe {
                                batch_trees[batch_len]
                                    .load_from_flat_tree_hybrid_fast::<NUM_CMP_LE, true>(
                                        tree.nodes(),
                                        &mut scratch.src_nodes,
                                        &mut batch_cont[batch_len],
                                    )
                            },
                            // SAFETY: Same contract.
                            NUM_CMP_LT => unsafe {
                                batch_trees[batch_len]
                                    .load_from_flat_tree_hybrid_fast::<NUM_CMP_LT, true>(
                                        tree.nodes(),
                                        &mut scratch.src_nodes,
                                        &mut batch_cont[batch_len],
                                    )
                            },
                            // SAFETY: Same contract.
                            _ => unsafe {
                                batch_trees[batch_len]
                                    .load_from_flat_tree_hybrid_fast::<NUM_CMP_MIXED, true>(
                                        tree.nodes(),
                                        &mut scratch.src_nodes,
                                        &mut batch_cont[batch_len],
                                    )
                            },
                        }
                    } else {
                        let (cm, adr) = batch_trees[batch_len]
                            .load_from_flat_tree_hybrid(tree.nodes(), &mut scratch.src_nodes);
                        batch_cont[batch_len].copy_from_slice(
                            &scratch.src_nodes
                                [ARRAY_TREE_INTERNAL_SLOTS..ARRAY_TREE_MAX_HEAP_NODES],
                        );
                        (cm, adr)
                    };
                    batch_meta[batch_len] = Avx2BatchTreeMeta {
                        tree_idx,
                        depth_tag: (ARRAY_TREE_MAX_DEPTH + 1) as u8,
                        any_default_right: any_dr && chunk_has_nan,
                        tail_cmp_mode: cmp_mode,
                        cont_mask,
                    };
                }
                batch_bytes = batch_bytes.saturating_add(next_bytes);
                batch_len += 1;
            }

            if batch_len == 1 {
                let meta = batch_meta[0];
                if (meta.depth_tag as usize) <= ARRAY_TREE_MAX_DEPTH {
                    eval_loaded_scalar(
                        &batch_trees[0],
                        meta.depth_tag as usize,
                        meta.any_default_right,
                        data,
                        n_cols,
                        row_start,
                        tile_out,
                    );
                } else {
                    let tree = &trees[meta.tree_idx];
                    eval_loaded_hybrid_scalar_mode(
                        &batch_trees[0],
                        &batch_cont[0],
                        meta.cont_mask,
                        meta.any_default_right,
                        !chunk_has_nan,
                        meta.tail_cmp_mode,
                        tree.n_features(),
                        tree.nodes(),
                        data,
                        n_cols,
                        row_start,
                        tile_out,
                        &mut scratch.tile_vals,
                        &mut scratch.tail_rows,
                        &mut scratch.tail_nodes,
                    );
                }
            } else if tile_rows <= sub_tile {
                for b in 0..batch_len {
                    let meta = batch_meta[b];
                    if (meta.depth_tag as usize) <= ARRAY_TREE_MAX_DEPTH {
                        eval_loaded_scalar(
                            &batch_trees[b],
                            meta.depth_tag as usize,
                            meta.any_default_right,
                            data,
                            n_cols,
                            row_start,
                            tile_out,
                        );
                    } else {
                        let tree = &trees[meta.tree_idx];
                        eval_loaded_hybrid_scalar_mode(
                            &batch_trees[b],
                            &batch_cont[b],
                            meta.cont_mask,
                            meta.any_default_right,
                            !chunk_has_nan,
                            meta.tail_cmp_mode,
                            tree.n_features(),
                            tree.nodes(),
                            data,
                            n_cols,
                            row_start,
                            tile_out,
                            &mut scratch.tile_vals,
                            &mut scratch.tail_rows,
                            &mut scratch.tail_nodes,
                        );
                    }
                }
            } else {
                let mut sub_off = 0usize;
                while sub_off < tile_rows {
                    let sub_len = (tile_rows - sub_off).min(sub_tile);
                    let sub_out = &mut tile_out[sub_off..sub_off + sub_len];
                    for b in 0..batch_len {
                        let meta = batch_meta[b];
                        if (meta.depth_tag as usize) <= ARRAY_TREE_MAX_DEPTH {
                            eval_loaded_scalar(
                                &batch_trees[b],
                                meta.depth_tag as usize,
                                meta.any_default_right,
                                data,
                                n_cols,
                                row_start + sub_off,
                                sub_out,
                            );
                        } else {
                            let tree = &trees[meta.tree_idx];
                            eval_loaded_hybrid_scalar_mode(
                                &batch_trees[b],
                                &batch_cont[b],
                                meta.cont_mask,
                                meta.any_default_right,
                                !chunk_has_nan,
                                meta.tail_cmp_mode,
                                tree.n_features(),
                                tree.nodes(),
                                data,
                                n_cols,
                                row_start + sub_off,
                                sub_out,
                                &mut scratch.tile_vals,
                                &mut scratch.tail_rows,
                                &mut scratch.tail_nodes,
                            );
                        }
                    }
                    sub_off += sub_len;
                }
            }
            t_idx += batch_len;
        } else {
            let leaf_val = trees[t_idx].nodes()[0].threshold_or_value;
            for acc in tile_out.iter_mut() {
                *acc += leaf_val;
            }
            t_idx += 1;
        }
    }
    if !raw_margin {
        apply_post_transform_scalar(post_transform, tile_out);
    }
}

#[allow(unsafe_code, clippy::too_many_arguments)]
pub(super) fn eval_tile_multi_avx512(
    trees: &[FlatTree],
    base_scores: &[f64],
    post_transform: PostTransform,
    raw_margin: bool,
    data: &[f32],
    n_cols: usize,
    row_start: usize,
    tile_out: &mut [f64],
    scratch: &mut ArrayTreeScratch,
) {
    assert!(is_avx512_available());
    assert!(n_cols <= AVX512_MAX_GATHER_COLS);
    let num_outputs = base_scores.len();
    let tile_rows = tile_out.len() / num_outputs;
    if tile_rows == 0 {
        return;
    }
    for row_slice in tile_out.chunks_exact_mut(num_outputs) {
        row_slice.copy_from_slice(base_scores);
    }
    assert!(
        row_start
            .checked_add(tile_rows)
            .and_then(|end| end.checked_mul(n_cols))
            .is_some_and(|n| n <= data.len()),
        "validated AVX-512 multi tile row bounds violated"
    );

    let sub_tile = avx2_f32_l1d_sub_tile(n_cols, num_outputs);
    let chunk_has_nan =
        slice_has_nan_f32(&data[row_start * n_cols..(row_start + tile_rows) * n_cols]);
    let mut batch_trees = [const { FlatArrayTreeF32::empty() }; AVX2_F32_TREE_BATCH];
    let mut batch_cont = [[0u32; ARRAY_TREE_MAX_LEAVES]; AVX2_F32_TREE_BATCH];
    let mut batch_meta = [Avx2BatchTreeMeta::EMPTY; AVX2_F32_TREE_BATCH];
    let mut t_idx = 0usize;
    while t_idx < trees.len() {
        if trees[t_idx].max_depth() >= 1 {
            let mut batch_len = 0usize;
            let mut batch_bytes = 0usize;
            while batch_len < AVX2_F32_TREE_BATCH && t_idx + batch_len < trees.len() {
                let tree_idx = t_idx + batch_len;
                let tree = &trees[tree_idx];
                let d = tree.max_depth();
                if d == 0 {
                    break;
                }
                let next_bytes =
                    tree_batch_active_bytes(tree, core::mem::size_of::<FlatArrayTreeF32>(), 0);
                if batch_len > 0
                    && batch_bytes.saturating_add(next_bytes) > L1D_TREE_BATCH_BUDGET_BYTES
                {
                    break;
                }
                assert!(
                    tree.n_features() <= n_cols,
                    "validated AVX-512 multi tile feature bounds violated"
                );
                if d <= ARRAY_TREE_MAX_DEPTH as u32 {
                    let any_dr = if !chunk_has_nan {
                        match tree_num_cmp_mode(tree) {
                            // SAFETY: Validated fast-numerical tree with `1 <= d <= 6`.
                            NUM_CMP_LE => unsafe {
                                batch_trees[batch_len].load_from_flat_tree_fast::<NUM_CMP_LE, true>(
                                    tree.nodes(),
                                    d as usize,
                                    &mut scratch.src_nodes,
                                )
                            },
                            // SAFETY: Same contract.
                            NUM_CMP_LT => unsafe {
                                batch_trees[batch_len].load_from_flat_tree_fast::<NUM_CMP_LT, true>(
                                    tree.nodes(),
                                    d as usize,
                                    &mut scratch.src_nodes,
                                )
                            },
                            // SAFETY: Same contract.
                            _ => unsafe {
                                batch_trees[batch_len]
                                    .load_from_flat_tree_fast::<NUM_CMP_MIXED, true>(
                                        tree.nodes(),
                                        d as usize,
                                        &mut scratch.src_nodes,
                                    )
                            },
                        }
                    } else {
                        batch_trees[batch_len].load_from_flat_tree(
                            tree.nodes(),
                            d as usize,
                            &mut scratch.src_nodes,
                        )
                    };
                    batch_meta[batch_len] = Avx2BatchTreeMeta {
                        tree_idx,
                        depth_tag: d as u8,
                        any_default_right: any_dr && chunk_has_nan,
                        tail_cmp_mode: 0,
                        cont_mask: 0,
                    };
                } else {
                    let (cont_mask, any_dr) = batch_trees[batch_len]
                        .load_from_flat_tree_hybrid(tree.nodes(), &mut scratch.src_nodes);
                    batch_cont[batch_len].copy_from_slice(
                        &scratch.src_nodes[ARRAY_TREE_INTERNAL_SLOTS..ARRAY_TREE_MAX_HEAP_NODES],
                    );
                    batch_meta[batch_len] = Avx2BatchTreeMeta {
                        tree_idx,
                        depth_tag: (ARRAY_TREE_MAX_DEPTH + 1) as u8,
                        any_default_right: any_dr && chunk_has_nan,
                        tail_cmp_mode: tree_num_cmp_mode(tree),
                        cont_mask,
                    };
                }
                batch_bytes = batch_bytes.saturating_add(next_bytes);
                batch_len += 1;
            }
            if batch_len == 1 || tile_rows <= sub_tile {
                for b in 0..batch_len {
                    let meta = batch_meta[b];
                    let out_idx = meta.tree_idx % num_outputs;
                    if (meta.depth_tag as usize) <= ARRAY_TREE_MAX_DEPTH {
                        eval_loaded_multi(
                            &batch_trees[b],
                            meta.depth_tag as usize,
                            meta.any_default_right,
                            data,
                            n_cols,
                            row_start,
                            tile_out,
                            num_outputs,
                            out_idx,
                        );
                    } else {
                        eval_loaded_hybrid_multi(
                            &batch_trees[b],
                            &batch_cont[b],
                            meta.cont_mask,
                            meta.any_default_right,
                            meta.tail_cmp_mode,
                            trees[meta.tree_idx].nodes(),
                            data,
                            n_cols,
                            row_start,
                            tile_out,
                            num_outputs,
                            out_idx,
                            &mut scratch.tile_vals,
                            &mut scratch.tail_rows,
                            &mut scratch.tail_nodes,
                        );
                    }
                }
            } else {
                let mut sub_off = 0usize;
                while sub_off < tile_rows {
                    let sub_len = (tile_rows - sub_off).min(sub_tile);
                    let sub_out =
                        &mut tile_out[sub_off * num_outputs..(sub_off + sub_len) * num_outputs];
                    for b in 0..batch_len {
                        let meta = batch_meta[b];
                        let out_idx = meta.tree_idx % num_outputs;
                        if (meta.depth_tag as usize) <= ARRAY_TREE_MAX_DEPTH {
                            eval_loaded_multi(
                                &batch_trees[b],
                                meta.depth_tag as usize,
                                meta.any_default_right,
                                data,
                                n_cols,
                                row_start + sub_off,
                                sub_out,
                                num_outputs,
                                out_idx,
                            );
                        } else {
                            eval_loaded_hybrid_multi(
                                &batch_trees[b],
                                &batch_cont[b],
                                meta.cont_mask,
                                meta.any_default_right,
                                meta.tail_cmp_mode,
                                trees[meta.tree_idx].nodes(),
                                data,
                                n_cols,
                                row_start + sub_off,
                                sub_out,
                                num_outputs,
                                out_idx,
                                &mut scratch.tile_vals,
                                &mut scratch.tail_rows,
                                &mut scratch.tail_nodes,
                            );
                        }
                    }
                    sub_off += sub_len;
                }
            }
            t_idx += batch_len;
        } else {
            let out_idx = t_idx % num_outputs;
            let leaf_val = trees[t_idx].nodes()[0].threshold_or_value;
            for row_out in tile_out.chunks_exact_mut(num_outputs) {
                row_out[out_idx] += leaf_val;
            }
            t_idx += 1;
        }
    }
    if !raw_margin {
        for row_slice in tile_out.chunks_exact_mut(num_outputs) {
            apply_post_transform_row(post_transform, row_slice);
        }
    }
}

#[allow(clippy::too_many_arguments)]
pub(super) fn eval_tile_shared_avx512(
    trees: &[FlatTree],
    n_logical_trees: usize,
    leaf_vectors: &[f64],
    tree_vector_offsets: &[usize],
    base_scores: &[f64],
    post_transform: PostTransform,
    raw_margin: bool,
    data: &[f32],
    n_cols: usize,
    row_start: usize,
    tile_out: &mut [f64],
    scratch: &mut ArrayTreeScratch,
) {
    assert!(is_avx512_available());
    assert!(n_cols <= AVX512_MAX_GATHER_COLS);
    let num_outputs = base_scores.len();
    let tile_rows = tile_out.len() / num_outputs;
    if tile_rows == 0 {
        return;
    }
    for row_slice in tile_out.chunks_exact_mut(num_outputs) {
        row_slice.copy_from_slice(base_scores);
    }
    assert!(
        row_start
            .checked_add(tile_rows)
            .and_then(|end| end.checked_mul(n_cols))
            .is_some_and(|n| n <= data.len()),
        "validated AVX-512 shared tile row bounds violated"
    );

    let sub_tile = avx2_f32_l1d_sub_tile(n_cols, num_outputs);
    let mut batch_trees = [const { FlatArrayTreeF32::empty() }; AVX2_F32_TREE_BATCH];
    let mut batch_cont = [[0u32; ARRAY_TREE_MAX_LEAVES]; AVX2_F32_TREE_BATCH];
    let mut batch_lids = [[0u32; ARRAY_TREE_MAX_LEAVES]; AVX2_F32_TREE_BATCH];
    let mut batch_meta = [Avx2BatchTreeMeta::EMPTY; AVX2_F32_TREE_BATCH];
    let mut t_idx = 0usize;
    while t_idx < n_logical_trees {
        let lead_tree = &trees[t_idx * num_outputs];
        if lead_tree.max_depth() >= 1 {
            let mut batch_len = 0usize;
            let mut batch_bytes = 0usize;
            while batch_len < AVX2_F32_TREE_BATCH && t_idx + batch_len < n_logical_trees {
                let logical_t = t_idx + batch_len;
                let tree = &trees[logical_t * num_outputs];
                let d = tree.max_depth();
                if d == 0 {
                    break;
                }
                let prob_bytes = (tree.num_leaves() as usize)
                    .saturating_mul(num_outputs)
                    .saturating_mul(core::mem::size_of::<f64>());
                let next_bytes = tree_batch_active_bytes(
                    tree,
                    core::mem::size_of::<FlatArrayTreeF32>(),
                    prob_bytes,
                );
                if batch_len > 0
                    && batch_bytes.saturating_add(next_bytes) > L1D_TREE_BATCH_BUDGET_BYTES
                {
                    break;
                }
                assert!(
                    tree.n_features() <= n_cols,
                    "validated AVX-512 shared tile feature bounds violated"
                );
                if d <= ARRAY_TREE_MAX_DEPTH as u32 {
                    let any_dr = batch_trees[batch_len].load_from_flat_tree(
                        tree.nodes(),
                        d as usize,
                        &mut scratch.src_nodes,
                    );
                    populate_slot_leaf_ids_complete(
                        tree.nodes(),
                        d as usize,
                        &scratch.src_nodes,
                        &mut batch_lids[batch_len],
                    );
                    batch_meta[batch_len] = Avx2BatchTreeMeta {
                        tree_idx: logical_t,
                        depth_tag: d as u8,
                        any_default_right: any_dr,
                        tail_cmp_mode: 0,
                        cont_mask: 0,
                    };
                } else {
                    let (cont_mask, any_dr) = batch_trees[batch_len]
                        .load_from_flat_tree_hybrid(tree.nodes(), &mut scratch.src_nodes);
                    batch_cont[batch_len].copy_from_slice(
                        &scratch.src_nodes[ARRAY_TREE_INTERNAL_SLOTS..ARRAY_TREE_MAX_HEAP_NODES],
                    );
                    populate_slot_leaf_ids_hybrid(
                        tree.nodes(),
                        cont_mask,
                        &batch_cont[batch_len],
                        &mut batch_lids[batch_len],
                    );
                    batch_meta[batch_len] = Avx2BatchTreeMeta {
                        tree_idx: logical_t,
                        depth_tag: (ARRAY_TREE_MAX_DEPTH + 1) as u8,
                        any_default_right: any_dr,
                        tail_cmp_mode: tree_num_cmp_mode(tree),
                        cont_mask,
                    };
                }
                batch_bytes = batch_bytes.saturating_add(next_bytes);
                batch_len += 1;
            }
            let get_probs = |logical_t: usize, tree: &FlatTree| {
                let len = (tree.num_leaves() as usize) * num_outputs;
                let off = tree_vector_offsets[logical_t];
                &leaf_vectors[off..off + len]
            };
            if batch_len == 1 || tile_rows <= sub_tile {
                for b in 0..batch_len {
                    let meta = batch_meta[b];
                    let tree = &trees[meta.tree_idx * num_outputs];
                    let tree_probs = get_probs(meta.tree_idx, tree);
                    if (meta.depth_tag as usize) <= ARRAY_TREE_MAX_DEPTH {
                        eval_loaded_shared(
                            &batch_trees[b],
                            &batch_lids[b],
                            meta.depth_tag as usize,
                            meta.any_default_right,
                            tree_probs,
                            data,
                            n_cols,
                            row_start,
                            tile_out,
                            num_outputs,
                        );
                    } else {
                        eval_loaded_hybrid_shared(
                            &batch_trees[b],
                            &batch_cont[b],
                            &batch_lids[b],
                            meta.cont_mask,
                            meta.any_default_right,
                            meta.tail_cmp_mode,
                            tree.nodes(),
                            tree_probs,
                            data,
                            n_cols,
                            row_start,
                            tile_out,
                            num_outputs,
                            &mut scratch.tile_lids,
                            &mut scratch.tail_rows,
                            &mut scratch.tail_nodes,
                        );
                    }
                }
            } else {
                let mut sub_off = 0usize;
                while sub_off < tile_rows {
                    let sub_len = (tile_rows - sub_off).min(sub_tile);
                    let sub_out =
                        &mut tile_out[sub_off * num_outputs..(sub_off + sub_len) * num_outputs];
                    for b in 0..batch_len {
                        let meta = batch_meta[b];
                        let tree = &trees[meta.tree_idx * num_outputs];
                        let tree_probs = get_probs(meta.tree_idx, tree);
                        if (meta.depth_tag as usize) <= ARRAY_TREE_MAX_DEPTH {
                            eval_loaded_shared(
                                &batch_trees[b],
                                &batch_lids[b],
                                meta.depth_tag as usize,
                                meta.any_default_right,
                                tree_probs,
                                data,
                                n_cols,
                                row_start + sub_off,
                                sub_out,
                                num_outputs,
                            );
                        } else {
                            eval_loaded_hybrid_shared(
                                &batch_trees[b],
                                &batch_cont[b],
                                &batch_lids[b],
                                meta.cont_mask,
                                meta.any_default_right,
                                meta.tail_cmp_mode,
                                tree.nodes(),
                                tree_probs,
                                data,
                                n_cols,
                                row_start + sub_off,
                                sub_out,
                                num_outputs,
                                &mut scratch.tile_lids,
                                &mut scratch.tail_rows,
                                &mut scratch.tail_nodes,
                            );
                        }
                    }
                    sub_off += sub_len;
                }
            }
            t_idx += batch_len;
        } else {
            let lid = lead_tree.nodes()[0].right_child_or_leaf_id;
            let len = (lead_tree.num_leaves() as usize) * num_outputs;
            let off = tree_vector_offsets[t_idx];
            let tree_probs = &leaf_vectors[off..off + len];
            for row_out in tile_out.chunks_exact_mut(num_outputs) {
                acc_shared_probs_1(row_out, lid, tree_probs, num_outputs);
            }
            t_idx += 1;
        }
    }
    if !raw_margin {
        for row_slice in tile_out.chunks_exact_mut(num_outputs) {
            apply_post_transform_row(post_transform, row_slice);
        }
    }
}

#[allow(clippy::too_many_arguments)]
pub(super) fn eval_tile_vector_flat_avx512(
    trees: &[FlatTree],
    base_scores: &[f64],
    post_transform: PostTransform,
    raw_margin: bool,
    data: &[f32],
    n_cols: usize,
    row_start: usize,
    tile_out: &mut [f64],
    scratch: &mut ArrayTreeScratch,
) {
    assert!(is_avx512_available());
    assert!(n_cols <= AVX512_MAX_GATHER_COLS);
    let num_outputs = base_scores.len();
    let tile_rows = tile_out.len() / num_outputs;
    if tile_rows == 0 {
        return;
    }
    for row_slice in tile_out.chunks_exact_mut(num_outputs) {
        row_slice.copy_from_slice(base_scores);
    }
    assert!(
        row_start
            .checked_add(tile_rows)
            .and_then(|end| end.checked_mul(n_cols))
            .is_some_and(|n| n <= data.len()),
        "validated AVX-512 vector-flat tile row bounds violated"
    );

    let sub_tile = avx2_f32_l1d_sub_tile(n_cols, num_outputs);
    let mut batch_trees = [const { FlatArrayTreeF32::empty() }; AVX2_F32_TREE_BATCH];
    let mut batch_cont = [[0u32; ARRAY_TREE_MAX_LEAVES]; AVX2_F32_TREE_BATCH];
    let mut batch_lids = [[0u32; ARRAY_TREE_MAX_LEAVES]; AVX2_F32_TREE_BATCH];
    let mut batch_meta = [Avx2BatchTreeMeta::EMPTY; AVX2_F32_TREE_BATCH];
    let mut t_idx = 0usize;
    while t_idx < trees.len() {
        let lead_tree = &trees[t_idx];
        if lead_tree.max_depth() >= 1 {
            let mut batch_len = 0usize;
            let mut batch_bytes = 0usize;
            while batch_len < AVX2_F32_TREE_BATCH && t_idx + batch_len < trees.len() {
                let t = t_idx + batch_len;
                let tree = &trees[t];
                let d = tree.max_depth();
                if d == 0 {
                    break;
                }
                let prob_bytes = (tree.num_leaves() as usize)
                    .saturating_mul(num_outputs)
                    .saturating_mul(core::mem::size_of::<f64>());
                let next_bytes = tree_batch_active_bytes(
                    tree,
                    core::mem::size_of::<FlatArrayTreeF32>(),
                    prob_bytes,
                );
                if batch_len > 0
                    && batch_bytes.saturating_add(next_bytes) > L1D_TREE_BATCH_BUDGET_BYTES
                {
                    break;
                }
                assert!(
                    tree.n_features() <= n_cols,
                    "validated AVX-512 vector-flat tile feature bounds violated"
                );
                if d <= ARRAY_TREE_MAX_DEPTH as u32 {
                    let any_dr = batch_trees[batch_len].load_from_flat_tree(
                        tree.nodes(),
                        d as usize,
                        &mut scratch.src_nodes,
                    );
                    populate_slot_leaf_ids_complete(
                        tree.nodes(),
                        d as usize,
                        &scratch.src_nodes,
                        &mut batch_lids[batch_len],
                    );
                    batch_meta[batch_len] = Avx2BatchTreeMeta {
                        tree_idx: t,
                        depth_tag: d as u8,
                        any_default_right: any_dr,
                        tail_cmp_mode: 0,
                        cont_mask: 0,
                    };
                } else {
                    let (cont_mask, any_dr) = batch_trees[batch_len]
                        .load_from_flat_tree_hybrid(tree.nodes(), &mut scratch.src_nodes);
                    batch_cont[batch_len].copy_from_slice(
                        &scratch.src_nodes[ARRAY_TREE_INTERNAL_SLOTS..ARRAY_TREE_MAX_HEAP_NODES],
                    );
                    populate_slot_leaf_ids_hybrid(
                        tree.nodes(),
                        cont_mask,
                        &batch_cont[batch_len],
                        &mut batch_lids[batch_len],
                    );
                    batch_meta[batch_len] = Avx2BatchTreeMeta {
                        tree_idx: t,
                        depth_tag: (ARRAY_TREE_MAX_DEPTH + 1) as u8,
                        any_default_right: any_dr,
                        tail_cmp_mode: tree_num_cmp_mode(tree),
                        cont_mask,
                    };
                }
                batch_bytes = batch_bytes.saturating_add(next_bytes);
                batch_len += 1;
            }
            if batch_len == 1 || tile_rows <= sub_tile {
                for b in 0..batch_len {
                    let meta = batch_meta[b];
                    let tree = &trees[meta.tree_idx];
                    let tree_probs = tree
                        .leaf_values()
                        .expect("vector-leaf FlatTree must carry leaf_values slab");
                    if (meta.depth_tag as usize) <= ARRAY_TREE_MAX_DEPTH {
                        eval_loaded_shared(
                            &batch_trees[b],
                            &batch_lids[b],
                            meta.depth_tag as usize,
                            meta.any_default_right,
                            tree_probs,
                            data,
                            n_cols,
                            row_start,
                            tile_out,
                            num_outputs,
                        );
                    } else {
                        eval_loaded_hybrid_shared(
                            &batch_trees[b],
                            &batch_cont[b],
                            &batch_lids[b],
                            meta.cont_mask,
                            meta.any_default_right,
                            meta.tail_cmp_mode,
                            tree.nodes(),
                            tree_probs,
                            data,
                            n_cols,
                            row_start,
                            tile_out,
                            num_outputs,
                            &mut scratch.tile_lids,
                            &mut scratch.tail_rows,
                            &mut scratch.tail_nodes,
                        );
                    }
                }
            } else {
                let mut sub_off = 0usize;
                while sub_off < tile_rows {
                    let sub_len = (tile_rows - sub_off).min(sub_tile);
                    let sub_out =
                        &mut tile_out[sub_off * num_outputs..(sub_off + sub_len) * num_outputs];
                    for b in 0..batch_len {
                        let meta = batch_meta[b];
                        let tree = &trees[meta.tree_idx];
                        let tree_probs = tree
                            .leaf_values()
                            .expect("vector-leaf FlatTree must carry leaf_values slab");
                        if (meta.depth_tag as usize) <= ARRAY_TREE_MAX_DEPTH {
                            eval_loaded_shared(
                                &batch_trees[b],
                                &batch_lids[b],
                                meta.depth_tag as usize,
                                meta.any_default_right,
                                tree_probs,
                                data,
                                n_cols,
                                row_start + sub_off,
                                sub_out,
                                num_outputs,
                            );
                        } else {
                            eval_loaded_hybrid_shared(
                                &batch_trees[b],
                                &batch_cont[b],
                                &batch_lids[b],
                                meta.cont_mask,
                                meta.any_default_right,
                                meta.tail_cmp_mode,
                                tree.nodes(),
                                tree_probs,
                                data,
                                n_cols,
                                row_start + sub_off,
                                sub_out,
                                num_outputs,
                                &mut scratch.tile_lids,
                                &mut scratch.tail_rows,
                                &mut scratch.tail_nodes,
                            );
                        }
                    }
                    sub_off += sub_len;
                }
            }
            t_idx += batch_len;
        } else {
            let lid = lead_tree.nodes()[0].right_child_or_leaf_id;
            let tree_probs = lead_tree
                .leaf_values()
                .expect("vector-leaf FlatTree must carry leaf_values slab");
            for row_out in tile_out.chunks_exact_mut(num_outputs) {
                acc_shared_probs_1(row_out, lid, tree_probs, num_outputs);
            }
            t_idx += 1;
        }
    }
    if !raw_margin {
        for row_slice in tile_out.chunks_exact_mut(num_outputs) {
            apply_post_transform_row(post_transform, row_slice);
        }
    }
}

// ============================================================================
// ObliviousTree 16x f32 Kernels (RowMajorF32 8-Tree Batching + ColMajorF32)
// ============================================================================

#[inline]
#[target_feature(enable = "avx512f,avx512dq,avx512vl")]
fn cmp_oblivious_level_512<const MIXED_DEF: bool>(
    vals: __m512,
    thr: __m512,
    dr: bool,
) -> __mmask16 {
    if MIXED_DEF && dr {
        cmp_ps_mask_512::<_CMP_NLE_UQ>(vals, thr)
    } else {
        cmp_ps_mask_512::<_CMP_GT_OQ>(vals, thr)
    }
}

#[inline]
#[target_feature(enable = "avx512f,avx512dq,avx512vl")]
fn cmp_oblivious_level_256<const MIXED_DEF: bool>(vals: __m256, thr: __m256, dr: bool) -> __m256i {
    let mask = if MIXED_DEF && dr {
        _mm256_cmp_ps::<_CMP_NLE_UQ>(vals, thr)
    } else {
        _mm256_cmp_ps::<_CMP_GT_OQ>(vals, thr)
    };
    _mm256_castps_si256(mask)
}

#[inline]
#[target_feature(enable = "avx512f,avx512dq,avx512vl")]
#[allow(unsafe_code)]
unsafe fn eval_oblivious_rm_16<const D: usize, const MIXED_DEF: bool>(
    arr: &ObliviousTreeF32,
    base_lo: *const f32,
    base_hi: *const f32,
    row_offsets_8: __m256i,
) -> __m512i {
    let mut idx_lo = _mm256_setzero_si256();
    let mut idx_hi = _mm256_setzero_si256();
    let depth = if D > 0 { D } else { arr.depth };
    for lvl in 0..depth {
        let feat_v = _mm256_set1_epi32(arr.features[lvl] as i32);
        let offs = _mm256_add_epi32(row_offsets_8, feat_v);
        // SAFETY: Validated `feature < n_cols`, `8 * n_cols <= i32::MAX`, and `base_lo` covers 8 rows.
        let vals_lo = unsafe { gather_f32x8(offs, base_lo) };
        // SAFETY: Same contract for `base_hi` covering rows `8..16`.
        let vals_hi = unsafe { gather_f32x8(offs, base_hi) };
        let thr = _mm256_set1_ps(arr.thresholds[lvl]);
        let dr = arr.def_right[lvl];
        let gr_lo = cmp_oblivious_level_256::<MIXED_DEF>(vals_lo, thr, dr);
        let gr_hi = cmp_oblivious_level_256::<MIXED_DEF>(vals_hi, thr, dr);
        idx_lo = _mm256_sub_epi32(_mm256_slli_epi32::<1>(idx_lo), gr_lo);
        idx_hi = _mm256_sub_epi32(_mm256_slli_epi32::<1>(idx_hi), gr_hi);
    }
    combine_si256_to_si512(idx_lo, idx_hi)
}

/// Evaluates 8 consecutive `RowMajor<f32>` rows via unmasked 8-lane YMM gathers (zero ZMM
/// transition, zero masked gathers).
#[inline]
#[target_feature(enable = "avx512f,avx512dq,avx512vl")]
#[allow(unsafe_code)]
unsafe fn eval_oblivious_rm_8<const D: usize, const MIXED_DEF: bool>(
    arr: &ObliviousTreeF32,
    base: *const f32,
    row_offsets_8: __m256i,
) -> __m256i {
    let mut idx = _mm256_setzero_si256();
    let depth = if D > 0 { D } else { arr.depth };
    for lvl in 0..depth {
        let feat_v = _mm256_set1_epi32(arr.features[lvl] as i32);
        let offs = _mm256_add_epi32(row_offsets_8, feat_v);
        // SAFETY: Validated `feature < n_cols`, `8 * n_cols <= i32::MAX`, and `base` covers 8 rows.
        let vals = unsafe { gather_f32x8(offs, base) };
        let thr = _mm256_set1_ps(arr.thresholds[lvl]);
        let gr = cmp_oblivious_level_256::<MIXED_DEF>(vals, thr, arr.def_right[lvl]);
        idx = _mm256_sub_epi32(_mm256_slli_epi32::<1>(idx), gr);
    }
    idx
}

#[inline]
#[target_feature(enable = "avx512f,avx512dq,avx512vl")]
#[allow(unsafe_code)]
unsafe fn eval_oblivious_rm_tail_8<const D: usize, const MIXED_DEF: bool>(
    arr: &ObliviousTreeF32,
    base: *const f32,
    row_offsets_8: __m256i,
    k8: __mmask8,
) -> __m256i {
    let masked_offsets = _mm256_maskz_mov_epi32(k8, row_offsets_8);
    let mut idx = _mm256_setzero_si256();
    let depth = if D > 0 { D } else { arr.depth };
    for lvl in 0..depth {
        let feat_v = _mm256_set1_epi32(arr.features[lvl] as i32);
        let offs = _mm256_add_epi32(masked_offsets, feat_v);
        // SAFETY: `k8` enables strictly lanes `0..rem` within `base`'s live slice.
        let vals = unsafe { mask_gather_f32x8(k8, offs, base) };
        let thr = _mm256_set1_ps(arr.thresholds[lvl]);
        let gr = cmp_oblivious_level_256::<MIXED_DEF>(vals, thr, arr.def_right[lvl]);
        idx = _mm256_sub_epi32(_mm256_slli_epi32::<1>(idx), gr);
    }
    idx
}

#[inline]
#[target_feature(enable = "avx512f,avx512dq,avx512vl")]
#[allow(unsafe_code)]
unsafe fn eval_oblivious_rm_tail<const D: usize, const MIXED_DEF: bool>(
    arr: &ObliviousTreeF32,
    base: *const f32,
    n_cols: usize,
    row_offsets_8: __m256i,
    k_tail: __mmask16,
    rem: usize,
) -> __m512i {
    if rem >= 8 {
        // SAFETY: `rem >= 8` guarantees `base` covers at least `8 * n_cols` live `f32`s.
        let lo8 = unsafe { eval_oblivious_rm_8::<D, MIXED_DEF>(arr, base, row_offsets_8) };
        if rem > 8 {
            let k_hi = (k_tail >> 8) as __mmask8;
            // SAFETY: `rem > 8` guarantees `base.add(8 * n_cols)` lies inside the live slice.
            let base_hi = unsafe { base.add(8 * n_cols) };
            // SAFETY: `k_hi` enables strictly lanes `0..(rem - 8)` within `base_hi`.
            let hi8 = unsafe {
                eval_oblivious_rm_tail_8::<D, MIXED_DEF>(arr, base_hi, row_offsets_8, k_hi)
            };
            combine_si256_to_si512(lo8, hi8)
        } else {
            zext_si256_to_si512(lo8)
        }
    } else {
        let k_lo = (k_tail & 0xFF) as __mmask8;
        // SAFETY: `k_lo` enables strictly lanes `0..rem` within `base`.
        let lo8 =
            unsafe { eval_oblivious_rm_tail_8::<D, MIXED_DEF>(arr, base, row_offsets_8, k_lo) };
        zext_si256_to_si512(lo8)
    }
}

#[inline]
#[target_feature(enable = "avx512f,avx512dq,avx512vl")]
#[allow(unsafe_code)]
unsafe fn eval_oblivious_cm_8<const D: usize, const MIXED_DEF: bool>(
    arr: &ObliviousTreeF32,
    cols: &[&[f32]; MAX_OBLIVIOUS_DEPTH],
    lr: usize,
) -> __m256i {
    let mut idx = _mm256_setzero_si256();
    let depth = if D > 0 { D } else { arr.depth };
    for lvl in 0..depth {
        let col = cols[lvl];
        debug_assert!(lr + 8 <= col.len());
        // SAFETY: Caller guarantees `lr + 8 <= cols[lvl].len()`.
        let ptr = unsafe { col.as_ptr().add(lr) };
        let vals = loadu_f32x8(ptr);
        let thr = _mm256_set1_ps(arr.thresholds[lvl]);
        let gr = cmp_oblivious_level_256::<MIXED_DEF>(vals, thr, arr.def_right[lvl]);
        idx = _mm256_sub_epi32(_mm256_slli_epi32::<1>(idx), gr);
    }
    idx
}

#[inline]
#[target_feature(enable = "avx512f,avx512dq,avx512vl")]
#[allow(unsafe_code)]
unsafe fn eval_oblivious_cm_16<const D: usize, const MIXED_DEF: bool>(
    arr: &ObliviousTreeF32,
    cols: &[&[f32]; MAX_OBLIVIOUS_DEPTH],
    lr: usize,
) -> __m512i {
    let ones = _mm512_set1_epi32(1);
    let mut idx = _mm512_setzero_si512();
    let depth = if D > 0 { D } else { arr.depth };
    for lvl in 0..depth {
        let col = cols[lvl];
        debug_assert!(lr + 16 <= col.len());
        // SAFETY: Caller guarantees `lr + 16 <= cols[lvl].len()`.
        let ptr = unsafe { col.as_ptr().add(lr) };
        let vals = loadu_f32x16(ptr);
        let thr = _mm512_set1_ps(arr.thresholds[lvl]);
        let k_r = cmp_oblivious_level_512::<MIXED_DEF>(vals, thr, arr.def_right[lvl]);
        let idx2 = _mm512_slli_epi32::<1>(idx);
        idx = _mm512_mask_add_epi32(idx2, k_r, idx2, ones);
    }
    idx
}

#[inline]
#[target_feature(enable = "avx512f,avx512dq,avx512vl")]
#[allow(unsafe_code)]
unsafe fn eval_oblivious_cm_tail<const D: usize, const MIXED_DEF: bool>(
    arr: &ObliviousTreeF32,
    cols: &[&[f32]; MAX_OBLIVIOUS_DEPTH],
    lr: usize,
    k_tail: __mmask16,
) -> __m512i {
    let ones = _mm512_set1_epi32(1);
    let mut idx = _mm512_setzero_si512();
    let depth = if D > 0 { D } else { arr.depth };
    for lvl in 0..depth {
        let col = cols[lvl];
        // SAFETY: Caller guarantees `lr < cols[lvl].len()` and `k_tail` enables strictly `0..rem`.
        let ptr = unsafe { col.as_ptr().add(lr) };
        // SAFETY: `k_tail` enables strictly lanes `0..rem <= cols[lvl].len() - lr`.
        let vals = unsafe { maskz_loadu_f32x16(k_tail, ptr) };
        let thr = _mm512_set1_ps(arr.thresholds[lvl]);
        let k_r = cmp_oblivious_level_512::<MIXED_DEF>(vals, thr, arr.def_right[lvl]);
        let idx2 = _mm512_slli_epi32::<1>(idx);
        idx = _mm512_mask_add_epi32(idx2, k_r, idx2, ones);
    }
    idx
}

#[target_feature(enable = "avx512f,avx512dq,avx512vl")]
#[inline(never)]
#[allow(unsafe_code)]
unsafe fn eval_oblivious_rm_scalar_impl<const D: usize, const MIXED_DEF: bool>(
    arr: &ObliviousTreeF32,
    leaf_values: &[f64],
    data: &[f32],
    n_cols: usize,
    row_start: usize,
    tile_out: &mut [f64],
) {
    let tile_rows = tile_out.len();
    let tile_data = &data[row_start * n_cols..(row_start + tile_rows) * n_cols];
    let tile_ptr = tile_data.as_ptr();
    let leaf_ptr = leaf_values.as_ptr();
    let row_offsets_8 = row_offsets_8(n_cols);
    let stride8 = 8 * n_cols;

    let mut lr = 0usize;
    let mut row_off = 0usize;
    while lr + 16 <= tile_rows {
        // SAFETY: `row_off + 16 * n_cols <= tile_data.len()`.
        let base_lo = unsafe { tile_ptr.add(row_off) };
        // SAFETY: `row_off + 16 * n_cols <= tile_data.len()`.
        let base_hi = unsafe { tile_ptr.add(row_off + stride8) };
        // SAFETY: Caller verified `16 * n_cols <= i32::MAX` and `arr.features < n_cols`.
        let idx =
            unsafe { eval_oblivious_rm_16::<D, MIXED_DEF>(arr, base_lo, base_hi, row_offsets_8) };
        // SAFETY: Every lane is in `0..(1 << arr.depth) <= leaf_values.len()`.
        unsafe {
            acc_leaves_16(
                leaf_ptr,
                idx,
                (&mut tile_out[lr..lr + 16]).try_into().unwrap(),
            );
        }
        lr += 16;
        row_off += 16 * n_cols;
    }
    if lr + 8 <= tile_rows {
        // SAFETY: `row_off + 8 * n_cols <= tile_data.len()`.
        let base = unsafe { tile_ptr.add(row_off) };
        // SAFETY: Caller verified `8 * n_cols <= i32::MAX` and `arr.features < n_cols`.
        let idx8 = unsafe { eval_oblivious_rm_8::<D, MIXED_DEF>(arr, base, row_offsets_8) };
        // SAFETY: Every lane is in `0..(1 << arr.depth) <= leaf_values.len()`.
        unsafe {
            acc_leaves_8(
                leaf_ptr,
                idx8,
                (&mut tile_out[lr..lr + 8]).try_into().unwrap(),
            )
        };
        lr += 8;
        row_off += stride8;
    }
    let rem = tile_rows - lr;
    if rem > 0 {
        let k8: __mmask8 = ((1u16 << rem) - 1) as __mmask8;
        // SAFETY: `row_off + rem * n_cols <= tile_data.len()`.
        let base = unsafe { tile_ptr.add(row_off) };
        // SAFETY: `k8` enables strictly lanes `0..rem`.
        let idx8 =
            unsafe { eval_oblivious_rm_tail_8::<D, MIXED_DEF>(arr, base, row_offsets_8, k8) };
        // SAFETY: Lanes `0..rem` index valid leaf slots and `tile_out[lr..]` has length `rem`.
        unsafe { acc_leaves_tail_lt8(leaf_ptr, idx8, rem, &mut tile_out[lr..]) };
    }
}

#[target_feature(enable = "avx512f,avx512dq,avx512vl")]
#[inline(never)]
#[allow(unsafe_code)]
unsafe fn eval_oblivious_rm_vector_impl<const D: usize, const MIXED_DEF: bool>(
    arr: &ObliviousTreeF32,
    leaf_values: &[f64],
    data: &[f32],
    n_cols: usize,
    row_start: usize,
    tile_out: &mut [f64],
    num_outputs: usize,
) {
    let tile_rows = tile_out.len() / num_outputs;
    let tile_data = &data[row_start * n_cols..(row_start + tile_rows) * n_cols];
    let tile_ptr = tile_data.as_ptr();
    let row_offsets_8 = row_offsets_8(n_cols);
    let stride8 = 8 * n_cols;
    let mut lids = [0u32; 16];

    let mut lr = 0usize;
    let mut row_off = 0usize;
    while lr + 16 <= tile_rows {
        // SAFETY: `row_off + 16 * n_cols <= tile_data.len()`.
        let base_lo = unsafe { tile_ptr.add(row_off) };
        // SAFETY: `row_off + 16 * n_cols <= tile_data.len()`.
        let base_hi = unsafe { tile_ptr.add(row_off + stride8) };
        // SAFETY: Caller verified `16 * n_cols <= i32::MAX` and `arr.features < n_cols`.
        let idx =
            unsafe { eval_oblivious_rm_16::<D, MIXED_DEF>(arr, base_lo, base_hi, row_offsets_8) };
        storeu_u32x16(&mut lids, idx);
        acc_vector_leaf_rows_avx512(
            &mut tile_out[lr * num_outputs..(lr + 16) * num_outputs],
            &lids,
            leaf_values,
            num_outputs,
        );
        lr += 16;
        row_off += 16 * n_cols;
    }
    if lr + 8 <= tile_rows {
        // SAFETY: `row_off + 8 * n_cols <= tile_data.len()`.
        let base = unsafe { tile_ptr.add(row_off) };
        // SAFETY: Caller verified `8 * n_cols <= i32::MAX` and `arr.features < n_cols`.
        let idx8 = unsafe { eval_oblivious_rm_8::<D, MIXED_DEF>(arr, base, row_offsets_8) };
        storeu_u32x8((&mut lids[..8]).try_into().unwrap(), idx8);
        acc_vector_leaf_rows_avx512(
            &mut tile_out[lr * num_outputs..(lr + 8) * num_outputs],
            &lids[..8],
            leaf_values,
            num_outputs,
        );
        lr += 8;
        row_off += stride8;
    }
    let rem = tile_rows - lr;
    if rem > 0 {
        let k8: __mmask8 = ((1u16 << rem) - 1) as __mmask8;
        // SAFETY: `row_off + rem * n_cols <= tile_data.len()`.
        let base = unsafe { tile_ptr.add(row_off) };
        // SAFETY: `k8` enables strictly lanes `0..rem`.
        let idx8 =
            unsafe { eval_oblivious_rm_tail_8::<D, MIXED_DEF>(arr, base, row_offsets_8, k8) };
        storeu_u32x8((&mut lids[..8]).try_into().unwrap(), idx8);
        acc_vector_leaf_rows_avx512(
            &mut tile_out[lr * num_outputs..(lr + rem) * num_outputs],
            &lids[..rem],
            leaf_values,
            num_outputs,
        );
    }
}

#[target_feature(enable = "avx512f,avx512dq,avx512vl")]
#[inline(never)]
#[allow(unsafe_code, clippy::too_many_arguments)]
unsafe fn eval_oblivious_rm_multi_channel_impl<const MIXED_DEF: bool>(
    arr: &ObliviousTreeF32,
    leaf_values: &[f64],
    data: &[f32],
    n_cols: usize,
    row_start: usize,
    tile_out: &mut [f64],
    num_outputs: usize,
    out_idx: usize,
) {
    let tile_rows = tile_out.len() / num_outputs;
    let tile_data = &data[row_start * n_cols..(row_start + tile_rows) * n_cols];
    let tile_ptr = tile_data.as_ptr();
    let row_offsets_8 = row_offsets_8(n_cols);
    let stride8 = 8 * n_cols;
    let mut lids = [0u32; 16];

    let mut lr = 0usize;
    let mut row_off = 0usize;
    while lr + 16 <= tile_rows {
        // SAFETY: `row_off + 16 * n_cols <= tile_data.len()`.
        let base_lo = unsafe { tile_ptr.add(row_off) };
        // SAFETY: `row_off + 16 * n_cols <= tile_data.len()`.
        let base_hi = unsafe { tile_ptr.add(row_off + stride8) };
        // SAFETY: Caller verified `16 * n_cols <= i32::MAX` and `arr.features < n_cols`.
        let idx =
            unsafe { eval_oblivious_rm_16::<0, MIXED_DEF>(arr, base_lo, base_hi, row_offsets_8) };
        storeu_u32x16(&mut lids, idx);
        for (lane, &lid) in lids.iter().enumerate() {
            tile_out[(lr + lane) * num_outputs + out_idx] += leaf_values[lid as usize];
        }
        lr += 16;
        row_off += 16 * n_cols;
    }
    if lr + 8 <= tile_rows {
        // SAFETY: `row_off + 8 * n_cols <= tile_data.len()`.
        let base = unsafe { tile_ptr.add(row_off) };
        // SAFETY: Caller verified `8 * n_cols <= i32::MAX` and `arr.features < n_cols`.
        let idx8 = unsafe { eval_oblivious_rm_8::<0, MIXED_DEF>(arr, base, row_offsets_8) };
        storeu_u32x8((&mut lids[..8]).try_into().unwrap(), idx8);
        for (lane, &lid) in lids[..8].iter().enumerate() {
            tile_out[(lr + lane) * num_outputs + out_idx] += leaf_values[lid as usize];
        }
        lr += 8;
        row_off += stride8;
    }
    let rem = tile_rows - lr;
    if rem > 0 {
        let k8: __mmask8 = ((1u16 << rem) - 1) as __mmask8;
        // SAFETY: `row_off + rem * n_cols <= tile_data.len()`.
        let base = unsafe { tile_ptr.add(row_off) };
        // SAFETY: `k8` enables strictly lanes `0..rem`.
        let idx8 =
            unsafe { eval_oblivious_rm_tail_8::<0, MIXED_DEF>(arr, base, row_offsets_8, k8) };
        storeu_u32x8((&mut lids[..8]).try_into().unwrap(), idx8);
        for (lane, &lid) in lids[..rem].iter().enumerate() {
            tile_out[(lr + lane) * num_outputs + out_idx] += leaf_values[lid as usize];
        }
    }
}

#[target_feature(enable = "avx512f,avx512dq,avx512vl")]
#[inline(never)]
#[allow(unsafe_code)]
unsafe fn eval_oblivious_cm_scalar_impl<const D: usize, const MIXED_DEF: bool>(
    arr: &ObliviousTreeF32,
    leaf_values: &[f64],
    cols: &[&[f32]; MAX_OBLIVIOUS_DEPTH],
    tile_out: &mut [f64],
) {
    let tile_rows = tile_out.len();
    let leaf_ptr = leaf_values.as_ptr();
    let mut lr = 0usize;
    while lr + 16 <= tile_rows {
        // SAFETY: `lr + 16 <= tile_rows == cols[lvl].len()`.
        let idx = unsafe { eval_oblivious_cm_16::<D, MIXED_DEF>(arr, cols, lr) };
        // SAFETY: Every lane is in `0..(1 << arr.depth) <= leaf_values.len()`.
        unsafe {
            acc_leaves_16(
                leaf_ptr,
                idx,
                (&mut tile_out[lr..lr + 16]).try_into().unwrap(),
            );
        }
        lr += 16;
    }
    if lr + 8 <= tile_rows {
        // SAFETY: `lr + 8 <= tile_rows == cols[lvl].len()`.
        let idx8 = unsafe { eval_oblivious_cm_8::<D, MIXED_DEF>(arr, cols, lr) };
        // SAFETY: Every lane is in `0..(1 << arr.depth) <= leaf_values.len()`.
        unsafe {
            acc_leaves_8(
                leaf_ptr,
                idx8,
                (&mut tile_out[lr..lr + 8]).try_into().unwrap(),
            )
        };
        lr += 8;
    }
    let rem = tile_rows - lr;
    if rem > 0 {
        let k_tail: __mmask16 = (1u16 << rem) - 1;
        // SAFETY: `k_tail` enables strictly lanes `0..rem == cols[lvl].len() - lr`.
        let idx = unsafe { eval_oblivious_cm_tail::<D, MIXED_DEF>(arr, cols, lr, k_tail) };
        // SAFETY: Lanes `0..rem` index valid leaf slots and `tile_out[lr..]` has length `rem`.
        unsafe { acc_leaves_tail(leaf_ptr, idx, rem, &mut tile_out[lr..]) };
    }
}

#[target_feature(enable = "avx512f,avx512dq,avx512vl")]
#[inline(never)]
#[allow(unsafe_code)]
unsafe fn eval_oblivious_cm_vector_impl<const D: usize, const MIXED_DEF: bool>(
    arr: &ObliviousTreeF32,
    leaf_values: &[f64],
    cols: &[&[f32]; MAX_OBLIVIOUS_DEPTH],
    tile_out: &mut [f64],
    num_outputs: usize,
) {
    let tile_rows = tile_out.len() / num_outputs;
    let mut lids = [0u32; 16];
    let mut lr = 0usize;
    while lr + 16 <= tile_rows {
        // SAFETY: `lr + 16 <= tile_rows == cols[lvl].len()`.
        let idx = unsafe { eval_oblivious_cm_16::<D, MIXED_DEF>(arr, cols, lr) };
        storeu_u32x16(&mut lids, idx);
        acc_vector_leaf_rows_avx512(
            &mut tile_out[lr * num_outputs..(lr + 16) * num_outputs],
            &lids,
            leaf_values,
            num_outputs,
        );
        lr += 16;
    }
    if lr + 8 <= tile_rows {
        // SAFETY: `lr + 8 <= tile_rows == cols[lvl].len()`.
        let idx8 = unsafe { eval_oblivious_cm_8::<D, MIXED_DEF>(arr, cols, lr) };
        storeu_u32x8((&mut lids[..8]).try_into().unwrap(), idx8);
        acc_vector_leaf_rows_avx512(
            &mut tile_out[lr * num_outputs..(lr + 8) * num_outputs],
            &lids[..8],
            leaf_values,
            num_outputs,
        );
        lr += 8;
    }
    let rem = tile_rows - lr;
    if rem > 0 {
        let k_tail: __mmask16 = (1u16 << rem) - 1;
        // SAFETY: `k_tail` enables strictly lanes `0..rem == cols[lvl].len() - lr`.
        let idx = unsafe { eval_oblivious_cm_tail::<D, MIXED_DEF>(arr, cols, lr, k_tail) };
        storeu_u32x16(&mut lids, idx);
        acc_vector_leaf_rows_avx512(
            &mut tile_out[lr * num_outputs..(lr + rem) * num_outputs],
            &lids[..rem],
            leaf_values,
            num_outputs,
        );
    }
}

#[target_feature(enable = "avx512f,avx512dq,avx512vl")]
#[inline(never)]
#[allow(unsafe_code)]
unsafe fn eval_oblivious_cm_multi_channel_impl<const MIXED_DEF: bool>(
    arr: &ObliviousTreeF32,
    leaf_values: &[f64],
    cols: &[&[f32]; MAX_OBLIVIOUS_DEPTH],
    tile_out: &mut [f64],
    num_outputs: usize,
    out_idx: usize,
) {
    let tile_rows = tile_out.len() / num_outputs;
    let mut lids = [0u32; 16];
    let mut lr = 0usize;
    while lr + 16 <= tile_rows {
        // SAFETY: `lr + 16 <= tile_rows == cols[lvl].len()`.
        let idx = unsafe { eval_oblivious_cm_16::<0, MIXED_DEF>(arr, cols, lr) };
        storeu_u32x16(&mut lids, idx);
        for (lane, &lid) in lids.iter().enumerate() {
            tile_out[(lr + lane) * num_outputs + out_idx] += leaf_values[lid as usize];
        }
        lr += 16;
    }
    if lr + 8 <= tile_rows {
        // SAFETY: `lr + 8 <= tile_rows == cols[lvl].len()`.
        let idx8 = unsafe { eval_oblivious_cm_8::<0, MIXED_DEF>(arr, cols, lr) };
        storeu_u32x8((&mut lids[..8]).try_into().unwrap(), idx8);
        for (lane, &lid) in lids[..8].iter().enumerate() {
            tile_out[(lr + lane) * num_outputs + out_idx] += leaf_values[lid as usize];
        }
        lr += 8;
    }
    let rem = tile_rows - lr;
    if rem > 0 {
        let k_tail: __mmask16 = (1u16 << rem) - 1;
        // SAFETY: `k_tail` enables strictly lanes `0..rem == cols[lvl].len() - lr`.
        let idx = unsafe { eval_oblivious_cm_tail::<0, MIXED_DEF>(arr, cols, lr, k_tail) };
        storeu_u32x16(&mut lids, idx);
        for (lane, &lid) in lids[..rem].iter().enumerate() {
            tile_out[(lr + lane) * num_outputs + out_idx] += leaf_values[lid as usize];
        }
    }
}

type OblRmScalarFn = unsafe fn(&ObliviousTreeF32, &[f64], &[f32], usize, usize, &mut [f64]);
type OblRmVectorFn = unsafe fn(&ObliviousTreeF32, &[f64], &[f32], usize, usize, &mut [f64], usize);
type OblCmScalarFn =
    unsafe fn(&ObliviousTreeF32, &[f64], &[&[f32]; MAX_OBLIVIOUS_DEPTH], &mut [f64]);
type OblCmVectorFn =
    unsafe fn(&ObliviousTreeF32, &[f64], &[&[f32]; MAX_OBLIVIOUS_DEPTH], &mut [f64], usize);

fn collect_cm_cols<'a, M: MatrixRows>(
    arr: &ObliviousTreeF32,
    matrix: &'a M,
    row_start: usize,
    tile_rows: usize,
) -> [&'a [f32]; MAX_OBLIVIOUS_DEPTH] {
    let mut cols: [&[f32]; MAX_OBLIVIOUS_DEPTH] = [&[]; MAX_OBLIVIOUS_DEPTH];
    for lvl in 0..arr.depth {
        let full = matrix
            .col_major_f32_col(arr.features[lvl] as usize)
            .expect("validated ColMajor<f32> column missing");
        cols[lvl] = &full[row_start..row_start + tile_rows];
    }
    cols
}

#[allow(unsafe_code)]
pub(super) fn eval_oblivious_rm_scalar(
    arr: &ObliviousTreeF32,
    leaf_values: &[f64],
    data: &[f32],
    n_cols: usize,
    row_start: usize,
    tile_out: &mut [f64],
) {
    debug_assert!(is_avx512_available());
    assert!((1..=MAX_OBLIVIOUS_DEPTH).contains(&arr.depth));
    assert!(leaf_values.len() >= (1usize << arr.depth));
    assert!(n_cols <= AVX512_MAX_GATHER_COLS);
    assert!(
        row_start
            .checked_add(tile_out.len())
            .and_then(|end| end.checked_mul(n_cols))
            .is_some_and(|n| n <= data.len())
    );
    for &feat in &arr.features[..arr.depth] {
        assert!((feat as usize) < n_cols);
    }
    let f: OblRmScalarFn = match (arr.depth, arr.any_default_right) {
        (1, false) => eval_oblivious_rm_scalar_impl::<1, false>,
        (1, true) => eval_oblivious_rm_scalar_impl::<1, true>,
        (2, false) => eval_oblivious_rm_scalar_impl::<2, false>,
        (2, true) => eval_oblivious_rm_scalar_impl::<2, true>,
        (3, false) => eval_oblivious_rm_scalar_impl::<3, false>,
        (3, true) => eval_oblivious_rm_scalar_impl::<3, true>,
        (4, false) => eval_oblivious_rm_scalar_impl::<4, false>,
        (4, true) => eval_oblivious_rm_scalar_impl::<4, true>,
        (5, false) => eval_oblivious_rm_scalar_impl::<5, false>,
        (5, true) => eval_oblivious_rm_scalar_impl::<5, true>,
        (6, false) => eval_oblivious_rm_scalar_impl::<6, false>,
        (6, true) => eval_oblivious_rm_scalar_impl::<6, true>,
        (7, false) => eval_oblivious_rm_scalar_impl::<7, false>,
        (7, true) => eval_oblivious_rm_scalar_impl::<7, true>,
        (8, false) => eval_oblivious_rm_scalar_impl::<8, false>,
        (8, true) => eval_oblivious_rm_scalar_impl::<8, true>,
        (_, false) => eval_oblivious_rm_scalar_impl::<0, false>,
        (_, true) => eval_oblivious_rm_scalar_impl::<0, true>,
    };
    // SAFETY: Runtime support for avx512f+avx512dq+avx512vl on x86_64 was verified via
    // is_avx512_available() prior to dispatch, and upfront asserts verify all bounds.
    unsafe { f(arr, leaf_values, data, n_cols, row_start, tile_out) };
}

#[allow(unsafe_code)]
pub(super) fn eval_oblivious_rm_vector(
    arr: &ObliviousTreeF32,
    leaf_values: &[f64],
    data: &[f32],
    n_cols: usize,
    row_start: usize,
    tile_out: &mut [f64],
    num_outputs: usize,
) {
    debug_assert!(is_avx512_available());
    assert!((1..=MAX_OBLIVIOUS_DEPTH).contains(&arr.depth));
    assert!(num_outputs >= 2 && tile_out.len().is_multiple_of(num_outputs));
    assert!(leaf_values.len() >= (1usize << arr.depth) * num_outputs);
    assert!(n_cols <= AVX512_MAX_GATHER_COLS);
    let tile_rows = tile_out.len() / num_outputs;
    assert!(
        row_start
            .checked_add(tile_rows)
            .and_then(|end| end.checked_mul(n_cols))
            .is_some_and(|n| n <= data.len())
    );
    for &feat in &arr.features[..arr.depth] {
        assert!((feat as usize) < n_cols);
    }
    let f: OblRmVectorFn = match (arr.depth, arr.any_default_right) {
        (1, false) => eval_oblivious_rm_vector_impl::<1, false>,
        (1, true) => eval_oblivious_rm_vector_impl::<1, true>,
        (2, false) => eval_oblivious_rm_vector_impl::<2, false>,
        (2, true) => eval_oblivious_rm_vector_impl::<2, true>,
        (3, false) => eval_oblivious_rm_vector_impl::<3, false>,
        (3, true) => eval_oblivious_rm_vector_impl::<3, true>,
        (4, false) => eval_oblivious_rm_vector_impl::<4, false>,
        (4, true) => eval_oblivious_rm_vector_impl::<4, true>,
        (5, false) => eval_oblivious_rm_vector_impl::<5, false>,
        (5, true) => eval_oblivious_rm_vector_impl::<5, true>,
        (6, false) => eval_oblivious_rm_vector_impl::<6, false>,
        (6, true) => eval_oblivious_rm_vector_impl::<6, true>,
        (7, false) => eval_oblivious_rm_vector_impl::<7, false>,
        (7, true) => eval_oblivious_rm_vector_impl::<7, true>,
        (8, false) => eval_oblivious_rm_vector_impl::<8, false>,
        (8, true) => eval_oblivious_rm_vector_impl::<8, true>,
        (_, false) => eval_oblivious_rm_vector_impl::<0, false>,
        (_, true) => eval_oblivious_rm_vector_impl::<0, true>,
    };
    // SAFETY: Runtime support for avx512f+avx512dq+avx512vl on x86_64 was verified via
    // is_avx512_available() prior to dispatch, and upfront asserts verify all bounds.
    unsafe {
        f(
            arr,
            leaf_values,
            data,
            n_cols,
            row_start,
            tile_out,
            num_outputs,
        );
    }
}

#[allow(unsafe_code, clippy::too_many_arguments)]
pub(super) fn eval_oblivious_rm_multi_channel(
    arr: &ObliviousTreeF32,
    leaf_values: &[f64],
    data: &[f32],
    n_cols: usize,
    row_start: usize,
    tile_out: &mut [f64],
    num_outputs: usize,
    out_idx: usize,
) {
    debug_assert!(is_avx512_available());
    assert!((1..=MAX_OBLIVIOUS_DEPTH).contains(&arr.depth));
    assert!(
        num_outputs >= 2 && out_idx < num_outputs && tile_out.len().is_multiple_of(num_outputs)
    );
    assert!(leaf_values.len() >= (1usize << arr.depth));
    assert!(n_cols <= AVX512_MAX_GATHER_COLS);
    let tile_rows = tile_out.len() / num_outputs;
    assert!(
        row_start
            .checked_add(tile_rows)
            .and_then(|end| end.checked_mul(n_cols))
            .is_some_and(|n| n <= data.len())
    );
    for &feat in &arr.features[..arr.depth] {
        assert!((feat as usize) < n_cols);
    }
    if arr.any_default_right {
        // SAFETY: Runtime AVX-512 support and all bounds verified above.
        unsafe {
            eval_oblivious_rm_multi_channel_impl::<true>(
                arr,
                leaf_values,
                data,
                n_cols,
                row_start,
                tile_out,
                num_outputs,
                out_idx,
            );
        }
    } else {
        // SAFETY: Runtime AVX-512 support and all bounds verified above.
        unsafe {
            eval_oblivious_rm_multi_channel_impl::<false>(
                arr,
                leaf_values,
                data,
                n_cols,
                row_start,
                tile_out,
                num_outputs,
                out_idx,
            );
        }
    }
}

#[allow(unsafe_code)]
pub(super) fn eval_oblivious_cm_scalar<M: MatrixRows>(
    arr: &ObliviousTreeF32,
    leaf_values: &[f64],
    matrix: &M,
    row_start: usize,
    tile_out: &mut [f64],
) {
    debug_assert!(is_avx512_available());
    assert!((1..=MAX_OBLIVIOUS_DEPTH).contains(&arr.depth));
    assert!(leaf_values.len() >= (1usize << arr.depth));
    let cols = collect_cm_cols(arr, matrix, row_start, tile_out.len());
    let f: OblCmScalarFn = match (arr.depth, arr.any_default_right) {
        (1, false) => eval_oblivious_cm_scalar_impl::<1, false>,
        (1, true) => eval_oblivious_cm_scalar_impl::<1, true>,
        (2, false) => eval_oblivious_cm_scalar_impl::<2, false>,
        (2, true) => eval_oblivious_cm_scalar_impl::<2, true>,
        (3, false) => eval_oblivious_cm_scalar_impl::<3, false>,
        (3, true) => eval_oblivious_cm_scalar_impl::<3, true>,
        (4, false) => eval_oblivious_cm_scalar_impl::<4, false>,
        (4, true) => eval_oblivious_cm_scalar_impl::<4, true>,
        (5, false) => eval_oblivious_cm_scalar_impl::<5, false>,
        (5, true) => eval_oblivious_cm_scalar_impl::<5, true>,
        (6, false) => eval_oblivious_cm_scalar_impl::<6, false>,
        (6, true) => eval_oblivious_cm_scalar_impl::<6, true>,
        (7, false) => eval_oblivious_cm_scalar_impl::<7, false>,
        (7, true) => eval_oblivious_cm_scalar_impl::<7, true>,
        (8, false) => eval_oblivious_cm_scalar_impl::<8, false>,
        (8, true) => eval_oblivious_cm_scalar_impl::<8, true>,
        (_, false) => eval_oblivious_cm_scalar_impl::<0, false>,
        (_, true) => eval_oblivious_cm_scalar_impl::<0, true>,
    };
    // SAFETY: Runtime support for avx512f+avx512dq+avx512vl on x86_64 was verified via
    // is_avx512_available() prior to dispatch, and upfront asserts verify all bounds.
    unsafe { f(arr, leaf_values, &cols, tile_out) };
}

#[allow(unsafe_code)]
pub(super) fn eval_oblivious_cm_vector<M: MatrixRows>(
    arr: &ObliviousTreeF32,
    leaf_values: &[f64],
    matrix: &M,
    row_start: usize,
    tile_out: &mut [f64],
    num_outputs: usize,
) {
    debug_assert!(is_avx512_available());
    assert!((1..=MAX_OBLIVIOUS_DEPTH).contains(&arr.depth));
    assert!(num_outputs >= 2 && tile_out.len().is_multiple_of(num_outputs));
    assert!(leaf_values.len() >= (1usize << arr.depth) * num_outputs);
    let tile_rows = tile_out.len() / num_outputs;
    let cols = collect_cm_cols(arr, matrix, row_start, tile_rows);
    let f: OblCmVectorFn = match (arr.depth, arr.any_default_right) {
        (1, false) => eval_oblivious_cm_vector_impl::<1, false>,
        (1, true) => eval_oblivious_cm_vector_impl::<1, true>,
        (2, false) => eval_oblivious_cm_vector_impl::<2, false>,
        (2, true) => eval_oblivious_cm_vector_impl::<2, true>,
        (3, false) => eval_oblivious_cm_vector_impl::<3, false>,
        (3, true) => eval_oblivious_cm_vector_impl::<3, true>,
        (4, false) => eval_oblivious_cm_vector_impl::<4, false>,
        (4, true) => eval_oblivious_cm_vector_impl::<4, true>,
        (5, false) => eval_oblivious_cm_vector_impl::<5, false>,
        (5, true) => eval_oblivious_cm_vector_impl::<5, true>,
        (6, false) => eval_oblivious_cm_vector_impl::<6, false>,
        (6, true) => eval_oblivious_cm_vector_impl::<6, true>,
        (7, false) => eval_oblivious_cm_vector_impl::<7, false>,
        (7, true) => eval_oblivious_cm_vector_impl::<7, true>,
        (8, false) => eval_oblivious_cm_vector_impl::<8, false>,
        (8, true) => eval_oblivious_cm_vector_impl::<8, true>,
        (_, false) => eval_oblivious_cm_vector_impl::<0, false>,
        (_, true) => eval_oblivious_cm_vector_impl::<0, true>,
    };
    // SAFETY: Runtime support for avx512f+avx512dq+avx512vl on x86_64 was verified via
    // is_avx512_available() prior to dispatch, and upfront asserts verify all bounds.
    unsafe { f(arr, leaf_values, &cols, tile_out, num_outputs) };
}

#[allow(unsafe_code)]
pub(super) fn eval_oblivious_cm_multi_channel<M: MatrixRows>(
    arr: &ObliviousTreeF32,
    leaf_values: &[f64],
    matrix: &M,
    row_start: usize,
    tile_out: &mut [f64],
    num_outputs: usize,
    out_idx: usize,
) {
    debug_assert!(is_avx512_available());
    assert!((1..=MAX_OBLIVIOUS_DEPTH).contains(&arr.depth));
    assert!(
        num_outputs >= 2 && out_idx < num_outputs && tile_out.len().is_multiple_of(num_outputs)
    );
    assert!(leaf_values.len() >= (1usize << arr.depth));
    let tile_rows = tile_out.len() / num_outputs;
    let cols = collect_cm_cols(arr, matrix, row_start, tile_rows);
    if arr.any_default_right {
        // SAFETY: Runtime AVX-512 support and all bounds verified above.
        unsafe {
            eval_oblivious_cm_multi_channel_impl::<true>(
                arr,
                leaf_values,
                &cols,
                tile_out,
                num_outputs,
                out_idx,
            );
        }
    } else {
        // SAFETY: Runtime AVX-512 support and all bounds verified above.
        unsafe {
            eval_oblivious_cm_multi_channel_impl::<false>(
                arr,
                leaf_values,
                &cols,
                tile_out,
                num_outputs,
                out_idx,
            );
        }
    }
}

/// 2D L1d-batched AVX-512 `16x f32` evaluator for pure-numerical [`ObliviousTree`] tiles on
/// `RowMajor<f32>` (8-tree L1d batching) or `ColMajor<f32>` (zero-gather streaming), using
/// precompiled `plan_trees` when available and routing vector-leaf `K <= 128` tiles through the
/// 64-row L1d-fused accumulator / `Softmax` kernel (skipping upfront `tile_out` pre-fill).
///
/// Returns `true` if handled via AVX-512, or `false` if caller should fall back (leaving
/// `tile_out` untouched so the caller can initialize `base_scores` and run fallback).
#[allow(clippy::too_many_arguments)]
pub(super) fn eval_tile_oblivious_avx512<M: MatrixRows>(
    trees: &[ObliviousTree],
    plan_trees: Option<&[ObliviousTreeF32]>,
    leaf_vector_dim: u32,
    base_scores: &[f64],
    post_transform: PostTransform,
    raw_margin: bool,
    matrix: &M,
    row_start: usize,
    tile_out: &mut [f64],
    num_outputs: usize,
) -> bool {
    assert!(is_avx512_available());
    let tile_rows = tile_out.len() / num_outputs;
    if tile_rows < 8 {
        return false;
    }
    let is_vector = leaf_vector_dim > 1;
    let fused_cap = if is_vector && num_outputs <= 128 {
        fused_softmax_sub_tile_cap(num_outputs)
    } else {
        0
    };
    let use_fused_vector = fused_cap >= 16
        && (tile_rows > fused_cap || (!raw_margin && post_transform == PostTransform::Softmax));

    if let Some((data, n_cols)) = matrix.row_major_f32()
        && n_cols <= AVX512_MAX_GATHER_COLS
    {
        if use_fused_vector {
            eval_oblivious_vector_fused_rm_avx512(
                trees,
                plan_trees,
                base_scores,
                post_transform,
                raw_margin,
                data,
                n_cols,
                row_start,
                tile_out,
                num_outputs,
                fused_cap,
            );
            return true;
        }
        if num_outputs == 1 {
            tile_out.fill(base_scores[0]);
        } else {
            for row_slice in tile_out.chunks_exact_mut(num_outputs) {
                row_slice.copy_from_slice(base_scores);
            }
        }
        let sub_tile = avx2_f32_l1d_sub_tile(n_cols, num_outputs);
        if let Some(pt) = plan_trees {
            if tile_rows <= sub_tile {
                for (t, tree) in trees.iter().enumerate() {
                    if tree.depth() == 0 {
                        eval_oblivious_tree_tile_portable(
                            tree,
                            matrix,
                            row_start,
                            tile_out,
                            num_outputs,
                            t % num_outputs,
                        );
                        continue;
                    }
                    let arr_ref = &pt[t];
                    let lv = tree.leaf_values();
                    if num_outputs == 1 {
                        eval_oblivious_rm_scalar(arr_ref, lv, data, n_cols, row_start, tile_out);
                    } else if is_vector {
                        eval_oblivious_rm_vector(
                            arr_ref,
                            lv,
                            data,
                            n_cols,
                            row_start,
                            tile_out,
                            num_outputs,
                        );
                    } else {
                        eval_oblivious_rm_multi_channel(
                            arr_ref,
                            lv,
                            data,
                            n_cols,
                            row_start,
                            tile_out,
                            num_outputs,
                            t % num_outputs,
                        );
                    }
                }
            } else {
                let mut t_idx = 0usize;
                while t_idx < trees.len() {
                    if trees[t_idx].depth() == 0 {
                        eval_oblivious_tree_tile_portable(
                            &trees[t_idx],
                            matrix,
                            row_start,
                            tile_out,
                            num_outputs,
                            t_idx % num_outputs,
                        );
                        t_idx += 1;
                        continue;
                    }
                    let mut batch_len = 0usize;
                    let mut batch_bytes = 0usize;
                    while batch_len < OBLIVIOUS_AVX2_TREE_BATCH && t_idx + batch_len < trees.len() {
                        let t = t_idx + batch_len;
                        let tree = &trees[t];
                        if tree.depth() == 0 {
                            break;
                        }
                        let next_bytes = oblivious_tree_active_bytes(
                            tree,
                            core::mem::size_of::<ObliviousTreeF32>(),
                        );
                        if batch_len > 0
                            && batch_bytes.saturating_add(next_bytes) > L1D_TREE_BATCH_BUDGET_BYTES
                        {
                            break;
                        }
                        batch_bytes = batch_bytes.saturating_add(next_bytes);
                        batch_len += 1;
                    }
                    if batch_len == 1 {
                        let t = t_idx;
                        let arr_ref = &pt[t];
                        let lv = trees[t].leaf_values();
                        if num_outputs == 1 {
                            eval_oblivious_rm_scalar(
                                arr_ref, lv, data, n_cols, row_start, tile_out,
                            );
                        } else if is_vector {
                            eval_oblivious_rm_vector(
                                arr_ref,
                                lv,
                                data,
                                n_cols,
                                row_start,
                                tile_out,
                                num_outputs,
                            );
                        } else {
                            eval_oblivious_rm_multi_channel(
                                arr_ref,
                                lv,
                                data,
                                n_cols,
                                row_start,
                                tile_out,
                                num_outputs,
                                t % num_outputs,
                            );
                        }
                    } else {
                        let mut sub_off = 0usize;
                        while sub_off < tile_rows {
                            let sub_len = (tile_rows - sub_off).min(sub_tile);
                            let sub_out = &mut tile_out
                                [sub_off * num_outputs..(sub_off + sub_len) * num_outputs];
                            for b in 0..batch_len {
                                let t = t_idx + b;
                                let arr_ref = &pt[t];
                                let lv = trees[t].leaf_values();
                                if num_outputs == 1 {
                                    eval_oblivious_rm_scalar(
                                        arr_ref,
                                        lv,
                                        data,
                                        n_cols,
                                        row_start + sub_off,
                                        sub_out,
                                    );
                                } else if is_vector {
                                    eval_oblivious_rm_vector(
                                        arr_ref,
                                        lv,
                                        data,
                                        n_cols,
                                        row_start + sub_off,
                                        sub_out,
                                        num_outputs,
                                    );
                                } else {
                                    eval_oblivious_rm_multi_channel(
                                        arr_ref,
                                        lv,
                                        data,
                                        n_cols,
                                        row_start + sub_off,
                                        sub_out,
                                        num_outputs,
                                        t % num_outputs,
                                    );
                                }
                            }
                            sub_off += sub_len;
                        }
                    }
                    t_idx += batch_len;
                }
            }
        } else {
            let mut batch_arrs = [ObliviousTreeF32::empty(); OBLIVIOUS_AVX2_TREE_BATCH];
            let mut batch_idx = [0usize; OBLIVIOUS_AVX2_TREE_BATCH];
            let mut t_idx = 0usize;
            while t_idx < trees.len() {
                if trees[t_idx].depth() == 0 {
                    eval_oblivious_tree_tile_portable(
                        &trees[t_idx],
                        matrix,
                        row_start,
                        tile_out,
                        num_outputs,
                        t_idx % num_outputs,
                    );
                    t_idx += 1;
                    continue;
                }
                let mut batch_len = 0usize;
                let mut batch_bytes = 0usize;
                while batch_len < OBLIVIOUS_AVX2_TREE_BATCH && t_idx + batch_len < trees.len() {
                    let t = t_idx + batch_len;
                    let tree = &trees[t];
                    if tree.depth() == 0 {
                        break;
                    }
                    let next_bytes =
                        oblivious_tree_active_bytes(tree, core::mem::size_of::<ObliviousTreeF32>());
                    if batch_len > 0
                        && batch_bytes.saturating_add(next_bytes) > L1D_TREE_BATCH_BUDGET_BYTES
                    {
                        break;
                    }
                    batch_arrs[batch_len].load_from_oblivious(tree);
                    batch_idx[batch_len] = t;
                    batch_bytes = batch_bytes.saturating_add(next_bytes);
                    batch_len += 1;
                }
                if batch_len == 1 || tile_rows <= sub_tile {
                    for b in 0..batch_len {
                        let t = batch_idx[b];
                        let arr_ref = &batch_arrs[b];
                        let lv = trees[t].leaf_values();
                        if num_outputs == 1 {
                            eval_oblivious_rm_scalar(
                                arr_ref, lv, data, n_cols, row_start, tile_out,
                            );
                        } else if is_vector {
                            eval_oblivious_rm_vector(
                                arr_ref,
                                lv,
                                data,
                                n_cols,
                                row_start,
                                tile_out,
                                num_outputs,
                            );
                        } else {
                            eval_oblivious_rm_multi_channel(
                                arr_ref,
                                lv,
                                data,
                                n_cols,
                                row_start,
                                tile_out,
                                num_outputs,
                                t % num_outputs,
                            );
                        }
                    }
                } else {
                    let mut sub_off = 0usize;
                    while sub_off < tile_rows {
                        let sub_len = (tile_rows - sub_off).min(sub_tile);
                        let sub_out =
                            &mut tile_out[sub_off * num_outputs..(sub_off + sub_len) * num_outputs];
                        for b in 0..batch_len {
                            let t = batch_idx[b];
                            let arr_ref = &batch_arrs[b];
                            let lv = trees[t].leaf_values();
                            if num_outputs == 1 {
                                eval_oblivious_rm_scalar(
                                    arr_ref,
                                    lv,
                                    data,
                                    n_cols,
                                    row_start + sub_off,
                                    sub_out,
                                );
                            } else if is_vector {
                                eval_oblivious_rm_vector(
                                    arr_ref,
                                    lv,
                                    data,
                                    n_cols,
                                    row_start + sub_off,
                                    sub_out,
                                    num_outputs,
                                );
                            } else {
                                eval_oblivious_rm_multi_channel(
                                    arr_ref,
                                    lv,
                                    data,
                                    n_cols,
                                    row_start + sub_off,
                                    sub_out,
                                    num_outputs,
                                    t % num_outputs,
                                );
                            }
                        }
                        sub_off += sub_len;
                    }
                }
                t_idx += batch_len;
            }
        }
        if !raw_margin {
            if num_outputs == 1 {
                apply_post_transform_scalar(post_transform, tile_out);
            } else {
                for row_slice in tile_out.chunks_exact_mut(num_outputs) {
                    apply_post_transform_row(post_transform, row_slice);
                }
            }
        }
        return true;
    }

    if matrix.col_major_f32_col(0).is_some() {
        if use_fused_vector {
            eval_oblivious_vector_fused_cm_avx512(
                trees,
                plan_trees,
                base_scores,
                post_transform,
                raw_margin,
                matrix,
                row_start,
                tile_out,
                num_outputs,
                fused_cap,
            );
            return true;
        }
        if num_outputs == 1 {
            tile_out.fill(base_scores[0]);
        } else {
            for row_slice in tile_out.chunks_exact_mut(num_outputs) {
                row_slice.copy_from_slice(base_scores);
            }
        }
        let sub_tile = oblivious_col_major_f32_l1d_sub_tile(num_outputs);
        if let Some(pt) = plan_trees {
            if tile_rows <= sub_tile {
                for (t, tree) in trees.iter().enumerate() {
                    if tree.depth() == 0 {
                        eval_oblivious_tree_tile_portable(
                            tree,
                            matrix,
                            row_start,
                            tile_out,
                            num_outputs,
                            t % num_outputs,
                        );
                        continue;
                    }
                    let arr_ref = &pt[t];
                    let lv = tree.leaf_values();
                    if num_outputs == 1 {
                        eval_oblivious_cm_scalar(arr_ref, lv, matrix, row_start, tile_out);
                    } else if is_vector {
                        eval_oblivious_cm_vector(
                            arr_ref,
                            lv,
                            matrix,
                            row_start,
                            tile_out,
                            num_outputs,
                        );
                    } else {
                        eval_oblivious_cm_multi_channel(
                            arr_ref,
                            lv,
                            matrix,
                            row_start,
                            tile_out,
                            num_outputs,
                            t % num_outputs,
                        );
                    }
                }
            } else {
                let mut t_idx = 0usize;
                while t_idx < trees.len() {
                    if trees[t_idx].depth() == 0 {
                        eval_oblivious_tree_tile_portable(
                            &trees[t_idx],
                            matrix,
                            row_start,
                            tile_out,
                            num_outputs,
                            t_idx % num_outputs,
                        );
                        t_idx += 1;
                        continue;
                    }
                    let mut batch_len = 0usize;
                    let mut batch_bytes = 0usize;
                    while batch_len < OBLIVIOUS_AVX2_TREE_BATCH && t_idx + batch_len < trees.len() {
                        let t = t_idx + batch_len;
                        let tree = &trees[t];
                        if tree.depth() == 0 {
                            break;
                        }
                        let next_bytes = oblivious_tree_active_bytes(
                            tree,
                            core::mem::size_of::<ObliviousTreeF32>(),
                        );
                        if batch_len > 0
                            && batch_bytes.saturating_add(next_bytes) > L1D_TREE_BATCH_BUDGET_BYTES
                        {
                            break;
                        }
                        batch_bytes = batch_bytes.saturating_add(next_bytes);
                        batch_len += 1;
                    }
                    if batch_len == 1 {
                        let t = t_idx;
                        let arr_ref = &pt[t];
                        let lv = trees[t].leaf_values();
                        if num_outputs == 1 {
                            eval_oblivious_cm_scalar(arr_ref, lv, matrix, row_start, tile_out);
                        } else if is_vector {
                            eval_oblivious_cm_vector(
                                arr_ref,
                                lv,
                                matrix,
                                row_start,
                                tile_out,
                                num_outputs,
                            );
                        } else {
                            eval_oblivious_cm_multi_channel(
                                arr_ref,
                                lv,
                                matrix,
                                row_start,
                                tile_out,
                                num_outputs,
                                t % num_outputs,
                            );
                        }
                    } else {
                        let mut sub_off = 0usize;
                        while sub_off < tile_rows {
                            let sub_len = (tile_rows - sub_off).min(sub_tile);
                            let sub_out = &mut tile_out
                                [sub_off * num_outputs..(sub_off + sub_len) * num_outputs];
                            for b in 0..batch_len {
                                let t = t_idx + b;
                                let arr_ref = &pt[t];
                                let lv = trees[t].leaf_values();
                                if num_outputs == 1 {
                                    eval_oblivious_cm_scalar(
                                        arr_ref,
                                        lv,
                                        matrix,
                                        row_start + sub_off,
                                        sub_out,
                                    );
                                } else if is_vector {
                                    eval_oblivious_cm_vector(
                                        arr_ref,
                                        lv,
                                        matrix,
                                        row_start + sub_off,
                                        sub_out,
                                        num_outputs,
                                    );
                                } else {
                                    eval_oblivious_cm_multi_channel(
                                        arr_ref,
                                        lv,
                                        matrix,
                                        row_start + sub_off,
                                        sub_out,
                                        num_outputs,
                                        t % num_outputs,
                                    );
                                }
                            }
                            sub_off += sub_len;
                        }
                    }
                    t_idx += batch_len;
                }
            }
        } else {
            let mut batch_arrs = [ObliviousTreeF32::empty(); OBLIVIOUS_AVX2_TREE_BATCH];
            let mut batch_idx = [0usize; OBLIVIOUS_AVX2_TREE_BATCH];
            let mut t_idx = 0usize;
            while t_idx < trees.len() {
                if trees[t_idx].depth() == 0 {
                    eval_oblivious_tree_tile_portable(
                        &trees[t_idx],
                        matrix,
                        row_start,
                        tile_out,
                        num_outputs,
                        t_idx % num_outputs,
                    );
                    t_idx += 1;
                    continue;
                }
                let mut batch_len = 0usize;
                let mut batch_bytes = 0usize;
                while batch_len < OBLIVIOUS_AVX2_TREE_BATCH && t_idx + batch_len < trees.len() {
                    let t = t_idx + batch_len;
                    let tree = &trees[t];
                    if tree.depth() == 0 {
                        break;
                    }
                    let next_bytes =
                        oblivious_tree_active_bytes(tree, core::mem::size_of::<ObliviousTreeF32>());
                    if batch_len > 0
                        && batch_bytes.saturating_add(next_bytes) > L1D_TREE_BATCH_BUDGET_BYTES
                    {
                        break;
                    }
                    batch_arrs[batch_len].load_from_oblivious(tree);
                    batch_idx[batch_len] = t;
                    batch_bytes = batch_bytes.saturating_add(next_bytes);
                    batch_len += 1;
                }
                if batch_len == 1 || tile_rows <= sub_tile {
                    for b in 0..batch_len {
                        let t = batch_idx[b];
                        let arr_ref = &batch_arrs[b];
                        let lv = trees[t].leaf_values();
                        if num_outputs == 1 {
                            eval_oblivious_cm_scalar(arr_ref, lv, matrix, row_start, tile_out);
                        } else if is_vector {
                            eval_oblivious_cm_vector(
                                arr_ref,
                                lv,
                                matrix,
                                row_start,
                                tile_out,
                                num_outputs,
                            );
                        } else {
                            eval_oblivious_cm_multi_channel(
                                arr_ref,
                                lv,
                                matrix,
                                row_start,
                                tile_out,
                                num_outputs,
                                t % num_outputs,
                            );
                        }
                    }
                } else {
                    let mut sub_off = 0usize;
                    while sub_off < tile_rows {
                        let sub_len = (tile_rows - sub_off).min(sub_tile);
                        let sub_out =
                            &mut tile_out[sub_off * num_outputs..(sub_off + sub_len) * num_outputs];
                        for b in 0..batch_len {
                            let t = batch_idx[b];
                            let arr_ref = &batch_arrs[b];
                            let lv = trees[t].leaf_values();
                            if num_outputs == 1 {
                                eval_oblivious_cm_scalar(
                                    arr_ref,
                                    lv,
                                    matrix,
                                    row_start + sub_off,
                                    sub_out,
                                );
                            } else if is_vector {
                                eval_oblivious_cm_vector(
                                    arr_ref,
                                    lv,
                                    matrix,
                                    row_start + sub_off,
                                    sub_out,
                                    num_outputs,
                                );
                            } else {
                                eval_oblivious_cm_multi_channel(
                                    arr_ref,
                                    lv,
                                    matrix,
                                    row_start + sub_off,
                                    sub_out,
                                    num_outputs,
                                    t % num_outputs,
                                );
                            }
                        }
                        sub_off += sub_len;
                    }
                }
                t_idx += batch_len;
            }
        }
        if !raw_margin {
            if num_outputs == 1 {
                apply_post_transform_scalar(post_transform, tile_out);
            } else {
                for row_slice in tile_out.chunks_exact_mut(num_outputs) {
                    apply_post_transform_row(post_transform, row_slice);
                }
            }
        }
        return true;
    }

    false
}

// ============================================================================
// predict_leaf_matrix 16x16 In-Register u32 Transpose (FlatTree & ObliviousTree)
// ============================================================================

#[inline]
#[target_feature(enable = "avx512f,avx512dq,avx512vl")]
#[allow(unsafe_code)]
unsafe fn eval_16_flat_lids<const MIXED_DEF: bool>(
    tables: &ArrayTables512,
    slot_lids: &[u32; ARRAY_TREE_MAX_LEAVES],
    depth: usize,
    base: *const f32,
    row_offsets: __m512i,
) -> __m512i {
    let slots = match depth {
        // SAFETY: Caller verified `16 * n_cols <= i32::MAX`, `base` covers 16 rows, feature bounds hold.
        1 => unsafe { tables.eval_16_leaves::<1, MIXED_DEF>(base, row_offsets) },
        // SAFETY: Same contract.
        2 => unsafe { tables.eval_16_leaves::<2, MIXED_DEF>(base, row_offsets) },
        // SAFETY: Same contract.
        3 => unsafe { tables.eval_16_leaves::<3, MIXED_DEF>(base, row_offsets) },
        // SAFETY: Same contract.
        4 => unsafe { tables.eval_16_leaves::<4, MIXED_DEF>(base, row_offsets) },
        // SAFETY: Same contract.
        5 => unsafe { tables.eval_16_leaves::<5, MIXED_DEF>(base, row_offsets) },
        // SAFETY: Same contract.
        _ => unsafe { tables.eval_16_leaves::<6, MIXED_DEF>(base, row_offsets) },
    };
    let lid_ptr = slot_lids.as_ptr().cast::<i32>();
    // SAFETY: Every lane of `slots` is masked to `0..(1 << depth) <= 64 == slot_lids.len()`.
    unsafe { gather_u32x16(slots, lid_ptr) }
}

#[inline]
#[target_feature(enable = "avx512f,avx512dq,avx512vl")]
#[allow(unsafe_code)]
unsafe fn eval_tail_flat_lids<const MIXED_DEF: bool>(
    tables: &ArrayTables512,
    slot_lids: &[u32; ARRAY_TREE_MAX_LEAVES],
    depth: usize,
    base: *const f32,
    row_offsets: __m512i,
    k_tail: __mmask16,
) -> __m512i {
    let slots = match depth {
        // SAFETY: `k_tail` enables strictly lanes `0..rem` within `base`'s live slice.
        1 => unsafe { tables.eval_tail_leaves::<1, MIXED_DEF>(base, row_offsets, k_tail) },
        // SAFETY: Same contract.
        2 => unsafe { tables.eval_tail_leaves::<2, MIXED_DEF>(base, row_offsets, k_tail) },
        // SAFETY: Same contract.
        3 => unsafe { tables.eval_tail_leaves::<3, MIXED_DEF>(base, row_offsets, k_tail) },
        // SAFETY: Same contract.
        4 => unsafe { tables.eval_tail_leaves::<4, MIXED_DEF>(base, row_offsets, k_tail) },
        // SAFETY: Same contract.
        5 => unsafe { tables.eval_tail_leaves::<5, MIXED_DEF>(base, row_offsets, k_tail) },
        // SAFETY: Same contract.
        _ => unsafe { tables.eval_tail_leaves::<6, MIXED_DEF>(base, row_offsets, k_tail) },
    };
    let lid_ptr = slot_lids.as_ptr().cast::<i32>();
    // SAFETY: `k_tail` enables strictly lanes `0..rem` indexing `slot_lids[0..64]`.
    unsafe { mask_gather_u32x16(k_tail, slots, lid_ptr) }
}

#[target_feature(enable = "avx512f,avx512dq,avx512vl")]
#[inline(never)]
#[allow(unsafe_code, clippy::too_many_arguments)]
unsafe fn eval_rm_leaf_batch_flat_impl<const MIXED_DEF: bool>(
    arrs: &[FlatArrayTreeF32; 16],
    slot_lids: &[[u32; ARRAY_TREE_MAX_LEAVES]; 16],
    depths: &[usize; 16],
    batch_len: usize,
    data: &[f32],
    n_cols: usize,
    row_start: usize,
    chunk_leaves: &mut [u32],
    num_trees: usize,
    tree_col_start: usize,
) {
    let chunk_rows = chunk_leaves.len() / num_trees;
    let tile_data = &data[row_start * n_cols..(row_start + chunk_rows) * n_cols];
    let tile_ptr = tile_data.as_ptr();
    let row_offsets = row_offsets_16(n_cols);
    let zero = _mm512_setzero_si512();

    let tables: [ArrayTables512; 16] = core::array::from_fn(|b| {
        if b < batch_len {
            match depths[b] {
                1 => ArrayTables512::load::<1, MIXED_DEF>(&arrs[b], row_offsets),
                2 => ArrayTables512::load::<2, MIXED_DEF>(&arrs[b], row_offsets),
                3 => ArrayTables512::load::<3, MIXED_DEF>(&arrs[b], row_offsets),
                4 => ArrayTables512::load::<4, MIXED_DEF>(&arrs[b], row_offsets),
                5 => ArrayTables512::load::<5, MIXED_DEF>(&arrs[b], row_offsets),
                _ => ArrayTables512::load::<6, MIXED_DEF>(&arrs[b], row_offsets),
            }
        } else {
            ArrayTables512::load::<1, false>(&arrs[0], row_offsets)
        }
    });

    let mut lr = 0usize;
    let mut row_off = 0usize;
    while lr + 16 <= chunk_rows {
        // SAFETY: `row_off + 16 * n_cols <= tile_data.len()`.
        let base = unsafe { tile_ptr.add(row_off) };
        let mut cols = [zero; 16];
        for b in 0..batch_len {
            // SAFETY: Caller verified `16 * n_cols <= i32::MAX` and feature bounds.
            cols[b] = unsafe {
                eval_16_flat_lids::<MIXED_DEF>(
                    &tables[b],
                    &slot_lids[b],
                    depths[b],
                    base,
                    row_offsets,
                )
            };
        }
        transpose_u32_16x16(&mut cols);
        store_transposed_leaf_rows_unmasked(
            &cols,
            16,
            batch_len,
            chunk_leaves,
            lr,
            num_trees,
            tree_col_start,
        );
        lr += 16;
        row_off += 16 * n_cols;
    }
    let rem = chunk_rows - lr;
    if rem > 0 {
        let k_tail: __mmask16 = (1u16 << rem) - 1;
        // SAFETY: `row_off + rem * n_cols <= tile_data.len()`.
        let base = unsafe { tile_ptr.add(row_off) };
        let mut cols = [zero; 16];
        for b in 0..batch_len {
            // SAFETY: `k_tail` enables strictly lanes `0..rem`.
            cols[b] = unsafe {
                eval_tail_flat_lids::<MIXED_DEF>(
                    &tables[b],
                    &slot_lids[b],
                    depths[b],
                    base,
                    row_offsets,
                    k_tail,
                )
            };
        }
        transpose_u32_16x16(&mut cols);
        store_transposed_leaf_rows_unmasked(
            &cols,
            rem,
            batch_len,
            chunk_leaves,
            lr,
            num_trees,
            tree_col_start,
        );
    }
}

#[allow(unsafe_code, clippy::too_many_arguments)]
pub(super) fn eval_rm_leaf_batch_flat(
    arrs: &[FlatArrayTreeF32; 16],
    slot_lids: &[[u32; ARRAY_TREE_MAX_LEAVES]; 16],
    depths: &[usize; 16],
    batch_len: usize,
    any_default_right: bool,
    data: &[f32],
    n_cols: usize,
    row_start: usize,
    chunk_leaves: &mut [u32],
    num_trees: usize,
    tree_col_start: usize,
) {
    assert!(is_avx512_available());
    assert!((1..=16).contains(&batch_len));
    assert!(
        num_trees >= 1
            && tree_col_start + batch_len <= num_trees
            && chunk_leaves.len().is_multiple_of(num_trees)
    );
    assert!(n_cols <= AVX512_MAX_GATHER_COLS);
    let chunk_rows = chunk_leaves.len() / num_trees;
    assert!(
        row_start
            .checked_add(chunk_rows)
            .and_then(|end| end.checked_mul(n_cols))
            .is_some_and(|n| n <= data.len())
    );
    for &d in &depths[..batch_len] {
        assert!((1..=ARRAY_TREE_MAX_DEPTH).contains(&d));
    }
    if any_default_right {
        // SAFETY: Runtime AVX-512 support and all bounds verified above.
        unsafe {
            eval_rm_leaf_batch_flat_impl::<true>(
                arrs,
                slot_lids,
                depths,
                batch_len,
                data,
                n_cols,
                row_start,
                chunk_leaves,
                num_trees,
                tree_col_start,
            );
        }
    } else {
        // SAFETY: Runtime AVX-512 support and all bounds verified above.
        unsafe {
            eval_rm_leaf_batch_flat_impl::<false>(
                arrs,
                slot_lids,
                depths,
                batch_len,
                data,
                n_cols,
                row_start,
                chunk_leaves,
                num_trees,
                tree_col_start,
            );
        }
    }
}

// ============================================================================
// predict_leaf_matrix Hybrid Top-6 (d > 6) AVX-512 Evaluators
// ============================================================================

#[target_feature(enable = "avx512f,avx512dq,avx512vl")]
#[inline(never)]
#[allow(unsafe_code, clippy::too_many_arguments)]
unsafe fn eval_hybrid_dense_compact_leaf_ids<const MIXED_DEF: bool, const NO_NAN: bool>(
    arr: &FlatArrayTreeF32,
    cont_nodes: &[u32; ARRAY_TREE_MAX_LEAVES],
    compact: &[CompactNodeF32],
    data: &[f32],
    n_cols: usize,
    row_start: usize,
    chunk_leaves: &mut [u32],
    num_trees: usize,
    tree_col: usize,
) {
    let chunk_rows = chunk_leaves.len() / num_trees;
    let tile_data = &data[row_start * n_cols..(row_start + chunk_rows) * n_cols];
    let tile_ptr = tile_data.as_ptr();
    let row_offsets = row_offsets_16(n_cols);
    let tables = ArrayTables512::load::<6, MIXED_DEF>(arr, row_offsets);
    let mut slots = [0u32; 16];

    let mut lr = 0usize;
    let mut row_off = 0usize;
    while lr + 16 <= chunk_rows {
        // SAFETY: `row_off + 16 * n_cols <= tile_data.len()`.
        let base = unsafe { tile_ptr.add(row_off) };
        // SAFETY: Caller verified `16 * n_cols <= i32::MAX` and `arr.features < n_cols`.
        let leaf_slots = unsafe { tables.eval_16_leaves::<6, MIXED_DEF>(base, row_offsets) };
        storeu_u32x16(&mut slots, leaf_slots);
        // SAFETY: `base` covers `16 * n_cols` live `f32` elements inside `tile_data`.
        let ptrs = unsafe { contiguous_row_ptrs16(base, n_cols) };
        let node_ids: [usize; 16] =
            core::array::from_fn(|k| cont_nodes[slots[k] as usize] as usize);
        // SAFETY: Every `cont_nodes[0..64]` is a validated internal node `< compact.len()`.
        let lids = unsafe { finish_compact_16_leaf_ids::<NO_NAN, true>(compact, node_ids, ptrs) };
        for (k, &lid) in lids.iter().enumerate() {
            chunk_leaves[(lr + k) * num_trees + tree_col] = lid;
        }
        lr += 16;
        row_off += 16 * n_cols;
    }
    let rem = chunk_rows - lr;
    if rem > 0 {
        let k_tail: __mmask16 = (1u16 << rem) - 1;
        // SAFETY: `row_off + rem * n_cols <= tile_data.len()`.
        let base = unsafe { tile_ptr.add(row_off) };
        // SAFETY: `k_tail` enables strictly lanes `0..rem` within `tile_data[row_off..]`.
        let leaf_slots =
            unsafe { tables.eval_tail_leaves::<6, MIXED_DEF>(base, row_offsets, k_tail) };
        storeu_u32x16(&mut slots, leaf_slots);
        let mut ti = 0usize;
        if rem >= 8 {
            // SAFETY: `rem >= 8` guarantees `base` covers `8 * n_cols` live `f32`s.
            let ptrs8 = unsafe { contiguous_row_ptrs8(base, n_cols) };
            let ids8: [usize; 8] = core::array::from_fn(|k| cont_nodes[slots[k] as usize] as usize);
            // SAFETY: Every `cont_nodes[0..64]` is a validated internal node `< compact.len()`.
            let lids8 = unsafe { finish_compact_8_leaf_ids::<NO_NAN, true>(compact, ids8, ptrs8) };
            for (k, &lid) in lids8.iter().enumerate() {
                chunk_leaves[(lr + k) * num_trees + tree_col] = lid;
            }
            ti = 8;
        }
        while ti < rem {
            // SAFETY: `ti < rem`, so `base.add(ti * n_cols)` covers `n_cols` live `f32`s.
            let row_ptr = unsafe { base.add(ti * n_cols) };
            // SAFETY: `cont_nodes[slots[ti]]` is a validated node `< compact.len()`.
            let lid = unsafe {
                finish_compact_1_leaf_id::<NO_NAN>(
                    compact,
                    cont_nodes[slots[ti] as usize] as usize,
                    row_ptr,
                )
            };
            chunk_leaves[(lr + ti) * num_trees + tree_col] = lid;
            ti += 1;
        }
    }
}

#[target_feature(enable = "avx512f,avx512dq,avx512vl")]
#[inline(never)]
#[allow(unsafe_code, clippy::too_many_arguments)]
unsafe fn eval_hybrid_mostly_dense_compact_leaf_ids<const MIXED_DEF: bool, const NO_NAN: bool>(
    arr: &FlatArrayTreeF32,
    cont_nodes: &[u32; ARRAY_TREE_MAX_LEAVES],
    slot_lids: &[u32; ARRAY_TREE_MAX_LEAVES],
    cont_mask: u64,
    compact: &[CompactNodeF32],
    data: &[f32],
    n_cols: usize,
    row_start: usize,
    chunk_leaves: &mut [u32],
    num_trees: usize,
    tree_col: usize,
) {
    let chunk_rows = chunk_leaves.len() / num_trees;
    let tile_data = &data[row_start * n_cols..(row_start + chunk_rows) * n_cols];
    let tile_ptr = tile_data.as_ptr();
    let lid_ptr = slot_lids.as_ptr().cast::<i32>();
    let row_offsets = row_offsets_16(n_cols);
    let tables = ArrayTables512::load::<6, MIXED_DEF>(arr, row_offsets);
    let mut slots = [0u32; 16];
    let mut tmp_lids = [0u32; 16];

    let mut lr = 0usize;
    let mut row_off = 0usize;
    while lr + 16 <= chunk_rows {
        // SAFETY: `row_off + 16 * n_cols <= tile_data.len()`.
        let base = unsafe { tile_ptr.add(row_off) };
        // SAFETY: Caller verified `16 * n_cols <= i32::MAX` and `arr.features < n_cols`.
        let leaf_slots = unsafe { tables.eval_16_leaves::<6, MIXED_DEF>(base, row_offsets) };
        storeu_u32x16(&mut slots, leaf_slots);
        if !any_cont_u32x16(cont_mask, &slots) {
            // SAFETY: All 16 lanes are masked to `0..64 == slot_lids.len()`.
            let gl = unsafe { gather_u32x16(leaf_slots, lid_ptr) };
            storeu_u32x16(&mut tmp_lids, gl);
            for (k, &lid) in tmp_lids.iter().enumerate() {
                chunk_leaves[(lr + k) * num_trees + tree_col] = lid;
            }
        } else {
            // SAFETY: `base` covers `16 * n_cols` live `f32` elements inside `tile_data`.
            let ptrs = unsafe { contiguous_row_ptrs16(base, n_cols) };
            let node_ids: [usize; 16] =
                core::array::from_fn(|k| cont_nodes[slots[k] as usize] as usize);
            // SAFETY: Every `cont_nodes[0..64]` is a validated node `< compact.len()`.
            let lids =
                unsafe { finish_compact_16_leaf_ids::<NO_NAN, false>(compact, node_ids, ptrs) };
            for (k, &lid) in lids.iter().enumerate() {
                chunk_leaves[(lr + k) * num_trees + tree_col] = lid;
            }
        }
        lr += 16;
        row_off += 16 * n_cols;
    }
    let rem = chunk_rows - lr;
    if rem > 0 {
        let k_tail: __mmask16 = (1u16 << rem) - 1;
        // SAFETY: `row_off + rem * n_cols <= tile_data.len()`.
        let base = unsafe { tile_ptr.add(row_off) };
        // SAFETY: `k_tail` enables strictly lanes `0..rem` within `tile_data[row_off..]`.
        let leaf_slots =
            unsafe { tables.eval_tail_leaves::<6, MIXED_DEF>(base, row_offsets, k_tail) };
        storeu_u32x16(&mut slots, leaf_slots);
        if !any_cont_u32x16_prefix(cont_mask, &slots, rem) {
            for (ti, &s) in slots[..rem].iter().enumerate() {
                chunk_leaves[(lr + ti) * num_trees + tree_col] = slot_lids[s as usize];
            }
        } else {
            for (ti, &s) in slots[..rem].iter().enumerate() {
                let slot = s as usize;
                let lid = if ((cont_mask >> slot) & 1) == 0 {
                    slot_lids[slot]
                } else {
                    // SAFETY: `ti < rem`, so `base.add(ti * n_cols)` covers `n_cols` live `f32`s.
                    let row_ptr = unsafe { base.add(ti * n_cols) };
                    // SAFETY: `cont_nodes[slot]` is a validated node `< compact.len()`.
                    unsafe {
                        finish_compact_1_leaf_id::<NO_NAN>(
                            compact,
                            cont_nodes[slot] as usize,
                            row_ptr,
                        )
                    }
                };
                chunk_leaves[(lr + ti) * num_trees + tree_col] = lid;
            }
        }
    }
}

#[target_feature(enable = "avx512f,avx512dq,avx512vl")]
#[inline(never)]
#[allow(unsafe_code, clippy::too_many_arguments)]
unsafe fn eval_hybrid_sparse_compact_leaf_ids<const MIXED_DEF: bool, const NO_NAN: bool>(
    arr: &FlatArrayTreeF32,
    cont_nodes: &[u32; ARRAY_TREE_MAX_LEAVES],
    slot_lids: &[u32; ARRAY_TREE_MAX_LEAVES],
    cont_mask: u64,
    compact: &[CompactNodeF32],
    data: &[f32],
    n_cols: usize,
    row_start: usize,
    chunk_leaves: &mut [u32],
    num_trees: usize,
    tree_col: usize,
    tile_lids: &mut [u32; HYBRID_SUB_TILE],
    tail_rows: &mut [u16; HYBRID_SUB_TILE],
    tail_nodes: &mut [u32; HYBRID_SUB_TILE],
) {
    const MASK: usize = HYBRID_SUB_TILE - 1;
    let chunk_rows = chunk_leaves.len() / num_trees;
    let tile_data = &data[row_start * n_cols..(row_start + chunk_rows) * n_cols];
    let row_offsets = row_offsets_16(n_cols);
    let tables = ArrayTables512::load::<6, MIXED_DEF>(arr, row_offsets);
    let lid_ptr = slot_lids.as_ptr().cast::<i32>();
    let mut slots = [0u32; 16];

    let mut sub_off = 0usize;
    while sub_off < chunk_rows {
        let sub_len = (chunk_rows - sub_off).min(HYBRID_SUB_TILE);
        let sub_data = &tile_data[sub_off * n_cols..(sub_off + sub_len) * n_cols];
        let sub_ptr = sub_data.as_ptr();
        let mut tail_count = 0usize;
        let mut lr = 0usize;
        let mut row_off = 0usize;

        while lr + 16 <= sub_len {
            // SAFETY: `row_off + 16 * n_cols <= sub_data.len()`.
            let base = unsafe { sub_ptr.add(row_off) };
            // SAFETY: Caller verified `16 * n_cols <= i32::MAX` and `arr.features < n_cols`.
            let leaf_slots = unsafe { tables.eval_16_leaves::<6, MIXED_DEF>(base, row_offsets) };
            storeu_u32x16(&mut slots, leaf_slots);
            if !any_cont_u32x16(cont_mask, &slots) {
                // SAFETY: Every lane of `leaf_slots` is masked to `0..64`.
                let gl = unsafe { gather_u32x16(leaf_slots, lid_ptr) };
                storeu_u32x16((&mut tile_lids[lr..lr + 16]).try_into().unwrap(), gl);
            } else {
                for (lane, &s) in slots.iter().enumerate() {
                    let slot = s as usize;
                    tile_lids[lr + lane] = slot_lids[slot];
                    let is_cont = ((cont_mask >> slot) & 1) as usize;
                    tail_rows[tail_count & MASK] = (lr + lane) as u16;
                    tail_nodes[tail_count & MASK] = cont_nodes[slot];
                    tail_count += is_cont;
                }
            }
            lr += 16;
            row_off += 16 * n_cols;
        }
        let rem = sub_len - lr;
        if rem > 0 {
            let k_tail: __mmask16 = (1u16 << rem) - 1;
            // SAFETY: `row_off + rem * n_cols <= sub_data.len()`.
            let base = unsafe { sub_ptr.add(row_off) };
            // SAFETY: `k_tail` enables strictly lanes `0..rem` within `sub_data[row_off..]`.
            let leaf_slots =
                unsafe { tables.eval_tail_leaves::<6, MIXED_DEF>(base, row_offsets, k_tail) };
            storeu_u32x16(&mut slots, leaf_slots);
            for (lane, &s) in slots[..rem].iter().enumerate() {
                let slot = s as usize;
                tile_lids[lr + lane] = slot_lids[slot];
                let is_cont = ((cont_mask >> slot) & 1) as usize;
                tail_rows[tail_count & MASK] = (lr + lane) as u16;
                tail_nodes[tail_count & MASK] = cont_nodes[slot];
                tail_count += is_cont;
            }
        }

        let mut ti = 0usize;
        while ti + 16 <= tail_count {
            let local_rows: [usize; 16] = core::array::from_fn(|k| tail_rows[ti + k] as usize);
            let node_ids: [usize; 16] = core::array::from_fn(|k| tail_nodes[ti + k] as usize);
            let row_ptrs: [*const f32; 16] = core::array::from_fn(|k| {
                // SAFETY: Every compacted `local_rows[k] < sub_len`.
                unsafe { sub_ptr.add(local_rows[k] * n_cols) }
            });
            // SAFETY: Every compacted `node_ids[k]` is a validated internal node `< compact.len()`.
            let lids =
                unsafe { finish_compact_16_leaf_ids::<NO_NAN, true>(compact, node_ids, row_ptrs) };
            for k in 0..16 {
                tile_lids[local_rows[k] & MASK] = lids[k];
            }
            ti += 16;
        }
        if ti + 8 <= tail_count {
            let local_rows: [usize; 8] = core::array::from_fn(|k| tail_rows[ti + k] as usize);
            let node_ids: [usize; 8] = core::array::from_fn(|k| tail_nodes[ti + k] as usize);
            let row_ptrs: [*const f32; 8] = core::array::from_fn(|k| {
                // SAFETY: Every compacted `local_rows[k] < sub_len`.
                unsafe { sub_ptr.add(local_rows[k] * n_cols) }
            });
            // SAFETY: Every compacted `node_ids[k]` is a validated internal node `< compact.len()`.
            let lids =
                unsafe { finish_compact_8_leaf_ids::<NO_NAN, true>(compact, node_ids, row_ptrs) };
            for k in 0..8 {
                tile_lids[local_rows[k] & MASK] = lids[k];
            }
            ti += 8;
        }
        if ti + 4 <= tail_count {
            let local_rows: [usize; 4] = core::array::from_fn(|k| tail_rows[ti + k] as usize);
            let node_ids: [usize; 4] = core::array::from_fn(|k| tail_nodes[ti + k] as usize);
            let row_ptrs: [*const f32; 4] = core::array::from_fn(|k| {
                // SAFETY: Every compacted `local_rows[k] < sub_len`.
                unsafe { sub_ptr.add(local_rows[k] * n_cols) }
            });
            // SAFETY: Every compacted `node_ids[k]` is a validated internal node `< compact.len()`.
            let lids =
                unsafe { finish_compact_4_leaf_ids::<NO_NAN, true>(compact, node_ids, row_ptrs) };
            for k in 0..4 {
                tile_lids[local_rows[k] & MASK] = lids[k];
            }
            ti += 4;
        }
        while ti < tail_count {
            let r = tail_rows[ti] as usize;
            // SAFETY: `r < sub_len`.
            let row_ptr = unsafe { sub_ptr.add(r * n_cols) };
            // SAFETY: `tail_nodes[ti]` is a validated internal node `< compact.len()`.
            let lid = unsafe {
                finish_compact_1_leaf_id::<NO_NAN>(compact, tail_nodes[ti] as usize, row_ptr)
            };
            tile_lids[r & MASK] = lid;
            ti += 1;
        }

        for (i, &lid) in tile_lids[..sub_len].iter().enumerate() {
            chunk_leaves[(sub_off + i) * num_trees + tree_col] = lid;
        }
        sub_off += sub_len;
    }
}

#[target_feature(enable = "avx512f,avx512dq,avx512vl")]
#[inline(never)]
#[allow(unsafe_code, clippy::too_many_arguments)]
unsafe fn eval_hybrid_dense_treenode_leaf_ids<
    const MIXED_DEF: bool,
    const TAIL_CMP: u8,
    const NO_NAN: bool,
>(
    arr: &FlatArrayTreeF32,
    cont_nodes: &[u32; ARRAY_TREE_MAX_LEAVES],
    nodes: &[TreeNode],
    data: &[f32],
    n_cols: usize,
    row_start: usize,
    chunk_leaves: &mut [u32],
    num_trees: usize,
    tree_col: usize,
) {
    let chunk_rows = chunk_leaves.len() / num_trees;
    let tile_data = &data[row_start * n_cols..(row_start + chunk_rows) * n_cols];
    let tile_ptr = tile_data.as_ptr();
    let row_offsets = row_offsets_16(n_cols);
    let tables = ArrayTables512::load::<6, MIXED_DEF>(arr, row_offsets);
    let mut slots = [0u32; 16];

    let mut lr = 0usize;
    let mut row_off = 0usize;
    while lr + 16 <= chunk_rows {
        // SAFETY: `row_off + 16 * n_cols <= tile_data.len()`.
        let base = unsafe { tile_ptr.add(row_off) };
        // SAFETY: Caller verified `16 * n_cols <= i32::MAX` and `arr.features < n_cols`.
        let leaf_slots = unsafe { tables.eval_16_leaves::<6, MIXED_DEF>(base, row_offsets) };
        storeu_u32x16(&mut slots, leaf_slots);
        // SAFETY: `base` covers `16 * n_cols` live `f32`s.
        let ptrs = unsafe { contiguous_row_ptrs16(base, n_cols) };
        let ids: [usize; 16] = core::array::from_fn(|k| cont_nodes[slots[k] as usize] as usize);
        // SAFETY: Validated internal nodes `< nodes.len()`.
        let leaves = unsafe {
            finish_f32_16_leaf_nodes_rows_mode::<TAIL_CMP, true, NO_NAN>(nodes, ids, ptrs)
        };
        for (k, leaf) in leaves.iter().enumerate() {
            chunk_leaves[(lr + k) * num_trees + tree_col] = leaf.leaf_id();
        }
        lr += 16;
        row_off += 16 * n_cols;
    }
    let rem = chunk_rows - lr;
    if rem > 0 {
        let k_tail: __mmask16 = (1u16 << rem) - 1;
        // SAFETY: `row_off + rem * n_cols <= tile_data.len()`.
        let base = unsafe { tile_ptr.add(row_off) };
        // SAFETY: `k_tail` enables strictly lanes `0..rem`.
        let leaf_slots =
            unsafe { tables.eval_tail_leaves::<6, MIXED_DEF>(base, row_offsets, k_tail) };
        storeu_u32x16(&mut slots, leaf_slots);
        let mut ti = 0usize;
        if rem >= 8 {
            // SAFETY: `rem >= 8` guarantees `base` covers `8 * n_cols` live `f32`s.
            let ptrs8 = unsafe { contiguous_row_ptrs8(base, n_cols) };
            let ids8: [usize; 8] = core::array::from_fn(|k| cont_nodes[slots[k] as usize] as usize);
            // SAFETY: Validated internal nodes `< nodes.len()`.
            let leaves8 = unsafe {
                finish_f32_8_leaf_nodes_rows_mode::<TAIL_CMP, true, NO_NAN>(nodes, ids8, ptrs8)
            };
            for (k, leaf) in leaves8.iter().enumerate() {
                chunk_leaves[(lr + k) * num_trees + tree_col] = leaf.leaf_id();
            }
            ti = 8;
        }
        while ti < rem {
            // SAFETY: `ti < rem`.
            let row_ptr = unsafe { base.add(ti * n_cols) };
            // SAFETY: Validated internal node `< nodes.len()`.
            let leaf = unsafe {
                finish_f32_1_leaf_node_from_internal_mode::<TAIL_CMP, NO_NAN>(
                    nodes,
                    cont_nodes[slots[ti] as usize] as usize,
                    row_ptr,
                )
            };
            chunk_leaves[(lr + ti) * num_trees + tree_col] = leaf.leaf_id();
            ti += 1;
        }
    }
}

#[target_feature(enable = "avx512f,avx512dq,avx512vl")]
#[inline(never)]
#[allow(unsafe_code, clippy::too_many_arguments)]
unsafe fn eval_hybrid_sparse_treenode_leaf_ids<
    const MIXED_DEF: bool,
    const TAIL_CMP: u8,
    const NO_NAN: bool,
>(
    arr: &FlatArrayTreeF32,
    cont_nodes: &[u32; ARRAY_TREE_MAX_LEAVES],
    slot_lids: &[u32; ARRAY_TREE_MAX_LEAVES],
    cont_mask: u64,
    nodes: &[TreeNode],
    data: &[f32],
    n_cols: usize,
    row_start: usize,
    chunk_leaves: &mut [u32],
    num_trees: usize,
    tree_col: usize,
    tile_lids: &mut [u32; HYBRID_SUB_TILE],
    tail_rows: &mut [u16; HYBRID_SUB_TILE],
    tail_nodes: &mut [u32; HYBRID_SUB_TILE],
) {
    const MASK: usize = HYBRID_SUB_TILE - 1;
    let chunk_rows = chunk_leaves.len() / num_trees;
    let tile_data = &data[row_start * n_cols..(row_start + chunk_rows) * n_cols];
    let row_offsets = row_offsets_16(n_cols);
    let tables = ArrayTables512::load::<6, MIXED_DEF>(arr, row_offsets);
    let lid_ptr = slot_lids.as_ptr().cast::<i32>();
    let mut slots = [0u32; 16];

    let mut sub_off = 0usize;
    while sub_off < chunk_rows {
        let sub_len = (chunk_rows - sub_off).min(HYBRID_SUB_TILE);
        let sub_data = &tile_data[sub_off * n_cols..(sub_off + sub_len) * n_cols];
        let sub_ptr = sub_data.as_ptr();
        let mut tail_count = 0usize;
        let mut lr = 0usize;
        let mut row_off = 0usize;

        while lr + 16 <= sub_len {
            // SAFETY: `row_off + 16 * n_cols <= sub_data.len()`.
            let base = unsafe { sub_ptr.add(row_off) };
            // SAFETY: Caller verified `16 * n_cols <= i32::MAX` and `arr.features < n_cols`.
            let leaf_slots = unsafe { tables.eval_16_leaves::<6, MIXED_DEF>(base, row_offsets) };
            storeu_u32x16(&mut slots, leaf_slots);
            if !any_cont_u32x16(cont_mask, &slots) {
                // SAFETY: Every lane of `leaf_slots` is masked to `0..64`.
                let gl = unsafe { gather_u32x16(leaf_slots, lid_ptr) };
                storeu_u32x16((&mut tile_lids[lr..lr + 16]).try_into().unwrap(), gl);
            } else {
                for (lane, &s) in slots.iter().enumerate() {
                    let slot = s as usize;
                    tile_lids[lr + lane] = slot_lids[slot];
                    let is_cont = ((cont_mask >> slot) & 1) as usize;
                    tail_rows[tail_count & MASK] = (lr + lane) as u16;
                    tail_nodes[tail_count & MASK] = cont_nodes[slot];
                    tail_count += is_cont;
                }
            }
            lr += 16;
            row_off += 16 * n_cols;
        }
        let rem = sub_len - lr;
        if rem > 0 {
            let k_tail: __mmask16 = (1u16 << rem) - 1;
            // SAFETY: `row_off + rem * n_cols <= sub_data.len()`.
            let base = unsafe { sub_ptr.add(row_off) };
            // SAFETY: `k_tail` enables strictly lanes `0..rem`.
            let leaf_slots =
                unsafe { tables.eval_tail_leaves::<6, MIXED_DEF>(base, row_offsets, k_tail) };
            storeu_u32x16(&mut slots, leaf_slots);
            for (lane, &s) in slots[..rem].iter().enumerate() {
                let slot = s as usize;
                tile_lids[lr + lane] = slot_lids[slot];
                let is_cont = ((cont_mask >> slot) & 1) as usize;
                tail_rows[tail_count & MASK] = (lr + lane) as u16;
                tail_nodes[tail_count & MASK] = cont_nodes[slot];
                tail_count += is_cont;
            }
        }

        let mut ti = 0usize;
        while ti + 16 <= tail_count {
            let local_rows: [usize; 16] = core::array::from_fn(|k| tail_rows[ti + k] as usize);
            let node_ids: [usize; 16] = core::array::from_fn(|k| tail_nodes[ti + k] as usize);
            let row_ptrs: [*const f32; 16] = core::array::from_fn(|k| {
                // SAFETY: Every compacted `local_rows[k] < sub_len`.
                unsafe { sub_ptr.add(local_rows[k] * n_cols) }
            });
            // SAFETY: Validated internal nodes `< nodes.len()`.
            let leaves = unsafe {
                finish_f32_16_leaf_nodes_rows_mode::<TAIL_CMP, true, NO_NAN>(
                    nodes, node_ids, row_ptrs,
                )
            };
            for k in 0..16 {
                tile_lids[local_rows[k] & MASK] = leaves[k].leaf_id();
            }
            ti += 16;
        }
        if ti + 8 <= tail_count {
            let local_rows: [usize; 8] = core::array::from_fn(|k| tail_rows[ti + k] as usize);
            let node_ids: [usize; 8] = core::array::from_fn(|k| tail_nodes[ti + k] as usize);
            let row_ptrs: [*const f32; 8] = core::array::from_fn(|k| {
                // SAFETY: Every compacted `local_rows[k] < sub_len`.
                unsafe { sub_ptr.add(local_rows[k] * n_cols) }
            });
            // SAFETY: Validated internal nodes `< nodes.len()`.
            let leaves = unsafe {
                finish_f32_8_leaf_nodes_rows_mode::<TAIL_CMP, true, NO_NAN>(
                    nodes, node_ids, row_ptrs,
                )
            };
            for k in 0..8 {
                tile_lids[local_rows[k] & MASK] = leaves[k].leaf_id();
            }
            ti += 8;
        }
        if ti + 4 <= tail_count {
            let local_rows: [usize; 4] = core::array::from_fn(|k| tail_rows[ti + k] as usize);
            let node_ids: [usize; 4] = core::array::from_fn(|k| tail_nodes[ti + k] as usize);
            let row_ptrs: [*const f32; 4] = core::array::from_fn(|k| {
                // SAFETY: Every compacted `local_rows[k] < sub_len`.
                unsafe { sub_ptr.add(local_rows[k] * n_cols) }
            });
            // SAFETY: Validated internal nodes `< nodes.len()`.
            let leaves = unsafe {
                finish_f32_4_leaf_nodes_rows_mode::<TAIL_CMP, true, NO_NAN>(
                    nodes, node_ids, row_ptrs,
                )
            };
            for k in 0..4 {
                tile_lids[local_rows[k] & MASK] = leaves[k].leaf_id();
            }
            ti += 4;
        }
        while ti < tail_count {
            let r = tail_rows[ti] as usize;
            // SAFETY: `r < sub_len`.
            let row_ptr = unsafe { sub_ptr.add(r * n_cols) };
            // SAFETY: Validated internal node `< nodes.len()`.
            let leaf = unsafe {
                finish_f32_1_leaf_node_from_internal_mode::<TAIL_CMP, NO_NAN>(
                    nodes,
                    tail_nodes[ti] as usize,
                    row_ptr,
                )
            };
            tile_lids[r & MASK] = leaf.leaf_id();
            ti += 1;
        }

        for (i, &lid) in tile_lids[..sub_len].iter().enumerate() {
            chunk_leaves[(sub_off + i) * num_trees + tree_col] = lid;
        }
        sub_off += sub_len;
    }
}

/// Evaluates a [`CompactNodeF32`]-backed Hybrid Top-6 leaf-ID tree over `chunk_leaves`
/// (isolating the `256 KiB` native stack buffer inside `#[inline(never)]`).
#[inline(never)]
#[allow(unsafe_code, clippy::too_many_arguments)]
fn eval_loaded_hybrid_compact_leaf_ids(
    arr: &FlatArrayTreeF32,
    cont_nodes: &[u32; ARRAY_TREE_MAX_LEAVES],
    slot_lids: &[u32; ARRAY_TREE_MAX_LEAVES],
    cont_mask: u64,
    any_default_right: bool,
    no_nan: bool,
    tail_cmp_mode: u8,
    nodes: &[TreeNode],
    data: &[f32],
    n_cols: usize,
    row_start: usize,
    chunk_leaves: &mut [u32],
    num_trees: usize,
    tree_col: usize,
    tile_lids: &mut [u32; HYBRID_SUB_TILE],
    tail_rows: &mut [u16; HYBRID_SUB_TILE],
    tail_nodes: &mut [u32; HYBRID_SUB_TILE],
) {
    let mut buf = [MaybeUninit::<CompactNodeF32>::uninit(); COMPACT_DEEP_MAX_NODES];
    match tail_cmp_mode {
        NUM_CMP_LE => build_compact_leaf_id_nodes::<NUM_CMP_LE>(nodes, &mut buf),
        NUM_CMP_LT => build_compact_leaf_id_nodes::<NUM_CMP_LT>(nodes, &mut buf),
        _ => build_compact_leaf_id_nodes::<NUM_CMP_MIXED>(nodes, &mut buf),
    }
    // SAFETY: `build_compact_leaf_id_nodes` initialized `buf[0..nodes.len()]` completely.
    let compact =
        unsafe { core::slice::from_raw_parts(buf.as_ptr().cast::<CompactNodeF32>(), nodes.len()) };
    let mixed_def = any_default_right && !no_nan;

    if cont_mask == u64::MAX {
        match (mixed_def, no_nan) {
            // SAFETY: Runtime AVX-512 support and all bounds verified by caller.
            (false, true) => unsafe {
                eval_hybrid_dense_compact_leaf_ids::<false, true>(
                    arr,
                    cont_nodes,
                    compact,
                    data,
                    n_cols,
                    row_start,
                    chunk_leaves,
                    num_trees,
                    tree_col,
                );
            },
            // SAFETY: Same contract.
            (false, false) => unsafe {
                eval_hybrid_dense_compact_leaf_ids::<false, false>(
                    arr,
                    cont_nodes,
                    compact,
                    data,
                    n_cols,
                    row_start,
                    chunk_leaves,
                    num_trees,
                    tree_col,
                );
            },
            // SAFETY: Same contract.
            (true, _) => unsafe {
                eval_hybrid_dense_compact_leaf_ids::<true, false>(
                    arr,
                    cont_nodes,
                    compact,
                    data,
                    n_cols,
                    row_start,
                    chunk_leaves,
                    num_trees,
                    tree_col,
                );
            },
        }
    } else if cont_mask.count_ones() >= HYBRID_DENSE_FRONTIER_MIN_SLOTS {
        match (mixed_def, no_nan) {
            // SAFETY: Runtime AVX-512 support and all bounds verified by caller.
            (false, true) => unsafe {
                eval_hybrid_mostly_dense_compact_leaf_ids::<false, true>(
                    arr,
                    cont_nodes,
                    slot_lids,
                    cont_mask,
                    compact,
                    data,
                    n_cols,
                    row_start,
                    chunk_leaves,
                    num_trees,
                    tree_col,
                );
            },
            // SAFETY: Same contract.
            (false, false) => unsafe {
                eval_hybrid_mostly_dense_compact_leaf_ids::<false, false>(
                    arr,
                    cont_nodes,
                    slot_lids,
                    cont_mask,
                    compact,
                    data,
                    n_cols,
                    row_start,
                    chunk_leaves,
                    num_trees,
                    tree_col,
                );
            },
            // SAFETY: Same contract.
            (true, _) => unsafe {
                eval_hybrid_mostly_dense_compact_leaf_ids::<true, false>(
                    arr,
                    cont_nodes,
                    slot_lids,
                    cont_mask,
                    compact,
                    data,
                    n_cols,
                    row_start,
                    chunk_leaves,
                    num_trees,
                    tree_col,
                );
            },
        }
    } else {
        match (mixed_def, no_nan) {
            // SAFETY: Runtime AVX-512 support and all bounds verified by caller.
            (false, true) => unsafe {
                eval_hybrid_sparse_compact_leaf_ids::<false, true>(
                    arr,
                    cont_nodes,
                    slot_lids,
                    cont_mask,
                    compact,
                    data,
                    n_cols,
                    row_start,
                    chunk_leaves,
                    num_trees,
                    tree_col,
                    tile_lids,
                    tail_rows,
                    tail_nodes,
                );
            },
            // SAFETY: Same contract.
            (false, false) => unsafe {
                eval_hybrid_sparse_compact_leaf_ids::<false, false>(
                    arr,
                    cont_nodes,
                    slot_lids,
                    cont_mask,
                    compact,
                    data,
                    n_cols,
                    row_start,
                    chunk_leaves,
                    num_trees,
                    tree_col,
                    tile_lids,
                    tail_rows,
                    tail_nodes,
                );
            },
            // SAFETY: Same contract.
            (true, _) => unsafe {
                eval_hybrid_sparse_compact_leaf_ids::<true, false>(
                    arr,
                    cont_nodes,
                    slot_lids,
                    cont_mask,
                    compact,
                    data,
                    n_cols,
                    row_start,
                    chunk_leaves,
                    num_trees,
                    tree_col,
                    tile_lids,
                    tail_rows,
                    tail_nodes,
                );
            },
        }
    }
}

type HybridDenseLeafIdsFn = unsafe fn(
    &FlatArrayTreeF32,
    &[u32; ARRAY_TREE_MAX_LEAVES],
    &[TreeNode],
    &[f32],
    usize,
    usize,
    &mut [u32],
    usize,
    usize,
);

type HybridSparseLeafIdsFn = unsafe fn(
    &FlatArrayTreeF32,
    &[u32; ARRAY_TREE_MAX_LEAVES],
    &[u32; ARRAY_TREE_MAX_LEAVES],
    u64,
    &[TreeNode],
    &[f32],
    usize,
    usize,
    &mut [u32],
    usize,
    usize,
    &mut [u32; HYBRID_SUB_TILE],
    &mut [u16; HYBRID_SUB_TILE],
    &mut [u32; HYBRID_SUB_TILE],
);

#[allow(unsafe_code, clippy::too_many_arguments)]
pub(super) fn eval_loaded_hybrid_leaf_ids(
    arr: &FlatArrayTreeF32,
    cont_nodes: &[u32; ARRAY_TREE_MAX_LEAVES],
    slot_lids: &[u32; ARRAY_TREE_MAX_LEAVES],
    cont_mask: u64,
    any_default_right: bool,
    no_nan: bool,
    tail_cmp_mode: u8,
    tree_n_features: usize,
    nodes: &[TreeNode],
    data: &[f32],
    n_cols: usize,
    row_start: usize,
    chunk_leaves: &mut [u32],
    num_trees: usize,
    tree_col: usize,
    tile_lids: &mut [u32; HYBRID_SUB_TILE],
    tail_rows: &mut [u16; HYBRID_SUB_TILE],
    tail_nodes: &mut [u32; HYBRID_SUB_TILE],
) {
    assert!(is_avx512_available());
    assert!(num_trees >= 1 && tree_col < num_trees && chunk_leaves.len().is_multiple_of(num_trees));
    assert!(n_cols <= AVX512_MAX_GATHER_COLS);
    let chunk_rows = chunk_leaves.len() / num_trees;
    assert!(
        row_start
            .checked_add(chunk_rows)
            .and_then(|end| end.checked_mul(n_cols))
            .is_some_and(|n| n <= data.len())
    );
    if nodes.len() <= COMPACT_DEEP_MAX_NODES
        && tree_n_features <= (u16::MAX as usize) + 1
        && chunk_rows >= compact_deep_min_rows(nodes.len())
    {
        eval_loaded_hybrid_compact_leaf_ids(
            arr,
            cont_nodes,
            slot_lids,
            cont_mask,
            any_default_right,
            no_nan,
            tail_cmp_mode,
            nodes,
            data,
            n_cols,
            row_start,
            chunk_leaves,
            num_trees,
            tree_col,
            tile_lids,
            tail_rows,
            tail_nodes,
        );
        return;
    }
    let mixed_def = any_default_right && !no_nan;
    if cont_mask == u64::MAX {
        let f: HybridDenseLeafIdsFn = match (mixed_def, tail_cmp_mode, no_nan) {
            (false, NUM_CMP_LE, true) => {
                eval_hybrid_dense_treenode_leaf_ids::<false, NUM_CMP_LE, true>
            }
            (false, NUM_CMP_LE, false) => {
                eval_hybrid_dense_treenode_leaf_ids::<false, NUM_CMP_LE, false>
            }
            (true, NUM_CMP_LE, _) => eval_hybrid_dense_treenode_leaf_ids::<true, NUM_CMP_LE, false>,
            (false, NUM_CMP_LT, true) => {
                eval_hybrid_dense_treenode_leaf_ids::<false, NUM_CMP_LT, true>
            }
            (false, NUM_CMP_LT, false) => {
                eval_hybrid_dense_treenode_leaf_ids::<false, NUM_CMP_LT, false>
            }
            (true, NUM_CMP_LT, _) => eval_hybrid_dense_treenode_leaf_ids::<true, NUM_CMP_LT, false>,
            (false, _, true) => eval_hybrid_dense_treenode_leaf_ids::<false, NUM_CMP_MIXED, true>,
            (false, _, false) => eval_hybrid_dense_treenode_leaf_ids::<false, NUM_CMP_MIXED, false>,
            (true, _, _) => eval_hybrid_dense_treenode_leaf_ids::<true, NUM_CMP_MIXED, false>,
        };
        // SAFETY: Runtime AVX-512 support and all bounds verified above.
        unsafe {
            f(
                arr,
                cont_nodes,
                nodes,
                data,
                n_cols,
                row_start,
                chunk_leaves,
                num_trees,
                tree_col,
            );
        }
    } else {
        let f: HybridSparseLeafIdsFn = match (mixed_def, tail_cmp_mode, no_nan) {
            (false, NUM_CMP_LE, true) => {
                eval_hybrid_sparse_treenode_leaf_ids::<false, NUM_CMP_LE, true>
            }
            (false, NUM_CMP_LE, false) => {
                eval_hybrid_sparse_treenode_leaf_ids::<false, NUM_CMP_LE, false>
            }
            (true, NUM_CMP_LE, _) => {
                eval_hybrid_sparse_treenode_leaf_ids::<true, NUM_CMP_LE, false>
            }
            (false, NUM_CMP_LT, true) => {
                eval_hybrid_sparse_treenode_leaf_ids::<false, NUM_CMP_LT, true>
            }
            (false, NUM_CMP_LT, false) => {
                eval_hybrid_sparse_treenode_leaf_ids::<false, NUM_CMP_LT, false>
            }
            (true, NUM_CMP_LT, _) => {
                eval_hybrid_sparse_treenode_leaf_ids::<true, NUM_CMP_LT, false>
            }
            (false, _, true) => eval_hybrid_sparse_treenode_leaf_ids::<false, NUM_CMP_MIXED, true>,
            (false, _, false) => {
                eval_hybrid_sparse_treenode_leaf_ids::<false, NUM_CMP_MIXED, false>
            }
            (true, _, _) => eval_hybrid_sparse_treenode_leaf_ids::<true, NUM_CMP_MIXED, false>,
        };
        // SAFETY: Runtime AVX-512 support and all bounds verified above.
        unsafe {
            f(
                arr,
                cont_nodes,
                slot_lids,
                cont_mask,
                nodes,
                data,
                n_cols,
                row_start,
                chunk_leaves,
                num_trees,
                tree_col,
                tile_lids,
                tail_rows,
                tail_nodes,
            );
        }
    }
}

#[target_feature(enable = "avx512f,avx512dq,avx512vl")]
#[inline(never)]
#[allow(unsafe_code, clippy::too_many_arguments)]
unsafe fn eval_rm_leaf_batch_oblivious_impl<const D: usize, const MIXED_DEF: bool>(
    arrs: &[ObliviousTreeF32; 16],
    batch_len: usize,
    data: &[f32],
    n_cols: usize,
    row_start: usize,
    chunk_leaves: &mut [u32],
    num_trees: usize,
    tree_col_start: usize,
) {
    let chunk_rows = chunk_leaves.len() / num_trees;
    let tile_data = &data[row_start * n_cols..(row_start + chunk_rows) * n_cols];
    let tile_ptr = tile_data.as_ptr();
    let row_offsets_8 = row_offsets_8(n_cols);
    let stride8 = 8 * n_cols;
    let zero = _mm512_setzero_si512();

    let mut lr = 0usize;
    let mut row_off = 0usize;
    while lr + 16 <= chunk_rows {
        // SAFETY: `row_off + 16 * n_cols <= tile_data.len()`.
        let base_lo = unsafe { tile_ptr.add(row_off) };
        // SAFETY: `row_off + 16 * n_cols <= tile_data.len()`.
        let base_hi = unsafe { tile_ptr.add(row_off + stride8) };
        let mut cols = [zero; 16];
        for b in 0..batch_len {
            cols[b] = if D > 0 {
                // SAFETY: Caller verified `16 * n_cols <= i32::MAX` and `arrs[b].features < n_cols`.
                unsafe {
                    eval_oblivious_rm_16::<D, MIXED_DEF>(&arrs[b], base_lo, base_hi, row_offsets_8)
                }
            } else if arrs[b].depth == 0 {
                zero
            } else {
                // SAFETY: Same contract.
                unsafe {
                    eval_oblivious_rm_16::<0, MIXED_DEF>(&arrs[b], base_lo, base_hi, row_offsets_8)
                }
            };
        }
        transpose_u32_16x16(&mut cols);
        store_transposed_leaf_rows_unmasked(
            &cols,
            16,
            batch_len,
            chunk_leaves,
            lr,
            num_trees,
            tree_col_start,
        );
        lr += 16;
        row_off += 16 * n_cols;
    }
    let rem = chunk_rows - lr;
    if rem > 0 {
        let k_tail: __mmask16 = (1u16 << rem) - 1;
        // SAFETY: `row_off + rem * n_cols <= tile_data.len()`.
        let base = unsafe { tile_ptr.add(row_off) };
        let mut cols = [zero; 16];
        for b in 0..batch_len {
            cols[b] = if D > 0 {
                // SAFETY: `k_tail` enables strictly lanes `0..rem`.
                unsafe {
                    eval_oblivious_rm_tail::<D, MIXED_DEF>(
                        &arrs[b],
                        base,
                        n_cols,
                        row_offsets_8,
                        k_tail,
                        rem,
                    )
                }
            } else if arrs[b].depth == 0 {
                zero
            } else {
                // SAFETY: Same contract.
                unsafe {
                    eval_oblivious_rm_tail::<0, MIXED_DEF>(
                        &arrs[b],
                        base,
                        n_cols,
                        row_offsets_8,
                        k_tail,
                        rem,
                    )
                }
            };
        }
        transpose_u32_16x16(&mut cols);
        store_transposed_leaf_rows_unmasked(
            &cols,
            rem,
            batch_len,
            chunk_leaves,
            lr,
            num_trees,
            tree_col_start,
        );
    }
}

type OblRmLeafBatchFn =
    unsafe fn(&[ObliviousTreeF32; 16], usize, &[f32], usize, usize, &mut [u32], usize, usize);

#[allow(unsafe_code, clippy::too_many_arguments)]
pub(super) fn eval_rm_leaf_batch_oblivious(
    arrs: &[ObliviousTreeF32; 16],
    batch_len: usize,
    uniform_depth: usize,
    any_default_right: bool,
    data: &[f32],
    n_cols: usize,
    row_start: usize,
    chunk_leaves: &mut [u32],
    num_trees: usize,
    tree_col_start: usize,
) {
    assert!(is_avx512_available());
    assert!((1..=16).contains(&batch_len));
    assert!(
        num_trees >= 1
            && tree_col_start + batch_len <= num_trees
            && chunk_leaves.len().is_multiple_of(num_trees)
    );
    assert!(n_cols <= AVX512_MAX_GATHER_COLS);
    let chunk_rows = chunk_leaves.len() / num_trees;
    assert!(
        row_start
            .checked_add(chunk_rows)
            .and_then(|end| end.checked_mul(n_cols))
            .is_some_and(|n| n <= data.len())
    );
    for arr in &arrs[..batch_len] {
        assert!(arr.depth <= MAX_OBLIVIOUS_DEPTH);
        if uniform_depth > 0 {
            assert_eq!(arr.depth, uniform_depth);
        }
        for &feat in &arr.features[..arr.depth] {
            assert!((feat as usize) < n_cols);
        }
    }
    let f: OblRmLeafBatchFn = match (uniform_depth, any_default_right) {
        (1, false) => eval_rm_leaf_batch_oblivious_impl::<1, false>,
        (1, true) => eval_rm_leaf_batch_oblivious_impl::<1, true>,
        (2, false) => eval_rm_leaf_batch_oblivious_impl::<2, false>,
        (2, true) => eval_rm_leaf_batch_oblivious_impl::<2, true>,
        (3, false) => eval_rm_leaf_batch_oblivious_impl::<3, false>,
        (3, true) => eval_rm_leaf_batch_oblivious_impl::<3, true>,
        (4, false) => eval_rm_leaf_batch_oblivious_impl::<4, false>,
        (4, true) => eval_rm_leaf_batch_oblivious_impl::<4, true>,
        (5, false) => eval_rm_leaf_batch_oblivious_impl::<5, false>,
        (5, true) => eval_rm_leaf_batch_oblivious_impl::<5, true>,
        (6, false) => eval_rm_leaf_batch_oblivious_impl::<6, false>,
        (6, true) => eval_rm_leaf_batch_oblivious_impl::<6, true>,
        (7, false) => eval_rm_leaf_batch_oblivious_impl::<7, false>,
        (7, true) => eval_rm_leaf_batch_oblivious_impl::<7, true>,
        (8, false) => eval_rm_leaf_batch_oblivious_impl::<8, false>,
        (8, true) => eval_rm_leaf_batch_oblivious_impl::<8, true>,
        (_, false) => eval_rm_leaf_batch_oblivious_impl::<0, false>,
        (_, true) => eval_rm_leaf_batch_oblivious_impl::<0, true>,
    };
    // SAFETY: Runtime support for avx512f+avx512dq+avx512vl on x86_64 was verified via
    // is_avx512_available() prior to dispatch, and upfront asserts verify all bounds.
    unsafe {
        f(
            arrs,
            batch_len,
            data,
            n_cols,
            row_start,
            chunk_leaves,
            num_trees,
            tree_col_start,
        );
    }
}

#[target_feature(enable = "avx512f,avx512dq,avx512vl")]
#[inline(never)]
#[allow(unsafe_code, clippy::too_many_arguments)]
unsafe fn eval_cm_leaf_batch_oblivious_impl<const D: usize, const MIXED_DEF: bool>(
    arrs: &[ObliviousTreeF32; 16],
    cols_batch: &[[&[f32]; MAX_OBLIVIOUS_DEPTH]; 16],
    batch_len: usize,
    chunk_leaves: &mut [u32],
    num_trees: usize,
    tree_col_start: usize,
) {
    let chunk_rows = chunk_leaves.len() / num_trees;
    let zero = _mm512_setzero_si512();
    let mut lr = 0usize;
    while lr + 16 <= chunk_rows {
        let mut cols = [zero; 16];
        for b in 0..batch_len {
            cols[b] = if D > 0 {
                // SAFETY: `lr + 16 <= chunk_rows == cols_batch[b][lvl].len()`.
                unsafe { eval_oblivious_cm_16::<D, MIXED_DEF>(&arrs[b], &cols_batch[b], lr) }
            } else if arrs[b].depth == 0 {
                zero
            } else {
                // SAFETY: Same contract.
                unsafe { eval_oblivious_cm_16::<0, MIXED_DEF>(&arrs[b], &cols_batch[b], lr) }
            };
        }
        transpose_u32_16x16(&mut cols);
        store_transposed_leaf_rows_unmasked(
            &cols,
            16,
            batch_len,
            chunk_leaves,
            lr,
            num_trees,
            tree_col_start,
        );
        lr += 16;
    }
    let rem = chunk_rows - lr;
    if rem > 0 {
        let k_tail: __mmask16 = (1u16 << rem) - 1;
        let mut cols = [zero; 16];
        for b in 0..batch_len {
            cols[b] = if D > 0 {
                // SAFETY: `k_tail` enables strictly lanes `0..rem == cols_batch[b][lvl].len() - lr`.
                unsafe {
                    eval_oblivious_cm_tail::<D, MIXED_DEF>(&arrs[b], &cols_batch[b], lr, k_tail)
                }
            } else if arrs[b].depth == 0 {
                zero
            } else {
                // SAFETY: Same contract.
                unsafe {
                    eval_oblivious_cm_tail::<0, MIXED_DEF>(&arrs[b], &cols_batch[b], lr, k_tail)
                }
            };
        }
        transpose_u32_16x16(&mut cols);
        store_transposed_leaf_rows_unmasked(
            &cols,
            rem,
            batch_len,
            chunk_leaves,
            lr,
            num_trees,
            tree_col_start,
        );
    }
}

type OblCmLeafBatchFn = unsafe fn(
    &[ObliviousTreeF32; 16],
    &[[&[f32]; MAX_OBLIVIOUS_DEPTH]; 16],
    usize,
    &mut [u32],
    usize,
    usize,
);

#[allow(unsafe_code, clippy::too_many_arguments)]
pub(super) fn eval_cm_leaf_batch_oblivious<M: MatrixRows>(
    arrs: &[ObliviousTreeF32; 16],
    batch_len: usize,
    uniform_depth: usize,
    any_default_right: bool,
    matrix: &M,
    row_start: usize,
    chunk_leaves: &mut [u32],
    num_trees: usize,
    tree_col_start: usize,
) {
    assert!(is_avx512_available());
    assert!((1..=16).contains(&batch_len));
    assert!(
        num_trees >= 1
            && tree_col_start + batch_len <= num_trees
            && chunk_leaves.len().is_multiple_of(num_trees)
    );
    let chunk_rows = chunk_leaves.len() / num_trees;
    let mut cols_batch: [[&[f32]; MAX_OBLIVIOUS_DEPTH]; 16] = [[&[]; MAX_OBLIVIOUS_DEPTH]; 16];
    for b in 0..batch_len {
        assert!(arrs[b].depth <= MAX_OBLIVIOUS_DEPTH);
        if uniform_depth > 0 {
            assert_eq!(arrs[b].depth, uniform_depth);
        }
        cols_batch[b] = collect_cm_cols(&arrs[b], matrix, row_start, chunk_rows);
    }
    let f: OblCmLeafBatchFn = match (uniform_depth, any_default_right) {
        (1, false) => eval_cm_leaf_batch_oblivious_impl::<1, false>,
        (1, true) => eval_cm_leaf_batch_oblivious_impl::<1, true>,
        (2, false) => eval_cm_leaf_batch_oblivious_impl::<2, false>,
        (2, true) => eval_cm_leaf_batch_oblivious_impl::<2, true>,
        (3, false) => eval_cm_leaf_batch_oblivious_impl::<3, false>,
        (3, true) => eval_cm_leaf_batch_oblivious_impl::<3, true>,
        (4, false) => eval_cm_leaf_batch_oblivious_impl::<4, false>,
        (4, true) => eval_cm_leaf_batch_oblivious_impl::<4, true>,
        (5, false) => eval_cm_leaf_batch_oblivious_impl::<5, false>,
        (5, true) => eval_cm_leaf_batch_oblivious_impl::<5, true>,
        (6, false) => eval_cm_leaf_batch_oblivious_impl::<6, false>,
        (6, true) => eval_cm_leaf_batch_oblivious_impl::<6, true>,
        (7, false) => eval_cm_leaf_batch_oblivious_impl::<7, false>,
        (7, true) => eval_cm_leaf_batch_oblivious_impl::<7, true>,
        (8, false) => eval_cm_leaf_batch_oblivious_impl::<8, false>,
        (8, true) => eval_cm_leaf_batch_oblivious_impl::<8, true>,
        (_, false) => eval_cm_leaf_batch_oblivious_impl::<0, false>,
        (_, true) => eval_cm_leaf_batch_oblivious_impl::<0, true>,
    };
    // SAFETY: Runtime support for avx512f+avx512dq+avx512vl on x86_64 was verified via
    // is_avx512_available() prior to dispatch, and upfront asserts verify all bounds.
    unsafe {
        f(
            arrs,
            &cols_batch,
            batch_len,
            chunk_leaves,
            num_trees,
            tree_col_start,
        );
    }
}

// ============================================================================
// WP-6B-2: CompiledPredictPlan, Top-3 L1d Transpose & Fused Vector-Leaf Softmax
// ============================================================================

/// Unmasked width-decomposed `u32` tail writer (`1 <= dst.len() <= 15`):
/// `256b (8 u32)` -> `128b (4 u32)` -> `[u32; 4]` scalar tail (`0..3`), zero
/// `_mm512_mask_storeu_epi32`.
#[inline]
#[target_feature(enable = "avx512f,avx512dq,avx512vl")]
fn store_u32_tail_unmasked(dst: &mut [u32], row_v: __m512i) {
    let batch_len = dst.len();
    debug_assert!((1..16).contains(&batch_len));
    let mut off = 0usize;
    let rem256 = if batch_len >= 8 {
        storeu_u32x8(
            (&mut dst[0..8]).try_into().unwrap(),
            _mm512_castsi512_si256(row_v),
        );
        off = 8;
        _mm512_extracti64x4_epi64::<1>(row_v)
    } else {
        _mm512_castsi512_si256(row_v)
    };
    let rem_after_8 = batch_len - off;
    if rem_after_8 == 0 {
        return;
    }
    let rem128 = if rem_after_8 >= 4 {
        storeu_u32x4(
            (&mut dst[off..off + 4]).try_into().unwrap(),
            _mm256_castsi256_si128(rem256),
        );
        off += 4;
        _mm256_extracti128_si256::<1>(rem256)
    } else {
        _mm256_castsi256_si128(rem256)
    };
    let tail = batch_len - off;
    if tail > 0 {
        let mut tmp4 = [0u32; 4];
        storeu_u32x4(&mut tmp4, rem128);
        dst[off..off + tail].copy_from_slice(&tmp4[..tail]);
    }
}

/// Unmasked 16x16 transposed leaf-ID row writer (`512b` when `batch_len == 16`, else
/// width-decomposed `256b -> 128b -> 0..3` scalar copy — zero `_mm512_mask_storeu_epi32`).
#[inline]
#[target_feature(enable = "avx512f,avx512dq,avx512vl")]
fn store_transposed_leaf_rows_unmasked(
    cols: &[__m512i; 16],
    n_rows_to_store: usize,
    batch_len: usize,
    chunk_leaves: &mut [u32],
    lr: usize,
    num_trees: usize,
    tree_col_start: usize,
) {
    if batch_len == 16 {
        for (lane, &row_v) in cols[..n_rows_to_store].iter().enumerate() {
            let off = (lr + lane) * num_trees + tree_col_start;
            storeu_u32x16(
                (&mut chunk_leaves[off..off + 16]).try_into().unwrap(),
                row_v,
            );
        }
    } else {
        for (lane, &row_v) in cols[..n_rows_to_store].iter().enumerate() {
            let off = (lr + lane) * num_trees + tree_col_start;
            store_u32_tail_unmasked(&mut chunk_leaves[off..off + batch_len], row_v);
        }
    }
}

#[target_feature(enable = "avx512f,avx512dq,avx512vl")]
#[inline(never)]
#[allow(unsafe_code, clippy::too_many_arguments)]
unsafe fn eval_rm_leaf_batch_flat_planned_impl<const MIXED_DEF: bool>(
    arrs: &[FlatArrayTreeF32],
    metas: &[CompiledFlatTreeMeta],
    data: &[f32],
    n_cols: usize,
    row_start: usize,
    chunk_leaves: &mut [u32],
    num_trees: usize,
    tree_col_start: usize,
) {
    let batch_len = arrs.len();
    let chunk_rows = chunk_leaves.len() / num_trees;
    let tile_data = &data[row_start * n_cols..(row_start + chunk_rows) * n_cols];
    let tile_ptr = tile_data.as_ptr();
    let row_offsets = row_offsets_16(n_cols);
    let zero = _mm512_setzero_si512();

    let tables: [ArrayTables512; 16] = core::array::from_fn(|b| {
        if b < batch_len {
            match metas[b].depth_tag {
                1 => ArrayTables512::load::<1, MIXED_DEF>(&arrs[b], row_offsets),
                2 => ArrayTables512::load::<2, MIXED_DEF>(&arrs[b], row_offsets),
                3 => ArrayTables512::load::<3, MIXED_DEF>(&arrs[b], row_offsets),
                4 => ArrayTables512::load::<4, MIXED_DEF>(&arrs[b], row_offsets),
                5 => ArrayTables512::load::<5, MIXED_DEF>(&arrs[b], row_offsets),
                _ => ArrayTables512::load::<6, MIXED_DEF>(&arrs[b], row_offsets),
            }
        } else {
            ArrayTables512::load::<1, false>(&arrs[0], row_offsets)
        }
    });

    let mut lr = 0usize;
    let mut row_off = 0usize;
    while lr + 16 <= chunk_rows {
        // SAFETY: `row_off + 16 * n_cols <= tile_data.len()`.
        let base = unsafe { tile_ptr.add(row_off) };
        let mut cols = [zero; 16];
        for b in 0..batch_len {
            // SAFETY: Caller verified `16 * n_cols <= i32::MAX` and feature bounds.
            cols[b] = unsafe {
                eval_16_flat_lids::<MIXED_DEF>(
                    &tables[b],
                    &metas[b].slot_lids,
                    metas[b].depth_tag as usize,
                    base,
                    row_offsets,
                )
            };
        }
        transpose_u32_16x16(&mut cols);
        store_transposed_leaf_rows_unmasked(
            &cols,
            16,
            batch_len,
            chunk_leaves,
            lr,
            num_trees,
            tree_col_start,
        );
        lr += 16;
        row_off += 16 * n_cols;
    }
    let rem = chunk_rows - lr;
    if rem > 0 {
        let k_tail: __mmask16 = (1u16 << rem) - 1;
        // SAFETY: `row_off + rem * n_cols <= tile_data.len()`.
        let base = unsafe { tile_ptr.add(row_off) };
        let mut cols = [zero; 16];
        for b in 0..batch_len {
            // SAFETY: `k_tail` enables strictly lanes `0..rem`.
            cols[b] = unsafe {
                eval_tail_flat_lids::<MIXED_DEF>(
                    &tables[b],
                    &metas[b].slot_lids,
                    metas[b].depth_tag as usize,
                    base,
                    row_offsets,
                    k_tail,
                )
            };
        }
        transpose_u32_16x16(&mut cols);
        store_transposed_leaf_rows_unmasked(
            &cols,
            rem,
            batch_len,
            chunk_leaves,
            lr,
            num_trees,
            tree_col_start,
        );
    }
}

#[allow(unsafe_code, clippy::too_many_arguments)]
pub(super) fn eval_rm_leaf_batch_flat_planned(
    arrs: &[FlatArrayTreeF32],
    metas: &[CompiledFlatTreeMeta],
    any_default_right: bool,
    data: &[f32],
    n_cols: usize,
    row_start: usize,
    chunk_leaves: &mut [u32],
    num_trees: usize,
    tree_col_start: usize,
) {
    assert!(is_avx512_available());
    let batch_len = arrs.len();
    assert!((1..=16).contains(&batch_len) && metas.len() == batch_len);
    assert!(
        num_trees >= 1
            && tree_col_start + batch_len <= num_trees
            && chunk_leaves.len().is_multiple_of(num_trees)
    );
    assert!(n_cols <= AVX512_MAX_GATHER_COLS);
    let chunk_rows = chunk_leaves.len() / num_trees;
    assert!(
        row_start
            .checked_add(chunk_rows)
            .and_then(|end| end.checked_mul(n_cols))
            .is_some_and(|n| n <= data.len())
    );
    for meta in metas {
        assert!((1..=ARRAY_TREE_MAX_DEPTH as u8).contains(&meta.depth_tag));
    }
    if any_default_right {
        // SAFETY: Runtime AVX-512 support and all bounds verified above.
        unsafe {
            eval_rm_leaf_batch_flat_planned_impl::<true>(
                arrs,
                metas,
                data,
                n_cols,
                row_start,
                chunk_leaves,
                num_trees,
                tree_col_start,
            );
        }
    } else {
        // SAFETY: Runtime AVX-512 support and all bounds verified above.
        unsafe {
            eval_rm_leaf_batch_flat_planned_impl::<false>(
                arrs,
                metas,
                data,
                n_cols,
                row_start,
                chunk_leaves,
                num_trees,
                tree_col_start,
            );
        }
    }
}

#[target_feature(enable = "avx512f,avx512dq,avx512vl")]
#[inline(never)]
#[allow(unsafe_code, clippy::too_many_arguments)]
unsafe fn eval_rm_leaf_batch_oblivious_slice_impl<const D: usize, const MIXED_DEF: bool>(
    arrs: &[ObliviousTreeF32],
    data: &[f32],
    n_cols: usize,
    row_start: usize,
    chunk_leaves: &mut [u32],
    num_trees: usize,
    tree_col_start: usize,
) {
    let batch_len = arrs.len();
    let chunk_rows = chunk_leaves.len() / num_trees;
    let tile_data = &data[row_start * n_cols..(row_start + chunk_rows) * n_cols];
    let tile_ptr = tile_data.as_ptr();
    let row_offsets_8 = row_offsets_8(n_cols);
    let zero = _mm512_setzero_si512();
    let stride8 = 8 * n_cols;

    let mut lr = 0usize;
    let mut row_off = 0usize;
    while lr + 16 <= chunk_rows {
        // SAFETY: `row_off + 16 * n_cols <= tile_data.len()`.
        let base_lo = unsafe { tile_ptr.add(row_off) };
        // SAFETY: `row_off + 16 * n_cols <= tile_data.len()`.
        let base_hi = unsafe { tile_ptr.add(row_off + stride8) };
        let mut cols = [zero; 16];
        for b in 0..batch_len {
            cols[b] = if D > 0 {
                // SAFETY: Caller verified `16 * n_cols <= i32::MAX` and feature bounds.
                unsafe {
                    eval_oblivious_rm_16::<D, MIXED_DEF>(&arrs[b], base_lo, base_hi, row_offsets_8)
                }
            } else if arrs[b].depth == 0 {
                zero
            } else {
                // SAFETY: Same contract.
                unsafe {
                    eval_oblivious_rm_16::<0, MIXED_DEF>(&arrs[b], base_lo, base_hi, row_offsets_8)
                }
            };
        }
        transpose_u32_16x16(&mut cols);
        store_transposed_leaf_rows_unmasked(
            &cols,
            16,
            batch_len,
            chunk_leaves,
            lr,
            num_trees,
            tree_col_start,
        );
        lr += 16;
        row_off += 16 * n_cols;
    }
    let rem = chunk_rows - lr;
    if rem > 0 {
        let k_tail: __mmask16 = (1u16 << rem) - 1;
        // SAFETY: `row_off + rem * n_cols <= tile_data.len()`.
        let base = unsafe { tile_ptr.add(row_off) };
        let mut cols = [zero; 16];
        for b in 0..batch_len {
            cols[b] = if D > 0 {
                // SAFETY: `k_tail` enables strictly lanes `0..rem`.
                unsafe {
                    eval_oblivious_rm_tail::<D, MIXED_DEF>(
                        &arrs[b],
                        base,
                        n_cols,
                        row_offsets_8,
                        k_tail,
                        rem,
                    )
                }
            } else if arrs[b].depth == 0 {
                zero
            } else {
                // SAFETY: Same contract.
                unsafe {
                    eval_oblivious_rm_tail::<0, MIXED_DEF>(
                        &arrs[b],
                        base,
                        n_cols,
                        row_offsets_8,
                        k_tail,
                        rem,
                    )
                }
            };
        }
        transpose_u32_16x16(&mut cols);
        store_transposed_leaf_rows_unmasked(
            &cols,
            rem,
            batch_len,
            chunk_leaves,
            lr,
            num_trees,
            tree_col_start,
        );
    }
}

type OblRmLeafSliceFn =
    unsafe fn(&[ObliviousTreeF32], &[f32], usize, usize, &mut [u32], usize, usize);

#[allow(unsafe_code, clippy::too_many_arguments)]
pub(super) fn eval_rm_leaf_batch_oblivious_slice(
    arrs: &[ObliviousTreeF32],
    uniform_depth: usize,
    any_default_right: bool,
    data: &[f32],
    n_cols: usize,
    row_start: usize,
    chunk_leaves: &mut [u32],
    num_trees: usize,
    tree_col_start: usize,
) {
    assert!(is_avx512_available());
    let batch_len = arrs.len();
    assert!((1..=16).contains(&batch_len));
    assert!(
        num_trees >= 1
            && tree_col_start + batch_len <= num_trees
            && chunk_leaves.len().is_multiple_of(num_trees)
    );
    assert!(n_cols <= AVX512_MAX_GATHER_COLS);
    let chunk_rows = chunk_leaves.len() / num_trees;
    assert!(
        row_start
            .checked_add(chunk_rows)
            .and_then(|end| end.checked_mul(n_cols))
            .is_some_and(|n| n <= data.len())
    );
    for arr in arrs {
        assert!(arr.depth <= MAX_OBLIVIOUS_DEPTH);
        if uniform_depth > 0 {
            assert_eq!(arr.depth, uniform_depth);
        }
        for &feat in &arr.features[..arr.depth] {
            assert!((feat as usize) < n_cols);
        }
    }
    let f: OblRmLeafSliceFn = match (uniform_depth, any_default_right) {
        (1, false) => eval_rm_leaf_batch_oblivious_slice_impl::<1, false>,
        (1, true) => eval_rm_leaf_batch_oblivious_slice_impl::<1, true>,
        (2, false) => eval_rm_leaf_batch_oblivious_slice_impl::<2, false>,
        (2, true) => eval_rm_leaf_batch_oblivious_slice_impl::<2, true>,
        (3, false) => eval_rm_leaf_batch_oblivious_slice_impl::<3, false>,
        (3, true) => eval_rm_leaf_batch_oblivious_slice_impl::<3, true>,
        (4, false) => eval_rm_leaf_batch_oblivious_slice_impl::<4, false>,
        (4, true) => eval_rm_leaf_batch_oblivious_slice_impl::<4, true>,
        (5, false) => eval_rm_leaf_batch_oblivious_slice_impl::<5, false>,
        (5, true) => eval_rm_leaf_batch_oblivious_slice_impl::<5, true>,
        (6, false) => eval_rm_leaf_batch_oblivious_slice_impl::<6, false>,
        (6, true) => eval_rm_leaf_batch_oblivious_slice_impl::<6, true>,
        (7, false) => eval_rm_leaf_batch_oblivious_slice_impl::<7, false>,
        (7, true) => eval_rm_leaf_batch_oblivious_slice_impl::<7, true>,
        (8, false) => eval_rm_leaf_batch_oblivious_slice_impl::<8, false>,
        (8, true) => eval_rm_leaf_batch_oblivious_slice_impl::<8, true>,
        (_, false) => eval_rm_leaf_batch_oblivious_slice_impl::<0, false>,
        (_, true) => eval_rm_leaf_batch_oblivious_slice_impl::<0, true>,
    };
    // SAFETY: Runtime support for avx512f+avx512dq+avx512vl and all bounds verified above.
    unsafe {
        f(
            arrs,
            data,
            n_cols,
            row_start,
            chunk_leaves,
            num_trees,
            tree_col_start,
        );
    }
}

#[target_feature(enable = "avx512f,avx512dq,avx512vl")]
#[inline(never)]
#[allow(unsafe_code, clippy::too_many_arguments)]
unsafe fn eval_cm_leaf_batch_oblivious_slice_impl<const D: usize, const MIXED_DEF: bool>(
    arrs: &[ObliviousTreeF32],
    cols_batch: &[[&[f32]; MAX_OBLIVIOUS_DEPTH]; 16],
    chunk_leaves: &mut [u32],
    num_trees: usize,
    tree_col_start: usize,
) {
    let batch_len = arrs.len();
    let chunk_rows = chunk_leaves.len() / num_trees;
    let zero = _mm512_setzero_si512();
    let mut lr = 0usize;
    while lr + 16 <= chunk_rows {
        let mut cols = [zero; 16];
        for b in 0..batch_len {
            cols[b] = if D > 0 {
                // SAFETY: `lr + 16 <= chunk_rows == cols_batch[b][lvl].len()`.
                unsafe { eval_oblivious_cm_16::<D, MIXED_DEF>(&arrs[b], &cols_batch[b], lr) }
            } else if arrs[b].depth == 0 {
                zero
            } else {
                // SAFETY: Same contract.
                unsafe { eval_oblivious_cm_16::<0, MIXED_DEF>(&arrs[b], &cols_batch[b], lr) }
            };
        }
        transpose_u32_16x16(&mut cols);
        store_transposed_leaf_rows_unmasked(
            &cols,
            16,
            batch_len,
            chunk_leaves,
            lr,
            num_trees,
            tree_col_start,
        );
        lr += 16;
    }
    let rem = chunk_rows - lr;
    if rem > 0 {
        let k_tail: __mmask16 = (1u16 << rem) - 1;
        let mut cols = [zero; 16];
        for b in 0..batch_len {
            cols[b] = if D > 0 {
                // SAFETY: `k_tail` enables strictly lanes `0..rem`.
                unsafe {
                    eval_oblivious_cm_tail::<D, MIXED_DEF>(&arrs[b], &cols_batch[b], lr, k_tail)
                }
            } else if arrs[b].depth == 0 {
                zero
            } else {
                // SAFETY: Same contract.
                unsafe {
                    eval_oblivious_cm_tail::<0, MIXED_DEF>(&arrs[b], &cols_batch[b], lr, k_tail)
                }
            };
        }
        transpose_u32_16x16(&mut cols);
        store_transposed_leaf_rows_unmasked(
            &cols,
            rem,
            batch_len,
            chunk_leaves,
            lr,
            num_trees,
            tree_col_start,
        );
    }
}

type OblCmLeafSliceFn =
    unsafe fn(&[ObliviousTreeF32], &[[&[f32]; MAX_OBLIVIOUS_DEPTH]; 16], &mut [u32], usize, usize);

#[allow(unsafe_code, clippy::too_many_arguments)]
pub(super) fn eval_cm_leaf_batch_oblivious_slice<M: MatrixRows>(
    arrs: &[ObliviousTreeF32],
    uniform_depth: usize,
    any_default_right: bool,
    matrix: &M,
    row_start: usize,
    chunk_leaves: &mut [u32],
    num_trees: usize,
    tree_col_start: usize,
) {
    assert!(is_avx512_available());
    let batch_len = arrs.len();
    assert!((1..=16).contains(&batch_len));
    assert!(
        num_trees >= 1
            && tree_col_start + batch_len <= num_trees
            && chunk_leaves.len().is_multiple_of(num_trees)
    );
    let chunk_rows = chunk_leaves.len() / num_trees;
    let mut cols_batch: [[&[f32]; MAX_OBLIVIOUS_DEPTH]; 16] = [[&[]; MAX_OBLIVIOUS_DEPTH]; 16];
    for (b, arr) in arrs.iter().enumerate() {
        assert!(arr.depth <= MAX_OBLIVIOUS_DEPTH);
        if uniform_depth > 0 {
            assert_eq!(arr.depth, uniform_depth);
        }
        cols_batch[b] = collect_cm_cols(arr, matrix, row_start, chunk_rows);
    }
    let f: OblCmLeafSliceFn = match (uniform_depth, any_default_right) {
        (1, false) => eval_cm_leaf_batch_oblivious_slice_impl::<1, false>,
        (1, true) => eval_cm_leaf_batch_oblivious_slice_impl::<1, true>,
        (2, false) => eval_cm_leaf_batch_oblivious_slice_impl::<2, false>,
        (2, true) => eval_cm_leaf_batch_oblivious_slice_impl::<2, true>,
        (3, false) => eval_cm_leaf_batch_oblivious_slice_impl::<3, false>,
        (3, true) => eval_cm_leaf_batch_oblivious_slice_impl::<3, true>,
        (4, false) => eval_cm_leaf_batch_oblivious_slice_impl::<4, false>,
        (4, true) => eval_cm_leaf_batch_oblivious_slice_impl::<4, true>,
        (5, false) => eval_cm_leaf_batch_oblivious_slice_impl::<5, false>,
        (5, true) => eval_cm_leaf_batch_oblivious_slice_impl::<5, true>,
        (6, false) => eval_cm_leaf_batch_oblivious_slice_impl::<6, false>,
        (6, true) => eval_cm_leaf_batch_oblivious_slice_impl::<6, true>,
        (7, false) => eval_cm_leaf_batch_oblivious_slice_impl::<7, false>,
        (7, true) => eval_cm_leaf_batch_oblivious_slice_impl::<7, true>,
        (8, false) => eval_cm_leaf_batch_oblivious_slice_impl::<8, false>,
        (8, true) => eval_cm_leaf_batch_oblivious_slice_impl::<8, true>,
        (_, false) => eval_cm_leaf_batch_oblivious_slice_impl::<0, false>,
        (_, true) => eval_cm_leaf_batch_oblivious_slice_impl::<0, true>,
    };
    // SAFETY: Runtime AVX-512 support and all bounds verified above.
    unsafe {
        f(arrs, &cols_batch, chunk_leaves, num_trees, tree_col_start);
    }
}

/// Evaluates one complete `D in 1..=6` [`FlatArrayTreeF32`] across `vec_rows = 1 << SHIFT`
/// (`vec_rows in {16, 32, 64}`) purely from 64B-aligned `cm_buf` (`col_stride == vec_rows`):
/// gather-free contiguous loads for levels `0..min(D, 3)` and bank-conflict-free `cm_buf`
/// gathers for levels `3..D` (`sub_data` is never touched after transpose!).
#[target_feature(enable = "avx512f,avx512dq,avx512vl")]
#[inline(never)]
#[allow(unsafe_code)]
unsafe fn eval_scalar_top3_cm_const<const D: usize, const MIXED_DEF: bool, const SHIFT: i32>(
    arr: &FlatArrayTreeF32,
    cm_buf: &[f32],
    sub_out: &mut [f64],
) {
    let vec_rows = 1usize << (SHIFT as u32);
    debug_assert!(sub_out.len() >= vec_rows);
    let cm_ptr = cm_buf.as_ptr();
    let leaves_ptr = arr.leaves.as_ptr();
    let tables = ArrayTables512::load::<D, MIXED_DEF>(arr, _mm512_setzero_si512());

    let mut lr = 0usize;
    while lr < vec_rows {
        // SAFETY: Caller verified `arr.features < logical_cols`, `cm_buf.len() >= logical_cols * vec_rows`,
        // and `lr + 16 <= vec_rows`.
        let leaf_slots =
            unsafe { tables.eval_16_leaves_top3_cm::<D, MIXED_DEF, SHIFT>(arr, cm_ptr, lr) };
        // SAFETY: All 16 lanes are masked to `0..(1 << D) <= arr.leaves.len()`.
        unsafe {
            acc_leaves_16(
                leaves_ptr,
                leaf_slots,
                (&mut sub_out[lr..lr + 16]).try_into().unwrap(),
            );
        }
        lr += 16;
    }
}

type EvalScalarTop3CmFn = unsafe fn(&FlatArrayTreeF32, &[f32], &mut [f64]);

#[allow(unsafe_code)]
fn eval_loaded_scalar_top3_cm(
    arr: &FlatArrayTreeF32,
    depth: usize,
    mixed_def: bool,
    cm_buf: &[f32],
    vec_rows: usize,
    sub_out: &mut [f64],
) {
    debug_assert!(is_avx512_available());
    let f: EvalScalarTop3CmFn = match (vec_rows, depth, mixed_def) {
        (64, 1, false) => eval_scalar_top3_cm_const::<1, false, 6>,
        (64, 1, true) => eval_scalar_top3_cm_const::<1, true, 6>,
        (64, 2, false) => eval_scalar_top3_cm_const::<2, false, 6>,
        (64, 2, true) => eval_scalar_top3_cm_const::<2, true, 6>,
        (64, 3, false) => eval_scalar_top3_cm_const::<3, false, 6>,
        (64, 3, true) => eval_scalar_top3_cm_const::<3, true, 6>,
        (64, 4, false) => eval_scalar_top3_cm_const::<4, false, 6>,
        (64, 4, true) => eval_scalar_top3_cm_const::<4, true, 6>,
        (64, 5, false) => eval_scalar_top3_cm_const::<5, false, 6>,
        (64, 5, true) => eval_scalar_top3_cm_const::<5, true, 6>,
        (64, _, false) => eval_scalar_top3_cm_const::<6, false, 6>,
        (64, _, true) => eval_scalar_top3_cm_const::<6, true, 6>,
        (32, 1, false) => eval_scalar_top3_cm_const::<1, false, 5>,
        (32, 1, true) => eval_scalar_top3_cm_const::<1, true, 5>,
        (32, 2, false) => eval_scalar_top3_cm_const::<2, false, 5>,
        (32, 2, true) => eval_scalar_top3_cm_const::<2, true, 5>,
        (32, 3, false) => eval_scalar_top3_cm_const::<3, false, 5>,
        (32, 3, true) => eval_scalar_top3_cm_const::<3, true, 5>,
        (32, 4, false) => eval_scalar_top3_cm_const::<4, false, 5>,
        (32, 4, true) => eval_scalar_top3_cm_const::<4, true, 5>,
        (32, 5, false) => eval_scalar_top3_cm_const::<5, false, 5>,
        (32, 5, true) => eval_scalar_top3_cm_const::<5, true, 5>,
        (32, _, false) => eval_scalar_top3_cm_const::<6, false, 5>,
        (32, _, true) => eval_scalar_top3_cm_const::<6, true, 5>,
        (16, 1, false) => eval_scalar_top3_cm_const::<1, false, 4>,
        (16, 1, true) => eval_scalar_top3_cm_const::<1, true, 4>,
        (16, 2, false) => eval_scalar_top3_cm_const::<2, false, 4>,
        (16, 2, true) => eval_scalar_top3_cm_const::<2, true, 4>,
        (16, 3, false) => eval_scalar_top3_cm_const::<3, false, 4>,
        (16, 3, true) => eval_scalar_top3_cm_const::<3, true, 4>,
        (16, 4, false) => eval_scalar_top3_cm_const::<4, false, 4>,
        (16, 4, true) => eval_scalar_top3_cm_const::<4, true, 4>,
        (16, 5, false) => eval_scalar_top3_cm_const::<5, false, 4>,
        (16, 5, true) => eval_scalar_top3_cm_const::<5, true, 4>,
        (16, _, false) => eval_scalar_top3_cm_const::<6, false, 4>,
        (16, _, true) => eval_scalar_top3_cm_const::<6, true, 4>,
        _ => unreachable!("vec_rows must be 16, 32, or 64"),
    };
    // SAFETY: Caller verified AVX-512 support, `arr.features < logical_cols`, `cm_buf` length,
    // and `vec_rows in {16, 32, 64}`.
    unsafe { f(arr, cm_buf, sub_out) };
}

/// Evaluates one Hybrid Top-6 (`d > 6`) tree with prebuilt `CompactNodeF32` tail across
/// `vec_rows = 1 << SHIFT` (`vec_rows in {16, 32, 64}`, `<= HYBRID_SUB_TILE`) using pure-`cm_buf`
/// levels `0..6` and strided `sub_data` strictly for sparse `d > 6` continuation tails.
#[target_feature(enable = "avx512f,avx512dq,avx512vl")]
#[inline(never)]
#[allow(unsafe_code, clippy::too_many_arguments)]
unsafe fn eval_hybrid_top3_cm_compact_scalar<
    const MIXED_DEF: bool,
    const NO_NAN: bool,
    const SHIFT: i32,
>(
    arr: &FlatArrayTreeF32,
    cont_nodes: &[u32; ARRAY_TREE_MAX_LEAVES],
    cont_mask: u64,
    compact: &[CompactNodeF32],
    cm_buf: &[f32],
    sub_data: &[f32],
    row_stride: usize,
    sub_out: &mut [f64],
    tile_vals: &mut [f64; HYBRID_SUB_TILE],
    tail_rows: &mut [u16; HYBRID_SUB_TILE],
    tail_nodes: &mut [u32; HYBRID_SUB_TILE],
) {
    const MASK: usize = HYBRID_SUB_TILE - 1;
    let vec_rows = 1usize << (SHIFT as u32);
    debug_assert!(vec_rows <= HYBRID_SUB_TILE);
    let cm_ptr = cm_buf.as_ptr();
    let sub_ptr = sub_data.as_ptr();
    let leaves_ptr = arr.leaves.as_ptr();
    let tables = ArrayTables512::load::<6, MIXED_DEF>(arr, _mm512_setzero_si512());
    let mut slots = [0u32; 16];

    if cont_mask == u64::MAX {
        let mut lr = 0usize;
        let mut row_off = 0usize;
        while lr < vec_rows {
            // SAFETY: `row_off + 16 * row_stride <= sub_data.len()`.
            let base = unsafe { sub_ptr.add(row_off) };
            // SAFETY: Caller verified bounds for `cm_buf`.
            let leaf_slots =
                unsafe { tables.eval_16_leaves_top3_cm::<6, MIXED_DEF, SHIFT>(arr, cm_ptr, lr) };
            storeu_u32x16(&mut slots, leaf_slots);
            // SAFETY: `base` covers `16 * row_stride` live `f32`s.
            let ptrs = unsafe { contiguous_row_ptrs16(base, row_stride) };
            let ids: [usize; 16] = core::array::from_fn(|k| cont_nodes[slots[k] as usize] as usize);
            // SAFETY: Every `cont_nodes[0..64]` is a validated internal node `< compact.len()`.
            let vals = unsafe { finish_compact_16_rows::<NO_NAN, true>(compact, ids, ptrs) };
            add_f64x16_in_place((&mut sub_out[lr..lr + 16]).try_into().unwrap(), &vals);
            lr += 16;
            row_off += 16 * row_stride;
        }
    } else if cont_mask.count_ones() >= HYBRID_DENSE_FRONTIER_MIN_SLOTS {
        let mut lr = 0usize;
        let mut row_off = 0usize;
        while lr < vec_rows {
            // SAFETY: `row_off + 16 * row_stride <= sub_data.len()`.
            let base = unsafe { sub_ptr.add(row_off) };
            // SAFETY: Caller verified bounds for `cm_buf`.
            let leaf_slots =
                unsafe { tables.eval_16_leaves_top3_cm::<6, MIXED_DEF, SHIFT>(arr, cm_ptr, lr) };
            storeu_u32x16(&mut slots, leaf_slots);
            if !any_cont_u32x16(cont_mask, &slots) {
                // SAFETY: All 16 lanes are masked to `0..64`.
                unsafe {
                    acc_leaves_16(
                        leaves_ptr,
                        leaf_slots,
                        (&mut sub_out[lr..lr + 16]).try_into().unwrap(),
                    );
                }
            } else {
                // SAFETY: `base` covers `16 * row_stride` live `f32`s.
                let ptrs = unsafe { contiguous_row_ptrs16(base, row_stride) };
                let ids: [usize; 16] =
                    core::array::from_fn(|k| cont_nodes[slots[k] as usize] as usize);
                // SAFETY: Every `cont_nodes[0..64]` is a validated node `< compact.len()`.
                let vals = unsafe { finish_compact_16_rows::<NO_NAN, false>(compact, ids, ptrs) };
                add_f64x16_in_place((&mut sub_out[lr..lr + 16]).try_into().unwrap(), &vals);
            }
            lr += 16;
            row_off += 16 * row_stride;
        }
    } else {
        let mut tail_count = 0usize;
        let mut lr = 0usize;
        while lr < vec_rows {
            // SAFETY: Caller verified bounds for `cm_buf`.
            let leaf_slots =
                unsafe { tables.eval_16_leaves_top3_cm::<6, MIXED_DEF, SHIFT>(arr, cm_ptr, lr) };
            storeu_u32x16(&mut slots, leaf_slots);
            if !any_cont_u32x16(cont_mask, &slots) {
                let lo8 = _mm512_castsi512_si256(leaf_slots);
                let hi8 = _mm512_extracti64x4_epi64::<1>(leaf_slots);
                // SAFETY: Every lane of `lo8` is masked to `0..64`.
                let v_lo = unsafe { gather_f64x8(lo8, leaves_ptr) };
                // SAFETY: Every lane of `hi8` is masked to `0..64`.
                let v_hi = unsafe { gather_f64x8(hi8, leaves_ptr) };
                storeu_f64x8((&mut tile_vals[lr..lr + 8]).try_into().unwrap(), v_lo);
                storeu_f64x8((&mut tile_vals[lr + 8..lr + 16]).try_into().unwrap(), v_hi);
            } else {
                for (lane, &s) in slots.iter().enumerate() {
                    let slot = s as usize;
                    tile_vals[lr + lane] = arr.leaves[slot];
                    let is_cont = ((cont_mask >> slot) & 1) as usize;
                    tail_rows[tail_count & MASK] = (lr + lane) as u16;
                    tail_nodes[tail_count & MASK] = cont_nodes[slot];
                    tail_count += is_cont;
                }
            }
            lr += 16;
        }

        let mut ti = 0usize;
        while ti + 16 <= tail_count {
            let local_rows: [usize; 16] = core::array::from_fn(|k| tail_rows[ti + k] as usize);
            let node_ids: [usize; 16] = core::array::from_fn(|k| tail_nodes[ti + k] as usize);
            let row_ptrs: [*const f32; 16] = core::array::from_fn(|k| {
                // SAFETY: Every compacted `local_rows[k] < vec_rows`.
                unsafe { sub_ptr.add(local_rows[k] * row_stride) }
            });
            // SAFETY: Every compacted `node_ids[k]` is a validated internal node `< compact.len()`.
            let vals =
                unsafe { finish_compact_16_rows::<NO_NAN, true>(compact, node_ids, row_ptrs) };
            for k in 0..16 {
                tile_vals[local_rows[k] & MASK] = vals[k];
            }
            ti += 16;
        }
        if ti + 8 <= tail_count {
            let local_rows: [usize; 8] = core::array::from_fn(|k| tail_rows[ti + k] as usize);
            let node_ids: [usize; 8] = core::array::from_fn(|k| tail_nodes[ti + k] as usize);
            let row_ptrs: [*const f32; 8] = core::array::from_fn(|k| {
                // SAFETY: Every compacted `local_rows[k] < vec_rows`.
                unsafe { sub_ptr.add(local_rows[k] * row_stride) }
            });
            // SAFETY: Every compacted `node_ids[k]` is a validated internal node `< compact.len()`.
            let vals =
                unsafe { finish_compact_8_rows::<NO_NAN, true>(compact, node_ids, row_ptrs) };
            for k in 0..8 {
                tile_vals[local_rows[k] & MASK] = vals[k];
            }
            ti += 8;
        }
        if ti + 4 <= tail_count {
            let local_rows: [usize; 4] = core::array::from_fn(|k| tail_rows[ti + k] as usize);
            let node_ids: [usize; 4] = core::array::from_fn(|k| tail_nodes[ti + k] as usize);
            let row_ptrs: [*const f32; 4] = core::array::from_fn(|k| {
                // SAFETY: Every compacted `local_rows[k] < vec_rows`.
                unsafe { sub_ptr.add(local_rows[k] * row_stride) }
            });
            // SAFETY: Every compacted `node_ids[k]` is a validated internal node `< compact.len()`.
            let vals =
                unsafe { finish_compact_4_rows::<NO_NAN, true>(compact, node_ids, row_ptrs) };
            for k in 0..4 {
                tile_vals[local_rows[k] & MASK] = vals[k];
            }
            ti += 4;
        }
        while ti < tail_count {
            let r = tail_rows[ti] as usize;
            // SAFETY: `r < vec_rows`.
            let row_ptr = unsafe { sub_ptr.add(r * row_stride) };
            // SAFETY: `tail_nodes[ti]` is a validated internal node `< compact.len()`.
            let val = unsafe {
                finish_compact_1_row::<NO_NAN>(compact, tail_nodes[ti] as usize, row_ptr)
            };
            tile_vals[r & MASK] = val;
            ti += 1;
        }

        let mut j = 0usize;
        while j < vec_rows {
            let v = loadu_f64x8((&tile_vals[j..j + 8]).try_into().unwrap());
            add_store_f64x8((&mut sub_out[j..j + 8]).try_into().unwrap(), v);
            j += 8;
        }
    }
}

/// Evaluates one Hybrid Top-6 (`d > 6`) tree with `TreeNode` tail across `vec_rows = 1 << SHIFT`
/// (`vec_rows in {16, 32, 64}`, `<= HYBRID_SUB_TILE`) using pure-`cm_buf` levels `0..6`.
#[target_feature(enable = "avx512f,avx512dq,avx512vl")]
#[inline(never)]
#[allow(unsafe_code, clippy::too_many_arguments)]
unsafe fn eval_hybrid_top3_cm_treenode_scalar<
    const MIXED_DEF: bool,
    const TAIL_CMP: u8,
    const NO_NAN: bool,
    const SHIFT: i32,
>(
    arr: &FlatArrayTreeF32,
    cont_nodes: &[u32; ARRAY_TREE_MAX_LEAVES],
    cont_mask: u64,
    nodes: &[TreeNode],
    cm_buf: &[f32],
    sub_data: &[f32],
    row_stride: usize,
    sub_out: &mut [f64],
    tile_vals: &mut [f64; HYBRID_SUB_TILE],
    tail_rows: &mut [u16; HYBRID_SUB_TILE],
    tail_nodes: &mut [u32; HYBRID_SUB_TILE],
) {
    const MASK: usize = HYBRID_SUB_TILE - 1;
    let vec_rows = 1usize << (SHIFT as u32);
    debug_assert!(vec_rows <= HYBRID_SUB_TILE);
    let cm_ptr = cm_buf.as_ptr();
    let sub_ptr = sub_data.as_ptr();
    let leaves_ptr = arr.leaves.as_ptr();
    let tables = ArrayTables512::load::<6, MIXED_DEF>(arr, _mm512_setzero_si512());
    let mut slots = [0u32; 16];

    if cont_mask == u64::MAX {
        let mut lr = 0usize;
        let mut row_off = 0usize;
        while lr < vec_rows {
            // SAFETY: `row_off + 16 * row_stride <= sub_data.len()`.
            let base = unsafe { sub_ptr.add(row_off) };
            // SAFETY: Caller verified bounds for `cm_buf`.
            let leaf_slots =
                unsafe { tables.eval_16_leaves_top3_cm::<6, MIXED_DEF, SHIFT>(arr, cm_ptr, lr) };
            storeu_u32x16(&mut slots, leaf_slots);
            // SAFETY: `base` covers `16 * row_stride` live `f32`s.
            let ptrs = unsafe { contiguous_row_ptrs16(base, row_stride) };
            let ids: [usize; 16] = core::array::from_fn(|k| cont_nodes[slots[k] as usize] as usize);
            // SAFETY: Every `cont_nodes[0..64]` is a validated internal node `< nodes.len()`.
            let leaves = unsafe {
                finish_f32_16_leaf_nodes_rows_mode::<TAIL_CMP, true, NO_NAN>(nodes, ids, ptrs)
            };
            let vals = leaves.map(|n| n.threshold_or_value);
            add_f64x16_in_place((&mut sub_out[lr..lr + 16]).try_into().unwrap(), &vals);
            lr += 16;
            row_off += 16 * row_stride;
        }
    } else if cont_mask.count_ones() >= HYBRID_DENSE_FRONTIER_MIN_SLOTS {
        let mut lr = 0usize;
        let mut row_off = 0usize;
        while lr < vec_rows {
            // SAFETY: `row_off + 16 * row_stride <= sub_data.len()`.
            let base = unsafe { sub_ptr.add(row_off) };
            // SAFETY: Caller verified bounds for `cm_buf`.
            let leaf_slots =
                unsafe { tables.eval_16_leaves_top3_cm::<6, MIXED_DEF, SHIFT>(arr, cm_ptr, lr) };
            storeu_u32x16(&mut slots, leaf_slots);
            if !any_cont_u32x16(cont_mask, &slots) {
                // SAFETY: All 16 lanes are masked to `0..64`.
                unsafe {
                    acc_leaves_16(
                        leaves_ptr,
                        leaf_slots,
                        (&mut sub_out[lr..lr + 16]).try_into().unwrap(),
                    );
                }
            } else {
                // SAFETY: `base` covers `16 * row_stride` live `f32`s.
                let ptrs = unsafe { contiguous_row_ptrs16(base, row_stride) };
                let ids: [usize; 16] =
                    core::array::from_fn(|k| cont_nodes[slots[k] as usize] as usize);
                // SAFETY: Validated nodes `< nodes.len()`.
                let leaves = unsafe {
                    finish_f32_16_leaf_nodes_rows_mode::<TAIL_CMP, false, NO_NAN>(nodes, ids, ptrs)
                };
                let vals = leaves.map(|n| n.threshold_or_value);
                add_f64x16_in_place((&mut sub_out[lr..lr + 16]).try_into().unwrap(), &vals);
            }
            lr += 16;
            row_off += 16 * row_stride;
        }
    } else {
        let mut tail_count = 0usize;
        let mut lr = 0usize;
        while lr < vec_rows {
            // SAFETY: Caller verified bounds for `cm_buf`.
            let leaf_slots =
                unsafe { tables.eval_16_leaves_top3_cm::<6, MIXED_DEF, SHIFT>(arr, cm_ptr, lr) };
            storeu_u32x16(&mut slots, leaf_slots);
            if !any_cont_u32x16(cont_mask, &slots) {
                let lo8 = _mm512_castsi512_si256(leaf_slots);
                let hi8 = _mm512_extracti64x4_epi64::<1>(leaf_slots);
                // SAFETY: Every lane of `lo8` is masked to `0..64`.
                let v_lo = unsafe { gather_f64x8(lo8, leaves_ptr) };
                // SAFETY: Every lane of `hi8` is masked to `0..64`.
                let v_hi = unsafe { gather_f64x8(hi8, leaves_ptr) };
                storeu_f64x8((&mut tile_vals[lr..lr + 8]).try_into().unwrap(), v_lo);
                storeu_f64x8((&mut tile_vals[lr + 8..lr + 16]).try_into().unwrap(), v_hi);
            } else {
                for (lane, &s) in slots.iter().enumerate() {
                    let slot = s as usize;
                    tile_vals[lr + lane] = arr.leaves[slot];
                    let is_cont = ((cont_mask >> slot) & 1) as usize;
                    tail_rows[tail_count & MASK] = (lr + lane) as u16;
                    tail_nodes[tail_count & MASK] = cont_nodes[slot];
                    tail_count += is_cont;
                }
            }
            lr += 16;
        }

        let mut ti = 0usize;
        while ti + 16 <= tail_count {
            let local_rows: [usize; 16] = core::array::from_fn(|k| tail_rows[ti + k] as usize);
            let node_ids: [usize; 16] = core::array::from_fn(|k| tail_nodes[ti + k] as usize);
            let row_ptrs: [*const f32; 16] = core::array::from_fn(|k| {
                // SAFETY: Every compacted `local_rows[k] < vec_rows`.
                unsafe { sub_ptr.add(local_rows[k] * row_stride) }
            });
            // SAFETY: Every compacted `node_ids[k]` is a validated internal node `< nodes.len()`.
            let leaves = unsafe {
                finish_f32_16_leaf_nodes_rows_mode::<TAIL_CMP, true, NO_NAN>(
                    nodes, node_ids, row_ptrs,
                )
            };
            for k in 0..16 {
                tile_vals[local_rows[k] & MASK] = leaves[k].threshold_or_value;
            }
            ti += 16;
        }
        if ti + 8 <= tail_count {
            let local_rows: [usize; 8] = core::array::from_fn(|k| tail_rows[ti + k] as usize);
            let node_ids: [usize; 8] = core::array::from_fn(|k| tail_nodes[ti + k] as usize);
            let row_ptrs: [*const f32; 8] = core::array::from_fn(|k| {
                // SAFETY: Every compacted `local_rows[k] < vec_rows`.
                unsafe { sub_ptr.add(local_rows[k] * row_stride) }
            });
            // SAFETY: Validated internal nodes `< nodes.len()`.
            let leaves = unsafe {
                finish_f32_8_leaf_nodes_rows_mode::<TAIL_CMP, true, NO_NAN>(
                    nodes, node_ids, row_ptrs,
                )
            };
            for k in 0..8 {
                tile_vals[local_rows[k] & MASK] = leaves[k].threshold_or_value;
            }
            ti += 8;
        }
        if ti + 4 <= tail_count {
            let local_rows: [usize; 4] = core::array::from_fn(|k| tail_rows[ti + k] as usize);
            let node_ids: [usize; 4] = core::array::from_fn(|k| tail_nodes[ti + k] as usize);
            let row_ptrs: [*const f32; 4] = core::array::from_fn(|k| {
                // SAFETY: Every compacted `local_rows[k] < vec_rows`.
                unsafe { sub_ptr.add(local_rows[k] * row_stride) }
            });
            // SAFETY: Validated internal nodes `< nodes.len()`.
            let leaves = unsafe {
                finish_f32_4_leaf_nodes_rows_mode::<TAIL_CMP, true, NO_NAN>(
                    nodes, node_ids, row_ptrs,
                )
            };
            for k in 0..4 {
                tile_vals[local_rows[k] & MASK] = leaves[k].threshold_or_value;
            }
            ti += 4;
        }
        while ti < tail_count {
            let r = tail_rows[ti] as usize;
            // SAFETY: `r < vec_rows`.
            let row_ptr = unsafe { sub_ptr.add(r * row_stride) };
            // SAFETY: Validated internal node `< nodes.len()`.
            let leaf = unsafe {
                finish_f32_1_leaf_node_from_internal_mode::<TAIL_CMP, NO_NAN>(
                    nodes,
                    tail_nodes[ti] as usize,
                    row_ptr,
                )
            };
            tile_vals[r & MASK] = leaf.threshold_or_value;
            ti += 1;
        }

        let mut j = 0usize;
        while j < vec_rows {
            let v = loadu_f64x8((&tile_vals[j..j + 8]).try_into().unwrap());
            add_store_f64x8((&mut sub_out[j..j + 8]).try_into().unwrap(), v);
            j += 8;
        }
    }
}

#[allow(unsafe_code, clippy::too_many_arguments)]
fn eval_hybrid_top3_cm_compact_dispatch(
    arr: &FlatArrayTreeF32,
    cont_nodes: &[u32; ARRAY_TREE_MAX_LEAVES],
    cont_mask: u64,
    compact: &[CompactNodeF32],
    mixed_def: bool,
    no_nan: bool,
    cm_slice: &[f32],
    src_slice: &[f32],
    row_stride: usize,
    vec_rows: usize,
    vec_out: &mut [f64],
    hs: &mut HybridScalarScratchRef<'_>,
) {
    type FnPtr = unsafe fn(
        &FlatArrayTreeF32,
        &[u32; ARRAY_TREE_MAX_LEAVES],
        u64,
        &[CompactNodeF32],
        &[f32],
        &[f32],
        usize,
        &mut [f64],
        &mut [f64; HYBRID_SUB_TILE],
        &mut [u16; HYBRID_SUB_TILE],
        &mut [u32; HYBRID_SUB_TILE],
    );
    let f: FnPtr = match (vec_rows, mixed_def, no_nan) {
        (64, false, true) => eval_hybrid_top3_cm_compact_scalar::<false, true, 6>,
        (64, false, false) => eval_hybrid_top3_cm_compact_scalar::<false, false, 6>,
        (64, true, _) => eval_hybrid_top3_cm_compact_scalar::<true, false, 6>,
        (32, false, true) => eval_hybrid_top3_cm_compact_scalar::<false, true, 5>,
        (32, false, false) => eval_hybrid_top3_cm_compact_scalar::<false, false, 5>,
        (32, true, _) => eval_hybrid_top3_cm_compact_scalar::<true, false, 5>,
        (16, false, true) => eval_hybrid_top3_cm_compact_scalar::<false, true, 4>,
        (16, false, false) => eval_hybrid_top3_cm_compact_scalar::<false, false, 4>,
        (16, true, _) => eval_hybrid_top3_cm_compact_scalar::<true, false, 4>,
        _ => unreachable!("vec_rows must be 16, 32, or 64"),
    };
    // SAFETY: Runtime AVX-512 support and all bounds verified by caller.
    unsafe {
        f(
            arr,
            cont_nodes,
            cont_mask,
            compact,
            cm_slice,
            src_slice,
            row_stride,
            vec_out,
            hs.tile_vals,
            hs.tail_rows,
            hs.tail_nodes,
        );
    }
}

#[allow(unsafe_code, clippy::too_many_arguments)]
fn eval_hybrid_top3_cm_treenode_dispatch(
    arr: &FlatArrayTreeF32,
    cont_nodes: &[u32; ARRAY_TREE_MAX_LEAVES],
    cont_mask: u64,
    nodes: &[TreeNode],
    mixed_def: bool,
    tail_cmp_mode: u8,
    no_nan: bool,
    cm_slice: &[f32],
    src_slice: &[f32],
    row_stride: usize,
    vec_rows: usize,
    vec_out: &mut [f64],
    hs: &mut HybridScalarScratchRef<'_>,
) {
    type FnPtr = unsafe fn(
        &FlatArrayTreeF32,
        &[u32; ARRAY_TREE_MAX_LEAVES],
        u64,
        &[TreeNode],
        &[f32],
        &[f32],
        usize,
        &mut [f64],
        &mut [f64; HYBRID_SUB_TILE],
        &mut [u16; HYBRID_SUB_TILE],
        &mut [u32; HYBRID_SUB_TILE],
    );
    let f: FnPtr = match (vec_rows, mixed_def, tail_cmp_mode, no_nan) {
        (64, false, NUM_CMP_LE, true) => {
            eval_hybrid_top3_cm_treenode_scalar::<false, NUM_CMP_LE, true, 6>
        }
        (64, false, NUM_CMP_LE, false) => {
            eval_hybrid_top3_cm_treenode_scalar::<false, NUM_CMP_LE, false, 6>
        }
        (64, true, NUM_CMP_LE, _) => {
            eval_hybrid_top3_cm_treenode_scalar::<true, NUM_CMP_LE, false, 6>
        }
        (64, false, NUM_CMP_LT, true) => {
            eval_hybrid_top3_cm_treenode_scalar::<false, NUM_CMP_LT, true, 6>
        }
        (64, false, NUM_CMP_LT, false) => {
            eval_hybrid_top3_cm_treenode_scalar::<false, NUM_CMP_LT, false, 6>
        }
        (64, true, NUM_CMP_LT, _) => {
            eval_hybrid_top3_cm_treenode_scalar::<true, NUM_CMP_LT, false, 6>
        }
        (64, false, _, true) => {
            eval_hybrid_top3_cm_treenode_scalar::<false, NUM_CMP_MIXED, true, 6>
        }
        (64, false, _, false) => {
            eval_hybrid_top3_cm_treenode_scalar::<false, NUM_CMP_MIXED, false, 6>
        }
        (64, true, _, _) => eval_hybrid_top3_cm_treenode_scalar::<true, NUM_CMP_MIXED, false, 6>,
        (32, false, NUM_CMP_LE, true) => {
            eval_hybrid_top3_cm_treenode_scalar::<false, NUM_CMP_LE, true, 5>
        }
        (32, false, NUM_CMP_LE, false) => {
            eval_hybrid_top3_cm_treenode_scalar::<false, NUM_CMP_LE, false, 5>
        }
        (32, true, NUM_CMP_LE, _) => {
            eval_hybrid_top3_cm_treenode_scalar::<true, NUM_CMP_LE, false, 5>
        }
        (32, false, NUM_CMP_LT, true) => {
            eval_hybrid_top3_cm_treenode_scalar::<false, NUM_CMP_LT, true, 5>
        }
        (32, false, NUM_CMP_LT, false) => {
            eval_hybrid_top3_cm_treenode_scalar::<false, NUM_CMP_LT, false, 5>
        }
        (32, true, NUM_CMP_LT, _) => {
            eval_hybrid_top3_cm_treenode_scalar::<true, NUM_CMP_LT, false, 5>
        }
        (32, false, _, true) => {
            eval_hybrid_top3_cm_treenode_scalar::<false, NUM_CMP_MIXED, true, 5>
        }
        (32, false, _, false) => {
            eval_hybrid_top3_cm_treenode_scalar::<false, NUM_CMP_MIXED, false, 5>
        }
        (32, true, _, _) => eval_hybrid_top3_cm_treenode_scalar::<true, NUM_CMP_MIXED, false, 5>,
        (16, false, NUM_CMP_LE, true) => {
            eval_hybrid_top3_cm_treenode_scalar::<false, NUM_CMP_LE, true, 4>
        }
        (16, false, NUM_CMP_LE, false) => {
            eval_hybrid_top3_cm_treenode_scalar::<false, NUM_CMP_LE, false, 4>
        }
        (16, true, NUM_CMP_LE, _) => {
            eval_hybrid_top3_cm_treenode_scalar::<true, NUM_CMP_LE, false, 4>
        }
        (16, false, NUM_CMP_LT, true) => {
            eval_hybrid_top3_cm_treenode_scalar::<false, NUM_CMP_LT, true, 4>
        }
        (16, false, NUM_CMP_LT, false) => {
            eval_hybrid_top3_cm_treenode_scalar::<false, NUM_CMP_LT, false, 4>
        }
        (16, true, NUM_CMP_LT, _) => {
            eval_hybrid_top3_cm_treenode_scalar::<true, NUM_CMP_LT, false, 4>
        }
        (16, false, _, true) => {
            eval_hybrid_top3_cm_treenode_scalar::<false, NUM_CMP_MIXED, true, 4>
        }
        (16, false, _, false) => {
            eval_hybrid_top3_cm_treenode_scalar::<false, NUM_CMP_MIXED, false, 4>
        }
        (16, true, _, _) => eval_hybrid_top3_cm_treenode_scalar::<true, NUM_CMP_MIXED, false, 4>,
        _ => unreachable!("vec_rows must be 16, 32, or 64"),
    };
    // SAFETY: Runtime AVX-512 support and all bounds verified by caller.
    unsafe {
        f(
            arr,
            cont_nodes,
            cont_mask,
            nodes,
            cm_slice,
            src_slice,
            row_stride,
            vec_out,
            hs.tile_vals,
            hs.tail_rows,
            hs.tail_nodes,
        );
    }
}

/// Evaluates one Hybrid Top-6 (`d > 6`) tree using precompiled `plan.compact_arena` when
/// available (zero per-call compaction overhead across any `tile_rows >= 8`), falling back to
/// `eval_loaded_hybrid_scalar_mode` when `compact_opt` is `None`.
#[allow(unsafe_code, clippy::too_many_arguments)]
fn eval_loaded_hybrid_scalar_planned(
    arr: &FlatArrayTreeF32,
    cont_nodes: &[u32; ARRAY_TREE_MAX_LEAVES],
    compact_opt: Option<&[CompactNodeF32]>,
    cont_mask: u64,
    any_default_right: bool,
    no_nan: bool,
    tail_cmp_mode: u8,
    tree_n_features: usize,
    nodes: &[TreeNode],
    data: &[f32],
    n_cols: usize,
    row_start: usize,
    tile_out: &mut [f64],
    tile_vals: &mut [f64; HYBRID_SUB_TILE],
    tail_rows: &mut [u16; HYBRID_SUB_TILE],
    tail_nodes: &mut [u32; HYBRID_SUB_TILE],
) {
    if let Some(compact) = compact_opt {
        debug_assert!(is_avx512_available());
        let mixed_def = any_default_right && !no_nan;
        if cont_mask == u64::MAX {
            match (mixed_def, no_nan) {
                // SAFETY: Runtime AVX-512 support and all bounds verified by caller.
                (false, true) => unsafe {
                    eval_hybrid_dense_compact_scalar::<false, true>(
                        arr, cont_nodes, compact, data, n_cols, row_start, tile_out,
                    );
                },
                // SAFETY: Same contract.
                (false, false) => unsafe {
                    eval_hybrid_dense_compact_scalar::<false, false>(
                        arr, cont_nodes, compact, data, n_cols, row_start, tile_out,
                    );
                },
                // SAFETY: Same contract.
                (true, _) => unsafe {
                    eval_hybrid_dense_compact_scalar::<true, false>(
                        arr, cont_nodes, compact, data, n_cols, row_start, tile_out,
                    );
                },
            }
        } else if cont_mask.count_ones() >= HYBRID_DENSE_FRONTIER_MIN_SLOTS {
            match (mixed_def, no_nan) {
                // SAFETY: Runtime AVX-512 support and all bounds verified by caller.
                (false, true) => unsafe {
                    eval_hybrid_mostly_dense_compact_scalar::<false, true>(
                        arr, cont_nodes, cont_mask, compact, data, n_cols, row_start, tile_out,
                    );
                },
                // SAFETY: Same contract.
                (false, false) => unsafe {
                    eval_hybrid_mostly_dense_compact_scalar::<false, false>(
                        arr, cont_nodes, cont_mask, compact, data, n_cols, row_start, tile_out,
                    );
                },
                // SAFETY: Same contract.
                (true, _) => unsafe {
                    eval_hybrid_mostly_dense_compact_scalar::<true, false>(
                        arr, cont_nodes, cont_mask, compact, data, n_cols, row_start, tile_out,
                    );
                },
            }
        } else {
            match (mixed_def, no_nan) {
                // SAFETY: Runtime AVX-512 support and all bounds verified by caller.
                (false, true) => unsafe {
                    eval_hybrid_sparse_compact_scalar::<false, true>(
                        arr, cont_nodes, cont_mask, compact, data, n_cols, row_start, tile_out,
                        tile_vals, tail_rows, tail_nodes,
                    );
                },
                // SAFETY: Same contract.
                (false, false) => unsafe {
                    eval_hybrid_sparse_compact_scalar::<false, false>(
                        arr, cont_nodes, cont_mask, compact, data, n_cols, row_start, tile_out,
                        tile_vals, tail_rows, tail_nodes,
                    );
                },
                // SAFETY: Same contract.
                (true, _) => unsafe {
                    eval_hybrid_sparse_compact_scalar::<true, false>(
                        arr, cont_nodes, cont_mask, compact, data, n_cols, row_start, tile_out,
                        tile_vals, tail_rows, tail_nodes,
                    );
                },
            }
        }
        return;
    }
    eval_loaded_hybrid_scalar_mode(
        arr,
        cont_nodes,
        cont_mask,
        any_default_right,
        no_nan,
        tail_cmp_mode,
        tree_n_features,
        nodes,
        data,
        n_cols,
        row_start,
        tile_out,
        tile_vals,
        tail_rows,
        tail_nodes,
    );
}

/// Evaluates an L2-bounded [`CompiledFlatPlan`] tree block `[blk_start..blk_end]` across
/// `tile_rows` using SMT-adaptive `R×P` (`R in {16, 32, 64}`, `P <= 64`) 64B-aligned L1d
/// transposition for gather-free Top-3 (`levels 0..=2`) and bank-conflict-free `cm_buf` levels
/// `3..5`.
///
/// Reuses the worker-hoisted 64B-aligned `cm_buf` (zero per-chunk zeroing). When `init_base_score`
/// is `Some`, accumulates each sub-tile in a `512 B` L1d-resident `acc_buf` (optionally applying
/// `fused_post_transform` in L1d) and writes `tile_out` **once**, skipping upfront `tile_out.fill`.
#[inline(never)]
#[allow(clippy::too_many_arguments)]
fn eval_flat_block_top3_transposed_avx512(
    trees: &[FlatTree],
    plan: &CompiledFlatPlan,
    tree_offset: usize,
    blk_start: usize,
    blk_end: usize,
    chunk_has_nan: bool,
    init_base_score: Option<f64>,
    fused_post_transform: Option<PostTransform>,
    data: &[f32],
    logical_cols: usize,
    row_stride: usize,
    row_start: usize,
    sub_tile_cap: usize,
    tile_out: &mut [f64],
    cm_buf: &mut CacheLineAligned<[f32; FLAT_TOP3_TRANSPOSE_ROWS * COL_MAJOR_TILE_MAX_COLS]>,
    mut hybrid_scratch: Option<HybridScalarScratchRef<'_>>,
) {
    let tile_rows = tile_out.len();
    let no_nan = !chunk_has_nan;
    let step_cap = sub_tile_cap.min(FLAT_TOP3_TRANSPOSE_ROWS);
    let mut acc_buf = [0.0f64; FLAT_TOP3_TRANSPOSE_ROWS];

    let mut sub_off = 0usize;
    while sub_off < tile_rows {
        let rem_rows = tile_rows - sub_off;
        // Always step vector sub-tiles by exact power-of-two heights `{64, 32, 16}` so `cm_buf`
        // column stride is `1 << SHIFT` (`SHIFT in {6, 5, 4}`) for bijective 16-bank gathers.
        let (sub_len, vec_rows) = if rem_rows >= step_cap {
            (step_cap, step_cap)
        } else if rem_rows >= 32 {
            (32, 32)
        } else if rem_rows >= 16 {
            (16, 16)
        } else {
            (rem_rows, 0)
        };
        let rem = sub_len - vec_rows;
        let sub_data_start = (row_start + sub_off) * row_stride;

        let sub_dst: &mut [f64] = if let Some(base_score) = init_base_score {
            let s = &mut acc_buf[..sub_len];
            s.fill(base_score);
            s
        } else {
            &mut tile_out[sub_off..sub_off + sub_len]
        };

        if vec_rows > 0 {
            let src_slice = &data[sub_data_start..sub_data_start + vec_rows * row_stride];
            let cm_slice = &mut cm_buf.value[..vec_rows * logical_cols];
            transpose_rm_to_cm_f32_avx512_strided(
                src_slice,
                vec_rows,
                logical_cols,
                row_stride,
                cm_slice,
            );

            let vec_out = &mut sub_dst[..vec_rows];
            for (blk_idx, tree) in trees[blk_start..blk_end].iter().enumerate() {
                let plan_t = tree_offset + blk_start + blk_idx;
                let meta = plan.meta[plan_t];
                let d_tag = meta.depth_tag as usize;
                if d_tag == 0 {
                    let leaf_val = tree.nodes()[0].threshold_or_value;
                    for acc in vec_out.iter_mut() {
                        *acc += leaf_val;
                    }
                } else if d_tag <= ARRAY_TREE_MAX_DEPTH {
                    eval_loaded_scalar_top3_cm(
                        &plan.top6_soa[plan_t],
                        d_tag,
                        meta.any_top6_default_right && chunk_has_nan,
                        cm_slice,
                        vec_rows,
                        vec_out,
                    );
                } else {
                    let hs = hybrid_scratch
                        .as_mut()
                        .expect("deep planned flat tree requires HybridScalarScratchRef");
                    let arr = &plan.top6_soa[plan_t];
                    let cont_nodes = &plan.hybrid_cont_nodes[meta.hybrid_cont_idx as usize];
                    let mixed_def = meta.any_top6_default_right && chunk_has_nan;
                    if meta.compact_len > 0 {
                        let c_off = meta.compact_offset as usize;
                        let compact = &plan.compact_arena[c_off..c_off + meta.compact_len as usize];
                        eval_hybrid_top3_cm_compact_dispatch(
                            arr,
                            cont_nodes,
                            meta.cont_mask,
                            compact,
                            mixed_def,
                            no_nan,
                            cm_slice,
                            src_slice,
                            row_stride,
                            vec_rows,
                            vec_out,
                            hs,
                        );
                    } else {
                        eval_hybrid_top3_cm_treenode_dispatch(
                            arr,
                            cont_nodes,
                            meta.cont_mask,
                            tree.nodes(),
                            mixed_def,
                            meta.tail_cmp_mode,
                            no_nan,
                            cm_slice,
                            src_slice,
                            row_stride,
                            vec_rows,
                            vec_out,
                            hs,
                        );
                    }
                }
            }
        }

        if rem > 0 {
            let tail_row_start = row_start + sub_off + vec_rows;
            let rem_out = &mut sub_dst[vec_rows..sub_len];
            for (blk_idx, tree) in trees[blk_start..blk_end].iter().enumerate() {
                let plan_t = tree_offset + blk_start + blk_idx;
                let meta = plan.meta[plan_t];
                let d_tag = meta.depth_tag as usize;
                if d_tag == 0 {
                    let leaf_val = tree.nodes()[0].threshold_or_value;
                    for acc in rem_out.iter_mut() {
                        *acc += leaf_val;
                    }
                } else if d_tag <= ARRAY_TREE_MAX_DEPTH {
                    eval_loaded_scalar(
                        &plan.top6_soa[plan_t],
                        d_tag,
                        meta.any_top6_default_right && chunk_has_nan,
                        data,
                        row_stride,
                        tail_row_start,
                        rem_out,
                    );
                } else {
                    let hs = hybrid_scratch
                        .as_mut()
                        .expect("deep planned flat tree requires HybridScalarScratchRef");
                    let compact_opt = if meta.compact_len > 0 {
                        let c_off = meta.compact_offset as usize;
                        Some(&plan.compact_arena[c_off..c_off + meta.compact_len as usize])
                    } else {
                        None
                    };
                    eval_loaded_hybrid_scalar_planned(
                        &plan.top6_soa[plan_t],
                        &plan.hybrid_cont_nodes[meta.hybrid_cont_idx as usize],
                        compact_opt,
                        meta.cont_mask,
                        meta.any_top6_default_right && chunk_has_nan,
                        no_nan,
                        meta.tail_cmp_mode,
                        tree.n_features(),
                        tree.nodes(),
                        data,
                        row_stride,
                        tail_row_start,
                        rem_out,
                        hs.tile_vals,
                        hs.tail_rows,
                        hs.tail_nodes,
                    );
                }
            }
        }

        if init_base_score.is_some() {
            let acc_slice = &mut acc_buf[..sub_len];
            if let Some(pt) = fused_post_transform {
                apply_post_transform_scalar(pt, acc_slice);
            }
            tile_out[sub_off..sub_off + sub_len].copy_from_slice(acc_slice);
        }

        sub_off += sub_len;
    }
}

#[inline(never)]
#[allow(clippy::too_many_arguments)]
fn eval_flat_block_top3_transposed_stack_cm_avx512(
    trees: &[FlatTree],
    plan: &CompiledFlatPlan,
    tree_offset: usize,
    blk_start: usize,
    blk_end: usize,
    chunk_has_nan: bool,
    init_base_score: Option<f64>,
    fused_post_transform: Option<PostTransform>,
    data: &[f32],
    logical_cols: usize,
    row_stride: usize,
    row_start: usize,
    sub_tile_cap: usize,
    tile_out: &mut [f64],
    hybrid_scratch: Option<HybridScalarScratchRef<'_>>,
) {
    let mut cm_buf =
        CacheLineAligned::new([0.0f32; FLAT_TOP3_TRANSPOSE_ROWS * COL_MAJOR_TILE_MAX_COLS]);
    eval_flat_block_top3_transposed_avx512(
        trees,
        plan,
        tree_offset,
        blk_start,
        blk_end,
        chunk_has_nan,
        init_base_score,
        fused_post_transform,
        data,
        logical_cols,
        row_stride,
        row_start,
        sub_tile_cap,
        tile_out,
        &mut cm_buf,
        hybrid_scratch,
    );
}

/// Zero-transpose AVX-512 `ColMajorView<f32>` Top-3 (`d <= 6`) evaluator: copies contiguous
/// column slices directly into 64-byte-aligned `cm_buf` (`SHIFT in {6, 5, 4}`) with **zero**
/// `CM -> RM` or `RM -> CM` transposes and evaluates levels `0..6` bank-conflict-free via
/// `eval_loaded_scalar_top3_cm`.
#[allow(clippy::too_many_arguments)]
pub(super) fn eval_flat_col_major_top3_avx512(
    trees: &[FlatTree],
    plan: &CompiledFlatPlan,
    tree_offset: usize,
    base_score: f64,
    post_transform: PostTransform,
    raw_margin: bool,
    view: ColMajorView<'_, f32>,
    row_start: usize,
    sub_tile_cap: usize,
    tile_out: &mut [f64],
    cm_buf: &mut CacheLineAligned<[f32; FLAT_TOP3_TRANSPOSE_ROWS * COL_MAJOR_TILE_MAX_COLS]>,
) -> Result<()> {
    assert!(is_avx512_available());
    let tile_rows = tile_out.len();
    let n_cols = view.n_cols();
    if tile_rows == 0 {
        return Ok(());
    }
    let step_cap = sub_tile_cap.min(FLAT_TOP3_TRANSPOSE_ROWS);
    let mut acc_buf = [0.0f64; FLAT_TOP3_TRANSPOSE_ROWS];
    let mut tail_rm = [0.0f32; 15 * COL_MAJOR_TILE_MAX_COLS];

    let mut tile_initialized = false;
    let mut post_transform_done = false;
    let mut blk_start = 0usize;
    while blk_start < trees.len() {
        let mut blk_end = blk_start;
        let mut blk_bytes = 0usize;
        while blk_end < trees.len() {
            let plan_t = tree_offset + blk_end;
            let meta = plan.meta[plan_t];
            let d_tag = meta.depth_tag as usize;
            let t_bytes = if d_tag == 0 {
                0
            } else {
                core::mem::size_of::<FlatArrayTreeF32>()
            };
            if blk_end > blk_start && blk_bytes + t_bytes > L2_FLAT_TRANSPOSE_TREE_BUDGET {
                break;
            }
            blk_bytes += t_bytes;
            blk_end += 1;
        }
        let is_last_blk = blk_end == trees.len();
        let init_base_score = if !tile_initialized {
            Some(base_score)
        } else {
            None
        };
        let fused_pt = if is_last_blk && !raw_margin && init_base_score.is_some() {
            Some(post_transform)
        } else {
            None
        };

        let mut sub_off = 0usize;
        while sub_off < tile_rows {
            let rem_rows = tile_rows - sub_off;
            let (sub_len, vec_rows) = if rem_rows >= step_cap {
                (step_cap, step_cap)
            } else if rem_rows >= 32 {
                (32, 32)
            } else if rem_rows >= 16 {
                (16, 16)
            } else {
                (rem_rows, 0)
            };
            let rem = sub_len - vec_rows;
            let global_sub = row_start + sub_off;

            let sub_dst: &mut [f64] = if let Some(bs) = init_base_score {
                let s = &mut acc_buf[..sub_len];
                s.fill(bs);
                s
            } else {
                &mut tile_out[sub_off..sub_off + sub_len]
            };

            if vec_rows > 0 {
                let cm_slice = &mut cm_buf.value[..vec_rows * n_cols];
                for c in 0..n_cols {
                    let src_col = view.col_slice(c, global_sub..global_sub + vec_rows)?;
                    cm_slice[c * vec_rows..(c + 1) * vec_rows].copy_from_slice(src_col);
                }
                let sub_has_nan = slice_has_nan_f32(cm_slice);
                let vec_out = &mut sub_dst[..vec_rows];
                for (blk_idx, tree) in trees[blk_start..blk_end].iter().enumerate() {
                    let plan_t = tree_offset + blk_start + blk_idx;
                    let meta = plan.meta[plan_t];
                    let d_tag = meta.depth_tag as usize;
                    if d_tag == 0 {
                        let leaf_val = tree.nodes()[0].threshold_or_value;
                        for acc in vec_out.iter_mut() {
                            *acc += leaf_val;
                        }
                    } else {
                        eval_loaded_scalar_top3_cm(
                            &plan.top6_soa[plan_t],
                            d_tag,
                            meta.any_top6_default_right && sub_has_nan,
                            cm_slice,
                            vec_rows,
                            vec_out,
                        );
                    }
                }
            }

            if rem > 0 {
                let tail_start = global_sub + vec_rows;
                let rm_slice = &mut tail_rm[..rem * n_cols];
                transpose_cm_to_rm_strided_f32_avx512(view, tail_start, rem, n_cols, rm_slice)?;
                let tail_has_nan = slice_has_nan_f32(rm_slice);
                let rem_out = &mut sub_dst[vec_rows..sub_len];
                for (blk_idx, tree) in trees[blk_start..blk_end].iter().enumerate() {
                    let plan_t = tree_offset + blk_start + blk_idx;
                    let meta = plan.meta[plan_t];
                    let d_tag = meta.depth_tag as usize;
                    if d_tag == 0 {
                        let leaf_val = tree.nodes()[0].threshold_or_value;
                        for acc in rem_out.iter_mut() {
                            *acc += leaf_val;
                        }
                    } else {
                        eval_loaded_scalar(
                            &plan.top6_soa[plan_t],
                            d_tag,
                            meta.any_top6_default_right && tail_has_nan,
                            rm_slice,
                            n_cols,
                            0,
                            rem_out,
                        );
                    }
                }
            }

            if init_base_score.is_some() {
                if let Some(pt) = fused_pt {
                    apply_post_transform_scalar(pt, &mut acc_buf[..sub_len]);
                }
                tile_out[sub_off..sub_off + sub_len].copy_from_slice(&acc_buf[..sub_len]);
            }
            sub_off += sub_len;
        }

        tile_initialized = true;
        if fused_pt.is_some() {
            post_transform_done = true;
        }
        blk_start = blk_end;
    }

    if !tile_initialized {
        tile_out.fill(base_score);
    }
    if !raw_margin && !post_transform_done {
        apply_post_transform_scalar(post_transform, tile_out);
    }
    Ok(())
}

/// Evaluates one scalar (`num_outputs == 1`) pure-numerical [`FlatTree`] tile on `RowMajor<f32>`
/// directly from an immutable [`CompiledFlatPlan`] (zero per-call BFS or `CompactNodeF32` rebuild,
/// lowering SIMD dispatch to `tile_rows >= 8` and engaging SMT-adaptive `R×P` (`R in {16, 32, 64}`)
/// pure-`cm_buf` L1d transpose when permitted and `sum(eff_top3_depth) >= logical_cols`).
#[allow(clippy::too_many_arguments)]
pub(super) fn eval_tile_scalar_planned_avx512(
    trees: &[FlatTree],
    plan: &CompiledFlatPlan,
    tree_offset: usize,
    base_score: f64,
    post_transform: PostTransform,
    raw_margin: bool,
    data: &[f32],
    logical_cols: usize,
    row_stride: usize,
    row_start: usize,
    tile_out: &mut [f64],
    active_threads: usize,
    allow_cm_retranspose: bool,
    mut cm_buf: Option<
        &mut CacheLineAligned<[f32; FLAT_TOP3_TRANSPOSE_ROWS * COL_MAJOR_TILE_MAX_COLS]>,
    >,
    mut hybrid_scratch: Option<HybridScalarScratchRef<'_>>,
) {
    let n_cols = row_stride;
    assert!(is_avx512_available());
    assert!(logical_cols <= row_stride && row_stride <= AVX512_MAX_GATHER_COLS);
    let tile_rows = tile_out.len();
    if tile_rows == 0 {
        return;
    }
    assert!(
        row_start
            .checked_add(tile_rows)
            .and_then(|end| end.checked_mul(row_stride))
            .is_some_and(|n| n <= data.len()),
        "validated AVX-512 planned scalar tile row bounds violated"
    );
    for tree in trees {
        if tree.max_depth() > 0 {
            assert!(
                tree.n_features() <= logical_cols,
                "validated AVX-512 planned scalar tile feature bounds violated"
            );
        }
    }

    let sub_tile = avx2_f32_l1d_sub_tile(n_cols, 1);
    let chunk_has_nan =
        slice_has_nan_f32(&data[row_start * row_stride..(row_start + tile_rows) * row_stride]);
    let has_deep_trees = hybrid_scratch.is_some();
    let sub_tile_cap = if allow_cm_retranspose {
        flat_top3_transpose_sub_tile_rows(active_threads, logical_cols, has_deep_trees)
    } else {
        0
    };
    let can_transpose_shape = sub_tile_cap > 0 && tile_rows >= 32.min(sub_tile_cap);

    let mut tile_initialized = false;
    let mut post_transform_done = false;
    let mut blk_start = 0usize;
    while blk_start < trees.len() {
        let mut blk_end = blk_start;
        let mut blk_bytes = 0usize;
        let mut blk_top3_sum = 0usize;
        while blk_end < trees.len() {
            let plan_t = tree_offset + blk_end;
            let meta = plan.meta[plan_t];
            let tree_bytes = if meta.depth_tag == 0 {
                0
            } else {
                let tail_bytes = if meta.compact_len > 0 {
                    (meta.compact_len as usize)
                        .saturating_mul(core::mem::size_of::<CompactNodeF32>())
                } else if (meta.depth_tag as usize) > ARRAY_TREE_MAX_DEPTH {
                    trees[blk_end]
                        .nodes()
                        .len()
                        .saturating_mul(core::mem::size_of::<TreeNode>())
                } else {
                    0
                };
                core::mem::size_of::<FlatArrayTreeF32>().saturating_add(tail_bytes)
            };
            if blk_end > blk_start
                && blk_bytes.saturating_add(tree_bytes) > L2_FLAT_TRANSPOSE_TREE_BUDGET
            {
                break;
            }
            blk_bytes = blk_bytes.saturating_add(tree_bytes);
            blk_top3_sum = blk_top3_sum.saturating_add(usize::from(meta.eff_top3_depth));
            blk_end += 1;
        }

        if can_transpose_shape && blk_top3_sum >= logical_cols {
            let init_base = (!tile_initialized).then_some(base_score);
            let fused_pt = (!tile_initialized && blk_end == trees.len() && !raw_margin)
                .then_some(post_transform);
            if let Some(buf) = cm_buf.as_deref_mut() {
                eval_flat_block_top3_transposed_avx512(
                    trees,
                    plan,
                    tree_offset,
                    blk_start,
                    blk_end,
                    chunk_has_nan,
                    init_base,
                    fused_pt,
                    data,
                    logical_cols,
                    row_stride,
                    row_start,
                    sub_tile_cap,
                    tile_out,
                    buf,
                    hybrid_scratch
                        .as_mut()
                        .map(HybridScalarScratchRef::reborrow),
                );
            } else {
                eval_flat_block_top3_transposed_stack_cm_avx512(
                    trees,
                    plan,
                    tree_offset,
                    blk_start,
                    blk_end,
                    chunk_has_nan,
                    init_base,
                    fused_pt,
                    data,
                    logical_cols,
                    row_stride,
                    row_start,
                    sub_tile_cap,
                    tile_out,
                    hybrid_scratch
                        .as_mut()
                        .map(HybridScalarScratchRef::reborrow),
                );
            }
            tile_initialized = true;
            if fused_pt.is_some() {
                post_transform_done = true;
            }
        } else {
            if !tile_initialized {
                tile_out.fill(base_score);
                tile_initialized = true;
            }
            let mut t_idx = blk_start;
            while t_idx < blk_end {
                let lead_meta = plan.meta[tree_offset + t_idx];
                if lead_meta.depth_tag == 0 {
                    let leaf_val = trees[t_idx].nodes()[0].threshold_or_value;
                    for acc in tile_out.iter_mut() {
                        *acc += leaf_val;
                    }
                    t_idx += 1;
                    continue;
                }
                let mut batch_len = 0usize;
                let mut batch_bytes = 0usize;
                while batch_len < AVX2_F32_TREE_BATCH && t_idx + batch_len < blk_end {
                    let local_t = t_idx + batch_len;
                    let meta = plan.meta[tree_offset + local_t];
                    if meta.depth_tag == 0 {
                        break;
                    }
                    let next_bytes = if meta.compact_len > 0 {
                        core::mem::size_of::<FlatArrayTreeF32>().saturating_add(
                            (meta.compact_len as usize)
                                .saturating_mul(core::mem::size_of::<CompactNodeF32>()),
                        )
                    } else {
                        tree_batch_active_bytes(
                            &trees[local_t],
                            core::mem::size_of::<FlatArrayTreeF32>(),
                            0,
                        )
                    };
                    if batch_len > 0
                        && batch_bytes.saturating_add(next_bytes) > L1D_TREE_BATCH_BUDGET_BYTES
                    {
                        break;
                    }
                    batch_bytes = batch_bytes.saturating_add(next_bytes);
                    batch_len += 1;
                }
                if batch_len == 1 || tile_rows <= sub_tile {
                    for b in 0..batch_len {
                        let local_t = t_idx + b;
                        let plan_t = tree_offset + local_t;
                        let meta = plan.meta[plan_t];
                        let d_tag = meta.depth_tag as usize;
                        if d_tag <= ARRAY_TREE_MAX_DEPTH {
                            eval_loaded_scalar(
                                &plan.top6_soa[plan_t],
                                d_tag,
                                meta.any_top6_default_right && chunk_has_nan,
                                data,
                                n_cols,
                                row_start,
                                tile_out,
                            );
                        } else {
                            let hs = hybrid_scratch
                                .as_mut()
                                .expect("deep planned flat tree requires HybridScalarScratchRef");
                            let compact_opt = if meta.compact_len > 0 {
                                let c_off = meta.compact_offset as usize;
                                Some(&plan.compact_arena[c_off..c_off + meta.compact_len as usize])
                            } else {
                                None
                            };
                            let tree = &trees[local_t];
                            eval_loaded_hybrid_scalar_planned(
                                &plan.top6_soa[plan_t],
                                &plan.hybrid_cont_nodes[meta.hybrid_cont_idx as usize],
                                compact_opt,
                                meta.cont_mask,
                                meta.any_top6_default_right && chunk_has_nan,
                                !chunk_has_nan,
                                meta.tail_cmp_mode,
                                tree.n_features(),
                                tree.nodes(),
                                data,
                                n_cols,
                                row_start,
                                tile_out,
                                hs.tile_vals,
                                hs.tail_rows,
                                hs.tail_nodes,
                            );
                        }
                    }
                } else {
                    let mut sub_off = 0usize;
                    while sub_off < tile_rows {
                        let sub_len = (tile_rows - sub_off).min(sub_tile);
                        let sub_out = &mut tile_out[sub_off..sub_off + sub_len];
                        for b in 0..batch_len {
                            let local_t = t_idx + b;
                            let plan_t = tree_offset + local_t;
                            let meta = plan.meta[plan_t];
                            let d_tag = meta.depth_tag as usize;
                            if d_tag <= ARRAY_TREE_MAX_DEPTH {
                                eval_loaded_scalar(
                                    &plan.top6_soa[plan_t],
                                    d_tag,
                                    meta.any_top6_default_right && chunk_has_nan,
                                    data,
                                    n_cols,
                                    row_start + sub_off,
                                    sub_out,
                                );
                            } else {
                                let hs = hybrid_scratch.as_mut().expect(
                                    "deep planned flat tree requires HybridScalarScratchRef",
                                );
                                let compact_opt = if meta.compact_len > 0 {
                                    let c_off = meta.compact_offset as usize;
                                    Some(
                                        &plan.compact_arena
                                            [c_off..c_off + meta.compact_len as usize],
                                    )
                                } else {
                                    None
                                };
                                let tree = &trees[local_t];
                                eval_loaded_hybrid_scalar_planned(
                                    &plan.top6_soa[plan_t],
                                    &plan.hybrid_cont_nodes[meta.hybrid_cont_idx as usize],
                                    compact_opt,
                                    meta.cont_mask,
                                    meta.any_top6_default_right && chunk_has_nan,
                                    !chunk_has_nan,
                                    meta.tail_cmp_mode,
                                    tree.n_features(),
                                    tree.nodes(),
                                    data,
                                    n_cols,
                                    row_start + sub_off,
                                    sub_out,
                                    hs.tile_vals,
                                    hs.tail_rows,
                                    hs.tail_nodes,
                                );
                            }
                        }
                        sub_off += sub_len;
                    }
                }
                t_idx += batch_len;
            }
        }
        blk_start = blk_end;
    }

    if !tile_initialized {
        tile_out.fill(base_score);
    }
    if !raw_margin && !post_transform_done {
        apply_post_transform_scalar(post_transform, tile_out);
    }
}

#[allow(clippy::too_many_arguments)]
pub(super) fn eval_tile_multi_planned_avx512(
    trees: &[FlatTree],
    plan: &CompiledFlatPlan,
    tree_offset: usize,
    base_scores: &[f64],
    post_transform: PostTransform,
    raw_margin: bool,
    data: &[f32],
    n_cols: usize,
    row_start: usize,
    tile_out: &mut [f64],
    mut hybrid_scratch: Option<HybridScalarScratchRef<'_>>,
) {
    assert!(is_avx512_available());
    assert!(n_cols <= AVX512_MAX_GATHER_COLS);
    let num_outputs = base_scores.len();
    let tile_rows = tile_out.len() / num_outputs;
    if tile_rows == 0 {
        return;
    }
    for row_slice in tile_out.chunks_exact_mut(num_outputs) {
        row_slice.copy_from_slice(base_scores);
    }
    assert!(
        row_start
            .checked_add(tile_rows)
            .and_then(|end| end.checked_mul(n_cols))
            .is_some_and(|n| n <= data.len()),
        "validated AVX-512 planned multi tile row bounds violated"
    );
    for tree in trees {
        if tree.max_depth() > 0 {
            assert!(
                tree.n_features() <= n_cols,
                "validated AVX-512 planned multi tile feature bounds violated"
            );
        }
    }

    let sub_tile = avx2_f32_l1d_sub_tile(n_cols, num_outputs);
    let chunk_has_nan =
        slice_has_nan_f32(&data[row_start * n_cols..(row_start + tile_rows) * n_cols]);
    let mut t_idx = 0usize;
    while t_idx < trees.len() {
        let lead_meta = plan.meta[tree_offset + t_idx];
        if lead_meta.depth_tag == 0 {
            let out_idx = t_idx % num_outputs;
            let leaf_val = trees[t_idx].nodes()[0].threshold_or_value;
            for row_out in tile_out.chunks_exact_mut(num_outputs) {
                row_out[out_idx] += leaf_val;
            }
            t_idx += 1;
            continue;
        }
        let mut batch_len = 0usize;
        let mut batch_bytes = 0usize;
        while batch_len < AVX2_F32_TREE_BATCH && t_idx + batch_len < trees.len() {
            let local_t = t_idx + batch_len;
            let meta = plan.meta[tree_offset + local_t];
            if meta.depth_tag == 0 {
                break;
            }
            let next_bytes = tree_batch_active_bytes(
                &trees[local_t],
                core::mem::size_of::<FlatArrayTreeF32>(),
                0,
            );
            if batch_len > 0 && batch_bytes.saturating_add(next_bytes) > L1D_TREE_BATCH_BUDGET_BYTES
            {
                break;
            }
            batch_bytes = batch_bytes.saturating_add(next_bytes);
            batch_len += 1;
        }
        if batch_len == 1 || tile_rows <= sub_tile {
            for b in 0..batch_len {
                let local_t = t_idx + b;
                let plan_t = tree_offset + local_t;
                let meta = plan.meta[plan_t];
                let out_idx = local_t % num_outputs;
                let d_tag = meta.depth_tag as usize;
                if d_tag <= ARRAY_TREE_MAX_DEPTH {
                    eval_loaded_multi(
                        &plan.top6_soa[plan_t],
                        d_tag,
                        meta.any_top6_default_right && chunk_has_nan,
                        data,
                        n_cols,
                        row_start,
                        tile_out,
                        num_outputs,
                        out_idx,
                    );
                } else {
                    let hs = hybrid_scratch
                        .as_mut()
                        .expect("deep planned flat tree requires HybridScalarScratchRef");
                    eval_loaded_hybrid_multi(
                        &plan.top6_soa[plan_t],
                        &plan.hybrid_cont_nodes[meta.hybrid_cont_idx as usize],
                        meta.cont_mask,
                        meta.any_top6_default_right && chunk_has_nan,
                        meta.tail_cmp_mode,
                        trees[local_t].nodes(),
                        data,
                        n_cols,
                        row_start,
                        tile_out,
                        num_outputs,
                        out_idx,
                        hs.tile_vals,
                        hs.tail_rows,
                        hs.tail_nodes,
                    );
                }
            }
        } else {
            let mut sub_off = 0usize;
            while sub_off < tile_rows {
                let sub_len = (tile_rows - sub_off).min(sub_tile);
                let sub_out =
                    &mut tile_out[sub_off * num_outputs..(sub_off + sub_len) * num_outputs];
                for b in 0..batch_len {
                    let local_t = t_idx + b;
                    let plan_t = tree_offset + local_t;
                    let meta = plan.meta[plan_t];
                    let out_idx = local_t % num_outputs;
                    let d_tag = meta.depth_tag as usize;
                    if d_tag <= ARRAY_TREE_MAX_DEPTH {
                        eval_loaded_multi(
                            &plan.top6_soa[plan_t],
                            d_tag,
                            meta.any_top6_default_right && chunk_has_nan,
                            data,
                            n_cols,
                            row_start + sub_off,
                            sub_out,
                            num_outputs,
                            out_idx,
                        );
                    } else {
                        let hs = hybrid_scratch
                            .as_mut()
                            .expect("deep planned flat tree requires HybridScalarScratchRef");
                        eval_loaded_hybrid_multi(
                            &plan.top6_soa[plan_t],
                            &plan.hybrid_cont_nodes[meta.hybrid_cont_idx as usize],
                            meta.cont_mask,
                            meta.any_top6_default_right && chunk_has_nan,
                            meta.tail_cmp_mode,
                            trees[local_t].nodes(),
                            data,
                            n_cols,
                            row_start + sub_off,
                            sub_out,
                            num_outputs,
                            out_idx,
                            hs.tile_vals,
                            hs.tail_rows,
                            hs.tail_nodes,
                        );
                    }
                }
                sub_off += sub_len;
            }
        }
        t_idx += batch_len;
    }
    if !raw_margin {
        for row_slice in tile_out.chunks_exact_mut(num_outputs) {
            apply_post_transform_row(post_transform, row_slice);
        }
    }
}

#[allow(clippy::too_many_arguments)]
pub(super) fn eval_tile_shared_planned_avx512(
    trees: &[FlatTree],
    plan: &CompiledFlatPlan,
    n_logical_trees: usize,
    leaf_vectors: &[f64],
    tree_vector_offsets: &[usize],
    base_scores: &[f64],
    post_transform: PostTransform,
    raw_margin: bool,
    data: &[f32],
    n_cols: usize,
    row_start: usize,
    tile_out: &mut [f64],
    mut hybrid_scratch: Option<HybridSharedScratchRef<'_>>,
) {
    assert!(is_avx512_available());
    assert!(n_cols <= AVX512_MAX_GATHER_COLS);
    let num_outputs = base_scores.len();
    let tile_rows = tile_out.len() / num_outputs;
    if tile_rows == 0 {
        return;
    }
    for row_slice in tile_out.chunks_exact_mut(num_outputs) {
        row_slice.copy_from_slice(base_scores);
    }
    assert!(
        row_start
            .checked_add(tile_rows)
            .and_then(|end| end.checked_mul(n_cols))
            .is_some_and(|n| n <= data.len()),
        "validated AVX-512 planned shared tile row bounds violated"
    );

    let sub_tile = avx2_f32_l1d_sub_tile(n_cols, num_outputs);
    let chunk_has_nan =
        slice_has_nan_f32(&data[row_start * n_cols..(row_start + tile_rows) * n_cols]);
    let mut t_idx = 0usize;
    while t_idx < n_logical_trees {
        let lead_plan_t = t_idx * num_outputs;
        let lead_tree = &trees[lead_plan_t];
        let lead_meta = plan.meta[lead_plan_t];
        if lead_meta.depth_tag == 0 {
            let lid = lead_tree.nodes()[0].right_child_or_leaf_id;
            let off = tree_vector_offsets[t_idx];
            let tree_probs =
                &leaf_vectors[off..off + (lead_tree.num_leaves() as usize) * num_outputs];
            for row_out in tile_out.chunks_exact_mut(num_outputs) {
                acc_shared_probs_1(row_out, lid, tree_probs, num_outputs);
            }
            t_idx += 1;
            continue;
        }
        let mut batch_len = 0usize;
        let mut batch_bytes = 0usize;
        while batch_len < AVX2_F32_TREE_BATCH && t_idx + batch_len < n_logical_trees {
            let logical_t = t_idx + batch_len;
            let plan_t = logical_t * num_outputs;
            let tree = &trees[plan_t];
            let meta = plan.meta[plan_t];
            if meta.depth_tag == 0 {
                break;
            }
            let prob_bytes = (tree.num_leaves() as usize)
                .saturating_mul(num_outputs)
                .saturating_mul(core::mem::size_of::<f64>());
            let next_bytes =
                tree_batch_active_bytes(tree, core::mem::size_of::<FlatArrayTreeF32>(), prob_bytes);
            if batch_len > 0 && batch_bytes.saturating_add(next_bytes) > L1D_TREE_BATCH_BUDGET_BYTES
            {
                break;
            }
            assert!(
                tree.n_features() <= n_cols,
                "validated AVX-512 planned shared tile feature bounds violated"
            );
            batch_bytes = batch_bytes.saturating_add(next_bytes);
            batch_len += 1;
        }
        if batch_len == 1 || tile_rows <= sub_tile {
            for b in 0..batch_len {
                let logical_t = t_idx + b;
                let plan_t = logical_t * num_outputs;
                let tree = &trees[plan_t];
                let meta = plan.meta[plan_t];
                let off = tree_vector_offsets[logical_t];
                let tree_probs =
                    &leaf_vectors[off..off + (tree.num_leaves() as usize) * num_outputs];
                let d_tag = meta.depth_tag as usize;
                if d_tag <= ARRAY_TREE_MAX_DEPTH {
                    eval_loaded_shared(
                        &plan.top6_soa[plan_t],
                        &meta.slot_lids,
                        d_tag,
                        meta.any_top6_default_right && chunk_has_nan,
                        tree_probs,
                        data,
                        n_cols,
                        row_start,
                        tile_out,
                        num_outputs,
                    );
                } else {
                    let hs = hybrid_scratch
                        .as_mut()
                        .expect("deep planned shared tree requires HybridSharedScratchRef");
                    eval_loaded_hybrid_shared(
                        &plan.top6_soa[plan_t],
                        &plan.hybrid_cont_nodes[meta.hybrid_cont_idx as usize],
                        &meta.slot_lids,
                        meta.cont_mask,
                        meta.any_top6_default_right && chunk_has_nan,
                        meta.tail_cmp_mode,
                        tree.nodes(),
                        tree_probs,
                        data,
                        n_cols,
                        row_start,
                        tile_out,
                        num_outputs,
                        hs.tile_lids,
                        hs.tail_rows,
                        hs.tail_nodes,
                    );
                }
            }
        } else {
            let mut sub_off = 0usize;
            while sub_off < tile_rows {
                let sub_len = (tile_rows - sub_off).min(sub_tile);
                let sub_out =
                    &mut tile_out[sub_off * num_outputs..(sub_off + sub_len) * num_outputs];
                for b in 0..batch_len {
                    let logical_t = t_idx + b;
                    let plan_t = logical_t * num_outputs;
                    let tree = &trees[plan_t];
                    let meta = plan.meta[plan_t];
                    let off = tree_vector_offsets[logical_t];
                    let tree_probs =
                        &leaf_vectors[off..off + (tree.num_leaves() as usize) * num_outputs];
                    let d_tag = meta.depth_tag as usize;
                    if d_tag <= ARRAY_TREE_MAX_DEPTH {
                        eval_loaded_shared(
                            &plan.top6_soa[plan_t],
                            &meta.slot_lids,
                            d_tag,
                            meta.any_top6_default_right && chunk_has_nan,
                            tree_probs,
                            data,
                            n_cols,
                            row_start + sub_off,
                            sub_out,
                            num_outputs,
                        );
                    } else {
                        let hs = hybrid_scratch
                            .as_mut()
                            .expect("deep planned shared tree requires HybridSharedScratchRef");
                        eval_loaded_hybrid_shared(
                            &plan.top6_soa[plan_t],
                            &plan.hybrid_cont_nodes[meta.hybrid_cont_idx as usize],
                            &meta.slot_lids,
                            meta.cont_mask,
                            meta.any_top6_default_right && chunk_has_nan,
                            meta.tail_cmp_mode,
                            tree.nodes(),
                            tree_probs,
                            data,
                            n_cols,
                            row_start + sub_off,
                            sub_out,
                            num_outputs,
                            hs.tile_lids,
                            hs.tail_rows,
                            hs.tail_nodes,
                        );
                    }
                }
                sub_off += sub_len;
            }
        }
        t_idx += batch_len;
    }
    if !raw_margin {
        for row_slice in tile_out.chunks_exact_mut(num_outputs) {
            apply_post_transform_row(post_transform, row_slice);
        }
    }
}

#[allow(clippy::too_many_arguments)]
pub(super) fn eval_tile_vector_flat_planned_avx512(
    trees: &[FlatTree],
    plan: &CompiledFlatPlan,
    tree_offset: usize,
    base_scores: &[f64],
    post_transform: PostTransform,
    raw_margin: bool,
    data: &[f32],
    n_cols: usize,
    row_start: usize,
    tile_out: &mut [f64],
    mut hybrid_scratch: Option<HybridSharedScratchRef<'_>>,
) {
    assert!(is_avx512_available());
    assert!(n_cols <= AVX512_MAX_GATHER_COLS);
    let num_outputs = base_scores.len();
    let tile_rows = tile_out.len() / num_outputs;
    if tile_rows == 0 {
        return;
    }
    for row_slice in tile_out.chunks_exact_mut(num_outputs) {
        row_slice.copy_from_slice(base_scores);
    }
    assert!(
        row_start
            .checked_add(tile_rows)
            .and_then(|end| end.checked_mul(n_cols))
            .is_some_and(|n| n <= data.len()),
        "validated AVX-512 planned vector-flat tile row bounds violated"
    );

    let sub_tile = avx2_f32_l1d_sub_tile(n_cols, num_outputs);
    let chunk_has_nan =
        slice_has_nan_f32(&data[row_start * n_cols..(row_start + tile_rows) * n_cols]);
    let mut t_idx = 0usize;
    while t_idx < trees.len() {
        let lead_plan_t = tree_offset + t_idx;
        let lead_tree = &trees[t_idx];
        let lead_meta = plan.meta[lead_plan_t];
        if lead_meta.depth_tag == 0 {
            let lid = lead_tree.nodes()[0].right_child_or_leaf_id;
            let tree_probs = lead_tree
                .leaf_values()
                .expect("vector-leaf FlatTree must carry leaf_values slab");
            for row_out in tile_out.chunks_exact_mut(num_outputs) {
                acc_shared_probs_1(row_out, lid, tree_probs, num_outputs);
            }
            t_idx += 1;
            continue;
        }
        let mut batch_len = 0usize;
        let mut batch_bytes = 0usize;
        while batch_len < AVX2_F32_TREE_BATCH && t_idx + batch_len < trees.len() {
            let local_t = t_idx + batch_len;
            let plan_t = tree_offset + local_t;
            let tree = &trees[local_t];
            let meta = plan.meta[plan_t];
            if meta.depth_tag == 0 {
                break;
            }
            let prob_bytes = (tree.num_leaves() as usize)
                .saturating_mul(num_outputs)
                .saturating_mul(core::mem::size_of::<f64>());
            let next_bytes =
                tree_batch_active_bytes(tree, core::mem::size_of::<FlatArrayTreeF32>(), prob_bytes);
            if batch_len > 0 && batch_bytes.saturating_add(next_bytes) > L1D_TREE_BATCH_BUDGET_BYTES
            {
                break;
            }
            assert!(
                tree.n_features() <= n_cols,
                "validated AVX-512 planned vector-flat tile feature bounds violated"
            );
            batch_bytes = batch_bytes.saturating_add(next_bytes);
            batch_len += 1;
        }
        if batch_len == 1 || tile_rows <= sub_tile {
            for b in 0..batch_len {
                let local_t = t_idx + b;
                let plan_t = tree_offset + local_t;
                let tree = &trees[local_t];
                let meta = plan.meta[plan_t];
                let tree_probs = tree
                    .leaf_values()
                    .expect("vector-leaf FlatTree must carry leaf_values slab");
                let d_tag = meta.depth_tag as usize;
                if d_tag <= ARRAY_TREE_MAX_DEPTH {
                    eval_loaded_shared(
                        &plan.top6_soa[plan_t],
                        &meta.slot_lids,
                        d_tag,
                        meta.any_top6_default_right && chunk_has_nan,
                        tree_probs,
                        data,
                        n_cols,
                        row_start,
                        tile_out,
                        num_outputs,
                    );
                } else {
                    let hs = hybrid_scratch
                        .as_mut()
                        .expect("deep planned vector-flat tree requires HybridSharedScratchRef");
                    eval_loaded_hybrid_shared(
                        &plan.top6_soa[plan_t],
                        &plan.hybrid_cont_nodes[meta.hybrid_cont_idx as usize],
                        &meta.slot_lids,
                        meta.cont_mask,
                        meta.any_top6_default_right && chunk_has_nan,
                        meta.tail_cmp_mode,
                        tree.nodes(),
                        tree_probs,
                        data,
                        n_cols,
                        row_start,
                        tile_out,
                        num_outputs,
                        hs.tile_lids,
                        hs.tail_rows,
                        hs.tail_nodes,
                    );
                }
            }
        } else {
            let mut sub_off = 0usize;
            while sub_off < tile_rows {
                let sub_len = (tile_rows - sub_off).min(sub_tile);
                let sub_out =
                    &mut tile_out[sub_off * num_outputs..(sub_off + sub_len) * num_outputs];
                for b in 0..batch_len {
                    let local_t = t_idx + b;
                    let plan_t = tree_offset + local_t;
                    let tree = &trees[local_t];
                    let meta = plan.meta[plan_t];
                    let tree_probs = tree
                        .leaf_values()
                        .expect("vector-leaf FlatTree must carry leaf_values slab");
                    let d_tag = meta.depth_tag as usize;
                    if d_tag <= ARRAY_TREE_MAX_DEPTH {
                        eval_loaded_shared(
                            &plan.top6_soa[plan_t],
                            &meta.slot_lids,
                            d_tag,
                            meta.any_top6_default_right && chunk_has_nan,
                            tree_probs,
                            data,
                            n_cols,
                            row_start + sub_off,
                            sub_out,
                            num_outputs,
                        );
                    } else {
                        let hs = hybrid_scratch.as_mut().expect(
                            "deep planned vector-flat tree requires HybridSharedScratchRef",
                        );
                        eval_loaded_hybrid_shared(
                            &plan.top6_soa[plan_t],
                            &plan.hybrid_cont_nodes[meta.hybrid_cont_idx as usize],
                            &meta.slot_lids,
                            meta.cont_mask,
                            meta.any_top6_default_right && chunk_has_nan,
                            meta.tail_cmp_mode,
                            tree.nodes(),
                            tree_probs,
                            data,
                            n_cols,
                            row_start + sub_off,
                            sub_out,
                            num_outputs,
                            hs.tile_lids,
                            hs.tail_rows,
                            hs.tail_nodes,
                        );
                    }
                }
                sub_off += sub_len;
            }
        }
        t_idx += batch_len;
    }
    if !raw_margin {
        for row_slice in tile_out.chunks_exact_mut(num_outputs) {
            apply_post_transform_row(post_transform, row_slice);
        }
    }
}

/// 64-row L1d-accumulated fused-`Softmax` AVX-512 evaluator for `RowMajor<f32>` vector-leaf
/// [`ObliviousTree`] ensembles (`K <= 128`).
///
/// Kept `#[inline(never)]` to isolate the `16 KiB` `acc_buf` stack frame.
#[inline(never)]
#[allow(clippy::too_many_arguments)]
fn eval_oblivious_vector_fused_rm_avx512(
    trees: &[ObliviousTree],
    plan_trees: Option<&[ObliviousTreeF32]>,
    base_scores: &[f64],
    post_transform: PostTransform,
    raw_margin: bool,
    data: &[f32],
    n_cols: usize,
    row_start: usize,
    tile_out: &mut [f64],
    num_outputs: usize,
    sub_cap: usize,
) {
    let tile_rows = tile_out.len() / num_outputs;
    let math_backend = MathBackend::Auto.resolve().unwrap_or(MathBackend::Scalar);
    let mut acc_buf = [0.0f64; FUSED_SOFTMAX_BUF_F64];
    let mut fallback_arr = ObliviousTreeF32::empty();
    let rm_src = RowMajorSource {
        data,
        n_rows: data.len() / n_cols,
        n_cols,
    };

    let mut sub_off = 0usize;
    while sub_off < tile_rows {
        let sub_len = (tile_rows - sub_off).min(sub_cap);
        let acc_slice = &mut acc_buf[..sub_len * num_outputs];
        for row in acc_slice.chunks_exact_mut(num_outputs) {
            row.copy_from_slice(base_scores);
        }
        for (t, tree) in trees.iter().enumerate() {
            if tree.depth() == 0 {
                eval_oblivious_tree_tile_portable(
                    tree,
                    &rm_src,
                    row_start + sub_off,
                    acc_slice,
                    num_outputs,
                    0,
                );
                continue;
            }
            let arr_ref = match plan_trees {
                Some(pt) => &pt[t],
                None => {
                    fallback_arr.load_from_oblivious(tree);
                    &fallback_arr
                }
            };
            eval_oblivious_rm_vector(
                arr_ref,
                tree.leaf_values(),
                data,
                n_cols,
                row_start + sub_off,
                acc_slice,
                num_outputs,
            );
        }
        let sub_out = &mut tile_out[sub_off * num_outputs..(sub_off + sub_len) * num_outputs];
        finalize_fused_vector_subtile_avx512(
            &mut acc_buf,
            sub_out,
            sub_len,
            num_outputs,
            post_transform,
            raw_margin,
            math_backend,
        );
        sub_off += sub_len;
    }
}

/// 64-row L1d-accumulated fused-`Softmax` AVX-512 evaluator for `ColMajor<f32>` vector-leaf
/// [`ObliviousTree`] ensembles (`K <= 128`).
///
/// Kept `#[inline(never)]` to isolate the `16 KiB` `acc_buf` stack frame.
#[inline(never)]
#[allow(clippy::too_many_arguments)]
fn eval_oblivious_vector_fused_cm_avx512<M: MatrixRows>(
    trees: &[ObliviousTree],
    plan_trees: Option<&[ObliviousTreeF32]>,
    base_scores: &[f64],
    post_transform: PostTransform,
    raw_margin: bool,
    matrix: &M,
    row_start: usize,
    tile_out: &mut [f64],
    num_outputs: usize,
    sub_cap: usize,
) {
    let tile_rows = tile_out.len() / num_outputs;
    let math_backend = MathBackend::Auto.resolve().unwrap_or(MathBackend::Scalar);
    let mut acc_buf = [0.0f64; FUSED_SOFTMAX_BUF_F64];
    let mut fallback_arr = ObliviousTreeF32::empty();

    let mut sub_off = 0usize;
    while sub_off < tile_rows {
        let sub_len = (tile_rows - sub_off).min(sub_cap);
        let acc_slice = &mut acc_buf[..sub_len * num_outputs];
        for row in acc_slice.chunks_exact_mut(num_outputs) {
            row.copy_from_slice(base_scores);
        }
        for (t, tree) in trees.iter().enumerate() {
            if tree.depth() == 0 {
                eval_oblivious_tree_tile_portable(
                    tree,
                    matrix,
                    row_start + sub_off,
                    acc_slice,
                    num_outputs,
                    0,
                );
                continue;
            }
            let arr_ref = match plan_trees {
                Some(pt) => &pt[t],
                None => {
                    fallback_arr.load_from_oblivious(tree);
                    &fallback_arr
                }
            };
            eval_oblivious_cm_vector(
                arr_ref,
                tree.leaf_values(),
                matrix,
                row_start + sub_off,
                acc_slice,
                num_outputs,
            );
        }
        let sub_out = &mut tile_out[sub_off * num_outputs..(sub_off + sub_len) * num_outputs];
        finalize_fused_vector_subtile_avx512(
            &mut acc_buf,
            sub_out,
            sub_len,
            num_outputs,
            post_transform,
            raw_margin,
            math_backend,
        );
        sub_off += sub_len;
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::dataset::{ColMajorView, CsrView, RowBlockView, RowMajorView};
    use crate::error::ArborError;
    use crate::parallel::ThreadPool;
    use crate::rng::SplitMix64;
    use crate::tree::ir::{ObliviousSplit, TreeEnsemble};
    use crate::tree::predict::{PredictSimdMode, with_forced_simd_mode};

    /// Builds a validated leaf-wise [`FlatTree`] with controlled `target_leaves` and `max_depth`,
    /// supporting uniform `<=`, uniform `<`, or mixed `<`/`<=`, and uniform or mixed `default_left`,
    /// with optional `vector_dim > 1` and leaf scale factor.
    #[allow(clippy::too_many_arguments)]
    fn build_controlled_flat_tree(
        rng: &mut SplitMix64,
        n_cols: usize,
        target_leaves: usize,
        max_depth: u32,
        strict_mode: u8, // 0: all <=, 1: all <, 2: mixed
        def_mode: u8,    // 0: all default_left=true, 1: all false, 2: mixed
        leaf_scale: f64,
        vector_dim: usize,
    ) -> FlatTree {
        struct Tmp {
            depth: u32,
            is_leaf: bool,
            feat: u32,
            thr: f64,
            def_left: bool,
            strict_lt: bool,
            left: u32,
            right: u32,
            val: f64,
        }

        let sample_val = |rng: &mut SplitMix64, scale: f64| -> f64 {
            let r = rng.next_u64();
            if r.is_multiple_of(19) {
                -0.0
            } else {
                (((r & 0xFFFF) as f64) / 32768.0 - 1.0) * scale
            }
        };

        if target_leaves <= 1 || max_depth == 0 {
            let lv = sample_val(rng, leaf_scale);
            let node = TreeNode::leaf(if vector_dim > 1 { 0.0 } else { lv }, 0, 0);
            let mut tree = FlatTree::try_new(n_cols, &[node], None, Vec::new()).unwrap();
            if vector_dim > 1 {
                let lvs: Vec<f64> = (0..vector_dim)
                    .map(|_| sample_val(rng, leaf_scale))
                    .collect();
                tree = FlatTree::try_new_vector(
                    n_cols,
                    &[node],
                    vector_dim as u32,
                    Some(&lvs),
                    None,
                    Vec::new(),
                )
                .unwrap();
            }
            return tree;
        }

        let mut tmp = vec![Tmp {
            depth: 0,
            is_leaf: true,
            feat: 0,
            thr: 0.0,
            def_left: true,
            strict_lt: false,
            left: 0,
            right: 0,
            val: 0.0,
        }];
        let mut leaves = vec![0usize];
        let mut reached_max = false;

        while leaves.len() < target_leaves {
            let eligible: Vec<usize> = leaves
                .iter()
                .copied()
                .filter(|&i| tmp[i].depth < max_depth)
                .collect();
            if eligible.is_empty() {
                break;
            }
            // Drive one spine all the way to `max_depth` first so exact target depth is reached.
            let pick = if !reached_max {
                *eligible.iter().max_by_key(|&&i| tmp[i].depth).unwrap()
            } else {
                eligible[(rng.next_u64() as usize) % eligible.len()]
            };
            let d = tmp[pick].depth;
            if d + 1 == max_depth {
                reached_max = true;
            }
            let li = tmp.len() as u32;
            let ri = li + 1;
            tmp[pick].is_leaf = false;
            tmp[pick].feat = ((rng.next_u64() as usize) % n_cols) as u32;
            // Mix adversarial thresholds: 0.0, -0.0, subnormals, exact f32s, and non-f32 f64 midpoints.
            tmp[pick].thr = match rng.next_u64() % 11 {
                0 => 0.0,
                1 => -0.0,
                2 => f64::from(f32::from_bits(1)),
                3 => -f64::from(f32::from_bits(1)),
                4 => f64::from(f32::MIN_POSITIVE),
                _ => ((rng.next_u64() as f64) / (u64::MAX as f64)) * 2.0 - 1.0,
            };
            tmp[pick].def_left = match def_mode {
                0 => true,
                1 => false,
                _ => (rng.next_u64() & 1) == 0,
            };
            tmp[pick].strict_lt = match strict_mode {
                0 => false,
                1 => true,
                _ => (rng.next_u64() & 1) == 0,
            };
            tmp[pick].left = li;
            tmp[pick].right = ri;
            for _ in 0..2 {
                tmp.push(Tmp {
                    depth: d + 1,
                    is_leaf: true,
                    feat: 0,
                    thr: 0.0,
                    def_left: true,
                    strict_lt: false,
                    left: 0,
                    right: 0,
                    val: sample_val(rng, leaf_scale),
                });
            }
            leaves.retain(|&x| x != pick);
            leaves.push(li as usize);
            leaves.push(ri as usize);
        }

        let mut leaf_id = 0u32;
        let nodes: Vec<TreeNode> = tmp
            .into_iter()
            .map(|t| {
                if t.is_leaf {
                    let id = leaf_id;
                    leaf_id += 1;
                    TreeNode::leaf(if vector_dim > 1 { 0.0 } else { t.val }, id, t.depth as u8)
                } else {
                    TreeNode::numerical_split_with_flags(
                        t.feat,
                        t.thr,
                        t.left,
                        t.right,
                        t.def_left,
                        t.strict_lt,
                        false,
                        t.depth as u8,
                    )
                }
            })
            .collect();
        if vector_dim > 1 {
            let lvs: Vec<f64> = (0..(leaf_id as usize) * vector_dim)
                .map(|_| sample_val(rng, leaf_scale))
                .collect();
            FlatTree::try_new_vector(
                n_cols,
                &nodes,
                vector_dim as u32,
                Some(&lvs),
                None,
                Vec::new(),
            )
            .unwrap()
        } else {
            FlatTree::try_new(n_cols, &nodes, None, Vec::new()).unwrap()
        }
    }

    fn build_controlled_oblivious_tree(
        rng: &mut SplitMix64,
        n_cols: usize,
        depth: usize,
        strict_mode: u8,
        def_mode: u8,
        leaf_scale: f64,
        vector_dim: usize,
    ) -> ObliviousTree {
        let mut splits = Vec::with_capacity(depth);
        for _ in 0..depth {
            let feat = ((rng.next_u64() as usize) % n_cols) as u32;
            let thr = match rng.next_u64() % 9 {
                0 => 0.0,
                1 => -0.0,
                2 => f64::from(f32::from_bits(1)),
                3 => -f64::from(f32::from_bits(1)),
                _ => ((rng.next_u64() as f64) / (u64::MAX as f64)) * 2.0 - 1.0,
            };
            let def_left = match def_mode {
                0 => true,
                1 => false,
                _ => (rng.next_u64() & 1) == 0,
            };
            let strict_lt = match strict_mode {
                0 => false,
                1 => true,
                _ => (rng.next_u64() & 1) == 0,
            };
            splits.push(ObliviousSplit::numerical_with_flags(
                feat, thr, def_left, strict_lt, false,
            ));
        }
        let n_leaves = 1usize << depth;
        let n_vals = n_leaves * vector_dim;
        let leaf_values: Vec<f64> = (0..n_vals)
            .map(|_| {
                let r = rng.next_u64();
                if r.is_multiple_of(23) {
                    -0.0
                } else {
                    (((r & 0xFFFF) as f64) / 32768.0 - 1.0) * leaf_scale
                }
            })
            .collect();
        ObliviousTree::try_new(
            n_cols,
            &splits,
            &leaf_values,
            vector_dim as u32,
            Vec::new(),
            None,
            None,
        )
        .unwrap()
    }

    fn gen_adversarial_f32_matrix(
        rng: &mut SplitMix64,
        n_rows: usize,
        n_cols: usize,
        include_nan: bool,
    ) -> Vec<f32> {
        let mut out = Vec::with_capacity(n_rows * n_cols);
        for i in 0..n_rows * n_cols {
            let v = match i % 29 {
                0 if include_nan => f32::NAN,
                3 => -0.0_f32,
                5 => 0.0_f32,
                7 => f32::from_bits(1),
                11 => -f32::from_bits(1),
                13 => f32::MIN_POSITIVE,
                17 => -f32::MIN_POSITIVE,
                19 => 1e-30_f32,
                23 => 1e12_f32,
                _ => ((rng.next_u64() as f64) / (u64::MAX as f64)) as f32 * 2.0 - 1.0,
            };
            out.push(v);
        }
        out
    }

    fn rm_to_cm_packed_and_strided(
        rm: &[f32],
        n_rows: usize,
        n_cols: usize,
    ) -> (Vec<f32>, Vec<f32>, usize) {
        let mut packed = vec![0.0_f32; n_rows * n_cols];
        let stride = n_rows + 3;
        let mut strided = vec![f32::INFINITY; stride * n_cols];
        for c in 0..n_cols {
            for r in 0..n_rows {
                let v = rm[r * n_cols + c];
                packed[c * n_rows + r] = v;
                strided[c * stride + r] = v;
            }
            strided[c * stride + n_rows] = f32::NAN;
        }
        (packed, strided, stride)
    }

    fn assert_f64_bits_eq(got: &[f64], expected: &[f64], ctx: &str) {
        assert_eq!(got.len(), expected.len(), "{ctx}: length mismatch");
        for (i, (&g, &e)) in got.iter().zip(expected).enumerate() {
            assert_eq!(
                g.to_bits(),
                e.to_bits(),
                "{ctx}: 0-ULP bit mismatch at idx {i}: got={g:?} (0x{:016x}) expected={e:?} (0x{:016x})",
                g.to_bits(),
                e.to_bits()
            );
        }
    }

    #[test]
    fn flat_tree_min_simd_tile_rows_node_proportional_contract() {
        #[cfg(not(miri))]
        {
            // Shallow d <= 3 or <= 8 leaves: always 16.
            assert_eq!(flat_tree_min_simd_tile_rows(1, 2, 0), 16);
            assert_eq!(flat_tree_min_simd_tile_rows(3, 8, 8), 16);
            assert_eq!(flat_tree_min_simd_tile_rows(10, 5, 16), 16);
            // d == 4 or <= 16 leaves: 16 on AVX-512, 32 on AVX2/scalar.
            assert_eq!(flat_tree_min_simd_tile_rows(4, 16, 16), 16);
            assert_eq!(flat_tree_min_simd_tile_rows(4, 16, 8), 32);
            assert_eq!(flat_tree_min_simd_tile_rows(9, 16, 16), 16);
            // Leaf-wise LightGBM d in 7..=11 with num_leaves in {31, 63, 64}: 32 on AVX2 & AVX-512!
            for &d in &[5u32, 6, 7, 9, 11] {
                for &nl in &[31u32, 63, 64] {
                    assert_eq!(flat_tree_min_simd_tile_rows(d, nl, 16), 32);
                    assert_eq!(flat_tree_min_simd_tile_rows(d, nl, 8), 32);
                }
            }
            assert_eq!(flat_tree_min_simd_tile_rows(5, 31, 0), 48);
            assert_eq!(flat_tree_min_simd_tile_rows(6, 64, 0), 64);
            // Medium-large deep trees: 64 rows (single HYBRID_SUB_TILE).
            assert_eq!(flat_tree_min_simd_tile_rows(10, 127, 8), 64);
            assert_eq!(flat_tree_min_simd_tile_rows(12, 256, 16), 64);
            assert_eq!(flat_tree_min_simd_tile_rows(12, 256, 8), 128);
            // Large deep RF/ET trees: 128 rows.
            assert_eq!(flat_tree_min_simd_tile_rows(14, 512, 16), 128);
            assert_eq!(flat_tree_min_simd_tile_rows(14, 512, 8), 128);
            assert_eq!(flat_tree_min_simd_tile_rows(14, 512, 0), 128);
        }
        #[cfg(miri)]
        {
            assert_eq!(flat_tree_min_simd_tile_rows(12, 512, 16), 16);
        }
    }

    #[test]
    #[allow(unsafe_code)]
    fn avx512_transpose_u32_16x16_exact() {
        if !is_avx512_available() {
            return;
        }
        #[target_feature(enable = "avx512f,avx512dq,avx512vl")]
        fn run() {
            let mut cols_arr = [[0u32; 16]; 16];
            for (t, col) in cols_arr.iter_mut().enumerate() {
                for (r, cell) in col.iter_mut().enumerate() {
                    *cell = ((r as u32) << 8) | (t as u32);
                }
            }
            let mut regs: [__m512i; 16] = core::array::from_fn(|t| loadu_u32x16(&cols_arr[t]));
            transpose_u32_16x16(&mut regs);
            let mut out = [[0u32; 16]; 16];
            for (r, row) in out.iter_mut().enumerate() {
                storeu_u32x16(row, regs[r]);
                for (t, &got) in row.iter().enumerate() {
                    assert_eq!(
                        got,
                        ((r as u32) << 8) | (t as u32),
                        "transpose mismatch at row={r} tree={t}"
                    );
                }
            }
        }
        // SAFETY: Preceding `is_avx512_available()` check verified `avx512f+avx512dq+avx512vl`.
        unsafe { run() };
    }

    #[test]
    fn avx512_flat_tree_zero_ulp_parity_all_depths_batches_and_scales() {
        let mut rng = SplitMix64::new(0xA512_F1A7_0001);
        let n_cols = if cfg!(miri) { 12usize } else { 24usize };
        let pool1 = ThreadPool::new(1).unwrap();
        let pool_nt = ThreadPool::new(if cfg!(miri) { 2 } else { 4 }).unwrap();

        let scales = [1e-50_f64, 1e-9, 1.0, 1e8, 1e13];
        let mut trees = Vec::new();
        // Cover d in 0..=14, num_leaves in {1, 5, 16, 31, 63, 64, 127, 512},
        // all strict_lt modes, all default_left modes, and extreme leaf scales.
        let configs: &[(u32, usize, u8, u8, f64)] = if cfg!(miri) {
            &[
                (0, 1, 0, 0, scales[0]),
                (1, 2, 0, 1, scales[1]),
                (3, 5, 2, 0, scales[3]),
                (5, 24, 1, 1, scales[2]),
                (6, 48, 2, 2, scales[4]),
                (9, 31, 1, 2, scales[2]),
            ]
        } else {
            &[
                (0, 1, 0, 0, scales[0]),
                (1, 2, 0, 1, scales[1]),
                (2, 4, 1, 2, scales[2]),
                (3, 5, 2, 0, scales[3]),
                (4, 16, 0, 2, scales[4]),
                (5, 31, 1, 1, scales[2]),
                (6, 63, 2, 2, scales[2]),
                (6, 64, 0, 0, scales[0]),
                (7, 31, 0, 2, scales[1]),
                (8, 31, 1, 0, scales[2]),
                (9, 63, 2, 1, scales[3]),
                (10, 64, 0, 2, scales[4]),
                (11, 127, 1, 2, scales[2]),
                (12, 512, 0, 0, scales[2]),
                (13, 127, 2, 2, scales[1]),
                (14, 512, 2, 1, scales[3]),
            ]
        };
        for &(d, nl, sm, dm, sc) in configs {
            trees.push(build_controlled_flat_tree(
                &mut rng, n_cols, nl, d, sm, dm, sc, 1,
            ));
        }

        // Also build a pure leaf-wise LightGBM-style d in 7..=11, num_leaves = 31 ensemble
        // specifically exercising Item 3.1 (B = 32 / B = 64 Hybrid Top-6 SIMD micro-batch).
        let mut leafwise_trees = Vec::new();
        for i in 0..(if cfg!(miri) { 2 } else { 8 }) {
            leafwise_trees.push(build_controlled_flat_tree(
                &mut rng,
                n_cols,
                31,
                7 + (i % 5) as u32,
                (i % 3) as u8,
                (i % 3) as u8,
                scales[i % scales.len()],
                1,
            ));
        }

        let ensembles = [
            (
                "mixed_depths",
                TreeEnsemble::try_new(n_cols, vec![0.125], PostTransform::Identity, trees).unwrap(),
            ),
            (
                "leafwise_31_d7_11",
                TreeEnsemble::try_new(n_cols, vec![-0.25], PostTransform::Identity, leafwise_trees)
                    .unwrap(),
            ),
        ];

        let batch_sizes: &[usize] = if cfg!(miri) {
            &[1, 15, 16, 17, 33]
        } else {
            &[
                1, 2, 7, 8, 15, 16, 17, 31, 32, 33, 48, 63, 64, 65, 127, 128, 129, 1025,
            ]
        };
        let max_b = *batch_sizes.iter().max().unwrap();

        let mut modes = Vec::new();
        if cfg!(miri) {
            if is_avx512_available() {
                modes.push(PredictSimdMode::Avx512);
            } else if std::arch::is_x86_feature_detected!("avx2") {
                modes.push(PredictSimdMode::Avx2);
            } else {
                modes.push(PredictSimdMode::Scalar);
            }
        } else {
            modes.push(PredictSimdMode::Scalar);
            if std::arch::is_x86_feature_detected!("avx2") {
                modes.push(PredictSimdMode::Avx2);
            }
            if is_avx512_available() {
                modes.push(PredictSimdMode::Avx512);
            }
        }

        let nan_flags: &[bool] = if cfg!(miri) { &[true] } else { &[false, true] };
        for &include_nan in nan_flags {
            let rm_full = gen_adversarial_f32_matrix(&mut rng, max_b, n_cols, include_nan);
            for (ens_name, ens) in &ensembles {
                let oracle_full: Vec<f64> = (0..max_b)
                    .map(|r| {
                        ens.predict_row_raw_f32(&rm_full[r * n_cols..(r + 1) * n_cols])
                            .unwrap()
                    })
                    .collect();

                for &b in batch_sizes {
                    let rm = &rm_full[..b * n_cols];
                    let oracle = &oracle_full[..b];
                    let v_rm = RowMajorView::try_new(rm, b, n_cols).unwrap();
                    let (cm_p, cm_s, stride) = rm_to_cm_packed_and_strided(rm, b, n_cols);
                    let v_cm_p = ColMajorView::try_new(&cm_p, b, n_cols).unwrap();
                    let v_cm_s = ColMajorView::try_new_strided(&cm_s, b, n_cols, stride).unwrap();

                    for &mode in &modes {
                        with_forced_simd_mode(mode, || {
                            let layouts: &[(&str, RowBlockView<'_>)] = if cfg!(miri) && b != max_b {
                                &[("rm", RowBlockView::from(v_rm))]
                            } else {
                                &[
                                    ("rm", RowBlockView::from(v_rm)),
                                    ("cm_packed", RowBlockView::from(v_cm_p)),
                                    ("cm_strided", RowBlockView::from(v_cm_s)),
                                ]
                            };
                            for &(layout, block) in layouts {
                                let mut out = vec![f64::NAN; b];
                                ens.predict_block_seq_into(block, true, &mut out).unwrap();
                                assert_f64_bits_eq(
                                    &out,
                                    oracle,
                                    &format!(
                                        "{ens_name} nan={include_nan} B={b} {layout} {mode:?} seq"
                                    ),
                                );

                                // Check 1T and NT on representative sizes (and all sizes under non-Miri for rm).
                                let run_par = if cfg!(miri) {
                                    layout == "rm" && b == max_b
                                } else {
                                    layout == "rm" || b <= 33
                                };
                                if run_par {
                                    out.fill(f64::NAN);
                                    ens.predict_block_into(block, true, &mut out, &pool1)
                                        .unwrap();
                                    assert_f64_bits_eq(
                                        &out,
                                        oracle,
                                        &format!(
                                            "{ens_name} nan={include_nan} B={b} {layout} {mode:?} 1T"
                                        ),
                                    );

                                    out.fill(f64::NAN);
                                    ens.predict_block_into(block, true, &mut out, &pool_nt)
                                        .unwrap();
                                    assert_f64_bits_eq(
                                        &out,
                                        oracle,
                                        &format!(
                                            "{ens_name} nan={include_nan} B={b} {layout} {mode:?} NT"
                                        ),
                                    );
                                }
                            }
                        });
                    }
                }
            }
        }
    }

    #[test]
    fn avx512_oblivious_and_vector_leaf_zero_ulp_parity() {
        let mut rng = SplitMix64::new(0xA512_0B11_0002);
        let n_cols = if cfg!(miri) { 12usize } else { 20usize };
        let pool1 = ThreadPool::new(1).unwrap();
        let pool_nt = ThreadPool::new(if cfg!(miri) { 2 } else { 4 }).unwrap();

        let ks: &[usize] = &[1, 2, 3, 4, 7, 8, 11];
        let batch_sizes: &[usize] = if cfg!(miri) {
            &[1, 15, 17]
        } else {
            &[
                1, 2, 7, 8, 15, 16, 17, 31, 32, 33, 48, 63, 64, 65, 127, 128, 129, 1025,
            ]
        };
        let max_b = *batch_sizes.iter().max().unwrap();
        let rm_full = gen_adversarial_f32_matrix(&mut rng, max_b, n_cols, true);

        let mut modes = Vec::new();
        if cfg!(miri) {
            if is_avx512_available() {
                modes.push(PredictSimdMode::Avx512);
            } else if std::arch::is_x86_feature_detected!("avx2") {
                modes.push(PredictSimdMode::Avx2);
            } else {
                modes.push(PredictSimdMode::Scalar);
            }
        } else {
            modes.push(PredictSimdMode::Scalar);
            if std::arch::is_x86_feature_detected!("avx2") {
                modes.push(PredictSimdMode::Avx2);
            }
            if is_avx512_available() {
                modes.push(PredictSimdMode::Avx512);
            }
        }

        let scales = [1e-50_f64, 1e-9, 1.0, 1e8, 1e13];
        for &k in ks {
            // 1. ObliviousTree (scalar for K == 1, VectorLeaf for K >= 2), covering d in 0..=9.
            let obl_depths: &[usize] = if cfg!(miri) {
                &[0, 1, 3, 6]
            } else {
                &[0, 1, 2, 4, 6, 7, 8, 9]
            };
            let obl_trees: Vec<ObliviousTree> = obl_depths
                .iter()
                .enumerate()
                .map(|(i, &d)| {
                    build_controlled_oblivious_tree(
                        &mut rng,
                        n_cols,
                        d,
                        (i % 3) as u8,
                        (i % 3) as u8,
                        scales[i % scales.len()],
                        k,
                    )
                })
                .collect();
            let base_scores: Vec<f64> = (0..k).map(|c| (c as f64) * 0.1 - 0.3).collect();
            let ens_obl = TreeEnsemble::from_oblivious(
                n_cols,
                base_scores.clone(),
                PostTransform::Identity,
                k as u32,
                obl_trees,
            )
            .unwrap();

            // 2. VectorLeaf FlatTree for K >= 2 (and multi-output separate trees for K == 3, 7).
            let mut extra_ensembles: Vec<(&str, TreeEnsemble)> = vec![("oblivious", ens_obl)];
            if k >= 2 {
                let vf_depths: &[(u32, usize)] = if cfg!(miri) {
                    &[(0, 1), (4, 12), (8, 31)]
                } else {
                    &[(0, 1), (3, 7), (6, 48), (9, 63), (11, 127)]
                };
                let vf_trees: Vec<FlatTree> = vf_depths
                    .iter()
                    .enumerate()
                    .map(|(i, &(d, nl))| {
                        build_controlled_flat_tree(
                            &mut rng,
                            n_cols,
                            nl,
                            d,
                            (i % 3) as u8,
                            (i % 3) as u8,
                            scales[i % scales.len()],
                            k,
                        )
                    })
                    .collect();
                extra_ensembles.push((
                    "vector_flat",
                    TreeEnsemble::try_new(
                        n_cols,
                        base_scores.clone(),
                        PostTransform::Identity,
                        vf_trees,
                    )
                    .unwrap(),
                ));
            }
            if k == 3 || k == 7 {
                // Separate-tree multi-output FlatTree AND multi-channel ObliviousTree.
                let n_trees = k * (if cfg!(miri) { 1 } else { 2 });
                let flat_multi: Vec<FlatTree> = (0..n_trees)
                    .map(|i| {
                        build_controlled_flat_tree(
                            &mut rng,
                            n_cols,
                            if i % 2 == 0 { 16 } else { 31 },
                            if i % 2 == 0 { 5 } else { 8 },
                            (i % 3) as u8,
                            (i % 3) as u8,
                            scales[i % scales.len()],
                            1,
                        )
                    })
                    .collect();
                extra_ensembles.push((
                    "multi_flat",
                    TreeEnsemble::try_new(
                        n_cols,
                        base_scores.clone(),
                        PostTransform::Identity,
                        flat_multi,
                    )
                    .unwrap(),
                ));
                let obl_multi: Vec<ObliviousTree> = (0..n_trees)
                    .map(|i| {
                        build_controlled_oblivious_tree(
                            &mut rng,
                            n_cols,
                            (i % 6) + 1,
                            (i % 3) as u8,
                            (i % 3) as u8,
                            scales[i % scales.len()],
                            1,
                        )
                    })
                    .collect();
                extra_ensembles.push((
                    "multi_oblivious",
                    TreeEnsemble::from_oblivious(
                        n_cols,
                        base_scores.clone(),
                        PostTransform::Identity,
                        1,
                        obl_multi,
                    )
                    .unwrap(),
                ));
            }

            for (kind, ens) in &extra_ensembles {
                let mut oracle_full = vec![0.0_f64; max_b * k];
                for r in 0..max_b {
                    ens.predict_row_raw_f32_into(
                        &rm_full[r * n_cols..(r + 1) * n_cols],
                        &mut oracle_full[r * k..(r + 1) * k],
                    )
                    .unwrap();
                }

                let test_bs: &[usize] = if cfg!(miri) && k != 7 {
                    &[17]
                } else {
                    batch_sizes
                };
                for &b in test_bs {
                    let rm = &rm_full[..b * n_cols];
                    let oracle = &oracle_full[..b * k];
                    let v_rm = RowMajorView::try_new(rm, b, n_cols).unwrap();
                    let (cm_p, cm_s, stride) = rm_to_cm_packed_and_strided(rm, b, n_cols);
                    let v_cm_p = ColMajorView::try_new(&cm_p, b, n_cols).unwrap();
                    let v_cm_s = ColMajorView::try_new_strided(&cm_s, b, n_cols, stride).unwrap();

                    for &mode in &modes {
                        with_forced_simd_mode(mode, || {
                            let layouts: &[(&str, RowBlockView<'_>)] = if cfg!(miri) && k != 7 {
                                &[
                                    ("rm", RowBlockView::from(v_rm)),
                                    ("cm_strided", RowBlockView::from(v_cm_s)),
                                ]
                            } else {
                                &[
                                    ("rm", RowBlockView::from(v_rm)),
                                    ("cm_packed", RowBlockView::from(v_cm_p)),
                                    ("cm_strided", RowBlockView::from(v_cm_s)),
                                ]
                            };
                            for &(layout, block) in layouts {
                                let mut out = vec![f64::NAN; b * k];
                                ens.predict_block_seq_into(block, true, &mut out).unwrap();
                                assert_f64_bits_eq(
                                    &out,
                                    oracle,
                                    &format!("{kind} K={k} B={b} {layout} {mode:?} seq"),
                                );
                                let run_par = if cfg!(miri) {
                                    layout == "rm" && k == 7 && b == max_b
                                } else {
                                    layout == "rm" && (b <= 33 || b == 129 || b == 1025)
                                };
                                if run_par {
                                    out.fill(f64::NAN);
                                    ens.predict_block_into(block, true, &mut out, &pool1)
                                        .unwrap();
                                    assert_f64_bits_eq(
                                        &out,
                                        oracle,
                                        &format!("{kind} K={k} B={b} {layout} {mode:?} 1T"),
                                    );
                                    out.fill(f64::NAN);
                                    ens.predict_block_into(block, true, &mut out, &pool_nt)
                                        .unwrap();
                                    assert_f64_bits_eq(
                                        &out,
                                        oracle,
                                        &format!("{kind} K={k} B={b} {layout} {mode:?} NT"),
                                    );
                                }
                            }
                        });
                    }
                }
            }
        }
    }

    #[test]
    fn avx512_predict_leaf_matrix_zero_ulp_parity() {
        let mut rng = SplitMix64::new(0xA512_1EAF_0003);
        let n_cols = 16usize;
        let pool_nt = ThreadPool::new(if cfg!(miri) { 2 } else { 4 }).unwrap();

        let tree_counts: &[usize] = if cfg!(miri) {
            &[1, 16, 17]
        } else {
            &[1, 7, 8, 15, 16, 17, 33]
        };
        let batch_sizes: &[usize] = if cfg!(miri) {
            &[1, 17]
        } else {
            &[1, 2, 7, 8, 15, 16, 17, 31, 32, 33, 65]
        };
        let max_b = *batch_sizes.iter().max().unwrap();
        let rm_full = gen_adversarial_f32_matrix(&mut rng, max_b, n_cols, true);

        let mut modes = Vec::new();
        if cfg!(miri) {
            if is_avx512_available() {
                modes.push(PredictSimdMode::Avx512);
            } else if std::arch::is_x86_feature_detected!("avx2") {
                modes.push(PredictSimdMode::Avx2);
            } else {
                modes.push(PredictSimdMode::Scalar);
            }
        } else {
            modes.push(PredictSimdMode::Scalar);
            if std::arch::is_x86_feature_detected!("avx2") {
                modes.push(PredictSimdMode::Avx2);
            }
            if is_avx512_available() {
                modes.push(PredictSimdMode::Avx512);
            }
        }

        for &n_trees in tree_counts {
            let flat_trees: Vec<FlatTree> = (0..n_trees)
                .map(|i| {
                    let d = if i % 9 == 0 {
                        0
                    } else if i % 7 == 0 {
                        8
                    } else {
                        ((i % 6) + 1) as u32
                    };
                    let nl = if d == 0 {
                        1
                    } else {
                        (1usize << d.min(5)).min(31)
                    };
                    build_controlled_flat_tree(
                        &mut rng,
                        n_cols,
                        nl,
                        d,
                        (i % 3) as u8,
                        (i % 3) as u8,
                        1.0,
                        1,
                    )
                })
                .collect();
            let obl_trees: Vec<ObliviousTree> = (0..n_trees)
                .map(|i| {
                    let d = if i % 8 == 0 { 0 } else { (i % 7) + 1 };
                    build_controlled_oblivious_tree(
                        &mut rng,
                        n_cols,
                        d,
                        (i % 3) as u8,
                        (i % 3) as u8,
                        1.0,
                        1,
                    )
                })
                .collect();
            let ens_flat =
                TreeEnsemble::try_new(n_cols, vec![0.0], PostTransform::Identity, flat_trees)
                    .unwrap();
            let ens_obl = TreeEnsemble::from_oblivious(
                n_cols,
                vec![0.0],
                PostTransform::Identity,
                1,
                obl_trees,
            )
            .unwrap();

            for (kind, ens) in [("flat", &ens_flat), ("oblivious", &ens_obl)] {
                for &b in batch_sizes {
                    let rm = &rm_full[..b * n_cols];
                    let v_rm = RowMajorView::try_new(rm, b, n_cols).unwrap();
                    let (cm_p, cm_s, stride) = rm_to_cm_packed_and_strided(rm, b, n_cols);
                    let v_cm_p = ColMajorView::try_new(&cm_p, b, n_cols).unwrap();
                    let v_cm_s = ColMajorView::try_new_strided(&cm_s, b, n_cols, stride).unwrap();

                    // Independent scalar oracle via forced Scalar seq.
                    let mut oracle = vec![u32::MAX; b * n_trees];
                    with_forced_simd_mode(PredictSimdMode::Scalar, || {
                        ens.predict_leaf_matrix_seq_into(RowBlockView::from(v_rm), &mut oracle)
                            .unwrap();
                    });

                    for &mode in &modes {
                        with_forced_simd_mode(mode, || {
                            for (layout, block) in [
                                ("rm", RowBlockView::from(v_rm)),
                                ("cm_packed", RowBlockView::from(v_cm_p)),
                                ("cm_strided", RowBlockView::from(v_cm_s)),
                            ] {
                                let mut got = vec![u32::MAX; b * n_trees];
                                ens.predict_leaf_matrix_seq_into(block, &mut got).unwrap();
                                assert_eq!(
                                    got, oracle,
                                    "leaf_matrix {kind} T={n_trees} B={b} {layout} {mode:?} seq mismatch"
                                );
                                let run_par = if cfg!(miri) {
                                    layout == "rm" && b == max_b && n_trees == 17
                                } else {
                                    layout == "rm"
                                };
                                if run_par {
                                    got.fill(u32::MAX);
                                    ens.predict_leaf_matrix_into(block, &mut got, &pool_nt)
                                        .unwrap();
                                    assert_eq!(
                                        got, oracle,
                                        "leaf_matrix {kind} T={n_trees} B={b} {layout} {mode:?} NT mismatch"
                                    );
                                }
                            }
                        });
                    }
                }
            }
        }
    }

    #[test]
    fn avx512_deep_compact_and_hybrid_leaf_matrix_zero_ulp_parity() {
        let mut rng = SplitMix64::new(0xA512_D16F_0006);
        let n_cols = 16usize;
        let pool_1t = ThreadPool::new(1).unwrap();
        let pool_nt = ThreadPool::new(if cfg!(miri) { 2 } else { 4 }).unwrap();

        let mut modes = Vec::new();
        if cfg!(miri) {
            if is_avx512_available() {
                modes.push(PredictSimdMode::Avx512);
            } else if std::arch::is_x86_feature_detected!("avx2") {
                modes.push(PredictSimdMode::Avx2);
            } else {
                modes.push(PredictSimdMode::Scalar);
            }
        } else {
            modes.push(PredictSimdMode::Scalar);
            if std::arch::is_x86_feature_detected!("avx2") {
                modes.push(PredictSimdMode::Avx2);
            }
            if is_avx512_available() {
                modes.push(PredictSimdMode::Avx512);
            }
        }

        // Exact node-count boundary cases (`2 * target_leaves - 1`):
        // - Native: d=6 (127 nodes), d=12 (4095 & 4097 nodes), d=15 (8179 nodes),
        //   d=16 (16383 <= COMPACT_DEEP_MAX_NODES), and d=20 (20001 > COMPACT_DEEP_MAX_NODES).
        // - Miri: scaled around Miri's COMPACT_DEEP_MAX_NODES = 512 (d in {6, 12, 15, 16, 20},
        //   node counts 63, 255, 511, 513, 601).
        let specs: &[(u32, usize, u8, u8)] = if cfg!(miri) {
            &[
                (6, 32, 0, 0),
                (12, 128, 0, 0),
                (15, 256, 1, 1),
                (16, 257, 2, 2),
                (20, 301, 2, 2),
            ]
        } else {
            &[
                (6, 64, 0, 0),
                (12, 2048, 0, 0),
                (12, 2049, 1, 1),
                (15, 4090, 2, 2),
                (16, 8192, 0, 2),
                (20, 10_001, 2, 1),
            ]
        };

        let trees: Vec<FlatTree> = specs
            .iter()
            .map(|&(d, leaves, strict_mode, def_mode)| {
                let t = build_controlled_flat_tree(
                    &mut rng,
                    n_cols,
                    leaves,
                    d,
                    strict_mode,
                    def_mode,
                    1.0,
                    1,
                );
                assert_eq!(t.max_depth(), d);
                assert_eq!(t.nodes().len(), 2 * leaves - 1);
                t
            })
            .collect();
        let ens =
            TreeEnsemble::try_new(n_cols, vec![0.25], PostTransform::Identity, trees).unwrap();

        // Exercise both compact (`>= compact_deep_min_rows`) and fallback (`< compact_deep_min_rows`)
        // batch sizes, plus both no-NaN and with-NaN matrices.
        let batch_sizes: &[usize] = if cfg!(miri) {
            &[17, 33]
        } else {
            &[65, 257, 1025]
        };
        let max_b = *batch_sizes.iter().max().unwrap();

        for &include_nan in &[false, true] {
            let rm_full = gen_adversarial_f32_matrix(&mut rng, max_b, n_cols, include_nan);
            let mut pred_oracle_full = vec![0.0_f64; max_b];
            for r in 0..max_b {
                pred_oracle_full[r] = ens
                    .predict_row_raw_f32(&rm_full[r * n_cols..(r + 1) * n_cols])
                    .unwrap();
            }

            for &b in batch_sizes {
                let rm = &rm_full[..b * n_cols];
                let v_rm = RowMajorView::try_new(rm, b, n_cols).unwrap();
                let block = RowBlockView::from(v_rm);
                let pred_oracle = &pred_oracle_full[..b];

                let mut lm_oracle = vec![u32::MAX; b * ens.num_trees()];
                with_forced_simd_mode(PredictSimdMode::Scalar, || {
                    ens.predict_leaf_matrix_seq_into(block, &mut lm_oracle)
                        .unwrap();
                });

                for &mode in &modes {
                    with_forced_simd_mode(mode, || {
                        let mut pred_seq = vec![f64::NAN; b];
                        let mut pred_1t = vec![f64::NAN; b];
                        let mut pred_nt = vec![f64::NAN; b];
                        ens.predict_block_seq_into(block, true, &mut pred_seq)
                            .unwrap();
                        ens.predict_block_into(block, true, &mut pred_1t, &pool_1t)
                            .unwrap();
                        ens.predict_block_into(block, true, &mut pred_nt, &pool_nt)
                            .unwrap();
                        let tag = format!("deep_pred B={b} nan={include_nan} {mode:?}");
                        assert_f64_bits_eq(&pred_seq, pred_oracle, &format!("{tag} seq"));
                        assert_f64_bits_eq(&pred_1t, pred_oracle, &format!("{tag} 1T"));
                        assert_f64_bits_eq(&pred_nt, pred_oracle, &format!("{tag} NT"));

                        let mut lm_seq = vec![u32::MAX; b * ens.num_trees()];
                        let mut lm_1t = vec![u32::MAX; b * ens.num_trees()];
                        let mut lm_nt = vec![u32::MAX; b * ens.num_trees()];
                        ens.predict_leaf_matrix_seq_into(block, &mut lm_seq)
                            .unwrap();
                        ens.predict_leaf_matrix_into(block, &mut lm_1t, &pool_1t)
                            .unwrap();
                        ens.predict_leaf_matrix_into(block, &mut lm_nt, &pool_nt)
                            .unwrap();
                        assert_eq!(lm_seq, lm_oracle, "{tag} leaf_matrix seq");
                        assert_eq!(lm_1t, lm_oracle, "{tag} leaf_matrix 1T");
                        assert_eq!(lm_nt, lm_oracle, "{tag} leaf_matrix NT");
                    });
                }
            }
        }
    }

    #[test]
    fn avx512_oblivious_rm_transpose_and_unmasked_tails_zero_ulp_parity() {
        let mut rng = SplitMix64::new(0xA512_72A0_0005);
        // Narrow `n_cols = 8` so `total_levels >= 2 * n_cols` (`16`) triggers L1d RM->CM stack
        // transpose for `B >= 32`, while `single_tree` (`total_levels = 4 < 16`) exercises the
        // non-transposed dual-chain `eval_oblivious_rm_16` + unmasked 8-row `eval_oblivious_rm_8`
        // + `eval_oblivious_rm_tail_8` paths on the exact same batch sizes (including under Miri).
        let n_cols = 8usize;
        let ks: &[usize] = if cfg!(miri) {
            &[1, 3, 5, 6, 7, 11]
        } else {
            &[1, 2, 3, 4, 5, 6, 7, 8, 9, 11, 13, 15]
        };
        let batch_sizes: &[usize] = if cfg!(miri) {
            &[1, 7, 8, 9, 15, 33]
        } else {
            &[1, 2, 7, 8, 9, 15, 16, 17, 31, 32, 33, 64, 65, 129]
        };
        let max_b = *batch_sizes.iter().max().unwrap();
        let rm_full = gen_adversarial_f32_matrix(&mut rng, max_b, n_cols, true);

        let mut modes = Vec::new();
        if cfg!(miri) {
            if is_avx512_available() {
                modes.push(PredictSimdMode::Avx512);
            } else if std::arch::is_x86_feature_detected!("avx2") {
                modes.push(PredictSimdMode::Avx2);
            } else {
                modes.push(PredictSimdMode::Scalar);
            }
        } else {
            modes.push(PredictSimdMode::Scalar);
            if std::arch::is_x86_feature_detected!("avx2") {
                modes.push(PredictSimdMode::Avx2);
            }
            if is_avx512_available() {
                modes.push(PredictSimdMode::Avx512);
            }
        }

        let scales = [1e-50_f64, 1e-9, 1.0, 1e8, 1e13];
        for &k in ks {
            let base_scores: Vec<f64> = (0..k).map(|c| (c as f64) * 0.05 - 0.1).collect();
            // Ensemble 1: `total_levels = 0 + 4*5 = 20 >= 2 * 8` (exercises RM->CM transpose + depth-0 mix).
            let transposed_trees: Vec<ObliviousTree> = [0usize, 4, 4, 4, 4, 4]
                .iter()
                .enumerate()
                .map(|(i, &d)| {
                    build_controlled_oblivious_tree(
                        &mut rng,
                        n_cols,
                        d,
                        (i % 3) as u8,
                        (i % 3) as u8,
                        scales[i % scales.len()],
                        k,
                    )
                })
                .collect();
            let ens_transposed = TreeEnsemble::from_oblivious(
                n_cols,
                base_scores.clone(),
                PostTransform::Identity,
                k as u32,
                transposed_trees,
            )
            .unwrap();

            // Ensemble 2: `total_levels = 4 < 2 * 8` (exercises direct RM dual-chain & YMM-8 paths).
            let direct_trees = vec![build_controlled_oblivious_tree(
                &mut rng,
                n_cols,
                4,
                2,
                2,
                scales[k % scales.len()],
                k,
            )];
            let ens_direct = TreeEnsemble::from_oblivious(
                n_cols,
                base_scores,
                PostTransform::Identity,
                k as u32,
                direct_trees,
            )
            .unwrap();

            for (label, ens) in [
                ("transposed_rm", &ens_transposed),
                ("direct_rm", &ens_direct),
            ] {
                let mut oracle_full = vec![0.0_f64; max_b * k];
                for r in 0..max_b {
                    ens.predict_row_raw_f32_into(
                        &rm_full[r * n_cols..(r + 1) * n_cols],
                        &mut oracle_full[r * k..(r + 1) * k],
                    )
                    .unwrap();
                }
                for &b in batch_sizes {
                    let rm = &rm_full[..b * n_cols];
                    let oracle = &oracle_full[..b * k];
                    let v_rm = RowMajorView::try_new(rm, b, n_cols).unwrap();
                    let (cm_p, _, _) = rm_to_cm_packed_and_strided(rm, b, n_cols);
                    let v_cm = ColMajorView::try_new(&cm_p, b, n_cols).unwrap();
                    for &mode in &modes {
                        with_forced_simd_mode(mode, || {
                            for (layout, block) in [
                                ("rm", RowBlockView::from(v_rm)),
                                ("cm", RowBlockView::from(v_cm)),
                            ] {
                                let mut out = vec![f64::NAN; b * k];
                                ens.predict_block_seq_into(block, true, &mut out).unwrap();
                                assert_f64_bits_eq(
                                    &out,
                                    oracle,
                                    &format!("{label} K={k} B={b} {layout} {mode:?}"),
                                );
                            }
                        });
                    }
                }
            }
        }
    }

    fn ordered_f64_bits(x: f64) -> u64 {
        let bits = x.to_bits();
        if (bits >> 63) != 0 {
            !bits
        } else {
            bits ^ (1u64 << 63)
        }
    }

    fn ulp_distance_f64(a: f64, b: f64) -> u64 {
        if a == b {
            return 0;
        }
        ordered_f64_bits(a).abs_diff(ordered_f64_bits(b))
    }

    fn assert_f64_matches_std_exp_oracle(got: &[f64], expected: &[f64], ctx: &str) {
        assert_eq!(got.len(), expected.len(), "{ctx}: length mismatch");
        for (i, (&g, &e)) in got.iter().zip(expected).enumerate() {
            assert!(
                g.is_finite() && e.is_finite(),
                "{ctx}: non-finite value at idx {i}: got={g:?} expected={e:?}"
            );
            #[cfg(not(miri))]
            {
                let ulp = ulp_distance_f64(g, e);
                assert!(
                    ulp <= 4,
                    "{ctx}: std::f64::exp oracle mismatch at idx {i}: got={g:?} expected={e:?} ulp={ulp}"
                );
            }
            #[cfg(miri)]
            {
                if e == 0.0 {
                    assert_eq!(
                        g, 0.0,
                        "{ctx}: Miri std::f64::exp oracle mismatch at idx {i}: got={g:?} expected=0.0"
                    );
                } else {
                    let ulp = ulp_distance_f64(g, e);
                    let rel = (g - e).abs() / e.abs();
                    assert!(
                        ulp <= 4 || rel <= 1e-12,
                        "{ctx}: Miri std::f64::exp oracle mismatch at idx {i}: got={g:?} expected={e:?} ulp={ulp} rel={rel:e}"
                    );
                }
            }
        }
    }

    fn rm_to_cm_strided_with_inf_padding(
        rm: &[f32],
        n_rows: usize,
        n_cols: usize,
    ) -> (Vec<f32>, usize) {
        let stride = n_rows + 4;
        let mut strided = vec![f32::INFINITY; stride * n_cols];
        for c in 0..n_cols {
            for r in 0..n_rows {
                strided[c * stride + r] = rm[r * n_cols + c];
            }
            strided[c * stride + n_rows] = f32::INFINITY;
            strided[c * stride + n_rows + 1] = f32::NEG_INFINITY;
            strided[c * stride + n_rows + 2] = f32::NAN;
            strided[c * stride + n_rows + 3] = f32::NEG_INFINITY;
        }
        (strided, stride)
    }

    fn rm_to_csr_f32_and_f64(
        rm: &[f32],
        n_rows: usize,
        n_cols: usize,
    ) -> (Vec<usize>, Vec<u32>, Vec<f32>, Vec<f64>) {
        let mut indptr = Vec::with_capacity(n_rows + 1);
        let mut indices = Vec::new();
        let mut vals_f32 = Vec::new();
        let mut vals_f64 = Vec::new();
        indptr.push(0);
        for r in 0..n_rows {
            for c in 0..n_cols {
                let v = rm[r * n_cols + c];
                // Omit exact +0.0 so CSR is genuinely sparse while preserving explicit -0.0 and NaN.
                if v.to_bits() != 0.0_f32.to_bits() {
                    indices.push(c as u32);
                    vals_f32.push(v);
                    vals_f64.push(f64::from(v));
                }
            }
            indptr.push(indices.len());
        }
        (indptr, indices, vals_f32, vals_f64)
    }

    /// Generates an adversarial `f32` feature matrix with `~18% NaN`, explicit `±0.0`,
    /// sparse `+0.0` runs (including an all-zero CSR row), subnormals, and extreme magnitudes.
    fn gen_p2_gap10_adversarial_matrix(
        rng: &mut SplitMix64,
        n_rows: usize,
        n_cols: usize,
    ) -> Vec<f32> {
        let mut out = vec![0.0_f32; n_rows * n_cols];
        for r in 0..n_rows {
            if r == 5 {
                // Keep row 5 all +0.0 to exercise an empty CSR row (`indptr[5] == indptr[6]`).
                continue;
            }
            for c in 0..n_cols {
                let roll = rng.next_u64() % 100;
                let v = if roll < 18 {
                    f32::NAN
                } else if roll < 38 {
                    0.0_f32
                } else if roll < 45 {
                    -0.0_f32
                } else if roll < 49 {
                    f32::from_bits(1)
                } else if roll < 53 {
                    -f32::from_bits(1)
                } else if roll < 56 {
                    f32::MIN_POSITIVE
                } else if roll < 59 {
                    -f32::MIN_POSITIVE
                } else if roll < 62 {
                    1e-30_f32
                } else if roll < 65 {
                    1e12_f32
                } else {
                    (((rng.next_u64() as f64) / (u64::MAX as f64)) * 3.0 - 1.5) as f32
                };
                out[r * n_cols + c] = v;
            }
        }
        // Seed row 0 with explicit NaN, -0.0, +0.0, and finite values so B = 1 exercises all of them.
        if n_rows >= 1 && n_cols >= 6 {
            out[0] = f32::NAN;
            out[1] = -0.0_f32;
            out[2] = 0.0_f32;
            out[3] = f32::from_bits(1);
            out[4] = -0.35_f32;
            out[5] = 0.65_f32;
        }
        // Deterministically drive feature 0 on rows 1..=8 (skipping empty CSR row 5, using row 9)
        // across [-0.9, +0.9] so all 8 leaves of build_feature0_extreme_flat_tree are visited.
        let probe_f0 = [
            -0.9_f32, -0.6_f32, -0.35_f32, -0.1_f32, 0.1_f32, 0.35_f32, 0.6_f32, 0.9_f32,
        ];
        let probe_rows = [1usize, 2, 3, 4, 6, 7, 8, 9];
        for (&r, &val) in probe_rows.iter().zip(&probe_f0) {
            if r < n_rows {
                out[r * n_cols] = val;
            }
        }
        // Deterministically cover all 8 octants of features (0, 4, 5) on rows 10..18 so all 8
        // leaves of build_3feat_extreme_obl are visited even at Miri's max_b = 33.
        for oct in 0..8usize {
            let r = 10 + oct;
            if r < n_rows && n_cols > 5 {
                out[r * n_cols] = if (oct & 4) == 0 { -0.4_f32 } else { 0.4_f32 };
                out[r * n_cols + 4] = if (oct & 2) == 0 { -0.4_f32 } else { 0.4_f32 };
                out[r * n_cols + 5] = if (oct & 1) == 0 { -0.4_f32 } else { 0.4_f32 };
            }
        }
        out
    }

    fn independent_std_exp_post_transform(
        post_transform: PostTransform,
        k: usize,
        raw: &[f64],
    ) -> Vec<f64> {
        let mut out = raw.to_vec();
        match post_transform {
            PostTransform::Identity => {}
            PostTransform::Sigmoid => {
                for v in &mut out {
                    let x = *v;
                    *v = if x >= 0.0 {
                        1.0 / (1.0 + (-x).exp())
                    } else {
                        let e = x.exp();
                        e / (1.0 + e)
                    };
                }
            }
            PostTransform::Exp => {
                for v in &mut out {
                    *v = v.clamp(-500.0, 500.0).exp();
                }
            }
            PostTransform::Softmax => {
                for row in out.chunks_exact_mut(k) {
                    let mut max_v = f64::NEG_INFINITY;
                    for &s in row.iter() {
                        if s > max_v {
                            max_v = s;
                        }
                    }
                    let mut sum = 0.0_f64;
                    for s in row.iter_mut() {
                        let e = (*s - max_v).exp();
                        *s = e;
                        sum += e;
                    }
                    if sum > 0.0 && sum.is_finite() {
                        for s in row.iter_mut() {
                            *s /= sum;
                        }
                    }
                }
            }
        }
        out
    }

    fn independent_flat_oracle(
        trees: &[FlatTree],
        base_scores: &[f64],
        post_transform: PostTransform,
        rm: &[f32],
        n_rows: usize,
        n_cols: usize,
    ) -> (Vec<f64>, Vec<f64>) {
        let k = base_scores.len();
        let mut raw = vec![0.0_f64; n_rows * k];
        for r in 0..n_rows {
            let row = &rm[r * n_cols..(r + 1) * n_cols];
            let acc = &mut raw[r * k..(r + 1) * k];
            acc.copy_from_slice(base_scores);
            for (t_idx, tree) in trees.iter().enumerate() {
                let nodes = tree.nodes();
                let mut idx = 0usize;
                loop {
                    let node = &nodes[idx];
                    if node.is_leaf() {
                        if let Some(lvs) = tree.leaf_values() {
                            let lid = node.right_child_or_leaf_id as usize;
                            for c in 0..k {
                                acc[c] += lvs[lid * k + c];
                            }
                        } else {
                            let out_idx = t_idx % k;
                            acc[out_idx] += node.threshold_or_value;
                        }
                        break;
                    }
                    let x = f64::from(row[node.feature as usize]);
                    let go_left = if x.is_nan() {
                        node.default_left()
                    } else if node.is_strict_lt() {
                        x < node.threshold_or_value
                    } else {
                        x <= node.threshold_or_value
                    };
                    idx = if go_left {
                        node.left_child as usize
                    } else {
                        node.right_child_or_leaf_id as usize
                    };
                }
            }
        }
        let transformed = independent_std_exp_post_transform(post_transform, k, &raw);
        (raw, transformed)
    }

    fn independent_oblivious_oracle(
        trees: &[ObliviousTree],
        base_scores: &[f64],
        post_transform: PostTransform,
        rm: &[f32],
        n_rows: usize,
        n_cols: usize,
    ) -> (Vec<f64>, Vec<f64>) {
        let k = base_scores.len();
        let mut raw = vec![0.0_f64; n_rows * k];
        for r in 0..n_rows {
            let row = &rm[r * n_cols..(r + 1) * n_cols];
            let acc = &mut raw[r * k..(r + 1) * k];
            acc.copy_from_slice(base_scores);
            for (t_idx, tree) in trees.iter().enumerate() {
                let mut leaf_idx = 0usize;
                for split in tree.splits() {
                    let x = f64::from(row[split.feature as usize]);
                    let go_left = if x.is_nan() {
                        split.default_left()
                    } else if split.is_strict_lt() {
                        x < split.threshold
                    } else {
                        x <= split.threshold
                    };
                    leaf_idx = (leaf_idx << 1) | usize::from(!go_left);
                }
                let lvs = tree.leaf_values();
                let vd = tree.leaf_vector_dim() as usize;
                if vd > 1 {
                    for c in 0..k {
                        acc[c] += lvs[leaf_idx * vd + c];
                    }
                } else {
                    let out_idx = t_idx % k;
                    acc[out_idx] += lvs[leaf_idx];
                }
            }
        }
        let transformed = independent_std_exp_post_transform(post_transform, k, &raw);
        (raw, transformed)
    }

    /// Builds a balanced depth-3 (8-leaf) feature-0 partition tree (`FlatTree`) whose 8 leaves
    /// deterministically emit the supplied `leaf_values` (of length `8 * vector_dim`), with
    /// mixed `default_left` and `strict_lt` flags.
    fn build_feature0_extreme_flat_tree(
        n_cols: usize,
        vector_dim: usize,
        leaf_values: &[f64],
    ) -> FlatTree {
        assert_eq!(leaf_values.len(), 8 * vector_dim);
        // Binary heap layout 0..15: internal nodes 0..7, leaves 7..15.
        let thresholds = [0.0, -0.5, 0.5, -0.75, -0.25, 0.25, 0.75];
        let mut nodes = Vec::with_capacity(15);
        for (i, &thr) in thresholds.iter().enumerate() {
            let depth = if i == 0 {
                0u8
            } else if i <= 2 {
                1u8
            } else {
                2u8
            };
            let def_left = i % 2 == 0;
            let strict_lt = i % 2 == 1;
            nodes.push(TreeNode::numerical_split_with_flags(
                0,
                thr,
                (2 * i + 1) as u32,
                (2 * i + 2) as u32,
                def_left,
                strict_lt,
                false,
                depth,
            ));
        }
        for (leaf_id, chunk) in leaf_values.chunks_exact(vector_dim).enumerate() {
            let scalar_v = if vector_dim > 1 { 0.0 } else { chunk[0] };
            nodes.push(TreeNode::leaf(scalar_v, leaf_id as u32, 3));
        }
        if vector_dim > 1 {
            FlatTree::try_new_vector(
                n_cols,
                &nodes,
                vector_dim as u32,
                Some(leaf_values),
                None,
                Vec::new(),
            )
            .unwrap()
        } else {
            FlatTree::try_new(n_cols, &nodes, None, Vec::new()).unwrap()
        }
    }

    /// Replaces every leaf value in `tree` with zero (preserving topology and `d > 6` traversal)
    /// so pairing with an extreme-logit tree exercises both `d <= 6` and `d > 6` compiled-plan
    /// paths while preserving exact extreme logits `{-1000.0, 0.0, +1000.0, 1e-50, 1e13}`.
    fn zero_flat_tree_leaves(tree: &FlatTree, n_cols: usize, vector_dim: usize) -> FlatTree {
        let mut nodes = tree.nodes().to_vec();
        let mut n_leaves = 0usize;
        for node in &mut nodes {
            if node.is_leaf() {
                node.threshold_or_value = 0.0;
                n_leaves += 1;
            }
        }
        if vector_dim > 1 {
            let zeros = vec![0.0_f64; n_leaves * vector_dim];
            FlatTree::try_new_vector(
                n_cols,
                &nodes,
                vector_dim as u32,
                Some(&zeros),
                None,
                Vec::new(),
            )
            .unwrap()
        } else {
            FlatTree::try_new(n_cols, &nodes, None, Vec::new()).unwrap()
        }
    }

    /// Builds a depth-3 (8-leaf) oblivious tree partitioning feature 0 across `[-0.5, 0.0, 0.5]`
    /// with mixed `default_left`/`strict_lt`, emitting `leaf_values` (`8 * vector_dim`).
    fn build_feature0_extreme_oblivious_tree(
        n_cols: usize,
        vector_dim: usize,
        leaf_values: &[f64],
    ) -> ObliviousTree {
        assert_eq!(leaf_values.len(), 8 * vector_dim);
        let splits = [
            ObliviousSplit::numerical_with_flags(0, 0.0, true, false, false),
            ObliviousSplit::numerical_with_flags(0, -0.5, false, true, false),
            ObliviousSplit::numerical_with_flags(0, 0.5, true, true, false),
        ];
        ObliviousTree::try_new(
            n_cols,
            &splits,
            leaf_values,
            vector_dim as u32,
            Vec::new(),
            None,
            None,
        )
        .unwrap()
    }

    #[test]
    fn p2_gap10_predict_simd_mode_transforms_and_csr_zero_ulp() {
        let mut rng = SplitMix64::new(0xA512_6A10_0010);
        let n_cols = 12usize;
        let pool_1t = ThreadPool::new(1).unwrap();
        let pool_4t = ThreadPool::new(4).unwrap();

        let batch_sizes: &[usize] = if cfg!(miri) {
            &[1, 7, 16, 33]
        } else {
            &[1, 7, 16, 33, 64]
        };
        let max_b = *batch_sizes.iter().max().unwrap();

        let rm_full = gen_p2_gap10_adversarial_matrix(&mut rng, max_b, n_cols);
        let nan_count = rm_full.iter().filter(|v| v.is_nan()).count();
        let nan_pct = (nan_count as f64) * 100.0 / (rm_full.len() as f64);
        assert!(
            (12.0..=25.0).contains(&nan_pct),
            "expected ~18% NaN density, got {nan_pct:.2}% ({nan_count}/{})",
            rm_full.len()
        );

        let mut modes = Vec::new();
        if cfg!(miri) {
            if is_avx512_available() {
                modes.push(PredictSimdMode::Avx512);
            } else if std::arch::is_x86_feature_detected!("avx2") {
                modes.push(PredictSimdMode::Avx2);
            } else {
                modes.push(PredictSimdMode::Scalar);
            }
        } else {
            modes.push(PredictSimdMode::Scalar);
            if std::arch::is_x86_feature_detected!("avx2") {
                modes.push(PredictSimdMode::Avx2);
            }
            if is_avx512_available() {
                modes.push(PredictSimdMode::Avx512);
            }
        }

        // Helper closure verifying:
        // - 0-ULP parity across PredictSimdMode::{Scalar, Avx2, Avx512}
        // - 0-ULP parity across Seq == 1T == 4T
        // - 0-ULP parity across RowMajor<f32> == ColMajor_strided<f32> (with ±inf padding)
        //   == Csr<f32> == Csr<f64>
        //   (Note: under Miri, `PostTransform::Exp` calls `std::f64::exp` to which Miri injects
        //   intentional per-call transcendental ULP noise; `Sigmoid` and `Softmax` use pure
        //   IEEE-754 `kernels::math::exp_*` and remain strictly 0-ULP even under Miri. Under
        //   Miri, `Exp` verifies strict 0-ULP on raw margins plus <= 1e-12 rel / <= 4 ULP on
        //   transformed outputs; on native, EVERY transform including `Exp` enforces 0-ULP.)
        // - Independent pure-std::f64::exp mathematical oracle parity (<= 4 ULP native, 1e-12 rel Miri)
        let verify_ensemble = |name: &str,
                               ens: &TreeEnsemble,
                               post_transform: PostTransform,
                               k: usize,
                               oracle_full: &[f64],
                               sizes: &[usize]| {
            if std::arch::is_x86_feature_detected!("avx2") {
                assert!(
                    ens.compiled_plan_arc().is_some(),
                    "{name}: expected compiled prediction plan to be active on AVX2+"
                );
            }
            let miri_libm_exp = cfg!(miri) && post_transform == PostTransform::Exp;
            let assert_parity = |got: &[f64], reference: &[f64], ctx: &str| {
                if miri_libm_exp {
                    assert_f64_matches_std_exp_oracle(got, reference, ctx);
                } else {
                    assert_f64_bits_eq(got, reference, ctx);
                }
            };
            let max_size = *sizes.iter().max().unwrap();
            for &b in sizes {
                let rm = &rm_full[..b * n_cols];
                let oracle = &oracle_full[..b * k];
                let v_rm = RowMajorView::try_new(rm, b, n_cols).unwrap();
                let (cm_s, stride) = rm_to_cm_strided_with_inf_padding(rm, b, n_cols);
                let v_cm_s = ColMajorView::try_new_strided(&cm_s, b, n_cols, stride).unwrap();
                let (indptr, indices, vals_f32, vals_f64) = rm_to_csr_f32_and_f64(rm, b, n_cols);
                let v_csr_f32 = CsrView::try_new(b, n_cols, &indptr, &indices, &vals_f32).unwrap();
                let v_csr_f64 = CsrView::try_new(b, n_cols, &indptr, &indices, &vals_f64).unwrap();

                let layouts = [
                    ("rm_f32", RowBlockView::from(v_rm)),
                    ("cm_strided_f32", RowBlockView::from(v_cm_s)),
                    ("csr_f32", RowBlockView::from(v_csr_f32)),
                    ("csr_f64", RowBlockView::from(v_csr_f64)),
                ];

                // Establish exact Scalar + rm_f32 + seq baseline for strict 0-ULP cross-ISA/layout/thread parity.
                let mut scalar_ref = vec![f64::NAN; b * k];
                with_forced_simd_mode(PredictSimdMode::Scalar, || {
                    ens.predict_block_seq_into(RowBlockView::from(v_rm), false, &mut scalar_ref)
                        .unwrap();
                });
                assert_f64_matches_std_exp_oracle(
                    &scalar_ref,
                    oracle,
                    &format!("{name} B={b} Scalar rm_f32 seq vs std::f64::exp oracle"),
                );

                // Under Miri, also lock down strict 0-ULP raw-margin parity for PostTransform::Exp.
                let scalar_raw_ref = if miri_libm_exp {
                    let mut raw = vec![f64::NAN; b * k];
                    with_forced_simd_mode(PredictSimdMode::Scalar, || {
                        ens.predict_block_seq_into(RowBlockView::from(v_rm), true, &mut raw)
                            .unwrap();
                    });
                    Some(raw)
                } else {
                    None
                };

                for &mode in &modes {
                    with_forced_simd_mode(mode, || {
                        for &(layout, block) in &layouts {
                            let mut out = vec![f64::NAN; b * k];
                            ens.predict_block_seq_into(block, false, &mut out).unwrap();
                            assert_parity(
                                &out,
                                &scalar_ref,
                                &format!("{name} B={b} {layout} {mode:?} seq"),
                            );

                            if let Some(raw_ref) = &scalar_raw_ref {
                                out.fill(f64::NAN);
                                ens.predict_block_seq_into(block, true, &mut out).unwrap();
                                assert_f64_bits_eq(
                                    &out,
                                    raw_ref,
                                    &format!("{name} B={b} {layout} {mode:?} seq raw"),
                                );
                            }

                            // Under Miri, run 1T/4T thread-pool checks at max_size on rm_f32 &
                            // csr_f32 (avoiding redundant Miri thread-barrier overhead while
                            // testing seq on all 4 layouts & all B in {1, 7, 16, 33}); native
                            // runs 1T & 4T for every (B, layout, mode).
                            let run_par = !cfg!(miri)
                                || (b == max_size && (layout == "rm_f32" || layout == "csr_f32"));
                            if run_par {
                                out.fill(f64::NAN);
                                ens.predict_block_into(block, false, &mut out, &pool_1t)
                                    .unwrap();
                                assert_parity(
                                    &out,
                                    &scalar_ref,
                                    &format!("{name} B={b} {layout} {mode:?} 1T"),
                                );

                                out.fill(f64::NAN);
                                ens.predict_block_into(block, false, &mut out, &pool_4t)
                                    .unwrap();
                                assert_parity(
                                    &out,
                                    &scalar_ref,
                                    &format!("{name} B={b} {layout} {mode:?} 4T"),
                                );
                            }
                        }
                    });
                }
            }
        };

        // --------------------------------------------------------------------
        // Part 1: Moderate + Adversarial (NaN / ±0.0 / mixed default_left & strict_lt)
        // Ensembles across ALL non-identity transforms, FlatTree (d <= 6 & d > 6) and
        // ObliviousTree (including fused Softmax K = 7).
        // --------------------------------------------------------------------
        let flat_depths_k1: &[(u32, usize)] = if cfg!(miri) {
            &[(5, 16), (8, 25)]
        } else {
            &[(0, 1), (3, 6), (6, 48), (8, 31), (10, 63)]
        };
        let obl_depths_k1: &[usize] = if cfg!(miri) {
            &[0, 4]
        } else {
            &[0, 3, 5, 6, 7]
        };

        // 1a. FlatTree Sigmoid (K = 1, d <= 6 & d > 6).
        {
            let trees: Vec<FlatTree> = flat_depths_k1
                .iter()
                .enumerate()
                .map(|(i, &(d, nl))| {
                    build_controlled_flat_tree(
                        &mut rng,
                        n_cols,
                        nl,
                        d,
                        (i % 3) as u8,
                        (i % 3) as u8,
                        1.4,
                        1,
                    )
                })
                .collect();
            let base = vec![0.25];
            let (_, oracle_full) = independent_flat_oracle(
                &trees,
                &base,
                PostTransform::Sigmoid,
                &rm_full,
                max_b,
                n_cols,
            );
            let ens = TreeEnsemble::try_new(n_cols, base, PostTransform::Sigmoid, trees).unwrap();
            verify_ensemble(
                "flat_sigmoid_k1",
                &ens,
                PostTransform::Sigmoid,
                1,
                &oracle_full,
                batch_sizes,
            );
        }

        // 1b. FlatTree Exp (K = 1, d <= 6 & d > 6).
        {
            let trees: Vec<FlatTree> = flat_depths_k1
                .iter()
                .enumerate()
                .map(|(i, &(d, nl))| {
                    build_controlled_flat_tree(
                        &mut rng,
                        n_cols,
                        nl,
                        d,
                        (i % 3) as u8,
                        (i % 3) as u8,
                        1.1,
                        1,
                    )
                })
                .collect();
            let base = vec![-0.3];
            let (_, oracle_full) =
                independent_flat_oracle(&trees, &base, PostTransform::Exp, &rm_full, max_b, n_cols);
            let ens = TreeEnsemble::try_new(n_cols, base, PostTransform::Exp, trees).unwrap();
            verify_ensemble(
                "flat_exp_k1",
                &ens,
                PostTransform::Exp,
                1,
                &oracle_full,
                batch_sizes,
            );
        }

        // 1c. FlatTree Softmax classic multi-output (K = 4, d <= 6 & d > 6).
        {
            let k = 4usize;
            let specs: &[(u32, usize)] = if cfg!(miri) {
                &[(3, 6), (6, 20), (8, 25), (5, 12)]
            } else {
                &[
                    (3, 6),
                    (6, 40),
                    (8, 31),
                    (9, 48),
                    (4, 12),
                    (5, 24),
                    (7, 31),
                    (10, 63),
                ]
            };
            let trees: Vec<FlatTree> = specs
                .iter()
                .enumerate()
                .map(|(i, &(d, nl))| {
                    build_controlled_flat_tree(
                        &mut rng,
                        n_cols,
                        nl,
                        d,
                        (i % 3) as u8,
                        (i % 3) as u8,
                        1.3,
                        1,
                    )
                })
                .collect();
            let base = vec![-0.4, 0.0, 0.35, 0.8];
            let (_, oracle_full) = independent_flat_oracle(
                &trees,
                &base,
                PostTransform::Softmax,
                &rm_full,
                max_b,
                n_cols,
            );
            let ens = TreeEnsemble::try_new(n_cols, base, PostTransform::Softmax, trees).unwrap();
            verify_ensemble(
                "flat_softmax_classic_k4",
                &ens,
                PostTransform::Softmax,
                k,
                &oracle_full,
                batch_sizes,
            );
        }

        // 1d. FlatTree Softmax VectorLeaf (K = 7, d <= 6 & d > 6).
        {
            let k = 7usize;
            let trees: Vec<FlatTree> = flat_depths_k1
                .iter()
                .enumerate()
                .map(|(i, &(d, nl))| {
                    build_controlled_flat_tree(
                        &mut rng,
                        n_cols,
                        nl,
                        d,
                        (i % 3) as u8,
                        (i % 3) as u8,
                        1.25,
                        k,
                    )
                })
                .collect();
            let base = vec![-0.6, -0.3, 0.0, 0.15, 0.35, 0.55, 0.9];
            let (_, oracle_full) = independent_flat_oracle(
                &trees,
                &base,
                PostTransform::Softmax,
                &rm_full,
                max_b,
                n_cols,
            );
            let ens = TreeEnsemble::try_new(n_cols, base, PostTransform::Softmax, trees).unwrap();
            verify_ensemble(
                "flat_softmax_vector_k7",
                &ens,
                PostTransform::Softmax,
                k,
                &oracle_full,
                batch_sizes,
            );
        }

        // 1e. ObliviousTree Sigmoid (K = 1).
        {
            let trees: Vec<ObliviousTree> = obl_depths_k1
                .iter()
                .enumerate()
                .map(|(i, &d)| {
                    build_controlled_oblivious_tree(
                        &mut rng,
                        n_cols,
                        d,
                        (i % 3) as u8,
                        (i % 3) as u8,
                        1.4,
                        1,
                    )
                })
                .collect();
            let base = vec![-0.15];
            let (_, oracle_full) = independent_oblivious_oracle(
                &trees,
                &base,
                PostTransform::Sigmoid,
                &rm_full,
                max_b,
                n_cols,
            );
            let ens = TreeEnsemble::from_oblivious(n_cols, base, PostTransform::Sigmoid, 1, trees)
                .unwrap();
            verify_ensemble(
                "oblivious_sigmoid_k1",
                &ens,
                PostTransform::Sigmoid,
                1,
                &oracle_full,
                batch_sizes,
            );
        }

        // 1f. ObliviousTree Exp (K = 1).
        {
            let trees: Vec<ObliviousTree> = obl_depths_k1
                .iter()
                .enumerate()
                .map(|(i, &d)| {
                    build_controlled_oblivious_tree(
                        &mut rng,
                        n_cols,
                        d,
                        (i % 3) as u8,
                        (i % 3) as u8,
                        1.1,
                        1,
                    )
                })
                .collect();
            let base = vec![0.2];
            let (_, oracle_full) = independent_oblivious_oracle(
                &trees,
                &base,
                PostTransform::Exp,
                &rm_full,
                max_b,
                n_cols,
            );
            let ens =
                TreeEnsemble::from_oblivious(n_cols, base, PostTransform::Exp, 1, trees).unwrap();
            verify_ensemble(
                "oblivious_exp_k1",
                &ens,
                PostTransform::Exp,
                1,
                &oracle_full,
                batch_sizes,
            );
        }

        // 1g. ObliviousTree Softmax classic multi-output (K = 4).
        {
            let k = 4usize;
            let depths: &[usize] = if cfg!(miri) {
                &[0, 3, 5, 4]
            } else {
                &[0, 2, 4, 6, 3, 5, 6, 7]
            };
            let trees: Vec<ObliviousTree> = depths
                .iter()
                .enumerate()
                .map(|(i, &d)| {
                    build_controlled_oblivious_tree(
                        &mut rng,
                        n_cols,
                        d,
                        (i % 3) as u8,
                        (i % 3) as u8,
                        1.3,
                        1,
                    )
                })
                .collect();
            let base = vec![-0.5, -0.1, 0.25, 0.7];
            let (_, oracle_full) = independent_oblivious_oracle(
                &trees,
                &base,
                PostTransform::Softmax,
                &rm_full,
                max_b,
                n_cols,
            );
            let ens = TreeEnsemble::from_oblivious(n_cols, base, PostTransform::Softmax, 1, trees)
                .unwrap();
            verify_ensemble(
                "oblivious_softmax_classic_k4",
                &ens,
                PostTransform::Softmax,
                k,
                &oracle_full,
                batch_sizes,
            );
        }

        // 1h. ObliviousTree Fused Softmax VectorLeaf (K = 7).
        {
            let k = 7usize;
            let depths: &[usize] = if cfg!(miri) {
                &[0, 4]
            } else {
                &[0, 3, 5, 6, 6, 7]
            };
            let trees: Vec<ObliviousTree> = depths
                .iter()
                .enumerate()
                .map(|(i, &d)| {
                    build_controlled_oblivious_tree(
                        &mut rng,
                        n_cols,
                        d,
                        (i % 3) as u8,
                        (i % 3) as u8,
                        1.2,
                        k,
                    )
                })
                .collect();
            let base = vec![-0.7, -0.4, -0.1, 0.0, 0.2, 0.5, 0.85];
            let (_, oracle_full) = independent_oblivious_oracle(
                &trees,
                &base,
                PostTransform::Softmax,
                &rm_full,
                max_b,
                n_cols,
            );
            let ens =
                TreeEnsemble::from_oblivious(n_cols, base, PostTransform::Softmax, k as u32, trees)
                    .unwrap();
            verify_ensemble(
                "oblivious_softmax_fused_k7",
                &ens,
                PostTransform::Softmax,
                k,
                &oracle_full,
                batch_sizes,
            );
        }

        // --------------------------------------------------------------------
        // Part 2: Explicit Extreme Logits (`-1000.0`, `0.0`, `+1000.0`, `1e-50`, `1e13`)
        // across Sigmoid, Exp, Softmax (classic K = 4 & VectorLeaf K = 7) for both
        // FlatTree (d <= 6 + d > 6) and ObliviousTree (including fused Softmax K = 7).
        // --------------------------------------------------------------------
        let extreme_sizes: &[usize] = if cfg!(miri) { &[33] } else { batch_sizes };
        let required_extreme_logits = [-1000.0_f64, 0.0, 1000.0, 1e-50, 1e13];
        let assert_contains_extreme_logits = |raw: &[f64], ctx: &str| {
            for &target in &required_extreme_logits {
                assert!(
                    raw.iter().any(|&v| v.to_bits() == target.to_bits()),
                    "{ctx}: raw margins did not hit required extreme logit {target:?}"
                );
            }
        };

        let extreme_k1_leaves = [-1000.0_f64, 0.0, 1000.0, 1e-50, 1e13, -1e13, -0.0, 2.25];
        // Depth-8 zero-leaf FlatTree so every extreme-logit FlatTree ensemble exercises BOTH
        // d <= 6 (d = 3) and d > 6 (d = 8) compiled-plan paths without perturbing exact logits.
        let deep_zero_k1 = zero_flat_tree_leaves(
            &build_controlled_flat_tree(&mut rng, n_cols, 31, 8, 2, 2, 1.0, 1),
            n_cols,
            1,
        );
        let deep_zero_k7 = zero_flat_tree_leaves(
            &build_controlled_flat_tree(&mut rng, n_cols, 31, 8, 2, 2, 1.0, 7),
            n_cols,
            7,
        );

        // 2a. Extreme FlatTree Sigmoid & Exp (K = 1).
        for &(label, transform) in &[
            ("extreme_flat_sigmoid_k1", PostTransform::Sigmoid),
            ("extreme_flat_exp_k1", PostTransform::Exp),
        ] {
            let trees = vec![
                build_feature0_extreme_flat_tree(n_cols, 1, &extreme_k1_leaves),
                deep_zero_k1.clone(),
            ];
            let base = vec![0.0];
            let (raw_full, oracle_full) =
                independent_flat_oracle(&trees, &base, transform, &rm_full, max_b, n_cols);
            assert_contains_extreme_logits(&raw_full, label);
            let ens = TreeEnsemble::try_new(n_cols, base, transform, trees).unwrap();
            verify_ensemble(label, &ens, transform, 1, &oracle_full, extreme_sizes);
        }

        // 2b. Extreme ObliviousTree Sigmoid & Exp (K = 1).
        // Split across 3 distinct features (0, 4, 5) with mixed default_left/strict_lt so all 8
        // leaves are reachable and every extreme logit {-1000.0, 0.0, +1000.0, 1e-50, 1e13} is hit.
        let build_3feat_extreme_obl = |vector_dim: usize, leaf_values: &[f64]| -> ObliviousTree {
            let splits = [
                ObliviousSplit::numerical_with_flags(0, 0.0, true, false, false),
                ObliviousSplit::numerical_with_flags(4, 0.0, false, true, false),
                ObliviousSplit::numerical_with_flags(5, 0.0, true, true, false),
            ];
            ObliviousTree::try_new(
                n_cols,
                &splits,
                leaf_values,
                vector_dim as u32,
                Vec::new(),
                None,
                None,
            )
            .unwrap()
        };
        for &(label, transform) in &[
            ("extreme_oblivious_sigmoid_k1", PostTransform::Sigmoid),
            ("extreme_oblivious_exp_k1", PostTransform::Exp),
        ] {
            let trees = vec![
                build_3feat_extreme_obl(1, &extreme_k1_leaves),
                build_controlled_oblivious_tree(&mut rng, n_cols, 4, 2, 2, 0.0, 1),
            ];
            let base = vec![0.0];
            let (raw_full, oracle_full) =
                independent_oblivious_oracle(&trees, &base, transform, &rm_full, max_b, n_cols);
            assert_contains_extreme_logits(&raw_full, label);
            let ens = TreeEnsemble::from_oblivious(n_cols, base, transform, 1, trees).unwrap();
            verify_ensemble(label, &ens, transform, 1, &oracle_full, extreme_sizes);
        }

        // 2c. Extreme Softmax classic multi-output (K = 4): FlatTree (d <= 6 + d > 6) & ObliviousTree.
        let extreme_k4_ch0 = [-1000.0, 1e13, 0.0, -1000.0, 1000.0, 1e-50, -2.5, 0.0];
        let extreme_k4_ch1 = [
            0.0,
            1e13 - 1.5,
            -0.0,
            -1000.0,
            1000.0,
            -1000.0,
            -0.5,
            1000.0,
        ];
        let extreme_k4_ch2 = [1000.0, -1000.0, 1e-50, -1000.0, 1000.0, 0.0, 0.75, 1e13];
        let extreme_k4_ch3 = [1e-50, 0.0, -1e-50, -1000.0, 1000.0, 1e13, 2.0, -1000.0];
        {
            let trees = vec![
                build_feature0_extreme_flat_tree(n_cols, 1, &extreme_k4_ch0),
                build_feature0_extreme_flat_tree(n_cols, 1, &extreme_k4_ch1),
                build_feature0_extreme_flat_tree(n_cols, 1, &extreme_k4_ch2),
                build_feature0_extreme_flat_tree(n_cols, 1, &extreme_k4_ch3),
                deep_zero_k1.clone(),
                deep_zero_k1.clone(),
                deep_zero_k1.clone(),
                deep_zero_k1.clone(),
            ];
            let base = vec![0.0; 4];
            let (raw_full, oracle_full) = independent_flat_oracle(
                &trees,
                &base,
                PostTransform::Softmax,
                &rm_full,
                max_b,
                n_cols,
            );
            assert_contains_extreme_logits(&raw_full, "extreme_flat_softmax_classic_k4");
            let ens = TreeEnsemble::try_new(n_cols, base, PostTransform::Softmax, trees).unwrap();
            verify_ensemble(
                "extreme_flat_softmax_classic_k4",
                &ens,
                PostTransform::Softmax,
                4,
                &oracle_full,
                extreme_sizes,
            );
        }
        {
            let trees = vec![
                build_3feat_extreme_obl(1, &extreme_k4_ch0),
                build_3feat_extreme_obl(1, &extreme_k4_ch1),
                build_3feat_extreme_obl(1, &extreme_k4_ch2),
                build_3feat_extreme_obl(1, &extreme_k4_ch3),
            ];
            let base = vec![0.0; 4];
            let (raw_full, oracle_full) = independent_oblivious_oracle(
                &trees,
                &base,
                PostTransform::Softmax,
                &rm_full,
                max_b,
                n_cols,
            );
            assert_contains_extreme_logits(&raw_full, "extreme_oblivious_softmax_classic_k4");
            let ens = TreeEnsemble::from_oblivious(n_cols, base, PostTransform::Softmax, 1, trees)
                .unwrap();
            verify_ensemble(
                "extreme_oblivious_softmax_classic_k4",
                &ens,
                PostTransform::Softmax,
                4,
                &oracle_full,
                extreme_sizes,
            );
        }

        // 2d. Extreme Softmax VectorLeaf (K = 7): FlatTree (d <= 6 + d > 6) & Fused ObliviousTree.
        let extreme_k7_leaves: Vec<f64> = [
            [-1000.0, 0.0, 1000.0, 1e-50, 1e13, -1e13, -0.0],
            [1e13, 1e13 - 1.0, 1e13 - 2.5, -1000.0, 0.0, 1e-50, 1000.0],
            [
                -1000.0, -1000.0, -1000.0, -1000.0, -1000.0, -1000.0, -1000.0,
            ],
            [1000.0, 1000.0, 1000.0, 1000.0, 1000.0, 1000.0, 1000.0],
            [0.0, -0.0, 1e-50, -1e-50, 0.0, 1e-50, -0.0],
            [-3.0, -1.5, -0.25, 0.0, 0.5, 1.25, 2.75],
            [1e13, 1e13, 1e13, 1e13, 1e13, 1e13, 1e13],
            [-500.0, -100.0, -10.0, 0.0, 10.0, 100.0, 500.0],
        ]
        .into_iter()
        .flatten()
        .collect();
        {
            let trees = vec![
                build_feature0_extreme_flat_tree(n_cols, 7, &extreme_k7_leaves),
                deep_zero_k7,
            ];
            let base = vec![0.0; 7];
            let (raw_full, oracle_full) = independent_flat_oracle(
                &trees,
                &base,
                PostTransform::Softmax,
                &rm_full,
                max_b,
                n_cols,
            );
            assert_contains_extreme_logits(&raw_full, "extreme_flat_softmax_vector_k7");
            let ens = TreeEnsemble::try_new(n_cols, base, PostTransform::Softmax, trees).unwrap();
            verify_ensemble(
                "extreme_flat_softmax_vector_k7",
                &ens,
                PostTransform::Softmax,
                7,
                &oracle_full,
                extreme_sizes,
            );
        }
        {
            let trees = vec![
                build_3feat_extreme_obl(7, &extreme_k7_leaves),
                build_controlled_oblivious_tree(&mut rng, n_cols, 4, 2, 2, 0.0, 7),
            ];
            let base = vec![0.0; 7];
            let (raw_full, oracle_full) = independent_oblivious_oracle(
                &trees,
                &base,
                PostTransform::Softmax,
                &rm_full,
                max_b,
                n_cols,
            );
            assert_contains_extreme_logits(&raw_full, "extreme_oblivious_softmax_fused_k7");
            let ens = TreeEnsemble::from_oblivious(n_cols, base, PostTransform::Softmax, 7, trees)
                .unwrap();
            verify_ensemble(
                "extreme_oblivious_softmax_fused_k7",
                &ens,
                PostTransform::Softmax,
                7,
                &oracle_full,
                extreme_sizes,
            );
        }

        // --------------------------------------------------------------------
        // Part 3: Explicit `±inf` Error Rejection Parity Across Modes, Layouts,
        // and Thread Counts (`Seq == 1T == 4T`, `Scalar == Avx2 == Avx512`).
        // --------------------------------------------------------------------
        let inf_flat_ens = TreeEnsemble::try_new(
            n_cols,
            vec![0.0],
            PostTransform::Sigmoid,
            vec![
                build_feature0_extreme_flat_tree(n_cols, 1, &extreme_k1_leaves),
                deep_zero_k1,
            ],
        )
        .unwrap();
        let inf_obl_ens = TreeEnsemble::from_oblivious(
            n_cols,
            vec![0.0; 7],
            PostTransform::Softmax,
            7,
            vec![build_feature0_extreme_oblivious_tree(
                n_cols,
                7,
                &extreme_k7_leaves,
            )],
        )
        .unwrap();

        struct InfCase {
            name: &'static str,
            first: (usize, usize, f32),
            second: (usize, usize, f32),
        }
        let b_inf = max_b;
        let inf_cases = [
            InfCase {
                name: "pos_inf_first",
                first: (7, 4, f32::INFINITY),
                second: (29, 9, f32::NEG_INFINITY),
            },
            InfCase {
                name: "neg_inf_first",
                first: (3, 2, f32::NEG_INFINITY),
                second: (21, 11, f32::INFINITY),
            },
        ];
        for case in &inf_cases {
            let case_name = case.name;
            let (r0, c0, v0) = case.first;
            let (r1, c1, v1) = case.second;
            let mut rm_bad = rm_full[..b_inf * n_cols].to_vec();
            rm_bad[r0 * n_cols + c0] = v0;
            rm_bad[r1 * n_cols + c1] = v1;

            let v_rm = RowMajorView::try_new(&rm_bad, b_inf, n_cols).unwrap();
            let (cm_s, stride) = rm_to_cm_strided_with_inf_padding(&rm_bad, b_inf, n_cols);
            let v_cm_s = ColMajorView::try_new_strided(&cm_s, b_inf, n_cols, stride).unwrap();
            let (indptr, indices, vals_f32, vals_f64) =
                rm_to_csr_f32_and_f64(&rm_bad, b_inf, n_cols);
            let v_csr_f32 = CsrView::try_new(b_inf, n_cols, &indptr, &indices, &vals_f32).unwrap();
            let v_csr_f64 = CsrView::try_new(b_inf, n_cols, &indptr, &indices, &vals_f64).unwrap();

            let layouts = [
                ("rm_f32", RowBlockView::from(v_rm)),
                ("cm_strided_f32", RowBlockView::from(v_cm_s)),
                ("csr_f32", RowBlockView::from(v_csr_f32)),
                ("csr_f64", RowBlockView::from(v_csr_f64)),
            ];
            let expected_index = r0 * n_cols + c0;
            let expected_val_bits = f64::from(v0).to_bits();

            for (ens_name, ens, k) in [
                ("flat_sigmoid", &inf_flat_ens, 1usize),
                ("oblivious_softmax_k7", &inf_obl_ens, 7usize),
            ] {
                for &mode in &modes {
                    with_forced_simd_mode(mode, || {
                        for &(layout, block) in &layouts {
                            let mut out = vec![0.0_f64; b_inf * k];
                            let mut checks: Vec<(&str, crate::error::Result<()>)> =
                                vec![("seq", ens.predict_block_seq_into(block, false, &mut out))];
                            if !cfg!(miri) || layout == "rm_f32" || layout == "csr_f32" {
                                checks.push((
                                    "1T",
                                    ens.predict_block_into(block, false, &mut out, &pool_1t),
                                ));
                                checks.push((
                                    "4T",
                                    ens.predict_block_into(block, false, &mut out, &pool_4t),
                                ));
                            }

                            for (exec, res) in checks {
                                match res {
                                    Err(ArborError::InvalidFloat { index, value, .. }) => {
                                        assert_eq!(
                                            index, expected_index,
                                            "{case_name} {ens_name} {layout} {mode:?} {exec}: wrong earliest inf index"
                                        );
                                        assert_eq!(
                                            value.to_bits(),
                                            expected_val_bits,
                                            "{case_name} {ens_name} {layout} {mode:?} {exec}: wrong inf sign/bits"
                                        );
                                    }
                                    other => panic!(
                                        "{case_name} {ens_name} {layout} {mode:?} {exec}: expected Err(ArborError::InvalidFloat), got {other:?}"
                                    ),
                                }
                            }
                        }
                    });
                }
            }
        }
    }

    #[test]
    fn avx512_f32_transpose_zero_ulp_bit_oracle() {
        if !is_avx512_available() {
            return;
        }
        let rows_list: &[usize] = if cfg!(miri) {
            &[1, 7, 8, 9, 15, 16, 17, 32]
        } else {
            &[1, 7, 8, 9, 15, 16, 17, 31, 32, 48, 63, 64, 65]
        };
        let cols_list: &[usize] = if cfg!(miri) {
            &[1, 3, 7, 8, 9, 15, 16, 17, 32]
        } else {
            &[1, 2, 3, 4, 7, 8, 9, 15, 16, 17, 24, 31, 32, 33, 48, 63, 64]
        };
        let adversarial_bits: [u32; 8] = [
            0x0000_0000, // +0.0
            0x8000_0000, // -0.0
            0x0000_0001, // smallest positive subnormal
            0x8000_0001, // smallest negative subnormal
            0x7FC0_0123, // qNaN payload A
            0xFFC0_7654, // -qNaN payload B
            0x7F80_0001, // sNaN payload C
            0x3F80_0000, // 1.0
        ];
        const SENTINEL_BITS: u32 = 0xDEAC_BEEF;

        for &n_rows in rows_list {
            for &n_cols in cols_list {
                let src_stride = n_cols + usize::from(n_cols % 8 == 0);
                let mut src_rm = vec![f32::from_bits(SENTINEL_BITS); n_rows * src_stride];
                for r in 0..n_rows {
                    for c in 0..n_cols {
                        let idx = r * n_cols + c;
                        let bits = if idx % 11 == 0 {
                            adversarial_bits[(idx / 11) % adversarial_bits.len()]
                        } else {
                            ((r as f32) * 0.25 - (c as f32) * 1.125).to_bits()
                        };
                        src_rm[r * src_stride + c] = f32::from_bits(bits);
                    }
                }

                // 1. RM (strided) -> CM (contiguous) bit-exact check.
                let mut dst_cm = vec![f32::from_bits(SENTINEL_BITS); n_rows * n_cols];
                transpose_rm_to_cm_f32_avx512_strided(
                    &src_rm,
                    n_rows,
                    n_cols,
                    src_stride,
                    &mut dst_cm,
                );
                for r in 0..n_rows {
                    for c in 0..n_cols {
                        assert_eq!(
                            dst_cm[c * n_rows + r].to_bits(),
                            src_rm[r * src_stride + c].to_bits(),
                            "RM->CM bit mismatch at ({r},{c}) for shape ({n_rows},{n_cols}) stride={src_stride}"
                        );
                    }
                }

                // 2. CM (strided view with offset row_start) -> RM (strided with sentinel padding) bit-exact check.
                let row_pad_before = 3usize;
                let total_cm_rows = row_pad_before + n_rows + 2;
                let col_stride = total_cm_rows + 5;
                let mut cm_backing = vec![f32::from_bits(SENTINEL_BITS); n_cols * col_stride];
                for c in 0..n_cols {
                    for r in 0..n_rows {
                        cm_backing[c * col_stride + row_pad_before + r] = dst_cm[c * n_rows + r];
                    }
                }
                let cm_view =
                    ColMajorView::try_new_strided(&cm_backing, total_cm_rows, n_cols, col_stride)
                        .unwrap();
                let dst_stride = n_cols + 3;
                let mut dst_rm = vec![f32::from_bits(SENTINEL_BITS); n_rows * dst_stride];
                transpose_cm_to_rm_strided_f32_avx512(
                    cm_view,
                    row_pad_before,
                    n_rows,
                    dst_stride,
                    &mut dst_rm,
                )
                .unwrap();
                for r in 0..n_rows {
                    for c in 0..n_cols {
                        assert_eq!(
                            dst_rm[r * dst_stride + c].to_bits(),
                            src_rm[r * src_stride + c].to_bits(),
                            "CM->RM bit mismatch at ({r},{c}) for shape ({n_rows},{n_cols})"
                        );
                    }
                    for pad_c in n_cols..dst_stride {
                        assert_eq!(
                            dst_rm[r * dst_stride + pad_c].to_bits(),
                            SENTINEL_BITS,
                            "CM->RM overwrote padding column {pad_c} at row {r}"
                        );
                    }
                }
            }
        }
    }
}
