//! Runtime-dispatched `x86_64` AVX2 (8-wide LUT-compress) and AVX-512 (16-wide STLF-clean
//! `vpcompressd`) sample partitioning kernels.
//!
//! All `unsafe` code in `partition/` is strictly confined to this file. Every unsafe block
//! performs at most one unsafe operation and carries a local `// SAFETY:` proof. Before any
//! unchecked load from `bins`, all row indices in the current vector are bounds-checked
//! locally via unsigned SIMD comparison (`idx < bins.len()`). Zero masked memory stores
//! (`_mm512_mask_storeu_*` / `_mm512_mask_compressstoreu_epi32`) are emitted anywhere.

#![deny(unsafe_code)]

use core::arch::x86_64::{
    __m128i, __m256i, __m512i, __mmask16, _mm_and_si128, _mm_andnot_si128, _mm_blendv_epi8,
    _mm_cmpeq_epi8, _mm_cmpeq_epi16, _mm_cvtsi64_si128, _mm_loadu_si128, _mm_min_epu8,
    _mm_min_epu16, _mm_movemask_epi8, _mm_or_si128, _mm_packs_epi16, _mm_set_epi64x, _mm_set1_epi8,
    _mm_set1_epi16, _mm_setr_epi8, _mm_setzero_si128, _mm_shuffle_epi8, _mm_srli_epi16,
    _mm_storeu_si128, _mm256_castsi256_si128, _mm256_cmpgt_epi32, _mm256_cvtepu8_epi32,
    _mm256_extracti128_si256, _mm256_loadu_si256, _mm256_movemask_epi8,
    _mm256_permutevar8x32_epi32, _mm256_set_epi64x, _mm256_set1_epi16, _mm256_set1_epi32,
    _mm256_storeu_si256, _mm256_sub_epi16, _mm256_xor_si256, _mm512_castsi512_si256,
    _mm512_extracti64x4_epi64, _mm512_loadu_epi32, _mm512_set1_epi32, _mm512_storeu_epi32,
};
#[cfg(not(miri))]
use core::arch::x86_64::{
    _mm_cmpeq_epi8_mask, _mm_cmple_epu8_mask, _mm_test_epi8_mask, _mm256_cmpeq_epi16_mask,
    _mm256_cmple_epu16_mask, _mm256_mask_add_epi16, _mm256_mask_blend_epi16,
    _mm512_cmplt_epu32_mask, _mm512_maskz_compress_epi32,
};
#[cfg(miri)]
use core::arch::x86_64::{_mm256_castsi256_ps, _mm256_movemask_ps};

use crate::error::{ArborError, Result};
use crate::parallel::CacheLineAligned;
use crate::partition::{
    BundledSubFeatureWindow, PartitionEvalError, ScatterCursor, SplitDecision, SplitKind,
    is_partition_avx512_available, oob_index_error,
};

/// Missing-bin adjustment mode for numerical `DenseU8` AVX2 comparisons.
const MISSING_NONE: u8 = 0;
const MISSING_FORCE_LEFT: u8 = 1;
const MISSING_FORCE_RIGHT: u8 = 2;

/// Builds the compile-time 256-entry order-preserving 8-lane compression LUT.
///
/// For each 8-bit `mask` (`0..256`), `table[mask][0..mask.count_ones()]` holds the ascending
/// lane indices `0..8` whose corresponding bit in `mask` is `1`.
const fn build_compress_lut() -> [[u8; 8]; 256] {
    let mut table = [[0u8; 8]; 256];
    let mut mask = 0usize;
    while mask < 256 {
        let mut dst = 0usize;
        let mut lane = 0u8;
        while lane < 8 {
            if ((mask >> lane) & 1) != 0 {
                table[mask][dst] = lane;
                dst += 1;
            }
            lane += 1;
        }
        mask += 1;
    }
    table
}

/// 64-byte cache-line aligned, 2 KiB L1d-resident permutation LUT mapping every 8-bit
/// `left_mask` (`0..256`) to ascending lane indices for `_mm256_permutevar8x32_epi32`.
///
/// Right-child permutation indices for `left_mask` are simply `COMPRESS_LUT.value[left_mask ^ 0xFF]`.
static COMPRESS_LUT: CacheLineAligned<[[u8; 8]; 256]> = CacheLineAligned::new(build_compress_lut());

const _: () = {
    assert!(core::mem::align_of::<CacheLineAligned<[[u8; 8]; 256]>>() == 64);
    assert!(core::mem::size_of::<CacheLineAligned<[[u8; 8]; 256]>>() == 2048);
};

/// Classifies whether numerical `bin <= threshold` needs an explicit missing-bin override.
#[inline]
const fn classify_numerical_missing(
    threshold: u8,
    missing_bin: Option<u16>,
    default_left: bool,
) -> (u8, u8) {
    let Some(mb) = missing_bin else {
        return (MISSING_NONE, 0);
    };
    if mb >= 256 {
        return (MISSING_NONE, 0);
    }
    let mb_u8 = mb as u8;
    let natural_left = mb_u8 <= threshold;
    if natural_left == default_left {
        (MISSING_NONE, 0)
    } else if default_left {
        (MISSING_FORCE_LEFT, mb_u8)
    } else {
        (MISSING_FORCE_RIGHT, mb_u8)
    }
}

/// Hoisted 2-register (`vpshufb` + `pblendvb`) 256-bit LUT evaluator for 8 packed `u8` bins.
///
/// Hoists `lut: &[u64; 4]` (32 bytes = 256 bits) once per partition/block call into two XMM
/// registers (`lut_lo` covering bins `0..128` and `lut_hi` covering bins `128..256`), evaluating
/// all 8 bins in 9 register-only SIMD ops with zero memory loads, zero branches, and exact bit
/// identity to `(lut[(b >> 6) as usize] >> (b & 63)) & 1`.
#[derive(Clone, Copy)]
struct U8BitsetLutAvx2 {
    lut_lo: __m128i,
    lut_hi: __m128i,
    bit_mask_lut: __m128i,
    mask_0f: __m128i,
    mask_07: __m128i,
    zero: __m128i,
}

impl U8BitsetLutAvx2 {
    /// Hoists a 256-bit `[u64; 4]` split LUT into XMM registers before the row loop.
    #[inline]
    #[target_feature(enable = "avx2")]
    fn from_u64x4(lut: &[u64; 4]) -> Self {
        Self {
            lut_lo: _mm_set_epi64x(lut[1] as i64, lut[0] as i64),
            lut_hi: _mm_set_epi64x(lut[3] as i64, lut[2] as i64),
            bit_mask_lut: _mm_setr_epi8(1, 2, 4, 8, 16, 32, 64, -128, 1, 2, 4, 8, 16, 32, 64, -128),
            mask_0f: _mm_set1_epi8(0x0F),
            mask_07: _mm_set1_epi8(0x07),
            zero: _mm_setzero_si128(),
        }
    }

    /// Evaluates an 8-bit `left_mask` (`0..256`) for the 8 `u8` bins in the low 64 bits of `v_bins`.
    #[inline]
    #[target_feature(enable = "avx2")]
    fn eval_8_bins(&self, v_bins: __m128i) -> usize {
        // `(b >> 3) & 0x0F` selects byte `0..15` inside `lut_lo` (b < 128) or `lut_hi` (b >= 128).
        // Masking with `0x0F` discards any cross-byte bits shifted down by `_mm_srli_epi16` and
        // guarantees bit 7 is 0 so `_mm_shuffle_epi8` never zeroes a lane.
        let byte_idx = _mm_and_si128(_mm_srli_epi16(v_bins, 3), self.mask_0f);
        let selected_lo = _mm_shuffle_epi8(self.lut_lo, byte_idx);
        let selected_hi = _mm_shuffle_epi8(self.lut_hi, byte_idx);
        // Bit 7 of `b` is 1 iff `b >= 128`, selecting `selected_hi` for bins `128..=255`.
        let lut_bytes = _mm_blendv_epi8(selected_lo, selected_hi, v_bins);
        let bit_idx = _mm_and_si128(v_bins, self.mask_07);
        let bit_masks = _mm_shuffle_epi8(self.bit_mask_lut, bit_idx);
        let is_zero = _mm_cmpeq_epi8(_mm_and_si128(lut_bytes, bit_masks), self.zero);
        ((!_mm_movemask_epi8(is_zero)) as usize) & 0xFF
    }

    /// Evaluates a 16-bit `left_mask` (`__mmask16`) for all 16 `u8` bins in `v_bins` in 7 XMM ops.
    #[inline]
    #[target_feature(enable = "avx512f,avx512dq,avx512vl,avx512bw")]
    fn eval_16_bins_avx512(&self, v_bins: __m128i) -> __mmask16 {
        let byte_idx = _mm_and_si128(_mm_srli_epi16(v_bins, 3), self.mask_0f);
        let selected_lo = _mm_shuffle_epi8(self.lut_lo, byte_idx);
        let selected_hi = _mm_shuffle_epi8(self.lut_hi, byte_idx);
        let lut_bytes = _mm_blendv_epi8(selected_lo, selected_hi, v_bins);
        let bit_idx = _mm_and_si128(v_bins, self.mask_07);
        let bit_masks = _mm_shuffle_epi8(self.bit_mask_lut, bit_idx);
        test_epi8_mask_128(lut_bytes, bit_masks)
    }
}

/// Loads 8 `u32` sample indices from an exact 8-element array into a 256-bit AVX2 register.
#[inline]
#[target_feature(enable = "avx2")]
#[allow(unsafe_code)]
fn load_u32x8(src: &[u32; 8]) -> __m256i {
    // SAFETY: `src` is a valid shared reference to 8 initialized `u32` values (32 bytes);
    // `_mm256_loadu_si256` imposes no alignment requirement.
    unsafe { _mm256_loadu_si256(src.as_ptr().cast::<__m256i>()) }
}

/// Stores 8 `u32` sample indices from a 256-bit AVX2 register into an exact 8-element array.
#[inline]
#[target_feature(enable = "avx2")]
#[allow(unsafe_code)]
fn store_u32x8(dst: &mut [u32; 8], v: __m256i) {
    // SAFETY: `dst` is an exclusive mutable reference to 8 `u32` slots (32 writable bytes);
    // `_mm256_storeu_si256` imposes no alignment requirement.
    unsafe { _mm256_storeu_si256(dst.as_mut_ptr().cast::<__m256i>(), v) };
}

/// Loads 8 `u16` bins from an exact 8-element array into a 128-bit SSE/AVX2 register.
#[inline]
#[target_feature(enable = "avx2")]
#[allow(unsafe_code)]
fn load_u16x8(src: &[u16; 8]) -> __m128i {
    // SAFETY: `src` is a valid shared reference to 8 initialized `u16` values (16 bytes with full
    // 16B provenance); `_mm_loadu_si128` imposes no alignment requirement.
    unsafe { _mm_loadu_si128(src.as_ptr().cast::<__m128i>()) }
}

/// Locates the first out-of-bounds lane in `lanes` to construct a [`PartitionEvalError::OobIndex`].
#[cold]
#[inline(never)]
fn find_first_oob_eval(lanes: [u32; 8], limit: usize) -> PartitionEvalError {
    for rid in lanes {
        if (rid as usize) >= limit {
            return PartitionEvalError::OobIndex(rid);
        }
    }
    PartitionEvalError::OobIndex(lanes[0])
}

/// Locates the first invalid `u8` bin in `bytes` (`>= limit_bins`).
#[cold]
#[inline(never)]
fn find_first_invalid_u8(bytes: [u8; 8], limit_bins: u16) -> PartitionEvalError {
    for b in bytes {
        if u16::from(b) >= limit_bins {
            return PartitionEvalError::InvalidBin {
                bin: u16::from(b),
                limit: limit_bins,
            };
        }
    }
    PartitionEvalError::InvalidBin {
        bin: u16::from(bytes[0]),
        limit: limit_bins,
    }
}

/// Locates the first invalid `u16` bin in `bins8` (`>= limit_bins`).
#[cold]
#[inline(never)]
fn find_first_invalid_u16(bins8: [u16; 8], limit_bins: u16) -> PartitionEvalError {
    for b in bins8 {
        if b >= limit_bins {
            return PartitionEvalError::InvalidBin {
                bin: b,
                limit: limit_bins,
            };
        }
    }
    PartitionEvalError::InvalidBin {
        bin: bins8[0],
        limit: limit_bins,
    }
}

/// Loads 8 `u32` indices into an AVX2 register and proves `lanes[k] < limit` across all 8 lanes.
#[inline]
#[target_feature(enable = "avx2")]
fn checked_load_8_indices_avx2(
    lanes: [u32; 8],
    limit: usize,
) -> core::result::Result<__m256i, PartitionEvalError> {
    let Ok(limit_u32) = u32::try_from(limit) else {
        return Ok(load_u32x8(&lanes));
    };
    let v_sign = _mm256_set1_epi32(i32::MIN);
    let v_limit_biased = _mm256_set1_epi32((limit_u32 ^ 0x8000_0000) as i32);
    let v_idx = load_u32x8(&lanes);
    let v_idx_biased = _mm256_xor_si256(v_idx, v_sign);
    let v_in_bounds = _mm256_cmpgt_epi32(v_limit_biased, v_idx_biased);
    if _mm256_movemask_epi8(v_in_bounds) != -1i32 {
        return Err(find_first_oob_eval(lanes, limit));
    }
    Ok(v_idx)
}

/// Locates the first out-of-bounds lane in `lanes` to construct a structured [`ArborError`].
#[cold]
#[inline(never)]
fn find_first_oob_error(lanes: [u32; 8], bins_len: usize) -> ArborError {
    for rid in lanes {
        if (rid as usize) >= bins_len {
            return oob_index_error(rid, bins_len);
        }
    }
    oob_index_error(lanes[0], bins_len)
}

/// Loads 8 `u32` indices into an AVX2 register, locally validates unsigned `lanes[k] < bins.len()`
/// across all 8 lanes via AVX2 sign-biased comparison, and gathers the corresponding 8 bin bytes.
///
/// Self-contained safe abstraction: it is impossible to reach `bins.get_unchecked` without the
/// preceding vectorized bounds proof succeeding for all 8 lanes.
#[inline]
#[target_feature(enable = "avx2")]
#[allow(unsafe_code)]
fn checked_load_and_gather_8_bins_avx2(bins: &[u8], lanes: [u32; 8]) -> Result<(__m256i, [u8; 8])> {
    let Ok(limit_u32) = u32::try_from(bins.len()) else {
        return Err(ArborError::InvalidData {
            context: "DataPartition",
            reason: format!("bins length {} exceeds u32::MAX", bins.len()),
        });
    };

    let v_sign = _mm256_set1_epi32(i32::MIN);
    let v_limit_biased = _mm256_set1_epi32((limit_u32 ^ 0x8000_0000) as i32);
    let v_idx = load_u32x8(&lanes);
    let v_idx_biased = _mm256_xor_si256(v_idx, v_sign);
    let v_in_bounds = _mm256_cmpgt_epi32(v_limit_biased, v_idx_biased);
    if _mm256_movemask_epi8(v_in_bounds) != -1i32 {
        return Err(find_first_oob_error(lanes, bins.len()));
    }

    let mut out = [0u8; 8];
    let mut k = 0usize;
    while k < 8 {
        let idx = lanes[k] as usize;
        // SAFETY: `v_idx` was loaded directly from `lanes`, and `_mm256_cmpgt_epi32` with
        // sign-bit biasing plus `_mm256_movemask_epi8(v_in_bounds) == -1` just proved
        // `lanes[k] < limit_u32 == bins.len() as u32` for every `k in 0..8`.
        let byte = unsafe { *bins.get_unchecked(idx) };
        out[k] = byte;
        k += 1;
    }

    Ok((v_idx, out))
}

/// Computes an 8-bit `left_mask` (`0..256`) for 8 packed `u8` bins using unsigned SSE2/AVX2 ops.
#[inline]
#[target_feature(enable = "avx2")]
fn numerical_8_mask<const MISSING_MODE: u8>(
    bytes: [u8; 8],
    v_th: __m128i,
    v_miss: __m128i,
) -> usize {
    let packed = i64::from_le_bytes(bytes);
    let v_bins = _mm_cvtsi64_si128(packed);
    let v_le = _mm_cmpeq_epi8(_mm_min_epu8(v_bins, v_th), v_bins);
    let v_mask = match MISSING_MODE {
        MISSING_NONE => v_le,
        MISSING_FORCE_LEFT => _mm_or_si128(v_le, _mm_cmpeq_epi8(v_bins, v_miss)),
        MISSING_FORCE_RIGHT => _mm_andnot_si128(_mm_cmpeq_epi8(v_bins, v_miss), v_le),
        _ => unreachable!(),
    };
    (_mm_movemask_epi8(v_mask) as u32 & 0xFF) as usize
}

/// Compresses 8 `u32` lanes in `v_idx` into `left_dst` (for `left_mask`) and `right_dst`
/// (for `left_mask ^ 0xFF`) in exact ascending lane order using the 2 KiB L1d LUT.
#[inline]
#[target_feature(enable = "avx2")]
fn compress_store_8_avx2(
    v_idx: __m256i,
    left_mask: usize,
    left_dst: &mut [u32; 8],
    right_dst: &mut [u32; 8],
) {
    let left_perm_i64 = i64::from_le_bytes(COMPRESS_LUT.value[left_mask & 0xFF]);
    let perm_l = _mm256_cvtepu8_epi32(_mm_cvtsi64_si128(left_perm_i64));
    let v_left = _mm256_permutevar8x32_epi32(v_idx, perm_l);
    store_u32x8(left_dst, v_left);

    let right_mask = (left_mask ^ 0xFF) & 0xFF;
    let right_perm_i64 = i64::from_le_bytes(COMPRESS_LUT.value[right_mask]);
    let perm_r = _mm256_cvtepu8_epi32(_mm_cvtsi64_si128(right_perm_i64));
    let v_right = _mm256_permutevar8x32_epi32(v_idx, perm_r);
    store_u32x8(right_dst, v_right);
}

/// Monomorphized numerical single-pass in-place-left / scratch-right AVX2 kernel.
#[target_feature(enable = "avx2")]
fn partition_dense_u8_inplace_left_numerical_avx2<const MISSING_MODE: u8>(
    active: &mut [u32],
    right_scratch: &mut [u32],
    bins: &[u8],
    threshold: u8,
    missing_byte: u8,
    lut: &[u64; 4],
) -> Result<(usize, usize)> {
    let num_rows = bins.len();
    let v_th = _mm_set1_epi8(threshold as i8);
    let v_miss = _mm_set1_epi8(missing_byte as i8);

    let cnt = active.len();
    let mut i = 0usize;
    let mut n_left = 0usize;
    let mut n_right = 0usize;

    while let Some(&lanes) = active[i..].first_chunk::<8>() {
        let (v_idx, bytes) = checked_load_and_gather_8_bins_avx2(bins, lanes)?;
        let left_mask = numerical_8_mask::<MISSING_MODE>(bytes, v_th, v_miss);

        // `n_left <= i` and `n_right = i - n_left <= i`, while `i + 8 <= cnt <= right_scratch.len()`,
        // so both 8-element destination windows exist and `left_dst` never overwrites unread `active[i + 8..]`.
        if let (Some(left_dst), Some(right_dst)) = (
            active[n_left..].first_chunk_mut::<8>(),
            right_scratch[n_right..].first_chunk_mut::<8>(),
        ) {
            compress_store_8_avx2(v_idx, left_mask, left_dst, right_dst);
        } else {
            return Err(ArborError::ShapeMismatch {
                context: "DataPartition::avx2",
                expected: cnt,
                actual: right_scratch.len(),
            });
        }

        let k_left = left_mask.count_ones() as usize;
        n_left += k_left;
        n_right += 8 - k_left;
        i += 8;
    }

    // Exact branchless scalar tail for remaining `0..7` elements.
    while i < cnt {
        let rid = active[i];
        let Some(&b) = bins.get(rid as usize) else {
            return Err(oob_index_error(rid, num_rows));
        };
        let go_left = ((lut[(b >> 6) as usize] >> (b & 63)) & 1) as usize;
        active[n_left] = rid;
        right_scratch[n_right] = rid;
        n_left += go_left;
        n_right += 1 - go_left;
        i += 1;
    }

    Ok((n_left, n_right))
}

/// Categorical bitset single-pass in-place-left / scratch-right AVX2 kernel.
#[target_feature(enable = "avx2")]
fn partition_dense_u8_inplace_left_cat_avx2(
    active: &mut [u32],
    right_scratch: &mut [u32],
    bins: &[u8],
    lut: &[u64; 4],
) -> Result<(usize, usize)> {
    let num_rows = bins.len();
    let v_lut = U8BitsetLutAvx2::from_u64x4(lut);
    let cnt = active.len();
    let mut i = 0usize;
    let mut n_left = 0usize;
    let mut n_right = 0usize;

    while let Some(&lanes) = active[i..].first_chunk::<8>() {
        let (v_idx, bytes) = checked_load_and_gather_8_bins_avx2(bins, lanes)?;
        let v_bins = _mm_cvtsi64_si128(i64::from_le_bytes(bytes));
        let left_mask = v_lut.eval_8_bins(v_bins);

        if let (Some(left_dst), Some(right_dst)) = (
            active[n_left..].first_chunk_mut::<8>(),
            right_scratch[n_right..].first_chunk_mut::<8>(),
        ) {
            compress_store_8_avx2(v_idx, left_mask, left_dst, right_dst);
        } else {
            return Err(ArborError::ShapeMismatch {
                context: "DataPartition::avx2",
                expected: cnt,
                actual: right_scratch.len(),
            });
        }

        let k_left = left_mask.count_ones() as usize;
        n_left += k_left;
        n_right += 8 - k_left;
        i += 8;
    }

    while i < cnt {
        let rid = active[i];
        let Some(&b) = bins.get(rid as usize) else {
            return Err(oob_index_error(rid, num_rows));
        };
        let go_left = ((lut[(b >> 6) as usize] >> (b & 63)) & 1) as usize;
        active[n_left] = rid;
        right_scratch[n_right] = rid;
        n_left += go_left;
        n_right += 1 - go_left;
        i += 1;
    }

    Ok((n_left, n_right))
}

/// Unified AVX2 single-pass dispatcher (inside `#[target_feature(enable = "avx2")]`).
#[target_feature(enable = "avx2")]
fn partition_dense_u8_inplace_left_avx2_inner(
    active: &mut [u32],
    right_scratch: &mut [u32],
    bins: &[u8],
    decision: SplitDecision<'_>,
) -> Result<(usize, usize)> {
    let lut = decision.build_u8_lut();
    match decision.kind {
        SplitKind::Numerical { threshold } => {
            let th_u8 = threshold.min(255) as u8;
            let (mode, mb_u8) =
                classify_numerical_missing(th_u8, decision.missing_bin, decision.default_left);
            match mode {
                MISSING_NONE => partition_dense_u8_inplace_left_numerical_avx2::<MISSING_NONE>(
                    active,
                    right_scratch,
                    bins,
                    th_u8,
                    mb_u8,
                    &lut,
                ),
                MISSING_FORCE_LEFT => partition_dense_u8_inplace_left_numerical_avx2::<
                    MISSING_FORCE_LEFT,
                >(
                    active, right_scratch, bins, th_u8, mb_u8, &lut
                ),
                _ => partition_dense_u8_inplace_left_numerical_avx2::<MISSING_FORCE_RIGHT>(
                    active,
                    right_scratch,
                    bins,
                    th_u8,
                    mb_u8,
                    &lut,
                ),
            }
        }
        SplitKind::CategoricalBitset { .. } => {
            partition_dense_u8_inplace_left_cat_avx2(active, right_scratch, bins, &lut)
        }
    }
}

/// Monomorphized Pass-1 decision bitmap evaluation for numerical `DenseU8` (`<= 512` rows).
#[target_feature(enable = "avx2")]
fn eval_dense_u8_block_numerical_avx2<const MISSING_MODE: u8>(
    indices: &[u32],
    bins: &[u8],
    threshold: u8,
    missing_byte: u8,
    lut: &[u64; 4],
) -> Result<([u64; 8], u16)> {
    let num_rows = bins.len();
    let v_th = _mm_set1_epi8(threshold as i8);
    let v_miss = _mm_set1_epi8(missing_byte as i8);

    let mut words = [0u64; 8];
    let mut left_count = 0u32;

    for (w_idx, chunk) in indices.chunks(64).enumerate() {
        let mut word = 0u64;
        let mut pos = 0usize;
        while let Some(&lanes) = chunk[pos..].first_chunk::<8>() {
            let (_, bytes) = checked_load_and_gather_8_bins_avx2(bins, lanes)?;
            let left_mask = numerical_8_mask::<MISSING_MODE>(bytes, v_th, v_miss);
            word |= (left_mask as u64) << pos;
            pos += 8;
        }
        while pos < chunk.len() {
            let rid = chunk[pos];
            let Some(&b) = bins.get(rid as usize) else {
                return Err(oob_index_error(rid, num_rows));
            };
            let go_left = (lut[(b >> 6) as usize] >> (b & 63)) & 1;
            word |= go_left << pos;
            pos += 1;
        }
        words[w_idx] = word;
        left_count += word.count_ones();
    }

    Ok((words, left_count as u16))
}

/// Pass-1 decision bitmap evaluation for categorical `DenseU8` (`<= 512` rows).
#[target_feature(enable = "avx2")]
fn eval_dense_u8_block_cat_avx2(
    indices: &[u32],
    bins: &[u8],
    lut: &[u64; 4],
) -> Result<([u64; 8], u16)> {
    let num_rows = bins.len();
    let v_lut = U8BitsetLutAvx2::from_u64x4(lut);
    let mut words = [0u64; 8];
    let mut left_count = 0u32;

    for (w_idx, chunk) in indices.chunks(64).enumerate() {
        let mut word = 0u64;
        let mut pos = 0usize;
        while let Some(&lanes) = chunk[pos..].first_chunk::<8>() {
            let (_, bytes) = checked_load_and_gather_8_bins_avx2(bins, lanes)?;
            let v_bins = _mm_cvtsi64_si128(i64::from_le_bytes(bytes));
            let left_mask = v_lut.eval_8_bins(v_bins);
            word |= (left_mask as u64) << pos;
            pos += 8;
        }
        while pos < chunk.len() {
            let rid = chunk[pos];
            let Some(&b) = bins.get(rid as usize) else {
                return Err(oob_index_error(rid, num_rows));
            };
            let go_left = (lut[(b >> 6) as usize] >> (b & 63)) & 1;
            word |= go_left << pos;
            pos += 1;
        }
        words[w_idx] = word;
        left_count += word.count_ones();
    }

    Ok((words, left_count as u16))
}

/// Unified AVX2 Pass-1 block evaluator (inside `#[target_feature(enable = "avx2")]`).
#[target_feature(enable = "avx2")]
fn eval_dense_u8_block_avx2_inner(
    indices: &[u32],
    bins: &[u8],
    decision: SplitDecision<'_>,
    lut: &[u64; 4],
) -> Result<([u64; 8], u16)> {
    match decision.kind {
        SplitKind::Numerical { threshold } => {
            let th_u8 = threshold.min(255) as u8;
            let (mode, mb_u8) =
                classify_numerical_missing(th_u8, decision.missing_bin, decision.default_left);
            match mode {
                MISSING_NONE => eval_dense_u8_block_numerical_avx2::<MISSING_NONE>(
                    indices, bins, th_u8, mb_u8, lut,
                ),
                MISSING_FORCE_LEFT => eval_dense_u8_block_numerical_avx2::<MISSING_FORCE_LEFT>(
                    indices, bins, th_u8, mb_u8, lut,
                ),
                _ => eval_dense_u8_block_numerical_avx2::<MISSING_FORCE_RIGHT>(
                    indices, bins, th_u8, mb_u8, lut,
                ),
            }
        }
        SplitKind::CategoricalBitset { .. } => eval_dense_u8_block_cat_avx2(indices, bins, lut),
    }
}

/// Classifies whether numerical `u16` `bin <= threshold` needs an explicit missing-bin override.
#[inline]
const fn classify_numerical_missing_u16(
    threshold: u16,
    missing_bin: Option<u16>,
    default_left: bool,
) -> (u8, u16) {
    let Some(mb) = missing_bin else {
        return (MISSING_NONE, 0);
    };
    let natural_left = mb <= threshold;
    if natural_left == default_left {
        (MISSING_NONE, 0)
    } else if default_left {
        (MISSING_FORCE_LEFT, mb)
    } else {
        (MISSING_FORCE_RIGHT, mb)
    }
}

/// Builds the 16-byte `vpshufb` shuffle LUT `(lo_i64, hi_i64)` for `DenseU4` (`0xFF` => LEFT).
#[inline]
fn build_u4_shuffle_lut(num_bins: u16, decision: SplitDecision<'_>) -> (i64, i64, u16) {
    let mut table = [0u8; 16];
    let mut bitmask = 0u16;
    let mut b = 0u16;
    while b < num_bins {
        if decision.eval_bin(b) {
            table[b as usize] = 0xFF;
            bitmask |= 1u16 << b;
        }
        b += 1;
    }
    let lo = i64::from_le_bytes([
        table[0], table[1], table[2], table[3], table[4], table[5], table[6], table[7],
    ]);
    let hi = i64::from_le_bytes([
        table[8], table[9], table[10], table[11], table[12], table[13], table[14], table[15],
    ]);
    (lo, hi, bitmask)
}

/// Computes an 8-bit `left_mask` (`0..256`) for 8 validated `u16` bins using unsigned SSE4.1/AVX2.
#[inline]
#[target_feature(enable = "avx2")]
fn numerical_8_mask_u16<const MISSING_MODE: u8>(
    vb: __m128i,
    v_th: __m128i,
    v_miss: __m128i,
) -> usize {
    let v_le = _mm_cmpeq_epi16(_mm_min_epu16(vb, v_th), vb);
    let v_res = match MISSING_MODE {
        MISSING_NONE => v_le,
        MISSING_FORCE_LEFT => _mm_or_si128(v_le, _mm_cmpeq_epi16(vb, v_miss)),
        MISSING_FORCE_RIGHT => _mm_andnot_si128(_mm_cmpeq_epi16(vb, v_miss), v_le),
        _ => unreachable!(),
    };
    let v_packed = _mm_packs_epi16(v_res, _mm_setzero_si128());
    (_mm_movemask_epi8(v_packed) as u32 & 0xFF) as usize
}

/// Single-pass in-place-left / scratch-right AVX2 `vpshufb` partition kernel for `DenseU4`.
#[target_feature(enable = "avx2")]
fn partition_dense_u4_inplace_left_avx2_inner(
    active: &mut [u32],
    right_scratch: &mut [u32],
    num_rows: usize,
    packed_bins: &[u8],
    num_bins: u16,
    decision: SplitDecision<'_>,
) -> Result<(usize, usize)> {
    let (lut_lo, lut_hi, lut16) = build_u4_shuffle_lut(num_bins, decision);
    let v_shuf_lut = _mm_set_epi64x(lut_hi, lut_lo);
    let v_max_valid = _mm_set1_epi8((num_bins - 1) as i8);
    let check_bins = num_bins < 16;

    let cnt = active.len();
    let mut i = 0usize;
    let mut n_left = 0usize;
    let mut n_right = 0usize;

    while let Some(&lanes) = active[i..].first_chunk::<8>() {
        let v_idx = checked_load_8_indices_avx2(lanes, num_rows)
            .map_err(|e| e.into_arbor_error(num_rows))?;
        let mut nibbles = [0u8; 8];
        for k in 0..8 {
            let r = lanes[k] as usize;
            nibbles[k] = (packed_bins[r >> 1] >> ((r & 1) << 2)) & 0x0F;
        }
        let v_bins = _mm_cvtsi64_si128(i64::from_le_bytes(nibbles));
        if check_bins {
            let v_ok = _mm_cmpeq_epi8(_mm_min_epu8(v_bins, v_max_valid), v_bins);
            if (_mm_movemask_epi8(v_ok) & 0xFF) != 0xFF {
                return Err(find_first_invalid_u8(nibbles, num_bins).into_arbor_error(num_rows));
            }
        }
        let v_dec = _mm_shuffle_epi8(v_shuf_lut, v_bins);
        let left_mask = (_mm_movemask_epi8(v_dec) as usize) & 0xFF;

        if let (Some(left_dst), Some(right_dst)) = (
            active[n_left..].first_chunk_mut::<8>(),
            right_scratch[n_right..].first_chunk_mut::<8>(),
        ) {
            compress_store_8_avx2(v_idx, left_mask, left_dst, right_dst);
        } else {
            return Err(ArborError::ShapeMismatch {
                context: "DataPartition::avx2",
                expected: cnt,
                actual: right_scratch.len(),
            });
        }
        let k_left = left_mask.count_ones() as usize;
        n_left += k_left;
        n_right += 8 - k_left;
        i += 8;
    }

    while i < cnt {
        let rid = active[i];
        let r = rid as usize;
        if r >= num_rows {
            return Err(oob_index_error(rid, num_rows));
        }
        let b = (packed_bins[r >> 1] >> ((r & 1) << 2)) & 0x0F;
        if check_bins && u16::from(b) >= num_bins {
            return Err(PartitionEvalError::InvalidBin {
                bin: u16::from(b),
                limit: num_bins,
            }
            .into_arbor_error(num_rows));
        }
        let go_left = usize::from((lut16 >> b) & 1);
        active[n_left] = rid;
        right_scratch[n_right] = rid;
        n_left += go_left;
        n_right += 1 - go_left;
        i += 1;
    }

    Ok((n_left, n_right))
}

/// Pass-1 AVX2 `vpshufb` decision bitmap evaluation for `DenseU4` (`<= 512` rows).
#[target_feature(enable = "avx2")]
fn eval_dense_u4_block_avx2_inner(
    indices: &[u32],
    num_rows: usize,
    packed_bins: &[u8],
    num_bins: u16,
    decision: SplitDecision<'_>,
) -> core::result::Result<([u64; 8], u16), PartitionEvalError> {
    let (lut_lo, lut_hi, lut16) = build_u4_shuffle_lut(num_bins, decision);
    let v_shuf_lut = _mm_set_epi64x(lut_hi, lut_lo);
    let v_max_valid = _mm_set1_epi8((num_bins - 1) as i8);
    let check_bins = num_bins < 16;

    let mut words = [0u64; 8];
    let mut left_count = 0u32;

    for (w_idx, chunk) in indices.chunks(64).enumerate() {
        let mut word = 0u64;
        let mut pos = 0usize;
        while let Some(&lanes) = chunk[pos..].first_chunk::<8>() {
            let _ = checked_load_8_indices_avx2(lanes, num_rows)?;
            let mut nibbles = [0u8; 8];
            for k in 0..8 {
                let r = lanes[k] as usize;
                nibbles[k] = (packed_bins[r >> 1] >> ((r & 1) << 2)) & 0x0F;
            }
            let v_bins = _mm_cvtsi64_si128(i64::from_le_bytes(nibbles));
            if check_bins {
                let v_ok = _mm_cmpeq_epi8(_mm_min_epu8(v_bins, v_max_valid), v_bins);
                if (_mm_movemask_epi8(v_ok) & 0xFF) != 0xFF {
                    return Err(find_first_invalid_u8(nibbles, num_bins));
                }
            }
            let v_dec = _mm_shuffle_epi8(v_shuf_lut, v_bins);
            let left_mask = (_mm_movemask_epi8(v_dec) as usize) & 0xFF;
            word |= (left_mask as u64) << pos;
            pos += 8;
        }
        while pos < chunk.len() {
            let rid = chunk[pos];
            let r = rid as usize;
            if r >= num_rows {
                return Err(PartitionEvalError::OobIndex(rid));
            }
            let b = (packed_bins[r >> 1] >> ((r & 1) << 2)) & 0x0F;
            if check_bins && u16::from(b) >= num_bins {
                return Err(PartitionEvalError::InvalidBin {
                    bin: u16::from(b),
                    limit: num_bins,
                });
            }
            word |= u64::from((lut16 >> b) & 1) << pos;
            pos += 1;
        }
        words[w_idx] = word;
        left_count += word.count_ones();
    }

    Ok((words, left_count as u16))
}

/// Single-pass AVX2 partition kernel for `BundledDenseU8` with `b < total_bundle_bins` check.
#[target_feature(enable = "avx2")]
fn partition_bundled_dense_u8_inplace_left_avx2_inner(
    active: &mut [u32],
    right_scratch: &mut [u32],
    bins: &[u8],
    lut: &[u64; 4],
    total_bundle_bins: u16,
) -> Result<(usize, usize)> {
    let num_rows = bins.len();
    let v_lut = U8BitsetLutAvx2::from_u64x4(lut);
    let check_bins = total_bundle_bins < 256;
    let v_max_valid = _mm_set1_epi8((total_bundle_bins.saturating_sub(1)) as i8);
    let cnt = active.len();
    let mut i = 0usize;
    let mut n_left = 0usize;
    let mut n_right = 0usize;

    while let Some(&lanes) = active[i..].first_chunk::<8>() {
        let (v_idx, bytes) = checked_load_and_gather_8_bins_avx2(bins, lanes)?;
        let v_bins = _mm_cvtsi64_si128(i64::from_le_bytes(bytes));
        if check_bins {
            let v_ok = _mm_cmpeq_epi8(_mm_min_epu8(v_bins, v_max_valid), v_bins);
            if (_mm_movemask_epi8(v_ok) & 0xFF) != 0xFF {
                return Err(
                    find_first_invalid_u8(bytes, total_bundle_bins).into_arbor_error(num_rows)
                );
            }
        }
        let left_mask = v_lut.eval_8_bins(v_bins);
        if let (Some(left_dst), Some(right_dst)) = (
            active[n_left..].first_chunk_mut::<8>(),
            right_scratch[n_right..].first_chunk_mut::<8>(),
        ) {
            compress_store_8_avx2(v_idx, left_mask, left_dst, right_dst);
        } else {
            return Err(ArborError::ShapeMismatch {
                context: "DataPartition::avx2",
                expected: cnt,
                actual: right_scratch.len(),
            });
        }
        let k_left = left_mask.count_ones() as usize;
        n_left += k_left;
        n_right += 8 - k_left;
        i += 8;
    }

    while i < cnt {
        let rid = active[i];
        let Some(&b) = bins.get(rid as usize) else {
            return Err(oob_index_error(rid, num_rows));
        };
        if check_bins && u16::from(b) >= total_bundle_bins {
            return Err(PartitionEvalError::InvalidBin {
                bin: u16::from(b),
                limit: total_bundle_bins,
            }
            .into_arbor_error(num_rows));
        }
        let go_left = ((lut[(b >> 6) as usize] >> (b & 63)) & 1) as usize;
        active[n_left] = rid;
        right_scratch[n_right] = rid;
        n_left += go_left;
        n_right += 1 - go_left;
        i += 1;
    }

    Ok((n_left, n_right))
}

/// Pass-1 AVX2 decision bitmap evaluation for `BundledDenseU8`.
#[target_feature(enable = "avx2")]
fn eval_bundled_dense_u8_block_avx2_inner(
    indices: &[u32],
    bins: &[u8],
    lut: &[u64; 4],
    total_bundle_bins: u16,
) -> core::result::Result<([u64; 8], u16), PartitionEvalError> {
    let v_lut = U8BitsetLutAvx2::from_u64x4(lut);
    let check_bins = total_bundle_bins < 256;
    let v_max_valid = _mm_set1_epi8((total_bundle_bins.saturating_sub(1)) as i8);
    let mut words = [0u64; 8];
    let mut left_count = 0u32;

    for (w_idx, chunk) in indices.chunks(64).enumerate() {
        let mut word = 0u64;
        let mut pos = 0usize;
        while let Some(&lanes) = chunk[pos..].first_chunk::<8>() {
            let _ = checked_load_8_indices_avx2(lanes, bins.len())?;
            let mut bytes = [0u8; 8];
            for k in 0..8 {
                bytes[k] = bins[lanes[k] as usize];
            }
            let v_bins = _mm_cvtsi64_si128(i64::from_le_bytes(bytes));
            if check_bins {
                let v_ok = _mm_cmpeq_epi8(_mm_min_epu8(v_bins, v_max_valid), v_bins);
                if (_mm_movemask_epi8(v_ok) & 0xFF) != 0xFF {
                    return Err(find_first_invalid_u8(bytes, total_bundle_bins));
                }
            }
            let left_mask = v_lut.eval_8_bins(v_bins);
            word |= (left_mask as u64) << pos;
            pos += 8;
        }
        while pos < chunk.len() {
            let rid = chunk[pos];
            let Some(&b) = bins.get(rid as usize) else {
                return Err(PartitionEvalError::OobIndex(rid));
            };
            if check_bins && u16::from(b) >= total_bundle_bins {
                return Err(PartitionEvalError::InvalidBin {
                    bin: u16::from(b),
                    limit: total_bundle_bins,
                });
            }
            let go_left = (lut[(b >> 6) as usize] >> (b & 63)) & 1;
            word |= go_left << pos;
            pos += 1;
        }
        words[w_idx] = word;
        left_count += word.count_ones();
    }

    Ok((words, left_count as u16))
}

/// Monomorphized numerical single-pass AVX2 partition kernel for `DenseU16`.
#[target_feature(enable = "avx2")]
fn partition_dense_u16_inplace_left_numerical_avx2<const MISSING_MODE: u8>(
    active: &mut [u32],
    right_scratch: &mut [u32],
    bins: &[u16],
    num_bins: u16,
    threshold: u16,
    missing_val: u16,
    decision: SplitDecision<'_>,
) -> Result<(usize, usize)> {
    let num_rows = bins.len();
    let v_max_valid = _mm_set1_epi16((num_bins - 1) as i16);
    let v_th = _mm_set1_epi16(threshold as i16);
    let v_miss = _mm_set1_epi16(missing_val as i16);

    let cnt = active.len();
    let mut i = 0usize;
    let mut n_left = 0usize;
    let mut n_right = 0usize;

    while let Some(&lanes) = active[i..].first_chunk::<8>() {
        let v_idx = checked_load_8_indices_avx2(lanes, num_rows)
            .map_err(|e| e.into_arbor_error(num_rows))?;
        let mut b8 = [0u16; 8];
        for k in 0..8 {
            b8[k] = bins[lanes[k] as usize];
        }
        let vb = load_u16x8(&b8);
        let ok = _mm_movemask_epi8(_mm_cmpeq_epi16(_mm_min_epu16(vb, v_max_valid), vb));
        if ok != 0xFFFF {
            return Err(find_first_invalid_u16(b8, num_bins).into_arbor_error(num_rows));
        }
        let left_mask = numerical_8_mask_u16::<MISSING_MODE>(vb, v_th, v_miss);

        if let (Some(left_dst), Some(right_dst)) = (
            active[n_left..].first_chunk_mut::<8>(),
            right_scratch[n_right..].first_chunk_mut::<8>(),
        ) {
            compress_store_8_avx2(v_idx, left_mask, left_dst, right_dst);
        } else {
            return Err(ArborError::ShapeMismatch {
                context: "DataPartition::avx2",
                expected: cnt,
                actual: right_scratch.len(),
            });
        }
        let k_left = left_mask.count_ones() as usize;
        n_left += k_left;
        n_right += 8 - k_left;
        i += 8;
    }

    while i < cnt {
        let rid = active[i];
        let Some(&b) = bins.get(rid as usize) else {
            return Err(oob_index_error(rid, num_rows));
        };
        if b >= num_bins {
            return Err(PartitionEvalError::InvalidBin {
                bin: b,
                limit: num_bins,
            }
            .into_arbor_error(num_rows));
        }
        let go_left = usize::from(decision.eval_bin(b));
        active[n_left] = rid;
        right_scratch[n_right] = rid;
        n_left += go_left;
        n_right += 1 - go_left;
        i += 1;
    }

    Ok((n_left, n_right))
}

/// Generic single-pass AVX2 compress-scatter kernel for `DenseU16` categorical & `BundledDenseU16`.
#[target_feature(enable = "avx2")]
fn partition_dense_u16_inplace_left_eval_avx2<F>(
    active: &mut [u32],
    right_scratch: &mut [u32],
    bins: &[u16],
    limit_bins: u16,
    eval_bin: F,
) -> Result<(usize, usize)>
where
    F: Fn(u16) -> bool,
{
    let num_rows = bins.len();
    let v_max_valid = _mm_set1_epi16((limit_bins - 1) as i16);
    let cnt = active.len();
    let mut i = 0usize;
    let mut n_left = 0usize;
    let mut n_right = 0usize;

    while let Some(&lanes) = active[i..].first_chunk::<8>() {
        let v_idx = checked_load_8_indices_avx2(lanes, num_rows)
            .map_err(|e| e.into_arbor_error(num_rows))?;
        let mut b8 = [0u16; 8];
        for k in 0..8 {
            b8[k] = bins[lanes[k] as usize];
        }
        let vb = load_u16x8(&b8);
        let ok = _mm_movemask_epi8(_mm_cmpeq_epi16(_mm_min_epu16(vb, v_max_valid), vb));
        if ok != 0xFFFF {
            return Err(find_first_invalid_u16(b8, limit_bins).into_arbor_error(num_rows));
        }
        let mut left_mask = 0usize;
        for (k, b) in b8.into_iter().enumerate() {
            left_mask |= usize::from(eval_bin(b)) << k;
        }
        if let (Some(left_dst), Some(right_dst)) = (
            active[n_left..].first_chunk_mut::<8>(),
            right_scratch[n_right..].first_chunk_mut::<8>(),
        ) {
            compress_store_8_avx2(v_idx, left_mask, left_dst, right_dst);
        } else {
            return Err(ArborError::ShapeMismatch {
                context: "DataPartition::avx2",
                expected: cnt,
                actual: right_scratch.len(),
            });
        }
        let k_left = left_mask.count_ones() as usize;
        n_left += k_left;
        n_right += 8 - k_left;
        i += 8;
    }

    while i < cnt {
        let rid = active[i];
        let Some(&b) = bins.get(rid as usize) else {
            return Err(oob_index_error(rid, num_rows));
        };
        if b >= limit_bins {
            return Err(PartitionEvalError::InvalidBin {
                bin: b,
                limit: limit_bins,
            }
            .into_arbor_error(num_rows));
        }
        let go_left = usize::from(eval_bin(b));
        active[n_left] = rid;
        right_scratch[n_right] = rid;
        n_left += go_left;
        n_right += 1 - go_left;
        i += 1;
    }

    Ok((n_left, n_right))
}

#[target_feature(enable = "avx2")]
fn partition_dense_u16_inplace_left_avx2_inner(
    active: &mut [u32],
    right_scratch: &mut [u32],
    bins: &[u16],
    num_bins: u16,
    decision: SplitDecision<'_>,
) -> Result<(usize, usize)> {
    match decision.kind {
        SplitKind::Numerical { threshold } => {
            let (mode, mb) = classify_numerical_missing_u16(
                threshold,
                decision.missing_bin,
                decision.default_left,
            );
            match mode {
                MISSING_NONE => partition_dense_u16_inplace_left_numerical_avx2::<MISSING_NONE>(
                    active,
                    right_scratch,
                    bins,
                    num_bins,
                    threshold,
                    mb,
                    decision,
                ),
                MISSING_FORCE_LEFT => {
                    partition_dense_u16_inplace_left_numerical_avx2::<MISSING_FORCE_LEFT>(
                        active,
                        right_scratch,
                        bins,
                        num_bins,
                        threshold,
                        mb,
                        decision,
                    )
                }
                _ => partition_dense_u16_inplace_left_numerical_avx2::<MISSING_FORCE_RIGHT>(
                    active,
                    right_scratch,
                    bins,
                    num_bins,
                    threshold,
                    mb,
                    decision,
                ),
            }
        }
        SplitKind::CategoricalBitset { .. } => {
            partition_dense_u16_inplace_left_eval_avx2(active, right_scratch, bins, num_bins, |b| {
                decision.eval_bin(b)
            })
        }
    }
}

#[target_feature(enable = "avx2")]
fn partition_bundled_dense_u16_inplace_left_avx2_inner(
    active: &mut [u32],
    right_scratch: &mut [u32],
    bins: &[u16],
    window: BundledSubFeatureWindow,
    decision: SplitDecision<'_>,
) -> Result<(usize, usize)> {
    partition_dense_u16_inplace_left_eval_avx2(
        active,
        right_scratch,
        bins,
        window.total_bundle_bins,
        |eb| decision.eval_bin(window.decode_bin(eb)),
    )
}

/// Monomorphized Pass-1 AVX2 decision bitmap evaluation for numerical `DenseU16`.
#[target_feature(enable = "avx2")]
fn eval_dense_u16_block_numerical_avx2<const MISSING_MODE: u8>(
    indices: &[u32],
    bins: &[u16],
    num_bins: u16,
    threshold: u16,
    missing_val: u16,
    decision: SplitDecision<'_>,
) -> core::result::Result<([u64; 8], u16), PartitionEvalError> {
    let v_max_valid = _mm_set1_epi16((num_bins - 1) as i16);
    let v_th = _mm_set1_epi16(threshold as i16);
    let v_miss = _mm_set1_epi16(missing_val as i16);

    let mut words = [0u64; 8];
    let mut left_count = 0u32;

    for (w_idx, chunk) in indices.chunks(64).enumerate() {
        let mut word = 0u64;
        let mut pos = 0usize;
        while let Some(&lanes) = chunk[pos..].first_chunk::<8>() {
            let _ = checked_load_8_indices_avx2(lanes, bins.len())?;
            let mut b8 = [0u16; 8];
            for k in 0..8 {
                b8[k] = bins[lanes[k] as usize];
            }
            let vb = load_u16x8(&b8);
            let ok = _mm_movemask_epi8(_mm_cmpeq_epi16(_mm_min_epu16(vb, v_max_valid), vb));
            if ok != 0xFFFF {
                return Err(find_first_invalid_u16(b8, num_bins));
            }
            let left_mask = numerical_8_mask_u16::<MISSING_MODE>(vb, v_th, v_miss);
            word |= (left_mask as u64) << pos;
            pos += 8;
        }
        while pos < chunk.len() {
            let rid = chunk[pos];
            let Some(&b) = bins.get(rid as usize) else {
                return Err(PartitionEvalError::OobIndex(rid));
            };
            if b >= num_bins {
                return Err(PartitionEvalError::InvalidBin {
                    bin: b,
                    limit: num_bins,
                });
            }
            word |= u64::from(decision.eval_bin(b)) << pos;
            pos += 1;
        }
        words[w_idx] = word;
        left_count += word.count_ones();
    }

    Ok((words, left_count as u16))
}

/// Generic Pass-1 AVX2 decision bitmap evaluation for `DenseU16` categorical & `BundledDenseU16`.
#[target_feature(enable = "avx2")]
fn eval_dense_u16_block_eval_avx2<F>(
    indices: &[u32],
    bins: &[u16],
    limit_bins: u16,
    eval_bin: F,
) -> core::result::Result<([u64; 8], u16), PartitionEvalError>
where
    F: Fn(u16) -> bool,
{
    let v_max_valid = _mm_set1_epi16((limit_bins - 1) as i16);
    let mut words = [0u64; 8];
    let mut left_count = 0u32;

    for (w_idx, chunk) in indices.chunks(64).enumerate() {
        let mut word = 0u64;
        let mut pos = 0usize;
        while let Some(&lanes) = chunk[pos..].first_chunk::<8>() {
            let _ = checked_load_8_indices_avx2(lanes, bins.len())?;
            let mut b8 = [0u16; 8];
            for k in 0..8 {
                b8[k] = bins[lanes[k] as usize];
            }
            let vb = load_u16x8(&b8);
            let ok = _mm_movemask_epi8(_mm_cmpeq_epi16(_mm_min_epu16(vb, v_max_valid), vb));
            if ok != 0xFFFF {
                return Err(find_first_invalid_u16(b8, limit_bins));
            }
            let mut left_mask = 0u64;
            for (k, b) in b8.into_iter().enumerate() {
                left_mask |= u64::from(eval_bin(b)) << k;
            }
            word |= left_mask << pos;
            pos += 8;
        }
        while pos < chunk.len() {
            let rid = chunk[pos];
            let Some(&b) = bins.get(rid as usize) else {
                return Err(PartitionEvalError::OobIndex(rid));
            };
            if b >= limit_bins {
                return Err(PartitionEvalError::InvalidBin {
                    bin: b,
                    limit: limit_bins,
                });
            }
            word |= u64::from(eval_bin(b)) << pos;
            pos += 1;
        }
        words[w_idx] = word;
        left_count += word.count_ones();
    }

    Ok((words, left_count as u16))
}

#[target_feature(enable = "avx2")]
fn eval_dense_u16_block_avx2_inner(
    indices: &[u32],
    bins: &[u16],
    num_bins: u16,
    decision: SplitDecision<'_>,
) -> core::result::Result<([u64; 8], u16), PartitionEvalError> {
    match decision.kind {
        SplitKind::Numerical { threshold } => {
            let (mode, mb) = classify_numerical_missing_u16(
                threshold,
                decision.missing_bin,
                decision.default_left,
            );
            match mode {
                MISSING_NONE => eval_dense_u16_block_numerical_avx2::<MISSING_NONE>(
                    indices, bins, num_bins, threshold, mb, decision,
                ),
                MISSING_FORCE_LEFT => eval_dense_u16_block_numerical_avx2::<MISSING_FORCE_LEFT>(
                    indices, bins, num_bins, threshold, mb, decision,
                ),
                _ => eval_dense_u16_block_numerical_avx2::<MISSING_FORCE_RIGHT>(
                    indices, bins, num_bins, threshold, mb, decision,
                ),
            }
        }
        SplitKind::CategoricalBitset { .. } => {
            eval_dense_u16_block_eval_avx2(indices, bins, num_bins, |b| decision.eval_bin(b))
        }
    }
}

#[target_feature(enable = "avx2")]
fn eval_bundled_dense_u16_block_avx2_inner(
    indices: &[u32],
    bins: &[u16],
    window: BundledSubFeatureWindow,
    decision: SplitDecision<'_>,
) -> core::result::Result<([u64; 8], u16), PartitionEvalError> {
    eval_dense_u16_block_eval_avx2(indices, bins, window.total_bundle_bins, |eb| {
        decision.eval_bin(window.decode_bin(eb))
    })
}

/// Pass-2 bitmap-driven AVX2 8-wide LUT-compress scatter for a `<= 512`-row block.
///
/// Exact-length safe: uses full 8-wide `_mm256_storeu_si256` whenever both output slices have
/// at least 8 remaining elements, and cleanly handles the final `<= 7` elements via a stack
/// staging array without ever writing past `dst.left_out.len()` or `dst.right_out.len()`.
#[target_feature(enable = "avx2")]
fn compress_block_from_bitmap_avx2_inner(
    indices: &[u32],
    words: &[u64; 8],
    block_left: usize,
    dst: &mut ScatterCursor<'_>,
) {
    let k = indices.len();
    if k == 0 {
        return;
    }
    if block_left == k {
        dst.left_out[dst.n_left..dst.n_left + k].copy_from_slice(indices);
        dst.n_left += k;
        return;
    }
    if block_left == 0 {
        dst.right_out[dst.n_right..dst.n_right + k].copy_from_slice(indices);
        dst.n_right += k;
        return;
    }

    let mut l = dst.n_left;
    let mut r = dst.n_right;

    for (w_idx, chunk) in indices.chunks(64).enumerate() {
        let word = words[w_idx];
        let chunk_len = chunk.len();
        if word == 0 {
            dst.right_out[r..r + chunk_len].copy_from_slice(chunk);
            r += chunk_len;
            continue;
        }
        if chunk_len == 64 && word == u64::MAX {
            dst.left_out[l..l + 64].copy_from_slice(chunk);
            l += 64;
            continue;
        }

        let mut pos = 0usize;
        while let Some(&lanes) = chunk[pos..].first_chunk::<8>() {
            let left_mask = ((word >> pos) & 0xFF) as usize;
            if left_mask == 0xFF {
                dst.left_out[l..l + 8].copy_from_slice(&lanes);
                l += 8;
            } else if left_mask == 0 {
                dst.right_out[r..r + 8].copy_from_slice(&lanes);
                r += 8;
            } else {
                let k_left = left_mask.count_ones() as usize;
                let k_right = 8 - k_left;
                let v_idx = load_u32x8(&lanes);
                if let (Some(left_dst), Some(right_dst)) = (
                    dst.left_out[l..].first_chunk_mut::<8>(),
                    dst.right_out[r..].first_chunk_mut::<8>(),
                ) {
                    compress_store_8_avx2(v_idx, left_mask, left_dst, right_dst);
                } else {
                    let mut tmp_l = [0u32; 8];
                    let mut tmp_r = [0u32; 8];
                    compress_store_8_avx2(v_idx, left_mask, &mut tmp_l, &mut tmp_r);
                    dst.left_out[l..l + k_left].copy_from_slice(&tmp_l[..k_left]);
                    dst.right_out[r..r + k_right].copy_from_slice(&tmp_r[..k_right]);
                }
                l += k_left;
                r += k_right;
            }
            pos += 8;
        }

        // Exact scalar tail for remaining `0..7` elements in a partial final block.
        if pos < chunk_len {
            let mut bits = word >> pos;
            while pos < chunk_len {
                let rid = chunk[pos];
                if (bits & 1) != 0 {
                    dst.left_out[l] = rid;
                    l += 1;
                } else {
                    dst.right_out[r] = rid;
                    r += 1;
                }
                bits >>= 1;
                pos += 1;
            }
        }
    }

    dst.n_left = l;
    dst.n_right = r;
}

/// Safe runtime-dispatched single-pass in-place-left / scratch-right AVX2 entry point.
///
/// Panics if invoked on a CPU without runtime AVX2 support.
#[inline]
#[allow(unsafe_code)]
pub(crate) fn partition_dense_u8_inplace_left_avx2(
    active: &mut [u32],
    right_scratch: &mut [u32],
    bins: &[u8],
    decision: SplitDecision<'_>,
) -> Result<(usize, usize)> {
    assert!(
        std::arch::is_x86_feature_detected!("avx2"),
        "AVX2 partition kernel requires runtime AVX2 support"
    );
    // SAFETY: The immediately preceding `assert!` verified `is_x86_feature_detected!("avx2")`
    // at runtime on this `x86_64` host before invoking the `#[target_feature(enable = "avx2")]`
    // kernel.
    unsafe { partition_dense_u8_inplace_left_avx2_inner(active, right_scratch, bins, decision) }
}

/// Safe runtime-dispatched Pass-1 `DenseU8` decision bitmap evaluation entry point.
///
/// Panics if invoked on a CPU without runtime AVX2 support.
#[inline]
#[allow(unsafe_code)]
pub(crate) fn eval_dense_u8_block_avx2(
    indices: &[u32],
    bins: &[u8],
    decision: SplitDecision<'_>,
    lut: &[u64; 4],
) -> Result<([u64; 8], u16)> {
    assert!(
        std::arch::is_x86_feature_detected!("avx2"),
        "AVX2 partition kernel requires runtime AVX2 support"
    );
    // SAFETY: The immediately preceding `assert!` verified `is_x86_feature_detected!("avx2")`
    // at runtime on this `x86_64` host before invoking the `#[target_feature(enable = "avx2")]`
    // kernel.
    unsafe { eval_dense_u8_block_avx2_inner(indices, bins, decision, lut) }
}

/// Safe runtime-dispatched Pass-2 bitmap-driven LUT-compress entry point.
///
/// Panics if invoked on a CPU without runtime AVX2 support.
#[inline]
#[allow(unsafe_code)]
pub(crate) fn compress_block_from_bitmap_avx2(
    indices: &[u32],
    words: &[u64; 8],
    block_left: usize,
    dst: &mut ScatterCursor<'_>,
) {
    assert!(
        std::arch::is_x86_feature_detected!("avx2"),
        "AVX2 partition kernel requires runtime AVX2 support"
    );
    // SAFETY: The immediately preceding `assert!` verified `is_x86_feature_detected!("avx2")`
    // at runtime on this `x86_64` host before invoking the `#[target_feature(enable = "avx2")]`
    // kernel.
    unsafe { compress_block_from_bitmap_avx2_inner(indices, words, block_left, dst) };
}

/// Safe runtime-dispatched single-pass AVX2 `vpshufb` partition entry point for `DenseU4`.
#[inline]
#[allow(unsafe_code)]
pub(crate) fn partition_dense_u4_inplace_left_avx2(
    active: &mut [u32],
    right_scratch: &mut [u32],
    num_rows: usize,
    packed_bins: &[u8],
    num_bins: u16,
    decision: SplitDecision<'_>,
) -> Result<(usize, usize)> {
    assert!(
        std::arch::is_x86_feature_detected!("avx2"),
        "AVX2 partition kernel requires runtime AVX2 support"
    );
    // SAFETY: The immediately preceding `assert!` verified `is_x86_feature_detected!("avx2")`
    // at runtime on this `x86_64` host before invoking the `#[target_feature(enable = "avx2")]`
    // kernel.
    unsafe {
        partition_dense_u4_inplace_left_avx2_inner(
            active,
            right_scratch,
            num_rows,
            packed_bins,
            num_bins,
            decision,
        )
    }
}

/// Safe runtime-dispatched Pass-1 AVX2 `vpshufb` decision bitmap evaluator for `DenseU4`.
#[inline]
#[allow(unsafe_code)]
pub(crate) fn eval_dense_u4_block_avx2(
    indices: &[u32],
    num_rows: usize,
    packed_bins: &[u8],
    num_bins: u16,
    decision: SplitDecision<'_>,
) -> core::result::Result<([u64; 8], u16), PartitionEvalError> {
    assert!(
        std::arch::is_x86_feature_detected!("avx2"),
        "AVX2 partition kernel requires runtime AVX2 support"
    );
    // SAFETY: The immediately preceding `assert!` verified `is_x86_feature_detected!("avx2")`
    // at runtime on this `x86_64` host before invoking the `#[target_feature(enable = "avx2")]`
    // kernel.
    unsafe { eval_dense_u4_block_avx2_inner(indices, num_rows, packed_bins, num_bins, decision) }
}

/// Safe runtime-dispatched single-pass AVX2 partition entry point for `BundledDenseU8`.
#[inline]
#[allow(unsafe_code)]
pub(crate) fn partition_bundled_dense_u8_inplace_left_avx2(
    active: &mut [u32],
    right_scratch: &mut [u32],
    bins: &[u8],
    lut: &[u64; 4],
    total_bundle_bins: u16,
) -> Result<(usize, usize)> {
    assert!(
        std::arch::is_x86_feature_detected!("avx2"),
        "AVX2 partition kernel requires runtime AVX2 support"
    );
    // SAFETY: The immediately preceding `assert!` verified `is_x86_feature_detected!("avx2")`
    // at runtime on this `x86_64` host before invoking the `#[target_feature(enable = "avx2")]`
    // kernel.
    unsafe {
        partition_bundled_dense_u8_inplace_left_avx2_inner(
            active,
            right_scratch,
            bins,
            lut,
            total_bundle_bins,
        )
    }
}

/// Safe runtime-dispatched Pass-1 AVX2 decision bitmap evaluator for `BundledDenseU8`.
#[inline]
#[allow(unsafe_code)]
pub(crate) fn eval_bundled_dense_u8_block_avx2(
    indices: &[u32],
    bins: &[u8],
    lut: &[u64; 4],
    total_bundle_bins: u16,
) -> core::result::Result<([u64; 8], u16), PartitionEvalError> {
    assert!(
        std::arch::is_x86_feature_detected!("avx2"),
        "AVX2 partition kernel requires runtime AVX2 support"
    );
    // SAFETY: The immediately preceding `assert!` verified `is_x86_feature_detected!("avx2")`
    // at runtime on this `x86_64` host before invoking the `#[target_feature(enable = "avx2")]`
    // kernel.
    unsafe { eval_bundled_dense_u8_block_avx2_inner(indices, bins, lut, total_bundle_bins) }
}

/// Safe runtime-dispatched single-pass AVX2 partition entry point for `DenseU16`.
#[inline]
#[allow(unsafe_code)]
pub(crate) fn partition_dense_u16_inplace_left_avx2(
    active: &mut [u32],
    right_scratch: &mut [u32],
    bins: &[u16],
    num_bins: u16,
    decision: SplitDecision<'_>,
) -> Result<(usize, usize)> {
    assert!(
        std::arch::is_x86_feature_detected!("avx2"),
        "AVX2 partition kernel requires runtime AVX2 support"
    );
    // SAFETY: The immediately preceding `assert!` verified `is_x86_feature_detected!("avx2")`
    // at runtime on this `x86_64` host before invoking the `#[target_feature(enable = "avx2")]`
    // kernel.
    unsafe {
        partition_dense_u16_inplace_left_avx2_inner(active, right_scratch, bins, num_bins, decision)
    }
}

/// Safe runtime-dispatched Pass-1 AVX2 decision bitmap evaluator for `DenseU16`.
#[inline]
#[allow(unsafe_code)]
pub(crate) fn eval_dense_u16_block_avx2(
    indices: &[u32],
    bins: &[u16],
    num_bins: u16,
    decision: SplitDecision<'_>,
) -> core::result::Result<([u64; 8], u16), PartitionEvalError> {
    assert!(
        std::arch::is_x86_feature_detected!("avx2"),
        "AVX2 partition kernel requires runtime AVX2 support"
    );
    // SAFETY: The immediately preceding `assert!` verified `is_x86_feature_detected!("avx2")`
    // at runtime on this `x86_64` host before invoking the `#[target_feature(enable = "avx2")]`
    // kernel.
    unsafe { eval_dense_u16_block_avx2_inner(indices, bins, num_bins, decision) }
}

/// Safe runtime-dispatched single-pass AVX2 partition entry point for `BundledDenseU16`.
#[inline]
#[allow(unsafe_code)]
pub(crate) fn partition_bundled_dense_u16_inplace_left_avx2(
    active: &mut [u32],
    right_scratch: &mut [u32],
    bins: &[u16],
    window: BundledSubFeatureWindow,
    decision: SplitDecision<'_>,
) -> Result<(usize, usize)> {
    assert!(
        std::arch::is_x86_feature_detected!("avx2"),
        "AVX2 partition kernel requires runtime AVX2 support"
    );
    // SAFETY: The immediately preceding `assert!` verified `is_x86_feature_detected!("avx2")`
    // at runtime on this `x86_64` host before invoking the `#[target_feature(enable = "avx2")]`
    // kernel.
    unsafe {
        partition_bundled_dense_u16_inplace_left_avx2_inner(
            active,
            right_scratch,
            bins,
            window,
            decision,
        )
    }
}

/// Safe runtime-dispatched Pass-1 AVX2 decision bitmap evaluator for `BundledDenseU16`.
#[inline]
#[allow(unsafe_code)]
pub(crate) fn eval_bundled_dense_u16_block_avx2(
    indices: &[u32],
    bins: &[u16],
    window: BundledSubFeatureWindow,
    decision: SplitDecision<'_>,
) -> core::result::Result<([u64; 8], u16), PartitionEvalError> {
    assert!(
        std::arch::is_x86_feature_detected!("avx2"),
        "AVX2 partition kernel requires runtime AVX2 support"
    );
    // SAFETY: The immediately preceding `assert!` verified `is_x86_feature_detected!("avx2")`
    // at runtime on this `x86_64` host before invoking the `#[target_feature(enable = "avx2")]`
    // kernel.
    unsafe { eval_bundled_dense_u16_block_avx2_inner(indices, bins, window, decision) }
}

// ============================================================================
// AVX-512 (F + DQ + VL + BW) 16-Wide STLF-Clean `vpcompressd` Partitioning
// ============================================================================

#[inline]
#[target_feature(enable = "avx512f,avx512dq,avx512vl,avx512bw")]
#[allow(unsafe_code)]
fn load_u32x16(src: &[u32; 16]) -> __m512i {
    let ptr = core::ptr::from_ref(src).cast::<i32>();
    // SAFETY: `src` is a live shared reference to `[u32; 16]` (64 contiguous initialized bytes
    // with full 64B provenance); `_mm512_loadu_epi32` requires only 1-byte alignment.
    unsafe { _mm512_loadu_epi32(ptr) }
}

#[inline]
#[target_feature(enable = "avx512f,avx512dq,avx512vl,avx512bw")]
#[allow(unsafe_code)]
fn store_u32x16(dst: &mut [u32; 16], v: __m512i) {
    let ptr = core::ptr::from_mut(dst).cast::<i32>();
    // SAFETY: `dst` is a live exclusive reference to `[u32; 16]` (64 contiguous writable bytes
    // with full 64B provenance); `_mm512_storeu_epi32` requires only 1-byte alignment.
    unsafe { _mm512_storeu_epi32(ptr, v) };
}

#[inline]
#[target_feature(enable = "avx512f,avx512dq,avx512vl,avx512bw")]
#[allow(unsafe_code)]
fn store_u32x4(dst: &mut [u32; 4], v: __m128i) {
    let ptr = core::ptr::from_mut(dst).cast::<__m128i>();
    // SAFETY: `dst` is a live exclusive reference to `[u32; 4]` (16 contiguous writable bytes
    // with full 16B provenance); `_mm_storeu_si128` requires only 1-byte alignment.
    unsafe { _mm_storeu_si128(ptr, v) };
}

/// Packs 16 `u8` bins into an XMM register via two 64-bit GPRs (zero stack STLF stalls).
#[inline]
#[target_feature(enable = "avx512f,avx512dq,avx512vl,avx512bw")]
fn pack_u8x16(bytes: [u8; 16]) -> __m128i {
    let lo = i64::from_le_bytes([
        bytes[0], bytes[1], bytes[2], bytes[3], bytes[4], bytes[5], bytes[6], bytes[7],
    ]);
    let hi = i64::from_le_bytes([
        bytes[8], bytes[9], bytes[10], bytes[11], bytes[12], bytes[13], bytes[14], bytes[15],
    ]);
    _mm_set_epi64x(hi, lo)
}

/// Packs 16 `u16` bins into a YMM register via four 64-bit GPRs (zero stack STLF stalls).
#[inline]
#[target_feature(enable = "avx512f,avx512dq,avx512vl,avx512bw")]
fn pack_u16x16(b: [u16; 16]) -> __m256i {
    let q0 = (u64::from(b[0]))
        | (u64::from(b[1]) << 16)
        | (u64::from(b[2]) << 32)
        | (u64::from(b[3]) << 48);
    let q1 = (u64::from(b[4]))
        | (u64::from(b[5]) << 16)
        | (u64::from(b[6]) << 32)
        | (u64::from(b[7]) << 48);
    let q2 = (u64::from(b[8]))
        | (u64::from(b[9]) << 16)
        | (u64::from(b[10]) << 32)
        | (u64::from(b[11]) << 48);
    let q3 = (u64::from(b[12]))
        | (u64::from(b[13]) << 16)
        | (u64::from(b[14]) << 32)
        | (u64::from(b[15]) << 48);
    _mm256_set_epi64x(q3 as i64, q2 as i64, q1 as i64, q0 as i64)
}

#[cfg(miri)]
#[inline]
#[target_feature(enable = "avx512f,avx512dq,avx512vl,avx512bw")]
#[allow(unsafe_code)]
fn load_u16x16(src: &[u16; 16]) -> __m256i {
    let ptr = core::ptr::from_ref(src).cast::<__m256i>();
    // SAFETY: `src` is a live shared reference to `[u16; 16]` (32 contiguous initialized bytes
    // with full 32B provenance); `_mm256_loadu_si256` requires only 1-byte alignment.
    unsafe { _mm256_loadu_si256(ptr) }
}

#[cfg(miri)]
#[inline]
#[target_feature(enable = "avx512f,avx512dq,avx512vl,avx512bw")]
#[allow(unsafe_code)]
fn store_u16x16(dst: &mut [u16; 16], v: __m256i) {
    let ptr = core::ptr::from_mut(dst).cast::<__m256i>();
    // SAFETY: `dst` is a live exclusive reference to `[u16; 16]` (32 contiguous writable bytes
    // with full 32B provenance); `_mm256_storeu_si256` requires only 1-byte alignment.
    unsafe { _mm256_storeu_si256(ptr, v) };
}

/// Pure-register 16-lane order-preserving compression (`VPCOMPRESSD zmm {k}{z}, zmm`).
/// Zero memory accesses; trailing lanes `k.count_ones()..16` are zeroed.
#[inline]
#[target_feature(enable = "avx512f,avx512dq,avx512vl,avx512bw")]
fn maskz_compress_epi32_512(k: __mmask16, v: __m512i) -> __m512i {
    #[cfg(not(miri))]
    {
        _mm512_maskz_compress_epi32(k, v)
    }
    #[cfg(miri)]
    {
        let mut lanes = [0u32; 16];
        store_u32x16(&mut lanes, v);
        let mut out = [0u32; 16];
        let mut dst = 0usize;
        let mut m = k;
        while m != 0 {
            let lane = m.trailing_zeros() as usize;
            m &= m - 1;
            out[dst] = lanes[lane];
            dst += 1;
        }
        load_u32x16(&out)
    }
}

/// Unsigned 16-lane `a < b` comparison (`VPCMPUD k, zmm, zmm, 1`).
#[inline]
#[target_feature(enable = "avx512f,avx512dq,avx512vl,avx512bw")]
fn cmplt_epu32_mask_512(a: __m512i, b: __m512i) -> __mmask16 {
    #[cfg(not(miri))]
    {
        _mm512_cmplt_epu32_mask(a, b)
    }
    #[cfg(miri)]
    {
        let sign = _mm256_set1_epi32(i32::MIN);
        let a_lo = _mm256_xor_si256(_mm512_castsi512_si256(a), sign);
        let b_lo = _mm256_xor_si256(_mm512_castsi512_si256(b), sign);
        let m_lo = _mm256_movemask_ps(_mm256_castsi256_ps(_mm256_cmpgt_epi32(b_lo, a_lo))) as u32;
        let a_hi = _mm256_xor_si256(_mm512_extracti64x4_epi64::<1>(a), sign);
        let b_hi = _mm256_xor_si256(_mm512_extracti64x4_epi64::<1>(b), sign);
        let m_hi = _mm256_movemask_ps(_mm256_castsi256_ps(_mm256_cmpgt_epi32(b_hi, a_hi))) as u32;
        (m_lo | (m_hi << 8)) as __mmask16
    }
}

/// Unsigned 16-lane `a <= b` byte comparison (`VPCMPUB k, xmm, xmm, 2`).
#[inline]
#[target_feature(enable = "avx512f,avx512dq,avx512vl,avx512bw")]
fn cmple_epu8_mask_128(a: __m128i, b: __m128i) -> __mmask16 {
    #[cfg(not(miri))]
    {
        _mm_cmple_epu8_mask(a, b)
    }
    #[cfg(miri)]
    {
        (_mm_movemask_epi8(_mm_cmpeq_epi8(_mm_min_epu8(a, b), a)) as u32) as __mmask16
    }
}

/// 16-lane `a == b` byte comparison (`VPCMPEQB k, xmm, xmm`).
#[inline]
#[target_feature(enable = "avx512f,avx512dq,avx512vl,avx512bw")]
fn cmpeq_epi8_mask_128(a: __m128i, b: __m128i) -> __mmask16 {
    #[cfg(not(miri))]
    {
        _mm_cmpeq_epi8_mask(a, b)
    }
    #[cfg(miri)]
    {
        (_mm_movemask_epi8(_mm_cmpeq_epi8(a, b)) as u32) as __mmask16
    }
}

/// 16-lane `(a & b) != 0` byte test (`VPTESTMB k, xmm, xmm`).
#[inline]
#[target_feature(enable = "avx512f,avx512dq,avx512vl,avx512bw")]
fn test_epi8_mask_128(a: __m128i, b: __m128i) -> __mmask16 {
    #[cfg(not(miri))]
    {
        _mm_test_epi8_mask(a, b)
    }
    #[cfg(miri)]
    {
        let eq_zero = _mm_cmpeq_epi8(_mm_and_si128(a, b), _mm_setzero_si128());
        ((!_mm_movemask_epi8(eq_zero)) as u32) as __mmask16
    }
}

/// Unsigned 16-lane `a <= b` `u16` comparison (`VPCMPUW k, ymm, ymm, 2`).
#[inline]
#[target_feature(enable = "avx512f,avx512dq,avx512vl,avx512bw")]
fn cmple_epu16_mask_256(a: __m256i, b: __m256i) -> __mmask16 {
    #[cfg(not(miri))]
    {
        _mm256_cmple_epu16_mask(a, b)
    }
    #[cfg(miri)]
    {
        let a_lo = _mm256_castsi256_si128(a);
        let b_lo = _mm256_castsi256_si128(b);
        let a_hi = _mm256_extracti128_si256::<1>(a);
        let b_hi = _mm256_extracti128_si256::<1>(b);
        let le_lo = _mm_cmpeq_epi16(_mm_min_epu16(a_lo, b_lo), a_lo);
        let le_hi = _mm_cmpeq_epi16(_mm_min_epu16(a_hi, b_hi), a_hi);
        (_mm_movemask_epi8(_mm_packs_epi16(le_lo, le_hi)) as u32) as __mmask16
    }
}

/// 16-lane `a == b` `u16` comparison (`VPCMPEQW k, ymm, ymm`).
#[inline]
#[target_feature(enable = "avx512f,avx512dq,avx512vl,avx512bw")]
fn cmpeq_epi16_mask_256(a: __m256i, b: __m256i) -> __mmask16 {
    #[cfg(not(miri))]
    {
        _mm256_cmpeq_epi16_mask(a, b)
    }
    #[cfg(miri)]
    {
        let a_lo = _mm256_castsi256_si128(a);
        let b_lo = _mm256_castsi256_si128(b);
        let a_hi = _mm256_extracti128_si256::<1>(a);
        let b_hi = _mm256_extracti128_si256::<1>(b);
        let eq_lo = _mm_cmpeq_epi16(a_lo, b_lo);
        let eq_hi = _mm_cmpeq_epi16(a_hi, b_hi);
        (_mm_movemask_epi8(_mm_packs_epi16(eq_lo, eq_hi)) as u32) as __mmask16
    }
}

/// Masked 16-lane `u16` add (`VPADDW ymm {k}, ymm, ymm`).
#[inline]
#[target_feature(enable = "avx512f,avx512dq,avx512vl,avx512bw")]
fn mask_add_epi16_256(src: __m256i, k: __mmask16, a: __m256i, b: __m256i) -> __m256i {
    #[cfg(not(miri))]
    {
        _mm256_mask_add_epi16(src, k, a, b)
    }
    #[cfg(miri)]
    {
        let mut s = [0u16; 16];
        let mut av = [0u16; 16];
        let mut bv = [0u16; 16];
        store_u16x16(&mut s, src);
        store_u16x16(&mut av, a);
        store_u16x16(&mut bv, b);
        for lane in 0..16 {
            if ((k >> lane) & 1) != 0 {
                s[lane] = av[lane].wrapping_add(bv[lane]);
            }
        }
        load_u16x16(&s)
    }
}

/// Masked 16-lane `u16` blend (`VPBLENDMW ymm {k}, ymm, ymm`: `k[i]==1 => b[i] else a[i]`).
#[inline]
#[target_feature(enable = "avx512f,avx512dq,avx512vl,avx512bw")]
fn mask_blend_epi16_256(k: __mmask16, a: __m256i, b: __m256i) -> __m256i {
    #[cfg(not(miri))]
    {
        _mm256_mask_blend_epi16(k, a, b)
    }
    #[cfg(miri)]
    {
        let mut av = [0u16; 16];
        let mut bv = [0u16; 16];
        store_u16x16(&mut av, a);
        store_u16x16(&mut bv, b);
        for lane in 0..16 {
            if ((k >> lane) & 1) != 0 {
                av[lane] = bv[lane];
            }
        }
        load_u16x16(&av)
    }
}

/// Locates the first out-of-bounds lane in 16-lane `lanes` for [`PartitionEvalError::OobIndex`].
#[cold]
#[inline(never)]
fn find_first_oob_eval_16(lanes: [u32; 16], limit: usize) -> PartitionEvalError {
    for rid in lanes {
        if (rid as usize) >= limit {
            return PartitionEvalError::OobIndex(rid);
        }
    }
    PartitionEvalError::OobIndex(lanes[0])
}

/// Locates the first out-of-bounds lane in 16-lane `lanes` for structured [`ArborError`].
#[cold]
#[inline(never)]
fn find_first_oob_error_16(lanes: [u32; 16], limit: usize) -> ArborError {
    for rid in lanes {
        if (rid as usize) >= limit {
            return oob_index_error(rid, limit);
        }
    }
    oob_index_error(lanes[0], limit)
}

/// Locates the first invalid `u8` bin in 16-lane `bytes` (`>= limit_bins`).
#[cold]
#[inline(never)]
fn find_first_invalid_u8_16(bytes: [u8; 16], limit_bins: u16) -> PartitionEvalError {
    for b in bytes {
        if u16::from(b) >= limit_bins {
            return PartitionEvalError::InvalidBin {
                bin: u16::from(b),
                limit: limit_bins,
            };
        }
    }
    PartitionEvalError::InvalidBin {
        bin: u16::from(bytes[0]),
        limit: limit_bins,
    }
}

/// Locates the first invalid `u16` bin in 16-lane `bins16` (`>= limit_bins`).
#[cold]
#[inline(never)]
fn find_first_invalid_u16_16(bins16: [u16; 16], limit_bins: u16) -> PartitionEvalError {
    for b in bins16 {
        if b >= limit_bins {
            return PartitionEvalError::InvalidBin {
                bin: b,
                limit: limit_bins,
            };
        }
    }
    PartitionEvalError::InvalidBin {
        bin: bins16[0],
        limit: limit_bins,
    }
}

/// Loads 16 `u32` indices into a ZMM register and proves unsigned `lanes[k] < limit` across all 16 lanes.
#[inline]
#[target_feature(enable = "avx512f,avx512dq,avx512vl,avx512bw")]
fn checked_load_16_indices_avx512(
    lanes: [u32; 16],
    limit: usize,
) -> core::result::Result<__m512i, PartitionEvalError> {
    let v_idx = load_u32x16(&lanes);
    if let Ok(limit_u32) = u32::try_from(limit) {
        let k_ok = cmplt_epu32_mask_512(v_idx, _mm512_set1_epi32(limit_u32 as i32));
        if k_ok != 0xFFFF {
            return Err(find_first_oob_eval_16(lanes, limit));
        }
    }
    Ok(v_idx)
}

/// Loads 16 `u32` indices, proves `lanes[k] < bins.len()`, and packs 16 bin bytes directly
/// into an XMM register via two 64-bit GPRs (zero stack STLF stalls, zero OOB reads).
#[inline]
#[target_feature(enable = "avx512f,avx512dq,avx512vl,avx512bw")]
#[allow(unsafe_code)]
fn checked_load_and_gather_16_bins_u8_avx512(
    bins: &[u8],
    lanes: [u32; 16],
) -> core::result::Result<(__m512i, __m128i, [u8; 16]), PartitionEvalError> {
    let v_idx = checked_load_16_indices_avx512(lanes, bins.len())?;
    let mut out = [0u8; 16];
    let mut lo = 0u64;
    let mut hi = 0u64;
    let mut k = 0usize;
    while k < 8 {
        let idx_lo = lanes[k] as usize;
        // SAFETY: `checked_load_16_indices_avx512` just proved unsigned `lanes[k] < bins.len()`
        // for all `k in 0..16`, so `idx_lo < bins.len()` is strictly in bounds.
        let b_lo = unsafe { *bins.get_unchecked(idx_lo) };
        out[k] = b_lo;
        lo |= u64::from(b_lo) << (k * 8);

        let idx_hi = lanes[8 + k] as usize;
        // SAFETY: `checked_load_16_indices_avx512` just proved unsigned `lanes[8 + k] < bins.len()`
        // for all `k in 0..8`, so `idx_hi < bins.len()` is strictly in bounds.
        let b_hi = unsafe { *bins.get_unchecked(idx_hi) };
        out[8 + k] = b_hi;
        hi |= u64::from(b_hi) << (k * 8);
        k += 1;
    }
    Ok((v_idx, _mm_set_epi64x(hi as i64, lo as i64), out))
}

/// Loads 16 `u32` indices, proves `lanes[k] < bins.len()`, and gathers 16 `u16` bins.
#[inline]
#[target_feature(enable = "avx512f,avx512dq,avx512vl,avx512bw")]
#[allow(unsafe_code)]
fn checked_load_and_gather_16_bins_u16_avx512(
    bins: &[u16],
    lanes: [u32; 16],
) -> core::result::Result<(__m512i, [u16; 16]), PartitionEvalError> {
    let v_idx = checked_load_16_indices_avx512(lanes, bins.len())?;
    let mut out = [0u16; 16];
    let mut k = 0usize;
    while k < 16 {
        let idx = lanes[k] as usize;
        // SAFETY: `checked_load_16_indices_avx512` just proved unsigned `lanes[k] < bins.len()`
        // for all `k in 0..16`, so `idx < bins.len()` is strictly in bounds.
        let val = unsafe { *bins.get_unchecked(idx) };
        out[k] = val;
        k += 1;
    }
    Ok((v_idx, out))
}

/// Loads 16 `u32` indices, proves `lanes[k] < num_rows`, and unpacks 16 4-bit nibbles.
#[inline]
#[target_feature(enable = "avx512f,avx512dq,avx512vl,avx512bw")]
#[allow(unsafe_code)]
fn checked_load_and_unpack_16_nibbles_avx512(
    packed_bins: &[u8],
    num_rows: usize,
    lanes: [u32; 16],
) -> core::result::Result<(__m512i, [u8; 16]), PartitionEvalError> {
    assert!(
        packed_bins.len() >= num_rows.div_ceil(2),
        "DenseU4 packed_bins length insufficient for num_rows"
    );
    let v_idx = checked_load_16_indices_avx512(lanes, num_rows)?;
    let mut nibbles = [0u8; 16];
    let mut k = 0usize;
    while k < 16 {
        let r = lanes[k] as usize;
        let byte_idx = r >> 1;
        // SAFETY: `checked_load_16_indices_avx512` proved `r < num_rows`, and the assert above
        // proved `packed_bins.len() >= num_rows.div_ceil(2)`, so `r >> 1 < packed_bins.len()`.
        let packed = unsafe { *packed_bins.get_unchecked(byte_idx) };
        nibbles[k] = (packed >> ((r & 1) << 2)) & 0x0F;
        k += 1;
    }
    Ok((v_idx, nibbles))
}

/// Evaluates 16-bit `left_mask` (`__mmask16`) for 16 packed `u8` bins in `v_bins`.
#[inline]
#[target_feature(enable = "avx512f,avx512dq,avx512vl,avx512bw")]
fn numerical_16_mask_u8<const MISSING_MODE: u8>(
    v_bins: __m128i,
    v_th: __m128i,
    v_miss: __m128i,
) -> __mmask16 {
    let k_le = cmple_epu8_mask_128(v_bins, v_th);
    match MISSING_MODE {
        MISSING_NONE => k_le,
        MISSING_FORCE_LEFT => k_le | cmpeq_epi8_mask_128(v_bins, v_miss),
        MISSING_FORCE_RIGHT => k_le & !cmpeq_epi8_mask_128(v_bins, v_miss),
        _ => unreachable!(),
    }
}

/// Evaluates 16-bit `left_mask` (`__mmask16`) for 16 validated `u16` bins in `vb`.
#[inline]
#[target_feature(enable = "avx512f,avx512dq,avx512vl,avx512bw")]
fn numerical_16_mask_u16<const MISSING_MODE: u8>(
    vb: __m256i,
    v_th: __m256i,
    v_miss: __m256i,
) -> __mmask16 {
    let k_le = cmple_epu16_mask_256(vb, v_th);
    match MISSING_MODE {
        MISSING_NONE => k_le,
        MISSING_FORCE_LEFT => k_le | cmpeq_epi16_mask_256(vb, v_miss),
        MISSING_FORCE_RIGHT => k_le & !cmpeq_epi16_mask_256(vb, v_miss),
        _ => unreachable!(),
    }
}

/// Register-only `VPCOMPRESSD` + 100% unmasked 64-byte stores for 16 `u32` sample indices.
#[inline]
#[target_feature(enable = "avx512f,avx512dq,avx512vl,avx512bw")]
fn compress_store_16_avx512(
    v_idx: __m512i,
    left_mask: __mmask16,
    left_dst: &mut [u32; 16],
    right_dst: &mut [u32; 16],
) {
    let v_left = maskz_compress_epi32_512(left_mask, v_idx);
    store_u32x16(left_dst, v_left);
    let v_right = maskz_compress_epi32_512(!left_mask, v_idx);
    store_u32x16(right_dst, v_right);
}

/// Writes `dst[0..k]` (`0 <= k < 16`) from the low `k` compressed lanes of `v` using 100%
/// unmasked `256b (8 u32) -> 128b (4 u32) -> 16B stack [u32; 4] (0..3)` stores (zero masked
/// stores, zero writes past `dst.len() == k`).
#[inline]
#[target_feature(enable = "avx512f,avx512dq,avx512vl,avx512bw")]
fn store_u32_prefix_unmasked(dst: &mut [u32], v: __m512i) {
    let k = dst.len();
    debug_assert!(k < 16);
    if k == 0 {
        return;
    }
    let mut off = 0usize;
    let rem256 = if k >= 8 {
        store_u32x8(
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
        store_u32x4(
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
        let mut tmp4 = [0u32; 4];
        store_u32x4(&mut tmp4, rem128);
        dst[off..off + tail].copy_from_slice(&tmp4[..tail]);
    }
}

/// Monomorphized numerical single-pass in-place-left / scratch-right AVX-512 kernel (`DenseU8`).
#[target_feature(enable = "avx512f,avx512dq,avx512vl,avx512bw")]
fn partition_dense_u8_inplace_left_numerical_avx512<const MISSING_MODE: u8>(
    active: &mut [u32],
    right_scratch: &mut [u32],
    bins: &[u8],
    threshold: u8,
    missing_byte: u8,
    lut: &[u64; 4],
) -> Result<(usize, usize)> {
    let num_rows = bins.len();
    let v_th = _mm_set1_epi8(threshold as i8);
    let v_miss = _mm_set1_epi8(missing_byte as i8);

    let cnt = active.len();
    let mut i = 0usize;
    let mut n_left = 0usize;
    let mut n_right = 0usize;

    while let Some(&lanes) = active[i..].first_chunk::<16>() {
        let (v_idx, v_bins, _) = checked_load_and_gather_16_bins_u8_avx512(bins, lanes)
            .map_err(|_| find_first_oob_error_16(lanes, num_rows))?;
        let left_mask = numerical_16_mask_u8::<MISSING_MODE>(v_bins, v_th, v_miss);

        if let (Some(left_dst), Some(right_dst)) = (
            active[n_left..].first_chunk_mut::<16>(),
            right_scratch[n_right..].first_chunk_mut::<16>(),
        ) {
            compress_store_16_avx512(v_idx, left_mask, left_dst, right_dst);
        } else {
            return Err(ArborError::ShapeMismatch {
                context: "DataPartition::avx512",
                expected: cnt,
                actual: right_scratch.len(),
            });
        }

        let k_left = left_mask.count_ones() as usize;
        n_left += k_left;
        n_right += 16 - k_left;
        i += 16;
    }

    while i < cnt {
        let rid = active[i];
        let Some(&b) = bins.get(rid as usize) else {
            return Err(oob_index_error(rid, num_rows));
        };
        let go_left = ((lut[(b >> 6) as usize] >> (b & 63)) & 1) as usize;
        active[n_left] = rid;
        right_scratch[n_right] = rid;
        n_left += go_left;
        n_right += 1 - go_left;
        i += 1;
    }

    Ok((n_left, n_right))
}

/// Categorical bitset single-pass in-place-left / scratch-right AVX-512 kernel (`DenseU8`).
#[target_feature(enable = "avx512f,avx512dq,avx512vl,avx512bw")]
fn partition_dense_u8_inplace_left_cat_avx512(
    active: &mut [u32],
    right_scratch: &mut [u32],
    bins: &[u8],
    lut: &[u64; 4],
) -> Result<(usize, usize)> {
    let num_rows = bins.len();
    let v_lut = U8BitsetLutAvx2::from_u64x4(lut);
    let cnt = active.len();
    let mut i = 0usize;
    let mut n_left = 0usize;
    let mut n_right = 0usize;

    while let Some(&lanes) = active[i..].first_chunk::<16>() {
        let (v_idx, v_bins, _) = checked_load_and_gather_16_bins_u8_avx512(bins, lanes)
            .map_err(|_| find_first_oob_error_16(lanes, num_rows))?;
        let left_mask = v_lut.eval_16_bins_avx512(v_bins);

        if let (Some(left_dst), Some(right_dst)) = (
            active[n_left..].first_chunk_mut::<16>(),
            right_scratch[n_right..].first_chunk_mut::<16>(),
        ) {
            compress_store_16_avx512(v_idx, left_mask, left_dst, right_dst);
        } else {
            return Err(ArborError::ShapeMismatch {
                context: "DataPartition::avx512",
                expected: cnt,
                actual: right_scratch.len(),
            });
        }

        let k_left = left_mask.count_ones() as usize;
        n_left += k_left;
        n_right += 16 - k_left;
        i += 16;
    }

    while i < cnt {
        let rid = active[i];
        let Some(&b) = bins.get(rid as usize) else {
            return Err(oob_index_error(rid, num_rows));
        };
        let go_left = ((lut[(b >> 6) as usize] >> (b & 63)) & 1) as usize;
        active[n_left] = rid;
        right_scratch[n_right] = rid;
        n_left += go_left;
        n_right += 1 - go_left;
        i += 1;
    }

    Ok((n_left, n_right))
}

#[target_feature(enable = "avx512f,avx512dq,avx512vl,avx512bw")]
fn partition_dense_u8_inplace_left_avx512_inner(
    active: &mut [u32],
    right_scratch: &mut [u32],
    bins: &[u8],
    decision: SplitDecision<'_>,
) -> Result<(usize, usize)> {
    let lut = decision.build_u8_lut();
    match decision.kind {
        SplitKind::Numerical { threshold } => {
            let th_u8 = threshold.min(255) as u8;
            let (mode, mb_u8) =
                classify_numerical_missing(th_u8, decision.missing_bin, decision.default_left);
            match mode {
                MISSING_NONE => partition_dense_u8_inplace_left_numerical_avx512::<MISSING_NONE>(
                    active,
                    right_scratch,
                    bins,
                    th_u8,
                    mb_u8,
                    &lut,
                ),
                MISSING_FORCE_LEFT => partition_dense_u8_inplace_left_numerical_avx512::<
                    MISSING_FORCE_LEFT,
                >(
                    active, right_scratch, bins, th_u8, mb_u8, &lut
                ),
                _ => partition_dense_u8_inplace_left_numerical_avx512::<MISSING_FORCE_RIGHT>(
                    active,
                    right_scratch,
                    bins,
                    th_u8,
                    mb_u8,
                    &lut,
                ),
            }
        }
        SplitKind::CategoricalBitset { .. } => {
            partition_dense_u8_inplace_left_cat_avx512(active, right_scratch, bins, &lut)
        }
    }
}

/// Monomorphized Pass-1 decision bitmap evaluation for numerical `DenseU8` (`<= 512` rows).
#[target_feature(enable = "avx512f,avx512dq,avx512vl,avx512bw")]
fn eval_dense_u8_block_numerical_avx512<const MISSING_MODE: u8>(
    indices: &[u32],
    bins: &[u8],
    threshold: u8,
    missing_byte: u8,
    lut: &[u64; 4],
) -> core::result::Result<([u64; 8], u16), PartitionEvalError> {
    let v_th = _mm_set1_epi8(threshold as i8);
    let v_miss = _mm_set1_epi8(missing_byte as i8);

    let mut words = [0u64; 8];
    let mut left_count = 0u32;

    for (w_idx, chunk) in indices.chunks(64).enumerate() {
        let mut word = 0u64;
        let mut pos = 0usize;
        while let Some(&lanes) = chunk[pos..].first_chunk::<16>() {
            let (_, v_bins, _) = checked_load_and_gather_16_bins_u8_avx512(bins, lanes)?;
            let left_mask = numerical_16_mask_u8::<MISSING_MODE>(v_bins, v_th, v_miss);
            word |= u64::from(left_mask) << pos;
            pos += 16;
        }
        while pos < chunk.len() {
            let rid = chunk[pos];
            let Some(&b) = bins.get(rid as usize) else {
                return Err(PartitionEvalError::OobIndex(rid));
            };
            let go_left = (lut[(b >> 6) as usize] >> (b & 63)) & 1;
            word |= go_left << pos;
            pos += 1;
        }
        words[w_idx] = word;
        left_count += word.count_ones();
    }

    Ok((words, left_count as u16))
}

/// Pass-1 decision bitmap evaluation for categorical `DenseU8` (`<= 512` rows).
#[target_feature(enable = "avx512f,avx512dq,avx512vl,avx512bw")]
fn eval_dense_u8_block_cat_avx512(
    indices: &[u32],
    bins: &[u8],
    lut: &[u64; 4],
) -> core::result::Result<([u64; 8], u16), PartitionEvalError> {
    let v_lut = U8BitsetLutAvx2::from_u64x4(lut);
    let mut words = [0u64; 8];
    let mut left_count = 0u32;

    for (w_idx, chunk) in indices.chunks(64).enumerate() {
        let mut word = 0u64;
        let mut pos = 0usize;
        while let Some(&lanes) = chunk[pos..].first_chunk::<16>() {
            let (_, v_bins, _) = checked_load_and_gather_16_bins_u8_avx512(bins, lanes)?;
            let left_mask = v_lut.eval_16_bins_avx512(v_bins);
            word |= u64::from(left_mask) << pos;
            pos += 16;
        }
        while pos < chunk.len() {
            let rid = chunk[pos];
            let Some(&b) = bins.get(rid as usize) else {
                return Err(PartitionEvalError::OobIndex(rid));
            };
            let go_left = (lut[(b >> 6) as usize] >> (b & 63)) & 1;
            word |= go_left << pos;
            pos += 1;
        }
        words[w_idx] = word;
        left_count += word.count_ones();
    }

    Ok((words, left_count as u16))
}

#[target_feature(enable = "avx512f,avx512dq,avx512vl,avx512bw")]
fn eval_dense_u8_block_avx512_inner(
    indices: &[u32],
    bins: &[u8],
    decision: SplitDecision<'_>,
    lut: &[u64; 4],
) -> core::result::Result<([u64; 8], u16), PartitionEvalError> {
    match decision.kind {
        SplitKind::Numerical { threshold } => {
            let th_u8 = threshold.min(255) as u8;
            let (mode, mb_u8) =
                classify_numerical_missing(th_u8, decision.missing_bin, decision.default_left);
            match mode {
                MISSING_NONE => eval_dense_u8_block_numerical_avx512::<MISSING_NONE>(
                    indices, bins, th_u8, mb_u8, lut,
                ),
                MISSING_FORCE_LEFT => eval_dense_u8_block_numerical_avx512::<MISSING_FORCE_LEFT>(
                    indices, bins, th_u8, mb_u8, lut,
                ),
                _ => eval_dense_u8_block_numerical_avx512::<MISSING_FORCE_RIGHT>(
                    indices, bins, th_u8, mb_u8, lut,
                ),
            }
        }
        SplitKind::CategoricalBitset { .. } => eval_dense_u8_block_cat_avx512(indices, bins, lut),
    }
}

/// Single-pass 16-wide AVX-512 partition kernel for `DenseU4`.
#[target_feature(enable = "avx512f,avx512dq,avx512vl,avx512bw")]
fn partition_dense_u4_inplace_left_avx512_inner(
    active: &mut [u32],
    right_scratch: &mut [u32],
    num_rows: usize,
    packed_bins: &[u8],
    num_bins: u16,
    decision: SplitDecision<'_>,
) -> Result<(usize, usize)> {
    let (lut_lo, lut_hi, lut16) = build_u4_shuffle_lut(num_bins, decision);
    let v_shuf_lut = _mm_set_epi64x(lut_hi, lut_lo);
    let v_max_valid = _mm_set1_epi8((num_bins - 1) as i8);
    let check_bins = num_bins < 16;

    let cnt = active.len();
    let mut i = 0usize;
    let mut n_left = 0usize;
    let mut n_right = 0usize;

    while let Some(&lanes) = active[i..].first_chunk::<16>() {
        let (v_idx, nibbles) =
            checked_load_and_unpack_16_nibbles_avx512(packed_bins, num_rows, lanes)
                .map_err(|e| e.into_arbor_error(num_rows))?;
        let v_bins = pack_u8x16(nibbles);
        if check_bins && cmple_epu8_mask_128(v_bins, v_max_valid) != 0xFFFF {
            return Err(find_first_invalid_u8_16(nibbles, num_bins).into_arbor_error(num_rows));
        }
        let v_dec = _mm_shuffle_epi8(v_shuf_lut, v_bins);
        let left_mask = (_mm_movemask_epi8(v_dec) as u32) as __mmask16;

        if let (Some(left_dst), Some(right_dst)) = (
            active[n_left..].first_chunk_mut::<16>(),
            right_scratch[n_right..].first_chunk_mut::<16>(),
        ) {
            compress_store_16_avx512(v_idx, left_mask, left_dst, right_dst);
        } else {
            return Err(ArborError::ShapeMismatch {
                context: "DataPartition::avx512",
                expected: cnt,
                actual: right_scratch.len(),
            });
        }
        let k_left = left_mask.count_ones() as usize;
        n_left += k_left;
        n_right += 16 - k_left;
        i += 16;
    }

    while i < cnt {
        let rid = active[i];
        let r = rid as usize;
        if r >= num_rows {
            return Err(oob_index_error(rid, num_rows));
        }
        let b = (packed_bins[r >> 1] >> ((r & 1) << 2)) & 0x0F;
        if check_bins && u16::from(b) >= num_bins {
            return Err(PartitionEvalError::InvalidBin {
                bin: u16::from(b),
                limit: num_bins,
            }
            .into_arbor_error(num_rows));
        }
        let go_left = usize::from((lut16 >> b) & 1);
        active[n_left] = rid;
        right_scratch[n_right] = rid;
        n_left += go_left;
        n_right += 1 - go_left;
        i += 1;
    }

    Ok((n_left, n_right))
}

/// Pass-1 16-wide AVX-512 decision bitmap evaluation for `DenseU4`.
#[target_feature(enable = "avx512f,avx512dq,avx512vl,avx512bw")]
fn eval_dense_u4_block_avx512_inner(
    indices: &[u32],
    num_rows: usize,
    packed_bins: &[u8],
    num_bins: u16,
    decision: SplitDecision<'_>,
) -> core::result::Result<([u64; 8], u16), PartitionEvalError> {
    let (lut_lo, lut_hi, lut16) = build_u4_shuffle_lut(num_bins, decision);
    let v_shuf_lut = _mm_set_epi64x(lut_hi, lut_lo);
    let v_max_valid = _mm_set1_epi8((num_bins - 1) as i8);
    let check_bins = num_bins < 16;

    let mut words = [0u64; 8];
    let mut left_count = 0u32;

    for (w_idx, chunk) in indices.chunks(64).enumerate() {
        let mut word = 0u64;
        let mut pos = 0usize;
        while let Some(&lanes) = chunk[pos..].first_chunk::<16>() {
            let (_, nibbles) =
                checked_load_and_unpack_16_nibbles_avx512(packed_bins, num_rows, lanes)?;
            let v_bins = pack_u8x16(nibbles);
            if check_bins && cmple_epu8_mask_128(v_bins, v_max_valid) != 0xFFFF {
                return Err(find_first_invalid_u8_16(nibbles, num_bins));
            }
            let v_dec = _mm_shuffle_epi8(v_shuf_lut, v_bins);
            let left_mask = (_mm_movemask_epi8(v_dec) as u32) as __mmask16;
            word |= u64::from(left_mask) << pos;
            pos += 16;
        }
        while pos < chunk.len() {
            let rid = chunk[pos];
            let r = rid as usize;
            if r >= num_rows {
                return Err(PartitionEvalError::OobIndex(rid));
            }
            let b = (packed_bins[r >> 1] >> ((r & 1) << 2)) & 0x0F;
            if check_bins && u16::from(b) >= num_bins {
                return Err(PartitionEvalError::InvalidBin {
                    bin: u16::from(b),
                    limit: num_bins,
                });
            }
            word |= u64::from((lut16 >> b) & 1) << pos;
            pos += 1;
        }
        words[w_idx] = word;
        left_count += word.count_ones();
    }

    Ok((words, left_count as u16))
}

/// Single-pass 16-wide AVX-512 partition kernel for `BundledDenseU8`.
#[target_feature(enable = "avx512f,avx512dq,avx512vl,avx512bw")]
fn partition_bundled_dense_u8_inplace_left_avx512_inner(
    active: &mut [u32],
    right_scratch: &mut [u32],
    bins: &[u8],
    lut: &[u64; 4],
    total_bundle_bins: u16,
) -> Result<(usize, usize)> {
    let num_rows = bins.len();
    let v_lut = U8BitsetLutAvx2::from_u64x4(lut);
    let check_bins = total_bundle_bins < 256;
    let v_max_valid = _mm_set1_epi8((total_bundle_bins.saturating_sub(1)) as i8);

    let cnt = active.len();
    let mut i = 0usize;
    let mut n_left = 0usize;
    let mut n_right = 0usize;

    while let Some(&lanes) = active[i..].first_chunk::<16>() {
        let (v_idx, v_bins, bytes) = checked_load_and_gather_16_bins_u8_avx512(bins, lanes)
            .map_err(|_| find_first_oob_error_16(lanes, num_rows))?;
        if check_bins && cmple_epu8_mask_128(v_bins, v_max_valid) != 0xFFFF {
            return Err(
                find_first_invalid_u8_16(bytes, total_bundle_bins).into_arbor_error(num_rows)
            );
        }
        let left_mask = v_lut.eval_16_bins_avx512(v_bins);

        if let (Some(left_dst), Some(right_dst)) = (
            active[n_left..].first_chunk_mut::<16>(),
            right_scratch[n_right..].first_chunk_mut::<16>(),
        ) {
            compress_store_16_avx512(v_idx, left_mask, left_dst, right_dst);
        } else {
            return Err(ArborError::ShapeMismatch {
                context: "DataPartition::avx512",
                expected: cnt,
                actual: right_scratch.len(),
            });
        }
        let k_left = left_mask.count_ones() as usize;
        n_left += k_left;
        n_right += 16 - k_left;
        i += 16;
    }

    while i < cnt {
        let rid = active[i];
        let Some(&b) = bins.get(rid as usize) else {
            return Err(oob_index_error(rid, num_rows));
        };
        if check_bins && u16::from(b) >= total_bundle_bins {
            return Err(PartitionEvalError::InvalidBin {
                bin: u16::from(b),
                limit: total_bundle_bins,
            }
            .into_arbor_error(num_rows));
        }
        let go_left = ((lut[(b >> 6) as usize] >> (b & 63)) & 1) as usize;
        active[n_left] = rid;
        right_scratch[n_right] = rid;
        n_left += go_left;
        n_right += 1 - go_left;
        i += 1;
    }

    Ok((n_left, n_right))
}

/// Pass-1 16-wide AVX-512 decision bitmap evaluation for `BundledDenseU8`.
#[target_feature(enable = "avx512f,avx512dq,avx512vl,avx512bw")]
fn eval_bundled_dense_u8_block_avx512_inner(
    indices: &[u32],
    bins: &[u8],
    lut: &[u64; 4],
    total_bundle_bins: u16,
) -> core::result::Result<([u64; 8], u16), PartitionEvalError> {
    let v_lut = U8BitsetLutAvx2::from_u64x4(lut);
    let check_bins = total_bundle_bins < 256;
    let v_max_valid = _mm_set1_epi8((total_bundle_bins.saturating_sub(1)) as i8);
    let mut words = [0u64; 8];
    let mut left_count = 0u32;

    for (w_idx, chunk) in indices.chunks(64).enumerate() {
        let mut word = 0u64;
        let mut pos = 0usize;
        while let Some(&lanes) = chunk[pos..].first_chunk::<16>() {
            let (_, v_bins, bytes) = checked_load_and_gather_16_bins_u8_avx512(bins, lanes)?;
            if check_bins && cmple_epu8_mask_128(v_bins, v_max_valid) != 0xFFFF {
                return Err(find_first_invalid_u8_16(bytes, total_bundle_bins));
            }
            let left_mask = v_lut.eval_16_bins_avx512(v_bins);
            word |= u64::from(left_mask) << pos;
            pos += 16;
        }
        while pos < chunk.len() {
            let rid = chunk[pos];
            let Some(&b) = bins.get(rid as usize) else {
                return Err(PartitionEvalError::OobIndex(rid));
            };
            if check_bins && u16::from(b) >= total_bundle_bins {
                return Err(PartitionEvalError::InvalidBin {
                    bin: u16::from(b),
                    limit: total_bundle_bins,
                });
            }
            let go_left = (lut[(b >> 6) as usize] >> (b & 63)) & 1;
            word |= go_left << pos;
            pos += 1;
        }
        words[w_idx] = word;
        left_count += word.count_ones();
    }

    Ok((words, left_count as u16))
}

/// Monomorphized numerical single-pass 16-wide AVX-512 partition kernel (`DenseU16`).
#[target_feature(enable = "avx512f,avx512dq,avx512vl,avx512bw")]
fn partition_dense_u16_inplace_left_numerical_avx512<const MISSING_MODE: u8>(
    active: &mut [u32],
    right_scratch: &mut [u32],
    bins: &[u16],
    num_bins: u16,
    threshold: u16,
    missing_val: u16,
    decision: SplitDecision<'_>,
) -> Result<(usize, usize)> {
    let num_rows = bins.len();
    let v_max_valid = _mm256_set1_epi16((num_bins - 1) as i16);
    let v_th = _mm256_set1_epi16(threshold as i16);
    let v_miss = _mm256_set1_epi16(missing_val as i16);

    let cnt = active.len();
    let mut i = 0usize;
    let mut n_left = 0usize;
    let mut n_right = 0usize;

    while let Some(&lanes) = active[i..].first_chunk::<16>() {
        let (v_idx, b16) = checked_load_and_gather_16_bins_u16_avx512(bins, lanes)
            .map_err(|e| e.into_arbor_error(num_rows))?;
        let vb = pack_u16x16(b16);
        if cmple_epu16_mask_256(vb, v_max_valid) != 0xFFFF {
            return Err(find_first_invalid_u16_16(b16, num_bins).into_arbor_error(num_rows));
        }
        let left_mask = numerical_16_mask_u16::<MISSING_MODE>(vb, v_th, v_miss);

        if let (Some(left_dst), Some(right_dst)) = (
            active[n_left..].first_chunk_mut::<16>(),
            right_scratch[n_right..].first_chunk_mut::<16>(),
        ) {
            compress_store_16_avx512(v_idx, left_mask, left_dst, right_dst);
        } else {
            return Err(ArborError::ShapeMismatch {
                context: "DataPartition::avx512",
                expected: cnt,
                actual: right_scratch.len(),
            });
        }
        let k_left = left_mask.count_ones() as usize;
        n_left += k_left;
        n_right += 16 - k_left;
        i += 16;
    }

    while i < cnt {
        let rid = active[i];
        let Some(&b) = bins.get(rid as usize) else {
            return Err(oob_index_error(rid, num_rows));
        };
        if b >= num_bins {
            return Err(PartitionEvalError::InvalidBin {
                bin: b,
                limit: num_bins,
            }
            .into_arbor_error(num_rows));
        }
        let go_left = usize::from(decision.eval_bin(b));
        active[n_left] = rid;
        right_scratch[n_right] = rid;
        n_left += go_left;
        n_right += 1 - go_left;
        i += 1;
    }

    Ok((n_left, n_right))
}

/// Generic 16-wide AVX-512 compress-scatter kernel for `DenseU16` / `BundledDenseU16` categorical.
#[target_feature(enable = "avx512f,avx512dq,avx512vl,avx512bw")]
fn partition_dense_u16_inplace_left_eval_avx512<F>(
    active: &mut [u32],
    right_scratch: &mut [u32],
    bins: &[u16],
    limit_bins: u16,
    eval_bin: F,
) -> Result<(usize, usize)>
where
    F: Fn(u16) -> bool,
{
    let num_rows = bins.len();
    let v_max_valid = _mm256_set1_epi16((limit_bins - 1) as i16);
    let cnt = active.len();
    let mut i = 0usize;
    let mut n_left = 0usize;
    let mut n_right = 0usize;

    while let Some(&lanes) = active[i..].first_chunk::<16>() {
        let (v_idx, b16) = checked_load_and_gather_16_bins_u16_avx512(bins, lanes)
            .map_err(|e| e.into_arbor_error(num_rows))?;
        let vb = pack_u16x16(b16);
        if cmple_epu16_mask_256(vb, v_max_valid) != 0xFFFF {
            return Err(find_first_invalid_u16_16(b16, limit_bins).into_arbor_error(num_rows));
        }
        let mut left_mask: __mmask16 = 0;
        for (k, b) in b16.into_iter().enumerate() {
            left_mask |= (u16::from(eval_bin(b))) << k;
        }
        if let (Some(left_dst), Some(right_dst)) = (
            active[n_left..].first_chunk_mut::<16>(),
            right_scratch[n_right..].first_chunk_mut::<16>(),
        ) {
            compress_store_16_avx512(v_idx, left_mask, left_dst, right_dst);
        } else {
            return Err(ArborError::ShapeMismatch {
                context: "DataPartition::avx512",
                expected: cnt,
                actual: right_scratch.len(),
            });
        }
        let k_left = left_mask.count_ones() as usize;
        n_left += k_left;
        n_right += 16 - k_left;
        i += 16;
    }

    while i < cnt {
        let rid = active[i];
        let Some(&b) = bins.get(rid as usize) else {
            return Err(oob_index_error(rid, num_rows));
        };
        if b >= limit_bins {
            return Err(PartitionEvalError::InvalidBin {
                bin: b,
                limit: limit_bins,
            }
            .into_arbor_error(num_rows));
        }
        let go_left = usize::from(eval_bin(b));
        active[n_left] = rid;
        right_scratch[n_right] = rid;
        n_left += go_left;
        n_right += 1 - go_left;
        i += 1;
    }

    Ok((n_left, n_right))
}

#[target_feature(enable = "avx512f,avx512dq,avx512vl,avx512bw")]
fn partition_dense_u16_inplace_left_avx512_inner(
    active: &mut [u32],
    right_scratch: &mut [u32],
    bins: &[u16],
    num_bins: u16,
    decision: SplitDecision<'_>,
) -> Result<(usize, usize)> {
    match decision.kind {
        SplitKind::Numerical { threshold } => {
            let (mode, mb) = classify_numerical_missing_u16(
                threshold,
                decision.missing_bin,
                decision.default_left,
            );
            match mode {
                MISSING_NONE => partition_dense_u16_inplace_left_numerical_avx512::<MISSING_NONE>(
                    active,
                    right_scratch,
                    bins,
                    num_bins,
                    threshold,
                    mb,
                    decision,
                ),
                MISSING_FORCE_LEFT => {
                    partition_dense_u16_inplace_left_numerical_avx512::<MISSING_FORCE_LEFT>(
                        active,
                        right_scratch,
                        bins,
                        num_bins,
                        threshold,
                        mb,
                        decision,
                    )
                }
                _ => partition_dense_u16_inplace_left_numerical_avx512::<MISSING_FORCE_RIGHT>(
                    active,
                    right_scratch,
                    bins,
                    num_bins,
                    threshold,
                    mb,
                    decision,
                ),
            }
        }
        SplitKind::CategoricalBitset { .. } => partition_dense_u16_inplace_left_eval_avx512(
            active,
            right_scratch,
            bins,
            num_bins,
            |b| decision.eval_bin(b),
        ),
    }
}

/// Vectorized 16-lane `BundledSubFeatureWindow::decode_bin` in `__m256i`.
#[inline]
#[target_feature(enable = "avx512f,avx512dq,avx512vl,avx512bw")]
fn decode_bundled_u16x16_avx512(
    vb: __m256i,
    v_bin_offset: __m256i,
    v_span: __m256i,
    v_mfb: __m256i,
    v_one: __m256i,
) -> __m256i {
    let v_rel = _mm256_sub_epi16(vb, v_bin_offset);
    let k_in_span = !cmple_epu16_mask_256(v_span, v_rel);
    let k_ge_mfb = cmple_epu16_mask_256(v_mfb, v_rel);
    let v_rel_adj = mask_add_epi16_256(v_rel, k_ge_mfb, v_rel, v_one);
    mask_blend_epi16_256(k_in_span, v_mfb, v_rel_adj)
}

/// Vectorized 16-wide numerical single-pass AVX-512 partition kernel for `BundledDenseU16`.
#[target_feature(enable = "avx512f,avx512dq,avx512vl,avx512bw")]
#[allow(clippy::too_many_arguments)]
fn partition_bundled_dense_u16_inplace_left_numerical_avx512<const MISSING_MODE: u8>(
    active: &mut [u32],
    right_scratch: &mut [u32],
    bins: &[u16],
    window: BundledSubFeatureWindow,
    threshold: u16,
    missing_val: u16,
    decision: SplitDecision<'_>,
) -> Result<(usize, usize)> {
    let num_rows = bins.len();
    let limit_bins = window.total_bundle_bins;
    let v_max_valid = _mm256_set1_epi16((limit_bins - 1) as i16);
    let v_bin_offset = _mm256_set1_epi16(window.bin_offset as i16);
    let v_span = _mm256_set1_epi16(window.num_bins.saturating_sub(1) as i16);
    let v_mfb = _mm256_set1_epi16(window.most_freq_bin as i16);
    let v_one = _mm256_set1_epi16(1);
    let v_th = _mm256_set1_epi16(threshold as i16);
    let v_miss = _mm256_set1_epi16(missing_val as i16);

    let cnt = active.len();
    let mut i = 0usize;
    let mut n_left = 0usize;
    let mut n_right = 0usize;

    while let Some(&lanes) = active[i..].first_chunk::<16>() {
        let (v_idx, b16) = checked_load_and_gather_16_bins_u16_avx512(bins, lanes)
            .map_err(|e| e.into_arbor_error(num_rows))?;
        let vb = pack_u16x16(b16);
        if cmple_epu16_mask_256(vb, v_max_valid) != 0xFFFF {
            return Err(find_first_invalid_u16_16(b16, limit_bins).into_arbor_error(num_rows));
        }
        let v_dec = decode_bundled_u16x16_avx512(vb, v_bin_offset, v_span, v_mfb, v_one);
        let left_mask = numerical_16_mask_u16::<MISSING_MODE>(v_dec, v_th, v_miss);

        if let (Some(left_dst), Some(right_dst)) = (
            active[n_left..].first_chunk_mut::<16>(),
            right_scratch[n_right..].first_chunk_mut::<16>(),
        ) {
            compress_store_16_avx512(v_idx, left_mask, left_dst, right_dst);
        } else {
            return Err(ArborError::ShapeMismatch {
                context: "DataPartition::avx512",
                expected: cnt,
                actual: right_scratch.len(),
            });
        }
        let k_left = left_mask.count_ones() as usize;
        n_left += k_left;
        n_right += 16 - k_left;
        i += 16;
    }

    while i < cnt {
        let rid = active[i];
        let Some(&eb) = bins.get(rid as usize) else {
            return Err(oob_index_error(rid, num_rows));
        };
        if eb >= limit_bins {
            return Err(PartitionEvalError::InvalidBin {
                bin: eb,
                limit: limit_bins,
            }
            .into_arbor_error(num_rows));
        }
        let go_left = usize::from(decision.eval_bin(window.decode_bin(eb)));
        active[n_left] = rid;
        right_scratch[n_right] = rid;
        n_left += go_left;
        n_right += 1 - go_left;
        i += 1;
    }

    Ok((n_left, n_right))
}

#[target_feature(enable = "avx512f,avx512dq,avx512vl,avx512bw")]
fn partition_bundled_dense_u16_inplace_left_avx512_inner(
    active: &mut [u32],
    right_scratch: &mut [u32],
    bins: &[u16],
    window: BundledSubFeatureWindow,
    decision: SplitDecision<'_>,
) -> Result<(usize, usize)> {
    match decision.kind {
        SplitKind::Numerical { threshold } => {
            let (mode, mb) = classify_numerical_missing_u16(
                threshold,
                decision.missing_bin,
                decision.default_left,
            );
            match mode {
                MISSING_NONE => partition_bundled_dense_u16_inplace_left_numerical_avx512::<
                    MISSING_NONE,
                >(
                    active, right_scratch, bins, window, threshold, mb, decision
                ),
                MISSING_FORCE_LEFT => {
                    partition_bundled_dense_u16_inplace_left_numerical_avx512::<MISSING_FORCE_LEFT>(
                        active,
                        right_scratch,
                        bins,
                        window,
                        threshold,
                        mb,
                        decision,
                    )
                }
                _ => {
                    partition_bundled_dense_u16_inplace_left_numerical_avx512::<MISSING_FORCE_RIGHT>(
                        active,
                        right_scratch,
                        bins,
                        window,
                        threshold,
                        mb,
                        decision,
                    )
                }
            }
        }
        SplitKind::CategoricalBitset { .. } => partition_dense_u16_inplace_left_eval_avx512(
            active,
            right_scratch,
            bins,
            window.total_bundle_bins,
            |eb| decision.eval_bin(window.decode_bin(eb)),
        ),
    }
}

/// Monomorphized Pass-1 16-wide AVX-512 decision bitmap evaluation for numerical `DenseU16`.
#[target_feature(enable = "avx512f,avx512dq,avx512vl,avx512bw")]
fn eval_dense_u16_block_numerical_avx512<const MISSING_MODE: u8>(
    indices: &[u32],
    bins: &[u16],
    num_bins: u16,
    threshold: u16,
    missing_val: u16,
    decision: SplitDecision<'_>,
) -> core::result::Result<([u64; 8], u16), PartitionEvalError> {
    let v_max_valid = _mm256_set1_epi16((num_bins - 1) as i16);
    let v_th = _mm256_set1_epi16(threshold as i16);
    let v_miss = _mm256_set1_epi16(missing_val as i16);

    let mut words = [0u64; 8];
    let mut left_count = 0u32;

    for (w_idx, chunk) in indices.chunks(64).enumerate() {
        let mut word = 0u64;
        let mut pos = 0usize;
        while let Some(&lanes) = chunk[pos..].first_chunk::<16>() {
            let (_, b16) = checked_load_and_gather_16_bins_u16_avx512(bins, lanes)?;
            let vb = pack_u16x16(b16);
            if cmple_epu16_mask_256(vb, v_max_valid) != 0xFFFF {
                return Err(find_first_invalid_u16_16(b16, num_bins));
            }
            let left_mask = numerical_16_mask_u16::<MISSING_MODE>(vb, v_th, v_miss);
            word |= u64::from(left_mask) << pos;
            pos += 16;
        }
        while pos < chunk.len() {
            let rid = chunk[pos];
            let Some(&b) = bins.get(rid as usize) else {
                return Err(PartitionEvalError::OobIndex(rid));
            };
            if b >= num_bins {
                return Err(PartitionEvalError::InvalidBin {
                    bin: b,
                    limit: num_bins,
                });
            }
            word |= u64::from(decision.eval_bin(b)) << pos;
            pos += 1;
        }
        words[w_idx] = word;
        left_count += word.count_ones();
    }

    Ok((words, left_count as u16))
}

/// Generic Pass-1 16-wide AVX-512 evaluation for `DenseU16` / `BundledDenseU16` categorical.
#[target_feature(enable = "avx512f,avx512dq,avx512vl,avx512bw")]
fn eval_dense_u16_block_eval_avx512<F>(
    indices: &[u32],
    bins: &[u16],
    limit_bins: u16,
    eval_bin: F,
) -> core::result::Result<([u64; 8], u16), PartitionEvalError>
where
    F: Fn(u16) -> bool,
{
    let v_max_valid = _mm256_set1_epi16((limit_bins - 1) as i16);
    let mut words = [0u64; 8];
    let mut left_count = 0u32;

    for (w_idx, chunk) in indices.chunks(64).enumerate() {
        let mut word = 0u64;
        let mut pos = 0usize;
        while let Some(&lanes) = chunk[pos..].first_chunk::<16>() {
            let (_, b16) = checked_load_and_gather_16_bins_u16_avx512(bins, lanes)?;
            let vb = pack_u16x16(b16);
            if cmple_epu16_mask_256(vb, v_max_valid) != 0xFFFF {
                return Err(find_first_invalid_u16_16(b16, limit_bins));
            }
            let mut left_mask = 0u64;
            for (k, b) in b16.into_iter().enumerate() {
                left_mask |= u64::from(eval_bin(b)) << k;
            }
            word |= left_mask << pos;
            pos += 16;
        }
        while pos < chunk.len() {
            let rid = chunk[pos];
            let Some(&b) = bins.get(rid as usize) else {
                return Err(PartitionEvalError::OobIndex(rid));
            };
            if b >= limit_bins {
                return Err(PartitionEvalError::InvalidBin {
                    bin: b,
                    limit: limit_bins,
                });
            }
            word |= u64::from(eval_bin(b)) << pos;
            pos += 1;
        }
        words[w_idx] = word;
        left_count += word.count_ones();
    }

    Ok((words, left_count as u16))
}

#[target_feature(enable = "avx512f,avx512dq,avx512vl,avx512bw")]
fn eval_dense_u16_block_avx512_inner(
    indices: &[u32],
    bins: &[u16],
    num_bins: u16,
    decision: SplitDecision<'_>,
) -> core::result::Result<([u64; 8], u16), PartitionEvalError> {
    match decision.kind {
        SplitKind::Numerical { threshold } => {
            let (mode, mb) = classify_numerical_missing_u16(
                threshold,
                decision.missing_bin,
                decision.default_left,
            );
            match mode {
                MISSING_NONE => eval_dense_u16_block_numerical_avx512::<MISSING_NONE>(
                    indices, bins, num_bins, threshold, mb, decision,
                ),
                MISSING_FORCE_LEFT => eval_dense_u16_block_numerical_avx512::<MISSING_FORCE_LEFT>(
                    indices, bins, num_bins, threshold, mb, decision,
                ),
                _ => eval_dense_u16_block_numerical_avx512::<MISSING_FORCE_RIGHT>(
                    indices, bins, num_bins, threshold, mb, decision,
                ),
            }
        }
        SplitKind::CategoricalBitset { .. } => {
            eval_dense_u16_block_eval_avx512(indices, bins, num_bins, |b| decision.eval_bin(b))
        }
    }
}

/// Vectorized Pass-1 16-wide AVX-512 evaluation for numerical `BundledDenseU16`.
#[target_feature(enable = "avx512f,avx512dq,avx512vl,avx512bw")]
fn eval_bundled_dense_u16_block_numerical_avx512<const MISSING_MODE: u8>(
    indices: &[u32],
    bins: &[u16],
    window: BundledSubFeatureWindow,
    threshold: u16,
    missing_val: u16,
    decision: SplitDecision<'_>,
) -> core::result::Result<([u64; 8], u16), PartitionEvalError> {
    let limit_bins = window.total_bundle_bins;
    let v_max_valid = _mm256_set1_epi16((limit_bins - 1) as i16);
    let v_bin_offset = _mm256_set1_epi16(window.bin_offset as i16);
    let v_span = _mm256_set1_epi16(window.num_bins.saturating_sub(1) as i16);
    let v_mfb = _mm256_set1_epi16(window.most_freq_bin as i16);
    let v_one = _mm256_set1_epi16(1);
    let v_th = _mm256_set1_epi16(threshold as i16);
    let v_miss = _mm256_set1_epi16(missing_val as i16);

    let mut words = [0u64; 8];
    let mut left_count = 0u32;

    for (w_idx, chunk) in indices.chunks(64).enumerate() {
        let mut word = 0u64;
        let mut pos = 0usize;
        while let Some(&lanes) = chunk[pos..].first_chunk::<16>() {
            let (_, b16) = checked_load_and_gather_16_bins_u16_avx512(bins, lanes)?;
            let vb = pack_u16x16(b16);
            if cmple_epu16_mask_256(vb, v_max_valid) != 0xFFFF {
                return Err(find_first_invalid_u16_16(b16, limit_bins));
            }
            let v_dec = decode_bundled_u16x16_avx512(vb, v_bin_offset, v_span, v_mfb, v_one);
            let left_mask = numerical_16_mask_u16::<MISSING_MODE>(v_dec, v_th, v_miss);
            word |= u64::from(left_mask) << pos;
            pos += 16;
        }
        while pos < chunk.len() {
            let rid = chunk[pos];
            let Some(&eb) = bins.get(rid as usize) else {
                return Err(PartitionEvalError::OobIndex(rid));
            };
            if eb >= limit_bins {
                return Err(PartitionEvalError::InvalidBin {
                    bin: eb,
                    limit: limit_bins,
                });
            }
            word |= u64::from(decision.eval_bin(window.decode_bin(eb))) << pos;
            pos += 1;
        }
        words[w_idx] = word;
        left_count += word.count_ones();
    }

    Ok((words, left_count as u16))
}

#[target_feature(enable = "avx512f,avx512dq,avx512vl,avx512bw")]
fn eval_bundled_dense_u16_block_avx512_inner(
    indices: &[u32],
    bins: &[u16],
    window: BundledSubFeatureWindow,
    decision: SplitDecision<'_>,
) -> core::result::Result<([u64; 8], u16), PartitionEvalError> {
    match decision.kind {
        SplitKind::Numerical { threshold } => {
            let (mode, mb) = classify_numerical_missing_u16(
                threshold,
                decision.missing_bin,
                decision.default_left,
            );
            match mode {
                MISSING_NONE => eval_bundled_dense_u16_block_numerical_avx512::<MISSING_NONE>(
                    indices, bins, window, threshold, mb, decision,
                ),
                MISSING_FORCE_LEFT => {
                    eval_bundled_dense_u16_block_numerical_avx512::<MISSING_FORCE_LEFT>(
                        indices, bins, window, threshold, mb, decision,
                    )
                }
                _ => eval_bundled_dense_u16_block_numerical_avx512::<MISSING_FORCE_RIGHT>(
                    indices, bins, window, threshold, mb, decision,
                ),
            }
        }
        SplitKind::CategoricalBitset { .. } => {
            eval_dense_u16_block_eval_avx512(indices, bins, window.total_bundle_bins, |eb| {
                decision.eval_bin(window.decode_bin(eb))
            })
        }
    }
}

/// Pass-2 bitmap-driven 16-wide AVX-512 `VPCOMPRESSD` scatter (`<= 512` rows, exact-quota safe,
/// zero masked stores).
#[target_feature(enable = "avx512f,avx512dq,avx512vl,avx512bw")]
fn compress_block_from_bitmap_avx512_inner(
    indices: &[u32],
    words: &[u64; 8],
    block_left: usize,
    dst: &mut ScatterCursor<'_>,
) {
    let k = indices.len();
    if k == 0 {
        return;
    }
    if block_left == k {
        dst.left_out[dst.n_left..dst.n_left + k].copy_from_slice(indices);
        dst.n_left += k;
        return;
    }
    if block_left == 0 {
        dst.right_out[dst.n_right..dst.n_right + k].copy_from_slice(indices);
        dst.n_right += k;
        return;
    }

    let mut l = dst.n_left;
    let mut r = dst.n_right;

    for (w_idx, chunk) in indices.chunks(64).enumerate() {
        let word = words[w_idx];
        let chunk_len = chunk.len();
        if word == 0 {
            dst.right_out[r..r + chunk_len].copy_from_slice(chunk);
            r += chunk_len;
            continue;
        }
        if chunk_len == 64 && word == u64::MAX {
            dst.left_out[l..l + 64].copy_from_slice(chunk);
            l += 64;
            continue;
        }

        let mut pos = 0usize;
        while let Some(&lanes) = chunk[pos..].first_chunk::<16>() {
            let left_mask = ((word >> pos) & 0xFFFF) as __mmask16;
            if left_mask == 0xFFFF {
                dst.left_out[l..l + 16].copy_from_slice(&lanes);
                l += 16;
            } else if left_mask == 0 {
                dst.right_out[r..r + 16].copy_from_slice(&lanes);
                r += 16;
            } else {
                let k_left = left_mask.count_ones() as usize;
                let k_right = 16 - k_left;
                let v_idx = load_u32x16(&lanes);
                let v_left = maskz_compress_epi32_512(left_mask, v_idx);
                let v_right = maskz_compress_epi32_512(!left_mask, v_idx);
                if let Some(ldst) = dst.left_out[l..].first_chunk_mut::<16>() {
                    store_u32x16(ldst, v_left);
                } else {
                    store_u32_prefix_unmasked(&mut dst.left_out[l..l + k_left], v_left);
                }
                if let Some(rdst) = dst.right_out[r..].first_chunk_mut::<16>() {
                    store_u32x16(rdst, v_right);
                } else {
                    store_u32_prefix_unmasked(&mut dst.right_out[r..r + k_right], v_right);
                }
                l += k_left;
                r += k_right;
            }
            pos += 16;
        }

        if pos < chunk_len {
            let mut bits = word >> pos;
            while pos < chunk_len {
                let rid = chunk[pos];
                if (bits & 1) != 0 {
                    dst.left_out[l] = rid;
                    l += 1;
                } else {
                    dst.right_out[r] = rid;
                    r += 1;
                }
                bits >>= 1;
                pos += 1;
            }
        }
    }

    dst.n_left = l;
    dst.n_right = r;
}

/// Safe runtime-dispatched single-pass AVX-512 `DenseU8` partition entry point.
#[inline]
#[allow(unsafe_code)]
pub(crate) fn partition_dense_u8_inplace_left_avx512(
    active: &mut [u32],
    right_scratch: &mut [u32],
    bins: &[u8],
    decision: SplitDecision<'_>,
) -> Result<(usize, usize)> {
    assert!(
        is_partition_avx512_available(),
        "AVX-512 partition kernel requires runtime avx512f+dq+vl+bw support"
    );
    // SAFETY: The immediately preceding `assert!` verified `is_partition_avx512_available()`
    // (`avx512f+dq+vl+bw`) at runtime on this `x86_64` host.
    unsafe { partition_dense_u8_inplace_left_avx512_inner(active, right_scratch, bins, decision) }
}

/// Safe runtime-dispatched Pass-1 AVX-512 `DenseU8` decision bitmap evaluator.
#[inline]
#[allow(unsafe_code)]
pub(crate) fn eval_dense_u8_block_avx512(
    indices: &[u32],
    bins: &[u8],
    decision: SplitDecision<'_>,
    lut: &[u64; 4],
) -> core::result::Result<([u64; 8], u16), PartitionEvalError> {
    assert!(
        is_partition_avx512_available(),
        "AVX-512 partition kernel requires runtime avx512f+dq+vl+bw support"
    );
    // SAFETY: The immediately preceding `assert!` verified `is_partition_avx512_available()`
    // (`avx512f+dq+vl+bw`) at runtime on this `x86_64` host.
    unsafe { eval_dense_u8_block_avx512_inner(indices, bins, decision, lut) }
}

/// Safe runtime-dispatched Pass-2 AVX-512 `VPCOMPRESSD` scatter entry point.
#[inline]
#[allow(unsafe_code)]
pub(crate) fn compress_block_from_bitmap_avx512(
    indices: &[u32],
    words: &[u64; 8],
    block_left: usize,
    dst: &mut ScatterCursor<'_>,
) {
    assert!(
        is_partition_avx512_available(),
        "AVX-512 partition kernel requires runtime avx512f+dq+vl+bw support"
    );
    // SAFETY: The immediately preceding `assert!` verified `is_partition_avx512_available()`
    // (`avx512f+dq+vl+bw`) at runtime on this `x86_64` host.
    unsafe { compress_block_from_bitmap_avx512_inner(indices, words, block_left, dst) };
}

/// Safe runtime-dispatched single-pass AVX-512 `DenseU4` partition entry point.
#[inline]
#[allow(unsafe_code)]
pub(crate) fn partition_dense_u4_inplace_left_avx512(
    active: &mut [u32],
    right_scratch: &mut [u32],
    num_rows: usize,
    packed_bins: &[u8],
    num_bins: u16,
    decision: SplitDecision<'_>,
) -> Result<(usize, usize)> {
    assert!(
        is_partition_avx512_available(),
        "AVX-512 partition kernel requires runtime avx512f+dq+vl+bw support"
    );
    // SAFETY: The immediately preceding `assert!` verified `is_partition_avx512_available()`
    // (`avx512f+dq+vl+bw`) at runtime on this `x86_64` host.
    unsafe {
        partition_dense_u4_inplace_left_avx512_inner(
            active,
            right_scratch,
            num_rows,
            packed_bins,
            num_bins,
            decision,
        )
    }
}

/// Safe runtime-dispatched Pass-1 AVX-512 `DenseU4` decision bitmap evaluator.
#[inline]
#[allow(unsafe_code)]
pub(crate) fn eval_dense_u4_block_avx512(
    indices: &[u32],
    num_rows: usize,
    packed_bins: &[u8],
    num_bins: u16,
    decision: SplitDecision<'_>,
) -> core::result::Result<([u64; 8], u16), PartitionEvalError> {
    assert!(
        is_partition_avx512_available(),
        "AVX-512 partition kernel requires runtime avx512f+dq+vl+bw support"
    );
    // SAFETY: The immediately preceding `assert!` verified `is_partition_avx512_available()`
    // (`avx512f+dq+vl+bw`) at runtime on this `x86_64` host.
    unsafe { eval_dense_u4_block_avx512_inner(indices, num_rows, packed_bins, num_bins, decision) }
}

/// Safe runtime-dispatched single-pass AVX-512 `BundledDenseU8` partition entry point.
#[inline]
#[allow(unsafe_code)]
pub(crate) fn partition_bundled_dense_u8_inplace_left_avx512(
    active: &mut [u32],
    right_scratch: &mut [u32],
    bins: &[u8],
    lut: &[u64; 4],
    total_bundle_bins: u16,
) -> Result<(usize, usize)> {
    assert!(
        is_partition_avx512_available(),
        "AVX-512 partition kernel requires runtime avx512f+dq+vl+bw support"
    );
    // SAFETY: The immediately preceding `assert!` verified `is_partition_avx512_available()`
    // (`avx512f+dq+vl+bw`) at runtime on this `x86_64` host.
    unsafe {
        partition_bundled_dense_u8_inplace_left_avx512_inner(
            active,
            right_scratch,
            bins,
            lut,
            total_bundle_bins,
        )
    }
}

/// Safe runtime-dispatched Pass-1 AVX-512 `BundledDenseU8` decision bitmap evaluator.
#[inline]
#[allow(unsafe_code)]
pub(crate) fn eval_bundled_dense_u8_block_avx512(
    indices: &[u32],
    bins: &[u8],
    lut: &[u64; 4],
    total_bundle_bins: u16,
) -> core::result::Result<([u64; 8], u16), PartitionEvalError> {
    assert!(
        is_partition_avx512_available(),
        "AVX-512 partition kernel requires runtime avx512f+dq+vl+bw support"
    );
    // SAFETY: The immediately preceding `assert!` verified `is_partition_avx512_available()`
    // (`avx512f+dq+vl+bw`) at runtime on this `x86_64` host.
    unsafe { eval_bundled_dense_u8_block_avx512_inner(indices, bins, lut, total_bundle_bins) }
}

/// Safe runtime-dispatched single-pass AVX-512 `DenseU16` partition entry point.
#[inline]
#[allow(unsafe_code)]
pub(crate) fn partition_dense_u16_inplace_left_avx512(
    active: &mut [u32],
    right_scratch: &mut [u32],
    bins: &[u16],
    num_bins: u16,
    decision: SplitDecision<'_>,
) -> Result<(usize, usize)> {
    assert!(
        is_partition_avx512_available(),
        "AVX-512 partition kernel requires runtime avx512f+dq+vl+bw support"
    );
    // SAFETY: The immediately preceding `assert!` verified `is_partition_avx512_available()`
    // (`avx512f+dq+vl+bw`) at runtime on this `x86_64` host.
    unsafe {
        partition_dense_u16_inplace_left_avx512_inner(
            active,
            right_scratch,
            bins,
            num_bins,
            decision,
        )
    }
}

/// Safe runtime-dispatched Pass-1 AVX-512 `DenseU16` decision bitmap evaluator.
#[inline]
#[allow(unsafe_code)]
pub(crate) fn eval_dense_u16_block_avx512(
    indices: &[u32],
    bins: &[u16],
    num_bins: u16,
    decision: SplitDecision<'_>,
) -> core::result::Result<([u64; 8], u16), PartitionEvalError> {
    assert!(
        is_partition_avx512_available(),
        "AVX-512 partition kernel requires runtime avx512f+dq+vl+bw support"
    );
    // SAFETY: The immediately preceding `assert!` verified `is_partition_avx512_available()`
    // (`avx512f+dq+vl+bw`) at runtime on this `x86_64` host.
    unsafe { eval_dense_u16_block_avx512_inner(indices, bins, num_bins, decision) }
}

/// Safe runtime-dispatched single-pass AVX-512 `BundledDenseU16` partition entry point.
#[inline]
#[allow(unsafe_code)]
pub(crate) fn partition_bundled_dense_u16_inplace_left_avx512(
    active: &mut [u32],
    right_scratch: &mut [u32],
    bins: &[u16],
    window: BundledSubFeatureWindow,
    decision: SplitDecision<'_>,
) -> Result<(usize, usize)> {
    assert!(
        is_partition_avx512_available(),
        "AVX-512 partition kernel requires runtime avx512f+dq+vl+bw support"
    );
    // SAFETY: The immediately preceding `assert!` verified `is_partition_avx512_available()`
    // (`avx512f+dq+vl+bw`) at runtime on this `x86_64` host.
    unsafe {
        partition_bundled_dense_u16_inplace_left_avx512_inner(
            active,
            right_scratch,
            bins,
            window,
            decision,
        )
    }
}

/// Safe runtime-dispatched Pass-1 AVX-512 `BundledDenseU16` decision bitmap evaluator.
#[inline]
#[allow(unsafe_code)]
pub(crate) fn eval_bundled_dense_u16_block_avx512(
    indices: &[u32],
    bins: &[u16],
    window: BundledSubFeatureWindow,
    decision: SplitDecision<'_>,
) -> core::result::Result<([u64; 8], u16), PartitionEvalError> {
    assert!(
        is_partition_avx512_available(),
        "AVX-512 partition kernel requires runtime avx512f+dq+vl+bw support"
    );
    // SAFETY: The immediately preceding `assert!` verified `is_partition_avx512_available()`
    // (`avx512f+dq+vl+bw`) at runtime on this `x86_64` host.
    unsafe { eval_bundled_dense_u16_block_avx512_inner(indices, bins, window, decision) }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn compress_lut_is_64b_aligned_2kib_and_exact_for_all_256_masks() {
        assert_eq!(core::mem::size_of_val(&COMPRESS_LUT), 2048);
        assert!(core::ptr::from_ref(&COMPRESS_LUT).addr().is_multiple_of(64));

        for (mask, &entry) in COMPRESS_LUT.value.iter().enumerate() {
            let mut expected = [0u8; 8];
            let mut pos = 0usize;
            for lane in 0u8..8 {
                if ((mask >> lane) & 1) != 0 {
                    expected[pos] = lane;
                    pos += 1;
                }
            }
            assert_eq!(entry, expected, "mismatch for mask={mask:#010b}");
            assert_eq!(pos, mask.count_ones() as usize);
        }
    }

    #[test]
    fn classify_numerical_missing_covers_all_threshold_orderings() {
        assert_eq!(
            classify_numerical_missing(127, None, false),
            (MISSING_NONE, 0)
        );
        assert_eq!(
            classify_numerical_missing(127, None, true),
            (MISSING_NONE, 0)
        );
        assert_eq!(
            classify_numerical_missing(127, Some(255), false),
            (MISSING_NONE, 0)
        );
        assert_eq!(
            classify_numerical_missing(127, Some(255), true),
            (MISSING_FORCE_LEFT, 255)
        );
        assert_eq!(
            classify_numerical_missing(127, Some(0), true),
            (MISSING_NONE, 0)
        );
        assert_eq!(
            classify_numerical_missing(127, Some(0), false),
            (MISSING_FORCE_RIGHT, 0)
        );
        assert_eq!(
            classify_numerical_missing(127, Some(127), false),
            (MISSING_FORCE_RIGHT, 127)
        );
        assert_eq!(
            classify_numerical_missing(255, Some(255), false),
            (MISSING_FORCE_RIGHT, 255)
        );
        assert_eq!(
            classify_numerical_missing(0, Some(0), true),
            (MISSING_NONE, 0)
        );
    }

    const fn eval_8_bins_lut_scalar(bytes: [u8; 8], lut: &[u64; 4]) -> usize {
        let mut left_mask = 0usize;
        let mut k = 0usize;
        while k < 8 {
            let b = bytes[k];
            let go = ((lut[(b >> 6) as usize] >> (b & 63)) & 1) as usize;
            left_mask |= go << k;
            k += 1;
        }
        left_mask
    }

    #[target_feature(enable = "avx2")]
    fn eval_8_bins_lut_avx2_helper(bytes: [u8; 8], lut: &[u64; 4]) -> usize {
        let v_lut = U8BitsetLutAvx2::from_u64x4(lut);
        let v_bins = _mm_cvtsi64_si128(i64::from_le_bytes(bytes));
        v_lut.eval_8_bins(v_bins)
    }

    // M6-T16: Exhaustive 256-bin parity of hoisted 2-register `vpshufb` + `_mm_blendv_epi8`
    // LUT against scalar bit extraction across single-bit, adversarial, and random masks plus
    // unaligned partition/block lengths.
    #[test]
    #[allow(unsafe_code)]
    fn m6_t16_hoisted_vpshufb_256bit_lut_exhaustive_parity() {
        use crate::rng::Xoshiro256PlusPlus;

        if !std::arch::is_x86_feature_detected!("avx2") {
            return;
        }

        let mut rng = Xoshiro256PlusPlus::from_seed(0x0616_5007);
        let mut test_luts: Vec<[u64; 4]> = vec![
            [0, 0, 0, 0],
            [u64::MAX, u64::MAX, u64::MAX, u64::MAX],
            [
                0xAAAA_AAAA_AAAA_AAAA,
                0x5555_5555_5555_5555,
                0x0F0F_0F0F_0F0F_0F0F,
                0xF0F0_F0F0_F0F0_F0F0,
            ],
            [
                0x0101_0101_0101_0101,
                0x8080_8080_8080_8080,
                0x8181_8181_8181_8181,
                0x7E7E_7E7E_7E7E_7E7E,
            ],
            [u64::MAX, u64::MAX, 0, 0], // bins < 128 only
            [0, 0, u64::MAX, u64::MAX], // bins >= 128 only
        ];
        let n_rand_luts = if cfg!(miri) { 4 } else { 32 };
        for _ in 0..n_rand_luts {
            test_luts.push([
                rng.next_u64(),
                rng.next_u64(),
                rng.next_u64(),
                rng.next_u64(),
            ]);
        }

        // 1. Exhaustive sweep over all 256 bin values (contiguous octets + cross-128 pairs).
        for lut in &test_luts {
            for group in 0u8..32 {
                let base = group * 8;
                let bytes = [
                    base,
                    base + 1,
                    base + 2,
                    base + 3,
                    base + 4,
                    base + 5,
                    base + 6,
                    base + 7,
                ];
                let expected = eval_8_bins_lut_scalar(bytes, lut);
                // SAFETY: Runtime `is_x86_feature_detected!("avx2")` was verified above.
                let actual = unsafe { eval_8_bins_lut_avx2_helper(bytes, lut) };
                assert_eq!(
                    actual, expected,
                    "octet mismatch at base={base} lut={lut:x?}"
                );
            }
            // Cross-128 & odd/even adjacent byte-shift hazard octets (testing `_mm_srli_epi16` mask).
            for offset in [0u8, 1, 7, 8, 63, 64, 120, 127] {
                let bytes = [
                    offset,
                    offset.wrapping_add(128),
                    offset.wrapping_add(1),
                    offset.wrapping_add(129),
                    255u8.wrapping_sub(offset),
                    127u8.wrapping_sub(offset),
                    offset.wrapping_add(64),
                    offset.wrapping_add(192),
                ];
                let expected = eval_8_bins_lut_scalar(bytes, lut);
                // SAFETY: Runtime `is_x86_feature_detected!("avx2")` was verified above.
                let actual = unsafe { eval_8_bins_lut_avx2_helper(bytes, lut) };
                assert_eq!(
                    actual, expected,
                    "cross-128 mismatch for bytes={bytes:?} lut={lut:x?}"
                );
            }
        }

        // 2. Single-bit isolation test: verify every single bit b in 0..256 activates ONLY bin b.
        let bit_step = if cfg!(miri) { 17usize } else { 1usize };
        for b in (0usize..256).step_by(bit_step) {
            let mut lut = [0u64; 4];
            lut[b >> 6] = 1u64 << (b & 63);
            let b_u8 = b as u8;
            for lane in 0usize..8 {
                let mut bytes = [b_u8.wrapping_add(1); 8];
                bytes[lane] = b_u8;
                // SAFETY: Runtime `is_x86_feature_detected!("avx2")` was verified above.
                let actual = unsafe { eval_8_bins_lut_avx2_helper(bytes, &lut) };
                assert_eq!(
                    actual,
                    1usize << lane,
                    "single-bit isolation failed at b={b}, lane={lane}"
                );
            }
        }

        // 3. End-to-end categorical & bundled DenseU8 partition/eval parity across unaligned lengths.
        let n_rows = 256usize;
        let bins: Vec<u8> = (0..n_rows).map(|i| ((i * 37 + 13) & 0xFF) as u8).collect();
        let cat_lut = [
            0x9123_4567_89AB_CDEFu64,
            0xFEDC_BA98_7654_3210u64,
            0x0F1E_2D3C_4B5A_6978u64,
            0x8040_2010_0804_0201u64,
        ];
        let decision = SplitDecision {
            kind: SplitKind::CategoricalBitset {
                left_bitset: &cat_lut,
            },
            missing_bin: Some(255),
            default_left: true,
        };
        let eff_lut = decision.build_u8_lut();

        let lengths: &[usize] = if cfg!(miri) {
            &[0, 1, 7, 8, 9, 17]
        } else {
            &[0, 1, 3, 7, 8, 9, 15, 16, 17, 63, 64, 65, 131, 256]
        };
        for &len in lengths {
            let src_indices: Vec<u32> = (0..len as u32)
                .map(|i| (i * 19 + 5) % (n_rows as u32))
                .collect();

            // Scalar reference partition.
            let mut exp_left = Vec::new();
            let mut exp_right = Vec::new();
            let mut exp_words = [0u64; 8];
            for (pos, &rid) in src_indices.iter().enumerate() {
                let b = bins[rid as usize];
                let go_left = ((eff_lut[(b >> 6) as usize] >> (b & 63)) & 1) != 0;
                if go_left {
                    exp_left.push(rid);
                    exp_words[pos / 64] |= 1u64 << (pos % 64);
                } else {
                    exp_right.push(rid);
                }
            }

            // Categorical DenseU8 single-pass partition.
            let mut active = src_indices.clone();
            let mut right_scratch = vec![0u32; len];
            let (nl, nr) = partition_dense_u8_inplace_left_avx2(
                &mut active,
                &mut right_scratch,
                &bins,
                decision,
            )
            .unwrap();
            assert_eq!(nl, exp_left.len());
            assert_eq!(nr, exp_right.len());
            assert_eq!(&active[..nl], exp_left.as_slice());
            assert_eq!(&right_scratch[..nr], exp_right.as_slice());

            // Categorical DenseU8 Pass-1 block eval.
            let (got_words, got_left) =
                eval_dense_u8_block_avx2(&src_indices, &bins, decision, &eff_lut).unwrap();
            assert_eq!(got_left as usize, exp_left.len());
            assert_eq!(got_words, exp_words);

            // BundledDenseU8 single-pass & Pass-1 block eval (both full 256 and checked 255).
            let mut active_b = src_indices.clone();
            let mut right_b = vec![0u32; len];
            let (nl_b, nr_b) = partition_bundled_dense_u8_inplace_left_avx2(
                &mut active_b,
                &mut right_b,
                &bins,
                &eff_lut,
                256,
            )
            .unwrap();
            assert_eq!(nl_b, exp_left.len());
            assert_eq!(nr_b, exp_right.len());
            assert_eq!(&active_b[..nl_b], exp_left.as_slice());
            assert_eq!(&right_b[..nr_b], exp_right.as_slice());

            let (got_words_b, got_left_b) =
                eval_bundled_dense_u8_block_avx2(&src_indices, &bins, &eff_lut, 256).unwrap();
            assert_eq!(got_left_b as usize, exp_left.len());
            assert_eq!(got_words_b, exp_words);
        }
    }

    #[target_feature(enable = "avx512f,avx512dq,avx512vl,avx512bw")]
    fn eval_16_bins_lut_avx512_helper(bytes: [u8; 16], lut: &[u64; 4]) -> __mmask16 {
        let v_lut = U8BitsetLutAvx2::from_u64x4(lut);
        let v_bins = pack_u8x16(bytes);
        v_lut.eval_16_bins_avx512(v_bins)
    }

    #[test]
    #[allow(unsafe_code)]
    fn avx512_partition_zero_ulp_differential_oracle_and_exact_quotas() {
        use crate::arena::DoubleIndexBuf;
        use crate::config::DeterminismConfig;
        use crate::parallel::ThreadPool;
        use crate::partition::{
            DataPartition, NodeRange, PartitionBackend, PartitionColumn, scalar,
        };
        use crate::rng::Xoshiro256PlusPlus;

        if !is_partition_avx512_available() {
            return;
        }

        // 1. Exhaustive single-bit isolation for `eval_16_bins_avx512`.
        let bit_step = if cfg!(miri) { 19usize } else { 1usize };
        for b in (0usize..256).step_by(bit_step) {
            let mut lut = [0u64; 4];
            lut[b >> 6] = 1u64 << (b & 63);
            let b_u8 = b as u8;
            let lane_step = if cfg!(miri) { 5usize } else { 1usize };
            for lane in (0usize..16).step_by(lane_step) {
                let mut bytes = [b_u8.wrapping_add(1); 16];
                bytes[lane] = b_u8;
                // SAFETY: `is_partition_avx512_available()` verified above.
                let actual = unsafe { eval_16_bins_lut_avx512_helper(bytes, &lut) };
                assert_eq!(
                    actual,
                    1u16 << lane,
                    "single-bit isolation b={b} lane={lane}"
                );
            }
        }

        // 2. Exact Pass-2 `ScatterCursor` zero-slack quota boundary test (`left_out.len() in 0..=19`,
        //    directly stressing `store_u32_prefix_unmasked` for every `k in 0..=15` under Miri).
        let quota_cases: &[(usize, u64)] = if cfg!(miri) {
            &[
                (16, 0x0001),
                (16, 0x0007),
                (16, 0x00FF),
                (16, 0x7FFF),
                (16, 0xA55A),
                (17, 0x1_0001),
                (31, 0x5555_5555),
                (64, 0x8000_0000_0000_0001),
                (67, 0xF0F0_0F0F_AAAA_5555),
            ]
        } else {
            &[
                (16, 0x0000),
                (16, 0x0001),
                (16, 0x0003),
                (16, 0x0007),
                (16, 0x000F),
                (16, 0x001F),
                (16, 0x007F),
                (16, 0x00FF),
                (16, 0x01FF),
                (16, 0x07FF),
                (16, 0x0FFF),
                (16, 0x1FFF),
                (16, 0x3FFF),
                (16, 0x7FFF),
                (16, 0xFFFF),
                (16, 0xA55A),
                (17, 0x1_5555),
                (19, 0x7_000F),
                (31, 0x5555_5555),
                (32, 0x0001_FFFF),
                (33, 0x1_8000_0001),
                (63, 0x7FFF_FFFF_FFFF_FFFE),
                (64, 0x8000_0000_0000_0001),
                (65, 0xF0F0_0F0F_AAAA_5555),
                (67, 0x0123_4567_89AB_CDEF),
            ]
        };
        for &(len, low_word) in quota_cases {
            let indices: Vec<u32> = (0..len as u32).map(|i| i * 3 + 7).collect();
            let mut words = [0u64; 8];
            let mut left_cnt = 0usize;
            for (pos, _) in indices.iter().enumerate() {
                let bit = (low_word >> (pos % 64)) & 1;
                if bit != 0 {
                    words[pos / 64] |= 1u64 << (pos % 64);
                    left_cnt += 1;
                }
            }
            let right_cnt = len - left_cnt;

            let mut sc_l = vec![0u32; left_cnt];
            let mut sc_r = vec![0u32; right_cnt];
            let mut sc_cur = ScatterCursor::new(&mut sc_l, &mut sc_r);
            scalar::compress_block_from_bitmap_scalar(&indices, &words, left_cnt, &mut sc_cur);

            let mut avx_l = vec![0u32; left_cnt];
            let mut avx_r = vec![0u32; right_cnt];
            let mut avx_cur = ScatterCursor::new(&mut avx_l, &mut avx_r);
            compress_block_from_bitmap_avx512(&indices, &words, left_cnt, &mut avx_cur);

            assert_eq!(avx_cur.n_left, left_cnt);
            assert_eq!(avx_cur.n_right, right_cnt);
            assert_eq!(
                avx_l, sc_l,
                "left quota mismatch len={len} mask={low_word:#x}"
            );
            assert_eq!(
                avx_r, sc_r,
                "right quota mismatch len={len} mask={low_word:#x}"
            );
        }

        // 3. Differential oracle across all encodings (`DenseU8` num/cat/missing, `BundledDenseU8`,
        //    `DenseU4`, `DenseU16` num/cat, `BundledDenseU16` num/cat) and tail lengths `0..=67`.
        let n_rows = if cfg!(miri) { 96usize } else { 600usize };
        let mut rng = Xoshiro256PlusPlus::from_seed(0xA512_25B0);
        let bins_u8: Vec<u8> = (0..n_rows).map(|_| (rng.next_u64() % 200) as u8).collect();
        let bins_u16: Vec<u16> = (0..n_rows).map(|_| (rng.next_u64() % 500) as u16).collect();
        let mut packed_u4 = vec![0u8; n_rows.div_ceil(2)];
        for r in 0..n_rows {
            let v = (rng.next_u64() % 13) as u8;
            packed_u4[r >> 1] |= v << ((r & 1) << 2);
        }

        let cat_words = [
            0x9123_4567_89AB_CDEFu64,
            0xFEDC_BA98_7654_3210u64,
            0x0F1E_2D3C_4B5A_6978u64,
            0x8040_2010_0804_0201u64,
            0x55AA_55AA_55AA_55AAu64,
            0x1122_3344_5566_7788u64,
            0x99AA_BBCC_DDEE_FF00u64,
            0x00FF_00FF_00FF_00FFu64,
        ];
        let win_u8 = BundledSubFeatureWindow {
            total_bundle_bins: 200,
            bin_offset: 30,
            num_bins: 50,
            most_freq_bin: 12,
        };
        let win_u16 = BundledSubFeatureWindow {
            total_bundle_bins: 500,
            bin_offset: 120,
            num_bins: 180,
            most_freq_bin: 45,
        };

        let lengths: Vec<usize> = if cfg!(miri) {
            vec![0, 1, 7, 15, 16, 17, 33, 67]
        } else {
            let mut v: Vec<usize> = (0..=67).collect();
            v.extend_from_slice(&[511, 512, 513]);
            v
        };

        let pool = ThreadPool::new(2).unwrap();
        let det = DeterminismConfig {
            deterministic: true,
            deterministic_row_block_size: 32,
            ..DeterminismConfig::default()
        };

        for &len in &lengths {
            let src: Vec<u32> = (0..len).map(|i| ((i * 29 + 3) % n_rows) as u32).collect();

            // 3a. DenseU8: all 3 numerical missing modes + categorical.
            for dec in [
                SplitDecision {
                    kind: SplitKind::Numerical { threshold: 100 },
                    missing_bin: None,
                    default_left: false,
                },
                SplitDecision {
                    kind: SplitKind::Numerical { threshold: 100 },
                    missing_bin: Some(180),
                    default_left: true,
                },
                SplitDecision {
                    kind: SplitKind::Numerical { threshold: 100 },
                    missing_bin: Some(40),
                    default_left: false,
                },
                SplitDecision {
                    kind: SplitKind::CategoricalBitset {
                        left_bitset: &cat_words[..4],
                    },
                    missing_bin: Some(199),
                    default_left: true,
                },
            ] {
                let mut a_sc = src.clone();
                let mut r_sc = vec![0u32; len];
                let (nl_sc, nr_sc) = scalar::partition_dense_u8_inplace_left_scalar(
                    &mut a_sc, &mut r_sc, &bins_u8, dec,
                )
                .unwrap();

                let mut a_512 = src.clone();
                let mut r_512 = vec![0u32; len];
                let (nl_512, nr_512) =
                    partition_dense_u8_inplace_left_avx512(&mut a_512, &mut r_512, &bins_u8, dec)
                        .unwrap();
                assert_eq!((nl_512, nr_512), (nl_sc, nr_sc));
                assert_eq!(&a_512[..nl_512], &a_sc[..nl_sc]);
                assert_eq!(&r_512[..nr_512], &r_sc[..nr_sc]);

                if len <= 512 {
                    let lut = dec.build_u8_lut();
                    let sc_blk = scalar::eval_dense_u8_block_scalar(&src, &bins_u8, &lut).unwrap();
                    let avx_blk = eval_dense_u8_block_avx512(&src, &bins_u8, dec, &lut).unwrap();
                    assert_eq!(avx_blk, sc_blk);
                }
            }

            // 3b. DenseU4
            let dec_u4 = SplitDecision {
                kind: SplitKind::Numerical { threshold: 6 },
                missing_bin: Some(11),
                default_left: true,
            };
            let mut a_sc = src.clone();
            let mut r_sc = vec![0u32; len];
            let (nl_sc, nr_sc) = scalar::partition_dense_u4_inplace_left_scalar(
                &mut a_sc, &mut r_sc, n_rows, &packed_u4, 13, dec_u4,
            )
            .unwrap();
            let mut a_512 = src.clone();
            let mut r_512 = vec![0u32; len];
            let (nl_512, nr_512) = partition_dense_u4_inplace_left_avx512(
                &mut a_512, &mut r_512, n_rows, &packed_u4, 13, dec_u4,
            )
            .unwrap();
            assert_eq!((nl_512, nr_512), (nl_sc, nr_sc));
            assert_eq!(&a_512[..nl_512], &a_sc[..nl_sc]);
            assert_eq!(&r_512[..nr_512], &r_sc[..nr_sc]);
            if len <= 512 {
                assert_eq!(
                    eval_dense_u4_block_avx512(&src, n_rows, &packed_u4, 13, dec_u4).unwrap(),
                    scalar::eval_dense_u4_block_scalar(&src, n_rows, &packed_u4, 13, dec_u4)
                        .unwrap()
                );
            }

            // 3c. BundledDenseU8
            let dec_bu8 = SplitDecision {
                kind: SplitKind::Numerical { threshold: 20 },
                missing_bin: Some(49),
                default_left: true,
            };
            let lut_bu8 = win_u8.build_u8_lut(&dec_bu8);
            let mut a_sc = src.clone();
            let mut r_sc = vec![0u32; len];
            let (nl_sc, nr_sc) = scalar::partition_dense_u8_lut_inplace_left_scalar(
                &mut a_sc,
                &mut r_sc,
                &bins_u8,
                &lut_bu8,
                win_u8.total_bundle_bins,
            )
            .unwrap();
            let mut a_512 = src.clone();
            let mut r_512 = vec![0u32; len];
            let (nl_512, nr_512) = partition_bundled_dense_u8_inplace_left_avx512(
                &mut a_512,
                &mut r_512,
                &bins_u8,
                &lut_bu8,
                win_u8.total_bundle_bins,
            )
            .unwrap();
            assert_eq!((nl_512, nr_512), (nl_sc, nr_sc));
            assert_eq!(&a_512[..nl_512], &a_sc[..nl_sc]);
            assert_eq!(&r_512[..nr_512], &r_sc[..nr_sc]);
            if len <= 512 {
                assert_eq!(
                    eval_bundled_dense_u8_block_avx512(
                        &src,
                        &bins_u8,
                        &lut_bu8,
                        win_u8.total_bundle_bins
                    )
                    .unwrap(),
                    scalar::eval_dense_u8_lut_block_scalar(
                        &src,
                        &bins_u8,
                        &lut_bu8,
                        win_u8.total_bundle_bins
                    )
                    .unwrap()
                );
            }

            // 3d. DenseU16 & BundledDenseU16 (numerical missing modes + categorical)
            for dec_u16 in [
                SplitDecision {
                    kind: SplitKind::Numerical { threshold: 90 },
                    missing_bin: Some(150),
                    default_left: true,
                },
                SplitDecision {
                    kind: SplitKind::Numerical { threshold: 90 },
                    missing_bin: Some(12),
                    default_left: false,
                },
                SplitDecision {
                    kind: SplitKind::CategoricalBitset {
                        left_bitset: &cat_words,
                    },
                    missing_bin: Some(179),
                    default_left: false,
                },
            ] {
                let mut a_sc = src.clone();
                let mut r_sc = vec![0u32; len];
                let (nl_sc, nr_sc) = scalar::partition_dense_u16_inplace_left_scalar(
                    &mut a_sc,
                    &mut r_sc,
                    &bins_u16,
                    500,
                    |b| dec_u16.eval_bin(b),
                )
                .unwrap();
                let mut a_512 = src.clone();
                let mut r_512 = vec![0u32; len];
                let (nl_512, nr_512) = partition_dense_u16_inplace_left_avx512(
                    &mut a_512, &mut r_512, &bins_u16, 500, dec_u16,
                )
                .unwrap();
                assert_eq!((nl_512, nr_512), (nl_sc, nr_sc));
                assert_eq!(&a_512[..nl_512], &a_sc[..nl_sc]);
                assert_eq!(&r_512[..nr_512], &r_sc[..nr_sc]);

                let mut ab_sc = src.clone();
                let mut rb_sc = vec![0u32; len];
                let (nbl_sc, nbr_sc) = scalar::partition_dense_u16_inplace_left_scalar(
                    &mut ab_sc,
                    &mut rb_sc,
                    &bins_u16,
                    win_u16.total_bundle_bins,
                    |eb| dec_u16.eval_bin(win_u16.decode_bin(eb)),
                )
                .unwrap();
                let mut ab_512 = src.clone();
                let mut rb_512 = vec![0u32; len];
                let (nbl_512, nbr_512) = partition_bundled_dense_u16_inplace_left_avx512(
                    &mut ab_512,
                    &mut rb_512,
                    &bins_u16,
                    win_u16,
                    dec_u16,
                )
                .unwrap();
                assert_eq!((nbl_512, nbr_512), (nbl_sc, nbr_sc));
                assert_eq!(&ab_512[..nbl_512], &ab_sc[..nbl_sc]);
                assert_eq!(&rb_512[..nbr_512], &rb_sc[..nbr_sc]);

                if len <= 512 {
                    assert_eq!(
                        eval_dense_u16_block_avx512(&src, &bins_u16, 500, dec_u16).unwrap(),
                        scalar::eval_dense_u16_block_scalar(&src, &bins_u16, 500, |b| {
                            dec_u16.eval_bin(b)
                        })
                        .unwrap()
                    );
                    assert_eq!(
                        eval_bundled_dense_u16_block_avx512(&src, &bins_u16, win_u16, dec_u16)
                            .unwrap(),
                        scalar::eval_dense_u16_block_scalar(
                            &src,
                            &bins_u16,
                            win_u16.total_bundle_bins,
                            |eb| dec_u16.eval_bin(win_u16.decode_bin(eb))
                        )
                        .unwrap()
                    );
                }
            }
        }

        // 4. Error parity across all 16 lanes (earliest OOB index & earliest invalid bin).
        for bad_lane in 0..16 {
            let mut lanes: Vec<u32> = (0..16u32).collect();
            lanes[bad_lane] = (n_rows + bad_lane) as u32;
            let dec = SplitDecision {
                kind: SplitKind::Numerical { threshold: 50 },
                missing_bin: None,
                default_left: false,
            };
            let lut = dec.build_u8_lut();
            let sc_err = scalar::eval_dense_u8_block_scalar(&lanes, &bins_u8, &lut).unwrap_err();
            let avx_err = eval_dense_u8_block_avx512(&lanes, &bins_u8, dec, &lut).unwrap_err();
            assert_eq!(avx_err, sc_err);

            let mut bad_bins = vec![0u16; 32];
            bad_bins[bad_lane] = 500 + bad_lane as u16;
            let idx16: Vec<u32> = (0..16u32).collect();
            let sc_u16 =
                scalar::eval_dense_u16_block_scalar(&idx16, &bad_bins, 500, |b| dec.eval_bin(b))
                    .unwrap_err();
            let avx_u16 = eval_dense_u16_block_avx512(&idx16, &bad_bins, 500, dec).unwrap_err();
            assert_eq!(avx_u16, sc_u16);
        }

        // 5. End-to-end parallel DataPartition parity: Scalar == Avx2 == Avx512.
        let dec = SplitDecision {
            kind: SplitKind::Numerical { threshold: 99 },
            missing_bin: Some(150),
            default_left: true,
        };
        let col = PartitionColumn::DenseU8 {
            bins: &bins_u8,
            num_bins: 200,
        };
        let mut idx_sc = DoubleIndexBuf::try_new(n_rows).unwrap();
        let mut idx_2 = DoubleIndexBuf::try_new(n_rows).unwrap();
        let mut idx_512 = DoubleIndexBuf::try_new(n_rows).unwrap();
        let mut p_sc = DataPartition::try_new(n_rows, 2)
            .unwrap()
            .with_backend(PartitionBackend::Scalar);
        let mut p_2 = DataPartition::try_new(n_rows, 2)
            .unwrap()
            .with_backend(PartitionBackend::Avx2);
        let mut p_512 = DataPartition::try_new(n_rows, 2)
            .unwrap()
            .with_backend(PartitionBackend::Avx512);
        let r_sc = p_sc
            .split(
                &mut idx_sc,
                NodeRange::new(0, n_rows),
                col,
                dec,
                &det,
                &pool,
            )
            .unwrap();
        let r_2 = p_2
            .split(&mut idx_2, NodeRange::new(0, n_rows), col, dec, &det, &pool)
            .unwrap();
        let r_512 = p_512
            .split(
                &mut idx_512,
                NodeRange::new(0, n_rows),
                col,
                dec,
                &det,
                &pool,
            )
            .unwrap();
        assert_eq!(r_512, r_sc);
        assert_eq!(r_2, r_sc);
        assert_eq!(idx_512.active(), idx_sc.active());
        assert_eq!(idx_2.active(), idx_sc.active());
    }
}
