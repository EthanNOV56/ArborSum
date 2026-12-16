//! Runtime-dispatched `x86_64` AVX2 8-wide LUT-compress sample partitioning kernels.
//!
//! All `unsafe` code in `partition/` is strictly confined to this file. Every unsafe block
//! performs at most one unsafe operation and carries a local `// SAFETY:` proof. Before any
//! unchecked load from `bins`, all 8 row indices in the current vector are bounds-checked
//! locally via unsigned AVX2 comparison (`idx < bins.len()`).

#![deny(unsafe_code)]

use core::arch::x86_64::{
    __m128i, __m256i, _mm_and_si128, _mm_andnot_si128, _mm_blendv_epi8, _mm_cmpeq_epi8,
    _mm_cmpeq_epi16, _mm_cvtsi64_si128, _mm_loadu_si128, _mm_min_epu8, _mm_min_epu16,
    _mm_movemask_epi8, _mm_or_si128, _mm_packs_epi16, _mm_set_epi64x, _mm_set1_epi8,
    _mm_set1_epi16, _mm_setr_epi8, _mm_setzero_si128, _mm_shuffle_epi8, _mm_srli_epi16,
    _mm256_cmpgt_epi32, _mm256_cvtepu8_epi32, _mm256_loadu_si256, _mm256_movemask_epi8,
    _mm256_permutevar8x32_epi32, _mm256_set1_epi32, _mm256_storeu_si256, _mm256_xor_si256,
};

use crate::error::{ArborError, Result};
use crate::parallel::CacheLineAligned;
use crate::partition::{
    BundledSubFeatureWindow, PartitionEvalError, ScatterCursor, SplitDecision, SplitKind,
    oob_index_error,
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
}
