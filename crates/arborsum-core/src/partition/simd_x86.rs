//! Runtime-dispatched `x86_64` AVX2 8-wide LUT-compress sample partitioning kernels.
//!
//! All `unsafe` code in `partition/` is strictly confined to this file. Every unsafe block
//! performs at most one unsafe operation and carries a local `// SAFETY:` proof. Before any
//! unchecked load from `bins`, all 8 row indices in the current vector are bounds-checked
//! locally via unsigned AVX2 comparison (`idx < bins.len()`).

#![deny(unsafe_code)]

use core::arch::x86_64::{
    __m128i, __m256i, _mm_andnot_si128, _mm_cmpeq_epi8, _mm_cvtsi64_si128, _mm_min_epu8,
    _mm_movemask_epi8, _mm_or_si128, _mm_set1_epi8, _mm256_cmpgt_epi32, _mm256_cvtepu8_epi32,
    _mm256_loadu_si256, _mm256_movemask_epi8, _mm256_permutevar8x32_epi32, _mm256_set1_epi32,
    _mm256_storeu_si256, _mm256_xor_si256,
};

use crate::error::{ArborError, Result};
use crate::parallel::CacheLineAligned;
use crate::partition::{ScatterCursor, SplitDecision, SplitKind, oob_index_error};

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

/// Evaluates an 8-bit `left_mask` from 8 validated `u8` bins via a pre-folded 256-bit LUT.
#[inline]
const fn eval_8_bins_lut(bytes: [u8; 8], lut: &[u64; 4]) -> usize {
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
    let cnt = active.len();
    let mut i = 0usize;
    let mut n_left = 0usize;
    let mut n_right = 0usize;

    while let Some(&lanes) = active[i..].first_chunk::<8>() {
        let (v_idx, bytes) = checked_load_and_gather_8_bins_avx2(bins, lanes)?;
        let left_mask = eval_8_bins_lut(bytes, lut);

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
    let mut words = [0u64; 8];
    let mut left_count = 0u32;

    for (w_idx, chunk) in indices.chunks(64).enumerate() {
        let mut word = 0u64;
        let mut pos = 0usize;
        while let Some(&lanes) = chunk[pos..].first_chunk::<8>() {
            let (_, bytes) = checked_load_and_gather_8_bins_avx2(bins, lanes)?;
            let left_mask = eval_8_bins_lut(bytes, lut);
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

    #[test]
    fn eval_8_bins_lut_matches_bit_extraction() {
        let lut = [
            0xAAAA_AAAA_AAAA_AAAAu64,
            0x5555_5555_5555_5555u64,
            0x0F0F_0F0F_0F0F_0F0Fu64,
            0xF0F0_F0F0_F0F0_F0F0u64,
        ];
        let bytes = [0u8, 1, 64, 65, 128, 132, 192, 196];
        let mask = eval_8_bins_lut(bytes, &lut);
        let mut expected = 0usize;
        for (k, b) in bytes.into_iter().enumerate() {
            let bit = ((lut[(b >> 6) as usize] >> (b & 63)) & 1) as usize;
            expected |= bit << k;
        }
        assert_eq!(mask, expected);
    }
}
