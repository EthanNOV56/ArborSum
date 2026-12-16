//! Runtime-dispatched `x86_64` AVX2 histogram accumulation, merge, and subtraction kernels.
//!
//! All `unsafe` code in `kernels/` is strictly confined to this file. Every `unsafe` block
//! performs at most one unsafe operation, carries a local `// SAFETY:` proof, derives SIMD
//! pointers from whole `HistBin` / `[HistBin; 2]` / `[u32; 8]` references (preserving full
//! Miri Strict Provenance), and produces 0-ULP IEEE-754 bit-exact output matching the safe
//! scalar reference implementation.

#![deny(unsafe_code)]

use core::arch::x86_64::{
    __m128d, __m256d, __m256i, _mm_add_pd, _mm_castsi128_ps, _mm_cvtps_pd, _mm_cvtsi64_si128,
    _mm_load_pd, _mm_store_pd, _mm256_add_epi32, _mm256_add_pd, _mm256_cmpgt_epi32,
    _mm256_loadu_pd, _mm256_loadu_si256, _mm256_movemask_epi8, _mm256_or_si256, _mm256_set1_epi32,
    _mm256_setzero_si256, _mm256_storeu_pd, _mm256_storeu_si256, _mm256_sub_epi32, _mm256_sub_pd,
    _mm256_xor_si256,
};
#[cfg(not(miri))]
use core::arch::x86_64::{_MM_HINT_T0, _mm_prefetch};

use crate::error::{ArborError, Result};
use crate::kernels::histogram::{
    SubtractionStatus, check_bin_cancellation, count_overflow_error, count_underflow_error,
    invalid_bin_error, oob_row_error,
};
use crate::parallel::CacheLineAligned;
use crate::types::{GradHess, HistBin};

/// Loads a single 16-byte aligned [`HistBin`] into a 128-bit `__m128d` register `[sum_grad, sum_hess]`.
#[inline]
#[target_feature(enable = "avx2")]
#[allow(unsafe_code)]
fn load_hist_bin(bin: &HistBin) -> __m128d {
    let ptr = core::ptr::from_ref(bin).cast::<f64>();
    // SAFETY: `bin` is a live shared reference to `HistBin` (`#[repr(C, align(16))]`,
    // 16-byte aligned, two contiguous initialized `f64` fields = 16 bytes with full 16B provenance).
    unsafe { _mm_load_pd(ptr) }
}

/// Stores a 128-bit `__m128d` register `[sum_grad, sum_hess]` into a 16-byte aligned [`HistBin`].
#[inline]
#[target_feature(enable = "avx2")]
#[allow(unsafe_code)]
fn store_hist_bin(bin: &mut HistBin, v: __m128d) {
    let ptr = core::ptr::from_mut(bin).cast::<f64>();
    // SAFETY: `bin` is a live exclusive mutable reference to `HistBin` (`#[repr(C, align(16))]`,
    // 16-byte aligned, two contiguous writable `f64` fields = 16 bytes with full 16B provenance).
    unsafe { _mm_store_pd(ptr, v) };
}

/// Loads two contiguous [`HistBin`]s (4 `f64` lanes = 32 bytes) into a 256-bit `__m256d` register.
#[inline]
#[target_feature(enable = "avx2")]
#[allow(unsafe_code)]
fn load_hist_pair(pair: &[HistBin; 2]) -> __m256d {
    let ptr = core::ptr::from_ref(pair).cast::<f64>();
    // SAFETY: `pair` is a live shared reference to `[HistBin; 2]` (4 contiguous initialized
    // `f64` values = 32 bytes with full 32B provenance); `_mm256_loadu_pd` imposes no 32B alignment.
    unsafe { _mm256_loadu_pd(ptr) }
}

/// Stores a 256-bit `__m256d` register into two contiguous [`HistBin`]s (32 bytes).
#[inline]
#[target_feature(enable = "avx2")]
#[allow(unsafe_code)]
fn store_hist_pair(pair: &mut [HistBin; 2], v: __m256d) {
    let ptr = core::ptr::from_mut(pair).cast::<f64>();
    // SAFETY: `pair` is a live exclusive mutable reference to `[HistBin; 2]` (4 contiguous
    // writable `f64` values = 32 bytes with full 32B provenance); `_mm256_storeu_pd` imposes no 32B alignment.
    unsafe { _mm256_storeu_pd(ptr, v) };
}

/// Loads 8 contiguous `u32` counts (32 bytes) into a 256-bit `__m256i` register.
#[inline]
#[target_feature(enable = "avx2")]
#[allow(unsafe_code)]
fn load_u32x8(chunk: &[u32; 8]) -> __m256i {
    let ptr = core::ptr::from_ref(chunk).cast::<__m256i>();
    // SAFETY: `chunk` is a live shared reference to `[u32; 8]` (32 contiguous initialized bytes
    // with full 32B provenance); `_mm256_loadu_si256` imposes no 32B alignment requirement.
    unsafe { _mm256_loadu_si256(ptr) }
}

/// Stores a 256-bit `__m256i` register into 8 contiguous `u32` counts (32 bytes).
#[inline]
#[target_feature(enable = "avx2")]
#[allow(unsafe_code)]
fn store_u32x8(chunk: &mut [u32; 8], v: __m256i) {
    let ptr = core::ptr::from_mut(chunk).cast::<__m256i>();
    // SAFETY: `chunk` is a live exclusive mutable reference to `[u32; 8]` (32 contiguous writable
    // bytes with full 32B provenance); `_mm256_storeu_si256` imposes no 32B alignment requirement.
    unsafe { _mm256_storeu_si256(ptr, v) };
}

/// Issues a non-architectural L1d hardware prefetch hint (`PREFETCHT0`).
///
/// Gated under `#[cfg(not(miri))]` because cache-hierarchy hints have no observable semantic effect.
#[inline]
#[target_feature(enable = "avx2")]
fn prefetch_t0(ptr: *const u8) {
    #[cfg(not(miri))]
    {
        let p = ptr.cast::<i8>();
        #[allow(unsafe_code, unused_unsafe)]
        // SAFETY: `PREFETCHT0` is a non-faulting architectural cache hint on `x86_64` that
        // never dereferences invalid memory or traps even for out-of-bounds addresses.
        // (`_mm_prefetch` is `unsafe` on Rust 1.88 MSRV and safe on newer toolchains.)
        unsafe {
            _mm_prefetch(p, _MM_HINT_T0);
        }
    }
    #[cfg(miri)]
    {
        let _ = ptr;
    }
}

/// Accumulates one `GradHess` pair (`f32, f32`) into a `HistBin` (`f64, f64`) using `vcvtps2pd`
/// + `vaddpd`, producing IEEE-754 0-ULP bit-identical results to `HistBin::accumulate`.
#[inline]
#[target_feature(enable = "avx2")]
fn accumulate_hist_bin_avx2(bin: &mut HistBin, gh: GradHess) {
    let packed = ((u64::from(gh.hess.to_bits()) << 32) | u64::from(gh.grad.to_bits())) as i64;
    let gh_f64 = _mm_cvtps_pd(_mm_castsi128_ps(_mm_cvtsi64_si128(packed)));
    let acc = load_hist_bin(bin);
    let sum = _mm_add_pd(acc, gh_f64);
    store_hist_bin(bin, sum);
}

/// 20 KiB L1d-resident 4-way stack accumulator breaking store-to-load forwarding stalls.
struct FourBufAccum {
    hist: [CacheLineAligned<[HistBin; 256]>; 4],
    cnt: [CacheLineAligned<[u32; 256]>; 4],
}

impl FourBufAccum {
    #[inline]
    fn zeroed() -> Self {
        Self {
            hist: [CacheLineAligned::new([HistBin::zero(); 256]); 4],
            cnt: [CacheLineAligned::new([0u32; 256]); 4],
        }
    }
}

/// Merges 4 stack-local histogram buffers in fixed left-associative order
/// `(((buf0 + buf1) + buf2) + buf3)` matching scalar accumulation to 0 ULPs.
#[inline]
#[target_feature(enable = "avx2")]
fn merge_4bufs_avx2(
    acc: &FourBufAccum,
    nb: usize,
    out_hist: &mut [HistBin],
    out_counts: &mut [u32],
) {
    let (out_pairs, out_rem) = out_hist[..nb].as_chunks_mut::<2>();
    let (b0_pairs, b0_rem) = acc.hist[0].value[..nb].as_chunks::<2>();
    let (b1_pairs, b1_rem) = acc.hist[1].value[..nb].as_chunks::<2>();
    let (b2_pairs, b2_rem) = acc.hist[2].value[..nb].as_chunks::<2>();
    let (b3_pairs, b3_rem) = acc.hist[3].value[..nb].as_chunks::<2>();

    for idx in 0..out_pairs.len() {
        let s01 = _mm256_add_pd(
            load_hist_pair(&b0_pairs[idx]),
            load_hist_pair(&b1_pairs[idx]),
        );
        let s012 = _mm256_add_pd(s01, load_hist_pair(&b2_pairs[idx]));
        let s0123 = _mm256_add_pd(s012, load_hist_pair(&b3_pairs[idx]));
        store_hist_pair(&mut out_pairs[idx], s0123);
    }
    if let Some(dst) = out_rem.first_mut() {
        let mut sum = b0_rem[0];
        sum.add_assign(b1_rem[0]);
        sum.add_assign(b2_rem[0]);
        sum.add_assign(b3_rem[0]);
        *dst = sum;
    }

    let (out_c8, out_crem) = out_counts[..nb].as_chunks_mut::<8>();
    let (c0_8, c0_rem) = acc.cnt[0].value[..nb].as_chunks::<8>();
    let (c1_8, c1_rem) = acc.cnt[1].value[..nb].as_chunks::<8>();
    let (c2_8, c2_rem) = acc.cnt[2].value[..nb].as_chunks::<8>();
    let (c3_8, c3_rem) = acc.cnt[3].value[..nb].as_chunks::<8>();

    for idx in 0..out_c8.len() {
        let s01 = _mm256_add_epi32(load_u32x8(&c0_8[idx]), load_u32x8(&c1_8[idx]));
        let s012 = _mm256_add_epi32(s01, load_u32x8(&c2_8[idx]));
        let s0123 = _mm256_add_epi32(s012, load_u32x8(&c3_8[idx]));
        store_u32x8(&mut out_c8[idx], s0123);
    }
    for idx in 0..out_crem.len() {
        out_crem[idx] = c0_rem[idx] + c1_rem[idx] + c2_rem[idx] + c3_rem[idx];
    }
}

#[cold]
#[inline(never)]
fn first_invalid_bin_4(bins4: [u8; 4], row_base: usize, num_bins: u16) -> ArborError {
    for (k, b) in bins4.into_iter().enumerate() {
        if u16::from(b) >= num_bins {
            return invalid_bin_error("build_histogram_dense_u8", row_base + k, b, num_bins);
        }
    }
    invalid_bin_error("build_histogram_dense_u8", row_base, bins4[0], num_bins)
}

#[cold]
#[inline(never)]
fn first_oob_row_4(idx4: [u32; 4], bins_len: usize) -> ArborError {
    for rid in idx4 {
        if (rid as usize) >= bins_len {
            return oob_row_error("build_histogram_dense_u8_indexed", rid, bins_len);
        }
    }
    oob_row_error("build_histogram_dense_u8_indexed", idx4[0], bins_len)
}

/// Monomorphized contiguous `DenseU8` AVX2 histogram accumulation (`FULL_U8 == (num_bins == 256)`).
#[target_feature(enable = "avx2")]
fn build_dense_u8_contiguous_monomorph<const FULL_U8: bool>(
    bins: &[u8],
    grads: &[GradHess],
    num_bins: u16,
    out_hist: &mut [HistBin],
    out_counts: &mut [u32],
) -> Result<()> {
    let nb = usize::from(num_bins);
    let nb_u8 = if FULL_U8 { 0u8 } else { num_bins as u8 };
    let n = bins.len();

    out_hist[..nb].fill(HistBin::zero());
    out_counts[..nb].fill(0);

    let multi_buf_threshold = (4 * nb).max(256);
    let (bin_chunks, bin_tail) = bins.as_chunks::<4>();
    let (gh_chunks, gh_tail) = grads.as_chunks::<4>();

    if n >= multi_buf_threshold {
        let mut acc = FourBufAccum::zeroed();

        for (chunk_idx, (&b4, &gh4)) in bin_chunks.iter().zip(gh_chunks.iter()).enumerate() {
            if !FULL_U8 && b4[0].max(b4[1]).max(b4[2]).max(b4[3]) >= nb_u8 {
                return Err(first_invalid_bin_4(b4, chunk_idx * 4, num_bins));
            }
            let i0 = usize::from(b4[0]);
            let i1 = usize::from(b4[1]);
            let i2 = usize::from(b4[2]);
            let i3 = usize::from(b4[3]);

            accumulate_hist_bin_avx2(&mut acc.hist[0].value[i0], gh4[0]);
            acc.cnt[0].value[i0] += 1;
            accumulate_hist_bin_avx2(&mut acc.hist[1].value[i1], gh4[1]);
            acc.cnt[1].value[i1] += 1;
            accumulate_hist_bin_avx2(&mut acc.hist[2].value[i2], gh4[2]);
            acc.cnt[2].value[i2] += 1;
            accumulate_hist_bin_avx2(&mut acc.hist[3].value[i3], gh4[3]);
            acc.cnt[3].value[i3] += 1;
        }

        merge_4bufs_avx2(&acc, nb, out_hist, out_counts);
    } else {
        for (chunk_idx, (&b4, &gh4)) in bin_chunks.iter().zip(gh_chunks.iter()).enumerate() {
            if !FULL_U8 && b4[0].max(b4[1]).max(b4[2]).max(b4[3]) >= nb_u8 {
                return Err(first_invalid_bin_4(b4, chunk_idx * 4, num_bins));
            }
            let i0 = usize::from(b4[0]);
            let i1 = usize::from(b4[1]);
            let i2 = usize::from(b4[2]);
            let i3 = usize::from(b4[3]);

            accumulate_hist_bin_avx2(&mut out_hist[i0], gh4[0]);
            out_counts[i0] += 1;
            accumulate_hist_bin_avx2(&mut out_hist[i1], gh4[1]);
            out_counts[i1] += 1;
            accumulate_hist_bin_avx2(&mut out_hist[i2], gh4[2]);
            out_counts[i2] += 1;
            accumulate_hist_bin_avx2(&mut out_hist[i3], gh4[3]);
            out_counts[i3] += 1;
        }
    }

    let tail_base = bin_chunks.len() * 4;
    for (k, (&b, &gh)) in bin_tail.iter().zip(gh_tail.iter()).enumerate() {
        if !FULL_U8 && b >= nb_u8 {
            return Err(invalid_bin_error(
                "build_histogram_dense_u8_contiguous",
                tail_base + k,
                b,
                num_bins,
            ));
        }
        let idx = usize::from(b);
        accumulate_hist_bin_avx2(&mut out_hist[idx], gh);
        out_counts[idx] += 1;
    }

    Ok(())
}

/// Monomorphized indexed `DenseU8` AVX2 histogram accumulation (`FULL_U8 == (num_bins == 256)`).
#[target_feature(enable = "avx2")]
fn build_dense_u8_indexed_monomorph<const FULL_U8: bool>(
    bins: &[u8],
    indices: &[u32],
    ordered_grads: &[GradHess],
    num_bins: u16,
    out_hist: &mut [HistBin],
    out_counts: &mut [u32],
) -> Result<()> {
    let nb = usize::from(num_bins);
    let nb_u8 = if FULL_U8 { 0u8 } else { num_bins as u8 };
    let n = indices.len();
    let bins_len = bins.len();

    out_hist[..nb].fill(HistBin::zero());
    out_counts[..nb].fill(0);

    let multi_buf_threshold = (4 * nb).max(256);
    let (idx_chunks, idx_tail) = indices.as_chunks::<4>();
    let (gh_chunks, gh_tail) = ordered_grads.as_chunks::<4>();

    if n >= multi_buf_threshold {
        let mut acc = FourBufAccum::zeroed();

        let bins_base = bins.as_ptr();
        let n_chunks = idx_chunks.len();
        for (chunk_idx, (&idx4, &gh4)) in idx_chunks.iter().zip(gh_chunks.iter()).enumerate() {
            // Software prefetch `PF_DIST = 32` rows (8 chunks) ahead.
            if chunk_idx + 8 < n_chunks {
                let pf = idx_chunks[chunk_idx + 8];
                prefetch_t0(bins_base.wrapping_add(pf[0] as usize));
                prefetch_t0(bins_base.wrapping_add(pf[1] as usize));
                prefetch_t0(bins_base.wrapping_add(pf[2] as usize));
                prefetch_t0(bins_base.wrapping_add(pf[3] as usize));
            }

            let r0 = idx4[0] as usize;
            let r1 = idx4[1] as usize;
            let r2 = idx4[2] as usize;
            let r3 = idx4[3] as usize;
            if r0 >= bins_len || r1 >= bins_len || r2 >= bins_len || r3 >= bins_len {
                return Err(first_oob_row_4(idx4, bins_len));
            }

            let b0 = bins[r0];
            let b1 = bins[r1];
            let b2 = bins[r2];
            let b3 = bins[r3];
            if !FULL_U8 && b0.max(b1).max(b2).max(b3) >= nb_u8 {
                return Err(first_invalid_bin_4(
                    [b0, b1, b2, b3],
                    chunk_idx * 4,
                    num_bins,
                ));
            }

            let i0 = usize::from(b0);
            let i1 = usize::from(b1);
            let i2 = usize::from(b2);
            let i3 = usize::from(b3);

            accumulate_hist_bin_avx2(&mut acc.hist[0].value[i0], gh4[0]);
            acc.cnt[0].value[i0] += 1;
            accumulate_hist_bin_avx2(&mut acc.hist[1].value[i1], gh4[1]);
            acc.cnt[1].value[i1] += 1;
            accumulate_hist_bin_avx2(&mut acc.hist[2].value[i2], gh4[2]);
            acc.cnt[2].value[i2] += 1;
            accumulate_hist_bin_avx2(&mut acc.hist[3].value[i3], gh4[3]);
            acc.cnt[3].value[i3] += 1;
        }

        merge_4bufs_avx2(&acc, nb, out_hist, out_counts);
    } else {
        for (chunk_idx, (&idx4, &gh4)) in idx_chunks.iter().zip(gh_chunks.iter()).enumerate() {
            let r0 = idx4[0] as usize;
            let r1 = idx4[1] as usize;
            let r2 = idx4[2] as usize;
            let r3 = idx4[3] as usize;
            if r0 >= bins_len || r1 >= bins_len || r2 >= bins_len || r3 >= bins_len {
                return Err(first_oob_row_4(idx4, bins_len));
            }

            let b0 = bins[r0];
            let b1 = bins[r1];
            let b2 = bins[r2];
            let b3 = bins[r3];
            if !FULL_U8 && b0.max(b1).max(b2).max(b3) >= nb_u8 {
                return Err(first_invalid_bin_4(
                    [b0, b1, b2, b3],
                    chunk_idx * 4,
                    num_bins,
                ));
            }

            let i0 = usize::from(b0);
            let i1 = usize::from(b1);
            let i2 = usize::from(b2);
            let i3 = usize::from(b3);

            accumulate_hist_bin_avx2(&mut out_hist[i0], gh4[0]);
            out_counts[i0] += 1;
            accumulate_hist_bin_avx2(&mut out_hist[i1], gh4[1]);
            out_counts[i1] += 1;
            accumulate_hist_bin_avx2(&mut out_hist[i2], gh4[2]);
            out_counts[i2] += 1;
            accumulate_hist_bin_avx2(&mut out_hist[i3], gh4[3]);
            out_counts[i3] += 1;
        }
    }

    let tail_base = idx_chunks.len() * 4;
    for (k, (&rid, &gh)) in idx_tail.iter().zip(gh_tail.iter()).enumerate() {
        let Some(&b) = bins.get(rid as usize) else {
            return Err(oob_row_error(
                "build_histogram_dense_u8_indexed",
                rid,
                bins_len,
            ));
        };
        if !FULL_U8 && b >= nb_u8 {
            return Err(invalid_bin_error(
                "build_histogram_dense_u8_indexed",
                tail_base + k,
                b,
                num_bins,
            ));
        }
        let idx = usize::from(b);
        accumulate_hist_bin_avx2(&mut out_hist[idx], gh);
        out_counts[idx] += 1;
    }

    Ok(())
}

#[target_feature(enable = "avx2")]
fn build_histogram_dense_u8_contiguous_avx2_inner(
    bins: &[u8],
    grads: &[GradHess],
    num_bins: u16,
    out_hist: &mut [HistBin],
    out_counts: &mut [u32],
) -> Result<()> {
    if num_bins == 256 {
        build_dense_u8_contiguous_monomorph::<true>(bins, grads, num_bins, out_hist, out_counts)
    } else {
        build_dense_u8_contiguous_monomorph::<false>(bins, grads, num_bins, out_hist, out_counts)
    }
}

#[target_feature(enable = "avx2")]
fn build_histogram_dense_u8_indexed_avx2_inner(
    bins: &[u8],
    indices: &[u32],
    ordered_grads: &[GradHess],
    num_bins: u16,
    out_hist: &mut [HistBin],
    out_counts: &mut [u32],
) -> Result<()> {
    if num_bins == 256 {
        build_dense_u8_indexed_monomorph::<true>(
            bins,
            indices,
            ordered_grads,
            num_bins,
            out_hist,
            out_counts,
        )
    } else {
        build_dense_u8_indexed_monomorph::<false>(
            bins,
            indices,
            ordered_grads,
            num_bins,
            out_hist,
            out_counts,
        )
    }
}

/// Vectorized in-place histogram merge (`dst_hist += src_hist`, `dst_counts += src_counts`),
/// validating against `u32` count overflow before mutating destination slices.
#[target_feature(enable = "avx2")]
fn merge_histograms_avx2_inner(
    dst_hist: &mut [HistBin],
    dst_counts: &mut [u32],
    src_hist: &[HistBin],
    src_counts: &[u32],
) -> Result<()> {
    // Pass 1: validate no `u32` count overflow across all lanes before mutating destination.
    let v_sign = _mm256_set1_epi32(i32::MIN);
    let mut v_overflow = _mm256_setzero_si256();
    let (dc8_ro, dcrem_ro) = dst_counts.as_chunks::<8>();
    let (sc8, screm) = src_counts.as_chunks::<8>();
    for (dc, sc) in dc8_ro.iter().zip(sc8.iter()) {
        let va = load_u32x8(dc);
        let vb = load_u32x8(sc);
        let vsum = _mm256_add_epi32(va, vb);
        // Unsigned `a + b < a` <=> `(a ^ sign) > (sum ^ sign)`.
        let ov = _mm256_cmpgt_epi32(_mm256_xor_si256(va, v_sign), _mm256_xor_si256(vsum, v_sign));
        v_overflow = _mm256_or_si256(v_overflow, ov);
    }
    if _mm256_movemask_epi8(v_overflow) != 0 {
        for (idx, (&a, &b)) in dst_counts.iter().zip(src_counts.iter()).enumerate() {
            if a.checked_add(b).is_none() {
                return Err(count_overflow_error("merge_histograms", idx, a, b));
            }
        }
    }
    let tail_base = dc8_ro.len() * 8;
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

    // Pass 2: exact AVX2 accumulation of bins (2 per `__m256d`) and counts (8 per `__m256i`).
    let (dst_pairs, dst_rem) = dst_hist.as_chunks_mut::<2>();
    let (src_pairs, src_rem) = src_hist.as_chunks::<2>();
    for (d, s) in dst_pairs.iter_mut().zip(src_pairs.iter()) {
        let sum = _mm256_add_pd(load_hist_pair(d), load_hist_pair(s));
        store_hist_pair(d, sum);
    }
    if let (Some(d), Some(&s)) = (dst_rem.first_mut(), src_rem.first()) {
        d.add_assign(s);
    }

    let (dc8_mut, dcrem_mut) = dst_counts.as_chunks_mut::<8>();
    for (d, s) in dc8_mut.iter_mut().zip(sc8.iter()) {
        let sum = _mm256_add_epi32(load_u32x8(d), load_u32x8(s));
        store_u32x8(d, sum);
    }
    for (d, &s) in dcrem_mut.iter_mut().zip(screm.iter()) {
        *d += s;
    }

    Ok(())
}

/// Validates `parent_counts[i] >= built_counts[i]` across all elements using AVX2 unsigned compare.
#[target_feature(enable = "avx2")]
fn validate_counts_ge_avx2(
    context: &'static str,
    parent_counts: &[u32],
    built_counts: &[u32],
) -> Result<()> {
    let v_sign = _mm256_set1_epi32(i32::MIN);
    let mut v_underflow = _mm256_setzero_si256();
    let (pc8, pcrem) = parent_counts.as_chunks::<8>();
    let (bc8, bcrem) = built_counts.as_chunks::<8>();

    for (pc, bc) in pc8.iter().zip(bc8.iter()) {
        let vp = load_u32x8(pc);
        let vb = load_u32x8(bc);
        // Unsigned `built > parent` <=> `(built ^ sign) > (parent ^ sign)`.
        let uf = _mm256_cmpgt_epi32(_mm256_xor_si256(vb, v_sign), _mm256_xor_si256(vp, v_sign));
        v_underflow = _mm256_or_si256(v_underflow, uf);
    }
    if _mm256_movemask_epi8(v_underflow) != 0 {
        for (idx, (&p, &b)) in parent_counts.iter().zip(built_counts.iter()).enumerate() {
            if p < b {
                return Err(count_underflow_error(context, idx, p, b));
            }
        }
    }
    let tail_base = pc8.len() * 8;
    for (k, (&p, &b)) in pcrem.iter().zip(bcrem.iter()).enumerate() {
        if p < b {
            return Err(count_underflow_error(context, tail_base + k, p, b));
        }
    }
    Ok(())
}

/// Out-of-place guarded AVX2 histogram subtraction (`dst = parent - built`).
#[target_feature(enable = "avx2")]
fn subtract_histograms_avx2_inner(
    parent_hist: &[HistBin],
    parent_counts: &[u32],
    built_hist: &[HistBin],
    built_counts: &[u32],
    dst_hist: &mut [HistBin],
    dst_counts: &mut [u32],
) -> Result<SubtractionStatus> {
    validate_counts_ge_avx2("subtract_histograms", parent_counts, built_counts)?;

    // Subtract counts 8 lanes at a time.
    let (pc8, pcrem) = parent_counts.as_chunks::<8>();
    let (bc8, bcrem) = built_counts.as_chunks::<8>();
    let (dc8, dcrem) = dst_counts.as_chunks_mut::<8>();
    for idx in 0..dc8.len() {
        let diff = _mm256_sub_epi32(load_u32x8(&pc8[idx]), load_u32x8(&bc8[idx]));
        store_u32x8(&mut dc8[idx], diff);
    }
    for idx in 0..dcrem.len() {
        dcrem[idx] = pcrem[idx] - bcrem[idx];
    }

    // Subtract `HistBin` pairs with `_mm256_sub_pd`, zeroing empty bins and applying the
    // exact 3-trigger cancellation predicate.
    let mut needs_recompute = false;
    let (p_pairs, p_rem) = parent_hist.as_chunks::<2>();
    let (s_pairs, s_rem) = built_hist.as_chunks::<2>();
    let (d_pairs, d_rem) = dst_hist.as_chunks_mut::<2>();
    let (dc_pairs, dc_rem) = dst_counts.as_chunks::<2>();

    for idx in 0..d_pairs.len() {
        let vdiff = _mm256_sub_pd(load_hist_pair(&p_pairs[idx]), load_hist_pair(&s_pairs[idx]));
        store_hist_pair(&mut d_pairs[idx], vdiff);

        if dc_pairs[idx][0] == 0 {
            d_pairs[idx][0] = HistBin::zero();
        } else if check_bin_cancellation(p_pairs[idx][0], s_pairs[idx][0], d_pairs[idx][0]) {
            needs_recompute = true;
        }

        if dc_pairs[idx][1] == 0 {
            d_pairs[idx][1] = HistBin::zero();
        } else if check_bin_cancellation(p_pairs[idx][1], s_pairs[idx][1], d_pairs[idx][1]) {
            needs_recompute = true;
        }
    }

    if let Some(d_last) = d_rem.first_mut() {
        if dc_rem[0] == 0 {
            *d_last = HistBin::zero();
        } else {
            let diff = HistBin::subtract(p_rem[0], s_rem[0]);
            *d_last = diff;
            if check_bin_cancellation(p_rem[0], s_rem[0], diff) {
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

/// In-place guarded AVX2 histogram subtraction (`parent_in_out -= built`).
#[target_feature(enable = "avx2")]
fn subtract_histograms_in_place_avx2_inner(
    parent_hist: &mut [HistBin],
    parent_counts: &mut [u32],
    built_hist: &[HistBin],
    built_counts: &[u32],
) -> Result<SubtractionStatus> {
    validate_counts_ge_avx2("subtract_histograms_in_place", parent_counts, built_counts)?;

    // Subtract counts in-place 8 lanes at a time.
    let (pc8, pcrem) = parent_counts.as_chunks_mut::<8>();
    let (bc8, bcrem) = built_counts.as_chunks::<8>();
    for idx in 0..pc8.len() {
        let diff = _mm256_sub_epi32(load_u32x8(&pc8[idx]), load_u32x8(&bc8[idx]));
        store_u32x8(&mut pc8[idx], diff);
    }
    for idx in 0..pcrem.len() {
        pcrem[idx] -= bcrem[idx];
    }

    // Subtract `HistBin` pairs in-place while retaining original parent values for cancellation checks.
    let mut needs_recompute = false;
    let (p_pairs, p_rem) = parent_hist.as_chunks_mut::<2>();
    let (s_pairs, s_rem) = built_hist.as_chunks::<2>();
    let (dc_pairs, dc_rem) = parent_counts.as_chunks::<2>();

    for idx in 0..p_pairs.len() {
        let orig_p0 = p_pairs[idx][0];
        let orig_p1 = p_pairs[idx][1];
        let vdiff = _mm256_sub_pd(load_hist_pair(&p_pairs[idx]), load_hist_pair(&s_pairs[idx]));
        store_hist_pair(&mut p_pairs[idx], vdiff);

        if dc_pairs[idx][0] == 0 {
            p_pairs[idx][0] = HistBin::zero();
        } else if check_bin_cancellation(orig_p0, s_pairs[idx][0], p_pairs[idx][0]) {
            needs_recompute = true;
        }

        if dc_pairs[idx][1] == 0 {
            p_pairs[idx][1] = HistBin::zero();
        } else if check_bin_cancellation(orig_p1, s_pairs[idx][1], p_pairs[idx][1]) {
            needs_recompute = true;
        }
    }

    if let Some(p_last) = p_rem.first_mut() {
        if dc_rem[0] == 0 {
            *p_last = HistBin::zero();
        } else {
            let orig_p = *p_last;
            let diff = HistBin::subtract(orig_p, s_rem[0]);
            *p_last = diff;
            if check_bin_cancellation(orig_p, s_rem[0], diff) {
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

/// Safe runtime-dispatched contiguous `DenseU8` AVX2 histogram entry point.
#[inline]
#[allow(unsafe_code)]
pub(crate) fn build_histogram_dense_u8_contiguous_avx2(
    bins: &[u8],
    grads: &[GradHess],
    num_bins: u16,
    out_hist: &mut [HistBin],
    out_counts: &mut [u32],
) -> Result<()> {
    assert!(
        std::arch::is_x86_feature_detected!("avx2"),
        "AVX2 histogram kernel requires runtime AVX2 support"
    );
    // SAFETY: The immediately preceding `assert!` verified runtime AVX2 support on this `x86_64` host.
    unsafe {
        build_histogram_dense_u8_contiguous_avx2_inner(bins, grads, num_bins, out_hist, out_counts)
    }
}

/// Safe runtime-dispatched indexed `DenseU8` AVX2 histogram entry point.
#[inline]
#[allow(unsafe_code)]
pub(crate) fn build_histogram_dense_u8_indexed_avx2(
    bins: &[u8],
    indices: &[u32],
    ordered_grads: &[GradHess],
    num_bins: u16,
    out_hist: &mut [HistBin],
    out_counts: &mut [u32],
) -> Result<()> {
    assert!(
        std::arch::is_x86_feature_detected!("avx2"),
        "AVX2 histogram kernel requires runtime AVX2 support"
    );
    // SAFETY: The immediately preceding `assert!` verified runtime AVX2 support on this `x86_64` host.
    unsafe {
        build_histogram_dense_u8_indexed_avx2_inner(
            bins,
            indices,
            ordered_grads,
            num_bins,
            out_hist,
            out_counts,
        )
    }
}

/// Safe runtime-dispatched AVX2 histogram merge entry point.
#[inline]
#[allow(unsafe_code)]
pub(crate) fn merge_histograms_avx2(
    dst_hist: &mut [HistBin],
    dst_counts: &mut [u32],
    src_hist: &[HistBin],
    src_counts: &[u32],
) -> Result<()> {
    assert!(
        std::arch::is_x86_feature_detected!("avx2"),
        "AVX2 histogram kernel requires runtime AVX2 support"
    );
    // SAFETY: The immediately preceding `assert!` verified runtime AVX2 support on this `x86_64` host.
    unsafe { merge_histograms_avx2_inner(dst_hist, dst_counts, src_hist, src_counts) }
}

/// Safe runtime-dispatched out-of-place guarded AVX2 histogram subtraction entry point.
#[inline]
#[allow(unsafe_code)]
pub(crate) fn subtract_histograms_avx2(
    parent_hist: &[HistBin],
    parent_counts: &[u32],
    built_hist: &[HistBin],
    built_counts: &[u32],
    dst_hist: &mut [HistBin],
    dst_counts: &mut [u32],
) -> Result<SubtractionStatus> {
    assert!(
        std::arch::is_x86_feature_detected!("avx2"),
        "AVX2 histogram kernel requires runtime AVX2 support"
    );
    // SAFETY: The immediately preceding `assert!` verified runtime AVX2 support on this `x86_64` host.
    unsafe {
        subtract_histograms_avx2_inner(
            parent_hist,
            parent_counts,
            built_hist,
            built_counts,
            dst_hist,
            dst_counts,
        )
    }
}

/// Safe runtime-dispatched in-place guarded AVX2 histogram subtraction entry point.
#[inline]
#[allow(unsafe_code)]
pub(crate) fn subtract_histograms_in_place_avx2(
    parent_hist: &mut [HistBin],
    parent_counts: &mut [u32],
    built_hist: &[HistBin],
    built_counts: &[u32],
) -> Result<SubtractionStatus> {
    assert!(
        std::arch::is_x86_feature_detected!("avx2"),
        "AVX2 histogram kernel requires runtime AVX2 support"
    );
    // SAFETY: The immediately preceding `assert!` verified runtime AVX2 support on this `x86_64` host.
    unsafe {
        subtract_histograms_in_place_avx2_inner(
            parent_hist,
            parent_counts,
            built_hist,
            built_counts,
        )
    }
}
