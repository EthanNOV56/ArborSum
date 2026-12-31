//! Runtime-dispatched `x86_64` AVX2 histogram accumulation, merge, and subtraction kernels.
//!
//! All `unsafe` code in `kernels/` is strictly confined to this file. Every `unsafe` block
//! performs at most one unsafe operation, carries a local `// SAFETY:` proof, derives SIMD
//! pointers from whole `HistBin` / `[HistBin; 2]` / `[u32; 8]` references (preserving full
//! Miri Strict Provenance), and produces 0-ULP IEEE-754 bit-exact output matching the safe
//! scalar reference implementation.

#![deny(unsafe_code)]

use core::arch::x86_64::_mm256_and_si256;
use core::arch::x86_64::{
    __m128d, __m128i, __m256d, __m256i, _CMP_GE_OQ, _CMP_GT_OQ, _CMP_LE_OQ, _CMP_LT_OQ, _mm_add_pd,
    _mm_and_si128, _mm_castsi128_ps, _mm_cmpeq_epi8, _mm_cvtps_pd, _mm_load_pd, _mm_loadl_epi64,
    _mm_loadu_si128, _mm_max_epu8, _mm_min_epu8, _mm_movemask_epi8, _mm_set1_epi8, _mm_setzero_pd,
    _mm_srli_epi16, _mm_store_pd, _mm_storeu_si128, _mm_unpackhi_epi8, _mm_unpackhi_epi32,
    _mm_unpacklo_epi8, _mm_unpacklo_epi32, _mm256_add_epi32, _mm256_add_pd, _mm256_and_pd,
    _mm256_andnot_pd, _mm256_castpd128_pd256, _mm256_castsi256_pd, _mm256_castsi256_si128,
    _mm256_cmp_pd, _mm256_cmpeq_epi32, _mm256_cmpgt_epi32, _mm256_cvtepi32_epi64, _mm256_div_pd,
    _mm256_extracti128_si256, _mm256_insertf128_pd, _mm256_loadu_pd, _mm256_loadu_si256,
    _mm256_max_epu32, _mm256_max_pd, _mm256_movemask_epi8, _mm256_movemask_pd, _mm256_mul_pd,
    _mm256_or_pd, _mm256_or_si256, _mm256_set_epi64x, _mm256_set1_epi32, _mm256_set1_epi64x,
    _mm256_set1_pd, _mm256_setzero_pd, _mm256_setzero_si256, _mm256_storeu_pd, _mm256_storeu_si256,
    _mm256_sub_epi32, _mm256_sub_pd, _mm256_testz_si256, _mm256_unpackhi_pd, _mm256_unpacklo_pd,
    _mm256_xor_si256,
};
#[cfg(not(miri))]
use core::arch::x86_64::{_MM_HINT_T0, _mm_prefetch};
use core::ops::Range;

use crate::dataset::efb::INACTIVE_BUNDLE_BIN_SLOT;
use crate::error::{ArborError, Result};
use crate::kernels::histogram::{
    CANCELLATION_MG_SQ_LIMIT, CANCELLATION_R2_SAFE, CANCELLATION_RATIO_LIMIT,
    DENSE_U16_MAX_4BUF_BINS, HistAccumBufs, SubtractionStatus, UnconstrainedSplitWinner,
    check_bin_cancellation, child_sum_valid, count_overflow_error, count_underflow_error,
    invalid_bin_error, oob_row_error, right_sum_exact_suffix, unpack_u4_nibble,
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

/// Loads 4 contiguous `f64` lanes (32 bytes) into a 256-bit `__m256d` register with full 32B provenance.
#[inline]
#[target_feature(enable = "avx2")]
#[allow(unsafe_code)]
fn load_f64x4(chunk: &[f64; 4]) -> __m256d {
    let ptr = core::ptr::from_ref(chunk).cast::<f64>();
    // SAFETY: `chunk` is a live shared reference to `[f64; 4]` (4 contiguous initialized `f64`
    // values = 32 bytes with full 32B provenance); `_mm256_loadu_pd` imposes no 32B alignment requirement.
    unsafe { _mm256_loadu_pd(ptr) }
}

/// Stores a 256-bit `__m256d` register into 4 contiguous `f64` lanes (32 bytes) with full 32B provenance.
#[inline]
#[target_feature(enable = "avx2")]
#[allow(unsafe_code)]
fn store_f64x4(chunk: &mut [f64; 4], v: __m256d) {
    let ptr = core::ptr::from_mut(chunk).cast::<f64>();
    // SAFETY: `chunk` is a live exclusive mutable reference to `[f64; 4]` (4 contiguous writable
    // `f64` values = 32 bytes with full 32B provenance); `_mm256_storeu_pd` imposes no 32B alignment requirement.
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

/// Loads 16 contiguous `u8` bytes into a 128-bit `__m128i` register with exact 16B provenance.
#[inline]
#[target_feature(enable = "avx2")]
#[allow(unsafe_code)]
fn load_u8x16(chunk: &[u8; 16]) -> __m128i {
    let ptr = core::ptr::from_ref(chunk).cast::<__m128i>();
    // SAFETY: `chunk` is a live shared reference to `[u8; 16]` (16 contiguous initialized bytes
    // with full 16B provenance); `_mm_loadu_si128` imposes no 16B alignment requirement.
    unsafe { _mm_loadu_si128(ptr) }
}

/// Stores a 128-bit `__m128i` register into 16 contiguous `u8` bytes with exact 16B provenance.
#[inline]
#[target_feature(enable = "avx2")]
#[allow(unsafe_code)]
fn store_u8x16(chunk: &mut [u8; 16], v: __m128i) {
    let ptr = core::ptr::from_mut(chunk).cast::<__m128i>();
    // SAFETY: `chunk` is a live exclusive mutable reference to `[u8; 16]` (16 contiguous writable
    // bytes with full 16B provenance); `_mm_storeu_si128` imposes no 16B alignment requirement.
    unsafe { _mm_storeu_si128(ptr, v) };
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

/// Loads one [`GradHess`] (`(f32, f32)`, 8 bytes) directly into the low 64 bits of an XMM
/// register via `movq` (`_mm_loadl_epi64`) and widens to `[f64; 2]` via `vcvtps2pd` with zero
/// GPR<->XMM domain crossings.
#[inline]
#[target_feature(enable = "avx2")]
#[allow(unsafe_code)]
fn load_grad_hess_f64(gh: &GradHess) -> __m128d {
    let ptr = core::ptr::from_ref(gh).cast::<__m128i>();
    // SAFETY: `gh` is a live shared reference to `GradHess` (`#[repr(C)]`, two contiguous
    // initialized `f32` fields = 8 bytes with full 8B provenance); `_mm_loadl_epi64` reads
    // exactly 8 bytes without requiring 16-byte alignment.
    let raw64 = unsafe { _mm_loadl_epi64(ptr) };
    _mm_cvtps_pd(_mm_castsi128_ps(raw64))
}

/// Widens 4 contiguous [`GradHess`] pairs (`32` bytes) into 4 `[f64; 2]` XMM registers using
/// 4 direct 128-bit memory-operand `vcvtps2pd xmm, qword ptr [mem]` loads (zero GPR<->XMM domain
/// crossings and zero Port-5 `vextractf128` shuffle bottlenecks).
#[inline]
#[target_feature(enable = "avx2")]
fn load_grad_hess_4_f64(gh4: &[GradHess; 4]) -> [__m128d; 4] {
    [
        load_grad_hess_f64(&gh4[0]),
        load_grad_hess_f64(&gh4[1]),
        load_grad_hess_f64(&gh4[2]),
        load_grad_hess_f64(&gh4[3]),
    ]
}

/// Accumulates an already-widened `[f64; 2]` `(grad, hess)` vector into a [`HistBin`] using
/// `vaddpd`, producing IEEE-754 0-ULP bit-identical results to `HistBin::accumulate`.
#[inline]
#[target_feature(enable = "avx2")]
fn accumulate_hist_vec_avx2(bin: &mut HistBin, gh_f64: __m128d) {
    let acc = load_hist_bin(bin);
    let sum = _mm_add_pd(acc, gh_f64);
    store_hist_bin(bin, sum);
}

/// Accumulates one `GradHess` pair (`f32, f32`) into a `HistBin` (`f64, f64`) using direct
/// `_mm_loadl_epi64` + `vcvtps2pd` + `vaddpd` (zero GPR crossings, 0-ULP bit-identical).
#[inline]
#[target_feature(enable = "avx2")]
fn accumulate_hist_bin_avx2(bin: &mut HistBin, gh: &GradHess) {
    accumulate_hist_vec_avx2(bin, load_grad_hess_f64(gh));
}

/// Accumulates 4 contiguous `GradHess` pairs into `out_hist` at `bins4` in exact ascending
/// lane order `0, 1, 2, 3` using two 4-wide `_mm256_cvtps_pd` conversions (0-ULP identical).
#[inline]
#[target_feature(enable = "avx2")]
fn accumulate_hist_4_avx2(out_hist: &mut [HistBin], bins4: [usize; 4], gh4: &[GradHess; 4]) {
    let [g0, g1, g2, g3] = load_grad_hess_4_f64(gh4);
    accumulate_hist_vec_avx2(&mut out_hist[bins4[0]], g0);
    accumulate_hist_vec_avx2(&mut out_hist[bins4[1]], g1);
    accumulate_hist_vec_avx2(&mut out_hist[bins4[2]], g2);
    accumulate_hist_vec_avx2(&mut out_hist[bins4[3]], g3);
}

/// 1.25 KiB L1d-resident 4-way stack accumulator for `DenseU4` (`<= 16` bins).
struct FourBufAccum16 {
    hist: [CacheLineAligned<[HistBin; 16]>; 4],
    cnt: [CacheLineAligned<[u32; 16]>; 4],
}

/// 640 B L1d-resident 2-way stack accumulator for `DenseU4` (`<= 16` bins).
struct TwoBufAccum16 {
    hist: [CacheLineAligned<[HistBin; 16]>; 2],
    cnt: [CacheLineAligned<[u32; 16]>; 2],
}

/// 20 KiB L1d-resident 4-way stack accumulator for `DenseU8` (`<= 256` bins).
struct FourBufAccum {
    hist: [CacheLineAligned<[HistBin; 256]>; 4],
    cnt: [CacheLineAligned<[u32; 256]>; 4],
}

/// 10 KiB L1d-resident 2-way stack accumulator for `DenseU8` (`<= 256` bins) — fits two
/// active SMT siblings concurrently inside a `32 KiB` L1d (`2 * 10 KiB = 20 KiB < 32 KiB`).
struct TwoBufAccum {
    hist: [CacheLineAligned<[HistBin; 256]>; 2],
    cnt: [CacheLineAligned<[u32; 256]>; 2],
}

/// 30.0 KiB L1d-resident 4-way stack accumulator for `DenseU16` (`<= 384` bins).
struct FourBufAccum384 {
    hist: [CacheLineAligned<[HistBin; DENSE_U16_MAX_4BUF_BINS]>; 4],
    cnt: [CacheLineAligned<[u32; DENSE_U16_MAX_4BUF_BINS]>; 4],
}

/// 15.0 KiB L1d-resident 2-way stack accumulator for `DenseU16` (`<= 384` bins).
struct TwoBufAccum384 {
    hist: [CacheLineAligned<[HistBin; DENSE_U16_MAX_4BUF_BINS]>; 2],
    cnt: [CacheLineAligned<[u32; DENSE_U16_MAX_4BUF_BINS]>; 2],
}

const _: () = {
    assert!(core::mem::size_of::<FourBufAccum16>() == 1_280);
    assert!(core::mem::size_of::<TwoBufAccum16>() == 640);
    assert!(core::mem::size_of::<FourBufAccum>() == 20_480);
    assert!(core::mem::size_of::<TwoBufAccum>() == 10_240);
    assert!(core::mem::size_of::<FourBufAccum384>() == 30_720);
    assert!(core::mem::size_of::<TwoBufAccum384>() == 15_360);
};

impl FourBufAccum {
    #[inline]
    fn zeroed() -> Self {
        Self {
            hist: [CacheLineAligned::new([HistBin::zero(); 256]); 4],
            cnt: [CacheLineAligned::new([0u32; 256]); 4],
        }
    }
}

impl TwoBufAccum {
    #[inline]
    fn zeroed() -> Self {
        Self {
            hist: [CacheLineAligned::new([HistBin::zero(); 256]); 2],
            cnt: [CacheLineAligned::new([0u32; 256]); 2],
        }
    }
}

/// Merges 4 stack-local histogram slices in fixed left-associative order
/// `(((buf0 + buf1) + buf2) + buf3)` (or `dst + (((buf0 + buf1) + buf2) + buf3)` when
/// `OVERWRITE == false`), matching scalar accumulation to 0 ULPs.
#[inline]
#[target_feature(enable = "avx2")]
fn merge_4bufs_slices_avx2<const OVERWRITE: bool>(
    h: [&[HistBin]; 4],
    c: [&[u32]; 4],
    nb: usize,
    out_hist: &mut [HistBin],
    out_counts: &mut [u32],
) {
    let (out_pairs, out_rem) = out_hist[..nb].as_chunks_mut::<2>();
    let (b0_pairs, b0_rem) = h[0][..nb].as_chunks::<2>();
    let (b1_pairs, b1_rem) = h[1][..nb].as_chunks::<2>();
    let (b2_pairs, b2_rem) = h[2][..nb].as_chunks::<2>();
    let (b3_pairs, b3_rem) = h[3][..nb].as_chunks::<2>();

    for idx in 0..out_pairs.len() {
        let s01 = _mm256_add_pd(
            load_hist_pair(&b0_pairs[idx]),
            load_hist_pair(&b1_pairs[idx]),
        );
        let s012 = _mm256_add_pd(s01, load_hist_pair(&b2_pairs[idx]));
        let s0123 = _mm256_add_pd(s012, load_hist_pair(&b3_pairs[idx]));
        let final_v = if OVERWRITE {
            s0123
        } else {
            _mm256_add_pd(load_hist_pair(&out_pairs[idx]), s0123)
        };
        store_hist_pair(&mut out_pairs[idx], final_v);
    }
    if let Some(dst) = out_rem.first_mut() {
        let mut sum = b0_rem[0];
        sum.add_assign(b1_rem[0]);
        sum.add_assign(b2_rem[0]);
        sum.add_assign(b3_rem[0]);
        if OVERWRITE {
            *dst = sum;
        } else {
            dst.add_assign(sum);
        }
    }

    let (out_c8, out_crem) = out_counts[..nb].as_chunks_mut::<8>();
    let (c0_8, c0_rem) = c[0][..nb].as_chunks::<8>();
    let (c1_8, c1_rem) = c[1][..nb].as_chunks::<8>();
    let (c2_8, c2_rem) = c[2][..nb].as_chunks::<8>();
    let (c3_8, c3_rem) = c[3][..nb].as_chunks::<8>();

    for idx in 0..out_c8.len() {
        let s01 = _mm256_add_epi32(load_u32x8(&c0_8[idx]), load_u32x8(&c1_8[idx]));
        let s012 = _mm256_add_epi32(s01, load_u32x8(&c2_8[idx]));
        let s0123 = _mm256_add_epi32(s012, load_u32x8(&c3_8[idx]));
        let final_c = if OVERWRITE {
            s0123
        } else {
            _mm256_add_epi32(load_u32x8(&out_c8[idx]), s0123)
        };
        store_u32x8(&mut out_c8[idx], final_c);
    }
    for idx in 0..out_crem.len() {
        let sum = c0_rem[idx] + c1_rem[idx] + c2_rem[idx] + c3_rem[idx];
        if OVERWRITE {
            out_crem[idx] = sum;
        } else {
            out_crem[idx] += sum;
        }
    }
}

/// Merges 2 stack-local histogram slices in exact order `buf0 + buf1` (or `dst + (buf0 + buf1)`
/// when `OVERWRITE == false`), matching scalar accumulation to 0 ULPs.
#[inline]
#[target_feature(enable = "avx2")]
fn merge_2bufs_slices_avx2<const OVERWRITE: bool>(
    h: [&[HistBin]; 2],
    c: [&[u32]; 2],
    nb: usize,
    out_hist: &mut [HistBin],
    out_counts: &mut [u32],
) {
    let (out_pairs, out_rem) = out_hist[..nb].as_chunks_mut::<2>();
    let (b0_pairs, b0_rem) = h[0][..nb].as_chunks::<2>();
    let (b1_pairs, b1_rem) = h[1][..nb].as_chunks::<2>();

    for idx in 0..out_pairs.len() {
        let s01 = _mm256_add_pd(
            load_hist_pair(&b0_pairs[idx]),
            load_hist_pair(&b1_pairs[idx]),
        );
        let final_v = if OVERWRITE {
            s01
        } else {
            _mm256_add_pd(load_hist_pair(&out_pairs[idx]), s01)
        };
        store_hist_pair(&mut out_pairs[idx], final_v);
    }
    if let Some(dst) = out_rem.first_mut() {
        let mut sum = b0_rem[0];
        sum.add_assign(b1_rem[0]);
        if OVERWRITE {
            *dst = sum;
        } else {
            dst.add_assign(sum);
        }
    }

    let (out_c8, out_crem) = out_counts[..nb].as_chunks_mut::<8>();
    let (c0_8, c0_rem) = c[0][..nb].as_chunks::<8>();
    let (c1_8, c1_rem) = c[1][..nb].as_chunks::<8>();

    for idx in 0..out_c8.len() {
        let s01 = _mm256_add_epi32(load_u32x8(&c0_8[idx]), load_u32x8(&c1_8[idx]));
        let final_c = if OVERWRITE {
            s01
        } else {
            _mm256_add_epi32(load_u32x8(&out_c8[idx]), s01)
        };
        store_u32x8(&mut out_c8[idx], final_c);
    }
    for idx in 0..out_crem.len() {
        let sum = c0_rem[idx] + c1_rem[idx];
        if OVERWRITE {
            out_crem[idx] = sum;
        } else {
            out_crem[idx] += sum;
        }
    }
}

#[inline]
#[target_feature(enable = "avx2")]
fn merge_4bufs_into_avx2<const OVERWRITE: bool>(
    acc: &FourBufAccum,
    nb: usize,
    out_hist: &mut [HistBin],
    out_counts: &mut [u32],
) {
    merge_4bufs_slices_avx2::<OVERWRITE>(
        [
            &acc.hist[0].value,
            &acc.hist[1].value,
            &acc.hist[2].value,
            &acc.hist[3].value,
        ],
        [
            &acc.cnt[0].value,
            &acc.cnt[1].value,
            &acc.cnt[2].value,
            &acc.cnt[3].value,
        ],
        nb,
        out_hist,
        out_counts,
    );
}

#[inline]
#[target_feature(enable = "avx2")]
fn merge_2bufs_into_avx2<const OVERWRITE: bool>(
    acc: &TwoBufAccum,
    nb: usize,
    out_hist: &mut [HistBin],
    out_counts: &mut [u32],
) {
    merge_2bufs_slices_avx2::<OVERWRITE>(
        [&acc.hist[0].value, &acc.hist[1].value],
        [&acc.cnt[0].value, &acc.cnt[1].value],
        nb,
        out_hist,
        out_counts,
    );
}

#[inline]
#[target_feature(enable = "avx2")]
fn merge_4bufs_avx2(
    acc: &FourBufAccum,
    nb: usize,
    out_hist: &mut [HistBin],
    out_counts: &mut [u32],
) {
    merge_4bufs_into_avx2::<true>(acc, nb, out_hist, out_counts);
}

#[cold]
#[inline(never)]
fn first_invalid_bin_4(bins4: [u8; 4], row_base: usize, num_bins: u16) -> ArborError {
    for (k, b) in bins4.into_iter().enumerate() {
        if u16::from(b) >= num_bins {
            return invalid_bin_error(
                "build_histogram_dense_u8",
                row_base + k,
                u16::from(b),
                num_bins,
            );
        }
    }
    invalid_bin_error(
        "build_histogram_dense_u8",
        row_base,
        u16::from(bins4[0]),
        num_bins,
    )
}

#[cold]
#[inline(never)]
fn first_invalid_bin_4_u16(
    context: &'static str,
    bins4: [u16; 4],
    row_base: usize,
    num_bins: u16,
) -> ArborError {
    for (k, b) in bins4.into_iter().enumerate() {
        if b >= num_bins {
            return invalid_bin_error(context, row_base + k, b, num_bins);
        }
    }
    invalid_bin_error(context, row_base, bins4[0], num_bins)
}

#[cold]
#[inline(never)]
fn first_invalid_bin_32_u4(
    packed_bins: &[u8],
    row_start: usize,
    pos_base: usize,
    num_bins: u16,
) -> ArborError {
    for k in 0..32 {
        let b = unpack_u4_nibble(packed_bins, row_start + pos_base + k);
        if u16::from(b) >= num_bins {
            return invalid_bin_error(
                "build_histogram_dense_u4_contiguous",
                pos_base + k,
                u16::from(b),
                num_bins,
            );
        }
    }
    let b = unpack_u4_nibble(packed_bins, row_start + pos_base);
    invalid_bin_error(
        "build_histogram_dense_u4_contiguous",
        pos_base,
        u16::from(b),
        num_bins,
    )
}

#[cold]
#[inline(never)]
fn first_oob_row_4_ctx(context: &'static str, idx4: &[u32; 4], num_rows: usize) -> ArborError {
    for &rid in idx4 {
        if (rid as usize) >= num_rows {
            return oob_row_error(context, rid, num_rows);
        }
    }
    oob_row_error(context, idx4[0], num_rows)
}

#[cold]
#[inline(never)]
fn first_oob_row_4(idx4: &[u32; 4], bins_len: usize) -> ArborError {
    first_oob_row_4_ctx("build_histogram_dense_u8_indexed", idx4, bins_len)
}

/// Isolated `20 KiB` 4-buffer stack frame for contiguous `DenseU8`.
#[inline(never)]
#[target_feature(enable = "avx2")]
fn build_dense_u8_contiguous_4buf_avx2<const FULL_U8: bool, const OVERWRITE: bool>(
    bin_chunks: &[[u8; 4]],
    gh_chunks: &[[GradHess; 4]],
    num_bins: u16,
    out_hist: &mut [HistBin],
    out_counts: &mut [u32],
) -> Result<()> {
    let nb = usize::from(num_bins);
    let nb_u8 = if FULL_U8 { 0u8 } else { num_bins as u8 };
    let mut acc = FourBufAccum::zeroed();

    for (chunk_idx, (&b4, gh4)) in bin_chunks.iter().zip(gh_chunks.iter()).enumerate() {
        if !FULL_U8 && (b4[0] >= nb_u8 || b4[1] >= nb_u8 || b4[2] >= nb_u8 || b4[3] >= nb_u8) {
            return Err(first_invalid_bin_4(b4, chunk_idx * 4, num_bins));
        }
        let i0 = usize::from(b4[0]);
        let i1 = usize::from(b4[1]);
        let i2 = usize::from(b4[2]);
        let i3 = usize::from(b4[3]);

        let [g0, g1, g2, g3] = load_grad_hess_4_f64(gh4);
        accumulate_hist_vec_avx2(&mut acc.hist[0].value[i0], g0);
        acc.cnt[0].value[i0] += 1;
        accumulate_hist_vec_avx2(&mut acc.hist[1].value[i1], g1);
        acc.cnt[1].value[i1] += 1;
        accumulate_hist_vec_avx2(&mut acc.hist[2].value[i2], g2);
        acc.cnt[2].value[i2] += 1;
        accumulate_hist_vec_avx2(&mut acc.hist[3].value[i3], g3);
        acc.cnt[3].value[i3] += 1;
    }

    merge_4bufs_into_avx2::<OVERWRITE>(&acc, nb, out_hist, out_counts);
    Ok(())
}

/// Isolated `10 KiB` 2-buffer stack frame for contiguous `DenseU8` (`(r0,r1,r2,r3) -> (b0,b1,b0,b1)`).
#[inline(never)]
#[target_feature(enable = "avx2")]
fn build_dense_u8_contiguous_2buf_avx2<const FULL_U8: bool, const OVERWRITE: bool>(
    bin_chunks: &[[u8; 4]],
    gh_chunks: &[[GradHess; 4]],
    num_bins: u16,
    out_hist: &mut [HistBin],
    out_counts: &mut [u32],
) -> Result<()> {
    let nb = usize::from(num_bins);
    let nb_u8 = if FULL_U8 { 0u8 } else { num_bins as u8 };
    let mut acc = TwoBufAccum::zeroed();

    for (chunk_idx, (&b4, gh4)) in bin_chunks.iter().zip(gh_chunks.iter()).enumerate() {
        if !FULL_U8 && (b4[0] >= nb_u8 || b4[1] >= nb_u8 || b4[2] >= nb_u8 || b4[3] >= nb_u8) {
            return Err(first_invalid_bin_4(b4, chunk_idx * 4, num_bins));
        }
        let i0 = usize::from(b4[0]);
        let i1 = usize::from(b4[1]);
        let i2 = usize::from(b4[2]);
        let i3 = usize::from(b4[3]);

        let [g0, g1, g2, g3] = load_grad_hess_4_f64(gh4);
        accumulate_hist_vec_avx2(&mut acc.hist[0].value[i0], g0);
        acc.cnt[0].value[i0] += 1;
        accumulate_hist_vec_avx2(&mut acc.hist[1].value[i1], g1);
        acc.cnt[1].value[i1] += 1;
        accumulate_hist_vec_avx2(&mut acc.hist[0].value[i2], g2);
        acc.cnt[0].value[i2] += 1;
        accumulate_hist_vec_avx2(&mut acc.hist[1].value[i3], g3);
        acc.cnt[1].value[i3] += 1;
    }

    merge_2bufs_into_avx2::<OVERWRITE>(&acc, nb, out_hist, out_counts);
    Ok(())
}

/// Monomorphized contiguous `DenseU8` AVX2 histogram accumulation (`FULL_U8 == (num_bins == 256)`).
#[target_feature(enable = "avx2")]
fn build_dense_u8_contiguous_monomorph<const FULL_U8: bool, const OVERWRITE: bool>(
    bins: &[u8],
    grads: &[GradHess],
    num_bins: u16,
    bufs: HistAccumBufs,
    out_hist: &mut [HistBin],
    out_counts: &mut [u32],
) -> Result<()> {
    let nb = usize::from(num_bins);
    let nb_u8 = if FULL_U8 { 0u8 } else { num_bins as u8 };
    let n = bins.len();

    if OVERWRITE {
        out_hist[..nb].fill(HistBin::zero());
        out_counts[..nb].fill(0);
    }

    let (bin_chunks, bin_tail) = bins.as_chunks::<4>();
    let (gh_chunks, gh_tail) = grads.as_chunks::<4>();

    match bufs {
        HistAccumBufs::FourBuf if n >= (4 * nb).max(256) => {
            build_dense_u8_contiguous_4buf_avx2::<FULL_U8, OVERWRITE>(
                bin_chunks, gh_chunks, num_bins, out_hist, out_counts,
            )?;
        }
        HistAccumBufs::TwoBuf if n >= (2 * nb).max(128) => {
            build_dense_u8_contiguous_2buf_avx2::<FULL_U8, OVERWRITE>(
                bin_chunks, gh_chunks, num_bins, out_hist, out_counts,
            )?;
        }
        _ => {
            for (chunk_idx, (&b4, gh4)) in bin_chunks.iter().zip(gh_chunks.iter()).enumerate() {
                if !FULL_U8
                    && (b4[0] >= nb_u8 || b4[1] >= nb_u8 || b4[2] >= nb_u8 || b4[3] >= nb_u8)
                {
                    return Err(first_invalid_bin_4(b4, chunk_idx * 4, num_bins));
                }
                let i0 = usize::from(b4[0]);
                let i1 = usize::from(b4[1]);
                let i2 = usize::from(b4[2]);
                let i3 = usize::from(b4[3]);

                accumulate_hist_4_avx2(out_hist, [i0, i1, i2, i3], gh4);
                out_counts[i0] += 1;
                out_counts[i1] += 1;
                out_counts[i2] += 1;
                out_counts[i3] += 1;
            }
        }
    }

    let tail_base = bin_chunks.len() * 4;
    for (k, (&b, gh)) in bin_tail.iter().zip(gh_tail.iter()).enumerate() {
        if !FULL_U8 && b >= nb_u8 {
            return Err(invalid_bin_error(
                "build_histogram_dense_u8_contiguous",
                tail_base + k,
                u16::from(b),
                num_bins,
            ));
        }
        let idx = usize::from(b);
        accumulate_hist_bin_avx2(&mut out_hist[idx], gh);
        out_counts[idx] += 1;
    }

    Ok(())
}

/// Isolated `20 KiB` 4-buffer stack frame for indexed `DenseU8`.
#[inline(never)]
#[target_feature(enable = "avx2")]
fn build_dense_u8_indexed_4buf_avx2<const FULL_U8: bool, const OVERWRITE: bool>(
    bins: &[u8],
    idx_chunks: &[[u32; 4]],
    gh_chunks: &[[GradHess; 4]],
    num_bins: u16,
    out_hist: &mut [HistBin],
    out_counts: &mut [u32],
) -> Result<()> {
    const U8_L2_PREFETCH_ROWS: usize = 1_048_576;
    let nb = usize::from(num_bins);
    let nb_u8 = if FULL_U8 { 0u8 } else { num_bins as u8 };
    let bins_len = bins.len();
    let n_chunks = idx_chunks.len();
    let mut acc = FourBufAccum::zeroed();

    if bins_len > U8_L2_PREFETCH_ROWS {
        let bins_base = bins.as_ptr();
        let pf_end = n_chunks.saturating_sub(8);
        for chunk_idx in 0..pf_end {
            let pf = &idx_chunks[chunk_idx + 8];
            prefetch_t0(bins_base.wrapping_add(pf[0] as usize));
            prefetch_t0(bins_base.wrapping_add(pf[1] as usize));
            prefetch_t0(bins_base.wrapping_add(pf[2] as usize));
            prefetch_t0(bins_base.wrapping_add(pf[3] as usize));

            let idx4 = &idx_chunks[chunk_idx];
            let gh4 = &gh_chunks[chunk_idx];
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
            if !FULL_U8 && (b0 >= nb_u8 || b1 >= nb_u8 || b2 >= nb_u8 || b3 >= nb_u8) {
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
            let [g0, g1, g2, g3] = load_grad_hess_4_f64(gh4);
            accumulate_hist_vec_avx2(&mut acc.hist[0].value[i0], g0);
            acc.cnt[0].value[i0] += 1;
            accumulate_hist_vec_avx2(&mut acc.hist[1].value[i1], g1);
            acc.cnt[1].value[i1] += 1;
            accumulate_hist_vec_avx2(&mut acc.hist[2].value[i2], g2);
            acc.cnt[2].value[i2] += 1;
            accumulate_hist_vec_avx2(&mut acc.hist[3].value[i3], g3);
            acc.cnt[3].value[i3] += 1;
        }
        for chunk_idx in pf_end..n_chunks {
            let idx4 = &idx_chunks[chunk_idx];
            let gh4 = &gh_chunks[chunk_idx];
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
            if !FULL_U8 && (b0 >= nb_u8 || b1 >= nb_u8 || b2 >= nb_u8 || b3 >= nb_u8) {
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
            let [g0, g1, g2, g3] = load_grad_hess_4_f64(gh4);
            accumulate_hist_vec_avx2(&mut acc.hist[0].value[i0], g0);
            acc.cnt[0].value[i0] += 1;
            accumulate_hist_vec_avx2(&mut acc.hist[1].value[i1], g1);
            acc.cnt[1].value[i1] += 1;
            accumulate_hist_vec_avx2(&mut acc.hist[2].value[i2], g2);
            acc.cnt[2].value[i2] += 1;
            accumulate_hist_vec_avx2(&mut acc.hist[3].value[i3], g3);
            acc.cnt[3].value[i3] += 1;
        }
    } else {
        for chunk_idx in 0..n_chunks {
            let idx4 = &idx_chunks[chunk_idx];
            let gh4 = &gh_chunks[chunk_idx];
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
            if !FULL_U8 && (b0 >= nb_u8 || b1 >= nb_u8 || b2 >= nb_u8 || b3 >= nb_u8) {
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
            let [g0, g1, g2, g3] = load_grad_hess_4_f64(gh4);
            accumulate_hist_vec_avx2(&mut acc.hist[0].value[i0], g0);
            acc.cnt[0].value[i0] += 1;
            accumulate_hist_vec_avx2(&mut acc.hist[1].value[i1], g1);
            acc.cnt[1].value[i1] += 1;
            accumulate_hist_vec_avx2(&mut acc.hist[2].value[i2], g2);
            acc.cnt[2].value[i2] += 1;
            accumulate_hist_vec_avx2(&mut acc.hist[3].value[i3], g3);
            acc.cnt[3].value[i3] += 1;
        }
    }

    merge_4bufs_into_avx2::<OVERWRITE>(&acc, nb, out_hist, out_counts);
    Ok(())
}

/// Isolated `10 KiB` 2-buffer stack frame for indexed `DenseU8` (`(r0,r1,r2,r3) -> (b0,b1,b0,b1)`).
#[inline(never)]
#[target_feature(enable = "avx2")]
fn build_dense_u8_indexed_2buf_avx2<const FULL_U8: bool, const OVERWRITE: bool>(
    bins: &[u8],
    idx_chunks: &[[u32; 4]],
    gh_chunks: &[[GradHess; 4]],
    num_bins: u16,
    out_hist: &mut [HistBin],
    out_counts: &mut [u32],
) -> Result<()> {
    const U8_L2_PREFETCH_ROWS: usize = 1_048_576;
    let nb = usize::from(num_bins);
    let nb_u8 = if FULL_U8 { 0u8 } else { num_bins as u8 };
    let bins_len = bins.len();
    let n_chunks = idx_chunks.len();
    let mut acc = TwoBufAccum::zeroed();

    if bins_len > U8_L2_PREFETCH_ROWS {
        let bins_base = bins.as_ptr();
        let pf_end = n_chunks.saturating_sub(8);
        for chunk_idx in 0..pf_end {
            let pf = &idx_chunks[chunk_idx + 8];
            prefetch_t0(bins_base.wrapping_add(pf[0] as usize));
            prefetch_t0(bins_base.wrapping_add(pf[1] as usize));
            prefetch_t0(bins_base.wrapping_add(pf[2] as usize));
            prefetch_t0(bins_base.wrapping_add(pf[3] as usize));

            let idx4 = &idx_chunks[chunk_idx];
            let gh4 = &gh_chunks[chunk_idx];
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
            if !FULL_U8 && (b0 >= nb_u8 || b1 >= nb_u8 || b2 >= nb_u8 || b3 >= nb_u8) {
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
            let [g0, g1, g2, g3] = load_grad_hess_4_f64(gh4);
            accumulate_hist_vec_avx2(&mut acc.hist[0].value[i0], g0);
            acc.cnt[0].value[i0] += 1;
            accumulate_hist_vec_avx2(&mut acc.hist[1].value[i1], g1);
            acc.cnt[1].value[i1] += 1;
            accumulate_hist_vec_avx2(&mut acc.hist[0].value[i2], g2);
            acc.cnt[0].value[i2] += 1;
            accumulate_hist_vec_avx2(&mut acc.hist[1].value[i3], g3);
            acc.cnt[1].value[i3] += 1;
        }
        for chunk_idx in pf_end..n_chunks {
            let idx4 = &idx_chunks[chunk_idx];
            let gh4 = &gh_chunks[chunk_idx];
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
            if !FULL_U8 && (b0 >= nb_u8 || b1 >= nb_u8 || b2 >= nb_u8 || b3 >= nb_u8) {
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
            let [g0, g1, g2, g3] = load_grad_hess_4_f64(gh4);
            accumulate_hist_vec_avx2(&mut acc.hist[0].value[i0], g0);
            acc.cnt[0].value[i0] += 1;
            accumulate_hist_vec_avx2(&mut acc.hist[1].value[i1], g1);
            acc.cnt[1].value[i1] += 1;
            accumulate_hist_vec_avx2(&mut acc.hist[0].value[i2], g2);
            acc.cnt[0].value[i2] += 1;
            accumulate_hist_vec_avx2(&mut acc.hist[1].value[i3], g3);
            acc.cnt[1].value[i3] += 1;
        }
    } else {
        for chunk_idx in 0..n_chunks {
            let idx4 = &idx_chunks[chunk_idx];
            let gh4 = &gh_chunks[chunk_idx];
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
            if !FULL_U8 && (b0 >= nb_u8 || b1 >= nb_u8 || b2 >= nb_u8 || b3 >= nb_u8) {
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
            let [g0, g1, g2, g3] = load_grad_hess_4_f64(gh4);
            accumulate_hist_vec_avx2(&mut acc.hist[0].value[i0], g0);
            acc.cnt[0].value[i0] += 1;
            accumulate_hist_vec_avx2(&mut acc.hist[1].value[i1], g1);
            acc.cnt[1].value[i1] += 1;
            accumulate_hist_vec_avx2(&mut acc.hist[0].value[i2], g2);
            acc.cnt[0].value[i2] += 1;
            accumulate_hist_vec_avx2(&mut acc.hist[1].value[i3], g3);
            acc.cnt[1].value[i3] += 1;
        }
    }

    merge_2bufs_into_avx2::<OVERWRITE>(&acc, nb, out_hist, out_counts);
    Ok(())
}

/// Monomorphized indexed `DenseU8` AVX2 histogram accumulation (`FULL_U8 == (num_bins == 256)`).
#[target_feature(enable = "avx2")]
fn build_dense_u8_indexed_monomorph<const FULL_U8: bool, const OVERWRITE: bool>(
    bins: &[u8],
    indices: &[u32],
    ordered_grads: &[GradHess],
    num_bins: u16,
    bufs: HistAccumBufs,
    out_hist: &mut [HistBin],
    out_counts: &mut [u32],
) -> Result<()> {
    let nb = usize::from(num_bins);
    let nb_u8 = if FULL_U8 { 0u8 } else { num_bins as u8 };
    let n = indices.len().min(ordered_grads.len());
    let bins_len = bins.len();

    let out_hist = &mut out_hist[..nb];
    let out_counts = &mut out_counts[..nb];
    if OVERWRITE {
        out_hist.fill(HistBin::zero());
        out_counts.fill(0);
    }

    let (idx_chunks, idx_tail) = indices[..n].as_chunks::<4>();
    let (gh_chunks, gh_tail) = ordered_grads[..n].as_chunks::<4>();
    let n_chunks = idx_chunks.len();
    let gh_chunks = &gh_chunks[..n_chunks];

    match bufs {
        HistAccumBufs::FourBuf if n >= (4 * nb).max(256) => {
            build_dense_u8_indexed_4buf_avx2::<FULL_U8, OVERWRITE>(
                bins, idx_chunks, gh_chunks, num_bins, out_hist, out_counts,
            )?;
        }
        HistAccumBufs::TwoBuf if n >= (2 * nb).max(128) => {
            build_dense_u8_indexed_2buf_avx2::<FULL_U8, OVERWRITE>(
                bins, idx_chunks, gh_chunks, num_bins, out_hist, out_counts,
            )?;
        }
        _ => {
            for chunk_idx in 0..n_chunks {
                let idx4 = &idx_chunks[chunk_idx];
                let gh4 = &gh_chunks[chunk_idx];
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
                if !FULL_U8 && (b0 >= nb_u8 || b1 >= nb_u8 || b2 >= nb_u8 || b3 >= nb_u8) {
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
                accumulate_hist_4_avx2(out_hist, [i0, i1, i2, i3], gh4);
                out_counts[i0] += 1;
                out_counts[i1] += 1;
                out_counts[i2] += 1;
                out_counts[i3] += 1;
            }
        }
    }

    let tail_base = idx_chunks.len() * 4;
    for (k, (&rid, gh)) in idx_tail.iter().zip(gh_tail.iter()).enumerate() {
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
                u16::from(b),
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
fn build_histogram_dense_u8_contiguous_with_bufs_avx2_inner(
    bins: &[u8],
    grads: &[GradHess],
    num_bins: u16,
    bufs: HistAccumBufs,
    overwrite: bool,
    out_hist: &mut [HistBin],
    out_counts: &mut [u32],
) -> Result<()> {
    match (num_bins == 256, overwrite) {
        (true, true) => build_dense_u8_contiguous_monomorph::<true, true>(
            bins, grads, num_bins, bufs, out_hist, out_counts,
        ),
        (true, false) => build_dense_u8_contiguous_monomorph::<true, false>(
            bins, grads, num_bins, bufs, out_hist, out_counts,
        ),
        (false, true) => build_dense_u8_contiguous_monomorph::<false, true>(
            bins, grads, num_bins, bufs, out_hist, out_counts,
        ),
        (false, false) => build_dense_u8_contiguous_monomorph::<false, false>(
            bins, grads, num_bins, bufs, out_hist, out_counts,
        ),
    }
}

#[target_feature(enable = "avx2")]
#[allow(clippy::too_many_arguments)]
fn build_histogram_dense_u8_indexed_with_bufs_avx2_inner(
    bins: &[u8],
    indices: &[u32],
    ordered_grads: &[GradHess],
    num_bins: u16,
    bufs: HistAccumBufs,
    overwrite: bool,
    out_hist: &mut [HistBin],
    out_counts: &mut [u32],
) -> Result<()> {
    match (num_bins == 256, overwrite) {
        (true, true) => build_dense_u8_indexed_monomorph::<true, true>(
            bins,
            indices,
            ordered_grads,
            num_bins,
            bufs,
            out_hist,
            out_counts,
        ),
        (true, false) => build_dense_u8_indexed_monomorph::<true, false>(
            bins,
            indices,
            ordered_grads,
            num_bins,
            bufs,
            out_hist,
            out_counts,
        ),
        (false, true) => build_dense_u8_indexed_monomorph::<false, true>(
            bins,
            indices,
            ordered_grads,
            num_bins,
            bufs,
            out_hist,
            out_counts,
        ),
        (false, false) => build_dense_u8_indexed_monomorph::<false, false>(
            bins,
            indices,
            ordered_grads,
            num_bins,
            bufs,
            out_hist,
            out_counts,
        ),
    }
}

/// Monomorphized contiguous `DenseU4` AVX2 histogram accumulation (`FULL_U4 == (num_bins == 16)`).
#[target_feature(enable = "avx2")]
fn build_dense_u4_contiguous_monomorph<const FULL_U4: bool, const OVERWRITE: bool>(
    packed_bins: &[u8],
    row_range: Range<usize>,
    grads: &[GradHess],
    num_bins: u16,
    bufs: HistAccumBufs,
    out_hist: &mut [HistBin],
    out_counts: &mut [u32],
) -> Result<()> {
    const CTX: &str = "build_histogram_dense_u4_contiguous";
    let nb = usize::from(num_bins);
    let nb_u8 = if FULL_U4 { 16u8 } else { num_bins as u8 };
    let n = row_range.len();
    let start = row_range.start;

    if OVERWRITE {
        out_hist[..nb].fill(HistBin::zero());
        out_counts[..nb].fill(0);
    }

    let use_4buf = matches!(bufs, HistAccumBufs::FourBuf) && n >= (4 * nb).max(64);
    let use_2buf = matches!(bufs, HistAccumBufs::TwoBuf) && n >= (2 * nb).max(64);
    if use_4buf || use_2buf {
        let n_quads = n / 4;
        let tail_base = n_quads * 4;

        if use_4buf {
            let mut acc = FourBufAccum16 {
                hist: [CacheLineAligned::new([HistBin::zero(); 16]); 4],
                cnt: [CacheLineAligned::new([0u32; 16]); 4],
            };

            if (start & 1) == 0 {
                let mask_0f = _mm_set1_epi8(0x0F);
                let v_limit = _mm_set1_epi8((num_bins - 1) as i8);
                let n_blocks32 = n / 32;
                let start_byte = start >> 1;
                let (chunks16, _) =
                    packed_bins[start_byte..start_byte + n_blocks32 * 16].as_chunks::<16>();

                for (blk, chunk16) in chunks16.iter().enumerate() {
                    let pos_base = blk * 32;
                    let raw = load_u8x16(chunk16);
                    let v_lo = _mm_and_si128(raw, mask_0f);
                    let v_hi = _mm_and_si128(_mm_srli_epi16(raw, 4), mask_0f);
                    let rows_0_15 = _mm_unpacklo_epi8(v_lo, v_hi);
                    let rows_16_31 = _mm_unpackhi_epi8(v_lo, v_hi);

                    if !FULL_U4 {
                        let vmax = _mm_max_epu8(rows_0_15, rows_16_31);
                        let ok =
                            _mm_movemask_epi8(_mm_cmpeq_epi8(_mm_min_epu8(vmax, v_limit), vmax));
                        if ok != 0xFFFF {
                            return Err(first_invalid_bin_32_u4(
                                packed_bins,
                                start,
                                pos_base,
                                num_bins,
                            ));
                        }
                    }

                    let mut u0 = [0u8; 16];
                    let mut u1 = [0u8; 16];
                    store_u8x16(&mut u0, rows_0_15);
                    store_u8x16(&mut u1, rows_16_31);

                    let (gh_blk, _) = grads[pos_base..pos_base + 32].as_chunks::<4>();
                    for q in 0..4 {
                        let i0 = usize::from(u0[q * 4]);
                        let i1 = usize::from(u0[q * 4 + 1]);
                        let i2 = usize::from(u0[q * 4 + 2]);
                        let i3 = usize::from(u0[q * 4 + 3]);

                        let [g0, g1, g2, g3] = load_grad_hess_4_f64(&gh_blk[q]);
                        accumulate_hist_vec_avx2(&mut acc.hist[0].value[i0], g0);
                        acc.cnt[0].value[i0] += 1;
                        accumulate_hist_vec_avx2(&mut acc.hist[1].value[i1], g1);
                        acc.cnt[1].value[i1] += 1;
                        accumulate_hist_vec_avx2(&mut acc.hist[2].value[i2], g2);
                        acc.cnt[2].value[i2] += 1;
                        accumulate_hist_vec_avx2(&mut acc.hist[3].value[i3], g3);
                        acc.cnt[3].value[i3] += 1;
                    }
                    for q in 0..4 {
                        let i0 = usize::from(u1[q * 4]);
                        let i1 = usize::from(u1[q * 4 + 1]);
                        let i2 = usize::from(u1[q * 4 + 2]);
                        let i3 = usize::from(u1[q * 4 + 3]);

                        let [g0, g1, g2, g3] = load_grad_hess_4_f64(&gh_blk[4 + q]);
                        accumulate_hist_vec_avx2(&mut acc.hist[0].value[i0], g0);
                        acc.cnt[0].value[i0] += 1;
                        accumulate_hist_vec_avx2(&mut acc.hist[1].value[i1], g1);
                        acc.cnt[1].value[i1] += 1;
                        accumulate_hist_vec_avx2(&mut acc.hist[2].value[i2], g2);
                        acc.cnt[2].value[i2] += 1;
                        accumulate_hist_vec_avx2(&mut acc.hist[3].value[i3], g3);
                        acc.cnt[3].value[i3] += 1;
                    }
                }

                let (gh_rem_quads, _) = grads[n_blocks32 * 32..tail_base].as_chunks::<4>();
                for (q_idx, gh4) in gh_rem_quads.iter().enumerate() {
                    let pos = n_blocks32 * 32 + q_idx * 4;
                    let byte_idx = (start + pos) >> 1;
                    let byte0 = packed_bins[byte_idx];
                    let byte1 = packed_bins[byte_idx + 1];
                    let b0 = byte0 & 0x0F;
                    let b1 = byte0 >> 4;
                    let b2 = byte1 & 0x0F;
                    let b3 = byte1 >> 4;
                    if !FULL_U4 && b0.max(b1).max(b2).max(b3) >= nb_u8 {
                        return Err(first_invalid_bin_4_u16(
                            CTX,
                            [u16::from(b0), u16::from(b1), u16::from(b2), u16::from(b3)],
                            pos,
                            num_bins,
                        ));
                    }
                    let i0 = usize::from(b0);
                    let i1 = usize::from(b1);
                    let i2 = usize::from(b2);
                    let i3 = usize::from(b3);

                    let [g0, g1, g2, g3] = load_grad_hess_4_f64(gh4);
                    accumulate_hist_vec_avx2(&mut acc.hist[0].value[i0], g0);
                    acc.cnt[0].value[i0] += 1;
                    accumulate_hist_vec_avx2(&mut acc.hist[1].value[i1], g1);
                    acc.cnt[1].value[i1] += 1;
                    accumulate_hist_vec_avx2(&mut acc.hist[2].value[i2], g2);
                    acc.cnt[2].value[i2] += 1;
                    accumulate_hist_vec_avx2(&mut acc.hist[3].value[i3], g3);
                    acc.cnt[3].value[i3] += 1;
                }
            } else {
                let (gh_quads, _) = grads[..tail_base].as_chunks::<4>();
                for (q_idx, gh4) in gh_quads.iter().enumerate() {
                    let pos = q_idx * 4;
                    let r = start + pos;
                    let b0 = unpack_u4_nibble(packed_bins, r);
                    let b1 = unpack_u4_nibble(packed_bins, r + 1);
                    let b2 = unpack_u4_nibble(packed_bins, r + 2);
                    let b3 = unpack_u4_nibble(packed_bins, r + 3);
                    if !FULL_U4 && b0.max(b1).max(b2).max(b3) >= nb_u8 {
                        return Err(first_invalid_bin_4_u16(
                            CTX,
                            [u16::from(b0), u16::from(b1), u16::from(b2), u16::from(b3)],
                            pos,
                            num_bins,
                        ));
                    }
                    let i0 = usize::from(b0);
                    let i1 = usize::from(b1);
                    let i2 = usize::from(b2);
                    let i3 = usize::from(b3);

                    let [g0, g1, g2, g3] = load_grad_hess_4_f64(gh4);
                    accumulate_hist_vec_avx2(&mut acc.hist[0].value[i0], g0);
                    acc.cnt[0].value[i0] += 1;
                    accumulate_hist_vec_avx2(&mut acc.hist[1].value[i1], g1);
                    acc.cnt[1].value[i1] += 1;
                    accumulate_hist_vec_avx2(&mut acc.hist[2].value[i2], g2);
                    acc.cnt[2].value[i2] += 1;
                    accumulate_hist_vec_avx2(&mut acc.hist[3].value[i3], g3);
                    acc.cnt[3].value[i3] += 1;
                }
            }

            merge_4bufs_slices_avx2::<OVERWRITE>(
                [
                    &acc.hist[0].value,
                    &acc.hist[1].value,
                    &acc.hist[2].value,
                    &acc.hist[3].value,
                ],
                [
                    &acc.cnt[0].value,
                    &acc.cnt[1].value,
                    &acc.cnt[2].value,
                    &acc.cnt[3].value,
                ],
                nb,
                out_hist,
                out_counts,
            );
        } else {
            let mut acc = TwoBufAccum16 {
                hist: [CacheLineAligned::new([HistBin::zero(); 16]); 2],
                cnt: [CacheLineAligned::new([0u32; 16]); 2],
            };
            let (gh_quads, _) = grads[..tail_base].as_chunks::<4>();
            for (q_idx, gh4) in gh_quads.iter().enumerate() {
                let pos = q_idx * 4;
                let r = start + pos;
                let b0 = unpack_u4_nibble(packed_bins, r);
                let b1 = unpack_u4_nibble(packed_bins, r + 1);
                let b2 = unpack_u4_nibble(packed_bins, r + 2);
                let b3 = unpack_u4_nibble(packed_bins, r + 3);
                if !FULL_U4 && b0.max(b1).max(b2).max(b3) >= nb_u8 {
                    return Err(first_invalid_bin_4_u16(
                        CTX,
                        [u16::from(b0), u16::from(b1), u16::from(b2), u16::from(b3)],
                        pos,
                        num_bins,
                    ));
                }
                let i0 = usize::from(b0);
                let i1 = usize::from(b1);
                let i2 = usize::from(b2);
                let i3 = usize::from(b3);

                let [g0, g1, g2, g3] = load_grad_hess_4_f64(gh4);
                accumulate_hist_vec_avx2(&mut acc.hist[0].value[i0], g0);
                acc.cnt[0].value[i0] += 1;
                accumulate_hist_vec_avx2(&mut acc.hist[1].value[i1], g1);
                acc.cnt[1].value[i1] += 1;
                accumulate_hist_vec_avx2(&mut acc.hist[0].value[i2], g2);
                acc.cnt[0].value[i2] += 1;
                accumulate_hist_vec_avx2(&mut acc.hist[1].value[i3], g3);
                acc.cnt[1].value[i3] += 1;
            }
            merge_2bufs_slices_avx2::<OVERWRITE>(
                [&acc.hist[0].value, &acc.hist[1].value],
                [&acc.cnt[0].value, &acc.cnt[1].value],
                nb,
                out_hist,
                out_counts,
            );
        }

        for (k, gh) in grads[tail_base..].iter().enumerate() {
            let b = unpack_u4_nibble(packed_bins, start + tail_base + k);
            if !FULL_U4 && b >= nb_u8 {
                return Err(invalid_bin_error(
                    CTX,
                    tail_base + k,
                    u16::from(b),
                    num_bins,
                ));
            }
            let idx = usize::from(b);
            accumulate_hist_bin_avx2(&mut out_hist[idx], gh);
            out_counts[idx] += 1;
        }
    } else {
        for (pos, gh) in grads.iter().enumerate() {
            let b = unpack_u4_nibble(packed_bins, start + pos);
            if !FULL_U4 && b >= nb_u8 {
                return Err(invalid_bin_error(CTX, pos, u16::from(b), num_bins));
            }
            let idx = usize::from(b);
            accumulate_hist_bin_avx2(&mut out_hist[idx], gh);
            out_counts[idx] += 1;
        }
    }

    Ok(())
}

/// Loads one byte at `packed_bins[idx]` after caller bounds validation (`idx < packed_bins.len()`).
///
/// # Safety
/// Caller must guarantee `idx < packed_bins.len()`.
#[inline(always)]
#[allow(unsafe_code)]
unsafe fn load_u8_unchecked(packed_bins: &[u8], idx: usize) -> u8 {
    debug_assert!(idx < packed_bins.len());
    // SAFETY: Caller guarantees `idx < packed_bins.len()`.
    unsafe { *packed_bins.get_unchecked(idx) }
}

/// Extracts the 4-bit nibble for `row` from a loaded packed byte directly as `usize` without
/// variable-count `shr %cl` serialization across `%rcx` or extra `u8 -> usize` extensions.
#[inline(always)]
fn extract_u4_nibble_usize(byte: u8, row: usize) -> usize {
    let b = usize::from(byte);
    if (row & 1) == 0 { b & 0x0F } else { b >> 4 }
}

/// Monomorphized indexed `DenseU4` AVX2 histogram accumulation (`FULL_U4 == (num_bins == 16)`).
#[target_feature(enable = "avx2")]
#[allow(clippy::too_many_arguments)]
fn build_dense_u4_indexed_monomorph<const FULL_U4: bool, const OVERWRITE: bool>(
    packed_bins: &[u8],
    num_rows: usize,
    indices: &[u32],
    ordered_grads: &[GradHess],
    num_bins: u16,
    bufs: HistAccumBufs,
    out_hist: &mut [HistBin],
    out_counts: &mut [u32],
) -> Result<()> {
    const CTX: &str = "build_histogram_dense_u4_indexed";
    let nb = usize::from(num_bins);
    let nb_u8 = if FULL_U4 { 16u8 } else { num_bins as u8 };
    let nb_usize = if FULL_U4 { 16usize } else { nb };
    let n = indices.len().min(ordered_grads.len());
    assert!(
        num_rows.div_ceil(2) <= packed_bins.len(),
        "validated DenseU4 packed_bins length violated"
    );

    if OVERWRITE {
        out_hist[..nb].fill(HistBin::zero());
        out_counts[..nb].fill(0);
    }

    let use_4buf = matches!(bufs, HistAccumBufs::FourBuf) && n >= (4 * nb).max(64);
    let use_2buf = matches!(bufs, HistAccumBufs::TwoBuf) && n >= (2 * nb).max(64);
    let (idx_chunks, idx_tail) = indices[..n].as_chunks::<4>();
    let (gh_chunks, gh_tail) = ordered_grads[..n].as_chunks::<4>();
    let n_chunks = idx_chunks.len();
    let gh_chunks = &gh_chunks[..n_chunks];

    if use_4buf || use_2buf {
        const U4_L2_PREFETCH_BYTES: usize = 1_048_576;

        if use_4buf {
            let mut acc = FourBufAccum16 {
                hist: [CacheLineAligned::new([HistBin::zero(); 16]); 4],
                cnt: [CacheLineAligned::new([0u32; 16]); 4],
            };

            if packed_bins.len() > U4_L2_PREFETCH_BYTES {
                let packed_base = packed_bins.as_ptr();
                let pf_end = n_chunks.saturating_sub(8);
                for chunk_idx in 0..pf_end {
                    let pf = &idx_chunks[chunk_idx + 8];
                    prefetch_t0(packed_base.wrapping_add((pf[0] as usize) >> 1));
                    prefetch_t0(packed_base.wrapping_add((pf[1] as usize) >> 1));
                    prefetch_t0(packed_base.wrapping_add((pf[2] as usize) >> 1));
                    prefetch_t0(packed_base.wrapping_add((pf[3] as usize) >> 1));

                    let idx4 = &idx_chunks[chunk_idx];
                    let gh4 = &gh_chunks[chunk_idx];
                    let r0 = idx4[0] as usize;
                    let r1 = idx4[1] as usize;
                    let r2 = idx4[2] as usize;
                    let r3 = idx4[3] as usize;
                    if r0.max(r1).max(r2).max(r3) >= num_rows {
                        return Err(first_oob_row_4_ctx(CTX, idx4, num_rows));
                    }

                    // SAFETY: `r0..r3 < num_rows` and upfront `assert!` proves `(r >> 1) < packed_bins.len()`.
                    #[allow(unsafe_code)]
                    let (byte0, byte1, byte2, byte3) = (
                        unsafe { load_u8_unchecked(packed_bins, r0 >> 1) },
                        unsafe { load_u8_unchecked(packed_bins, r1 >> 1) },
                        unsafe { load_u8_unchecked(packed_bins, r2 >> 1) },
                        unsafe { load_u8_unchecked(packed_bins, r3 >> 1) },
                    );
                    let i0 = extract_u4_nibble_usize(byte0, r0);
                    let i1 = extract_u4_nibble_usize(byte1, r1);
                    let i2 = extract_u4_nibble_usize(byte2, r2);
                    let i3 = extract_u4_nibble_usize(byte3, r3);
                    if !FULL_U4 && i0.max(i1).max(i2).max(i3) >= nb_usize {
                        return Err(first_invalid_bin_4_u16(
                            CTX,
                            [i0 as u16, i1 as u16, i2 as u16, i3 as u16],
                            chunk_idx * 4,
                            num_bins,
                        ));
                    }

                    let [g0, g1, g2, g3] = load_grad_hess_4_f64(gh4);
                    accumulate_hist_vec_avx2(&mut acc.hist[0].value[i0], g0);
                    acc.cnt[0].value[i0] += 1;
                    accumulate_hist_vec_avx2(&mut acc.hist[1].value[i1], g1);
                    acc.cnt[1].value[i1] += 1;
                    accumulate_hist_vec_avx2(&mut acc.hist[2].value[i2], g2);
                    acc.cnt[2].value[i2] += 1;
                    accumulate_hist_vec_avx2(&mut acc.hist[3].value[i3], g3);
                    acc.cnt[3].value[i3] += 1;
                }
                for chunk_idx in pf_end..n_chunks {
                    let idx4 = &idx_chunks[chunk_idx];
                    let gh4 = &gh_chunks[chunk_idx];
                    let r0 = idx4[0] as usize;
                    let r1 = idx4[1] as usize;
                    let r2 = idx4[2] as usize;
                    let r3 = idx4[3] as usize;
                    if r0.max(r1).max(r2).max(r3) >= num_rows {
                        return Err(first_oob_row_4_ctx(CTX, idx4, num_rows));
                    }

                    // SAFETY: `r0..r3 < num_rows` and upfront `assert!` proves `(r >> 1) < packed_bins.len()`.
                    #[allow(unsafe_code)]
                    let (byte0, byte1, byte2, byte3) = (
                        unsafe { load_u8_unchecked(packed_bins, r0 >> 1) },
                        unsafe { load_u8_unchecked(packed_bins, r1 >> 1) },
                        unsafe { load_u8_unchecked(packed_bins, r2 >> 1) },
                        unsafe { load_u8_unchecked(packed_bins, r3 >> 1) },
                    );
                    let i0 = extract_u4_nibble_usize(byte0, r0);
                    let i1 = extract_u4_nibble_usize(byte1, r1);
                    let i2 = extract_u4_nibble_usize(byte2, r2);
                    let i3 = extract_u4_nibble_usize(byte3, r3);
                    if !FULL_U4 && i0.max(i1).max(i2).max(i3) >= nb_usize {
                        return Err(first_invalid_bin_4_u16(
                            CTX,
                            [i0 as u16, i1 as u16, i2 as u16, i3 as u16],
                            chunk_idx * 4,
                            num_bins,
                        ));
                    }

                    let [g0, g1, g2, g3] = load_grad_hess_4_f64(gh4);
                    accumulate_hist_vec_avx2(&mut acc.hist[0].value[i0], g0);
                    acc.cnt[0].value[i0] += 1;
                    accumulate_hist_vec_avx2(&mut acc.hist[1].value[i1], g1);
                    acc.cnt[1].value[i1] += 1;
                    accumulate_hist_vec_avx2(&mut acc.hist[2].value[i2], g2);
                    acc.cnt[2].value[i2] += 1;
                    accumulate_hist_vec_avx2(&mut acc.hist[3].value[i3], g3);
                    acc.cnt[3].value[i3] += 1;
                }
            } else {
                for (chunk_idx, (idx4, gh4)) in idx_chunks.iter().zip(gh_chunks.iter()).enumerate()
                {
                    let r0 = idx4[0] as usize;
                    let r1 = idx4[1] as usize;
                    let r2 = idx4[2] as usize;
                    let r3 = idx4[3] as usize;
                    if r0 >= num_rows || r1 >= num_rows || r2 >= num_rows || r3 >= num_rows {
                        return Err(first_oob_row_4_ctx(CTX, idx4, num_rows));
                    }

                    if FULL_U4 {
                        // SAFETY: `r0 < num_rows` and upfront `assert!` proves `(r0 >> 1) < packed_bins.len()`.
                        #[allow(unsafe_code)]
                        let byte0 = unsafe { load_u8_unchecked(packed_bins, r0 >> 1) };
                        let i0 = extract_u4_nibble_usize(byte0, r0);
                        accumulate_hist_bin_avx2(&mut acc.hist[0].value[i0], &gh4[0]);
                        acc.cnt[0].value[i0] += 1;

                        // SAFETY: `r1 < num_rows` and upfront `assert!` proves `(r1 >> 1) < packed_bins.len()`.
                        #[allow(unsafe_code)]
                        let byte1 = unsafe { load_u8_unchecked(packed_bins, r1 >> 1) };
                        let i1 = extract_u4_nibble_usize(byte1, r1);
                        accumulate_hist_bin_avx2(&mut acc.hist[1].value[i1], &gh4[1]);
                        acc.cnt[1].value[i1] += 1;

                        // SAFETY: `r2 < num_rows` and upfront `assert!` proves `(r2 >> 1) < packed_bins.len()`.
                        #[allow(unsafe_code)]
                        let byte2 = unsafe { load_u8_unchecked(packed_bins, r2 >> 1) };
                        let i2 = extract_u4_nibble_usize(byte2, r2);
                        accumulate_hist_bin_avx2(&mut acc.hist[2].value[i2], &gh4[2]);
                        acc.cnt[2].value[i2] += 1;

                        // SAFETY: `r3 < num_rows` and upfront `assert!` proves `(r3 >> 1) < packed_bins.len()`.
                        #[allow(unsafe_code)]
                        let byte3 = unsafe { load_u8_unchecked(packed_bins, r3 >> 1) };
                        let i3 = extract_u4_nibble_usize(byte3, r3);
                        accumulate_hist_bin_avx2(&mut acc.hist[3].value[i3], &gh4[3]);
                        acc.cnt[3].value[i3] += 1;
                    } else {
                        // SAFETY: `r0..r3 < num_rows` and upfront `assert!` proves `(r >> 1) < packed_bins.len()`.
                        #[allow(unsafe_code)]
                        let (byte0, byte1, byte2, byte3) = (
                            unsafe { load_u8_unchecked(packed_bins, r0 >> 1) },
                            unsafe { load_u8_unchecked(packed_bins, r1 >> 1) },
                            unsafe { load_u8_unchecked(packed_bins, r2 >> 1) },
                            unsafe { load_u8_unchecked(packed_bins, r3 >> 1) },
                        );
                        let i0 = extract_u4_nibble_usize(byte0, r0);
                        let i1 = extract_u4_nibble_usize(byte1, r1);
                        let i2 = extract_u4_nibble_usize(byte2, r2);
                        let i3 = extract_u4_nibble_usize(byte3, r3);
                        if i0.max(i1).max(i2).max(i3) >= nb_usize {
                            return Err(first_invalid_bin_4_u16(
                                CTX,
                                [i0 as u16, i1 as u16, i2 as u16, i3 as u16],
                                chunk_idx * 4,
                                num_bins,
                            ));
                        }

                        let [g0, g1, g2, g3] = load_grad_hess_4_f64(gh4);
                        accumulate_hist_vec_avx2(&mut acc.hist[0].value[i0], g0);
                        acc.cnt[0].value[i0] += 1;
                        accumulate_hist_vec_avx2(&mut acc.hist[1].value[i1], g1);
                        acc.cnt[1].value[i1] += 1;
                        accumulate_hist_vec_avx2(&mut acc.hist[2].value[i2], g2);
                        acc.cnt[2].value[i2] += 1;
                        accumulate_hist_vec_avx2(&mut acc.hist[3].value[i3], g3);
                        acc.cnt[3].value[i3] += 1;
                    }
                }
            }

            merge_4bufs_slices_avx2::<OVERWRITE>(
                [
                    &acc.hist[0].value,
                    &acc.hist[1].value,
                    &acc.hist[2].value,
                    &acc.hist[3].value,
                ],
                [
                    &acc.cnt[0].value,
                    &acc.cnt[1].value,
                    &acc.cnt[2].value,
                    &acc.cnt[3].value,
                ],
                nb,
                out_hist,
                out_counts,
            );
        } else {
            let mut acc = TwoBufAccum16 {
                hist: [CacheLineAligned::new([HistBin::zero(); 16]); 2],
                cnt: [CacheLineAligned::new([0u32; 16]); 2],
            };
            for (chunk_idx, (idx4, gh4)) in idx_chunks.iter().zip(gh_chunks.iter()).enumerate() {
                let r0 = idx4[0] as usize;
                let r1 = idx4[1] as usize;
                let r2 = idx4[2] as usize;
                let r3 = idx4[3] as usize;
                if r0.max(r1).max(r2).max(r3) >= num_rows {
                    return Err(first_oob_row_4_ctx(CTX, idx4, num_rows));
                }
                // SAFETY: `r0..r3 < num_rows` and upfront `assert!` proves `(r >> 1) < packed_bins.len()`.
                #[allow(unsafe_code)]
                let (byte0, byte1, byte2, byte3) = (
                    unsafe { load_u8_unchecked(packed_bins, r0 >> 1) },
                    unsafe { load_u8_unchecked(packed_bins, r1 >> 1) },
                    unsafe { load_u8_unchecked(packed_bins, r2 >> 1) },
                    unsafe { load_u8_unchecked(packed_bins, r3 >> 1) },
                );
                let i0 = extract_u4_nibble_usize(byte0, r0);
                let i1 = extract_u4_nibble_usize(byte1, r1);
                let i2 = extract_u4_nibble_usize(byte2, r2);
                let i3 = extract_u4_nibble_usize(byte3, r3);
                if !FULL_U4 && i0.max(i1).max(i2).max(i3) >= nb_usize {
                    return Err(first_invalid_bin_4_u16(
                        CTX,
                        [i0 as u16, i1 as u16, i2 as u16, i3 as u16],
                        chunk_idx * 4,
                        num_bins,
                    ));
                }

                let [g0, g1, g2, g3] = load_grad_hess_4_f64(gh4);
                accumulate_hist_vec_avx2(&mut acc.hist[0].value[i0], g0);
                acc.cnt[0].value[i0] += 1;
                accumulate_hist_vec_avx2(&mut acc.hist[1].value[i1], g1);
                acc.cnt[1].value[i1] += 1;
                accumulate_hist_vec_avx2(&mut acc.hist[0].value[i2], g2);
                acc.cnt[0].value[i2] += 1;
                accumulate_hist_vec_avx2(&mut acc.hist[1].value[i3], g3);
                acc.cnt[1].value[i3] += 1;
            }
            merge_2bufs_slices_avx2::<OVERWRITE>(
                [&acc.hist[0].value, &acc.hist[1].value],
                [&acc.cnt[0].value, &acc.cnt[1].value],
                nb,
                out_hist,
                out_counts,
            );
        }

        let tail_base = idx_chunks.len() * 4;
        for (k, (&rid, gh)) in idx_tail.iter().zip(gh_tail.iter()).enumerate() {
            if (rid as usize) >= num_rows {
                return Err(oob_row_error(CTX, rid, num_rows));
            }
            let b = unpack_u4_nibble(packed_bins, rid as usize);
            if !FULL_U4 && b >= nb_u8 {
                return Err(invalid_bin_error(
                    CTX,
                    tail_base + k,
                    u16::from(b),
                    num_bins,
                ));
            }
            let idx = usize::from(b);
            accumulate_hist_bin_avx2(&mut out_hist[idx], gh);
            out_counts[idx] += 1;
        }
    } else {
        for (pos, (&rid, gh)) in indices.iter().zip(ordered_grads.iter()).enumerate() {
            if (rid as usize) >= num_rows {
                return Err(oob_row_error(CTX, rid, num_rows));
            }
            let b = unpack_u4_nibble(packed_bins, rid as usize);
            if !FULL_U4 && b >= nb_u8 {
                return Err(invalid_bin_error(CTX, pos, u16::from(b), num_bins));
            }
            let idx = usize::from(b);
            accumulate_hist_bin_avx2(&mut out_hist[idx], gh);
            out_counts[idx] += 1;
        }
    }

    Ok(())
}

#[target_feature(enable = "avx2")]
#[allow(clippy::too_many_arguments)]
fn build_histogram_dense_u4_contiguous_with_bufs_avx2_inner(
    packed_bins: &[u8],
    row_range: Range<usize>,
    grads: &[GradHess],
    num_bins: u16,
    bufs: HistAccumBufs,
    overwrite: bool,
    out_hist: &mut [HistBin],
    out_counts: &mut [u32],
) -> Result<()> {
    match (num_bins == 16, overwrite) {
        (true, true) => build_dense_u4_contiguous_monomorph::<true, true>(
            packed_bins,
            row_range,
            grads,
            num_bins,
            bufs,
            out_hist,
            out_counts,
        ),
        (true, false) => build_dense_u4_contiguous_monomorph::<true, false>(
            packed_bins,
            row_range,
            grads,
            num_bins,
            bufs,
            out_hist,
            out_counts,
        ),
        (false, true) => build_dense_u4_contiguous_monomorph::<false, true>(
            packed_bins,
            row_range,
            grads,
            num_bins,
            bufs,
            out_hist,
            out_counts,
        ),
        (false, false) => build_dense_u4_contiguous_monomorph::<false, false>(
            packed_bins,
            row_range,
            grads,
            num_bins,
            bufs,
            out_hist,
            out_counts,
        ),
    }
}

#[target_feature(enable = "avx2")]
#[allow(clippy::too_many_arguments)]
fn build_histogram_dense_u4_indexed_with_bufs_avx2_inner(
    packed_bins: &[u8],
    num_rows: usize,
    indices: &[u32],
    ordered_grads: &[GradHess],
    num_bins: u16,
    bufs: HistAccumBufs,
    overwrite: bool,
    out_hist: &mut [HistBin],
    out_counts: &mut [u32],
) -> Result<()> {
    match (num_bins == 16, overwrite) {
        (true, true) => build_dense_u4_indexed_monomorph::<true, true>(
            packed_bins,
            num_rows,
            indices,
            ordered_grads,
            num_bins,
            bufs,
            out_hist,
            out_counts,
        ),
        (true, false) => build_dense_u4_indexed_monomorph::<true, false>(
            packed_bins,
            num_rows,
            indices,
            ordered_grads,
            num_bins,
            bufs,
            out_hist,
            out_counts,
        ),
        (false, true) => build_dense_u4_indexed_monomorph::<false, true>(
            packed_bins,
            num_rows,
            indices,
            ordered_grads,
            num_bins,
            bufs,
            out_hist,
            out_counts,
        ),
        (false, false) => build_dense_u4_indexed_monomorph::<false, false>(
            packed_bins,
            num_rows,
            indices,
            ordered_grads,
            num_bins,
            bufs,
            out_hist,
            out_counts,
        ),
    }
}

/// Regime A (`num_bins <= 384 && n >= 4 * num_bins`) AVX2 4-buffer stack accumulator (`30.0 KiB`)
/// for contiguous `DenseU16` histograms, isolated with `#[inline(never)]`.
#[inline(never)]
#[target_feature(enable = "avx2")]
fn build_dense_u16_contiguous_4buf_avx2<const OVERWRITE: bool>(
    slice: &[u16],
    grads: &[GradHess],
    num_bins: u16,
    out_hist: &mut [HistBin],
    out_counts: &mut [u32],
) -> Result<()> {
    const CTX: &str = "build_histogram_dense_u16_contiguous";
    let nb = usize::from(num_bins);
    let (bin_chunks, bin_tail) = slice.as_chunks::<4>();
    let (gh_chunks, gh_tail) = grads.as_chunks::<4>();

    let mut acc = FourBufAccum384 {
        hist: [CacheLineAligned::new([HistBin::zero(); DENSE_U16_MAX_4BUF_BINS]); 4],
        cnt: [CacheLineAligned::new([0u32; DENSE_U16_MAX_4BUF_BINS]); 4],
    };

    for (chunk_idx, (&b4, gh4)) in bin_chunks.iter().zip(gh_chunks.iter()).enumerate() {
        if b4[0] >= num_bins || b4[1] >= num_bins || b4[2] >= num_bins || b4[3] >= num_bins {
            return Err(first_invalid_bin_4_u16(CTX, b4, chunk_idx * 4, num_bins));
        }
        let i0 = usize::from(b4[0]);
        let i1 = usize::from(b4[1]);
        let i2 = usize::from(b4[2]);
        let i3 = usize::from(b4[3]);

        let [g0, g1, g2, g3] = load_grad_hess_4_f64(gh4);
        accumulate_hist_vec_avx2(&mut acc.hist[0].value[i0], g0);
        acc.cnt[0].value[i0] += 1;
        accumulate_hist_vec_avx2(&mut acc.hist[1].value[i1], g1);
        acc.cnt[1].value[i1] += 1;
        accumulate_hist_vec_avx2(&mut acc.hist[2].value[i2], g2);
        acc.cnt[2].value[i2] += 1;
        accumulate_hist_vec_avx2(&mut acc.hist[3].value[i3], g3);
        acc.cnt[3].value[i3] += 1;
    }

    merge_4bufs_slices_avx2::<OVERWRITE>(
        [
            &acc.hist[0].value,
            &acc.hist[1].value,
            &acc.hist[2].value,
            &acc.hist[3].value,
        ],
        [
            &acc.cnt[0].value,
            &acc.cnt[1].value,
            &acc.cnt[2].value,
            &acc.cnt[3].value,
        ],
        nb,
        out_hist,
        out_counts,
    );

    let tail_base = bin_chunks.len() * 4;
    for (k, (&b, gh)) in bin_tail.iter().zip(gh_tail.iter()).enumerate() {
        if b >= num_bins {
            return Err(invalid_bin_error(CTX, tail_base + k, b, num_bins));
        }
        let idx = usize::from(b);
        accumulate_hist_bin_avx2(&mut out_hist[idx], gh);
        out_counts[idx] += 1;
    }

    Ok(())
}

/// Isolated `15.0 KiB` 2-buffer stack accumulator for contiguous `DenseU16` (`num_bins <= 384`).
#[inline(never)]
#[target_feature(enable = "avx2")]
fn build_dense_u16_contiguous_2buf_avx2<const OVERWRITE: bool>(
    slice: &[u16],
    grads: &[GradHess],
    num_bins: u16,
    out_hist: &mut [HistBin],
    out_counts: &mut [u32],
) -> Result<()> {
    const CTX: &str = "build_histogram_dense_u16_contiguous";
    let nb = usize::from(num_bins);
    let (bin_chunks, bin_tail) = slice.as_chunks::<4>();
    let (gh_chunks, gh_tail) = grads.as_chunks::<4>();

    let mut acc = TwoBufAccum384 {
        hist: [CacheLineAligned::new([HistBin::zero(); DENSE_U16_MAX_4BUF_BINS]); 2],
        cnt: [CacheLineAligned::new([0u32; DENSE_U16_MAX_4BUF_BINS]); 2],
    };

    for (chunk_idx, (&b4, gh4)) in bin_chunks.iter().zip(gh_chunks.iter()).enumerate() {
        if b4[0] >= num_bins || b4[1] >= num_bins || b4[2] >= num_bins || b4[3] >= num_bins {
            return Err(first_invalid_bin_4_u16(CTX, b4, chunk_idx * 4, num_bins));
        }
        let i0 = usize::from(b4[0]);
        let i1 = usize::from(b4[1]);
        let i2 = usize::from(b4[2]);
        let i3 = usize::from(b4[3]);

        let [g0, g1, g2, g3] = load_grad_hess_4_f64(gh4);
        accumulate_hist_vec_avx2(&mut acc.hist[0].value[i0], g0);
        acc.cnt[0].value[i0] += 1;
        accumulate_hist_vec_avx2(&mut acc.hist[1].value[i1], g1);
        acc.cnt[1].value[i1] += 1;
        accumulate_hist_vec_avx2(&mut acc.hist[0].value[i2], g2);
        acc.cnt[0].value[i2] += 1;
        accumulate_hist_vec_avx2(&mut acc.hist[1].value[i3], g3);
        acc.cnt[1].value[i3] += 1;
    }

    merge_2bufs_slices_avx2::<OVERWRITE>(
        [&acc.hist[0].value, &acc.hist[1].value],
        [&acc.cnt[0].value, &acc.cnt[1].value],
        nb,
        out_hist,
        out_counts,
    );

    let tail_base = bin_chunks.len() * 4;
    for (k, (&b, gh)) in bin_tail.iter().zip(gh_tail.iter()).enumerate() {
        if b >= num_bins {
            return Err(invalid_bin_error(CTX, tail_base + k, b, num_bins));
        }
        let idx = usize::from(b);
        accumulate_hist_bin_avx2(&mut out_hist[idx], gh);
        out_counts[idx] += 1;
    }

    Ok(())
}

#[target_feature(enable = "avx2")]
fn build_histogram_dense_u16_contiguous_with_bufs_avx2_inner<const OVERWRITE: bool>(
    slice: &[u16],
    grads: &[GradHess],
    num_bins: u16,
    bufs: HistAccumBufs,
    out_hist: &mut [HistBin],
    out_counts: &mut [u32],
) -> Result<()> {
    const CTX: &str = "build_histogram_dense_u16_contiguous";
    let nb = usize::from(num_bins);
    let n = slice.len();

    if OVERWRITE {
        out_hist[..nb].fill(HistBin::zero());
        out_counts[..nb].fill(0);
    }

    if nb <= DENSE_U16_MAX_4BUF_BINS {
        match bufs {
            HistAccumBufs::FourBuf if n >= 4 * nb => {
                return build_dense_u16_contiguous_4buf_avx2::<OVERWRITE>(
                    slice, grads, num_bins, out_hist, out_counts,
                );
            }
            HistAccumBufs::TwoBuf if n >= 2 * nb => {
                return build_dense_u16_contiguous_2buf_avx2::<OVERWRITE>(
                    slice, grads, num_bins, out_hist, out_counts,
                );
            }
            _ => {}
        }
    }

    let (bin_chunks, bin_tail) = slice.as_chunks::<4>();
    let (gh_chunks, gh_tail) = grads.as_chunks::<4>();
    if nb > 2048 {
        let n_chunks = bin_chunks.len();
        let out_base = out_hist.as_ptr();
        for (chunk_idx, (&b4, gh4)) in bin_chunks.iter().zip(gh_chunks.iter()).enumerate() {
            if chunk_idx + 4 < n_chunks {
                let pf = bin_chunks[chunk_idx + 4];
                prefetch_t0(out_base.wrapping_add(usize::from(pf[0])).cast::<u8>());
                prefetch_t0(out_base.wrapping_add(usize::from(pf[1])).cast::<u8>());
                prefetch_t0(out_base.wrapping_add(usize::from(pf[2])).cast::<u8>());
                prefetch_t0(out_base.wrapping_add(usize::from(pf[3])).cast::<u8>());
            }
            if b4[0] >= num_bins || b4[1] >= num_bins || b4[2] >= num_bins || b4[3] >= num_bins {
                return Err(first_invalid_bin_4_u16(CTX, b4, chunk_idx * 4, num_bins));
            }
            let i0 = usize::from(b4[0]);
            let i1 = usize::from(b4[1]);
            let i2 = usize::from(b4[2]);
            let i3 = usize::from(b4[3]);

            accumulate_hist_4_avx2(out_hist, [i0, i1, i2, i3], gh4);
            out_counts[i0] += 1;
            out_counts[i1] += 1;
            out_counts[i2] += 1;
            out_counts[i3] += 1;
        }
    } else {
        for (chunk_idx, (&b4, gh4)) in bin_chunks.iter().zip(gh_chunks.iter()).enumerate() {
            if b4[0] >= num_bins || b4[1] >= num_bins || b4[2] >= num_bins || b4[3] >= num_bins {
                return Err(first_invalid_bin_4_u16(CTX, b4, chunk_idx * 4, num_bins));
            }
            let i0 = usize::from(b4[0]);
            let i1 = usize::from(b4[1]);
            let i2 = usize::from(b4[2]);
            let i3 = usize::from(b4[3]);

            accumulate_hist_4_avx2(out_hist, [i0, i1, i2, i3], gh4);
            out_counts[i0] += 1;
            out_counts[i1] += 1;
            out_counts[i2] += 1;
            out_counts[i3] += 1;
        }
    }

    let tail_base = bin_chunks.len() * 4;
    for (k, (&b, gh)) in bin_tail.iter().zip(gh_tail.iter()).enumerate() {
        if b >= num_bins {
            return Err(invalid_bin_error(CTX, tail_base + k, b, num_bins));
        }
        let idx = usize::from(b);
        accumulate_hist_bin_avx2(&mut out_hist[idx], gh);
        out_counts[idx] += 1;
    }

    Ok(())
}

/// L2 residency threshold for `u16` bin arrays (`524_288 * 2 B = 1 MiB`).
const U16_L2_PREFETCH_ROWS: usize = 524_288;

/// Regime A (`num_bins <= 384 && n >= 4 * num_bins`) AVX2 4-buffer stack accumulator (`30.0 KiB`)
/// for indexed `DenseU16` histograms, isolated with `#[inline(never)]`.
#[inline(never)]
#[target_feature(enable = "avx2")]
fn build_dense_u16_indexed_4buf_avx2<const OVERWRITE: bool>(
    bins: &[u16],
    indices: &[u32],
    ordered_grads: &[GradHess],
    num_bins: u16,
    out_hist: &mut [HistBin],
    out_counts: &mut [u32],
) -> Result<()> {
    const CTX: &str = "build_histogram_dense_u16_indexed";
    let nb = usize::from(num_bins);
    let bins_len = bins.len();
    let n = indices.len().min(ordered_grads.len());
    let (idx_chunks, idx_tail) = indices[..n].as_chunks::<4>();
    let (gh_chunks, gh_tail) = ordered_grads[..n].as_chunks::<4>();
    let n_chunks = idx_chunks.len();
    let gh_chunks = &gh_chunks[..n_chunks];

    let mut acc = FourBufAccum384 {
        hist: [CacheLineAligned::new([HistBin::zero(); DENSE_U16_MAX_4BUF_BINS]); 4],
        cnt: [CacheLineAligned::new([0u32; DENSE_U16_MAX_4BUF_BINS]); 4],
    };

    if bins_len > U16_L2_PREFETCH_ROWS {
        let bins_base = bins.as_ptr();
        let pf_end = n_chunks.saturating_sub(8);
        for chunk_idx in 0..pf_end {
            let pf = &idx_chunks[chunk_idx + 8];
            prefetch_t0(bins_base.wrapping_add(pf[0] as usize).cast::<u8>());
            prefetch_t0(bins_base.wrapping_add(pf[1] as usize).cast::<u8>());
            prefetch_t0(bins_base.wrapping_add(pf[2] as usize).cast::<u8>());
            prefetch_t0(bins_base.wrapping_add(pf[3] as usize).cast::<u8>());

            let idx4 = &idx_chunks[chunk_idx];
            let gh4 = &gh_chunks[chunk_idx];
            let r0 = idx4[0] as usize;
            let r1 = idx4[1] as usize;
            let r2 = idx4[2] as usize;
            let r3 = idx4[3] as usize;
            if r0 >= bins_len || r1 >= bins_len || r2 >= bins_len || r3 >= bins_len {
                return Err(first_oob_row_4_ctx(CTX, idx4, bins_len));
            }
            let b0 = bins[r0];
            let b1 = bins[r1];
            let b2 = bins[r2];
            let b3 = bins[r3];
            if b0 >= num_bins || b1 >= num_bins || b2 >= num_bins || b3 >= num_bins {
                return Err(first_invalid_bin_4_u16(
                    CTX,
                    [b0, b1, b2, b3],
                    chunk_idx * 4,
                    num_bins,
                ));
            }
            let i0 = usize::from(b0);
            let i1 = usize::from(b1);
            let i2 = usize::from(b2);
            let i3 = usize::from(b3);
            let [g0, g1, g2, g3] = load_grad_hess_4_f64(gh4);
            accumulate_hist_vec_avx2(&mut acc.hist[0].value[i0], g0);
            acc.cnt[0].value[i0] += 1;
            accumulate_hist_vec_avx2(&mut acc.hist[1].value[i1], g1);
            acc.cnt[1].value[i1] += 1;
            accumulate_hist_vec_avx2(&mut acc.hist[2].value[i2], g2);
            acc.cnt[2].value[i2] += 1;
            accumulate_hist_vec_avx2(&mut acc.hist[3].value[i3], g3);
            acc.cnt[3].value[i3] += 1;
        }
        for chunk_idx in pf_end..n_chunks {
            let idx4 = &idx_chunks[chunk_idx];
            let gh4 = &gh_chunks[chunk_idx];
            let r0 = idx4[0] as usize;
            let r1 = idx4[1] as usize;
            let r2 = idx4[2] as usize;
            let r3 = idx4[3] as usize;
            if r0 >= bins_len || r1 >= bins_len || r2 >= bins_len || r3 >= bins_len {
                return Err(first_oob_row_4_ctx(CTX, idx4, bins_len));
            }
            let b0 = bins[r0];
            let b1 = bins[r1];
            let b2 = bins[r2];
            let b3 = bins[r3];
            if b0 >= num_bins || b1 >= num_bins || b2 >= num_bins || b3 >= num_bins {
                return Err(first_invalid_bin_4_u16(
                    CTX,
                    [b0, b1, b2, b3],
                    chunk_idx * 4,
                    num_bins,
                ));
            }
            let i0 = usize::from(b0);
            let i1 = usize::from(b1);
            let i2 = usize::from(b2);
            let i3 = usize::from(b3);
            let [g0, g1, g2, g3] = load_grad_hess_4_f64(gh4);
            accumulate_hist_vec_avx2(&mut acc.hist[0].value[i0], g0);
            acc.cnt[0].value[i0] += 1;
            accumulate_hist_vec_avx2(&mut acc.hist[1].value[i1], g1);
            acc.cnt[1].value[i1] += 1;
            accumulate_hist_vec_avx2(&mut acc.hist[2].value[i2], g2);
            acc.cnt[2].value[i2] += 1;
            accumulate_hist_vec_avx2(&mut acc.hist[3].value[i3], g3);
            acc.cnt[3].value[i3] += 1;
        }
    } else {
        for chunk_idx in 0..n_chunks {
            let idx4 = &idx_chunks[chunk_idx];
            let gh4 = &gh_chunks[chunk_idx];
            let r0 = idx4[0] as usize;
            let r1 = idx4[1] as usize;
            let r2 = idx4[2] as usize;
            let r3 = idx4[3] as usize;
            if r0 >= bins_len || r1 >= bins_len || r2 >= bins_len || r3 >= bins_len {
                return Err(first_oob_row_4_ctx(CTX, idx4, bins_len));
            }
            let b0 = bins[r0];
            let b1 = bins[r1];
            let b2 = bins[r2];
            let b3 = bins[r3];
            if b0 >= num_bins || b1 >= num_bins || b2 >= num_bins || b3 >= num_bins {
                return Err(first_invalid_bin_4_u16(
                    CTX,
                    [b0, b1, b2, b3],
                    chunk_idx * 4,
                    num_bins,
                ));
            }
            let i0 = usize::from(b0);
            let i1 = usize::from(b1);
            let i2 = usize::from(b2);
            let i3 = usize::from(b3);
            let [g0, g1, g2, g3] = load_grad_hess_4_f64(gh4);
            accumulate_hist_vec_avx2(&mut acc.hist[0].value[i0], g0);
            acc.cnt[0].value[i0] += 1;
            accumulate_hist_vec_avx2(&mut acc.hist[1].value[i1], g1);
            acc.cnt[1].value[i1] += 1;
            accumulate_hist_vec_avx2(&mut acc.hist[2].value[i2], g2);
            acc.cnt[2].value[i2] += 1;
            accumulate_hist_vec_avx2(&mut acc.hist[3].value[i3], g3);
            acc.cnt[3].value[i3] += 1;
        }
    }

    merge_4bufs_slices_avx2::<OVERWRITE>(
        [
            &acc.hist[0].value,
            &acc.hist[1].value,
            &acc.hist[2].value,
            &acc.hist[3].value,
        ],
        [
            &acc.cnt[0].value,
            &acc.cnt[1].value,
            &acc.cnt[2].value,
            &acc.cnt[3].value,
        ],
        nb,
        out_hist,
        out_counts,
    );

    let tail_base = n_chunks * 4;
    for (k, (&rid, gh)) in idx_tail.iter().zip(gh_tail.iter()).enumerate() {
        let Some(&b) = bins.get(rid as usize) else {
            return Err(oob_row_error(CTX, rid, bins_len));
        };
        if b >= num_bins {
            return Err(invalid_bin_error(CTX, tail_base + k, b, num_bins));
        }
        let idx = usize::from(b);
        accumulate_hist_bin_avx2(&mut out_hist[idx], gh);
        out_counts[idx] += 1;
    }

    Ok(())
}

/// Isolated `15.0 KiB` 2-buffer stack accumulator for indexed `DenseU16` (`num_bins <= 384`).
#[inline(never)]
#[target_feature(enable = "avx2")]
fn build_dense_u16_indexed_2buf_avx2<const OVERWRITE: bool>(
    bins: &[u16],
    indices: &[u32],
    ordered_grads: &[GradHess],
    num_bins: u16,
    out_hist: &mut [HistBin],
    out_counts: &mut [u32],
) -> Result<()> {
    const CTX: &str = "build_histogram_dense_u16_indexed";
    let nb = usize::from(num_bins);
    let bins_len = bins.len();
    let n = indices.len().min(ordered_grads.len());
    let (idx_chunks, idx_tail) = indices[..n].as_chunks::<4>();
    let (gh_chunks, gh_tail) = ordered_grads[..n].as_chunks::<4>();
    let n_chunks = idx_chunks.len();
    let gh_chunks = &gh_chunks[..n_chunks];

    let mut acc = TwoBufAccum384 {
        hist: [CacheLineAligned::new([HistBin::zero(); DENSE_U16_MAX_4BUF_BINS]); 2],
        cnt: [CacheLineAligned::new([0u32; DENSE_U16_MAX_4BUF_BINS]); 2],
    };

    if bins_len > U16_L2_PREFETCH_ROWS {
        let bins_base = bins.as_ptr();
        let pf_end = n_chunks.saturating_sub(8);
        for chunk_idx in 0..pf_end {
            let pf = &idx_chunks[chunk_idx + 8];
            prefetch_t0(bins_base.wrapping_add(pf[0] as usize).cast::<u8>());
            prefetch_t0(bins_base.wrapping_add(pf[1] as usize).cast::<u8>());
            prefetch_t0(bins_base.wrapping_add(pf[2] as usize).cast::<u8>());
            prefetch_t0(bins_base.wrapping_add(pf[3] as usize).cast::<u8>());

            let idx4 = &idx_chunks[chunk_idx];
            let gh4 = &gh_chunks[chunk_idx];
            let r0 = idx4[0] as usize;
            let r1 = idx4[1] as usize;
            let r2 = idx4[2] as usize;
            let r3 = idx4[3] as usize;
            if r0 >= bins_len || r1 >= bins_len || r2 >= bins_len || r3 >= bins_len {
                return Err(first_oob_row_4_ctx(CTX, idx4, bins_len));
            }
            let b0 = bins[r0];
            let b1 = bins[r1];
            let b2 = bins[r2];
            let b3 = bins[r3];
            if b0 >= num_bins || b1 >= num_bins || b2 >= num_bins || b3 >= num_bins {
                return Err(first_invalid_bin_4_u16(
                    CTX,
                    [b0, b1, b2, b3],
                    chunk_idx * 4,
                    num_bins,
                ));
            }
            let i0 = usize::from(b0);
            let i1 = usize::from(b1);
            let i2 = usize::from(b2);
            let i3 = usize::from(b3);
            let [g0, g1, g2, g3] = load_grad_hess_4_f64(gh4);
            accumulate_hist_vec_avx2(&mut acc.hist[0].value[i0], g0);
            acc.cnt[0].value[i0] += 1;
            accumulate_hist_vec_avx2(&mut acc.hist[1].value[i1], g1);
            acc.cnt[1].value[i1] += 1;
            accumulate_hist_vec_avx2(&mut acc.hist[0].value[i2], g2);
            acc.cnt[0].value[i2] += 1;
            accumulate_hist_vec_avx2(&mut acc.hist[1].value[i3], g3);
            acc.cnt[1].value[i3] += 1;
        }
        for chunk_idx in pf_end..n_chunks {
            let idx4 = &idx_chunks[chunk_idx];
            let gh4 = &gh_chunks[chunk_idx];
            let r0 = idx4[0] as usize;
            let r1 = idx4[1] as usize;
            let r2 = idx4[2] as usize;
            let r3 = idx4[3] as usize;
            if r0 >= bins_len || r1 >= bins_len || r2 >= bins_len || r3 >= bins_len {
                return Err(first_oob_row_4_ctx(CTX, idx4, bins_len));
            }
            let b0 = bins[r0];
            let b1 = bins[r1];
            let b2 = bins[r2];
            let b3 = bins[r3];
            if b0 >= num_bins || b1 >= num_bins || b2 >= num_bins || b3 >= num_bins {
                return Err(first_invalid_bin_4_u16(
                    CTX,
                    [b0, b1, b2, b3],
                    chunk_idx * 4,
                    num_bins,
                ));
            }
            let i0 = usize::from(b0);
            let i1 = usize::from(b1);
            let i2 = usize::from(b2);
            let i3 = usize::from(b3);
            let [g0, g1, g2, g3] = load_grad_hess_4_f64(gh4);
            accumulate_hist_vec_avx2(&mut acc.hist[0].value[i0], g0);
            acc.cnt[0].value[i0] += 1;
            accumulate_hist_vec_avx2(&mut acc.hist[1].value[i1], g1);
            acc.cnt[1].value[i1] += 1;
            accumulate_hist_vec_avx2(&mut acc.hist[0].value[i2], g2);
            acc.cnt[0].value[i2] += 1;
            accumulate_hist_vec_avx2(&mut acc.hist[1].value[i3], g3);
            acc.cnt[1].value[i3] += 1;
        }
    } else {
        for chunk_idx in 0..n_chunks {
            let idx4 = &idx_chunks[chunk_idx];
            let gh4 = &gh_chunks[chunk_idx];
            let r0 = idx4[0] as usize;
            let r1 = idx4[1] as usize;
            let r2 = idx4[2] as usize;
            let r3 = idx4[3] as usize;
            if r0 >= bins_len || r1 >= bins_len || r2 >= bins_len || r3 >= bins_len {
                return Err(first_oob_row_4_ctx(CTX, idx4, bins_len));
            }
            let b0 = bins[r0];
            let b1 = bins[r1];
            let b2 = bins[r2];
            let b3 = bins[r3];
            if b0 >= num_bins || b1 >= num_bins || b2 >= num_bins || b3 >= num_bins {
                return Err(first_invalid_bin_4_u16(
                    CTX,
                    [b0, b1, b2, b3],
                    chunk_idx * 4,
                    num_bins,
                ));
            }
            let i0 = usize::from(b0);
            let i1 = usize::from(b1);
            let i2 = usize::from(b2);
            let i3 = usize::from(b3);
            let [g0, g1, g2, g3] = load_grad_hess_4_f64(gh4);
            accumulate_hist_vec_avx2(&mut acc.hist[0].value[i0], g0);
            acc.cnt[0].value[i0] += 1;
            accumulate_hist_vec_avx2(&mut acc.hist[1].value[i1], g1);
            acc.cnt[1].value[i1] += 1;
            accumulate_hist_vec_avx2(&mut acc.hist[0].value[i2], g2);
            acc.cnt[0].value[i2] += 1;
            accumulate_hist_vec_avx2(&mut acc.hist[1].value[i3], g3);
            acc.cnt[1].value[i3] += 1;
        }
    }

    merge_2bufs_slices_avx2::<OVERWRITE>(
        [&acc.hist[0].value, &acc.hist[1].value],
        [&acc.cnt[0].value, &acc.cnt[1].value],
        nb,
        out_hist,
        out_counts,
    );

    let tail_base = n_chunks * 4;
    for (k, (&rid, gh)) in idx_tail.iter().zip(gh_tail.iter()).enumerate() {
        let Some(&b) = bins.get(rid as usize) else {
            return Err(oob_row_error(CTX, rid, bins_len));
        };
        if b >= num_bins {
            return Err(invalid_bin_error(CTX, tail_base + k, b, num_bins));
        }
        let idx = usize::from(b);
        accumulate_hist_bin_avx2(&mut out_hist[idx], gh);
        out_counts[idx] += 1;
    }

    Ok(())
}

#[target_feature(enable = "avx2")]
fn build_histogram_dense_u16_indexed_with_bufs_avx2_inner<const OVERWRITE: bool>(
    bins: &[u16],
    indices: &[u32],
    ordered_grads: &[GradHess],
    num_bins: u16,
    bufs: HistAccumBufs,
    out_hist: &mut [HistBin],
    out_counts: &mut [u32],
) -> Result<()> {
    const CTX: &str = "build_histogram_dense_u16_indexed";
    let nb = usize::from(num_bins);
    let n = indices.len().min(ordered_grads.len());
    let bins_len = bins.len();

    let out_hist = &mut out_hist[..nb];
    let out_counts = &mut out_counts[..nb];
    if OVERWRITE {
        out_hist.fill(HistBin::zero());
        out_counts.fill(0);
    }

    if nb <= DENSE_U16_MAX_4BUF_BINS {
        match bufs {
            HistAccumBufs::FourBuf if n >= 4 * nb => {
                return build_dense_u16_indexed_4buf_avx2::<OVERWRITE>(
                    bins,
                    &indices[..n],
                    &ordered_grads[..n],
                    num_bins,
                    out_hist,
                    out_counts,
                );
            }
            HistAccumBufs::TwoBuf if n >= 2 * nb => {
                return build_dense_u16_indexed_2buf_avx2::<OVERWRITE>(
                    bins,
                    &indices[..n],
                    &ordered_grads[..n],
                    num_bins,
                    out_hist,
                    out_counts,
                );
            }
            _ => {}
        }
    }

    let (idx_chunks, idx_tail) = indices[..n].as_chunks::<4>();
    let (gh_chunks, gh_tail) = ordered_grads[..n].as_chunks::<4>();
    let n_chunks = idx_chunks.len();
    let gh_chunks = &gh_chunks[..n_chunks];

    if bins_len > U16_L2_PREFETCH_ROWS {
        let bins_base = bins.as_ptr();
        let pf_end = n_chunks.saturating_sub(8);
        for chunk_idx in 0..pf_end {
            let pf = &idx_chunks[chunk_idx + 8];
            prefetch_t0(bins_base.wrapping_add(pf[0] as usize).cast::<u8>());
            prefetch_t0(bins_base.wrapping_add(pf[1] as usize).cast::<u8>());
            prefetch_t0(bins_base.wrapping_add(pf[2] as usize).cast::<u8>());
            prefetch_t0(bins_base.wrapping_add(pf[3] as usize).cast::<u8>());

            let idx4 = &idx_chunks[chunk_idx];
            let gh4 = &gh_chunks[chunk_idx];
            let r0 = idx4[0] as usize;
            let r1 = idx4[1] as usize;
            let r2 = idx4[2] as usize;
            let r3 = idx4[3] as usize;
            if r0 >= bins_len || r1 >= bins_len || r2 >= bins_len || r3 >= bins_len {
                return Err(first_oob_row_4_ctx(CTX, idx4, bins_len));
            }
            let b0 = bins[r0];
            let b1 = bins[r1];
            let b2 = bins[r2];
            let b3 = bins[r3];
            if b0 >= num_bins || b1 >= num_bins || b2 >= num_bins || b3 >= num_bins {
                return Err(first_invalid_bin_4_u16(
                    CTX,
                    [b0, b1, b2, b3],
                    chunk_idx * 4,
                    num_bins,
                ));
            }
            let i0 = usize::from(b0);
            let i1 = usize::from(b1);
            let i2 = usize::from(b2);
            let i3 = usize::from(b3);
            accumulate_hist_4_avx2(out_hist, [i0, i1, i2, i3], gh4);
            out_counts[i0] += 1;
            out_counts[i1] += 1;
            out_counts[i2] += 1;
            out_counts[i3] += 1;
        }
        for chunk_idx in pf_end..n_chunks {
            let idx4 = &idx_chunks[chunk_idx];
            let gh4 = &gh_chunks[chunk_idx];
            let r0 = idx4[0] as usize;
            let r1 = idx4[1] as usize;
            let r2 = idx4[2] as usize;
            let r3 = idx4[3] as usize;
            if r0 >= bins_len || r1 >= bins_len || r2 >= bins_len || r3 >= bins_len {
                return Err(first_oob_row_4_ctx(CTX, idx4, bins_len));
            }
            let b0 = bins[r0];
            let b1 = bins[r1];
            let b2 = bins[r2];
            let b3 = bins[r3];
            if b0 >= num_bins || b1 >= num_bins || b2 >= num_bins || b3 >= num_bins {
                return Err(first_invalid_bin_4_u16(
                    CTX,
                    [b0, b1, b2, b3],
                    chunk_idx * 4,
                    num_bins,
                ));
            }
            let i0 = usize::from(b0);
            let i1 = usize::from(b1);
            let i2 = usize::from(b2);
            let i3 = usize::from(b3);
            let [g0, g1, g2, g3] = load_grad_hess_4_f64(gh4);
            accumulate_hist_vec_avx2(&mut out_hist[i0], g0);
            out_counts[i0] += 1;
            accumulate_hist_vec_avx2(&mut out_hist[i1], g1);
            out_counts[i1] += 1;
            accumulate_hist_vec_avx2(&mut out_hist[i2], g2);
            out_counts[i2] += 1;
            accumulate_hist_vec_avx2(&mut out_hist[i3], g3);
            out_counts[i3] += 1;
        }
    } else {
        for chunk_idx in 0..n_chunks {
            let idx4 = &idx_chunks[chunk_idx];
            let gh4 = &gh_chunks[chunk_idx];
            let r0 = idx4[0] as usize;
            let r1 = idx4[1] as usize;
            let r2 = idx4[2] as usize;
            let r3 = idx4[3] as usize;
            if r0 >= bins_len || r1 >= bins_len || r2 >= bins_len || r3 >= bins_len {
                return Err(first_oob_row_4_ctx(CTX, idx4, bins_len));
            }
            let b0 = bins[r0];
            let b1 = bins[r1];
            let b2 = bins[r2];
            let b3 = bins[r3];
            if b0 >= num_bins || b1 >= num_bins || b2 >= num_bins || b3 >= num_bins {
                return Err(first_invalid_bin_4_u16(
                    CTX,
                    [b0, b1, b2, b3],
                    chunk_idx * 4,
                    num_bins,
                ));
            }
            let i0 = usize::from(b0);
            let i1 = usize::from(b1);
            let i2 = usize::from(b2);
            let i3 = usize::from(b3);
            let [g0, g1, g2, g3] = load_grad_hess_4_f64(gh4);
            accumulate_hist_vec_avx2(&mut out_hist[i0], g0);
            out_counts[i0] += 1;
            accumulate_hist_vec_avx2(&mut out_hist[i1], g1);
            out_counts[i1] += 1;
            accumulate_hist_vec_avx2(&mut out_hist[i2], g2);
            out_counts[i2] += 1;
            accumulate_hist_vec_avx2(&mut out_hist[i3], g3);
            out_counts[i3] += 1;
        }
    }

    let tail_base = n_chunks * 4;
    for (k, (&rid, gh)) in idx_tail.iter().zip(gh_tail.iter()).enumerate() {
        let Some(&b) = bins.get(rid as usize) else {
            return Err(oob_row_error(CTX, rid, bins_len));
        };
        if b >= num_bins {
            return Err(invalid_bin_error(CTX, tail_base + k, b, num_bins));
        }
        let idx = usize::from(b);
        accumulate_hist_bin_avx2(&mut out_hist[idx], gh);
        out_counts[idx] += 1;
    }

    Ok(())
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

/// Hoisted 4-constant AVX2 cancellation guard (`abs_mask`, `abs_g_mask`, `r`, `inf`).
///
/// Fits entirely in YMM registers alongside streaming subtraction (`0` spills, `0` shuffles,
/// `0` `vsqrtsd` instructions on the common fast path).
#[derive(Clone, Copy)]
struct SubtractGuardConstsAvx2 {
    abs_mask: __m256d,
    abs_g_mask: __m256d,
    r: __m256d,
    inf: __m256d,
    zero_pd: __m256d,
    zero_i: __m256i,
}

impl SubtractGuardConstsAvx2 {
    #[inline]
    #[target_feature(enable = "avx2")]
    fn new() -> Self {
        Self {
            abs_mask: _mm256_set1_pd(f64::from_bits(0x7FFF_FFFF_FFFF_FFFF)),
            // Even lanes (`g`): clear sign bit (`|dg|`); odd lanes (`h`): preserve sign (`dh`).
            abs_g_mask: _mm256_castsi256_pd(_mm256_set_epi64x(-1i64, i64::MAX, -1i64, i64::MAX)),
            r: _mm256_set1_pd(CANCELLATION_RATIO_LIMIT),
            inf: _mm256_set1_pd(f64::INFINITY),
            zero_pd: _mm256_setzero_pd(),
            zero_i: _mm256_setzero_si256(),
        }
    }

    /// Expands 4 `i32` zero-count masks (`-1` iff `dc == 0`, else `0`) into two 4-`f64` lane masks
    /// covering `[bin0_g, bin0_h, bin1_g, bin1_h]` and `[bin2_g, bin2_h, bin3_g, bin3_h]`.
    #[inline]
    #[target_feature(enable = "avx2")]
    fn expand_zero_masks_4(z4: __m128i) -> (__m256d, __m256d) {
        let z01_pd = _mm256_castsi256_pd(_mm256_cvtepi32_epi64(_mm_unpacklo_epi32(z4, z4)));
        let z23_pd = _mm256_castsi256_pd(_mm256_cvtepi32_epi64(_mm_unpackhi_epi32(z4, z4)));
        (z01_pd, z23_pd)
    }

    /// Zero-shuffle, 5-op provably sound linear fast-accept check over 2 `HistBin`s
    /// `[g0, h0, g1, h1]`, given the already zero-masked difference `d_masked = andnot(z, p - s)`.
    ///
    /// Returns `(lin_ok, d_abs_g)` where:
    /// - `d_abs_g = [|dg0|, dh0, |dg1|, dh1]` on non-empty lanes and `0.0` on empty lanes,
    /// - `lin_ok` is all-1s on empty lanes (`z`) OR non-empty lanes satisfying
    ///   `max(|p|, |s|) <= R * d_abs_g` (which rejects `NaN`, `dh < 0`, `dh = -inf`, and Trigger 2/3).
    ///
    /// Combining `lin_ok` across 4 pairs with a single `(max(d_abs_g) < +inf)` check per 8 bins
    /// also rejects `+inf` on any non-empty lane.
    #[inline]
    #[target_feature(enable = "avx2")]
    fn fast_lin_pair(
        &self,
        p: __m256d,
        s: __m256d,
        d_masked: __m256d,
        z: __m256d,
    ) -> (__m256d, __m256d) {
        let m = _mm256_max_pd(
            _mm256_and_pd(p, self.abs_mask),
            _mm256_and_pd(s, self.abs_mask),
        );
        let d_abs_g = _mm256_and_pd(d_masked, self.abs_g_mask);
        let lin_ok = _mm256_cmp_pd::<_CMP_LE_OQ>(m, _mm256_mul_pd(self.r, d_abs_g));
        (_mm256_or_pd(lin_ok, z), d_abs_g)
    }
}

/// Secondary squared-guard / exact-fallback check over an 8-bin block when any lane falls outside
/// the linear `fast_lin_safe_2` region (e.g., near-zero-mean gradients or mixed empty bins).
/// Still avoids `sqrt()` on `>99.99%` of zero-mean bins via `check_bin_cancellation`.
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

/// Secondary squared-guard / exact-fallback check over a 2-bin pair for in-place subtraction
/// before overwriting `parent`.
#[cold]
#[inline(never)]
#[target_feature(enable = "avx2")]
fn check_2bins_cancellation_fallback(
    parent: &[HistBin; 2],
    sibling: &[HistBin; 2],
    d_pair: __m256d,
    dc: [u32; 2],
) -> bool {
    let mut diff = [HistBin::zero(); 2];
    store_hist_pair(&mut diff, d_pair);
    (dc[0] != 0 && check_bin_cancellation(parent[0], sibling[0], diff[0]))
        || (dc[1] != 0 && check_bin_cancellation(parent[1], sibling[1], diff[1]))
}

/// Out-of-place guarded AVX2 histogram subtraction (`dst = parent - built`).
///
/// Streams 8 bins per iteration with `_mm256_testz_si256` empty-block skip, zero-shuffle /
/// zero-spill `fast_lin_safe_2` cancellation fast-accept on dense non-empty blocks, branchless
/// empty-bin ghost zeroing on mixed blocks, and squared-guard + exact `sqrt()` cold fallback.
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

    let g = SubtractGuardConstsAvx2::new();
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
    // Splitting the loop keeps `needs_recompute` out of the hot block so LLVM schedules each
    // 2-bin `fast_lin_pair` immediately after its `vsubpd` with zero YMM register spills,
    // zero constant re-broadcasts, and a single amortized `max_d < +inf` check per 8 bins.
    let mut blk = 0usize;
    while blk < n_blk && !needs_recompute {
        let vp_cnt = load_u32x8(&pc8[blk]);
        let vb_cnt = load_u32x8(&bc8[blk]);
        let vd_cnt = _mm256_sub_epi32(vp_cnt, vb_cnt);
        store_u32x8(&mut dc8[blk], vd_cnt);

        let (d_pairs, _) = dh8[blk].as_chunks_mut::<2>();
        if _mm256_testz_si256(vd_cnt, vd_cnt) != 0 {
            store_hist_pair(&mut d_pairs[0], g.zero_pd);
            store_hist_pair(&mut d_pairs[1], g.zero_pd);
            store_hist_pair(&mut d_pairs[2], g.zero_pd);
            store_hist_pair(&mut d_pairs[3], g.zero_pd);
            blk += 1;
            continue;
        }

        let (p_pairs, _) = ph8[blk].as_chunks::<2>();
        let (s_pairs, _) = bh8[blk].as_chunks::<2>();
        let v_dc_zero = _mm256_cmpeq_epi32(vd_cnt, g.zero_i);

        let (z01, z23) =
            SubtractGuardConstsAvx2::expand_zero_masks_4(_mm256_castsi256_si128(v_dc_zero));

        let p01 = load_hist_pair(&p_pairs[0]);
        let s01 = load_hist_pair(&s_pairs[0]);
        let d01 = _mm256_andnot_pd(z01, _mm256_sub_pd(p01, s01));
        store_hist_pair(&mut d_pairs[0], d01);
        let (ok01, da01) = g.fast_lin_pair(p01, s01, d01, z01);

        let p23 = load_hist_pair(&p_pairs[1]);
        let s23 = load_hist_pair(&s_pairs[1]);
        let d23 = _mm256_andnot_pd(z23, _mm256_sub_pd(p23, s23));
        store_hist_pair(&mut d_pairs[1], d23);
        let (ok23, da23) = g.fast_lin_pair(p23, s23, d23, z23);

        let mut all_ok = _mm256_and_pd(ok01, ok23);
        let mut max_d = _mm256_max_pd(da01, da23);

        let (z45, z67) =
            SubtractGuardConstsAvx2::expand_zero_masks_4(_mm256_extracti128_si256::<1>(v_dc_zero));

        let p45 = load_hist_pair(&p_pairs[2]);
        let s45 = load_hist_pair(&s_pairs[2]);
        let d45 = _mm256_andnot_pd(z45, _mm256_sub_pd(p45, s45));
        store_hist_pair(&mut d_pairs[2], d45);
        let (ok45, da45) = g.fast_lin_pair(p45, s45, d45, z45);
        all_ok = _mm256_and_pd(all_ok, ok45);
        max_d = _mm256_max_pd(max_d, da45);

        let p67 = load_hist_pair(&p_pairs[3]);
        let s67 = load_hist_pair(&s_pairs[3]);
        let d67 = _mm256_andnot_pd(z67, _mm256_sub_pd(p67, s67));
        store_hist_pair(&mut d_pairs[3], d67);
        let (ok67, da67) = g.fast_lin_pair(p67, s67, d67, z67);
        all_ok = _mm256_and_pd(all_ok, ok67);
        max_d = _mm256_max_pd(max_d, da67);

        let fin_ok = _mm256_cmp_pd::<_CMP_LT_OQ>(max_d, g.inf);
        if _mm256_movemask_pd(_mm256_and_pd(all_ok, fin_ok)) != 0xF
            && check_8bins_cancellation_fallback(&ph8[blk], &bh8[blk], &dh8[blk], &dc8[blk])
        {
            needs_recompute = true;
        }
        blk += 1;
    }

    // Phase 2: once cancellation is already flagged, finish remaining blocks without guard checks.
    while blk < n_blk {
        let vp_cnt = load_u32x8(&pc8[blk]);
        let vb_cnt = load_u32x8(&bc8[blk]);
        let vd_cnt = _mm256_sub_epi32(vp_cnt, vb_cnt);
        store_u32x8(&mut dc8[blk], vd_cnt);

        let (d_pairs, _) = dh8[blk].as_chunks_mut::<2>();
        if _mm256_testz_si256(vd_cnt, vd_cnt) != 0 {
            store_hist_pair(&mut d_pairs[0], g.zero_pd);
            store_hist_pair(&mut d_pairs[1], g.zero_pd);
            store_hist_pair(&mut d_pairs[2], g.zero_pd);
            store_hist_pair(&mut d_pairs[3], g.zero_pd);
        } else {
            let (p_pairs, _) = ph8[blk].as_chunks::<2>();
            let (s_pairs, _) = bh8[blk].as_chunks::<2>();
            let v_dc_zero = _mm256_cmpeq_epi32(vd_cnt, g.zero_i);
            let (z01, z23) =
                SubtractGuardConstsAvx2::expand_zero_masks_4(_mm256_castsi256_si128(v_dc_zero));
            let (z45, z67) = SubtractGuardConstsAvx2::expand_zero_masks_4(
                _mm256_extracti128_si256::<1>(v_dc_zero),
            );
            store_hist_pair(
                &mut d_pairs[0],
                _mm256_andnot_pd(
                    z01,
                    _mm256_sub_pd(load_hist_pair(&p_pairs[0]), load_hist_pair(&s_pairs[0])),
                ),
            );
            store_hist_pair(
                &mut d_pairs[1],
                _mm256_andnot_pd(
                    z23,
                    _mm256_sub_pd(load_hist_pair(&p_pairs[1]), load_hist_pair(&s_pairs[1])),
                ),
            );
            store_hist_pair(
                &mut d_pairs[2],
                _mm256_andnot_pd(
                    z45,
                    _mm256_sub_pd(load_hist_pair(&p_pairs[2]), load_hist_pair(&s_pairs[2])),
                ),
            );
            store_hist_pair(
                &mut d_pairs[3],
                _mm256_andnot_pd(
                    z67,
                    _mm256_sub_pd(load_hist_pair(&p_pairs[3]), load_hist_pair(&s_pairs[3])),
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

/// In-place guarded AVX2 histogram subtraction (`parent_in_out -= built`).
#[target_feature(enable = "avx2")]
fn subtract_histograms_in_place_avx2_inner(
    parent_hist: &mut [HistBin],
    parent_counts: &mut [u32],
    built_hist: &[HistBin],
    built_counts: &[u32],
) -> Result<SubtractionStatus> {
    validate_counts_ge_avx2("subtract_histograms_in_place", parent_counts, built_counts)?;

    let g = SubtractGuardConstsAvx2::new();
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

        let (p_pairs, _) = ph8[blk].as_chunks_mut::<2>();
        if _mm256_testz_si256(vd_cnt, vd_cnt) != 0 {
            store_hist_pair(&mut p_pairs[0], g.zero_pd);
            store_hist_pair(&mut p_pairs[1], g.zero_pd);
            store_hist_pair(&mut p_pairs[2], g.zero_pd);
            store_hist_pair(&mut p_pairs[3], g.zero_pd);
            blk += 1;
            continue;
        }

        let (s_pairs, _) = bh8[blk].as_chunks::<2>();
        let v_dc_zero = _mm256_cmpeq_epi32(vd_cnt, g.zero_i);
        let (z01, z23) =
            SubtractGuardConstsAvx2::expand_zero_masks_4(_mm256_castsi256_si128(v_dc_zero));
        let (z45, z67) =
            SubtractGuardConstsAvx2::expand_zero_masks_4(_mm256_extracti128_si256::<1>(v_dc_zero));
        let zs = [z01, z23, z45, z67];

        for k in 0..4 {
            let p = load_hist_pair(&p_pairs[k]);
            let s = load_hist_pair(&s_pairs[k]);
            let d = _mm256_andnot_pd(zs[k], _mm256_sub_pd(p, s));
            let (ok, da) = g.fast_lin_pair(p, s, d, zs[k]);
            let safe = _mm256_and_pd(ok, _mm256_cmp_pd::<_CMP_LT_OQ>(da, g.inf));
            if !needs_recompute && _mm256_movemask_pd(safe) != 0xF {
                let dc_pair = [pc8[blk][2 * k], pc8[blk][2 * k + 1]];
                if check_2bins_cancellation_fallback(&p_pairs[k], &s_pairs[k], d, dc_pair) {
                    needs_recompute = true;
                }
            }
            store_hist_pair(&mut p_pairs[k], d);
        }
        blk += 1;
    }

    while blk < n_blk {
        let vp_cnt = load_u32x8(&pc8[blk]);
        let vb_cnt = load_u32x8(&bc8[blk]);
        let vd_cnt = _mm256_sub_epi32(vp_cnt, vb_cnt);
        store_u32x8(&mut pc8[blk], vd_cnt);

        let (p_pairs, _) = ph8[blk].as_chunks_mut::<2>();
        if _mm256_testz_si256(vd_cnt, vd_cnt) != 0 {
            store_hist_pair(&mut p_pairs[0], g.zero_pd);
            store_hist_pair(&mut p_pairs[1], g.zero_pd);
            store_hist_pair(&mut p_pairs[2], g.zero_pd);
            store_hist_pair(&mut p_pairs[3], g.zero_pd);
        } else {
            let (s_pairs, _) = bh8[blk].as_chunks::<2>();
            let v_dc_zero = _mm256_cmpeq_epi32(vd_cnt, g.zero_i);
            let (z01, z23) =
                SubtractGuardConstsAvx2::expand_zero_masks_4(_mm256_castsi256_si128(v_dc_zero));
            let (z45, z67) = SubtractGuardConstsAvx2::expand_zero_masks_4(
                _mm256_extracti128_si256::<1>(v_dc_zero),
            );
            let zs = [z01, z23, z45, z67];
            for k in 0..4 {
                let d = _mm256_andnot_pd(
                    zs[k],
                    _mm256_sub_pd(load_hist_pair(&p_pairs[k]), load_hist_pair(&s_pairs[k])),
                );
                store_hist_pair(&mut p_pairs[k], d);
            }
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

/// Safe runtime-dispatched contiguous `DenseU8` AVX2 histogram entry point (`OneBuf`/`TwoBuf`/`FourBuf`, `overwrite`).
#[inline]
#[allow(unsafe_code, clippy::too_many_arguments)]
pub(crate) fn build_histogram_dense_u8_contiguous_with_bufs_avx2(
    bins: &[u8],
    grads: &[GradHess],
    num_bins: u16,
    bufs: HistAccumBufs,
    overwrite: bool,
    out_hist: &mut [HistBin],
    out_counts: &mut [u32],
) -> Result<()> {
    assert!(
        std::arch::is_x86_feature_detected!("avx2"),
        "AVX2 histogram kernel requires runtime AVX2 support"
    );
    // SAFETY: The immediately preceding `assert!` verified runtime AVX2 support on this `x86_64` host.
    unsafe {
        build_histogram_dense_u8_contiguous_with_bufs_avx2_inner(
            bins, grads, num_bins, bufs, overwrite, out_hist, out_counts,
        )
    }
}

/// Safe runtime-dispatched indexed `DenseU8` AVX2 histogram entry point (`OneBuf`/`TwoBuf`/`FourBuf`, `overwrite`).
#[inline]
#[allow(unsafe_code, clippy::too_many_arguments)]
pub(crate) fn build_histogram_dense_u8_indexed_with_bufs_avx2(
    bins: &[u8],
    indices: &[u32],
    ordered_grads: &[GradHess],
    num_bins: u16,
    bufs: HistAccumBufs,
    overwrite: bool,
    out_hist: &mut [HistBin],
    out_counts: &mut [u32],
) -> Result<()> {
    assert!(
        std::arch::is_x86_feature_detected!("avx2"),
        "AVX2 histogram kernel requires runtime AVX2 support"
    );
    // SAFETY: The immediately preceding `assert!` verified runtime AVX2 support on this `x86_64` host.
    unsafe {
        build_histogram_dense_u8_indexed_with_bufs_avx2_inner(
            bins,
            indices,
            ordered_grads,
            num_bins,
            bufs,
            overwrite,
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

/// Safe runtime-dispatched contiguous `DenseU4` AVX2 histogram entry point (`OneBuf`/`TwoBuf`/`FourBuf`, `overwrite`).
#[inline]
#[allow(unsafe_code, clippy::too_many_arguments)]
pub(crate) fn build_histogram_dense_u4_contiguous_with_bufs_avx2(
    packed_bins: &[u8],
    row_range: Range<usize>,
    grads: &[GradHess],
    num_bins: u16,
    bufs: HistAccumBufs,
    overwrite: bool,
    out_hist: &mut [HistBin],
    out_counts: &mut [u32],
) -> Result<()> {
    assert!(
        std::arch::is_x86_feature_detected!("avx2"),
        "AVX2 histogram kernel requires runtime AVX2 support"
    );
    // SAFETY: The immediately preceding `assert!` verified runtime AVX2 support on this `x86_64` host.
    unsafe {
        build_histogram_dense_u4_contiguous_with_bufs_avx2_inner(
            packed_bins,
            row_range,
            grads,
            num_bins,
            bufs,
            overwrite,
            out_hist,
            out_counts,
        )
    }
}

/// Safe runtime-dispatched indexed `DenseU4` AVX2 histogram entry point (`OneBuf`/`TwoBuf`/`FourBuf`, `overwrite`).
#[inline]
#[allow(unsafe_code, clippy::too_many_arguments)]
pub(crate) fn build_histogram_dense_u4_indexed_with_bufs_avx2(
    packed_bins: &[u8],
    num_rows: usize,
    indices: &[u32],
    ordered_grads: &[GradHess],
    num_bins: u16,
    bufs: HistAccumBufs,
    overwrite: bool,
    out_hist: &mut [HistBin],
    out_counts: &mut [u32],
) -> Result<()> {
    assert!(
        std::arch::is_x86_feature_detected!("avx2"),
        "AVX2 histogram kernel requires runtime AVX2 support"
    );
    // SAFETY: The immediately preceding `assert!` verified runtime AVX2 support on this `x86_64` host.
    unsafe {
        build_histogram_dense_u4_indexed_with_bufs_avx2_inner(
            packed_bins,
            num_rows,
            indices,
            ordered_grads,
            num_bins,
            bufs,
            overwrite,
            out_hist,
            out_counts,
        )
    }
}

/// Safe runtime-dispatched contiguous `DenseU16` AVX2 histogram entry point (`OneBuf`/`TwoBuf`/`FourBuf`, `overwrite`).
#[inline]
#[allow(unsafe_code, clippy::too_many_arguments)]
pub(crate) fn build_histogram_dense_u16_contiguous_with_bufs_avx2(
    slice: &[u16],
    grads: &[GradHess],
    num_bins: u16,
    bufs: HistAccumBufs,
    overwrite: bool,
    out_hist: &mut [HistBin],
    out_counts: &mut [u32],
) -> Result<()> {
    assert!(
        std::arch::is_x86_feature_detected!("avx2"),
        "AVX2 histogram kernel requires runtime AVX2 support"
    );
    if overwrite {
        // SAFETY: The immediately preceding `assert!` verified runtime AVX2 support on this `x86_64` host.
        unsafe {
            build_histogram_dense_u16_contiguous_with_bufs_avx2_inner::<true>(
                slice, grads, num_bins, bufs, out_hist, out_counts,
            )
        }
    } else {
        // SAFETY: The immediately preceding `assert!` verified runtime AVX2 support on this `x86_64` host.
        unsafe {
            build_histogram_dense_u16_contiguous_with_bufs_avx2_inner::<false>(
                slice, grads, num_bins, bufs, out_hist, out_counts,
            )
        }
    }
}

/// Safe runtime-dispatched indexed `DenseU16` AVX2 histogram entry point (`OneBuf`/`TwoBuf`/`FourBuf`, `overwrite`).
#[inline]
#[allow(unsafe_code, clippy::too_many_arguments)]
pub(crate) fn build_histogram_dense_u16_indexed_with_bufs_avx2(
    bins: &[u16],
    indices: &[u32],
    ordered_grads: &[GradHess],
    num_bins: u16,
    bufs: HistAccumBufs,
    overwrite: bool,
    out_hist: &mut [HistBin],
    out_counts: &mut [u32],
) -> Result<()> {
    assert!(
        std::arch::is_x86_feature_detected!("avx2"),
        "AVX2 histogram kernel requires runtime AVX2 support"
    );
    if overwrite {
        // SAFETY: The immediately preceding `assert!` verified runtime AVX2 support on this `x86_64` host.
        unsafe {
            build_histogram_dense_u16_indexed_with_bufs_avx2_inner::<true>(
                bins,
                indices,
                ordered_grads,
                num_bins,
                bufs,
                out_hist,
                out_counts,
            )
        }
    } else {
        // SAFETY: The immediately preceding `assert!` verified runtime AVX2 support on this `x86_64` host.
        unsafe {
            build_histogram_dense_u16_indexed_with_bufs_avx2_inner::<false>(
                bins,
                indices,
                ordered_grads,
                num_bins,
                bufs,
                out_hist,
                out_counts,
            )
        }
    }
}

#[cold]
#[inline(never)]
fn bundle_invalid_bin_error(
    context: &'static str,
    pos: usize,
    eb: usize,
    total_bins: u16,
) -> ArborError {
    ArborError::InvalidData {
        context,
        reason: format!(
            "encoded bundle bin {eb} at position {pos} out of bounds for total_bins={total_bins}"
        ),
    }
}

#[cold]
#[inline(never)]
fn bundle_first_invalid_bin_4_u8(
    context: &'static str,
    b4: [u8; 4],
    pos_base: usize,
    total_bins: u16,
) -> ArborError {
    for (k, b) in b4.into_iter().enumerate() {
        if u16::from(b) >= total_bins {
            return bundle_invalid_bin_error(context, pos_base + k, usize::from(b), total_bins);
        }
    }
    bundle_invalid_bin_error(context, pos_base, usize::from(b4[0]), total_bins)
}

#[cold]
#[inline(never)]
fn bundle_first_invalid_bin_4_u16(
    context: &'static str,
    b4: [u16; 4],
    pos_base: usize,
    total_bins: u16,
) -> ArborError {
    for (k, b) in b4.into_iter().enumerate() {
        if b >= total_bins {
            return bundle_invalid_bin_error(context, pos_base + k, usize::from(b), total_bins);
        }
    }
    bundle_invalid_bin_error(context, pos_base, usize::from(b4[0]), total_bins)
}

#[cold]
#[inline(never)]
fn bundle_invalid_lut_dst_error(
    context: &'static str,
    eb: usize,
    dst: usize,
    group_len: usize,
) -> ArborError {
    ArborError::InvalidData {
        context,
        reason: format!(
            "eb_to_rel_slot_bin[{eb}] = {dst} out of bounds for group slice length {group_len}"
        ),
    }
}

/// Scatters one pre-widened `[f64; 2]` `(grad, hess)` lane into `group_bins[dst]` via `lut`
/// if `eb != 0` and `lut[eb] != INACTIVE_BUNDLE_BIN_SLOT`.
#[inline]
#[target_feature(enable = "avx2")]
fn scatter_bundle_lane_avx2(
    context: &'static str,
    eb: usize,
    gh_f64: __m128d,
    lut: &[u32],
    group_len: usize,
    group_bins: &mut [HistBin],
    group_counts: &mut [u32],
) -> Result<()> {
    if eb != 0 {
        let raw_dst = lut[eb];
        if raw_dst != INACTIVE_BUNDLE_BIN_SLOT {
            let dst = raw_dst as usize;
            if dst >= group_len {
                return Err(bundle_invalid_lut_dst_error(context, eb, dst, group_len));
            }
            accumulate_hist_vec_avx2(&mut group_bins[dst], gh_f64);
            group_counts[dst] += 1;
        }
    }
    Ok(())
}

/// AVX2 contiguous scatter for `BundledColumn::DenseU8` (`0`-ULP identical to scalar in both
/// 4-buffer `!deterministic_1buf` and 1-buffer `deterministic_1buf` modes).
#[target_feature(enable = "avx2")]
#[allow(clippy::too_many_arguments)]
fn build_bundle_hist_dense_u8_contiguous_avx2_inner(
    context: &'static str,
    bins: &[u8],
    grads: &[GradHess],
    total_bins: u16,
    lut: &[u32],
    deterministic_1buf: bool,
    group_bins: &mut [HistBin],
    group_counts: &mut [u32],
) -> Result<()> {
    let total = usize::from(total_bins);
    let full_u8 = total_bins == 256;
    let total_u8 = if full_u8 { 0u8 } else { total_bins as u8 };
    let group_len = group_bins.len().min(group_counts.len());
    let (bin_chunks, bin_tail) = bins.as_chunks::<4>();
    let (gh_chunks, gh_tail) = grads.as_chunks::<4>();

    if !deterministic_1buf && bins.len() >= 4 * total {
        let mut acc = FourBufAccum::zeroed();
        for (chunk_idx, (&b4, gh4)) in bin_chunks.iter().zip(gh_chunks.iter()).enumerate() {
            if !full_u8 && b4[0].max(b4[1]).max(b4[2]).max(b4[3]) >= total_u8 {
                return Err(bundle_first_invalid_bin_4_u8(
                    context,
                    b4,
                    chunk_idx * 4,
                    total_bins,
                ));
            }
            let i0 = usize::from(b4[0]);
            let i1 = usize::from(b4[1]);
            let i2 = usize::from(b4[2]);
            let i3 = usize::from(b4[3]);

            let [g0, g1, g2, g3] = load_grad_hess_4_f64(gh4);
            accumulate_hist_vec_avx2(&mut acc.hist[0].value[i0], g0);
            acc.cnt[0].value[i0] += 1;
            accumulate_hist_vec_avx2(&mut acc.hist[1].value[i1], g1);
            acc.cnt[1].value[i1] += 1;
            accumulate_hist_vec_avx2(&mut acc.hist[2].value[i2], g2);
            acc.cnt[2].value[i2] += 1;
            accumulate_hist_vec_avx2(&mut acc.hist[3].value[i3], g3);
            acc.cnt[3].value[i3] += 1;
        }

        let mut merged_h = CacheLineAligned::new([HistBin::zero(); 256]);
        let mut merged_c = CacheLineAligned::new([0u32; 256]);
        merge_4bufs_avx2(&acc, total, &mut merged_h.value, &mut merged_c.value);

        for eb in 1..total {
            let raw_dst = lut[eb];
            if raw_dst == INACTIVE_BUNDLE_BIN_SLOT {
                continue;
            }
            let dst = raw_dst as usize;
            if dst >= group_len {
                return Err(bundle_invalid_lut_dst_error(context, eb, dst, group_len));
            }
            group_bins[dst] = merged_h.value[eb];
            group_counts[dst] = merged_c.value[eb];
        }
    } else {
        for (chunk_idx, (&b4, gh4)) in bin_chunks.iter().zip(gh_chunks.iter()).enumerate() {
            if !full_u8 && b4[0].max(b4[1]).max(b4[2]).max(b4[3]) >= total_u8 {
                return Err(bundle_first_invalid_bin_4_u8(
                    context,
                    b4,
                    chunk_idx * 4,
                    total_bins,
                ));
            }
            let [g0, g1, g2, g3] = load_grad_hess_4_f64(gh4);
            scatter_bundle_lane_avx2(
                context,
                usize::from(b4[0]),
                g0,
                lut,
                group_len,
                group_bins,
                group_counts,
            )?;
            scatter_bundle_lane_avx2(
                context,
                usize::from(b4[1]),
                g1,
                lut,
                group_len,
                group_bins,
                group_counts,
            )?;
            scatter_bundle_lane_avx2(
                context,
                usize::from(b4[2]),
                g2,
                lut,
                group_len,
                group_bins,
                group_counts,
            )?;
            scatter_bundle_lane_avx2(
                context,
                usize::from(b4[3]),
                g3,
                lut,
                group_len,
                group_bins,
                group_counts,
            )?;
        }
    }

    let tail_base = bin_chunks.len() * 4;
    for (k, (&raw_eb, gh)) in bin_tail.iter().zip(gh_tail.iter()).enumerate() {
        let eb = usize::from(raw_eb);
        if eb >= total {
            return Err(bundle_invalid_bin_error(
                context,
                tail_base + k,
                eb,
                total_bins,
            ));
        }
        scatter_bundle_lane_avx2(
            context,
            eb,
            load_grad_hess_f64(gh),
            lut,
            group_len,
            group_bins,
            group_counts,
        )?;
    }

    Ok(())
}

/// AVX2 indexed scatter for `BundledColumn::DenseU8` with branchless `PF_DIST = 32` prefetch
/// (`0`-ULP identical to scalar in both 4-buffer and 1-buffer modes).
#[target_feature(enable = "avx2")]
#[allow(clippy::too_many_arguments)]
fn build_bundle_hist_dense_u8_indexed_avx2_inner(
    context: &'static str,
    bins: &[u8],
    indices: &[u32],
    ordered_grads: &[GradHess],
    total_bins: u16,
    lut: &[u32],
    deterministic_1buf: bool,
    group_bins: &mut [HistBin],
    group_counts: &mut [u32],
) -> Result<()> {
    let total = usize::from(total_bins);
    let full_u8 = total_bins == 256;
    let total_u8 = if full_u8 { 0u8 } else { total_bins as u8 };
    let num_rows = bins.len();
    let bins_base = bins.as_ptr();
    let group_len = group_bins.len().min(group_counts.len());
    let n = indices.len().min(ordered_grads.len());
    let (idx_chunks, idx_tail) = indices[..n].as_chunks::<4>();
    let (gh_chunks, gh_tail) = ordered_grads[..n].as_chunks::<4>();
    let n_chunks = idx_chunks.len();
    let gh_chunks = &gh_chunks[..n_chunks];

    if !deterministic_1buf && n >= 4 * total {
        let mut acc = FourBufAccum::zeroed();
        for chunk_idx in 0..n_chunks {
            if chunk_idx + 8 < n_chunks {
                let pf = &idx_chunks[chunk_idx + 8];
                prefetch_t0(bins_base.wrapping_add(pf[0] as usize));
                prefetch_t0(bins_base.wrapping_add(pf[1] as usize));
                prefetch_t0(bins_base.wrapping_add(pf[2] as usize));
                prefetch_t0(bins_base.wrapping_add(pf[3] as usize));
            }
            let idx4 = &idx_chunks[chunk_idx];
            let gh4 = &gh_chunks[chunk_idx];
            let r0 = idx4[0] as usize;
            let r1 = idx4[1] as usize;
            let r2 = idx4[2] as usize;
            let r3 = idx4[3] as usize;
            if r0 >= num_rows || r1 >= num_rows || r2 >= num_rows || r3 >= num_rows {
                return Err(first_oob_row_4_ctx(context, idx4, num_rows));
            }
            let b0 = bins[r0];
            let b1 = bins[r1];
            let b2 = bins[r2];
            let b3 = bins[r3];
            if !full_u8 && b0.max(b1).max(b2).max(b3) >= total_u8 {
                return Err(bundle_first_invalid_bin_4_u8(
                    context,
                    [b0, b1, b2, b3],
                    chunk_idx * 4,
                    total_bins,
                ));
            }
            let i0 = usize::from(b0);
            let i1 = usize::from(b1);
            let i2 = usize::from(b2);
            let i3 = usize::from(b3);

            let [g0, g1, g2, g3] = load_grad_hess_4_f64(gh4);
            accumulate_hist_vec_avx2(&mut acc.hist[0].value[i0], g0);
            acc.cnt[0].value[i0] += 1;
            accumulate_hist_vec_avx2(&mut acc.hist[1].value[i1], g1);
            acc.cnt[1].value[i1] += 1;
            accumulate_hist_vec_avx2(&mut acc.hist[2].value[i2], g2);
            acc.cnt[2].value[i2] += 1;
            accumulate_hist_vec_avx2(&mut acc.hist[3].value[i3], g3);
            acc.cnt[3].value[i3] += 1;
        }

        let mut merged_h = CacheLineAligned::new([HistBin::zero(); 256]);
        let mut merged_c = CacheLineAligned::new([0u32; 256]);
        merge_4bufs_avx2(&acc, total, &mut merged_h.value, &mut merged_c.value);

        for eb in 1..total {
            let raw_dst = lut[eb];
            if raw_dst == INACTIVE_BUNDLE_BIN_SLOT {
                continue;
            }
            let dst = raw_dst as usize;
            if dst >= group_len {
                return Err(bundle_invalid_lut_dst_error(context, eb, dst, group_len));
            }
            group_bins[dst] = merged_h.value[eb];
            group_counts[dst] = merged_c.value[eb];
        }
    } else {
        for chunk_idx in 0..n_chunks {
            if chunk_idx + 8 < n_chunks {
                let pf = &idx_chunks[chunk_idx + 8];
                prefetch_t0(bins_base.wrapping_add(pf[0] as usize));
                prefetch_t0(bins_base.wrapping_add(pf[1] as usize));
                prefetch_t0(bins_base.wrapping_add(pf[2] as usize));
                prefetch_t0(bins_base.wrapping_add(pf[3] as usize));
            }
            let idx4 = &idx_chunks[chunk_idx];
            let gh4 = &gh_chunks[chunk_idx];
            let r0 = idx4[0] as usize;
            let r1 = idx4[1] as usize;
            let r2 = idx4[2] as usize;
            let r3 = idx4[3] as usize;
            if r0 >= num_rows || r1 >= num_rows || r2 >= num_rows || r3 >= num_rows {
                return Err(first_oob_row_4_ctx(context, idx4, num_rows));
            }
            let b0 = bins[r0];
            let b1 = bins[r1];
            let b2 = bins[r2];
            let b3 = bins[r3];
            if !full_u8 && b0.max(b1).max(b2).max(b3) >= total_u8 {
                return Err(bundle_first_invalid_bin_4_u8(
                    context,
                    [b0, b1, b2, b3],
                    chunk_idx * 4,
                    total_bins,
                ));
            }
            let [g0, g1, g2, g3] = load_grad_hess_4_f64(gh4);
            scatter_bundle_lane_avx2(
                context,
                usize::from(b0),
                g0,
                lut,
                group_len,
                group_bins,
                group_counts,
            )?;
            scatter_bundle_lane_avx2(
                context,
                usize::from(b1),
                g1,
                lut,
                group_len,
                group_bins,
                group_counts,
            )?;
            scatter_bundle_lane_avx2(
                context,
                usize::from(b2),
                g2,
                lut,
                group_len,
                group_bins,
                group_counts,
            )?;
            scatter_bundle_lane_avx2(
                context,
                usize::from(b3),
                g3,
                lut,
                group_len,
                group_bins,
                group_counts,
            )?;
        }
    }

    let tail_base = idx_chunks.len() * 4;
    for (k, (&rid, gh)) in idx_tail.iter().zip(gh_tail.iter()).enumerate() {
        let Some(&raw_eb) = bins.get(rid as usize) else {
            return Err(oob_row_error(context, rid, num_rows));
        };
        let eb = usize::from(raw_eb);
        if eb >= total {
            return Err(bundle_invalid_bin_error(
                context,
                tail_base + k,
                eb,
                total_bins,
            ));
        }
        scatter_bundle_lane_avx2(
            context,
            eb,
            load_grad_hess_f64(gh),
            lut,
            group_len,
            group_bins,
            group_counts,
        )?;
    }

    Ok(())
}

/// AVX2 contiguous ascending-order scatter for `BundledColumn::DenseU16` (`0`-ULP identical).
#[target_feature(enable = "avx2")]
#[allow(clippy::too_many_arguments)]
fn build_bundle_hist_dense_u16_contiguous_avx2_inner(
    context: &'static str,
    bins: &[u16],
    grads: &[GradHess],
    total_bins: u16,
    lut: &[u32],
    group_bins: &mut [HistBin],
    group_counts: &mut [u32],
) -> Result<()> {
    let total = usize::from(total_bins);
    let group_len = group_bins.len().min(group_counts.len());
    let (bin_chunks, bin_tail) = bins.as_chunks::<4>();
    let (gh_chunks, gh_tail) = grads.as_chunks::<4>();

    for (chunk_idx, (&b4, gh4)) in bin_chunks.iter().zip(gh_chunks.iter()).enumerate() {
        if b4[0].max(b4[1]).max(b4[2]).max(b4[3]) >= total_bins {
            return Err(bundle_first_invalid_bin_4_u16(
                context,
                b4,
                chunk_idx * 4,
                total_bins,
            ));
        }
        let [g0, g1, g2, g3] = load_grad_hess_4_f64(gh4);
        scatter_bundle_lane_avx2(
            context,
            usize::from(b4[0]),
            g0,
            lut,
            group_len,
            group_bins,
            group_counts,
        )?;
        scatter_bundle_lane_avx2(
            context,
            usize::from(b4[1]),
            g1,
            lut,
            group_len,
            group_bins,
            group_counts,
        )?;
        scatter_bundle_lane_avx2(
            context,
            usize::from(b4[2]),
            g2,
            lut,
            group_len,
            group_bins,
            group_counts,
        )?;
        scatter_bundle_lane_avx2(
            context,
            usize::from(b4[3]),
            g3,
            lut,
            group_len,
            group_bins,
            group_counts,
        )?;
    }

    let tail_base = bin_chunks.len() * 4;
    for (k, (&raw_eb, gh)) in bin_tail.iter().zip(gh_tail.iter()).enumerate() {
        let eb = usize::from(raw_eb);
        if eb >= total {
            return Err(bundle_invalid_bin_error(
                context,
                tail_base + k,
                eb,
                total_bins,
            ));
        }
        scatter_bundle_lane_avx2(
            context,
            eb,
            load_grad_hess_f64(gh),
            lut,
            group_len,
            group_bins,
            group_counts,
        )?;
    }

    Ok(())
}

/// AVX2 indexed ascending-order scatter for `BundledColumn::DenseU16` with branchless `PF_DIST = 32`
/// prefetch (`0`-ULP identical).
#[target_feature(enable = "avx2")]
#[allow(clippy::too_many_arguments)]
fn build_bundle_hist_dense_u16_indexed_avx2_inner(
    context: &'static str,
    bins: &[u16],
    indices: &[u32],
    ordered_grads: &[GradHess],
    total_bins: u16,
    lut: &[u32],
    group_bins: &mut [HistBin],
    group_counts: &mut [u32],
) -> Result<()> {
    let total = usize::from(total_bins);
    let num_rows = bins.len();
    let bins_base = bins.as_ptr();
    let group_len = group_bins.len().min(group_counts.len());
    let n = indices.len().min(ordered_grads.len());
    let (idx_chunks, idx_tail) = indices[..n].as_chunks::<4>();
    let (gh_chunks, gh_tail) = ordered_grads[..n].as_chunks::<4>();
    let n_chunks = idx_chunks.len();
    let gh_chunks = &gh_chunks[..n_chunks];

    for chunk_idx in 0..n_chunks {
        if chunk_idx + 8 < n_chunks {
            let pf = &idx_chunks[chunk_idx + 8];
            prefetch_t0(bins_base.wrapping_add(pf[0] as usize).cast::<u8>());
            prefetch_t0(bins_base.wrapping_add(pf[1] as usize).cast::<u8>());
            prefetch_t0(bins_base.wrapping_add(pf[2] as usize).cast::<u8>());
            prefetch_t0(bins_base.wrapping_add(pf[3] as usize).cast::<u8>());
        }
        let idx4 = &idx_chunks[chunk_idx];
        let gh4 = &gh_chunks[chunk_idx];
        let r0 = idx4[0] as usize;
        let r1 = idx4[1] as usize;
        let r2 = idx4[2] as usize;
        let r3 = idx4[3] as usize;
        if r0 >= num_rows || r1 >= num_rows || r2 >= num_rows || r3 >= num_rows {
            return Err(first_oob_row_4_ctx(context, idx4, num_rows));
        }
        let b0 = bins[r0];
        let b1 = bins[r1];
        let b2 = bins[r2];
        let b3 = bins[r3];
        if b0.max(b1).max(b2).max(b3) >= total_bins {
            return Err(bundle_first_invalid_bin_4_u16(
                context,
                [b0, b1, b2, b3],
                chunk_idx * 4,
                total_bins,
            ));
        }
        let [g0, g1, g2, g3] = load_grad_hess_4_f64(gh4);
        scatter_bundle_lane_avx2(
            context,
            usize::from(b0),
            g0,
            lut,
            group_len,
            group_bins,
            group_counts,
        )?;
        scatter_bundle_lane_avx2(
            context,
            usize::from(b1),
            g1,
            lut,
            group_len,
            group_bins,
            group_counts,
        )?;
        scatter_bundle_lane_avx2(
            context,
            usize::from(b2),
            g2,
            lut,
            group_len,
            group_bins,
            group_counts,
        )?;
        scatter_bundle_lane_avx2(
            context,
            usize::from(b3),
            g3,
            lut,
            group_len,
            group_bins,
            group_counts,
        )?;
    }

    let tail_base = idx_chunks.len() * 4;
    for (k, (&rid, gh)) in idx_tail.iter().zip(gh_tail.iter()).enumerate() {
        let Some(&raw_eb) = bins.get(rid as usize) else {
            return Err(oob_row_error(context, rid, num_rows));
        };
        let eb = usize::from(raw_eb);
        if eb >= total {
            return Err(bundle_invalid_bin_error(
                context,
                tail_base + k,
                eb,
                total_bins,
            ));
        }
        scatter_bundle_lane_avx2(
            context,
            eb,
            load_grad_hess_f64(gh),
            lut,
            group_len,
            group_bins,
            group_counts,
        )?;
    }

    Ok(())
}

/// Safe runtime-dispatched contiguous `DenseU8` EFB bundle histogram scatter entry point.
#[inline]
#[allow(unsafe_code, clippy::too_many_arguments)]
pub(crate) fn build_bundle_hist_dense_u8_contiguous_avx2(
    context: &'static str,
    bins: &[u8],
    grads: &[GradHess],
    total_bins: u16,
    lut: &[u32],
    deterministic_1buf: bool,
    group_bins: &mut [HistBin],
    group_counts: &mut [u32],
) -> Result<()> {
    assert!(
        std::arch::is_x86_feature_detected!("avx2"),
        "AVX2 bundle histogram kernel requires runtime AVX2 support"
    );
    // SAFETY: The immediately preceding `assert!` verified runtime AVX2 support on this `x86_64` host.
    unsafe {
        build_bundle_hist_dense_u8_contiguous_avx2_inner(
            context,
            bins,
            grads,
            total_bins,
            lut,
            deterministic_1buf,
            group_bins,
            group_counts,
        )
    }
}

/// Safe runtime-dispatched indexed `DenseU8` EFB bundle histogram scatter entry point.
#[inline]
#[allow(unsafe_code, clippy::too_many_arguments)]
pub(crate) fn build_bundle_hist_dense_u8_indexed_avx2(
    context: &'static str,
    bins: &[u8],
    indices: &[u32],
    ordered_grads: &[GradHess],
    total_bins: u16,
    lut: &[u32],
    deterministic_1buf: bool,
    group_bins: &mut [HistBin],
    group_counts: &mut [u32],
) -> Result<()> {
    assert!(
        std::arch::is_x86_feature_detected!("avx2"),
        "AVX2 bundle histogram kernel requires runtime AVX2 support"
    );
    // SAFETY: The immediately preceding `assert!` verified runtime AVX2 support on this `x86_64` host.
    unsafe {
        build_bundle_hist_dense_u8_indexed_avx2_inner(
            context,
            bins,
            indices,
            ordered_grads,
            total_bins,
            lut,
            deterministic_1buf,
            group_bins,
            group_counts,
        )
    }
}

/// Safe runtime-dispatched contiguous `DenseU16` EFB bundle histogram scatter entry point.
#[inline]
#[allow(unsafe_code, clippy::too_many_arguments)]
pub(crate) fn build_bundle_hist_dense_u16_contiguous_avx2(
    context: &'static str,
    bins: &[u16],
    grads: &[GradHess],
    total_bins: u16,
    lut: &[u32],
    group_bins: &mut [HistBin],
    group_counts: &mut [u32],
) -> Result<()> {
    assert!(
        std::arch::is_x86_feature_detected!("avx2"),
        "AVX2 bundle histogram kernel requires runtime AVX2 support"
    );
    // SAFETY: The immediately preceding `assert!` verified runtime AVX2 support on this `x86_64` host.
    unsafe {
        build_bundle_hist_dense_u16_contiguous_avx2_inner(
            context,
            bins,
            grads,
            total_bins,
            lut,
            group_bins,
            group_counts,
        )
    }
}

/// Safe runtime-dispatched indexed `DenseU16` EFB bundle histogram scatter entry point.
#[inline]
#[allow(unsafe_code, clippy::too_many_arguments)]
pub(crate) fn build_bundle_hist_dense_u16_indexed_avx2(
    context: &'static str,
    bins: &[u16],
    indices: &[u32],
    ordered_grads: &[GradHess],
    total_bins: u16,
    lut: &[u32],
    group_bins: &mut [HistBin],
    group_counts: &mut [u32],
) -> Result<()> {
    assert!(
        std::arch::is_x86_feature_detected!("avx2"),
        "AVX2 bundle histogram kernel requires runtime AVX2 support"
    );
    // SAFETY: The immediately preceding `assert!` verified runtime AVX2 support on this `x86_64` host.
    unsafe {
        build_bundle_hist_dense_u16_indexed_avx2_inner(
            context,
            bins,
            indices,
            ordered_grads,
            total_bins,
            lut,
            group_bins,
            group_counts,
        )
    }
}

/// Single-entry `#[target_feature(enable = "avx2")]` full-feature unconstrained numerical split
/// scanner using 4-wide `_mm256_div_pd` with zero per-batch `vzeroupper` transitions and exact
/// `0`-ULP IEEE-754 bit identity against the safe scalar oracle.
#[target_feature(enable = "avx2")]
#[allow(clippy::too_many_arguments)]
fn scan_unconstrained_numerical_split_avx2_inner(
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
) -> Option<UnconstrainedSplitWinner> {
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
    let mut t = 0usize;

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

    let v_abs_mask = _mm256_set1_pd(f64::from_bits(0x7FFF_FFFF_FFFF_FFFF));
    let v_inf = _mm256_set1_pd(f64::INFINITY);
    let v_zero = _mm256_setzero_pd();
    let v_pg = _mm256_set1_pd(parent_sum.sum_grad);
    let v_ph = _mm256_set1_pd(parent_sum.sum_hess);
    let v_abs_pg = _mm256_set1_pd(parent_sum.sum_grad.abs());
    let v_r = _mm256_set1_pd(CANCELLATION_RATIO_LIMIT);
    let v_mg_sq_limit = _mm256_set1_pd(CANCELLATION_MG_SQ_LIMIT);
    let v_min_pos = _mm256_set1_pd(f64::MIN_POSITIVE);
    let v_r2_safe = _mm256_set1_pd(CANCELLATION_R2_SAFE);
    let v_min_weight = _mm256_set1_pd(min_child_weight);
    let v_lambda = _mm256_set1_pd(reg_lambda);
    let v_parent_gain = _mm256_set1_pd(parent_gain);

    let mut best_gain = gain_threshold;
    let mut v_best_gain = _mm256_set1_pd(best_gain);
    let mut best_tb = 0u16;
    let mut best_lcnt = 0u32;
    let mut best_lsum = HistBin::zero();
    let mut best_rsum = HistBin::zero();
    let mut has_best = false;

    while t < scan_len {
        // Hybrid 4-candidate quad feeder: dense branchless quad on upper leaves; sparse/tail
        // packer on deep or sparse leaves so zero divide lanes are wasted on empty bins.
        let (len, l0, l1, l2, l3, tb4, lcnt4) = if t + 4 <= scan_len
            && counts[t] != 0
            && counts[t + 1] != 0
            && counts[t + 2] != 0
            && counts[t + 3] != 0
            && fin_l_cnt
                .saturating_add(counts[t])
                .saturating_add(counts[t + 1])
                .saturating_add(counts[t + 2])
                .saturating_add(counts[t + 3])
                <= max_left_cnt
        {
            let cnt0 = fin_l_cnt.saturating_add(counts[t]);
            let cnt1 = cnt0.saturating_add(counts[t + 1]);
            let cnt2 = cnt1.saturating_add(counts[t + 2]);
            let cnt3 = cnt2.saturating_add(counts[t + 3]);
            let v0 = _mm_add_pd(fin_l_vec, load_hist_bin(&hist[t]));
            let v1 = _mm_add_pd(v0, load_hist_bin(&hist[t + 1]));
            let v2 = _mm_add_pd(v1, load_hist_bin(&hist[t + 2]));
            let v3 = _mm_add_pd(v2, load_hist_bin(&hist[t + 3]));
            fin_l_vec = v3;
            fin_l_cnt = cnt3;
            let tbs = [t as u16, (t + 1) as u16, (t + 2) as u16, (t + 3) as u16];
            t += 4;
            (4usize, v0, v1, v2, v3, tbs, [cnt0, cnt1, cnt2, cnt3])
        } else {
            let mut l_vecs = [_mm_setzero_pd(); 4];
            let mut tbs = [0u16; 4];
            let mut cnts = [0u32; 4];
            let mut packed = 0usize;
            while packed < 4 && t < scan_len {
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
            for j in packed..4 {
                l_vecs[j] = l_vecs[0];
            }
            (
                packed, l_vecs[0], l_vecs[1], l_vecs[2], l_vecs[3], tbs, cnts,
            )
        };

        let active_mask_bits = (1i32 << len) - 1;

        // Register transpose from 4 `[g, h]` XMM pairs to 4-wide SoA `gl4`, `hl4`.
        let l02 = _mm256_insertf128_pd::<1>(_mm256_castpd128_pd256(l0), l2);
        let l13 = _mm256_insertf128_pd::<1>(_mm256_castpd128_pd256(l1), l3);
        let gl4 = _mm256_unpacklo_pd(l02, l13);
        let hl4 = _mm256_unpackhi_pd(l02, l13);

        // 4-wide guarded `right_sum = parent_sum - left_sum`.
        let mut gr4 = _mm256_sub_pd(v_pg, gl4);
        let mut hr4 = _mm256_sub_pd(v_ph, hl4);

        let abs_gl4 = _mm256_and_pd(gl4, v_abs_mask);
        let abs_gr4 = _mm256_and_pd(gr4, v_abs_mask);
        let gr_fin = _mm256_cmp_pd::<_CMP_LT_OQ>(abs_gr4, v_inf);
        let hr_fin = _mm256_cmp_pd::<_CMP_LT_OQ>(_mm256_and_pd(hr4, v_abs_mask), v_inf);
        let hr_nonneg = _mm256_cmp_pd::<_CMP_LE_OQ>(v_zero, hr4);
        let hess_ok = _mm256_cmp_pd::<_CMP_LE_OQ>(v_ph, _mm256_mul_pd(v_r, hr4));
        let mg4 = _mm256_max_pd(v_abs_pg, abs_gl4);
        let lin_ok = _mm256_cmp_pd::<_CMP_LE_OQ>(mg4, _mm256_mul_pd(v_r, abs_gr4));
        let sq_ok = _mm256_and_pd(
            _mm256_and_pd(
                _mm256_cmp_pd::<_CMP_LE_OQ>(mg4, v_mg_sq_limit),
                _mm256_cmp_pd::<_CMP_GE_OQ>(hr4, v_min_pos),
            ),
            _mm256_cmp_pd::<_CMP_LE_OQ>(_mm256_mul_pd(mg4, mg4), _mm256_mul_pd(v_r2_safe, hr4)),
        );
        let grad_ok = _mm256_or_pd(lin_ok, sq_ok);
        let fast_no_cancel = _mm256_and_pd(
            _mm256_and_pd(
                _mm256_and_pd(gr_fin, hr_fin),
                _mm256_and_pd(hr_nonneg, hess_ok),
            ),
            grad_ok,
        );
        let fast_ok_bits = _mm256_movemask_pd(fast_no_cancel);

        if (fast_ok_bits & active_mask_bits) != active_mask_bits {
            let mut gl_arr = [0.0_f64; 4];
            let mut hl_arr = [0.0_f64; 4];
            let mut gr_arr = [0.0_f64; 4];
            let mut hr_arr = [0.0_f64; 4];
            store_f64x4(&mut gl_arr, gl4);
            store_f64x4(&mut hl_arr, hl4);
            store_f64x4(&mut gr_arr, gr4);
            store_f64x4(&mut hr_arr, hr4);

            let mut patched = false;
            for j in 0..len {
                if (fast_ok_bits & (1 << j)) != 0 {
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
                        right_sum_exact_suffix(hist, counts, usize::from(tb4[j]) + 1, k_fin);
                    gr_arr[j] = exact.sum_grad;
                    hr_arr[j] = exact.sum_hess;
                    patched = true;
                }
            }
            if patched {
                gr4 = load_f64x4(&gr_arr);
                hr4 = load_f64x4(&hr_arr);
            }
        }

        // 4-wide validity mask and exact IEEE-754 `_mm256_div_pd` gain evaluation (zero FMA).
        let gl_fin = _mm256_cmp_pd::<_CMP_LT_OQ>(abs_gl4, v_inf);
        let hl_fin = _mm256_cmp_pd::<_CMP_LT_OQ>(_mm256_and_pd(hl4, v_abs_mask), v_inf);
        let gr_fin_post = _mm256_cmp_pd::<_CMP_LT_OQ>(_mm256_and_pd(gr4, v_abs_mask), v_inf);
        let hr_fin_post = _mm256_cmp_pd::<_CMP_LT_OQ>(_mm256_and_pd(hr4, v_abs_mask), v_inf);
        let hl_valid = _mm256_and_pd(
            _mm256_cmp_pd::<_CMP_GT_OQ>(hl4, v_zero),
            _mm256_cmp_pd::<_CMP_GE_OQ>(hl4, v_min_weight),
        );
        let hr_valid = _mm256_and_pd(
            _mm256_cmp_pd::<_CMP_GT_OQ>(hr4, v_zero),
            _mm256_cmp_pd::<_CMP_GE_OQ>(hr4, v_min_weight),
        );
        let valid_mask = _mm256_and_pd(
            _mm256_and_pd(
                _mm256_and_pd(gl_fin, hl_fin),
                _mm256_and_pd(gr_fin_post, hr_fin_post),
            ),
            _mm256_and_pd(hl_valid, hr_valid),
        );

        let dl4 = _mm256_add_pd(hl4, v_lambda);
        let dr4 = _mm256_add_pd(hr4, v_lambda);
        let gain4 = _mm256_sub_pd(
            _mm256_add_pd(
                _mm256_div_pd(_mm256_mul_pd(gl4, gl4), dl4),
                _mm256_div_pd(_mm256_mul_pd(gr4, gr4), dr4),
            ),
            v_parent_gain,
        );
        let gain_fin = _mm256_cmp_pd::<_CMP_LT_OQ>(_mm256_and_pd(gain4, v_abs_mask), v_inf);
        let beats = _mm256_and_pd(
            _mm256_and_pd(valid_mask, gain_fin),
            _mm256_cmp_pd::<_CMP_GT_OQ>(gain4, v_best_gain),
        );
        let beats_bits = _mm256_movemask_pd(beats) & active_mask_bits;

        if beats_bits != 0 {
            let mut gains = [0.0_f64; 4];
            let mut gls = [0.0_f64; 4];
            let mut hls = [0.0_f64; 4];
            let mut grs = [0.0_f64; 4];
            let mut hrs = [0.0_f64; 4];
            store_f64x4(&mut gains, gain4);
            store_f64x4(&mut gls, gl4);
            store_f64x4(&mut hls, hl4);
            store_f64x4(&mut grs, gr4);
            store_f64x4(&mut hrs, hr4);

            for j in 0..len {
                if (beats_bits & (1 << j)) != 0 {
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
                            best_tb = tb4[j];
                            best_lcnt = lcnt4[j];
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
            v_best_gain = _mm256_set1_pd(best_gain);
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

/// Safe runtime-dispatched single-entry AVX2 unconstrained numerical split scanner.
#[inline]
#[allow(unsafe_code, clippy::too_many_arguments)]
pub(crate) fn scan_unconstrained_numerical_split_avx2(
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
) -> Option<UnconstrainedSplitWinner> {
    assert!(
        std::arch::is_x86_feature_detected!("avx2"),
        "AVX2 unconstrained split scanner requires runtime AVX2 support"
    );
    // SAFETY: The immediately preceding `assert!` verified runtime AVX2 support on this `x86_64` host.
    unsafe {
        scan_unconstrained_numerical_split_avx2_inner(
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
        )
    }
}

// ============================================================================
// Risk L2: 2-Op Unsigned Integer Max-Abs Finiteness Scan (`AVX2`, zero sNaN traps)
// ============================================================================

#[inline]
#[target_feature(enable = "avx2")]
#[allow(unsafe_code)]
fn load_f32_bits_x8(chunk: &[f32; 8]) -> __m256i {
    let ptr = core::ptr::from_ref(chunk).cast::<__m256i>();
    // SAFETY: `chunk` is a live shared reference to `[f32; 8]` (32 contiguous initialized bytes
    // with full 32B provenance); `_mm256_loadu_si256` imposes no 32-byte alignment requirement.
    unsafe { _mm256_loadu_si256(ptr) }
}

#[inline]
#[target_feature(enable = "avx2")]
#[allow(unsafe_code)]
fn load_f64_bits_x4(chunk: &[f64; 4]) -> __m256i {
    let ptr = core::ptr::from_ref(chunk).cast::<__m256i>();
    // SAFETY: `chunk` is a live shared reference to `[f64; 4]` (32 contiguous initialized bytes
    // with full 32B provenance); `_mm256_loadu_si256` imposes no 32-byte alignment requirement.
    unsafe { _mm256_loadu_si256(ptr) }
}

#[target_feature(enable = "avx2")]
fn block_all_finite_f32_avx2_inner(values: &[f32]) -> bool {
    const ABS_MASK_F32: i32 = 0x7FFF_FFFF;
    const MAX_FINITE_F32: u32 = 0x7F7F_FFFF;

    let mask = _mm256_set1_epi32(ABS_MASK_F32);
    let mut m0 = _mm256_setzero_si256();
    let mut m1 = _mm256_setzero_si256();
    let mut m2 = _mm256_setzero_si256();
    let mut m3 = _mm256_setzero_si256();

    let (chunks32, rem32) = values.as_chunks::<32>();
    for c in chunks32 {
        let v0 = _mm256_and_si256(load_f32_bits_x8((&c[0..8]).try_into().unwrap()), mask);
        let v1 = _mm256_and_si256(load_f32_bits_x8((&c[8..16]).try_into().unwrap()), mask);
        let v2 = _mm256_and_si256(load_f32_bits_x8((&c[16..24]).try_into().unwrap()), mask);
        let v3 = _mm256_and_si256(load_f32_bits_x8((&c[24..32]).try_into().unwrap()), mask);
        m0 = _mm256_max_epu32(m0, v0);
        m1 = _mm256_max_epu32(m1, v1);
        m2 = _mm256_max_epu32(m2, v2);
        m3 = _mm256_max_epu32(m3, v3);
    }

    let (chunks8, tail) = rem32.as_chunks::<8>();
    for c in chunks8 {
        let v = _mm256_and_si256(load_f32_bits_x8(c), mask);
        m0 = _mm256_max_epu32(m0, v);
    }

    let m = _mm256_max_epu32(_mm256_max_epu32(m0, m1), _mm256_max_epu32(m2, m3));
    let mut lanes = [0u32; 8];
    store_u32x8(&mut lanes, m);
    for lane in lanes {
        if lane > MAX_FINITE_F32 {
            return false;
        }
    }
    tail.iter()
        .all(|&v| (v.to_bits() & 0x7FFF_FFFF) <= MAX_FINITE_F32)
}

#[target_feature(enable = "avx2")]
fn block_all_finite_f64_avx2_inner(values: &[f64]) -> bool {
    // Masks odd 32-bit dwords (upper 32 bits of each little-endian `f64`) to `hi32 & 0x7FFF_FFFF`
    // and zeroes even 32-bit dwords; all 11 exponent bits lie in `hi32`, so `max_u32 <= 0x7FEF_FFFF`
    // iff every `f64` is finite (including low-bit-only NaN payloads `0x7FF0_0000_0000_0001`).
    const MASK_HI_F64: i64 = 0x7FFF_FFFF_0000_0000_u64 as i64;
    const MAX_FINITE_HI_F64: u32 = 0x7FEF_FFFF;

    let mask = _mm256_set1_epi64x(MASK_HI_F64);
    let mut m0 = _mm256_setzero_si256();
    let mut m1 = _mm256_setzero_si256();
    let mut m2 = _mm256_setzero_si256();
    let mut m3 = _mm256_setzero_si256();

    let (chunks16, rem16) = values.as_chunks::<16>();
    for c in chunks16 {
        let v0 = _mm256_and_si256(load_f64_bits_x4((&c[0..4]).try_into().unwrap()), mask);
        let v1 = _mm256_and_si256(load_f64_bits_x4((&c[4..8]).try_into().unwrap()), mask);
        let v2 = _mm256_and_si256(load_f64_bits_x4((&c[8..12]).try_into().unwrap()), mask);
        let v3 = _mm256_and_si256(load_f64_bits_x4((&c[12..16]).try_into().unwrap()), mask);
        m0 = _mm256_max_epu32(m0, v0);
        m1 = _mm256_max_epu32(m1, v1);
        m2 = _mm256_max_epu32(m2, v2);
        m3 = _mm256_max_epu32(m3, v3);
    }

    let (chunks4, tail) = rem16.as_chunks::<4>();
    for c in chunks4 {
        let v = _mm256_and_si256(load_f64_bits_x4(c), mask);
        m0 = _mm256_max_epu32(m0, v);
    }

    let m = _mm256_max_epu32(_mm256_max_epu32(m0, m1), _mm256_max_epu32(m2, m3));
    let mut lanes = [0u32; 8];
    store_u32x8(&mut lanes, m);
    for lane in lanes {
        if lane > MAX_FINITE_HI_F64 {
            return false;
        }
    }
    tail.iter().all(|&v| v.is_finite())
}

/// Safe runtime-dispatched AVX2 `f32` finiteness scan over a block.
#[inline]
#[allow(unsafe_code)]
pub(crate) fn block_all_finite_f32_avx2(values: &[f32]) -> bool {
    assert!(std::arch::is_x86_feature_detected!("avx2"));
    // SAFETY: Runtime `avx2` support was verified by the immediately preceding `assert!`.
    unsafe { block_all_finite_f32_avx2_inner(values) }
}

/// Safe runtime-dispatched AVX2 `f64` finiteness scan over a block.
#[inline]
#[allow(unsafe_code)]
pub(crate) fn block_all_finite_f64_avx2(values: &[f64]) -> bool {
    assert!(std::arch::is_x86_feature_detected!("avx2"));
    // SAFETY: Runtime `avx2` support was verified by the immediately preceding `assert!`.
    unsafe { block_all_finite_f64_avx2_inner(values) }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::kernels::histogram::{KernelBackend, build_histogram_dense_u16_indexed};
    use crate::rng::SplitMix64;

    /// Independent naive scalar oracle accumulating `(f64::from(g), f64::from(h))` row-by-row
    /// in ascending leaf-index order (`0`-ULP reference for `nb > DENSE_U16_MAX_4BUF_BINS` and
    /// small-leaf 1-buffer paths).
    fn independent_naive_u16_indexed_oracle(
        bins: &[u16],
        indices: &[u32],
        ordered_grads: &[GradHess],
        num_bins: u16,
    ) -> (Vec<HistBin>, Vec<u32>) {
        let nb = usize::from(num_bins);
        let mut hist = vec![HistBin::zero(); nb];
        let mut counts = vec![0u32; nb];
        for (&rid, &gh) in indices.iter().zip(ordered_grads.iter()) {
            let b = usize::from(bins[rid as usize]);
            hist[b].sum_grad += f64::from(gh.grad);
            hist[b].sum_hess += f64::from(gh.hess);
            counts[b] += 1;
        }
        (hist, counts)
    }

    #[test]
    fn dense_u16_indexed_avx2_zero_ulp_parity_across_regimes_and_adversarial_scales() {
        if !std::arch::is_x86_feature_detected!("avx2") {
            return;
        }
        let mut rng = SplitMix64::new(0x00E4_2048_ABCD_2026);
        let adversarial_f32: [f32; 8] = [
            0.0,
            -0.0,
            f32::from_bits(1),
            1e-30,
            -1e-12,
            1.0,
            -16_777_216.0, // -2^24
            1e20,
        ];

        #[cfg(miri)]
        let cases: &[(usize, usize, u16)] = &[
            (64, 0, 2048),
            (64, 1, 2048),
            (64, 3, 2048),
            (64, 7, 2048),
            (128, 35, 384),
            (128, 37, 385),
            (16_400, 67, 2048), // crosses U16_L1D_PREFETCH_ROWS (16,384) under Miri!
        ];
        #[cfg(not(miri))]
        let cases: &[(usize, usize, u16)] = &[
            (128, 0, 1),
            (128, 3, 16),
            (2_048, 1_600, 384),
            (2_048, 1_603, 385),
            (16_384, 4_095, 1_024),
            (16_385, 4_097, 2_048),
            (262_144, 32_768, 2_048),
        ];

        for &(total_rows, leaf_rows, num_bins) in cases {
            let mut bins = vec![0u16; total_rows];
            for slot in &mut bins {
                *slot = (rng.next_u64() % u64::from(num_bins)) as u16;
            }
            let mut indices = vec![0u32; leaf_rows];
            let mut grads = vec![GradHess::new(0.0, 0.0); leaf_rows];
            for i in 0..leaf_rows {
                let x = rng.next_u64();
                // Mix colliding same-quad indices with strided lookups.
                indices[i] = if i % 9 == 4 && i > 0 {
                    indices[i - 1]
                } else {
                    (x as usize % total_rows) as u32
                };
                let g = if i % 7 == 0 {
                    adversarial_f32[(x as usize) & 7]
                } else {
                    (((x >> 40) as f32) * (1.0 / 16_777_216.0) - 0.5) * 4.0
                };
                let h = if i % 11 == 0 {
                    adversarial_f32[((x >> 8) as usize) & 7].abs()
                } else {
                    0.05 + (((x >> 16) & 0xFF_FFFF) as f32) * (1.0 / 16_777_216.0)
                };
                grads[i] = GradHess::new(g, h);
            }

            let nb = usize::from(num_bins);
            // Deliberately pass oversized output slices (`nb + 7`) to test sub-slice bounds.
            let mut hist_scalar = vec![HistBin::zero(); nb + 7];
            let mut cnt_scalar = vec![0u32; nb + 7];
            let mut hist_avx2 = vec![HistBin::zero(); nb + 7];
            let mut cnt_avx2 = vec![0u32; nb + 7];

            build_histogram_dense_u16_indexed(
                &bins,
                &indices,
                &grads,
                num_bins,
                &mut hist_scalar,
                &mut cnt_scalar,
                KernelBackend::Scalar,
            )
            .unwrap();
            build_histogram_dense_u16_indexed(
                &bins,
                &indices,
                &grads,
                num_bins,
                &mut hist_avx2,
                &mut cnt_avx2,
                KernelBackend::Avx2,
            )
            .unwrap();

            assert_eq!(cnt_scalar[..nb], cnt_avx2[..nb]);
            for b in 0..nb {
                assert_eq!(
                    hist_scalar[b].sum_grad.to_bits(),
                    hist_avx2[b].sum_grad.to_bits(),
                    "grad ULP mismatch at bin {b} (rows={total_rows}, leaf={leaf_rows}, nb={num_bins})"
                );
                assert_eq!(
                    hist_scalar[b].sum_hess.to_bits(),
                    hist_avx2[b].sum_hess.to_bits(),
                    "hess ULP mismatch at bin {b} (rows={total_rows}, leaf={leaf_rows}, nb={num_bins})"
                );
            }

            if nb > DENSE_U16_MAX_4BUF_BINS || leaf_rows < 4 * nb {
                let (ora_h, ora_c) =
                    independent_naive_u16_indexed_oracle(&bins, &indices, &grads, num_bins);
                assert_eq!(ora_c, cnt_avx2[..nb]);
                for b in 0..nb {
                    assert_eq!(ora_h[b].sum_grad.to_bits(), hist_avx2[b].sum_grad.to_bits());
                    assert_eq!(ora_h[b].sum_hess.to_bits(), hist_avx2[b].sum_hess.to_bits());
                }
            }
        }
    }

    #[test]
    fn dense_u16_indexed_avx2_matches_scalar_error_precedence() {
        if !std::arch::is_x86_feature_detected!("avx2") {
            return;
        }
        let mut bins = vec![0u16; 32];
        bins[5] = 512; // invalid bin (>= 500)
        let grads = vec![GradHess::new(1.0, 1.0); 11];

        for bad_indices in [
            vec![1, 2, 32, 5, 0, 0, 0, 0, 0, 0, 0], // OOB row at lane 2 before invalid bin at lane 3
            vec![1, 5, 2, 3, 99, 0, 0, 0, 0, 0, 0], // invalid bin in chunk 0 before OOB row in chunk 1
            vec![0, 1, 2, 3, 4, 6, 7, 8, 0, 5, 99], // invalid bin in tail before OOB row in tail
        ] {
            let mut hs = vec![HistBin::zero(); 500];
            let mut cs = vec![0u32; 500];
            let mut ha = vec![HistBin::zero(); 500];
            let mut ca = vec![0u32; 500];
            let err_s = build_histogram_dense_u16_indexed(
                &bins,
                &bad_indices,
                &grads,
                500,
                &mut hs,
                &mut cs,
                KernelBackend::Scalar,
            )
            .unwrap_err();
            let err_a = build_histogram_dense_u16_indexed(
                &bins,
                &bad_indices,
                &grads,
                500,
                &mut ha,
                &mut ca,
                KernelBackend::Avx2,
            )
            .unwrap_err();
            assert_eq!(err_s, err_a);
        }
    }
}
