//! Multi-output `VectorLeaf` (`K >= 1`) histogram accumulation, merge, guarded subtraction,
//! and unconstrained numerical split-scanning micro-kernels (`Scalar`, `AVX2`, `AVX-512`).
//!
//! All `unsafe` SIMD intrinsics are strictly isolated inside private `x86_64` submodules
//! (`simd_avx2`, `simd_avx512`) behind safe zero-allocation L0 APIs. Every `unsafe` block
//! contains at most one unsafe operation, carries an explicit `// SAFETY:` proof, preserves
//! Miri Strict Provenance (`-Zmiri-strict-provenance`), and produces `0`-ULP IEEE-754
//! bit-identical results across [`KernelBackend::Scalar`], [`KernelBackend::Avx2`], and
//! [`KernelBackend::Avx512`].

#![deny(unsafe_code)]

use core::any::TypeId;
use core::ops::Range;

use crate::dataset::{
    BundledColumn, EfbSubFeature, FeatureBundle, FeatureColumn, FeatureColumnMeta,
    INACTIVE_BUNDLE_BIN_SLOT,
};
use crate::error::{ArborError, Result};
use crate::kernels::histogram::{
    CANCELLATION_MG_SQ_LIMIT, CANCELLATION_R2_SAFE, CANCELLATION_RATIO_LIMIT, KernelBackend,
    SubtractionStatus, check_bin_cancellation, check_bin_cancellation_exact, count_overflow_error,
    invalid_bin_error, merge_histograms, oob_row_error, subtract_histograms,
    subtract_histograms_in_place, unpack_u4_nibble,
};
use crate::partition::{
    DECISION_BLOCK_ROWS, PartitionColumn, ResolvedPartitionBackend, SplitDecision,
    build_column_u8_lut, eval_block_dispatch,
};
#[cfg(target_arch = "x86_64")]
use crate::partition::{is_avx2_available, is_partition_avx512_available};
use crate::types::{GradHess, GradHessF64, GradSample, HistBin};

/// Winning split returned by [`scan_vector_unconstrained_numerical_split`].
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct VectorUnconstrainedSplitWinner {
    /// Total split gain summed across all valid outputs (`> gain_threshold`).
    pub gain: f64,
    /// Quantized threshold bin (`bin <= threshold_bin` routes Left).
    pub threshold_bin: u16,
    /// Missing-value routing direction (`true` => missing goes Left).
    pub default_left: bool,
    /// Sample count routed to the Left child.
    pub left_count: u32,
    /// Sample count routed to the Right child.
    pub right_count: u32,
}

// ============================================================================
// Validation & Sealed GradSample Type-Dispatch Helpers
// ============================================================================

#[inline]
fn validate_k_outputs(k_outputs: usize) -> Result<()> {
    if k_outputs == 0 {
        return Err(ArborError::InvalidConfig {
            field: "k_outputs",
            reason: "k_outputs must be >= 1".to_string(),
        });
    }
    Ok(())
}

#[inline]
fn checked_mul_len(context: &'static str, a: usize, b: usize) -> Result<usize> {
    a.checked_mul(b).ok_or_else(|| ArborError::InvalidData {
        context,
        reason: format!("buffer length overflow: {a} * {b} exceeds usize::MAX"),
    })
}

#[inline(always)]
#[allow(unsafe_code)]
fn as_grad_hess_slice<G: GradSample>(s: &[G]) -> Option<&[GradHess]> {
    if TypeId::of::<G>() == TypeId::of::<GradHess>() {
        let ptr = s.as_ptr().cast::<GradHess>();
        // SAFETY: `TypeId::of::<G>() == TypeId::of::<GradHess>()` proves `G` and `GradHess`
        // are identical concrete types, so `ptr` references `s.len()` live initialized `GradHess`
        // elements with exact provenance and lifetime.
        Some(unsafe { core::slice::from_raw_parts(ptr, s.len()) })
    } else {
        None
    }
}

#[inline(always)]
#[allow(unsafe_code)]
fn as_grad_hess_slice_mut<G: GradSample>(s: &mut [G]) -> Option<&mut [GradHess]> {
    if TypeId::of::<G>() == TypeId::of::<GradHess>() {
        let len = s.len();
        let ptr = s.as_mut_ptr().cast::<GradHess>();
        // SAFETY: `TypeId::of::<G>() == TypeId::of::<GradHess>()` proves `G` and `GradHess`
        // are identical concrete types, so `ptr` uniquely references `len` live initialized
        // `GradHess` elements with exact provenance and lifetime.
        Some(unsafe { core::slice::from_raw_parts_mut(ptr, len) })
    } else {
        None
    }
}

#[inline(always)]
#[allow(unsafe_code)]
fn as_grad_hess_f64_slice<G: GradSample>(s: &[G]) -> Option<&[GradHessF64]> {
    if TypeId::of::<G>() == TypeId::of::<GradHessF64>() {
        let ptr = s.as_ptr().cast::<GradHessF64>();
        // SAFETY: `TypeId::of::<G>() == TypeId::of::<GradHessF64>()` proves `G` and `GradHessF64`
        // are identical concrete types, so `ptr` references `s.len()` live initialized
        // `GradHessF64` elements with exact provenance and lifetime.
        Some(unsafe { core::slice::from_raw_parts(ptr, s.len()) })
    } else {
        None
    }
}

#[inline(always)]
#[allow(unsafe_code)]
fn as_grad_hess_f64_slice_mut<G: GradSample>(s: &mut [G]) -> Option<&mut [GradHessF64]> {
    if TypeId::of::<G>() == TypeId::of::<GradHessF64>() {
        let len = s.len();
        let ptr = s.as_mut_ptr().cast::<GradHessF64>();
        // SAFETY: `TypeId::of::<G>() == TypeId::of::<GradHessF64>()` proves `G` and `GradHessF64`
        // are identical concrete types, so `ptr` uniquely references `len` live initialized
        // `GradHessF64` elements with exact provenance and lifetime.
        Some(unsafe { core::slice::from_raw_parts_mut(ptr, len) })
    } else {
        None
    }
}

/// Cold exact suffix summation over `right_start..k_fin` (plus optional missing bin) for a single
/// channel `k` when `parent - left` triggers the `2^20` cancellation guard.
#[cold]
#[inline(never)]
fn vector_right_sum_exact_suffix(
    hist: &[HistBin],
    counts: &[u32],
    k_outputs: usize,
    k: usize,
    right_start: usize,
    k_fin: usize,
    right_miss: Option<HistBin>,
) -> HistBin {
    let mut exact = HistBin::zero();
    for b in right_start..k_fin {
        if counts[b] > 0 {
            exact.add_assign(hist[b * k_outputs + k]);
        }
    }
    if let Some(m) = right_miss {
        exact.add_assign(m);
    }
    exact
}

#[inline]
#[cfg(target_arch = "x86_64")]
fn should_tile_k4(nb: usize, k_outputs: usize, n_rows: usize) -> bool {
    #[cfg(miri)]
    const TILE_THRESHOLD_BYTES: usize = 512;
    #[cfg(not(miri))]
    const TILE_THRESHOLD_BYTES: usize = 32 * 1024;

    k_outputs > 4
        && nb > 0
        && nb <= 256
        && nb
            .saturating_mul(k_outputs)
            .saturating_mul(core::mem::size_of::<HistBin>())
            > TILE_THRESHOLD_BYTES
        && n_rows >= nb.saturating_mul(2)
}

#[inline]
fn validate_u4_column(
    context: &'static str,
    packed_bins: &[u8],
    num_rows: usize,
    nb: usize,
) -> Result<()> {
    if nb == 0 || nb > 16 {
        return Err(ArborError::InvalidData {
            context,
            reason: format!("DenseU4 num_bins must be in 1..=16, got {nb}"),
        });
    }
    let expected_bytes = num_rows.div_ceil(2);
    if packed_bins.len() != expected_bytes {
        return Err(ArborError::ShapeMismatch {
            context,
            expected: expected_bytes,
            actual: packed_bins.len(),
        });
    }
    Ok(())
}

// ============================================================================
// Pure Safe Scalar Reference Implementations (Authoritative 0-ULP Oracle)
// ============================================================================

fn pack_vector_grads_interleaved_scalar<G: GradSample>(
    class_major: &[G],
    n_rows: usize,
    k_outputs: usize,
    out_row_gh: &mut [G],
) {
    if k_outputs == 1 {
        out_row_gh.copy_from_slice(class_major);
        return;
    }
    match k_outputs {
        2 => {
            let c0 = &class_major[..n_rows];
            let c1 = &class_major[n_rows..2 * n_rows];
            for i in 0..n_rows {
                out_row_gh[i * 2] = c0[i];
                out_row_gh[i * 2 + 1] = c1[i];
            }
        }
        3 => {
            let c0 = &class_major[..n_rows];
            let c1 = &class_major[n_rows..2 * n_rows];
            let c2 = &class_major[2 * n_rows..3 * n_rows];
            for i in 0..n_rows {
                let b = i * 3;
                out_row_gh[b] = c0[i];
                out_row_gh[b + 1] = c1[i];
                out_row_gh[b + 2] = c2[i];
            }
        }
        4 => {
            let c0 = &class_major[..n_rows];
            let c1 = &class_major[n_rows..2 * n_rows];
            let c2 = &class_major[2 * n_rows..3 * n_rows];
            let c3 = &class_major[3 * n_rows..4 * n_rows];
            for i in 0..n_rows {
                let b = i * 4;
                out_row_gh[b] = c0[i];
                out_row_gh[b + 1] = c1[i];
                out_row_gh[b + 2] = c2[i];
                out_row_gh[b + 3] = c3[i];
            }
        }
        7 => {
            let c0 = &class_major[..n_rows];
            let c1 = &class_major[n_rows..2 * n_rows];
            let c2 = &class_major[2 * n_rows..3 * n_rows];
            let c3 = &class_major[3 * n_rows..4 * n_rows];
            let c4 = &class_major[4 * n_rows..5 * n_rows];
            let c5 = &class_major[5 * n_rows..6 * n_rows];
            let c6 = &class_major[6 * n_rows..7 * n_rows];
            for i in 0..n_rows {
                let b = i * 7;
                out_row_gh[b] = c0[i];
                out_row_gh[b + 1] = c1[i];
                out_row_gh[b + 2] = c2[i];
                out_row_gh[b + 3] = c3[i];
                out_row_gh[b + 4] = c4[i];
                out_row_gh[b + 5] = c5[i];
                out_row_gh[b + 6] = c6[i];
            }
        }
        _ => {
            for row in 0..n_rows {
                let base = row * k_outputs;
                for k in 0..k_outputs {
                    out_row_gh[base + k] = class_major[k * n_rows + row];
                }
            }
        }
    }
}

fn gather_vector_grads_indexed_scalar<G: GradSample>(
    row_gh: &[G],
    indices: &[u32],
    k_outputs: usize,
    out_ordered: &mut [G],
) {
    for (pos, &r) in indices.iter().enumerate() {
        let s = (r as usize) * k_outputs;
        let d = pos * k_outputs;
        out_ordered[d..d + k_outputs].copy_from_slice(&row_gh[s..s + k_outputs]);
    }
}

fn sum_vector_grads_contiguous_scalar<G: GradSample>(
    ordered_gh: &[G],
    len: usize,
    k_outputs: usize,
    block_size: usize,
    out_sums: &mut [HistBin],
) {
    out_sums[..k_outputs].fill(HistBin::zero());
    if len == 0 {
        return;
    }
    let bs = block_size.max(32);
    let num_blocks = len.div_ceil(bs);
    let mut local = [HistBin::zero(); 16];
    for b in 0..num_blocks {
        let s = b * bs;
        let e = (s + bs).min(len);
        let mut k_base = 0usize;
        while k_base < k_outputs {
            let chunk_k = (k_outputs - k_base).min(16);
            local[..chunk_k].fill(HistBin::zero());
            for pos in s..e {
                let src = &ordered_gh[pos * k_outputs + k_base..pos * k_outputs + k_base + chunk_k];
                for j in 0..chunk_k {
                    src[j].accumulate_into(&mut local[j]);
                }
            }
            for j in 0..chunk_k {
                out_sums[k_base + j].add_assign(local[j]);
            }
            k_base += chunk_k;
        }
    }
}

fn sum_vector_grads_indexed_scalar<G: GradSample>(
    row_gh: &[G],
    indices: &[u32],
    k_outputs: usize,
    block_size: usize,
    out_sums: &mut [HistBin],
) {
    let len = indices.len();
    out_sums[..k_outputs].fill(HistBin::zero());
    if len == 0 {
        return;
    }
    let bs = block_size.max(32);
    let num_blocks = len.div_ceil(bs);
    let mut local = [HistBin::zero(); 16];
    for b in 0..num_blocks {
        let s = b * bs;
        let e = (s + bs).min(len);
        let mut k_base = 0usize;
        while k_base < k_outputs {
            let chunk_k = (k_outputs - k_base).min(16);
            local[..chunk_k].fill(HistBin::zero());
            for &r_u32 in &indices[s..e] {
                let base = (r_u32 as usize) * k_outputs + k_base;
                let src = &row_gh[base..base + chunk_k];
                for j in 0..chunk_k {
                    src[j].accumulate_into(&mut local[j]);
                }
            }
            for j in 0..chunk_k {
                out_sums[k_base + j].add_assign(local[j]);
            }
            k_base += chunk_k;
        }
    }
}

fn reconstruct_vector_most_freq_bin_scalar(
    hist: &mut [HistBin],
    counts: &mut [u32],
    nb: usize,
    mfb: usize,
    k_outputs: usize,
    cell_sums: &[HistBin],
    cell_count: u32,
) -> SubtractionStatus {
    let mut other_cnt = 0u64;
    for (b, &c) in counts.iter().enumerate().take(nb) {
        if b != mfb {
            other_cnt += u64::from(c);
        }
    }
    if other_cnt > u64::from(cell_count) {
        return SubtractionStatus::NeedsRecompute;
    }
    let mfb_cnt = cell_count - (other_cnt as u32);
    counts[mfb] = mfb_cnt;
    if mfb_cnt == 0 {
        hist[mfb * k_outputs..(mfb + 1) * k_outputs].fill(HistBin::zero());
        return SubtractionStatus::Exact;
    }

    for (k, &parent_k) in cell_sums.iter().enumerate().take(k_outputs) {
        let mut other_sum = HistBin::zero();
        for (b, &c) in counts.iter().enumerate().take(nb) {
            if b != mfb && c > 0 {
                other_sum.add_assign(hist[b * k_outputs + k]);
            }
        }
        let diff = HistBin::subtract(parent_k, other_sum);
        if check_bin_cancellation(parent_k, other_sum, diff) {
            return SubtractionStatus::NeedsRecompute;
        }
        hist[mfb * k_outputs + k] = diff;
    }
    SubtractionStatus::Exact
}

#[inline(always)]
fn accum_row_scalar<G: GradSample>(
    hist: &mut [HistBin],
    counts: &mut [u32],
    bin: usize,
    src: &[G],
    k_outputs: usize,
) {
    counts[bin] += 1;
    let dst = &mut hist[bin * k_outputs..(bin + 1) * k_outputs];
    for k in 0..k_outputs {
        src[k].accumulate_into(&mut dst[k]);
    }
}

#[allow(clippy::too_many_arguments)]
fn build_vector_column_histogram_contiguous_scalar<G: GradSample>(
    col: &FeatureColumn,
    meta: &FeatureColumnMeta,
    row_range: Range<usize>,
    ordered_gh: &[G],
    k_outputs: usize,
    cell_sums: &[HistBin],
    reconstruct_sparse_mfb: bool,
    out_hist: &mut [HistBin],
    out_counts: &mut [u32],
) -> Result<()> {
    const CTX: &str = "build_vector_column_histogram_contiguous";
    let nb = usize::from(meta.num_bins);
    out_hist[..nb * k_outputs].fill(HistBin::zero());
    out_counts[..nb].fill(0);
    let len = row_range.len();
    if len == 0 {
        return Ok(());
    }
    let start = row_range.start;
    let end = row_range.end;

    match col {
        FeatureColumn::Trivial { .. } => {
            out_counts[0] = len as u32;
            if reconstruct_sparse_mfb {
                out_hist[..k_outputs].copy_from_slice(&cell_sums[..k_outputs]);
            }
        }
        FeatureColumn::DenseU4 { packed_bins, .. } => {
            for pos in 0..len {
                let b = usize::from(unpack_u4_nibble(packed_bins, start + pos));
                if b >= nb {
                    return Err(invalid_bin_error(CTX, pos, b as u16, meta.num_bins));
                }
                accum_row_scalar(
                    out_hist,
                    out_counts,
                    b,
                    &ordered_gh[pos * k_outputs..(pos + 1) * k_outputs],
                    k_outputs,
                );
            }
        }
        FeatureColumn::DenseU8 { bins } => {
            for (pos, &b_u8) in bins[start..end].iter().enumerate() {
                let b = usize::from(b_u8);
                if b >= nb {
                    return Err(invalid_bin_error(CTX, pos, u16::from(b_u8), meta.num_bins));
                }
                accum_row_scalar(
                    out_hist,
                    out_counts,
                    b,
                    &ordered_gh[pos * k_outputs..(pos + 1) * k_outputs],
                    k_outputs,
                );
            }
        }
        FeatureColumn::DenseU16 { bins } => {
            for (pos, &b_u16) in bins[start..end].iter().enumerate() {
                let b = usize::from(b_u16);
                if b >= nb {
                    return Err(invalid_bin_error(CTX, pos, b_u16, meta.num_bins));
                }
                accum_row_scalar(
                    out_hist,
                    out_counts,
                    b,
                    &ordered_gh[pos * k_outputs..(pos + 1) * k_outputs],
                    k_outputs,
                );
            }
        }
        FeatureColumn::SparseU8 {
            row_indices,
            bins,
            most_freq_bin,
            ..
        } => {
            let mfb = usize::from(*most_freq_bin);
            if mfb >= nb {
                return Err(invalid_bin_error(
                    CTX,
                    0,
                    u16::from(*most_freq_bin),
                    meta.num_bins,
                ));
            }
            let sp_start = row_indices.partition_point(|&r| (r as usize) < start);
            let mut sp = sp_start;
            while sp < row_indices.len() {
                let r = row_indices[sp] as usize;
                if r >= end {
                    break;
                }
                let b = usize::from(bins[sp]);
                if b >= nb {
                    return Err(invalid_bin_error(CTX, r - start, b as u16, meta.num_bins));
                }
                let pos = r - start;
                accum_row_scalar(
                    out_hist,
                    out_counts,
                    b,
                    &ordered_gh[pos * k_outputs..(pos + 1) * k_outputs],
                    k_outputs,
                );
                sp += 1;
            }
            if reconstruct_sparse_mfb
                && reconstruct_vector_most_freq_bin_scalar(
                    out_hist, out_counts, nb, mfb, k_outputs, cell_sums, len as u32,
                ) == SubtractionStatus::NeedsRecompute
            {
                out_hist[..nb * k_outputs].fill(HistBin::zero());
                out_counts[..nb].fill(0);
                let mut sp2 = sp_start;
                for pos in 0..len {
                    let r = start + pos;
                    while sp2 < row_indices.len() && (row_indices[sp2] as usize) < r {
                        sp2 += 1;
                    }
                    let b = if sp2 < row_indices.len() && (row_indices[sp2] as usize) == r {
                        let val = usize::from(bins[sp2]);
                        sp2 += 1;
                        val
                    } else {
                        mfb
                    };
                    accum_row_scalar(
                        out_hist,
                        out_counts,
                        b,
                        &ordered_gh[pos * k_outputs..(pos + 1) * k_outputs],
                        k_outputs,
                    );
                }
            }
        }
        FeatureColumn::SparseU16 {
            row_indices,
            bins,
            most_freq_bin,
            ..
        } => {
            let mfb = usize::from(*most_freq_bin);
            if mfb >= nb {
                return Err(invalid_bin_error(CTX, 0, *most_freq_bin, meta.num_bins));
            }
            let sp_start = row_indices.partition_point(|&r| (r as usize) < start);
            let mut sp = sp_start;
            while sp < row_indices.len() {
                let r = row_indices[sp] as usize;
                if r >= end {
                    break;
                }
                let b = usize::from(bins[sp]);
                if b >= nb {
                    return Err(invalid_bin_error(CTX, r - start, b as u16, meta.num_bins));
                }
                let pos = r - start;
                accum_row_scalar(
                    out_hist,
                    out_counts,
                    b,
                    &ordered_gh[pos * k_outputs..(pos + 1) * k_outputs],
                    k_outputs,
                );
                sp += 1;
            }
            if reconstruct_sparse_mfb
                && reconstruct_vector_most_freq_bin_scalar(
                    out_hist, out_counts, nb, mfb, k_outputs, cell_sums, len as u32,
                ) == SubtractionStatus::NeedsRecompute
            {
                out_hist[..nb * k_outputs].fill(HistBin::zero());
                out_counts[..nb].fill(0);
                let mut sp2 = sp_start;
                for pos in 0..len {
                    let r = start + pos;
                    while sp2 < row_indices.len() && (row_indices[sp2] as usize) < r {
                        sp2 += 1;
                    }
                    let b = if sp2 < row_indices.len() && (row_indices[sp2] as usize) == r {
                        let val = usize::from(bins[sp2]);
                        sp2 += 1;
                        val
                    } else {
                        mfb
                    };
                    accum_row_scalar(
                        out_hist,
                        out_counts,
                        b,
                        &ordered_gh[pos * k_outputs..(pos + 1) * k_outputs],
                        k_outputs,
                    );
                }
            }
        }
    }
    Ok(())
}

#[allow(clippy::too_many_arguments)]
fn build_vector_column_histogram_indexed_scalar<G: GradSample>(
    col: &FeatureColumn,
    meta: &FeatureColumnMeta,
    indices: &[u32],
    indices_sorted: bool,
    ordered_gh: &[G],
    k_outputs: usize,
    cell_sums: &[HistBin],
    reconstruct_sparse_mfb: bool,
    out_hist: &mut [HistBin],
    out_counts: &mut [u32],
) -> Result<()> {
    const CTX: &str = "build_vector_column_histogram_indexed";
    let nb = usize::from(meta.num_bins);
    out_hist[..nb * k_outputs].fill(HistBin::zero());
    out_counts[..nb].fill(0);
    let len = indices.len();
    if len == 0 {
        return Ok(());
    }
    let num_rows = col.num_rows();

    match col {
        FeatureColumn::Trivial { .. } => {
            for &r_u32 in indices {
                if (r_u32 as usize) >= num_rows {
                    return Err(oob_row_error(CTX, r_u32, num_rows));
                }
            }
            out_counts[0] = len as u32;
            if reconstruct_sparse_mfb {
                out_hist[..k_outputs].copy_from_slice(&cell_sums[..k_outputs]);
            }
        }
        FeatureColumn::DenseU4 { packed_bins, .. } => {
            for (pos, &r_u32) in indices.iter().enumerate() {
                let r = r_u32 as usize;
                if r >= num_rows {
                    return Err(oob_row_error(CTX, r_u32, num_rows));
                }
                let b = usize::from(unpack_u4_nibble(packed_bins, r));
                if b >= nb {
                    return Err(invalid_bin_error(CTX, pos, b as u16, meta.num_bins));
                }
                accum_row_scalar(
                    out_hist,
                    out_counts,
                    b,
                    &ordered_gh[pos * k_outputs..(pos + 1) * k_outputs],
                    k_outputs,
                );
            }
        }
        FeatureColumn::DenseU8 { bins } => {
            for (pos, &r_u32) in indices.iter().enumerate() {
                let r = r_u32 as usize;
                if r >= num_rows {
                    return Err(oob_row_error(CTX, r_u32, num_rows));
                }
                let b = usize::from(bins[r]);
                if b >= nb {
                    return Err(invalid_bin_error(CTX, pos, b as u16, meta.num_bins));
                }
                accum_row_scalar(
                    out_hist,
                    out_counts,
                    b,
                    &ordered_gh[pos * k_outputs..(pos + 1) * k_outputs],
                    k_outputs,
                );
            }
        }
        FeatureColumn::DenseU16 { bins } => {
            for (pos, &r_u32) in indices.iter().enumerate() {
                let r = r_u32 as usize;
                if r >= num_rows {
                    return Err(oob_row_error(CTX, r_u32, num_rows));
                }
                let b = usize::from(bins[r]);
                if b >= nb {
                    return Err(invalid_bin_error(CTX, pos, b as u16, meta.num_bins));
                }
                accum_row_scalar(
                    out_hist,
                    out_counts,
                    b,
                    &ordered_gh[pos * k_outputs..(pos + 1) * k_outputs],
                    k_outputs,
                );
            }
        }
        FeatureColumn::SparseU8 {
            row_indices,
            bins,
            most_freq_bin,
            ..
        } => {
            let mfb = usize::from(*most_freq_bin);
            if mfb >= nb {
                return Err(invalid_bin_error(
                    CTX,
                    0,
                    u16::from(*most_freq_bin),
                    meta.num_bins,
                ));
            }
            if indices_sorted {
                let first_r = indices[0] as usize;
                let mut sp = row_indices.partition_point(|&sr| (sr as usize) < first_r);
                for (pos, &r_u32) in indices.iter().enumerate() {
                    let r = r_u32 as usize;
                    if r >= num_rows {
                        return Err(oob_row_error(CTX, r_u32, num_rows));
                    }
                    if sp < row_indices.len() && (row_indices[sp] as usize) < r {
                        let next = sp + 1;
                        if next < row_indices.len() && (row_indices[next] as usize) < r {
                            sp += row_indices[sp..].partition_point(|&sr| (sr as usize) < r);
                        } else {
                            sp = next;
                        }
                    }
                    if sp < row_indices.len() && (row_indices[sp] as usize) == r {
                        let val = usize::from(bins[sp]);
                        if val >= nb {
                            return Err(invalid_bin_error(CTX, pos, val as u16, meta.num_bins));
                        }
                        sp += 1;
                        accum_row_scalar(
                            out_hist,
                            out_counts,
                            val,
                            &ordered_gh[pos * k_outputs..(pos + 1) * k_outputs],
                            k_outputs,
                        );
                    }
                }
            } else {
                for (pos, &r_u32) in indices.iter().enumerate() {
                    if (r_u32 as usize) >= num_rows {
                        return Err(oob_row_error(CTX, r_u32, num_rows));
                    }
                    if let Ok(sp) = row_indices.binary_search(&r_u32) {
                        let val = usize::from(bins[sp]);
                        if val >= nb {
                            return Err(invalid_bin_error(CTX, pos, val as u16, meta.num_bins));
                        }
                        accum_row_scalar(
                            out_hist,
                            out_counts,
                            val,
                            &ordered_gh[pos * k_outputs..(pos + 1) * k_outputs],
                            k_outputs,
                        );
                    }
                }
            }
            if reconstruct_sparse_mfb
                && reconstruct_vector_most_freq_bin_scalar(
                    out_hist, out_counts, nb, mfb, k_outputs, cell_sums, len as u32,
                ) == SubtractionStatus::NeedsRecompute
            {
                out_hist[..nb * k_outputs].fill(HistBin::zero());
                out_counts[..nb].fill(0);
                if indices_sorted {
                    let first_r = indices[0] as usize;
                    let mut sp = row_indices.partition_point(|&sr| (sr as usize) < first_r);
                    for (pos, &r_u32) in indices.iter().enumerate() {
                        let r = r_u32 as usize;
                        if sp < row_indices.len() && (row_indices[sp] as usize) < r {
                            let next = sp + 1;
                            if next < row_indices.len() && (row_indices[next] as usize) < r {
                                sp += row_indices[sp..].partition_point(|&sr| (sr as usize) < r);
                            } else {
                                sp = next;
                            }
                        }
                        let b = if sp < row_indices.len() && (row_indices[sp] as usize) == r {
                            let val = usize::from(bins[sp]);
                            sp += 1;
                            val
                        } else {
                            mfb
                        };
                        accum_row_scalar(
                            out_hist,
                            out_counts,
                            b,
                            &ordered_gh[pos * k_outputs..(pos + 1) * k_outputs],
                            k_outputs,
                        );
                    }
                } else {
                    for (pos, &r_u32) in indices.iter().enumerate() {
                        let b = match row_indices.binary_search(&r_u32) {
                            Ok(sp) => usize::from(bins[sp]),
                            Err(_) => mfb,
                        };
                        accum_row_scalar(
                            out_hist,
                            out_counts,
                            b,
                            &ordered_gh[pos * k_outputs..(pos + 1) * k_outputs],
                            k_outputs,
                        );
                    }
                }
            }
        }
        FeatureColumn::SparseU16 {
            row_indices,
            bins,
            most_freq_bin,
            ..
        } => {
            let mfb = usize::from(*most_freq_bin);
            if mfb >= nb {
                return Err(invalid_bin_error(CTX, 0, *most_freq_bin, meta.num_bins));
            }
            if indices_sorted {
                let first_r = indices[0] as usize;
                let mut sp = row_indices.partition_point(|&sr| (sr as usize) < first_r);
                for (pos, &r_u32) in indices.iter().enumerate() {
                    let r = r_u32 as usize;
                    if r >= num_rows {
                        return Err(oob_row_error(CTX, r_u32, num_rows));
                    }
                    if sp < row_indices.len() && (row_indices[sp] as usize) < r {
                        let next = sp + 1;
                        if next < row_indices.len() && (row_indices[next] as usize) < r {
                            sp += row_indices[sp..].partition_point(|&sr| (sr as usize) < r);
                        } else {
                            sp = next;
                        }
                    }
                    if sp < row_indices.len() && (row_indices[sp] as usize) == r {
                        let val = usize::from(bins[sp]);
                        if val >= nb {
                            return Err(invalid_bin_error(CTX, pos, val as u16, meta.num_bins));
                        }
                        sp += 1;
                        accum_row_scalar(
                            out_hist,
                            out_counts,
                            val,
                            &ordered_gh[pos * k_outputs..(pos + 1) * k_outputs],
                            k_outputs,
                        );
                    }
                }
            } else {
                for (pos, &r_u32) in indices.iter().enumerate() {
                    if (r_u32 as usize) >= num_rows {
                        return Err(oob_row_error(CTX, r_u32, num_rows));
                    }
                    if let Ok(sp) = row_indices.binary_search(&r_u32) {
                        let val = usize::from(bins[sp]);
                        if val >= nb {
                            return Err(invalid_bin_error(CTX, pos, val as u16, meta.num_bins));
                        }
                        accum_row_scalar(
                            out_hist,
                            out_counts,
                            val,
                            &ordered_gh[pos * k_outputs..(pos + 1) * k_outputs],
                            k_outputs,
                        );
                    }
                }
            }
            if reconstruct_sparse_mfb
                && reconstruct_vector_most_freq_bin_scalar(
                    out_hist, out_counts, nb, mfb, k_outputs, cell_sums, len as u32,
                ) == SubtractionStatus::NeedsRecompute
            {
                out_hist[..nb * k_outputs].fill(HistBin::zero());
                out_counts[..nb].fill(0);
                if indices_sorted {
                    let first_r = indices[0] as usize;
                    let mut sp = row_indices.partition_point(|&sr| (sr as usize) < first_r);
                    for (pos, &r_u32) in indices.iter().enumerate() {
                        let r = r_u32 as usize;
                        if sp < row_indices.len() && (row_indices[sp] as usize) < r {
                            let next = sp + 1;
                            if next < row_indices.len() && (row_indices[next] as usize) < r {
                                sp += row_indices[sp..].partition_point(|&sr| (sr as usize) < r);
                            } else {
                                sp = next;
                            }
                        }
                        let b = if sp < row_indices.len() && (row_indices[sp] as usize) == r {
                            let val = usize::from(bins[sp]);
                            sp += 1;
                            val
                        } else {
                            mfb
                        };
                        accum_row_scalar(
                            out_hist,
                            out_counts,
                            b,
                            &ordered_gh[pos * k_outputs..(pos + 1) * k_outputs],
                            k_outputs,
                        );
                    }
                } else {
                    for (pos, &r_u32) in indices.iter().enumerate() {
                        let b = match row_indices.binary_search(&r_u32) {
                            Ok(sp) => usize::from(bins[sp]),
                            Err(_) => mfb,
                        };
                        accum_row_scalar(
                            out_hist,
                            out_counts,
                            b,
                            &ordered_gh[pos * k_outputs..(pos + 1) * k_outputs],
                            k_outputs,
                        );
                    }
                }
            }
        }
    }
    Ok(())
}

#[allow(clippy::too_many_arguments)]
fn accum_vector_bundle_raw_contiguous_scalar<G: GradSample>(
    col: &BundledColumn,
    row_range: Range<usize>,
    ordered_gh: &[G],
    k_outputs: usize,
    lut: &[u32],
    slot_len: usize,
    group_bins: &mut [HistBin],
    group_counts: &mut [u32],
) -> Result<()> {
    const CTX: &str = "accum_vector_bundle_raw_contiguous";
    group_bins[..slot_len * k_outputs].fill(HistBin::zero());
    group_counts[..slot_len].fill(0);
    let len = row_range.len();
    if len == 0 {
        return Ok(());
    }
    let start = row_range.start;
    let end = row_range.end;

    let mut scatter_bb = |bb: usize, pos: usize| -> Result<()> {
        let Some(&rel_u32) = lut.get(bb) else {
            return Err(ArborError::InvalidData {
                context: CTX,
                reason: format!("bundle bin {bb} out of bounds for lut len {}", lut.len()),
            });
        };
        if rel_u32 != INACTIVE_BUNDLE_BIN_SLOT {
            let rel = rel_u32 as usize;
            if rel >= slot_len {
                return Err(ArborError::InvalidData {
                    context: CTX,
                    reason: format!("bundle lut slot {rel} out of bounds for slot_len={slot_len}"),
                });
            }
            accum_row_scalar(
                group_bins,
                group_counts,
                rel,
                &ordered_gh[pos * k_outputs..(pos + 1) * k_outputs],
                k_outputs,
            );
        }
        Ok(())
    };

    match col {
        BundledColumn::DenseU8 { bins } => {
            for (pos, &bb) in bins[start..end].iter().enumerate() {
                scatter_bb(usize::from(bb), pos)?;
            }
        }
        BundledColumn::DenseU16 { bins } => {
            for (pos, &bb) in bins[start..end].iter().enumerate() {
                scatter_bb(usize::from(bb), pos)?;
            }
        }
        BundledColumn::SparseU8 {
            row_indices, bins, ..
        } => {
            let mut sp = row_indices.partition_point(|&r| (r as usize) < start);
            while sp < row_indices.len() {
                let r = row_indices[sp] as usize;
                if r >= end {
                    break;
                }
                scatter_bb(usize::from(bins[sp]), r - start)?;
                sp += 1;
            }
        }
        BundledColumn::SparseU16 {
            row_indices, bins, ..
        } => {
            let mut sp = row_indices.partition_point(|&r| (r as usize) < start);
            while sp < row_indices.len() {
                let r = row_indices[sp] as usize;
                if r >= end {
                    break;
                }
                scatter_bb(usize::from(bins[sp]), r - start)?;
                sp += 1;
            }
        }
    }
    Ok(())
}

#[allow(clippy::too_many_arguments)]
fn accum_vector_bundle_raw_indexed_scalar<G: GradSample>(
    col: &BundledColumn,
    indices: &[u32],
    indices_sorted: bool,
    ordered_gh: &[G],
    k_outputs: usize,
    lut: &[u32],
    slot_len: usize,
    group_bins: &mut [HistBin],
    group_counts: &mut [u32],
) -> Result<()> {
    const CTX: &str = "accum_vector_bundle_raw_indexed";
    group_bins[..slot_len * k_outputs].fill(HistBin::zero());
    group_counts[..slot_len].fill(0);
    if indices.is_empty() {
        return Ok(());
    }
    let num_rows = col.num_rows();

    let mut scatter_bb = |bb: usize, pos: usize| -> Result<()> {
        let Some(&rel_u32) = lut.get(bb) else {
            return Err(ArborError::InvalidData {
                context: CTX,
                reason: format!("bundle bin {bb} out of bounds for lut len {}", lut.len()),
            });
        };
        if rel_u32 != INACTIVE_BUNDLE_BIN_SLOT {
            let rel = rel_u32 as usize;
            if rel >= slot_len {
                return Err(ArborError::InvalidData {
                    context: CTX,
                    reason: format!("bundle lut slot {rel} out of bounds for slot_len={slot_len}"),
                });
            }
            accum_row_scalar(
                group_bins,
                group_counts,
                rel,
                &ordered_gh[pos * k_outputs..(pos + 1) * k_outputs],
                k_outputs,
            );
        }
        Ok(())
    };

    match col {
        BundledColumn::DenseU8 { bins } => {
            for (pos, &r_u32) in indices.iter().enumerate() {
                let r = r_u32 as usize;
                if r >= num_rows {
                    return Err(oob_row_error(CTX, r_u32, num_rows));
                }
                scatter_bb(usize::from(bins[r]), pos)?;
            }
        }
        BundledColumn::DenseU16 { bins } => {
            for (pos, &r_u32) in indices.iter().enumerate() {
                let r = r_u32 as usize;
                if r >= num_rows {
                    return Err(oob_row_error(CTX, r_u32, num_rows));
                }
                scatter_bb(usize::from(bins[r]), pos)?;
            }
        }
        BundledColumn::SparseU8 {
            row_indices, bins, ..
        } => {
            if indices_sorted {
                let first_r = indices[0] as usize;
                let mut sp = row_indices.partition_point(|&sr| (sr as usize) < first_r);
                for (pos, &r_u32) in indices.iter().enumerate() {
                    let r = r_u32 as usize;
                    if r >= num_rows {
                        return Err(oob_row_error(CTX, r_u32, num_rows));
                    }
                    if sp < row_indices.len() && (row_indices[sp] as usize) < r {
                        let next = sp + 1;
                        if next < row_indices.len() && (row_indices[next] as usize) < r {
                            sp += row_indices[sp..].partition_point(|&sr| (sr as usize) < r);
                        } else {
                            sp = next;
                        }
                    }
                    if sp < row_indices.len() && (row_indices[sp] as usize) == r {
                        scatter_bb(usize::from(bins[sp]), pos)?;
                        sp += 1;
                    }
                }
            } else {
                for (pos, &r_u32) in indices.iter().enumerate() {
                    if (r_u32 as usize) >= num_rows {
                        return Err(oob_row_error(CTX, r_u32, num_rows));
                    }
                    if let Ok(sp) = row_indices.binary_search(&r_u32) {
                        scatter_bb(usize::from(bins[sp]), pos)?;
                    }
                }
            }
        }
        BundledColumn::SparseU16 {
            row_indices, bins, ..
        } => {
            if indices_sorted {
                let first_r = indices[0] as usize;
                let mut sp = row_indices.partition_point(|&sr| (sr as usize) < first_r);
                for (pos, &r_u32) in indices.iter().enumerate() {
                    let r = r_u32 as usize;
                    if r >= num_rows {
                        return Err(oob_row_error(CTX, r_u32, num_rows));
                    }
                    if sp < row_indices.len() && (row_indices[sp] as usize) < r {
                        let next = sp + 1;
                        if next < row_indices.len() && (row_indices[next] as usize) < r {
                            sp += row_indices[sp..].partition_point(|&sr| (sr as usize) < r);
                        } else {
                            sp = next;
                        }
                    }
                    if sp < row_indices.len() && (row_indices[sp] as usize) == r {
                        scatter_bb(usize::from(bins[sp]), pos)?;
                        sp += 1;
                    }
                }
            } else {
                for (pos, &r_u32) in indices.iter().enumerate() {
                    if (r_u32 as usize) >= num_rows {
                        return Err(oob_row_error(CTX, r_u32, num_rows));
                    }
                    if let Ok(sp) = row_indices.binary_search(&r_u32) {
                        scatter_bb(usize::from(bins[sp]), pos)?;
                    }
                }
            }
        }
    }
    Ok(())
}

fn merge_vector_histograms_in_place_scalar(
    dst_bins: &mut [HistBin],
    dst_counts: &mut [u32],
    src_bins: &[HistBin],
    src_counts: &[u32],
    nb: usize,
    k_outputs: usize,
) -> Result<()> {
    const CTX: &str = "merge_vector_histograms_in_place";
    for b in 0..nb {
        if dst_counts[b].checked_add(src_counts[b]).is_none() {
            return Err(count_overflow_error(CTX, b, dst_counts[b], src_counts[b]));
        }
    }
    for b in 0..nb {
        dst_counts[b] += src_counts[b];
    }
    let total_bins = nb * k_outputs;
    for i in 0..total_bins {
        dst_bins[i].add_assign(src_bins[i]);
    }
    Ok(())
}

#[allow(clippy::too_many_arguments)]
fn subtract_vector_histograms_scalar(
    parent_bins: &[HistBin],
    parent_counts: &[u32],
    built_bins: &[HistBin],
    built_counts: &[u32],
    nb: usize,
    k_outputs: usize,
    out_bins: &mut [HistBin],
    out_counts: &mut [u32],
) -> SubtractionStatus {
    for b in 0..nb {
        let Some(dc) = parent_counts[b].checked_sub(built_counts[b]) else {
            return SubtractionStatus::NeedsRecompute;
        };
        out_counts[b] = dc;
        let off = b * k_outputs;
        if dc == 0 {
            out_bins[off..off + k_outputs].fill(HistBin::zero());
        } else {
            for k in 0..k_outputs {
                let p_bk = parent_bins[off + k];
                let b_bk = built_bins[off + k];
                let diff = HistBin::subtract(p_bk, b_bk);
                if check_bin_cancellation(p_bk, b_bk, diff) {
                    return SubtractionStatus::NeedsRecompute;
                }
                out_bins[off + k] = diff;
            }
        }
    }
    SubtractionStatus::Exact
}

fn subtract_vector_histograms_in_place_scalar(
    parent_in_out_bins: &mut [HistBin],
    parent_in_out_counts: &mut [u32],
    built_bins: &[HistBin],
    built_counts: &[u32],
    nb: usize,
    k_outputs: usize,
) -> SubtractionStatus {
    for b in 0..nb {
        let Some(dc) = parent_in_out_counts[b].checked_sub(built_counts[b]) else {
            return SubtractionStatus::NeedsRecompute;
        };
        parent_in_out_counts[b] = dc;
        let off = b * k_outputs;
        if dc == 0 {
            parent_in_out_bins[off..off + k_outputs].fill(HistBin::zero());
        } else {
            for k in 0..k_outputs {
                let p_bk = parent_in_out_bins[off + k];
                let b_bk = built_bins[off + k];
                let diff = HistBin::subtract(p_bk, b_bk);
                if check_bin_cancellation(p_bk, b_bk, diff) {
                    return SubtractionStatus::NeedsRecompute;
                }
                parent_in_out_bins[off + k] = diff;
            }
        }
    }
    SubtractionStatus::Exact
}

#[inline]
#[allow(clippy::too_many_arguments)]
fn eval_channel_unconstrained_delta(
    l_sum: HistBin,
    r_sum: HistBin,
    parent_gain: f64,
    min_child_weight: f64,
    reg_lambda: f64,
) -> Option<f64> {
    if !l_sum.sum_grad.is_finite()
        || !l_sum.sum_hess.is_finite()
        || !r_sum.sum_grad.is_finite()
        || !r_sum.sum_hess.is_finite()
        || l_sum.sum_hess <= 0.0
        || r_sum.sum_hess <= 0.0
        || l_sum.sum_hess < min_child_weight
        || r_sum.sum_hess < min_child_weight
    {
        return None;
    }
    let dl = l_sum.sum_hess + reg_lambda;
    let dr = r_sum.sum_hess + reg_lambda;
    if dl <= 0.0 || dr <= 0.0 {
        return None;
    }
    if (dl < 1e-150 && !(-l_sum.sum_grad / dl).is_finite())
        || (dr < 1e-150 && !(-r_sum.sum_grad / dr).is_finite())
    {
        return None;
    }
    let lg = (l_sum.sum_grad * l_sum.sum_grad) / dl;
    let rg = (r_sum.sum_grad * r_sum.sum_grad) / dr;
    Some(lg + rg - parent_gain)
}

#[allow(clippy::too_many_arguments)]
fn scan_vector_unconstrained_numerical_split_scalar(
    hist: &[HistBin],
    counts: &[u32],
    nb: usize,
    k_fin: usize,
    has_missing: bool,
    k_outputs: usize,
    parent_sums: &[HistBin],
    parent_gains: &[f64],
    parent_count: u32,
    gain_threshold: f64,
    min_child_samples: u32,
    min_child_weight: f64,
    reg_lambda: f64,
) -> Option<VectorUnconstrainedSplitWinner> {
    let eff_min_samples = min_child_samples.max(1);
    if nb <= 1
        || k_fin == 0
        || k_fin > usize::from(u16::MAX) + 1
        || parent_count < eff_min_samples.saturating_mul(2)
    {
        return None;
    }

    let (miss_offset, miss_cnt) = if has_missing {
        let mb = nb - 1;
        (Some(mb * k_outputs), counts[mb])
    } else {
        (None, 0)
    };
    let total_fin_cnt = parent_count.saturating_sub(miss_cnt);

    let mut best_gain = gain_threshold;
    let mut best: Option<VectorUnconstrainedSplitWinner> = None;

    // Zero-allocation channel-blocked prefix scan supporting arbitrary `k_outputs >= 1`:
    // For `k_outputs <= 32`, single pass on stack `[HistBin; 32]`. For `k_outputs > 32`,
    // evaluate each candidate threshold by streaming channel chunks (still zero heap allocs).
    if k_outputs <= 32 {
        let mut left_sums = [HistBin::zero(); 32];
        let mut fin_l_cnt = 0u32;

        let eval_cand = |best: &mut Option<VectorUnconstrainedSplitWinner>,
                         best_gain: &mut f64,
                         threshold_bin: u16,
                         default_left: bool,
                         left_cnt: u32,
                         right_cnt: u32,
                         left_sums: &[HistBin; 32],
                         add_miss_left: bool,
                         right_start: usize,
                         right_has_miss: bool| {
            if left_cnt < eff_min_samples || right_cnt < eff_min_samples {
                return;
            }
            let mut total_gain = 0.0_f64;
            let mut any_valid = false;
            for k in 0..k_outputs {
                let mut l_sum = left_sums[k];
                if add_miss_left && let Some(mo) = miss_offset {
                    l_sum.add_assign(hist[mo + k]);
                }
                let r_miss = if right_has_miss {
                    miss_offset.map(|mo| hist[mo + k])
                } else {
                    None
                };
                let r_sum = if right_start >= k_fin && right_has_miss {
                    r_miss.unwrap_or_else(HistBin::zero)
                } else {
                    let diff = HistBin::subtract(parent_sums[k], l_sum);
                    if !check_bin_cancellation(parent_sums[k], l_sum, diff) {
                        diff
                    } else {
                        vector_right_sum_exact_suffix(
                            hist,
                            counts,
                            k_outputs,
                            k,
                            right_start,
                            k_fin,
                            r_miss,
                        )
                    }
                };
                if let Some(dg) = eval_channel_unconstrained_delta(
                    l_sum,
                    r_sum,
                    parent_gains[k],
                    min_child_weight,
                    reg_lambda,
                ) {
                    total_gain += dg;
                    any_valid = true;
                }
            }
            if any_valid && total_gain.is_finite() && total_gain > *best_gain {
                *best_gain = total_gain;
                *best = Some(VectorUnconstrainedSplitWinner {
                    gain: total_gain,
                    threshold_bin,
                    default_left,
                    left_count: left_cnt,
                    right_count: right_cnt,
                });
            }
        };

        if miss_cnt == 0 {
            for (t, &c) in counts.iter().enumerate().take(k_fin.saturating_sub(1)) {
                if c == 0 {
                    continue;
                }
                let bin_off = t * k_outputs;
                for k in 0..k_outputs {
                    left_sums[k].add_assign(hist[bin_off + k]);
                }
                fin_l_cnt = fin_l_cnt.saturating_add(c);
                if fin_l_cnt < eff_min_samples {
                    continue;
                }
                let Some(right_cnt) = parent_count.checked_sub(fin_l_cnt) else {
                    break;
                };
                if right_cnt < eff_min_samples {
                    break;
                }
                eval_cand(
                    &mut best,
                    &mut best_gain,
                    t as u16,
                    fin_l_cnt >= right_cnt,
                    fin_l_cnt,
                    right_cnt,
                    &left_sums,
                    false,
                    t + 1,
                    false,
                );
            }
        } else {
            for (t, &c) in counts.iter().enumerate().take(k_fin.saturating_sub(1)) {
                if c == 0 {
                    continue;
                }
                let bin_off = t * k_outputs;
                for k in 0..k_outputs {
                    left_sums[k].add_assign(hist[bin_off + k]);
                }
                fin_l_cnt = fin_l_cnt.saturating_add(c);
                if fin_l_cnt == 0 || fin_l_cnt >= total_fin_cnt {
                    continue;
                }
                let tb = t as u16;
                let left_cnt_dl = fin_l_cnt.saturating_add(miss_cnt);
                if let Some(right_cnt_dl) = parent_count.checked_sub(left_cnt_dl) {
                    eval_cand(
                        &mut best,
                        &mut best_gain,
                        tb,
                        true,
                        left_cnt_dl,
                        right_cnt_dl,
                        &left_sums,
                        true,
                        t + 1,
                        false,
                    );
                }
                if let Some(right_cnt_dr) = parent_count.checked_sub(fin_l_cnt) {
                    eval_cand(
                        &mut best,
                        &mut best_gain,
                        tb,
                        false,
                        fin_l_cnt,
                        right_cnt_dr,
                        &left_sums,
                        false,
                        t + 1,
                        true,
                    );
                }
            }
            if total_fin_cnt > 0 {
                let last_fin = k_fin - 1;
                if counts[last_fin] > 0 {
                    let bin_off = last_fin * k_outputs;
                    for k in 0..k_outputs {
                        left_sums[k].add_assign(hist[bin_off + k]);
                    }
                    fin_l_cnt = fin_l_cnt.saturating_add(counts[last_fin]);
                }
                if fin_l_cnt > 0 {
                    eval_cand(
                        &mut best,
                        &mut best_gain,
                        last_fin as u16,
                        false,
                        fin_l_cnt,
                        miss_cnt,
                        &left_sums,
                        false,
                        k_fin,
                        true,
                    );
                }
            }
        }
        return best;
    }

    // Zero-allocation general `k_outputs > 32` fallback: evaluate per candidate `t` summing
    // prefix `[0..=t]` directly in strict ascending `(k = 0..k_outputs)` order.
    let eval_cand_large_k = |best: &mut Option<VectorUnconstrainedSplitWinner>,
                             best_gain: &mut f64,
                             threshold_bin: u16,
                             default_left: bool,
                             left_cnt: u32,
                             right_cnt: u32,
                             last_left_bin: usize,
                             add_miss_left: bool,
                             right_start: usize,
                             right_has_miss: bool| {
        if left_cnt < eff_min_samples || right_cnt < eff_min_samples {
            return;
        }
        let mut total_gain = 0.0_f64;
        let mut any_valid = false;
        for k in 0..k_outputs {
            let mut l_sum = HistBin::zero();
            for b in 0..=last_left_bin {
                if counts[b] > 0 {
                    l_sum.add_assign(hist[b * k_outputs + k]);
                }
            }
            if add_miss_left && let Some(mo) = miss_offset {
                l_sum.add_assign(hist[mo + k]);
            }
            let r_miss = if right_has_miss {
                miss_offset.map(|mo| hist[mo + k])
            } else {
                None
            };
            let r_sum = if right_start >= k_fin && right_has_miss {
                r_miss.unwrap_or_else(HistBin::zero)
            } else {
                let diff = HistBin::subtract(parent_sums[k], l_sum);
                if !check_bin_cancellation(parent_sums[k], l_sum, diff) {
                    diff
                } else {
                    vector_right_sum_exact_suffix(
                        hist,
                        counts,
                        k_outputs,
                        k,
                        right_start,
                        k_fin,
                        r_miss,
                    )
                }
            };
            if let Some(dg) = eval_channel_unconstrained_delta(
                l_sum,
                r_sum,
                parent_gains[k],
                min_child_weight,
                reg_lambda,
            ) {
                total_gain += dg;
                any_valid = true;
            }
        }
        if any_valid && total_gain.is_finite() && total_gain > *best_gain {
            *best_gain = total_gain;
            *best = Some(VectorUnconstrainedSplitWinner {
                gain: total_gain,
                threshold_bin,
                default_left,
                left_count: left_cnt,
                right_count: right_cnt,
            });
        }
    };

    let mut fin_l_cnt = 0u32;
    if miss_cnt == 0 {
        for (t, &c) in counts.iter().enumerate().take(k_fin.saturating_sub(1)) {
            if c == 0 {
                continue;
            }
            fin_l_cnt = fin_l_cnt.saturating_add(c);
            if fin_l_cnt < eff_min_samples {
                continue;
            }
            let Some(right_cnt) = parent_count.checked_sub(fin_l_cnt) else {
                break;
            };
            if right_cnt < eff_min_samples {
                break;
            }
            eval_cand_large_k(
                &mut best,
                &mut best_gain,
                t as u16,
                fin_l_cnt >= right_cnt,
                fin_l_cnt,
                right_cnt,
                t,
                false,
                t + 1,
                false,
            );
        }
    } else {
        for (t, &c) in counts.iter().enumerate().take(k_fin.saturating_sub(1)) {
            if c == 0 {
                continue;
            }
            fin_l_cnt = fin_l_cnt.saturating_add(c);
            if fin_l_cnt == 0 || fin_l_cnt >= total_fin_cnt {
                continue;
            }
            let tb = t as u16;
            let left_cnt_dl = fin_l_cnt.saturating_add(miss_cnt);
            if let Some(right_cnt_dl) = parent_count.checked_sub(left_cnt_dl) {
                eval_cand_large_k(
                    &mut best,
                    &mut best_gain,
                    tb,
                    true,
                    left_cnt_dl,
                    right_cnt_dl,
                    t,
                    true,
                    t + 1,
                    false,
                );
            }
            if let Some(right_cnt_dr) = parent_count.checked_sub(fin_l_cnt) {
                eval_cand_large_k(
                    &mut best,
                    &mut best_gain,
                    tb,
                    false,
                    fin_l_cnt,
                    right_cnt_dr,
                    t,
                    false,
                    t + 1,
                    true,
                );
            }
        }
        if total_fin_cnt > 0 {
            let last_fin = k_fin - 1;
            if counts[last_fin] > 0 {
                fin_l_cnt = fin_l_cnt.saturating_add(counts[last_fin]);
            }
            if fin_l_cnt > 0 {
                eval_cand_large_k(
                    &mut best,
                    &mut best_gain,
                    last_fin as u16,
                    false,
                    fin_l_cnt,
                    miss_cnt,
                    last_fin,
                    false,
                    k_fin,
                    true,
                );
            }
        }
    }
    best
}

#[allow(clippy::too_many_arguments)]
fn accumulate_oblivious_cell_unconstrained_gains_scalar(
    c_bin: &[HistBin],
    c_cnt: &[u32],
    level_bin_cnt: &[u32],
    k_fin: usize,
    k_outputs: usize,
    cell_count: u32,
    parent_sums: &[HistBin],
    parent_gains: &[f64],
    min_child_samples: u32,
    min_child_weight: f64,
    reg_lambda: f64,
    bin_gains: &mut [f64],
    bin_split_any: &mut [u8],
) {
    let n_cuts = k_fin.saturating_sub(1);
    let eff_min_samples = min_child_samples.max(1);
    if n_cuts == 0 || cell_count < eff_min_samples.saturating_mul(2) {
        return;
    }

    // Process channels in zero-allocation 16-channel tiles in strict ascending `k_base` order,
    // preserving exact `(((bin_gains[t] + dg_0) + dg_1) + ... + dg_{K-1})` associativity!
    let mut k_base = 0usize;
    while k_base < k_outputs {
        let chunk_k = (k_outputs - k_base).min(16);
        let mut nl = 0u32;
        let mut l_sum = [HistBin::zero(); 16];
        let mut prev_dg = [0.0_f64; 16];
        let mut prev_valid = [false; 16];
        let mut prev_any = false;
        let mut have_cached = false;

        for t in 0..n_cuts {
            let cnt = c_cnt[t];
            if cnt > 0 {
                nl = nl.saturating_add(cnt);
                let b_off = t * k_outputs + k_base;
                for j in 0..chunk_k {
                    l_sum[j].add_assign(c_bin[b_off + j]);
                }
                have_cached = false;
                if nl < eff_min_samples {
                    continue;
                }
                let Some(nr) = cell_count.checked_sub(nl) else {
                    break;
                };
                if nr < eff_min_samples {
                    break;
                }
            } else {
                if level_bin_cnt[t] == 0 {
                    continue;
                }
                if nl < eff_min_samples {
                    continue;
                }
                if have_cached {
                    if prev_any {
                        bin_split_any[t] = 1;
                        let mut acc = bin_gains[t];
                        for j in 0..chunk_k {
                            if prev_valid[j] {
                                acc += prev_dg[j];
                            }
                        }
                        bin_gains[t] = acc;
                    }
                    continue;
                }
            }

            let mut any_k = false;
            let mut acc = bin_gains[t];
            for j in 0..chunk_k {
                let k = k_base + j;
                let ls = l_sum[j];
                let ps = parent_sums[k];
                let diff = HistBin::subtract(ps, ls);
                let rs = if !check_bin_cancellation(ps, ls, diff) {
                    diff
                } else {
                    vector_right_sum_exact_suffix(c_bin, c_cnt, k_outputs, k, t + 1, k_fin, None)
                };
                if let Some(dg) = eval_channel_unconstrained_delta(
                    ls,
                    rs,
                    parent_gains[k],
                    min_child_weight,
                    reg_lambda,
                ) {
                    prev_dg[j] = dg;
                    prev_valid[j] = true;
                    any_k = true;
                    acc += dg;
                } else {
                    prev_valid[j] = false;
                }
            }
            prev_any = any_k;
            have_cached = true;
            if any_k {
                bin_split_any[t] = 1;
                bin_gains[t] = acc;
            }
        }
        k_base += chunk_k;
    }
}

#[allow(clippy::too_many_arguments)]
fn accumulate_oblivious_cell_unconstrained_gains_with_missing_scalar(
    c_bin: &[HistBin],
    c_cnt: &[u32],
    level_bin_cnt: &[u32],
    k_fin: usize,
    k_outputs: usize,
    cell_count: u32,
    parent_sums: &[HistBin],
    parent_gains: &[f64],
    min_child_samples: u32,
    min_child_weight: f64,
    reg_lambda: f64,
    bin_gains_dl: &mut [f64],
    bin_split_any_dl: &mut [u8],
    bin_gains_dr: &mut [f64],
    bin_split_any_dr: &mut [u8],
) {
    let eff_min_samples = min_child_samples.max(1);
    if k_fin == 0 || cell_count < eff_min_samples.saturating_mul(2) {
        return;
    }
    let mb = k_fin;
    let c_miss_cnt = c_cnt[mb];
    let Some(c_fin_cnt) = cell_count.checked_sub(c_miss_cnt) else {
        return;
    };
    if c_fin_cnt < eff_min_samples {
        return;
    }
    let n_cuts = k_fin - 1;
    let last_fin = k_fin - 1;

    // Process channels in zero-allocation 16-channel tiles in strict ascending `k_base` order,
    // preserving exact `(((bin_gains_d[t] + dg_0) + dg_1) + ... + dg_{K-1})` associativity.
    let mut k_base = 0usize;
    while k_base < k_outputs {
        let chunk_k = (k_outputs - k_base).min(16);
        let mut fin_nl = 0u32;
        let mut fin_l_sum = [HistBin::zero(); 16];
        let mut miss_bins = [HistBin::zero(); 16];
        let miss_off = mb * k_outputs + k_base;
        miss_bins[..chunk_k].copy_from_slice(&c_bin[miss_off..miss_off + chunk_k]);
        let mut exhausted_right = false;

        if c_miss_cnt == 0 {
            let mut prev_dg = [0.0_f64; 16];
            let mut prev_valid = [false; 16];
            let mut prev_any = false;
            let mut have_cached = false;

            for t in 0..n_cuts {
                let cnt = c_cnt[t];
                if cnt > 0 {
                    fin_nl = fin_nl.saturating_add(cnt);
                    let b_off = t * k_outputs + k_base;
                    for j in 0..chunk_k {
                        fin_l_sum[j].add_assign(c_bin[b_off + j]);
                    }
                    have_cached = false;
                    if fin_nl < eff_min_samples {
                        continue;
                    }
                    let Some(nr) = cell_count.checked_sub(fin_nl) else {
                        exhausted_right = true;
                        break;
                    };
                    if nr < eff_min_samples {
                        exhausted_right = true;
                        break;
                    }
                } else {
                    if level_bin_cnt[t] == 0 || fin_nl < eff_min_samples {
                        continue;
                    }
                    if have_cached {
                        if prev_any {
                            bin_split_any_dl[t] = 1;
                            bin_split_any_dr[t] = 1;
                            let mut acc_dl = bin_gains_dl[t];
                            let mut acc_dr = bin_gains_dr[t];
                            for j in 0..chunk_k {
                                if prev_valid[j] {
                                    acc_dl += prev_dg[j];
                                    acc_dr += prev_dg[j];
                                }
                            }
                            bin_gains_dl[t] = acc_dl;
                            bin_gains_dr[t] = acc_dr;
                        }
                        continue;
                    }
                }

                let mut any_k = false;
                let mut acc_dl = bin_gains_dl[t];
                let mut acc_dr = bin_gains_dr[t];
                for j in 0..chunk_k {
                    let k = k_base + j;
                    let ls = fin_l_sum[j];
                    let ps = parent_sums[k];
                    let diff = HistBin::subtract(ps, ls);
                    let rs = if !check_bin_cancellation(ps, ls, diff) {
                        diff
                    } else {
                        vector_right_sum_exact_suffix(
                            c_bin,
                            c_cnt,
                            k_outputs,
                            k,
                            t + 1,
                            k_fin,
                            None,
                        )
                    };
                    if let Some(dg) = eval_channel_unconstrained_delta(
                        ls,
                        rs,
                        parent_gains[k],
                        min_child_weight,
                        reg_lambda,
                    ) {
                        prev_dg[j] = dg;
                        prev_valid[j] = true;
                        any_k = true;
                        acc_dl += dg;
                        acc_dr += dg;
                    } else {
                        prev_valid[j] = false;
                    }
                }
                prev_any = any_k;
                have_cached = true;
                if any_k {
                    bin_split_any_dl[t] = 1;
                    bin_split_any_dr[t] = 1;
                    bin_gains_dl[t] = acc_dl;
                    bin_gains_dr[t] = acc_dr;
                }
            }
        } else {
            let mut prev_dg_dl = [0.0_f64; 16];
            let mut prev_valid_dl = [false; 16];
            let mut prev_any_dl = false;
            let mut have_cached_dl = false;

            let mut prev_dg_dr = [0.0_f64; 16];
            let mut prev_valid_dr = [false; 16];
            let mut prev_any_dr = false;
            let mut have_cached_dr = false;

            for t in 0..n_cuts {
                let cnt = c_cnt[t];
                if cnt > 0 {
                    fin_nl = fin_nl.saturating_add(cnt);
                    let b_off = t * k_outputs + k_base;
                    for j in 0..chunk_k {
                        fin_l_sum[j].add_assign(c_bin[b_off + j]);
                    }
                    have_cached_dl = false;
                    have_cached_dr = false;
                } else if level_bin_cnt[t] == 0 {
                    continue;
                }

                let Some(nr_dr) = cell_count.checked_sub(fin_nl) else {
                    exhausted_right = true;
                    break;
                };
                if nr_dr < eff_min_samples {
                    exhausted_right = true;
                    break;
                }

                // Direction 1: `default_left = true` (`l_sum = fin_l_sum + miss_bin`).
                let nl_dl = fin_nl.saturating_add(c_miss_cnt);
                if nl_dl >= eff_min_samples
                    && cell_count
                        .checked_sub(nl_dl)
                        .is_some_and(|nr_dl| nr_dl >= eff_min_samples)
                {
                    if have_cached_dl {
                        if prev_any_dl {
                            bin_split_any_dl[t] = 1;
                            let mut acc = bin_gains_dl[t];
                            for j in 0..chunk_k {
                                if prev_valid_dl[j] {
                                    acc += prev_dg_dl[j];
                                }
                            }
                            bin_gains_dl[t] = acc;
                        }
                    } else {
                        let mut any_k = false;
                        let mut acc = bin_gains_dl[t];
                        for j in 0..chunk_k {
                            let k = k_base + j;
                            let mut ls = fin_l_sum[j];
                            ls.add_assign(miss_bins[j]);
                            let ps = parent_sums[k];
                            let diff = HistBin::subtract(ps, ls);
                            let rs = if !check_bin_cancellation(ps, ls, diff) {
                                diff
                            } else {
                                vector_right_sum_exact_suffix(
                                    c_bin,
                                    c_cnt,
                                    k_outputs,
                                    k,
                                    t + 1,
                                    k_fin,
                                    None,
                                )
                            };
                            if let Some(dg) = eval_channel_unconstrained_delta(
                                ls,
                                rs,
                                parent_gains[k],
                                min_child_weight,
                                reg_lambda,
                            ) {
                                prev_dg_dl[j] = dg;
                                prev_valid_dl[j] = true;
                                any_k = true;
                                acc += dg;
                            } else {
                                prev_valid_dl[j] = false;
                            }
                        }
                        prev_any_dl = any_k;
                        have_cached_dl = true;
                        if any_k {
                            bin_split_any_dl[t] = 1;
                            bin_gains_dl[t] = acc;
                        }
                    }
                }

                // Direction 2: `default_left = false` (`l_sum = fin_l_sum`, missing goes Right).
                if fin_nl >= eff_min_samples {
                    if have_cached_dr {
                        if prev_any_dr {
                            bin_split_any_dr[t] = 1;
                            let mut acc = bin_gains_dr[t];
                            for j in 0..chunk_k {
                                if prev_valid_dr[j] {
                                    acc += prev_dg_dr[j];
                                }
                            }
                            bin_gains_dr[t] = acc;
                        }
                    } else {
                        let mut any_k = false;
                        let mut acc = bin_gains_dr[t];
                        for j in 0..chunk_k {
                            let k = k_base + j;
                            let ls = fin_l_sum[j];
                            let ps = parent_sums[k];
                            let diff = HistBin::subtract(ps, ls);
                            let rs = if !check_bin_cancellation(ps, ls, diff) {
                                diff
                            } else {
                                vector_right_sum_exact_suffix(
                                    c_bin,
                                    c_cnt,
                                    k_outputs,
                                    k,
                                    t + 1,
                                    k_fin,
                                    Some(miss_bins[j]),
                                )
                            };
                            if let Some(dg) = eval_channel_unconstrained_delta(
                                ls,
                                rs,
                                parent_gains[k],
                                min_child_weight,
                                reg_lambda,
                            ) {
                                prev_dg_dr[j] = dg;
                                prev_valid_dr[j] = true;
                                any_k = true;
                                acc += dg;
                            } else {
                                prev_valid_dr[j] = false;
                            }
                        }
                        prev_any_dr = any_k;
                        have_cached_dr = true;
                        if any_k {
                            bin_split_any_dr[t] = 1;
                            bin_gains_dr[t] = acc;
                        }
                    }
                }
            }
        }

        // Boundary `{all finite} vs {NaN}` cut at `last_fin = k_fin - 1`, `default_left = false`.
        if !exhausted_right {
            let cnt = c_cnt[last_fin];
            if cnt > 0 {
                fin_nl = fin_nl.saturating_add(cnt);
                let b_off = last_fin * k_outputs + k_base;
                for j in 0..chunk_k {
                    fin_l_sum[j].add_assign(c_bin[b_off + j]);
                }
            }
            if fin_nl >= eff_min_samples
                && cell_count
                    .checked_sub(fin_nl)
                    .is_some_and(|nr| nr >= eff_min_samples)
            {
                let mut any_k = false;
                let mut acc = bin_gains_dr[last_fin];
                for j in 0..chunk_k {
                    let k = k_base + j;
                    if let Some(dg) = eval_channel_unconstrained_delta(
                        fin_l_sum[j],
                        miss_bins[j],
                        parent_gains[k],
                        min_child_weight,
                        reg_lambda,
                    ) {
                        any_k = true;
                        acc += dg;
                    }
                }
                if any_k {
                    bin_split_any_dr[last_fin] = 1;
                    bin_gains_dr[last_fin] = acc;
                }
            }
        }

        k_base += chunk_k;
    }
}

// ============================================================================
// x86_64 AVX2 Kernels (Zero-FMA Exact 0-ULP, Strict Provenance)
// ============================================================================

#[cfg(target_arch = "x86_64")]
mod simd_avx2 {
    use core::arch::x86_64::{
        __m128d, __m128i, __m256d, __m256i, _CMP_GE_OQ, _CMP_GT_OQ, _CMP_LE_OQ, _CMP_LT_OQ,
        _mm_add_pd, _mm_castsi128_ps, _mm_cvtps_pd, _mm_load_pd, _mm_loadl_epi64, _mm_loadu_ps,
        _mm_loadu_si128, _mm_setzero_pd, _mm_store_pd, _mm_storel_epi64, _mm_storeu_si128,
        _mm_sub_pd, _mm256_add_epi32, _mm256_add_pd, _mm256_and_pd, _mm256_andnot_pd,
        _mm256_castpd_si256, _mm256_castsi256_pd, _mm256_cmp_pd, _mm256_cvtps_pd, _mm256_div_pd,
        _mm256_loadu_pd, _mm256_loadu_si256, _mm256_max_pd, _mm256_movemask_pd, _mm256_mul_pd,
        _mm256_or_pd, _mm256_permute2f128_pd, _mm256_set1_pd, _mm256_setzero_pd, _mm256_storeu_pd,
        _mm256_storeu_si256, _mm256_sub_pd, _mm256_unpackhi_pd, _mm256_unpacklo_pd,
    };
    use core::ops::Range;

    use super::{
        CANCELLATION_MG_SQ_LIMIT, CANCELLATION_R2_SAFE, CANCELLATION_RATIO_LIMIT,
        VectorUnconstrainedSplitWinner, check_bin_cancellation_exact, count_overflow_error,
        invalid_bin_error, oob_row_error, unpack_u4_nibble, vector_right_sum_exact_suffix,
    };
    use crate::dataset::{
        BundledColumn, FeatureColumn, FeatureColumnMeta, INACTIVE_BUNDLE_BIN_SLOT,
    };
    use crate::error::{ArborError, Result};
    use crate::kernels::histogram::SubtractionStatus;
    use crate::parallel::CacheLineAligned;
    use crate::types::{GradHess, GradHessF64, HistBin};

    // ---- Single-Op Strict-Provenance Load/Store Helpers ----

    #[inline]
    #[target_feature(enable = "avx2")]
    #[allow(unsafe_code)]
    fn load_hist_1(bin: &HistBin) -> __m128d {
        let ptr = core::ptr::from_ref(bin).cast::<f64>();
        // SAFETY: `bin` is a live 16-byte aligned shared reference to `HistBin` (`#[repr(C, align(16))]`,
        // 2 initialized `f64` fields = 16B with exact provenance).
        unsafe { _mm_load_pd(ptr) }
    }

    #[inline]
    #[target_feature(enable = "avx2")]
    #[allow(unsafe_code)]
    fn store_hist_1(bin: &mut HistBin, v: __m128d) {
        let ptr = core::ptr::from_mut(bin).cast::<f64>();
        // SAFETY: `bin` is a live 16-byte aligned exclusive reference to `HistBin` (16B writable provenance).
        unsafe { _mm_store_pd(ptr, v) };
    }

    #[inline]
    #[target_feature(enable = "avx2")]
    #[allow(unsafe_code)]
    fn load_hist_2(slice: &[HistBin], off: usize) -> __m256d {
        let sub = &slice[off..off + 2];
        let ptr = sub.as_ptr().cast::<f64>();
        // SAFETY: `sub` is a live shared slice of 2 `HistBin`s (4 initialized `f64`s = 32B provenance);
        // `_mm256_loadu_pd` requires no alignment beyond 1 byte.
        unsafe { _mm256_loadu_pd(ptr) }
    }

    #[inline]
    #[target_feature(enable = "avx2")]
    #[allow(unsafe_code)]
    fn store_hist_2(slice: &mut [HistBin], off: usize, v: __m256d) {
        let sub = &mut slice[off..off + 2];
        let ptr = sub.as_mut_ptr().cast::<f64>();
        // SAFETY: `sub` is a live exclusive slice of 2 `HistBin`s (32B writable provenance);
        // `_mm256_storeu_pd` requires no alignment beyond 1 byte.
        unsafe { _mm256_storeu_pd(ptr, v) };
    }

    #[inline]
    #[target_feature(enable = "avx2")]
    #[allow(unsafe_code)]
    fn load_gh_f32_1_widen(gh: &GradHess) -> __m128d {
        let ptr = core::ptr::from_ref(gh).cast::<__m128i>();
        // SAFETY: `gh` is a live shared reference to `GradHess` (2 initialized `f32`s = 8B provenance);
        // `_mm_loadl_epi64` reads strictly 8 bytes with no alignment requirement.
        let raw = unsafe { _mm_loadl_epi64(ptr) };
        _mm_cvtps_pd(_mm_castsi128_ps(raw))
    }

    #[inline]
    #[target_feature(enable = "avx2")]
    #[allow(unsafe_code)]
    fn load_gh_f32_2_widen(slice: &[GradHess], off: usize) -> __m256d {
        let sub = &slice[off..off + 2];
        let ptr = sub.as_ptr().cast::<f32>();
        // SAFETY: `sub` is a live shared slice of 2 `GradHess` elements (4 initialized `f32`s = 16B
        // provenance); `_mm_loadu_ps` reads strictly 16 bytes with no alignment requirement.
        let v_ps = unsafe { _mm_loadu_ps(ptr) };
        _mm256_cvtps_pd(v_ps)
    }

    #[inline]
    #[target_feature(enable = "avx2")]
    #[allow(unsafe_code)]
    fn load_gh_f64_1(gh: &GradHessF64) -> __m128d {
        let ptr = core::ptr::from_ref(gh).cast::<f64>();
        // SAFETY: `gh` is a live 16-byte aligned shared reference to `GradHessF64` (16B provenance).
        unsafe { _mm_load_pd(ptr) }
    }

    #[inline]
    #[target_feature(enable = "avx2")]
    #[allow(unsafe_code)]
    fn load_gh_f64_2(slice: &[GradHessF64], off: usize) -> __m256d {
        let sub = &slice[off..off + 2];
        let ptr = sub.as_ptr().cast::<f64>();
        // SAFETY: `sub` is a live shared slice of 2 `GradHessF64`s (32B provenance);
        // `_mm256_loadu_pd` requires no alignment beyond 1 byte.
        unsafe { _mm256_loadu_pd(ptr) }
    }

    #[inline]
    #[target_feature(enable = "avx2")]
    #[allow(unsafe_code)]
    fn load_gh_f32_bytes8(gh: &GradHess) -> __m128i {
        let ptr = core::ptr::from_ref(gh).cast::<__m128i>();
        // SAFETY: `gh` is a live shared reference to `GradHess` (8B provenance); `_mm_loadl_epi64`
        // reads strictly 8 bytes.
        unsafe { _mm_loadl_epi64(ptr) }
    }

    #[inline]
    #[target_feature(enable = "avx2")]
    #[allow(unsafe_code)]
    fn store_gh_f32_bytes8(gh: &mut GradHess, v: __m128i) {
        let ptr = core::ptr::from_mut(gh).cast::<__m128i>();
        // SAFETY: `gh` is a live exclusive reference to `GradHess` (8B writable provenance);
        // `_mm_storel_epi64` writes strictly 8 bytes.
        unsafe { _mm_storel_epi64(ptr, v) };
    }

    #[inline]
    #[target_feature(enable = "avx2")]
    #[allow(unsafe_code)]
    fn load_gh_f32_bytes16(slice: &[GradHess], off: usize) -> __m128i {
        let sub = &slice[off..off + 2];
        let ptr = sub.as_ptr().cast::<__m128i>();
        // SAFETY: `sub` spans 2 initialized `GradHess` elements (16B provenance); `_mm_loadu_si128`
        // reads strictly 16 bytes.
        unsafe { _mm_loadu_si128(ptr) }
    }

    #[inline]
    #[target_feature(enable = "avx2")]
    #[allow(unsafe_code)]
    fn store_gh_f32_bytes16(slice: &mut [GradHess], off: usize, v: __m128i) {
        let sub = &mut slice[off..off + 2];
        let ptr = sub.as_mut_ptr().cast::<__m128i>();
        // SAFETY: `sub` spans 2 writable `GradHess` elements (16B provenance); `_mm_storeu_si128`
        // writes strictly 16 bytes.
        unsafe { _mm_storeu_si128(ptr, v) };
    }

    #[inline]
    #[target_feature(enable = "avx2")]
    #[allow(unsafe_code)]
    fn load_gh_f32_bytes32(slice: &[GradHess], off: usize) -> __m256i {
        let sub = &slice[off..off + 4];
        let ptr = sub.as_ptr().cast::<__m256i>();
        // SAFETY: `sub` spans 4 initialized `GradHess` elements (32B provenance); `_mm256_loadu_si256`
        // reads strictly 32 bytes.
        unsafe { _mm256_loadu_si256(ptr) }
    }

    #[inline]
    #[target_feature(enable = "avx2")]
    #[allow(unsafe_code)]
    fn store_gh_f32_bytes32(slice: &mut [GradHess], off: usize, v: __m256i) {
        let sub = &mut slice[off..off + 4];
        let ptr = sub.as_mut_ptr().cast::<__m256i>();
        // SAFETY: `sub` spans 4 writable `GradHess` elements (32B provenance); `_mm256_storeu_si256`
        // writes strictly 32 bytes.
        unsafe { _mm256_storeu_si256(ptr, v) };
    }

    #[inline]
    #[target_feature(enable = "avx2")]
    #[allow(unsafe_code)]
    fn store_gh_f64_1(gh: &mut GradHessF64, v: __m128d) {
        let ptr = core::ptr::from_mut(gh).cast::<f64>();
        // SAFETY: `gh` is a live 16-byte aligned exclusive reference to `GradHessF64` (16B provenance).
        unsafe { _mm_store_pd(ptr, v) };
    }

    #[inline]
    #[target_feature(enable = "avx2")]
    #[allow(unsafe_code)]
    fn store_gh_f64_2(slice: &mut [GradHessF64], off: usize, v: __m256d) {
        let sub = &mut slice[off..off + 2];
        let ptr = sub.as_mut_ptr().cast::<f64>();
        // SAFETY: `sub` spans 2 writable `GradHessF64` elements (32B provenance); `_mm256_storeu_pd`
        // writes strictly 32 bytes.
        unsafe { _mm256_storeu_pd(ptr, v) };
    }

    #[inline]
    #[target_feature(enable = "avx2")]
    #[allow(unsafe_code)]
    fn load_u32x8(chunk: &[u32; 8]) -> __m256i {
        let ptr = core::ptr::from_ref(chunk).cast::<__m256i>();
        // SAFETY: `chunk` is a live shared reference to `[u32; 8]` (32B provenance).
        unsafe { _mm256_loadu_si256(ptr) }
    }

    #[inline]
    #[target_feature(enable = "avx2")]
    #[allow(unsafe_code)]
    fn store_u32x8(chunk: &mut [u32; 8], v: __m256i) {
        let ptr = core::ptr::from_mut(chunk).cast::<__m256i>();
        // SAFETY: `chunk` is a live exclusive reference to `[u32; 8]` (32B writable provenance).
        unsafe { _mm256_storeu_si256(ptr, v) };
    }

    #[inline]
    #[target_feature(enable = "avx2")]
    #[allow(unsafe_code)]
    fn store_f64x4(dst: &mut [f64; 4], v: __m256d) {
        let ptr = dst.as_mut_ptr();
        // SAFETY: `dst` is a live mutable array of 4 `f64`s (32B writable provenance).
        unsafe { _mm256_storeu_pd(ptr, v) };
    }

    #[inline]
    #[target_feature(enable = "avx2")]
    #[allow(unsafe_code)]
    fn load_f64x4(src: &[f64; 4]) -> __m256d {
        let ptr = src.as_ptr();
        // SAFETY: `src` is a live shared array of 4 `f64`s (32B provenance).
        unsafe { _mm256_loadu_pd(ptr) }
    }

    /// De-interleaves two `HistBin` pairs `[g0, h0, g1, h1]` and `[g2, h2, g3, h3]` into
    /// SoA `(grads = [g0, g1, g2, g3], hesses = [h0, h1, h2, h3])` using 4 AVX2 shuffles.
    #[inline]
    #[target_feature(enable = "avx2")]
    fn deinterleave_4_hist(lo: __m256d, hi: __m256d) -> (__m256d, __m256d) {
        let t0 = _mm256_permute2f128_pd::<0x20>(lo, hi);
        let t1 = _mm256_permute2f128_pd::<0x31>(lo, hi);
        (_mm256_unpacklo_pd(t0, t1), _mm256_unpackhi_pd(t0, t1))
    }

    // ---- Pack & Gather ----

    #[target_feature(enable = "avx2")]
    pub(super) fn pack_f32(
        class_major: &[GradHess],
        n_rows: usize,
        k_outputs: usize,
        out_row_gh: &mut [GradHess],
    ) {
        if k_outputs == 1 {
            out_row_gh.copy_from_slice(class_major);
            return;
        }
        match k_outputs {
            2 => {
                let c0 = &class_major[..n_rows];
                let c1 = &class_major[n_rows..2 * n_rows];
                let mut i = 0usize;
                while i + 4 <= n_rows {
                    let a = _mm256_castsi256_pd(load_gh_f32_bytes32(c0, i));
                    let b = _mm256_castsi256_pd(load_gh_f32_bytes32(c1, i));
                    let lo = _mm256_unpacklo_pd(a, b); // [a0, b0 | a2, b2]
                    let hi = _mm256_unpackhi_pd(a, b); // [a1, b1 | a3, b3]
                    let r01 = _mm256_permute2f128_pd::<0x20>(lo, hi); // [a0, b0, a1, b1]
                    let r23 = _mm256_permute2f128_pd::<0x31>(lo, hi); // [a2, b2, a3, b3]
                    store_gh_f32_bytes32(out_row_gh, i * 2, _mm256_castpd_si256(r01));
                    store_gh_f32_bytes32(out_row_gh, i * 2 + 4, _mm256_castpd_si256(r23));
                    i += 4;
                }
                while i < n_rows {
                    out_row_gh[i * 2] = c0[i];
                    out_row_gh[i * 2 + 1] = c1[i];
                    i += 1;
                }
            }
            4 => {
                let c0 = &class_major[..n_rows];
                let c1 = &class_major[n_rows..2 * n_rows];
                let c2 = &class_major[2 * n_rows..3 * n_rows];
                let c3 = &class_major[3 * n_rows..4 * n_rows];
                let mut i = 0usize;
                while i + 4 <= n_rows {
                    let r0 = _mm256_castsi256_pd(load_gh_f32_bytes32(c0, i));
                    let r1 = _mm256_castsi256_pd(load_gh_f32_bytes32(c1, i));
                    let r2 = _mm256_castsi256_pd(load_gh_f32_bytes32(c2, i));
                    let r3 = _mm256_castsi256_pd(load_gh_f32_bytes32(c3, i));
                    let t0 = _mm256_unpacklo_pd(r0, r1);
                    let t1 = _mm256_unpackhi_pd(r0, r1);
                    let t2 = _mm256_unpacklo_pd(r2, r3);
                    let t3 = _mm256_unpackhi_pd(r2, r3);
                    let o0 = _mm256_permute2f128_pd::<0x20>(t0, t2);
                    let o1 = _mm256_permute2f128_pd::<0x20>(t1, t3);
                    let o2 = _mm256_permute2f128_pd::<0x31>(t0, t2);
                    let o3 = _mm256_permute2f128_pd::<0x31>(t1, t3);
                    store_gh_f32_bytes32(out_row_gh, i * 4, _mm256_castpd_si256(o0));
                    store_gh_f32_bytes32(out_row_gh, i * 4 + 4, _mm256_castpd_si256(o1));
                    store_gh_f32_bytes32(out_row_gh, i * 4 + 8, _mm256_castpd_si256(o2));
                    store_gh_f32_bytes32(out_row_gh, i * 4 + 12, _mm256_castpd_si256(o3));
                    i += 4;
                }
                while i < n_rows {
                    let b = i * 4;
                    out_row_gh[b] = c0[i];
                    out_row_gh[b + 1] = c1[i];
                    out_row_gh[b + 2] = c2[i];
                    out_row_gh[b + 3] = c3[i];
                    i += 1;
                }
            }
            _ => super::pack_vector_grads_interleaved_scalar(
                class_major,
                n_rows,
                k_outputs,
                out_row_gh,
            ),
        }
    }

    #[target_feature(enable = "avx2")]
    pub(super) fn gather_f32(
        row_gh: &[GradHess],
        indices: &[u32],
        k_outputs: usize,
        out_ordered: &mut [GradHess],
    ) {
        match k_outputs {
            1 => {
                for (pos, &r) in indices.iter().enumerate() {
                    out_ordered[pos] = row_gh[r as usize];
                }
            }
            2 => {
                for (pos, &r) in indices.iter().enumerate() {
                    let v = load_gh_f32_bytes16(row_gh, (r as usize) * 2);
                    store_gh_f32_bytes16(out_ordered, pos * 2, v);
                }
            }
            3 => {
                for (pos, &r) in indices.iter().enumerate() {
                    let s = (r as usize) * 3;
                    let d = pos * 3;
                    let v01 = load_gh_f32_bytes16(row_gh, s);
                    let v2 = load_gh_f32_bytes8(&row_gh[s + 2]);
                    store_gh_f32_bytes16(out_ordered, d, v01);
                    store_gh_f32_bytes8(&mut out_ordered[d + 2], v2);
                }
            }
            4 => {
                for (pos, &r) in indices.iter().enumerate() {
                    let v = load_gh_f32_bytes32(row_gh, (r as usize) * 4);
                    store_gh_f32_bytes32(out_ordered, pos * 4, v);
                }
            }
            7 => {
                for (pos, &r) in indices.iter().enumerate() {
                    let s = (r as usize) * 7;
                    let d = pos * 7;
                    let v01 = load_gh_f32_bytes16(row_gh, s);
                    let v23 = load_gh_f32_bytes16(row_gh, s + 2);
                    let v45 = load_gh_f32_bytes16(row_gh, s + 4);
                    let v6 = load_gh_f32_bytes8(&row_gh[s + 6]);
                    store_gh_f32_bytes16(out_ordered, d, v01);
                    store_gh_f32_bytes16(out_ordered, d + 2, v23);
                    store_gh_f32_bytes16(out_ordered, d + 4, v45);
                    store_gh_f32_bytes8(&mut out_ordered[d + 6], v6);
                }
            }
            _ => super::gather_vector_grads_indexed_scalar(row_gh, indices, k_outputs, out_ordered),
        }
    }

    #[target_feature(enable = "avx2")]
    pub(super) fn gather_f64(
        row_gh: &[GradHessF64],
        indices: &[u32],
        k_outputs: usize,
        out_ordered: &mut [GradHessF64],
    ) {
        match k_outputs {
            2 => {
                for (pos, &r) in indices.iter().enumerate() {
                    let v = load_gh_f64_2(row_gh, (r as usize) * 2);
                    store_gh_f64_2(out_ordered, pos * 2, v);
                }
            }
            3 => {
                for (pos, &r) in indices.iter().enumerate() {
                    let s = (r as usize) * 3;
                    let d = pos * 3;
                    let v01 = load_gh_f64_2(row_gh, s);
                    let v2 = load_gh_f64_1(&row_gh[s + 2]);
                    store_gh_f64_2(out_ordered, d, v01);
                    store_gh_f64_1(&mut out_ordered[d + 2], v2);
                }
            }
            4 => {
                for (pos, &r) in indices.iter().enumerate() {
                    let s = (r as usize) * 4;
                    let d = pos * 4;
                    let v01 = load_gh_f64_2(row_gh, s);
                    let v23 = load_gh_f64_2(row_gh, s + 2);
                    store_gh_f64_2(out_ordered, d, v01);
                    store_gh_f64_2(out_ordered, d + 2, v23);
                }
            }
            7 => {
                for (pos, &r) in indices.iter().enumerate() {
                    let s = (r as usize) * 7;
                    let d = pos * 7;
                    let v01 = load_gh_f64_2(row_gh, s);
                    let v23 = load_gh_f64_2(row_gh, s + 2);
                    let v45 = load_gh_f64_2(row_gh, s + 4);
                    let v6 = load_gh_f64_1(&row_gh[s + 6]);
                    store_gh_f64_2(out_ordered, d, v01);
                    store_gh_f64_2(out_ordered, d + 2, v23);
                    store_gh_f64_2(out_ordered, d + 4, v45);
                    store_gh_f64_1(&mut out_ordered[d + 6], v6);
                }
            }
            _ => super::gather_vector_grads_indexed_scalar(row_gh, indices, k_outputs, out_ordered),
        }
    }

    // ---- Fixed-Block Vector Gradient Summation ----

    #[target_feature(enable = "avx2")]
    pub(super) fn sum_contiguous_f32(
        ordered_gh: &[GradHess],
        len: usize,
        k_outputs: usize,
        block_size: usize,
        out_sums: &mut [HistBin],
    ) {
        out_sums[..k_outputs].fill(HistBin::zero());
        if len == 0 {
            return;
        }
        let bs = block_size.max(32);
        let num_blocks = len.div_ceil(bs);
        for b in 0..num_blocks {
            let s = b * bs;
            let e = (s + bs).min(len);
            match k_outputs {
                1 => {
                    let mut a0 = _mm_setzero_pd();
                    for gh in &ordered_gh[s..e] {
                        a0 = _mm_add_pd(a0, load_gh_f32_1_widen(gh));
                    }
                    let cur = load_hist_1(&out_sums[0]);
                    store_hist_1(&mut out_sums[0], _mm_add_pd(cur, a0));
                }
                2 => {
                    let mut a0 = _mm256_setzero_pd();
                    for pos in s..e {
                        a0 = _mm256_add_pd(a0, load_gh_f32_2_widen(ordered_gh, pos * 2));
                    }
                    let cur = load_hist_2(out_sums, 0);
                    store_hist_2(out_sums, 0, _mm256_add_pd(cur, a0));
                }
                3 => {
                    let mut a01 = _mm256_setzero_pd();
                    let mut a2 = _mm_setzero_pd();
                    for pos in s..e {
                        let off = pos * 3;
                        a01 = _mm256_add_pd(a01, load_gh_f32_2_widen(ordered_gh, off));
                        a2 = _mm_add_pd(a2, load_gh_f32_1_widen(&ordered_gh[off + 2]));
                    }
                    let c01 = load_hist_2(out_sums, 0);
                    let c2 = load_hist_1(&out_sums[2]);
                    store_hist_2(out_sums, 0, _mm256_add_pd(c01, a01));
                    store_hist_1(&mut out_sums[2], _mm_add_pd(c2, a2));
                }
                4 => {
                    let mut a01 = _mm256_setzero_pd();
                    let mut a23 = _mm256_setzero_pd();
                    for pos in s..e {
                        let off = pos * 4;
                        a01 = _mm256_add_pd(a01, load_gh_f32_2_widen(ordered_gh, off));
                        a23 = _mm256_add_pd(a23, load_gh_f32_2_widen(ordered_gh, off + 2));
                    }
                    let c01 = load_hist_2(out_sums, 0);
                    let c23 = load_hist_2(out_sums, 2);
                    store_hist_2(out_sums, 0, _mm256_add_pd(c01, a01));
                    store_hist_2(out_sums, 2, _mm256_add_pd(c23, a23));
                }
                7 => {
                    let mut a01 = _mm256_setzero_pd();
                    let mut a23 = _mm256_setzero_pd();
                    let mut a45 = _mm256_setzero_pd();
                    let mut a6 = _mm_setzero_pd();
                    for pos in s..e {
                        let off = pos * 7;
                        a01 = _mm256_add_pd(a01, load_gh_f32_2_widen(ordered_gh, off));
                        a23 = _mm256_add_pd(a23, load_gh_f32_2_widen(ordered_gh, off + 2));
                        a45 = _mm256_add_pd(a45, load_gh_f32_2_widen(ordered_gh, off + 4));
                        a6 = _mm_add_pd(a6, load_gh_f32_1_widen(&ordered_gh[off + 6]));
                    }
                    let c01 = load_hist_2(out_sums, 0);
                    let c23 = load_hist_2(out_sums, 2);
                    let c45 = load_hist_2(out_sums, 4);
                    let c6 = load_hist_1(&out_sums[6]);
                    store_hist_2(out_sums, 0, _mm256_add_pd(c01, a01));
                    store_hist_2(out_sums, 2, _mm256_add_pd(c23, a23));
                    store_hist_2(out_sums, 4, _mm256_add_pd(c45, a45));
                    store_hist_1(&mut out_sums[6], _mm_add_pd(c6, a6));
                }
                _ => {
                    let mut k = 0usize;
                    while k + 2 <= k_outputs {
                        let mut acc = _mm256_setzero_pd();
                        for pos in s..e {
                            acc = _mm256_add_pd(
                                acc,
                                load_gh_f32_2_widen(ordered_gh, pos * k_outputs + k),
                            );
                        }
                        let cur = load_hist_2(out_sums, k);
                        store_hist_2(out_sums, k, _mm256_add_pd(cur, acc));
                        k += 2;
                    }
                    if k < k_outputs {
                        let mut acc = _mm_setzero_pd();
                        for pos in s..e {
                            acc = _mm_add_pd(
                                acc,
                                load_gh_f32_1_widen(&ordered_gh[pos * k_outputs + k]),
                            );
                        }
                        let cur = load_hist_1(&out_sums[k]);
                        store_hist_1(&mut out_sums[k], _mm_add_pd(cur, acc));
                    }
                }
            }
        }
    }

    #[target_feature(enable = "avx2")]
    pub(super) fn sum_contiguous_f64(
        ordered_gh: &[GradHessF64],
        len: usize,
        k_outputs: usize,
        block_size: usize,
        out_sums: &mut [HistBin],
    ) {
        out_sums[..k_outputs].fill(HistBin::zero());
        if len == 0 {
            return;
        }
        let bs = block_size.max(32);
        let num_blocks = len.div_ceil(bs);
        for b in 0..num_blocks {
            let s = b * bs;
            let e = (s + bs).min(len);
            let mut k = 0usize;
            while k + 2 <= k_outputs {
                let mut acc = _mm256_setzero_pd();
                for pos in s..e {
                    acc = _mm256_add_pd(acc, load_gh_f64_2(ordered_gh, pos * k_outputs + k));
                }
                let cur = load_hist_2(out_sums, k);
                store_hist_2(out_sums, k, _mm256_add_pd(cur, acc));
                k += 2;
            }
            if k < k_outputs {
                let mut acc = _mm_setzero_pd();
                for pos in s..e {
                    acc = _mm_add_pd(acc, load_gh_f64_1(&ordered_gh[pos * k_outputs + k]));
                }
                let cur = load_hist_1(&out_sums[k]);
                store_hist_1(&mut out_sums[k], _mm_add_pd(cur, acc));
            }
        }
    }

    #[target_feature(enable = "avx2")]
    pub(super) fn sum_indexed_f32(
        row_gh: &[GradHess],
        indices: &[u32],
        k_outputs: usize,
        block_size: usize,
        out_sums: &mut [HistBin],
    ) {
        let len = indices.len();
        out_sums[..k_outputs].fill(HistBin::zero());
        if len == 0 {
            return;
        }
        let bs = block_size.max(32);
        let num_blocks = len.div_ceil(bs);
        for b in 0..num_blocks {
            let s = b * bs;
            let e = (s + bs).min(len);
            match k_outputs {
                1 => {
                    let mut a0 = _mm_setzero_pd();
                    for &r in &indices[s..e] {
                        a0 = _mm_add_pd(a0, load_gh_f32_1_widen(&row_gh[r as usize]));
                    }
                    let cur = load_hist_1(&out_sums[0]);
                    store_hist_1(&mut out_sums[0], _mm_add_pd(cur, a0));
                }
                2 => {
                    let mut a0 = _mm256_setzero_pd();
                    for &r in &indices[s..e] {
                        a0 = _mm256_add_pd(a0, load_gh_f32_2_widen(row_gh, (r as usize) * 2));
                    }
                    let cur = load_hist_2(out_sums, 0);
                    store_hist_2(out_sums, 0, _mm256_add_pd(cur, a0));
                }
                3 => {
                    let mut a01 = _mm256_setzero_pd();
                    let mut a2 = _mm_setzero_pd();
                    for &r in &indices[s..e] {
                        let off = (r as usize) * 3;
                        a01 = _mm256_add_pd(a01, load_gh_f32_2_widen(row_gh, off));
                        a2 = _mm_add_pd(a2, load_gh_f32_1_widen(&row_gh[off + 2]));
                    }
                    let c01 = load_hist_2(out_sums, 0);
                    let c2 = load_hist_1(&out_sums[2]);
                    store_hist_2(out_sums, 0, _mm256_add_pd(c01, a01));
                    store_hist_1(&mut out_sums[2], _mm_add_pd(c2, a2));
                }
                4 => {
                    let mut a01 = _mm256_setzero_pd();
                    let mut a23 = _mm256_setzero_pd();
                    for &r in &indices[s..e] {
                        let off = (r as usize) * 4;
                        a01 = _mm256_add_pd(a01, load_gh_f32_2_widen(row_gh, off));
                        a23 = _mm256_add_pd(a23, load_gh_f32_2_widen(row_gh, off + 2));
                    }
                    let c01 = load_hist_2(out_sums, 0);
                    let c23 = load_hist_2(out_sums, 2);
                    store_hist_2(out_sums, 0, _mm256_add_pd(c01, a01));
                    store_hist_2(out_sums, 2, _mm256_add_pd(c23, a23));
                }
                7 => {
                    let mut a01 = _mm256_setzero_pd();
                    let mut a23 = _mm256_setzero_pd();
                    let mut a45 = _mm256_setzero_pd();
                    let mut a6 = _mm_setzero_pd();
                    for &r in &indices[s..e] {
                        let off = (r as usize) * 7;
                        a01 = _mm256_add_pd(a01, load_gh_f32_2_widen(row_gh, off));
                        a23 = _mm256_add_pd(a23, load_gh_f32_2_widen(row_gh, off + 2));
                        a45 = _mm256_add_pd(a45, load_gh_f32_2_widen(row_gh, off + 4));
                        a6 = _mm_add_pd(a6, load_gh_f32_1_widen(&row_gh[off + 6]));
                    }
                    let c01 = load_hist_2(out_sums, 0);
                    let c23 = load_hist_2(out_sums, 2);
                    let c45 = load_hist_2(out_sums, 4);
                    let c6 = load_hist_1(&out_sums[6]);
                    store_hist_2(out_sums, 0, _mm256_add_pd(c01, a01));
                    store_hist_2(out_sums, 2, _mm256_add_pd(c23, a23));
                    store_hist_2(out_sums, 4, _mm256_add_pd(c45, a45));
                    store_hist_1(&mut out_sums[6], _mm_add_pd(c6, a6));
                }
                _ => {
                    let mut k = 0usize;
                    while k + 2 <= k_outputs {
                        let mut acc = _mm256_setzero_pd();
                        for &r in &indices[s..e] {
                            acc = _mm256_add_pd(
                                acc,
                                load_gh_f32_2_widen(row_gh, (r as usize) * k_outputs + k),
                            );
                        }
                        let cur = load_hist_2(out_sums, k);
                        store_hist_2(out_sums, k, _mm256_add_pd(cur, acc));
                        k += 2;
                    }
                    if k < k_outputs {
                        let mut acc = _mm_setzero_pd();
                        for &r in &indices[s..e] {
                            acc = _mm_add_pd(
                                acc,
                                load_gh_f32_1_widen(&row_gh[(r as usize) * k_outputs + k]),
                            );
                        }
                        let cur = load_hist_1(&out_sums[k]);
                        store_hist_1(&mut out_sums[k], _mm_add_pd(cur, acc));
                    }
                }
            }
        }
    }

    #[target_feature(enable = "avx2")]
    pub(super) fn sum_indexed_f64(
        row_gh: &[GradHessF64],
        indices: &[u32],
        k_outputs: usize,
        block_size: usize,
        out_sums: &mut [HistBin],
    ) {
        let len = indices.len();
        out_sums[..k_outputs].fill(HistBin::zero());
        if len == 0 {
            return;
        }
        let bs = block_size.max(32);
        let num_blocks = len.div_ceil(bs);
        for b in 0..num_blocks {
            let s = b * bs;
            let e = (s + bs).min(len);
            let mut k = 0usize;
            while k + 2 <= k_outputs {
                let mut acc = _mm256_setzero_pd();
                for &r in &indices[s..e] {
                    acc = _mm256_add_pd(acc, load_gh_f64_2(row_gh, (r as usize) * k_outputs + k));
                }
                let cur = load_hist_2(out_sums, k);
                store_hist_2(out_sums, k, _mm256_add_pd(cur, acc));
                k += 2;
            }
            if k < k_outputs {
                let mut acc = _mm_setzero_pd();
                for &r in &indices[s..e] {
                    acc = _mm_add_pd(acc, load_gh_f64_1(&row_gh[(r as usize) * k_outputs + k]));
                }
                let cur = load_hist_1(&out_sums[k]);
                store_hist_1(&mut out_sums[k], _mm_add_pd(cur, acc));
            }
        }
    }

    // ---- Row Scatter Accumulation Primitives (0-ULP Ascending Order) ----

    #[inline]
    #[target_feature(enable = "avx2")]
    fn accum_row_f32_k1(
        hist: &mut [HistBin],
        counts: &mut [u32],
        bin: usize,
        gh: &[GradHess],
        off: usize,
    ) {
        counts[bin] += 1;
        let g = load_gh_f32_1_widen(&gh[off]);
        let h = load_hist_1(&hist[bin]);
        store_hist_1(&mut hist[bin], _mm_add_pd(h, g));
    }

    #[inline]
    #[target_feature(enable = "avx2")]
    fn accum_row_f32_k2(
        hist: &mut [HistBin],
        counts: &mut [u32],
        bin: usize,
        gh: &[GradHess],
        off: usize,
    ) {
        counts[bin] += 1;
        let g = load_gh_f32_2_widen(gh, off);
        let bo = bin * 2;
        let h = load_hist_2(hist, bo);
        store_hist_2(hist, bo, _mm256_add_pd(h, g));
    }

    #[inline]
    #[target_feature(enable = "avx2")]
    fn accum_row_f32_k3(
        hist: &mut [HistBin],
        counts: &mut [u32],
        bin: usize,
        gh: &[GradHess],
        off: usize,
    ) {
        counts[bin] += 1;
        let g01 = load_gh_f32_2_widen(gh, off);
        let g2 = load_gh_f32_1_widen(&gh[off + 2]);
        let bo = bin * 3;
        let h01 = load_hist_2(hist, bo);
        let h2 = load_hist_1(&hist[bo + 2]);
        store_hist_2(hist, bo, _mm256_add_pd(h01, g01));
        store_hist_1(&mut hist[bo + 2], _mm_add_pd(h2, g2));
    }

    #[inline]
    #[target_feature(enable = "avx2")]
    fn accum_row_f32_k4(
        hist: &mut [HistBin],
        counts: &mut [u32],
        bin: usize,
        gh: &[GradHess],
        off: usize,
    ) {
        counts[bin] += 1;
        let g01 = load_gh_f32_2_widen(gh, off);
        let g23 = load_gh_f32_2_widen(gh, off + 2);
        let bo = bin * 4;
        let h01 = load_hist_2(hist, bo);
        let h23 = load_hist_2(hist, bo + 2);
        store_hist_2(hist, bo, _mm256_add_pd(h01, g01));
        store_hist_2(hist, bo + 2, _mm256_add_pd(h23, g23));
    }

    #[inline]
    #[target_feature(enable = "avx2")]
    fn accum_row_f32_k7(
        hist: &mut [HistBin],
        counts: &mut [u32],
        bin: usize,
        gh: &[GradHess],
        off: usize,
    ) {
        counts[bin] += 1;
        let g01 = load_gh_f32_2_widen(gh, off);
        let g23 = load_gh_f32_2_widen(gh, off + 2);
        let g45 = load_gh_f32_2_widen(gh, off + 4);
        let g6 = load_gh_f32_1_widen(&gh[off + 6]);
        let bo = bin * 7;
        let h01 = load_hist_2(hist, bo);
        let h23 = load_hist_2(hist, bo + 2);
        let h45 = load_hist_2(hist, bo + 4);
        let h6 = load_hist_1(&hist[bo + 6]);
        store_hist_2(hist, bo, _mm256_add_pd(h01, g01));
        store_hist_2(hist, bo + 2, _mm256_add_pd(h23, g23));
        store_hist_2(hist, bo + 4, _mm256_add_pd(h45, g45));
        store_hist_1(&mut hist[bo + 6], _mm_add_pd(h6, g6));
    }

    #[inline]
    #[target_feature(enable = "avx2")]
    fn accum_row_f32_dyn(
        hist: &mut [HistBin],
        counts: &mut [u32],
        bin: usize,
        gh: &[GradHess],
        off: usize,
        k_outputs: usize,
    ) {
        counts[bin] += 1;
        let bo = bin * k_outputs;
        let mut k = 0usize;
        while k + 2 <= k_outputs {
            let g = load_gh_f32_2_widen(gh, off + k);
            let h = load_hist_2(hist, bo + k);
            store_hist_2(hist, bo + k, _mm256_add_pd(h, g));
            k += 2;
        }
        if k < k_outputs {
            let g = load_gh_f32_1_widen(&gh[off + k]);
            let h = load_hist_1(&hist[bo + k]);
            store_hist_1(&mut hist[bo + k], _mm_add_pd(h, g));
        }
    }

    #[inline]
    #[target_feature(enable = "avx2")]
    fn accum_row_f32_dispatch(
        hist: &mut [HistBin],
        counts: &mut [u32],
        bin: usize,
        gh: &[GradHess],
        off: usize,
        k_outputs: usize,
    ) {
        match k_outputs {
            1 => accum_row_f32_k1(hist, counts, bin, gh, off),
            2 => accum_row_f32_k2(hist, counts, bin, gh, off),
            3 => accum_row_f32_k3(hist, counts, bin, gh, off),
            4 => accum_row_f32_k4(hist, counts, bin, gh, off),
            7 => accum_row_f32_k7(hist, counts, bin, gh, off),
            _ => accum_row_f32_dyn(hist, counts, bin, gh, off, k_outputs),
        }
    }

    #[inline]
    #[target_feature(enable = "avx2")]
    fn accum_row_f64_dispatch(
        hist: &mut [HistBin],
        counts: &mut [u32],
        bin: usize,
        gh: &[GradHessF64],
        off: usize,
        k_outputs: usize,
    ) {
        counts[bin] += 1;
        let bo = bin * k_outputs;
        let mut k = 0usize;
        while k + 2 <= k_outputs {
            let g = load_gh_f64_2(gh, off + k);
            let h = load_hist_2(hist, bo + k);
            store_hist_2(hist, bo + k, _mm256_add_pd(h, g));
            k += 2;
        }
        if k < k_outputs {
            let g = load_gh_f64_1(&gh[off + k]);
            let h = load_hist_1(&hist[bo + k]);
            store_hist_1(&mut hist[bo + k], _mm_add_pd(h, g));
        }
    }

    /// Cleanly isolated L1d-resident `K_TILE = 4` (`16 KiB` 64-byte-aligned stack tile)
    /// `DenseU8` contiguous vector histogram scatter (`GradHess`, `0`-ULP ascending order).
    ///
    /// Preserved cleanly as a standalone helper for Phase 3A integration (`K_TILE = 4` = `64 B`
    /// per bin = `1` cache line per bin across `<= 256` bins).
    #[target_feature(enable = "avx2")]
    fn accum_dense_u8_contig_k4_tiled_f32(
        bslice: &[u8],
        nb: usize,
        ordered_gh: &[GradHess],
        k_outputs: usize,
        hist: &mut [HistBin],
        counts: &mut [u32],
    ) {
        let n = bslice.len();
        let n4 = n & !3usize;
        let mut tile = CacheLineAligned::new([[HistBin::zero(); 4]; 256]);
        let tile_bins = &mut (*tile)[..nb];

        let mut k0 = 0usize;
        while k0 + 4 <= k_outputs {
            if k0 > 0 {
                for row in tile_bins.iter_mut() {
                    *row = [HistBin::zero(); 4];
                }
            }
            let mut i = 0usize;
            while i < n4 {
                let b0 = usize::from(bslice[i]);
                let b1 = usize::from(bslice[i + 1]);
                let b2 = usize::from(bslice[i + 2]);
                let b3 = usize::from(bslice[i + 3]);
                if k0 == 0 {
                    counts[b0] += 1;
                    counts[b1] += 1;
                    counts[b2] += 1;
                    counts[b3] += 1;
                }
                let off0 = i * k_outputs + k0;
                let g0a = load_gh_f32_2_widen(ordered_gh, off0);
                let g0b = load_gh_f32_2_widen(ordered_gh, off0 + 2);
                let h0a = load_hist_2(&tile_bins[b0], 0);
                let h0b = load_hist_2(&tile_bins[b0], 2);
                store_hist_2(&mut tile_bins[b0], 0, _mm256_add_pd(h0a, g0a));
                store_hist_2(&mut tile_bins[b0], 2, _mm256_add_pd(h0b, g0b));

                let off1 = off0 + k_outputs;
                let g1a = load_gh_f32_2_widen(ordered_gh, off1);
                let g1b = load_gh_f32_2_widen(ordered_gh, off1 + 2);
                let h1a = load_hist_2(&tile_bins[b1], 0);
                let h1b = load_hist_2(&tile_bins[b1], 2);
                store_hist_2(&mut tile_bins[b1], 0, _mm256_add_pd(h1a, g1a));
                store_hist_2(&mut tile_bins[b1], 2, _mm256_add_pd(h1b, g1b));

                let off2 = off1 + k_outputs;
                let g2a = load_gh_f32_2_widen(ordered_gh, off2);
                let g2b = load_gh_f32_2_widen(ordered_gh, off2 + 2);
                let h2a = load_hist_2(&tile_bins[b2], 0);
                let h2b = load_hist_2(&tile_bins[b2], 2);
                store_hist_2(&mut tile_bins[b2], 0, _mm256_add_pd(h2a, g2a));
                store_hist_2(&mut tile_bins[b2], 2, _mm256_add_pd(h2b, g2b));

                let off3 = off2 + k_outputs;
                let g3a = load_gh_f32_2_widen(ordered_gh, off3);
                let g3b = load_gh_f32_2_widen(ordered_gh, off3 + 2);
                let h3a = load_hist_2(&tile_bins[b3], 0);
                let h3b = load_hist_2(&tile_bins[b3], 2);
                store_hist_2(&mut tile_bins[b3], 0, _mm256_add_pd(h3a, g3a));
                store_hist_2(&mut tile_bins[b3], 2, _mm256_add_pd(h3b, g3b));
                i += 4;
            }
            while i < n {
                let b = usize::from(bslice[i]);
                if k0 == 0 {
                    counts[b] += 1;
                }
                let off = i * k_outputs + k0;
                let ga = load_gh_f32_2_widen(ordered_gh, off);
                let gb = load_gh_f32_2_widen(ordered_gh, off + 2);
                let ha = load_hist_2(&tile_bins[b], 0);
                let hb = load_hist_2(&tile_bins[b], 2);
                store_hist_2(&mut tile_bins[b], 0, _mm256_add_pd(ha, ga));
                store_hist_2(&mut tile_bins[b], 2, _mm256_add_pd(hb, gb));
                i += 1;
            }
            for (b, row) in tile_bins.iter().enumerate() {
                let dst = b * k_outputs + k0;
                store_hist_2(hist, dst, load_hist_2(row, 0));
                store_hist_2(hist, dst + 2, load_hist_2(row, 2));
            }
            k0 += 4;
        }

        let rem = k_outputs - k0;
        if rem > 0 {
            for row in tile_bins.iter_mut() {
                *row = [HistBin::zero(); 4];
            }
            match rem {
                3 => {
                    for (pos, &b_u8) in bslice.iter().enumerate() {
                        let b = usize::from(b_u8);
                        let off = pos * k_outputs + k0;
                        let g01 = load_gh_f32_2_widen(ordered_gh, off);
                        let g2 = load_gh_f32_1_widen(&ordered_gh[off + 2]);
                        let h01 = load_hist_2(&tile_bins[b], 0);
                        let h2 = load_hist_1(&tile_bins[b][2]);
                        store_hist_2(&mut tile_bins[b], 0, _mm256_add_pd(h01, g01));
                        store_hist_1(&mut tile_bins[b][2], _mm_add_pd(h2, g2));
                    }
                    for (b, row) in tile_bins.iter().enumerate() {
                        let dst = b * k_outputs + k0;
                        store_hist_2(hist, dst, load_hist_2(row, 0));
                        store_hist_1(&mut hist[dst + 2], load_hist_1(&row[2]));
                    }
                }
                2 => {
                    for (pos, &b_u8) in bslice.iter().enumerate() {
                        let b = usize::from(b_u8);
                        let off = pos * k_outputs + k0;
                        let g01 = load_gh_f32_2_widen(ordered_gh, off);
                        let h01 = load_hist_2(&tile_bins[b], 0);
                        store_hist_2(&mut tile_bins[b], 0, _mm256_add_pd(h01, g01));
                    }
                    for (b, row) in tile_bins.iter().enumerate() {
                        let dst = b * k_outputs + k0;
                        store_hist_2(hist, dst, load_hist_2(row, 0));
                    }
                }
                _ => {
                    for (pos, &b_u8) in bslice.iter().enumerate() {
                        let b = usize::from(b_u8);
                        let off = pos * k_outputs + k0;
                        let g0 = load_gh_f32_1_widen(&ordered_gh[off]);
                        let h0 = load_hist_1(&tile_bins[b][0]);
                        store_hist_1(&mut tile_bins[b][0], _mm_add_pd(h0, g0));
                    }
                    for (b, row) in tile_bins.iter().enumerate() {
                        let dst = b * k_outputs + k0;
                        store_hist_1(&mut hist[dst], load_hist_1(&row[0]));
                    }
                }
            }
        }
    }

    /// Cleanly isolated L1d-resident `K_TILE = 4` (`16 KiB` 64-byte-aligned stack tile)
    /// `DenseU8` indexed vector histogram scatter (`GradHess`, `0`-ULP ascending order).
    #[target_feature(enable = "avx2")]
    fn accum_dense_u8_indexed_k4_tiled_f32(
        bins: &[u8],
        nb: usize,
        indices: &[u32],
        ordered_gh: &[GradHess],
        k_outputs: usize,
        hist: &mut [HistBin],
        counts: &mut [u32],
    ) {
        let n = indices.len();
        let n4 = n & !3usize;
        let mut tile = CacheLineAligned::new([[HistBin::zero(); 4]; 256]);
        let tile_bins = &mut (*tile)[..nb];

        let mut k0 = 0usize;
        while k0 + 4 <= k_outputs {
            if k0 > 0 {
                for row in tile_bins.iter_mut() {
                    *row = [HistBin::zero(); 4];
                }
            }
            let mut i = 0usize;
            while i < n4 {
                let b0 = usize::from(bins[indices[i] as usize]);
                let b1 = usize::from(bins[indices[i + 1] as usize]);
                let b2 = usize::from(bins[indices[i + 2] as usize]);
                let b3 = usize::from(bins[indices[i + 3] as usize]);
                if k0 == 0 {
                    counts[b0] += 1;
                    counts[b1] += 1;
                    counts[b2] += 1;
                    counts[b3] += 1;
                }
                let off0 = i * k_outputs + k0;
                let g0a = load_gh_f32_2_widen(ordered_gh, off0);
                let g0b = load_gh_f32_2_widen(ordered_gh, off0 + 2);
                let h0a = load_hist_2(&tile_bins[b0], 0);
                let h0b = load_hist_2(&tile_bins[b0], 2);
                store_hist_2(&mut tile_bins[b0], 0, _mm256_add_pd(h0a, g0a));
                store_hist_2(&mut tile_bins[b0], 2, _mm256_add_pd(h0b, g0b));

                let off1 = off0 + k_outputs;
                let g1a = load_gh_f32_2_widen(ordered_gh, off1);
                let g1b = load_gh_f32_2_widen(ordered_gh, off1 + 2);
                let h1a = load_hist_2(&tile_bins[b1], 0);
                let h1b = load_hist_2(&tile_bins[b1], 2);
                store_hist_2(&mut tile_bins[b1], 0, _mm256_add_pd(h1a, g1a));
                store_hist_2(&mut tile_bins[b1], 2, _mm256_add_pd(h1b, g1b));

                let off2 = off1 + k_outputs;
                let g2a = load_gh_f32_2_widen(ordered_gh, off2);
                let g2b = load_gh_f32_2_widen(ordered_gh, off2 + 2);
                let h2a = load_hist_2(&tile_bins[b2], 0);
                let h2b = load_hist_2(&tile_bins[b2], 2);
                store_hist_2(&mut tile_bins[b2], 0, _mm256_add_pd(h2a, g2a));
                store_hist_2(&mut tile_bins[b2], 2, _mm256_add_pd(h2b, g2b));

                let off3 = off2 + k_outputs;
                let g3a = load_gh_f32_2_widen(ordered_gh, off3);
                let g3b = load_gh_f32_2_widen(ordered_gh, off3 + 2);
                let h3a = load_hist_2(&tile_bins[b3], 0);
                let h3b = load_hist_2(&tile_bins[b3], 2);
                store_hist_2(&mut tile_bins[b3], 0, _mm256_add_pd(h3a, g3a));
                store_hist_2(&mut tile_bins[b3], 2, _mm256_add_pd(h3b, g3b));
                i += 4;
            }
            while i < n {
                let b = usize::from(bins[indices[i] as usize]);
                if k0 == 0 {
                    counts[b] += 1;
                }
                let off = i * k_outputs + k0;
                let ga = load_gh_f32_2_widen(ordered_gh, off);
                let gb = load_gh_f32_2_widen(ordered_gh, off + 2);
                let ha = load_hist_2(&tile_bins[b], 0);
                let hb = load_hist_2(&tile_bins[b], 2);
                store_hist_2(&mut tile_bins[b], 0, _mm256_add_pd(ha, ga));
                store_hist_2(&mut tile_bins[b], 2, _mm256_add_pd(hb, gb));
                i += 1;
            }
            for (b, row) in tile_bins.iter().enumerate() {
                let dst = b * k_outputs + k0;
                store_hist_2(hist, dst, load_hist_2(row, 0));
                store_hist_2(hist, dst + 2, load_hist_2(row, 2));
            }
            k0 += 4;
        }

        let rem = k_outputs - k0;
        if rem > 0 {
            for row in tile_bins.iter_mut() {
                *row = [HistBin::zero(); 4];
            }
            match rem {
                3 => {
                    for (pos, &r_u32) in indices.iter().enumerate() {
                        let b = usize::from(bins[r_u32 as usize]);
                        let off = pos * k_outputs + k0;
                        let g01 = load_gh_f32_2_widen(ordered_gh, off);
                        let g2 = load_gh_f32_1_widen(&ordered_gh[off + 2]);
                        let h01 = load_hist_2(&tile_bins[b], 0);
                        let h2 = load_hist_1(&tile_bins[b][2]);
                        store_hist_2(&mut tile_bins[b], 0, _mm256_add_pd(h01, g01));
                        store_hist_1(&mut tile_bins[b][2], _mm_add_pd(h2, g2));
                    }
                    for (b, row) in tile_bins.iter().enumerate() {
                        let dst = b * k_outputs + k0;
                        store_hist_2(hist, dst, load_hist_2(row, 0));
                        store_hist_1(&mut hist[dst + 2], load_hist_1(&row[2]));
                    }
                }
                2 => {
                    for (pos, &r_u32) in indices.iter().enumerate() {
                        let b = usize::from(bins[r_u32 as usize]);
                        let off = pos * k_outputs + k0;
                        let g01 = load_gh_f32_2_widen(ordered_gh, off);
                        let h01 = load_hist_2(&tile_bins[b], 0);
                        store_hist_2(&mut tile_bins[b], 0, _mm256_add_pd(h01, g01));
                    }
                    for (b, row) in tile_bins.iter().enumerate() {
                        let dst = b * k_outputs + k0;
                        store_hist_2(hist, dst, load_hist_2(row, 0));
                    }
                }
                _ => {
                    for (pos, &r_u32) in indices.iter().enumerate() {
                        let b = usize::from(bins[r_u32 as usize]);
                        let off = pos * k_outputs + k0;
                        let g0 = load_gh_f32_1_widen(&ordered_gh[off]);
                        let h0 = load_hist_1(&tile_bins[b][0]);
                        store_hist_1(&mut tile_bins[b][0], _mm_add_pd(h0, g0));
                    }
                    for (b, row) in tile_bins.iter().enumerate() {
                        let dst = b * k_outputs + k0;
                        store_hist_1(&mut hist[dst], load_hist_1(&row[0]));
                    }
                }
            }
        }
    }

    /// 4-row unrolled `DenseU8` contiguous accumulation for specialized `K` (`GradHess`).
    #[target_feature(enable = "avx2")]
    fn accum_dense_u8_contig_f32(
        bslice: &[u8],
        nb: usize,
        ordered_gh: &[GradHess],
        k_outputs: usize,
        hist: &mut [HistBin],
        counts: &mut [u32],
    ) -> Result<()> {
        const CTX: &str = "build_vector_column_histogram_contiguous";
        let n = bslice.len();
        if nb < 256 {
            for (pos, &b_u8) in bslice.iter().enumerate() {
                if usize::from(b_u8) >= nb {
                    return Err(invalid_bin_error(CTX, pos, u16::from(b_u8), nb as u16));
                }
            }
        }
        if super::should_tile_k4(nb, k_outputs, n) {
            accum_dense_u8_contig_k4_tiled_f32(bslice, nb, ordered_gh, k_outputs, hist, counts);
            return Ok(());
        }
        macro_rules! unroll4 {
            ($k:expr, $f:ident) => {{
                let mut i = 0usize;
                let n4 = n & !3usize;
                while i < n4 {
                    let b0 = usize::from(bslice[i]);
                    let b1 = usize::from(bslice[i + 1]);
                    let b2 = usize::from(bslice[i + 2]);
                    let b3 = usize::from(bslice[i + 3]);
                    let g_off = i * $k;
                    $f(hist, counts, b0, ordered_gh, g_off);
                    $f(hist, counts, b1, ordered_gh, g_off + $k);
                    $f(hist, counts, b2, ordered_gh, g_off + 2 * $k);
                    $f(hist, counts, b3, ordered_gh, g_off + 3 * $k);
                    i += 4;
                }
                while i < n {
                    $f(hist, counts, usize::from(bslice[i]), ordered_gh, i * $k);
                    i += 1;
                }
            }};
        }
        match k_outputs {
            1 => unroll4!(1, accum_row_f32_k1),
            2 => unroll4!(2, accum_row_f32_k2),
            3 => unroll4!(3, accum_row_f32_k3),
            4 => unroll4!(4, accum_row_f32_k4),
            7 => unroll4!(7, accum_row_f32_k7),
            _ => {
                for (pos, &b) in bslice.iter().enumerate() {
                    accum_row_f32_dyn(
                        hist,
                        counts,
                        usize::from(b),
                        ordered_gh,
                        pos * k_outputs,
                        k_outputs,
                    );
                }
            }
        }
        Ok(())
    }

    #[target_feature(enable = "avx2")]
    fn accum_dense_u8_indexed_f32(
        bins: &[u8],
        nb: usize,
        indices: &[u32],
        ordered_gh: &[GradHess],
        k_outputs: usize,
        hist: &mut [HistBin],
        counts: &mut [u32],
    ) -> Result<()> {
        const CTX: &str = "build_vector_column_histogram_indexed";
        let num_rows = bins.len();
        let n = indices.len();
        for (pos, &r_u32) in indices.iter().enumerate() {
            let r = r_u32 as usize;
            if r >= num_rows {
                return Err(oob_row_error(CTX, r_u32, num_rows));
            }
            if nb < 256 && usize::from(bins[r]) >= nb {
                return Err(invalid_bin_error(CTX, pos, u16::from(bins[r]), nb as u16));
            }
        }
        if super::should_tile_k4(nb, k_outputs, n) {
            accum_dense_u8_indexed_k4_tiled_f32(
                bins, nb, indices, ordered_gh, k_outputs, hist, counts,
            );
            return Ok(());
        }
        macro_rules! unroll4 {
            ($k:expr, $f:ident) => {{
                let mut i = 0usize;
                let n4 = n & !3usize;
                while i < n4 {
                    let b0 = usize::from(bins[indices[i] as usize]);
                    let b1 = usize::from(bins[indices[i + 1] as usize]);
                    let b2 = usize::from(bins[indices[i + 2] as usize]);
                    let b3 = usize::from(bins[indices[i + 3] as usize]);
                    let g_off = i * $k;
                    $f(hist, counts, b0, ordered_gh, g_off);
                    $f(hist, counts, b1, ordered_gh, g_off + $k);
                    $f(hist, counts, b2, ordered_gh, g_off + 2 * $k);
                    $f(hist, counts, b3, ordered_gh, g_off + 3 * $k);
                    i += 4;
                }
                while i < n {
                    let b = usize::from(bins[indices[i] as usize]);
                    $f(hist, counts, b, ordered_gh, i * $k);
                    i += 1;
                }
            }};
        }
        match k_outputs {
            1 => unroll4!(1, accum_row_f32_k1),
            2 => unroll4!(2, accum_row_f32_k2),
            3 => unroll4!(3, accum_row_f32_k3),
            4 => unroll4!(4, accum_row_f32_k4),
            7 => unroll4!(7, accum_row_f32_k7),
            _ => {
                for (pos, &r_u32) in indices.iter().enumerate() {
                    accum_row_f32_dyn(
                        hist,
                        counts,
                        usize::from(bins[r_u32 as usize]),
                        ordered_gh,
                        pos * k_outputs,
                        k_outputs,
                    );
                }
            }
        }
        Ok(())
    }

    // ---- AVX2 Cancellation Guard (4-wide SoA) ----

    /// Returns a 4-bit mask of lanes passing the fast non-cancellation proof (`1` = guaranteed OK).
    #[inline]
    #[target_feature(enable = "avx2")]
    fn fast_cancel_ok_4(pg: __m256d, ph: __m256d, bg: __m256d, dg: __m256d, dh: __m256d) -> i32 {
        let sign_mask = _mm256_set1_pd(-0.0);
        let inf = _mm256_set1_pd(f64::INFINITY);
        let zero = _mm256_setzero_pd();
        let ratio = _mm256_set1_pd(CANCELLATION_RATIO_LIMIT);
        let r2_safe = _mm256_set1_pd(CANCELLATION_R2_SAFE);
        let mg_lim = _mm256_set1_pd(CANCELLATION_MG_SQ_LIMIT);
        let min_pos = _mm256_set1_pd(f64::MIN_POSITIVE);

        let abs_dg = _mm256_andnot_pd(sign_mask, dg);
        let abs_dh = _mm256_andnot_pd(sign_mask, dh);
        let fin_ok = _mm256_and_pd(
            _mm256_cmp_pd::<_CMP_LT_OQ>(abs_dg, inf),
            _mm256_cmp_pd::<_CMP_LT_OQ>(abs_dh, inf),
        );
        let hess_nonneg = _mm256_cmp_pd::<_CMP_GE_OQ>(dh, zero);
        let hess_ratio_ok = _mm256_cmp_pd::<_CMP_LE_OQ>(ph, _mm256_mul_pd(ratio, dh));

        let mg = _mm256_max_pd(
            _mm256_andnot_pd(sign_mask, pg),
            _mm256_andnot_pd(sign_mask, bg),
        );
        let grad_lin_ok = _mm256_cmp_pd::<_CMP_LE_OQ>(mg, _mm256_mul_pd(ratio, abs_dg));
        let grad_sq_ok = _mm256_and_pd(
            _mm256_and_pd(
                _mm256_cmp_pd::<_CMP_LE_OQ>(mg, mg_lim),
                _mm256_cmp_pd::<_CMP_GE_OQ>(dh, min_pos),
            ),
            _mm256_cmp_pd::<_CMP_LE_OQ>(_mm256_mul_pd(mg, mg), _mm256_mul_pd(r2_safe, dh)),
        );
        let ok = _mm256_and_pd(
            _mm256_and_pd(fin_ok, hess_nonneg),
            _mm256_and_pd(hess_ratio_ok, _mm256_or_pd(grad_lin_ok, grad_sq_ok)),
        );
        _mm256_movemask_pd(ok)
    }

    /// Reconstructs `mfb` across `nb` bins and `k_outputs` channels using AVX2 horizontal-free
    /// vector accumulation across `k` in strict ascending `b` order (`0`-ULP identical to scalar).
    #[target_feature(enable = "avx2")]
    pub(super) fn reconstruct_mfb(
        hist: &mut [HistBin],
        counts: &mut [u32],
        nb: usize,
        mfb: usize,
        k_outputs: usize,
        cell_sums: &[HistBin],
        cell_count: u32,
    ) -> SubtractionStatus {
        let mut other_cnt = 0u64;
        for (b, &c) in counts.iter().enumerate().take(nb) {
            if b != mfb {
                other_cnt += u64::from(c);
            }
        }
        if other_cnt > u64::from(cell_count) {
            return SubtractionStatus::NeedsRecompute;
        }
        let mfb_cnt = cell_count - (other_cnt as u32);
        counts[mfb] = mfb_cnt;
        let mfb_off = mfb * k_outputs;
        if mfb_cnt == 0 {
            if k_outputs == 1 {
                store_hist_1(&mut hist[mfb], _mm_setzero_pd());
                return SubtractionStatus::Exact;
            }
            let z = _mm256_setzero_pd();
            let mut k = 0usize;
            while k + 2 <= k_outputs {
                store_hist_2(hist, mfb_off + k, z);
                k += 2;
            }
            if k < k_outputs {
                store_hist_1(&mut hist[mfb_off + k], _mm_setzero_pd());
            }
            return SubtractionStatus::Exact;
        }
        if k_outputs == 1 {
            let mut s = _mm_setzero_pd();
            for (b, &c) in counts.iter().enumerate().take(nb) {
                if b != mfb && c > 0 {
                    s = _mm_add_pd(s, load_hist_1(&hist[b]));
                }
            }
            let p = load_hist_1(&cell_sums[0]);
            let d = _mm_sub_pd(p, s);
            let mut s_bin = HistBin::zero();
            let mut d_bin = HistBin::zero();
            store_hist_1(&mut s_bin, s);
            store_hist_1(&mut d_bin, d);
            if super::check_bin_cancellation(cell_sums[0], s_bin, d_bin) {
                return SubtractionStatus::NeedsRecompute;
            }
            hist[mfb] = d_bin;
            return SubtractionStatus::Exact;
        }

        let mut k = 0usize;
        while k + 4 <= k_outputs {
            let mut s01 = _mm256_setzero_pd();
            let mut s23 = _mm256_setzero_pd();
            for (b, &c) in counts.iter().enumerate().take(nb) {
                if b != mfb && c > 0 {
                    let off = b * k_outputs + k;
                    s01 = _mm256_add_pd(s01, load_hist_2(hist, off));
                    s23 = _mm256_add_pd(s23, load_hist_2(hist, off + 2));
                }
            }
            let p01 = load_hist_2(cell_sums, k);
            let p23 = load_hist_2(cell_sums, k + 2);
            let d01 = _mm256_sub_pd(p01, s01);
            let d23 = _mm256_sub_pd(p23, s23);
            let (pg, ph) = deinterleave_4_hist(p01, p23);
            let (bg, _bh) = deinterleave_4_hist(s01, s23);
            let (dg, dh) = deinterleave_4_hist(d01, d23);
            let ok = fast_cancel_ok_4(pg, ph, bg, dg, dh);
            if ok != 0x0F {
                let mut s_arr = [HistBin::zero(); 4];
                let mut d_arr = [HistBin::zero(); 4];
                store_hist_2(&mut s_arr, 0, s01);
                store_hist_2(&mut s_arr, 2, s23);
                store_hist_2(&mut d_arr, 0, d01);
                store_hist_2(&mut d_arr, 2, d23);
                for lane in 0..4 {
                    if ((ok >> lane) & 1) == 0
                        && check_bin_cancellation_exact(
                            cell_sums[k + lane],
                            s_arr[lane],
                            d_arr[lane],
                        )
                    {
                        return SubtractionStatus::NeedsRecompute;
                    }
                }
            }
            store_hist_2(hist, mfb_off + k, d01);
            store_hist_2(hist, mfb_off + k + 2, d23);
            k += 4;
        }
        while k < k_outputs {
            let mut other_sum = HistBin::zero();
            for (b, &c) in counts.iter().enumerate().take(nb) {
                if b != mfb && c > 0 {
                    other_sum.add_assign(hist[b * k_outputs + k]);
                }
            }
            let parent_k = cell_sums[k];
            let diff = HistBin::subtract(parent_k, other_sum);
            if super::check_bin_cancellation(parent_k, other_sum, diff) {
                return SubtractionStatus::NeedsRecompute;
            }
            hist[mfb_off + k] = diff;
            k += 1;
        }
        SubtractionStatus::Exact
    }

    // ---- Column & Bundle Builders (AVX2) ----

    #[allow(clippy::too_many_arguments)]
    #[target_feature(enable = "avx2")]
    pub(super) fn build_col_contig_f32(
        col: &FeatureColumn,
        meta: &FeatureColumnMeta,
        row_range: Range<usize>,
        ordered_gh: &[GradHess],
        k_outputs: usize,
        cell_sums: &[HistBin],
        reconstruct_sparse_mfb: bool,
        out_hist: &mut [HistBin],
        out_counts: &mut [u32],
    ) -> Result<()> {
        const CTX: &str = "build_vector_column_histogram_contiguous";
        let nb = usize::from(meta.num_bins);
        out_hist[..nb * k_outputs].fill(HistBin::zero());
        out_counts[..nb].fill(0);
        let len = row_range.len();
        if len == 0 {
            return Ok(());
        }
        let start = row_range.start;
        let end = row_range.end;
        match col {
            FeatureColumn::Trivial { .. } => {
                out_counts[0] = len as u32;
                if reconstruct_sparse_mfb {
                    out_hist[..k_outputs].copy_from_slice(&cell_sums[..k_outputs]);
                }
            }
            FeatureColumn::DenseU4 { packed_bins, .. } => {
                for pos in 0..len {
                    let b = usize::from(unpack_u4_nibble(packed_bins, start + pos));
                    if b >= nb {
                        return Err(invalid_bin_error(CTX, pos, b as u16, meta.num_bins));
                    }
                    accum_row_f32_dispatch(
                        out_hist,
                        out_counts,
                        b,
                        ordered_gh,
                        pos * k_outputs,
                        k_outputs,
                    );
                }
            }
            FeatureColumn::DenseU8 { bins } => {
                accum_dense_u8_contig_f32(
                    &bins[start..end],
                    nb,
                    ordered_gh,
                    k_outputs,
                    out_hist,
                    out_counts,
                )?;
            }
            FeatureColumn::DenseU16 { bins } => {
                for (pos, &b_u16) in bins[start..end].iter().enumerate() {
                    let b = usize::from(b_u16);
                    if b >= nb {
                        return Err(invalid_bin_error(CTX, pos, b_u16, meta.num_bins));
                    }
                    accum_row_f32_dispatch(
                        out_hist,
                        out_counts,
                        b,
                        ordered_gh,
                        pos * k_outputs,
                        k_outputs,
                    );
                }
            }
            FeatureColumn::SparseU8 {
                row_indices,
                bins,
                most_freq_bin,
                ..
            } => {
                let mfb = usize::from(*most_freq_bin);
                if mfb >= nb {
                    return Err(invalid_bin_error(
                        CTX,
                        0,
                        u16::from(*most_freq_bin),
                        meta.num_bins,
                    ));
                }
                let sp_start = row_indices.partition_point(|&r| (r as usize) < start);
                let mut sp = sp_start;
                while sp < row_indices.len() {
                    let r = row_indices[sp] as usize;
                    if r >= end {
                        break;
                    }
                    let b = usize::from(bins[sp]);
                    if b >= nb {
                        return Err(invalid_bin_error(CTX, r - start, b as u16, meta.num_bins));
                    }
                    accum_row_f32_dispatch(
                        out_hist,
                        out_counts,
                        b,
                        ordered_gh,
                        (r - start) * k_outputs,
                        k_outputs,
                    );
                    sp += 1;
                }
                if reconstruct_sparse_mfb
                    && reconstruct_mfb(
                        out_hist, out_counts, nb, mfb, k_outputs, cell_sums, len as u32,
                    ) == SubtractionStatus::NeedsRecompute
                {
                    out_hist[..nb * k_outputs].fill(HistBin::zero());
                    out_counts[..nb].fill(0);
                    let mut sp2 = sp_start;
                    for pos in 0..len {
                        let r = start + pos;
                        while sp2 < row_indices.len() && (row_indices[sp2] as usize) < r {
                            sp2 += 1;
                        }
                        let b = if sp2 < row_indices.len() && (row_indices[sp2] as usize) == r {
                            let val = usize::from(bins[sp2]);
                            sp2 += 1;
                            val
                        } else {
                            mfb
                        };
                        accum_row_f32_dispatch(
                            out_hist,
                            out_counts,
                            b,
                            ordered_gh,
                            pos * k_outputs,
                            k_outputs,
                        );
                    }
                }
            }
            FeatureColumn::SparseU16 {
                row_indices,
                bins,
                most_freq_bin,
                ..
            } => {
                let mfb = usize::from(*most_freq_bin);
                if mfb >= nb {
                    return Err(invalid_bin_error(CTX, 0, *most_freq_bin, meta.num_bins));
                }
                let sp_start = row_indices.partition_point(|&r| (r as usize) < start);
                let mut sp = sp_start;
                while sp < row_indices.len() {
                    let r = row_indices[sp] as usize;
                    if r >= end {
                        break;
                    }
                    let b = usize::from(bins[sp]);
                    if b >= nb {
                        return Err(invalid_bin_error(CTX, r - start, b as u16, meta.num_bins));
                    }
                    accum_row_f32_dispatch(
                        out_hist,
                        out_counts,
                        b,
                        ordered_gh,
                        (r - start) * k_outputs,
                        k_outputs,
                    );
                    sp += 1;
                }
                if reconstruct_sparse_mfb
                    && reconstruct_mfb(
                        out_hist, out_counts, nb, mfb, k_outputs, cell_sums, len as u32,
                    ) == SubtractionStatus::NeedsRecompute
                {
                    out_hist[..nb * k_outputs].fill(HistBin::zero());
                    out_counts[..nb].fill(0);
                    let mut sp2 = sp_start;
                    for pos in 0..len {
                        let r = start + pos;
                        while sp2 < row_indices.len() && (row_indices[sp2] as usize) < r {
                            sp2 += 1;
                        }
                        let b = if sp2 < row_indices.len() && (row_indices[sp2] as usize) == r {
                            let val = usize::from(bins[sp2]);
                            sp2 += 1;
                            val
                        } else {
                            mfb
                        };
                        accum_row_f32_dispatch(
                            out_hist,
                            out_counts,
                            b,
                            ordered_gh,
                            pos * k_outputs,
                            k_outputs,
                        );
                    }
                }
            }
        }
        Ok(())
    }

    #[allow(clippy::too_many_arguments)]
    #[target_feature(enable = "avx2")]
    pub(super) fn build_col_indexed_f32(
        col: &FeatureColumn,
        meta: &FeatureColumnMeta,
        indices: &[u32],
        indices_sorted: bool,
        ordered_gh: &[GradHess],
        k_outputs: usize,
        cell_sums: &[HistBin],
        reconstruct_sparse_mfb: bool,
        out_hist: &mut [HistBin],
        out_counts: &mut [u32],
    ) -> Result<()> {
        const CTX: &str = "build_vector_column_histogram_indexed";
        let nb = usize::from(meta.num_bins);
        out_hist[..nb * k_outputs].fill(HistBin::zero());
        out_counts[..nb].fill(0);
        let len = indices.len();
        if len == 0 {
            return Ok(());
        }
        let num_rows = col.num_rows();
        match col {
            FeatureColumn::Trivial { .. } => {
                for &r_u32 in indices {
                    if (r_u32 as usize) >= num_rows {
                        return Err(oob_row_error(CTX, r_u32, num_rows));
                    }
                }
                out_counts[0] = len as u32;
                if reconstruct_sparse_mfb {
                    out_hist[..k_outputs].copy_from_slice(&cell_sums[..k_outputs]);
                }
            }
            FeatureColumn::DenseU4 { packed_bins, .. } => {
                for (pos, &r_u32) in indices.iter().enumerate() {
                    let r = r_u32 as usize;
                    if r >= num_rows {
                        return Err(oob_row_error(CTX, r_u32, num_rows));
                    }
                    let b = usize::from(unpack_u4_nibble(packed_bins, r));
                    if b >= nb {
                        return Err(invalid_bin_error(CTX, pos, b as u16, meta.num_bins));
                    }
                    accum_row_f32_dispatch(
                        out_hist,
                        out_counts,
                        b,
                        ordered_gh,
                        pos * k_outputs,
                        k_outputs,
                    );
                }
            }
            FeatureColumn::DenseU8 { bins } => {
                accum_dense_u8_indexed_f32(
                    bins, nb, indices, ordered_gh, k_outputs, out_hist, out_counts,
                )?;
            }
            FeatureColumn::DenseU16 { bins } => {
                for (pos, &r_u32) in indices.iter().enumerate() {
                    let r = r_u32 as usize;
                    if r >= num_rows {
                        return Err(oob_row_error(CTX, r_u32, num_rows));
                    }
                    let b = usize::from(bins[r]);
                    if b >= nb {
                        return Err(invalid_bin_error(CTX, pos, b as u16, meta.num_bins));
                    }
                    accum_row_f32_dispatch(
                        out_hist,
                        out_counts,
                        b,
                        ordered_gh,
                        pos * k_outputs,
                        k_outputs,
                    );
                }
            }
            FeatureColumn::SparseU8 {
                row_indices,
                bins,
                most_freq_bin,
                ..
            } => {
                let mfb = usize::from(*most_freq_bin);
                if mfb >= nb {
                    return Err(invalid_bin_error(
                        CTX,
                        0,
                        u16::from(*most_freq_bin),
                        meta.num_bins,
                    ));
                }
                if indices_sorted {
                    let first_r = indices[0] as usize;
                    let mut sp = row_indices.partition_point(|&sr| (sr as usize) < first_r);
                    for (pos, &r_u32) in indices.iter().enumerate() {
                        let r = r_u32 as usize;
                        if r >= num_rows {
                            return Err(oob_row_error(CTX, r_u32, num_rows));
                        }
                        if sp < row_indices.len() && (row_indices[sp] as usize) < r {
                            let next = sp + 1;
                            if next < row_indices.len() && (row_indices[next] as usize) < r {
                                sp += row_indices[sp..].partition_point(|&sr| (sr as usize) < r);
                            } else {
                                sp = next;
                            }
                        }
                        if sp < row_indices.len() && (row_indices[sp] as usize) == r {
                            let val = usize::from(bins[sp]);
                            if val >= nb {
                                return Err(invalid_bin_error(CTX, pos, val as u16, meta.num_bins));
                            }
                            sp += 1;
                            accum_row_f32_dispatch(
                                out_hist,
                                out_counts,
                                val,
                                ordered_gh,
                                pos * k_outputs,
                                k_outputs,
                            );
                        }
                    }
                } else {
                    for (pos, &r_u32) in indices.iter().enumerate() {
                        if (r_u32 as usize) >= num_rows {
                            return Err(oob_row_error(CTX, r_u32, num_rows));
                        }
                        if let Ok(sp) = row_indices.binary_search(&r_u32) {
                            let val = usize::from(bins[sp]);
                            if val >= nb {
                                return Err(invalid_bin_error(CTX, pos, val as u16, meta.num_bins));
                            }
                            accum_row_f32_dispatch(
                                out_hist,
                                out_counts,
                                val,
                                ordered_gh,
                                pos * k_outputs,
                                k_outputs,
                            );
                        }
                    }
                }
                if reconstruct_sparse_mfb
                    && reconstruct_mfb(
                        out_hist, out_counts, nb, mfb, k_outputs, cell_sums, len as u32,
                    ) == SubtractionStatus::NeedsRecompute
                {
                    out_hist[..nb * k_outputs].fill(HistBin::zero());
                    out_counts[..nb].fill(0);
                    if indices_sorted {
                        let first_r = indices[0] as usize;
                        let mut sp = row_indices.partition_point(|&sr| (sr as usize) < first_r);
                        for (pos, &r_u32) in indices.iter().enumerate() {
                            let r = r_u32 as usize;
                            if sp < row_indices.len() && (row_indices[sp] as usize) < r {
                                let next = sp + 1;
                                if next < row_indices.len() && (row_indices[next] as usize) < r {
                                    sp +=
                                        row_indices[sp..].partition_point(|&sr| (sr as usize) < r);
                                } else {
                                    sp = next;
                                }
                            }
                            let b = if sp < row_indices.len() && (row_indices[sp] as usize) == r {
                                let val = usize::from(bins[sp]);
                                sp += 1;
                                val
                            } else {
                                mfb
                            };
                            accum_row_f32_dispatch(
                                out_hist,
                                out_counts,
                                b,
                                ordered_gh,
                                pos * k_outputs,
                                k_outputs,
                            );
                        }
                    } else {
                        for (pos, &r_u32) in indices.iter().enumerate() {
                            let b = match row_indices.binary_search(&r_u32) {
                                Ok(sp) => usize::from(bins[sp]),
                                Err(_) => mfb,
                            };
                            accum_row_f32_dispatch(
                                out_hist,
                                out_counts,
                                b,
                                ordered_gh,
                                pos * k_outputs,
                                k_outputs,
                            );
                        }
                    }
                }
            }
            FeatureColumn::SparseU16 {
                row_indices,
                bins,
                most_freq_bin,
                ..
            } => {
                let mfb = usize::from(*most_freq_bin);
                if mfb >= nb {
                    return Err(invalid_bin_error(CTX, 0, *most_freq_bin, meta.num_bins));
                }
                if indices_sorted {
                    let first_r = indices[0] as usize;
                    let mut sp = row_indices.partition_point(|&sr| (sr as usize) < first_r);
                    for (pos, &r_u32) in indices.iter().enumerate() {
                        let r = r_u32 as usize;
                        if r >= num_rows {
                            return Err(oob_row_error(CTX, r_u32, num_rows));
                        }
                        if sp < row_indices.len() && (row_indices[sp] as usize) < r {
                            let next = sp + 1;
                            if next < row_indices.len() && (row_indices[next] as usize) < r {
                                sp += row_indices[sp..].partition_point(|&sr| (sr as usize) < r);
                            } else {
                                sp = next;
                            }
                        }
                        if sp < row_indices.len() && (row_indices[sp] as usize) == r {
                            let val = usize::from(bins[sp]);
                            if val >= nb {
                                return Err(invalid_bin_error(CTX, pos, val as u16, meta.num_bins));
                            }
                            sp += 1;
                            accum_row_f32_dispatch(
                                out_hist,
                                out_counts,
                                val,
                                ordered_gh,
                                pos * k_outputs,
                                k_outputs,
                            );
                        }
                    }
                } else {
                    for (pos, &r_u32) in indices.iter().enumerate() {
                        if (r_u32 as usize) >= num_rows {
                            return Err(oob_row_error(CTX, r_u32, num_rows));
                        }
                        if let Ok(sp) = row_indices.binary_search(&r_u32) {
                            let val = usize::from(bins[sp]);
                            if val >= nb {
                                return Err(invalid_bin_error(CTX, pos, val as u16, meta.num_bins));
                            }
                            accum_row_f32_dispatch(
                                out_hist,
                                out_counts,
                                val,
                                ordered_gh,
                                pos * k_outputs,
                                k_outputs,
                            );
                        }
                    }
                }
                if reconstruct_sparse_mfb
                    && reconstruct_mfb(
                        out_hist, out_counts, nb, mfb, k_outputs, cell_sums, len as u32,
                    ) == SubtractionStatus::NeedsRecompute
                {
                    out_hist[..nb * k_outputs].fill(HistBin::zero());
                    out_counts[..nb].fill(0);
                    if indices_sorted {
                        let first_r = indices[0] as usize;
                        let mut sp = row_indices.partition_point(|&sr| (sr as usize) < first_r);
                        for (pos, &r_u32) in indices.iter().enumerate() {
                            let r = r_u32 as usize;
                            if sp < row_indices.len() && (row_indices[sp] as usize) < r {
                                let next = sp + 1;
                                if next < row_indices.len() && (row_indices[next] as usize) < r {
                                    sp +=
                                        row_indices[sp..].partition_point(|&sr| (sr as usize) < r);
                                } else {
                                    sp = next;
                                }
                            }
                            let b = if sp < row_indices.len() && (row_indices[sp] as usize) == r {
                                let val = usize::from(bins[sp]);
                                sp += 1;
                                val
                            } else {
                                mfb
                            };
                            accum_row_f32_dispatch(
                                out_hist,
                                out_counts,
                                b,
                                ordered_gh,
                                pos * k_outputs,
                                k_outputs,
                            );
                        }
                    } else {
                        for (pos, &r_u32) in indices.iter().enumerate() {
                            let b = match row_indices.binary_search(&r_u32) {
                                Ok(sp) => usize::from(bins[sp]),
                                Err(_) => mfb,
                            };
                            accum_row_f32_dispatch(
                                out_hist,
                                out_counts,
                                b,
                                ordered_gh,
                                pos * k_outputs,
                                k_outputs,
                            );
                        }
                    }
                }
            }
        }
        Ok(())
    }

    #[allow(clippy::too_many_arguments)]
    #[target_feature(enable = "avx2")]
    pub(super) fn build_col_contig_f64(
        col: &FeatureColumn,
        meta: &FeatureColumnMeta,
        row_range: Range<usize>,
        ordered_gh: &[GradHessF64],
        k_outputs: usize,
        cell_sums: &[HistBin],
        reconstruct_sparse_mfb: bool,
        out_hist: &mut [HistBin],
        out_counts: &mut [u32],
    ) -> Result<()> {
        const CTX: &str = "build_vector_column_histogram_contiguous";
        let nb = usize::from(meta.num_bins);
        out_hist[..nb * k_outputs].fill(HistBin::zero());
        out_counts[..nb].fill(0);
        let len = row_range.len();
        if len == 0 {
            return Ok(());
        }
        let start = row_range.start;
        let end = row_range.end;
        match col {
            FeatureColumn::Trivial { .. } => {
                out_counts[0] = len as u32;
                if reconstruct_sparse_mfb {
                    out_hist[..k_outputs].copy_from_slice(&cell_sums[..k_outputs]);
                }
            }
            FeatureColumn::DenseU4 { packed_bins, .. } => {
                for pos in 0..len {
                    let b = usize::from(unpack_u4_nibble(packed_bins, start + pos));
                    if b >= nb {
                        return Err(invalid_bin_error(CTX, pos, b as u16, meta.num_bins));
                    }
                    accum_row_f64_dispatch(
                        out_hist,
                        out_counts,
                        b,
                        ordered_gh,
                        pos * k_outputs,
                        k_outputs,
                    );
                }
            }
            FeatureColumn::DenseU8 { bins } => {
                for (pos, &b_u8) in bins[start..end].iter().enumerate() {
                    let b = usize::from(b_u8);
                    if b >= nb {
                        return Err(invalid_bin_error(CTX, pos, u16::from(b_u8), meta.num_bins));
                    }
                    accum_row_f64_dispatch(
                        out_hist,
                        out_counts,
                        b,
                        ordered_gh,
                        pos * k_outputs,
                        k_outputs,
                    );
                }
            }
            FeatureColumn::DenseU16 { bins } => {
                for (pos, &b_u16) in bins[start..end].iter().enumerate() {
                    let b = usize::from(b_u16);
                    if b >= nb {
                        return Err(invalid_bin_error(CTX, pos, b_u16, meta.num_bins));
                    }
                    accum_row_f64_dispatch(
                        out_hist,
                        out_counts,
                        b,
                        ordered_gh,
                        pos * k_outputs,
                        k_outputs,
                    );
                }
            }
            FeatureColumn::SparseU8 { .. } | FeatureColumn::SparseU16 { .. } => {
                super::build_vector_column_histogram_contiguous_scalar(
                    col,
                    meta,
                    row_range,
                    ordered_gh,
                    k_outputs,
                    cell_sums,
                    reconstruct_sparse_mfb,
                    out_hist,
                    out_counts,
                )?;
            }
        }
        Ok(())
    }

    #[allow(clippy::too_many_arguments)]
    #[target_feature(enable = "avx2")]
    pub(super) fn build_col_indexed_f64(
        col: &FeatureColumn,
        meta: &FeatureColumnMeta,
        indices: &[u32],
        indices_sorted: bool,
        ordered_gh: &[GradHessF64],
        k_outputs: usize,
        cell_sums: &[HistBin],
        reconstruct_sparse_mfb: bool,
        out_hist: &mut [HistBin],
        out_counts: &mut [u32],
    ) -> Result<()> {
        const CTX: &str = "build_vector_column_histogram_indexed";
        let nb = usize::from(meta.num_bins);
        out_hist[..nb * k_outputs].fill(HistBin::zero());
        out_counts[..nb].fill(0);
        if indices.is_empty() {
            return Ok(());
        }
        let num_rows = col.num_rows();
        match col {
            FeatureColumn::DenseU8 { bins } => {
                for (pos, &r_u32) in indices.iter().enumerate() {
                    let r = r_u32 as usize;
                    if r >= num_rows {
                        return Err(oob_row_error(CTX, r_u32, num_rows));
                    }
                    let b = usize::from(bins[r]);
                    if b >= nb {
                        return Err(invalid_bin_error(CTX, pos, b as u16, meta.num_bins));
                    }
                    accum_row_f64_dispatch(
                        out_hist,
                        out_counts,
                        b,
                        ordered_gh,
                        pos * k_outputs,
                        k_outputs,
                    );
                }
                Ok(())
            }
            _ => super::build_vector_column_histogram_indexed_scalar(
                col,
                meta,
                indices,
                indices_sorted,
                ordered_gh,
                k_outputs,
                cell_sums,
                reconstruct_sparse_mfb,
                out_hist,
                out_counts,
            ),
        }
    }

    #[allow(clippy::too_many_arguments)]
    #[target_feature(enable = "avx2")]
    pub(super) fn accum_bundle_contig_f32(
        col: &BundledColumn,
        row_range: Range<usize>,
        ordered_gh: &[GradHess],
        k_outputs: usize,
        lut: &[u32],
        slot_len: usize,
        group_bins: &mut [HistBin],
        group_counts: &mut [u32],
    ) -> Result<()> {
        const CTX: &str = "accum_vector_bundle_raw_contiguous";
        group_bins[..slot_len * k_outputs].fill(HistBin::zero());
        group_counts[..slot_len].fill(0);
        if row_range.is_empty() {
            return Ok(());
        }
        let start = row_range.start;
        let end = row_range.end;
        macro_rules! scatter {
            ($bb:expr, $pos:expr) => {{
                let bb = $bb;
                let Some(&rel_u32) = lut.get(bb) else {
                    return Err(ArborError::InvalidData {
                        context: CTX,
                        reason: format!("bundle bin {bb} out of bounds for lut len {}", lut.len()),
                    });
                };
                if rel_u32 != INACTIVE_BUNDLE_BIN_SLOT {
                    let rel = rel_u32 as usize;
                    if rel >= slot_len {
                        return Err(ArborError::InvalidData {
                            context: CTX,
                            reason: format!(
                                "bundle lut slot {rel} out of bounds for slot_len={slot_len}"
                            ),
                        });
                    }
                    accum_row_f32_dispatch(
                        group_bins,
                        group_counts,
                        rel,
                        ordered_gh,
                        $pos * k_outputs,
                        k_outputs,
                    );
                }
            }};
        }
        match col {
            BundledColumn::DenseU8 { bins } => {
                for (pos, &bb) in bins[start..end].iter().enumerate() {
                    scatter!(usize::from(bb), pos);
                }
            }
            BundledColumn::DenseU16 { bins } => {
                for (pos, &bb) in bins[start..end].iter().enumerate() {
                    scatter!(usize::from(bb), pos);
                }
            }
            BundledColumn::SparseU8 {
                row_indices, bins, ..
            } => {
                let mut sp = row_indices.partition_point(|&r| (r as usize) < start);
                while sp < row_indices.len() {
                    let r = row_indices[sp] as usize;
                    if r >= end {
                        break;
                    }
                    scatter!(usize::from(bins[sp]), r - start);
                    sp += 1;
                }
            }
            BundledColumn::SparseU16 {
                row_indices, bins, ..
            } => {
                let mut sp = row_indices.partition_point(|&r| (r as usize) < start);
                while sp < row_indices.len() {
                    let r = row_indices[sp] as usize;
                    if r >= end {
                        break;
                    }
                    scatter!(usize::from(bins[sp]), r - start);
                    sp += 1;
                }
            }
        }
        Ok(())
    }

    #[allow(clippy::too_many_arguments)]
    #[target_feature(enable = "avx2")]
    pub(super) fn accum_bundle_indexed_f32(
        col: &BundledColumn,
        indices: &[u32],
        indices_sorted: bool,
        ordered_gh: &[GradHess],
        k_outputs: usize,
        lut: &[u32],
        slot_len: usize,
        group_bins: &mut [HistBin],
        group_counts: &mut [u32],
    ) -> Result<()> {
        const CTX: &str = "accum_vector_bundle_raw_indexed";
        group_bins[..slot_len * k_outputs].fill(HistBin::zero());
        group_counts[..slot_len].fill(0);
        if indices.is_empty() {
            return Ok(());
        }
        let num_rows = col.num_rows();
        macro_rules! scatter {
            ($bb:expr, $pos:expr) => {{
                let bb = $bb;
                let Some(&rel_u32) = lut.get(bb) else {
                    return Err(ArborError::InvalidData {
                        context: CTX,
                        reason: format!("bundle bin {bb} out of bounds for lut len {}", lut.len()),
                    });
                };
                if rel_u32 != INACTIVE_BUNDLE_BIN_SLOT {
                    let rel = rel_u32 as usize;
                    if rel >= slot_len {
                        return Err(ArborError::InvalidData {
                            context: CTX,
                            reason: format!(
                                "bundle lut slot {rel} out of bounds for slot_len={slot_len}"
                            ),
                        });
                    }
                    accum_row_f32_dispatch(
                        group_bins,
                        group_counts,
                        rel,
                        ordered_gh,
                        $pos * k_outputs,
                        k_outputs,
                    );
                }
            }};
        }
        match col {
            BundledColumn::DenseU8 { bins } => {
                for (pos, &r_u32) in indices.iter().enumerate() {
                    let r = r_u32 as usize;
                    if r >= num_rows {
                        return Err(oob_row_error(CTX, r_u32, num_rows));
                    }
                    scatter!(usize::from(bins[r]), pos);
                }
            }
            BundledColumn::DenseU16 { bins } => {
                for (pos, &r_u32) in indices.iter().enumerate() {
                    let r = r_u32 as usize;
                    if r >= num_rows {
                        return Err(oob_row_error(CTX, r_u32, num_rows));
                    }
                    scatter!(usize::from(bins[r]), pos);
                }
            }
            BundledColumn::SparseU8 {
                row_indices, bins, ..
            } => {
                if indices_sorted {
                    let first_r = indices[0] as usize;
                    let mut sp = row_indices.partition_point(|&sr| (sr as usize) < first_r);
                    for (pos, &r_u32) in indices.iter().enumerate() {
                        let r = r_u32 as usize;
                        if r >= num_rows {
                            return Err(oob_row_error(CTX, r_u32, num_rows));
                        }
                        if sp < row_indices.len() && (row_indices[sp] as usize) < r {
                            let next = sp + 1;
                            if next < row_indices.len() && (row_indices[next] as usize) < r {
                                sp += row_indices[sp..].partition_point(|&sr| (sr as usize) < r);
                            } else {
                                sp = next;
                            }
                        }
                        if sp < row_indices.len() && (row_indices[sp] as usize) == r {
                            scatter!(usize::from(bins[sp]), pos);
                            sp += 1;
                        }
                    }
                } else {
                    for (pos, &r_u32) in indices.iter().enumerate() {
                        if (r_u32 as usize) >= num_rows {
                            return Err(oob_row_error(CTX, r_u32, num_rows));
                        }
                        if let Ok(sp) = row_indices.binary_search(&r_u32) {
                            scatter!(usize::from(bins[sp]), pos);
                        }
                    }
                }
            }
            BundledColumn::SparseU16 {
                row_indices, bins, ..
            } => {
                if indices_sorted {
                    let first_r = indices[0] as usize;
                    let mut sp = row_indices.partition_point(|&sr| (sr as usize) < first_r);
                    for (pos, &r_u32) in indices.iter().enumerate() {
                        let r = r_u32 as usize;
                        if r >= num_rows {
                            return Err(oob_row_error(CTX, r_u32, num_rows));
                        }
                        if sp < row_indices.len() && (row_indices[sp] as usize) < r {
                            let next = sp + 1;
                            if next < row_indices.len() && (row_indices[next] as usize) < r {
                                sp += row_indices[sp..].partition_point(|&sr| (sr as usize) < r);
                            } else {
                                sp = next;
                            }
                        }
                        if sp < row_indices.len() && (row_indices[sp] as usize) == r {
                            scatter!(usize::from(bins[sp]), pos);
                            sp += 1;
                        }
                    }
                } else {
                    for (pos, &r_u32) in indices.iter().enumerate() {
                        if (r_u32 as usize) >= num_rows {
                            return Err(oob_row_error(CTX, r_u32, num_rows));
                        }
                        if let Ok(sp) = row_indices.binary_search(&r_u32) {
                            scatter!(usize::from(bins[sp]), pos);
                        }
                    }
                }
            }
        }
        Ok(())
    }

    // ---- Merge (AVX2) ----

    #[target_feature(enable = "avx2")]
    pub(super) fn merge_in_place(
        dst_bins: &mut [HistBin],
        dst_counts: &mut [u32],
        src_bins: &[HistBin],
        src_counts: &[u32],
        nb: usize,
        k_outputs: usize,
    ) -> Result<()> {
        const CTX: &str = "merge_vector_histograms_in_place";
        for b in 0..nb {
            if dst_counts[b].checked_add(src_counts[b]).is_none() {
                return Err(count_overflow_error(CTX, b, dst_counts[b], src_counts[b]));
            }
        }
        let (dc_8, dc_rem) = dst_counts[..nb].as_chunks_mut::<8>();
        let (sc_8, sc_rem) = src_counts[..nb].as_chunks::<8>();
        for (d, s) in dc_8.iter_mut().zip(sc_8.iter()) {
            store_u32x8(d, _mm256_add_epi32(load_u32x8(d), load_u32x8(s)));
        }
        for (d, &s) in dc_rem.iter_mut().zip(sc_rem.iter()) {
            *d += s;
        }
        let total = nb * k_outputs;
        let mut i = 0usize;
        while i + 2 <= total {
            let sum = _mm256_add_pd(load_hist_2(dst_bins, i), load_hist_2(src_bins, i));
            store_hist_2(dst_bins, i, sum);
            i += 2;
        }
        if i < total {
            let sum = _mm_add_pd(load_hist_1(&dst_bins[i]), load_hist_1(&src_bins[i]));
            store_hist_1(&mut dst_bins[i], sum);
        }
        Ok(())
    }

    // ---- Guarded Subtraction (AVX2) ----

    #[inline]
    #[target_feature(enable = "avx2")]
    fn subtract_4_channels_checked(
        parent: &[HistBin],
        built: &[HistBin],
        off: usize,
        out: &mut [HistBin],
        out_off: usize,
    ) -> bool {
        let p01 = load_hist_2(parent, off);
        let p23 = load_hist_2(parent, off + 2);
        let b01 = load_hist_2(built, off);
        let b23 = load_hist_2(built, off + 2);
        let d01 = _mm256_sub_pd(p01, b01);
        let d23 = _mm256_sub_pd(p23, b23);
        let (pg, ph) = deinterleave_4_hist(p01, p23);
        let (bg, _bh) = deinterleave_4_hist(b01, b23);
        let (dg, dh) = deinterleave_4_hist(d01, d23);
        let ok = fast_cancel_ok_4(pg, ph, bg, dg, dh);
        if ok != 0x0F {
            let mut d_arr = [HistBin::zero(); 4];
            store_hist_2(&mut d_arr, 0, d01);
            store_hist_2(&mut d_arr, 2, d23);
            for lane in 0..4 {
                if ((ok >> lane) & 1) == 0
                    && check_bin_cancellation_exact(
                        parent[off + lane],
                        built[off + lane],
                        d_arr[lane],
                    )
                {
                    return false;
                }
            }
        }
        store_hist_2(out, out_off, d01);
        store_hist_2(out, out_off + 2, d23);
        true
    }

    #[inline]
    #[target_feature(enable = "avx2")]
    fn subtract_4_channels_in_place_checked(
        parent_io: &mut [HistBin],
        built: &[HistBin],
        off: usize,
    ) -> bool {
        let p01 = load_hist_2(parent_io, off);
        let p23 = load_hist_2(parent_io, off + 2);
        let b01 = load_hist_2(built, off);
        let b23 = load_hist_2(built, off + 2);
        let d01 = _mm256_sub_pd(p01, b01);
        let d23 = _mm256_sub_pd(p23, b23);
        let (pg, ph) = deinterleave_4_hist(p01, p23);
        let (bg, _bh) = deinterleave_4_hist(b01, b23);
        let (dg, dh) = deinterleave_4_hist(d01, d23);
        let ok = fast_cancel_ok_4(pg, ph, bg, dg, dh);
        if ok != 0x0F {
            let mut d_arr = [HistBin::zero(); 4];
            store_hist_2(&mut d_arr, 0, d01);
            store_hist_2(&mut d_arr, 2, d23);
            for lane in 0..4 {
                if ((ok >> lane) & 1) == 0
                    && check_bin_cancellation_exact(
                        parent_io[off + lane],
                        built[off + lane],
                        d_arr[lane],
                    )
                {
                    return false;
                }
            }
        }
        store_hist_2(parent_io, off, d01);
        store_hist_2(parent_io, off + 2, d23);
        true
    }

    #[allow(clippy::too_many_arguments)]
    #[target_feature(enable = "avx2")]
    pub(super) fn subtract_out_of_place(
        parent_bins: &[HistBin],
        parent_counts: &[u32],
        built_bins: &[HistBin],
        built_counts: &[u32],
        nb: usize,
        k_outputs: usize,
        out_bins: &mut [HistBin],
        out_counts: &mut [u32],
    ) -> SubtractionStatus {
        let z256 = _mm256_setzero_pd();
        let z128 = _mm_setzero_pd();
        for b in 0..nb {
            let Some(dc) = parent_counts[b].checked_sub(built_counts[b]) else {
                return SubtractionStatus::NeedsRecompute;
            };
            out_counts[b] = dc;
            let off = b * k_outputs;
            if dc == 0 {
                let mut k = 0usize;
                while k + 2 <= k_outputs {
                    store_hist_2(out_bins, off + k, z256);
                    k += 2;
                }
                if k < k_outputs {
                    store_hist_1(&mut out_bins[off + k], z128);
                }
            } else {
                let mut k = 0usize;
                while k + 4 <= k_outputs {
                    if !subtract_4_channels_checked(
                        parent_bins,
                        built_bins,
                        off + k,
                        out_bins,
                        off + k,
                    ) {
                        return SubtractionStatus::NeedsRecompute;
                    }
                    k += 4;
                }
                while k < k_outputs {
                    let p_bk = parent_bins[off + k];
                    let b_bk = built_bins[off + k];
                    let diff = HistBin::subtract(p_bk, b_bk);
                    if super::check_bin_cancellation(p_bk, b_bk, diff) {
                        return SubtractionStatus::NeedsRecompute;
                    }
                    out_bins[off + k] = diff;
                    k += 1;
                }
            }
        }
        SubtractionStatus::Exact
    }

    #[target_feature(enable = "avx2")]
    pub(super) fn subtract_in_place(
        parent_io_bins: &mut [HistBin],
        parent_io_counts: &mut [u32],
        built_bins: &[HistBin],
        built_counts: &[u32],
        nb: usize,
        k_outputs: usize,
    ) -> SubtractionStatus {
        let z256 = _mm256_setzero_pd();
        let z128 = _mm_setzero_pd();
        for b in 0..nb {
            let Some(dc) = parent_io_counts[b].checked_sub(built_counts[b]) else {
                return SubtractionStatus::NeedsRecompute;
            };
            parent_io_counts[b] = dc;
            let off = b * k_outputs;
            if dc == 0 {
                let mut k = 0usize;
                while k + 2 <= k_outputs {
                    store_hist_2(parent_io_bins, off + k, z256);
                    k += 2;
                }
                if k < k_outputs {
                    store_hist_1(&mut parent_io_bins[off + k], z128);
                }
            } else {
                let mut k = 0usize;
                while k + 4 <= k_outputs {
                    if !subtract_4_channels_in_place_checked(parent_io_bins, built_bins, off + k) {
                        return SubtractionStatus::NeedsRecompute;
                    }
                    k += 4;
                }
                while k < k_outputs {
                    let p_bk = parent_io_bins[off + k];
                    let b_bk = built_bins[off + k];
                    let diff = HistBin::subtract(p_bk, b_bk);
                    if super::check_bin_cancellation(p_bk, b_bk, diff) {
                        return SubtractionStatus::NeedsRecompute;
                    }
                    parent_io_bins[off + k] = diff;
                    k += 1;
                }
            }
        }
        SubtractionStatus::Exact
    }

    // ---- AVX2 Zero-FMA Unconstrained Numerical Split Scan ----

    /// Evaluates 4 active lanes `(gl, hl, gr, hr, p_gain)` in zero-FMA AVX2, returning
    /// `(valid_mask_4bit, dg_array)`.
    #[inline]
    #[target_feature(enable = "avx2")]
    #[allow(clippy::too_many_arguments)]
    fn eval_4_lanes_gain(
        gl: __m256d,
        hl: __m256d,
        gr: __m256d,
        hr: __m256d,
        p_gain: __m256d,
        active_mask: i32,
        min_child_weight: f64,
        reg_lambda: f64,
    ) -> (i32, [f64; 4]) {
        let sign_mask = _mm256_set1_pd(-0.0);
        let inf = _mm256_set1_pd(f64::INFINITY);
        let zero = _mm256_setzero_pd();
        let min_w = _mm256_set1_pd(min_child_weight);
        let lam = _mm256_set1_pd(reg_lambda);

        let fin_l = _mm256_and_pd(
            _mm256_cmp_pd::<_CMP_LT_OQ>(_mm256_andnot_pd(sign_mask, gl), inf),
            _mm256_cmp_pd::<_CMP_LT_OQ>(_mm256_andnot_pd(sign_mask, hl), inf),
        );
        let fin_r = _mm256_and_pd(
            _mm256_cmp_pd::<_CMP_LT_OQ>(_mm256_andnot_pd(sign_mask, gr), inf),
            _mm256_cmp_pd::<_CMP_LT_OQ>(_mm256_andnot_pd(sign_mask, hr), inf),
        );
        let h_ok = _mm256_and_pd(
            _mm256_and_pd(
                _mm256_cmp_pd::<_CMP_GT_OQ>(hl, zero),
                _mm256_cmp_pd::<_CMP_GT_OQ>(hr, zero),
            ),
            _mm256_and_pd(
                _mm256_cmp_pd::<_CMP_GE_OQ>(hl, min_w),
                _mm256_cmp_pd::<_CMP_GE_OQ>(hr, min_w),
            ),
        );
        let dl = _mm256_add_pd(hl, lam);
        let dr = _mm256_add_pd(hr, lam);
        let d_ok = _mm256_and_pd(
            _mm256_cmp_pd::<_CMP_GT_OQ>(dl, zero),
            _mm256_cmp_pd::<_CMP_GT_OQ>(dr, zero),
        );
        let valid_v = _mm256_and_pd(_mm256_and_pd(fin_l, fin_r), _mm256_and_pd(h_ok, d_ok));
        let mut valid_mask = _mm256_movemask_pd(valid_v) & active_mask;
        if valid_mask == 0 {
            return (0, [0.0; 4]);
        }

        // Cold subnormal denominator guard (`dl < 1e-150 || dr < 1e-150`).
        let tiny = _mm256_set1_pd(1e-150);
        let tiny_mask = _mm256_movemask_pd(_mm256_or_pd(
            _mm256_cmp_pd::<_CMP_LT_OQ>(dl, tiny),
            _mm256_cmp_pd::<_CMP_LT_OQ>(dr, tiny),
        )) & valid_mask;
        if tiny_mask != 0 {
            let mut gl_a = [0.0; 4];
            let mut dl_a = [0.0; 4];
            let mut gr_a = [0.0; 4];
            let mut dr_a = [0.0; 4];
            store_f64x4(&mut gl_a, gl);
            store_f64x4(&mut dl_a, dl);
            store_f64x4(&mut gr_a, gr);
            store_f64x4(&mut dr_a, dr);
            for lane in 0..4 {
                if ((tiny_mask >> lane) & 1) != 0
                    && (!(-gl_a[lane] / dl_a[lane]).is_finite()
                        || !(-gr_a[lane] / dr_a[lane]).is_finite())
                {
                    valid_mask &= !(1 << lane);
                }
            }
            if valid_mask == 0 {
                return (0, [0.0; 4]);
            }
        }

        let lg = _mm256_div_pd(_mm256_mul_pd(gl, gl), dl);
        let rg = _mm256_div_pd(_mm256_mul_pd(gr, gr), dr);
        let dg = _mm256_sub_pd(_mm256_add_pd(lg, rg), p_gain);
        let mut dg_a = [0.0; 4];
        store_f64x4(&mut dg_a, dg);
        (valid_mask, dg_a)
    }

    /// Evaluates 4 channels `[k_base .. k_base + n_lanes]` with `2^20` cancellation guard & exact
    /// suffix fallback. Returns `(valid_mask, dg_array)`.
    #[inline]
    #[target_feature(enable = "avx2")]
    #[allow(clippy::too_many_arguments)]
    fn eval_4_channels_guarded(
        gl: __m256d,
        hl: __m256d,
        pg_sum: __m256d,
        ph_sum: __m256d,
        p_gain: __m256d,
        active_mask: i32,
        n_lanes: usize,
        hist: &[HistBin],
        counts: &[u32],
        k_outputs: usize,
        k_base: usize,
        right_start: usize,
        k_fin: usize,
        right_miss_off: Option<usize>,
        min_child_weight: f64,
        reg_lambda: f64,
    ) -> (i32, [f64; 4]) {
        let mut gr = _mm256_sub_pd(pg_sum, gl);
        let mut hr = _mm256_sub_pd(ph_sum, hl);
        let ok = fast_cancel_ok_4(pg_sum, ph_sum, gl, gr, hr);
        let bad = (!ok) & active_mask;
        if bad != 0 {
            let mut gl_a = [0.0; 4];
            let mut hl_a = [0.0; 4];
            let mut pg_a = [0.0; 4];
            let mut ph_a = [0.0; 4];
            let mut gr_a = [0.0; 4];
            let mut hr_a = [0.0; 4];
            store_f64x4(&mut gl_a, gl);
            store_f64x4(&mut hl_a, hl);
            store_f64x4(&mut pg_a, pg_sum);
            store_f64x4(&mut ph_a, ph_sum);
            store_f64x4(&mut gr_a, gr);
            store_f64x4(&mut hr_a, hr);
            let mut fixed_any = false;
            for lane in 0..n_lanes {
                if ((bad >> lane) & 1) != 0 {
                    let p_bin = HistBin {
                        sum_grad: pg_a[lane],
                        sum_hess: ph_a[lane],
                    };
                    let l_bin = HistBin {
                        sum_grad: gl_a[lane],
                        sum_hess: hl_a[lane],
                    };
                    let d_bin = HistBin {
                        sum_grad: gr_a[lane],
                        sum_hess: hr_a[lane],
                    };
                    if check_bin_cancellation_exact(p_bin, l_bin, d_bin) {
                        let k = k_base + lane;
                        let r_miss = right_miss_off.map(|mo| hist[mo + k]);
                        let exact = vector_right_sum_exact_suffix(
                            hist,
                            counts,
                            k_outputs,
                            k,
                            right_start,
                            k_fin,
                            r_miss,
                        );
                        gr_a[lane] = exact.sum_grad;
                        hr_a[lane] = exact.sum_hess;
                        fixed_any = true;
                    }
                }
            }
            if fixed_any {
                gr = load_f64x4(&gr_a);
                hr = load_f64x4(&hr_a);
            }
        }
        eval_4_lanes_gain(
            gl,
            hl,
            gr,
            hr,
            p_gain,
            active_mask,
            min_child_weight,
            reg_lambda,
        )
    }

    #[inline]
    #[target_feature(enable = "avx2")]
    fn load_hist_soa4_partial(slice: &[HistBin], off: usize, n_lanes: usize) -> (__m256d, __m256d) {
        if n_lanes == 4 {
            let lo = load_hist_2(slice, off);
            let hi = load_hist_2(slice, off + 2);
            deinterleave_4_hist(lo, hi)
        } else {
            let mut g = [0.0_f64; 4];
            let mut h = [0.0_f64; 4];
            for lane in 0..n_lanes {
                g[lane] = slice[off + lane].sum_grad;
                h[lane] = slice[off + lane].sum_hess;
            }
            (load_f64x4(&g), load_f64x4(&h))
        }
    }

    #[inline]
    #[target_feature(enable = "avx2")]
    fn load_f64_partial4(slice: &[f64], off: usize, n_lanes: usize) -> __m256d {
        let mut a = [0.0_f64; 4];
        a[..n_lanes].copy_from_slice(&slice[off..off + n_lanes]);
        load_f64x4(&a)
    }

    #[inline]
    fn sum_masked_4(
        mut acc: f64,
        valid_mask: i32,
        active_mask: i32,
        dg: &[f64; 4],
        n: usize,
    ) -> (f64, bool) {
        if valid_mask == active_mask {
            for &v in dg.iter().take(n) {
                acc += v;
            }
            (acc, n > 0)
        } else if valid_mask == 0 {
            (acc, false)
        } else {
            for (lane, &v) in dg.iter().enumerate().take(n) {
                if ((valid_mask >> lane) & 1) != 0 {
                    acc += v;
                }
            }
            (acc, true)
        }
    }

    #[allow(clippy::too_many_arguments)]
    #[target_feature(enable = "avx2")]
    fn scan_no_miss_k7(
        hist: &[HistBin],
        counts: &[u32],
        k_fin: usize,
        parent_sums: &[HistBin],
        parent_gains: &[f64],
        parent_count: u32,
        gain_threshold: f64,
        eff_min_samples: u32,
        min_child_weight: f64,
        reg_lambda: f64,
    ) -> Option<VectorUnconstrainedSplitWinner> {
        let (pg0, ph0) = load_hist_soa4_partial(parent_sums, 0, 4);
        let (pg1, ph1) = load_hist_soa4_partial(parent_sums, 4, 3);
        let p_gain0 = load_f64_partial4(parent_gains, 0, 4);
        let p_gain1 = load_f64_partial4(parent_gains, 4, 3);

        let mut gl0 = _mm256_setzero_pd();
        let mut hl0 = _mm256_setzero_pd();
        let mut gl1 = _mm256_setzero_pd();
        let mut hl1 = _mm256_setzero_pd();
        let mut fin_l_cnt = 0u32;
        let mut best_gain = gain_threshold;
        let mut best: Option<VectorUnconstrainedSplitWinner> = None;

        for (t, &c) in counts.iter().enumerate().take(k_fin.saturating_sub(1)) {
            if c == 0 {
                continue;
            }
            let bo = t * 7;
            let (bg0, bh0) = load_hist_soa4_partial(hist, bo, 4);
            let (bg1, bh1) = load_hist_soa4_partial(hist, bo + 4, 3);
            gl0 = _mm256_add_pd(gl0, bg0);
            hl0 = _mm256_add_pd(hl0, bh0);
            gl1 = _mm256_add_pd(gl1, bg1);
            hl1 = _mm256_add_pd(hl1, bh1);
            fin_l_cnt = fin_l_cnt.saturating_add(c);
            if fin_l_cnt < eff_min_samples {
                continue;
            }
            let Some(right_cnt) = parent_count.checked_sub(fin_l_cnt) else {
                break;
            };
            if right_cnt < eff_min_samples {
                break;
            }
            let (vm0, dg0) = eval_4_channels_guarded(
                gl0,
                hl0,
                pg0,
                ph0,
                p_gain0,
                0x0F,
                4,
                hist,
                counts,
                7,
                0,
                t + 1,
                k_fin,
                None,
                min_child_weight,
                reg_lambda,
            );
            let (vm1, dg1) = eval_4_channels_guarded(
                gl1,
                hl1,
                pg1,
                ph1,
                p_gain1,
                0x07,
                3,
                hist,
                counts,
                7,
                4,
                t + 1,
                k_fin,
                None,
                min_child_weight,
                reg_lambda,
            );
            let (acc, a0) = sum_masked_4(0.0, vm0, 0x0F, &dg0, 4);
            let (total_gain, a1) = sum_masked_4(acc, vm1, 0x07, &dg1, 3);
            if (a0 || a1) && total_gain.is_finite() && total_gain > best_gain {
                best_gain = total_gain;
                best = Some(VectorUnconstrainedSplitWinner {
                    gain: total_gain,
                    threshold_bin: t as u16,
                    default_left: fin_l_cnt >= right_cnt,
                    left_count: fin_l_cnt,
                    right_count: right_cnt,
                });
            }
        }
        best
    }

    #[allow(clippy::too_many_arguments)]
    #[target_feature(enable = "avx2")]
    fn scan_no_miss_k2(
        hist: &[HistBin],
        counts: &[u32],
        k_fin: usize,
        parent_sums: &[HistBin],
        parent_gains: &[f64],
        parent_count: u32,
        gain_threshold: f64,
        eff_min_samples: u32,
        min_child_weight: f64,
        reg_lambda: f64,
    ) -> Option<VectorUnconstrainedSplitWinner> {
        let pg_rep = load_f64x4(&[
            parent_sums[0].sum_grad,
            parent_sums[1].sum_grad,
            parent_sums[0].sum_grad,
            parent_sums[1].sum_grad,
        ]);
        let ph_rep = load_f64x4(&[
            parent_sums[0].sum_hess,
            parent_sums[1].sum_hess,
            parent_sums[0].sum_hess,
            parent_sums[1].sum_hess,
        ]);
        let p_gain_rep = load_f64x4(&[
            parent_gains[0],
            parent_gains[1],
            parent_gains[0],
            parent_gains[1],
        ]);

        let mut l0 = HistBin::zero();
        let mut l1 = HistBin::zero();
        let mut fin_l_cnt = 0u32;
        let mut best_gain = gain_threshold;
        let mut best: Option<VectorUnconstrainedSplitWinner> = None;

        // Pack 2 candidate bins (2 channels each = 4 f64 lanes) per YMM evaluation.
        let mut b_len = 0usize;
        let mut b_t = [0usize; 2];
        let mut b_lc = [0u32; 2];
        let mut b_rc = [0u32; 2];
        let mut b_gl = [0.0_f64; 4];
        let mut b_hl = [0.0_f64; 4];

        let mut flush = |cnt: usize,
                         b_t: &[usize; 2],
                         b_lc: &[u32; 2],
                         b_rc: &[u32; 2],
                         b_gl: &[f64; 4],
                         b_hl: &[f64; 4]| {
            let gl = load_f64x4(b_gl);
            let hl = load_f64x4(b_hl);
            let mut gr = _mm256_sub_pd(pg_rep, gl);
            let mut hr = _mm256_sub_pd(ph_rep, hl);
            let active = if cnt == 2 { 0x0F } else { 0x03 };
            let ok = fast_cancel_ok_4(pg_rep, ph_rep, gl, gr, hr);
            let bad = (!ok) & active;
            if bad != 0 {
                let mut gr_a = [0.0; 4];
                let mut hr_a = [0.0; 4];
                store_f64x4(&mut gr_a, gr);
                store_f64x4(&mut hr_a, hr);
                let mut fixed = false;
                for (slot, &t_slot) in b_t.iter().enumerate().take(cnt) {
                    for (ch, &p_ch) in parent_sums.iter().enumerate().take(2) {
                        let lane = slot * 2 + ch;
                        if ((bad >> lane) & 1) != 0 {
                            let d_bin = HistBin {
                                sum_grad: gr_a[lane],
                                sum_hess: hr_a[lane],
                            };
                            let l_bin = HistBin {
                                sum_grad: b_gl[lane],
                                sum_hess: b_hl[lane],
                            };
                            if check_bin_cancellation_exact(p_ch, l_bin, d_bin) {
                                let exact = vector_right_sum_exact_suffix(
                                    hist,
                                    counts,
                                    2,
                                    ch,
                                    t_slot + 1,
                                    k_fin,
                                    None,
                                );
                                gr_a[lane] = exact.sum_grad;
                                hr_a[lane] = exact.sum_hess;
                                fixed = true;
                            }
                        }
                    }
                }
                if fixed {
                    gr = load_f64x4(&gr_a);
                    hr = load_f64x4(&hr_a);
                }
            }
            let (vm, dg) = eval_4_lanes_gain(
                gl,
                hl,
                gr,
                hr,
                p_gain_rep,
                active,
                min_child_weight,
                reg_lambda,
            );
            for slot in 0..cnt {
                let m = (vm >> (slot * 2)) & 0x03;
                if m == 0 {
                    continue;
                }
                let mut g = 0.0_f64;
                if (m & 1) != 0 {
                    g += dg[slot * 2];
                }
                if (m & 2) != 0 {
                    g += dg[slot * 2 + 1];
                }
                if g.is_finite() && g > best_gain {
                    best_gain = g;
                    best = Some(VectorUnconstrainedSplitWinner {
                        gain: g,
                        threshold_bin: b_t[slot] as u16,
                        default_left: b_lc[slot] >= b_rc[slot],
                        left_count: b_lc[slot],
                        right_count: b_rc[slot],
                    });
                }
            }
        };

        for (t, &c) in counts.iter().enumerate().take(k_fin.saturating_sub(1)) {
            if c == 0 {
                continue;
            }
            l0.add_assign(hist[t * 2]);
            l1.add_assign(hist[t * 2 + 1]);
            fin_l_cnt = fin_l_cnt.saturating_add(c);
            if fin_l_cnt < eff_min_samples {
                continue;
            }
            let Some(right_cnt) = parent_count.checked_sub(fin_l_cnt) else {
                break;
            };
            if right_cnt < eff_min_samples {
                break;
            }
            b_t[b_len] = t;
            b_lc[b_len] = fin_l_cnt;
            b_rc[b_len] = right_cnt;
            b_gl[b_len * 2] = l0.sum_grad;
            b_hl[b_len * 2] = l0.sum_hess;
            b_gl[b_len * 2 + 1] = l1.sum_grad;
            b_hl[b_len * 2 + 1] = l1.sum_hess;
            b_len += 1;
            if b_len == 2 {
                flush(2, &b_t, &b_lc, &b_rc, &b_gl, &b_hl);
                b_len = 0;
            }
        }
        if b_len > 0 {
            flush(b_len, &b_t, &b_lc, &b_rc, &b_gl, &b_hl);
        }
        best
    }

    #[allow(clippy::too_many_arguments)]
    #[target_feature(enable = "avx2")]
    fn scan_no_miss_k3_or_k4(
        hist: &[HistBin],
        counts: &[u32],
        k_fin: usize,
        k_outputs: usize,
        parent_sums: &[HistBin],
        parent_gains: &[f64],
        parent_count: u32,
        gain_threshold: f64,
        eff_min_samples: u32,
        min_child_weight: f64,
        reg_lambda: f64,
    ) -> Option<VectorUnconstrainedSplitWinner> {
        let active = if k_outputs == 4 { 0x0F } else { 0x07 };
        let (pg, ph) = load_hist_soa4_partial(parent_sums, 0, k_outputs);
        let p_gain = load_f64_partial4(parent_gains, 0, k_outputs);
        let mut gl = _mm256_setzero_pd();
        let mut hl = _mm256_setzero_pd();
        let mut fin_l_cnt = 0u32;
        let mut best_gain = gain_threshold;
        let mut best: Option<VectorUnconstrainedSplitWinner> = None;

        for (t, &c) in counts.iter().enumerate().take(k_fin.saturating_sub(1)) {
            if c == 0 {
                continue;
            }
            let (bg, bh) = load_hist_soa4_partial(hist, t * k_outputs, k_outputs);
            gl = _mm256_add_pd(gl, bg);
            hl = _mm256_add_pd(hl, bh);
            fin_l_cnt = fin_l_cnt.saturating_add(c);
            if fin_l_cnt < eff_min_samples {
                continue;
            }
            let Some(right_cnt) = parent_count.checked_sub(fin_l_cnt) else {
                break;
            };
            if right_cnt < eff_min_samples {
                break;
            }
            let (vm, dg) = eval_4_channels_guarded(
                gl,
                hl,
                pg,
                ph,
                p_gain,
                active,
                k_outputs,
                hist,
                counts,
                k_outputs,
                0,
                t + 1,
                k_fin,
                None,
                min_child_weight,
                reg_lambda,
            );
            let (total_gain, any) = sum_masked_4(0.0, vm, active, &dg, k_outputs);
            if any && total_gain.is_finite() && total_gain > best_gain {
                best_gain = total_gain;
                best = Some(VectorUnconstrainedSplitWinner {
                    gain: total_gain,
                    threshold_bin: t as u16,
                    default_left: fin_l_cnt >= right_cnt,
                    left_count: fin_l_cnt,
                    right_count: right_cnt,
                });
            }
        }
        best
    }

    #[allow(clippy::too_many_arguments)]
    #[target_feature(enable = "avx2")]
    pub(super) fn scan_unconstrained(
        hist: &[HistBin],
        counts: &[u32],
        nb: usize,
        k_fin: usize,
        has_missing: bool,
        k_outputs: usize,
        parent_sums: &[HistBin],
        parent_gains: &[f64],
        parent_count: u32,
        gain_threshold: f64,
        min_child_samples: u32,
        min_child_weight: f64,
        reg_lambda: f64,
    ) -> Option<VectorUnconstrainedSplitWinner> {
        let eff_min_samples = min_child_samples.max(1);
        if nb <= 1
            || k_fin == 0
            || k_fin > usize::from(u16::MAX) + 1
            || parent_count < eff_min_samples.saturating_mul(2)
        {
            return None;
        }
        let (miss_offset, miss_cnt) = if has_missing {
            let mb = nb - 1;
            (Some(mb * k_outputs), counts[mb])
        } else {
            (None, 0)
        };

        if miss_cnt == 0 {
            match k_outputs {
                2 => {
                    return scan_no_miss_k2(
                        hist,
                        counts,
                        k_fin,
                        parent_sums,
                        parent_gains,
                        parent_count,
                        gain_threshold,
                        eff_min_samples,
                        min_child_weight,
                        reg_lambda,
                    );
                }
                3 | 4 => {
                    return scan_no_miss_k3_or_k4(
                        hist,
                        counts,
                        k_fin,
                        k_outputs,
                        parent_sums,
                        parent_gains,
                        parent_count,
                        gain_threshold,
                        eff_min_samples,
                        min_child_weight,
                        reg_lambda,
                    );
                }
                7 => {
                    return scan_no_miss_k7(
                        hist,
                        counts,
                        k_fin,
                        parent_sums,
                        parent_gains,
                        parent_count,
                        gain_threshold,
                        eff_min_samples,
                        min_child_weight,
                        reg_lambda,
                    );
                }
                _ => {}
            }
        }

        // General AVX2 scanner handling BOTH `miss_cnt == 0` (arbitrary `K`) and `miss_cnt > 0`
        // (including `18% NaN` + `{all finite} vs {NaN}` boundary) in 4-channel YMM chunks.
        if k_outputs > 32 {
            return super::scan_vector_unconstrained_numerical_split_scalar(
                hist,
                counts,
                nb,
                k_fin,
                has_missing,
                k_outputs,
                parent_sums,
                parent_gains,
                parent_count,
                gain_threshold,
                min_child_samples,
                min_child_weight,
                reg_lambda,
            );
        }

        let total_fin_cnt = parent_count.saturating_sub(miss_cnt);
        let mut left_sums = [HistBin::zero(); 32];
        let mut best_gain = gain_threshold;
        let mut best: Option<VectorUnconstrainedSplitWinner> = None;

        let eval_cand = |best: &mut Option<VectorUnconstrainedSplitWinner>,
                         best_gain: &mut f64,
                         threshold_bin: u16,
                         default_left: bool,
                         left_cnt: u32,
                         right_cnt: u32,
                         left_sums: &[HistBin; 32],
                         add_miss_left: bool,
                         right_start: usize,
                         right_has_miss: bool| {
            if left_cnt < eff_min_samples || right_cnt < eff_min_samples {
                return;
            }
            let mut total_gain = 0.0_f64;
            let mut any_valid = false;
            let mut k_base = 0usize;
            while k_base < k_outputs {
                let n = (k_outputs - k_base).min(4);
                let active = (1i32 << n) - 1;
                let (mut gl, mut hl) = load_hist_soa4_partial(left_sums, k_base, n);
                if add_miss_left && let Some(mo) = miss_offset {
                    let (mg, mh) = load_hist_soa4_partial(hist, mo + k_base, n);
                    gl = _mm256_add_pd(gl, mg);
                    hl = _mm256_add_pd(hl, mh);
                }
                let p_gain = load_f64_partial4(parent_gains, k_base, n);
                let (vm, dg) = if right_start >= k_fin && right_has_miss {
                    let (gr, hr) = if let Some(mo) = miss_offset {
                        load_hist_soa4_partial(hist, mo + k_base, n)
                    } else {
                        (_mm256_setzero_pd(), _mm256_setzero_pd())
                    };
                    eval_4_lanes_gain(gl, hl, gr, hr, p_gain, active, min_child_weight, reg_lambda)
                } else {
                    let (pg, ph) = load_hist_soa4_partial(parent_sums, k_base, n);
                    let r_miss_off = if right_has_miss { miss_offset } else { None };
                    eval_4_channels_guarded(
                        gl,
                        hl,
                        pg,
                        ph,
                        p_gain,
                        active,
                        n,
                        hist,
                        counts,
                        k_outputs,
                        k_base,
                        right_start,
                        k_fin,
                        r_miss_off,
                        min_child_weight,
                        reg_lambda,
                    )
                };
                let (next_acc, any_c) = sum_masked_4(total_gain, vm, active, &dg, n);
                total_gain = next_acc;
                any_valid |= any_c;
                k_base += n;
            }
            if any_valid && total_gain.is_finite() && total_gain > *best_gain {
                *best_gain = total_gain;
                *best = Some(VectorUnconstrainedSplitWinner {
                    gain: total_gain,
                    threshold_bin,
                    default_left,
                    left_count: left_cnt,
                    right_count: right_cnt,
                });
            }
        };

        let mut fin_l_cnt = 0u32;
        if miss_cnt == 0 {
            for (t, &c) in counts.iter().enumerate().take(k_fin.saturating_sub(1)) {
                if c == 0 {
                    continue;
                }
                let bo = t * k_outputs;
                let mut k = 0usize;
                while k + 2 <= k_outputs {
                    let s = _mm256_add_pd(load_hist_2(&left_sums, k), load_hist_2(hist, bo + k));
                    store_hist_2(&mut left_sums, k, s);
                    k += 2;
                }
                if k < k_outputs {
                    left_sums[k].add_assign(hist[bo + k]);
                }
                fin_l_cnt = fin_l_cnt.saturating_add(c);
                if fin_l_cnt < eff_min_samples {
                    continue;
                }
                let Some(right_cnt) = parent_count.checked_sub(fin_l_cnt) else {
                    break;
                };
                if right_cnt < eff_min_samples {
                    break;
                }
                eval_cand(
                    &mut best,
                    &mut best_gain,
                    t as u16,
                    fin_l_cnt >= right_cnt,
                    fin_l_cnt,
                    right_cnt,
                    &left_sums,
                    false,
                    t + 1,
                    false,
                );
            }
        } else {
            for (t, &c) in counts.iter().enumerate().take(k_fin.saturating_sub(1)) {
                if c == 0 {
                    continue;
                }
                let bo = t * k_outputs;
                let mut k = 0usize;
                while k + 2 <= k_outputs {
                    let s = _mm256_add_pd(load_hist_2(&left_sums, k), load_hist_2(hist, bo + k));
                    store_hist_2(&mut left_sums, k, s);
                    k += 2;
                }
                if k < k_outputs {
                    left_sums[k].add_assign(hist[bo + k]);
                }
                fin_l_cnt = fin_l_cnt.saturating_add(c);
                if fin_l_cnt == 0 || fin_l_cnt >= total_fin_cnt {
                    continue;
                }
                let tb = t as u16;
                let left_cnt_dl = fin_l_cnt.saturating_add(miss_cnt);
                if let Some(right_cnt_dl) = parent_count.checked_sub(left_cnt_dl) {
                    eval_cand(
                        &mut best,
                        &mut best_gain,
                        tb,
                        true,
                        left_cnt_dl,
                        right_cnt_dl,
                        &left_sums,
                        true,
                        t + 1,
                        false,
                    );
                }
                if let Some(right_cnt_dr) = parent_count.checked_sub(fin_l_cnt) {
                    eval_cand(
                        &mut best,
                        &mut best_gain,
                        tb,
                        false,
                        fin_l_cnt,
                        right_cnt_dr,
                        &left_sums,
                        false,
                        t + 1,
                        true,
                    );
                }
            }
            if total_fin_cnt > 0 {
                let last_fin = k_fin - 1;
                if counts[last_fin] > 0 {
                    let bo = last_fin * k_outputs;
                    for k in 0..k_outputs {
                        left_sums[k].add_assign(hist[bo + k]);
                    }
                    fin_l_cnt = fin_l_cnt.saturating_add(counts[last_fin]);
                }
                if fin_l_cnt > 0 {
                    eval_cand(
                        &mut best,
                        &mut best_gain,
                        last_fin as u16,
                        false,
                        fin_l_cnt,
                        miss_cnt,
                        &left_sums,
                        false,
                        k_fin,
                        true,
                    );
                }
            }
        }
        best
    }

    // ---- AVX2 Oblivious Cell-Outer Gain Accumulator ----

    #[allow(clippy::too_many_arguments)]
    #[target_feature(enable = "avx2")]
    pub(super) fn accumulate_oblivious_cell_gains(
        c_bin: &[HistBin],
        c_cnt: &[u32],
        level_bin_cnt: &[u32],
        k_fin: usize,
        k_outputs: usize,
        cell_count: u32,
        parent_sums: &[HistBin],
        parent_gains: &[f64],
        min_child_samples: u32,
        min_child_weight: f64,
        reg_lambda: f64,
        bin_gains: &mut [f64],
        bin_split_any: &mut [u8],
    ) {
        let n_cuts = k_fin.saturating_sub(1);
        let eff_min_samples = min_child_samples.max(1);
        if n_cuts == 0 || cell_count < eff_min_samples.saturating_mul(2) {
            return;
        }
        if k_outputs == 1 {
            super::accumulate_oblivious_cell_unconstrained_gains_scalar(
                c_bin,
                c_cnt,
                level_bin_cnt,
                k_fin,
                1,
                cell_count,
                parent_sums,
                parent_gains,
                min_child_samples,
                min_child_weight,
                reg_lambda,
                bin_gains,
                bin_split_any,
            );
            return;
        }

        if k_outputs == 7 {
            let (pg0, ph0) = load_hist_soa4_partial(parent_sums, 0, 4);
            let (pg1, ph1) = load_hist_soa4_partial(parent_sums, 4, 3);
            let p_gain0 = load_f64_partial4(parent_gains, 0, 4);
            let p_gain1 = load_f64_partial4(parent_gains, 4, 3);
            let mut gl0 = _mm256_setzero_pd();
            let mut hl0 = _mm256_setzero_pd();
            let mut gl1 = _mm256_setzero_pd();
            let mut hl1 = _mm256_setzero_pd();
            let mut nl = 0u32;
            let mut prev_dg0 = [0.0_f64; 4];
            let mut prev_dg1 = [0.0_f64; 4];
            let mut prev_vm0 = 0i32;
            let mut prev_vm1 = 0i32;
            let mut have_cached = false;

            for t in 0..n_cuts {
                let cnt = c_cnt[t];
                if cnt > 0 {
                    nl = nl.saturating_add(cnt);
                    let bo = t * 7;
                    let (bg0, bh0) = load_hist_soa4_partial(c_bin, bo, 4);
                    let (bg1, bh1) = load_hist_soa4_partial(c_bin, bo + 4, 3);
                    gl0 = _mm256_add_pd(gl0, bg0);
                    hl0 = _mm256_add_pd(hl0, bh0);
                    gl1 = _mm256_add_pd(gl1, bg1);
                    hl1 = _mm256_add_pd(hl1, bh1);
                    have_cached = false;
                    if nl < eff_min_samples {
                        continue;
                    }
                    let Some(nr) = cell_count.checked_sub(nl) else {
                        break;
                    };
                    if nr < eff_min_samples {
                        break;
                    }
                } else {
                    if level_bin_cnt[t] == 0 || nl < eff_min_samples {
                        continue;
                    }
                    if have_cached {
                        if (prev_vm0 | prev_vm1) != 0 {
                            bin_split_any[t] = 1;
                            let (acc, _) = sum_masked_4(bin_gains[t], prev_vm0, 0x0F, &prev_dg0, 4);
                            let (acc, _) = sum_masked_4(acc, prev_vm1, 0x07, &prev_dg1, 3);
                            bin_gains[t] = acc;
                        }
                        continue;
                    }
                }

                let (vm0, dg0) = eval_4_channels_guarded(
                    gl0,
                    hl0,
                    pg0,
                    ph0,
                    p_gain0,
                    0x0F,
                    4,
                    c_bin,
                    c_cnt,
                    7,
                    0,
                    t + 1,
                    k_fin,
                    None,
                    min_child_weight,
                    reg_lambda,
                );
                let (vm1, dg1) = eval_4_channels_guarded(
                    gl1,
                    hl1,
                    pg1,
                    ph1,
                    p_gain1,
                    0x07,
                    3,
                    c_bin,
                    c_cnt,
                    7,
                    4,
                    t + 1,
                    k_fin,
                    None,
                    min_child_weight,
                    reg_lambda,
                );
                prev_dg0 = dg0;
                prev_dg1 = dg1;
                prev_vm0 = vm0;
                prev_vm1 = vm1;
                have_cached = true;
                if (vm0 | vm1) != 0 {
                    bin_split_any[t] = 1;
                    let (acc, _) = sum_masked_4(bin_gains[t], vm0, 0x0F, &dg0, 4);
                    let (acc, _) = sum_masked_4(acc, vm1, 0x07, &dg1, 3);
                    bin_gains[t] = acc;
                }
            }
            return;
        }

        // General AVX2 cell-outer loop: 4-channel YMM tiles in strict ascending `k_base` order.
        let mut k_base = 0usize;
        while k_base < k_outputs {
            let n = (k_outputs - k_base).min(4);
            let active = (1i32 << n) - 1;
            let (pg, ph) = load_hist_soa4_partial(parent_sums, k_base, n);
            let p_gain = load_f64_partial4(parent_gains, k_base, n);
            let mut gl = _mm256_setzero_pd();
            let mut hl = _mm256_setzero_pd();
            let mut nl = 0u32;
            let mut prev_dg = [0.0_f64; 4];
            let mut prev_vm = 0i32;
            let mut have_cached = false;

            for t in 0..n_cuts {
                let cnt = c_cnt[t];
                if cnt > 0 {
                    nl = nl.saturating_add(cnt);
                    let (bg, bh) = load_hist_soa4_partial(c_bin, t * k_outputs + k_base, n);
                    gl = _mm256_add_pd(gl, bg);
                    hl = _mm256_add_pd(hl, bh);
                    have_cached = false;
                    if nl < eff_min_samples {
                        continue;
                    }
                    let Some(nr) = cell_count.checked_sub(nl) else {
                        break;
                    };
                    if nr < eff_min_samples {
                        break;
                    }
                } else {
                    if level_bin_cnt[t] == 0 || nl < eff_min_samples {
                        continue;
                    }
                    if have_cached {
                        if prev_vm != 0 {
                            bin_split_any[t] = 1;
                            let (acc, _) = sum_masked_4(bin_gains[t], prev_vm, active, &prev_dg, n);
                            bin_gains[t] = acc;
                        }
                        continue;
                    }
                }

                let (vm, dg) = eval_4_channels_guarded(
                    gl,
                    hl,
                    pg,
                    ph,
                    p_gain,
                    active,
                    n,
                    c_bin,
                    c_cnt,
                    k_outputs,
                    k_base,
                    t + 1,
                    k_fin,
                    None,
                    min_child_weight,
                    reg_lambda,
                );
                prev_dg = dg;
                prev_vm = vm;
                have_cached = true;
                if vm != 0 {
                    bin_split_any[t] = 1;
                    let (acc, _) = sum_masked_4(bin_gains[t], vm, active, &dg, n);
                    bin_gains[t] = acc;
                }
            }
            k_base += n;
        }
    }

    /// Single 1..=4-channel YMM tile pass for oblivious cell-outer scanning with missing values.
    /// Also invoked by `simd_avx512` for `n <= 4` tail tiles (e.g. channels `16..20` of `K = 20`)
    /// to avoid half-empty 512-bit divides while preserving `0`-ULP parity.
    #[allow(clippy::too_many_arguments)]
    #[target_feature(enable = "avx2")]
    pub(super) fn accumulate_oblivious_cell_tile4_with_missing(
        c_bin: &[HistBin],
        c_cnt: &[u32],
        level_bin_cnt: &[u32],
        k_fin: usize,
        k_outputs: usize,
        k_base: usize,
        n: usize,
        cell_count: u32,
        c_miss_cnt: u32,
        parent_sums: &[HistBin],
        parent_gains: &[f64],
        eff_min_samples: u32,
        min_child_weight: f64,
        reg_lambda: f64,
        bin_gains_dl: &mut [f64],
        bin_split_any_dl: &mut [u8],
        bin_gains_dr: &mut [f64],
        bin_split_any_dr: &mut [u8],
    ) {
        let mb = k_fin;
        let n_cuts = k_fin - 1;
        let last_fin = k_fin - 1;
        let miss_base = mb * k_outputs;
        let active = (1i32 << n) - 1;
        let (pg, ph) = load_hist_soa4_partial(parent_sums, k_base, n);
        let p_gain = load_f64_partial4(parent_gains, k_base, n);
        let (mg, mh) = load_hist_soa4_partial(c_bin, miss_base + k_base, n);
        let mut gl = _mm256_setzero_pd();
        let mut hl = _mm256_setzero_pd();
        let mut fin_nl = 0u32;
        let mut exhausted_right = false;

        if c_miss_cnt == 0 {
            let mut prev_dg = [0.0_f64; 4];
            let mut prev_vm = 0i32;
            let mut have_cached = false;

            for t in 0..n_cuts {
                let cnt = c_cnt[t];
                if cnt > 0 {
                    fin_nl = fin_nl.saturating_add(cnt);
                    let (bg, bh) = load_hist_soa4_partial(c_bin, t * k_outputs + k_base, n);
                    gl = _mm256_add_pd(gl, bg);
                    hl = _mm256_add_pd(hl, bh);
                    have_cached = false;
                    if fin_nl < eff_min_samples {
                        continue;
                    }
                    let Some(nr) = cell_count.checked_sub(fin_nl) else {
                        exhausted_right = true;
                        break;
                    };
                    if nr < eff_min_samples {
                        exhausted_right = true;
                        break;
                    }
                } else {
                    if level_bin_cnt[t] == 0 || fin_nl < eff_min_samples {
                        continue;
                    }
                    if have_cached {
                        if prev_vm != 0 {
                            bin_split_any_dl[t] = 1;
                            bin_split_any_dr[t] = 1;
                            let (acc_dl, _) =
                                sum_masked_4(bin_gains_dl[t], prev_vm, active, &prev_dg, n);
                            let (acc_dr, _) =
                                sum_masked_4(bin_gains_dr[t], prev_vm, active, &prev_dg, n);
                            bin_gains_dl[t] = acc_dl;
                            bin_gains_dr[t] = acc_dr;
                        }
                        continue;
                    }
                }

                let (vm, dg) = eval_4_channels_guarded(
                    gl,
                    hl,
                    pg,
                    ph,
                    p_gain,
                    active,
                    n,
                    c_bin,
                    c_cnt,
                    k_outputs,
                    k_base,
                    t + 1,
                    k_fin,
                    None,
                    min_child_weight,
                    reg_lambda,
                );
                prev_dg = dg;
                prev_vm = vm;
                have_cached = true;
                if vm != 0 {
                    bin_split_any_dl[t] = 1;
                    bin_split_any_dr[t] = 1;
                    let (acc_dl, _) = sum_masked_4(bin_gains_dl[t], vm, active, &dg, n);
                    let (acc_dr, _) = sum_masked_4(bin_gains_dr[t], vm, active, &dg, n);
                    bin_gains_dl[t] = acc_dl;
                    bin_gains_dr[t] = acc_dr;
                }
            }
        } else {
            let mut prev_dg_dl = [0.0_f64; 4];
            let mut prev_vm_dl = 0i32;
            let mut have_cached_dl = false;
            let mut prev_dg_dr = [0.0_f64; 4];
            let mut prev_vm_dr = 0i32;
            let mut have_cached_dr = false;

            for t in 0..n_cuts {
                let cnt = c_cnt[t];
                if cnt > 0 {
                    fin_nl = fin_nl.saturating_add(cnt);
                    let (bg, bh) = load_hist_soa4_partial(c_bin, t * k_outputs + k_base, n);
                    gl = _mm256_add_pd(gl, bg);
                    hl = _mm256_add_pd(hl, bh);
                    have_cached_dl = false;
                    have_cached_dr = false;
                } else if level_bin_cnt[t] == 0 {
                    continue;
                }

                let Some(nr_dr) = cell_count.checked_sub(fin_nl) else {
                    exhausted_right = true;
                    break;
                };
                if nr_dr < eff_min_samples {
                    exhausted_right = true;
                    break;
                }

                let nl_dl = fin_nl.saturating_add(c_miss_cnt);
                if nl_dl >= eff_min_samples
                    && cell_count
                        .checked_sub(nl_dl)
                        .is_some_and(|nr_dl| nr_dl >= eff_min_samples)
                {
                    if have_cached_dl {
                        if prev_vm_dl != 0 {
                            bin_split_any_dl[t] = 1;
                            let (acc, _) =
                                sum_masked_4(bin_gains_dl[t], prev_vm_dl, active, &prev_dg_dl, n);
                            bin_gains_dl[t] = acc;
                        }
                    } else {
                        let (vm, dg) = eval_4_channels_guarded(
                            _mm256_add_pd(gl, mg),
                            _mm256_add_pd(hl, mh),
                            pg,
                            ph,
                            p_gain,
                            active,
                            n,
                            c_bin,
                            c_cnt,
                            k_outputs,
                            k_base,
                            t + 1,
                            k_fin,
                            None,
                            min_child_weight,
                            reg_lambda,
                        );
                        prev_dg_dl = dg;
                        prev_vm_dl = vm;
                        have_cached_dl = true;
                        if vm != 0 {
                            bin_split_any_dl[t] = 1;
                            let (acc, _) = sum_masked_4(bin_gains_dl[t], vm, active, &dg, n);
                            bin_gains_dl[t] = acc;
                        }
                    }
                }

                if fin_nl >= eff_min_samples {
                    if have_cached_dr {
                        if prev_vm_dr != 0 {
                            bin_split_any_dr[t] = 1;
                            let (acc, _) =
                                sum_masked_4(bin_gains_dr[t], prev_vm_dr, active, &prev_dg_dr, n);
                            bin_gains_dr[t] = acc;
                        }
                    } else {
                        let (vm, dg) = eval_4_channels_guarded(
                            gl,
                            hl,
                            pg,
                            ph,
                            p_gain,
                            active,
                            n,
                            c_bin,
                            c_cnt,
                            k_outputs,
                            k_base,
                            t + 1,
                            k_fin,
                            Some(miss_base),
                            min_child_weight,
                            reg_lambda,
                        );
                        prev_dg_dr = dg;
                        prev_vm_dr = vm;
                        have_cached_dr = true;
                        if vm != 0 {
                            bin_split_any_dr[t] = 1;
                            let (acc, _) = sum_masked_4(bin_gains_dr[t], vm, active, &dg, n);
                            bin_gains_dr[t] = acc;
                        }
                    }
                }
            }
        }

        if !exhausted_right {
            let cnt = c_cnt[last_fin];
            if cnt > 0 {
                fin_nl = fin_nl.saturating_add(cnt);
                let (bg, bh) = load_hist_soa4_partial(c_bin, last_fin * k_outputs + k_base, n);
                gl = _mm256_add_pd(gl, bg);
                hl = _mm256_add_pd(hl, bh);
            }
            if fin_nl >= eff_min_samples
                && cell_count
                    .checked_sub(fin_nl)
                    .is_some_and(|nr| nr >= eff_min_samples)
            {
                let (vm, dg) =
                    eval_4_lanes_gain(gl, hl, mg, mh, p_gain, active, min_child_weight, reg_lambda);
                if vm != 0 {
                    bin_split_any_dr[last_fin] = 1;
                    let (acc, _) = sum_masked_4(bin_gains_dr[last_fin], vm, active, &dg, n);
                    bin_gains_dr[last_fin] = acc;
                }
            }
        }
    }

    #[allow(clippy::too_many_arguments)]
    #[target_feature(enable = "avx2")]
    pub(super) fn accumulate_oblivious_cell_gains_with_missing(
        c_bin: &[HistBin],
        c_cnt: &[u32],
        level_bin_cnt: &[u32],
        k_fin: usize,
        k_outputs: usize,
        cell_count: u32,
        parent_sums: &[HistBin],
        parent_gains: &[f64],
        min_child_samples: u32,
        min_child_weight: f64,
        reg_lambda: f64,
        bin_gains_dl: &mut [f64],
        bin_split_any_dl: &mut [u8],
        bin_gains_dr: &mut [f64],
        bin_split_any_dr: &mut [u8],
    ) {
        let eff_min_samples = min_child_samples.max(1);
        if k_fin == 0 || cell_count < eff_min_samples.saturating_mul(2) {
            return;
        }
        let mb = k_fin;
        let c_miss_cnt = c_cnt[mb];
        let Some(c_fin_cnt) = cell_count.checked_sub(c_miss_cnt) else {
            return;
        };
        if c_fin_cnt < eff_min_samples {
            return;
        }
        if k_outputs == 1 {
            super::accumulate_oblivious_cell_unconstrained_gains_with_missing_scalar(
                c_bin,
                c_cnt,
                level_bin_cnt,
                k_fin,
                1,
                cell_count,
                parent_sums,
                parent_gains,
                min_child_samples,
                min_child_weight,
                reg_lambda,
                bin_gains_dl,
                bin_split_any_dl,
                bin_gains_dr,
                bin_split_any_dr,
            );
            return;
        }

        if k_outputs == 7 {
            let n_cuts = k_fin - 1;
            let last_fin = k_fin - 1;
            let miss_base = mb * 7;
            let (pg0, ph0) = load_hist_soa4_partial(parent_sums, 0, 4);
            let (pg1, ph1) = load_hist_soa4_partial(parent_sums, 4, 3);
            let p_gain0 = load_f64_partial4(parent_gains, 0, 4);
            let p_gain1 = load_f64_partial4(parent_gains, 4, 3);
            let (mg0, mh0) = load_hist_soa4_partial(c_bin, miss_base, 4);
            let (mg1, mh1) = load_hist_soa4_partial(c_bin, miss_base + 4, 3);
            let mut gl0 = _mm256_setzero_pd();
            let mut hl0 = _mm256_setzero_pd();
            let mut gl1 = _mm256_setzero_pd();
            let mut hl1 = _mm256_setzero_pd();
            let mut fin_nl = 0u32;
            let mut exhausted_right = false;

            if c_miss_cnt == 0 {
                let mut prev_dg0 = [0.0_f64; 4];
                let mut prev_dg1 = [0.0_f64; 4];
                let mut prev_vm0 = 0i32;
                let mut prev_vm1 = 0i32;
                let mut have_cached = false;

                for t in 0..n_cuts {
                    let cnt = c_cnt[t];
                    if cnt > 0 {
                        fin_nl = fin_nl.saturating_add(cnt);
                        let bo = t * 7;
                        let (bg0, bh0) = load_hist_soa4_partial(c_bin, bo, 4);
                        let (bg1, bh1) = load_hist_soa4_partial(c_bin, bo + 4, 3);
                        gl0 = _mm256_add_pd(gl0, bg0);
                        hl0 = _mm256_add_pd(hl0, bh0);
                        gl1 = _mm256_add_pd(gl1, bg1);
                        hl1 = _mm256_add_pd(hl1, bh1);
                        have_cached = false;
                        if fin_nl < eff_min_samples {
                            continue;
                        }
                        let Some(nr) = cell_count.checked_sub(fin_nl) else {
                            exhausted_right = true;
                            break;
                        };
                        if nr < eff_min_samples {
                            exhausted_right = true;
                            break;
                        }
                    } else {
                        if level_bin_cnt[t] == 0 || fin_nl < eff_min_samples {
                            continue;
                        }
                        if have_cached {
                            if (prev_vm0 | prev_vm1) != 0 {
                                bin_split_any_dl[t] = 1;
                                bin_split_any_dr[t] = 1;
                                let (acc_dl, _) =
                                    sum_masked_4(bin_gains_dl[t], prev_vm0, 0x0F, &prev_dg0, 4);
                                let (acc_dl, _) =
                                    sum_masked_4(acc_dl, prev_vm1, 0x07, &prev_dg1, 3);
                                let (acc_dr, _) =
                                    sum_masked_4(bin_gains_dr[t], prev_vm0, 0x0F, &prev_dg0, 4);
                                let (acc_dr, _) =
                                    sum_masked_4(acc_dr, prev_vm1, 0x07, &prev_dg1, 3);
                                bin_gains_dl[t] = acc_dl;
                                bin_gains_dr[t] = acc_dr;
                            }
                            continue;
                        }
                    }

                    let (vm0, dg0) = eval_4_channels_guarded(
                        gl0,
                        hl0,
                        pg0,
                        ph0,
                        p_gain0,
                        0x0F,
                        4,
                        c_bin,
                        c_cnt,
                        7,
                        0,
                        t + 1,
                        k_fin,
                        None,
                        min_child_weight,
                        reg_lambda,
                    );
                    let (vm1, dg1) = eval_4_channels_guarded(
                        gl1,
                        hl1,
                        pg1,
                        ph1,
                        p_gain1,
                        0x07,
                        3,
                        c_bin,
                        c_cnt,
                        7,
                        4,
                        t + 1,
                        k_fin,
                        None,
                        min_child_weight,
                        reg_lambda,
                    );
                    prev_dg0 = dg0;
                    prev_dg1 = dg1;
                    prev_vm0 = vm0;
                    prev_vm1 = vm1;
                    have_cached = true;
                    if (vm0 | vm1) != 0 {
                        bin_split_any_dl[t] = 1;
                        bin_split_any_dr[t] = 1;
                        let (acc_dl, _) = sum_masked_4(bin_gains_dl[t], vm0, 0x0F, &dg0, 4);
                        let (acc_dl, _) = sum_masked_4(acc_dl, vm1, 0x07, &dg1, 3);
                        let (acc_dr, _) = sum_masked_4(bin_gains_dr[t], vm0, 0x0F, &dg0, 4);
                        let (acc_dr, _) = sum_masked_4(acc_dr, vm1, 0x07, &dg1, 3);
                        bin_gains_dl[t] = acc_dl;
                        bin_gains_dr[t] = acc_dr;
                    }
                }
            } else {
                let mut prev_dg0_dl = [0.0_f64; 4];
                let mut prev_dg1_dl = [0.0_f64; 4];
                let mut prev_vm0_dl = 0i32;
                let mut prev_vm1_dl = 0i32;
                let mut have_cached_dl = false;

                let mut prev_dg0_dr = [0.0_f64; 4];
                let mut prev_dg1_dr = [0.0_f64; 4];
                let mut prev_vm0_dr = 0i32;
                let mut prev_vm1_dr = 0i32;
                let mut have_cached_dr = false;

                for t in 0..n_cuts {
                    let cnt = c_cnt[t];
                    if cnt > 0 {
                        fin_nl = fin_nl.saturating_add(cnt);
                        let bo = t * 7;
                        let (bg0, bh0) = load_hist_soa4_partial(c_bin, bo, 4);
                        let (bg1, bh1) = load_hist_soa4_partial(c_bin, bo + 4, 3);
                        gl0 = _mm256_add_pd(gl0, bg0);
                        hl0 = _mm256_add_pd(hl0, bh0);
                        gl1 = _mm256_add_pd(gl1, bg1);
                        hl1 = _mm256_add_pd(hl1, bh1);
                        have_cached_dl = false;
                        have_cached_dr = false;
                    } else if level_bin_cnt[t] == 0 {
                        continue;
                    }

                    let Some(nr_dr) = cell_count.checked_sub(fin_nl) else {
                        exhausted_right = true;
                        break;
                    };
                    if nr_dr < eff_min_samples {
                        exhausted_right = true;
                        break;
                    }

                    let nl_dl = fin_nl.saturating_add(c_miss_cnt);
                    if nl_dl >= eff_min_samples
                        && cell_count
                            .checked_sub(nl_dl)
                            .is_some_and(|nr_dl| nr_dl >= eff_min_samples)
                    {
                        if have_cached_dl {
                            if (prev_vm0_dl | prev_vm1_dl) != 0 {
                                bin_split_any_dl[t] = 1;
                                let (acc, _) = sum_masked_4(
                                    bin_gains_dl[t],
                                    prev_vm0_dl,
                                    0x0F,
                                    &prev_dg0_dl,
                                    4,
                                );
                                let (acc, _) =
                                    sum_masked_4(acc, prev_vm1_dl, 0x07, &prev_dg1_dl, 3);
                                bin_gains_dl[t] = acc;
                            }
                        } else {
                            let (vm0, dg0) = eval_4_channels_guarded(
                                _mm256_add_pd(gl0, mg0),
                                _mm256_add_pd(hl0, mh0),
                                pg0,
                                ph0,
                                p_gain0,
                                0x0F,
                                4,
                                c_bin,
                                c_cnt,
                                7,
                                0,
                                t + 1,
                                k_fin,
                                None,
                                min_child_weight,
                                reg_lambda,
                            );
                            let (vm1, dg1) = eval_4_channels_guarded(
                                _mm256_add_pd(gl1, mg1),
                                _mm256_add_pd(hl1, mh1),
                                pg1,
                                ph1,
                                p_gain1,
                                0x07,
                                3,
                                c_bin,
                                c_cnt,
                                7,
                                4,
                                t + 1,
                                k_fin,
                                None,
                                min_child_weight,
                                reg_lambda,
                            );
                            prev_dg0_dl = dg0;
                            prev_dg1_dl = dg1;
                            prev_vm0_dl = vm0;
                            prev_vm1_dl = vm1;
                            have_cached_dl = true;
                            if (vm0 | vm1) != 0 {
                                bin_split_any_dl[t] = 1;
                                let (acc, _) = sum_masked_4(bin_gains_dl[t], vm0, 0x0F, &dg0, 4);
                                let (acc, _) = sum_masked_4(acc, vm1, 0x07, &dg1, 3);
                                bin_gains_dl[t] = acc;
                            }
                        }
                    }

                    if fin_nl >= eff_min_samples {
                        if have_cached_dr {
                            if (prev_vm0_dr | prev_vm1_dr) != 0 {
                                bin_split_any_dr[t] = 1;
                                let (acc, _) = sum_masked_4(
                                    bin_gains_dr[t],
                                    prev_vm0_dr,
                                    0x0F,
                                    &prev_dg0_dr,
                                    4,
                                );
                                let (acc, _) =
                                    sum_masked_4(acc, prev_vm1_dr, 0x07, &prev_dg1_dr, 3);
                                bin_gains_dr[t] = acc;
                            }
                        } else {
                            let (vm0, dg0) = eval_4_channels_guarded(
                                gl0,
                                hl0,
                                pg0,
                                ph0,
                                p_gain0,
                                0x0F,
                                4,
                                c_bin,
                                c_cnt,
                                7,
                                0,
                                t + 1,
                                k_fin,
                                Some(miss_base),
                                min_child_weight,
                                reg_lambda,
                            );
                            let (vm1, dg1) = eval_4_channels_guarded(
                                gl1,
                                hl1,
                                pg1,
                                ph1,
                                p_gain1,
                                0x07,
                                3,
                                c_bin,
                                c_cnt,
                                7,
                                4,
                                t + 1,
                                k_fin,
                                Some(miss_base),
                                min_child_weight,
                                reg_lambda,
                            );
                            prev_dg0_dr = dg0;
                            prev_dg1_dr = dg1;
                            prev_vm0_dr = vm0;
                            prev_vm1_dr = vm1;
                            have_cached_dr = true;
                            if (vm0 | vm1) != 0 {
                                bin_split_any_dr[t] = 1;
                                let (acc, _) = sum_masked_4(bin_gains_dr[t], vm0, 0x0F, &dg0, 4);
                                let (acc, _) = sum_masked_4(acc, vm1, 0x07, &dg1, 3);
                                bin_gains_dr[t] = acc;
                            }
                        }
                    }
                }
            }

            if !exhausted_right {
                let cnt = c_cnt[last_fin];
                if cnt > 0 {
                    fin_nl = fin_nl.saturating_add(cnt);
                    let bo = last_fin * 7;
                    let (bg0, bh0) = load_hist_soa4_partial(c_bin, bo, 4);
                    let (bg1, bh1) = load_hist_soa4_partial(c_bin, bo + 4, 3);
                    gl0 = _mm256_add_pd(gl0, bg0);
                    hl0 = _mm256_add_pd(hl0, bh0);
                    gl1 = _mm256_add_pd(gl1, bg1);
                    hl1 = _mm256_add_pd(hl1, bh1);
                }
                if fin_nl >= eff_min_samples
                    && cell_count
                        .checked_sub(fin_nl)
                        .is_some_and(|nr| nr >= eff_min_samples)
                {
                    let (vm0, dg0) = eval_4_lanes_gain(
                        gl0,
                        hl0,
                        mg0,
                        mh0,
                        p_gain0,
                        0x0F,
                        min_child_weight,
                        reg_lambda,
                    );
                    let (vm1, dg1) = eval_4_lanes_gain(
                        gl1,
                        hl1,
                        mg1,
                        mh1,
                        p_gain1,
                        0x07,
                        min_child_weight,
                        reg_lambda,
                    );
                    if (vm0 | vm1) != 0 {
                        bin_split_any_dr[last_fin] = 1;
                        let (acc, _) = sum_masked_4(bin_gains_dr[last_fin], vm0, 0x0F, &dg0, 4);
                        let (acc, _) = sum_masked_4(acc, vm1, 0x07, &dg1, 3);
                        bin_gains_dr[last_fin] = acc;
                    }
                }
            }
            return;
        }

        // General AVX2 cell-outer loop: 4-channel YMM tiles in strict ascending `k_base` order.
        let mut k_base = 0usize;
        while k_base < k_outputs {
            let n = (k_outputs - k_base).min(4);
            accumulate_oblivious_cell_tile4_with_missing(
                c_bin,
                c_cnt,
                level_bin_cnt,
                k_fin,
                k_outputs,
                k_base,
                n,
                cell_count,
                c_miss_cnt,
                parent_sums,
                parent_gains,
                eff_min_samples,
                min_child_weight,
                reg_lambda,
                bin_gains_dl,
                bin_split_any_dl,
                bin_gains_dr,
                bin_split_any_dr,
            );
            k_base += n;
        }
    }
}

// ============================================================================
// x86_64 AVX-512 Kernels (Zero-FMA Exact 0-ULP, Strict Provenance, Masked Tails)
// ============================================================================

#[cfg(target_arch = "x86_64")]
mod simd_avx512 {
    use core::arch::x86_64::{
        __m128, __m128d, __m128i, __m256, __m256d, __m512d, __m512i, __mmask8, _CMP_GE_OQ,
        _CMP_GT_OQ, _CMP_LE_OQ, _CMP_LT_OQ, _mm_add_pd, _mm_castsi128_ps, _mm_cvtps_pd,
        _mm_load_pd, _mm_loadl_epi64, _mm_loadu_ps, _mm_setzero_pd, _mm_store_pd, _mm_storeu_ps,
        _mm_sub_pd, _mm256_add_pd, _mm256_and_pd, _mm256_andnot_pd, _mm256_castpd256_pd128,
        _mm256_cmp_pd, _mm256_cvtps_pd, _mm256_div_pd, _mm256_loadu_pd, _mm256_loadu_ps,
        _mm256_max_pd, _mm256_movemask_pd, _mm256_mul_pd, _mm256_or_pd, _mm256_set1_pd,
        _mm256_setzero_pd, _mm256_storeu_pd, _mm256_storeu_ps, _mm256_sub_pd, _mm512_add_epi32,
        _mm512_add_pd, _mm512_andnot_pd, _mm512_castpd512_pd256, _mm512_div_pd,
        _mm512_extractf64x4_pd, _mm512_load_pd, _mm512_loadu_pd, _mm512_loadu_si512,
        _mm512_maskz_loadu_pd, _mm512_mul_pd, _mm512_set_epi64, _mm512_set1_pd, _mm512_setzero_pd,
        _mm512_store_pd, _mm512_storeu_pd, _mm512_storeu_si512, _mm512_sub_pd,
    };
    #[cfg(not(miri))]
    use core::arch::x86_64::{
        __mmask16, _mm512_cmp_pd_mask, _mm512_cmplt_epu32_mask, _mm512_cvtps_pd, _mm512_max_pd,
        _mm512_permutex2var_pd,
    };
    #[cfg(miri)]
    use core::arch::x86_64::{_mm256_castps256_ps128, _mm256_extractf128_ps, _mm512_insertf64x4};
    use core::ops::Range;

    use super::{
        CANCELLATION_MG_SQ_LIMIT, CANCELLATION_R2_SAFE, CANCELLATION_RATIO_LIMIT,
        VectorUnconstrainedSplitWinner, check_bin_cancellation_exact, count_overflow_error,
        invalid_bin_error, oob_row_error, unpack_u4_nibble, vector_right_sum_exact_suffix,
    };
    use crate::dataset::{
        BundledColumn, FeatureColumn, FeatureColumnMeta, INACTIVE_BUNDLE_BIN_SLOT,
    };
    use crate::error::{ArborError, Result};
    use crate::kernels::histogram::SubtractionStatus;
    use crate::parallel::CacheLineAligned;
    use crate::types::{GradHess, GradHessF64, HistBin};

    // ---- Single-Op Strict-Provenance Load/Store Helpers ----

    #[inline]
    #[target_feature(enable = "avx512f,avx512vl,avx512dq")]
    #[allow(unsafe_code)]
    fn load_hist_1(bin: &HistBin) -> __m128d {
        let ptr = core::ptr::from_ref(bin).cast::<f64>();
        // SAFETY: `bin` is a live 16-byte aligned shared reference to `HistBin` (16B provenance).
        unsafe { _mm_load_pd(ptr) }
    }

    #[inline]
    #[target_feature(enable = "avx512f,avx512vl,avx512dq")]
    #[allow(unsafe_code)]
    fn store_hist_1(bin: &mut HistBin, v: __m128d) {
        let ptr = core::ptr::from_mut(bin).cast::<f64>();
        // SAFETY: `bin` is a live 16-byte aligned exclusive reference to `HistBin` (16B provenance).
        unsafe { _mm_store_pd(ptr, v) };
    }

    #[inline]
    #[target_feature(enable = "avx512f,avx512vl,avx512dq")]
    #[allow(unsafe_code)]
    fn load_hist_2(slice: &[HistBin], off: usize) -> __m256d {
        let sub = &slice[off..off + 2];
        let ptr = sub.as_ptr().cast::<f64>();
        // SAFETY: `sub` spans 2 live initialized `HistBin`s (32B provenance); `_mm256_loadu_pd`
        // requires no alignment beyond 1 byte.
        unsafe { _mm256_loadu_pd(ptr) }
    }

    #[inline]
    #[target_feature(enable = "avx512f,avx512vl,avx512dq")]
    #[allow(unsafe_code)]
    fn store_hist_2(slice: &mut [HistBin], off: usize, v: __m256d) {
        let sub = &mut slice[off..off + 2];
        let ptr = sub.as_mut_ptr().cast::<f64>();
        // SAFETY: `sub` spans 2 live writable `HistBin`s (32B provenance); `_mm256_storeu_pd`
        // requires no alignment beyond 1 byte.
        unsafe { _mm256_storeu_pd(ptr, v) };
    }

    #[inline]
    #[target_feature(enable = "avx512f,avx512vl,avx512dq")]
    #[allow(unsafe_code)]
    fn load_hist_4(slice: &[HistBin], off: usize) -> __m512d {
        let sub = &slice[off..off + 4];
        let ptr = sub.as_ptr().cast::<f64>();
        // SAFETY: `sub` spans 4 live initialized `HistBin`s (8 `f64`s = 64B provenance);
        // `_mm512_loadu_pd` requires no alignment beyond 1 byte.
        unsafe { _mm512_loadu_pd(ptr) }
    }

    #[inline]
    #[target_feature(enable = "avx512f,avx512vl,avx512dq")]
    #[allow(unsafe_code)]
    fn store_hist_4(slice: &mut [HistBin], off: usize, v: __m512d) {
        let sub = &mut slice[off..off + 4];
        let ptr = sub.as_mut_ptr().cast::<f64>();
        // SAFETY: `sub` spans 4 live writable `HistBin`s (64B provenance);
        // `_mm512_storeu_pd` requires no alignment beyond 1 byte.
        unsafe { _mm512_storeu_pd(ptr, v) };
    }

    #[inline]
    #[target_feature(enable = "avx512f,avx512vl,avx512dq")]
    #[allow(unsafe_code)]
    fn load_tile4_aligned(row: &[HistBin; 4]) -> __m512d {
        let ptr = row.as_ptr().cast::<f64>();
        debug_assert_eq!(ptr as usize % 64, 0);
        // SAFETY: `row` is an element of `CacheLineAligned<[[HistBin; 4]; 256]>` (`size == 64`),
        // so `ptr` is 64-byte aligned and references 8 initialized `f64`s (64B provenance).
        unsafe { _mm512_load_pd(ptr) }
    }

    #[inline]
    #[target_feature(enable = "avx512f,avx512vl,avx512dq")]
    #[allow(unsafe_code)]
    fn store_tile4_aligned(row: &mut [HistBin; 4], v: __m512d) {
        let ptr = row.as_mut_ptr().cast::<f64>();
        debug_assert_eq!(ptr as usize % 64, 0);
        // SAFETY: `row` is an element of `CacheLineAligned<[[HistBin; 4]; 256]>` (`size == 64`),
        // so `ptr` is 64-byte aligned and exclusively references 8 writable `f64`s (64B provenance).
        unsafe { _mm512_store_pd(ptr, v) };
    }

    #[inline]
    #[target_feature(enable = "avx512f,avx512vl,avx512dq")]
    #[allow(unsafe_code)]
    fn maskz_load_hist(slice: &[HistBin], off: usize, n_bins: usize, mask: __mmask8) -> __m512d {
        debug_assert!(n_bins <= 4);
        debug_assert_eq!(mask, ((1u16 << (2 * n_bins)) - 1) as __mmask8);
        let sub = &slice[off..off + n_bins];
        let ptr = sub.as_ptr().cast::<f64>();
        // SAFETY: `mask` has only the low `2 * n_bins` bits set (`mask == (1 << (2 * n_bins)) - 1`)
        // and `sub` spans `n_bins` live initialized `HistBin`s (`2 * n_bins` `f64`s), so every
        // enabled lane lies strictly within `sub`'s live allocation and provenance.
        unsafe { _mm512_maskz_loadu_pd(mask, ptr) }
    }

    /// Stores `n_bins` (`1..=3`) low `HistBin`s of `v` using strictly unmasked 256-bit
    /// (`store_hist_2`) and 128-bit (`store_hist_1`) stores (zero `_mm512_mask_storeu_pd`
    /// store-forwarding stalls).
    #[inline]
    #[target_feature(enable = "avx512f,avx512vl,avx512dq")]
    fn store_hist_tail(slice: &mut [HistBin], off: usize, n_bins: usize, v: __m512d) {
        debug_assert!((1..=3).contains(&n_bins));
        let lo = _mm512_castpd512_pd256(v);
        match n_bins {
            1 => {
                store_hist_1(&mut slice[off], _mm256_castpd256_pd128(lo));
            }
            2 => {
                store_hist_2(slice, off, lo);
            }
            _ => {
                store_hist_2(slice, off, lo);
                let hi = _mm512_extractf64x4_pd::<1>(v);
                store_hist_1(&mut slice[off + 2], _mm256_castpd256_pd128(hi));
            }
        }
    }

    /// Zeroes `n_bins` (`1..=3`) contiguous `HistBin`s with unmasked 256-bit / 128-bit stores.
    #[inline]
    #[target_feature(enable = "avx512f,avx512vl,avx512dq")]
    fn zero_hist_tail(slice: &mut [HistBin], off: usize, n_bins: usize) {
        debug_assert!((1..=3).contains(&n_bins));
        if n_bins >= 2 {
            store_hist_2(slice, off, _mm256_setzero_pd());
            if n_bins == 3 {
                store_hist_1(&mut slice[off + 2], _mm_setzero_pd());
            }
        } else {
            store_hist_1(&mut slice[off], _mm_setzero_pd());
        }
    }

    /// Adds `n_bins` (`1..=3`) contiguous `HistBin`s from `src[src_off..]` into `dst[dst_off..]`
    /// using strictly unmasked 256-bit / 128-bit loads and stores.
    #[inline]
    #[target_feature(enable = "avx512f,avx512vl,avx512dq")]
    fn add_hist_tail(
        dst: &mut [HistBin],
        dst_off: usize,
        src: &[HistBin],
        src_off: usize,
        n_bins: usize,
    ) {
        debug_assert!((1..=3).contains(&n_bins));
        if n_bins >= 2 {
            let sum = _mm256_add_pd(load_hist_2(dst, dst_off), load_hist_2(src, src_off));
            store_hist_2(dst, dst_off, sum);
            if n_bins == 3 {
                let s1 = _mm_add_pd(
                    load_hist_1(&dst[dst_off + 2]),
                    load_hist_1(&src[src_off + 2]),
                );
                store_hist_1(&mut dst[dst_off + 2], s1);
            }
        } else {
            let s1 = _mm_add_pd(load_hist_1(&dst[dst_off]), load_hist_1(&src[src_off]));
            store_hist_1(&mut dst[dst_off], s1);
        }
    }

    #[inline]
    #[target_feature(enable = "avx512f,avx512vl,avx512dq")]
    #[allow(unsafe_code)]
    fn load_gh_f32_1_widen(gh: &GradHess) -> __m128d {
        let ptr = core::ptr::from_ref(gh).cast::<__m128i>();
        // SAFETY: `gh` is a live shared reference to `GradHess` (8B provenance); `_mm_loadl_epi64`
        // reads strictly 8 bytes.
        let raw = unsafe { _mm_loadl_epi64(ptr) };
        _mm_cvtps_pd(_mm_castsi128_ps(raw))
    }

    #[inline]
    #[target_feature(enable = "avx512f,avx512vl,avx512dq")]
    #[allow(unsafe_code)]
    fn load_gh_f32_2_widen(slice: &[GradHess], off: usize) -> __m256d {
        let sub = &slice[off..off + 2];
        let ptr = sub.as_ptr().cast::<f32>();
        // SAFETY: `sub` spans 2 initialized `GradHess`s (4 `f32`s = 16B provenance).
        let v = unsafe { _mm_loadu_ps(ptr) };
        _mm256_cvtps_pd(v)
    }

    #[inline]
    #[target_feature(enable = "avx512f,avx512vl,avx512dq")]
    fn cvtps_pd_512(v: __m256) -> __m512d {
        #[cfg(not(miri))]
        {
            _mm512_cvtps_pd(v)
        }
        #[cfg(miri)]
        {
            let lo = _mm256_cvtps_pd(_mm256_castps256_ps128(v));
            let hi = _mm256_cvtps_pd(_mm256_extractf128_ps::<1>(v));
            let mut out = _mm512_setzero_pd();
            out = _mm512_insertf64x4::<0>(out, lo);
            _mm512_insertf64x4::<1>(out, hi)
        }
    }

    #[inline]
    #[target_feature(enable = "avx512f,avx512vl,avx512dq")]
    #[allow(unsafe_code)]
    fn load_gh_f32_4_widen(slice: &[GradHess], off: usize) -> __m512d {
        let sub = &slice[off..off + 4];
        let ptr = sub.as_ptr().cast::<f32>();
        // SAFETY: `sub` spans 4 initialized `GradHess`s (8 `f32`s = 32B provenance).
        let v = unsafe { _mm256_loadu_ps(ptr) };
        cvtps_pd_512(v)
    }

    #[inline]
    #[target_feature(enable = "avx512f,avx512vl,avx512dq")]
    #[allow(unsafe_code)]
    fn load_gh_f32_ps2(slice: &[GradHess], off: usize) -> __m128 {
        let sub = &slice[off..off + 2];
        let ptr = sub.as_ptr().cast::<f32>();
        // SAFETY: `sub` spans 2 initialized `GradHess` elements (4 `f32`s = 16B provenance).
        unsafe { _mm_loadu_ps(ptr) }
    }

    #[inline]
    #[target_feature(enable = "avx512f,avx512vl,avx512dq")]
    #[allow(unsafe_code)]
    fn store_gh_f32_ps2(slice: &mut [GradHess], off: usize, v: __m128) {
        let sub = &mut slice[off..off + 2];
        let ptr = sub.as_mut_ptr().cast::<f32>();
        // SAFETY: `sub` spans 2 writable `GradHess` elements (4 `f32`s = 16B provenance).
        unsafe { _mm_storeu_ps(ptr, v) };
    }

    #[inline]
    #[target_feature(enable = "avx512f,avx512vl,avx512dq")]
    #[allow(unsafe_code)]
    fn load_gh_f32_ps4(slice: &[GradHess], off: usize) -> __m256 {
        let sub = &slice[off..off + 4];
        let ptr = sub.as_ptr().cast::<f32>();
        // SAFETY: `sub` spans 4 initialized `GradHess` elements (32B provenance).
        unsafe { _mm256_loadu_ps(ptr) }
    }

    #[inline]
    #[target_feature(enable = "avx512f,avx512vl,avx512dq")]
    #[allow(unsafe_code)]
    fn store_gh_f32_ps4(slice: &mut [GradHess], off: usize, v: __m256) {
        let sub = &mut slice[off..off + 4];
        let ptr = sub.as_mut_ptr().cast::<f32>();
        // SAFETY: `sub` spans 4 writable `GradHess` elements (32B provenance).
        unsafe { _mm256_storeu_ps(ptr, v) };
    }

    #[inline]
    #[target_feature(enable = "avx512f,avx512vl,avx512dq")]
    #[allow(unsafe_code)]
    fn load_gh_f64_1(gh: &GradHessF64) -> __m128d {
        let ptr = core::ptr::from_ref(gh).cast::<f64>();
        // SAFETY: `gh` is a live 16-byte aligned shared reference to `GradHessF64` (16B provenance).
        unsafe { _mm_load_pd(ptr) }
    }

    #[inline]
    #[target_feature(enable = "avx512f,avx512vl,avx512dq")]
    #[allow(unsafe_code)]
    fn store_gh_f64_1(gh: &mut GradHessF64, v: __m128d) {
        let ptr = core::ptr::from_mut(gh).cast::<f64>();
        // SAFETY: `gh` is a live 16-byte aligned exclusive reference to `GradHessF64` (16B provenance).
        unsafe { _mm_store_pd(ptr, v) };
    }

    #[inline]
    #[target_feature(enable = "avx512f,avx512vl,avx512dq")]
    #[allow(unsafe_code)]
    fn load_gh_f64_2(slice: &[GradHessF64], off: usize) -> __m256d {
        let sub = &slice[off..off + 2];
        let ptr = sub.as_ptr().cast::<f64>();
        // SAFETY: `sub` spans 2 initialized `GradHessF64` elements (32B provenance).
        unsafe { _mm256_loadu_pd(ptr) }
    }

    #[inline]
    #[target_feature(enable = "avx512f,avx512vl,avx512dq")]
    #[allow(unsafe_code)]
    fn store_gh_f64_2(slice: &mut [GradHessF64], off: usize, v: __m256d) {
        let sub = &mut slice[off..off + 2];
        let ptr = sub.as_mut_ptr().cast::<f64>();
        // SAFETY: `sub` spans 2 writable `GradHessF64` elements (32B provenance).
        unsafe { _mm256_storeu_pd(ptr, v) };
    }

    #[inline]
    #[target_feature(enable = "avx512f,avx512vl,avx512dq")]
    #[allow(unsafe_code)]
    fn load_gh_f64_4(slice: &[GradHessF64], off: usize) -> __m512d {
        let sub = &slice[off..off + 4];
        let ptr = sub.as_ptr().cast::<f64>();
        // SAFETY: `sub` spans 4 initialized `GradHessF64` elements (64B provenance).
        unsafe { _mm512_loadu_pd(ptr) }
    }

    #[inline]
    #[target_feature(enable = "avx512f,avx512vl,avx512dq")]
    #[allow(unsafe_code)]
    fn store_gh_f64_4(slice: &mut [GradHessF64], off: usize, v: __m512d) {
        let sub = &mut slice[off..off + 4];
        let ptr = sub.as_mut_ptr().cast::<f64>();
        // SAFETY: `sub` spans 4 writable `GradHessF64` elements (64B provenance).
        unsafe { _mm512_storeu_pd(ptr, v) };
    }

    #[inline]
    #[target_feature(enable = "avx512f,avx512vl,avx512dq")]
    #[allow(unsafe_code)]
    fn load_f64x4(src: &[f64; 4]) -> __m256d {
        let ptr = src.as_ptr();
        // SAFETY: `src` is a live shared array of 4 `f64`s (32B provenance).
        unsafe { _mm256_loadu_pd(ptr) }
    }

    #[inline]
    #[target_feature(enable = "avx512f,avx512vl,avx512dq")]
    #[allow(unsafe_code)]
    fn store_f64x4(dst: &mut [f64; 4], v: __m256d) {
        let ptr = dst.as_mut_ptr();
        // SAFETY: `dst` is a live mutable array of 4 `f64`s (32B writable provenance).
        unsafe { _mm256_storeu_pd(ptr, v) };
    }

    #[inline]
    #[target_feature(enable = "avx512f,avx512vl,avx512dq")]
    #[allow(unsafe_code)]
    fn load_u32x16(chunk: &[u32; 16]) -> __m512i {
        let ptr = core::ptr::from_ref(chunk).cast();
        // SAFETY: `chunk` is a live shared reference to `[u32; 16]` (64B provenance).
        unsafe { _mm512_loadu_si512(ptr) }
    }

    #[inline]
    #[target_feature(enable = "avx512f,avx512vl,avx512dq")]
    #[allow(unsafe_code)]
    fn store_u32x16(chunk: &mut [u32; 16], v: __m512i) {
        let ptr = core::ptr::from_mut(chunk).cast();
        // SAFETY: `chunk` is a live exclusive reference to `[u32; 16]` (64B writable provenance).
        unsafe { _mm512_storeu_si512(ptr, v) };
    }

    #[inline]
    #[target_feature(enable = "avx512f,avx512vl,avx512dq")]
    #[allow(unsafe_code)]
    fn load_f64x8(src: &[f64; 8]) -> __m512d {
        let ptr = src.as_ptr();
        // SAFETY: `src` is a live shared array of 8 `f64`s (64B provenance).
        unsafe { _mm512_loadu_pd(ptr) }
    }

    #[inline]
    #[target_feature(enable = "avx512f,avx512vl,avx512dq")]
    #[allow(unsafe_code)]
    fn store_f64x8(dst: &mut [f64; 8], v: __m512d) {
        let ptr = dst.as_mut_ptr();
        // SAFETY: `dst` is a live mutable array of 8 `f64`s (64B writable provenance).
        unsafe { _mm512_storeu_pd(ptr, v) };
    }

    // ---- Zero-Overhead Miri-Safe Pure-Register Intrinsics Wrappers ----
    // Non-Miri emits native single-instruction AVX-512 EVEX instructions (`vcmppd`, `vmaxpd`,
    // `vpermt2pd`, `vpcmpud`); under Miri only the unsupported LLVM intrinsics split cleanly in
    // registers while all AVX-512 load/store/masked ops run natively under strict provenance.

    #[inline]
    #[target_feature(enable = "avx512f,avx512vl,avx512dq")]
    fn cmp_pd_mask<const IMM8: i32>(a: __m512d, b: __m512d) -> __mmask8 {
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

    #[inline]
    #[target_feature(enable = "avx512f,avx512vl,avx512dq")]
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
            let mut out = _mm512_setzero_pd();
            out = _mm512_insertf64x4::<0>(out, lo);
            _mm512_insertf64x4::<1>(out, hi)
        }
    }

    #[inline]
    #[target_feature(enable = "avx512f,avx512vl,avx512dq")]
    fn deinterleave_8_hist(lo: __m512d, hi: __m512d) -> (__m512d, __m512d) {
        #[cfg(not(miri))]
        {
            let idx_even = _mm512_set_epi64(14, 12, 10, 8, 6, 4, 2, 0);
            let idx_odd = _mm512_set_epi64(15, 13, 11, 9, 7, 5, 3, 1);
            (
                _mm512_permutex2var_pd(lo, idx_even, hi),
                _mm512_permutex2var_pd(lo, idx_odd, hi),
            )
        }
        #[cfg(miri)]
        {
            let _ = _mm512_set_epi64(14, 12, 10, 8, 6, 4, 2, 0);
            let mut a = [0.0_f64; 8];
            let mut b = [0.0_f64; 8];
            store_f64x8(&mut a, lo);
            store_f64x8(&mut b, hi);
            let g = [a[0], a[2], a[4], a[6], b[0], b[2], b[4], b[6]];
            let h = [a[1], a[3], a[5], a[7], b[1], b[3], b[5], b[7]];
            (load_f64x8(&g), load_f64x8(&h))
        }
    }

    /// Loads `n_lanes` (`1..=8`) contiguous `HistBin`s starting at `slice[off..]` and de-interleaves
    /// them into SoA `(grads, hesses)` in 2 ZMM registers using exact masked loads (zero overhang).
    #[inline]
    #[target_feature(enable = "avx512f,avx512vl,avx512dq")]
    fn load_hist_soa8(slice: &[HistBin], off: usize, n_lanes: usize) -> (__m512d, __m512d) {
        debug_assert!((1..=8).contains(&n_lanes));
        let lo = if n_lanes >= 4 {
            load_hist_4(slice, off)
        } else {
            let m = ((1u16 << (2 * n_lanes)) - 1) as __mmask8;
            maskz_load_hist(slice, off, n_lanes, m)
        };
        let hi = if n_lanes == 8 {
            load_hist_4(slice, off + 4)
        } else if n_lanes > 4 {
            let rem = n_lanes - 4;
            let m = ((1u16 << (2 * rem)) - 1) as __mmask8;
            maskz_load_hist(slice, off + 4, rem, m)
        } else {
            _mm512_setzero_pd()
        };
        deinterleave_8_hist(lo, hi)
    }

    #[inline]
    #[target_feature(enable = "avx512f,avx512vl,avx512dq")]
    #[allow(unsafe_code)]
    fn maskz_load_f64x8(slice: &[f64], off: usize, n_lanes: usize, mask: __mmask8) -> __m512d {
        debug_assert!((1..=8).contains(&n_lanes));
        debug_assert_eq!(mask, ((1u16 << n_lanes) - 1) as __mmask8);
        let sub = &slice[off..off + n_lanes];
        let ptr = sub.as_ptr();
        // SAFETY: `mask` has only the low `n_lanes` bits set (`mask == (1 << n_lanes) - 1`) and
        // `sub` spans `n_lanes` live initialized `f64`s, so every enabled lane lies strictly
        // within `sub`'s live allocation and provenance.
        unsafe { _mm512_maskz_loadu_pd(mask, ptr) }
    }

    #[inline]
    #[target_feature(enable = "avx512f,avx512vl,avx512dq")]
    fn load_f64_partial8(slice: &[f64], off: usize, n_lanes: usize) -> __m512d {
        let mask = ((1u16 << n_lanes) - 1) as __mmask8;
        maskz_load_f64x8(slice, off, n_lanes, mask)
    }

    // ---- Gather & Pack ----

    #[target_feature(enable = "avx512f,avx512vl,avx512dq")]
    pub(super) fn pack_f32(
        class_major: &[GradHess],
        n_rows: usize,
        k_outputs: usize,
        out_row_gh: &mut [GradHess],
    ) {
        // Delegate to AVX2 256-bit zero-overhead transpose (`avx512vl` implies AVX2).
        super::simd_avx2::pack_f32(class_major, n_rows, k_outputs, out_row_gh);
    }

    #[target_feature(enable = "avx512f,avx512vl,avx512dq")]
    pub(super) fn gather_f32(
        row_gh: &[GradHess],
        indices: &[u32],
        k_outputs: usize,
        out_ordered: &mut [GradHess],
    ) {
        match k_outputs {
            3 => {
                for (pos, &r) in indices.iter().enumerate() {
                    let s = (r as usize) * 3;
                    let d = pos * 3;
                    let v01 = load_gh_f32_ps2(row_gh, s);
                    store_gh_f32_ps2(out_ordered, d, v01);
                    out_ordered[d + 2] = row_gh[s + 2];
                }
            }
            4 => {
                for (pos, &r) in indices.iter().enumerate() {
                    let v = load_gh_f32_ps4(row_gh, (r as usize) * 4);
                    store_gh_f32_ps4(out_ordered, pos * 4, v);
                }
            }
            7 => {
                for (pos, &r) in indices.iter().enumerate() {
                    let s = (r as usize) * 7;
                    let d = pos * 7;
                    let v0 = load_gh_f32_ps4(row_gh, s);
                    let v1 = load_gh_f32_ps2(row_gh, s + 4);
                    store_gh_f32_ps4(out_ordered, d, v0);
                    store_gh_f32_ps2(out_ordered, d + 4, v1);
                    out_ordered[d + 6] = row_gh[s + 6];
                }
            }
            _ => super::simd_avx2::gather_f32(row_gh, indices, k_outputs, out_ordered),
        }
    }

    #[target_feature(enable = "avx512f,avx512vl,avx512dq")]
    pub(super) fn gather_f64(
        row_gh: &[GradHessF64],
        indices: &[u32],
        k_outputs: usize,
        out_ordered: &mut [GradHessF64],
    ) {
        match k_outputs {
            3 => {
                for (pos, &r) in indices.iter().enumerate() {
                    let s = (r as usize) * 3;
                    let d = pos * 3;
                    let v01 = load_gh_f64_2(row_gh, s);
                    let v2 = load_gh_f64_1(&row_gh[s + 2]);
                    store_gh_f64_2(out_ordered, d, v01);
                    store_gh_f64_1(&mut out_ordered[d + 2], v2);
                }
            }
            4 => {
                for (pos, &r) in indices.iter().enumerate() {
                    let v = load_gh_f64_4(row_gh, (r as usize) * 4);
                    store_gh_f64_4(out_ordered, pos * 4, v);
                }
            }
            7 => {
                for (pos, &r) in indices.iter().enumerate() {
                    let s = (r as usize) * 7;
                    let d = pos * 7;
                    let v0 = load_gh_f64_4(row_gh, s);
                    let v1 = load_gh_f64_2(row_gh, s + 4);
                    let v2 = load_gh_f64_1(&row_gh[s + 6]);
                    store_gh_f64_4(out_ordered, d, v0);
                    store_gh_f64_2(out_ordered, d + 4, v1);
                    store_gh_f64_1(&mut out_ordered[d + 6], v2);
                }
            }
            _ => super::simd_avx2::gather_f64(row_gh, indices, k_outputs, out_ordered),
        }
    }

    // ---- Fixed-Block Vector Gradient Summation (AVX-512) ----

    #[target_feature(enable = "avx512f,avx512vl,avx512dq")]
    pub(super) fn sum_contiguous_f32(
        ordered_gh: &[GradHess],
        len: usize,
        k_outputs: usize,
        block_size: usize,
        out_sums: &mut [HistBin],
    ) {
        out_sums[..k_outputs].fill(HistBin::zero());
        if len == 0 {
            return;
        }
        let bs = block_size.max(32);
        let num_blocks = len.div_ceil(bs);
        for b in 0..num_blocks {
            let s = b * bs;
            let e = (s + bs).min(len);
            match k_outputs {
                1 => {
                    let mut a0 = _mm_setzero_pd();
                    for gh in &ordered_gh[s..e] {
                        a0 = _mm_add_pd(a0, load_gh_f32_1_widen(gh));
                    }
                    let cur = load_hist_1(&out_sums[0]);
                    store_hist_1(&mut out_sums[0], _mm_add_pd(cur, a0));
                }
                2 => {
                    let mut a0 = _mm256_setzero_pd();
                    for pos in s..e {
                        a0 = _mm256_add_pd(a0, load_gh_f32_2_widen(ordered_gh, pos * 2));
                    }
                    let cur = load_hist_2(out_sums, 0);
                    store_hist_2(out_sums, 0, _mm256_add_pd(cur, a0));
                }
                3 => {
                    let mut a01 = _mm256_setzero_pd();
                    let mut a2 = _mm_setzero_pd();
                    for pos in s..e {
                        let off = pos * 3;
                        a01 = _mm256_add_pd(a01, load_gh_f32_2_widen(ordered_gh, off));
                        a2 = _mm_add_pd(a2, load_gh_f32_1_widen(&ordered_gh[off + 2]));
                    }
                    let c01 = load_hist_2(out_sums, 0);
                    let c2 = load_hist_1(&out_sums[2]);
                    store_hist_2(out_sums, 0, _mm256_add_pd(c01, a01));
                    store_hist_1(&mut out_sums[2], _mm_add_pd(c2, a2));
                }
                4 => {
                    let mut a = _mm512_setzero_pd();
                    for pos in s..e {
                        a = _mm512_add_pd(a, load_gh_f32_4_widen(ordered_gh, pos * 4));
                    }
                    let cur = load_hist_4(out_sums, 0);
                    store_hist_4(out_sums, 0, _mm512_add_pd(cur, a));
                }
                7 => {
                    let mut a03 = _mm512_setzero_pd();
                    let mut a45 = _mm256_setzero_pd();
                    let mut a6 = _mm_setzero_pd();
                    for pos in s..e {
                        let off = pos * 7;
                        a03 = _mm512_add_pd(a03, load_gh_f32_4_widen(ordered_gh, off));
                        a45 = _mm256_add_pd(a45, load_gh_f32_2_widen(ordered_gh, off + 4));
                        a6 = _mm_add_pd(a6, load_gh_f32_1_widen(&ordered_gh[off + 6]));
                    }
                    let c03 = load_hist_4(out_sums, 0);
                    let c45 = load_hist_2(out_sums, 4);
                    let c6 = load_hist_1(&out_sums[6]);
                    store_hist_4(out_sums, 0, _mm512_add_pd(c03, a03));
                    store_hist_2(out_sums, 4, _mm256_add_pd(c45, a45));
                    store_hist_1(&mut out_sums[6], _mm_add_pd(c6, a6));
                }
                _ => {
                    let mut k = 0usize;
                    while k + 4 <= k_outputs {
                        let mut acc = _mm512_setzero_pd();
                        for pos in s..e {
                            acc = _mm512_add_pd(
                                acc,
                                load_gh_f32_4_widen(ordered_gh, pos * k_outputs + k),
                            );
                        }
                        let cur = load_hist_4(out_sums, k);
                        store_hist_4(out_sums, k, _mm512_add_pd(cur, acc));
                        k += 4;
                    }
                    let rem = k_outputs - k;
                    if rem == 3 {
                        let mut a01 = _mm256_setzero_pd();
                        let mut a2 = _mm_setzero_pd();
                        for pos in s..e {
                            let off = pos * k_outputs + k;
                            a01 = _mm256_add_pd(a01, load_gh_f32_2_widen(ordered_gh, off));
                            a2 = _mm_add_pd(a2, load_gh_f32_1_widen(&ordered_gh[off + 2]));
                        }
                        let c01 = load_hist_2(out_sums, k);
                        let c2 = load_hist_1(&out_sums[k + 2]);
                        store_hist_2(out_sums, k, _mm256_add_pd(c01, a01));
                        store_hist_1(&mut out_sums[k + 2], _mm_add_pd(c2, a2));
                    } else if rem == 2 {
                        let mut acc = _mm256_setzero_pd();
                        for pos in s..e {
                            acc = _mm256_add_pd(
                                acc,
                                load_gh_f32_2_widen(ordered_gh, pos * k_outputs + k),
                            );
                        }
                        let cur = load_hist_2(out_sums, k);
                        store_hist_2(out_sums, k, _mm256_add_pd(cur, acc));
                    } else if rem == 1 {
                        let mut acc = _mm_setzero_pd();
                        for pos in s..e {
                            acc = _mm_add_pd(
                                acc,
                                load_gh_f32_1_widen(&ordered_gh[pos * k_outputs + k]),
                            );
                        }
                        let cur = load_hist_1(&out_sums[k]);
                        store_hist_1(&mut out_sums[k], _mm_add_pd(cur, acc));
                    }
                }
            }
        }
    }

    #[target_feature(enable = "avx512f,avx512vl,avx512dq")]
    pub(super) fn sum_contiguous_f64(
        ordered_gh: &[GradHessF64],
        len: usize,
        k_outputs: usize,
        block_size: usize,
        out_sums: &mut [HistBin],
    ) {
        out_sums[..k_outputs].fill(HistBin::zero());
        if len == 0 {
            return;
        }
        let bs = block_size.max(32);
        let num_blocks = len.div_ceil(bs);
        for b in 0..num_blocks {
            let s = b * bs;
            let e = (s + bs).min(len);
            let mut k = 0usize;
            while k + 4 <= k_outputs {
                let mut acc = _mm512_setzero_pd();
                for pos in s..e {
                    acc = _mm512_add_pd(acc, load_gh_f64_4(ordered_gh, pos * k_outputs + k));
                }
                let cur = load_hist_4(out_sums, k);
                store_hist_4(out_sums, k, _mm512_add_pd(cur, acc));
                k += 4;
            }
            let rem = k_outputs - k;
            if rem == 3 {
                let mut a01 = _mm256_setzero_pd();
                let mut a2 = _mm_setzero_pd();
                for pos in s..e {
                    let off = pos * k_outputs + k;
                    a01 = _mm256_add_pd(a01, load_gh_f64_2(ordered_gh, off));
                    a2 = _mm_add_pd(a2, load_gh_f64_1(&ordered_gh[off + 2]));
                }
                let c01 = load_hist_2(out_sums, k);
                let c2 = load_hist_1(&out_sums[k + 2]);
                store_hist_2(out_sums, k, _mm256_add_pd(c01, a01));
                store_hist_1(&mut out_sums[k + 2], _mm_add_pd(c2, a2));
            } else if rem == 2 {
                let mut acc = _mm256_setzero_pd();
                for pos in s..e {
                    acc = _mm256_add_pd(acc, load_gh_f64_2(ordered_gh, pos * k_outputs + k));
                }
                let cur = load_hist_2(out_sums, k);
                store_hist_2(out_sums, k, _mm256_add_pd(cur, acc));
            } else if rem == 1 {
                let mut acc = _mm_setzero_pd();
                for pos in s..e {
                    acc = _mm_add_pd(acc, load_gh_f64_1(&ordered_gh[pos * k_outputs + k]));
                }
                let cur = load_hist_1(&out_sums[k]);
                store_hist_1(&mut out_sums[k], _mm_add_pd(cur, acc));
            }
        }
    }

    #[target_feature(enable = "avx512f,avx512vl,avx512dq")]
    pub(super) fn sum_indexed_f32(
        row_gh: &[GradHess],
        indices: &[u32],
        k_outputs: usize,
        block_size: usize,
        out_sums: &mut [HistBin],
    ) {
        let len = indices.len();
        out_sums[..k_outputs].fill(HistBin::zero());
        if len == 0 {
            return;
        }
        let bs = block_size.max(32);
        let num_blocks = len.div_ceil(bs);
        for b in 0..num_blocks {
            let s = b * bs;
            let e = (s + bs).min(len);
            match k_outputs {
                3 => {
                    let mut a01 = _mm256_setzero_pd();
                    let mut a2 = _mm_setzero_pd();
                    for &r in &indices[s..e] {
                        let off = (r as usize) * 3;
                        a01 = _mm256_add_pd(a01, load_gh_f32_2_widen(row_gh, off));
                        a2 = _mm_add_pd(a2, load_gh_f32_1_widen(&row_gh[off + 2]));
                    }
                    let c01 = load_hist_2(out_sums, 0);
                    let c2 = load_hist_1(&out_sums[2]);
                    store_hist_2(out_sums, 0, _mm256_add_pd(c01, a01));
                    store_hist_1(&mut out_sums[2], _mm_add_pd(c2, a2));
                }
                4 => {
                    let mut a = _mm512_setzero_pd();
                    for &r in &indices[s..e] {
                        a = _mm512_add_pd(a, load_gh_f32_4_widen(row_gh, (r as usize) * 4));
                    }
                    let cur = load_hist_4(out_sums, 0);
                    store_hist_4(out_sums, 0, _mm512_add_pd(cur, a));
                }
                7 => {
                    let mut a03 = _mm512_setzero_pd();
                    let mut a45 = _mm256_setzero_pd();
                    let mut a6 = _mm_setzero_pd();
                    for &r in &indices[s..e] {
                        let off = (r as usize) * 7;
                        a03 = _mm512_add_pd(a03, load_gh_f32_4_widen(row_gh, off));
                        a45 = _mm256_add_pd(a45, load_gh_f32_2_widen(row_gh, off + 4));
                        a6 = _mm_add_pd(a6, load_gh_f32_1_widen(&row_gh[off + 6]));
                    }
                    let c03 = load_hist_4(out_sums, 0);
                    let c45 = load_hist_2(out_sums, 4);
                    let c6 = load_hist_1(&out_sums[6]);
                    store_hist_4(out_sums, 0, _mm512_add_pd(c03, a03));
                    store_hist_2(out_sums, 4, _mm256_add_pd(c45, a45));
                    store_hist_1(&mut out_sums[6], _mm_add_pd(c6, a6));
                }
                _ => {
                    let mut k = 0usize;
                    while k + 4 <= k_outputs {
                        let mut acc = _mm512_setzero_pd();
                        for &r in &indices[s..e] {
                            acc = _mm512_add_pd(
                                acc,
                                load_gh_f32_4_widen(row_gh, (r as usize) * k_outputs + k),
                            );
                        }
                        let cur = load_hist_4(out_sums, k);
                        store_hist_4(out_sums, k, _mm512_add_pd(cur, acc));
                        k += 4;
                    }
                    let rem = k_outputs - k;
                    if rem == 3 {
                        let mut a01 = _mm256_setzero_pd();
                        let mut a2 = _mm_setzero_pd();
                        for &r in &indices[s..e] {
                            let off = (r as usize) * k_outputs + k;
                            a01 = _mm256_add_pd(a01, load_gh_f32_2_widen(row_gh, off));
                            a2 = _mm_add_pd(a2, load_gh_f32_1_widen(&row_gh[off + 2]));
                        }
                        let c01 = load_hist_2(out_sums, k);
                        let c2 = load_hist_1(&out_sums[k + 2]);
                        store_hist_2(out_sums, k, _mm256_add_pd(c01, a01));
                        store_hist_1(&mut out_sums[k + 2], _mm_add_pd(c2, a2));
                    } else if rem == 2 {
                        let mut acc = _mm256_setzero_pd();
                        for &r in &indices[s..e] {
                            acc = _mm256_add_pd(
                                acc,
                                load_gh_f32_2_widen(row_gh, (r as usize) * k_outputs + k),
                            );
                        }
                        let cur = load_hist_2(out_sums, k);
                        store_hist_2(out_sums, k, _mm256_add_pd(cur, acc));
                    } else if rem == 1 {
                        let mut acc = _mm_setzero_pd();
                        for &r in &indices[s..e] {
                            acc = _mm_add_pd(
                                acc,
                                load_gh_f32_1_widen(&row_gh[(r as usize) * k_outputs + k]),
                            );
                        }
                        let cur = load_hist_1(&out_sums[k]);
                        store_hist_1(&mut out_sums[k], _mm_add_pd(cur, acc));
                    }
                }
            }
        }
    }

    #[target_feature(enable = "avx512f,avx512vl,avx512dq")]
    pub(super) fn sum_indexed_f64(
        row_gh: &[GradHessF64],
        indices: &[u32],
        k_outputs: usize,
        block_size: usize,
        out_sums: &mut [HistBin],
    ) {
        let len = indices.len();
        out_sums[..k_outputs].fill(HistBin::zero());
        if len == 0 {
            return;
        }
        let bs = block_size.max(32);
        let num_blocks = len.div_ceil(bs);
        for b in 0..num_blocks {
            let s = b * bs;
            let e = (s + bs).min(len);
            let mut k = 0usize;
            while k + 4 <= k_outputs {
                let mut acc = _mm512_setzero_pd();
                for &r in &indices[s..e] {
                    acc = _mm512_add_pd(acc, load_gh_f64_4(row_gh, (r as usize) * k_outputs + k));
                }
                let cur = load_hist_4(out_sums, k);
                store_hist_4(out_sums, k, _mm512_add_pd(cur, acc));
                k += 4;
            }
            let rem = k_outputs - k;
            if rem == 3 {
                let mut a01 = _mm256_setzero_pd();
                let mut a2 = _mm_setzero_pd();
                for &r in &indices[s..e] {
                    let off = (r as usize) * k_outputs + k;
                    a01 = _mm256_add_pd(a01, load_gh_f64_2(row_gh, off));
                    a2 = _mm_add_pd(a2, load_gh_f64_1(&row_gh[off + 2]));
                }
                let c01 = load_hist_2(out_sums, k);
                let c2 = load_hist_1(&out_sums[k + 2]);
                store_hist_2(out_sums, k, _mm256_add_pd(c01, a01));
                store_hist_1(&mut out_sums[k + 2], _mm_add_pd(c2, a2));
            } else if rem == 2 {
                let mut acc = _mm256_setzero_pd();
                for &r in &indices[s..e] {
                    acc = _mm256_add_pd(acc, load_gh_f64_2(row_gh, (r as usize) * k_outputs + k));
                }
                let cur = load_hist_2(out_sums, k);
                store_hist_2(out_sums, k, _mm256_add_pd(cur, acc));
            } else if rem == 1 {
                let mut acc = _mm_setzero_pd();
                for &r in &indices[s..e] {
                    acc = _mm_add_pd(acc, load_gh_f64_1(&row_gh[(r as usize) * k_outputs + k]));
                }
                let cur = load_hist_1(&out_sums[k]);
                store_hist_1(&mut out_sums[k], _mm_add_pd(cur, acc));
            }
        }
    }

    // ---- AVX-512 Row Scatter Accumulation (Exact Masked ZMM Tails, 0-ULP) ----

    #[inline]
    #[target_feature(enable = "avx512f,avx512vl,avx512dq")]
    fn accum_row_f32_k1(
        hist: &mut [HistBin],
        counts: &mut [u32],
        bin: usize,
        gh: &[GradHess],
        off: usize,
    ) {
        counts[bin] += 1;
        let g = load_gh_f32_1_widen(&gh[off]);
        let h = load_hist_1(&hist[bin]);
        store_hist_1(&mut hist[bin], _mm_add_pd(h, g));
    }

    #[inline]
    #[target_feature(enable = "avx512f,avx512vl,avx512dq")]
    fn accum_row_f32_k2(
        hist: &mut [HistBin],
        counts: &mut [u32],
        bin: usize,
        gh: &[GradHess],
        off: usize,
    ) {
        counts[bin] += 1;
        let g = load_gh_f32_2_widen(gh, off);
        let bo = bin * 2;
        let h = load_hist_2(hist, bo);
        store_hist_2(hist, bo, _mm256_add_pd(h, g));
    }

    #[inline]
    #[target_feature(enable = "avx512f,avx512vl,avx512dq")]
    fn accum_row_f32_k3(
        hist: &mut [HistBin],
        counts: &mut [u32],
        bin: usize,
        gh: &[GradHess],
        off: usize,
    ) {
        counts[bin] += 1;
        let g01 = load_gh_f32_2_widen(gh, off);
        let g2 = load_gh_f32_1_widen(&gh[off + 2]);
        let bo = bin * 3;
        let h01 = load_hist_2(hist, bo);
        let h2 = load_hist_1(&hist[bo + 2]);
        store_hist_2(hist, bo, _mm256_add_pd(h01, g01));
        store_hist_1(&mut hist[bo + 2], _mm_add_pd(h2, g2));
    }

    #[inline]
    #[target_feature(enable = "avx512f,avx512vl,avx512dq")]
    fn accum_row_f32_k4(
        hist: &mut [HistBin],
        counts: &mut [u32],
        bin: usize,
        gh: &[GradHess],
        off: usize,
    ) {
        counts[bin] += 1;
        let g = load_gh_f32_4_widen(gh, off);
        let bo = bin * 4;
        let h = load_hist_4(hist, bo);
        store_hist_4(hist, bo, _mm512_add_pd(h, g));
    }

    #[inline]
    #[target_feature(enable = "avx512f,avx512vl,avx512dq")]
    fn accum_row_f32_k7(
        hist: &mut [HistBin],
        counts: &mut [u32],
        bin: usize,
        gh: &[GradHess],
        off: usize,
    ) {
        counts[bin] += 1;
        let g03 = load_gh_f32_4_widen(gh, off);
        let g45 = load_gh_f32_2_widen(gh, off + 4);
        let g6 = load_gh_f32_1_widen(&gh[off + 6]);
        let bo = bin * 7;
        let h03 = load_hist_4(hist, bo);
        let h45 = load_hist_2(hist, bo + 4);
        let h6 = load_hist_1(&hist[bo + 6]);
        store_hist_4(hist, bo, _mm512_add_pd(h03, g03));
        store_hist_2(hist, bo + 4, _mm256_add_pd(h45, g45));
        store_hist_1(&mut hist[bo + 6], _mm_add_pd(h6, g6));
    }

    #[inline]
    #[target_feature(enable = "avx512f,avx512vl,avx512dq")]
    fn accum_row_f32_dyn(
        hist: &mut [HistBin],
        counts: &mut [u32],
        bin: usize,
        gh: &[GradHess],
        off: usize,
        k_outputs: usize,
    ) {
        counts[bin] += 1;
        let bo = bin * k_outputs;
        let mut k = 0usize;
        while k + 4 <= k_outputs {
            let g = load_gh_f32_4_widen(gh, off + k);
            let h = load_hist_4(hist, bo + k);
            store_hist_4(hist, bo + k, _mm512_add_pd(h, g));
            k += 4;
        }
        let rem = k_outputs - k;
        if rem == 3 {
            let g01 = load_gh_f32_2_widen(gh, off + k);
            let g2 = load_gh_f32_1_widen(&gh[off + k + 2]);
            let h01 = load_hist_2(hist, bo + k);
            let h2 = load_hist_1(&hist[bo + k + 2]);
            store_hist_2(hist, bo + k, _mm256_add_pd(h01, g01));
            store_hist_1(&mut hist[bo + k + 2], _mm_add_pd(h2, g2));
        } else if rem == 2 {
            let g = load_gh_f32_2_widen(gh, off + k);
            let h = load_hist_2(hist, bo + k);
            store_hist_2(hist, bo + k, _mm256_add_pd(h, g));
        } else if rem == 1 {
            let g = load_gh_f32_1_widen(&gh[off + k]);
            let h = load_hist_1(&hist[bo + k]);
            store_hist_1(&mut hist[bo + k], _mm_add_pd(h, g));
        }
    }

    #[inline]
    #[target_feature(enable = "avx512f,avx512vl,avx512dq")]
    fn accum_row_f32_dispatch(
        hist: &mut [HistBin],
        counts: &mut [u32],
        bin: usize,
        gh: &[GradHess],
        off: usize,
        k_outputs: usize,
    ) {
        match k_outputs {
            1 => accum_row_f32_k1(hist, counts, bin, gh, off),
            2 => accum_row_f32_k2(hist, counts, bin, gh, off),
            3 => accum_row_f32_k3(hist, counts, bin, gh, off),
            4 => accum_row_f32_k4(hist, counts, bin, gh, off),
            7 => accum_row_f32_k7(hist, counts, bin, gh, off),
            _ => accum_row_f32_dyn(hist, counts, bin, gh, off, k_outputs),
        }
    }

    #[inline]
    #[target_feature(enable = "avx512f,avx512vl,avx512dq")]
    fn accum_row_f64_dispatch(
        hist: &mut [HistBin],
        counts: &mut [u32],
        bin: usize,
        gh: &[GradHessF64],
        off: usize,
        k_outputs: usize,
    ) {
        counts[bin] += 1;
        let bo = bin * k_outputs;
        let mut k = 0usize;
        while k + 4 <= k_outputs {
            let g = load_gh_f64_4(gh, off + k);
            let h = load_hist_4(hist, bo + k);
            store_hist_4(hist, bo + k, _mm512_add_pd(h, g));
            k += 4;
        }
        let rem = k_outputs - k;
        if rem == 3 {
            let g01 = load_gh_f64_2(gh, off + k);
            let g2 = load_gh_f64_1(&gh[off + k + 2]);
            let h01 = load_hist_2(hist, bo + k);
            let h2 = load_hist_1(&hist[bo + k + 2]);
            store_hist_2(hist, bo + k, _mm256_add_pd(h01, g01));
            store_hist_1(&mut hist[bo + k + 2], _mm_add_pd(h2, g2));
        } else if rem == 2 {
            let g = load_gh_f64_2(gh, off + k);
            let h = load_hist_2(hist, bo + k);
            store_hist_2(hist, bo + k, _mm256_add_pd(h, g));
        } else if rem == 1 {
            let g = load_gh_f64_1(&gh[off + k]);
            let h = load_hist_1(&hist[bo + k]);
            store_hist_1(&mut hist[bo + k], _mm_add_pd(h, g));
        }
    }

    // ---- AVX-512 8-Wide Cancellation Guard ----

    #[inline]
    #[target_feature(enable = "avx512f,avx512vl,avx512dq")]
    fn fast_cancel_ok_8(
        pg: __m512d,
        ph: __m512d,
        bg: __m512d,
        dg: __m512d,
        dh: __m512d,
    ) -> __mmask8 {
        let sign_mask = _mm512_set1_pd(-0.0);
        let inf = _mm512_set1_pd(f64::INFINITY);
        let zero = _mm512_setzero_pd();
        let ratio = _mm512_set1_pd(CANCELLATION_RATIO_LIMIT);
        let r2_safe = _mm512_set1_pd(CANCELLATION_R2_SAFE);
        let mg_lim = _mm512_set1_pd(CANCELLATION_MG_SQ_LIMIT);
        let min_pos = _mm512_set1_pd(f64::MIN_POSITIVE);

        let abs_dg = _mm512_andnot_pd(sign_mask, dg);
        let abs_dh = _mm512_andnot_pd(sign_mask, dh);
        let fin_ok =
            cmp_pd_mask::<_CMP_LT_OQ>(abs_dg, inf) & cmp_pd_mask::<_CMP_LT_OQ>(abs_dh, inf);
        let hess_nonneg = cmp_pd_mask::<_CMP_GE_OQ>(dh, zero);
        let hess_ratio_ok = cmp_pd_mask::<_CMP_LE_OQ>(ph, _mm512_mul_pd(ratio, dh));

        let mg = max_pd_512(
            _mm512_andnot_pd(sign_mask, pg),
            _mm512_andnot_pd(sign_mask, bg),
        );
        let grad_lin_ok = cmp_pd_mask::<_CMP_LE_OQ>(mg, _mm512_mul_pd(ratio, abs_dg));
        let grad_sq_ok = cmp_pd_mask::<_CMP_LE_OQ>(mg, mg_lim)
            & cmp_pd_mask::<_CMP_GE_OQ>(dh, min_pos)
            & cmp_pd_mask::<_CMP_LE_OQ>(_mm512_mul_pd(mg, mg), _mm512_mul_pd(r2_safe, dh));

        fin_ok & hess_nonneg & hess_ratio_ok & (grad_lin_ok | grad_sq_ok)
    }

    #[target_feature(enable = "avx512f,avx512vl,avx512dq")]
    pub(super) fn reconstruct_mfb(
        hist: &mut [HistBin],
        counts: &mut [u32],
        nb: usize,
        mfb: usize,
        k_outputs: usize,
        cell_sums: &[HistBin],
        cell_count: u32,
    ) -> SubtractionStatus {
        let mut other_cnt = 0u64;
        for (b, &c) in counts.iter().enumerate().take(nb) {
            if b != mfb {
                other_cnt += u64::from(c);
            }
        }
        if other_cnt > u64::from(cell_count) {
            return SubtractionStatus::NeedsRecompute;
        }
        let mfb_cnt = cell_count - (other_cnt as u32);
        counts[mfb] = mfb_cnt;
        let mfb_off = mfb * k_outputs;
        if mfb_cnt == 0 {
            if k_outputs == 1 {
                store_hist_1(&mut hist[mfb], _mm_setzero_pd());
                return SubtractionStatus::Exact;
            }
            let z = _mm512_setzero_pd();
            let mut k = 0usize;
            while k + 4 <= k_outputs {
                store_hist_4(hist, mfb_off + k, z);
                k += 4;
            }
            let rem = k_outputs - k;
            if rem > 0 {
                zero_hist_tail(hist, mfb_off + k, rem);
            }
            return SubtractionStatus::Exact;
        }
        if k_outputs == 1 {
            let mut s = _mm_setzero_pd();
            for (b, &c) in counts.iter().enumerate().take(nb) {
                if b != mfb && c > 0 {
                    s = _mm_add_pd(s, load_hist_1(&hist[b]));
                }
            }
            let p = load_hist_1(&cell_sums[0]);
            let d = _mm_sub_pd(p, s);
            let mut s_bin = HistBin::zero();
            let mut d_bin = HistBin::zero();
            store_hist_1(&mut s_bin, s);
            store_hist_1(&mut d_bin, d);
            if super::check_bin_cancellation(cell_sums[0], s_bin, d_bin) {
                return SubtractionStatus::NeedsRecompute;
            }
            hist[mfb] = d_bin;
            return SubtractionStatus::Exact;
        }

        let mut k_base = 0usize;
        while k_base < k_outputs {
            let n = (k_outputs - k_base).min(8);
            let m_k = ((1u16 << n) - 1) as __mmask8;
            let lo_bins = n.min(4);
            let hi_bins = n.saturating_sub(4);
            let lo_mask = ((1u16 << (2 * lo_bins)) - 1) as __mmask8;
            let hi_mask = if hi_bins > 0 {
                ((1u16 << (2 * hi_bins)) - 1) as __mmask8
            } else {
                0
            };

            let mut s_lo = _mm512_setzero_pd();
            let mut s_hi = _mm512_setzero_pd();
            for (b, &c) in counts.iter().enumerate().take(nb) {
                if b != mfb && c > 0 {
                    let off = b * k_outputs + k_base;
                    let v_lo = if lo_bins == 4 {
                        load_hist_4(hist, off)
                    } else {
                        maskz_load_hist(hist, off, lo_bins, lo_mask)
                    };
                    s_lo = _mm512_add_pd(s_lo, v_lo);
                    if hi_bins > 0 {
                        let v_hi = if hi_bins == 4 {
                            load_hist_4(hist, off + 4)
                        } else {
                            maskz_load_hist(hist, off + 4, hi_bins, hi_mask)
                        };
                        s_hi = _mm512_add_pd(s_hi, v_hi);
                    }
                }
            }

            let p_lo = if lo_bins == 4 {
                load_hist_4(cell_sums, k_base)
            } else {
                maskz_load_hist(cell_sums, k_base, lo_bins, lo_mask)
            };
            let p_hi = if hi_bins == 4 {
                load_hist_4(cell_sums, k_base + 4)
            } else if hi_bins > 0 {
                maskz_load_hist(cell_sums, k_base + 4, hi_bins, hi_mask)
            } else {
                _mm512_setzero_pd()
            };
            let d_lo = _mm512_sub_pd(p_lo, s_lo);
            let d_hi = _mm512_sub_pd(p_hi, s_hi);

            let (pg, ph) = deinterleave_8_hist(p_lo, p_hi);
            let (bg, _bh) = deinterleave_8_hist(s_lo, s_hi);
            let (dg, dh) = deinterleave_8_hist(d_lo, d_hi);
            let ok = fast_cancel_ok_8(pg, ph, bg, dg, dh);
            if (ok & m_k) != m_k {
                let mut s_arr = [HistBin::zero(); 8];
                let mut d_arr = [HistBin::zero(); 8];
                store_hist_4(&mut s_arr, 0, s_lo);
                store_hist_4(&mut s_arr, 4, s_hi);
                store_hist_4(&mut d_arr, 0, d_lo);
                store_hist_4(&mut d_arr, 4, d_hi);
                let bad = (!ok) & m_k;
                for lane in 0..n {
                    if ((bad >> lane) & 1) != 0
                        && check_bin_cancellation_exact(
                            cell_sums[k_base + lane],
                            s_arr[lane],
                            d_arr[lane],
                        )
                    {
                        return SubtractionStatus::NeedsRecompute;
                    }
                }
            }

            if lo_bins == 4 {
                store_hist_4(hist, mfb_off + k_base, d_lo);
            } else {
                store_hist_tail(hist, mfb_off + k_base, lo_bins, d_lo);
            }
            if hi_bins == 4 {
                store_hist_4(hist, mfb_off + k_base + 4, d_hi);
            } else if hi_bins > 0 {
                store_hist_tail(hist, mfb_off + k_base + 4, hi_bins, d_hi);
            }
            k_base += n;
        }
        SubtractionStatus::Exact
    }

    // ---- AVX-512 Column & Bundle Builders ----

    /// Cleanly isolated L1d-resident `K_TILE = 4` (`16 KiB` 64-byte-aligned stack tile)
    /// `DenseU8` contiguous vector histogram scatter (`GradHess`, `0`-ULP ascending order).
    ///
    /// Each `tile_bins[b]` is a 64-byte-aligned single cache line (`4 * HistBin = 8 * f64 = 1 ZMM`),
    /// enabling aligned `_mm512_load_pd` / `_mm512_add_pd` / `_mm512_store_pd` with 100% L1d hits.
    #[target_feature(enable = "avx512f,avx512vl,avx512dq")]
    fn accum_dense_u8_contig_k4_tiled_f32(
        bslice: &[u8],
        nb: usize,
        ordered_gh: &[GradHess],
        k_outputs: usize,
        hist: &mut [HistBin],
        counts: &mut [u32],
    ) {
        let n = bslice.len();
        let n4 = n & !3usize;
        let mut tile = CacheLineAligned::new([[HistBin::zero(); 4]; 256]);
        let tile_bins = &mut (*tile)[..nb];

        let mut k0 = 0usize;
        while k0 + 4 <= k_outputs {
            if k0 > 0 {
                for row in tile_bins.iter_mut() {
                    store_tile4_aligned(row, _mm512_setzero_pd());
                }
            }
            let mut i = 0usize;
            while i < n4 {
                let b0 = usize::from(bslice[i]);
                let b1 = usize::from(bslice[i + 1]);
                let b2 = usize::from(bslice[i + 2]);
                let b3 = usize::from(bslice[i + 3]);
                if k0 == 0 {
                    counts[b0] += 1;
                    counts[b1] += 1;
                    counts[b2] += 1;
                    counts[b3] += 1;
                }
                let off0 = i * k_outputs + k0;
                let g0 = load_gh_f32_4_widen(ordered_gh, off0);
                let h0 = load_tile4_aligned(&tile_bins[b0]);
                store_tile4_aligned(&mut tile_bins[b0], _mm512_add_pd(h0, g0));

                let off1 = off0 + k_outputs;
                let g1 = load_gh_f32_4_widen(ordered_gh, off1);
                let h1 = load_tile4_aligned(&tile_bins[b1]);
                store_tile4_aligned(&mut tile_bins[b1], _mm512_add_pd(h1, g1));

                let off2 = off1 + k_outputs;
                let g2 = load_gh_f32_4_widen(ordered_gh, off2);
                let h2 = load_tile4_aligned(&tile_bins[b2]);
                store_tile4_aligned(&mut tile_bins[b2], _mm512_add_pd(h2, g2));

                let off3 = off2 + k_outputs;
                let g3 = load_gh_f32_4_widen(ordered_gh, off3);
                let h3 = load_tile4_aligned(&tile_bins[b3]);
                store_tile4_aligned(&mut tile_bins[b3], _mm512_add_pd(h3, g3));
                i += 4;
            }
            while i < n {
                let b = usize::from(bslice[i]);
                if k0 == 0 {
                    counts[b] += 1;
                }
                let off = i * k_outputs + k0;
                let g = load_gh_f32_4_widen(ordered_gh, off);
                let h = load_tile4_aligned(&tile_bins[b]);
                store_tile4_aligned(&mut tile_bins[b], _mm512_add_pd(h, g));
                i += 1;
            }
            for (b, row) in tile_bins.iter().enumerate() {
                store_hist_4(hist, b * k_outputs + k0, load_tile4_aligned(row));
            }
            k0 += 4;
        }

        let rem = k_outputs - k0;
        if rem > 0 {
            for row in tile_bins.iter_mut() {
                store_tile4_aligned(row, _mm512_setzero_pd());
            }
            match rem {
                3 => {
                    for (pos, &b_u8) in bslice.iter().enumerate() {
                        let b = usize::from(b_u8);
                        let off = pos * k_outputs + k0;
                        let g01 = load_gh_f32_2_widen(ordered_gh, off);
                        let g2 = load_gh_f32_1_widen(&ordered_gh[off + 2]);
                        let h01 = load_hist_2(&tile_bins[b], 0);
                        let h2 = load_hist_1(&tile_bins[b][2]);
                        store_hist_2(&mut tile_bins[b], 0, _mm256_add_pd(h01, g01));
                        store_hist_1(&mut tile_bins[b][2], _mm_add_pd(h2, g2));
                    }
                    for (b, row) in tile_bins.iter().enumerate() {
                        let dst = b * k_outputs + k0;
                        store_hist_2(hist, dst, load_hist_2(row, 0));
                        store_hist_1(&mut hist[dst + 2], load_hist_1(&row[2]));
                    }
                }
                2 => {
                    for (pos, &b_u8) in bslice.iter().enumerate() {
                        let b = usize::from(b_u8);
                        let off = pos * k_outputs + k0;
                        let g01 = load_gh_f32_2_widen(ordered_gh, off);
                        let h01 = load_hist_2(&tile_bins[b], 0);
                        store_hist_2(&mut tile_bins[b], 0, _mm256_add_pd(h01, g01));
                    }
                    for (b, row) in tile_bins.iter().enumerate() {
                        let dst = b * k_outputs + k0;
                        store_hist_2(hist, dst, load_hist_2(row, 0));
                    }
                }
                _ => {
                    for (pos, &b_u8) in bslice.iter().enumerate() {
                        let b = usize::from(b_u8);
                        let off = pos * k_outputs + k0;
                        let g0 = load_gh_f32_1_widen(&ordered_gh[off]);
                        let h0 = load_hist_1(&tile_bins[b][0]);
                        store_hist_1(&mut tile_bins[b][0], _mm_add_pd(h0, g0));
                    }
                    for (b, row) in tile_bins.iter().enumerate() {
                        let dst = b * k_outputs + k0;
                        store_hist_1(&mut hist[dst], load_hist_1(&row[0]));
                    }
                }
            }
        }
    }

    /// Cleanly isolated L1d-resident `K_TILE = 4` (`16 KiB` 64-byte-aligned stack tile)
    /// `DenseU8` indexed vector histogram scatter (`GradHess`, `0`-ULP ascending order).
    #[target_feature(enable = "avx512f,avx512vl,avx512dq")]
    fn accum_dense_u8_indexed_k4_tiled_f32(
        bins: &[u8],
        nb: usize,
        indices: &[u32],
        ordered_gh: &[GradHess],
        k_outputs: usize,
        hist: &mut [HistBin],
        counts: &mut [u32],
    ) {
        let n = indices.len();
        let n4 = n & !3usize;
        let mut tile = CacheLineAligned::new([[HistBin::zero(); 4]; 256]);
        let tile_bins = &mut (*tile)[..nb];

        let mut k0 = 0usize;
        while k0 + 4 <= k_outputs {
            if k0 > 0 {
                for row in tile_bins.iter_mut() {
                    store_tile4_aligned(row, _mm512_setzero_pd());
                }
            }
            let mut i = 0usize;
            while i < n4 {
                let b0 = usize::from(bins[indices[i] as usize]);
                let b1 = usize::from(bins[indices[i + 1] as usize]);
                let b2 = usize::from(bins[indices[i + 2] as usize]);
                let b3 = usize::from(bins[indices[i + 3] as usize]);
                if k0 == 0 {
                    counts[b0] += 1;
                    counts[b1] += 1;
                    counts[b2] += 1;
                    counts[b3] += 1;
                }
                let off0 = i * k_outputs + k0;
                let g0 = load_gh_f32_4_widen(ordered_gh, off0);
                let h0 = load_tile4_aligned(&tile_bins[b0]);
                store_tile4_aligned(&mut tile_bins[b0], _mm512_add_pd(h0, g0));

                let off1 = off0 + k_outputs;
                let g1 = load_gh_f32_4_widen(ordered_gh, off1);
                let h1 = load_tile4_aligned(&tile_bins[b1]);
                store_tile4_aligned(&mut tile_bins[b1], _mm512_add_pd(h1, g1));

                let off2 = off1 + k_outputs;
                let g2 = load_gh_f32_4_widen(ordered_gh, off2);
                let h2 = load_tile4_aligned(&tile_bins[b2]);
                store_tile4_aligned(&mut tile_bins[b2], _mm512_add_pd(h2, g2));

                let off3 = off2 + k_outputs;
                let g3 = load_gh_f32_4_widen(ordered_gh, off3);
                let h3 = load_tile4_aligned(&tile_bins[b3]);
                store_tile4_aligned(&mut tile_bins[b3], _mm512_add_pd(h3, g3));
                i += 4;
            }
            while i < n {
                let b = usize::from(bins[indices[i] as usize]);
                if k0 == 0 {
                    counts[b] += 1;
                }
                let off = i * k_outputs + k0;
                let g = load_gh_f32_4_widen(ordered_gh, off);
                let h = load_tile4_aligned(&tile_bins[b]);
                store_tile4_aligned(&mut tile_bins[b], _mm512_add_pd(h, g));
                i += 1;
            }
            for (b, row) in tile_bins.iter().enumerate() {
                store_hist_4(hist, b * k_outputs + k0, load_tile4_aligned(row));
            }
            k0 += 4;
        }

        let rem = k_outputs - k0;
        if rem > 0 {
            for row in tile_bins.iter_mut() {
                store_tile4_aligned(row, _mm512_setzero_pd());
            }
            match rem {
                3 => {
                    for (pos, &r_u32) in indices.iter().enumerate() {
                        let b = usize::from(bins[r_u32 as usize]);
                        let off = pos * k_outputs + k0;
                        let g01 = load_gh_f32_2_widen(ordered_gh, off);
                        let g2 = load_gh_f32_1_widen(&ordered_gh[off + 2]);
                        let h01 = load_hist_2(&tile_bins[b], 0);
                        let h2 = load_hist_1(&tile_bins[b][2]);
                        store_hist_2(&mut tile_bins[b], 0, _mm256_add_pd(h01, g01));
                        store_hist_1(&mut tile_bins[b][2], _mm_add_pd(h2, g2));
                    }
                    for (b, row) in tile_bins.iter().enumerate() {
                        let dst = b * k_outputs + k0;
                        store_hist_2(hist, dst, load_hist_2(row, 0));
                        store_hist_1(&mut hist[dst + 2], load_hist_1(&row[2]));
                    }
                }
                2 => {
                    for (pos, &r_u32) in indices.iter().enumerate() {
                        let b = usize::from(bins[r_u32 as usize]);
                        let off = pos * k_outputs + k0;
                        let g01 = load_gh_f32_2_widen(ordered_gh, off);
                        let h01 = load_hist_2(&tile_bins[b], 0);
                        store_hist_2(&mut tile_bins[b], 0, _mm256_add_pd(h01, g01));
                    }
                    for (b, row) in tile_bins.iter().enumerate() {
                        let dst = b * k_outputs + k0;
                        store_hist_2(hist, dst, load_hist_2(row, 0));
                    }
                }
                _ => {
                    for (pos, &r_u32) in indices.iter().enumerate() {
                        let b = usize::from(bins[r_u32 as usize]);
                        let off = pos * k_outputs + k0;
                        let g0 = load_gh_f32_1_widen(&ordered_gh[off]);
                        let h0 = load_hist_1(&tile_bins[b][0]);
                        store_hist_1(&mut tile_bins[b][0], _mm_add_pd(h0, g0));
                    }
                    for (b, row) in tile_bins.iter().enumerate() {
                        let dst = b * k_outputs + k0;
                        store_hist_1(&mut hist[dst], load_hist_1(&row[0]));
                    }
                }
            }
        }
    }

    #[target_feature(enable = "avx512f,avx512vl,avx512dq")]
    fn accum_dense_u8_contig_f32(
        bslice: &[u8],
        nb: usize,
        ordered_gh: &[GradHess],
        k_outputs: usize,
        hist: &mut [HistBin],
        counts: &mut [u32],
    ) -> Result<()> {
        const CTX: &str = "build_vector_column_histogram_contiguous";
        let n = bslice.len();
        if nb < 256 {
            for (pos, &b_u8) in bslice.iter().enumerate() {
                if usize::from(b_u8) >= nb {
                    return Err(invalid_bin_error(CTX, pos, u16::from(b_u8), nb as u16));
                }
            }
        }
        if super::should_tile_k4(nb, k_outputs, n) {
            accum_dense_u8_contig_k4_tiled_f32(bslice, nb, ordered_gh, k_outputs, hist, counts);
            return Ok(());
        }
        macro_rules! unroll4 {
            ($k:expr, $f:ident) => {{
                let mut i = 0usize;
                let n4 = n & !3usize;
                while i < n4 {
                    let b0 = usize::from(bslice[i]);
                    let b1 = usize::from(bslice[i + 1]);
                    let b2 = usize::from(bslice[i + 2]);
                    let b3 = usize::from(bslice[i + 3]);
                    let g_off = i * $k;
                    $f(hist, counts, b0, ordered_gh, g_off);
                    $f(hist, counts, b1, ordered_gh, g_off + $k);
                    $f(hist, counts, b2, ordered_gh, g_off + 2 * $k);
                    $f(hist, counts, b3, ordered_gh, g_off + 3 * $k);
                    i += 4;
                }
                while i < n {
                    $f(hist, counts, usize::from(bslice[i]), ordered_gh, i * $k);
                    i += 1;
                }
            }};
        }
        match k_outputs {
            1 => unroll4!(1, accum_row_f32_k1),
            2 => unroll4!(2, accum_row_f32_k2),
            3 => unroll4!(3, accum_row_f32_k3),
            4 => unroll4!(4, accum_row_f32_k4),
            7 => unroll4!(7, accum_row_f32_k7),
            _ => {
                for (pos, &b) in bslice.iter().enumerate() {
                    accum_row_f32_dyn(
                        hist,
                        counts,
                        usize::from(b),
                        ordered_gh,
                        pos * k_outputs,
                        k_outputs,
                    );
                }
            }
        }
        Ok(())
    }

    #[target_feature(enable = "avx512f,avx512vl,avx512dq")]
    fn accum_dense_u8_indexed_f32(
        bins: &[u8],
        nb: usize,
        indices: &[u32],
        ordered_gh: &[GradHess],
        k_outputs: usize,
        hist: &mut [HistBin],
        counts: &mut [u32],
    ) -> Result<()> {
        const CTX: &str = "build_vector_column_histogram_indexed";
        let num_rows = bins.len();
        let n = indices.len();
        for (pos, &r_u32) in indices.iter().enumerate() {
            let r = r_u32 as usize;
            if r >= num_rows {
                return Err(oob_row_error(CTX, r_u32, num_rows));
            }
            if nb < 256 && usize::from(bins[r]) >= nb {
                return Err(invalid_bin_error(CTX, pos, u16::from(bins[r]), nb as u16));
            }
        }
        if super::should_tile_k4(nb, k_outputs, n) {
            accum_dense_u8_indexed_k4_tiled_f32(
                bins, nb, indices, ordered_gh, k_outputs, hist, counts,
            );
            return Ok(());
        }
        macro_rules! unroll4 {
            ($k:expr, $f:ident) => {{
                let mut i = 0usize;
                let n4 = n & !3usize;
                while i < n4 {
                    let b0 = usize::from(bins[indices[i] as usize]);
                    let b1 = usize::from(bins[indices[i + 1] as usize]);
                    let b2 = usize::from(bins[indices[i + 2] as usize]);
                    let b3 = usize::from(bins[indices[i + 3] as usize]);
                    let g_off = i * $k;
                    $f(hist, counts, b0, ordered_gh, g_off);
                    $f(hist, counts, b1, ordered_gh, g_off + $k);
                    $f(hist, counts, b2, ordered_gh, g_off + 2 * $k);
                    $f(hist, counts, b3, ordered_gh, g_off + 3 * $k);
                    i += 4;
                }
                while i < n {
                    let b = usize::from(bins[indices[i] as usize]);
                    $f(hist, counts, b, ordered_gh, i * $k);
                    i += 1;
                }
            }};
        }
        match k_outputs {
            1 => unroll4!(1, accum_row_f32_k1),
            2 => unroll4!(2, accum_row_f32_k2),
            3 => unroll4!(3, accum_row_f32_k3),
            4 => unroll4!(4, accum_row_f32_k4),
            7 => unroll4!(7, accum_row_f32_k7),
            _ => {
                for (pos, &r_u32) in indices.iter().enumerate() {
                    accum_row_f32_dyn(
                        hist,
                        counts,
                        usize::from(bins[r_u32 as usize]),
                        ordered_gh,
                        pos * k_outputs,
                        k_outputs,
                    );
                }
            }
        }
        Ok(())
    }

    #[allow(clippy::too_many_arguments)]
    #[target_feature(enable = "avx512f,avx512vl,avx512dq")]
    pub(super) fn build_col_contig_f32(
        col: &FeatureColumn,
        meta: &FeatureColumnMeta,
        row_range: Range<usize>,
        ordered_gh: &[GradHess],
        k_outputs: usize,
        cell_sums: &[HistBin],
        reconstruct_sparse_mfb: bool,
        out_hist: &mut [HistBin],
        out_counts: &mut [u32],
    ) -> Result<()> {
        const CTX: &str = "build_vector_column_histogram_contiguous";
        let nb = usize::from(meta.num_bins);
        out_hist[..nb * k_outputs].fill(HistBin::zero());
        out_counts[..nb].fill(0);
        let len = row_range.len();
        if len == 0 {
            return Ok(());
        }
        let start = row_range.start;
        let end = row_range.end;
        match col {
            FeatureColumn::Trivial { .. } => {
                out_counts[0] = len as u32;
                if reconstruct_sparse_mfb {
                    out_hist[..k_outputs].copy_from_slice(&cell_sums[..k_outputs]);
                }
            }
            FeatureColumn::DenseU4 { packed_bins, .. } => {
                for pos in 0..len {
                    let b = usize::from(unpack_u4_nibble(packed_bins, start + pos));
                    if b >= nb {
                        return Err(invalid_bin_error(CTX, pos, b as u16, meta.num_bins));
                    }
                    accum_row_f32_dispatch(
                        out_hist,
                        out_counts,
                        b,
                        ordered_gh,
                        pos * k_outputs,
                        k_outputs,
                    );
                }
            }
            FeatureColumn::DenseU8 { bins } => {
                accum_dense_u8_contig_f32(
                    &bins[start..end],
                    nb,
                    ordered_gh,
                    k_outputs,
                    out_hist,
                    out_counts,
                )?;
            }
            FeatureColumn::DenseU16 { bins } => {
                for (pos, &b_u16) in bins[start..end].iter().enumerate() {
                    let b = usize::from(b_u16);
                    if b >= nb {
                        return Err(invalid_bin_error(CTX, pos, b_u16, meta.num_bins));
                    }
                    accum_row_f32_dispatch(
                        out_hist,
                        out_counts,
                        b,
                        ordered_gh,
                        pos * k_outputs,
                        k_outputs,
                    );
                }
            }
            FeatureColumn::SparseU8 {
                row_indices,
                bins,
                most_freq_bin,
                ..
            } => {
                let mfb = usize::from(*most_freq_bin);
                if mfb >= nb {
                    return Err(invalid_bin_error(
                        CTX,
                        0,
                        u16::from(*most_freq_bin),
                        meta.num_bins,
                    ));
                }
                let sp_start = row_indices.partition_point(|&r| (r as usize) < start);
                let mut sp = sp_start;
                while sp < row_indices.len() {
                    let r = row_indices[sp] as usize;
                    if r >= end {
                        break;
                    }
                    let b = usize::from(bins[sp]);
                    if b >= nb {
                        return Err(invalid_bin_error(CTX, r - start, b as u16, meta.num_bins));
                    }
                    accum_row_f32_dispatch(
                        out_hist,
                        out_counts,
                        b,
                        ordered_gh,
                        (r - start) * k_outputs,
                        k_outputs,
                    );
                    sp += 1;
                }
                if reconstruct_sparse_mfb
                    && reconstruct_mfb(
                        out_hist, out_counts, nb, mfb, k_outputs, cell_sums, len as u32,
                    ) == SubtractionStatus::NeedsRecompute
                {
                    out_hist[..nb * k_outputs].fill(HistBin::zero());
                    out_counts[..nb].fill(0);
                    let mut sp2 = sp_start;
                    for pos in 0..len {
                        let r = start + pos;
                        while sp2 < row_indices.len() && (row_indices[sp2] as usize) < r {
                            sp2 += 1;
                        }
                        let b = if sp2 < row_indices.len() && (row_indices[sp2] as usize) == r {
                            let val = usize::from(bins[sp2]);
                            sp2 += 1;
                            val
                        } else {
                            mfb
                        };
                        accum_row_f32_dispatch(
                            out_hist,
                            out_counts,
                            b,
                            ordered_gh,
                            pos * k_outputs,
                            k_outputs,
                        );
                    }
                }
            }
            FeatureColumn::SparseU16 {
                row_indices,
                bins,
                most_freq_bin,
                ..
            } => {
                let mfb = usize::from(*most_freq_bin);
                if mfb >= nb {
                    return Err(invalid_bin_error(CTX, 0, *most_freq_bin, meta.num_bins));
                }
                let sp_start = row_indices.partition_point(|&r| (r as usize) < start);
                let mut sp = sp_start;
                while sp < row_indices.len() {
                    let r = row_indices[sp] as usize;
                    if r >= end {
                        break;
                    }
                    let b = usize::from(bins[sp]);
                    if b >= nb {
                        return Err(invalid_bin_error(CTX, r - start, b as u16, meta.num_bins));
                    }
                    accum_row_f32_dispatch(
                        out_hist,
                        out_counts,
                        b,
                        ordered_gh,
                        (r - start) * k_outputs,
                        k_outputs,
                    );
                    sp += 1;
                }
                if reconstruct_sparse_mfb
                    && reconstruct_mfb(
                        out_hist, out_counts, nb, mfb, k_outputs, cell_sums, len as u32,
                    ) == SubtractionStatus::NeedsRecompute
                {
                    out_hist[..nb * k_outputs].fill(HistBin::zero());
                    out_counts[..nb].fill(0);
                    let mut sp2 = sp_start;
                    for pos in 0..len {
                        let r = start + pos;
                        while sp2 < row_indices.len() && (row_indices[sp2] as usize) < r {
                            sp2 += 1;
                        }
                        let b = if sp2 < row_indices.len() && (row_indices[sp2] as usize) == r {
                            let val = usize::from(bins[sp2]);
                            sp2 += 1;
                            val
                        } else {
                            mfb
                        };
                        accum_row_f32_dispatch(
                            out_hist,
                            out_counts,
                            b,
                            ordered_gh,
                            pos * k_outputs,
                            k_outputs,
                        );
                    }
                }
            }
        }
        Ok(())
    }

    #[allow(clippy::too_many_arguments)]
    #[target_feature(enable = "avx512f,avx512vl,avx512dq")]
    pub(super) fn build_col_indexed_f32(
        col: &FeatureColumn,
        meta: &FeatureColumnMeta,
        indices: &[u32],
        indices_sorted: bool,
        ordered_gh: &[GradHess],
        k_outputs: usize,
        cell_sums: &[HistBin],
        reconstruct_sparse_mfb: bool,
        out_hist: &mut [HistBin],
        out_counts: &mut [u32],
    ) -> Result<()> {
        const CTX: &str = "build_vector_column_histogram_indexed";
        let nb = usize::from(meta.num_bins);
        out_hist[..nb * k_outputs].fill(HistBin::zero());
        out_counts[..nb].fill(0);
        let len = indices.len();
        if len == 0 {
            return Ok(());
        }
        let num_rows = col.num_rows();
        match col {
            FeatureColumn::Trivial { .. } => {
                for &r_u32 in indices {
                    if (r_u32 as usize) >= num_rows {
                        return Err(oob_row_error(CTX, r_u32, num_rows));
                    }
                }
                out_counts[0] = len as u32;
                if reconstruct_sparse_mfb {
                    out_hist[..k_outputs].copy_from_slice(&cell_sums[..k_outputs]);
                }
            }
            FeatureColumn::DenseU4 { packed_bins, .. } => {
                for (pos, &r_u32) in indices.iter().enumerate() {
                    let r = r_u32 as usize;
                    if r >= num_rows {
                        return Err(oob_row_error(CTX, r_u32, num_rows));
                    }
                    let b = usize::from(unpack_u4_nibble(packed_bins, r));
                    if b >= nb {
                        return Err(invalid_bin_error(CTX, pos, b as u16, meta.num_bins));
                    }
                    accum_row_f32_dispatch(
                        out_hist,
                        out_counts,
                        b,
                        ordered_gh,
                        pos * k_outputs,
                        k_outputs,
                    );
                }
            }
            FeatureColumn::DenseU8 { bins } => {
                accum_dense_u8_indexed_f32(
                    bins, nb, indices, ordered_gh, k_outputs, out_hist, out_counts,
                )?;
            }
            FeatureColumn::DenseU16 { bins } => {
                for (pos, &r_u32) in indices.iter().enumerate() {
                    let r = r_u32 as usize;
                    if r >= num_rows {
                        return Err(oob_row_error(CTX, r_u32, num_rows));
                    }
                    let b = usize::from(bins[r]);
                    if b >= nb {
                        return Err(invalid_bin_error(CTX, pos, b as u16, meta.num_bins));
                    }
                    accum_row_f32_dispatch(
                        out_hist,
                        out_counts,
                        b,
                        ordered_gh,
                        pos * k_outputs,
                        k_outputs,
                    );
                }
            }
            FeatureColumn::SparseU8 {
                row_indices,
                bins,
                most_freq_bin,
                ..
            } => {
                let mfb = usize::from(*most_freq_bin);
                if mfb >= nb {
                    return Err(invalid_bin_error(
                        CTX,
                        0,
                        u16::from(*most_freq_bin),
                        meta.num_bins,
                    ));
                }
                if indices_sorted {
                    let first_r = indices[0] as usize;
                    let mut sp = row_indices.partition_point(|&sr| (sr as usize) < first_r);
                    for (pos, &r_u32) in indices.iter().enumerate() {
                        let r = r_u32 as usize;
                        if r >= num_rows {
                            return Err(oob_row_error(CTX, r_u32, num_rows));
                        }
                        if sp < row_indices.len() && (row_indices[sp] as usize) < r {
                            let next = sp + 1;
                            if next < row_indices.len() && (row_indices[next] as usize) < r {
                                sp += row_indices[sp..].partition_point(|&sr| (sr as usize) < r);
                            } else {
                                sp = next;
                            }
                        }
                        if sp < row_indices.len() && (row_indices[sp] as usize) == r {
                            let val = usize::from(bins[sp]);
                            if val >= nb {
                                return Err(invalid_bin_error(CTX, pos, val as u16, meta.num_bins));
                            }
                            sp += 1;
                            accum_row_f32_dispatch(
                                out_hist,
                                out_counts,
                                val,
                                ordered_gh,
                                pos * k_outputs,
                                k_outputs,
                            );
                        }
                    }
                } else {
                    for (pos, &r_u32) in indices.iter().enumerate() {
                        if (r_u32 as usize) >= num_rows {
                            return Err(oob_row_error(CTX, r_u32, num_rows));
                        }
                        if let Ok(sp) = row_indices.binary_search(&r_u32) {
                            let val = usize::from(bins[sp]);
                            if val >= nb {
                                return Err(invalid_bin_error(CTX, pos, val as u16, meta.num_bins));
                            }
                            accum_row_f32_dispatch(
                                out_hist,
                                out_counts,
                                val,
                                ordered_gh,
                                pos * k_outputs,
                                k_outputs,
                            );
                        }
                    }
                }
                if reconstruct_sparse_mfb
                    && reconstruct_mfb(
                        out_hist, out_counts, nb, mfb, k_outputs, cell_sums, len as u32,
                    ) == SubtractionStatus::NeedsRecompute
                {
                    out_hist[..nb * k_outputs].fill(HistBin::zero());
                    out_counts[..nb].fill(0);
                    if indices_sorted {
                        let first_r = indices[0] as usize;
                        let mut sp = row_indices.partition_point(|&sr| (sr as usize) < first_r);
                        for (pos, &r_u32) in indices.iter().enumerate() {
                            let r = r_u32 as usize;
                            if sp < row_indices.len() && (row_indices[sp] as usize) < r {
                                let next = sp + 1;
                                if next < row_indices.len() && (row_indices[next] as usize) < r {
                                    sp +=
                                        row_indices[sp..].partition_point(|&sr| (sr as usize) < r);
                                } else {
                                    sp = next;
                                }
                            }
                            let b = if sp < row_indices.len() && (row_indices[sp] as usize) == r {
                                let val = usize::from(bins[sp]);
                                sp += 1;
                                val
                            } else {
                                mfb
                            };
                            accum_row_f32_dispatch(
                                out_hist,
                                out_counts,
                                b,
                                ordered_gh,
                                pos * k_outputs,
                                k_outputs,
                            );
                        }
                    } else {
                        for (pos, &r_u32) in indices.iter().enumerate() {
                            let b = match row_indices.binary_search(&r_u32) {
                                Ok(sp) => usize::from(bins[sp]),
                                Err(_) => mfb,
                            };
                            accum_row_f32_dispatch(
                                out_hist,
                                out_counts,
                                b,
                                ordered_gh,
                                pos * k_outputs,
                                k_outputs,
                            );
                        }
                    }
                }
            }
            FeatureColumn::SparseU16 {
                row_indices,
                bins,
                most_freq_bin,
                ..
            } => {
                let mfb = usize::from(*most_freq_bin);
                if mfb >= nb {
                    return Err(invalid_bin_error(CTX, 0, *most_freq_bin, meta.num_bins));
                }
                if indices_sorted {
                    let first_r = indices[0] as usize;
                    let mut sp = row_indices.partition_point(|&sr| (sr as usize) < first_r);
                    for (pos, &r_u32) in indices.iter().enumerate() {
                        let r = r_u32 as usize;
                        if r >= num_rows {
                            return Err(oob_row_error(CTX, r_u32, num_rows));
                        }
                        if sp < row_indices.len() && (row_indices[sp] as usize) < r {
                            let next = sp + 1;
                            if next < row_indices.len() && (row_indices[next] as usize) < r {
                                sp += row_indices[sp..].partition_point(|&sr| (sr as usize) < r);
                            } else {
                                sp = next;
                            }
                        }
                        if sp < row_indices.len() && (row_indices[sp] as usize) == r {
                            let val = usize::from(bins[sp]);
                            if val >= nb {
                                return Err(invalid_bin_error(CTX, pos, val as u16, meta.num_bins));
                            }
                            sp += 1;
                            accum_row_f32_dispatch(
                                out_hist,
                                out_counts,
                                val,
                                ordered_gh,
                                pos * k_outputs,
                                k_outputs,
                            );
                        }
                    }
                } else {
                    for (pos, &r_u32) in indices.iter().enumerate() {
                        if (r_u32 as usize) >= num_rows {
                            return Err(oob_row_error(CTX, r_u32, num_rows));
                        }
                        if let Ok(sp) = row_indices.binary_search(&r_u32) {
                            let val = usize::from(bins[sp]);
                            if val >= nb {
                                return Err(invalid_bin_error(CTX, pos, val as u16, meta.num_bins));
                            }
                            accum_row_f32_dispatch(
                                out_hist,
                                out_counts,
                                val,
                                ordered_gh,
                                pos * k_outputs,
                                k_outputs,
                            );
                        }
                    }
                }
                if reconstruct_sparse_mfb
                    && reconstruct_mfb(
                        out_hist, out_counts, nb, mfb, k_outputs, cell_sums, len as u32,
                    ) == SubtractionStatus::NeedsRecompute
                {
                    out_hist[..nb * k_outputs].fill(HistBin::zero());
                    out_counts[..nb].fill(0);
                    if indices_sorted {
                        let first_r = indices[0] as usize;
                        let mut sp = row_indices.partition_point(|&sr| (sr as usize) < first_r);
                        for (pos, &r_u32) in indices.iter().enumerate() {
                            let r = r_u32 as usize;
                            if sp < row_indices.len() && (row_indices[sp] as usize) < r {
                                let next = sp + 1;
                                if next < row_indices.len() && (row_indices[next] as usize) < r {
                                    sp +=
                                        row_indices[sp..].partition_point(|&sr| (sr as usize) < r);
                                } else {
                                    sp = next;
                                }
                            }
                            let b = if sp < row_indices.len() && (row_indices[sp] as usize) == r {
                                let val = usize::from(bins[sp]);
                                sp += 1;
                                val
                            } else {
                                mfb
                            };
                            accum_row_f32_dispatch(
                                out_hist,
                                out_counts,
                                b,
                                ordered_gh,
                                pos * k_outputs,
                                k_outputs,
                            );
                        }
                    } else {
                        for (pos, &r_u32) in indices.iter().enumerate() {
                            let b = match row_indices.binary_search(&r_u32) {
                                Ok(sp) => usize::from(bins[sp]),
                                Err(_) => mfb,
                            };
                            accum_row_f32_dispatch(
                                out_hist,
                                out_counts,
                                b,
                                ordered_gh,
                                pos * k_outputs,
                                k_outputs,
                            );
                        }
                    }
                }
            }
        }
        Ok(())
    }

    #[allow(clippy::too_many_arguments)]
    #[target_feature(enable = "avx512f,avx512vl,avx512dq")]
    pub(super) fn build_col_contig_f64(
        col: &FeatureColumn,
        meta: &FeatureColumnMeta,
        row_range: Range<usize>,
        ordered_gh: &[GradHessF64],
        k_outputs: usize,
        cell_sums: &[HistBin],
        reconstruct_sparse_mfb: bool,
        out_hist: &mut [HistBin],
        out_counts: &mut [u32],
    ) -> Result<()> {
        const CTX: &str = "build_vector_column_histogram_contiguous";
        let nb = usize::from(meta.num_bins);
        out_hist[..nb * k_outputs].fill(HistBin::zero());
        out_counts[..nb].fill(0);
        let len = row_range.len();
        if len == 0 {
            return Ok(());
        }
        let start = row_range.start;
        let end = row_range.end;
        match col {
            FeatureColumn::DenseU8 { bins } => {
                for (pos, &b_u8) in bins[start..end].iter().enumerate() {
                    let b = usize::from(b_u8);
                    if b >= nb {
                        return Err(invalid_bin_error(CTX, pos, u16::from(b_u8), meta.num_bins));
                    }
                    accum_row_f64_dispatch(
                        out_hist,
                        out_counts,
                        b,
                        ordered_gh,
                        pos * k_outputs,
                        k_outputs,
                    );
                }
                Ok(())
            }
            _ => super::build_vector_column_histogram_contiguous_scalar(
                col,
                meta,
                row_range,
                ordered_gh,
                k_outputs,
                cell_sums,
                reconstruct_sparse_mfb,
                out_hist,
                out_counts,
            ),
        }
    }

    #[allow(clippy::too_many_arguments)]
    #[target_feature(enable = "avx512f,avx512vl,avx512dq")]
    pub(super) fn build_col_indexed_f64(
        col: &FeatureColumn,
        meta: &FeatureColumnMeta,
        indices: &[u32],
        indices_sorted: bool,
        ordered_gh: &[GradHessF64],
        k_outputs: usize,
        cell_sums: &[HistBin],
        reconstruct_sparse_mfb: bool,
        out_hist: &mut [HistBin],
        out_counts: &mut [u32],
    ) -> Result<()> {
        const CTX: &str = "build_vector_column_histogram_indexed";
        let nb = usize::from(meta.num_bins);
        out_hist[..nb * k_outputs].fill(HistBin::zero());
        out_counts[..nb].fill(0);
        if indices.is_empty() {
            return Ok(());
        }
        let num_rows = col.num_rows();
        match col {
            FeatureColumn::DenseU8 { bins } => {
                for (pos, &r_u32) in indices.iter().enumerate() {
                    let r = r_u32 as usize;
                    if r >= num_rows {
                        return Err(oob_row_error(CTX, r_u32, num_rows));
                    }
                    let b = usize::from(bins[r]);
                    if b >= nb {
                        return Err(invalid_bin_error(CTX, pos, b as u16, meta.num_bins));
                    }
                    accum_row_f64_dispatch(
                        out_hist,
                        out_counts,
                        b,
                        ordered_gh,
                        pos * k_outputs,
                        k_outputs,
                    );
                }
                Ok(())
            }
            _ => super::build_vector_column_histogram_indexed_scalar(
                col,
                meta,
                indices,
                indices_sorted,
                ordered_gh,
                k_outputs,
                cell_sums,
                reconstruct_sparse_mfb,
                out_hist,
                out_counts,
            ),
        }
    }

    #[allow(clippy::too_many_arguments)]
    #[target_feature(enable = "avx512f,avx512vl,avx512dq")]
    pub(super) fn accum_bundle_contig_f32(
        col: &BundledColumn,
        row_range: Range<usize>,
        ordered_gh: &[GradHess],
        k_outputs: usize,
        lut: &[u32],
        slot_len: usize,
        group_bins: &mut [HistBin],
        group_counts: &mut [u32],
    ) -> Result<()> {
        const CTX: &str = "accum_vector_bundle_raw_contiguous";
        group_bins[..slot_len * k_outputs].fill(HistBin::zero());
        group_counts[..slot_len].fill(0);
        if row_range.is_empty() {
            return Ok(());
        }
        let start = row_range.start;
        let end = row_range.end;
        macro_rules! scatter {
            ($bb:expr, $pos:expr) => {{
                let bb = $bb;
                let Some(&rel_u32) = lut.get(bb) else {
                    return Err(ArborError::InvalidData {
                        context: CTX,
                        reason: format!("bundle bin {bb} out of bounds for lut len {}", lut.len()),
                    });
                };
                if rel_u32 != INACTIVE_BUNDLE_BIN_SLOT {
                    let rel = rel_u32 as usize;
                    if rel >= slot_len {
                        return Err(ArborError::InvalidData {
                            context: CTX,
                            reason: format!(
                                "bundle lut slot {rel} out of bounds for slot_len={slot_len}"
                            ),
                        });
                    }
                    accum_row_f32_dispatch(
                        group_bins,
                        group_counts,
                        rel,
                        ordered_gh,
                        $pos * k_outputs,
                        k_outputs,
                    );
                }
            }};
        }
        match col {
            BundledColumn::DenseU8 { bins } => {
                for (pos, &bb) in bins[start..end].iter().enumerate() {
                    scatter!(usize::from(bb), pos);
                }
            }
            BundledColumn::DenseU16 { bins } => {
                for (pos, &bb) in bins[start..end].iter().enumerate() {
                    scatter!(usize::from(bb), pos);
                }
            }
            BundledColumn::SparseU8 {
                row_indices, bins, ..
            } => {
                let mut sp = row_indices.partition_point(|&r| (r as usize) < start);
                while sp < row_indices.len() {
                    let r = row_indices[sp] as usize;
                    if r >= end {
                        break;
                    }
                    scatter!(usize::from(bins[sp]), r - start);
                    sp += 1;
                }
            }
            BundledColumn::SparseU16 {
                row_indices, bins, ..
            } => {
                let mut sp = row_indices.partition_point(|&r| (r as usize) < start);
                while sp < row_indices.len() {
                    let r = row_indices[sp] as usize;
                    if r >= end {
                        break;
                    }
                    scatter!(usize::from(bins[sp]), r - start);
                    sp += 1;
                }
            }
        }
        Ok(())
    }

    #[allow(clippy::too_many_arguments)]
    #[target_feature(enable = "avx512f,avx512vl,avx512dq")]
    pub(super) fn accum_bundle_indexed_f32(
        col: &BundledColumn,
        indices: &[u32],
        indices_sorted: bool,
        ordered_gh: &[GradHess],
        k_outputs: usize,
        lut: &[u32],
        slot_len: usize,
        group_bins: &mut [HistBin],
        group_counts: &mut [u32],
    ) -> Result<()> {
        const CTX: &str = "accum_vector_bundle_raw_indexed";
        group_bins[..slot_len * k_outputs].fill(HistBin::zero());
        group_counts[..slot_len].fill(0);
        if indices.is_empty() {
            return Ok(());
        }
        let num_rows = col.num_rows();
        macro_rules! scatter {
            ($bb:expr, $pos:expr) => {{
                let bb = $bb;
                let Some(&rel_u32) = lut.get(bb) else {
                    return Err(ArborError::InvalidData {
                        context: CTX,
                        reason: format!("bundle bin {bb} out of bounds for lut len {}", lut.len()),
                    });
                };
                if rel_u32 != INACTIVE_BUNDLE_BIN_SLOT {
                    let rel = rel_u32 as usize;
                    if rel >= slot_len {
                        return Err(ArborError::InvalidData {
                            context: CTX,
                            reason: format!(
                                "bundle lut slot {rel} out of bounds for slot_len={slot_len}"
                            ),
                        });
                    }
                    accum_row_f32_dispatch(
                        group_bins,
                        group_counts,
                        rel,
                        ordered_gh,
                        $pos * k_outputs,
                        k_outputs,
                    );
                }
            }};
        }
        match col {
            BundledColumn::DenseU8 { bins } => {
                for (pos, &r_u32) in indices.iter().enumerate() {
                    let r = r_u32 as usize;
                    if r >= num_rows {
                        return Err(oob_row_error(CTX, r_u32, num_rows));
                    }
                    scatter!(usize::from(bins[r]), pos);
                }
            }
            BundledColumn::DenseU16 { bins } => {
                for (pos, &r_u32) in indices.iter().enumerate() {
                    let r = r_u32 as usize;
                    if r >= num_rows {
                        return Err(oob_row_error(CTX, r_u32, num_rows));
                    }
                    scatter!(usize::from(bins[r]), pos);
                }
            }
            BundledColumn::SparseU8 {
                row_indices, bins, ..
            } => {
                if indices_sorted {
                    let first_r = indices[0] as usize;
                    let mut sp = row_indices.partition_point(|&sr| (sr as usize) < first_r);
                    for (pos, &r_u32) in indices.iter().enumerate() {
                        let r = r_u32 as usize;
                        if r >= num_rows {
                            return Err(oob_row_error(CTX, r_u32, num_rows));
                        }
                        if sp < row_indices.len() && (row_indices[sp] as usize) < r {
                            let next = sp + 1;
                            if next < row_indices.len() && (row_indices[next] as usize) < r {
                                sp += row_indices[sp..].partition_point(|&sr| (sr as usize) < r);
                            } else {
                                sp = next;
                            }
                        }
                        if sp < row_indices.len() && (row_indices[sp] as usize) == r {
                            scatter!(usize::from(bins[sp]), pos);
                            sp += 1;
                        }
                    }
                } else {
                    for (pos, &r_u32) in indices.iter().enumerate() {
                        if (r_u32 as usize) >= num_rows {
                            return Err(oob_row_error(CTX, r_u32, num_rows));
                        }
                        if let Ok(sp) = row_indices.binary_search(&r_u32) {
                            scatter!(usize::from(bins[sp]), pos);
                        }
                    }
                }
            }
            BundledColumn::SparseU16 {
                row_indices, bins, ..
            } => {
                if indices_sorted {
                    let first_r = indices[0] as usize;
                    let mut sp = row_indices.partition_point(|&sr| (sr as usize) < first_r);
                    for (pos, &r_u32) in indices.iter().enumerate() {
                        let r = r_u32 as usize;
                        if r >= num_rows {
                            return Err(oob_row_error(CTX, r_u32, num_rows));
                        }
                        if sp < row_indices.len() && (row_indices[sp] as usize) < r {
                            let next = sp + 1;
                            if next < row_indices.len() && (row_indices[next] as usize) < r {
                                sp += row_indices[sp..].partition_point(|&sr| (sr as usize) < r);
                            } else {
                                sp = next;
                            }
                        }
                        if sp < row_indices.len() && (row_indices[sp] as usize) == r {
                            scatter!(usize::from(bins[sp]), pos);
                            sp += 1;
                        }
                    }
                } else {
                    for (pos, &r_u32) in indices.iter().enumerate() {
                        if (r_u32 as usize) >= num_rows {
                            return Err(oob_row_error(CTX, r_u32, num_rows));
                        }
                        if let Ok(sp) = row_indices.binary_search(&r_u32) {
                            scatter!(usize::from(bins[sp]), pos);
                        }
                    }
                }
            }
        }
        Ok(())
    }

    // ---- AVX-512 Merge (Native Unsigned 16-Wide Overflow Pre-Check + 4-HistBin ZMM Add) ----

    #[target_feature(enable = "avx512f,avx512vl,avx512dq")]
    pub(super) fn merge_in_place(
        dst_bins: &mut [HistBin],
        dst_counts: &mut [u32],
        src_bins: &[HistBin],
        src_counts: &[u32],
        nb: usize,
        k_outputs: usize,
    ) -> Result<()> {
        const CTX: &str = "merge_vector_histograms_in_place";
        let (dc_16, dc_rem) = dst_counts[..nb].as_chunks::<16>();
        let (sc_16, sc_rem) = src_counts[..nb].as_chunks::<16>();
        #[cfg(not(miri))]
        {
            for (chunk_idx, (dc, sc)) in dc_16.iter().zip(sc_16.iter()).enumerate() {
                let d_v = load_u32x16(dc);
                let s_v = load_u32x16(sc);
                let sum_v = _mm512_add_epi32(d_v, s_v);
                let ovf: __mmask16 = _mm512_cmplt_epu32_mask(sum_v, d_v);
                if ovf != 0 {
                    let lane = ovf.trailing_zeros() as usize;
                    let b = chunk_idx * 16 + lane;
                    return Err(count_overflow_error(CTX, b, dc[lane], sc[lane]));
                }
            }
            let base = dc_16.len() * 16;
            for (off, (&d, &s)) in dc_rem.iter().zip(sc_rem.iter()).enumerate() {
                if d.checked_add(s).is_none() {
                    return Err(count_overflow_error(CTX, base + off, d, s));
                }
            }
        }
        #[cfg(miri)]
        {
            let _ = (dc_16, dc_rem, sc_16, sc_rem);
            for b in 0..nb {
                if dst_counts[b].checked_add(src_counts[b]).is_none() {
                    return Err(count_overflow_error(CTX, b, dst_counts[b], src_counts[b]));
                }
            }
        }

        let (dc_16m, dc_rem_m) = dst_counts[..nb].as_chunks_mut::<16>();
        let (sc_16r, sc_rem_r) = src_counts[..nb].as_chunks::<16>();
        for (d, s) in dc_16m.iter_mut().zip(sc_16r.iter()) {
            store_u32x16(d, _mm512_add_epi32(load_u32x16(d), load_u32x16(s)));
        }
        for (d, &s) in dc_rem_m.iter_mut().zip(sc_rem_r.iter()) {
            *d += s;
        }

        let total = nb * k_outputs;
        let mut i = 0usize;
        while i + 4 <= total {
            let sum = _mm512_add_pd(load_hist_4(dst_bins, i), load_hist_4(src_bins, i));
            store_hist_4(dst_bins, i, sum);
            i += 4;
        }
        let rem = total - i;
        if rem > 0 {
            add_hist_tail(dst_bins, i, src_bins, i, rem);
        }
        Ok(())
    }

    // ---- AVX-512 Guarded Subtraction (Single Masked ZMM for K <= 8, 8-Channel Chunks for K > 8) ----

    #[inline]
    #[target_feature(enable = "avx512f,avx512vl,avx512dq")]
    fn subtract_chunk_out_of_place(
        parent: &[HistBin],
        built: &[HistBin],
        off: usize,
        n: usize,
        out: &mut [HistBin],
    ) -> bool {
        debug_assert!((1..=8).contains(&n));
        let m_k = ((1u16 << n) - 1) as __mmask8;
        let lo_bins = n.min(4);
        let hi_bins = n.saturating_sub(4);
        let lo_mask = ((1u16 << (2 * lo_bins)) - 1) as __mmask8;
        let hi_mask = if hi_bins > 0 {
            ((1u16 << (2 * hi_bins)) - 1) as __mmask8
        } else {
            0
        };

        let p_lo = if lo_bins == 4 {
            load_hist_4(parent, off)
        } else {
            maskz_load_hist(parent, off, lo_bins, lo_mask)
        };
        let b_lo = if lo_bins == 4 {
            load_hist_4(built, off)
        } else {
            maskz_load_hist(built, off, lo_bins, lo_mask)
        };
        let (p_hi, b_hi) = if hi_bins == 4 {
            (load_hist_4(parent, off + 4), load_hist_4(built, off + 4))
        } else if hi_bins > 0 {
            (
                maskz_load_hist(parent, off + 4, hi_bins, hi_mask),
                maskz_load_hist(built, off + 4, hi_bins, hi_mask),
            )
        } else {
            (_mm512_setzero_pd(), _mm512_setzero_pd())
        };

        let d_lo = _mm512_sub_pd(p_lo, b_lo);
        let d_hi = _mm512_sub_pd(p_hi, b_hi);
        let (pg, ph) = deinterleave_8_hist(p_lo, p_hi);
        let (bg, _bh) = deinterleave_8_hist(b_lo, b_hi);
        let (dg, dh) = deinterleave_8_hist(d_lo, d_hi);
        let ok = fast_cancel_ok_8(pg, ph, bg, dg, dh);
        if (ok & m_k) != m_k {
            let mut d_arr = [HistBin::zero(); 8];
            store_hist_4(&mut d_arr, 0, d_lo);
            store_hist_4(&mut d_arr, 4, d_hi);
            let bad = (!ok) & m_k;
            for lane in 0..n {
                if ((bad >> lane) & 1) != 0
                    && check_bin_cancellation_exact(
                        parent[off + lane],
                        built[off + lane],
                        d_arr[lane],
                    )
                {
                    return false;
                }
            }
        }
        if lo_bins == 4 {
            store_hist_4(out, off, d_lo);
        } else {
            store_hist_tail(out, off, lo_bins, d_lo);
        }
        if hi_bins == 4 {
            store_hist_4(out, off + 4, d_hi);
        } else if hi_bins > 0 {
            store_hist_tail(out, off + 4, hi_bins, d_hi);
        }
        true
    }

    #[inline]
    #[target_feature(enable = "avx512f,avx512vl,avx512dq")]
    fn subtract_chunk_in_place(
        parent_io: &mut [HistBin],
        built: &[HistBin],
        off: usize,
        n: usize,
    ) -> bool {
        debug_assert!((1..=8).contains(&n));
        let m_k = ((1u16 << n) - 1) as __mmask8;
        let lo_bins = n.min(4);
        let hi_bins = n.saturating_sub(4);
        let lo_mask = ((1u16 << (2 * lo_bins)) - 1) as __mmask8;
        let hi_mask = if hi_bins > 0 {
            ((1u16 << (2 * hi_bins)) - 1) as __mmask8
        } else {
            0
        };

        let p_lo = if lo_bins == 4 {
            load_hist_4(parent_io, off)
        } else {
            maskz_load_hist(parent_io, off, lo_bins, lo_mask)
        };
        let b_lo = if lo_bins == 4 {
            load_hist_4(built, off)
        } else {
            maskz_load_hist(built, off, lo_bins, lo_mask)
        };
        let (p_hi, b_hi) = if hi_bins == 4 {
            (load_hist_4(parent_io, off + 4), load_hist_4(built, off + 4))
        } else if hi_bins > 0 {
            (
                maskz_load_hist(parent_io, off + 4, hi_bins, hi_mask),
                maskz_load_hist(built, off + 4, hi_bins, hi_mask),
            )
        } else {
            (_mm512_setzero_pd(), _mm512_setzero_pd())
        };

        let d_lo = _mm512_sub_pd(p_lo, b_lo);
        let d_hi = _mm512_sub_pd(p_hi, b_hi);
        let (pg, ph) = deinterleave_8_hist(p_lo, p_hi);
        let (bg, _bh) = deinterleave_8_hist(b_lo, b_hi);
        let (dg, dh) = deinterleave_8_hist(d_lo, d_hi);
        let ok = fast_cancel_ok_8(pg, ph, bg, dg, dh);
        if (ok & m_k) != m_k {
            let mut d_arr = [HistBin::zero(); 8];
            store_hist_4(&mut d_arr, 0, d_lo);
            store_hist_4(&mut d_arr, 4, d_hi);
            let bad = (!ok) & m_k;
            for lane in 0..n {
                if ((bad >> lane) & 1) != 0
                    && check_bin_cancellation_exact(
                        parent_io[off + lane],
                        built[off + lane],
                        d_arr[lane],
                    )
                {
                    return false;
                }
            }
        }
        if lo_bins == 4 {
            store_hist_4(parent_io, off, d_lo);
        } else {
            store_hist_tail(parent_io, off, lo_bins, d_lo);
        }
        if hi_bins == 4 {
            store_hist_4(parent_io, off + 4, d_hi);
        } else if hi_bins > 0 {
            store_hist_tail(parent_io, off + 4, hi_bins, d_hi);
        }
        true
    }

    #[allow(clippy::too_many_arguments)]
    #[target_feature(enable = "avx512f,avx512vl,avx512dq")]
    pub(super) fn subtract_out_of_place(
        parent_bins: &[HistBin],
        parent_counts: &[u32],
        built_bins: &[HistBin],
        built_counts: &[u32],
        nb: usize,
        k_outputs: usize,
        out_bins: &mut [HistBin],
        out_counts: &mut [u32],
    ) -> SubtractionStatus {
        let z = _mm512_setzero_pd();
        for b in 0..nb {
            let Some(dc) = parent_counts[b].checked_sub(built_counts[b]) else {
                return SubtractionStatus::NeedsRecompute;
            };
            out_counts[b] = dc;
            let off = b * k_outputs;
            if dc == 0 {
                let mut k = 0usize;
                while k + 4 <= k_outputs {
                    store_hist_4(out_bins, off + k, z);
                    k += 4;
                }
                let rem = k_outputs - k;
                if rem > 0 {
                    zero_hist_tail(out_bins, off + k, rem);
                }
            } else {
                let mut k = 0usize;
                while k < k_outputs {
                    let n = (k_outputs - k).min(8);
                    if !subtract_chunk_out_of_place(parent_bins, built_bins, off + k, n, out_bins) {
                        return SubtractionStatus::NeedsRecompute;
                    }
                    k += n;
                }
            }
        }
        SubtractionStatus::Exact
    }

    #[target_feature(enable = "avx512f,avx512vl,avx512dq")]
    pub(super) fn subtract_in_place(
        parent_io_bins: &mut [HistBin],
        parent_io_counts: &mut [u32],
        built_bins: &[HistBin],
        built_counts: &[u32],
        nb: usize,
        k_outputs: usize,
    ) -> SubtractionStatus {
        let z = _mm512_setzero_pd();
        for b in 0..nb {
            let Some(dc) = parent_io_counts[b].checked_sub(built_counts[b]) else {
                return SubtractionStatus::NeedsRecompute;
            };
            parent_io_counts[b] = dc;
            let off = b * k_outputs;
            if dc == 0 {
                let mut k = 0usize;
                while k + 4 <= k_outputs {
                    store_hist_4(parent_io_bins, off + k, z);
                    k += 4;
                }
                let rem = k_outputs - k;
                if rem > 0 {
                    zero_hist_tail(parent_io_bins, off + k, rem);
                }
            } else {
                let mut k = 0usize;
                while k < k_outputs {
                    let n = (k_outputs - k).min(8);
                    if !subtract_chunk_in_place(parent_io_bins, built_bins, off + k, n) {
                        return SubtractionStatus::NeedsRecompute;
                    }
                    k += n;
                }
            }
        }
        SubtractionStatus::Exact
    }

    // ---- AVX-512 Zero-FMA Unconstrained Numerical Split Scan ----

    #[inline]
    #[target_feature(enable = "avx512f,avx512vl,avx512dq")]
    #[allow(clippy::too_many_arguments)]
    fn eval_8_lanes_gain(
        gl: __m512d,
        hl: __m512d,
        gr: __m512d,
        hr: __m512d,
        p_gain: __m512d,
        active_mask: __mmask8,
        min_child_weight: f64,
        reg_lambda: f64,
    ) -> (__mmask8, [f64; 8]) {
        let sign_mask = _mm512_set1_pd(-0.0);
        let inf = _mm512_set1_pd(f64::INFINITY);
        let zero = _mm512_setzero_pd();
        let min_w = _mm512_set1_pd(min_child_weight);
        let lam = _mm512_set1_pd(reg_lambda);

        let fin_l = cmp_pd_mask::<_CMP_LT_OQ>(_mm512_andnot_pd(sign_mask, gl), inf)
            & cmp_pd_mask::<_CMP_LT_OQ>(_mm512_andnot_pd(sign_mask, hl), inf);
        let fin_r = cmp_pd_mask::<_CMP_LT_OQ>(_mm512_andnot_pd(sign_mask, gr), inf)
            & cmp_pd_mask::<_CMP_LT_OQ>(_mm512_andnot_pd(sign_mask, hr), inf);
        let h_ok = cmp_pd_mask::<_CMP_GT_OQ>(hl, zero)
            & cmp_pd_mask::<_CMP_GT_OQ>(hr, zero)
            & cmp_pd_mask::<_CMP_GE_OQ>(hl, min_w)
            & cmp_pd_mask::<_CMP_GE_OQ>(hr, min_w);

        let dl = _mm512_add_pd(hl, lam);
        let dr = _mm512_add_pd(hr, lam);
        let d_ok = cmp_pd_mask::<_CMP_GT_OQ>(dl, zero) & cmp_pd_mask::<_CMP_GT_OQ>(dr, zero);

        let mut valid_mask = fin_l & fin_r & h_ok & d_ok & active_mask;
        if valid_mask == 0 {
            return (0, [0.0; 8]);
        }

        let tiny = _mm512_set1_pd(1e-150);
        let tiny_mask = (cmp_pd_mask::<_CMP_LT_OQ>(dl, tiny) | cmp_pd_mask::<_CMP_LT_OQ>(dr, tiny))
            & valid_mask;
        if tiny_mask != 0 {
            let mut gl_a = [0.0; 8];
            let mut dl_a = [0.0; 8];
            let mut gr_a = [0.0; 8];
            let mut dr_a = [0.0; 8];
            store_f64x8(&mut gl_a, gl);
            store_f64x8(&mut dl_a, dl);
            store_f64x8(&mut gr_a, gr);
            store_f64x8(&mut dr_a, dr);
            for lane in 0..8 {
                if ((tiny_mask >> lane) & 1) != 0
                    && (!(-gl_a[lane] / dl_a[lane]).is_finite()
                        || !(-gr_a[lane] / dr_a[lane]).is_finite())
                {
                    valid_mask &= !(1u8 << lane);
                }
            }
            if valid_mask == 0 {
                return (0, [0.0; 8]);
            }
        }

        let lg = _mm512_div_pd(_mm512_mul_pd(gl, gl), dl);
        let rg = _mm512_div_pd(_mm512_mul_pd(gr, gr), dr);
        let dg = _mm512_sub_pd(_mm512_add_pd(lg, rg), p_gain);
        let mut dg_a = [0.0; 8];
        store_f64x8(&mut dg_a, dg);
        (valid_mask, dg_a)
    }

    #[inline]
    #[target_feature(enable = "avx512f,avx512vl,avx512dq")]
    #[allow(clippy::too_many_arguments)]
    fn eval_8_channels_guarded(
        gl: __m512d,
        hl: __m512d,
        pg_sum: __m512d,
        ph_sum: __m512d,
        p_gain: __m512d,
        active_mask: __mmask8,
        n_lanes: usize,
        hist: &[HistBin],
        counts: &[u32],
        k_outputs: usize,
        k_base: usize,
        right_start: usize,
        k_fin: usize,
        right_miss_off: Option<usize>,
        min_child_weight: f64,
        reg_lambda: f64,
    ) -> (__mmask8, [f64; 8]) {
        let mut gr = _mm512_sub_pd(pg_sum, gl);
        let mut hr = _mm512_sub_pd(ph_sum, hl);
        let ok = fast_cancel_ok_8(pg_sum, ph_sum, gl, gr, hr);
        let bad = (!ok) & active_mask;
        if bad != 0 {
            let mut gl_a = [0.0; 8];
            let mut hl_a = [0.0; 8];
            let mut pg_a = [0.0; 8];
            let mut ph_a = [0.0; 8];
            let mut gr_a = [0.0; 8];
            let mut hr_a = [0.0; 8];
            store_f64x8(&mut gl_a, gl);
            store_f64x8(&mut hl_a, hl);
            store_f64x8(&mut pg_a, pg_sum);
            store_f64x8(&mut ph_a, ph_sum);
            store_f64x8(&mut gr_a, gr);
            store_f64x8(&mut hr_a, hr);
            let mut fixed_any = false;
            for lane in 0..n_lanes {
                if ((bad >> lane) & 1) != 0 {
                    let p_bin = HistBin {
                        sum_grad: pg_a[lane],
                        sum_hess: ph_a[lane],
                    };
                    let l_bin = HistBin {
                        sum_grad: gl_a[lane],
                        sum_hess: hl_a[lane],
                    };
                    let d_bin = HistBin {
                        sum_grad: gr_a[lane],
                        sum_hess: hr_a[lane],
                    };
                    if check_bin_cancellation_exact(p_bin, l_bin, d_bin) {
                        let k = k_base + lane;
                        let r_miss = right_miss_off.map(|mo| hist[mo + k]);
                        let exact = vector_right_sum_exact_suffix(
                            hist,
                            counts,
                            k_outputs,
                            k,
                            right_start,
                            k_fin,
                            r_miss,
                        );
                        gr_a[lane] = exact.sum_grad;
                        hr_a[lane] = exact.sum_hess;
                        fixed_any = true;
                    }
                }
            }
            if fixed_any {
                gr = load_f64x8(&gr_a);
                hr = load_f64x8(&hr_a);
            }
        }
        eval_8_lanes_gain(
            gl,
            hl,
            gr,
            hr,
            p_gain,
            active_mask,
            min_child_weight,
            reg_lambda,
        )
    }

    #[inline]
    fn sum_masked_8(
        mut acc: f64,
        valid_mask: __mmask8,
        active_mask: __mmask8,
        dg: &[f64; 8],
        n: usize,
    ) -> (f64, bool) {
        if valid_mask == active_mask {
            for &v in dg.iter().take(n) {
                acc += v;
            }
            (acc, n > 0)
        } else if valid_mask == 0 {
            (acc, false)
        } else {
            for (lane, &v) in dg.iter().enumerate().take(n) {
                if ((valid_mask >> lane) & 1) != 0 {
                    acc += v;
                }
            }
            (acc, true)
        }
    }

    /// `K = 7` pinned 5-ZMM register scanner (`m_k = 0x7F`, 87.5% ZMM utilization).
    #[allow(clippy::too_many_arguments)]
    #[target_feature(enable = "avx512f,avx512vl,avx512dq")]
    fn scan_no_miss_k7(
        hist: &[HistBin],
        counts: &[u32],
        k_fin: usize,
        parent_sums: &[HistBin],
        parent_gains: &[f64],
        parent_count: u32,
        gain_threshold: f64,
        eff_min_samples: u32,
        min_child_weight: f64,
        reg_lambda: f64,
    ) -> Option<VectorUnconstrainedSplitWinner> {
        let (pg, ph) = load_hist_soa8(parent_sums, 0, 7);
        let p_gain = load_f64_partial8(parent_gains, 0, 7);
        let mut gl = _mm512_setzero_pd();
        let mut hl = _mm512_setzero_pd();
        let mut fin_l_cnt = 0u32;
        let mut best_gain = gain_threshold;
        let mut best: Option<VectorUnconstrainedSplitWinner> = None;

        for (t, &c) in counts.iter().enumerate().take(k_fin.saturating_sub(1)) {
            if c == 0 {
                continue;
            }
            let (bg, bh) = load_hist_soa8(hist, t * 7, 7);
            gl = _mm512_add_pd(gl, bg);
            hl = _mm512_add_pd(hl, bh);
            fin_l_cnt = fin_l_cnt.saturating_add(c);
            if fin_l_cnt < eff_min_samples {
                continue;
            }
            let Some(right_cnt) = parent_count.checked_sub(fin_l_cnt) else {
                break;
            };
            if right_cnt < eff_min_samples {
                break;
            }
            let (vm, dg) = eval_8_channels_guarded(
                gl,
                hl,
                pg,
                ph,
                p_gain,
                0x7F,
                7,
                hist,
                counts,
                7,
                0,
                t + 1,
                k_fin,
                None,
                min_child_weight,
                reg_lambda,
            );
            let (total_gain, any) = sum_masked_8(0.0, vm, 0x7F, &dg, 7);
            if any && total_gain.is_finite() && total_gain > best_gain {
                best_gain = total_gain;
                best = Some(VectorUnconstrainedSplitWinner {
                    gain: total_gain,
                    threshold_bin: t as u16,
                    default_left: fin_l_cnt >= right_cnt,
                    left_count: fin_l_cnt,
                    right_count: right_cnt,
                });
            }
        }
        best
    }

    /// Packed multi-bin ZMM scanner for `K in {2, 3, 4}` (`PACK = 8 / K` bins per ZMM:
    /// `K=2 -> 4 bins (0xFF)`, `K=3 -> 2 bins (0x3F)`, `K=4 -> 2 bins (0xFF)`).
    #[allow(clippy::too_many_arguments)]
    #[target_feature(enable = "avx512f,avx512vl,avx512dq")]
    fn scan_no_miss_packed<const K: usize, const PACK: usize>(
        hist: &[HistBin],
        counts: &[u32],
        k_fin: usize,
        parent_sums: &[HistBin],
        parent_gains: &[f64],
        parent_count: u32,
        gain_threshold: f64,
        eff_min_samples: u32,
        min_child_weight: f64,
        reg_lambda: f64,
    ) -> Option<VectorUnconstrainedSplitWinner> {
        let mut pg_arr = [0.0_f64; 8];
        let mut ph_arr = [0.0_f64; 8];
        let mut p_gain_arr = [0.0_f64; 8];
        for s in 0..PACK {
            for ch in 0..K {
                pg_arr[s * K + ch] = parent_sums[ch].sum_grad;
                ph_arr[s * K + ch] = parent_sums[ch].sum_hess;
                p_gain_arr[s * K + ch] = parent_gains[ch];
            }
        }
        let pg_rep = load_f64x8(&pg_arr);
        let ph_rep = load_f64x8(&ph_arr);
        let p_gain_rep = load_f64x8(&p_gain_arr);

        let mut ls = [HistBin::zero(); K];
        let mut fin_l_cnt = 0u32;
        let mut best_gain = gain_threshold;
        let mut best: Option<VectorUnconstrainedSplitWinner> = None;

        let mut b_len = 0usize;
        let mut b_t = [0usize; PACK];
        let mut b_lc = [0u32; PACK];
        let mut b_rc = [0u32; PACK];
        let mut b_gl = [0.0_f64; 8];
        let mut b_hl = [0.0_f64; 8];

        let mut flush = |cnt: usize,
                         b_t: &[usize; PACK],
                         b_lc: &[u32; PACK],
                         b_rc: &[u32; PACK],
                         b_gl: &[f64; 8],
                         b_hl: &[f64; 8]| {
            let active = ((1u16 << (cnt * K)) - 1) as __mmask8;
            let gl = load_f64x8(b_gl);
            let hl = load_f64x8(b_hl);
            let mut gr = _mm512_sub_pd(pg_rep, gl);
            let mut hr = _mm512_sub_pd(ph_rep, hl);
            let ok = fast_cancel_ok_8(pg_rep, ph_rep, gl, gr, hr);
            let bad = (!ok) & active;
            if bad != 0 {
                let mut gr_a = [0.0; 8];
                let mut hr_a = [0.0; 8];
                store_f64x8(&mut gr_a, gr);
                store_f64x8(&mut hr_a, hr);
                let mut fixed = false;
                for (slot, &t_slot) in b_t.iter().enumerate().take(cnt) {
                    for (ch, &p_ch) in parent_sums.iter().enumerate().take(K) {
                        let lane = slot * K + ch;
                        if ((bad >> lane) & 1) != 0 {
                            let l_bin = HistBin {
                                sum_grad: b_gl[lane],
                                sum_hess: b_hl[lane],
                            };
                            let d_bin = HistBin {
                                sum_grad: gr_a[lane],
                                sum_hess: hr_a[lane],
                            };
                            if check_bin_cancellation_exact(p_ch, l_bin, d_bin) {
                                let exact = vector_right_sum_exact_suffix(
                                    hist,
                                    counts,
                                    K,
                                    ch,
                                    t_slot + 1,
                                    k_fin,
                                    None,
                                );
                                gr_a[lane] = exact.sum_grad;
                                hr_a[lane] = exact.sum_hess;
                                fixed = true;
                            }
                        }
                    }
                }
                if fixed {
                    gr = load_f64x8(&gr_a);
                    hr = load_f64x8(&hr_a);
                }
            }
            let (vm, dg) = eval_8_lanes_gain(
                gl,
                hl,
                gr,
                hr,
                p_gain_rep,
                active,
                min_child_weight,
                reg_lambda,
            );
            let slot_mask = ((1u16 << K) - 1) as u8;
            for slot in 0..cnt {
                let m = (vm >> (slot * K)) & slot_mask;
                if m == 0 {
                    continue;
                }
                let mut g = 0.0_f64;
                if m == slot_mask {
                    for ch in 0..K {
                        g += dg[slot * K + ch];
                    }
                } else {
                    for ch in 0..K {
                        if ((m >> ch) & 1) != 0 {
                            g += dg[slot * K + ch];
                        }
                    }
                }
                if g.is_finite() && g > best_gain {
                    best_gain = g;
                    best = Some(VectorUnconstrainedSplitWinner {
                        gain: g,
                        threshold_bin: b_t[slot] as u16,
                        default_left: b_lc[slot] >= b_rc[slot],
                        left_count: b_lc[slot],
                        right_count: b_rc[slot],
                    });
                }
            }
        };

        for (t, &c) in counts.iter().enumerate().take(k_fin.saturating_sub(1)) {
            if c == 0 {
                continue;
            }
            let bo = t * K;
            for ch in 0..K {
                ls[ch].add_assign(hist[bo + ch]);
            }
            fin_l_cnt = fin_l_cnt.saturating_add(c);
            if fin_l_cnt < eff_min_samples {
                continue;
            }
            let Some(right_cnt) = parent_count.checked_sub(fin_l_cnt) else {
                break;
            };
            if right_cnt < eff_min_samples {
                break;
            }
            b_t[b_len] = t;
            b_lc[b_len] = fin_l_cnt;
            b_rc[b_len] = right_cnt;
            for ch in 0..K {
                b_gl[b_len * K + ch] = ls[ch].sum_grad;
                b_hl[b_len * K + ch] = ls[ch].sum_hess;
            }
            b_len += 1;
            if b_len == PACK {
                flush(PACK, &b_t, &b_lc, &b_rc, &b_gl, &b_hl);
                b_len = 0;
            }
        }
        if b_len > 0 {
            flush(b_len, &b_t, &b_lc, &b_rc, &b_gl, &b_hl);
        }
        best
    }

    #[allow(clippy::too_many_arguments)]
    #[target_feature(enable = "avx512f,avx512vl,avx512dq")]
    pub(super) fn scan_unconstrained(
        hist: &[HistBin],
        counts: &[u32],
        nb: usize,
        k_fin: usize,
        has_missing: bool,
        k_outputs: usize,
        parent_sums: &[HistBin],
        parent_gains: &[f64],
        parent_count: u32,
        gain_threshold: f64,
        min_child_samples: u32,
        min_child_weight: f64,
        reg_lambda: f64,
    ) -> Option<VectorUnconstrainedSplitWinner> {
        let eff_min_samples = min_child_samples.max(1);
        if nb <= 1
            || k_fin == 0
            || k_fin > usize::from(u16::MAX) + 1
            || parent_count < eff_min_samples.saturating_mul(2)
        {
            return None;
        }
        let (miss_offset, miss_cnt) = if has_missing {
            let mb = nb - 1;
            (Some(mb * k_outputs), counts[mb])
        } else {
            (None, 0)
        };

        if miss_cnt == 0 {
            match k_outputs {
                2 => {
                    return scan_no_miss_packed::<2, 4>(
                        hist,
                        counts,
                        k_fin,
                        parent_sums,
                        parent_gains,
                        parent_count,
                        gain_threshold,
                        eff_min_samples,
                        min_child_weight,
                        reg_lambda,
                    );
                }
                3 => {
                    return scan_no_miss_packed::<3, 2>(
                        hist,
                        counts,
                        k_fin,
                        parent_sums,
                        parent_gains,
                        parent_count,
                        gain_threshold,
                        eff_min_samples,
                        min_child_weight,
                        reg_lambda,
                    );
                }
                4 => {
                    return scan_no_miss_packed::<4, 2>(
                        hist,
                        counts,
                        k_fin,
                        parent_sums,
                        parent_gains,
                        parent_count,
                        gain_threshold,
                        eff_min_samples,
                        min_child_weight,
                        reg_lambda,
                    );
                }
                7 => {
                    return scan_no_miss_k7(
                        hist,
                        counts,
                        k_fin,
                        parent_sums,
                        parent_gains,
                        parent_count,
                        gain_threshold,
                        eff_min_samples,
                        min_child_weight,
                        reg_lambda,
                    );
                }
                _ => {}
            }
        }

        if k_outputs > 32 {
            return super::scan_vector_unconstrained_numerical_split_scalar(
                hist,
                counts,
                nb,
                k_fin,
                has_missing,
                k_outputs,
                parent_sums,
                parent_gains,
                parent_count,
                gain_threshold,
                min_child_samples,
                min_child_weight,
                reg_lambda,
            );
        }

        let total_fin_cnt = parent_count.saturating_sub(miss_cnt);
        let mut left_sums = [HistBin::zero(); 32];
        let mut best_gain = gain_threshold;
        let mut best: Option<VectorUnconstrainedSplitWinner> = None;

        let eval_cand = |best: &mut Option<VectorUnconstrainedSplitWinner>,
                         best_gain: &mut f64,
                         threshold_bin: u16,
                         default_left: bool,
                         left_cnt: u32,
                         right_cnt: u32,
                         left_sums: &[HistBin; 32],
                         add_miss_left: bool,
                         right_start: usize,
                         right_has_miss: bool| {
            if left_cnt < eff_min_samples || right_cnt < eff_min_samples {
                return;
            }
            let mut total_gain = 0.0_f64;
            let mut any_valid = false;
            let mut k_base = 0usize;
            while k_base < k_outputs {
                let n = (k_outputs - k_base).min(8);
                let active = ((1u16 << n) - 1) as __mmask8;
                let (mut gl, mut hl) = load_hist_soa8(left_sums, k_base, n);
                if add_miss_left && let Some(mo) = miss_offset {
                    let (mg, mh) = load_hist_soa8(hist, mo + k_base, n);
                    gl = _mm512_add_pd(gl, mg);
                    hl = _mm512_add_pd(hl, mh);
                }
                let p_gain = load_f64_partial8(parent_gains, k_base, n);
                let (vm, dg) = if right_start >= k_fin && right_has_miss {
                    let (gr, hr) = if let Some(mo) = miss_offset {
                        load_hist_soa8(hist, mo + k_base, n)
                    } else {
                        (_mm512_setzero_pd(), _mm512_setzero_pd())
                    };
                    eval_8_lanes_gain(gl, hl, gr, hr, p_gain, active, min_child_weight, reg_lambda)
                } else {
                    let (pg, ph) = load_hist_soa8(parent_sums, k_base, n);
                    let r_miss_off = if right_has_miss { miss_offset } else { None };
                    eval_8_channels_guarded(
                        gl,
                        hl,
                        pg,
                        ph,
                        p_gain,
                        active,
                        n,
                        hist,
                        counts,
                        k_outputs,
                        k_base,
                        right_start,
                        k_fin,
                        r_miss_off,
                        min_child_weight,
                        reg_lambda,
                    )
                };
                let (next_acc, any_c) = sum_masked_8(total_gain, vm, active, &dg, n);
                total_gain = next_acc;
                any_valid |= any_c;
                k_base += n;
            }
            if any_valid && total_gain.is_finite() && total_gain > *best_gain {
                *best_gain = total_gain;
                *best = Some(VectorUnconstrainedSplitWinner {
                    gain: total_gain,
                    threshold_bin,
                    default_left,
                    left_count: left_cnt,
                    right_count: right_cnt,
                });
            }
        };

        let mut fin_l_cnt = 0u32;
        if miss_cnt == 0 {
            for (t, &c) in counts.iter().enumerate().take(k_fin.saturating_sub(1)) {
                if c == 0 {
                    continue;
                }
                let bo = t * k_outputs;
                let mut k = 0usize;
                while k + 4 <= k_outputs {
                    let s = _mm512_add_pd(load_hist_4(&left_sums, k), load_hist_4(hist, bo + k));
                    store_hist_4(&mut left_sums, k, s);
                    k += 4;
                }
                let rem = k_outputs - k;
                if rem > 0 {
                    add_hist_tail(&mut left_sums, k, hist, bo + k, rem);
                }
                fin_l_cnt = fin_l_cnt.saturating_add(c);
                if fin_l_cnt < eff_min_samples {
                    continue;
                }
                let Some(right_cnt) = parent_count.checked_sub(fin_l_cnt) else {
                    break;
                };
                if right_cnt < eff_min_samples {
                    break;
                }
                eval_cand(
                    &mut best,
                    &mut best_gain,
                    t as u16,
                    fin_l_cnt >= right_cnt,
                    fin_l_cnt,
                    right_cnt,
                    &left_sums,
                    false,
                    t + 1,
                    false,
                );
            }
        } else {
            for (t, &c) in counts.iter().enumerate().take(k_fin.saturating_sub(1)) {
                if c == 0 {
                    continue;
                }
                let bo = t * k_outputs;
                let mut k = 0usize;
                while k + 4 <= k_outputs {
                    let s = _mm512_add_pd(load_hist_4(&left_sums, k), load_hist_4(hist, bo + k));
                    store_hist_4(&mut left_sums, k, s);
                    k += 4;
                }
                let rem = k_outputs - k;
                if rem > 0 {
                    add_hist_tail(&mut left_sums, k, hist, bo + k, rem);
                }
                fin_l_cnt = fin_l_cnt.saturating_add(c);
                if fin_l_cnt == 0 || fin_l_cnt >= total_fin_cnt {
                    continue;
                }
                let tb = t as u16;
                let left_cnt_dl = fin_l_cnt.saturating_add(miss_cnt);
                if let Some(right_cnt_dl) = parent_count.checked_sub(left_cnt_dl) {
                    eval_cand(
                        &mut best,
                        &mut best_gain,
                        tb,
                        true,
                        left_cnt_dl,
                        right_cnt_dl,
                        &left_sums,
                        true,
                        t + 1,
                        false,
                    );
                }
                if let Some(right_cnt_dr) = parent_count.checked_sub(fin_l_cnt) {
                    eval_cand(
                        &mut best,
                        &mut best_gain,
                        tb,
                        false,
                        fin_l_cnt,
                        right_cnt_dr,
                        &left_sums,
                        false,
                        t + 1,
                        true,
                    );
                }
            }
            if total_fin_cnt > 0 {
                let last_fin = k_fin - 1;
                if counts[last_fin] > 0 {
                    let bo = last_fin * k_outputs;
                    for k in 0..k_outputs {
                        left_sums[k].add_assign(hist[bo + k]);
                    }
                    fin_l_cnt = fin_l_cnt.saturating_add(counts[last_fin]);
                }
                if fin_l_cnt > 0 {
                    eval_cand(
                        &mut best,
                        &mut best_gain,
                        last_fin as u16,
                        false,
                        fin_l_cnt,
                        miss_cnt,
                        &left_sums,
                        false,
                        k_fin,
                        true,
                    );
                }
            }
        }
        best
    }

    // ---- AVX-512 Oblivious Cell-Outer Gain Accumulator ----

    #[allow(clippy::too_many_arguments)]
    #[target_feature(enable = "avx512f,avx512vl,avx512dq")]
    fn accumulate_oblivious_cell_k7(
        c_bin: &[HistBin],
        c_cnt: &[u32],
        level_bin_cnt: &[u32],
        k_fin: usize,
        cell_count: u32,
        parent_sums: &[HistBin],
        parent_gains: &[f64],
        eff_min_samples: u32,
        min_child_weight: f64,
        reg_lambda: f64,
        bin_gains: &mut [f64],
        bin_split_any: &mut [u8],
    ) {
        let n_cuts = k_fin.saturating_sub(1);
        let (pg, ph) = load_hist_soa8(parent_sums, 0, 7);
        let p_gain = load_f64_partial8(parent_gains, 0, 7);
        let mut gl = _mm512_setzero_pd();
        let mut hl = _mm512_setzero_pd();
        let mut nl = 0u32;
        let mut prev_dg = [0.0_f64; 8];
        let mut prev_vm: __mmask8 = 0;
        let mut have_cached = false;

        for t in 0..n_cuts {
            let cnt = c_cnt[t];
            if cnt > 0 {
                nl = nl.saturating_add(cnt);
                let (bg, bh) = load_hist_soa8(c_bin, t * 7, 7);
                gl = _mm512_add_pd(gl, bg);
                hl = _mm512_add_pd(hl, bh);
                have_cached = false;
                if nl < eff_min_samples {
                    continue;
                }
                let Some(nr) = cell_count.checked_sub(nl) else {
                    break;
                };
                if nr < eff_min_samples {
                    break;
                }
            } else {
                if level_bin_cnt[t] == 0 || nl < eff_min_samples {
                    continue;
                }
                if have_cached {
                    if prev_vm != 0 {
                        bin_split_any[t] = 1;
                        let (acc, _) = sum_masked_8(bin_gains[t], prev_vm, 0x7F, &prev_dg, 7);
                        bin_gains[t] = acc;
                    }
                    continue;
                }
            }

            let (vm, dg) = eval_8_channels_guarded(
                gl,
                hl,
                pg,
                ph,
                p_gain,
                0x7F,
                7,
                c_bin,
                c_cnt,
                7,
                0,
                t + 1,
                k_fin,
                None,
                min_child_weight,
                reg_lambda,
            );
            prev_dg = dg;
            prev_vm = vm;
            have_cached = true;
            if vm != 0 {
                bin_split_any[t] = 1;
                let (acc, _) = sum_masked_8(bin_gains[t], vm, 0x7F, &dg, 7);
                bin_gains[t] = acc;
            }
        }
    }

    /// 4-wide 256-bit fast non-cancellation proof (`1` = guaranteed OK) for partial flushes
    /// (`cnt * K <= 4`) without ZMM transitions or 512-bit divider pressure.
    #[inline]
    #[target_feature(enable = "avx512f,avx512vl,avx512dq")]
    fn fast_cancel_ok_4_256(
        pg: __m256d,
        ph: __m256d,
        bg: __m256d,
        dg: __m256d,
        dh: __m256d,
    ) -> i32 {
        let sign_mask = _mm256_set1_pd(-0.0);
        let inf = _mm256_set1_pd(f64::INFINITY);
        let zero = _mm256_setzero_pd();
        let ratio = _mm256_set1_pd(CANCELLATION_RATIO_LIMIT);
        let r2_safe = _mm256_set1_pd(CANCELLATION_R2_SAFE);
        let mg_lim = _mm256_set1_pd(CANCELLATION_MG_SQ_LIMIT);
        let min_pos = _mm256_set1_pd(f64::MIN_POSITIVE);

        let abs_dg = _mm256_andnot_pd(sign_mask, dg);
        let abs_dh = _mm256_andnot_pd(sign_mask, dh);
        let fin_ok = _mm256_and_pd(
            _mm256_cmp_pd::<_CMP_LT_OQ>(abs_dg, inf),
            _mm256_cmp_pd::<_CMP_LT_OQ>(abs_dh, inf),
        );
        let hess_nonneg = _mm256_cmp_pd::<_CMP_GE_OQ>(dh, zero);
        let hess_ratio_ok = _mm256_cmp_pd::<_CMP_LE_OQ>(ph, _mm256_mul_pd(ratio, dh));

        let mg = _mm256_max_pd(
            _mm256_andnot_pd(sign_mask, pg),
            _mm256_andnot_pd(sign_mask, bg),
        );
        let grad_lin_ok = _mm256_cmp_pd::<_CMP_LE_OQ>(mg, _mm256_mul_pd(ratio, abs_dg));
        let grad_sq_ok = _mm256_and_pd(
            _mm256_and_pd(
                _mm256_cmp_pd::<_CMP_LE_OQ>(mg, mg_lim),
                _mm256_cmp_pd::<_CMP_GE_OQ>(dh, min_pos),
            ),
            _mm256_cmp_pd::<_CMP_LE_OQ>(_mm256_mul_pd(mg, mg), _mm256_mul_pd(r2_safe, dh)),
        );
        let ok = _mm256_and_pd(
            _mm256_and_pd(fin_ok, hess_nonneg),
            _mm256_and_pd(hess_ratio_ok, _mm256_or_pd(grad_lin_ok, grad_sq_ok)),
        );
        _mm256_movemask_pd(ok)
    }

    /// 4-wide 256-bit non-FMA gain evaluator (`0`-ULP exact) for partial flushes (`cnt * K <= 4`).
    #[inline]
    #[target_feature(enable = "avx512f,avx512vl,avx512dq")]
    #[allow(clippy::too_many_arguments)]
    fn eval_4_lanes_gain_256(
        gl: __m256d,
        hl: __m256d,
        gr: __m256d,
        hr: __m256d,
        p_gain: __m256d,
        active_mask: i32,
        min_child_weight: f64,
        reg_lambda: f64,
    ) -> (i32, [f64; 4]) {
        let sign_mask = _mm256_set1_pd(-0.0);
        let inf = _mm256_set1_pd(f64::INFINITY);
        let zero = _mm256_setzero_pd();
        let min_w = _mm256_set1_pd(min_child_weight);
        let lam = _mm256_set1_pd(reg_lambda);

        let fin_l = _mm256_and_pd(
            _mm256_cmp_pd::<_CMP_LT_OQ>(_mm256_andnot_pd(sign_mask, gl), inf),
            _mm256_cmp_pd::<_CMP_LT_OQ>(_mm256_andnot_pd(sign_mask, hl), inf),
        );
        let fin_r = _mm256_and_pd(
            _mm256_cmp_pd::<_CMP_LT_OQ>(_mm256_andnot_pd(sign_mask, gr), inf),
            _mm256_cmp_pd::<_CMP_LT_OQ>(_mm256_andnot_pd(sign_mask, hr), inf),
        );
        let h_ok = _mm256_and_pd(
            _mm256_and_pd(
                _mm256_cmp_pd::<_CMP_GT_OQ>(hl, zero),
                _mm256_cmp_pd::<_CMP_GT_OQ>(hr, zero),
            ),
            _mm256_and_pd(
                _mm256_cmp_pd::<_CMP_GE_OQ>(hl, min_w),
                _mm256_cmp_pd::<_CMP_GE_OQ>(hr, min_w),
            ),
        );
        let dl = _mm256_add_pd(hl, lam);
        let dr = _mm256_add_pd(hr, lam);
        let d_ok = _mm256_and_pd(
            _mm256_cmp_pd::<_CMP_GT_OQ>(dl, zero),
            _mm256_cmp_pd::<_CMP_GT_OQ>(dr, zero),
        );
        let mut valid_mask = _mm256_movemask_pd(_mm256_and_pd(
            _mm256_and_pd(fin_l, fin_r),
            _mm256_and_pd(h_ok, d_ok),
        )) & active_mask;
        if valid_mask == 0 {
            return (0, [0.0; 4]);
        }

        let tiny = _mm256_set1_pd(1e-150);
        let tiny_mask = _mm256_movemask_pd(_mm256_or_pd(
            _mm256_cmp_pd::<_CMP_LT_OQ>(dl, tiny),
            _mm256_cmp_pd::<_CMP_LT_OQ>(dr, tiny),
        )) & valid_mask;
        if tiny_mask != 0 {
            let mut gl_a = [0.0; 4];
            let mut dl_a = [0.0; 4];
            let mut gr_a = [0.0; 4];
            let mut dr_a = [0.0; 4];
            store_f64x4(&mut gl_a, gl);
            store_f64x4(&mut dl_a, dl);
            store_f64x4(&mut gr_a, gr);
            store_f64x4(&mut dr_a, dr);
            for lane in 0..4 {
                if ((tiny_mask >> lane) & 1) != 0
                    && (!(-gl_a[lane] / dl_a[lane]).is_finite()
                        || !(-gr_a[lane] / dr_a[lane]).is_finite())
                {
                    valid_mask &= !(1 << lane);
                }
            }
            if valid_mask == 0 {
                return (0, [0.0; 4]);
            }
        }

        let lg = _mm256_div_pd(_mm256_mul_pd(gl, gl), dl);
        let rg = _mm256_div_pd(_mm256_mul_pd(gr, gr), dr);
        let dg = _mm256_sub_pd(_mm256_add_pd(lg, rg), p_gain);
        let mut dg_a = [0.0; 4];
        store_f64x4(&mut dg_a, dg);
        (valid_mask, dg_a)
    }

    #[allow(clippy::too_many_arguments)]
    #[target_feature(enable = "avx512f,avx512vl,avx512dq")]
    fn accumulate_oblivious_cell_packed<const K: usize, const PACK: usize>(
        c_bin: &[HistBin],
        c_cnt: &[u32],
        level_bin_cnt: &[u32],
        k_fin: usize,
        cell_count: u32,
        parent_sums: &[HistBin],
        parent_gains: &[f64],
        eff_min_samples: u32,
        min_child_weight: f64,
        reg_lambda: f64,
        bin_gains: &mut [f64],
        bin_split_any: &mut [u8],
    ) {
        let n_cuts = k_fin.saturating_sub(1);
        let mut pg_arr = [0.0_f64; 8];
        let mut ph_arr = [0.0_f64; 8];
        let mut p_gain_arr = [0.0_f64; 8];
        for s in 0..PACK {
            for ch in 0..K {
                pg_arr[s * K + ch] = parent_sums[ch].sum_grad;
                ph_arr[s * K + ch] = parent_sums[ch].sum_hess;
                p_gain_arr[s * K + ch] = parent_gains[ch];
            }
        }

        let mut ls = [HistBin::zero(); K];
        let mut nl = 0u32;
        let mut prev_dg = [0.0_f64; K];
        let mut prev_vm = 0u8;
        let mut have_cached = false;
        let slot_mask = ((1u16 << K) - 1) as u8;

        let mut b_len = 0usize;
        let mut b_t = [0usize; PACK];
        let mut b_gl = [0.0_f64; 8];
        let mut b_hl = [0.0_f64; 8];

        let flush = |cnt: usize,
                     b_t: &[usize; PACK],
                     b_gl: &[f64; 8],
                     b_hl: &[f64; 8],
                     bin_gains: &mut [f64],
                     bin_split_any: &mut [u8],
                     prev_dg: &mut [f64; K],
                     prev_vm: &mut u8,
                     have_cached: &mut bool| {
            let n_lanes = cnt * K;
            if K == 1 && cnt == 1 {
                let t_idx = b_t[0];
                let l_bin = HistBin {
                    sum_grad: b_gl[0],
                    sum_hess: b_hl[0],
                };
                let p_ch = parent_sums[0];
                let diff = HistBin::subtract(p_ch, l_bin);
                let r_bin = if !super::check_bin_cancellation(p_ch, l_bin, diff) {
                    diff
                } else {
                    vector_right_sum_exact_suffix(c_bin, c_cnt, 1, 0, t_idx + 1, k_fin, None)
                };
                if let Some(dg_val) = super::eval_channel_unconstrained_delta(
                    l_bin,
                    r_bin,
                    parent_gains[0],
                    min_child_weight,
                    reg_lambda,
                ) {
                    bin_split_any[t_idx] = 1;
                    bin_gains[t_idx] += dg_val;
                    prev_dg[0] = dg_val;
                    *prev_vm = 1;
                } else {
                    prev_dg[0] = 0.0;
                    *prev_vm = 0;
                }
                *have_cached = true;
                return;
            }
            if n_lanes <= 4 {
                let active4 = (1i32 << n_lanes) - 1;
                let pg4 = load_f64x4(&[pg_arr[0], pg_arr[1], pg_arr[2], pg_arr[3]]);
                let ph4 = load_f64x4(&[ph_arr[0], ph_arr[1], ph_arr[2], ph_arr[3]]);
                let p_gain4 =
                    load_f64x4(&[p_gain_arr[0], p_gain_arr[1], p_gain_arr[2], p_gain_arr[3]]);
                let gl4 = load_f64x4(&[b_gl[0], b_gl[1], b_gl[2], b_gl[3]]);
                let hl4 = load_f64x4(&[b_hl[0], b_hl[1], b_hl[2], b_hl[3]]);
                let mut gr4 = _mm256_sub_pd(pg4, gl4);
                let mut hr4 = _mm256_sub_pd(ph4, hl4);
                let ok4 = fast_cancel_ok_4_256(pg4, ph4, gl4, gr4, hr4);
                let bad4 = (!ok4) & active4;
                if bad4 != 0 {
                    let mut gr_a = [0.0; 4];
                    let mut hr_a = [0.0; 4];
                    store_f64x4(&mut gr_a, gr4);
                    store_f64x4(&mut hr_a, hr4);
                    let mut fixed = false;
                    for (slot, &t_slot) in b_t.iter().enumerate().take(cnt) {
                        for (ch, &p_ch) in parent_sums.iter().enumerate().take(K) {
                            let lane = slot * K + ch;
                            if ((bad4 >> lane) & 1) != 0 {
                                let l_bin = HistBin {
                                    sum_grad: b_gl[lane],
                                    sum_hess: b_hl[lane],
                                };
                                let d_bin = HistBin {
                                    sum_grad: gr_a[lane],
                                    sum_hess: hr_a[lane],
                                };
                                if check_bin_cancellation_exact(p_ch, l_bin, d_bin) {
                                    let exact = vector_right_sum_exact_suffix(
                                        c_bin,
                                        c_cnt,
                                        K,
                                        ch,
                                        t_slot + 1,
                                        k_fin,
                                        None,
                                    );
                                    gr_a[lane] = exact.sum_grad;
                                    hr_a[lane] = exact.sum_hess;
                                    fixed = true;
                                }
                            }
                        }
                    }
                    if fixed {
                        gr4 = load_f64x4(&gr_a);
                        hr4 = load_f64x4(&hr_a);
                    }
                }
                let (vm4, dg4) = eval_4_lanes_gain_256(
                    gl4,
                    hl4,
                    gr4,
                    hr4,
                    p_gain4,
                    active4,
                    min_child_weight,
                    reg_lambda,
                );
                let vm = vm4 as u8;
                for slot in 0..cnt {
                    let m = (vm >> (slot * K)) & slot_mask;
                    let t_idx = b_t[slot];
                    if m != 0 {
                        bin_split_any[t_idx] = 1;
                        let mut acc = bin_gains[t_idx];
                        if m == slot_mask {
                            for ch in 0..K {
                                acc += dg4[slot * K + ch];
                            }
                        } else {
                            for ch in 0..K {
                                if ((m >> ch) & 1) != 0 {
                                    acc += dg4[slot * K + ch];
                                }
                            }
                        }
                        bin_gains[t_idx] = acc;
                    }
                    if slot + 1 == cnt {
                        for ch in 0..K {
                            prev_dg[ch] = dg4[slot * K + ch];
                        }
                        *prev_vm = m;
                        *have_cached = true;
                    }
                }
                return;
            }

            let pg_rep = load_f64x8(&pg_arr);
            let ph_rep = load_f64x8(&ph_arr);
            let p_gain_rep = load_f64x8(&p_gain_arr);
            let active = ((1u16 << n_lanes) - 1) as __mmask8;
            let gl = load_f64x8(b_gl);
            let hl = load_f64x8(b_hl);
            let mut gr = _mm512_sub_pd(pg_rep, gl);
            let mut hr = _mm512_sub_pd(ph_rep, hl);
            let ok = fast_cancel_ok_8(pg_rep, ph_rep, gl, gr, hr);
            let bad = (!ok) & active;
            if bad != 0 {
                let mut gr_a = [0.0; 8];
                let mut hr_a = [0.0; 8];
                store_f64x8(&mut gr_a, gr);
                store_f64x8(&mut hr_a, hr);
                let mut fixed = false;
                for (slot, &t_slot) in b_t.iter().enumerate().take(cnt) {
                    for (ch, &p_ch) in parent_sums.iter().enumerate().take(K) {
                        let lane = slot * K + ch;
                        if ((bad >> lane) & 1) != 0 {
                            let l_bin = HistBin {
                                sum_grad: b_gl[lane],
                                sum_hess: b_hl[lane],
                            };
                            let d_bin = HistBin {
                                sum_grad: gr_a[lane],
                                sum_hess: hr_a[lane],
                            };
                            if check_bin_cancellation_exact(p_ch, l_bin, d_bin) {
                                let exact = vector_right_sum_exact_suffix(
                                    c_bin,
                                    c_cnt,
                                    K,
                                    ch,
                                    t_slot + 1,
                                    k_fin,
                                    None,
                                );
                                gr_a[lane] = exact.sum_grad;
                                hr_a[lane] = exact.sum_hess;
                                fixed = true;
                            }
                        }
                    }
                }
                if fixed {
                    gr = load_f64x8(&gr_a);
                    hr = load_f64x8(&hr_a);
                }
            }
            let (vm, dg) = eval_8_lanes_gain(
                gl,
                hl,
                gr,
                hr,
                p_gain_rep,
                active,
                min_child_weight,
                reg_lambda,
            );
            for slot in 0..cnt {
                let m = (vm >> (slot * K)) & slot_mask;
                let t_idx = b_t[slot];
                if m != 0 {
                    bin_split_any[t_idx] = 1;
                    let mut acc = bin_gains[t_idx];
                    if m == slot_mask {
                        for ch in 0..K {
                            acc += dg[slot * K + ch];
                        }
                    } else {
                        for ch in 0..K {
                            if ((m >> ch) & 1) != 0 {
                                acc += dg[slot * K + ch];
                            }
                        }
                    }
                    bin_gains[t_idx] = acc;
                }
                if slot + 1 == cnt {
                    for ch in 0..K {
                        prev_dg[ch] = dg[slot * K + ch];
                    }
                    *prev_vm = m;
                    *have_cached = true;
                }
            }
        };

        for t in 0..n_cuts {
            let cnt = c_cnt[t];
            if cnt > 0 {
                nl = nl.saturating_add(cnt);
                let bo = t * K;
                for ch in 0..K {
                    ls[ch].add_assign(c_bin[bo + ch]);
                }
                have_cached = false;
                if nl < eff_min_samples {
                    continue;
                }
                let Some(nr) = cell_count.checked_sub(nl) else {
                    break;
                };
                if nr < eff_min_samples {
                    break;
                }
                b_t[b_len] = t;
                for ch in 0..K {
                    b_gl[b_len * K + ch] = ls[ch].sum_grad;
                    b_hl[b_len * K + ch] = ls[ch].sum_hess;
                }
                b_len += 1;
                if b_len == PACK {
                    flush(
                        PACK,
                        &b_t,
                        &b_gl,
                        &b_hl,
                        bin_gains,
                        bin_split_any,
                        &mut prev_dg,
                        &mut prev_vm,
                        &mut have_cached,
                    );
                    b_len = 0;
                }
            } else {
                if level_bin_cnt[t] == 0 || nl < eff_min_samples {
                    continue;
                }
                if b_len > 0 {
                    flush(
                        b_len,
                        &b_t,
                        &b_gl,
                        &b_hl,
                        bin_gains,
                        bin_split_any,
                        &mut prev_dg,
                        &mut prev_vm,
                        &mut have_cached,
                    );
                    b_len = 0;
                }
                if have_cached && prev_vm != 0 {
                    bin_split_any[t] = 1;
                    let mut acc = bin_gains[t];
                    if prev_vm == slot_mask {
                        for &v in &prev_dg {
                            acc += v;
                        }
                    } else {
                        for (ch, &v) in prev_dg.iter().enumerate() {
                            if ((prev_vm >> ch) & 1) != 0 {
                                acc += v;
                            }
                        }
                    }
                    bin_gains[t] = acc;
                }
            }
        }
        if b_len > 0 {
            flush(
                b_len,
                &b_t,
                &b_gl,
                &b_hl,
                bin_gains,
                bin_split_any,
                &mut prev_dg,
                &mut prev_vm,
                &mut have_cached,
            );
        }
    }

    #[allow(clippy::too_many_arguments)]
    #[target_feature(enable = "avx512f,avx512vl,avx512dq")]
    pub(super) fn accumulate_oblivious_cell_gains(
        c_bin: &[HistBin],
        c_cnt: &[u32],
        level_bin_cnt: &[u32],
        k_fin: usize,
        k_outputs: usize,
        cell_count: u32,
        parent_sums: &[HistBin],
        parent_gains: &[f64],
        min_child_samples: u32,
        min_child_weight: f64,
        reg_lambda: f64,
        bin_gains: &mut [f64],
        bin_split_any: &mut [u8],
    ) {
        let n_cuts = k_fin.saturating_sub(1);
        let eff_min_samples = min_child_samples.max(1);
        if n_cuts == 0 || cell_count < eff_min_samples.saturating_mul(2) {
            return;
        }
        match k_outputs {
            1 => {
                accumulate_oblivious_cell_packed::<1, 8>(
                    c_bin,
                    c_cnt,
                    level_bin_cnt,
                    k_fin,
                    cell_count,
                    parent_sums,
                    parent_gains,
                    eff_min_samples,
                    min_child_weight,
                    reg_lambda,
                    bin_gains,
                    bin_split_any,
                );
                return;
            }
            2 => {
                accumulate_oblivious_cell_packed::<2, 4>(
                    c_bin,
                    c_cnt,
                    level_bin_cnt,
                    k_fin,
                    cell_count,
                    parent_sums,
                    parent_gains,
                    eff_min_samples,
                    min_child_weight,
                    reg_lambda,
                    bin_gains,
                    bin_split_any,
                );
                return;
            }
            3 => {
                accumulate_oblivious_cell_packed::<3, 2>(
                    c_bin,
                    c_cnt,
                    level_bin_cnt,
                    k_fin,
                    cell_count,
                    parent_sums,
                    parent_gains,
                    eff_min_samples,
                    min_child_weight,
                    reg_lambda,
                    bin_gains,
                    bin_split_any,
                );
                return;
            }
            4 => {
                accumulate_oblivious_cell_packed::<4, 2>(
                    c_bin,
                    c_cnt,
                    level_bin_cnt,
                    k_fin,
                    cell_count,
                    parent_sums,
                    parent_gains,
                    eff_min_samples,
                    min_child_weight,
                    reg_lambda,
                    bin_gains,
                    bin_split_any,
                );
                return;
            }
            7 => {
                accumulate_oblivious_cell_k7(
                    c_bin,
                    c_cnt,
                    level_bin_cnt,
                    k_fin,
                    cell_count,
                    parent_sums,
                    parent_gains,
                    eff_min_samples,
                    min_child_weight,
                    reg_lambda,
                    bin_gains,
                    bin_split_any,
                );
                return;
            }
            _ => {}
        }

        // General AVX-512 cell-outer loop in 8-channel ZMM tiles in strict ascending `k_base` order.
        let mut k_base = 0usize;
        while k_base < k_outputs {
            let n = (k_outputs - k_base).min(8);
            let active = ((1u16 << n) - 1) as __mmask8;
            let (pg, ph) = load_hist_soa8(parent_sums, k_base, n);
            let p_gain = load_f64_partial8(parent_gains, k_base, n);
            let mut gl = _mm512_setzero_pd();
            let mut hl = _mm512_setzero_pd();
            let mut nl = 0u32;
            let mut prev_dg = [0.0_f64; 8];
            let mut prev_vm: __mmask8 = 0;
            let mut have_cached = false;

            for t in 0..n_cuts {
                let cnt = c_cnt[t];
                if cnt > 0 {
                    nl = nl.saturating_add(cnt);
                    let (bg, bh) = load_hist_soa8(c_bin, t * k_outputs + k_base, n);
                    gl = _mm512_add_pd(gl, bg);
                    hl = _mm512_add_pd(hl, bh);
                    have_cached = false;
                    if nl < eff_min_samples {
                        continue;
                    }
                    let Some(nr) = cell_count.checked_sub(nl) else {
                        break;
                    };
                    if nr < eff_min_samples {
                        break;
                    }
                } else {
                    if level_bin_cnt[t] == 0 || nl < eff_min_samples {
                        continue;
                    }
                    if have_cached {
                        if prev_vm != 0 {
                            bin_split_any[t] = 1;
                            let (acc, _) = sum_masked_8(bin_gains[t], prev_vm, active, &prev_dg, n);
                            bin_gains[t] = acc;
                        }
                        continue;
                    }
                }

                let (vm, dg) = eval_8_channels_guarded(
                    gl,
                    hl,
                    pg,
                    ph,
                    p_gain,
                    active,
                    n,
                    c_bin,
                    c_cnt,
                    k_outputs,
                    k_base,
                    t + 1,
                    k_fin,
                    None,
                    min_child_weight,
                    reg_lambda,
                );
                prev_dg = dg;
                prev_vm = vm;
                have_cached = true;
                if vm != 0 {
                    bin_split_any[t] = 1;
                    let (acc, _) = sum_masked_8(bin_gains[t], vm, active, &dg, n);
                    bin_gains[t] = acc;
                }
            }
            k_base += n;
        }
    }

    #[allow(clippy::too_many_arguments)]
    #[target_feature(enable = "avx512f,avx512vl,avx512dq")]
    fn accumulate_oblivious_cell_k7_with_missing(
        c_bin: &[HistBin],
        c_cnt: &[u32],
        level_bin_cnt: &[u32],
        k_fin: usize,
        cell_count: u32,
        c_miss_cnt: u32,
        parent_sums: &[HistBin],
        parent_gains: &[f64],
        eff_min_samples: u32,
        min_child_weight: f64,
        reg_lambda: f64,
        bin_gains_dl: &mut [f64],
        bin_split_any_dl: &mut [u8],
        bin_gains_dr: &mut [f64],
        bin_split_any_dr: &mut [u8],
    ) {
        let mb = k_fin;
        let n_cuts = k_fin - 1;
        let last_fin = k_fin - 1;
        let miss_base = mb * 7;
        let (pg, ph) = load_hist_soa8(parent_sums, 0, 7);
        let p_gain = load_f64_partial8(parent_gains, 0, 7);
        let (mg, mh) = load_hist_soa8(c_bin, miss_base, 7);
        let mut gl = _mm512_setzero_pd();
        let mut hl = _mm512_setzero_pd();
        let mut fin_nl = 0u32;
        let mut exhausted_right = false;

        if c_miss_cnt == 0 {
            let mut prev_dg = [0.0_f64; 8];
            let mut prev_vm: __mmask8 = 0;
            let mut have_cached = false;

            for t in 0..n_cuts {
                let cnt = c_cnt[t];
                if cnt > 0 {
                    fin_nl = fin_nl.saturating_add(cnt);
                    let (bg, bh) = load_hist_soa8(c_bin, t * 7, 7);
                    gl = _mm512_add_pd(gl, bg);
                    hl = _mm512_add_pd(hl, bh);
                    have_cached = false;
                    if fin_nl < eff_min_samples {
                        continue;
                    }
                    let Some(nr) = cell_count.checked_sub(fin_nl) else {
                        exhausted_right = true;
                        break;
                    };
                    if nr < eff_min_samples {
                        exhausted_right = true;
                        break;
                    }
                } else {
                    if level_bin_cnt[t] == 0 || fin_nl < eff_min_samples {
                        continue;
                    }
                    if have_cached {
                        if prev_vm != 0 {
                            bin_split_any_dl[t] = 1;
                            bin_split_any_dr[t] = 1;
                            let (acc_dl, _) =
                                sum_masked_8(bin_gains_dl[t], prev_vm, 0x7F, &prev_dg, 7);
                            let (acc_dr, _) =
                                sum_masked_8(bin_gains_dr[t], prev_vm, 0x7F, &prev_dg, 7);
                            bin_gains_dl[t] = acc_dl;
                            bin_gains_dr[t] = acc_dr;
                        }
                        continue;
                    }
                }

                let (vm, dg) = eval_8_channels_guarded(
                    gl,
                    hl,
                    pg,
                    ph,
                    p_gain,
                    0x7F,
                    7,
                    c_bin,
                    c_cnt,
                    7,
                    0,
                    t + 1,
                    k_fin,
                    None,
                    min_child_weight,
                    reg_lambda,
                );
                prev_dg = dg;
                prev_vm = vm;
                have_cached = true;
                if vm != 0 {
                    bin_split_any_dl[t] = 1;
                    bin_split_any_dr[t] = 1;
                    let (acc_dl, _) = sum_masked_8(bin_gains_dl[t], vm, 0x7F, &dg, 7);
                    let (acc_dr, _) = sum_masked_8(bin_gains_dr[t], vm, 0x7F, &dg, 7);
                    bin_gains_dl[t] = acc_dl;
                    bin_gains_dr[t] = acc_dr;
                }
            }
        } else {
            let mut prev_dg_dl = [0.0_f64; 8];
            let mut prev_vm_dl: __mmask8 = 0;
            let mut have_cached_dl = false;
            let mut prev_dg_dr = [0.0_f64; 8];
            let mut prev_vm_dr: __mmask8 = 0;
            let mut have_cached_dr = false;

            for t in 0..n_cuts {
                let cnt = c_cnt[t];
                if cnt > 0 {
                    fin_nl = fin_nl.saturating_add(cnt);
                    let (bg, bh) = load_hist_soa8(c_bin, t * 7, 7);
                    gl = _mm512_add_pd(gl, bg);
                    hl = _mm512_add_pd(hl, bh);
                    have_cached_dl = false;
                    have_cached_dr = false;
                } else if level_bin_cnt[t] == 0 {
                    continue;
                }

                let Some(nr_dr) = cell_count.checked_sub(fin_nl) else {
                    exhausted_right = true;
                    break;
                };
                if nr_dr < eff_min_samples {
                    exhausted_right = true;
                    break;
                }

                let nl_dl = fin_nl.saturating_add(c_miss_cnt);
                if nl_dl >= eff_min_samples
                    && cell_count
                        .checked_sub(nl_dl)
                        .is_some_and(|nr_dl| nr_dl >= eff_min_samples)
                {
                    if have_cached_dl {
                        if prev_vm_dl != 0 {
                            bin_split_any_dl[t] = 1;
                            let (acc, _) =
                                sum_masked_8(bin_gains_dl[t], prev_vm_dl, 0x7F, &prev_dg_dl, 7);
                            bin_gains_dl[t] = acc;
                        }
                    } else {
                        let (vm, dg) = eval_8_channels_guarded(
                            _mm512_add_pd(gl, mg),
                            _mm512_add_pd(hl, mh),
                            pg,
                            ph,
                            p_gain,
                            0x7F,
                            7,
                            c_bin,
                            c_cnt,
                            7,
                            0,
                            t + 1,
                            k_fin,
                            None,
                            min_child_weight,
                            reg_lambda,
                        );
                        prev_dg_dl = dg;
                        prev_vm_dl = vm;
                        have_cached_dl = true;
                        if vm != 0 {
                            bin_split_any_dl[t] = 1;
                            let (acc, _) = sum_masked_8(bin_gains_dl[t], vm, 0x7F, &dg, 7);
                            bin_gains_dl[t] = acc;
                        }
                    }
                }

                if fin_nl >= eff_min_samples {
                    if have_cached_dr {
                        if prev_vm_dr != 0 {
                            bin_split_any_dr[t] = 1;
                            let (acc, _) =
                                sum_masked_8(bin_gains_dr[t], prev_vm_dr, 0x7F, &prev_dg_dr, 7);
                            bin_gains_dr[t] = acc;
                        }
                    } else {
                        let (vm, dg) = eval_8_channels_guarded(
                            gl,
                            hl,
                            pg,
                            ph,
                            p_gain,
                            0x7F,
                            7,
                            c_bin,
                            c_cnt,
                            7,
                            0,
                            t + 1,
                            k_fin,
                            Some(miss_base),
                            min_child_weight,
                            reg_lambda,
                        );
                        prev_dg_dr = dg;
                        prev_vm_dr = vm;
                        have_cached_dr = true;
                        if vm != 0 {
                            bin_split_any_dr[t] = 1;
                            let (acc, _) = sum_masked_8(bin_gains_dr[t], vm, 0x7F, &dg, 7);
                            bin_gains_dr[t] = acc;
                        }
                    }
                }
            }
        }

        if !exhausted_right {
            let cnt = c_cnt[last_fin];
            if cnt > 0 {
                fin_nl = fin_nl.saturating_add(cnt);
                let (bg, bh) = load_hist_soa8(c_bin, last_fin * 7, 7);
                gl = _mm512_add_pd(gl, bg);
                hl = _mm512_add_pd(hl, bh);
            }
            if fin_nl >= eff_min_samples
                && cell_count
                    .checked_sub(fin_nl)
                    .is_some_and(|nr| nr >= eff_min_samples)
            {
                let (vm, dg) =
                    eval_8_lanes_gain(gl, hl, mg, mh, p_gain, 0x7F, min_child_weight, reg_lambda);
                if vm != 0 {
                    bin_split_any_dr[last_fin] = 1;
                    let (acc, _) = sum_masked_8(bin_gains_dr[last_fin], vm, 0x7F, &dg, 7);
                    bin_gains_dr[last_fin] = acc;
                }
            }
        }
    }

    #[allow(clippy::too_many_arguments)]
    #[target_feature(enable = "avx512f,avx512vl,avx512dq")]
    fn accumulate_oblivious_cell_packed_with_missing<const K: usize, const PACK: usize>(
        c_bin: &[HistBin],
        c_cnt: &[u32],
        level_bin_cnt: &[u32],
        k_fin: usize,
        cell_count: u32,
        c_miss_cnt: u32,
        parent_sums: &[HistBin],
        parent_gains: &[f64],
        eff_min_samples: u32,
        min_child_weight: f64,
        reg_lambda: f64,
        bin_gains_dl: &mut [f64],
        bin_split_any_dl: &mut [u8],
        bin_gains_dr: &mut [f64],
        bin_split_any_dr: &mut [u8],
    ) {
        let mb = k_fin;
        let n_cuts = k_fin - 1;
        let last_fin = k_fin - 1;
        let miss_base = mb * K;

        let mut pg_arr = [0.0_f64; 8];
        let mut ph_arr = [0.0_f64; 8];
        let mut p_gain_arr = [0.0_f64; 8];
        for s in 0..PACK {
            for ch in 0..K {
                pg_arr[s * K + ch] = parent_sums[ch].sum_grad;
                ph_arr[s * K + ch] = parent_sums[ch].sum_hess;
                p_gain_arr[s * K + ch] = parent_gains[ch];
            }
        }
        let mut miss_bins = [HistBin::zero(); K];
        miss_bins.copy_from_slice(&c_bin[miss_base..miss_base + K]);

        let mut ls = [HistBin::zero(); K];
        let mut fin_nl = 0u32;
        let mut state_gen = 0usize;
        let mut exhausted_right = false;

        let mut prev_dg_dl = [0.0_f64; K];
        let mut prev_vm_dl = 0u8;
        let mut have_cached_dl = false;
        let mut prev_dg_dr = [0.0_f64; K];
        let mut prev_vm_dr = 0u8;
        let mut have_cached_dr = false;

        let slot_mask = ((1u16 << K) - 1) as u8;
        let no_missing = c_miss_cnt == 0;

        let mut b_len = 0usize;
        let mut b_t = [0usize; PACK];
        let mut b_is_dr = [false; PACK];
        let mut b_gen = [0usize; PACK];
        let mut b_gl = [0.0_f64; 8];
        let mut b_hl = [0.0_f64; 8];

        let apply_slot = |t_idx: usize,
                          is_dr: bool,
                          slot_gen: usize,
                          cur_gen: usize,
                          m: u8,
                          slot_dg: &[f64],
                          bin_gains_dl: &mut [f64],
                          bin_split_any_dl: &mut [u8],
                          bin_gains_dr: &mut [f64],
                          bin_split_any_dr: &mut [u8],
                          prev_dg_dl: &mut [f64; K],
                          prev_vm_dl: &mut u8,
                          have_cached_dl: &mut bool,
                          prev_dg_dr: &mut [f64; K],
                          prev_vm_dr: &mut u8,
                          have_cached_dr: &mut bool| {
            if no_missing {
                if m != 0 {
                    bin_split_any_dl[t_idx] = 1;
                    bin_split_any_dr[t_idx] = 1;
                    let mut acc_dl = bin_gains_dl[t_idx];
                    let mut acc_dr = bin_gains_dr[t_idx];
                    if m == slot_mask {
                        for &v in slot_dg.iter().take(K) {
                            acc_dl += v;
                            acc_dr += v;
                        }
                    } else {
                        for (ch, &v) in slot_dg.iter().enumerate().take(K) {
                            if ((m >> ch) & 1) != 0 {
                                acc_dl += v;
                                acc_dr += v;
                            }
                        }
                    }
                    bin_gains_dl[t_idx] = acc_dl;
                    bin_gains_dr[t_idx] = acc_dr;
                }
                if slot_gen == cur_gen {
                    prev_dg_dl[..K].copy_from_slice(&slot_dg[..K]);
                    *prev_vm_dl = m;
                    *have_cached_dl = true;
                }
            } else if !is_dr {
                if m != 0 {
                    bin_split_any_dl[t_idx] = 1;
                    let mut acc = bin_gains_dl[t_idx];
                    if m == slot_mask {
                        for &v in slot_dg.iter().take(K) {
                            acc += v;
                        }
                    } else {
                        for (ch, &v) in slot_dg.iter().enumerate().take(K) {
                            if ((m >> ch) & 1) != 0 {
                                acc += v;
                            }
                        }
                    }
                    bin_gains_dl[t_idx] = acc;
                }
                if slot_gen == cur_gen {
                    prev_dg_dl[..K].copy_from_slice(&slot_dg[..K]);
                    *prev_vm_dl = m;
                    *have_cached_dl = true;
                }
            } else {
                if m != 0 {
                    bin_split_any_dr[t_idx] = 1;
                    let mut acc = bin_gains_dr[t_idx];
                    if m == slot_mask {
                        for &v in slot_dg.iter().take(K) {
                            acc += v;
                        }
                    } else {
                        for (ch, &v) in slot_dg.iter().enumerate().take(K) {
                            if ((m >> ch) & 1) != 0 {
                                acc += v;
                            }
                        }
                    }
                    bin_gains_dr[t_idx] = acc;
                }
                if slot_gen == cur_gen {
                    prev_dg_dr[..K].copy_from_slice(&slot_dg[..K]);
                    *prev_vm_dr = m;
                    *have_cached_dr = true;
                }
            }
        };

        let flush = |cnt: usize,
                     cur_gen: usize,
                     b_t: &[usize; PACK],
                     b_is_dr: &[bool; PACK],
                     b_gen: &[usize; PACK],
                     b_gl: &[f64; 8],
                     b_hl: &[f64; 8],
                     bin_gains_dl: &mut [f64],
                     bin_split_any_dl: &mut [u8],
                     bin_gains_dr: &mut [f64],
                     bin_split_any_dr: &mut [u8],
                     prev_dg_dl: &mut [f64; K],
                     prev_vm_dl: &mut u8,
                     have_cached_dl: &mut bool,
                     prev_dg_dr: &mut [f64; K],
                     prev_vm_dr: &mut u8,
                     have_cached_dr: &mut bool| {
            let n_lanes = cnt * K;
            if K == 1 && cnt == 1 {
                let t_idx = b_t[0];
                let is_dr = b_is_dr[0];
                let l_bin = HistBin {
                    sum_grad: b_gl[0],
                    sum_hess: b_hl[0],
                };
                let p_ch = parent_sums[0];
                let diff = HistBin::subtract(p_ch, l_bin);
                let r_miss = (!no_missing && is_dr).then_some(miss_bins[0]);
                let r_bin = if !super::check_bin_cancellation(p_ch, l_bin, diff) {
                    diff
                } else {
                    vector_right_sum_exact_suffix(c_bin, c_cnt, 1, 0, t_idx + 1, k_fin, r_miss)
                };
                let (m, dg_arr) = if let Some(dg_val) = super::eval_channel_unconstrained_delta(
                    l_bin,
                    r_bin,
                    parent_gains[0],
                    min_child_weight,
                    reg_lambda,
                ) {
                    (1u8, [dg_val])
                } else {
                    (0u8, [0.0])
                };
                apply_slot(
                    t_idx,
                    is_dr,
                    b_gen[0],
                    cur_gen,
                    m,
                    &dg_arr,
                    bin_gains_dl,
                    bin_split_any_dl,
                    bin_gains_dr,
                    bin_split_any_dr,
                    prev_dg_dl,
                    prev_vm_dl,
                    have_cached_dl,
                    prev_dg_dr,
                    prev_vm_dr,
                    have_cached_dr,
                );
                return;
            }
            if n_lanes <= 4 {
                let active4 = (1i32 << n_lanes) - 1;
                let pg4 = load_f64x4(&[pg_arr[0], pg_arr[1], pg_arr[2], pg_arr[3]]);
                let ph4 = load_f64x4(&[ph_arr[0], ph_arr[1], ph_arr[2], ph_arr[3]]);
                let p_gain4 =
                    load_f64x4(&[p_gain_arr[0], p_gain_arr[1], p_gain_arr[2], p_gain_arr[3]]);
                let gl4 = load_f64x4(&[b_gl[0], b_gl[1], b_gl[2], b_gl[3]]);
                let hl4 = load_f64x4(&[b_hl[0], b_hl[1], b_hl[2], b_hl[3]]);
                let mut gr4 = _mm256_sub_pd(pg4, gl4);
                let mut hr4 = _mm256_sub_pd(ph4, hl4);
                let ok4 = fast_cancel_ok_4_256(pg4, ph4, gl4, gr4, hr4);
                let bad4 = (!ok4) & active4;
                if bad4 != 0 {
                    let mut gr_a = [0.0; 4];
                    let mut hr_a = [0.0; 4];
                    store_f64x4(&mut gr_a, gr4);
                    store_f64x4(&mut hr_a, hr4);
                    let mut fixed = false;
                    for (slot, &t_slot) in b_t.iter().enumerate().take(cnt) {
                        let is_dr = b_is_dr[slot];
                        for (ch, &p_ch) in parent_sums.iter().enumerate().take(K) {
                            let lane = slot * K + ch;
                            if ((bad4 >> lane) & 1) != 0 {
                                let l_bin = HistBin {
                                    sum_grad: b_gl[lane],
                                    sum_hess: b_hl[lane],
                                };
                                let d_bin = HistBin {
                                    sum_grad: gr_a[lane],
                                    sum_hess: hr_a[lane],
                                };
                                if check_bin_cancellation_exact(p_ch, l_bin, d_bin) {
                                    let r_miss = (!no_missing && is_dr).then_some(miss_bins[ch]);
                                    let exact = vector_right_sum_exact_suffix(
                                        c_bin,
                                        c_cnt,
                                        K,
                                        ch,
                                        t_slot + 1,
                                        k_fin,
                                        r_miss,
                                    );
                                    gr_a[lane] = exact.sum_grad;
                                    hr_a[lane] = exact.sum_hess;
                                    fixed = true;
                                }
                            }
                        }
                    }
                    if fixed {
                        gr4 = load_f64x4(&gr_a);
                        hr4 = load_f64x4(&hr_a);
                    }
                }
                let (vm4, dg4) = eval_4_lanes_gain_256(
                    gl4,
                    hl4,
                    gr4,
                    hr4,
                    p_gain4,
                    active4,
                    min_child_weight,
                    reg_lambda,
                );
                let vm = vm4 as u8;
                for slot in 0..cnt {
                    let m = (vm >> (slot * K)) & slot_mask;
                    apply_slot(
                        b_t[slot],
                        b_is_dr[slot],
                        b_gen[slot],
                        cur_gen,
                        m,
                        &dg4[slot * K..slot * K + K],
                        bin_gains_dl,
                        bin_split_any_dl,
                        bin_gains_dr,
                        bin_split_any_dr,
                        prev_dg_dl,
                        prev_vm_dl,
                        have_cached_dl,
                        prev_dg_dr,
                        prev_vm_dr,
                        have_cached_dr,
                    );
                }
                return;
            }

            let pg_rep = load_f64x8(&pg_arr);
            let ph_rep = load_f64x8(&ph_arr);
            let p_gain_rep = load_f64x8(&p_gain_arr);
            let active = ((1u16 << n_lanes) - 1) as __mmask8;
            let gl = load_f64x8(b_gl);
            let hl = load_f64x8(b_hl);
            let mut gr = _mm512_sub_pd(pg_rep, gl);
            let mut hr = _mm512_sub_pd(ph_rep, hl);
            let ok = fast_cancel_ok_8(pg_rep, ph_rep, gl, gr, hr);
            let bad = (!ok) & active;
            if bad != 0 {
                let mut gr_a = [0.0; 8];
                let mut hr_a = [0.0; 8];
                store_f64x8(&mut gr_a, gr);
                store_f64x8(&mut hr_a, hr);
                let mut fixed = false;
                for (slot, &t_slot) in b_t.iter().enumerate().take(cnt) {
                    let is_dr = b_is_dr[slot];
                    for (ch, &p_ch) in parent_sums.iter().enumerate().take(K) {
                        let lane = slot * K + ch;
                        if ((bad >> lane) & 1) != 0 {
                            let l_bin = HistBin {
                                sum_grad: b_gl[lane],
                                sum_hess: b_hl[lane],
                            };
                            let d_bin = HistBin {
                                sum_grad: gr_a[lane],
                                sum_hess: hr_a[lane],
                            };
                            if check_bin_cancellation_exact(p_ch, l_bin, d_bin) {
                                let r_miss = (!no_missing && is_dr).then_some(miss_bins[ch]);
                                let exact = vector_right_sum_exact_suffix(
                                    c_bin,
                                    c_cnt,
                                    K,
                                    ch,
                                    t_slot + 1,
                                    k_fin,
                                    r_miss,
                                );
                                gr_a[lane] = exact.sum_grad;
                                hr_a[lane] = exact.sum_hess;
                                fixed = true;
                            }
                        }
                    }
                }
                if fixed {
                    gr = load_f64x8(&gr_a);
                    hr = load_f64x8(&hr_a);
                }
            }
            let (vm, dg) = eval_8_lanes_gain(
                gl,
                hl,
                gr,
                hr,
                p_gain_rep,
                active,
                min_child_weight,
                reg_lambda,
            );
            for slot in 0..cnt {
                let m = (vm >> (slot * K)) & slot_mask;
                apply_slot(
                    b_t[slot],
                    b_is_dr[slot],
                    b_gen[slot],
                    cur_gen,
                    m,
                    &dg[slot * K..slot * K + K],
                    bin_gains_dl,
                    bin_split_any_dl,
                    bin_gains_dr,
                    bin_split_any_dr,
                    prev_dg_dl,
                    prev_vm_dl,
                    have_cached_dl,
                    prev_dg_dr,
                    prev_vm_dr,
                    have_cached_dr,
                );
            }
        };

        if no_missing {
            for t in 0..n_cuts {
                let cnt = c_cnt[t];
                if cnt > 0 {
                    fin_nl = fin_nl.saturating_add(cnt);
                    let bo = t * K;
                    for ch in 0..K {
                        ls[ch].add_assign(c_bin[bo + ch]);
                    }
                    state_gen += 1;
                    have_cached_dl = false;
                    if fin_nl < eff_min_samples {
                        continue;
                    }
                    let Some(nr) = cell_count.checked_sub(fin_nl) else {
                        exhausted_right = true;
                        break;
                    };
                    if nr < eff_min_samples {
                        exhausted_right = true;
                        break;
                    }
                    b_t[b_len] = t;
                    b_is_dr[b_len] = false;
                    b_gen[b_len] = state_gen;
                    for ch in 0..K {
                        b_gl[b_len * K + ch] = ls[ch].sum_grad;
                        b_hl[b_len * K + ch] = ls[ch].sum_hess;
                    }
                    b_len += 1;
                    if b_len == PACK {
                        flush(
                            PACK,
                            state_gen,
                            &b_t,
                            &b_is_dr,
                            &b_gen,
                            &b_gl,
                            &b_hl,
                            bin_gains_dl,
                            bin_split_any_dl,
                            bin_gains_dr,
                            bin_split_any_dr,
                            &mut prev_dg_dl,
                            &mut prev_vm_dl,
                            &mut have_cached_dl,
                            &mut prev_dg_dr,
                            &mut prev_vm_dr,
                            &mut have_cached_dr,
                        );
                        b_len = 0;
                    }
                } else {
                    if level_bin_cnt[t] == 0 || fin_nl < eff_min_samples {
                        continue;
                    }
                    if b_len > 0 {
                        flush(
                            b_len,
                            state_gen,
                            &b_t,
                            &b_is_dr,
                            &b_gen,
                            &b_gl,
                            &b_hl,
                            bin_gains_dl,
                            bin_split_any_dl,
                            bin_gains_dr,
                            bin_split_any_dr,
                            &mut prev_dg_dl,
                            &mut prev_vm_dl,
                            &mut have_cached_dl,
                            &mut prev_dg_dr,
                            &mut prev_vm_dr,
                            &mut have_cached_dr,
                        );
                        b_len = 0;
                    }
                    if have_cached_dl && prev_vm_dl != 0 {
                        bin_split_any_dl[t] = 1;
                        bin_split_any_dr[t] = 1;
                        let mut acc_dl = bin_gains_dl[t];
                        let mut acc_dr = bin_gains_dr[t];
                        if prev_vm_dl == slot_mask {
                            for &v in &prev_dg_dl {
                                acc_dl += v;
                                acc_dr += v;
                            }
                        } else {
                            for (ch, &v) in prev_dg_dl.iter().enumerate() {
                                if ((prev_vm_dl >> ch) & 1) != 0 {
                                    acc_dl += v;
                                    acc_dr += v;
                                }
                            }
                        }
                        bin_gains_dl[t] = acc_dl;
                        bin_gains_dr[t] = acc_dr;
                    }
                }
            }
        } else {
            for t in 0..n_cuts {
                let cnt = c_cnt[t];
                if cnt > 0 {
                    fin_nl = fin_nl.saturating_add(cnt);
                    let bo = t * K;
                    for ch in 0..K {
                        ls[ch].add_assign(c_bin[bo + ch]);
                    }
                    state_gen += 1;
                    have_cached_dl = false;
                    have_cached_dr = false;
                } else if level_bin_cnt[t] == 0 {
                    continue;
                }

                let Some(nr_dr) = cell_count.checked_sub(fin_nl) else {
                    exhausted_right = true;
                    break;
                };
                if nr_dr < eff_min_samples {
                    exhausted_right = true;
                    break;
                }

                let nl_dl = fin_nl.saturating_add(c_miss_cnt);
                let dl_ok = nl_dl >= eff_min_samples
                    && cell_count
                        .checked_sub(nl_dl)
                        .is_some_and(|nr_dl| nr_dl >= eff_min_samples);
                let dr_ok = fin_nl >= eff_min_samples;

                if cnt == 0 && b_len > 0 {
                    flush(
                        b_len,
                        state_gen,
                        &b_t,
                        &b_is_dr,
                        &b_gen,
                        &b_gl,
                        &b_hl,
                        bin_gains_dl,
                        bin_split_any_dl,
                        bin_gains_dr,
                        bin_split_any_dr,
                        &mut prev_dg_dl,
                        &mut prev_vm_dl,
                        &mut have_cached_dl,
                        &mut prev_dg_dr,
                        &mut prev_vm_dr,
                        &mut have_cached_dr,
                    );
                    b_len = 0;
                }

                if dl_ok {
                    if cnt == 0 && have_cached_dl {
                        if prev_vm_dl != 0 {
                            bin_split_any_dl[t] = 1;
                            let mut acc = bin_gains_dl[t];
                            if prev_vm_dl == slot_mask {
                                for &v in &prev_dg_dl {
                                    acc += v;
                                }
                            } else {
                                for (ch, &v) in prev_dg_dl.iter().enumerate() {
                                    if ((prev_vm_dl >> ch) & 1) != 0 {
                                        acc += v;
                                    }
                                }
                            }
                            bin_gains_dl[t] = acc;
                        }
                    } else {
                        b_t[b_len] = t;
                        b_is_dr[b_len] = false;
                        b_gen[b_len] = state_gen;
                        for ch in 0..K {
                            b_gl[b_len * K + ch] = ls[ch].sum_grad + miss_bins[ch].sum_grad;
                            b_hl[b_len * K + ch] = ls[ch].sum_hess + miss_bins[ch].sum_hess;
                        }
                        b_len += 1;
                        if b_len == PACK {
                            flush(
                                PACK,
                                state_gen,
                                &b_t,
                                &b_is_dr,
                                &b_gen,
                                &b_gl,
                                &b_hl,
                                bin_gains_dl,
                                bin_split_any_dl,
                                bin_gains_dr,
                                bin_split_any_dr,
                                &mut prev_dg_dl,
                                &mut prev_vm_dl,
                                &mut have_cached_dl,
                                &mut prev_dg_dr,
                                &mut prev_vm_dr,
                                &mut have_cached_dr,
                            );
                            b_len = 0;
                        }
                    }
                }

                if dr_ok {
                    if cnt == 0 && have_cached_dr {
                        if prev_vm_dr != 0 {
                            bin_split_any_dr[t] = 1;
                            let mut acc = bin_gains_dr[t];
                            if prev_vm_dr == slot_mask {
                                for &v in &prev_dg_dr {
                                    acc += v;
                                }
                            } else {
                                for (ch, &v) in prev_dg_dr.iter().enumerate() {
                                    if ((prev_vm_dr >> ch) & 1) != 0 {
                                        acc += v;
                                    }
                                }
                            }
                            bin_gains_dr[t] = acc;
                        }
                    } else {
                        b_t[b_len] = t;
                        b_is_dr[b_len] = true;
                        b_gen[b_len] = state_gen;
                        for ch in 0..K {
                            b_gl[b_len * K + ch] = ls[ch].sum_grad;
                            b_hl[b_len * K + ch] = ls[ch].sum_hess;
                        }
                        b_len += 1;
                        if b_len == PACK {
                            flush(
                                PACK,
                                state_gen,
                                &b_t,
                                &b_is_dr,
                                &b_gen,
                                &b_gl,
                                &b_hl,
                                bin_gains_dl,
                                bin_split_any_dl,
                                bin_gains_dr,
                                bin_split_any_dr,
                                &mut prev_dg_dl,
                                &mut prev_vm_dl,
                                &mut have_cached_dl,
                                &mut prev_dg_dr,
                                &mut prev_vm_dr,
                                &mut have_cached_dr,
                            );
                            b_len = 0;
                        }
                    }
                }
            }
        }

        if b_len > 0 {
            flush(
                b_len,
                state_gen,
                &b_t,
                &b_is_dr,
                &b_gen,
                &b_gl,
                &b_hl,
                bin_gains_dl,
                bin_split_any_dl,
                bin_gains_dr,
                bin_split_any_dr,
                &mut prev_dg_dl,
                &mut prev_vm_dl,
                &mut have_cached_dl,
                &mut prev_dg_dr,
                &mut prev_vm_dr,
                &mut have_cached_dr,
            );
        }

        // Boundary `{all finite} vs {NaN}` cut at `last_fin = k_fin - 1`, `default_left = false`.
        if !exhausted_right {
            let cnt = c_cnt[last_fin];
            if cnt > 0 {
                fin_nl = fin_nl.saturating_add(cnt);
                let bo = last_fin * K;
                for ch in 0..K {
                    ls[ch].add_assign(c_bin[bo + ch]);
                }
            }
            if fin_nl >= eff_min_samples
                && cell_count
                    .checked_sub(fin_nl)
                    .is_some_and(|nr| nr >= eff_min_samples)
            {
                if K == 1 {
                    if let Some(dg_val) = super::eval_channel_unconstrained_delta(
                        ls[0],
                        miss_bins[0],
                        parent_gains[0],
                        min_child_weight,
                        reg_lambda,
                    ) {
                        bin_split_any_dr[last_fin] = 1;
                        bin_gains_dr[last_fin] += dg_val;
                    }
                } else {
                    let mut gl_a = [0.0_f64; 4];
                    let mut hl_a = [0.0_f64; 4];
                    let mut gr_a = [0.0_f64; 4];
                    let mut hr_a = [0.0_f64; 4];
                    let mut pg_a = [0.0_f64; 4];
                    for ch in 0..K {
                        gl_a[ch] = ls[ch].sum_grad;
                        hl_a[ch] = ls[ch].sum_hess;
                        gr_a[ch] = miss_bins[ch].sum_grad;
                        hr_a[ch] = miss_bins[ch].sum_hess;
                        pg_a[ch] = parent_gains[ch];
                    }
                    let active4 = (1i32 << K) - 1;
                    let (vm4, dg4) = eval_4_lanes_gain_256(
                        load_f64x4(&gl_a),
                        load_f64x4(&hl_a),
                        load_f64x4(&gr_a),
                        load_f64x4(&hr_a),
                        load_f64x4(&pg_a),
                        active4,
                        min_child_weight,
                        reg_lambda,
                    );
                    if vm4 != 0 {
                        bin_split_any_dr[last_fin] = 1;
                        let mut acc = bin_gains_dr[last_fin];
                        for (ch, &v) in dg4.iter().enumerate().take(K) {
                            if ((vm4 >> ch) & 1) != 0 {
                                acc += v;
                            }
                        }
                        bin_gains_dr[last_fin] = acc;
                    }
                }
            }
        }
    }

    #[allow(clippy::too_many_arguments)]
    #[target_feature(enable = "avx512f,avx512vl,avx512dq")]
    pub(super) fn accumulate_oblivious_cell_gains_with_missing(
        c_bin: &[HistBin],
        c_cnt: &[u32],
        level_bin_cnt: &[u32],
        k_fin: usize,
        k_outputs: usize,
        cell_count: u32,
        parent_sums: &[HistBin],
        parent_gains: &[f64],
        min_child_samples: u32,
        min_child_weight: f64,
        reg_lambda: f64,
        bin_gains_dl: &mut [f64],
        bin_split_any_dl: &mut [u8],
        bin_gains_dr: &mut [f64],
        bin_split_any_dr: &mut [u8],
    ) {
        let eff_min_samples = min_child_samples.max(1);
        if k_fin == 0 || cell_count < eff_min_samples.saturating_mul(2) {
            return;
        }
        let mb = k_fin;
        let c_miss_cnt = c_cnt[mb];
        let Some(c_fin_cnt) = cell_count.checked_sub(c_miss_cnt) else {
            return;
        };
        if c_fin_cnt < eff_min_samples {
            return;
        }

        match k_outputs {
            1 => {
                accumulate_oblivious_cell_packed_with_missing::<1, 8>(
                    c_bin,
                    c_cnt,
                    level_bin_cnt,
                    k_fin,
                    cell_count,
                    c_miss_cnt,
                    parent_sums,
                    parent_gains,
                    eff_min_samples,
                    min_child_weight,
                    reg_lambda,
                    bin_gains_dl,
                    bin_split_any_dl,
                    bin_gains_dr,
                    bin_split_any_dr,
                );
                return;
            }
            2 => {
                accumulate_oblivious_cell_packed_with_missing::<2, 4>(
                    c_bin,
                    c_cnt,
                    level_bin_cnt,
                    k_fin,
                    cell_count,
                    c_miss_cnt,
                    parent_sums,
                    parent_gains,
                    eff_min_samples,
                    min_child_weight,
                    reg_lambda,
                    bin_gains_dl,
                    bin_split_any_dl,
                    bin_gains_dr,
                    bin_split_any_dr,
                );
                return;
            }
            3 => {
                accumulate_oblivious_cell_packed_with_missing::<3, 2>(
                    c_bin,
                    c_cnt,
                    level_bin_cnt,
                    k_fin,
                    cell_count,
                    c_miss_cnt,
                    parent_sums,
                    parent_gains,
                    eff_min_samples,
                    min_child_weight,
                    reg_lambda,
                    bin_gains_dl,
                    bin_split_any_dl,
                    bin_gains_dr,
                    bin_split_any_dr,
                );
                return;
            }
            4 => {
                accumulate_oblivious_cell_packed_with_missing::<4, 2>(
                    c_bin,
                    c_cnt,
                    level_bin_cnt,
                    k_fin,
                    cell_count,
                    c_miss_cnt,
                    parent_sums,
                    parent_gains,
                    eff_min_samples,
                    min_child_weight,
                    reg_lambda,
                    bin_gains_dl,
                    bin_split_any_dl,
                    bin_gains_dr,
                    bin_split_any_dr,
                );
                return;
            }
            7 => {
                accumulate_oblivious_cell_k7_with_missing(
                    c_bin,
                    c_cnt,
                    level_bin_cnt,
                    k_fin,
                    cell_count,
                    c_miss_cnt,
                    parent_sums,
                    parent_gains,
                    eff_min_samples,
                    min_child_weight,
                    reg_lambda,
                    bin_gains_dl,
                    bin_split_any_dl,
                    bin_gains_dr,
                    bin_split_any_dr,
                );
                return;
            }
            _ => {}
        }

        // General AVX-512 cell-outer loop: 8-channel ZMM tiles for `n >= 5`, delegating `n <= 4`
        // tails (e.g. `16..20` of `K = 20`) to 256-bit YMM for 100% divider lane utilization.
        let n_cuts = k_fin - 1;
        let last_fin = k_fin - 1;
        let miss_base = mb * k_outputs;
        let mut k_base = 0usize;
        while k_base < k_outputs {
            let n = (k_outputs - k_base).min(8);
            if n <= 4 {
                super::simd_avx2::accumulate_oblivious_cell_tile4_with_missing(
                    c_bin,
                    c_cnt,
                    level_bin_cnt,
                    k_fin,
                    k_outputs,
                    k_base,
                    n,
                    cell_count,
                    c_miss_cnt,
                    parent_sums,
                    parent_gains,
                    eff_min_samples,
                    min_child_weight,
                    reg_lambda,
                    bin_gains_dl,
                    bin_split_any_dl,
                    bin_gains_dr,
                    bin_split_any_dr,
                );
                k_base += n;
                continue;
            }

            let active = ((1u16 << n) - 1) as __mmask8;
            let (pg, ph) = load_hist_soa8(parent_sums, k_base, n);
            let p_gain = load_f64_partial8(parent_gains, k_base, n);
            let (mg, mh) = load_hist_soa8(c_bin, miss_base + k_base, n);
            let mut gl = _mm512_setzero_pd();
            let mut hl = _mm512_setzero_pd();
            let mut fin_nl = 0u32;
            let mut exhausted_right = false;

            if c_miss_cnt == 0 {
                let mut prev_dg = [0.0_f64; 8];
                let mut prev_vm: __mmask8 = 0;
                let mut have_cached = false;

                for t in 0..n_cuts {
                    let cnt = c_cnt[t];
                    if cnt > 0 {
                        fin_nl = fin_nl.saturating_add(cnt);
                        let (bg, bh) = load_hist_soa8(c_bin, t * k_outputs + k_base, n);
                        gl = _mm512_add_pd(gl, bg);
                        hl = _mm512_add_pd(hl, bh);
                        have_cached = false;
                        if fin_nl < eff_min_samples {
                            continue;
                        }
                        let Some(nr) = cell_count.checked_sub(fin_nl) else {
                            exhausted_right = true;
                            break;
                        };
                        if nr < eff_min_samples {
                            exhausted_right = true;
                            break;
                        }
                    } else {
                        if level_bin_cnt[t] == 0 || fin_nl < eff_min_samples {
                            continue;
                        }
                        if have_cached {
                            if prev_vm != 0 {
                                bin_split_any_dl[t] = 1;
                                bin_split_any_dr[t] = 1;
                                let (acc_dl, _) =
                                    sum_masked_8(bin_gains_dl[t], prev_vm, active, &prev_dg, n);
                                let (acc_dr, _) =
                                    sum_masked_8(bin_gains_dr[t], prev_vm, active, &prev_dg, n);
                                bin_gains_dl[t] = acc_dl;
                                bin_gains_dr[t] = acc_dr;
                            }
                            continue;
                        }
                    }

                    let (vm, dg) = eval_8_channels_guarded(
                        gl,
                        hl,
                        pg,
                        ph,
                        p_gain,
                        active,
                        n,
                        c_bin,
                        c_cnt,
                        k_outputs,
                        k_base,
                        t + 1,
                        k_fin,
                        None,
                        min_child_weight,
                        reg_lambda,
                    );
                    prev_dg = dg;
                    prev_vm = vm;
                    have_cached = true;
                    if vm != 0 {
                        bin_split_any_dl[t] = 1;
                        bin_split_any_dr[t] = 1;
                        let (acc_dl, _) = sum_masked_8(bin_gains_dl[t], vm, active, &dg, n);
                        let (acc_dr, _) = sum_masked_8(bin_gains_dr[t], vm, active, &dg, n);
                        bin_gains_dl[t] = acc_dl;
                        bin_gains_dr[t] = acc_dr;
                    }
                }
            } else {
                let mut prev_dg_dl = [0.0_f64; 8];
                let mut prev_vm_dl: __mmask8 = 0;
                let mut have_cached_dl = false;
                let mut prev_dg_dr = [0.0_f64; 8];
                let mut prev_vm_dr: __mmask8 = 0;
                let mut have_cached_dr = false;

                for t in 0..n_cuts {
                    let cnt = c_cnt[t];
                    if cnt > 0 {
                        fin_nl = fin_nl.saturating_add(cnt);
                        let (bg, bh) = load_hist_soa8(c_bin, t * k_outputs + k_base, n);
                        gl = _mm512_add_pd(gl, bg);
                        hl = _mm512_add_pd(hl, bh);
                        have_cached_dl = false;
                        have_cached_dr = false;
                    } else if level_bin_cnt[t] == 0 {
                        continue;
                    }

                    let Some(nr_dr) = cell_count.checked_sub(fin_nl) else {
                        exhausted_right = true;
                        break;
                    };
                    if nr_dr < eff_min_samples {
                        exhausted_right = true;
                        break;
                    }

                    let nl_dl = fin_nl.saturating_add(c_miss_cnt);
                    if nl_dl >= eff_min_samples
                        && cell_count
                            .checked_sub(nl_dl)
                            .is_some_and(|nr_dl| nr_dl >= eff_min_samples)
                    {
                        if have_cached_dl {
                            if prev_vm_dl != 0 {
                                bin_split_any_dl[t] = 1;
                                let (acc, _) = sum_masked_8(
                                    bin_gains_dl[t],
                                    prev_vm_dl,
                                    active,
                                    &prev_dg_dl,
                                    n,
                                );
                                bin_gains_dl[t] = acc;
                            }
                        } else {
                            let (vm, dg) = eval_8_channels_guarded(
                                _mm512_add_pd(gl, mg),
                                _mm512_add_pd(hl, mh),
                                pg,
                                ph,
                                p_gain,
                                active,
                                n,
                                c_bin,
                                c_cnt,
                                k_outputs,
                                k_base,
                                t + 1,
                                k_fin,
                                None,
                                min_child_weight,
                                reg_lambda,
                            );
                            prev_dg_dl = dg;
                            prev_vm_dl = vm;
                            have_cached_dl = true;
                            if vm != 0 {
                                bin_split_any_dl[t] = 1;
                                let (acc, _) = sum_masked_8(bin_gains_dl[t], vm, active, &dg, n);
                                bin_gains_dl[t] = acc;
                            }
                        }
                    }

                    if fin_nl >= eff_min_samples {
                        if have_cached_dr {
                            if prev_vm_dr != 0 {
                                bin_split_any_dr[t] = 1;
                                let (acc, _) = sum_masked_8(
                                    bin_gains_dr[t],
                                    prev_vm_dr,
                                    active,
                                    &prev_dg_dr,
                                    n,
                                );
                                bin_gains_dr[t] = acc;
                            }
                        } else {
                            let (vm, dg) = eval_8_channels_guarded(
                                gl,
                                hl,
                                pg,
                                ph,
                                p_gain,
                                active,
                                n,
                                c_bin,
                                c_cnt,
                                k_outputs,
                                k_base,
                                t + 1,
                                k_fin,
                                Some(miss_base),
                                min_child_weight,
                                reg_lambda,
                            );
                            prev_dg_dr = dg;
                            prev_vm_dr = vm;
                            have_cached_dr = true;
                            if vm != 0 {
                                bin_split_any_dr[t] = 1;
                                let (acc, _) = sum_masked_8(bin_gains_dr[t], vm, active, &dg, n);
                                bin_gains_dr[t] = acc;
                            }
                        }
                    }
                }
            }

            if !exhausted_right {
                let cnt = c_cnt[last_fin];
                if cnt > 0 {
                    fin_nl = fin_nl.saturating_add(cnt);
                    let (bg, bh) = load_hist_soa8(c_bin, last_fin * k_outputs + k_base, n);
                    gl = _mm512_add_pd(gl, bg);
                    hl = _mm512_add_pd(hl, bh);
                }
                if fin_nl >= eff_min_samples
                    && cell_count
                        .checked_sub(fin_nl)
                        .is_some_and(|nr| nr >= eff_min_samples)
                {
                    let (vm, dg) = eval_8_lanes_gain(
                        gl,
                        hl,
                        mg,
                        mh,
                        p_gain,
                        active,
                        min_child_weight,
                        reg_lambda,
                    );
                    if vm != 0 {
                        bin_split_any_dr[last_fin] = 1;
                        let (acc, _) = sum_masked_8(bin_gains_dr[last_fin], vm, active, &dg, n);
                        bin_gains_dr[last_fin] = acc;
                    }
                }
            }

            k_base += n;
        }
    }
}

// ============================================================================
// Public Safe Zero-Allocation L0 APIs
// ============================================================================

/// Transposes class-major `class_major[k * n_rows + row]` into row-interleaved
/// `out_row_gh[row * k_outputs + k]`.
pub fn pack_vector_grads_interleaved<G: GradSample>(
    class_major: &[G],
    n_rows: usize,
    k_outputs: usize,
    out_row_gh: &mut [G],
    backend: KernelBackend,
) -> Result<()> {
    const CTX: &str = "pack_vector_grads_interleaved";
    let resolved = backend.resolve()?;
    validate_k_outputs(k_outputs)?;
    let expected = checked_mul_len(CTX, n_rows, k_outputs)?;
    if class_major.len() != expected {
        return Err(ArborError::ShapeMismatch {
            context: CTX,
            expected,
            actual: class_major.len(),
        });
    }
    if out_row_gh.len() != expected {
        return Err(ArborError::ShapeMismatch {
            context: CTX,
            expected,
            actual: out_row_gh.len(),
        });
    }
    if n_rows == 0 {
        return Ok(());
    }

    #[cfg(target_arch = "x86_64")]
    if matches!(resolved, KernelBackend::Avx2 | KernelBackend::Avx512)
        && let (Some(src), Some(dst)) = (
            as_grad_hess_slice(class_major),
            as_grad_hess_slice_mut(out_row_gh),
        )
    {
        match resolved {
            KernelBackend::Avx512 => {
                #[allow(unsafe_code)]
                // SAFETY: Runtime support for avx512f+avx512vl+avx512dq on x86_64 was verified
                // by `KernelBackend::resolve` immediately prior to this call.
                unsafe {
                    simd_avx512::pack_f32(src, n_rows, k_outputs, dst);
                }
            }
            KernelBackend::Avx2 => {
                #[allow(unsafe_code)]
                // SAFETY: Runtime support for avx2 on x86_64 was verified by
                // `KernelBackend::resolve` immediately prior to this call.
                unsafe {
                    simd_avx2::pack_f32(src, n_rows, k_outputs, dst);
                }
            }
            _ => unreachable!(),
        }
        return Ok(());
    }

    let _ = resolved;
    pack_vector_grads_interleaved_scalar(class_major, n_rows, k_outputs, out_row_gh);
    Ok(())
}

/// Gathers `row_gh[indices[pos] * k_outputs .. + k_outputs]` into
/// `out_ordered[pos * k_outputs .. + k_outputs]`.
pub fn gather_vector_grads_indexed<G: GradSample>(
    row_gh: &[G],
    indices: &[u32],
    k_outputs: usize,
    out_ordered: &mut [G],
    backend: KernelBackend,
) -> Result<()> {
    const CTX: &str = "gather_vector_grads_indexed";
    let resolved = backend.resolve()?;
    validate_k_outputs(k_outputs)?;
    if !row_gh.len().is_multiple_of(k_outputs) {
        return Err(ArborError::InvalidData {
            context: CTX,
            reason: format!(
                "row_gh length ({}) is not a multiple of k_outputs ({k_outputs})",
                row_gh.len()
            ),
        });
    }
    let num_rows = row_gh.len() / k_outputs;
    let expected_out = checked_mul_len(CTX, indices.len(), k_outputs)?;
    if out_ordered.len() < expected_out {
        return Err(ArborError::ShapeMismatch {
            context: CTX,
            expected: expected_out,
            actual: out_ordered.len(),
        });
    }
    for &r_u32 in indices {
        if (r_u32 as usize) >= num_rows {
            return Err(oob_row_error(CTX, r_u32, num_rows));
        }
    }
    if indices.is_empty() {
        return Ok(());
    }
    let out_exact = &mut out_ordered[..expected_out];

    #[cfg(target_arch = "x86_64")]
    if matches!(resolved, KernelBackend::Avx2 | KernelBackend::Avx512) {
        if let (Some(src), Some(dst)) = (
            as_grad_hess_slice(row_gh),
            as_grad_hess_slice_mut(out_exact),
        ) {
            match resolved {
                KernelBackend::Avx512 => {
                    #[allow(unsafe_code)]
                    // SAFETY: Runtime support for avx512f+avx512vl+avx512dq on x86_64 was verified
                    // by `KernelBackend::resolve` immediately prior to this call.
                    unsafe {
                        simd_avx512::gather_f32(src, indices, k_outputs, dst);
                    }
                }
                KernelBackend::Avx2 => {
                    #[allow(unsafe_code)]
                    // SAFETY: Runtime support for avx2 on x86_64 was verified by
                    // `KernelBackend::resolve` immediately prior to this call.
                    unsafe {
                        simd_avx2::gather_f32(src, indices, k_outputs, dst);
                    }
                }
                _ => unreachable!(),
            }
            return Ok(());
        }
        if let (Some(src), Some(dst)) = (
            as_grad_hess_f64_slice(row_gh),
            as_grad_hess_f64_slice_mut(out_exact),
        ) {
            match resolved {
                KernelBackend::Avx512 => {
                    #[allow(unsafe_code)]
                    // SAFETY: Runtime support for avx512f+avx512vl+avx512dq on x86_64 was verified
                    // by `KernelBackend::resolve` immediately prior to this call.
                    unsafe {
                        simd_avx512::gather_f64(src, indices, k_outputs, dst);
                    }
                }
                KernelBackend::Avx2 => {
                    #[allow(unsafe_code)]
                    // SAFETY: Runtime support for avx2 on x86_64 was verified by
                    // `KernelBackend::resolve` immediately prior to this call.
                    unsafe {
                        simd_avx2::gather_f64(src, indices, k_outputs, dst);
                    }
                }
                _ => unreachable!(),
            }
            return Ok(());
        }
    }

    let _ = resolved;
    gather_vector_grads_indexed_scalar(row_gh, indices, k_outputs, out_exact);
    Ok(())
}

/// Fixed-block (`block_size.max(32)`) deterministic `K`-channel `(sum_grad, sum_hess)` over
/// contiguous `ordered_gh[0..len * K]`.
pub fn sum_vector_grads_contiguous<G: GradSample>(
    ordered_gh: &[G],
    len: usize,
    k_outputs: usize,
    block_size: usize,
    out_sums: &mut [HistBin],
    backend: KernelBackend,
) -> Result<()> {
    const CTX: &str = "sum_vector_grads_contiguous";
    let resolved = backend.resolve()?;
    validate_k_outputs(k_outputs)?;
    let expected = checked_mul_len(CTX, len, k_outputs)?;
    if ordered_gh.len() < expected {
        return Err(ArborError::ShapeMismatch {
            context: CTX,
            expected,
            actual: ordered_gh.len(),
        });
    }
    if out_sums.len() < k_outputs {
        return Err(ArborError::ShapeMismatch {
            context: CTX,
            expected: k_outputs,
            actual: out_sums.len(),
        });
    }

    #[cfg(target_arch = "x86_64")]
    if matches!(resolved, KernelBackend::Avx2 | KernelBackend::Avx512) {
        if let Some(src) = as_grad_hess_slice(&ordered_gh[..expected]) {
            match resolved {
                KernelBackend::Avx512 => {
                    #[allow(unsafe_code)]
                    // SAFETY: Runtime support for avx512f+avx512vl+avx512dq on x86_64 was verified
                    // by `KernelBackend::resolve` immediately prior to this call.
                    unsafe {
                        simd_avx512::sum_contiguous_f32(src, len, k_outputs, block_size, out_sums);
                    }
                }
                KernelBackend::Avx2 => {
                    #[allow(unsafe_code)]
                    // SAFETY: Runtime support for avx2 on x86_64 was verified by
                    // `KernelBackend::resolve` immediately prior to this call.
                    unsafe {
                        simd_avx2::sum_contiguous_f32(src, len, k_outputs, block_size, out_sums);
                    }
                }
                _ => unreachable!(),
            }
            return Ok(());
        }
        if let Some(src) = as_grad_hess_f64_slice(&ordered_gh[..expected]) {
            match resolved {
                KernelBackend::Avx512 => {
                    #[allow(unsafe_code)]
                    // SAFETY: Runtime support for avx512f+avx512vl+avx512dq on x86_64 was verified
                    // by `KernelBackend::resolve` immediately prior to this call.
                    unsafe {
                        simd_avx512::sum_contiguous_f64(src, len, k_outputs, block_size, out_sums);
                    }
                }
                KernelBackend::Avx2 => {
                    #[allow(unsafe_code)]
                    // SAFETY: Runtime support for avx2 on x86_64 was verified by
                    // `KernelBackend::resolve` immediately prior to this call.
                    unsafe {
                        simd_avx2::sum_contiguous_f64(src, len, k_outputs, block_size, out_sums);
                    }
                }
                _ => unreachable!(),
            }
            return Ok(());
        }
    }

    let _ = resolved;
    sum_vector_grads_contiguous_scalar(
        &ordered_gh[..expected],
        len,
        k_outputs,
        block_size,
        out_sums,
    );
    Ok(())
}

/// Fixed-block (`block_size.max(32)`) deterministic `K`-channel `(sum_grad, sum_hess)` over
/// `indices` into `row_gh`.
pub fn sum_vector_grads_indexed<G: GradSample>(
    row_gh: &[G],
    indices: &[u32],
    k_outputs: usize,
    block_size: usize,
    out_sums: &mut [HistBin],
    backend: KernelBackend,
) -> Result<()> {
    const CTX: &str = "sum_vector_grads_indexed";
    let resolved = backend.resolve()?;
    validate_k_outputs(k_outputs)?;
    if !row_gh.len().is_multiple_of(k_outputs) {
        return Err(ArborError::InvalidData {
            context: CTX,
            reason: format!(
                "row_gh length ({}) is not a multiple of k_outputs ({k_outputs})",
                row_gh.len()
            ),
        });
    }
    if out_sums.len() < k_outputs {
        return Err(ArborError::ShapeMismatch {
            context: CTX,
            expected: k_outputs,
            actual: out_sums.len(),
        });
    }
    let num_rows = row_gh.len() / k_outputs;
    for &r_u32 in indices {
        if (r_u32 as usize) >= num_rows {
            return Err(oob_row_error(CTX, r_u32, num_rows));
        }
    }

    #[cfg(target_arch = "x86_64")]
    if matches!(resolved, KernelBackend::Avx2 | KernelBackend::Avx512) {
        if let Some(src) = as_grad_hess_slice(row_gh) {
            match resolved {
                KernelBackend::Avx512 => {
                    #[allow(unsafe_code)]
                    // SAFETY: Runtime support for avx512f+avx512vl+avx512dq on x86_64 was verified
                    // by `KernelBackend::resolve` immediately prior to this call.
                    unsafe {
                        simd_avx512::sum_indexed_f32(src, indices, k_outputs, block_size, out_sums);
                    }
                }
                KernelBackend::Avx2 => {
                    #[allow(unsafe_code)]
                    // SAFETY: Runtime support for avx2 on x86_64 was verified by
                    // `KernelBackend::resolve` immediately prior to this call.
                    unsafe {
                        simd_avx2::sum_indexed_f32(src, indices, k_outputs, block_size, out_sums);
                    }
                }
                _ => unreachable!(),
            }
            return Ok(());
        }
        if let Some(src) = as_grad_hess_f64_slice(row_gh) {
            match resolved {
                KernelBackend::Avx512 => {
                    #[allow(unsafe_code)]
                    // SAFETY: Runtime support for avx512f+avx512vl+avx512dq on x86_64 was verified
                    // by `KernelBackend::resolve` immediately prior to this call.
                    unsafe {
                        simd_avx512::sum_indexed_f64(src, indices, k_outputs, block_size, out_sums);
                    }
                }
                KernelBackend::Avx2 => {
                    #[allow(unsafe_code)]
                    // SAFETY: Runtime support for avx2 on x86_64 was verified by
                    // `KernelBackend::resolve` immediately prior to this call.
                    unsafe {
                        simd_avx2::sum_indexed_f64(src, indices, k_outputs, block_size, out_sums);
                    }
                }
                _ => unreachable!(),
            }
            return Ok(());
        }
    }

    let _ = resolved;
    sum_vector_grads_indexed_scalar(row_gh, indices, k_outputs, block_size, out_sums);
    Ok(())
}

/// Reconstructs `most_freq_bin` (`mfb`) across `nb` bins and `k_outputs` channels from
/// `cell_sums[0..k_outputs]` and `cell_count`, returning [`SubtractionStatus::NeedsRecompute`]
/// on count underflow or `2^20` cancellation on ANY channel `k`.
#[allow(clippy::too_many_arguments)]
pub fn reconstruct_vector_most_freq_bin(
    hist: &mut [HistBin],
    counts: &mut [u32],
    nb: usize,
    mfb: usize,
    k_outputs: usize,
    cell_sums: &[HistBin],
    cell_count: u32,
    backend: KernelBackend,
) -> Result<SubtractionStatus> {
    const CTX: &str = "reconstruct_vector_most_freq_bin";
    let resolved = backend.resolve()?;
    validate_k_outputs(k_outputs)?;
    if nb == 0 || mfb >= nb {
        return Err(ArborError::InvalidData {
            context: CTX,
            reason: format!("most_freq_bin ({mfb}) out of bounds for nb={nb}"),
        });
    }
    let expected_bins = checked_mul_len(CTX, nb, k_outputs)?;
    if hist.len() < expected_bins {
        return Err(ArborError::ShapeMismatch {
            context: CTX,
            expected: expected_bins,
            actual: hist.len(),
        });
    }
    if counts.len() < nb {
        return Err(ArborError::ShapeMismatch {
            context: CTX,
            expected: nb,
            actual: counts.len(),
        });
    }
    if cell_sums.len() < k_outputs {
        return Err(ArborError::ShapeMismatch {
            context: CTX,
            expected: k_outputs,
            actual: cell_sums.len(),
        });
    }

    #[cfg(target_arch = "x86_64")]
    match resolved {
        KernelBackend::Avx512 => {
            #[allow(unsafe_code)]
            // SAFETY: Runtime support for avx512f+avx512vl+avx512dq on x86_64 was verified
            // by `KernelBackend::resolve` immediately prior to this call.
            return Ok(unsafe {
                simd_avx512::reconstruct_mfb(
                    hist, counts, nb, mfb, k_outputs, cell_sums, cell_count,
                )
            });
        }
        KernelBackend::Avx2 => {
            #[allow(unsafe_code)]
            // SAFETY: Runtime support for avx2 on x86_64 was verified by
            // `KernelBackend::resolve` immediately prior to this call.
            return Ok(unsafe {
                simd_avx2::reconstruct_mfb(hist, counts, nb, mfb, k_outputs, cell_sums, cell_count)
            });
        }
        _ => {}
    }

    let _ = resolved;
    Ok(reconstruct_vector_most_freq_bin_scalar(
        hist, counts, nb, mfb, k_outputs, cell_sums, cell_count,
    ))
}

/// Builds a complete single-feature `K`-output histogram (`Trivial`, `DenseU4`, `DenseU8`,
/// `DenseU16`, `SparseU8`, `SparseU16`) over contiguous rows `row_range`
/// (`ordered_gh.len() >= row_range.len() * k_outputs`), including `2^20`-guarded sparse MFB
/// reconstruction with automatic direct-scan fallback on `NeedsRecompute`.
///
/// If `reconstruct_sparse_mfb == false`, skips sparse MFB reconstruction (for raw multi-stripe
/// accumulation prior to merge).
#[allow(clippy::too_many_arguments)]
pub fn build_vector_column_histogram_contiguous<G: GradSample>(
    col: &FeatureColumn,
    meta: &FeatureColumnMeta,
    row_range: Range<usize>,
    ordered_gh: &[G],
    k_outputs: usize,
    cell_sums: &[HistBin],
    reconstruct_sparse_mfb: bool,
    out_hist: &mut [HistBin],
    out_counts: &mut [u32],
    backend: KernelBackend,
) -> Result<()> {
    const CTX: &str = "build_vector_column_histogram_contiguous";
    let resolved = backend.resolve()?;
    validate_k_outputs(k_outputs)?;
    meta.validate()?;
    let nb = usize::from(meta.num_bins);
    let num_rows = col.num_rows();
    if row_range.start > row_range.end || row_range.end > num_rows {
        return Err(ArborError::InvalidData {
            context: CTX,
            reason: format!(
                "row_range {}..{} out of bounds for num_rows={num_rows}",
                row_range.start, row_range.end
            ),
        });
    }
    if let FeatureColumn::DenseU4 { packed_bins, .. } = col {
        validate_u4_column(CTX, packed_bins, num_rows, nb)?;
    }
    let expected_gh = checked_mul_len(CTX, row_range.len(), k_outputs)?;
    if ordered_gh.len() < expected_gh {
        return Err(ArborError::ShapeMismatch {
            context: CTX,
            expected: expected_gh,
            actual: ordered_gh.len(),
        });
    }
    let expected_bins = checked_mul_len(CTX, nb, k_outputs)?;
    if out_hist.len() < expected_bins {
        return Err(ArborError::ShapeMismatch {
            context: CTX,
            expected: expected_bins,
            actual: out_hist.len(),
        });
    }
    if out_counts.len() < nb {
        return Err(ArborError::ShapeMismatch {
            context: CTX,
            expected: nb,
            actual: out_counts.len(),
        });
    }
    if reconstruct_sparse_mfb && cell_sums.len() < k_outputs {
        return Err(ArborError::ShapeMismatch {
            context: CTX,
            expected: k_outputs,
            actual: cell_sums.len(),
        });
    }

    #[cfg(target_arch = "x86_64")]
    if matches!(resolved, KernelBackend::Avx2 | KernelBackend::Avx512) {
        if let Some(gh) = as_grad_hess_slice(&ordered_gh[..expected_gh]) {
            return match resolved {
                KernelBackend::Avx512 => {
                    #[allow(unsafe_code)]
                    // SAFETY: Runtime support for avx512f+avx512vl+avx512dq on x86_64 was verified
                    // by `KernelBackend::resolve` immediately prior to this call.
                    unsafe {
                        simd_avx512::build_col_contig_f32(
                            col,
                            meta,
                            row_range,
                            gh,
                            k_outputs,
                            cell_sums,
                            reconstruct_sparse_mfb,
                            out_hist,
                            out_counts,
                        )
                    }
                }
                KernelBackend::Avx2 => {
                    #[allow(unsafe_code)]
                    // SAFETY: Runtime support for avx2 on x86_64 was verified by
                    // `KernelBackend::resolve` immediately prior to this call.
                    unsafe {
                        simd_avx2::build_col_contig_f32(
                            col,
                            meta,
                            row_range,
                            gh,
                            k_outputs,
                            cell_sums,
                            reconstruct_sparse_mfb,
                            out_hist,
                            out_counts,
                        )
                    }
                }
                _ => unreachable!(),
            };
        }
        if let Some(gh) = as_grad_hess_f64_slice(&ordered_gh[..expected_gh]) {
            return match resolved {
                KernelBackend::Avx512 => {
                    #[allow(unsafe_code)]
                    // SAFETY: Runtime support for avx512f+avx512vl+avx512dq on x86_64 was verified
                    // by `KernelBackend::resolve` immediately prior to this call.
                    unsafe {
                        simd_avx512::build_col_contig_f64(
                            col,
                            meta,
                            row_range,
                            gh,
                            k_outputs,
                            cell_sums,
                            reconstruct_sparse_mfb,
                            out_hist,
                            out_counts,
                        )
                    }
                }
                KernelBackend::Avx2 => {
                    #[allow(unsafe_code)]
                    // SAFETY: Runtime support for avx2 on x86_64 was verified by
                    // `KernelBackend::resolve` immediately prior to this call.
                    unsafe {
                        simd_avx2::build_col_contig_f64(
                            col,
                            meta,
                            row_range,
                            gh,
                            k_outputs,
                            cell_sums,
                            reconstruct_sparse_mfb,
                            out_hist,
                            out_counts,
                        )
                    }
                }
                _ => unreachable!(),
            };
        }
    }

    let _ = resolved;
    build_vector_column_histogram_contiguous_scalar(
        col,
        meta,
        row_range,
        &ordered_gh[..expected_gh],
        k_outputs,
        cell_sums,
        reconstruct_sparse_mfb,
        out_hist,
        out_counts,
    )
}

/// Indexed counterpart over `indices` (`indices_sorted` unlocks linear-merge sparse scan;
/// `ordered_gh.len() >= indices.len() * k_outputs`).
#[allow(clippy::too_many_arguments)]
pub fn build_vector_column_histogram_indexed<G: GradSample>(
    col: &FeatureColumn,
    meta: &FeatureColumnMeta,
    indices: &[u32],
    indices_sorted: bool,
    ordered_gh: &[G],
    k_outputs: usize,
    cell_sums: &[HistBin],
    reconstruct_sparse_mfb: bool,
    out_hist: &mut [HistBin],
    out_counts: &mut [u32],
    backend: KernelBackend,
) -> Result<()> {
    const CTX: &str = "build_vector_column_histogram_indexed";
    let resolved = backend.resolve()?;
    validate_k_outputs(k_outputs)?;
    meta.validate()?;
    let nb = usize::from(meta.num_bins);
    let num_rows = col.num_rows();
    if let FeatureColumn::DenseU4 { packed_bins, .. } = col {
        validate_u4_column(CTX, packed_bins, num_rows, nb)?;
    }
    let expected_gh = checked_mul_len(CTX, indices.len(), k_outputs)?;
    if ordered_gh.len() < expected_gh {
        return Err(ArborError::ShapeMismatch {
            context: CTX,
            expected: expected_gh,
            actual: ordered_gh.len(),
        });
    }
    let expected_bins = checked_mul_len(CTX, nb, k_outputs)?;
    if out_hist.len() < expected_bins {
        return Err(ArborError::ShapeMismatch {
            context: CTX,
            expected: expected_bins,
            actual: out_hist.len(),
        });
    }
    if out_counts.len() < nb {
        return Err(ArborError::ShapeMismatch {
            context: CTX,
            expected: nb,
            actual: out_counts.len(),
        });
    }
    if reconstruct_sparse_mfb && cell_sums.len() < k_outputs {
        return Err(ArborError::ShapeMismatch {
            context: CTX,
            expected: k_outputs,
            actual: cell_sums.len(),
        });
    }

    #[cfg(target_arch = "x86_64")]
    if matches!(resolved, KernelBackend::Avx2 | KernelBackend::Avx512) {
        if let Some(gh) = as_grad_hess_slice(&ordered_gh[..expected_gh]) {
            return match resolved {
                KernelBackend::Avx512 => {
                    #[allow(unsafe_code)]
                    // SAFETY: Runtime support for avx512f+avx512vl+avx512dq on x86_64 was verified
                    // by `KernelBackend::resolve` immediately prior to this call.
                    unsafe {
                        simd_avx512::build_col_indexed_f32(
                            col,
                            meta,
                            indices,
                            indices_sorted,
                            gh,
                            k_outputs,
                            cell_sums,
                            reconstruct_sparse_mfb,
                            out_hist,
                            out_counts,
                        )
                    }
                }
                KernelBackend::Avx2 => {
                    #[allow(unsafe_code)]
                    // SAFETY: Runtime support for avx2 on x86_64 was verified by
                    // `KernelBackend::resolve` immediately prior to this call.
                    unsafe {
                        simd_avx2::build_col_indexed_f32(
                            col,
                            meta,
                            indices,
                            indices_sorted,
                            gh,
                            k_outputs,
                            cell_sums,
                            reconstruct_sparse_mfb,
                            out_hist,
                            out_counts,
                        )
                    }
                }
                _ => unreachable!(),
            };
        }
        if let Some(gh) = as_grad_hess_f64_slice(&ordered_gh[..expected_gh]) {
            return match resolved {
                KernelBackend::Avx512 => {
                    #[allow(unsafe_code)]
                    // SAFETY: Runtime support for avx512f+avx512vl+avx512dq on x86_64 was verified
                    // by `KernelBackend::resolve` immediately prior to this call.
                    unsafe {
                        simd_avx512::build_col_indexed_f64(
                            col,
                            meta,
                            indices,
                            indices_sorted,
                            gh,
                            k_outputs,
                            cell_sums,
                            reconstruct_sparse_mfb,
                            out_hist,
                            out_counts,
                        )
                    }
                }
                KernelBackend::Avx2 => {
                    #[allow(unsafe_code)]
                    // SAFETY: Runtime support for avx2 on x86_64 was verified by
                    // `KernelBackend::resolve` immediately prior to this call.
                    unsafe {
                        simd_avx2::build_col_indexed_f64(
                            col,
                            meta,
                            indices,
                            indices_sorted,
                            gh,
                            k_outputs,
                            cell_sums,
                            reconstruct_sparse_mfb,
                            out_hist,
                            out_counts,
                        )
                    }
                }
                _ => unreachable!(),
            };
        }
    }

    let _ = resolved;
    build_vector_column_histogram_indexed_scalar(
        col,
        meta,
        indices,
        indices_sorted,
        &ordered_gh[..expected_gh],
        k_outputs,
        cell_sums,
        reconstruct_sparse_mfb,
        out_hist,
        out_counts,
    )
}

/// Raw EFB bundle LUT scatter-accumulation (`DenseU8`, `DenseU16`, `SparseU8`, `SparseU16`) into
/// zeroed `group_bins[0..slot_len * k_outputs]` and `group_counts[0..slot_len]`.
#[allow(clippy::too_many_arguments)]
pub fn accum_vector_bundle_raw_contiguous<G: GradSample>(
    col: &BundledColumn,
    row_range: Range<usize>,
    ordered_gh: &[G],
    k_outputs: usize,
    lut: &[u32],
    slot_len: usize,
    group_bins: &mut [HistBin],
    group_counts: &mut [u32],
    backend: KernelBackend,
) -> Result<()> {
    const CTX: &str = "accum_vector_bundle_raw_contiguous";
    let resolved = backend.resolve()?;
    validate_k_outputs(k_outputs)?;
    let num_rows = col.num_rows();
    if row_range.start > row_range.end || row_range.end > num_rows {
        return Err(ArborError::InvalidData {
            context: CTX,
            reason: format!(
                "row_range {}..{} out of bounds for num_rows={num_rows}",
                row_range.start, row_range.end
            ),
        });
    }
    let expected_gh = checked_mul_len(CTX, row_range.len(), k_outputs)?;
    if ordered_gh.len() < expected_gh {
        return Err(ArborError::ShapeMismatch {
            context: CTX,
            expected: expected_gh,
            actual: ordered_gh.len(),
        });
    }
    let expected_bins = checked_mul_len(CTX, slot_len, k_outputs)?;
    if group_bins.len() < expected_bins {
        return Err(ArborError::ShapeMismatch {
            context: CTX,
            expected: expected_bins,
            actual: group_bins.len(),
        });
    }
    if group_counts.len() < slot_len {
        return Err(ArborError::ShapeMismatch {
            context: CTX,
            expected: slot_len,
            actual: group_counts.len(),
        });
    }

    #[cfg(target_arch = "x86_64")]
    if matches!(resolved, KernelBackend::Avx2 | KernelBackend::Avx512)
        && let Some(gh) = as_grad_hess_slice(&ordered_gh[..expected_gh])
    {
        return match resolved {
            KernelBackend::Avx512 => {
                #[allow(unsafe_code)]
                // SAFETY: Runtime support for avx512f+avx512vl+avx512dq on x86_64 was verified
                // by `KernelBackend::resolve` immediately prior to this call.
                unsafe {
                    simd_avx512::accum_bundle_contig_f32(
                        col,
                        row_range,
                        gh,
                        k_outputs,
                        lut,
                        slot_len,
                        group_bins,
                        group_counts,
                    )
                }
            }
            KernelBackend::Avx2 => {
                #[allow(unsafe_code)]
                // SAFETY: Runtime support for avx2 on x86_64 was verified by
                // `KernelBackend::resolve` immediately prior to this call.
                unsafe {
                    simd_avx2::accum_bundle_contig_f32(
                        col,
                        row_range,
                        gh,
                        k_outputs,
                        lut,
                        slot_len,
                        group_bins,
                        group_counts,
                    )
                }
            }
            _ => unreachable!(),
        };
    }

    let _ = resolved;
    accum_vector_bundle_raw_contiguous_scalar(
        col,
        row_range,
        &ordered_gh[..expected_gh],
        k_outputs,
        lut,
        slot_len,
        group_bins,
        group_counts,
    )
}

/// Indexed raw EFB bundle LUT scatter-accumulation into zeroed
/// `group_bins[0..slot_len * k_outputs]` and `group_counts[0..slot_len]`.
#[allow(clippy::too_many_arguments)]
pub fn accum_vector_bundle_raw_indexed<G: GradSample>(
    col: &BundledColumn,
    indices: &[u32],
    indices_sorted: bool,
    ordered_gh: &[G],
    k_outputs: usize,
    lut: &[u32],
    slot_len: usize,
    group_bins: &mut [HistBin],
    group_counts: &mut [u32],
    backend: KernelBackend,
) -> Result<()> {
    const CTX: &str = "accum_vector_bundle_raw_indexed";
    let resolved = backend.resolve()?;
    validate_k_outputs(k_outputs)?;
    let expected_gh = checked_mul_len(CTX, indices.len(), k_outputs)?;
    if ordered_gh.len() < expected_gh {
        return Err(ArborError::ShapeMismatch {
            context: CTX,
            expected: expected_gh,
            actual: ordered_gh.len(),
        });
    }
    let expected_bins = checked_mul_len(CTX, slot_len, k_outputs)?;
    if group_bins.len() < expected_bins {
        return Err(ArborError::ShapeMismatch {
            context: CTX,
            expected: expected_bins,
            actual: group_bins.len(),
        });
    }
    if group_counts.len() < slot_len {
        return Err(ArborError::ShapeMismatch {
            context: CTX,
            expected: slot_len,
            actual: group_counts.len(),
        });
    }

    #[cfg(target_arch = "x86_64")]
    if matches!(resolved, KernelBackend::Avx2 | KernelBackend::Avx512)
        && let Some(gh) = as_grad_hess_slice(&ordered_gh[..expected_gh])
    {
        return match resolved {
            KernelBackend::Avx512 => {
                #[allow(unsafe_code)]
                // SAFETY: Runtime support for avx512f+avx512vl+avx512dq on x86_64 was verified
                // by `KernelBackend::resolve` immediately prior to this call.
                unsafe {
                    simd_avx512::accum_bundle_indexed_f32(
                        col,
                        indices,
                        indices_sorted,
                        gh,
                        k_outputs,
                        lut,
                        slot_len,
                        group_bins,
                        group_counts,
                    )
                }
            }
            KernelBackend::Avx2 => {
                #[allow(unsafe_code)]
                // SAFETY: Runtime support for avx2 on x86_64 was verified by
                // `KernelBackend::resolve` immediately prior to this call.
                unsafe {
                    simd_avx2::accum_bundle_indexed_f32(
                        col,
                        indices,
                        indices_sorted,
                        gh,
                        k_outputs,
                        lut,
                        slot_len,
                        group_bins,
                        group_counts,
                    )
                }
            }
            _ => unreachable!(),
        };
    }

    let _ = resolved;
    accum_vector_bundle_raw_indexed_scalar(
        col,
        indices,
        indices_sorted,
        &ordered_gh[..expected_gh],
        k_outputs,
        lut,
        slot_len,
        group_bins,
        group_counts,
    )
}

/// In-place `dst_bins[0..nb * k_outputs] += src_bins[..]` and checked
/// `dst_counts[0..nb] += src_counts[..]`.
pub fn merge_vector_histograms_in_place(
    dst_bins: &mut [HistBin],
    dst_counts: &mut [u32],
    src_bins: &[HistBin],
    src_counts: &[u32],
    nb: usize,
    k_outputs: usize,
    backend: KernelBackend,
) -> Result<()> {
    const CTX: &str = "merge_vector_histograms_in_place";
    let resolved = backend.resolve()?;
    validate_k_outputs(k_outputs)?;
    let expected_bins = checked_mul_len(CTX, nb, k_outputs)?;
    if dst_bins.len() < expected_bins {
        return Err(ArborError::ShapeMismatch {
            context: CTX,
            expected: expected_bins,
            actual: dst_bins.len(),
        });
    }
    if src_bins.len() < expected_bins {
        return Err(ArborError::ShapeMismatch {
            context: CTX,
            expected: expected_bins,
            actual: src_bins.len(),
        });
    }
    if dst_counts.len() < nb {
        return Err(ArborError::ShapeMismatch {
            context: CTX,
            expected: nb,
            actual: dst_counts.len(),
        });
    }
    if src_counts.len() < nb {
        return Err(ArborError::ShapeMismatch {
            context: CTX,
            expected: nb,
            actual: src_counts.len(),
        });
    }
    if nb == 0 {
        return Ok(());
    }
    if k_outputs == 1 {
        return merge_histograms(
            &mut dst_bins[..nb],
            &mut dst_counts[..nb],
            &src_bins[..nb],
            &src_counts[..nb],
            resolved,
        );
    }

    #[cfg(target_arch = "x86_64")]
    match resolved {
        KernelBackend::Avx512 => {
            #[allow(unsafe_code)]
            // SAFETY: Runtime support for avx512f+avx512vl+avx512dq on x86_64 was verified
            // by `KernelBackend::resolve` immediately prior to this call.
            return unsafe {
                simd_avx512::merge_in_place(
                    dst_bins, dst_counts, src_bins, src_counts, nb, k_outputs,
                )
            };
        }
        KernelBackend::Avx2 => {
            #[allow(unsafe_code)]
            // SAFETY: Runtime support for avx2 on x86_64 was verified by
            // `KernelBackend::resolve` immediately prior to this call.
            return unsafe {
                simd_avx2::merge_in_place(dst_bins, dst_counts, src_bins, src_counts, nb, k_outputs)
            };
        }
        _ => {}
    }

    let _ = resolved;
    merge_vector_histograms_in_place_scalar(
        dst_bins, dst_counts, src_bins, src_counts, nb, k_outputs,
    )
}

#[inline]
fn counts_ge_all(parent_counts: &[u32], built_counts: &[u32]) -> bool {
    let mut underflow = false;
    for (&p, &b) in parent_counts.iter().zip(built_counts.iter()) {
        underflow |= p < b;
    }
    !underflow
}

/// Out-of-place `2^20`-guarded multi-output histogram subtraction (`out = parent - built`).
#[allow(clippy::too_many_arguments)]
pub fn subtract_vector_histograms(
    parent_bins: &[HistBin],
    parent_counts: &[u32],
    built_bins: &[HistBin],
    built_counts: &[u32],
    nb: usize,
    k_outputs: usize,
    out_bins: &mut [HistBin],
    out_counts: &mut [u32],
    backend: KernelBackend,
) -> Result<SubtractionStatus> {
    const CTX: &str = "subtract_vector_histograms";
    let resolved = backend.resolve()?;
    validate_k_outputs(k_outputs)?;
    let expected_bins = checked_mul_len(CTX, nb, k_outputs)?;
    if parent_bins.len() < expected_bins {
        return Err(ArborError::ShapeMismatch {
            context: CTX,
            expected: expected_bins,
            actual: parent_bins.len(),
        });
    }
    if built_bins.len() < expected_bins {
        return Err(ArborError::ShapeMismatch {
            context: CTX,
            expected: expected_bins,
            actual: built_bins.len(),
        });
    }
    if out_bins.len() < expected_bins {
        return Err(ArborError::ShapeMismatch {
            context: CTX,
            expected: expected_bins,
            actual: out_bins.len(),
        });
    }
    if parent_counts.len() < nb {
        return Err(ArborError::ShapeMismatch {
            context: CTX,
            expected: nb,
            actual: parent_counts.len(),
        });
    }
    if built_counts.len() < nb {
        return Err(ArborError::ShapeMismatch {
            context: CTX,
            expected: nb,
            actual: built_counts.len(),
        });
    }
    if out_counts.len() < nb {
        return Err(ArborError::ShapeMismatch {
            context: CTX,
            expected: nb,
            actual: out_counts.len(),
        });
    }
    if nb == 0 {
        return Ok(SubtractionStatus::Exact);
    }
    if k_outputs == 1 {
        if !counts_ge_all(&parent_counts[..nb], &built_counts[..nb]) {
            return Ok(SubtractionStatus::NeedsRecompute);
        }
        return Ok(
            match subtract_histograms(
                &parent_bins[..nb],
                &parent_counts[..nb],
                &built_bins[..nb],
                &built_counts[..nb],
                &mut out_bins[..nb],
                &mut out_counts[..nb],
                resolved,
            ) {
                Ok(status) => status,
                Err(_) => SubtractionStatus::NeedsRecompute,
            },
        );
    }

    #[cfg(target_arch = "x86_64")]
    match resolved {
        KernelBackend::Avx512 => {
            #[allow(unsafe_code)]
            // SAFETY: Runtime support for avx512f+avx512vl+avx512dq on x86_64 was verified
            // by `KernelBackend::resolve` immediately prior to this call.
            return Ok(unsafe {
                simd_avx512::subtract_out_of_place(
                    parent_bins,
                    parent_counts,
                    built_bins,
                    built_counts,
                    nb,
                    k_outputs,
                    out_bins,
                    out_counts,
                )
            });
        }
        KernelBackend::Avx2 => {
            #[allow(unsafe_code)]
            // SAFETY: Runtime support for avx2 on x86_64 was verified by
            // `KernelBackend::resolve` immediately prior to this call.
            return Ok(unsafe {
                simd_avx2::subtract_out_of_place(
                    parent_bins,
                    parent_counts,
                    built_bins,
                    built_counts,
                    nb,
                    k_outputs,
                    out_bins,
                    out_counts,
                )
            });
        }
        _ => {}
    }

    let _ = resolved;
    Ok(subtract_vector_histograms_scalar(
        parent_bins,
        parent_counts,
        built_bins,
        built_counts,
        nb,
        k_outputs,
        out_bins,
        out_counts,
    ))
}

/// In-place `2^20`-guarded multi-output histogram subtraction (`parent_in_out -= built`).
pub fn subtract_vector_histograms_in_place(
    parent_in_out_bins: &mut [HistBin],
    parent_in_out_counts: &mut [u32],
    built_bins: &[HistBin],
    built_counts: &[u32],
    nb: usize,
    k_outputs: usize,
    backend: KernelBackend,
) -> Result<SubtractionStatus> {
    const CTX: &str = "subtract_vector_histograms_in_place";
    let resolved = backend.resolve()?;
    validate_k_outputs(k_outputs)?;
    let expected_bins = checked_mul_len(CTX, nb, k_outputs)?;
    if parent_in_out_bins.len() < expected_bins {
        return Err(ArborError::ShapeMismatch {
            context: CTX,
            expected: expected_bins,
            actual: parent_in_out_bins.len(),
        });
    }
    if built_bins.len() < expected_bins {
        return Err(ArborError::ShapeMismatch {
            context: CTX,
            expected: expected_bins,
            actual: built_bins.len(),
        });
    }
    if parent_in_out_counts.len() < nb {
        return Err(ArborError::ShapeMismatch {
            context: CTX,
            expected: nb,
            actual: parent_in_out_counts.len(),
        });
    }
    if built_counts.len() < nb {
        return Err(ArborError::ShapeMismatch {
            context: CTX,
            expected: nb,
            actual: built_counts.len(),
        });
    }
    if nb == 0 {
        return Ok(SubtractionStatus::Exact);
    }
    if k_outputs == 1 {
        if !counts_ge_all(&parent_in_out_counts[..nb], &built_counts[..nb]) {
            return Ok(SubtractionStatus::NeedsRecompute);
        }
        return Ok(
            match subtract_histograms_in_place(
                &mut parent_in_out_bins[..nb],
                &mut parent_in_out_counts[..nb],
                &built_bins[..nb],
                &built_counts[..nb],
                resolved,
            ) {
                Ok(status) => status,
                Err(_) => SubtractionStatus::NeedsRecompute,
            },
        );
    }

    #[cfg(target_arch = "x86_64")]
    match resolved {
        KernelBackend::Avx512 => {
            #[allow(unsafe_code)]
            // SAFETY: Runtime support for avx512f+avx512vl+avx512dq on x86_64 was verified
            // by `KernelBackend::resolve` immediately prior to this call.
            return Ok(unsafe {
                simd_avx512::subtract_in_place(
                    parent_in_out_bins,
                    parent_in_out_counts,
                    built_bins,
                    built_counts,
                    nb,
                    k_outputs,
                )
            });
        }
        KernelBackend::Avx2 => {
            #[allow(unsafe_code)]
            // SAFETY: Runtime support for avx2 on x86_64 was verified by
            // `KernelBackend::resolve` immediately prior to this call.
            return Ok(unsafe {
                simd_avx2::subtract_in_place(
                    parent_in_out_bins,
                    parent_in_out_counts,
                    built_bins,
                    built_counts,
                    nb,
                    k_outputs,
                )
            });
        }
        _ => {}
    }

    let _ = resolved;
    Ok(subtract_vector_histograms_in_place_scalar(
        parent_in_out_bins,
        parent_in_out_counts,
        built_bins,
        built_counts,
        nb,
        k_outputs,
    ))
}

/// Single-node (`FlatTree` `VectorLeaf`) unconstrained numerical split scanner (`reg_alpha == 0`,
/// `max_delta_step == None`, `path_smooth == 0`, `monotone_sign == 0`, all bounds unconstrained).
///
/// Handles BOTH `has_missing == false` (`miss_cnt == 0`) AND `has_missing == true`
/// (`miss_cnt > 0`, including `18% NaN` + `{all finite} vs {NaN}`).
#[allow(clippy::too_many_arguments)]
pub fn scan_vector_unconstrained_numerical_split(
    hist: &[HistBin],
    counts: &[u32],
    nb: usize,
    k_fin: usize,
    has_missing: bool,
    k_outputs: usize,
    parent_sums: &[HistBin],
    parent_gains: &[f64],
    parent_count: u32,
    gain_threshold: f64,
    min_child_samples: u32,
    min_child_weight: f64,
    reg_lambda: f64,
    backend: KernelBackend,
) -> Result<Option<VectorUnconstrainedSplitWinner>> {
    const CTX: &str = "scan_vector_unconstrained_numerical_split";
    let resolved = backend.resolve()?;
    validate_k_outputs(k_outputs)?;
    if k_fin > nb || (has_missing && nb > 0 && k_fin + 1 > nb) {
        return Err(ArborError::InvalidData {
            context: CTX,
            reason: format!("invalid k_fin={k_fin} for nb={nb}, has_missing={has_missing}"),
        });
    }
    let expected_bins = checked_mul_len(CTX, nb, k_outputs)?;
    if hist.len() < expected_bins {
        return Err(ArborError::ShapeMismatch {
            context: CTX,
            expected: expected_bins,
            actual: hist.len(),
        });
    }
    if counts.len() < nb {
        return Err(ArborError::ShapeMismatch {
            context: CTX,
            expected: nb,
            actual: counts.len(),
        });
    }
    if parent_sums.len() < k_outputs {
        return Err(ArborError::ShapeMismatch {
            context: CTX,
            expected: k_outputs,
            actual: parent_sums.len(),
        });
    }
    if parent_gains.len() < k_outputs {
        return Err(ArborError::ShapeMismatch {
            context: CTX,
            expected: k_outputs,
            actual: parent_gains.len(),
        });
    }

    #[cfg(target_arch = "x86_64")]
    match resolved {
        KernelBackend::Avx512 => {
            #[allow(unsafe_code)]
            // SAFETY: Runtime support for avx512f+avx512vl+avx512dq on x86_64 was verified
            // by `KernelBackend::resolve` immediately prior to this call.
            return Ok(unsafe {
                simd_avx512::scan_unconstrained(
                    hist,
                    counts,
                    nb,
                    k_fin,
                    has_missing,
                    k_outputs,
                    parent_sums,
                    parent_gains,
                    parent_count,
                    gain_threshold,
                    min_child_samples,
                    min_child_weight,
                    reg_lambda,
                )
            });
        }
        KernelBackend::Avx2 => {
            #[allow(unsafe_code)]
            // SAFETY: Runtime support for avx2 on x86_64 was verified by
            // `KernelBackend::resolve` immediately prior to this call.
            return Ok(unsafe {
                simd_avx2::scan_unconstrained(
                    hist,
                    counts,
                    nb,
                    k_fin,
                    has_missing,
                    k_outputs,
                    parent_sums,
                    parent_gains,
                    parent_count,
                    gain_threshold,
                    min_child_samples,
                    min_child_weight,
                    reg_lambda,
                )
            });
        }
        _ => {}
    }

    let _ = resolved;
    Ok(scan_vector_unconstrained_numerical_split_scalar(
        hist,
        counts,
        nb,
        k_fin,
        has_missing,
        k_outputs,
        parent_sums,
        parent_gains,
        parent_count,
        gain_threshold,
        min_child_samples,
        min_child_weight,
        reg_lambda,
    ))
}

/// Cell-outer L1d-resident per-cell gain accumulator for `ObliviousTree` `VectorLeaf`
/// unconstrained numerical split scanning.
///
/// Accumulates cell `c`'s split gain deltas across `t in 0..(k_fin - 1)` into `bin_gains[t]` and
/// marks `bin_split_any[t] = 1` (with zero-count `have_cached` carry-forward when
/// `c_cnt[t] == 0 && level_bin_cnt[t] > 0`, matching `oblivious.rs` to `0` ULP).
#[allow(clippy::too_many_arguments)]
pub fn accumulate_oblivious_cell_unconstrained_gains(
    c_bin: &[HistBin],
    c_cnt: &[u32],
    level_bin_cnt: &[u32],
    k_fin: usize,
    k_outputs: usize,
    cell_count: u32,
    parent_sums: &[HistBin],
    parent_gains: &[f64],
    min_child_samples: u32,
    min_child_weight: f64,
    reg_lambda: f64,
    bin_gains: &mut [f64],
    bin_split_any: &mut [u8],
    backend: KernelBackend,
) -> Result<()> {
    const CTX: &str = "accumulate_oblivious_cell_unconstrained_gains";
    let resolved = backend.resolve()?;
    validate_k_outputs(k_outputs)?;
    let n_cuts = k_fin.saturating_sub(1);
    let expected_bins = checked_mul_len(CTX, k_fin, k_outputs)?;
    if c_bin.len() < expected_bins {
        return Err(ArborError::ShapeMismatch {
            context: CTX,
            expected: expected_bins,
            actual: c_bin.len(),
        });
    }
    if c_cnt.len() < k_fin {
        return Err(ArborError::ShapeMismatch {
            context: CTX,
            expected: k_fin,
            actual: c_cnt.len(),
        });
    }
    if level_bin_cnt.len() < n_cuts {
        return Err(ArborError::ShapeMismatch {
            context: CTX,
            expected: n_cuts,
            actual: level_bin_cnt.len(),
        });
    }
    if parent_sums.len() < k_outputs {
        return Err(ArborError::ShapeMismatch {
            context: CTX,
            expected: k_outputs,
            actual: parent_sums.len(),
        });
    }
    if parent_gains.len() < k_outputs {
        return Err(ArborError::ShapeMismatch {
            context: CTX,
            expected: k_outputs,
            actual: parent_gains.len(),
        });
    }
    if bin_gains.len() < n_cuts {
        return Err(ArborError::ShapeMismatch {
            context: CTX,
            expected: n_cuts,
            actual: bin_gains.len(),
        });
    }
    if bin_split_any.len() < n_cuts {
        return Err(ArborError::ShapeMismatch {
            context: CTX,
            expected: n_cuts,
            actual: bin_split_any.len(),
        });
    }
    if n_cuts == 0 {
        return Ok(());
    }

    #[cfg(target_arch = "x86_64")]
    match resolved {
        KernelBackend::Avx512 => {
            #[allow(unsafe_code)]
            // SAFETY: Runtime support for avx512f+avx512vl+avx512dq on x86_64 was verified
            // by `KernelBackend::resolve` immediately prior to this call.
            unsafe {
                simd_avx512::accumulate_oblivious_cell_gains(
                    c_bin,
                    c_cnt,
                    level_bin_cnt,
                    k_fin,
                    k_outputs,
                    cell_count,
                    parent_sums,
                    parent_gains,
                    min_child_samples,
                    min_child_weight,
                    reg_lambda,
                    bin_gains,
                    bin_split_any,
                );
            }
            return Ok(());
        }
        KernelBackend::Avx2 => {
            #[allow(unsafe_code)]
            // SAFETY: Runtime support for avx2 on x86_64 was verified by
            // `KernelBackend::resolve` immediately prior to this call.
            unsafe {
                simd_avx2::accumulate_oblivious_cell_gains(
                    c_bin,
                    c_cnt,
                    level_bin_cnt,
                    k_fin,
                    k_outputs,
                    cell_count,
                    parent_sums,
                    parent_gains,
                    min_child_samples,
                    min_child_weight,
                    reg_lambda,
                    bin_gains,
                    bin_split_any,
                );
            }
            return Ok(());
        }
        _ => {}
    }

    let _ = resolved;
    accumulate_oblivious_cell_unconstrained_gains_scalar(
        c_bin,
        c_cnt,
        level_bin_cnt,
        k_fin,
        k_outputs,
        cell_count,
        parent_sums,
        parent_gains,
        min_child_samples,
        min_child_weight,
        reg_lambda,
        bin_gains,
        bin_split_any,
    );
    Ok(())
}

/// Cell-outer L1d/L2-resident per-cell gain accumulator for `ObliviousTree` `VectorLeaf`
/// unconstrained numerical split scanning when `meta.has_missing == true` (`nb == k_fin + 1`,
/// missing bin at index `mb = k_fin`).
///
/// In a single pass over cell `c`'s `(k_fin + 1) * k_outputs` histogram:
/// - Accumulates interior `default_left = true` split gain deltas for `t in 0..(k_fin - 1)` into
///   `bin_gains_dl[t]` and sets `bin_split_any_dl[t] = 1`.
/// - Accumulates interior `default_left = false` split gain deltas for `t in 0..(k_fin - 1)` into
///   `bin_gains_dr[t]` and sets `bin_split_any_dr[t] = 1`.
/// - Accumulates the `{all finite} vs {NaN}` boundary cut (`threshold_bin = k_fin - 1`,
///   `default_left = false`) into `bin_gains_dr[k_fin - 1]` and sets `bin_split_any_dr[k_fin - 1] = 1`.
#[allow(clippy::too_many_arguments)]
pub fn accumulate_oblivious_cell_unconstrained_gains_with_missing(
    c_bin: &[HistBin],
    c_cnt: &[u32],
    level_bin_cnt: &[u32],
    k_fin: usize,
    k_outputs: usize,
    cell_count: u32,
    parent_sums: &[HistBin],
    parent_gains: &[f64],
    min_child_samples: u32,
    min_child_weight: f64,
    reg_lambda: f64,
    bin_gains_dl: &mut [f64],
    bin_split_any_dl: &mut [u8],
    bin_gains_dr: &mut [f64],
    bin_split_any_dr: &mut [u8],
    backend: KernelBackend,
) -> Result<()> {
    const CTX: &str = "accumulate_oblivious_cell_unconstrained_gains_with_missing";
    let resolved = backend.resolve()?;
    validate_k_outputs(k_outputs)?;
    if parent_sums.len() < k_outputs {
        return Err(ArborError::ShapeMismatch {
            context: CTX,
            expected: k_outputs,
            actual: parent_sums.len(),
        });
    }
    if parent_gains.len() < k_outputs {
        return Err(ArborError::ShapeMismatch {
            context: CTX,
            expected: k_outputs,
            actual: parent_gains.len(),
        });
    }
    if k_fin == 0 {
        return Ok(());
    }
    let nb = k_fin
        .checked_add(1)
        .ok_or_else(|| ArborError::InvalidData {
            context: CTX,
            reason: "k_fin + 1 overflow".to_string(),
        })?;
    let n_cuts = k_fin - 1;
    let expected_bins = checked_mul_len(CTX, nb, k_outputs)?;
    if c_bin.len() < expected_bins {
        return Err(ArborError::ShapeMismatch {
            context: CTX,
            expected: expected_bins,
            actual: c_bin.len(),
        });
    }
    if c_cnt.len() < nb {
        return Err(ArborError::ShapeMismatch {
            context: CTX,
            expected: nb,
            actual: c_cnt.len(),
        });
    }
    if level_bin_cnt.len() < n_cuts {
        return Err(ArborError::ShapeMismatch {
            context: CTX,
            expected: n_cuts,
            actual: level_bin_cnt.len(),
        });
    }
    if bin_gains_dl.len() < n_cuts {
        return Err(ArborError::ShapeMismatch {
            context: CTX,
            expected: n_cuts,
            actual: bin_gains_dl.len(),
        });
    }
    if bin_split_any_dl.len() < n_cuts {
        return Err(ArborError::ShapeMismatch {
            context: CTX,
            expected: n_cuts,
            actual: bin_split_any_dl.len(),
        });
    }
    if bin_gains_dr.len() < k_fin {
        return Err(ArborError::ShapeMismatch {
            context: CTX,
            expected: k_fin,
            actual: bin_gains_dr.len(),
        });
    }
    if bin_split_any_dr.len() < k_fin {
        return Err(ArborError::ShapeMismatch {
            context: CTX,
            expected: k_fin,
            actual: bin_split_any_dr.len(),
        });
    }

    #[cfg(target_arch = "x86_64")]
    match resolved {
        KernelBackend::Avx512 => {
            #[allow(unsafe_code)]
            // SAFETY: Runtime support for avx512f+avx512vl+avx512dq on x86_64 was verified by
            // `KernelBackend::resolve` immediately prior to this call, and all slice length
            // invariants (`c_bin >= (k_fin + 1) * k_outputs`, `c_cnt >= k_fin + 1`,
            // `level_bin_cnt >= k_fin - 1`, `parent_sums/parent_gains >= k_outputs`,
            // `bin_gains_dl/bin_split_any_dl >= k_fin - 1`, `bin_gains_dr/bin_split_any_dr >= k_fin`)
            // were validated above.
            unsafe {
                simd_avx512::accumulate_oblivious_cell_gains_with_missing(
                    c_bin,
                    c_cnt,
                    level_bin_cnt,
                    k_fin,
                    k_outputs,
                    cell_count,
                    parent_sums,
                    parent_gains,
                    min_child_samples,
                    min_child_weight,
                    reg_lambda,
                    bin_gains_dl,
                    bin_split_any_dl,
                    bin_gains_dr,
                    bin_split_any_dr,
                );
            }
            return Ok(());
        }
        KernelBackend::Avx2 => {
            #[allow(unsafe_code)]
            // SAFETY: Runtime support for avx2 on x86_64 was verified by
            // `KernelBackend::resolve` immediately prior to this call, and all slice length
            // invariants were validated above.
            unsafe {
                simd_avx2::accumulate_oblivious_cell_gains_with_missing(
                    c_bin,
                    c_cnt,
                    level_bin_cnt,
                    k_fin,
                    k_outputs,
                    cell_count,
                    parent_sums,
                    parent_gains,
                    min_child_samples,
                    min_child_weight,
                    reg_lambda,
                    bin_gains_dl,
                    bin_split_any_dl,
                    bin_gains_dr,
                    bin_split_any_dr,
                );
            }
            return Ok(());
        }
        _ => {}
    }

    let _ = resolved;
    accumulate_oblivious_cell_unconstrained_gains_with_missing_scalar(
        c_bin,
        c_cnt,
        level_bin_cnt,
        k_fin,
        k_outputs,
        cell_count,
        parent_sums,
        parent_gains,
        min_child_samples,
        min_child_weight,
        reg_lambda,
        bin_gains_dl,
        bin_split_any_dl,
        bin_gains_dr,
        bin_split_any_dr,
    );
    Ok(())
}

// ============================================================================
// General C-Channel f64 Histogram Kernels & 27B Sufficient-Statistic Primitives
// ============================================================================

mod private_channel {
    pub trait Sealed {}
    impl Sealed for f32 {}
    impl Sealed for f64 {}
}

/// Sealed per-row channel element type (`f32` or `f64`) accumulated into `f64` histogram sums.
pub trait ChannelSample: Copy + Default + Send + Sync + 'static + private_channel::Sealed {
    /// Widens `self` losslessly to IEEE-754 `f64`.
    fn to_f64(self) -> f64;
}

impl ChannelSample for f32 {
    #[inline(always)]
    fn to_f64(self) -> f64 {
        f64::from(self)
    }
}

impl ChannelSample for f64 {
    #[inline(always)]
    fn to_f64(self) -> f64 {
        self
    }
}

/// Aggregated first-order sufficient statistics `(count, sum_w, sum_wy)` in `f64`.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct SufficientStatsF64 {
    /// Number of accumulated row entries (`0..=u32::MAX`).
    pub count: u32,
    /// Sum of sample weights (`f64::from(count)` when unweighted).
    pub sum_w: f64,
    /// Weighted target sum `\sum_i w_i * y_i` (`\sum_i y_i` when unweighted).
    pub sum_wy: f64,
}

/// Simultaneous left/right child sufficient statistics for a candidate binary split.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct SplitSufficientStatsF64 {
    /// Sample count routed to the left child (`SplitDecision::eval_bin == true`).
    pub left_count: u32,
    /// Sum of sample weights routed to the left child.
    pub left_sum_w: f64,
    /// Weighted target sum routed to the left child.
    pub left_sum_wy: f64,
    /// Sample count routed to the right child (`SplitDecision::eval_bin == false`).
    pub right_count: u32,
    /// Sum of sample weights routed to the right child.
    pub right_sum_w: f64,
    /// Weighted target sum routed to the right child.
    pub right_sum_wy: f64,
}

/// Half-L1d (`16 KiB` = `2,048` `f64`s) stack tile capacity preserving L1d residency under
/// 2-way SMT and eliminating power-of-two 4 KiB set-associativity conflicts at large `C`.
#[cfg(not(miri))]
const CHANNEL_HIST_L1D_TILE_F64: usize = 2_048;
#[cfg(miri)]
const CHANNEL_HIST_L1D_TILE_F64: usize = 256;

/// Stack tile size for vectorized `w * y` pre-multiply in [`accumulate_leaf_stats_by_id_f64`].
const LEAF_STATS_TILE_LEN: usize = 256;

#[inline]
fn validate_c_channels(c_channels: usize) -> Result<()> {
    if c_channels == 0 {
        return Err(ArborError::InvalidConfig {
            field: "c_channels",
            reason: "c_channels must be >= 1".to_string(),
        });
    }
    Ok(())
}

#[inline]
fn validate_block_size(block_size: usize) -> Result<()> {
    if block_size == 0 {
        return Err(ArborError::InvalidConfig {
            field: "block_size",
            reason: "block_size must be >= 1".to_string(),
        });
    }
    Ok(())
}

#[inline(always)]
#[allow(unsafe_code)]
fn as_f32_slice<S: ChannelSample>(s: &[S]) -> Option<&[f32]> {
    if TypeId::of::<S>() == TypeId::of::<f32>() {
        let ptr = s.as_ptr().cast::<f32>();
        // SAFETY: `TypeId::of::<S>() == TypeId::of::<f32>()` proves `S` and `f32` are identical
        // concrete types, so `ptr` references `s.len()` live initialized `f32` elements with exact
        // provenance and lifetime.
        Some(unsafe { core::slice::from_raw_parts(ptr, s.len()) })
    } else {
        None
    }
}

#[inline(always)]
#[allow(unsafe_code)]
fn as_f64_slice<S: ChannelSample>(s: &[S]) -> Option<&[f64]> {
    if TypeId::of::<S>() == TypeId::of::<f64>() {
        let ptr = s.as_ptr().cast::<f64>();
        // SAFETY: `TypeId::of::<S>() == TypeId::of::<f64>()` proves `S` and `f64` are identical
        // concrete types, so `ptr` references `s.len()` live initialized `f64` elements with exact
        // provenance and lifetime.
        Some(unsafe { core::slice::from_raw_parts(ptr, s.len()) })
    } else {
        None
    }
}

/// Returns `true` (`SubtractionStatus::NeedsRecompute`) iff `diff = parent - sub` is non-finite
/// or lost more than 20 bits (`2^20 = 1,048,576.0`) of significand relative to
/// `max(|parent|, |sub|)`.
#[inline]
pub(crate) fn check_channel_cancellation_f64(parent: f64, sub: f64, diff: f64) -> bool {
    if !diff.is_finite() {
        return true;
    }
    let max_mag = parent.abs().max(sub.abs());
    matches!(
        max_mag.partial_cmp(&(CANCELLATION_RATIO_LIMIT * diff.abs())),
        None | Some(core::cmp::Ordering::Greater)
    )
}

#[inline]
fn should_tile_channels(nb: usize, c_channels: usize, len: usize) -> bool {
    nb > 0
        && nb <= CHANNEL_HIST_L1D_TILE_F64 / 8
        && nb.saturating_mul(c_channels) > CHANNEL_HIST_L1D_TILE_F64
        && len > nb
}

#[inline]
const fn channel_tile_width(nb: usize) -> usize {
    let raw = (CHANNEL_HIST_L1D_TILE_F64 / nb) & !7;
    if raw < 8 { 8 } else { raw }
}

#[inline]
fn canonicalize_signed_zero(x: f64) -> f64 {
    if x == 0.0 { 0.0 } else { x }
}

#[inline]
fn reduce_8_f64_scalar(a: [f64; 8]) -> f64 {
    ((a[0] + a[4]) + (a[2] + a[6])) + ((a[1] + a[5]) + (a[3] + a[7]))
}

#[inline]
fn resolve_partition_backend_for_kernel(resolved: KernelBackend) -> ResolvedPartitionBackend {
    match resolved {
        #[cfg(target_arch = "x86_64")]
        KernelBackend::Avx512 => {
            if is_partition_avx512_available() {
                ResolvedPartitionBackend::Avx512
            } else if is_avx2_available() {
                ResolvedPartitionBackend::Avx2
            } else {
                ResolvedPartitionBackend::Scalar
            }
        }
        #[cfg(target_arch = "x86_64")]
        KernelBackend::Avx2 => ResolvedPartitionBackend::Avx2,
        _ => ResolvedPartitionBackend::Scalar,
    }
}

/// Zero-allocation effective bundle LUT handling optional `active_sub_flags` masking.
enum ChannelEffectiveLut<'a> {
    Direct(&'a [u32]),
    FilteredU16 {
        lut: &'a [u32],
        flags: &'a [bool],
        subs: &'a [EfbSubFeature],
    },
}

impl ChannelEffectiveLut<'_> {
    #[inline]
    fn resolve(&self, context: &'static str, eb: usize) -> Result<u32> {
        match self {
            Self::Direct(lut) => lut.get(eb).copied().ok_or_else(|| ArborError::InvalidData {
                context,
                reason: format!("bundle bin {eb} out of bounds for lut len {}", lut.len()),
            }),
            Self::FilteredU16 { lut, flags, subs } => {
                let &rel_u32 = lut.get(eb).ok_or_else(|| ArborError::InvalidData {
                    context,
                    reason: format!("bundle bin {eb} out of bounds for lut len {}", lut.len()),
                })?;
                if rel_u32 == INACTIVE_BUNDLE_BIN_SLOT || eb == 0 {
                    return Ok(INACTIVE_BUNDLE_BIN_SLOT);
                }
                let eb_u16 = eb as u16;
                let sub_idx = subs.partition_point(|s| s.bin_offset <= eb_u16);
                if sub_idx > 0 {
                    let idx = sub_idx - 1;
                    let sub = subs[idx];
                    if eb_u16 < sub.bin_offset + sub.span() && !flags[idx] {
                        return Ok(INACTIVE_BUNDLE_BIN_SLOT);
                    }
                }
                Ok(rel_u32)
            }
        }
    }
}

#[inline]
fn channel_active_sub_rel_off(
    context: &'static str,
    sub_idx: usize,
    sub: &EfbSubFeature,
    eb_to_rel_slot_bin: &[u32],
    c_channels: usize,
    group_sums_len: usize,
    group_counts_len: usize,
) -> Result<(usize, usize)> {
    let eb0 = usize::from(sub.bin_offset);
    let dst0 = eb_to_rel_slot_bin[eb0];
    if dst0 == INACTIVE_BUNDLE_BIN_SLOT {
        return Err(ArborError::InvalidData {
            context,
            reason: format!(
                "active sub-feature {sub_idx} (feature {}) has INACTIVE_BUNDLE_BIN_SLOT at eb={eb0}",
                sub.feature
            ),
        });
    }
    let b0 = usize::from(sub.most_freq_bin == 0);
    let Some(rel_off) = (dst0 as usize).checked_sub(b0) else {
        return Err(ArborError::InvalidData {
            context,
            reason: format!(
                "invalid eb_to_rel_slot_bin[{eb0}] = {dst0} for sub-feature {sub_idx} with most_freq_bin={}",
                sub.most_freq_bin
            ),
        });
    };
    let nb = usize::from(sub.num_bins);
    let Some(rel_end) = rel_off.checked_add(nb) else {
        return Err(ArborError::InvalidData {
            context,
            reason: format!("rel_off ({rel_off}) + num_bins ({nb}) overflows usize"),
        });
    };
    let needed_sums = checked_mul_len(context, rel_end, c_channels)?;
    if group_sums_len < needed_sums {
        return Err(ArborError::ShapeMismatch {
            context,
            expected: needed_sums,
            actual: group_sums_len,
        });
    }
    if group_counts_len < rel_end {
        return Err(ArborError::ShapeMismatch {
            context,
            expected: rel_end,
            actual: group_counts_len,
        });
    }
    Ok((rel_off, rel_end))
}

#[allow(clippy::too_many_arguments)]
fn prepare_channel_bundle_active_slices(
    context: &'static str,
    bundle: &FeatureBundle,
    eb_to_rel_slot_bin: &[u32],
    active_sub_flags: Option<&[bool]>,
    c_channels: usize,
    group_sums: &mut [f64],
    group_counts: &mut [u32],
) -> Result<(bool, bool)> {
    let total = usize::from(bundle.total_bins());
    if eb_to_rel_slot_bin.len() != total {
        return Err(ArborError::ShapeMismatch {
            context,
            expected: total,
            actual: eb_to_rel_slot_bin.len(),
        });
    }
    let subs = bundle.sub_features();
    if let Some(flags) = active_sub_flags
        && flags.len() != subs.len()
    {
        return Err(ArborError::ShapeMismatch {
            context,
            expected: subs.len(),
            actual: flags.len(),
        });
    }
    let mut any_active = false;
    let mut has_inactive = false;
    for (sub_idx, sub) in subs.iter().enumerate() {
        if active_sub_flags.is_some_and(|flags| !flags[sub_idx]) {
            has_inactive = true;
            continue;
        }
        any_active = true;
        let (rel_off, rel_end) = channel_active_sub_rel_off(
            context,
            sub_idx,
            sub,
            eb_to_rel_slot_bin,
            c_channels,
            group_sums.len(),
            group_counts.len(),
        )?;
        group_sums[rel_off * c_channels..rel_end * c_channels].fill(0.0);
        group_counts[rel_off..rel_end].fill(0);
    }
    Ok((any_active, has_inactive))
}

fn build_channel_effective_lut<'a>(
    bundle: &'a FeatureBundle,
    eb_to_rel_slot_bin: &'a [u32],
    active_sub_flags: Option<&'a [bool]>,
    has_inactive: bool,
    masked_u8_scratch: &'a mut [u32; 256],
) -> ChannelEffectiveLut<'a> {
    let Some(flags) = active_sub_flags else {
        return ChannelEffectiveLut::Direct(eb_to_rel_slot_bin);
    };
    if !has_inactive {
        return ChannelEffectiveLut::Direct(eb_to_rel_slot_bin);
    }
    let total = usize::from(bundle.total_bins());
    if total <= 256 {
        masked_u8_scratch[..total].copy_from_slice(eb_to_rel_slot_bin);
        masked_u8_scratch[0] = INACTIVE_BUNDLE_BIN_SLOT;
        for (sub_idx, sub) in bundle.sub_features().iter().enumerate() {
            if !flags[sub_idx] {
                let start = usize::from(sub.bin_offset);
                let end = start + usize::from(sub.span());
                masked_u8_scratch[start..end].fill(INACTIVE_BUNDLE_BIN_SLOT);
            }
        }
        return ChannelEffectiveLut::Direct(&masked_u8_scratch[..total]);
    }
    ChannelEffectiveLut::FilteredU16 {
        lut: eb_to_rel_slot_bin,
        flags,
        subs: bundle.sub_features(),
    }
}

// ============================================================================
// Pure Safe Scalar Reference Implementations (General C-Channel & 27B Stats)
// ============================================================================

#[inline(always)]
fn accum_channel_row_scalar<S: ChannelSample>(
    sums: &mut [f64],
    dst_off: usize,
    src: &[S],
    src_off: usize,
    c_len: usize,
) {
    let dst = &mut sums[dst_off..dst_off + c_len];
    let s = &src[src_off..src_off + c_len];
    for c in 0..c_len {
        dst[c] += s[c].to_f64();
    }
}

fn pack_channel_values_interleaved_scalar<S: ChannelSample>(
    channel_major: &[S],
    n_rows: usize,
    c_channels: usize,
    out_row_major: &mut [S],
) {
    if c_channels == 1 {
        out_row_major.copy_from_slice(channel_major);
        return;
    }
    for row in 0..n_rows {
        let base = row * c_channels;
        for c in 0..c_channels {
            out_row_major[base + c] = channel_major[c * n_rows + row];
        }
    }
}

fn gather_channel_values_indexed_scalar<S: ChannelSample>(
    row_channels: &[S],
    indices: &[u32],
    c_channels: usize,
    out_ordered: &mut [S],
) {
    for (pos, &r) in indices.iter().enumerate() {
        let s = (r as usize) * c_channels;
        let d = pos * c_channels;
        out_ordered[d..d + c_channels].copy_from_slice(&row_channels[s..s + c_channels]);
    }
}

fn sum_channel_values_contiguous_scalar<S: ChannelSample>(
    ordered_channels: &[S],
    len: usize,
    c_channels: usize,
    block_size: usize,
    out_sums: &mut [f64],
) {
    out_sums[..c_channels].fill(0.0);
    if len == 0 {
        return;
    }
    let bs = block_size.max(1);
    let num_blocks = len.div_ceil(bs);
    let mut local = [0.0_f64; 32];
    for b in 0..num_blocks {
        let s = b * bs;
        let e = (s + bs).min(len);
        let mut c_base = 0usize;
        while c_base < c_channels {
            let chunk_c = (c_channels - c_base).min(32);
            local[..chunk_c].fill(0.0);
            for pos in s..e {
                let row_off = pos * c_channels + c_base;
                for j in 0..chunk_c {
                    local[j] += ordered_channels[row_off + j].to_f64();
                }
            }
            for j in 0..chunk_c {
                out_sums[c_base + j] += local[j];
            }
            c_base += chunk_c;
        }
    }
}

fn sum_channel_values_indexed_scalar<S: ChannelSample>(
    row_channels: &[S],
    indices: &[u32],
    c_channels: usize,
    block_size: usize,
    out_sums: &mut [f64],
) {
    let len = indices.len();
    out_sums[..c_channels].fill(0.0);
    if len == 0 {
        return;
    }
    let bs = block_size.max(1);
    let num_blocks = len.div_ceil(bs);
    let mut local = [0.0_f64; 32];
    for b in 0..num_blocks {
        let s = b * bs;
        let e = (s + bs).min(len);
        let mut c_base = 0usize;
        while c_base < c_channels {
            let chunk_c = (c_channels - c_base).min(32);
            local[..chunk_c].fill(0.0);
            for &r_u32 in &indices[s..e] {
                let row_off = (r_u32 as usize) * c_channels + c_base;
                for j in 0..chunk_c {
                    local[j] += row_channels[row_off + j].to_f64();
                }
            }
            for j in 0..chunk_c {
                out_sums[c_base + j] += local[j];
            }
            c_base += chunk_c;
        }
    }
}

fn reconstruct_channel_most_freq_bin_scalar(
    sums: &mut [f64],
    counts: &mut [u32],
    nb: usize,
    mfb: usize,
    c_channels: usize,
    node_sums: &[f64],
    node_count: u32,
) -> SubtractionStatus {
    let mut other_cnt = 0u64;
    for (b, &c) in counts.iter().enumerate().take(nb) {
        if b != mfb {
            other_cnt += u64::from(c);
        }
    }
    if other_cnt > u64::from(node_count) {
        return SubtractionStatus::NeedsRecompute;
    }
    let mfb_cnt = node_count - (other_cnt as u32);
    counts[mfb] = mfb_cnt;
    let mfb_off = mfb * c_channels;
    if mfb_cnt == 0 {
        sums[mfb_off..mfb_off + c_channels].fill(0.0);
        return SubtractionStatus::Exact;
    }
    if other_cnt == 0 {
        for c in 0..c_channels {
            let v = node_sums[c];
            if !v.is_finite() {
                return SubtractionStatus::NeedsRecompute;
            }
            sums[mfb_off + c] = v;
        }
        return SubtractionStatus::Exact;
    }

    for (c, &parent_c) in node_sums.iter().enumerate().take(c_channels) {
        let mut other_sum = 0.0_f64;
        for (b, &cnt) in counts.iter().enumerate().take(nb) {
            if b != mfb && cnt > 0 {
                other_sum += sums[b * c_channels + c];
            }
        }
        let diff = parent_c - other_sum;
        if check_channel_cancellation_f64(parent_c, other_sum, diff) {
            return SubtractionStatus::NeedsRecompute;
        }
        sums[mfb_off + c] = diff;
    }
    SubtractionStatus::Exact
}

fn merge_channel_histograms_in_place_scalar(
    dst_sums: &mut [f64],
    dst_counts: &mut [u32],
    src_sums: &[f64],
    src_counts: &[u32],
    nb: usize,
    c_channels: usize,
) -> Result<()> {
    const CTX: &str = "merge_channel_histograms_in_place";
    for b in 0..nb {
        if dst_counts[b].checked_add(src_counts[b]).is_none() {
            return Err(count_overflow_error(CTX, b, dst_counts[b], src_counts[b]));
        }
    }
    for b in 0..nb {
        dst_counts[b] += src_counts[b];
    }
    let total = nb * c_channels;
    for i in 0..total {
        dst_sums[i] += src_sums[i];
    }
    Ok(())
}

#[allow(clippy::too_many_arguments)]
fn subtract_channel_histograms_scalar(
    parent_sums: &[f64],
    parent_counts: &[u32],
    built_sums: &[f64],
    built_counts: &[u32],
    nb: usize,
    c_channels: usize,
    out_sums: &mut [f64],
    out_counts: &mut [u32],
) -> SubtractionStatus {
    for b in 0..nb {
        let Some(dc) = parent_counts[b].checked_sub(built_counts[b]) else {
            return SubtractionStatus::NeedsRecompute;
        };
        out_counts[b] = dc;
        let off = b * c_channels;
        if dc == 0 {
            out_sums[off..off + c_channels].fill(0.0);
        } else {
            for c in 0..c_channels {
                let p = parent_sums[off + c];
                let s = built_sums[off + c];
                let d = p - s;
                if check_channel_cancellation_f64(p, s, d) {
                    return SubtractionStatus::NeedsRecompute;
                }
                out_sums[off + c] = d;
            }
        }
    }
    SubtractionStatus::Exact
}

fn subtract_channel_histograms_in_place_scalar(
    parent_in_out_sums: &mut [f64],
    parent_in_out_counts: &mut [u32],
    built_sums: &[f64],
    built_counts: &[u32],
    nb: usize,
    c_channels: usize,
) -> SubtractionStatus {
    for b in 0..nb {
        let Some(dc) = parent_in_out_counts[b].checked_sub(built_counts[b]) else {
            return SubtractionStatus::NeedsRecompute;
        };
        parent_in_out_counts[b] = dc;
        let off = b * c_channels;
        if dc == 0 {
            parent_in_out_sums[off..off + c_channels].fill(0.0);
        } else {
            for c in 0..c_channels {
                let p = parent_in_out_sums[off + c];
                let s = built_sums[off + c];
                let d = p - s;
                if check_channel_cancellation_f64(p, s, d) {
                    return SubtractionStatus::NeedsRecompute;
                }
                parent_in_out_sums[off + c] = d;
            }
        }
    }
    SubtractionStatus::Exact
}

#[allow(clippy::too_many_arguments)]
fn build_channel_column_histogram_contiguous_scalar<S: ChannelSample>(
    col: &FeatureColumn,
    meta: &FeatureColumnMeta,
    row_range: Range<usize>,
    ordered_channels: &[S],
    c_channels: usize,
    node_sums: &[f64],
    reconstruct_sparse_mfb: bool,
    out_sums: &mut [f64],
    out_counts: &mut [u32],
) -> Result<()> {
    const CTX: &str = "build_channel_column_histogram_contiguous";
    let nb = usize::from(meta.num_bins);
    out_sums[..nb * c_channels].fill(0.0);
    out_counts[..nb].fill(0);
    let len = row_range.len();
    if len == 0 {
        return Ok(());
    }
    let start = row_range.start;
    let end = row_range.end;

    match col {
        FeatureColumn::Trivial { .. } => {
            out_counts[0] = len as u32;
            if reconstruct_sparse_mfb {
                out_sums[..c_channels].copy_from_slice(&node_sums[..c_channels]);
            } else {
                for pos in 0..len {
                    accum_channel_row_scalar(
                        out_sums,
                        0,
                        ordered_channels,
                        pos * c_channels,
                        c_channels,
                    );
                }
            }
        }
        FeatureColumn::DenseU4 { packed_bins, .. } => {
            for pos in 0..len {
                let b = usize::from(unpack_u4_nibble(packed_bins, start + pos));
                if b >= nb {
                    return Err(invalid_bin_error(CTX, pos, b as u16, meta.num_bins));
                }
                out_counts[b] += 1;
                accum_channel_row_scalar(
                    out_sums,
                    b * c_channels,
                    ordered_channels,
                    pos * c_channels,
                    c_channels,
                );
            }
        }
        FeatureColumn::DenseU8 { bins } => {
            for (pos, &b_u8) in bins[start..end].iter().enumerate() {
                let b = usize::from(b_u8);
                if b >= nb {
                    return Err(invalid_bin_error(CTX, pos, u16::from(b_u8), meta.num_bins));
                }
                out_counts[b] += 1;
                accum_channel_row_scalar(
                    out_sums,
                    b * c_channels,
                    ordered_channels,
                    pos * c_channels,
                    c_channels,
                );
            }
        }
        FeatureColumn::DenseU16 { bins } => {
            for (pos, &b_u16) in bins[start..end].iter().enumerate() {
                let b = usize::from(b_u16);
                if b >= nb {
                    return Err(invalid_bin_error(CTX, pos, b_u16, meta.num_bins));
                }
                out_counts[b] += 1;
                accum_channel_row_scalar(
                    out_sums,
                    b * c_channels,
                    ordered_channels,
                    pos * c_channels,
                    c_channels,
                );
            }
        }
        FeatureColumn::SparseU8 {
            row_indices,
            bins,
            most_freq_bin,
            ..
        } => {
            let mfb = usize::from(*most_freq_bin);
            if mfb >= nb {
                return Err(invalid_bin_error(
                    CTX,
                    0,
                    u16::from(*most_freq_bin),
                    meta.num_bins,
                ));
            }
            let sp_start = row_indices.partition_point(|&r| (r as usize) < start);
            let mut sp = sp_start;
            while sp < row_indices.len() {
                let r = row_indices[sp] as usize;
                if r >= end {
                    break;
                }
                let b = usize::from(bins[sp]);
                if b >= nb {
                    return Err(invalid_bin_error(CTX, r - start, b as u16, meta.num_bins));
                }
                let pos = r - start;
                out_counts[b] += 1;
                accum_channel_row_scalar(
                    out_sums,
                    b * c_channels,
                    ordered_channels,
                    pos * c_channels,
                    c_channels,
                );
                sp += 1;
            }
            if reconstruct_sparse_mfb
                && reconstruct_channel_most_freq_bin_scalar(
                    out_sums, out_counts, nb, mfb, c_channels, node_sums, len as u32,
                ) == SubtractionStatus::NeedsRecompute
            {
                let mfb_off = mfb * c_channels;
                out_sums[mfb_off..mfb_off + c_channels].fill(0.0);
                out_counts[mfb] = 0;
                let mut sp2 = sp_start;
                for pos in 0..len {
                    let r = start + pos;
                    while sp2 < row_indices.len() && (row_indices[sp2] as usize) < r {
                        sp2 += 1;
                    }
                    if sp2 < row_indices.len() && (row_indices[sp2] as usize) == r {
                        sp2 += 1;
                    } else {
                        out_counts[mfb] += 1;
                        accum_channel_row_scalar(
                            out_sums,
                            mfb_off,
                            ordered_channels,
                            pos * c_channels,
                            c_channels,
                        );
                    }
                }
            }
        }
        FeatureColumn::SparseU16 {
            row_indices,
            bins,
            most_freq_bin,
            ..
        } => {
            let mfb = usize::from(*most_freq_bin);
            if mfb >= nb {
                return Err(invalid_bin_error(CTX, 0, *most_freq_bin, meta.num_bins));
            }
            let sp_start = row_indices.partition_point(|&r| (r as usize) < start);
            let mut sp = sp_start;
            while sp < row_indices.len() {
                let r = row_indices[sp] as usize;
                if r >= end {
                    break;
                }
                let b = usize::from(bins[sp]);
                if b >= nb {
                    return Err(invalid_bin_error(CTX, r - start, b as u16, meta.num_bins));
                }
                let pos = r - start;
                out_counts[b] += 1;
                accum_channel_row_scalar(
                    out_sums,
                    b * c_channels,
                    ordered_channels,
                    pos * c_channels,
                    c_channels,
                );
                sp += 1;
            }
            if reconstruct_sparse_mfb
                && reconstruct_channel_most_freq_bin_scalar(
                    out_sums, out_counts, nb, mfb, c_channels, node_sums, len as u32,
                ) == SubtractionStatus::NeedsRecompute
            {
                let mfb_off = mfb * c_channels;
                out_sums[mfb_off..mfb_off + c_channels].fill(0.0);
                out_counts[mfb] = 0;
                let mut sp2 = sp_start;
                for pos in 0..len {
                    let r = start + pos;
                    while sp2 < row_indices.len() && (row_indices[sp2] as usize) < r {
                        sp2 += 1;
                    }
                    if sp2 < row_indices.len() && (row_indices[sp2] as usize) == r {
                        sp2 += 1;
                    } else {
                        out_counts[mfb] += 1;
                        accum_channel_row_scalar(
                            out_sums,
                            mfb_off,
                            ordered_channels,
                            pos * c_channels,
                            c_channels,
                        );
                    }
                }
            }
        }
    }
    Ok(())
}

#[allow(clippy::too_many_arguments)]
fn build_channel_column_histogram_indexed_scalar<S: ChannelSample>(
    col: &FeatureColumn,
    meta: &FeatureColumnMeta,
    indices: &[u32],
    indices_sorted: bool,
    ordered_channels: &[S],
    c_channels: usize,
    node_sums: &[f64],
    reconstruct_sparse_mfb: bool,
    out_sums: &mut [f64],
    out_counts: &mut [u32],
) -> Result<()> {
    const CTX: &str = "build_channel_column_histogram_indexed";
    let nb = usize::from(meta.num_bins);
    out_sums[..nb * c_channels].fill(0.0);
    out_counts[..nb].fill(0);
    let len = indices.len();
    if len == 0 {
        return Ok(());
    }
    let num_rows = col.num_rows();

    match col {
        FeatureColumn::Trivial { .. } => {
            for &r_u32 in indices {
                if (r_u32 as usize) >= num_rows {
                    return Err(oob_row_error(CTX, r_u32, num_rows));
                }
            }
            out_counts[0] = len as u32;
            if reconstruct_sparse_mfb {
                out_sums[..c_channels].copy_from_slice(&node_sums[..c_channels]);
            } else {
                for pos in 0..len {
                    accum_channel_row_scalar(
                        out_sums,
                        0,
                        ordered_channels,
                        pos * c_channels,
                        c_channels,
                    );
                }
            }
        }
        FeatureColumn::DenseU4 { packed_bins, .. } => {
            for (pos, &r_u32) in indices.iter().enumerate() {
                let r = r_u32 as usize;
                if r >= num_rows {
                    return Err(oob_row_error(CTX, r_u32, num_rows));
                }
                let b = usize::from(unpack_u4_nibble(packed_bins, r));
                if b >= nb {
                    return Err(invalid_bin_error(CTX, pos, b as u16, meta.num_bins));
                }
                out_counts[b] += 1;
                accum_channel_row_scalar(
                    out_sums,
                    b * c_channels,
                    ordered_channels,
                    pos * c_channels,
                    c_channels,
                );
            }
        }
        FeatureColumn::DenseU8 { bins } => {
            for (pos, &r_u32) in indices.iter().enumerate() {
                let r = r_u32 as usize;
                if r >= num_rows {
                    return Err(oob_row_error(CTX, r_u32, num_rows));
                }
                let b = usize::from(bins[r]);
                if b >= nb {
                    return Err(invalid_bin_error(CTX, pos, b as u16, meta.num_bins));
                }
                out_counts[b] += 1;
                accum_channel_row_scalar(
                    out_sums,
                    b * c_channels,
                    ordered_channels,
                    pos * c_channels,
                    c_channels,
                );
            }
        }
        FeatureColumn::DenseU16 { bins } => {
            for (pos, &r_u32) in indices.iter().enumerate() {
                let r = r_u32 as usize;
                if r >= num_rows {
                    return Err(oob_row_error(CTX, r_u32, num_rows));
                }
                let b = usize::from(bins[r]);
                if b >= nb {
                    return Err(invalid_bin_error(CTX, pos, b as u16, meta.num_bins));
                }
                out_counts[b] += 1;
                accum_channel_row_scalar(
                    out_sums,
                    b * c_channels,
                    ordered_channels,
                    pos * c_channels,
                    c_channels,
                );
            }
        }
        FeatureColumn::SparseU8 {
            row_indices,
            bins,
            most_freq_bin,
            ..
        } => {
            let mfb = usize::from(*most_freq_bin);
            if mfb >= nb {
                return Err(invalid_bin_error(
                    CTX,
                    0,
                    u16::from(*most_freq_bin),
                    meta.num_bins,
                ));
            }
            if indices_sorted {
                let first_r = indices[0] as usize;
                let mut sp = row_indices.partition_point(|&sr| (sr as usize) < first_r);
                for (pos, &r_u32) in indices.iter().enumerate() {
                    let r = r_u32 as usize;
                    if r >= num_rows {
                        return Err(oob_row_error(CTX, r_u32, num_rows));
                    }
                    if sp < row_indices.len() && (row_indices[sp] as usize) < r {
                        let next = sp + 1;
                        if next < row_indices.len() && (row_indices[next] as usize) < r {
                            sp += row_indices[sp..].partition_point(|&sr| (sr as usize) < r);
                        } else {
                            sp = next;
                        }
                    }
                    if sp < row_indices.len() && (row_indices[sp] as usize) == r {
                        let val = usize::from(bins[sp]);
                        if val >= nb {
                            return Err(invalid_bin_error(CTX, pos, val as u16, meta.num_bins));
                        }
                        out_counts[val] += 1;
                        accum_channel_row_scalar(
                            out_sums,
                            val * c_channels,
                            ordered_channels,
                            pos * c_channels,
                            c_channels,
                        );
                    }
                }
            } else {
                for (pos, &r_u32) in indices.iter().enumerate() {
                    if (r_u32 as usize) >= num_rows {
                        return Err(oob_row_error(CTX, r_u32, num_rows));
                    }
                    if let Ok(sp) = row_indices.binary_search(&r_u32) {
                        let val = usize::from(bins[sp]);
                        if val >= nb {
                            return Err(invalid_bin_error(CTX, pos, val as u16, meta.num_bins));
                        }
                        out_counts[val] += 1;
                        accum_channel_row_scalar(
                            out_sums,
                            val * c_channels,
                            ordered_channels,
                            pos * c_channels,
                            c_channels,
                        );
                    }
                }
            }
            if reconstruct_sparse_mfb
                && reconstruct_channel_most_freq_bin_scalar(
                    out_sums, out_counts, nb, mfb, c_channels, node_sums, len as u32,
                ) == SubtractionStatus::NeedsRecompute
            {
                let mfb_off = mfb * c_channels;
                out_sums[mfb_off..mfb_off + c_channels].fill(0.0);
                out_counts[mfb] = 0;
                if indices_sorted {
                    let first_r = indices[0] as usize;
                    let mut sp = row_indices.partition_point(|&sr| (sr as usize) < first_r);
                    for (pos, &r_u32) in indices.iter().enumerate() {
                        let r = r_u32 as usize;
                        if sp < row_indices.len() && (row_indices[sp] as usize) < r {
                            let next = sp + 1;
                            if next < row_indices.len() && (row_indices[next] as usize) < r {
                                sp += row_indices[sp..].partition_point(|&sr| (sr as usize) < r);
                            } else {
                                sp = next;
                            }
                        }
                        if !(sp < row_indices.len() && (row_indices[sp] as usize) == r) {
                            out_counts[mfb] += 1;
                            accum_channel_row_scalar(
                                out_sums,
                                mfb_off,
                                ordered_channels,
                                pos * c_channels,
                                c_channels,
                            );
                        }
                    }
                } else {
                    for (pos, &r_u32) in indices.iter().enumerate() {
                        if row_indices.binary_search(&r_u32).is_err() {
                            out_counts[mfb] += 1;
                            accum_channel_row_scalar(
                                out_sums,
                                mfb_off,
                                ordered_channels,
                                pos * c_channels,
                                c_channels,
                            );
                        }
                    }
                }
            }
        }
        FeatureColumn::SparseU16 {
            row_indices,
            bins,
            most_freq_bin,
            ..
        } => {
            let mfb = usize::from(*most_freq_bin);
            if mfb >= nb {
                return Err(invalid_bin_error(CTX, 0, *most_freq_bin, meta.num_bins));
            }
            if indices_sorted {
                let first_r = indices[0] as usize;
                let mut sp = row_indices.partition_point(|&sr| (sr as usize) < first_r);
                for (pos, &r_u32) in indices.iter().enumerate() {
                    let r = r_u32 as usize;
                    if r >= num_rows {
                        return Err(oob_row_error(CTX, r_u32, num_rows));
                    }
                    if sp < row_indices.len() && (row_indices[sp] as usize) < r {
                        let next = sp + 1;
                        if next < row_indices.len() && (row_indices[next] as usize) < r {
                            sp += row_indices[sp..].partition_point(|&sr| (sr as usize) < r);
                        } else {
                            sp = next;
                        }
                    }
                    if sp < row_indices.len() && (row_indices[sp] as usize) == r {
                        let val = usize::from(bins[sp]);
                        if val >= nb {
                            return Err(invalid_bin_error(CTX, pos, val as u16, meta.num_bins));
                        }
                        out_counts[val] += 1;
                        accum_channel_row_scalar(
                            out_sums,
                            val * c_channels,
                            ordered_channels,
                            pos * c_channels,
                            c_channels,
                        );
                    }
                }
            } else {
                for (pos, &r_u32) in indices.iter().enumerate() {
                    if (r_u32 as usize) >= num_rows {
                        return Err(oob_row_error(CTX, r_u32, num_rows));
                    }
                    if let Ok(sp) = row_indices.binary_search(&r_u32) {
                        let val = usize::from(bins[sp]);
                        if val >= nb {
                            return Err(invalid_bin_error(CTX, pos, val as u16, meta.num_bins));
                        }
                        out_counts[val] += 1;
                        accum_channel_row_scalar(
                            out_sums,
                            val * c_channels,
                            ordered_channels,
                            pos * c_channels,
                            c_channels,
                        );
                    }
                }
            }
            if reconstruct_sparse_mfb
                && reconstruct_channel_most_freq_bin_scalar(
                    out_sums, out_counts, nb, mfb, c_channels, node_sums, len as u32,
                ) == SubtractionStatus::NeedsRecompute
            {
                let mfb_off = mfb * c_channels;
                out_sums[mfb_off..mfb_off + c_channels].fill(0.0);
                out_counts[mfb] = 0;
                if indices_sorted {
                    let first_r = indices[0] as usize;
                    let mut sp = row_indices.partition_point(|&sr| (sr as usize) < first_r);
                    for (pos, &r_u32) in indices.iter().enumerate() {
                        let r = r_u32 as usize;
                        if sp < row_indices.len() && (row_indices[sp] as usize) < r {
                            let next = sp + 1;
                            if next < row_indices.len() && (row_indices[next] as usize) < r {
                                sp += row_indices[sp..].partition_point(|&sr| (sr as usize) < r);
                            } else {
                                sp = next;
                            }
                        }
                        if !(sp < row_indices.len() && (row_indices[sp] as usize) == r) {
                            out_counts[mfb] += 1;
                            accum_channel_row_scalar(
                                out_sums,
                                mfb_off,
                                ordered_channels,
                                pos * c_channels,
                                c_channels,
                            );
                        }
                    }
                } else {
                    for (pos, &r_u32) in indices.iter().enumerate() {
                        if row_indices.binary_search(&r_u32).is_err() {
                            out_counts[mfb] += 1;
                            accum_channel_row_scalar(
                                out_sums,
                                mfb_off,
                                ordered_channels,
                                pos * c_channels,
                                c_channels,
                            );
                        }
                    }
                }
            }
        }
    }
    Ok(())
}

#[allow(clippy::too_many_arguments)]
fn accum_channel_bundle_raw_contiguous_scalar<S: ChannelSample>(
    col: &BundledColumn,
    row_range: Range<usize>,
    ordered_channels: &[S],
    c_channels: usize,
    lut: &ChannelEffectiveLut<'_>,
    slot_len: usize,
    group_sums: &mut [f64],
    group_counts: &mut [u32],
    zero_output: bool,
) -> Result<()> {
    const CTX: &str = "accum_channel_bundle_raw_contiguous";
    if zero_output {
        group_sums[..slot_len * c_channels].fill(0.0);
        group_counts[..slot_len].fill(0);
    }
    let len = row_range.len();
    if len == 0 {
        return Ok(());
    }
    let start = row_range.start;
    let end = row_range.end;

    let mut scatter_bb = |bb: usize, pos: usize| -> Result<()> {
        let rel_u32 = lut.resolve(CTX, bb)?;
        if rel_u32 != INACTIVE_BUNDLE_BIN_SLOT {
            let rel = rel_u32 as usize;
            if rel >= slot_len {
                return Err(ArborError::InvalidData {
                    context: CTX,
                    reason: format!("bundle lut slot {rel} out of bounds for slot_len={slot_len}"),
                });
            }
            group_counts[rel] += 1;
            accum_channel_row_scalar(
                group_sums,
                rel * c_channels,
                ordered_channels,
                pos * c_channels,
                c_channels,
            );
        }
        Ok(())
    };

    match col {
        BundledColumn::DenseU8 { bins } => {
            for (pos, &bb) in bins[start..end].iter().enumerate() {
                scatter_bb(usize::from(bb), pos)?;
            }
        }
        BundledColumn::DenseU16 { bins } => {
            for (pos, &bb) in bins[start..end].iter().enumerate() {
                scatter_bb(usize::from(bb), pos)?;
            }
        }
        BundledColumn::SparseU8 {
            row_indices, bins, ..
        } => {
            let mut sp = row_indices.partition_point(|&r| (r as usize) < start);
            while sp < row_indices.len() {
                let r = row_indices[sp] as usize;
                if r >= end {
                    break;
                }
                scatter_bb(usize::from(bins[sp]), r - start)?;
                sp += 1;
            }
        }
        BundledColumn::SparseU16 {
            row_indices, bins, ..
        } => {
            let mut sp = row_indices.partition_point(|&r| (r as usize) < start);
            while sp < row_indices.len() {
                let r = row_indices[sp] as usize;
                if r >= end {
                    break;
                }
                scatter_bb(usize::from(bins[sp]), r - start)?;
                sp += 1;
            }
        }
    }
    Ok(())
}

#[allow(clippy::too_many_arguments)]
fn accum_channel_bundle_raw_indexed_scalar<S: ChannelSample>(
    col: &BundledColumn,
    indices: &[u32],
    indices_sorted: bool,
    ordered_channels: &[S],
    c_channels: usize,
    lut: &ChannelEffectiveLut<'_>,
    slot_len: usize,
    group_sums: &mut [f64],
    group_counts: &mut [u32],
    zero_output: bool,
) -> Result<()> {
    const CTX: &str = "accum_channel_bundle_raw_indexed";
    if zero_output {
        group_sums[..slot_len * c_channels].fill(0.0);
        group_counts[..slot_len].fill(0);
    }
    if indices.is_empty() {
        return Ok(());
    }
    let num_rows = col.num_rows();

    let mut scatter_bb = |bb: usize, pos: usize| -> Result<()> {
        let rel_u32 = lut.resolve(CTX, bb)?;
        if rel_u32 != INACTIVE_BUNDLE_BIN_SLOT {
            let rel = rel_u32 as usize;
            if rel >= slot_len {
                return Err(ArborError::InvalidData {
                    context: CTX,
                    reason: format!("bundle lut slot {rel} out of bounds for slot_len={slot_len}"),
                });
            }
            group_counts[rel] += 1;
            accum_channel_row_scalar(
                group_sums,
                rel * c_channels,
                ordered_channels,
                pos * c_channels,
                c_channels,
            );
        }
        Ok(())
    };

    match col {
        BundledColumn::DenseU8 { bins } => {
            for (pos, &r_u32) in indices.iter().enumerate() {
                let r = r_u32 as usize;
                if r >= num_rows {
                    return Err(oob_row_error(CTX, r_u32, num_rows));
                }
                scatter_bb(usize::from(bins[r]), pos)?;
            }
        }
        BundledColumn::DenseU16 { bins } => {
            for (pos, &r_u32) in indices.iter().enumerate() {
                let r = r_u32 as usize;
                if r >= num_rows {
                    return Err(oob_row_error(CTX, r_u32, num_rows));
                }
                scatter_bb(usize::from(bins[r]), pos)?;
            }
        }
        BundledColumn::SparseU8 {
            row_indices, bins, ..
        } => {
            if indices_sorted {
                let first_r = indices[0] as usize;
                let mut sp = row_indices.partition_point(|&sr| (sr as usize) < first_r);
                for (pos, &r_u32) in indices.iter().enumerate() {
                    let r = r_u32 as usize;
                    if r >= num_rows {
                        return Err(oob_row_error(CTX, r_u32, num_rows));
                    }
                    if sp < row_indices.len() && (row_indices[sp] as usize) < r {
                        let next = sp + 1;
                        if next < row_indices.len() && (row_indices[next] as usize) < r {
                            sp += row_indices[sp..].partition_point(|&sr| (sr as usize) < r);
                        } else {
                            sp = next;
                        }
                    }
                    if sp < row_indices.len() && (row_indices[sp] as usize) == r {
                        scatter_bb(usize::from(bins[sp]), pos)?;
                    }
                }
            } else {
                for (pos, &r_u32) in indices.iter().enumerate() {
                    if (r_u32 as usize) >= num_rows {
                        return Err(oob_row_error(CTX, r_u32, num_rows));
                    }
                    if let Ok(sp) = row_indices.binary_search(&r_u32) {
                        scatter_bb(usize::from(bins[sp]), pos)?;
                    }
                }
            }
        }
        BundledColumn::SparseU16 {
            row_indices, bins, ..
        } => {
            if indices_sorted {
                let first_r = indices[0] as usize;
                let mut sp = row_indices.partition_point(|&sr| (sr as usize) < first_r);
                for (pos, &r_u32) in indices.iter().enumerate() {
                    let r = r_u32 as usize;
                    if r >= num_rows {
                        return Err(oob_row_error(CTX, r_u32, num_rows));
                    }
                    if sp < row_indices.len() && (row_indices[sp] as usize) < r {
                        let next = sp + 1;
                        if next < row_indices.len() && (row_indices[next] as usize) < r {
                            sp += row_indices[sp..].partition_point(|&sr| (sr as usize) < r);
                        } else {
                            sp = next;
                        }
                    }
                    if sp < row_indices.len() && (row_indices[sp] as usize) == r {
                        scatter_bb(usize::from(bins[sp]), pos)?;
                    }
                }
            } else {
                for (pos, &r_u32) in indices.iter().enumerate() {
                    if (r_u32 as usize) >= num_rows {
                        return Err(oob_row_error(CTX, r_u32, num_rows));
                    }
                    if let Ok(sp) = row_indices.binary_search(&r_u32) {
                        scatter_bb(usize::from(bins[sp]), pos)?;
                    }
                }
            }
        }
    }
    Ok(())
}

/// Targeted MFB-only exact recompute for one bundled sub-feature over contiguous `row_range`
/// (preserving ascending-row `f64` addition order).
#[allow(clippy::too_many_arguments)]
fn recompute_bundle_sub_mfb_contiguous<S: ChannelSample>(
    col: &BundledColumn,
    sub: &EfbSubFeature,
    row_range: Range<usize>,
    ordered_channels: &[S],
    c_channels: usize,
    mfb_sums: &mut [f64],
    mfb_count: &mut u32,
) {
    mfb_sums[..c_channels].fill(0.0);
    *mfb_count = 0;
    let start = row_range.start;
    let end = row_range.end;
    let len = end - start;
    let lo_eb = sub.bin_offset;
    let hi_eb = sub.bin_offset + sub.span();

    match col {
        BundledColumn::DenseU8 { bins } => {
            for (pos, &eb_u8) in bins[start..end].iter().enumerate() {
                let eb = u16::from(eb_u8);
                if eb < lo_eb || eb >= hi_eb {
                    *mfb_count += 1;
                    accum_channel_row_scalar(
                        mfb_sums,
                        0,
                        ordered_channels,
                        pos * c_channels,
                        c_channels,
                    );
                }
            }
        }
        BundledColumn::DenseU16 { bins } => {
            for (pos, &eb) in bins[start..end].iter().enumerate() {
                if eb < lo_eb || eb >= hi_eb {
                    *mfb_count += 1;
                    accum_channel_row_scalar(
                        mfb_sums,
                        0,
                        ordered_channels,
                        pos * c_channels,
                        c_channels,
                    );
                }
            }
        }
        BundledColumn::SparseU8 {
            row_indices, bins, ..
        } => {
            let mut sp = row_indices.partition_point(|&r| (r as usize) < start);
            for pos in 0..len {
                let r = start + pos;
                while sp < row_indices.len() && (row_indices[sp] as usize) < r {
                    sp += 1;
                }
                let eb = if sp < row_indices.len() && (row_indices[sp] as usize) == r {
                    let v = u16::from(bins[sp]);
                    sp += 1;
                    v
                } else {
                    0
                };
                if eb < lo_eb || eb >= hi_eb {
                    *mfb_count += 1;
                    accum_channel_row_scalar(
                        mfb_sums,
                        0,
                        ordered_channels,
                        pos * c_channels,
                        c_channels,
                    );
                }
            }
        }
        BundledColumn::SparseU16 {
            row_indices, bins, ..
        } => {
            let mut sp = row_indices.partition_point(|&r| (r as usize) < start);
            for pos in 0..len {
                let r = start + pos;
                while sp < row_indices.len() && (row_indices[sp] as usize) < r {
                    sp += 1;
                }
                let eb = if sp < row_indices.len() && (row_indices[sp] as usize) == r {
                    let v = bins[sp];
                    sp += 1;
                    v
                } else {
                    0
                };
                if eb < lo_eb || eb >= hi_eb {
                    *mfb_count += 1;
                    accum_channel_row_scalar(
                        mfb_sums,
                        0,
                        ordered_channels,
                        pos * c_channels,
                        c_channels,
                    );
                }
            }
        }
    }
}

/// Targeted MFB-only exact recompute for one bundled sub-feature over `indices`
/// (duplicate-row safe, preserving ascending-position `f64` addition order).
#[allow(clippy::too_many_arguments)]
fn recompute_bundle_sub_mfb_indexed<S: ChannelSample>(
    col: &BundledColumn,
    sub: &EfbSubFeature,
    indices: &[u32],
    indices_sorted: bool,
    ordered_channels: &[S],
    c_channels: usize,
    mfb_sums: &mut [f64],
    mfb_count: &mut u32,
) {
    mfb_sums[..c_channels].fill(0.0);
    *mfb_count = 0;
    if indices.is_empty() {
        return;
    }
    let lo_eb = sub.bin_offset;
    let hi_eb = sub.bin_offset + sub.span();

    match col {
        BundledColumn::DenseU8 { bins } => {
            for (pos, &r_u32) in indices.iter().enumerate() {
                let eb = u16::from(bins[r_u32 as usize]);
                if eb < lo_eb || eb >= hi_eb {
                    *mfb_count += 1;
                    accum_channel_row_scalar(
                        mfb_sums,
                        0,
                        ordered_channels,
                        pos * c_channels,
                        c_channels,
                    );
                }
            }
        }
        BundledColumn::DenseU16 { bins } => {
            for (pos, &r_u32) in indices.iter().enumerate() {
                let eb = bins[r_u32 as usize];
                if eb < lo_eb || eb >= hi_eb {
                    *mfb_count += 1;
                    accum_channel_row_scalar(
                        mfb_sums,
                        0,
                        ordered_channels,
                        pos * c_channels,
                        c_channels,
                    );
                }
            }
        }
        BundledColumn::SparseU8 {
            row_indices, bins, ..
        } => {
            if indices_sorted {
                let first_r = indices[0] as usize;
                let mut sp = row_indices.partition_point(|&sr| (sr as usize) < first_r);
                for (pos, &r_u32) in indices.iter().enumerate() {
                    let r = r_u32 as usize;
                    if sp < row_indices.len() && (row_indices[sp] as usize) < r {
                        let next = sp + 1;
                        if next < row_indices.len() && (row_indices[next] as usize) < r {
                            sp += row_indices[sp..].partition_point(|&sr| (sr as usize) < r);
                        } else {
                            sp = next;
                        }
                    }
                    let eb = if sp < row_indices.len() && (row_indices[sp] as usize) == r {
                        u16::from(bins[sp])
                    } else {
                        0
                    };
                    if eb < lo_eb || eb >= hi_eb {
                        *mfb_count += 1;
                        accum_channel_row_scalar(
                            mfb_sums,
                            0,
                            ordered_channels,
                            pos * c_channels,
                            c_channels,
                        );
                    }
                }
            } else {
                for (pos, &r_u32) in indices.iter().enumerate() {
                    let eb = match row_indices.binary_search(&r_u32) {
                        Ok(sp) => u16::from(bins[sp]),
                        Err(_) => 0,
                    };
                    if eb < lo_eb || eb >= hi_eb {
                        *mfb_count += 1;
                        accum_channel_row_scalar(
                            mfb_sums,
                            0,
                            ordered_channels,
                            pos * c_channels,
                            c_channels,
                        );
                    }
                }
            }
        }
        BundledColumn::SparseU16 {
            row_indices, bins, ..
        } => {
            if indices_sorted {
                let first_r = indices[0] as usize;
                let mut sp = row_indices.partition_point(|&sr| (sr as usize) < first_r);
                for (pos, &r_u32) in indices.iter().enumerate() {
                    let r = r_u32 as usize;
                    if sp < row_indices.len() && (row_indices[sp] as usize) < r {
                        let next = sp + 1;
                        if next < row_indices.len() && (row_indices[next] as usize) < r {
                            sp += row_indices[sp..].partition_point(|&sr| (sr as usize) < r);
                        } else {
                            sp = next;
                        }
                    }
                    let eb = if sp < row_indices.len() && (row_indices[sp] as usize) == r {
                        bins[sp]
                    } else {
                        0
                    };
                    if eb < lo_eb || eb >= hi_eb {
                        *mfb_count += 1;
                        accum_channel_row_scalar(
                            mfb_sums,
                            0,
                            ordered_channels,
                            pos * c_channels,
                            c_channels,
                        );
                    }
                }
            } else {
                for (pos, &r_u32) in indices.iter().enumerate() {
                    let eb = match row_indices.binary_search(&r_u32) {
                        Ok(sp) => bins[sp],
                        Err(_) => 0,
                    };
                    if eb < lo_eb || eb >= hi_eb {
                        *mfb_count += 1;
                        accum_channel_row_scalar(
                            mfb_sums,
                            0,
                            ordered_channels,
                            pos * c_channels,
                            c_channels,
                        );
                    }
                }
            }
        }
    }
}

// ---- Scalar Reference 27B Sufficient-Statistic Accumulators (0-ULP 8-Lane Oracle) ----

fn accumulate_indexed_sums_f64_scalar(
    rows: &[u32],
    values: &[f64],
    weights: Option<&[f64]>,
) -> (f64, f64) {
    let m = rows.len();
    let main_end = m & !7;
    if let Some(w) = weights {
        let mut acc_w = [0.0_f64; 8];
        let mut acc_wy = [0.0_f64; 8];
        let mut base = 0usize;
        while base < main_end {
            for l in 0..8 {
                let r = rows[base + l] as usize;
                let wi = w[r];
                let prod = wi * values[r];
                acc_w[l] += wi;
                acc_wy[l] += prod;
            }
            base += 8;
        }
        let mut sum_w = reduce_8_f64_scalar(acc_w);
        let mut sum_wy = reduce_8_f64_scalar(acc_wy);
        for &r_u32 in &rows[main_end..m] {
            let r = r_u32 as usize;
            let wi = w[r];
            let prod = wi * values[r];
            sum_w += wi;
            sum_wy += prod;
        }
        (sum_w, sum_wy)
    } else {
        let mut acc_wy = [0.0_f64; 8];
        let mut base = 0usize;
        while base < main_end {
            for l in 0..8 {
                let r = rows[base + l] as usize;
                acc_wy[l] += values[r];
            }
            base += 8;
        }
        let mut sum_wy = reduce_8_f64_scalar(acc_wy);
        for &r_u32 in &rows[main_end..m] {
            sum_wy += values[r_u32 as usize];
        }
        (f64::from(m as u32), sum_wy)
    }
}

#[allow(clippy::too_many_arguments)]
fn accumulate_split_stats_f64_scalar(
    rows: &[u32],
    values: &[f64],
    weights: Option<&[f64]>,
    column: PartitionColumn<'_>,
    decision: SplitDecision<'_>,
    lut: &[u64; 4],
    part_backend: ResolvedPartitionBackend,
) -> Result<SplitSufficientStatsF64> {
    let m = rows.len();
    let num_rows = column.num_rows();
    let mut left_count = 0u32;
    let mut left_wy = [0.0_f64; 8];
    let mut right_wy = [0.0_f64; 8];
    let mut left_w = [0.0_f64; 8];
    let mut right_w = [0.0_f64; 8];
    let mut tail_left_bits = [0u64; 8];
    let mut tail_offset_in_block = 0usize;
    let mut tail_rows: &[u32] = &[];

    for chunk in rows.chunks(DECISION_BLOCK_ROWS) {
        let (left_bits, block_left_u16) =
            eval_block_dispatch(chunk, column, decision, lut, part_backend)
                .map_err(|e| e.into_arbor_error(num_rows))?;
        left_count += u32::from(block_left_u16);

        let chunk_main = chunk.len() & !7;
        let steps = chunk_main >> 3;
        if let Some(w) = weights {
            for step in 0..steps {
                let left_mask = ((left_bits[step >> 3] >> ((step & 7) << 3)) & 0xFF) as u8;
                let base = step << 3;
                for l in 0..8 {
                    let r = chunk[base + l] as usize;
                    let wi = w[r];
                    let prod = wi * values[r];
                    if ((left_mask >> l) & 1) != 0 {
                        left_w[l] += wi;
                        left_wy[l] += prod;
                    } else {
                        right_w[l] += wi;
                        right_wy[l] += prod;
                    }
                }
            }
        } else {
            for step in 0..steps {
                let left_mask = ((left_bits[step >> 3] >> ((step & 7) << 3)) & 0xFF) as u8;
                let base = step << 3;
                for l in 0..8 {
                    let r = chunk[base + l] as usize;
                    let v = values[r];
                    if ((left_mask >> l) & 1) != 0 {
                        left_wy[l] += v;
                    } else {
                        right_wy[l] += v;
                    }
                }
            }
        }
        if chunk_main < chunk.len() {
            tail_left_bits = left_bits;
            tail_offset_in_block = chunk_main;
            tail_rows = &chunk[chunk_main..];
        }
    }

    let mut l_sum_wy = reduce_8_f64_scalar(left_wy);
    let mut r_sum_wy = reduce_8_f64_scalar(right_wy);
    let right_count = (m as u32) - left_count;

    let (mut l_sum_w, mut r_sum_w) = if weights.is_some() {
        (reduce_8_f64_scalar(left_w), reduce_8_f64_scalar(right_w))
    } else {
        (f64::from(left_count), f64::from(right_count))
    };

    if let Some(w) = weights {
        for (i, &r_u32) in tail_rows.iter().enumerate() {
            let bit_pos = tail_offset_in_block + i;
            let go_left = ((tail_left_bits[bit_pos >> 6] >> (bit_pos & 63)) & 1) != 0;
            let r = r_u32 as usize;
            let wi = w[r];
            let prod = wi * values[r];
            if go_left {
                l_sum_w += wi;
                l_sum_wy += prod;
            } else {
                r_sum_w += wi;
                r_sum_wy += prod;
            }
        }
    } else {
        for (i, &r_u32) in tail_rows.iter().enumerate() {
            let bit_pos = tail_offset_in_block + i;
            let go_left = ((tail_left_bits[bit_pos >> 6] >> (bit_pos & 63)) & 1) != 0;
            let v = values[r_u32 as usize];
            if go_left {
                l_sum_wy += v;
            } else {
                r_sum_wy += v;
            }
        }
    }

    Ok(SplitSufficientStatsF64 {
        left_count,
        left_sum_w: l_sum_w,
        left_sum_wy: l_sum_wy,
        right_count,
        right_sum_w: r_sum_w,
        right_sum_wy: r_sum_wy,
    })
}

fn accumulate_leaf_stats_by_id_f64_scalar(
    leaf_ids: &[u32],
    values: &[f64],
    weights: Option<&[f64]>,
    num_leaves: usize,
    out_counts: &mut [u32],
    out_sum_w: &mut [f64],
    out_sum_wy: &mut [f64],
) {
    out_counts[..num_leaves].fill(0);
    out_sum_w[..num_leaves].fill(0.0);
    out_sum_wy[..num_leaves].fill(0.0);
    let m = leaf_ids.len();
    if let Some(w) = weights {
        for i in 0..m {
            let lid = leaf_ids[i] as usize;
            let wi = w[i];
            out_counts[lid] += 1;
            out_sum_w[lid] += wi;
            out_sum_wy[lid] += wi * values[i];
        }
    } else {
        for i in 0..m {
            let lid = leaf_ids[i] as usize;
            out_counts[lid] += 1;
            out_sum_wy[lid] += values[i];
        }
        for l in 0..num_leaves {
            out_sum_w[l] = f64::from(out_counts[l]);
        }
    }
}

// ============================================================================
// x86_64 AVX2 Kernels for General C-Channel Histograms & 27B Sufficient Stats
// ============================================================================

#[cfg(target_arch = "x86_64")]
mod channel_simd_avx2 {
    use core::arch::x86_64::{
        __m128d, __m128i, __m256d, __m256i, _CMP_LE_OQ, _CMP_LT_OQ, _mm_add_pd, _mm_add_sd,
        _mm_castsi128_ps, _mm_cvtps_pd, _mm_cvtsd_f64, _mm_loadl_epi64, _mm_loadu_pd, _mm_loadu_ps,
        _mm_loadu_si128, _mm_storeu_pd, _mm_unpackhi_pd, _mm256_add_epi32, _mm256_add_pd,
        _mm256_and_pd, _mm256_and_si256, _mm256_andnot_pd, _mm256_castpd256_pd128,
        _mm256_castsi256_pd, _mm256_cmp_pd, _mm256_cmpeq_epi64, _mm256_cvtepi32_pd,
        _mm256_cvtps_pd, _mm256_extractf128_pd, _mm256_i32gather_pd, _mm256_loadu_pd,
        _mm256_loadu_si256, _mm256_max_pd, _mm256_movemask_pd, _mm256_mul_pd, _mm256_set_epi64x,
        _mm256_set_pd, _mm256_set1_epi64x, _mm256_set1_pd, _mm256_setzero_pd, _mm256_storeu_pd,
        _mm256_storeu_si256, _mm256_sub_pd,
    };
    use core::ops::Range;

    use super::{
        CANCELLATION_RATIO_LIMIT, CHANNEL_HIST_L1D_TILE_F64, ChannelEffectiveLut,
        LEAF_STATS_TILE_LEN, SplitSufficientStatsF64, channel_tile_width,
        check_channel_cancellation_f64, count_overflow_error, invalid_bin_error, oob_row_error,
        should_tile_channels, unpack_u4_nibble,
    };
    use crate::dataset::{
        BundledColumn, FeatureColumn, FeatureColumnMeta, INACTIVE_BUNDLE_BIN_SLOT,
    };
    use crate::error::{ArborError, Result};
    use crate::kernels::histogram::SubtractionStatus;
    use crate::parallel::CacheLineAligned;
    use crate::partition::{
        DECISION_BLOCK_ROWS, PartitionColumn, ResolvedPartitionBackend, SplitDecision,
        eval_block_dispatch,
    };

    // ---- Single-Op Strict-Provenance Load/Store Helpers ----

    #[inline]
    #[target_feature(enable = "avx2")]
    #[allow(unsafe_code)]
    fn load_f64_2(slice: &[f64], off: usize) -> __m128d {
        let sub = &slice[off..off + 2];
        let ptr = sub.as_ptr();
        // SAFETY: `sub` spans 2 live initialized `f64`s (16B provenance); `_mm_loadu_pd`
        // requires no alignment beyond 1 byte.
        unsafe { _mm_loadu_pd(ptr) }
    }

    #[inline]
    #[target_feature(enable = "avx2")]
    #[allow(unsafe_code)]
    fn store_f64_2(slice: &mut [f64], off: usize, v: __m128d) {
        let sub = &mut slice[off..off + 2];
        let ptr = sub.as_mut_ptr();
        // SAFETY: `sub` spans 2 live writable `f64`s (16B provenance); `_mm_storeu_pd`
        // requires no alignment beyond 1 byte.
        unsafe { _mm_storeu_pd(ptr, v) };
    }

    #[inline]
    #[target_feature(enable = "avx2")]
    #[allow(unsafe_code)]
    fn load_f64_4(slice: &[f64], off: usize) -> __m256d {
        let sub = &slice[off..off + 4];
        let ptr = sub.as_ptr();
        // SAFETY: `sub` spans 4 live initialized `f64`s (32B provenance); `_mm256_loadu_pd`
        // requires no alignment beyond 1 byte.
        unsafe { _mm256_loadu_pd(ptr) }
    }

    #[inline]
    #[target_feature(enable = "avx2")]
    #[allow(unsafe_code)]
    fn store_f64_4(slice: &mut [f64], off: usize, v: __m256d) {
        let sub = &mut slice[off..off + 4];
        let ptr = sub.as_mut_ptr();
        // SAFETY: `sub` spans 4 live writable `f64`s (32B provenance); `_mm256_storeu_pd`
        // requires no alignment beyond 1 byte.
        unsafe { _mm256_storeu_pd(ptr, v) };
    }

    #[inline]
    #[target_feature(enable = "avx2")]
    #[allow(unsafe_code)]
    fn load_f32_2_widen(slice: &[f32], off: usize) -> __m128d {
        let sub = &slice[off..off + 2];
        let ptr = sub.as_ptr().cast::<__m128i>();
        // SAFETY: `sub` spans 2 live initialized `f32`s (8B provenance); `_mm_loadl_epi64`
        // reads strictly 8 bytes with no alignment requirement.
        let raw = unsafe { _mm_loadl_epi64(ptr) };
        _mm_cvtps_pd(_mm_castsi128_ps(raw))
    }

    #[inline]
    #[target_feature(enable = "avx2")]
    #[allow(unsafe_code)]
    fn load_f32_4_widen(slice: &[f32], off: usize) -> __m256d {
        let sub = &slice[off..off + 4];
        let ptr = sub.as_ptr();
        // SAFETY: `sub` spans 4 live initialized `f32`s (16B provenance); `_mm_loadu_ps`
        // reads strictly 16 bytes with no alignment requirement.
        let v = unsafe { _mm_loadu_ps(ptr) };
        _mm256_cvtps_pd(v)
    }

    #[inline]
    #[target_feature(enable = "avx2")]
    #[allow(unsafe_code)]
    fn load_u32_4(slice: &[u32], off: usize) -> __m128i {
        let sub = &slice[off..off + 4];
        let ptr = sub.as_ptr().cast::<__m128i>();
        // SAFETY: `sub` spans 4 live initialized `u32`s (16B provenance); `_mm_loadu_si128`
        // reads strictly 16 bytes with no alignment requirement.
        unsafe { _mm_loadu_si128(ptr) }
    }

    #[inline]
    #[target_feature(enable = "avx2")]
    #[allow(unsafe_code)]
    fn load_u32_8(slice: &[u32], off: usize) -> __m256i {
        let sub = &slice[off..off + 8];
        let ptr = sub.as_ptr().cast::<__m256i>();
        // SAFETY: `sub` spans 8 live initialized `u32`s (32B provenance); `_mm256_loadu_si256`
        // reads strictly 32 bytes with no alignment requirement.
        unsafe { _mm256_loadu_si256(ptr) }
    }

    #[inline]
    #[target_feature(enable = "avx2")]
    #[allow(unsafe_code)]
    fn store_u32_8(slice: &mut [u32], off: usize, v: __m256i) {
        let sub = &mut slice[off..off + 8];
        let ptr = sub.as_mut_ptr().cast::<__m256i>();
        // SAFETY: `sub` spans 8 live writable `u32`s (32B provenance); `_mm256_storeu_si256`
        // writes strictly 32 bytes with no alignment requirement.
        unsafe { _mm256_storeu_si256(ptr, v) };
    }

    /// Unmasked width-decomposed (`4 / 2 / 1`) `f64 += f64` row accumulation.
    #[inline]
    #[target_feature(enable = "avx2")]
    pub(super) fn accum_f64_row(
        dst: &mut [f64],
        dst_off: usize,
        src: &[f64],
        src_off: usize,
        c_len: usize,
    ) {
        let mut c = 0usize;
        while c + 4 <= c_len {
            let h = load_f64_4(dst, dst_off + c);
            let s = load_f64_4(src, src_off + c);
            store_f64_4(dst, dst_off + c, _mm256_add_pd(h, s));
            c += 4;
        }
        let rem = c_len - c;
        if (rem & 2) != 0 {
            let h = load_f64_2(dst, dst_off + c);
            let s = load_f64_2(src, src_off + c);
            store_f64_2(dst, dst_off + c, _mm_add_pd(h, s));
            c += 2;
        }
        if (rem & 1) != 0 {
            dst[dst_off + c] += src[src_off + c];
        }
    }

    /// Unmasked width-decomposed (`4 / 2 / 1`) widening `f64 += f64::from(f32)` row accumulation.
    #[inline]
    #[target_feature(enable = "avx2")]
    pub(super) fn accum_f32_row(
        dst: &mut [f64],
        dst_off: usize,
        src: &[f32],
        src_off: usize,
        c_len: usize,
    ) {
        let mut c = 0usize;
        while c + 4 <= c_len {
            let h = load_f64_4(dst, dst_off + c);
            let s = load_f32_4_widen(src, src_off + c);
            store_f64_4(dst, dst_off + c, _mm256_add_pd(h, s));
            c += 4;
        }
        let rem = c_len - c;
        if (rem & 2) != 0 {
            let h = load_f64_2(dst, dst_off + c);
            let s = load_f32_2_widen(src, src_off + c);
            store_f64_2(dst, dst_off + c, _mm_add_pd(h, s));
            c += 2;
        }
        if (rem & 1) != 0 {
            dst[dst_off + c] += f64::from(src[src_off + c]);
        }
    }

    /// Returns `true` iff any of the 4 lanes triggers `check_channel_cancellation_f64`.
    #[inline]
    #[target_feature(enable = "avx2")]
    fn check_cancel_4(p: __m256d, s: __m256d, d: __m256d) -> bool {
        let sign_mask = _mm256_set1_pd(-0.0_f64);
        let pos_inf = _mm256_set1_pd(f64::INFINITY);
        let ratio = _mm256_set1_pd(CANCELLATION_RATIO_LIMIT);
        let abs_p = _mm256_andnot_pd(sign_mask, p);
        let abs_s = _mm256_andnot_pd(sign_mask, s);
        let abs_d = _mm256_andnot_pd(sign_mask, d);
        let fin_ok = _mm256_cmp_pd::<_CMP_LT_OQ>(abs_d, pos_inf);
        let max_mag = _mm256_max_pd(abs_p, abs_s);
        let ratio_ok = _mm256_cmp_pd::<_CMP_LE_OQ>(max_mag, _mm256_mul_pd(ratio, abs_d));
        let ok = _mm256_and_pd(fin_ok, ratio_ok);
        _mm256_movemask_pd(ok) != 0x0F
    }

    #[target_feature(enable = "avx2")]
    pub(super) fn sum_contiguous_f32(
        ordered: &[f32],
        len: usize,
        c_channels: usize,
        block_size: usize,
        out_sums: &mut [f64],
    ) {
        out_sums[..c_channels].fill(0.0);
        if len == 0 {
            return;
        }
        let bs = block_size.max(1);
        let num_blocks = len.div_ceil(bs);
        let mut local = CacheLineAligned::new([0.0_f64; 32]);
        for b in 0..num_blocks {
            let s = b * bs;
            let e = (s + bs).min(len);
            let mut c_base = 0usize;
            while c_base < c_channels {
                let chunk_c = (c_channels - c_base).min(32);
                local.value[..chunk_c].fill(0.0);
                for pos in s..e {
                    accum_f32_row(
                        &mut local.value,
                        0,
                        ordered,
                        pos * c_channels + c_base,
                        chunk_c,
                    );
                }
                accum_f64_row(out_sums, c_base, &local.value, 0, chunk_c);
                c_base += chunk_c;
            }
        }
    }

    #[target_feature(enable = "avx2")]
    pub(super) fn sum_contiguous_f64(
        ordered: &[f64],
        len: usize,
        c_channels: usize,
        block_size: usize,
        out_sums: &mut [f64],
    ) {
        out_sums[..c_channels].fill(0.0);
        if len == 0 {
            return;
        }
        let bs = block_size.max(1);
        let num_blocks = len.div_ceil(bs);
        let mut local = CacheLineAligned::new([0.0_f64; 32]);
        for b in 0..num_blocks {
            let s = b * bs;
            let e = (s + bs).min(len);
            let mut c_base = 0usize;
            while c_base < c_channels {
                let chunk_c = (c_channels - c_base).min(32);
                local.value[..chunk_c].fill(0.0);
                for pos in s..e {
                    accum_f64_row(
                        &mut local.value,
                        0,
                        ordered,
                        pos * c_channels + c_base,
                        chunk_c,
                    );
                }
                accum_f64_row(out_sums, c_base, &local.value, 0, chunk_c);
                c_base += chunk_c;
            }
        }
    }

    #[target_feature(enable = "avx2")]
    pub(super) fn sum_indexed_f32(
        row_channels: &[f32],
        indices: &[u32],
        c_channels: usize,
        block_size: usize,
        out_sums: &mut [f64],
    ) {
        let len = indices.len();
        out_sums[..c_channels].fill(0.0);
        if len == 0 {
            return;
        }
        let bs = block_size.max(1);
        let num_blocks = len.div_ceil(bs);
        let mut local = CacheLineAligned::new([0.0_f64; 32]);
        for b in 0..num_blocks {
            let s = b * bs;
            let e = (s + bs).min(len);
            let mut c_base = 0usize;
            while c_base < c_channels {
                let chunk_c = (c_channels - c_base).min(32);
                local.value[..chunk_c].fill(0.0);
                for &r_u32 in &indices[s..e] {
                    accum_f32_row(
                        &mut local.value,
                        0,
                        row_channels,
                        (r_u32 as usize) * c_channels + c_base,
                        chunk_c,
                    );
                }
                accum_f64_row(out_sums, c_base, &local.value, 0, chunk_c);
                c_base += chunk_c;
            }
        }
    }

    #[target_feature(enable = "avx2")]
    pub(super) fn sum_indexed_f64(
        row_channels: &[f64],
        indices: &[u32],
        c_channels: usize,
        block_size: usize,
        out_sums: &mut [f64],
    ) {
        let len = indices.len();
        out_sums[..c_channels].fill(0.0);
        if len == 0 {
            return;
        }
        let bs = block_size.max(1);
        let num_blocks = len.div_ceil(bs);
        let mut local = CacheLineAligned::new([0.0_f64; 32]);
        for b in 0..num_blocks {
            let s = b * bs;
            let e = (s + bs).min(len);
            let mut c_base = 0usize;
            while c_base < c_channels {
                let chunk_c = (c_channels - c_base).min(32);
                local.value[..chunk_c].fill(0.0);
                for &r_u32 in &indices[s..e] {
                    accum_f64_row(
                        &mut local.value,
                        0,
                        row_channels,
                        (r_u32 as usize) * c_channels + c_base,
                        chunk_c,
                    );
                }
                accum_f64_row(out_sums, c_base, &local.value, 0, chunk_c);
                c_base += chunk_c;
            }
        }
    }

    #[target_feature(enable = "avx2")]
    pub(super) fn reconstruct_mfb(
        sums: &mut [f64],
        counts: &mut [u32],
        nb: usize,
        mfb: usize,
        c_channels: usize,
        node_sums: &[f64],
        node_count: u32,
    ) -> SubtractionStatus {
        let mut other_cnt = 0u64;
        for (b, &cnt) in counts.iter().enumerate().take(nb) {
            if b != mfb {
                other_cnt += u64::from(cnt);
            }
        }
        if other_cnt > u64::from(node_count) {
            return SubtractionStatus::NeedsRecompute;
        }
        let mfb_cnt = node_count - (other_cnt as u32);
        counts[mfb] = mfb_cnt;
        let mfb_off = mfb * c_channels;
        if mfb_cnt == 0 {
            sums[mfb_off..mfb_off + c_channels].fill(0.0);
            return SubtractionStatus::Exact;
        }
        if other_cnt == 0 {
            for c in 0..c_channels {
                let v = node_sums[c];
                if !v.is_finite() {
                    return SubtractionStatus::NeedsRecompute;
                }
                sums[mfb_off + c] = v;
            }
            return SubtractionStatus::Exact;
        }

        let mut c = 0usize;
        while c + 4 <= c_channels {
            let mut acc = _mm256_setzero_pd();
            for (b, &cnt) in counts.iter().enumerate().take(nb) {
                if b != mfb && cnt > 0 {
                    acc = _mm256_add_pd(acc, load_f64_4(sums, b * c_channels + c));
                }
            }
            let p = load_f64_4(node_sums, c);
            let d = _mm256_sub_pd(p, acc);
            if check_cancel_4(p, acc, d) {
                return SubtractionStatus::NeedsRecompute;
            }
            store_f64_4(sums, mfb_off + c, d);
            c += 4;
        }
        while c < c_channels {
            let mut acc = 0.0_f64;
            for (b, &cnt) in counts.iter().enumerate().take(nb) {
                if b != mfb && cnt > 0 {
                    acc += sums[b * c_channels + c];
                }
            }
            let p = node_sums[c];
            let d = p - acc;
            if check_channel_cancellation_f64(p, acc, d) {
                return SubtractionStatus::NeedsRecompute;
            }
            sums[mfb_off + c] = d;
            c += 1;
        }
        SubtractionStatus::Exact
    }

    #[target_feature(enable = "avx2")]
    pub(super) fn merge_in_place(
        dst_sums: &mut [f64],
        dst_counts: &mut [u32],
        src_sums: &[f64],
        src_counts: &[u32],
        nb: usize,
        c_channels: usize,
    ) -> Result<()> {
        const CTX: &str = "merge_channel_histograms_in_place";
        for b in 0..nb {
            if dst_counts[b].checked_add(src_counts[b]).is_none() {
                return Err(count_overflow_error(CTX, b, dst_counts[b], src_counts[b]));
            }
        }
        let mut b = 0usize;
        while b + 8 <= nb {
            let vd = load_u32_8(dst_counts, b);
            let vs = load_u32_8(src_counts, b);
            store_u32_8(dst_counts, b, _mm256_add_epi32(vd, vs));
            b += 8;
        }
        while b < nb {
            dst_counts[b] += src_counts[b];
            b += 1;
        }
        let total = nb * c_channels;
        accum_f64_row(dst_sums, 0, src_sums, 0, total);
        Ok(())
    }

    #[allow(clippy::too_many_arguments)]
    #[target_feature(enable = "avx2")]
    pub(super) fn subtract_out_of_place(
        parent_sums: &[f64],
        parent_counts: &[u32],
        built_sums: &[f64],
        built_counts: &[u32],
        nb: usize,
        c_channels: usize,
        out_sums: &mut [f64],
        out_counts: &mut [u32],
    ) -> SubtractionStatus {
        for b in 0..nb {
            let Some(dc) = parent_counts[b].checked_sub(built_counts[b]) else {
                return SubtractionStatus::NeedsRecompute;
            };
            out_counts[b] = dc;
            let off = b * c_channels;
            if dc == 0 {
                out_sums[off..off + c_channels].fill(0.0);
                continue;
            }
            let mut c = 0usize;
            while c + 4 <= c_channels {
                let p = load_f64_4(parent_sums, off + c);
                let s = load_f64_4(built_sums, off + c);
                let d = _mm256_sub_pd(p, s);
                if check_cancel_4(p, s, d) {
                    return SubtractionStatus::NeedsRecompute;
                }
                store_f64_4(out_sums, off + c, d);
                c += 4;
            }
            while c < c_channels {
                let p = parent_sums[off + c];
                let s = built_sums[off + c];
                let d = p - s;
                if check_channel_cancellation_f64(p, s, d) {
                    return SubtractionStatus::NeedsRecompute;
                }
                out_sums[off + c] = d;
                c += 1;
            }
        }
        SubtractionStatus::Exact
    }

    #[target_feature(enable = "avx2")]
    pub(super) fn subtract_in_place(
        parent_in_out_sums: &mut [f64],
        parent_in_out_counts: &mut [u32],
        built_sums: &[f64],
        built_counts: &[u32],
        nb: usize,
        c_channels: usize,
    ) -> SubtractionStatus {
        for b in 0..nb {
            let Some(dc) = parent_in_out_counts[b].checked_sub(built_counts[b]) else {
                return SubtractionStatus::NeedsRecompute;
            };
            parent_in_out_counts[b] = dc;
            let off = b * c_channels;
            if dc == 0 {
                parent_in_out_sums[off..off + c_channels].fill(0.0);
                continue;
            }
            let mut c = 0usize;
            while c + 4 <= c_channels {
                let p = load_f64_4(parent_in_out_sums, off + c);
                let s = load_f64_4(built_sums, off + c);
                let d = _mm256_sub_pd(p, s);
                if check_cancel_4(p, s, d) {
                    return SubtractionStatus::NeedsRecompute;
                }
                store_f64_4(parent_in_out_sums, off + c, d);
                c += 4;
            }
            while c < c_channels {
                let p = parent_in_out_sums[off + c];
                let s = built_sums[off + c];
                let d = p - s;
                if check_channel_cancellation_f64(p, s, d) {
                    return SubtractionStatus::NeedsRecompute;
                }
                parent_in_out_sums[off + c] = d;
                c += 1;
            }
        }
        SubtractionStatus::Exact
    }

    // ---- Dense/Sparse Column Builders (with L1d Stack-Tiled Channel Blocking) ----

    macro_rules! impl_build_col_avx2 {
        ($contig_fn:ident, $indexed_fn:ident, $bundle_contig_fn:ident, $bundle_indexed_fn:ident, $ty:ty, $accum_fn:ident) => {
            #[allow(clippy::too_many_arguments)]
            #[target_feature(enable = "avx2")]
            pub(super) fn $contig_fn(
                col: &FeatureColumn,
                meta: &FeatureColumnMeta,
                row_range: Range<usize>,
                ordered: &[$ty],
                c_channels: usize,
                node_sums: &[f64],
                reconstruct_sparse_mfb: bool,
                out_sums: &mut [f64],
                out_counts: &mut [u32],
            ) -> Result<()> {
                const CTX: &str = "build_channel_column_histogram_contiguous";
                let nb = usize::from(meta.num_bins);
                out_sums[..nb * c_channels].fill(0.0);
                out_counts[..nb].fill(0);
                let len = row_range.len();
                if len == 0 {
                    return Ok(());
                }
                let start = row_range.start;
                let end = row_range.end;
                let use_tile = should_tile_channels(nb, c_channels, len);

                match col {
                    FeatureColumn::Trivial { .. } => {
                        out_counts[0] = len as u32;
                        if reconstruct_sparse_mfb {
                            out_sums[..c_channels].copy_from_slice(&node_sums[..c_channels]);
                        } else {
                            for pos in 0..len {
                                $accum_fn(out_sums, 0, ordered, pos * c_channels, c_channels);
                            }
                        }
                    }
                    FeatureColumn::DenseU4 { packed_bins, .. } => {
                        if use_tile {
                            let c_tile = channel_tile_width(nb);
                            let mut tile =
                                CacheLineAligned::new([0.0_f64; CHANNEL_HIST_L1D_TILE_F64]);
                            let mut c_base = 0usize;
                            while c_base < c_channels {
                                let c_chunk = (c_channels - c_base).min(c_tile);
                                tile.value[..nb * c_chunk].fill(0.0);
                                if c_base == 0 {
                                    for pos in 0..len {
                                        let b =
                                            usize::from(unpack_u4_nibble(packed_bins, start + pos));
                                        if b >= nb {
                                            return Err(invalid_bin_error(
                                                CTX,
                                                pos,
                                                b as u16,
                                                meta.num_bins,
                                            ));
                                        }
                                        out_counts[b] += 1;
                                        $accum_fn(
                                            &mut tile.value,
                                            b * c_chunk,
                                            ordered,
                                            pos * c_channels,
                                            c_chunk,
                                        );
                                    }
                                } else {
                                    for pos in 0..len {
                                        let b =
                                            usize::from(unpack_u4_nibble(packed_bins, start + pos));
                                        $accum_fn(
                                            &mut tile.value,
                                            b * c_chunk,
                                            ordered,
                                            pos * c_channels + c_base,
                                            c_chunk,
                                        );
                                    }
                                }
                                for b in 0..nb {
                                    out_sums[b * c_channels + c_base
                                        ..b * c_channels + c_base + c_chunk]
                                        .copy_from_slice(
                                            &tile.value[b * c_chunk..(b + 1) * c_chunk],
                                        );
                                }
                                c_base += c_chunk;
                            }
                        } else {
                            for pos in 0..len {
                                let b = usize::from(unpack_u4_nibble(packed_bins, start + pos));
                                if b >= nb {
                                    return Err(invalid_bin_error(
                                        CTX,
                                        pos,
                                        b as u16,
                                        meta.num_bins,
                                    ));
                                }
                                out_counts[b] += 1;
                                $accum_fn(
                                    out_sums,
                                    b * c_channels,
                                    ordered,
                                    pos * c_channels,
                                    c_channels,
                                );
                            }
                        }
                    }
                    FeatureColumn::DenseU8 { bins } => {
                        let slice = &bins[start..end];
                        if use_tile {
                            let c_tile = channel_tile_width(nb);
                            let mut tile =
                                CacheLineAligned::new([0.0_f64; CHANNEL_HIST_L1D_TILE_F64]);
                            let mut c_base = 0usize;
                            while c_base < c_channels {
                                let c_chunk = (c_channels - c_base).min(c_tile);
                                tile.value[..nb * c_chunk].fill(0.0);
                                if c_base == 0 {
                                    for (pos, &b_u8) in slice.iter().enumerate() {
                                        let b = usize::from(b_u8);
                                        if b >= nb {
                                            return Err(invalid_bin_error(
                                                CTX,
                                                pos,
                                                u16::from(b_u8),
                                                meta.num_bins,
                                            ));
                                        }
                                        out_counts[b] += 1;
                                        $accum_fn(
                                            &mut tile.value,
                                            b * c_chunk,
                                            ordered,
                                            pos * c_channels,
                                            c_chunk,
                                        );
                                    }
                                } else {
                                    for (pos, &b_u8) in slice.iter().enumerate() {
                                        let b = usize::from(b_u8);
                                        $accum_fn(
                                            &mut tile.value,
                                            b * c_chunk,
                                            ordered,
                                            pos * c_channels + c_base,
                                            c_chunk,
                                        );
                                    }
                                }
                                for b in 0..nb {
                                    out_sums[b * c_channels + c_base
                                        ..b * c_channels + c_base + c_chunk]
                                        .copy_from_slice(
                                            &tile.value[b * c_chunk..(b + 1) * c_chunk],
                                        );
                                }
                                c_base += c_chunk;
                            }
                        } else {
                            for (pos, &b_u8) in slice.iter().enumerate() {
                                let b = usize::from(b_u8);
                                if b >= nb {
                                    return Err(invalid_bin_error(
                                        CTX,
                                        pos,
                                        u16::from(b_u8),
                                        meta.num_bins,
                                    ));
                                }
                                out_counts[b] += 1;
                                $accum_fn(
                                    out_sums,
                                    b * c_channels,
                                    ordered,
                                    pos * c_channels,
                                    c_channels,
                                );
                            }
                        }
                    }
                    FeatureColumn::DenseU16 { bins } => {
                        let slice = &bins[start..end];
                        if use_tile {
                            let c_tile = channel_tile_width(nb);
                            let mut tile =
                                CacheLineAligned::new([0.0_f64; CHANNEL_HIST_L1D_TILE_F64]);
                            let mut c_base = 0usize;
                            while c_base < c_channels {
                                let c_chunk = (c_channels - c_base).min(c_tile);
                                tile.value[..nb * c_chunk].fill(0.0);
                                if c_base == 0 {
                                    for (pos, &b_u16) in slice.iter().enumerate() {
                                        let b = usize::from(b_u16);
                                        if b >= nb {
                                            return Err(invalid_bin_error(
                                                CTX,
                                                pos,
                                                b_u16,
                                                meta.num_bins,
                                            ));
                                        }
                                        out_counts[b] += 1;
                                        $accum_fn(
                                            &mut tile.value,
                                            b * c_chunk,
                                            ordered,
                                            pos * c_channels,
                                            c_chunk,
                                        );
                                    }
                                } else {
                                    for (pos, &b_u16) in slice.iter().enumerate() {
                                        let b = usize::from(b_u16);
                                        $accum_fn(
                                            &mut tile.value,
                                            b * c_chunk,
                                            ordered,
                                            pos * c_channels + c_base,
                                            c_chunk,
                                        );
                                    }
                                }
                                for b in 0..nb {
                                    out_sums[b * c_channels + c_base
                                        ..b * c_channels + c_base + c_chunk]
                                        .copy_from_slice(
                                            &tile.value[b * c_chunk..(b + 1) * c_chunk],
                                        );
                                }
                                c_base += c_chunk;
                            }
                        } else {
                            for (pos, &b_u16) in slice.iter().enumerate() {
                                let b = usize::from(b_u16);
                                if b >= nb {
                                    return Err(invalid_bin_error(CTX, pos, b_u16, meta.num_bins));
                                }
                                out_counts[b] += 1;
                                $accum_fn(
                                    out_sums,
                                    b * c_channels,
                                    ordered,
                                    pos * c_channels,
                                    c_channels,
                                );
                            }
                        }
                    }
                    FeatureColumn::SparseU8 {
                        row_indices,
                        bins,
                        most_freq_bin,
                        ..
                    } => {
                        let mfb = usize::from(*most_freq_bin);
                        if mfb >= nb {
                            return Err(invalid_bin_error(
                                CTX,
                                0,
                                u16::from(*most_freq_bin),
                                meta.num_bins,
                            ));
                        }
                        let sp_start = row_indices.partition_point(|&r| (r as usize) < start);
                        let mut sp = sp_start;
                        while sp < row_indices.len() {
                            let r = row_indices[sp] as usize;
                            if r >= end {
                                break;
                            }
                            let b = usize::from(bins[sp]);
                            if b >= nb {
                                return Err(invalid_bin_error(
                                    CTX,
                                    r - start,
                                    b as u16,
                                    meta.num_bins,
                                ));
                            }
                            out_counts[b] += 1;
                            $accum_fn(
                                out_sums,
                                b * c_channels,
                                ordered,
                                (r - start) * c_channels,
                                c_channels,
                            );
                            sp += 1;
                        }
                        if reconstruct_sparse_mfb
                            && reconstruct_mfb(
                                out_sums, out_counts, nb, mfb, c_channels, node_sums, len as u32,
                            ) == SubtractionStatus::NeedsRecompute
                        {
                            let mfb_off = mfb * c_channels;
                            out_sums[mfb_off..mfb_off + c_channels].fill(0.0);
                            out_counts[mfb] = 0;
                            let mut sp2 = sp_start;
                            for pos in 0..len {
                                let r = start + pos;
                                while sp2 < row_indices.len() && (row_indices[sp2] as usize) < r {
                                    sp2 += 1;
                                }
                                if sp2 < row_indices.len() && (row_indices[sp2] as usize) == r {
                                    sp2 += 1;
                                } else {
                                    out_counts[mfb] += 1;
                                    $accum_fn(
                                        out_sums,
                                        mfb_off,
                                        ordered,
                                        pos * c_channels,
                                        c_channels,
                                    );
                                }
                            }
                        }
                    }
                    FeatureColumn::SparseU16 {
                        row_indices,
                        bins,
                        most_freq_bin,
                        ..
                    } => {
                        let mfb = usize::from(*most_freq_bin);
                        if mfb >= nb {
                            return Err(invalid_bin_error(CTX, 0, *most_freq_bin, meta.num_bins));
                        }
                        let sp_start = row_indices.partition_point(|&r| (r as usize) < start);
                        let mut sp = sp_start;
                        while sp < row_indices.len() {
                            let r = row_indices[sp] as usize;
                            if r >= end {
                                break;
                            }
                            let b = usize::from(bins[sp]);
                            if b >= nb {
                                return Err(invalid_bin_error(
                                    CTX,
                                    r - start,
                                    b as u16,
                                    meta.num_bins,
                                ));
                            }
                            out_counts[b] += 1;
                            $accum_fn(
                                out_sums,
                                b * c_channels,
                                ordered,
                                (r - start) * c_channels,
                                c_channels,
                            );
                            sp += 1;
                        }
                        if reconstruct_sparse_mfb
                            && reconstruct_mfb(
                                out_sums, out_counts, nb, mfb, c_channels, node_sums, len as u32,
                            ) == SubtractionStatus::NeedsRecompute
                        {
                            let mfb_off = mfb * c_channels;
                            out_sums[mfb_off..mfb_off + c_channels].fill(0.0);
                            out_counts[mfb] = 0;
                            let mut sp2 = sp_start;
                            for pos in 0..len {
                                let r = start + pos;
                                while sp2 < row_indices.len() && (row_indices[sp2] as usize) < r {
                                    sp2 += 1;
                                }
                                if sp2 < row_indices.len() && (row_indices[sp2] as usize) == r {
                                    sp2 += 1;
                                } else {
                                    out_counts[mfb] += 1;
                                    $accum_fn(
                                        out_sums,
                                        mfb_off,
                                        ordered,
                                        pos * c_channels,
                                        c_channels,
                                    );
                                }
                            }
                        }
                    }
                }
                Ok(())
            }

            #[allow(clippy::too_many_arguments)]
            #[target_feature(enable = "avx2")]
            pub(super) fn $indexed_fn(
                col: &FeatureColumn,
                meta: &FeatureColumnMeta,
                indices: &[u32],
                indices_sorted: bool,
                ordered: &[$ty],
                c_channels: usize,
                node_sums: &[f64],
                reconstruct_sparse_mfb: bool,
                out_sums: &mut [f64],
                out_counts: &mut [u32],
            ) -> Result<()> {
                const CTX: &str = "build_channel_column_histogram_indexed";
                let nb = usize::from(meta.num_bins);
                out_sums[..nb * c_channels].fill(0.0);
                out_counts[..nb].fill(0);
                let len = indices.len();
                if len == 0 {
                    return Ok(());
                }
                let num_rows = col.num_rows();
                let use_tile = should_tile_channels(nb, c_channels, len);

                match col {
                    FeatureColumn::Trivial { .. } => {
                        for &r_u32 in indices {
                            if (r_u32 as usize) >= num_rows {
                                return Err(oob_row_error(CTX, r_u32, num_rows));
                            }
                        }
                        out_counts[0] = len as u32;
                        if reconstruct_sparse_mfb {
                            out_sums[..c_channels].copy_from_slice(&node_sums[..c_channels]);
                        } else {
                            for pos in 0..len {
                                $accum_fn(out_sums, 0, ordered, pos * c_channels, c_channels);
                            }
                        }
                    }
                    FeatureColumn::DenseU4 { packed_bins, .. } => {
                        if use_tile {
                            let c_tile = channel_tile_width(nb);
                            let mut tile =
                                CacheLineAligned::new([0.0_f64; CHANNEL_HIST_L1D_TILE_F64]);
                            let mut c_base = 0usize;
                            while c_base < c_channels {
                                let c_chunk = (c_channels - c_base).min(c_tile);
                                tile.value[..nb * c_chunk].fill(0.0);
                                if c_base == 0 {
                                    for (pos, &r_u32) in indices.iter().enumerate() {
                                        let r = r_u32 as usize;
                                        if r >= num_rows {
                                            return Err(oob_row_error(CTX, r_u32, num_rows));
                                        }
                                        let b = usize::from(unpack_u4_nibble(packed_bins, r));
                                        if b >= nb {
                                            return Err(invalid_bin_error(
                                                CTX,
                                                pos,
                                                b as u16,
                                                meta.num_bins,
                                            ));
                                        }
                                        out_counts[b] += 1;
                                        $accum_fn(
                                            &mut tile.value,
                                            b * c_chunk,
                                            ordered,
                                            pos * c_channels,
                                            c_chunk,
                                        );
                                    }
                                } else {
                                    for (pos, &r_u32) in indices.iter().enumerate() {
                                        let b = usize::from(unpack_u4_nibble(
                                            packed_bins,
                                            r_u32 as usize,
                                        ));
                                        $accum_fn(
                                            &mut tile.value,
                                            b * c_chunk,
                                            ordered,
                                            pos * c_channels + c_base,
                                            c_chunk,
                                        );
                                    }
                                }
                                for b in 0..nb {
                                    out_sums[b * c_channels + c_base
                                        ..b * c_channels + c_base + c_chunk]
                                        .copy_from_slice(
                                            &tile.value[b * c_chunk..(b + 1) * c_chunk],
                                        );
                                }
                                c_base += c_chunk;
                            }
                        } else {
                            for (pos, &r_u32) in indices.iter().enumerate() {
                                let r = r_u32 as usize;
                                if r >= num_rows {
                                    return Err(oob_row_error(CTX, r_u32, num_rows));
                                }
                                let b = usize::from(unpack_u4_nibble(packed_bins, r));
                                if b >= nb {
                                    return Err(invalid_bin_error(
                                        CTX,
                                        pos,
                                        b as u16,
                                        meta.num_bins,
                                    ));
                                }
                                out_counts[b] += 1;
                                $accum_fn(
                                    out_sums,
                                    b * c_channels,
                                    ordered,
                                    pos * c_channels,
                                    c_channels,
                                );
                            }
                        }
                    }
                    FeatureColumn::DenseU8 { bins } => {
                        if use_tile {
                            let c_tile = channel_tile_width(nb);
                            let mut tile =
                                CacheLineAligned::new([0.0_f64; CHANNEL_HIST_L1D_TILE_F64]);
                            let mut c_base = 0usize;
                            while c_base < c_channels {
                                let c_chunk = (c_channels - c_base).min(c_tile);
                                tile.value[..nb * c_chunk].fill(0.0);
                                if c_base == 0 {
                                    for (pos, &r_u32) in indices.iter().enumerate() {
                                        let r = r_u32 as usize;
                                        if r >= num_rows {
                                            return Err(oob_row_error(CTX, r_u32, num_rows));
                                        }
                                        let b = usize::from(bins[r]);
                                        if b >= nb {
                                            return Err(invalid_bin_error(
                                                CTX,
                                                pos,
                                                b as u16,
                                                meta.num_bins,
                                            ));
                                        }
                                        out_counts[b] += 1;
                                        $accum_fn(
                                            &mut tile.value,
                                            b * c_chunk,
                                            ordered,
                                            pos * c_channels,
                                            c_chunk,
                                        );
                                    }
                                } else {
                                    for (pos, &r_u32) in indices.iter().enumerate() {
                                        let b = usize::from(bins[r_u32 as usize]);
                                        $accum_fn(
                                            &mut tile.value,
                                            b * c_chunk,
                                            ordered,
                                            pos * c_channels + c_base,
                                            c_chunk,
                                        );
                                    }
                                }
                                for b in 0..nb {
                                    out_sums[b * c_channels + c_base
                                        ..b * c_channels + c_base + c_chunk]
                                        .copy_from_slice(
                                            &tile.value[b * c_chunk..(b + 1) * c_chunk],
                                        );
                                }
                                c_base += c_chunk;
                            }
                        } else {
                            for (pos, &r_u32) in indices.iter().enumerate() {
                                let r = r_u32 as usize;
                                if r >= num_rows {
                                    return Err(oob_row_error(CTX, r_u32, num_rows));
                                }
                                let b = usize::from(bins[r]);
                                if b >= nb {
                                    return Err(invalid_bin_error(
                                        CTX,
                                        pos,
                                        b as u16,
                                        meta.num_bins,
                                    ));
                                }
                                out_counts[b] += 1;
                                $accum_fn(
                                    out_sums,
                                    b * c_channels,
                                    ordered,
                                    pos * c_channels,
                                    c_channels,
                                );
                            }
                        }
                    }
                    FeatureColumn::DenseU16 { bins } => {
                        if use_tile {
                            let c_tile = channel_tile_width(nb);
                            let mut tile =
                                CacheLineAligned::new([0.0_f64; CHANNEL_HIST_L1D_TILE_F64]);
                            let mut c_base = 0usize;
                            while c_base < c_channels {
                                let c_chunk = (c_channels - c_base).min(c_tile);
                                tile.value[..nb * c_chunk].fill(0.0);
                                if c_base == 0 {
                                    for (pos, &r_u32) in indices.iter().enumerate() {
                                        let r = r_u32 as usize;
                                        if r >= num_rows {
                                            return Err(oob_row_error(CTX, r_u32, num_rows));
                                        }
                                        let b = usize::from(bins[r]);
                                        if b >= nb {
                                            return Err(invalid_bin_error(
                                                CTX,
                                                pos,
                                                b as u16,
                                                meta.num_bins,
                                            ));
                                        }
                                        out_counts[b] += 1;
                                        $accum_fn(
                                            &mut tile.value,
                                            b * c_chunk,
                                            ordered,
                                            pos * c_channels,
                                            c_chunk,
                                        );
                                    }
                                } else {
                                    for (pos, &r_u32) in indices.iter().enumerate() {
                                        let b = usize::from(bins[r_u32 as usize]);
                                        $accum_fn(
                                            &mut tile.value,
                                            b * c_chunk,
                                            ordered,
                                            pos * c_channels + c_base,
                                            c_chunk,
                                        );
                                    }
                                }
                                for b in 0..nb {
                                    out_sums[b * c_channels + c_base
                                        ..b * c_channels + c_base + c_chunk]
                                        .copy_from_slice(
                                            &tile.value[b * c_chunk..(b + 1) * c_chunk],
                                        );
                                }
                                c_base += c_chunk;
                            }
                        } else {
                            for (pos, &r_u32) in indices.iter().enumerate() {
                                let r = r_u32 as usize;
                                if r >= num_rows {
                                    return Err(oob_row_error(CTX, r_u32, num_rows));
                                }
                                let b = usize::from(bins[r]);
                                if b >= nb {
                                    return Err(invalid_bin_error(
                                        CTX,
                                        pos,
                                        b as u16,
                                        meta.num_bins,
                                    ));
                                }
                                out_counts[b] += 1;
                                $accum_fn(
                                    out_sums,
                                    b * c_channels,
                                    ordered,
                                    pos * c_channels,
                                    c_channels,
                                );
                            }
                        }
                    }
                    FeatureColumn::SparseU8 {
                        row_indices,
                        bins,
                        most_freq_bin,
                        ..
                    } => {
                        let mfb = usize::from(*most_freq_bin);
                        if mfb >= nb {
                            return Err(invalid_bin_error(
                                CTX,
                                0,
                                u16::from(*most_freq_bin),
                                meta.num_bins,
                            ));
                        }
                        if indices_sorted {
                            let first_r = indices[0] as usize;
                            let mut sp = row_indices.partition_point(|&sr| (sr as usize) < first_r);
                            for (pos, &r_u32) in indices.iter().enumerate() {
                                let r = r_u32 as usize;
                                if r >= num_rows {
                                    return Err(oob_row_error(CTX, r_u32, num_rows));
                                }
                                if sp < row_indices.len() && (row_indices[sp] as usize) < r {
                                    let next = sp + 1;
                                    if next < row_indices.len() && (row_indices[next] as usize) < r
                                    {
                                        sp += row_indices[sp..]
                                            .partition_point(|&sr| (sr as usize) < r);
                                    } else {
                                        sp = next;
                                    }
                                }
                                if sp < row_indices.len() && (row_indices[sp] as usize) == r {
                                    let val = usize::from(bins[sp]);
                                    if val >= nb {
                                        return Err(invalid_bin_error(
                                            CTX,
                                            pos,
                                            val as u16,
                                            meta.num_bins,
                                        ));
                                    }
                                    out_counts[val] += 1;
                                    $accum_fn(
                                        out_sums,
                                        val * c_channels,
                                        ordered,
                                        pos * c_channels,
                                        c_channels,
                                    );
                                }
                            }
                        } else {
                            for (pos, &r_u32) in indices.iter().enumerate() {
                                if (r_u32 as usize) >= num_rows {
                                    return Err(oob_row_error(CTX, r_u32, num_rows));
                                }
                                if let Ok(sp) = row_indices.binary_search(&r_u32) {
                                    let val = usize::from(bins[sp]);
                                    if val >= nb {
                                        return Err(invalid_bin_error(
                                            CTX,
                                            pos,
                                            val as u16,
                                            meta.num_bins,
                                        ));
                                    }
                                    out_counts[val] += 1;
                                    $accum_fn(
                                        out_sums,
                                        val * c_channels,
                                        ordered,
                                        pos * c_channels,
                                        c_channels,
                                    );
                                }
                            }
                        }
                        if reconstruct_sparse_mfb
                            && reconstruct_mfb(
                                out_sums, out_counts, nb, mfb, c_channels, node_sums, len as u32,
                            ) == SubtractionStatus::NeedsRecompute
                        {
                            let mfb_off = mfb * c_channels;
                            out_sums[mfb_off..mfb_off + c_channels].fill(0.0);
                            out_counts[mfb] = 0;
                            if indices_sorted {
                                let first_r = indices[0] as usize;
                                let mut sp =
                                    row_indices.partition_point(|&sr| (sr as usize) < first_r);
                                for (pos, &r_u32) in indices.iter().enumerate() {
                                    let r = r_u32 as usize;
                                    if sp < row_indices.len() && (row_indices[sp] as usize) < r {
                                        let next = sp + 1;
                                        if next < row_indices.len()
                                            && (row_indices[next] as usize) < r
                                        {
                                            sp += row_indices[sp..]
                                                .partition_point(|&sr| (sr as usize) < r);
                                        } else {
                                            sp = next;
                                        }
                                    }
                                    if !(sp < row_indices.len() && (row_indices[sp] as usize) == r)
                                    {
                                        out_counts[mfb] += 1;
                                        $accum_fn(
                                            out_sums,
                                            mfb_off,
                                            ordered,
                                            pos * c_channels,
                                            c_channels,
                                        );
                                    }
                                }
                            } else {
                                for (pos, &r_u32) in indices.iter().enumerate() {
                                    if row_indices.binary_search(&r_u32).is_err() {
                                        out_counts[mfb] += 1;
                                        $accum_fn(
                                            out_sums,
                                            mfb_off,
                                            ordered,
                                            pos * c_channels,
                                            c_channels,
                                        );
                                    }
                                }
                            }
                        }
                    }
                    FeatureColumn::SparseU16 {
                        row_indices,
                        bins,
                        most_freq_bin,
                        ..
                    } => {
                        let mfb = usize::from(*most_freq_bin);
                        if mfb >= nb {
                            return Err(invalid_bin_error(CTX, 0, *most_freq_bin, meta.num_bins));
                        }
                        if indices_sorted {
                            let first_r = indices[0] as usize;
                            let mut sp = row_indices.partition_point(|&sr| (sr as usize) < first_r);
                            for (pos, &r_u32) in indices.iter().enumerate() {
                                let r = r_u32 as usize;
                                if r >= num_rows {
                                    return Err(oob_row_error(CTX, r_u32, num_rows));
                                }
                                if sp < row_indices.len() && (row_indices[sp] as usize) < r {
                                    let next = sp + 1;
                                    if next < row_indices.len() && (row_indices[next] as usize) < r
                                    {
                                        sp += row_indices[sp..]
                                            .partition_point(|&sr| (sr as usize) < r);
                                    } else {
                                        sp = next;
                                    }
                                }
                                if sp < row_indices.len() && (row_indices[sp] as usize) == r {
                                    let val = usize::from(bins[sp]);
                                    if val >= nb {
                                        return Err(invalid_bin_error(
                                            CTX,
                                            pos,
                                            val as u16,
                                            meta.num_bins,
                                        ));
                                    }
                                    out_counts[val] += 1;
                                    $accum_fn(
                                        out_sums,
                                        val * c_channels,
                                        ordered,
                                        pos * c_channels,
                                        c_channels,
                                    );
                                }
                            }
                        } else {
                            for (pos, &r_u32) in indices.iter().enumerate() {
                                if (r_u32 as usize) >= num_rows {
                                    return Err(oob_row_error(CTX, r_u32, num_rows));
                                }
                                if let Ok(sp) = row_indices.binary_search(&r_u32) {
                                    let val = usize::from(bins[sp]);
                                    if val >= nb {
                                        return Err(invalid_bin_error(
                                            CTX,
                                            pos,
                                            val as u16,
                                            meta.num_bins,
                                        ));
                                    }
                                    out_counts[val] += 1;
                                    $accum_fn(
                                        out_sums,
                                        val * c_channels,
                                        ordered,
                                        pos * c_channels,
                                        c_channels,
                                    );
                                }
                            }
                        }
                        if reconstruct_sparse_mfb
                            && reconstruct_mfb(
                                out_sums, out_counts, nb, mfb, c_channels, node_sums, len as u32,
                            ) == SubtractionStatus::NeedsRecompute
                        {
                            let mfb_off = mfb * c_channels;
                            out_sums[mfb_off..mfb_off + c_channels].fill(0.0);
                            out_counts[mfb] = 0;
                            if indices_sorted {
                                let first_r = indices[0] as usize;
                                let mut sp =
                                    row_indices.partition_point(|&sr| (sr as usize) < first_r);
                                for (pos, &r_u32) in indices.iter().enumerate() {
                                    let r = r_u32 as usize;
                                    if sp < row_indices.len() && (row_indices[sp] as usize) < r {
                                        let next = sp + 1;
                                        if next < row_indices.len()
                                            && (row_indices[next] as usize) < r
                                        {
                                            sp += row_indices[sp..]
                                                .partition_point(|&sr| (sr as usize) < r);
                                        } else {
                                            sp = next;
                                        }
                                    }
                                    if !(sp < row_indices.len() && (row_indices[sp] as usize) == r)
                                    {
                                        out_counts[mfb] += 1;
                                        $accum_fn(
                                            out_sums,
                                            mfb_off,
                                            ordered,
                                            pos * c_channels,
                                            c_channels,
                                        );
                                    }
                                }
                            } else {
                                for (pos, &r_u32) in indices.iter().enumerate() {
                                    if row_indices.binary_search(&r_u32).is_err() {
                                        out_counts[mfb] += 1;
                                        $accum_fn(
                                            out_sums,
                                            mfb_off,
                                            ordered,
                                            pos * c_channels,
                                            c_channels,
                                        );
                                    }
                                }
                            }
                        }
                    }
                }
                Ok(())
            }

            #[allow(clippy::too_many_arguments)]
            #[target_feature(enable = "avx2")]
            pub(super) fn $bundle_contig_fn(
                col: &BundledColumn,
                row_range: Range<usize>,
                ordered: &[$ty],
                c_channels: usize,
                lut: &ChannelEffectiveLut<'_>,
                slot_len: usize,
                group_sums: &mut [f64],
                group_counts: &mut [u32],
                zero_output: bool,
            ) -> Result<()> {
                const CTX: &str = "accum_channel_bundle_raw_contiguous";
                if zero_output {
                    group_sums[..slot_len * c_channels].fill(0.0);
                    group_counts[..slot_len].fill(0);
                }
                let len = row_range.len();
                if len == 0 {
                    return Ok(());
                }
                let start = row_range.start;
                let end = row_range.end;

                let mut scatter_bb = |bb: usize, pos: usize| -> Result<()> {
                    let rel_u32 = lut.resolve(CTX, bb)?;
                    if rel_u32 != INACTIVE_BUNDLE_BIN_SLOT {
                        let rel = rel_u32 as usize;
                        if rel >= slot_len {
                            return Err(ArborError::InvalidData {
                                context: CTX,
                                reason: format!(
                                    "bundle lut slot {rel} out of bounds for slot_len={slot_len}"
                                ),
                            });
                        }
                        group_counts[rel] += 1;
                        $accum_fn(
                            group_sums,
                            rel * c_channels,
                            ordered,
                            pos * c_channels,
                            c_channels,
                        );
                    }
                    Ok(())
                };

                match col {
                    BundledColumn::DenseU8 { bins } => {
                        for (pos, &bb) in bins[start..end].iter().enumerate() {
                            scatter_bb(usize::from(bb), pos)?;
                        }
                    }
                    BundledColumn::DenseU16 { bins } => {
                        for (pos, &bb) in bins[start..end].iter().enumerate() {
                            scatter_bb(usize::from(bb), pos)?;
                        }
                    }
                    BundledColumn::SparseU8 {
                        row_indices, bins, ..
                    } => {
                        let mut sp = row_indices.partition_point(|&r| (r as usize) < start);
                        while sp < row_indices.len() {
                            let r = row_indices[sp] as usize;
                            if r >= end {
                                break;
                            }
                            scatter_bb(usize::from(bins[sp]), r - start)?;
                            sp += 1;
                        }
                    }
                    BundledColumn::SparseU16 {
                        row_indices, bins, ..
                    } => {
                        let mut sp = row_indices.partition_point(|&r| (r as usize) < start);
                        while sp < row_indices.len() {
                            let r = row_indices[sp] as usize;
                            if r >= end {
                                break;
                            }
                            scatter_bb(usize::from(bins[sp]), r - start)?;
                            sp += 1;
                        }
                    }
                }
                Ok(())
            }

            #[allow(clippy::too_many_arguments)]
            #[target_feature(enable = "avx2")]
            pub(super) fn $bundle_indexed_fn(
                col: &BundledColumn,
                indices: &[u32],
                indices_sorted: bool,
                ordered: &[$ty],
                c_channels: usize,
                lut: &ChannelEffectiveLut<'_>,
                slot_len: usize,
                group_sums: &mut [f64],
                group_counts: &mut [u32],
                zero_output: bool,
            ) -> Result<()> {
                const CTX: &str = "accum_channel_bundle_raw_indexed";
                if zero_output {
                    group_sums[..slot_len * c_channels].fill(0.0);
                    group_counts[..slot_len].fill(0);
                }
                if indices.is_empty() {
                    return Ok(());
                }
                let num_rows = col.num_rows();

                let mut scatter_bb = |bb: usize, pos: usize| -> Result<()> {
                    let rel_u32 = lut.resolve(CTX, bb)?;
                    if rel_u32 != INACTIVE_BUNDLE_BIN_SLOT {
                        let rel = rel_u32 as usize;
                        if rel >= slot_len {
                            return Err(ArborError::InvalidData {
                                context: CTX,
                                reason: format!(
                                    "bundle lut slot {rel} out of bounds for slot_len={slot_len}"
                                ),
                            });
                        }
                        group_counts[rel] += 1;
                        $accum_fn(
                            group_sums,
                            rel * c_channels,
                            ordered,
                            pos * c_channels,
                            c_channels,
                        );
                    }
                    Ok(())
                };

                match col {
                    BundledColumn::DenseU8 { bins } => {
                        for (pos, &r_u32) in indices.iter().enumerate() {
                            let r = r_u32 as usize;
                            if r >= num_rows {
                                return Err(oob_row_error(CTX, r_u32, num_rows));
                            }
                            scatter_bb(usize::from(bins[r]), pos)?;
                        }
                    }
                    BundledColumn::DenseU16 { bins } => {
                        for (pos, &r_u32) in indices.iter().enumerate() {
                            let r = r_u32 as usize;
                            if r >= num_rows {
                                return Err(oob_row_error(CTX, r_u32, num_rows));
                            }
                            scatter_bb(usize::from(bins[r]), pos)?;
                        }
                    }
                    BundledColumn::SparseU8 {
                        row_indices, bins, ..
                    } => {
                        if indices_sorted {
                            let first_r = indices[0] as usize;
                            let mut sp = row_indices.partition_point(|&sr| (sr as usize) < first_r);
                            for (pos, &r_u32) in indices.iter().enumerate() {
                                let r = r_u32 as usize;
                                if r >= num_rows {
                                    return Err(oob_row_error(CTX, r_u32, num_rows));
                                }
                                if sp < row_indices.len() && (row_indices[sp] as usize) < r {
                                    let next = sp + 1;
                                    if next < row_indices.len() && (row_indices[next] as usize) < r
                                    {
                                        sp += row_indices[sp..]
                                            .partition_point(|&sr| (sr as usize) < r);
                                    } else {
                                        sp = next;
                                    }
                                }
                                if sp < row_indices.len() && (row_indices[sp] as usize) == r {
                                    scatter_bb(usize::from(bins[sp]), pos)?;
                                }
                            }
                        } else {
                            for (pos, &r_u32) in indices.iter().enumerate() {
                                if (r_u32 as usize) >= num_rows {
                                    return Err(oob_row_error(CTX, r_u32, num_rows));
                                }
                                if let Ok(sp) = row_indices.binary_search(&r_u32) {
                                    scatter_bb(usize::from(bins[sp]), pos)?;
                                }
                            }
                        }
                    }
                    BundledColumn::SparseU16 {
                        row_indices, bins, ..
                    } => {
                        if indices_sorted {
                            let first_r = indices[0] as usize;
                            let mut sp = row_indices.partition_point(|&sr| (sr as usize) < first_r);
                            for (pos, &r_u32) in indices.iter().enumerate() {
                                let r = r_u32 as usize;
                                if r >= num_rows {
                                    return Err(oob_row_error(CTX, r_u32, num_rows));
                                }
                                if sp < row_indices.len() && (row_indices[sp] as usize) < r {
                                    let next = sp + 1;
                                    if next < row_indices.len() && (row_indices[next] as usize) < r
                                    {
                                        sp += row_indices[sp..]
                                            .partition_point(|&sr| (sr as usize) < r);
                                    } else {
                                        sp = next;
                                    }
                                }
                                if sp < row_indices.len() && (row_indices[sp] as usize) == r {
                                    scatter_bb(usize::from(bins[sp]), pos)?;
                                }
                            }
                        } else {
                            for (pos, &r_u32) in indices.iter().enumerate() {
                                if (r_u32 as usize) >= num_rows {
                                    return Err(oob_row_error(CTX, r_u32, num_rows));
                                }
                                if let Ok(sp) = row_indices.binary_search(&r_u32) {
                                    scatter_bb(usize::from(bins[sp]), pos)?;
                                }
                            }
                        }
                    }
                }
                Ok(())
            }
        };
    }

    impl_build_col_avx2!(
        build_col_contig_f32,
        build_col_indexed_f32,
        accum_bundle_contig_f32,
        accum_bundle_indexed_f32,
        f32,
        accum_f32_row
    );
    impl_build_col_avx2!(
        build_col_contig_f64,
        build_col_indexed_f64,
        accum_bundle_contig_f64,
        accum_bundle_indexed_f64,
        f64,
        accum_f64_row
    );

    // ---- AVX2 27B Sufficient-Statistic Kernels (0-ULP 8-Lane Non-FMA) ----

    #[inline]
    #[target_feature(enable = "avx2")]
    fn reduce_8_f64(lo: __m256d, hi: __m256d) -> f64 {
        let s4 = _mm256_add_pd(lo, hi);
        let s2 = _mm_add_pd(_mm256_castpd256_pd128(s4), _mm256_extractf128_pd::<1>(s4));
        let s1 = _mm_add_sd(s2, _mm_unpackhi_pd(s2, s2));
        _mm_cvtsd_f64(s1)
    }

    #[inline]
    #[target_feature(enable = "avx2")]
    #[allow(unsafe_code)]
    fn gather_4_f64(values: &[f64], rows: &[u32], base: usize) -> __m256d {
        if values.len() <= (i32::MAX as usize) + 1 {
            let idx = load_u32_4(rows, base);
            let ptr = values.as_ptr();
            // SAFETY: Caller pre-validated every lane in `rows[base..base + 4]` is `< values.len()`
            // and `values.len() <= i32::MAX as usize + 1`, so every lane is a non-negative `i32`
            // index strictly within `values`'s live provenance.
            unsafe { _mm256_i32gather_pd::<8>(ptr, idx) }
        } else {
            _mm256_set_pd(
                values[rows[base + 3] as usize],
                values[rows[base + 2] as usize],
                values[rows[base + 1] as usize],
                values[rows[base] as usize],
            )
        }
    }

    #[inline]
    #[target_feature(enable = "avx2")]
    fn nibble_to_left_mask_4(nibble: u8) -> __m256d {
        let m = _mm256_set1_epi64x(i64::from(nibble));
        let bits = _mm256_set_epi64x(8, 4, 2, 1);
        _mm256_castsi256_pd(_mm256_cmpeq_epi64(_mm256_and_si256(m, bits), bits))
    }

    #[target_feature(enable = "avx2")]
    pub(super) fn accumulate_indexed_sums_f64(
        rows: &[u32],
        values: &[f64],
        weights: Option<&[f64]>,
    ) -> (f64, f64) {
        let m = rows.len();
        let main_end = m & !7;
        if let Some(w) = weights {
            let mut acc_w_lo = _mm256_setzero_pd();
            let mut acc_w_hi = _mm256_setzero_pd();
            let mut acc_wy_lo = _mm256_setzero_pd();
            let mut acc_wy_hi = _mm256_setzero_pd();
            let mut base = 0usize;
            while base < main_end {
                let w_lo = gather_4_f64(w, rows, base);
                let w_hi = gather_4_f64(w, rows, base + 4);
                let y_lo = gather_4_f64(values, rows, base);
                let y_hi = gather_4_f64(values, rows, base + 4);
                let p_lo = _mm256_mul_pd(w_lo, y_lo);
                let p_hi = _mm256_mul_pd(w_hi, y_hi);
                acc_w_lo = _mm256_add_pd(acc_w_lo, w_lo);
                acc_w_hi = _mm256_add_pd(acc_w_hi, w_hi);
                acc_wy_lo = _mm256_add_pd(acc_wy_lo, p_lo);
                acc_wy_hi = _mm256_add_pd(acc_wy_hi, p_hi);
                base += 8;
            }
            let mut sum_w = reduce_8_f64(acc_w_lo, acc_w_hi);
            let mut sum_wy = reduce_8_f64(acc_wy_lo, acc_wy_hi);
            for &r_u32 in &rows[main_end..m] {
                let r = r_u32 as usize;
                let wi = w[r];
                sum_w += wi;
                sum_wy += wi * values[r];
            }
            (sum_w, sum_wy)
        } else {
            let mut acc_wy_lo = _mm256_setzero_pd();
            let mut acc_wy_hi = _mm256_setzero_pd();
            let mut base = 0usize;
            while base < main_end {
                let y_lo = gather_4_f64(values, rows, base);
                let y_hi = gather_4_f64(values, rows, base + 4);
                acc_wy_lo = _mm256_add_pd(acc_wy_lo, y_lo);
                acc_wy_hi = _mm256_add_pd(acc_wy_hi, y_hi);
                base += 8;
            }
            let mut sum_wy = reduce_8_f64(acc_wy_lo, acc_wy_hi);
            for &r_u32 in &rows[main_end..m] {
                sum_wy += values[r_u32 as usize];
            }
            (f64::from(m as u32), sum_wy)
        }
    }

    #[allow(clippy::too_many_arguments)]
    #[target_feature(enable = "avx2")]
    pub(super) fn accumulate_split_stats_f64(
        rows: &[u32],
        values: &[f64],
        weights: Option<&[f64]>,
        column: PartitionColumn<'_>,
        decision: SplitDecision<'_>,
        lut: &[u64; 4],
        part_backend: ResolvedPartitionBackend,
    ) -> Result<SplitSufficientStatsF64> {
        let m = rows.len();
        let num_rows = column.num_rows();
        let mut left_count = 0u32;
        let mut l_wy_lo = _mm256_setzero_pd();
        let mut l_wy_hi = _mm256_setzero_pd();
        let mut r_wy_lo = _mm256_setzero_pd();
        let mut r_wy_hi = _mm256_setzero_pd();
        let mut l_w_lo = _mm256_setzero_pd();
        let mut l_w_hi = _mm256_setzero_pd();
        let mut r_w_lo = _mm256_setzero_pd();
        let mut r_w_hi = _mm256_setzero_pd();
        let mut tail_left_bits = [0u64; 8];
        let mut tail_offset_in_block = 0usize;
        let mut tail_rows: &[u32] = &[];

        for chunk in rows.chunks(DECISION_BLOCK_ROWS) {
            let (left_bits, block_left_u16) =
                eval_block_dispatch(chunk, column, decision, lut, part_backend)
                    .map_err(|e| e.into_arbor_error(num_rows))?;
            left_count += u32::from(block_left_u16);

            let chunk_main = chunk.len() & !7;
            let steps = chunk_main >> 3;
            if let Some(w) = weights {
                for step in 0..steps {
                    let left_mask = ((left_bits[step >> 3] >> ((step & 7) << 3)) & 0xFF) as u8;
                    let lm_lo = nibble_to_left_mask_4(left_mask & 0x0F);
                    let lm_hi = nibble_to_left_mask_4(left_mask >> 4);
                    let base = step << 3;
                    let w_lo = gather_4_f64(w, chunk, base);
                    let w_hi = gather_4_f64(w, chunk, base + 4);
                    let y_lo = gather_4_f64(values, chunk, base);
                    let y_hi = gather_4_f64(values, chunk, base + 4);
                    let p_lo = _mm256_mul_pd(w_lo, y_lo);
                    let p_hi = _mm256_mul_pd(w_hi, y_hi);
                    l_w_lo = _mm256_add_pd(l_w_lo, _mm256_and_pd(lm_lo, w_lo));
                    r_w_lo = _mm256_add_pd(r_w_lo, _mm256_andnot_pd(lm_lo, w_lo));
                    l_w_hi = _mm256_add_pd(l_w_hi, _mm256_and_pd(lm_hi, w_hi));
                    r_w_hi = _mm256_add_pd(r_w_hi, _mm256_andnot_pd(lm_hi, w_hi));
                    l_wy_lo = _mm256_add_pd(l_wy_lo, _mm256_and_pd(lm_lo, p_lo));
                    r_wy_lo = _mm256_add_pd(r_wy_lo, _mm256_andnot_pd(lm_lo, p_lo));
                    l_wy_hi = _mm256_add_pd(l_wy_hi, _mm256_and_pd(lm_hi, p_hi));
                    r_wy_hi = _mm256_add_pd(r_wy_hi, _mm256_andnot_pd(lm_hi, p_hi));
                }
            } else {
                for step in 0..steps {
                    let left_mask = ((left_bits[step >> 3] >> ((step & 7) << 3)) & 0xFF) as u8;
                    let lm_lo = nibble_to_left_mask_4(left_mask & 0x0F);
                    let lm_hi = nibble_to_left_mask_4(left_mask >> 4);
                    let base = step << 3;
                    let y_lo = gather_4_f64(values, chunk, base);
                    let y_hi = gather_4_f64(values, chunk, base + 4);
                    l_wy_lo = _mm256_add_pd(l_wy_lo, _mm256_and_pd(lm_lo, y_lo));
                    r_wy_lo = _mm256_add_pd(r_wy_lo, _mm256_andnot_pd(lm_lo, y_lo));
                    l_wy_hi = _mm256_add_pd(l_wy_hi, _mm256_and_pd(lm_hi, y_hi));
                    r_wy_hi = _mm256_add_pd(r_wy_hi, _mm256_andnot_pd(lm_hi, y_hi));
                }
            }
            if chunk_main < chunk.len() {
                tail_left_bits = left_bits;
                tail_offset_in_block = chunk_main;
                tail_rows = &chunk[chunk_main..];
            }
        }

        let mut l_sum_wy = reduce_8_f64(l_wy_lo, l_wy_hi);
        let mut r_sum_wy = reduce_8_f64(r_wy_lo, r_wy_hi);
        let right_count = (m as u32) - left_count;
        let (mut l_sum_w, mut r_sum_w) = if weights.is_some() {
            (reduce_8_f64(l_w_lo, l_w_hi), reduce_8_f64(r_w_lo, r_w_hi))
        } else {
            (f64::from(left_count), f64::from(right_count))
        };

        if let Some(w) = weights {
            for (i, &r_u32) in tail_rows.iter().enumerate() {
                let bit_pos = tail_offset_in_block + i;
                let go_left = ((tail_left_bits[bit_pos >> 6] >> (bit_pos & 63)) & 1) != 0;
                let r = r_u32 as usize;
                let wi = w[r];
                let prod = wi * values[r];
                if go_left {
                    l_sum_w += wi;
                    l_sum_wy += prod;
                } else {
                    r_sum_w += wi;
                    r_sum_wy += prod;
                }
            }
        } else {
            for (i, &r_u32) in tail_rows.iter().enumerate() {
                let bit_pos = tail_offset_in_block + i;
                let go_left = ((tail_left_bits[bit_pos >> 6] >> (bit_pos & 63)) & 1) != 0;
                let v = values[r_u32 as usize];
                if go_left {
                    l_sum_wy += v;
                } else {
                    r_sum_wy += v;
                }
            }
        }

        Ok(SplitSufficientStatsF64 {
            left_count,
            left_sum_w: l_sum_w,
            left_sum_wy: l_sum_wy,
            right_count,
            right_sum_w: r_sum_w,
            right_sum_wy: r_sum_wy,
        })
    }

    #[target_feature(enable = "avx2")]
    pub(super) fn accumulate_leaf_stats_by_id_f64(
        leaf_ids: &[u32],
        values: &[f64],
        weights: Option<&[f64]>,
        num_leaves: usize,
        out_counts: &mut [u32],
        out_sum_w: &mut [f64],
        out_sum_wy: &mut [f64],
    ) {
        out_counts[..num_leaves].fill(0);
        out_sum_w[..num_leaves].fill(0.0);
        out_sum_wy[..num_leaves].fill(0.0);
        let m = leaf_ids.len();
        if m == 0 {
            return;
        }
        if let Some(w) = weights {
            let mut wy_tile = CacheLineAligned::new([0.0_f64; LEAF_STATS_TILE_LEN]);
            let mut base = 0usize;
            while base < m {
                let tile_len = (m - base).min(LEAF_STATS_TILE_LEN);
                let mut k = 0usize;
                while k + 4 <= tile_len {
                    let vw = load_f64_4(w, base + k);
                    let vy = load_f64_4(values, base + k);
                    store_f64_4(&mut wy_tile.value, k, _mm256_mul_pd(vw, vy));
                    k += 4;
                }
                while k < tile_len {
                    wy_tile.value[k] = w[base + k] * values[base + k];
                    k += 1;
                }
                for j in 0..tile_len {
                    let lid = leaf_ids[base + j] as usize;
                    out_counts[lid] += 1;
                    out_sum_w[lid] += w[base + j];
                    out_sum_wy[lid] += wy_tile.value[j];
                }
                base += tile_len;
            }
        } else {
            for i in 0..m {
                let lid = leaf_ids[i] as usize;
                out_counts[lid] += 1;
                out_sum_wy[lid] += values[i];
            }
            if m <= i32::MAX as usize {
                let mut l = 0usize;
                while l + 4 <= num_leaves {
                    let vc = load_u32_4(out_counts, l);
                    store_f64_4(out_sum_w, l, _mm256_cvtepi32_pd(vc));
                    l += 4;
                }
                while l < num_leaves {
                    out_sum_w[l] = f64::from(out_counts[l]);
                    l += 1;
                }
            } else {
                for l in 0..num_leaves {
                    out_sum_w[l] = f64::from(out_counts[l]);
                }
            }
        }
    }
}

// ============================================================================
// x86_64 AVX-512 Kernels for General C-Channel Histograms & 27B Sufficient Stats
// ============================================================================

#[cfg(target_arch = "x86_64")]
mod channel_simd_avx512 {
    use core::arch::x86_64::{
        __m128d, __m128i, __m256, __m256d, __m512d, __m512i, __mmask8, _CMP_LE_OQ, _CMP_LT_OQ,
        _mm_add_pd, _mm_add_sd, _mm_castsi128_ps, _mm_cvtps_pd, _mm_cvtsd_f64, _mm_loadl_epi64,
        _mm_loadu_pd, _mm_loadu_ps, _mm_storeu_pd, _mm_unpackhi_pd, _mm256_add_pd,
        _mm256_castpd256_pd128, _mm256_cvtps_pd, _mm256_extractf128_pd, _mm256_loadu_pd,
        _mm256_loadu_ps, _mm256_storeu_pd, _mm512_add_epi32, _mm512_add_pd, _mm512_andnot_pd,
        _mm512_castpd512_pd256, _mm512_extractf64x4_pd, _mm512_loadu_pd, _mm512_loadu_si512,
        _mm512_mul_pd, _mm512_set1_pd, _mm512_setzero_pd, _mm512_storeu_pd, _mm512_storeu_si512,
        _mm512_sub_pd,
    };
    #[cfg(not(miri))]
    use core::arch::x86_64::{
        __m256i, _mm256_loadu_si256, _mm512_cmp_pd_mask, _mm512_cvtepu32_pd, _mm512_cvtps_pd,
        _mm512_i32gather_pd, _mm512_mask_add_pd, _mm512_max_pd,
    };
    #[cfg(miri)]
    use core::arch::x86_64::{
        _mm256_castps256_ps128, _mm256_cmp_pd, _mm256_extractf128_ps, _mm256_max_pd,
        _mm256_movemask_pd, _mm512_insertf64x4,
    };
    use core::ops::Range;

    use super::{
        CANCELLATION_RATIO_LIMIT, CHANNEL_HIST_L1D_TILE_F64, ChannelEffectiveLut,
        LEAF_STATS_TILE_LEN, SplitSufficientStatsF64, channel_tile_width,
        check_channel_cancellation_f64, count_overflow_error, invalid_bin_error, oob_row_error,
        should_tile_channels, unpack_u4_nibble,
    };
    use crate::dataset::{
        BundledColumn, FeatureColumn, FeatureColumnMeta, INACTIVE_BUNDLE_BIN_SLOT,
    };
    use crate::error::{ArborError, Result};
    use crate::kernels::histogram::SubtractionStatus;
    use crate::parallel::CacheLineAligned;
    use crate::partition::{
        DECISION_BLOCK_ROWS, PartitionColumn, ResolvedPartitionBackend, SplitDecision,
        eval_block_dispatch,
    };

    // ---- Single-Op Strict-Provenance Load/Store Helpers (Zero Masked Stores) ----

    #[inline]
    #[target_feature(enable = "avx512f,avx512dq,avx512vl")]
    #[allow(unsafe_code)]
    fn load_f64_2(slice: &[f64], off: usize) -> __m128d {
        let sub = &slice[off..off + 2];
        let ptr = sub.as_ptr();
        // SAFETY: `sub` spans 2 live initialized `f64`s (16B provenance).
        unsafe { _mm_loadu_pd(ptr) }
    }

    #[inline]
    #[target_feature(enable = "avx512f,avx512dq,avx512vl")]
    #[allow(unsafe_code)]
    fn store_f64_2(slice: &mut [f64], off: usize, v: __m128d) {
        let sub = &mut slice[off..off + 2];
        let ptr = sub.as_mut_ptr();
        // SAFETY: `sub` spans 2 live writable `f64`s (16B provenance).
        unsafe { _mm_storeu_pd(ptr, v) };
    }

    #[inline]
    #[target_feature(enable = "avx512f,avx512dq,avx512vl")]
    #[allow(unsafe_code)]
    fn load_f64_4(slice: &[f64], off: usize) -> __m256d {
        let sub = &slice[off..off + 4];
        let ptr = sub.as_ptr();
        // SAFETY: `sub` spans 4 live initialized `f64`s (32B provenance).
        unsafe { _mm256_loadu_pd(ptr) }
    }

    #[inline]
    #[target_feature(enable = "avx512f,avx512dq,avx512vl")]
    #[allow(unsafe_code)]
    fn store_f64_4(slice: &mut [f64], off: usize, v: __m256d) {
        let sub = &mut slice[off..off + 4];
        let ptr = sub.as_mut_ptr();
        // SAFETY: `sub` spans 4 live writable `f64`s (32B provenance).
        unsafe { _mm256_storeu_pd(ptr, v) };
    }

    #[inline]
    #[target_feature(enable = "avx512f,avx512dq,avx512vl")]
    #[allow(unsafe_code)]
    fn load_f64_8(slice: &[f64], off: usize) -> __m512d {
        let sub = &slice[off..off + 8];
        let ptr = sub.as_ptr();
        // SAFETY: `sub` spans 8 live initialized `f64`s (64B provenance).
        unsafe { _mm512_loadu_pd(ptr) }
    }

    #[inline]
    #[target_feature(enable = "avx512f,avx512dq,avx512vl")]
    #[allow(unsafe_code)]
    fn store_f64_8(slice: &mut [f64], off: usize, v: __m512d) {
        let sub = &mut slice[off..off + 8];
        let ptr = sub.as_mut_ptr();
        // SAFETY: `sub` spans 8 live writable `f64`s (64B provenance).
        unsafe { _mm512_storeu_pd(ptr, v) };
    }

    #[inline]
    #[target_feature(enable = "avx512f,avx512dq,avx512vl")]
    fn cvtps_pd_512(v: __m256) -> __m512d {
        #[cfg(not(miri))]
        {
            _mm512_cvtps_pd(v)
        }
        #[cfg(miri)]
        {
            let lo = _mm256_cvtps_pd(_mm256_castps256_ps128(v));
            let hi = _mm256_cvtps_pd(_mm256_extractf128_ps::<1>(v));
            let mut out = _mm512_setzero_pd();
            out = _mm512_insertf64x4::<0>(out, lo);
            _mm512_insertf64x4::<1>(out, hi)
        }
    }

    #[inline]
    #[target_feature(enable = "avx512f,avx512dq,avx512vl")]
    #[allow(unsafe_code)]
    fn load_f32_2_widen(slice: &[f32], off: usize) -> __m128d {
        let sub = &slice[off..off + 2];
        let ptr = sub.as_ptr().cast::<__m128i>();
        // SAFETY: `sub` spans 2 live initialized `f32`s (8B provenance).
        let raw = unsafe { _mm_loadl_epi64(ptr) };
        _mm_cvtps_pd(_mm_castsi128_ps(raw))
    }

    #[inline]
    #[target_feature(enable = "avx512f,avx512dq,avx512vl")]
    #[allow(unsafe_code)]
    fn load_f32_4_widen(slice: &[f32], off: usize) -> __m256d {
        let sub = &slice[off..off + 4];
        let ptr = sub.as_ptr();
        // SAFETY: `sub` spans 4 live initialized `f32`s (16B provenance).
        let v = unsafe { _mm_loadu_ps(ptr) };
        _mm256_cvtps_pd(v)
    }

    #[inline]
    #[target_feature(enable = "avx512f,avx512dq,avx512vl")]
    #[allow(unsafe_code)]
    fn load_f32_8_widen(slice: &[f32], off: usize) -> __m512d {
        let sub = &slice[off..off + 8];
        let ptr = sub.as_ptr();
        // SAFETY: `sub` spans 8 live initialized `f32`s (32B provenance).
        let v = unsafe { _mm256_loadu_ps(ptr) };
        cvtps_pd_512(v)
    }

    #[inline]
    #[target_feature(enable = "avx512f,avx512dq,avx512vl")]
    #[allow(unsafe_code)]
    fn load_u32_16(slice: &[u32], off: usize) -> __m512i {
        let sub = &slice[off..off + 16];
        let ptr = sub.as_ptr().cast::<__m512i>();
        // SAFETY: `sub` spans 16 live initialized `u32`s (64B provenance).
        unsafe { _mm512_loadu_si512(ptr) }
    }

    #[inline]
    #[target_feature(enable = "avx512f,avx512dq,avx512vl")]
    #[allow(unsafe_code)]
    fn store_u32_16(slice: &mut [u32], off: usize, v: __m512i) {
        let sub = &mut slice[off..off + 16];
        let ptr = sub.as_mut_ptr().cast::<__m512i>();
        // SAFETY: `sub` spans 16 live writable `u32`s (64B provenance).
        unsafe { _mm512_storeu_si512(ptr, v) };
    }

    #[cfg(not(miri))]
    #[inline]
    #[target_feature(enable = "avx512f,avx512dq,avx512vl")]
    #[allow(unsafe_code)]
    fn load_u32_8(slice: &[u32], off: usize) -> __m256i {
        let sub = &slice[off..off + 8];
        let ptr = sub.as_ptr().cast::<__m256i>();
        // SAFETY: `sub` spans 8 live initialized `u32`s (32B provenance).
        unsafe { _mm256_loadu_si256(ptr) }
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
            let a_lo = _mm512_castpd512_pd256(a);
            let a_hi = _mm512_extractf64x4_pd::<1>(a);
            let b_lo = _mm512_castpd512_pd256(b);
            let b_hi = _mm512_extractf64x4_pd::<1>(b);
            let lo = _mm256_movemask_pd(_mm256_cmp_pd::<IMM8>(a_lo, b_lo)) as u8;
            let hi = _mm256_movemask_pd(_mm256_cmp_pd::<IMM8>(a_hi, b_hi)) as u8;
            lo | (hi << 4)
        }
    }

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
            let mut out = _mm512_setzero_pd();
            out = _mm512_insertf64x4::<0>(out, lo);
            _mm512_insertf64x4::<1>(out, hi)
        }
    }

    #[inline]
    #[target_feature(enable = "avx512f,avx512dq,avx512vl")]
    fn mask_add_pd_512(acc: __m512d, k: __mmask8, term: __m512d) -> __m512d {
        #[cfg(not(miri))]
        {
            _mm512_mask_add_pd(acc, k, acc, term)
        }
        #[cfg(miri)]
        {
            let mut a = [0.0_f64; 8];
            let mut b = [0.0_f64; 8];
            store_f64_8(&mut a, 0, acc);
            store_f64_8(&mut b, 0, term);
            for l in 0..8 {
                if ((k >> l) & 1) != 0 {
                    a[l] += b[l];
                }
            }
            load_f64_8(&a, 0)
        }
    }

    /// Unmasked width-decomposed (`8 / 4 / 2 / 1`) `f64 += f64` row accumulation.
    #[inline]
    #[target_feature(enable = "avx512f,avx512dq,avx512vl")]
    pub(super) fn accum_f64_row(
        dst: &mut [f64],
        dst_off: usize,
        src: &[f64],
        src_off: usize,
        c_len: usize,
    ) {
        let mut c = 0usize;
        while c + 8 <= c_len {
            let h = load_f64_8(dst, dst_off + c);
            let s = load_f64_8(src, src_off + c);
            store_f64_8(dst, dst_off + c, _mm512_add_pd(h, s));
            c += 8;
        }
        let rem = c_len - c;
        if (rem & 4) != 0 {
            let h = load_f64_4(dst, dst_off + c);
            let s = load_f64_4(src, src_off + c);
            store_f64_4(dst, dst_off + c, _mm256_add_pd(h, s));
            c += 4;
        }
        if (rem & 2) != 0 {
            let h = load_f64_2(dst, dst_off + c);
            let s = load_f64_2(src, src_off + c);
            store_f64_2(dst, dst_off + c, _mm_add_pd(h, s));
            c += 2;
        }
        if (rem & 1) != 0 {
            dst[dst_off + c] += src[src_off + c];
        }
    }

    /// Unmasked width-decomposed (`8 / 4 / 2 / 1`) widening `f64 += f64::from(f32)` row accumulation.
    #[inline]
    #[target_feature(enable = "avx512f,avx512dq,avx512vl")]
    pub(super) fn accum_f32_row(
        dst: &mut [f64],
        dst_off: usize,
        src: &[f32],
        src_off: usize,
        c_len: usize,
    ) {
        let mut c = 0usize;
        while c + 8 <= c_len {
            let h = load_f64_8(dst, dst_off + c);
            let s = load_f32_8_widen(src, src_off + c);
            store_f64_8(dst, dst_off + c, _mm512_add_pd(h, s));
            c += 8;
        }
        let rem = c_len - c;
        if (rem & 4) != 0 {
            let h = load_f64_4(dst, dst_off + c);
            let s = load_f32_4_widen(src, src_off + c);
            store_f64_4(dst, dst_off + c, _mm256_add_pd(h, s));
            c += 4;
        }
        if (rem & 2) != 0 {
            let h = load_f64_2(dst, dst_off + c);
            let s = load_f32_2_widen(src, src_off + c);
            store_f64_2(dst, dst_off + c, _mm_add_pd(h, s));
            c += 2;
        }
        if (rem & 1) != 0 {
            dst[dst_off + c] += f64::from(src[src_off + c]);
        }
    }

    /// Returns `true` iff any of the 8 lanes triggers `check_channel_cancellation_f64`.
    #[inline]
    #[target_feature(enable = "avx512f,avx512dq,avx512vl")]
    fn check_cancel_8(p: __m512d, s: __m512d, d: __m512d) -> bool {
        let sign_mask = _mm512_set1_pd(-0.0_f64);
        let pos_inf = _mm512_set1_pd(f64::INFINITY);
        let ratio = _mm512_set1_pd(CANCELLATION_RATIO_LIMIT);
        let abs_p = _mm512_andnot_pd(sign_mask, p);
        let abs_s = _mm512_andnot_pd(sign_mask, s);
        let abs_d = _mm512_andnot_pd(sign_mask, d);
        let fin_ok = cmp_pd_mask_512::<_CMP_LT_OQ>(abs_d, pos_inf);
        let max_mag = max_pd_512(abs_p, abs_s);
        let ratio_ok = cmp_pd_mask_512::<_CMP_LE_OQ>(max_mag, _mm512_mul_pd(ratio, abs_d));
        (fin_ok & ratio_ok) != 0xFF
    }

    #[target_feature(enable = "avx512f,avx512dq,avx512vl")]
    pub(super) fn sum_contiguous_f32(
        ordered: &[f32],
        len: usize,
        c_channels: usize,
        block_size: usize,
        out_sums: &mut [f64],
    ) {
        out_sums[..c_channels].fill(0.0);
        if len == 0 {
            return;
        }
        let bs = block_size.max(1);
        let num_blocks = len.div_ceil(bs);
        let mut local = CacheLineAligned::new([0.0_f64; 32]);
        for b in 0..num_blocks {
            let s = b * bs;
            let e = (s + bs).min(len);
            let mut c_base = 0usize;
            while c_base < c_channels {
                let chunk_c = (c_channels - c_base).min(32);
                local.value[..chunk_c].fill(0.0);
                for pos in s..e {
                    accum_f32_row(
                        &mut local.value,
                        0,
                        ordered,
                        pos * c_channels + c_base,
                        chunk_c,
                    );
                }
                accum_f64_row(out_sums, c_base, &local.value, 0, chunk_c);
                c_base += chunk_c;
            }
        }
    }

    #[target_feature(enable = "avx512f,avx512dq,avx512vl")]
    pub(super) fn sum_contiguous_f64(
        ordered: &[f64],
        len: usize,
        c_channels: usize,
        block_size: usize,
        out_sums: &mut [f64],
    ) {
        out_sums[..c_channels].fill(0.0);
        if len == 0 {
            return;
        }
        let bs = block_size.max(1);
        let num_blocks = len.div_ceil(bs);
        let mut local = CacheLineAligned::new([0.0_f64; 32]);
        for b in 0..num_blocks {
            let s = b * bs;
            let e = (s + bs).min(len);
            let mut c_base = 0usize;
            while c_base < c_channels {
                let chunk_c = (c_channels - c_base).min(32);
                local.value[..chunk_c].fill(0.0);
                for pos in s..e {
                    accum_f64_row(
                        &mut local.value,
                        0,
                        ordered,
                        pos * c_channels + c_base,
                        chunk_c,
                    );
                }
                accum_f64_row(out_sums, c_base, &local.value, 0, chunk_c);
                c_base += chunk_c;
            }
        }
    }

    #[target_feature(enable = "avx512f,avx512dq,avx512vl")]
    pub(super) fn sum_indexed_f32(
        row_channels: &[f32],
        indices: &[u32],
        c_channels: usize,
        block_size: usize,
        out_sums: &mut [f64],
    ) {
        let len = indices.len();
        out_sums[..c_channels].fill(0.0);
        if len == 0 {
            return;
        }
        let bs = block_size.max(1);
        let num_blocks = len.div_ceil(bs);
        let mut local = CacheLineAligned::new([0.0_f64; 32]);
        for b in 0..num_blocks {
            let s = b * bs;
            let e = (s + bs).min(len);
            let mut c_base = 0usize;
            while c_base < c_channels {
                let chunk_c = (c_channels - c_base).min(32);
                local.value[..chunk_c].fill(0.0);
                for &r_u32 in &indices[s..e] {
                    accum_f32_row(
                        &mut local.value,
                        0,
                        row_channels,
                        (r_u32 as usize) * c_channels + c_base,
                        chunk_c,
                    );
                }
                accum_f64_row(out_sums, c_base, &local.value, 0, chunk_c);
                c_base += chunk_c;
            }
        }
    }

    #[target_feature(enable = "avx512f,avx512dq,avx512vl")]
    pub(super) fn sum_indexed_f64(
        row_channels: &[f64],
        indices: &[u32],
        c_channels: usize,
        block_size: usize,
        out_sums: &mut [f64],
    ) {
        let len = indices.len();
        out_sums[..c_channels].fill(0.0);
        if len == 0 {
            return;
        }
        let bs = block_size.max(1);
        let num_blocks = len.div_ceil(bs);
        let mut local = CacheLineAligned::new([0.0_f64; 32]);
        for b in 0..num_blocks {
            let s = b * bs;
            let e = (s + bs).min(len);
            let mut c_base = 0usize;
            while c_base < c_channels {
                let chunk_c = (c_channels - c_base).min(32);
                local.value[..chunk_c].fill(0.0);
                for &r_u32 in &indices[s..e] {
                    accum_f64_row(
                        &mut local.value,
                        0,
                        row_channels,
                        (r_u32 as usize) * c_channels + c_base,
                        chunk_c,
                    );
                }
                accum_f64_row(out_sums, c_base, &local.value, 0, chunk_c);
                c_base += chunk_c;
            }
        }
    }

    #[target_feature(enable = "avx512f,avx512dq,avx512vl")]
    pub(super) fn reconstruct_mfb(
        sums: &mut [f64],
        counts: &mut [u32],
        nb: usize,
        mfb: usize,
        c_channels: usize,
        node_sums: &[f64],
        node_count: u32,
    ) -> SubtractionStatus {
        let mut other_cnt = 0u64;
        for (b, &cnt) in counts.iter().enumerate().take(nb) {
            if b != mfb {
                other_cnt += u64::from(cnt);
            }
        }
        if other_cnt > u64::from(node_count) {
            return SubtractionStatus::NeedsRecompute;
        }
        let mfb_cnt = node_count - (other_cnt as u32);
        counts[mfb] = mfb_cnt;
        let mfb_off = mfb * c_channels;
        if mfb_cnt == 0 {
            sums[mfb_off..mfb_off + c_channels].fill(0.0);
            return SubtractionStatus::Exact;
        }
        if other_cnt == 0 {
            for c in 0..c_channels {
                let v = node_sums[c];
                if !v.is_finite() {
                    return SubtractionStatus::NeedsRecompute;
                }
                sums[mfb_off + c] = v;
            }
            return SubtractionStatus::Exact;
        }

        let mut c = 0usize;
        while c + 8 <= c_channels {
            let mut acc = _mm512_setzero_pd();
            for (b, &cnt) in counts.iter().enumerate().take(nb) {
                if b != mfb && cnt > 0 {
                    acc = _mm512_add_pd(acc, load_f64_8(sums, b * c_channels + c));
                }
            }
            let p = load_f64_8(node_sums, c);
            let d = _mm512_sub_pd(p, acc);
            if check_cancel_8(p, acc, d) {
                return SubtractionStatus::NeedsRecompute;
            }
            store_f64_8(sums, mfb_off + c, d);
            c += 8;
        }
        while c < c_channels {
            let mut acc = 0.0_f64;
            for (b, &cnt) in counts.iter().enumerate().take(nb) {
                if b != mfb && cnt > 0 {
                    acc += sums[b * c_channels + c];
                }
            }
            let p = node_sums[c];
            let d = p - acc;
            if check_channel_cancellation_f64(p, acc, d) {
                return SubtractionStatus::NeedsRecompute;
            }
            sums[mfb_off + c] = d;
            c += 1;
        }
        SubtractionStatus::Exact
    }

    #[target_feature(enable = "avx512f,avx512dq,avx512vl")]
    pub(super) fn merge_in_place(
        dst_sums: &mut [f64],
        dst_counts: &mut [u32],
        src_sums: &[f64],
        src_counts: &[u32],
        nb: usize,
        c_channels: usize,
    ) -> Result<()> {
        const CTX: &str = "merge_channel_histograms_in_place";
        for b in 0..nb {
            if dst_counts[b].checked_add(src_counts[b]).is_none() {
                return Err(count_overflow_error(CTX, b, dst_counts[b], src_counts[b]));
            }
        }
        let mut b = 0usize;
        while b + 16 <= nb {
            let vd = load_u32_16(dst_counts, b);
            let vs = load_u32_16(src_counts, b);
            store_u32_16(dst_counts, b, _mm512_add_epi32(vd, vs));
            b += 16;
        }
        while b < nb {
            dst_counts[b] += src_counts[b];
            b += 1;
        }
        let total = nb * c_channels;
        accum_f64_row(dst_sums, 0, src_sums, 0, total);
        Ok(())
    }

    #[allow(clippy::too_many_arguments)]
    #[target_feature(enable = "avx512f,avx512dq,avx512vl")]
    pub(super) fn subtract_out_of_place(
        parent_sums: &[f64],
        parent_counts: &[u32],
        built_sums: &[f64],
        built_counts: &[u32],
        nb: usize,
        c_channels: usize,
        out_sums: &mut [f64],
        out_counts: &mut [u32],
    ) -> SubtractionStatus {
        for b in 0..nb {
            let Some(dc) = parent_counts[b].checked_sub(built_counts[b]) else {
                return SubtractionStatus::NeedsRecompute;
            };
            out_counts[b] = dc;
            let off = b * c_channels;
            if dc == 0 {
                out_sums[off..off + c_channels].fill(0.0);
                continue;
            }
            let mut c = 0usize;
            while c + 8 <= c_channels {
                let p = load_f64_8(parent_sums, off + c);
                let s = load_f64_8(built_sums, off + c);
                let d = _mm512_sub_pd(p, s);
                if check_cancel_8(p, s, d) {
                    return SubtractionStatus::NeedsRecompute;
                }
                store_f64_8(out_sums, off + c, d);
                c += 8;
            }
            while c < c_channels {
                let p = parent_sums[off + c];
                let s = built_sums[off + c];
                let d = p - s;
                if check_channel_cancellation_f64(p, s, d) {
                    return SubtractionStatus::NeedsRecompute;
                }
                out_sums[off + c] = d;
                c += 1;
            }
        }
        SubtractionStatus::Exact
    }

    #[target_feature(enable = "avx512f,avx512dq,avx512vl")]
    pub(super) fn subtract_in_place(
        parent_in_out_sums: &mut [f64],
        parent_in_out_counts: &mut [u32],
        built_sums: &[f64],
        built_counts: &[u32],
        nb: usize,
        c_channels: usize,
    ) -> SubtractionStatus {
        for b in 0..nb {
            let Some(dc) = parent_in_out_counts[b].checked_sub(built_counts[b]) else {
                return SubtractionStatus::NeedsRecompute;
            };
            parent_in_out_counts[b] = dc;
            let off = b * c_channels;
            if dc == 0 {
                parent_in_out_sums[off..off + c_channels].fill(0.0);
                continue;
            }
            let mut c = 0usize;
            while c + 8 <= c_channels {
                let p = load_f64_8(parent_in_out_sums, off + c);
                let s = load_f64_8(built_sums, off + c);
                let d = _mm512_sub_pd(p, s);
                if check_cancel_8(p, s, d) {
                    return SubtractionStatus::NeedsRecompute;
                }
                store_f64_8(parent_in_out_sums, off + c, d);
                c += 8;
            }
            while c < c_channels {
                let p = parent_in_out_sums[off + c];
                let s = built_sums[off + c];
                let d = p - s;
                if check_channel_cancellation_f64(p, s, d) {
                    return SubtractionStatus::NeedsRecompute;
                }
                parent_in_out_sums[off + c] = d;
                c += 1;
            }
        }
        SubtractionStatus::Exact
    }

    macro_rules! impl_build_col_avx512 {
        ($contig_fn:ident, $indexed_fn:ident, $bundle_contig_fn:ident, $bundle_indexed_fn:ident, $ty:ty, $accum_fn:ident) => {
            #[allow(clippy::too_many_arguments)]
            #[target_feature(enable = "avx512f,avx512dq,avx512vl")]
            pub(super) fn $contig_fn(
                col: &FeatureColumn,
                meta: &FeatureColumnMeta,
                row_range: Range<usize>,
                ordered: &[$ty],
                c_channels: usize,
                node_sums: &[f64],
                reconstruct_sparse_mfb: bool,
                out_sums: &mut [f64],
                out_counts: &mut [u32],
            ) -> Result<()> {
                const CTX: &str = "build_channel_column_histogram_contiguous";
                let nb = usize::from(meta.num_bins);
                out_sums[..nb * c_channels].fill(0.0);
                out_counts[..nb].fill(0);
                let len = row_range.len();
                if len == 0 {
                    return Ok(());
                }
                let start = row_range.start;
                let end = row_range.end;
                let use_tile = should_tile_channels(nb, c_channels, len);

                match col {
                    FeatureColumn::Trivial { .. } => {
                        out_counts[0] = len as u32;
                        if reconstruct_sparse_mfb {
                            out_sums[..c_channels].copy_from_slice(&node_sums[..c_channels]);
                        } else {
                            for pos in 0..len {
                                $accum_fn(out_sums, 0, ordered, pos * c_channels, c_channels);
                            }
                        }
                    }
                    FeatureColumn::DenseU4 { packed_bins, .. } => {
                        if use_tile {
                            let c_tile = channel_tile_width(nb);
                            let mut tile =
                                CacheLineAligned::new([0.0_f64; CHANNEL_HIST_L1D_TILE_F64]);
                            let mut c_base = 0usize;
                            while c_base < c_channels {
                                let c_chunk = (c_channels - c_base).min(c_tile);
                                tile.value[..nb * c_chunk].fill(0.0);
                                if c_base == 0 {
                                    for pos in 0..len {
                                        let b =
                                            usize::from(unpack_u4_nibble(packed_bins, start + pos));
                                        if b >= nb {
                                            return Err(invalid_bin_error(
                                                CTX,
                                                pos,
                                                b as u16,
                                                meta.num_bins,
                                            ));
                                        }
                                        out_counts[b] += 1;
                                        $accum_fn(
                                            &mut tile.value,
                                            b * c_chunk,
                                            ordered,
                                            pos * c_channels,
                                            c_chunk,
                                        );
                                    }
                                } else {
                                    for pos in 0..len {
                                        let b =
                                            usize::from(unpack_u4_nibble(packed_bins, start + pos));
                                        $accum_fn(
                                            &mut tile.value,
                                            b * c_chunk,
                                            ordered,
                                            pos * c_channels + c_base,
                                            c_chunk,
                                        );
                                    }
                                }
                                for b in 0..nb {
                                    out_sums[b * c_channels + c_base
                                        ..b * c_channels + c_base + c_chunk]
                                        .copy_from_slice(
                                            &tile.value[b * c_chunk..(b + 1) * c_chunk],
                                        );
                                }
                                c_base += c_chunk;
                            }
                        } else {
                            for pos in 0..len {
                                let b = usize::from(unpack_u4_nibble(packed_bins, start + pos));
                                if b >= nb {
                                    return Err(invalid_bin_error(
                                        CTX,
                                        pos,
                                        b as u16,
                                        meta.num_bins,
                                    ));
                                }
                                out_counts[b] += 1;
                                $accum_fn(
                                    out_sums,
                                    b * c_channels,
                                    ordered,
                                    pos * c_channels,
                                    c_channels,
                                );
                            }
                        }
                    }
                    FeatureColumn::DenseU8 { bins } => {
                        let slice = &bins[start..end];
                        if use_tile {
                            let c_tile = channel_tile_width(nb);
                            let mut tile =
                                CacheLineAligned::new([0.0_f64; CHANNEL_HIST_L1D_TILE_F64]);
                            let mut c_base = 0usize;
                            while c_base < c_channels {
                                let c_chunk = (c_channels - c_base).min(c_tile);
                                tile.value[..nb * c_chunk].fill(0.0);
                                if c_base == 0 {
                                    for (pos, &b_u8) in slice.iter().enumerate() {
                                        let b = usize::from(b_u8);
                                        if b >= nb {
                                            return Err(invalid_bin_error(
                                                CTX,
                                                pos,
                                                u16::from(b_u8),
                                                meta.num_bins,
                                            ));
                                        }
                                        out_counts[b] += 1;
                                        $accum_fn(
                                            &mut tile.value,
                                            b * c_chunk,
                                            ordered,
                                            pos * c_channels,
                                            c_chunk,
                                        );
                                    }
                                } else {
                                    for (pos, &b_u8) in slice.iter().enumerate() {
                                        let b = usize::from(b_u8);
                                        $accum_fn(
                                            &mut tile.value,
                                            b * c_chunk,
                                            ordered,
                                            pos * c_channels + c_base,
                                            c_chunk,
                                        );
                                    }
                                }
                                for b in 0..nb {
                                    out_sums[b * c_channels + c_base
                                        ..b * c_channels + c_base + c_chunk]
                                        .copy_from_slice(
                                            &tile.value[b * c_chunk..(b + 1) * c_chunk],
                                        );
                                }
                                c_base += c_chunk;
                            }
                        } else {
                            for (pos, &b_u8) in slice.iter().enumerate() {
                                let b = usize::from(b_u8);
                                if b >= nb {
                                    return Err(invalid_bin_error(
                                        CTX,
                                        pos,
                                        u16::from(b_u8),
                                        meta.num_bins,
                                    ));
                                }
                                out_counts[b] += 1;
                                $accum_fn(
                                    out_sums,
                                    b * c_channels,
                                    ordered,
                                    pos * c_channels,
                                    c_channels,
                                );
                            }
                        }
                    }
                    FeatureColumn::DenseU16 { bins } => {
                        let slice = &bins[start..end];
                        if use_tile {
                            let c_tile = channel_tile_width(nb);
                            let mut tile =
                                CacheLineAligned::new([0.0_f64; CHANNEL_HIST_L1D_TILE_F64]);
                            let mut c_base = 0usize;
                            while c_base < c_channels {
                                let c_chunk = (c_channels - c_base).min(c_tile);
                                tile.value[..nb * c_chunk].fill(0.0);
                                if c_base == 0 {
                                    for (pos, &b_u16) in slice.iter().enumerate() {
                                        let b = usize::from(b_u16);
                                        if b >= nb {
                                            return Err(invalid_bin_error(
                                                CTX,
                                                pos,
                                                b_u16,
                                                meta.num_bins,
                                            ));
                                        }
                                        out_counts[b] += 1;
                                        $accum_fn(
                                            &mut tile.value,
                                            b * c_chunk,
                                            ordered,
                                            pos * c_channels,
                                            c_chunk,
                                        );
                                    }
                                } else {
                                    for (pos, &b_u16) in slice.iter().enumerate() {
                                        let b = usize::from(b_u16);
                                        $accum_fn(
                                            &mut tile.value,
                                            b * c_chunk,
                                            ordered,
                                            pos * c_channels + c_base,
                                            c_chunk,
                                        );
                                    }
                                }
                                for b in 0..nb {
                                    out_sums[b * c_channels + c_base
                                        ..b * c_channels + c_base + c_chunk]
                                        .copy_from_slice(
                                            &tile.value[b * c_chunk..(b + 1) * c_chunk],
                                        );
                                }
                                c_base += c_chunk;
                            }
                        } else {
                            for (pos, &b_u16) in slice.iter().enumerate() {
                                let b = usize::from(b_u16);
                                if b >= nb {
                                    return Err(invalid_bin_error(CTX, pos, b_u16, meta.num_bins));
                                }
                                out_counts[b] += 1;
                                $accum_fn(
                                    out_sums,
                                    b * c_channels,
                                    ordered,
                                    pos * c_channels,
                                    c_channels,
                                );
                            }
                        }
                    }
                    FeatureColumn::SparseU8 {
                        row_indices,
                        bins,
                        most_freq_bin,
                        ..
                    } => {
                        let mfb = usize::from(*most_freq_bin);
                        if mfb >= nb {
                            return Err(invalid_bin_error(
                                CTX,
                                0,
                                u16::from(*most_freq_bin),
                                meta.num_bins,
                            ));
                        }
                        let sp_start = row_indices.partition_point(|&r| (r as usize) < start);
                        let mut sp = sp_start;
                        while sp < row_indices.len() {
                            let r = row_indices[sp] as usize;
                            if r >= end {
                                break;
                            }
                            let b = usize::from(bins[sp]);
                            if b >= nb {
                                return Err(invalid_bin_error(
                                    CTX,
                                    r - start,
                                    b as u16,
                                    meta.num_bins,
                                ));
                            }
                            out_counts[b] += 1;
                            $accum_fn(
                                out_sums,
                                b * c_channels,
                                ordered,
                                (r - start) * c_channels,
                                c_channels,
                            );
                            sp += 1;
                        }
                        if reconstruct_sparse_mfb
                            && reconstruct_mfb(
                                out_sums, out_counts, nb, mfb, c_channels, node_sums, len as u32,
                            ) == SubtractionStatus::NeedsRecompute
                        {
                            let mfb_off = mfb * c_channels;
                            out_sums[mfb_off..mfb_off + c_channels].fill(0.0);
                            out_counts[mfb] = 0;
                            let mut sp2 = sp_start;
                            for pos in 0..len {
                                let r = start + pos;
                                while sp2 < row_indices.len() && (row_indices[sp2] as usize) < r {
                                    sp2 += 1;
                                }
                                if sp2 < row_indices.len() && (row_indices[sp2] as usize) == r {
                                    sp2 += 1;
                                } else {
                                    out_counts[mfb] += 1;
                                    $accum_fn(
                                        out_sums,
                                        mfb_off,
                                        ordered,
                                        pos * c_channels,
                                        c_channels,
                                    );
                                }
                            }
                        }
                    }
                    FeatureColumn::SparseU16 {
                        row_indices,
                        bins,
                        most_freq_bin,
                        ..
                    } => {
                        let mfb = usize::from(*most_freq_bin);
                        if mfb >= nb {
                            return Err(invalid_bin_error(CTX, 0, *most_freq_bin, meta.num_bins));
                        }
                        let sp_start = row_indices.partition_point(|&r| (r as usize) < start);
                        let mut sp = sp_start;
                        while sp < row_indices.len() {
                            let r = row_indices[sp] as usize;
                            if r >= end {
                                break;
                            }
                            let b = usize::from(bins[sp]);
                            if b >= nb {
                                return Err(invalid_bin_error(
                                    CTX,
                                    r - start,
                                    b as u16,
                                    meta.num_bins,
                                ));
                            }
                            out_counts[b] += 1;
                            $accum_fn(
                                out_sums,
                                b * c_channels,
                                ordered,
                                (r - start) * c_channels,
                                c_channels,
                            );
                            sp += 1;
                        }
                        if reconstruct_sparse_mfb
                            && reconstruct_mfb(
                                out_sums, out_counts, nb, mfb, c_channels, node_sums, len as u32,
                            ) == SubtractionStatus::NeedsRecompute
                        {
                            let mfb_off = mfb * c_channels;
                            out_sums[mfb_off..mfb_off + c_channels].fill(0.0);
                            out_counts[mfb] = 0;
                            let mut sp2 = sp_start;
                            for pos in 0..len {
                                let r = start + pos;
                                while sp2 < row_indices.len() && (row_indices[sp2] as usize) < r {
                                    sp2 += 1;
                                }
                                if sp2 < row_indices.len() && (row_indices[sp2] as usize) == r {
                                    sp2 += 1;
                                } else {
                                    out_counts[mfb] += 1;
                                    $accum_fn(
                                        out_sums,
                                        mfb_off,
                                        ordered,
                                        pos * c_channels,
                                        c_channels,
                                    );
                                }
                            }
                        }
                    }
                }
                Ok(())
            }

            #[allow(clippy::too_many_arguments)]
            #[target_feature(enable = "avx512f,avx512dq,avx512vl")]
            pub(super) fn $indexed_fn(
                col: &FeatureColumn,
                meta: &FeatureColumnMeta,
                indices: &[u32],
                indices_sorted: bool,
                ordered: &[$ty],
                c_channels: usize,
                node_sums: &[f64],
                reconstruct_sparse_mfb: bool,
                out_sums: &mut [f64],
                out_counts: &mut [u32],
            ) -> Result<()> {
                const CTX: &str = "build_channel_column_histogram_indexed";
                let nb = usize::from(meta.num_bins);
                out_sums[..nb * c_channels].fill(0.0);
                out_counts[..nb].fill(0);
                let len = indices.len();
                if len == 0 {
                    return Ok(());
                }
                let num_rows = col.num_rows();
                let use_tile = should_tile_channels(nb, c_channels, len);

                match col {
                    FeatureColumn::Trivial { .. } => {
                        for &r_u32 in indices {
                            if (r_u32 as usize) >= num_rows {
                                return Err(oob_row_error(CTX, r_u32, num_rows));
                            }
                        }
                        out_counts[0] = len as u32;
                        if reconstruct_sparse_mfb {
                            out_sums[..c_channels].copy_from_slice(&node_sums[..c_channels]);
                        } else {
                            for pos in 0..len {
                                $accum_fn(out_sums, 0, ordered, pos * c_channels, c_channels);
                            }
                        }
                    }
                    FeatureColumn::DenseU4 { packed_bins, .. } => {
                        if use_tile {
                            let c_tile = channel_tile_width(nb);
                            let mut tile =
                                CacheLineAligned::new([0.0_f64; CHANNEL_HIST_L1D_TILE_F64]);
                            let mut c_base = 0usize;
                            while c_base < c_channels {
                                let c_chunk = (c_channels - c_base).min(c_tile);
                                tile.value[..nb * c_chunk].fill(0.0);
                                if c_base == 0 {
                                    for (pos, &r_u32) in indices.iter().enumerate() {
                                        let r = r_u32 as usize;
                                        if r >= num_rows {
                                            return Err(oob_row_error(CTX, r_u32, num_rows));
                                        }
                                        let b = usize::from(unpack_u4_nibble(packed_bins, r));
                                        if b >= nb {
                                            return Err(invalid_bin_error(
                                                CTX,
                                                pos,
                                                b as u16,
                                                meta.num_bins,
                                            ));
                                        }
                                        out_counts[b] += 1;
                                        $accum_fn(
                                            &mut tile.value,
                                            b * c_chunk,
                                            ordered,
                                            pos * c_channels,
                                            c_chunk,
                                        );
                                    }
                                } else {
                                    for (pos, &r_u32) in indices.iter().enumerate() {
                                        let b = usize::from(unpack_u4_nibble(
                                            packed_bins,
                                            r_u32 as usize,
                                        ));
                                        $accum_fn(
                                            &mut tile.value,
                                            b * c_chunk,
                                            ordered,
                                            pos * c_channels + c_base,
                                            c_chunk,
                                        );
                                    }
                                }
                                for b in 0..nb {
                                    out_sums[b * c_channels + c_base
                                        ..b * c_channels + c_base + c_chunk]
                                        .copy_from_slice(
                                            &tile.value[b * c_chunk..(b + 1) * c_chunk],
                                        );
                                }
                                c_base += c_chunk;
                            }
                        } else {
                            for (pos, &r_u32) in indices.iter().enumerate() {
                                let r = r_u32 as usize;
                                if r >= num_rows {
                                    return Err(oob_row_error(CTX, r_u32, num_rows));
                                }
                                let b = usize::from(unpack_u4_nibble(packed_bins, r));
                                if b >= nb {
                                    return Err(invalid_bin_error(
                                        CTX,
                                        pos,
                                        b as u16,
                                        meta.num_bins,
                                    ));
                                }
                                out_counts[b] += 1;
                                $accum_fn(
                                    out_sums,
                                    b * c_channels,
                                    ordered,
                                    pos * c_channels,
                                    c_channels,
                                );
                            }
                        }
                    }
                    FeatureColumn::DenseU8 { bins } => {
                        if use_tile {
                            let c_tile = channel_tile_width(nb);
                            let mut tile =
                                CacheLineAligned::new([0.0_f64; CHANNEL_HIST_L1D_TILE_F64]);
                            let mut c_base = 0usize;
                            while c_base < c_channels {
                                let c_chunk = (c_channels - c_base).min(c_tile);
                                tile.value[..nb * c_chunk].fill(0.0);
                                if c_base == 0 {
                                    for (pos, &r_u32) in indices.iter().enumerate() {
                                        let r = r_u32 as usize;
                                        if r >= num_rows {
                                            return Err(oob_row_error(CTX, r_u32, num_rows));
                                        }
                                        let b = usize::from(bins[r]);
                                        if b >= nb {
                                            return Err(invalid_bin_error(
                                                CTX,
                                                pos,
                                                b as u16,
                                                meta.num_bins,
                                            ));
                                        }
                                        out_counts[b] += 1;
                                        $accum_fn(
                                            &mut tile.value,
                                            b * c_chunk,
                                            ordered,
                                            pos * c_channels,
                                            c_chunk,
                                        );
                                    }
                                } else {
                                    for (pos, &r_u32) in indices.iter().enumerate() {
                                        let b = usize::from(bins[r_u32 as usize]);
                                        $accum_fn(
                                            &mut tile.value,
                                            b * c_chunk,
                                            ordered,
                                            pos * c_channels + c_base,
                                            c_chunk,
                                        );
                                    }
                                }
                                for b in 0..nb {
                                    out_sums[b * c_channels + c_base
                                        ..b * c_channels + c_base + c_chunk]
                                        .copy_from_slice(
                                            &tile.value[b * c_chunk..(b + 1) * c_chunk],
                                        );
                                }
                                c_base += c_chunk;
                            }
                        } else {
                            for (pos, &r_u32) in indices.iter().enumerate() {
                                let r = r_u32 as usize;
                                if r >= num_rows {
                                    return Err(oob_row_error(CTX, r_u32, num_rows));
                                }
                                let b = usize::from(bins[r]);
                                if b >= nb {
                                    return Err(invalid_bin_error(
                                        CTX,
                                        pos,
                                        b as u16,
                                        meta.num_bins,
                                    ));
                                }
                                out_counts[b] += 1;
                                $accum_fn(
                                    out_sums,
                                    b * c_channels,
                                    ordered,
                                    pos * c_channels,
                                    c_channels,
                                );
                            }
                        }
                    }
                    FeatureColumn::DenseU16 { bins } => {
                        if use_tile {
                            let c_tile = channel_tile_width(nb);
                            let mut tile =
                                CacheLineAligned::new([0.0_f64; CHANNEL_HIST_L1D_TILE_F64]);
                            let mut c_base = 0usize;
                            while c_base < c_channels {
                                let c_chunk = (c_channels - c_base).min(c_tile);
                                tile.value[..nb * c_chunk].fill(0.0);
                                if c_base == 0 {
                                    for (pos, &r_u32) in indices.iter().enumerate() {
                                        let r = r_u32 as usize;
                                        if r >= num_rows {
                                            return Err(oob_row_error(CTX, r_u32, num_rows));
                                        }
                                        let b = usize::from(bins[r]);
                                        if b >= nb {
                                            return Err(invalid_bin_error(
                                                CTX,
                                                pos,
                                                b as u16,
                                                meta.num_bins,
                                            ));
                                        }
                                        out_counts[b] += 1;
                                        $accum_fn(
                                            &mut tile.value,
                                            b * c_chunk,
                                            ordered,
                                            pos * c_channels,
                                            c_chunk,
                                        );
                                    }
                                } else {
                                    for (pos, &r_u32) in indices.iter().enumerate() {
                                        let b = usize::from(bins[r_u32 as usize]);
                                        $accum_fn(
                                            &mut tile.value,
                                            b * c_chunk,
                                            ordered,
                                            pos * c_channels + c_base,
                                            c_chunk,
                                        );
                                    }
                                }
                                for b in 0..nb {
                                    out_sums[b * c_channels + c_base
                                        ..b * c_channels + c_base + c_chunk]
                                        .copy_from_slice(
                                            &tile.value[b * c_chunk..(b + 1) * c_chunk],
                                        );
                                }
                                c_base += c_chunk;
                            }
                        } else {
                            for (pos, &r_u32) in indices.iter().enumerate() {
                                let r = r_u32 as usize;
                                if r >= num_rows {
                                    return Err(oob_row_error(CTX, r_u32, num_rows));
                                }
                                let b = usize::from(bins[r]);
                                if b >= nb {
                                    return Err(invalid_bin_error(
                                        CTX,
                                        pos,
                                        b as u16,
                                        meta.num_bins,
                                    ));
                                }
                                out_counts[b] += 1;
                                $accum_fn(
                                    out_sums,
                                    b * c_channels,
                                    ordered,
                                    pos * c_channels,
                                    c_channels,
                                );
                            }
                        }
                    }
                    FeatureColumn::SparseU8 {
                        row_indices,
                        bins,
                        most_freq_bin,
                        ..
                    } => {
                        let mfb = usize::from(*most_freq_bin);
                        if mfb >= nb {
                            return Err(invalid_bin_error(
                                CTX,
                                0,
                                u16::from(*most_freq_bin),
                                meta.num_bins,
                            ));
                        }
                        if indices_sorted {
                            let first_r = indices[0] as usize;
                            let mut sp = row_indices.partition_point(|&sr| (sr as usize) < first_r);
                            for (pos, &r_u32) in indices.iter().enumerate() {
                                let r = r_u32 as usize;
                                if r >= num_rows {
                                    return Err(oob_row_error(CTX, r_u32, num_rows));
                                }
                                if sp < row_indices.len() && (row_indices[sp] as usize) < r {
                                    let next = sp + 1;
                                    if next < row_indices.len() && (row_indices[next] as usize) < r
                                    {
                                        sp += row_indices[sp..]
                                            .partition_point(|&sr| (sr as usize) < r);
                                    } else {
                                        sp = next;
                                    }
                                }
                                if sp < row_indices.len() && (row_indices[sp] as usize) == r {
                                    let val = usize::from(bins[sp]);
                                    if val >= nb {
                                        return Err(invalid_bin_error(
                                            CTX,
                                            pos,
                                            val as u16,
                                            meta.num_bins,
                                        ));
                                    }
                                    out_counts[val] += 1;
                                    $accum_fn(
                                        out_sums,
                                        val * c_channels,
                                        ordered,
                                        pos * c_channels,
                                        c_channels,
                                    );
                                }
                            }
                        } else {
                            for (pos, &r_u32) in indices.iter().enumerate() {
                                if (r_u32 as usize) >= num_rows {
                                    return Err(oob_row_error(CTX, r_u32, num_rows));
                                }
                                if let Ok(sp) = row_indices.binary_search(&r_u32) {
                                    let val = usize::from(bins[sp]);
                                    if val >= nb {
                                        return Err(invalid_bin_error(
                                            CTX,
                                            pos,
                                            val as u16,
                                            meta.num_bins,
                                        ));
                                    }
                                    out_counts[val] += 1;
                                    $accum_fn(
                                        out_sums,
                                        val * c_channels,
                                        ordered,
                                        pos * c_channels,
                                        c_channels,
                                    );
                                }
                            }
                        }
                        if reconstruct_sparse_mfb
                            && reconstruct_mfb(
                                out_sums, out_counts, nb, mfb, c_channels, node_sums, len as u32,
                            ) == SubtractionStatus::NeedsRecompute
                        {
                            let mfb_off = mfb * c_channels;
                            out_sums[mfb_off..mfb_off + c_channels].fill(0.0);
                            out_counts[mfb] = 0;
                            if indices_sorted {
                                let first_r = indices[0] as usize;
                                let mut sp =
                                    row_indices.partition_point(|&sr| (sr as usize) < first_r);
                                for (pos, &r_u32) in indices.iter().enumerate() {
                                    let r = r_u32 as usize;
                                    if sp < row_indices.len() && (row_indices[sp] as usize) < r {
                                        let next = sp + 1;
                                        if next < row_indices.len()
                                            && (row_indices[next] as usize) < r
                                        {
                                            sp += row_indices[sp..]
                                                .partition_point(|&sr| (sr as usize) < r);
                                        } else {
                                            sp = next;
                                        }
                                    }
                                    if !(sp < row_indices.len() && (row_indices[sp] as usize) == r)
                                    {
                                        out_counts[mfb] += 1;
                                        $accum_fn(
                                            out_sums,
                                            mfb_off,
                                            ordered,
                                            pos * c_channels,
                                            c_channels,
                                        );
                                    }
                                }
                            } else {
                                for (pos, &r_u32) in indices.iter().enumerate() {
                                    if row_indices.binary_search(&r_u32).is_err() {
                                        out_counts[mfb] += 1;
                                        $accum_fn(
                                            out_sums,
                                            mfb_off,
                                            ordered,
                                            pos * c_channels,
                                            c_channels,
                                        );
                                    }
                                }
                            }
                        }
                    }
                    FeatureColumn::SparseU16 {
                        row_indices,
                        bins,
                        most_freq_bin,
                        ..
                    } => {
                        let mfb = usize::from(*most_freq_bin);
                        if mfb >= nb {
                            return Err(invalid_bin_error(CTX, 0, *most_freq_bin, meta.num_bins));
                        }
                        if indices_sorted {
                            let first_r = indices[0] as usize;
                            let mut sp = row_indices.partition_point(|&sr| (sr as usize) < first_r);
                            for (pos, &r_u32) in indices.iter().enumerate() {
                                let r = r_u32 as usize;
                                if r >= num_rows {
                                    return Err(oob_row_error(CTX, r_u32, num_rows));
                                }
                                if sp < row_indices.len() && (row_indices[sp] as usize) < r {
                                    let next = sp + 1;
                                    if next < row_indices.len() && (row_indices[next] as usize) < r
                                    {
                                        sp += row_indices[sp..]
                                            .partition_point(|&sr| (sr as usize) < r);
                                    } else {
                                        sp = next;
                                    }
                                }
                                if sp < row_indices.len() && (row_indices[sp] as usize) == r {
                                    let val = usize::from(bins[sp]);
                                    if val >= nb {
                                        return Err(invalid_bin_error(
                                            CTX,
                                            pos,
                                            val as u16,
                                            meta.num_bins,
                                        ));
                                    }
                                    out_counts[val] += 1;
                                    $accum_fn(
                                        out_sums,
                                        val * c_channels,
                                        ordered,
                                        pos * c_channels,
                                        c_channels,
                                    );
                                }
                            }
                        } else {
                            for (pos, &r_u32) in indices.iter().enumerate() {
                                if (r_u32 as usize) >= num_rows {
                                    return Err(oob_row_error(CTX, r_u32, num_rows));
                                }
                                if let Ok(sp) = row_indices.binary_search(&r_u32) {
                                    let val = usize::from(bins[sp]);
                                    if val >= nb {
                                        return Err(invalid_bin_error(
                                            CTX,
                                            pos,
                                            val as u16,
                                            meta.num_bins,
                                        ));
                                    }
                                    out_counts[val] += 1;
                                    $accum_fn(
                                        out_sums,
                                        val * c_channels,
                                        ordered,
                                        pos * c_channels,
                                        c_channels,
                                    );
                                }
                            }
                        }
                        if reconstruct_sparse_mfb
                            && reconstruct_mfb(
                                out_sums, out_counts, nb, mfb, c_channels, node_sums, len as u32,
                            ) == SubtractionStatus::NeedsRecompute
                        {
                            let mfb_off = mfb * c_channels;
                            out_sums[mfb_off..mfb_off + c_channels].fill(0.0);
                            out_counts[mfb] = 0;
                            if indices_sorted {
                                let first_r = indices[0] as usize;
                                let mut sp =
                                    row_indices.partition_point(|&sr| (sr as usize) < first_r);
                                for (pos, &r_u32) in indices.iter().enumerate() {
                                    let r = r_u32 as usize;
                                    if sp < row_indices.len() && (row_indices[sp] as usize) < r {
                                        let next = sp + 1;
                                        if next < row_indices.len()
                                            && (row_indices[next] as usize) < r
                                        {
                                            sp += row_indices[sp..]
                                                .partition_point(|&sr| (sr as usize) < r);
                                        } else {
                                            sp = next;
                                        }
                                    }
                                    if !(sp < row_indices.len() && (row_indices[sp] as usize) == r)
                                    {
                                        out_counts[mfb] += 1;
                                        $accum_fn(
                                            out_sums,
                                            mfb_off,
                                            ordered,
                                            pos * c_channels,
                                            c_channels,
                                        );
                                    }
                                }
                            } else {
                                for (pos, &r_u32) in indices.iter().enumerate() {
                                    if row_indices.binary_search(&r_u32).is_err() {
                                        out_counts[mfb] += 1;
                                        $accum_fn(
                                            out_sums,
                                            mfb_off,
                                            ordered,
                                            pos * c_channels,
                                            c_channels,
                                        );
                                    }
                                }
                            }
                        }
                    }
                }
                Ok(())
            }

            #[allow(clippy::too_many_arguments)]
            #[target_feature(enable = "avx512f,avx512dq,avx512vl")]
            pub(super) fn $bundle_contig_fn(
                col: &BundledColumn,
                row_range: Range<usize>,
                ordered: &[$ty],
                c_channels: usize,
                lut: &ChannelEffectiveLut<'_>,
                slot_len: usize,
                group_sums: &mut [f64],
                group_counts: &mut [u32],
                zero_output: bool,
            ) -> Result<()> {
                const CTX: &str = "accum_channel_bundle_raw_contiguous";
                if zero_output {
                    group_sums[..slot_len * c_channels].fill(0.0);
                    group_counts[..slot_len].fill(0);
                }
                let len = row_range.len();
                if len == 0 {
                    return Ok(());
                }
                let start = row_range.start;
                let end = row_range.end;

                let mut scatter_bb = |bb: usize, pos: usize| -> Result<()> {
                    let rel_u32 = lut.resolve(CTX, bb)?;
                    if rel_u32 != INACTIVE_BUNDLE_BIN_SLOT {
                        let rel = rel_u32 as usize;
                        if rel >= slot_len {
                            return Err(ArborError::InvalidData {
                                context: CTX,
                                reason: format!(
                                    "bundle lut slot {rel} out of bounds for slot_len={slot_len}"
                                ),
                            });
                        }
                        group_counts[rel] += 1;
                        $accum_fn(
                            group_sums,
                            rel * c_channels,
                            ordered,
                            pos * c_channels,
                            c_channels,
                        );
                    }
                    Ok(())
                };

                match col {
                    BundledColumn::DenseU8 { bins } => {
                        for (pos, &bb) in bins[start..end].iter().enumerate() {
                            scatter_bb(usize::from(bb), pos)?;
                        }
                    }
                    BundledColumn::DenseU16 { bins } => {
                        for (pos, &bb) in bins[start..end].iter().enumerate() {
                            scatter_bb(usize::from(bb), pos)?;
                        }
                    }
                    BundledColumn::SparseU8 {
                        row_indices, bins, ..
                    } => {
                        let mut sp = row_indices.partition_point(|&r| (r as usize) < start);
                        while sp < row_indices.len() {
                            let r = row_indices[sp] as usize;
                            if r >= end {
                                break;
                            }
                            scatter_bb(usize::from(bins[sp]), r - start)?;
                            sp += 1;
                        }
                    }
                    BundledColumn::SparseU16 {
                        row_indices, bins, ..
                    } => {
                        let mut sp = row_indices.partition_point(|&r| (r as usize) < start);
                        while sp < row_indices.len() {
                            let r = row_indices[sp] as usize;
                            if r >= end {
                                break;
                            }
                            scatter_bb(usize::from(bins[sp]), r - start)?;
                            sp += 1;
                        }
                    }
                }
                Ok(())
            }

            #[allow(clippy::too_many_arguments)]
            #[target_feature(enable = "avx512f,avx512dq,avx512vl")]
            pub(super) fn $bundle_indexed_fn(
                col: &BundledColumn,
                indices: &[u32],
                indices_sorted: bool,
                ordered: &[$ty],
                c_channels: usize,
                lut: &ChannelEffectiveLut<'_>,
                slot_len: usize,
                group_sums: &mut [f64],
                group_counts: &mut [u32],
                zero_output: bool,
            ) -> Result<()> {
                const CTX: &str = "accum_channel_bundle_raw_indexed";
                if zero_output {
                    group_sums[..slot_len * c_channels].fill(0.0);
                    group_counts[..slot_len].fill(0);
                }
                if indices.is_empty() {
                    return Ok(());
                }
                let num_rows = col.num_rows();

                let mut scatter_bb = |bb: usize, pos: usize| -> Result<()> {
                    let rel_u32 = lut.resolve(CTX, bb)?;
                    if rel_u32 != INACTIVE_BUNDLE_BIN_SLOT {
                        let rel = rel_u32 as usize;
                        if rel >= slot_len {
                            return Err(ArborError::InvalidData {
                                context: CTX,
                                reason: format!(
                                    "bundle lut slot {rel} out of bounds for slot_len={slot_len}"
                                ),
                            });
                        }
                        group_counts[rel] += 1;
                        $accum_fn(
                            group_sums,
                            rel * c_channels,
                            ordered,
                            pos * c_channels,
                            c_channels,
                        );
                    }
                    Ok(())
                };

                match col {
                    BundledColumn::DenseU8 { bins } => {
                        for (pos, &r_u32) in indices.iter().enumerate() {
                            let r = r_u32 as usize;
                            if r >= num_rows {
                                return Err(oob_row_error(CTX, r_u32, num_rows));
                            }
                            scatter_bb(usize::from(bins[r]), pos)?;
                        }
                    }
                    BundledColumn::DenseU16 { bins } => {
                        for (pos, &r_u32) in indices.iter().enumerate() {
                            let r = r_u32 as usize;
                            if r >= num_rows {
                                return Err(oob_row_error(CTX, r_u32, num_rows));
                            }
                            scatter_bb(usize::from(bins[r]), pos)?;
                        }
                    }
                    BundledColumn::SparseU8 {
                        row_indices, bins, ..
                    } => {
                        if indices_sorted {
                            let first_r = indices[0] as usize;
                            let mut sp = row_indices.partition_point(|&sr| (sr as usize) < first_r);
                            for (pos, &r_u32) in indices.iter().enumerate() {
                                let r = r_u32 as usize;
                                if r >= num_rows {
                                    return Err(oob_row_error(CTX, r_u32, num_rows));
                                }
                                if sp < row_indices.len() && (row_indices[sp] as usize) < r {
                                    let next = sp + 1;
                                    if next < row_indices.len() && (row_indices[next] as usize) < r
                                    {
                                        sp += row_indices[sp..]
                                            .partition_point(|&sr| (sr as usize) < r);
                                    } else {
                                        sp = next;
                                    }
                                }
                                if sp < row_indices.len() && (row_indices[sp] as usize) == r {
                                    scatter_bb(usize::from(bins[sp]), pos)?;
                                }
                            }
                        } else {
                            for (pos, &r_u32) in indices.iter().enumerate() {
                                if (r_u32 as usize) >= num_rows {
                                    return Err(oob_row_error(CTX, r_u32, num_rows));
                                }
                                if let Ok(sp) = row_indices.binary_search(&r_u32) {
                                    scatter_bb(usize::from(bins[sp]), pos)?;
                                }
                            }
                        }
                    }
                    BundledColumn::SparseU16 {
                        row_indices, bins, ..
                    } => {
                        if indices_sorted {
                            let first_r = indices[0] as usize;
                            let mut sp = row_indices.partition_point(|&sr| (sr as usize) < first_r);
                            for (pos, &r_u32) in indices.iter().enumerate() {
                                let r = r_u32 as usize;
                                if r >= num_rows {
                                    return Err(oob_row_error(CTX, r_u32, num_rows));
                                }
                                if sp < row_indices.len() && (row_indices[sp] as usize) < r {
                                    let next = sp + 1;
                                    if next < row_indices.len() && (row_indices[next] as usize) < r
                                    {
                                        sp += row_indices[sp..]
                                            .partition_point(|&sr| (sr as usize) < r);
                                    } else {
                                        sp = next;
                                    }
                                }
                                if sp < row_indices.len() && (row_indices[sp] as usize) == r {
                                    scatter_bb(usize::from(bins[sp]), pos)?;
                                }
                            }
                        } else {
                            for (pos, &r_u32) in indices.iter().enumerate() {
                                if (r_u32 as usize) >= num_rows {
                                    return Err(oob_row_error(CTX, r_u32, num_rows));
                                }
                                if let Ok(sp) = row_indices.binary_search(&r_u32) {
                                    scatter_bb(usize::from(bins[sp]), pos)?;
                                }
                            }
                        }
                    }
                }
                Ok(())
            }
        };
    }

    impl_build_col_avx512!(
        build_col_contig_f32,
        build_col_indexed_f32,
        accum_bundle_contig_f32,
        accum_bundle_indexed_f32,
        f32,
        accum_f32_row
    );
    impl_build_col_avx512!(
        build_col_contig_f64,
        build_col_indexed_f64,
        accum_bundle_contig_f64,
        accum_bundle_indexed_f64,
        f64,
        accum_f64_row
    );

    // ---- AVX-512 27B Sufficient-Statistic Kernels (0-ULP 8-Lane Non-FMA) ----

    #[inline]
    #[target_feature(enable = "avx512f,avx512dq,avx512vl")]
    fn reduce_8_f64(z: __m512d) -> f64 {
        let lo = _mm512_castpd512_pd256(z);
        let hi = _mm512_extractf64x4_pd::<1>(z);
        let s4 = _mm256_add_pd(lo, hi);
        let s2 = _mm_add_pd(_mm256_castpd256_pd128(s4), _mm256_extractf128_pd::<1>(s4));
        let s1 = _mm_add_sd(s2, _mm_unpackhi_pd(s2, s2));
        _mm_cvtsd_f64(s1)
    }

    #[inline]
    #[target_feature(enable = "avx512f,avx512dq,avx512vl")]
    #[allow(unsafe_code)]
    fn gather_8_f64(values: &[f64], rows: &[u32], base: usize) -> __m512d {
        #[cfg(not(miri))]
        {
            if values.len() <= (i32::MAX as usize) + 1 {
                let idx = load_u32_8(rows, base);
                let ptr = values.as_ptr();
                // SAFETY: Caller pre-validated every lane in `rows[base..base + 8]` is `< values.len()`
                // and `values.len() <= i32::MAX as usize + 1`, so every lane is a non-negative `i32`
                // index strictly within `values`'s live provenance.
                return unsafe { _mm512_i32gather_pd::<8>(idx, ptr) };
            }
        }
        let tmp = [
            values[rows[base] as usize],
            values[rows[base + 1] as usize],
            values[rows[base + 2] as usize],
            values[rows[base + 3] as usize],
            values[rows[base + 4] as usize],
            values[rows[base + 5] as usize],
            values[rows[base + 6] as usize],
            values[rows[base + 7] as usize],
        ];
        load_f64_8(&tmp, 0)
    }

    #[target_feature(enable = "avx512f,avx512dq,avx512vl")]
    pub(super) fn accumulate_indexed_sums_f64(
        rows: &[u32],
        values: &[f64],
        weights: Option<&[f64]>,
    ) -> (f64, f64) {
        let m = rows.len();
        let main_end = m & !7;
        if let Some(w) = weights {
            let mut acc_w = _mm512_setzero_pd();
            let mut acc_wy = _mm512_setzero_pd();
            let mut base = 0usize;
            while base < main_end {
                let vw = gather_8_f64(w, rows, base);
                let vy = gather_8_f64(values, rows, base);
                let vp = _mm512_mul_pd(vw, vy);
                acc_w = _mm512_add_pd(acc_w, vw);
                acc_wy = _mm512_add_pd(acc_wy, vp);
                base += 8;
            }
            let mut sum_w = reduce_8_f64(acc_w);
            let mut sum_wy = reduce_8_f64(acc_wy);
            for &r_u32 in &rows[main_end..m] {
                let r = r_u32 as usize;
                let wi = w[r];
                sum_w += wi;
                sum_wy += wi * values[r];
            }
            (sum_w, sum_wy)
        } else {
            let mut acc_wy = _mm512_setzero_pd();
            let mut base = 0usize;
            while base < main_end {
                let vy = gather_8_f64(values, rows, base);
                acc_wy = _mm512_add_pd(acc_wy, vy);
                base += 8;
            }
            let mut sum_wy = reduce_8_f64(acc_wy);
            for &r_u32 in &rows[main_end..m] {
                sum_wy += values[r_u32 as usize];
            }
            (f64::from(m as u32), sum_wy)
        }
    }

    #[allow(clippy::too_many_arguments)]
    #[target_feature(enable = "avx512f,avx512dq,avx512vl")]
    pub(super) fn accumulate_split_stats_f64(
        rows: &[u32],
        values: &[f64],
        weights: Option<&[f64]>,
        column: PartitionColumn<'_>,
        decision: SplitDecision<'_>,
        lut: &[u64; 4],
        part_backend: ResolvedPartitionBackend,
    ) -> Result<SplitSufficientStatsF64> {
        let m = rows.len();
        let num_rows = column.num_rows();
        let mut left_count = 0u32;
        let mut l_wy = _mm512_setzero_pd();
        let mut r_wy = _mm512_setzero_pd();
        let mut l_w = _mm512_setzero_pd();
        let mut r_w = _mm512_setzero_pd();
        let mut tail_left_bits = [0u64; 8];
        let mut tail_offset_in_block = 0usize;
        let mut tail_rows: &[u32] = &[];

        for chunk in rows.chunks(DECISION_BLOCK_ROWS) {
            let (left_bits, block_left_u16) =
                eval_block_dispatch(chunk, column, decision, lut, part_backend)
                    .map_err(|e| e.into_arbor_error(num_rows))?;
            left_count += u32::from(block_left_u16);

            let chunk_main = chunk.len() & !7;
            let steps = chunk_main >> 3;
            if let Some(w) = weights {
                for step in 0..steps {
                    let k_left = ((left_bits[step >> 3] >> ((step & 7) << 3)) & 0xFF) as __mmask8;
                    let k_right = !k_left;
                    let base = step << 3;
                    let vw = gather_8_f64(w, chunk, base);
                    let vy = gather_8_f64(values, chunk, base);
                    let vp = _mm512_mul_pd(vw, vy);
                    l_w = mask_add_pd_512(l_w, k_left, vw);
                    r_w = mask_add_pd_512(r_w, k_right, vw);
                    l_wy = mask_add_pd_512(l_wy, k_left, vp);
                    r_wy = mask_add_pd_512(r_wy, k_right, vp);
                }
            } else {
                for step in 0..steps {
                    let k_left = ((left_bits[step >> 3] >> ((step & 7) << 3)) & 0xFF) as __mmask8;
                    let k_right = !k_left;
                    let base = step << 3;
                    let vy = gather_8_f64(values, chunk, base);
                    l_wy = mask_add_pd_512(l_wy, k_left, vy);
                    r_wy = mask_add_pd_512(r_wy, k_right, vy);
                }
            }
            if chunk_main < chunk.len() {
                tail_left_bits = left_bits;
                tail_offset_in_block = chunk_main;
                tail_rows = &chunk[chunk_main..];
            }
        }

        let mut l_sum_wy = reduce_8_f64(l_wy);
        let mut r_sum_wy = reduce_8_f64(r_wy);
        let right_count = (m as u32) - left_count;
        let (mut l_sum_w, mut r_sum_w) = if weights.is_some() {
            (reduce_8_f64(l_w), reduce_8_f64(r_w))
        } else {
            (f64::from(left_count), f64::from(right_count))
        };

        if let Some(w) = weights {
            for (i, &r_u32) in tail_rows.iter().enumerate() {
                let bit_pos = tail_offset_in_block + i;
                let go_left = ((tail_left_bits[bit_pos >> 6] >> (bit_pos & 63)) & 1) != 0;
                let r = r_u32 as usize;
                let wi = w[r];
                let prod = wi * values[r];
                if go_left {
                    l_sum_w += wi;
                    l_sum_wy += prod;
                } else {
                    r_sum_w += wi;
                    r_sum_wy += prod;
                }
            }
        } else {
            for (i, &r_u32) in tail_rows.iter().enumerate() {
                let bit_pos = tail_offset_in_block + i;
                let go_left = ((tail_left_bits[bit_pos >> 6] >> (bit_pos & 63)) & 1) != 0;
                let v = values[r_u32 as usize];
                if go_left {
                    l_sum_wy += v;
                } else {
                    r_sum_wy += v;
                }
            }
        }

        Ok(SplitSufficientStatsF64 {
            left_count,
            left_sum_w: l_sum_w,
            left_sum_wy: l_sum_wy,
            right_count,
            right_sum_w: r_sum_w,
            right_sum_wy: r_sum_wy,
        })
    }

    #[target_feature(enable = "avx512f,avx512dq,avx512vl")]
    pub(super) fn accumulate_leaf_stats_by_id_f64(
        leaf_ids: &[u32],
        values: &[f64],
        weights: Option<&[f64]>,
        num_leaves: usize,
        out_counts: &mut [u32],
        out_sum_w: &mut [f64],
        out_sum_wy: &mut [f64],
    ) {
        out_counts[..num_leaves].fill(0);
        out_sum_w[..num_leaves].fill(0.0);
        out_sum_wy[..num_leaves].fill(0.0);
        let m = leaf_ids.len();
        if m == 0 {
            return;
        }
        if let Some(w) = weights {
            let mut wy_tile = CacheLineAligned::new([0.0_f64; LEAF_STATS_TILE_LEN]);
            let mut base = 0usize;
            while base < m {
                let tile_len = (m - base).min(LEAF_STATS_TILE_LEN);
                let mut k = 0usize;
                while k + 8 <= tile_len {
                    let vw = load_f64_8(w, base + k);
                    let vy = load_f64_8(values, base + k);
                    store_f64_8(&mut wy_tile.value, k, _mm512_mul_pd(vw, vy));
                    k += 8;
                }
                while k < tile_len {
                    wy_tile.value[k] = w[base + k] * values[base + k];
                    k += 1;
                }
                for j in 0..tile_len {
                    let lid = leaf_ids[base + j] as usize;
                    out_counts[lid] += 1;
                    out_sum_w[lid] += w[base + j];
                    out_sum_wy[lid] += wy_tile.value[j];
                }
                base += tile_len;
            }
        } else {
            for i in 0..m {
                let lid = leaf_ids[i] as usize;
                out_counts[lid] += 1;
                out_sum_wy[lid] += values[i];
            }
            #[cfg(not(miri))]
            {
                let mut l = 0usize;
                while l + 8 <= num_leaves {
                    let vc = load_u32_8(out_counts, l);
                    store_f64_8(out_sum_w, l, _mm512_cvtepu32_pd(vc));
                    l += 8;
                }
                while l < num_leaves {
                    out_sum_w[l] = f64::from(out_counts[l]);
                    l += 1;
                }
            }
            #[cfg(miri)]
            {
                for l in 0..num_leaves {
                    out_sum_w[l] = f64::from(out_counts[l]);
                }
            }
        }
    }
}

// ============================================================================
// Public Safe Zero-Allocation L0 APIs: General C-Channel Histograms & 27B Stats
// ============================================================================

/// Transposes channel-major `channel_major[c * n_rows + row]` into row-major interleaved
/// `out_row_major[row * c_channels + c]`.
pub fn pack_channel_values_interleaved<S: ChannelSample>(
    channel_major: &[S],
    n_rows: usize,
    c_channels: usize,
    out_row_major: &mut [S],
    backend: KernelBackend,
) -> Result<()> {
    const CTX: &str = "pack_channel_values_interleaved";
    let _resolved = backend.resolve()?;
    validate_c_channels(c_channels)?;
    let expected = checked_mul_len(CTX, n_rows, c_channels)?;
    if channel_major.len() != expected {
        return Err(ArborError::ShapeMismatch {
            context: CTX,
            expected,
            actual: channel_major.len(),
        });
    }
    if out_row_major.len() != expected {
        return Err(ArborError::ShapeMismatch {
            context: CTX,
            expected,
            actual: out_row_major.len(),
        });
    }
    if n_rows == 0 {
        return Ok(());
    }
    pack_channel_values_interleaved_scalar(channel_major, n_rows, c_channels, out_row_major);
    Ok(())
}

/// Gathers `row_channels[indices[pos] * c_channels .. + c_channels]` into
/// `out_ordered[pos * c_channels .. + c_channels]` with zero heap allocations.
pub fn gather_channel_values_indexed<S: ChannelSample>(
    row_channels: &[S],
    indices: &[u32],
    c_channels: usize,
    out_ordered: &mut [S],
    backend: KernelBackend,
) -> Result<()> {
    const CTX: &str = "gather_channel_values_indexed";
    let _resolved = backend.resolve()?;
    validate_c_channels(c_channels)?;
    if !row_channels.len().is_multiple_of(c_channels) {
        return Err(ArborError::InvalidData {
            context: CTX,
            reason: format!(
                "row_channels length ({}) is not a multiple of c_channels ({c_channels})",
                row_channels.len()
            ),
        });
    }
    let num_rows = row_channels.len() / c_channels;
    let expected_out = checked_mul_len(CTX, indices.len(), c_channels)?;
    if out_ordered.len() < expected_out {
        return Err(ArborError::ShapeMismatch {
            context: CTX,
            expected: expected_out,
            actual: out_ordered.len(),
        });
    }
    for &r_u32 in indices {
        if (r_u32 as usize) >= num_rows {
            return Err(oob_row_error(CTX, r_u32, num_rows));
        }
    }
    if indices.is_empty() {
        return Ok(());
    }
    gather_channel_values_indexed_scalar(
        row_channels,
        indices,
        c_channels,
        &mut out_ordered[..expected_out],
    );
    Ok(())
}

/// Fixed-block (`block_size >= 1`) deterministic `C`-channel `f64` reduction over contiguous
/// `ordered_channels[0..len * c_channels]` (`0`-ULP `Scalar == Avx2 == Avx512`).
pub fn sum_channel_values_contiguous<S: ChannelSample>(
    ordered_channels: &[S],
    len: usize,
    c_channels: usize,
    block_size: usize,
    out_sums: &mut [f64],
    backend: KernelBackend,
) -> Result<()> {
    const CTX: &str = "sum_channel_values_contiguous";
    let resolved = backend.resolve()?;
    validate_c_channels(c_channels)?;
    validate_block_size(block_size)?;
    let expected = checked_mul_len(CTX, len, c_channels)?;
    if ordered_channels.len() < expected {
        return Err(ArborError::ShapeMismatch {
            context: CTX,
            expected,
            actual: ordered_channels.len(),
        });
    }
    if out_sums.len() < c_channels {
        return Err(ArborError::ShapeMismatch {
            context: CTX,
            expected: c_channels,
            actual: out_sums.len(),
        });
    }

    #[cfg(target_arch = "x86_64")]
    if matches!(resolved, KernelBackend::Avx2 | KernelBackend::Avx512) {
        if let Some(src) = as_f32_slice(&ordered_channels[..expected]) {
            match resolved {
                KernelBackend::Avx512 => {
                    #[allow(unsafe_code)]
                    // SAFETY: Runtime support for avx512f+avx512dq+avx512vl on x86_64 was verified
                    // by `KernelBackend::resolve` immediately prior to this call.
                    unsafe {
                        channel_simd_avx512::sum_contiguous_f32(
                            src, len, c_channels, block_size, out_sums,
                        );
                    }
                }
                KernelBackend::Avx2 => {
                    #[allow(unsafe_code)]
                    // SAFETY: Runtime support for avx2 on x86_64 was verified by
                    // `KernelBackend::resolve` immediately prior to this call.
                    unsafe {
                        channel_simd_avx2::sum_contiguous_f32(
                            src, len, c_channels, block_size, out_sums,
                        );
                    }
                }
                _ => unreachable!(),
            }
            return Ok(());
        }
        if let Some(src) = as_f64_slice(&ordered_channels[..expected]) {
            match resolved {
                KernelBackend::Avx512 => {
                    #[allow(unsafe_code)]
                    // SAFETY: Runtime support for avx512f+avx512dq+avx512vl on x86_64 was verified
                    // by `KernelBackend::resolve` immediately prior to this call.
                    unsafe {
                        channel_simd_avx512::sum_contiguous_f64(
                            src, len, c_channels, block_size, out_sums,
                        );
                    }
                }
                KernelBackend::Avx2 => {
                    #[allow(unsafe_code)]
                    // SAFETY: Runtime support for avx2 on x86_64 was verified by
                    // `KernelBackend::resolve` immediately prior to this call.
                    unsafe {
                        channel_simd_avx2::sum_contiguous_f64(
                            src, len, c_channels, block_size, out_sums,
                        );
                    }
                }
                _ => unreachable!(),
            }
            return Ok(());
        }
    }

    let _ = resolved;
    sum_channel_values_contiguous_scalar(
        &ordered_channels[..expected],
        len,
        c_channels,
        block_size,
        out_sums,
    );
    Ok(())
}

/// Fixed-block (`block_size >= 1`) deterministic `C`-channel `f64` reduction over `indices` into
/// `row_channels` (`0`-ULP `Scalar == Avx2 == Avx512`).
pub fn sum_channel_values_indexed<S: ChannelSample>(
    row_channels: &[S],
    indices: &[u32],
    c_channels: usize,
    block_size: usize,
    out_sums: &mut [f64],
    backend: KernelBackend,
) -> Result<()> {
    const CTX: &str = "sum_channel_values_indexed";
    let resolved = backend.resolve()?;
    validate_c_channels(c_channels)?;
    validate_block_size(block_size)?;
    if !row_channels.len().is_multiple_of(c_channels) {
        return Err(ArborError::InvalidData {
            context: CTX,
            reason: format!(
                "row_channels length ({}) is not a multiple of c_channels ({c_channels})",
                row_channels.len()
            ),
        });
    }
    if out_sums.len() < c_channels {
        return Err(ArborError::ShapeMismatch {
            context: CTX,
            expected: c_channels,
            actual: out_sums.len(),
        });
    }
    let num_rows = row_channels.len() / c_channels;
    for &r_u32 in indices {
        if (r_u32 as usize) >= num_rows {
            return Err(oob_row_error(CTX, r_u32, num_rows));
        }
    }

    #[cfg(target_arch = "x86_64")]
    if matches!(resolved, KernelBackend::Avx2 | KernelBackend::Avx512) {
        if let Some(src) = as_f32_slice(row_channels) {
            match resolved {
                KernelBackend::Avx512 => {
                    #[allow(unsafe_code)]
                    // SAFETY: Runtime support for avx512f+avx512dq+avx512vl on x86_64 was verified
                    // by `KernelBackend::resolve` immediately prior to this call.
                    unsafe {
                        channel_simd_avx512::sum_indexed_f32(
                            src, indices, c_channels, block_size, out_sums,
                        );
                    }
                }
                KernelBackend::Avx2 => {
                    #[allow(unsafe_code)]
                    // SAFETY: Runtime support for avx2 on x86_64 was verified by
                    // `KernelBackend::resolve` immediately prior to this call.
                    unsafe {
                        channel_simd_avx2::sum_indexed_f32(
                            src, indices, c_channels, block_size, out_sums,
                        );
                    }
                }
                _ => unreachable!(),
            }
            return Ok(());
        }
        if let Some(src) = as_f64_slice(row_channels) {
            match resolved {
                KernelBackend::Avx512 => {
                    #[allow(unsafe_code)]
                    // SAFETY: Runtime support for avx512f+avx512dq+avx512vl on x86_64 was verified
                    // by `KernelBackend::resolve` immediately prior to this call.
                    unsafe {
                        channel_simd_avx512::sum_indexed_f64(
                            src, indices, c_channels, block_size, out_sums,
                        );
                    }
                }
                KernelBackend::Avx2 => {
                    #[allow(unsafe_code)]
                    // SAFETY: Runtime support for avx2 on x86_64 was verified by
                    // `KernelBackend::resolve` immediately prior to this call.
                    unsafe {
                        channel_simd_avx2::sum_indexed_f64(
                            src, indices, c_channels, block_size, out_sums,
                        );
                    }
                }
                _ => unreachable!(),
            }
            return Ok(());
        }
    }

    let _ = resolved;
    sum_channel_values_indexed_scalar(row_channels, indices, c_channels, block_size, out_sums);
    Ok(())
}

/// Reconstructs `most_freq_bin` across `num_bins` bins and `c_channels` channels from
/// `node_sums[0..c_channels]` and `node_count`, returning [`SubtractionStatus::NeedsRecompute`]
/// on count underflow or `2^20` magnitude cancellation on ANY channel `c`.
#[allow(clippy::too_many_arguments)]
pub fn reconstruct_channel_most_freq_bin(
    sums: &mut [f64],
    counts: &mut [u32],
    num_bins: usize,
    most_freq_bin: usize,
    c_channels: usize,
    node_sums: &[f64],
    node_count: u32,
    backend: KernelBackend,
) -> Result<SubtractionStatus> {
    const CTX: &str = "reconstruct_channel_most_freq_bin";
    let resolved = backend.resolve()?;
    validate_c_channels(c_channels)?;
    if num_bins == 0 || most_freq_bin >= num_bins {
        return Err(ArborError::InvalidData {
            context: CTX,
            reason: format!(
                "most_freq_bin ({most_freq_bin}) out of bounds for num_bins={num_bins}"
            ),
        });
    }
    let expected_sums = checked_mul_len(CTX, num_bins, c_channels)?;
    if sums.len() < expected_sums {
        return Err(ArborError::ShapeMismatch {
            context: CTX,
            expected: expected_sums,
            actual: sums.len(),
        });
    }
    if counts.len() < num_bins {
        return Err(ArborError::ShapeMismatch {
            context: CTX,
            expected: num_bins,
            actual: counts.len(),
        });
    }
    if node_sums.len() < c_channels {
        return Err(ArborError::ShapeMismatch {
            context: CTX,
            expected: c_channels,
            actual: node_sums.len(),
        });
    }

    #[cfg(target_arch = "x86_64")]
    match resolved {
        KernelBackend::Avx512 => {
            #[allow(unsafe_code)]
            // SAFETY: Runtime support for avx512f+avx512dq+avx512vl on x86_64 was verified
            // by `KernelBackend::resolve` immediately prior to this call.
            return Ok(unsafe {
                channel_simd_avx512::reconstruct_mfb(
                    sums,
                    counts,
                    num_bins,
                    most_freq_bin,
                    c_channels,
                    node_sums,
                    node_count,
                )
            });
        }
        KernelBackend::Avx2 => {
            #[allow(unsafe_code)]
            // SAFETY: Runtime support for avx2 on x86_64 was verified by
            // `KernelBackend::resolve` immediately prior to this call.
            return Ok(unsafe {
                channel_simd_avx2::reconstruct_mfb(
                    sums,
                    counts,
                    num_bins,
                    most_freq_bin,
                    c_channels,
                    node_sums,
                    node_count,
                )
            });
        }
        _ => {}
    }

    let _ = resolved;
    Ok(reconstruct_channel_most_freq_bin_scalar(
        sums,
        counts,
        num_bins,
        most_freq_bin,
        c_channels,
        node_sums,
        node_count,
    ))
}

/// Builds a general `C`-channel `f64` histogram over contiguous `row_range` for any
/// [`FeatureColumn`] variant (`Trivial`, `DenseU4`, `DenseU8`, `DenseU16`, `SparseU8`,
/// `SparseU16`) with L1d stack-tiled channel blocking and `2^20`-guarded sparse MFB fallback.
#[allow(clippy::too_many_arguments)]
pub fn build_channel_column_histogram_contiguous<S: ChannelSample>(
    col: &FeatureColumn,
    meta: &FeatureColumnMeta,
    row_range: Range<usize>,
    ordered_channels: &[S],
    c_channels: usize,
    node_sums: &[f64],
    reconstruct_sparse_mfb: bool,
    out_sums: &mut [f64],
    out_counts: &mut [u32],
    backend: KernelBackend,
) -> Result<()> {
    const CTX: &str = "build_channel_column_histogram_contiguous";
    let resolved = backend.resolve()?;
    validate_c_channels(c_channels)?;
    meta.validate()?;
    let nb = usize::from(meta.num_bins);
    let num_rows = col.num_rows();
    if row_range.start > row_range.end || row_range.end > num_rows {
        return Err(ArborError::InvalidData {
            context: CTX,
            reason: format!(
                "row_range {}..{} out of bounds for num_rows={num_rows}",
                row_range.start, row_range.end
            ),
        });
    }
    if u32::try_from(row_range.len()).is_err() {
        return Err(ArborError::InvalidData {
            context: CTX,
            reason: format!("row_range len {} exceeds u32::MAX", row_range.len()),
        });
    }
    if let FeatureColumn::DenseU4 { packed_bins, .. } = col {
        validate_u4_column(CTX, packed_bins, num_rows, nb)?;
    }
    let expected_in = checked_mul_len(CTX, row_range.len(), c_channels)?;
    if ordered_channels.len() < expected_in {
        return Err(ArborError::ShapeMismatch {
            context: CTX,
            expected: expected_in,
            actual: ordered_channels.len(),
        });
    }
    let expected_out = checked_mul_len(CTX, nb, c_channels)?;
    if out_sums.len() < expected_out {
        return Err(ArborError::ShapeMismatch {
            context: CTX,
            expected: expected_out,
            actual: out_sums.len(),
        });
    }
    if out_counts.len() < nb {
        return Err(ArborError::ShapeMismatch {
            context: CTX,
            expected: nb,
            actual: out_counts.len(),
        });
    }
    if reconstruct_sparse_mfb && node_sums.len() < c_channels {
        return Err(ArborError::ShapeMismatch {
            context: CTX,
            expected: c_channels,
            actual: node_sums.len(),
        });
    }

    #[cfg(target_arch = "x86_64")]
    if matches!(resolved, KernelBackend::Avx2 | KernelBackend::Avx512) {
        if let Some(src) = as_f32_slice(&ordered_channels[..expected_in]) {
            return match resolved {
                KernelBackend::Avx512 => {
                    #[allow(unsafe_code)]
                    // SAFETY: Runtime support for avx512f+avx512dq+avx512vl on x86_64 was verified
                    // by `KernelBackend::resolve` immediately prior to this call.
                    unsafe {
                        channel_simd_avx512::build_col_contig_f32(
                            col,
                            meta,
                            row_range,
                            src,
                            c_channels,
                            node_sums,
                            reconstruct_sparse_mfb,
                            out_sums,
                            out_counts,
                        )
                    }
                }
                KernelBackend::Avx2 => {
                    #[allow(unsafe_code)]
                    // SAFETY: Runtime support for avx2 on x86_64 was verified by
                    // `KernelBackend::resolve` immediately prior to this call.
                    unsafe {
                        channel_simd_avx2::build_col_contig_f32(
                            col,
                            meta,
                            row_range,
                            src,
                            c_channels,
                            node_sums,
                            reconstruct_sparse_mfb,
                            out_sums,
                            out_counts,
                        )
                    }
                }
                _ => unreachable!(),
            };
        }
        if let Some(src) = as_f64_slice(&ordered_channels[..expected_in]) {
            return match resolved {
                KernelBackend::Avx512 => {
                    #[allow(unsafe_code)]
                    // SAFETY: Runtime support for avx512f+avx512dq+avx512vl on x86_64 was verified
                    // by `KernelBackend::resolve` immediately prior to this call.
                    unsafe {
                        channel_simd_avx512::build_col_contig_f64(
                            col,
                            meta,
                            row_range,
                            src,
                            c_channels,
                            node_sums,
                            reconstruct_sparse_mfb,
                            out_sums,
                            out_counts,
                        )
                    }
                }
                KernelBackend::Avx2 => {
                    #[allow(unsafe_code)]
                    // SAFETY: Runtime support for avx2 on x86_64 was verified by
                    // `KernelBackend::resolve` immediately prior to this call.
                    unsafe {
                        channel_simd_avx2::build_col_contig_f64(
                            col,
                            meta,
                            row_range,
                            src,
                            c_channels,
                            node_sums,
                            reconstruct_sparse_mfb,
                            out_sums,
                            out_counts,
                        )
                    }
                }
                _ => unreachable!(),
            };
        }
    }

    let _ = resolved;
    build_channel_column_histogram_contiguous_scalar(
        col,
        meta,
        row_range,
        &ordered_channels[..expected_in],
        c_channels,
        node_sums,
        reconstruct_sparse_mfb,
        out_sums,
        out_counts,
    )
}

/// Indexed counterpart of [`build_channel_column_histogram_contiguous`] over `indices`
/// (supporting non-decreasing bootstrap duplicate rows when `indices_sorted == true`).
#[allow(clippy::too_many_arguments)]
pub fn build_channel_column_histogram_indexed<S: ChannelSample>(
    col: &FeatureColumn,
    meta: &FeatureColumnMeta,
    indices: &[u32],
    indices_sorted: bool,
    ordered_channels: &[S],
    c_channels: usize,
    node_sums: &[f64],
    reconstruct_sparse_mfb: bool,
    out_sums: &mut [f64],
    out_counts: &mut [u32],
    backend: KernelBackend,
) -> Result<()> {
    const CTX: &str = "build_channel_column_histogram_indexed";
    let resolved = backend.resolve()?;
    validate_c_channels(c_channels)?;
    meta.validate()?;
    let nb = usize::from(meta.num_bins);
    let num_rows = col.num_rows();
    if u32::try_from(indices.len()).is_err() {
        return Err(ArborError::InvalidData {
            context: CTX,
            reason: format!("indices len {} exceeds u32::MAX", indices.len()),
        });
    }
    if let FeatureColumn::DenseU4 { packed_bins, .. } = col {
        validate_u4_column(CTX, packed_bins, num_rows, nb)?;
    }
    let expected_in = checked_mul_len(CTX, indices.len(), c_channels)?;
    if ordered_channels.len() < expected_in {
        return Err(ArborError::ShapeMismatch {
            context: CTX,
            expected: expected_in,
            actual: ordered_channels.len(),
        });
    }
    let expected_out = checked_mul_len(CTX, nb, c_channels)?;
    if out_sums.len() < expected_out {
        return Err(ArborError::ShapeMismatch {
            context: CTX,
            expected: expected_out,
            actual: out_sums.len(),
        });
    }
    if out_counts.len() < nb {
        return Err(ArborError::ShapeMismatch {
            context: CTX,
            expected: nb,
            actual: out_counts.len(),
        });
    }
    if reconstruct_sparse_mfb && node_sums.len() < c_channels {
        return Err(ArborError::ShapeMismatch {
            context: CTX,
            expected: c_channels,
            actual: node_sums.len(),
        });
    }

    #[cfg(target_arch = "x86_64")]
    if matches!(resolved, KernelBackend::Avx2 | KernelBackend::Avx512) {
        if let Some(src) = as_f32_slice(&ordered_channels[..expected_in]) {
            return match resolved {
                KernelBackend::Avx512 => {
                    #[allow(unsafe_code)]
                    // SAFETY: Runtime support for avx512f+avx512dq+avx512vl on x86_64 was verified
                    // by `KernelBackend::resolve` immediately prior to this call.
                    unsafe {
                        channel_simd_avx512::build_col_indexed_f32(
                            col,
                            meta,
                            indices,
                            indices_sorted,
                            src,
                            c_channels,
                            node_sums,
                            reconstruct_sparse_mfb,
                            out_sums,
                            out_counts,
                        )
                    }
                }
                KernelBackend::Avx2 => {
                    #[allow(unsafe_code)]
                    // SAFETY: Runtime support for avx2 on x86_64 was verified by
                    // `KernelBackend::resolve` immediately prior to this call.
                    unsafe {
                        channel_simd_avx2::build_col_indexed_f32(
                            col,
                            meta,
                            indices,
                            indices_sorted,
                            src,
                            c_channels,
                            node_sums,
                            reconstruct_sparse_mfb,
                            out_sums,
                            out_counts,
                        )
                    }
                }
                _ => unreachable!(),
            };
        }
        if let Some(src) = as_f64_slice(&ordered_channels[..expected_in]) {
            return match resolved {
                KernelBackend::Avx512 => {
                    #[allow(unsafe_code)]
                    // SAFETY: Runtime support for avx512f+avx512dq+avx512vl on x86_64 was verified
                    // by `KernelBackend::resolve` immediately prior to this call.
                    unsafe {
                        channel_simd_avx512::build_col_indexed_f64(
                            col,
                            meta,
                            indices,
                            indices_sorted,
                            src,
                            c_channels,
                            node_sums,
                            reconstruct_sparse_mfb,
                            out_sums,
                            out_counts,
                        )
                    }
                }
                KernelBackend::Avx2 => {
                    #[allow(unsafe_code)]
                    // SAFETY: Runtime support for avx2 on x86_64 was verified by
                    // `KernelBackend::resolve` immediately prior to this call.
                    unsafe {
                        channel_simd_avx2::build_col_indexed_f64(
                            col,
                            meta,
                            indices,
                            indices_sorted,
                            src,
                            c_channels,
                            node_sums,
                            reconstruct_sparse_mfb,
                            out_sums,
                            out_counts,
                        )
                    }
                }
                _ => unreachable!(),
            };
        }
    }

    let _ = resolved;
    build_channel_column_histogram_indexed_scalar(
        col,
        meta,
        indices,
        indices_sorted,
        &ordered_channels[..expected_in],
        c_channels,
        node_sums,
        reconstruct_sparse_mfb,
        out_sums,
        out_counts,
    )
}

#[allow(clippy::too_many_arguments)]
fn accum_channel_bundle_raw_contiguous_internal<S: ChannelSample>(
    col: &BundledColumn,
    row_range: Range<usize>,
    ordered_channels: &[S],
    c_channels: usize,
    lut: &ChannelEffectiveLut<'_>,
    slot_len: usize,
    group_sums: &mut [f64],
    group_counts: &mut [u32],
    zero_output: bool,
    resolved: KernelBackend,
) -> Result<()> {
    #[cfg(target_arch = "x86_64")]
    if matches!(resolved, KernelBackend::Avx2 | KernelBackend::Avx512) {
        if let Some(src) = as_f32_slice(ordered_channels) {
            return match resolved {
                KernelBackend::Avx512 => {
                    #[allow(unsafe_code)]
                    // SAFETY: Runtime support for avx512f+avx512dq+avx512vl on x86_64 was verified
                    // by `KernelBackend::resolve` prior to calling this internal helper.
                    unsafe {
                        channel_simd_avx512::accum_bundle_contig_f32(
                            col,
                            row_range,
                            src,
                            c_channels,
                            lut,
                            slot_len,
                            group_sums,
                            group_counts,
                            zero_output,
                        )
                    }
                }
                KernelBackend::Avx2 => {
                    #[allow(unsafe_code)]
                    // SAFETY: Runtime support for avx2 on x86_64 was verified by
                    // `KernelBackend::resolve` prior to calling this internal helper.
                    unsafe {
                        channel_simd_avx2::accum_bundle_contig_f32(
                            col,
                            row_range,
                            src,
                            c_channels,
                            lut,
                            slot_len,
                            group_sums,
                            group_counts,
                            zero_output,
                        )
                    }
                }
                _ => unreachable!(),
            };
        }
        if let Some(src) = as_f64_slice(ordered_channels) {
            return match resolved {
                KernelBackend::Avx512 => {
                    #[allow(unsafe_code)]
                    // SAFETY: Runtime support for avx512f+avx512dq+avx512vl on x86_64 was verified
                    // by `KernelBackend::resolve` prior to calling this internal helper.
                    unsafe {
                        channel_simd_avx512::accum_bundle_contig_f64(
                            col,
                            row_range,
                            src,
                            c_channels,
                            lut,
                            slot_len,
                            group_sums,
                            group_counts,
                            zero_output,
                        )
                    }
                }
                KernelBackend::Avx2 => {
                    #[allow(unsafe_code)]
                    // SAFETY: Runtime support for avx2 on x86_64 was verified by
                    // `KernelBackend::resolve` prior to calling this internal helper.
                    unsafe {
                        channel_simd_avx2::accum_bundle_contig_f64(
                            col,
                            row_range,
                            src,
                            c_channels,
                            lut,
                            slot_len,
                            group_sums,
                            group_counts,
                            zero_output,
                        )
                    }
                }
                _ => unreachable!(),
            };
        }
    }

    let _ = resolved;
    accum_channel_bundle_raw_contiguous_scalar(
        col,
        row_range,
        ordered_channels,
        c_channels,
        lut,
        slot_len,
        group_sums,
        group_counts,
        zero_output,
    )
}

#[allow(clippy::too_many_arguments)]
fn accum_channel_bundle_raw_indexed_internal<S: ChannelSample>(
    col: &BundledColumn,
    indices: &[u32],
    indices_sorted: bool,
    ordered_channels: &[S],
    c_channels: usize,
    lut: &ChannelEffectiveLut<'_>,
    slot_len: usize,
    group_sums: &mut [f64],
    group_counts: &mut [u32],
    zero_output: bool,
    resolved: KernelBackend,
) -> Result<()> {
    #[cfg(target_arch = "x86_64")]
    if matches!(resolved, KernelBackend::Avx2 | KernelBackend::Avx512) {
        if let Some(src) = as_f32_slice(ordered_channels) {
            return match resolved {
                KernelBackend::Avx512 => {
                    #[allow(unsafe_code)]
                    // SAFETY: Runtime support for avx512f+avx512dq+avx512vl on x86_64 was verified
                    // by `KernelBackend::resolve` prior to calling this internal helper.
                    unsafe {
                        channel_simd_avx512::accum_bundle_indexed_f32(
                            col,
                            indices,
                            indices_sorted,
                            src,
                            c_channels,
                            lut,
                            slot_len,
                            group_sums,
                            group_counts,
                            zero_output,
                        )
                    }
                }
                KernelBackend::Avx2 => {
                    #[allow(unsafe_code)]
                    // SAFETY: Runtime support for avx2 on x86_64 was verified by
                    // `KernelBackend::resolve` prior to calling this internal helper.
                    unsafe {
                        channel_simd_avx2::accum_bundle_indexed_f32(
                            col,
                            indices,
                            indices_sorted,
                            src,
                            c_channels,
                            lut,
                            slot_len,
                            group_sums,
                            group_counts,
                            zero_output,
                        )
                    }
                }
                _ => unreachable!(),
            };
        }
        if let Some(src) = as_f64_slice(ordered_channels) {
            return match resolved {
                KernelBackend::Avx512 => {
                    #[allow(unsafe_code)]
                    // SAFETY: Runtime support for avx512f+avx512dq+avx512vl on x86_64 was verified
                    // by `KernelBackend::resolve` prior to calling this internal helper.
                    unsafe {
                        channel_simd_avx512::accum_bundle_indexed_f64(
                            col,
                            indices,
                            indices_sorted,
                            src,
                            c_channels,
                            lut,
                            slot_len,
                            group_sums,
                            group_counts,
                            zero_output,
                        )
                    }
                }
                KernelBackend::Avx2 => {
                    #[allow(unsafe_code)]
                    // SAFETY: Runtime support for avx2 on x86_64 was verified by
                    // `KernelBackend::resolve` prior to calling this internal helper.
                    unsafe {
                        channel_simd_avx2::accum_bundle_indexed_f64(
                            col,
                            indices,
                            indices_sorted,
                            src,
                            c_channels,
                            lut,
                            slot_len,
                            group_sums,
                            group_counts,
                            zero_output,
                        )
                    }
                }
                _ => unreachable!(),
            };
        }
    }

    let _ = resolved;
    accum_channel_bundle_raw_indexed_scalar(
        col,
        indices,
        indices_sorted,
        ordered_channels,
        c_channels,
        lut,
        slot_len,
        group_sums,
        group_counts,
        zero_output,
    )
}

/// Raw EFB bundle LUT scatter-accumulation (`DenseU8`, `DenseU16`, `SparseU8`, `SparseU16`) into
/// zeroed `group_sums[0..slot_len * c_channels]` and `group_counts[0..slot_len]` over `row_range`.
#[allow(clippy::too_many_arguments)]
pub fn accum_channel_bundle_raw_contiguous<S: ChannelSample>(
    col: &BundledColumn,
    row_range: Range<usize>,
    ordered_channels: &[S],
    c_channels: usize,
    lut: &[u32],
    slot_len: usize,
    group_sums: &mut [f64],
    group_counts: &mut [u32],
    backend: KernelBackend,
) -> Result<()> {
    const CTX: &str = "accum_channel_bundle_raw_contiguous";
    let resolved = backend.resolve()?;
    validate_c_channels(c_channels)?;
    let num_rows = col.num_rows();
    if row_range.start > row_range.end || row_range.end > num_rows {
        return Err(ArborError::InvalidData {
            context: CTX,
            reason: format!(
                "row_range {}..{} out of bounds for num_rows={num_rows}",
                row_range.start, row_range.end
            ),
        });
    }
    let expected_in = checked_mul_len(CTX, row_range.len(), c_channels)?;
    if ordered_channels.len() < expected_in {
        return Err(ArborError::ShapeMismatch {
            context: CTX,
            expected: expected_in,
            actual: ordered_channels.len(),
        });
    }
    let expected_sums = checked_mul_len(CTX, slot_len, c_channels)?;
    if group_sums.len() < expected_sums {
        return Err(ArborError::ShapeMismatch {
            context: CTX,
            expected: expected_sums,
            actual: group_sums.len(),
        });
    }
    if group_counts.len() < slot_len {
        return Err(ArborError::ShapeMismatch {
            context: CTX,
            expected: slot_len,
            actual: group_counts.len(),
        });
    }
    let eff = ChannelEffectiveLut::Direct(lut);
    accum_channel_bundle_raw_contiguous_internal(
        col,
        row_range,
        &ordered_channels[..expected_in],
        c_channels,
        &eff,
        slot_len,
        group_sums,
        group_counts,
        true,
        resolved,
    )
}

/// Indexed raw EFB bundle LUT scatter-accumulation into zeroed
/// `group_sums[0..slot_len * c_channels]` and `group_counts[0..slot_len]`.
#[allow(clippy::too_many_arguments)]
pub fn accum_channel_bundle_raw_indexed<S: ChannelSample>(
    col: &BundledColumn,
    indices: &[u32],
    indices_sorted: bool,
    ordered_channels: &[S],
    c_channels: usize,
    lut: &[u32],
    slot_len: usize,
    group_sums: &mut [f64],
    group_counts: &mut [u32],
    backend: KernelBackend,
) -> Result<()> {
    const CTX: &str = "accum_channel_bundle_raw_indexed";
    let resolved = backend.resolve()?;
    validate_c_channels(c_channels)?;
    let expected_in = checked_mul_len(CTX, indices.len(), c_channels)?;
    if ordered_channels.len() < expected_in {
        return Err(ArborError::ShapeMismatch {
            context: CTX,
            expected: expected_in,
            actual: ordered_channels.len(),
        });
    }
    let expected_sums = checked_mul_len(CTX, slot_len, c_channels)?;
    if group_sums.len() < expected_sums {
        return Err(ArborError::ShapeMismatch {
            context: CTX,
            expected: expected_sums,
            actual: group_sums.len(),
        });
    }
    if group_counts.len() < slot_len {
        return Err(ArborError::ShapeMismatch {
            context: CTX,
            expected: slot_len,
            actual: group_counts.len(),
        });
    }
    let eff = ChannelEffectiveLut::Direct(lut);
    accum_channel_bundle_raw_indexed_internal(
        col,
        indices,
        indices_sorted,
        &ordered_channels[..expected_in],
        c_channels,
        &eff,
        slot_len,
        group_sums,
        group_counts,
        true,
        resolved,
    )
}

/// Single-pass full-bundle `C`-channel histogram construction over contiguous `row_range`,
/// including `active_sub_flags` masking, `2^20`-guarded MFB reconstruction, and targeted
/// MFB-only exact fallback per sub-feature.
#[allow(clippy::too_many_arguments)]
pub fn build_channel_bundle_histograms_contiguous<S: ChannelSample>(
    bundle: &FeatureBundle,
    row_range: Range<usize>,
    ordered_channels: &[S],
    c_channels: usize,
    node_sums: &[f64],
    eb_to_rel_slot_bin: &[u32],
    active_sub_flags: Option<&[bool]>,
    group_sums: &mut [f64],
    group_counts: &mut [u32],
    backend: KernelBackend,
) -> Result<()> {
    const CTX: &str = "build_channel_bundle_histograms_contiguous";
    let resolved = backend.resolve()?;
    validate_c_channels(c_channels)?;
    let num_rows = bundle.num_rows();
    if row_range.start > row_range.end || row_range.end > num_rows {
        return Err(ArborError::InvalidData {
            context: CTX,
            reason: format!(
                "row_range {}..{} out of bounds for num_rows={num_rows}",
                row_range.start, row_range.end
            ),
        });
    }
    let Ok(leaf_count) = u32::try_from(row_range.len()) else {
        return Err(ArborError::InvalidData {
            context: CTX,
            reason: format!("row_range len {} exceeds u32::MAX", row_range.len()),
        });
    };
    let expected_in = checked_mul_len(CTX, row_range.len(), c_channels)?;
    if ordered_channels.len() < expected_in {
        return Err(ArborError::ShapeMismatch {
            context: CTX,
            expected: expected_in,
            actual: ordered_channels.len(),
        });
    }
    if node_sums.len() < c_channels {
        return Err(ArborError::ShapeMismatch {
            context: CTX,
            expected: c_channels,
            actual: node_sums.len(),
        });
    }

    let (any_active, has_inactive) = prepare_channel_bundle_active_slices(
        CTX,
        bundle,
        eb_to_rel_slot_bin,
        active_sub_flags,
        c_channels,
        group_sums,
        group_counts,
    )?;
    if leaf_count == 0 || !any_active {
        return Ok(());
    }

    let mut masked_u8 = [INACTIVE_BUNDLE_BIN_SLOT; 256];
    let eff_lut = build_channel_effective_lut(
        bundle,
        eb_to_rel_slot_bin,
        active_sub_flags,
        has_inactive,
        &mut masked_u8,
    );
    let slot_len = group_counts.len().min(group_sums.len() / c_channels);
    accum_channel_bundle_raw_contiguous_internal(
        bundle.column(),
        row_range.clone(),
        &ordered_channels[..expected_in],
        c_channels,
        &eff_lut,
        slot_len,
        group_sums,
        group_counts,
        false,
        resolved,
    )?;

    for (sub_idx, sub) in bundle.sub_features().iter().enumerate() {
        if active_sub_flags.is_some_and(|flags| !flags[sub_idx]) {
            continue;
        }
        let (rel_off, rel_end) = channel_active_sub_rel_off(
            CTX,
            sub_idx,
            sub,
            eb_to_rel_slot_bin,
            c_channels,
            group_sums.len(),
            group_counts.len(),
        )?;
        let nb = usize::from(sub.num_bins);
        let mfb = usize::from(sub.most_freq_bin);
        let status = reconstruct_channel_most_freq_bin(
            &mut group_sums[rel_off * c_channels..rel_end * c_channels],
            &mut group_counts[rel_off..rel_end],
            nb,
            mfb,
            c_channels,
            node_sums,
            leaf_count,
            resolved,
        )?;
        if status == SubtractionStatus::NeedsRecompute {
            let mfb_slot = rel_off + mfb;
            recompute_bundle_sub_mfb_contiguous(
                bundle.column(),
                sub,
                row_range.clone(),
                &ordered_channels[..expected_in],
                c_channels,
                &mut group_sums[mfb_slot * c_channels..(mfb_slot + 1) * c_channels],
                &mut group_counts[mfb_slot],
            );
        }
    }
    Ok(())
}

/// Indexed single-pass full-bundle `C`-channel histogram construction over `indices`
/// (duplicate-row safe when `indices_sorted == true`), including `active_sub_flags` masking,
/// `2^20`-guarded MFB reconstruction, and targeted MFB-only exact fallback per sub-feature.
#[allow(clippy::too_many_arguments)]
pub fn build_channel_bundle_histograms_indexed<S: ChannelSample>(
    bundle: &FeatureBundle,
    indices: &[u32],
    indices_sorted: bool,
    ordered_channels: &[S],
    c_channels: usize,
    node_sums: &[f64],
    eb_to_rel_slot_bin: &[u32],
    active_sub_flags: Option<&[bool]>,
    group_sums: &mut [f64],
    group_counts: &mut [u32],
    backend: KernelBackend,
) -> Result<()> {
    const CTX: &str = "build_channel_bundle_histograms_indexed";
    let resolved = backend.resolve()?;
    validate_c_channels(c_channels)?;
    let Ok(leaf_count) = u32::try_from(indices.len()) else {
        return Err(ArborError::InvalidData {
            context: CTX,
            reason: format!("indices len {} exceeds u32::MAX", indices.len()),
        });
    };
    let expected_in = checked_mul_len(CTX, indices.len(), c_channels)?;
    if ordered_channels.len() < expected_in {
        return Err(ArborError::ShapeMismatch {
            context: CTX,
            expected: expected_in,
            actual: ordered_channels.len(),
        });
    }
    if node_sums.len() < c_channels {
        return Err(ArborError::ShapeMismatch {
            context: CTX,
            expected: c_channels,
            actual: node_sums.len(),
        });
    }

    let (any_active, has_inactive) = prepare_channel_bundle_active_slices(
        CTX,
        bundle,
        eb_to_rel_slot_bin,
        active_sub_flags,
        c_channels,
        group_sums,
        group_counts,
    )?;
    if leaf_count == 0 || !any_active {
        return Ok(());
    }

    let mut masked_u8 = [INACTIVE_BUNDLE_BIN_SLOT; 256];
    let eff_lut = build_channel_effective_lut(
        bundle,
        eb_to_rel_slot_bin,
        active_sub_flags,
        has_inactive,
        &mut masked_u8,
    );
    let slot_len = group_counts.len().min(group_sums.len() / c_channels);
    accum_channel_bundle_raw_indexed_internal(
        bundle.column(),
        indices,
        indices_sorted,
        &ordered_channels[..expected_in],
        c_channels,
        &eff_lut,
        slot_len,
        group_sums,
        group_counts,
        false,
        resolved,
    )?;

    for (sub_idx, sub) in bundle.sub_features().iter().enumerate() {
        if active_sub_flags.is_some_and(|flags| !flags[sub_idx]) {
            continue;
        }
        let (rel_off, rel_end) = channel_active_sub_rel_off(
            CTX,
            sub_idx,
            sub,
            eb_to_rel_slot_bin,
            c_channels,
            group_sums.len(),
            group_counts.len(),
        )?;
        let nb = usize::from(sub.num_bins);
        let mfb = usize::from(sub.most_freq_bin);
        let status = reconstruct_channel_most_freq_bin(
            &mut group_sums[rel_off * c_channels..rel_end * c_channels],
            &mut group_counts[rel_off..rel_end],
            nb,
            mfb,
            c_channels,
            node_sums,
            leaf_count,
            resolved,
        )?;
        if status == SubtractionStatus::NeedsRecompute {
            let mfb_slot = rel_off + mfb;
            recompute_bundle_sub_mfb_indexed(
                bundle.column(),
                sub,
                indices,
                indices_sorted,
                &ordered_channels[..expected_in],
                c_channels,
                &mut group_sums[mfb_slot * c_channels..(mfb_slot + 1) * c_channels],
                &mut group_counts[mfb_slot],
            );
        }
    }
    Ok(())
}

/// Builds a `C`-channel histogram for one constituent sub-feature `sub_idx` of `bundle` over
/// `indices` into `out_sums[0..nb * c_channels]` and `out_counts[0..nb]`, with `2^20`-guarded
/// MFB reconstruction and targeted MFB-only exact fallback.
#[allow(clippy::too_many_arguments)]
pub fn build_channel_bundle_subfeature_histogram_indexed<S: ChannelSample>(
    bundle: &FeatureBundle,
    sub_idx: usize,
    indices: &[u32],
    indices_sorted: bool,
    ordered_channels: &[S],
    c_channels: usize,
    node_sums: &[f64],
    out_sums: &mut [f64],
    out_counts: &mut [u32],
    backend: KernelBackend,
) -> Result<()> {
    const CTX: &str = "build_channel_bundle_subfeature_histogram_indexed";
    let resolved = backend.resolve()?;
    validate_c_channels(c_channels)?;
    let subs = bundle.sub_features();
    let Some(&sub) = subs.get(sub_idx) else {
        return Err(ArborError::InvalidData {
            context: CTX,
            reason: format!(
                "sub_idx ({sub_idx}) out of bounds for bundle with {} sub-features",
                subs.len()
            ),
        });
    };
    let Ok(leaf_count) = u32::try_from(indices.len()) else {
        return Err(ArborError::InvalidData {
            context: CTX,
            reason: format!("indices len {} exceeds u32::MAX", indices.len()),
        });
    };
    let nb = usize::from(sub.num_bins);
    let mfb = usize::from(sub.most_freq_bin);
    let expected_in = checked_mul_len(CTX, indices.len(), c_channels)?;
    if ordered_channels.len() < expected_in {
        return Err(ArborError::ShapeMismatch {
            context: CTX,
            expected: expected_in,
            actual: ordered_channels.len(),
        });
    }
    if node_sums.len() < c_channels {
        return Err(ArborError::ShapeMismatch {
            context: CTX,
            expected: c_channels,
            actual: node_sums.len(),
        });
    }
    let expected_out = checked_mul_len(CTX, nb, c_channels)?;
    if out_sums.len() < expected_out {
        return Err(ArborError::ShapeMismatch {
            context: CTX,
            expected: expected_out,
            actual: out_sums.len(),
        });
    }
    if out_counts.len() < nb {
        return Err(ArborError::ShapeMismatch {
            context: CTX,
            expected: nb,
            actual: out_counts.len(),
        });
    }

    out_sums[..expected_out].fill(0.0);
    out_counts[..nb].fill(0);
    if indices.is_empty() {
        return Ok(());
    }

    let num_rows = bundle.num_rows();
    let total_bins = bundle.total_bins();
    let lo_eb = sub.bin_offset;
    let hi_eb = sub.bin_offset + sub.span();
    let src_exact = &ordered_channels[..expected_in];

    let mut scatter_eb = |eb: u16, pos: usize| -> Result<()> {
        if eb >= total_bins {
            return Err(ArborError::InvalidData {
                context: CTX,
                reason: format!("bundle bin {eb} out of bounds for total_bins={total_bins}"),
            });
        }
        if eb >= lo_eb && eb < hi_eb {
            let b = usize::from(sub.decode_bin(eb));
            out_counts[b] += 1;
            let dst_off = b * c_channels;
            let src_off = pos * c_channels;
            #[cfg(target_arch = "x86_64")]
            if matches!(resolved, KernelBackend::Avx2 | KernelBackend::Avx512) {
                if let Some(s_f32) = as_f32_slice(src_exact) {
                    match resolved {
                        KernelBackend::Avx512 => {
                            #[allow(unsafe_code)]
                            // SAFETY: Runtime support for avx512f+avx512dq+avx512vl verified by `resolve()`.
                            unsafe {
                                channel_simd_avx512::accum_f32_row(
                                    out_sums, dst_off, s_f32, src_off, c_channels,
                                );
                            }
                        }
                        KernelBackend::Avx2 => {
                            #[allow(unsafe_code)]
                            // SAFETY: Runtime support for avx2 verified by `resolve()`.
                            unsafe {
                                channel_simd_avx2::accum_f32_row(
                                    out_sums, dst_off, s_f32, src_off, c_channels,
                                );
                            }
                        }
                        _ => unreachable!(),
                    }
                    return Ok(());
                }
                if let Some(s_f64) = as_f64_slice(src_exact) {
                    match resolved {
                        KernelBackend::Avx512 => {
                            #[allow(unsafe_code)]
                            // SAFETY: Runtime support for avx512f+avx512dq+avx512vl verified by `resolve()`.
                            unsafe {
                                channel_simd_avx512::accum_f64_row(
                                    out_sums, dst_off, s_f64, src_off, c_channels,
                                );
                            }
                        }
                        KernelBackend::Avx2 => {
                            #[allow(unsafe_code)]
                            // SAFETY: Runtime support for avx2 verified by `resolve()`.
                            unsafe {
                                channel_simd_avx2::accum_f64_row(
                                    out_sums, dst_off, s_f64, src_off, c_channels,
                                );
                            }
                        }
                        _ => unreachable!(),
                    }
                    return Ok(());
                }
            }
            accum_channel_row_scalar(out_sums, dst_off, src_exact, src_off, c_channels);
        }
        Ok(())
    };

    match bundle.column() {
        BundledColumn::DenseU8 { bins } => {
            for (pos, &r_u32) in indices.iter().enumerate() {
                let r = r_u32 as usize;
                if r >= num_rows {
                    return Err(oob_row_error(CTX, r_u32, num_rows));
                }
                scatter_eb(u16::from(bins[r]), pos)?;
            }
        }
        BundledColumn::DenseU16 { bins } => {
            for (pos, &r_u32) in indices.iter().enumerate() {
                let r = r_u32 as usize;
                if r >= num_rows {
                    return Err(oob_row_error(CTX, r_u32, num_rows));
                }
                scatter_eb(bins[r], pos)?;
            }
        }
        BundledColumn::SparseU8 {
            row_indices, bins, ..
        } => {
            if indices_sorted {
                let first_r = indices[0] as usize;
                let mut sp = row_indices.partition_point(|&sr| (sr as usize) < first_r);
                for (pos, &r_u32) in indices.iter().enumerate() {
                    let r = r_u32 as usize;
                    if r >= num_rows {
                        return Err(oob_row_error(CTX, r_u32, num_rows));
                    }
                    if sp < row_indices.len() && (row_indices[sp] as usize) < r {
                        let next = sp + 1;
                        if next < row_indices.len() && (row_indices[next] as usize) < r {
                            sp += row_indices[sp..].partition_point(|&sr| (sr as usize) < r);
                        } else {
                            sp = next;
                        }
                    }
                    if sp < row_indices.len() && (row_indices[sp] as usize) == r {
                        scatter_eb(u16::from(bins[sp]), pos)?;
                    }
                }
            } else {
                for (pos, &r_u32) in indices.iter().enumerate() {
                    if (r_u32 as usize) >= num_rows {
                        return Err(oob_row_error(CTX, r_u32, num_rows));
                    }
                    if let Ok(sp) = row_indices.binary_search(&r_u32) {
                        scatter_eb(u16::from(bins[sp]), pos)?;
                    }
                }
            }
        }
        BundledColumn::SparseU16 {
            row_indices, bins, ..
        } => {
            if indices_sorted {
                let first_r = indices[0] as usize;
                let mut sp = row_indices.partition_point(|&sr| (sr as usize) < first_r);
                for (pos, &r_u32) in indices.iter().enumerate() {
                    let r = r_u32 as usize;
                    if r >= num_rows {
                        return Err(oob_row_error(CTX, r_u32, num_rows));
                    }
                    if sp < row_indices.len() && (row_indices[sp] as usize) < r {
                        let next = sp + 1;
                        if next < row_indices.len() && (row_indices[next] as usize) < r {
                            sp += row_indices[sp..].partition_point(|&sr| (sr as usize) < r);
                        } else {
                            sp = next;
                        }
                    }
                    if sp < row_indices.len() && (row_indices[sp] as usize) == r {
                        scatter_eb(bins[sp], pos)?;
                    }
                }
            } else {
                for (pos, &r_u32) in indices.iter().enumerate() {
                    if (r_u32 as usize) >= num_rows {
                        return Err(oob_row_error(CTX, r_u32, num_rows));
                    }
                    if let Ok(sp) = row_indices.binary_search(&r_u32) {
                        scatter_eb(bins[sp], pos)?;
                    }
                }
            }
        }
    }

    let status = reconstruct_channel_most_freq_bin(
        out_sums, out_counts, nb, mfb, c_channels, node_sums, leaf_count, resolved,
    )?;
    if status == SubtractionStatus::NeedsRecompute {
        recompute_bundle_sub_mfb_indexed(
            bundle.column(),
            &sub,
            indices,
            indices_sorted,
            src_exact,
            c_channels,
            &mut out_sums[mfb * c_channels..(mfb + 1) * c_channels],
            &mut out_counts[mfb],
        );
    }
    Ok(())
}

/// In-place `dst_sums[0..num_bins * c_channels] += src_sums[..]` and checked
/// `dst_counts[0..num_bins] += src_counts[..]`.
pub fn merge_channel_histograms_in_place(
    dst_sums: &mut [f64],
    dst_counts: &mut [u32],
    src_sums: &[f64],
    src_counts: &[u32],
    num_bins: usize,
    c_channels: usize,
    backend: KernelBackend,
) -> Result<()> {
    const CTX: &str = "merge_channel_histograms_in_place";
    let resolved = backend.resolve()?;
    validate_c_channels(c_channels)?;
    let expected = checked_mul_len(CTX, num_bins, c_channels)?;
    if dst_sums.len() < expected {
        return Err(ArborError::ShapeMismatch {
            context: CTX,
            expected,
            actual: dst_sums.len(),
        });
    }
    if src_sums.len() < expected {
        return Err(ArborError::ShapeMismatch {
            context: CTX,
            expected,
            actual: src_sums.len(),
        });
    }
    if dst_counts.len() < num_bins {
        return Err(ArborError::ShapeMismatch {
            context: CTX,
            expected: num_bins,
            actual: dst_counts.len(),
        });
    }
    if src_counts.len() < num_bins {
        return Err(ArborError::ShapeMismatch {
            context: CTX,
            expected: num_bins,
            actual: src_counts.len(),
        });
    }
    if num_bins == 0 {
        return Ok(());
    }

    #[cfg(target_arch = "x86_64")]
    match resolved {
        KernelBackend::Avx512 => {
            #[allow(unsafe_code)]
            // SAFETY: Runtime support for avx512f+avx512dq+avx512vl on x86_64 was verified
            // by `KernelBackend::resolve` immediately prior to this call.
            return unsafe {
                channel_simd_avx512::merge_in_place(
                    dst_sums, dst_counts, src_sums, src_counts, num_bins, c_channels,
                )
            };
        }
        KernelBackend::Avx2 => {
            #[allow(unsafe_code)]
            // SAFETY: Runtime support for avx2 on x86_64 was verified by
            // `KernelBackend::resolve` immediately prior to this call.
            return unsafe {
                channel_simd_avx2::merge_in_place(
                    dst_sums, dst_counts, src_sums, src_counts, num_bins, c_channels,
                )
            };
        }
        _ => {}
    }

    let _ = resolved;
    merge_channel_histograms_in_place_scalar(
        dst_sums, dst_counts, src_sums, src_counts, num_bins, c_channels,
    )
}

/// Out-of-place `2^20`-guarded `C`-channel histogram subtraction (`out = parent - built`).
#[allow(clippy::too_many_arguments)]
pub fn subtract_channel_histograms(
    parent_sums: &[f64],
    parent_counts: &[u32],
    built_sums: &[f64],
    built_counts: &[u32],
    num_bins: usize,
    c_channels: usize,
    out_sums: &mut [f64],
    out_counts: &mut [u32],
    backend: KernelBackend,
) -> Result<SubtractionStatus> {
    const CTX: &str = "subtract_channel_histograms";
    let resolved = backend.resolve()?;
    validate_c_channels(c_channels)?;
    let expected = checked_mul_len(CTX, num_bins, c_channels)?;
    if parent_sums.len() < expected {
        return Err(ArborError::ShapeMismatch {
            context: CTX,
            expected,
            actual: parent_sums.len(),
        });
    }
    if built_sums.len() < expected {
        return Err(ArborError::ShapeMismatch {
            context: CTX,
            expected,
            actual: built_sums.len(),
        });
    }
    if out_sums.len() < expected {
        return Err(ArborError::ShapeMismatch {
            context: CTX,
            expected,
            actual: out_sums.len(),
        });
    }
    if parent_counts.len() < num_bins {
        return Err(ArborError::ShapeMismatch {
            context: CTX,
            expected: num_bins,
            actual: parent_counts.len(),
        });
    }
    if built_counts.len() < num_bins {
        return Err(ArborError::ShapeMismatch {
            context: CTX,
            expected: num_bins,
            actual: built_counts.len(),
        });
    }
    if out_counts.len() < num_bins {
        return Err(ArborError::ShapeMismatch {
            context: CTX,
            expected: num_bins,
            actual: out_counts.len(),
        });
    }
    if num_bins == 0 {
        return Ok(SubtractionStatus::Exact);
    }

    #[cfg(target_arch = "x86_64")]
    match resolved {
        KernelBackend::Avx512 => {
            #[allow(unsafe_code)]
            // SAFETY: Runtime support for avx512f+avx512dq+avx512vl on x86_64 was verified
            // by `KernelBackend::resolve` immediately prior to this call.
            return Ok(unsafe {
                channel_simd_avx512::subtract_out_of_place(
                    parent_sums,
                    parent_counts,
                    built_sums,
                    built_counts,
                    num_bins,
                    c_channels,
                    out_sums,
                    out_counts,
                )
            });
        }
        KernelBackend::Avx2 => {
            #[allow(unsafe_code)]
            // SAFETY: Runtime support for avx2 on x86_64 was verified by
            // `KernelBackend::resolve` immediately prior to this call.
            return Ok(unsafe {
                channel_simd_avx2::subtract_out_of_place(
                    parent_sums,
                    parent_counts,
                    built_sums,
                    built_counts,
                    num_bins,
                    c_channels,
                    out_sums,
                    out_counts,
                )
            });
        }
        _ => {}
    }

    let _ = resolved;
    Ok(subtract_channel_histograms_scalar(
        parent_sums,
        parent_counts,
        built_sums,
        built_counts,
        num_bins,
        c_channels,
        out_sums,
        out_counts,
    ))
}

/// In-place `2^20`-guarded `C`-channel histogram subtraction (`parent_in_out -= built`).
pub fn subtract_channel_histograms_in_place(
    parent_in_out_sums: &mut [f64],
    parent_in_out_counts: &mut [u32],
    built_sums: &[f64],
    built_counts: &[u32],
    num_bins: usize,
    c_channels: usize,
    backend: KernelBackend,
) -> Result<SubtractionStatus> {
    const CTX: &str = "subtract_channel_histograms_in_place";
    let resolved = backend.resolve()?;
    validate_c_channels(c_channels)?;
    let expected = checked_mul_len(CTX, num_bins, c_channels)?;
    if parent_in_out_sums.len() < expected {
        return Err(ArborError::ShapeMismatch {
            context: CTX,
            expected,
            actual: parent_in_out_sums.len(),
        });
    }
    if built_sums.len() < expected {
        return Err(ArborError::ShapeMismatch {
            context: CTX,
            expected,
            actual: built_sums.len(),
        });
    }
    if parent_in_out_counts.len() < num_bins {
        return Err(ArborError::ShapeMismatch {
            context: CTX,
            expected: num_bins,
            actual: parent_in_out_counts.len(),
        });
    }
    if built_counts.len() < num_bins {
        return Err(ArborError::ShapeMismatch {
            context: CTX,
            expected: num_bins,
            actual: built_counts.len(),
        });
    }
    if num_bins == 0 {
        return Ok(SubtractionStatus::Exact);
    }

    #[cfg(target_arch = "x86_64")]
    match resolved {
        KernelBackend::Avx512 => {
            #[allow(unsafe_code)]
            // SAFETY: Runtime support for avx512f+avx512dq+avx512vl on x86_64 was verified
            // by `KernelBackend::resolve` immediately prior to this call.
            return Ok(unsafe {
                channel_simd_avx512::subtract_in_place(
                    parent_in_out_sums,
                    parent_in_out_counts,
                    built_sums,
                    built_counts,
                    num_bins,
                    c_channels,
                )
            });
        }
        KernelBackend::Avx2 => {
            #[allow(unsafe_code)]
            // SAFETY: Runtime support for avx2 on x86_64 was verified by
            // `KernelBackend::resolve` immediately prior to this call.
            return Ok(unsafe {
                channel_simd_avx2::subtract_in_place(
                    parent_in_out_sums,
                    parent_in_out_counts,
                    built_sums,
                    built_counts,
                    num_bins,
                    c_channels,
                )
            });
        }
        _ => {}
    }

    let _ = resolved;
    Ok(subtract_channel_histograms_in_place_scalar(
        parent_in_out_sums,
        parent_in_out_counts,
        built_sums,
        built_counts,
        num_bins,
        c_channels,
    ))
}

/// Accumulates `(count, sum_w, sum_wy)` over `rows` indexing into `values` (and optional `weights`)
/// with `0`-ULP `Scalar == Avx2 == Avx512` determinism and zero heap allocations.
pub fn accumulate_indexed_sums_f64(
    rows: &[u32],
    values: &[f64],
    weights: Option<&[f64]>,
    backend: KernelBackend,
) -> Result<SufficientStatsF64> {
    const CTX: &str = "accumulate_indexed_sums_f64";
    let resolved = backend.resolve()?;
    let Ok(count) = u32::try_from(rows.len()) else {
        return Err(ArborError::InvalidData {
            context: CTX,
            reason: format!("sample count {} exceeds u32::MAX", rows.len()),
        });
    };
    if let Some(w) = weights
        && w.len() != values.len()
    {
        return Err(ArborError::ShapeMismatch {
            context: CTX,
            expected: values.len(),
            actual: w.len(),
        });
    }
    let n_vals = values.len();
    for (pos, &r_u32) in rows.iter().enumerate() {
        let r = r_u32 as usize;
        if r >= n_vals {
            return Err(oob_row_error(CTX, r_u32, n_vals));
        }
        let v = values[r];
        if !v.is_finite() {
            return Err(ArborError::InvalidFloat {
                context: CTX,
                index: pos,
                value: v,
            });
        }
        if let Some(w) = weights {
            let wi = w[r];
            if !wi.is_finite() || wi < 0.0 {
                return Err(ArborError::InvalidFloat {
                    context: "accumulate_indexed_sums_f64(weights)",
                    index: pos,
                    value: wi,
                });
            }
        }
    }
    if rows.is_empty() {
        return Ok(SufficientStatsF64::default());
    }

    let (sum_w, sum_wy) = {
        #[cfg(target_arch = "x86_64")]
        match resolved {
            KernelBackend::Avx512 => {
                #[allow(unsafe_code)]
                // SAFETY: Runtime support for avx512f+avx512dq+avx512vl on x86_64 was verified
                // by `KernelBackend::resolve` immediately prior to this call.
                unsafe {
                    channel_simd_avx512::accumulate_indexed_sums_f64(rows, values, weights)
                }
            }
            KernelBackend::Avx2 => {
                #[allow(unsafe_code)]
                // SAFETY: Runtime support for avx2 on x86_64 was verified by
                // `KernelBackend::resolve` immediately prior to this call.
                unsafe {
                    channel_simd_avx2::accumulate_indexed_sums_f64(rows, values, weights)
                }
            }
            _ => accumulate_indexed_sums_f64_scalar(rows, values, weights),
        }
        #[cfg(not(target_arch = "x86_64"))]
        {
            let _ = resolved;
            accumulate_indexed_sums_f64_scalar(rows, values, weights)
        }
    };

    if !sum_w.is_finite() || !sum_wy.is_finite() {
        return Err(ArborError::InvalidData {
            context: CTX,
            reason: "sufficient statistic accumulation overflowed f64".to_string(),
        });
    }
    Ok(SufficientStatsF64 {
        count,
        sum_w: canonicalize_signed_zero(sum_w),
        sum_wy: canonicalize_signed_zero(sum_wy),
    })
}

/// Directly accumulates left and right `(count, sum_w, sum_wy)` over `rows` for `(column, decision)`
/// in a single 512-row tiled pass without parent-minus-child subtraction (using `left_bits`:
/// `SplitDecision::eval_bin(bin) == true` => LEFT), achieving `0`-ULP `Scalar == Avx2 == Avx512`
/// determinism and zero heap allocations.
pub fn accumulate_split_stats_f64(
    rows: &[u32],
    values: &[f64],
    weights: Option<&[f64]>,
    column: PartitionColumn<'_>,
    decision: SplitDecision<'_>,
    backend: KernelBackend,
) -> Result<SplitSufficientStatsF64> {
    const CTX: &str = "accumulate_split_stats_f64";
    let resolved = backend.resolve()?;
    if u32::try_from(rows.len()).is_err() {
        return Err(ArborError::InvalidData {
            context: CTX,
            reason: format!("sample count {} exceeds u32::MAX", rows.len()),
        });
    }
    column.validate()?;
    decision.validate(column.num_bins())?;
    let num_rows = column.num_rows();
    if values.len() < num_rows {
        return Err(ArborError::ShapeMismatch {
            context: CTX,
            expected: num_rows,
            actual: values.len(),
        });
    }
    if let Some(w) = weights
        && w.len() != values.len()
    {
        return Err(ArborError::ShapeMismatch {
            context: CTX,
            expected: values.len(),
            actual: w.len(),
        });
    }
    for (pos, &r_u32) in rows.iter().enumerate() {
        let r = r_u32 as usize;
        if r >= num_rows {
            return Err(oob_row_error(CTX, r_u32, num_rows));
        }
        let v = values[r];
        if !v.is_finite() {
            return Err(ArborError::InvalidFloat {
                context: CTX,
                index: pos,
                value: v,
            });
        }
        if let Some(w) = weights {
            let wi = w[r];
            if !wi.is_finite() || wi < 0.0 {
                return Err(ArborError::InvalidFloat {
                    context: "accumulate_split_stats_f64(weights)",
                    index: pos,
                    value: wi,
                });
            }
        }
    }
    if rows.is_empty() {
        return Ok(SplitSufficientStatsF64::default());
    }

    if matches!(column, PartitionColumn::Trivial { .. }) {
        let total = accumulate_indexed_sums_f64(rows, values, weights, resolved)?;
        return Ok(if decision.eval_bin(0) {
            SplitSufficientStatsF64 {
                left_count: total.count,
                left_sum_w: total.sum_w,
                left_sum_wy: total.sum_wy,
                right_count: 0,
                right_sum_w: 0.0,
                right_sum_wy: 0.0,
            }
        } else {
            SplitSufficientStatsF64 {
                left_count: 0,
                left_sum_w: 0.0,
                left_sum_wy: 0.0,
                right_count: total.count,
                right_sum_w: total.sum_w,
                right_sum_wy: total.sum_wy,
            }
        });
    }

    let lut = build_column_u8_lut(column, decision);
    let part_backend = resolve_partition_backend_for_kernel(resolved);
    let stats = {
        #[cfg(target_arch = "x86_64")]
        match resolved {
            KernelBackend::Avx512 => {
                #[allow(unsafe_code)]
                // SAFETY: Runtime support for avx512f+avx512dq+avx512vl on x86_64 was verified
                // by `KernelBackend::resolve` immediately prior to this call.
                unsafe {
                    channel_simd_avx512::accumulate_split_stats_f64(
                        rows,
                        values,
                        weights,
                        column,
                        decision,
                        &lut,
                        part_backend,
                    )?
                }
            }
            KernelBackend::Avx2 => {
                #[allow(unsafe_code)]
                // SAFETY: Runtime support for avx2 on x86_64 was verified by
                // `KernelBackend::resolve` immediately prior to this call.
                unsafe {
                    channel_simd_avx2::accumulate_split_stats_f64(
                        rows,
                        values,
                        weights,
                        column,
                        decision,
                        &lut,
                        part_backend,
                    )?
                }
            }
            _ => accumulate_split_stats_f64_scalar(
                rows,
                values,
                weights,
                column,
                decision,
                &lut,
                part_backend,
            )?,
        }
        #[cfg(not(target_arch = "x86_64"))]
        {
            accumulate_split_stats_f64_scalar(
                rows,
                values,
                weights,
                column,
                decision,
                &lut,
                part_backend,
            )?
        }
    };

    if !stats.left_sum_w.is_finite()
        || !stats.left_sum_wy.is_finite()
        || !stats.right_sum_w.is_finite()
        || !stats.right_sum_wy.is_finite()
    {
        return Err(ArborError::InvalidData {
            context: CTX,
            reason: "split sufficient statistic accumulation overflowed f64".to_string(),
        });
    }

    Ok(SplitSufficientStatsF64 {
        left_count: stats.left_count,
        left_sum_w: canonicalize_signed_zero(stats.left_sum_w),
        left_sum_wy: canonicalize_signed_zero(stats.left_sum_wy),
        right_count: stats.right_count,
        right_sum_w: canonicalize_signed_zero(stats.right_sum_w),
        right_sum_wy: canonicalize_signed_zero(stats.right_sum_wy),
    })
}

/// Scatters per-sample sufficient statistics `(count, sum_w, sum_wy)` grouped by `leaf_ids[i]`
/// (`0..num_leaves`) into caller-owned `out_counts[..num_leaves]`, `out_sum_w[..num_leaves]`, and
/// `out_sum_wy[..num_leaves]` (zeroing `0..num_leaves` after upfront fail-closed validation) with
/// `0`-ULP `Scalar == Avx2 == Avx512` determinism and zero heap allocations.
#[allow(clippy::too_many_arguments)]
pub fn accumulate_leaf_stats_by_id_f64(
    leaf_ids: &[u32],
    values: &[f64],
    weights: Option<&[f64]>,
    num_leaves: usize,
    out_counts: &mut [u32],
    out_sum_w: &mut [f64],
    out_sum_wy: &mut [f64],
    backend: KernelBackend,
) -> Result<()> {
    const CTX: &str = "accumulate_leaf_stats_by_id_f64";
    let resolved = backend.resolve()?;
    if num_leaves == 0 {
        return Err(ArborError::InvalidConfig {
            field: "num_leaves",
            reason: "must be >= 1".to_string(),
        });
    }
    if u32::try_from(leaf_ids.len()).is_err() {
        return Err(ArborError::InvalidData {
            context: CTX,
            reason: format!("sample count {} exceeds u32::MAX", leaf_ids.len()),
        });
    }
    if values.len() != leaf_ids.len() {
        return Err(ArborError::ShapeMismatch {
            context: CTX,
            expected: leaf_ids.len(),
            actual: values.len(),
        });
    }
    if let Some(w) = weights
        && w.len() != values.len()
    {
        return Err(ArborError::ShapeMismatch {
            context: CTX,
            expected: values.len(),
            actual: w.len(),
        });
    }
    if out_counts.len() < num_leaves {
        return Err(ArborError::ShapeMismatch {
            context: CTX,
            expected: num_leaves,
            actual: out_counts.len(),
        });
    }
    if out_sum_w.len() < num_leaves {
        return Err(ArborError::ShapeMismatch {
            context: CTX,
            expected: num_leaves,
            actual: out_sum_w.len(),
        });
    }
    if out_sum_wy.len() < num_leaves {
        return Err(ArborError::ShapeMismatch {
            context: CTX,
            expected: num_leaves,
            actual: out_sum_wy.len(),
        });
    }

    // Fail-closed upfront scan reporting earliest offending index before mutating `out_*`.
    for (i, &lid) in leaf_ids.iter().enumerate() {
        if (lid as usize) >= num_leaves {
            return Err(ArborError::InvalidData {
                context: CTX,
                reason: format!("leaf_ids[{i}] = {lid} out of bounds for num_leaves={num_leaves}"),
            });
        }
        let v = values[i];
        if !v.is_finite() {
            return Err(ArborError::InvalidFloat {
                context: CTX,
                index: i,
                value: v,
            });
        }
        if let Some(w) = weights {
            let wi = w[i];
            if !wi.is_finite() || wi < 0.0 {
                return Err(ArborError::InvalidFloat {
                    context: "accumulate_leaf_stats_by_id_f64(weights)",
                    index: i,
                    value: wi,
                });
            }
        }
    }

    #[cfg(target_arch = "x86_64")]
    match resolved {
        KernelBackend::Avx512 => {
            #[allow(unsafe_code)]
            // SAFETY: Runtime support for avx512f+avx512dq+avx512vl on x86_64 was verified
            // by `KernelBackend::resolve` immediately prior to this call.
            unsafe {
                channel_simd_avx512::accumulate_leaf_stats_by_id_f64(
                    leaf_ids, values, weights, num_leaves, out_counts, out_sum_w, out_sum_wy,
                );
            }
        }
        KernelBackend::Avx2 => {
            #[allow(unsafe_code)]
            // SAFETY: Runtime support for avx2 on x86_64 was verified by
            // `KernelBackend::resolve` immediately prior to this call.
            unsafe {
                channel_simd_avx2::accumulate_leaf_stats_by_id_f64(
                    leaf_ids, values, weights, num_leaves, out_counts, out_sum_w, out_sum_wy,
                );
            }
        }
        _ => {
            accumulate_leaf_stats_by_id_f64_scalar(
                leaf_ids, values, weights, num_leaves, out_counts, out_sum_w, out_sum_wy,
            );
        }
    }
    #[cfg(not(target_arch = "x86_64"))]
    {
        let _ = resolved;
        accumulate_leaf_stats_by_id_f64_scalar(
            leaf_ids, values, weights, num_leaves, out_counts, out_sum_w, out_sum_wy,
        );
    }

    for l in 0..num_leaves {
        if !out_sum_w[l].is_finite() || !out_sum_wy[l].is_finite() {
            return Err(ArborError::InvalidData {
                context: CTX,
                reason: format!("leaf {l} sufficient statistic accumulation overflowed f64"),
            });
        }
        out_sum_w[l] = canonicalize_signed_zero(out_sum_w[l]);
        out_sum_wy[l] = canonicalize_signed_zero(out_sum_wy[l]);
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::arena::AlignedVec;
    use crate::dataset::{
        BundledColumn, FeatureColumn, FeatureColumnMeta, INACTIVE_BUNDLE_BIN_SLOT,
    };
    use crate::rng::Xoshiro256PlusPlus;
    use crate::types::FeatureKind;

    fn available_backends() -> Vec<KernelBackend> {
        let mut out = vec![KernelBackend::Scalar];
        if KernelBackend::Avx2.resolve().is_ok() {
            out.push(KernelBackend::Avx2);
        }
        if KernelBackend::Avx512.resolve().is_ok() {
            out.push(KernelBackend::Avx512);
        }
        out
    }

    fn assert_hist_bit_exact(actual: &[HistBin], expected: &[HistBin], ctx: &str) {
        assert_eq!(actual.len(), expected.len(), "{ctx}: len mismatch");
        for (i, (a, e)) in actual.iter().zip(expected.iter()).enumerate() {
            assert_eq!(
                a.sum_grad.to_bits(),
                e.sum_grad.to_bits(),
                "{ctx}[{i}].sum_grad mismatch: got {:?} vs {:?}",
                a.sum_grad,
                e.sum_grad
            );
            assert_eq!(
                a.sum_hess.to_bits(),
                e.sum_hess.to_bits(),
                "{ctx}[{i}].sum_hess mismatch: got {:?} vs {:?}",
                a.sum_hess,
                e.sum_hess
            );
        }
    }

    // ========================================================================
    // Independent Naive Scalar Oracles (ZERO Shared Helpers per #15 §3.2)
    // ========================================================================

    /// Independent naive fixed-block (`block_size.max(32)`) `f64` sum oracle (ZERO shared helpers).
    fn oracle_sum_fixed_block_naive<G: GradSample>(
        ordered_gh: &[G],
        len: usize,
        k_outputs: usize,
        block_size: usize,
    ) -> Vec<HistBin> {
        let mut out = vec![HistBin::zero(); k_outputs];
        if len == 0 {
            return out;
        }
        let bs = block_size.max(32);
        let mut start = 0usize;
        while start < len {
            let end = (start + bs).min(len);
            let mut blk = vec![HistBin::zero(); k_outputs];
            for pos in start..end {
                for k in 0..k_outputs {
                    let (g, h) = ordered_gh[pos * k_outputs + k].to_f64_pair();
                    blk[k].sum_grad += g;
                    blk[k].sum_hess += h;
                }
            }
            for k in 0..k_outputs {
                out[k].sum_grad += blk[k].sum_grad;
                out[k].sum_hess += blk[k].sum_hess;
            }
            start = end;
        }
        out
    }

    /// Independent naive `reconstruct_vector_most_freq_bin` oracle using exact `.sqrt()` guard.
    fn oracle_reconstruct_mfb_naive(
        hist: &[HistBin],
        counts: &[u32],
        nb: usize,
        mfb: usize,
        k_outputs: usize,
        cell_sums: &[HistBin],
        cell_count: u32,
    ) -> (SubtractionStatus, Vec<HistBin>, Vec<u32>) {
        let mut out_h = hist[..nb * k_outputs].to_vec();
        let mut out_c = counts[..nb].to_vec();
        let mut other_cnt = 0u64;
        for (b, &c) in counts.iter().enumerate().take(nb) {
            if b != mfb {
                other_cnt += u64::from(c);
            }
        }
        if other_cnt > u64::from(cell_count) {
            return (SubtractionStatus::NeedsRecompute, out_h, out_c);
        }
        let mfb_cnt = cell_count - other_cnt as u32;
        out_c[mfb] = mfb_cnt;
        if mfb_cnt == 0 {
            for k in 0..k_outputs {
                out_h[mfb * k_outputs + k] = HistBin::zero();
            }
            return (SubtractionStatus::Exact, out_h, out_c);
        }
        for k in 0..k_outputs {
            let mut og = 0.0_f64;
            let mut oh = 0.0_f64;
            for (b, &c) in counts.iter().enumerate().take(nb) {
                if b != mfb && c > 0 {
                    og += hist[b * k_outputs + k].sum_grad;
                    oh += hist[b * k_outputs + k].sum_hess;
                }
            }
            let p = cell_sums[k];
            let dg = p.sum_grad - og;
            let dh = p.sum_hess - oh;
            let cancelled = !dg.is_finite()
                || !dh.is_finite()
                || dh < 0.0
                || (p.sum_hess > 0.0 && p.sum_hess > 1_048_576.0 * dh)
                || p.sum_grad.abs().max(og.abs()) > 1_048_576.0 * dg.abs().max(dh.max(0.0).sqrt());
            if cancelled {
                return (SubtractionStatus::NeedsRecompute, out_h, out_c);
            }
            out_h[mfb * k_outputs + k] = HistBin {
                sum_grad: dg,
                sum_hess: dh,
            };
        }
        (SubtractionStatus::Exact, out_h, out_c)
    }

    /// Independent unpruned brute-force prefix+suffix oracle for
    /// `accumulate_oblivious_cell_unconstrained_gains` (ZERO carry-forward, ZERO subtraction).
    #[allow(clippy::too_many_arguments)]
    fn oracle_oblivious_cell_naive(
        c_bin: &[HistBin],
        c_cnt: &[u32],
        level_bin_cnt: &[u32],
        k_fin: usize,
        k_outputs: usize,
        cell_count: u32,
        parent_gains: &[f64],
        min_child_samples: u32,
        min_child_weight: f64,
        reg_lambda: f64,
    ) -> (Vec<f64>, Vec<u8>) {
        let n_cuts = k_fin.saturating_sub(1);
        let mut gains = vec![0.0_f64; n_cuts];
        let mut any = vec![0u8; n_cuts];
        let eff_min = min_child_samples.max(1);
        if n_cuts == 0 || cell_count < eff_min.saturating_mul(2) {
            return (gains, any);
        }
        for t in 0..n_cuts {
            if c_cnt[t] == 0 && level_bin_cnt[t] == 0 {
                continue;
            }
            let nl: u32 = c_cnt[..=t].iter().copied().sum();
            let Some(nr) = cell_count.checked_sub(nl) else {
                continue;
            };
            if nl < eff_min || nr < eff_min {
                continue;
            }
            let mut any_k = false;
            let mut acc = 0.0_f64;
            for k in 0..k_outputs {
                let mut lg = 0.0_f64;
                let mut lh = 0.0_f64;
                for b in 0..=t {
                    if c_cnt[b] > 0 {
                        lg += c_bin[b * k_outputs + k].sum_grad;
                        lh += c_bin[b * k_outputs + k].sum_hess;
                    }
                }
                let mut rg = 0.0_f64;
                let mut rh = 0.0_f64;
                for b in (t + 1)..k_fin {
                    if c_cnt[b] > 0 {
                        rg += c_bin[b * k_outputs + k].sum_grad;
                        rh += c_bin[b * k_outputs + k].sum_hess;
                    }
                }
                if !lg.is_finite()
                    || !lh.is_finite()
                    || !rg.is_finite()
                    || !rh.is_finite()
                    || lh <= 0.0
                    || rh <= 0.0
                    || lh < min_child_weight
                    || rh < min_child_weight
                {
                    continue;
                }
                let dl = lh + reg_lambda;
                let dr = rh + reg_lambda;
                if dl <= 0.0 || dr <= 0.0 {
                    continue;
                }
                if (dl < 1e-150 && !(-lg / dl).is_finite())
                    || (dr < 1e-150 && !(-rg / dr).is_finite())
                {
                    continue;
                }
                acc += (lg * lg) / dl + (rg * rg) / dr - parent_gains[k];
                any_k = true;
            }
            if any_k {
                any[t] = 1;
                gains[t] = acc;
            }
        }
        (gains, any)
    }

    /// Independent naive row-by-row `f64` accumulation oracle over `0..n`.
    fn oracle_accum_naive<G: GradSample>(
        bins_per_row: &[usize],
        ordered_gh: &[G],
        nb: usize,
        k_outputs: usize,
    ) -> (Vec<HistBin>, Vec<u32>) {
        let mut hist = vec![HistBin::zero(); nb * k_outputs];
        let mut counts = vec![0u32; nb];
        for (pos, &b) in bins_per_row.iter().enumerate() {
            counts[b] += 1;
            for k in 0..k_outputs {
                let (g, h) = ordered_gh[pos * k_outputs + k].to_f64_pair();
                hist[b * k_outputs + k].sum_grad += g;
                hist[b * k_outputs + k].sum_hess += h;
            }
        }
        (hist, counts)
    }

    /// Independent naive exact `.sqrt()` 3-trigger cancellation oracle (`dc == 0 => 0.0`).
    fn oracle_subtract_naive(
        parent_bins: &[HistBin],
        parent_counts: &[u32],
        built_bins: &[HistBin],
        built_counts: &[u32],
        nb: usize,
        k_outputs: usize,
    ) -> (SubtractionStatus, Vec<HistBin>, Vec<u32>) {
        let mut out_bins = vec![HistBin::zero(); nb * k_outputs];
        let mut out_counts = vec![0u32; nb];
        for b in 0..nb {
            let Some(dc) = parent_counts[b].checked_sub(built_counts[b]) else {
                return (SubtractionStatus::NeedsRecompute, out_bins, out_counts);
            };
            out_counts[b] = dc;
            if dc == 0 {
                for k in 0..k_outputs {
                    out_bins[b * k_outputs + k] = HistBin::zero();
                }
            } else {
                for k in 0..k_outputs {
                    let p = parent_bins[b * k_outputs + k];
                    let s = built_bins[b * k_outputs + k];
                    let dg = p.sum_grad - s.sum_grad;
                    let dh = p.sum_hess - s.sum_hess;
                    let cancelled = !dg.is_finite()
                        || !dh.is_finite()
                        || dh < 0.0
                        || (p.sum_hess > 0.0 && p.sum_hess > 1_048_576.0 * dh)
                        || p.sum_grad.abs().max(s.sum_grad.abs())
                            > 1_048_576.0 * dg.abs().max(dh.max(0.0).sqrt());
                    if cancelled {
                        return (SubtractionStatus::NeedsRecompute, out_bins, out_counts);
                    }
                    out_bins[b * k_outputs + k] = HistBin {
                        sum_grad: dg,
                        sum_hess: dh,
                    };
                }
            }
        }
        (SubtractionStatus::Exact, out_bins, out_counts)
    }

    /// Independent brute-force suffix summation split-scan oracle (ZERO `parent - left` shortcut
    /// when `use_guarded_diff == false`, exact `.sqrt()` guarded diff when `true`).
    #[allow(clippy::too_many_arguments)]
    fn oracle_scan_naive(
        hist: &[HistBin],
        counts: &[u32],
        nb: usize,
        k_fin: usize,
        has_missing: bool,
        k_outputs: usize,
        parent_sums: &[HistBin],
        parent_gains: &[f64],
        parent_count: u32,
        gain_threshold: f64,
        min_child_samples: u32,
        min_child_weight: f64,
        reg_lambda: f64,
        use_guarded_diff: bool,
    ) -> Option<VectorUnconstrainedSplitWinner> {
        let eff_min = min_child_samples.max(1);
        if nb <= 1 || k_fin == 0 || parent_count < eff_min.saturating_mul(2) {
            return None;
        }
        let miss_bin = has_missing.then_some(nb - 1);
        let miss_cnt = miss_bin.map_or(0, |mb| counts[mb]);
        let total_fin_cnt = parent_count.saturating_sub(miss_cnt);

        let mut best_gain = gain_threshold;
        let mut best: Option<VectorUnconstrainedSplitWinner> = None;

        let eval = |best: &mut Option<VectorUnconstrainedSplitWinner>,
                    best_gain: &mut f64,
                    tb: u16,
                    default_left: bool,
                    lc: u32,
                    rc: u32,
                    last_l: usize,
                    add_miss_l: bool,
                    r_start: usize,
                    add_miss_r: bool| {
            if lc < eff_min || rc < eff_min {
                return;
            }
            let mut total = 0.0_f64;
            let mut any = false;
            for k in 0..k_outputs {
                let mut l_g = 0.0_f64;
                let mut l_h = 0.0_f64;
                for b in 0..=last_l {
                    if counts[b] > 0 {
                        l_g += hist[b * k_outputs + k].sum_grad;
                        l_h += hist[b * k_outputs + k].sum_hess;
                    }
                }
                if add_miss_l && let Some(mb) = miss_bin {
                    l_g += hist[mb * k_outputs + k].sum_grad;
                    l_h += hist[mb * k_outputs + k].sum_hess;
                }
                let (r_g, r_h) = if r_start >= k_fin && add_miss_r {
                    let mb = miss_bin.unwrap();
                    (
                        hist[mb * k_outputs + k].sum_grad,
                        hist[mb * k_outputs + k].sum_hess,
                    )
                } else {
                    let brute = || {
                        let mut sg = 0.0_f64;
                        let mut sh = 0.0_f64;
                        for b in r_start..k_fin {
                            if counts[b] > 0 {
                                sg += hist[b * k_outputs + k].sum_grad;
                                sh += hist[b * k_outputs + k].sum_hess;
                            }
                        }
                        if add_miss_r && let Some(mb) = miss_bin {
                            sg += hist[mb * k_outputs + k].sum_grad;
                            sh += hist[mb * k_outputs + k].sum_hess;
                        }
                        (sg, sh)
                    };
                    if use_guarded_diff {
                        let p = parent_sums[k];
                        let dg = p.sum_grad - l_g;
                        let dh = p.sum_hess - l_h;
                        let cancelled = !dg.is_finite()
                            || !dh.is_finite()
                            || dh < 0.0
                            || (p.sum_hess > 0.0 && p.sum_hess > 1_048_576.0 * dh)
                            || p.sum_grad.abs().max(l_g.abs())
                                > 1_048_576.0 * dg.abs().max(dh.max(0.0).sqrt());
                        if cancelled { brute() } else { (dg, dh) }
                    } else {
                        brute()
                    }
                };
                if !l_g.is_finite()
                    || !l_h.is_finite()
                    || !r_g.is_finite()
                    || !r_h.is_finite()
                    || l_h <= 0.0
                    || r_h <= 0.0
                    || l_h < min_child_weight
                    || r_h < min_child_weight
                {
                    continue;
                }
                let dl = l_h + reg_lambda;
                let dr = r_h + reg_lambda;
                if dl <= 0.0 || dr <= 0.0 {
                    continue;
                }
                if (dl < 1e-150 && !(-l_g / dl).is_finite())
                    || (dr < 1e-150 && !(-r_g / dr).is_finite())
                {
                    continue;
                }
                let lg = (l_g * l_g) / dl;
                let rg = (r_g * r_g) / dr;
                total += lg + rg - parent_gains[k];
                any = true;
            }
            if any && total.is_finite() && total > *best_gain {
                *best_gain = total;
                *best = Some(VectorUnconstrainedSplitWinner {
                    gain: total,
                    threshold_bin: tb,
                    default_left,
                    left_count: lc,
                    right_count: rc,
                });
            }
        };

        let mut fin_l = 0u32;
        if miss_cnt == 0 {
            for (t, &c) in counts.iter().enumerate().take(k_fin.saturating_sub(1)) {
                if c == 0 {
                    continue;
                }
                fin_l = fin_l.saturating_add(c);
                if fin_l < eff_min {
                    continue;
                }
                let Some(rc) = parent_count.checked_sub(fin_l) else {
                    break;
                };
                if rc < eff_min {
                    break;
                }
                eval(
                    &mut best,
                    &mut best_gain,
                    t as u16,
                    fin_l >= rc,
                    fin_l,
                    rc,
                    t,
                    false,
                    t + 1,
                    false,
                );
            }
        } else {
            for (t, &c) in counts.iter().enumerate().take(k_fin.saturating_sub(1)) {
                if c == 0 {
                    continue;
                }
                fin_l = fin_l.saturating_add(c);
                if fin_l == 0 || fin_l >= total_fin_cnt {
                    continue;
                }
                let lc_dl = fin_l.saturating_add(miss_cnt);
                if let Some(rc_dl) = parent_count.checked_sub(lc_dl) {
                    eval(
                        &mut best,
                        &mut best_gain,
                        t as u16,
                        true,
                        lc_dl,
                        rc_dl,
                        t,
                        true,
                        t + 1,
                        false,
                    );
                }
                if let Some(rc_dr) = parent_count.checked_sub(fin_l) {
                    eval(
                        &mut best,
                        &mut best_gain,
                        t as u16,
                        false,
                        fin_l,
                        rc_dr,
                        t,
                        false,
                        t + 1,
                        true,
                    );
                }
            }
            if total_fin_cnt > 0 {
                let last_fin = k_fin - 1;
                fin_l = fin_l.saturating_add(counts[last_fin]);
                if fin_l > 0 {
                    eval(
                        &mut best,
                        &mut best_gain,
                        last_fin as u16,
                        false,
                        fin_l,
                        miss_cnt,
                        last_fin,
                        false,
                        k_fin,
                        true,
                    );
                }
            }
        }
        best
    }

    fn make_meta(num_bins: u16, most_freq_bin: u16, has_missing: bool) -> FeatureColumnMeta {
        FeatureColumnMeta {
            kind: FeatureKind::Numerical,
            num_bins,
            default_bin: 0,
            most_freq_bin,
            missing_bin: has_missing.then_some(num_bins.saturating_sub(1)),
            has_missing,
            is_trivial: num_bins <= 1,
            sparse_rate: 0.0,
        }
    }

    fn gen_gh_f32(rng: &mut Xoshiro256PlusPlus, len: usize) -> Vec<GradHess> {
        (0..len)
            .map(|_| {
                GradHess::new(
                    ((rng.next_f64() - 0.5) * 20.0) as f32,
                    (rng.next_f64() * 5.0 + 0.01) as f32,
                )
            })
            .collect()
    }

    fn gen_gh_f64(rng: &mut Xoshiro256PlusPlus, len: usize) -> Vec<GradHessF64> {
        (0..len)
            .map(|_| GradHessF64::new((rng.next_f64() - 0.5) * 20.0, rng.next_f64() * 5.0 + 0.01))
            .collect()
    }

    #[test]
    fn oracle_accum_all_encodings_and_unaligned_lengths_0_ulp() {
        let mut rng = Xoshiro256PlusPlus::from_seed(0x4A_001);
        let backends = available_backends();
        let ks = [1usize, 2, 3, 4, 5, 7, 8, 9, 15, 20];
        #[cfg(not(miri))]
        let ns = [0usize, 1, 2, 3, 4, 7, 8, 15, 16, 31, 33, 257, 4099];
        #[cfg(miri)]
        let ns = [0usize, 1, 2, 3, 4, 7, 8, 17];

        for &k in &ks {
            for &n in &ns {
                let total_rows = n.max(1);
                let ordered_f32 = gen_gh_f32(&mut rng, n * k);
                let ordered_f64 = gen_gh_f64(&mut rng, n * k);

                // 1) DenseU4 (nb = 12)
                let nb4 = 12usize;
                let mut u4_bins = Vec::with_capacity(total_rows);
                for _ in 0..total_rows {
                    u4_bins.push((rng.next_u64() as usize) % nb4);
                }
                let mut packed = AlignedVec::<u8, 64>::try_zeroed(total_rows.div_ceil(2)).unwrap();
                for (r, &b) in u4_bins.iter().enumerate() {
                    if (r & 1) == 0 {
                        packed.as_mut_slice()[r >> 1] |= (b as u8) & 0x0F;
                    } else {
                        packed.as_mut_slice()[r >> 1] |= ((b as u8) & 0x0F) << 4;
                    }
                }
                let col_u4 = FeatureColumn::DenseU4 {
                    num_rows: total_rows,
                    packed_bins: packed,
                };
                let meta_u4 = make_meta(nb4 as u16, 0, false);
                let (exp_h32, exp_c32) = oracle_accum_naive(&u4_bins[..n], &ordered_f32, nb4, k);
                let (exp_h64, exp_c64) = oracle_accum_naive(&u4_bins[..n], &ordered_f64, nb4, k);
                let mut cell_sums_32 = vec![HistBin::zero(); k];
                sum_vector_grads_contiguous(
                    &ordered_f32,
                    n,
                    k,
                    64,
                    &mut cell_sums_32,
                    KernelBackend::Scalar,
                )
                .unwrap();
                let mut cell_sums_64 = vec![HistBin::zero(); k];
                sum_vector_grads_contiguous(
                    &ordered_f64,
                    n,
                    k,
                    64,
                    &mut cell_sums_64,
                    KernelBackend::Scalar,
                )
                .unwrap();

                for &bk in &backends {
                    let mut h = vec![HistBin::zero(); nb4 * k];
                    let mut c = vec![0u32; nb4];
                    build_vector_column_histogram_contiguous(
                        &col_u4,
                        &meta_u4,
                        0..n,
                        &ordered_f32,
                        k,
                        &cell_sums_32,
                        true,
                        &mut h,
                        &mut c,
                        bk,
                    )
                    .unwrap();
                    assert_eq!(c, exp_c32);
                    assert_hist_bit_exact(&h, &exp_h32, &format!("DenseU4 f32 K={k} n={n} {bk:?}"));

                    build_vector_column_histogram_contiguous(
                        &col_u4,
                        &meta_u4,
                        0..n,
                        &ordered_f64,
                        k,
                        &cell_sums_64,
                        true,
                        &mut h,
                        &mut c,
                        bk,
                    )
                    .unwrap();
                    assert_eq!(c, exp_c64);
                    assert_hist_bit_exact(&h, &exp_h64, &format!("DenseU4 f64 K={k} n={n} {bk:?}"));
                }

                // 2) DenseU8 (nb = 37) + indexed unsorted
                let nb8 = 37usize;
                let mut u8_raw = AlignedVec::<u8, 64>::try_zeroed(total_rows).unwrap();
                let mut u8_usize = Vec::with_capacity(total_rows);
                for r in 0..total_rows {
                    let b = (rng.next_u64() as usize) % nb8;
                    u8_raw.as_mut_slice()[r] = b as u8;
                    u8_usize.push(b);
                }
                let col_u8 = FeatureColumn::DenseU8 { bins: u8_raw };
                let meta_u8 = make_meta(nb8 as u16, 0, false);
                let (exp_h8, exp_c8) = oracle_accum_naive(&u8_usize[..n], &ordered_f32, nb8, k);
                let perm: Vec<u32> = (0..n as u32).rev().collect();
                let perm_bins: Vec<usize> = perm.iter().map(|&r| u8_usize[r as usize]).collect();
                let (exp_hi, exp_ci) = oracle_accum_naive(&perm_bins, &ordered_f32, nb8, k);
                for &bk in &backends {
                    let mut h = vec![HistBin::zero(); nb8 * k];
                    let mut c = vec![0u32; nb8];
                    build_vector_column_histogram_contiguous(
                        &col_u8,
                        &meta_u8,
                        0..n,
                        &ordered_f32,
                        k,
                        &cell_sums_32,
                        true,
                        &mut h,
                        &mut c,
                        bk,
                    )
                    .unwrap();
                    assert_eq!(c, exp_c8);
                    assert_hist_bit_exact(
                        &h,
                        &exp_h8,
                        &format!("DenseU8 contig K={k} n={n} {bk:?}"),
                    );

                    build_vector_column_histogram_indexed(
                        &col_u8,
                        &meta_u8,
                        &perm,
                        false,
                        &ordered_f32,
                        k,
                        &cell_sums_32,
                        true,
                        &mut h,
                        &mut c,
                        bk,
                    )
                    .unwrap();
                    assert_eq!(c, exp_ci);
                    assert_hist_bit_exact(
                        &h,
                        &exp_hi,
                        &format!("DenseU8 indexed K={k} n={n} {bk:?}"),
                    );
                }

                // 3) DenseU16 (nb = 300 native, 24 under Miri)
                #[cfg(not(miri))]
                let nb16 = 300usize;
                #[cfg(miri)]
                let nb16 = 24usize;
                let mut u16_raw = AlignedVec::<u16, 64>::try_zeroed(total_rows).unwrap();
                let mut u16_usize = Vec::with_capacity(total_rows);
                for r in 0..total_rows {
                    let b = (rng.next_u64() as usize) % nb16;
                    u16_raw.as_mut_slice()[r] = b as u16;
                    u16_usize.push(b);
                }
                let col_u16 = FeatureColumn::DenseU16 { bins: u16_raw };
                let meta_u16 = make_meta(nb16 as u16, 0, false);
                let (exp_h16, exp_c16) = oracle_accum_naive(&u16_usize[..n], &ordered_f32, nb16, k);
                for &bk in &backends {
                    let mut h = vec![HistBin::zero(); nb16 * k];
                    let mut c = vec![0u32; nb16];
                    build_vector_column_histogram_contiguous(
                        &col_u16,
                        &meta_u16,
                        0..n,
                        &ordered_f32,
                        k,
                        &cell_sums_32,
                        true,
                        &mut h,
                        &mut c,
                        bk,
                    )
                    .unwrap();
                    assert_eq!(c, exp_c16);
                    assert_hist_bit_exact(&h, &exp_h16, &format!("DenseU16 K={k} n={n} {bk:?}"));
                }

                // 4) SparseU8 & SparseU16 (mfb = 2, ~20% non-mfb) — verify against independent
                //    unpruned naive dense-materialized row-by-row oracle AND 0-ULP Scalar==Avx2==Avx512.
                let nb_sp = 29usize;
                let mfb = 2usize;
                let mut sp_rows_v = Vec::new();
                let mut sp_bins8_v = Vec::new();
                let mut sp_bins16_v = Vec::new();
                let mut dense_sp_bins = vec![mfb; total_rows];
                for (r, slot) in dense_sp_bins.iter_mut().enumerate().take(total_rows) {
                    if rng.next_u64().is_multiple_of(5) {
                        let mut b = (rng.next_u64() as usize) % nb_sp;
                        if b == mfb {
                            b = (b + 1) % nb_sp;
                        }
                        sp_rows_v.push(r as u32);
                        sp_bins8_v.push(b as u8);
                        sp_bins16_v.push(b as u16);
                        *slot = b;
                    }
                }
                let mut sp_rows_a = AlignedVec::<u32, 64>::try_zeroed(sp_rows_v.len()).unwrap();
                sp_rows_a.as_mut_slice().copy_from_slice(&sp_rows_v);
                let mut sp_b8_a = AlignedVec::<u8, 64>::try_zeroed(sp_bins8_v.len()).unwrap();
                sp_b8_a.as_mut_slice().copy_from_slice(&sp_bins8_v);
                let mut sp_b16_a = AlignedVec::<u16, 64>::try_zeroed(sp_bins16_v.len()).unwrap();
                sp_b16_a.as_mut_slice().copy_from_slice(&sp_bins16_v);

                let col_sp8 = FeatureColumn::SparseU8 {
                    num_rows: total_rows,
                    row_indices: sp_rows_a.clone(),
                    bins: sp_b8_a,
                    most_freq_bin: mfb as u8,
                };
                let col_sp16 = FeatureColumn::SparseU16 {
                    num_rows: total_rows,
                    row_indices: sp_rows_a,
                    bins: sp_b16_a,
                    most_freq_bin: mfb as u16,
                };
                let meta_sp = make_meta(nb_sp as u16, mfb as u16, false);
                let sorted_idx: Vec<u32> = (0..n as u32).collect();

                // Independent unpruned naive oracle on materialized dense bins
                let (naive_sp_h, naive_sp_c) =
                    oracle_accum_naive(&dense_sp_bins[..n], &ordered_f32, nb_sp, k);
                // Independent raw non-mfb + reconstruct oracle (exact 0-ULP for non-cancelled MFB)
                let mut raw_non_mfb_h = naive_sp_h.clone();
                let mut raw_non_mfb_c = naive_sp_c.clone();
                raw_non_mfb_c[mfb] = 0;
                for ch in 0..k {
                    raw_non_mfb_h[mfb * k + ch] = HistBin::zero();
                }
                let (mfb_st, exp_sp_h, exp_sp_c) = oracle_reconstruct_mfb_naive(
                    &raw_non_mfb_h,
                    &raw_non_mfb_c,
                    nb_sp,
                    mfb,
                    k,
                    &cell_sums_32,
                    n as u32,
                );
                let expected_sp_h = if mfb_st == SubtractionStatus::Exact {
                    &exp_sp_h
                } else {
                    &naive_sp_h
                };
                let expected_sp_c = if mfb_st == SubtractionStatus::Exact {
                    &exp_sp_c
                } else {
                    &naive_sp_c
                };
                let sum_abs_g: f64 = ordered_f32.iter().map(|gh| f64::from(gh.grad).abs()).sum();
                let sum_abs_h: f64 = ordered_f32.iter().map(|gh| f64::from(gh.hess).abs()).sum();

                for &bk in &backends {
                    let mut h = vec![HistBin::zero(); nb_sp * k];
                    let mut c = vec![0u32; nb_sp];
                    build_vector_column_histogram_contiguous(
                        &col_sp8,
                        &meta_sp,
                        0..n,
                        &ordered_f32,
                        k,
                        &cell_sums_32,
                        true,
                        &mut h,
                        &mut c,
                        bk,
                    )
                    .unwrap();
                    assert_eq!(c, *expected_sp_c);
                    assert_hist_bit_exact(
                        &h,
                        expected_sp_h,
                        &format!("SparseU8 K={k} n={n} {bk:?}"),
                    );
                    for ch in 0..k {
                        let got_mfb = h[mfb * k + ch];
                        let true_mfb = naive_sp_h[mfb * k + ch];
                        assert!(
                            (got_mfb.sum_grad - true_mfb.sum_grad).abs()
                                <= 1e-11 * sum_abs_g.max(1.0)
                        );
                        assert!(
                            (got_mfb.sum_hess - true_mfb.sum_hess).abs()
                                <= 1e-11 * sum_abs_h.max(1.0)
                        );
                    }

                    build_vector_column_histogram_indexed(
                        &col_sp16,
                        &meta_sp,
                        &sorted_idx,
                        true,
                        &ordered_f32,
                        k,
                        &cell_sums_32,
                        true,
                        &mut h,
                        &mut c,
                        bk,
                    )
                    .unwrap();
                    assert_eq!(c, *expected_sp_c);
                    assert_hist_bit_exact(
                        &h,
                        expected_sp_h,
                        &format!("SparseU16 K={k} n={n} {bk:?}"),
                    );
                }

                // 5) Bundle (DenseU8 + SparseU16) vs naive oracle
                let slot_len = 24usize;
                let mut lut = vec![INACTIVE_BUNDLE_BIN_SLOT; 32];
                for (bb, slot) in lut.iter_mut().enumerate().skip(1) {
                    if bb % 3 != 0 {
                        *slot = (bb % slot_len) as u32;
                    }
                }
                let mut b_dense = AlignedVec::<u8, 64>::try_zeroed(total_rows).unwrap();
                let mut b_exp_h = vec![HistBin::zero(); slot_len * k];
                let mut b_exp_c = vec![0u32; slot_len];
                for r in 0..total_rows {
                    let bb = (rng.next_u64() as usize) % 32;
                    b_dense.as_mut_slice()[r] = bb as u8;
                    if r < n && lut[bb] != INACTIVE_BUNDLE_BIN_SLOT {
                        let s = lut[bb] as usize;
                        b_exp_c[s] += 1;
                        for ch in 0..k {
                            let (g, h) = ordered_f32[r * k + ch].to_f64_pair();
                            b_exp_h[s * k + ch].sum_grad += g;
                            b_exp_h[s * k + ch].sum_hess += h;
                        }
                    }
                }
                let bcol = BundledColumn::DenseU8 { bins: b_dense };
                for &bk in &backends {
                    let mut h = vec![HistBin::zero(); slot_len * k];
                    let mut c = vec![0u32; slot_len];
                    accum_vector_bundle_raw_contiguous(
                        &bcol,
                        0..n,
                        &ordered_f32,
                        k,
                        &lut,
                        slot_len,
                        &mut h,
                        &mut c,
                        bk,
                    )
                    .unwrap();
                    assert_eq!(c, b_exp_c);
                    assert_hist_bit_exact(
                        &h,
                        &b_exp_h,
                        &format!("Bundle DenseU8 K={k} n={n} {bk:?}"),
                    );

                    accum_vector_bundle_raw_indexed(
                        &bcol,
                        &sorted_idx,
                        true,
                        &ordered_f32,
                        k,
                        &lut,
                        slot_len,
                        &mut h,
                        &mut c,
                        bk,
                    )
                    .unwrap();
                    assert_eq!(c, b_exp_c);
                    assert_hist_bit_exact(
                        &h,
                        &b_exp_h,
                        &format!("Bundle indexed K={k} n={n} {bk:?}"),
                    );
                }
            }
        }
    }

    #[test]
    fn oracle_pack_gather_sum_merge_0_ulp() {
        let mut rng = Xoshiro256PlusPlus::from_seed(0x4A_002);
        let backends = available_backends();
        #[cfg(not(miri))]
        let pack_ns = [0usize, 1, 3, 4, 7, 16, 33, 67];
        #[cfg(miri)]
        let pack_ns = [0usize, 1, 3, 4, 7, 17];
        for &k in &[1usize, 2, 3, 4, 5, 7, 8, 9, 15, 20] {
            for &n in &pack_ns {
                let cm32 = gen_gh_f32(&mut rng, n * k);
                let mut ref_pack = vec![GradHess::default(); n * k];
                for r in 0..n {
                    for c in 0..k {
                        ref_pack[r * k + c] = cm32[c * n + r];
                    }
                }
                for &bk in &backends {
                    let mut out = vec![GradHess::default(); n * k];
                    pack_vector_grads_interleaved(&cm32, n, k, &mut out, bk).unwrap();
                    assert_eq!(out, ref_pack, "pack f32 K={k} n={n} {bk:?}");
                }

                let idxs: Vec<u32> = (0..n as u32).rev().collect();
                let mut ref_gath = vec![GradHess::default(); n * k];
                for (pos, &r) in idxs.iter().enumerate() {
                    for c in 0..k {
                        ref_gath[pos * k + c] = ref_pack[(r as usize) * k + c];
                    }
                }
                for &bk in &backends {
                    let mut out = vec![GradHess::default(); n * k];
                    gather_vector_grads_indexed(&ref_pack, &idxs, k, &mut out, bk).unwrap();
                    assert_eq!(out, ref_gath, "gather f32 K={k} n={n} {bk:?}");
                }

                // Fixed-block sum against independent naive oracle (0-ULP across Scalar/Avx2/Avx512)
                let exp_sc = oracle_sum_fixed_block_naive(&ref_pack, n, k, 32);
                let exp_si = oracle_sum_fixed_block_naive(&ref_gath, n, k, 32);
                for &bk in &backends {
                    let mut sc = vec![HistBin::zero(); k];
                    sum_vector_grads_contiguous(&ref_pack, n, k, 32, &mut sc, bk).unwrap();
                    assert_hist_bit_exact(
                        &sc,
                        &exp_sc,
                        &format!("sum_contig f32 K={k} n={n} {bk:?}"),
                    );

                    let mut si = vec![HistBin::zero(); k];
                    sum_vector_grads_indexed(&ref_pack, &idxs, k, 32, &mut si, bk).unwrap();
                    assert_hist_bit_exact(
                        &si,
                        &exp_si,
                        &format!("sum_indexed f32 K={k} n={n} {bk:?}"),
                    );
                }

                // Merge parity + overflow non-mutation
                let nb = 19usize;
                let a_bins: Vec<HistBin> = (0..nb * k)
                    .map(|_| HistBin {
                        sum_grad: rng.next_f64() - 0.5,
                        sum_hess: rng.next_f64() + 0.1,
                    })
                    .collect();
                let b_bins: Vec<HistBin> = (0..nb * k)
                    .map(|_| HistBin {
                        sum_grad: rng.next_f64() - 0.5,
                        sum_hess: rng.next_f64() + 0.1,
                    })
                    .collect();
                let a_cnt: Vec<u32> = (0..nb).map(|i| (i as u32) * 3 + 1).collect();
                let b_cnt: Vec<u32> = (0..nb).map(|i| (i as u32) * 2 + 5).collect();
                let exp_bins: Vec<HistBin> = a_bins
                    .iter()
                    .zip(b_bins.iter())
                    .map(|(x, y)| HistBin {
                        sum_grad: x.sum_grad + y.sum_grad,
                        sum_hess: x.sum_hess + y.sum_hess,
                    })
                    .collect();
                let exp_cnt: Vec<u32> =
                    a_cnt.iter().zip(b_cnt.iter()).map(|(x, y)| x + y).collect();
                for &bk in &backends {
                    let mut db = a_bins.clone();
                    let mut dc = a_cnt.clone();
                    merge_vector_histograms_in_place(&mut db, &mut dc, &b_bins, &b_cnt, nb, k, bk)
                        .unwrap();
                    assert_eq!(dc, exp_cnt);
                    assert_hist_bit_exact(&db, &exp_bins, &format!("merge K={k} {bk:?}"));
                }
            }
        }

        // Merge overflow must leave destination untouched and report earliest overflowing bin.
        let nb = 20usize;
        let k = 7usize;
        let a_bins = vec![
            HistBin {
                sum_grad: 1.0,
                sum_hess: 2.0
            };
            nb * k
        ];
        let b_bins = vec![
            HistBin {
                sum_grad: 3.0,
                sum_hess: 4.0
            };
            nb * k
        ];
        let mut a_cnt = vec![10u32; nb];
        let mut b_cnt = vec![5u32; nb];
        a_cnt[17] = u32::MAX - 2;
        b_cnt[17] = 10;
        for &bk in &backends {
            let mut db = a_bins.clone();
            let mut dc = a_cnt.clone();
            let err =
                merge_vector_histograms_in_place(&mut db, &mut dc, &b_bins, &b_cnt, nb, k, bk)
                    .unwrap_err();
            assert!(matches!(err, ArborError::InvalidData { .. }));
            assert_eq!(dc, a_cnt, "merge overflow mutated counts on {bk:?}");
            assert_hist_bit_exact(&db, &a_bins, &format!("merge overflow non-mutation {bk:?}"));
        }
    }

    #[test]
    fn oracle_subtract_mixed_channel_cancellation_and_2_40_drift() {
        let mut rng = Xoshiro256PlusPlus::from_seed(0x4A_003);
        let backends = available_backends();

        // 1) Clean subtraction across all K in {1,2,3,4,5,7,8,9,15,20} + zero-count bins.
        for &k in &[1usize, 2, 3, 4, 5, 7, 8, 9, 15, 20] {
            let nb = 17usize;
            let mut p_bins = vec![HistBin::zero(); nb * k];
            let mut b_bins = vec![HistBin::zero(); nb * k];
            let mut p_cnt = vec![0u32; nb];
            let mut b_cnt = vec![0u32; nb];
            for bin in 0..nb {
                let c_p = if bin % 4 == 0 { 0 } else { 10 + (bin as u32) };
                let c_b = if bin % 4 == 0 {
                    0
                } else if bin % 3 == 0 {
                    c_p
                } else {
                    c_p / 2
                };
                p_cnt[bin] = c_p;
                b_cnt[bin] = c_b;
                for ch in 0..k {
                    let sg = rng.next_f64() * 2.0 - 1.0;
                    let sh = rng.next_f64() + 0.5;
                    let pg = sg + (rng.next_f64() * 2.0 - 1.0);
                    let ph = sh + rng.next_f64() + 0.5;
                    b_bins[bin * k + ch] = HistBin {
                        sum_grad: sg,
                        sum_hess: sh,
                    };
                    p_bins[bin * k + ch] = HistBin {
                        sum_grad: pg,
                        sum_hess: ph,
                    };
                }
            }
            let (exp_st, exp_bins, exp_cnt) =
                oracle_subtract_naive(&p_bins, &p_cnt, &b_bins, &b_cnt, nb, k);
            assert_eq!(exp_st, SubtractionStatus::Exact);
            for &bk in &backends {
                let mut ob = vec![
                    HistBin {
                        sum_grad: 99.0,
                        sum_hess: 99.0
                    };
                    nb * k
                ];
                let mut oc = vec![99u32; nb];
                let st = subtract_vector_histograms(
                    &p_bins, &p_cnt, &b_bins, &b_cnt, nb, k, &mut ob, &mut oc, bk,
                )
                .unwrap();
                assert_eq!(st, exp_st);
                assert_eq!(oc, exp_cnt);
                assert_hist_bit_exact(&ob, &exp_bins, &format!("sub oop K={k} {bk:?}"));

                let mut iob = p_bins.clone();
                let mut ioc = p_cnt.clone();
                let st_ip = subtract_vector_histograms_in_place(
                    &mut iob, &mut ioc, &b_bins, &b_cnt, nb, k, bk,
                )
                .unwrap();
                assert_eq!(st_ip, exp_st);
                assert_eq!(ioc, exp_cnt);
                assert_hist_bit_exact(&iob, &exp_bins, &format!("sub ip K={k} {bk:?}"));
            }
        }

        // 2) Mandatory Mixed-Channel Scale Vector (#15 §3.2):
        //    K = 7 where ONLY channel k_bad has 1e12 outlier cancelling to 1e-4 while all
        //    other channels have clean 1.0 scale! Verify cancellation is caught without masking.
        for k_bad in [0usize, 3, 6] {
            let k = 7usize;
            let nb = 4usize;
            let mut p_bins = vec![
                HistBin {
                    sum_grad: 4.0,
                    sum_hess: 4.0
                };
                nb * k
            ];
            let mut b_bins = vec![
                HistBin {
                    sum_grad: 2.0,
                    sum_hess: 2.0
                };
                nb * k
            ];
            let p_cnt = vec![10u32; nb];
            let b_cnt = vec![5u32; nb];
            p_bins[2 * k + k_bad] = HistBin {
                sum_grad: 1.0e12 + 1.0e-4,
                sum_hess: 2.0,
            };
            b_bins[2 * k + k_bad] = HistBin {
                sum_grad: 1.0e12,
                sum_hess: 1.0,
            };
            let (exp_st, _, _) = oracle_subtract_naive(&p_bins, &p_cnt, &b_bins, &b_cnt, nb, k);
            assert_eq!(exp_st, SubtractionStatus::NeedsRecompute);
            for &bk in &backends {
                let mut ob = vec![HistBin::zero(); nb * k];
                let mut oc = vec![0u32; nb];
                let st = subtract_vector_histograms(
                    &p_bins, &p_cnt, &b_bins, &b_cnt, nb, k, &mut ob, &mut oc, bk,
                )
                .unwrap();
                assert_eq!(
                    st,
                    SubtractionStatus::NeedsRecompute,
                    "mixed k_bad={k_bad} {bk:?}"
                );
                let mut iob = p_bins.clone();
                let mut ioc = p_cnt.clone();
                let st_ip = subtract_vector_histograms_in_place(
                    &mut iob, &mut ioc, &b_bins, &b_cnt, nb, k, bk,
                )
                .unwrap();
                assert_eq!(
                    st_ip,
                    SubtractionStatus::NeedsRecompute,
                    "mixed ip k_bad={k_bad} {bk:?}"
                );
            }
        }

        // 3) Mandatory 2^40 Drift Vector in subtract + reconstruct_vector_most_freq_bin!
        let big = (1u64 << 40) as f64;
        let k = 7usize;
        let nb = 4usize;
        let mut hist = vec![HistBin::zero(); nb * k];
        let mut cnts = vec![0u32; nb];
        // Non-mfb bins: bin 1 has +2^40, bin 2 has 1.0, bin 3 has -2^40; mfb = 0 has true grad 1.0.
        cnts[1] = 1;
        cnts[2] = 1;
        cnts[3] = 1;
        for ch in 0..k {
            hist[k + ch] = HistBin {
                sum_grad: if ch == 0 { big } else { 1.0 },
                sum_hess: 1.0,
            };
            hist[2 * k + ch] = HistBin {
                sum_grad: 1.0,
                sum_hess: 1.0,
            };
            hist[3 * k + ch] = HistBin {
                sum_grad: if ch == 0 { -big + 1.0e-3 } else { 1.0 },
                sum_hess: 1.0,
            };
        }
        let mut cell_sums = vec![
            HistBin {
                sum_grad: 4.0,
                sum_hess: 4.0
            };
            k
        ];
        // Make parent - other_sum suffer > 2^20 cancellation on k = 0 via +2^40 vs +2^40 - 1.0.
        hist[3 * k] = HistBin {
            sum_grad: 0.0,
            sum_hess: 1.0,
        };
        cell_sums[0] = HistBin {
            sum_grad: big + 1.0,
            sum_hess: 4.0,
        };
        for &bk in &backends {
            let mut h = hist.clone();
            let mut c = cnts.clone();
            let st = reconstruct_vector_most_freq_bin(&mut h, &mut c, nb, 0, k, &cell_sums, 4, bk)
                .unwrap();
            assert_eq!(
                st,
                SubtractionStatus::NeedsRecompute,
                "reconstruct 2^40 drift {bk:?}"
            );
        }

        // 4) Adversarial scales: 1e-50, 1e-9, 1.0, 1e8, 1e13, subnormal, ±0.0, NaN, ±inf, underflow
        let scales = [
            1e-50_f64,
            1e-9,
            1.0,
            1e8,
            1e13,
            f64::from_bits(1),
            0.0,
            -0.0,
            f64::NAN,
            f64::INFINITY,
            f64::NEG_INFINITY,
        ];
        for &sc in &scales {
            let p_bins = vec![
                HistBin {
                    sum_grad: sc,
                    sum_hess: sc.abs()
                };
                7
            ];
            let b_bins = vec![
                HistBin {
                    sum_grad: sc * 0.5,
                    sum_hess: sc.abs() * 0.5
                };
                7
            ];
            let p_cnt = [2u32];
            let b_cnt = [1u32];
            let (exp_st, exp_b, exp_c) =
                oracle_subtract_naive(&p_bins, &p_cnt, &b_bins, &b_cnt, 1, 7);
            for &bk in &backends {
                let mut ob = vec![HistBin::zero(); 7];
                let mut oc = [0u32];
                let st = subtract_vector_histograms(
                    &p_bins, &p_cnt, &b_bins, &b_cnt, 1, 7, &mut ob, &mut oc, bk,
                )
                .unwrap();
                assert_eq!(st, exp_st, "scale={sc:?} {bk:?}");
                if exp_st == SubtractionStatus::Exact {
                    assert_eq!(oc, exp_c.as_slice());
                    assert_hist_bit_exact(&ob, &exp_b, &format!("scale={sc:?} {bk:?}"));
                }
            }
        }
        // Count underflow
        for &bk in &backends {
            let p_bins = vec![HistBin::zero(); 7];
            let b_bins = vec![HistBin::zero(); 7];
            let mut ob = vec![HistBin::zero(); 7];
            let mut oc = [0u32];
            let st = subtract_vector_histograms(
                &p_bins,
                &[3],
                &b_bins,
                &[5],
                1,
                7,
                &mut ob,
                &mut oc,
                bk,
            )
            .unwrap();
            assert_eq!(st, SubtractionStatus::NeedsRecompute);
        }
    }

    #[test]
    fn oracle_scan_and_oblivious_cell_0_ulp_including_nan_and_2_40_drift() {
        let mut rng = Xoshiro256PlusPlus::from_seed(0x4A_004);
        let backends = available_backends();

        // 1) Sweep K in {1,2,3,4,5,7,8,9,15,20,35} for BOTH miss_cnt == 0 and 18% NaN!
        #[cfg(not(miri))]
        let ks = [1usize, 2, 3, 4, 5, 7, 8, 9, 15, 20, 35];
        #[cfg(miri)]
        let ks = [1usize, 2, 3, 4, 5, 7, 8, 9, 15, 20];

        for &k in &ks {
            for &has_missing in &[false, true] {
                let k_fin = 23usize;
                let nb = k_fin + usize::from(has_missing);
                let mut hist = vec![HistBin::zero(); nb * k];
                let mut counts = vec![0u32; nb];
                let mut parent_sums = vec![HistBin::zero(); k];
                let mut parent_count = 0u32;
                for b in 0..k_fin {
                    if b % 5 == 2 {
                        continue; // sparse empty bin hole
                    }
                    let c = ((rng.next_u64() % 11) + 1) as u32;
                    counts[b] = c;
                    parent_count += c;
                    for ch in 0..k {
                        let g = (rng.next_f64() - 0.5) * 10.0;
                        let h = rng.next_f64() * 4.0 + 0.05;
                        hist[b * k + ch] = HistBin {
                            sum_grad: g,
                            sum_hess: h,
                        };
                        parent_sums[ch].add_assign(hist[b * k + ch]);
                    }
                }
                if has_missing {
                    // ~18% NaN
                    let mc = (parent_count / 5).max(3);
                    counts[nb - 1] = mc;
                    parent_count += mc;
                    for ch in 0..k {
                        let g = (rng.next_f64() - 0.5) * 25.0;
                        let h = rng.next_f64() * 4.0 + 0.1;
                        hist[(nb - 1) * k + ch] = HistBin {
                            sum_grad: g,
                            sum_hess: h,
                        };
                        parent_sums[ch].add_assign(hist[(nb - 1) * k + ch]);
                    }
                }
                let reg_lambda = 1.0_f64;
                let parent_gains: Vec<f64> = parent_sums
                    .iter()
                    .map(|p| (p.sum_grad * p.sum_grad) / (p.sum_hess + reg_lambda))
                    .collect();

                let ref_guarded = oracle_scan_naive(
                    &hist,
                    &counts,
                    nb,
                    k_fin,
                    has_missing,
                    k,
                    &parent_sums,
                    &parent_gains,
                    parent_count,
                    0.0,
                    2,
                    1e-3,
                    reg_lambda,
                    true,
                );
                let ref_brute = oracle_scan_naive(
                    &hist,
                    &counts,
                    nb,
                    k_fin,
                    has_missing,
                    k,
                    &parent_sums,
                    &parent_gains,
                    parent_count,
                    0.0,
                    2,
                    1e-3,
                    reg_lambda,
                    false,
                );
                assert_eq!(ref_guarded.is_some(), ref_brute.is_some());
                if let (Some(g), Some(b)) = (ref_guarded, ref_brute) {
                    assert_eq!(g.threshold_bin, b.threshold_bin);
                    assert_eq!(g.default_left, b.default_left);
                    assert!((g.gain - b.gain).abs() <= 1e-11 * g.gain.abs().max(1.0));
                }

                for &bk in &backends {
                    let got = scan_vector_unconstrained_numerical_split(
                        &hist,
                        &counts,
                        nb,
                        k_fin,
                        has_missing,
                        k,
                        &parent_sums,
                        &parent_gains,
                        parent_count,
                        0.0,
                        2,
                        1e-3,
                        reg_lambda,
                        bk,
                    )
                    .unwrap();
                    assert_eq!(got.is_some(), ref_guarded.is_some());
                    if let (Some(g), Some(e)) = (got, ref_guarded) {
                        assert_eq!(
                            g.gain.to_bits(),
                            e.gain.to_bits(),
                            "scan K={k} miss={has_missing} {bk:?}"
                        );
                        assert_eq!(g.threshold_bin, e.threshold_bin);
                        assert_eq!(g.default_left, e.default_left);
                        assert_eq!(g.left_count, e.left_count);
                        assert_eq!(g.right_count, e.right_count);
                    }
                }
            }
        }

        // 2) Explicit `{all finite} vs {NaN}` boundary winner at `t = k_fin - 1, default_left = false`!
        let k = 7usize;
        let k_fin = 5usize;
        let nb = 6usize;
        let mut hist = vec![HistBin::zero(); nb * k];
        let mut counts = vec![0u32; nb];
        let mut parent_sums = vec![HistBin::zero(); k];
        for b in 0..k_fin {
            counts[b] = 4;
            for ch in 0..k {
                hist[b * k + ch] = HistBin {
                    sum_grad: -2.0,
                    sum_hess: 1.0,
                };
                parent_sums[ch].add_assign(hist[b * k + ch]);
            }
        }
        counts[nb - 1] = 5;
        for ch in 0..k {
            hist[(nb - 1) * k + ch] = HistBin {
                sum_grad: 50.0,
                sum_hess: 1.0,
            };
            parent_sums[ch].add_assign(hist[(nb - 1) * k + ch]);
        }
        let parent_gains: Vec<f64> = parent_sums
            .iter()
            .map(|p| (p.sum_grad * p.sum_grad) / (p.sum_hess + 1.0))
            .collect();
        let exp = oracle_scan_naive(
            &hist,
            &counts,
            nb,
            k_fin,
            true,
            k,
            &parent_sums,
            &parent_gains,
            25,
            0.0,
            2,
            0.0,
            1.0,
            false,
        )
        .unwrap();
        assert_eq!(exp.threshold_bin, (k_fin - 1) as u16);
        assert!(!exp.default_left);
        for &bk in &backends {
            let got = scan_vector_unconstrained_numerical_split(
                &hist,
                &counts,
                nb,
                k_fin,
                true,
                k,
                &parent_sums,
                &parent_gains,
                25,
                0.0,
                2,
                0.0,
                1.0,
                bk,
            )
            .unwrap()
            .unwrap();
            assert_eq!(got.gain.to_bits(), exp.gain.to_bits());
            assert_eq!(got.threshold_bin, exp.threshold_bin);
            assert_eq!(got.default_left, exp.default_left);
        }

        // 3) Mandatory 2^40 Drift Vector in split-scan right-sum guard (+2^40, 1.0, -2^40):
        //    Exact brute-force suffix MUST match 0-ULP!
        let big = (1u64 << 40) as f64;
        let k = 7usize;
        let k_fin = 6usize;
        let mut d_hist = vec![HistBin::zero(); k_fin * k];
        let d_cnt = vec![2u32; k_fin];
        let mut d_ps = vec![HistBin::zero(); k];
        let vals = [big, -big, 1.0, 2.0, -3.0, 0.5];
        for b in 0..k_fin {
            for ch in 0..k {
                let g = if ch == 0 { vals[b] } else { (b as f64) - 2.5 };
                d_hist[b * k + ch] = HistBin {
                    sum_grad: g,
                    sum_hess: 1.0,
                };
                d_ps[ch].add_assign(d_hist[b * k + ch]);
            }
        }
        let d_pg: Vec<f64> = d_ps
            .iter()
            .map(|p| (p.sum_grad * p.sum_grad) / (p.sum_hess + 1.0))
            .collect();
        let exp_drift = oracle_scan_naive(
            &d_hist, &d_cnt, k_fin, k_fin, false, k, &d_ps, &d_pg, 12, 0.0, 2, 0.0, 1.0, false,
        );
        for &bk in &backends {
            let got = scan_vector_unconstrained_numerical_split(
                &d_hist, &d_cnt, k_fin, k_fin, false, k, &d_ps, &d_pg, 12, 0.0, 2, 0.0, 1.0, bk,
            )
            .unwrap();
            assert_eq!(got.is_some(), exp_drift.is_some());
            if let (Some(g), Some(e)) = (got, exp_drift) {
                assert_eq!(g.gain.to_bits(), e.gain.to_bits(), "2^40 drift scan {bk:?}");
                assert_eq!(g.threshold_bin, e.threshold_bin);
            }
        }

        // 4) Oblivious cell-outer gain accumulator with `c_cnt[t] == 0 && level_bin_cnt[t] > 0`
        //    carry-forward across all K in {1,2,3,4,5,7,8,9,15,20}!
        for &k in &[1usize, 2, 3, 4, 5, 7, 8, 9, 15, 20] {
            let k_fin = 19usize;
            let n_cuts = k_fin - 1;
            let mut c_bin = vec![HistBin::zero(); k_fin * k];
            let mut c_cnt = vec![0u32; k_fin];
            let mut lvl_cnt = vec![1u32; n_cuts];
            lvl_cnt[3] = 0; // global empty bin
            let mut p_sums = vec![HistBin::zero(); k];
            let mut cell_count = 0u32;
            for b in 0..k_fin {
                if b % 3 == 1 {
                    continue; // cell-empty bin with level_bin_cnt > 0 -> tests carry-forward!
                }
                let c = 3u32;
                c_cnt[b] = c;
                cell_count += c;
                for ch in 0..k {
                    let g = (rng.next_f64() - 0.5) * 8.0;
                    let h = rng.next_f64() * 3.0 + 0.1;
                    c_bin[b * k + ch] = HistBin {
                        sum_grad: g,
                        sum_hess: h,
                    };
                    p_sums[ch].add_assign(c_bin[b * k + ch]);
                }
            }
            let p_gains: Vec<f64> = p_sums
                .iter()
                .map(|p| (p.sum_grad * p.sum_grad) / (p.sum_hess + 1.0))
                .collect();

            let (oracle_bg, oracle_any) = oracle_oblivious_cell_naive(
                &c_bin, &c_cnt, &lvl_cnt, k_fin, k, cell_count, &p_gains, 2, 1e-3, 1.0,
            );
            let mut ref_bg = vec![0.0_f64; n_cuts];
            let mut ref_any = vec![0u8; n_cuts];
            accumulate_oblivious_cell_unconstrained_gains(
                &c_bin,
                &c_cnt,
                &lvl_cnt,
                k_fin,
                k,
                cell_count,
                &p_sums,
                &p_gains,
                2,
                1e-3,
                1.0,
                &mut ref_bg,
                &mut ref_any,
                KernelBackend::Scalar,
            )
            .unwrap();
            assert_eq!(
                ref_any, oracle_any,
                "oblivious any vs independent oracle K={k}"
            );
            for t in 0..n_cuts {
                let scale = oracle_bg[t].abs().max(1.0);
                assert!(
                    (ref_bg[t] - oracle_bg[t]).abs() <= 1e-11 * scale,
                    "oblivious gain vs independent oracle K={k} t={t}: got={} oracle={}",
                    ref_bg[t],
                    oracle_bg[t]
                );
            }

            for &bk in &backends {
                let mut bg = vec![0.0_f64; n_cuts];
                let mut any = vec![0u8; n_cuts];
                accumulate_oblivious_cell_unconstrained_gains(
                    &c_bin, &c_cnt, &lvl_cnt, k_fin, k, cell_count, &p_sums, &p_gains, 2, 1e-3,
                    1.0, &mut bg, &mut any, bk,
                )
                .unwrap();
                assert_eq!(any, oracle_any, "oblivious any K={k} {bk:?}");
                for t in 0..n_cuts {
                    assert_eq!(
                        bg[t].to_bits(),
                        ref_bg[t].to_bits(),
                        "oblivious gain K={k} t={t} {bk:?}"
                    );
                }
            }
        }
    }

    #[test]
    fn oracle_k1_fast_paths_and_partial_flush_regimes_0_ulp() {
        let mut rng = Xoshiro256PlusPlus::from_seed(0x3A_001);
        let backends = available_backends();

        // 1) k_outputs == 1 short-circuits: merge, subtract out-of-place/in-place (exact,
        //    cancellation, underflow), and 128-bit reconstruct_mfb across unaligned nb lengths.
        for &nb in &[1usize, 2, 3, 4, 7, 8, 9, 15, 16, 17, 33] {
            let mut p_bins = vec![HistBin::zero(); nb];
            let mut b_bins = vec![HistBin::zero(); nb];
            let mut p_cnt = vec![0u32; nb];
            let mut b_cnt = vec![0u32; nb];
            for i in 0..nb {
                let c_b = (rng.next_u64() % 7) as u32;
                let c_d = if i % 4 == 0 {
                    0
                } else {
                    ((rng.next_u64() % 5) + 1) as u32
                };
                b_cnt[i] = c_b;
                p_cnt[i] = c_b + c_d;
                b_bins[i] = HistBin {
                    sum_grad: (rng.next_f64() - 0.5) * 4.0,
                    sum_hess: rng.next_f64() * 2.0 + 0.1,
                };
                p_bins[i] = HistBin {
                    sum_grad: b_bins[i].sum_grad + (rng.next_f64() - 0.5) * 4.0,
                    sum_hess: b_bins[i].sum_hess + rng.next_f64() * 2.0 + 0.2,
                };
            }

            // Merge k == 1
            let mut ref_mb = p_bins.clone();
            let mut ref_mc = p_cnt.clone();
            merge_vector_histograms_in_place(
                &mut ref_mb,
                &mut ref_mc,
                &b_bins,
                &b_cnt,
                nb,
                1,
                KernelBackend::Scalar,
            )
            .unwrap();
            for &bk in &backends {
                let mut mb = p_bins.clone();
                let mut mc = p_cnt.clone();
                merge_vector_histograms_in_place(&mut mb, &mut mc, &b_bins, &b_cnt, nb, 1, bk)
                    .unwrap();
                assert_eq!(mc, ref_mc, "k=1 merge cnt nb={nb} {bk:?}");
                assert_hist_bit_exact(&mb, &ref_mb, &format!("k=1 merge nb={nb} {bk:?}"));
            }

            // Subtract out-of-place & in-place k == 1
            let (exp_st, exp_b, exp_c) =
                oracle_subtract_naive(&p_bins, &p_cnt, &b_bins, &b_cnt, nb, 1);
            for &bk in &backends {
                let mut ob = vec![HistBin::zero(); nb];
                let mut oc = vec![0u32; nb];
                let st = subtract_vector_histograms(
                    &p_bins, &p_cnt, &b_bins, &b_cnt, nb, 1, &mut ob, &mut oc, bk,
                )
                .unwrap();
                assert_eq!(st, exp_st, "k=1 sub nb={nb} {bk:?}");
                if exp_st == SubtractionStatus::Exact {
                    assert_eq!(oc, exp_c);
                    assert_hist_bit_exact(&ob, &exp_b, &format!("k=1 sub nb={nb} {bk:?}"));
                }

                let mut iob = p_bins.clone();
                let mut ioc = p_cnt.clone();
                let st_ip = subtract_vector_histograms_in_place(
                    &mut iob, &mut ioc, &b_bins, &b_cnt, nb, 1, bk,
                )
                .unwrap();
                assert_eq!(st_ip, exp_st, "k=1 sub_ip nb={nb} {bk:?}");
                if exp_st == SubtractionStatus::Exact {
                    assert_eq!(ioc, exp_c);
                    assert_hist_bit_exact(&iob, &exp_b, &format!("k=1 sub_ip nb={nb} {bk:?}"));
                }
            }

            // Count underflow k == 1 must return Ok(NeedsRecompute)
            let mut uf_bc = p_cnt.clone();
            uf_bc[nb - 1] = p_cnt[nb - 1].saturating_add(1);
            for &bk in &backends {
                let mut ob = vec![HistBin::zero(); nb];
                let mut oc = vec![0u32; nb];
                let st = subtract_vector_histograms(
                    &p_bins, &p_cnt, &b_bins, &uf_bc, nb, 1, &mut ob, &mut oc, bk,
                )
                .unwrap();
                assert_eq!(st, SubtractionStatus::NeedsRecompute, "k=1 uf {bk:?}");

                let mut iob = p_bins.clone();
                let mut ioc = p_cnt.clone();
                let st_ip = subtract_vector_histograms_in_place(
                    &mut iob, &mut ioc, &b_bins, &uf_bc, nb, 1, bk,
                )
                .unwrap();
                assert_eq!(st_ip, SubtractionStatus::NeedsRecompute, "k=1 uf_ip {bk:?}");
            }

            // reconstruct_vector_most_freq_bin k == 1 (exact & mfb_cnt == 0)
            let mfb = nb / 2;
            let mut total_cnt = 0u32;
            let mut total_sum = HistBin::zero();
            let mut base_h = p_bins.clone();
            let mut base_c = p_cnt.clone();
            for i in 0..nb {
                if i != mfb {
                    total_cnt += base_c[i];
                    if base_c[i] > 0 {
                        total_sum.add_assign(base_h[i]);
                    }
                }
            }
            base_h[mfb] = HistBin::zero();
            base_c[mfb] = 0;
            // Exact case (`mfb_cnt > 0`) against independent naive MFB oracle
            let cell_sum_exact = [HistBin {
                sum_grad: total_sum.sum_grad + 2.5,
                sum_hess: total_sum.sum_hess + 3.0,
            }];
            let (exp_mfb_st, exp_mfb_h, exp_mfb_c) = oracle_reconstruct_mfb_naive(
                &base_h,
                &base_c,
                nb,
                mfb,
                1,
                &cell_sum_exact,
                total_cnt + 2,
            );
            for &bk in &backends {
                let mut h = base_h.clone();
                let mut c = base_c.clone();
                let st = reconstruct_vector_most_freq_bin(
                    &mut h,
                    &mut c,
                    nb,
                    mfb,
                    1,
                    &cell_sum_exact,
                    total_cnt + 2,
                    bk,
                )
                .unwrap();
                assert_eq!(st, exp_mfb_st, "k=1 mfb exact nb={nb} {bk:?}");
                if exp_mfb_st == SubtractionStatus::Exact {
                    assert_eq!(c, exp_mfb_c);
                    assert_hist_bit_exact(&h, &exp_mfb_h, &format!("k=1 mfb exact nb={nb} {bk:?}"));
                }

                // Zero-count mfb case (`mfb_cnt == 0`)
                let mut hz = base_h.clone();
                let mut cz = base_c.clone();
                hz[mfb] = HistBin {
                    sum_grad: 9.0,
                    sum_hess: 9.0,
                };
                let stz = reconstruct_vector_most_freq_bin(
                    &mut hz,
                    &mut cz,
                    nb,
                    mfb,
                    1,
                    &[total_sum],
                    total_cnt,
                    bk,
                )
                .unwrap();
                assert_eq!(stz, SubtractionStatus::Exact);
                assert_eq!(cz[mfb], 0);
                assert_eq!(hz[mfb].sum_grad.to_bits(), 0.0_f64.to_bits());
                assert_eq!(hz[mfb].sum_hess.to_bits(), 0.0_f64.to_bits());
            }
        }

        // 2) Oblivious cell K=1 packed flush regimes: cnt == 1 (scalar), cnt in 2..=4 (256b),
        //    and cnt in 5..=8 (512b), including 2^40 cancellation fallback in every flush size!
        for run_len in 1usize..=9 {
            let k_fin = run_len + 4;
            let n_cuts = k_fin - 1;
            let mut c_bin = vec![HistBin::zero(); k_fin];
            let mut c_cnt = vec![0u32; k_fin];
            let lvl_cnt = vec![1u32; n_cuts];
            let mut p_sum = HistBin::zero();
            let mut cell_count = 0u32;
            let big = (1u64 << 40) as f64;
            // Populate `run_len` consecutive bins (separated by an empty bin at `run_len`)
            // plus two trailing bins so `cnt == run_len` flushes on the empty bin hole!
            for b in 0..k_fin {
                if b == run_len {
                    continue;
                }
                c_cnt[b] = 2;
                cell_count += 2;
                let g = if b == 0 {
                    big
                } else if b == 1 {
                    -big + 0.25
                } else {
                    (rng.next_f64() - 0.5) * 6.0
                };
                c_bin[b] = HistBin {
                    sum_grad: g,
                    sum_hess: rng.next_f64() * 2.0 + 0.5,
                };
                p_sum.add_assign(c_bin[b]);
            }
            let p_gain = [(p_sum.sum_grad * p_sum.sum_grad) / (p_sum.sum_hess + 1.0)];

            let (oracle_bg, oracle_any) = oracle_oblivious_cell_naive(
                &c_bin, &c_cnt, &lvl_cnt, k_fin, 1, cell_count, &p_gain, 2, 1e-3, 1.0,
            );
            let mut ref_bg = vec![0.0_f64; n_cuts];
            let mut ref_any = vec![0u8; n_cuts];
            accumulate_oblivious_cell_unconstrained_gains(
                &c_bin,
                &c_cnt,
                &lvl_cnt,
                k_fin,
                1,
                cell_count,
                &[p_sum],
                &p_gain,
                2,
                1e-3,
                1.0,
                &mut ref_bg,
                &mut ref_any,
                KernelBackend::Scalar,
            )
            .unwrap();
            assert_eq!(
                ref_any, oracle_any,
                "k=1 flush oracle any run_len={run_len}"
            );
            for t in 0..n_cuts {
                let scale = oracle_bg[t].abs().max(1.0);
                assert!(
                    (ref_bg[t] - oracle_bg[t]).abs() <= 1e-10 * scale,
                    "k=1 flush oracle gain run_len={run_len} t={t}: got={} oracle={}",
                    ref_bg[t],
                    oracle_bg[t]
                );
            }
            for &bk in &backends {
                let mut bg = vec![0.0_f64; n_cuts];
                let mut any = vec![0u8; n_cuts];
                accumulate_oblivious_cell_unconstrained_gains(
                    &c_bin,
                    &c_cnt,
                    &lvl_cnt,
                    k_fin,
                    1,
                    cell_count,
                    &[p_sum],
                    &p_gain,
                    2,
                    1e-3,
                    1.0,
                    &mut bg,
                    &mut any,
                    bk,
                )
                .unwrap();
                assert_eq!(any, oracle_any, "k=1 flush run_len={run_len} {bk:?}");
                for t in 0..n_cuts {
                    assert_eq!(
                        bg[t].to_bits(),
                        ref_bg[t].to_bits(),
                        "k=1 flush run_len={run_len} t={t} {bk:?}"
                    );
                }
            }
        }
    }

    #[test]
    fn oblivious_cell_with_missing_packed_flush_and_traps_zero_ulp() {
        let mut rng = Xoshiro256PlusPlus::from_seed(0x6B01_2026);
        let mut backends = vec![KernelBackend::Scalar, KernelBackend::Auto];
        if KernelBackend::Avx2.resolve().is_ok() {
            backends.push(KernelBackend::Avx2);
        }
        if KernelBackend::Avx512.resolve().is_ok() {
            backends.push(KernelBackend::Avx512);
        }

        let big = (1u64 << 40) as f64;
        for &k in &[1usize, 2, 3, 4, 7, 12] {
            for &k_fin in &[1usize, 2, 7, 11] {
                let nb = k_fin + 1;
                let n_cuts = k_fin - 1;
                for &miss_mode in &[0usize, 1, 2] {
                    let mut c_bin = vec![HistBin::zero(); nb * k];
                    let mut c_cnt = vec![0u32; nb];
                    let mut lvl_cnt = vec![1u32; n_cuts];
                    if n_cuts >= 4 {
                        lvl_cnt[2] = 0;
                    }
                    let mut p_sums = vec![HistBin::zero(); k];
                    let mut cell_count = 0u32;

                    for b in 0..k_fin {
                        // Exercise Trap A (leading empty bins) and Trap B (trailing empty bins).
                        if (miss_mode == 1 && b == 0 && k_fin >= 3)
                            || (miss_mode == 2 && b + 1 == k_fin && k_fin >= 3)
                            || (n_cuts >= 4 && b == 2)
                        {
                            continue;
                        }
                        let c = 3u32;
                        c_cnt[b] = c;
                        cell_count += c;
                        for ch in 0..k {
                            let g = if b == 0 && ch == 0 {
                                1.0
                            } else {
                                (rng.next_f64() - 0.5) * 4.0
                            };
                            let h = rng.next_f64() * 1.5 + 0.25;
                            c_bin[b * k + ch] = HistBin {
                                sum_grad: g,
                                sum_hess: h,
                            };
                            p_sums[ch].add_assign(c_bin[b * k + ch]);
                        }
                    }
                    if miss_mode > 0 {
                        let mc = 4u32;
                        c_cnt[k_fin] = mc;
                        cell_count += mc;
                        for ch in 0..k {
                            let g = if miss_mode == 2 && ch == k / 2 {
                                big
                            } else {
                                (rng.next_f64() - 0.5) * 4.0
                            };
                            let h = rng.next_f64() * 1.5 + 0.5;
                            c_bin[k_fin * k + ch] = HistBin {
                                sum_grad: g,
                                sum_hess: h,
                            };
                            p_sums[ch].add_assign(c_bin[k_fin * k + ch]);
                        }
                    }
                    let p_gains: Vec<f64> = p_sums
                        .iter()
                        .map(|p| (p.sum_grad * p.sum_grad) / (p.sum_hess + 1.0))
                        .collect();

                    let mut ref_dl = vec![0.0_f64; n_cuts];
                    let mut ref_any_dl = vec![0u8; n_cuts];
                    let mut ref_dr = vec![0.0_f64; k_fin];
                    let mut ref_any_dr = vec![0u8; k_fin];
                    accumulate_oblivious_cell_unconstrained_gains_with_missing(
                        &c_bin,
                        &c_cnt,
                        &lvl_cnt,
                        k_fin,
                        k,
                        cell_count,
                        &p_sums,
                        &p_gains,
                        2,
                        1e-3,
                        1.0,
                        &mut ref_dl,
                        &mut ref_any_dl,
                        &mut ref_dr,
                        &mut ref_any_dr,
                        KernelBackend::Scalar,
                    )
                    .unwrap();

                    for &bk in &backends[1..] {
                        let mut dl = vec![0.0_f64; n_cuts];
                        let mut any_dl = vec![0u8; n_cuts];
                        let mut dr = vec![0.0_f64; k_fin];
                        let mut any_dr = vec![0u8; k_fin];
                        accumulate_oblivious_cell_unconstrained_gains_with_missing(
                            &c_bin,
                            &c_cnt,
                            &lvl_cnt,
                            k_fin,
                            k,
                            cell_count,
                            &p_sums,
                            &p_gains,
                            2,
                            1e-3,
                            1.0,
                            &mut dl,
                            &mut any_dl,
                            &mut dr,
                            &mut any_dr,
                            bk,
                        )
                        .unwrap();
                        assert_eq!(
                            any_dl, ref_any_dl,
                            "with_missing any_dl K={k} k_fin={k_fin} mode={miss_mode} {bk:?}"
                        );
                        assert_eq!(
                            any_dr, ref_any_dr,
                            "with_missing any_dr K={k} k_fin={k_fin} mode={miss_mode} {bk:?}"
                        );
                        for t in 0..n_cuts {
                            assert_eq!(
                                dl[t].to_bits(),
                                ref_dl[t].to_bits(),
                                "with_missing dl K={k} k_fin={k_fin} mode={miss_mode} t={t} {bk:?}"
                            );
                        }
                        for t in 0..k_fin {
                            assert_eq!(
                                dr[t].to_bits(),
                                ref_dr[t].to_bits(),
                                "with_missing dr K={k} k_fin={k_fin} mode={miss_mode} t={t} {bk:?}"
                            );
                        }
                    }
                }
            }
        }
    }

    #[test]
    fn vector_hist_k_tile4_zero_ulp_oracle() {
        let mut rng = Xoshiro256PlusPlus::from_seed(0x4B54_494C_4534);
        let mut backends = vec![KernelBackend::Scalar];
        if KernelBackend::Avx2.resolve().is_ok() {
            backends.push(KernelBackend::Avx2);
        }
        if KernelBackend::Avx512.resolve().is_ok() {
            backends.push(KernelBackend::Avx512);
        }

        #[cfg(miri)]
        let (ks, nbs): (&[usize], &[usize]) = (&[5, 7, 8, 9, 13], &[16, 33]);
        #[cfg(not(miri))]
        let (ks, nbs): (&[usize], &[usize]) =
            (&[5, 7, 8, 9, 12, 16, 17, 20, 32], &[16, 63, 128, 255, 256]);

        let scales = [1.0e-30_f32, 1.0_f32, 1.0e13_f32];
        for &k in ks {
            for &nb in nbs {
                let n_rows = (nb * 2 + 19).max(67);
                let mut bins = AlignedVec::<u8, 64>::try_zeroed(n_rows).unwrap();
                for (i, slot) in bins.as_mut_slice().iter_mut().enumerate() {
                    *slot = ((i * 37 + 11) % nb) as u8;
                }
                let col = FeatureColumn::DenseU8 { bins };
                let meta = make_meta(nb as u16, 0, false);
                let mut ordered_gh = Vec::with_capacity(n_rows * k);
                for i in 0..n_rows {
                    let s = scales[i % scales.len()];
                    for ch in 0..k {
                        let g = if i == 0 && ch == 0 {
                            (1u64 << 23) as f32
                        } else {
                            ((rng.next_f64() - 0.5) as f32) * s
                        };
                        let h = ((rng.next_f64() + 0.125) as f32) * s;
                        ordered_gh.push(GradHess { grad: g, hess: h });
                    }
                }
                let cell_sums = vec![HistBin::zero(); k];

                // Contiguous oracle
                let mut ref_hist = vec![HistBin::zero(); nb * k];
                let mut ref_cnt = vec![0u32; nb];
                build_vector_column_histogram_contiguous(
                    &col,
                    &meta,
                    0..n_rows,
                    &ordered_gh,
                    k,
                    &cell_sums,
                    false,
                    &mut ref_hist,
                    &mut ref_cnt,
                    KernelBackend::Scalar,
                )
                .unwrap();

                for &bk in &backends[1..] {
                    let mut got_hist = vec![HistBin::zero(); nb * k];
                    let mut got_cnt = vec![0u32; nb];
                    build_vector_column_histogram_contiguous(
                        &col,
                        &meta,
                        0..n_rows,
                        &ordered_gh,
                        k,
                        &cell_sums,
                        false,
                        &mut got_hist,
                        &mut got_cnt,
                        bk,
                    )
                    .unwrap();
                    assert_eq!(got_cnt, ref_cnt, "contig cnt K={k} nb={nb} {bk:?}");
                    for idx in 0..nb * k {
                        assert_eq!(
                            got_hist[idx].sum_grad.to_bits(),
                            ref_hist[idx].sum_grad.to_bits(),
                            "contig grad K={k} nb={nb} idx={idx} {bk:?}"
                        );
                        assert_eq!(
                            got_hist[idx].sum_hess.to_bits(),
                            ref_hist[idx].sum_hess.to_bits(),
                            "contig hess K={k} nb={nb} idx={idx} {bk:?}"
                        );
                    }
                }

                // Indexed oracle (shuffled subset of length `n_rows - 5`)
                let idx_len = n_rows - 5;
                let indices: Vec<u32> = (0..idx_len)
                    .map(|i| ((i * 29 + 3) % n_rows) as u32)
                    .collect();
                let mut ref_ihist = vec![HistBin::zero(); nb * k];
                let mut ref_icnt = vec![0u32; nb];
                build_vector_column_histogram_indexed(
                    &col,
                    &meta,
                    &indices,
                    false,
                    &ordered_gh[..idx_len * k],
                    k,
                    &cell_sums,
                    false,
                    &mut ref_ihist,
                    &mut ref_icnt,
                    KernelBackend::Scalar,
                )
                .unwrap();

                for &bk in &backends[1..] {
                    let mut got_ihist = vec![HistBin::zero(); nb * k];
                    let mut got_icnt = vec![0u32; nb];
                    build_vector_column_histogram_indexed(
                        &col,
                        &meta,
                        &indices,
                        false,
                        &ordered_gh[..idx_len * k],
                        k,
                        &cell_sums,
                        false,
                        &mut got_ihist,
                        &mut got_icnt,
                        bk,
                    )
                    .unwrap();
                    assert_eq!(got_icnt, ref_icnt, "indexed cnt K={k} nb={nb} {bk:?}");
                    for idx in 0..nb * k {
                        assert_eq!(
                            got_ihist[idx].sum_grad.to_bits(),
                            ref_ihist[idx].sum_grad.to_bits(),
                            "indexed grad K={k} nb={nb} idx={idx} {bk:?}"
                        );
                        assert_eq!(
                            got_ihist[idx].sum_hess.to_bits(),
                            ref_ihist[idx].sum_hess.to_bits(),
                            "indexed hess K={k} nb={nb} idx={idx} {bk:?}"
                        );
                    }
                }
            }
        }
    }

    #[test]
    fn channel_hist_and_sufficient_stats_miri_0_ulp_parity() {
        let backends = available_backends();
        let mut rng = Xoshiro256PlusPlus::from_seed(0xC001_5EED);

        // 1) General C-channel sum, dense (including tiled nb=16, C=17 under Miri), sparse,
        //    merge, subtract, and MFB reconstruction across f32 & f64.
        let n = 41usize;
        for &c_ch in &[1usize, 3, 5, 7, 13, 17] {
            let vals_f32: Vec<f32> = (0..n * c_ch)
                .map(|_| ((rng.next_f64() - 0.5) * 20.0) as f32)
                .collect();
            let vals_f64: Vec<f64> = (0..n * c_ch)
                .map(|_| (rng.next_f64() - 0.5) * 20.0)
                .collect();
            let idx_sorted: Vec<u32> = (0..n as u32)
                .map(|i| if i % 7 == 0 && i > 0 { i - 1 } else { i })
                .collect();

            let mut ref_sum32 = vec![0.0_f64; c_ch];
            let mut ref_sum64 = vec![0.0_f64; c_ch];
            sum_channel_values_contiguous(
                &vals_f32,
                n,
                c_ch,
                17,
                &mut ref_sum32,
                KernelBackend::Scalar,
            )
            .unwrap();
            sum_channel_values_contiguous(
                &vals_f64,
                n,
                c_ch,
                17,
                &mut ref_sum64,
                KernelBackend::Scalar,
            )
            .unwrap();

            let mut ref_isum32 = vec![0.0_f64; c_ch];
            let mut ref_isum64 = vec![0.0_f64; c_ch];
            sum_channel_values_indexed(
                &vals_f32,
                &idx_sorted,
                c_ch,
                17,
                &mut ref_isum32,
                KernelBackend::Scalar,
            )
            .unwrap();
            sum_channel_values_indexed(
                &vals_f64,
                &idx_sorted,
                c_ch,
                17,
                &mut ref_isum64,
                KernelBackend::Scalar,
            )
            .unwrap();

            // DenseU8 with nb=16 triggers L1d stack tiling under Miri for C=17 (16*17=272 > 256).
            let nb = 16usize;
            let mut raw = AlignedVec::<u8, 64>::try_zeroed(n).unwrap();
            for r in 0..n {
                raw.as_mut_slice()[r] = (r * 5 % nb) as u8;
            }
            let col_u8 = FeatureColumn::DenseU8 { bins: raw };
            let meta_u8 = make_meta(nb as u16, 0, false);

            let mut ref_h32 = vec![0.0_f64; nb * c_ch];
            let mut ref_c32 = vec![0u32; nb];
            build_channel_column_histogram_contiguous(
                &col_u8,
                &meta_u8,
                0..n,
                &vals_f32,
                c_ch,
                &ref_sum32,
                true,
                &mut ref_h32,
                &mut ref_c32,
                KernelBackend::Scalar,
            )
            .unwrap();

            let mut ref_h64 = vec![0.0_f64; nb * c_ch];
            let mut ref_c64 = vec![0u32; nb];
            build_channel_column_histogram_indexed(
                &col_u8,
                &meta_u8,
                &idx_sorted,
                true,
                &vals_f64,
                c_ch,
                &ref_isum64,
                true,
                &mut ref_h64,
                &mut ref_c64,
                KernelBackend::Scalar,
            )
            .unwrap();

            for &bk in &backends[1..] {
                let mut got_s32 = vec![0.0_f64; c_ch];
                let mut got_s64 = vec![0.0_f64; c_ch];
                sum_channel_values_contiguous(&vals_f32, n, c_ch, 17, &mut got_s32, bk).unwrap();
                sum_channel_values_contiguous(&vals_f64, n, c_ch, 17, &mut got_s64, bk).unwrap();
                for c in 0..c_ch {
                    assert_eq!(got_s32[c].to_bits(), ref_sum32[c].to_bits());
                    assert_eq!(got_s64[c].to_bits(), ref_sum64[c].to_bits());
                }

                let mut got_is32 = vec![0.0_f64; c_ch];
                let mut got_is64 = vec![0.0_f64; c_ch];
                sum_channel_values_indexed(&vals_f32, &idx_sorted, c_ch, 17, &mut got_is32, bk)
                    .unwrap();
                sum_channel_values_indexed(&vals_f64, &idx_sorted, c_ch, 17, &mut got_is64, bk)
                    .unwrap();
                for c in 0..c_ch {
                    assert_eq!(got_is32[c].to_bits(), ref_isum32[c].to_bits());
                    assert_eq!(got_is64[c].to_bits(), ref_isum64[c].to_bits());
                }

                let mut got_h32 = vec![0.0_f64; nb * c_ch];
                let mut got_c32 = vec![0u32; nb];
                build_channel_column_histogram_contiguous(
                    &col_u8,
                    &meta_u8,
                    0..n,
                    &vals_f32,
                    c_ch,
                    &ref_sum32,
                    true,
                    &mut got_h32,
                    &mut got_c32,
                    bk,
                )
                .unwrap();
                assert_eq!(got_c32, ref_c32);
                for i in 0..nb * c_ch {
                    assert_eq!(got_h32[i].to_bits(), ref_h32[i].to_bits());
                }

                let mut got_h64 = vec![0.0_f64; nb * c_ch];
                let mut got_c64 = vec![0u32; nb];
                build_channel_column_histogram_indexed(
                    &col_u8,
                    &meta_u8,
                    &idx_sorted,
                    true,
                    &vals_f64,
                    c_ch,
                    &ref_isum64,
                    true,
                    &mut got_h64,
                    &mut got_c64,
                    bk,
                )
                .unwrap();
                assert_eq!(got_c64, ref_c64);
                for i in 0..nb * c_ch {
                    assert_eq!(got_h64[i].to_bits(), ref_h64[i].to_bits());
                }

                // Merge & subtract + cancellation guard parity.
                let mut merged_s = ref_h32.clone();
                let mut merged_c = ref_c32.clone();
                merge_channel_histograms_in_place(
                    &mut merged_s,
                    &mut merged_c,
                    &ref_h32,
                    &ref_c32,
                    nb,
                    c_ch,
                    bk,
                )
                .unwrap();
                let mut sub_s = vec![0.0_f64; nb * c_ch];
                let mut sub_c = vec![0u32; nb];
                let st = subtract_channel_histograms(
                    &merged_s, &merged_c, &ref_h32, &ref_c32, nb, c_ch, &mut sub_s, &mut sub_c, bk,
                )
                .unwrap();
                assert_eq!(st, SubtractionStatus::Exact);
                assert_eq!(sub_c, ref_c32);
                for i in 0..nb * c_ch {
                    assert_eq!(sub_s[i].to_bits(), ref_h32[i].to_bits());
                }
                let st_ip = subtract_channel_histograms_in_place(
                    &mut merged_s,
                    &mut merged_c,
                    &ref_h32,
                    &ref_c32,
                    nb,
                    c_ch,
                    bk,
                )
                .unwrap();
                assert_eq!(st_ip, SubtractionStatus::Exact);
                assert_eq!(merged_c, ref_c32);
                for i in 0..nb * c_ch {
                    assert_eq!(merged_s[i].to_bits(), ref_h32[i].to_bits());
                }

                // Inject single-channel cancellation on last channel & verify NeedsRecompute.
                let mut bad_p = vec![1.0_f64; nb * c_ch];
                let mut bad_s = vec![0.5_f64; nb * c_ch];
                let pc = vec![5u32; nb];
                let sc = vec![2u32; nb];
                bad_p[(nb - 1) * c_ch + (c_ch - 1)] = 1e8 + 1e-9;
                bad_s[(nb - 1) * c_ch + (c_ch - 1)] = 1e8;
                let st_bad = subtract_channel_histograms(
                    &bad_p, &pc, &bad_s, &sc, nb, c_ch, &mut sub_s, &mut sub_c, bk,
                )
                .unwrap();
                assert_eq!(st_bad, SubtractionStatus::NeedsRecompute);
            }
        }

        // 2) 27B sufficient-statistic accumulators across Scalar == Avx2 == Avx512.
        let m = 29usize;
        let vals: Vec<f64> = (0..m).map(|_| (rng.next_f64() - 0.5) * 100.0).collect();
        let wts: Vec<f64> = (0..m).map(|_| rng.next_f64() * 3.0 + 0.1).collect();
        let rows: Vec<u32> = (0..m as u32).rev().collect();
        let bins: Vec<u8> = (0..m).map(|i| (i % 10) as u8).collect();
        let col = PartitionColumn::DenseU8 {
            bins: &bins,
            num_bins: 10,
        };
        let dec = SplitDecision {
            kind: crate::partition::SplitKind::Numerical { threshold: 4 },
            missing_bin: None,
            default_left: true,
        };
        let num_leaves = 9usize;
        let leaf_ids: Vec<u32> = (0..m).map(|i| (i * 3 % num_leaves) as u32).collect();

        let ref_idx_u =
            accumulate_indexed_sums_f64(&rows, &vals, None, KernelBackend::Scalar).unwrap();
        let ref_idx_w =
            accumulate_indexed_sums_f64(&rows, &vals, Some(&wts), KernelBackend::Scalar).unwrap();
        let ref_sp_u =
            accumulate_split_stats_f64(&rows, &vals, None, col, dec, KernelBackend::Scalar)
                .unwrap();
        let ref_sp_w =
            accumulate_split_stats_f64(&rows, &vals, Some(&wts), col, dec, KernelBackend::Scalar)
                .unwrap();

        let mut ref_lc_u = vec![0u32; num_leaves];
        let mut ref_lw_u = vec![0.0_f64; num_leaves];
        let mut ref_lwy_u = vec![0.0_f64; num_leaves];
        accumulate_leaf_stats_by_id_f64(
            &leaf_ids,
            &vals,
            None,
            num_leaves,
            &mut ref_lc_u,
            &mut ref_lw_u,
            &mut ref_lwy_u,
            KernelBackend::Scalar,
        )
        .unwrap();

        let mut ref_lc_w = vec![0u32; num_leaves];
        let mut ref_lw_w = vec![0.0_f64; num_leaves];
        let mut ref_lwy_w = vec![0.0_f64; num_leaves];
        accumulate_leaf_stats_by_id_f64(
            &leaf_ids,
            &vals,
            Some(&wts),
            num_leaves,
            &mut ref_lc_w,
            &mut ref_lw_w,
            &mut ref_lwy_w,
            KernelBackend::Scalar,
        )
        .unwrap();

        for &bk in &backends[1..] {
            let got_idx_u = accumulate_indexed_sums_f64(&rows, &vals, None, bk).unwrap();
            let got_idx_w = accumulate_indexed_sums_f64(&rows, &vals, Some(&wts), bk).unwrap();
            assert_eq!(got_idx_u.count, ref_idx_u.count);
            assert_eq!(got_idx_u.sum_w.to_bits(), ref_idx_u.sum_w.to_bits());
            assert_eq!(got_idx_u.sum_wy.to_bits(), ref_idx_u.sum_wy.to_bits());
            assert_eq!(got_idx_w.count, ref_idx_w.count);
            assert_eq!(got_idx_w.sum_w.to_bits(), ref_idx_w.sum_w.to_bits());
            assert_eq!(got_idx_w.sum_wy.to_bits(), ref_idx_w.sum_wy.to_bits());

            let got_sp_u = accumulate_split_stats_f64(&rows, &vals, None, col, dec, bk).unwrap();
            let got_sp_w =
                accumulate_split_stats_f64(&rows, &vals, Some(&wts), col, dec, bk).unwrap();
            assert_eq!(got_sp_u.left_count, ref_sp_u.left_count);
            assert_eq!(got_sp_u.right_count, ref_sp_u.right_count);
            assert_eq!(got_sp_u.left_sum_w.to_bits(), ref_sp_u.left_sum_w.to_bits());
            assert_eq!(
                got_sp_u.left_sum_wy.to_bits(),
                ref_sp_u.left_sum_wy.to_bits()
            );
            assert_eq!(
                got_sp_u.right_sum_w.to_bits(),
                ref_sp_u.right_sum_w.to_bits()
            );
            assert_eq!(
                got_sp_u.right_sum_wy.to_bits(),
                ref_sp_u.right_sum_wy.to_bits()
            );
            assert_eq!(got_sp_w.left_count, ref_sp_w.left_count);
            assert_eq!(got_sp_w.right_count, ref_sp_w.right_count);
            assert_eq!(got_sp_w.left_sum_w.to_bits(), ref_sp_w.left_sum_w.to_bits());
            assert_eq!(
                got_sp_w.left_sum_wy.to_bits(),
                ref_sp_w.left_sum_wy.to_bits()
            );
            assert_eq!(
                got_sp_w.right_sum_w.to_bits(),
                ref_sp_w.right_sum_w.to_bits()
            );
            assert_eq!(
                got_sp_w.right_sum_wy.to_bits(),
                ref_sp_w.right_sum_wy.to_bits()
            );

            let mut lc = vec![0u32; num_leaves];
            let mut lw = vec![0.0_f64; num_leaves];
            let mut lwy = vec![0.0_f64; num_leaves];
            accumulate_leaf_stats_by_id_f64(
                &leaf_ids, &vals, None, num_leaves, &mut lc, &mut lw, &mut lwy, bk,
            )
            .unwrap();
            assert_eq!(lc, ref_lc_u);
            for l in 0..num_leaves {
                assert_eq!(lw[l].to_bits(), ref_lw_u[l].to_bits());
                assert_eq!(lwy[l].to_bits(), ref_lwy_u[l].to_bits());
            }

            accumulate_leaf_stats_by_id_f64(
                &leaf_ids,
                &vals,
                Some(&wts),
                num_leaves,
                &mut lc,
                &mut lw,
                &mut lwy,
                bk,
            )
            .unwrap();
            assert_eq!(lc, ref_lc_w);
            for l in 0..num_leaves {
                assert_eq!(lw[l].to_bits(), ref_lw_w[l].to_bits());
                assert_eq!(lwy[l].to_bits(), ref_lwy_w[l].to_bits());
            }
        }
    }
}
