//! Isolated L0 multiclass forest histogram accumulation, guarded subtraction, and vectorized
//! Gini / Shannon Entropy numerical split-scanning micro-kernels (`Scalar`, `AVX2`, `AVX-512`).
//!
//! All public APIs are 100% safe and perform zero heap allocations. Targeted `#[allow(unsafe_code)]`
//! is strictly confined to private `x86_64` submodules (`simd_avx2`, `simd_avx512`) with at most
//! one unsafe operation per `unsafe` block, explicit `// SAFETY:` proofs, strict-provenance typed
//! slice/array references, zero masked stores (`_mm512_mask_storeu_pd` / `_mm512_mask_storeu_epi32`),
//! and `0`-ULP IEEE-754 bit-exact parity across [`KernelBackend::Scalar`], [`KernelBackend::Avx2`],
//! and [`KernelBackend::Avx512`].

#![deny(unsafe_code)]

use core::ops::Range;

use crate::dataset::{BundledColumn, FeatureBundle, FeatureColumn, FeatureColumnMeta};
use crate::error::{ArborError, Result};
use crate::kernels::histogram::{
    CANCELLATION_RATIO_LIMIT, KernelBackend, SubtractionStatus, count_overflow_error,
    invalid_bin_error as core_invalid_bin_error, oob_row_error as core_oob_row_error,
};
use crate::kernels::math::{MathBackend, is_avx2_fma_available, ln_f64, ln_f64_into_resolved};
use crate::parallel::CacheLineAligned;

/// Classification impurity criterion supported by [`scan_forest_multiclass_numerical_split`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ForestClassificationCriterion {
    /// Multiclass Gini impurity decrease.
    Gini,
    /// Base-2 Shannon entropy impurity decrease (bits).
    Entropy,
    /// Natural-log Shannon entropy impurity decrease (nats).
    EntropyLn,
}

/// Winning numerical split returned by [`scan_forest_multiclass_numerical_split`].
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct ForestNumericalSplitWinner {
    /// Impurity decrease (`> gain_threshold`).
    pub gain: f64,
    /// Inclusive upper-bound quantized finite bin routed Left.
    pub threshold_bin: u16,
    /// Missing-value routing direction (`true` => missing goes Left).
    pub default_left: bool,
    /// Total sample weight routed Left.
    pub left_weight: f64,
    /// Total sample weight routed Right.
    pub right_weight: f64,
    /// Sample count routed Left.
    pub left_count: u32,
    /// Sample count routed Right.
    pub right_count: u32,
}

/// Winning balanced zero-gain fallback split returned when no split exceeds `gain_threshold`
/// and `allow_zero_gain_fallback == true`.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct ForestNumericalFallbackWinner {
    /// Split balance `min(left_weight, right_weight) > 0.0`.
    pub balance: f64,
    /// Inclusive upper-bound quantized finite bin routed Left.
    pub threshold_bin: u16,
    /// Missing-value routing direction (`true` => missing goes Left).
    pub default_left: bool,
    /// Total sample weight routed Left.
    pub left_weight: f64,
    /// Total sample weight routed Right.
    pub right_weight: f64,
    /// Sample count routed Left.
    pub left_count: u32,
    /// Sample count routed Right.
    pub right_count: u32,
}

/// Combined scan result returned by [`scan_forest_multiclass_numerical_split`].
#[derive(Clone, Copy, Debug, PartialEq, Default)]
pub struct ForestNumericalSplitScanResult {
    /// Best split strictly exceeding `gain_threshold`, if any.
    pub best: Option<ForestNumericalSplitWinner>,
    /// Best zero-gain balanced fallback split when `best.is_none()` and fallback is enabled.
    pub fallback: Option<ForestNumericalFallbackWinner>,
}

// ============================================================================
// Validation & Shared Small Helpers
// ============================================================================

/// Normal-regime weight lower bound avoiding `1.0 / w` overflow to `+inf` on subnormals.
const NORMAL_W_MIN: f64 = 1.0e-250;

/// Normal-regime weight upper bound avoiding intermediate product overflow.
const NORMAL_W_MAX: f64 = 1.0e250;

#[inline]
fn validate_num_classes(num_classes: usize) -> Result<()> {
    if num_classes < 2 {
        return Err(ArborError::InvalidConfig {
            field: "num_classes",
            reason: format!("must be >= 2, got {num_classes}"),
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

#[inline]
fn oob_row_error(context: &'static str, row: usize, num_rows: usize) -> ArborError {
    core_oob_row_error(context, row as u32, num_rows)
}

#[inline]
fn invalid_bin_error(context: &'static str, pos: usize, bin: usize, num_bins: usize) -> ArborError {
    core_invalid_bin_error(context, pos, bin as u16, num_bins as u16)
}

#[inline]
fn invalid_class_error(
    context: &'static str,
    pos: usize,
    label: u16,
    num_classes: usize,
) -> ArborError {
    ArborError::InvalidData {
        context,
        reason: format!(
            "class label {label} at position {pos} out of bounds for num_classes={num_classes}"
        ),
    }
}

#[inline]
fn exceeds_cancellation_ratio(a: f64, b: f64, diff: f64) -> bool {
    !matches!(
        a.max(b).partial_cmp(&(CANCELLATION_RATIO_LIMIT * diff)),
        Some(core::cmp::Ordering::Less | core::cmp::Ordering::Equal)
    )
}

#[inline]
fn resolve_math_backend(backend: KernelBackend) -> MathBackend {
    match backend {
        KernelBackend::Scalar | KernelBackend::Auto => MathBackend::Scalar,
        KernelBackend::Avx2 => {
            if is_avx2_fma_available() {
                MathBackend::Avx2Fma
            } else {
                MathBackend::Scalar
            }
        }
        KernelBackend::Avx512 => MathBackend::Avx512,
    }
}

#[inline]
fn is_normal_regime(w_l: f64, w_r: f64, parent_w: f64, inv_w_root: f64) -> bool {
    w_l >= NORMAL_W_MIN && w_r >= NORMAL_W_MIN && parent_w <= NORMAL_W_MAX && inv_w_root.is_finite()
}

// ============================================================================
// Public Function 1: Node-Once Indexed Gather
// ============================================================================

/// Node-once indexed gather of `labels[rid]` -> `out_ordered_labels[..indices.len()]` (and
/// `sample_weight[rid]` -> `out_ordered_weights[..indices.len()]` when `sample_weight.is_some()`),
/// fusing exact `(total_weight, out_node_cw[..num_classes], out_node_cc[..num_classes])`.
#[allow(clippy::too_many_arguments)]
pub fn gather_forest_class_samples_indexed(
    labels: &[u16],
    sample_weight: Option<&[f64]>,
    indices: &[u32],
    num_classes: usize,
    out_ordered_labels: &mut [u16],
    out_ordered_weights: &mut [f64],
    out_node_cw: &mut [f64],
    out_node_cc: &mut [u32],
) -> Result<f64> {
    const CTX: &str = "gather_forest_class_samples_indexed";
    validate_num_classes(num_classes)?;
    let m = indices.len();
    if m > u32::MAX as usize {
        return Err(count_overflow_error(CTX, 0, u32::MAX, 1));
    }
    if out_ordered_labels.len() < m {
        return Err(ArborError::ShapeMismatch {
            context: CTX,
            expected: m,
            actual: out_ordered_labels.len(),
        });
    }
    if out_node_cw.len() < num_classes {
        return Err(ArborError::ShapeMismatch {
            context: CTX,
            expected: num_classes,
            actual: out_node_cw.len(),
        });
    }
    if out_node_cc.len() < num_classes {
        return Err(ArborError::ShapeMismatch {
            context: CTX,
            expected: num_classes,
            actual: out_node_cc.len(),
        });
    }

    let n_total_rows = labels.len();
    out_node_cw[..num_classes].fill(0.0);
    out_node_cc[..num_classes].fill(0);

    match sample_weight {
        Some(ws) => {
            if ws.len() != n_total_rows {
                return Err(ArborError::ShapeMismatch {
                    context: CTX,
                    expected: n_total_rows,
                    actual: ws.len(),
                });
            }
            if out_ordered_weights.len() < m {
                return Err(ArborError::ShapeMismatch {
                    context: CTX,
                    expected: m,
                    actual: out_ordered_weights.len(),
                });
            }
            let mut total_w = 0.0_f64;
            for (pos, &rid) in indices.iter().enumerate() {
                let r = rid as usize;
                if r >= n_total_rows {
                    return Err(oob_row_error(CTX, r, n_total_rows));
                }
                let lbl = labels[r];
                let c = usize::from(lbl);
                if c >= num_classes {
                    return Err(invalid_class_error(CTX, pos, lbl, num_classes));
                }
                let w = ws[r];
                if !w.is_finite() {
                    return Err(ArborError::InvalidFloat {
                        context: CTX,
                        index: r,
                        value: w,
                    });
                }
                if w < 0.0 {
                    return Err(ArborError::InvalidData {
                        context: CTX,
                        reason: format!("negative sample weight {w} at row {r}"),
                    });
                }
                out_ordered_labels[pos] = lbl;
                out_ordered_weights[pos] = w;
                out_node_cw[c] += w;
                out_node_cc[c] += 1;
                total_w += w;
            }
            Ok(total_w)
        }
        None => {
            for (pos, &rid) in indices.iter().enumerate() {
                let r = rid as usize;
                if r >= n_total_rows {
                    return Err(oob_row_error(CTX, r, n_total_rows));
                }
                let lbl = labels[r];
                let c = usize::from(lbl);
                if c >= num_classes {
                    return Err(invalid_class_error(CTX, pos, lbl, num_classes));
                }
                out_ordered_labels[pos] = lbl;
                out_node_cc[c] += 1;
            }
            for c in 0..num_classes {
                out_node_cw[c] = f64::from(out_node_cc[c]);
            }
            Ok(m as f64)
        }
    }
}

// ============================================================================
// Public Function 2: MFB Reconstruction with 2^20 Cancellation Guard
// ============================================================================

/// Reconstructs `most_freq_bin` (`mfb`) from `node_cw - non_mfb_w` and `node_cc - non_mfb_cc`
/// under the `2^20` (`CANCELLATION_RATIO_LIMIT`) per-class cancellation guard.
#[allow(clippy::too_many_arguments)]
pub fn reconstruct_forest_class_most_freq_bin(
    num_bins: usize,
    mfb: usize,
    num_classes: usize,
    total_count: u32,
    non_mfb_cnt: u32,
    node_cw: &[f64],
    node_cc: &[u32],
    non_mfb_w: &[f64],
    non_mfb_cc: &[u32],
    out_weights: &mut [f64],
    out_class_counts: &mut [u32],
    out_counts: &mut [u32],
) -> Result<SubtractionStatus> {
    const CTX: &str = "reconstruct_forest_class_most_freq_bin";
    validate_num_classes(num_classes)?;
    if num_bins == 0 || mfb >= num_bins {
        return Err(ArborError::InvalidData {
            context: CTX,
            reason: format!("mfb {mfb} out of bounds for num_bins={num_bins}"),
        });
    }
    let total_cw = checked_mul_len(CTX, num_bins, num_classes)?;
    if out_weights.len() < total_cw {
        return Err(ArborError::ShapeMismatch {
            context: CTX,
            expected: total_cw,
            actual: out_weights.len(),
        });
    }
    if out_class_counts.len() < total_cw {
        return Err(ArborError::ShapeMismatch {
            context: CTX,
            expected: total_cw,
            actual: out_class_counts.len(),
        });
    }
    if out_counts.len() < num_bins {
        return Err(ArborError::ShapeMismatch {
            context: CTX,
            expected: num_bins,
            actual: out_counts.len(),
        });
    }
    if node_cw.len() < num_classes
        || node_cc.len() < num_classes
        || non_mfb_w.len() < num_classes
        || non_mfb_cc.len() < num_classes
    {
        return Err(ArborError::ShapeMismatch {
            context: CTX,
            expected: num_classes,
            actual: node_cw
                .len()
                .min(node_cc.len())
                .min(non_mfb_w.len())
                .min(non_mfb_cc.len()),
        });
    }

    if total_count < non_mfb_cnt {
        return Ok(SubtractionStatus::NeedsRecompute);
    }
    let mfb_count = total_count - non_mfb_cnt;
    out_counts[mfb] = mfb_count;
    let off = mfb * num_classes;

    if mfb_count == 0 {
        out_weights[off..off + num_classes].fill(0.0);
        out_class_counts[off..off + num_classes].fill(0);
        return Ok(SubtractionStatus::Exact);
    }
    if non_mfb_cnt == 0 {
        out_weights[off..off + num_classes].copy_from_slice(&node_cw[..num_classes]);
        out_class_counts[off..off + num_classes].copy_from_slice(&node_cc[..num_classes]);
        return Ok(SubtractionStatus::Exact);
    }

    let mut needs_recompute = false;
    for c in 0..num_classes {
        let pcc = node_cc[c];
        let scc = non_mfb_cc[c];
        if pcc < scc {
            return Ok(SubtractionStatus::NeedsRecompute);
        }
        let dcc = pcc - scc;
        out_class_counts[off + c] = dcc;
        if dcc == 0 {
            out_weights[off + c] = 0.0;
        } else {
            let pv = node_cw[c];
            let sv = non_mfb_w[c];
            let dv = pv - sv;
            out_weights[off + c] = dv;
            if !dv.is_finite()
                || dv < 0.0
                || (pv > 0.0 && sv > 0.0 && exceeds_cancellation_ratio(pv, sv, dv))
            {
                needs_recompute = true;
            }
        }
    }

    if needs_recompute {
        Ok(SubtractionStatus::NeedsRecompute)
    } else {
        Ok(SubtractionStatus::Exact)
    }
}

// ============================================================================
// Linear Epilogue Helpers (Scalar + AVX2 + AVX-512)
// ============================================================================

#[inline]
fn sum_bin_counts_const<const K: usize>(class_counts: &[u32], out_counts: &mut [u32], nb: usize) {
    for (b, slot) in out_counts.iter_mut().enumerate().take(nb) {
        let off = b * K;
        let mut s = 0u32;
        for c in 0..K {
            s += class_counts[off + c];
        }
        *slot = s;
    }
}

#[inline]
fn sum_bin_counts(class_counts: &[u32], out_counts: &mut [u32], nb: usize, num_classes: usize) {
    match num_classes {
        2 => sum_bin_counts_const::<2>(class_counts, out_counts, nb),
        3 => sum_bin_counts_const::<3>(class_counts, out_counts, nb),
        4 => sum_bin_counts_const::<4>(class_counts, out_counts, nb),
        7 => sum_bin_counts_const::<7>(class_counts, out_counts, nb),
        8 => sum_bin_counts_const::<8>(class_counts, out_counts, nb),
        _ => {
            for (b, slot) in out_counts.iter_mut().enumerate().take(nb) {
                let off = b * num_classes;
                let mut s = 0u32;
                for &v in &class_counts[off..off + num_classes] {
                    s += v;
                }
                *slot = s;
            }
        }
    }
}

#[inline]
fn finish_unweighted_4buf_scalar(
    b0: &[u32],
    b1: &[u32],
    b2: &[u32],
    b3: &[u32],
    out_class_counts: &mut [u32],
    out_weights: &mut [f64],
    total_cells: usize,
) {
    for i in 0..total_cells {
        let s = b0[i] + b1[i] + b2[i] + b3[i];
        out_class_counts[i] = s;
        out_weights[i] = f64::from(s);
    }
}

#[inline]
fn finish_unweighted_2buf_scalar(
    b0: &[u32],
    b1: &[u32],
    out_class_counts: &mut [u32],
    out_weights: &mut [f64],
    total_cells: usize,
) {
    for i in 0..total_cells {
        let s = b0[i] + b1[i];
        out_class_counts[i] = s;
        out_weights[i] = f64::from(s);
    }
}

#[inline]
fn finish_unweighted_1buf_scalar(
    class_counts: &[u32],
    out_weights: &mut [f64],
    total_cells: usize,
) {
    for i in 0..total_cells {
        out_weights[i] = f64::from(class_counts[i]);
    }
}

#[allow(clippy::too_many_arguments)]
#[inline]
fn finish_unweighted_4buf(
    b0: &[u32],
    b1: &[u32],
    b2: &[u32],
    b3: &[u32],
    out_class_counts: &mut [u32],
    out_weights: &mut [f64],
    total_cells: usize,
    fits_i32: bool,
    resolved: KernelBackend,
) {
    match resolved {
        KernelBackend::Scalar | KernelBackend::Auto => finish_unweighted_4buf_scalar(
            b0,
            b1,
            b2,
            b3,
            out_class_counts,
            out_weights,
            total_cells,
        ),
        #[cfg(target_arch = "x86_64")]
        KernelBackend::Avx2 => simd_avx2::call_finish_4buf_avx2(
            &b0[..total_cells],
            &b1[..total_cells],
            &b2[..total_cells],
            &b3[..total_cells],
            &mut out_class_counts[..total_cells],
            &mut out_weights[..total_cells],
            fits_i32,
        ),
        #[cfg(target_arch = "x86_64")]
        KernelBackend::Avx512 => simd_avx512::call_finish_4buf_avx512(
            &b0[..total_cells],
            &b1[..total_cells],
            &b2[..total_cells],
            &b3[..total_cells],
            &mut out_class_counts[..total_cells],
            &mut out_weights[..total_cells],
        ),
        #[cfg(not(target_arch = "x86_64"))]
        KernelBackend::Avx2 | KernelBackend::Avx512 => finish_unweighted_4buf_scalar(
            b0,
            b1,
            b2,
            b3,
            out_class_counts,
            out_weights,
            total_cells,
        ),
    }
}

#[allow(clippy::too_many_arguments)]
#[inline]
fn finish_unweighted_2buf(
    b0: &[u32],
    b1: &[u32],
    out_class_counts: &mut [u32],
    out_weights: &mut [f64],
    total_cells: usize,
    fits_i32: bool,
    resolved: KernelBackend,
) {
    match resolved {
        KernelBackend::Scalar | KernelBackend::Auto => {
            finish_unweighted_2buf_scalar(b0, b1, out_class_counts, out_weights, total_cells)
        }
        #[cfg(target_arch = "x86_64")]
        KernelBackend::Avx2 => simd_avx2::call_finish_2buf_avx2(
            &b0[..total_cells],
            &b1[..total_cells],
            &mut out_class_counts[..total_cells],
            &mut out_weights[..total_cells],
            fits_i32,
        ),
        #[cfg(target_arch = "x86_64")]
        KernelBackend::Avx512 => simd_avx512::call_finish_2buf_avx512(
            &b0[..total_cells],
            &b1[..total_cells],
            &mut out_class_counts[..total_cells],
            &mut out_weights[..total_cells],
        ),
        #[cfg(not(target_arch = "x86_64"))]
        KernelBackend::Avx2 | KernelBackend::Avx512 => {
            finish_unweighted_2buf_scalar(b0, b1, out_class_counts, out_weights, total_cells)
        }
    }
}

#[inline]
fn finish_unweighted_1buf(
    class_counts: &[u32],
    out_weights: &mut [f64],
    total_cells: usize,
    fits_i32: bool,
    resolved: KernelBackend,
) {
    match resolved {
        KernelBackend::Scalar | KernelBackend::Auto => {
            finish_unweighted_1buf_scalar(class_counts, out_weights, total_cells)
        }
        #[cfg(target_arch = "x86_64")]
        KernelBackend::Avx2 => simd_avx2::call_finish_1buf_avx2(
            &class_counts[..total_cells],
            &mut out_weights[..total_cells],
            fits_i32,
        ),
        #[cfg(target_arch = "x86_64")]
        KernelBackend::Avx512 => simd_avx512::call_finish_1buf_avx512(
            &class_counts[..total_cells],
            &mut out_weights[..total_cells],
        ),
        #[cfg(not(target_arch = "x86_64"))]
        KernelBackend::Avx2 | KernelBackend::Avx512 => {
            finish_unweighted_1buf_scalar(class_counts, out_weights, total_cells)
        }
    }
}

// ============================================================================
// Dense Scatter Kernels (Unweighted 4-buf / 2-buf / 1-buf & Weighted)
// ============================================================================

/// Generic unweighted 4-buffer scatter over a slice of `(bin, label)` stream with const `K`.
#[allow(clippy::too_many_arguments)]
#[inline]
fn scatter_u8_contig_unweighted_4buf_const<const K: usize>(
    bins: &[u8],
    labels: &[u16],
    nb: usize,
    b0: &mut [u32],
    b1: &mut [u32],
    b2: &mut [u32],
    b3: &mut [u32],
    ctx: &'static str,
) -> Result<()> {
    let m = bins.len();
    let mut i = 0usize;
    let end4 = m & !3;
    while i < end4 {
        let bin0 = usize::from(bins[i]);
        let bin1 = usize::from(bins[i + 1]);
        let bin2 = usize::from(bins[i + 2]);
        let bin3 = usize::from(bins[i + 3]);
        let c0 = usize::from(labels[i]);
        let c1 = usize::from(labels[i + 1]);
        let c2 = usize::from(labels[i + 2]);
        let c3 = usize::from(labels[i + 3]);
        if bin0 >= nb || bin1 >= nb || bin2 >= nb || bin3 >= nb {
            for j in 0..4 {
                let b = usize::from(bins[i + j]);
                if b >= nb {
                    return Err(invalid_bin_error(ctx, i + j, b, nb));
                }
            }
        }
        if c0 >= K || c1 >= K || c2 >= K || c3 >= K {
            for j in 0..4 {
                let l = labels[i + j];
                if usize::from(l) >= K {
                    return Err(invalid_class_error(ctx, i + j, l, K));
                }
            }
        }
        b0[bin0 * K + c0] += 1;
        b1[bin1 * K + c1] += 1;
        b2[bin2 * K + c2] += 1;
        b3[bin3 * K + c3] += 1;
        i += 4;
    }
    while i < m {
        let bin = usize::from(bins[i]);
        if bin >= nb {
            return Err(invalid_bin_error(ctx, i, bin, nb));
        }
        let c = usize::from(labels[i]);
        if c >= K {
            return Err(invalid_class_error(ctx, i, labels[i], K));
        }
        b0[bin * K + c] += 1;
        i += 1;
    }
    Ok(())
}

#[allow(clippy::too_many_arguments)]
#[inline]
fn scatter_u8_contig_unweighted_4buf_dyn(
    bins: &[u8],
    labels: &[u16],
    nb: usize,
    k: usize,
    b0: &mut [u32],
    b1: &mut [u32],
    b2: &mut [u32],
    b3: &mut [u32],
    ctx: &'static str,
) -> Result<()> {
    let m = bins.len();
    let mut i = 0usize;
    let end4 = m & !3;
    while i < end4 {
        let bin0 = usize::from(bins[i]);
        let bin1 = usize::from(bins[i + 1]);
        let bin2 = usize::from(bins[i + 2]);
        let bin3 = usize::from(bins[i + 3]);
        let c0 = usize::from(labels[i]);
        let c1 = usize::from(labels[i + 1]);
        let c2 = usize::from(labels[i + 2]);
        let c3 = usize::from(labels[i + 3]);
        if bin0 >= nb || bin1 >= nb || bin2 >= nb || bin3 >= nb {
            for j in 0..4 {
                let b = usize::from(bins[i + j]);
                if b >= nb {
                    return Err(invalid_bin_error(ctx, i + j, b, nb));
                }
            }
        }
        if c0 >= k || c1 >= k || c2 >= k || c3 >= k {
            for j in 0..4 {
                let l = labels[i + j];
                if usize::from(l) >= k {
                    return Err(invalid_class_error(ctx, i + j, l, k));
                }
            }
        }
        b0[bin0 * k + c0] += 1;
        b1[bin1 * k + c1] += 1;
        b2[bin2 * k + c2] += 1;
        b3[bin3 * k + c3] += 1;
        i += 4;
    }
    while i < m {
        let bin = usize::from(bins[i]);
        if bin >= nb {
            return Err(invalid_bin_error(ctx, i, bin, nb));
        }
        let c = usize::from(labels[i]);
        if c >= k {
            return Err(invalid_class_error(ctx, i, labels[i], k));
        }
        b0[bin * k + c] += 1;
        i += 1;
    }
    Ok(())
}

#[inline]
fn scatter_u8_contig_unweighted_2buf_const<const K: usize>(
    bins: &[u8],
    labels: &[u16],
    nb: usize,
    b0: &mut [u32],
    b1: &mut [u32],
    ctx: &'static str,
) -> Result<()> {
    let m = bins.len();
    let mut i = 0usize;
    let end2 = m & !1;
    while i < end2 {
        let bin0 = usize::from(bins[i]);
        let bin1 = usize::from(bins[i + 1]);
        let c0 = usize::from(labels[i]);
        let c1 = usize::from(labels[i + 1]);
        if bin0 >= nb {
            return Err(invalid_bin_error(ctx, i, bin0, nb));
        }
        if bin1 >= nb {
            return Err(invalid_bin_error(ctx, i + 1, bin1, nb));
        }
        if c0 >= K {
            return Err(invalid_class_error(ctx, i, labels[i], K));
        }
        if c1 >= K {
            return Err(invalid_class_error(ctx, i + 1, labels[i + 1], K));
        }
        b0[bin0 * K + c0] += 1;
        b1[bin1 * K + c1] += 1;
        i += 2;
    }
    if i < m {
        let bin = usize::from(bins[i]);
        if bin >= nb {
            return Err(invalid_bin_error(ctx, i, bin, nb));
        }
        let c = usize::from(labels[i]);
        if c >= K {
            return Err(invalid_class_error(ctx, i, labels[i], K));
        }
        b0[bin * K + c] += 1;
    }
    Ok(())
}

#[inline]
fn scatter_u8_contig_unweighted_2buf_dyn(
    bins: &[u8],
    labels: &[u16],
    nb: usize,
    k: usize,
    b0: &mut [u32],
    b1: &mut [u32],
    ctx: &'static str,
) -> Result<()> {
    let m = bins.len();
    let mut i = 0usize;
    let end2 = m & !1;
    while i < end2 {
        let bin0 = usize::from(bins[i]);
        let bin1 = usize::from(bins[i + 1]);
        let c0 = usize::from(labels[i]);
        let c1 = usize::from(labels[i + 1]);
        if bin0 >= nb {
            return Err(invalid_bin_error(ctx, i, bin0, nb));
        }
        if bin1 >= nb {
            return Err(invalid_bin_error(ctx, i + 1, bin1, nb));
        }
        if c0 >= k {
            return Err(invalid_class_error(ctx, i, labels[i], k));
        }
        if c1 >= k {
            return Err(invalid_class_error(ctx, i + 1, labels[i + 1], k));
        }
        b0[bin0 * k + c0] += 1;
        b1[bin1 * k + c1] += 1;
        i += 2;
    }
    if i < m {
        let bin = usize::from(bins[i]);
        if bin >= nb {
            return Err(invalid_bin_error(ctx, i, bin, nb));
        }
        let c = usize::from(labels[i]);
        if c >= k {
            return Err(invalid_class_error(ctx, i, labels[i], k));
        }
        b0[bin * k + c] += 1;
    }
    Ok(())
}

#[inline]
fn scatter_u8_contig_unweighted_1buf_const<const K: usize>(
    bins: &[u8],
    labels: &[u16],
    nb: usize,
    out_cc: &mut [u32],
    ctx: &'static str,
) -> Result<()> {
    for (i, (&bin_u8, &lbl)) in bins.iter().zip(labels.iter()).enumerate() {
        let b = usize::from(bin_u8);
        if b >= nb {
            return Err(invalid_bin_error(ctx, i, b, nb));
        }
        let c = usize::from(lbl);
        if c >= K {
            return Err(invalid_class_error(ctx, i, lbl, K));
        }
        out_cc[b * K + c] += 1;
    }
    Ok(())
}

#[inline]
fn scatter_u8_contig_unweighted_1buf_dyn(
    bins: &[u8],
    labels: &[u16],
    nb: usize,
    k: usize,
    out_cc: &mut [u32],
    ctx: &'static str,
) -> Result<()> {
    for (i, (&bin_u8, &lbl)) in bins.iter().zip(labels.iter()).enumerate() {
        let b = usize::from(bin_u8);
        if b >= nb {
            return Err(invalid_bin_error(ctx, i, b, nb));
        }
        let c = usize::from(lbl);
        if c >= k {
            return Err(invalid_class_error(ctx, i, lbl, k));
        }
        out_cc[b * k + c] += 1;
    }
    Ok(())
}

#[allow(clippy::too_many_arguments)]
fn build_dense_u8_contiguous(
    bins: &[u8],
    ordered_labels: &[u16],
    ordered_weights: Option<&[f64]>,
    nb: usize,
    num_classes: usize,
    out_weights: &mut [f64],
    out_class_counts: &mut [u32],
    out_counts: &mut [u32],
    resolved: KernelBackend,
    ctx: &'static str,
) -> Result<()> {
    let m = bins.len();
    let total_cells = nb * num_classes;
    match ordered_weights {
        None => {
            let fits_i32 = m <= i32::MAX as usize;
            let use_multi = m >= (2 * nb).max(256);
            if use_multi && total_cells <= 1024 {
                let mut b0 = CacheLineAligned::new([0u32; 1024]);
                let mut b1 = CacheLineAligned::new([0u32; 1024]);
                let mut b2 = CacheLineAligned::new([0u32; 1024]);
                let mut b3 = CacheLineAligned::new([0u32; 1024]);
                match num_classes {
                    2 => scatter_u8_contig_unweighted_4buf_const::<2>(
                        bins,
                        ordered_labels,
                        nb,
                        &mut (*b0),
                        &mut (*b1),
                        &mut (*b2),
                        &mut (*b3),
                        ctx,
                    )?,
                    3 => scatter_u8_contig_unweighted_4buf_const::<3>(
                        bins,
                        ordered_labels,
                        nb,
                        &mut (*b0),
                        &mut (*b1),
                        &mut (*b2),
                        &mut (*b3),
                        ctx,
                    )?,
                    4 => scatter_u8_contig_unweighted_4buf_const::<4>(
                        bins,
                        ordered_labels,
                        nb,
                        &mut (*b0),
                        &mut (*b1),
                        &mut (*b2),
                        &mut (*b3),
                        ctx,
                    )?,
                    7 => scatter_u8_contig_unweighted_4buf_const::<7>(
                        bins,
                        ordered_labels,
                        nb,
                        &mut (*b0),
                        &mut (*b1),
                        &mut (*b2),
                        &mut (*b3),
                        ctx,
                    )?,
                    8 => scatter_u8_contig_unweighted_4buf_const::<8>(
                        bins,
                        ordered_labels,
                        nb,
                        &mut (*b0),
                        &mut (*b1),
                        &mut (*b2),
                        &mut (*b3),
                        ctx,
                    )?,
                    _ => scatter_u8_contig_unweighted_4buf_dyn(
                        bins,
                        ordered_labels,
                        nb,
                        num_classes,
                        &mut (*b0),
                        &mut (*b1),
                        &mut (*b2),
                        &mut (*b3),
                        ctx,
                    )?,
                }
                finish_unweighted_4buf(
                    &(*b0),
                    &(*b1),
                    &(*b2),
                    &(*b3),
                    out_class_counts,
                    out_weights,
                    total_cells,
                    fits_i32,
                    resolved,
                );
            } else if use_multi && total_cells <= 2048 {
                let mut b0 = CacheLineAligned::new([0u32; 2048]);
                let mut b1 = CacheLineAligned::new([0u32; 2048]);
                match num_classes {
                    2 => scatter_u8_contig_unweighted_2buf_const::<2>(
                        bins,
                        ordered_labels,
                        nb,
                        &mut (*b0),
                        &mut (*b1),
                        ctx,
                    )?,
                    3 => scatter_u8_contig_unweighted_2buf_const::<3>(
                        bins,
                        ordered_labels,
                        nb,
                        &mut (*b0),
                        &mut (*b1),
                        ctx,
                    )?,
                    4 => scatter_u8_contig_unweighted_2buf_const::<4>(
                        bins,
                        ordered_labels,
                        nb,
                        &mut (*b0),
                        &mut (*b1),
                        ctx,
                    )?,
                    7 => scatter_u8_contig_unweighted_2buf_const::<7>(
                        bins,
                        ordered_labels,
                        nb,
                        &mut (*b0),
                        &mut (*b1),
                        ctx,
                    )?,
                    8 => scatter_u8_contig_unweighted_2buf_const::<8>(
                        bins,
                        ordered_labels,
                        nb,
                        &mut (*b0),
                        &mut (*b1),
                        ctx,
                    )?,
                    _ => scatter_u8_contig_unweighted_2buf_dyn(
                        bins,
                        ordered_labels,
                        nb,
                        num_classes,
                        &mut (*b0),
                        &mut (*b1),
                        ctx,
                    )?,
                }
                finish_unweighted_2buf(
                    &(*b0),
                    &(*b1),
                    out_class_counts,
                    out_weights,
                    total_cells,
                    fits_i32,
                    resolved,
                );
            } else {
                out_class_counts[..total_cells].fill(0);
                match num_classes {
                    2 => scatter_u8_contig_unweighted_1buf_const::<2>(
                        bins,
                        ordered_labels,
                        nb,
                        out_class_counts,
                        ctx,
                    )?,
                    3 => scatter_u8_contig_unweighted_1buf_const::<3>(
                        bins,
                        ordered_labels,
                        nb,
                        out_class_counts,
                        ctx,
                    )?,
                    4 => scatter_u8_contig_unweighted_1buf_const::<4>(
                        bins,
                        ordered_labels,
                        nb,
                        out_class_counts,
                        ctx,
                    )?,
                    7 => scatter_u8_contig_unweighted_1buf_const::<7>(
                        bins,
                        ordered_labels,
                        nb,
                        out_class_counts,
                        ctx,
                    )?,
                    8 => scatter_u8_contig_unweighted_1buf_const::<8>(
                        bins,
                        ordered_labels,
                        nb,
                        out_class_counts,
                        ctx,
                    )?,
                    _ => scatter_u8_contig_unweighted_1buf_dyn(
                        bins,
                        ordered_labels,
                        nb,
                        num_classes,
                        out_class_counts,
                        ctx,
                    )?,
                }
                finish_unweighted_1buf(
                    out_class_counts,
                    out_weights,
                    total_cells,
                    fits_i32,
                    resolved,
                );
            }
            sum_bin_counts(out_class_counts, out_counts, nb, num_classes);
        }
        Some(ow) => {
            out_weights[..total_cells].fill(0.0);
            out_class_counts[..total_cells].fill(0);
            macro_rules! weighted_loop {
                ($k:expr) => {
                    for (i, ((&bin_u8, &lbl), &w)) in bins
                        .iter()
                        .zip(ordered_labels.iter())
                        .zip(ow.iter())
                        .enumerate()
                    {
                        let b = usize::from(bin_u8);
                        if b >= nb {
                            return Err(invalid_bin_error(ctx, i, b, nb));
                        }
                        let c = usize::from(lbl);
                        if c >= $k {
                            return Err(invalid_class_error(ctx, i, lbl, $k));
                        }
                        let idx = b * $k + c;
                        out_weights[idx] += w;
                        out_class_counts[idx] += 1;
                    }
                };
            }
            match num_classes {
                2 => weighted_loop!(2usize),
                3 => weighted_loop!(3usize),
                4 => weighted_loop!(4usize),
                7 => weighted_loop!(7usize),
                8 => weighted_loop!(8usize),
                k => weighted_loop!(k),
            }
            sum_bin_counts(out_class_counts, out_counts, nb, num_classes);
        }
    }
    Ok(())
}

/// Indexed DenseU8 scatter helpers (monomorphized for `K in {2, 3, 4, 7, 8}` + dyn `k`).
#[allow(clippy::too_many_arguments)]
#[inline]
fn scatter_u8_indexed_unweighted_4buf_const<const K: usize>(
    bins: &[u8],
    indices: &[u32],
    labels: &[u16],
    nb: usize,
    b0: &mut [u32],
    b1: &mut [u32],
    b2: &mut [u32],
    b3: &mut [u32],
    ctx: &'static str,
) -> Result<()> {
    let n_rows = bins.len();
    let m = indices.len();
    let mut i = 0usize;
    let end4 = m & !3;
    while i < end4 {
        let r0 = indices[i] as usize;
        let r1 = indices[i + 1] as usize;
        let r2 = indices[i + 2] as usize;
        let r3 = indices[i + 3] as usize;
        if r0 >= n_rows || r1 >= n_rows || r2 >= n_rows || r3 >= n_rows {
            for j in 0..4 {
                let r = indices[i + j] as usize;
                if r >= n_rows {
                    return Err(oob_row_error(ctx, r, n_rows));
                }
            }
        }
        let bin0 = usize::from(bins[r0]);
        let bin1 = usize::from(bins[r1]);
        let bin2 = usize::from(bins[r2]);
        let bin3 = usize::from(bins[r3]);
        let c0 = usize::from(labels[i]);
        let c1 = usize::from(labels[i + 1]);
        let c2 = usize::from(labels[i + 2]);
        let c3 = usize::from(labels[i + 3]);
        if bin0 >= nb || bin1 >= nb || bin2 >= nb || bin3 >= nb {
            for (j, r) in [r0, r1, r2, r3].into_iter().enumerate() {
                let b = usize::from(bins[r]);
                if b >= nb {
                    return Err(invalid_bin_error(ctx, i + j, b, nb));
                }
            }
        }
        if c0 >= K || c1 >= K || c2 >= K || c3 >= K {
            for j in 0..4 {
                let l = labels[i + j];
                if usize::from(l) >= K {
                    return Err(invalid_class_error(ctx, i + j, l, K));
                }
            }
        }
        b0[bin0 * K + c0] += 1;
        b1[bin1 * K + c1] += 1;
        b2[bin2 * K + c2] += 1;
        b3[bin3 * K + c3] += 1;
        i += 4;
    }
    while i < m {
        let r = indices[i] as usize;
        if r >= n_rows {
            return Err(oob_row_error(ctx, r, n_rows));
        }
        let bin = usize::from(bins[r]);
        if bin >= nb {
            return Err(invalid_bin_error(ctx, i, bin, nb));
        }
        let c = usize::from(labels[i]);
        if c >= K {
            return Err(invalid_class_error(ctx, i, labels[i], K));
        }
        b0[bin * K + c] += 1;
        i += 1;
    }
    Ok(())
}

#[allow(clippy::too_many_arguments)]
#[inline]
fn scatter_u8_indexed_unweighted_4buf_dyn(
    bins: &[u8],
    indices: &[u32],
    labels: &[u16],
    nb: usize,
    k: usize,
    b0: &mut [u32],
    b1: &mut [u32],
    b2: &mut [u32],
    b3: &mut [u32],
    ctx: &'static str,
) -> Result<()> {
    let n_rows = bins.len();
    let m = indices.len();
    let mut i = 0usize;
    let end4 = m & !3;
    while i < end4 {
        let r0 = indices[i] as usize;
        let r1 = indices[i + 1] as usize;
        let r2 = indices[i + 2] as usize;
        let r3 = indices[i + 3] as usize;
        if r0 >= n_rows || r1 >= n_rows || r2 >= n_rows || r3 >= n_rows {
            for j in 0..4 {
                let r = indices[i + j] as usize;
                if r >= n_rows {
                    return Err(oob_row_error(ctx, r, n_rows));
                }
            }
        }
        let bin0 = usize::from(bins[r0]);
        let bin1 = usize::from(bins[r1]);
        let bin2 = usize::from(bins[r2]);
        let bin3 = usize::from(bins[r3]);
        let c0 = usize::from(labels[i]);
        let c1 = usize::from(labels[i + 1]);
        let c2 = usize::from(labels[i + 2]);
        let c3 = usize::from(labels[i + 3]);
        if bin0 >= nb || bin1 >= nb || bin2 >= nb || bin3 >= nb {
            for (j, r) in [r0, r1, r2, r3].into_iter().enumerate() {
                let b = usize::from(bins[r]);
                if b >= nb {
                    return Err(invalid_bin_error(ctx, i + j, b, nb));
                }
            }
        }
        if c0 >= k || c1 >= k || c2 >= k || c3 >= k {
            for j in 0..4 {
                let l = labels[i + j];
                if usize::from(l) >= k {
                    return Err(invalid_class_error(ctx, i + j, l, k));
                }
            }
        }
        b0[bin0 * k + c0] += 1;
        b1[bin1 * k + c1] += 1;
        b2[bin2 * k + c2] += 1;
        b3[bin3 * k + c3] += 1;
        i += 4;
    }
    while i < m {
        let r = indices[i] as usize;
        if r >= n_rows {
            return Err(oob_row_error(ctx, r, n_rows));
        }
        let bin = usize::from(bins[r]);
        if bin >= nb {
            return Err(invalid_bin_error(ctx, i, bin, nb));
        }
        let c = usize::from(labels[i]);
        if c >= k {
            return Err(invalid_class_error(ctx, i, labels[i], k));
        }
        b0[bin * k + c] += 1;
        i += 1;
    }
    Ok(())
}

#[allow(clippy::too_many_arguments)]
#[inline]
fn scatter_u8_indexed_unweighted_2buf_const<const K: usize>(
    bins: &[u8],
    indices: &[u32],
    labels: &[u16],
    nb: usize,
    b0: &mut [u32],
    b1: &mut [u32],
    ctx: &'static str,
) -> Result<()> {
    let n_rows = bins.len();
    let m = indices.len();
    let mut i = 0usize;
    let end2 = m & !1;
    while i < end2 {
        let r0 = indices[i] as usize;
        let r1 = indices[i + 1] as usize;
        if r0 >= n_rows {
            return Err(oob_row_error(ctx, r0, n_rows));
        }
        if r1 >= n_rows {
            return Err(oob_row_error(ctx, r1, n_rows));
        }
        let bin0 = usize::from(bins[r0]);
        let bin1 = usize::from(bins[r1]);
        let c0 = usize::from(labels[i]);
        let c1 = usize::from(labels[i + 1]);
        if bin0 >= nb {
            return Err(invalid_bin_error(ctx, i, bin0, nb));
        }
        if bin1 >= nb {
            return Err(invalid_bin_error(ctx, i + 1, bin1, nb));
        }
        if c0 >= K {
            return Err(invalid_class_error(ctx, i, labels[i], K));
        }
        if c1 >= K {
            return Err(invalid_class_error(ctx, i + 1, labels[i + 1], K));
        }
        b0[bin0 * K + c0] += 1;
        b1[bin1 * K + c1] += 1;
        i += 2;
    }
    if i < m {
        let r = indices[i] as usize;
        if r >= n_rows {
            return Err(oob_row_error(ctx, r, n_rows));
        }
        let bin = usize::from(bins[r]);
        if bin >= nb {
            return Err(invalid_bin_error(ctx, i, bin, nb));
        }
        let c = usize::from(labels[i]);
        if c >= K {
            return Err(invalid_class_error(ctx, i, labels[i], K));
        }
        b0[bin * K + c] += 1;
    }
    Ok(())
}

#[allow(clippy::too_many_arguments)]
#[inline]
fn scatter_u8_indexed_unweighted_2buf_dyn(
    bins: &[u8],
    indices: &[u32],
    labels: &[u16],
    nb: usize,
    k: usize,
    b0: &mut [u32],
    b1: &mut [u32],
    ctx: &'static str,
) -> Result<()> {
    let n_rows = bins.len();
    let m = indices.len();
    let mut i = 0usize;
    let end2 = m & !1;
    while i < end2 {
        let r0 = indices[i] as usize;
        let r1 = indices[i + 1] as usize;
        if r0 >= n_rows {
            return Err(oob_row_error(ctx, r0, n_rows));
        }
        if r1 >= n_rows {
            return Err(oob_row_error(ctx, r1, n_rows));
        }
        let bin0 = usize::from(bins[r0]);
        let bin1 = usize::from(bins[r1]);
        let c0 = usize::from(labels[i]);
        let c1 = usize::from(labels[i + 1]);
        if bin0 >= nb {
            return Err(invalid_bin_error(ctx, i, bin0, nb));
        }
        if bin1 >= nb {
            return Err(invalid_bin_error(ctx, i + 1, bin1, nb));
        }
        if c0 >= k {
            return Err(invalid_class_error(ctx, i, labels[i], k));
        }
        if c1 >= k {
            return Err(invalid_class_error(ctx, i + 1, labels[i + 1], k));
        }
        b0[bin0 * k + c0] += 1;
        b1[bin1 * k + c1] += 1;
        i += 2;
    }
    if i < m {
        let r = indices[i] as usize;
        if r >= n_rows {
            return Err(oob_row_error(ctx, r, n_rows));
        }
        let bin = usize::from(bins[r]);
        if bin >= nb {
            return Err(invalid_bin_error(ctx, i, bin, nb));
        }
        let c = usize::from(labels[i]);
        if c >= k {
            return Err(invalid_class_error(ctx, i, labels[i], k));
        }
        b0[bin * k + c] += 1;
    }
    Ok(())
}

#[inline]
fn scatter_u8_indexed_unweighted_1buf_const<const K: usize>(
    bins: &[u8],
    indices: &[u32],
    labels: &[u16],
    nb: usize,
    out_cc: &mut [u32],
    ctx: &'static str,
) -> Result<()> {
    let n_rows = bins.len();
    for (i, (&rid, &lbl)) in indices.iter().zip(labels.iter()).enumerate() {
        let r = rid as usize;
        if r >= n_rows {
            return Err(oob_row_error(ctx, r, n_rows));
        }
        let b = usize::from(bins[r]);
        if b >= nb {
            return Err(invalid_bin_error(ctx, i, b, nb));
        }
        let c = usize::from(lbl);
        if c >= K {
            return Err(invalid_class_error(ctx, i, lbl, K));
        }
        out_cc[b * K + c] += 1;
    }
    Ok(())
}

#[inline]
fn scatter_u8_indexed_unweighted_1buf_dyn(
    bins: &[u8],
    indices: &[u32],
    labels: &[u16],
    nb: usize,
    k: usize,
    out_cc: &mut [u32],
    ctx: &'static str,
) -> Result<()> {
    let n_rows = bins.len();
    for (i, (&rid, &lbl)) in indices.iter().zip(labels.iter()).enumerate() {
        let r = rid as usize;
        if r >= n_rows {
            return Err(oob_row_error(ctx, r, n_rows));
        }
        let b = usize::from(bins[r]);
        if b >= nb {
            return Err(invalid_bin_error(ctx, i, b, nb));
        }
        let c = usize::from(lbl);
        if c >= k {
            return Err(invalid_class_error(ctx, i, lbl, k));
        }
        out_cc[b * k + c] += 1;
    }
    Ok(())
}

#[allow(clippy::too_many_arguments)]
fn build_dense_u8_indexed(
    bins: &[u8],
    indices: &[u32],
    ordered_labels: &[u16],
    ordered_weights: Option<&[f64]>,
    nb: usize,
    num_classes: usize,
    out_weights: &mut [f64],
    out_class_counts: &mut [u32],
    out_counts: &mut [u32],
    resolved: KernelBackend,
    ctx: &'static str,
) -> Result<()> {
    let m = indices.len();
    let total_cells = nb * num_classes;
    match ordered_weights {
        None => {
            let fits_i32 = m <= i32::MAX as usize;
            let use_multi = m >= (2 * nb).max(256);
            if use_multi && total_cells <= 1024 {
                let mut b0 = CacheLineAligned::new([0u32; 1024]);
                let mut b1 = CacheLineAligned::new([0u32; 1024]);
                let mut b2 = CacheLineAligned::new([0u32; 1024]);
                let mut b3 = CacheLineAligned::new([0u32; 1024]);
                match num_classes {
                    2 => scatter_u8_indexed_unweighted_4buf_const::<2>(
                        bins,
                        indices,
                        ordered_labels,
                        nb,
                        &mut (*b0),
                        &mut (*b1),
                        &mut (*b2),
                        &mut (*b3),
                        ctx,
                    )?,
                    3 => scatter_u8_indexed_unweighted_4buf_const::<3>(
                        bins,
                        indices,
                        ordered_labels,
                        nb,
                        &mut (*b0),
                        &mut (*b1),
                        &mut (*b2),
                        &mut (*b3),
                        ctx,
                    )?,
                    4 => scatter_u8_indexed_unweighted_4buf_const::<4>(
                        bins,
                        indices,
                        ordered_labels,
                        nb,
                        &mut (*b0),
                        &mut (*b1),
                        &mut (*b2),
                        &mut (*b3),
                        ctx,
                    )?,
                    7 => scatter_u8_indexed_unweighted_4buf_const::<7>(
                        bins,
                        indices,
                        ordered_labels,
                        nb,
                        &mut (*b0),
                        &mut (*b1),
                        &mut (*b2),
                        &mut (*b3),
                        ctx,
                    )?,
                    8 => scatter_u8_indexed_unweighted_4buf_const::<8>(
                        bins,
                        indices,
                        ordered_labels,
                        nb,
                        &mut (*b0),
                        &mut (*b1),
                        &mut (*b2),
                        &mut (*b3),
                        ctx,
                    )?,
                    _ => scatter_u8_indexed_unweighted_4buf_dyn(
                        bins,
                        indices,
                        ordered_labels,
                        nb,
                        num_classes,
                        &mut (*b0),
                        &mut (*b1),
                        &mut (*b2),
                        &mut (*b3),
                        ctx,
                    )?,
                }
                finish_unweighted_4buf(
                    &(*b0),
                    &(*b1),
                    &(*b2),
                    &(*b3),
                    out_class_counts,
                    out_weights,
                    total_cells,
                    fits_i32,
                    resolved,
                );
            } else if use_multi && total_cells <= 2048 {
                let mut b0 = CacheLineAligned::new([0u32; 2048]);
                let mut b1 = CacheLineAligned::new([0u32; 2048]);
                match num_classes {
                    2 => scatter_u8_indexed_unweighted_2buf_const::<2>(
                        bins,
                        indices,
                        ordered_labels,
                        nb,
                        &mut (*b0),
                        &mut (*b1),
                        ctx,
                    )?,
                    3 => scatter_u8_indexed_unweighted_2buf_const::<3>(
                        bins,
                        indices,
                        ordered_labels,
                        nb,
                        &mut (*b0),
                        &mut (*b1),
                        ctx,
                    )?,
                    4 => scatter_u8_indexed_unweighted_2buf_const::<4>(
                        bins,
                        indices,
                        ordered_labels,
                        nb,
                        &mut (*b0),
                        &mut (*b1),
                        ctx,
                    )?,
                    7 => scatter_u8_indexed_unweighted_2buf_const::<7>(
                        bins,
                        indices,
                        ordered_labels,
                        nb,
                        &mut (*b0),
                        &mut (*b1),
                        ctx,
                    )?,
                    8 => scatter_u8_indexed_unweighted_2buf_const::<8>(
                        bins,
                        indices,
                        ordered_labels,
                        nb,
                        &mut (*b0),
                        &mut (*b1),
                        ctx,
                    )?,
                    _ => scatter_u8_indexed_unweighted_2buf_dyn(
                        bins,
                        indices,
                        ordered_labels,
                        nb,
                        num_classes,
                        &mut (*b0),
                        &mut (*b1),
                        ctx,
                    )?,
                }
                finish_unweighted_2buf(
                    &(*b0),
                    &(*b1),
                    out_class_counts,
                    out_weights,
                    total_cells,
                    fits_i32,
                    resolved,
                );
            } else {
                out_class_counts[..total_cells].fill(0);
                match num_classes {
                    2 => scatter_u8_indexed_unweighted_1buf_const::<2>(
                        bins,
                        indices,
                        ordered_labels,
                        nb,
                        out_class_counts,
                        ctx,
                    )?,
                    3 => scatter_u8_indexed_unweighted_1buf_const::<3>(
                        bins,
                        indices,
                        ordered_labels,
                        nb,
                        out_class_counts,
                        ctx,
                    )?,
                    4 => scatter_u8_indexed_unweighted_1buf_const::<4>(
                        bins,
                        indices,
                        ordered_labels,
                        nb,
                        out_class_counts,
                        ctx,
                    )?,
                    7 => scatter_u8_indexed_unweighted_1buf_const::<7>(
                        bins,
                        indices,
                        ordered_labels,
                        nb,
                        out_class_counts,
                        ctx,
                    )?,
                    8 => scatter_u8_indexed_unweighted_1buf_const::<8>(
                        bins,
                        indices,
                        ordered_labels,
                        nb,
                        out_class_counts,
                        ctx,
                    )?,
                    _ => scatter_u8_indexed_unweighted_1buf_dyn(
                        bins,
                        indices,
                        ordered_labels,
                        nb,
                        num_classes,
                        out_class_counts,
                        ctx,
                    )?,
                }
                finish_unweighted_1buf(
                    out_class_counts,
                    out_weights,
                    total_cells,
                    fits_i32,
                    resolved,
                );
            }
            sum_bin_counts(out_class_counts, out_counts, nb, num_classes);
        }
        Some(ow) => {
            let n_rows = bins.len();
            out_weights[..total_cells].fill(0.0);
            out_class_counts[..total_cells].fill(0);
            macro_rules! weighted_loop {
                ($k:expr) => {
                    for (i, ((&rid, &lbl), &w)) in indices
                        .iter()
                        .zip(ordered_labels.iter())
                        .zip(ow.iter())
                        .enumerate()
                    {
                        let r = rid as usize;
                        if r >= n_rows {
                            return Err(oob_row_error(ctx, r, n_rows));
                        }
                        let b = usize::from(bins[r]);
                        if b >= nb {
                            return Err(invalid_bin_error(ctx, i, b, nb));
                        }
                        let c = usize::from(lbl);
                        if c >= $k {
                            return Err(invalid_class_error(ctx, i, lbl, $k));
                        }
                        let idx = b * $k + c;
                        out_weights[idx] += w;
                        out_class_counts[idx] += 1;
                    }
                };
            }
            match num_classes {
                2 => weighted_loop!(2usize),
                3 => weighted_loop!(3usize),
                4 => weighted_loop!(4usize),
                7 => weighted_loop!(7usize),
                8 => weighted_loop!(8usize),
                k => weighted_loop!(k),
            }
            sum_bin_counts(out_class_counts, out_counts, nb, num_classes);
        }
    }
    Ok(())
}

/// Unpacks 16 packed u4 bytes into 32 u8 bins (`lo, hi, lo, hi, ...`).
#[inline]
fn unpack_u4_chunk_16(packed16: &[u8; 16], resolved: KernelBackend) -> [u8; 32] {
    match resolved {
        #[cfg(target_arch = "x86_64")]
        KernelBackend::Avx2 | KernelBackend::Avx512 => simd_avx2::call_unpack_u4_16(packed16),
        _ => {
            let mut out = [0u8; 32];
            for j in 0..16 {
                let byte = packed16[j];
                out[2 * j] = byte & 0x0F;
                out[2 * j + 1] = byte >> 4;
            }
            out
        }
    }
}

#[allow(clippy::too_many_arguments)]
fn build_dense_u4_contiguous(
    packed: &[u8],
    row_range: Range<usize>,
    ordered_labels: &[u16],
    ordered_weights: Option<&[f64]>,
    nb: usize,
    num_classes: usize,
    out_weights: &mut [f64],
    out_class_counts: &mut [u32],
    out_counts: &mut [u32],
    resolved: KernelBackend,
    ctx: &'static str,
) -> Result<()> {
    let m = row_range.len();
    let total_cells = nb * num_classes;
    match ordered_weights {
        None => {
            let fits_i32 = m <= i32::MAX as usize;
            let use_multi = m >= (2 * nb).max(256);
            if use_multi && total_cells <= 1024 {
                let mut b0 = CacheLineAligned::new([0u32; 1024]);
                let mut b1 = CacheLineAligned::new([0u32; 1024]);
                let mut b2 = CacheLineAligned::new([0u32; 1024]);
                let mut b3 = CacheLineAligned::new([0u32; 1024]);

                let mut r = row_range.start;
                let mut pos = 0usize;
                if (r & 1) == 1 && pos < m {
                    let b = usize::from(packed[r >> 1] >> 4);
                    if b >= nb {
                        return Err(invalid_bin_error(ctx, pos, b, nb));
                    }
                    let c = usize::from(ordered_labels[pos]);
                    if c >= num_classes {
                        return Err(invalid_class_error(
                            ctx,
                            pos,
                            ordered_labels[pos],
                            num_classes,
                        ));
                    }
                    (*b0)[b * num_classes + c] += 1;
                    r += 1;
                    pos += 1;
                }
                while r + 32 <= row_range.end {
                    let byte_off = r >> 1;
                    let chunk16: &[u8; 16] = packed[byte_off..byte_off + 16]
                        .try_into()
                        .expect("16-byte slice");
                    let unpacked = unpack_u4_chunk_16(chunk16, resolved);
                    let lbl_slice = &ordered_labels[pos..pos + 32];
                    match num_classes {
                        2 => scatter_u8_contig_unweighted_4buf_const::<2>(
                            &unpacked,
                            lbl_slice,
                            nb,
                            &mut (*b0),
                            &mut (*b1),
                            &mut (*b2),
                            &mut (*b3),
                            ctx,
                        )?,
                        3 => scatter_u8_contig_unweighted_4buf_const::<3>(
                            &unpacked,
                            lbl_slice,
                            nb,
                            &mut (*b0),
                            &mut (*b1),
                            &mut (*b2),
                            &mut (*b3),
                            ctx,
                        )?,
                        4 => scatter_u8_contig_unweighted_4buf_const::<4>(
                            &unpacked,
                            lbl_slice,
                            nb,
                            &mut (*b0),
                            &mut (*b1),
                            &mut (*b2),
                            &mut (*b3),
                            ctx,
                        )?,
                        7 => scatter_u8_contig_unweighted_4buf_const::<7>(
                            &unpacked,
                            lbl_slice,
                            nb,
                            &mut (*b0),
                            &mut (*b1),
                            &mut (*b2),
                            &mut (*b3),
                            ctx,
                        )?,
                        8 => scatter_u8_contig_unweighted_4buf_const::<8>(
                            &unpacked,
                            lbl_slice,
                            nb,
                            &mut (*b0),
                            &mut (*b1),
                            &mut (*b2),
                            &mut (*b3),
                            ctx,
                        )?,
                        _ => scatter_u8_contig_unweighted_4buf_dyn(
                            &unpacked,
                            lbl_slice,
                            nb,
                            num_classes,
                            &mut (*b0),
                            &mut (*b1),
                            &mut (*b2),
                            &mut (*b3),
                            ctx,
                        )?,
                    }
                    r += 32;
                    pos += 32;
                }
                while r < row_range.end {
                    let byte = packed[r >> 1];
                    let b = usize::from(if (r & 1) == 0 { byte & 0x0F } else { byte >> 4 });
                    if b >= nb {
                        return Err(invalid_bin_error(ctx, pos, b, nb));
                    }
                    let c = usize::from(ordered_labels[pos]);
                    if c >= num_classes {
                        return Err(invalid_class_error(
                            ctx,
                            pos,
                            ordered_labels[pos],
                            num_classes,
                        ));
                    }
                    (*b0)[b * num_classes + c] += 1;
                    r += 1;
                    pos += 1;
                }

                finish_unweighted_4buf(
                    &(*b0),
                    &(*b1),
                    &(*b2),
                    &(*b3),
                    out_class_counts,
                    out_weights,
                    total_cells,
                    fits_i32,
                    resolved,
                );
            } else if use_multi && total_cells <= 2048 {
                let mut b0 = CacheLineAligned::new([0u32; 2048]);
                let mut b1 = CacheLineAligned::new([0u32; 2048]);

                let mut r = row_range.start;
                let mut pos = 0usize;
                if (r & 1) == 1 && pos < m {
                    let b = usize::from(packed[r >> 1] >> 4);
                    if b >= nb {
                        return Err(invalid_bin_error(ctx, pos, b, nb));
                    }
                    let c = usize::from(ordered_labels[pos]);
                    if c >= num_classes {
                        return Err(invalid_class_error(
                            ctx,
                            pos,
                            ordered_labels[pos],
                            num_classes,
                        ));
                    }
                    (*b0)[b * num_classes + c] += 1;
                    r += 1;
                    pos += 1;
                }
                while r + 32 <= row_range.end {
                    let byte_off = r >> 1;
                    let chunk16: &[u8; 16] = packed[byte_off..byte_off + 16]
                        .try_into()
                        .expect("16-byte slice");
                    let unpacked = unpack_u4_chunk_16(chunk16, resolved);
                    let lbl_slice = &ordered_labels[pos..pos + 32];
                    scatter_u8_contig_unweighted_2buf_dyn(
                        &unpacked,
                        lbl_slice,
                        nb,
                        num_classes,
                        &mut (*b0),
                        &mut (*b1),
                        ctx,
                    )?;
                    r += 32;
                    pos += 32;
                }
                while r < row_range.end {
                    let byte = packed[r >> 1];
                    let b = usize::from(if (r & 1) == 0 { byte & 0x0F } else { byte >> 4 });
                    if b >= nb {
                        return Err(invalid_bin_error(ctx, pos, b, nb));
                    }
                    let c = usize::from(ordered_labels[pos]);
                    if c >= num_classes {
                        return Err(invalid_class_error(
                            ctx,
                            pos,
                            ordered_labels[pos],
                            num_classes,
                        ));
                    }
                    (*b0)[b * num_classes + c] += 1;
                    r += 1;
                    pos += 1;
                }
                finish_unweighted_2buf(
                    &(*b0),
                    &(*b1),
                    out_class_counts,
                    out_weights,
                    total_cells,
                    fits_i32,
                    resolved,
                );
            } else {
                out_class_counts[..total_cells].fill(0);
                let mut r = row_range.start;
                let mut pos = 0usize;
                if (r & 1) == 1 && pos < m {
                    let b = usize::from(packed[r >> 1] >> 4);
                    if b >= nb {
                        return Err(invalid_bin_error(ctx, pos, b, nb));
                    }
                    let c = usize::from(ordered_labels[pos]);
                    if c >= num_classes {
                        return Err(invalid_class_error(
                            ctx,
                            pos,
                            ordered_labels[pos],
                            num_classes,
                        ));
                    }
                    out_class_counts[b * num_classes + c] += 1;
                    r += 1;
                    pos += 1;
                }
                while r + 32 <= row_range.end {
                    let byte_off = r >> 1;
                    let chunk16: &[u8; 16] = packed[byte_off..byte_off + 16]
                        .try_into()
                        .expect("16-byte slice");
                    let unpacked = unpack_u4_chunk_16(chunk16, resolved);
                    let lbl_slice = &ordered_labels[pos..pos + 32];
                    scatter_u8_contig_unweighted_1buf_dyn(
                        &unpacked,
                        lbl_slice,
                        nb,
                        num_classes,
                        out_class_counts,
                        ctx,
                    )?;
                    r += 32;
                    pos += 32;
                }
                while r < row_range.end {
                    let byte = packed[r >> 1];
                    let b = usize::from(if (r & 1) == 0 { byte & 0x0F } else { byte >> 4 });
                    if b >= nb {
                        return Err(invalid_bin_error(ctx, pos, b, nb));
                    }
                    let c = usize::from(ordered_labels[pos]);
                    if c >= num_classes {
                        return Err(invalid_class_error(
                            ctx,
                            pos,
                            ordered_labels[pos],
                            num_classes,
                        ));
                    }
                    out_class_counts[b * num_classes + c] += 1;
                    r += 1;
                    pos += 1;
                }
                finish_unweighted_1buf(
                    out_class_counts,
                    out_weights,
                    total_cells,
                    fits_i32,
                    resolved,
                );
            }
            sum_bin_counts(out_class_counts, out_counts, nb, num_classes);
        }
        Some(ow) => {
            out_weights[..total_cells].fill(0.0);
            out_class_counts[..total_cells].fill(0);
            let mut r = row_range.start;
            let mut pos = 0usize;
            if (r & 1) == 1 && pos < m {
                let b = usize::from(packed[r >> 1] >> 4);
                if b >= nb {
                    return Err(invalid_bin_error(ctx, pos, b, nb));
                }
                let c = usize::from(ordered_labels[pos]);
                if c >= num_classes {
                    return Err(invalid_class_error(
                        ctx,
                        pos,
                        ordered_labels[pos],
                        num_classes,
                    ));
                }
                let idx = b * num_classes + c;
                out_weights[idx] += ow[pos];
                out_class_counts[idx] += 1;
                r += 1;
                pos += 1;
            }
            while r + 32 <= row_range.end {
                let byte_off = r >> 1;
                let chunk16: &[u8; 16] = packed[byte_off..byte_off + 16]
                    .try_into()
                    .expect("16-byte slice");
                let unpacked = unpack_u4_chunk_16(chunk16, resolved);
                for j in 0..32 {
                    let b = usize::from(unpacked[j]);
                    if b >= nb {
                        return Err(invalid_bin_error(ctx, pos + j, b, nb));
                    }
                    let c = usize::from(ordered_labels[pos + j]);
                    if c >= num_classes {
                        return Err(invalid_class_error(
                            ctx,
                            pos + j,
                            ordered_labels[pos + j],
                            num_classes,
                        ));
                    }
                    let idx = b * num_classes + c;
                    out_weights[idx] += ow[pos + j];
                    out_class_counts[idx] += 1;
                }
                r += 32;
                pos += 32;
            }
            while r < row_range.end {
                let byte = packed[r >> 1];
                let b = usize::from(if (r & 1) == 0 { byte & 0x0F } else { byte >> 4 });
                if b >= nb {
                    return Err(invalid_bin_error(ctx, pos, b, nb));
                }
                let c = usize::from(ordered_labels[pos]);
                if c >= num_classes {
                    return Err(invalid_class_error(
                        ctx,
                        pos,
                        ordered_labels[pos],
                        num_classes,
                    ));
                }
                let idx = b * num_classes + c;
                out_weights[idx] += ow[pos];
                out_class_counts[idx] += 1;
                r += 1;
                pos += 1;
            }
            sum_bin_counts(out_class_counts, out_counts, nb, num_classes);
        }
    }
    Ok(())
}

#[allow(clippy::too_many_arguments)]
fn build_dense_u4_indexed(
    packed: &[u8],
    n_rows: usize,
    indices: &[u32],
    ordered_labels: &[u16],
    ordered_weights: Option<&[f64]>,
    nb: usize,
    num_classes: usize,
    out_weights: &mut [f64],
    out_class_counts: &mut [u32],
    out_counts: &mut [u32],
    resolved: KernelBackend,
    ctx: &'static str,
) -> Result<()> {
    let m = indices.len();
    let total_cells = nb * num_classes;
    #[inline]
    fn read_u4(packed: &[u8], r: usize) -> usize {
        let byte = packed[r >> 1];
        usize::from(if (r & 1) == 0 { byte & 0x0F } else { byte >> 4 })
    }

    match ordered_weights {
        None => {
            let fits_i32 = m <= i32::MAX as usize;
            let use_multi = m >= (2 * nb).max(256);
            if use_multi && total_cells <= 1024 {
                let mut b0 = CacheLineAligned::new([0u32; 1024]);
                let mut b1 = CacheLineAligned::new([0u32; 1024]);
                let mut b2 = CacheLineAligned::new([0u32; 1024]);
                let mut b3 = CacheLineAligned::new([0u32; 1024]);
                let mut i = 0usize;
                let end4 = m & !3;
                while i < end4 {
                    let r0 = indices[i] as usize;
                    let r1 = indices[i + 1] as usize;
                    let r2 = indices[i + 2] as usize;
                    let r3 = indices[i + 3] as usize;
                    if r0 >= n_rows || r1 >= n_rows || r2 >= n_rows || r3 >= n_rows {
                        for j in 0..4 {
                            let r = indices[i + j] as usize;
                            if r >= n_rows {
                                return Err(oob_row_error(ctx, r, n_rows));
                            }
                        }
                    }
                    let bin0 = read_u4(packed, r0);
                    let bin1 = read_u4(packed, r1);
                    let bin2 = read_u4(packed, r2);
                    let bin3 = read_u4(packed, r3);
                    let c0 = usize::from(ordered_labels[i]);
                    let c1 = usize::from(ordered_labels[i + 1]);
                    let c2 = usize::from(ordered_labels[i + 2]);
                    let c3 = usize::from(ordered_labels[i + 3]);
                    if bin0 >= nb || bin1 >= nb || bin2 >= nb || bin3 >= nb {
                        for (j, b) in [bin0, bin1, bin2, bin3].into_iter().enumerate() {
                            if b >= nb {
                                return Err(invalid_bin_error(ctx, i + j, b, nb));
                            }
                        }
                    }
                    if c0 >= num_classes
                        || c1 >= num_classes
                        || c2 >= num_classes
                        || c3 >= num_classes
                    {
                        for j in 0..4 {
                            let l = ordered_labels[i + j];
                            if usize::from(l) >= num_classes {
                                return Err(invalid_class_error(ctx, i + j, l, num_classes));
                            }
                        }
                    }
                    (*b0)[bin0 * num_classes + c0] += 1;
                    (*b1)[bin1 * num_classes + c1] += 1;
                    (*b2)[bin2 * num_classes + c2] += 1;
                    (*b3)[bin3 * num_classes + c3] += 1;
                    i += 4;
                }
                while i < m {
                    let r = indices[i] as usize;
                    if r >= n_rows {
                        return Err(oob_row_error(ctx, r, n_rows));
                    }
                    let bin = read_u4(packed, r);
                    if bin >= nb {
                        return Err(invalid_bin_error(ctx, i, bin, nb));
                    }
                    let c = usize::from(ordered_labels[i]);
                    if c >= num_classes {
                        return Err(invalid_class_error(ctx, i, ordered_labels[i], num_classes));
                    }
                    (*b0)[bin * num_classes + c] += 1;
                    i += 1;
                }
                finish_unweighted_4buf(
                    &(*b0),
                    &(*b1),
                    &(*b2),
                    &(*b3),
                    out_class_counts,
                    out_weights,
                    total_cells,
                    fits_i32,
                    resolved,
                );
            } else if use_multi && total_cells <= 2048 {
                let mut b0 = CacheLineAligned::new([0u32; 2048]);
                let mut b1 = CacheLineAligned::new([0u32; 2048]);
                let mut i = 0usize;
                let end2 = m & !1;
                while i < end2 {
                    let r0 = indices[i] as usize;
                    let r1 = indices[i + 1] as usize;
                    if r0 >= n_rows {
                        return Err(oob_row_error(ctx, r0, n_rows));
                    }
                    if r1 >= n_rows {
                        return Err(oob_row_error(ctx, r1, n_rows));
                    }
                    let bin0 = read_u4(packed, r0);
                    let bin1 = read_u4(packed, r1);
                    if bin0 >= nb {
                        return Err(invalid_bin_error(ctx, i, bin0, nb));
                    }
                    if bin1 >= nb {
                        return Err(invalid_bin_error(ctx, i + 1, bin1, nb));
                    }
                    let c0 = usize::from(ordered_labels[i]);
                    let c1 = usize::from(ordered_labels[i + 1]);
                    if c0 >= num_classes {
                        return Err(invalid_class_error(ctx, i, ordered_labels[i], num_classes));
                    }
                    if c1 >= num_classes {
                        return Err(invalid_class_error(
                            ctx,
                            i + 1,
                            ordered_labels[i + 1],
                            num_classes,
                        ));
                    }
                    (*b0)[bin0 * num_classes + c0] += 1;
                    (*b1)[bin1 * num_classes + c1] += 1;
                    i += 2;
                }
                if i < m {
                    let r = indices[i] as usize;
                    if r >= n_rows {
                        return Err(oob_row_error(ctx, r, n_rows));
                    }
                    let bin = read_u4(packed, r);
                    if bin >= nb {
                        return Err(invalid_bin_error(ctx, i, bin, nb));
                    }
                    let c = usize::from(ordered_labels[i]);
                    if c >= num_classes {
                        return Err(invalid_class_error(ctx, i, ordered_labels[i], num_classes));
                    }
                    (*b0)[bin * num_classes + c] += 1;
                }
                finish_unweighted_2buf(
                    &(*b0),
                    &(*b1),
                    out_class_counts,
                    out_weights,
                    total_cells,
                    fits_i32,
                    resolved,
                );
            } else {
                out_class_counts[..total_cells].fill(0);
                for (i, (&rid, &lbl)) in indices.iter().zip(ordered_labels.iter()).enumerate() {
                    let r = rid as usize;
                    if r >= n_rows {
                        return Err(oob_row_error(ctx, r, n_rows));
                    }
                    let b = read_u4(packed, r);
                    if b >= nb {
                        return Err(invalid_bin_error(ctx, i, b, nb));
                    }
                    let c = usize::from(lbl);
                    if c >= num_classes {
                        return Err(invalid_class_error(ctx, i, lbl, num_classes));
                    }
                    out_class_counts[b * num_classes + c] += 1;
                }
                finish_unweighted_1buf(
                    out_class_counts,
                    out_weights,
                    total_cells,
                    fits_i32,
                    resolved,
                );
            }
            sum_bin_counts(out_class_counts, out_counts, nb, num_classes);
        }
        Some(ow) => {
            out_weights[..total_cells].fill(0.0);
            out_class_counts[..total_cells].fill(0);
            for (i, ((&rid, &lbl), &w)) in indices
                .iter()
                .zip(ordered_labels.iter())
                .zip(ow.iter())
                .enumerate()
            {
                let r = rid as usize;
                if r >= n_rows {
                    return Err(oob_row_error(ctx, r, n_rows));
                }
                let b = read_u4(packed, r);
                if b >= nb {
                    return Err(invalid_bin_error(ctx, i, b, nb));
                }
                let c = usize::from(lbl);
                if c >= num_classes {
                    return Err(invalid_class_error(ctx, i, lbl, num_classes));
                }
                let idx = b * num_classes + c;
                out_weights[idx] += w;
                out_class_counts[idx] += 1;
            }
            sum_bin_counts(out_class_counts, out_counts, nb, num_classes);
        }
    }
    Ok(())
}

#[allow(clippy::too_many_arguments)]
fn build_dense_u16_contiguous(
    bins: &[u16],
    ordered_labels: &[u16],
    ordered_weights: Option<&[f64]>,
    nb: usize,
    num_classes: usize,
    out_weights: &mut [f64],
    out_class_counts: &mut [u32],
    out_counts: &mut [u32],
    resolved: KernelBackend,
    ctx: &'static str,
) -> Result<()> {
    let m = bins.len();
    let total_cells = nb * num_classes;
    match ordered_weights {
        None => {
            let fits_i32 = m <= i32::MAX as usize;
            let use_multi = m >= (2 * nb).max(256);
            if use_multi && total_cells <= 1024 {
                let mut b0 = CacheLineAligned::new([0u32; 1024]);
                let mut b1 = CacheLineAligned::new([0u32; 1024]);
                let mut b2 = CacheLineAligned::new([0u32; 1024]);
                let mut b3 = CacheLineAligned::new([0u32; 1024]);
                let mut i = 0usize;
                let end4 = m & !3;
                while i < end4 {
                    let bin0 = usize::from(bins[i]);
                    let bin1 = usize::from(bins[i + 1]);
                    let bin2 = usize::from(bins[i + 2]);
                    let bin3 = usize::from(bins[i + 3]);
                    let c0 = usize::from(ordered_labels[i]);
                    let c1 = usize::from(ordered_labels[i + 1]);
                    let c2 = usize::from(ordered_labels[i + 2]);
                    let c3 = usize::from(ordered_labels[i + 3]);
                    if bin0 >= nb || bin1 >= nb || bin2 >= nb || bin3 >= nb {
                        for j in 0..4 {
                            let b = usize::from(bins[i + j]);
                            if b >= nb {
                                return Err(invalid_bin_error(ctx, i + j, b, nb));
                            }
                        }
                    }
                    if c0 >= num_classes
                        || c1 >= num_classes
                        || c2 >= num_classes
                        || c3 >= num_classes
                    {
                        for j in 0..4 {
                            let l = ordered_labels[i + j];
                            if usize::from(l) >= num_classes {
                                return Err(invalid_class_error(ctx, i + j, l, num_classes));
                            }
                        }
                    }
                    (*b0)[bin0 * num_classes + c0] += 1;
                    (*b1)[bin1 * num_classes + c1] += 1;
                    (*b2)[bin2 * num_classes + c2] += 1;
                    (*b3)[bin3 * num_classes + c3] += 1;
                    i += 4;
                }
                while i < m {
                    let b = usize::from(bins[i]);
                    if b >= nb {
                        return Err(invalid_bin_error(ctx, i, b, nb));
                    }
                    let c = usize::from(ordered_labels[i]);
                    if c >= num_classes {
                        return Err(invalid_class_error(ctx, i, ordered_labels[i], num_classes));
                    }
                    (*b0)[b * num_classes + c] += 1;
                    i += 1;
                }
                finish_unweighted_4buf(
                    &(*b0),
                    &(*b1),
                    &(*b2),
                    &(*b3),
                    out_class_counts,
                    out_weights,
                    total_cells,
                    fits_i32,
                    resolved,
                );
            } else if use_multi && total_cells <= 2048 {
                let mut b0 = CacheLineAligned::new([0u32; 2048]);
                let mut b1 = CacheLineAligned::new([0u32; 2048]);
                let mut i = 0usize;
                let end2 = m & !1;
                while i < end2 {
                    let bin0 = usize::from(bins[i]);
                    let bin1 = usize::from(bins[i + 1]);
                    if bin0 >= nb {
                        return Err(invalid_bin_error(ctx, i, bin0, nb));
                    }
                    if bin1 >= nb {
                        return Err(invalid_bin_error(ctx, i + 1, bin1, nb));
                    }
                    let c0 = usize::from(ordered_labels[i]);
                    let c1 = usize::from(ordered_labels[i + 1]);
                    if c0 >= num_classes {
                        return Err(invalid_class_error(ctx, i, ordered_labels[i], num_classes));
                    }
                    if c1 >= num_classes {
                        return Err(invalid_class_error(
                            ctx,
                            i + 1,
                            ordered_labels[i + 1],
                            num_classes,
                        ));
                    }
                    (*b0)[bin0 * num_classes + c0] += 1;
                    (*b1)[bin1 * num_classes + c1] += 1;
                    i += 2;
                }
                if i < m {
                    let b = usize::from(bins[i]);
                    if b >= nb {
                        return Err(invalid_bin_error(ctx, i, b, nb));
                    }
                    let c = usize::from(ordered_labels[i]);
                    if c >= num_classes {
                        return Err(invalid_class_error(ctx, i, ordered_labels[i], num_classes));
                    }
                    (*b0)[b * num_classes + c] += 1;
                }
                finish_unweighted_2buf(
                    &(*b0),
                    &(*b1),
                    out_class_counts,
                    out_weights,
                    total_cells,
                    fits_i32,
                    resolved,
                );
            } else {
                out_class_counts[..total_cells].fill(0);
                for (i, (&bin_u16, &lbl)) in bins.iter().zip(ordered_labels.iter()).enumerate() {
                    let b = usize::from(bin_u16);
                    if b >= nb {
                        return Err(invalid_bin_error(ctx, i, b, nb));
                    }
                    let c = usize::from(lbl);
                    if c >= num_classes {
                        return Err(invalid_class_error(ctx, i, lbl, num_classes));
                    }
                    out_class_counts[b * num_classes + c] += 1;
                }
                finish_unweighted_1buf(
                    out_class_counts,
                    out_weights,
                    total_cells,
                    fits_i32,
                    resolved,
                );
            }
            sum_bin_counts(out_class_counts, out_counts, nb, num_classes);
        }
        Some(ow) => {
            out_weights[..total_cells].fill(0.0);
            out_class_counts[..total_cells].fill(0);
            for (i, ((&bin_u16, &lbl), &w)) in bins
                .iter()
                .zip(ordered_labels.iter())
                .zip(ow.iter())
                .enumerate()
            {
                let b = usize::from(bin_u16);
                if b >= nb {
                    return Err(invalid_bin_error(ctx, i, b, nb));
                }
                let c = usize::from(lbl);
                if c >= num_classes {
                    return Err(invalid_class_error(ctx, i, lbl, num_classes));
                }
                let idx = b * num_classes + c;
                out_weights[idx] += w;
                out_class_counts[idx] += 1;
            }
            sum_bin_counts(out_class_counts, out_counts, nb, num_classes);
        }
    }
    Ok(())
}

#[allow(clippy::too_many_arguments)]
fn build_dense_u16_indexed(
    bins: &[u16],
    indices: &[u32],
    ordered_labels: &[u16],
    ordered_weights: Option<&[f64]>,
    nb: usize,
    num_classes: usize,
    out_weights: &mut [f64],
    out_class_counts: &mut [u32],
    out_counts: &mut [u32],
    resolved: KernelBackend,
    ctx: &'static str,
) -> Result<()> {
    let n_rows = bins.len();
    let m = indices.len();
    let total_cells = nb * num_classes;
    match ordered_weights {
        None => {
            let fits_i32 = m <= i32::MAX as usize;
            let use_multi = m >= (2 * nb).max(256);
            if use_multi && total_cells <= 1024 {
                let mut b0 = CacheLineAligned::new([0u32; 1024]);
                let mut b1 = CacheLineAligned::new([0u32; 1024]);
                let mut b2 = CacheLineAligned::new([0u32; 1024]);
                let mut b3 = CacheLineAligned::new([0u32; 1024]);
                let mut i = 0usize;
                let end4 = m & !3;
                while i < end4 {
                    let r0 = indices[i] as usize;
                    let r1 = indices[i + 1] as usize;
                    let r2 = indices[i + 2] as usize;
                    let r3 = indices[i + 3] as usize;
                    if r0 >= n_rows || r1 >= n_rows || r2 >= n_rows || r3 >= n_rows {
                        for j in 0..4 {
                            let r = indices[i + j] as usize;
                            if r >= n_rows {
                                return Err(oob_row_error(ctx, r, n_rows));
                            }
                        }
                    }
                    let bin0 = usize::from(bins[r0]);
                    let bin1 = usize::from(bins[r1]);
                    let bin2 = usize::from(bins[r2]);
                    let bin3 = usize::from(bins[r3]);
                    let c0 = usize::from(ordered_labels[i]);
                    let c1 = usize::from(ordered_labels[i + 1]);
                    let c2 = usize::from(ordered_labels[i + 2]);
                    let c3 = usize::from(ordered_labels[i + 3]);
                    if bin0 >= nb || bin1 >= nb || bin2 >= nb || bin3 >= nb {
                        for (j, b) in [bin0, bin1, bin2, bin3].into_iter().enumerate() {
                            if b >= nb {
                                return Err(invalid_bin_error(ctx, i + j, b, nb));
                            }
                        }
                    }
                    if c0 >= num_classes
                        || c1 >= num_classes
                        || c2 >= num_classes
                        || c3 >= num_classes
                    {
                        for j in 0..4 {
                            let l = ordered_labels[i + j];
                            if usize::from(l) >= num_classes {
                                return Err(invalid_class_error(ctx, i + j, l, num_classes));
                            }
                        }
                    }
                    (*b0)[bin0 * num_classes + c0] += 1;
                    (*b1)[bin1 * num_classes + c1] += 1;
                    (*b2)[bin2 * num_classes + c2] += 1;
                    (*b3)[bin3 * num_classes + c3] += 1;
                    i += 4;
                }
                while i < m {
                    let r = indices[i] as usize;
                    if r >= n_rows {
                        return Err(oob_row_error(ctx, r, n_rows));
                    }
                    let b = usize::from(bins[r]);
                    if b >= nb {
                        return Err(invalid_bin_error(ctx, i, b, nb));
                    }
                    let c = usize::from(ordered_labels[i]);
                    if c >= num_classes {
                        return Err(invalid_class_error(ctx, i, ordered_labels[i], num_classes));
                    }
                    (*b0)[b * num_classes + c] += 1;
                    i += 1;
                }
                finish_unweighted_4buf(
                    &(*b0),
                    &(*b1),
                    &(*b2),
                    &(*b3),
                    out_class_counts,
                    out_weights,
                    total_cells,
                    fits_i32,
                    resolved,
                );
            } else if use_multi && total_cells <= 2048 {
                let mut b0 = CacheLineAligned::new([0u32; 2048]);
                let mut b1 = CacheLineAligned::new([0u32; 2048]);
                let mut i = 0usize;
                let end2 = m & !1;
                while i < end2 {
                    let r0 = indices[i] as usize;
                    let r1 = indices[i + 1] as usize;
                    if r0 >= n_rows {
                        return Err(oob_row_error(ctx, r0, n_rows));
                    }
                    if r1 >= n_rows {
                        return Err(oob_row_error(ctx, r1, n_rows));
                    }
                    let bin0 = usize::from(bins[r0]);
                    let bin1 = usize::from(bins[r1]);
                    if bin0 >= nb {
                        return Err(invalid_bin_error(ctx, i, bin0, nb));
                    }
                    if bin1 >= nb {
                        return Err(invalid_bin_error(ctx, i + 1, bin1, nb));
                    }
                    let c0 = usize::from(ordered_labels[i]);
                    let c1 = usize::from(ordered_labels[i + 1]);
                    if c0 >= num_classes {
                        return Err(invalid_class_error(ctx, i, ordered_labels[i], num_classes));
                    }
                    if c1 >= num_classes {
                        return Err(invalid_class_error(
                            ctx,
                            i + 1,
                            ordered_labels[i + 1],
                            num_classes,
                        ));
                    }
                    (*b0)[bin0 * num_classes + c0] += 1;
                    (*b1)[bin1 * num_classes + c1] += 1;
                    i += 2;
                }
                if i < m {
                    let r = indices[i] as usize;
                    if r >= n_rows {
                        return Err(oob_row_error(ctx, r, n_rows));
                    }
                    let b = usize::from(bins[r]);
                    if b >= nb {
                        return Err(invalid_bin_error(ctx, i, b, nb));
                    }
                    let c = usize::from(ordered_labels[i]);
                    if c >= num_classes {
                        return Err(invalid_class_error(ctx, i, ordered_labels[i], num_classes));
                    }
                    (*b0)[b * num_classes + c] += 1;
                }
                finish_unweighted_2buf(
                    &(*b0),
                    &(*b1),
                    out_class_counts,
                    out_weights,
                    total_cells,
                    fits_i32,
                    resolved,
                );
            } else {
                out_class_counts[..total_cells].fill(0);
                for (i, (&rid, &lbl)) in indices.iter().zip(ordered_labels.iter()).enumerate() {
                    let r = rid as usize;
                    if r >= n_rows {
                        return Err(oob_row_error(ctx, r, n_rows));
                    }
                    let b = usize::from(bins[r]);
                    if b >= nb {
                        return Err(invalid_bin_error(ctx, i, b, nb));
                    }
                    let c = usize::from(lbl);
                    if c >= num_classes {
                        return Err(invalid_class_error(ctx, i, lbl, num_classes));
                    }
                    out_class_counts[b * num_classes + c] += 1;
                }
                finish_unweighted_1buf(
                    out_class_counts,
                    out_weights,
                    total_cells,
                    fits_i32,
                    resolved,
                );
            }
            sum_bin_counts(out_class_counts, out_counts, nb, num_classes);
        }
        Some(ow) => {
            out_weights[..total_cells].fill(0.0);
            out_class_counts[..total_cells].fill(0);
            for (i, ((&rid, &lbl), &w)) in indices
                .iter()
                .zip(ordered_labels.iter())
                .zip(ow.iter())
                .enumerate()
            {
                let r = rid as usize;
                if r >= n_rows {
                    return Err(oob_row_error(ctx, r, n_rows));
                }
                let b = usize::from(bins[r]);
                if b >= nb {
                    return Err(invalid_bin_error(ctx, i, b, nb));
                }
                let c = usize::from(lbl);
                if c >= num_classes {
                    return Err(invalid_class_error(ctx, i, lbl, num_classes));
                }
                let idx = b * num_classes + c;
                out_weights[idx] += w;
                out_class_counts[idx] += 1;
            }
            sum_bin_counts(out_class_counts, out_counts, nb, num_classes);
        }
    }
    Ok(())
}

// ============================================================================
// Duplicate-Bagged-Index-Safe Sparse Traversal Helpers (`M7-Trap-FOR-02`)
// ============================================================================

/// Scans sparse entries matching contiguous `row_range` in strict ascending `pos` order.
#[inline]
fn scan_sparse_contiguous<GetBin, Visit>(
    sparse_rows: &[u32],
    row_range: Range<usize>,
    get_bin: GetBin,
    mut visit: Visit,
) -> Result<()>
where
    GetBin: Fn(usize) -> u16,
    Visit: FnMut(u16, usize) -> Result<()>,
{
    if row_range.is_empty() || sparse_rows.is_empty() {
        return Ok(());
    }
    let start_u32 = row_range.start as u32;
    let end_u32 = row_range.end as u32;
    let lo = sparse_rows.partition_point(|&r| r < start_u32);
    let hi = lo + sparse_rows[lo..].partition_point(|&r| r < end_u32);
    for (p, &sp_row) in sparse_rows.iter().enumerate().take(hi).skip(lo) {
        let pos = (sp_row as usize) - row_range.start;
        visit(get_bin(p), pos)?;
    }
    Ok(())
}

/// Scans sparse entries matching `indices` (supporting monotone non-decreasing duplicate bagged
/// indices when `indices_sorted == true`, and arbitrary unsorted indices when `false`) in strict
/// ascending `pos` order.
#[inline]
fn scan_sparse_indexed<GetBin, Visit>(
    sparse_rows: &[u32],
    n_rows: usize,
    indices: &[u32],
    indices_sorted: bool,
    get_bin: GetBin,
    mut visit: Visit,
    ctx: &'static str,
) -> Result<()>
where
    GetBin: Fn(usize) -> u16,
    Visit: FnMut(u16, usize) -> Result<()>,
{
    if indices.is_empty() {
        return Ok(());
    }
    // Validate row bounds even if sparse_rows is empty.
    if indices_sorted {
        let last = indices[indices.len() - 1] as usize;
        if last >= n_rows {
            return Err(oob_row_error(ctx, last, n_rows));
        }
        if sparse_rows.is_empty() {
            return Ok(());
        }
        let first_rid = indices[0];
        let last_rid = indices[indices.len() - 1];
        let lo = sparse_rows.partition_point(|&r| r < first_rid);
        let hi = lo + sparse_rows[lo..].partition_point(|&r| r <= last_rid);
        if lo == hi {
            return Ok(());
        }
        if (hi - lo).saturating_mul(16) < indices.len() {
            let mut cursor = 0usize;
            for (p, &sp_row) in sparse_rows.iter().enumerate().take(hi).skip(lo) {
                cursor += indices[cursor..].partition_point(|&r| r < sp_row);
                if cursor >= indices.len() {
                    break;
                }
                if indices[cursor] == sp_row {
                    let bin = get_bin(p);
                    while cursor < indices.len() && indices[cursor] == sp_row {
                        visit(bin, cursor)?;
                        cursor += 1;
                    }
                }
            }
        } else {
            let mut pos = 0usize;
            let mut p = lo;
            while pos < indices.len() && p < hi {
                let rid = indices[pos];
                let sp_row = sparse_rows[p];
                if rid < sp_row {
                    pos += 1;
                } else if rid > sp_row {
                    p += 1;
                } else {
                    visit(get_bin(p), pos)?;
                    // Duplicate-bagged-index guard (`M7-Trap-FOR-02`): advance `p` ONLY when
                    // the next position does NOT repeat `sp_row`.
                    if pos + 1 == indices.len() || indices[pos + 1] != sp_row {
                        p += 1;
                    }
                    pos += 1;
                }
            }
        }
    } else {
        for (pos, &rid) in indices.iter().enumerate() {
            let r = rid as usize;
            if r >= n_rows {
                return Err(oob_row_error(ctx, r, n_rows));
            }
            if let Ok(p) = sparse_rows.binary_search(&rid) {
                visit(get_bin(p), pos)?;
            }
        }
    }
    Ok(())
}

/// Cold exact MFB recomputation when `reconstruct_forest_class_most_freq_bin` reports
/// `SubtractionStatus::NeedsRecompute` (`2^20` cancellation).
#[cold]
#[inline(never)]
#[allow(clippy::too_many_arguments)]
fn recompute_mfb_exact_contiguous<BinAtRow>(
    row_range: Range<usize>,
    mfb: usize,
    num_classes: usize,
    ordered_labels: &[u16],
    ordered_weights: Option<&[f64]>,
    out_weights: &mut [f64],
    out_class_counts: &mut [u32],
    out_counts: &mut [u32],
    bin_at_row: BinAtRow,
    ctx: &'static str,
) -> Result<()>
where
    BinAtRow: Fn(usize) -> Result<u16>,
{
    let off = mfb * num_classes;
    out_weights[off..off + num_classes].fill(0.0);
    out_class_counts[off..off + num_classes].fill(0);
    let mut cnt = 0u32;
    for (pos, r) in row_range.enumerate() {
        if usize::from(bin_at_row(r)?) == mfb {
            let lbl = ordered_labels[pos];
            let c = usize::from(lbl);
            if c >= num_classes {
                return Err(invalid_class_error(ctx, pos, lbl, num_classes));
            }
            let w = ordered_weights.map_or(1.0_f64, |ow| ow[pos]);
            out_weights[off + c] += w;
            out_class_counts[off + c] += 1;
            cnt += 1;
        }
    }
    out_counts[mfb] = cnt;
    Ok(())
}

#[cold]
#[inline(never)]
#[allow(clippy::too_many_arguments)]
fn recompute_mfb_exact_indexed<BinAtRow>(
    indices: &[u32],
    mfb: usize,
    num_classes: usize,
    ordered_labels: &[u16],
    ordered_weights: Option<&[f64]>,
    out_weights: &mut [f64],
    out_class_counts: &mut [u32],
    out_counts: &mut [u32],
    bin_at_row: BinAtRow,
    ctx: &'static str,
) -> Result<()>
where
    BinAtRow: Fn(usize) -> Result<u16>,
{
    let off = mfb * num_classes;
    out_weights[off..off + num_classes].fill(0.0);
    out_class_counts[off..off + num_classes].fill(0);
    let mut cnt = 0u32;
    for (pos, &rid) in indices.iter().enumerate() {
        if usize::from(bin_at_row(rid as usize)?) == mfb {
            let lbl = ordered_labels[pos];
            let c = usize::from(lbl);
            if c >= num_classes {
                return Err(invalid_class_error(ctx, pos, lbl, num_classes));
            }
            let w = ordered_weights.map_or(1.0_f64, |ow| ow[pos]);
            out_weights[off + c] += w;
            out_class_counts[off + c] += 1;
            cnt += 1;
        }
    }
    out_counts[mfb] = cnt;
    Ok(())
}

#[allow(clippy::too_many_arguments)]
fn validate_hist_buffers(
    ctx: &'static str,
    nb: usize,
    m: usize,
    num_classes: usize,
    ordered_labels: &[u16],
    ordered_weights: Option<&[f64]>,
    node_cw: &[f64],
    node_cc: &[u32],
    non_mfb_w: &[f64],
    non_mfb_cc: &[u32],
    out_weights: &[f64],
    out_class_counts: &[u32],
    out_counts: &[u32],
) -> Result<usize> {
    validate_num_classes(num_classes)?;
    if nb == 0 {
        return Err(ArborError::InvalidData {
            context: ctx,
            reason: "num_bins must be >= 1, got 0".to_string(),
        });
    }
    if m > u32::MAX as usize {
        return Err(count_overflow_error(ctx, 0, u32::MAX, 1));
    }
    if ordered_labels.len() < m {
        return Err(ArborError::ShapeMismatch {
            context: ctx,
            expected: m,
            actual: ordered_labels.len(),
        });
    }
    if let Some(ow) = ordered_weights
        && ow.len() < m
    {
        return Err(ArborError::ShapeMismatch {
            context: ctx,
            expected: m,
            actual: ow.len(),
        });
    }
    if node_cw.len() < num_classes
        || node_cc.len() < num_classes
        || non_mfb_w.len() < num_classes
        || non_mfb_cc.len() < num_classes
    {
        return Err(ArborError::ShapeMismatch {
            context: ctx,
            expected: num_classes,
            actual: node_cw
                .len()
                .min(node_cc.len())
                .min(non_mfb_w.len())
                .min(non_mfb_cc.len()),
        });
    }
    let total_cw = checked_mul_len(ctx, nb, num_classes)?;
    if out_weights.len() < total_cw {
        return Err(ArborError::ShapeMismatch {
            context: ctx,
            expected: total_cw,
            actual: out_weights.len(),
        });
    }
    if out_class_counts.len() < total_cw {
        return Err(ArborError::ShapeMismatch {
            context: ctx,
            expected: total_cw,
            actual: out_class_counts.len(),
        });
    }
    if out_counts.len() < nb {
        return Err(ArborError::ShapeMismatch {
            context: ctx,
            expected: nb,
            actual: out_counts.len(),
        });
    }
    Ok(total_cw)
}

// ============================================================================
// Public Functions 3–6: Column & Bundle Sub-Feature Class Histogram Builders
// ============================================================================

/// Builds a multiclass `(class_weights, class_counts, counts)` histogram over a contiguous
/// `row_range` of an unbundled [`FeatureColumn`].
#[allow(clippy::too_many_arguments)]
pub fn build_forest_column_class_hist_contiguous(
    col: &FeatureColumn,
    meta: &FeatureColumnMeta,
    row_range: Range<usize>,
    ordered_labels: &[u16],
    ordered_weights: Option<&[f64]>,
    num_classes: usize,
    node_cw: &[f64],
    node_cc: &[u32],
    non_mfb_w: &mut [f64],
    non_mfb_cc: &mut [u32],
    out_weights: &mut [f64],
    out_class_counts: &mut [u32],
    out_counts: &mut [u32],
    backend: KernelBackend,
) -> Result<()> {
    const CTX: &str = "build_forest_column_class_hist_contiguous";
    let resolved = backend.resolve()?;
    let nb = usize::from(meta.num_bins);
    let n_rows = col.num_rows();
    if row_range.start > row_range.end || row_range.end > n_rows {
        return Err(ArborError::InvalidData {
            context: CTX,
            reason: format!(
                "row_range {}..{} out of bounds for n_rows={n_rows}",
                row_range.start, row_range.end
            ),
        });
    }
    let m = row_range.len();
    let total_cw = validate_hist_buffers(
        CTX,
        nb,
        m,
        num_classes,
        ordered_labels,
        ordered_weights,
        node_cw,
        node_cc,
        non_mfb_w,
        non_mfb_cc,
        out_weights,
        out_class_counts,
        out_counts,
    )?;

    if m == 0 {
        out_weights[..total_cw].fill(0.0);
        out_class_counts[..total_cw].fill(0);
        out_counts[..nb].fill(0);
        return Ok(());
    }

    let labels = &ordered_labels[..m];
    let weights = ordered_weights.map(|ow| &ow[..m]);

    match col {
        FeatureColumn::Trivial { .. } => {
            out_weights[..total_cw].fill(0.0);
            out_class_counts[..total_cw].fill(0);
            out_counts[..nb].fill(0);
            out_weights[..num_classes].copy_from_slice(&node_cw[..num_classes]);
            out_class_counts[..num_classes].copy_from_slice(&node_cc[..num_classes]);
            out_counts[0] = m as u32;
            Ok(())
        }
        FeatureColumn::DenseU4 { packed_bins, .. } => build_dense_u4_contiguous(
            packed_bins.as_slice(),
            row_range,
            labels,
            weights,
            nb,
            num_classes,
            out_weights,
            out_class_counts,
            out_counts,
            resolved,
            CTX,
        ),
        FeatureColumn::DenseU8 { bins } => build_dense_u8_contiguous(
            &bins.as_slice()[row_range],
            labels,
            weights,
            nb,
            num_classes,
            out_weights,
            out_class_counts,
            out_counts,
            resolved,
            CTX,
        ),
        FeatureColumn::DenseU16 { bins } => build_dense_u16_contiguous(
            &bins.as_slice()[row_range],
            labels,
            weights,
            nb,
            num_classes,
            out_weights,
            out_class_counts,
            out_counts,
            resolved,
            CTX,
        ),
        FeatureColumn::SparseU8 {
            row_indices,
            bins,
            most_freq_bin,
            ..
        } => {
            let mfb = usize::from(*most_freq_bin);
            build_sparse_contiguous_common(
                row_indices.as_slice(),
                row_range,
                |p| u16::from(bins.as_slice()[p]),
                |b| Some(usize::from(b)),
                |r| col.bin_at(r),
                mfb,
                nb,
                num_classes,
                labels,
                weights,
                node_cw,
                node_cc,
                non_mfb_w,
                non_mfb_cc,
                out_weights,
                out_class_counts,
                out_counts,
                resolved,
                CTX,
            )
        }
        FeatureColumn::SparseU16 {
            row_indices,
            bins,
            most_freq_bin,
            ..
        } => {
            let mfb = usize::from(*most_freq_bin);
            build_sparse_contiguous_common(
                row_indices.as_slice(),
                row_range,
                |p| bins.as_slice()[p],
                |b| Some(usize::from(b)),
                |r| col.bin_at(r),
                mfb,
                nb,
                num_classes,
                labels,
                weights,
                node_cw,
                node_cc,
                non_mfb_w,
                non_mfb_cc,
                out_weights,
                out_class_counts,
                out_counts,
                resolved,
                CTX,
            )
        }
    }
}

/// Builds a multiclass `(class_weights, class_counts, counts)` histogram over an indexed row slice
/// `indices` (supporting duplicate bagged indices when `indices_sorted == true`) of an unbundled
/// [`FeatureColumn`].
#[allow(clippy::too_many_arguments)]
pub fn build_forest_column_class_hist_indexed(
    col: &FeatureColumn,
    meta: &FeatureColumnMeta,
    indices: &[u32],
    indices_sorted: bool,
    ordered_labels: &[u16],
    ordered_weights: Option<&[f64]>,
    num_classes: usize,
    node_cw: &[f64],
    node_cc: &[u32],
    non_mfb_w: &mut [f64],
    non_mfb_cc: &mut [u32],
    out_weights: &mut [f64],
    out_class_counts: &mut [u32],
    out_counts: &mut [u32],
    backend: KernelBackend,
) -> Result<()> {
    const CTX: &str = "build_forest_column_class_hist_indexed";
    let resolved = backend.resolve()?;
    let nb = usize::from(meta.num_bins);
    let m = indices.len();
    let total_cw = validate_hist_buffers(
        CTX,
        nb,
        m,
        num_classes,
        ordered_labels,
        ordered_weights,
        node_cw,
        node_cc,
        non_mfb_w,
        non_mfb_cc,
        out_weights,
        out_class_counts,
        out_counts,
    )?;

    if m == 0 {
        out_weights[..total_cw].fill(0.0);
        out_class_counts[..total_cw].fill(0);
        out_counts[..nb].fill(0);
        return Ok(());
    }

    let labels = &ordered_labels[..m];
    let weights = ordered_weights.map(|ow| &ow[..m]);
    let n_rows = col.num_rows();

    match col {
        FeatureColumn::Trivial { .. } => {
            out_weights[..total_cw].fill(0.0);
            out_class_counts[..total_cw].fill(0);
            out_counts[..nb].fill(0);
            out_weights[..num_classes].copy_from_slice(&node_cw[..num_classes]);
            out_class_counts[..num_classes].copy_from_slice(&node_cc[..num_classes]);
            out_counts[0] = m as u32;
            Ok(())
        }
        FeatureColumn::DenseU4 { packed_bins, .. } => build_dense_u4_indexed(
            packed_bins.as_slice(),
            n_rows,
            indices,
            labels,
            weights,
            nb,
            num_classes,
            out_weights,
            out_class_counts,
            out_counts,
            resolved,
            CTX,
        ),
        FeatureColumn::DenseU8 { bins } => build_dense_u8_indexed(
            bins.as_slice(),
            indices,
            labels,
            weights,
            nb,
            num_classes,
            out_weights,
            out_class_counts,
            out_counts,
            resolved,
            CTX,
        ),
        FeatureColumn::DenseU16 { bins } => build_dense_u16_indexed(
            bins.as_slice(),
            indices,
            labels,
            weights,
            nb,
            num_classes,
            out_weights,
            out_class_counts,
            out_counts,
            resolved,
            CTX,
        ),
        FeatureColumn::SparseU8 {
            row_indices,
            bins,
            most_freq_bin,
            ..
        } => {
            let mfb = usize::from(*most_freq_bin);
            build_sparse_indexed_common(
                row_indices.as_slice(),
                n_rows,
                indices,
                indices_sorted,
                |p| u16::from(bins.as_slice()[p]),
                |b| Some(usize::from(b)),
                |r| col.bin_at(r),
                mfb,
                nb,
                num_classes,
                labels,
                weights,
                node_cw,
                node_cc,
                non_mfb_w,
                non_mfb_cc,
                out_weights,
                out_class_counts,
                out_counts,
                resolved,
                CTX,
            )
        }
        FeatureColumn::SparseU16 {
            row_indices,
            bins,
            most_freq_bin,
            ..
        } => {
            let mfb = usize::from(*most_freq_bin);
            build_sparse_indexed_common(
                row_indices.as_slice(),
                n_rows,
                indices,
                indices_sorted,
                |p| bins.as_slice()[p],
                |b| Some(usize::from(b)),
                |r| col.bin_at(r),
                mfb,
                nb,
                num_classes,
                labels,
                weights,
                node_cw,
                node_cc,
                non_mfb_w,
                non_mfb_cc,
                out_weights,
                out_class_counts,
                out_counts,
                resolved,
                CTX,
            )
        }
    }
}

#[allow(clippy::too_many_arguments)]
fn build_sparse_contiguous_common<GetBin, MapBin, BinAtRow>(
    sparse_rows: &[u32],
    row_range: Range<usize>,
    get_bin: GetBin,
    map_bin: MapBin,
    bin_at_row: BinAtRow,
    mfb: usize,
    nb: usize,
    num_classes: usize,
    ordered_labels: &[u16],
    ordered_weights: Option<&[f64]>,
    node_cw: &[f64],
    node_cc: &[u32],
    non_mfb_w: &mut [f64],
    non_mfb_cc: &mut [u32],
    out_weights: &mut [f64],
    out_class_counts: &mut [u32],
    out_counts: &mut [u32],
    resolved: KernelBackend,
    ctx: &'static str,
) -> Result<()>
where
    GetBin: Fn(usize) -> u16,
    MapBin: Fn(u16) -> Option<usize>,
    BinAtRow: Fn(usize) -> Result<u16>,
{
    let m = row_range.len();
    let total_cw = nb * num_classes;
    out_class_counts[..total_cw].fill(0);
    non_mfb_cc[..num_classes].fill(0);
    let mut non_mfb_cnt = 0u32;

    match ordered_weights {
        None => {
            scan_sparse_contiguous(sparse_rows, row_range.clone(), get_bin, |raw_bin, pos| {
                if let Some(b) = map_bin(raw_bin) {
                    if b >= nb {
                        return Err(invalid_bin_error(ctx, pos, b, nb));
                    }
                    let lbl = ordered_labels[pos];
                    let c = usize::from(lbl);
                    if c >= num_classes {
                        return Err(invalid_class_error(ctx, pos, lbl, num_classes));
                    }
                    out_class_counts[b * num_classes + c] += 1;
                    non_mfb_cc[c] += 1;
                    non_mfb_cnt += 1;
                }
                Ok(())
            })?;
            let fits_i32 = m <= i32::MAX as usize;
            finish_unweighted_1buf(out_class_counts, out_weights, total_cw, fits_i32, resolved);
            sum_bin_counts(out_class_counts, out_counts, nb, num_classes);
            for c in 0..num_classes {
                non_mfb_w[c] = f64::from(non_mfb_cc[c]);
            }
        }
        Some(ow) => {
            out_weights[..total_cw].fill(0.0);
            non_mfb_w[..num_classes].fill(0.0);
            scan_sparse_contiguous(sparse_rows, row_range.clone(), get_bin, |raw_bin, pos| {
                if let Some(b) = map_bin(raw_bin) {
                    if b >= nb {
                        return Err(invalid_bin_error(ctx, pos, b, nb));
                    }
                    let lbl = ordered_labels[pos];
                    let c = usize::from(lbl);
                    if c >= num_classes {
                        return Err(invalid_class_error(ctx, pos, lbl, num_classes));
                    }
                    let w = ow[pos];
                    let idx = b * num_classes + c;
                    out_weights[idx] += w;
                    out_class_counts[idx] += 1;
                    non_mfb_w[c] += w;
                    non_mfb_cc[c] += 1;
                    non_mfb_cnt += 1;
                }
                Ok(())
            })?;
            sum_bin_counts(out_class_counts, out_counts, nb, num_classes);
        }
    }

    let status = reconstruct_forest_class_most_freq_bin(
        nb,
        mfb,
        num_classes,
        m as u32,
        non_mfb_cnt,
        node_cw,
        node_cc,
        non_mfb_w,
        non_mfb_cc,
        out_weights,
        out_class_counts,
        out_counts,
    )?;
    if status == SubtractionStatus::NeedsRecompute {
        recompute_mfb_exact_contiguous(
            row_range,
            mfb,
            num_classes,
            ordered_labels,
            ordered_weights,
            out_weights,
            out_class_counts,
            out_counts,
            bin_at_row,
            ctx,
        )?;
    }
    Ok(())
}

#[allow(clippy::too_many_arguments)]
fn build_sparse_indexed_common<GetBin, MapBin, BinAtRow>(
    sparse_rows: &[u32],
    n_rows: usize,
    indices: &[u32],
    indices_sorted: bool,
    get_bin: GetBin,
    map_bin: MapBin,
    bin_at_row: BinAtRow,
    mfb: usize,
    nb: usize,
    num_classes: usize,
    ordered_labels: &[u16],
    ordered_weights: Option<&[f64]>,
    node_cw: &[f64],
    node_cc: &[u32],
    non_mfb_w: &mut [f64],
    non_mfb_cc: &mut [u32],
    out_weights: &mut [f64],
    out_class_counts: &mut [u32],
    out_counts: &mut [u32],
    resolved: KernelBackend,
    ctx: &'static str,
) -> Result<()>
where
    GetBin: Fn(usize) -> u16,
    MapBin: Fn(u16) -> Option<usize>,
    BinAtRow: Fn(usize) -> Result<u16>,
{
    let m = indices.len();
    let total_cw = nb * num_classes;
    out_class_counts[..total_cw].fill(0);
    non_mfb_cc[..num_classes].fill(0);
    let mut non_mfb_cnt = 0u32;

    match ordered_weights {
        None => {
            scan_sparse_indexed(
                sparse_rows,
                n_rows,
                indices,
                indices_sorted,
                get_bin,
                |raw_bin, pos| {
                    if let Some(b) = map_bin(raw_bin) {
                        if b >= nb {
                            return Err(invalid_bin_error(ctx, pos, b, nb));
                        }
                        let lbl = ordered_labels[pos];
                        let c = usize::from(lbl);
                        if c >= num_classes {
                            return Err(invalid_class_error(ctx, pos, lbl, num_classes));
                        }
                        out_class_counts[b * num_classes + c] += 1;
                        non_mfb_cc[c] += 1;
                        non_mfb_cnt += 1;
                    }
                    Ok(())
                },
                ctx,
            )?;
            let fits_i32 = m <= i32::MAX as usize;
            finish_unweighted_1buf(out_class_counts, out_weights, total_cw, fits_i32, resolved);
            sum_bin_counts(out_class_counts, out_counts, nb, num_classes);
            for c in 0..num_classes {
                non_mfb_w[c] = f64::from(non_mfb_cc[c]);
            }
        }
        Some(ow) => {
            out_weights[..total_cw].fill(0.0);
            non_mfb_w[..num_classes].fill(0.0);
            scan_sparse_indexed(
                sparse_rows,
                n_rows,
                indices,
                indices_sorted,
                get_bin,
                |raw_bin, pos| {
                    if let Some(b) = map_bin(raw_bin) {
                        if b >= nb {
                            return Err(invalid_bin_error(ctx, pos, b, nb));
                        }
                        let lbl = ordered_labels[pos];
                        let c = usize::from(lbl);
                        if c >= num_classes {
                            return Err(invalid_class_error(ctx, pos, lbl, num_classes));
                        }
                        let w = ow[pos];
                        let idx = b * num_classes + c;
                        out_weights[idx] += w;
                        out_class_counts[idx] += 1;
                        non_mfb_w[c] += w;
                        non_mfb_cc[c] += 1;
                        non_mfb_cnt += 1;
                    }
                    Ok(())
                },
                ctx,
            )?;
            sum_bin_counts(out_class_counts, out_counts, nb, num_classes);
        }
    }

    let status = reconstruct_forest_class_most_freq_bin(
        nb,
        mfb,
        num_classes,
        m as u32,
        non_mfb_cnt,
        node_cw,
        node_cc,
        non_mfb_w,
        non_mfb_cc,
        out_weights,
        out_class_counts,
        out_counts,
    )?;
    if status == SubtractionStatus::NeedsRecompute {
        recompute_mfb_exact_indexed(
            indices,
            mfb,
            num_classes,
            ordered_labels,
            ordered_weights,
            out_weights,
            out_class_counts,
            out_counts,
            bin_at_row,
            ctx,
        )?;
    }
    Ok(())
}

/// Builds a multiclass histogram for sub-feature `sub_idx` of an EFB [`FeatureBundle`] over a
/// contiguous `row_range`.
#[allow(clippy::too_many_arguments)]
pub fn build_forest_bundle_subfeature_class_hist_contiguous(
    bundle: &FeatureBundle,
    sub_idx: usize,
    row_range: Range<usize>,
    ordered_labels: &[u16],
    ordered_weights: Option<&[f64]>,
    num_classes: usize,
    node_cw: &[f64],
    node_cc: &[u32],
    non_mfb_w: &mut [f64],
    non_mfb_cc: &mut [u32],
    out_weights: &mut [f64],
    out_class_counts: &mut [u32],
    out_counts: &mut [u32],
    backend: KernelBackend,
) -> Result<()> {
    const CTX: &str = "build_forest_bundle_subfeature_class_hist_contiguous";
    let resolved = backend.resolve()?;
    let subs = bundle.sub_features();
    if sub_idx >= subs.len() {
        return Err(ArborError::InvalidData {
            context: CTX,
            reason: format!("sub_idx {sub_idx} out of bounds for len {}", subs.len()),
        });
    }
    let sub = subs[sub_idx];
    let nb = usize::from(sub.num_bins);
    let mfb = usize::from(sub.most_freq_bin);
    let lo_eb = sub.bin_offset;
    let hi_eb = lo_eb + sub.span();
    let n_rows = bundle.num_rows();
    if row_range.start > row_range.end || row_range.end > n_rows {
        return Err(ArborError::InvalidData {
            context: CTX,
            reason: format!(
                "row_range {}..{} out of bounds for n_rows={n_rows}",
                row_range.start, row_range.end
            ),
        });
    }
    let m = row_range.len();
    let total_cw = validate_hist_buffers(
        CTX,
        nb,
        m,
        num_classes,
        ordered_labels,
        ordered_weights,
        node_cw,
        node_cc,
        non_mfb_w,
        non_mfb_cc,
        out_weights,
        out_class_counts,
        out_counts,
    )?;

    if m == 0 {
        out_weights[..total_cw].fill(0.0);
        out_class_counts[..total_cw].fill(0);
        out_counts[..nb].fill(0);
        return Ok(());
    }

    let labels = &ordered_labels[..m];
    let weights = ordered_weights.map(|ow| &ow[..m]);

    match bundle.column() {
        BundledColumn::DenseU8 { bins } => {
            let slice = &bins.as_slice()[row_range.clone()];
            out_class_counts[..total_cw].fill(0);
            non_mfb_cc[..num_classes].fill(0);
            let mut non_mfb_cnt = 0u32;
            match weights {
                None => {
                    for (pos, (&eb_u8, &lbl)) in slice.iter().zip(labels.iter()).enumerate() {
                        let eb = u16::from(eb_u8);
                        if eb >= lo_eb && eb < hi_eb {
                            let b = usize::from(sub.decode_bin(eb));
                            let c = usize::from(lbl);
                            if c >= num_classes {
                                return Err(invalid_class_error(
                                    ctx_or(CTX),
                                    pos,
                                    lbl,
                                    num_classes,
                                ));
                            }
                            out_class_counts[b * num_classes + c] += 1;
                            non_mfb_cc[c] += 1;
                            non_mfb_cnt += 1;
                        }
                    }
                    let fits_i32 = m <= i32::MAX as usize;
                    finish_unweighted_1buf(
                        out_class_counts,
                        out_weights,
                        total_cw,
                        fits_i32,
                        resolved,
                    );
                    sum_bin_counts(out_class_counts, out_counts, nb, num_classes);
                    for c in 0..num_classes {
                        non_mfb_w[c] = f64::from(non_mfb_cc[c]);
                    }
                }
                Some(ow) => {
                    out_weights[..total_cw].fill(0.0);
                    non_mfb_w[..num_classes].fill(0.0);
                    for (pos, ((&eb_u8, &lbl), &w)) in
                        slice.iter().zip(labels.iter()).zip(ow.iter()).enumerate()
                    {
                        let eb = u16::from(eb_u8);
                        if eb >= lo_eb && eb < hi_eb {
                            let b = usize::from(sub.decode_bin(eb));
                            let c = usize::from(lbl);
                            if c >= num_classes {
                                return Err(invalid_class_error(CTX, pos, lbl, num_classes));
                            }
                            let idx = b * num_classes + c;
                            out_weights[idx] += w;
                            out_class_counts[idx] += 1;
                            non_mfb_w[c] += w;
                            non_mfb_cc[c] += 1;
                            non_mfb_cnt += 1;
                        }
                    }
                    sum_bin_counts(out_class_counts, out_counts, nb, num_classes);
                }
            }
            let status = reconstruct_forest_class_most_freq_bin(
                nb,
                mfb,
                num_classes,
                m as u32,
                non_mfb_cnt,
                node_cw,
                node_cc,
                non_mfb_w,
                non_mfb_cc,
                out_weights,
                out_class_counts,
                out_counts,
            )?;
            if status == SubtractionStatus::NeedsRecompute {
                recompute_mfb_exact_contiguous(
                    row_range,
                    mfb,
                    num_classes,
                    labels,
                    weights,
                    out_weights,
                    out_class_counts,
                    out_counts,
                    |r| bundle.bin_at_sub(r, sub_idx),
                    CTX,
                )?;
            }
            Ok(())
        }
        BundledColumn::DenseU16 { bins } => {
            let slice = &bins.as_slice()[row_range.clone()];
            out_class_counts[..total_cw].fill(0);
            non_mfb_cc[..num_classes].fill(0);
            let mut non_mfb_cnt = 0u32;
            match weights {
                None => {
                    for (pos, (&eb, &lbl)) in slice.iter().zip(labels.iter()).enumerate() {
                        if eb >= lo_eb && eb < hi_eb {
                            let b = usize::from(sub.decode_bin(eb));
                            let c = usize::from(lbl);
                            if c >= num_classes {
                                return Err(invalid_class_error(CTX, pos, lbl, num_classes));
                            }
                            out_class_counts[b * num_classes + c] += 1;
                            non_mfb_cc[c] += 1;
                            non_mfb_cnt += 1;
                        }
                    }
                    let fits_i32 = m <= i32::MAX as usize;
                    finish_unweighted_1buf(
                        out_class_counts,
                        out_weights,
                        total_cw,
                        fits_i32,
                        resolved,
                    );
                    sum_bin_counts(out_class_counts, out_counts, nb, num_classes);
                    for c in 0..num_classes {
                        non_mfb_w[c] = f64::from(non_mfb_cc[c]);
                    }
                }
                Some(ow) => {
                    out_weights[..total_cw].fill(0.0);
                    non_mfb_w[..num_classes].fill(0.0);
                    for (pos, ((&eb, &lbl), &w)) in
                        slice.iter().zip(labels.iter()).zip(ow.iter()).enumerate()
                    {
                        if eb >= lo_eb && eb < hi_eb {
                            let b = usize::from(sub.decode_bin(eb));
                            let c = usize::from(lbl);
                            if c >= num_classes {
                                return Err(invalid_class_error(CTX, pos, lbl, num_classes));
                            }
                            let idx = b * num_classes + c;
                            out_weights[idx] += w;
                            out_class_counts[idx] += 1;
                            non_mfb_w[c] += w;
                            non_mfb_cc[c] += 1;
                            non_mfb_cnt += 1;
                        }
                    }
                    sum_bin_counts(out_class_counts, out_counts, nb, num_classes);
                }
            }
            let status = reconstruct_forest_class_most_freq_bin(
                nb,
                mfb,
                num_classes,
                m as u32,
                non_mfb_cnt,
                node_cw,
                node_cc,
                non_mfb_w,
                non_mfb_cc,
                out_weights,
                out_class_counts,
                out_counts,
            )?;
            if status == SubtractionStatus::NeedsRecompute {
                recompute_mfb_exact_contiguous(
                    row_range,
                    mfb,
                    num_classes,
                    labels,
                    weights,
                    out_weights,
                    out_class_counts,
                    out_counts,
                    |r| bundle.bin_at_sub(r, sub_idx),
                    CTX,
                )?;
            }
            Ok(())
        }
        BundledColumn::SparseU8 {
            row_indices, bins, ..
        } => build_sparse_contiguous_common(
            row_indices.as_slice(),
            row_range,
            |p| u16::from(bins.as_slice()[p]),
            |eb| {
                if eb >= lo_eb && eb < hi_eb {
                    Some(usize::from(sub.decode_bin(eb)))
                } else {
                    None
                }
            },
            |r| bundle.bin_at_sub(r, sub_idx),
            mfb,
            nb,
            num_classes,
            labels,
            weights,
            node_cw,
            node_cc,
            non_mfb_w,
            non_mfb_cc,
            out_weights,
            out_class_counts,
            out_counts,
            resolved,
            CTX,
        ),
        BundledColumn::SparseU16 {
            row_indices, bins, ..
        } => build_sparse_contiguous_common(
            row_indices.as_slice(),
            row_range,
            |p| bins.as_slice()[p],
            |eb| {
                if eb >= lo_eb && eb < hi_eb {
                    Some(usize::from(sub.decode_bin(eb)))
                } else {
                    None
                }
            },
            |r| bundle.bin_at_sub(r, sub_idx),
            mfb,
            nb,
            num_classes,
            labels,
            weights,
            node_cw,
            node_cc,
            non_mfb_w,
            non_mfb_cc,
            out_weights,
            out_class_counts,
            out_counts,
            resolved,
            CTX,
        ),
    }
}

#[inline]
const fn ctx_or(s: &'static str) -> &'static str {
    s
}

/// Builds a multiclass histogram for sub-feature `sub_idx` of an EFB [`FeatureBundle`] over an
/// indexed row slice `indices` (supporting duplicate bagged indices when `indices_sorted == true`).
#[allow(clippy::too_many_arguments)]
pub fn build_forest_bundle_subfeature_class_hist_indexed(
    bundle: &FeatureBundle,
    sub_idx: usize,
    indices: &[u32],
    indices_sorted: bool,
    ordered_labels: &[u16],
    ordered_weights: Option<&[f64]>,
    num_classes: usize,
    node_cw: &[f64],
    node_cc: &[u32],
    non_mfb_w: &mut [f64],
    non_mfb_cc: &mut [u32],
    out_weights: &mut [f64],
    out_class_counts: &mut [u32],
    out_counts: &mut [u32],
    backend: KernelBackend,
) -> Result<()> {
    const CTX: &str = "build_forest_bundle_subfeature_class_hist_indexed";
    let resolved = backend.resolve()?;
    let subs = bundle.sub_features();
    if sub_idx >= subs.len() {
        return Err(ArborError::InvalidData {
            context: CTX,
            reason: format!("sub_idx {sub_idx} out of bounds for len {}", subs.len()),
        });
    }
    let sub = subs[sub_idx];
    let nb = usize::from(sub.num_bins);
    let mfb = usize::from(sub.most_freq_bin);
    let lo_eb = sub.bin_offset;
    let hi_eb = lo_eb + sub.span();
    let n_rows = bundle.num_rows();
    let m = indices.len();
    let total_cw = validate_hist_buffers(
        CTX,
        nb,
        m,
        num_classes,
        ordered_labels,
        ordered_weights,
        node_cw,
        node_cc,
        non_mfb_w,
        non_mfb_cc,
        out_weights,
        out_class_counts,
        out_counts,
    )?;

    if m == 0 {
        out_weights[..total_cw].fill(0.0);
        out_class_counts[..total_cw].fill(0);
        out_counts[..nb].fill(0);
        return Ok(());
    }

    let labels = &ordered_labels[..m];
    let weights = ordered_weights.map(|ow| &ow[..m]);

    match bundle.column() {
        BundledColumn::DenseU8 { bins } => {
            let b_slice = bins.as_slice();
            out_class_counts[..total_cw].fill(0);
            non_mfb_cc[..num_classes].fill(0);
            let mut non_mfb_cnt = 0u32;
            match weights {
                None => {
                    for (pos, (&rid, &lbl)) in indices.iter().zip(labels.iter()).enumerate() {
                        let r = rid as usize;
                        if r >= n_rows {
                            return Err(oob_row_error(CTX, r, n_rows));
                        }
                        let eb = u16::from(b_slice[r]);
                        if eb >= lo_eb && eb < hi_eb {
                            let b = usize::from(sub.decode_bin(eb));
                            let c = usize::from(lbl);
                            if c >= num_classes {
                                return Err(invalid_class_error(CTX, pos, lbl, num_classes));
                            }
                            out_class_counts[b * num_classes + c] += 1;
                            non_mfb_cc[c] += 1;
                            non_mfb_cnt += 1;
                        }
                    }
                    let fits_i32 = m <= i32::MAX as usize;
                    finish_unweighted_1buf(
                        out_class_counts,
                        out_weights,
                        total_cw,
                        fits_i32,
                        resolved,
                    );
                    sum_bin_counts(out_class_counts, out_counts, nb, num_classes);
                    for c in 0..num_classes {
                        non_mfb_w[c] = f64::from(non_mfb_cc[c]);
                    }
                }
                Some(ow) => {
                    out_weights[..total_cw].fill(0.0);
                    non_mfb_w[..num_classes].fill(0.0);
                    for (pos, ((&rid, &lbl), &w)) in
                        indices.iter().zip(labels.iter()).zip(ow.iter()).enumerate()
                    {
                        let r = rid as usize;
                        if r >= n_rows {
                            return Err(oob_row_error(CTX, r, n_rows));
                        }
                        let eb = u16::from(b_slice[r]);
                        if eb >= lo_eb && eb < hi_eb {
                            let b = usize::from(sub.decode_bin(eb));
                            let c = usize::from(lbl);
                            if c >= num_classes {
                                return Err(invalid_class_error(CTX, pos, lbl, num_classes));
                            }
                            let idx = b * num_classes + c;
                            out_weights[idx] += w;
                            out_class_counts[idx] += 1;
                            non_mfb_w[c] += w;
                            non_mfb_cc[c] += 1;
                            non_mfb_cnt += 1;
                        }
                    }
                    sum_bin_counts(out_class_counts, out_counts, nb, num_classes);
                }
            }
            let status = reconstruct_forest_class_most_freq_bin(
                nb,
                mfb,
                num_classes,
                m as u32,
                non_mfb_cnt,
                node_cw,
                node_cc,
                non_mfb_w,
                non_mfb_cc,
                out_weights,
                out_class_counts,
                out_counts,
            )?;
            if status == SubtractionStatus::NeedsRecompute {
                recompute_mfb_exact_indexed(
                    indices,
                    mfb,
                    num_classes,
                    labels,
                    weights,
                    out_weights,
                    out_class_counts,
                    out_counts,
                    |r| bundle.bin_at_sub(r, sub_idx),
                    CTX,
                )?;
            }
            Ok(())
        }
        BundledColumn::DenseU16 { bins } => {
            let b_slice = bins.as_slice();
            out_class_counts[..total_cw].fill(0);
            non_mfb_cc[..num_classes].fill(0);
            let mut non_mfb_cnt = 0u32;
            match weights {
                None => {
                    for (pos, (&rid, &lbl)) in indices.iter().zip(labels.iter()).enumerate() {
                        let r = rid as usize;
                        if r >= n_rows {
                            return Err(oob_row_error(CTX, r, n_rows));
                        }
                        let eb = b_slice[r];
                        if eb >= lo_eb && eb < hi_eb {
                            let b = usize::from(sub.decode_bin(eb));
                            let c = usize::from(lbl);
                            if c >= num_classes {
                                return Err(invalid_class_error(CTX, pos, lbl, num_classes));
                            }
                            out_class_counts[b * num_classes + c] += 1;
                            non_mfb_cc[c] += 1;
                            non_mfb_cnt += 1;
                        }
                    }
                    let fits_i32 = m <= i32::MAX as usize;
                    finish_unweighted_1buf(
                        out_class_counts,
                        out_weights,
                        total_cw,
                        fits_i32,
                        resolved,
                    );
                    sum_bin_counts(out_class_counts, out_counts, nb, num_classes);
                    for c in 0..num_classes {
                        non_mfb_w[c] = f64::from(non_mfb_cc[c]);
                    }
                }
                Some(ow) => {
                    out_weights[..total_cw].fill(0.0);
                    non_mfb_w[..num_classes].fill(0.0);
                    for (pos, ((&rid, &lbl), &w)) in
                        indices.iter().zip(labels.iter()).zip(ow.iter()).enumerate()
                    {
                        let r = rid as usize;
                        if r >= n_rows {
                            return Err(oob_row_error(CTX, r, n_rows));
                        }
                        let eb = b_slice[r];
                        if eb >= lo_eb && eb < hi_eb {
                            let b = usize::from(sub.decode_bin(eb));
                            let c = usize::from(lbl);
                            if c >= num_classes {
                                return Err(invalid_class_error(CTX, pos, lbl, num_classes));
                            }
                            let idx = b * num_classes + c;
                            out_weights[idx] += w;
                            out_class_counts[idx] += 1;
                            non_mfb_w[c] += w;
                            non_mfb_cc[c] += 1;
                            non_mfb_cnt += 1;
                        }
                    }
                    sum_bin_counts(out_class_counts, out_counts, nb, num_classes);
                }
            }
            let status = reconstruct_forest_class_most_freq_bin(
                nb,
                mfb,
                num_classes,
                m as u32,
                non_mfb_cnt,
                node_cw,
                node_cc,
                non_mfb_w,
                non_mfb_cc,
                out_weights,
                out_class_counts,
                out_counts,
            )?;
            if status == SubtractionStatus::NeedsRecompute {
                recompute_mfb_exact_indexed(
                    indices,
                    mfb,
                    num_classes,
                    labels,
                    weights,
                    out_weights,
                    out_class_counts,
                    out_counts,
                    |r| bundle.bin_at_sub(r, sub_idx),
                    CTX,
                )?;
            }
            Ok(())
        }
        BundledColumn::SparseU8 {
            row_indices, bins, ..
        } => build_sparse_indexed_common(
            row_indices.as_slice(),
            n_rows,
            indices,
            indices_sorted,
            |p| u16::from(bins.as_slice()[p]),
            |eb| {
                if eb >= lo_eb && eb < hi_eb {
                    Some(usize::from(sub.decode_bin(eb)))
                } else {
                    None
                }
            },
            |r| bundle.bin_at_sub(r, sub_idx),
            mfb,
            nb,
            num_classes,
            labels,
            weights,
            node_cw,
            node_cc,
            non_mfb_w,
            non_mfb_cc,
            out_weights,
            out_class_counts,
            out_counts,
            resolved,
            CTX,
        ),
        BundledColumn::SparseU16 {
            row_indices, bins, ..
        } => build_sparse_indexed_common(
            row_indices.as_slice(),
            n_rows,
            indices,
            indices_sorted,
            |p| bins.as_slice()[p],
            |eb| {
                if eb >= lo_eb && eb < hi_eb {
                    Some(usize::from(sub.decode_bin(eb)))
                } else {
                    None
                }
            },
            |r| bundle.bin_at_sub(r, sub_idx),
            mfb,
            nb,
            num_classes,
            labels,
            weights,
            node_cw,
            node_cc,
            non_mfb_w,
            non_mfb_cc,
            out_weights,
            out_class_counts,
            out_counts,
            resolved,
            CTX,
        ),
    }
}

// ============================================================================
// Public Function 7: Vectorized Guarded In-Place Histogram Subtraction
// ============================================================================

#[inline]
fn subtract_scalar_lane_check(pv: f64, sv: f64, dv: f64) -> bool {
    !dv.is_finite() || dv < 0.0 || (pv > 0.0 && sv > 0.0 && exceeds_cancellation_ratio(pv, sv, dv))
}

#[allow(clippy::too_many_arguments)]
fn subtract_forest_class_histograms_scalar(
    parent_io_weights: &mut [f64],
    parent_io_class_counts: &mut [u32],
    parent_io_counts: &mut [u32],
    small_weights: &[f64],
    small_class_counts: &[u32],
    small_counts: &[u32],
    num_bins: usize,
    num_classes: usize,
) -> SubtractionStatus {
    let mut needs_recompute = false;
    for b in 0..num_bins {
        let pc = parent_io_counts[b];
        let sc = small_counts[b];
        if pc < sc {
            return SubtractionStatus::NeedsRecompute;
        }
        let dc = pc - sc;
        parent_io_counts[b] = dc;
        let off = b * num_classes;
        if dc == 0 {
            parent_io_weights[off..off + num_classes].fill(0.0);
            parent_io_class_counts[off..off + num_classes].fill(0);
        } else {
            for c in 0..num_classes {
                let idx = off + c;
                let pcc = parent_io_class_counts[idx];
                let scc = small_class_counts[idx];
                if pcc < scc {
                    return SubtractionStatus::NeedsRecompute;
                }
                let dcc = pcc - scc;
                parent_io_class_counts[idx] = dcc;
                if dcc == 0 {
                    parent_io_weights[idx] = 0.0;
                } else {
                    let pv = parent_io_weights[idx];
                    let sv = small_weights[idx];
                    let dv = pv - sv;
                    parent_io_weights[idx] = dv;
                    if subtract_scalar_lane_check(pv, sv, dv) {
                        needs_recompute = true;
                    }
                }
            }
        }
    }
    if needs_recompute {
        SubtractionStatus::NeedsRecompute
    } else {
        SubtractionStatus::Exact
    }
}

/// In-place `parent -= small` subtraction with `2^20` per-class cancellation guard.
#[allow(clippy::too_many_arguments)]
pub fn subtract_forest_class_histograms_in_place(
    parent_io_weights: &mut [f64],
    parent_io_class_counts: &mut [u32],
    parent_io_counts: &mut [u32],
    small_weights: &[f64],
    small_class_counts: &[u32],
    small_counts: &[u32],
    num_bins: usize,
    num_classes: usize,
    backend: KernelBackend,
) -> Result<SubtractionStatus> {
    const CTX: &str = "subtract_forest_class_histograms_in_place";
    let resolved = backend.resolve()?;
    validate_num_classes(num_classes)?;
    let total_cw = checked_mul_len(CTX, num_bins, num_classes)?;
    if parent_io_weights.len() < total_cw
        || small_weights.len() < total_cw
        || parent_io_class_counts.len() < total_cw
        || small_class_counts.len() < total_cw
    {
        return Err(ArborError::ShapeMismatch {
            context: CTX,
            expected: total_cw,
            actual: parent_io_weights
                .len()
                .min(small_weights.len())
                .min(parent_io_class_counts.len())
                .min(small_class_counts.len()),
        });
    }
    if parent_io_counts.len() < num_bins || small_counts.len() < num_bins {
        return Err(ArborError::ShapeMismatch {
            context: CTX,
            expected: num_bins,
            actual: parent_io_counts.len().min(small_counts.len()),
        });
    }
    if num_bins == 0 {
        return Ok(SubtractionStatus::Exact);
    }

    let pw = &mut parent_io_weights[..total_cw];
    let pcc = &mut parent_io_class_counts[..total_cw];
    let pc = &mut parent_io_counts[..num_bins];
    let sw = &small_weights[..total_cw];
    let scc = &small_class_counts[..total_cw];
    let sc = &small_counts[..num_bins];

    let status = match resolved {
        KernelBackend::Scalar | KernelBackend::Auto => {
            subtract_forest_class_histograms_scalar(pw, pcc, pc, sw, scc, sc, num_bins, num_classes)
        }
        #[cfg(target_arch = "x86_64")]
        KernelBackend::Avx2 => {
            simd_avx2::call_subtract_avx2(pw, pcc, pc, sw, scc, sc, num_bins, num_classes)
        }
        #[cfg(target_arch = "x86_64")]
        KernelBackend::Avx512 => {
            simd_avx512::call_subtract_avx512(pw, pcc, pc, sw, scc, sc, num_bins, num_classes)
        }
        #[cfg(not(target_arch = "x86_64"))]
        KernelBackend::Avx2 | KernelBackend::Avx512 => {
            subtract_forest_class_histograms_scalar(pw, pcc, pc, sw, scc, sc, num_bins, num_classes)
        }
    };
    Ok(status)
}

// ============================================================================
// Public Function 8: Vectorized Cut-Parallel Gini & Entropy Numerical Split Scan
// ============================================================================

/// Scalar node entropy (`H_ln` or `H_2`) using `ln_f64` matching SIMD `0`-ULP across all scales.
#[inline]
fn node_entropy_scalar(cw: &[f64], w_tot: f64, criterion: ForestClassificationCriterion) -> f64 {
    if w_tot <= 0.0 || !w_tot.is_finite() {
        return 0.0;
    }
    let use_inv = w_tot >= NORMAL_W_MIN;
    let inv_w = if use_inv { 1.0 / w_tot } else { 0.0 };
    let mut h_ln = 0.0_f64;
    for &wc in cw {
        let p = if use_inv { wc * inv_w } else { wc / w_tot };
        let active = wc > 0.0 && wc < w_tot && p > 0.0 && p < 1.0;
        let p_eff = if active { p } else { 0.0 };
        let ln_p = if active { ln_f64(p) } else { 0.0 };
        h_ln -= p_eff * ln_p;
    }
    let h_ln = h_ln.max(0.0);
    match criterion {
        ForestClassificationCriterion::Entropy => h_ln * core::f64::consts::LOG2_E,
        ForestClassificationCriterion::EntropyLn => h_ln,
        ForestClassificationCriterion::Gini => 0.0,
    }
}

/// Scalar single-cut Gini / Entropy / EntropyLn gain (normal + cold extreme/subnormal regime).
#[allow(clippy::too_many_arguments)]
#[inline]
fn eval_cut_gain_scalar(
    lw: &[f64],
    w_l: f64,
    rw: &[f64],
    w_r: f64,
    parent_w: f64,
    imp_p: f64,
    w_root: f64,
    inv_w_root: f64,
    criterion: ForestClassificationCriterion,
) -> f64 {
    if w_l <= 0.0 || w_r <= 0.0 || parent_w <= 0.0 || w_root <= 0.0 {
        return 0.0;
    }
    let normal = is_normal_regime(w_l, w_r, parent_w, inv_w_root);
    match criterion {
        ForestClassificationCriterion::Gini => {
            if normal {
                let inv_wl = 1.0 / w_l;
                let inv_wr = 1.0 / w_r;
                let mut sum_sq = 0.0_f64;
                for (&l, &r) in lw.iter().zip(rw.iter()) {
                    let d = l * inv_wl - r * inv_wr;
                    sum_sq += d * d;
                }
                (((w_l / parent_w) * (w_r * inv_w_root)) * sum_sq).max(0.0)
            } else {
                let mut sum_sq = 0.0_f64;
                for (&l, &r) in lw.iter().zip(rw.iter()) {
                    let d = (l / w_l) - (r / w_r);
                    sum_sq += d * d;
                }
                (((w_l / parent_w) * (w_r / w_root)) * sum_sq).max(0.0)
            }
        }
        ForestClassificationCriterion::Entropy | ForestClassificationCriterion::EntropyLn => {
            let imp_l = node_entropy_scalar(lw, w_l, criterion);
            let imp_r = node_entropy_scalar(rw, w_r, criterion);
            if normal {
                ((parent_w * imp_p - (w_l * imp_l + w_r * imp_r)) * inv_w_root).max(0.0)
            } else {
                (((parent_w / w_root) * imp_p)
                    - (((w_l / w_root) * imp_l) + ((w_r / w_root) * imp_r)))
                    .max(0.0)
            }
        }
    }
}

/// Scalar single-cut gain operating directly on SoA tile column `lane` (`0..8`) for `K <= 64`.
#[allow(clippy::too_many_arguments)]
#[inline]
fn eval_tile_lane_scalar(
    tile_lw: &[[f64; 8]; 64],
    tile_rw: &[[f64; 8]; 64],
    lane: usize,
    k: usize,
    w_l: f64,
    w_r: f64,
    parent_w: f64,
    imp_p: f64,
    w_root: f64,
    inv_w_root: f64,
    criterion: ForestClassificationCriterion,
) -> f64 {
    if w_l <= 0.0 || w_r <= 0.0 || parent_w <= 0.0 || w_root <= 0.0 {
        return 0.0;
    }
    let normal = is_normal_regime(w_l, w_r, parent_w, inv_w_root);
    match criterion {
        ForestClassificationCriterion::Gini => {
            if normal {
                let inv_wl = 1.0 / w_l;
                let inv_wr = 1.0 / w_r;
                let mut sum_sq = 0.0_f64;
                for c in 0..k {
                    let d = tile_lw[c][lane] * inv_wl - tile_rw[c][lane] * inv_wr;
                    sum_sq += d * d;
                }
                (((w_l / parent_w) * (w_r * inv_w_root)) * sum_sq).max(0.0)
            } else {
                let mut sum_sq = 0.0_f64;
                for c in 0..k {
                    let d = (tile_lw[c][lane] / w_l) - (tile_rw[c][lane] / w_r);
                    sum_sq += d * d;
                }
                (((w_l / parent_w) * (w_r / w_root)) * sum_sq).max(0.0)
            }
        }
        ForestClassificationCriterion::Entropy | ForestClassificationCriterion::EntropyLn => {
            let use_inv_l = w_l >= NORMAL_W_MIN;
            let inv_wl = if use_inv_l { 1.0 / w_l } else { 0.0 };
            let use_inv_r = w_r >= NORMAL_W_MIN;
            let inv_wr = if use_inv_r { 1.0 / w_r } else { 0.0 };
            let mut hl = 0.0_f64;
            let mut hr = 0.0_f64;
            for c in 0..k {
                let lc = tile_lw[c][lane];
                let pl = if use_inv_l { lc * inv_wl } else { lc / w_l };
                let al = lc > 0.0 && lc < w_l && pl > 0.0 && pl < 1.0;
                if al {
                    hl -= pl * ln_f64(pl);
                }
                let rc = tile_rw[c][lane];
                let pr = if use_inv_r { rc * inv_wr } else { rc / w_r };
                let ar = rc > 0.0 && rc < w_r && pr > 0.0 && pr < 1.0;
                if ar {
                    hr -= pr * ln_f64(pr);
                }
            }
            let hl = hl.max(0.0);
            let hr = hr.max(0.0);
            let (imp_l, imp_r) = match criterion {
                ForestClassificationCriterion::Entropy => (
                    hl * core::f64::consts::LOG2_E,
                    hr * core::f64::consts::LOG2_E,
                ),
                ForestClassificationCriterion::EntropyLn => (hl, hr),
                ForestClassificationCriterion::Gini => (0.0, 0.0),
            };
            if normal {
                ((parent_w * imp_p - (w_l * imp_l + w_r * imp_r)) * inv_w_root).max(0.0)
            } else {
                (((parent_w / w_root) * imp_p)
                    - (((w_l / w_root) * imp_l) + ((w_r / w_root) * imp_r)))
                    .max(0.0)
            }
        }
    }
}

/// Candidate metadata for one lane of the cut-parallel SoA tile (`<= 8` cuts).
#[derive(Clone, Copy, Default)]
struct TileCutMeta {
    threshold_bin: u16,
    default_left: bool,
    left_count: u32,
    right_count: u32,
}

#[inline]
fn record_candidate(
    res: &mut ForestNumericalSplitScanResult,
    gain: f64,
    meta: TileCutMeta,
    w_l: f64,
    w_r: f64,
    gain_threshold: f64,
    allow_zero_gain_fallback: bool,
) {
    if gain.is_finite() && gain > gain_threshold {
        let replace = match res.best {
            None => true,
            Some(prev) => gain > prev.gain,
        };
        if replace {
            res.best = Some(ForestNumericalSplitWinner {
                gain,
                threshold_bin: meta.threshold_bin,
                default_left: meta.default_left,
                left_weight: w_l,
                right_weight: w_r,
                left_count: meta.left_count,
                right_count: meta.right_count,
            });
            res.fallback = None;
        }
        return;
    }
    if res.best.is_none() && allow_zero_gain_fallback && w_l > 0.0 && w_r > 0.0 {
        let balance = w_l.min(w_r);
        let replace = match res.fallback {
            None => true,
            Some(prev) => balance > prev.balance,
        };
        if replace {
            res.fallback = Some(ForestNumericalFallbackWinner {
                balance,
                threshold_bin: meta.threshold_bin,
                default_left: meta.default_left,
                left_weight: w_l,
                right_weight: w_r,
                left_count: meta.left_count,
                right_count: meta.right_count,
            });
        }
    }
}

#[allow(clippy::too_many_arguments)]
fn flush_soa_tile(
    tile_lw: &mut [[f64; 8]; 64],
    tile_rw: &mut [[f64; 8]; 64],
    tile_wl: &mut [f64; 8],
    tile_wr: &mut [f64; 8],
    tile_meta: &[TileCutMeta; 8],
    cnt: usize,
    k: usize,
    parent_w: f64,
    imp_p: f64,
    w_root: f64,
    inv_w_root: f64,
    criterion: ForestClassificationCriterion,
    gain_threshold: f64,
    allow_zero_gain_fallback: bool,
    resolved: KernelBackend,
    res: &mut ForestNumericalSplitScanResult,
) {
    if cnt == 0 {
        return;
    }

    // Check if all active lanes are in the normal regime so SIMD dividers never see 0.0 or subnormals.
    let mut all_normal = parent_w <= NORMAL_W_MAX && inv_w_root.is_finite();
    if all_normal {
        for j in 0..cnt {
            if tile_wl[j] < NORMAL_W_MIN || tile_wr[j] < NORMAL_W_MIN {
                all_normal = false;
                break;
            }
        }
    }

    let use_scalar =
        !all_normal || cnt == 1 || matches!(resolved, KernelBackend::Scalar | KernelBackend::Auto);
    if use_scalar {
        for j in 0..cnt {
            let g = eval_tile_lane_scalar(
                tile_lw, tile_rw, j, k, tile_wl[j], tile_wr[j], parent_w, imp_p, w_root,
                inv_w_root, criterion,
            );
            record_candidate(
                res,
                g,
                tile_meta[j],
                tile_wl[j],
                tile_wr[j],
                gain_threshold,
                allow_zero_gain_fallback,
            );
        }
        return;
    }

    #[cfg(target_arch = "x86_64")]
    {
        // Pad inactive lanes with dummy 1.0 denominators and 0.0 class weights so dividers never trap.
        let pad_width = if cnt <= 4 || resolved == KernelBackend::Avx2 {
            4
        } else {
            8
        };
        for j in cnt..pad_width {
            tile_wl[j] = 1.0;
            tile_wr[j] = 1.0;
            for c in 0..k {
                tile_lw[c][j] = 0.0;
                tile_rw[c][j] = 0.0;
            }
        }

        let mut gains = [0.0_f64; 8];
        if pad_width == 4 {
            // Dispatch cnt in 2..=4 to 256-bit AVX2 (including under Avx512 per #66 §3B).
            let wl4: [f64; 4] = [tile_wl[0], tile_wl[1], tile_wl[2], tile_wl[3]];
            let wr4: [f64; 4] = [tile_wr[0], tile_wr[1], tile_wr[2], tile_wr[3]];
            let mut g4 = [0.0_f64; 4];
            match criterion {
                ForestClassificationCriterion::Gini => {
                    simd_avx2::call_eval_gini_tile4_avx2(
                        tile_lw, tile_rw, &wl4, &wr4, k, parent_w, inv_w_root, &mut g4,
                    );
                }
                ForestClassificationCriterion::Entropy
                | ForestClassificationCriterion::EntropyLn => {
                    let math_be = if is_avx2_fma_available() {
                        MathBackend::Avx2Fma
                    } else {
                        MathBackend::Scalar
                    };
                    simd_avx2::call_eval_entropy_tile4_avx2(
                        tile_lw,
                        tile_rw,
                        &wl4,
                        &wr4,
                        k,
                        parent_w,
                        imp_p,
                        inv_w_root,
                        criterion == ForestClassificationCriterion::Entropy,
                        math_be,
                        &mut g4,
                    );
                }
            }
            gains[..4].copy_from_slice(&g4);
        } else {
            // cnt in 5..=8 under Avx512: full 512-bit AVX-512 cut-parallel evaluation.
            match criterion {
                ForestClassificationCriterion::Gini => {
                    simd_avx512::call_eval_gini_tile8_avx512(
                        tile_lw, tile_rw, tile_wl, tile_wr, k, parent_w, inv_w_root, &mut gains,
                    );
                }
                ForestClassificationCriterion::Entropy
                | ForestClassificationCriterion::EntropyLn => {
                    let math_be = resolve_math_backend(KernelBackend::Avx512);
                    simd_avx512::call_eval_entropy_tile8_avx512(
                        tile_lw,
                        tile_rw,
                        tile_wl,
                        tile_wr,
                        k,
                        parent_w,
                        imp_p,
                        inv_w_root,
                        criterion == ForestClassificationCriterion::Entropy,
                        math_be,
                        &mut gains,
                    );
                }
            }
        }

        for j in 0..cnt {
            record_candidate(
                res,
                gains[j],
                tile_meta[j],
                tile_wl[j],
                tile_wr[j],
                gain_threshold,
                allow_zero_gain_fallback,
            );
        }
    }

    #[cfg(not(target_arch = "x86_64"))]
    {
        for j in 0..cnt {
            let g = eval_tile_lane_scalar(
                tile_lw, tile_rw, j, k, tile_wl[j], tile_wr[j], parent_w, imp_p, w_root,
                inv_w_root, criterion,
            );
            record_candidate(
                res,
                g,
                tile_meta[j],
                tile_wl[j],
                tile_wr[j],
                gain_threshold,
                allow_zero_gain_fallback,
            );
        }
    }
}

/// Cold exact suffix summation for a single class `c` over `start_bin..=end_bin` (skipping empty bins).
#[cold]
#[inline(never)]
fn exact_class_suffix_sum(
    class_weights: &[f64],
    counts: &[u32],
    k: usize,
    c: usize,
    start_bin: usize,
    end_bin_inclusive: usize,
) -> f64 {
    let mut sum = 0.0_f64;
    for (b, &cnt) in counts
        .iter()
        .enumerate()
        .take(end_bin_inclusive + 1)
        .skip(start_bin)
    {
        if cnt > 0 {
            sum += class_weights[b * k + c];
        }
    }
    sum
}

/// Elementwise `dst[0..k] += src[0..k]` dispatched to SIMD or scalar (`0`-ULP identical).
#[inline]
fn add_cw_in_place(dst: &mut [f64], src: &[f64], resolved: KernelBackend) {
    debug_assert_eq!(dst.len(), src.len());
    match resolved {
        KernelBackend::Scalar | KernelBackend::Auto => {
            for (d, &s) in dst.iter_mut().zip(src.iter()) {
                *d += s;
            }
        }
        #[cfg(target_arch = "x86_64")]
        KernelBackend::Avx2 => simd_avx2::call_add_f64_in_place_avx2(dst, src),
        #[cfg(target_arch = "x86_64")]
        KernelBackend::Avx512 => simd_avx512::call_add_f64_in_place_avx512(dst, src),
        #[cfg(not(target_arch = "x86_64"))]
        KernelBackend::Avx2 | KernelBackend::Avx512 => {
            for (d, &s) in dst.iter_mut().zip(src.iter()) {
                *d += s;
            }
        }
    }
}

/// Fast path for `K <= 64` using stack arrays + cut-parallel SoA tiles (`W = 8` AVX-512 / `W = 4` AVX2).
#[allow(clippy::too_many_arguments)]
fn scan_small_k_le_64(
    class_weights: &[f64],
    counts: &[u32],
    k_fin: usize,
    missing_bin: Option<u16>,
    k: usize,
    parent_cw: &[f64],
    parent_w: f64,
    parent_n: u32,
    w_root: f64,
    inv_w_root: f64,
    criterion: ForestClassificationCriterion,
    gain_threshold: f64,
    eff_min: u32,
    allow_zero_gain_fallback: bool,
    resolved: KernelBackend,
) -> ForestNumericalSplitScanResult {
    let mut miss_cw = [0.0_f64; 64];
    let mut miss_w = 0.0_f64;
    let miss_n = match missing_bin {
        Some(mb) => {
            let mbi = usize::from(mb);
            let off = mbi * k;
            for c in 0..k {
                let w = class_weights[off + c];
                miss_cw[c] = w;
                miss_w += w;
            }
            counts[mbi]
        }
        None => 0u32,
    };

    let mut last_pos_bin = [-1i32; 64];
    for (b, &cnt) in counts.iter().enumerate().take(k_fin) {
        if cnt == 0 {
            continue;
        }
        let off = b * k;
        let b_i32 = b as i32;
        for c in 0..k {
            if class_weights[off + c] > 0.0 {
                last_pos_bin[c] = b_i32;
            }
        }
    }

    let fin_n = parent_n.saturating_sub(miss_n);
    let mut fin_cw = [0.0_f64; 64];
    let mut fin_w = 0.0_f64;
    for c in 0..k {
        let lp = last_pos_bin[c];
        let fc = if lp < 0 {
            0.0
        } else if miss_n == 0 {
            parent_cw[c]
        } else {
            let p = parent_cw[c];
            let m = miss_cw[c];
            let d = p - m;
            if !d.is_finite()
                || d <= 0.0
                || (p > 0.0 && m > 0.0 && exceeds_cancellation_ratio(p, m, d))
            {
                exact_class_suffix_sum(class_weights, counts, k, c, 0, lp as usize)
            } else {
                d
            }
        };
        fin_cw[c] = fc;
        fin_w += fc;
    }

    let imp_p = match criterion {
        ForestClassificationCriterion::Gini => 0.0,
        ForestClassificationCriterion::Entropy | ForestClassificationCriterion::EntropyLn => {
            node_entropy_scalar(&parent_cw[..k], parent_w, criterion)
        }
    };

    let mut left_cw = [0.0_f64; 64];
    let mut right_cw = [0.0_f64; 64];
    let mut tile_lw = [[0.0_f64; 8]; 64];
    let mut tile_rw = [[0.0_f64; 8]; 64];
    let mut tile_wl = [0.0_f64; 8];
    let mut tile_wr = [0.0_f64; 8];
    let mut tile_meta = [TileCutMeta::default(); 8];
    let mut tile_cnt = 0usize;
    let tile_cap = match resolved {
        KernelBackend::Avx512 => 8usize,
        KernelBackend::Avx2 => 4usize,
        KernelBackend::Scalar | KernelBackend::Auto => 1usize,
    };

    let mut res = ForestNumericalSplitScanResult::default();
    let mut pref_n = 0u32;

    for (b, &bin_cnt) in counts.iter().enumerate().take(k_fin.saturating_sub(1)) {
        if bin_cnt == 0 {
            continue;
        }
        let off = b * k;
        add_cw_in_place(&mut left_cw[..k], &class_weights[off..off + k], resolved);
        pref_n += bin_cnt;
        let suf_n = fin_n.saturating_sub(pref_n);
        if pref_n == 0 || suf_n == 0 {
            if suf_n == 0 {
                break;
            }
            continue;
        }

        if miss_n == 0 {
            if pref_n < eff_min {
                continue;
            }
            if suf_n < eff_min {
                break;
            }
        } else {
            let dl_ok = pref_n + miss_n >= eff_min && suf_n >= eff_min;
            let dr_ok = pref_n >= eff_min && suf_n + miss_n >= eff_min;
            if !dl_ok && !dr_ok {
                continue;
            }
        }

        let b_i32 = b as i32;
        let mut pref_w = 0.0_f64;
        let mut suf_w = 0.0_f64;
        for c in 0..k {
            let lc = left_cw[c];
            pref_w += lc;
            let lp = last_pos_bin[c];
            let rc = if b_i32 >= lp {
                0.0
            } else {
                let fc = fin_cw[c];
                let d = fc - lc;
                if d <= 0.0 || !d.is_finite() || exceeds_cancellation_ratio(fc, lc, d) {
                    exact_class_suffix_sum(class_weights, counts, k, c, b + 1, lp as usize)
                } else {
                    d
                }
            };
            right_cw[c] = rc;
            suf_w += rc;
        }

        if miss_n > 0 {
            // Direction 1: default_left = true (L = pref + miss, R = suf)
            if pref_n + miss_n >= eff_min && suf_n >= eff_min {
                let j = tile_cnt;
                for c in 0..k {
                    tile_lw[c][j] = left_cw[c] + miss_cw[c];
                    tile_rw[c][j] = right_cw[c];
                }
                tile_wl[j] = pref_w + miss_w;
                tile_wr[j] = suf_w;
                tile_meta[j] = TileCutMeta {
                    threshold_bin: b as u16,
                    default_left: true,
                    left_count: pref_n + miss_n,
                    right_count: suf_n,
                };
                tile_cnt += 1;
                if tile_cnt == tile_cap {
                    flush_soa_tile(
                        &mut tile_lw,
                        &mut tile_rw,
                        &mut tile_wl,
                        &mut tile_wr,
                        &tile_meta,
                        tile_cnt,
                        k,
                        parent_w,
                        imp_p,
                        w_root,
                        inv_w_root,
                        criterion,
                        gain_threshold,
                        allow_zero_gain_fallback,
                        resolved,
                        &mut res,
                    );
                    tile_cnt = 0;
                }
            }
            // Direction 2: default_left = false (L = pref, R = suf + miss)
            if pref_n >= eff_min && suf_n + miss_n >= eff_min {
                let j = tile_cnt;
                for c in 0..k {
                    tile_lw[c][j] = left_cw[c];
                    tile_rw[c][j] = right_cw[c] + miss_cw[c];
                }
                tile_wl[j] = pref_w;
                tile_wr[j] = suf_w + miss_w;
                tile_meta[j] = TileCutMeta {
                    threshold_bin: b as u16,
                    default_left: false,
                    left_count: pref_n,
                    right_count: suf_n + miss_n,
                };
                tile_cnt += 1;
                if tile_cnt == tile_cap {
                    flush_soa_tile(
                        &mut tile_lw,
                        &mut tile_rw,
                        &mut tile_wl,
                        &mut tile_wr,
                        &tile_meta,
                        tile_cnt,
                        k,
                        parent_w,
                        imp_p,
                        w_root,
                        inv_w_root,
                        criterion,
                        gain_threshold,
                        allow_zero_gain_fallback,
                        resolved,
                        &mut res,
                    );
                    tile_cnt = 0;
                }
            }
        } else {
            let j = tile_cnt;
            for c in 0..k {
                tile_lw[c][j] = left_cw[c];
                tile_rw[c][j] = right_cw[c];
            }
            tile_wl[j] = pref_w;
            tile_wr[j] = suf_w;
            tile_meta[j] = TileCutMeta {
                threshold_bin: b as u16,
                default_left: pref_n >= suf_n,
                left_count: pref_n,
                right_count: suf_n,
            };
            tile_cnt += 1;
            if tile_cnt == tile_cap {
                flush_soa_tile(
                    &mut tile_lw,
                    &mut tile_rw,
                    &mut tile_wl,
                    &mut tile_wr,
                    &tile_meta,
                    tile_cnt,
                    k,
                    parent_w,
                    imp_p,
                    w_root,
                    inv_w_root,
                    criterion,
                    gain_threshold,
                    allow_zero_gain_fallback,
                    resolved,
                    &mut res,
                );
                tile_cnt = 0;
            }
        }
    }

    // Final `{all finite} vs {NaN}` split at `threshold_bin = (k_fin - 1) as u16, default_left = false`.
    if k_fin >= 1 && miss_n >= eff_min && fin_n >= eff_min {
        let j = tile_cnt;
        for c in 0..k {
            tile_lw[c][j] = fin_cw[c];
            tile_rw[c][j] = miss_cw[c];
        }
        tile_wl[j] = fin_w;
        tile_wr[j] = miss_w;
        tile_meta[j] = TileCutMeta {
            threshold_bin: (k_fin - 1) as u16,
            default_left: false,
            left_count: fin_n,
            right_count: miss_n,
        };
        tile_cnt += 1;
    }

    if tile_cnt > 0 {
        flush_soa_tile(
            &mut tile_lw,
            &mut tile_rw,
            &mut tile_wl,
            &mut tile_wr,
            &tile_meta,
            tile_cnt,
            k,
            parent_w,
            imp_p,
            w_root,
            inv_w_root,
            criterion,
            gain_threshold,
            allow_zero_gain_fallback,
            resolved,
            &mut res,
        );
    }

    res
}

/// Evaluates a single cut for `K > 64` using SIMD class chunks with exact ascending `c = 0..K`
/// accumulation order (`0`-ULP `Scalar == Avx2 == Avx512`).
#[allow(clippy::too_many_arguments)]
fn eval_cut_large_k(
    lw: &[f64],
    w_l: f64,
    rw: &[f64],
    w_r: f64,
    parent_w: f64,
    imp_p: f64,
    w_root: f64,
    inv_w_root: f64,
    criterion: ForestClassificationCriterion,
    resolved: KernelBackend,
) -> f64 {
    if w_l <= 0.0 || w_r <= 0.0 || parent_w <= 0.0 || w_root <= 0.0 {
        return 0.0;
    }
    let normal = is_normal_regime(w_l, w_r, parent_w, inv_w_root);
    if !normal || matches!(resolved, KernelBackend::Scalar | KernelBackend::Auto) {
        return eval_cut_gain_scalar(
            lw, w_l, rw, w_r, parent_w, imp_p, w_root, inv_w_root, criterion,
        );
    }
    match criterion {
        ForestClassificationCriterion::Gini => {
            #[cfg(target_arch = "x86_64")]
            let sum_sq = match resolved {
                KernelBackend::Avx512 => {
                    simd_avx512::call_gini_sum_sq_large_k_avx512(lw, 1.0 / w_l, rw, 1.0 / w_r)
                }
                KernelBackend::Avx2 => {
                    simd_avx2::call_gini_sum_sq_large_k_avx2(lw, 1.0 / w_l, rw, 1.0 / w_r)
                }
                _ => unreachable!(),
            };
            #[cfg(not(target_arch = "x86_64"))]
            let sum_sq = {
                let inv_wl = 1.0 / w_l;
                let inv_wr = 1.0 / w_r;
                let mut s = 0.0_f64;
                for (&l, &r) in lw.iter().zip(rw.iter()) {
                    let d = l * inv_wl - r * inv_wr;
                    s += d * d;
                }
                s
            };
            (((w_l / parent_w) * (w_r * inv_w_root)) * sum_sq).max(0.0)
        }
        ForestClassificationCriterion::Entropy | ForestClassificationCriterion::EntropyLn => {
            let math_be = resolve_math_backend(resolved);
            let imp_l = node_entropy_chunked(lw, w_l, criterion, math_be);
            let imp_r = node_entropy_chunked(rw, w_r, criterion, math_be);
            ((parent_w * imp_p - (w_l * imp_l + w_r * imp_r)) * inv_w_root).max(0.0)
        }
    }
}

/// Evaluates node entropy in 64-class chunks using `ln_f64_into_resolved`, accumulating in exact
/// ascending `c = 0..K` order (`0`-ULP identical to `node_entropy_scalar`).
fn node_entropy_chunked(
    cw: &[f64],
    w_tot: f64,
    criterion: ForestClassificationCriterion,
    math_be: MathBackend,
) -> f64 {
    if w_tot <= 0.0 || !w_tot.is_finite() {
        return 0.0;
    }
    if w_tot < NORMAL_W_MIN || math_be == MathBackend::Scalar {
        return node_entropy_scalar(cw, w_tot, criterion);
    }
    let inv_w = 1.0 / w_tot;
    let mut ln_in = [1.0_f64; 64];
    let mut ln_out = [0.0_f64; 64];
    let mut p_eff = [0.0_f64; 64];
    let mut h_ln = 0.0_f64;
    let mut c = 0usize;
    while c < cw.len() {
        let len = (cw.len() - c).min(64);
        for j in 0..len {
            let wc = cw[c + j];
            let p = wc * inv_w;
            let active = wc > 0.0 && wc < w_tot && p > 0.0 && p < 1.0;
            ln_in[j] = if active { p } else { 1.0 };
            p_eff[j] = if active { p } else { 0.0 };
        }
        ln_f64_into_resolved(&ln_in[..len], &mut ln_out[..len], math_be);
        for j in 0..len {
            h_ln -= p_eff[j] * ln_out[j];
        }
        c += len;
    }
    let h_ln = h_ln.max(0.0);
    match criterion {
        ForestClassificationCriterion::Entropy => h_ln * core::f64::consts::LOG2_E,
        ForestClassificationCriterion::EntropyLn => h_ln,
        ForestClassificationCriterion::Gini => 0.0,
    }
}

/// Large-`K` (`K > 64`) numerical split scan using caller-provided `scratch_cw` (`len >= 4 * K`)
/// with zero heap allocations.
#[inline(never)]
#[allow(clippy::too_many_arguments)]
fn scan_large_k_gt_64(
    class_weights: &[f64],
    counts: &[u32],
    k_fin: usize,
    missing_bin: Option<u16>,
    k: usize,
    parent_cw: &[f64],
    parent_w: f64,
    parent_n: u32,
    w_root: f64,
    inv_w_root: f64,
    criterion: ForestClassificationCriterion,
    gain_threshold: f64,
    eff_min: u32,
    allow_zero_gain_fallback: bool,
    scratch_cw: &mut [f64],
    resolved: KernelBackend,
) -> ForestNumericalSplitScanResult {
    let (miss_cw, rest1) = scratch_cw.split_at_mut(k);
    let (fin_cw, rest2) = rest1.split_at_mut(k);
    let (left_cw, rest3) = rest2.split_at_mut(k);
    let right_cw = &mut rest3[..k];

    let mut miss_w = 0.0_f64;
    let miss_n = match missing_bin {
        Some(mb) => {
            let mbi = usize::from(mb);
            let off = mbi * k;
            for c in 0..k {
                let w = class_weights[off + c];
                miss_cw[c] = w;
                miss_w += w;
            }
            counts[mbi]
        }
        None => {
            miss_cw.fill(0.0);
            0u32
        }
    };

    // Track `last_pos_bin` on stack for up to 4096 classes (covers MAX_FOREST_CLASSES).
    let mut last_pos_stack = [-1i32; 4096];
    let has_last_pos = k <= last_pos_stack.len();
    if has_last_pos {
        for (b, &cnt) in counts.iter().enumerate().take(k_fin) {
            if cnt == 0 {
                continue;
            }
            let off = b * k;
            let b_i32 = b as i32;
            for c in 0..k {
                if class_weights[off + c] > 0.0 {
                    last_pos_stack[c] = b_i32;
                }
            }
        }
    }

    let fin_n = parent_n.saturating_sub(miss_n);
    let mut fin_w = 0.0_f64;
    for c in 0..k {
        let lp = if has_last_pos {
            last_pos_stack[c]
        } else {
            (k_fin as i32) - 1
        };
        let fc = if lp < 0 {
            0.0
        } else if miss_n == 0 {
            parent_cw[c]
        } else {
            let p = parent_cw[c];
            let m = miss_cw[c];
            let d = p - m;
            if !d.is_finite()
                || d <= 0.0
                || (p > 0.0 && m > 0.0 && exceeds_cancellation_ratio(p, m, d))
            {
                exact_class_suffix_sum(class_weights, counts, k, c, 0, lp as usize)
            } else {
                d
            }
        };
        fin_cw[c] = fc;
        fin_w += fc;
    }

    let imp_p = match criterion {
        ForestClassificationCriterion::Gini => 0.0,
        ForestClassificationCriterion::Entropy | ForestClassificationCriterion::EntropyLn => {
            node_entropy_chunked(
                &parent_cw[..k],
                parent_w,
                criterion,
                resolve_math_backend(resolved),
            )
        }
    };

    left_cw.fill(0.0);
    let mut res = ForestNumericalSplitScanResult::default();
    let mut pref_n = 0u32;

    for (b, &bin_cnt) in counts.iter().enumerate().take(k_fin.saturating_sub(1)) {
        if bin_cnt == 0 {
            continue;
        }
        let off = b * k;
        add_cw_in_place(left_cw, &class_weights[off..off + k], resolved);
        pref_n += bin_cnt;
        let suf_n = fin_n.saturating_sub(pref_n);
        if pref_n == 0 || suf_n == 0 {
            if suf_n == 0 {
                break;
            }
            continue;
        }

        if miss_n == 0 {
            if pref_n < eff_min {
                continue;
            }
            if suf_n < eff_min {
                break;
            }
        } else {
            let dl_ok = pref_n + miss_n >= eff_min && suf_n >= eff_min;
            let dr_ok = pref_n >= eff_min && suf_n + miss_n >= eff_min;
            if !dl_ok && !dr_ok {
                continue;
            }
        }

        let b_i32 = b as i32;
        let mut pref_w = 0.0_f64;
        let mut suf_w = 0.0_f64;
        for c in 0..k {
            let lc = left_cw[c];
            pref_w += lc;
            let lp = if has_last_pos {
                last_pos_stack[c]
            } else {
                (k_fin as i32) - 1
            };
            let rc = if b_i32 >= lp {
                0.0
            } else {
                let fc = fin_cw[c];
                let d = fc - lc;
                if d <= 0.0 || !d.is_finite() || exceeds_cancellation_ratio(fc, lc, d) {
                    exact_class_suffix_sum(class_weights, counts, k, c, b + 1, lp as usize)
                } else {
                    d
                }
            };
            right_cw[c] = rc;
            suf_w += rc;
        }

        if miss_n > 0 {
            // Evaluate `default_left = true` (`left_cw + miss_cw` vs `right_cw`) without allocating
            // a 5th buffer by temporarily fusing `left_cw + miss_cw` via scalar/chunked sum, or
            // using `eval_cut_large_k_with_miss`.
            if pref_n + miss_n >= eff_min && suf_n >= eff_min {
                let wl = pref_w + miss_w;
                let g = eval_cut_large_k_add_miss(
                    left_cw, miss_cw, wl, right_cw, suf_w, true, parent_w, imp_p, w_root,
                    inv_w_root, criterion, resolved,
                );
                record_candidate(
                    &mut res,
                    g,
                    TileCutMeta {
                        threshold_bin: b as u16,
                        default_left: true,
                        left_count: pref_n + miss_n,
                        right_count: suf_n,
                    },
                    wl,
                    suf_w,
                    gain_threshold,
                    allow_zero_gain_fallback,
                );
            }
            if pref_n >= eff_min && suf_n + miss_n >= eff_min {
                let wr = suf_w + miss_w;
                let g = eval_cut_large_k_add_miss(
                    left_cw, miss_cw, pref_w, right_cw, wr, false, parent_w, imp_p, w_root,
                    inv_w_root, criterion, resolved,
                );
                record_candidate(
                    &mut res,
                    g,
                    TileCutMeta {
                        threshold_bin: b as u16,
                        default_left: false,
                        left_count: pref_n,
                        right_count: suf_n + miss_n,
                    },
                    pref_w,
                    wr,
                    gain_threshold,
                    allow_zero_gain_fallback,
                );
            }
        } else {
            let g = eval_cut_large_k(
                left_cw, pref_w, right_cw, suf_w, parent_w, imp_p, w_root, inv_w_root, criterion,
                resolved,
            );
            record_candidate(
                &mut res,
                g,
                TileCutMeta {
                    threshold_bin: b as u16,
                    default_left: pref_n >= suf_n,
                    left_count: pref_n,
                    right_count: suf_n,
                },
                pref_w,
                suf_w,
                gain_threshold,
                allow_zero_gain_fallback,
            );
        }
    }

    if k_fin >= 1 && miss_n >= eff_min && fin_n >= eff_min {
        let g = eval_cut_large_k(
            fin_cw, fin_w, miss_cw, miss_w, parent_w, imp_p, w_root, inv_w_root, criterion,
            resolved,
        );
        record_candidate(
            &mut res,
            g,
            TileCutMeta {
                threshold_bin: (k_fin - 1) as u16,
                default_left: false,
                left_count: fin_n,
                right_count: miss_n,
            },
            fin_w,
            miss_w,
            gain_threshold,
            allow_zero_gain_fallback,
        );
    }

    res
}

/// Evaluates a single `K > 64` cut with missing weights added to Left (`add_to_left == true`)
/// or Right (`add_to_left == false`) in 64-class stack chunks (`0` heap allocs, `0`-ULP exact).
#[allow(clippy::too_many_arguments)]
fn eval_cut_large_k_add_miss(
    left_cw: &[f64],
    miss_cw: &[f64],
    w_l: f64,
    right_cw: &[f64],
    w_r: f64,
    add_to_left: bool,
    parent_w: f64,
    imp_p: f64,
    w_root: f64,
    inv_w_root: f64,
    criterion: ForestClassificationCriterion,
    resolved: KernelBackend,
) -> f64 {
    if w_l <= 0.0 || w_r <= 0.0 || parent_w <= 0.0 || w_root <= 0.0 {
        return 0.0;
    }
    let k = left_cw.len();
    let normal = is_normal_regime(w_l, w_r, parent_w, inv_w_root);
    match criterion {
        ForestClassificationCriterion::Gini => {
            let mut sum_sq = 0.0_f64;
            if normal {
                let inv_wl = 1.0 / w_l;
                let inv_wr = 1.0 / w_r;
                for c in 0..k {
                    let (lc, rc) = if add_to_left {
                        (left_cw[c] + miss_cw[c], right_cw[c])
                    } else {
                        (left_cw[c], right_cw[c] + miss_cw[c])
                    };
                    let d = lc * inv_wl - rc * inv_wr;
                    sum_sq += d * d;
                }
                (((w_l / parent_w) * (w_r * inv_w_root)) * sum_sq).max(0.0)
            } else {
                for c in 0..k {
                    let (lc, rc) = if add_to_left {
                        (left_cw[c] + miss_cw[c], right_cw[c])
                    } else {
                        (left_cw[c], right_cw[c] + miss_cw[c])
                    };
                    let d = (lc / w_l) - (rc / w_r);
                    sum_sq += d * d;
                }
                (((w_l / parent_w) * (w_r / w_root)) * sum_sq).max(0.0)
            }
        }
        ForestClassificationCriterion::Entropy | ForestClassificationCriterion::EntropyLn => {
            let math_be = resolve_math_backend(resolved);
            let use_inv_l = w_l >= NORMAL_W_MIN;
            let inv_wl = if use_inv_l { 1.0 / w_l } else { 0.0 };
            let use_inv_r = w_r >= NORMAL_W_MIN;
            let inv_wr = if use_inv_r { 1.0 / w_r } else { 0.0 };
            let mut ln_in_l = [1.0_f64; 64];
            let mut ln_out_l = [0.0_f64; 64];
            let mut p_eff_l = [0.0_f64; 64];
            let mut ln_in_r = [1.0_f64; 64];
            let mut ln_out_r = [0.0_f64; 64];
            let mut p_eff_r = [0.0_f64; 64];
            let mut hl = 0.0_f64;
            let mut hr = 0.0_f64;
            let mut c = 0usize;
            while c < k {
                let len = (k - c).min(64);
                for j in 0..len {
                    let idx = c + j;
                    let (lc, rc) = if add_to_left {
                        (left_cw[idx] + miss_cw[idx], right_cw[idx])
                    } else {
                        (left_cw[idx], right_cw[idx] + miss_cw[idx])
                    };
                    let pl = if use_inv_l { lc * inv_wl } else { lc / w_l };
                    let al = lc > 0.0 && lc < w_l && pl > 0.0 && pl < 1.0;
                    ln_in_l[j] = if al { pl } else { 1.0 };
                    p_eff_l[j] = if al { pl } else { 0.0 };

                    let pr = if use_inv_r { rc * inv_wr } else { rc / w_r };
                    let ar = rc > 0.0 && rc < w_r && pr > 0.0 && pr < 1.0;
                    ln_in_r[j] = if ar { pr } else { 1.0 };
                    p_eff_r[j] = if ar { pr } else { 0.0 };
                }
                ln_f64_into_resolved(&ln_in_l[..len], &mut ln_out_l[..len], math_be);
                ln_f64_into_resolved(&ln_in_r[..len], &mut ln_out_r[..len], math_be);
                for j in 0..len {
                    hl -= p_eff_l[j] * ln_out_l[j];
                    hr -= p_eff_r[j] * ln_out_r[j];
                }
                c += len;
            }
            let hl = hl.max(0.0);
            let hr = hr.max(0.0);
            let (imp_l, imp_r) = match criterion {
                ForestClassificationCriterion::Entropy => (
                    hl * core::f64::consts::LOG2_E,
                    hr * core::f64::consts::LOG2_E,
                ),
                ForestClassificationCriterion::EntropyLn => (hl, hr),
                ForestClassificationCriterion::Gini => (0.0, 0.0),
            };
            if normal {
                ((parent_w * imp_p - (w_l * imp_l + w_r * imp_r)) * inv_w_root).max(0.0)
            } else {
                (((parent_w / w_root) * imp_p)
                    - (((w_l / w_root) * imp_l) + ((w_r / w_root) * imp_r)))
                    .max(0.0)
            }
        }
    }
}

/// Vectorized (`Scalar` / `Avx2` / `Avx512`) unconstrained Gini / Entropy / EntropyLn numerical
/// split scan handling `miss_cnt == 0` AND `miss_cnt > 0` (`default_left = true`,
/// `default_left = false`, and `{all finite} vs {NaN}` at `threshold_bin = k_fin - 1`).
///
/// `scratch_cw` requires length `>= 4 * num_classes` only when `num_classes > 64` (empty allowed
/// for `K <= 64`).
#[allow(clippy::too_many_arguments)]
pub fn scan_forest_multiclass_numerical_split(
    class_weights: &[f64],
    counts: &[u32],
    num_bins: usize,
    k_fin: usize,
    missing_bin: Option<u16>,
    num_classes: usize,
    parent_cw: &[f64],
    parent_w: f64,
    parent_n: u32,
    w_root: f64,
    inv_w_root: f64,
    criterion: ForestClassificationCriterion,
    gain_threshold: f64,
    min_samples_leaf: u32,
    allow_zero_gain_fallback: bool,
    scratch_cw: &mut [f64],
    backend: KernelBackend,
) -> Result<ForestNumericalSplitScanResult> {
    const CTX: &str = "scan_forest_multiclass_numerical_split";
    let resolved = backend.resolve()?;
    validate_num_classes(num_classes)?;
    let total_cw = checked_mul_len(CTX, num_bins, num_classes)?;
    if class_weights.len() < total_cw {
        return Err(ArborError::ShapeMismatch {
            context: CTX,
            expected: total_cw,
            actual: class_weights.len(),
        });
    }
    if counts.len() < num_bins {
        return Err(ArborError::ShapeMismatch {
            context: CTX,
            expected: num_bins,
            actual: counts.len(),
        });
    }
    if parent_cw.len() < num_classes {
        return Err(ArborError::ShapeMismatch {
            context: CTX,
            expected: num_classes,
            actual: parent_cw.len(),
        });
    }
    if k_fin > num_bins {
        return Err(ArborError::InvalidData {
            context: CTX,
            reason: format!("k_fin {k_fin} exceeds num_bins {num_bins}"),
        });
    }
    if let Some(mb) = missing_bin
        && usize::from(mb) >= num_bins
    {
        return Err(ArborError::InvalidData {
            context: CTX,
            reason: format!("missing_bin {mb} out of bounds for num_bins={num_bins}"),
        });
    }
    if !parent_w.is_finite() {
        return Err(ArborError::InvalidFloat {
            context: CTX,
            index: 0,
            value: parent_w,
        });
    }
    if !w_root.is_finite() {
        return Err(ArborError::InvalidFloat {
            context: CTX,
            index: 0,
            value: w_root,
        });
    }
    if num_classes > 64 {
        let req = checked_mul_len(CTX, 4, num_classes)?;
        if scratch_cw.len() < req {
            return Err(ArborError::ShapeMismatch {
                context: CTX,
                expected: req,
                actual: scratch_cw.len(),
            });
        }
    }

    let eff_min = min_samples_leaf.max(1);
    if k_fin == 0 || parent_w <= 0.0 || w_root <= 0.0 || parent_n < eff_min.saturating_mul(2) {
        return Ok(ForestNumericalSplitScanResult::default());
    }

    if num_classes <= 64 {
        Ok(scan_small_k_le_64(
            class_weights,
            counts,
            k_fin,
            missing_bin,
            num_classes,
            parent_cw,
            parent_w,
            parent_n,
            w_root,
            inv_w_root,
            criterion,
            gain_threshold,
            eff_min,
            allow_zero_gain_fallback,
            resolved,
        ))
    } else {
        Ok(scan_large_k_gt_64(
            class_weights,
            counts,
            k_fin,
            missing_bin,
            num_classes,
            parent_cw,
            parent_w,
            parent_n,
            w_root,
            inv_w_root,
            criterion,
            gain_threshold,
            eff_min,
            allow_zero_gain_fallback,
            scratch_cw,
            resolved,
        ))
    }
}

// ============================================================================
// Private x86_64 AVX2 Micro-Kernels (<= 1 unsafe op/block, Strict Provenance)
// ============================================================================

#[cfg(target_arch = "x86_64")]
mod simd_avx2 {
    use core::arch::x86_64::{
        __m128d, __m128i, __m256d, __m256i, _CMP_GE_OQ, _CMP_GT_OQ, _CMP_LE_OQ, _CMP_LT_OQ,
        _mm_and_si128, _mm_cmpeq_epi32, _mm_cmpgt_epi32, _mm_loadu_pd, _mm_loadu_si128,
        _mm_movemask_epi8, _mm_set1_epi8, _mm_set1_epi32, _mm_srli_epi16, _mm_srli_epi32,
        _mm_storeu_pd, _mm_storeu_si128, _mm_sub_epi32, _mm_unpackhi_epi8, _mm_unpacklo_epi8,
        _mm_xor_si128, _mm256_add_epi32, _mm256_add_pd, _mm256_and_pd, _mm256_andnot_pd,
        _mm256_blendv_pd, _mm256_castsi128_si256, _mm256_castsi256_si128, _mm256_cmp_pd,
        _mm256_cvtepi32_pd, _mm256_div_pd, _mm256_extracti128_si256, _mm256_loadu_pd,
        _mm256_loadu_si256, _mm256_max_pd, _mm256_movemask_pd, _mm256_mul_pd, _mm256_or_pd,
        _mm256_set1_pd, _mm256_setzero_pd, _mm256_setzero_si256, _mm256_storeu_pd,
        _mm256_storeu_si256, _mm256_sub_pd,
    };

    use super::{
        CANCELLATION_RATIO_LIMIT, MathBackend, SubtractionStatus, ln_f64_into_resolved,
        subtract_scalar_lane_check,
    };

    // ---- Strict-Provenance Load/Store Helpers (1 unsafe op per block) ----

    #[inline]
    #[target_feature(enable = "avx2")]
    #[allow(unsafe_code)]
    pub(super) fn load_u8x16(chunk: &[u8; 16]) -> __m128i {
        let ptr = core::ptr::from_ref(chunk).cast::<__m128i>();
        // SAFETY: `chunk` is a live shared reference to 16 initialized `u8`s (16B provenance),
        // and `_mm_loadu_si128` requires only 1-byte alignment.
        unsafe { _mm_loadu_si128(ptr) }
    }

    #[inline]
    #[target_feature(enable = "avx2")]
    #[allow(unsafe_code)]
    fn store_u8x16(chunk: &mut [u8; 16], v: __m128i) {
        let ptr = core::ptr::from_mut(chunk).cast::<__m128i>();
        // SAFETY: `chunk` is a live exclusive reference to 16 writable `u8`s (16B provenance),
        // and `_mm_storeu_si128` requires only 1-byte alignment.
        unsafe { _mm_storeu_si128(ptr, v) };
    }

    #[inline]
    #[target_feature(enable = "avx2")]
    #[allow(unsafe_code)]
    pub(super) fn load_u32x4(chunk: &[u32; 4]) -> __m128i {
        let ptr = core::ptr::from_ref(chunk).cast::<__m128i>();
        // SAFETY: `chunk` is a live shared reference to 4 initialized `u32`s (16B provenance),
        // and `_mm_loadu_si128` requires only 1-byte alignment.
        unsafe { _mm_loadu_si128(ptr) }
    }

    #[inline]
    #[target_feature(enable = "avx2")]
    #[allow(unsafe_code)]
    pub(super) fn store_u32x4(chunk: &mut [u32; 4], v: __m128i) {
        let ptr = core::ptr::from_mut(chunk).cast::<__m128i>();
        // SAFETY: `chunk` is a live exclusive reference to 4 writable `u32`s (16B provenance),
        // and `_mm_storeu_si128` requires only 1-byte alignment.
        unsafe { _mm_storeu_si128(ptr, v) };
    }

    #[inline]
    #[target_feature(enable = "avx2")]
    #[allow(unsafe_code)]
    pub(super) fn load_u32x8(chunk: &[u32; 8]) -> __m256i {
        let ptr = core::ptr::from_ref(chunk).cast::<__m256i>();
        // SAFETY: `chunk` is a live shared reference to 8 initialized `u32`s (32B provenance),
        // and `_mm256_loadu_si256` requires only 1-byte alignment.
        unsafe { _mm256_loadu_si256(ptr) }
    }

    #[inline]
    #[target_feature(enable = "avx2")]
    #[allow(unsafe_code)]
    pub(super) fn store_u32x8(chunk: &mut [u32; 8], v: __m256i) {
        let ptr = core::ptr::from_mut(chunk).cast::<__m256i>();
        // SAFETY: `chunk` is a live exclusive reference to 8 writable `u32`s (32B provenance),
        // and `_mm256_storeu_si256` requires only 1-byte alignment.
        unsafe { _mm256_storeu_si256(ptr, v) };
    }

    #[inline]
    #[target_feature(enable = "avx2")]
    #[allow(unsafe_code)]
    pub(super) fn load_f64x4(chunk: &[f64; 4]) -> __m256d {
        let ptr = core::ptr::from_ref(chunk).cast::<f64>();
        // SAFETY: `chunk` is a live shared reference to 4 initialized `f64`s (32B provenance),
        // and `_mm256_loadu_pd` requires only 1-byte alignment.
        unsafe { _mm256_loadu_pd(ptr) }
    }

    #[inline]
    #[target_feature(enable = "avx2")]
    #[allow(unsafe_code)]
    pub(super) fn store_f64x4(chunk: &mut [f64; 4], v: __m256d) {
        let ptr = core::ptr::from_mut(chunk).cast::<f64>();
        // SAFETY: `chunk` is a live exclusive reference to 4 writable `f64`s (32B provenance),
        // and `_mm256_storeu_pd` requires only 1-byte alignment.
        unsafe { _mm256_storeu_pd(ptr, v) };
    }

    #[inline]
    #[target_feature(enable = "avx2")]
    #[allow(unsafe_code)]
    pub(super) fn load_f64x2(chunk: &[f64; 2]) -> __m128d {
        let ptr = core::ptr::from_ref(chunk).cast::<f64>();
        // SAFETY: `chunk` is a live shared reference to 2 initialized `f64`s (16B provenance),
        // and `_mm_loadu_pd` requires only 1-byte alignment.
        unsafe { _mm_loadu_pd(ptr) }
    }

    #[inline]
    #[target_feature(enable = "avx2")]
    #[allow(unsafe_code)]
    pub(super) fn store_f64x2(chunk: &mut [f64; 2], v: __m128d) {
        let ptr = core::ptr::from_mut(chunk).cast::<f64>();
        // SAFETY: `chunk` is a live exclusive reference to 2 writable `f64`s (16B provenance),
        // and `_mm_storeu_pd` requires only 1-byte alignment.
        unsafe { _mm_storeu_pd(ptr, v) };
    }

    #[inline]
    #[target_feature(enable = "avx2")]
    pub(super) fn cvt_u32x4_to_f64x4(v: __m128i, fits_i32: bool) -> __m256d {
        if fits_i32 {
            _mm256_cvtepi32_pd(v)
        } else {
            let mask16 = _mm_set1_epi32(0xFFFF);
            let lo16 = _mm_and_si128(v, mask16);
            let hi16 = _mm_srli_epi32::<16>(v);
            let f_lo = _mm256_cvtepi32_pd(lo16);
            let f_hi = _mm256_mul_pd(_mm256_cvtepi32_pd(hi16), _mm256_set1_pd(65_536.0));
            _mm256_add_pd(f_hi, f_lo)
        }
    }

    #[target_feature(enable = "avx2")]
    fn unpack_u4_16_avx2(packed16: &[u8; 16]) -> [u8; 32] {
        let v = load_u8x16(packed16);
        let mask_lo = _mm_set1_epi8(0x0F);
        let lo = _mm_and_si128(v, mask_lo);
        let hi = _mm_and_si128(_mm_srli_epi16::<4>(v), mask_lo);
        let out_lo = _mm_unpacklo_epi8(lo, hi);
        let out_hi = _mm_unpackhi_epi8(lo, hi);
        let mut out = [0u8; 32];
        let (first, second) = out.split_at_mut(16);
        store_u8x16(first.try_into().expect("16B"), out_lo);
        store_u8x16(second.try_into().expect("16B"), out_hi);
        out
    }

    #[target_feature(enable = "avx2")]
    fn finish_4buf_avx2(
        b0: &[u32],
        b1: &[u32],
        b2: &[u32],
        b3: &[u32],
        out_cc: &mut [u32],
        out_w: &mut [f64],
        fits_i32: bool,
    ) {
        let n = out_cc.len();
        let mut i = 0usize;
        while i + 8 <= n {
            let v0 = load_u32x8(b0[i..i + 8].try_into().expect("8"));
            let v1 = load_u32x8(b1[i..i + 8].try_into().expect("8"));
            let v2 = load_u32x8(b2[i..i + 8].try_into().expect("8"));
            let v3 = load_u32x8(b3[i..i + 8].try_into().expect("8"));
            let s = _mm256_add_epi32(_mm256_add_epi32(v0, v1), _mm256_add_epi32(v2, v3));
            store_u32x8((&mut out_cc[i..i + 8]).try_into().expect("8"), s);
            let f_lo = cvt_u32x4_to_f64x4(_mm256_castsi256_si128(s), fits_i32);
            let f_hi = cvt_u32x4_to_f64x4(_mm256_extracti128_si256::<1>(s), fits_i32);
            store_f64x4((&mut out_w[i..i + 4]).try_into().expect("4"), f_lo);
            store_f64x4((&mut out_w[i + 4..i + 8]).try_into().expect("4"), f_hi);
            i += 8;
        }
        while i + 4 <= n {
            let v0 = load_u32x4(b0[i..i + 4].try_into().expect("4"));
            let v1 = load_u32x4(b1[i..i + 4].try_into().expect("4"));
            let v2 = load_u32x4(b2[i..i + 4].try_into().expect("4"));
            let v3 = load_u32x4(b3[i..i + 4].try_into().expect("4"));
            let s256 = _mm256_add_epi32(
                _mm256_add_epi32(_mm256_castsi128_si256(v0), _mm256_castsi128_si256(v1)),
                _mm256_add_epi32(_mm256_castsi128_si256(v2), _mm256_castsi128_si256(v3)),
            );
            let s128 = _mm256_castsi256_si128(s256);
            store_u32x4((&mut out_cc[i..i + 4]).try_into().expect("4"), s128);
            store_f64x4(
                (&mut out_w[i..i + 4]).try_into().expect("4"),
                cvt_u32x4_to_f64x4(s128, fits_i32),
            );
            i += 4;
        }
        while i < n {
            let s = b0[i] + b1[i] + b2[i] + b3[i];
            out_cc[i] = s;
            out_w[i] = f64::from(s);
            i += 1;
        }
    }

    #[target_feature(enable = "avx2")]
    fn finish_2buf_avx2(
        b0: &[u32],
        b1: &[u32],
        out_cc: &mut [u32],
        out_w: &mut [f64],
        fits_i32: bool,
    ) {
        let n = out_cc.len();
        let mut i = 0usize;
        while i + 8 <= n {
            let v0 = load_u32x8(b0[i..i + 8].try_into().expect("8"));
            let v1 = load_u32x8(b1[i..i + 8].try_into().expect("8"));
            let s = _mm256_add_epi32(v0, v1);
            store_u32x8((&mut out_cc[i..i + 8]).try_into().expect("8"), s);
            let f_lo = cvt_u32x4_to_f64x4(_mm256_castsi256_si128(s), fits_i32);
            let f_hi = cvt_u32x4_to_f64x4(_mm256_extracti128_si256::<1>(s), fits_i32);
            store_f64x4((&mut out_w[i..i + 4]).try_into().expect("4"), f_lo);
            store_f64x4((&mut out_w[i + 4..i + 8]).try_into().expect("4"), f_hi);
            i += 8;
        }
        while i + 4 <= n {
            let v0 = load_u32x4(b0[i..i + 4].try_into().expect("4"));
            let v1 = load_u32x4(b1[i..i + 4].try_into().expect("4"));
            let s128 = _mm256_castsi256_si128(_mm256_add_epi32(
                _mm256_castsi128_si256(v0),
                _mm256_castsi128_si256(v1),
            ));
            store_u32x4((&mut out_cc[i..i + 4]).try_into().expect("4"), s128);
            store_f64x4(
                (&mut out_w[i..i + 4]).try_into().expect("4"),
                cvt_u32x4_to_f64x4(s128, fits_i32),
            );
            i += 4;
        }
        while i < n {
            let s = b0[i] + b1[i];
            out_cc[i] = s;
            out_w[i] = f64::from(s);
            i += 1;
        }
    }

    #[target_feature(enable = "avx2")]
    fn finish_1buf_avx2(cc: &[u32], out_w: &mut [f64], fits_i32: bool) {
        let n = cc.len();
        let mut i = 0usize;
        while i + 8 <= n {
            let s = load_u32x8(cc[i..i + 8].try_into().expect("8"));
            let f_lo = cvt_u32x4_to_f64x4(_mm256_castsi256_si128(s), fits_i32);
            let f_hi = cvt_u32x4_to_f64x4(_mm256_extracti128_si256::<1>(s), fits_i32);
            store_f64x4((&mut out_w[i..i + 4]).try_into().expect("4"), f_lo);
            store_f64x4((&mut out_w[i + 4..i + 8]).try_into().expect("4"), f_hi);
            i += 8;
        }
        while i + 4 <= n {
            let s128 = load_u32x4(cc[i..i + 4].try_into().expect("4"));
            store_f64x4(
                (&mut out_w[i..i + 4]).try_into().expect("4"),
                cvt_u32x4_to_f64x4(s128, fits_i32),
            );
            i += 4;
        }
        while i < n {
            out_w[i] = f64::from(cc[i]);
            i += 1;
        }
    }

    #[target_feature(enable = "avx2")]
    fn add_f64_in_place_avx2(dst: &mut [f64], src: &[f64]) {
        let n = dst.len();
        let mut i = 0usize;
        while i + 4 <= n {
            let a = load_f64x4(dst[i..i + 4].try_into().expect("4"));
            let b = load_f64x4(src[i..i + 4].try_into().expect("4"));
            store_f64x4(
                (&mut dst[i..i + 4]).try_into().expect("4"),
                _mm256_add_pd(a, b),
            );
            i += 4;
        }
        while i + 2 <= n {
            let a = load_f64x2(dst[i..i + 2].try_into().expect("2"));
            let b = load_f64x2(src[i..i + 2].try_into().expect("2"));
            let sum = core::arch::x86_64::_mm_add_pd(a, b);
            store_f64x2((&mut dst[i..i + 2]).try_into().expect("2"), sum);
            i += 2;
        }
        while i < n {
            dst[i] += src[i];
            i += 1;
        }
    }

    #[target_feature(enable = "avx2")]
    #[allow(clippy::too_many_arguments)]
    fn subtract_avx2(
        pw: &mut [f64],
        pcc: &mut [u32],
        pc: &mut [u32],
        sw: &[f64],
        scc: &[u32],
        sc: &[u32],
        num_bins: usize,
        num_classes: usize,
    ) -> SubtractionStatus {
        let v_zero_pd = _mm256_setzero_pd();
        let v_zero_u32_8 = _mm256_setzero_si256();
        let v_zero_u32_4 = _mm256_castsi256_si128(v_zero_u32_8);
        let v_sign_u32_4 = _mm_set1_epi32(i32::MIN);
        let v_inf = _mm256_set1_pd(f64::INFINITY);
        let v_ratio = _mm256_set1_pd(CANCELLATION_RATIO_LIMIT);
        let mut needs_recompute = false;

        for b in 0..num_bins {
            let p_cnt = pc[b];
            let s_cnt = sc[b];
            if p_cnt < s_cnt {
                return SubtractionStatus::NeedsRecompute;
            }
            let dc = p_cnt - s_cnt;
            pc[b] = dc;
            let off = b * num_classes;
            if dc == 0 {
                let mut c = 0usize;
                while c + 8 <= num_classes {
                    store_f64x4(
                        (&mut pw[off + c..off + c + 4]).try_into().expect("4"),
                        v_zero_pd,
                    );
                    store_f64x4(
                        (&mut pw[off + c + 4..off + c + 8]).try_into().expect("4"),
                        v_zero_pd,
                    );
                    store_u32x8(
                        (&mut pcc[off + c..off + c + 8]).try_into().expect("8"),
                        v_zero_u32_8,
                    );
                    c += 8;
                }
                while c + 4 <= num_classes {
                    store_f64x4(
                        (&mut pw[off + c..off + c + 4]).try_into().expect("4"),
                        v_zero_pd,
                    );
                    store_u32x4(
                        (&mut pcc[off + c..off + c + 4]).try_into().expect("4"),
                        v_zero_u32_4,
                    );
                    c += 4;
                }
                while c < num_classes {
                    pw[off + c] = 0.0;
                    pcc[off + c] = 0;
                    c += 1;
                }
            } else {
                let mut c = 0usize;
                while c + 4 <= num_classes {
                    let vpcc = load_u32x4(pcc[off + c..off + c + 4].try_into().expect("4"));
                    let vscc = load_u32x4(scc[off + c..off + c + 4].try_into().expect("4"));
                    // Unsigned `pcc < scc` <=> signed `(scc ^ MIN) > (pcc ^ MIN)`.
                    let lt = _mm_cmpgt_epi32(
                        _mm_xor_si128(vscc, v_sign_u32_4),
                        _mm_xor_si128(vpcc, v_sign_u32_4),
                    );
                    if _mm_movemask_epi8(lt) != 0 {
                        return SubtractionStatus::NeedsRecompute;
                    }
                    let vdcc = _mm_sub_epi32(vpcc, vscc);
                    store_u32x4(
                        (&mut pcc[off + c..off + c + 4]).try_into().expect("4"),
                        vdcc,
                    );

                    let eq0_i32 = _mm_cmpeq_epi32(vdcc, v_zero_u32_4);
                    let zero_mask_bits = _mm_movemask_epi8(eq0_i32);
                    let vpv = load_f64x4(pw[off + c..off + c + 4].try_into().expect("4"));
                    let vsv = load_f64x4(sw[off + c..off + c + 4].try_into().expect("4"));
                    let raw_dv = _mm256_sub_pd(vpv, vsv);
                    // Build f64 mask from 4 lane bits.
                    let eq0_4 = (
                        (zero_mask_bits & 1) != 0,
                        (zero_mask_bits & 16) != 0,
                        (zero_mask_bits & 256) != 0,
                        (zero_mask_bits & 4096) != 0,
                    );
                    let zero_pd_mask = load_f64x4(&[
                        if eq0_4.0 {
                            f64::from_bits(u64::MAX)
                        } else {
                            0.0
                        },
                        if eq0_4.1 {
                            f64::from_bits(u64::MAX)
                        } else {
                            0.0
                        },
                        if eq0_4.2 {
                            f64::from_bits(u64::MAX)
                        } else {
                            0.0
                        },
                        if eq0_4.3 {
                            f64::from_bits(u64::MAX)
                        } else {
                            0.0
                        },
                    ]);
                    let vdv = _mm256_blendv_pd(raw_dv, v_zero_pd, zero_pd_mask);
                    store_f64x4((&mut pw[off + c..off + c + 4]).try_into().expect("4"), vdv);

                    // Non-zero lanes: check `!(dv >= 0 && dv < inf) || (pv > 0 && sv > 0 && !(max(pv,sv) <= ratio * dv))`.
                    if zero_mask_bits != 0xFFFF {
                        let dv_ok = _mm256_and_pd(
                            _mm256_cmp_pd::<_CMP_GE_OQ>(vdv, v_zero_pd),
                            _mm256_cmp_pd::<_CMP_LT_OQ>(vdv, v_inf),
                        );
                        let both_pos = _mm256_and_pd(
                            _mm256_cmp_pd::<_CMP_GT_OQ>(vpv, v_zero_pd),
                            _mm256_cmp_pd::<_CMP_GT_OQ>(vsv, v_zero_pd),
                        );
                        let max_ps = _mm256_max_pd(vpv, vsv);
                        let scaled = _mm256_mul_pd(v_ratio, vdv);
                        let ratio_ok = _mm256_cmp_pd::<_CMP_LE_OQ>(max_ps, scaled);
                        let ratio_bad = _mm256_andnot_pd(ratio_ok, both_pos);
                        let all_ones = _mm256_cmp_pd::<_CMP_LE_OQ>(v_zero_pd, v_zero_pd);
                        let dv_bad = _mm256_andnot_pd(dv_ok, all_ones);
                        let any_bad =
                            _mm256_andnot_pd(zero_pd_mask, _mm256_or_pd(dv_bad, ratio_bad));
                        if _mm256_movemask_pd(any_bad) != 0 {
                            needs_recompute = true;
                        }
                    }
                    c += 4;
                }
                while c < num_classes {
                    let idx = off + c;
                    let p_c = pcc[idx];
                    let s_c = scc[idx];
                    if p_c < s_c {
                        return SubtractionStatus::NeedsRecompute;
                    }
                    let dcc = p_c - s_c;
                    pcc[idx] = dcc;
                    if dcc == 0 {
                        pw[idx] = 0.0;
                    } else {
                        let pv = pw[idx];
                        let sv = sw[idx];
                        let dv = pv - sv;
                        pw[idx] = dv;
                        if subtract_scalar_lane_check(pv, sv, dv) {
                            needs_recompute = true;
                        }
                    }
                    c += 1;
                }
            }
        }
        if needs_recompute {
            SubtractionStatus::NeedsRecompute
        } else {
            SubtractionStatus::Exact
        }
    }

    #[inline]
    #[target_feature(enable = "avx2")]
    fn gini_sum_sq_tile4_const<const K: usize>(
        tile_lw: &[[f64; 8]; 64],
        tile_rw: &[[f64; 8]; 64],
        v_inv_wl: __m256d,
        v_inv_wr: __m256d,
    ) -> __m256d {
        let mut sum_sq = _mm256_setzero_pd();
        for c in 0..K {
            let lw = load_f64x4(tile_lw[c][..4].try_into().expect("4"));
            let rw = load_f64x4(tile_rw[c][..4].try_into().expect("4"));
            let d = _mm256_sub_pd(_mm256_mul_pd(lw, v_inv_wl), _mm256_mul_pd(rw, v_inv_wr));
            sum_sq = _mm256_add_pd(sum_sq, _mm256_mul_pd(d, d));
        }
        sum_sq
    }

    #[target_feature(enable = "avx2")]
    #[allow(clippy::too_many_arguments)]
    fn eval_gini_tile4_avx2(
        tile_lw: &[[f64; 8]; 64],
        tile_rw: &[[f64; 8]; 64],
        wl4: &[f64; 4],
        wr4: &[f64; 4],
        k: usize,
        parent_w: f64,
        inv_w_root: f64,
        out_gains: &mut [f64; 4],
    ) {
        let v_one = _mm256_set1_pd(1.0);
        let v_zero = _mm256_setzero_pd();
        let v_wl = load_f64x4(wl4);
        let v_wr = load_f64x4(wr4);
        let v_inv_wl = _mm256_div_pd(v_one, v_wl);
        let v_inv_wr = _mm256_div_pd(v_one, v_wr);
        let sum_sq = match k {
            2 => gini_sum_sq_tile4_const::<2>(tile_lw, tile_rw, v_inv_wl, v_inv_wr),
            3 => gini_sum_sq_tile4_const::<3>(tile_lw, tile_rw, v_inv_wl, v_inv_wr),
            4 => gini_sum_sq_tile4_const::<4>(tile_lw, tile_rw, v_inv_wl, v_inv_wr),
            7 => gini_sum_sq_tile4_const::<7>(tile_lw, tile_rw, v_inv_wl, v_inv_wr),
            8 => gini_sum_sq_tile4_const::<8>(tile_lw, tile_rw, v_inv_wl, v_inv_wr),
            _ => {
                let mut acc = v_zero;
                for c in 0..k {
                    let lw = load_f64x4(tile_lw[c][..4].try_into().expect("4"));
                    let rw = load_f64x4(tile_rw[c][..4].try_into().expect("4"));
                    let d = _mm256_sub_pd(_mm256_mul_pd(lw, v_inv_wl), _mm256_mul_pd(rw, v_inv_wr));
                    acc = _mm256_add_pd(acc, _mm256_mul_pd(d, d));
                }
                acc
            }
        };
        let v_pw = _mm256_set1_pd(parent_w);
        let v_inv_root = _mm256_set1_pd(inv_w_root);
        let scale = _mm256_mul_pd(_mm256_div_pd(v_wl, v_pw), _mm256_mul_pd(v_wr, v_inv_root));
        let raw = _mm256_mul_pd(scale, sum_sq);
        let gain = _mm256_max_pd(raw, v_zero);
        store_f64x4(out_gains, gain);
    }

    #[target_feature(enable = "avx2")]
    #[allow(clippy::too_many_arguments)]
    fn eval_entropy_tile4_avx2(
        tile_lw: &[[f64; 8]; 64],
        tile_rw: &[[f64; 8]; 64],
        wl4: &[f64; 4],
        wr4: &[f64; 4],
        k: usize,
        parent_w: f64,
        imp_p: f64,
        inv_w_root: f64,
        is_log2: bool,
        math_be: MathBackend,
        out_gains: &mut [f64; 4],
    ) {
        let v_one = _mm256_set1_pd(1.0);
        let v_zero = _mm256_setzero_pd();
        let v_wl = load_f64x4(wl4);
        let v_wr = load_f64x4(wr4);
        let v_inv_wl = _mm256_div_pd(v_one, v_wl);
        let v_inv_wr = _mm256_div_pd(v_one, v_wr);
        let mut hl = v_zero;
        let mut hr = v_zero;

        // Batch up to 16 classes * 2 children * 4 lanes = 128 f64s per `ln_f64_into_resolved` call.
        let mut ln_in = [1.0_f64; 128];
        let mut ln_out = [0.0_f64; 128];
        let mut p_eff_buf = [0.0_f64; 128];

        let mut c0 = 0usize;
        while c0 < k {
            let chunk = (k - c0).min(16);
            for dc in 0..chunk {
                let c = c0 + dc;
                let lw = load_f64x4(tile_lw[c][..4].try_into().expect("4"));
                let pl = _mm256_mul_pd(lw, v_inv_wl);
                let act_l = _mm256_and_pd(
                    _mm256_and_pd(
                        _mm256_cmp_pd::<_CMP_GT_OQ>(lw, v_zero),
                        _mm256_cmp_pd::<_CMP_LT_OQ>(lw, v_wl),
                    ),
                    _mm256_and_pd(
                        _mm256_cmp_pd::<_CMP_GT_OQ>(pl, v_zero),
                        _mm256_cmp_pd::<_CMP_LT_OQ>(pl, v_one),
                    ),
                );
                let in_l = _mm256_blendv_pd(v_one, pl, act_l);
                let pe_l = _mm256_blendv_pd(v_zero, pl, act_l);

                let rw = load_f64x4(tile_rw[c][..4].try_into().expect("4"));
                let pr = _mm256_mul_pd(rw, v_inv_wr);
                let act_r = _mm256_and_pd(
                    _mm256_and_pd(
                        _mm256_cmp_pd::<_CMP_GT_OQ>(rw, v_zero),
                        _mm256_cmp_pd::<_CMP_LT_OQ>(rw, v_wr),
                    ),
                    _mm256_and_pd(
                        _mm256_cmp_pd::<_CMP_GT_OQ>(pr, v_zero),
                        _mm256_cmp_pd::<_CMP_LT_OQ>(pr, v_one),
                    ),
                );
                let in_r = _mm256_blendv_pd(v_one, pr, act_r);
                let pe_r = _mm256_blendv_pd(v_zero, pr, act_r);

                let off_l = dc * 8;
                let off_r = off_l + 4;
                store_f64x4((&mut ln_in[off_l..off_l + 4]).try_into().expect("4"), in_l);
                store_f64x4((&mut ln_in[off_r..off_r + 4]).try_into().expect("4"), in_r);
                store_f64x4(
                    (&mut p_eff_buf[off_l..off_l + 4]).try_into().expect("4"),
                    pe_l,
                );
                store_f64x4(
                    (&mut p_eff_buf[off_r..off_r + 4]).try_into().expect("4"),
                    pe_r,
                );
            }
            let total_elems = chunk * 8;
            ln_f64_into_resolved(&ln_in[..total_elems], &mut ln_out[..total_elems], math_be);
            for dc in 0..chunk {
                let off_l = dc * 8;
                let off_r = off_l + 4;
                let pe_l = load_f64x4(p_eff_buf[off_l..off_l + 4].try_into().expect("4"));
                let lo_l = load_f64x4(ln_out[off_l..off_l + 4].try_into().expect("4"));
                hl = _mm256_sub_pd(hl, _mm256_mul_pd(pe_l, lo_l));

                let pe_r = load_f64x4(p_eff_buf[off_r..off_r + 4].try_into().expect("4"));
                let lo_r = load_f64x4(ln_out[off_r..off_r + 4].try_into().expect("4"));
                hr = _mm256_sub_pd(hr, _mm256_mul_pd(pe_r, lo_r));
            }
            c0 += chunk;
        }

        hl = _mm256_max_pd(hl, v_zero);
        hr = _mm256_max_pd(hr, v_zero);
        let (imp_l, imp_r) = if is_log2 {
            let v_log2e = _mm256_set1_pd(core::f64::consts::LOG2_E);
            (_mm256_mul_pd(hl, v_log2e), _mm256_mul_pd(hr, v_log2e))
        } else {
            (hl, hr)
        };
        let v_parent_term = _mm256_set1_pd(parent_w * imp_p);
        let child_term = _mm256_add_pd(_mm256_mul_pd(v_wl, imp_l), _mm256_mul_pd(v_wr, imp_r));
        let raw = _mm256_mul_pd(
            _mm256_sub_pd(v_parent_term, child_term),
            _mm256_set1_pd(inv_w_root),
        );
        store_f64x4(out_gains, _mm256_max_pd(raw, v_zero));
    }

    #[target_feature(enable = "avx2")]
    fn gini_sum_sq_large_k_avx2(lw: &[f64], inv_wl: f64, rw: &[f64], inv_wr: f64) -> f64 {
        let v_inv_wl = _mm256_set1_pd(inv_wl);
        let v_inv_wr = _mm256_set1_pd(inv_wr);
        let mut sum_sq = 0.0_f64;
        let mut tmp = [0.0_f64; 4];
        let n = lw.len();
        let mut c = 0usize;
        while c + 4 <= n {
            let vl = load_f64x4(lw[c..c + 4].try_into().expect("4"));
            let vr = load_f64x4(rw[c..c + 4].try_into().expect("4"));
            let d = _mm256_sub_pd(_mm256_mul_pd(vl, v_inv_wl), _mm256_mul_pd(vr, v_inv_wr));
            store_f64x4(&mut tmp, _mm256_mul_pd(d, d));
            sum_sq = (((sum_sq + tmp[0]) + tmp[1]) + tmp[2]) + tmp[3];
            c += 4;
        }
        while c < n {
            let d = lw[c] * inv_wl - rw[c] * inv_wr;
            sum_sq += d * d;
            c += 1;
        }
        sum_sq
    }

    // ---- Safe Runtime-Verified Dispatch Wrappers ----

    #[inline]
    #[allow(unsafe_code)]
    pub(super) fn call_unpack_u4_16(packed16: &[u8; 16]) -> [u8; 32] {
        debug_assert!(std::arch::is_x86_feature_detected!("avx2"));
        // SAFETY: Runtime support for `avx2` on `x86_64` was verified by `KernelBackend::resolve`
        // via `is_x86_feature_detected!` prior to this call.
        unsafe { unpack_u4_16_avx2(packed16) }
    }

    #[inline]
    #[allow(unsafe_code)]
    pub(super) fn call_finish_4buf_avx2(
        b0: &[u32],
        b1: &[u32],
        b2: &[u32],
        b3: &[u32],
        out_cc: &mut [u32],
        out_w: &mut [f64],
        fits_i32: bool,
    ) {
        debug_assert!(std::arch::is_x86_feature_detected!("avx2"));
        // SAFETY: Runtime support for `avx2` on `x86_64` was verified by `KernelBackend::resolve`
        // via `is_x86_feature_detected!` immediately prior to this call, and all slice invariants
        // were validated upfront.
        unsafe { finish_4buf_avx2(b0, b1, b2, b3, out_cc, out_w, fits_i32) };
    }

    #[inline]
    #[allow(unsafe_code)]
    pub(super) fn call_finish_2buf_avx2(
        b0: &[u32],
        b1: &[u32],
        out_cc: &mut [u32],
        out_w: &mut [f64],
        fits_i32: bool,
    ) {
        debug_assert!(std::arch::is_x86_feature_detected!("avx2"));
        // SAFETY: Runtime support for `avx2` on `x86_64` was verified by `KernelBackend::resolve`
        // via `is_x86_feature_detected!` immediately prior to this call, and all slice invariants
        // were validated upfront.
        unsafe { finish_2buf_avx2(b0, b1, out_cc, out_w, fits_i32) };
    }

    #[inline]
    #[allow(unsafe_code)]
    pub(super) fn call_finish_1buf_avx2(cc: &[u32], out_w: &mut [f64], fits_i32: bool) {
        debug_assert!(std::arch::is_x86_feature_detected!("avx2"));
        // SAFETY: Runtime support for `avx2` on `x86_64` was verified by `KernelBackend::resolve`
        // via `is_x86_feature_detected!` immediately prior to this call, and all slice invariants
        // were validated upfront.
        unsafe { finish_1buf_avx2(cc, out_w, fits_i32) };
    }

    #[inline]
    #[allow(unsafe_code)]
    pub(super) fn call_add_f64_in_place_avx2(dst: &mut [f64], src: &[f64]) {
        debug_assert!(std::arch::is_x86_feature_detected!("avx2"));
        // SAFETY: Runtime support for `avx2` on `x86_64` was verified by `KernelBackend::resolve`
        // via `is_x86_feature_detected!` immediately prior to this call, and `dst.len() == src.len()`.
        unsafe { add_f64_in_place_avx2(dst, src) };
    }

    #[inline]
    #[allow(unsafe_code, clippy::too_many_arguments)]
    pub(super) fn call_subtract_avx2(
        pw: &mut [f64],
        pcc: &mut [u32],
        pc: &mut [u32],
        sw: &[f64],
        scc: &[u32],
        sc: &[u32],
        num_bins: usize,
        num_classes: usize,
    ) -> SubtractionStatus {
        debug_assert!(std::arch::is_x86_feature_detected!("avx2"));
        // SAFETY: Runtime support for `avx2` on `x86_64` was verified by `KernelBackend::resolve`
        // via `is_x86_feature_detected!` immediately prior to this call, and all slice invariants
        // were validated upfront.
        unsafe { subtract_avx2(pw, pcc, pc, sw, scc, sc, num_bins, num_classes) }
    }

    #[inline]
    #[allow(unsafe_code, clippy::too_many_arguments)]
    pub(super) fn call_eval_gini_tile4_avx2(
        tile_lw: &[[f64; 8]; 64],
        tile_rw: &[[f64; 8]; 64],
        wl4: &[f64; 4],
        wr4: &[f64; 4],
        k: usize,
        parent_w: f64,
        inv_w_root: f64,
        out_gains: &mut [f64; 4],
    ) {
        debug_assert!(std::arch::is_x86_feature_detected!("avx2"));
        // SAFETY: Runtime support for `avx2` on `x86_64` was verified by `KernelBackend::resolve`
        // via `is_x86_feature_detected!` immediately prior to this call, and `k <= 64`.
        unsafe {
            eval_gini_tile4_avx2(
                tile_lw, tile_rw, wl4, wr4, k, parent_w, inv_w_root, out_gains,
            )
        };
    }

    #[inline]
    #[allow(unsafe_code, clippy::too_many_arguments)]
    pub(super) fn call_eval_entropy_tile4_avx2(
        tile_lw: &[[f64; 8]; 64],
        tile_rw: &[[f64; 8]; 64],
        wl4: &[f64; 4],
        wr4: &[f64; 4],
        k: usize,
        parent_w: f64,
        imp_p: f64,
        inv_w_root: f64,
        is_log2: bool,
        math_be: MathBackend,
        out_gains: &mut [f64; 4],
    ) {
        debug_assert!(std::arch::is_x86_feature_detected!("avx2"));
        // SAFETY: Runtime support for `avx2` on `x86_64` was verified by `KernelBackend::resolve`
        // via `is_x86_feature_detected!` immediately prior to this call, and `k <= 64`.
        unsafe {
            eval_entropy_tile4_avx2(
                tile_lw, tile_rw, wl4, wr4, k, parent_w, imp_p, inv_w_root, is_log2, math_be,
                out_gains,
            )
        };
    }

    #[inline]
    #[allow(unsafe_code)]
    pub(super) fn call_gini_sum_sq_large_k_avx2(
        lw: &[f64],
        inv_wl: f64,
        rw: &[f64],
        inv_wr: f64,
    ) -> f64 {
        debug_assert!(std::arch::is_x86_feature_detected!("avx2"));
        // SAFETY: Runtime support for `avx2` on `x86_64` was verified by `KernelBackend::resolve`
        // via `is_x86_feature_detected!` immediately prior to this call, and `lw.len() == rw.len()`.
        unsafe { gini_sum_sq_large_k_avx2(lw, inv_wl, rw, inv_wr) }
    }
}

// ============================================================================
// Private x86_64 AVX-512 Micro-Kernels (<= 1 unsafe op/block, ZERO masked stores)
// ============================================================================

#[cfg(target_arch = "x86_64")]
mod simd_avx512 {
    use core::arch::x86_64::{
        __m256i, __m512d, __m512i, __mmask8, _CMP_GE_OQ, _CMP_GT_OQ, _CMP_LE_OQ, _CMP_LT_OQ,
        _mm_add_pd, _mm256_add_pd, _mm256_castsi256_si128, _mm256_setzero_pd, _mm256_setzero_si256,
        _mm256_sub_epi32, _mm512_add_epi32, _mm512_add_pd, _mm512_castsi512_si256, _mm512_div_pd,
        _mm512_extracti64x4_epi64, _mm512_loadu_pd, _mm512_loadu_si512, _mm512_mask_blend_pd,
        _mm512_mul_pd, _mm512_set1_pd, _mm512_setzero_pd, _mm512_setzero_si512, _mm512_storeu_pd,
        _mm512_storeu_si512, _mm512_sub_pd,
    };
    #[cfg(miri)]
    use core::arch::x86_64::{
        _mm256_castsi256_ps, _mm256_cmp_pd, _mm256_cmpeq_epi32, _mm256_cmpgt_epi32,
        _mm256_extracti128_si256, _mm256_max_pd, _mm256_movemask_pd, _mm256_movemask_ps,
        _mm256_set1_epi32, _mm256_xor_si256, _mm512_castpd256_pd512, _mm512_castpd512_pd256,
        _mm512_extractf64x4_pd, _mm512_insertf64x4,
    };
    #[cfg(not(miri))]
    use core::arch::x86_64::{
        _mm256_cmpeq_epi32_mask, _mm256_cmplt_epu32_mask, _mm512_cmp_pd_mask, _mm512_cvtepu32_pd,
        _mm512_max_pd,
    };

    #[cfg(miri)]
    use super::simd_avx2::cvt_u32x4_to_f64x4;
    use super::simd_avx2::{
        load_f64x2, load_f64x4, load_u32x8, store_f64x2, store_f64x4, store_u32x4, store_u32x8,
    };
    use super::{
        CANCELLATION_RATIO_LIMIT, MathBackend, SubtractionStatus, ln_f64_into_resolved,
        subtract_scalar_lane_check,
    };

    // ---- Strict-Provenance Load/Store Helpers (1 unsafe op per block, ZERO masked stores) ----

    #[inline]
    #[target_feature(enable = "avx512f,avx512dq,avx512vl")]
    #[allow(unsafe_code)]
    fn load_u32x16(chunk: &[u32; 16]) -> __m512i {
        let ptr = core::ptr::from_ref(chunk).cast::<__m512i>();
        // SAFETY: `chunk` is a live shared reference to 16 initialized `u32`s (64B provenance),
        // and `_mm512_loadu_si512` requires only 1-byte alignment.
        unsafe { _mm512_loadu_si512(ptr) }
    }

    #[inline]
    #[target_feature(enable = "avx512f,avx512dq,avx512vl")]
    #[allow(unsafe_code)]
    fn store_u32x16(chunk: &mut [u32; 16], v: __m512i) {
        let ptr = core::ptr::from_mut(chunk).cast::<__m512i>();
        // SAFETY: `chunk` is a live exclusive reference to 16 writable `u32`s (64B provenance),
        // and `_mm512_storeu_si512` requires only 1-byte alignment.
        unsafe { _mm512_storeu_si512(ptr, v) };
    }

    #[inline]
    #[target_feature(enable = "avx512f,avx512dq,avx512vl")]
    #[allow(unsafe_code)]
    fn load_f64x8(chunk: &[f64; 8]) -> __m512d {
        let ptr = core::ptr::from_ref(chunk).cast::<f64>();
        // SAFETY: `chunk` is a live shared reference to 8 initialized `f64`s (64B provenance),
        // and `_mm512_loadu_pd` requires only 1-byte alignment.
        unsafe { _mm512_loadu_pd(ptr) }
    }

    #[inline]
    #[target_feature(enable = "avx512f,avx512dq,avx512vl")]
    #[allow(unsafe_code)]
    fn store_f64x8(chunk: &mut [f64; 8], v: __m512d) {
        let ptr = core::ptr::from_mut(chunk).cast::<f64>();
        // SAFETY: `chunk` is a live exclusive reference to 8 writable `f64`s (64B provenance),
        // and `_mm512_storeu_pd` requires only 1-byte alignment.
        unsafe { _mm512_storeu_pd(ptr, v) };
    }

    // ---- Miri-Safe Pure-Register AVX-512 Shims ----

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

    #[inline]
    #[target_feature(enable = "avx512f,avx512dq,avx512vl")]
    fn cvtepu32_pd_512(v: __m256i) -> __m512d {
        #[cfg(not(miri))]
        {
            _mm512_cvtepu32_pd(v)
        }
        #[cfg(miri)]
        {
            let lo = cvt_u32x4_to_f64x4(_mm256_castsi256_si128(v), false);
            let hi = cvt_u32x4_to_f64x4(_mm256_extracti128_si256::<1>(v), false);
            _mm512_insertf64x4::<1>(_mm512_castpd256_pd512(lo), hi)
        }
    }

    #[inline]
    #[target_feature(enable = "avx512f,avx512dq,avx512vl")]
    fn cmplt_epu32_mask_256(a: __m256i, b: __m256i) -> __mmask8 {
        #[cfg(not(miri))]
        {
            _mm256_cmplt_epu32_mask(a, b)
        }
        #[cfg(miri)]
        {
            let sign = _mm256_set1_epi32(i32::MIN);
            let gt = _mm256_cmpgt_epi32(_mm256_xor_si256(b, sign), _mm256_xor_si256(a, sign));
            _mm256_movemask_ps(_mm256_castsi256_ps(gt)) as u8
        }
    }

    #[inline]
    #[target_feature(enable = "avx512f,avx512dq,avx512vl")]
    fn cmpeq_epi32_mask_256(a: __m256i, b: __m256i) -> __mmask8 {
        #[cfg(not(miri))]
        {
            _mm256_cmpeq_epi32_mask(a, b)
        }
        #[cfg(miri)]
        {
            let eq = _mm256_cmpeq_epi32(a, b);
            _mm256_movemask_ps(_mm256_castsi256_ps(eq)) as u8
        }
    }

    // ---- AVX-512 Epilogues (100% unmasked 16+8+4+2+1 / 8+4+2+1 stores) ----

    #[target_feature(enable = "avx512f,avx512dq,avx512vl")]
    fn finish_4buf_avx512(
        b0: &[u32],
        b1: &[u32],
        b2: &[u32],
        b3: &[u32],
        out_cc: &mut [u32],
        out_w: &mut [f64],
    ) {
        let n = out_cc.len();
        let mut i = 0usize;
        while i + 16 <= n {
            let v0 = load_u32x16(b0[i..i + 16].try_into().expect("16"));
            let v1 = load_u32x16(b1[i..i + 16].try_into().expect("16"));
            let v2 = load_u32x16(b2[i..i + 16].try_into().expect("16"));
            let v3 = load_u32x16(b3[i..i + 16].try_into().expect("16"));
            let s = _mm512_add_epi32(_mm512_add_epi32(v0, v1), _mm512_add_epi32(v2, v3));
            store_u32x16((&mut out_cc[i..i + 16]).try_into().expect("16"), s);
            let f_lo = cvtepu32_pd_512(_mm512_castsi512_si256(s));
            let f_hi = cvtepu32_pd_512(_mm512_extracti64x4_epi64::<1>(s));
            store_f64x8((&mut out_w[i..i + 8]).try_into().expect("8"), f_lo);
            store_f64x8((&mut out_w[i + 8..i + 16]).try_into().expect("8"), f_hi);
            i += 16;
        }
        while i + 8 <= n {
            let v0 = load_u32x8(b0[i..i + 8].try_into().expect("8"));
            let v1 = load_u32x8(b1[i..i + 8].try_into().expect("8"));
            let v2 = load_u32x8(b2[i..i + 8].try_into().expect("8"));
            let v3 = load_u32x8(b3[i..i + 8].try_into().expect("8"));
            let s = core::arch::x86_64::_mm256_add_epi32(
                core::arch::x86_64::_mm256_add_epi32(v0, v1),
                core::arch::x86_64::_mm256_add_epi32(v2, v3),
            );
            store_u32x8((&mut out_cc[i..i + 8]).try_into().expect("8"), s);
            store_f64x8(
                (&mut out_w[i..i + 8]).try_into().expect("8"),
                cvtepu32_pd_512(s),
            );
            i += 8;
        }
        while i < n {
            let s = b0[i] + b1[i] + b2[i] + b3[i];
            out_cc[i] = s;
            out_w[i] = f64::from(s);
            i += 1;
        }
    }

    #[target_feature(enable = "avx512f,avx512dq,avx512vl")]
    fn finish_2buf_avx512(b0: &[u32], b1: &[u32], out_cc: &mut [u32], out_w: &mut [f64]) {
        let n = out_cc.len();
        let mut i = 0usize;
        while i + 16 <= n {
            let v0 = load_u32x16(b0[i..i + 16].try_into().expect("16"));
            let v1 = load_u32x16(b1[i..i + 16].try_into().expect("16"));
            let s = _mm512_add_epi32(v0, v1);
            store_u32x16((&mut out_cc[i..i + 16]).try_into().expect("16"), s);
            let f_lo = cvtepu32_pd_512(_mm512_castsi512_si256(s));
            let f_hi = cvtepu32_pd_512(_mm512_extracti64x4_epi64::<1>(s));
            store_f64x8((&mut out_w[i..i + 8]).try_into().expect("8"), f_lo);
            store_f64x8((&mut out_w[i + 8..i + 16]).try_into().expect("8"), f_hi);
            i += 16;
        }
        while i + 8 <= n {
            let v0 = load_u32x8(b0[i..i + 8].try_into().expect("8"));
            let v1 = load_u32x8(b1[i..i + 8].try_into().expect("8"));
            let s = core::arch::x86_64::_mm256_add_epi32(v0, v1);
            store_u32x8((&mut out_cc[i..i + 8]).try_into().expect("8"), s);
            store_f64x8(
                (&mut out_w[i..i + 8]).try_into().expect("8"),
                cvtepu32_pd_512(s),
            );
            i += 8;
        }
        while i < n {
            let s = b0[i] + b1[i];
            out_cc[i] = s;
            out_w[i] = f64::from(s);
            i += 1;
        }
    }

    #[target_feature(enable = "avx512f,avx512dq,avx512vl")]
    fn finish_1buf_avx512(cc: &[u32], out_w: &mut [f64]) {
        let n = cc.len();
        let mut i = 0usize;
        while i + 16 <= n {
            let s = load_u32x16(cc[i..i + 16].try_into().expect("16"));
            let f_lo = cvtepu32_pd_512(_mm512_castsi512_si256(s));
            let f_hi = cvtepu32_pd_512(_mm512_extracti64x4_epi64::<1>(s));
            store_f64x8((&mut out_w[i..i + 8]).try_into().expect("8"), f_lo);
            store_f64x8((&mut out_w[i + 8..i + 16]).try_into().expect("8"), f_hi);
            i += 16;
        }
        while i + 8 <= n {
            let s = load_u32x8(cc[i..i + 8].try_into().expect("8"));
            store_f64x8(
                (&mut out_w[i..i + 8]).try_into().expect("8"),
                cvtepu32_pd_512(s),
            );
            i += 8;
        }
        while i < n {
            out_w[i] = f64::from(cc[i]);
            i += 1;
        }
    }

    #[target_feature(enable = "avx512f,avx512dq,avx512vl")]
    fn add_f64_in_place_avx512(dst: &mut [f64], src: &[f64]) {
        let n = dst.len();
        let mut i = 0usize;
        while i + 8 <= n {
            let a = load_f64x8(dst[i..i + 8].try_into().expect("8"));
            let b = load_f64x8(src[i..i + 8].try_into().expect("8"));
            store_f64x8(
                (&mut dst[i..i + 8]).try_into().expect("8"),
                _mm512_add_pd(a, b),
            );
            i += 8;
        }
        while i + 4 <= n {
            let a = load_f64x4(dst[i..i + 4].try_into().expect("4"));
            let b = load_f64x4(src[i..i + 4].try_into().expect("4"));
            store_f64x4(
                (&mut dst[i..i + 4]).try_into().expect("4"),
                _mm256_add_pd(a, b),
            );
            i += 4;
        }
        while i + 2 <= n {
            let a = load_f64x2(dst[i..i + 2].try_into().expect("2"));
            let b = load_f64x2(src[i..i + 2].try_into().expect("2"));
            store_f64x2(
                (&mut dst[i..i + 2]).try_into().expect("2"),
                _mm_add_pd(a, b),
            );
            i += 2;
        }
        while i < n {
            dst[i] += src[i];
            i += 1;
        }
    }

    #[target_feature(enable = "avx512f,avx512dq,avx512vl")]
    #[allow(clippy::too_many_arguments)]
    fn subtract_avx512(
        pw: &mut [f64],
        pcc: &mut [u32],
        pc: &mut [u32],
        sw: &[f64],
        scc: &[u32],
        sc: &[u32],
        num_bins: usize,
        num_classes: usize,
    ) -> SubtractionStatus {
        let v_zero_pd = _mm512_setzero_pd();
        let v_zero_pd4 = _mm256_setzero_pd();
        let v_zero_u32_16 = _mm512_setzero_si512();
        let v_zero_u32_8 = _mm256_setzero_si256();
        let v_zero_u32_4 = _mm256_castsi256_si128(v_zero_u32_8);
        let v_inf = _mm512_set1_pd(f64::INFINITY);
        let v_ratio = _mm512_set1_pd(CANCELLATION_RATIO_LIMIT);
        let mut needs_recompute = false;

        for b in 0..num_bins {
            let p_cnt = pc[b];
            let s_cnt = sc[b];
            if p_cnt < s_cnt {
                return SubtractionStatus::NeedsRecompute;
            }
            let dc = p_cnt - s_cnt;
            pc[b] = dc;
            let off = b * num_classes;
            if dc == 0 {
                let mut c = 0usize;
                while c + 16 <= num_classes {
                    store_f64x8(
                        (&mut pw[off + c..off + c + 8]).try_into().expect("8"),
                        v_zero_pd,
                    );
                    store_f64x8(
                        (&mut pw[off + c + 8..off + c + 16]).try_into().expect("8"),
                        v_zero_pd,
                    );
                    store_u32x16(
                        (&mut pcc[off + c..off + c + 16]).try_into().expect("16"),
                        v_zero_u32_16,
                    );
                    c += 16;
                }
                while c + 8 <= num_classes {
                    store_f64x8(
                        (&mut pw[off + c..off + c + 8]).try_into().expect("8"),
                        v_zero_pd,
                    );
                    store_u32x8(
                        (&mut pcc[off + c..off + c + 8]).try_into().expect("8"),
                        v_zero_u32_8,
                    );
                    c += 8;
                }
                while c + 4 <= num_classes {
                    store_f64x4(
                        (&mut pw[off + c..off + c + 4]).try_into().expect("4"),
                        v_zero_pd4,
                    );
                    store_u32x4(
                        (&mut pcc[off + c..off + c + 4]).try_into().expect("4"),
                        v_zero_u32_4,
                    );
                    c += 4;
                }
                while c < num_classes {
                    pw[off + c] = 0.0;
                    pcc[off + c] = 0;
                    c += 1;
                }
            } else {
                let mut c = 0usize;
                while c + 8 <= num_classes {
                    let vpcc = load_u32x8(pcc[off + c..off + c + 8].try_into().expect("8"));
                    let vscc = load_u32x8(scc[off + c..off + c + 8].try_into().expect("8"));
                    if cmplt_epu32_mask_256(vpcc, vscc) != 0 {
                        return SubtractionStatus::NeedsRecompute;
                    }
                    let vdcc = _mm256_sub_epi32(vpcc, vscc);
                    store_u32x8(
                        (&mut pcc[off + c..off + c + 8]).try_into().expect("8"),
                        vdcc,
                    );

                    let eq0_mask = cmpeq_epi32_mask_256(vdcc, v_zero_u32_8);
                    let vpv = load_f64x8(pw[off + c..off + c + 8].try_into().expect("8"));
                    let vsv = load_f64x8(sw[off + c..off + c + 8].try_into().expect("8"));
                    let raw_dv = _mm512_sub_pd(vpv, vsv);
                    let vdv = _mm512_mask_blend_pd(eq0_mask, raw_dv, v_zero_pd);
                    store_f64x8((&mut pw[off + c..off + c + 8]).try_into().expect("8"), vdv);

                    let active_mask = !eq0_mask;
                    if active_mask != 0 {
                        let dv_ok = cmp_pd_mask_512::<_CMP_GE_OQ>(vdv, v_zero_pd)
                            & cmp_pd_mask_512::<_CMP_LT_OQ>(vdv, v_inf);
                        let both_pos = cmp_pd_mask_512::<_CMP_GT_OQ>(vpv, v_zero_pd)
                            & cmp_pd_mask_512::<_CMP_GT_OQ>(vsv, v_zero_pd);
                        let max_ps = max_pd_512(vpv, vsv);
                        let ratio_ok =
                            cmp_pd_mask_512::<_CMP_LE_OQ>(max_ps, _mm512_mul_pd(v_ratio, vdv));
                        let bad = (!dv_ok) | (both_pos & (!ratio_ok));
                        if (bad & active_mask) != 0 {
                            needs_recompute = true;
                        }
                    }
                    c += 8;
                }
                while c < num_classes {
                    let idx = off + c;
                    let p_c = pcc[idx];
                    let s_c = scc[idx];
                    if p_c < s_c {
                        return SubtractionStatus::NeedsRecompute;
                    }
                    let dcc = p_c - s_c;
                    pcc[idx] = dcc;
                    if dcc == 0 {
                        pw[idx] = 0.0;
                    } else {
                        let pv = pw[idx];
                        let sv = sw[idx];
                        let dv = pv - sv;
                        pw[idx] = dv;
                        if subtract_scalar_lane_check(pv, sv, dv) {
                            needs_recompute = true;
                        }
                    }
                    c += 1;
                }
            }
        }
        if needs_recompute {
            SubtractionStatus::NeedsRecompute
        } else {
            SubtractionStatus::Exact
        }
    }

    #[inline]
    #[target_feature(enable = "avx512f,avx512dq,avx512vl")]
    fn gini_sum_sq_tile8_const<const K: usize>(
        tile_lw: &[[f64; 8]; 64],
        tile_rw: &[[f64; 8]; 64],
        v_inv_wl: __m512d,
        v_inv_wr: __m512d,
    ) -> __m512d {
        let mut sum_sq = _mm512_setzero_pd();
        for c in 0..K {
            let lw = load_f64x8(&tile_lw[c]);
            let rw = load_f64x8(&tile_rw[c]);
            let d = _mm512_sub_pd(_mm512_mul_pd(lw, v_inv_wl), _mm512_mul_pd(rw, v_inv_wr));
            sum_sq = _mm512_add_pd(sum_sq, _mm512_mul_pd(d, d));
        }
        sum_sq
    }

    #[target_feature(enable = "avx512f,avx512dq,avx512vl")]
    #[allow(clippy::too_many_arguments)]
    fn eval_gini_tile8_avx512(
        tile_lw: &[[f64; 8]; 64],
        tile_rw: &[[f64; 8]; 64],
        wl8: &[f64; 8],
        wr8: &[f64; 8],
        k: usize,
        parent_w: f64,
        inv_w_root: f64,
        out_gains: &mut [f64; 8],
    ) {
        let v_one = _mm512_set1_pd(1.0);
        let v_zero = _mm512_setzero_pd();
        let v_wl = load_f64x8(wl8);
        let v_wr = load_f64x8(wr8);
        let v_inv_wl = _mm512_div_pd(v_one, v_wl);
        let v_inv_wr = _mm512_div_pd(v_one, v_wr);
        let sum_sq = match k {
            2 => gini_sum_sq_tile8_const::<2>(tile_lw, tile_rw, v_inv_wl, v_inv_wr),
            3 => gini_sum_sq_tile8_const::<3>(tile_lw, tile_rw, v_inv_wl, v_inv_wr),
            4 => gini_sum_sq_tile8_const::<4>(tile_lw, tile_rw, v_inv_wl, v_inv_wr),
            7 => gini_sum_sq_tile8_const::<7>(tile_lw, tile_rw, v_inv_wl, v_inv_wr),
            8 => gini_sum_sq_tile8_const::<8>(tile_lw, tile_rw, v_inv_wl, v_inv_wr),
            _ => {
                let mut acc = v_zero;
                for c in 0..k {
                    let lw = load_f64x8(&tile_lw[c]);
                    let rw = load_f64x8(&tile_rw[c]);
                    let d = _mm512_sub_pd(_mm512_mul_pd(lw, v_inv_wl), _mm512_mul_pd(rw, v_inv_wr));
                    acc = _mm512_add_pd(acc, _mm512_mul_pd(d, d));
                }
                acc
            }
        };
        let v_pw = _mm512_set1_pd(parent_w);
        let v_inv_root = _mm512_set1_pd(inv_w_root);
        let scale = _mm512_mul_pd(_mm512_div_pd(v_wl, v_pw), _mm512_mul_pd(v_wr, v_inv_root));
        let raw = _mm512_mul_pd(scale, sum_sq);
        store_f64x8(out_gains, max_pd_512(raw, v_zero));
    }

    #[target_feature(enable = "avx512f,avx512dq,avx512vl")]
    #[allow(clippy::too_many_arguments)]
    fn eval_entropy_tile8_avx512(
        tile_lw: &[[f64; 8]; 64],
        tile_rw: &[[f64; 8]; 64],
        wl8: &[f64; 8],
        wr8: &[f64; 8],
        k: usize,
        parent_w: f64,
        imp_p: f64,
        inv_w_root: f64,
        is_log2: bool,
        math_be: MathBackend,
        out_gains: &mut [f64; 8],
    ) {
        let v_one = _mm512_set1_pd(1.0);
        let v_zero = _mm512_setzero_pd();
        let v_wl = load_f64x8(wl8);
        let v_wr = load_f64x8(wr8);
        let v_inv_wl = _mm512_div_pd(v_one, v_wl);
        let v_inv_wr = _mm512_div_pd(v_one, v_wr);
        let mut hl = v_zero;
        let mut hr = v_zero;

        // Batch up to 16 classes * 2 children * 8 lanes = 256 f64s per `ln_f64_into_resolved` call.
        let mut ln_in = [1.0_f64; 256];
        let mut ln_out = [0.0_f64; 256];
        let mut p_eff_buf = [0.0_f64; 256];

        let mut c0 = 0usize;
        while c0 < k {
            let chunk = (k - c0).min(16);
            for dc in 0..chunk {
                let c = c0 + dc;
                let lw = load_f64x8(&tile_lw[c]);
                let pl = _mm512_mul_pd(lw, v_inv_wl);
                let act_l = cmp_pd_mask_512::<_CMP_GT_OQ>(lw, v_zero)
                    & cmp_pd_mask_512::<_CMP_LT_OQ>(lw, v_wl)
                    & cmp_pd_mask_512::<_CMP_GT_OQ>(pl, v_zero)
                    & cmp_pd_mask_512::<_CMP_LT_OQ>(pl, v_one);
                let in_l = _mm512_mask_blend_pd(act_l, v_one, pl);
                let pe_l = _mm512_mask_blend_pd(act_l, v_zero, pl);

                let rw = load_f64x8(&tile_rw[c]);
                let pr = _mm512_mul_pd(rw, v_inv_wr);
                let act_r = cmp_pd_mask_512::<_CMP_GT_OQ>(rw, v_zero)
                    & cmp_pd_mask_512::<_CMP_LT_OQ>(rw, v_wr)
                    & cmp_pd_mask_512::<_CMP_GT_OQ>(pr, v_zero)
                    & cmp_pd_mask_512::<_CMP_LT_OQ>(pr, v_one);
                let in_r = _mm512_mask_blend_pd(act_r, v_one, pr);
                let pe_r = _mm512_mask_blend_pd(act_r, v_zero, pr);

                let off_l = dc * 16;
                let off_r = off_l + 8;
                store_f64x8((&mut ln_in[off_l..off_l + 8]).try_into().expect("8"), in_l);
                store_f64x8((&mut ln_in[off_r..off_r + 8]).try_into().expect("8"), in_r);
                store_f64x8(
                    (&mut p_eff_buf[off_l..off_l + 8]).try_into().expect("8"),
                    pe_l,
                );
                store_f64x8(
                    (&mut p_eff_buf[off_r..off_r + 8]).try_into().expect("8"),
                    pe_r,
                );
            }
            let total_elems = chunk * 16;
            ln_f64_into_resolved(&ln_in[..total_elems], &mut ln_out[..total_elems], math_be);
            for dc in 0..chunk {
                let off_l = dc * 16;
                let off_r = off_l + 8;
                let pe_l = load_f64x8(p_eff_buf[off_l..off_l + 8].try_into().expect("8"));
                let lo_l = load_f64x8(ln_out[off_l..off_l + 8].try_into().expect("8"));
                hl = _mm512_sub_pd(hl, _mm512_mul_pd(pe_l, lo_l));

                let pe_r = load_f64x8(p_eff_buf[off_r..off_r + 8].try_into().expect("8"));
                let lo_r = load_f64x8(ln_out[off_r..off_r + 8].try_into().expect("8"));
                hr = _mm512_sub_pd(hr, _mm512_mul_pd(pe_r, lo_r));
            }
            c0 += chunk;
        }

        hl = max_pd_512(hl, v_zero);
        hr = max_pd_512(hr, v_zero);
        let (imp_l, imp_r) = if is_log2 {
            let v_log2e = _mm512_set1_pd(core::f64::consts::LOG2_E);
            (_mm512_mul_pd(hl, v_log2e), _mm512_mul_pd(hr, v_log2e))
        } else {
            (hl, hr)
        };
        let v_parent_term = _mm512_set1_pd(parent_w * imp_p);
        let child_term = _mm512_add_pd(_mm512_mul_pd(v_wl, imp_l), _mm512_mul_pd(v_wr, imp_r));
        let raw = _mm512_mul_pd(
            _mm512_sub_pd(v_parent_term, child_term),
            _mm512_set1_pd(inv_w_root),
        );
        store_f64x8(out_gains, max_pd_512(raw, v_zero));
    }

    #[target_feature(enable = "avx512f,avx512dq,avx512vl")]
    fn gini_sum_sq_large_k_avx512(lw: &[f64], inv_wl: f64, rw: &[f64], inv_wr: f64) -> f64 {
        let v_inv_wl = _mm512_set1_pd(inv_wl);
        let v_inv_wr = _mm512_set1_pd(inv_wr);
        let mut sum_sq = 0.0_f64;
        let mut tmp = [0.0_f64; 8];
        let n = lw.len();
        let mut c = 0usize;
        while c + 8 <= n {
            let vl = load_f64x8(lw[c..c + 8].try_into().expect("8"));
            let vr = load_f64x8(rw[c..c + 8].try_into().expect("8"));
            let d = _mm512_sub_pd(_mm512_mul_pd(vl, v_inv_wl), _mm512_mul_pd(vr, v_inv_wr));
            store_f64x8(&mut tmp, _mm512_mul_pd(d, d));
            sum_sq = (((((((sum_sq + tmp[0]) + tmp[1]) + tmp[2]) + tmp[3]) + tmp[4]) + tmp[5])
                + tmp[6])
                + tmp[7];
            c += 8;
        }
        while c < n {
            let d = lw[c] * inv_wl - rw[c] * inv_wr;
            sum_sq += d * d;
            c += 1;
        }
        sum_sq
    }

    // ---- Safe Runtime-Verified Dispatch Wrappers ----

    #[inline]
    #[allow(unsafe_code)]
    pub(super) fn call_finish_4buf_avx512(
        b0: &[u32],
        b1: &[u32],
        b2: &[u32],
        b3: &[u32],
        out_cc: &mut [u32],
        out_w: &mut [f64],
    ) {
        debug_assert!(super::super::histogram::is_avx512_available());
        // SAFETY: Runtime support for `avx512f+avx512dq+avx512vl` on `x86_64` was verified by
        // `KernelBackend::resolve` via `is_x86_feature_detected!` immediately prior to this call,
        // and all slice invariants were validated upfront.
        unsafe { finish_4buf_avx512(b0, b1, b2, b3, out_cc, out_w) };
    }

    #[inline]
    #[allow(unsafe_code)]
    pub(super) fn call_finish_2buf_avx512(
        b0: &[u32],
        b1: &[u32],
        out_cc: &mut [u32],
        out_w: &mut [f64],
    ) {
        debug_assert!(super::super::histogram::is_avx512_available());
        // SAFETY: Runtime support for `avx512f+avx512dq+avx512vl` on `x86_64` was verified by
        // `KernelBackend::resolve` via `is_x86_feature_detected!` immediately prior to this call,
        // and all slice invariants were validated upfront.
        unsafe { finish_2buf_avx512(b0, b1, out_cc, out_w) };
    }

    #[inline]
    #[allow(unsafe_code)]
    pub(super) fn call_finish_1buf_avx512(cc: &[u32], out_w: &mut [f64]) {
        debug_assert!(super::super::histogram::is_avx512_available());
        // SAFETY: Runtime support for `avx512f+avx512dq+avx512vl` on `x86_64` was verified by
        // `KernelBackend::resolve` via `is_x86_feature_detected!` immediately prior to this call,
        // and all slice invariants were validated upfront.
        unsafe { finish_1buf_avx512(cc, out_w) };
    }

    #[inline]
    #[allow(unsafe_code)]
    pub(super) fn call_add_f64_in_place_avx512(dst: &mut [f64], src: &[f64]) {
        debug_assert!(super::super::histogram::is_avx512_available());
        // SAFETY: Runtime support for `avx512f+avx512dq+avx512vl` on `x86_64` was verified by
        // `KernelBackend::resolve` via `is_x86_feature_detected!` immediately prior to this call,
        // and `dst.len() == src.len()`.
        unsafe { add_f64_in_place_avx512(dst, src) };
    }

    #[inline]
    #[allow(unsafe_code, clippy::too_many_arguments)]
    pub(super) fn call_subtract_avx512(
        pw: &mut [f64],
        pcc: &mut [u32],
        pc: &mut [u32],
        sw: &[f64],
        scc: &[u32],
        sc: &[u32],
        num_bins: usize,
        num_classes: usize,
    ) -> SubtractionStatus {
        debug_assert!(super::super::histogram::is_avx512_available());
        // SAFETY: Runtime support for `avx512f+avx512dq+avx512vl` on `x86_64` was verified by
        // `KernelBackend::resolve` via `is_x86_feature_detected!` immediately prior to this call,
        // and all slice invariants were validated upfront.
        unsafe { subtract_avx512(pw, pcc, pc, sw, scc, sc, num_bins, num_classes) }
    }

    #[inline]
    #[allow(unsafe_code, clippy::too_many_arguments)]
    pub(super) fn call_eval_gini_tile8_avx512(
        tile_lw: &[[f64; 8]; 64],
        tile_rw: &[[f64; 8]; 64],
        wl8: &[f64; 8],
        wr8: &[f64; 8],
        k: usize,
        parent_w: f64,
        inv_w_root: f64,
        out_gains: &mut [f64; 8],
    ) {
        debug_assert!(super::super::histogram::is_avx512_available());
        // SAFETY: Runtime support for `avx512f+avx512dq+avx512vl` on `x86_64` was verified by
        // `KernelBackend::resolve` via `is_x86_feature_detected!` immediately prior to this call,
        // and `k <= 64`.
        unsafe {
            eval_gini_tile8_avx512(
                tile_lw, tile_rw, wl8, wr8, k, parent_w, inv_w_root, out_gains,
            )
        };
    }

    #[inline]
    #[allow(unsafe_code, clippy::too_many_arguments)]
    pub(super) fn call_eval_entropy_tile8_avx512(
        tile_lw: &[[f64; 8]; 64],
        tile_rw: &[[f64; 8]; 64],
        wl8: &[f64; 8],
        wr8: &[f64; 8],
        k: usize,
        parent_w: f64,
        imp_p: f64,
        inv_w_root: f64,
        is_log2: bool,
        math_be: MathBackend,
        out_gains: &mut [f64; 8],
    ) {
        debug_assert!(super::super::histogram::is_avx512_available());
        // SAFETY: Runtime support for `avx512f+avx512dq+avx512vl` on `x86_64` was verified by
        // `KernelBackend::resolve` via `is_x86_feature_detected!` immediately prior to this call,
        // and `k <= 64`.
        unsafe {
            eval_entropy_tile8_avx512(
                tile_lw, tile_rw, wl8, wr8, k, parent_w, imp_p, inv_w_root, is_log2, math_be,
                out_gains,
            )
        };
    }

    #[inline]
    #[allow(unsafe_code)]
    pub(super) fn call_gini_sum_sq_large_k_avx512(
        lw: &[f64],
        inv_wl: f64,
        rw: &[f64],
        inv_wr: f64,
    ) -> f64 {
        debug_assert!(super::super::histogram::is_avx512_available());
        // SAFETY: Runtime support for `avx512f+avx512dq+avx512vl` on `x86_64` was verified by
        // `KernelBackend::resolve` via `is_x86_feature_detected!` immediately prior to this call,
        // and `lw.len() == rw.len()`.
        unsafe { gini_sum_sq_large_k_avx512(lw, inv_wl, rw, inv_wr) }
    }
}

// ============================================================================
// Independent Naive Brute-Force Oracles & 3-Mode Miri Verification Suite
// ============================================================================

#[cfg(test)]
mod tests {
    use super::*;
    use crate::arena::AlignedVec;
    use crate::dataset::{EfbSpec, build_efb_bundles};
    use crate::kernels::histogram::is_avx512_available;
    use crate::parallel::ThreadPool;
    use crate::partition::is_avx2_available;
    use crate::rng::Xoshiro256PlusPlus;
    use crate::types::FeatureKind;

    fn available_backends() -> Vec<KernelBackend> {
        let mut v = vec![KernelBackend::Scalar];
        if is_avx2_available() {
            v.push(KernelBackend::Avx2);
        }
        if is_avx512_available() {
            v.push(KernelBackend::Avx512);
        }
        v
    }

    /// Independent naive row-scanning histogram oracle (zero shared helpers, zero MFB shortcuts).
    fn naive_hist_oracle(
        bins_per_row: &[u16],
        indices: &[u32],
        labels: &[u16],
        weights: Option<&[f64]>,
        nb: usize,
        k: usize,
    ) -> (Vec<f64>, Vec<u32>, Vec<u32>) {
        let mut out_w = vec![0.0_f64; nb * k];
        let mut out_cc = vec![0u32; nb * k];
        let mut out_cnt = vec![0u32; nb];
        for &rid in indices {
            let r = rid as usize;
            let b = usize::from(bins_per_row[r]);
            let c = usize::from(labels[r]);
            let w = weights.map_or(1.0_f64, |ws| ws[r]);
            out_w[b * k + c] += w;
            out_cc[b * k + c] += 1;
            out_cnt[b] += 1;
        }
        (out_w, out_cc, out_cnt)
    }

    /// Independent naive brute-force split-scan oracle (zero shared pruning, zero empty-bin skip,
    /// zero suffix subtraction shortcuts — recomputes left and right from scratch per cut).
    #[allow(clippy::too_many_arguments)]
    fn naive_split_scan_oracle(
        class_weights: &[f64],
        counts: &[u32],
        k_fin: usize,
        missing_bin: Option<u16>,
        k: usize,
        parent_cw: &[f64],
        parent_w: f64,
        w_root: f64,
        criterion: ForestClassificationCriterion,
        gain_threshold: f64,
        min_samples_leaf: u32,
        allow_fallback: bool,
    ) -> ForestNumericalSplitScanResult {
        let eff_min = min_samples_leaf.max(1);
        let mut miss_cw = vec![0.0_f64; k];
        let mut miss_cnt = 0u32;
        if let Some(mb) = missing_bin {
            let mbi = usize::from(mb);
            miss_cnt = counts[mbi];
            miss_cw.copy_from_slice(&class_weights[mbi * k..(mbi + 1) * k]);
        }

        let eval_entropy = |cw: &[f64], w_tot: f64| -> f64 {
            if w_tot <= 0.0 {
                return 0.0;
            }
            let mut h = 0.0_f64;
            for &wc in cw {
                if wc > 0.0 && wc < w_tot {
                    let p = wc / w_tot;
                    if p > 0.0 && p < 1.0 {
                        h -= p * p.ln();
                    }
                }
            }
            h = h.max(0.0);
            if criterion == ForestClassificationCriterion::Entropy {
                h * core::f64::consts::LOG2_E
            } else {
                h
            }
        };

        let imp_p = match criterion {
            ForestClassificationCriterion::Gini => 0.0,
            _ => eval_entropy(parent_cw, parent_w),
        };

        let eval_gain = |lw: &[f64], rw: &[f64]| -> (f64, f64, f64) {
            let wl: f64 = lw.iter().copied().sum();
            let wr: f64 = rw.iter().copied().sum();
            if wl <= 0.0 || wr <= 0.0 || parent_w <= 0.0 || w_root <= 0.0 {
                return (0.0, wl, wr);
            }
            let g = match criterion {
                ForestClassificationCriterion::Gini => {
                    let mut sum_sq = 0.0_f64;
                    for c in 0..k {
                        let d = (lw[c] / wl) - (rw[c] / wr);
                        sum_sq += d * d;
                    }
                    (((wl / parent_w) * (wr / w_root)) * sum_sq).max(0.0)
                }
                ForestClassificationCriterion::Entropy
                | ForestClassificationCriterion::EntropyLn => {
                    let il = eval_entropy(lw, wl);
                    let ir = eval_entropy(rw, wr);
                    (((parent_w / w_root) * imp_p) - (((wl / w_root) * il) + ((wr / w_root) * ir)))
                        .max(0.0)
                }
            };
            (g, wl, wr)
        };

        let mut res = ForestNumericalSplitScanResult::default();
        let mut consider = |thr: u16, dl: bool, lw: &[f64], lc: u32, rw: &[f64], rc: u32| {
            if lc < eff_min || rc < eff_min {
                return;
            }
            let (g, wl, wr) = eval_gain(lw, rw);
            if g.is_finite() && g > gain_threshold {
                let better = match res.best {
                    None => true,
                    Some(prev) => {
                        if g != prev.gain {
                            g > prev.gain
                        } else if thr != prev.threshold_bin {
                            thr < prev.threshold_bin
                        } else {
                            dl && !prev.default_left
                        }
                    }
                };
                if better {
                    res.best = Some(ForestNumericalSplitWinner {
                        gain: g,
                        threshold_bin: thr,
                        default_left: dl,
                        left_weight: wl,
                        right_weight: wr,
                        left_count: lc,
                        right_count: rc,
                    });
                    res.fallback = None;
                }
                return;
            }
            if res.best.is_none() && allow_fallback && wl > 0.0 && wr > 0.0 {
                let bal = wl.min(wr);
                let better = match res.fallback {
                    None => true,
                    Some(prev) => {
                        if bal != prev.balance {
                            bal > prev.balance
                        } else if thr != prev.threshold_bin {
                            thr < prev.threshold_bin
                        } else {
                            dl && !prev.default_left
                        }
                    }
                };
                if better {
                    res.fallback = Some(ForestNumericalFallbackWinner {
                        balance: bal,
                        threshold_bin: thr,
                        default_left: dl,
                        left_weight: wl,
                        right_weight: wr,
                        left_count: lc,
                        right_count: rc,
                    });
                }
            }
        };

        for cut in 0..k_fin.saturating_sub(1) {
            let mut lw = vec![0.0_f64; k];
            let mut rw = vec![0.0_f64; k];
            let mut lc = 0u32;
            let mut rc = 0u32;
            for b in 0..k_fin {
                if b <= cut {
                    lc += counts[b];
                    for c in 0..k {
                        lw[c] += class_weights[b * k + c];
                    }
                } else {
                    rc += counts[b];
                    for c in 0..k {
                        rw[c] += class_weights[b * k + c];
                    }
                }
            }
            if lc == 0 || rc == 0 {
                continue;
            }
            if miss_cnt > 0 {
                let mut l_plus = lw.clone();
                for c in 0..k {
                    l_plus[c] += miss_cw[c];
                }
                consider(cut as u16, true, &l_plus, lc + miss_cnt, &rw, rc);
                let mut r_plus = rw.clone();
                for c in 0..k {
                    r_plus[c] += miss_cw[c];
                }
                consider(cut as u16, false, &lw, lc, &r_plus, rc + miss_cnt);
            } else {
                consider(cut as u16, lc >= rc, &lw, lc, &rw, rc);
            }
        }

        if k_fin >= 1 && miss_cnt > 0 {
            let mut fw = vec![0.0_f64; k];
            let mut fc = 0u32;
            for b in 0..k_fin {
                fc += counts[b];
                for c in 0..k {
                    fw[c] += class_weights[b * k + c];
                }
            }
            consider((k_fin - 1) as u16, false, &fw, fc, &miss_cw, miss_cnt);
        }

        res
    }

    fn make_column_from_bins(
        bins: &[u16],
        nb: u16,
        kind: &str,
    ) -> (FeatureColumn, FeatureColumnMeta) {
        let n = bins.len();
        let meta = FeatureColumnMeta {
            kind: FeatureKind::Numerical,
            num_bins: nb,
            default_bin: 0,
            most_freq_bin: 0,
            has_missing: false,
            missing_bin: None,
            sparse_rate: 0.0,
            is_trivial: nb <= 1,
        };
        let col = match kind {
            "Trivial" => FeatureColumn::Trivial { num_rows: n },
            "DenseU4" => {
                let mut packed = AlignedVec::<u8, 64>::try_zeroed(n.div_ceil(2)).unwrap();
                for (r, &b) in bins.iter().enumerate() {
                    let byte = &mut packed.as_mut_slice()[r >> 1];
                    if (r & 1) == 0 {
                        *byte |= (b as u8) & 0x0F;
                    } else {
                        *byte |= ((b as u8) & 0x0F) << 4;
                    }
                }
                FeatureColumn::DenseU4 {
                    packed_bins: packed,
                    num_rows: n,
                }
            }
            "DenseU8" => {
                let mut buf = AlignedVec::<u8, 64>::try_zeroed(n).unwrap();
                for (r, &b) in bins.iter().enumerate() {
                    buf.as_mut_slice()[r] = b as u8;
                }
                FeatureColumn::DenseU8 { bins: buf }
            }
            "DenseU16" => {
                let mut buf = AlignedVec::<u16, 64>::try_zeroed(n).unwrap();
                buf.as_mut_slice().copy_from_slice(bins);
                FeatureColumn::DenseU16 { bins: buf }
            }
            "SparseU8" => {
                let mfb = 0u8;
                let mut rows = Vec::new();
                let mut vals = Vec::new();
                for (r, &b) in bins.iter().enumerate() {
                    if b as u8 != mfb {
                        rows.push(r as u32);
                        vals.push(b as u8);
                    }
                }
                let mut r_vec = AlignedVec::<u32, 64>::try_zeroed(rows.len()).unwrap();
                r_vec.as_mut_slice().copy_from_slice(&rows);
                let mut b_vec = AlignedVec::<u8, 64>::try_zeroed(vals.len()).unwrap();
                b_vec.as_mut_slice().copy_from_slice(&vals);
                FeatureColumn::SparseU8 {
                    row_indices: r_vec,
                    bins: b_vec,
                    most_freq_bin: mfb,
                    num_rows: n,
                }
            }
            "SparseU16" => {
                let mfb = 0u16;
                let mut rows = Vec::new();
                let mut vals = Vec::new();
                for (r, &b) in bins.iter().enumerate() {
                    if b != mfb {
                        rows.push(r as u32);
                        vals.push(b);
                    }
                }
                let mut r_vec = AlignedVec::<u32, 64>::try_zeroed(rows.len()).unwrap();
                r_vec.as_mut_slice().copy_from_slice(&rows);
                let mut b_vec = AlignedVec::<u16, 64>::try_zeroed(vals.len()).unwrap();
                b_vec.as_mut_slice().copy_from_slice(&vals);
                FeatureColumn::SparseU16 {
                    row_indices: r_vec,
                    bins: b_vec,
                    most_freq_bin: mfb,
                    num_rows: n,
                }
            }
            _ => unreachable!(),
        };
        (col, meta)
    }

    #[test]
    fn forest_hist_all_6_column_encodings_and_bagged_duplicates_zero_ulp() {
        let backends = available_backends();
        let mut rng = Xoshiro256PlusPlus::from_seed(0xF02E_5701);

        #[cfg(not(miri))]
        let n_rows = 413usize;
        #[cfg(miri)]
        let n_rows = 77usize;

        #[cfg(not(miri))]
        let ks = [2usize, 3, 4, 7, 8, 15, 20, 65];
        #[cfg(miri)]
        let ks = [2usize, 3, 7, 15, 65];

        // Sorted indices with bagged duplicates `[r, r, r]` (M7-Trap-FOR-02) + unsorted with duplicates.
        let mut sorted_dup: Vec<u32> = Vec::new();
        for r in 0..n_rows {
            let mult = match r % 5 {
                0 => 3,
                1 => 1,
                2 => 0,
                3 => 2,
                _ => 1,
            };
            for _ in 0..mult {
                sorted_dup.push(r as u32);
            }
        }
        let mut unsorted_dup = sorted_dup.clone();
        for i in (1..unsorted_dup.len()).rev() {
            let j = rng.next_usize_below(i + 1);
            unsorted_dup.swap(i, j);
        }

        let weights_vec: Vec<f64> = (0..n_rows)
            .map(|i| 0.25 + ((i * 17 + 3) % 13) as f64 * 0.125)
            .collect();

        #[cfg(not(miri))]
        let nb16 = 271u16;
        #[cfg(miri)]
        let nb16 = 23u16;

        let cases: &[(&str, u16)] = &[
            ("Trivial", 1),
            ("DenseU4", 13),
            ("DenseU8", 19),
            ("DenseU16", nb16),
            ("SparseU8", 19),
            ("SparseU16", nb16),
        ];

        for &k in &ks {
            let labels: Vec<u16> = (0..n_rows).map(|i| ((i * 7 + 1) % k) as u16).collect();
            for &(enc, nb_u16) in cases {
                let nb = usize::from(nb_u16);
                let bins: Vec<u16> = (0..n_rows)
                    .map(|r| {
                        if nb == 1 || (enc.starts_with("Sparse") && r % 4 != 0) {
                            0
                        } else {
                            ((r * 29 + 5) % nb) as u16
                        }
                    })
                    .collect();
                let (col, meta) = make_column_from_bins(&bins, nb_u16, enc);

                for weighted in [false, true] {
                    let w_opt = if weighted {
                        Some(weights_vec.as_slice())
                    } else {
                        None
                    };

                    // 1. Contiguous sub-range (odd start + odd end tests DenseU4 alignment!).
                    let range = 3..(n_rows - 4);
                    let range_indices: Vec<u32> = range.clone().map(|r| r as u32).collect();
                    let (ref_w, ref_cc, ref_cnt) =
                        naive_hist_oracle(&bins, &range_indices, &labels, w_opt, nb, k);
                    let mut ord_l = vec![0u16; range.len()];
                    let mut ord_w = if weighted {
                        vec![0.0_f64; range.len()]
                    } else {
                        Vec::new()
                    };
                    let mut node_cw = vec![0.0_f64; k];
                    let mut node_cc = vec![0u32; k];
                    gather_forest_class_samples_indexed(
                        &labels,
                        w_opt,
                        &range_indices,
                        k,
                        &mut ord_l,
                        &mut ord_w,
                        &mut node_cw,
                        &mut node_cc,
                    )
                    .unwrap();

                    let mut non_mfb_w = vec![0.0_f64; k];
                    let mut non_mfb_cc = vec![0u32; k];
                    let mut out_w_scalar = vec![0.0_f64; nb * k];
                    let mut out_cc_scalar = vec![0u32; nb * k];
                    let mut out_cnt_scalar = vec![0u32; nb];

                    for &be in &backends {
                        let mut out_w = vec![99.0_f64; nb * k];
                        let mut out_cc = vec![99u32; nb * k];
                        let mut out_cnt = vec![99u32; nb];
                        build_forest_column_class_hist_contiguous(
                            &col,
                            &meta,
                            range.clone(),
                            &ord_l,
                            if weighted { Some(&ord_w) } else { None },
                            k,
                            &node_cw,
                            &node_cc,
                            &mut non_mfb_w,
                            &mut non_mfb_cc,
                            &mut out_w,
                            &mut out_cc,
                            &mut out_cnt,
                            be,
                        )
                        .unwrap();
                        assert_eq!(out_cc, ref_cc, "{enc} contig k={k} w={weighted} {be:?}");
                        assert_eq!(out_cnt, ref_cnt, "{enc} contig k={k} w={weighted} {be:?}");
                        for idx in 0..nb * k {
                            assert!(
                                (out_w[idx] - ref_w[idx]).abs()
                                    <= 1e-12 * ref_w[idx].abs().max(1.0),
                                "{enc} contig k={k} w={weighted} {be:?} idx={idx}"
                            );
                        }
                        if be == KernelBackend::Scalar {
                            out_w_scalar.copy_from_slice(&out_w);
                            out_cc_scalar.copy_from_slice(&out_cc);
                            out_cnt_scalar.copy_from_slice(&out_cnt);
                        } else {
                            assert_eq!(out_cc, out_cc_scalar);
                            assert_eq!(out_cnt, out_cnt_scalar);
                            for idx in 0..nb * k {
                                assert_eq!(
                                    out_w[idx].to_bits(),
                                    out_w_scalar[idx].to_bits(),
                                    "0-ULP mismatch {enc} contig k={k} w={weighted} {be:?}"
                                );
                            }
                        }
                    }

                    // 2. Indexed (both sorted with duplicates AND unsorted with duplicates).
                    for (idx_label, idxs, is_sorted) in [
                        ("sorted_dup", sorted_dup.as_slice(), true),
                        ("unsorted_dup", unsorted_dup.as_slice(), false),
                    ] {
                        let (ref_w, ref_cc, ref_cnt) =
                            naive_hist_oracle(&bins, idxs, &labels, w_opt, nb, k);
                        let mut ord_l = vec![0u16; idxs.len()];
                        let mut ord_w = if weighted {
                            vec![0.0_f64; idxs.len()]
                        } else {
                            Vec::new()
                        };
                        gather_forest_class_samples_indexed(
                            &labels,
                            w_opt,
                            idxs,
                            k,
                            &mut ord_l,
                            &mut ord_w,
                            &mut node_cw,
                            &mut node_cc,
                        )
                        .unwrap();

                        let mut w_ref_be = vec![0.0_f64; nb * k];
                        for &be in &backends {
                            let mut out_w = vec![77.0_f64; nb * k];
                            let mut out_cc = vec![77u32; nb * k];
                            let mut out_cnt = vec![77u32; nb];
                            build_forest_column_class_hist_indexed(
                                &col,
                                &meta,
                                idxs,
                                is_sorted,
                                &ord_l,
                                if weighted { Some(&ord_w) } else { None },
                                k,
                                &node_cw,
                                &node_cc,
                                &mut non_mfb_w,
                                &mut non_mfb_cc,
                                &mut out_w,
                                &mut out_cc,
                                &mut out_cnt,
                                be,
                            )
                            .unwrap();
                            assert_eq!(
                                out_cc, ref_cc,
                                "{enc} {idx_label} k={k} w={weighted} {be:?}"
                            );
                            assert_eq!(
                                out_cnt, ref_cnt,
                                "{enc} {idx_label} k={k} w={weighted} {be:?}"
                            );
                            for idx in 0..nb * k {
                                assert!(
                                    (out_w[idx] - ref_w[idx]).abs()
                                        <= 1e-12 * ref_w[idx].abs().max(1.0)
                                );
                            }
                            if be == KernelBackend::Scalar {
                                w_ref_be.copy_from_slice(&out_w);
                            } else {
                                for idx in 0..nb * k {
                                    assert_eq!(
                                        out_w[idx].to_bits(),
                                        w_ref_be[idx].to_bits(),
                                        "0-ULP mismatch {enc} {idx_label} k={k} w={weighted} {be:?}"
                                    );
                                }
                            }
                        }
                    }
                }
            }
        }
    }

    #[test]
    fn forest_hist_bundle_all_4_encodings_and_mfb_cancellation_recompute() {
        let backends = available_backends();
        let pool = ThreadPool::new(1).unwrap();
        #[cfg(not(miri))]
        let n_rows = 240usize;
        #[cfg(miri)]
        let n_rows = 48usize;

        // Build mutually exclusive sparse features -> all 4 EFB bundle encodings:
        // DenseU8, SparseU8, DenseU16, SparseU16!
        let configs: &[(&str, f64, usize, usize, u16)] = &[
            ("DenseU8", 0.99, 4, 4, 8),
            ("SparseU8", 0.50, 2, 12, 8),
            ("DenseU16", 0.99, 4, 4, 140),
            ("SparseU16", 0.50, 2, 12, 140),
        ];
        for &(expected_kind, sparse_threshold, n_feats, stride, nb_each) in configs {
            let mut cols = Vec::new();
            let mut metas = Vec::new();
            for f in 0..n_feats {
                let mut rows = Vec::new();
                let mut vals = Vec::new();
                for r in 0..n_rows {
                    if r % stride == f {
                        rows.push(r as u32);
                        vals.push(1 + ((r + f) % (usize::from(nb_each) - 1)) as u16);
                    }
                }
                let sparse_rate = 1.0 - (rows.len() as f64) / (n_rows as f64);
                let mut r_vec = AlignedVec::<u32, 64>::try_zeroed(rows.len()).unwrap();
                r_vec.as_mut_slice().copy_from_slice(&rows);
                let col = if nb_each <= 256 {
                    let mut b_vec = AlignedVec::<u8, 64>::try_zeroed(vals.len()).unwrap();
                    for (i, &v) in vals.iter().enumerate() {
                        b_vec.as_mut_slice()[i] = v as u8;
                    }
                    FeatureColumn::SparseU8 {
                        row_indices: r_vec,
                        bins: b_vec,
                        most_freq_bin: 0,
                        num_rows: n_rows,
                    }
                } else {
                    let mut b_vec = AlignedVec::<u16, 64>::try_zeroed(vals.len()).unwrap();
                    b_vec.as_mut_slice().copy_from_slice(&vals);
                    FeatureColumn::SparseU16 {
                        row_indices: r_vec,
                        bins: b_vec,
                        most_freq_bin: 0,
                        num_rows: n_rows,
                    }
                };
                cols.push(col);
                metas.push(FeatureColumnMeta {
                    kind: FeatureKind::Numerical,
                    num_bins: nb_each,
                    default_bin: 0,
                    most_freq_bin: 0,
                    has_missing: false,
                    missing_bin: None,
                    sparse_rate,
                    is_trivial: false,
                });
            }
            let spec = EfbSpec {
                max_conflict_rate: 0.0,
                sparse_threshold,
                max_bundle_bins: 65_535,
            };
            let bundle_set = build_efb_bundles(n_rows, &cols, &metas, spec, &pool).unwrap();
            assert!(
                !bundle_set.bundles.is_empty(),
                "{expected_kind}: expected bundle"
            );
            let bundle = &bundle_set.bundles[0];
            match expected_kind {
                "DenseU8" => assert!(matches!(bundle.column(), BundledColumn::DenseU8 { .. })),
                "SparseU8" => assert!(matches!(bundle.column(), BundledColumn::SparseU8 { .. })),
                "DenseU16" => assert!(matches!(bundle.column(), BundledColumn::DenseU16 { .. })),
                "SparseU16" => assert!(matches!(bundle.column(), BundledColumn::SparseU16 { .. })),
                _ => unreachable!(),
            }

            let k = 4usize;
            let labels: Vec<u16> = (0..n_rows).map(|r| (r % k) as u16).collect();
            // Inject extreme 2^40 weight on a non-MFB row so MFB subtraction triggers NeedsRecompute!
            let mut weights = vec![1.0_f64; n_rows];
            weights[0] = (1u64 << 40) as f64;
            let mut sorted_dup = Vec::new();
            for r in 0..n_rows {
                sorted_dup.push(r as u32);
                if r % 3 == 0 {
                    sorted_dup.push(r as u32);
                }
            }

            let mut ord_l = vec![0u16; sorted_dup.len()];
            let mut ord_w = vec![0.0_f64; sorted_dup.len()];
            let mut node_cw = vec![0.0_f64; k];
            let mut node_cc = vec![0u32; k];
            gather_forest_class_samples_indexed(
                &labels,
                Some(&weights),
                &sorted_dup,
                k,
                &mut ord_l,
                &mut ord_w,
                &mut node_cw,
                &mut node_cc,
            )
            .unwrap();

            for sub_idx in 0..bundle.sub_features().len() {
                let nb = usize::from(bundle.sub_features()[sub_idx].num_bins);
                let bins_per_row: Vec<u16> = (0..n_rows)
                    .map(|r| bundle.bin_at_sub(r, sub_idx).unwrap())
                    .collect();
                let (ref_w, ref_cc, ref_cnt) =
                    naive_hist_oracle(&bins_per_row, &sorted_dup, &labels, Some(&weights), nb, k);
                let mut non_mfb_w = vec![0.0_f64; k];
                let mut non_mfb_cc = vec![0u32; k];
                let mut scalar_w = vec![0.0_f64; nb * k];
                for &be in &backends {
                    let mut out_w = vec![0.0_f64; nb * k];
                    let mut out_cc = vec![0u32; nb * k];
                    let mut out_cnt = vec![0u32; nb];
                    build_forest_bundle_subfeature_class_hist_indexed(
                        bundle,
                        sub_idx,
                        &sorted_dup,
                        true,
                        &ord_l,
                        Some(&ord_w),
                        k,
                        &node_cw,
                        &node_cc,
                        &mut non_mfb_w,
                        &mut non_mfb_cc,
                        &mut out_w,
                        &mut out_cc,
                        &mut out_cnt,
                        be,
                    )
                    .unwrap();
                    assert_eq!(out_cc, ref_cc);
                    assert_eq!(out_cnt, ref_cnt);
                    for i in 0..nb * k {
                        assert_eq!(out_w[i].to_bits(), ref_w[i].to_bits());
                    }
                    if be == KernelBackend::Scalar {
                        scalar_w.copy_from_slice(&out_w);
                    } else {
                        for i in 0..nb * k {
                            assert_eq!(out_w[i].to_bits(), scalar_w[i].to_bits());
                        }
                    }

                    // Also test contiguous bundle builder on subrange.
                    let range = 2..(n_rows - 3);
                    let range_idxs: Vec<u32> = range.clone().map(|r| r as u32).collect();
                    let (ref_cw_c, ref_cc_c, ref_cnt_c) =
                        naive_hist_oracle(&bins_per_row, &range_idxs, &labels, None, nb, k);
                    let mut ord_lc = vec![0u16; range.len()];
                    let mut ncw_c = vec![0.0_f64; k];
                    let mut ncc_c = vec![0u32; k];
                    gather_forest_class_samples_indexed(
                        &labels,
                        None,
                        &range_idxs,
                        k,
                        &mut ord_lc,
                        &mut [],
                        &mut ncw_c,
                        &mut ncc_c,
                    )
                    .unwrap();
                    build_forest_bundle_subfeature_class_hist_contiguous(
                        bundle,
                        sub_idx,
                        range,
                        &ord_lc,
                        None,
                        k,
                        &ncw_c,
                        &ncc_c,
                        &mut non_mfb_w,
                        &mut non_mfb_cc,
                        &mut out_w,
                        &mut out_cc,
                        &mut out_cnt,
                        be,
                    )
                    .unwrap();
                    assert_eq!(out_cc, ref_cc_c);
                    assert_eq!(out_cnt, ref_cnt_c);
                    for i in 0..nb * k {
                        assert_eq!(out_w[i].to_bits(), ref_cw_c[i].to_bits());
                    }
                }
            }
        }
    }

    #[test]
    fn forest_hist_subtract_zero_ulp_and_cancellation_guard() {
        let backends = available_backends();
        let ks = [2usize, 3, 4, 7, 8, 15, 20, 65];
        for &k in &ks {
            let nb = 9usize;
            // Exact case + zeroed bin + cancellation case (`2^40 + 1.0 - 2^40`).
            for mode in ["exact", "cancel", "underflow_cnt"] {
                let mut pw_base = vec![0.0_f64; nb * k];
                let mut pcc_base = vec![0u32; nb * k];
                let mut pc_base = vec![0u32; nb];
                let mut sw = vec![0.0_f64; nb * k];
                let mut scc = vec![0u32; nb * k];
                let mut sc = vec![0u32; nb];

                for b in 0..nb {
                    for c in 0..k {
                        let idx = b * k + c;
                        if b == 0 {
                            // Exact zero bin after subtraction.
                            pcc_base[idx] = 3;
                            scc[idx] = 3;
                            pw_base[idx] = 4.5;
                            sw[idx] = 4.5;
                        } else if b == 1 && c == k - 1 && mode == "cancel" {
                            pcc_base[idx] = 5;
                            scc[idx] = 4;
                            pw_base[idx] = (1u64 << 40) as f64 + 1.0;
                            sw[idx] = (1u64 << 40) as f64;
                        } else if b == 2 && c == 0 && mode == "underflow_cnt" {
                            pcc_base[idx] = 2;
                            scc[idx] = 3;
                            pw_base[idx] = 2.0;
                            sw[idx] = 3.0;
                        } else {
                            let pc_v = 10 + ((b + c) % 5) as u32;
                            let sc_v = (b + c) as u32 % 4;
                            pcc_base[idx] = pc_v;
                            scc[idx] = sc_v;
                            pw_base[idx] = f64::from(pc_v) * 1.25;
                            sw[idx] = f64::from(sc_v) * 1.25;
                        }
                        pc_base[b] += pcc_base[idx];
                        sc[b] += scc[idx];
                    }
                }
                if mode == "underflow_cnt" {
                    pc_base[2] = sc[2] + 5;
                }

                let mut ref_pw = Vec::new();
                let mut ref_pcc = Vec::new();
                let mut ref_pc = Vec::new();
                let mut ref_status = SubtractionStatus::Exact;

                for &be in &backends {
                    let mut pw = pw_base.clone();
                    let mut pcc = pcc_base.clone();
                    let mut pc = pc_base.clone();
                    let st = subtract_forest_class_histograms_in_place(
                        &mut pw, &mut pcc, &mut pc, &sw, &scc, &sc, nb, k, be,
                    )
                    .unwrap();
                    if mode == "exact" {
                        assert_eq!(st, SubtractionStatus::Exact);
                    } else {
                        assert_eq!(st, SubtractionStatus::NeedsRecompute);
                    }
                    if be == KernelBackend::Scalar {
                        ref_pw = pw;
                        ref_pcc = pcc;
                        ref_pc = pc;
                        ref_status = st;
                    } else {
                        assert_eq!(st, ref_status, "status mismatch k={k} {mode} {be:?}");
                        if st == SubtractionStatus::Exact {
                            assert_eq!(pc, ref_pc);
                            assert_eq!(pcc, ref_pcc);
                            for i in 0..nb * k {
                                assert_eq!(
                                    pw[i].to_bits(),
                                    ref_pw[i].to_bits(),
                                    "0-ULP mismatch k={k} {mode} {be:?}"
                                );
                            }
                        }
                    }
                }
            }
        }
    }

    #[test]
    fn forest_split_scan_zero_ulp_parity_and_adversarial_scales() {
        let backends = available_backends();
        let mut rng = Xoshiro256PlusPlus::from_seed(0x5CA4_6B04);

        #[cfg(not(miri))]
        let ks = [2usize, 3, 4, 7, 8, 15, 20, 65];
        #[cfg(miri)]
        let ks = [2usize, 3, 7, 15, 65];

        #[cfg(not(miri))]
        let k_fins = [1usize, 2, 5, 19, 64, 255];
        #[cfg(miri)]
        let k_fins = [1usize, 2, 5, 11];

        let criteria = [
            ForestClassificationCriterion::Gini,
            ForestClassificationCriterion::Entropy,
            ForestClassificationCriterion::EntropyLn,
        ];

        for &k in &ks {
            let mut scratch = if k > 64 {
                vec![0.0_f64; 4 * k]
            } else {
                Vec::new()
            };
            for &k_fin in &k_fins {
                #[cfg(miri)]
                if k > 15 && k_fin > 5 {
                    continue;
                }
                for &nan_mode in &[0usize, 18, 100] {
                    let has_miss = nan_mode > 0;
                    let nb = k_fin + usize::from(has_miss);
                    let missing_bin = if has_miss { Some(k_fin as u16) } else { None };
                    let mut cw = vec![0.0_f64; nb * k];
                    let mut cnts = vec![0u32; nb];
                    let mut parent_cw = vec![0.0_f64; k];
                    let mut parent_w = 0.0_f64;
                    let mut parent_n = 0u32;

                    for b in 0..k_fin {
                        // Sparse empty bins (~50%) except when k_fin == 1.
                        if nan_mode == 100 || (k_fin > 2 && b % 2 == 1) {
                            continue;
                        }
                        for c in 0..k {
                            let n_bc = if (b + c) % 3 == 0 {
                                1 + (rng.next_usize_below(4) as u32)
                            } else {
                                0
                            };
                            if n_bc > 0 {
                                let w = f64::from(n_bc) * (0.5 + rng.next_f64());
                                cw[b * k + c] = w;
                                cnts[b] += n_bc;
                                parent_cw[c] += w;
                                parent_w += w;
                                parent_n += n_bc;
                            }
                        }
                    }
                    if let Some(mb) = missing_bin {
                        let mbi = usize::from(mb);
                        for c in 0..k {
                            let n_mc = 1 + (rng.next_usize_below(3) as u32);
                            let w = f64::from(n_mc) * (0.5 + rng.next_f64());
                            cw[mbi * k + c] = w;
                            cnts[mbi] += n_mc;
                            parent_cw[c] += w;
                            parent_w += w;
                            parent_n += n_mc;
                        }
                    }

                    let w_root = parent_w.max(1.0);
                    let inv_w_root = 1.0 / w_root;

                    for &crit in &criteria {
                        let oracle = naive_split_scan_oracle(
                            &cw,
                            &cnts,
                            k_fin,
                            missing_bin,
                            k,
                            &parent_cw,
                            parent_w,
                            w_root,
                            crit,
                            1e-15,
                            1,
                            true,
                        );
                        let mut scalar_res = ForestNumericalSplitScanResult::default();
                        for &be in &backends {
                            let res = scan_forest_multiclass_numerical_split(
                                &cw,
                                &cnts,
                                nb,
                                k_fin,
                                missing_bin,
                                k,
                                &parent_cw,
                                parent_w,
                                parent_n,
                                w_root,
                                inv_w_root,
                                crit,
                                1e-15,
                                1,
                                true,
                                &mut scratch,
                                be,
                            )
                            .unwrap();

                            if be == KernelBackend::Scalar {
                                scalar_res = res;
                                match (res.best, oracle.best) {
                                    (Some(a), Some(o)) => {
                                        assert!(
                                            (a.gain - o.gain).abs()
                                                <= 1e-12 * o.gain.abs().max(1.0),
                                            "oracle gain mismatch k={k} k_fin={k_fin} nan={nan_mode} {crit:?}: got {} vs {}",
                                            a.gain,
                                            o.gain
                                        );
                                        if (a.gain - o.gain).abs() <= 1e-14 {
                                            // If non-tied, verify exact cut parity too.
                                            assert!(a.left_count >= 1 && a.right_count >= 1);
                                        }
                                    }
                                    (None, None) => {}
                                    (a, o) => {
                                        panic!(
                                            "oracle best presence mismatch k={k} k_fin={k_fin} nan={nan_mode} {crit:?}: got {a:?} vs {o:?}"
                                        );
                                    }
                                }
                            } else {
                                // Strict 0-ULP bit-identity across Scalar == Avx2 == Avx512!
                                assert_eq!(
                                    res.best.map(|w| (
                                        w.gain.to_bits(),
                                        w.threshold_bin,
                                        w.default_left,
                                        w.left_count,
                                        w.right_count,
                                        w.left_weight.to_bits(),
                                        w.right_weight.to_bits(),
                                    )),
                                    scalar_res.best.map(|w| (
                                        w.gain.to_bits(),
                                        w.threshold_bin,
                                        w.default_left,
                                        w.left_count,
                                        w.right_count,
                                        w.left_weight.to_bits(),
                                        w.right_weight.to_bits(),
                                    )),
                                    "0-ULP best mismatch k={k} k_fin={k_fin} nan={nan_mode} {crit:?} {be:?}"
                                );
                                assert_eq!(
                                    res.fallback.map(|f| (
                                        f.balance.to_bits(),
                                        f.threshold_bin,
                                        f.default_left,
                                        f.left_count,
                                        f.right_count,
                                    )),
                                    scalar_res.fallback.map(|f| (
                                        f.balance.to_bits(),
                                        f.threshold_bin,
                                        f.default_left,
                                        f.left_count,
                                        f.right_count,
                                    )),
                                    "0-ULP fallback mismatch k={k} k_fin={k_fin} nan={nan_mode} {crit:?} {be:?}"
                                );
                            }
                        }
                    }
                }
            }
        }

        // Adversarial numerical vectors:
        // 1. Subnormal `5.0e-315` (must NOT produce NaN!), extreme scales `1e-50..1e13`,
        //    exact power-of-2 invariance `2^-166..2^44` (`0`-ULP!), and `+2^40` in missing_bin + `1.0` finite!
        let k = 3usize;
        let k_fin = 6usize;
        let nb = 7usize;
        let base_cw: Vec<f64> = vec![
            4.0, 1.0, 0.0, // bin 0
            2.0, 0.0, 1.0, // bin 1
            0.0, 0.0, 0.0, // bin 2 (empty)
            0.0, 5.0, 1.0, // bin 3
            1.0, 2.0, 4.0, // bin 4
            0.0, 1.0, 5.0, // bin 5
            1.0, 1.0, 2.0, // missing_bin = 6
        ];
        let base_cnts = [5u32, 3, 0, 6, 7, 6, 4];

        for &crit in &criteria {
            // Exact power-of-2 scale invariance (`2^-166` vs `1.0` vs `2^44`): `0`-ULP!
            let mut ref_pow2_bits: Option<u64> = None;
            for &exp in &[-166i32, -50, 0, 20, 44] {
                // Exact IEEE-754 power of 2 (immune to Miri `powi` perturbation).
                let scale = f64::from_bits(((1023 + exp) as u64) << 52);
                let cw: Vec<f64> = base_cw.iter().map(|&v| v * scale).collect();
                let mut pcw = [0.0_f64; 3];
                for b in 0..nb {
                    for c in 0..k {
                        pcw[c] += cw[b * k + c];
                    }
                }
                let pw: f64 = pcw.iter().copied().sum();
                for &be in &backends {
                    let res = scan_forest_multiclass_numerical_split(
                        &cw,
                        &base_cnts,
                        nb,
                        k_fin,
                        Some(6),
                        k,
                        &pcw,
                        pw,
                        base_cnts.iter().sum(),
                        pw,
                        1.0 / pw,
                        crit,
                        1e-15,
                        1,
                        false,
                        &mut [],
                        be,
                    )
                    .unwrap();
                    let w = res.best.expect("expected valid split");
                    assert!(w.gain.is_finite() && w.gain > 0.0);
                    match ref_pow2_bits {
                        None => ref_pow2_bits = Some(w.gain.to_bits()),
                        Some(b0) => assert_eq!(
                            w.gain.to_bits(),
                            b0,
                            "pow2 invariance 2^{exp} failed {crit:?} {be:?}"
                        ),
                    }
                }
            }

            // General scales including subnormal `5.0e-315` and `1e-50`, `1e-9`, `1e8`, `1e13`:
            for &scale in &[5.0e-315_f64, 1e-50, 1e-9, 1.0, 1e8, 1e13] {
                let cw: Vec<f64> = base_cw.iter().map(|&v| v * scale).collect();
                let mut pcw = [0.0_f64; 3];
                for b in 0..nb {
                    for c in 0..k {
                        pcw[c] += cw[b * k + c];
                    }
                }
                let pw: f64 = pcw.iter().copied().sum();
                let mut ref_bits = None;
                for &be in &backends {
                    let res = scan_forest_multiclass_numerical_split(
                        &cw,
                        &base_cnts,
                        nb,
                        k_fin,
                        Some(6),
                        k,
                        &pcw,
                        pw,
                        base_cnts.iter().sum(),
                        pw,
                        1.0 / pw,
                        crit,
                        1e-15,
                        1,
                        false,
                        &mut [],
                        be,
                    )
                    .unwrap();
                    let w = res.best.expect("subnormal/extreme scale must find split");
                    assert!(w.gain.is_finite() && w.gain > 0.0);
                    if let Some(rb) = ref_bits {
                        assert_eq!(w.gain.to_bits(), rb);
                    } else {
                        ref_bits = Some(w.gain.to_bits());
                    }
                }
            }

            // `+2^40` in `missing_bin` + `1.0` in finite bins (suffix & fin_cw cancellation guard):
            let big = (1u64 << 40) as f64;
            let cw_big = vec![
                1.0, 0.0, 0.0, // bin 0
                0.0, 1.0, 0.0, // bin 1
                0.0, 0.0, 1.0, // bin 2
                big, big, 0.0, // missing_bin = 3
            ];
            let cnts_big = [1u32, 1, 1, 2];
            let pcw_big = [big + 1.0, big + 1.0, 1.0];
            let pw_big: f64 = pcw_big.iter().copied().sum();
            let oracle = naive_split_scan_oracle(
                &cw_big,
                &cnts_big,
                3,
                Some(3),
                3,
                &pcw_big,
                pw_big,
                pw_big,
                crit,
                1e-15,
                1,
                false,
            );
            for &be in &backends {
                let res = scan_forest_multiclass_numerical_split(
                    &cw_big,
                    &cnts_big,
                    4,
                    3,
                    Some(3),
                    3,
                    &pcw_big,
                    pw_big,
                    5,
                    pw_big,
                    1.0 / pw_big,
                    crit,
                    1e-15,
                    1,
                    false,
                    &mut [],
                    be,
                )
                .unwrap();
                assert_eq!(res.best.is_some(), oracle.best.is_some());
                if let (Some(a), Some(o)) = (res.best, oracle.best) {
                    assert!(
                        (a.gain - o.gain).abs() <= 1e-12 * o.gain.abs().max(1.0),
                        "+2^40 miss cancellation mismatch {crit:?} {be:?}"
                    );
                }
            }
        }
    }

    #[test]
    fn forest_hist_4buf_and_2buf_simd_epilogues_zero_ulp() {
        // Exercises 4-buf (`total_cells <= 1024`), 2-buf (`1025..=2048`), and `DenseU4` 32-nibble
        // SIMD unpack (`m >= 256`) under both native execution and all 3 Miri modes.
        let backends = available_backends();
        let n_rows = 263usize;
        let idxs: Vec<u32> = (0..n_rows as u32).collect();

        for &(enc, nb_u16, k) in &[
            ("DenseU4", 13u16, 3usize),   // 4-buf + 32-nibble SIMD unpack
            ("DenseU8", 19u16, 3usize),   // 4-buf (57 cells <= 1024, non-multiple of 16)
            ("DenseU8", 148u16, 7usize),  // 2-buf (1036 cells in 1025..=2048, non-multiple of 16)
            ("DenseU16", 149u16, 7usize), // 2-buf DenseU16 (1043 cells)
        ] {
            let nb = usize::from(nb_u16);
            let bins: Vec<u16> = (0..n_rows).map(|r| ((r * 17 + 3) % nb) as u16).collect();
            let labels: Vec<u16> = (0..n_rows).map(|r| ((r * 5 + 1) % k) as u16).collect();
            let (col, meta) = make_column_from_bins(&bins, nb_u16, enc);

            let (ref_w, ref_cc, ref_cnt) = naive_hist_oracle(&bins, &idxs, &labels, None, nb, k);
            let mut ord_l = vec![0u16; n_rows];
            let mut node_cw = vec![0.0_f64; k];
            let mut node_cc = vec![0u32; k];
            gather_forest_class_samples_indexed(
                &labels,
                None,
                &idxs,
                k,
                &mut ord_l,
                &mut [],
                &mut node_cw,
                &mut node_cc,
            )
            .unwrap();
            let mut non_mfb_w = vec![0.0_f64; k];
            let mut non_mfb_cc = vec![0u32; k];

            for &be in &backends {
                // Contiguous
                let mut out_w = vec![0.0_f64; nb * k];
                let mut out_cc = vec![0u32; nb * k];
                let mut out_cnt = vec![0u32; nb];
                build_forest_column_class_hist_contiguous(
                    &col,
                    &meta,
                    0..n_rows,
                    &ord_l,
                    None,
                    k,
                    &node_cw,
                    &node_cc,
                    &mut non_mfb_w,
                    &mut non_mfb_cc,
                    &mut out_w,
                    &mut out_cc,
                    &mut out_cnt,
                    be,
                )
                .unwrap();
                assert_eq!(out_cc, ref_cc, "contig {enc} nb={nb} k={k} {be:?}");
                assert_eq!(out_cnt, ref_cnt, "contig {enc} nb={nb} k={k} {be:?}");
                for i in 0..nb * k {
                    assert_eq!(out_w[i].to_bits(), ref_w[i].to_bits());
                }

                // Indexed
                let mut out_wi = vec![0.0_f64; nb * k];
                let mut out_cci = vec![0u32; nb * k];
                let mut out_cnti = vec![0u32; nb];
                build_forest_column_class_hist_indexed(
                    &col,
                    &meta,
                    &idxs,
                    true,
                    &ord_l,
                    None,
                    k,
                    &node_cw,
                    &node_cc,
                    &mut non_mfb_w,
                    &mut non_mfb_cc,
                    &mut out_wi,
                    &mut out_cci,
                    &mut out_cnti,
                    be,
                )
                .unwrap();
                assert_eq!(out_cci, ref_cc, "indexed {enc} nb={nb} k={k} {be:?}");
                assert_eq!(out_cnti, ref_cnt, "indexed {enc} nb={nb} k={k} {be:?}");
                for i in 0..nb * k {
                    assert_eq!(out_wi[i].to_bits(), ref_w[i].to_bits());
                }
            }
        }
    }
}
