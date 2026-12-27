//! Histogram layout, gradient gather, dense/sparse accumulation, merge, and guarded subtraction.
//!
//! This module is 100% safe Rust (`#![deny(unsafe_code)]`) and acts as both the authoritative
//! scalar reference oracle and the runtime dispatcher into the internal `simd_x86` AVX2 kernels
//! on `x86_64`.

#![deny(unsafe_code)]

use core::ops::Range;
use core::sync::atomic::{AtomicUsize, Ordering};
use std::sync::Mutex;

use crate::arena::{OrderedGradBuf, OrderedGradBufF64, OrderedGradBufGeneric};
use crate::dataset::{BundledColumn, FeatureColumn, FeatureColumnMeta, INACTIVE_BUNDLE_BIN_SLOT};
use crate::error::{ArborError, Result};
use crate::parallel::{CacheLineAligned, ThreadPool};
use crate::partition::is_avx2_available;
use crate::types::{GradHess, GradHessF64, GradSample, HistBin};

/// Per-feature cache-line isolation stride in bins:
/// 16 `HistBin`s = `256` bytes (4 cache lines / 2 spatial-prefetcher sectors) and
/// 16 `u32` counts = `64` bytes (1 exact cache line).
const FEATURE_BIN_STRIDE: usize = 16;

/// Minimum element count to dispatch parallel leaf gradient gather across `ThreadPool`.
#[cfg(not(miri))]
const PARALLEL_GATHER_MIN_ROWS: usize = 4096;
#[cfg(miri)]
const PARALLEL_GATHER_MIN_ROWS: usize = 32;

/// Maximum stack-allocated worker slots for zero-allocation parallel gather.
const MAX_GATHER_SLOTS: usize = 64;

/// 2^20 magnitude cancellation threshold (~32+ valid `f64` mantissa bits retained).
pub(crate) const CANCELLATION_RATIO_LIMIT: f64 = 1_048_576.0;

/// Guarded squared cancellation threshold (`R^2 * 0.999_999_999`), strictly below
/// `R^2 * (1 - 2^-52)^3` so `mg * mg <= CANCELLATION_R2_SAFE * dh` (for `mg <= 1e150`,
/// `dh >= f64::MIN_POSITIVE`) provably implies `mg <= R * sqrt(dh)` across all IEEE-754 `f64`s.
pub(crate) const CANCELLATION_R2_SAFE: f64 =
    CANCELLATION_RATIO_LIMIT * CANCELLATION_RATIO_LIMIT * 0.999_999_999;

/// Magnitude ceiling ensuring `mg * mg <= 1e300 < f64::MAX` never overflows in the fast squared guard.
pub(crate) const CANCELLATION_MG_SQ_LIMIT: f64 = 1.0e150;

/// Maximum `num_bins` using 4-buffer stack unrolling for `DenseU16`
/// (`4 * 384 * 20 B = 30.0 KiB < 32 KiB` L1d).
pub const DENSE_U16_MAX_4BUF_BINS: usize = 384;

/// Stack-local histogram accumulation buffer count controlling the L1d footprint vs.
/// store-to-load forwarding trade-off for dense column histograms.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum HistAccumBufs {
    /// Single output buffer (`0` stack overhead; direct ascending row accumulation).
    OneBuf,
    /// 2-way stack accumulation (`10 KiB` for 256 bins, `15 KiB` for 384 bins): halves L1d
    /// footprint so 2 active SMT siblings fit concurrently in `32 KiB` L1d while hiding
    /// back-to-back store-to-load latency via `(r0, r1, r2, r3) -> (b0, b1, b0, b1)`.
    TwoBuf,
    /// 4-way stack accumulation (`20 KiB` for 256 bins, `30 KiB` for 384 bins): full
    /// 4-lane store-to-load independence (`(r0, r1, r2, r3) -> (b0, b1, b2, b3)`).
    FourBuf,
}

/// Returns `true` when the executing `x86_64` CPU supports AVX-512 Foundation, Doubleword/Quadword,
/// and Vector Length extensions (`avx512f && avx512dq && avx512vl`) at runtime.
#[inline]
pub fn is_avx512_available() -> bool {
    #[cfg(target_arch = "x86_64")]
    {
        std::arch::is_x86_feature_detected!("avx512f")
            && std::arch::is_x86_feature_detected!("avx512dq")
            && std::arch::is_x86_feature_detected!("avx512vl")
    }
    #[cfg(not(target_arch = "x86_64"))]
    {
        false
    }
}

/// Execution backend selector for histogram and objective micro-kernels.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum KernelBackend {
    /// Automatically dispatches to `Avx512` -> `Avx2` -> `Scalar` at runtime on `x86_64`.
    #[default]
    Auto,
    /// Forces the 100% safe scalar reference implementation.
    Scalar,
    /// Explicitly requires the `x86_64` AVX2 implementation (returns [`ArborError::InvalidConfig`]
    /// if runtime AVX2 is unavailable).
    Avx2,
    /// Explicitly requires the `x86_64` AVX-512 (`avx512f + avx512dq + avx512vl`) implementation
    /// (returns [`ArborError::InvalidConfig`] if runtime AVX-512 is unavailable).
    Avx512,
}

impl KernelBackend {
    /// Resolves `Auto` to a concrete backend (`Avx512` -> `Avx2` -> `Scalar`) and validates
    /// explicit `Avx2`/`Avx512` availability.
    #[inline]
    pub fn resolve(self) -> Result<Self> {
        match self {
            Self::Auto => {
                if is_avx512_available() {
                    Ok(Self::Avx512)
                } else if is_avx2_available() {
                    Ok(Self::Avx2)
                } else {
                    Ok(Self::Scalar)
                }
            }
            Self::Scalar => Ok(Self::Scalar),
            Self::Avx2 => {
                if is_avx2_available() {
                    Ok(Self::Avx2)
                } else {
                    Err(ArborError::InvalidConfig {
                        field: "backend",
                        reason: "KernelBackend::Avx2 requested, but runtime AVX2 is unavailable"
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
                        reason: "KernelBackend::Avx512 requested, but runtime AVX-512 (avx512f+avx512dq+avx512vl) is unavailable"
                            .to_string(),
                    })
                }
            }
        }
    }
}

/// Outcome of `parent - built` histogram subtraction under the numerical cancellation guard.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum SubtractionStatus {
    /// Subtracted `(bins, counts)` are numerically sound (`>= 32` bits of valid `f64` mantissa
    /// and zero negative Hessians); empty bins (`count == 0`) have been zeroed cleanly.
    Exact,
    /// At least one non-empty bin (`count > 0`) suffered negative Hessian or `> 20`-bit (`2^20`)
    /// magnitude cancellation; caller MUST recompute this leaf's histogram directly from rows.
    NeedsRecompute,
}

/// 16-bin cache-line padded slot offset descriptor for one feature in a `QuantizedDataset`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct FeatureHistSlotMeta {
    /// Zero-based logical feature index.
    pub feature: usize,
    /// Starting bin offset inside a [`crate::arena::HistogramPool`] slot (always a multiple of 16).
    pub slot_offset: usize,
    /// Logical bin count (`meta.num_bins`; `1` if `is_trivial`).
    pub num_bins: u16,
    /// Padded bin stride (`0` if `is_trivial`, else `usize::from(num_bins).div_ceil(16) * 16`).
    pub padded_bins: usize,
    /// True when `num_bins <= 1` (occupies 0 slot bins and cannot be split).
    pub is_trivial: bool,
}

/// Precomputed cache-line-isolated histogram slot layout for all features of a dataset.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct LeafHistLayout {
    features: Vec<FeatureHistSlotMeta>,
    /// Sum of `padded_bins` across all features (minimum `16` so `HistogramPool::try_new`
    /// always receives `bins_per_slot >= 16`, a multiple of 16).
    total_padded_bins: usize,
}

impl LeafHistLayout {
    /// Constructs a cache-line-isolated [`LeafHistLayout`] from per-feature column metadata
    /// assigning 16-bin-padded `slot_offset`s in natural `0..metas.len()` order.
    ///
    /// Rejects empty `metas`, invalid metadata entries, or bin-count overflow.
    pub fn from_metas(metas: &[FeatureColumnMeta]) -> Result<Self> {
        let order: Vec<usize> = (0..metas.len()).collect();
        Self::from_metas_with_order(metas, &order)
    }

    /// Constructs a cache-line-isolated [`LeafHistLayout`] assigning 16-bin-padded `slot_offset`s
    /// in `feature_order` sequence (e.g. grouping EFB sub-features contiguously) while storing
    /// `self.features()` indexed by logical `feature` (`0..metas.len()`) for `O(1)` lookup.
    ///
    /// Rejects empty `metas`, non-permutation `feature_order` (length mismatch, out-of-bounds,
    /// or duplicate feature index), invalid metadata entries, or bin-count overflow.
    pub fn from_metas_with_order(
        metas: &[FeatureColumnMeta],
        feature_order: &[usize],
    ) -> Result<Self> {
        const CTX: &str = "LeafHistLayout::from_metas_with_order";
        if metas.is_empty() {
            return Err(ArborError::InvalidData {
                context: CTX,
                reason: "feature metadata slice must be non-empty".to_string(),
            });
        }
        if feature_order.len() != metas.len() {
            return Err(ArborError::InvalidData {
                context: CTX,
                reason: format!(
                    "feature_order length ({}) must equal metas length ({})",
                    feature_order.len(),
                    metas.len()
                ),
            });
        }

        let n = metas.len();
        let mut seen = vec![false; n];
        let mut features = vec![
            FeatureHistSlotMeta {
                feature: 0,
                slot_offset: 0,
                num_bins: 0,
                padded_bins: 0,
                is_trivial: true,
            };
            n
        ];
        let mut cursor = 0usize;
        for &feature in feature_order {
            if feature >= n {
                return Err(ArborError::InvalidData {
                    context: CTX,
                    reason: format!("feature_order index {feature} out of bounds for {n} features"),
                });
            }
            if seen[feature] {
                return Err(ArborError::InvalidData {
                    context: CTX,
                    reason: format!("duplicate feature index {feature} in feature_order"),
                });
            }
            seen[feature] = true;

            let meta = &metas[feature];
            meta.validate()?;
            if meta.is_trivial {
                features[feature] = FeatureHistSlotMeta {
                    feature,
                    slot_offset: cursor,
                    num_bins: meta.num_bins,
                    padded_bins: 0,
                    is_trivial: true,
                };
            } else {
                let nb = usize::from(meta.num_bins);
                let padded_bins = nb.div_ceil(FEATURE_BIN_STRIDE) * FEATURE_BIN_STRIDE;
                let next_cursor =
                    cursor
                        .checked_add(padded_bins)
                        .ok_or_else(|| ArborError::InvalidConfig {
                            field: "total_padded_bins",
                            reason: "histogram layout total padded bin count overflows usize"
                                .to_string(),
                        })?;
                features[feature] = FeatureHistSlotMeta {
                    feature,
                    slot_offset: cursor,
                    num_bins: meta.num_bins,
                    padded_bins,
                    is_trivial: false,
                };
                cursor = next_cursor;
            }
        }

        let total_padded_bins = cursor.max(FEATURE_BIN_STRIDE);
        Ok(Self {
            features,
            total_padded_bins,
        })
    }

    /// Number of logical features described by this layout.
    #[inline]
    pub fn num_features(&self) -> usize {
        self.features.len()
    }

    /// All per-feature slot descriptors in feature-index order.
    #[inline]
    pub fn features(&self) -> &[FeatureHistSlotMeta] {
        &self.features
    }

    /// Returns the [`FeatureHistSlotMeta`] for `feature`.
    #[inline]
    pub fn feature_meta(&self, feature: usize) -> Result<FeatureHistSlotMeta> {
        self.features
            .get(feature)
            .copied()
            .ok_or_else(|| ArborError::InvalidData {
                context: "LeafHistLayout::feature_meta",
                reason: format!(
                    "feature index {feature} out of bounds for {} features",
                    self.features.len()
                ),
            })
    }

    /// Total padded bin count per leaf slot (always `>= 16` and a multiple of `16`).
    #[inline]
    pub fn total_padded_bins(&self) -> usize {
        self.total_padded_bins
    }

    /// Returns shared `(bins, counts)` sub-slices for `feature` within a leaf slot.
    ///
    /// For `Trivial` features (`padded_bins == 0`), returns empty slices `(&[], &[])`.
    pub fn slice_feature<'a>(
        &self,
        feature: usize,
        slot_bins: &'a [HistBin],
        slot_counts: &'a [u32],
    ) -> Result<(&'a [HistBin], &'a [u32])> {
        const CTX: &str = "LeafHistLayout::slice_feature";
        let meta = self.feature_meta(feature)?;
        if slot_bins.len() < self.total_padded_bins {
            return Err(ArborError::ShapeMismatch {
                context: CTX,
                expected: self.total_padded_bins,
                actual: slot_bins.len(),
            });
        }
        if slot_counts.len() < self.total_padded_bins {
            return Err(ArborError::ShapeMismatch {
                context: CTX,
                expected: self.total_padded_bins,
                actual: slot_counts.len(),
            });
        }
        if meta.is_trivial {
            return Ok((&[], &[]));
        }
        let start = meta.slot_offset;
        let end = start + usize::from(meta.num_bins);
        Ok((&slot_bins[start..end], &slot_counts[start..end]))
    }

    /// Returns mutable `(bins, counts)` sub-slices for `feature` within a leaf slot.
    ///
    /// For `Trivial` features (`padded_bins == 0`), returns empty slices `(&mut [], &mut [])`.
    pub fn slice_feature_mut<'a>(
        &self,
        feature: usize,
        slot_bins: &'a mut [HistBin],
        slot_counts: &'a mut [u32],
    ) -> Result<(&'a mut [HistBin], &'a mut [u32])> {
        const CTX: &str = "LeafHistLayout::slice_feature_mut";
        let meta = self.feature_meta(feature)?;
        if slot_bins.len() < self.total_padded_bins {
            return Err(ArborError::ShapeMismatch {
                context: CTX,
                expected: self.total_padded_bins,
                actual: slot_bins.len(),
            });
        }
        if slot_counts.len() < self.total_padded_bins {
            return Err(ArborError::ShapeMismatch {
                context: CTX,
                expected: self.total_padded_bins,
                actual: slot_counts.len(),
            });
        }
        if meta.is_trivial {
            return Ok((&mut [], &mut []));
        }
        let start = meta.slot_offset;
        let end = start + usize::from(meta.num_bins);
        Ok((&mut slot_bins[start..end], &mut slot_counts[start..end]))
    }
}

/// Exact 3-trigger numerical cancellation oracle using `sqrt()`.
///
/// Called only on the ultra-rare borderline, subnormal, extreme-magnitude, or true-cancellation
/// fallback path (and as the authoritative reference oracle in differential tests).
#[cold]
#[inline(never)]
pub(crate) fn check_bin_cancellation_exact(
    parent: HistBin,
    sibling: HistBin,
    diff: HistBin,
) -> bool {
    let dg = diff.sum_grad;
    let dh = diff.sum_hess;
    if !dg.is_finite() || !dh.is_finite() || dh < 0.0 {
        return true;
    }
    if parent.sum_hess > 0.0 && parent.sum_hess > CANCELLATION_RATIO_LIMIT * dh {
        return true;
    }
    let mg = parent.sum_grad.abs().max(sibling.sum_grad.abs());
    mg > CANCELLATION_RATIO_LIMIT * dg.abs().max(dh.max(0.0).sqrt())
}

/// Evaluates the exact 3-trigger numerical cancellation guard on a single non-empty (`dc > 0`) bin,
/// provably boolean-identical to [`check_bin_cancellation_exact`] while eliminating `sqrt()` on
/// `>99.99%` of bins via a two-sided IEEE-754 squared fast-accept check.
///
/// Returns `true` (`NeedsRecompute`) iff:
/// 1. `!dg.is_finite() || !dh.is_finite() || dh < 0.0` (non-finite or negative Hessian),
/// 2. `parent.sum_hess > 0.0 && parent.sum_hess > 2^20 * dh` (`> 20`-bit Hessian cancellation), or
/// 3. `max(|parent.sum_grad|, |sibling.sum_grad|) > 2^20 * max(|dg|, sqrt(max(dh, 0)))`
///    (zero-mean-safe `> 20`-bit outlier-gradient cancellation).
#[inline]
pub(crate) fn check_bin_cancellation(parent: HistBin, sibling: HistBin, diff: HistBin) -> bool {
    let dg = diff.sum_grad;
    let dh = diff.sum_hess;
    if !dg.is_finite() || !dh.is_finite() || dh < 0.0 {
        return true;
    }
    if parent.sum_hess > 0.0 && parent.sum_hess > CANCELLATION_RATIO_LIMIT * dh {
        return true;
    }
    let mg = parent.sum_grad.abs().max(sibling.sum_grad.abs());
    if mg <= CANCELLATION_RATIO_LIMIT * dg.abs() {
        return false;
    }
    if mg <= CANCELLATION_MG_SQ_LIMIT
        && dh >= f64::MIN_POSITIVE
        && mg * mg <= CANCELLATION_R2_SAFE * dh
    {
        return false;
    }
    check_bin_cancellation_exact(parent, sibling, diff)
}

#[cold]
#[inline(never)]
pub(crate) fn oob_row_error(context: &'static str, rid: u32, num_rows: usize) -> ArborError {
    ArborError::InvalidData {
        context,
        reason: format!("sample index {rid} out of bounds for num_rows={num_rows}"),
    }
}

#[cold]
#[inline(never)]
pub(crate) fn invalid_bin_error(
    context: &'static str,
    row_pos: usize,
    bin: u16,
    num_bins: u16,
) -> ArborError {
    ArborError::InvalidData {
        context,
        reason: format!(
            "bin value {bin} at position {row_pos} out of bounds for num_bins={num_bins}"
        ),
    }
}

#[cold]
#[inline(never)]
pub(crate) fn count_overflow_error(
    context: &'static str,
    bin_idx: usize,
    dst: u32,
    src: u32,
) -> ArborError {
    ArborError::InvalidData {
        context,
        reason: format!("bin count overflow at bin {bin_idx}: {dst} + {src} exceeds u32::MAX"),
    }
}

#[cold]
#[inline(never)]
pub(crate) fn count_underflow_error(
    context: &'static str,
    bin_idx: usize,
    parent: u32,
    built: u32,
) -> ArborError {
    ArborError::InvalidData {
        context,
        reason: format!(
            "bin count underflow at bin {bin_idx}: parent_count ({parent}) < built_count ({built})"
        ),
    }
}

/// Type alias for a cache-line-aligned per-worker mutable gradient output chunk.
type GradChunkSlot<'a, G> = CacheLineAligned<Mutex<Option<(usize, &'a mut [G])>>>;

fn gather_ordered_grads_generic<'a, G: GradSample>(
    ordered_buf: &'a mut OrderedGradBufGeneric<G>,
    source_grads: &[G],
    indices: &[u32],
    pool: &ThreadPool,
) -> Result<&'a [G]> {
    if indices.len() > ordered_buf.len() {
        return Err(ArborError::ShapeMismatch {
            context: "OrderedGradBuf",
            expected: ordered_buf.len(),
            actual: indices.len(),
        });
    }

    if indices.len() < PARALLEL_GATHER_MIN_ROWS || pool.num_threads() <= 1 {
        return ordered_buf.gather_from_indices(source_grads, indices);
    }

    let parts = pool
        .num_threads()
        .saturating_mul(4)
        .min(indices.len() / PARALLEL_GATHER_MIN_ROWS)
        .clamp(1, MAX_GATHER_SLOTS);
    if parts <= 1 {
        return ordered_buf.gather_from_indices(source_grads, indices);
    }

    let mut slots: [GradChunkSlot<'_, G>; MAX_GATHER_SLOTS] =
        [const { CacheLineAligned::new(Mutex::new(None)) }; MAX_GATHER_SLOTS];

    let total = indices.len();
    let base = total / parts;
    let rem = total % parts;
    let mut rest = &mut ordered_buf.as_mut_slice()[..total];
    let mut offset = 0usize;
    for (t, slot) in slots.iter_mut().take(parts).enumerate() {
        let len = base + usize::from(t < rem);
        let (head, tail) = rest.split_at_mut(len);
        *slot.get_mut().unwrap_or_else(|e| e.into_inner()) = Some((offset, head));
        offset += len;
        rest = tail;
    }

    let next_chunk = AtomicUsize::new(0);
    let first_oob_pos = AtomicUsize::new(usize::MAX);
    let eff_threads = pool.num_threads().min(parts);
    pool.broadcast_up_to(eff_threads, |_tid, _| {
        loop {
            let cid = next_chunk.fetch_add(1, Ordering::Relaxed);
            if cid >= parts {
                return;
            }
            let Some((start, dst_chunk)) =
                slots[cid].lock().unwrap_or_else(|e| e.into_inner()).take()
            else {
                continue;
            };
            if start >= first_oob_pos.load(Ordering::Relaxed) {
                return;
            }
            let chunk_len = dst_chunk.len();
            for (local_i, (dst, &raw_idx)) in dst_chunk
                .iter_mut()
                .zip(indices[start..start + chunk_len].iter())
                .enumerate()
            {
                if let Some(&gh) = source_grads.get(raw_idx as usize) {
                    *dst = gh;
                } else {
                    first_oob_pos.fetch_min(start + local_i, Ordering::Relaxed);
                    return;
                }
            }
        }
    });

    let bad_pos = first_oob_pos.load(Ordering::Relaxed);
    if bad_pos != usize::MAX {
        let bad_idx = indices[bad_pos] as usize;
        return Err(ArborError::InvalidData {
            context: "OrderedGradBuf",
            reason: format!(
                "sample index {bad_idx} out of bounds for source length {}",
                source_grads.len()
            ),
        });
    }

    Ok(&ordered_buf.as_slice()[..total])
}

/// Gathers leaf `(grad, hess)` pairs into `ordered_buf[..indices.len()]` with zero heap
/// allocations and deterministic earliest-index out-of-bounds detection across `pool`.
pub fn gather_ordered_grads<'a>(
    ordered_buf: &'a mut OrderedGradBuf,
    source_grads: &[GradHess],
    indices: &[u32],
    pool: &ThreadPool,
) -> Result<&'a [GradHess]> {
    gather_ordered_grads_generic(ordered_buf, source_grads, indices, pool)
}

/// High-precision [`GradHessF64`] counterpart to [`gather_ordered_grads`] (`0` heap allocations).
pub fn gather_ordered_grads_f64<'a>(
    ordered_buf: &'a mut OrderedGradBufF64,
    source_grads: &[GradHessF64],
    indices: &[u32],
    pool: &ThreadPool,
) -> Result<&'a [GradHessF64]> {
    gather_ordered_grads_generic(ordered_buf, source_grads, indices, pool)
}

/// Type alias for a cache-line-aligned per-worker fused gather + block-total chunk.
type FusedGatherSlot<'a, G> =
    CacheLineAligned<Mutex<Option<(usize, &'a mut [G], &'a mut [HistBin])>>>;

fn gather_ordered_grads_and_block_totals_generic<G: GradSample>(
    ordered_buf: &mut OrderedGradBufGeneric<G>,
    source_grads: &[G],
    indices: &[u32],
    block_size: usize,
    out_totals: &mut [HistBin],
    pool: &ThreadPool,
) -> Result<(usize, HistBin)> {
    const CTX: &str = "gather_ordered_grads_and_block_totals";
    if block_size == 0 {
        return Err(ArborError::InvalidConfig {
            field: "block_size",
            reason: "deterministic_row_block_size must be >= 1".to_string(),
        });
    }
    let total = indices.len();
    if total > ordered_buf.len() {
        return Err(ArborError::ShapeMismatch {
            context: CTX,
            expected: ordered_buf.len(),
            actual: total,
        });
    }
    if total == 0 {
        return Ok((0, HistBin::zero()));
    }
    let num_blocks = total.div_ceil(block_size);
    if out_totals.len() < num_blocks {
        return Err(ArborError::ShapeMismatch {
            context: CTX,
            expected: num_blocks,
            actual: out_totals.len(),
        });
    }

    if total < PARALLEL_GATHER_MIN_ROWS || pool.num_threads() <= 1 || num_blocks <= 1 {
        let dst_all = &mut ordered_buf.as_mut_slice()[..total];
        let mut leaf_total = HistBin::zero();
        for (blk, total_slot) in out_totals[..num_blocks].iter_mut().enumerate() {
            let b_start = blk * block_size;
            let b_end = (b_start + block_size).min(total);
            let mut acc = HistBin::zero();
            for (dst, &raw_idx) in dst_all[b_start..b_end]
                .iter_mut()
                .zip(indices[b_start..b_end].iter())
            {
                let Some(&gh) = source_grads.get(raw_idx as usize) else {
                    return Err(ArborError::InvalidData {
                        context: "OrderedGradBuf",
                        reason: format!(
                            "sample index {raw_idx} out of bounds for source length {}",
                            source_grads.len()
                        ),
                    });
                };
                *dst = gh;
                gh.accumulate_into(&mut acc);
            }
            *total_slot = acc;
            leaf_total.add_assign(acc);
        }
        return Ok((num_blocks, leaf_total));
    }

    let active_threads = (total / PARALLEL_GATHER_MIN_ROWS)
        .clamp(2, pool.num_threads())
        .min(num_blocks);
    let parts = active_threads
        .saturating_mul(2)
        .min(num_blocks)
        .min(MAX_GATHER_SLOTS);

    let mut slots: [FusedGatherSlot<'_, G>; MAX_GATHER_SLOTS] =
        [const { CacheLineAligned::new(Mutex::new(None)) }; MAX_GATHER_SLOTS];

    let base_blks = num_blocks / parts;
    let rem_blks = num_blocks % parts;
    let mut rest_grads = &mut ordered_buf.as_mut_slice()[..total];
    let mut rest_totals = &mut out_totals[..num_blocks];
    let mut blk_offset = 0usize;
    for (cid, slot) in slots.iter_mut().take(parts).enumerate() {
        let take_blks = base_blks + usize::from(cid < rem_blks);
        let row_start = blk_offset * block_size;
        let row_end = ((blk_offset + take_blks) * block_size).min(total);
        let take_rows = row_end - row_start;
        let (g_head, g_tail) = rest_grads.split_at_mut(take_rows);
        let (t_head, t_tail) = rest_totals.split_at_mut(take_blks);
        *slot.get_mut().unwrap_or_else(|e| e.into_inner()) = Some((blk_offset, g_head, t_head));
        blk_offset += take_blks;
        rest_grads = g_tail;
        rest_totals = t_tail;
    }

    let next_chunk = AtomicUsize::new(0);
    let first_oob_pos = AtomicUsize::new(usize::MAX);
    let eff_threads = active_threads.min(parts);
    pool.broadcast_up_to(eff_threads, |_tid, _| {
        loop {
            let cid = next_chunk.fetch_add(1, Ordering::Relaxed);
            if cid >= parts {
                return;
            }
            let Some((blk_start, dst_grads, dst_totals)) =
                slots[cid].lock().unwrap_or_else(|e| e.into_inner()).take()
            else {
                continue;
            };
            let chunk_row_start = blk_start * block_size;
            if chunk_row_start >= first_oob_pos.load(Ordering::Relaxed) {
                return;
            }
            let mut local_row_off = 0usize;
            for (local_b, total_slot) in dst_totals.iter_mut().enumerate() {
                let global_row_start = (blk_start + local_b) * block_size;
                let global_row_end = (global_row_start + block_size).min(total);
                let b_len = global_row_end - global_row_start;
                let mut acc = HistBin::zero();
                for (i, (dst, &raw_idx)) in dst_grads[local_row_off..local_row_off + b_len]
                    .iter_mut()
                    .zip(indices[global_row_start..global_row_end].iter())
                    .enumerate()
                {
                    if let Some(&gh) = source_grads.get(raw_idx as usize) {
                        *dst = gh;
                        gh.accumulate_into(&mut acc);
                    } else {
                        first_oob_pos.fetch_min(global_row_start + i, Ordering::Relaxed);
                        return;
                    }
                }
                *total_slot = acc;
                local_row_off += b_len;
            }
        }
    });

    let bad_pos = first_oob_pos.load(Ordering::Relaxed);
    if bad_pos != usize::MAX {
        let bad_idx = indices[bad_pos] as usize;
        return Err(ArborError::InvalidData {
            context: "OrderedGradBuf",
            reason: format!(
                "sample index {bad_idx} out of bounds for source length {}",
                source_grads.len()
            ),
        });
    }

    let mut leaf_total = HistBin::zero();
    for &bt in &out_totals[..num_blocks] {
        leaf_total.add_assign(bt);
    }
    Ok((num_blocks, leaf_total))
}

/// Fused single-barrier leaf gradient gather and fixed-block `(sum_grad, sum_hess)` totalizer.
///
/// Produces bit-for-bit (`0`-ULP) identical `ordered_buf[..indices.len()]`,
/// `out_totals[..num_blocks]`, and returned `(num_blocks, leaf_total)` across `1T == NT` while
/// halving thread-pool barriers and memory passes relative to separate gather + block-total calls.
pub fn gather_ordered_grads_and_block_totals(
    ordered_buf: &mut OrderedGradBuf,
    source_grads: &[GradHess],
    indices: &[u32],
    block_size: usize,
    out_totals: &mut [HistBin],
    pool: &ThreadPool,
) -> Result<(usize, HistBin)> {
    gather_ordered_grads_and_block_totals_generic(
        ordered_buf,
        source_grads,
        indices,
        block_size,
        out_totals,
        pool,
    )
}

/// High-precision [`GradHessF64`] counterpart to [`gather_ordered_grads_and_block_totals`].
pub fn gather_ordered_grads_and_block_totals_f64(
    ordered_buf: &mut OrderedGradBufF64,
    source_grads: &[GradHessF64],
    indices: &[u32],
    block_size: usize,
    out_totals: &mut [HistBin],
    pool: &ThreadPool,
) -> Result<(usize, HistBin)> {
    gather_ordered_grads_and_block_totals_generic(
        ordered_buf,
        source_grads,
        indices,
        block_size,
        out_totals,
        pool,
    )
}

#[inline]
#[allow(clippy::too_many_arguments)]
fn merge_4bufs_into_scalar<const OVERWRITE: bool>(
    b0: &[HistBin],
    b1: &[HistBin],
    b2: &[HistBin],
    b3: &[HistBin],
    c0: &[u32],
    c1: &[u32],
    c2: &[u32],
    c3: &[u32],
    nb: usize,
    out_hist: &mut [HistBin],
    out_counts: &mut [u32],
) {
    for b in 0..nb {
        let mut sum = b0[b];
        sum.add_assign(b1[b]);
        sum.add_assign(b2[b]);
        sum.add_assign(b3[b]);
        let csum = c0[b] + c1[b] + c2[b] + c3[b];
        if OVERWRITE {
            out_hist[b] = sum;
            out_counts[b] = csum;
        } else {
            out_hist[b].add_assign(sum);
            out_counts[b] += csum;
        }
    }
}

#[inline]
#[allow(clippy::too_many_arguments)]
fn merge_2bufs_into_scalar<const OVERWRITE: bool>(
    b0: &[HistBin],
    b1: &[HistBin],
    c0: &[u32],
    c1: &[u32],
    nb: usize,
    out_hist: &mut [HistBin],
    out_counts: &mut [u32],
) {
    for b in 0..nb {
        let mut sum = b0[b];
        sum.add_assign(b1[b]);
        let csum = c0[b] + c1[b];
        if OVERWRITE {
            out_hist[b] = sum;
            out_counts[b] = csum;
        } else {
            out_hist[b].add_assign(sum);
            out_counts[b] += csum;
        }
    }
}

/// Safe scalar contiguous `DenseU8` histogram builder supporting `OneBuf`/`TwoBuf`/`FourBuf`
/// and `OVERWRITE` (`0`-ULP reference matching AVX2).
fn build_histogram_dense_u8_contiguous_scalar_with_bufs<const OVERWRITE: bool, G: GradSample>(
    bins: &[u8],
    grads: &[G],
    num_bins: u16,
    bufs: HistAccumBufs,
    out_hist: &mut [HistBin],
    out_counts: &mut [u32],
) -> Result<()> {
    const CTX: &str = "build_histogram_dense_u8_contiguous";
    let nb = usize::from(num_bins);
    let n = bins.len();

    if OVERWRITE {
        out_hist[..nb].fill(HistBin::zero());
        out_counts[..nb].fill(0);
    }

    let (bin_chunks, bin_tail) = bins.as_chunks::<4>();
    let (gh_chunks, gh_tail) = grads.as_chunks::<4>();

    match bufs {
        HistAccumBufs::FourBuf if n >= (4 * nb).max(256) => {
            let mut buf0 = CacheLineAligned::new([HistBin::zero(); 256]);
            let mut buf1 = CacheLineAligned::new([HistBin::zero(); 256]);
            let mut buf2 = CacheLineAligned::new([HistBin::zero(); 256]);
            let mut buf3 = CacheLineAligned::new([HistBin::zero(); 256]);
            let mut cnt0 = CacheLineAligned::new([0u32; 256]);
            let mut cnt1 = CacheLineAligned::new([0u32; 256]);
            let mut cnt2 = CacheLineAligned::new([0u32; 256]);
            let mut cnt3 = CacheLineAligned::new([0u32; 256]);

            for (chunk_idx, (&b4, &gh4)) in bin_chunks.iter().zip(gh_chunks.iter()).enumerate() {
                if num_bins < 256 {
                    for (k, b) in b4.into_iter().enumerate() {
                        if u16::from(b) >= num_bins {
                            return Err(invalid_bin_error(
                                CTX,
                                chunk_idx * 4 + k,
                                u16::from(b),
                                num_bins,
                            ));
                        }
                    }
                }
                let i0 = usize::from(b4[0]);
                let i1 = usize::from(b4[1]);
                let i2 = usize::from(b4[2]);
                let i3 = usize::from(b4[3]);

                gh4[0].accumulate_into(&mut buf0.value[i0]);
                cnt0.value[i0] += 1;
                gh4[1].accumulate_into(&mut buf1.value[i1]);
                cnt1.value[i1] += 1;
                gh4[2].accumulate_into(&mut buf2.value[i2]);
                cnt2.value[i2] += 1;
                gh4[3].accumulate_into(&mut buf3.value[i3]);
                cnt3.value[i3] += 1;
            }

            merge_4bufs_into_scalar::<OVERWRITE>(
                &buf0.value,
                &buf1.value,
                &buf2.value,
                &buf3.value,
                &cnt0.value,
                &cnt1.value,
                &cnt2.value,
                &cnt3.value,
                nb,
                out_hist,
                out_counts,
            );
        }
        HistAccumBufs::TwoBuf if n >= (2 * nb).max(128) => {
            let mut buf0 = CacheLineAligned::new([HistBin::zero(); 256]);
            let mut buf1 = CacheLineAligned::new([HistBin::zero(); 256]);
            let mut cnt0 = CacheLineAligned::new([0u32; 256]);
            let mut cnt1 = CacheLineAligned::new([0u32; 256]);

            for (chunk_idx, (&b4, &gh4)) in bin_chunks.iter().zip(gh_chunks.iter()).enumerate() {
                if num_bins < 256 {
                    for (k, b) in b4.into_iter().enumerate() {
                        if u16::from(b) >= num_bins {
                            return Err(invalid_bin_error(
                                CTX,
                                chunk_idx * 4 + k,
                                u16::from(b),
                                num_bins,
                            ));
                        }
                    }
                }
                let i0 = usize::from(b4[0]);
                let i1 = usize::from(b4[1]);
                let i2 = usize::from(b4[2]);
                let i3 = usize::from(b4[3]);

                gh4[0].accumulate_into(&mut buf0.value[i0]);
                cnt0.value[i0] += 1;
                gh4[1].accumulate_into(&mut buf1.value[i1]);
                cnt1.value[i1] += 1;
                gh4[2].accumulate_into(&mut buf0.value[i2]);
                cnt0.value[i2] += 1;
                gh4[3].accumulate_into(&mut buf1.value[i3]);
                cnt1.value[i3] += 1;
            }

            merge_2bufs_into_scalar::<OVERWRITE>(
                &buf0.value,
                &buf1.value,
                &cnt0.value,
                &cnt1.value,
                nb,
                out_hist,
                out_counts,
            );
        }
        _ => {
            for (chunk_idx, (&b4, &gh4)) in bin_chunks.iter().zip(gh_chunks.iter()).enumerate() {
                if num_bins < 256 {
                    for (k, b) in b4.into_iter().enumerate() {
                        if u16::from(b) >= num_bins {
                            return Err(invalid_bin_error(
                                CTX,
                                chunk_idx * 4 + k,
                                u16::from(b),
                                num_bins,
                            ));
                        }
                    }
                }
                let i0 = usize::from(b4[0]);
                let i1 = usize::from(b4[1]);
                let i2 = usize::from(b4[2]);
                let i3 = usize::from(b4[3]);

                gh4[0].accumulate_into(&mut out_hist[i0]);
                out_counts[i0] += 1;
                gh4[1].accumulate_into(&mut out_hist[i1]);
                out_counts[i1] += 1;
                gh4[2].accumulate_into(&mut out_hist[i2]);
                out_counts[i2] += 1;
                gh4[3].accumulate_into(&mut out_hist[i3]);
                out_counts[i3] += 1;
            }
        }
    }

    let tail_base = bin_chunks.len() * 4;
    for (k, (&b, &gh)) in bin_tail.iter().zip(gh_tail.iter()).enumerate() {
        if u16::from(b) >= num_bins {
            return Err(invalid_bin_error(
                CTX,
                tail_base + k,
                u16::from(b),
                num_bins,
            ));
        }
        let idx = usize::from(b);
        gh.accumulate_into(&mut out_hist[idx]);
        out_counts[idx] += 1;
    }

    Ok(())
}

/// Safe scalar indexed `DenseU8` histogram builder supporting `OneBuf`/`TwoBuf`/`FourBuf`
/// and `OVERWRITE` (`0`-ULP reference matching AVX2).
fn build_histogram_dense_u8_indexed_scalar_with_bufs<const OVERWRITE: bool, G: GradSample>(
    bins: &[u8],
    indices: &[u32],
    ordered_grads: &[G],
    num_bins: u16,
    bufs: HistAccumBufs,
    out_hist: &mut [HistBin],
    out_counts: &mut [u32],
) -> Result<()> {
    const CTX: &str = "build_histogram_dense_u8_indexed";
    let nb = usize::from(num_bins);
    let n = indices.len();
    let bins_len = bins.len();

    if OVERWRITE {
        out_hist[..nb].fill(HistBin::zero());
        out_counts[..nb].fill(0);
    }

    let (idx_chunks, idx_tail) = indices.as_chunks::<4>();
    let (gh_chunks, gh_tail) = ordered_grads.as_chunks::<4>();

    match bufs {
        HistAccumBufs::FourBuf if n >= (4 * nb).max(256) => {
            let mut buf0 = CacheLineAligned::new([HistBin::zero(); 256]);
            let mut buf1 = CacheLineAligned::new([HistBin::zero(); 256]);
            let mut buf2 = CacheLineAligned::new([HistBin::zero(); 256]);
            let mut buf3 = CacheLineAligned::new([HistBin::zero(); 256]);
            let mut cnt0 = CacheLineAligned::new([0u32; 256]);
            let mut cnt1 = CacheLineAligned::new([0u32; 256]);
            let mut cnt2 = CacheLineAligned::new([0u32; 256]);
            let mut cnt3 = CacheLineAligned::new([0u32; 256]);

            for (chunk_idx, (&idx4, &gh4)) in idx_chunks.iter().zip(gh_chunks.iter()).enumerate() {
                let mut b4 = [0u8; 4];
                for k in 0..4 {
                    let rid = idx4[k];
                    let Some(&b) = bins.get(rid as usize) else {
                        return Err(oob_row_error(CTX, rid, bins_len));
                    };
                    if u16::from(b) >= num_bins {
                        return Err(invalid_bin_error(
                            CTX,
                            chunk_idx * 4 + k,
                            u16::from(b),
                            num_bins,
                        ));
                    }
                    b4[k] = b;
                }

                let i0 = usize::from(b4[0]);
                let i1 = usize::from(b4[1]);
                let i2 = usize::from(b4[2]);
                let i3 = usize::from(b4[3]);

                gh4[0].accumulate_into(&mut buf0.value[i0]);
                cnt0.value[i0] += 1;
                gh4[1].accumulate_into(&mut buf1.value[i1]);
                cnt1.value[i1] += 1;
                gh4[2].accumulate_into(&mut buf2.value[i2]);
                cnt2.value[i2] += 1;
                gh4[3].accumulate_into(&mut buf3.value[i3]);
                cnt3.value[i3] += 1;
            }

            merge_4bufs_into_scalar::<OVERWRITE>(
                &buf0.value,
                &buf1.value,
                &buf2.value,
                &buf3.value,
                &cnt0.value,
                &cnt1.value,
                &cnt2.value,
                &cnt3.value,
                nb,
                out_hist,
                out_counts,
            );
        }
        HistAccumBufs::TwoBuf if n >= (2 * nb).max(128) => {
            let mut buf0 = CacheLineAligned::new([HistBin::zero(); 256]);
            let mut buf1 = CacheLineAligned::new([HistBin::zero(); 256]);
            let mut cnt0 = CacheLineAligned::new([0u32; 256]);
            let mut cnt1 = CacheLineAligned::new([0u32; 256]);

            for (chunk_idx, (&idx4, &gh4)) in idx_chunks.iter().zip(gh_chunks.iter()).enumerate() {
                let mut b4 = [0u8; 4];
                for k in 0..4 {
                    let rid = idx4[k];
                    let Some(&b) = bins.get(rid as usize) else {
                        return Err(oob_row_error(CTX, rid, bins_len));
                    };
                    if u16::from(b) >= num_bins {
                        return Err(invalid_bin_error(
                            CTX,
                            chunk_idx * 4 + k,
                            u16::from(b),
                            num_bins,
                        ));
                    }
                    b4[k] = b;
                }

                let i0 = usize::from(b4[0]);
                let i1 = usize::from(b4[1]);
                let i2 = usize::from(b4[2]);
                let i3 = usize::from(b4[3]);

                gh4[0].accumulate_into(&mut buf0.value[i0]);
                cnt0.value[i0] += 1;
                gh4[1].accumulate_into(&mut buf1.value[i1]);
                cnt1.value[i1] += 1;
                gh4[2].accumulate_into(&mut buf0.value[i2]);
                cnt0.value[i2] += 1;
                gh4[3].accumulate_into(&mut buf1.value[i3]);
                cnt1.value[i3] += 1;
            }

            merge_2bufs_into_scalar::<OVERWRITE>(
                &buf0.value,
                &buf1.value,
                &cnt0.value,
                &cnt1.value,
                nb,
                out_hist,
                out_counts,
            );
        }
        _ => {
            for (chunk_idx, (&idx4, &gh4)) in idx_chunks.iter().zip(gh_chunks.iter()).enumerate() {
                let mut b4 = [0u8; 4];
                for k in 0..4 {
                    let rid = idx4[k];
                    let Some(&b) = bins.get(rid as usize) else {
                        return Err(oob_row_error(CTX, rid, bins_len));
                    };
                    if u16::from(b) >= num_bins {
                        return Err(invalid_bin_error(
                            CTX,
                            chunk_idx * 4 + k,
                            u16::from(b),
                            num_bins,
                        ));
                    }
                    b4[k] = b;
                }

                let i0 = usize::from(b4[0]);
                let i1 = usize::from(b4[1]);
                let i2 = usize::from(b4[2]);
                let i3 = usize::from(b4[3]);

                gh4[0].accumulate_into(&mut out_hist[i0]);
                out_counts[i0] += 1;
                gh4[1].accumulate_into(&mut out_hist[i1]);
                out_counts[i1] += 1;
                gh4[2].accumulate_into(&mut out_hist[i2]);
                out_counts[i2] += 1;
                gh4[3].accumulate_into(&mut out_hist[i3]);
                out_counts[i3] += 1;
            }
        }
    }

    let tail_base = idx_chunks.len() * 4;
    for (k, (&rid, &gh)) in idx_tail.iter().zip(gh_tail.iter()).enumerate() {
        let Some(&b) = bins.get(rid as usize) else {
            return Err(oob_row_error(CTX, rid, bins_len));
        };
        if u16::from(b) >= num_bins {
            return Err(invalid_bin_error(
                CTX,
                tail_base + k,
                u16::from(b),
                num_bins,
            ));
        }
        let idx = usize::from(b);
        gh.accumulate_into(&mut out_hist[idx]);
        out_counts[idx] += 1;
    }

    Ok(())
}

#[inline]
pub(crate) fn unpack_u4_nibble(packed_bins: &[u8], row: usize) -> u8 {
    (packed_bins[row >> 1] >> ((row & 1) << 2)) & 0x0F
}

#[cold]
#[inline(never)]
fn first_invalid_bin_u4_range(
    context: &'static str,
    packed_bins: &[u8],
    start: usize,
    pos_base: usize,
    count: usize,
    num_bins: u16,
) -> ArborError {
    for k in 0..count {
        let b = u16::from(unpack_u4_nibble(packed_bins, start + pos_base + k));
        if b >= num_bins {
            return invalid_bin_error(context, pos_base + k, b, num_bins);
        }
    }
    invalid_bin_error(context, pos_base, num_bins, num_bins)
}

#[cold]
#[inline(never)]
fn first_oob_or_invalid_u4_indexed_4(
    context: &'static str,
    packed_bins: &[u8],
    num_rows: usize,
    idx4: [u32; 4],
    pos_base: usize,
    num_bins: u16,
) -> ArborError {
    for (k, rid) in idx4.into_iter().enumerate() {
        if (rid as usize) >= num_rows {
            return oob_row_error(context, rid, num_rows);
        }
        let b = u16::from(unpack_u4_nibble(packed_bins, rid as usize));
        if b >= num_bins {
            return invalid_bin_error(context, pos_base + k, b, num_bins);
        }
    }
    oob_row_error(context, idx4[0], num_rows)
}

#[cold]
#[inline(never)]
fn first_invalid_bin_u8_4(
    context: &'static str,
    b4: [u8; 4],
    pos_base: usize,
    num_bins: u16,
) -> ArborError {
    for (k, b) in b4.into_iter().enumerate() {
        if u16::from(b) >= num_bins {
            return invalid_bin_error(context, pos_base + k, u16::from(b), num_bins);
        }
    }
    invalid_bin_error(context, pos_base, num_bins, num_bins)
}

#[cold]
#[inline(never)]
fn first_invalid_bin_u16_4(
    context: &'static str,
    b4: [u16; 4],
    pos_base: usize,
    num_bins: u16,
) -> ArborError {
    for (k, b) in b4.into_iter().enumerate() {
        if b >= num_bins {
            return invalid_bin_error(context, pos_base + k, b, num_bins);
        }
    }
    invalid_bin_error(context, pos_base, num_bins, num_bins)
}

#[cold]
#[inline(never)]
fn first_oob_or_invalid_u8_indexed_4(
    context: &'static str,
    bins: &[u8],
    idx4: [u32; 4],
    pos_base: usize,
    num_bins: u16,
) -> ArborError {
    let bins_len = bins.len();
    for (k, rid) in idx4.into_iter().enumerate() {
        let Some(&b) = bins.get(rid as usize) else {
            return oob_row_error(context, rid, bins_len);
        };
        if u16::from(b) >= num_bins {
            return invalid_bin_error(context, pos_base + k, u16::from(b), num_bins);
        }
    }
    oob_row_error(context, idx4[0], bins_len)
}

#[cold]
#[inline(never)]
fn first_oob_or_invalid_u16_indexed_4(
    context: &'static str,
    bins: &[u16],
    idx4: [u32; 4],
    pos_base: usize,
    num_bins: u16,
) -> ArborError {
    let bins_len = bins.len();
    for (k, rid) in idx4.into_iter().enumerate() {
        let Some(&b) = bins.get(rid as usize) else {
            return oob_row_error(context, rid, bins_len);
        };
        if b >= num_bins {
            return invalid_bin_error(context, pos_base + k, b, num_bins);
        }
    }
    oob_row_error(context, idx4[0], bins_len)
}

/// Monomorphized safe contiguous `DenseU4` histogram builder supporting `OneBuf`/`TwoBuf`/`FourBuf`
/// and `OVERWRITE` (`FULL_U4 == (num_bins == 16)`, `0`-ULP bit-exact across `Scalar` and `Avx2`).
#[allow(clippy::too_many_arguments)]
fn build_dense_u4_contiguous_scalar_monomorph<
    const FULL_U4: bool,
    const OVERWRITE: bool,
    G: GradSample,
>(
    packed_bins: &[u8],
    row_range: Range<usize>,
    grads: &[G],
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
            let mut buf0 = CacheLineAligned::new([HistBin::zero(); 16]);
            let mut buf1 = CacheLineAligned::new([HistBin::zero(); 16]);
            let mut buf2 = CacheLineAligned::new([HistBin::zero(); 16]);
            let mut buf3 = CacheLineAligned::new([HistBin::zero(); 16]);
            let mut cnt0 = CacheLineAligned::new([0u32; 16]);
            let mut cnt1 = CacheLineAligned::new([0u32; 16]);
            let mut cnt2 = CacheLineAligned::new([0u32; 16]);
            let mut cnt3 = CacheLineAligned::new([0u32; 16]);

            if (start & 1) == 0 {
                let start_byte = start >> 1;
                let n_octs = n / 8;
                let (byte_octs, byte_rem) =
                    packed_bins[start_byte..start_byte + n_quads * 2].as_chunks::<4>();
                let (gh_octs, _) = grads[..n_octs * 8].as_chunks::<8>();
                let swar_bias: u64 = if FULL_U4 {
                    0
                } else {
                    u64::from_le_bytes([16u8 - nb_u8; 8])
                };

                for (oct_idx, (bytes4, gh8)) in byte_octs.iter().zip(gh_octs.iter()).enumerate() {
                    if !FULL_U4 {
                        let raw32 = u32::from_le_bytes(*bytes4);
                        let lo4 = u64::from(raw32 & 0x0F0F_0F0F);
                        let hi4 = u64::from((raw32 >> 4) & 0x0F0F_0F0F);
                        let all8 = lo4 | (hi4 << 32);
                        if (all8.wrapping_add(swar_bias) & 0x1010_1010_1010_1010) != 0 {
                            return Err(first_invalid_bin_u4_range(
                                CTX,
                                packed_bins,
                                start,
                                oct_idx * 8,
                                8,
                                num_bins,
                            ));
                        }
                    }

                    let [byte0, byte1, byte2, byte3] = *bytes4;
                    let i0 = usize::from(byte0 & 0x0F);
                    let i1 = usize::from(byte0 >> 4);
                    let i2 = usize::from(byte1 & 0x0F);
                    let i3 = usize::from(byte1 >> 4);
                    let i4 = usize::from(byte2 & 0x0F);
                    let i5 = usize::from(byte2 >> 4);
                    let i6 = usize::from(byte3 & 0x0F);
                    let i7 = usize::from(byte3 >> 4);

                    gh8[0].accumulate_into(&mut buf0.value[i0]);
                    cnt0.value[i0] += 1;
                    gh8[1].accumulate_into(&mut buf1.value[i1]);
                    cnt1.value[i1] += 1;
                    gh8[2].accumulate_into(&mut buf2.value[i2]);
                    cnt2.value[i2] += 1;
                    gh8[3].accumulate_into(&mut buf3.value[i3]);
                    cnt3.value[i3] += 1;

                    gh8[4].accumulate_into(&mut buf0.value[i4]);
                    cnt0.value[i4] += 1;
                    gh8[5].accumulate_into(&mut buf1.value[i5]);
                    cnt1.value[i5] += 1;
                    gh8[6].accumulate_into(&mut buf2.value[i6]);
                    cnt2.value[i6] += 1;
                    gh8[7].accumulate_into(&mut buf3.value[i7]);
                    cnt3.value[i7] += 1;
                }

                if byte_rem.len() == 2 {
                    let pos = n_octs * 8;
                    let byte0 = byte_rem[0];
                    let byte1 = byte_rem[1];
                    let b0 = byte0 & 0x0F;
                    let b1 = byte0 >> 4;
                    let b2 = byte1 & 0x0F;
                    let b3 = byte1 >> 4;
                    if !FULL_U4 && b0.max(b1).max(b2).max(b3) >= nb_u8 {
                        return Err(first_invalid_bin_u4_range(
                            CTX,
                            packed_bins,
                            start,
                            pos,
                            4,
                            num_bins,
                        ));
                    }
                    let i0 = usize::from(b0);
                    let i1 = usize::from(b1);
                    let i2 = usize::from(b2);
                    let i3 = usize::from(b3);
                    let gh4 = &grads[pos..pos + 4];
                    gh4[0].accumulate_into(&mut buf0.value[i0]);
                    cnt0.value[i0] += 1;
                    gh4[1].accumulate_into(&mut buf1.value[i1]);
                    cnt1.value[i1] += 1;
                    gh4[2].accumulate_into(&mut buf2.value[i2]);
                    cnt2.value[i2] += 1;
                    gh4[3].accumulate_into(&mut buf3.value[i3]);
                    cnt3.value[i3] += 1;
                }
            } else {
                let odd_bytes = &packed_bins[(start >> 1)..(start + tail_base).div_ceil(2)];
                let (gh_quads, _) = grads[..tail_base].as_chunks::<4>();
                for (q_idx, gh4) in gh_quads.iter().enumerate() {
                    let base_b = q_idx * 2;
                    let b0 = odd_bytes[base_b] >> 4;
                    let mid = odd_bytes[base_b + 1];
                    let b1 = mid & 0x0F;
                    let b2 = mid >> 4;
                    let b3 = odd_bytes[base_b + 2] & 0x0F;
                    if !FULL_U4 && b0.max(b1).max(b2).max(b3) >= nb_u8 {
                        return Err(first_invalid_bin_u4_range(
                            CTX,
                            packed_bins,
                            start,
                            q_idx * 4,
                            4,
                            num_bins,
                        ));
                    }
                    let i0 = usize::from(b0);
                    let i1 = usize::from(b1);
                    let i2 = usize::from(b2);
                    let i3 = usize::from(b3);

                    gh4[0].accumulate_into(&mut buf0.value[i0]);
                    cnt0.value[i0] += 1;
                    gh4[1].accumulate_into(&mut buf1.value[i1]);
                    cnt1.value[i1] += 1;
                    gh4[2].accumulate_into(&mut buf2.value[i2]);
                    cnt2.value[i2] += 1;
                    gh4[3].accumulate_into(&mut buf3.value[i3]);
                    cnt3.value[i3] += 1;
                }
            }

            merge_4bufs_into_scalar::<OVERWRITE>(
                &buf0.value,
                &buf1.value,
                &buf2.value,
                &buf3.value,
                &cnt0.value,
                &cnt1.value,
                &cnt2.value,
                &cnt3.value,
                nb,
                out_hist,
                out_counts,
            );
        } else {
            let mut buf0 = CacheLineAligned::new([HistBin::zero(); 16]);
            let mut buf1 = CacheLineAligned::new([HistBin::zero(); 16]);
            let mut cnt0 = CacheLineAligned::new([0u32; 16]);
            let mut cnt1 = CacheLineAligned::new([0u32; 16]);
            let (gh_quads, _) = grads[..tail_base].as_chunks::<4>();
            for (q_idx, gh4) in gh_quads.iter().enumerate() {
                let pos = q_idx * 4;
                let r = start + pos;
                let b0 = unpack_u4_nibble(packed_bins, r);
                let b1 = unpack_u4_nibble(packed_bins, r + 1);
                let b2 = unpack_u4_nibble(packed_bins, r + 2);
                let b3 = unpack_u4_nibble(packed_bins, r + 3);
                if !FULL_U4 && b0.max(b1).max(b2).max(b3) >= nb_u8 {
                    return Err(first_invalid_bin_u4_range(
                        CTX,
                        packed_bins,
                        start,
                        pos,
                        4,
                        num_bins,
                    ));
                }
                let i0 = usize::from(b0);
                let i1 = usize::from(b1);
                let i2 = usize::from(b2);
                let i3 = usize::from(b3);
                gh4[0].accumulate_into(&mut buf0.value[i0]);
                cnt0.value[i0] += 1;
                gh4[1].accumulate_into(&mut buf1.value[i1]);
                cnt1.value[i1] += 1;
                gh4[2].accumulate_into(&mut buf0.value[i2]);
                cnt0.value[i2] += 1;
                gh4[3].accumulate_into(&mut buf1.value[i3]);
                cnt1.value[i3] += 1;
            }
            merge_2bufs_into_scalar::<OVERWRITE>(
                &buf0.value,
                &buf1.value,
                &cnt0.value,
                &cnt1.value,
                nb,
                out_hist,
                out_counts,
            );
        }

        for (k, &gh) in grads[tail_base..].iter().enumerate() {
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
            gh.accumulate_into(&mut out_hist[idx]);
            out_counts[idx] += 1;
        }
    } else {
        let mut pos = 0usize;
        if n > 0 && (start & 1) == 1 {
            let b = packed_bins[start >> 1] >> 4;
            if !FULL_U4 && b >= nb_u8 {
                return Err(invalid_bin_error(CTX, 0, u16::from(b), num_bins));
            }
            let idx = usize::from(b);
            grads[0].accumulate_into(&mut out_hist[idx]);
            out_counts[idx] += 1;
            pos = 1;
        }
        let rem = n - pos;
        let pairs = rem / 2;
        let byte_start = (start + pos) >> 1;
        let (gh_pairs, gh_odd) = grads[pos..].as_chunks::<2>();
        for (p_idx, (&byte, gh2)) in packed_bins[byte_start..byte_start + pairs]
            .iter()
            .zip(gh_pairs.iter())
            .enumerate()
        {
            let b0 = byte & 0x0F;
            let b1 = byte >> 4;
            if !FULL_U4 && b0.max(b1) >= nb_u8 {
                let p_pos = pos + p_idx * 2;
                return Err(first_invalid_bin_u4_range(
                    CTX,
                    packed_bins,
                    start,
                    p_pos,
                    2,
                    num_bins,
                ));
            }
            let i0 = usize::from(b0);
            let i1 = usize::from(b1);
            gh2[0].accumulate_into(&mut out_hist[i0]);
            out_counts[i0] += 1;
            gh2[1].accumulate_into(&mut out_hist[i1]);
            out_counts[i1] += 1;
        }
        if let Some(&gh) = gh_odd.first() {
            let last_pos = pos + pairs * 2;
            let b = packed_bins[byte_start + pairs] & 0x0F;
            if !FULL_U4 && b >= nb_u8 {
                return Err(invalid_bin_error(CTX, last_pos, u16::from(b), num_bins));
            }
            let idx = usize::from(b);
            gh.accumulate_into(&mut out_hist[idx]);
            out_counts[idx] += 1;
        }
    }

    Ok(())
}

/// Safe scalar contiguous `DenseU4` histogram builder (`OneBuf`/`TwoBuf`/`FourBuf`, `overwrite`).
#[allow(clippy::too_many_arguments)]
fn build_histogram_dense_u4_contiguous_scalar_with_bufs<G: GradSample>(
    packed_bins: &[u8],
    row_range: Range<usize>,
    grads: &[G],
    num_bins: u16,
    bufs: HistAccumBufs,
    overwrite: bool,
    out_hist: &mut [HistBin],
    out_counts: &mut [u32],
) -> Result<()> {
    match (num_bins == 16, overwrite) {
        (true, true) => build_dense_u4_contiguous_scalar_monomorph::<true, true, G>(
            packed_bins,
            row_range,
            grads,
            num_bins,
            bufs,
            out_hist,
            out_counts,
        ),
        (true, false) => build_dense_u4_contiguous_scalar_monomorph::<true, false, G>(
            packed_bins,
            row_range,
            grads,
            num_bins,
            bufs,
            out_hist,
            out_counts,
        ),
        (false, true) => build_dense_u4_contiguous_scalar_monomorph::<false, true, G>(
            packed_bins,
            row_range,
            grads,
            num_bins,
            bufs,
            out_hist,
            out_counts,
        ),
        (false, false) => build_dense_u4_contiguous_scalar_monomorph::<false, false, G>(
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

/// Monomorphized safe indexed `DenseU4` histogram builder (`OneBuf`/`TwoBuf`/`FourBuf`, `OVERWRITE`).
#[allow(clippy::too_many_arguments)]
fn build_dense_u4_indexed_scalar_monomorph<
    const FULL_U4: bool,
    const OVERWRITE: bool,
    G: GradSample,
>(
    packed_bins: &[u8],
    num_rows: usize,
    indices: &[u32],
    ordered_grads: &[G],
    num_bins: u16,
    bufs: HistAccumBufs,
    out_hist: &mut [HistBin],
    out_counts: &mut [u32],
) -> Result<()> {
    const CTX: &str = "build_histogram_dense_u4_indexed";
    let nb = usize::from(num_bins);
    let nb_u8 = if FULL_U4 { 16u8 } else { num_bins as u8 };
    let n = indices.len();

    if OVERWRITE {
        out_hist[..nb].fill(HistBin::zero());
        out_counts[..nb].fill(0);
    }

    let use_4buf = matches!(bufs, HistAccumBufs::FourBuf) && n >= (4 * nb).max(64);
    let use_2buf = matches!(bufs, HistAccumBufs::TwoBuf) && n >= (2 * nb).max(64);
    let (idx_chunks, idx_tail) = indices.as_chunks::<4>();
    let (gh_chunks, gh_tail) = ordered_grads.as_chunks::<4>();

    if use_4buf || use_2buf {
        if use_4buf {
            let mut buf0 = CacheLineAligned::new([HistBin::zero(); 16]);
            let mut buf1 = CacheLineAligned::new([HistBin::zero(); 16]);
            let mut buf2 = CacheLineAligned::new([HistBin::zero(); 16]);
            let mut buf3 = CacheLineAligned::new([HistBin::zero(); 16]);
            let mut cnt0 = CacheLineAligned::new([0u32; 16]);
            let mut cnt1 = CacheLineAligned::new([0u32; 16]);
            let mut cnt2 = CacheLineAligned::new([0u32; 16]);
            let mut cnt3 = CacheLineAligned::new([0u32; 16]);

            for (chunk_idx, (&idx4, &gh4)) in idx_chunks.iter().zip(gh_chunks.iter()).enumerate() {
                let r0 = idx4[0] as usize;
                let r1 = idx4[1] as usize;
                let r2 = idx4[2] as usize;
                let r3 = idx4[3] as usize;
                if r0 >= num_rows || r1 >= num_rows || r2 >= num_rows || r3 >= num_rows {
                    return Err(first_oob_or_invalid_u4_indexed_4(
                        CTX,
                        packed_bins,
                        num_rows,
                        idx4,
                        chunk_idx * 4,
                        num_bins,
                    ));
                }
                let b0 = (packed_bins[r0 >> 1] >> ((r0 & 1) << 2)) & 0x0F;
                let b1 = (packed_bins[r1 >> 1] >> ((r1 & 1) << 2)) & 0x0F;
                let b2 = (packed_bins[r2 >> 1] >> ((r2 & 1) << 2)) & 0x0F;
                let b3 = (packed_bins[r3 >> 1] >> ((r3 & 1) << 2)) & 0x0F;
                if !FULL_U4 && b0.max(b1).max(b2).max(b3) >= nb_u8 {
                    return Err(first_oob_or_invalid_u4_indexed_4(
                        CTX,
                        packed_bins,
                        num_rows,
                        idx4,
                        chunk_idx * 4,
                        num_bins,
                    ));
                }
                let i0 = usize::from(b0);
                let i1 = usize::from(b1);
                let i2 = usize::from(b2);
                let i3 = usize::from(b3);

                gh4[0].accumulate_into(&mut buf0.value[i0]);
                cnt0.value[i0] += 1;
                gh4[1].accumulate_into(&mut buf1.value[i1]);
                cnt1.value[i1] += 1;
                gh4[2].accumulate_into(&mut buf2.value[i2]);
                cnt2.value[i2] += 1;
                gh4[3].accumulate_into(&mut buf3.value[i3]);
                cnt3.value[i3] += 1;
            }

            merge_4bufs_into_scalar::<OVERWRITE>(
                &buf0.value,
                &buf1.value,
                &buf2.value,
                &buf3.value,
                &cnt0.value,
                &cnt1.value,
                &cnt2.value,
                &cnt3.value,
                nb,
                out_hist,
                out_counts,
            );
        } else {
            let mut buf0 = CacheLineAligned::new([HistBin::zero(); 16]);
            let mut buf1 = CacheLineAligned::new([HistBin::zero(); 16]);
            let mut cnt0 = CacheLineAligned::new([0u32; 16]);
            let mut cnt1 = CacheLineAligned::new([0u32; 16]);

            for (chunk_idx, (&idx4, &gh4)) in idx_chunks.iter().zip(gh_chunks.iter()).enumerate() {
                let r0 = idx4[0] as usize;
                let r1 = idx4[1] as usize;
                let r2 = idx4[2] as usize;
                let r3 = idx4[3] as usize;
                if r0 >= num_rows || r1 >= num_rows || r2 >= num_rows || r3 >= num_rows {
                    return Err(first_oob_or_invalid_u4_indexed_4(
                        CTX,
                        packed_bins,
                        num_rows,
                        idx4,
                        chunk_idx * 4,
                        num_bins,
                    ));
                }
                let b0 = (packed_bins[r0 >> 1] >> ((r0 & 1) << 2)) & 0x0F;
                let b1 = (packed_bins[r1 >> 1] >> ((r1 & 1) << 2)) & 0x0F;
                let b2 = (packed_bins[r2 >> 1] >> ((r2 & 1) << 2)) & 0x0F;
                let b3 = (packed_bins[r3 >> 1] >> ((r3 & 1) << 2)) & 0x0F;
                if !FULL_U4 && b0.max(b1).max(b2).max(b3) >= nb_u8 {
                    return Err(first_oob_or_invalid_u4_indexed_4(
                        CTX,
                        packed_bins,
                        num_rows,
                        idx4,
                        chunk_idx * 4,
                        num_bins,
                    ));
                }
                let i0 = usize::from(b0);
                let i1 = usize::from(b1);
                let i2 = usize::from(b2);
                let i3 = usize::from(b3);

                gh4[0].accumulate_into(&mut buf0.value[i0]);
                cnt0.value[i0] += 1;
                gh4[1].accumulate_into(&mut buf1.value[i1]);
                cnt1.value[i1] += 1;
                gh4[2].accumulate_into(&mut buf0.value[i2]);
                cnt0.value[i2] += 1;
                gh4[3].accumulate_into(&mut buf1.value[i3]);
                cnt1.value[i3] += 1;
            }

            merge_2bufs_into_scalar::<OVERWRITE>(
                &buf0.value,
                &buf1.value,
                &cnt0.value,
                &cnt1.value,
                nb,
                out_hist,
                out_counts,
            );
        }

        let tail_base = idx_chunks.len() * 4;
        for (k, (&rid, &gh)) in idx_tail.iter().zip(gh_tail.iter()).enumerate() {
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
            gh.accumulate_into(&mut out_hist[idx]);
            out_counts[idx] += 1;
        }
    } else {
        for (chunk_idx, (&idx4, &gh4)) in idx_chunks.iter().zip(gh_chunks.iter()).enumerate() {
            let r0 = idx4[0] as usize;
            let r1 = idx4[1] as usize;
            let r2 = idx4[2] as usize;
            let r3 = idx4[3] as usize;
            if r0 >= num_rows || r1 >= num_rows || r2 >= num_rows || r3 >= num_rows {
                return Err(first_oob_or_invalid_u4_indexed_4(
                    CTX,
                    packed_bins,
                    num_rows,
                    idx4,
                    chunk_idx * 4,
                    num_bins,
                ));
            }
            let b0 = (packed_bins[r0 >> 1] >> ((r0 & 1) << 2)) & 0x0F;
            let b1 = (packed_bins[r1 >> 1] >> ((r1 & 1) << 2)) & 0x0F;
            let b2 = (packed_bins[r2 >> 1] >> ((r2 & 1) << 2)) & 0x0F;
            let b3 = (packed_bins[r3 >> 1] >> ((r3 & 1) << 2)) & 0x0F;
            if !FULL_U4 && b0.max(b1).max(b2).max(b3) >= nb_u8 {
                return Err(first_oob_or_invalid_u4_indexed_4(
                    CTX,
                    packed_bins,
                    num_rows,
                    idx4,
                    chunk_idx * 4,
                    num_bins,
                ));
            }
            let i0 = usize::from(b0);
            let i1 = usize::from(b1);
            let i2 = usize::from(b2);
            let i3 = usize::from(b3);

            gh4[0].accumulate_into(&mut out_hist[i0]);
            out_counts[i0] += 1;
            gh4[1].accumulate_into(&mut out_hist[i1]);
            out_counts[i1] += 1;
            gh4[2].accumulate_into(&mut out_hist[i2]);
            out_counts[i2] += 1;
            gh4[3].accumulate_into(&mut out_hist[i3]);
            out_counts[i3] += 1;
        }

        let tail_base = idx_chunks.len() * 4;
        for (k, (&rid, &gh)) in idx_tail.iter().zip(gh_tail.iter()).enumerate() {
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
            gh.accumulate_into(&mut out_hist[idx]);
            out_counts[idx] += 1;
        }
    }

    Ok(())
}

/// Safe scalar indexed `DenseU4` histogram builder (`OneBuf`/`TwoBuf`/`FourBuf`, `overwrite`).
#[allow(clippy::too_many_arguments)]
fn build_histogram_dense_u4_indexed_scalar_with_bufs<G: GradSample>(
    packed_bins: &[u8],
    num_rows: usize,
    indices: &[u32],
    ordered_grads: &[G],
    num_bins: u16,
    bufs: HistAccumBufs,
    overwrite: bool,
    out_hist: &mut [HistBin],
    out_counts: &mut [u32],
) -> Result<()> {
    match (num_bins == 16, overwrite) {
        (true, true) => build_dense_u4_indexed_scalar_monomorph::<true, true, G>(
            packed_bins,
            num_rows,
            indices,
            ordered_grads,
            num_bins,
            bufs,
            out_hist,
            out_counts,
        ),
        (true, false) => build_dense_u4_indexed_scalar_monomorph::<true, false, G>(
            packed_bins,
            num_rows,
            indices,
            ordered_grads,
            num_bins,
            bufs,
            out_hist,
            out_counts,
        ),
        (false, true) => build_dense_u4_indexed_scalar_monomorph::<false, true, G>(
            packed_bins,
            num_rows,
            indices,
            ordered_grads,
            num_bins,
            bufs,
            out_hist,
            out_counts,
        ),
        (false, false) => build_dense_u4_indexed_scalar_monomorph::<false, false, G>(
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

/// Builds or tile-accumulates a contiguous `DenseU4` histogram using the selected
/// [`HistAccumBufs`] geometry (`overwrite == false` accumulates onto existing `out_hist`/`out_counts`).
#[allow(clippy::too_many_arguments)]
pub fn build_histogram_dense_u4_contiguous_with_bufs(
    packed_bins: &[u8],
    num_rows: usize,
    row_range: Range<usize>,
    grads: &[GradHess],
    num_bins: u16,
    bufs: HistAccumBufs,
    overwrite: bool,
    out_hist: &mut [HistBin],
    out_counts: &mut [u32],
    backend: KernelBackend,
) -> Result<()> {
    const CTX: &str = "build_histogram_dense_u4_contiguous";
    let resolved = backend.resolve()?;
    if num_rows == 0 || u32::try_from(num_rows).is_err() {
        return Err(ArborError::InvalidData {
            context: CTX,
            reason: format!("num_rows must be in 1..={}, got {num_rows}", u32::MAX),
        });
    }
    let expected_bytes = num_rows.div_ceil(2);
    if packed_bins.len() != expected_bytes {
        return Err(ArborError::ShapeMismatch {
            context: CTX,
            expected: expected_bytes,
            actual: packed_bins.len(),
        });
    }
    if (num_rows & 1) == 1 && (packed_bins[expected_bytes - 1] >> 4) != 0 {
        return Err(ArborError::InvalidData {
            context: CTX,
            reason: format!(
                "DenseU4 odd-tail unused high nibble must be 0, got byte 0x{:02x}",
                packed_bins[expected_bytes - 1]
            ),
        });
    }
    if num_bins == 0 || num_bins > 16 {
        return Err(ArborError::InvalidData {
            context: CTX,
            reason: format!("num_bins for DenseU4 must be in 1..=16, got {num_bins}"),
        });
    }
    if row_range.start > row_range.end || row_range.end > num_rows {
        return Err(ArborError::InvalidData {
            context: CTX,
            reason: format!(
                "row_range {}..{} out of bounds for num_rows={num_rows}",
                row_range.start, row_range.end
            ),
        });
    }
    if grads.len() != row_range.len() {
        return Err(ArborError::ShapeMismatch {
            context: CTX,
            expected: row_range.len(),
            actual: grads.len(),
        });
    }
    let nb = usize::from(num_bins);
    if out_hist.len() < nb {
        return Err(ArborError::ShapeMismatch {
            context: CTX,
            expected: nb,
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

    match resolved {
        KernelBackend::Scalar | KernelBackend::Auto => {
            build_histogram_dense_u4_contiguous_scalar_with_bufs(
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
        KernelBackend::Avx2 | KernelBackend::Avx512 => {
            #[cfg(target_arch = "x86_64")]
            {
                crate::kernels::simd_x86::build_histogram_dense_u4_contiguous_with_bufs_avx2(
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
            #[cfg(not(target_arch = "x86_64"))]
            {
                unreachable!("KernelBackend::resolve rejects Avx2 on non-x86_64 targets")
            }
        }
    }
}

/// Builds a histogram `(out_hist, out_counts)` over a contiguous `DenseU4` row range with
/// 0-ULP `Scalar == Avx2` bit identity.
#[allow(clippy::too_many_arguments)]
pub fn build_histogram_dense_u4_contiguous(
    packed_bins: &[u8],
    num_rows: usize,
    row_range: Range<usize>,
    grads: &[GradHess],
    num_bins: u16,
    out_hist: &mut [HistBin],
    out_counts: &mut [u32],
    backend: KernelBackend,
) -> Result<()> {
    build_histogram_dense_u4_contiguous_with_bufs(
        packed_bins,
        num_rows,
        row_range,
        grads,
        num_bins,
        HistAccumBufs::FourBuf,
        true,
        out_hist,
        out_counts,
        backend,
    )
}

/// Builds or tile-accumulates an indexed `DenseU4` histogram using the selected [`HistAccumBufs`].
#[allow(clippy::too_many_arguments)]
pub fn build_histogram_dense_u4_indexed_with_bufs(
    packed_bins: &[u8],
    num_rows: usize,
    indices: &[u32],
    ordered_grads: &[GradHess],
    num_bins: u16,
    bufs: HistAccumBufs,
    overwrite: bool,
    out_hist: &mut [HistBin],
    out_counts: &mut [u32],
    backend: KernelBackend,
) -> Result<()> {
    const CTX: &str = "build_histogram_dense_u4_indexed";
    let resolved = backend.resolve()?;
    if num_rows == 0 || u32::try_from(num_rows).is_err() {
        return Err(ArborError::InvalidData {
            context: CTX,
            reason: format!("num_rows must be in 1..={}, got {num_rows}", u32::MAX),
        });
    }
    let expected_bytes = num_rows.div_ceil(2);
    if packed_bins.len() != expected_bytes {
        return Err(ArborError::ShapeMismatch {
            context: CTX,
            expected: expected_bytes,
            actual: packed_bins.len(),
        });
    }
    if (num_rows & 1) == 1 && (packed_bins[expected_bytes - 1] >> 4) != 0 {
        return Err(ArborError::InvalidData {
            context: CTX,
            reason: format!(
                "DenseU4 odd-tail unused high nibble must be 0, got byte 0x{:02x}",
                packed_bins[expected_bytes - 1]
            ),
        });
    }
    if num_bins == 0 || num_bins > 16 {
        return Err(ArborError::InvalidData {
            context: CTX,
            reason: format!("num_bins for DenseU4 must be in 1..=16, got {num_bins}"),
        });
    }
    if indices.len() != ordered_grads.len() {
        return Err(ArborError::ShapeMismatch {
            context: CTX,
            expected: indices.len(),
            actual: ordered_grads.len(),
        });
    }
    if u32::try_from(indices.len()).is_err() {
        return Err(ArborError::InvalidData {
            context: CTX,
            reason: format!("index count {} exceeds u32::MAX", indices.len()),
        });
    }
    let nb = usize::from(num_bins);
    if out_hist.len() < nb {
        return Err(ArborError::ShapeMismatch {
            context: CTX,
            expected: nb,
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

    match resolved {
        KernelBackend::Scalar | KernelBackend::Auto => {
            build_histogram_dense_u4_indexed_scalar_with_bufs(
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
        KernelBackend::Avx2 | KernelBackend::Avx512 => {
            #[cfg(target_arch = "x86_64")]
            {
                crate::kernels::simd_x86::build_histogram_dense_u4_indexed_with_bufs_avx2(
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
            #[cfg(not(target_arch = "x86_64"))]
            {
                unreachable!("KernelBackend::resolve rejects Avx2 on non-x86_64 targets")
            }
        }
    }
}

/// Builds a histogram `(out_hist, out_counts)` over an indexed leaf (`indices`, pre-gathered
/// `ordered_grads`) on a `DenseU4` column with 0-ULP `Scalar == Avx2` bit identity.
#[allow(clippy::too_many_arguments)]
pub fn build_histogram_dense_u4_indexed(
    packed_bins: &[u8],
    num_rows: usize,
    indices: &[u32],
    ordered_grads: &[GradHess],
    num_bins: u16,
    out_hist: &mut [HistBin],
    out_counts: &mut [u32],
    backend: KernelBackend,
) -> Result<()> {
    build_histogram_dense_u4_indexed_with_bufs(
        packed_bins,
        num_rows,
        indices,
        ordered_grads,
        num_bins,
        HistAccumBufs::FourBuf,
        true,
        out_hist,
        out_counts,
        backend,
    )
}

/// High-precision [`GradHessF64`] counterpart to [`build_histogram_dense_u4_contiguous_with_bufs`].
#[allow(clippy::too_many_arguments)]
pub fn build_histogram_dense_u4_contiguous_with_bufs_f64(
    packed_bins: &[u8],
    num_rows: usize,
    row_range: Range<usize>,
    grads: &[GradHessF64],
    num_bins: u16,
    bufs: HistAccumBufs,
    overwrite: bool,
    out_hist: &mut [HistBin],
    out_counts: &mut [u32],
    backend: KernelBackend,
) -> Result<()> {
    const CTX: &str = "build_histogram_dense_u4_contiguous";
    let _ = backend.resolve()?;
    if num_rows == 0 || u32::try_from(num_rows).is_err() {
        return Err(ArborError::InvalidData {
            context: CTX,
            reason: format!("num_rows must be in 1..={}, got {num_rows}", u32::MAX),
        });
    }
    let expected_bytes = num_rows.div_ceil(2);
    if packed_bins.len() != expected_bytes {
        return Err(ArborError::ShapeMismatch {
            context: CTX,
            expected: expected_bytes,
            actual: packed_bins.len(),
        });
    }
    if (num_rows & 1) == 1 && (packed_bins[expected_bytes - 1] >> 4) != 0 {
        return Err(ArborError::InvalidData {
            context: CTX,
            reason: format!(
                "DenseU4 odd-tail unused high nibble must be 0, got byte 0x{:02x}",
                packed_bins[expected_bytes - 1]
            ),
        });
    }
    if num_bins == 0 || num_bins > 16 {
        return Err(ArborError::InvalidData {
            context: CTX,
            reason: format!("num_bins for DenseU4 must be in 1..=16, got {num_bins}"),
        });
    }
    if row_range.start > row_range.end || row_range.end > num_rows {
        return Err(ArborError::InvalidData {
            context: CTX,
            reason: format!(
                "row_range {}..{} out of bounds for num_rows={num_rows}",
                row_range.start, row_range.end
            ),
        });
    }
    if grads.len() != row_range.len() {
        return Err(ArborError::ShapeMismatch {
            context: CTX,
            expected: row_range.len(),
            actual: grads.len(),
        });
    }
    let nb = usize::from(num_bins);
    if out_hist.len() < nb {
        return Err(ArborError::ShapeMismatch {
            context: CTX,
            expected: nb,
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
    build_histogram_dense_u4_contiguous_scalar_with_bufs(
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

/// High-precision [`GradHessF64`] counterpart to [`build_histogram_dense_u4_contiguous`].
#[allow(clippy::too_many_arguments)]
pub fn build_histogram_dense_u4_contiguous_f64(
    packed_bins: &[u8],
    num_rows: usize,
    row_range: Range<usize>,
    grads: &[GradHessF64],
    num_bins: u16,
    out_hist: &mut [HistBin],
    out_counts: &mut [u32],
    backend: KernelBackend,
) -> Result<()> {
    build_histogram_dense_u4_contiguous_with_bufs_f64(
        packed_bins,
        num_rows,
        row_range,
        grads,
        num_bins,
        HistAccumBufs::FourBuf,
        true,
        out_hist,
        out_counts,
        backend,
    )
}

/// High-precision [`GradHessF64`] counterpart to [`build_histogram_dense_u4_indexed_with_bufs`].
#[allow(clippy::too_many_arguments)]
pub fn build_histogram_dense_u4_indexed_with_bufs_f64(
    packed_bins: &[u8],
    num_rows: usize,
    indices: &[u32],
    ordered_grads: &[GradHessF64],
    num_bins: u16,
    bufs: HistAccumBufs,
    overwrite: bool,
    out_hist: &mut [HistBin],
    out_counts: &mut [u32],
    backend: KernelBackend,
) -> Result<()> {
    const CTX: &str = "build_histogram_dense_u4_indexed";
    let _ = backend.resolve()?;
    if num_rows == 0 || u32::try_from(num_rows).is_err() {
        return Err(ArborError::InvalidData {
            context: CTX,
            reason: format!("num_rows must be in 1..={}, got {num_rows}", u32::MAX),
        });
    }
    let expected_bytes = num_rows.div_ceil(2);
    if packed_bins.len() != expected_bytes {
        return Err(ArborError::ShapeMismatch {
            context: CTX,
            expected: expected_bytes,
            actual: packed_bins.len(),
        });
    }
    if (num_rows & 1) == 1 && (packed_bins[expected_bytes - 1] >> 4) != 0 {
        return Err(ArborError::InvalidData {
            context: CTX,
            reason: format!(
                "DenseU4 odd-tail unused high nibble must be 0, got byte 0x{:02x}",
                packed_bins[expected_bytes - 1]
            ),
        });
    }
    if num_bins == 0 || num_bins > 16 {
        return Err(ArborError::InvalidData {
            context: CTX,
            reason: format!("num_bins for DenseU4 must be in 1..=16, got {num_bins}"),
        });
    }
    if indices.len() != ordered_grads.len() {
        return Err(ArborError::ShapeMismatch {
            context: CTX,
            expected: indices.len(),
            actual: ordered_grads.len(),
        });
    }
    if u32::try_from(indices.len()).is_err() {
        return Err(ArborError::InvalidData {
            context: CTX,
            reason: format!("index count {} exceeds u32::MAX", indices.len()),
        });
    }
    let nb = usize::from(num_bins);
    if out_hist.len() < nb {
        return Err(ArborError::ShapeMismatch {
            context: CTX,
            expected: nb,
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
    build_histogram_dense_u4_indexed_scalar_with_bufs(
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

/// High-precision [`GradHessF64`] counterpart to [`build_histogram_dense_u4_indexed`].
#[allow(clippy::too_many_arguments)]
pub fn build_histogram_dense_u4_indexed_f64(
    packed_bins: &[u8],
    num_rows: usize,
    indices: &[u32],
    ordered_grads: &[GradHessF64],
    num_bins: u16,
    out_hist: &mut [HistBin],
    out_counts: &mut [u32],
    backend: KernelBackend,
) -> Result<()> {
    build_histogram_dense_u4_indexed_with_bufs_f64(
        packed_bins,
        num_rows,
        indices,
        ordered_grads,
        num_bins,
        HistAccumBufs::FourBuf,
        true,
        out_hist,
        out_counts,
        backend,
    )
}

/// Regime A (`num_bins <= 384 && n >= 4 * num_bins`) 4-buffer stack accumulator (`30.0 KiB`) for
/// contiguous `DenseU16` histograms, isolated with `#[inline(never)]`.
#[inline(never)]
fn build_histogram_dense_u16_contiguous_4buf_scalar<const OVERWRITE: bool, G: GradSample>(
    slice: &[u16],
    grads: &[G],
    num_bins: u16,
    out_hist: &mut [HistBin],
    out_counts: &mut [u32],
) -> Result<()> {
    const CTX: &str = "build_histogram_dense_u16_contiguous";
    let nb = usize::from(num_bins);
    let (bin_chunks, bin_tail) = slice.as_chunks::<4>();
    let (gh_chunks, gh_tail) = grads.as_chunks::<4>();

    let mut buf0 = CacheLineAligned::new([HistBin::zero(); DENSE_U16_MAX_4BUF_BINS]);
    let mut buf1 = CacheLineAligned::new([HistBin::zero(); DENSE_U16_MAX_4BUF_BINS]);
    let mut buf2 = CacheLineAligned::new([HistBin::zero(); DENSE_U16_MAX_4BUF_BINS]);
    let mut buf3 = CacheLineAligned::new([HistBin::zero(); DENSE_U16_MAX_4BUF_BINS]);
    let mut cnt0 = CacheLineAligned::new([0u32; DENSE_U16_MAX_4BUF_BINS]);
    let mut cnt1 = CacheLineAligned::new([0u32; DENSE_U16_MAX_4BUF_BINS]);
    let mut cnt2 = CacheLineAligned::new([0u32; DENSE_U16_MAX_4BUF_BINS]);
    let mut cnt3 = CacheLineAligned::new([0u32; DENSE_U16_MAX_4BUF_BINS]);

    for (chunk_idx, (&b4, &gh4)) in bin_chunks.iter().zip(gh_chunks.iter()).enumerate() {
        for (k, b) in b4.into_iter().enumerate() {
            if b >= num_bins {
                return Err(invalid_bin_error(CTX, chunk_idx * 4 + k, b, num_bins));
            }
        }
        let i0 = usize::from(b4[0]);
        let i1 = usize::from(b4[1]);
        let i2 = usize::from(b4[2]);
        let i3 = usize::from(b4[3]);

        gh4[0].accumulate_into(&mut buf0.value[i0]);
        cnt0.value[i0] += 1;
        gh4[1].accumulate_into(&mut buf1.value[i1]);
        cnt1.value[i1] += 1;
        gh4[2].accumulate_into(&mut buf2.value[i2]);
        cnt2.value[i2] += 1;
        gh4[3].accumulate_into(&mut buf3.value[i3]);
        cnt3.value[i3] += 1;
    }

    merge_4bufs_into_scalar::<OVERWRITE>(
        &buf0.value,
        &buf1.value,
        &buf2.value,
        &buf3.value,
        &cnt0.value,
        &cnt1.value,
        &cnt2.value,
        &cnt3.value,
        nb,
        out_hist,
        out_counts,
    );

    let tail_base = bin_chunks.len() * 4;
    for (k, (&b, &gh)) in bin_tail.iter().zip(gh_tail.iter()).enumerate() {
        if b >= num_bins {
            return Err(invalid_bin_error(CTX, tail_base + k, b, num_bins));
        }
        let idx = usize::from(b);
        gh.accumulate_into(&mut out_hist[idx]);
        out_counts[idx] += 1;
    }

    Ok(())
}

/// Isolated `15.0 KiB` 2-buffer stack accumulator for contiguous `DenseU16` (`num_bins <= 384`).
#[inline(never)]
fn build_histogram_dense_u16_contiguous_2buf_scalar<const OVERWRITE: bool, G: GradSample>(
    slice: &[u16],
    grads: &[G],
    num_bins: u16,
    out_hist: &mut [HistBin],
    out_counts: &mut [u32],
) -> Result<()> {
    const CTX: &str = "build_histogram_dense_u16_contiguous";
    let nb = usize::from(num_bins);
    let (bin_chunks, bin_tail) = slice.as_chunks::<4>();
    let (gh_chunks, gh_tail) = grads.as_chunks::<4>();

    let mut buf0 = CacheLineAligned::new([HistBin::zero(); DENSE_U16_MAX_4BUF_BINS]);
    let mut buf1 = CacheLineAligned::new([HistBin::zero(); DENSE_U16_MAX_4BUF_BINS]);
    let mut cnt0 = CacheLineAligned::new([0u32; DENSE_U16_MAX_4BUF_BINS]);
    let mut cnt1 = CacheLineAligned::new([0u32; DENSE_U16_MAX_4BUF_BINS]);

    for (chunk_idx, (&b4, &gh4)) in bin_chunks.iter().zip(gh_chunks.iter()).enumerate() {
        for (k, b) in b4.into_iter().enumerate() {
            if b >= num_bins {
                return Err(invalid_bin_error(CTX, chunk_idx * 4 + k, b, num_bins));
            }
        }
        let i0 = usize::from(b4[0]);
        let i1 = usize::from(b4[1]);
        let i2 = usize::from(b4[2]);
        let i3 = usize::from(b4[3]);

        gh4[0].accumulate_into(&mut buf0.value[i0]);
        cnt0.value[i0] += 1;
        gh4[1].accumulate_into(&mut buf1.value[i1]);
        cnt1.value[i1] += 1;
        gh4[2].accumulate_into(&mut buf0.value[i2]);
        cnt0.value[i2] += 1;
        gh4[3].accumulate_into(&mut buf1.value[i3]);
        cnt1.value[i3] += 1;
    }

    merge_2bufs_into_scalar::<OVERWRITE>(
        &buf0.value,
        &buf1.value,
        &cnt0.value,
        &cnt1.value,
        nb,
        out_hist,
        out_counts,
    );

    let tail_base = bin_chunks.len() * 4;
    for (k, (&b, &gh)) in bin_tail.iter().zip(gh_tail.iter()).enumerate() {
        if b >= num_bins {
            return Err(invalid_bin_error(CTX, tail_base + k, b, num_bins));
        }
        let idx = usize::from(b);
        gh.accumulate_into(&mut out_hist[idx]);
        out_counts[idx] += 1;
    }

    Ok(())
}

/// Safe scalar adaptive contiguous `DenseU16` histogram builder (`OneBuf`/`TwoBuf`/`FourBuf`, `OVERWRITE`).
fn build_histogram_dense_u16_contiguous_scalar_with_bufs<const OVERWRITE: bool, G: GradSample>(
    slice: &[u16],
    grads: &[G],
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
                return build_histogram_dense_u16_contiguous_4buf_scalar::<OVERWRITE, G>(
                    slice, grads, num_bins, out_hist, out_counts,
                );
            }
            HistAccumBufs::TwoBuf if n >= 2 * nb => {
                return build_histogram_dense_u16_contiguous_2buf_scalar::<OVERWRITE, G>(
                    slice, grads, num_bins, out_hist, out_counts,
                );
            }
            _ => {}
        }
    }

    let (bin_chunks, bin_tail) = slice.as_chunks::<4>();
    let (gh_chunks, gh_tail) = grads.as_chunks::<4>();
    for (chunk_idx, (&b4, &gh4)) in bin_chunks.iter().zip(gh_chunks.iter()).enumerate() {
        for (k, b) in b4.into_iter().enumerate() {
            if b >= num_bins {
                return Err(invalid_bin_error(CTX, chunk_idx * 4 + k, b, num_bins));
            }
        }
        let i0 = usize::from(b4[0]);
        let i1 = usize::from(b4[1]);
        let i2 = usize::from(b4[2]);
        let i3 = usize::from(b4[3]);

        gh4[0].accumulate_into(&mut out_hist[i0]);
        out_counts[i0] += 1;
        gh4[1].accumulate_into(&mut out_hist[i1]);
        out_counts[i1] += 1;
        gh4[2].accumulate_into(&mut out_hist[i2]);
        out_counts[i2] += 1;
        gh4[3].accumulate_into(&mut out_hist[i3]);
        out_counts[i3] += 1;
    }

    let tail_base = bin_chunks.len() * 4;
    for (k, (&b, &gh)) in bin_tail.iter().zip(gh_tail.iter()).enumerate() {
        if b >= num_bins {
            return Err(invalid_bin_error(CTX, tail_base + k, b, num_bins));
        }
        let idx = usize::from(b);
        gh.accumulate_into(&mut out_hist[idx]);
        out_counts[idx] += 1;
    }

    Ok(())
}

/// Regime A (`num_bins <= 384 && n >= 4 * num_bins`) 4-buffer stack accumulator (`30.0 KiB`) for
/// indexed `DenseU16` histograms, isolated with `#[inline(never)]`.
#[inline(never)]
fn build_histogram_dense_u16_indexed_4buf_scalar<const OVERWRITE: bool, G: GradSample>(
    bins: &[u16],
    indices: &[u32],
    ordered_grads: &[G],
    num_bins: u16,
    out_hist: &mut [HistBin],
    out_counts: &mut [u32],
) -> Result<()> {
    const CTX: &str = "build_histogram_dense_u16_indexed";
    let nb = usize::from(num_bins);
    let bins_len = bins.len();
    let (idx_chunks, idx_tail) = indices.as_chunks::<4>();
    let (gh_chunks, gh_tail) = ordered_grads.as_chunks::<4>();

    let mut buf0 = CacheLineAligned::new([HistBin::zero(); DENSE_U16_MAX_4BUF_BINS]);
    let mut buf1 = CacheLineAligned::new([HistBin::zero(); DENSE_U16_MAX_4BUF_BINS]);
    let mut buf2 = CacheLineAligned::new([HistBin::zero(); DENSE_U16_MAX_4BUF_BINS]);
    let mut buf3 = CacheLineAligned::new([HistBin::zero(); DENSE_U16_MAX_4BUF_BINS]);
    let mut cnt0 = CacheLineAligned::new([0u32; DENSE_U16_MAX_4BUF_BINS]);
    let mut cnt1 = CacheLineAligned::new([0u32; DENSE_U16_MAX_4BUF_BINS]);
    let mut cnt2 = CacheLineAligned::new([0u32; DENSE_U16_MAX_4BUF_BINS]);
    let mut cnt3 = CacheLineAligned::new([0u32; DENSE_U16_MAX_4BUF_BINS]);

    for (chunk_idx, (&idx4, &gh4)) in idx_chunks.iter().zip(gh_chunks.iter()).enumerate() {
        let mut b4 = [0u16; 4];
        for k in 0..4 {
            let rid = idx4[k];
            let Some(&b) = bins.get(rid as usize) else {
                return Err(oob_row_error(CTX, rid, bins_len));
            };
            if b >= num_bins {
                return Err(invalid_bin_error(CTX, chunk_idx * 4 + k, b, num_bins));
            }
            b4[k] = b;
        }
        let i0 = usize::from(b4[0]);
        let i1 = usize::from(b4[1]);
        let i2 = usize::from(b4[2]);
        let i3 = usize::from(b4[3]);

        gh4[0].accumulate_into(&mut buf0.value[i0]);
        cnt0.value[i0] += 1;
        gh4[1].accumulate_into(&mut buf1.value[i1]);
        cnt1.value[i1] += 1;
        gh4[2].accumulate_into(&mut buf2.value[i2]);
        cnt2.value[i2] += 1;
        gh4[3].accumulate_into(&mut buf3.value[i3]);
        cnt3.value[i3] += 1;
    }

    merge_4bufs_into_scalar::<OVERWRITE>(
        &buf0.value,
        &buf1.value,
        &buf2.value,
        &buf3.value,
        &cnt0.value,
        &cnt1.value,
        &cnt2.value,
        &cnt3.value,
        nb,
        out_hist,
        out_counts,
    );

    let tail_base = idx_chunks.len() * 4;
    for (k, (&rid, &gh)) in idx_tail.iter().zip(gh_tail.iter()).enumerate() {
        let Some(&b) = bins.get(rid as usize) else {
            return Err(oob_row_error(CTX, rid, bins_len));
        };
        if b >= num_bins {
            return Err(invalid_bin_error(CTX, tail_base + k, b, num_bins));
        }
        let idx = usize::from(b);
        gh.accumulate_into(&mut out_hist[idx]);
        out_counts[idx] += 1;
    }

    Ok(())
}

/// Isolated `15.0 KiB` 2-buffer stack accumulator for indexed `DenseU16` (`num_bins <= 384`).
#[inline(never)]
fn build_histogram_dense_u16_indexed_2buf_scalar<const OVERWRITE: bool, G: GradSample>(
    bins: &[u16],
    indices: &[u32],
    ordered_grads: &[G],
    num_bins: u16,
    out_hist: &mut [HistBin],
    out_counts: &mut [u32],
) -> Result<()> {
    const CTX: &str = "build_histogram_dense_u16_indexed";
    let nb = usize::from(num_bins);
    let bins_len = bins.len();
    let (idx_chunks, idx_tail) = indices.as_chunks::<4>();
    let (gh_chunks, gh_tail) = ordered_grads.as_chunks::<4>();

    let mut buf0 = CacheLineAligned::new([HistBin::zero(); DENSE_U16_MAX_4BUF_BINS]);
    let mut buf1 = CacheLineAligned::new([HistBin::zero(); DENSE_U16_MAX_4BUF_BINS]);
    let mut cnt0 = CacheLineAligned::new([0u32; DENSE_U16_MAX_4BUF_BINS]);
    let mut cnt1 = CacheLineAligned::new([0u32; DENSE_U16_MAX_4BUF_BINS]);

    for (chunk_idx, (&idx4, &gh4)) in idx_chunks.iter().zip(gh_chunks.iter()).enumerate() {
        let mut b4 = [0u16; 4];
        for k in 0..4 {
            let rid = idx4[k];
            let Some(&b) = bins.get(rid as usize) else {
                return Err(oob_row_error(CTX, rid, bins_len));
            };
            if b >= num_bins {
                return Err(invalid_bin_error(CTX, chunk_idx * 4 + k, b, num_bins));
            }
            b4[k] = b;
        }
        let i0 = usize::from(b4[0]);
        let i1 = usize::from(b4[1]);
        let i2 = usize::from(b4[2]);
        let i3 = usize::from(b4[3]);

        gh4[0].accumulate_into(&mut buf0.value[i0]);
        cnt0.value[i0] += 1;
        gh4[1].accumulate_into(&mut buf1.value[i1]);
        cnt1.value[i1] += 1;
        gh4[2].accumulate_into(&mut buf0.value[i2]);
        cnt0.value[i2] += 1;
        gh4[3].accumulate_into(&mut buf1.value[i3]);
        cnt1.value[i3] += 1;
    }

    merge_2bufs_into_scalar::<OVERWRITE>(
        &buf0.value,
        &buf1.value,
        &cnt0.value,
        &cnt1.value,
        nb,
        out_hist,
        out_counts,
    );

    let tail_base = idx_chunks.len() * 4;
    for (k, (&rid, &gh)) in idx_tail.iter().zip(gh_tail.iter()).enumerate() {
        let Some(&b) = bins.get(rid as usize) else {
            return Err(oob_row_error(CTX, rid, bins_len));
        };
        if b >= num_bins {
            return Err(invalid_bin_error(CTX, tail_base + k, b, num_bins));
        }
        let idx = usize::from(b);
        gh.accumulate_into(&mut out_hist[idx]);
        out_counts[idx] += 1;
    }

    Ok(())
}

/// Safe scalar adaptive indexed `DenseU16` histogram builder (`OneBuf`/`TwoBuf`/`FourBuf`, `OVERWRITE`).
fn build_histogram_dense_u16_indexed_scalar_with_bufs<const OVERWRITE: bool, G: GradSample>(
    bins: &[u16],
    indices: &[u32],
    ordered_grads: &[G],
    num_bins: u16,
    bufs: HistAccumBufs,
    out_hist: &mut [HistBin],
    out_counts: &mut [u32],
) -> Result<()> {
    const CTX: &str = "build_histogram_dense_u16_indexed";
    let nb = usize::from(num_bins);
    let n = indices.len();
    let bins_len = bins.len();

    if OVERWRITE {
        out_hist[..nb].fill(HistBin::zero());
        out_counts[..nb].fill(0);
    }

    if nb <= DENSE_U16_MAX_4BUF_BINS {
        match bufs {
            HistAccumBufs::FourBuf if n >= 4 * nb => {
                return build_histogram_dense_u16_indexed_4buf_scalar::<OVERWRITE, G>(
                    bins,
                    indices,
                    ordered_grads,
                    num_bins,
                    out_hist,
                    out_counts,
                );
            }
            HistAccumBufs::TwoBuf if n >= 2 * nb => {
                return build_histogram_dense_u16_indexed_2buf_scalar::<OVERWRITE, G>(
                    bins,
                    indices,
                    ordered_grads,
                    num_bins,
                    out_hist,
                    out_counts,
                );
            }
            _ => {}
        }
    }

    let (idx_chunks, idx_tail) = indices.as_chunks::<4>();
    let (gh_chunks, gh_tail) = ordered_grads.as_chunks::<4>();
    for (chunk_idx, (&idx4, &gh4)) in idx_chunks.iter().zip(gh_chunks.iter()).enumerate() {
        let mut b4 = [0u16; 4];
        for k in 0..4 {
            let rid = idx4[k];
            let Some(&b) = bins.get(rid as usize) else {
                return Err(oob_row_error(CTX, rid, bins_len));
            };
            if b >= num_bins {
                return Err(invalid_bin_error(CTX, chunk_idx * 4 + k, b, num_bins));
            }
            b4[k] = b;
        }
        let i0 = usize::from(b4[0]);
        let i1 = usize::from(b4[1]);
        let i2 = usize::from(b4[2]);
        let i3 = usize::from(b4[3]);

        gh4[0].accumulate_into(&mut out_hist[i0]);
        out_counts[i0] += 1;
        gh4[1].accumulate_into(&mut out_hist[i1]);
        out_counts[i1] += 1;
        gh4[2].accumulate_into(&mut out_hist[i2]);
        out_counts[i2] += 1;
        gh4[3].accumulate_into(&mut out_hist[i3]);
        out_counts[i3] += 1;
    }

    let tail_base = idx_chunks.len() * 4;
    for (k, (&rid, &gh)) in idx_tail.iter().zip(gh_tail.iter()).enumerate() {
        let Some(&b) = bins.get(rid as usize) else {
            return Err(oob_row_error(CTX, rid, bins_len));
        };
        if b >= num_bins {
            return Err(invalid_bin_error(CTX, tail_base + k, b, num_bins));
        }
        let idx = usize::from(b);
        gh.accumulate_into(&mut out_hist[idx]);
        out_counts[idx] += 1;
    }

    Ok(())
}

/// Builds or tile-accumulates a contiguous `DenseU16` histogram using the selected [`HistAccumBufs`].
#[allow(clippy::too_many_arguments)]
pub fn build_histogram_dense_u16_contiguous_with_bufs(
    bins: &[u16],
    row_range: Range<usize>,
    grads: &[GradHess],
    num_bins: u16,
    bufs: HistAccumBufs,
    overwrite: bool,
    out_hist: &mut [HistBin],
    out_counts: &mut [u32],
    backend: KernelBackend,
) -> Result<()> {
    const CTX: &str = "build_histogram_dense_u16_contiguous";
    let resolved = backend.resolve()?;
    if num_bins == 0 {
        return Err(ArborError::InvalidData {
            context: CTX,
            reason: "num_bins for DenseU16 must be >= 1, got 0".to_string(),
        });
    }
    if row_range.start > row_range.end || row_range.end > bins.len() {
        return Err(ArborError::InvalidData {
            context: CTX,
            reason: format!(
                "row_range {}..{} out of bounds for num_rows={}",
                row_range.start,
                row_range.end,
                bins.len()
            ),
        });
    }
    if grads.len() != row_range.len() {
        return Err(ArborError::ShapeMismatch {
            context: CTX,
            expected: row_range.len(),
            actual: grads.len(),
        });
    }
    if u32::try_from(row_range.len()).is_err() {
        return Err(ArborError::InvalidData {
            context: CTX,
            reason: format!("row_range length {} exceeds u32::MAX", row_range.len()),
        });
    }
    let nb = usize::from(num_bins);
    if out_hist.len() < nb {
        return Err(ArborError::ShapeMismatch {
            context: CTX,
            expected: nb,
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

    let slice = &bins[row_range];
    match resolved {
        KernelBackend::Scalar | KernelBackend::Auto => {
            if overwrite {
                build_histogram_dense_u16_contiguous_scalar_with_bufs::<true, _>(
                    slice, grads, num_bins, bufs, out_hist, out_counts,
                )
            } else {
                build_histogram_dense_u16_contiguous_scalar_with_bufs::<false, _>(
                    slice, grads, num_bins, bufs, out_hist, out_counts,
                )
            }
        }
        KernelBackend::Avx2 | KernelBackend::Avx512 => {
            #[cfg(target_arch = "x86_64")]
            {
                crate::kernels::simd_x86::build_histogram_dense_u16_contiguous_with_bufs_avx2(
                    slice, grads, num_bins, bufs, overwrite, out_hist, out_counts,
                )
            }
            #[cfg(not(target_arch = "x86_64"))]
            {
                unreachable!("KernelBackend::resolve rejects Avx2 on non-x86_64 targets")
            }
        }
    }
}

/// Builds a histogram `(out_hist, out_counts)` over a contiguous `DenseU16` row range using
/// adaptive L1d-safe 4-buffer unrolling (`num_bins <= 384`) or 4x-unrolled 1-buffer prefetching
/// (`num_bins > 384`), with 0-ULP `Scalar == Avx2` bit identity.
#[allow(clippy::too_many_arguments)]
pub fn build_histogram_dense_u16_contiguous(
    bins: &[u16],
    row_range: Range<usize>,
    grads: &[GradHess],
    num_bins: u16,
    out_hist: &mut [HistBin],
    out_counts: &mut [u32],
    backend: KernelBackend,
) -> Result<()> {
    build_histogram_dense_u16_contiguous_with_bufs(
        bins,
        row_range,
        grads,
        num_bins,
        HistAccumBufs::FourBuf,
        true,
        out_hist,
        out_counts,
        backend,
    )
}

/// Builds or tile-accumulates an indexed `DenseU16` histogram using the selected [`HistAccumBufs`].
#[allow(clippy::too_many_arguments)]
pub fn build_histogram_dense_u16_indexed_with_bufs(
    bins: &[u16],
    indices: &[u32],
    ordered_grads: &[GradHess],
    num_bins: u16,
    bufs: HistAccumBufs,
    overwrite: bool,
    out_hist: &mut [HistBin],
    out_counts: &mut [u32],
    backend: KernelBackend,
) -> Result<()> {
    const CTX: &str = "build_histogram_dense_u16_indexed";
    let resolved = backend.resolve()?;
    if num_bins == 0 {
        return Err(ArborError::InvalidData {
            context: CTX,
            reason: "num_bins for DenseU16 must be >= 1, got 0".to_string(),
        });
    }
    if indices.len() != ordered_grads.len() {
        return Err(ArborError::ShapeMismatch {
            context: CTX,
            expected: indices.len(),
            actual: ordered_grads.len(),
        });
    }
    if u32::try_from(indices.len()).is_err() {
        return Err(ArborError::InvalidData {
            context: CTX,
            reason: format!("index count {} exceeds u32::MAX", indices.len()),
        });
    }
    let nb = usize::from(num_bins);
    if out_hist.len() < nb {
        return Err(ArborError::ShapeMismatch {
            context: CTX,
            expected: nb,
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

    match resolved {
        KernelBackend::Scalar | KernelBackend::Auto => {
            if overwrite {
                build_histogram_dense_u16_indexed_scalar_with_bufs::<true, _>(
                    bins,
                    indices,
                    ordered_grads,
                    num_bins,
                    bufs,
                    out_hist,
                    out_counts,
                )
            } else {
                build_histogram_dense_u16_indexed_scalar_with_bufs::<false, _>(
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
        KernelBackend::Avx2 | KernelBackend::Avx512 => {
            #[cfg(target_arch = "x86_64")]
            {
                crate::kernels::simd_x86::build_histogram_dense_u16_indexed_with_bufs_avx2(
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
            #[cfg(not(target_arch = "x86_64"))]
            {
                unreachable!("KernelBackend::resolve rejects Avx2 on non-x86_64 targets")
            }
        }
    }
}

/// Builds a histogram `(out_hist, out_counts)` over an indexed leaf (`indices`, pre-gathered
/// `ordered_grads`) on a `DenseU16` column using adaptive L1d-safe accumulation, with 0-ULP
/// `Scalar == Avx2` bit identity.
#[allow(clippy::too_many_arguments)]
pub fn build_histogram_dense_u16_indexed(
    bins: &[u16],
    indices: &[u32],
    ordered_grads: &[GradHess],
    num_bins: u16,
    out_hist: &mut [HistBin],
    out_counts: &mut [u32],
    backend: KernelBackend,
) -> Result<()> {
    build_histogram_dense_u16_indexed_with_bufs(
        bins,
        indices,
        ordered_grads,
        num_bins,
        HistAccumBufs::FourBuf,
        true,
        out_hist,
        out_counts,
        backend,
    )
}

/// High-precision [`GradHessF64`] counterpart to [`build_histogram_dense_u16_contiguous_with_bufs`].
#[allow(clippy::too_many_arguments)]
pub fn build_histogram_dense_u16_contiguous_with_bufs_f64(
    bins: &[u16],
    row_range: Range<usize>,
    grads: &[GradHessF64],
    num_bins: u16,
    bufs: HistAccumBufs,
    overwrite: bool,
    out_hist: &mut [HistBin],
    out_counts: &mut [u32],
    backend: KernelBackend,
) -> Result<()> {
    const CTX: &str = "build_histogram_dense_u16_contiguous";
    let _ = backend.resolve()?;
    if num_bins == 0 {
        return Err(ArborError::InvalidData {
            context: CTX,
            reason: "num_bins for DenseU16 must be >= 1, got 0".to_string(),
        });
    }
    if row_range.start > row_range.end || row_range.end > bins.len() {
        return Err(ArborError::InvalidData {
            context: CTX,
            reason: format!(
                "row_range {}..{} out of bounds for num_rows={}",
                row_range.start,
                row_range.end,
                bins.len()
            ),
        });
    }
    if grads.len() != row_range.len() {
        return Err(ArborError::ShapeMismatch {
            context: CTX,
            expected: row_range.len(),
            actual: grads.len(),
        });
    }
    if u32::try_from(row_range.len()).is_err() {
        return Err(ArborError::InvalidData {
            context: CTX,
            reason: format!("row_range length {} exceeds u32::MAX", row_range.len()),
        });
    }
    let nb = usize::from(num_bins);
    if out_hist.len() < nb {
        return Err(ArborError::ShapeMismatch {
            context: CTX,
            expected: nb,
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
    if overwrite {
        build_histogram_dense_u16_contiguous_scalar_with_bufs::<true, _>(
            &bins[row_range],
            grads,
            num_bins,
            bufs,
            out_hist,
            out_counts,
        )
    } else {
        build_histogram_dense_u16_contiguous_scalar_with_bufs::<false, _>(
            &bins[row_range],
            grads,
            num_bins,
            bufs,
            out_hist,
            out_counts,
        )
    }
}

/// High-precision [`GradHessF64`] counterpart to [`build_histogram_dense_u16_contiguous`].
#[allow(clippy::too_many_arguments)]
pub fn build_histogram_dense_u16_contiguous_f64(
    bins: &[u16],
    row_range: Range<usize>,
    grads: &[GradHessF64],
    num_bins: u16,
    out_hist: &mut [HistBin],
    out_counts: &mut [u32],
    backend: KernelBackend,
) -> Result<()> {
    build_histogram_dense_u16_contiguous_with_bufs_f64(
        bins,
        row_range,
        grads,
        num_bins,
        HistAccumBufs::FourBuf,
        true,
        out_hist,
        out_counts,
        backend,
    )
}

/// High-precision [`GradHessF64`] counterpart to [`build_histogram_dense_u16_indexed_with_bufs`].
#[allow(clippy::too_many_arguments)]
pub fn build_histogram_dense_u16_indexed_with_bufs_f64(
    bins: &[u16],
    indices: &[u32],
    ordered_grads: &[GradHessF64],
    num_bins: u16,
    bufs: HistAccumBufs,
    overwrite: bool,
    out_hist: &mut [HistBin],
    out_counts: &mut [u32],
    backend: KernelBackend,
) -> Result<()> {
    const CTX: &str = "build_histogram_dense_u16_indexed";
    let _ = backend.resolve()?;
    if num_bins == 0 {
        return Err(ArborError::InvalidData {
            context: CTX,
            reason: "num_bins for DenseU16 must be >= 1, got 0".to_string(),
        });
    }
    if indices.len() != ordered_grads.len() {
        return Err(ArborError::ShapeMismatch {
            context: CTX,
            expected: indices.len(),
            actual: ordered_grads.len(),
        });
    }
    if u32::try_from(indices.len()).is_err() {
        return Err(ArborError::InvalidData {
            context: CTX,
            reason: format!("index count {} exceeds u32::MAX", indices.len()),
        });
    }
    let nb = usize::from(num_bins);
    if out_hist.len() < nb {
        return Err(ArborError::ShapeMismatch {
            context: CTX,
            expected: nb,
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
    if overwrite {
        build_histogram_dense_u16_indexed_scalar_with_bufs::<true, _>(
            bins,
            indices,
            ordered_grads,
            num_bins,
            bufs,
            out_hist,
            out_counts,
        )
    } else {
        build_histogram_dense_u16_indexed_scalar_with_bufs::<false, _>(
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

/// High-precision [`GradHessF64`] counterpart to [`build_histogram_dense_u16_indexed`].
#[allow(clippy::too_many_arguments)]
pub fn build_histogram_dense_u16_indexed_f64(
    bins: &[u16],
    indices: &[u32],
    ordered_grads: &[GradHessF64],
    num_bins: u16,
    out_hist: &mut [HistBin],
    out_counts: &mut [u32],
    backend: KernelBackend,
) -> Result<()> {
    build_histogram_dense_u16_indexed_with_bufs_f64(
        bins,
        indices,
        ordered_grads,
        num_bins,
        HistAccumBufs::FourBuf,
        true,
        out_hist,
        out_counts,
        backend,
    )
}

/// Builds or tile-accumulates a contiguous `DenseU8` histogram using the selected [`HistAccumBufs`].
#[allow(clippy::too_many_arguments)]
pub fn build_histogram_dense_u8_contiguous_with_bufs(
    bins: &[u8],
    grads: &[GradHess],
    num_bins: u16,
    bufs: HistAccumBufs,
    overwrite: bool,
    out_hist: &mut [HistBin],
    out_counts: &mut [u32],
    backend: KernelBackend,
) -> Result<()> {
    const CTX: &str = "build_histogram_dense_u8_contiguous";
    let resolved = backend.resolve()?;
    if num_bins == 0 || num_bins > 256 {
        return Err(ArborError::InvalidData {
            context: CTX,
            reason: format!("num_bins for DenseU8 must be in 1..=256, got {num_bins}"),
        });
    }
    if bins.len() != grads.len() {
        return Err(ArborError::ShapeMismatch {
            context: CTX,
            expected: bins.len(),
            actual: grads.len(),
        });
    }
    if u32::try_from(bins.len()).is_err() {
        return Err(ArborError::InvalidData {
            context: CTX,
            reason: format!("row count {} exceeds u32::MAX", bins.len()),
        });
    }
    let nb = usize::from(num_bins);
    if out_hist.len() < nb {
        return Err(ArborError::ShapeMismatch {
            context: CTX,
            expected: nb,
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

    match resolved {
        KernelBackend::Scalar | KernelBackend::Auto => {
            if overwrite {
                build_histogram_dense_u8_contiguous_scalar_with_bufs::<true, _>(
                    bins, grads, num_bins, bufs, out_hist, out_counts,
                )
            } else {
                build_histogram_dense_u8_contiguous_scalar_with_bufs::<false, _>(
                    bins, grads, num_bins, bufs, out_hist, out_counts,
                )
            }
        }
        KernelBackend::Avx2 | KernelBackend::Avx512 => {
            #[cfg(target_arch = "x86_64")]
            {
                crate::kernels::simd_x86::build_histogram_dense_u8_contiguous_with_bufs_avx2(
                    bins, grads, num_bins, bufs, overwrite, out_hist, out_counts,
                )
            }
            #[cfg(not(target_arch = "x86_64"))]
            {
                unreachable!("KernelBackend::resolve rejects Avx2 on non-x86_64 targets")
            }
        }
    }
}

/// Builds a histogram `(out_hist, out_counts)` over a contiguous `DenseU8` bin slice and
/// aligned `grads` slice with 0-ULP `Scalar == Avx2` bit identity.
pub fn build_histogram_dense_u8_contiguous(
    bins: &[u8],
    grads: &[GradHess],
    num_bins: u16,
    out_hist: &mut [HistBin],
    out_counts: &mut [u32],
    backend: KernelBackend,
) -> Result<()> {
    build_histogram_dense_u8_contiguous_with_bufs(
        bins,
        grads,
        num_bins,
        HistAccumBufs::FourBuf,
        true,
        out_hist,
        out_counts,
        backend,
    )
}

/// Builds or tile-accumulates an indexed `DenseU8` histogram using the selected [`HistAccumBufs`].
#[allow(clippy::too_many_arguments)]
pub fn build_histogram_dense_u8_indexed_with_bufs(
    bins: &[u8],
    indices: &[u32],
    ordered_grads: &[GradHess],
    num_bins: u16,
    bufs: HistAccumBufs,
    overwrite: bool,
    out_hist: &mut [HistBin],
    out_counts: &mut [u32],
    backend: KernelBackend,
) -> Result<()> {
    const CTX: &str = "build_histogram_dense_u8_indexed";
    let resolved = backend.resolve()?;
    if num_bins == 0 || num_bins > 256 {
        return Err(ArborError::InvalidData {
            context: CTX,
            reason: format!("num_bins for DenseU8 must be in 1..=256, got {num_bins}"),
        });
    }
    if indices.len() != ordered_grads.len() {
        return Err(ArborError::ShapeMismatch {
            context: CTX,
            expected: indices.len(),
            actual: ordered_grads.len(),
        });
    }
    if u32::try_from(indices.len()).is_err() {
        return Err(ArborError::InvalidData {
            context: CTX,
            reason: format!("index count {} exceeds u32::MAX", indices.len()),
        });
    }
    let nb = usize::from(num_bins);
    if out_hist.len() < nb {
        return Err(ArborError::ShapeMismatch {
            context: CTX,
            expected: nb,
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

    match resolved {
        KernelBackend::Scalar | KernelBackend::Auto => {
            if overwrite {
                build_histogram_dense_u8_indexed_scalar_with_bufs::<true, _>(
                    bins,
                    indices,
                    ordered_grads,
                    num_bins,
                    bufs,
                    out_hist,
                    out_counts,
                )
            } else {
                build_histogram_dense_u8_indexed_scalar_with_bufs::<false, _>(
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
        KernelBackend::Avx2 | KernelBackend::Avx512 => {
            #[cfg(target_arch = "x86_64")]
            {
                crate::kernels::simd_x86::build_histogram_dense_u8_indexed_with_bufs_avx2(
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
            #[cfg(not(target_arch = "x86_64"))]
            {
                unreachable!("KernelBackend::resolve rejects Avx2 on non-x86_64 targets")
            }
        }
    }
}

/// Builds a histogram `(out_hist, out_counts)` over an indexed leaf (`indices`, pre-gathered
/// `ordered_grads`) on a `DenseU8` column with 0-ULP `Scalar == Avx2` bit identity.
pub fn build_histogram_dense_u8_indexed(
    bins: &[u8],
    indices: &[u32],
    ordered_grads: &[GradHess],
    num_bins: u16,
    out_hist: &mut [HistBin],
    out_counts: &mut [u32],
    backend: KernelBackend,
) -> Result<()> {
    build_histogram_dense_u8_indexed_with_bufs(
        bins,
        indices,
        ordered_grads,
        num_bins,
        HistAccumBufs::FourBuf,
        true,
        out_hist,
        out_counts,
        backend,
    )
}

/// High-precision [`GradHessF64`] counterpart to [`build_histogram_dense_u8_contiguous_with_bufs`].
#[allow(clippy::too_many_arguments)]
pub fn build_histogram_dense_u8_contiguous_with_bufs_f64(
    bins: &[u8],
    grads: &[GradHessF64],
    num_bins: u16,
    bufs: HistAccumBufs,
    overwrite: bool,
    out_hist: &mut [HistBin],
    out_counts: &mut [u32],
    backend: KernelBackend,
) -> Result<()> {
    const CTX: &str = "build_histogram_dense_u8_contiguous";
    let _ = backend.resolve()?;
    if num_bins == 0 || num_bins > 256 {
        return Err(ArborError::InvalidData {
            context: CTX,
            reason: format!("num_bins for DenseU8 must be in 1..=256, got {num_bins}"),
        });
    }
    if bins.len() != grads.len() {
        return Err(ArborError::ShapeMismatch {
            context: CTX,
            expected: bins.len(),
            actual: grads.len(),
        });
    }
    if u32::try_from(bins.len()).is_err() {
        return Err(ArborError::InvalidData {
            context: CTX,
            reason: format!("row count {} exceeds u32::MAX", bins.len()),
        });
    }
    let nb = usize::from(num_bins);
    if out_hist.len() < nb {
        return Err(ArborError::ShapeMismatch {
            context: CTX,
            expected: nb,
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
    if overwrite {
        build_histogram_dense_u8_contiguous_scalar_with_bufs::<true, _>(
            bins, grads, num_bins, bufs, out_hist, out_counts,
        )
    } else {
        build_histogram_dense_u8_contiguous_scalar_with_bufs::<false, _>(
            bins, grads, num_bins, bufs, out_hist, out_counts,
        )
    }
}

/// High-precision [`GradHessF64`] counterpart to [`build_histogram_dense_u8_contiguous`].
pub fn build_histogram_dense_u8_contiguous_f64(
    bins: &[u8],
    grads: &[GradHessF64],
    num_bins: u16,
    out_hist: &mut [HistBin],
    out_counts: &mut [u32],
    backend: KernelBackend,
) -> Result<()> {
    build_histogram_dense_u8_contiguous_with_bufs_f64(
        bins,
        grads,
        num_bins,
        HistAccumBufs::FourBuf,
        true,
        out_hist,
        out_counts,
        backend,
    )
}

/// High-precision [`GradHessF64`] counterpart to [`build_histogram_dense_u8_indexed_with_bufs`].
#[allow(clippy::too_many_arguments)]
pub fn build_histogram_dense_u8_indexed_with_bufs_f64(
    bins: &[u8],
    indices: &[u32],
    ordered_grads: &[GradHessF64],
    num_bins: u16,
    bufs: HistAccumBufs,
    overwrite: bool,
    out_hist: &mut [HistBin],
    out_counts: &mut [u32],
    backend: KernelBackend,
) -> Result<()> {
    const CTX: &str = "build_histogram_dense_u8_indexed";
    let _ = backend.resolve()?;
    if num_bins == 0 || num_bins > 256 {
        return Err(ArborError::InvalidData {
            context: CTX,
            reason: format!("num_bins for DenseU8 must be in 1..=256, got {num_bins}"),
        });
    }
    if indices.len() != ordered_grads.len() {
        return Err(ArborError::ShapeMismatch {
            context: CTX,
            expected: indices.len(),
            actual: ordered_grads.len(),
        });
    }
    if u32::try_from(indices.len()).is_err() {
        return Err(ArborError::InvalidData {
            context: CTX,
            reason: format!("index count {} exceeds u32::MAX", indices.len()),
        });
    }
    let nb = usize::from(num_bins);
    if out_hist.len() < nb {
        return Err(ArborError::ShapeMismatch {
            context: CTX,
            expected: nb,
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
    if overwrite {
        build_histogram_dense_u8_indexed_scalar_with_bufs::<true, _>(
            bins,
            indices,
            ordered_grads,
            num_bins,
            bufs,
            out_hist,
            out_counts,
        )
    } else {
        build_histogram_dense_u8_indexed_scalar_with_bufs::<false, _>(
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

/// High-precision [`GradHessF64`] counterpart to [`build_histogram_dense_u8_indexed`].
pub fn build_histogram_dense_u8_indexed_f64(
    bins: &[u8],
    indices: &[u32],
    ordered_grads: &[GradHessF64],
    num_bins: u16,
    out_hist: &mut [HistBin],
    out_counts: &mut [u32],
    backend: KernelBackend,
) -> Result<()> {
    build_histogram_dense_u8_indexed_with_bufs_f64(
        bins,
        indices,
        ordered_grads,
        num_bins,
        HistAccumBufs::FourBuf,
        true,
        out_hist,
        out_counts,
        backend,
    )
}

/// Private helper trait unifying `u8` and `u16` sparse bin elements without code duplication.
trait SparseBinVal: Copy {
    fn as_usize(self) -> usize;
}

impl SparseBinVal for u8 {
    #[inline]
    fn as_usize(self) -> usize {
        usize::from(self)
    }
}

impl SparseBinVal for u16 {
    #[inline]
    fn as_usize(self) -> usize {
        usize::from(self)
    }
}

/// Validates O(1) structural invariants of a sparse column header against malformed enum literals.
#[inline]
fn validate_sparse_header(
    context: &'static str,
    num_rows: usize,
    row_indices: &[u32],
    sparse_bins_len: usize,
) -> Result<()> {
    if num_rows == 0 || u32::try_from(num_rows).is_err() {
        return Err(ArborError::InvalidData {
            context,
            reason: format!("num_rows must be in 1..={}, got {num_rows}", u32::MAX),
        });
    }
    if row_indices.len() != sparse_bins_len {
        return Err(ArborError::ShapeMismatch {
            context,
            expected: row_indices.len(),
            actual: sparse_bins_len,
        });
    }
    if row_indices.len() > num_rows {
        return Err(ArborError::InvalidData {
            context,
            reason: format!(
                "sparse entry count {} exceeds num_rows={num_rows}",
                row_indices.len()
            ),
        });
    }
    if let (Some(&first_sp), Some(&last_sp)) = (row_indices.first(), row_indices.last()) {
        if row_indices.len() > 1 && first_sp >= last_sp {
            return Err(ArborError::InvalidData {
                context,
                reason: format!(
                    "sparse row_indices are not strictly ascending: first={first_sp}, last={last_sp}"
                ),
            });
        }
        if (last_sp as usize) >= num_rows {
            return Err(ArborError::InvalidData {
                context,
                reason: format!("sparse row index {last_sp} out of bounds for num_rows={num_rows}"),
            });
        }
    }
    Ok(())
}

/// Validates O(1) endpoint monotonicity and bounds when caller claims `indices_known_sorted == Some(true)`.
#[inline]
fn validate_sorted_index_endpoints(
    context: &'static str,
    indices: &[u32],
    num_rows: usize,
) -> Result<()> {
    if let (Some(&first), Some(&last)) = (indices.first(), indices.last()) {
        if first > last {
            return Err(ArborError::InvalidData {
                context,
                reason: format!(
                    "indices_known_sorted=Some(true) violated: first index {first} > last index {last}"
                ),
            });
        }
        if (last as usize) >= num_rows {
            return Err(oob_row_error(context, last, num_rows));
        }
    }
    Ok(())
}

#[allow(clippy::too_many_arguments)]
fn sparse_contiguous_impl<B: SparseBinVal, G: GradSample>(
    num_rows: usize,
    row_indices: &[u32],
    sparse_bins: &[B],
    most_freq_bin: usize,
    num_bins: u16,
    row_range: Range<usize>,
    grads: &[G],
    leaf_total: HistBin,
    out_hist: &mut [HistBin],
    out_counts: &mut [u32],
) -> Result<()> {
    const CTX: &str = "build_histogram_sparse_contiguous";
    let nb = usize::from(num_bins);
    if num_bins == 0 {
        return Err(ArborError::InvalidData {
            context: CTX,
            reason: "num_bins must be >= 1, got 0".to_string(),
        });
    }
    if most_freq_bin >= nb {
        return Err(ArborError::InvalidData {
            context: CTX,
            reason: format!("most_freq_bin {most_freq_bin} out of bounds for num_bins={num_bins}"),
        });
    }
    validate_sparse_header(CTX, num_rows, row_indices, sparse_bins.len())?;
    if row_range.start > row_range.end || row_range.end > num_rows {
        return Err(ArborError::InvalidData {
            context: CTX,
            reason: format!(
                "row_range {}..{} out of bounds for num_rows={num_rows}",
                row_range.start, row_range.end
            ),
        });
    }
    if grads.len() != row_range.len() {
        return Err(ArborError::ShapeMismatch {
            context: CTX,
            expected: row_range.len(),
            actual: grads.len(),
        });
    }
    let Ok(leaf_count) = u32::try_from(row_range.len()) else {
        return Err(ArborError::InvalidData {
            context: CTX,
            reason: format!("row_range length {} exceeds u32::MAX", row_range.len()),
        });
    };
    if out_hist.len() < nb {
        return Err(ArborError::ShapeMismatch {
            context: CTX,
            expected: nb,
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

    out_hist[..nb].fill(HistBin::zero());
    out_counts[..nb].fill(0);

    if leaf_count == 0 {
        return Ok(());
    }

    let lo = row_indices.partition_point(|&r| (r as usize) < row_range.start);
    let hi = lo + row_indices[lo..].partition_point(|&r| (r as usize) < row_range.end);

    if lo == hi {
        out_hist[most_freq_bin] = leaf_total;
        out_counts[most_freq_bin] = leaf_count;
        return Ok(());
    }

    if lo > 0 && row_indices[lo] <= row_indices[lo - 1] {
        return Err(ArborError::InvalidData {
            context: CTX,
            reason: format!(
                "sparse row_indices are not strictly ascending at entry {lo}: {} followed by {}",
                row_indices[lo - 1],
                row_indices[lo]
            ),
        });
    }

    let mut non_mfb_sum = HistBin::zero();
    let mut non_mfb_count = 0u32;
    for p in lo..hi {
        let sp_row = row_indices[p];
        if p > lo && sp_row <= row_indices[p - 1] {
            return Err(ArborError::InvalidData {
                context: CTX,
                reason: format!(
                    "sparse row_indices are not strictly ascending at entry {p}: {} followed by {sp_row}",
                    row_indices[p - 1]
                ),
            });
        }
        let rid = sp_row as usize;
        if rid < row_range.start || rid >= row_range.end {
            return Err(ArborError::InvalidData {
                context: CTX,
                reason: format!(
                    "sparse row index {rid} at entry {p} outside row_range {}..{}",
                    row_range.start, row_range.end
                ),
            });
        }
        let b = sparse_bins[p].as_usize();
        if b >= nb {
            return Err(ArborError::InvalidData {
                context: CTX,
                reason: format!(
                    "sparse bin {b} at entry {p} out of bounds for num_bins={num_bins}"
                ),
            });
        }
        if b == most_freq_bin {
            return Err(ArborError::InvalidData {
                context: CTX,
                reason: format!(
                    "sparse entry {p} (row {rid}) explicitly stores omitted most_freq_bin={most_freq_bin}"
                ),
            });
        }
        let gh = grads[rid - row_range.start];
        gh.accumulate_into(&mut out_hist[b]);
        out_counts[b] += 1;
        gh.accumulate_into(&mut non_mfb_sum);
        non_mfb_count += 1;
    }

    let Some(mfb_count) = leaf_count.checked_sub(non_mfb_count) else {
        return Err(ArborError::InvalidData {
            context: CTX,
            reason: format!(
                "sparse non-default count ({non_mfb_count}) exceeds leaf_count ({leaf_count})"
            ),
        });
    };
    out_counts[most_freq_bin] = mfb_count;
    if mfb_count == 0 {
        out_hist[most_freq_bin] = HistBin::zero();
    } else {
        let diff = HistBin::subtract(leaf_total, non_mfb_sum);
        if !check_bin_cancellation(leaf_total, non_mfb_sum, diff) {
            out_hist[most_freq_bin] = diff;
        } else {
            // Exact recomputation over omitted `most_freq_bin` rows on cancellation.
            let mut mfb_hist = HistBin::zero();
            let mut sp = lo;
            for (offset, &gh) in grads.iter().enumerate() {
                let r = (row_range.start + offset) as u32;
                while sp < hi && row_indices[sp] < r {
                    sp += 1;
                }
                if sp < hi && row_indices[sp] == r {
                    sp += 1;
                } else {
                    gh.accumulate_into(&mut mfb_hist);
                }
            }
            out_hist[most_freq_bin] = mfb_hist;
        }
    }

    Ok(())
}

#[allow(clippy::too_many_arguments)]
fn sparse_indexed_impl<B: SparseBinVal, G: GradSample>(
    num_rows: usize,
    row_indices: &[u32],
    sparse_bins: &[B],
    most_freq_bin: usize,
    num_bins: u16,
    indices: &[u32],
    ordered_grads: &[G],
    indices_known_sorted: Option<bool>,
    leaf_total: HistBin,
    out_hist: &mut [HistBin],
    out_counts: &mut [u32],
) -> Result<()> {
    const CTX: &str = "build_histogram_sparse_indexed";
    let nb = usize::from(num_bins);
    if num_bins == 0 {
        return Err(ArborError::InvalidData {
            context: CTX,
            reason: "num_bins must be >= 1, got 0".to_string(),
        });
    }
    if most_freq_bin >= nb {
        return Err(ArborError::InvalidData {
            context: CTX,
            reason: format!("most_freq_bin {most_freq_bin} out of bounds for num_bins={num_bins}"),
        });
    }
    validate_sparse_header(CTX, num_rows, row_indices, sparse_bins.len())?;
    if indices.len() != ordered_grads.len() {
        return Err(ArborError::ShapeMismatch {
            context: CTX,
            expected: indices.len(),
            actual: ordered_grads.len(),
        });
    }
    let Ok(leaf_count) = u32::try_from(indices.len()) else {
        return Err(ArborError::InvalidData {
            context: CTX,
            reason: format!("index count {} exceeds u32::MAX", indices.len()),
        });
    };
    if out_hist.len() < nb {
        return Err(ArborError::ShapeMismatch {
            context: CTX,
            expected: nb,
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

    out_hist[..nb].fill(HistBin::zero());
    out_counts[..nb].fill(0);

    if leaf_count == 0 {
        return Ok(());
    }

    let is_sorted = match indices_known_sorted {
        Some(true) => {
            validate_sorted_index_endpoints(CTX, indices, num_rows)?;
            true
        }
        Some(false) => false,
        None => {
            let mut sorted = true;
            let mut prev = 0u32;
            for (pos, &rid) in indices.iter().enumerate() {
                if (rid as usize) >= num_rows {
                    return Err(oob_row_error(CTX, rid, num_rows));
                }
                if pos > 0 && rid < prev {
                    sorted = false;
                }
                prev = rid;
            }
            sorted
        }
    };

    if !is_sorted {
        // Exact O(k log nnz) fallback: every row is looked up directly so omitted `most_freq_bin`
        // rows are accumulated without subtraction or cancellation.
        for (&rid, &gh) in indices.iter().zip(ordered_grads.iter()) {
            if (rid as usize) >= num_rows {
                return Err(oob_row_error(CTX, rid, num_rows));
            }
            match row_indices.binary_search(&rid) {
                Ok(p) => {
                    let b = sparse_bins[p].as_usize();
                    if b >= nb {
                        return Err(ArborError::InvalidData {
                            context: CTX,
                            reason: format!(
                                "sparse bin {b} at entry {p} out of bounds for num_bins={num_bins}"
                            ),
                        });
                    }
                    if b == most_freq_bin {
                        return Err(ArborError::InvalidData {
                            context: CTX,
                            reason: format!(
                                "sparse entry {p} (row {rid}) explicitly stores omitted most_freq_bin={most_freq_bin}"
                            ),
                        });
                    }
                    gh.accumulate_into(&mut out_hist[b]);
                    out_counts[b] += 1;
                }
                Err(_) => {
                    gh.accumulate_into(&mut out_hist[most_freq_bin]);
                    out_counts[most_freq_bin] += 1;
                }
            }
        }
        return Ok(());
    }

    // Sorted `indices` path (monotone non-decreasing, supporting duplicate bagged indices).
    let first_rid = indices[0];
    let last_rid = indices[indices.len() - 1];
    let lo = row_indices.partition_point(|&r| r < first_rid);
    let hi = lo + row_indices[lo..].partition_point(|&r| r <= last_rid);

    if lo == hi {
        // O(log nnz) fast path: zero non-mfb entries intersect this leaf!
        out_hist[most_freq_bin] = leaf_total;
        out_counts[most_freq_bin] = leaf_count;
        return Ok(());
    }

    if lo > 0 && row_indices[lo] <= row_indices[lo - 1] {
        return Err(ArborError::InvalidData {
            context: CTX,
            reason: format!(
                "sparse row_indices are not strictly ascending at entry {lo}: {} followed by {}",
                row_indices[lo - 1],
                row_indices[lo]
            ),
        });
    }

    let mut non_mfb_sum = HistBin::zero();
    let mut non_mfb_count = 0u32;

    if (hi - lo).saturating_mul(16) < indices.len() {
        // Tier 2: galloping binary search when sparse entries are much rarer than leaf rows.
        let mut cursor = 0usize;
        for p in lo..hi {
            let sp_row = row_indices[p];
            if p > lo && sp_row <= row_indices[p - 1] {
                return Err(ArborError::InvalidData {
                    context: CTX,
                    reason: format!(
                        "sparse row_indices are not strictly ascending at entry {p}: {} followed by {sp_row}",
                        row_indices[p - 1]
                    ),
                });
            }
            if (sp_row as usize) >= num_rows {
                return Err(ArborError::InvalidData {
                    context: CTX,
                    reason: format!(
                        "sparse row index {sp_row} at entry {p} out of bounds for num_rows={num_rows}"
                    ),
                });
            }
            let pos = cursor + indices[cursor..].partition_point(|&r| r < sp_row);
            cursor = pos;
            if cursor >= indices.len() {
                continue;
            }
            if indices[cursor] == sp_row {
                let b = sparse_bins[p].as_usize();
                if b >= nb {
                    return Err(ArborError::InvalidData {
                        context: CTX,
                        reason: format!(
                            "sparse bin {b} at entry {p} out of bounds for num_bins={num_bins}"
                        ),
                    });
                }
                if b == most_freq_bin {
                    return Err(ArborError::InvalidData {
                        context: CTX,
                        reason: format!(
                            "sparse entry {p} (row {sp_row}) explicitly stores omitted most_freq_bin={most_freq_bin}"
                        ),
                    });
                }
                while cursor < indices.len() && indices[cursor] == sp_row {
                    let gh = ordered_grads[cursor];
                    gh.accumulate_into(&mut out_hist[b]);
                    out_counts[b] += 1;
                    gh.accumulate_into(&mut non_mfb_sum);
                    non_mfb_count += 1;
                    cursor += 1;
                }
            }
        }
    } else {
        // Tier 3: O(k + m) two-pointer merge.
        let mut i = 0usize;
        let mut p = lo;
        while i < indices.len() && p < hi {
            let rid = indices[i];
            if i > 0 && rid < indices[i - 1] {
                return Err(ArborError::InvalidData {
                    context: CTX,
                    reason: format!(
                        "indices_known_sorted=Some(true) violated at position {i}: {} followed by {rid}",
                        indices[i - 1]
                    ),
                });
            }
            if (rid as usize) >= num_rows {
                return Err(oob_row_error(CTX, rid, num_rows));
            }
            let sp_row = row_indices[p];
            if p > lo && sp_row <= row_indices[p - 1] {
                return Err(ArborError::InvalidData {
                    context: CTX,
                    reason: format!(
                        "sparse row_indices are not strictly ascending at entry {p}: {} followed by {sp_row}",
                        row_indices[p - 1]
                    ),
                });
            }
            if (sp_row as usize) >= num_rows {
                return Err(ArborError::InvalidData {
                    context: CTX,
                    reason: format!(
                        "sparse row index {sp_row} at entry {p} out of bounds for num_rows={num_rows}"
                    ),
                });
            }
            if rid < sp_row {
                i += 1;
            } else if rid > sp_row {
                p += 1;
            } else {
                let b = sparse_bins[p].as_usize();
                if b >= nb {
                    return Err(ArborError::InvalidData {
                        context: CTX,
                        reason: format!(
                            "sparse bin {b} at entry {p} out of bounds for num_bins={num_bins}"
                        ),
                    });
                }
                if b == most_freq_bin {
                    return Err(ArborError::InvalidData {
                        context: CTX,
                        reason: format!(
                            "sparse entry {p} (row {sp_row}) explicitly stores omitted most_freq_bin={most_freq_bin}"
                        ),
                    });
                }
                let gh = ordered_grads[i];
                gh.accumulate_into(&mut out_hist[b]);
                out_counts[b] += 1;
                gh.accumulate_into(&mut non_mfb_sum);
                non_mfb_count += 1;
                i += 1;
                if i == indices.len() || indices[i] != sp_row {
                    p += 1;
                }
            }
        }
        // Finish validating monotonicity of any remaining `row_indices[p..hi]` entries.
        while p < hi {
            let sp_row = row_indices[p];
            if p > lo && sp_row <= row_indices[p - 1] {
                return Err(ArborError::InvalidData {
                    context: CTX,
                    reason: format!(
                        "sparse row_indices are not strictly ascending at entry {p}: {} followed by {sp_row}",
                        row_indices[p - 1]
                    ),
                });
            }
            p += 1;
        }
    }

    let Some(mfb_count) = leaf_count.checked_sub(non_mfb_count) else {
        return Err(ArborError::InvalidData {
            context: CTX,
            reason: format!(
                "sparse non-default count ({non_mfb_count}) exceeds leaf_count ({leaf_count})"
            ),
        });
    };
    out_counts[most_freq_bin] = mfb_count;
    if mfb_count == 0 {
        out_hist[most_freq_bin] = HistBin::zero();
    } else if non_mfb_count == 0 {
        out_hist[most_freq_bin] = leaf_total;
    } else {
        let diff = HistBin::subtract(leaf_total, non_mfb_sum);
        if !check_bin_cancellation(leaf_total, non_mfb_sum, diff) {
            out_hist[most_freq_bin] = diff;
        } else {
            // Exact recomputation over omitted `most_freq_bin` rows on cancellation.
            let mut mfb_hist = HistBin::zero();
            let mut sp = lo;
            for (&rid, &gh) in indices.iter().zip(ordered_grads.iter()) {
                while sp < hi && row_indices[sp] < rid {
                    sp += 1;
                }
                if sp < hi && row_indices[sp] == rid {
                    // Omitted only if not in sparse array; do not advance `sp` to support duplicates.
                } else {
                    gh.accumulate_into(&mut mfb_hist);
                }
            }
            out_hist[most_freq_bin] = mfb_hist;
        }
    }

    Ok(())
}

fn build_histogram_sparse_contiguous_generic<G: GradSample>(
    column: &FeatureColumn,
    num_bins: u16,
    row_range: Range<usize>,
    grads: &[G],
    leaf_total: HistBin,
    out_hist: &mut [HistBin],
    out_counts: &mut [u32],
) -> Result<()> {
    match column {
        FeatureColumn::SparseU8 {
            num_rows,
            row_indices,
            bins,
            most_freq_bin,
        } => {
            if num_bins > 256 {
                return Err(ArborError::InvalidData {
                    context: "build_histogram_sparse_contiguous",
                    reason: format!("num_bins for SparseU8 must be <= 256, got {num_bins}"),
                });
            }
            sparse_contiguous_impl(
                *num_rows,
                row_indices.as_slice(),
                bins.as_slice(),
                usize::from(*most_freq_bin),
                num_bins,
                row_range,
                grads,
                leaf_total,
                out_hist,
                out_counts,
            )
        }
        FeatureColumn::SparseU16 {
            num_rows,
            row_indices,
            bins,
            most_freq_bin,
        } => sparse_contiguous_impl(
            *num_rows,
            row_indices.as_slice(),
            bins.as_slice(),
            usize::from(*most_freq_bin),
            num_bins,
            row_range,
            grads,
            leaf_total,
            out_hist,
            out_counts,
        ),
        _ => Err(ArborError::InvalidData {
            context: "build_histogram_sparse_contiguous",
            reason: "expected FeatureColumn::SparseU8 or SparseU16".to_string(),
        }),
    }
}

/// Builds a histogram for a [`FeatureColumn::SparseU8`] or [`FeatureColumn::SparseU16`] column
/// over a contiguous `row_range` with `O(1)` `most_freq_bin` reconstruction and cancellation fallback.
pub fn build_histogram_sparse_contiguous(
    column: &FeatureColumn,
    num_bins: u16,
    row_range: Range<usize>,
    grads: &[GradHess],
    leaf_total: HistBin,
    out_hist: &mut [HistBin],
    out_counts: &mut [u32],
) -> Result<()> {
    build_histogram_sparse_contiguous_generic(
        column, num_bins, row_range, grads, leaf_total, out_hist, out_counts,
    )
}

/// High-precision [`GradHessF64`] counterpart to [`build_histogram_sparse_contiguous`].
pub fn build_histogram_sparse_contiguous_f64(
    column: &FeatureColumn,
    num_bins: u16,
    row_range: Range<usize>,
    grads: &[GradHessF64],
    leaf_total: HistBin,
    out_hist: &mut [HistBin],
    out_counts: &mut [u32],
) -> Result<()> {
    build_histogram_sparse_contiguous_generic(
        column, num_bins, row_range, grads, leaf_total, out_hist, out_counts,
    )
}

#[allow(clippy::too_many_arguments)]
fn build_histogram_sparse_indexed_generic<G: GradSample>(
    column: &FeatureColumn,
    num_bins: u16,
    indices: &[u32],
    ordered_grads: &[G],
    indices_known_sorted: Option<bool>,
    leaf_total: HistBin,
    out_hist: &mut [HistBin],
    out_counts: &mut [u32],
) -> Result<()> {
    match column {
        FeatureColumn::SparseU8 {
            num_rows,
            row_indices,
            bins,
            most_freq_bin,
        } => {
            if num_bins > 256 {
                return Err(ArborError::InvalidData {
                    context: "build_histogram_sparse_indexed",
                    reason: format!("num_bins for SparseU8 must be <= 256, got {num_bins}"),
                });
            }
            sparse_indexed_impl(
                *num_rows,
                row_indices.as_slice(),
                bins.as_slice(),
                usize::from(*most_freq_bin),
                num_bins,
                indices,
                ordered_grads,
                indices_known_sorted,
                leaf_total,
                out_hist,
                out_counts,
            )
        }
        FeatureColumn::SparseU16 {
            num_rows,
            row_indices,
            bins,
            most_freq_bin,
        } => sparse_indexed_impl(
            *num_rows,
            row_indices.as_slice(),
            bins.as_slice(),
            usize::from(*most_freq_bin),
            num_bins,
            indices,
            ordered_grads,
            indices_known_sorted,
            leaf_total,
            out_hist,
            out_counts,
        ),
        _ => Err(ArborError::InvalidData {
            context: "build_histogram_sparse_indexed",
            reason: "expected FeatureColumn::SparseU8 or SparseU16".to_string(),
        }),
    }
}

/// Builds a histogram for a [`FeatureColumn::SparseU8`] or [`FeatureColumn::SparseU16`] column
/// over an indexed leaf (`indices`, `ordered_grads`) using 3-tier sorted dispatch + unsorted
/// binary-search fallback and `O(1)` `most_freq_bin` cancellation-guarded reconstruction.
#[allow(clippy::too_many_arguments)]
pub fn build_histogram_sparse_indexed(
    column: &FeatureColumn,
    num_bins: u16,
    indices: &[u32],
    ordered_grads: &[GradHess],
    indices_known_sorted: Option<bool>,
    leaf_total: HistBin,
    out_hist: &mut [HistBin],
    out_counts: &mut [u32],
) -> Result<()> {
    build_histogram_sparse_indexed_generic(
        column,
        num_bins,
        indices,
        ordered_grads,
        indices_known_sorted,
        leaf_total,
        out_hist,
        out_counts,
    )
}

/// High-precision [`GradHessF64`] counterpart to [`build_histogram_sparse_indexed`].
#[allow(clippy::too_many_arguments)]
pub fn build_histogram_sparse_indexed_f64(
    column: &FeatureColumn,
    num_bins: u16,
    indices: &[u32],
    ordered_grads: &[GradHessF64],
    indices_known_sorted: Option<bool>,
    leaf_total: HistBin,
    out_hist: &mut [HistBin],
    out_counts: &mut [u32],
) -> Result<()> {
    build_histogram_sparse_indexed_generic(
        column,
        num_bins,
        indices,
        ordered_grads,
        indices_known_sorted,
        leaf_total,
        out_hist,
        out_counts,
    )
}

/// Unified contiguous column histogram dispatcher covering `Trivial`, `DenseU8`, `SparseU8`, and
/// `SparseU16`.
#[allow(clippy::too_many_arguments)]
pub fn build_column_histogram_contiguous(
    column: &FeatureColumn,
    meta: &FeatureColumnMeta,
    row_range: Range<usize>,
    grads: &[GradHess],
    leaf_total: HistBin,
    out_hist: &mut [HistBin],
    out_counts: &mut [u32],
    backend: KernelBackend,
) -> Result<()> {
    const CTX: &str = "build_column_histogram_contiguous";
    let _ = backend.resolve()?;
    meta.validate()?;

    match column {
        FeatureColumn::Trivial { num_rows } => {
            if !meta.is_trivial {
                return Err(ArborError::InvalidData {
                    context: CTX,
                    reason: "Trivial column paired with non-trivial FeatureColumnMeta".to_string(),
                });
            }
            if row_range.start > row_range.end || row_range.end > *num_rows {
                return Err(ArborError::InvalidData {
                    context: CTX,
                    reason: format!(
                        "row_range {}..{} out of bounds for num_rows={num_rows}",
                        row_range.start, row_range.end
                    ),
                });
            }
            if grads.len() != row_range.len() {
                return Err(ArborError::ShapeMismatch {
                    context: CTX,
                    expected: row_range.len(),
                    actual: grads.len(),
                });
            }
            let Ok(leaf_count) = u32::try_from(row_range.len()) else {
                return Err(ArborError::InvalidData {
                    context: CTX,
                    reason: format!("row_range length {} exceeds u32::MAX", row_range.len()),
                });
            };
            if out_hist.is_empty() && out_counts.is_empty() {
                return Ok(());
            }
            if out_hist.is_empty() || out_counts.is_empty() {
                return Err(ArborError::ShapeMismatch {
                    context: CTX,
                    expected: out_hist.len().max(1),
                    actual: out_counts.len(),
                });
            }
            out_hist[0] = leaf_total;
            out_counts[0] = leaf_count;
            Ok(())
        }
        FeatureColumn::DenseU4 {
            num_rows,
            packed_bins,
        } => build_histogram_dense_u4_contiguous(
            packed_bins.as_slice(),
            *num_rows,
            row_range,
            grads,
            meta.num_bins,
            out_hist,
            out_counts,
            backend,
        ),
        FeatureColumn::DenseU8 { bins } => {
            if row_range.start > row_range.end || row_range.end > bins.len() {
                return Err(ArborError::InvalidData {
                    context: CTX,
                    reason: format!(
                        "row_range {}..{} out of bounds for num_rows={}",
                        row_range.start,
                        row_range.end,
                        bins.len()
                    ),
                });
            }
            build_histogram_dense_u8_contiguous(
                &bins.as_slice()[row_range],
                grads,
                meta.num_bins,
                out_hist,
                out_counts,
                backend,
            )
        }
        FeatureColumn::DenseU16 { bins } => build_histogram_dense_u16_contiguous(
            bins.as_slice(),
            row_range,
            grads,
            meta.num_bins,
            out_hist,
            out_counts,
            backend,
        ),
        FeatureColumn::SparseU8 { most_freq_bin, .. } => {
            if u16::from(*most_freq_bin) != meta.most_freq_bin {
                return Err(ArborError::InvalidData {
                    context: CTX,
                    reason: format!(
                        "SparseU8 most_freq_bin ({most_freq_bin}) != meta.most_freq_bin ({})",
                        meta.most_freq_bin
                    ),
                });
            }
            build_histogram_sparse_contiguous(
                column,
                meta.num_bins,
                row_range,
                grads,
                leaf_total,
                out_hist,
                out_counts,
            )
        }
        FeatureColumn::SparseU16 { most_freq_bin, .. } => {
            if *most_freq_bin != meta.most_freq_bin {
                return Err(ArborError::InvalidData {
                    context: CTX,
                    reason: format!(
                        "SparseU16 most_freq_bin ({most_freq_bin}) != meta.most_freq_bin ({})",
                        meta.most_freq_bin
                    ),
                });
            }
            build_histogram_sparse_contiguous(
                column,
                meta.num_bins,
                row_range,
                grads,
                leaf_total,
                out_hist,
                out_counts,
            )
        }
    }
}

/// High-precision [`GradHessF64`] counterpart to [`build_column_histogram_contiguous`].
#[allow(clippy::too_many_arguments)]
pub fn build_column_histogram_contiguous_f64(
    column: &FeatureColumn,
    meta: &FeatureColumnMeta,
    row_range: Range<usize>,
    grads: &[GradHessF64],
    leaf_total: HistBin,
    out_hist: &mut [HistBin],
    out_counts: &mut [u32],
    backend: KernelBackend,
) -> Result<()> {
    const CTX: &str = "build_column_histogram_contiguous";
    let _ = backend.resolve()?;
    meta.validate()?;

    match column {
        FeatureColumn::Trivial { num_rows } => {
            if !meta.is_trivial {
                return Err(ArborError::InvalidData {
                    context: CTX,
                    reason: "Trivial column paired with non-trivial FeatureColumnMeta".to_string(),
                });
            }
            if row_range.start > row_range.end || row_range.end > *num_rows {
                return Err(ArborError::InvalidData {
                    context: CTX,
                    reason: format!(
                        "row_range {}..{} out of bounds for num_rows={num_rows}",
                        row_range.start, row_range.end
                    ),
                });
            }
            if grads.len() != row_range.len() {
                return Err(ArborError::ShapeMismatch {
                    context: CTX,
                    expected: row_range.len(),
                    actual: grads.len(),
                });
            }
            let Ok(leaf_count) = u32::try_from(row_range.len()) else {
                return Err(ArborError::InvalidData {
                    context: CTX,
                    reason: format!("row_range length {} exceeds u32::MAX", row_range.len()),
                });
            };
            if out_hist.is_empty() && out_counts.is_empty() {
                return Ok(());
            }
            if out_hist.is_empty() || out_counts.is_empty() {
                return Err(ArborError::ShapeMismatch {
                    context: CTX,
                    expected: out_hist.len().max(1),
                    actual: out_counts.len(),
                });
            }
            out_hist[0] = leaf_total;
            out_counts[0] = leaf_count;
            Ok(())
        }
        FeatureColumn::DenseU4 {
            num_rows,
            packed_bins,
        } => build_histogram_dense_u4_contiguous_f64(
            packed_bins.as_slice(),
            *num_rows,
            row_range,
            grads,
            meta.num_bins,
            out_hist,
            out_counts,
            backend,
        ),
        FeatureColumn::DenseU8 { bins } => {
            if row_range.start > row_range.end || row_range.end > bins.len() {
                return Err(ArborError::InvalidData {
                    context: CTX,
                    reason: format!(
                        "row_range {}..{} out of bounds for num_rows={}",
                        row_range.start,
                        row_range.end,
                        bins.len()
                    ),
                });
            }
            build_histogram_dense_u8_contiguous_f64(
                &bins.as_slice()[row_range],
                grads,
                meta.num_bins,
                out_hist,
                out_counts,
                backend,
            )
        }
        FeatureColumn::DenseU16 { bins } => build_histogram_dense_u16_contiguous_f64(
            bins.as_slice(),
            row_range,
            grads,
            meta.num_bins,
            out_hist,
            out_counts,
            backend,
        ),
        FeatureColumn::SparseU8 { most_freq_bin, .. } => {
            if u16::from(*most_freq_bin) != meta.most_freq_bin {
                return Err(ArborError::InvalidData {
                    context: CTX,
                    reason: format!(
                        "SparseU8 most_freq_bin ({most_freq_bin}) != meta.most_freq_bin ({})",
                        meta.most_freq_bin
                    ),
                });
            }
            build_histogram_sparse_contiguous_f64(
                column,
                meta.num_bins,
                row_range,
                grads,
                leaf_total,
                out_hist,
                out_counts,
            )
        }
        FeatureColumn::SparseU16 { most_freq_bin, .. } => {
            if *most_freq_bin != meta.most_freq_bin {
                return Err(ArborError::InvalidData {
                    context: CTX,
                    reason: format!(
                        "SparseU16 most_freq_bin ({most_freq_bin}) != meta.most_freq_bin ({})",
                        meta.most_freq_bin
                    ),
                });
            }
            build_histogram_sparse_contiguous_f64(
                column,
                meta.num_bins,
                row_range,
                grads,
                leaf_total,
                out_hist,
                out_counts,
            )
        }
    }
}

/// Unified indexed column histogram dispatcher covering `Trivial`, `DenseU8`, `SparseU8`, and
/// `SparseU16`.
#[allow(clippy::too_many_arguments)]
pub fn build_column_histogram_indexed(
    column: &FeatureColumn,
    meta: &FeatureColumnMeta,
    indices: &[u32],
    ordered_grads: &[GradHess],
    indices_known_sorted: Option<bool>,
    leaf_total: HistBin,
    out_hist: &mut [HistBin],
    out_counts: &mut [u32],
    backend: KernelBackend,
) -> Result<()> {
    const CTX: &str = "build_column_histogram_indexed";
    let _ = backend.resolve()?;
    meta.validate()?;

    match column {
        FeatureColumn::Trivial { num_rows } => {
            if !meta.is_trivial {
                return Err(ArborError::InvalidData {
                    context: CTX,
                    reason: "Trivial column paired with non-trivial FeatureColumnMeta".to_string(),
                });
            }
            if indices.len() != ordered_grads.len() {
                return Err(ArborError::ShapeMismatch {
                    context: CTX,
                    expected: indices.len(),
                    actual: ordered_grads.len(),
                });
            }
            let Ok(leaf_count) = u32::try_from(indices.len()) else {
                return Err(ArborError::InvalidData {
                    context: CTX,
                    reason: format!("index count {} exceeds u32::MAX", indices.len()),
                });
            };
            if indices_known_sorted == Some(true) {
                validate_sorted_index_endpoints(CTX, indices, *num_rows)?;
            } else {
                for &rid in indices {
                    if (rid as usize) >= *num_rows {
                        return Err(oob_row_error(CTX, rid, *num_rows));
                    }
                }
            }
            if out_hist.is_empty() && out_counts.is_empty() {
                return Ok(());
            }
            if out_hist.is_empty() || out_counts.is_empty() {
                return Err(ArborError::ShapeMismatch {
                    context: CTX,
                    expected: out_hist.len().max(1),
                    actual: out_counts.len(),
                });
            }
            out_hist[0] = leaf_total;
            out_counts[0] = leaf_count;
            Ok(())
        }
        FeatureColumn::DenseU4 {
            num_rows,
            packed_bins,
        } => build_histogram_dense_u4_indexed(
            packed_bins.as_slice(),
            *num_rows,
            indices,
            ordered_grads,
            meta.num_bins,
            out_hist,
            out_counts,
            backend,
        ),
        FeatureColumn::DenseU8 { bins } => build_histogram_dense_u8_indexed(
            bins.as_slice(),
            indices,
            ordered_grads,
            meta.num_bins,
            out_hist,
            out_counts,
            backend,
        ),
        FeatureColumn::DenseU16 { bins } => build_histogram_dense_u16_indexed(
            bins.as_slice(),
            indices,
            ordered_grads,
            meta.num_bins,
            out_hist,
            out_counts,
            backend,
        ),
        FeatureColumn::SparseU8 { most_freq_bin, .. } => {
            if u16::from(*most_freq_bin) != meta.most_freq_bin {
                return Err(ArborError::InvalidData {
                    context: CTX,
                    reason: format!(
                        "SparseU8 most_freq_bin ({most_freq_bin}) != meta.most_freq_bin ({})",
                        meta.most_freq_bin
                    ),
                });
            }
            build_histogram_sparse_indexed(
                column,
                meta.num_bins,
                indices,
                ordered_grads,
                indices_known_sorted,
                leaf_total,
                out_hist,
                out_counts,
            )
        }
        FeatureColumn::SparseU16 { most_freq_bin, .. } => {
            if *most_freq_bin != meta.most_freq_bin {
                return Err(ArborError::InvalidData {
                    context: CTX,
                    reason: format!(
                        "SparseU16 most_freq_bin ({most_freq_bin}) != meta.most_freq_bin ({})",
                        meta.most_freq_bin
                    ),
                });
            }
            build_histogram_sparse_indexed(
                column,
                meta.num_bins,
                indices,
                ordered_grads,
                indices_known_sorted,
                leaf_total,
                out_hist,
                out_counts,
            )
        }
    }
}

/// High-precision [`GradHessF64`] counterpart to [`build_column_histogram_indexed`].
#[allow(clippy::too_many_arguments)]
pub fn build_column_histogram_indexed_f64(
    column: &FeatureColumn,
    meta: &FeatureColumnMeta,
    indices: &[u32],
    ordered_grads: &[GradHessF64],
    indices_known_sorted: Option<bool>,
    leaf_total: HistBin,
    out_hist: &mut [HistBin],
    out_counts: &mut [u32],
    backend: KernelBackend,
) -> Result<()> {
    const CTX: &str = "build_column_histogram_indexed";
    let _ = backend.resolve()?;
    meta.validate()?;

    match column {
        FeatureColumn::Trivial { num_rows } => {
            if !meta.is_trivial {
                return Err(ArborError::InvalidData {
                    context: CTX,
                    reason: "Trivial column paired with non-trivial FeatureColumnMeta".to_string(),
                });
            }
            if indices.len() != ordered_grads.len() {
                return Err(ArborError::ShapeMismatch {
                    context: CTX,
                    expected: indices.len(),
                    actual: ordered_grads.len(),
                });
            }
            let Ok(leaf_count) = u32::try_from(indices.len()) else {
                return Err(ArborError::InvalidData {
                    context: CTX,
                    reason: format!("index count {} exceeds u32::MAX", indices.len()),
                });
            };
            if indices_known_sorted == Some(true) {
                validate_sorted_index_endpoints(CTX, indices, *num_rows)?;
            } else {
                for &rid in indices {
                    if (rid as usize) >= *num_rows {
                        return Err(oob_row_error(CTX, rid, *num_rows));
                    }
                }
            }
            if out_hist.is_empty() && out_counts.is_empty() {
                return Ok(());
            }
            if out_hist.is_empty() || out_counts.is_empty() {
                return Err(ArborError::ShapeMismatch {
                    context: CTX,
                    expected: out_hist.len().max(1),
                    actual: out_counts.len(),
                });
            }
            out_hist[0] = leaf_total;
            out_counts[0] = leaf_count;
            Ok(())
        }
        FeatureColumn::DenseU4 {
            num_rows,
            packed_bins,
        } => build_histogram_dense_u4_indexed_f64(
            packed_bins.as_slice(),
            *num_rows,
            indices,
            ordered_grads,
            meta.num_bins,
            out_hist,
            out_counts,
            backend,
        ),
        FeatureColumn::DenseU8 { bins } => build_histogram_dense_u8_indexed_f64(
            bins.as_slice(),
            indices,
            ordered_grads,
            meta.num_bins,
            out_hist,
            out_counts,
            backend,
        ),
        FeatureColumn::DenseU16 { bins } => build_histogram_dense_u16_indexed_f64(
            bins.as_slice(),
            indices,
            ordered_grads,
            meta.num_bins,
            out_hist,
            out_counts,
            backend,
        ),
        FeatureColumn::SparseU8 { most_freq_bin, .. } => {
            if u16::from(*most_freq_bin) != meta.most_freq_bin {
                return Err(ArborError::InvalidData {
                    context: CTX,
                    reason: format!(
                        "SparseU8 most_freq_bin ({most_freq_bin}) != meta.most_freq_bin ({})",
                        meta.most_freq_bin
                    ),
                });
            }
            build_histogram_sparse_indexed_f64(
                column,
                meta.num_bins,
                indices,
                ordered_grads,
                indices_known_sorted,
                leaf_total,
                out_hist,
                out_counts,
            )
        }
        FeatureColumn::SparseU16 { most_freq_bin, .. } => {
            if *most_freq_bin != meta.most_freq_bin {
                return Err(ArborError::InvalidData {
                    context: CTX,
                    reason: format!(
                        "SparseU16 most_freq_bin ({most_freq_bin}) != meta.most_freq_bin ({})",
                        meta.most_freq_bin
                    ),
                });
            }
            build_histogram_sparse_indexed_f64(
                column,
                meta.num_bins,
                indices,
                ordered_grads,
                indices_known_sorted,
                leaf_total,
                out_hist,
                out_counts,
            )
        }
    }
}

/// Unified contiguous column histogram dispatcher supporting `HistAccumBufs` (`OneBuf`/`TwoBuf`/`FourBuf`)
/// and tile-accumulate mode (`overwrite == false` accumulates onto existing `out_hist`/`out_counts`
/// for dense columns).
#[allow(clippy::too_many_arguments)]
pub fn build_column_histogram_contiguous_with_bufs(
    column: &FeatureColumn,
    meta: &FeatureColumnMeta,
    row_range: Range<usize>,
    grads: &[GradHess],
    leaf_total: HistBin,
    bufs: HistAccumBufs,
    overwrite: bool,
    out_hist: &mut [HistBin],
    out_counts: &mut [u32],
    backend: KernelBackend,
) -> Result<()> {
    const CTX: &str = "build_column_histogram_contiguous_with_bufs";
    let _ = backend.resolve()?;
    meta.validate()?;
    match column {
        FeatureColumn::DenseU4 {
            num_rows,
            packed_bins,
        } => build_histogram_dense_u4_contiguous_with_bufs(
            packed_bins.as_slice(),
            *num_rows,
            row_range,
            grads,
            meta.num_bins,
            bufs,
            overwrite,
            out_hist,
            out_counts,
            backend,
        ),
        FeatureColumn::DenseU8 { bins } => {
            if row_range.start > row_range.end || row_range.end > bins.len() {
                return Err(ArborError::InvalidData {
                    context: CTX,
                    reason: format!(
                        "row_range {}..{} out of bounds for num_rows={}",
                        row_range.start,
                        row_range.end,
                        bins.len()
                    ),
                });
            }
            build_histogram_dense_u8_contiguous_with_bufs(
                &bins.as_slice()[row_range],
                grads,
                meta.num_bins,
                bufs,
                overwrite,
                out_hist,
                out_counts,
                backend,
            )
        }
        FeatureColumn::DenseU16 { bins } => build_histogram_dense_u16_contiguous_with_bufs(
            bins.as_slice(),
            row_range,
            grads,
            meta.num_bins,
            bufs,
            overwrite,
            out_hist,
            out_counts,
            backend,
        ),
        _ => {
            if !overwrite {
                return Err(ArborError::InvalidConfig {
                    field: "overwrite",
                    reason: "overwrite=false tile accumulation is only supported for dense columns"
                        .to_string(),
                });
            }
            build_column_histogram_contiguous(
                column, meta, row_range, grads, leaf_total, out_hist, out_counts, backend,
            )
        }
    }
}

/// High-precision [`GradHessF64`] counterpart to [`build_column_histogram_contiguous_with_bufs`].
#[allow(clippy::too_many_arguments)]
pub fn build_column_histogram_contiguous_with_bufs_f64(
    column: &FeatureColumn,
    meta: &FeatureColumnMeta,
    row_range: Range<usize>,
    grads: &[GradHessF64],
    leaf_total: HistBin,
    bufs: HistAccumBufs,
    overwrite: bool,
    out_hist: &mut [HistBin],
    out_counts: &mut [u32],
    backend: KernelBackend,
) -> Result<()> {
    const CTX: &str = "build_column_histogram_contiguous_with_bufs";
    let _ = backend.resolve()?;
    meta.validate()?;
    match column {
        FeatureColumn::DenseU4 {
            num_rows,
            packed_bins,
        } => build_histogram_dense_u4_contiguous_with_bufs_f64(
            packed_bins.as_slice(),
            *num_rows,
            row_range,
            grads,
            meta.num_bins,
            bufs,
            overwrite,
            out_hist,
            out_counts,
            backend,
        ),
        FeatureColumn::DenseU8 { bins } => {
            if row_range.start > row_range.end || row_range.end > bins.len() {
                return Err(ArborError::InvalidData {
                    context: CTX,
                    reason: format!(
                        "row_range {}..{} out of bounds for num_rows={}",
                        row_range.start,
                        row_range.end,
                        bins.len()
                    ),
                });
            }
            build_histogram_dense_u8_contiguous_with_bufs_f64(
                &bins.as_slice()[row_range],
                grads,
                meta.num_bins,
                bufs,
                overwrite,
                out_hist,
                out_counts,
                backend,
            )
        }
        FeatureColumn::DenseU16 { bins } => build_histogram_dense_u16_contiguous_with_bufs_f64(
            bins.as_slice(),
            row_range,
            grads,
            meta.num_bins,
            bufs,
            overwrite,
            out_hist,
            out_counts,
            backend,
        ),
        _ => {
            if !overwrite {
                return Err(ArborError::InvalidConfig {
                    field: "overwrite",
                    reason: "overwrite=false tile accumulation is only supported for dense columns"
                        .to_string(),
                });
            }
            build_column_histogram_contiguous_f64(
                column, meta, row_range, grads, leaf_total, out_hist, out_counts, backend,
            )
        }
    }
}

/// Unified indexed column histogram dispatcher supporting `HistAccumBufs` (`OneBuf`/`TwoBuf`/`FourBuf`)
/// and tile-accumulate mode (`overwrite == false` accumulates onto existing `out_hist`/`out_counts`
/// for dense columns).
#[allow(clippy::too_many_arguments)]
pub fn build_column_histogram_indexed_with_bufs(
    column: &FeatureColumn,
    meta: &FeatureColumnMeta,
    indices: &[u32],
    ordered_grads: &[GradHess],
    indices_known_sorted: Option<bool>,
    leaf_total: HistBin,
    bufs: HistAccumBufs,
    overwrite: bool,
    out_hist: &mut [HistBin],
    out_counts: &mut [u32],
    backend: KernelBackend,
) -> Result<()> {
    let _ = backend.resolve()?;
    meta.validate()?;
    match column {
        FeatureColumn::DenseU4 {
            num_rows,
            packed_bins,
        } => build_histogram_dense_u4_indexed_with_bufs(
            packed_bins.as_slice(),
            *num_rows,
            indices,
            ordered_grads,
            meta.num_bins,
            bufs,
            overwrite,
            out_hist,
            out_counts,
            backend,
        ),
        FeatureColumn::DenseU8 { bins } => build_histogram_dense_u8_indexed_with_bufs(
            bins.as_slice(),
            indices,
            ordered_grads,
            meta.num_bins,
            bufs,
            overwrite,
            out_hist,
            out_counts,
            backend,
        ),
        FeatureColumn::DenseU16 { bins } => build_histogram_dense_u16_indexed_with_bufs(
            bins.as_slice(),
            indices,
            ordered_grads,
            meta.num_bins,
            bufs,
            overwrite,
            out_hist,
            out_counts,
            backend,
        ),
        _ => {
            if !overwrite {
                return Err(ArborError::InvalidConfig {
                    field: "overwrite",
                    reason: "overwrite=false tile accumulation is only supported for dense columns"
                        .to_string(),
                });
            }
            build_column_histogram_indexed(
                column,
                meta,
                indices,
                ordered_grads,
                indices_known_sorted,
                leaf_total,
                out_hist,
                out_counts,
                backend,
            )
        }
    }
}

/// High-precision [`GradHessF64`] counterpart to [`build_column_histogram_indexed_with_bufs`].
#[allow(clippy::too_many_arguments)]
pub fn build_column_histogram_indexed_with_bufs_f64(
    column: &FeatureColumn,
    meta: &FeatureColumnMeta,
    indices: &[u32],
    ordered_grads: &[GradHessF64],
    indices_known_sorted: Option<bool>,
    leaf_total: HistBin,
    bufs: HistAccumBufs,
    overwrite: bool,
    out_hist: &mut [HistBin],
    out_counts: &mut [u32],
    backend: KernelBackend,
) -> Result<()> {
    let _ = backend.resolve()?;
    meta.validate()?;
    match column {
        FeatureColumn::DenseU4 {
            num_rows,
            packed_bins,
        } => build_histogram_dense_u4_indexed_with_bufs_f64(
            packed_bins.as_slice(),
            *num_rows,
            indices,
            ordered_grads,
            meta.num_bins,
            bufs,
            overwrite,
            out_hist,
            out_counts,
            backend,
        ),
        FeatureColumn::DenseU8 { bins } => build_histogram_dense_u8_indexed_with_bufs_f64(
            bins.as_slice(),
            indices,
            ordered_grads,
            meta.num_bins,
            bufs,
            overwrite,
            out_hist,
            out_counts,
            backend,
        ),
        FeatureColumn::DenseU16 { bins } => build_histogram_dense_u16_indexed_with_bufs_f64(
            bins.as_slice(),
            indices,
            ordered_grads,
            meta.num_bins,
            bufs,
            overwrite,
            out_hist,
            out_counts,
            backend,
        ),
        _ => {
            if !overwrite {
                return Err(ArborError::InvalidConfig {
                    field: "overwrite",
                    reason: "overwrite=false tile accumulation is only supported for dense columns"
                        .to_string(),
                });
            }
            build_column_histogram_indexed_f64(
                column,
                meta,
                indices,
                ordered_grads,
                indices_known_sorted,
                leaf_total,
                out_hist,
                out_counts,
                backend,
            )
        }
    }
}

/// Accumulates one contiguous row tile of a `BundledColumn::DenseU8` or `BundledColumn::DenseU16`
/// directly into `group_bins`/`group_counts` in ascending row order (`OneBuf`), without clearing
/// destination slices (`0`-ULP identical to untiled single-pass EFB scatter when tiled across a leaf).
#[allow(clippy::too_many_arguments)]
pub fn accum_bundle_dense_tile_contiguous(
    column: &BundledColumn,
    total_bins: u16,
    row_range: Range<usize>,
    grads: &[GradHess],
    lut: &[u32],
    group_bins: &mut [HistBin],
    group_counts: &mut [u32],
    backend: KernelBackend,
) -> Result<()> {
    const CTX: &str = "accum_bundle_dense_tile_contiguous";
    let resolved = backend.resolve()?;
    let group_len = group_bins.len().min(group_counts.len());
    let total = usize::from(total_bins);
    if lut.len() < total {
        return Err(ArborError::ShapeMismatch {
            context: CTX,
            expected: total,
            actual: lut.len(),
        });
    }
    match column {
        BundledColumn::DenseU8 { bins } => {
            if row_range.start > row_range.end || row_range.end > bins.len() {
                return Err(ArborError::InvalidData {
                    context: CTX,
                    reason: format!(
                        "row_range {}..{} out of bounds for num_rows={}",
                        row_range.start,
                        row_range.end,
                        bins.len()
                    ),
                });
            }
            let slice = &bins.as_slice()[row_range];
            if grads.len() != slice.len() {
                return Err(ArborError::ShapeMismatch {
                    context: CTX,
                    expected: slice.len(),
                    actual: grads.len(),
                });
            }
            if try_build_bundle_hist_dense_u8_contiguous_avx2(
                resolved,
                CTX,
                slice,
                grads,
                total_bins,
                lut,
                true,
                group_bins,
                group_counts,
            )? {
                return Ok(());
            }
            for (pos, (&raw_eb, &gh)) in slice.iter().zip(grads.iter()).enumerate() {
                let eb = usize::from(raw_eb);
                if eb == 0 {
                    continue;
                }
                if eb >= total {
                    return Err(invalid_bin_error(CTX, pos, raw_eb as u16, total_bins));
                }
                let raw_dst = lut[eb];
                if raw_dst == INACTIVE_BUNDLE_BIN_SLOT {
                    continue;
                }
                let dst = raw_dst as usize;
                if dst >= group_len {
                    return Err(ArborError::ShapeMismatch {
                        context: CTX,
                        expected: dst + 1,
                        actual: group_len,
                    });
                }
                gh.accumulate_into(&mut group_bins[dst]);
                group_counts[dst] += 1;
            }
            Ok(())
        }
        BundledColumn::DenseU16 { bins } => {
            if row_range.start > row_range.end || row_range.end > bins.len() {
                return Err(ArborError::InvalidData {
                    context: CTX,
                    reason: format!(
                        "row_range {}..{} out of bounds for num_rows={}",
                        row_range.start,
                        row_range.end,
                        bins.len()
                    ),
                });
            }
            let slice = &bins.as_slice()[row_range];
            if grads.len() != slice.len() {
                return Err(ArborError::ShapeMismatch {
                    context: CTX,
                    expected: slice.len(),
                    actual: grads.len(),
                });
            }
            if try_build_bundle_hist_dense_u16_contiguous_avx2(
                resolved,
                CTX,
                slice,
                grads,
                total_bins,
                lut,
                group_bins,
                group_counts,
            )? {
                return Ok(());
            }
            for (pos, (&raw_eb, &gh)) in slice.iter().zip(grads.iter()).enumerate() {
                let eb = usize::from(raw_eb);
                if eb == 0 {
                    continue;
                }
                if eb >= total {
                    return Err(invalid_bin_error(CTX, pos, raw_eb, total_bins));
                }
                let raw_dst = lut[eb];
                if raw_dst == INACTIVE_BUNDLE_BIN_SLOT {
                    continue;
                }
                let dst = raw_dst as usize;
                if dst >= group_len {
                    return Err(ArborError::ShapeMismatch {
                        context: CTX,
                        expected: dst + 1,
                        actual: group_len,
                    });
                }
                gh.accumulate_into(&mut group_bins[dst]);
                group_counts[dst] += 1;
            }
            Ok(())
        }
        BundledColumn::SparseU8 { .. } | BundledColumn::SparseU16 { .. } => {
            Err(ArborError::InvalidConfig {
                field: "column",
                reason: "accum_bundle_dense_tile_contiguous requires a dense BundledColumn"
                    .to_string(),
            })
        }
    }
}

/// Indexed counterpart to [`accum_bundle_dense_tile_contiguous`].
#[allow(clippy::too_many_arguments)]
pub fn accum_bundle_dense_tile_indexed(
    column: &BundledColumn,
    total_bins: u16,
    indices: &[u32],
    ordered_grads: &[GradHess],
    lut: &[u32],
    group_bins: &mut [HistBin],
    group_counts: &mut [u32],
    backend: KernelBackend,
) -> Result<()> {
    const CTX: &str = "accum_bundle_dense_tile_indexed";
    let resolved = backend.resolve()?;
    let group_len = group_bins.len().min(group_counts.len());
    let total = usize::from(total_bins);
    if lut.len() < total {
        return Err(ArborError::ShapeMismatch {
            context: CTX,
            expected: total,
            actual: lut.len(),
        });
    }
    if indices.len() != ordered_grads.len() {
        return Err(ArborError::ShapeMismatch {
            context: CTX,
            expected: indices.len(),
            actual: ordered_grads.len(),
        });
    }
    match column {
        BundledColumn::DenseU8 { bins } => {
            let bins_slice = bins.as_slice();
            if try_build_bundle_hist_dense_u8_indexed_avx2(
                resolved,
                CTX,
                bins_slice,
                indices,
                ordered_grads,
                total_bins,
                lut,
                true,
                group_bins,
                group_counts,
            )? {
                return Ok(());
            }
            for (pos, (&rid, &gh)) in indices.iter().zip(ordered_grads.iter()).enumerate() {
                let Some(&raw_eb) = bins_slice.get(rid as usize) else {
                    return Err(oob_row_error(CTX, rid, bins_slice.len()));
                };
                let eb = usize::from(raw_eb);
                if eb == 0 {
                    continue;
                }
                if eb >= total {
                    return Err(invalid_bin_error(CTX, pos, raw_eb as u16, total_bins));
                }
                let raw_dst = lut[eb];
                if raw_dst == INACTIVE_BUNDLE_BIN_SLOT {
                    continue;
                }
                let dst = raw_dst as usize;
                if dst >= group_len {
                    return Err(ArborError::ShapeMismatch {
                        context: CTX,
                        expected: dst + 1,
                        actual: group_len,
                    });
                }
                gh.accumulate_into(&mut group_bins[dst]);
                group_counts[dst] += 1;
            }
            Ok(())
        }
        BundledColumn::DenseU16 { bins } => {
            let bins_slice = bins.as_slice();
            if try_build_bundle_hist_dense_u16_indexed_avx2(
                resolved,
                CTX,
                bins_slice,
                indices,
                ordered_grads,
                total_bins,
                lut,
                group_bins,
                group_counts,
            )? {
                return Ok(());
            }
            for (pos, (&rid, &gh)) in indices.iter().zip(ordered_grads.iter()).enumerate() {
                let Some(&raw_eb) = bins_slice.get(rid as usize) else {
                    return Err(oob_row_error(CTX, rid, bins_slice.len()));
                };
                let eb = usize::from(raw_eb);
                if eb == 0 {
                    continue;
                }
                if eb >= total {
                    return Err(invalid_bin_error(CTX, pos, raw_eb, total_bins));
                }
                let raw_dst = lut[eb];
                if raw_dst == INACTIVE_BUNDLE_BIN_SLOT {
                    continue;
                }
                let dst = raw_dst as usize;
                if dst >= group_len {
                    return Err(ArborError::ShapeMismatch {
                        context: CTX,
                        expected: dst + 1,
                        actual: group_len,
                    });
                }
                gh.accumulate_into(&mut group_bins[dst]);
                group_counts[dst] += 1;
            }
            Ok(())
        }
        BundledColumn::SparseU8 { .. } | BundledColumn::SparseU16 { .. } => {
            Err(ArborError::InvalidConfig {
                field: "column",
                reason: "accum_bundle_dense_tile_indexed requires a dense BundledColumn"
                    .to_string(),
            })
        }
    }
}

/// High-precision [`GradHessF64`] counterpart to [`accum_bundle_dense_tile_contiguous`].
#[allow(clippy::too_many_arguments)]
pub fn accum_bundle_dense_tile_contiguous_f64(
    column: &BundledColumn,
    total_bins: u16,
    row_range: Range<usize>,
    grads: &[GradHessF64],
    lut: &[u32],
    group_bins: &mut [HistBin],
    group_counts: &mut [u32],
) -> Result<()> {
    const CTX: &str = "accum_bundle_dense_tile_contiguous_f64";
    let group_len = group_bins.len().min(group_counts.len());
    let total = usize::from(total_bins);
    if lut.len() < total {
        return Err(ArborError::ShapeMismatch {
            context: CTX,
            expected: total,
            actual: lut.len(),
        });
    }
    match column {
        BundledColumn::DenseU8 { bins } => {
            if row_range.start > row_range.end || row_range.end > bins.len() {
                return Err(ArborError::InvalidData {
                    context: CTX,
                    reason: format!(
                        "row_range {}..{} out of bounds for num_rows={}",
                        row_range.start,
                        row_range.end,
                        bins.len()
                    ),
                });
            }
            let slice = &bins.as_slice()[row_range];
            if grads.len() != slice.len() {
                return Err(ArborError::ShapeMismatch {
                    context: CTX,
                    expected: slice.len(),
                    actual: grads.len(),
                });
            }
            for (pos, (&raw_eb, &gh)) in slice.iter().zip(grads.iter()).enumerate() {
                let eb = usize::from(raw_eb);
                if eb == 0 {
                    continue;
                }
                if eb >= total {
                    return Err(invalid_bin_error(CTX, pos, raw_eb as u16, total_bins));
                }
                let raw_dst = lut[eb];
                if raw_dst == INACTIVE_BUNDLE_BIN_SLOT {
                    continue;
                }
                let dst = raw_dst as usize;
                if dst >= group_len {
                    return Err(ArborError::ShapeMismatch {
                        context: CTX,
                        expected: dst + 1,
                        actual: group_len,
                    });
                }
                gh.accumulate_into(&mut group_bins[dst]);
                group_counts[dst] += 1;
            }
            Ok(())
        }
        BundledColumn::DenseU16 { bins } => {
            if row_range.start > row_range.end || row_range.end > bins.len() {
                return Err(ArborError::InvalidData {
                    context: CTX,
                    reason: format!(
                        "row_range {}..{} out of bounds for num_rows={}",
                        row_range.start,
                        row_range.end,
                        bins.len()
                    ),
                });
            }
            let slice = &bins.as_slice()[row_range];
            if grads.len() != slice.len() {
                return Err(ArborError::ShapeMismatch {
                    context: CTX,
                    expected: slice.len(),
                    actual: grads.len(),
                });
            }
            for (pos, (&raw_eb, &gh)) in slice.iter().zip(grads.iter()).enumerate() {
                let eb = usize::from(raw_eb);
                if eb == 0 {
                    continue;
                }
                if eb >= total {
                    return Err(invalid_bin_error(CTX, pos, raw_eb, total_bins));
                }
                let raw_dst = lut[eb];
                if raw_dst == INACTIVE_BUNDLE_BIN_SLOT {
                    continue;
                }
                let dst = raw_dst as usize;
                if dst >= group_len {
                    return Err(ArborError::ShapeMismatch {
                        context: CTX,
                        expected: dst + 1,
                        actual: group_len,
                    });
                }
                gh.accumulate_into(&mut group_bins[dst]);
                group_counts[dst] += 1;
            }
            Ok(())
        }
        BundledColumn::SparseU8 { .. } | BundledColumn::SparseU16 { .. } => {
            Err(ArborError::InvalidConfig {
                field: "column",
                reason: "accum_bundle_dense_tile_contiguous_f64 requires a dense BundledColumn"
                    .to_string(),
            })
        }
    }
}

/// High-precision [`GradHessF64`] counterpart to [`accum_bundle_dense_tile_indexed`].
#[allow(clippy::too_many_arguments)]
pub fn accum_bundle_dense_tile_indexed_f64(
    column: &BundledColumn,
    total_bins: u16,
    indices: &[u32],
    ordered_grads: &[GradHessF64],
    lut: &[u32],
    group_bins: &mut [HistBin],
    group_counts: &mut [u32],
) -> Result<()> {
    const CTX: &str = "accum_bundle_dense_tile_indexed_f64";
    let group_len = group_bins.len().min(group_counts.len());
    let total = usize::from(total_bins);
    if lut.len() < total {
        return Err(ArborError::ShapeMismatch {
            context: CTX,
            expected: total,
            actual: lut.len(),
        });
    }
    if indices.len() != ordered_grads.len() {
        return Err(ArborError::ShapeMismatch {
            context: CTX,
            expected: indices.len(),
            actual: ordered_grads.len(),
        });
    }
    match column {
        BundledColumn::DenseU8 { bins } => {
            let bins_slice = bins.as_slice();
            for (pos, (&rid, &gh)) in indices.iter().zip(ordered_grads.iter()).enumerate() {
                let Some(&raw_eb) = bins_slice.get(rid as usize) else {
                    return Err(oob_row_error(CTX, rid, bins_slice.len()));
                };
                let eb = usize::from(raw_eb);
                if eb == 0 {
                    continue;
                }
                if eb >= total {
                    return Err(invalid_bin_error(CTX, pos, raw_eb as u16, total_bins));
                }
                let raw_dst = lut[eb];
                if raw_dst == INACTIVE_BUNDLE_BIN_SLOT {
                    continue;
                }
                let dst = raw_dst as usize;
                if dst >= group_len {
                    return Err(ArborError::ShapeMismatch {
                        context: CTX,
                        expected: dst + 1,
                        actual: group_len,
                    });
                }
                gh.accumulate_into(&mut group_bins[dst]);
                group_counts[dst] += 1;
            }
            Ok(())
        }
        BundledColumn::DenseU16 { bins } => {
            let bins_slice = bins.as_slice();
            for (pos, (&rid, &gh)) in indices.iter().zip(ordered_grads.iter()).enumerate() {
                let Some(&raw_eb) = bins_slice.get(rid as usize) else {
                    return Err(oob_row_error(CTX, rid, bins_slice.len()));
                };
                let eb = usize::from(raw_eb);
                if eb == 0 {
                    continue;
                }
                if eb >= total {
                    return Err(invalid_bin_error(CTX, pos, raw_eb, total_bins));
                }
                let raw_dst = lut[eb];
                if raw_dst == INACTIVE_BUNDLE_BIN_SLOT {
                    continue;
                }
                let dst = raw_dst as usize;
                if dst >= group_len {
                    return Err(ArborError::ShapeMismatch {
                        context: CTX,
                        expected: dst + 1,
                        actual: group_len,
                    });
                }
                gh.accumulate_into(&mut group_bins[dst]);
                group_counts[dst] += 1;
            }
            Ok(())
        }
        BundledColumn::SparseU8 { .. } | BundledColumn::SparseU16 { .. } => {
            Err(ArborError::InvalidConfig {
                field: "column",
                reason: "accum_bundle_dense_tile_indexed_f64 requires a dense BundledColumn"
                    .to_string(),
            })
        }
    }
}

/// Reconstructs `out_hist[most_freq_bin]` and `out_counts[most_freq_bin]` from the already
/// populated non-`most_freq_bin` entries of `out_hist[..num_bins]` and `block_total`,
/// invoking `fallback_sum_mfb_rows()` iff the 3-trigger M3 cancellation guard fires.
///
/// Shared by `ColWise` (`build_column_histogram_det_block_*`), EFB `FeatureBundle`, and
/// `RowMajorMultiValBin` so all three paths share the exact same IEEE-754 summation order
/// (strict ascending `b in 0..num_bins, b != most_freq_bin`) to `0` ULPs.
#[allow(clippy::too_many_arguments)]
pub fn reconstruct_most_freq_bin_from_hist<F>(
    context: &'static str,
    out_hist: &mut [HistBin],
    out_counts: &mut [u32],
    num_bins: u16,
    most_freq_bin: u16,
    block_count: u32,
    block_total: HistBin,
    fallback_sum_mfb_rows: F,
) -> Result<()>
where
    F: FnOnce() -> Result<HistBin>,
{
    let nb = usize::from(num_bins);
    if nb == 0 {
        return Err(ArborError::InvalidData {
            context,
            reason: "num_bins must be >= 1, got 0".to_string(),
        });
    }
    let mfb = usize::from(most_freq_bin);
    if mfb >= nb {
        return Err(ArborError::InvalidData {
            context,
            reason: format!("most_freq_bin {most_freq_bin} out of bounds for num_bins={num_bins}"),
        });
    }
    if out_hist.len() < nb {
        return Err(ArborError::ShapeMismatch {
            context,
            expected: nb,
            actual: out_hist.len(),
        });
    }
    if out_counts.len() < nb {
        return Err(ArborError::ShapeMismatch {
            context,
            expected: nb,
            actual: out_counts.len(),
        });
    }

    let mut non_mfb_sum = HistBin::zero();
    let mut non_mfb_count = 0u32;
    for b in 0..nb {
        if b == mfb {
            continue;
        }
        let c = out_counts[b];
        non_mfb_count = non_mfb_count
            .checked_add(c)
            .ok_or_else(|| count_overflow_error(context, b, non_mfb_count, c))?;
        if c > 0 {
            non_mfb_sum.add_assign(out_hist[b]);
        }
    }

    let Some(mfb_count) = block_count.checked_sub(non_mfb_count) else {
        return Err(ArborError::InvalidData {
            context,
            reason: format!(
                "non-default bin count ({non_mfb_count}) exceeds block_count ({block_count})"
            ),
        });
    };
    out_counts[mfb] = mfb_count;
    if mfb_count == 0 {
        out_hist[mfb] = HistBin::zero();
    } else if non_mfb_count == 0
        && block_total.sum_grad.is_finite()
        && block_total.sum_hess.is_finite()
        && block_total.sum_hess >= 0.0
    {
        out_hist[mfb] = block_total;
    } else {
        let diff = HistBin::subtract(block_total, non_mfb_sum);
        if !check_bin_cancellation(block_total, non_mfb_sum, diff) {
            out_hist[mfb] = diff;
        } else {
            out_hist[mfb] = fallback_sum_mfb_rows()?;
        }
    }
    Ok(())
}

#[allow(clippy::too_many_arguments)]
fn sparse_det_block_contiguous_impl<B: SparseBinVal, G: GradSample>(
    num_rows: usize,
    row_indices: &[u32],
    sparse_bins: &[B],
    most_freq_bin: u16,
    num_bins: u16,
    row_range: Range<usize>,
    grads: &[G],
    block_total: HistBin,
    out_hist: &mut [HistBin],
    out_counts: &mut [u32],
) -> Result<()> {
    const CTX: &str = "build_column_histogram_det_block_contiguous";
    let nb = usize::from(num_bins);
    let mfb = usize::from(most_freq_bin);
    validate_sparse_header(CTX, num_rows, row_indices, sparse_bins.len())?;
    if row_range.start > row_range.end || row_range.end > num_rows {
        return Err(ArborError::InvalidData {
            context: CTX,
            reason: format!(
                "row_range {}..{} out of bounds for num_rows={num_rows}",
                row_range.start, row_range.end
            ),
        });
    }
    if grads.len() != row_range.len() {
        return Err(ArborError::ShapeMismatch {
            context: CTX,
            expected: row_range.len(),
            actual: grads.len(),
        });
    }
    let Ok(block_count) = u32::try_from(row_range.len()) else {
        return Err(ArborError::InvalidData {
            context: CTX,
            reason: format!("row_range length {} exceeds u32::MAX", row_range.len()),
        });
    };
    if out_hist.len() < nb {
        return Err(ArborError::ShapeMismatch {
            context: CTX,
            expected: nb,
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

    out_hist[..nb].fill(HistBin::zero());
    out_counts[..nb].fill(0);
    if block_count == 0 {
        return Ok(());
    }

    let lo = row_indices.partition_point(|&r| (r as usize) < row_range.start);
    let hi = lo + row_indices[lo..].partition_point(|&r| (r as usize) < row_range.end);

    if lo == hi
        && block_total.sum_grad.is_finite()
        && block_total.sum_hess.is_finite()
        && block_total.sum_hess >= 0.0
    {
        out_hist[mfb] = block_total;
        out_counts[mfb] = block_count;
        return Ok(());
    }

    if lo < hi {
        if lo > 0 && row_indices[lo] <= row_indices[lo - 1] {
            return Err(ArborError::InvalidData {
                context: CTX,
                reason: format!(
                    "sparse row_indices are not strictly ascending at entry {lo}: {} followed by {}",
                    row_indices[lo - 1],
                    row_indices[lo]
                ),
            });
        }
        for p in lo..hi {
            let sp_row = row_indices[p];
            if p > lo && sp_row <= row_indices[p - 1] {
                return Err(ArborError::InvalidData {
                    context: CTX,
                    reason: format!(
                        "sparse row_indices are not strictly ascending at entry {p}: {} followed by {sp_row}",
                        row_indices[p - 1]
                    ),
                });
            }
            let rid = sp_row as usize;
            if rid < row_range.start || rid >= row_range.end {
                return Err(ArborError::InvalidData {
                    context: CTX,
                    reason: format!(
                        "sparse row index {rid} at entry {p} outside row_range {}..{}",
                        row_range.start, row_range.end
                    ),
                });
            }
            let b = sparse_bins[p].as_usize();
            if b >= nb {
                return Err(ArborError::InvalidData {
                    context: CTX,
                    reason: format!(
                        "sparse bin {b} at entry {p} out of bounds for num_bins={num_bins}"
                    ),
                });
            }
            if b == mfb {
                return Err(ArborError::InvalidData {
                    context: CTX,
                    reason: format!(
                        "sparse entry {p} (row {rid}) explicitly stores omitted most_freq_bin={most_freq_bin}"
                    ),
                });
            }
            let gh = grads[rid - row_range.start];
            gh.accumulate_into(&mut out_hist[b]);
            out_counts[b] += 1;
        }
    }

    reconstruct_most_freq_bin_from_hist(
        CTX,
        out_hist,
        out_counts,
        num_bins,
        most_freq_bin,
        block_count,
        block_total,
        || {
            let mut mfb_hist = HistBin::zero();
            let mut sp = lo;
            for (offset, &gh) in grads.iter().enumerate() {
                let r = (row_range.start + offset) as u32;
                while sp < hi && row_indices[sp] < r {
                    sp += 1;
                }
                if sp < hi && row_indices[sp] == r {
                    sp += 1;
                } else {
                    gh.accumulate_into(&mut mfb_hist);
                }
            }
            Ok(mfb_hist)
        },
    )
}

#[allow(clippy::too_many_arguments)]
fn sparse_det_block_indexed_impl<B: SparseBinVal, G: GradSample>(
    num_rows: usize,
    row_indices: &[u32],
    sparse_bins: &[B],
    most_freq_bin: u16,
    num_bins: u16,
    indices: &[u32],
    ordered_grads: &[G],
    indices_known_sorted: Option<bool>,
    block_total: HistBin,
    out_hist: &mut [HistBin],
    out_counts: &mut [u32],
) -> Result<()> {
    const CTX: &str = "build_column_histogram_det_block_indexed";
    let nb = usize::from(num_bins);
    let mfb = usize::from(most_freq_bin);
    validate_sparse_header(CTX, num_rows, row_indices, sparse_bins.len())?;
    if indices.len() != ordered_grads.len() {
        return Err(ArborError::ShapeMismatch {
            context: CTX,
            expected: indices.len(),
            actual: ordered_grads.len(),
        });
    }
    let Ok(block_count) = u32::try_from(indices.len()) else {
        return Err(ArborError::InvalidData {
            context: CTX,
            reason: format!("index count {} exceeds u32::MAX", indices.len()),
        });
    };
    if out_hist.len() < nb {
        return Err(ArborError::ShapeMismatch {
            context: CTX,
            expected: nb,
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

    out_hist[..nb].fill(HistBin::zero());
    out_counts[..nb].fill(0);
    if block_count == 0 {
        return Ok(());
    }

    let is_sorted = match indices_known_sorted {
        Some(true) => {
            validate_sorted_index_endpoints(CTX, indices, num_rows)?;
            true
        }
        Some(false) => false,
        None => {
            let mut sorted = true;
            let mut prev = 0u32;
            for (pos, &rid) in indices.iter().enumerate() {
                if (rid as usize) >= num_rows {
                    return Err(oob_row_error(CTX, rid, num_rows));
                }
                if pos > 0 && rid < prev {
                    sorted = false;
                }
                prev = rid;
            }
            sorted
        }
    };

    if !is_sorted {
        for (&rid, &gh) in indices.iter().zip(ordered_grads.iter()) {
            if (rid as usize) >= num_rows {
                return Err(oob_row_error(CTX, rid, num_rows));
            }
            if let Ok(p) = row_indices.binary_search(&rid) {
                let b = sparse_bins[p].as_usize();
                if b >= nb {
                    return Err(ArborError::InvalidData {
                        context: CTX,
                        reason: format!(
                            "sparse bin {b} at entry {p} out of bounds for num_bins={num_bins}"
                        ),
                    });
                }
                if b == mfb {
                    return Err(ArborError::InvalidData {
                        context: CTX,
                        reason: format!(
                            "sparse entry {p} (row {rid}) explicitly stores omitted most_freq_bin={most_freq_bin}"
                        ),
                    });
                }
                gh.accumulate_into(&mut out_hist[b]);
                out_counts[b] += 1;
            }
        }
        return reconstruct_most_freq_bin_from_hist(
            CTX,
            out_hist,
            out_counts,
            num_bins,
            most_freq_bin,
            block_count,
            block_total,
            || {
                let mut mfb_hist = HistBin::zero();
                for (&rid, &gh) in indices.iter().zip(ordered_grads.iter()) {
                    if row_indices.binary_search(&rid).is_err() {
                        gh.accumulate_into(&mut mfb_hist);
                    }
                }
                Ok(mfb_hist)
            },
        );
    }

    let first_rid = indices[0];
    let last_rid = indices[indices.len() - 1];
    let lo = row_indices.partition_point(|&r| r < first_rid);
    let hi = lo + row_indices[lo..].partition_point(|&r| r <= last_rid);

    if lo == hi
        && block_total.sum_grad.is_finite()
        && block_total.sum_hess.is_finite()
        && block_total.sum_hess >= 0.0
    {
        out_hist[mfb] = block_total;
        out_counts[mfb] = block_count;
        return Ok(());
    }

    if lo < hi {
        if lo > 0 && row_indices[lo] <= row_indices[lo - 1] {
            return Err(ArborError::InvalidData {
                context: CTX,
                reason: format!(
                    "sparse row_indices are not strictly ascending at entry {lo}: {} followed by {}",
                    row_indices[lo - 1],
                    row_indices[lo]
                ),
            });
        }
        if (hi - lo).saturating_mul(16) < indices.len() {
            let mut cursor = 0usize;
            for p in lo..hi {
                let sp_row = row_indices[p];
                if p > lo && sp_row <= row_indices[p - 1] {
                    return Err(ArborError::InvalidData {
                        context: CTX,
                        reason: format!(
                            "sparse row_indices are not strictly ascending at entry {p}: {} followed by {sp_row}",
                            row_indices[p - 1]
                        ),
                    });
                }
                if (sp_row as usize) >= num_rows {
                    return Err(ArborError::InvalidData {
                        context: CTX,
                        reason: format!(
                            "sparse row index {sp_row} at entry {p} out of bounds for num_rows={num_rows}"
                        ),
                    });
                }
                let pos = cursor + indices[cursor..].partition_point(|&r| r < sp_row);
                cursor = pos;
                if cursor < indices.len() && indices[cursor] == sp_row {
                    let b = sparse_bins[p].as_usize();
                    if b >= nb {
                        return Err(ArborError::InvalidData {
                            context: CTX,
                            reason: format!(
                                "sparse bin {b} at entry {p} out of bounds for num_bins={num_bins}"
                            ),
                        });
                    }
                    if b == mfb {
                        return Err(ArborError::InvalidData {
                            context: CTX,
                            reason: format!(
                                "sparse entry {p} (row {sp_row}) explicitly stores omitted most_freq_bin={most_freq_bin}"
                            ),
                        });
                    }
                    while cursor < indices.len() && indices[cursor] == sp_row {
                        let gh = ordered_grads[cursor];
                        gh.accumulate_into(&mut out_hist[b]);
                        out_counts[b] += 1;
                        cursor += 1;
                    }
                }
            }
        } else {
            let mut i = 0usize;
            let mut p = lo;
            while i < indices.len() && p < hi {
                let rid = indices[i];
                if i > 0 && rid < indices[i - 1] {
                    return Err(ArborError::InvalidData {
                        context: CTX,
                        reason: format!(
                            "indices_known_sorted=Some(true) violated at position {i}: {} followed by {rid}",
                            indices[i - 1]
                        ),
                    });
                }
                if (rid as usize) >= num_rows {
                    return Err(oob_row_error(CTX, rid, num_rows));
                }
                let sp_row = row_indices[p];
                if p > lo && sp_row <= row_indices[p - 1] {
                    return Err(ArborError::InvalidData {
                        context: CTX,
                        reason: format!(
                            "sparse row_indices are not strictly ascending at entry {p}: {} followed by {sp_row}",
                            row_indices[p - 1]
                        ),
                    });
                }
                if (sp_row as usize) >= num_rows {
                    return Err(ArborError::InvalidData {
                        context: CTX,
                        reason: format!(
                            "sparse row index {sp_row} at entry {p} out of bounds for num_rows={num_rows}"
                        ),
                    });
                }
                if rid < sp_row {
                    i += 1;
                } else if rid > sp_row {
                    p += 1;
                } else {
                    let b = sparse_bins[p].as_usize();
                    if b >= nb {
                        return Err(ArborError::InvalidData {
                            context: CTX,
                            reason: format!(
                                "sparse bin {b} at entry {p} out of bounds for num_bins={num_bins}"
                            ),
                        });
                    }
                    if b == mfb {
                        return Err(ArborError::InvalidData {
                            context: CTX,
                            reason: format!(
                                "sparse entry {p} (row {sp_row}) explicitly stores omitted most_freq_bin={most_freq_bin}"
                            ),
                        });
                    }
                    let gh = ordered_grads[i];
                    gh.accumulate_into(&mut out_hist[b]);
                    out_counts[b] += 1;
                    i += 1;
                    if i == indices.len() || indices[i] != sp_row {
                        p += 1;
                    }
                }
            }
            while p < hi {
                let sp_row = row_indices[p];
                if p > lo && sp_row <= row_indices[p - 1] {
                    return Err(ArborError::InvalidData {
                        context: CTX,
                        reason: format!(
                            "sparse row_indices are not strictly ascending at entry {p}: {} followed by {sp_row}",
                            row_indices[p - 1]
                        ),
                    });
                }
                p += 1;
            }
        }
    }

    reconstruct_most_freq_bin_from_hist(
        CTX,
        out_hist,
        out_counts,
        num_bins,
        most_freq_bin,
        block_count,
        block_total,
        || {
            let mut mfb_hist = HistBin::zero();
            let mut sp = lo;
            for (&rid, &gh) in indices.iter().zip(ordered_grads.iter()) {
                while sp < hi && row_indices[sp] < rid {
                    sp += 1;
                }
                if sp >= hi || row_indices[sp] != rid {
                    gh.accumulate_into(&mut mfb_hist);
                }
            }
            Ok(mfb_hist)
        },
    )
}

/// Deterministic 1-buffer ascending-position-order contiguous block histogram builder.
///
/// Guarantees identical IEEE-754 summation trees across `ColWise`, lossless EFB `FeatureBundle`,
/// and `RowMajorMultiValBin` under `deterministic = true` (`0`-ULP bit identity).
#[allow(clippy::too_many_arguments)]
pub fn build_column_histogram_det_block_contiguous(
    column: &FeatureColumn,
    meta: &FeatureColumnMeta,
    row_range: Range<usize>,
    grads: &[GradHess],
    block_total: HistBin,
    out_hist: &mut [HistBin],
    out_counts: &mut [u32],
) -> Result<()> {
    build_column_histogram_det_block_contiguous_generic(
        column,
        meta,
        row_range,
        grads,
        block_total,
        out_hist,
        out_counts,
    )
}

/// High-precision [`GradHessF64`] counterpart to [`build_column_histogram_det_block_contiguous`].
#[allow(clippy::too_many_arguments)]
pub fn build_column_histogram_det_block_contiguous_f64(
    column: &FeatureColumn,
    meta: &FeatureColumnMeta,
    row_range: Range<usize>,
    grads: &[GradHessF64],
    block_total: HistBin,
    out_hist: &mut [HistBin],
    out_counts: &mut [u32],
) -> Result<()> {
    build_column_histogram_det_block_contiguous_generic(
        column,
        meta,
        row_range,
        grads,
        block_total,
        out_hist,
        out_counts,
    )
}

#[allow(clippy::too_many_arguments)]
fn build_column_histogram_det_block_contiguous_generic<G: GradSample>(
    column: &FeatureColumn,
    meta: &FeatureColumnMeta,
    row_range: Range<usize>,
    grads: &[G],
    block_total: HistBin,
    out_hist: &mut [HistBin],
    out_counts: &mut [u32],
) -> Result<()> {
    const CTX: &str = "build_column_histogram_det_block_contiguous";
    meta.validate()?;
    let nb = usize::from(meta.num_bins);

    match column {
        FeatureColumn::Trivial { num_rows } => {
            if !meta.is_trivial {
                return Err(ArborError::InvalidData {
                    context: CTX,
                    reason: "Trivial column paired with non-trivial FeatureColumnMeta".to_string(),
                });
            }
            if row_range.start > row_range.end || row_range.end > *num_rows {
                return Err(ArborError::InvalidData {
                    context: CTX,
                    reason: format!(
                        "row_range {}..{} out of bounds for num_rows={num_rows}",
                        row_range.start, row_range.end
                    ),
                });
            }
            if grads.len() != row_range.len() {
                return Err(ArborError::ShapeMismatch {
                    context: CTX,
                    expected: row_range.len(),
                    actual: grads.len(),
                });
            }
            let Ok(block_count) = u32::try_from(row_range.len()) else {
                return Err(ArborError::InvalidData {
                    context: CTX,
                    reason: format!("row_range length {} exceeds u32::MAX", row_range.len()),
                });
            };
            if out_hist.is_empty() && out_counts.is_empty() {
                return Ok(());
            }
            if out_hist.is_empty() || out_counts.is_empty() {
                return Err(ArborError::ShapeMismatch {
                    context: CTX,
                    expected: out_hist.len().max(1),
                    actual: out_counts.len(),
                });
            }
            out_hist[0] = block_total;
            out_counts[0] = block_count;
            Ok(())
        }
        FeatureColumn::DenseU4 {
            num_rows,
            packed_bins,
        } => {
            if meta.num_bins > 16 {
                return Err(ArborError::InvalidData {
                    context: CTX,
                    reason: format!(
                        "num_bins for DenseU4 must be in 1..=16, got {}",
                        meta.num_bins
                    ),
                });
            }
            if *num_rows == 0 || u32::try_from(*num_rows).is_err() {
                return Err(ArborError::InvalidData {
                    context: CTX,
                    reason: format!("num_rows must be in 1..={}, got {num_rows}", u32::MAX),
                });
            }
            let expected_bytes = num_rows.div_ceil(2);
            if packed_bins.len() != expected_bytes {
                return Err(ArborError::ShapeMismatch {
                    context: CTX,
                    expected: expected_bytes,
                    actual: packed_bins.len(),
                });
            }
            if (*num_rows & 1) == 1 && (packed_bins[expected_bytes - 1] >> 4) != 0 {
                return Err(ArborError::InvalidData {
                    context: CTX,
                    reason: format!(
                        "DenseU4 odd-tail unused high nibble must be 0, got byte 0x{:02x}",
                        packed_bins[expected_bytes - 1]
                    ),
                });
            }
            if row_range.start > row_range.end || row_range.end > *num_rows {
                return Err(ArborError::InvalidData {
                    context: CTX,
                    reason: format!(
                        "row_range {}..{} out of bounds for num_rows={num_rows}",
                        row_range.start, row_range.end
                    ),
                });
            }
            if grads.len() != row_range.len() {
                return Err(ArborError::ShapeMismatch {
                    context: CTX,
                    expected: row_range.len(),
                    actual: grads.len(),
                });
            }
            if out_hist.len() < nb {
                return Err(ArborError::ShapeMismatch {
                    context: CTX,
                    expected: nb,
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
            out_hist[..nb].fill(HistBin::zero());
            out_counts[..nb].fill(0);
            let packed = packed_bins.as_slice();
            let start = row_range.start;
            let n = row_range.len();
            let full_u4 = meta.num_bins == 16;
            let nb_u8 = if full_u4 { 16u8 } else { meta.num_bins as u8 };
            let mut pos = 0usize;
            if n > 0 && (start & 1) == 1 {
                let b = packed[start >> 1] >> 4;
                if !full_u4 && b >= nb_u8 {
                    return Err(invalid_bin_error(CTX, 0, u16::from(b), meta.num_bins));
                }
                let idx = usize::from(b);
                grads[0].accumulate_into(&mut out_hist[idx]);
                out_counts[idx] += 1;
                pos = 1;
            }
            let rem = n - pos;
            let n_quads = rem / 4;
            let byte_start = (start + pos) >> 1;
            let (byte_pairs, _) = packed[byte_start..byte_start + n_quads * 2].as_chunks::<2>();
            let (gh_quads, gh_tail) = grads[pos..].as_chunks::<4>();
            for (q_idx, (&[byte0, byte1], gh4)) in
                byte_pairs.iter().zip(gh_quads.iter()).enumerate()
            {
                let b0 = byte0 & 0x0F;
                let b1 = byte0 >> 4;
                let b2 = byte1 & 0x0F;
                let b3 = byte1 >> 4;
                if !full_u4 && b0.max(b1).max(b2).max(b3) >= nb_u8 {
                    return Err(first_invalid_bin_u4_range(
                        CTX,
                        packed,
                        start,
                        pos + q_idx * 4,
                        4,
                        meta.num_bins,
                    ));
                }
                let i0 = usize::from(b0);
                let i1 = usize::from(b1);
                let i2 = usize::from(b2);
                let i3 = usize::from(b3);
                gh4[0].accumulate_into(&mut out_hist[i0]);
                out_counts[i0] += 1;
                gh4[1].accumulate_into(&mut out_hist[i1]);
                out_counts[i1] += 1;
                gh4[2].accumulate_into(&mut out_hist[i2]);
                out_counts[i2] += 1;
                gh4[3].accumulate_into(&mut out_hist[i3]);
                out_counts[i3] += 1;
            }
            let tail_base = pos + n_quads * 4;
            for (k, &gh) in gh_tail.iter().enumerate() {
                let b = unpack_u4_nibble(packed, start + tail_base + k);
                if !full_u4 && b >= nb_u8 {
                    return Err(invalid_bin_error(
                        CTX,
                        tail_base + k,
                        u16::from(b),
                        meta.num_bins,
                    ));
                }
                let idx = usize::from(b);
                gh.accumulate_into(&mut out_hist[idx]);
                out_counts[idx] += 1;
            }
            Ok(())
        }
        FeatureColumn::DenseU8 { bins } => {
            if meta.num_bins > 256 {
                return Err(ArborError::InvalidData {
                    context: CTX,
                    reason: format!(
                        "num_bins for DenseU8 must be in 1..=256, got {}",
                        meta.num_bins
                    ),
                });
            }
            if row_range.start > row_range.end || row_range.end > bins.len() {
                return Err(ArborError::InvalidData {
                    context: CTX,
                    reason: format!(
                        "row_range {}..{} out of bounds for num_rows={}",
                        row_range.start,
                        row_range.end,
                        bins.len()
                    ),
                });
            }
            if grads.len() != row_range.len() {
                return Err(ArborError::ShapeMismatch {
                    context: CTX,
                    expected: row_range.len(),
                    actual: grads.len(),
                });
            }
            if out_hist.len() < nb {
                return Err(ArborError::ShapeMismatch {
                    context: CTX,
                    expected: nb,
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
            out_hist[..nb].fill(HistBin::zero());
            out_counts[..nb].fill(0);
            let full_u8 = meta.num_bins == 256;
            let nb_u8 = if full_u8 { 0u8 } else { meta.num_bins as u8 };
            let (bin_chunks, bin_tail) = bins.as_slice()[row_range].as_chunks::<4>();
            let (gh_chunks, gh_tail) = grads.as_chunks::<4>();
            for (chunk_idx, (&b4, gh4)) in bin_chunks.iter().zip(gh_chunks.iter()).enumerate() {
                if !full_u8 && b4[0].max(b4[1]).max(b4[2]).max(b4[3]) >= nb_u8 {
                    return Err(first_invalid_bin_u8_4(
                        CTX,
                        b4,
                        chunk_idx * 4,
                        meta.num_bins,
                    ));
                }
                let i0 = usize::from(b4[0]);
                let i1 = usize::from(b4[1]);
                let i2 = usize::from(b4[2]);
                let i3 = usize::from(b4[3]);
                gh4[0].accumulate_into(&mut out_hist[i0]);
                out_counts[i0] += 1;
                gh4[1].accumulate_into(&mut out_hist[i1]);
                out_counts[i1] += 1;
                gh4[2].accumulate_into(&mut out_hist[i2]);
                out_counts[i2] += 1;
                gh4[3].accumulate_into(&mut out_hist[i3]);
                out_counts[i3] += 1;
            }
            let tail_base = bin_chunks.len() * 4;
            for (k, (&b, &gh)) in bin_tail.iter().zip(gh_tail.iter()).enumerate() {
                if !full_u8 && b >= nb_u8 {
                    return Err(invalid_bin_error(
                        CTX,
                        tail_base + k,
                        u16::from(b),
                        meta.num_bins,
                    ));
                }
                let idx = usize::from(b);
                gh.accumulate_into(&mut out_hist[idx]);
                out_counts[idx] += 1;
            }
            Ok(())
        }
        FeatureColumn::DenseU16 { bins } => {
            if row_range.start > row_range.end || row_range.end > bins.len() {
                return Err(ArborError::InvalidData {
                    context: CTX,
                    reason: format!(
                        "row_range {}..{} out of bounds for num_rows={}",
                        row_range.start,
                        row_range.end,
                        bins.len()
                    ),
                });
            }
            if grads.len() != row_range.len() {
                return Err(ArborError::ShapeMismatch {
                    context: CTX,
                    expected: row_range.len(),
                    actual: grads.len(),
                });
            }
            if out_hist.len() < nb {
                return Err(ArborError::ShapeMismatch {
                    context: CTX,
                    expected: nb,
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
            out_hist[..nb].fill(HistBin::zero());
            out_counts[..nb].fill(0);
            let (bin_chunks, bin_tail) = bins.as_slice()[row_range].as_chunks::<4>();
            let (gh_chunks, gh_tail) = grads.as_chunks::<4>();
            for (chunk_idx, (&b4, gh4)) in bin_chunks.iter().zip(gh_chunks.iter()).enumerate() {
                if b4[0].max(b4[1]).max(b4[2]).max(b4[3]) >= meta.num_bins {
                    return Err(first_invalid_bin_u16_4(
                        CTX,
                        b4,
                        chunk_idx * 4,
                        meta.num_bins,
                    ));
                }
                let i0 = usize::from(b4[0]);
                let i1 = usize::from(b4[1]);
                let i2 = usize::from(b4[2]);
                let i3 = usize::from(b4[3]);
                gh4[0].accumulate_into(&mut out_hist[i0]);
                out_counts[i0] += 1;
                gh4[1].accumulate_into(&mut out_hist[i1]);
                out_counts[i1] += 1;
                gh4[2].accumulate_into(&mut out_hist[i2]);
                out_counts[i2] += 1;
                gh4[3].accumulate_into(&mut out_hist[i3]);
                out_counts[i3] += 1;
            }
            let tail_base = bin_chunks.len() * 4;
            for (k, (&b, &gh)) in bin_tail.iter().zip(gh_tail.iter()).enumerate() {
                if b >= meta.num_bins {
                    return Err(invalid_bin_error(CTX, tail_base + k, b, meta.num_bins));
                }
                let idx = usize::from(b);
                gh.accumulate_into(&mut out_hist[idx]);
                out_counts[idx] += 1;
            }
            Ok(())
        }
        FeatureColumn::SparseU8 {
            num_rows,
            row_indices,
            bins,
            most_freq_bin,
        } => {
            if meta.num_bins > 256 {
                return Err(ArborError::InvalidData {
                    context: CTX,
                    reason: format!(
                        "num_bins for SparseU8 must be <= 256, got {}",
                        meta.num_bins
                    ),
                });
            }
            if u16::from(*most_freq_bin) != meta.most_freq_bin {
                return Err(ArborError::InvalidData {
                    context: CTX,
                    reason: format!(
                        "SparseU8 most_freq_bin ({most_freq_bin}) != meta.most_freq_bin ({})",
                        meta.most_freq_bin
                    ),
                });
            }
            sparse_det_block_contiguous_impl(
                *num_rows,
                row_indices.as_slice(),
                bins.as_slice(),
                meta.most_freq_bin,
                meta.num_bins,
                row_range,
                grads,
                block_total,
                out_hist,
                out_counts,
            )
        }
        FeatureColumn::SparseU16 {
            num_rows,
            row_indices,
            bins,
            most_freq_bin,
        } => {
            if *most_freq_bin != meta.most_freq_bin {
                return Err(ArborError::InvalidData {
                    context: CTX,
                    reason: format!(
                        "SparseU16 most_freq_bin ({most_freq_bin}) != meta.most_freq_bin ({})",
                        meta.most_freq_bin
                    ),
                });
            }
            sparse_det_block_contiguous_impl(
                *num_rows,
                row_indices.as_slice(),
                bins.as_slice(),
                meta.most_freq_bin,
                meta.num_bins,
                row_range,
                grads,
                block_total,
                out_hist,
                out_counts,
            )
        }
    }
}

/// Deterministic 1-buffer ascending-position-order indexed block histogram builder.
///
/// Guarantees identical IEEE-754 summation trees across `ColWise`, lossless EFB `FeatureBundle`,
/// and `RowMajorMultiValBin` under `deterministic = true` (`0`-ULP bit identity).
#[allow(clippy::too_many_arguments)]
pub fn build_column_histogram_det_block_indexed(
    column: &FeatureColumn,
    meta: &FeatureColumnMeta,
    indices: &[u32],
    ordered_grads: &[GradHess],
    indices_known_sorted: Option<bool>,
    block_total: HistBin,
    out_hist: &mut [HistBin],
    out_counts: &mut [u32],
) -> Result<()> {
    build_column_histogram_det_block_indexed_generic(
        column,
        meta,
        indices,
        ordered_grads,
        indices_known_sorted,
        block_total,
        out_hist,
        out_counts,
    )
}

/// High-precision [`GradHessF64`] counterpart to [`build_column_histogram_det_block_indexed`].
#[allow(clippy::too_many_arguments)]
pub fn build_column_histogram_det_block_indexed_f64(
    column: &FeatureColumn,
    meta: &FeatureColumnMeta,
    indices: &[u32],
    ordered_grads: &[GradHessF64],
    indices_known_sorted: Option<bool>,
    block_total: HistBin,
    out_hist: &mut [HistBin],
    out_counts: &mut [u32],
) -> Result<()> {
    build_column_histogram_det_block_indexed_generic(
        column,
        meta,
        indices,
        ordered_grads,
        indices_known_sorted,
        block_total,
        out_hist,
        out_counts,
    )
}

#[allow(clippy::too_many_arguments)]
fn build_column_histogram_det_block_indexed_generic<G: GradSample>(
    column: &FeatureColumn,
    meta: &FeatureColumnMeta,
    indices: &[u32],
    ordered_grads: &[G],
    indices_known_sorted: Option<bool>,
    block_total: HistBin,
    out_hist: &mut [HistBin],
    out_counts: &mut [u32],
) -> Result<()> {
    const CTX: &str = "build_column_histogram_det_block_indexed";
    meta.validate()?;
    let nb = usize::from(meta.num_bins);

    match column {
        FeatureColumn::Trivial { num_rows } => {
            if !meta.is_trivial {
                return Err(ArborError::InvalidData {
                    context: CTX,
                    reason: "Trivial column paired with non-trivial FeatureColumnMeta".to_string(),
                });
            }
            if indices.len() != ordered_grads.len() {
                return Err(ArborError::ShapeMismatch {
                    context: CTX,
                    expected: indices.len(),
                    actual: ordered_grads.len(),
                });
            }
            let Ok(block_count) = u32::try_from(indices.len()) else {
                return Err(ArborError::InvalidData {
                    context: CTX,
                    reason: format!("index count {} exceeds u32::MAX", indices.len()),
                });
            };
            if indices_known_sorted == Some(true) {
                validate_sorted_index_endpoints(CTX, indices, *num_rows)?;
            } else {
                for &rid in indices {
                    if (rid as usize) >= *num_rows {
                        return Err(oob_row_error(CTX, rid, *num_rows));
                    }
                }
            }
            if out_hist.is_empty() && out_counts.is_empty() {
                return Ok(());
            }
            if out_hist.is_empty() || out_counts.is_empty() {
                return Err(ArborError::ShapeMismatch {
                    context: CTX,
                    expected: out_hist.len().max(1),
                    actual: out_counts.len(),
                });
            }
            out_hist[0] = block_total;
            out_counts[0] = block_count;
            Ok(())
        }
        FeatureColumn::DenseU4 {
            num_rows,
            packed_bins,
        } => {
            if meta.num_bins > 16 {
                return Err(ArborError::InvalidData {
                    context: CTX,
                    reason: format!(
                        "num_bins for DenseU4 must be in 1..=16, got {}",
                        meta.num_bins
                    ),
                });
            }
            if *num_rows == 0 || u32::try_from(*num_rows).is_err() {
                return Err(ArborError::InvalidData {
                    context: CTX,
                    reason: format!("num_rows must be in 1..={}, got {num_rows}", u32::MAX),
                });
            }
            let expected_bytes = num_rows.div_ceil(2);
            if packed_bins.len() != expected_bytes {
                return Err(ArborError::ShapeMismatch {
                    context: CTX,
                    expected: expected_bytes,
                    actual: packed_bins.len(),
                });
            }
            if (*num_rows & 1) == 1 && (packed_bins[expected_bytes - 1] >> 4) != 0 {
                return Err(ArborError::InvalidData {
                    context: CTX,
                    reason: format!(
                        "DenseU4 odd-tail unused high nibble must be 0, got byte 0x{:02x}",
                        packed_bins[expected_bytes - 1]
                    ),
                });
            }
            if indices.len() != ordered_grads.len() {
                return Err(ArborError::ShapeMismatch {
                    context: CTX,
                    expected: indices.len(),
                    actual: ordered_grads.len(),
                });
            }
            if u32::try_from(indices.len()).is_err() {
                return Err(ArborError::InvalidData {
                    context: CTX,
                    reason: format!("index count {} exceeds u32::MAX", indices.len()),
                });
            }
            if out_hist.len() < nb {
                return Err(ArborError::ShapeMismatch {
                    context: CTX,
                    expected: nb,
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
            out_hist[..nb].fill(HistBin::zero());
            out_counts[..nb].fill(0);
            let packed = packed_bins.as_slice();
            let nr = *num_rows;
            let full_u4 = meta.num_bins == 16;
            let nb_u8 = if full_u4 { 16u8 } else { meta.num_bins as u8 };
            let (idx_chunks, idx_tail) = indices.as_chunks::<4>();
            let (gh_chunks, gh_tail) = ordered_grads.as_chunks::<4>();
            for (chunk_idx, (&idx4, gh4)) in idx_chunks.iter().zip(gh_chunks.iter()).enumerate() {
                let r0 = idx4[0] as usize;
                let r1 = idx4[1] as usize;
                let r2 = idx4[2] as usize;
                let r3 = idx4[3] as usize;
                if r0 >= nr || r1 >= nr || r2 >= nr || r3 >= nr {
                    return Err(first_oob_or_invalid_u4_indexed_4(
                        CTX,
                        packed,
                        nr,
                        idx4,
                        chunk_idx * 4,
                        meta.num_bins,
                    ));
                }
                let b0 = (packed[r0 >> 1] >> ((r0 & 1) << 2)) & 0x0F;
                let b1 = (packed[r1 >> 1] >> ((r1 & 1) << 2)) & 0x0F;
                let b2 = (packed[r2 >> 1] >> ((r2 & 1) << 2)) & 0x0F;
                let b3 = (packed[r3 >> 1] >> ((r3 & 1) << 2)) & 0x0F;
                if !full_u4 && b0.max(b1).max(b2).max(b3) >= nb_u8 {
                    return Err(first_oob_or_invalid_u4_indexed_4(
                        CTX,
                        packed,
                        nr,
                        idx4,
                        chunk_idx * 4,
                        meta.num_bins,
                    ));
                }
                let i0 = usize::from(b0);
                let i1 = usize::from(b1);
                let i2 = usize::from(b2);
                let i3 = usize::from(b3);
                gh4[0].accumulate_into(&mut out_hist[i0]);
                out_counts[i0] += 1;
                gh4[1].accumulate_into(&mut out_hist[i1]);
                out_counts[i1] += 1;
                gh4[2].accumulate_into(&mut out_hist[i2]);
                out_counts[i2] += 1;
                gh4[3].accumulate_into(&mut out_hist[i3]);
                out_counts[i3] += 1;
            }
            let tail_base = idx_chunks.len() * 4;
            for (k, (&rid, &gh)) in idx_tail.iter().zip(gh_tail.iter()).enumerate() {
                if (rid as usize) >= nr {
                    return Err(oob_row_error(CTX, rid, nr));
                }
                let b = unpack_u4_nibble(packed, rid as usize);
                if !full_u4 && b >= nb_u8 {
                    return Err(invalid_bin_error(
                        CTX,
                        tail_base + k,
                        u16::from(b),
                        meta.num_bins,
                    ));
                }
                let idx = usize::from(b);
                gh.accumulate_into(&mut out_hist[idx]);
                out_counts[idx] += 1;
            }
            Ok(())
        }
        FeatureColumn::DenseU8 { bins } => {
            if meta.num_bins > 256 {
                return Err(ArborError::InvalidData {
                    context: CTX,
                    reason: format!(
                        "num_bins for DenseU8 must be in 1..=256, got {}",
                        meta.num_bins
                    ),
                });
            }
            if indices.len() != ordered_grads.len() {
                return Err(ArborError::ShapeMismatch {
                    context: CTX,
                    expected: indices.len(),
                    actual: ordered_grads.len(),
                });
            }
            if u32::try_from(indices.len()).is_err() {
                return Err(ArborError::InvalidData {
                    context: CTX,
                    reason: format!("index count {} exceeds u32::MAX", indices.len()),
                });
            }
            if out_hist.len() < nb {
                return Err(ArborError::ShapeMismatch {
                    context: CTX,
                    expected: nb,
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
            out_hist[..nb].fill(HistBin::zero());
            out_counts[..nb].fill(0);
            let bins_slice = bins.as_slice();
            let bins_len = bins_slice.len();
            let full_u8 = meta.num_bins == 256;
            let nb_u8 = if full_u8 { 0u8 } else { meta.num_bins as u8 };
            let (idx_chunks, idx_tail) = indices.as_chunks::<4>();
            let (gh_chunks, gh_tail) = ordered_grads.as_chunks::<4>();
            for (chunk_idx, (&idx4, gh4)) in idx_chunks.iter().zip(gh_chunks.iter()).enumerate() {
                let r0 = idx4[0] as usize;
                let r1 = idx4[1] as usize;
                let r2 = idx4[2] as usize;
                let r3 = idx4[3] as usize;
                if r0 >= bins_len || r1 >= bins_len || r2 >= bins_len || r3 >= bins_len {
                    return Err(first_oob_or_invalid_u8_indexed_4(
                        CTX,
                        bins_slice,
                        idx4,
                        chunk_idx * 4,
                        meta.num_bins,
                    ));
                }
                let b0 = bins_slice[r0];
                let b1 = bins_slice[r1];
                let b2 = bins_slice[r2];
                let b3 = bins_slice[r3];
                if !full_u8 && b0.max(b1).max(b2).max(b3) >= nb_u8 {
                    return Err(first_oob_or_invalid_u8_indexed_4(
                        CTX,
                        bins_slice,
                        idx4,
                        chunk_idx * 4,
                        meta.num_bins,
                    ));
                }
                let i0 = usize::from(b0);
                let i1 = usize::from(b1);
                let i2 = usize::from(b2);
                let i3 = usize::from(b3);
                gh4[0].accumulate_into(&mut out_hist[i0]);
                out_counts[i0] += 1;
                gh4[1].accumulate_into(&mut out_hist[i1]);
                out_counts[i1] += 1;
                gh4[2].accumulate_into(&mut out_hist[i2]);
                out_counts[i2] += 1;
                gh4[3].accumulate_into(&mut out_hist[i3]);
                out_counts[i3] += 1;
            }
            let tail_base = idx_chunks.len() * 4;
            for (k, (&rid, &gh)) in idx_tail.iter().zip(gh_tail.iter()).enumerate() {
                let Some(&b) = bins_slice.get(rid as usize) else {
                    return Err(oob_row_error(CTX, rid, bins_len));
                };
                if !full_u8 && b >= nb_u8 {
                    return Err(invalid_bin_error(
                        CTX,
                        tail_base + k,
                        u16::from(b),
                        meta.num_bins,
                    ));
                }
                let idx = usize::from(b);
                gh.accumulate_into(&mut out_hist[idx]);
                out_counts[idx] += 1;
            }
            Ok(())
        }
        FeatureColumn::DenseU16 { bins } => {
            if indices.len() != ordered_grads.len() {
                return Err(ArborError::ShapeMismatch {
                    context: CTX,
                    expected: indices.len(),
                    actual: ordered_grads.len(),
                });
            }
            if u32::try_from(indices.len()).is_err() {
                return Err(ArborError::InvalidData {
                    context: CTX,
                    reason: format!("index count {} exceeds u32::MAX", indices.len()),
                });
            }
            if out_hist.len() < nb {
                return Err(ArborError::ShapeMismatch {
                    context: CTX,
                    expected: nb,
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
            out_hist[..nb].fill(HistBin::zero());
            out_counts[..nb].fill(0);
            let bins_slice = bins.as_slice();
            let bins_len = bins_slice.len();
            let (idx_chunks, idx_tail) = indices.as_chunks::<4>();
            let (gh_chunks, gh_tail) = ordered_grads.as_chunks::<4>();
            for (chunk_idx, (&idx4, gh4)) in idx_chunks.iter().zip(gh_chunks.iter()).enumerate() {
                let r0 = idx4[0] as usize;
                let r1 = idx4[1] as usize;
                let r2 = idx4[2] as usize;
                let r3 = idx4[3] as usize;
                if r0 >= bins_len || r1 >= bins_len || r2 >= bins_len || r3 >= bins_len {
                    return Err(first_oob_or_invalid_u16_indexed_4(
                        CTX,
                        bins_slice,
                        idx4,
                        chunk_idx * 4,
                        meta.num_bins,
                    ));
                }
                let b0 = bins_slice[r0];
                let b1 = bins_slice[r1];
                let b2 = bins_slice[r2];
                let b3 = bins_slice[r3];
                if b0.max(b1).max(b2).max(b3) >= meta.num_bins {
                    return Err(first_oob_or_invalid_u16_indexed_4(
                        CTX,
                        bins_slice,
                        idx4,
                        chunk_idx * 4,
                        meta.num_bins,
                    ));
                }
                let i0 = usize::from(b0);
                let i1 = usize::from(b1);
                let i2 = usize::from(b2);
                let i3 = usize::from(b3);
                gh4[0].accumulate_into(&mut out_hist[i0]);
                out_counts[i0] += 1;
                gh4[1].accumulate_into(&mut out_hist[i1]);
                out_counts[i1] += 1;
                gh4[2].accumulate_into(&mut out_hist[i2]);
                out_counts[i2] += 1;
                gh4[3].accumulate_into(&mut out_hist[i3]);
                out_counts[i3] += 1;
            }
            let tail_base = idx_chunks.len() * 4;
            for (k, (&rid, &gh)) in idx_tail.iter().zip(gh_tail.iter()).enumerate() {
                let Some(&b) = bins_slice.get(rid as usize) else {
                    return Err(oob_row_error(CTX, rid, bins_len));
                };
                if b >= meta.num_bins {
                    return Err(invalid_bin_error(CTX, tail_base + k, b, meta.num_bins));
                }
                let idx = usize::from(b);
                gh.accumulate_into(&mut out_hist[idx]);
                out_counts[idx] += 1;
            }
            Ok(())
        }
        FeatureColumn::SparseU8 {
            num_rows,
            row_indices,
            bins,
            most_freq_bin,
        } => {
            if meta.num_bins > 256 {
                return Err(ArborError::InvalidData {
                    context: CTX,
                    reason: format!(
                        "num_bins for SparseU8 must be <= 256, got {}",
                        meta.num_bins
                    ),
                });
            }
            if u16::from(*most_freq_bin) != meta.most_freq_bin {
                return Err(ArborError::InvalidData {
                    context: CTX,
                    reason: format!(
                        "SparseU8 most_freq_bin ({most_freq_bin}) != meta.most_freq_bin ({})",
                        meta.most_freq_bin
                    ),
                });
            }
            sparse_det_block_indexed_impl(
                *num_rows,
                row_indices.as_slice(),
                bins.as_slice(),
                meta.most_freq_bin,
                meta.num_bins,
                indices,
                ordered_grads,
                indices_known_sorted,
                block_total,
                out_hist,
                out_counts,
            )
        }
        FeatureColumn::SparseU16 {
            num_rows,
            row_indices,
            bins,
            most_freq_bin,
        } => {
            if *most_freq_bin != meta.most_freq_bin {
                return Err(ArborError::InvalidData {
                    context: CTX,
                    reason: format!(
                        "SparseU16 most_freq_bin ({most_freq_bin}) != meta.most_freq_bin ({})",
                        meta.most_freq_bin
                    ),
                });
            }
            sparse_det_block_indexed_impl(
                *num_rows,
                row_indices.as_slice(),
                bins.as_slice(),
                meta.most_freq_bin,
                meta.num_bins,
                indices,
                ordered_grads,
                indices_known_sorted,
                block_total,
                out_hist,
                out_counts,
            )
        }
    }
}

/// Maximum distinct non-`most_freq_bin` touched bins handled via the zero-scan touched-bin path
/// in deterministic multi-block sparse accumulation (`64 B` on stack).
const SPARSE_MULTI_BLOCK_TOUCHED_CAP: usize = 32;

/// Insertion-sorts a small slice of `u16` bin indices in strictly ascending order.
#[inline]
fn insertion_sort_u16(slice: &mut [u16]) {
    for i in 1..slice.len() {
        let key = slice[i];
        let mut j = i;
        while j > 0 && slice[j - 1] > key {
            slice[j] = slice[j - 1];
            j -= 1;
        }
        slice[j] = key;
    }
}

/// Adds an empty-non-mfb block (`non_mfb_count == 0`) into `(out_hist[mfb], out_counts[mfb])`
/// with exact `0`-ULP equivalence to `reconstruct_most_freq_bin_from_hist` + `merge_histograms`.
#[inline]
fn add_empty_block_mfb_to_out<F>(
    context: &'static str,
    mfb: usize,
    block_count: u32,
    block_total: HistBin,
    out_hist: &mut [HistBin],
    out_counts: &mut [u32],
    fallback_sum_mfb_rows: F,
) -> Result<()>
where
    F: FnOnce() -> Result<HistBin>,
{
    if block_count == 0 {
        return Ok(());
    }
    let mfb_hist = if block_total.sum_grad.is_finite()
        && block_total.sum_hess.is_finite()
        && block_total.sum_hess >= 0.0
    {
        block_total
    } else {
        let diff = HistBin::subtract(block_total, HistBin::zero());
        if !check_bin_cancellation(block_total, HistBin::zero(), diff) {
            diff
        } else {
            fallback_sum_mfb_rows()?
        }
    };
    let next_cnt = out_counts[mfb]
        .checked_add(block_count)
        .ok_or_else(|| count_overflow_error(context, mfb, out_counts[mfb], block_count))?;
    out_hist[mfb].add_assign(mfb_hist);
    out_counts[mfb] = next_cnt;
    Ok(())
}

/// Finalizes a touched-bin sparse block (`1 <= touched.len() <= SPARSE_MULTI_BLOCK_TOUCHED_CAP`)
/// into `(out_hist, out_counts)` and resets only the touched slots in `(tmp_bins, tmp_counts)`.
#[allow(clippy::too_many_arguments)]
fn flush_sparse_touched_block<F>(
    context: &'static str,
    mfb: usize,
    block_count: u32,
    block_total: HistBin,
    touched: &mut [u16],
    tmp_bins: &mut [HistBin],
    tmp_counts: &mut [u32],
    out_hist: &mut [HistBin],
    out_counts: &mut [u32],
    fallback_sum_mfb_rows: F,
) -> Result<()>
where
    F: FnOnce() -> Result<HistBin>,
{
    insertion_sort_u16(touched);
    let mut non_mfb_sum = HistBin::zero();
    let mut non_mfb_count = 0u32;
    for &b_u16 in touched.iter() {
        let b = usize::from(b_u16);
        let c = tmp_counts[b];
        non_mfb_count = non_mfb_count
            .checked_add(c)
            .ok_or_else(|| count_overflow_error(context, b, non_mfb_count, c))?;
        if c > 0 {
            non_mfb_sum.add_assign(tmp_bins[b]);
        }
    }

    let Some(mfb_count) = block_count.checked_sub(non_mfb_count) else {
        return Err(ArborError::InvalidData {
            context,
            reason: format!(
                "non-default bin count ({non_mfb_count}) exceeds block_count ({block_count})"
            ),
        });
    };
    let mfb_hist = if mfb_count == 0 {
        HistBin::zero()
    } else if non_mfb_count == 0
        && block_total.sum_grad.is_finite()
        && block_total.sum_hess.is_finite()
        && block_total.sum_hess >= 0.0
    {
        block_total
    } else {
        let diff = HistBin::subtract(block_total, non_mfb_sum);
        if !check_bin_cancellation(block_total, non_mfb_sum, diff) {
            diff
        } else {
            fallback_sum_mfb_rows()?
        }
    };

    // Validate count overflow on all modified bins before mutating `out_*`.
    if out_counts[mfb].checked_add(mfb_count).is_none() {
        return Err(count_overflow_error(
            context,
            mfb,
            out_counts[mfb],
            mfb_count,
        ));
    }
    for &b_u16 in touched.iter() {
        let b = usize::from(b_u16);
        if out_counts[b].checked_add(tmp_counts[b]).is_none() {
            return Err(count_overflow_error(
                context,
                b,
                out_counts[b],
                tmp_counts[b],
            ));
        }
    }

    out_hist[mfb].add_assign(mfb_hist);
    out_counts[mfb] += mfb_count;
    for &b_u16 in touched.iter() {
        let b = usize::from(b_u16);
        out_hist[b].add_assign(tmp_bins[b]);
        out_counts[b] += tmp_counts[b];
        tmp_bins[b] = HistBin::zero();
        tmp_counts[b] = 0;
    }
    Ok(())
}

#[allow(clippy::too_many_arguments)]
fn sparse_det_multi_block_contiguous_impl<B: SparseBinVal, G: GradSample>(
    context: &'static str,
    num_rows: usize,
    row_indices: &[u32],
    sparse_bins: &[B],
    most_freq_bin: u16,
    num_bins: u16,
    row_range: Range<usize>,
    grads: &[G],
    block_totals: &[HistBin],
    b_row: usize,
    tmp_bins: &mut [HistBin],
    tmp_counts: &mut [u32],
    out_hist: &mut [HistBin],
    out_counts: &mut [u32],
) -> Result<()> {
    let nb = usize::from(num_bins);
    let mfb = usize::from(most_freq_bin);
    validate_sparse_header(context, num_rows, row_indices, sparse_bins.len())?;
    if row_range.start > row_range.end || row_range.end > num_rows {
        return Err(ArborError::InvalidData {
            context,
            reason: format!(
                "row_range {}..{} out of bounds for num_rows={num_rows}",
                row_range.start, row_range.end
            ),
        });
    }
    let leaf_rows = row_range.len();
    if grads.len() != leaf_rows {
        return Err(ArborError::ShapeMismatch {
            context,
            expected: leaf_rows,
            actual: grads.len(),
        });
    }
    if u32::try_from(leaf_rows).is_err() {
        return Err(ArborError::InvalidData {
            context,
            reason: format!("row_range length {leaf_rows} exceeds u32::MAX"),
        });
    }

    out_hist[..nb].fill(HistBin::zero());
    out_counts[..nb].fill(0);
    if leaf_rows == 0 {
        return Ok(());
    }

    let lo_leaf = row_indices.partition_point(|&r| (r as usize) < row_range.start);
    let hi_leaf =
        lo_leaf + row_indices[lo_leaf..].partition_point(|&r| (r as usize) < row_range.end);

    if lo_leaf == hi_leaf {
        // O(log nnz + num_blocks) whole-leaf zero-NNZ fast path: zero `tmp_bins` touches!
        for (b, &bt) in block_totals.iter().enumerate() {
            let b_start = b * b_row;
            let b_end = (b_start + b_row).min(leaf_rows);
            let block_count = (b_end - b_start) as u32;
            let blk_grads = &grads[b_start..b_end];
            add_empty_block_mfb_to_out(
                context,
                mfb,
                block_count,
                bt,
                out_hist,
                out_counts,
                || {
                    let mut sum = HistBin::zero();
                    for &gh in blk_grads {
                        gh.accumulate_into(&mut sum);
                    }
                    Ok(sum)
                },
            )?;
        }
        return Ok(());
    }

    let use_touched_mode = nb >= 64;
    let mut tmp_zeroed = false;
    let mut sp_cur = lo_leaf;

    for (b, &bt) in block_totals.iter().enumerate() {
        let b_start = b * b_row;
        let b_end = (b_start + b_row).min(leaf_rows);
        let block_count = (b_end - b_start) as u32;
        let blk_start = row_range.start + b_start;
        let blk_end = row_range.start + b_end;
        let blk_grads = &grads[b_start..b_end];

        let lo =
            sp_cur + row_indices[sp_cur..hi_leaf].partition_point(|&r| (r as usize) < blk_start);
        let hi = lo + row_indices[lo..hi_leaf].partition_point(|&r| (r as usize) < blk_end);
        sp_cur = hi;

        if lo == hi {
            add_empty_block_mfb_to_out(
                context,
                mfb,
                block_count,
                bt,
                out_hist,
                out_counts,
                || {
                    let mut sum = HistBin::zero();
                    for &gh in blk_grads {
                        gh.accumulate_into(&mut sum);
                    }
                    Ok(sum)
                },
            )?;
            continue;
        }

        if lo > 0 && row_indices[lo] <= row_indices[lo - 1] {
            return Err(ArborError::InvalidData {
                context,
                reason: format!(
                    "sparse row_indices are not strictly ascending at entry {lo}: {} followed by {}",
                    row_indices[lo - 1],
                    row_indices[lo]
                ),
            });
        }

        if !tmp_zeroed {
            tmp_bins[..nb].fill(HistBin::zero());
            tmp_counts[..nb].fill(0);
            tmp_zeroed = true;
        }

        let mut touched = [0u16; SPARSE_MULTI_BLOCK_TOUCHED_CAP];
        let mut n_touched = 0usize;
        let mut overflowed = !use_touched_mode;

        for p in lo..hi {
            let sp_row = row_indices[p];
            if p > lo && sp_row <= row_indices[p - 1] {
                return Err(ArborError::InvalidData {
                    context,
                    reason: format!(
                        "sparse row_indices are not strictly ascending at entry {p}: {} followed by {sp_row}",
                        row_indices[p - 1]
                    ),
                });
            }
            let rid = sp_row as usize;
            if rid < blk_start || rid >= blk_end {
                return Err(ArborError::InvalidData {
                    context,
                    reason: format!(
                        "sparse row index {rid} at entry {p} outside row_range {blk_start}..{blk_end}"
                    ),
                });
            }
            let bin = sparse_bins[p].as_usize();
            if bin >= nb {
                return Err(ArborError::InvalidData {
                    context,
                    reason: format!(
                        "sparse bin {bin} at entry {p} out of bounds for num_bins={num_bins}"
                    ),
                });
            }
            if bin == mfb {
                return Err(ArborError::InvalidData {
                    context,
                    reason: format!(
                        "sparse entry {p} (row {rid}) explicitly stores omitted most_freq_bin={most_freq_bin}"
                    ),
                });
            }
            if !overflowed && tmp_counts[bin] == 0 {
                if n_touched < SPARSE_MULTI_BLOCK_TOUCHED_CAP {
                    touched[n_touched] = bin as u16;
                    n_touched += 1;
                } else {
                    overflowed = true;
                }
            }
            let gh = blk_grads[rid - blk_start];
            gh.accumulate_into(&mut tmp_bins[bin]);
            tmp_counts[bin] += 1;
        }

        if !overflowed {
            flush_sparse_touched_block(
                context,
                mfb,
                block_count,
                bt,
                &mut touched[..n_touched],
                &mut tmp_bins[..nb],
                &mut tmp_counts[..nb],
                &mut out_hist[..nb],
                &mut out_counts[..nb],
                || {
                    let mut mfb_hist = HistBin::zero();
                    let mut sp = lo;
                    for (offset, &gh) in blk_grads.iter().enumerate() {
                        let r = (blk_start + offset) as u32;
                        while sp < hi && row_indices[sp] < r {
                            sp += 1;
                        }
                        if sp < hi && row_indices[sp] == r {
                            sp += 1;
                        } else {
                            gh.accumulate_into(&mut mfb_hist);
                        }
                    }
                    Ok(mfb_hist)
                },
            )?;
        } else {
            reconstruct_most_freq_bin_from_hist(
                context,
                &mut tmp_bins[..nb],
                &mut tmp_counts[..nb],
                num_bins,
                most_freq_bin,
                block_count,
                bt,
                || {
                    let mut mfb_hist = HistBin::zero();
                    let mut sp = lo;
                    for (offset, &gh) in blk_grads.iter().enumerate() {
                        let r = (blk_start + offset) as u32;
                        while sp < hi && row_indices[sp] < r {
                            sp += 1;
                        }
                        if sp < hi && row_indices[sp] == r {
                            sp += 1;
                        } else {
                            gh.accumulate_into(&mut mfb_hist);
                        }
                    }
                    Ok(mfb_hist)
                },
            )?;
            merge_histograms(
                &mut out_hist[..nb],
                &mut out_counts[..nb],
                &tmp_bins[..nb],
                &tmp_counts[..nb],
                KernelBackend::Auto,
            )?;
            tmp_zeroed = false;
        }
    }

    Ok(())
}

#[allow(clippy::too_many_arguments)]
fn sparse_det_multi_block_indexed_impl<B: SparseBinVal, G: GradSample>(
    context: &'static str,
    num_rows: usize,
    row_indices: &[u32],
    sparse_bins: &[B],
    most_freq_bin: u16,
    num_bins: u16,
    indices: &[u32],
    ordered_grads: &[G],
    indices_known_sorted: Option<bool>,
    block_totals: &[HistBin],
    b_row: usize,
    tmp_bins: &mut [HistBin],
    tmp_counts: &mut [u32],
    out_hist: &mut [HistBin],
    out_counts: &mut [u32],
) -> Result<()> {
    let nb = usize::from(num_bins);
    let mfb = usize::from(most_freq_bin);
    validate_sparse_header(context, num_rows, row_indices, sparse_bins.len())?;
    let leaf_rows = indices.len();
    if ordered_grads.len() != leaf_rows {
        return Err(ArborError::ShapeMismatch {
            context,
            expected: leaf_rows,
            actual: ordered_grads.len(),
        });
    }
    if u32::try_from(leaf_rows).is_err() {
        return Err(ArborError::InvalidData {
            context,
            reason: format!("index count {leaf_rows} exceeds u32::MAX"),
        });
    }

    out_hist[..nb].fill(HistBin::zero());
    out_counts[..nb].fill(0);
    if leaf_rows == 0 {
        return Ok(());
    }

    let is_sorted = match indices_known_sorted {
        Some(true) => {
            validate_sorted_index_endpoints(context, indices, num_rows)?;
            true
        }
        Some(false) => false,
        None => {
            let mut sorted = true;
            let mut prev = 0u32;
            for (pos, &rid) in indices.iter().enumerate() {
                if (rid as usize) >= num_rows {
                    return Err(oob_row_error(context, rid, num_rows));
                }
                if pos > 0 && rid < prev {
                    sorted = false;
                }
                prev = rid;
            }
            sorted
        }
    };

    if !is_sorted {
        for (b, &bt) in block_totals.iter().enumerate() {
            let b_start = b * b_row;
            let b_end = (b_start + b_row).min(leaf_rows);
            sparse_det_block_indexed_impl(
                num_rows,
                row_indices,
                sparse_bins,
                most_freq_bin,
                num_bins,
                &indices[b_start..b_end],
                &ordered_grads[b_start..b_end],
                Some(false),
                bt,
                &mut tmp_bins[..nb],
                &mut tmp_counts[..nb],
            )?;
            merge_histograms(
                &mut out_hist[..nb],
                &mut out_counts[..nb],
                &tmp_bins[..nb],
                &tmp_counts[..nb],
                KernelBackend::Auto,
            )?;
        }
        return Ok(());
    }

    let first_leaf = indices[0];
    let last_leaf = indices[leaf_rows - 1];
    let lo_leaf = row_indices.partition_point(|&r| r < first_leaf);
    let hi_leaf = lo_leaf + row_indices[lo_leaf..].partition_point(|&r| r <= last_leaf);

    if lo_leaf == hi_leaf {
        // O(log nnz + num_blocks) whole-leaf zero-NNZ fast path!
        for (b, &bt) in block_totals.iter().enumerate() {
            let b_start = b * b_row;
            let b_end = (b_start + b_row).min(leaf_rows);
            let block_count = (b_end - b_start) as u32;
            let blk_grads = &ordered_grads[b_start..b_end];
            add_empty_block_mfb_to_out(
                context,
                mfb,
                block_count,
                bt,
                out_hist,
                out_counts,
                || {
                    let mut sum = HistBin::zero();
                    for &gh in blk_grads {
                        gh.accumulate_into(&mut sum);
                    }
                    Ok(sum)
                },
            )?;
        }
        return Ok(());
    }

    let use_touched_mode = nb >= 64;
    let mut tmp_zeroed = false;
    let mut sp_cur = lo_leaf;

    for (b, &bt) in block_totals.iter().enumerate() {
        let b_start = b * b_row;
        let b_end = (b_start + b_row).min(leaf_rows);
        let blk_indices = &indices[b_start..b_end];
        let blk_grads = &ordered_grads[b_start..b_end];
        let block_count = blk_indices.len() as u32;

        validate_sorted_index_endpoints(context, blk_indices, num_rows)?;
        let first_rid = blk_indices[0];
        let last_rid = blk_indices[blk_indices.len() - 1];
        let lo = sp_cur + row_indices[sp_cur..hi_leaf].partition_point(|&r| r < first_rid);
        let hi = lo + row_indices[lo..hi_leaf].partition_point(|&r| r <= last_rid);
        // Retain boundary row if `row_indices[hi - 1] == last_rid` so duplicate bagged indices
        // straddling the boundary between block `b` and block `b + 1` still match cleanly.
        sp_cur = if hi > lo && row_indices[hi - 1] == last_rid {
            hi - 1
        } else {
            hi
        };

        if lo == hi {
            add_empty_block_mfb_to_out(
                context,
                mfb,
                block_count,
                bt,
                out_hist,
                out_counts,
                || {
                    let mut sum = HistBin::zero();
                    for &gh in blk_grads {
                        gh.accumulate_into(&mut sum);
                    }
                    Ok(sum)
                },
            )?;
            continue;
        }

        if lo > 0 && row_indices[lo] <= row_indices[lo - 1] {
            return Err(ArborError::InvalidData {
                context,
                reason: format!(
                    "sparse row_indices are not strictly ascending at entry {lo}: {} followed by {}",
                    row_indices[lo - 1],
                    row_indices[lo]
                ),
            });
        }

        if !tmp_zeroed {
            tmp_bins[..nb].fill(HistBin::zero());
            tmp_counts[..nb].fill(0);
            tmp_zeroed = true;
        }

        let mut touched = [0u16; SPARSE_MULTI_BLOCK_TOUCHED_CAP];
        let mut n_touched = 0usize;
        let mut overflowed = !use_touched_mode;
        let mut any_hit = false;

        if (hi - lo).saturating_mul(16) < blk_indices.len() {
            let mut cursor = 0usize;
            for p in lo..hi {
                let sp_row = row_indices[p];
                if p > lo && sp_row <= row_indices[p - 1] {
                    return Err(ArborError::InvalidData {
                        context,
                        reason: format!(
                            "sparse row_indices are not strictly ascending at entry {p}: {} followed by {sp_row}",
                            row_indices[p - 1]
                        ),
                    });
                }
                if (sp_row as usize) >= num_rows {
                    return Err(ArborError::InvalidData {
                        context,
                        reason: format!(
                            "sparse row index {sp_row} at entry {p} out of bounds for num_rows={num_rows}"
                        ),
                    });
                }
                let pos = cursor + blk_indices[cursor..].partition_point(|&r| r < sp_row);
                cursor = pos;
                if cursor < blk_indices.len() && blk_indices[cursor] == sp_row {
                    let bin = sparse_bins[p].as_usize();
                    if bin >= nb {
                        return Err(ArborError::InvalidData {
                            context,
                            reason: format!(
                                "sparse bin {bin} at entry {p} out of bounds for num_bins={num_bins}"
                            ),
                        });
                    }
                    if bin == mfb {
                        return Err(ArborError::InvalidData {
                            context,
                            reason: format!(
                                "sparse entry {p} (row {sp_row}) explicitly stores omitted most_freq_bin={most_freq_bin}"
                            ),
                        });
                    }
                    if !overflowed && tmp_counts[bin] == 0 {
                        if n_touched < SPARSE_MULTI_BLOCK_TOUCHED_CAP {
                            touched[n_touched] = bin as u16;
                            n_touched += 1;
                        } else {
                            overflowed = true;
                        }
                    }
                    any_hit = true;
                    while cursor < blk_indices.len() && blk_indices[cursor] == sp_row {
                        blk_grads[cursor].accumulate_into(&mut tmp_bins[bin]);
                        tmp_counts[bin] += 1;
                        cursor += 1;
                    }
                }
            }
        } else {
            let mut i = 0usize;
            let mut p = lo;
            while i < blk_indices.len() && p < hi {
                let rid = blk_indices[i];
                if i > 0 && rid < blk_indices[i - 1] {
                    return Err(ArborError::InvalidData {
                        context,
                        reason: format!(
                            "indices_known_sorted=Some(true) violated at position {i}: {} followed by {rid}",
                            blk_indices[i - 1]
                        ),
                    });
                }
                if (rid as usize) >= num_rows {
                    return Err(oob_row_error(context, rid, num_rows));
                }
                let sp_row = row_indices[p];
                if p > lo && sp_row <= row_indices[p - 1] {
                    return Err(ArborError::InvalidData {
                        context,
                        reason: format!(
                            "sparse row_indices are not strictly ascending at entry {p}: {} followed by {sp_row}",
                            row_indices[p - 1]
                        ),
                    });
                }
                if (sp_row as usize) >= num_rows {
                    return Err(ArborError::InvalidData {
                        context,
                        reason: format!(
                            "sparse row index {sp_row} at entry {p} out of bounds for num_rows={num_rows}"
                        ),
                    });
                }
                if rid < sp_row {
                    i += 1;
                } else if rid > sp_row {
                    p += 1;
                } else {
                    let bin = sparse_bins[p].as_usize();
                    if bin >= nb {
                        return Err(ArborError::InvalidData {
                            context,
                            reason: format!(
                                "sparse bin {bin} at entry {p} out of bounds for num_bins={num_bins}"
                            ),
                        });
                    }
                    if bin == mfb {
                        return Err(ArborError::InvalidData {
                            context,
                            reason: format!(
                                "sparse entry {p} (row {sp_row}) explicitly stores omitted most_freq_bin={most_freq_bin}"
                            ),
                        });
                    }
                    if !overflowed && tmp_counts[bin] == 0 {
                        if n_touched < SPARSE_MULTI_BLOCK_TOUCHED_CAP {
                            touched[n_touched] = bin as u16;
                            n_touched += 1;
                        } else {
                            overflowed = true;
                        }
                    }
                    any_hit = true;
                    blk_grads[i].accumulate_into(&mut tmp_bins[bin]);
                    tmp_counts[bin] += 1;
                    i += 1;
                    if i == blk_indices.len() || blk_indices[i] != sp_row {
                        p += 1;
                    }
                }
            }
            while p < hi {
                let sp_row = row_indices[p];
                if p > lo && sp_row <= row_indices[p - 1] {
                    return Err(ArborError::InvalidData {
                        context,
                        reason: format!(
                            "sparse row_indices are not strictly ascending at entry {p}: {} followed by {sp_row}",
                            row_indices[p - 1]
                        ),
                    });
                }
                p += 1;
            }
        }

        if !any_hit {
            // `tmp_bins`/`tmp_counts` remain cleanly zeroed; O(1) mfb update!
            add_empty_block_mfb_to_out(
                context,
                mfb,
                block_count,
                bt,
                out_hist,
                out_counts,
                || {
                    let mut sum = HistBin::zero();
                    for &gh in blk_grads {
                        gh.accumulate_into(&mut sum);
                    }
                    Ok(sum)
                },
            )?;
        } else if !overflowed {
            flush_sparse_touched_block(
                context,
                mfb,
                block_count,
                bt,
                &mut touched[..n_touched],
                &mut tmp_bins[..nb],
                &mut tmp_counts[..nb],
                &mut out_hist[..nb],
                &mut out_counts[..nb],
                || {
                    let mut mfb_hist = HistBin::zero();
                    let mut sp = lo;
                    for (&rid, &gh) in blk_indices.iter().zip(blk_grads.iter()) {
                        while sp < hi && row_indices[sp] < rid {
                            sp += 1;
                        }
                        if sp >= hi || row_indices[sp] != rid {
                            gh.accumulate_into(&mut mfb_hist);
                        }
                    }
                    Ok(mfb_hist)
                },
            )?;
        } else {
            reconstruct_most_freq_bin_from_hist(
                context,
                &mut tmp_bins[..nb],
                &mut tmp_counts[..nb],
                num_bins,
                most_freq_bin,
                block_count,
                bt,
                || {
                    let mut mfb_hist = HistBin::zero();
                    let mut sp = lo;
                    for (&rid, &gh) in blk_indices.iter().zip(blk_grads.iter()) {
                        while sp < hi && row_indices[sp] < rid {
                            sp += 1;
                        }
                        if sp >= hi || row_indices[sp] != rid {
                            gh.accumulate_into(&mut mfb_hist);
                        }
                    }
                    Ok(mfb_hist)
                },
            )?;
            merge_histograms(
                &mut out_hist[..nb],
                &mut out_counts[..nb],
                &tmp_bins[..nb],
                &tmp_counts[..nb],
                KernelBackend::Auto,
            )?;
            tmp_zeroed = false;
        }
    }

    Ok(())
}

/// Deterministic multi-block contiguous column histogram builder (`(((0 + H_0) + H_1) + ...)`),
/// providing `O(log nnz)` whole-leaf empty-sparse skip, `O(1)` per-block empty-sparse skip, and
/// stack touched-bin sparse merging (`0` heap allocations, `0`-ULP identical to calling
/// [`build_column_histogram_det_block_contiguous`] + [`merge_histograms`] per block).
#[allow(clippy::too_many_arguments)]
pub fn build_column_histogram_det_multi_block_contiguous(
    column: &FeatureColumn,
    meta: &FeatureColumnMeta,
    row_range: Range<usize>,
    grads: &[GradHess],
    block_totals: &[HistBin],
    b_row: usize,
    tmp_bins: &mut [HistBin],
    tmp_counts: &mut [u32],
    out_hist: &mut [HistBin],
    out_counts: &mut [u32],
) -> Result<()> {
    build_column_histogram_det_multi_block_contiguous_generic(
        column,
        meta,
        row_range,
        grads,
        block_totals,
        b_row,
        tmp_bins,
        tmp_counts,
        out_hist,
        out_counts,
    )
}

/// High-precision [`GradHessF64`] counterpart to
/// [`build_column_histogram_det_multi_block_contiguous`].
#[allow(clippy::too_many_arguments)]
pub fn build_column_histogram_det_multi_block_contiguous_f64(
    column: &FeatureColumn,
    meta: &FeatureColumnMeta,
    row_range: Range<usize>,
    grads: &[GradHessF64],
    block_totals: &[HistBin],
    b_row: usize,
    tmp_bins: &mut [HistBin],
    tmp_counts: &mut [u32],
    out_hist: &mut [HistBin],
    out_counts: &mut [u32],
) -> Result<()> {
    build_column_histogram_det_multi_block_contiguous_generic(
        column,
        meta,
        row_range,
        grads,
        block_totals,
        b_row,
        tmp_bins,
        tmp_counts,
        out_hist,
        out_counts,
    )
}

#[allow(clippy::too_many_arguments)]
fn build_column_histogram_det_multi_block_contiguous_generic<G: GradSample>(
    column: &FeatureColumn,
    meta: &FeatureColumnMeta,
    row_range: Range<usize>,
    grads: &[G],
    block_totals: &[HistBin],
    b_row: usize,
    tmp_bins: &mut [HistBin],
    tmp_counts: &mut [u32],
    out_hist: &mut [HistBin],
    out_counts: &mut [u32],
) -> Result<()> {
    const CTX: &str = "build_column_histogram_det_multi_block_contiguous";
    meta.validate()?;
    if b_row == 0 {
        return Err(ArborError::InvalidData {
            context: CTX,
            reason: "b_row must be >= 1, got 0".to_string(),
        });
    }
    let leaf_rows = row_range.len();
    if grads.len() != leaf_rows {
        return Err(ArborError::ShapeMismatch {
            context: CTX,
            expected: leaf_rows,
            actual: grads.len(),
        });
    }
    let expected_blocks = if leaf_rows == 0 {
        0
    } else {
        leaf_rows.div_ceil(b_row)
    };
    if block_totals.len() != expected_blocks {
        return Err(ArborError::ShapeMismatch {
            context: CTX,
            expected: expected_blocks,
            actual: block_totals.len(),
        });
    }

    let nb = usize::from(meta.num_bins);
    if !meta.is_trivial {
        if out_hist.len() < nb {
            return Err(ArborError::ShapeMismatch {
                context: CTX,
                expected: nb,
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
        if tmp_bins.len() < nb {
            return Err(ArborError::ShapeMismatch {
                context: CTX,
                expected: nb,
                actual: tmp_bins.len(),
            });
        }
        if tmp_counts.len() < nb {
            return Err(ArborError::ShapeMismatch {
                context: CTX,
                expected: nb,
                actual: tmp_counts.len(),
            });
        }
    }

    match column {
        FeatureColumn::SparseU8 {
            num_rows,
            row_indices,
            bins,
            most_freq_bin,
        } => {
            if meta.num_bins > 256 {
                return Err(ArborError::InvalidData {
                    context: CTX,
                    reason: format!(
                        "num_bins for SparseU8 must be <= 256, got {}",
                        meta.num_bins
                    ),
                });
            }
            if u16::from(*most_freq_bin) != meta.most_freq_bin {
                return Err(ArborError::InvalidData {
                    context: CTX,
                    reason: format!(
                        "SparseU8 most_freq_bin ({most_freq_bin}) != meta.most_freq_bin ({})",
                        meta.most_freq_bin
                    ),
                });
            }
            sparse_det_multi_block_contiguous_impl(
                CTX,
                *num_rows,
                row_indices.as_slice(),
                bins.as_slice(),
                meta.most_freq_bin,
                meta.num_bins,
                row_range,
                grads,
                block_totals,
                b_row,
                tmp_bins,
                tmp_counts,
                out_hist,
                out_counts,
            )
        }
        FeatureColumn::SparseU16 {
            num_rows,
            row_indices,
            bins,
            most_freq_bin,
        } => {
            if *most_freq_bin != meta.most_freq_bin {
                return Err(ArborError::InvalidData {
                    context: CTX,
                    reason: format!(
                        "SparseU16 most_freq_bin ({most_freq_bin}) != meta.most_freq_bin ({})",
                        meta.most_freq_bin
                    ),
                });
            }
            sparse_det_multi_block_contiguous_impl(
                CTX,
                *num_rows,
                row_indices.as_slice(),
                bins.as_slice(),
                meta.most_freq_bin,
                meta.num_bins,
                row_range,
                grads,
                block_totals,
                b_row,
                tmp_bins,
                tmp_counts,
                out_hist,
                out_counts,
            )
        }
        _ => {
            let eff_nb = if meta.is_trivial {
                out_hist.len().min(out_counts.len()).min(1)
            } else {
                nb
            };
            out_hist[..eff_nb].fill(HistBin::zero());
            out_counts[..eff_nb].fill(0);
            for (b, &bt) in block_totals.iter().enumerate() {
                let b_start = b * b_row;
                let b_end = (b_start + b_row).min(leaf_rows);
                build_column_histogram_det_block_contiguous_generic(
                    column,
                    meta,
                    (row_range.start + b_start)..(row_range.start + b_end),
                    &grads[b_start..b_end],
                    bt,
                    &mut tmp_bins[..eff_nb],
                    &mut tmp_counts[..eff_nb],
                )?;
                merge_histograms(
                    &mut out_hist[..eff_nb],
                    &mut out_counts[..eff_nb],
                    &tmp_bins[..eff_nb],
                    &tmp_counts[..eff_nb],
                    KernelBackend::Auto,
                )?;
            }
            Ok(())
        }
    }
}

/// Deterministic multi-block indexed column histogram builder (`(((0 + H_0) + H_1) + ...)`),
/// providing `O(log nnz)` whole-leaf empty-sparse skip, `O(1)` per-block empty-sparse skip, and
/// stack touched-bin sparse merging (`0` heap allocations, `0`-ULP identical to calling
/// [`build_column_histogram_det_block_indexed`] + [`merge_histograms`] per block).
#[allow(clippy::too_many_arguments)]
pub fn build_column_histogram_det_multi_block_indexed(
    column: &FeatureColumn,
    meta: &FeatureColumnMeta,
    indices: &[u32],
    ordered_grads: &[GradHess],
    indices_known_sorted: Option<bool>,
    block_totals: &[HistBin],
    b_row: usize,
    tmp_bins: &mut [HistBin],
    tmp_counts: &mut [u32],
    out_hist: &mut [HistBin],
    out_counts: &mut [u32],
) -> Result<()> {
    build_column_histogram_det_multi_block_indexed_generic(
        column,
        meta,
        indices,
        ordered_grads,
        indices_known_sorted,
        block_totals,
        b_row,
        tmp_bins,
        tmp_counts,
        out_hist,
        out_counts,
    )
}

/// High-precision [`GradHessF64`] counterpart to
/// [`build_column_histogram_det_multi_block_indexed`].
#[allow(clippy::too_many_arguments)]
pub fn build_column_histogram_det_multi_block_indexed_f64(
    column: &FeatureColumn,
    meta: &FeatureColumnMeta,
    indices: &[u32],
    ordered_grads: &[GradHessF64],
    indices_known_sorted: Option<bool>,
    block_totals: &[HistBin],
    b_row: usize,
    tmp_bins: &mut [HistBin],
    tmp_counts: &mut [u32],
    out_hist: &mut [HistBin],
    out_counts: &mut [u32],
) -> Result<()> {
    build_column_histogram_det_multi_block_indexed_generic(
        column,
        meta,
        indices,
        ordered_grads,
        indices_known_sorted,
        block_totals,
        b_row,
        tmp_bins,
        tmp_counts,
        out_hist,
        out_counts,
    )
}

#[allow(clippy::too_many_arguments)]
fn build_column_histogram_det_multi_block_indexed_generic<G: GradSample>(
    column: &FeatureColumn,
    meta: &FeatureColumnMeta,
    indices: &[u32],
    ordered_grads: &[G],
    indices_known_sorted: Option<bool>,
    block_totals: &[HistBin],
    b_row: usize,
    tmp_bins: &mut [HistBin],
    tmp_counts: &mut [u32],
    out_hist: &mut [HistBin],
    out_counts: &mut [u32],
) -> Result<()> {
    const CTX: &str = "build_column_histogram_det_multi_block_indexed";
    meta.validate()?;
    if b_row == 0 {
        return Err(ArborError::InvalidData {
            context: CTX,
            reason: "b_row must be >= 1, got 0".to_string(),
        });
    }
    let leaf_rows = indices.len();
    if ordered_grads.len() != leaf_rows {
        return Err(ArborError::ShapeMismatch {
            context: CTX,
            expected: leaf_rows,
            actual: ordered_grads.len(),
        });
    }
    let expected_blocks = if leaf_rows == 0 {
        0
    } else {
        leaf_rows.div_ceil(b_row)
    };
    if block_totals.len() != expected_blocks {
        return Err(ArborError::ShapeMismatch {
            context: CTX,
            expected: expected_blocks,
            actual: block_totals.len(),
        });
    }

    let nb = usize::from(meta.num_bins);
    if !meta.is_trivial {
        if out_hist.len() < nb {
            return Err(ArborError::ShapeMismatch {
                context: CTX,
                expected: nb,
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
        if tmp_bins.len() < nb {
            return Err(ArborError::ShapeMismatch {
                context: CTX,
                expected: nb,
                actual: tmp_bins.len(),
            });
        }
        if tmp_counts.len() < nb {
            return Err(ArborError::ShapeMismatch {
                context: CTX,
                expected: nb,
                actual: tmp_counts.len(),
            });
        }
    }

    match column {
        FeatureColumn::SparseU8 {
            num_rows,
            row_indices,
            bins,
            most_freq_bin,
        } => {
            if meta.num_bins > 256 {
                return Err(ArborError::InvalidData {
                    context: CTX,
                    reason: format!(
                        "num_bins for SparseU8 must be <= 256, got {}",
                        meta.num_bins
                    ),
                });
            }
            if u16::from(*most_freq_bin) != meta.most_freq_bin {
                return Err(ArborError::InvalidData {
                    context: CTX,
                    reason: format!(
                        "SparseU8 most_freq_bin ({most_freq_bin}) != meta.most_freq_bin ({})",
                        meta.most_freq_bin
                    ),
                });
            }
            sparse_det_multi_block_indexed_impl(
                CTX,
                *num_rows,
                row_indices.as_slice(),
                bins.as_slice(),
                meta.most_freq_bin,
                meta.num_bins,
                indices,
                ordered_grads,
                indices_known_sorted,
                block_totals,
                b_row,
                tmp_bins,
                tmp_counts,
                out_hist,
                out_counts,
            )
        }
        FeatureColumn::SparseU16 {
            num_rows,
            row_indices,
            bins,
            most_freq_bin,
        } => {
            if *most_freq_bin != meta.most_freq_bin {
                return Err(ArborError::InvalidData {
                    context: CTX,
                    reason: format!(
                        "SparseU16 most_freq_bin ({most_freq_bin}) != meta.most_freq_bin ({})",
                        meta.most_freq_bin
                    ),
                });
            }
            sparse_det_multi_block_indexed_impl(
                CTX,
                *num_rows,
                row_indices.as_slice(),
                bins.as_slice(),
                meta.most_freq_bin,
                meta.num_bins,
                indices,
                ordered_grads,
                indices_known_sorted,
                block_totals,
                b_row,
                tmp_bins,
                tmp_counts,
                out_hist,
                out_counts,
            )
        }
        _ => {
            let eff_nb = if meta.is_trivial {
                out_hist.len().min(out_counts.len()).min(1)
            } else {
                nb
            };
            out_hist[..eff_nb].fill(HistBin::zero());
            out_counts[..eff_nb].fill(0);
            for (b, &bt) in block_totals.iter().enumerate() {
                let b_start = b * b_row;
                let b_end = (b_start + b_row).min(leaf_rows);
                build_column_histogram_det_block_indexed_generic(
                    column,
                    meta,
                    &indices[b_start..b_end],
                    &ordered_grads[b_start..b_end],
                    indices_known_sorted,
                    bt,
                    &mut tmp_bins[..eff_nb],
                    &mut tmp_counts[..eff_nb],
                )?;
                merge_histograms(
                    &mut out_hist[..eff_nb],
                    &mut out_counts[..eff_nb],
                    &tmp_bins[..eff_nb],
                    &tmp_counts[..eff_nb],
                    KernelBackend::Auto,
                )?;
            }
            Ok(())
        }
    }
}

/// Dispatches contiguous `BundledColumn::DenseU8` scatter to the AVX2 kernel when `resolved` is
/// [`KernelBackend::Avx2`] on `x86_64`. Returns `Ok(true)` if executed, `Ok(false)` otherwise.
#[inline]
#[allow(clippy::too_many_arguments)]
pub(crate) fn try_build_bundle_hist_dense_u8_contiguous_avx2(
    resolved: KernelBackend,
    context: &'static str,
    bins: &[u8],
    grads: &[GradHess],
    total_bins: u16,
    lut: &[u32],
    deterministic_1buf: bool,
    group_bins: &mut [HistBin],
    group_counts: &mut [u32],
) -> Result<bool> {
    #[cfg(target_arch = "x86_64")]
    if matches!(resolved, KernelBackend::Avx2 | KernelBackend::Avx512) {
        super::simd_x86::build_bundle_hist_dense_u8_contiguous_avx2(
            context,
            bins,
            grads,
            total_bins,
            lut,
            deterministic_1buf,
            group_bins,
            group_counts,
        )?;
        return Ok(true);
    }
    let _ = (
        resolved,
        context,
        bins,
        grads,
        total_bins,
        lut,
        deterministic_1buf,
        group_bins,
        group_counts,
    );
    Ok(false)
}

/// Dispatches contiguous `BundledColumn::DenseU16` scatter to the AVX2 kernel when `resolved` is
/// [`KernelBackend::Avx2`] on `x86_64`. Returns `Ok(true)` if executed, `Ok(false)` otherwise.
#[inline]
#[allow(clippy::too_many_arguments)]
pub(crate) fn try_build_bundle_hist_dense_u16_contiguous_avx2(
    resolved: KernelBackend,
    context: &'static str,
    bins: &[u16],
    grads: &[GradHess],
    total_bins: u16,
    lut: &[u32],
    group_bins: &mut [HistBin],
    group_counts: &mut [u32],
) -> Result<bool> {
    #[cfg(target_arch = "x86_64")]
    if matches!(resolved, KernelBackend::Avx2 | KernelBackend::Avx512) {
        super::simd_x86::build_bundle_hist_dense_u16_contiguous_avx2(
            context,
            bins,
            grads,
            total_bins,
            lut,
            group_bins,
            group_counts,
        )?;
        return Ok(true);
    }
    let _ = (
        resolved,
        context,
        bins,
        grads,
        total_bins,
        lut,
        group_bins,
        group_counts,
    );
    Ok(false)
}

/// Dispatches indexed `BundledColumn::DenseU8` scatter to the AVX2 kernel when `resolved` is
/// [`KernelBackend::Avx2`] on `x86_64`. Returns `Ok(true)` if executed, `Ok(false)` otherwise.
#[inline]
#[allow(clippy::too_many_arguments)]
pub(crate) fn try_build_bundle_hist_dense_u8_indexed_avx2(
    resolved: KernelBackend,
    context: &'static str,
    bins: &[u8],
    indices: &[u32],
    ordered_grads: &[GradHess],
    total_bins: u16,
    lut: &[u32],
    deterministic_1buf: bool,
    group_bins: &mut [HistBin],
    group_counts: &mut [u32],
) -> Result<bool> {
    #[cfg(target_arch = "x86_64")]
    if matches!(resolved, KernelBackend::Avx2 | KernelBackend::Avx512) {
        super::simd_x86::build_bundle_hist_dense_u8_indexed_avx2(
            context,
            bins,
            indices,
            ordered_grads,
            total_bins,
            lut,
            deterministic_1buf,
            group_bins,
            group_counts,
        )?;
        return Ok(true);
    }
    let _ = (
        resolved,
        context,
        bins,
        indices,
        ordered_grads,
        total_bins,
        lut,
        deterministic_1buf,
        group_bins,
        group_counts,
    );
    Ok(false)
}

/// Dispatches indexed `BundledColumn::DenseU16` scatter to the AVX2 kernel when `resolved` is
/// [`KernelBackend::Avx2`] on `x86_64`. Returns `Ok(true)` if executed, `Ok(false)` otherwise.
#[inline]
#[allow(clippy::too_many_arguments)]
pub(crate) fn try_build_bundle_hist_dense_u16_indexed_avx2(
    resolved: KernelBackend,
    context: &'static str,
    bins: &[u16],
    indices: &[u32],
    ordered_grads: &[GradHess],
    total_bins: u16,
    lut: &[u32],
    group_bins: &mut [HistBin],
    group_counts: &mut [u32],
) -> Result<bool> {
    #[cfg(target_arch = "x86_64")]
    if matches!(resolved, KernelBackend::Avx2 | KernelBackend::Avx512) {
        super::simd_x86::build_bundle_hist_dense_u16_indexed_avx2(
            context,
            bins,
            indices,
            ordered_grads,
            total_bins,
            lut,
            group_bins,
            group_counts,
        )?;
        return Ok(true);
    }
    let _ = (
        resolved,
        context,
        bins,
        indices,
        ordered_grads,
        total_bins,
        lut,
        group_bins,
        group_counts,
    );
    Ok(false)
}

/// Safe scalar histogram merge (`dst_hist[i] += src_hist[i]`, `dst_counts[i] += src_counts[i]`).
fn merge_histograms_scalar(
    dst_hist: &mut [HistBin],
    dst_counts: &mut [u32],
    src_hist: &[HistBin],
    src_counts: &[u32],
) -> Result<()> {
    for (idx, (&a, &b)) in dst_counts.iter().zip(src_counts.iter()).enumerate() {
        if a.checked_add(b).is_none() {
            return Err(count_overflow_error("merge_histograms", idx, a, b));
        }
    }
    for (d, &s) in dst_hist.iter_mut().zip(src_hist.iter()) {
        d.add_assign(s);
    }
    for (d, &s) in dst_counts.iter_mut().zip(src_counts.iter()) {
        *d += s;
    }
    Ok(())
}

/// In-place accumulation: `dst_hist[i] += src_hist[i]` and `dst_counts[i] += src_counts[i]`.
///
/// # Backend Dispatch Policy
/// Under [`KernelBackend::Auto`], this kernel intentionally dispatches to `AVX2` (rather than
/// `AVX-512`) on `AVX-512`-capable `x86_64` hosts: quiet-host A/B cache-hierarchy benchmarking
/// confirmed that `AVX2` matches or outperforms `AVX-512` across L2/L3 working sets and
/// multi-threaded workloads while avoiding 512-bit execution-port contention. Explicit
/// [`KernelBackend::Avx512`] remains supported and is `0`-ULP bit-identical to `Scalar` and `Avx2`.
pub fn merge_histograms(
    dst_hist: &mut [HistBin],
    dst_counts: &mut [u32],
    src_hist: &[HistBin],
    src_counts: &[u32],
    backend: KernelBackend,
) -> Result<()> {
    const CTX: &str = "merge_histograms";
    let resolved = backend.resolve()?;
    let len = dst_hist.len();
    if dst_counts.len() != len {
        return Err(ArborError::ShapeMismatch {
            context: CTX,
            expected: len,
            actual: dst_counts.len(),
        });
    }
    if src_hist.len() != len {
        return Err(ArborError::ShapeMismatch {
            context: CTX,
            expected: len,
            actual: src_hist.len(),
        });
    }
    if src_counts.len() != len {
        return Err(ArborError::ShapeMismatch {
            context: CTX,
            expected: len,
            actual: src_counts.len(),
        });
    }

    // Explicit `KernelBackend::Avx512` routes directly to AVX-512; `Auto -> Avx512` stays on
    // AVX2 by design (quiet-host Gate A confirmed AVX2 wins/ties in L2/L3 & NT).
    match (backend, resolved) {
        (_, KernelBackend::Scalar | KernelBackend::Auto) => {
            merge_histograms_scalar(dst_hist, dst_counts, src_hist, src_counts)
        }
        (KernelBackend::Avx512, KernelBackend::Avx512) => {
            #[cfg(target_arch = "x86_64")]
            {
                crate::kernels::simd_avx512::merge_histograms_avx512(
                    dst_hist, dst_counts, src_hist, src_counts,
                )
            }
            #[cfg(not(target_arch = "x86_64"))]
            {
                unreachable!("KernelBackend::resolve rejects Avx512 on non-x86_64 targets")
            }
        }
        (_, KernelBackend::Avx2 | KernelBackend::Avx512) => {
            #[cfg(target_arch = "x86_64")]
            {
                crate::kernels::simd_x86::merge_histograms_avx2(
                    dst_hist, dst_counts, src_hist, src_counts,
                )
            }
            #[cfg(not(target_arch = "x86_64"))]
            {
                unreachable!("KernelBackend::resolve rejects Avx2 on non-x86_64 targets")
            }
        }
    }
}

/// Safe scalar out-of-place guarded subtraction (`dst = parent - built`).
fn subtract_histograms_scalar(
    parent_hist: &[HistBin],
    parent_counts: &[u32],
    built_hist: &[HistBin],
    built_counts: &[u32],
    dst_hist: &mut [HistBin],
    dst_counts: &mut [u32],
) -> Result<SubtractionStatus> {
    for (idx, (&p, &b)) in parent_counts.iter().zip(built_counts.iter()).enumerate() {
        if p < b {
            return Err(count_underflow_error("subtract_histograms", idx, p, b));
        }
    }

    let mut needs_recompute = false;
    for i in 0..dst_hist.len() {
        let dc = parent_counts[i] - built_counts[i];
        dst_counts[i] = dc;
        if dc == 0 {
            dst_hist[i] = HistBin::zero();
        } else {
            let p = parent_hist[i];
            let s = built_hist[i];
            let diff = HistBin::subtract(p, s);
            dst_hist[i] = diff;
            if check_bin_cancellation(p, s, diff) {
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

/// Out-of-place guarded subtraction (`dst = parent - built`).
///
/// # Backend Dispatch Policy
/// Under [`KernelBackend::Auto`], this kernel intentionally dispatches to `AVX2` (rather than
/// `AVX-512`) on `AVX-512`-capable `x86_64` hosts: quiet-host A/B cache-hierarchy benchmarking
/// confirmed that `AVX2` avoids L2/L3 and end-to-end multi-threaded regressions observed with
/// 512-bit paths. Explicit [`KernelBackend::Avx512`] remains supported and is `0`-ULP
/// bit-identical to `Scalar` and `Avx2`.
pub fn subtract_histograms(
    parent_hist: &[HistBin],
    parent_counts: &[u32],
    built_hist: &[HistBin],
    built_counts: &[u32],
    dst_hist: &mut [HistBin],
    dst_counts: &mut [u32],
    backend: KernelBackend,
) -> Result<SubtractionStatus> {
    const CTX: &str = "subtract_histograms";
    let resolved = backend.resolve()?;
    let len = parent_hist.len();
    for actual in [
        parent_counts.len(),
        built_hist.len(),
        built_counts.len(),
        dst_hist.len(),
        dst_counts.len(),
    ] {
        if actual != len {
            return Err(ArborError::ShapeMismatch {
                context: CTX,
                expected: len,
                actual,
            });
        }
    }

    // Explicit `KernelBackend::Avx512` routes directly to AVX-512; `Auto -> Avx512` stays on
    // AVX2 by design (quiet-host Gate A confirmed AVX2 avoids L2/L3 & NT regressions).
    match (backend, resolved) {
        (_, KernelBackend::Scalar | KernelBackend::Auto) => subtract_histograms_scalar(
            parent_hist,
            parent_counts,
            built_hist,
            built_counts,
            dst_hist,
            dst_counts,
        ),
        (KernelBackend::Avx512, KernelBackend::Avx512) => {
            #[cfg(target_arch = "x86_64")]
            {
                crate::kernels::simd_avx512::subtract_histograms_avx512(
                    parent_hist,
                    parent_counts,
                    built_hist,
                    built_counts,
                    dst_hist,
                    dst_counts,
                )
            }
            #[cfg(not(target_arch = "x86_64"))]
            {
                unreachable!("KernelBackend::resolve rejects Avx512 on non-x86_64 targets")
            }
        }
        (_, KernelBackend::Avx2 | KernelBackend::Avx512) => {
            #[cfg(target_arch = "x86_64")]
            {
                crate::kernels::simd_x86::subtract_histograms_avx2(
                    parent_hist,
                    parent_counts,
                    built_hist,
                    built_counts,
                    dst_hist,
                    dst_counts,
                )
            }
            #[cfg(not(target_arch = "x86_64"))]
            {
                unreachable!("KernelBackend::resolve rejects Avx2 on non-x86_64 targets")
            }
        }
    }
}

/// Safe scalar in-place guarded subtraction (`parent_in_out -= built`).
fn subtract_histograms_in_place_scalar(
    parent_hist: &mut [HistBin],
    parent_counts: &mut [u32],
    built_hist: &[HistBin],
    built_counts: &[u32],
) -> Result<SubtractionStatus> {
    for (idx, (&p, &b)) in parent_counts.iter().zip(built_counts.iter()).enumerate() {
        if p < b {
            return Err(count_underflow_error(
                "subtract_histograms_in_place",
                idx,
                p,
                b,
            ));
        }
    }

    let mut needs_recompute = false;
    for i in 0..parent_hist.len() {
        let dc = parent_counts[i] - built_counts[i];
        parent_counts[i] = dc;
        if dc == 0 {
            parent_hist[i] = HistBin::zero();
        } else {
            let p = parent_hist[i];
            let s = built_hist[i];
            let diff = HistBin::subtract(p, s);
            parent_hist[i] = diff;
            if check_bin_cancellation(p, s, diff) {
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

/// In-place guarded subtraction (`parent_in_out -= built`, transforming parent slot into sibling slot).
///
/// # Backend Dispatch Policy
/// Under [`KernelBackend::Auto`], this kernel intentionally dispatches to `AVX2` (rather than
/// `AVX-512`) on `AVX-512`-capable `x86_64` hosts: quiet-host A/B cache-hierarchy benchmarking
/// confirmed that `AVX2` outperforms `AVX-512` on large L2/L3 slots and avoids end-to-end
/// regressions. Explicit [`KernelBackend::Avx512`] remains supported and is `0`-ULP bit-identical
/// to `Scalar` and `Avx2`.
pub fn subtract_histograms_in_place(
    parent_hist: &mut [HistBin],
    parent_counts: &mut [u32],
    built_hist: &[HistBin],
    built_counts: &[u32],
    backend: KernelBackend,
) -> Result<SubtractionStatus> {
    const CTX: &str = "subtract_histograms_in_place";
    let resolved = backend.resolve()?;
    let len = parent_hist.len();
    for actual in [parent_counts.len(), built_hist.len(), built_counts.len()] {
        if actual != len {
            return Err(ArborError::ShapeMismatch {
                context: CTX,
                expected: len,
                actual,
            });
        }
    }

    // Explicit `KernelBackend::Avx512` routes directly to AVX-512; `Auto -> Avx512` stays on
    // AVX2 by design (quiet-host Gate A confirmed AVX2 avoids L2/L3 & NT regressions).
    match (backend, resolved) {
        (_, KernelBackend::Scalar | KernelBackend::Auto) => subtract_histograms_in_place_scalar(
            parent_hist,
            parent_counts,
            built_hist,
            built_counts,
        ),
        (KernelBackend::Avx512, KernelBackend::Avx512) => {
            #[cfg(target_arch = "x86_64")]
            {
                crate::kernels::simd_avx512::subtract_histograms_in_place_avx512(
                    parent_hist,
                    parent_counts,
                    built_hist,
                    built_counts,
                )
            }
            #[cfg(not(target_arch = "x86_64"))]
            {
                unreachable!("KernelBackend::resolve rejects Avx512 on non-x86_64 targets")
            }
        }
        (_, KernelBackend::Avx2 | KernelBackend::Avx512) => {
            #[cfg(target_arch = "x86_64")]
            {
                crate::kernels::simd_x86::subtract_histograms_in_place_avx2(
                    parent_hist,
                    parent_counts,
                    built_hist,
                    built_counts,
                )
            }
            #[cfg(not(target_arch = "x86_64"))]
            {
                unreachable!("KernelBackend::resolve rejects Avx2 on non-x86_64 targets")
            }
        }
    }
}

/// Winning split candidate returned by [`scan_unconstrained_numerical_split`].
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct UnconstrainedSplitWinner {
    /// Winning split gain `(gl^2 / (hl + reg_lambda) + gr^2 / (hr + reg_lambda) - parent_gain)`.
    pub gain: f64,
    /// Winning threshold bin index `t` (`left = 0..=t`, `right = (t + 1)..k_fin`).
    pub threshold_bin: u16,
    /// Total sample count in the left child (`sum_{b <= t} counts[b]`).
    pub left_count: u32,
    /// Accumulated `(sum_grad, sum_hess)` in the left child.
    pub left_sum: HistBin,
    /// Guarded `(sum_grad, sum_hess)` in the right child.
    pub right_sum: HistBin,
}

/// Returns `true` iff a child `(sum_grad, sum_hess)` is finite, strictly positive-Hessian,
/// and meets `min_child_weight` (evaluating to `false` if any operand is `NaN`).
#[inline]
pub(crate) fn child_sum_valid(sum_grad: f64, sum_hess: f64, min_child_weight: f64) -> bool {
    sum_grad.is_finite() && sum_hess.is_finite() && sum_hess > 0.0 && sum_hess >= min_child_weight
}

/// Exact right-child histogram suffix sum over non-empty bins `right_start..k_fin`.
#[cold]
#[inline(never)]
pub(crate) fn right_sum_exact_suffix(
    hist: &[HistBin],
    counts: &[u32],
    right_start: usize,
    k_fin: usize,
) -> HistBin {
    let mut exact = HistBin::zero();
    for b in right_start..k_fin {
        if counts[b] > 0 {
            exact.add_assign(hist[b]);
        }
    }
    exact
}

/// Authoritative 100% safe scalar oracle for [`scan_unconstrained_numerical_split`] starting at
/// `start_t` (where `counts[..start_t]` are all zero).
#[inline]
#[allow(clippy::too_many_arguments)]
fn scan_unconstrained_numerical_split_scalar_from(
    hist: &[HistBin],
    counts: &[u32],
    start_t: usize,
    k_fin: usize,
    parent_sum: HistBin,
    parent_gain: f64,
    gain_threshold: f64,
    eff_min_samples: u32,
    max_left_cnt: u32,
    min_child_weight: f64,
    reg_lambda: f64,
) -> Option<UnconstrainedSplitWinner> {
    let scan_len = k_fin - 1;

    let mut best_gain = gain_threshold;
    let mut best_tb = 0u16;
    let mut best_lcnt = 0u32;
    let mut best_lsum = HistBin::zero();
    let mut best_rsum = HistBin::zero();
    let mut has_best = false;

    let mut fin_l_sum = HistBin::zero();
    let mut fin_l_cnt = 0u32;

    for t in start_t..scan_len {
        let c = counts[t];
        if c == 0 {
            continue;
        }
        fin_l_sum.add_assign(hist[t]);
        fin_l_cnt = fin_l_cnt.saturating_add(c);

        if fin_l_cnt < eff_min_samples {
            continue;
        }
        if fin_l_cnt > max_left_cnt {
            break;
        }

        let gl = fin_l_sum.sum_grad;
        let hl = fin_l_sum.sum_hess;
        if !child_sum_valid(gl, hl, min_child_weight) {
            continue;
        }

        let diff = HistBin::subtract(parent_sum, fin_l_sum);
        let right_sum = if !check_bin_cancellation(parent_sum, fin_l_sum, diff) {
            diff
        } else {
            right_sum_exact_suffix(hist, counts, t + 1, k_fin)
        };

        let gr = right_sum.sum_grad;
        let hr = right_sum.sum_hess;
        if !child_sum_valid(gr, hr, min_child_weight) {
            continue;
        }

        let dl = hl + reg_lambda;
        let dr = hr + reg_lambda;
        let g = (gl * gl) / dl + (gr * gr) / dr - parent_gain;
        if g > best_gain
            && g.is_finite()
            && ((dl >= 1.0 && dr >= 1.0) || ((-gl / dl).is_finite() && (-gr / dr).is_finite()))
        {
            best_gain = g;
            best_tb = t as u16;
            best_lcnt = fin_l_cnt;
            best_lsum = fin_l_sum;
            best_rsum = right_sum;
            has_best = true;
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

/// Scans an unconstrained numerical feature histogram `0..k_fin` (zero missing values,
/// `reg_alpha == 0.0`, no monotone, `max_delta_step`, or `path_smooth` constraints) and returns
/// the best candidate split strictly beating `gain_threshold`.
///
/// Returns `Ok(None)` when `k_fin <= 1`, `k_fin > usize::from(u16::MAX) + 1`,
/// `parent_count < 2 * min_child_samples.max(1)`, or no valid split strictly beats
/// `gain_threshold` with finite child weights and strictly positive Hessians meeting
/// `min_child_weight`.
///
/// # Errors
/// - [`ArborError::InvalidConfig`] if `backend` cannot be resolved on the current target
///   (for example, requesting [`KernelBackend::Avx2`] on a CPU without AVX2 support).
/// - [`ArborError::ShapeMismatch`] if `hist.len() < k_fin` or `counts.len() < k_fin`.
///
/// # Determinism
/// Guarantees `0`-ULP IEEE-754 bit identity across [`KernelBackend::Scalar`],
/// [`KernelBackend::Avx2`], [`KernelBackend::Avx512`], and [`KernelBackend::Auto`], using exact
/// left-to-right `(gain DESC, threshold_bin ASC)` tie-breaking and exact suffix-sum recomputation
/// whenever right-child subtraction triggers the squared-magnitude cancellation guard.
///
/// # Performance
/// Performs zero heap allocations. Fast-forwards empty prefix bins inline and evaluates short
/// remaining ranges (`scan_len - t <= 8`) or low-count leaves
/// (`parent_count < 2 * eff_min_samples + 4`) directly in the inline scalar loop with zero
/// atomic checks and zero SIMD register transitions. On `x86_64`, longer histograms dispatch to
/// single-entry AVX-512 (`_mm512_div_pd`) or AVX2 (`_mm256_div_pd`) kernels.
#[allow(clippy::too_many_arguments)]
pub fn scan_unconstrained_numerical_split(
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
    backend: KernelBackend,
) -> Result<Option<UnconstrainedSplitWinner>> {
    const CTX: &str = "scan_unconstrained_numerical_split";
    if hist.len() < k_fin {
        return Err(ArborError::ShapeMismatch {
            context: CTX,
            expected: k_fin,
            actual: hist.len(),
        });
    }
    if counts.len() < k_fin {
        return Err(ArborError::ShapeMismatch {
            context: CTX,
            expected: k_fin,
            actual: counts.len(),
        });
    }
    if k_fin <= 1 || k_fin > usize::from(u16::MAX) + 1 {
        return Ok(None);
    }

    let eff_min_samples = min_child_samples.max(1);
    let Some(max_left_cnt) = parent_count
        .checked_sub(eff_min_samples)
        .filter(|&rem| rem >= eff_min_samples)
    else {
        return Ok(None);
    };

    let scan_len = k_fin - 1;
    let counts_scan = &counts[..scan_len];
    let mut t = 0usize;
    while t < scan_len && counts_scan[t] == 0 {
        t += 1;
    }
    if t >= scan_len {
        return Ok(None);
    }

    // Inline scalar fast path: zero atomic feature checks and zero SIMD/ZMM transitions when
    // `Scalar` is requested, at most 8 candidate bins remain, or `parent_count < 2 * eff_min_samples + 4`
    // (at most 4 feasible cuts exist in the entire histogram).
    if matches!(backend, KernelBackend::Scalar)
        || scan_len - t <= 8
        || (max_left_cnt - eff_min_samples) < 4
    {
        return Ok(scan_unconstrained_numerical_split_scalar_from(
            hist,
            counts,
            t,
            k_fin,
            parent_sum,
            parent_gain,
            gain_threshold,
            eff_min_samples,
            max_left_cnt,
            min_child_weight,
            reg_lambda,
        ));
    }

    let resolved = backend.resolve()?;
    let winner = match resolved {
        KernelBackend::Scalar | KernelBackend::Auto => {
            scan_unconstrained_numerical_split_scalar_from(
                hist,
                counts,
                t,
                k_fin,
                parent_sum,
                parent_gain,
                gain_threshold,
                eff_min_samples,
                max_left_cnt,
                min_child_weight,
                reg_lambda,
            )
        }
        KernelBackend::Avx2 => {
            #[cfg(target_arch = "x86_64")]
            {
                crate::kernels::simd_x86::scan_unconstrained_numerical_split_avx2(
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
            #[cfg(not(target_arch = "x86_64"))]
            {
                unreachable!("KernelBackend::resolve rejects Avx2 on non-x86_64 targets")
            }
        }
        KernelBackend::Avx512 => {
            #[cfg(target_arch = "x86_64")]
            {
                crate::kernels::simd_avx512::scan_unconstrained_numerical_split_avx512(
                    hist,
                    counts,
                    t,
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
            #[cfg(not(target_arch = "x86_64"))]
            {
                unreachable!("KernelBackend::resolve rejects Avx512 on non-x86_64 targets")
            }
        }
    };

    Ok(winner)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::arena::{AlignedVec, HistogramPool};
    use crate::rng::Xoshiro256PlusPlus;
    use crate::types::FeatureKind;

    fn assert_hist_bit_exact(a: &[HistBin], b: &[HistBin], ctx: &str) {
        assert_eq!(a.len(), b.len(), "{ctx}: length mismatch");
        for (i, (&x, &y)) in a.iter().zip(b.iter()).enumerate() {
            assert_eq!(
                x.sum_grad.to_bits(),
                y.sum_grad.to_bits(),
                "{ctx}: sum_grad bit mismatch at bin {i}: {} vs {}",
                x.sum_grad,
                y.sum_grad
            );
            assert_eq!(
                x.sum_hess.to_bits(),
                y.sum_hess.to_bits(),
                "{ctx}: sum_hess bit mismatch at bin {i}: {} vs {}",
                x.sum_hess,
                y.sum_hess
            );
        }
    }

    fn make_diverse_grads(n: usize, seed: u64) -> Vec<GradHess> {
        let mut rng = Xoshiro256PlusPlus::from_seed(seed);
        let specials: [f32; 8] = [
            0.0,
            -0.0,
            f32::MIN_POSITIVE * 0.25, // subnormal
            -f32::MIN_POSITIVE * 0.5, // negative subnormal
            1e-6,
            -1e6,
            1e12,
            -1e12,
        ];
        (0..n)
            .map(|i| {
                if i % 37 == 0 {
                    let g = specials[i % specials.len()];
                    let h = if i % 74 == 0 {
                        f32::MIN_POSITIVE * 0.5
                    } else {
                        1.0 + (i % 5) as f32
                    };
                    GradHess::new(g, h)
                } else {
                    let g = (rng.next_f32() - 0.5) * 10.0;
                    let h = rng.next_f32() * 4.0 + 1e-4;
                    GradHess::new(g, h)
                }
            })
            .collect()
    }

    fn make_meta(num_bins: u16, most_freq_bin: u16, has_missing: bool) -> FeatureColumnMeta {
        FeatureColumnMeta {
            kind: FeatureKind::Numerical,
            num_bins,
            default_bin: 0,
            most_freq_bin,
            missing_bin: if has_missing {
                Some(num_bins - 1)
            } else {
                None
            },
            has_missing,
            is_trivial: num_bins == 1,
            sparse_rate: if num_bins == 1 { 1.0 } else { 0.5 },
        }
    }

    // M3-T02
    #[test]
    fn leaf_hist_layout_16_bin_padding_and_trivial_zero_footprint() {
        let metas = vec![
            make_meta(1, 0, false),   // Trivial -> 0 bins
            make_meta(2, 0, false),   // -> 16 padded bins
            make_meta(17, 0, true),   // -> 32 padded bins
            make_meta(1, 0, false),   // Trivial -> 0 bins
            make_meta(255, 0, true),  // -> 256 padded bins
            make_meta(256, 0, false), // -> 256 padded bins
        ];
        let layout = LeafHistLayout::from_metas(&metas).unwrap();
        assert_eq!(layout.num_features(), 6);
        assert_eq!(layout.total_padded_bins(), 16 + 32 + 256 + 256);
        assert!(layout.total_padded_bins().is_multiple_of(16));

        assert!(layout.feature_meta(0).unwrap().is_trivial);
        assert_eq!(layout.feature_meta(0).unwrap().padded_bins, 0);
        assert_eq!(layout.feature_meta(1).unwrap().slot_offset, 0);
        assert_eq!(layout.feature_meta(1).unwrap().padded_bins, 16);
        assert_eq!(layout.feature_meta(2).unwrap().slot_offset, 16);
        assert_eq!(layout.feature_meta(2).unwrap().padded_bins, 32);
        assert!(layout.feature_meta(3).unwrap().is_trivial);
        assert_eq!(layout.feature_meta(3).unwrap().padded_bins, 0);
        assert_eq!(layout.feature_meta(4).unwrap().slot_offset, 48);
        assert_eq!(layout.feature_meta(4).unwrap().padded_bins, 256);
        assert_eq!(layout.feature_meta(5).unwrap().slot_offset, 304);
        assert_eq!(layout.feature_meta(5).unwrap().padded_bins, 256);

        let mut pool = HistogramPool::try_new(2, layout.total_padded_bins()).unwrap();
        let (slot_bins, slot_counts) = pool.get_slot_and_counts(0).unwrap();
        // Verify 256B `HistBin` and 64B `u32` alignment on every non-trivial feature sub-slice.
        let base_bin_addr = slot_bins.as_ptr().addr();
        let base_cnt_addr = slot_counts.as_ptr().addr();
        assert!(base_bin_addr.is_multiple_of(64));
        assert!(base_cnt_addr.is_multiple_of(64));

        for f in 0..layout.num_features() {
            let fm = layout.feature_meta(f).unwrap();
            assert!(fm.slot_offset.is_multiple_of(16));
            let (fb, fc) = layout.slice_feature(f, slot_bins, slot_counts).unwrap();
            if fm.is_trivial {
                assert!(fb.is_empty());
                assert!(fc.is_empty());
            } else {
                assert_eq!(fb.len(), usize::from(fm.num_bins));
                assert_eq!(fc.len(), usize::from(fm.num_bins));
                // Relative offset from slot base is exact multiple of 256B (`HistBin`) and 64B (`u32`).
                assert!((fb.as_ptr().addr() - base_bin_addr).is_multiple_of(256));
                assert!((fc.as_ptr().addr() - base_cnt_addr).is_multiple_of(64));
                assert!(fb.as_ptr().addr().is_multiple_of(64));
                assert!(fc.as_ptr().addr().is_multiple_of(64));
            }
        }

        // Mutable slicing isolates non-trivial features cleanly.
        {
            let (mb, mc) = pool.get_slot_and_counts_mut(1).unwrap();
            let (tb, tc) = layout.slice_feature_mut(0, mb, mc).unwrap();
            assert!(tb.is_empty() && tc.is_empty());
            let (fb, fc) = layout.slice_feature_mut(2, mb, mc).unwrap();
            fb[16] = HistBin {
                sum_grad: 3.5,
                sum_hess: 7.0,
            };
            fc[16] = 9;
        }
        let (sb, sc) = pool.get_slot_and_counts(1).unwrap();
        let (fb, fc) = layout.slice_feature(2, sb, sc).unwrap();
        assert_eq!(fb[16].sum_grad, 3.5);
        assert_eq!(fc[16], 9);

        // All-trivial layout still reserves minimum 16 bins.
        let all_triv =
            LeafHistLayout::from_metas(&[make_meta(1, 0, false), make_meta(1, 0, false)]).unwrap();
        assert_eq!(all_triv.total_padded_bins(), 16);

        // Error cases.
        assert!(matches!(
            LeafHistLayout::from_metas(&[]),
            Err(ArborError::InvalidData { .. })
        ));
        assert!(matches!(
            layout.feature_meta(6),
            Err(ArborError::InvalidData { .. })
        ));
        assert!(matches!(
            layout.slice_feature(1, &sb[..4], sc),
            Err(ArborError::ShapeMismatch { .. })
        ));
    }

    // M3-T03
    #[test]
    fn dense_u8_contiguous_scalar_vs_avx2_zero_ulp_parity() {
        let avx2_ok = is_avx2_available();

        #[cfg(not(miri))]
        let configs: &[(u16, &[usize])] = &[
            (
                2,
                &[0, 1, 3, 4, 7, 15, 255, 256, 257, 1023, 1024, 1025, 4099],
            ),
            (
                17,
                &[0, 1, 3, 4, 7, 15, 255, 256, 257, 1023, 1024, 1025, 4099],
            ),
            (
                255,
                &[0, 1, 3, 4, 7, 15, 255, 256, 257, 1023, 1024, 1025, 4099],
            ),
            (
                256,
                &[0, 1, 3, 4, 7, 15, 255, 256, 257, 1023, 1024, 1025, 4099],
            ),
        ];
        #[cfg(miri)]
        let configs: &[(u16, &[usize])] = &[
            (2, &[0, 3, 256, 259]),
            (17, &[1, 7, 255, 261]),
            (256, &[5, 1025]),
        ];

        for &(num_bins, lengths) in configs {
            let nb = usize::from(num_bins);
            for &n in lengths {
                for heavy_dup in [false, true] {
                    let mut rng = Xoshiro256PlusPlus::from_seed(
                        0xC001_0000
                            ^ (n as u64)
                            ^ (u64::from(num_bins) << 20)
                            ^ u64::from(heavy_dup),
                    );
                    let bins: Vec<u8> = (0..n)
                        .map(|_| {
                            if heavy_dup && rng.next_usize_below(10) < 9 {
                                0u8
                            } else {
                                rng.next_usize_below(nb) as u8
                            }
                        })
                        .collect();
                    let grads = make_diverse_grads(n, 0xD00D_0000 ^ (n as u64));

                    let mut h_scalar = vec![
                        HistBin {
                            sum_grad: 99.0,
                            sum_hess: 99.0
                        };
                        nb
                    ];
                    let mut c_scalar = vec![77u32; nb];
                    build_histogram_dense_u8_contiguous(
                        &bins,
                        &grads,
                        num_bins,
                        &mut h_scalar,
                        &mut c_scalar,
                        KernelBackend::Scalar,
                    )
                    .unwrap();

                    // Verify total sample count conservation.
                    assert_eq!(c_scalar.iter().copied().sum::<u32>() as usize, n);

                    let mut h_auto = vec![HistBin::zero(); nb];
                    let mut c_auto = vec![0u32; nb];
                    build_histogram_dense_u8_contiguous(
                        &bins,
                        &grads,
                        num_bins,
                        &mut h_auto,
                        &mut c_auto,
                        KernelBackend::Auto,
                    )
                    .unwrap();
                    assert_hist_bit_exact(&h_scalar, &h_auto, "contiguous Auto vs Scalar");
                    assert_eq!(c_scalar, c_auto);

                    if avx2_ok {
                        let mut h_avx2 = vec![
                            HistBin {
                                sum_grad: -1.0,
                                sum_hess: -1.0
                            };
                            nb
                        ];
                        let mut c_avx2 = vec![55u32; nb];
                        build_histogram_dense_u8_contiguous(
                            &bins,
                            &grads,
                            num_bins,
                            &mut h_avx2,
                            &mut c_avx2,
                            KernelBackend::Avx2,
                        )
                        .unwrap();
                        assert_hist_bit_exact(
                            &h_scalar,
                            &h_avx2,
                            &format!(
                                "contiguous Avx2 vs Scalar nb={num_bins} n={n} dup={heavy_dup}"
                            ),
                        );
                        assert_eq!(c_scalar, c_avx2);
                    } else {
                        let mut h_avx2 = vec![HistBin::zero(); nb];
                        let mut c_avx2 = vec![0u32; nb];
                        assert!(matches!(
                            build_histogram_dense_u8_contiguous(
                                &bins,
                                &grads,
                                num_bins,
                                &mut h_avx2,
                                &mut c_avx2,
                                KernelBackend::Avx2,
                            ),
                            Err(ArborError::InvalidConfig { .. })
                        ));
                    }
                }
            }
        }
    }

    // M3-T04
    #[test]
    fn dense_u8_indexed_scalar_vs_avx2_zero_ulp_parity_and_parallel_gather() {
        let avx2_ok = is_avx2_available();

        #[cfg(not(miri))]
        let n_rows = 4500usize;
        #[cfg(miri)]
        let n_rows = 1100usize;

        #[cfg(not(miri))]
        let configs: &[(u16, &[usize])] = &[
            (2, &[0, 1, 3, 4, 7, 15, 255, 256, 257, 1025, 4101]),
            (17, &[1, 4, 7, 255, 256, 261, 1024, 4101]),
            (255, &[3, 255, 1023, 1024, 1025]),
            (256, &[1, 3, 15, 1023, 1024, 1025, 4101]),
        ];
        #[cfg(miri)]
        let configs: &[(u16, &[usize])] = &[(17, &[0, 1, 7, 261]), (256, &[3, 1025])];

        let source_grads = make_diverse_grads(n_rows, 0xFACE_B00C);
        let mut rng = Xoshiro256PlusPlus::from_seed(0x5EED_1234);

        for &(num_bins, lengths) in configs {
            let nb = usize::from(num_bins);
            let bins: Vec<u8> = (0..n_rows)
                .map(|_| rng.next_usize_below(nb) as u8)
                .collect();

            for &k in lengths {
                // Mode 0: sorted unique; Mode 1: shuffled; Mode 2: bagged duplicates.
                for mode in 0..3 {
                    let mut indices: Vec<u32> = match mode {
                        0 => (0..k).map(|i| ((i * n_rows) / k.max(1)) as u32).collect(),
                        1 => {
                            let mut v: Vec<u32> = (0..k).map(|i| (i % n_rows) as u32).collect();
                            for i in (1..v.len()).rev() {
                                let j = rng.next_usize_below(i + 1);
                                v.swap(i, j);
                            }
                            v
                        }
                        _ => (0..k)
                            .map(|_| rng.next_usize_below(n_rows.min(64)) as u32)
                            .collect(),
                    };
                    if mode == 0 {
                        indices.sort_unstable();
                    }
                    let ordered_grads: Vec<GradHess> =
                        indices.iter().map(|&r| source_grads[r as usize]).collect();

                    let mut h_scalar = vec![HistBin::zero(); nb];
                    let mut c_scalar = vec![0u32; nb];
                    build_histogram_dense_u8_indexed(
                        &bins,
                        &indices,
                        &ordered_grads,
                        num_bins,
                        &mut h_scalar,
                        &mut c_scalar,
                        KernelBackend::Scalar,
                    )
                    .unwrap();
                    assert_eq!(c_scalar.iter().copied().sum::<u32>() as usize, k);

                    if avx2_ok {
                        let mut h_avx2 = vec![HistBin::zero(); nb];
                        let mut c_avx2 = vec![0u32; nb];
                        build_histogram_dense_u8_indexed(
                            &bins,
                            &indices,
                            &ordered_grads,
                            num_bins,
                            &mut h_avx2,
                            &mut c_avx2,
                            KernelBackend::Avx2,
                        )
                        .unwrap();
                        assert_hist_bit_exact(
                            &h_scalar,
                            &h_avx2,
                            &format!("indexed Avx2 vs Scalar nb={num_bins} k={k} mode={mode}"),
                        );
                        assert_eq!(c_scalar, c_avx2);
                    }
                }
            }
        }

        // Verify gather_ordered_grads 1T vs multi-thread parity and earliest OOB detection.
        #[cfg(not(miri))]
        let gather_n = 10_000usize;
        #[cfg(miri)]
        let gather_n = 64usize;

        let src = make_diverse_grads(gather_n, 0x1122_3344);
        let idx_ok: Vec<u32> = (0..gather_n).rev().map(|i| i as u32).collect();
        let pool1 = ThreadPool::new(1).unwrap();
        let pool4 = ThreadPool::new(if cfg!(miri) { 2 } else { 4 }).unwrap();
        let mut buf1 = OrderedGradBuf::try_new(gather_n).unwrap();
        let mut buf4 = OrderedGradBuf::try_new(gather_n).unwrap();
        let g1 = gather_ordered_grads(&mut buf1, &src, &idx_ok, &pool1)
            .unwrap()
            .to_vec();
        let g4 = gather_ordered_grads(&mut buf4, &src, &idx_ok, &pool4)
            .unwrap()
            .to_vec();
        assert_eq!(g1, g4);

        let mut idx_bad = idx_ok;
        let bad_early = gather_n / 3;
        let bad_late = (2 * gather_n) / 3;
        idx_bad[bad_early] = (gather_n + 5) as u32;
        idx_bad[bad_late] = (gather_n + 99) as u32;
        let err1 = gather_ordered_grads(&mut buf1, &src, &idx_bad, &pool1).unwrap_err();
        let err4 = gather_ordered_grads(&mut buf4, &src, &idx_bad, &pool4).unwrap_err();
        assert_eq!(err1, err4);
        assert!(err1.to_string().contains(&format!("{}", gather_n + 5)));
    }

    // M3-T05
    #[test]
    fn sparse_u8_and_u16_contiguous_indexed_and_cancellation_fallback() {
        #[cfg(not(miri))]
        const N: usize = 2048;
        #[cfg(miri)]
        const N: usize = 128;

        // Well-conditioned gradients for exact <1e-12 subtraction parity; extreme 1e12 outlier
        // cancellation fallback is explicitly verified in sub-test (c) below.
        let mut rng = Xoshiro256PlusPlus::from_seed(0x59A5_E001);
        let grads: Vec<GradHess> = (0..N)
            .map(|_| GradHess::new((rng.next_f32() - 0.5) * 10.0, rng.next_f32() * 4.0 + 0.1))
            .collect();

        // Helper: exact dense oracle on `u16` bins.
        let dense_oracle = |dense_bins: &[u16], nb: usize, indices: &[u32], ograds: &[GradHess]| {
            let mut h = vec![HistBin::zero(); nb];
            let mut c = vec![0u32; nb];
            for (&rid, &gh) in indices.iter().zip(ograds.iter()) {
                let b = usize::from(dense_bins[rid as usize]);
                h[b].accumulate(gh);
                c[b] += 1;
            }
            (h, c)
        };

        let check_hist_close = |got: &[HistBin], exp: &[HistBin], mfb: usize, mfb_cnt: u32| {
            for b in 0..got.len() {
                if b == mfb {
                    if mfb_cnt == 0 {
                        assert_eq!(got[b].sum_grad.to_bits(), 0.0f64.to_bits());
                        assert_eq!(got[b].sum_hess.to_bits(), 0.0f64.to_bits());
                    } else {
                        let g_tol = 1e-12 * exp[b].sum_grad.abs().max(1.0);
                        let h_tol = 1e-12 * exp[b].sum_hess.abs().max(1.0);
                        assert!(
                            (got[b].sum_grad - exp[b].sum_grad).abs() <= g_tol,
                            "mfb grad mismatch: got={}, exp={}",
                            got[b].sum_grad,
                            exp[b].sum_grad
                        );
                        assert!(
                            (got[b].sum_hess - exp[b].sum_hess).abs() <= h_tol,
                            "mfb hess mismatch: got={}, exp={}",
                            got[b].sum_hess,
                            exp[b].sum_hess
                        );
                    }
                } else {
                    assert_eq!(got[b].sum_grad.to_bits(), exp[b].sum_grad.to_bits());
                    assert_eq!(got[b].sum_hess.to_bits(), exp[b].sum_hess.to_bits());
                }
            }
        };

        // 1. SparseU8 (mfb = 3, num_bins = 12, non-mfb only in rows divisible by 37 or in [N/2..N/2+8]).
        let num_bins_u8 = 12u16;
        let mfb_u8 = 3u8;
        let mut dense_u8 = vec![u16::from(mfb_u8); N];
        let mut r_idx8 = AlignedVec::<u32, 64>::new();
        let mut b_val8 = AlignedVec::<u8, 64>::new();
        for (r, slot) in dense_u8.iter_mut().enumerate() {
            // Keep [10..26] completely empty of non-mfb entries for `lo == hi` test!
            if (10..26).contains(&r) {
                continue;
            }
            if r % 37 == 0 || (N / 2..N / 2 + 8).contains(&r) {
                let mut bin = ((r * 5 + 1) % usize::from(num_bins_u8)) as u8;
                if bin == mfb_u8 {
                    bin = (bin + 1) % (num_bins_u8 as u8);
                }
                *slot = u16::from(bin);
                r_idx8.try_push(r as u32).unwrap();
                b_val8.try_push(bin).unwrap();
            }
        }
        let col_u8 =
            FeatureColumn::try_new_sparse_u8(N, num_bins_u8, r_idx8, b_val8, mfb_u8).unwrap();
        let meta_u8 = make_meta(num_bins_u8, u16::from(mfb_u8), false);

        // 2. SparseU16 (num_bins = 300 > 256, mfb = 200).
        let num_bins_u16 = 300u16;
        let mfb_u16 = 200u16;
        let mut dense_u16 = vec![mfb_u16; N];
        let mut r_idx16 = AlignedVec::<u32, 64>::new();
        let mut b_val16 = AlignedVec::<u16, 64>::new();
        for (r, slot) in dense_u16.iter_mut().enumerate() {
            if (10..26).contains(&r) {
                continue;
            }
            if r % 23 == 0 {
                let mut bin = ((r * 13 + 7) % usize::from(num_bins_u16)) as u16;
                if bin == mfb_u16 {
                    bin = 299;
                }
                *slot = bin;
                r_idx16.try_push(r as u32).unwrap();
                b_val16.try_push(bin).unwrap();
            }
        }
        let col_u16 =
            FeatureColumn::try_new_sparse_u16(N, num_bins_u16, r_idx16, b_val16, mfb_u16).unwrap();
        let meta_u16 = make_meta(num_bins_u16, mfb_u16, false);

        let sum_grads = |gs: &[GradHess]| {
            let mut tot = HistBin::zero();
            for &g in gs {
                tot.accumulate(g);
            }
            tot
        };

        for (col, meta, dense) in [
            (&col_u8, &meta_u8, &dense_u8),
            (&col_u16, &meta_u16, &dense_u16),
        ] {
            let nb = usize::from(meta.num_bins);
            let mfb = usize::from(meta.most_freq_bin);

            // (a) Contiguous full range + subrange + `lo == hi` range + all-non-mfb (`mfb_count == 0`).
            for range in [0..N, 10..26, (N / 2)..(N / 2 + 8), 5..5] {
                let sub_grads = &grads[range.clone()];
                let leaf_total = sum_grads(sub_grads);
                let mut h = vec![HistBin::zero(); nb];
                let mut c = vec![0u32; nb];
                build_column_histogram_contiguous(
                    col,
                    meta,
                    range.clone(),
                    sub_grads,
                    leaf_total,
                    &mut h,
                    &mut c,
                    KernelBackend::Auto,
                )
                .unwrap();
                let idxs: Vec<u32> = range.map(|r| r as u32).collect();
                let (exp_h, exp_c) = dense_oracle(dense, nb, &idxs, sub_grads);
                assert_eq!(c, exp_c);
                check_hist_close(&h, &exp_h, mfb, exp_c[mfb]);
            }

            // (b) Indexed: (1) `lo == hi`, (2) galloping `m*16 < k`, (3) two-pointer `m*16 >= k`,
            //     (4) unsorted shuffled, (5) sorted bagged duplicates, (6) all-non-mfb (`mfb_count == 0`).
            let lo_eq_hi: Vec<u32> = (10..26).map(|r| r as u32).collect();
            let full_sorted: Vec<u32> = (0..N as u32).collect();
            let dense_sub: Vec<u32> = (0..N as u32)
                .filter(|r| r % 23 == 0 || r % 37 == 0)
                .collect();
            let mut shuffled: Vec<u32> = (0..N as u32).step_by(3).collect();
            shuffled.reverse();
            let mut bagged: Vec<u32> = vec![0, 0, 10, 23, 23, 37, 37, 37, (N - 1) as u32];
            bagged.sort_unstable();
            let all_non_mfb: Vec<u32> = (N / 2..N / 2 + 8).map(|r| r as u32).collect();

            for (case_name, idxs, known_sorted) in [
                ("lo==hi", lo_eq_hi, Some(true)),
                ("gallop", full_sorted, Some(true)),
                ("two_ptr", dense_sub, None),
                ("unsorted", shuffled, None),
                ("bagged_sorted", bagged, Some(true)),
                ("all_non_mfb", all_non_mfb, Some(true)),
            ] {
                let ograds: Vec<GradHess> = idxs.iter().map(|&r| grads[r as usize]).collect();
                let leaf_total = sum_grads(&ograds);
                let mut h = vec![HistBin::zero(); nb];
                let mut c = vec![0u32; nb];
                build_column_histogram_indexed(
                    col,
                    meta,
                    &idxs,
                    &ograds,
                    known_sorted,
                    leaf_total,
                    &mut h,
                    &mut c,
                    KernelBackend::Auto,
                )
                .unwrap();
                let (exp_h, exp_c) = dense_oracle(dense, nb, &idxs, &ograds);
                assert_eq!(c, exp_c, "count mismatch on sparse case {case_name}");
                check_hist_close(&h, &exp_h, mfb, exp_c[mfb]);
            }
        }

        // (c) Sparse `most_freq_bin` cancellation fallback: non-mfb row has weight `1e12`,
        //     mfb rows have weight `1.0` -> triggers exact recomputation over omitted mfb rows!
        let mut extreme_grads = vec![GradHess::new(1.5, 1.0); N];
        extreme_grads[0] = GradHess::new(1e12, 1e12);
        let leaf_total = sum_grads(&extreme_grads);
        let nb = usize::from(num_bins_u8);
        let mfb = usize::from(mfb_u8);

        let mut h_contig = vec![HistBin::zero(); nb];
        let mut c_contig = vec![0u32; nb];
        build_histogram_sparse_contiguous(
            &col_u8,
            num_bins_u8,
            0..N,
            &extreme_grads,
            leaf_total,
            &mut h_contig,
            &mut c_contig,
        )
        .unwrap();

        let all_idx: Vec<u32> = (0..N as u32).collect();
        let mut h_idx = vec![HistBin::zero(); nb];
        let mut c_idx = vec![0u32; nb];
        build_histogram_sparse_indexed(
            &col_u8,
            num_bins_u8,
            &all_idx,
            &extreme_grads,
            Some(true),
            leaf_total,
            &mut h_idx,
            &mut c_idx,
        )
        .unwrap();

        let (exp_h, exp_c) = dense_oracle(&dense_u8, nb, &all_idx, &extreme_grads);
        assert_eq!(c_contig, exp_c);
        assert_eq!(c_idx, exp_c);
        // Exact recomputation recovers full precision (0 ULP vs direct dense sum)!
        assert_eq!(
            h_contig[mfb].sum_grad.to_bits(),
            exp_h[mfb].sum_grad.to_bits()
        );
        assert_eq!(
            h_contig[mfb].sum_hess.to_bits(),
            exp_h[mfb].sum_hess.to_bits()
        );
        assert_eq!(h_idx[mfb].sum_grad.to_bits(), exp_h[mfb].sum_grad.to_bits());
        assert_eq!(h_idx[mfb].sum_hess.to_bits(), exp_h[mfb].sum_hess.to_bits());

        // (d) Unified dispatcher for Trivial column (both empty slice and 1-bin slice).
        let triv_col = FeatureColumn::try_new_trivial(N).unwrap();
        let triv_meta = make_meta(1, 0, false);
        build_column_histogram_contiguous(
            &triv_col,
            &triv_meta,
            0..N,
            &grads,
            sum_grads(&grads),
            &mut [],
            &mut [],
            KernelBackend::Auto,
        )
        .unwrap();
        let mut th = [HistBin::zero(); 1];
        let mut tc = [0u32; 1];
        build_column_histogram_indexed(
            &triv_col,
            &triv_meta,
            &[0, 5, 9],
            &grads[0..3],
            Some(true),
            sum_grads(&grads[0..3]),
            &mut th,
            &mut tc,
            KernelBackend::Auto,
        )
        .unwrap();
        assert_eq!(tc[0], 3);
        assert_eq!(th[0], sum_grads(&grads[0..3]));
    }

    // M3-T06
    #[test]
    fn oob_indices_and_corrupted_bins_rejected_in_scalar_and_avx2() {
        let mut backends = vec![KernelBackend::Scalar];
        if is_avx2_available() {
            backends.push(KernelBackend::Avx2);
        }

        for backend in backends {
            // Test both Case B (small leaf, n=11) and Case A (4-buffer fast path, n=261),
            // placing corruption in a 4-row chunk AND in the 0..3 tail.
            for (n, bad_pos) in [(11usize, 5usize), (11, 10), (261, 100), (261, 260)] {
                let mut bins = vec![0u8; n];
                bins[bad_pos] = 17; // >= num_bins (17)
                let grads = vec![GradHess::new(1.0, 1.0); n];
                let mut h = vec![HistBin::zero(); 17];
                let mut c = vec![0u32; 17];

                assert!(matches!(
                    build_histogram_dense_u8_contiguous(&bins, &grads, 17, &mut h, &mut c, backend),
                    Err(ArborError::InvalidData { .. })
                ));

                // Corrupted bin on indexed path.
                let idxs: Vec<u32> = (0..n as u32).collect();
                assert!(matches!(
                    build_histogram_dense_u8_indexed(
                        &bins, &idxs, &grads, 17, &mut h, &mut c, backend
                    ),
                    Err(ArborError::InvalidData { .. })
                ));

                // Out-of-bounds row index on indexed path.
                let valid_bins = vec![1u8; n];
                let mut bad_idxs: Vec<u32> = (0..n as u32).collect();
                bad_idxs[bad_pos] = n as u32;
                assert!(matches!(
                    build_histogram_dense_u8_indexed(
                        &valid_bins,
                        &bad_idxs,
                        &grads,
                        17,
                        &mut h,
                        &mut c,
                        backend
                    ),
                    Err(ArborError::InvalidData { .. })
                ));
            }
        }

        // Sparse OOB index rejection (both sorted and unsorted).
        let col = FeatureColumn::try_new_sparse_u8(10, 8, AlignedVec::new(), AlignedVec::new(), 0)
            .unwrap();
        let grads = vec![GradHess::new(1.0, 1.0); 3];
        let mut h = vec![HistBin::zero(); 8];
        let mut c = vec![0u32; 8];
        assert!(matches!(
            build_histogram_sparse_indexed(
                &col,
                8,
                &[0, 5, 10],
                &grads,
                Some(true),
                HistBin::zero(),
                &mut h,
                &mut c,
            ),
            Err(ArborError::InvalidData { .. })
        ));
        assert!(matches!(
            build_histogram_sparse_indexed(
                &col,
                8,
                &[5, 10, 0],
                &grads,
                None,
                HistBin::zero(),
                &mut h,
                &mut c,
            ),
            Err(ArborError::InvalidData { .. })
        ));
    }

    // M3-T07
    #[test]
    fn merge_and_subtract_scalar_vs_avx2_zero_ulp_parity() {
        let avx2_ok = is_avx2_available();

        #[cfg(not(miri))]
        let lengths = [0usize, 1, 2, 3, 7, 8, 9, 15, 16, 17, 255, 256, 1031];
        #[cfg(miri)]
        let lengths = [0usize, 1, 2, 3, 7, 8, 9, 15, 16, 17];

        for len in lengths {
            let mut rng = Xoshiro256PlusPlus::from_seed(0xABCD_0000 ^ (len as u64));
            let mut parent_h = Vec::with_capacity(len);
            let mut built_h = Vec::with_capacity(len);
            let mut parent_c = Vec::with_capacity(len);
            let mut built_c = Vec::with_capacity(len);

            for i in 0..len {
                let bc = rng.next_usize_below(50) as u32;
                let extra = if i % 5 == 0 {
                    0
                } else {
                    1 + rng.next_usize_below(50) as u32
                };
                let bh = HistBin {
                    sum_grad: (rng.next_f64() - 0.5) * 20.0,
                    sum_hess: (bc as f64) * 1.25 + 0.1,
                };
                let rh = HistBin {
                    sum_grad: (rng.next_f64() - 0.5) * 20.0,
                    sum_hess: (extra as f64) * 1.25 + if extra > 0 { 0.1 } else { 0.0 },
                };
                let mut ph = bh;
                ph.add_assign(rh);
                parent_h.push(ph);
                built_h.push(bh);
                parent_c.push(bc + extra);
                built_c.push(bc);
            }

            // 1. merge_histograms parity
            let mut m_hs = parent_h.clone();
            let mut m_cs = parent_c.clone();
            merge_histograms(
                &mut m_hs,
                &mut m_cs,
                &built_h,
                &built_c,
                KernelBackend::Scalar,
            )
            .unwrap();

            if avx2_ok {
                let mut m_ha = parent_h.clone();
                let mut m_ca = parent_c.clone();
                merge_histograms(
                    &mut m_ha,
                    &mut m_ca,
                    &built_h,
                    &built_c,
                    KernelBackend::Avx2,
                )
                .unwrap();
                assert_hist_bit_exact(&m_hs, &m_ha, &format!("merge len={len}"));
                assert_eq!(m_cs, m_ca);
            }

            // 2. out-of-place subtract_histograms parity
            let mut d_hs = vec![
                HistBin {
                    sum_grad: 9.0,
                    sum_hess: 9.0
                };
                len
            ];
            let mut d_cs = vec![99u32; len];
            let st_s = subtract_histograms(
                &parent_h,
                &parent_c,
                &built_h,
                &built_c,
                &mut d_hs,
                &mut d_cs,
                KernelBackend::Scalar,
            )
            .unwrap();

            // 3. in-place subtract_histograms_in_place matches out-of-place bit-for-bit
            let mut ip_hs = parent_h.clone();
            let mut ip_cs = parent_c.clone();
            let st_ips = subtract_histograms_in_place(
                &mut ip_hs,
                &mut ip_cs,
                &built_h,
                &built_c,
                KernelBackend::Scalar,
            )
            .unwrap();
            assert_eq!(st_s, st_ips);
            assert_hist_bit_exact(&d_hs, &ip_hs, &format!("scalar oop vs ip len={len}"));
            assert_eq!(d_cs, ip_cs);

            if avx2_ok {
                let mut d_ha = vec![
                    HistBin {
                        sum_grad: -9.0,
                        sum_hess: -9.0
                    };
                    len
                ];
                let mut d_ca = vec![88u32; len];
                let st_a = subtract_histograms(
                    &parent_h,
                    &parent_c,
                    &built_h,
                    &built_c,
                    &mut d_ha,
                    &mut d_ca,
                    KernelBackend::Avx2,
                )
                .unwrap();
                assert_eq!(st_s, st_a);
                assert_hist_bit_exact(&d_hs, &d_ha, &format!("subtract oop len={len}"));
                assert_eq!(d_cs, d_ca);

                let mut ip_ha = parent_h.clone();
                let mut ip_ca = parent_c.clone();
                let st_ipa = subtract_histograms_in_place(
                    &mut ip_ha,
                    &mut ip_ca,
                    &built_h,
                    &built_c,
                    KernelBackend::Avx2,
                )
                .unwrap();
                assert_eq!(st_s, st_ipa);
                assert_hist_bit_exact(&d_hs, &ip_ha, &format!("subtract ip len={len}"));
                assert_eq!(d_cs, ip_ca);
            }
        }

        // Verify count overflow (merge) and count underflow (subtract) rejected cleanly on both backends.
        let mut backends = vec![KernelBackend::Scalar];
        if avx2_ok {
            backends.push(KernelBackend::Avx2);
        }
        for backend in backends {
            for bad_idx in [3usize, 10usize] {
                let len = 11usize;
                let mut dst_h = vec![HistBin::zero(); len];
                let mut dst_c = vec![0u32; len];
                dst_c[bad_idx] = u32::MAX;
                let src_h = vec![HistBin::zero(); len];
                let mut src_c = vec![0u32; len];
                src_c[bad_idx] = 1;
                assert!(matches!(
                    merge_histograms(&mut dst_h, &mut dst_c, &src_h, &src_c, backend),
                    Err(ArborError::InvalidData { .. })
                ));

                let mut pc = vec![5u32; len];
                let mut bc = vec![5u32; len];
                pc[bad_idx] = 4;
                bc[bad_idx] = 5;
                let ph = vec![HistBin::zero(); len];
                let bh = vec![HistBin::zero(); len];
                let mut dh = vec![HistBin::zero(); len];
                let mut dc = vec![0u32; len];
                assert!(matches!(
                    subtract_histograms(&ph, &pc, &bh, &bc, &mut dh, &mut dc, backend),
                    Err(ArborError::InvalidData { .. })
                ));
                let mut ph_ip = ph;
                assert!(matches!(
                    subtract_histograms_in_place(&mut ph_ip, &mut pc, &bh, &bc, backend),
                    Err(ArborError::InvalidData { .. })
                ));
            }
        }
    }

    // M3-T08
    #[test]
    fn subtract_eliminates_empty_bin_ulp_ghosts_to_exact_zero() {
        let mut backends = vec![KernelBackend::Scalar];
        if is_avx2_available() {
            backends.push(KernelBackend::Avx2);
        }

        // Include both paired bins (indices 0, 1) and odd tail bin (index 2).
        let parent_h = [
            HistBin {
                sum_grad: 10.0 + 1e-13,
                sum_hess: 50.0 - 1e-13,
            },
            HistBin {
                sum_grad: -3.0,
                sum_hess: 20.0,
            },
            HistBin {
                sum_grad: -7.0 - 1e-13,
                sum_hess: 50.0 + 1e-13,
            },
        ];
        let parent_c = [50u32, 20, 50];
        let built_h = [
            HistBin {
                sum_grad: 10.0,
                sum_hess: 50.0,
            },
            HistBin {
                sum_grad: -1.0,
                sum_hess: 10.0,
            },
            HistBin {
                sum_grad: -7.0,
                sum_hess: 50.0,
            },
        ];
        let built_c = [50u32, 10, 50];

        for backend in backends {
            let mut dst_h = [HistBin {
                sum_grad: 1.0,
                sum_hess: 1.0,
            }; 3];
            let mut dst_c = [1u32; 3];
            let st = subtract_histograms(
                &parent_h, &parent_c, &built_h, &built_c, &mut dst_h, &mut dst_c, backend,
            )
            .unwrap();
            assert_eq!(st, SubtractionStatus::Exact);
            assert_eq!(dst_c, [0, 10, 0]);
            for empty_bin in [0usize, 2] {
                assert_eq!(dst_h[empty_bin].sum_grad.to_bits(), 0.0f64.to_bits());
                assert_eq!(dst_h[empty_bin].sum_hess.to_bits(), 0.0f64.to_bits());
            }

            let mut ip_h = parent_h;
            let mut ip_c = parent_c;
            let st_ip =
                subtract_histograms_in_place(&mut ip_h, &mut ip_c, &built_h, &built_c, backend)
                    .unwrap();
            assert_eq!(st_ip, SubtractionStatus::Exact);
            assert_eq!(ip_c, [0, 10, 0]);
            for empty_bin in [0usize, 2] {
                assert_eq!(ip_h[empty_bin].sum_grad.to_bits(), 0.0f64.to_bits());
                assert_eq!(ip_h[empty_bin].sum_hess.to_bits(), 0.0f64.to_bits());
            }
        }
    }

    // M3-T09
    #[test]
    fn cancellation_guard_trigger_matrix_and_zero_mean_safety() {
        let mut backends = vec![KernelBackend::Scalar];
        if is_avx2_available() {
            backends.push(KernelBackend::Avx2);
        }

        struct CancelCase {
            name: &'static str,
            ph: [HistBin; 3],
            pc: [u32; 3],
            bh: [HistBin; 3],
            bc: [u32; 3],
            expected: SubtractionStatus,
        }

        let cases = [
            // (a) Negative dh < 0.0 on non-empty bin (dc > 0) -> NeedsRecompute
            CancelCase {
                name: "negative_hess",
                ph: [
                    HistBin {
                        sum_grad: 1.0,
                        sum_hess: 10.0,
                    },
                    HistBin {
                        sum_grad: 0.0,
                        sum_hess: 5.0,
                    },
                    HistBin {
                        sum_grad: 2.0,
                        sum_hess: 20.0,
                    },
                ],
                pc: [10, 10, 10],
                bh: [
                    HistBin {
                        sum_grad: 0.5,
                        sum_hess: 10.001,
                    },
                    HistBin {
                        sum_grad: 0.0,
                        sum_hess: 2.0,
                    },
                    HistBin {
                        sum_grad: 1.0,
                        sum_hess: 10.0,
                    },
                ],
                bc: [5, 5, 5],
                expected: SubtractionStatus::NeedsRecompute,
            },
            // (b) 10 rows with weight 1e12 in built vs 100 rows with weight 1.0 in sub -> H_P / dh > 2^20
            CancelCase {
                name: "hess_cancellation_2p20",
                ph: [
                    HistBin {
                        sum_grad: 5.0,
                        sum_hess: 50.0,
                    },
                    HistBin {
                        sum_grad: 0.0,
                        sum_hess: 10.0 * 1e12 + 100.0,
                    },
                    HistBin {
                        sum_grad: 1.0,
                        sum_hess: 10.0,
                    },
                ],
                pc: [50, 110, 10],
                bh: [
                    HistBin {
                        sum_grad: 2.0,
                        sum_hess: 25.0,
                    },
                    HistBin {
                        sum_grad: 0.0,
                        sum_hess: 10.0 * 1e12,
                    },
                    HistBin {
                        sum_grad: 0.5,
                        sum_hess: 5.0,
                    },
                ],
                bc: [25, 10, 5],
                expected: SubtractionStatus::NeedsRecompute,
            },
            // (c) Uniform weights 1.0 with built outlier gradient 1e12 vs sub gradient 1.0 (in odd tail!)
            CancelCase {
                name: "outlier_grad_cancellation_tail",
                ph: [
                    HistBin {
                        sum_grad: 2.0,
                        sum_hess: 20.0,
                    },
                    HistBin {
                        sum_grad: 3.0,
                        sum_hess: 30.0,
                    },
                    HistBin {
                        sum_grad: 1e12 + 1.0,
                        sum_hess: 100.0,
                    },
                ],
                pc: [20, 30, 100],
                bh: [
                    HistBin {
                        sum_grad: 1.0,
                        sum_hess: 10.0,
                    },
                    HistBin {
                        sum_grad: 1.5,
                        sum_hess: 15.0,
                    },
                    HistBin {
                        sum_grad: 1e12,
                        sum_hess: 50.0,
                    },
                ],
                bc: [10, 15, 50],
                expected: SubtractionStatus::NeedsRecompute,
            },
            // (d) Normal zero-mean balanced bin (G_B = 5.0, dg = 0.0, dh = 25.0) + zero-weight bin -> Exact!
            CancelCase {
                name: "zero_mean_balanced_and_zero_weight",
                ph: [
                    HistBin {
                        sum_grad: 5.0,
                        sum_hess: 50.0,
                    },
                    HistBin {
                        sum_grad: 0.0,
                        sum_hess: 0.0,
                    },
                    HistBin {
                        sum_grad: -10.0,
                        sum_hess: 40.0,
                    },
                ],
                pc: [50, 10, 40],
                bh: [
                    HistBin {
                        sum_grad: 5.0,
                        sum_hess: 25.0,
                    },
                    HistBin {
                        sum_grad: 0.0,
                        sum_hess: 0.0,
                    },
                    HistBin {
                        sum_grad: -10.0,
                        sum_hess: 20.0,
                    },
                ],
                bc: [25, 5, 20],
                expected: SubtractionStatus::Exact,
            },
        ];

        for c in &cases {
            for &backend in &backends {
                let mut dh = [HistBin::zero(); 3];
                let mut dc = [0u32; 3];
                let got =
                    subtract_histograms(&c.ph, &c.pc, &c.bh, &c.bc, &mut dh, &mut dc, backend)
                        .unwrap();
                assert_eq!(
                    got, c.expected,
                    "oop mismatch on case {} ({backend:?})",
                    c.name
                );

                let mut ip_h = c.ph;
                let mut ip_c = c.pc;
                let got_ip =
                    subtract_histograms_in_place(&mut ip_h, &mut ip_c, &c.bh, &c.bc, backend)
                        .unwrap();
                assert_eq!(
                    got_ip, c.expected,
                    "ip mismatch on case {} ({backend:?})",
                    c.name
                );
                assert_hist_bit_exact(&dh, &ip_h, c.name);
                assert_eq!(dc, ip_c);
            }
        }
    }

    // Regression: malformed SparseU8/SparseU16 enum literals & inverted Some(true) endpoints
    // must return structured `ArborError::InvalidData` with zero panics or silent corruption.
    #[test]
    fn malformed_sparse_enum_literals_and_inverted_sorted_endpoints_return_error() {
        let make_u8_col = |num_rows: usize, rows: &[u32], bins: &[u8]| {
            let mut r = AlignedVec::<u32, 64>::new();
            let mut b = AlignedVec::<u8, 64>::new();
            for &x in rows {
                r.try_push(x).unwrap();
            }
            for &x in bins {
                b.try_push(x).unwrap();
            }
            FeatureColumn::SparseU8 {
                num_rows,
                row_indices: r,
                bins: b,
                most_freq_bin: 0,
            }
        };
        let make_u16_col = |num_rows: usize, rows: &[u32], bins: &[u16]| {
            let mut r = AlignedVec::<u32, 64>::new();
            let mut b = AlignedVec::<u16, 64>::new();
            for &x in rows {
                r.try_push(x).unwrap();
            }
            for &x in bins {
                b.try_push(x).unwrap();
            }
            FeatureColumn::SparseU16 {
                num_rows,
                row_indices: r,
                bins: b,
                most_freq_bin: 0,
            }
        };

        let grads6 = vec![GradHess::new(1.0, 1.0); 6];
        let grads2 = vec![GradHess::new(1.0, 1.0); 2];
        let mut h8 = vec![HistBin::zero(); 8];
        let mut c8 = vec![0u32; 8];
        let mut h300 = vec![HistBin::zero(); 300];
        let mut c300 = vec![0u32; 300];

        // 1. Unsorted `[5, 1]` on `row_range = 2..8` (previously risked `1 - 2` underflow panic).
        let unsorted_u8 = make_u8_col(10, &[5, 1], &[2, 3]);
        let unsorted_u16 = make_u16_col(10, &[5, 1], &[2, 299]);
        assert!(matches!(
            build_histogram_sparse_contiguous(
                &unsorted_u8,
                8,
                2..8,
                &grads6,
                HistBin::zero(),
                &mut h8,
                &mut c8,
            ),
            Err(ArborError::InvalidData { .. })
        ));
        assert!(matches!(
            build_histogram_sparse_contiguous(
                &unsorted_u16,
                300,
                2..8,
                &grads6,
                HistBin::zero(),
                &mut h300,
                &mut c300,
            ),
            Err(ArborError::InvalidData { .. })
        ));

        // 2. Interior unsorted `[0, 5, 3, 9]` (passes first < last) on contiguous + Tier 2/3 indexed.
        let interior_unsorted_u8 = make_u8_col(100, &[0, 5, 3, 9], &[1, 2, 3, 4]);
        assert!(matches!(
            build_histogram_sparse_contiguous(
                &interior_unsorted_u8,
                8,
                2..8,
                &grads6,
                HistBin::zero(),
                &mut h8,
                &mut c8,
            ),
            Err(ArborError::InvalidData { .. })
        ));
        // Tier 3 (two-pointer): k = 6, m = 2 => m*16 >= k.
        assert!(matches!(
            build_histogram_sparse_indexed(
                &interior_unsorted_u8,
                8,
                &[2, 3, 4, 5, 6, 7],
                &grads6,
                Some(true),
                HistBin::zero(),
                &mut h8,
                &mut c8,
            ),
            Err(ArborError::InvalidData { .. })
        ));
        // Tier 2 (galloping): k = 80, m = 4 => m*16 = 64 < 80.
        let idxs80: Vec<u32> = (0..80).collect();
        let grads80 = vec![GradHess::new(1.0, 1.0); 80];
        assert!(matches!(
            build_histogram_sparse_indexed(
                &interior_unsorted_u8,
                8,
                &idxs80,
                &grads80,
                Some(true),
                HistBin::zero(),
                &mut h8,
                &mut c8,
            ),
            Err(ArborError::InvalidData { .. })
        ));

        // 3. Duplicate `row_indices` (`[2, 2]` and `[0, 2, 2, 9]`) on contiguous and indexed.
        for dup_col in [
            make_u8_col(10, &[2, 2], &[1, 2]),
            make_u8_col(10, &[0, 2, 2, 9], &[1, 2, 3, 4]),
        ] {
            assert!(matches!(
                build_histogram_sparse_contiguous(
                    &dup_col,
                    8,
                    2..8,
                    &grads6,
                    HistBin::zero(),
                    &mut h8,
                    &mut c8,
                ),
                Err(ArborError::InvalidData { .. })
            ));
            assert!(matches!(
                build_histogram_sparse_indexed(
                    &dup_col,
                    8,
                    &[2, 3, 4, 5, 6, 7],
                    &grads6,
                    Some(true),
                    HistBin::zero(),
                    &mut h8,
                    &mut c8,
                ),
                Err(ArborError::InvalidData { .. })
            ));
        }

        // 4. Malformed header: num_rows == 0, row_indices.len() > num_rows, OOB last_sp >= num_rows.
        let zero_rows_col = make_u8_col(0, &[], &[]);
        assert!(matches!(
            build_histogram_sparse_contiguous(
                &zero_rows_col,
                8,
                0..0,
                &[],
                HistBin::zero(),
                &mut h8,
                &mut c8,
            ),
            Err(ArborError::InvalidData { .. })
        ));
        let too_many_col = make_u8_col(2, &[0, 1, 2], &[1, 2, 3]);
        assert!(matches!(
            build_histogram_sparse_indexed(
                &too_many_col,
                8,
                &[0, 1],
                &grads2,
                Some(true),
                HistBin::zero(),
                &mut h8,
                &mut c8,
            ),
            Err(ArborError::InvalidData { .. })
        ));
        let oob_sp_col = make_u8_col(5, &[0, 5], &[1, 2]);
        assert!(matches!(
            build_histogram_sparse_indexed(
                &oob_sp_col,
                8,
                &[0, 1],
                &grads2,
                Some(true),
                HistBin::zero(),
                &mut h8,
                &mut c8,
            ),
            Err(ArborError::InvalidData { .. })
        ));

        // 5. `indices_known_sorted: Some(true)` inverted `[999, 0]` / `[5, 1]` and interior drop
        //    on SparseU8, SparseU16, and Trivial.
        let valid_u8 = make_u8_col(10, &[1, 7], &[2, 3]);
        let valid_u16 = make_u16_col(10, &[1, 7], &[2, 299]);
        let triv_col = FeatureColumn::try_new_trivial(10).unwrap();
        let triv_meta = make_meta(1, 0, false);

        for bad_pair in [&[999u32, 0][..], &[5u32, 1][..]] {
            assert!(matches!(
                build_histogram_sparse_indexed(
                    &valid_u8,
                    8,
                    bad_pair,
                    &grads2,
                    Some(true),
                    HistBin::zero(),
                    &mut h8,
                    &mut c8,
                ),
                Err(ArborError::InvalidData { .. })
            ));
            assert!(matches!(
                build_histogram_sparse_indexed(
                    &valid_u16,
                    300,
                    bad_pair,
                    &grads2,
                    Some(true),
                    HistBin::zero(),
                    &mut h300,
                    &mut c300,
                ),
                Err(ArborError::InvalidData { .. })
            ));
            assert!(matches!(
                build_column_histogram_indexed(
                    &triv_col,
                    &triv_meta,
                    bad_pair,
                    &grads2,
                    Some(true),
                    HistBin::zero(),
                    &mut [],
                    &mut [],
                    KernelBackend::Auto,
                ),
                Err(ArborError::InvalidData { .. })
            ));
        }

        // Interior unsorted `indices` under `Some(true)` in Tier 3 (`[0, 6, 2, 8]`).
        let grads4 = vec![GradHess::new(1.0, 1.0); 4];
        assert!(matches!(
            build_histogram_sparse_indexed(
                &valid_u8,
                8,
                &[0, 6, 2, 8],
                &grads4,
                Some(true),
                HistBin::zero(),
                &mut h8,
                &mut c8,
            ),
            Err(ArborError::InvalidData { .. })
        ));
    }

    #[test]
    fn leaf_hist_layout_from_metas_with_order_reorders_offsets_and_rejects_bad_permutations() {
        let metas = [
            make_meta(16, 0, false),  // f0: padded 16
            make_meta(1, 0, true),    // f1: trivial (padded 0)
            make_meta(35, 0, false),  // f2: padded 48
            make_meta(257, 0, false), // f3: padded 272
        ];
        // Reorder: f2, f0, f3, f1.
        let layout = LeafHistLayout::from_metas_with_order(&metas, &[2, 0, 3, 1]).unwrap();
        assert_eq!(layout.num_features(), 4);
        assert_eq!(layout.features()[2].slot_offset, 0);
        assert_eq!(layout.features()[2].padded_bins, 48);
        assert_eq!(layout.features()[0].slot_offset, 48);
        assert_eq!(layout.features()[0].padded_bins, 16);
        assert_eq!(layout.features()[3].slot_offset, 64);
        assert_eq!(layout.features()[3].padded_bins, 272);
        assert_eq!(layout.features()[1].slot_offset, 336);
        assert_eq!(layout.features()[1].padded_bins, 0);
        assert!(layout.features()[1].is_trivial);
        assert_eq!(layout.total_padded_bins(), 336);

        // Natural order matches `from_metas`.
        assert_eq!(
            LeafHistLayout::from_metas(&metas).unwrap(),
            LeafHistLayout::from_metas_with_order(&metas, &[0, 1, 2, 3]).unwrap()
        );

        // Reject wrong length, OOB index, duplicate index.
        assert!(matches!(
            LeafHistLayout::from_metas_with_order(&metas, &[0, 1, 2]),
            Err(ArborError::InvalidData { .. })
        ));
        assert!(matches!(
            LeafHistLayout::from_metas_with_order(&metas, &[0, 1, 2, 4]),
            Err(ArborError::InvalidData { .. })
        ));
        assert!(matches!(
            LeafHistLayout::from_metas_with_order(&metas, &[0, 1, 2, 2]),
            Err(ArborError::InvalidData { .. })
        ));
    }

    #[test]
    fn m4_t03_dense_u4_histogram_scalar_avx2_and_det_block_zero_ulp_parity() {
        let n_rows = if cfg!(miri) { 149 } else { 2_049 };
        let grads_all = make_diverse_grads(n_rows, 0x4444_0003);

        let bin_counts: &[u16] = if cfg!(miri) {
            &[1, 2, 7, 15, 16]
        } else {
            &[1, 2, 3, 5, 8, 12, 15, 16]
        };

        let ranges: Vec<Range<usize>> = if cfg!(miri) {
            vec![0..0, 0..1, 1..2, 1..33, 2..68, 3..130, 0..149]
        } else {
            vec![
                0..0,
                0..1,
                1..2,
                1..33,
                3..130,
                0..131,
                2..258,
                1..515,
                0..2_049,
            ]
        };

        for &num_bins in bin_counts {
            let mut rng = Xoshiro256PlusPlus::from_seed(0x0400 + u64::from(num_bins));
            let mut packed = AlignedVec::<u8, 64>::try_zeroed(n_rows.div_ceil(2)).unwrap();
            for r in 0..n_rows {
                let b = rng.next_usize_below(usize::from(num_bins)) as u8;
                if (r & 1) == 0 {
                    packed[r >> 1] |= b;
                } else {
                    packed[r >> 1] |= b << 4;
                }
            }
            let col = FeatureColumn::try_new_dense_u4(n_rows, packed.clone(), num_bins).unwrap();
            let meta = make_meta(num_bins, 0, num_bins == 1);
            let nb = usize::from(num_bins);

            for range in &ranges {
                let g_slice = &grads_all[range.clone()];
                let mut h_sc = vec![HistBin::zero(); nb];
                let mut c_sc = vec![0u32; nb];
                build_histogram_dense_u4_contiguous(
                    packed.as_slice(),
                    n_rows,
                    range.clone(),
                    g_slice,
                    num_bins,
                    &mut h_sc,
                    &mut c_sc,
                    KernelBackend::Scalar,
                )
                .unwrap();

                // Verify against det_block (exact 1-buffer) in counts and close float sums
                // (and exact 0-ULP when < multi_buf_threshold).
                let mut h_det = vec![HistBin::zero(); nb];
                let mut c_det = vec![0u32; nb];
                let mut block_total = HistBin::zero();
                for &gh in g_slice {
                    block_total.accumulate(gh);
                }
                build_column_histogram_det_block_contiguous(
                    &col,
                    &meta,
                    range.clone(),
                    g_slice,
                    block_total,
                    &mut h_det,
                    &mut c_det,
                )
                .unwrap();
                assert_eq!(c_sc, c_det, "counts mismatch nb={num_bins} range={range:?}");
                if range.len() < (4 * nb).max(64) {
                    assert_hist_bit_exact(
                        &h_sc,
                        &h_det,
                        &format!("dense_u4 1-buf vs det nb={num_bins} range={range:?}"),
                    );
                }

                if is_avx2_available() {
                    let mut h_avx = vec![HistBin::zero(); nb];
                    let mut c_avx = vec![0u32; nb];
                    build_histogram_dense_u4_contiguous(
                        packed.as_slice(),
                        n_rows,
                        range.clone(),
                        g_slice,
                        num_bins,
                        &mut h_avx,
                        &mut c_avx,
                        KernelBackend::Avx2,
                    )
                    .unwrap();
                    assert_eq!(c_sc, c_avx);
                    assert_hist_bit_exact(
                        &h_sc,
                        &h_avx,
                        &format!("dense_u4 contig Scalar vs Avx2 nb={num_bins} range={range:?}"),
                    );
                }

                // Indexed path (shuffled subset including duplicates).
                let idx: Vec<u32> = range.clone().rev().map(|r| r as u32).collect();
                let mut h_idx_sc = vec![HistBin::zero(); nb];
                let mut c_idx_sc = vec![0u32; nb];
                build_histogram_dense_u4_indexed(
                    packed.as_slice(),
                    n_rows,
                    &idx,
                    g_slice,
                    num_bins,
                    &mut h_idx_sc,
                    &mut c_idx_sc,
                    KernelBackend::Scalar,
                )
                .unwrap();
                let mut h_idx_det = vec![HistBin::zero(); nb];
                let mut c_idx_det = vec![0u32; nb];
                build_column_histogram_det_block_indexed(
                    &col,
                    &meta,
                    &idx,
                    g_slice,
                    Some(false),
                    block_total,
                    &mut h_idx_det,
                    &mut c_idx_det,
                )
                .unwrap();
                assert_eq!(c_idx_sc, c_idx_det);
                if idx.len() < (4 * nb).max(64) {
                    assert_hist_bit_exact(&h_idx_sc, &h_idx_det, "dense_u4 indexed 1buf vs det");
                }

                if is_avx2_available() {
                    let mut h_idx_avx = vec![HistBin::zero(); nb];
                    let mut c_idx_avx = vec![0u32; nb];
                    build_histogram_dense_u4_indexed(
                        packed.as_slice(),
                        n_rows,
                        &idx,
                        g_slice,
                        num_bins,
                        &mut h_idx_avx,
                        &mut c_idx_avx,
                        KernelBackend::Avx2,
                    )
                    .unwrap();
                    assert_eq!(c_idx_sc, c_idx_avx);
                    assert_hist_bit_exact(
                        &h_idx_sc,
                        &h_idx_avx,
                        &format!("dense_u4 indexed Scalar vs Avx2 nb={num_bins} range={range:?}"),
                    );
                }
            }
        }

        // Corrupt nibble (>= num_bins) & OOB row index rejected on both Scalar and Avx2.
        let mut corrupt = vec![0u8; 40]; // 80 rows
        corrupt[17] = 0x92; // row 35 has nibble 9 >= 8
        let g80 = make_diverse_grads(80, 0x9999);
        let idx_ok: Vec<u32> = (0..80).collect();
        let mut idx_oob = idx_ok.clone();
        idx_oob[67] = 80;

        let backends: Vec<KernelBackend> = if is_avx2_available() {
            vec![KernelBackend::Scalar, KernelBackend::Avx2]
        } else {
            vec![KernelBackend::Scalar]
        };
        for backend in backends {
            let mut h = vec![HistBin::zero(); 8];
            let mut c = vec![0u32; 8];
            assert!(matches!(
                build_histogram_dense_u4_contiguous(
                    &corrupt,
                    80,
                    0..80,
                    &g80,
                    8,
                    &mut h,
                    &mut c,
                    backend,
                ),
                Err(ArborError::InvalidData { .. })
            ));
            assert!(matches!(
                build_histogram_dense_u4_indexed(
                    &corrupt, 80, &idx_ok, &g80, 8, &mut h, &mut c, backend,
                ),
                Err(ArborError::InvalidData { .. })
            ));
            let clean = vec![0u8; 40];
            assert!(matches!(
                build_histogram_dense_u4_indexed(
                    &clean, 80, &idx_oob, &g80, 8, &mut h, &mut c, backend,
                ),
                Err(ArborError::InvalidData { .. })
            ));
            // Odd-tail non-zero unused high nibble must be rejected uniformly.
            let odd_dirty = [0x01u8, 0x20u8];
            let g3 = make_diverse_grads(3, 0x4444);
            let idx3 = [0u32, 1, 2];
            assert!(matches!(
                build_histogram_dense_u4_contiguous(
                    &odd_dirty,
                    3,
                    0..3,
                    &g3,
                    8,
                    &mut h,
                    &mut c,
                    backend,
                ),
                Err(ArborError::InvalidData { .. })
            ));
            assert!(matches!(
                build_histogram_dense_u4_indexed(
                    &odd_dirty, 3, &idx3, &g3, 8, &mut h, &mut c, backend,
                ),
                Err(ArborError::InvalidData { .. })
            ));
        }
        let mut dirty_vec = AlignedVec::<u8, 64>::try_with_capacity(2).unwrap();
        dirty_vec.try_push(0x01).unwrap();
        dirty_vec.try_push(0x20).unwrap();
        let dirty_col = FeatureColumn::DenseU4 {
            num_rows: 3,
            packed_bins: dirty_vec,
        };
        let dirty_meta = FeatureColumnMeta {
            kind: FeatureKind::Numerical,
            num_bins: 8,
            default_bin: 0,
            most_freq_bin: 0,
            missing_bin: None,
            has_missing: false,
            is_trivial: false,
            sparse_rate: 0.25,
        };
        let g3 = make_diverse_grads(3, 0x4445);
        let idx3 = [0u32, 1, 2];
        let mut h8 = [HistBin::zero(); 8];
        let mut c8 = [0u32; 8];
        assert!(matches!(
            build_column_histogram_det_block_contiguous(
                &dirty_col,
                &dirty_meta,
                0..3,
                &g3,
                HistBin::zero(),
                &mut h8,
                &mut c8,
            ),
            Err(ArborError::InvalidData { .. })
        ));
        assert!(matches!(
            build_column_histogram_det_block_indexed(
                &dirty_col,
                &dirty_meta,
                &idx3,
                &g3,
                Some(true),
                HistBin::zero(),
                &mut h8,
                &mut c8,
            ),
            Err(ArborError::InvalidData { .. })
        ));
    }

    #[test]
    fn m4_t04_dense_u16_histogram_adaptive_4buf_and_1buf_scalar_vs_avx2_zero_ulp() {
        let configs: &[(u16, usize)] = if cfg!(miri) {
            // Exercise both Regime A (nb <= 384, n >= 4*nb -> e.g. nb=16/65/384? keep fast under Miri!)
            // Under Miri, nb=32, n=140 hits Regime A (`4*32=128 <= 140`) and nb=385, n=69 hits Regime B!
            &[(32, 141), (384, 65), (385, 69), (1024, 53)]
        } else {
            &[
                (257, 1_101),
                (384, 1_603),
                (385, 1_603),
                (1024, 2_051),
                (4096, 2_051),
                (16384, 1_029),
            ]
        };

        for &(num_bins, n_rows) in configs {
            let mut rng = Xoshiro256PlusPlus::from_seed(0x1600 + u64::from(num_bins));
            let bins: Vec<u16> = (0..n_rows)
                .map(|_| rng.next_usize_below(usize::from(num_bins)) as u16)
                .collect();
            let grads = make_diverse_grads(n_rows, 0x16AA + u64::from(num_bins));
            let nb = usize::from(num_bins);

            let mut h_sc = vec![HistBin::zero(); nb];
            let mut c_sc = vec![0u32; nb];
            build_histogram_dense_u16_contiguous(
                &bins,
                0..n_rows,
                &grads,
                num_bins,
                &mut h_sc,
                &mut c_sc,
                KernelBackend::Scalar,
            )
            .unwrap();
            assert_eq!(c_sc.iter().map(|&x| x as usize).sum::<usize>(), n_rows);

            if is_avx2_available() {
                let mut h_avx = vec![HistBin::zero(); nb];
                let mut c_avx = vec![0u32; nb];
                build_histogram_dense_u16_contiguous(
                    &bins,
                    0..n_rows,
                    &grads,
                    num_bins,
                    &mut h_avx,
                    &mut c_avx,
                    KernelBackend::Avx2,
                )
                .unwrap();
                assert_eq!(c_sc, c_avx);
                assert_hist_bit_exact(
                    &h_sc,
                    &h_avx,
                    &format!("dense_u16 contig Scalar vs Avx2 nb={num_bins} n={n_rows}"),
                );
            }

            // Indexed path (non-trivial permutation).
            let idx: Vec<u32> = (0..n_rows).map(|i| ((i * 7 + 3) % n_rows) as u32).collect();
            let mut h_idx_sc = vec![HistBin::zero(); nb];
            let mut c_idx_sc = vec![0u32; nb];
            build_histogram_dense_u16_indexed(
                &bins,
                &idx,
                &grads,
                num_bins,
                &mut h_idx_sc,
                &mut c_idx_sc,
                KernelBackend::Scalar,
            )
            .unwrap();

            if is_avx2_available() {
                let mut h_idx_avx = vec![HistBin::zero(); nb];
                let mut c_idx_avx = vec![0u32; nb];
                build_histogram_dense_u16_indexed(
                    &bins,
                    &idx,
                    &grads,
                    num_bins,
                    &mut h_idx_avx,
                    &mut c_idx_avx,
                    KernelBackend::Avx2,
                )
                .unwrap();
                assert_eq!(c_idx_sc, c_idx_avx);
                assert_hist_bit_exact(
                    &h_idx_sc,
                    &h_idx_avx,
                    &format!("dense_u16 indexed Scalar vs Avx2 nb={num_bins} n={n_rows}"),
                );
            }
        }

        // Corrupt bin >= num_bins (including u16::MAX) & OOB index rejected on Scalar and Avx2.
        let mut bad_bins = vec![0u16; 64];
        bad_bins[37] = 300;
        let g64 = make_diverse_grads(64, 0x16FF);
        let idx_ok: Vec<u32> = (0..64).collect();
        let mut idx_oob = idx_ok.clone();
        idx_oob[19] = 64;
        let backends: Vec<KernelBackend> = if is_avx2_available() {
            vec![KernelBackend::Scalar, KernelBackend::Avx2]
        } else {
            vec![KernelBackend::Scalar]
        };
        for backend in backends {
            let mut h = vec![HistBin::zero(); 300];
            let mut c = vec![0u32; 300];
            assert!(matches!(
                build_histogram_dense_u16_contiguous(
                    &bad_bins,
                    0..64,
                    &g64,
                    300,
                    &mut h,
                    &mut c,
                    backend,
                ),
                Err(ArborError::InvalidData { .. })
            ));
            assert!(matches!(
                build_histogram_dense_u16_indexed(
                    &bad_bins, &idx_ok, &g64, 300, &mut h, &mut c, backend,
                ),
                Err(ArborError::InvalidData { .. })
            ));
            let clean = vec![1u16; 64];
            assert!(matches!(
                build_histogram_dense_u16_indexed(
                    &clean, &idx_oob, &g64, 300, &mut h, &mut c, backend,
                ),
                Err(ArborError::InvalidData { .. })
            ));
        }
    }

    #[test]
    fn det_block_sparse_matches_dense_and_handles_cancellation_fallback() {
        let n = 64usize;
        let num_bins = 8u16;
        let mfb = 3u16;
        let mut dense_bins = AlignedVec::<u8, 64>::try_zeroed(n).unwrap();
        let mut sp_rows = AlignedVec::<u32, 64>::new();
        let mut sp_bins = AlignedVec::<u8, 64>::new();
        for r in 0..n {
            let b = if r % 7 == 0 {
                ((r / 7) % 2) as u8
            } else {
                mfb as u8
            };
            dense_bins[r] = b;
            if b != mfb as u8 {
                sp_rows.try_push(r as u32).unwrap();
                sp_bins.try_push(b).unwrap();
            }
        }
        let col_sparse =
            FeatureColumn::try_new_sparse_u8(n, num_bins, sp_rows, sp_bins, mfb as u8).unwrap();
        let col_dense = FeatureColumn::try_new_dense_u8(dense_bins, num_bins).unwrap();
        let meta = make_meta(num_bins, mfb, false);

        // Plant huge cancelling outlier on non-mfb rows to force cancellation fallback on mfb!
        let mut grads = vec![GradHess::new(0.25, 1.0); n];
        grads[0] = GradHess::new(1.0e9, 1.0e9);
        grads[7] = GradHess::new(-1.0e9, 1.0);
        let mut total = HistBin::zero();
        for &gh in &grads {
            total.accumulate(gh);
        }

        let mut h_sp = vec![HistBin::zero(); 8];
        let mut c_sp = vec![0u32; 8];
        let mut h_dn = vec![HistBin::zero(); 8];
        let mut c_dn = vec![0u32; 8];
        build_column_histogram_det_block_contiguous(
            &col_sparse,
            &meta,
            0..n,
            &grads,
            total,
            &mut h_sp,
            &mut c_sp,
        )
        .unwrap();
        build_column_histogram_det_block_contiguous(
            &col_dense,
            &meta,
            0..n,
            &grads,
            total,
            &mut h_dn,
            &mut c_dn,
        )
        .unwrap();
        assert_eq!(c_sp, c_dn);
        assert_hist_bit_exact(&h_sp, &h_dn, "det_block contiguous cancellation fallback");

        // Also test unsorted indexed path: must reconstruct exact mfb via fallback!
        let idx_unsorted: Vec<u32> = (0..n as u32).rev().collect();
        let grads_rev: Vec<GradHess> = idx_unsorted.iter().map(|&r| grads[r as usize]).collect();
        let mut total_rev = HistBin::zero();
        for &gh in &grads_rev {
            total_rev.accumulate(gh);
        }
        build_column_histogram_det_block_indexed(
            &col_sparse,
            &meta,
            &idx_unsorted,
            &grads_rev,
            Some(false),
            total_rev,
            &mut h_sp,
            &mut c_sp,
        )
        .unwrap();
        build_column_histogram_det_block_indexed(
            &col_dense,
            &meta,
            &idx_unsorted,
            &grads_rev,
            Some(false),
            total_rev,
            &mut h_dn,
            &mut c_dn,
        )
        .unwrap();
        assert_eq!(c_sp, c_dn);
        assert_hist_bit_exact(&h_sp, &h_dn, "det_block unsorted indexed cancellation");
    }

    // M6-T13: `subtract_histograms` fast squared cancellation guard vs `sqrt()` oracle boolean
    // equivalence and `0`-ULP `Scalar == Avx2` parity across all edge cases, ±1-ULP boundaries,
    // all-empty 8-bin blocks, and mixed empty-bin ghost zeroing.
    #[test]
    fn m6_t13_subtract_fast_squared_guard_oracle_equivalence_and_avx2_parity() {
        let avx2_ok = is_avx2_available();

        // 1. Exhaustive boolean identity: `check_bin_cancellation == check_bin_cancellation_exact`.
        let dh_values: &[f64] = if cfg!(miri) {
            &[
                -1.0,
                -0.0,
                0.0,
                f64::from_bits(1),
                f64::MIN_POSITIVE,
                1e-20,
                0.25,
                25.0,
                1e200,
                f64::MAX,
                f64::INFINITY,
                f64::NAN,
            ]
        } else {
            &[
                f64::NEG_INFINITY,
                -1.0,
                -f64::MIN_POSITIVE,
                -0.0,
                0.0,
                f64::from_bits(1),
                f64::MIN_POSITIVE * 0.5,
                f64::MIN_POSITIVE,
                1e-300,
                1e-100,
                1e-20,
                1e-6,
                0.25,
                1.0,
                25.0,
                1e12,
                1e100,
                1e200,
                1e300,
                f64::MAX,
                f64::INFINITY,
                f64::NAN,
            ]
        };

        for &dh in dh_values {
            let sq_thresh = if dh.is_finite() && dh >= 0.0 {
                CANCELLATION_RATIO_LIMIT * dh.sqrt()
            } else {
                1.0
            };
            let mut mg_candidates = vec![
                0.0,
                1e-300,
                1e-10,
                1.0,
                100.0,
                CANCELLATION_MG_SQ_LIMIT,
                CANCELLATION_MG_SQ_LIMIT.next_up(),
                1e200,
                f64::MAX,
                f64::INFINITY,
                f64::NAN,
            ];
            if sq_thresh.is_finite() && sq_thresh > 0.0 {
                mg_candidates.extend_from_slice(&[
                    (sq_thresh * 0.999_999_99),
                    sq_thresh.next_down().next_down(),
                    sq_thresh.next_down(),
                    sq_thresh,
                    sq_thresh.next_up(),
                    sq_thresh.next_up().next_up(),
                    (sq_thresh * 1.000_000_01),
                ]);
            }

            let ph_candidates: [f64; 5] = if dh.is_finite() && dh >= 0.0 {
                let lim = CANCELLATION_RATIO_LIMIT * dh;
                [0.0, dh, lim.next_down(), lim, lim.next_up()]
            } else {
                [0.0, 1.0, -1.0, f64::INFINITY, f64::NAN]
            };

            for &ph in &ph_candidates {
                let sh = ph - dh;
                for &mg in &mg_candidates {
                    let dg_cases: [f64; 4] = if mg.is_finite() {
                        let dg_lim = mg / CANCELLATION_RATIO_LIMIT;
                        [0.0, dg_lim.next_down(), dg_lim, dg_lim.next_up()]
                    } else {
                        [0.0, 1.0, f64::INFINITY, f64::NAN]
                    };
                    for dg in dg_cases {
                        let p = HistBin {
                            sum_grad: mg,
                            sum_hess: ph,
                        };
                        let s = HistBin {
                            sum_grad: mg - dg,
                            sum_hess: sh,
                        };
                        let d = HistBin {
                            sum_grad: dg,
                            sum_hess: dh,
                        };
                        assert_eq!(
                            check_bin_cancellation(p, s, d),
                            check_bin_cancellation_exact(p, s, d),
                            "guard mismatch: p={p:?} s={s:?} d={d:?}"
                        );
                    }
                }
            }
        }

        // 2. End-to-end `Scalar == Avx2` parity across all-empty 8-bin blocks, ghost values,
        //    borderline ±1-ULP triggers placed at every lane `0..8` & tail, and unaligned lengths.
        let lengths: &[usize] = if cfg!(miri) {
            &[0, 1, 7, 8, 9, 17]
        } else {
            &[0, 1, 2, 3, 7, 8, 9, 15, 16, 17, 23, 24, 31, 64]
        };
        let mut rng = Xoshiro256PlusPlus::from_seed(0x0613_C4CE);

        for &len in lengths {
            // (a) All-empty blocks (`pc == bc`) containing adversarial non-zero ghost floats + NaN.
            let mut ph_empty = vec![
                HistBin {
                    sum_grad: 1e-13,
                    sum_hess: -1e-13,
                };
                len
            ];
            let mut bh_empty = vec![
                HistBin {
                    sum_grad: -1e-13,
                    sum_hess: 1e-13,
                };
                len
            ];
            if len > 0 {
                ph_empty[0] = HistBin {
                    sum_grad: f64::NAN,
                    sum_hess: f64::INFINITY,
                };
                bh_empty[len - 1] = HistBin {
                    sum_grad: -0.0,
                    sum_hess: f64::NEG_INFINITY,
                };
            }
            let pc_empty = vec![7u32; len];
            let bc_empty = vec![7u32; len];

            let mut dh_sc = vec![
                HistBin {
                    sum_grad: 42.0,
                    sum_hess: 42.0,
                };
                len
            ];
            let mut dc_sc = vec![99u32; len];
            let st_sc = subtract_histograms(
                &ph_empty,
                &pc_empty,
                &bh_empty,
                &bc_empty,
                &mut dh_sc,
                &mut dc_sc,
                KernelBackend::Scalar,
            )
            .unwrap();
            assert_eq!(st_sc, SubtractionStatus::Exact);
            assert!(dc_sc.iter().all(|&c| c == 0));
            for bin in &dh_sc {
                assert_eq!(bin.sum_grad.to_bits(), 0.0_f64.to_bits());
                assert_eq!(bin.sum_hess.to_bits(), 0.0_f64.to_bits());
            }

            if avx2_ok {
                let mut dh_ax = vec![
                    HistBin {
                        sum_grad: -42.0,
                        sum_hess: -42.0,
                    };
                    len
                ];
                let mut dc_ax = vec![88u32; len];
                let st_ax = subtract_histograms(
                    &ph_empty,
                    &pc_empty,
                    &bh_empty,
                    &bc_empty,
                    &mut dh_ax,
                    &mut dc_ax,
                    KernelBackend::Avx2,
                )
                .unwrap();
                assert_eq!(st_ax, st_sc);
                assert_eq!(dc_ax, dc_sc);
                assert_hist_bit_exact(&dh_sc, &dh_ax, &format!("empty-block oop len={len}"));

                let mut ip_h = ph_empty.clone();
                let mut ip_c = pc_empty.clone();
                let st_ip = subtract_histograms_in_place(
                    &mut ip_h,
                    &mut ip_c,
                    &bh_empty,
                    &bc_empty,
                    KernelBackend::Avx2,
                )
                .unwrap();
                assert_eq!(st_ip, st_sc);
                assert_eq!(ip_c, dc_sc);
                assert_hist_bit_exact(&dh_sc, &ip_h, &format!("empty-block ip len={len}"));
            }

            // (b) Mixed empty/non-empty + exact ±1-ULP borderline trigger planted at every lane.
            if len == 0 {
                continue;
            }
            let base_dh = 25.0_f64;
            let exact_lim = CANCELLATION_RATIO_LIMIT * base_dh.sqrt(); // 2^20 * 5 = 5_242_880.0
            let plant_positions: Vec<usize> = if cfg!(miri) {
                vec![0, len / 2, len - 1]
            } else {
                (0..len.min(9)).chain(core::iter::once(len - 1)).collect()
            };

            for &plant_pos in &plant_positions {
                for (label, mg_val, expect_cancel) in [
                    ("just_below_R_sqrt_dh", exact_lim.next_down(), false),
                    ("exact_R_sqrt_dh", exact_lim, false),
                    ("just_above_R_sqrt_dh", exact_lim.next_up(), true),
                    ("subnormal_dh_safe", 1e-160, false),
                    ("subnormal_dh_cancel", 1.0, true),
                ] {
                    let mut ph = Vec::with_capacity(len);
                    let mut bh = Vec::with_capacity(len);
                    let mut pc = Vec::with_capacity(len);
                    let mut bc = Vec::with_capacity(len);
                    for i in 0..len {
                        if i == plant_pos {
                            let use_subnormal = label.starts_with("subnormal");
                            let dh_i = if use_subnormal {
                                f64::from_bits(16)
                            } else {
                                base_dh
                            };
                            ph.push(HistBin {
                                sum_grad: mg_val,
                                sum_hess: dh_i * 2.0,
                            });
                            bh.push(HistBin {
                                sum_grad: mg_val,
                                sum_hess: dh_i,
                            });
                            pc.push(10);
                            bc.push(5);
                        } else if i % 3 == 0 {
                            // Empty result bin with non-zero ghost floats.
                            ph.push(HistBin {
                                sum_grad: 3.0 + 1e-12,
                                sum_hess: 9.0 - 1e-12,
                            });
                            bh.push(HistBin {
                                sum_grad: 3.0,
                                sum_hess: 9.0,
                            });
                            pc.push(4);
                            bc.push(4);
                        } else {
                            let sg = (rng.next_f64() - 0.5) * 20.0;
                            let sh = 1.0 + rng.next_f64() * 5.0;
                            let rg = (rng.next_f64() - 0.5) * 20.0;
                            let rh = 1.0 + rng.next_f64() * 5.0;
                            ph.push(HistBin {
                                sum_grad: sg + rg,
                                sum_hess: sh + rh,
                            });
                            bh.push(HistBin {
                                sum_grad: sg,
                                sum_hess: sh,
                            });
                            pc.push(20);
                            bc.push(10);
                        }
                    }

                    let mut dh_s = vec![HistBin::zero(); len];
                    let mut dc_s = vec![0u32; len];
                    let st_s = subtract_histograms(
                        &ph,
                        &pc,
                        &bh,
                        &bc,
                        &mut dh_s,
                        &mut dc_s,
                        KernelBackend::Scalar,
                    )
                    .unwrap();
                    let expected_st = if expect_cancel {
                        SubtractionStatus::NeedsRecompute
                    } else {
                        SubtractionStatus::Exact
                    };
                    assert_eq!(
                        st_s, expected_st,
                        "scalar status mismatch: {label} len={len} pos={plant_pos}"
                    );

                    if avx2_ok {
                        let mut dh_a = vec![HistBin::zero(); len];
                        let mut dc_a = vec![0u32; len];
                        let st_a = subtract_histograms(
                            &ph,
                            &pc,
                            &bh,
                            &bc,
                            &mut dh_a,
                            &mut dc_a,
                            KernelBackend::Avx2,
                        )
                        .unwrap();
                        assert_eq!(
                            st_a, st_s,
                            "avx2 oop status mismatch: {label} len={len} pos={plant_pos}"
                        );
                        assert_eq!(dc_a, dc_s);
                        assert_hist_bit_exact(
                            &dh_s,
                            &dh_a,
                            &format!("m6_t13 oop {label} len={len} pos={plant_pos}"),
                        );

                        let mut ip_h = ph.clone();
                        let mut ip_c = pc.clone();
                        let st_ip = subtract_histograms_in_place(
                            &mut ip_h,
                            &mut ip_c,
                            &bh,
                            &bc,
                            KernelBackend::Avx2,
                        )
                        .unwrap();
                        assert_eq!(
                            st_ip, st_s,
                            "avx2 ip status mismatch: {label} len={len} pos={plant_pos}"
                        );
                        assert_eq!(ip_c, dc_s);
                        assert_hist_bit_exact(
                            &dh_s,
                            &ip_h,
                            &format!("m6_t13 ip {label} len={len} pos={plant_pos}"),
                        );
                    }
                }
            }
        }
    }

    // M6-T14: Zero-GPR `GradHess` loads (`_mm_loadl_epi64` / `_mm256_cvtps_pd`) and cleaned
    // `DenseU16 (>512)` indexed kernel parity (`0`-ULP `Scalar == Avx2`) across unaligned tail
    // lengths, extreme float values, and all bin regimes.
    #[test]
    fn m6_t14_zero_gpr_grad_hess_loads_and_large_dense_u16_indexed_parity() {
        if !is_avx2_available() {
            return;
        }

        let extreme_pool: [GradHess; 10] = [
            GradHess::new(0.0, 0.0),
            GradHess::new(-0.0, f32::MIN_POSITIVE),
            GradHess::new(f32::from_bits(1), f32::from_bits(3)), // subnormal
            GradHess::new(-f32::from_bits(7), f32::MIN_POSITIVE * 0.5),
            GradHess::new(1e-30, 1e-20),
            GradHess::new(-1e-30, 1.0),
            GradHess::new(1e20, 1e15),
            GradHess::new(-1e20, 1e15),
            GradHess::new(f32::MAX / 16.0, f32::MAX / 32.0),
            GradHess::new(-f32::MAX / 16.0, 0.125),
        ];

        let build_extreme_grads = |n: usize, seed: u64| -> Vec<GradHess> {
            let mut rng = Xoshiro256PlusPlus::from_seed(seed);
            (0..n)
                .map(|i| {
                    if i % 5 == 0 || i + 4 >= n {
                        extreme_pool[i % extreme_pool.len()]
                    } else {
                        GradHess::new((rng.next_f32() - 0.5) * 100.0, rng.next_f32() * 10.0 + 1e-5)
                    }
                })
                .collect()
        };

        // 1. DenseU4 & DenseU8 unaligned tail lengths (including last-element 8B `_mm_loadl_epi64`
        //    and 16B `_mm_loadu_ps` Miri provenance checks).
        let tail_lens: &[usize] = if cfg!(miri) {
            &[0, 1, 2, 3, 4, 5, 7, 15, 31, 65]
        } else {
            &[
                0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 13, 15, 16, 17, 31, 64, 65, 259, 1031,
            ]
        };

        for &n in tail_lens {
            let grads = build_extreme_grads(n, 0x0614_0000 ^ (n as u64));
            let u8_bins: Vec<u8> = (0..n).map(|i| ((i * 29 + 7) % 64) as u8).collect();
            let idx: Vec<u32> = (0..n as u32)
                .map(|i| {
                    if n == 0 {
                        0
                    } else {
                        (i.wrapping_mul(17) + 3) % (n as u32)
                    }
                })
                .collect();

            // DenseU8 contiguous & indexed (num_bins = 64 and 256).
            for &nb in &[64u16, 256u16] {
                let nb_u = usize::from(nb);
                let mut hs = vec![HistBin::zero(); nb_u];
                let mut cs = vec![0u32; nb_u];
                let mut ha = vec![HistBin::zero(); nb_u];
                let mut ca = vec![0u32; nb_u];

                build_histogram_dense_u8_contiguous(
                    &u8_bins,
                    &grads,
                    nb,
                    &mut hs,
                    &mut cs,
                    KernelBackend::Scalar,
                )
                .unwrap();
                build_histogram_dense_u8_contiguous(
                    &u8_bins,
                    &grads,
                    nb,
                    &mut ha,
                    &mut ca,
                    KernelBackend::Avx2,
                )
                .unwrap();
                assert_eq!(cs, ca);
                assert_hist_bit_exact(&hs, &ha, &format!("m6_t14 u8 contig nb={nb} n={n}"));

                build_histogram_dense_u8_indexed(
                    &u8_bins,
                    &idx,
                    &grads,
                    nb,
                    &mut hs,
                    &mut cs,
                    KernelBackend::Scalar,
                )
                .unwrap();
                build_histogram_dense_u8_indexed(
                    &u8_bins,
                    &idx,
                    &grads,
                    nb,
                    &mut ha,
                    &mut ca,
                    KernelBackend::Avx2,
                )
                .unwrap();
                assert_eq!(cs, ca);
                assert_hist_bit_exact(&hs, &ha, &format!("m6_t14 u8 indexed nb={nb} n={n}"));
            }

            // DenseU4 contiguous (even & odd row_range.start) & indexed.
            if n > 0 {
                let packed_len = n.div_ceil(2);
                let mut packed = vec![0u8; packed_len];
                for r in 0..n {
                    let b = ((r * 7 + 3) % 16) as u8;
                    if (r & 1) == 0 {
                        packed[r >> 1] |= b;
                    } else {
                        packed[r >> 1] |= b << 4;
                    }
                }
                let start = usize::from(n > 3); // exercises odd start when n > 3
                let mut hs = vec![HistBin::zero(); 16];
                let mut cs = vec![0u32; 16];
                let mut ha = vec![HistBin::zero(); 16];
                let mut ca = vec![0u32; 16];
                build_histogram_dense_u4_contiguous(
                    &packed,
                    n,
                    start..n,
                    &grads[start..n],
                    16,
                    &mut hs,
                    &mut cs,
                    KernelBackend::Scalar,
                )
                .unwrap();
                build_histogram_dense_u4_contiguous(
                    &packed,
                    n,
                    start..n,
                    &grads[start..n],
                    16,
                    &mut ha,
                    &mut ca,
                    KernelBackend::Avx2,
                )
                .unwrap();
                assert_eq!(cs, ca);
                assert_hist_bit_exact(&hs, &ha, &format!("m6_t14 u4 contig n={n}"));

                build_histogram_dense_u4_indexed(
                    &packed,
                    n,
                    &idx,
                    &grads,
                    16,
                    &mut hs,
                    &mut cs,
                    KernelBackend::Scalar,
                )
                .unwrap();
                build_histogram_dense_u4_indexed(
                    &packed,
                    n,
                    &idx,
                    &grads,
                    16,
                    &mut ha,
                    &mut ca,
                    KernelBackend::Avx2,
                )
                .unwrap();
                assert_eq!(cs, ca);
                assert_hist_bit_exact(&hs, &ha, &format!("m6_t14 u4 indexed n={n}"));
            }
        }

        // 2. DenseU16 across 4-buffer (<=384) and 1-buffer (>384, including 513, 2048, 4096) regimes.
        let u16_configs: &[(u16, usize)] = if cfg!(miri) {
            &[(16, 71), (384, 37), (513, 41)]
        } else {
            &[
                (16, 131),
                (64, 307),
                (256, 1103),
                (384, 1603),
                (513, 1031),
                (2048, 4103),
                (4096, 4107),
            ]
        };
        for &(num_bins, n_rows) in u16_configs {
            let nb = usize::from(num_bins);
            let bins: Vec<u16> = (0..n_rows).map(|r| ((r * 131 + 17) % nb) as u16).collect();
            let grads = build_extreme_grads(n_rows, 0x0614_1616 ^ u64::from(num_bins));
            let idx: Vec<u32> = (0..n_rows as u32)
                .map(|i| (i.wrapping_mul(31) + 11) % (n_rows as u32))
                .collect();

            let mut hs = vec![HistBin::zero(); nb];
            let mut cs = vec![0u32; nb];
            let mut ha = vec![HistBin::zero(); nb];
            let mut ca = vec![0u32; nb];

            build_histogram_dense_u16_contiguous(
                &bins,
                0..n_rows,
                &grads,
                num_bins,
                &mut hs,
                &mut cs,
                KernelBackend::Scalar,
            )
            .unwrap();
            build_histogram_dense_u16_contiguous(
                &bins,
                0..n_rows,
                &grads,
                num_bins,
                &mut ha,
                &mut ca,
                KernelBackend::Avx2,
            )
            .unwrap();
            assert_eq!(cs, ca);
            assert_hist_bit_exact(&hs, &ha, &format!("m6_t14 u16 contig nb={num_bins}"));

            build_histogram_dense_u16_indexed(
                &bins,
                &idx,
                &grads,
                num_bins,
                &mut hs,
                &mut cs,
                KernelBackend::Scalar,
            )
            .unwrap();
            build_histogram_dense_u16_indexed(
                &bins,
                &idx,
                &grads,
                num_bins,
                &mut ha,
                &mut ca,
                KernelBackend::Avx2,
            )
            .unwrap();
            assert_eq!(cs, ca);
            assert_hist_bit_exact(&hs, &ha, &format!("m6_t14 u16 indexed nb={num_bins}"));
        }
    }

    #[test]
    fn m6_t15_det_multi_block_column_sparse_parity() {
        let n_rows = if cfg!(miri) { 120usize } else { 320usize };
        let b_row = 11usize;

        let grads: Vec<GradHess> = (0..n_rows)
            .map(|r| {
                let g = if r == 77 {
                    1.0e9f32
                } else if r == 78 {
                    -1.0e9f32
                } else {
                    ((r as f32) * 0.29 - 9.25) * if r % 2 == 0 { 1.0 } else { -1.0 }
                };
                let h = ((r % 19) as f32) * 0.04 + 0.01;
                GradHess::new(g, h)
            })
            .collect();

        // Build 5 column cases:
        // 1) SparseU8 small (nb=24 < 64 -> full-block mode)
        // 2) SparseU8 touched (nb=128 >= 64 -> touched-bin + overflow blocks)
        // 3) SparseU16 touched (nb=300 >= 64 -> touched-bin + overflow blocks)
        // 4) DenseU8 (nb=16)
        // 5) Trivial (nb=1)
        let make_sparse_u8 = |nb: u16, mfb: u16| -> (FeatureColumn, FeatureColumnMeta) {
            let mut rids = AlignedVec::<u32, 64>::try_with_capacity(n_rows).unwrap();
            let mut bins = AlignedVec::<u8, 64>::try_with_capacity(n_rows).unwrap();
            for r in 0..n_rows {
                // Leave [0..20) and [40..60) empty; create sparse hits in [20..40) and
                // dense >32 distinct bin hits in [60..n_rows) to trigger both touched and overflow!
                if r < 20 || (40..60).contains(&r) {
                    continue;
                }
                let hit = if r < 40 {
                    r % 5 == 0
                } else {
                    r % 2 == 0 || (70..115).contains(&r)
                };
                if hit {
                    let raw = ((r * 3 + 1) % usize::from(nb - 1)) as u16;
                    let b = raw + u16::from(raw >= mfb);
                    rids.try_push(r as u32).unwrap();
                    bins.try_push(b as u8).unwrap();
                }
            }
            let meta = make_meta(nb, mfb, false);
            (
                FeatureColumn::SparseU8 {
                    num_rows: n_rows,
                    row_indices: rids,
                    bins,
                    most_freq_bin: mfb as u8,
                },
                meta,
            )
        };

        let make_sparse_u16 = |nb: u16, mfb: u16| -> (FeatureColumn, FeatureColumnMeta) {
            let mut rids = AlignedVec::<u32, 64>::try_with_capacity(n_rows).unwrap();
            let mut bins = AlignedVec::<u16, 64>::try_with_capacity(n_rows).unwrap();
            for r in 0..n_rows {
                if r < 20 || (40..60).contains(&r) {
                    continue;
                }
                let hit = if r < 40 {
                    r % 6 == 0
                } else {
                    r % 2 == 0 || (70..115).contains(&r)
                };
                if hit {
                    let raw = ((r * 7 + 5) % usize::from(nb - 1)) as u16;
                    let b = raw + u16::from(raw >= mfb);
                    rids.try_push(r as u32).unwrap();
                    bins.try_push(b).unwrap();
                }
            }
            let meta = make_meta(nb, mfb, false);
            (
                FeatureColumn::SparseU16 {
                    num_rows: n_rows,
                    row_indices: rids,
                    bins,
                    most_freq_bin: mfb,
                },
                meta,
            )
        };

        let mut dense_bins = AlignedVec::<u8, 64>::try_with_capacity(n_rows).unwrap();
        for r in 0..n_rows {
            dense_bins.try_push((r % 16) as u8).unwrap();
        }
        let dense_col = FeatureColumn::DenseU8 { bins: dense_bins };
        let dense_meta = make_meta(16, 0, false);
        let trivial_col = FeatureColumn::Trivial { num_rows: n_rows };
        let trivial_meta = make_meta(1, 0, true);

        let (sp8_sm, sp8_sm_m) = make_sparse_u8(24, 3);
        let (sp8_lg, sp8_lg_m) = make_sparse_u8(128, 7);
        let (sp16, sp16_m) = make_sparse_u16(300, 150);

        let cases: [(&str, &FeatureColumn, &FeatureColumnMeta); 5] = [
            ("SparseU8_24", &sp8_sm, &sp8_sm_m),
            ("SparseU8_128", &sp8_lg, &sp8_lg_m),
            ("SparseU16_300", &sp16, &sp16_m),
            ("DenseU8_16", &dense_col, &dense_meta),
            ("Trivial", &trivial_col, &trivial_meta),
        ];

        // Sorted indices with duplicate bagged rows straddling block boundary `b_row = 11`.
        let mut dup_sorted: Vec<u32> = Vec::new();
        for r in 0..n_rows {
            if r % 2 == 0 || r == 77 || r == 78 {
                dup_sorted.push(r as u32);
            }
            #[allow(clippy::manual_is_multiple_of)]
            if dup_sorted.len() % b_row == 0 && !dup_sorted.is_empty() {
                let last = dup_sorted[dup_sorted.len() - 1];
                dup_sorted.push(last);
                dup_sorted.push(last);
            }
        }
        let empty_sorted: Vec<u32> = (0..18u32).collect();
        let unsorted: Vec<u32> = (0..n_rows.min(80))
            .map(|k| ((k * 19 + 5) % n_rows) as u32)
            .collect();

        for (label, col, meta) in cases {
            let nb = usize::from(meta.num_bins);

            // Error checks: b_row == 0 and bad block_totals length.
            let mut tmp_h = vec![HistBin::zero(); nb];
            let mut tmp_c = vec![0u32; nb];
            let mut out_h = vec![HistBin::zero(); nb];
            let mut out_c = vec![0u32; nb];
            assert!(
                build_column_histogram_det_multi_block_contiguous(
                    col,
                    meta,
                    0..5,
                    &grads[0..5],
                    &[],
                    0,
                    &mut tmp_h,
                    &mut tmp_c,
                    &mut out_h,
                    &mut out_c,
                )
                .is_err()
            );
            assert!(
                build_column_histogram_det_multi_block_indexed(
                    col,
                    meta,
                    &[0, 1],
                    &grads[0..2],
                    Some(true),
                    &[],
                    b_row,
                    &mut tmp_h,
                    &mut tmp_c,
                    &mut out_h,
                    &mut out_c,
                )
                .is_err()
            );

            // Contiguous multi-block parity: empty leaf, whole-leaf sparse empty, full.
            for range in [0..0, 0..18, 0..n_rows] {
                let sub_grads = &grads[range.clone()];
                let n_blk = if sub_grads.is_empty() {
                    0
                } else {
                    sub_grads.len().div_ceil(b_row)
                };
                let block_totals: Vec<HistBin> = (0..n_blk)
                    .map(|b| {
                        let s = b * b_row;
                        let e = (s + b_row).min(sub_grads.len());
                        let mut tot = HistBin::zero();
                        for &gh in &sub_grads[s..e] {
                            tot.accumulate(gh);
                        }
                        tot
                    })
                    .collect();

                let mut ref_h = vec![HistBin::zero(); nb];
                let mut ref_c = vec![0u32; nb];
                let mut ref_tmp_h = vec![HistBin::zero(); nb];
                let mut ref_tmp_c = vec![0u32; nb];
                for (b, &bt) in block_totals.iter().enumerate() {
                    let s = b * b_row;
                    let e = (s + b_row).min(sub_grads.len());
                    build_column_histogram_det_block_contiguous(
                        col,
                        meta,
                        (range.start + s)..(range.start + e),
                        &sub_grads[s..e],
                        bt,
                        &mut ref_tmp_h,
                        &mut ref_tmp_c,
                    )
                    .unwrap();
                    merge_histograms(
                        &mut ref_h,
                        &mut ref_c,
                        &ref_tmp_h,
                        &ref_tmp_c,
                        KernelBackend::Scalar,
                    )
                    .unwrap();
                }

                let dirty = HistBin {
                    sum_grad: -999.0,
                    sum_hess: 999.0,
                };
                let mut got_h = vec![dirty; nb];
                let mut got_c = vec![999u32; nb];
                let mut got_tmp_h = vec![dirty; nb];
                let mut got_tmp_c = vec![888u32; nb];
                build_column_histogram_det_multi_block_contiguous(
                    col,
                    meta,
                    range.clone(),
                    sub_grads,
                    &block_totals,
                    b_row,
                    &mut got_tmp_h,
                    &mut got_tmp_c,
                    &mut got_h,
                    &mut got_c,
                )
                .unwrap();

                assert_eq!(ref_c, got_c, "{label} contig {range:?} counts");
                assert_hist_bit_exact(&ref_h, &got_h, &format!("{label} contig {range:?}"));
            }

            // Indexed multi-block parity: dup_sorted, empty_sorted, unsorted_false, unsorted_auto.
            for (idx_label, idxs, known_sorted) in [
                ("dup_sorted", dup_sorted.as_slice(), Some(true)),
                ("empty_sorted", empty_sorted.as_slice(), Some(true)),
                ("unsorted_false", unsorted.as_slice(), Some(false)),
                ("unsorted_auto", unsorted.as_slice(), None),
            ] {
                let ord_grads: Vec<GradHess> = idxs.iter().map(|&r| grads[r as usize]).collect();
                let n_blk = idxs.len().div_ceil(b_row);
                let block_totals: Vec<HistBin> = (0..n_blk)
                    .map(|b| {
                        let s = b * b_row;
                        let e = (s + b_row).min(idxs.len());
                        let mut tot = HistBin::zero();
                        for &gh in &ord_grads[s..e] {
                            tot.accumulate(gh);
                        }
                        tot
                    })
                    .collect();

                let mut ref_h = vec![HistBin::zero(); nb];
                let mut ref_c = vec![0u32; nb];
                let mut ref_tmp_h = vec![HistBin::zero(); nb];
                let mut ref_tmp_c = vec![0u32; nb];
                for (b, &bt) in block_totals.iter().enumerate() {
                    let s = b * b_row;
                    let e = (s + b_row).min(idxs.len());
                    build_column_histogram_det_block_indexed(
                        col,
                        meta,
                        &idxs[s..e],
                        &ord_grads[s..e],
                        known_sorted,
                        bt,
                        &mut ref_tmp_h,
                        &mut ref_tmp_c,
                    )
                    .unwrap();
                    merge_histograms(
                        &mut ref_h,
                        &mut ref_c,
                        &ref_tmp_h,
                        &ref_tmp_c,
                        KernelBackend::Scalar,
                    )
                    .unwrap();
                }

                let dirty = HistBin {
                    sum_grad: -444.0,
                    sum_hess: 444.0,
                };
                let mut got_h = vec![dirty; nb];
                let mut got_c = vec![777u32; nb];
                let mut got_tmp_h = vec![dirty; nb];
                let mut got_tmp_c = vec![666u32; nb];
                build_column_histogram_det_multi_block_indexed(
                    col,
                    meta,
                    idxs,
                    &ord_grads,
                    known_sorted,
                    &block_totals,
                    b_row,
                    &mut got_tmp_h,
                    &mut got_tmp_c,
                    &mut got_h,
                    &mut got_c,
                )
                .unwrap();

                assert_eq!(ref_c, got_c, "{label} idx {idx_label} counts");
                assert_hist_bit_exact(&ref_h, &got_h, &format!("{label} idx {idx_label}"));
            }
        }
    }

    #[test]
    fn grad_hess_f64_histograms_preserve_extreme_scales_and_det_bit_identity() {
        use crate::arena::AlignedVec;
        use crate::types::FeatureKind;

        let n = 67usize;
        // Sub-f32 micro gradients (1e-50) + macro Hessians (1e40) impossible in f32!
        let grads: Vec<GradHessF64> = (0..n)
            .map(|i| {
                let sign = if i % 2 == 0 { 1.0 } else { -1.0 };
                GradHessF64::new(
                    sign * (1e-50 * (i as f64 + 1.0)),
                    1e40 * (1.0 + 0.01 * i as f64),
                )
            })
            .collect();
        let mut leaf_total = HistBin::zero();
        for &g in &grads {
            leaf_total.accumulate_f64(g);
        }

        // Test parallel gather_ordered_grads_f64.
        let pool1 = ThreadPool::new(1).unwrap();
        let pool2 = ThreadPool::new(2).unwrap();
        let indices: Vec<u32> = (0..n as u32).rev().collect();
        let mut buf1 = OrderedGradBufF64::try_new(n).unwrap();
        let mut buf2 = OrderedGradBufF64::try_new(n).unwrap();
        let g1 = gather_ordered_grads_f64(&mut buf1, &grads, &indices, &pool1)
            .unwrap()
            .to_vec();
        let g2 = gather_ordered_grads_f64(&mut buf2, &grads, &indices, &pool2)
            .unwrap()
            .to_vec();
        assert_eq!(g1, g2);
        assert_eq!(g1[0], grads[n - 1]);

        // Build DenseU4, DenseU8, DenseU16, SparseU8 columns.
        let mut u4_packed = AlignedVec::<u8, 64>::try_zeroed(n.div_ceil(2)).unwrap();
        for r in 0..n {
            let b = (r % 5) as u8;
            if (r & 1) == 0 {
                u4_packed.as_mut_slice()[r >> 1] |= b;
            } else {
                u4_packed.as_mut_slice()[r >> 1] |= b << 4;
            }
        }
        let col_u4 = FeatureColumn::DenseU4 {
            num_rows: n,
            packed_bins: u4_packed,
        };
        let make_meta = |num_bins: u16, sparse_rate: f64| FeatureColumnMeta {
            kind: FeatureKind::Numerical,
            num_bins,
            default_bin: 0,
            most_freq_bin: 0,
            missing_bin: None,
            has_missing: false,
            is_trivial: num_bins == 1,
            sparse_rate,
        };
        let meta_u4 = make_meta(5, 0.2);

        let mut u8_bins = AlignedVec::<u8, 64>::try_zeroed(n).unwrap();
        for (r, slot) in u8_bins.as_mut_slice().iter_mut().enumerate() {
            *slot = (r % 9) as u8;
        }
        let col_u8 = FeatureColumn::DenseU8 { bins: u8_bins };
        let meta_u8 = make_meta(9, 0.12);

        let mut u16_bins = AlignedVec::<u16, 64>::try_zeroed(n).unwrap();
        for (r, slot) in u16_bins.as_mut_slice().iter_mut().enumerate() {
            *slot = (r % 17) as u16;
        }
        let col_u16 = FeatureColumn::DenseU16 { bins: u16_bins };
        let meta_u16 = make_meta(17, 0.06);

        let mut sp_rows = AlignedVec::<u32, 64>::try_with_capacity(n).unwrap();
        let mut sp_bins = AlignedVec::<u8, 64>::try_with_capacity(n).unwrap();
        for r in 0..n {
            if r % 4 == 1 {
                sp_rows.try_push(r as u32).unwrap();
                sp_bins.try_push(((r % 3) + 1) as u8).unwrap();
            }
        }
        let col_sp = FeatureColumn::SparseU8 {
            num_rows: n,
            row_indices: sp_rows,
            bins: sp_bins,
            most_freq_bin: 0,
        };
        let meta_sp = make_meta(4, 0.75);

        for (col, meta) in [
            (&col_u4, &meta_u4),
            (&col_u8, &meta_u8),
            (&col_u16, &meta_u16),
            (&col_sp, &meta_sp),
        ] {
            let nb = usize::from(meta.num_bins);
            let mut h_c = vec![HistBin::zero(); nb];
            let mut c_c = vec![0u32; nb];
            build_column_histogram_contiguous_f64(
                col,
                meta,
                0..n,
                &grads,
                leaf_total,
                &mut h_c,
                &mut c_c,
                KernelBackend::Auto,
            )
            .unwrap();

            let mut h_i = vec![HistBin::zero(); nb];
            let mut c_i = vec![0u32; nb];
            build_column_histogram_indexed_f64(
                col,
                meta,
                &indices,
                &g1,
                Some(false),
                leaf_total,
                &mut h_i,
                &mut c_i,
                KernelBackend::Auto,
            )
            .unwrap();
            assert_eq!(c_c, c_i);
            assert!(
                h_c.iter()
                    .any(|b| b.sum_grad != 0.0 && b.sum_grad.abs() < 1e-40)
            );
            assert!(
                h_c.iter()
                    .any(|b| b.sum_hess > 1e40 && b.sum_hess.is_finite())
            );

            // Deterministic single-block vs multi-block 0-ULP parity.
            let b_row = 32usize;
            let block_totals: Vec<HistBin> = (0..n.div_ceil(b_row))
                .map(|b| {
                    let s = b * b_row;
                    let e = (s + b_row).min(n);
                    let mut tot = HistBin::zero();
                    for &gh in &grads[s..e] {
                        tot.accumulate_f64(gh);
                    }
                    tot
                })
                .collect();
            let mut ref_h = vec![HistBin::zero(); nb];
            let mut ref_c = vec![0u32; nb];
            let mut tmp_h = vec![HistBin::zero(); nb];
            let mut tmp_c = vec![0u32; nb];
            for (b, &bt) in block_totals.iter().enumerate() {
                let s = b * b_row;
                let e = (s + b_row).min(n);
                build_column_histogram_det_block_contiguous_f64(
                    col,
                    meta,
                    s..e,
                    &grads[s..e],
                    bt,
                    &mut tmp_h,
                    &mut tmp_c,
                )
                .unwrap();
                merge_histograms(
                    &mut ref_h,
                    &mut ref_c,
                    &tmp_h,
                    &tmp_c,
                    KernelBackend::Scalar,
                )
                .unwrap();
            }

            let mut mb_h = vec![HistBin::zero(); nb];
            let mut mb_c = vec![0u32; nb];
            build_column_histogram_det_multi_block_contiguous_f64(
                col,
                meta,
                0..n,
                &grads,
                &block_totals,
                b_row,
                &mut tmp_h,
                &mut tmp_c,
                &mut mb_h,
                &mut mb_c,
            )
            .unwrap();
            assert_eq!(ref_c, mb_c);
            assert_hist_bit_exact(&ref_h, &mb_h, "f64 det multi-block contiguous");

            // Indexed multi-block parity on ascending subset.
            let asc_idx: Vec<u32> = (0..n as u32).step_by(2).collect();
            let asc_g: Vec<GradHessF64> = asc_idx.iter().map(|&r| grads[r as usize]).collect();
            let idx_totals: Vec<HistBin> = (0..asc_idx.len().div_ceil(b_row))
                .map(|b| {
                    let s = b * b_row;
                    let e = (s + b_row).min(asc_idx.len());
                    let mut tot = HistBin::zero();
                    for &gh in &asc_g[s..e] {
                        tot.accumulate_f64(gh);
                    }
                    tot
                })
                .collect();
            let mut ref_ih = vec![HistBin::zero(); nb];
            let mut ref_ic = vec![0u32; nb];
            for (b, &bt) in idx_totals.iter().enumerate() {
                let s = b * b_row;
                let e = (s + b_row).min(asc_idx.len());
                build_column_histogram_det_block_indexed_f64(
                    col,
                    meta,
                    &asc_idx[s..e],
                    &asc_g[s..e],
                    Some(true),
                    bt,
                    &mut tmp_h,
                    &mut tmp_c,
                )
                .unwrap();
                merge_histograms(
                    &mut ref_ih,
                    &mut ref_ic,
                    &tmp_h,
                    &tmp_c,
                    KernelBackend::Scalar,
                )
                .unwrap();
            }
            let mut mb_ih = vec![HistBin::zero(); nb];
            let mut mb_ic = vec![0u32; nb];
            build_column_histogram_det_multi_block_indexed_f64(
                col,
                meta,
                &asc_idx,
                &asc_g,
                Some(true),
                &idx_totals,
                b_row,
                &mut tmp_h,
                &mut tmp_c,
                &mut mb_ih,
                &mut mb_ic,
            )
            .unwrap();
            assert_eq!(ref_ic, mb_ic);
            assert_hist_bit_exact(&ref_ih, &mb_ih, "f64 det multi-block indexed");
        }
    }

    fn assert_winner_bit_exact(
        a: Option<UnconstrainedSplitWinner>,
        b: Option<UnconstrainedSplitWinner>,
        ctx: &str,
    ) {
        match (a, b) {
            (None, None) => {}
            (Some(wa), Some(wb)) => {
                assert_eq!(wa.threshold_bin, wb.threshold_bin, "{ctx}: threshold_bin");
                assert_eq!(wa.left_count, wb.left_count, "{ctx}: left_count");
                assert_eq!(
                    wa.gain.to_bits(),
                    wb.gain.to_bits(),
                    "{ctx}: gain ({} vs {})",
                    wa.gain,
                    wb.gain
                );
                assert_eq!(
                    wa.left_sum.sum_grad.to_bits(),
                    wb.left_sum.sum_grad.to_bits(),
                    "{ctx}: left_sum.sum_grad"
                );
                assert_eq!(
                    wa.left_sum.sum_hess.to_bits(),
                    wb.left_sum.sum_hess.to_bits(),
                    "{ctx}: left_sum.sum_hess"
                );
                assert_eq!(
                    wa.right_sum.sum_grad.to_bits(),
                    wb.right_sum.sum_grad.to_bits(),
                    "{ctx}: right_sum.sum_grad"
                );
                assert_eq!(
                    wa.right_sum.sum_hess.to_bits(),
                    wb.right_sum.sum_hess.to_bits(),
                    "{ctx}: right_sum.sum_hess"
                );
            }
            (lhs, rhs) => panic!("{ctx}: winner mismatch: lhs={lhs:?}, rhs={rhs:?}"),
        }
    }

    #[allow(clippy::too_many_arguments)]
    fn check_split_scan_backends(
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
        }
        scalar
    }

    /// Independent naive reference calling `right_sum_exact_suffix` directly on every
    /// cancellation.
    #[allow(clippy::too_many_arguments)]
    fn naive_unpruned_split_reference(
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
        if k_fin <= 1 {
            return None;
        }
        let eff_min_samples = min_child_samples.max(1);
        let mut best: Option<UnconstrainedSplitWinner> = None;
        let mut best_gain = gain_threshold;
        let mut lsum = HistBin::zero();
        let mut lcnt = 0u32;
        for t in 0..k_fin - 1 {
            let c = counts[t];
            if c == 0 {
                continue;
            }
            lsum.add_assign(hist[t]);
            lcnt = lcnt.saturating_add(c);
            if lcnt < eff_min_samples {
                continue;
            }
            let Some(rcnt) = parent_count.checked_sub(lcnt) else {
                break;
            };
            if rcnt < eff_min_samples {
                break;
            }
            let diff = HistBin::subtract(parent_sum, lsum);
            let rsum = if !check_bin_cancellation(parent_sum, lsum, diff) {
                diff
            } else {
                right_sum_exact_suffix(hist, counts, t + 1, k_fin)
            };
            if !child_sum_valid(lsum.sum_grad, lsum.sum_hess, min_child_weight)
                || !child_sum_valid(rsum.sum_grad, rsum.sum_hess, min_child_weight)
            {
                continue;
            }
            let dl = lsum.sum_hess + reg_lambda;
            let dr = rsum.sum_hess + reg_lambda;
            let g = (lsum.sum_grad * lsum.sum_grad) / dl + (rsum.sum_grad * rsum.sum_grad) / dr
                - parent_gain;
            if g > best_gain
                && g.is_finite()
                && ((dl >= 1.0 && dr >= 1.0)
                    || ((-lsum.sum_grad / dl).is_finite() && (-rsum.sum_grad / dr).is_finite()))
            {
                best_gain = g;
                best = Some(UnconstrainedSplitWinner {
                    gain: g,
                    threshold_bin: t as u16,
                    left_count: lcnt,
                    left_sum: lsum,
                    right_sum: rsum,
                });
            }
        }
        best
    }

    #[test]
    fn scan_unconstrained_numerical_split_validation_and_edge_cases() {
        // Shape mismatches rejected.
        let h = [HistBin::zero(); 3];
        let c = [1u32; 3];
        assert!(matches!(
            scan_unconstrained_numerical_split(
                &h[..2],
                &c,
                3,
                HistBin::zero(),
                3,
                0.0,
                0.0,
                1,
                0.0,
                1.0,
                KernelBackend::Auto
            ),
            Err(ArborError::ShapeMismatch {
                context: "scan_unconstrained_numerical_split",
                expected: 3,
                actual: 2
            })
        ));
        assert!(matches!(
            scan_unconstrained_numerical_split(
                &h,
                &c[..1],
                3,
                HistBin::zero(),
                3,
                0.0,
                0.0,
                1,
                0.0,
                1.0,
                KernelBackend::Auto
            ),
            Err(ArborError::ShapeMismatch {
                context: "scan_unconstrained_numerical_split",
                expected: 3,
                actual: 1
            })
        ));

        // k_fin <= 1 returns Ok(None).
        assert_eq!(
            check_split_scan_backends(
                &h,
                &c,
                0,
                HistBin::zero(),
                0,
                0.0,
                0.0,
                1,
                0.0,
                1.0,
                "k_fin=0"
            ),
            None
        );
        assert_eq!(
            check_split_scan_backends(
                &h,
                &c,
                1,
                HistBin::zero(),
                1,
                0.0,
                0.0,
                1,
                0.0,
                1.0,
                "k_fin=1"
            ),
            None
        );

        // Exact boundary min_child_samples (including 0 -> 1, exact half, > half, u32::MAX).
        let hist4 = [
            HistBin {
                sum_grad: -4.0,
                sum_hess: 2.0,
            },
            HistBin {
                sum_grad: -2.0,
                sum_hess: 2.0,
            },
            HistBin {
                sum_grad: 2.0,
                sum_hess: 2.0,
            },
            HistBin {
                sum_grad: 4.0,
                sum_hess: 2.0,
            },
        ];
        let cnt4 = [2u32, 3, 3, 2];
        let psum4 = HistBin {
            sum_grad: 0.0,
            sum_hess: 8.0,
        };
        for mcs in [0u32, 1, 2, 5, 6, 10, u32::MAX] {
            let w = check_split_scan_backends(
                &hist4,
                &cnt4,
                4,
                psum4,
                10,
                0.0,
                0.0,
                mcs,
                0.0,
                1.0,
                &format!("min_child_samples={mcs}"),
            );
            let r = naive_unpruned_split_reference(
                &hist4, &cnt4, 4, psum4, 10, 0.0, 0.0, mcs, 0.0, 1.0,
            );
            assert_winner_bit_exact(w, r, &format!("naive min_child_samples={mcs}"));
            if mcs == 5 {
                assert_eq!(w.unwrap().threshold_bin, 1);
                assert_eq!(w.unwrap().left_count, 5);
            } else if mcs >= 6 {
                assert_eq!(w, None);
            }
        }

        // Exact tie-breaking: identical gain at bins 0, 1, 2, 3, 4 (within quad and across quad)
        // AND empty `c == 0` bins interspersed.
        let tie_hist = [
            HistBin {
                sum_grad: 1.0,
                sum_hess: 1.0,
            },
            HistBin {
                sum_grad: 0.0,
                sum_hess: 0.0,
            },
            HistBin {
                sum_grad: 0.0,
                sum_hess: 0.0,
            },
            HistBin {
                sum_grad: 0.0,
                sum_hess: 0.0,
            },
            HistBin {
                sum_grad: 0.0,
                sum_hess: 0.0,
            },
            HistBin {
                sum_grad: -1.0,
                sum_hess: 1.0,
            },
        ];
        let tie_cnt = [1u32, 0, 1, 1, 0, 1];
        let tie_psum = HistBin {
            sum_grad: 0.0,
            sum_hess: 2.0,
        };
        let tie_w = check_split_scan_backends(
            &tie_hist,
            &tie_cnt,
            6,
            tie_psum,
            4,
            0.0,
            0.0,
            1,
            0.0,
            1.0,
            "c==0 and equal-gain tie",
        )
        .unwrap();
        // Bin 0, bin 2, and bin 3 all yield identical (gl=1, hl=1, gr=-1, hr=1); earliest bin 0 MUST win.
        assert_eq!(tie_w.threshold_bin, 0);
        assert_eq!(tie_w.left_count, 1);

        // 1e12 outlier cancellation exact fallback across `min_child_weight` thresholds.
        let mut cancel_hist = vec![HistBin::zero(); 16];
        let mut cancel_cnt = vec![0u32; 16];
        cancel_hist[0] = HistBin {
            sum_grad: 1e12,
            sum_hess: 1e12,
        };
        cancel_cnt[0] = 10;
        cancel_hist[1] = HistBin {
            sum_grad: -1e12,
            sum_hess: 1.0,
        };
        cancel_cnt[1] = 10;
        for b in 2..16 {
            cancel_hist[b] = HistBin {
                sum_grad: if b < 10 { 2.0 } else { -2.0 },
                sum_hess: if b < 14 { 0.5 } else { 1e-9 },
            };
            cancel_cnt[b] = 2;
        }
        let mut cancel_psum = HistBin::zero();
        let mut cancel_pcnt = 0u32;
        for b in 0..16 {
            cancel_psum.add_assign(cancel_hist[b]);
            cancel_pcnt += cancel_cnt[b];
        }
        for &mcw in &[0.0_f64, 1e-12, 1e-3, 1.0, 5.0] {
            for &lambda in &[0.0_f64, 1.0] {
                let pg =
                    (cancel_psum.sum_grad * cancel_psum.sum_grad) / (cancel_psum.sum_hess + lambda);
                let w = check_split_scan_backends(
                    &cancel_hist,
                    &cancel_cnt,
                    16,
                    cancel_psum,
                    cancel_pcnt,
                    pg,
                    0.0,
                    1,
                    mcw,
                    lambda,
                    &format!("1e12 cancellation mcw={mcw} lambda={lambda}"),
                );
                let r = naive_unpruned_split_reference(
                    &cancel_hist,
                    &cancel_cnt,
                    16,
                    cancel_psum,
                    cancel_pcnt,
                    pg,
                    0.0,
                    1,
                    mcw,
                    lambda,
                );
                assert_winner_bit_exact(
                    w,
                    r,
                    &format!("1e12 cancellation naive mcw={mcw} lambda={lambda}"),
                );
            }
        }

        // Row-order `leaf_total` vs bin-bucketed `hist` rounding drift regression (N = 2,048 rows):
        // 4 rows in bin 0 with hess = 2^38 (`sum_hess = 2^40`), 2,043 rows in bin 1 with
        // hess = 2^-15 (0.5 ULP(2^38), tie-to-even), and 1 row in bin 2 with hess = 2^-15.
        // Row-order `parent_sum` swallows every 2^-15 (`parent_sum.sum_hess = 2^40`), while the
        // exact bin suffix `hist[1] + hist[2] = 2044 * 2^-15 = 0.0623779296875 >= 0.05`.
        // At `t = 0`, `diff.sum_hess = 0.0` triggers cancellation and MUST fall back to
        // `right_sum_exact_suffix` and accept `t = 0` identically across Scalar, Avx2, and naive.
        {
            const H_BIG: f64 = (1u64 << 38) as f64; // 2^38 (f32-exact)
            const H_TOTAL: f64 = (1u64 << 40) as f64; // 2^40
            const H_SMALL: f64 = 1.0 / (1u32 << 15) as f64; // 2^-15 = 0.5 ULP(2^38)
            let mut row_order_parent = HistBin::zero();
            for _ in 0..4 {
                row_order_parent.add_assign(HistBin {
                    sum_grad: 0.0,
                    sum_hess: H_BIG,
                });
            }
            for _ in 0..2_044 {
                row_order_parent.add_assign(HistBin {
                    sum_grad: 1.0,
                    sum_hess: H_SMALL,
                });
            }
            assert_eq!(row_order_parent.sum_hess, H_TOTAL);
            assert_eq!(row_order_parent.sum_grad, 2_044.0);

            let drift_hist = [
                HistBin {
                    sum_grad: 0.0,
                    sum_hess: H_TOTAL,
                },
                HistBin {
                    sum_grad: 2_043.0,
                    sum_hess: 2_043.0 * H_SMALL,
                },
                HistBin {
                    sum_grad: 1.0,
                    sum_hess: H_SMALL,
                },
            ];
            let drift_cnt = [4u32, 2_043, 1];
            let min_child_weight = 0.05;
            let reg_lambda = 1.0;
            let parent_gain = (row_order_parent.sum_grad * row_order_parent.sum_grad)
                / (row_order_parent.sum_hess + reg_lambda);

            let w = check_split_scan_backends(
                &drift_hist,
                &drift_cnt,
                3,
                row_order_parent,
                2_048,
                parent_gain,
                0.0,
                1,
                min_child_weight,
                reg_lambda,
                "2048-row 2^40 row-order drift regression",
            );
            let r = naive_unpruned_split_reference(
                &drift_hist,
                &drift_cnt,
                3,
                row_order_parent,
                2_048,
                parent_gain,
                0.0,
                1,
                min_child_weight,
                reg_lambda,
            );
            assert_winner_bit_exact(w, r, "2048-row 2^40 row-order drift vs naive");
            let win = w.expect("t = 0 must be accepted via exact suffix fallback");
            assert_eq!(win.threshold_bin, 0);
            assert_eq!(win.left_count, 4);
            assert_eq!(win.right_sum.sum_hess, 2_044.0 * H_SMALL);
        }

        // Subnormal dl / dr with reg_lambda == 0.0:
        // Case A: finite gain AND finite (-gl/dl), (-gr/dr) -> accepted.
        // Case B: finite gain (1e300) BUT non-finite (-gl/dl = -inf) -> rejected!
        let sub_a_hist = [
            HistBin {
                sum_grad: 1e-160,
                sum_hess: 1e-320,
            },
            HistBin {
                sum_grad: -1.0,
                sum_hess: 1.0,
            },
        ];
        let sub_b_hist = [
            HistBin {
                sum_grad: 1e-10,
                sum_hess: 1e-320,
            },
            HistBin {
                sum_grad: -1.0,
                sum_hess: 1.0,
            },
        ];
        let sub_cnt = [1u32, 1];
        let sub_a_psum = HistBin {
            sum_grad: 1e-160 - 1.0,
            sum_hess: 1.0 + 1e-320,
        };
        let sub_b_psum = HistBin {
            sum_grad: 1e-10 - 1.0,
            sum_hess: 1.0 + 1e-320,
        };
        let wa = check_split_scan_backends(
            &sub_a_hist,
            &sub_cnt,
            2,
            sub_a_psum,
            2,
            0.0,
            0.0,
            1,
            0.0,
            0.0,
            "subnormal finite leaf weight",
        );
        assert!(wa.is_some());
        let wb = check_split_scan_backends(
            &sub_b_hist,
            &sub_cnt,
            2,
            sub_b_psum,
            2,
            0.0,
            0.0,
            1,
            0.0,
            0.0,
            "subnormal infinite leaf weight",
        );
        assert_eq!(wb, None);

        // Adversarial NaN / ±inf / ±0.0 / negative & degenerate synthetic bins.
        let weird_vals = [
            0.0_f64,
            -0.0,
            1.0,
            -1.0,
            f64::MIN_POSITIVE,
            1e-320,
            1e150,
            1e300,
            f64::INFINITY,
            f64::NEG_INFINITY,
            f64::NAN,
        ];
        let mut adv_hist = Vec::with_capacity(weird_vals.len());
        let mut adv_cnt = Vec::with_capacity(weird_vals.len());
        for (i, &v) in weird_vals.iter().enumerate() {
            adv_hist.push(HistBin {
                sum_grad: v,
                sum_hess: weird_vals[(i * 3 + 2) % weird_vals.len()],
            });
            adv_cnt.push(if i % 4 == 1 { 0 } else { 2 });
        }
        for &pg in &[0.0, -0.0, 1.0, f64::INFINITY, f64::NEG_INFINITY, f64::NAN] {
            for &gt in &[0.0, -0.0, -10.0, 1e-12, f64::NEG_INFINITY, f64::NAN] {
                for &mcw in &[0.0, 1.0, f64::INFINITY, f64::NAN] {
                    for &lam in &[0.0, 1.0, f64::NAN] {
                        let psum = HistBin {
                            sum_grad: pg,
                            sum_hess: if pg.is_finite() { 5.0 } else { pg },
                        };
                        let _ = check_split_scan_backends(
                            &adv_hist,
                            &adv_cnt,
                            adv_hist.len(),
                            psum,
                            20,
                            pg,
                            gt,
                            1,
                            mcw,
                            lam,
                            "adversarial float/synthetic",
                        );
                    }
                }
            }
        }
    }

    #[test]
    fn scan_unconstrained_numerical_split_zero_ulp_sweep_k_fin_0_to_300() {
        let mut rng = Xoshiro256PlusPlus::from_seed(0xC0DE_5EED_0300);
        let k_list: Vec<usize> = if cfg!(miri) {
            let mut ks: Vec<usize> = (0..=18).collect();
            ks.extend_from_slice(&[31, 32, 33, 64, 129, 255, 256, 300]);
            ks
        } else {
            (0..=300).collect()
        };

        for k_fin in k_list {
            let mut hist = vec![HistBin::zero(); k_fin];
            let mut counts = vec![0u32; k_fin];
            let mut psum = HistBin::zero();
            let mut pcnt = 0u32;

            for b in 0..k_fin {
                // Mix dense runs, sparse gaps (`c == 0`), small right-tail hessians, and occasional outliers.
                let empty = (k_fin % 3 == 0 && b % 5 == 2) || (k_fin % 7 == 0 && b % 2 == 1);
                if empty {
                    continue;
                }
                let c = (rng.next_usize_below(6) + 1) as u32;
                let g = (rng.next_f64() - 0.5) * 20.0;
                let h = if b + 4 >= k_fin && k_fin % 4 == 1 {
                    1e-7 * (rng.next_f64() + 0.1)
                } else {
                    rng.next_f64() * 3.0 + 1e-4
                };
                hist[b] = HistBin {
                    sum_grad: g,
                    sum_hess: h,
                };
                counts[b] = c;
                psum.add_assign(hist[b]);
                pcnt += c;
            }

            let reg_lambda = if k_fin % 5 == 0 { 0.0 } else { 1.0 };
            let min_child_weight = if k_fin % 2 == 0 { 0.0 } else { 1e-3 };
            let min_child_samples = (k_fin as u32 % 4) + 1;
            let parent_gain = if psum.sum_hess + reg_lambda > 0.0 {
                (psum.sum_grad * psum.sum_grad) / (psum.sum_hess + reg_lambda)
            } else {
                0.0
            };

            let w = check_split_scan_backends(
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
                &format!("sweep k_fin={k_fin}"),
            );
            let r = naive_unpruned_split_reference(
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
            );
            assert_winner_bit_exact(w, r, &format!("sweep naive k_fin={k_fin}"));
        }
    }

    #[test]
    fn kernel_backend_avx512_resolution_and_parity_with_avx2_and_scalar() {
        assert_eq!(
            KernelBackend::Scalar.resolve().unwrap(),
            KernelBackend::Scalar
        );
        if is_avx512_available() {
            assert!(is_avx2_available());
            assert_eq!(
                KernelBackend::Auto.resolve().unwrap(),
                KernelBackend::Avx512
            );
            assert_eq!(
                KernelBackend::Avx512.resolve().unwrap(),
                KernelBackend::Avx512
            );
            assert_eq!(KernelBackend::Avx2.resolve().unwrap(), KernelBackend::Avx2);
        } else {
            assert!(matches!(
                KernelBackend::Avx512.resolve(),
                Err(ArborError::InvalidConfig {
                    field: "backend",
                    ..
                })
            ));
            let expected = if is_avx2_available() {
                KernelBackend::Avx2
            } else {
                KernelBackend::Scalar
            };
            assert_eq!(KernelBackend::Auto.resolve().unwrap(), expected);
            return;
        }

        // Verify 0-ULP parity of KernelBackend::Avx512 against Scalar and Avx2 across
        // dense u4/u8/u16 histogram builders, merge, guarded subtraction, and split scan.
        let n = 131usize;
        let mut rng = Xoshiro256PlusPlus::from_seed(0xA512_0001);
        let grads: Vec<GradHess> = (0..n)
            .map(|_| {
                GradHess::new(
                    (rng.next_f64() - 0.5) as f32 * 4.0,
                    rng.next_f64() as f32 + 0.1,
                )
            })
            .collect();

        // DenseU8
        let bins_u8: Vec<u8> = (0..n).map(|_| rng.next_usize_below(32) as u8).collect();
        let (mut hs, mut cs) = (vec![HistBin::zero(); 32], vec![0u32; 32]);
        let (mut h2, mut c2) = (vec![HistBin::zero(); 32], vec![0u32; 32]);
        let (mut h5, mut c5) = (vec![HistBin::zero(); 32], vec![0u32; 32]);
        build_histogram_dense_u8_contiguous(
            &bins_u8,
            &grads,
            32,
            &mut hs,
            &mut cs,
            KernelBackend::Scalar,
        )
        .unwrap();
        build_histogram_dense_u8_contiguous(
            &bins_u8,
            &grads,
            32,
            &mut h2,
            &mut c2,
            KernelBackend::Avx2,
        )
        .unwrap();
        build_histogram_dense_u8_contiguous(
            &bins_u8,
            &grads,
            32,
            &mut h5,
            &mut c5,
            KernelBackend::Avx512,
        )
        .unwrap();
        assert_eq!(cs, c5);
        assert_eq!(c2, c5);
        for i in 0..32 {
            assert_eq!(hs[i].sum_grad.to_bits(), h5[i].sum_grad.to_bits());
            assert_eq!(hs[i].sum_hess.to_bits(), h5[i].sum_hess.to_bits());
            assert_eq!(h2[i].sum_grad.to_bits(), h5[i].sum_grad.to_bits());
            assert_eq!(h2[i].sum_hess.to_bits(), h5[i].sum_hess.to_bits());
        }

        // DenseU4
        let packed_u4: Vec<u8> = (0..n.div_ceil(2))
            .map(|idx| {
                let lo = (rng.next_usize_below(16) as u8) & 0x0F;
                let hi = if 2 * idx + 1 < n {
                    (rng.next_usize_below(16) as u8) & 0x0F
                } else {
                    0
                };
                lo | (hi << 4)
            })
            .collect();
        let (mut u4s, mut cu4s) = (vec![HistBin::zero(); 16], vec![0u32; 16]);
        let (mut u45, mut cu45) = (vec![HistBin::zero(); 16], vec![0u32; 16]);
        build_histogram_dense_u4_contiguous(
            &packed_u4,
            n,
            0..n,
            &grads,
            16,
            &mut u4s,
            &mut cu4s,
            KernelBackend::Scalar,
        )
        .unwrap();
        build_histogram_dense_u4_contiguous(
            &packed_u4,
            n,
            0..n,
            &grads,
            16,
            &mut u45,
            &mut cu45,
            KernelBackend::Avx512,
        )
        .unwrap();
        assert_eq!(cu4s, cu45);
        for i in 0..16 {
            assert_eq!(u4s[i].sum_grad.to_bits(), u45[i].sum_grad.to_bits());
            assert_eq!(u4s[i].sum_hess.to_bits(), u45[i].sum_hess.to_bits());
        }

        // DenseU16
        let bins_u16: Vec<u16> = (0..n).map(|_| rng.next_usize_below(64) as u16).collect();
        let (mut u16s, mut cu16s) = (vec![HistBin::zero(); 64], vec![0u32; 64]);
        let (mut u165, mut cu165) = (vec![HistBin::zero(); 64], vec![0u32; 64]);
        build_histogram_dense_u16_contiguous(
            &bins_u16,
            0..n,
            &grads,
            64,
            &mut u16s,
            &mut cu16s,
            KernelBackend::Scalar,
        )
        .unwrap();
        build_histogram_dense_u16_contiguous(
            &bins_u16,
            0..n,
            &grads,
            64,
            &mut u165,
            &mut cu165,
            KernelBackend::Avx512,
        )
        .unwrap();
        assert_eq!(cu16s, cu165);
        for i in 0..64 {
            assert_eq!(u16s[i].sum_grad.to_bits(), u165[i].sum_grad.to_bits());
            assert_eq!(u16s[i].sum_hess.to_bits(), u165[i].sum_hess.to_bits());
        }

        // Merge + Subtract + Split scan
        let mut ms = hs.clone();
        let mut mcs = cs.clone();
        let mut m5 = h5.clone();
        let mut mc5 = c5.clone();
        merge_histograms(&mut ms, &mut mcs, &hs, &cs, KernelBackend::Scalar).unwrap();
        merge_histograms(&mut m5, &mut mc5, &h5, &c5, KernelBackend::Avx512).unwrap();
        assert_eq!(mcs, mc5);
        for i in 0..32 {
            assert_eq!(ms[i].sum_grad.to_bits(), m5[i].sum_grad.to_bits());
            assert_eq!(ms[i].sum_hess.to_bits(), m5[i].sum_hess.to_bits());
        }

        let (mut ss, mut scs) = (vec![HistBin::zero(); 32], vec![0u32; 32]);
        let (mut s5, mut sc5) = (vec![HistBin::zero(); 32], vec![0u32; 32]);
        let st_s = subtract_histograms(
            &ms,
            &mcs,
            &hs,
            &cs,
            &mut ss,
            &mut scs,
            KernelBackend::Scalar,
        )
        .unwrap();
        let st_5 = subtract_histograms(
            &m5,
            &mc5,
            &h5,
            &c5,
            &mut s5,
            &mut sc5,
            KernelBackend::Avx512,
        )
        .unwrap();
        assert_eq!(st_s, st_5);
        assert_eq!(scs, sc5);
        for i in 0..32 {
            assert_eq!(ss[i].sum_grad.to_bits(), s5[i].sum_grad.to_bits());
            assert_eq!(ss[i].sum_hess.to_bits(), s5[i].sum_hess.to_bits());
        }

        let mut psum = HistBin::zero();
        let mut pcnt = 0u32;
        for i in 0..32 {
            psum.add_assign(hs[i]);
            pcnt += cs[i];
        }
        let pgain = (psum.sum_grad * psum.sum_grad) / (psum.sum_hess + 1.0);
        let ws = scan_unconstrained_numerical_split(
            &hs,
            &cs,
            32,
            psum,
            pcnt,
            pgain,
            0.0,
            2,
            1e-3,
            1.0,
            KernelBackend::Scalar,
        )
        .unwrap();
        let w2 = scan_unconstrained_numerical_split(
            &hs,
            &cs,
            32,
            psum,
            pcnt,
            pgain,
            0.0,
            2,
            1e-3,
            1.0,
            KernelBackend::Avx2,
        )
        .unwrap();
        let w5 = scan_unconstrained_numerical_split(
            &hs,
            &cs,
            32,
            psum,
            pcnt,
            pgain,
            0.0,
            2,
            1e-3,
            1.0,
            KernelBackend::Avx512,
        )
        .unwrap();
        assert_winner_bit_exact(ws, w5, "avx512 vs scalar split scan");
        assert_winner_bit_exact(w2, w5, "avx512 vs avx2 split scan");
    }

    #[test]
    fn scan_unconstrained_numerical_split_empty_prefix_and_low_count_fast_paths() {
        // 1. Empty prefix fast-forward leaving `scan_len - t <= 8` across `k_fin = 32`.
        let k_fin = 32usize;
        for first_active in [0usize, 20, 23, 24, 28, 30] {
            let mut hist = vec![HistBin::zero(); k_fin];
            let mut counts = vec![0u32; k_fin];
            let mut psum = HistBin::zero();
            let mut pcnt = 0u32;
            for b in first_active..k_fin {
                let g = if b < (first_active + k_fin) / 2 {
                    3.0
                } else {
                    -3.0
                };
                hist[b] = HistBin {
                    sum_grad: g,
                    sum_hess: 1.5,
                };
                counts[b] = 2;
                psum.add_assign(hist[b]);
                pcnt += 2;
            }
            let pg = (psum.sum_grad * psum.sum_grad) / (psum.sum_hess + 1.0);
            let ctx = format!("empty prefix first_active={first_active}");
            let w = check_split_scan_backends(
                &hist, &counts, k_fin, psum, pcnt, pg, 0.0, 2, 0.0, 1.0, &ctx,
            );
            let r = naive_unpruned_split_reference(
                &hist, &counts, k_fin, psum, pcnt, pg, 0.0, 2, 0.0, 1.0,
            );
            assert_winner_bit_exact(w, r, &ctx);
        }

        // 2. Low-count leaf (`parent_count < 2 * eff_min_samples + 4`) with wide `k_fin = 64`.
        let k_wide = 64usize;
        let mut hist = vec![HistBin::zero(); k_wide];
        let mut counts = vec![0u32; k_wide];
        hist[2] = HistBin {
            sum_grad: 5.0,
            sum_hess: 2.0,
        };
        counts[2] = 5;
        hist[30] = HistBin {
            sum_grad: 2.0,
            sum_hess: 1.0,
        };
        counts[30] = 2;
        hist[63] = HistBin {
            sum_grad: -7.0,
            sum_hess: 3.0,
        };
        counts[63] = 6;
        let psum = HistBin {
            sum_grad: 0.0,
            sum_hess: 6.0,
        };
        // parent_count = 13, min_child_samples = 5 => 13 < 2*5 + 4 = 14 (inline scalar fast path)
        let w = check_split_scan_backends(
            &hist,
            &counts,
            k_wide,
            psum,
            13,
            0.0,
            0.0,
            5,
            0.0,
            1.0,
            "low-count leaf fast path",
        );
        let r =
            naive_unpruned_split_reference(&hist, &counts, k_wide, psum, 13, 0.0, 0.0, 5, 0.0, 1.0);
        assert_winner_bit_exact(w, r, "low-count leaf fast path vs naive");
        assert!(w.is_some());
    }

    #[test]
    fn two_buf_four_buf_one_buf_overwrite_and_tile_accum_scalar_vs_avx2_zero_ulp() {
        // Exercises `OneBuf`, `TwoBuf`, and `FourBuf` with `overwrite = true` and `overwrite = false`
        // across `DenseU4` (`num_bins in {2, 7, 16}`), `DenseU8` (`num_bins in {2, 17, 129, 256}`),
        // and `DenseU16` (`num_bins in {2, 257, 384, 512}`), tail lengths `0..37`, and `1..5` tiles,
        // verifying:
        // 1. `0`-ULP `Scalar == Avx2` bit identity on every combination;
        // 2. `OneBuf` multi-tile `overwrite=false` matches an independent naive single-pass `f64`
        //    loop (`for r in 0..n { hist[bin[r]] += gh[r] }`) at `0` ULP!
        let mut rng = Xoshiro256PlusPlus::from_seed(0x2B0F_4B0F_0001);
        let backends: Vec<KernelBackend> = if is_avx2_available() {
            vec![KernelBackend::Scalar, KernelBackend::Avx2]
        } else {
            vec![KernelBackend::Scalar]
        };

        // DenseU8 sweep across bin counts, tile counts 1..=5, and tail lengths 0..37.
        let u8_bins_list: &[u16] = if cfg!(miri) {
            &[2, 17, 256]
        } else {
            &[2, 7, 17, 129, 256]
        };
        let u8_base_lens: &[usize] = if cfg!(miri) {
            &[0, 1, 5, 19, 131]
        } else {
            &[0, 1, 2, 3, 4, 7, 13, 31, 36, 127, 131, 513, 1029]
        };
        for &nb in u8_bins_list {
            for &tile_len in u8_base_lens {
                let n_tiles = if cfg!(miri) { 2 } else { 3 };
                let total_n = tile_len * n_tiles + (usize::from(nb) % 5);
                let bins: Vec<u8> = (0..total_n)
                    .map(|_| (rng.next_u64() % u64::from(nb)) as u8)
                    .collect();
                let grads: Vec<GradHess> = (0..total_n)
                    .map(|_| {
                        GradHess::new(
                            (rng.next_f64() * 20.0 - 10.0) as f32,
                            (rng.next_f64() * 5.0 + 0.01) as f32,
                        )
                    })
                    .collect();
                let indices: Vec<u32> = (0..total_n as u32).rev().collect();

                // Independent naive single-pass oracle for OneBuf.
                let mut naive_c = vec![HistBin::zero(); usize::from(nb)];
                let mut naive_cc = vec![0u32; usize::from(nb)];
                for r in 0..total_n {
                    let b = usize::from(bins[r]);
                    naive_c[b].sum_grad += f64::from(grads[r].grad);
                    naive_c[b].sum_hess += f64::from(grads[r].hess);
                    naive_cc[b] += 1;
                }
                let mut naive_i = vec![HistBin::zero(); usize::from(nb)];
                let mut naive_ic = vec![0u32; usize::from(nb)];
                for pos in 0..total_n {
                    let b = usize::from(bins[indices[pos] as usize]);
                    naive_i[b].sum_grad += f64::from(grads[pos].grad);
                    naive_i[b].sum_hess += f64::from(grads[pos].hess);
                    naive_ic[b] += 1;
                }

                for bufs in [
                    HistAccumBufs::OneBuf,
                    HistAccumBufs::TwoBuf,
                    HistAccumBufs::FourBuf,
                ] {
                    let mut ref_c: Option<(Vec<HistBin>, Vec<u32>)> = None;
                    let mut ref_i: Option<(Vec<HistBin>, Vec<u32>)> = None;
                    for &backend in &backends {
                        let mut hc = vec![HistBin::zero(); usize::from(nb)];
                        let mut cc = vec![0u32; usize::from(nb)];
                        let mut hi = vec![HistBin::zero(); usize::from(nb)];
                        let mut ci = vec![0u32; usize::from(nb)];
                        let step = tile_len.max(1);
                        let mut t_start = 0usize;
                        let mut t_idx = 0usize;
                        while t_start < total_n || t_idx == 0 {
                            let t_end = (t_start + step).min(total_n);
                            let ov = t_idx == 0;
                            build_histogram_dense_u8_contiguous_with_bufs(
                                &bins[t_start..t_end],
                                &grads[t_start..t_end],
                                nb,
                                bufs,
                                ov,
                                &mut hc,
                                &mut cc,
                                backend,
                            )
                            .unwrap();
                            build_histogram_dense_u8_indexed_with_bufs(
                                &bins,
                                &indices[t_start..t_end],
                                &grads[t_start..t_end],
                                nb,
                                bufs,
                                ov,
                                &mut hi,
                                &mut ci,
                                backend,
                            )
                            .unwrap();
                            t_start = t_end;
                            t_idx += 1;
                            if t_start >= total_n {
                                break;
                            }
                        }

                        if bufs == HistAccumBufs::OneBuf {
                            assert_hist_bit_exact(&hc, &naive_c, "u8 contig OneBuf vs naive");
                            assert_eq!(cc, naive_cc);
                            assert_hist_bit_exact(&hi, &naive_i, "u8 indexed OneBuf vs naive");
                            assert_eq!(ci, naive_ic);
                        }
                        if let Some((rc, rcc)) = &ref_c {
                            assert_hist_bit_exact(&hc, rc, "u8 contig Scalar vs Avx2");
                            assert_eq!(&cc, rcc);
                        } else {
                            ref_c = Some((hc, cc));
                        }
                        if let Some((ri, ric)) = &ref_i {
                            assert_hist_bit_exact(&hi, ri, "u8 indexed Scalar vs Avx2");
                            assert_eq!(&ci, ric);
                        } else {
                            ref_i = Some((hi, ci));
                        }
                    }
                }
            }
        }

        // DenseU4 & DenseU16 (`nb in {2, 16, 257, 384}`) multi-tile Scalar == Avx2 0-ULP parity.
        let n_u4: usize = if cfg!(miri) { 145 } else { 615 };
        for nb in [2u16, 7, 16] {
            let mut packed = vec![0u8; n_u4.div_ceil(2)];
            for r in 0..n_u4 {
                let b = (rng.next_u64() % u64::from(nb)) as u8;
                if (r & 1) == 0 {
                    packed[r >> 1] |= b;
                } else {
                    packed[r >> 1] |= b << 4;
                }
            }
            let grads: Vec<GradHess> = (0..n_u4)
                .map(|_| {
                    GradHess::new(
                        (rng.next_f64() * 8.0 - 4.0) as f32,
                        (rng.next_f64() * 2.0 + 0.1) as f32,
                    )
                })
                .collect();
            let indices: Vec<u32> = (0..n_u4 as u32).rev().collect();
            for bufs in [
                HistAccumBufs::OneBuf,
                HistAccumBufs::TwoBuf,
                HistAccumBufs::FourBuf,
            ] {
                let mut ref_c: Option<(Vec<HistBin>, Vec<u32>)> = None;
                let mut ref_i: Option<(Vec<HistBin>, Vec<u32>)> = None;
                for &backend in &backends {
                    let mut hc = vec![HistBin::zero(); usize::from(nb)];
                    let mut cc = vec![0u32; usize::from(nb)];
                    let mut hi = vec![HistBin::zero(); usize::from(nb)];
                    let mut ci = vec![0u32; usize::from(nb)];
                    let mid = 71;
                    for (t_idx, rng_r) in [0..mid, mid..n_u4].into_iter().enumerate() {
                        let ov = t_idx == 0;
                        build_histogram_dense_u4_contiguous_with_bufs(
                            &packed,
                            n_u4,
                            rng_r.clone(),
                            &grads[rng_r.clone()],
                            nb,
                            bufs,
                            ov,
                            &mut hc,
                            &mut cc,
                            backend,
                        )
                        .unwrap();
                        build_histogram_dense_u4_indexed_with_bufs(
                            &packed,
                            n_u4,
                            &indices[rng_r.clone()],
                            &grads[rng_r],
                            nb,
                            bufs,
                            ov,
                            &mut hi,
                            &mut ci,
                            backend,
                        )
                        .unwrap();
                    }
                    if let Some((rc, rcc)) = &ref_c {
                        assert_hist_bit_exact(&hc, rc, "u4/u16 contig Scalar vs Avx2");
                        assert_eq!(&cc, rcc);
                    } else {
                        ref_c = Some((hc, cc));
                    }
                    if let Some((ri, ric)) = &ref_i {
                        assert_hist_bit_exact(&hi, ri, "u4/u16 indexed Scalar vs Avx2");
                        assert_eq!(&ci, ric);
                    } else {
                        ref_i = Some((hi, ci));
                    }
                }
            }
        }

        let u16_bins: &[u16] = if cfg!(miri) {
            &[2, 257]
        } else {
            &[2, 257, 384, 512]
        };
        let n_u16: usize = if cfg!(miri) { 145 } else { 1_703 };
        for &nb in u16_bins {
            let bins: Vec<u16> = (0..n_u16)
                .map(|_| (rng.next_u64() % u64::from(nb)) as u16)
                .collect();
            let grads: Vec<GradHess> = (0..n_u16)
                .map(|_| {
                    GradHess::new(
                        (rng.next_f64() * 8.0 - 4.0) as f32,
                        (rng.next_f64() * 2.0 + 0.1) as f32,
                    )
                })
                .collect();
            let indices: Vec<u32> = (0..n_u16 as u32).rev().collect();
            for bufs in [
                HistAccumBufs::OneBuf,
                HistAccumBufs::TwoBuf,
                HistAccumBufs::FourBuf,
            ] {
                let mut ref_c: Option<(Vec<HistBin>, Vec<u32>)> = None;
                let mut ref_i: Option<(Vec<HistBin>, Vec<u32>)> = None;
                for &backend in &backends {
                    let mut hc = vec![HistBin::zero(); usize::from(nb)];
                    let mut cc = vec![0u32; usize::from(nb)];
                    let mut hi = vec![HistBin::zero(); usize::from(nb)];
                    let mut ci = vec![0u32; usize::from(nb)];
                    let mid = n_u16 / 2 + 3;
                    for (t_idx, rng_r) in [0..mid, mid..n_u16].into_iter().enumerate() {
                        let ov = t_idx == 0;
                        build_histogram_dense_u16_contiguous_with_bufs(
                            &bins,
                            rng_r.clone(),
                            &grads[rng_r.clone()],
                            nb,
                            bufs,
                            ov,
                            &mut hc,
                            &mut cc,
                            backend,
                        )
                        .unwrap();
                        build_histogram_dense_u16_indexed_with_bufs(
                            &bins,
                            &indices[rng_r.clone()],
                            &grads[rng_r],
                            nb,
                            bufs,
                            ov,
                            &mut hi,
                            &mut ci,
                            backend,
                        )
                        .unwrap();
                    }
                    if let Some((rc, rcc)) = &ref_c {
                        assert_hist_bit_exact(&hc, rc, "u4/u16 contig Scalar vs Avx2");
                        assert_eq!(&cc, rcc);
                    } else {
                        ref_c = Some((hc, cc));
                    }
                    if let Some((ri, ric)) = &ref_i {
                        assert_hist_bit_exact(&hi, ri, "u4/u16 indexed Scalar vs Avx2");
                        assert_eq!(&ci, ric);
                    } else {
                        ref_i = Some((hi, ci));
                    }
                }
            }
        }
    }

    #[test]
    fn gather_ordered_grads_and_block_totals_matches_naive_oracle_zero_ulp_1t_to_16t() {
        let mut rng = Xoshiro256PlusPlus::from_seed(0xFA57_6A74_0001);
        let n_src: usize = if cfg!(miri) { 128 } else { 20_000 };
        let n_leaf: usize = if cfg!(miri) { 97 } else { 15_371 };
        let block_size: usize = if cfg!(miri) { 16 } else { 1024 };

        let src_f32: Vec<GradHess> = (0..n_src)
            .map(|_| {
                GradHess::new(
                    (rng.next_f64() * 100.0 - 50.0) as f32,
                    (rng.next_f64() * 10.0 + 0.01) as f32,
                )
            })
            .collect();
        let src_f64: Vec<GradHessF64> = src_f32
            .iter()
            .map(|g| GradHessF64::new(f64::from(g.grad) * 1e7, f64::from(g.hess) * 1e3))
            .collect();
        let indices: Vec<u32> = (0..n_leaf)
            .map(|_| (rng.next_u64() % n_src as u64) as u32)
            .collect();

        // Independent naive reference oracle (zero shared helpers).
        let num_blocks = n_leaf.div_ceil(block_size);
        let mut exp_ord_f32 = Vec::with_capacity(n_leaf);
        let mut exp_ord_f64 = Vec::with_capacity(n_leaf);
        let mut exp_blks_f32 = vec![HistBin::zero(); num_blocks];
        let mut exp_blks_f64 = vec![HistBin::zero(); num_blocks];
        for blk in 0..num_blocks {
            let s = blk * block_size;
            let e = (s + block_size).min(n_leaf);
            let mut acc32 = HistBin::zero();
            let mut acc64 = HistBin::zero();
            for &rid in &indices[s..e] {
                let g32 = src_f32[rid as usize];
                let g64 = src_f64[rid as usize];
                exp_ord_f32.push(g32);
                exp_ord_f64.push(g64);
                acc32.sum_grad += f64::from(g32.grad);
                acc32.sum_hess += f64::from(g32.hess);
                acc64.sum_grad += g64.grad;
                acc64.sum_hess += g64.hess;
            }
            exp_blks_f32[blk] = acc32;
            exp_blks_f64[blk] = acc64;
        }
        let mut exp_tot_f32 = HistBin::zero();
        let mut exp_tot_f64 = HistBin::zero();
        for blk in 0..num_blocks {
            exp_tot_f32.sum_grad += exp_blks_f32[blk].sum_grad;
            exp_tot_f32.sum_hess += exp_blks_f32[blk].sum_hess;
            exp_tot_f64.sum_grad += exp_blks_f64[blk].sum_grad;
            exp_tot_f64.sum_hess += exp_blks_f64[blk].sum_hess;
        }

        let thread_counts: &[usize] = if cfg!(miri) { &[1, 4] } else { &[1, 4, 16] };
        for &nt in thread_counts {
            let pool = ThreadPool::new(nt).unwrap();
            let mut ord32 = OrderedGradBuf::try_new(n_leaf).unwrap();
            let mut blks32 = vec![HistBin::zero(); num_blocks];
            let (nb32, tot32) = gather_ordered_grads_and_block_totals(
                &mut ord32,
                &src_f32,
                &indices,
                block_size,
                &mut blks32,
                &pool,
            )
            .unwrap();
            assert_eq!(nb32, num_blocks);
            assert_eq!(tot32.sum_grad.to_bits(), exp_tot_f32.sum_grad.to_bits());
            assert_eq!(tot32.sum_hess.to_bits(), exp_tot_f32.sum_hess.to_bits());
            assert_hist_bit_exact(&blks32, &exp_blks_f32, "fused gather f32 block totals");
            for (a, b) in ord32.as_slice().iter().zip(exp_ord_f32.iter()) {
                assert_eq!(a.grad.to_bits(), b.grad.to_bits());
                assert_eq!(a.hess.to_bits(), b.hess.to_bits());
            }

            let mut ord64 = OrderedGradBufF64::try_new(n_leaf).unwrap();
            let mut blks64 = vec![HistBin::zero(); num_blocks];
            let (nb64, tot64) = gather_ordered_grads_and_block_totals_f64(
                &mut ord64,
                &src_f64,
                &indices,
                block_size,
                &mut blks64,
                &pool,
            )
            .unwrap();
            assert_eq!(nb64, num_blocks);
            assert_eq!(tot64.sum_grad.to_bits(), exp_tot_f64.sum_grad.to_bits());
            assert_eq!(tot64.sum_hess.to_bits(), exp_tot_f64.sum_hess.to_bits());
            assert_hist_bit_exact(&blks64, &exp_blks_f64, "fused gather f64 block totals");
            for (a, b) in ord64.as_slice().iter().zip(exp_ord_f64.iter()) {
                assert_eq!(a.grad.to_bits(), b.grad.to_bits());
                assert_eq!(a.hess.to_bits(), b.hess.to_bits());
            }
        }

        // Earliest-index OOB detection across parallel workers.
        let mut bad_indices = indices.clone();
        bad_indices[17] = n_src as u32 + 5;
        bad_indices[n_leaf - 1] = n_src as u32 + 99;
        let pool4 = ThreadPool::new(4).unwrap();
        let mut ord32 = OrderedGradBuf::try_new(n_leaf).unwrap();
        let mut blks32 = vec![HistBin::zero(); num_blocks];
        let err = gather_ordered_grads_and_block_totals(
            &mut ord32,
            &src_f32,
            &bad_indices,
            block_size,
            &mut blks32,
            &pool4,
        )
        .unwrap_err();
        let msg = err.to_string();
        assert!(
            msg.contains(&(n_src + 5).to_string()),
            "expected earliest bad index {}, got {msg}",
            n_src + 5
        );
    }
}
