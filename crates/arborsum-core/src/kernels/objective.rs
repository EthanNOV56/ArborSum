//! Numerically hardened L2 and binary log-loss objective micro-kernels.
//!
//! All computations in this module are 100% safe Rust (`#![deny(unsafe_code)]`) with:
//! - Overflow- and underflow-free branch-split logistic sigmoid `(p, q)` preserving full
//!   53-bit significand precision on the minority tail even for `|raw_score| > 40`.
//! - Cancellation-free algebraic binary cross-entropy loss.
//! - Single `f64 -> f32` rounding on sample `(grad, hess)` pairs.
//! - Zero-heap-allocation parallel gradient evaluation and fixed-block wave reductions
//!   delivering bit-for-bit `1T == NT` determinism.

#![deny(unsafe_code)]

use core::sync::atomic::{AtomicUsize, Ordering};
use std::sync::Mutex;

use crate::config::DeterminismConfig;
use crate::error::{ArborError, Result};
use crate::parallel::{CacheLineAligned, ThreadPool};
use crate::types::GradHess;

/// Minimum unscaled logistic curvature floor (`1e-16`), preventing `0/0` Newton explosions on
/// saturated samples (`|raw_score| > 37`) when `reg_lambda == 0.0` while preserving exact `0.0`
/// weighted Hessian whenever sample `weight == 0.0`.
pub const BINARY_LOGLOSS_HESS_FLOOR: f64 = 1e-16;

/// Clamping epsilon for initial binary positive probability `p_bar in [1e-15, 1 - 1e-15]`.
pub const BINARY_INIT_PROB_EPS: f64 = 1e-15;

/// Maximum stack-allocated worker slots per parallel wave (`0` heap allocations).
const MAX_PARALLEL_SLOTS: usize = 64;

/// Minimum row count to dispatch parallel gradient or block-reduction epochs.
const PARALLEL_MIN_ROWS: usize = 4096;

/// Overflow- and underflow-free logistic sigmoid `1 / (1 + exp(-x))` in `[0.0, 1.0]`.
#[inline]
pub fn sigmoid_f64(raw_score: f64) -> f64 {
    if raw_score >= 0.0 {
        1.0 / (1.0 + (-raw_score).exp())
    } else {
        let e = raw_score.exp();
        e / (1.0 + e)
    }
}

/// Branch-split `(p, q) = (sigmoid(x), 1 - sigmoid(x))` preserving full 53-bit significand on
/// the minority tail `min(p, q)` even for `|x| > 40` (where `1.0 - p` would cancel to `0.0`).
#[inline]
pub fn sigmoid_pair_f64(raw_score: f64) -> (f64, f64) {
    if raw_score >= 0.0 {
        let e = (-raw_score).exp();
        let denom = 1.0 + e;
        (1.0 / denom, e / denom)
    } else {
        let e = raw_score.exp();
        let denom = 1.0 + e;
        (e / denom, 1.0 / denom)
    }
}

/// Overflow- and cancellation-free per-sample binary cross-entropy loss `ln(1 + exp(f)) - y * f`
/// for `target in [0.0, 1.0]` and any finite `raw_score` (including `|raw_score| > 40` up to
/// `f64::MAX`).
#[inline]
pub fn binary_logloss_sample(target: f64, raw_score: f64) -> f64 {
    if raw_score >= 0.0 {
        (1.0 - target) * raw_score + (-raw_score).exp().ln_1p()
    } else {
        (-target) * raw_score + raw_score.exp().ln_1p()
    }
}

/// Unweighted `(grad, hess)` in `f64` for binary log-loss:
/// `grad = (1.0 - target) * p - target * q`, `hess = (p * q).max(BINARY_LOGLOSS_HESS_FLOOR)`.
#[inline]
pub fn binary_logloss_grad_hess_f64(target: f64, raw_score: f64) -> (f64, f64) {
    let (p, q) = sigmoid_pair_f64(raw_score);
    let grad = (1.0 - target) * p - target * q;
    let hess = (p * q).max(BINARY_LOGLOSS_HESS_FLOOR);
    (grad, hess)
}

/// Validates non-empty sample weights: exact length, finite `>= 0.0`, and positive finite sum.
pub fn validate_weights(weights: &[f32], expected_len: usize) -> Result<()> {
    if expected_len == 0 {
        return Err(ArborError::InvalidData {
            context: "validate_weights",
            reason: "expected_len must be >= 1, got 0".to_string(),
        });
    }
    if weights.len() != expected_len {
        return Err(ArborError::ShapeMismatch {
            context: "weights",
            expected: expected_len,
            actual: weights.len(),
        });
    }

    let mut sum_w = 0.0f64;
    for (idx, &w) in weights.iter().enumerate() {
        if !w.is_finite() || w < 0.0 {
            return Err(ArborError::InvalidFloat {
                context: "weights",
                index: idx,
                value: f64::from(w),
            });
        }
        sum_w += f64::from(w);
    }

    if !sum_w.is_finite() || sum_w <= 0.0 {
        return Err(ArborError::InvalidData {
            context: "weights",
            reason: format!("total sample weight must be finite and > 0.0, got {sum_w}"),
        });
    }
    Ok(())
}

/// Validates non-empty finite regression targets for L2 loss.
pub fn validate_l2_targets(targets: &[f32], expected_len: usize) -> Result<()> {
    if expected_len == 0 {
        return Err(ArborError::InvalidData {
            context: "validate_l2_targets",
            reason: "expected_len must be >= 1, got 0".to_string(),
        });
    }
    if targets.len() != expected_len {
        return Err(ArborError::ShapeMismatch {
            context: "targets",
            expected: expected_len,
            actual: targets.len(),
        });
    }

    for (idx, &y) in targets.iter().enumerate() {
        if !y.is_finite() {
            return Err(ArborError::InvalidFloat {
                context: "targets",
                index: idx,
                value: f64::from(y),
            });
        }
    }
    Ok(())
}

/// Validates non-empty binary targets in `[0.0, 1.0]` for binary log-loss.
pub fn validate_binary_targets(targets: &[f32], expected_len: usize) -> Result<()> {
    if expected_len == 0 {
        return Err(ArborError::InvalidData {
            context: "validate_binary_targets",
            reason: "expected_len must be >= 1, got 0".to_string(),
        });
    }
    if targets.len() != expected_len {
        return Err(ArborError::ShapeMismatch {
            context: "targets",
            expected: expected_len,
            actual: targets.len(),
        });
    }

    for (idx, &y) in targets.iter().enumerate() {
        if !y.is_finite() || !(0.0..=1.0).contains(&y) {
            return Err(ArborError::InvalidFloat {
                context: "targets",
                index: idx,
                value: f64::from(y),
            });
        }
    }
    Ok(())
}

/// Fixed-block wave reduction over `0..n` yielding bit-identical `1T == NT` sums with zero
/// heap allocations and deterministic earliest-index error reporting.
fn wave_reduce_3<F, E>(
    n: usize,
    block_size: usize,
    pool: &ThreadPool,
    block_fn: F,
    build_err: E,
) -> Result<(f64, f64, f64)>
where
    F: Fn(usize, usize) -> core::result::Result<(f64, f64, f64), usize> + Sync,
    E: Fn(usize) -> ArborError,
{
    let num_blocks = n.div_ceil(block_size);
    let wave_width = pool.num_threads().min(MAX_PARALLEL_SLOTS);

    if n < PARALLEL_MIN_ROWS || wave_width <= 1 || num_blocks <= 1 {
        let mut acc0 = 0.0f64;
        let mut acc1 = 0.0f64;
        let mut acc2 = 0.0f64;
        for b in 0..num_blocks {
            let start = b * block_size;
            let end = (start + block_size).min(n);
            match block_fn(start, end) {
                Ok((v0, v1, v2)) => {
                    acc0 += v0;
                    acc1 += v1;
                    acc2 += v2;
                }
                Err(bad_idx) => return Err(build_err(bad_idx)),
            }
        }
        return Ok((acc0, acc1, acc2));
    }

    let slots: [CacheLineAligned<Mutex<(f64, f64, f64)>>; MAX_PARALLEL_SLOTS] =
        [const { CacheLineAligned::new(Mutex::new((0.0, 0.0, 0.0))) }; MAX_PARALLEL_SLOTS];

    let mut acc0 = 0.0f64;
    let mut acc1 = 0.0f64;
    let mut acc2 = 0.0f64;

    let mut wave_start = 0usize;
    while wave_start < num_blocks {
        let wave_len = (num_blocks - wave_start).min(wave_width);
        let first_err = AtomicUsize::new(usize::MAX);

        pool.broadcast(|tid, _| {
            if tid < wave_len {
                let b = wave_start + tid;
                let start = b * block_size;
                let end = (start + block_size).min(n);
                match block_fn(start, end) {
                    Ok(vals) => {
                        *slots[tid].lock().unwrap_or_else(|e| e.into_inner()) = vals;
                    }
                    Err(bad_idx) => {
                        first_err.fetch_min(bad_idx, Ordering::Relaxed);
                    }
                }
            }
        });

        let err_idx = first_err.load(Ordering::Relaxed);
        if err_idx != usize::MAX {
            return Err(build_err(err_idx));
        }

        for slot in slots.iter().take(wave_len) {
            let (v0, v1, v2) = *slot.lock().unwrap_or_else(|e| e.into_inner());
            acc0 += v0;
            acc1 += v1;
            acc2 += v2;
        }

        wave_start += wave_len;
    }

    Ok((acc0, acc1, acc2))
}

#[inline]
fn validate_non_empty_targets(context: &'static str, targets: &[f32]) -> Result<usize> {
    if targets.is_empty() {
        return Err(ArborError::InvalidData {
            context,
            reason: "targets must be non-empty".to_string(),
        });
    }
    Ok(targets.len())
}

#[inline]
fn validate_optional_weights_len(weights: Option<&[f32]>, expected: usize) -> Result<()> {
    if let Some(w) = weights
        && w.len() != expected
    {
        return Err(ArborError::ShapeMismatch {
            context: "weights",
            expected,
            actual: w.len(),
        });
    }
    Ok(())
}

/// Computes the weighted mean initial score `sum(w_i * y_i) / sum(w_i)` for L2 regression
/// using fixed-block deterministic reduction (`1T == NT` bit-identical).
pub fn l2_init_score(
    targets: &[f32],
    weights: Option<&[f32]>,
    determinism: &DeterminismConfig,
    pool: &ThreadPool,
) -> Result<f64> {
    determinism.validate()?;
    let n = validate_non_empty_targets("l2_init_score", targets)?;
    validate_optional_weights_len(weights, n)?;

    let (sum_wy, sum_w, _) = wave_reduce_3(
        n,
        determinism.deterministic_row_block_size,
        pool,
        |start, end| {
            let mut b_wy = 0.0f64;
            let mut b_w = 0.0f64;
            match weights {
                Some(ws) => {
                    for i in start..end {
                        let y = targets[i];
                        let w = ws[i];
                        if !y.is_finite() || !w.is_finite() || w < 0.0 {
                            return Err(i);
                        }
                        let w64 = f64::from(w);
                        b_wy += w64 * f64::from(y);
                        b_w += w64;
                    }
                }
                None => {
                    for (offset, &y) in targets[start..end].iter().enumerate() {
                        if !y.is_finite() {
                            return Err(start + offset);
                        }
                        b_wy += f64::from(y);
                    }
                    b_w = (end - start) as f64;
                }
            }
            Ok((b_wy, b_w, 0.0))
        },
        |bad_idx| {
            let y = targets[bad_idx];
            if !y.is_finite() {
                ArborError::InvalidFloat {
                    context: "targets",
                    index: bad_idx,
                    value: f64::from(y),
                }
            } else {
                let w = weights.map_or(1.0, |ws| ws[bad_idx]);
                ArborError::InvalidFloat {
                    context: "weights",
                    index: bad_idx,
                    value: f64::from(w),
                }
            }
        },
    )?;

    if !sum_w.is_finite() || sum_w <= 0.0 {
        return Err(ArborError::InvalidData {
            context: "weights",
            reason: format!("total sample weight must be finite and > 0.0, got {sum_w}"),
        });
    }
    let init = sum_wy / sum_w;
    if !init.is_finite() {
        return Err(ArborError::InvalidData {
            context: "l2_init_score",
            reason: format!("computed initial score is non-finite: {init}"),
        });
    }
    Ok(init)
}

/// Computes the clamped log-odds initial score `ln(p_c / q_c)` for binary log-loss using
/// separate `sum(w_i * y_i)` and `sum(w_i * (1 - y_i))` fixed-block reductions (`1T == NT`
/// bit-identical), safely clamping single-class targets to `±ln((1 - 1e-15) / 1e-15)`.
pub fn binary_logloss_init_score(
    targets: &[f32],
    weights: Option<&[f32]>,
    determinism: &DeterminismConfig,
    pool: &ThreadPool,
) -> Result<f64> {
    determinism.validate()?;
    let n = validate_non_empty_targets("binary_logloss_init_score", targets)?;
    validate_optional_weights_len(weights, n)?;

    let (sum_wy, sum_w1my, sum_w) = wave_reduce_3(
        n,
        determinism.deterministic_row_block_size,
        pool,
        |start, end| {
            let mut b_wy = 0.0f64;
            let mut b_w1my = 0.0f64;
            let mut b_w = 0.0f64;
            match weights {
                Some(ws) => {
                    for i in start..end {
                        let y = targets[i];
                        let w = ws[i];
                        if !y.is_finite() || !(0.0..=1.0).contains(&y) || !w.is_finite() || w < 0.0
                        {
                            return Err(i);
                        }
                        let y64 = f64::from(y);
                        let w64 = f64::from(w);
                        b_wy += w64 * y64;
                        b_w1my += w64 * (1.0 - y64);
                        b_w += w64;
                    }
                }
                None => {
                    for (offset, &y) in targets[start..end].iter().enumerate() {
                        if !y.is_finite() || !(0.0..=1.0).contains(&y) {
                            return Err(start + offset);
                        }
                        let y64 = f64::from(y);
                        b_wy += y64;
                        b_w1my += 1.0 - y64;
                    }
                    b_w = (end - start) as f64;
                }
            }
            Ok((b_wy, b_w1my, b_w))
        },
        |bad_idx| {
            let y = targets[bad_idx];
            if !y.is_finite() || !(0.0..=1.0).contains(&y) {
                ArborError::InvalidFloat {
                    context: "targets",
                    index: bad_idx,
                    value: f64::from(y),
                }
            } else {
                let w = weights.map_or(1.0, |ws| ws[bad_idx]);
                ArborError::InvalidFloat {
                    context: "weights",
                    index: bad_idx,
                    value: f64::from(w),
                }
            }
        },
    )?;

    if !sum_w.is_finite() || sum_w <= 0.0 {
        return Err(ArborError::InvalidData {
            context: "weights",
            reason: format!("total sample weight must be finite and > 0.0, got {sum_w}"),
        });
    }

    let p_bar = sum_wy / sum_w;
    let q_bar = sum_w1my / sum_w;
    let p_c = p_bar.clamp(BINARY_INIT_PROB_EPS, 1.0 - BINARY_INIT_PROB_EPS);
    let q_c = q_bar.clamp(BINARY_INIT_PROB_EPS, 1.0 - BINARY_INIT_PROB_EPS);
    let init = (p_c / q_c).ln();
    if !init.is_finite() {
        return Err(ArborError::InvalidData {
            context: "binary_logloss_init_score",
            reason: format!("computed initial score is non-finite: {init}"),
        });
    }
    Ok(init)
}

#[inline]
fn l2_grad_hess_sample(score: f64, target: f32, weight: Option<f32>) -> Option<(GradHess, f64)> {
    if !target.is_finite() || !score.is_finite() {
        return None;
    }
    match weight {
        Some(w) => {
            if !w.is_finite() || w < 0.0 {
                return None;
            }
            if w == 0.0 {
                return Some((GradHess::new(0.0, 0.0), 0.0));
            }
            let w64 = f64::from(w);
            let g = ((score - f64::from(target)) * w64) as f32;
            if !g.is_finite() {
                return None;
            }
            Some((GradHess::new(g, w), w64))
        }
        None => {
            let g = (score - f64::from(target)) as f32;
            if !g.is_finite() {
                return None;
            }
            Some((GradHess::new(g, 1.0), 1.0))
        }
    }
}

#[inline]
fn binary_grad_hess_sample(
    score: f64,
    target: f32,
    weight: Option<f32>,
) -> Option<(GradHess, f64)> {
    if !target.is_finite() || !(0.0..=1.0).contains(&target) || !score.is_finite() {
        return None;
    }
    match weight {
        Some(w) => {
            if !w.is_finite() || w < 0.0 {
                return None;
            }
            if w == 0.0 {
                return Some((GradHess::new(0.0, 0.0), 0.0));
            }
            let w64 = f64::from(w);
            let (raw_g, raw_h) = binary_logloss_grad_hess_f64(f64::from(target), score);
            let g = (raw_g * w64) as f32;
            let h = (raw_h * w64) as f32;
            if !g.is_finite() || !h.is_finite() {
                return None;
            }
            Some((GradHess::new(g, h), w64))
        }
        None => {
            let (raw_g, raw_h) = binary_logloss_grad_hess_f64(f64::from(target), score);
            let g = raw_g as f32;
            let h = raw_h as f32;
            if !g.is_finite() || !h.is_finite() {
                return None;
            }
            Some((GradHess::new(g, h), 1.0))
        }
    }
}

fn diagnose_gradient_error(
    context: &'static str,
    scores: &[f64],
    targets: &[f32],
    weights: Option<&[f32]>,
    idx: usize,
    binary: bool,
) -> ArborError {
    let y = targets[idx];
    if !y.is_finite() || (binary && !(0.0..=1.0).contains(&y)) {
        return ArborError::InvalidFloat {
            context: "targets",
            index: idx,
            value: f64::from(y),
        };
    }
    let f = scores[idx];
    if !f.is_finite() {
        return ArborError::InvalidFloat {
            context: "scores",
            index: idx,
            value: f,
        };
    }
    if let Some(ws) = weights {
        let w = ws[idx];
        if !w.is_finite() || w < 0.0 {
            return ArborError::InvalidFloat {
                context: "weights",
                index: idx,
                value: f64::from(w),
            };
        }
    }
    ArborError::InvalidFloat {
        context,
        index: idx,
        value: f,
    }
}

#[derive(Clone, Copy)]
enum GradObjective {
    L2,
    BinaryLogLoss,
}

impl GradObjective {
    #[inline]
    const fn context(self) -> &'static str {
        match self {
            Self::L2 => "compute_l2_gradients",
            Self::BinaryLogLoss => "compute_binary_logloss_gradients",
        }
    }

    #[inline]
    const fn is_binary(self) -> bool {
        matches!(self, Self::BinaryLogLoss)
    }

    #[inline]
    fn eval_sample(self, score: f64, target: f32, weight: Option<f32>) -> Option<(GradHess, f64)> {
        match self {
            Self::L2 => l2_grad_hess_sample(score, target, weight),
            Self::BinaryLogLoss => binary_grad_hess_sample(score, target, weight),
        }
    }
}

/// Cache-line-aligned per-worker mutable gradient output chunk.
type GradChunkSlot<'a> = CacheLineAligned<Mutex<Option<(usize, &'a mut [GradHess])>>>;

fn parallel_compute_gradients(
    kind: GradObjective,
    scores: &[f64],
    targets: &[f32],
    weights: Option<&[f32]>,
    out_gh: &mut [GradHess],
    pool: &ThreadPool,
) -> Result<()> {
    let context = kind.context();
    let binary = kind.is_binary();
    let n = validate_non_empty_targets(context, targets)?;
    if scores.len() != n {
        return Err(ArborError::ShapeMismatch {
            context,
            expected: n,
            actual: scores.len(),
        });
    }
    if out_gh.len() != n {
        return Err(ArborError::ShapeMismatch {
            context,
            expected: n,
            actual: out_gh.len(),
        });
    }
    validate_optional_weights_len(weights, n)?;

    let parts = if n < PARALLEL_MIN_ROWS || pool.num_threads() <= 1 {
        1
    } else {
        pool.num_threads()
            .min(n / PARALLEL_MIN_ROWS)
            .clamp(1, MAX_PARALLEL_SLOTS)
    };

    if parts <= 1 {
        let mut sum_w = 0.0f64;
        for i in 0..n {
            let w = weights.map(|ws| ws[i]);
            let Some((gh, w64)) = kind.eval_sample(scores[i], targets[i], w) else {
                return Err(diagnose_gradient_error(
                    context, scores, targets, weights, i, binary,
                ));
            };
            out_gh[i] = gh;
            sum_w += w64;
        }
        if weights.is_some() && (!sum_w.is_finite() || sum_w <= 0.0) {
            return Err(ArborError::InvalidData {
                context: "weights",
                reason: format!("total sample weight must be finite and > 0.0, got {sum_w}"),
            });
        }
        return Ok(());
    }

    let slots: [GradChunkSlot<'_>; MAX_PARALLEL_SLOTS] =
        [const { CacheLineAligned::new(Mutex::new(None)) }; MAX_PARALLEL_SLOTS];
    let weight_sums: [CacheLineAligned<Mutex<f64>>; MAX_PARALLEL_SLOTS] =
        [const { CacheLineAligned::new(Mutex::new(0.0)) }; MAX_PARALLEL_SLOTS];

    let base = n / parts;
    let rem = n % parts;
    let mut rest = out_gh;
    let mut offset = 0usize;
    for (t, slot) in slots.iter().take(parts).enumerate() {
        let len = base + usize::from(t < rem);
        let (head, tail) = rest.split_at_mut(len);
        *slot.lock().unwrap_or_else(|e| e.into_inner()) = Some((offset, head));
        offset += len;
        rest = tail;
    }

    let first_err = AtomicUsize::new(usize::MAX);
    pool.broadcast(|tid, _| {
        if tid < parts
            && let Some((start, dst_chunk)) =
                slots[tid].lock().unwrap_or_else(|e| e.into_inner()).take()
        {
            let mut local_w = 0.0f64;
            for (local_i, dst) in dst_chunk.iter_mut().enumerate() {
                let idx = start + local_i;
                let w = weights.map(|ws| ws[idx]);
                match kind.eval_sample(scores[idx], targets[idx], w) {
                    Some((gh, w64)) => {
                        *dst = gh;
                        local_w += w64;
                    }
                    None => {
                        first_err.fetch_min(idx, Ordering::Relaxed);
                        return;
                    }
                }
            }
            *weight_sums[tid].lock().unwrap_or_else(|e| e.into_inner()) = local_w;
        }
    });

    let err_idx = first_err.load(Ordering::Relaxed);
    if err_idx != usize::MAX {
        return Err(diagnose_gradient_error(
            context, scores, targets, weights, err_idx, binary,
        ));
    }

    if weights.is_some() {
        let mut sum_w = 0.0f64;
        for w_slot in weight_sums.iter().take(parts) {
            sum_w += *w_slot.lock().unwrap_or_else(|e| e.into_inner());
        }
        if !sum_w.is_finite() || sum_w <= 0.0 {
            return Err(ArborError::InvalidData {
                context: "weights",
                reason: format!("total sample weight must be finite and > 0.0, got {sum_w}"),
            });
        }
    }

    Ok(())
}

/// Computes sample-level L2 gradients `g_i = f32((f_i - y_i) * w_i)` and Hessians
/// `h_i = f32(w_i)` with single `f64 -> f32` rounding and zero heap allocations.
pub fn compute_l2_gradients(
    scores: &[f64],
    targets: &[f32],
    weights: Option<&[f32]>,
    out_gh: &mut [GradHess],
    pool: &ThreadPool,
) -> Result<()> {
    parallel_compute_gradients(GradObjective::L2, scores, targets, weights, out_gh, pool)
}

/// Computes sample-level binary log-loss gradients `g_i = f32(((1 - y_i) p_i - y_i q_i) * w_i)`
/// and floored Hessians `h_i = f32(max(p_i q_i, 1e-16) * w_i)` (exact `0.0` when `w_i == 0.0`)
/// with zero heap allocations.
pub fn compute_binary_logloss_gradients(
    scores: &[f64],
    targets: &[f32],
    weights: Option<&[f32]>,
    out_gh: &mut [GradHess],
    pool: &ThreadPool,
) -> Result<()> {
    parallel_compute_gradients(
        GradObjective::BinaryLogLoss,
        scores,
        targets,
        weights,
        out_gh,
        pool,
    )
}

/// Evaluates weighted mean squared error `sum(w_i * (f_i - y_i)^2) / sum(w_i)` using
/// fixed-block deterministic reduction (`1T == NT` bit-identical).
pub fn eval_l2_mse(
    scores: &[f64],
    targets: &[f32],
    weights: Option<&[f32]>,
    determinism: &DeterminismConfig,
    pool: &ThreadPool,
) -> Result<f64> {
    const CTX: &str = "eval_l2_mse";
    determinism.validate()?;
    let n = validate_non_empty_targets(CTX, targets)?;
    if scores.len() != n {
        return Err(ArborError::ShapeMismatch {
            context: CTX,
            expected: n,
            actual: scores.len(),
        });
    }
    validate_optional_weights_len(weights, n)?;

    let (sum_loss, sum_w, _) = wave_reduce_3(
        n,
        determinism.deterministic_row_block_size,
        pool,
        |start, end| {
            let mut b_loss = 0.0f64;
            let mut b_w = 0.0f64;
            match weights {
                Some(ws) => {
                    for i in start..end {
                        let y = targets[i];
                        let f = scores[i];
                        let w = ws[i];
                        if !y.is_finite() || !f.is_finite() || !w.is_finite() || w < 0.0 {
                            return Err(i);
                        }
                        let w64 = f64::from(w);
                        let diff = f - f64::from(y);
                        b_loss += w64 * (diff * diff);
                        b_w += w64;
                    }
                }
                None => {
                    for i in start..end {
                        let y = targets[i];
                        let f = scores[i];
                        if !y.is_finite() || !f.is_finite() {
                            return Err(i);
                        }
                        let diff = f - f64::from(y);
                        b_loss += diff * diff;
                    }
                    b_w = (end - start) as f64;
                }
            }
            Ok((b_loss, b_w, 0.0))
        },
        |bad_idx| diagnose_gradient_error(CTX, scores, targets, weights, bad_idx, false),
    )?;

    if !sum_w.is_finite() || sum_w <= 0.0 {
        return Err(ArborError::InvalidData {
            context: "weights",
            reason: format!("total sample weight must be finite and > 0.0, got {sum_w}"),
        });
    }
    let mse = sum_loss / sum_w;
    if !mse.is_finite() {
        return Err(ArborError::InvalidData {
            context: CTX,
            reason: format!("computed MSE is non-finite: {mse}"),
        });
    }
    Ok(mse)
}

/// Evaluates weighted binary cross-entropy loss from raw margins `f_i` using
/// [`binary_logloss_sample`] and fixed-block deterministic reduction (`1T == NT` bit-identical).
pub fn eval_binary_logloss_raw(
    raw_scores: &[f64],
    targets: &[f32],
    weights: Option<&[f32]>,
    determinism: &DeterminismConfig,
    pool: &ThreadPool,
) -> Result<f64> {
    const CTX: &str = "eval_binary_logloss_raw";
    determinism.validate()?;
    let n = validate_non_empty_targets(CTX, targets)?;
    if raw_scores.len() != n {
        return Err(ArborError::ShapeMismatch {
            context: CTX,
            expected: n,
            actual: raw_scores.len(),
        });
    }
    validate_optional_weights_len(weights, n)?;

    let (sum_loss, sum_w, _) = wave_reduce_3(
        n,
        determinism.deterministic_row_block_size,
        pool,
        |start, end| {
            let mut b_loss = 0.0f64;
            let mut b_w = 0.0f64;
            match weights {
                Some(ws) => {
                    for i in start..end {
                        let y = targets[i];
                        let f = raw_scores[i];
                        let w = ws[i];
                        if !y.is_finite()
                            || !(0.0..=1.0).contains(&y)
                            || !f.is_finite()
                            || !w.is_finite()
                            || w < 0.0
                        {
                            return Err(i);
                        }
                        let w64 = f64::from(w);
                        if w64 > 0.0 {
                            b_loss += w64 * binary_logloss_sample(f64::from(y), f);
                            b_w += w64;
                        }
                    }
                }
                None => {
                    for i in start..end {
                        let y = targets[i];
                        let f = raw_scores[i];
                        if !y.is_finite() || !(0.0..=1.0).contains(&y) || !f.is_finite() {
                            return Err(i);
                        }
                        b_loss += binary_logloss_sample(f64::from(y), f);
                    }
                    b_w = (end - start) as f64;
                }
            }
            Ok((b_loss, b_w, 0.0))
        },
        |bad_idx| diagnose_gradient_error(CTX, raw_scores, targets, weights, bad_idx, true),
    )?;

    if !sum_w.is_finite() || sum_w <= 0.0 {
        return Err(ArborError::InvalidData {
            context: "weights",
            reason: format!("total sample weight must be finite and > 0.0, got {sum_w}"),
        });
    }
    let loss = sum_loss / sum_w;
    if !loss.is_finite() {
        return Err(ArborError::InvalidData {
            context: CTX,
            reason: format!("computed binary log-loss is non-finite: {loss}"),
        });
    }
    Ok(loss)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::rng::Xoshiro256PlusPlus;

    // M3-T10
    #[test]
    fn extreme_raw_score_sigmoid_and_binary_logloss_safety() {
        for &abs_f in &[0.0f64, 20.0, 40.0, 50.0, 100.0, 500.0, 10_000.0, 1e300] {
            for &f in &[-abs_f, abs_f] {
                let p_single = sigmoid_f64(f);
                let (p, q) = sigmoid_pair_f64(f);
                assert!(p_single.is_finite() && (0.0..=1.0).contains(&p_single));
                assert!(p.is_finite() && (0.0..=1.0).contains(&p));
                assert!(q.is_finite() && (0.0..=1.0).contains(&q));
                #[cfg(not(miri))]
                assert_eq!(p_single.to_bits(), p.to_bits());
                #[cfg(miri)]
                assert!(p_single.to_bits().abs_diff(p.to_bits()) <= 16);
                assert!(((p + q) - 1.0).abs() <= 16.0 * f64::EPSILON);

                for &y in &[0.0f64, 0.3, 1.0] {
                    let loss = binary_logloss_sample(y, f);
                    assert!(loss.is_finite(), "non-finite loss for y={y}, f={f}: {loss}");
                    assert!(loss >= 0.0, "negative loss for y={y}, f={f}: {loss}");

                    let (g, h) = binary_logloss_grad_hess_f64(y, f);
                    assert!(g.is_finite() && h.is_finite());
                    assert!(h >= BINARY_LOGLOSS_HESS_FLOOR);
                }
            }
        }

        // Exact minority-tail precision at |f| = 50 (zero `(50 + eps) - 50` cancellation!).
        // Under Miri, libm transcendentals (`exp`/`ln_1p`) deliberately add small ULP noise.
        #[cfg(not(miri))]
        let max_ulp: u64 = 1;
        #[cfg(miri)]
        let max_ulp: u64 = 32;

        let expected_exp_neg50 = (-50.0f64).exp();
        let loss_pos50 = binary_logloss_sample(1.0, 50.0);
        let ulp_diff_pos = loss_pos50.to_bits().abs_diff(expected_exp_neg50.to_bits());
        assert!(
            ulp_diff_pos <= max_ulp,
            "binary_logloss_sample(1.0, 50.0) = {loss_pos50:.17e}, expected {expected_exp_neg50:.17e} (ulp={ulp_diff_pos})"
        );

        let loss_neg50 = binary_logloss_sample(0.0, -50.0);
        let ulp_diff_neg = loss_neg50.to_bits().abs_diff(expected_exp_neg50.to_bits());
        assert!(
            ulp_diff_neg <= max_ulp,
            "binary_logloss_sample(0.0, -50.0) = {loss_neg50:.17e}, expected {expected_exp_neg50:.17e} (ulp={ulp_diff_neg})"
        );

        // Verify branch-split gradient retains full precision on minority tail at |f| = 50.
        #[cfg(not(miri))]
        let tail_rel_tol = 2.0 * f64::EPSILON;
        #[cfg(miri)]
        let tail_rel_tol = 32.0 * f64::EPSILON;

        let (g_pos50, h_pos50) = binary_logloss_grad_hess_f64(1.0, 50.0);
        assert!(
            (g_pos50 + expected_exp_neg50).abs() <= tail_rel_tol * expected_exp_neg50,
            "g(1.0, 50.0) lost tail precision: {g_pos50:.17e}"
        );
        assert_eq!(h_pos50, BINARY_LOGLOSS_HESS_FLOOR);

        let (g_neg50, h_neg50) = binary_logloss_grad_hess_f64(0.0, -50.0);
        assert!(
            (g_neg50 - expected_exp_neg50).abs() <= tail_rel_tol * expected_exp_neg50,
            "g(0.0, -50.0) lost tail precision: {g_neg50:.17e}"
        );
        assert_eq!(h_neg50, BINARY_LOGLOSS_HESS_FLOOR);
    }

    // M3-T11
    #[test]
    fn central_finite_difference_verification_l2_and_binary() {
        let eps_g = 1e-6f64;
        // Optimal O(eps_mach^(1/4)) step for central 2nd-order finite differences of f64 loss.
        let eps_h = 2e-4f64;
        let pool = ThreadPool::new(1).unwrap();
        let grid_f: Vec<f64> = (-16..=16).map(|k| (k as f64) * 0.5).collect();

        // 1. Binary log-loss (f64 analytic + f32 batch, unweighted and weighted).
        for &y in &[0.0f32, 0.3, 1.0] {
            let y64 = f64::from(y);
            let targets = vec![y; grid_f.len()];
            let weights: Vec<f32> = (0..grid_f.len())
                .map(|i| 0.5 + (i % 5) as f32 * 0.75)
                .collect();

            let mut gh_unw = vec![GradHess::default(); grid_f.len()];
            let mut gh_w = vec![GradHess::default(); grid_f.len()];
            compute_binary_logloss_gradients(&grid_f, &targets, None, &mut gh_unw, &pool).unwrap();
            compute_binary_logloss_gradients(&grid_f, &targets, Some(&weights), &mut gh_w, &pool)
                .unwrap();

            for (i, &f) in grid_f.iter().enumerate() {
                let fd_g = (binary_logloss_sample(y64, f + eps_g)
                    - binary_logloss_sample(y64, f - eps_g))
                    / (2.0 * eps_g);
                let fd_h = (binary_logloss_sample(y64, f + eps_h)
                    - 2.0 * binary_logloss_sample(y64, f)
                    + binary_logloss_sample(y64, f - eps_h))
                    / (eps_h * eps_h);
                let fd_h_from_g = (binary_logloss_grad_hess_f64(y64, f + eps_g).0
                    - binary_logloss_grad_hess_f64(y64, f - eps_g).0)
                    / (2.0 * eps_g);

                let (g64, h64) = binary_logloss_grad_hess_f64(y64, f);
                assert!(
                    (g64 - fd_g).abs() <= 1e-9,
                    "binary f64 grad FD mismatch at f={f}, y={y}: g64={g64}, fd_g={fd_g}"
                );
                assert!(
                    (h64 - fd_h).abs() <= 1e-6 * h64.max(1.0),
                    "binary f64 hess FD mismatch at f={f}, y={y}: h64={h64}, fd_h={fd_h}"
                );
                assert!(
                    (h64 - fd_h_from_g).abs() <= 1e-9,
                    "binary f64 hess-from-grad FD mismatch at f={f}, y={y}: h64={h64}, fd={fd_h_from_g}"
                );

                // f32 unweighted batch check
                let g32 = f64::from(gh_unw[i].grad);
                let h32 = f64::from(gh_unw[i].hess);
                assert!((g32 - fd_g).abs() <= 1e-6 * g32.abs().max(1.0));
                assert!((h32 - fd_h).abs() <= 1e-5 * h32.max(1.0));

                // f32 weighted batch check
                let w64 = f64::from(weights[i]);
                let gw32 = f64::from(gh_w[i].grad);
                let hw32 = f64::from(gh_w[i].hess);
                assert!((gw32 - w64 * fd_g).abs() <= 1e-6 * gw32.abs().max(1.0));
                assert!((hw32 - w64 * fd_h).abs() <= 1e-5 * hw32.max(1.0));
            }
        }

        // 2. L2 loss (0.5 * w * (f - y)^2 -> g = w * (f - y), h = w).
        let l2_targets: Vec<f32> = (0..grid_f.len())
            .map(|i| -10.0 + (i as f32) * 0.625)
            .collect();
        let l2_weights: Vec<f32> = (0..grid_f.len())
            .map(|i| 0.25 + (i % 7) as f32 * 1.1)
            .collect();
        let mut gh_l2_unw = vec![GradHess::default(); grid_f.len()];
        let mut gh_l2_w = vec![GradHess::default(); grid_f.len()];
        compute_l2_gradients(&grid_f, &l2_targets, None, &mut gh_l2_unw, &pool).unwrap();
        compute_l2_gradients(&grid_f, &l2_targets, Some(&l2_weights), &mut gh_l2_w, &pool).unwrap();

        for (i, &f) in grid_f.iter().enumerate() {
            let y = f64::from(l2_targets[i]);
            let l2_sample = |s: f64| 0.5 * (s - y) * (s - y);
            let fd_g = (l2_sample(f + eps_g) - l2_sample(f - eps_g)) / (2.0 * eps_g);
            let fd_h = (l2_sample(f + eps_h) - 2.0 * l2_sample(f) + l2_sample(f - eps_h))
                / (eps_h * eps_h);

            let g32 = f64::from(gh_l2_unw[i].grad);
            let h32 = f64::from(gh_l2_unw[i].hess);
            assert!((g32 - fd_g).abs() <= 1e-6 * g32.abs().max(1.0));
            assert!((h32 - fd_h).abs() <= 1e-5 * h32.max(1.0));

            let w = f64::from(l2_weights[i]);
            let gw32 = f64::from(gh_l2_w[i].grad);
            let hw32 = f64::from(gh_l2_w[i].hess);
            assert!((gw32 - w * fd_g).abs() <= 1e-6 * gw32.abs().max(1.0));
            assert!((hw32 - w * fd_h).abs() <= 1e-5 * hw32.max(1.0));
        }

        // Verify single f64 -> f32 rounding on weighted L2 (not double rounded).
        let s = [100.000_000_1f64];
        let y = [100.0f32];
        let w = [1e6f32];
        let mut out = [GradHess::default(); 1];
        compute_l2_gradients(&s, &y, Some(&w), &mut out, &pool).unwrap();
        let expected_single_round = ((s[0] - f64::from(y[0])) * f64::from(w[0])) as f32;
        assert_eq!(out[0].grad.to_bits(), expected_single_round.to_bits());
        assert!(
            out[0].grad > 0.0,
            "single f64 rounding must not collapse diff to 0"
        );
    }

    // M3-T12
    #[test]
    fn zero_extreme_single_class_weights_and_thread_invariant_determinism() {
        let pool1 = ThreadPool::new(1).unwrap();
        let pool_n = ThreadPool::new(if cfg!(miri) { 2 } else { 4 }).unwrap();
        let det = DeterminismConfig {
            seed: 42,
            deterministic: true,
            deterministic_row_block_size: 32,
        };

        // 1. w_i == 0.0 yields exact +0.0 GradHess on both L2 and BinaryLogLoss even at |f| = 100.
        let scores = [-100.0, 100.0, 0.5, -0.5];
        let targets = [0.0f32, 1.0, 1.0, 0.0];
        let weights = [0.0f32, 0.0, 2.5, 1.5];
        let mut gh_l2 = [GradHess::new(9.0, 9.0); 4];
        let mut gh_bin = [GradHess::new(9.0, 9.0); 4];
        compute_l2_gradients(&scores, &targets, Some(&weights), &mut gh_l2, &pool1).unwrap();
        compute_binary_logloss_gradients(&scores, &targets, Some(&weights), &mut gh_bin, &pool1)
            .unwrap();
        for idx in [0usize, 1] {
            assert_eq!(gh_l2[idx].grad.to_bits(), 0.0f32.to_bits());
            assert_eq!(gh_l2[idx].hess.to_bits(), 0.0f32.to_bits());
            assert_eq!(gh_bin[idx].grad.to_bits(), 0.0f32.to_bits());
            assert_eq!(gh_bin[idx].hess.to_bits(), 0.0f32.to_bits());
        }

        // 2. All-zero, negative, NaN, and inf weights rejected cleanly.
        assert!(matches!(
            validate_weights(&[0.0, 0.0, 0.0], 3),
            Err(ArborError::InvalidData { .. })
        ));
        assert!(matches!(
            validate_weights(&[1.0, -0.1, 1.0], 3),
            Err(ArborError::InvalidFloat { index: 1, .. })
        ));
        assert!(matches!(
            validate_weights(&[1.0, f32::NAN, 1.0], 3),
            Err(ArborError::InvalidFloat { index: 1, .. })
        ));
        assert!(matches!(
            validate_weights(&[1.0, f32::INFINITY, 1.0], 3),
            Err(ArborError::InvalidFloat { index: 1, .. })
        ));
        assert!(matches!(
            compute_l2_gradients(&scores, &targets, Some(&[0.0; 4]), &mut gh_l2, &pool1),
            Err(ArborError::InvalidData { .. })
        ));
        assert!(matches!(
            compute_binary_logloss_gradients(
                &scores,
                &targets,
                Some(&[0.0; 4]),
                &mut gh_bin,
                &pool1
            ),
            Err(ArborError::InvalidData { .. })
        ));

        // Target validators.
        assert!(validate_l2_targets(&[-5.0, 0.0, 5.0], 3).is_ok());
        assert!(matches!(
            validate_l2_targets(&[1.0, f32::NAN], 2),
            Err(ArborError::InvalidFloat { index: 1, .. })
        ));
        assert!(validate_binary_targets(&[0.0, 0.5, 1.0], 3).is_ok());
        assert!(matches!(
            validate_binary_targets(&[0.0, 1.1], 2),
            Err(ArborError::InvalidFloat { index: 1, .. })
        ));
        assert!(matches!(
            validate_binary_targets(&[-0.01, 1.0], 2),
            Err(ArborError::InvalidFloat { index: 0, .. })
        ));

        // 3. Single-class binary targets produce exact clamped init_score = ±34.538776394910684
        //    and finite initialized gradients.
        let all_ones = vec![1.0f32; 16];
        let all_zeros = vec![0.0f32; 16];
        let init_pos = binary_logloss_init_score(&all_ones, None, &det, &pool1).unwrap();
        let init_neg = binary_logloss_init_score(&all_zeros, None, &det, &pool1).unwrap();
        assert!((init_pos - 34.538_776_394_910_684).abs() <= 1e-12);
        assert!((init_neg + 34.538_776_394_910_684).abs() <= 1e-12);
        #[cfg(not(miri))]
        assert_eq!(init_pos.to_bits(), (-init_neg).to_bits());
        #[cfg(miri)]
        assert!(init_pos.to_bits().abs_diff((-init_neg).to_bits()) <= 16);

        let mut gh_pos = vec![GradHess::default(); 16];
        let mut gh_neg = vec![GradHess::default(); 16];
        compute_binary_logloss_gradients(&[init_pos; 16], &all_ones, None, &mut gh_pos, &pool1)
            .unwrap();
        compute_binary_logloss_gradients(&[init_neg; 16], &all_zeros, None, &mut gh_neg, &pool1)
            .unwrap();
        assert!(gh_pos.iter().all(|g| g.is_finite() && g.hess > 0.0));
        assert!(gh_neg.iter().all(|g| g.is_finite() && g.hess > 0.0));

        // 4. Bit-exact `1T == NT` determinism across init_score, gradients, and eval metrics.
        #[cfg(not(miri))]
        let n = 10_000usize;
        #[cfg(miri)]
        let n = 96usize;

        let mut rng = Xoshiro256PlusPlus::from_seed(0x0B1E_C71E);
        let l2_y: Vec<f32> = (0..n).map(|_| (rng.next_f32() - 0.5) * 20.0).collect();
        let bin_y: Vec<f32> = (0..n)
            .map(|i| {
                if i % 7 == 0 {
                    0.3
                } else if rng.next_f32() > 0.4 {
                    1.0
                } else {
                    0.0
                }
            })
            .collect();
        let ws: Vec<f32> = (0..n)
            .map(|i| {
                if i % 19 == 0 {
                    0.0
                } else {
                    rng.next_f32() * 3.0 + 0.1
                }
            })
            .collect();
        let sc: Vec<f64> = (0..n).map(|_| (rng.next_f64() - 0.5) * 12.0).collect();

        for w_opt in [None, Some(ws.as_slice())] {
            let l2_i1 = l2_init_score(&l2_y, w_opt, &det, &pool1).unwrap();
            let l2_in = l2_init_score(&l2_y, w_opt, &det, &pool_n).unwrap();
            assert_eq!(l2_i1.to_bits(), l2_in.to_bits());

            let b_i1 = binary_logloss_init_score(&bin_y, w_opt, &det, &pool1).unwrap();
            let b_in = binary_logloss_init_score(&bin_y, w_opt, &det, &pool_n).unwrap();
            #[cfg(not(miri))]
            assert_eq!(b_i1.to_bits(), b_in.to_bits());
            #[cfg(miri)]
            assert!((b_i1 - b_in).abs() <= 1e-12);

            let mse1 = eval_l2_mse(&sc, &l2_y, w_opt, &det, &pool1).unwrap();
            let msen = eval_l2_mse(&sc, &l2_y, w_opt, &det, &pool_n).unwrap();
            assert_eq!(mse1.to_bits(), msen.to_bits());

            let ll1 = eval_binary_logloss_raw(&sc, &bin_y, w_opt, &det, &pool1).unwrap();
            let lln = eval_binary_logloss_raw(&sc, &bin_y, w_opt, &det, &pool_n).unwrap();
            #[cfg(not(miri))]
            assert_eq!(ll1.to_bits(), lln.to_bits());
            #[cfg(miri)]
            assert!((ll1 - lln).abs() <= 1e-12);

            let mut g_l2_1 = vec![GradHess::default(); n];
            let mut g_l2_n = vec![GradHess::default(); n];
            compute_l2_gradients(&sc, &l2_y, w_opt, &mut g_l2_1, &pool1).unwrap();
            compute_l2_gradients(&sc, &l2_y, w_opt, &mut g_l2_n, &pool_n).unwrap();
            assert_eq!(g_l2_1, g_l2_n);

            let mut g_b_1 = vec![GradHess::default(); n];
            let mut g_b_n = vec![GradHess::default(); n];
            compute_binary_logloss_gradients(&sc, &bin_y, w_opt, &mut g_b_1, &pool1).unwrap();
            compute_binary_logloss_gradients(&sc, &bin_y, w_opt, &mut g_b_n, &pool_n).unwrap();
            #[cfg(not(miri))]
            assert_eq!(g_b_1, g_b_n);
            #[cfg(miri)]
            for (a, b) in g_b_1.iter().zip(g_b_n.iter()) {
                assert!((a.grad - b.grad).abs() <= 1e-6);
                assert!((a.hess - b.hess).abs() <= 1e-6);
            }
        }

        // 5. Earliest-index deterministic error reporting on parallel paths.
        let mut bad_scores = sc;
        let idx_a = n / 3;
        let idx_b = (2 * n) / 3;
        bad_scores[idx_a] = f64::INFINITY;
        bad_scores[idx_b] = f64::NAN;
        let mut out = vec![GradHess::default(); n];
        let e1 = compute_l2_gradients(&bad_scores, &l2_y, None, &mut out, &pool1).unwrap_err();
        let en = compute_l2_gradients(&bad_scores, &l2_y, None, &mut out, &pool_n).unwrap_err();
        assert_eq!(e1, en);
        assert!(matches!(
            e1,
            ArborError::InvalidFloat {
                context: "scores",
                index,
                ..
            } if index == idx_a
        ));
    }
}
