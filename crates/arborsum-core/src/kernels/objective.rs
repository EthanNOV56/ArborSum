//! Numerically hardened GBDT objective micro-kernels (`L2`, `L1`, `Huber`, `Quantile`,
//! `Poisson`, `Tweedie`, `BinaryLogLoss`, `MulticlassSoftmax`, `LambdaRank`) and exact
//! zero-allocation 1D convex regularized weighted quantile/median leaf solver.
//!
//! All computations in this module are 100% safe Rust (`#![deny(unsafe_code)]`) with:
//! - Overflow- and underflow-free branch-split logistic sigmoid `(p, q)` preserving full
//!   53-bit significand precision on the minority tail even for `|raw_score| > 40`.
//! - Cancellation-free algebraic binary and multiclass cross-entropy losses plus Böhning's
//!   tight `2 * p_k * q_k` diagonal softmax majorizer.
//! - Scale-invariant `f64` subgradient evaluation for `L1` / `Quantile` and exact zero-alloc
//!   regularized 1D convex quantile/median leaf renewal solver with box projection.
//! - Outlier-robust safeguarded Newton-bisection `Huber` M-estimator initialization.
//! - Clamped `[-50.0, 50.0]` `Poisson` and `Tweedie` log-link derivatives with curvature floor
//!   applied strictly *before* multiplying by sample weight (`w_i == 0.0 => (0.0, 0.0)`).
//! - Zero-allocation pre-sized query scratch for `LambdaRank` with exact `(0.0, 0.0)` on
//!   degenerate, 1-row, all-equal, or all-zero relevance groups (zero `NaN`s).
//! - Single `f64 -> f32` rounding on sample `(grad, hess)` pairs and fixed-block wave
//!   reductions delivering bit-for-bit `1T == NT` determinism.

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

/// Minimum unscaled curvature floor (`1e-16`) applied *before* sample weight multiplication for
/// `Poisson`, `Tweedie`, `MulticlassSoftmax`, and `LambdaRank`.
pub const GLM_HESS_FLOOR: f64 = 1e-16;

/// Symmetric raw-margin clamp `[-50.0, 50.0]` for `Poisson` log-link gradients and Hessians
/// (`exp(±50.0)` stays strictly finite in both `f64` and `f32`).
pub const POISSON_SCORE_CLAMP: f64 = 50.0;

/// Symmetric raw-margin clamp `[-50.0, 50.0]` for `Tweedie` log-link gradients and Hessians.
pub const TWEEDIE_SCORE_CLAMP: f64 = 50.0;

/// Minimum class prior probability epsilon for `MulticlassSoftmax` zero-sum log-prior init.
pub const MULTICLASS_INIT_PROB_EPS: f64 = 1e-15;

/// Maximum supported integer relevance label for `LambdaRank` (`2^30 - 1` fits exactly in `u32`/`f64`).
pub const LAMBDARANK_MAX_RELEVANCE: u32 = 30;

/// Canonical RankNet/LambdaRank pairwise sigmoid slope `sigma = 1.0`.
pub const LAMBDARANK_SIGMA: f64 = 1.0;

/// Maximum stack-allocated worker slots per parallel wave (`0` heap allocations).
const MAX_PARALLEL_SLOTS: usize = 64;

/// Maximum stack-allocated multiclass worker slots per parallel gradient pass.
#[cfg(not(miri))]
const MAX_MC_SLOTS: usize = 32;
#[cfg(miri)]
const MAX_MC_SLOTS: usize = 8;

/// Maximum classes written per stack-allocated zero-alloc multiclass pass.
#[cfg(not(miri))]
const MAX_STACK_CLASSES: usize = 16;
#[cfg(miri)]
const MAX_STACK_CLASSES: usize = 8;

/// Minimum row count to dispatch parallel gradient or block-reduction epochs.
#[cfg(not(miri))]
const PARALLEL_MIN_ROWS: usize = 4096;
#[cfg(miri)]
const PARALLEL_MIN_ROWS: usize = 32;

/// Minimum query count to dispatch parallel `LambdaRank` epochs.
#[cfg(not(miri))]
const PARALLEL_MIN_QUERIES: usize = 32;
#[cfg(miri)]
const PARALLEL_MIN_QUERIES: usize = 4;

/// Maximum safeguarded Newton-bisection iterations for `Huber` M-estimator initialization.
const HUBER_INIT_MAX_ITERS: usize = 128;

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

/// Per-sample L1 (absolute error) loss `|raw_score - target|`.
#[inline]
pub fn l1_loss_sample(target: f64, raw_score: f64) -> f64 {
    (raw_score - target).abs()
}

/// Unweighted `(grad, hess)` in `f64` for L1 loss (`sign(raw_score - target)`, `1.0`),
/// evaluated in `f64` before casting to `f32` so tiny negative residuals never sign-flip.
#[inline]
pub fn l1_grad_hess_f64(target: f64, raw_score: f64) -> (f64, f64) {
    let d = raw_score - target;
    let grad = if d > 0.0 {
        1.0
    } else if d < 0.0 {
        -1.0
    } else {
        0.0
    };
    (grad, 1.0)
}

/// Per-sample quantile (pinball) loss `rho_alpha(target - raw_score)`.
#[inline]
pub fn quantile_loss_sample(target: f64, raw_score: f64, alpha: f64) -> f64 {
    let r = target - raw_score;
    if r >= 0.0 {
        alpha * r
    } else {
        (alpha - 1.0) * r
    }
}

/// Unweighted `(grad, hess)` in `f64` for pinball loss (`1 - alpha` if `f > y`, `-alpha` if
/// `f < y`, `0.0` at exact kink `f == y`; unit curvature `1.0`).
#[inline]
pub fn quantile_grad_hess_f64(target: f64, raw_score: f64, alpha: f64) -> (f64, f64) {
    let d = raw_score - target;
    let grad = if d > 0.0 {
        1.0 - alpha
    } else if d < 0.0 {
        -alpha
    } else {
        0.0
    };
    (grad, 1.0)
}

/// Per-sample exact piecewise quadratic-linear Huber loss `l_delta(raw_score - target)`.
#[inline]
pub fn huber_loss_sample(target: f64, raw_score: f64, delta: f64) -> f64 {
    let abs_d = (raw_score - target).abs();
    if abs_d <= delta {
        0.5 * abs_d * abs_d
    } else {
        delta * (abs_d - 0.5 * delta)
    }
}

/// Unweighted `(grad, hess)` in `f64` for Huber loss: exact gradient `clamp(f - y, -delta, delta)`
/// and tight global 1-Lipschitz majorizer Hessian `1.0`.
#[inline]
pub fn huber_grad_hess_f64(target: f64, raw_score: f64, delta: f64) -> (f64, f64) {
    ((raw_score - target).clamp(-delta, delta), 1.0)
}

/// Per-sample clamped log-link Poisson negative log-likelihood `exp(f_c) - target * f_c`
/// with `f_c = raw_score.clamp(-POISSON_SCORE_CLAMP, POISSON_SCORE_CLAMP)`.
#[inline]
pub fn poisson_loss_sample(target: f64, raw_score: f64) -> f64 {
    let f_c = raw_score.clamp(-POISSON_SCORE_CLAMP, POISSON_SCORE_CLAMP);
    f_c.exp() - target * f_c
}

/// Unweighted `(grad, hess)` in `f64` for clamped log-link Poisson regression:
/// `grad = exp(f_c) - target`, `hess = exp(f_c).max(GLM_HESS_FLOOR)`.
#[inline]
pub fn poisson_grad_hess_f64(target: f64, raw_score: f64) -> (f64, f64) {
    let f_c = raw_score.clamp(-POISSON_SCORE_CLAMP, POISSON_SCORE_CLAMP);
    let mu = f_c.exp();
    (mu - target, mu.max(GLM_HESS_FLOOR))
}

/// Per-sample clamped log-link Tweedie negative log-likelihood for `variance_power in (1.0, 2.0)`.
#[inline]
pub fn tweedie_loss_sample(target: f64, raw_score: f64, variance_power: f64) -> f64 {
    let f_c = raw_score.clamp(-TWEEDIE_SCORE_CLAMP, TWEEDIE_SCORE_CLAMP);
    let a = 1.0 - variance_power;
    let b = 2.0 - variance_power;
    -target * (a * f_c).exp() / a + (b * f_c).exp() / b
}

/// Unweighted `(grad, hess)` in `f64` for clamped log-link Tweedie regression (`1 < p < 2`):
/// `grad = -y * exp((1 - p) f_c) + exp((2 - p) f_c)`,
/// `hess = (-y * (1 - p) * exp((1 - p) f_c) + (2 - p) * exp((2 - p) f_c)).max(GLM_HESS_FLOOR)`.
#[inline]
pub fn tweedie_grad_hess_f64(target: f64, raw_score: f64, variance_power: f64) -> (f64, f64) {
    let f_c = raw_score.clamp(-TWEEDIE_SCORE_CLAMP, TWEEDIE_SCORE_CLAMP);
    let a = 1.0 - variance_power;
    let b = 2.0 - variance_power;
    let e1 = (a * f_c).exp();
    let e2 = (b * f_c).exp();
    let grad = -target * e1 + e2;
    let hess = (-target * a * e1 + b * e2).max(GLM_HESS_FLOOR);
    (grad, hess)
}

/// Computes `(max_score, argmax_k, sum_non_argmax, z)` for a validated finite row of `K >= 3`
/// softmax logits so that BOTH `p_k` and `q_k = 1 - p_k` are cancellation-free for every class.
#[inline]
fn multiclass_softmax_row_stats(row_scores: &[f64]) -> (f64, usize, f64, f64) {
    let mut max_score = f64::NEG_INFINITY;
    let mut argmax_k = 0usize;
    for (k, &s) in row_scores.iter().enumerate() {
        if s > max_score {
            max_score = s;
            argmax_k = k;
        }
    }
    let mut sum_non_argmax = 0.0_f64;
    for (k, &s) in row_scores.iter().enumerate() {
        if k != argmax_k {
            sum_non_argmax += (s - max_score).exp();
        }
    }
    let z = 1.0 + sum_non_argmax;
    (max_score, argmax_k, sum_non_argmax, z)
}

/// Cancellation-free per-sample multiclass softmax cross-entropy loss for validated finite
/// `row_scores` (`len >= 3`) and `true_class < row_scores.len()`.
#[inline]
pub fn multiclass_softmax_loss_sample(row_scores: &[f64], true_class: usize) -> f64 {
    let (max_score, argmax_k, sum_non_argmax, z) = multiclass_softmax_row_stats(row_scores);
    if true_class == argmax_k {
        sum_non_argmax.ln_1p()
    } else {
        let f_true = row_scores[true_class];
        if f_true == max_score {
            z.ln()
        } else {
            z.ln() + (max_score - f_true)
        }
    }
}

/// Cancellation-free `(p_k, q_k)` and Böhning-majorized `(grad_k, hess_k)` for one class `k`
/// given precomputed [`multiclass_softmax_row_stats`].
#[inline]
fn multiclass_class_grad_hess_from_stats(
    score_k: f64,
    k: usize,
    true_class: usize,
    max_score: f64,
    argmax_k: usize,
    sum_non_argmax: f64,
    z: f64,
) -> (f64, f64) {
    let (p_k, q_k) = if k == argmax_k {
        (1.0 / z, sum_non_argmax / z)
    } else {
        let e_k = (score_k - max_score).exp();
        (e_k / z, (z - e_k) / z)
    };
    let grad = if k == true_class { -q_k } else { p_k };
    let hess = (2.0 * p_k * q_k).max(GLM_HESS_FLOOR);
    (grad, hess)
}

/// Computes unweighted cancellation-free multiclass softmax gradients and Böhning `2 * p_k * q_k`
/// diagonal majorizer Hessians for one row into `out_grad` and `out_hess`.
pub fn multiclass_softmax_row_grad_hess_f64(
    row_scores: &[f64],
    true_class: usize,
    out_grad: &mut [f64],
    out_hess: &mut [f64],
) -> Result<()> {
    const CTX: &str = "multiclass_softmax_row_grad_hess_f64";
    let k_total = row_scores.len();
    if k_total < 3 {
        return Err(ArborError::InvalidConfig {
            field: "num_classes",
            reason: format!("must be >= 3 for MulticlassSoftmax, got {k_total}"),
        });
    }
    if out_grad.len() != k_total {
        return Err(ArborError::ShapeMismatch {
            context: CTX,
            expected: k_total,
            actual: out_grad.len(),
        });
    }
    if out_hess.len() != k_total {
        return Err(ArborError::ShapeMismatch {
            context: CTX,
            expected: k_total,
            actual: out_hess.len(),
        });
    }
    if true_class >= k_total {
        return Err(ArborError::InvalidData {
            context: "MulticlassSoftmax::targets",
            reason: format!("true_class ({true_class}) out of range 0..{k_total}"),
        });
    }
    for (idx, &s) in row_scores.iter().enumerate() {
        if !s.is_finite() {
            return Err(ArborError::InvalidFloat {
                context: "scores",
                index: idx,
                value: s,
            });
        }
    }

    let (max_score, argmax_k, sum_non_argmax, z) = multiclass_softmax_row_stats(row_scores);
    for k in 0..k_total {
        let (g, h) = multiclass_class_grad_hess_from_stats(
            row_scores[k],
            k,
            true_class,
            max_score,
            argmax_k,
            sum_non_argmax,
            z,
        );
        out_grad[k] = g;
        out_hess[k] = h;
    }
    Ok(())
}

/// Exponential relevance gain `2^y - 1` for validated integer relevance `y in 0..=30`.
#[inline]
pub fn lambdarank_gain_f64(relevance: u32) -> f64 {
    debug_assert!(relevance <= LAMBDARANK_MAX_RELEVANCE);
    ((1u64 << relevance) - 1) as f64
}

/// Position discount `1.0 / log2(rank + 2)` for 0-based document rank `rank`.
#[inline]
pub fn lambdarank_discount_f64(rank: usize) -> f64 {
    1.0 / ((rank + 2) as f64).log2()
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

/// Validates non-empty finite non-negative targets (`y_i >= 0.0`) for log-link GLM objectives
/// (`Poisson`, `Tweedie`).
pub fn validate_non_negative_targets(
    targets: &[f32],
    expected_len: usize,
    context: &'static str,
) -> Result<()> {
    if expected_len == 0 {
        return Err(ArborError::InvalidData {
            context,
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
        if y < 0.0 {
            return Err(ArborError::InvalidData {
                context,
                reason: format!("target at index {idx} must be >= 0.0, got {y}"),
            });
        }
    }
    Ok(())
}

/// Validates non-empty integer class labels in `0..num_classes` (`num_classes >= 3`) for
/// `MulticlassSoftmax`.
pub fn validate_multiclass_targets(
    targets: &[f32],
    expected_len: usize,
    num_classes: u32,
) -> Result<()> {
    validate_num_classes(num_classes)?;
    if expected_len == 0 {
        return Err(ArborError::InvalidData {
            context: "MulticlassSoftmax::targets",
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

    let k_f64 = f64::from(num_classes);
    for (idx, &y) in targets.iter().enumerate() {
        if !y.is_finite() {
            return Err(ArborError::InvalidFloat {
                context: "targets",
                index: idx,
                value: f64::from(y),
            });
        }
        let y64 = f64::from(y);
        if y64 < 0.0 || y64 >= k_f64 || y64.fract() != 0.0 {
            return Err(ArborError::InvalidData {
                context: "MulticlassSoftmax::targets",
                reason: format!(
                    "target at index {idx} must be an integer in 0..{num_classes}, got {y}"
                ),
            });
        }
    }
    Ok(())
}

/// Validates non-empty `LambdaRank` query groups and integer relevance targets in `0..=30`,
/// returning the maximum query group size.
pub fn validate_lambdarank_targets_and_groups(
    targets: &[f32],
    groups: &[u32],
    expected_len: usize,
) -> Result<usize> {
    if expected_len == 0 {
        return Err(ArborError::InvalidData {
            context: "LambdaRank::targets",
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
    if groups.is_empty() {
        return Err(ArborError::InvalidData {
            context: "LambdaRank::groups",
            reason: "groups must not be empty".to_string(),
        });
    }

    let mut total = 0usize;
    let mut max_group_len = 0usize;
    for (q_idx, &g) in groups.iter().enumerate() {
        if g == 0 {
            return Err(ArborError::InvalidData {
                context: "LambdaRank::groups",
                reason: format!("group {q_idx} size must be >= 1, got 0"),
            });
        }
        let g_usize = g as usize;
        total = total
            .checked_add(g_usize)
            .ok_or_else(|| ArborError::InvalidData {
                context: "LambdaRank::groups",
                reason: "sum of group sizes overflows usize".to_string(),
            })?;
        if g_usize > max_group_len {
            max_group_len = g_usize;
        }
    }
    if total != expected_len {
        return Err(ArborError::ShapeMismatch {
            context: "LambdaRank::groups",
            expected: expected_len,
            actual: total,
        });
    }

    let max_rel_f64 = f64::from(LAMBDARANK_MAX_RELEVANCE);
    for (idx, &y) in targets.iter().enumerate() {
        if !y.is_finite() {
            return Err(ArborError::InvalidFloat {
                context: "targets",
                index: idx,
                value: f64::from(y),
            });
        }
        let y64 = f64::from(y);
        if y64 < 0.0 || y64 > max_rel_f64 || y64.fract() != 0.0 {
            return Err(ArborError::InvalidData {
                context: "LambdaRank::targets",
                reason: format!(
                    "relevance target at index {idx} must be an integer in 0..={LAMBDARANK_MAX_RELEVANCE}, got {y}"
                ),
            });
        }
    }
    Ok(max_group_len)
}

/// Validates non-negative finite sample weights for `LambdaRank` and enforces uniform query-level
/// weights (`weights[start + j] == weights[start]` within every query group).
pub fn validate_lambdarank_query_weights(
    weights: &[f32],
    groups: &[u32],
    expected_len: usize,
) -> Result<()> {
    validate_weights(weights, expected_len)?;
    let mut offset = 0usize;
    for (q_idx, &g) in groups.iter().enumerate() {
        let m = g as usize;
        if offset.checked_add(m).is_none_or(|end| end > expected_len) {
            return Err(ArborError::ShapeMismatch {
                context: "LambdaRank::groups",
                expected: expected_len,
                actual: offset.saturating_add(m),
            });
        }
        let w0 = weights[offset];
        for j in 1..m {
            let wj = weights[offset + j];
            if wj != w0 {
                return Err(ArborError::InvalidData {
                    context: "LambdaRank::weights",
                    reason: format!(
                        "query {q_idx} has non-uniform sample weights: row {} ({wj}) != row {offset} ({w0})",
                        offset + j
                    ),
                });
            }
        }
        offset += m;
    }
    if offset != expected_len {
        return Err(ArborError::ShapeMismatch {
            context: "LambdaRank::groups",
            expected: expected_len,
            actual: offset,
        });
    }
    Ok(())
}

#[inline]
fn validate_huber_delta(delta: f64) -> Result<()> {
    if !delta.is_finite() || delta <= 0.0 {
        return Err(ArborError::InvalidConfig {
            field: "delta",
            reason: format!("must be finite and > 0.0, got {delta}"),
        });
    }
    Ok(())
}

#[inline]
fn validate_quantile_alpha(alpha: f64) -> Result<()> {
    if !alpha.is_finite() || alpha <= 0.0 || alpha >= 1.0 {
        return Err(ArborError::InvalidConfig {
            field: "alpha",
            reason: format!("must be finite and in (0.0, 1.0), got {alpha}"),
        });
    }
    Ok(())
}

#[inline]
fn validate_tweedie_power(variance_power: f64) -> Result<()> {
    if !variance_power.is_finite() || variance_power <= 1.0 || variance_power >= 2.0 {
        return Err(ArborError::InvalidConfig {
            field: "variance_power",
            reason: format!("must be finite and in (1.0, 2.0), got {variance_power}"),
        });
    }
    Ok(())
}

#[inline]
fn validate_num_classes(num_classes: u32) -> Result<()> {
    if num_classes < 3 {
        return Err(ArborError::InvalidConfig {
            field: "num_classes",
            reason: format!(
                "must be >= 3 for MulticlassSoftmax (use BinaryLogLoss for 2 classes), got {num_classes}"
            ),
        });
    }
    Ok(())
}

#[inline]
fn validate_ndcg_truncation(ndcg_truncation: u32) -> Result<()> {
    if ndcg_truncation == 0 {
        return Err(ArborError::InvalidConfig {
            field: "ndcg_truncation",
            reason: "must be >= 1, got 0".to_string(),
        });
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
fn scalar_grad_hess_sample(
    kind: GradObjective,
    score: f64,
    target: f32,
    weight: Option<f32>,
) -> Option<(GradHess, f64)> {
    if !kind.is_valid_target(target) || !score.is_finite() {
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
            let (raw_g, raw_h) = kind.raw_grad_hess_f64(f64::from(target), score);
            let g = (raw_g * w64) as f32;
            let h = if kind.has_unit_hess() {
                w
            } else {
                (raw_h * w64) as f32
            };
            if !g.is_finite() || !h.is_finite() {
                return None;
            }
            Some((GradHess::new(g, h), w64))
        }
        None => {
            let (raw_g, raw_h) = kind.raw_grad_hess_f64(f64::from(target), score);
            let g = raw_g as f32;
            let h = if kind.has_unit_hess() {
                1.0
            } else {
                raw_h as f32
            };
            if !g.is_finite() || !h.is_finite() {
                return None;
            }
            Some((GradHess::new(g, h), 1.0))
        }
    }
}

fn diagnose_gradient_error(
    kind: GradObjective,
    context: &'static str,
    scores: &[f64],
    targets: &[f32],
    weights: Option<&[f32]>,
    idx: usize,
) -> ArborError {
    let y = targets[idx];
    if !y.is_finite() {
        return ArborError::InvalidFloat {
            context: "targets",
            index: idx,
            value: f64::from(y),
        };
    }
    if !kind.is_valid_target(y) {
        return match kind {
            GradObjective::BinaryLogLoss => ArborError::InvalidFloat {
                context: "targets",
                index: idx,
                value: f64::from(y),
            },
            GradObjective::Poisson => ArborError::InvalidData {
                context: "Poisson::targets",
                reason: format!("target at index {idx} must be >= 0.0, got {y}"),
            },
            GradObjective::Tweedie { .. } => ArborError::InvalidData {
                context: "Tweedie::targets",
                reason: format!("target at index {idx} must be >= 0.0, got {y}"),
            },
            _ => ArborError::InvalidFloat {
                context: "targets",
                index: idx,
                value: f64::from(y),
            },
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
    L1,
    Huber { delta: f64 },
    Quantile { alpha: f64 },
    Poisson,
    Tweedie { variance_power: f64 },
    BinaryLogLoss,
}

impl GradObjective {
    #[inline]
    const fn context(self) -> &'static str {
        match self {
            Self::L2 => "compute_l2_gradients",
            Self::L1 => "compute_l1_gradients",
            Self::Huber { .. } => "compute_huber_gradients",
            Self::Quantile { .. } => "compute_quantile_gradients",
            Self::Poisson => "compute_poisson_gradients",
            Self::Tweedie { .. } => "compute_tweedie_gradients",
            Self::BinaryLogLoss => "compute_binary_logloss_gradients",
        }
    }

    #[inline]
    const fn eval_context(self) -> &'static str {
        match self {
            Self::L2 => "eval_l2_mse",
            Self::L1 => "eval_l1_mae",
            Self::Huber { .. } => "eval_huber_loss",
            Self::Quantile { .. } => "eval_quantile_loss",
            Self::Poisson => "eval_poisson_loss",
            Self::Tweedie { .. } => "eval_tweedie_loss",
            Self::BinaryLogLoss => "eval_binary_logloss_raw",
        }
    }

    #[inline]
    const fn has_unit_hess(self) -> bool {
        matches!(
            self,
            Self::L2 | Self::L1 | Self::Huber { .. } | Self::Quantile { .. }
        )
    }

    #[inline]
    fn is_valid_target(self, target: f32) -> bool {
        if !target.is_finite() {
            return false;
        }
        match self {
            Self::L2 | Self::L1 | Self::Huber { .. } | Self::Quantile { .. } => true,
            Self::Poisson | Self::Tweedie { .. } => target >= 0.0,
            Self::BinaryLogLoss => (0.0..=1.0).contains(&target),
        }
    }

    #[inline]
    fn raw_grad_hess_f64(self, target: f64, score: f64) -> (f64, f64) {
        match self {
            Self::L2 => (score - target, 1.0),
            Self::L1 => l1_grad_hess_f64(target, score),
            Self::Huber { delta } => huber_grad_hess_f64(target, score, delta),
            Self::Quantile { alpha } => quantile_grad_hess_f64(target, score, alpha),
            Self::Poisson => poisson_grad_hess_f64(target, score),
            Self::Tweedie { variance_power } => {
                tweedie_grad_hess_f64(target, score, variance_power)
            }
            Self::BinaryLogLoss => binary_logloss_grad_hess_f64(target, score),
        }
    }

    #[inline]
    fn sample_loss(self, target: f64, score: f64) -> f64 {
        match self {
            Self::L2 => {
                let d = score - target;
                d * d
            }
            Self::L1 => l1_loss_sample(target, score),
            Self::Huber { delta } => huber_loss_sample(target, score, delta),
            Self::Quantile { alpha } => quantile_loss_sample(target, score, alpha),
            Self::Poisson => poisson_loss_sample(target, score),
            Self::Tweedie { variance_power } => tweedie_loss_sample(target, score, variance_power),
            Self::BinaryLogLoss => binary_logloss_sample(target, score),
        }
    }

    #[inline]
    fn eval_sample(self, score: f64, target: f32, weight: Option<f32>) -> Option<(GradHess, f64)> {
        scalar_grad_hess_sample(self, score, target, weight)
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
                    kind, context, scores, targets, weights, i,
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
            kind, context, scores, targets, weights, err_idx,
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

fn eval_scalar_loss_wave(
    kind: GradObjective,
    scores: &[f64],
    targets: &[f32],
    weights: Option<&[f32]>,
    determinism: &DeterminismConfig,
    pool: &ThreadPool,
) -> Result<f64> {
    let ctx = kind.eval_context();
    determinism.validate()?;
    let n = validate_non_empty_targets(ctx, targets)?;
    if scores.len() != n {
        return Err(ArborError::ShapeMismatch {
            context: ctx,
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
                        if !kind.is_valid_target(y) || !f.is_finite() || !w.is_finite() || w < 0.0 {
                            return Err(i);
                        }
                        let w64 = f64::from(w);
                        if w64 > 0.0 {
                            b_loss += w64 * kind.sample_loss(f64::from(y), f);
                            b_w += w64;
                        }
                    }
                }
                None => {
                    for i in start..end {
                        let y = targets[i];
                        let f = scores[i];
                        if !kind.is_valid_target(y) || !f.is_finite() {
                            return Err(i);
                        }
                        b_loss += kind.sample_loss(f64::from(y), f);
                    }
                    b_w = (end - start) as f64;
                }
            }
            Ok((b_loss, b_w, 0.0))
        },
        |bad_idx| diagnose_gradient_error(kind, ctx, scores, targets, weights, bad_idx),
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
            context: ctx,
            reason: format!("computed loss is non-finite: {loss}"),
        });
    }
    Ok(loss)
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

/// Computes sample-level L1 subgradients `g_i = f32(sign(f_i - y_i) * w_i)` (evaluated in `f64`
/// before casting) and unit curvature Hessians `h_i = f32(w_i)` with zero heap allocations.
pub fn compute_l1_gradients(
    scores: &[f64],
    targets: &[f32],
    weights: Option<&[f32]>,
    out_gh: &mut [GradHess],
    pool: &ThreadPool,
) -> Result<()> {
    parallel_compute_gradients(GradObjective::L1, scores, targets, weights, out_gh, pool)
}

/// Computes sample-level exact Huber gradients `g_i = f32(clamp(f_i - y_i, -delta, delta) * w_i)`
/// and tight global 1-Lipschitz majorizer Hessians `h_i = f32(w_i)` with zero heap allocations.
pub fn compute_huber_gradients(
    scores: &[f64],
    targets: &[f32],
    weights: Option<&[f32]>,
    delta: f64,
    out_gh: &mut [GradHess],
    pool: &ThreadPool,
) -> Result<()> {
    validate_huber_delta(delta)?;
    parallel_compute_gradients(
        GradObjective::Huber { delta },
        scores,
        targets,
        weights,
        out_gh,
        pool,
    )
}

/// Computes sample-level quantile (pinball) subgradients in `f64` prior to `f32` cast and
/// unit curvature Hessians `h_i = f32(w_i)` with zero heap allocations.
pub fn compute_quantile_gradients(
    scores: &[f64],
    targets: &[f32],
    weights: Option<&[f32]>,
    alpha: f64,
    out_gh: &mut [GradHess],
    pool: &ThreadPool,
) -> Result<()> {
    validate_quantile_alpha(alpha)?;
    parallel_compute_gradients(
        GradObjective::Quantile { alpha },
        scores,
        targets,
        weights,
        out_gh,
        pool,
    )
}

/// Computes sample-level clamped log-link Poisson gradients and floored Hessians
/// (`w_i == 0.0 => (0.0, 0.0)`) with zero heap allocations.
pub fn compute_poisson_gradients(
    scores: &[f64],
    targets: &[f32],
    weights: Option<&[f32]>,
    out_gh: &mut [GradHess],
    pool: &ThreadPool,
) -> Result<()> {
    parallel_compute_gradients(
        GradObjective::Poisson,
        scores,
        targets,
        weights,
        out_gh,
        pool,
    )
}

/// Computes sample-level clamped log-link Tweedie gradients and floored Hessians
/// (`w_i == 0.0 => (0.0, 0.0)`) with zero heap allocations.
pub fn compute_tweedie_gradients(
    scores: &[f64],
    targets: &[f32],
    weights: Option<&[f32]>,
    variance_power: f64,
    out_gh: &mut [GradHess],
    pool: &ThreadPool,
) -> Result<()> {
    validate_tweedie_power(variance_power)?;
    parallel_compute_gradients(
        GradObjective::Tweedie { variance_power },
        scores,
        targets,
        weights,
        out_gh,
        pool,
    )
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

/// Parameter bundle for [`solve_regularized_weighted_quantile_in_place`].
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct QuantileRenewalParams {
    /// Loss multiplier (`2.0` for `L1` since `|r| = 2 * rho_0.5(r)`, `1.0` for `Quantile`).
    pub loss_scale: f64,
    /// Target quantile strictly in `(0.0, 1.0)` (`0.5` for `L1`).
    pub alpha: f64,
    /// Total leaf sample count used by `path_smooth` (`n / (n + path_smooth)`).
    pub leaf_sample_count: usize,
    /// L1 leaf weight penalty (`>= 0.0`).
    pub reg_alpha: f64,
    /// L2 leaf weight penalty (`>= 0.0`).
    pub reg_lambda: f64,
    /// Parent-child leaf smoothing strength (`>= 0.0`).
    pub path_smooth: f64,
    /// Unshrunk parent node weight (`None` for the root leaf, `Some(w_parent)` for non-root
    /// leaves so `path_smooth` blends `(n * w_clamp + path_smooth * w_parent) / (n + path_smooth)`).
    pub parent_weight: Option<f64>,
    /// Optional positive finite symmetric absolute leaf step cap (`[-M, +M]`).
    pub max_delta_step: Option<f64>,
    /// Closed lower monotone constraint bound (`<= max_bound`, may be `-inf`).
    pub min_bound: f64,
    /// Closed upper monotone constraint bound (`>= min_bound`, may be `+inf`).
    pub max_bound: f64,
}

impl QuantileRenewalParams {
    /// Constructs unregularized, unconstrained weighted quantile parameters.
    #[inline]
    pub const fn unregularized(loss_scale: f64, alpha: f64) -> Self {
        Self {
            loss_scale,
            alpha,
            leaf_sample_count: 0,
            reg_alpha: 0.0,
            reg_lambda: 0.0,
            path_smooth: 0.0,
            parent_weight: None,
            max_delta_step: None,
            min_bound: f64::NEG_INFINITY,
            max_bound: f64::INFINITY,
        }
    }
}

/// Applies the exact M3 leaf post-processing order (Erratum E2):
/// 1. symmetric `max_delta_step` clamp `[-M, +M]`,
/// 2. non-root `path_smooth` blend `(n * w + s * w_parent) / (n + s)`,
/// 3. monotone box projection `[min_bound, max_bound]`,
/// 4. canonicalize `-0.0` to `+0.0`.
#[inline]
fn finalize_renewed_leaf_weight(w_raw: f64, params: &QuantileRenewalParams) -> f64 {
    let w_clamp = match params.max_delta_step {
        Some(m) => w_raw.clamp(-m, m),
        None => w_raw,
    };
    let w_smooth = match params.parent_weight {
        Some(pw) if params.path_smooth > 0.0 => {
            let n_f = params.leaf_sample_count as f64;
            (n_f * w_clamp + params.path_smooth * pw) / (n_f + params.path_smooth)
        }
        _ => w_clamp,
    };
    let out = w_smooth.clamp(params.min_bound, params.max_bound);
    if out == 0.0 { 0.0 } else { out }
}

/// Solves the exact 1D convex regularized weighted quantile/median problem
/// `min_w c * sum_i w_i * rho_alpha(r_i - w) + reg_alpha * |w| + 0.5 * reg_lambda * w^2`
/// followed by optional `path_smooth` scaling and exact box projection onto `[-max_delta_step,
/// +max_delta_step]` and `[min_bound, max_bound]` in `O(m log m)` with **zero heap allocations**.
///
/// The first `active_count` slots of `pairs` must hold `(residual_i, effective_weight_i)`.
/// When `params.reg_alpha > 0.0`, `pairs.len()` must be `>= positive_weight_count + 1` to
/// accommodate the unified L1 pseudo-breakpoint `(0.0, 2.0 * reg_alpha)` without allocating.
pub fn solve_regularized_weighted_quantile_in_place(
    pairs: &mut [(f64, f64)],
    active_count: usize,
    params: QuantileRenewalParams,
) -> Result<f64> {
    const CTX: &str = "solve_regularized_weighted_quantile_in_place";
    if active_count > pairs.len() {
        return Err(ArborError::ShapeMismatch {
            context: CTX,
            expected: active_count,
            actual: pairs.len(),
        });
    }
    if !params.loss_scale.is_finite() || params.loss_scale <= 0.0 {
        return Err(ArborError::InvalidConfig {
            field: "loss_scale",
            reason: format!("must be finite and > 0.0, got {}", params.loss_scale),
        });
    }
    validate_quantile_alpha(params.alpha)?;
    if !params.reg_alpha.is_finite() || params.reg_alpha < 0.0 {
        return Err(ArborError::InvalidConfig {
            field: "reg_alpha",
            reason: format!("must be finite and >= 0.0, got {}", params.reg_alpha),
        });
    }
    if !params.reg_lambda.is_finite() || params.reg_lambda < 0.0 {
        return Err(ArborError::InvalidConfig {
            field: "reg_lambda",
            reason: format!("must be finite and >= 0.0, got {}", params.reg_lambda),
        });
    }
    if !params.path_smooth.is_finite() || params.path_smooth < 0.0 {
        return Err(ArborError::InvalidConfig {
            field: "path_smooth",
            reason: format!("must be finite and >= 0.0, got {}", params.path_smooth),
        });
    }
    if let Some(pw) = params.parent_weight
        && !pw.is_finite()
    {
        return Err(ArborError::InvalidFloat {
            context: "parent_weight",
            index: 0,
            value: pw,
        });
    }
    if let Some(m) = params.max_delta_step
        && (!m.is_finite() || m <= 0.0)
    {
        return Err(ArborError::InvalidConfig {
            field: "max_delta_step",
            reason: format!("must be finite and > 0.0, got {m}"),
        });
    }
    if params.min_bound.is_nan() || params.max_bound.is_nan() || params.min_bound > params.max_bound
    {
        return Err(ArborError::InvalidData {
            context: CTX,
            reason: format!(
                "invalid monotone bounds [{}, {}]",
                params.min_bound, params.max_bound
            ),
        });
    }

    let mut kept = 0usize;
    let mut sum_w = 0.0_f64;
    for i in 0..active_count {
        let (r, w) = pairs[i];
        if !r.is_finite() {
            return Err(ArborError::InvalidFloat {
                context: "quantile_residuals",
                index: i,
                value: r,
            });
        }
        if !w.is_finite() || w < 0.0 {
            return Err(ArborError::InvalidFloat {
                context: "quantile_weights",
                index: i,
                value: w,
            });
        }
        if w > 0.0 {
            let scaled = params.loss_scale * w;
            if !scaled.is_finite() {
                return Err(ArborError::InvalidData {
                    context: CTX,
                    reason: format!("scaled weight overflow at index {i}"),
                });
            }
            let r_canon = if r == 0.0 { 0.0 } else { r };
            pairs[kept] = (r_canon, scaled);
            kept += 1;
            sum_w += w;
        }
    }

    if !sum_w.is_finite() {
        return Err(ArborError::InvalidData {
            context: CTX,
            reason: format!("total weight overflow: {sum_w}"),
        });
    }
    if kept == 0 || sum_w == 0.0 {
        let out = finalize_renewed_leaf_weight(0.0, &params);
        if !out.is_finite() {
            return Err(ArborError::InvalidData {
                context: CTX,
                reason: format!("computed renewed leaf weight is non-finite: {out}"),
            });
        }
        return Ok(out);
    }

    if params.reg_alpha > 0.0 {
        if kept >= pairs.len() {
            return Err(ArborError::ShapeMismatch {
                context: CTX,
                expected: kept + 1,
                actual: pairs.len(),
            });
        }
        pairs[kept] = (0.0, 2.0 * params.reg_alpha);
        kept += 1;
    }

    let threshold = params.loss_scale * params.alpha * sum_w + params.reg_alpha;
    if !threshold.is_finite() {
        return Err(ArborError::InvalidData {
            context: CTX,
            reason: format!("quantile subgradient threshold overflow: {threshold}"),
        });
    }

    // Strict in-place sort (0 heap allocations) with deterministic tie-breaking on equal x.
    pairs[..kept].sort_unstable_by(|a, b| a.0.total_cmp(&b.0).then_with(|| a.1.total_cmp(&b.1)));

    // Coalesce identical breakpoint coordinates in-place.
    let mut k_len = 0usize;
    for i in 0..kept {
        let (x, jump) = pairs[i];
        if k_len > 0 && pairs[k_len - 1].0 == x {
            pairs[k_len - 1].1 += jump;
        } else {
            pairs[k_len] = (x, jump);
            k_len += 1;
        }
    }

    let w_star = if params.reg_lambda == 0.0 {
        let tie_tol = 1e-12 * threshold;
        let mut s_prev = 0.0_f64;
        let mut sol = pairs[k_len - 1].0;
        for k in 0..k_len {
            let (x_k, jump_k) = pairs[k];
            let s_after = s_prev + jump_k;
            if (s_after - threshold).abs() <= tie_tol && k + 1 < k_len {
                let x_next = pairs[k + 1].0;
                if params.reg_alpha > 0.0 && x_k <= 0.0 && 0.0 <= x_next {
                    sol = 0.0;
                } else {
                    sol = (1.0 - params.alpha) * x_k + params.alpha * x_next;
                }
                break;
            }
            if s_after >= threshold {
                sol = x_k;
                break;
            }
            s_prev = s_after;
        }
        sol
    } else {
        let x0 = pairs[0].0;
        if -threshold + params.reg_lambda * x0 > 0.0 {
            threshold / params.reg_lambda
        } else {
            let mut s_prev = 0.0_f64;
            let mut found = None;
            for k in 0..k_len {
                let (x_k, jump_k) = pairs[k];
                let s_after = s_prev + jump_k;
                let g_minus = (s_prev - threshold) + params.reg_lambda * x_k;
                let g_plus = (s_after - threshold) + params.reg_lambda * x_k;
                if g_minus <= 0.0 && g_plus >= 0.0 {
                    found = Some(x_k);
                    break;
                }
                if k + 1 < k_len {
                    let x_next = pairs[k + 1].0;
                    let g_next_minus = (s_after - threshold) + params.reg_lambda * x_next;
                    if g_plus < 0.0 && g_next_minus > 0.0 {
                        let root = ((threshold - s_after) / params.reg_lambda).clamp(x_k, x_next);
                        found = Some(root);
                        break;
                    }
                }
                s_prev = s_after;
            }
            found.unwrap_or_else(|| (threshold - s_prev) / params.reg_lambda)
        }
    };

    let out = finalize_renewed_leaf_weight(w_star, &params);
    if !out.is_finite() {
        return Err(ArborError::InvalidData {
            context: CTX,
            reason: format!("computed renewed leaf weight is non-finite: {out}"),
        });
    }
    Ok(out)
}

/// Computes the exact scale-invariant weighted median initial score for `L1` regression
/// (`1T == NT` `0`-ULP deterministic).
pub fn l1_init_score(
    targets: &[f32],
    weights: Option<&[f32]>,
    determinism: &DeterminismConfig,
    pool: &ThreadPool,
) -> Result<f64> {
    quantile_init_score_impl(
        targets,
        weights,
        2.0,
        0.5,
        determinism,
        pool,
        "l1_init_score",
    )
}

/// Computes the exact scale-invariant weighted `alpha`-quantile initial score for `Quantile`
/// regression (`1T == NT` `0`-ULP deterministic).
pub fn quantile_init_score(
    targets: &[f32],
    weights: Option<&[f32]>,
    alpha: f64,
    determinism: &DeterminismConfig,
    pool: &ThreadPool,
) -> Result<f64> {
    quantile_init_score_impl(
        targets,
        weights,
        1.0,
        alpha,
        determinism,
        pool,
        "quantile_init_score",
    )
}

fn quantile_init_score_impl(
    targets: &[f32],
    weights: Option<&[f32]>,
    loss_scale: f64,
    alpha: f64,
    determinism: &DeterminismConfig,
    _pool: &ThreadPool,
    context: &'static str,
) -> Result<f64> {
    determinism.validate()?;
    validate_quantile_alpha(alpha)?;
    let n = validate_non_empty_targets(context, targets)?;
    validate_optional_weights_len(weights, n)?;

    let mut pairs = Vec::with_capacity(n);
    let mut sum_w = 0.0_f64;
    match weights {
        Some(ws) => {
            for i in 0..n {
                let y = targets[i];
                if !y.is_finite() {
                    return Err(ArborError::InvalidFloat {
                        context: "targets",
                        index: i,
                        value: f64::from(y),
                    });
                }
                let w = ws[i];
                if !w.is_finite() || w < 0.0 {
                    return Err(ArborError::InvalidFloat {
                        context: "weights",
                        index: i,
                        value: f64::from(w),
                    });
                }
                if w > 0.0 {
                    let w64 = f64::from(w);
                    sum_w += w64;
                    pairs.push((f64::from(y), w64));
                }
            }
        }
        None => {
            for (i, &y) in targets.iter().enumerate() {
                if !y.is_finite() {
                    return Err(ArborError::InvalidFloat {
                        context: "targets",
                        index: i,
                        value: f64::from(y),
                    });
                }
                pairs.push((f64::from(y), 1.0));
            }
            sum_w = n as f64;
        }
    }

    if !sum_w.is_finite() || sum_w <= 0.0 {
        return Err(ArborError::InvalidData {
            context: "weights",
            reason: format!("total sample weight must be finite and > 0.0, got {sum_w}"),
        });
    }

    let active_count = pairs.len();
    solve_regularized_weighted_quantile_in_place(
        &mut pairs,
        active_count,
        QuantileRenewalParams::unregularized(loss_scale, alpha),
    )
}

/// Deterministic fixed-block wave reduction computing `(sum_wy, sum_w, min_y, max_y)` over
/// positive-weight rows with zero heap allocations (`1T == NT` bit-identical).
fn wave_reduce_huber_stats(
    targets: &[f32],
    weights: Option<&[f32]>,
    block_size: usize,
    pool: &ThreadPool,
) -> Result<(f64, f64, f64, f64)> {
    let n = targets.len();
    let num_blocks = n.div_ceil(block_size);
    let wave_width = pool.num_threads().min(MAX_PARALLEL_SLOTS);

    let eval_block =
        |start: usize, end: usize| -> core::result::Result<(f64, f64, f64, f64), usize> {
            let mut b_wy = 0.0_f64;
            let mut b_w = 0.0_f64;
            let mut b_min = f64::INFINITY;
            let mut b_max = f64::NEG_INFINITY;
            match weights {
                Some(ws) => {
                    for i in start..end {
                        let y = targets[i];
                        let w = ws[i];
                        if !y.is_finite() || !w.is_finite() || w < 0.0 {
                            return Err(i);
                        }
                        if w > 0.0 {
                            let y64 = f64::from(y);
                            let w64 = f64::from(w);
                            b_wy += w64 * y64;
                            b_w += w64;
                            if y64 < b_min {
                                b_min = y64;
                            }
                            if y64 > b_max {
                                b_max = y64;
                            }
                        }
                    }
                }
                None => {
                    for (offset, &y) in targets[start..end].iter().enumerate() {
                        if !y.is_finite() {
                            return Err(start + offset);
                        }
                        let y64 = f64::from(y);
                        b_wy += y64;
                        if y64 < b_min {
                            b_min = y64;
                        }
                        if y64 > b_max {
                            b_max = y64;
                        }
                    }
                    b_w = (end - start) as f64;
                }
            }
            Ok((b_wy, b_w, b_min, b_max))
        };

    let build_err = |bad_idx: usize| {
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
    };

    if n < PARALLEL_MIN_ROWS || wave_width <= 1 || num_blocks <= 1 {
        let mut acc_wy = 0.0_f64;
        let mut acc_w = 0.0_f64;
        let mut acc_min = f64::INFINITY;
        let mut acc_max = f64::NEG_INFINITY;
        for b in 0..num_blocks {
            let start = b * block_size;
            let end = (start + block_size).min(n);
            match eval_block(start, end) {
                Ok((wy, w, lo, hi)) => {
                    acc_wy += wy;
                    acc_w += w;
                    if lo < acc_min {
                        acc_min = lo;
                    }
                    if hi > acc_max {
                        acc_max = hi;
                    }
                }
                Err(bad_idx) => return Err(build_err(bad_idx)),
            }
        }
        return Ok((acc_wy, acc_w, acc_min, acc_max));
    }

    type HuberStatsSlot = CacheLineAligned<Mutex<(f64, f64, f64, f64)>>;
    let slots: [HuberStatsSlot; MAX_PARALLEL_SLOTS] =
        [const { CacheLineAligned::new(Mutex::new((0.0, 0.0, f64::INFINITY, f64::NEG_INFINITY))) };
            MAX_PARALLEL_SLOTS];

    let mut acc_wy = 0.0_f64;
    let mut acc_w = 0.0_f64;
    let mut acc_min = f64::INFINITY;
    let mut acc_max = f64::NEG_INFINITY;

    let mut wave_start = 0usize;
    while wave_start < num_blocks {
        let wave_len = (num_blocks - wave_start).min(wave_width);
        let first_err = AtomicUsize::new(usize::MAX);

        pool.broadcast(|tid, _| {
            if tid < wave_len {
                let b = wave_start + tid;
                let start = b * block_size;
                let end = (start + block_size).min(n);
                match eval_block(start, end) {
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
            let (wy, w, lo, hi) = *slot.lock().unwrap_or_else(|e| e.into_inner());
            acc_wy += wy;
            acc_w += w;
            if lo < acc_min {
                acc_min = lo;
            }
            if hi > acc_max {
                acc_max = hi;
            }
        }

        wave_start += wave_len;
    }

    Ok((acc_wy, acc_w, acc_min, acc_max))
}

/// Computes the outlier-robust Huber M-estimator initial score solving
/// `sum_i w_i * clamp(mu - y_i, -delta, +delta) = 0` via safeguarded Newton-bisection over
/// fixed-block deterministic `wave_reduce_3` reductions (zero heap allocations, `1T == NT`
/// `0`-ULP bit-identical).
pub fn huber_init_score(
    targets: &[f32],
    weights: Option<&[f32]>,
    delta: f64,
    determinism: &DeterminismConfig,
    pool: &ThreadPool,
) -> Result<f64> {
    const CTX: &str = "huber_init_score";
    determinism.validate()?;
    validate_huber_delta(delta)?;
    let n = validate_non_empty_targets(CTX, targets)?;
    validate_optional_weights_len(weights, n)?;

    let block_size = determinism.deterministic_row_block_size;
    let (sum_wy, sum_w, min_y, max_y) =
        wave_reduce_huber_stats(targets, weights, block_size, pool)?;

    if !sum_w.is_finite() || sum_w <= 0.0 {
        return Err(ArborError::InvalidData {
            context: "weights",
            reason: format!("total sample weight must be finite and > 0.0, got {sum_w}"),
        });
    }
    if min_y == max_y {
        return Ok(min_y);
    }

    let mut a = min_y;
    let mut b = max_y;
    let mean_guess = sum_wy / sum_w;
    let mut mu = if mean_guess.is_finite() {
        mean_guess.clamp(a, b)
    } else {
        a + 0.5 * (b - a)
    };

    let grad_tol = 1e-12 * delta * sum_w;
    for _ in 0..HUBER_INIT_MAX_ITERS {
        let (f_val, fp_val, _) = wave_reduce_3(
            n,
            block_size,
            pool,
            |start, end| {
                let mut b_f = 0.0_f64;
                let mut b_fp = 0.0_f64;
                match weights {
                    Some(ws) => {
                        for i in start..end {
                            let w = ws[i];
                            if w > 0.0 {
                                let w64 = f64::from(w);
                                let d = mu - f64::from(targets[i]);
                                b_f += w64 * d.clamp(-delta, delta);
                                if d.abs() <= delta {
                                    b_fp += w64;
                                }
                            }
                        }
                    }
                    None => {
                        for &y in &targets[start..end] {
                            let d = mu - f64::from(y);
                            b_f += d.clamp(-delta, delta);
                            if d.abs() <= delta {
                                b_fp += 1.0;
                            }
                        }
                    }
                }
                Ok((b_f, b_fp, 0.0))
            },
            |idx| ArborError::InvalidData {
                context: CTX,
                reason: format!("unexpected validation error at index {idx}"),
            },
        )?;

        if f_val.abs() <= grad_tol {
            return Ok(mu);
        }
        if f_val > 0.0 {
            b = mu;
        } else {
            a = mu;
        }

        let bracket_tol = 1e-14 * (1.0_f64.max(a.abs() + b.abs()));
        if b - a <= bracket_tol {
            return Ok(a + 0.5 * (b - a));
        }

        let next_mu = if fp_val > 0.0 {
            let cand = mu - f_val / fp_val;
            if cand > a && cand < b {
                cand
            } else {
                a + 0.5 * (b - a)
            }
        } else {
            a + 0.5 * (b - a)
        };
        mu = next_mu;
    }

    if !mu.is_finite() {
        return Err(ArborError::InvalidData {
            context: CTX,
            reason: format!("computed Huber initial score is non-finite: {mu}"),
        });
    }
    Ok(mu)
}

fn log_link_init_score(
    targets: &[f32],
    weights: Option<&[f32]>,
    determinism: &DeterminismConfig,
    pool: &ThreadPool,
    target_ctx: &'static str,
    fn_ctx: &'static str,
) -> Result<f64> {
    determinism.validate()?;
    let n = validate_non_empty_targets(fn_ctx, targets)?;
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
                        if !y.is_finite() || y < 0.0 || !w.is_finite() || w < 0.0 {
                            return Err(i);
                        }
                        let w64 = f64::from(w);
                        if w64 > 0.0 {
                            b_wy += w64 * f64::from(y);
                            b_w += w64;
                        }
                    }
                }
                None => {
                    for (offset, &y) in targets[start..end].iter().enumerate() {
                        if !y.is_finite() || y < 0.0 {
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
            } else if y < 0.0 {
                ArborError::InvalidData {
                    context: target_ctx,
                    reason: format!("target at index {bad_idx} must be >= 0.0, got {y}"),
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
    if !sum_wy.is_finite() || sum_wy <= 0.0 {
        return Err(ArborError::InvalidData {
            context: target_ctx,
            reason: format!(
                "weighted target sum must be finite and > 0.0 for log-link init_score, got {sum_wy}"
            ),
        });
    }
    let mean_y = sum_wy / sum_w;
    let init = mean_y.ln();
    if !init.is_finite() {
        return Err(ArborError::InvalidData {
            context: fn_ctx,
            reason: format!("computed initial score is non-finite: {init}"),
        });
    }
    Ok(init)
}

/// Computes the closed-form log-link initial score `ln(sum(w_i * y_i) / sum(w_i))` for `Poisson`
/// regression using fixed-block deterministic reduction (`1T == NT` `0`-ULP bit-identical).
pub fn poisson_init_score(
    targets: &[f32],
    weights: Option<&[f32]>,
    determinism: &DeterminismConfig,
    pool: &ThreadPool,
) -> Result<f64> {
    log_link_init_score(
        targets,
        weights,
        determinism,
        pool,
        "Poisson::targets",
        "poisson_init_score",
    )
}

/// Computes the closed-form log-link initial score `ln(sum(w_i * y_i) / sum(w_i))` for `Tweedie`
/// regression (`1 < variance_power < 2`) using fixed-block deterministic reduction (`1T == NT`).
pub fn tweedie_init_score(
    targets: &[f32],
    weights: Option<&[f32]>,
    variance_power: f64,
    determinism: &DeterminismConfig,
    pool: &ThreadPool,
) -> Result<f64> {
    validate_tweedie_power(variance_power)?;
    log_link_init_score(
        targets,
        weights,
        determinism,
        pool,
        "Tweedie::targets",
        "tweedie_init_score",
    )
}

/// Computes deterministic zero-sum log-prior initial scores `Vec<f64>` (length `num_classes >= 3`)
/// for `MulticlassSoftmax` using fixed-block wave reduction (`1T == NT` `0`-ULP bit-identical).
pub fn multiclass_softmax_init_scores(
    targets: &[f32],
    weights: Option<&[f32]>,
    num_classes: u32,
    determinism: &DeterminismConfig,
    pool: &ThreadPool,
) -> Result<Vec<f64>> {
    const CTX: &str = "multiclass_softmax_init_scores";
    determinism.validate()?;
    validate_num_classes(num_classes)?;
    let n = validate_non_empty_targets(CTX, targets)?;
    validate_optional_weights_len(weights, n)?;

    let k_total = num_classes as usize;
    let k_f64 = f64::from(num_classes);
    let block_size = determinism.deterministic_row_block_size;
    let num_blocks = n.div_ceil(block_size);
    let wave_width = pool.num_threads().min(MAX_PARALLEL_SLOTS);

    let eval_block =
        |start: usize, end: usize, dst: &mut [f64]| -> core::result::Result<f64, usize> {
            dst.fill(0.0);
            let mut b_w = 0.0_f64;
            match weights {
                Some(ws) => {
                    for i in start..end {
                        let y = targets[i];
                        let w = ws[i];
                        if !y.is_finite() || !w.is_finite() || w < 0.0 {
                            return Err(i);
                        }
                        let y64 = f64::from(y);
                        if y64 < 0.0 || y64 >= k_f64 || y64.fract() != 0.0 {
                            return Err(i);
                        }
                        let w64 = f64::from(w);
                        if w64 > 0.0 {
                            dst[y64 as usize] += w64;
                            b_w += w64;
                        }
                    }
                }
                None => {
                    for (offset, &y) in targets[start..end].iter().enumerate() {
                        if !y.is_finite() {
                            return Err(start + offset);
                        }
                        let y64 = f64::from(y);
                        if y64 < 0.0 || y64 >= k_f64 || y64.fract() != 0.0 {
                            return Err(start + offset);
                        }
                        dst[y64 as usize] += 1.0;
                    }
                    b_w = (end - start) as f64;
                }
            }
            Ok(b_w)
        };

    let build_err = |bad_idx: usize| {
        let y = targets[bad_idx];
        if !y.is_finite() {
            return ArborError::InvalidFloat {
                context: "targets",
                index: bad_idx,
                value: f64::from(y),
            };
        }
        let y64 = f64::from(y);
        if y64 < 0.0 || y64 >= k_f64 || y64.fract() != 0.0 {
            return ArborError::InvalidData {
                context: "MulticlassSoftmax::targets",
                reason: format!(
                    "target at index {bad_idx} must be an integer in 0..{num_classes}, got {y}"
                ),
            };
        }
        let w = weights.map_or(1.0, |ws| ws[bad_idx]);
        ArborError::InvalidFloat {
            context: "weights",
            index: bad_idx,
            value: f64::from(w),
        }
    };

    let mut class_weights = vec![0.0_f64; k_total];
    let mut sum_w = 0.0_f64;

    if n < PARALLEL_MIN_ROWS || wave_width <= 1 || num_blocks <= 1 {
        let mut block_counts = vec![0.0_f64; k_total];
        for b in 0..num_blocks {
            let start = b * block_size;
            let end = (start + block_size).min(n);
            match eval_block(start, end, &mut block_counts) {
                Ok(b_w) => {
                    for (acc, &bc) in class_weights.iter_mut().zip(&block_counts) {
                        *acc += bc;
                    }
                    sum_w += b_w;
                }
                Err(bad_idx) => return Err(build_err(bad_idx)),
            }
        }
    } else {
        type MulticlassInitSlot = CacheLineAligned<Mutex<(Vec<f64>, f64)>>;
        let worker_slots: Vec<MulticlassInitSlot> = (0..wave_width)
            .map(|_| CacheLineAligned::new(Mutex::new((vec![0.0_f64; k_total], 0.0_f64))))
            .collect();

        let mut wave_start = 0usize;
        while wave_start < num_blocks {
            let wave_len = (num_blocks - wave_start).min(wave_width);
            let first_err = AtomicUsize::new(usize::MAX);

            pool.broadcast(|tid, _| {
                if tid < wave_len {
                    let b = wave_start + tid;
                    let start = b * block_size;
                    let end = (start + block_size).min(n);
                    let mut guard = worker_slots[tid].lock().unwrap_or_else(|e| e.into_inner());
                    match eval_block(start, end, &mut guard.0) {
                        Ok(b_w) => guard.1 = b_w,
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

            for slot in worker_slots.iter().take(wave_len) {
                let guard = slot.lock().unwrap_or_else(|e| e.into_inner());
                for (acc, &bc) in class_weights.iter_mut().zip(&guard.0) {
                    *acc += bc;
                }
                sum_w += guard.1;
            }

            wave_start += wave_len;
        }
    }

    if !sum_w.is_finite() || sum_w <= 0.0 {
        return Err(ArborError::InvalidData {
            context: "weights",
            reason: format!("total sample weight must be finite and > 0.0, got {sum_w}"),
        });
    }

    let mut log_priors = vec![0.0_f64; k_total];
    let mut sum_log = 0.0_f64;
    for (dst, &cw) in log_priors.iter_mut().zip(&class_weights) {
        let pi = (cw / sum_w).max(MULTICLASS_INIT_PROB_EPS);
        let l = pi.ln();
        *dst = l;
        sum_log += l;
    }
    let mean_log = sum_log / (k_total as f64);
    for l in &mut log_priors {
        *l -= mean_log;
        if !l.is_finite() {
            return Err(ArborError::InvalidData {
                context: CTX,
                reason: format!("computed multiclass initial score is non-finite: {l}"),
            });
        }
    }
    Ok(log_priors)
}

fn diagnose_multiclass_error(
    context: &'static str,
    scores: &[f64],
    targets: &[f32],
    weights: Option<&[f32]>,
    num_classes: u32,
    row: usize,
) -> ArborError {
    let k_total = num_classes as usize;
    let k_f64 = f64::from(num_classes);
    let y = targets[row];
    if !y.is_finite() {
        return ArborError::InvalidFloat {
            context: "targets",
            index: row,
            value: f64::from(y),
        };
    }
    let y64 = f64::from(y);
    if y64 < 0.0 || y64 >= k_f64 || y64.fract() != 0.0 {
        return ArborError::InvalidData {
            context: "MulticlassSoftmax::targets",
            reason: format!(
                "target at index {row} must be an integer in 0..{num_classes}, got {y}"
            ),
        };
    }
    let row_base = row * k_total;
    for k in 0..k_total {
        let f = scores[row_base + k];
        if !f.is_finite() {
            return ArborError::InvalidFloat {
                context: "scores",
                index: row_base + k,
                value: f,
            };
        }
    }
    if let Some(ws) = weights {
        let w = ws[row];
        if !w.is_finite() || w < 0.0 {
            return ArborError::InvalidFloat {
                context: "weights",
                index: row,
                value: f64::from(w),
            };
        }
    }
    ArborError::InvalidFloat {
        context,
        index: row_base,
        value: scores[row_base],
    }
}

/// Cache-line-aligned per-worker mutable class-chunk tuple for zero-allocation multiclass gradients.
type MulticlassChunkSlot<'a> = CacheLineAligned<
    Mutex<
        Option<(
            usize,
            usize,
            [Option<&'a mut [GradHess]>; MAX_STACK_CLASSES],
        )>,
    >,
>;

/// Computes cancellation-free `MulticlassSoftmax` gradients and Böhning `2 * p_k * q_k` Hessians
/// across all `K = num_classes` outputs in class-major layout `out_gh[k * n_rows + row]` from
/// row-major `scores[row * K + k]` with **zero heap allocations** and `1T == NT` `0`-ULP parity.
pub fn compute_multiclass_softmax_gradients(
    scores: &[f64],
    targets: &[f32],
    weights: Option<&[f32]>,
    num_classes: u32,
    out_gh: &mut [GradHess],
    pool: &ThreadPool,
) -> Result<()> {
    const CTX: &str = "compute_multiclass_softmax_gradients";
    validate_num_classes(num_classes)?;
    let n = validate_non_empty_targets(CTX, targets)?;
    let k_total = num_classes as usize;
    let k_f64 = f64::from(num_classes);
    let expected_total = n
        .checked_mul(k_total)
        .ok_or_else(|| ArborError::InvalidData {
            context: CTX,
            reason: format!("n_rows ({n}) * num_classes ({k_total}) overflows usize"),
        })?;
    if scores.len() != expected_total {
        return Err(ArborError::ShapeMismatch {
            context: CTX,
            expected: expected_total,
            actual: scores.len(),
        });
    }
    if out_gh.len() != expected_total {
        return Err(ArborError::ShapeMismatch {
            context: CTX,
            expected: expected_total,
            actual: out_gh.len(),
        });
    }
    validate_optional_weights_len(weights, n)?;

    let parts = if n < PARALLEL_MIN_ROWS || pool.num_threads() <= 1 {
        1
    } else {
        pool.num_threads()
            .min(n / PARALLEL_MIN_ROWS)
            .clamp(1, MAX_MC_SLOTS)
    };

    if parts <= 1 {
        let mut sum_w = 0.0_f64;
        for row in 0..n {
            let y = targets[row];
            if !y.is_finite() {
                return Err(diagnose_multiclass_error(
                    CTX,
                    scores,
                    targets,
                    weights,
                    num_classes,
                    row,
                ));
            }
            let y64 = f64::from(y);
            if y64 < 0.0 || y64 >= k_f64 || y64.fract() != 0.0 {
                return Err(diagnose_multiclass_error(
                    CTX,
                    scores,
                    targets,
                    weights,
                    num_classes,
                    row,
                ));
            }
            let true_class = y64 as usize;
            let row_scores = &scores[row * k_total..(row + 1) * k_total];
            if row_scores.iter().any(|&s| !s.is_finite()) {
                return Err(diagnose_multiclass_error(
                    CTX,
                    scores,
                    targets,
                    weights,
                    num_classes,
                    row,
                ));
            }
            let w64 = match weights {
                Some(ws) => {
                    let w = ws[row];
                    if !w.is_finite() || w < 0.0 {
                        return Err(diagnose_multiclass_error(
                            CTX,
                            scores,
                            targets,
                            weights,
                            num_classes,
                            row,
                        ));
                    }
                    if w == 0.0 {
                        for k in 0..k_total {
                            out_gh[k * n + row] = GradHess::new(0.0, 0.0);
                        }
                        continue;
                    }
                    f64::from(w)
                }
                None => 1.0,
            };
            sum_w += w64;

            let (max_score, argmax_k, sum_non_argmax, z) = multiclass_softmax_row_stats(row_scores);
            for (k, &s_k) in row_scores.iter().enumerate() {
                let (raw_g, raw_h) = multiclass_class_grad_hess_from_stats(
                    s_k,
                    k,
                    true_class,
                    max_score,
                    argmax_k,
                    sum_non_argmax,
                    z,
                );
                let g = (raw_g * w64) as f32;
                let h = (raw_h * w64) as f32;
                if !g.is_finite() || !h.is_finite() {
                    return Err(diagnose_multiclass_error(
                        CTX,
                        scores,
                        targets,
                        weights,
                        num_classes,
                        row,
                    ));
                }
                out_gh[k * n + row] = GradHess::new(g, h);
            }
        }
        if weights.is_some() && (!sum_w.is_finite() || sum_w <= 0.0) {
            return Err(ArborError::InvalidData {
                context: "weights",
                reason: format!("total sample weight must be finite and > 0.0, got {sum_w}"),
            });
        }
        return Ok(());
    }

    let base = n / parts;
    let rem = n % parts;

    let mut remaining_out = out_gh;
    let mut k_base = 0usize;
    while k_base < k_total {
        let batch_k = (k_total - k_base).min(MAX_STACK_CLASSES);
        let (batch_out, next_out) = remaining_out.split_at_mut(batch_k * n);
        remaining_out = next_out;

        let slots: [MulticlassChunkSlot<'_>; MAX_MC_SLOTS] =
            [const { CacheLineAligned::new(Mutex::new(None)) }; MAX_MC_SLOTS];
        let weight_sums: [CacheLineAligned<Mutex<f64>>; MAX_MC_SLOTS] =
            [const { CacheLineAligned::new(Mutex::new(0.0)) }; MAX_MC_SLOTS];

        let mut row_start = 0usize;
        for (tid, slot) in slots.iter().take(parts).enumerate() {
            let len = base + usize::from(tid < rem);
            *slot.lock().unwrap_or_else(|e| e.into_inner()) =
                Some((row_start, len, [const { None }; MAX_STACK_CLASSES]));
            row_start += len;
        }

        for (offset_k, class_slice) in batch_out.chunks_exact_mut(n).enumerate() {
            let mut rest = class_slice;
            for (tid, slot) in slots.iter().take(parts).enumerate() {
                let len = base + usize::from(tid < rem);
                let (head, tail) = rest.split_at_mut(len);
                if let Some((_, _, ref mut slices)) =
                    *slot.lock().unwrap_or_else(|e| e.into_inner())
                {
                    slices[offset_k] = Some(head);
                }
                rest = tail;
            }
        }

        let first_err = AtomicUsize::new(usize::MAX);
        pool.broadcast(|tid, _| {
            if tid < parts
                && let Some((start_row, len, mut slices)) =
                    slots[tid].lock().unwrap_or_else(|e| e.into_inner()).take()
            {
                let mut local_w = 0.0_f64;
                for local_r in 0..len {
                    let row = start_row + local_r;
                    let y = targets[row];
                    if !y.is_finite() {
                        first_err.fetch_min(row, Ordering::Relaxed);
                        return;
                    }
                    let y64 = f64::from(y);
                    if y64 < 0.0 || y64 >= k_f64 || y64.fract() != 0.0 {
                        first_err.fetch_min(row, Ordering::Relaxed);
                        return;
                    }
                    let true_class = y64 as usize;
                    let row_scores = &scores[row * k_total..(row + 1) * k_total];
                    if row_scores.iter().any(|&s| !s.is_finite()) {
                        first_err.fetch_min(row, Ordering::Relaxed);
                        return;
                    }
                    let w64 = match weights {
                        Some(ws) => {
                            let w = ws[row];
                            if !w.is_finite() || w < 0.0 {
                                first_err.fetch_min(row, Ordering::Relaxed);
                                return;
                            }
                            if w == 0.0 {
                                for s_opt in slices.iter_mut().take(batch_k) {
                                    if let Some(dst) = s_opt.as_deref_mut() {
                                        dst[local_r] = GradHess::new(0.0, 0.0);
                                    }
                                }
                                continue;
                            }
                            f64::from(w)
                        }
                        None => 1.0,
                    };
                    local_w += w64;

                    let (max_score, argmax_k, sum_non_argmax, z) =
                        multiclass_softmax_row_stats(row_scores);
                    for (offset_k, s_opt) in slices.iter_mut().take(batch_k).enumerate() {
                        let k = k_base + offset_k;
                        let (raw_g, raw_h) = multiclass_class_grad_hess_from_stats(
                            row_scores[k],
                            k,
                            true_class,
                            max_score,
                            argmax_k,
                            sum_non_argmax,
                            z,
                        );
                        let g = (raw_g * w64) as f32;
                        let h = (raw_h * w64) as f32;
                        if !g.is_finite() || !h.is_finite() {
                            first_err.fetch_min(row, Ordering::Relaxed);
                            return;
                        }
                        if let Some(dst) = s_opt.as_deref_mut() {
                            dst[local_r] = GradHess::new(g, h);
                        }
                    }
                }
                *weight_sums[tid].lock().unwrap_or_else(|e| e.into_inner()) = local_w;
            }
        });

        let err_row = first_err.load(Ordering::Relaxed);
        if err_row != usize::MAX {
            return Err(diagnose_multiclass_error(
                CTX,
                scores,
                targets,
                weights,
                num_classes,
                err_row,
            ));
        }

        if k_base == 0 && weights.is_some() {
            let mut sum_w = 0.0_f64;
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

        k_base += batch_k;
    }

    Ok(())
}

/// Computes `MulticlassSoftmax` `(grad, hess)` for a single output class `output_idx < num_classes`
/// into `out_gh[0..n_rows]` from row-major `scores[row * num_classes + k]` with zero heap allocations.
pub fn compute_multiclass_softmax_gradients_for_class(
    scores: &[f64],
    targets: &[f32],
    weights: Option<&[f32]>,
    num_classes: u32,
    output_idx: usize,
    out_gh: &mut [GradHess],
    pool: &ThreadPool,
) -> Result<()> {
    const CTX: &str = "compute_multiclass_softmax_gradients_for_class";
    validate_num_classes(num_classes)?;
    let k_total = num_classes as usize;
    if output_idx >= k_total {
        return Err(ArborError::InvalidData {
            context: CTX,
            reason: format!("output_idx ({output_idx}) out of range 0..{k_total}"),
        });
    }
    let n = validate_non_empty_targets(CTX, targets)?;
    let expected_scores = n
        .checked_mul(k_total)
        .ok_or_else(|| ArborError::InvalidData {
            context: CTX,
            reason: format!("n_rows ({n}) * num_classes ({k_total}) overflows usize"),
        })?;
    if scores.len() != expected_scores {
        return Err(ArborError::ShapeMismatch {
            context: CTX,
            expected: expected_scores,
            actual: scores.len(),
        });
    }
    if out_gh.len() != n {
        return Err(ArborError::ShapeMismatch {
            context: CTX,
            expected: n,
            actual: out_gh.len(),
        });
    }
    validate_optional_weights_len(weights, n)?;

    let k_f64 = f64::from(num_classes);
    let eval_row = |row: usize| -> Option<(GradHess, f64)> {
        let y = targets[row];
        if !y.is_finite() {
            return None;
        }
        let y64 = f64::from(y);
        if y64 < 0.0 || y64 >= k_f64 || y64.fract() != 0.0 {
            return None;
        }
        let true_class = y64 as usize;
        let row_scores = &scores[row * k_total..(row + 1) * k_total];
        if row_scores.iter().any(|&s| !s.is_finite()) {
            return None;
        }
        let w64 = match weights {
            Some(ws) => {
                let w = ws[row];
                if !w.is_finite() || w < 0.0 {
                    return None;
                }
                if w == 0.0 {
                    return Some((GradHess::new(0.0, 0.0), 0.0));
                }
                f64::from(w)
            }
            None => 1.0,
        };
        let (max_score, argmax_k, sum_non_argmax, z) = multiclass_softmax_row_stats(row_scores);
        let (raw_g, raw_h) = multiclass_class_grad_hess_from_stats(
            row_scores[output_idx],
            output_idx,
            true_class,
            max_score,
            argmax_k,
            sum_non_argmax,
            z,
        );
        let g = (raw_g * w64) as f32;
        let h = (raw_h * w64) as f32;
        if !g.is_finite() || !h.is_finite() {
            return None;
        }
        Some((GradHess::new(g, h), w64))
    };

    let parts = if n < PARALLEL_MIN_ROWS || pool.num_threads() <= 1 {
        1
    } else {
        pool.num_threads()
            .min(n / PARALLEL_MIN_ROWS)
            .clamp(1, MAX_PARALLEL_SLOTS)
    };

    if parts <= 1 {
        let mut sum_w = 0.0_f64;
        for (row, dst) in out_gh.iter_mut().enumerate() {
            let Some((gh, w64)) = eval_row(row) else {
                return Err(diagnose_multiclass_error(
                    CTX,
                    scores,
                    targets,
                    weights,
                    num_classes,
                    row,
                ));
            };
            *dst = gh;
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
            let mut local_w = 0.0_f64;
            for (local_i, dst) in dst_chunk.iter_mut().enumerate() {
                let row = start + local_i;
                match eval_row(row) {
                    Some((gh, w64)) => {
                        *dst = gh;
                        local_w += w64;
                    }
                    None => {
                        first_err.fetch_min(row, Ordering::Relaxed);
                        return;
                    }
                }
            }
            *weight_sums[tid].lock().unwrap_or_else(|e| e.into_inner()) = local_w;
        }
    });

    let err_row = first_err.load(Ordering::Relaxed);
    if err_row != usize::MAX {
        return Err(diagnose_multiclass_error(
            CTX,
            scores,
            targets,
            weights,
            num_classes,
            err_row,
        ));
    }
    if weights.is_some() {
        let mut sum_w = 0.0_f64;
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

/// Per-thread reusable scratch arrays for zero-allocation `LambdaRank` query evaluation.
#[derive(Debug)]
struct LambdaRankThreadScratch {
    order: Vec<u32>,
    discounts: Vec<f64>,
    g_acc: Vec<f64>,
    h_acc: Vec<f64>,
}

impl LambdaRankThreadScratch {
    fn with_max_group_len(max_group_len: usize) -> Self {
        Self {
            order: vec![0u32; max_group_len],
            discounts: vec![0.0_f64; max_group_len],
            g_acc: vec![0.0_f64; max_group_len],
            h_acc: vec![0.0_f64; max_group_len],
        }
    }
}

/// Pre-allocated per-thread scratch workspace enabling **zero heap allocations** inside
/// [`compute_lambdarank_gradients_with_scratch`] and [`eval_lambdarank_ndcg_loss_with_scratch`]
/// for arbitrary query sizes (no `10,000`-row cap).
#[derive(Debug)]
pub struct LambdaRankScratch {
    max_group_len: usize,
    max_groups: usize,
    max_threads: usize,
    slots: Vec<CacheLineAligned<Mutex<LambdaRankThreadScratch>>>,
    query_offsets: Vec<usize>,
}

impl LambdaRankScratch {
    /// Pre-allocates scratch buffers for up to `max_groups` queries of length `<= max_group_len`
    /// across up to `max_threads` worker threads.
    pub fn try_new(max_group_len: usize, max_groups: usize, max_threads: usize) -> Result<Self> {
        if max_threads == 0 {
            return Err(ArborError::InvalidConfig {
                field: "max_threads",
                reason: "must be >= 1, got 0".to_string(),
            });
        }
        let slots = (0..max_threads)
            .map(|_| {
                CacheLineAligned::new(Mutex::new(LambdaRankThreadScratch::with_max_group_len(
                    max_group_len,
                )))
            })
            .collect();
        let query_offsets = Vec::with_capacity(max_groups.saturating_add(1));
        Ok(Self {
            max_group_len,
            max_groups,
            max_threads,
            slots,
            query_offsets,
        })
    }

    /// Pre-allocates scratch sized exactly for `groups` and `max_threads`.
    pub fn try_from_groups(groups: &[u32], max_threads: usize) -> Result<Self> {
        let mut max_group_len = 0usize;
        for (q_idx, &g) in groups.iter().enumerate() {
            if g == 0 {
                return Err(ArborError::InvalidData {
                    context: "LambdaRank::groups",
                    reason: format!("group {q_idx} size must be >= 1, got 0"),
                });
            }
            max_group_len = max_group_len.max(g as usize);
        }
        Self::try_new(max_group_len, groups.len(), max_threads)
    }

    /// Maximum query group size supported without reallocation.
    #[inline]
    pub const fn max_group_len(&self) -> usize {
        self.max_group_len
    }

    /// Maximum query count supported without reallocation.
    #[inline]
    pub const fn max_groups(&self) -> usize {
        self.max_groups
    }

    /// Maximum worker thread count supported without reallocation.
    #[inline]
    pub const fn max_threads(&self) -> usize {
        self.max_threads
    }

    fn populate_offsets(&mut self, groups: &[u32], expected_rows: usize) -> Result<usize> {
        if groups.is_empty() {
            return Err(ArborError::InvalidData {
                context: "LambdaRank::groups",
                reason: "groups must not be empty".to_string(),
            });
        }
        if groups.len() > self.max_groups {
            return Err(ArborError::ShapeMismatch {
                context: "LambdaRankScratch::max_groups",
                expected: self.max_groups,
                actual: groups.len(),
            });
        }
        self.query_offsets.clear();
        self.query_offsets.push(0);
        let mut total = 0usize;
        let mut max_len = 0usize;
        for (q_idx, &g) in groups.iter().enumerate() {
            if g == 0 {
                return Err(ArborError::InvalidData {
                    context: "LambdaRank::groups",
                    reason: format!("group {q_idx} size must be >= 1, got 0"),
                });
            }
            let g_usize = g as usize;
            if g_usize > self.max_group_len {
                return Err(ArborError::ShapeMismatch {
                    context: "LambdaRankScratch::max_group_len",
                    expected: self.max_group_len,
                    actual: g_usize,
                });
            }
            total = total
                .checked_add(g_usize)
                .ok_or_else(|| ArborError::InvalidData {
                    context: "LambdaRank::groups",
                    reason: "sum of group sizes overflows usize".to_string(),
                })?;
            if g_usize > max_len {
                max_len = g_usize;
            }
            self.query_offsets.push(total);
        }
        if total != expected_rows {
            return Err(ArborError::ShapeMismatch {
                context: "LambdaRank::groups",
                expected: expected_rows,
                actual: total,
            });
        }
        Ok(max_len)
    }
}

/// Computes `(idcg@ndcg_cut, min_rel, max_rel)` for a query's validated targets in `O(m + 31)`
/// with zero sorting and zero heap allocations.
#[inline]
fn lambdarank_query_idcg_and_range(query_targets: &[f32], ndcg_cut: usize) -> (f64, u32, u32) {
    let mut counts = [0u32; (LAMBDARANK_MAX_RELEVANCE as usize) + 1];
    let mut min_rel = u32::MAX;
    let mut max_rel = 0u32;
    for &y in query_targets {
        let rel = y as u32;
        counts[rel as usize] += 1;
        if rel < min_rel {
            min_rel = rel;
        }
        if rel > max_rel {
            max_rel = rel;
        }
    }
    if max_rel == 0 {
        return (0.0, min_rel, max_rel);
    }
    let limit = query_targets.len().min(ndcg_cut);
    let mut idcg = 0.0_f64;
    let mut rank = 0usize;
    for rel in (1..=max_rel).rev() {
        let mut c = counts[rel as usize];
        if c == 0 {
            continue;
        }
        let gain = lambdarank_gain_f64(rel);
        while c > 0 && rank < limit {
            idcg += gain * lambdarank_discount_f64(rank);
            rank += 1;
            c -= 1;
        }
        if rank >= limit {
            break;
        }
    }
    (idcg, min_rel, max_rel)
}

/// Evaluates one validated query `[start .. start + m)` into `dst_gh[0..m]` using pre-allocated
/// thread scratch, returning `Ok(query_weight_sum)` or `Err(global_bad_row_idx)`.
#[allow(clippy::too_many_arguments)]
fn compute_lambdarank_single_query(
    start: usize,
    m: usize,
    scores: &[f64],
    targets: &[f32],
    weights: Option<&[f32]>,
    ndcg_cut: usize,
    dst_gh: &mut [GradHess],
    ts: &mut LambdaRankThreadScratch,
) -> core::result::Result<f64, usize> {
    let max_rel_f64 = f64::from(LAMBDARANK_MAX_RELEVANCE);
    let mut q_sum_w = 0.0_f64;
    for j in 0..m {
        let idx = start + j;
        let y = targets[idx];
        let s = scores[idx];
        if !y.is_finite() || !s.is_finite() {
            return Err(idx);
        }
        let y64 = f64::from(y);
        if y64 < 0.0 || y64 > max_rel_f64 || y64.fract() != 0.0 {
            return Err(idx);
        }
        if let Some(ws) = weights {
            let w = ws[idx];
            if !w.is_finite() || w < 0.0 || (j > 0 && w != ws[start]) {
                return Err(idx);
            }
            q_sum_w += f64::from(w);
        } else {
            q_sum_w += 1.0;
        }
    }

    let q_targets = &targets[start..start + m];
    let (idcg, min_rel, max_rel) = lambdarank_query_idcg_and_range(q_targets, ndcg_cut);

    // Degenerate / 1-row / all-equal / all-zero relevance group => exact (0.0, 0.0), zero NaNs!
    if m <= 1 || min_rel == max_rel || idcg <= 0.0 {
        dst_gh.fill(GradHess::new(0.0, 0.0));
        return Ok(q_sum_w);
    }

    let inv_idcg = 1.0 / idcg;
    let q_scores = &scores[start..start + m];
    let order = &mut ts.order[..m];
    let discounts = &mut ts.discounts[..m];
    let g_acc = &mut ts.g_acc[..m];
    let h_acc = &mut ts.h_acc[..m];

    for j in 0..m {
        order[j] = j as u32;
        discounts[j] = lambdarank_discount_f64(j);
        g_acc[j] = 0.0;
        h_acc[j] = 0.0;
    }

    // Strict deterministic total order: (score DESC via total_cmp, local_idx ASC).
    order.sort_unstable_by(|&a, &b| {
        q_scores[b as usize]
            .total_cmp(&q_scores[a as usize])
            .then_with(|| a.cmp(&b))
    });

    // Truncate the outer rank loop at `ndcg_cut` (LightGBM `rank_objective.hpp:209`, XGBoost
    // `topk`): only pairs with at least one document inside the top-K receive lambdas, while both
    // ranks keep the full untruncated discount `1 / log2(r + 2)`.
    let outer_limit = m.min(ndcg_cut);
    for r_a in 0..outer_limit {
        let a = order[r_a] as usize;
        let y_a = q_targets[a] as u32;
        let d_a = discounts[r_a];
        for r_b in (r_a + 1)..m {
            let b = order[r_b] as usize;
            let y_b = q_targets[b] as u32;
            if y_a == y_b {
                continue;
            }
            let (h_idx, l_idx, y_h, y_l) = if y_a > y_b {
                (a, b, y_a, y_b)
            } else {
                (b, a, y_b, y_a)
            };
            let delta_ndcg = (lambdarank_gain_f64(y_h) - lambdarank_gain_f64(y_l))
                * (d_a - discounts[r_b]).abs()
                * inv_idcg;
            let ds = LAMBDARANK_SIGMA * (q_scores[h_idx] - q_scores[l_idx]);
            let (p_hl, q_hl) = sigmoid_pair_f64(ds);
            let lambda = -LAMBDARANK_SIGMA * q_hl * delta_ndcg;
            let curv = 2.0
                * LAMBDARANK_SIGMA
                * LAMBDARANK_SIGMA
                * (p_hl * q_hl).max(GLM_HESS_FLOOR)
                * delta_ndcg;
            g_acc[h_idx] += lambda;
            g_acc[l_idx] -= lambda;
            h_acc[h_idx] += curv;
            h_acc[l_idx] += curv;
        }
    }

    for j in 0..m {
        match weights {
            Some(ws) => {
                let w = ws[start + j];
                if w == 0.0 {
                    dst_gh[j] = GradHess::new(0.0, 0.0);
                } else {
                    let w64 = f64::from(w);
                    let g = (g_acc[j] * w64) as f32;
                    let h = (h_acc[j] * w64) as f32;
                    if !g.is_finite() || !h.is_finite() {
                        return Err(start + j);
                    }
                    dst_gh[j] = GradHess::new(g, h);
                }
            }
            None => {
                let g = g_acc[j] as f32;
                let h = h_acc[j] as f32;
                if !g.is_finite() || !h.is_finite() {
                    return Err(start + j);
                }
                dst_gh[j] = GradHess::new(g, h);
            }
        }
    }

    Ok(q_sum_w)
}

fn diagnose_lambdarank_row_error(
    context: &'static str,
    scores: &[f64],
    targets: &[f32],
    weights: Option<&[f32]>,
    query_offsets: &[usize],
    idx: usize,
) -> ArborError {
    let max_rel_f64 = f64::from(LAMBDARANK_MAX_RELEVANCE);
    let y = targets[idx];
    if !y.is_finite() {
        return ArborError::InvalidFloat {
            context: "targets",
            index: idx,
            value: f64::from(y),
        };
    }
    let y64 = f64::from(y);
    if y64 < 0.0 || y64 > max_rel_f64 || y64.fract() != 0.0 {
        return ArborError::InvalidData {
            context: "LambdaRank::targets",
            reason: format!(
                "relevance target at index {idx} must be an integer in 0..={LAMBDARANK_MAX_RELEVANCE}, got {y}"
            ),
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
        let q_pos = query_offsets.partition_point(|&off| off <= idx);
        if q_pos > 0 {
            let q_idx = q_pos - 1;
            let q_start = query_offsets[q_idx];
            let w0 = ws[q_start];
            if w != w0 {
                return ArborError::InvalidData {
                    context: "LambdaRank::weights",
                    reason: format!(
                        "query {q_idx} has non-uniform sample weights: row {idx} ({w}) != row {q_start} ({w0})"
                    ),
                };
            }
        }
    }
    ArborError::InvalidFloat {
        context,
        index: idx,
        value: f,
    }
}

/// Cache-line-aligned per-worker query range and disjoint output slice for `LambdaRank`.
type LambdaRankChunkSlot<'a> = CacheLineAligned<Mutex<Option<(usize, usize, &'a mut [GradHess])>>>;

/// Computes `LambdaRank` pairwise gradients and tight `2x` majorized diagonal Hessians using
/// pre-allocated [`LambdaRankScratch`] with **zero heap allocations** and `1T == NT` `0`-ULP
/// determinism.
#[allow(clippy::too_many_arguments)]
pub fn compute_lambdarank_gradients_with_scratch(
    scores: &[f64],
    targets: &[f32],
    weights: Option<&[f32]>,
    groups: &[u32],
    ndcg_truncation: u32,
    out_gh: &mut [GradHess],
    scratch: &mut LambdaRankScratch,
    pool: &ThreadPool,
) -> Result<()> {
    const CTX: &str = "compute_lambdarank_gradients_with_scratch";
    validate_ndcg_truncation(ndcg_truncation)?;
    let n = validate_non_empty_targets(CTX, targets)?;
    if scores.len() != n {
        return Err(ArborError::ShapeMismatch {
            context: CTX,
            expected: n,
            actual: scores.len(),
        });
    }
    if out_gh.len() != n {
        return Err(ArborError::ShapeMismatch {
            context: CTX,
            expected: n,
            actual: out_gh.len(),
        });
    }
    validate_optional_weights_len(weights, n)?;
    let _max_group_len = scratch.populate_offsets(groups, n)?;

    let num_queries = groups.len();
    let ndcg_cut = ndcg_truncation as usize;

    let parts = if num_queries < PARALLEL_MIN_QUERIES || pool.num_threads() <= 1 {
        1
    } else {
        pool.num_threads()
            .min(num_queries)
            .min(scratch.max_threads)
            .clamp(1, MAX_PARALLEL_SLOTS)
    };

    if parts > scratch.max_threads {
        return Err(ArborError::ShapeMismatch {
            context: "LambdaRankScratch::max_threads",
            expected: scratch.max_threads,
            actual: parts,
        });
    }

    if parts <= 1 {
        let mut ts = scratch.slots[0].lock().unwrap_or_else(|e| e.into_inner());
        let mut sum_w = 0.0_f64;
        for q in 0..num_queries {
            let start = scratch.query_offsets[q];
            let end = scratch.query_offsets[q + 1];
            let m = end - start;
            match compute_lambdarank_single_query(
                start,
                m,
                scores,
                targets,
                weights,
                ndcg_cut,
                &mut out_gh[start..end],
                &mut ts,
            ) {
                Ok(qw) => sum_w += qw,
                Err(bad_idx) => {
                    return Err(diagnose_lambdarank_row_error(
                        CTX,
                        scores,
                        targets,
                        weights,
                        &scratch.query_offsets,
                        bad_idx,
                    ));
                }
            }
        }
        if weights.is_some() && (!sum_w.is_finite() || sum_w <= 0.0) {
            return Err(ArborError::InvalidData {
                context: "weights",
                reason: format!("total sample weight must be finite and > 0.0, got {sum_w}"),
            });
        }
        return Ok(());
    }

    let chunk_slots: [LambdaRankChunkSlot<'_>; MAX_PARALLEL_SLOTS] =
        [const { CacheLineAligned::new(Mutex::new(None)) }; MAX_PARALLEL_SLOTS];
    let weight_sums: [CacheLineAligned<Mutex<f64>>; MAX_PARALLEL_SLOTS] =
        [const { CacheLineAligned::new(Mutex::new(0.0)) }; MAX_PARALLEL_SLOTS];

    let base_q = num_queries / parts;
    let rem_q = num_queries % parts;
    let mut rest = out_gh;
    let mut q_offset = 0usize;
    for (tid, slot) in chunk_slots.iter().take(parts).enumerate() {
        let q_len = base_q + usize::from(tid < rem_q);
        let q_end = q_offset + q_len;
        let row_start = scratch.query_offsets[q_offset];
        let row_end = scratch.query_offsets[q_end];
        let (head, tail) = rest.split_at_mut(row_end - row_start);
        *slot.lock().unwrap_or_else(|e| e.into_inner()) = Some((q_offset, q_end, head));
        q_offset = q_end;
        rest = tail;
    }

    let query_offsets = &scratch.query_offsets;
    let thread_scratches = &scratch.slots;
    let first_err = AtomicUsize::new(usize::MAX);

    pool.broadcast(|tid, _| {
        if tid < parts
            && let Some((q_start, q_end, dst_chunk)) = chunk_slots[tid]
                .lock()
                .unwrap_or_else(|e| e.into_inner())
                .take()
        {
            let mut ts = thread_scratches[tid]
                .lock()
                .unwrap_or_else(|e| e.into_inner());
            let base_row = query_offsets[q_start];
            let mut local_w = 0.0_f64;
            for q in q_start..q_end {
                let start = query_offsets[q];
                let end = query_offsets[q + 1];
                let local_start = start - base_row;
                let local_end = end - base_row;
                match compute_lambdarank_single_query(
                    start,
                    end - start,
                    scores,
                    targets,
                    weights,
                    ndcg_cut,
                    &mut dst_chunk[local_start..local_end],
                    &mut ts,
                ) {
                    Ok(qw) => local_w += qw,
                    Err(bad_idx) => {
                        first_err.fetch_min(bad_idx, Ordering::Relaxed);
                        return;
                    }
                }
            }
            *weight_sums[tid].lock().unwrap_or_else(|e| e.into_inner()) = local_w;
        }
    });

    let err_idx = first_err.load(Ordering::Relaxed);
    if err_idx != usize::MAX {
        return Err(diagnose_lambdarank_row_error(
            CTX,
            scores,
            targets,
            weights,
            query_offsets,
            err_idx,
        ));
    }

    if weights.is_some() {
        let mut sum_w = 0.0_f64;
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

/// Convenience allocating wrapper around [`compute_lambdarank_gradients_with_scratch`].
pub fn compute_lambdarank_gradients(
    scores: &[f64],
    targets: &[f32],
    weights: Option<&[f32]>,
    groups: &[u32],
    ndcg_truncation: u32,
    out_gh: &mut [GradHess],
    pool: &ThreadPool,
) -> Result<()> {
    validate_ndcg_truncation(ndcg_truncation)?;
    let n = validate_non_empty_targets("compute_lambdarank_gradients", targets)?;
    let max_group_len = validate_lambdarank_targets_and_groups(targets, groups, n)?;
    let mut scratch = LambdaRankScratch::try_new(
        max_group_len,
        groups.len(),
        pool.num_threads().clamp(1, MAX_PARALLEL_SLOTS),
    )?;
    compute_lambdarank_gradients_with_scratch(
        scores,
        targets,
        weights,
        groups,
        ndcg_truncation,
        out_gh,
        &mut scratch,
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
    eval_scalar_loss_wave(
        GradObjective::L2,
        scores,
        targets,
        weights,
        determinism,
        pool,
    )
}

/// Evaluates weighted mean absolute error `sum(w_i * |f_i - y_i|) / sum(w_i)` using
/// fixed-block deterministic reduction (`1T == NT` bit-identical).
pub fn eval_l1_mae(
    scores: &[f64],
    targets: &[f32],
    weights: Option<&[f32]>,
    determinism: &DeterminismConfig,
    pool: &ThreadPool,
) -> Result<f64> {
    eval_scalar_loss_wave(
        GradObjective::L1,
        scores,
        targets,
        weights,
        determinism,
        pool,
    )
}

/// Evaluates weighted Huber loss `sum(w_i * l_delta(f_i - y_i)) / sum(w_i)` using
/// fixed-block deterministic reduction (`1T == NT` bit-identical).
pub fn eval_huber_loss(
    scores: &[f64],
    targets: &[f32],
    weights: Option<&[f32]>,
    delta: f64,
    determinism: &DeterminismConfig,
    pool: &ThreadPool,
) -> Result<f64> {
    validate_huber_delta(delta)?;
    eval_scalar_loss_wave(
        GradObjective::Huber { delta },
        scores,
        targets,
        weights,
        determinism,
        pool,
    )
}

/// Evaluates weighted quantile (pinball) loss `sum(w_i * rho_alpha(y_i - f_i)) / sum(w_i)` using
/// fixed-block deterministic reduction (`1T == NT` bit-identical).
pub fn eval_quantile_loss(
    scores: &[f64],
    targets: &[f32],
    weights: Option<&[f32]>,
    alpha: f64,
    determinism: &DeterminismConfig,
    pool: &ThreadPool,
) -> Result<f64> {
    validate_quantile_alpha(alpha)?;
    eval_scalar_loss_wave(
        GradObjective::Quantile { alpha },
        scores,
        targets,
        weights,
        determinism,
        pool,
    )
}

/// Evaluates weighted clamped log-link Poisson negative log-likelihood
/// `sum(w_i * (exp(f_c) - y_i * f_c)) / sum(w_i)` (`1T == NT` bit-identical).
pub fn eval_poisson_loss(
    scores: &[f64],
    targets: &[f32],
    weights: Option<&[f32]>,
    determinism: &DeterminismConfig,
    pool: &ThreadPool,
) -> Result<f64> {
    eval_scalar_loss_wave(
        GradObjective::Poisson,
        scores,
        targets,
        weights,
        determinism,
        pool,
    )
}

/// Evaluates weighted clamped log-link Tweedie negative log-likelihood (`1 < p < 2`) using
/// fixed-block deterministic reduction (`1T == NT` bit-identical).
pub fn eval_tweedie_loss(
    scores: &[f64],
    targets: &[f32],
    weights: Option<&[f32]>,
    variance_power: f64,
    determinism: &DeterminismConfig,
    pool: &ThreadPool,
) -> Result<f64> {
    validate_tweedie_power(variance_power)?;
    eval_scalar_loss_wave(
        GradObjective::Tweedie { variance_power },
        scores,
        targets,
        weights,
        determinism,
        pool,
    )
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
    eval_scalar_loss_wave(
        GradObjective::BinaryLogLoss,
        raw_scores,
        targets,
        weights,
        determinism,
        pool,
    )
}

/// Evaluates weighted cancellation-free multiclass softmax cross-entropy loss from row-major
/// raw margins `scores[row * num_classes + k]` using fixed-block deterministic reduction
/// (`1T == NT` `0`-ULP bit-identical, zero heap allocations).
pub fn eval_multiclass_softmax_loss(
    raw_scores: &[f64],
    targets: &[f32],
    weights: Option<&[f32]>,
    num_classes: u32,
    determinism: &DeterminismConfig,
    pool: &ThreadPool,
) -> Result<f64> {
    const CTX: &str = "eval_multiclass_softmax_loss";
    determinism.validate()?;
    validate_num_classes(num_classes)?;
    let n = validate_non_empty_targets(CTX, targets)?;
    let k_total = num_classes as usize;
    let k_f64 = f64::from(num_classes);
    let expected_scores = n
        .checked_mul(k_total)
        .ok_or_else(|| ArborError::InvalidData {
            context: CTX,
            reason: format!("n_rows ({n}) * num_classes ({k_total}) overflows usize"),
        })?;
    if raw_scores.len() != expected_scores {
        return Err(ArborError::ShapeMismatch {
            context: CTX,
            expected: expected_scores,
            actual: raw_scores.len(),
        });
    }
    validate_optional_weights_len(weights, n)?;

    let (sum_loss, sum_w, _) = wave_reduce_3(
        n,
        determinism.deterministic_row_block_size,
        pool,
        |start, end| {
            let mut b_loss = 0.0_f64;
            let mut b_w = 0.0_f64;
            for row in start..end {
                let y = targets[row];
                if !y.is_finite() {
                    return Err(row);
                }
                let y64 = f64::from(y);
                if y64 < 0.0 || y64 >= k_f64 || y64.fract() != 0.0 {
                    return Err(row);
                }
                let true_class = y64 as usize;
                let row_scores = &raw_scores[row * k_total..(row + 1) * k_total];
                if row_scores.iter().any(|&s| !s.is_finite()) {
                    return Err(row);
                }
                match weights {
                    Some(ws) => {
                        let w = ws[row];
                        if !w.is_finite() || w < 0.0 {
                            return Err(row);
                        }
                        let w64 = f64::from(w);
                        if w64 > 0.0 {
                            b_loss += w64 * multiclass_softmax_loss_sample(row_scores, true_class);
                            b_w += w64;
                        }
                    }
                    None => {
                        b_loss += multiclass_softmax_loss_sample(row_scores, true_class);
                        b_w += 1.0;
                    }
                }
            }
            Ok((b_loss, b_w, 0.0))
        },
        |bad_row| {
            diagnose_multiclass_error(CTX, raw_scores, targets, weights, num_classes, bad_row)
        },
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
            reason: format!("computed multiclass softmax loss is non-finite: {loss}"),
        });
    }
    Ok(loss)
}

/// Evaluates `1.0 - weighted_mean_NDCG@ndcg_truncation` in `[0.0, 1.0]` using pre-allocated
/// [`LambdaRankScratch`] with **zero heap allocations** and `1T == NT` `0`-ULP bit-identity.
///
/// Queries with `max(y_i) == 0` (no relevant documents) carry canonical `NDCG = 1.0`.
#[allow(clippy::too_many_arguments)]
pub fn eval_lambdarank_ndcg_loss_with_scratch(
    scores: &[f64],
    targets: &[f32],
    weights: Option<&[f32]>,
    groups: &[u32],
    ndcg_truncation: u32,
    determinism: &DeterminismConfig,
    scratch: &mut LambdaRankScratch,
    pool: &ThreadPool,
) -> Result<f64> {
    const CTX: &str = "eval_lambdarank_ndcg_loss_with_scratch";
    determinism.validate()?;
    validate_ndcg_truncation(ndcg_truncation)?;
    let n = validate_non_empty_targets(CTX, targets)?;
    if scores.len() != n {
        return Err(ArborError::ShapeMismatch {
            context: CTX,
            expected: n,
            actual: scores.len(),
        });
    }
    validate_optional_weights_len(weights, n)?;
    let _max_group_len = scratch.populate_offsets(groups, n)?;

    let num_queries = groups.len();
    let ndcg_cut = ndcg_truncation as usize;
    let q_block_size = determinism.deterministic_row_block_size;
    let num_blocks = num_queries.div_ceil(q_block_size);
    let wave_width = pool
        .num_threads()
        .min(scratch.max_threads)
        .min(MAX_PARALLEL_SLOTS);
    let max_rel_f64 = f64::from(LAMBDARANK_MAX_RELEVANCE);

    let eval_q_block = |q_start: usize,
                        q_end: usize,
                        query_offsets: &[usize],
                        ts: &mut LambdaRankThreadScratch|
     -> core::result::Result<(f64, f64), usize> {
        let mut b_w_ndcg = 0.0_f64;
        let mut b_w = 0.0_f64;
        for q in q_start..q_end {
            let start = query_offsets[q];
            let end = query_offsets[q + 1];
            let m = end - start;
            for idx in start..end {
                let y = targets[idx];
                let s = scores[idx];
                if !y.is_finite() || !s.is_finite() {
                    return Err(idx);
                }
                let y64 = f64::from(y);
                if y64 < 0.0 || y64 > max_rel_f64 || y64.fract() != 0.0 {
                    return Err(idx);
                }
                if let Some(ws) = weights {
                    let w = ws[idx];
                    if !w.is_finite() || w < 0.0 || (idx > start && w != ws[start]) {
                        return Err(idx);
                    }
                }
            }
            let w_q = weights.map_or(1.0, |ws| f64::from(ws[start]));
            if w_q == 0.0 {
                continue;
            }
            let q_targets = &targets[start..end];
            let (idcg, _min_rel, max_rel) = lambdarank_query_idcg_and_range(q_targets, ndcg_cut);
            let ndcg = if max_rel == 0 || idcg <= 0.0 {
                1.0
            } else {
                let q_scores = &scores[start..end];
                let order = &mut ts.order[..m];
                for (j, slot) in order.iter_mut().enumerate() {
                    *slot = j as u32;
                }
                order.sort_unstable_by(|&a, &b| {
                    q_scores[b as usize]
                        .total_cmp(&q_scores[a as usize])
                        .then_with(|| a.cmp(&b))
                });
                let limit = m.min(ndcg_cut);
                let mut dcg = 0.0_f64;
                for (r, &local_idx) in order.iter().take(limit).enumerate() {
                    let rel = q_targets[local_idx as usize] as u32;
                    if rel > 0 {
                        dcg += lambdarank_gain_f64(rel) * lambdarank_discount_f64(r);
                    }
                }
                (dcg / idcg).clamp(0.0, 1.0)
            };
            b_w_ndcg += w_q * ndcg;
            b_w += w_q;
        }
        Ok((b_w_ndcg, b_w))
    };

    let (sum_w_ndcg, sum_w_q) =
        if num_queries < PARALLEL_MIN_QUERIES || wave_width <= 1 || num_blocks <= 1 {
            let mut ts = scratch.slots[0].lock().unwrap_or_else(|e| e.into_inner());
            let mut acc_ndcg = 0.0_f64;
            let mut acc_w = 0.0_f64;
            for b in 0..num_blocks {
                let q_start = b * q_block_size;
                let q_end = (q_start + q_block_size).min(num_queries);
                match eval_q_block(q_start, q_end, &scratch.query_offsets, &mut ts) {
                    Ok((wn, w)) => {
                        acc_ndcg += wn;
                        acc_w += w;
                    }
                    Err(bad_idx) => {
                        return Err(diagnose_lambdarank_row_error(
                            CTX,
                            scores,
                            targets,
                            weights,
                            &scratch.query_offsets,
                            bad_idx,
                        ));
                    }
                }
            }
            (acc_ndcg, acc_w)
        } else {
            let wave_slots: [CacheLineAligned<Mutex<(f64, f64)>>; MAX_PARALLEL_SLOTS] =
                [const { CacheLineAligned::new(Mutex::new((0.0, 0.0))) }; MAX_PARALLEL_SLOTS];
            let query_offsets = &scratch.query_offsets;
            let thread_scratches = &scratch.slots;

            let mut acc_ndcg = 0.0_f64;
            let mut acc_w = 0.0_f64;
            let mut wave_start = 0usize;
            while wave_start < num_blocks {
                let wave_len = (num_blocks - wave_start).min(wave_width);
                let first_err = AtomicUsize::new(usize::MAX);

                pool.broadcast(|tid, _| {
                    if tid < wave_len {
                        let b = wave_start + tid;
                        let q_start = b * q_block_size;
                        let q_end = (q_start + q_block_size).min(num_queries);
                        let mut ts = thread_scratches[tid]
                            .lock()
                            .unwrap_or_else(|e| e.into_inner());
                        match eval_q_block(q_start, q_end, query_offsets, &mut ts) {
                            Ok(vals) => {
                                *wave_slots[tid].lock().unwrap_or_else(|e| e.into_inner()) = vals;
                            }
                            Err(bad_idx) => {
                                first_err.fetch_min(bad_idx, Ordering::Relaxed);
                            }
                        }
                    }
                });

                let err_idx = first_err.load(Ordering::Relaxed);
                if err_idx != usize::MAX {
                    return Err(diagnose_lambdarank_row_error(
                        CTX,
                        scores,
                        targets,
                        weights,
                        query_offsets,
                        err_idx,
                    ));
                }

                for slot in wave_slots.iter().take(wave_len) {
                    let (wn, w) = *slot.lock().unwrap_or_else(|e| e.into_inner());
                    acc_ndcg += wn;
                    acc_w += w;
                }
                wave_start += wave_len;
            }
            (acc_ndcg, acc_w)
        };

    if !sum_w_q.is_finite() || sum_w_q <= 0.0 {
        return Err(ArborError::InvalidData {
            context: "weights",
            reason: format!("total query weight must be finite and > 0.0, got {sum_w_q}"),
        });
    }
    let loss = (1.0 - (sum_w_ndcg / sum_w_q)).clamp(0.0, 1.0);
    if !loss.is_finite() {
        return Err(ArborError::InvalidData {
            context: CTX,
            reason: format!("computed LambdaRank loss is non-finite: {loss}"),
        });
    }
    Ok(loss)
}

/// Convenience allocating wrapper around [`eval_lambdarank_ndcg_loss_with_scratch`].
pub fn eval_lambdarank_ndcg_loss(
    scores: &[f64],
    targets: &[f32],
    weights: Option<&[f32]>,
    groups: &[u32],
    ndcg_truncation: u32,
    determinism: &DeterminismConfig,
    pool: &ThreadPool,
) -> Result<f64> {
    determinism.validate()?;
    validate_ndcg_truncation(ndcg_truncation)?;
    let n = validate_non_empty_targets("eval_lambdarank_ndcg_loss", targets)?;
    let max_group_len = validate_lambdarank_targets_and_groups(targets, groups, n)?;
    let mut scratch = LambdaRankScratch::try_new(
        max_group_len,
        groups.len(),
        pool.num_threads().clamp(1, MAX_PARALLEL_SLOTS),
    )?;
    eval_lambdarank_ndcg_loss_with_scratch(
        scores,
        targets,
        weights,
        groups,
        ndcg_truncation,
        determinism,
        &mut scratch,
        pool,
    )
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

    // M5-T02
    #[test]
    fn m5_t02_l1_and_quantile_subgradients_loss_scale_invariance_and_tiny_neg_residual() {
        let pool1 = ThreadPool::new(1).unwrap();
        let pool_n = ThreadPool::new(if cfg!(miri) { 2 } else { 4 }).unwrap();
        let det = DeterminismConfig {
            seed: 502,
            deterministic: true,
            deterministic_row_block_size: 32,
        };

        // 1. Central finite-difference verification away from kinks for L1 and Quantile(0.1, 0.5, 0.9).
        let eps = 1e-6_f64;
        let targets = [-4.25_f32, -1.0, 0.0, 1.5, 3.75, 10.0];
        let scores = [-3.0_f64, -2.5, 0.5, 1.5, 2.0, 12.25]; // index 3 is exact kink f == y
        let weights = [0.0_f32, 0.75, 2.5, 1.25, 0.0, 3.0];

        let mut gh_l1 = vec![GradHess::default(); targets.len()];
        let mut gh_l1_w = vec![GradHess::default(); targets.len()];
        compute_l1_gradients(&scores, &targets, None, &mut gh_l1, &pool1).unwrap();
        compute_l1_gradients(&scores, &targets, Some(&weights), &mut gh_l1_w, &pool1).unwrap();

        for i in 0..targets.len() {
            let y = f64::from(targets[i]);
            let f = scores[i];
            let (g64, h64) = l1_grad_hess_f64(y, f);
            assert_eq!(h64, 1.0);
            if (f - y).abs() > 1e-3 {
                let fd = (l1_loss_sample(y, f + eps) - l1_loss_sample(y, f - eps)) / (2.0 * eps);
                assert!((g64 - fd).abs() < 1e-9, "L1 f64 FD mismatch at i={i}");
                assert!((f64::from(gh_l1[i].grad) - fd).abs() < 1e-6);
            } else {
                assert_eq!(g64, 0.0);
                assert_eq!(gh_l1[i].grad, 0.0);
            }
            if weights[i] == 0.0 {
                assert_eq!(gh_l1_w[i].grad.to_bits(), 0.0_f32.to_bits());
                assert_eq!(gh_l1_w[i].hess.to_bits(), 0.0_f32.to_bits());
            } else {
                assert_eq!(gh_l1_w[i].hess, weights[i]);
                assert!((f64::from(gh_l1_w[i].grad) - g64 * f64::from(weights[i])).abs() < 1e-6);
            }
        }

        for &alpha in &[0.1_f64, 0.5, 0.9] {
            let mut gh_q = vec![GradHess::default(); targets.len()];
            let mut gh_q_w = vec![GradHess::default(); targets.len()];
            compute_quantile_gradients(&scores, &targets, None, alpha, &mut gh_q, &pool1).unwrap();
            compute_quantile_gradients(
                &scores,
                &targets,
                Some(&weights),
                alpha,
                &mut gh_q_w,
                &pool1,
            )
            .unwrap();

            for i in 0..targets.len() {
                let y = f64::from(targets[i]);
                let f = scores[i];
                let (g64, h64) = quantile_grad_hess_f64(y, f, alpha);
                assert_eq!(h64, 1.0);
                if (f - y).abs() > 1e-3 {
                    let fd = (quantile_loss_sample(y, f + eps, alpha)
                        - quantile_loss_sample(y, f - eps, alpha))
                        / (2.0 * eps);
                    assert!(
                        (g64 - fd).abs() < 1e-9,
                        "Quantile({alpha}) f64 FD mismatch at i={i}: g64={g64}, fd={fd}"
                    );
                    assert!((f64::from(gh_q[i].grad) - fd).abs() < 1e-6);
                } else {
                    assert_eq!(g64, 0.0);
                    assert_eq!(gh_q[i].grad, 0.0);
                }
                if weights[i] == 0.0 {
                    assert_eq!(gh_q_w[i].grad.to_bits(), 0.0_f32.to_bits());
                    assert_eq!(gh_q_w[i].hess.to_bits(), 0.0_f32.to_bits());
                } else {
                    assert_eq!(gh_q_w[i].hess, weights[i]);
                }
            }
        }

        // 2. Trap M5-Trap-01: tiny negative f64 residual (-1e-39, which underflows f32 to -0.0f)
        //    MUST produce negative gradient (-1.0 for L1, -alpha for Quantile), NEVER sign-flip!
        let tiny_y = [0.0_f32];
        let tiny_f = [-1e-39_f64];
        let mut tiny_out = [GradHess::default(); 1];
        compute_l1_gradients(&tiny_f, &tiny_y, None, &mut tiny_out, &pool1).unwrap();
        assert_eq!(tiny_out[0].grad, -1.0_f32);
        assert_eq!(tiny_out[0].hess, 1.0_f32);

        for &alpha in &[0.1_f64, 0.5, 0.9] {
            compute_quantile_gradients(&tiny_f, &tiny_y, None, alpha, &mut tiny_out, &pool1)
                .unwrap();
            assert_eq!(tiny_out[0].grad, (-alpha) as f32);
            assert_eq!(tiny_out[0].hess, 1.0_f32);
        }

        // 3. Scale invariance across 1e-12..1e12 for l1_init_score & quantile_init_score.
        let base_y = [1.0_f32, 2.0, 5.0, 12.0, 20.0, 40.0];
        let base_w = [1.0_f32, 3.0, 2.0, 4.0, 1.0, 5.0];
        let ref_l1 = l1_init_score(&base_y, Some(&base_w), &det, &pool1).unwrap();
        let ref_q10 = quantile_init_score(&base_y, Some(&base_w), 0.1, &det, &pool1).unwrap();
        let ref_q90 = quantile_init_score(&base_y, Some(&base_w), 0.9, &det, &pool1).unwrap();
        for &scale in &[1e-12_f32, 1e-6, 0.1, 10.0, 1e6, 1e12] {
            let scaled_w: Vec<f32> = base_w.iter().map(|&w| w * scale).collect();
            let got_l1 = l1_init_score(&base_y, Some(&scaled_w), &det, &pool1).unwrap();
            let got_q10 = quantile_init_score(&base_y, Some(&scaled_w), 0.1, &det, &pool1).unwrap();
            let got_q90 = quantile_init_score(&base_y, Some(&scaled_w), 0.9, &det, &pool1).unwrap();
            assert_eq!(got_l1.to_bits(), ref_l1.to_bits(), "L1 scale={scale}");
            assert_eq!(got_q10.to_bits(), ref_q10.to_bits(), "Q10 scale={scale}");
            assert_eq!(got_q90.to_bits(), ref_q90.to_bits(), "Q90 scale={scale}");
        }

        // 4. Reject invalid alpha and verify 1T == NT 0-ULP determinism.
        for bad_alpha in [0.0, 1.0, -0.2, 1.2, f64::NAN, f64::INFINITY] {
            assert!(matches!(
                quantile_init_score(&base_y, None, bad_alpha, &det, &pool1),
                Err(ArborError::InvalidConfig { field: "alpha", .. })
            ));
            assert!(matches!(
                compute_quantile_gradients(
                    &[0.0; 6],
                    &base_y,
                    None,
                    bad_alpha,
                    &mut [GradHess::default(); 6],
                    &pool1
                ),
                Err(ArborError::InvalidConfig { field: "alpha", .. })
            ));
        }

        #[cfg(not(miri))]
        let n = 8_192usize;
        #[cfg(miri)]
        let n = 96usize;
        let mut rng = Xoshiro256PlusPlus::from_seed(0x502_502);
        let ys: Vec<f32> = (0..n).map(|_| (rng.next_f32() - 0.5) * 50.0).collect();
        let sc: Vec<f64> = (0..n).map(|_| (rng.next_f64() - 0.5) * 50.0).collect();
        let ws: Vec<f32> = (0..n)
            .map(|i| {
                if i % 11 == 0 {
                    0.0
                } else {
                    rng.next_f32() * 5.0 + 0.1
                }
            })
            .collect();

        assert_eq!(
            l1_init_score(&ys, Some(&ws), &det, &pool1)
                .unwrap()
                .to_bits(),
            l1_init_score(&ys, Some(&ws), &det, &pool_n)
                .unwrap()
                .to_bits()
        );
        assert_eq!(
            eval_l1_mae(&sc, &ys, Some(&ws), &det, &pool1)
                .unwrap()
                .to_bits(),
            eval_l1_mae(&sc, &ys, Some(&ws), &det, &pool_n)
                .unwrap()
                .to_bits()
        );
        assert_eq!(
            eval_quantile_loss(&sc, &ys, Some(&ws), 0.25, &det, &pool1)
                .unwrap()
                .to_bits(),
            eval_quantile_loss(&sc, &ys, Some(&ws), 0.25, &det, &pool_n)
                .unwrap()
                .to_bits()
        );
        let mut g1 = vec![GradHess::default(); n];
        let mut gn = vec![GradHess::default(); n];
        compute_l1_gradients(&sc, &ys, Some(&ws), &mut g1, &pool1).unwrap();
        compute_l1_gradients(&sc, &ys, Some(&ws), &mut gn, &pool_n).unwrap();
        assert_eq!(g1, gn);
        compute_quantile_gradients(&sc, &ys, Some(&ws), 0.25, &mut g1, &pool1).unwrap();
        compute_quantile_gradients(&sc, &ys, Some(&ws), 0.25, &mut gn, &pool_n).unwrap();
        assert_eq!(g1, gn);
    }

    // M5-T03
    #[test]
    fn m5_t03_regularized_weighted_quantile_solver_oracle_and_edge_cases() {
        // Exact 1D objective evaluator J(w) for golden-section / grid oracle checks.
        let eval_obj =
            |pairs: &[(f64, f64)], c: f64, alpha: f64, reg_a: f64, reg_l: f64, w: f64| {
                let data_term: f64 = pairs
                    .iter()
                    .map(|&(r, wt)| c * wt * quantile_loss_sample(r, w, alpha))
                    .sum();
                data_term + reg_a * w.abs() + 0.5 * reg_l * w * w
            };

        // Golden-section 1D minimizer on a bracket containing the global minimum.
        let golden_min = |f: &dyn Fn(f64) -> f64, mut lo: f64, mut hi: f64| -> f64 {
            let inv_phi = (5.0_f64.sqrt() - 1.0) * 0.5;
            let mut x1 = hi - inv_phi * (hi - lo);
            let mut x2 = lo + inv_phi * (hi - lo);
            let mut f1 = f(x1);
            let mut f2 = f(x2);
            for _ in 0..140 {
                if f1 < f2 {
                    hi = x2;
                    x2 = x1;
                    f2 = f1;
                    x1 = hi - inv_phi * (hi - lo);
                    f1 = f(x1);
                } else {
                    lo = x1;
                    x1 = x2;
                    f1 = f2;
                    x2 = lo + inv_phi * (hi - lo);
                    f2 = f(x2);
                }
            }
            0.5 * (lo + hi)
        };

        // 1. Scale invariance across 1e-12 .. 1e12 on uneven weighted residuals.
        let base_pairs = [
            (-5.0_f64, 1.5),
            (-1.0, 0.25),
            (2.0, 4.0),
            (8.0, 2.25),
            (15.0, 1.0),
        ];
        for &(c, alpha) in &[(2.0, 0.5), (1.0, 0.1), (1.0, 0.5), (1.0, 0.9)] {
            let mut scratch = base_pairs;
            let ref_w = solve_regularized_weighted_quantile_in_place(
                &mut scratch,
                base_pairs.len(),
                QuantileRenewalParams::unregularized(c, alpha),
            )
            .unwrap();
            for &scale in &[1e-12_f64, 1e-9, 1e-3, 1e3, 1e9, 1e12] {
                let mut scaled = base_pairs;
                for p in &mut scaled {
                    p.1 *= scale;
                }
                let w = solve_regularized_weighted_quantile_in_place(
                    &mut scaled,
                    base_pairs.len(),
                    QuantileRenewalParams::unregularized(c, alpha),
                )
                .unwrap();
                assert!(
                    (w - ref_w).abs() <= 1e-12,
                    "scale invariance failed for c={c}, alpha={alpha}, scale={scale}: got {w}, ref {ref_w}"
                );
            }
        }

        // 2. Exact boundary tie including IEEE 0.1 + 0.1 + 0.1 floating-point sum trap!
        let mut tie_fp = [(0.0, 0.1), (0.0, 0.1), (0.0, 0.1), (10.0, 0.7)];
        let w_tie = solve_regularized_weighted_quantile_in_place(
            &mut tie_fp,
            4,
            QuantileRenewalParams::unregularized(1.0, 0.3),
        )
        .unwrap();
        assert!(
            (w_tie - 3.0).abs() < 1e-12,
            "expected (1-0.3)*0 + 0.3*10 = 3.0, got {w_tie}"
        );

        // L1 even tie -> exact midpoint.
        let mut tie_l1 = [(2.0, 1.0), (8.0, 1.0)];
        let w_mid = solve_regularized_weighted_quantile_in_place(
            &mut tie_l1,
            2,
            QuantileRenewalParams::unregularized(2.0, 0.5),
        )
        .unwrap();
        assert_eq!(w_mid, 5.0);

        // 3. All-equal residuals, zero-weight subsets, and all-zero-weight leaf clamping.
        let mut eq_res = [(3.25, 0.0), (3.25, 2.0), (3.25, 5.0), (99.0, 0.0)];
        assert_eq!(
            solve_regularized_weighted_quantile_in_place(
                &mut eq_res,
                4,
                QuantileRenewalParams::unregularized(1.0, 0.2)
            )
            .unwrap(),
            3.25
        );

        let mut all_zero_w = [(10.0, 0.0), (-5.0, 0.0)];
        let mut p_zero = QuantileRenewalParams::unregularized(2.0, 0.5);
        p_zero.min_bound = 1.5;
        p_zero.max_bound = 4.0;
        assert_eq!(
            solve_regularized_weighted_quantile_in_place(&mut all_zero_w, 2, p_zero).unwrap(),
            1.5
        );

        // 4. Regularized L1/L2/box projection verified against exact 1D golden-section oracle!
        struct QuantileCase<'a> {
            pts: &'a [(f64, f64)],
            c: f64,
            alpha: f64,
            reg_a: f64,
            reg_l: f64,
            path_s: f64,
            mds: Option<f64>,
            min_b: f64,
            max_b: f64,
        }
        let cases = [
            // L1 + reg_alpha soft-shrinkage to 0
            QuantileCase {
                pts: &[(10.0, 1.0), (12.0, 1.0)],
                c: 2.0,
                alpha: 0.5,
                reg_a: 5.0,
                reg_l: 0.0,
                path_s: 0.0,
                mds: None,
                min_b: f64::NEG_INFINITY,
                max_b: f64::INFINITY,
            },
            // L1 + reg_lambda left-of-x0 root
            QuantileCase {
                pts: &[(10.0, 1.0)],
                c: 2.0,
                alpha: 0.5,
                reg_a: 0.0,
                reg_l: 1.0,
                path_s: 0.0,
                mds: None,
                min_b: f64::NEG_INFINITY,
                max_b: f64::INFINITY,
            },
            // L1 + reg_lambda right-of-x_{K-1} root
            QuantileCase {
                pts: &[(-10.0, 1.0)],
                c: 2.0,
                alpha: 0.5,
                reg_a: 0.0,
                reg_l: 1.0,
                path_s: 0.0,
                mds: None,
                min_b: f64::NEG_INFINITY,
                max_b: f64::INFINITY,
            },
            // Interior open-interval root between breakpoints
            QuantileCase {
                pts: &[(-10.0, 1.0), (10.0, 1.0)],
                c: 2.0,
                alpha: 0.5,
                reg_a: 0.0,
                reg_l: 1.0,
                path_s: 0.0,
                mds: None,
                min_b: f64::NEG_INFINITY,
                max_b: f64::INFINITY,
            },
            // Combined reg_alpha + reg_lambda on asymmetric Quantile(0.8)
            QuantileCase {
                pts: &[(-3.0, 2.0), (0.5, 1.5), (4.0, 3.0), (9.0, 0.5)],
                c: 1.0,
                alpha: 0.8,
                reg_a: 0.75,
                reg_l: 0.4,
                path_s: 0.0,
                mds: None,
                min_b: f64::NEG_INFINITY,
                max_b: f64::INFINITY,
            },
            // Combined reg_alpha + reg_lambda + tight monotone box + max_delta_step
            QuantileCase {
                pts: &[(-3.0, 2.0), (0.5, 1.5), (4.0, 3.0), (9.0, 0.5)],
                c: 1.0,
                alpha: 0.8,
                reg_a: 0.25,
                reg_l: 0.3,
                path_s: 0.0,
                mds: Some(2.0),
                min_b: -1.0,
                max_b: 1.5,
            },
            // Quantile(0.15) with negative box binding
            QuantileCase {
                pts: &[(-8.0, 3.0), (-2.0, 1.0), (1.0, 2.0)],
                c: 1.0,
                alpha: 0.15,
                reg_a: 0.5,
                reg_l: 0.2,
                path_s: 0.0,
                mds: Some(5.0),
                min_b: -2.5,
                max_b: 0.0,
            },
        ];

        for case in &cases {
            let QuantileCase {
                pts,
                c,
                alpha,
                reg_a,
                reg_l,
                path_s,
                mds,
                min_b,
                max_b,
            } = *case;
            let mut buf = vec![(0.0_f64, 0.0_f64); pts.len() + 1];
            buf[..pts.len()].copy_from_slice(pts);
            let params = QuantileRenewalParams {
                loss_scale: c,
                alpha,
                leaf_sample_count: pts.len(),
                reg_alpha: reg_a,
                reg_lambda: reg_l,
                path_smooth: path_s,
                parent_weight: None,
                max_delta_step: mds,
                min_bound: min_b,
                max_bound: max_b,
            };
            let got =
                solve_regularized_weighted_quantile_in_place(&mut buf, pts.len(), params).unwrap();
            assert!(got >= min_b && got <= max_b);
            if let Some(m) = mds {
                assert!(got.abs() <= m.max(min_b.abs().max(max_b.abs())));
            }

            let lo = min_b.max(mds.map_or(-25.0, |m| -m)).max(-25.0);
            let hi = max_b.min(mds.unwrap_or(25.0)).min(25.0);
            let oracle = golden_min(&|w| eval_obj(pts, c, alpha, reg_a, reg_l, w), lo, hi);
            let j_got = eval_obj(pts, c, alpha, reg_a, reg_l, got);
            let j_oracle = eval_obj(pts, c, alpha, reg_a, reg_l, oracle);
            assert!(
                j_got <= j_oracle + 1e-10,
                "solver value {got} (J={j_got}) worse than oracle {oracle} (J={j_oracle})"
            );
            if reg_l > 0.0 {
                // Derivative-free golden-section search in f64 hits O(sqrt(eps_mach)) ~ 1e-7.
                assert!(
                    (got - oracle).abs() < 1e-6,
                    "strictly convex minimizer mismatch: got={got}, oracle={oracle}"
                );
                // Verify exact subdifferential optimality 0 in [J'(got - eps), J'(got + eps)]
                // inside the feasible box!
                let h = 1e-8_f64;
                if got - h >= lo {
                    assert!(eval_obj(pts, c, alpha, reg_a, reg_l, got - h) >= j_got - 1e-13);
                }
                if got + h <= hi {
                    assert!(eval_obj(pts, c, alpha, reg_a, reg_l, got + h) >= j_got - 1e-13);
                }
            }
        }

        // 5. Spec Erratum E2: exact M3 order: clamp(±M_eff) -> non-root (n*w + s*w_parent)/(n+s)
        //    -> MonotoneBounds.clamp(w). Root (parent_weight = None) must NOT be shrunk toward 0!
        let mut ps_root_buf = [(10.0, 1.0), (10.0, 1.0), (10.0, 1.0)];
        let ps_root_params = QuantileRenewalParams {
            loss_scale: 2.0,
            alpha: 0.5,
            leaf_sample_count: 3,
            reg_alpha: 0.0,
            reg_lambda: 0.0,
            path_smooth: 3.0,
            parent_weight: None,
            max_delta_step: Some(6.0),
            min_bound: f64::NEG_INFINITY,
            max_bound: f64::INFINITY,
        };
        let root_val =
            solve_regularized_weighted_quantile_in_place(&mut ps_root_buf, 3, ps_root_params)
                .unwrap();
        assert_eq!(root_val, 6.0);

        // Non-root leaf: w_raw = 10 -> clamp(±6) = 6 -> blend with parent_weight = 2.0 (n=3, s=3)
        // = (3*6 + 3*2)/(3+3) = 4.0 -> monotone clamp [-1, 3.5] = 3.5!
        let mut ps_child_buf = [(10.0, 1.0), (10.0, 1.0), (10.0, 1.0)];
        let ps_child_params = QuantileRenewalParams {
            loss_scale: 2.0,
            alpha: 0.5,
            leaf_sample_count: 3,
            reg_alpha: 0.0,
            reg_lambda: 0.0,
            path_smooth: 3.0,
            parent_weight: Some(2.0),
            max_delta_step: Some(6.0),
            min_bound: f64::NEG_INFINITY,
            max_bound: f64::INFINITY,
        };
        let child_val =
            solve_regularized_weighted_quantile_in_place(&mut ps_child_buf, 3, ps_child_params)
                .unwrap();
        assert!((child_val - 4.0).abs() < 1e-14);

        let mut ps_clamped_buf = [(10.0, 1.0), (10.0, 1.0), (10.0, 1.0)];
        let mut ps_clamped_params = ps_child_params;
        ps_clamped_params.min_bound = -1.0;
        ps_clamped_params.max_bound = 3.5;
        let clamped_val =
            solve_regularized_weighted_quantile_in_place(&mut ps_clamped_buf, 3, ps_clamped_params)
                .unwrap();
        assert_eq!(clamped_val, 3.5);

        // Non-finite parent_weight rejected cleanly.
        let mut bad_pw_buf = [(1.0, 1.0)];
        let mut bad_pw_params = QuantileRenewalParams::unregularized(2.0, 0.5);
        bad_pw_params.parent_weight = Some(f64::NAN);
        assert!(matches!(
            solve_regularized_weighted_quantile_in_place(&mut bad_pw_buf, 1, bad_pw_params),
            Err(ArborError::InvalidFloat {
                context: "parent_weight",
                ..
            })
        ));

        // 6. Undersized scratch when reg_alpha > 0 returns ShapeMismatch (never allocates!).
        let mut tight_buf = [(1.0, 1.0), (2.0, 1.0)];
        let mut p_need_extra = QuantileRenewalParams::unregularized(2.0, 0.5);
        p_need_extra.reg_alpha = 0.5;
        assert!(matches!(
            solve_regularized_weighted_quantile_in_place(&mut tight_buf, 2, p_need_extra),
            Err(ArborError::ShapeMismatch {
                expected: 3,
                actual: 2,
                ..
            })
        ));
    }

    // M5-T04
    #[test]
    fn m5_t04_huber_finite_difference_outlier_robust_init_and_determinism() {
        let pool1 = ThreadPool::new(1).unwrap();
        let pool_n = ThreadPool::new(if cfg!(miri) { 2 } else { 4 }).unwrap();
        let det = DeterminismConfig {
            seed: 504,
            deterministic: true,
            deterministic_row_block_size: 32,
        };
        let eps = 1e-6_f64;

        // 1. Central finite-difference check across |r| < delta and |r| > delta.
        let grid_f = [-6.0_f64, -2.5, -0.75, -0.2, 0.0, 0.4, 1.2, 3.5, 7.0];
        let targets = [0.1_f32; 9];
        let weights = [0.0_f32, 1.5, 2.0, 0.5, 1.0, 3.0, 0.0, 2.5, 0.75];

        for &delta in &[0.5_f64, 1.0, 2.5] {
            let mut gh_u = vec![GradHess::default(); grid_f.len()];
            let mut gh_w = vec![GradHess::default(); grid_f.len()];
            compute_huber_gradients(&grid_f, &targets, None, delta, &mut gh_u, &pool1).unwrap();
            compute_huber_gradients(&grid_f, &targets, Some(&weights), delta, &mut gh_w, &pool1)
                .unwrap();

            for (i, &f) in grid_f.iter().enumerate() {
                let y = f64::from(targets[i]);
                let fd_g = (huber_loss_sample(y, f + eps, delta)
                    - huber_loss_sample(y, f - eps, delta))
                    / (2.0 * eps);
                let (g64, h64) = huber_grad_hess_f64(y, f, delta);
                assert_eq!(h64, 1.0);
                assert!(
                    (g64 - fd_g).abs() < 1e-8,
                    "Huber f64 FD mismatch delta={delta}, f={f}: g64={g64}, fd={fd_g}"
                );
                assert!((f64::from(gh_u[i].grad) - fd_g).abs() < 1e-6);
                if weights[i] == 0.0 {
                    assert_eq!(gh_w[i].grad.to_bits(), 0.0_f32.to_bits());
                    assert_eq!(gh_w[i].hess.to_bits(), 0.0_f32.to_bits());
                } else {
                    assert_eq!(gh_w[i].hess, weights[i]);
                }
            }
        }

        // 2. Outlier-robust M-estimator init_score: injecting 1e9 (and 1e20!) outlier moves
        //    Huber init_score by O(delta / N) instead of ~1e9 / N!
        #[cfg(not(miri))]
        let n = 4_096usize;
        #[cfg(miri)]
        let n = 128usize;
        let delta = 1.0_f64;
        let clean: Vec<f32> = (0..n)
            .map(|i| 2.0 + (((i % 11) as f32) - 5.0) * 0.08)
            .collect();
        let init_clean = huber_init_score(&clean, None, delta, &det, &pool1).unwrap();
        assert!((init_clean - 2.0).abs() < 0.05);

        for &outlier in &[1e9_f32, 1e20_f32] {
            let mut corrupted = clean.clone();
            corrupted[0] = outlier;
            let l2_mean = l2_init_score(&corrupted, None, &det, &pool1).unwrap();
            let huber_mu1 = huber_init_score(&corrupted, None, delta, &det, &pool1).unwrap();
            let huber_mun = huber_init_score(&corrupted, None, delta, &det, &pool_n).unwrap();
            assert_eq!(huber_mu1.to_bits(), huber_mun.to_bits());
            assert!(
                (l2_mean - 2.0).abs() > 1e5,
                "expected L2 mean to be heavily pulled by outlier {outlier:e}, got {l2_mean}"
            );
            // Exact bound: moving 1 point from inlier (~2.0) to +inf shifts F by at most delta,
            // while F'(mu) == n - 1, so |mu_corrupted - mu_clean| <= 2 * delta / (n - 1).
            let shift = (huber_mu1 - init_clean).abs();
            assert!(
                shift <= 2.0 * delta / (n as f64),
                "Huber init shifted too far under outlier {outlier:e}: shift={shift:e}"
            );
            // Verify root optimality |F(mu*)| <= 1e-11 * delta * N.
            let resid_grad: f64 = corrupted
                .iter()
                .map(|&y| (huber_mu1 - f64::from(y)).clamp(-delta, delta))
                .sum();
            assert!(
                resid_grad.abs() <= 1e-11 * delta * (n as f64),
                "Huber init root residual too large: {resid_grad:e}"
            );
        }

        // 3. 1T == NT 0-ULP determinism on gradients and eval_huber_loss.
        let scores: Vec<f64> = (0..n).map(|i| ((i % 17) as f64 - 8.0) * 0.4).collect();
        let ws: Vec<f32> = (0..n)
            .map(|i| if i % 9 == 0 { 0.0 } else { 1.25 })
            .collect();
        let mut g1 = vec![GradHess::default(); n];
        let mut gn = vec![GradHess::default(); n];
        compute_huber_gradients(&scores, &clean, Some(&ws), delta, &mut g1, &pool1).unwrap();
        compute_huber_gradients(&scores, &clean, Some(&ws), delta, &mut gn, &pool_n).unwrap();
        assert_eq!(g1, gn);
        assert_eq!(
            eval_huber_loss(&scores, &clean, Some(&ws), delta, &det, &pool1)
                .unwrap()
                .to_bits(),
            eval_huber_loss(&scores, &clean, Some(&ws), delta, &det, &pool_n)
                .unwrap()
                .to_bits()
        );
    }

    // M5-T05
    #[test]
    fn m5_t05_poisson_and_tweedie_fd_validation_extreme_margins_and_determinism() {
        let pool1 = ThreadPool::new(1).unwrap();
        let pool_n = ThreadPool::new(if cfg!(miri) { 2 } else { 4 }).unwrap();
        let det = DeterminismConfig {
            seed: 505,
            deterministic: true,
            deterministic_row_block_size: 32,
        };
        let eps_g = 1e-6_f64;
        let eps_h = 2e-4_f64;

        // 1. Finite-difference 1st & 2nd derivatives for Poisson and Tweedie(1.2, 1.5, 1.9).
        let grid_f = [-8.0_f64, -3.0, -0.5, 0.0, 0.75, 2.5, 6.0];
        let ys = [0.0_f32, 0.5, 1.0, 2.5, 5.0, 12.0, 0.0];
        let ws = [0.0_f32, 1.2, 2.0, 0.5, 1.5, 3.0, 0.0];

        let mut gh_p = vec![GradHess::default(); grid_f.len()];
        let mut gh_pw = vec![GradHess::default(); grid_f.len()];
        compute_poisson_gradients(&grid_f, &ys, None, &mut gh_p, &pool1).unwrap();
        compute_poisson_gradients(&grid_f, &ys, Some(&ws), &mut gh_pw, &pool1).unwrap();

        for (i, &f) in grid_f.iter().enumerate() {
            let y = f64::from(ys[i]);
            let fd_g = (poisson_loss_sample(y, f + eps_g) - poisson_loss_sample(y, f - eps_g))
                / (2.0 * eps_g);
            let fd_h = (poisson_loss_sample(y, f + eps_h) - 2.0 * poisson_loss_sample(y, f)
                + poisson_loss_sample(y, f - eps_h))
                / (eps_h * eps_h);
            let (g64, h64) = poisson_grad_hess_f64(y, f);
            assert!((g64 - fd_g).abs() <= 1e-6 * g64.abs().max(1.0));
            assert!((h64 - fd_h).abs() <= 1e-5 * h64.max(1.0));
            assert!((f64::from(gh_p[i].grad) - fd_g).abs() <= 1e-5 * g64.abs().max(1.0));
            assert!((f64::from(gh_p[i].hess) - fd_h).abs() <= 1e-4 * h64.max(1.0));
            if ws[i] == 0.0 {
                assert_eq!(gh_pw[i].grad.to_bits(), 0.0_f32.to_bits());
                assert_eq!(gh_pw[i].hess.to_bits(), 0.0_f32.to_bits());
            }
        }

        for &p in &[1.2_f64, 1.5, 1.9] {
            let mut gh_t = vec![GradHess::default(); grid_f.len()];
            let mut gh_tw = vec![GradHess::default(); grid_f.len()];
            compute_tweedie_gradients(&grid_f, &ys, None, p, &mut gh_t, &pool1).unwrap();
            compute_tweedie_gradients(&grid_f, &ys, Some(&ws), p, &mut gh_tw, &pool1).unwrap();
            for (i, &f) in grid_f.iter().enumerate() {
                let y = f64::from(ys[i]);
                let fd_g = (tweedie_loss_sample(y, f + eps_g, p)
                    - tweedie_loss_sample(y, f - eps_g, p))
                    / (2.0 * eps_g);
                let fd_h = (tweedie_loss_sample(y, f + eps_h, p)
                    - 2.0 * tweedie_loss_sample(y, f, p)
                    + tweedie_loss_sample(y, f - eps_h, p))
                    / (eps_h * eps_h);
                let (g64, h64) = tweedie_grad_hess_f64(y, f, p);
                assert!((g64 - fd_g).abs() <= 1e-6 * g64.abs().max(1.0));
                assert!((h64 - fd_h).abs() <= 1e-5 * h64.max(1.0));
                assert!((f64::from(gh_t[i].grad) - fd_g).abs() <= 1e-5 * g64.abs().max(1.0));
                assert!((f64::from(gh_t[i].hess) - fd_h).abs() <= 1e-4 * h64.max(1.0));
                if ws[i] == 0.0 {
                    assert_eq!(gh_tw[i].grad.to_bits(), 0.0_f32.to_bits());
                    assert_eq!(gh_tw[i].hess.to_bits(), 0.0_f32.to_bits());
                }
            }
        }

        // 2. Extreme margin ±200 and ±1000 safety (no overflow to inf/NaN; w_i == 0 => exact 0).
        let ext_f = [-1000.0_f64, -200.0, -50.0, 50.0, 200.0, 1000.0];
        let ext_y = [0.0_f32, 3.0, 1.0, 2.0, 0.0, 5.0];
        let ext_w = [0.0_f32, 1.0, 1.0, 1.0, 0.0, 1.0];
        let mut ext_out = vec![GradHess::default(); ext_f.len()];
        compute_poisson_gradients(&ext_f, &ext_y, Some(&ext_w), &mut ext_out, &pool1).unwrap();
        for (i, gh) in ext_out.iter().enumerate() {
            assert!(
                gh.is_finite(),
                "Poisson extreme non-finite at i={i}: {gh:?}"
            );
            if ext_w[i] == 0.0 {
                assert_eq!(gh.grad.to_bits(), 0.0_f32.to_bits());
                assert_eq!(gh.hess.to_bits(), 0.0_f32.to_bits());
            } else {
                assert!(f64::from(gh.hess) >= GLM_HESS_FLOOR * 0.99);
            }
        }
        for &p in &[1.2_f64, 1.5, 1.9] {
            compute_tweedie_gradients(&ext_f, &ext_y, Some(&ext_w), p, &mut ext_out, &pool1)
                .unwrap();
            for (i, gh) in ext_out.iter().enumerate() {
                assert!(
                    gh.is_finite(),
                    "Tweedie({p}) extreme non-finite at i={i}: {gh:?}"
                );
                if ext_w[i] == 0.0 {
                    assert_eq!(gh.grad.to_bits(), 0.0_f32.to_bits());
                    assert_eq!(gh.hess.to_bits(), 0.0_f32.to_bits());
                } else {
                    assert!(f64::from(gh.hess) >= GLM_HESS_FLOOR * 0.99);
                }
            }
        }

        // 3. Reject negative targets, NaN targets, all-zero init_score, and bad variance_power.
        assert!(matches!(
            poisson_init_score(&[1.0, -0.1], None, &det, &pool1),
            Err(ArborError::InvalidData {
                context: "Poisson::targets",
                ..
            })
        ));
        assert!(matches!(
            poisson_init_score(&[0.0, 0.0], None, &det, &pool1),
            Err(ArborError::InvalidData {
                context: "Poisson::targets",
                ..
            })
        ));
        assert!(matches!(
            tweedie_init_score(&[1.0, -0.5], None, 1.5, &det, &pool1),
            Err(ArborError::InvalidData {
                context: "Tweedie::targets",
                ..
            })
        ));
        assert!(matches!(
            tweedie_init_score(&[1.0, f32::NAN], None, 1.5, &det, &pool1),
            Err(ArborError::InvalidFloat {
                context: "targets",
                index: 1,
                ..
            })
        ));
        for bad_p in [0.5, 1.0, 2.0, 2.5, f64::NAN] {
            assert!(matches!(
                tweedie_init_score(&[1.0, 2.0], None, bad_p, &det, &pool1),
                Err(ArborError::InvalidConfig {
                    field: "variance_power",
                    ..
                })
            ));
        }

        // 4. 1T == NT 0-ULP determinism.
        #[cfg(not(miri))]
        let n = 8_192usize;
        #[cfg(miri)]
        let n = 96usize;
        let mut rng = Xoshiro256PlusPlus::from_seed(0x505_505);
        let y_big: Vec<f32> = (0..n).map(|_| rng.next_f32() * 10.0).collect();
        let f_big: Vec<f64> = (0..n).map(|_| (rng.next_f64() - 0.5) * 6.0).collect();
        let w_big: Vec<f32> = (0..n)
            .map(|i| {
                if i % 13 == 0 {
                    0.0
                } else {
                    rng.next_f32() * 2.0 + 0.25
                }
            })
            .collect();

        let p_i1 = poisson_init_score(&y_big, Some(&w_big), &det, &pool1).unwrap();
        let p_in = poisson_init_score(&y_big, Some(&w_big), &det, &pool_n).unwrap();
        let t_i1 = tweedie_init_score(&y_big, Some(&w_big), 1.5, &det, &pool1).unwrap();
        let t_in = tweedie_init_score(&y_big, Some(&w_big), 1.5, &det, &pool_n).unwrap();
        let p_l1 = eval_poisson_loss(&f_big, &y_big, Some(&w_big), &det, &pool1).unwrap();
        let p_ln = eval_poisson_loss(&f_big, &y_big, Some(&w_big), &det, &pool_n).unwrap();
        let t_l1 = eval_tweedie_loss(&f_big, &y_big, Some(&w_big), 1.5, &det, &pool1).unwrap();
        let t_ln = eval_tweedie_loss(&f_big, &y_big, Some(&w_big), 1.5, &det, &pool_n).unwrap();
        #[cfg(not(miri))]
        {
            assert_eq!(p_i1.to_bits(), p_in.to_bits());
            assert_eq!(t_i1.to_bits(), t_in.to_bits());
            assert_eq!(p_l1.to_bits(), p_ln.to_bits());
            assert_eq!(t_l1.to_bits(), t_ln.to_bits());
        }
        #[cfg(miri)]
        {
            assert!((p_i1 - p_in).abs() < 1e-12);
            assert!((t_i1 - t_in).abs() < 1e-12);
            assert!((p_l1 - p_ln).abs() < 1e-12);
            assert!((t_l1 - t_ln).abs() < 1e-12);
        }

        let mut g1 = vec![GradHess::default(); n];
        let mut gn = vec![GradHess::default(); n];
        compute_poisson_gradients(&f_big, &y_big, Some(&w_big), &mut g1, &pool1).unwrap();
        compute_poisson_gradients(&f_big, &y_big, Some(&w_big), &mut gn, &pool_n).unwrap();
        #[cfg(not(miri))]
        assert_eq!(g1, gn);
        #[cfg(miri)]
        for (a, b) in g1.iter().zip(&gn) {
            assert!((a.grad - b.grad).abs() <= 1e-5 * a.grad.abs().max(1.0));
            assert!((a.hess - b.hess).abs() <= 1e-5 * a.hess.abs().max(1.0));
        }

        compute_tweedie_gradients(&f_big, &y_big, Some(&w_big), 1.5, &mut g1, &pool1).unwrap();
        compute_tweedie_gradients(&f_big, &y_big, Some(&w_big), 1.5, &mut gn, &pool_n).unwrap();
        #[cfg(not(miri))]
        assert_eq!(g1, gn);
        #[cfg(miri)]
        for (a, b) in g1.iter().zip(&gn) {
            assert!((a.grad - b.grad).abs() <= 1e-5 * a.grad.abs().max(1.0));
            assert!((a.hess - b.hess).abs() <= 1e-5 * a.hess.abs().max(1.0));
        }
    }

    // M5-T06
    #[test]
    fn m5_t06_multiclass_softmax_fd_bohning_majorizer_cancellation_and_determinism() {
        let pool1 = ThreadPool::new(1).unwrap();
        let pool_n = ThreadPool::new(if cfg!(miri) { 2 } else { 4 }).unwrap();
        let det = DeterminismConfig {
            seed: 506,
            deterministic: true,
            deterministic_row_block_size: 32,
        };
        let eps = 1e-6_f64;

        // 1. Finite-difference gradient verification for K in {3, 5} + single-class vs all-class parity.
        let mut rng = Xoshiro256PlusPlus::from_seed(0x506_506);
        for &k in &[3u32, 5u32] {
            let ku = k as usize;
            let n_rows = 8usize;
            let targets: Vec<f32> = (0..n_rows).map(|r| (r % ku) as f32).collect();
            let weights: Vec<f32> = (0..n_rows)
                .map(|r| if r == 2 { 0.0 } else { 0.5 + (r as f32) * 0.4 })
                .collect();
            let scores: Vec<f64> = (0..n_rows * ku)
                .map(|_| (rng.next_f64() - 0.5) * 8.0)
                .collect();

            let mut all_gh = vec![GradHess::default(); n_rows * ku];
            compute_multiclass_softmax_gradients(
                &scores,
                &targets,
                Some(&weights),
                k,
                &mut all_gh,
                &pool1,
            )
            .unwrap();

            for class_idx in 0..ku {
                let mut single_gh = vec![GradHess::default(); n_rows];
                compute_multiclass_softmax_gradients_for_class(
                    &scores,
                    &targets,
                    Some(&weights),
                    k,
                    class_idx,
                    &mut single_gh,
                    &pool1,
                )
                .unwrap();
                assert_eq!(
                    &all_gh[class_idx * n_rows..(class_idx + 1) * n_rows],
                    &single_gh[..]
                );
            }

            for r in 0..n_rows {
                let true_c = targets[r] as usize;
                let row = &scores[r * ku..(r + 1) * ku];
                let mut g_row = vec![0.0_f64; ku];
                let mut h_row = vec![0.0_f64; ku];
                multiclass_softmax_row_grad_hess_f64(row, true_c, &mut g_row, &mut h_row).unwrap();
                for c in 0..ku {
                    let mut plus = row.to_vec();
                    let mut minus = row.to_vec();
                    plus[c] += eps;
                    minus[c] -= eps;
                    let fd = (multiclass_softmax_loss_sample(&plus, true_c)
                        - multiclass_softmax_loss_sample(&minus, true_c))
                        / (2.0 * eps);
                    assert!(
                        (g_row[c] - fd).abs() < 1e-8,
                        "Softmax K={k} r={r} c={c} FD mismatch: g={}, fd={fd}",
                        g_row[c]
                    );
                    let gh = all_gh[c * n_rows + r];
                    if weights[r] == 0.0 {
                        assert_eq!(gh.grad.to_bits(), 0.0_f32.to_bits());
                        assert_eq!(gh.hess.to_bits(), 0.0_f32.to_bits());
                    } else {
                        let w64 = f64::from(weights[r]);
                        assert!((f64::from(gh.grad) - w64 * fd).abs() < 1e-6 * w64.max(1.0));
                    }
                }
            }
        }

        // 2. Böhning diagonal Hessian majorizer proof across 5,000 random (f, d) pairs (including
        //    adversarial 2-class concentration where LightGBM's K/(K-1) factor fails!):
        //    Prove exact PSD dominance d^T (diag(p) - p p^T) d <= d^T diag(2 p q) d for ALL (f, d),
        //    AND prove local Taylor upper bound on small steps around concentrated 2-class simplex!
        #[cfg(not(miri))]
        let n_trials = 5_000usize;
        #[cfg(miri)]
        let n_trials = 80usize;
        let mut g_buf = [0.0_f64; 5];
        let mut h_buf = [0.0_f64; 5];
        let mut saw_lgb_violation = false;
        for t in 0..n_trials {
            let mut f = [0.0_f64; 5];
            let mut d = [0.0_f64; 5];
            if t % 5 == 0 {
                // Adversarial 2-class concentration: p_0 ~ 0.5, p_1 ~ 0.5, p_{2..5} ~ 0.
                f = [5.0, 5.0 + (rng.next_f64() - 0.5) * 0.2, -30.0, -30.0, -30.0];
                let step = (rng.next_f64() - 0.5) * 0.1;
                d = [step, -step, 0.0, 0.0, 0.0];
            } else {
                for j in 0..5 {
                    f[j] = (rng.next_f64() - 0.5) * 10.0;
                    d[j] = (rng.next_f64() - 0.5) * 2.0;
                }
            }
            let true_c = t % 5;
            multiclass_softmax_row_grad_hess_f64(&f, true_c, &mut g_buf, &mut h_buf).unwrap();

            // Exact softmax Hessian quadratic form d^T (diag(p) - p p^T) d.
            let (max_s, _, _, z) = multiclass_softmax_row_stats(&f);
            let p: [f64; 5] = core::array::from_fn(|j| (f[j] - max_s).exp() / z);
            let pd: f64 = (0..5).map(|j| p[j] * d[j]).sum();
            let exact_quad: f64 = (0..5).map(|j| p[j] * d[j] * d[j]).sum::<f64>() - pd * pd;
            let bohning_quad: f64 = (0..5).map(|j| h_buf[j] * d[j] * d[j]).sum();
            assert!(
                exact_quad <= bohning_quad + 1e-13,
                "Böhning PSD Hessian bound violated at trial {t}: exact={exact_quad}, bohning={bohning_quad}"
            );

            // Confirm LightGBM's K/(K-1) factor under-majorizes on 2-class concentration!
            let lgb_factor = 5.0 / 4.0;
            let lgb_quad: f64 = (0..5)
                .map(|j| lgb_factor * p[j] * (1.0 - p[j]) * d[j] * d[j])
                .sum();
            if exact_quad > lgb_quad + 1e-6 {
                saw_lgb_violation = true;
            }

            // At the exact 2-class peak (p0 = p1 = 0.5), curvature is globally maximal so the
            // Böhning quadratic bound holds globally; on perturbed points, exact Taylor remainder
            // is bounded by O(|step|^3).
            if t % 5 == 0 {
                let loss0 = multiclass_softmax_loss_sample(&f, true_c);
                let f_plus: [f64; 5] = core::array::from_fn(|j| f[j] + d[j]);
                let loss1 = multiclass_softmax_loss_sample(&f_plus, true_c);
                let lin: f64 = (0..5).map(|j| g_buf[j] * d[j]).sum();
                let quad: f64 = 0.5 * bohning_quad;
                let cubic_rem = 2.0 * d[0].abs().powi(3);
                assert!(
                    loss1 <= loss0 + lin + quad + cubic_rem + 1e-12,
                    "Böhning local upper bound violated at trial {t}: loss1={loss1}, rhs={}",
                    loss0 + lin + quad + cubic_rem
                );
            }
        }
        assert!(
            saw_lgb_violation,
            "test must cover 2-class concentration where K/(K-1) under-majorizes"
        );
        // Exact global quadratic upper bound at the symmetric 2-class curvature peak.
        let peak_f = [5.0_f64, 5.0, -30.0, -30.0, -30.0];
        multiclass_softmax_row_grad_hess_f64(&peak_f, 0, &mut g_buf, &mut h_buf).unwrap();
        let peak_loss0 = multiclass_softmax_loss_sample(&peak_f, 0);
        for &step in &[-2.0_f64, -0.5, -0.1, 0.1, 0.5, 2.0] {
            let d = [step, -step, 0.0, 0.0, 0.0];
            let f1: [f64; 5] = core::array::from_fn(|j| peak_f[j] + d[j]);
            let loss1 = multiclass_softmax_loss_sample(&f1, 0);
            let lin: f64 = (0..5).map(|j| g_buf[j] * d[j]).sum();
            let quad: f64 = 0.5 * (0..5).map(|j| h_buf[j] * d[j] * d[j]).sum::<f64>();
            assert!(
                loss1 <= peak_loss0 + lin + quad + 1e-12,
                "Böhning exact peak upper bound violated at step={step}: loss1={loss1}, rhs={}",
                peak_loss0 + lin + quad
            );
        }

        // 3. Cancellation-free extreme margins (+40, +60, ±1000).
        for &margin in &[40.0_f64, 60.0] {
            let extreme_row = [margin, 0.0, 0.0, 0.0];
            let mut g4 = [0.0_f64; 4];
            let mut h4 = [0.0_f64; 4];
            multiclass_softmax_row_grad_hess_f64(&extreme_row, 0, &mut g4, &mut h4).unwrap();
            let expected_q = 3.0 * (-margin).exp();
            assert!(
                g4[0] < 0.0,
                "true-class grad cancelled to 0 at margin={margin}"
            );
            assert!(
                (g4[0] + expected_q).abs() <= 1e-12 * expected_q,
                "true-class grad lost precision at margin={margin}: got {}, expected -{}",
                g4[0],
                expected_q
            );
            assert!(h4[0] >= GLM_HESS_FLOOR);
            let loss_ext = multiclass_softmax_loss_sample(&extreme_row, 0);
            assert!(loss_ext > 0.0 && (loss_ext - expected_q).abs() <= 1e-12 * expected_q);
        }

        let huge_scores = [1000.0_f64, -1000.0, 0.0, -1000.0, 1000.0, 500.0];
        let huge_y = [0.0_f32, 1.0];
        let huge_w = [0.0_f32, 1.0];
        let mut huge_gh = vec![GradHess::default(); 6];
        compute_multiclass_softmax_gradients(
            &huge_scores,
            &huge_y,
            Some(&huge_w),
            3,
            &mut huge_gh,
            &pool1,
        )
        .unwrap();
        for gh in &huge_gh {
            assert!(gh.is_finite());
        }
        for c in 0..3 {
            assert_eq!(huge_gh[c * 2].grad.to_bits(), 0.0_f32.to_bits());
            assert_eq!(huge_gh[c * 2].hess.to_bits(), 0.0_f32.to_bits());
        }

        // 4. Reject invalid targets (fractional, negative, out-of-range, NaN).
        for &bad_y in &[-1.0_f32, 0.5, 3.0, f32::NAN] {
            assert!(validate_multiclass_targets(&[0.0, bad_y], 2, 3).is_err());
        }

        // 5. Zero-sum init_scores and 1T == NT 0-ULP determinism across K=5 and K=20 (> MAX_STACK_CLASSES).
        #[cfg(not(miri))]
        let n = 4_200usize;
        #[cfg(miri)]
        let n = 64usize;
        for &k in &[5u32, 20u32] {
            let ku = k as usize;
            let ys: Vec<f32> = (0..n).map(|i| (i % ku) as f32).collect();
            let ws: Vec<f32> = (0..n)
                .map(|i| {
                    if i % 17 == 0 {
                        0.0
                    } else {
                        0.5 + (i % 5) as f32
                    }
                })
                .collect();
            let sc: Vec<f64> = (0..n * ku)
                .map(|i| ((i % 23) as f64 - 11.0) * 0.3)
                .collect();

            let init1 = multiclass_softmax_init_scores(&ys, Some(&ws), k, &det, &pool1).unwrap();
            let initn = multiclass_softmax_init_scores(&ys, Some(&ws), k, &det, &pool_n).unwrap();
            assert_eq!(init1.len(), ku);
            let sum_b: f64 = init1.iter().sum();
            assert!(sum_b.abs() < 1e-12, "init_scores not zero-sum: {sum_b}");

            let loss1 = eval_multiclass_softmax_loss(&sc, &ys, Some(&ws), k, &det, &pool1).unwrap();
            let lossn =
                eval_multiclass_softmax_loss(&sc, &ys, Some(&ws), k, &det, &pool_n).unwrap();

            let mut g1 = vec![GradHess::default(); n * ku];
            let mut gn = vec![GradHess::default(); n * ku];
            compute_multiclass_softmax_gradients(&sc, &ys, Some(&ws), k, &mut g1, &pool1).unwrap();
            compute_multiclass_softmax_gradients(&sc, &ys, Some(&ws), k, &mut gn, &pool_n).unwrap();

            #[cfg(not(miri))]
            {
                for (a, b) in init1.iter().zip(&initn) {
                    assert_eq!(a.to_bits(), b.to_bits());
                }
                assert_eq!(loss1.to_bits(), lossn.to_bits());
                assert_eq!(g1, gn);
            }
            #[cfg(miri)]
            {
                for (a, b) in init1.iter().zip(&initn) {
                    assert!((a - b).abs() < 1e-12);
                }
                assert!((loss1 - lossn).abs() < 1e-12);
                for (a, b) in g1.iter().zip(&gn) {
                    assert!((a.grad - b.grad).abs() <= 1e-5);
                    assert!((a.hess - b.hess).abs() <= 1e-5);
                }
            }
        }
    }

    // M5-T07
    #[test]
    fn m5_t07_lambdarank_potential_fd_degenerate_groups_ties_and_determinism() {
        let pool1 = ThreadPool::new(1).unwrap();
        let pool_n = ThreadPool::new(if cfg!(miri) { 2 } else { 4 }).unwrap();
        let det = DeterminismConfig {
            seed: 507,
            deterministic: true,
            deterministic_row_block_size: 32,
        };

        // 1. Local RankNet-NDCG potential Phi_pi(s) central finite-difference verification!
        //    Distinct per-query scores ensure rank permutation pi is locally constant under ±eps.
        let targets = [3.0_f32, 0.0, 2.0, 1.0, 0.0, 4.0, 1.0, 0.0, 2.0];
        let groups = [5u32, 4u32];
        let scores = [0.2_f64, 1.4, -0.5, 0.8, -1.2, 0.1, 1.1, -0.9, 0.6];
        let weights = [2.0_f32, 2.0, 2.0, 2.0, 2.0, 0.5, 0.5, 0.5, 0.5];

        let eval_local_potential = |s: &[f64], ndcg_cut: usize, w_opt: Option<&[f32]>| -> f64 {
            let mut total = 0.0_f64;
            let mut offset = 0usize;
            for &g in &groups {
                let m = g as usize;
                let qt = &targets[offset..offset + m];
                let (idcg, _, _) = lambdarank_query_idcg_and_range(qt, ndcg_cut);
                let inv_idcg = 1.0 / idcg;
                let mut order: Vec<usize> = (0..m).collect();
                // Permutation fixed at base `scores`!
                order.sort_unstable_by(|&a, &b| {
                    scores[offset + b]
                        .total_cmp(&scores[offset + a])
                        .then_with(|| a.cmp(&b))
                });
                let w_q = w_opt.map_or(1.0, |ws| f64::from(ws[offset]));
                for ra in 0..m.min(ndcg_cut) {
                    let a = order[ra];
                    let ya = qt[a] as u32;
                    for (rb, &b) in order.iter().enumerate().take(m).skip(ra + 1) {
                        let yb = qt[b] as u32;
                        if ya == yb {
                            continue;
                        }
                        let (h, l, yh, yl) = if ya > yb {
                            (a, b, ya, yb)
                        } else {
                            (b, a, yb, ya)
                        };
                        let d_ndcg = (lambdarank_gain_f64(yh) - lambdarank_gain_f64(yl))
                            * (lambdarank_discount_f64(ra) - lambdarank_discount_f64(rb)).abs()
                            * inv_idcg;
                        let ds = LAMBDARANK_SIGMA * (s[offset + h] - s[offset + l]);
                        // ln(1 + exp(-ds))
                        let pair_loss = if ds >= 0.0 {
                            (-ds).exp().ln_1p()
                        } else {
                            -ds + ds.exp().ln_1p()
                        };
                        total += w_q * d_ndcg * pair_loss;
                    }
                }
                offset += m;
            }
            total
        };

        let eps_g = 1e-6_f64;
        let eps_h = 2e-4_f64;
        for &ndcg_k in &[3u32, 10u32] {
            for w_opt in [None, Some(weights.as_slice())] {
                let mut gh = vec![GradHess::default(); targets.len()];
                compute_lambdarank_gradients(
                    &scores, &targets, w_opt, &groups, ndcg_k, &mut gh, &pool1,
                )
                .unwrap();

                for i in 0..targets.len() {
                    let mut sp = scores.to_vec();
                    let mut sm = scores.to_vec();
                    sp[i] += eps_g;
                    sm[i] -= eps_g;
                    let fd_g = (eval_local_potential(&sp, ndcg_k as usize, w_opt)
                        - eval_local_potential(&sm, ndcg_k as usize, w_opt))
                        / (2.0 * eps_g);

                    let mut shp = scores.to_vec();
                    let mut shm = scores.to_vec();
                    shp[i] += eps_h;
                    shm[i] -= eps_h;
                    let fd_h = (eval_local_potential(&shp, ndcg_k as usize, w_opt)
                        - 2.0 * eval_local_potential(&scores, ndcg_k as usize, w_opt)
                        + eval_local_potential(&shm, ndcg_k as usize, w_opt))
                        / (eps_h * eps_h);

                    assert!(
                        (f64::from(gh[i].grad) - fd_g).abs() < 1e-6,
                        "LambdaRank grad FD mismatch k={ndcg_k} i={i}: got {}, fd={fd_g}",
                        gh[i].grad
                    );
                    // Tight 2x eigenvalue-majorized diagonal curvature => hess == 2 * d^2 Phi / ds_i^2.
                    assert!(
                        (0.5 * f64::from(gh[i].hess) - fd_h).abs() < 1e-5,
                        "LambdaRank hess FD mismatch k={ndcg_k} i={i}: 0.5*hess={}, fd_h={fd_h}",
                        0.5 * f64::from(gh[i].hess)
                    );
                }
            }
        }

        // 2. Degenerate groups (1-row, all-equal positive, all-zero, zero-weight query) emit exact
        //    (0.0, 0.0), zero NaNs!
        let deg_targets = [
            2.0_f32, // 1-row group
            3.0, 3.0, 3.0, // all-equal positive group
            0.0, 0.0, 0.0, 0.0, // all-zero relevance group
            0.0, 2.0, // zero-weight query group
            0.0, 2.0, // normal positive-weight 2-row group
        ];
        let deg_groups = [1u32, 3, 4, 2, 2];
        let deg_scores = [
            0.5_f64, 1.0, -1.0, 0.0, 2.0, -2.0, 0.0, 1.0, 0.0, 0.0, 0.0, 0.0,
        ];
        let deg_weights = [
            1.0_f32, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 0.0, 0.0, 1.0, 1.0,
        ];
        let mut deg_gh = vec![GradHess::new(99.0, 99.0); deg_targets.len()];
        compute_lambdarank_gradients(
            &deg_scores,
            &deg_targets,
            Some(&deg_weights),
            &deg_groups,
            5,
            &mut deg_gh,
            &pool1,
        )
        .unwrap();
        for (i, gh) in deg_gh.iter().enumerate() {
            assert!(gh.is_finite(), "NaN/inf at row {i}: {gh:?}");
        }
        // Rows 0..8 are degenerate groups; rows 8..10 have query weight 0.0 => all must be +0.0!
        for (i, gh) in deg_gh.iter().enumerate().take(10) {
            assert_eq!(gh.grad.to_bits(), 0.0_f32.to_bits(), "row {i} grad");
            assert_eq!(gh.hess.to_bits(), 0.0_f32.to_bits(), "row {i} hess");
        }
        // Row 10 (rel=0) positive grad, row 11 (rel=2) negative grad.
        assert!(deg_gh[10].grad > 0.0 && deg_gh[10].hess > 0.0);
        assert!(deg_gh[11].grad < 0.0 && deg_gh[11].hess > 0.0);

        // Non-uniform intra-query weights must be rejected with InvalidData (F1-1C consistency).
        let bad_intra_w = [1.0_f32, 2.0, 1.0, 1.0];
        assert!(matches!(
            validate_lambdarank_query_weights(&bad_intra_w, &[2, 2], 4),
            Err(ArborError::InvalidData {
                context: "LambdaRank::weights",
                ..
            })
        ));
        assert!(matches!(
            compute_lambdarank_gradients(
                &[0.1, 0.2, 0.3, 0.4],
                &[0.0, 1.0, 0.0, 1.0],
                Some(&bad_intra_w),
                &[2, 2],
                5,
                &mut [GradHess::default(); 4],
                &pool1
            ),
            Err(ArborError::InvalidData {
                context: "LambdaRank::weights",
                ..
            })
        ));
        assert!(matches!(
            eval_lambdarank_ndcg_loss(
                &[0.1, 0.2, 0.3, 0.4],
                &[0.0, 1.0, 0.0, 1.0],
                Some(&bad_intra_w),
                &[2, 2],
                5,
                &det,
                &pool1
            ),
            Err(ArborError::InvalidData {
                context: "LambdaRank::weights",
                ..
            })
        ));

        // All-zero relevance query yields canonical NDCG == 1.0 => eval_loss == 0.0!
        let all_zero_loss = eval_lambdarank_ndcg_loss(
            &[0.1, 0.2, 0.3],
            &[0.0, 0.0, 0.0],
            None,
            &[3],
            5,
            &det,
            &pool1,
        )
        .unwrap();
        assert_eq!(all_zero_loss, 0.0);

        // 3. Equal scores break ties strictly by local_idx ASC.
        //    Group of 3 with all scores == 0.0 and targets [0, 0, 2]:
        //    order = [0, 1, 2], so rank(0)=0, rank(1)=1, rank(2)=2.
        //    Pair (0, 2) has |D(0)-D(2)| > |D(1)-D(2)| of pair (1, 2), so g[0] > g[1] > 0!
        let tie_scores = [0.0_f64, 0.0, 0.0];
        let tie_targets = [0.0_f32, 0.0, 2.0];
        let mut tie_gh = [GradHess::default(); 3];
        compute_lambdarank_gradients(
            &tie_scores,
            &tie_targets,
            None,
            &[3],
            3,
            &mut tie_gh,
            &pool1,
        )
        .unwrap();
        assert!(tie_gh[0].grad > tie_gh[1].grad && tie_gh[1].grad > 0.0);
        assert!(tie_gh[2].grad < 0.0);

        // 4. Validation rejections.
        assert!(matches!(
            validate_lambdarank_targets_and_groups(&[0.0, 1.0], &[], 2),
            Err(ArborError::InvalidData {
                context: "LambdaRank::groups",
                ..
            })
        ));
        assert!(matches!(
            validate_lambdarank_targets_and_groups(&[0.0, 1.0], &[2, 0], 2),
            Err(ArborError::InvalidData {
                context: "LambdaRank::groups",
                ..
            })
        ));
        assert!(matches!(
            validate_lambdarank_targets_and_groups(&[0.0, 1.0], &[1, 2], 2),
            Err(ArborError::ShapeMismatch {
                context: "LambdaRank::groups",
                ..
            })
        ));
        for &bad_rel in &[-1.0_f32, 0.5, 31.0, f32::NAN] {
            assert!(validate_lambdarank_targets_and_groups(&[0.0, bad_rel], &[2], 2).is_err());
        }
        assert!(matches!(
            compute_lambdarank_gradients(
                &[0.0, 1.0],
                &[0.0, 1.0],
                None,
                &[2],
                0,
                &mut [GradHess::default(); 2],
                &pool1
            ),
            Err(ArborError::InvalidConfig {
                field: "ndcg_truncation",
                ..
            })
        ));

        // 5. 1T == NT 0-ULP determinism + repeated LambdaRankScratch reuse across iterations.
        #[cfg(not(miri))]
        let n_queries = 96usize;
        #[cfg(miri)]
        let n_queries = 10usize;
        let mut rng = Xoshiro256PlusPlus::from_seed(0x507_507);
        let mut q_groups = Vec::with_capacity(n_queries);
        let mut q_targets = Vec::new();
        let mut q_scores = Vec::new();
        let mut q_weights = Vec::new();
        for q in 0..n_queries {
            let m = match q % 5 {
                0 => 1u32,
                1 => 4,
                2 => 6,
                3 => 3,
                _ => 8,
            };
            q_groups.push(m);
            let qw = if q % 7 == 0 {
                0.0_f32
            } else {
                1.0 + (q % 3) as f32
            };
            for _ in 0..m {
                let rel = if q % 5 == 3 {
                    0.0_f32 // embedded all-zero query
                } else {
                    (rng.next_u64() % 5) as f32
                };
                q_targets.push(rel);
                q_scores.push((rng.next_f64() - 0.5) * 4.0);
                q_weights.push(qw);
            }
        }
        let n_rows = q_targets.len();
        let mut scratch1 = LambdaRankScratch::try_from_groups(&q_groups, 1).unwrap();
        let mut scratchn =
            LambdaRankScratch::try_from_groups(&q_groups, pool_n.num_threads()).unwrap();
        let mut g1 = vec![GradHess::default(); n_rows];
        let mut gn = vec![GradHess::default(); n_rows];

        // Call twice reusing the same scratch buffers to ensure clean state reset!
        for _ in 0..2 {
            compute_lambdarank_gradients_with_scratch(
                &q_scores,
                &q_targets,
                Some(&q_weights),
                &q_groups,
                5,
                &mut g1,
                &mut scratch1,
                &pool1,
            )
            .unwrap();
            compute_lambdarank_gradients_with_scratch(
                &q_scores,
                &q_targets,
                Some(&q_weights),
                &q_groups,
                5,
                &mut gn,
                &mut scratchn,
                &pool_n,
            )
            .unwrap();
            let loss1 = eval_lambdarank_ndcg_loss_with_scratch(
                &q_scores,
                &q_targets,
                Some(&q_weights),
                &q_groups,
                5,
                &det,
                &mut scratch1,
                &pool1,
            )
            .unwrap();
            let lossn = eval_lambdarank_ndcg_loss_with_scratch(
                &q_scores,
                &q_targets,
                Some(&q_weights),
                &q_groups,
                5,
                &det,
                &mut scratchn,
                &pool_n,
            )
            .unwrap();
            assert!(loss1.is_finite() && (0.0..=1.0).contains(&loss1));
            #[cfg(not(miri))]
            {
                assert_eq!(g1, gn);
                assert_eq!(loss1.to_bits(), lossn.to_bits());
            }
            #[cfg(miri)]
            {
                for (a, b) in g1.iter().zip(&gn) {
                    assert!((a.grad - b.grad).abs() <= 1e-5);
                    assert!((a.hess - b.hess).abs() <= 1e-5);
                }
                assert!((loss1 - lossn).abs() <= 1e-12);
            }
        }
    }

    // F1-1A regression: LambdaRank outer pair loop is truncated at `ndcg_truncation` (top-K).
    #[test]
    fn f1_1a_lambdarank_truncates_outer_pairs_at_ndcg_k() {
        let pool = ThreadPool::new(1).unwrap();
        // Scores strictly descending => rank r == local index r.
        let scores = [5.0_f64, 4.0, 3.0, 2.0, 1.0, 0.0];
        // Top-2 docs have relevance 2. Doc 2 and doc 5 (relevance 2, ranked >= K) only form
        // differing-relevance pairs with docs 3 and 4, which are ALSO ranked >= K.
        let targets = [2.0_f32, 2.0, 2.0, 0.0, 1.0, 2.0];
        let groups = [6u32];
        let k = 2u32;

        let mut gh_k = [GradHess::default(); 6];
        compute_lambdarank_gradients(&scores, &targets, None, &groups, k, &mut gh_k, &pool)
            .unwrap();
        for idx in [2usize, 5] {
            assert_eq!(
                gh_k[idx].grad.to_bits(),
                0.0_f32.to_bits(),
                "doc {idx} grad"
            );
            assert_eq!(
                gh_k[idx].hess.to_bits(),
                0.0_f32.to_bits(),
                "doc {idx} hess"
            );
        }
        // Docs 3 and 4 still pair with the top-K docs.
        assert!(gh_k[3].grad > 0.0 && gh_k[3].hess > 0.0);
        assert!(gh_k[4].grad > 0.0 && gh_k[4].hess > 0.0);
        assert!(gh_k[0].grad < 0.0 && gh_k[1].grad < 0.0);

        // Untruncated K = m: pairs below rank 2 now contribute, so doc 2 gets a nonzero lambda.
        let mut gh_full = [GradHess::default(); 6];
        compute_lambdarank_gradients(&scores, &targets, None, &groups, 6, &mut gh_full, &pool)
            .unwrap();
        assert!(gh_full[2].grad < 0.0 && gh_full[2].hess > 0.0);

        // Finite-difference exactness against the truncated pair potential
        // Phi(s) = sum_{r_a < K, r_b > r_a, y differ} dNDCG * ln(1 + exp(-(s_h - s_l))).
        let m = scores.len();
        let (idcg, _, _) = lambdarank_query_idcg_and_range(&targets, k as usize);
        let inv_idcg = 1.0 / idcg;
        let potential = |s: &[f64]| -> f64 {
            let mut total = 0.0_f64;
            for ra in 0..m.min(k as usize) {
                let ya = targets[ra] as u32;
                for (rb, &yb_f) in targets.iter().enumerate().skip(ra + 1) {
                    let yb = yb_f as u32;
                    if ya == yb {
                        continue;
                    }
                    let (h, l, yh, yl) = if ya > yb {
                        (ra, rb, ya, yb)
                    } else {
                        (rb, ra, yb, ya)
                    };
                    let d_ndcg = (lambdarank_gain_f64(yh) - lambdarank_gain_f64(yl))
                        * (lambdarank_discount_f64(ra) - lambdarank_discount_f64(rb)).abs()
                        * inv_idcg;
                    let ds = LAMBDARANK_SIGMA * (s[h] - s[l]);
                    let pair_loss = if ds >= 0.0 {
                        (-ds).exp().ln_1p()
                    } else {
                        -ds + ds.exp().ln_1p()
                    };
                    total += d_ndcg * pair_loss;
                }
            }
            total
        };
        let eps_g = 1e-6_f64;
        let eps_h = 2e-4_f64;
        for i in 0..m {
            let mut sp = scores;
            let mut sm = scores;
            sp[i] += eps_g;
            sm[i] -= eps_g;
            let fd_g = (potential(&sp) - potential(&sm)) / (2.0 * eps_g);
            let mut shp = scores;
            let mut shm = scores;
            shp[i] += eps_h;
            shm[i] -= eps_h;
            let fd_h =
                (potential(&shp) - 2.0 * potential(&scores) + potential(&shm)) / (eps_h * eps_h);
            assert!(
                (f64::from(gh_k[i].grad) - fd_g).abs() < 1e-6,
                "truncated grad FD mismatch i={i}: got {}, fd={fd_g}",
                gh_k[i].grad
            );
            assert!(
                (0.5 * f64::from(gh_k[i].hess) - fd_h).abs() < 1e-5,
                "truncated hess FD mismatch i={i}: 0.5*hess={}, fd={fd_h}",
                0.5 * f64::from(gh_k[i].hess)
            );
        }
    }
}
