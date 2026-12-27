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

use crate::binning::canonicalize_f64;
use crate::config::DeterminismConfig;
use crate::dataset::{check_slice_shape, validate_finite_slice_f32, validate_finite_slice_f64};
use crate::error::{ArborError, Result};
use crate::kernels::math::{
    MATH_TILE_LEN, MathBackend, exp_clamped_scaled_f64_into_resolved, exp_f64,
    exp_f64_into_resolved, exp_m1_minus_x_small_f64, exp_shifted_f64_into_resolved, ln_1p_f64,
    ln_1p_f64_into_resolved, ln_f64, ln_f64_into_resolved, sigmoid_pair_f64_into_resolved,
};
use crate::parallel::{CacheLineAligned, ThreadPool};
use crate::rng::{SplitMix64, Xoshiro256PlusPlus};
use crate::types::{FloatSlice, GradHess, GradSample};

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

/// Symmetric raw-margin clamp `[-50.0, 50.0]` for `Gamma` log-link gradients and Hessians.
pub const GAMMA_SCORE_CLAMP: f64 = 50.0;

/// Lower clamp bound for `NormalNLL` log-scale raw margin (`sigma >= exp(-15)`).
pub const NORMAL_NLL_LOG_SIGMA_MIN: f64 = -15.0;

/// Upper clamp bound for `NormalNLL` log-scale raw margin (`sigma <= exp(+15)`).
pub const NORMAL_NLL_LOG_SIGMA_MAX: f64 = 15.0;

/// Minimum unscaled location curvature floor (`1e-16`) for `NormalNLL` (`exp(-30) > 1e-16`).
pub const NORMAL_NLL_MU_HESS_FLOOR: f64 = GLM_HESS_FLOOR;

/// Minimum unscaled log-scale curvature floor (`2.0`) for `NormalNLL`: exact Gaussian log-scale
/// Fisher information `I_ss = E[2 * Z^2] = 2.0`, forming the positive-definite Fisher-observed
/// majorizing curvature `max(2 * z^2, 2.0)` with global monotone descent for all `z`.
pub const NORMAL_NLL_LOG_SIGMA_HESS_FLOOR: f64 = 2.0;

/// Constant `0.5 * ln(2 * pi)` for exact Gaussian negative log-likelihood evaluation.
pub const HALF_LN_2PI: f64 = 0.918_938_533_204_672_7;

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

/// Minimum row granularity per dynamic multiclass chunk (`AtomicUsize` work stealing).
#[cfg(not(miri))]
const MC_DYNAMIC_CHUNK_MIN_ROWS: usize = 2048;
#[cfg(miri)]
const MC_DYNAMIC_CHUNK_MIN_ROWS: usize = 16;

/// Minimum row count to dispatch parallel gradient or block-reduction epochs for transcendental
/// (`exp`/`ln_1p`) objectives.
#[cfg(not(miri))]
const PARALLEL_MIN_ROWS: usize = 4096;
#[cfg(miri)]
const PARALLEL_MIN_ROWS: usize = 32;

/// Minimum row count to dispatch parallel gradient or loss-reduction epochs for arithmetic-only
/// unit-Hessian objectives (`L2`, `L1`, `Mape`, `Huber`, `Quantile`), avoiding barrier overhead
/// when the working set already fits in L2/L3 cache.
#[cfg(not(miri))]
const PARALLEL_ARITH_MIN_ROWS: usize = 32_768;
#[cfg(miri)]
const PARALLEL_ARITH_MIN_ROWS: usize = 32;

/// Minimum query count to dispatch parallel `LambdaRank` epochs.
#[cfg(not(miri))]
const PARALLEL_MIN_QUERIES: usize = 32;
#[cfg(miri)]
const PARALLEL_MIN_QUERIES: usize = 4;

/// Minimum ranking work units (`sum_q m_q * min(m_q, work_cap)`) per worker thread before
/// waking additional workers in `parallel_ranking_gradients_with_scratch`, keeping per-worker
/// compute well above fork-join barrier latency across arbitrary thread counts.
#[cfg(not(miri))]
const PARALLEL_RANKING_WORK_PER_THREAD: u64 = 8_192;
#[cfg(miri)]
const PARALLEL_RANKING_WORK_PER_THREAD: u64 = 32;

/// Maximum safeguarded Newton-bisection iterations for `Huber` M-estimator initialization.
const HUBER_INIT_MAX_ITERS: usize = 128;

/// Overflow- and underflow-free logistic sigmoid `1 / (1 + exp(-x))` in `[0.0, 1.0]`.
#[inline]
pub fn sigmoid_f64(raw_score: f64) -> f64 {
    if raw_score >= 0.0 {
        1.0 / (1.0 + exp_f64(-raw_score))
    } else {
        let e = exp_f64(raw_score);
        e / (1.0 + e)
    }
}

/// Branch-split `(p, q) = (sigmoid(x), 1 - sigmoid(x))` preserving full 53-bit significand on
/// the minority tail `min(p, q)` even for `|x| > 40` (where `1.0 - p` would cancel to `0.0`).
#[inline]
pub fn sigmoid_pair_f64(raw_score: f64) -> (f64, f64) {
    if raw_score >= 0.0 {
        let e = exp_f64(-raw_score);
        let denom = 1.0 + e;
        (1.0 / denom, e / denom)
    } else {
        let e = exp_f64(raw_score);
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
        (1.0 - target) * raw_score + ln_1p_f64(exp_f64(-raw_score))
    } else {
        (-target) * raw_score + ln_1p_f64(exp_f64(raw_score))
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

/// Overflow-safe per-sample MAPE loss `|raw_score - target| / max(1.0, |target|)`.
#[inline]
pub fn mape_loss_sample(target: f64, raw_score: f64) -> f64 {
    let denom = target.abs().max(1.0);
    let diff = (raw_score - target).abs();
    if diff.is_finite() {
        diff / denom
    } else {
        (raw_score / denom - target / denom).abs()
    }
}

/// Unweighted `(grad, hess)` in `f64` for MAPE loss:
/// `grad = sign(raw_score - target) / max(1.0, |target|)`, `hess = 1.0`.
#[inline]
pub fn mape_grad_hess_f64(target: f64, raw_score: f64) -> (f64, f64) {
    let denom = target.abs().max(1.0);
    let grad = if raw_score > target {
        1.0 / denom
    } else if raw_score < target {
        -1.0 / denom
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
    exp_f64(f_c) - target * f_c
}

/// Unweighted `(grad, hess)` in `f64` for clamped log-link Poisson regression:
/// `grad = exp(f_c) - target`, `hess = exp(f_c).max(GLM_HESS_FLOOR)`.
#[inline]
pub fn poisson_grad_hess_f64(target: f64, raw_score: f64) -> (f64, f64) {
    let f_c = raw_score.clamp(-POISSON_SCORE_CLAMP, POISSON_SCORE_CLAMP);
    let mu = exp_f64(f_c);
    (mu - target, mu.max(GLM_HESS_FLOOR))
}

/// Per-sample clamped log-link Tweedie negative log-likelihood for `variance_power in (1.0, 2.0)`.
#[inline]
pub fn tweedie_loss_sample(target: f64, raw_score: f64, variance_power: f64) -> f64 {
    let f_c = raw_score.clamp(-TWEEDIE_SCORE_CLAMP, TWEEDIE_SCORE_CLAMP);
    let a = 1.0 - variance_power;
    let b = 2.0 - variance_power;
    -target * exp_f64(a * f_c) / a + exp_f64(b * f_c) / b
}

/// Unweighted `(grad, hess)` in `f64` for clamped log-link Tweedie regression (`1 < p < 2`):
/// `grad = -y * exp((1 - p) f_c) + exp((2 - p) f_c)`,
/// `hess = (-y * (1 - p) * exp((1 - p) f_c) + (2 - p) * exp((2 - p) f_c)).max(GLM_HESS_FLOOR)`.
#[inline]
pub fn tweedie_grad_hess_f64(target: f64, raw_score: f64, variance_power: f64) -> (f64, f64) {
    let f_c = raw_score.clamp(-TWEEDIE_SCORE_CLAMP, TWEEDIE_SCORE_CLAMP);
    let a = 1.0 - variance_power;
    let b = 2.0 - variance_power;
    let e1 = exp_f64(a * f_c);
    let e2 = exp_f64(b * f_c);
    let grad = -target * e1 + e2;
    let hess = (-target * a * e1 + b * e2).max(GLM_HESS_FLOOR);
    (grad, hess)
}

/// Per-sample clamped log-link Gamma negative log-likelihood `y * exp(-f_c) + f_c` for `y > 0.0`.
#[inline]
pub fn gamma_loss_sample(target: f64, raw_score: f64) -> f64 {
    let f_c = raw_score.clamp(-GAMMA_SCORE_CLAMP, GAMMA_SCORE_CLAMP);
    target * exp_f64(-f_c) + f_c
}

/// Evaluates Gamma unit deviance `2 * (y * exp(-f_c) - 1 - (ln(y) - f_c)) >= 0.0` from
/// precomputed `ln_y = ln_f64(target)` and `exp_neg_fc = exp_f64(-f_c)`, matching
/// [`gamma_deviance_sample`] to `0` ULPs for L1d-tiled metric evaluation.
#[inline]
pub fn gamma_deviance_from_ln_exp(target: f64, f_c: f64, ln_y: f64, exp_neg_fc: f64) -> f64 {
    let u = ln_y - f_c;
    let term = if u.abs() < 0.5 {
        exp_m1_minus_x_small_f64(u)
    } else {
        target * exp_neg_fc - 1.0 - u
    };
    (2.0 * term).max(0.0)
}

/// Per-sample clamped log-link Gamma unit deviance `2 * (y * exp(-f_c) - 1 - (ln(y) - f_c)) >= 0.0`
/// for `y > 0.0`, evaluating `exp_m1(u) - u` via a direct Taylor polynomial for `|u| < 0.5` to
/// eliminate cancellation.
#[inline]
pub fn gamma_deviance_sample(target: f64, raw_score: f64) -> f64 {
    let f_c = raw_score.clamp(-GAMMA_SCORE_CLAMP, GAMMA_SCORE_CLAMP);
    let ln_y = ln_f64(target);
    let u = ln_y - f_c;
    let term = if u.abs() < 0.5 {
        exp_m1_minus_x_small_f64(u)
    } else {
        target * exp_f64(-f_c) - 1.0 - u
    };
    (2.0 * term).max(0.0)
}

/// Unweighted `(grad, hess)` in `f64` for clamped log-link Gamma regression (`y > 0.0`):
/// `grad = 1.0 - y * exp(-f_c)`, `hess = (y * exp(-f_c)).max(GLM_HESS_FLOOR)`.
#[inline]
pub fn gamma_grad_hess_f64(target: f64, raw_score: f64) -> (f64, f64) {
    let f_c = raw_score.clamp(-GAMMA_SCORE_CLAMP, GAMMA_SCORE_CLAMP);
    let ratio = target * exp_f64(-f_c);
    (1.0 - ratio, ratio.max(GLM_HESS_FLOOR))
}

/// Per-sample clamped Gaussian negative log-likelihood
/// `0.5 * ln(2 * pi) + s_c + 0.5 * ((mu - y) * exp(-s_c))^2` with `s_c = clamp(log_sigma, -15, 15)`.
#[inline]
pub fn normal_nll_loss_sample(target: f64, mu: f64, log_sigma: f64) -> f64 {
    let s_c = log_sigma.clamp(NORMAL_NLL_LOG_SIGMA_MIN, NORMAL_NLL_LOG_SIGMA_MAX);
    let inv_sigma = exp_f64(-s_c);
    let z = (mu - target) * inv_sigma;
    HALF_LN_2PI + s_c + 0.5 * z * z
}

/// Unweighted `((g_mu, h_mu), (g_log_sigma, h_log_sigma))` in `f64` for `NormalNLL` with
/// `s_c = clamp(log_sigma, -15, 15)` and positive Hessian floors applied prior to sample weights.
#[inline]
pub fn normal_nll_grad_hess_f64(target: f64, mu: f64, log_sigma: f64) -> ((f64, f64), (f64, f64)) {
    let s_c = log_sigma.clamp(NORMAL_NLL_LOG_SIGMA_MIN, NORMAL_NLL_LOG_SIGMA_MAX);
    let inv_sigma = exp_f64(-s_c);
    let inv_var = exp_f64(-2.0 * s_c);
    let r = mu - target;
    let z = r * inv_sigma;
    let z2 = z * z;
    let g_mu = r * inv_var;
    let h_mu = inv_var.max(NORMAL_NLL_MU_HESS_FLOOR);
    let g_s = 1.0 - z2;
    let h_s = (2.0 * z2).max(NORMAL_NLL_LOG_SIGMA_HESS_FLOOR);
    ((g_mu, h_mu), (g_s, h_s))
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
            sum_non_argmax += exp_f64(s - max_score);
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
        ln_1p_f64(sum_non_argmax)
    } else {
        let f_true = row_scores[true_class];
        if f_true == max_score {
            ln_f64(z)
        } else {
            ln_f64(z) + (max_score - f_true)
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
        let e_k = exp_f64(score_k - max_score);
        (e_k / z, (z - e_k) / z)
    };
    let grad = if k == true_class { -q_k } else { p_k };
    let hess = (2.0 * p_k * q_k).max(GLM_HESS_FLOOR);
    (grad, hess)
}

/// Computes `(argmax_k, sum_non_argmax, z)` while caching `exp_buf[k] = exp_f64(s_k - max_score)`
/// for all `k != argmax_k` (`row_scores.len() <= MAX_STACK_CLASSES`), delivering `0`-ULP
/// bit-identity with [`multiclass_softmax_row_stats`] + [`multiclass_class_grad_hess_from_stats`]
/// in a single `exp` pass.
#[inline]
fn multiclass_softmax_row_stats_cached(
    row_scores: &[f64],
    exp_buf: &mut [f64; MAX_STACK_CLASSES],
) -> (usize, f64, f64) {
    debug_assert!(row_scores.len() <= MAX_STACK_CLASSES);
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
            let e_k = exp_f64(s - max_score);
            exp_buf[k] = e_k;
            sum_non_argmax += e_k;
        }
    }
    let z = 1.0 + sum_non_argmax;
    (argmax_k, sum_non_argmax, z)
}

/// Cancellation-free `(p_k, q_k)` and Böhning-majorized `(grad_k, hess_k)` for one class `k`
/// using the cached `e_k = (score_k - max_score).exp()` from [`multiclass_softmax_row_stats_cached`].
#[inline]
fn multiclass_class_grad_hess_from_cached(
    e_k: f64,
    k: usize,
    true_class: usize,
    argmax_k: usize,
    sum_non_argmax: f64,
    z: f64,
) -> (f64, f64) {
    let (p_k, q_k) = if k == argmax_k {
        (1.0 / z, sum_non_argmax / z)
    } else {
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
    validate_finite_slice_f64("scores", row_scores)?;

    if k_total <= MAX_STACK_CLASSES {
        let mut exp_buf = [0.0_f64; MAX_STACK_CLASSES];
        let (argmax_k, sum_non_argmax, z) =
            multiclass_softmax_row_stats_cached(row_scores, &mut exp_buf);
        for k in 0..k_total {
            let (g, h) = multiclass_class_grad_hess_from_cached(
                exp_buf[k],
                k,
                true_class,
                argmax_k,
                sum_non_argmax,
                z,
            );
            out_grad[k] = g;
            out_hess[k] = h;
        }
    } else {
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
    }
    Ok(())
}

/// Cancellation-free per-sample multiclass one-vs-all binary cross-entropy loss sum across all
/// `K >= 3` classes: `sum_{k=0}^{K-1} binary_logloss_sample(I(k == true_class), row_scores[k])`.
#[inline]
pub fn multiclass_ova_loss_sample(row_scores: &[f64], true_class: usize) -> f64 {
    let mut sum = 0.0_f64;
    for (k, &s) in row_scores.iter().enumerate() {
        let z = if k == true_class { 1.0 } else { 0.0 };
        sum += binary_logloss_sample(z, s);
    }
    sum
}

/// Domain separation tag (`"XENDCG01"`) for stateless per-(iteration, query) XE-NDCG PRNG seeding.
const XENDCG_SEED_DOMAIN: u64 = 0x5845_4E44_4347_3031;

/// Returns a thread-count-independent deterministic PRNG seeded strictly from
/// `(base_seed, iter_idx, query_idx)` for `0`-ULP `1T == NT` XE-NDCG gradient evaluation.
#[inline]
pub fn xendcg_query_rng(base_seed: u64, iter_idx: u64, query_idx: u64) -> Xoshiro256PlusPlus {
    let mut sm = SplitMix64::new(
        base_seed ^ XENDCG_SEED_DOMAIN ^ iter_idx.wrapping_mul(0x9E37_79B9_7F4A_7C15),
    );
    let key = sm.next_u64() ^ query_idx.wrapping_mul(0xD1B5_4A32_D192_ED03);
    Xoshiro256PlusPlus::from_seed(key)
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

/// Validates non-empty sample weights (`f32` or `f64`): exact length, finite `>= 0.0`, and
/// positive finite sum.
pub fn validate_weights_slice(weights: FloatSlice<'_>, expected_len: usize) -> Result<()> {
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
    for (idx, w) in weights.iter_f64().enumerate() {
        if !w.is_finite() || w < 0.0 {
            return Err(ArborError::InvalidFloat {
                context: "weights",
                index: idx,
                value: w,
            });
        }
        sum_w += w;
    }

    if !sum_w.is_finite() || sum_w <= 0.0 {
        return Err(ArborError::InvalidData {
            context: "weights",
            reason: format!("total sample weight must be finite and > 0.0, got {sum_w}"),
        });
    }
    Ok(())
}

/// Validates non-empty sample weights: exact length, finite `>= 0.0`, and positive finite sum.
pub fn validate_weights(weights: &[f32], expected_len: usize) -> Result<()> {
    validate_weights_slice(FloatSlice::F32(weights), expected_len)
}

/// Validates non-empty finite regression targets (`f32` or `f64`) for L2/L1/MAPE/Huber/Quantile.
pub fn validate_l2_targets_slice(targets: FloatSlice<'_>, expected_len: usize) -> Result<()> {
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

    match targets {
        FloatSlice::F32(s) => validate_finite_slice_f32("targets", s),
        FloatSlice::F64(s) => validate_finite_slice_f64("targets", s),
    }
}

/// Validates non-empty finite regression targets for L2 loss.
pub fn validate_l2_targets(targets: &[f32], expected_len: usize) -> Result<()> {
    validate_l2_targets_slice(FloatSlice::F32(targets), expected_len)
}

/// Validates non-empty binary targets (`f32` or `f64`) in `[0.0, 1.0]` for binary log-loss.
pub fn validate_binary_targets_slice(targets: FloatSlice<'_>, expected_len: usize) -> Result<()> {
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

    for (idx, y) in targets.iter_f64().enumerate() {
        if !y.is_finite() || !(0.0..=1.0).contains(&y) {
            return Err(ArborError::InvalidFloat {
                context: "targets",
                index: idx,
                value: y,
            });
        }
    }
    Ok(())
}

/// Validates non-empty binary targets in `[0.0, 1.0]` for binary log-loss.
pub fn validate_binary_targets(targets: &[f32], expected_len: usize) -> Result<()> {
    validate_binary_targets_slice(FloatSlice::F32(targets), expected_len)
}

/// Validates non-empty finite non-negative targets (`f32` or `f64`, `y_i >= 0.0`) for log-link
/// GLM objectives (`Poisson`, `Tweedie`).
pub fn validate_non_negative_targets_slice(
    targets: FloatSlice<'_>,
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

    for (idx, y) in targets.iter_f64().enumerate() {
        if !y.is_finite() {
            return Err(ArborError::InvalidFloat {
                context: "targets",
                index: idx,
                value: y,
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

/// Validates non-empty finite non-negative targets (`y_i >= 0.0`) for log-link GLM objectives
/// (`Poisson`, `Tweedie`).
pub fn validate_non_negative_targets(
    targets: &[f32],
    expected_len: usize,
    context: &'static str,
) -> Result<()> {
    validate_non_negative_targets_slice(FloatSlice::F32(targets), expected_len, context)
}

/// Validates non-empty finite strictly positive targets (`f32` or `f64`, `y_i > 0.0`) for
/// `Gamma` regression and `GammaDeviance`.
pub fn validate_strictly_positive_targets_slice(
    targets: FloatSlice<'_>,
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
    for (idx, y) in targets.iter_f64().enumerate() {
        if !y.is_finite() {
            return Err(ArborError::InvalidFloat {
                context: "targets",
                index: idx,
                value: y,
            });
        }
        if y <= 0.0 {
            return Err(ArborError::InvalidData {
                context,
                reason: format!("target at index {idx} must be > 0.0, got {y}"),
            });
        }
    }
    Ok(())
}

/// Validates strictly ascending `MultiQuantile` quantiles `alphas` in `(0.0, 1.0)`.
pub fn validate_multi_quantile_alphas(alphas: &[f64]) -> Result<()> {
    if alphas.is_empty() {
        return Err(ArborError::InvalidConfig {
            field: "alphas",
            reason: "MultiQuantile requires at least 1 quantile alpha".to_string(),
        });
    }
    let mut prev = f64::NEG_INFINITY;
    for (idx, &a) in alphas.iter().enumerate() {
        if !a.is_finite() || a <= 0.0 || a >= 1.0 {
            return Err(ArborError::InvalidConfig {
                field: "alphas",
                reason: format!("alphas[{idx}] must be finite and in (0.0, 1.0), got {a}"),
            });
        }
        if a <= prev {
            return Err(ArborError::InvalidConfig {
                field: "alphas",
                reason: format!(
                    "alphas must be strictly ascending: alphas[{}] ({prev}) >= alphas[{idx}] ({a})",
                    idx - 1
                ),
            });
        }
        prev = a;
    }
    Ok(())
}

/// Validates contiguous row-major `MultiRMSE` targets of shape `(n_rows, num_targets)` with
/// `num_targets >= 2` and all finite values.
pub fn validate_multi_rmse_targets_slice(
    targets: FloatSlice<'_>,
    n_rows: usize,
    num_targets: usize,
) -> Result<()> {
    const CTX: &str = "MultiRMSE::targets";
    if num_targets < 2 {
        return Err(ArborError::InvalidConfig {
            field: "num_targets",
            reason: format!("must be >= 2 for MultiRMSE, got {num_targets}"),
        });
    }
    if n_rows == 0 {
        return Err(ArborError::InvalidData {
            context: CTX,
            reason: "n_rows must be >= 1, got 0".to_string(),
        });
    }
    check_slice_shape("targets", targets.len(), n_rows, num_targets)?;
    match targets {
        FloatSlice::F32(s) => validate_finite_slice_f32("targets", s),
        FloatSlice::F64(s) => validate_finite_slice_f64("targets", s),
    }
}

/// Validates non-empty integer class labels (`f32` or `f64`) in `0..num_classes` (`num_classes >= 3`)
/// for `MulticlassSoftmax` and `MulticlassOva`.
pub fn validate_multiclass_targets_slice(
    targets: FloatSlice<'_>,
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
    for (idx, y64) in targets.iter_f64().enumerate() {
        if !y64.is_finite() {
            return Err(ArborError::InvalidFloat {
                context: "targets",
                index: idx,
                value: y64,
            });
        }
        if y64 < 0.0 || y64 >= k_f64 || y64.fract() != 0.0 {
            return Err(ArborError::InvalidData {
                context: "MulticlassSoftmax::targets",
                reason: format!(
                    "target at index {idx} must be an integer in 0..{num_classes}, got {y64}"
                ),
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
    validate_multiclass_targets_slice(FloatSlice::F32(targets), expected_len, num_classes)
}

/// Validates non-empty `LambdaRank` / `XeNdcg` query groups and integer relevance targets
/// (`f32` or `f64`) in `0..=30`, returning the maximum query group size.
pub fn validate_lambdarank_targets_and_groups_slice(
    targets: FloatSlice<'_>,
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
    for (idx, y64) in targets.iter_f64().enumerate() {
        if !y64.is_finite() {
            return Err(ArborError::InvalidFloat {
                context: "targets",
                index: idx,
                value: y64,
            });
        }
        if y64 < 0.0 || y64 > max_rel_f64 || y64.fract() != 0.0 {
            return Err(ArborError::InvalidData {
                context: "LambdaRank::targets",
                reason: format!(
                    "relevance target at index {idx} must be an integer in 0..={LAMBDARANK_MAX_RELEVANCE}, got {y64}"
                ),
            });
        }
    }
    Ok(max_group_len)
}

/// Validates non-empty `LambdaRank` query groups and integer relevance targets in `0..=30`,
/// returning the maximum query group size.
pub fn validate_lambdarank_targets_and_groups(
    targets: &[f32],
    groups: &[u32],
    expected_len: usize,
) -> Result<usize> {
    validate_lambdarank_targets_and_groups_slice(FloatSlice::F32(targets), groups, expected_len)
}

/// Validates non-negative finite sample weights (`f32` or `f64`) for `LambdaRank` / `XeNdcg` and
/// enforces uniform query-level weights (`canonicalize_f64(w_j) == canonicalize_f64(w_0)`).
pub fn validate_lambdarank_query_weights_slice(
    weights: FloatSlice<'_>,
    groups: &[u32],
    expected_len: usize,
) -> Result<()> {
    validate_weights_slice(weights, expected_len)?;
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
        let w0 = canonicalize_f64(weights.at_f64(offset));
        for j in 1..m {
            let wj = canonicalize_f64(weights.at_f64(offset + j));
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

/// Validates non-negative finite sample weights for `LambdaRank` and enforces uniform query-level
/// weights (`weights[start + j] == weights[start]` within every query group).
pub fn validate_lambdarank_query_weights(
    weights: &[f32],
    groups: &[u32],
    expected_len: usize,
) -> Result<()> {
    validate_lambdarank_query_weights_slice(FloatSlice::F32(weights), groups, expected_len)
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
    wave_reduce_3_with_min_rows(n, block_size, PARALLEL_MIN_ROWS, pool, block_fn, build_err)
}

fn wave_reduce_3_with_min_rows<F, E>(
    n: usize,
    block_size: usize,
    min_parallel_rows: usize,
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

    if n < min_parallel_rows || wave_width <= 1 || num_blocks <= 1 {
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
        let wave_len = (num_blocks - wave_start).min(MAX_PARALLEL_SLOTS);
        let next_block = AtomicUsize::new(0);
        let first_err = AtomicUsize::new(usize::MAX);
        let eff_threads = wave_width.min(wave_len);

        pool.broadcast_up_to(eff_threads, |_tid, _| {
            loop {
                let local_b = next_block.fetch_add(1, Ordering::Relaxed);
                if local_b >= wave_len {
                    return;
                }
                let b = wave_start + local_b;
                let start = b * block_size;
                // Blocks are claimed in strictly ascending `start` order; once `start >= first_err`,
                // no remaining block in this wave can contain an earlier invalid index.
                if start >= first_err.load(Ordering::Relaxed) {
                    return;
                }
                let end = (start + block_size).min(n);
                match block_fn(start, end) {
                    Ok(vals) => {
                        *slots[local_b].lock().unwrap_or_else(|e| e.into_inner()) = vals;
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
fn validate_non_empty_targets(context: &'static str, targets: FloatSlice<'_>) -> Result<usize> {
    if targets.is_empty() {
        return Err(ArborError::InvalidData {
            context,
            reason: "targets must be non-empty".to_string(),
        });
    }
    Ok(targets.len())
}

#[inline]
fn validate_optional_weights_len(weights: Option<FloatSlice<'_>>, expected: usize) -> Result<()> {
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

/// Returns an exact power-of-two scale factor `2^(-shift) in (0, 1]` scaling `max_val` into
/// `[1.0, 2.0)` with zero mantissa rounding when `max_val > 1.0`.
#[inline]
fn power_of_two_inv_scale(max_val: f64) -> f64 {
    if !max_val.is_finite() || max_val <= 1.0 {
        return 1.0;
    }
    let biased_exp = ((max_val.to_bits() >> 52) & 0x7ff) as i32;
    let exp = biased_exp - 1023;
    if exp <= 0 {
        return 1.0;
    }
    let shift = exp.min(1022);
    f64::from_bits(((1023 - shift) as u64) << 52)
}

/// Deterministic fixed-block wave reduction computing `(sum_wy, sum_w, min_y, max_y, max_w)`
/// over positive-weight rows (`1T == NT` `0`-ULP bit-identical, zero heap allocations).
fn wave_reduce_weighted_stats(
    targets: FloatSlice<'_>,
    weights: Option<FloatSlice<'_>>,
    block_size: usize,
    pool: &ThreadPool,
) -> Result<(f64, f64, f64, f64, f64)> {
    let n = targets.len();
    let num_blocks = n.div_ceil(block_size);
    let wave_width = pool.num_threads().min(MAX_PARALLEL_SLOTS);

    let eval_block =
        |start: usize, end: usize| -> core::result::Result<(f64, f64, f64, f64, f64), usize> {
            let mut b_wy = 0.0_f64;
            let mut b_w = 0.0_f64;
            let mut b_min = f64::INFINITY;
            let mut b_max = f64::NEG_INFINITY;
            let mut b_max_w = 0.0_f64;
            match weights {
                Some(ws) => {
                    for i in start..end {
                        let y64 = targets.at_f64(i);
                        let w64 = ws.at_f64(i);
                        if !y64.is_finite() || !w64.is_finite() || w64 < 0.0 {
                            return Err(i);
                        }
                        if w64 > 0.0 {
                            b_wy += w64 * y64;
                            b_w += w64;
                            if y64 < b_min {
                                b_min = y64;
                            }
                            if y64 > b_max {
                                b_max = y64;
                            }
                            if w64 > b_max_w {
                                b_max_w = w64;
                            }
                        }
                    }
                }
                None => {
                    for i in start..end {
                        let y64 = targets.at_f64(i);
                        if !y64.is_finite() {
                            return Err(i);
                        }
                        b_wy += y64;
                        if y64 < b_min {
                            b_min = y64;
                        }
                        if y64 > b_max {
                            b_max = y64;
                        }
                    }
                    b_w = (end - start) as f64;
                    b_max_w = 1.0;
                }
            }
            Ok((b_wy, b_w, b_min, b_max, b_max_w))
        };

    let build_err = |bad_idx: usize| {
        let y = targets.at_f64(bad_idx);
        if !y.is_finite() {
            ArborError::InvalidFloat {
                context: "targets",
                index: bad_idx,
                value: y,
            }
        } else {
            let w = weights.map_or(1.0, |ws| ws.at_f64(bad_idx));
            ArborError::InvalidFloat {
                context: "weights",
                index: bad_idx,
                value: w,
            }
        }
    };

    if n < PARALLEL_MIN_ROWS || wave_width <= 1 || num_blocks <= 1 {
        let mut acc_wy = 0.0_f64;
        let mut acc_w = 0.0_f64;
        let mut acc_min = f64::INFINITY;
        let mut acc_max = f64::NEG_INFINITY;
        let mut acc_max_w = 0.0_f64;
        for b in 0..num_blocks {
            let start = b * block_size;
            let end = (start + block_size).min(n);
            match eval_block(start, end) {
                Ok((wy, w, lo, hi, mw)) => {
                    acc_wy += wy;
                    acc_w += w;
                    if lo < acc_min {
                        acc_min = lo;
                    }
                    if hi > acc_max {
                        acc_max = hi;
                    }
                    if mw > acc_max_w {
                        acc_max_w = mw;
                    }
                }
                Err(bad_idx) => return Err(build_err(bad_idx)),
            }
        }
        return Ok((acc_wy, acc_w, acc_min, acc_max, acc_max_w));
    }

    type StatsSlot = CacheLineAligned<Mutex<(f64, f64, f64, f64, f64)>>;
    let slots: [StatsSlot; MAX_PARALLEL_SLOTS] = [const {
        CacheLineAligned::new(Mutex::new((
            0.0,
            0.0,
            f64::INFINITY,
            f64::NEG_INFINITY,
            0.0,
        )))
    }; MAX_PARALLEL_SLOTS];

    let mut acc_wy = 0.0_f64;
    let mut acc_w = 0.0_f64;
    let mut acc_min = f64::INFINITY;
    let mut acc_max = f64::NEG_INFINITY;
    let mut acc_max_w = 0.0_f64;

    let mut wave_start = 0usize;
    while wave_start < num_blocks {
        let wave_len = (num_blocks - wave_start).min(wave_width);
        let first_err = AtomicUsize::new(usize::MAX);

        pool.broadcast_up_to(wave_len, |tid, _| {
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
            let (wy, w, lo, hi, mw) = *slot.lock().unwrap_or_else(|e| e.into_inner());
            acc_wy += wy;
            acc_w += w;
            if lo < acc_min {
                acc_min = lo;
            }
            if hi > acc_max {
                acc_max = hi;
            }
            if mw > acc_max_w {
                acc_max_w = mw;
            }
        }

        wave_start += wave_len;
    }

    Ok((acc_wy, acc_w, acc_min, acc_max, acc_max_w))
}

/// Computes the shift-invariant, outlier-safe, overflow-guarded weighted mean of `targets`
/// using fixed-block deterministic reduction (`1T == NT` `0`-ULP bit-identical).
///
/// - On constant targets (`min_y == max_y`), returns `canonicalize_f64(min_y)` directly.
/// - On offset-dominated clusters (`1e13 + noise`), applies a Sterbenz-exact midpoint anchor `c`
///   so `y_i - c` suffers `0`-ULP cancellation before accumulating across blocks.
/// - On zero-crossing / wide-spread targets, finishes in 1 pass matching `sum(w_i * y_i) / sum(w_i)`
///   to `0` ULPs, with power-of-two rescaling fallback if `sum(w_i * y_i)` overflows `f64::MAX`.
pub fn weighted_mean_f64_deterministic(
    targets: FloatSlice<'_>,
    weights: Option<FloatSlice<'_>>,
    block_size: usize,
    pool: &ThreadPool,
) -> Result<f64> {
    const CTX: &str = "weighted_mean_f64_deterministic";
    if block_size == 0 {
        return Err(ArborError::InvalidConfig {
            field: "deterministic_row_block_size",
            reason: "must be >= 1, got 0".to_string(),
        });
    }
    let n = validate_non_empty_targets(CTX, targets)?;
    validate_optional_weights_len(weights, n)?;

    let (sum_wy, sum_w, min_y, max_y, max_w) =
        wave_reduce_weighted_stats(targets, weights, block_size, pool)?;

    if !sum_w.is_finite() || sum_w <= 0.0 {
        return Err(ArborError::InvalidData {
            context: "weights",
            reason: format!("total sample weight must be finite and > 0.0, got {sum_w}"),
        });
    }
    if min_y == max_y {
        return Ok(canonicalize_f64(min_y));
    }

    weighted_mean_from_stats(
        CTX, targets, weights, block_size, pool, sum_wy, sum_w, min_y, max_y, max_w,
    )
}

#[allow(clippy::too_many_arguments)]
fn weighted_mean_from_stats(
    context: &'static str,
    targets: FloatSlice<'_>,
    weights: Option<FloatSlice<'_>>,
    block_size: usize,
    pool: &ThreadPool,
    sum_wy: f64,
    sum_w: f64,
    min_y: f64,
    max_y: f64,
    max_w: f64,
) -> Result<f64> {
    let n = targets.len();
    let max_abs_y = min_y.abs().max(max_y.abs());
    let span = max_y - min_y;
    let is_offset_dominated =
        (min_y > 0.0 || max_y < 0.0) && span.is_finite() && span < 0.25 * max_abs_y;

    let mean = if is_offset_dominated {
        let c = (0.5 * min_y + 0.5 * max_y).clamp(min_y, max_y);
        let prod_bound = max_w * span;
        let inv_w_scale = if !prod_bound.is_finite() || prod_bound > 1e300 {
            power_of_two_inv_scale(max_w)
        } else {
            1.0
        };
        let (sum_wd, sum_ws, _) = wave_reduce_3(
            n,
            block_size,
            pool,
            |start, end| {
                let mut b_wd = 0.0_f64;
                let mut b_ws = 0.0_f64;
                match weights {
                    Some(ws) => {
                        for i in start..end {
                            let w64 = ws.at_f64(i);
                            if w64 > 0.0 {
                                let ws_i = w64 * inv_w_scale;
                                b_wd += ws_i * (targets.at_f64(i) - c);
                                b_ws += ws_i;
                            }
                        }
                    }
                    None => {
                        for i in start..end {
                            b_wd += targets.at_f64(i) - c;
                        }
                        b_ws = (end - start) as f64;
                    }
                }
                Ok((b_wd, b_ws, 0.0))
            },
            |idx| ArborError::InvalidData {
                context,
                reason: format!("unexpected validation error at index {idx}"),
            },
        )?;
        (c + sum_wd / sum_ws).clamp(min_y, max_y)
    } else if sum_wy.is_finite() {
        (sum_wy / sum_w).clamp(min_y, max_y)
    } else {
        let inv_w_scale = power_of_two_inv_scale(max_w);
        let inv_y_scale = power_of_two_inv_scale(max_abs_y);
        let (sum_wy_s, sum_ws, _) = wave_reduce_3(
            n,
            block_size,
            pool,
            |start, end| {
                let mut b_wy = 0.0_f64;
                let mut b_ws = 0.0_f64;
                match weights {
                    Some(ws) => {
                        for i in start..end {
                            let w64 = ws.at_f64(i);
                            if w64 > 0.0 {
                                let ws_i = w64 * inv_w_scale;
                                b_wy += ws_i * (targets.at_f64(i) * inv_y_scale);
                                b_ws += ws_i;
                            }
                        }
                    }
                    None => {
                        for i in start..end {
                            b_wy += targets.at_f64(i) * inv_y_scale;
                        }
                        b_ws = (end - start) as f64;
                    }
                }
                Ok((b_wy, b_ws, 0.0))
            },
            |idx| ArborError::InvalidData {
                context,
                reason: format!("unexpected validation error at index {idx}"),
            },
        )?;
        ((sum_wy_s / sum_ws) / inv_y_scale).clamp(min_y, max_y)
    };

    if !mean.is_finite() {
        return Err(ArborError::InvalidData {
            context,
            reason: format!("computed weighted mean is non-finite: {mean}"),
        });
    }
    Ok(canonicalize_f64(mean))
}

/// Computes the weighted mean initial score for L2 regression from `FloatSlice` (`f32` or `f64`)
/// targets and optional weights (`1T == NT` bit-identical, shift-invariant).
pub fn l2_init_score_slice(
    targets: FloatSlice<'_>,
    weights: Option<FloatSlice<'_>>,
    determinism: &DeterminismConfig,
    pool: &ThreadPool,
) -> Result<f64> {
    determinism.validate()?;
    let n = validate_non_empty_targets("l2_init_score", targets)?;
    validate_optional_weights_len(weights, n)?;
    weighted_mean_f64_deterministic(
        targets,
        weights,
        determinism.deterministic_row_block_size,
        pool,
    )
}

/// Computes the weighted mean initial score `sum(w_i * y_i) / sum(w_i)` for L2 regression
/// using fixed-block deterministic reduction (`1T == NT` bit-identical).
pub fn l2_init_score(
    targets: &[f32],
    weights: Option<&[f32]>,
    determinism: &DeterminismConfig,
    pool: &ThreadPool,
) -> Result<f64> {
    l2_init_score_slice(
        FloatSlice::F32(targets),
        weights.map(FloatSlice::F32),
        determinism,
        pool,
    )
}

/// Computes the clamped log-odds initial score `ln(p_c / q_c)` for binary log-loss from
/// `FloatSlice` (`f32` or `f64`) targets and optional weights (`1T == NT` bit-identical).
pub fn binary_logloss_init_score_slice(
    targets: FloatSlice<'_>,
    weights: Option<FloatSlice<'_>>,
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
                        let y64 = targets.at_f64(i);
                        let w64 = ws.at_f64(i);
                        if !y64.is_finite()
                            || !(0.0..=1.0).contains(&y64)
                            || !w64.is_finite()
                            || w64 < 0.0
                        {
                            return Err(i);
                        }
                        b_wy += w64 * y64;
                        b_w1my += w64 * (1.0 - y64);
                        b_w += w64;
                    }
                }
                None => {
                    for i in start..end {
                        let y64 = targets.at_f64(i);
                        if !y64.is_finite() || !(0.0..=1.0).contains(&y64) {
                            return Err(i);
                        }
                        b_wy += y64;
                        b_w1my += 1.0 - y64;
                    }
                    b_w = (end - start) as f64;
                }
            }
            Ok((b_wy, b_w1my, b_w))
        },
        |bad_idx| {
            let y = targets.at_f64(bad_idx);
            if !y.is_finite() || !(0.0..=1.0).contains(&y) {
                ArborError::InvalidFloat {
                    context: "targets",
                    index: bad_idx,
                    value: y,
                }
            } else {
                let w = weights.map_or(1.0, |ws| ws.at_f64(bad_idx));
                ArborError::InvalidFloat {
                    context: "weights",
                    index: bad_idx,
                    value: w,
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
    let init = ln_f64(p_c / q_c);
    if !init.is_finite() {
        return Err(ArborError::InvalidData {
            context: "binary_logloss_init_score",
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
    binary_logloss_init_score_slice(
        FloatSlice::F32(targets),
        weights.map(FloatSlice::F32),
        determinism,
        pool,
    )
}

#[inline]
fn scalar_grad_hess_sample<G: GradSample>(
    kind: GradObjective,
    score: f64,
    target: f64,
    weight: Option<f64>,
) -> Option<(G, f64)> {
    if !kind.is_valid_target(target) || !score.is_finite() {
        return None;
    }
    match weight {
        Some(w64) => {
            if !w64.is_finite() || w64 < 0.0 {
                return None;
            }
            if w64 == 0.0 {
                return Some((G::default(), 0.0));
            }
            let (raw_g, raw_h) = kind.raw_grad_hess_f64(target, score);
            let g64 = raw_g * w64;
            let h64 = if kind.has_unit_hess() {
                w64
            } else {
                raw_h * w64
            };
            let gh = G::from_f64_checked(g64, h64)?;
            Some((gh, w64))
        }
        None => {
            let (raw_g, raw_h) = kind.raw_grad_hess_f64(target, score);
            let h64 = if kind.has_unit_hess() { 1.0 } else { raw_h };
            let gh = G::from_f64_checked(raw_g, h64)?;
            Some((gh, 1.0))
        }
    }
}

fn diagnose_gradient_error(
    kind: GradObjective,
    context: &'static str,
    scores: &[f64],
    targets: FloatSlice<'_>,
    weights: Option<FloatSlice<'_>>,
    idx: usize,
) -> ArborError {
    let y = targets.at_f64(idx);
    if !y.is_finite() {
        return ArborError::InvalidFloat {
            context: "targets",
            index: idx,
            value: y,
        };
    }
    if !kind.is_valid_target(y) {
        return match kind {
            GradObjective::BinaryLogLoss => ArborError::InvalidFloat {
                context: "targets",
                index: idx,
                value: y,
            },
            GradObjective::Poisson => ArborError::InvalidData {
                context: "Poisson::targets",
                reason: format!("target at index {idx} must be >= 0.0, got {y}"),
            },
            GradObjective::Tweedie { .. } => ArborError::InvalidData {
                context: "Tweedie::targets",
                reason: format!("target at index {idx} must be >= 0.0, got {y}"),
            },
            GradObjective::Gamma => ArborError::InvalidData {
                context: "Gamma::targets",
                reason: format!("target at index {idx} must be > 0.0, got {y}"),
            },
            _ => ArborError::InvalidFloat {
                context: "targets",
                index: idx,
                value: y,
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
        let w = ws.at_f64(idx);
        if !w.is_finite() || w < 0.0 {
            return ArborError::InvalidFloat {
                context: "weights",
                index: idx,
                value: w,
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
    Mape,
    Huber { delta: f64 },
    Quantile { alpha: f64 },
    Poisson,
    Tweedie { variance_power: f64 },
    Gamma,
    BinaryLogLoss,
}

impl GradObjective {
    #[inline]
    const fn context(self) -> &'static str {
        match self {
            Self::L2 => "compute_l2_gradients",
            Self::L1 => "compute_l1_gradients",
            Self::Mape => "compute_mape_gradients",
            Self::Huber { .. } => "compute_huber_gradients",
            Self::Quantile { .. } => "compute_quantile_gradients",
            Self::Poisson => "compute_poisson_gradients",
            Self::Tweedie { .. } => "compute_tweedie_gradients",
            Self::Gamma => "compute_gamma_gradients",
            Self::BinaryLogLoss => "compute_binary_logloss_gradients",
        }
    }

    #[inline]
    const fn eval_context(self) -> &'static str {
        match self {
            Self::L2 => "eval_l2_mse",
            Self::L1 => "eval_l1_mae",
            Self::Mape => "eval_mape_loss",
            Self::Huber { .. } => "eval_huber_loss",
            Self::Quantile { .. } => "eval_quantile_loss",
            Self::Poisson => "eval_poisson_loss",
            Self::Tweedie { .. } => "eval_tweedie_loss",
            Self::Gamma => "eval_gamma_loss",
            Self::BinaryLogLoss => "eval_binary_logloss_raw",
        }
    }

    #[inline]
    const fn has_unit_hess(self) -> bool {
        matches!(
            self,
            Self::L2 | Self::L1 | Self::Mape | Self::Huber { .. } | Self::Quantile { .. }
        )
    }

    #[inline]
    fn is_valid_target(self, target: f64) -> bool {
        if !target.is_finite() {
            return false;
        }
        match self {
            Self::L2 | Self::L1 | Self::Mape | Self::Huber { .. } | Self::Quantile { .. } => true,
            Self::Poisson | Self::Tweedie { .. } => target >= 0.0,
            Self::Gamma => target > 0.0,
            Self::BinaryLogLoss => (0.0..=1.0).contains(&target),
        }
    }

    #[inline]
    fn raw_grad_hess_f64(self, target: f64, score: f64) -> (f64, f64) {
        match self {
            Self::L2 => (score - target, 1.0),
            Self::L1 => l1_grad_hess_f64(target, score),
            Self::Mape => mape_grad_hess_f64(target, score),
            Self::Huber { delta } => huber_grad_hess_f64(target, score, delta),
            Self::Quantile { alpha } => quantile_grad_hess_f64(target, score, alpha),
            Self::Poisson => poisson_grad_hess_f64(target, score),
            Self::Tweedie { variance_power } => {
                tweedie_grad_hess_f64(target, score, variance_power)
            }
            Self::Gamma => gamma_grad_hess_f64(target, score),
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
            Self::Mape => mape_loss_sample(target, score),
            Self::Huber { delta } => huber_loss_sample(target, score, delta),
            Self::Quantile { alpha } => quantile_loss_sample(target, score, alpha),
            Self::Poisson => poisson_loss_sample(target, score),
            Self::Tweedie { variance_power } => tweedie_loss_sample(target, score, variance_power),
            Self::Gamma => gamma_loss_sample(target, score),
            Self::BinaryLogLoss => binary_logloss_sample(target, score),
        }
    }

    #[inline]
    fn eval_sample<G: GradSample>(
        self,
        score: f64,
        target: f64,
        weight: Option<f64>,
    ) -> Option<(G, f64)> {
        scalar_grad_hess_sample(self, score, target, weight)
    }
}

/// Trait abstracting `f32`/`f64` target and weight slices for monomorphized inner loops.
trait ScalarFloat: Copy + Sync {
    fn to_f64(self) -> f64;
}

impl ScalarFloat for f32 {
    #[inline(always)]
    fn to_f64(self) -> f64 {
        f64::from(self)
    }
}

impl ScalarFloat for f64 {
    #[inline(always)]
    fn to_f64(self) -> f64 {
        self
    }
}

/// Evaluates an L1d-tiled unweighted Poisson gradient chunk `[start .. start + dst_chunk.len())`
/// with tile-level constant-score fast check and SIMD `exp_clamped_scaled_f64_into` (`0` heap allocs).
#[inline]
fn eval_poisson_grad_chunk_unweighted<G: GradSample, Y: ScalarFloat>(
    scores: &[f64],
    targets: &[Y],
    start: usize,
    dst_chunk: &mut [G],
) -> core::result::Result<(), usize> {
    let backend = MathBackend::Auto.resolve().unwrap_or(MathBackend::Scalar);
    let mut mu_tile = [0.0_f64; MATH_TILE_LEN];
    let mut off = 0usize;
    let total = dst_chunk.len();
    while off < total {
        let m = (total - off).min(MATH_TILE_LEN);
        let tile_start = start + off;
        let tile_scores = &scores[tile_start..tile_start + m];
        let tile_dst = &mut dst_chunk[off..off + m];

        let f0 = tile_scores[0];
        let f0_bits = f0.to_bits();
        if f0.is_finite() && tile_scores[1..].iter().all(|&f| f.to_bits() == f0_bits) {
            let mu = exp_f64(f0.clamp(-POISSON_SCORE_CLAMP, POISSON_SCORE_CLAMP));
            let hess = mu.max(GLM_HESS_FLOOR);
            for (j, dst) in tile_dst.iter_mut().enumerate() {
                let idx = tile_start + j;
                let y64 = targets[idx].to_f64();
                if !y64.is_finite() || y64 < 0.0 {
                    return Err(idx);
                }
                let Some(gh) = G::from_f64_checked(mu - y64, hess) else {
                    return Err(idx);
                };
                *dst = gh;
            }
        } else {
            exp_clamped_scaled_f64_into_resolved(
                tile_scores,
                -POISSON_SCORE_CLAMP,
                POISSON_SCORE_CLAMP,
                1.0,
                &mut mu_tile[..m],
                backend,
            );
            for (j, dst) in tile_dst.iter_mut().enumerate() {
                let idx = tile_start + j;
                let y64 = targets[idx].to_f64();
                let f = tile_scores[j];
                if !y64.is_finite() || y64 < 0.0 || !f.is_finite() {
                    return Err(idx);
                }
                let mu = mu_tile[j];
                let Some(gh) = G::from_f64_checked(mu - y64, mu.max(GLM_HESS_FLOOR)) else {
                    return Err(idx);
                };
                *dst = gh;
            }
        }
        off += m;
    }
    Ok(())
}

/// Evaluates an L1d-tiled weighted Poisson gradient chunk `[start .. start + dst_chunk.len())`
/// returning the chunk's sample weight sum (`0` heap allocs).
#[inline]
fn eval_poisson_grad_chunk_weighted<G: GradSample, Y: ScalarFloat, W: ScalarFloat>(
    scores: &[f64],
    targets: &[Y],
    weights: &[W],
    start: usize,
    dst_chunk: &mut [G],
) -> core::result::Result<f64, usize> {
    let backend = MathBackend::Auto.resolve().unwrap_or(MathBackend::Scalar);
    let mut mu_tile = [0.0_f64; MATH_TILE_LEN];
    let mut local_w = 0.0_f64;
    let mut off = 0usize;
    let total = dst_chunk.len();
    while off < total {
        let m = (total - off).min(MATH_TILE_LEN);
        let tile_start = start + off;
        let tile_scores = &scores[tile_start..tile_start + m];
        let tile_dst = &mut dst_chunk[off..off + m];

        let f0 = tile_scores[0];
        let f0_bits = f0.to_bits();
        if f0.is_finite() && tile_scores[1..].iter().all(|&f| f.to_bits() == f0_bits) {
            let mu = exp_f64(f0.clamp(-POISSON_SCORE_CLAMP, POISSON_SCORE_CLAMP));
            let hess = mu.max(GLM_HESS_FLOOR);
            for (j, dst) in tile_dst.iter_mut().enumerate() {
                let idx = tile_start + j;
                let y64 = targets[idx].to_f64();
                let w64 = weights[idx].to_f64();
                if !y64.is_finite() || y64 < 0.0 || !w64.is_finite() || w64 < 0.0 {
                    return Err(idx);
                }
                if w64 == 0.0 {
                    *dst = G::default();
                    continue;
                }
                let Some(gh) = G::from_f64_checked((mu - y64) * w64, hess * w64) else {
                    return Err(idx);
                };
                *dst = gh;
                local_w += w64;
            }
        } else {
            exp_clamped_scaled_f64_into_resolved(
                tile_scores,
                -POISSON_SCORE_CLAMP,
                POISSON_SCORE_CLAMP,
                1.0,
                &mut mu_tile[..m],
                backend,
            );
            for (j, dst) in tile_dst.iter_mut().enumerate() {
                let idx = tile_start + j;
                let y64 = targets[idx].to_f64();
                let f = tile_scores[j];
                let w64 = weights[idx].to_f64();
                if !y64.is_finite() || y64 < 0.0 || !f.is_finite() || !w64.is_finite() || w64 < 0.0
                {
                    return Err(idx);
                }
                if w64 == 0.0 {
                    *dst = G::default();
                    continue;
                }
                let mu = mu_tile[j];
                let Some(gh) = G::from_f64_checked((mu - y64) * w64, mu.max(GLM_HESS_FLOOR) * w64)
                else {
                    return Err(idx);
                };
                *dst = gh;
                local_w += w64;
            }
        }
        off += m;
    }
    Ok(local_w)
}

/// Evaluates an L1d-tiled Gamma gradient chunk (`0` heap allocs, `0`-ULP parity).
#[inline]
fn eval_gamma_grad_chunk<G: GradSample, Y: ScalarFloat>(
    scores: &[f64],
    targets: &[Y],
    weights: Option<FloatSlice<'_>>,
    start: usize,
    dst_chunk: &mut [G],
) -> core::result::Result<f64, usize> {
    let backend = MathBackend::Auto.resolve().unwrap_or(MathBackend::Scalar);
    let mut exp_tile = [0.0_f64; MATH_TILE_LEN];
    let mut local_w = 0.0_f64;
    let mut off = 0usize;
    let total = dst_chunk.len();
    while off < total {
        let m = (total - off).min(MATH_TILE_LEN);
        let tile_start = start + off;
        let tile_scores = &scores[tile_start..tile_start + m];
        let tile_dst = &mut dst_chunk[off..off + m];

        exp_clamped_scaled_f64_into_resolved(
            tile_scores,
            -GAMMA_SCORE_CLAMP,
            GAMMA_SCORE_CLAMP,
            -1.0,
            &mut exp_tile[..m],
            backend,
        );
        for (j, dst) in tile_dst.iter_mut().enumerate() {
            let idx = tile_start + j;
            let y64 = targets[idx].to_f64();
            let f = tile_scores[j];
            if !y64.is_finite() || y64 <= 0.0 || !f.is_finite() {
                return Err(idx);
            }
            let w64 = match weights {
                Some(ws) => {
                    let w = ws.at_f64(idx);
                    if !w.is_finite() || w < 0.0 {
                        return Err(idx);
                    }
                    if w == 0.0 {
                        *dst = G::default();
                        continue;
                    }
                    w
                }
                None => 1.0,
            };
            let ratio = y64 * exp_tile[j];
            let raw_g = 1.0 - ratio;
            let raw_h = ratio.max(GLM_HESS_FLOOR);
            let Some(gh) = G::from_f64_checked(raw_g * w64, raw_h * w64) else {
                return Err(idx);
            };
            *dst = gh;
            local_w += w64;
        }
        off += m;
    }
    Ok(local_w)
}

/// Evaluates an L1d-tiled Tweedie gradient chunk (`0` heap allocs, `0`-ULP parity).
#[inline]
fn eval_tweedie_grad_chunk<G: GradSample, Y: ScalarFloat>(
    variance_power: f64,
    scores: &[f64],
    targets: &[Y],
    weights: Option<FloatSlice<'_>>,
    start: usize,
    dst_chunk: &mut [G],
) -> core::result::Result<f64, usize> {
    let backend = MathBackend::Auto.resolve().unwrap_or(MathBackend::Scalar);
    let a = 1.0 - variance_power;
    let b = 2.0 - variance_power;
    let mut e1_tile = [0.0_f64; MATH_TILE_LEN];
    let mut e2_tile = [0.0_f64; MATH_TILE_LEN];
    let mut local_w = 0.0_f64;
    let mut off = 0usize;
    let total = dst_chunk.len();
    while off < total {
        let m = (total - off).min(MATH_TILE_LEN);
        let tile_start = start + off;
        let tile_scores = &scores[tile_start..tile_start + m];
        let tile_dst = &mut dst_chunk[off..off + m];

        exp_clamped_scaled_f64_into_resolved(
            tile_scores,
            -TWEEDIE_SCORE_CLAMP,
            TWEEDIE_SCORE_CLAMP,
            a,
            &mut e1_tile[..m],
            backend,
        );
        exp_clamped_scaled_f64_into_resolved(
            tile_scores,
            -TWEEDIE_SCORE_CLAMP,
            TWEEDIE_SCORE_CLAMP,
            b,
            &mut e2_tile[..m],
            backend,
        );
        for (j, dst) in tile_dst.iter_mut().enumerate() {
            let idx = tile_start + j;
            let y64 = targets[idx].to_f64();
            let f = tile_scores[j];
            if !y64.is_finite() || y64 < 0.0 || !f.is_finite() {
                return Err(idx);
            }
            let w64 = match weights {
                Some(ws) => {
                    let w = ws.at_f64(idx);
                    if !w.is_finite() || w < 0.0 {
                        return Err(idx);
                    }
                    if w == 0.0 {
                        *dst = G::default();
                        continue;
                    }
                    w
                }
                None => 1.0,
            };
            let e1 = e1_tile[j];
            let e2 = e2_tile[j];
            let raw_g = -y64 * e1 + e2;
            let raw_h = (-y64 * a * e1 + b * e2).max(GLM_HESS_FLOOR);
            let Some(gh) = G::from_f64_checked(raw_g * w64, raw_h * w64) else {
                return Err(idx);
            };
            *dst = gh;
            local_w += w64;
        }
        off += m;
    }
    Ok(local_w)
}

/// Evaluates an L1d-tiled BinaryLogLoss gradient chunk via `sigmoid_pair_f64_into` (`0` heap allocs).
#[inline]
fn eval_binary_grad_chunk<G: GradSample, Y: ScalarFloat>(
    scores: &[f64],
    targets: &[Y],
    weights: Option<FloatSlice<'_>>,
    start: usize,
    dst_chunk: &mut [G],
) -> core::result::Result<f64, usize> {
    let backend = MathBackend::Auto.resolve().unwrap_or(MathBackend::Scalar);
    let mut p_tile = [0.0_f64; MATH_TILE_LEN];
    let mut q_tile = [0.0_f64; MATH_TILE_LEN];
    let mut local_w = 0.0_f64;
    let mut off = 0usize;
    let total = dst_chunk.len();
    while off < total {
        let m = (total - off).min(MATH_TILE_LEN);
        let tile_start = start + off;
        let tile_scores = &scores[tile_start..tile_start + m];
        let tile_dst = &mut dst_chunk[off..off + m];

        sigmoid_pair_f64_into_resolved(tile_scores, &mut p_tile[..m], &mut q_tile[..m], backend);
        for (j, dst) in tile_dst.iter_mut().enumerate() {
            let idx = tile_start + j;
            let y64 = targets[idx].to_f64();
            let f = tile_scores[j];
            if !y64.is_finite() || !(0.0..=1.0).contains(&y64) || !f.is_finite() {
                return Err(idx);
            }
            let w64 = match weights {
                Some(ws) => {
                    let w = ws.at_f64(idx);
                    if !w.is_finite() || w < 0.0 {
                        return Err(idx);
                    }
                    if w == 0.0 {
                        *dst = G::default();
                        continue;
                    }
                    w
                }
                None => 1.0,
            };
            let p = p_tile[j];
            let q = q_tile[j];
            let raw_g = (1.0 - y64) * p - y64 * q;
            let raw_h = (p * q).max(BINARY_LOGLOSS_HESS_FLOOR);
            let Some(gh) = G::from_f64_checked(raw_g * w64, raw_h * w64) else {
                return Err(idx);
            };
            *dst = gh;
            local_w += w64;
        }
        off += m;
    }
    Ok(local_w)
}

#[inline]
fn eval_grad_chunk_typed<G: GradSample, Y: ScalarFloat>(
    kind: GradObjective,
    scores: &[f64],
    targets: &[Y],
    weights: Option<FloatSlice<'_>>,
    start: usize,
    dst_chunk: &mut [G],
) -> core::result::Result<f64, usize> {
    match kind {
        GradObjective::Poisson => {
            return match weights {
                None => {
                    eval_poisson_grad_chunk_unweighted(scores, targets, start, dst_chunk)?;
                    Ok(dst_chunk.len() as f64)
                }
                Some(FloatSlice::F32(ws)) => {
                    eval_poisson_grad_chunk_weighted(scores, targets, ws, start, dst_chunk)
                }
                Some(FloatSlice::F64(ws)) => {
                    eval_poisson_grad_chunk_weighted(scores, targets, ws, start, dst_chunk)
                }
            };
        }
        GradObjective::Gamma => {
            return eval_gamma_grad_chunk(scores, targets, weights, start, dst_chunk);
        }
        GradObjective::Tweedie { variance_power } => {
            return eval_tweedie_grad_chunk(
                variance_power,
                scores,
                targets,
                weights,
                start,
                dst_chunk,
            );
        }
        GradObjective::BinaryLogLoss => {
            return eval_binary_grad_chunk(scores, targets, weights, start, dst_chunk);
        }
        _ => {}
    }

    match weights {
        None => {
            for (local_i, dst) in dst_chunk.iter_mut().enumerate() {
                let idx = start + local_i;
                let Some((gh, _)) = kind.eval_sample(scores[idx], targets[idx].to_f64(), None)
                else {
                    return Err(idx);
                };
                *dst = gh;
            }
            Ok(dst_chunk.len() as f64)
        }
        Some(FloatSlice::F32(ws)) => {
            let mut local_w = 0.0_f64;
            for (local_i, dst) in dst_chunk.iter_mut().enumerate() {
                let idx = start + local_i;
                let Some((gh, w64)) =
                    kind.eval_sample(scores[idx], targets[idx].to_f64(), Some(f64::from(ws[idx])))
                else {
                    return Err(idx);
                };
                *dst = gh;
                local_w += w64;
            }
            Ok(local_w)
        }
        Some(FloatSlice::F64(ws)) => {
            let mut local_w = 0.0_f64;
            for (local_i, dst) in dst_chunk.iter_mut().enumerate() {
                let idx = start + local_i;
                let Some((gh, w64)) =
                    kind.eval_sample(scores[idx], targets[idx].to_f64(), Some(ws[idx]))
                else {
                    return Err(idx);
                };
                *dst = gh;
                local_w += w64;
            }
            Ok(local_w)
        }
    }
}

#[inline]
fn eval_grad_chunk<G: GradSample>(
    kind: GradObjective,
    scores: &[f64],
    targets: FloatSlice<'_>,
    weights: Option<FloatSlice<'_>>,
    start: usize,
    dst_chunk: &mut [G],
) -> core::result::Result<f64, usize> {
    match targets {
        FloatSlice::F32(ts) => eval_grad_chunk_typed(kind, scores, ts, weights, start, dst_chunk),
        FloatSlice::F64(ts) => eval_grad_chunk_typed(kind, scores, ts, weights, start, dst_chunk),
    }
}

/// Evaluates an L1d-tiled unweighted Poisson loss block `[start .. end)` (`0` heap allocs).
#[inline]
fn eval_poisson_loss_block_unweighted<Y: ScalarFloat>(
    scores: &[f64],
    targets: &[Y],
    start: usize,
    end: usize,
) -> core::result::Result<(f64, f64, f64), usize> {
    let backend = MathBackend::Auto.resolve().unwrap_or(MathBackend::Scalar);
    let mut mu_tile = [0.0_f64; MATH_TILE_LEN];
    let mut b_loss = 0.0_f64;
    let mut tile_start = start;
    while tile_start < end {
        let m = (end - tile_start).min(MATH_TILE_LEN);
        let tile_scores = &scores[tile_start..tile_start + m];
        let f0 = tile_scores[0];
        let f0_bits = f0.to_bits();
        if f0.is_finite() && tile_scores[1..].iter().all(|&f| f.to_bits() == f0_bits) {
            let f_c = f0.clamp(-POISSON_SCORE_CLAMP, POISSON_SCORE_CLAMP);
            let mu = exp_f64(f_c);
            for j in 0..m {
                let i = tile_start + j;
                let y64 = targets[i].to_f64();
                if !y64.is_finite() || y64 < 0.0 {
                    return Err(i);
                }
                b_loss += mu - y64 * f_c;
            }
        } else {
            exp_clamped_scaled_f64_into_resolved(
                tile_scores,
                -POISSON_SCORE_CLAMP,
                POISSON_SCORE_CLAMP,
                1.0,
                &mut mu_tile[..m],
                backend,
            );
            for (j, &f) in tile_scores.iter().enumerate() {
                let i = tile_start + j;
                let y64 = targets[i].to_f64();
                if !y64.is_finite() || y64 < 0.0 || !f.is_finite() {
                    return Err(i);
                }
                let f_c = f.clamp(-POISSON_SCORE_CLAMP, POISSON_SCORE_CLAMP);
                b_loss += mu_tile[j] - y64 * f_c;
            }
        }
        tile_start += m;
    }
    Ok((b_loss, (end - start) as f64, 0.0))
}

/// Evaluates an L1d-tiled weighted Poisson loss block `[start .. end)` (`0` heap allocs).
#[inline]
fn eval_poisson_loss_block_weighted<Y: ScalarFloat, W: ScalarFloat>(
    scores: &[f64],
    targets: &[Y],
    weights: &[W],
    start: usize,
    end: usize,
) -> core::result::Result<(f64, f64, f64), usize> {
    let backend = MathBackend::Auto.resolve().unwrap_or(MathBackend::Scalar);
    let mut mu_tile = [0.0_f64; MATH_TILE_LEN];
    let mut b_loss = 0.0_f64;
    let mut b_w = 0.0_f64;
    let mut tile_start = start;
    while tile_start < end {
        let m = (end - tile_start).min(MATH_TILE_LEN);
        let tile_scores = &scores[tile_start..tile_start + m];
        let f0 = tile_scores[0];
        let f0_bits = f0.to_bits();
        if f0.is_finite() && tile_scores[1..].iter().all(|&f| f.to_bits() == f0_bits) {
            let f_c = f0.clamp(-POISSON_SCORE_CLAMP, POISSON_SCORE_CLAMP);
            let mu = exp_f64(f_c);
            for j in 0..m {
                let i = tile_start + j;
                let y64 = targets[i].to_f64();
                let w64 = weights[i].to_f64();
                if !y64.is_finite() || y64 < 0.0 || !w64.is_finite() || w64 < 0.0 {
                    return Err(i);
                }
                if w64 > 0.0 {
                    b_loss += w64 * (mu - y64 * f_c);
                    b_w += w64;
                }
            }
        } else {
            exp_clamped_scaled_f64_into_resolved(
                tile_scores,
                -POISSON_SCORE_CLAMP,
                POISSON_SCORE_CLAMP,
                1.0,
                &mut mu_tile[..m],
                backend,
            );
            for (j, &f) in tile_scores.iter().enumerate() {
                let i = tile_start + j;
                let y64 = targets[i].to_f64();
                let w64 = weights[i].to_f64();
                if !y64.is_finite() || y64 < 0.0 || !f.is_finite() || !w64.is_finite() || w64 < 0.0
                {
                    return Err(i);
                }
                if w64 > 0.0 {
                    let f_c = f.clamp(-POISSON_SCORE_CLAMP, POISSON_SCORE_CLAMP);
                    b_loss += w64 * (mu_tile[j] - y64 * f_c);
                    b_w += w64;
                }
            }
        }
        tile_start += m;
    }
    Ok((b_loss, b_w, 0.0))
}

/// Evaluates an L1d-tiled Gamma loss block `[start .. end)` (`0` heap allocs).
#[inline]
fn eval_gamma_loss_block<Y: ScalarFloat>(
    scores: &[f64],
    targets: &[Y],
    weights: Option<FloatSlice<'_>>,
    start: usize,
    end: usize,
) -> core::result::Result<(f64, f64, f64), usize> {
    let backend = MathBackend::Auto.resolve().unwrap_or(MathBackend::Scalar);
    let mut exp_tile = [0.0_f64; MATH_TILE_LEN];
    let mut b_loss = 0.0_f64;
    let mut b_w = 0.0_f64;
    let mut tile_start = start;
    while tile_start < end {
        let m = (end - tile_start).min(MATH_TILE_LEN);
        let tile_scores = &scores[tile_start..tile_start + m];
        exp_clamped_scaled_f64_into_resolved(
            tile_scores,
            -GAMMA_SCORE_CLAMP,
            GAMMA_SCORE_CLAMP,
            -1.0,
            &mut exp_tile[..m],
            backend,
        );
        for (j, &f) in tile_scores.iter().enumerate() {
            let i = tile_start + j;
            let y64 = targets[i].to_f64();
            if !y64.is_finite() || y64 <= 0.0 || !f.is_finite() {
                return Err(i);
            }
            let w64 = match weights {
                Some(ws) => {
                    let w = ws.at_f64(i);
                    if !w.is_finite() || w < 0.0 {
                        return Err(i);
                    }
                    w
                }
                None => 1.0,
            };
            if w64 > 0.0 {
                let f_c = f.clamp(-GAMMA_SCORE_CLAMP, GAMMA_SCORE_CLAMP);
                b_loss += w64 * (y64 * exp_tile[j] + f_c);
                b_w += w64;
            }
        }
        tile_start += m;
    }
    Ok((b_loss, b_w, 0.0))
}

/// Evaluates an L1d-tiled Tweedie loss block `[start .. end)` (`0` heap allocs).
#[inline]
fn eval_tweedie_loss_block<Y: ScalarFloat>(
    variance_power: f64,
    scores: &[f64],
    targets: &[Y],
    weights: Option<FloatSlice<'_>>,
    start: usize,
    end: usize,
) -> core::result::Result<(f64, f64, f64), usize> {
    let backend = MathBackend::Auto.resolve().unwrap_or(MathBackend::Scalar);
    let a = 1.0 - variance_power;
    let b = 2.0 - variance_power;
    let mut e1_tile = [0.0_f64; MATH_TILE_LEN];
    let mut e2_tile = [0.0_f64; MATH_TILE_LEN];
    let mut b_loss = 0.0_f64;
    let mut b_w = 0.0_f64;
    let mut tile_start = start;
    while tile_start < end {
        let m = (end - tile_start).min(MATH_TILE_LEN);
        let tile_scores = &scores[tile_start..tile_start + m];
        exp_clamped_scaled_f64_into_resolved(
            tile_scores,
            -TWEEDIE_SCORE_CLAMP,
            TWEEDIE_SCORE_CLAMP,
            a,
            &mut e1_tile[..m],
            backend,
        );
        exp_clamped_scaled_f64_into_resolved(
            tile_scores,
            -TWEEDIE_SCORE_CLAMP,
            TWEEDIE_SCORE_CLAMP,
            b,
            &mut e2_tile[..m],
            backend,
        );
        for (j, &f) in tile_scores.iter().enumerate() {
            let i = tile_start + j;
            let y64 = targets[i].to_f64();
            if !y64.is_finite() || y64 < 0.0 || !f.is_finite() {
                return Err(i);
            }
            let w64 = match weights {
                Some(ws) => {
                    let w = ws.at_f64(i);
                    if !w.is_finite() || w < 0.0 {
                        return Err(i);
                    }
                    w
                }
                None => 1.0,
            };
            if w64 > 0.0 {
                b_loss += w64 * (-y64 * e1_tile[j] / a + e2_tile[j] / b);
                b_w += w64;
            }
        }
        tile_start += m;
    }
    Ok((b_loss, b_w, 0.0))
}

/// Evaluates an L1d-tiled BinaryLogLoss block `[start .. end)` (`0` heap allocs, `0`-ULP parity).
#[inline]
fn eval_binary_loss_block<Y: ScalarFloat>(
    scores: &[f64],
    targets: &[Y],
    weights: Option<FloatSlice<'_>>,
    start: usize,
    end: usize,
) -> core::result::Result<(f64, f64, f64), usize> {
    let backend = MathBackend::Auto.resolve().unwrap_or(MathBackend::Scalar);
    let mut neg_abs_tile = [0.0_f64; MATH_TILE_LEN];
    let mut exp_tile = [0.0_f64; MATH_TILE_LEN];
    let mut ln1p_tile = [0.0_f64; MATH_TILE_LEN];
    let mut b_loss = 0.0_f64;
    let mut b_w = 0.0_f64;
    let mut tile_start = start;
    while tile_start < end {
        let m = (end - tile_start).min(MATH_TILE_LEN);
        let tile_scores = &scores[tile_start..tile_start + m];
        for (j, &f) in tile_scores.iter().enumerate() {
            neg_abs_tile[j] = f64::from_bits(f.to_bits() | 0x8000_0000_0000_0000);
        }
        exp_f64_into_resolved(&neg_abs_tile[..m], &mut exp_tile[..m], backend);
        ln_1p_f64_into_resolved(&exp_tile[..m], &mut ln1p_tile[..m], backend);
        for (j, &f) in tile_scores.iter().enumerate() {
            let i = tile_start + j;
            let y64 = targets[i].to_f64();
            if !y64.is_finite() || !(0.0..=1.0).contains(&y64) || !f.is_finite() {
                return Err(i);
            }
            let w64 = match weights {
                Some(ws) => {
                    let w = ws.at_f64(i);
                    if !w.is_finite() || w < 0.0 {
                        return Err(i);
                    }
                    w
                }
                None => 1.0,
            };
            if w64 > 0.0 {
                let sample = if f >= 0.0 {
                    (1.0 - y64) * f + ln1p_tile[j]
                } else {
                    (-y64) * f + ln1p_tile[j]
                };
                b_loss += w64 * sample;
                b_w += w64;
            }
        }
        tile_start += m;
    }
    Ok((b_loss, b_w, 0.0))
}

#[inline]
fn eval_scalar_loss_block_typed<Y: ScalarFloat>(
    kind: GradObjective,
    scores: &[f64],
    targets: &[Y],
    weights: Option<FloatSlice<'_>>,
    start: usize,
    end: usize,
) -> core::result::Result<(f64, f64, f64), usize> {
    match kind {
        GradObjective::Poisson => {
            return match weights {
                None => eval_poisson_loss_block_unweighted(scores, targets, start, end),
                Some(FloatSlice::F32(ws)) => {
                    eval_poisson_loss_block_weighted(scores, targets, ws, start, end)
                }
                Some(FloatSlice::F64(ws)) => {
                    eval_poisson_loss_block_weighted(scores, targets, ws, start, end)
                }
            };
        }
        GradObjective::Gamma => {
            return eval_gamma_loss_block(scores, targets, weights, start, end);
        }
        GradObjective::Tweedie { variance_power } => {
            return eval_tweedie_loss_block(variance_power, scores, targets, weights, start, end);
        }
        GradObjective::BinaryLogLoss => {
            return eval_binary_loss_block(scores, targets, weights, start, end);
        }
        _ => {}
    }

    let mut b_loss = 0.0_f64;
    let mut b_w = 0.0_f64;
    match weights {
        Some(FloatSlice::F32(ws)) => {
            for (offset, &f) in scores[start..end].iter().enumerate() {
                let i = start + offset;
                let y64 = targets[i].to_f64();
                let w64 = f64::from(ws[i]);
                if !kind.is_valid_target(y64) || !f.is_finite() || !w64.is_finite() || w64 < 0.0 {
                    return Err(i);
                }
                if w64 > 0.0 {
                    b_loss += w64 * kind.sample_loss(y64, f);
                    b_w += w64;
                }
            }
        }
        Some(FloatSlice::F64(ws)) => {
            for (offset, &f) in scores[start..end].iter().enumerate() {
                let i = start + offset;
                let y64 = targets[i].to_f64();
                let w64 = ws[i];
                if !kind.is_valid_target(y64) || !f.is_finite() || !w64.is_finite() || w64 < 0.0 {
                    return Err(i);
                }
                if w64 > 0.0 {
                    b_loss += w64 * kind.sample_loss(y64, f);
                    b_w += w64;
                }
            }
        }
        None => {
            for (offset, &f) in scores[start..end].iter().enumerate() {
                let i = start + offset;
                let y64 = targets[i].to_f64();
                if !kind.is_valid_target(y64) || !f.is_finite() {
                    return Err(i);
                }
                b_loss += kind.sample_loss(y64, f);
            }
            b_w = (end - start) as f64;
        }
    }
    Ok((b_loss, b_w, 0.0))
}

/// Cache-line-aligned per-worker mutable gradient output chunk.
type GradChunkSlot<'a, G> = CacheLineAligned<Mutex<Option<(usize, &'a mut [G])>>>;

fn parallel_compute_gradients<G: GradSample>(
    kind: GradObjective,
    scores: &[f64],
    targets: FloatSlice<'_>,
    weights: Option<FloatSlice<'_>>,
    out_gh: &mut [G],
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

    let min_rows = if kind.has_unit_hess() {
        PARALLEL_ARITH_MIN_ROWS
    } else {
        PARALLEL_MIN_ROWS
    };
    let parts = if n < min_rows || pool.num_threads() <= 1 {
        1
    } else {
        pool.num_threads()
            .saturating_mul(2)
            .min(n / (min_rows / 2).max(1))
            .clamp(1, MAX_PARALLEL_SLOTS)
    };

    if parts <= 1 {
        let sum_w = match eval_grad_chunk(kind, scores, targets, weights, 0, out_gh) {
            Ok(w) => w,
            Err(bad_idx) => {
                return Err(diagnose_gradient_error(
                    kind, context, scores, targets, weights, bad_idx,
                ));
            }
        };
        if weights.is_some() && (!sum_w.is_finite() || sum_w <= 0.0) {
            return Err(ArborError::InvalidData {
                context: "weights",
                reason: format!("total sample weight must be finite and > 0.0, got {sum_w}"),
            });
        }
        return Ok(());
    }

    let slots: [GradChunkSlot<'_, G>; MAX_PARALLEL_SLOTS] =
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

    let next_chunk = AtomicUsize::new(0);
    let first_err = AtomicUsize::new(usize::MAX);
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
            if start >= first_err.load(Ordering::Relaxed) {
                return;
            }
            match eval_grad_chunk(kind, scores, targets, weights, start, dst_chunk) {
                Ok(local_w) => {
                    *weight_sums[cid].lock().unwrap_or_else(|e| e.into_inner()) = local_w;
                }
                Err(bad_idx) => {
                    first_err.fetch_min(bad_idx, Ordering::Relaxed);
                    return;
                }
            }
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
    targets: FloatSlice<'_>,
    weights: Option<FloatSlice<'_>>,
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

    let min_parallel_rows = if kind.has_unit_hess() {
        PARALLEL_ARITH_MIN_ROWS
    } else {
        PARALLEL_MIN_ROWS
    };
    let (sum_loss, sum_w, _) = wave_reduce_3_with_min_rows(
        n,
        determinism.deterministic_row_block_size,
        min_parallel_rows,
        pool,
        |start, end| match targets {
            FloatSlice::F32(ts) => {
                eval_scalar_loss_block_typed(kind, scores, ts, weights, start, end)
            }
            FloatSlice::F64(ts) => {
                eval_scalar_loss_block_typed(kind, scores, ts, weights, start, end)
            }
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

/// Computes sample-level L2 gradients into `&mut [G]` (`GradHess` or `GradHessF64`) from
/// `FloatSlice` (`f32` or `f64`) targets/weights with zero heap allocations.
pub fn compute_l2_gradients_slice<G: GradSample>(
    scores: &[f64],
    targets: FloatSlice<'_>,
    weights: Option<FloatSlice<'_>>,
    out_gh: &mut [G],
    pool: &ThreadPool,
) -> Result<()> {
    parallel_compute_gradients(GradObjective::L2, scores, targets, weights, out_gh, pool)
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
    compute_l2_gradients_slice(
        scores,
        FloatSlice::F32(targets),
        weights.map(FloatSlice::F32),
        out_gh,
        pool,
    )
}

/// Computes sample-level L1 subgradients into `&mut [G]` (`GradHess` or `GradHessF64`) from
/// `FloatSlice` (`f32` or `f64`) targets/weights with zero heap allocations.
pub fn compute_l1_gradients_slice<G: GradSample>(
    scores: &[f64],
    targets: FloatSlice<'_>,
    weights: Option<FloatSlice<'_>>,
    out_gh: &mut [G],
    pool: &ThreadPool,
) -> Result<()> {
    parallel_compute_gradients(GradObjective::L1, scores, targets, weights, out_gh, pool)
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
    compute_l1_gradients_slice(
        scores,
        FloatSlice::F32(targets),
        weights.map(FloatSlice::F32),
        out_gh,
        pool,
    )
}

/// Computes sample-level MAPE subgradients `g_i = (sign(f_i - y_i) / max(1.0, |y_i|)) * w_i` and
/// unit curvature Hessians `h_i = w_i` into `&mut [G]` (`GradHess` or `GradHessF64`) with zero
/// heap allocations.
pub fn compute_mape_gradients<G: GradSample>(
    scores: &[f64],
    targets: FloatSlice<'_>,
    weights: Option<FloatSlice<'_>>,
    out_gh: &mut [G],
    pool: &ThreadPool,
) -> Result<()> {
    parallel_compute_gradients(GradObjective::Mape, scores, targets, weights, out_gh, pool)
}

/// Computes sample-level Huber gradients into `&mut [G]` (`GradHess` or `GradHessF64`) from
/// `FloatSlice` (`f32` or `f64`) targets/weights with zero heap allocations.
pub fn compute_huber_gradients_slice<G: GradSample>(
    scores: &[f64],
    targets: FloatSlice<'_>,
    weights: Option<FloatSlice<'_>>,
    delta: f64,
    out_gh: &mut [G],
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
    compute_huber_gradients_slice(
        scores,
        FloatSlice::F32(targets),
        weights.map(FloatSlice::F32),
        delta,
        out_gh,
        pool,
    )
}

/// Computes sample-level quantile (pinball) subgradients into `&mut [G]` (`GradHess` or
/// `GradHessF64`) from `FloatSlice` (`f32` or `f64`) targets/weights with zero heap allocations.
pub fn compute_quantile_gradients_slice<G: GradSample>(
    scores: &[f64],
    targets: FloatSlice<'_>,
    weights: Option<FloatSlice<'_>>,
    alpha: f64,
    out_gh: &mut [G],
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
    compute_quantile_gradients_slice(
        scores,
        FloatSlice::F32(targets),
        weights.map(FloatSlice::F32),
        alpha,
        out_gh,
        pool,
    )
}

/// Computes sample-level clamped log-link Poisson gradients into `&mut [G]` (`GradHess` or
/// `GradHessF64`) from `FloatSlice` (`f32` or `f64`) targets/weights with zero heap allocations.
pub fn compute_poisson_gradients_slice<G: GradSample>(
    scores: &[f64],
    targets: FloatSlice<'_>,
    weights: Option<FloatSlice<'_>>,
    out_gh: &mut [G],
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

/// Computes sample-level clamped log-link Poisson gradients and floored Hessians
/// (`w_i == 0.0 => (0.0, 0.0)`) with zero heap allocations.
pub fn compute_poisson_gradients(
    scores: &[f64],
    targets: &[f32],
    weights: Option<&[f32]>,
    out_gh: &mut [GradHess],
    pool: &ThreadPool,
) -> Result<()> {
    compute_poisson_gradients_slice(
        scores,
        FloatSlice::F32(targets),
        weights.map(FloatSlice::F32),
        out_gh,
        pool,
    )
}

/// Computes sample-level clamped log-link Tweedie gradients into `&mut [G]` (`GradHess` or
/// `GradHessF64`) from `FloatSlice` (`f32` or `f64`) targets/weights with zero heap allocations.
pub fn compute_tweedie_gradients_slice<G: GradSample>(
    scores: &[f64],
    targets: FloatSlice<'_>,
    weights: Option<FloatSlice<'_>>,
    variance_power: f64,
    out_gh: &mut [G],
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
    compute_tweedie_gradients_slice(
        scores,
        FloatSlice::F32(targets),
        weights.map(FloatSlice::F32),
        variance_power,
        out_gh,
        pool,
    )
}

/// Computes sample-level binary log-loss gradients into `&mut [G]` (`GradHess` or `GradHessF64`)
/// from `FloatSlice` (`f32` or `f64`) targets/weights with zero heap allocations.
pub fn compute_binary_logloss_gradients_slice<G: GradSample>(
    scores: &[f64],
    targets: FloatSlice<'_>,
    weights: Option<FloatSlice<'_>>,
    out_gh: &mut [G],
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
    compute_binary_logloss_gradients_slice(
        scores,
        FloatSlice::F32(targets),
        weights.map(FloatSlice::F32),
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
    let mut uniform_scaled: Option<f64> = None;
    let mut is_uniform_scaled = params.reg_alpha == 0.0 && params.reg_lambda == 0.0;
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
            if is_uniform_scaled {
                match uniform_scaled {
                    None => uniform_scaled = Some(scaled),
                    Some(u) if u != scaled => is_uniform_scaled = false,
                    _ => {}
                }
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

    // Exact `0`-ULP `O(kept)` selection fast path when unregularized (`reg_alpha == 0.0`,
    // `reg_lambda == 0.0`) and all positive effective weights share an exact normal power-of-two
    // step `c` (e.g. unweighted `Quantile` `c = 1.0` and `L1` `c = 2.0`), where every partial sum
    // `m * c` (`1 <= m <= kept < 2^52`) is exact in IEEE-754 `f64` regardless of duplicate coalescing.
    if is_uniform_scaled
        && (kept as u64) <= (1u64 << 52)
        && let Some(c) = uniform_scaled
        && c >= f64::MIN_POSITIVE
        && (c.to_bits() & 0x000f_ffff_ffff_ffff) == 0
    {
        let tie_tol = 1e-12 * threshold;
        if 2.0 * tie_tol < c {
            let q = (threshold / c).floor();
            let m_base = if q <= 1.0 {
                1usize
            } else if q >= kept as f64 {
                kept
            } else {
                q as usize
            };
            let c0 = m_base.saturating_sub(1).max(1);
            let c1 = m_base.min(kept);
            let c2 = m_base.saturating_add(1).min(kept);
            let mut m = kept;
            for cand in [c0, c1, c2] {
                let s = (cand as f64) * c;
                if (s - threshold).abs() <= tie_tol || s >= threshold {
                    m = cand;
                    break;
                }
            }
            let idx = m - 1;
            pairs[..kept].select_nth_unstable_by(idx, |a, b| a.0.total_cmp(&b.0));
            let x_k = pairs[idx].0;
            let s_m = (m as f64) * c;
            let w_star = if (s_m - threshold).abs() <= tie_tol && idx + 1 < kept {
                let mut x_next = pairs[idx + 1].0;
                for &(x, _) in &pairs[idx + 2..kept] {
                    if x.total_cmp(&x_next).is_lt() {
                        x_next = x;
                    }
                }
                if x_next == x_k {
                    x_k
                } else {
                    (1.0 - params.alpha) * x_k + params.alpha * x_next
                }
            } else {
                x_k
            };
            let out = finalize_renewed_leaf_weight(w_star, &params);
            if !out.is_finite() {
                return Err(ArborError::InvalidData {
                    context: CTX,
                    reason: format!("computed renewed leaf weight is non-finite: {out}"),
                });
            }
            return Ok(out);
        }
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
/// from `FloatSlice` (`f32` or `f64`) targets/weights (`1T == NT` `0`-ULP deterministic).
pub fn l1_init_score_slice(
    targets: FloatSlice<'_>,
    weights: Option<FloatSlice<'_>>,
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

/// Computes the exact scale-invariant weighted median initial score for `L1` regression
/// (`1T == NT` `0`-ULP deterministic).
pub fn l1_init_score(
    targets: &[f32],
    weights: Option<&[f32]>,
    determinism: &DeterminismConfig,
    pool: &ThreadPool,
) -> Result<f64> {
    l1_init_score_slice(
        FloatSlice::F32(targets),
        weights.map(FloatSlice::F32),
        determinism,
        pool,
    )
}

/// Computes the exact scale-invariant weighted `alpha`-quantile initial score for `Quantile`
/// regression from `FloatSlice` (`f32` or `f64`) targets/weights (`1T == NT` `0`-ULP deterministic).
pub fn quantile_init_score_slice(
    targets: FloatSlice<'_>,
    weights: Option<FloatSlice<'_>>,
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

/// Computes the exact scale-invariant weighted `alpha`-quantile initial score for `Quantile`
/// regression (`1T == NT` `0`-ULP deterministic).
pub fn quantile_init_score(
    targets: &[f32],
    weights: Option<&[f32]>,
    alpha: f64,
    determinism: &DeterminismConfig,
    pool: &ThreadPool,
) -> Result<f64> {
    quantile_init_score_slice(
        FloatSlice::F32(targets),
        weights.map(FloatSlice::F32),
        alpha,
        determinism,
        pool,
    )
}

/// Computes the exact weighted median initial score for `MAPE` regression with effective weights
/// `w_i / max(1.0, |y_i|)` (`1T == NT` `0`-ULP deterministic).
pub fn mape_init_score(
    targets: FloatSlice<'_>,
    weights: Option<FloatSlice<'_>>,
    determinism: &DeterminismConfig,
    _pool: &ThreadPool,
) -> Result<f64> {
    const CTX: &str = "mape_init_score";
    determinism.validate()?;
    let n = validate_non_empty_targets(CTX, targets)?;
    validate_optional_weights_len(weights, n)?;

    let mut pairs = Vec::with_capacity(n);
    let mut sum_w = 0.0_f64;
    let mut sum_eff_w = 0.0_f64;
    match weights {
        Some(ws) => {
            for i in 0..n {
                let y = targets.at_f64(i);
                if !y.is_finite() {
                    return Err(ArborError::InvalidFloat {
                        context: "targets",
                        index: i,
                        value: y,
                    });
                }
                let w = ws.at_f64(i);
                if !w.is_finite() || w < 0.0 {
                    return Err(ArborError::InvalidFloat {
                        context: "weights",
                        index: i,
                        value: w,
                    });
                }
                if w > 0.0 {
                    sum_w += w;
                    let w_eff = w / y.abs().max(1.0);
                    if w_eff > 0.0 {
                        sum_eff_w += w_eff;
                        pairs.push((y, w_eff));
                    }
                }
            }
        }
        None => {
            for i in 0..n {
                let y = targets.at_f64(i);
                if !y.is_finite() {
                    return Err(ArborError::InvalidFloat {
                        context: "targets",
                        index: i,
                        value: y,
                    });
                }
                let w_eff = 1.0 / y.abs().max(1.0);
                if w_eff > 0.0 {
                    sum_eff_w += w_eff;
                    pairs.push((y, w_eff));
                }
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
    if !sum_eff_w.is_finite() || sum_eff_w <= 0.0 || pairs.is_empty() {
        return Err(ArborError::InvalidData {
            context: CTX,
            reason: format!(
                "total effective MAPE weight must be finite and > 0.0, got {sum_eff_w}"
            ),
        });
    }

    let active_count = pairs.len();
    solve_regularized_weighted_quantile_in_place(
        &mut pairs,
        active_count,
        QuantileRenewalParams::unregularized(2.0, 0.5),
    )
}

fn quantile_init_score_impl(
    targets: FloatSlice<'_>,
    weights: Option<FloatSlice<'_>>,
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
                let y = targets.at_f64(i);
                if !y.is_finite() {
                    return Err(ArborError::InvalidFloat {
                        context: "targets",
                        index: i,
                        value: y,
                    });
                }
                let w = ws.at_f64(i);
                if !w.is_finite() || w < 0.0 {
                    return Err(ArborError::InvalidFloat {
                        context: "weights",
                        index: i,
                        value: w,
                    });
                }
                if w > 0.0 {
                    sum_w += w;
                    pairs.push((y, w));
                }
            }
        }
        None => {
            for i in 0..n {
                let y = targets.at_f64(i);
                if !y.is_finite() {
                    return Err(ArborError::InvalidFloat {
                        context: "targets",
                        index: i,
                        value: y,
                    });
                }
                pairs.push((y, 1.0));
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

/// Computes the outlier-robust Huber M-estimator initial score solving
/// `sum_i w_i * clamp(mu - y_i, -delta, +delta) = 0` from `FloatSlice` (`f32` or `f64`)
/// targets/weights via safeguarded Newton-bisection over fixed-block deterministic reductions
/// (zero heap allocations, `1T == NT` `0`-ULP bit-identical, scale-relative bracket tolerance).
pub fn huber_init_score_slice(
    targets: FloatSlice<'_>,
    weights: Option<FloatSlice<'_>>,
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
    let (sum_wy, sum_w, min_y, max_y, max_w) =
        wave_reduce_weighted_stats(targets, weights, block_size, pool)?;

    if !sum_w.is_finite() || sum_w <= 0.0 {
        return Err(ArborError::InvalidData {
            context: "weights",
            reason: format!("total sample weight must be finite and > 0.0, got {sum_w}"),
        });
    }
    if min_y == max_y {
        return Ok(canonicalize_f64(min_y));
    }

    let mut a = min_y;
    let mut b = max_y;
    let mean_guess = weighted_mean_from_stats(
        CTX, targets, weights, block_size, pool, sum_wy, sum_w, min_y, max_y, max_w,
    )
    .unwrap_or(a + 0.5 * (b - a));
    let mut mu = if mean_guess.is_finite() {
        mean_guess.clamp(a, b)
    } else {
        a + 0.5 * (b - a)
    };

    let grad_tol = (1e-12 * delta) * sum_w;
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
                            let w64 = ws.at_f64(i);
                            if w64 > 0.0 {
                                let d = mu - targets.at_f64(i);
                                b_f += w64 * d.clamp(-delta, delta);
                                if d.abs() <= delta {
                                    b_fp += w64;
                                }
                            }
                        }
                    }
                    None => {
                        for i in start..end {
                            let d = mu - targets.at_f64(i);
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

        if !f_val.is_finite() {
            return Err(ArborError::InvalidData {
                context: CTX,
                reason: format!("non-finite Huber gradient during initialization: {f_val}"),
            });
        }
        if f_val.abs() <= grad_tol {
            return Ok(canonicalize_f64(mu));
        }
        if f_val > 0.0 {
            b = mu;
        } else {
            a = mu;
        }

        let scale = a.abs().max(b.abs());
        let bracket_tol = (8.0 * f64::EPSILON * scale).max(f64::MIN_POSITIVE);
        let mid = a + 0.5 * (b - a);
        if b - a <= bracket_tol || mid <= a || mid >= b {
            return Ok(canonicalize_f64(mid));
        }

        let next_mu = if fp_val > 0.0 && fp_val.is_finite() {
            let cand = mu - f_val / fp_val;
            if cand > a && cand < b { cand } else { mid }
        } else {
            mid
        };
        mu = next_mu;
    }

    if !mu.is_finite() {
        return Err(ArborError::InvalidData {
            context: CTX,
            reason: format!("computed Huber initial score is non-finite: {mu}"),
        });
    }
    Ok(canonicalize_f64(mu))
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
    huber_init_score_slice(
        FloatSlice::F32(targets),
        weights.map(FloatSlice::F32),
        delta,
        determinism,
        pool,
    )
}

fn log_link_init_score_slice(
    targets: FloatSlice<'_>,
    weights: Option<FloatSlice<'_>>,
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
                        let y64 = targets.at_f64(i);
                        let w64 = ws.at_f64(i);
                        if !y64.is_finite() || y64 < 0.0 || !w64.is_finite() || w64 < 0.0 {
                            return Err(i);
                        }
                        if w64 > 0.0 {
                            b_wy += w64 * y64;
                            b_w += w64;
                        }
                    }
                }
                None => {
                    for i in start..end {
                        let y64 = targets.at_f64(i);
                        if !y64.is_finite() || y64 < 0.0 {
                            return Err(i);
                        }
                        b_wy += y64;
                    }
                    b_w = (end - start) as f64;
                }
            }
            Ok((b_wy, b_w, 0.0))
        },
        |bad_idx| {
            let y = targets.at_f64(bad_idx);
            if !y.is_finite() {
                ArborError::InvalidFloat {
                    context: "targets",
                    index: bad_idx,
                    value: y,
                }
            } else if y < 0.0 {
                ArborError::InvalidData {
                    context: target_ctx,
                    reason: format!("target at index {bad_idx} must be >= 0.0, got {y}"),
                }
            } else {
                let w = weights.map_or(1.0, |ws| ws.at_f64(bad_idx));
                ArborError::InvalidFloat {
                    context: "weights",
                    index: bad_idx,
                    value: w,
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
    let init = ln_f64(mean_y);
    if !init.is_finite() {
        return Err(ArborError::InvalidData {
            context: fn_ctx,
            reason: format!("computed initial score is non-finite: {init}"),
        });
    }
    Ok(init)
}

/// Computes the closed-form log-link initial score `ln(sum(w_i * y_i) / sum(w_i))` for `Poisson`
/// regression from `FloatSlice` (`f32` or `f64`) targets/weights (`1T == NT` `0`-ULP bit-identical).
pub fn poisson_init_score_slice(
    targets: FloatSlice<'_>,
    weights: Option<FloatSlice<'_>>,
    determinism: &DeterminismConfig,
    pool: &ThreadPool,
) -> Result<f64> {
    log_link_init_score_slice(
        targets,
        weights,
        determinism,
        pool,
        "Poisson::targets",
        "poisson_init_score",
    )
}

/// Computes the closed-form log-link initial score `ln(sum(w_i * y_i) / sum(w_i))` for `Poisson`
/// regression using fixed-block deterministic reduction (`1T == NT` `0`-ULP bit-identical).
pub fn poisson_init_score(
    targets: &[f32],
    weights: Option<&[f32]>,
    determinism: &DeterminismConfig,
    pool: &ThreadPool,
) -> Result<f64> {
    poisson_init_score_slice(
        FloatSlice::F32(targets),
        weights.map(FloatSlice::F32),
        determinism,
        pool,
    )
}

/// Computes the closed-form log-link initial score `ln(sum(w_i * y_i) / sum(w_i))` for `Tweedie`
/// regression from `FloatSlice` (`f32` or `f64`) targets/weights (`1T == NT` `0`-ULP bit-identical).
pub fn tweedie_init_score_slice(
    targets: FloatSlice<'_>,
    weights: Option<FloatSlice<'_>>,
    variance_power: f64,
    determinism: &DeterminismConfig,
    pool: &ThreadPool,
) -> Result<f64> {
    validate_tweedie_power(variance_power)?;
    log_link_init_score_slice(
        targets,
        weights,
        determinism,
        pool,
        "Tweedie::targets",
        "tweedie_init_score",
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
    tweedie_init_score_slice(
        FloatSlice::F32(targets),
        weights.map(FloatSlice::F32),
        variance_power,
        determinism,
        pool,
    )
}

/// Computes deterministic zero-sum log-prior initial scores `Vec<f64>` (length `num_classes >= 3`)
/// for `MulticlassSoftmax` from `FloatSlice` (`f32` or `f64`) targets/weights (`1T == NT` `0`-ULP).
pub fn multiclass_softmax_init_scores_slice(
    targets: FloatSlice<'_>,
    weights: Option<FloatSlice<'_>>,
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
                        let y64 = targets.at_f64(i);
                        let w64 = ws.at_f64(i);
                        if !y64.is_finite() || !w64.is_finite() || w64 < 0.0 {
                            return Err(i);
                        }
                        if y64 < 0.0 || y64 >= k_f64 || y64.fract() != 0.0 {
                            return Err(i);
                        }
                        if w64 > 0.0 {
                            dst[y64 as usize] += w64;
                            b_w += w64;
                        }
                    }
                }
                None => {
                    for i in start..end {
                        let y64 = targets.at_f64(i);
                        if !y64.is_finite() {
                            return Err(i);
                        }
                        if y64 < 0.0 || y64 >= k_f64 || y64.fract() != 0.0 {
                            return Err(i);
                        }
                        dst[y64 as usize] += 1.0;
                    }
                    b_w = (end - start) as f64;
                }
            }
            Ok(b_w)
        };

    let build_err = |bad_idx: usize| {
        let y64 = targets.at_f64(bad_idx);
        if !y64.is_finite() {
            return ArborError::InvalidFloat {
                context: "targets",
                index: bad_idx,
                value: y64,
            };
        }
        if y64 < 0.0 || y64 >= k_f64 || y64.fract() != 0.0 {
            return ArborError::InvalidData {
                context: "MulticlassSoftmax::targets",
                reason: format!(
                    "target at index {bad_idx} must be an integer in 0..{num_classes}, got {y64}"
                ),
            };
        }
        let w = weights.map_or(1.0, |ws| ws.at_f64(bad_idx));
        ArborError::InvalidFloat {
            context: "weights",
            index: bad_idx,
            value: w,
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
                    super::vec_add_in_place(&mut class_weights, &block_counts)?;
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
                super::vec_add_in_place(&mut class_weights, &guard.0)?;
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
        let l = ln_f64(pi);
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

/// Computes deterministic zero-sum log-prior initial scores `Vec<f64>` (length `num_classes >= 3`)
/// for `MulticlassSoftmax` using fixed-block wave reduction (`1T == NT` `0`-ULP bit-identical).
pub fn multiclass_softmax_init_scores(
    targets: &[f32],
    weights: Option<&[f32]>,
    num_classes: u32,
    determinism: &DeterminismConfig,
    pool: &ThreadPool,
) -> Result<Vec<f64>> {
    multiclass_softmax_init_scores_slice(
        FloatSlice::F32(targets),
        weights.map(FloatSlice::F32),
        num_classes,
        determinism,
        pool,
    )
}

/// Computes deterministic per-class log-odds initial scores `Vec<f64>` (length `num_classes >= 3`)
/// for `MulticlassOva` by accumulating BOTH `W_pos_k` and `W_neg_k` per deterministic fixed block
/// so every class `k` matches `binary_logloss_init_score_slice` on `z_k = I(y == k)` to `0` ULPs.
pub fn multiclass_ova_init_scores(
    targets: FloatSlice<'_>,
    weights: Option<FloatSlice<'_>>,
    num_classes: u32,
    determinism: &DeterminismConfig,
    pool: &ThreadPool,
) -> Result<Vec<f64>> {
    const CTX: &str = "multiclass_ova_init_scores";
    determinism.validate()?;
    validate_num_classes(num_classes)?;
    let n = validate_non_empty_targets(CTX, targets)?;
    validate_optional_weights_len(weights, n)?;

    let k_total = num_classes as usize;
    let k_f64 = f64::from(num_classes);
    let block_size = determinism.deterministic_row_block_size;
    let num_blocks = n.div_ceil(block_size);
    let wave_width = pool.num_threads().min(MAX_PARALLEL_SLOTS);

    let eval_block = |start: usize,
                      end: usize,
                      pos_dst: &mut [f64],
                      neg_dst: &mut [f64]|
     -> core::result::Result<f64, usize> {
        pos_dst.fill(0.0);
        neg_dst.fill(0.0);
        let mut b_w = 0.0_f64;
        match weights {
            Some(ws) => {
                for i in start..end {
                    let y64 = targets.at_f64(i);
                    let w64 = ws.at_f64(i);
                    if !y64.is_finite() || !w64.is_finite() || w64 < 0.0 {
                        return Err(i);
                    }
                    if y64 < 0.0 || y64 >= k_f64 || y64.fract() != 0.0 {
                        return Err(i);
                    }
                    let c = y64 as usize;
                    for k in 0..k_total {
                        if k == c {
                            pos_dst[k] += w64;
                        } else {
                            neg_dst[k] += w64;
                        }
                    }
                    b_w += w64;
                }
            }
            None => {
                for i in start..end {
                    let y64 = targets.at_f64(i);
                    if !y64.is_finite() {
                        return Err(i);
                    }
                    if y64 < 0.0 || y64 >= k_f64 || y64.fract() != 0.0 {
                        return Err(i);
                    }
                    let c = y64 as usize;
                    for k in 0..k_total {
                        if k == c {
                            pos_dst[k] += 1.0;
                        } else {
                            neg_dst[k] += 1.0;
                        }
                    }
                }
                b_w = (end - start) as f64;
            }
        }
        Ok(b_w)
    };

    let build_err = |bad_idx: usize| {
        let y64 = targets.at_f64(bad_idx);
        if !y64.is_finite() {
            return ArborError::InvalidFloat {
                context: "targets",
                index: bad_idx,
                value: y64,
            };
        }
        if y64 < 0.0 || y64 >= k_f64 || y64.fract() != 0.0 {
            return ArborError::InvalidData {
                context: "MulticlassOva::targets",
                reason: format!(
                    "target at index {bad_idx} must be an integer in 0..{num_classes}, got {y64}"
                ),
            };
        }
        let w = weights.map_or(1.0, |ws| ws.at_f64(bad_idx));
        ArborError::InvalidFloat {
            context: "weights",
            index: bad_idx,
            value: w,
        }
    };

    let mut pos_weights = vec![0.0_f64; k_total];
    let mut neg_weights = vec![0.0_f64; k_total];
    let mut sum_w = 0.0_f64;

    if n < PARALLEL_MIN_ROWS || wave_width <= 1 || num_blocks <= 1 {
        let mut b_pos = vec![0.0_f64; k_total];
        let mut b_neg = vec![0.0_f64; k_total];
        for b in 0..num_blocks {
            let start = b * block_size;
            let end = (start + block_size).min(n);
            match eval_block(start, end, &mut b_pos, &mut b_neg) {
                Ok(b_w) => {
                    super::vec_add_in_place(&mut pos_weights, &b_pos)?;
                    super::vec_add_in_place(&mut neg_weights, &b_neg)?;
                    sum_w += b_w;
                }
                Err(bad_idx) => return Err(build_err(bad_idx)),
            }
        }
    } else {
        type OvaInitSlot = CacheLineAligned<Mutex<(Vec<f64>, Vec<f64>, f64)>>;
        let worker_slots: Vec<OvaInitSlot> = (0..wave_width)
            .map(|_| {
                CacheLineAligned::new(Mutex::new((
                    vec![0.0_f64; k_total],
                    vec![0.0_f64; k_total],
                    0.0_f64,
                )))
            })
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
                    let (ref mut pos_buf, ref mut neg_buf, ref mut w_out) = *guard;
                    match eval_block(start, end, pos_buf, neg_buf) {
                        Ok(b_w) => *w_out = b_w,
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
                super::vec_add_in_place(&mut pos_weights, &guard.0)?;
                super::vec_add_in_place(&mut neg_weights, &guard.1)?;
                sum_w += guard.2;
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

    let mut out = vec![0.0_f64; k_total];
    for k in 0..k_total {
        let p_c = (pos_weights[k] / sum_w).clamp(BINARY_INIT_PROB_EPS, 1.0 - BINARY_INIT_PROB_EPS);
        let q_c = (neg_weights[k] / sum_w).clamp(BINARY_INIT_PROB_EPS, 1.0 - BINARY_INIT_PROB_EPS);
        let init_k = ln_f64(p_c / q_c);
        if !init_k.is_finite() {
            return Err(ArborError::InvalidData {
                context: CTX,
                reason: format!("computed multiclass OVA initial score is non-finite: {init_k}"),
            });
        }
        out[k] = init_k;
    }
    Ok(out)
}

#[allow(clippy::too_many_arguments)]
fn diagnose_multiclass_error(
    context: &'static str,
    targets_context: &'static str,
    scores: &[f64],
    targets: FloatSlice<'_>,
    weights: Option<FloatSlice<'_>>,
    num_classes: u32,
    row: usize,
) -> ArborError {
    let k_total = num_classes as usize;
    let k_f64 = f64::from(num_classes);
    let y64 = targets.at_f64(row);
    if !y64.is_finite() {
        return ArborError::InvalidFloat {
            context: "targets",
            index: row,
            value: y64,
        };
    }
    if y64 < 0.0 || y64 >= k_f64 || y64.fract() != 0.0 {
        return ArborError::InvalidData {
            context: targets_context,
            reason: format!(
                "target at index {row} must be an integer in 0..{num_classes}, got {y64}"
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
        let w = ws.at_f64(row);
        if !w.is_finite() || w < 0.0 {
            return ArborError::InvalidFloat {
                context: "weights",
                index: row,
                value: w,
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
type MulticlassChunkSlot<'a, G> =
    CacheLineAligned<Mutex<Option<(usize, usize, [Option<&'a mut [G]>; MAX_STACK_CLASSES])>>>;

#[derive(Clone, Copy)]
enum MulticlassGradKind {
    Softmax,
    Ova,
}

impl MulticlassGradKind {
    #[inline]
    const fn all_context(self) -> &'static str {
        match self {
            Self::Softmax => "compute_multiclass_softmax_gradients",
            Self::Ova => "compute_multiclass_ova_gradients",
        }
    }

    #[inline]
    const fn class_context(self) -> &'static str {
        match self {
            Self::Softmax => "compute_multiclass_softmax_gradients_for_class",
            Self::Ova => "compute_multiclass_ova_gradients_for_class",
        }
    }

    #[inline]
    const fn targets_context(self) -> &'static str {
        match self {
            Self::Softmax => "MulticlassSoftmax::targets",
            Self::Ova => "MulticlassOva::targets",
        }
    }
}

/// Maximum number of classes batched across rows into a single `MATH_TILE_LEN = 256` logit tile
/// (`K <= 32 => B_rows = 256 / K >= 8`, avoiding short-slice SIMD dispatch cliffs).
const MC_ROW_BATCH_MAX_K: usize = 32;

/// Maximum rows per softmax/OVA batch tile (`MATH_TILE_LEN / 3 = 85`, plus 1 safety headroom).
const MC_MAX_BATCH_ROWS: usize = MATH_TILE_LEN / 3 + 1;

/// L1d-tiled chunk evaluator for `MulticlassSoftmax` gradients (`0` heap allocations, `0`-ULP
/// bit-identity with [`multiclass_softmax_row_grad_hess_f64`], Anti-`ls#37` multi-row batching
/// for `K <= 32` and `exp_shifted_f64_into_resolved` for `K > 32`).
#[allow(clippy::too_many_arguments)]
fn eval_multiclass_softmax_chunk<G: GradSample>(
    start_row: usize,
    len: usize,
    k_base: usize,
    batch_k: usize,
    k_total: usize,
    scores: &[f64],
    targets: FloatSlice<'_>,
    weights: Option<FloatSlice<'_>>,
    slices: &mut [Option<&mut [G]>],
) -> core::result::Result<f64, usize> {
    let backend = MathBackend::Auto.resolve().unwrap_or(MathBackend::Scalar);
    let k_f64 = k_total as f64;
    let mut local_w = 0.0_f64;

    if k_total <= MC_ROW_BATCH_MAX_K {
        let max_rows = (MATH_TILE_LEN / k_total).clamp(1, MC_MAX_BATCH_ROWS);
        let mut diff_tile = [0.0_f64; MATH_TILE_LEN];
        let mut exp_tile = [0.0_f64; MATH_TILE_LEN];
        let mut argmax_tile = [0u8; MC_MAX_BATCH_ROWS];
        let mut y_tile = [0u8; MC_MAX_BATCH_ROWS];
        let mut w_tile = [0.0_f64; MC_MAX_BATCH_ROWS];

        let mut local_off = 0usize;
        while local_off < len {
            let m_rows = (len - local_off).min(max_rows);
            let tile_row_start = start_row + local_off;

            for r in 0..m_rows {
                let row = tile_row_start + r;
                let y64 = targets.at_f64(row);
                if !y64.is_finite() || y64 < 0.0 || y64 >= k_f64 || y64.fract() != 0.0 {
                    return Err(row);
                }
                let row_scores = &scores[row * k_total..(row + 1) * k_total];
                if row_scores.iter().any(|&s| !s.is_finite()) {
                    return Err(row);
                }
                let w64 = match weights {
                    Some(ws) => {
                        let w = ws.at_f64(row);
                        if !w.is_finite() || w < 0.0 {
                            return Err(row);
                        }
                        w
                    }
                    None => 1.0,
                };
                y_tile[r] = y64 as u8;
                w_tile[r] = w64;

                let mut max_score = f64::NEG_INFINITY;
                let mut argmax_k = 0usize;
                for (k, &s) in row_scores.iter().enumerate() {
                    if s > max_score {
                        max_score = s;
                        argmax_k = k;
                    }
                }
                argmax_tile[r] = argmax_k as u8;
                let base_idx = r * k_total;
                for k in 0..k_total {
                    diff_tile[base_idx + k] = row_scores[k] - max_score;
                }
            }

            let total_logits = m_rows * k_total;
            exp_f64_into_resolved(
                &diff_tile[..total_logits],
                &mut exp_tile[..total_logits],
                backend,
            );

            for r in 0..m_rows {
                let local_r = local_off + r;
                let row = tile_row_start + r;
                let w64 = w_tile[r];
                if w64 == 0.0 {
                    for s_opt in slices.iter_mut().take(batch_k) {
                        if let Some(dst) = s_opt.as_deref_mut() {
                            dst[local_r] = G::default();
                        }
                    }
                    continue;
                }
                local_w += w64;

                let argmax_k = argmax_tile[r] as usize;
                let true_class = y_tile[r] as usize;
                let row_exp = &exp_tile[r * k_total..(r + 1) * k_total];
                let mut sum_non_argmax = 0.0_f64;
                for (k, &e_k) in row_exp.iter().enumerate() {
                    if k != argmax_k {
                        sum_non_argmax += e_k;
                    }
                }
                let z = 1.0 + sum_non_argmax;
                for (offset_k, s_opt) in slices.iter_mut().take(batch_k).enumerate() {
                    let k = k_base + offset_k;
                    let (raw_g, raw_h) = multiclass_class_grad_hess_from_cached(
                        row_exp[k],
                        k,
                        true_class,
                        argmax_k,
                        sum_non_argmax,
                        z,
                    );
                    let Some(gh) = G::from_f64_checked(raw_g * w64, raw_h * w64) else {
                        return Err(row);
                    };
                    if let Some(dst) = s_opt.as_deref_mut() {
                        dst[local_r] = gh;
                    }
                }
            }

            local_off += m_rows;
        }
    } else {
        let mut exp_tile = [0.0_f64; MATH_TILE_LEN];
        let mut batch_exp = [0.0_f64; MAX_STACK_CLASSES];

        for local_r in 0..len {
            let row = start_row + local_r;
            let y64 = targets.at_f64(row);
            if !y64.is_finite() || y64 < 0.0 || y64 >= k_f64 || y64.fract() != 0.0 {
                return Err(row);
            }
            let true_class = y64 as usize;
            let row_scores = &scores[row * k_total..(row + 1) * k_total];
            if row_scores.iter().any(|&s| !s.is_finite()) {
                return Err(row);
            }
            let w64 = match weights {
                Some(ws) => {
                    let w = ws.at_f64(row);
                    if !w.is_finite() || w < 0.0 {
                        return Err(row);
                    }
                    if w == 0.0 {
                        for s_opt in slices.iter_mut().take(batch_k) {
                            if let Some(dst) = s_opt.as_deref_mut() {
                                dst[local_r] = G::default();
                            }
                        }
                        continue;
                    }
                    w
                }
                None => 1.0,
            };
            local_w += w64;

            let mut max_score = f64::NEG_INFINITY;
            let mut argmax_k = 0usize;
            for (k, &s) in row_scores.iter().enumerate() {
                if s > max_score {
                    max_score = s;
                    argmax_k = k;
                }
            }

            let mut sum_non_argmax = 0.0_f64;
            let mut k_off = 0usize;
            while k_off < k_total {
                let m_k = (k_total - k_off).min(MATH_TILE_LEN);
                exp_shifted_f64_into_resolved(
                    &row_scores[k_off..k_off + m_k],
                    max_score,
                    &mut exp_tile[..m_k],
                    backend,
                );
                for (j, &e_j) in exp_tile.iter().enumerate().take(m_k) {
                    let k = k_off + j;
                    if k != argmax_k {
                        sum_non_argmax += e_j;
                    }
                }
                k_off += m_k;
            }
            let z = 1.0 + sum_non_argmax;

            exp_shifted_f64_into_resolved(
                &row_scores[k_base..k_base + batch_k],
                max_score,
                &mut batch_exp[..batch_k],
                backend,
            );
            for (offset_k, s_opt) in slices.iter_mut().take(batch_k).enumerate() {
                let k = k_base + offset_k;
                let (raw_g, raw_h) = multiclass_class_grad_hess_from_cached(
                    batch_exp[offset_k],
                    k,
                    true_class,
                    argmax_k,
                    sum_non_argmax,
                    z,
                );
                let Some(gh) = G::from_f64_checked(raw_g * w64, raw_h * w64) else {
                    return Err(row);
                };
                if let Some(dst) = s_opt.as_deref_mut() {
                    dst[local_r] = gh;
                }
            }
        }
    }

    Ok(local_w)
}

/// L1d-tiled chunk evaluator for `MulticlassOva` gradients via `sigmoid_pair_f64_into_resolved`
/// (`0` heap allocations, `0`-ULP bit-identity with `binary_logloss_grad_hess_f64`).
#[allow(clippy::too_many_arguments)]
fn eval_multiclass_ova_chunk<G: GradSample>(
    start_row: usize,
    len: usize,
    k_base: usize,
    batch_k: usize,
    k_total: usize,
    scores: &[f64],
    targets: FloatSlice<'_>,
    weights: Option<FloatSlice<'_>>,
    slices: &mut [Option<&mut [G]>],
) -> core::result::Result<f64, usize> {
    let backend = MathBackend::Auto.resolve().unwrap_or(MathBackend::Scalar);
    let k_f64 = k_total as f64;
    let max_rows = (MATH_TILE_LEN / batch_k).clamp(1, MC_MAX_BATCH_ROWS);
    let mut score_tile = [0.0_f64; MATH_TILE_LEN];
    let mut p_tile = [0.0_f64; MATH_TILE_LEN];
    let mut q_tile = [0.0_f64; MATH_TILE_LEN];
    let mut y_tile = [0usize; MC_MAX_BATCH_ROWS];
    let mut w_tile = [0.0_f64; MC_MAX_BATCH_ROWS];
    let contiguous_full = k_base == 0 && batch_k == k_total;

    let mut local_w = 0.0_f64;
    let mut local_off = 0usize;
    while local_off < len {
        let m_rows = (len - local_off).min(max_rows);
        let tile_row_start = start_row + local_off;

        for r in 0..m_rows {
            let row = tile_row_start + r;
            let y64 = targets.at_f64(row);
            if !y64.is_finite() || y64 < 0.0 || y64 >= k_f64 || y64.fract() != 0.0 {
                return Err(row);
            }
            let row_scores = &scores[row * k_total..(row + 1) * k_total];
            if row_scores.iter().any(|&s| !s.is_finite()) {
                return Err(row);
            }
            let w64 = match weights {
                Some(ws) => {
                    let w = ws.at_f64(row);
                    if !w.is_finite() || w < 0.0 {
                        return Err(row);
                    }
                    w
                }
                None => 1.0,
            };
            y_tile[r] = y64 as usize;
            w_tile[r] = w64;
            if !contiguous_full {
                let dst_base = r * batch_k;
                score_tile[dst_base..dst_base + batch_k]
                    .copy_from_slice(&row_scores[k_base..k_base + batch_k]);
            }
        }

        let total_elems = m_rows * batch_k;
        let src_slice = if contiguous_full {
            &scores[tile_row_start * k_total..(tile_row_start + m_rows) * k_total]
        } else {
            &score_tile[..total_elems]
        };
        sigmoid_pair_f64_into_resolved(
            src_slice,
            &mut p_tile[..total_elems],
            &mut q_tile[..total_elems],
            backend,
        );

        for r in 0..m_rows {
            let local_r = local_off + r;
            let row = tile_row_start + r;
            let w64 = w_tile[r];
            if w64 == 0.0 {
                for s_opt in slices.iter_mut().take(batch_k) {
                    if let Some(dst) = s_opt.as_deref_mut() {
                        dst[local_r] = G::default();
                    }
                }
                continue;
            }
            local_w += w64;
            let true_class = y_tile[r];
            let base = r * batch_k;
            for (offset_k, s_opt) in slices.iter_mut().take(batch_k).enumerate() {
                let k = k_base + offset_k;
                let z = if k == true_class { 1.0 } else { 0.0 };
                let p = p_tile[base + offset_k];
                let q = q_tile[base + offset_k];
                let raw_g = (1.0 - z) * p - z * q;
                let raw_h = (p * q).max(BINARY_LOGLOSS_HESS_FLOOR);
                let Some(gh) = G::from_f64_checked(raw_g * w64, raw_h * w64) else {
                    return Err(row);
                };
                if let Some(dst) = s_opt.as_deref_mut() {
                    dst[local_r] = gh;
                }
            }
        }

        local_off += m_rows;
    }

    Ok(local_w)
}

fn compute_multiclass_gradients_impl<G: GradSample>(
    kind: MulticlassGradKind,
    scores: &[f64],
    targets: FloatSlice<'_>,
    weights: Option<FloatSlice<'_>>,
    num_classes: u32,
    out_gh: &mut [G],
    pool: &ThreadPool,
) -> Result<()> {
    let ctx = kind.all_context();
    let targets_ctx = kind.targets_context();
    validate_num_classes(num_classes)?;
    let n = validate_non_empty_targets(ctx, targets)?;
    let k_total = num_classes as usize;
    check_slice_shape(ctx, scores.len(), n, k_total)?;
    check_slice_shape(ctx, out_gh.len(), n, k_total)?;
    validate_optional_weights_len(weights, n)?;

    let parts = if n < PARALLEL_MIN_ROWS || pool.num_threads() <= 1 {
        1
    } else {
        pool.num_threads()
            .saturating_mul(4)
            .min(n / MC_DYNAMIC_CHUNK_MIN_ROWS)
            .clamp(1, MAX_MC_SLOTS)
    };

    if parts <= 1 {
        let mut remaining_out = out_gh;
        let mut k_base = 0usize;
        let mut sum_w = 0.0_f64;
        while k_base < k_total {
            let batch_k = (k_total - k_base).min(MAX_STACK_CLASSES);
            let (batch_out, next_out) = remaining_out.split_at_mut(batch_k * n);
            remaining_out = next_out;
            let mut slices: [Option<&mut [G]>; MAX_STACK_CLASSES] =
                [const { None }; MAX_STACK_CLASSES];
            for (offset_k, class_slice) in batch_out.chunks_exact_mut(n).enumerate() {
                slices[offset_k] = Some(class_slice);
            }
            let res = match kind {
                MulticlassGradKind::Softmax => eval_multiclass_softmax_chunk(
                    0,
                    n,
                    k_base,
                    batch_k,
                    k_total,
                    scores,
                    targets,
                    weights,
                    &mut slices,
                ),
                MulticlassGradKind::Ova => eval_multiclass_ova_chunk(
                    0,
                    n,
                    k_base,
                    batch_k,
                    k_total,
                    scores,
                    targets,
                    weights,
                    &mut slices,
                ),
            };
            match res {
                Ok(w) => {
                    if k_base == 0 {
                        sum_w = w;
                    }
                }
                Err(bad_row) => {
                    return Err(diagnose_multiclass_error(
                        ctx,
                        targets_ctx,
                        scores,
                        targets,
                        weights,
                        num_classes,
                        bad_row,
                    ));
                }
            }
            k_base += batch_k;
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

        let slots: [MulticlassChunkSlot<'_, G>; MAX_MC_SLOTS] =
            [const { CacheLineAligned::new(Mutex::new(None)) }; MAX_MC_SLOTS];
        let weight_sums: [CacheLineAligned<Mutex<f64>>; MAX_MC_SLOTS] =
            [const { CacheLineAligned::new(Mutex::new(0.0)) }; MAX_MC_SLOTS];

        let mut row_start = 0usize;
        for (chunk_idx, slot) in slots.iter().take(parts).enumerate() {
            let len = base + usize::from(chunk_idx < rem);
            *slot.lock().unwrap_or_else(|e| e.into_inner()) =
                Some((row_start, len, [const { None }; MAX_STACK_CLASSES]));
            row_start += len;
        }

        for (offset_k, class_slice) in batch_out.chunks_exact_mut(n).enumerate() {
            let mut rest = class_slice;
            for (chunk_idx, slot) in slots.iter().take(parts).enumerate() {
                let len = base + usize::from(chunk_idx < rem);
                let (head, tail) = rest.split_at_mut(len);
                if let Some((_, _, ref mut slices)) =
                    *slot.lock().unwrap_or_else(|e| e.into_inner())
                {
                    slices[offset_k] = Some(head);
                }
                rest = tail;
            }
        }

        let next_chunk = AtomicUsize::new(0);
        let first_err = AtomicUsize::new(usize::MAX);
        let eff_threads = pool.num_threads().min(parts);
        pool.broadcast_up_to(eff_threads, |_tid, _| {
            loop {
                let chunk_idx = next_chunk.fetch_add(1, Ordering::Relaxed);
                if chunk_idx >= parts {
                    return;
                }
                let Some((start_row, len, mut slices)) = slots[chunk_idx]
                    .lock()
                    .unwrap_or_else(|e| e.into_inner())
                    .take()
                else {
                    continue;
                };
                if start_row >= first_err.load(Ordering::Relaxed) {
                    return;
                }
                let res = match kind {
                    MulticlassGradKind::Softmax => eval_multiclass_softmax_chunk(
                        start_row,
                        len,
                        k_base,
                        batch_k,
                        k_total,
                        scores,
                        targets,
                        weights,
                        &mut slices,
                    ),
                    MulticlassGradKind::Ova => eval_multiclass_ova_chunk(
                        start_row,
                        len,
                        k_base,
                        batch_k,
                        k_total,
                        scores,
                        targets,
                        weights,
                        &mut slices,
                    ),
                };
                match res {
                    Ok(local_w) => {
                        *weight_sums[chunk_idx]
                            .lock()
                            .unwrap_or_else(|e| e.into_inner()) = local_w;
                    }
                    Err(bad_row) => {
                        first_err.fetch_min(bad_row, Ordering::Relaxed);
                        return;
                    }
                }
            }
        });

        let err_row = first_err.load(Ordering::Relaxed);
        if err_row != usize::MAX {
            return Err(diagnose_multiclass_error(
                ctx,
                targets_ctx,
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

#[allow(clippy::too_many_arguments)]
fn compute_multiclass_gradients_for_class_impl<G: GradSample>(
    kind: MulticlassGradKind,
    scores: &[f64],
    targets: FloatSlice<'_>,
    weights: Option<FloatSlice<'_>>,
    num_classes: u32,
    output_idx: usize,
    out_gh: &mut [G],
    pool: &ThreadPool,
) -> Result<()> {
    let ctx = kind.class_context();
    let targets_ctx = kind.targets_context();
    validate_num_classes(num_classes)?;
    let k_total = num_classes as usize;
    if output_idx >= k_total {
        return Err(ArborError::InvalidData {
            context: ctx,
            reason: format!("output_idx ({output_idx}) out of range 0..{k_total}"),
        });
    }
    let n = validate_non_empty_targets(ctx, targets)?;
    check_slice_shape(ctx, scores.len(), n, k_total)?;
    if out_gh.len() != n {
        return Err(ArborError::ShapeMismatch {
            context: ctx,
            expected: n,
            actual: out_gh.len(),
        });
    }
    validate_optional_weights_len(weights, n)?;

    let eval_chunk = |start: usize, dst_chunk: &mut [G]| -> core::result::Result<f64, usize> {
        let len = dst_chunk.len();
        let mut single: [Option<&mut [G]>; 1] = [Some(dst_chunk)];
        match kind {
            MulticlassGradKind::Softmax => eval_multiclass_softmax_chunk(
                start,
                len,
                output_idx,
                1,
                k_total,
                scores,
                targets,
                weights,
                &mut single,
            ),
            MulticlassGradKind::Ova => eval_multiclass_ova_chunk(
                start,
                len,
                output_idx,
                1,
                k_total,
                scores,
                targets,
                weights,
                &mut single,
            ),
        }
    };

    let parts = if n < PARALLEL_MIN_ROWS || pool.num_threads() <= 1 {
        1
    } else {
        pool.num_threads()
            .min(n / PARALLEL_MIN_ROWS)
            .clamp(1, MAX_PARALLEL_SLOTS)
    };

    if parts <= 1 {
        let sum_w = eval_chunk(0, out_gh).map_err(|row| {
            diagnose_multiclass_error(ctx, targets_ctx, scores, targets, weights, num_classes, row)
        })?;
        if weights.is_some() && (!sum_w.is_finite() || sum_w <= 0.0) {
            return Err(ArborError::InvalidData {
                context: "weights",
                reason: format!("total sample weight must be finite and > 0.0, got {sum_w}"),
            });
        }
        return Ok(());
    }

    let slots: [GradChunkSlot<'_, G>; MAX_PARALLEL_SLOTS] =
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
    pool.broadcast_up_to(parts, |tid, _| {
        if tid < parts
            && let Some((start, dst_chunk)) =
                slots[tid].lock().unwrap_or_else(|e| e.into_inner()).take()
        {
            match eval_chunk(start, dst_chunk) {
                Ok(local_w) => {
                    *weight_sums[tid].lock().unwrap_or_else(|e| e.into_inner()) = local_w;
                }
                Err(row) => {
                    first_err.fetch_min(row, Ordering::Relaxed);
                }
            }
        }
    });

    let err_row = first_err.load(Ordering::Relaxed);
    if err_row != usize::MAX {
        return Err(diagnose_multiclass_error(
            ctx,
            targets_ctx,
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

/// Computes `MulticlassSoftmax` gradients into class-major `&mut [G]` (`GradHess` or
/// `GradHessF64`) from `FloatSlice` (`f32` or `f64`) targets/weights with zero heap allocations.
pub fn compute_multiclass_softmax_gradients_slice<G: GradSample>(
    scores: &[f64],
    targets: FloatSlice<'_>,
    weights: Option<FloatSlice<'_>>,
    num_classes: u32,
    out_gh: &mut [G],
    pool: &ThreadPool,
) -> Result<()> {
    compute_multiclass_gradients_impl(
        MulticlassGradKind::Softmax,
        scores,
        targets,
        weights,
        num_classes,
        out_gh,
        pool,
    )
}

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
    compute_multiclass_softmax_gradients_slice(
        scores,
        FloatSlice::F32(targets),
        weights.map(FloatSlice::F32),
        num_classes,
        out_gh,
        pool,
    )
}

/// Computes `MulticlassSoftmax` `(grad, hess)` for a single class `output_idx < num_classes`
/// into `&mut [G]` (`GradHess` or `GradHessF64`) from `FloatSlice` targets/weights (`0` allocs).
#[allow(clippy::too_many_arguments)]
pub fn compute_multiclass_softmax_gradients_for_class_slice<G: GradSample>(
    scores: &[f64],
    targets: FloatSlice<'_>,
    weights: Option<FloatSlice<'_>>,
    num_classes: u32,
    output_idx: usize,
    out_gh: &mut [G],
    pool: &ThreadPool,
) -> Result<()> {
    compute_multiclass_gradients_for_class_impl(
        MulticlassGradKind::Softmax,
        scores,
        targets,
        weights,
        num_classes,
        output_idx,
        out_gh,
        pool,
    )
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
    compute_multiclass_softmax_gradients_for_class_slice(
        scores,
        FloatSlice::F32(targets),
        weights.map(FloatSlice::F32),
        num_classes,
        output_idx,
        out_gh,
        pool,
    )
}

/// Computes cancellation-free `MulticlassOva` independent binary log-loss gradients and Hessians
/// across all `K = num_classes` outputs in class-major layout `out_gh[k * n_rows + row]` from
/// row-major `scores[row * K + k]` with **zero heap allocations** and `0`-ULP parity with `K`
/// independent `compute_binary_logloss_gradients_slice` calls.
pub fn compute_multiclass_ova_gradients<G: GradSample>(
    scores: &[f64],
    targets: FloatSlice<'_>,
    weights: Option<FloatSlice<'_>>,
    num_classes: u32,
    out_gh: &mut [G],
    pool: &ThreadPool,
) -> Result<()> {
    compute_multiclass_gradients_impl(
        MulticlassGradKind::Ova,
        scores,
        targets,
        weights,
        num_classes,
        out_gh,
        pool,
    )
}

/// Computes `MulticlassOva` `(grad, hess)` for a single class `output_idx < num_classes` into
/// `out_gh[0..n_rows]` from row-major `scores[row * num_classes + k]` with zero heap allocations.
#[allow(clippy::too_many_arguments)]
pub fn compute_multiclass_ova_gradients_for_class<G: GradSample>(
    scores: &[f64],
    targets: FloatSlice<'_>,
    weights: Option<FloatSlice<'_>>,
    num_classes: u32,
    output_idx: usize,
    out_gh: &mut [G],
    pool: &ThreadPool,
) -> Result<()> {
    compute_multiclass_gradients_for_class_impl(
        MulticlassGradKind::Ova,
        scores,
        targets,
        weights,
        num_classes,
        output_idx,
        out_gh,
        pool,
    )
}

/// Compile-time exact LambdaRank gain table `2^rel - 1` for `rel in 0..=30`.
const LAMBDARANK_GAIN_TABLE: [f64; (LAMBDARANK_MAX_RELEVANCE as usize) + 1] = {
    let mut tbl = [0.0_f64; (LAMBDARANK_MAX_RELEVANCE as usize) + 1];
    let mut r = 0usize;
    while r <= LAMBDARANK_MAX_RELEVANCE as usize {
        tbl[r] = ((1u64 << r) - 1) as f64;
        r += 1;
    }
    tbl
};

/// L1d-friendly pair tile length for [`accumulate_lambdarank_pairs`]:
/// `64` pairs = `2.56 KiB` (`2 x [u32; 64] + 4 x [f64; 64]`), hoisted into
/// [`LambdaRankThreadScratch`] to eliminate per-query stack zeroing across short ranking queries.
const LAMBDARANK_PAIR_TILE: usize = 64;

/// Maximum query length eligible for stack insertion sort and cross-query SIMD pairwise batching.
/// Since `C(32, 2) = 496 <= MULTI_QUERY_PAIR_CAP (512)`, every query with `m <= 32` fits inside
/// one batch for any `ndcg_cut` without single-query overflow.
const SMALL_RANK_MAX_M: usize = 32;

/// Maximum buffered small queries (`m <= SMALL_RANK_MAX_M`) per cross-query SIMD sigmoid flush.
const SMALL_RANK_BATCH_Q: usize = 16;

/// Maximum buffered cross-relevance pairs per cross-query SIMD `sigmoid_pair_f64_into_resolved`
/// call (`2 * MATH_TILE_LEN = 512 >= C(32, 2) = 496`).
const MULTI_QUERY_PAIR_CAP: usize = 2 * MATH_TILE_LEN;

const _: () = {
    assert!(MULTI_QUERY_PAIR_CAP == 512);
    assert!(SMALL_RANK_MAX_M * (SMALL_RANK_MAX_M - 1) / 2 <= MULTI_QUERY_PAIR_CAP);
    assert!(SMALL_RANK_MAX_M <= u8::MAX as usize);
    assert!(MULTI_QUERY_PAIR_CAP <= u16::MAX as usize);
    assert!(MAX_PARALLEL_SLOTS <= u8::MAX as usize);
};

/// Metadata for one buffered small (`m <= SMALL_RANK_MAX_M`) query awaiting batched SIMD flush.
#[derive(Clone, Copy, Debug, Default)]
struct SmallQueryMeta {
    start: usize,
    dst_offset: usize,
    m: u8,
    pair_start: u16,
    pair_end: u16,
    w64: f64,
}

/// Reusable per-thread cross-query pairwise SIMD batch buffers (`~18 KiB`, L1d-resident)
/// hoisted into [`LambdaRankThreadScratch`] for zero-allocation small-query (`m <= 32`) batching.
#[derive(Debug)]
struct LambdaRankMultiQueryBatch {
    mq_ds: [f64; MULTI_QUERY_PAIR_CAP],
    mq_p: [f64; MULTI_QUERY_PAIR_CAP],
    mq_q: [f64; MULTI_QUERY_PAIR_CAP],
    mq_dndcg: [f64; MULTI_QUERY_PAIR_CAP],
    mq_packed_idx: [u16; MULTI_QUERY_PAIR_CAP],
    mq_metas: [SmallQueryMeta; SMALL_RANK_BATCH_Q],
}

impl LambdaRankMultiQueryBatch {
    fn new() -> Self {
        Self {
            mq_ds: [0.0_f64; MULTI_QUERY_PAIR_CAP],
            mq_p: [0.0_f64; MULTI_QUERY_PAIR_CAP],
            mq_q: [0.0_f64; MULTI_QUERY_PAIR_CAP],
            mq_dndcg: [0.0_f64; MULTI_QUERY_PAIR_CAP],
            mq_packed_idx: [0u16; MULTI_QUERY_PAIR_CAP],
            mq_metas: [SmallQueryMeta::default(); SMALL_RANK_BATCH_Q],
        }
    }
}

/// Reusable per-thread pairwise sigmoid tile buffers for [`accumulate_lambdarank_pairs`].
#[derive(Debug)]
struct LambdaRankPairTiles {
    h_tile: [u32; LAMBDARANK_PAIR_TILE],
    l_tile: [u32; LAMBDARANK_PAIR_TILE],
    dndcg_tile: [f64; LAMBDARANK_PAIR_TILE],
    ds_tile: [f64; LAMBDARANK_PAIR_TILE],
    p_tile: [f64; LAMBDARANK_PAIR_TILE],
    q_tile: [f64; LAMBDARANK_PAIR_TILE],
}

impl LambdaRankPairTiles {
    fn new() -> Self {
        Self {
            h_tile: [0u32; LAMBDARANK_PAIR_TILE],
            l_tile: [0u32; LAMBDARANK_PAIR_TILE],
            dndcg_tile: [0.0_f64; LAMBDARANK_PAIR_TILE],
            ds_tile: [0.0_f64; LAMBDARANK_PAIR_TILE],
            p_tile: [0.0_f64; LAMBDARANK_PAIR_TILE],
            q_tile: [0.0_f64; LAMBDARANK_PAIR_TILE],
        }
    }
}

/// Per-thread reusable scratch arrays for zero-allocation `LambdaRank` and `XeNdcg` query evaluation.
#[derive(Debug)]
struct LambdaRankThreadScratch {
    order: Vec<u32>,
    discounts: Vec<f64>,
    g_acc: Vec<f64>,
    h_acc: Vec<f64>,
    aux_acc: Vec<f64>,
    raw_rels: Vec<u8>,
    ord_rels: Vec<u8>,
    ord_scores: Vec<f64>,
    pair_tiles: LambdaRankPairTiles,
    mq_batch: LambdaRankMultiQueryBatch,
}

impl LambdaRankThreadScratch {
    fn with_max_group_len(max_group_len: usize) -> Self {
        Self {
            order: vec![0u32; max_group_len],
            discounts: vec![0.0_f64; max_group_len],
            g_acc: vec![0.0_f64; max_group_len],
            h_acc: vec![0.0_f64; max_group_len],
            aux_acc: vec![0.0_f64; max_group_len],
            raw_rels: vec![0u8; max_group_len],
            ord_rels: vec![0u8; max_group_len],
            ord_scores: vec![0.0_f64; max_group_len],
            pair_tiles: LambdaRankPairTiles::new(),
            mq_batch: LambdaRankMultiQueryBatch::new(),
        }
    }
}

/// Pre-allocated per-thread scratch workspace enabling **zero heap allocations** inside
/// [`compute_lambdarank_gradients_with_scratch`], [`compute_xendcg_gradients_with_scratch`],
/// [`eval_lambdarank_ndcg_loss_with_scratch`], and [`eval_ndcg_loss_with_scratch`]
/// for arbitrary query sizes (no `10,000`-row cap).
#[derive(Debug)]
pub struct LambdaRankScratch {
    max_group_len: usize,
    max_groups: usize,
    max_threads: usize,
    slots: Vec<CacheLineAligned<Mutex<LambdaRankThreadScratch>>>,
    query_offsets: Vec<usize>,
    /// Precomputed read-only rank discounts `1 / log2(rank + 2)` for `rank in 0..max_group_len`.
    unit_discounts: Vec<f64>,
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
        let unit_discounts: Vec<f64> = (0..max_group_len).map(lambdarank_discount_f64).collect();
        Ok(Self {
            max_group_len,
            max_groups,
            max_threads,
            slots,
            query_offsets,
            unit_discounts,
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
/// with zero sorting and zero heap allocations (test oracle helper).
#[cfg(test)]
#[inline]
fn lambdarank_query_idcg_and_range(
    targets: FloatSlice<'_>,
    start: usize,
    m: usize,
    ndcg_cut: usize,
) -> (f64, u32, u32) {
    let mut counts = [0u32; (LAMBDARANK_MAX_RELEVANCE as usize) + 1];
    let mut min_rel = u32::MAX;
    let mut max_rel = 0u32;
    for j in 0..m {
        let rel = targets.at_f64(start + j) as u32;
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
    let limit = m.min(ndcg_cut);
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

/// Computes exact `idcg@ndcg_cut` from a pre-counted relevance histogram and precomputed
/// rank discounts in `O(min(m, ndcg_cut) + 31)` with zero sorting and zero `log2()` calls.
#[inline]
fn lambdarank_idcg_from_counts(
    counts: &[u32; (LAMBDARANK_MAX_RELEVANCE as usize) + 1],
    max_rel: u32,
    m: usize,
    ndcg_cut: usize,
    unit_discounts: &[f64],
) -> f64 {
    if max_rel == 0 {
        return 0.0;
    }
    let limit = m.min(ndcg_cut);
    let mut idcg = 0.0_f64;
    let mut rank = 0usize;
    for rel in (1..=max_rel).rev() {
        let mut c = counts[rel as usize];
        if c == 0 {
            continue;
        }
        let gain = LAMBDARANK_GAIN_TABLE[rel as usize];
        while c > 0 && rank < limit {
            idcg += gain * unit_discounts[rank];
            rank += 1;
            c -= 1;
        }
        if rank >= limit {
            break;
        }
    }
    idcg
}

/// Evaluates all cross-relevance pairs for a single rank-sorted query with `HAS_SPREAD`
/// hoisted out of the `O(m * min(m, ndcg_cut))` inner loop (`0`-ULP identical to the scalar
/// pairwise definition).
#[inline(always)]
#[allow(clippy::too_many_arguments)]
fn accumulate_lambdarank_pairs<const HAS_SPREAD: bool>(
    outer_limit: usize,
    m: usize,
    order: &[u32],
    ord_scores: &[f64],
    ord_rels: &[u8],
    unit_discounts: &[f64],
    inv_idcg: f64,
    backend: MathBackend,
    tiles: &mut LambdaRankPairTiles,
    g_acc: &mut [f64],
    h_acc: &mut [f64],
) -> f64 {
    let mut cnt = 0usize;
    let mut sum_lambdas = 0.0_f64;

    let flush = |n_pairs: usize,
                 tiles: &mut LambdaRankPairTiles,
                 g_acc: &mut [f64],
                 h_acc: &mut [f64],
                 sum_lambdas: &mut f64| {
        sigmoid_pair_f64_into_resolved(
            &tiles.ds_tile[..n_pairs],
            &mut tiles.p_tile[..n_pairs],
            &mut tiles.q_tile[..n_pairs],
            backend,
        );
        for k in 0..n_pairs {
            let h_idx = tiles.h_tile[k] as usize;
            let l_idx = tiles.l_tile[k] as usize;
            let delta_ndcg_eff = tiles.dndcg_tile[k];
            let p_hl = tiles.p_tile[k];
            let q_hl = tiles.q_tile[k];
            let lambda = -LAMBDARANK_SIGMA * q_hl * delta_ndcg_eff;
            let curv = LAMBDARANK_SIGMA
                * LAMBDARANK_SIGMA
                * (p_hl * q_hl).max(GLM_HESS_FLOOR)
                * delta_ndcg_eff;
            g_acc[h_idx] += lambda;
            g_acc[l_idx] -= lambda;
            h_acc[h_idx] += curv;
            h_acc[l_idx] += curv;
            *sum_lambdas += 2.0 * lambda.abs();
        }
    };

    for r_a in 0..outer_limit {
        let a = order[r_a];
        let y_a = ord_rels[r_a];
        let s_a = ord_scores[r_a];
        let d_a = unit_discounts[r_a];
        let gain_a = LAMBDARANK_GAIN_TABLE[y_a as usize];
        for r_b in (r_a + 1)..m {
            let y_b = ord_rels[r_b];
            if y_a == y_b {
                continue;
            }
            let b = order[r_b];
            let s_b = ord_scores[r_b];
            let gain_b = LAMBDARANK_GAIN_TABLE[y_b as usize];
            let (h_idx, l_idx, gain_diff, raw_ds) = if y_a > y_b {
                (a, b, gain_a - gain_b, s_a - s_b)
            } else {
                (b, a, gain_b - gain_a, s_b - s_a)
            };
            let delta_ndcg = gain_diff * (d_a - unit_discounts[r_b]).abs() * inv_idcg;
            let delta_ndcg_eff = if HAS_SPREAD {
                delta_ndcg / (0.01 + raw_ds.abs())
            } else {
                delta_ndcg
            };
            tiles.h_tile[cnt] = h_idx;
            tiles.l_tile[cnt] = l_idx;
            tiles.dndcg_tile[cnt] = delta_ndcg_eff;
            tiles.ds_tile[cnt] = LAMBDARANK_SIGMA * raw_ds;
            cnt += 1;
            if cnt == LAMBDARANK_PAIR_TILE {
                flush(cnt, tiles, g_acc, h_acc, &mut sum_lambdas);
                cnt = 0;
            }
        }
    }
    if cnt > 0 {
        flush(cnt, tiles, g_acc, h_acc, &mut sum_lambdas);
    }
    sum_lambdas
}

/// Evaluates one validated `LambdaRank` query `[start .. start + m)` into `dst_gh[0..m]` using
/// pre-allocated thread scratch, returning `Ok(query_weight_sum)` or `Err(global_bad_row_idx)`.
#[allow(clippy::too_many_arguments)]
fn compute_lambdarank_single_query<G: GradSample>(
    start: usize,
    m: usize,
    scores: &[f64],
    targets: FloatSlice<'_>,
    weights: Option<FloatSlice<'_>>,
    ndcg_cut: usize,
    unit_discounts: &[f64],
    backend: MathBackend,
    dst_gh: &mut [G],
    ts: &mut LambdaRankThreadScratch,
) -> core::result::Result<f64, usize> {
    let max_rel_f64 = f64::from(LAMBDARANK_MAX_RELEVANCE);
    let mut q_sum_w = 0.0_f64;
    let mut w0_canon = 1.0_f64;
    let mut counts = [0u32; (LAMBDARANK_MAX_RELEVANCE as usize) + 1];
    let mut min_rel = u32::MAX;
    let mut max_rel = 0u32;
    let raw_rels = &mut ts.raw_rels[..m];
    let q_scores = &scores[start..start + m];

    for j in 0..m {
        let idx = start + j;
        let y64 = targets.at_f64(idx);
        let s = q_scores[j];
        if !y64.is_finite() || !s.is_finite() {
            return Err(idx);
        }
        if y64 < 0.0 || y64 > max_rel_f64 || y64.fract() != 0.0 {
            return Err(idx);
        }
        let rel = y64 as u32;
        raw_rels[j] = rel as u8;
        counts[rel as usize] += 1;
        if rel < min_rel {
            min_rel = rel;
        }
        if rel > max_rel {
            max_rel = rel;
        }
        if let Some(ws) = weights {
            let w64 = ws.at_f64(idx);
            if !w64.is_finite() || w64 < 0.0 {
                return Err(idx);
            }
            let wc = canonicalize_f64(w64);
            if j == 0 {
                w0_canon = wc;
            } else if wc != w0_canon {
                return Err(idx);
            }
            q_sum_w += wc;
        } else {
            q_sum_w += 1.0;
        }
    }

    // Degenerate / 1-row / all-equal / all-zero relevance group => exact (0.0, 0.0), zero NaNs!
    if m <= 1 || min_rel == max_rel || max_rel == 0 {
        dst_gh.fill(G::default());
        return Ok(q_sum_w);
    }
    let idcg = lambdarank_idcg_from_counts(&counts, max_rel, m, ndcg_cut, unit_discounts);
    if idcg <= 0.0 {
        dst_gh.fill(G::default());
        return Ok(q_sum_w);
    }

    let inv_idcg = 1.0 / idcg;
    let order = &mut ts.order[..m];
    let g_acc = &mut ts.g_acc[..m];
    let h_acc = &mut ts.h_acc[..m];
    let ord_scores = &mut ts.ord_scores[..m];
    let ord_rels = &mut ts.ord_rels[..m];

    for j in 0..m {
        order[j] = j as u32;
        g_acc[j] = 0.0;
        h_acc[j] = 0.0;
    }

    // Strict deterministic total order: (score DESC via total_cmp, local_idx ASC).
    order.sort_unstable_by(|&a, &b| {
        q_scores[b as usize]
            .total_cmp(&q_scores[a as usize])
            .then_with(|| a.cmp(&b))
    });

    // Pack rank-ordered scores and integer relevances into contiguous L1-resident slices so the
    // O(m * min(m, K)) inner pairwise loop executes linear sequential loads without FloatSlice
    // dispatch or indirect score gathers.
    for r in 0..m {
        let idx = order[r] as usize;
        ord_scores[r] = q_scores[idx];
        ord_rels[r] = raw_rels[idx];
    }

    // Burges inverse score-gap weighting (`1 / (0.01 + |s_h - s_l|)`) activates whenever
    // the query has non-constant scores (`s_max > s_min`), matching LightGBM
    // (`lambdarank_norm = true`) and XGBoost (`lambdarank_normalization = true`).
    let has_score_spread = ord_scores[0] > ord_scores[m - 1];
    let outer_limit = m.min(ndcg_cut);
    let pair_tiles = &mut ts.pair_tiles;
    let sum_lambdas = if has_score_spread {
        accumulate_lambdarank_pairs::<true>(
            outer_limit,
            m,
            order,
            ord_scores,
            ord_rels,
            unit_discounts,
            inv_idcg,
            backend,
            pair_tiles,
            g_acc,
            h_acc,
        )
    } else {
        accumulate_lambdarank_pairs::<false>(
            outer_limit,
            m,
            order,
            ord_scores,
            ord_rels,
            unit_discounts,
            inv_idcg,
            backend,
            pair_tiles,
            g_acc,
            h_acc,
        )
    };

    // Cancellation-free per-query L1-log normalization `log2(1 + S) / S` via `ln_1p`,
    // matching LightGBM / XGBoost while remaining smooth and accurate down to subnormal `S`.
    let norm_factor = if sum_lambdas > 0.0 {
        (ln_1p_f64(sum_lambdas) / sum_lambdas) / core::f64::consts::LN_2
    } else {
        1.0 / core::f64::consts::LN_2
    };

    for j in 0..m {
        if weights.is_some() && w0_canon == 0.0 {
            dst_gh[j] = G::default();
        } else {
            let w64 = if weights.is_some() { w0_canon } else { 1.0 };
            let Some(gh) =
                G::from_f64_checked(g_acc[j] * norm_factor * w64, h_acc[j] * norm_factor * w64)
            else {
                return Err(start + j);
            };
            dst_gh[j] = gh;
        }
    }

    Ok(q_sum_w)
}

/// Appends all cross-relevance pairs for a single rank-sorted small query (`m <= SMALL_RANK_MAX_M`)
/// into `mq` (`0`-ULP identical emission order and arithmetic to [`accumulate_lambdarank_pairs`]).
#[inline(always)]
#[allow(clippy::too_many_arguments)]
fn emit_small_lambdarank_pairs<const HAS_SPREAD: bool>(
    outer_limit: usize,
    m: usize,
    ord: &[u8; SMALL_RANK_MAX_M],
    ord_scores: &[f64; SMALL_RANK_MAX_M],
    ord_rels: &[u8; SMALL_RANK_MAX_M],
    unit_discounts: &[f64],
    inv_idcg: f64,
    mq: &mut LambdaRankMultiQueryBatch,
    pair_len: &mut usize,
) {
    let mut cnt = *pair_len;
    for r_a in 0..outer_limit {
        let a = ord[r_a];
        let y_a = ord_rels[r_a];
        let s_a = ord_scores[r_a];
        let d_a = unit_discounts[r_a];
        let gain_a = LAMBDARANK_GAIN_TABLE[y_a as usize];
        for r_b in (r_a + 1)..m {
            let y_b = ord_rels[r_b];
            if y_a == y_b {
                continue;
            }
            let b = ord[r_b];
            let s_b = ord_scores[r_b];
            let gain_b = LAMBDARANK_GAIN_TABLE[y_b as usize];
            let (h_idx, l_idx, gain_diff, raw_ds) = if y_a > y_b {
                (a, b, gain_a - gain_b, s_a - s_b)
            } else {
                (b, a, gain_b - gain_a, s_b - s_a)
            };
            let delta_ndcg = gain_diff * (d_a - unit_discounts[r_b]).abs() * inv_idcg;
            let delta_ndcg_eff = if HAS_SPREAD {
                delta_ndcg / (0.01 + raw_ds.abs())
            } else {
                delta_ndcg
            };
            mq.mq_packed_idx[cnt] = u16::from(h_idx) | (u16::from(l_idx) << 8);
            mq.mq_dndcg[cnt] = delta_ndcg_eff;
            mq.mq_ds[cnt] = LAMBDARANK_SIGMA * raw_ds;
            cnt += 1;
        }
    }
    *pair_len = cnt;
}

/// Evaluates `sigmoid_pair_f64_into_resolved` once across all buffered small-query pairs and
/// reduces each buffered query sequentially into `dst_chunk` (`0`-ULP identical to
/// [`compute_lambdarank_single_query`]).
fn flush_small_query_batch<G: GradSample>(
    batch_q: &mut usize,
    pair_len: &mut usize,
    backend: MathBackend,
    mq: &mut LambdaRankMultiQueryBatch,
    dst_chunk: &mut [G],
) -> core::result::Result<(), usize> {
    let n_q = *batch_q;
    let n_pairs = *pair_len;
    *batch_q = 0;
    *pair_len = 0;
    if n_q == 0 {
        return Ok(());
    }
    if n_pairs > 0 {
        sigmoid_pair_f64_into_resolved(
            &mq.mq_ds[..n_pairs],
            &mut mq.mq_p[..n_pairs],
            &mut mq.mq_q[..n_pairs],
            backend,
        );
    }

    let mut g_acc = [0.0_f64; SMALL_RANK_MAX_M];
    let mut h_acc = [0.0_f64; SMALL_RANK_MAX_M];

    for meta in mq.mq_metas.iter().take(n_q) {
        let m = meta.m as usize;
        g_acc[..m].fill(0.0);
        h_acc[..m].fill(0.0);
        let mut sum_lambdas = 0.0_f64;

        let p_start = meta.pair_start as usize;
        let p_end = meta.pair_end as usize;
        for k in p_start..p_end {
            let packed = mq.mq_packed_idx[k];
            let h_idx = (packed & 0xFF) as usize;
            let l_idx = (packed >> 8) as usize;
            let delta_ndcg_eff = mq.mq_dndcg[k];
            let p_hl = mq.mq_p[k];
            let q_hl = mq.mq_q[k];
            let lambda = -LAMBDARANK_SIGMA * q_hl * delta_ndcg_eff;
            let curv = LAMBDARANK_SIGMA
                * LAMBDARANK_SIGMA
                * (p_hl * q_hl).max(GLM_HESS_FLOOR)
                * delta_ndcg_eff;
            g_acc[h_idx] += lambda;
            g_acc[l_idx] -= lambda;
            h_acc[h_idx] += curv;
            h_acc[l_idx] += curv;
            sum_lambdas += 2.0 * lambda.abs();
        }

        let norm_factor = if sum_lambdas > 0.0 {
            (ln_1p_f64(sum_lambdas) / sum_lambdas) / core::f64::consts::LN_2
        } else {
            1.0 / core::f64::consts::LN_2
        };

        let w64 = meta.w64;
        let dst_q = &mut dst_chunk[meta.dst_offset..meta.dst_offset + m];
        for j in 0..m {
            let Some(gh) = G::from_f64_checked(
                (g_acc[j] * norm_factor) * w64,
                (h_acc[j] * norm_factor) * w64,
            ) else {
                return Err(meta.start + j);
            };
            dst_q[j] = gh;
        }
    }

    Ok(())
}

/// Evaluates a contiguous query range `q_start..q_end` for `LambdaRank` (shared by `1T` and `NT`),
/// batching small queries (`m <= SMALL_RANK_MAX_M`) across up to `SMALL_RANK_BATCH_Q` queries /
/// `MULTI_QUERY_PAIR_CAP` pairs per SIMD `sigmoid_pair_f64_into_resolved` call and delegating
/// large queries (`m > SMALL_RANK_MAX_M`) to [`compute_lambdarank_single_query`].
#[allow(clippy::too_many_arguments)]
fn compute_lambdarank_query_range<G: GradSample>(
    q_start: usize,
    q_end: usize,
    query_offsets: &[usize],
    scores: &[f64],
    targets: FloatSlice<'_>,
    weights: Option<FloatSlice<'_>>,
    ndcg_cut: usize,
    unit_discounts: &[f64],
    backend: MathBackend,
    dst_chunk: &mut [G],
    ts: &mut LambdaRankThreadScratch,
) -> core::result::Result<f64, usize> {
    let base_row = query_offsets[q_start];
    let max_rel_f64 = f64::from(LAMBDARANK_MAX_RELEVANCE);
    let mut range_sum_w = 0.0_f64;
    let mut batch_q = 0usize;
    let mut pair_len = 0usize;

    let mut raw_rels = [0u8; SMALL_RANK_MAX_M];
    let mut ord = [0u8; SMALL_RANK_MAX_M];
    let mut ord_scores = [0.0_f64; SMALL_RANK_MAX_M];
    let mut ord_rels = [0u8; SMALL_RANK_MAX_M];

    for q in q_start..q_end {
        let start = query_offsets[q];
        let end = query_offsets[q + 1];
        let m = end - start;
        let local_start = start - base_row;
        let local_end = end - base_row;

        if m > SMALL_RANK_MAX_M {
            flush_small_query_batch(
                &mut batch_q,
                &mut pair_len,
                backend,
                &mut ts.mq_batch,
                dst_chunk,
            )?;
            let qw = compute_lambdarank_single_query(
                start,
                m,
                scores,
                targets,
                weights,
                ndcg_cut,
                unit_discounts,
                backend,
                &mut dst_chunk[local_start..local_end],
                ts,
            )?;
            range_sum_w += qw;
            continue;
        }

        // Small query path (`m <= 32`):
        // 1. Validate rows `0..m` in ascending order; on invalid row `start + j`, flush any
        //    earlier valid buffered queries first so earliest-bad-row reporting stays exact.
        let mut q_sum_w = 0.0_f64;
        let mut w0_canon = 1.0_f64;
        let mut counts = [0u32; (LAMBDARANK_MAX_RELEVANCE as usize) + 1];
        let mut min_rel = u32::MAX;
        let mut max_rel = 0u32;
        let q_scores = &scores[start..end];

        for j in 0..m {
            let idx = start + j;
            let y64 = targets.at_f64(idx);
            let s = q_scores[j];
            if !y64.is_finite()
                || !s.is_finite()
                || y64 < 0.0
                || y64 > max_rel_f64
                || y64.fract() != 0.0
            {
                flush_small_query_batch(
                    &mut batch_q,
                    &mut pair_len,
                    backend,
                    &mut ts.mq_batch,
                    dst_chunk,
                )?;
                return Err(idx);
            }
            let rel = y64 as u32;
            raw_rels[j] = rel as u8;
            counts[rel as usize] += 1;
            if rel < min_rel {
                min_rel = rel;
            }
            if rel > max_rel {
                max_rel = rel;
            }
            if let Some(ws) = weights {
                let w64 = ws.at_f64(idx);
                if !w64.is_finite() || w64 < 0.0 {
                    flush_small_query_batch(
                        &mut batch_q,
                        &mut pair_len,
                        backend,
                        &mut ts.mq_batch,
                        dst_chunk,
                    )?;
                    return Err(idx);
                }
                let wc = canonicalize_f64(w64);
                if j == 0 {
                    w0_canon = wc;
                } else if wc != w0_canon {
                    flush_small_query_batch(
                        &mut batch_q,
                        &mut pair_len,
                        backend,
                        &mut ts.mq_batch,
                        dst_chunk,
                    )?;
                    return Err(idx);
                }
                q_sum_w += wc;
            } else {
                q_sum_w += 1.0;
            }
        }

        range_sum_w += q_sum_w;

        // 2. Degenerate / 1-row / all-equal / all-zero / zero-weight group => exact (0.0, 0.0),
        //    zero sort or SIMD calls.
        if m <= 1 || min_rel == max_rel || max_rel == 0 || (weights.is_some() && w0_canon == 0.0) {
            dst_chunk[local_start..local_end].fill(G::default());
            continue;
        }
        let idcg = lambdarank_idcg_from_counts(&counts, max_rel, m, ndcg_cut, unit_discounts);
        if idcg <= 0.0 {
            dst_chunk[local_start..local_end].fill(G::default());
            continue;
        }

        // 3. Stable stack insertion sort on `ord = [0..m]` using `total_cmp`: matches
        //    `(score DESC via total_cmp, local_idx ASC)` bit-for-bit including `+0.0` vs `-0.0`.
        for (j, slot) in ord.iter_mut().take(m).enumerate() {
            *slot = j as u8;
        }
        for i in 1..m {
            let key = ord[i];
            let key_s = q_scores[key as usize];
            let mut j = i;
            while j > 0 && q_scores[ord[j - 1] as usize].total_cmp(&key_s).is_lt() {
                ord[j] = ord[j - 1];
                j -= 1;
            }
            ord[j] = key;
        }

        for r in 0..m {
            let idx = ord[r] as usize;
            ord_scores[r] = q_scores[idx];
            ord_rels[r] = raw_rels[idx];
        }

        // 4. Flush pending batch if full or if worst-case query pairs exceed `MULTI_QUERY_PAIR_CAP`.
        let outer_limit = m.min(ndcg_cut);
        let max_q_pairs = outer_limit * m - (outer_limit * (outer_limit + 1)) / 2;
        if batch_q == SMALL_RANK_BATCH_Q || pair_len + max_q_pairs > MULTI_QUERY_PAIR_CAP {
            flush_small_query_batch(
                &mut batch_q,
                &mut pair_len,
                backend,
                &mut ts.mq_batch,
                dst_chunk,
            )?;
        }

        // 5. Append cross-relevance pairs into `ts.mq_batch`.
        let pair_start = pair_len as u16;
        let inv_idcg = 1.0 / idcg;
        let has_score_spread = ord_scores[0] > ord_scores[m - 1];
        if has_score_spread {
            emit_small_lambdarank_pairs::<true>(
                outer_limit,
                m,
                &ord,
                &ord_scores,
                &ord_rels,
                unit_discounts,
                inv_idcg,
                &mut ts.mq_batch,
                &mut pair_len,
            );
        } else {
            emit_small_lambdarank_pairs::<false>(
                outer_limit,
                m,
                &ord,
                &ord_scores,
                &ord_rels,
                unit_discounts,
                inv_idcg,
                &mut ts.mq_batch,
                &mut pair_len,
            );
        }
        let pair_end = pair_len as u16;

        let w64 = if weights.is_some() { w0_canon } else { 1.0 };
        ts.mq_batch.mq_metas[batch_q] = SmallQueryMeta {
            start,
            dst_offset: local_start,
            m: m as u8,
            pair_start,
            pair_end,
            w64,
        };
        batch_q += 1;
    }

    flush_small_query_batch(
        &mut batch_q,
        &mut pair_len,
        backend,
        &mut ts.mq_batch,
        dst_chunk,
    )?;

    Ok(range_sum_w)
}

/// Evaluates one validated `XeNdcg` query `[start .. start + m)` into `dst_gh[0..m]` using the
/// cancellation-free argmax-split 3rd-order Neumann operator (`I + T + T^2`) and stateless
/// per-(iteration, query) PRNG (`0`-ULP `1T == NT`, zero heap allocations).
#[allow(clippy::too_many_arguments)]
fn compute_xendcg_single_query<G: GradSample>(
    query_idx: u64,
    start: usize,
    m: usize,
    scores: &[f64],
    targets: FloatSlice<'_>,
    weights: Option<FloatSlice<'_>>,
    seed: u64,
    iter_idx: u64,
    dst_gh: &mut [G],
    ts: &mut LambdaRankThreadScratch,
) -> core::result::Result<f64, usize> {
    let max_rel_f64 = f64::from(LAMBDARANK_MAX_RELEVANCE);
    let mut q_sum_w = 0.0_f64;
    let mut w0_canon = 1.0_f64;
    let mut min_rel = u32::MAX;
    let mut max_rel = 0u32;
    for j in 0..m {
        let idx = start + j;
        let y64 = targets.at_f64(idx);
        let s = scores[idx];
        if !y64.is_finite() || !s.is_finite() {
            return Err(idx);
        }
        if y64 < 0.0 || y64 > max_rel_f64 || y64.fract() != 0.0 {
            return Err(idx);
        }
        let rel = y64 as u32;
        if rel < min_rel {
            min_rel = rel;
        }
        if rel > max_rel {
            max_rel = rel;
        }
        if let Some(ws) = weights {
            let w64 = ws.at_f64(idx);
            if !w64.is_finite() || w64 < 0.0 {
                return Err(idx);
            }
            let wc = canonicalize_f64(w64);
            if j == 0 {
                w0_canon = wc;
            } else if wc != w0_canon {
                return Err(idx);
            }
            q_sum_w += wc;
        } else {
            q_sum_w += 1.0;
        }
    }

    let w_q = if weights.is_some() { w0_canon } else { 1.0 };
    if m <= 1 || min_rel == max_rel || w_q == 0.0 {
        dst_gh.fill(G::default());
        return Ok(q_sum_w);
    }

    let q_scores = &scores[start..start + m];
    let mut s_max = f64::NEG_INFINITY;
    let mut argmax_k = 0usize;
    for (j, &s) in q_scores.iter().enumerate() {
        if s > s_max {
            s_max = s;
            argmax_k = j;
        }
    }

    let e_buf = &mut ts.discounts[..m];
    let g_acc = &mut ts.g_acc[..m];
    let t_cur = &mut ts.h_acc[..m];
    let t_next = &mut ts.aux_acc[..m];

    let backend = MathBackend::Auto.resolve().unwrap_or(MathBackend::Scalar);
    exp_shifted_f64_into_resolved(q_scores, s_max, e_buf, backend);
    e_buf[argmax_k] = 1.0;
    let mut s_other_e = 0.0_f64;
    for (j, &ej) in e_buf.iter().enumerate() {
        if j != argmax_k {
            s_other_e += ej;
        }
    }
    let z = 1.0 + s_other_e;

    // Target distribution phi_tilde_j = 2^{y_j} - gamma_j with stateless query RNG.
    let mut q_rng = xendcg_query_rng(seed, iter_idx, query_idx);
    let mut s_phi = 0.0_f64;
    for (j, slot) in t_cur.iter_mut().take(m).enumerate() {
        let gamma = q_rng.next_f64();
        let rel = targets.at_f64(start + j) as u32;
        let phi_tilde = ((1u64 << rel) as f64) - gamma;
        *slot = phi_tilde;
        s_phi += phi_tilde;
    }

    // First-order gradient t^(1)_j = rho_j - phi_tilde_j / S_phi.
    for j in 0..m {
        let rho_j = if j == argmax_k { 1.0 / z } else { e_buf[j] / z };
        let t1 = rho_j - t_cur[j] / s_phi;
        t_cur[j] = t1;
        g_acc[j] = t1;
    }

    // When `s_other_e` underflows into subnormal/zero range (`s_max - s_second > ~708.4`),
    // re-shift the non-argmax tail softmax by `s_second = max_{j != argmax_k} q_scores[j]`
    // so `w_tail_i = exp(s_i - s_second) / sum_{j != argmax_k} exp(s_j - s_second)` preserves
    // `sum_{i != argmax_k} w_tail_i == 1`, zero-sum `<g, 1> == 0`, and full 53-bit precision
    // with zero allocations and zero overhead on the normal path.
    let tail_shift: Option<(f64, f64)> = if s_other_e < f64::MIN_POSITIVE {
        let mut s_second = f64::NEG_INFINITY;
        for (j, &s) in q_scores.iter().enumerate() {
            if j != argmax_k && s > s_second {
                s_second = s;
            }
        }
        let mut s_second_sum = 0.0_f64;
        for (j, &s) in q_scores.iter().enumerate() {
            if j != argmax_k {
                s_second_sum += exp_f64(s - s_second);
            }
        }
        Some((s_second, s_second_sum))
    } else {
        None
    };

    // Argmax-split Neumann operator u = T(v) avoiding division by q_{k*} -> 0.
    let apply_neumann = |v: &[f64], u: &mut [f64]| {
        let mut s_other_v = 0.0_f64;
        for j in 0..m {
            if j != argmax_k {
                let q_j = (z - e_buf[j]) / z;
                s_other_v += v[j] / q_j;
            }
        }
        let rho_star = 1.0 / z;
        u[argmax_k] = rho_star * s_other_v;
        let v_star = v[argmax_k];
        for i in 0..m {
            if i != argmax_k {
                let e_i = e_buf[i];
                let rho_i = e_i / z;
                let q_i = (z - e_i) / z;
                let w_tail_i = match tail_shift {
                    Some((s_second, s_second_sum)) => {
                        exp_f64(q_scores[i] - s_second) / s_second_sum
                    }
                    None => e_i / s_other_e,
                };
                u[i] = v_star * w_tail_i + rho_i * (s_other_v - v[i] / q_i);
            }
        }
    };

    // t^(2) = T(t^(1))
    apply_neumann(t_cur, t_next);
    for j in 0..m {
        g_acc[j] += t_next[j];
    }

    // t^(3) = T(t^(2))
    apply_neumann(t_next, t_cur);
    for j in 0..m {
        g_acc[j] += t_cur[j];
    }

    for j in 0..m {
        let (rho_j, q_j) = if j == argmax_k {
            (1.0 / z, s_other_e / z)
        } else {
            let e_j = e_buf[j];
            (e_j / z, (z - e_j) / z)
        };
        let raw_g = g_acc[j];
        let raw_h = (rho_j * q_j).max(GLM_HESS_FLOOR);
        let Some(gh) = G::from_f64_checked(raw_g * w_q, raw_h * w_q) else {
            return Err(start + j);
        };
        dst_gh[j] = gh;
    }

    Ok(q_sum_w)
}

fn diagnose_lambdarank_row_error(
    context: &'static str,
    scores: &[f64],
    targets: FloatSlice<'_>,
    weights: Option<FloatSlice<'_>>,
    query_offsets: &[usize],
    idx: usize,
) -> ArborError {
    let max_rel_f64 = f64::from(LAMBDARANK_MAX_RELEVANCE);
    let y64 = targets.at_f64(idx);
    if !y64.is_finite() {
        return ArborError::InvalidFloat {
            context: "targets",
            index: idx,
            value: y64,
        };
    }
    if y64 < 0.0 || y64 > max_rel_f64 || y64.fract() != 0.0 {
        return ArborError::InvalidData {
            context: "LambdaRank::targets",
            reason: format!(
                "relevance target at index {idx} must be an integer in 0..={LAMBDARANK_MAX_RELEVANCE}, got {y64}"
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
        let w = ws.at_f64(idx);
        if !w.is_finite() || w < 0.0 {
            return ArborError::InvalidFloat {
                context: "weights",
                index: idx,
                value: w,
            };
        }
        let q_pos = query_offsets.partition_point(|&off| off <= idx);
        if q_pos > 0 {
            let q_idx = q_pos - 1;
            let q_start = query_offsets[q_idx];
            let w0 = canonicalize_f64(ws.at_f64(q_start));
            let wc = canonicalize_f64(w);
            if wc != w0 {
                return ArborError::InvalidData {
                    context: "LambdaRank::weights",
                    reason: format!(
                        "query {q_idx} has non-uniform sample weights: row {idx} ({wc}) != row {q_start} ({w0})"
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

/// Cache-line-aligned per-worker query range and disjoint output slice for ranking objectives.
type RankingChunkSlot<'a, G> = CacheLineAligned<Mutex<Option<(usize, usize, &'a mut [G])>>>;

#[allow(clippy::too_many_arguments)]
fn parallel_ranking_gradients_with_scratch<G, F>(
    context: &'static str,
    scores: &[f64],
    targets: FloatSlice<'_>,
    weights: Option<FloatSlice<'_>>,
    groups: &[u32],
    work_cap: usize,
    out_gh: &mut [G],
    scratch: &mut LambdaRankScratch,
    pool: &ThreadPool,
    eval_range: F,
) -> Result<()>
where
    G: GradSample,
    F: Fn(
            usize,
            usize,
            &[usize],
            &[f64],
            &mut [G],
            &mut LambdaRankThreadScratch,
        ) -> core::result::Result<f64, usize>
        + Sync,
{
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
    let max_group_len = scratch.populate_offsets(groups, n)?;

    let num_queries = groups.len();
    let (eff_threads, total_work) = if num_queries < PARALLEL_MIN_QUERIES || pool.num_threads() <= 1
    {
        (1, 0u64)
    } else {
        let mut total_work = 0u64;
        for &g in groups {
            let m = g as usize;
            let w = (m as u64).saturating_mul(m.min(work_cap).max(1) as u64);
            total_work = total_work.saturating_add(w.max(1));
        }
        let work_threads = usize::try_from(total_work / PARALLEL_RANKING_WORK_PER_THREAD)
            .unwrap_or(usize::MAX)
            .max(1);
        let eff = pool
            .num_threads()
            .min(num_queries)
            .min(scratch.max_threads)
            .min(work_threads)
            .clamp(1, MAX_PARALLEL_SLOTS);
        (eff, total_work)
    };

    if eff_threads > scratch.max_threads {
        return Err(ArborError::ShapeMismatch {
            context: "LambdaRankScratch::max_threads",
            expected: scratch.max_threads,
            actual: eff_threads,
        });
    }

    if eff_threads <= 1 {
        let ts = scratch.slots[0]
            .get_mut()
            .unwrap_or_else(|e| e.into_inner());
        let sum_w = match eval_range(
            0,
            num_queries,
            &scratch.query_offsets,
            &scratch.unit_discounts,
            out_gh,
            ts,
        ) {
            Ok(w) => w,
            Err(bad_idx) => {
                return Err(diagnose_lambdarank_row_error(
                    context,
                    scores,
                    targets,
                    weights,
                    &scratch.query_offsets,
                    bad_idx,
                ));
            }
        };
        if weights.is_some() && (!sum_w.is_finite() || sum_w <= 0.0) {
            return Err(ArborError::InvalidData {
                context: "weights",
                reason: format!("total sample weight must be finite and > 0.0, got {sum_w}"),
            });
        }
        return Ok(());
    }

    // Partition queries into dynamic work-balanced chunks weighted by per-query pairwise cost
    // `m * min(m, work_cap)`. Short queries (`max_group_len <= 64`) have low per-query variance
    // and use `2` chunks/worker to cut chunk-claim lock traffic in half; long queries use `4`
    // chunks/worker to absorb P/E-core and uneven-group stragglers while writing strictly
    // disjoint query slices (`0`-ULP `1T == NT`).
    let chunks_per_worker = if max_group_len <= 64 { 2 } else { 4 };
    let target_chunks = eff_threads
        .saturating_mul(chunks_per_worker)
        .min(num_queries)
        .clamp(1, MAX_PARALLEL_SLOTS);

    let mut chunk_slots: [RankingChunkSlot<'_, G>; MAX_PARALLEL_SLOTS] =
        [const { CacheLineAligned::new(Mutex::new(None)) }; MAX_PARALLEL_SLOTS];
    let mut weight_sums: [CacheLineAligned<Mutex<f64>>; MAX_PARALLEL_SLOTS] =
        [const { CacheLineAligned::new(Mutex::new(0.0)) }; MAX_PARALLEL_SLOTS];
    let mut chunk_weights = [0u64; MAX_PARALLEL_SLOTS];
    let mut chunk_order = [0u8; MAX_PARALLEL_SLOTS];

    let mut rest = out_gh;
    let mut q_offset = 0usize;
    let mut rem_work = total_work;
    let mut num_chunks = 0usize;
    for cid in 0..target_chunks {
        if q_offset >= num_queries {
            break;
        }
        let rem_chunks = target_chunks - cid;
        let max_q_end = num_queries - (rem_chunks - 1);
        let (q_end, chunk_w) = if rem_chunks == 1 {
            (num_queries, rem_work)
        } else {
            let target_w = (rem_work / (rem_chunks as u64)).max(1);
            let mut acc_w = 0u64;
            let mut cur_q = q_offset;
            while cur_q < max_q_end {
                let m = groups[cur_q] as usize;
                let qw = (m as u64)
                    .saturating_mul(m.min(work_cap).max(1) as u64)
                    .max(1);
                acc_w = acc_w.saturating_add(qw);
                cur_q += 1;
                if acc_w >= target_w {
                    break;
                }
            }
            rem_work = rem_work.saturating_sub(acc_w);
            (cur_q, acc_w)
        };
        let row_start = scratch.query_offsets[q_offset];
        let row_end = scratch.query_offsets[q_end];
        let (head, tail) = rest.split_at_mut(row_end - row_start);
        *chunk_slots[num_chunks]
            .get_mut()
            .unwrap_or_else(|e| e.into_inner()) = Some((q_offset, q_end, head));
        chunk_weights[num_chunks] = chunk_w;
        chunk_order[num_chunks] = num_chunks as u8;
        num_chunks += 1;
        q_offset = q_end;
        rest = tail;
    }

    // Dynamic LPT chunk order: sort `chunk_order[..num_chunks]` by `(chunk_weights[cid] DESC, cid ASC)`
    // so workers always claim the heaviest query chunks first (`0`-ULP `1T == NT`).
    for i in 1..num_chunks {
        let key = chunk_order[i];
        let key_w = chunk_weights[key as usize];
        let mut j = i;
        while j > 0 {
            let prev = chunk_order[j - 1];
            let prev_w = chunk_weights[prev as usize];
            if prev_w > key_w || (prev_w == key_w && prev < key) {
                break;
            }
            chunk_order[j] = prev;
            j -= 1;
        }
        chunk_order[j] = key;
    }

    let query_offsets = &scratch.query_offsets;
    let unit_discounts = &scratch.unit_discounts;
    let thread_scratches = &scratch.slots;
    let chunk_order_ref = &chunk_order[..num_chunks];
    let next_chunk = AtomicUsize::new(0);
    let first_err = AtomicUsize::new(usize::MAX);
    let active_threads = eff_threads.min(num_chunks);

    pool.broadcast_up_to(active_threads, |tid, _| {
        if tid >= active_threads {
            return;
        }
        let mut ts = thread_scratches[tid]
            .lock()
            .unwrap_or_else(|e| e.into_inner());
        loop {
            let order_idx = next_chunk.fetch_add(1, Ordering::Relaxed);
            if order_idx >= num_chunks {
                return;
            }
            let cid = chunk_order_ref[order_idx] as usize;
            let Some((q_start, q_end, dst_chunk)) = chunk_slots[cid]
                .lock()
                .unwrap_or_else(|e| e.into_inner())
                .take()
            else {
                continue;
            };
            let base_row = query_offsets[q_start];
            // Under LPT ordering, a later chunk in `chunk_order` may have an earlier `base_row`
            // than a heavier chunk that failed; skip only chunks at or after `first_err` and keep
            // checking remaining chunks so global earliest-bad-row diagnosis stays exact.
            if base_row >= first_err.load(Ordering::Relaxed) {
                continue;
            }
            match eval_range(
                q_start,
                q_end,
                query_offsets,
                unit_discounts,
                dst_chunk,
                &mut ts,
            ) {
                Ok(local_w) => {
                    *weight_sums[cid].lock().unwrap_or_else(|e| e.into_inner()) = local_w;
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
            context,
            scores,
            targets,
            weights,
            query_offsets,
            err_idx,
        ));
    }

    if weights.is_some() {
        let mut sum_w = 0.0_f64;
        for w_slot in weight_sums.iter_mut().take(num_chunks) {
            sum_w += *w_slot.get_mut().unwrap_or_else(|e| e.into_inner());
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

/// Internal backend-parameterized entry point for `LambdaRank` gradient evaluation (used by
/// [`compute_lambdarank_gradients_with_scratch_slice`] and `0`-ULP `Scalar == Avx2Fma == Avx512`
/// differential tests).
#[allow(clippy::too_many_arguments)]
fn compute_lambdarank_gradients_with_scratch_slice_backend<G: GradSample>(
    scores: &[f64],
    targets: FloatSlice<'_>,
    weights: Option<FloatSlice<'_>>,
    groups: &[u32],
    ndcg_truncation: u32,
    backend: MathBackend,
    out_gh: &mut [G],
    scratch: &mut LambdaRankScratch,
    pool: &ThreadPool,
) -> Result<()> {
    validate_ndcg_truncation(ndcg_truncation)?;
    let ndcg_cut = ndcg_truncation as usize;
    parallel_ranking_gradients_with_scratch(
        "compute_lambdarank_gradients_with_scratch",
        scores,
        targets,
        weights,
        groups,
        ndcg_cut,
        out_gh,
        scratch,
        pool,
        |q_start, q_end, query_offsets, unit_discounts, dst_chunk, ts| {
            compute_lambdarank_query_range(
                q_start,
                q_end,
                query_offsets,
                scores,
                targets,
                weights,
                ndcg_cut,
                unit_discounts,
                backend,
                dst_chunk,
                ts,
            )
        },
    )
}

/// Computes `LambdaRank` pairwise gradients into `&mut [G]` (`GradHess` or `GradHessF64`) from
/// `FloatSlice` (`f32` or `f64`) targets/weights using pre-allocated [`LambdaRankScratch`] with
/// **zero heap allocations** and `1T == NT` `0`-ULP determinism.
#[allow(clippy::too_many_arguments)]
pub fn compute_lambdarank_gradients_with_scratch_slice<G: GradSample>(
    scores: &[f64],
    targets: FloatSlice<'_>,
    weights: Option<FloatSlice<'_>>,
    groups: &[u32],
    ndcg_truncation: u32,
    out_gh: &mut [G],
    scratch: &mut LambdaRankScratch,
    pool: &ThreadPool,
) -> Result<()> {
    let backend = MathBackend::Auto.resolve().unwrap_or(MathBackend::Scalar);
    compute_lambdarank_gradients_with_scratch_slice_backend(
        scores,
        targets,
        weights,
        groups,
        ndcg_truncation,
        backend,
        out_gh,
        scratch,
        pool,
    )
}

/// Computes `LambdaRank` pairwise gradients and exact `1x` diagonal Hessians (with Burges inverse
/// score-gap weighting and cancellation-free per-query `log2(1 + S) / S` normalization) using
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
    compute_lambdarank_gradients_with_scratch_slice(
        scores,
        FloatSlice::F32(targets),
        weights.map(FloatSlice::F32),
        groups,
        ndcg_truncation,
        out_gh,
        scratch,
        pool,
    )
}

/// Convenience allocating wrapper around [`compute_lambdarank_gradients_with_scratch_slice`].
pub fn compute_lambdarank_gradients_slice<G: GradSample>(
    scores: &[f64],
    targets: FloatSlice<'_>,
    weights: Option<FloatSlice<'_>>,
    groups: &[u32],
    ndcg_truncation: u32,
    out_gh: &mut [G],
    pool: &ThreadPool,
) -> Result<()> {
    validate_ndcg_truncation(ndcg_truncation)?;
    let n = validate_non_empty_targets("compute_lambdarank_gradients", targets)?;
    let max_group_len = validate_lambdarank_targets_and_groups_slice(targets, groups, n)?;
    let mut scratch = LambdaRankScratch::try_new(
        max_group_len,
        groups.len(),
        pool.num_threads().clamp(1, MAX_PARALLEL_SLOTS),
    )?;
    compute_lambdarank_gradients_with_scratch_slice(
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
    compute_lambdarank_gradients_slice(
        scores,
        FloatSlice::F32(targets),
        weights.map(FloatSlice::F32),
        groups,
        ndcg_truncation,
        out_gh,
        pool,
    )
}

/// Computes `XeNdcg` listwise gradients and Hessians into `&mut [G]` (`GradHess` or `GradHessF64`)
/// using pre-allocated [`LambdaRankScratch`] with **zero heap allocations**, argmax-split
/// 3rd-order Neumann operator (`NaN`-free under extreme saturation), and `0`-ULP `1T == NT`
/// determinism via [`xendcg_query_rng`].
#[allow(clippy::too_many_arguments)]
pub fn compute_xendcg_gradients_with_scratch<G: GradSample>(
    scores: &[f64],
    targets: FloatSlice<'_>,
    weights: Option<FloatSlice<'_>>,
    groups: &[u32],
    seed: u64,
    iter_idx: u64,
    out_gh: &mut [G],
    scratch: &mut LambdaRankScratch,
    pool: &ThreadPool,
) -> Result<()> {
    parallel_ranking_gradients_with_scratch(
        "compute_xendcg_gradients_with_scratch",
        scores,
        targets,
        weights,
        groups,
        1,
        out_gh,
        scratch,
        pool,
        |q_start, q_end, query_offsets, _unit_discounts, dst_chunk, ts| {
            let base_row = query_offsets[q_start];
            let mut local_w = 0.0_f64;
            for q in q_start..q_end {
                let start = query_offsets[q];
                let end = query_offsets[q + 1];
                let local_start = start - base_row;
                let local_end = end - base_row;
                let qw = compute_xendcg_single_query(
                    q as u64,
                    start,
                    end - start,
                    scores,
                    targets,
                    weights,
                    seed,
                    iter_idx,
                    &mut dst_chunk[local_start..local_end],
                    ts,
                )?;
                local_w += qw;
            }
            Ok(local_w)
        },
    )
}

/// Convenience allocating wrapper around [`compute_xendcg_gradients_with_scratch`].
#[allow(clippy::too_many_arguments)]
pub fn compute_xendcg_gradients<G: GradSample>(
    scores: &[f64],
    targets: FloatSlice<'_>,
    weights: Option<FloatSlice<'_>>,
    groups: &[u32],
    seed: u64,
    iter_idx: u64,
    out_gh: &mut [G],
    pool: &ThreadPool,
) -> Result<()> {
    let n = validate_non_empty_targets("compute_xendcg_gradients", targets)?;
    let max_group_len = validate_lambdarank_targets_and_groups_slice(targets, groups, n)?;
    let mut scratch = LambdaRankScratch::try_new(
        max_group_len,
        groups.len(),
        pool.num_threads().clamp(1, MAX_PARALLEL_SLOTS),
    )?;
    compute_xendcg_gradients_with_scratch(
        scores,
        targets,
        weights,
        groups,
        seed,
        iter_idx,
        out_gh,
        &mut scratch,
        pool,
    )
}

/// Evaluates weighted mean squared error from `FloatSlice` (`f32` or `f64`) targets/weights
/// (`1T == NT` bit-identical).
pub fn eval_l2_mse_slice(
    scores: &[f64],
    targets: FloatSlice<'_>,
    weights: Option<FloatSlice<'_>>,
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

/// Evaluates weighted mean squared error `sum(w_i * (f_i - y_i)^2) / sum(w_i)` using
/// fixed-block deterministic reduction (`1T == NT` bit-identical).
pub fn eval_l2_mse(
    scores: &[f64],
    targets: &[f32],
    weights: Option<&[f32]>,
    determinism: &DeterminismConfig,
    pool: &ThreadPool,
) -> Result<f64> {
    eval_l2_mse_slice(
        scores,
        FloatSlice::F32(targets),
        weights.map(FloatSlice::F32),
        determinism,
        pool,
    )
}

/// Evaluates weighted mean absolute error from `FloatSlice` (`f32` or `f64`) targets/weights
/// (`1T == NT` bit-identical).
pub fn eval_l1_mae_slice(
    scores: &[f64],
    targets: FloatSlice<'_>,
    weights: Option<FloatSlice<'_>>,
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

/// Evaluates weighted mean absolute error `sum(w_i * |f_i - y_i|) / sum(w_i)` using
/// fixed-block deterministic reduction (`1T == NT` bit-identical).
pub fn eval_l1_mae(
    scores: &[f64],
    targets: &[f32],
    weights: Option<&[f32]>,
    determinism: &DeterminismConfig,
    pool: &ThreadPool,
) -> Result<f64> {
    eval_l1_mae_slice(
        scores,
        FloatSlice::F32(targets),
        weights.map(FloatSlice::F32),
        determinism,
        pool,
    )
}

/// Evaluates weighted MAPE loss `sum(w_i * |f_i - y_i| / max(1.0, |y_i|)) / sum(w_i)` using
/// fixed-block deterministic reduction (`1T == NT` `0`-ULP bit-identical).
pub fn eval_mape_loss(
    scores: &[f64],
    targets: FloatSlice<'_>,
    weights: Option<FloatSlice<'_>>,
    determinism: &DeterminismConfig,
    pool: &ThreadPool,
) -> Result<f64> {
    eval_scalar_loss_wave(
        GradObjective::Mape,
        scores,
        targets,
        weights,
        determinism,
        pool,
    )
}

/// Evaluates weighted Huber loss from `FloatSlice` (`f32` or `f64`) targets/weights
/// (`1T == NT` bit-identical).
pub fn eval_huber_loss_slice(
    scores: &[f64],
    targets: FloatSlice<'_>,
    weights: Option<FloatSlice<'_>>,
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
    eval_huber_loss_slice(
        scores,
        FloatSlice::F32(targets),
        weights.map(FloatSlice::F32),
        delta,
        determinism,
        pool,
    )
}

/// Evaluates weighted quantile (pinball) loss from `FloatSlice` (`f32` or `f64`) targets/weights
/// (`1T == NT` bit-identical).
pub fn eval_quantile_loss_slice(
    scores: &[f64],
    targets: FloatSlice<'_>,
    weights: Option<FloatSlice<'_>>,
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
    eval_quantile_loss_slice(
        scores,
        FloatSlice::F32(targets),
        weights.map(FloatSlice::F32),
        alpha,
        determinism,
        pool,
    )
}

/// Evaluates weighted clamped log-link Poisson negative log-likelihood from `FloatSlice`
/// (`f32` or `f64`) targets/weights (`1T == NT` bit-identical).
pub fn eval_poisson_loss_slice(
    scores: &[f64],
    targets: FloatSlice<'_>,
    weights: Option<FloatSlice<'_>>,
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

/// Evaluates weighted clamped log-link Poisson negative log-likelihood
/// `sum(w_i * (exp(f_c) - y_i * f_c)) / sum(w_i)` (`1T == NT` bit-identical).
pub fn eval_poisson_loss(
    scores: &[f64],
    targets: &[f32],
    weights: Option<&[f32]>,
    determinism: &DeterminismConfig,
    pool: &ThreadPool,
) -> Result<f64> {
    eval_poisson_loss_slice(
        scores,
        FloatSlice::F32(targets),
        weights.map(FloatSlice::F32),
        determinism,
        pool,
    )
}

/// Evaluates weighted clamped log-link Tweedie negative log-likelihood from `FloatSlice`
/// (`f32` or `f64`) targets/weights (`1T == NT` bit-identical).
pub fn eval_tweedie_loss_slice(
    scores: &[f64],
    targets: FloatSlice<'_>,
    weights: Option<FloatSlice<'_>>,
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
    eval_tweedie_loss_slice(
        scores,
        FloatSlice::F32(targets),
        weights.map(FloatSlice::F32),
        variance_power,
        determinism,
        pool,
    )
}

/// Evaluates weighted binary cross-entropy loss from raw margins and `FloatSlice` (`f32` or `f64`)
/// targets/weights (`1T == NT` bit-identical).
pub fn eval_binary_logloss_raw_slice(
    raw_scores: &[f64],
    targets: FloatSlice<'_>,
    weights: Option<FloatSlice<'_>>,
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

/// Evaluates weighted binary cross-entropy loss from raw margins `f_i` using
/// [`binary_logloss_sample`] and fixed-block deterministic reduction (`1T == NT` bit-identical).
pub fn eval_binary_logloss_raw(
    raw_scores: &[f64],
    targets: &[f32],
    weights: Option<&[f32]>,
    determinism: &DeterminismConfig,
    pool: &ThreadPool,
) -> Result<f64> {
    eval_binary_logloss_raw_slice(
        raw_scores,
        FloatSlice::F32(targets),
        weights.map(FloatSlice::F32),
        determinism,
        pool,
    )
}

/// Evaluates an L1d-tiled `MulticlassSoftmax` loss block `[start .. end)` (`0` heap allocs,
/// `0`-ULP parity with [`multiclass_softmax_loss_sample`]).
fn eval_multiclass_softmax_loss_block(
    raw_scores: &[f64],
    targets: FloatSlice<'_>,
    weights: Option<FloatSlice<'_>>,
    k_total: usize,
    start: usize,
    end: usize,
) -> core::result::Result<(f64, f64, f64), usize> {
    let backend = MathBackend::Auto.resolve().unwrap_or(MathBackend::Scalar);
    let k_f64 = k_total as f64;
    let mut b_loss = 0.0_f64;
    let mut b_w = 0.0_f64;

    if k_total <= MC_ROW_BATCH_MAX_K {
        let max_rows = (MATH_TILE_LEN / k_total).clamp(1, MC_MAX_BATCH_ROWS);
        let mut diff_tile = [0.0_f64; MATH_TILE_LEN];
        let mut exp_tile = [0.0_f64; MATH_TILE_LEN];
        let mut max_tile = [0.0_f64; MC_MAX_BATCH_ROWS];
        let mut argmax_tile = [0u8; MC_MAX_BATCH_ROWS];
        let mut y_tile = [0u8; MC_MAX_BATCH_ROWS];
        let mut w_tile = [0.0_f64; MC_MAX_BATCH_ROWS];
        let mut ln1p_in = [0.0_f64; MC_MAX_BATCH_ROWS];
        let mut ln1p_out = [0.0_f64; MC_MAX_BATCH_ROWS];
        let mut ln1p_row = [0u8; MC_MAX_BATCH_ROWS];
        let mut ln_in = [0.0_f64; MC_MAX_BATCH_ROWS];
        let mut ln_out = [0.0_f64; MC_MAX_BATCH_ROWS];
        let mut ln_row = [0u8; MC_MAX_BATCH_ROWS];
        let mut row_loss = [0.0_f64; MC_MAX_BATCH_ROWS];

        let mut tile_row = start;
        while tile_row < end {
            let m_rows = (end - tile_row).min(max_rows);
            for r in 0..m_rows {
                let row = tile_row + r;
                let y64 = targets.at_f64(row);
                if !y64.is_finite() || y64 < 0.0 || y64 >= k_f64 || y64.fract() != 0.0 {
                    return Err(row);
                }
                let row_scores = &raw_scores[row * k_total..(row + 1) * k_total];
                if row_scores.iter().any(|&s| !s.is_finite()) {
                    return Err(row);
                }
                let w64 = match weights {
                    Some(ws) => {
                        let w = ws.at_f64(row);
                        if !w.is_finite() || w < 0.0 {
                            return Err(row);
                        }
                        w
                    }
                    None => 1.0,
                };
                y_tile[r] = y64 as u8;
                w_tile[r] = w64;

                let mut max_score = f64::NEG_INFINITY;
                let mut argmax_k = 0usize;
                for (k, &s) in row_scores.iter().enumerate() {
                    if s > max_score {
                        max_score = s;
                        argmax_k = k;
                    }
                }
                max_tile[r] = max_score;
                argmax_tile[r] = argmax_k as u8;
                let base_idx = r * k_total;
                for k in 0..k_total {
                    diff_tile[base_idx + k] = row_scores[k] - max_score;
                }
            }

            let total_logits = m_rows * k_total;
            exp_f64_into_resolved(
                &diff_tile[..total_logits],
                &mut exp_tile[..total_logits],
                backend,
            );

            let mut n_ln1p = 0usize;
            let mut n_ln = 0usize;
            for r in 0..m_rows {
                if w_tile[r] <= 0.0 {
                    continue;
                }
                let argmax_k = argmax_tile[r] as usize;
                let true_class = y_tile[r] as usize;
                let row_exp = &exp_tile[r * k_total..(r + 1) * k_total];
                let mut sum_non_argmax = 0.0_f64;
                for (k, &e_k) in row_exp.iter().enumerate() {
                    if k != argmax_k {
                        sum_non_argmax += e_k;
                    }
                }
                if true_class == argmax_k {
                    ln1p_in[n_ln1p] = sum_non_argmax;
                    ln1p_row[n_ln1p] = r as u8;
                    n_ln1p += 1;
                } else {
                    ln_in[n_ln] = 1.0 + sum_non_argmax;
                    ln_row[n_ln] = r as u8;
                    n_ln += 1;
                }
            }
            if n_ln1p > 0 {
                ln_1p_f64_into_resolved(&ln1p_in[..n_ln1p], &mut ln1p_out[..n_ln1p], backend);
                for j in 0..n_ln1p {
                    row_loss[ln1p_row[j] as usize] = ln1p_out[j];
                }
            }
            if n_ln > 0 {
                ln_f64_into_resolved(&ln_in[..n_ln], &mut ln_out[..n_ln], backend);
                for j in 0..n_ln {
                    let r = ln_row[j] as usize;
                    let row = tile_row + r;
                    let true_class = y_tile[r] as usize;
                    let f_true = raw_scores[row * k_total + true_class];
                    let max_score = max_tile[r];
                    row_loss[r] = if f_true == max_score {
                        ln_out[j]
                    } else {
                        ln_out[j] + (max_score - f_true)
                    };
                }
            }

            for r in 0..m_rows {
                let w64 = w_tile[r];
                if w64 > 0.0 {
                    b_loss += w64 * row_loss[r];
                    b_w += w64;
                }
            }

            tile_row += m_rows;
        }
    } else {
        let mut exp_tile = [0.0_f64; MATH_TILE_LEN];
        for row in start..end {
            let y64 = targets.at_f64(row);
            if !y64.is_finite() || y64 < 0.0 || y64 >= k_f64 || y64.fract() != 0.0 {
                return Err(row);
            }
            let true_class = y64 as usize;
            let row_scores = &raw_scores[row * k_total..(row + 1) * k_total];
            if row_scores.iter().any(|&s| !s.is_finite()) {
                return Err(row);
            }
            let w64 = match weights {
                Some(ws) => {
                    let w = ws.at_f64(row);
                    if !w.is_finite() || w < 0.0 {
                        return Err(row);
                    }
                    w
                }
                None => 1.0,
            };
            if w64 > 0.0 {
                let mut max_score = f64::NEG_INFINITY;
                let mut argmax_k = 0usize;
                for (k, &s) in row_scores.iter().enumerate() {
                    if s > max_score {
                        max_score = s;
                        argmax_k = k;
                    }
                }
                let mut sum_non_argmax = 0.0_f64;
                let mut k_off = 0usize;
                while k_off < k_total {
                    let m_k = (k_total - k_off).min(MATH_TILE_LEN);
                    exp_shifted_f64_into_resolved(
                        &row_scores[k_off..k_off + m_k],
                        max_score,
                        &mut exp_tile[..m_k],
                        backend,
                    );
                    for (j, &e_j) in exp_tile.iter().enumerate().take(m_k) {
                        if k_off + j != argmax_k {
                            sum_non_argmax += e_j;
                        }
                    }
                    k_off += m_k;
                }
                let sample = if true_class == argmax_k {
                    ln_1p_f64(sum_non_argmax)
                } else {
                    let z = 1.0 + sum_non_argmax;
                    let f_true = row_scores[true_class];
                    if f_true == max_score {
                        ln_f64(z)
                    } else {
                        ln_f64(z) + (max_score - f_true)
                    }
                };
                b_loss += w64 * sample;
                b_w += w64;
            }
        }
    }

    Ok((b_loss, b_w, 0.0))
}

/// Evaluates an L1d-tiled `MulticlassOva` loss block `[start .. end)` (`0` heap allocs,
/// `0`-ULP parity with [`multiclass_ova_loss_sample`]).
fn eval_multiclass_ova_loss_block(
    raw_scores: &[f64],
    targets: FloatSlice<'_>,
    weights: Option<FloatSlice<'_>>,
    k_total: usize,
    start: usize,
    end: usize,
) -> core::result::Result<(f64, f64, f64), usize> {
    let backend = MathBackend::Auto.resolve().unwrap_or(MathBackend::Scalar);
    let k_f64 = k_total as f64;
    let mut neg_abs_tile = [0.0_f64; MATH_TILE_LEN];
    let mut exp_tile = [0.0_f64; MATH_TILE_LEN];
    let mut ln1p_tile = [0.0_f64; MATH_TILE_LEN];
    let mut b_loss = 0.0_f64;
    let mut b_w = 0.0_f64;

    if k_total <= MATH_TILE_LEN {
        let max_rows = (MATH_TILE_LEN / k_total).clamp(1, MC_MAX_BATCH_ROWS);
        let mut y_tile = [0usize; MC_MAX_BATCH_ROWS];
        let mut w_tile = [0.0_f64; MC_MAX_BATCH_ROWS];
        let mut tile_row = start;
        while tile_row < end {
            let m_rows = (end - tile_row).min(max_rows);
            for r in 0..m_rows {
                let row = tile_row + r;
                let y64 = targets.at_f64(row);
                if !y64.is_finite() || y64 < 0.0 || y64 >= k_f64 || y64.fract() != 0.0 {
                    return Err(row);
                }
                let row_scores = &raw_scores[row * k_total..(row + 1) * k_total];
                if row_scores.iter().any(|&s| !s.is_finite()) {
                    return Err(row);
                }
                let w64 = match weights {
                    Some(ws) => {
                        let w = ws.at_f64(row);
                        if !w.is_finite() || w < 0.0 {
                            return Err(row);
                        }
                        w
                    }
                    None => 1.0,
                };
                y_tile[r] = y64 as usize;
                w_tile[r] = w64;
            }
            let total_logits = m_rows * k_total;
            let flat_scores = &raw_scores[tile_row * k_total..(tile_row + m_rows) * k_total];
            for (j, &s) in flat_scores.iter().enumerate() {
                neg_abs_tile[j] = f64::from_bits(s.to_bits() | 0x8000_0000_0000_0000);
            }
            exp_f64_into_resolved(
                &neg_abs_tile[..total_logits],
                &mut exp_tile[..total_logits],
                backend,
            );
            ln_1p_f64_into_resolved(
                &exp_tile[..total_logits],
                &mut ln1p_tile[..total_logits],
                backend,
            );

            for r in 0..m_rows {
                let w64 = w_tile[r];
                if w64 > 0.0 {
                    let true_class = y_tile[r];
                    let base = r * k_total;
                    let mut sum = 0.0_f64;
                    for k in 0..k_total {
                        let s = flat_scores[base + k];
                        let z = if k == true_class { 1.0 } else { 0.0 };
                        let term = if s >= 0.0 {
                            (1.0 - z) * s + ln1p_tile[base + k]
                        } else {
                            (-z) * s + ln1p_tile[base + k]
                        };
                        sum += term;
                    }
                    b_loss += w64 * sum;
                    b_w += w64;
                }
            }
            tile_row += m_rows;
        }
    } else {
        for row in start..end {
            let y64 = targets.at_f64(row);
            if !y64.is_finite() || y64 < 0.0 || y64 >= k_f64 || y64.fract() != 0.0 {
                return Err(row);
            }
            let true_class = y64 as usize;
            let row_scores = &raw_scores[row * k_total..(row + 1) * k_total];
            if row_scores.iter().any(|&s| !s.is_finite()) {
                return Err(row);
            }
            let w64 = match weights {
                Some(ws) => {
                    let w = ws.at_f64(row);
                    if !w.is_finite() || w < 0.0 {
                        return Err(row);
                    }
                    w
                }
                None => 1.0,
            };
            if w64 > 0.0 {
                let mut sum = 0.0_f64;
                let mut k_off = 0usize;
                while k_off < k_total {
                    let m_k = (k_total - k_off).min(MATH_TILE_LEN);
                    let chunk = &row_scores[k_off..k_off + m_k];
                    for (j, &s) in chunk.iter().enumerate() {
                        neg_abs_tile[j] = f64::from_bits(s.to_bits() | 0x8000_0000_0000_0000);
                    }
                    exp_f64_into_resolved(&neg_abs_tile[..m_k], &mut exp_tile[..m_k], backend);
                    ln_1p_f64_into_resolved(&exp_tile[..m_k], &mut ln1p_tile[..m_k], backend);
                    for j in 0..m_k {
                        let k = k_off + j;
                        let s = chunk[j];
                        let z = if k == true_class { 1.0 } else { 0.0 };
                        sum += if s >= 0.0 {
                            (1.0 - z) * s + ln1p_tile[j]
                        } else {
                            (-z) * s + ln1p_tile[j]
                        };
                    }
                    k_off += m_k;
                }
                b_loss += w64 * sum;
                b_w += w64;
            }
        }
    }

    Ok((b_loss, b_w, 0.0))
}

#[allow(clippy::too_many_arguments)]
fn eval_multiclass_loss_tiled(
    context: &'static str,
    targets_context: &'static str,
    kind: MulticlassGradKind,
    raw_scores: &[f64],
    targets: FloatSlice<'_>,
    weights: Option<FloatSlice<'_>>,
    num_classes: u32,
    determinism: &DeterminismConfig,
    pool: &ThreadPool,
) -> Result<f64> {
    determinism.validate()?;
    validate_num_classes(num_classes)?;
    let n = validate_non_empty_targets(context, targets)?;
    let k_total = num_classes as usize;
    check_slice_shape(context, raw_scores.len(), n, k_total)?;
    validate_optional_weights_len(weights, n)?;

    let (sum_loss, sum_w, _) = wave_reduce_3(
        n,
        determinism.deterministic_row_block_size,
        pool,
        |start, end| match kind {
            MulticlassGradKind::Softmax => eval_multiclass_softmax_loss_block(
                raw_scores, targets, weights, k_total, start, end,
            ),
            MulticlassGradKind::Ova => {
                eval_multiclass_ova_loss_block(raw_scores, targets, weights, k_total, start, end)
            }
        },
        |bad_row| {
            diagnose_multiclass_error(
                context,
                targets_context,
                raw_scores,
                targets,
                weights,
                num_classes,
                bad_row,
            )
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
            context,
            reason: format!("computed multiclass loss is non-finite: {loss}"),
        });
    }
    Ok(loss)
}

/// Evaluates weighted cancellation-free multiclass softmax cross-entropy loss from `FloatSlice`
/// (`f32` or `f64`) targets/weights (`1T == NT` `0`-ULP bit-identical, zero heap allocations).
pub fn eval_multiclass_softmax_loss_slice(
    raw_scores: &[f64],
    targets: FloatSlice<'_>,
    weights: Option<FloatSlice<'_>>,
    num_classes: u32,
    determinism: &DeterminismConfig,
    pool: &ThreadPool,
) -> Result<f64> {
    eval_multiclass_loss_tiled(
        "eval_multiclass_softmax_loss",
        "MulticlassSoftmax::targets",
        MulticlassGradKind::Softmax,
        raw_scores,
        targets,
        weights,
        num_classes,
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
    eval_multiclass_softmax_loss_slice(
        raw_scores,
        FloatSlice::F32(targets),
        weights.map(FloatSlice::F32),
        num_classes,
        determinism,
        pool,
    )
}

/// Evaluates weighted cancellation-free multiclass one-vs-all cross-entropy loss from row-major
/// raw margins `scores[row * num_classes + k]` and `FloatSlice` (`f32` or `f64`) targets/weights
/// (`1T == NT` `0`-ULP bit-identical, zero heap allocations).
pub fn eval_multiclass_ova_loss(
    raw_scores: &[f64],
    targets: FloatSlice<'_>,
    weights: Option<FloatSlice<'_>>,
    num_classes: u32,
    determinism: &DeterminismConfig,
    pool: &ThreadPool,
) -> Result<f64> {
    eval_multiclass_loss_tiled(
        "eval_multiclass_ova_loss",
        "MulticlassOva::targets",
        MulticlassGradKind::Ova,
        raw_scores,
        targets,
        weights,
        num_classes,
        determinism,
        pool,
    )
}

/// Evaluates `1.0 - weighted_mean_NDCG` in `[0.0, 1.0]` with optional truncation cutoff
/// (`None` => full-group NDCG, `Some(k >= 1)` => NDCG@k) from `FloatSlice` (`f32` or `f64`)
/// targets/weights using pre-allocated [`LambdaRankScratch`] with **zero heap allocations**
/// and `1T == NT` `0`-ULP bit-identity.
///
/// Queries with `max(y_i) == 0` (no relevant documents) carry canonical `NDCG = 1.0`.
#[allow(clippy::too_many_arguments)]
pub fn eval_ndcg_loss_with_scratch(
    scores: &[f64],
    targets: FloatSlice<'_>,
    weights: Option<FloatSlice<'_>>,
    groups: &[u32],
    ndcg_truncation: Option<u32>,
    determinism: &DeterminismConfig,
    scratch: &mut LambdaRankScratch,
    pool: &ThreadPool,
) -> Result<f64> {
    const CTX: &str = "eval_ndcg_loss_with_scratch";
    determinism.validate()?;
    let ndcg_cut = match ndcg_truncation {
        Some(k) => {
            validate_ndcg_truncation(k)?;
            k as usize
        }
        None => usize::MAX,
    };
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
    // Derive a strictly thread-count-independent row budget per deterministic query block so
    // ranking workloads (e.g. 800 queries x 20 rows = 16,000 rows) saturate all threads across
    // `1T..NT` while guaranteeing exact `0`-ULP `1T == NT` reduction order and zero allocations.
    let target_block_rows = (determinism.deterministic_row_block_size / 4).max(1);
    let wave_width = pool
        .num_threads()
        .min(scratch.max_threads)
        .min(MAX_PARALLEL_SLOTS);
    let max_rel_f64 = f64::from(LAMBDARANK_MAX_RELEVANCE);

    let eval_q_block = |q_start: usize,
                        q_end: usize,
                        query_offsets: &[usize],
                        unit_discounts: &[f64],
                        ts: &mut LambdaRankThreadScratch|
     -> core::result::Result<(f64, f64), usize> {
        let mut b_w_ndcg = 0.0_f64;
        let mut b_w = 0.0_f64;
        for q in q_start..q_end {
            let start = query_offsets[q];
            let end = query_offsets[q + 1];
            let m = end - start;
            let q_scores = &scores[start..end];
            let raw_rels = &mut ts.raw_rels[..m];
            let mut counts = [0u32; (LAMBDARANK_MAX_RELEVANCE as usize) + 1];
            let mut max_rel = 0u32;
            let mut w0_canon = 1.0_f64;
            for j in 0..m {
                let idx = start + j;
                let y64 = targets.at_f64(idx);
                let s = q_scores[j];
                if !y64.is_finite() || !s.is_finite() {
                    return Err(idx);
                }
                if y64 < 0.0 || y64 > max_rel_f64 || y64.fract() != 0.0 {
                    return Err(idx);
                }
                let rel = y64 as u32;
                raw_rels[j] = rel as u8;
                counts[rel as usize] += 1;
                if rel > max_rel {
                    max_rel = rel;
                }
                if let Some(ws) = weights {
                    let w64 = ws.at_f64(idx);
                    if !w64.is_finite() || w64 < 0.0 {
                        return Err(idx);
                    }
                    let wc = canonicalize_f64(w64);
                    if j == 0 {
                        w0_canon = wc;
                    } else if wc != w0_canon {
                        return Err(idx);
                    }
                }
            }
            let w_q = if weights.is_some() { w0_canon } else { 1.0 };
            if w_q == 0.0 {
                continue;
            }
            let idcg = lambdarank_idcg_from_counts(&counts, max_rel, m, ndcg_cut, unit_discounts);
            let ndcg = if max_rel == 0 || idcg <= 0.0 {
                1.0
            } else {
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
                    let rel = raw_rels[local_idx as usize];
                    if rel > 0 {
                        dcg += LAMBDARANK_GAIN_TABLE[rel as usize] * unit_discounts[r];
                    }
                }
                (dcg / idcg).clamp(0.0, 1.0)
            };
            b_w_ndcg += w_q * ndcg;
            b_w += w_q;
        }
        Ok((b_w_ndcg, b_w))
    };

    let next_det_q_block = |q_cursor: &mut usize| -> Option<(usize, usize)> {
        let q_start = *q_cursor;
        if q_start >= num_queries {
            return None;
        }
        let mut q_end = q_start;
        let mut block_rows = 0usize;
        while q_end < num_queries {
            let m = groups[q_end] as usize;
            block_rows = block_rows.saturating_add(m);
            q_end += 1;
            if block_rows >= target_block_rows {
                break;
            }
        }
        *q_cursor = q_end;
        Some((q_start, q_end))
    };

    let (sum_w_ndcg, sum_w_q) = if num_queries < PARALLEL_MIN_QUERIES || wave_width <= 1 {
        let mut ts = scratch.slots[0].lock().unwrap_or_else(|e| e.into_inner());
        let unit_discounts = &scratch.unit_discounts;
        let mut acc_ndcg = 0.0_f64;
        let mut acc_w = 0.0_f64;
        let mut q_cursor = 0usize;
        while let Some((q_start, q_end)) = next_det_q_block(&mut q_cursor) {
            match eval_q_block(
                q_start,
                q_end,
                &scratch.query_offsets,
                unit_discounts,
                &mut ts,
            ) {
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
        let unit_discounts = &scratch.unit_discounts;
        let thread_scratches = &scratch.slots;

        let mut acc_ndcg = 0.0_f64;
        let mut acc_w = 0.0_f64;
        let mut q_cursor = 0usize;
        let mut wave_ranges = [(0usize, 0usize); MAX_PARALLEL_SLOTS];
        while q_cursor < num_queries {
            let mut wave_len = 0usize;
            while wave_len < MAX_PARALLEL_SLOTS {
                if let Some(range) = next_det_q_block(&mut q_cursor) {
                    wave_ranges[wave_len] = range;
                    wave_len += 1;
                } else {
                    break;
                }
            }
            if wave_len == 1 {
                let (q_start, q_end) = wave_ranges[0];
                let mut ts = thread_scratches[0]
                    .lock()
                    .unwrap_or_else(|e| e.into_inner());
                match eval_q_block(q_start, q_end, query_offsets, unit_discounts, &mut ts) {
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
                            query_offsets,
                            bad_idx,
                        ));
                    }
                }
                continue;
            }

            let next_block = AtomicUsize::new(0);
            let first_err = AtomicUsize::new(usize::MAX);
            let eff_threads = wave_width.min(wave_len);
            let active_ranges = &wave_ranges[..wave_len];

            pool.broadcast_up_to(eff_threads, |tid, _| {
                if tid >= eff_threads {
                    return;
                }
                let mut ts = thread_scratches[tid]
                    .lock()
                    .unwrap_or_else(|e| e.into_inner());
                loop {
                    let b_idx = next_block.fetch_add(1, Ordering::Relaxed);
                    if b_idx >= wave_len {
                        return;
                    }
                    let (q_start, q_end) = active_ranges[b_idx];
                    if query_offsets[q_start] >= first_err.load(Ordering::Relaxed) {
                        return;
                    }
                    match eval_q_block(q_start, q_end, query_offsets, unit_discounts, &mut ts) {
                        Ok(vals) => {
                            *wave_slots[b_idx].lock().unwrap_or_else(|e| e.into_inner()) = vals;
                        }
                        Err(bad_idx) => {
                            first_err.fetch_min(bad_idx, Ordering::Relaxed);
                            return;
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
            reason: format!("computed NDCG loss is non-finite: {loss}"),
        });
    }
    Ok(loss)
}

/// Convenience allocating wrapper around [`eval_ndcg_loss_with_scratch`].
pub fn eval_ndcg_loss(
    scores: &[f64],
    targets: FloatSlice<'_>,
    weights: Option<FloatSlice<'_>>,
    groups: &[u32],
    ndcg_truncation: Option<u32>,
    determinism: &DeterminismConfig,
    pool: &ThreadPool,
) -> Result<f64> {
    determinism.validate()?;
    if let Some(k) = ndcg_truncation {
        validate_ndcg_truncation(k)?;
    }
    let n = validate_non_empty_targets("eval_ndcg_loss", targets)?;
    let max_group_len = validate_lambdarank_targets_and_groups_slice(targets, groups, n)?;
    let mut scratch = LambdaRankScratch::try_new(
        max_group_len,
        groups.len(),
        pool.num_threads().clamp(1, MAX_PARALLEL_SLOTS),
    )?;
    eval_ndcg_loss_with_scratch(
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
    eval_ndcg_loss_with_scratch(
        scores,
        FloatSlice::F32(targets),
        weights.map(FloatSlice::F32),
        groups,
        Some(ndcg_truncation),
        determinism,
        scratch,
        pool,
    )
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
    eval_ndcg_loss(
        scores,
        FloatSlice::F32(targets),
        weights.map(FloatSlice::F32),
        groups,
        Some(ndcg_truncation),
        determinism,
        pool,
    )
}

// ============================================================================
// v0.3 Objectives: Gamma, MultiRMSE, MultiQuantile, NormalNLL
// ============================================================================

/// Computes the closed-form log-link initial score `ln(weighted_mean(y))` for `Gamma`
/// regression (`y_i > 0.0`, `1T == NT` `0`-ULP bit-identical across `1e-50..1e13` scales).
pub fn gamma_init_score_slice(
    targets: FloatSlice<'_>,
    weights: Option<FloatSlice<'_>>,
    determinism: &DeterminismConfig,
    pool: &ThreadPool,
) -> Result<f64> {
    const CTX: &str = "gamma_init_score";
    determinism.validate()?;
    let n = validate_non_empty_targets(CTX, targets)?;
    validate_strictly_positive_targets_slice(targets, n, "Gamma::targets")?;
    let mean_y = weighted_mean_f64_deterministic(
        targets,
        weights,
        determinism.deterministic_row_block_size,
        pool,
    )?;
    let init = canonicalize_f64(ln_f64(mean_y));
    if !init.is_finite() {
        return Err(ArborError::InvalidData {
            context: CTX,
            reason: format!("computed initial score is non-finite: {init}"),
        });
    }
    Ok(init)
}

/// Computes sample-level clamped log-link Gamma gradients into `&mut [G]` (`GradHess` or
/// `GradHessF64`) with zero heap allocations and `w_i == 0.0 => (0.0, 0.0)`.
pub fn compute_gamma_gradients_slice<G: GradSample>(
    scores: &[f64],
    targets: FloatSlice<'_>,
    weights: Option<FloatSlice<'_>>,
    out_gh: &mut [G],
    pool: &ThreadPool,
) -> Result<()> {
    parallel_compute_gradients(GradObjective::Gamma, scores, targets, weights, out_gh, pool)
}

/// Evaluates weighted clamped log-link Gamma negative log-likelihood
/// `sum(w_i * (y_i * exp(-f_c) + f_c)) / sum(w_i)` (`1T == NT` `0`-ULP bit-identical).
pub fn eval_gamma_loss_slice(
    scores: &[f64],
    targets: FloatSlice<'_>,
    weights: Option<FloatSlice<'_>>,
    determinism: &DeterminismConfig,
    pool: &ThreadPool,
) -> Result<f64> {
    eval_scalar_loss_wave(
        GradObjective::Gamma,
        scores,
        targets,
        weights,
        determinism,
        pool,
    )
}

/// Computes deterministic Sterbenz-anchored weighted means for each target column `0..num_targets`
/// of contiguous row-major `MultiRMSE` targets (`1T == NT` `0`-ULP bit-identical).
pub fn multi_rmse_init_scores_slice(
    targets: FloatSlice<'_>,
    weights: Option<FloatSlice<'_>>,
    num_targets: usize,
    determinism: &DeterminismConfig,
    pool: &ThreadPool,
) -> Result<Vec<f64>> {
    const CTX: &str = "multi_rmse_init_scores";
    determinism.validate()?;
    if num_targets < 2 {
        return Err(ArborError::InvalidConfig {
            field: "num_targets",
            reason: format!("must be >= 2 for MultiRMSE, got {num_targets}"),
        });
    }
    if targets.is_empty() || !targets.len().is_multiple_of(num_targets) {
        return Err(ArborError::InvalidData {
            context: CTX,
            reason: format!(
                "targets length ({}) must be a non-zero multiple of num_targets ({num_targets})",
                targets.len()
            ),
        });
    }
    let n_rows = targets.len() / num_targets;
    validate_multi_rmse_targets_slice(targets, n_rows, num_targets)?;
    if let Some(ws) = weights {
        validate_weights_slice(ws, n_rows)?;
    }

    let block_size = determinism.deterministic_row_block_size;
    let mut inits = Vec::with_capacity(num_targets);
    for k in 0..num_targets {
        let (sum_wy, sum_w, _) = wave_reduce_3_with_min_rows(
            n_rows,
            block_size,
            PARALLEL_ARITH_MIN_ROWS,
            pool,
            |start, end| {
                let mut b_wy = 0.0_f64;
                let mut b_w = 0.0_f64;
                match weights {
                    Some(ws) => {
                        for i in start..end {
                            let w = ws.at_f64(i);
                            if w > 0.0 {
                                b_wy += w * targets.at_f64(i * num_targets + k);
                                b_w += w;
                            }
                        }
                    }
                    None => {
                        for i in start..end {
                            b_wy += targets.at_f64(i * num_targets + k);
                        }
                        b_w = (end - start) as f64;
                    }
                }
                Ok((b_wy, b_w, 0.0))
            },
            |bad_idx| ArborError::InvalidData {
                context: CTX,
                reason: format!("invalid multi_rmse target at row {bad_idx}"),
            },
        )?;

        let mut min_y = f64::INFINITY;
        let mut max_y = f64::NEG_INFINITY;
        let mut max_w = 0.0_f64;
        for i in 0..n_rows {
            let w = weights.map_or(1.0, |ws| ws.at_f64(i));
            if w > 0.0 {
                let y = targets.at_f64(i * num_targets + k);
                if y < min_y {
                    min_y = y;
                }
                if y > max_y {
                    max_y = y;
                }
                if w > max_w {
                    max_w = w;
                }
            }
        }
        let mean_k = if min_y == max_y {
            canonicalize_f64(min_y)
        } else if (min_y > 0.0 || max_y < 0.0)
            && (max_y - min_y) < 0.25 * min_y.abs().max(max_y.abs())
        {
            let anchor = (0.5 * min_y + 0.5 * max_y).clamp(min_y, max_y);
            let w_scale = if max_w > 0.0 && !(max_w * (max_y - min_y)).is_finite() {
                max_w
            } else {
                1.0
            };
            let (sum_wd, sum_ws, _) = wave_reduce_3_with_min_rows(
                n_rows,
                block_size,
                PARALLEL_ARITH_MIN_ROWS,
                pool,
                |start, end| {
                    let mut b_wd = 0.0_f64;
                    let mut b_ws = 0.0_f64;
                    for i in start..end {
                        let w = weights.map_or(1.0, |ws| ws.at_f64(i));
                        if w > 0.0 {
                            let ws_i = w / w_scale;
                            b_wd += ws_i * (targets.at_f64(i * num_targets + k) - anchor);
                            b_ws += ws_i;
                        }
                    }
                    Ok((b_wd, b_ws, 0.0))
                },
                |bad_idx| ArborError::InvalidData {
                    context: CTX,
                    reason: format!("invalid multi_rmse target at row {bad_idx}"),
                },
            )?;
            canonicalize_f64((anchor + sum_wd / sum_ws).clamp(min_y, max_y))
        } else if sum_wy.is_finite() && sum_w.is_finite() && sum_w > 0.0 {
            canonicalize_f64((sum_wy / sum_w).clamp(min_y, max_y))
        } else {
            let inv_w = if max_w > 0.0 { 1.0 / max_w } else { 1.0 };
            let (sum_wd, sum_ws, _) = wave_reduce_3_with_min_rows(
                n_rows,
                block_size,
                PARALLEL_ARITH_MIN_ROWS,
                pool,
                |start, end| {
                    let mut b_wd = 0.0_f64;
                    let mut b_ws = 0.0_f64;
                    for i in start..end {
                        let w = weights.map_or(1.0, |ws| ws.at_f64(i));
                        if w > 0.0 {
                            let ws_i = w * inv_w;
                            b_wd += ws_i * targets.at_f64(i * num_targets + k);
                            b_ws += ws_i;
                        }
                    }
                    Ok((b_wd, b_ws, 0.0))
                },
                |bad_idx| ArborError::InvalidData {
                    context: CTX,
                    reason: format!("invalid multi_rmse target at row {bad_idx}"),
                },
            )?;
            canonicalize_f64((sum_wd / sum_ws).clamp(min_y, max_y))
        };
        if !mean_k.is_finite() {
            return Err(ArborError::InvalidData {
                context: CTX,
                reason: format!("computed MultiRMSE init_score[{k}] is non-finite: {mean_k}"),
            });
        }
        inits.push(mean_k);
    }
    Ok(inits)
}

/// Computes `MultiRMSE` `(grad, hess)` for a single target channel `output_idx < num_targets`
/// into `out_gh[0..n_rows]` from row-major `scores[i * K + k]` and `targets[i * K + k]` with zero
/// heap allocations.
#[allow(clippy::too_many_arguments)]
pub fn compute_multi_rmse_gradients_for_output_slice<G: GradSample>(
    scores: &[f64],
    targets: FloatSlice<'_>,
    weights: Option<FloatSlice<'_>>,
    num_targets: usize,
    output_idx: usize,
    out_gh: &mut [G],
    pool: &ThreadPool,
) -> Result<()> {
    const CTX: &str = "compute_multi_rmse_gradients_for_output";
    if num_targets < 2 {
        return Err(ArborError::InvalidConfig {
            field: "num_targets",
            reason: format!("must be >= 2 for MultiRMSE, got {num_targets}"),
        });
    }
    if output_idx >= num_targets {
        return Err(ArborError::InvalidData {
            context: CTX,
            reason: format!(
                "output_idx ({output_idx}) out of bounds for num_targets={num_targets}"
            ),
        });
    }
    let n_rows = out_gh.len();
    if n_rows == 0 {
        return Err(ArborError::InvalidData {
            context: CTX,
            reason: "n_rows must be >= 1, got 0".to_string(),
        });
    }
    check_slice_shape(CTX, scores.len(), n_rows, num_targets)?;
    check_slice_shape("targets", targets.len(), n_rows, num_targets)?;
    validate_optional_weights_len(weights, n_rows)?;

    let parts = if n_rows < PARALLEL_ARITH_MIN_ROWS || pool.num_threads() <= 1 {
        1
    } else {
        pool.num_threads()
            .saturating_mul(2)
            .min(n_rows / (PARALLEL_ARITH_MIN_ROWS / 2).max(1))
            .clamp(1, MAX_PARALLEL_SLOTS)
    };

    let eval_chunk = |start: usize, dst: &mut [G]| -> core::result::Result<f64, usize> {
        let mut sum_w = 0.0_f64;
        for (local_i, slot) in dst.iter_mut().enumerate() {
            let row = start + local_i;
            let idx = row * num_targets + output_idx;
            let f = scores[idx];
            let y = targets.at_f64(idx);
            if !f.is_finite() || !y.is_finite() {
                return Err(row);
            }
            let w = match weights {
                Some(ws) => {
                    let wv = ws.at_f64(row);
                    if !wv.is_finite() || wv < 0.0 {
                        return Err(row);
                    }
                    wv
                }
                None => 1.0,
            };
            if w == 0.0 {
                *slot = G::default();
            } else {
                let g = (f - y) * w;
                let Some(gh) = G::from_f64_checked(g, w) else {
                    return Err(row);
                };
                *slot = gh;
                sum_w += w;
            }
        }
        Ok(sum_w)
    };

    let diagnose_err = |row: usize| -> ArborError {
        let idx = row * num_targets + output_idx;
        let y = targets.at_f64(idx);
        if !y.is_finite() {
            return ArborError::InvalidFloat {
                context: "targets",
                index: idx,
                value: y,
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
            let w = ws.at_f64(row);
            if !w.is_finite() || w < 0.0 {
                return ArborError::InvalidFloat {
                    context: "weights",
                    index: row,
                    value: w,
                };
            }
        }
        ArborError::InvalidFloat {
            context: CTX,
            index: idx,
            value: f,
        }
    };

    if parts <= 1 {
        let sum_w = eval_chunk(0, out_gh).map_err(diagnose_err)?;
        if weights.is_some() && (!sum_w.is_finite() || sum_w <= 0.0) {
            return Err(ArborError::InvalidData {
                context: "weights",
                reason: format!("total sample weight must be finite and > 0.0, got {sum_w}"),
            });
        }
        return Ok(());
    }

    let slots: [GradChunkSlot<'_, G>; MAX_PARALLEL_SLOTS] =
        [const { CacheLineAligned::new(Mutex::new(None)) }; MAX_PARALLEL_SLOTS];
    let weight_sums: [CacheLineAligned<Mutex<f64>>; MAX_PARALLEL_SLOTS] =
        [const { CacheLineAligned::new(Mutex::new(0.0)) }; MAX_PARALLEL_SLOTS];
    let base = n_rows / parts;
    let rem = n_rows % parts;
    let mut rest = out_gh;
    let mut offset = 0usize;
    for (t, slot) in slots.iter().take(parts).enumerate() {
        let len = base + usize::from(t < rem);
        let (head, tail) = rest.split_at_mut(len);
        *slot.lock().unwrap_or_else(|e| e.into_inner()) = Some((offset, head));
        offset += len;
        rest = tail;
    }

    let next_chunk = AtomicUsize::new(0);
    let first_err = AtomicUsize::new(usize::MAX);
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
            if start >= first_err.load(Ordering::Relaxed) {
                return;
            }
            match eval_chunk(start, dst_chunk) {
                Ok(local_w) => {
                    *weight_sums[cid].lock().unwrap_or_else(|e| e.into_inner()) = local_w;
                }
                Err(bad_row) => {
                    first_err.fetch_min(bad_row, Ordering::Relaxed);
                    return;
                }
            }
        }
    });

    let err_row = first_err.load(Ordering::Relaxed);
    if err_row != usize::MAX {
        return Err(diagnose_err(err_row));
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

/// Computes `MultiRMSE` `(grad, hess)` across all `K = num_targets` outputs in class-major layout
/// `out_gh[k * n_rows + row]` from row-major `scores[row * K + k]` and `targets[row * K + k]`
/// with zero heap allocations.
pub fn compute_multi_rmse_gradients_slice<G: GradSample>(
    scores: &[f64],
    targets: FloatSlice<'_>,
    weights: Option<FloatSlice<'_>>,
    num_targets: usize,
    out_gh: &mut [G],
    pool: &ThreadPool,
) -> Result<()> {
    const CTX: &str = "compute_multi_rmse_gradients";
    if num_targets < 2 {
        return Err(ArborError::InvalidConfig {
            field: "num_targets",
            reason: format!("must be >= 2 for MultiRMSE, got {num_targets}"),
        });
    }
    if targets.is_empty() || !targets.len().is_multiple_of(num_targets) {
        return Err(ArborError::InvalidData {
            context: CTX,
            reason: format!(
                "targets length ({}) must be a non-zero multiple of num_targets ({num_targets})",
                targets.len()
            ),
        });
    }
    let n_rows = targets.len() / num_targets;
    check_slice_shape(CTX, scores.len(), n_rows, num_targets)?;
    check_slice_shape(CTX, out_gh.len(), n_rows, num_targets)?;
    validate_optional_weights_len(weights, n_rows)?;

    for k in 0..num_targets {
        let dst = &mut out_gh[k * n_rows..(k + 1) * n_rows];
        compute_multi_rmse_gradients_for_output_slice(
            scores,
            targets,
            weights,
            num_targets,
            k,
            dst,
            pool,
        )?;
    }
    Ok(())
}

/// Evaluates deterministic weighted mean squared error across all `K = num_targets` outputs:
/// `sum_i w_i * sum_k (f_{i,k} - y_{i,k})^2 / (K * sum_i w_i)` (`1T == NT` `0`-ULP).
pub fn eval_multi_rmse_mse_slice(
    scores: &[f64],
    targets: FloatSlice<'_>,
    weights: Option<FloatSlice<'_>>,
    num_targets: usize,
    determinism: &DeterminismConfig,
    pool: &ThreadPool,
) -> Result<f64> {
    const CTX: &str = "eval_multi_rmse_mse";
    determinism.validate()?;
    if num_targets < 2 {
        return Err(ArborError::InvalidConfig {
            field: "num_targets",
            reason: format!("must be >= 2 for MultiRMSE, got {num_targets}"),
        });
    }
    if targets.is_empty() || !targets.len().is_multiple_of(num_targets) {
        return Err(ArborError::InvalidData {
            context: CTX,
            reason: format!(
                "targets length ({}) must be a non-zero multiple of num_targets ({num_targets})",
                targets.len()
            ),
        });
    }
    let n_rows = targets.len() / num_targets;
    check_slice_shape(CTX, scores.len(), n_rows, num_targets)?;
    validate_optional_weights_len(weights, n_rows)?;

    let (sum_sq, sum_w, _) = wave_reduce_3_with_min_rows(
        n_rows,
        determinism.deterministic_row_block_size,
        PARALLEL_ARITH_MIN_ROWS,
        pool,
        |start, end| {
            let mut b_sq = 0.0_f64;
            let mut b_w = 0.0_f64;
            for i in start..end {
                let w = match weights {
                    Some(ws) => {
                        let wv = ws.at_f64(i);
                        if !wv.is_finite() || wv < 0.0 {
                            return Err(i);
                        }
                        wv
                    }
                    None => 1.0,
                };
                let base = i * num_targets;
                let mut row_sq = 0.0_f64;
                for k in 0..num_targets {
                    let f = scores[base + k];
                    let y = targets.at_f64(base + k);
                    if !f.is_finite() || !y.is_finite() {
                        return Err(i);
                    }
                    if w > 0.0 {
                        let d = f - y;
                        row_sq += d * d;
                    }
                }
                if w > 0.0 {
                    b_sq += w * row_sq;
                    b_w += w;
                }
            }
            Ok((b_sq, b_w, 0.0))
        },
        |bad_row| {
            let base = bad_row * num_targets;
            for k in 0..num_targets {
                let y = targets.at_f64(base + k);
                if !y.is_finite() {
                    return ArborError::InvalidFloat {
                        context: "targets",
                        index: base + k,
                        value: y,
                    };
                }
                let f = scores[base + k];
                if !f.is_finite() {
                    return ArborError::InvalidFloat {
                        context: "scores",
                        index: base + k,
                        value: f,
                    };
                }
            }
            let w = weights.map_or(1.0, |ws| ws.at_f64(bad_row));
            ArborError::InvalidFloat {
                context: "weights",
                index: bad_row,
                value: w,
            }
        },
    )?;

    if !sum_w.is_finite() || sum_w <= 0.0 {
        return Err(ArborError::InvalidData {
            context: "weights",
            reason: format!("total sample weight must be finite and > 0.0, got {sum_w}"),
        });
    }
    let mse = sum_sq / ((num_targets as f64) * sum_w);
    if !mse.is_finite() {
        return Err(ArborError::InvalidData {
            context: CTX,
            reason: format!("computed MultiRMSE MSE is non-finite: {mse}"),
        });
    }
    Ok(mse)
}

/// Computes `MultiQuantile` initial scores in `O(N log N + K)` via a single sort & coalesce,
/// achieving `0`-ULP bit-identity with calling `quantile_init_score_slice` per `alpha_k`.
pub fn multi_quantile_init_scores_slice(
    targets: FloatSlice<'_>,
    weights: Option<FloatSlice<'_>>,
    alphas: &[f64],
    determinism: &DeterminismConfig,
    _pool: &ThreadPool,
) -> Result<Vec<f64>> {
    const CTX: &str = "multi_quantile_init_scores";
    determinism.validate()?;
    validate_multi_quantile_alphas(alphas)?;
    let n = validate_non_empty_targets(CTX, targets)?;
    validate_optional_weights_len(weights, n)?;

    let mut pairs = Vec::with_capacity(n);
    let mut sum_w = 0.0_f64;
    match weights {
        Some(ws) => {
            for i in 0..n {
                let y = targets.at_f64(i);
                if !y.is_finite() {
                    return Err(ArborError::InvalidFloat {
                        context: "targets",
                        index: i,
                        value: y,
                    });
                }
                let w = ws.at_f64(i);
                if !w.is_finite() || w < 0.0 {
                    return Err(ArborError::InvalidFloat {
                        context: "weights",
                        index: i,
                        value: w,
                    });
                }
                if w > 0.0 {
                    sum_w += w;
                    let y_canon = if y == 0.0 { 0.0 } else { y };
                    pairs.push((y_canon, w));
                }
            }
        }
        None => {
            for i in 0..n {
                let y = targets.at_f64(i);
                if !y.is_finite() {
                    return Err(ArborError::InvalidFloat {
                        context: "targets",
                        index: i,
                        value: y,
                    });
                }
                let y_canon = if y == 0.0 { 0.0 } else { y };
                pairs.push((y_canon, 1.0));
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

    pairs.sort_unstable_by(|a, b| a.0.total_cmp(&b.0).then_with(|| a.1.total_cmp(&b.1)));

    // Coalesce identical target values once.
    let mut k_len = 0usize;
    for i in 0..pairs.len() {
        let (x, w) = pairs[i];
        if k_len > 0 && pairs[k_len - 1].0 == x {
            pairs[k_len - 1].1 += w;
        } else {
            pairs[k_len] = (x, w);
            k_len += 1;
        }
    }

    // Single monotone pass over coalesced breakpoints (alphas are strictly ascending),
    // matching `solve_regularized_weighted_quantile_in_place` unregularized branch to `0` ULPs.
    let mut out = vec![canonicalize_f64(pairs[k_len - 1].0); alphas.len()];
    let mut a_idx = 0usize;
    let mut s_prev = 0.0_f64;
    for k in 0..k_len {
        let (x_k, jump_k) = pairs[k];
        let s_after = s_prev + jump_k;
        while a_idx < alphas.len() {
            let alpha = alphas[a_idx];
            let threshold = alpha * sum_w;
            let tie_tol = 1e-12 * threshold;
            if (s_after - threshold).abs() <= tie_tol && k + 1 < k_len {
                let x_next = pairs[k + 1].0;
                let sol = (1.0 - alpha) * x_k + alpha * x_next;
                out[a_idx] = canonicalize_f64(sol);
                a_idx += 1;
            } else if s_after >= threshold {
                out[a_idx] = canonicalize_f64(x_k);
                a_idx += 1;
            } else {
                break;
            }
        }
        if a_idx == alphas.len() {
            break;
        }
        s_prev = s_after;
    }

    Ok(out)
}

/// Computes `MultiQuantile` pinball `(grad, hess)` for a single quantile channel `output_idx`
/// into `out_gh[0..n_rows]` from row-major `scores[i * K + k]` and 1D `targets[i]` (`0` allocs).
#[allow(clippy::too_many_arguments)]
pub fn compute_multi_quantile_gradients_for_output_slice<G: GradSample>(
    scores: &[f64],
    targets: FloatSlice<'_>,
    weights: Option<FloatSlice<'_>>,
    alphas: &[f64],
    output_idx: usize,
    out_gh: &mut [G],
    pool: &ThreadPool,
) -> Result<()> {
    const CTX: &str = "compute_multi_quantile_gradients_for_output";
    validate_multi_quantile_alphas(alphas)?;
    let k_total = alphas.len();
    if output_idx >= k_total {
        return Err(ArborError::InvalidData {
            context: CTX,
            reason: format!("output_idx ({output_idx}) out of bounds for K={k_total}"),
        });
    }
    let n_rows = validate_non_empty_targets(CTX, targets)?;
    check_slice_shape(CTX, scores.len(), n_rows, k_total)?;
    if out_gh.len() != n_rows {
        return Err(ArborError::ShapeMismatch {
            context: CTX,
            expected: n_rows,
            actual: out_gh.len(),
        });
    }
    validate_optional_weights_len(weights, n_rows)?;

    let alpha = alphas[output_idx];
    let parts = if n_rows < PARALLEL_ARITH_MIN_ROWS || pool.num_threads() <= 1 {
        1
    } else {
        pool.num_threads()
            .saturating_mul(2)
            .min(n_rows / (PARALLEL_ARITH_MIN_ROWS / 2).max(1))
            .clamp(1, MAX_PARALLEL_SLOTS)
    };

    let eval_chunk = |start: usize, dst: &mut [G]| -> core::result::Result<f64, usize> {
        let mut sum_w = 0.0_f64;
        for (local_i, slot) in dst.iter_mut().enumerate() {
            let row = start + local_i;
            let f = scores[row * k_total + output_idx];
            let y = targets.at_f64(row);
            if !f.is_finite() || !y.is_finite() {
                return Err(row);
            }
            let w = match weights {
                Some(ws) => {
                    let wv = ws.at_f64(row);
                    if !wv.is_finite() || wv < 0.0 {
                        return Err(row);
                    }
                    wv
                }
                None => 1.0,
            };
            if w == 0.0 {
                *slot = G::default();
            } else {
                let (g_raw, h_raw) = quantile_grad_hess_f64(y, f, alpha);
                let Some(gh) = G::from_f64_checked(g_raw * w, h_raw * w) else {
                    return Err(row);
                };
                *slot = gh;
                sum_w += w;
            }
        }
        Ok(sum_w)
    };

    let diagnose_err = |row: usize| -> ArborError {
        let y = targets.at_f64(row);
        if !y.is_finite() {
            return ArborError::InvalidFloat {
                context: "targets",
                index: row,
                value: y,
            };
        }
        let idx = row * k_total + output_idx;
        let f = scores[idx];
        if !f.is_finite() {
            return ArborError::InvalidFloat {
                context: "scores",
                index: idx,
                value: f,
            };
        }
        if let Some(ws) = weights {
            let w = ws.at_f64(row);
            if !w.is_finite() || w < 0.0 {
                return ArborError::InvalidFloat {
                    context: "weights",
                    index: row,
                    value: w,
                };
            }
        }
        ArborError::InvalidFloat {
            context: CTX,
            index: idx,
            value: f,
        }
    };

    if parts <= 1 {
        let sum_w = eval_chunk(0, out_gh).map_err(diagnose_err)?;
        if weights.is_some() && (!sum_w.is_finite() || sum_w <= 0.0) {
            return Err(ArborError::InvalidData {
                context: "weights",
                reason: format!("total sample weight must be finite and > 0.0, got {sum_w}"),
            });
        }
        return Ok(());
    }

    let slots: [GradChunkSlot<'_, G>; MAX_PARALLEL_SLOTS] =
        [const { CacheLineAligned::new(Mutex::new(None)) }; MAX_PARALLEL_SLOTS];
    let weight_sums: [CacheLineAligned<Mutex<f64>>; MAX_PARALLEL_SLOTS] =
        [const { CacheLineAligned::new(Mutex::new(0.0)) }; MAX_PARALLEL_SLOTS];
    let base = n_rows / parts;
    let rem = n_rows % parts;
    let mut rest = out_gh;
    let mut offset = 0usize;
    for (t, slot) in slots.iter().take(parts).enumerate() {
        let len = base + usize::from(t < rem);
        let (head, tail) = rest.split_at_mut(len);
        *slot.lock().unwrap_or_else(|e| e.into_inner()) = Some((offset, head));
        offset += len;
        rest = tail;
    }

    let next_chunk = AtomicUsize::new(0);
    let first_err = AtomicUsize::new(usize::MAX);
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
            if start >= first_err.load(Ordering::Relaxed) {
                return;
            }
            match eval_chunk(start, dst_chunk) {
                Ok(local_w) => {
                    *weight_sums[cid].lock().unwrap_or_else(|e| e.into_inner()) = local_w;
                }
                Err(bad_row) => {
                    first_err.fetch_min(bad_row, Ordering::Relaxed);
                    return;
                }
            }
        }
    });

    let err_row = first_err.load(Ordering::Relaxed);
    if err_row != usize::MAX {
        return Err(diagnose_err(err_row));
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

/// Computes `MultiQuantile` pinball `(grad, hess)` across all `K = alphas.len()` outputs in
/// class-major layout `out_gh[k * n_rows + row]` from row-major `scores[row * K + k]` and 1D
/// `targets[row]` with zero heap allocations.
pub fn compute_multi_quantile_gradients_slice<G: GradSample>(
    scores: &[f64],
    targets: FloatSlice<'_>,
    weights: Option<FloatSlice<'_>>,
    alphas: &[f64],
    out_gh: &mut [G],
    pool: &ThreadPool,
) -> Result<()> {
    const CTX: &str = "compute_multi_quantile_gradients";
    validate_multi_quantile_alphas(alphas)?;
    let k_total = alphas.len();
    let n_rows = validate_non_empty_targets(CTX, targets)?;
    check_slice_shape(CTX, scores.len(), n_rows, k_total)?;
    check_slice_shape(CTX, out_gh.len(), n_rows, k_total)?;
    validate_optional_weights_len(weights, n_rows)?;

    for k in 0..k_total {
        let dst = &mut out_gh[k * n_rows..(k + 1) * n_rows];
        compute_multi_quantile_gradients_for_output_slice(
            scores, targets, weights, alphas, k, dst, pool,
        )?;
    }
    Ok(())
}

/// Evaluates deterministic weighted mean pinball loss across all `K = alphas.len()` quantiles:
/// `sum_i w_i * sum_k rho_{alpha_k}(y_i - f_{i,k}) / (K * sum_i w_i)` (`1T == NT` `0`-ULP).
pub fn eval_multi_quantile_loss_slice(
    scores: &[f64],
    targets: FloatSlice<'_>,
    weights: Option<FloatSlice<'_>>,
    alphas: &[f64],
    determinism: &DeterminismConfig,
    pool: &ThreadPool,
) -> Result<f64> {
    const CTX: &str = "eval_multi_quantile_loss";
    determinism.validate()?;
    validate_multi_quantile_alphas(alphas)?;
    let k_total = alphas.len();
    let n_rows = validate_non_empty_targets(CTX, targets)?;
    check_slice_shape(CTX, scores.len(), n_rows, k_total)?;
    validate_optional_weights_len(weights, n_rows)?;

    let (sum_loss, sum_w, _) = wave_reduce_3_with_min_rows(
        n_rows,
        determinism.deterministic_row_block_size,
        PARALLEL_ARITH_MIN_ROWS,
        pool,
        |start, end| {
            let mut b_loss = 0.0_f64;
            let mut b_w = 0.0_f64;
            for i in start..end {
                let y = targets.at_f64(i);
                if !y.is_finite() {
                    return Err(i);
                }
                let w = match weights {
                    Some(ws) => {
                        let wv = ws.at_f64(i);
                        if !wv.is_finite() || wv < 0.0 {
                            return Err(i);
                        }
                        wv
                    }
                    None => 1.0,
                };
                let base = i * k_total;
                let mut row_loss = 0.0_f64;
                for (k, &alpha) in alphas.iter().enumerate() {
                    let f = scores[base + k];
                    if !f.is_finite() {
                        return Err(i);
                    }
                    if w > 0.0 {
                        row_loss += quantile_loss_sample(y, f, alpha);
                    }
                }
                if w > 0.0 {
                    b_loss += w * row_loss;
                    b_w += w;
                }
            }
            Ok((b_loss, b_w, 0.0))
        },
        |bad_row| {
            let y = targets.at_f64(bad_row);
            if !y.is_finite() {
                return ArborError::InvalidFloat {
                    context: "targets",
                    index: bad_row,
                    value: y,
                };
            }
            let base = bad_row * k_total;
            for k in 0..k_total {
                let f = scores[base + k];
                if !f.is_finite() {
                    return ArborError::InvalidFloat {
                        context: "scores",
                        index: base + k,
                        value: f,
                    };
                }
            }
            let w = weights.map_or(1.0, |ws| ws.at_f64(bad_row));
            ArborError::InvalidFloat {
                context: "weights",
                index: bad_row,
                value: w,
            }
        },
    )?;

    if !sum_w.is_finite() || sum_w <= 0.0 {
        return Err(ArborError::InvalidData {
            context: "weights",
            reason: format!("total sample weight must be finite and > 0.0, got {sum_w}"),
        });
    }
    let loss = sum_loss / ((k_total as f64) * sum_w);
    if !loss.is_finite() {
        return Err(ArborError::InvalidData {
            context: CTX,
            reason: format!("computed MultiQuantile loss is non-finite: {loss}"),
        });
    }
    Ok(loss)
}

/// Computes deterministic two-pass centered initial scores `[mu_0, log_sigma_0]` for `NormalNLL`
/// (`0`-ULP `1T == NT`, exact zero-variance & `1e-50..1e13` scale safe).
pub fn normal_nll_init_scores_slice(
    targets: FloatSlice<'_>,
    weights: Option<FloatSlice<'_>>,
    determinism: &DeterminismConfig,
    pool: &ThreadPool,
) -> Result<Vec<f64>> {
    const CTX: &str = "normal_nll_init_scores";
    determinism.validate()?;
    let n_rows = validate_non_empty_targets(CTX, targets)?;
    validate_optional_weights_len(weights, n_rows)?;

    let block_size = determinism.deterministic_row_block_size;
    let mu0 = weighted_mean_f64_deterministic(targets, weights, block_size, pool)?;

    let (sum_w_sq, sum_w, _) = wave_reduce_3_with_min_rows(
        n_rows,
        block_size,
        PARALLEL_ARITH_MIN_ROWS,
        pool,
        |start, end| {
            let mut b_sq = 0.0_f64;
            let mut b_w = 0.0_f64;
            match weights {
                Some(ws) => {
                    for i in start..end {
                        let w = ws.at_f64(i);
                        if w > 0.0 {
                            let d = targets.at_f64(i) - mu0;
                            b_sq += w * (d * d);
                            b_w += w;
                        }
                    }
                }
                None => {
                    for i in start..end {
                        let d = targets.at_f64(i) - mu0;
                        b_sq += d * d;
                    }
                    b_w = (end - start) as f64;
                }
            }
            Ok((b_sq, b_w, 0.0))
        },
        |bad_idx| ArborError::InvalidData {
            context: CTX,
            reason: format!("invalid target at index {bad_idx}"),
        },
    )?;

    let min_var = exp_f64(2.0 * NORMAL_NLL_LOG_SIGMA_MIN);
    let max_var = exp_f64(2.0 * NORMAL_NLL_LOG_SIGMA_MAX);

    let log_sigma0 = if sum_w_sq.is_finite() && sum_w.is_finite() && sum_w > 0.0 {
        let var = sum_w_sq / sum_w;
        if var <= min_var {
            NORMAL_NLL_LOG_SIGMA_MIN
        } else if var >= max_var {
            NORMAL_NLL_LOG_SIGMA_MAX
        } else {
            canonicalize_f64(
                (0.5 * ln_f64(var)).clamp(NORMAL_NLL_LOG_SIGMA_MIN, NORMAL_NLL_LOG_SIGMA_MAX),
            )
        }
    } else {
        // Overflow-safe rescaled variance fallback for extreme `|y - mu0| > 1e150`.
        let mut max_dev = 0.0_f64;
        let mut max_w = 0.0_f64;
        for i in 0..n_rows {
            let w = weights.map_or(1.0, |ws| ws.at_f64(i));
            if w > 0.0 {
                let d = (targets.at_f64(i) - mu0).abs();
                if d > max_dev {
                    max_dev = d;
                }
                if w > max_w {
                    max_w = w;
                }
            }
        }
        let inv_d = power_of_two_inv_scale(max_dev);
        let inv_w = if max_w > 0.0 { 1.0 / max_w } else { 1.0 };
        let (sum_sq_s, sum_w_s, _) = wave_reduce_3_with_min_rows(
            n_rows,
            block_size,
            PARALLEL_ARITH_MIN_ROWS,
            pool,
            |start, end| {
                let mut b_sq = 0.0_f64;
                let mut b_w = 0.0_f64;
                for i in start..end {
                    let w = weights.map_or(1.0, |ws| ws.at_f64(i));
                    if w > 0.0 {
                        let ds = (targets.at_f64(i) - mu0) * inv_d;
                        let ws_i = w * inv_w;
                        b_sq += ws_i * (ds * ds);
                        b_w += ws_i;
                    }
                }
                Ok((b_sq, b_w, 0.0))
            },
            |bad_idx| ArborError::InvalidData {
                context: CTX,
                reason: format!("invalid target at index {bad_idx}"),
            },
        )?;
        let var_s = sum_sq_s / sum_w_s;
        let log_s = if var_s <= 0.0 {
            NORMAL_NLL_LOG_SIGMA_MIN
        } else {
            (0.5 * ln_f64(var_s) - ln_f64(inv_d))
                .clamp(NORMAL_NLL_LOG_SIGMA_MIN, NORMAL_NLL_LOG_SIGMA_MAX)
        };
        canonicalize_f64(log_s)
    };

    Ok(vec![mu0, log_sigma0])
}

/// Computes `NormalNLL` `(grad, hess)` across BOTH outputs (`0 => mu`, `1 => log_sigma`) in
/// class-major layout `out_gh[k * n_rows + row]` from row-major `scores[2 * row + k]` with zero
/// heap allocations and `w_i == 0.0 => (0.0, 0.0)`.
pub fn compute_normal_nll_gradients_slice<G: GradSample>(
    scores: &[f64],
    targets: FloatSlice<'_>,
    weights: Option<FloatSlice<'_>>,
    out_gh: &mut [G],
    pool: &ThreadPool,
) -> Result<()> {
    const CTX: &str = "compute_normal_nll_gradients";
    let n_rows = validate_non_empty_targets(CTX, targets)?;
    check_slice_shape(CTX, scores.len(), n_rows, 2)?;
    check_slice_shape(CTX, out_gh.len(), n_rows, 2)?;
    validate_optional_weights_len(weights, n_rows)?;

    let (out_mu, out_ls) = out_gh.split_at_mut(n_rows);
    let parts = if n_rows < PARALLEL_MIN_ROWS || pool.num_threads() <= 1 {
        1
    } else {
        pool.num_threads()
            .saturating_mul(2)
            .min(n_rows / (PARALLEL_MIN_ROWS / 2).max(1))
            .clamp(1, MAX_PARALLEL_SLOTS)
    };

    let eval_chunk =
        |start: usize, dst_mu: &mut [G], dst_ls: &mut [G]| -> core::result::Result<f64, usize> {
            let backend = MathBackend::Auto.resolve().unwrap_or(MathBackend::Scalar);
            let mut ls_tile = [0.0_f64; MATH_TILE_LEN];
            let mut inv_sigma_tile = [0.0_f64; MATH_TILE_LEN];
            let mut inv_var_tile = [0.0_f64; MATH_TILE_LEN];
            let mut sum_w = 0.0_f64;
            let total = dst_mu.len();
            let mut off = 0usize;
            while off < total {
                let m = (total - off).min(MATH_TILE_LEN);
                let tile_start = start + off;
                for j in 0..m {
                    ls_tile[j] = scores[2 * (tile_start + j) + 1];
                }
                exp_clamped_scaled_f64_into_resolved(
                    &ls_tile[..m],
                    NORMAL_NLL_LOG_SIGMA_MIN,
                    NORMAL_NLL_LOG_SIGMA_MAX,
                    -1.0,
                    &mut inv_sigma_tile[..m],
                    backend,
                );
                exp_clamped_scaled_f64_into_resolved(
                    &ls_tile[..m],
                    NORMAL_NLL_LOG_SIGMA_MIN,
                    NORMAL_NLL_LOG_SIGMA_MAX,
                    -2.0,
                    &mut inv_var_tile[..m],
                    backend,
                );
                for j in 0..m {
                    let local_i = off + j;
                    let row = tile_start + j;
                    let mu = scores[2 * row];
                    let ls = ls_tile[j];
                    let y = targets.at_f64(row);
                    if !mu.is_finite() || !ls.is_finite() || !y.is_finite() {
                        return Err(row);
                    }
                    let w = match weights {
                        Some(ws) => {
                            let wv = ws.at_f64(row);
                            if !wv.is_finite() || wv < 0.0 {
                                return Err(row);
                            }
                            wv
                        }
                        None => 1.0,
                    };
                    if w == 0.0 {
                        dst_mu[local_i] = G::default();
                        dst_ls[local_i] = G::default();
                    } else {
                        let inv_sigma = inv_sigma_tile[j];
                        let inv_var = inv_var_tile[j];
                        let r = mu - y;
                        let z = r * inv_sigma;
                        let z2 = z * z;
                        let g_mu = r * inv_var;
                        let h_mu = inv_var.max(NORMAL_NLL_MU_HESS_FLOOR);
                        let g_s = 1.0 - z2;
                        let h_s = (2.0 * z2).max(NORMAL_NLL_LOG_SIGMA_HESS_FLOOR);
                        let Some(gh_mu) = G::from_f64_checked(g_mu * w, h_mu * w) else {
                            return Err(row);
                        };
                        let Some(gh_ls) = G::from_f64_checked(g_s * w, h_s * w) else {
                            return Err(row);
                        };
                        dst_mu[local_i] = gh_mu;
                        dst_ls[local_i] = gh_ls;
                        sum_w += w;
                    }
                }
                off += m;
            }
            Ok(sum_w)
        };

    let diagnose_err = |row: usize| -> ArborError {
        let y = targets.at_f64(row);
        if !y.is_finite() {
            return ArborError::InvalidFloat {
                context: "targets",
                index: row,
                value: y,
            };
        }
        let mu = scores[2 * row];
        if !mu.is_finite() {
            return ArborError::InvalidFloat {
                context: "scores",
                index: 2 * row,
                value: mu,
            };
        }
        let ls = scores[2 * row + 1];
        if !ls.is_finite() {
            return ArborError::InvalidFloat {
                context: "scores",
                index: 2 * row + 1,
                value: ls,
            };
        }
        if let Some(ws) = weights {
            let w = ws.at_f64(row);
            if !w.is_finite() || w < 0.0 {
                return ArborError::InvalidFloat {
                    context: "weights",
                    index: row,
                    value: w,
                };
            }
        }
        ArborError::InvalidFloat {
            context: CTX,
            index: 2 * row,
            value: mu,
        }
    };

    if parts <= 1 {
        let sum_w = eval_chunk(0, out_mu, out_ls).map_err(diagnose_err)?;
        if weights.is_some() && (!sum_w.is_finite() || sum_w <= 0.0) {
            return Err(ArborError::InvalidData {
                context: "weights",
                reason: format!("total sample weight must be finite and > 0.0, got {sum_w}"),
            });
        }
        return Ok(());
    }

    type DualGradChunkSlot<'a, G> =
        CacheLineAligned<Mutex<Option<(usize, &'a mut [G], &'a mut [G])>>>;
    let slots: [DualGradChunkSlot<'_, G>; MAX_PARALLEL_SLOTS] =
        [const { CacheLineAligned::new(Mutex::new(None)) }; MAX_PARALLEL_SLOTS];
    let weight_sums: [CacheLineAligned<Mutex<f64>>; MAX_PARALLEL_SLOTS] =
        [const { CacheLineAligned::new(Mutex::new(0.0)) }; MAX_PARALLEL_SLOTS];
    let base = n_rows / parts;
    let rem = n_rows % parts;
    let mut rest_mu = out_mu;
    let mut rest_ls = out_ls;
    let mut offset = 0usize;
    for (t, slot) in slots.iter().take(parts).enumerate() {
        let len = base + usize::from(t < rem);
        let (head_mu, tail_mu) = rest_mu.split_at_mut(len);
        let (head_ls, tail_ls) = rest_ls.split_at_mut(len);
        *slot.lock().unwrap_or_else(|e| e.into_inner()) = Some((offset, head_mu, head_ls));
        offset += len;
        rest_mu = tail_mu;
        rest_ls = tail_ls;
    }

    let next_chunk = AtomicUsize::new(0);
    let first_err = AtomicUsize::new(usize::MAX);
    let eff_threads = pool.num_threads().min(parts);
    pool.broadcast_up_to(eff_threads, |_tid, _| {
        loop {
            let cid = next_chunk.fetch_add(1, Ordering::Relaxed);
            if cid >= parts {
                return;
            }
            let Some((start, dst_mu, dst_ls)) =
                slots[cid].lock().unwrap_or_else(|e| e.into_inner()).take()
            else {
                continue;
            };
            if start >= first_err.load(Ordering::Relaxed) {
                return;
            }
            match eval_chunk(start, dst_mu, dst_ls) {
                Ok(local_w) => {
                    *weight_sums[cid].lock().unwrap_or_else(|e| e.into_inner()) = local_w;
                }
                Err(bad_row) => {
                    first_err.fetch_min(bad_row, Ordering::Relaxed);
                    return;
                }
            }
        }
    });

    let err_row = first_err.load(Ordering::Relaxed);
    if err_row != usize::MAX {
        return Err(diagnose_err(err_row));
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

/// Computes `NormalNLL` `(grad, hess)` for a single output (`0 => mu`, `1 => log_sigma`) into
/// `out_gh[0..n_rows]` from row-major `scores[2 * row + k]` with zero heap allocations.
pub fn compute_normal_nll_gradients_for_output_slice<G: GradSample>(
    scores: &[f64],
    targets: FloatSlice<'_>,
    weights: Option<FloatSlice<'_>>,
    output_idx: usize,
    out_gh: &mut [G],
    pool: &ThreadPool,
) -> Result<()> {
    const CTX: &str = "compute_normal_nll_gradients_for_output";
    if output_idx >= 2 {
        return Err(ArborError::InvalidData {
            context: CTX,
            reason: format!("output_idx ({output_idx}) out of bounds for NormalNLL (2 outputs)"),
        });
    }
    let n_rows = validate_non_empty_targets(CTX, targets)?;
    check_slice_shape(CTX, scores.len(), n_rows, 2)?;
    if out_gh.len() != n_rows {
        return Err(ArborError::ShapeMismatch {
            context: CTX,
            expected: n_rows,
            actual: out_gh.len(),
        });
    }
    validate_optional_weights_len(weights, n_rows)?;

    let parts = if n_rows < PARALLEL_MIN_ROWS || pool.num_threads() <= 1 {
        1
    } else {
        pool.num_threads()
            .saturating_mul(2)
            .min(n_rows / (PARALLEL_MIN_ROWS / 2).max(1))
            .clamp(1, MAX_PARALLEL_SLOTS)
    };

    let eval_chunk = |start: usize, dst: &mut [G]| -> core::result::Result<f64, usize> {
        let backend = MathBackend::Auto.resolve().unwrap_or(MathBackend::Scalar);
        let mut ls_tile = [0.0_f64; MATH_TILE_LEN];
        let mut exp_tile = [0.0_f64; MATH_TILE_LEN];
        let mut sum_w = 0.0_f64;
        let total = dst.len();
        let mut off = 0usize;
        while off < total {
            let m = (total - off).min(MATH_TILE_LEN);
            let tile_start = start + off;
            for j in 0..m {
                ls_tile[j] = scores[2 * (tile_start + j) + 1];
            }
            let scale = if output_idx == 0 { -2.0 } else { -1.0 };
            exp_clamped_scaled_f64_into_resolved(
                &ls_tile[..m],
                NORMAL_NLL_LOG_SIGMA_MIN,
                NORMAL_NLL_LOG_SIGMA_MAX,
                scale,
                &mut exp_tile[..m],
                backend,
            );
            for j in 0..m {
                let row = tile_start + j;
                let mu = scores[2 * row];
                let ls = ls_tile[j];
                let y = targets.at_f64(row);
                if !mu.is_finite() || !ls.is_finite() || !y.is_finite() {
                    return Err(row);
                }
                let w = match weights {
                    Some(ws) => {
                        let wv = ws.at_f64(row);
                        if !wv.is_finite() || wv < 0.0 {
                            return Err(row);
                        }
                        wv
                    }
                    None => 1.0,
                };
                if w == 0.0 {
                    dst[off + j] = G::default();
                } else {
                    let r = mu - y;
                    let (g_raw, h_raw) = if output_idx == 0 {
                        let inv_var = exp_tile[j];
                        (r * inv_var, inv_var.max(NORMAL_NLL_MU_HESS_FLOOR))
                    } else {
                        let z = r * exp_tile[j];
                        let z2 = z * z;
                        (1.0 - z2, (2.0 * z2).max(NORMAL_NLL_LOG_SIGMA_HESS_FLOOR))
                    };
                    let Some(gh) = G::from_f64_checked(g_raw * w, h_raw * w) else {
                        return Err(row);
                    };
                    dst[off + j] = gh;
                    sum_w += w;
                }
            }
            off += m;
        }
        Ok(sum_w)
    };

    let diagnose_err = |row: usize| -> ArborError {
        let y = targets.at_f64(row);
        if !y.is_finite() {
            return ArborError::InvalidFloat {
                context: "targets",
                index: row,
                value: y,
            };
        }
        let mu = scores[2 * row];
        if !mu.is_finite() {
            return ArborError::InvalidFloat {
                context: "scores",
                index: 2 * row,
                value: mu,
            };
        }
        let ls = scores[2 * row + 1];
        if !ls.is_finite() {
            return ArborError::InvalidFloat {
                context: "scores",
                index: 2 * row + 1,
                value: ls,
            };
        }
        if let Some(ws) = weights {
            let w = ws.at_f64(row);
            if !w.is_finite() || w < 0.0 {
                return ArborError::InvalidFloat {
                    context: "weights",
                    index: row,
                    value: w,
                };
            }
        }
        ArborError::InvalidFloat {
            context: CTX,
            index: 2 * row + output_idx,
            value: scores[2 * row + output_idx],
        }
    };

    if parts <= 1 {
        let sum_w = eval_chunk(0, out_gh).map_err(diagnose_err)?;
        if weights.is_some() && (!sum_w.is_finite() || sum_w <= 0.0) {
            return Err(ArborError::InvalidData {
                context: "weights",
                reason: format!("total sample weight must be finite and > 0.0, got {sum_w}"),
            });
        }
        return Ok(());
    }

    let slots: [GradChunkSlot<'_, G>; MAX_PARALLEL_SLOTS] =
        [const { CacheLineAligned::new(Mutex::new(None)) }; MAX_PARALLEL_SLOTS];
    let weight_sums: [CacheLineAligned<Mutex<f64>>; MAX_PARALLEL_SLOTS] =
        [const { CacheLineAligned::new(Mutex::new(0.0)) }; MAX_PARALLEL_SLOTS];
    let base = n_rows / parts;
    let rem = n_rows % parts;
    let mut rest = out_gh;
    let mut offset = 0usize;
    for (t, slot) in slots.iter().take(parts).enumerate() {
        let len = base + usize::from(t < rem);
        let (head, tail) = rest.split_at_mut(len);
        *slot.lock().unwrap_or_else(|e| e.into_inner()) = Some((offset, head));
        offset += len;
        rest = tail;
    }

    let next_chunk = AtomicUsize::new(0);
    let first_err = AtomicUsize::new(usize::MAX);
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
            if start >= first_err.load(Ordering::Relaxed) {
                return;
            }
            match eval_chunk(start, dst_chunk) {
                Ok(local_w) => {
                    *weight_sums[cid].lock().unwrap_or_else(|e| e.into_inner()) = local_w;
                }
                Err(bad_row) => {
                    first_err.fetch_min(bad_row, Ordering::Relaxed);
                    return;
                }
            }
        }
    });

    let err_row = first_err.load(Ordering::Relaxed);
    if err_row != usize::MAX {
        return Err(diagnose_err(err_row));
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

/// Evaluates deterministic weighted mean Gaussian negative log-likelihood
/// `sum_i w_i * (0.5*ln(2*pi) + s_c + 0.5 * ((mu_i - y_i) * exp(-s_c))^2) / sum_i w_i`
/// (`1T == NT` `0`-ULP bit-identical).
pub fn eval_normal_nll_loss_slice(
    scores: &[f64],
    targets: FloatSlice<'_>,
    weights: Option<FloatSlice<'_>>,
    determinism: &DeterminismConfig,
    pool: &ThreadPool,
) -> Result<f64> {
    const CTX: &str = "eval_normal_nll_loss";
    determinism.validate()?;
    let n_rows = validate_non_empty_targets(CTX, targets)?;
    check_slice_shape(CTX, scores.len(), n_rows, 2)?;
    validate_optional_weights_len(weights, n_rows)?;

    let (sum_loss, sum_w, _) = wave_reduce_3(
        n_rows,
        determinism.deterministic_row_block_size,
        pool,
        |start, end| {
            let backend = MathBackend::Auto.resolve().unwrap_or(MathBackend::Scalar);
            let mut ls_tile = [0.0_f64; MATH_TILE_LEN];
            let mut inv_sigma_tile = [0.0_f64; MATH_TILE_LEN];
            let mut b_loss = 0.0_f64;
            let mut b_w = 0.0_f64;
            let mut tile_start = start;
            while tile_start < end {
                let m = (end - tile_start).min(MATH_TILE_LEN);
                for j in 0..m {
                    ls_tile[j] = scores[2 * (tile_start + j) + 1];
                }
                exp_clamped_scaled_f64_into_resolved(
                    &ls_tile[..m],
                    NORMAL_NLL_LOG_SIGMA_MIN,
                    NORMAL_NLL_LOG_SIGMA_MAX,
                    -1.0,
                    &mut inv_sigma_tile[..m],
                    backend,
                );
                for j in 0..m {
                    let i = tile_start + j;
                    let y = targets.at_f64(i);
                    let mu = scores[2 * i];
                    let ls = ls_tile[j];
                    if !y.is_finite() || !mu.is_finite() || !ls.is_finite() {
                        return Err(i);
                    }
                    let w = match weights {
                        Some(ws) => {
                            let wv = ws.at_f64(i);
                            if !wv.is_finite() || wv < 0.0 {
                                return Err(i);
                            }
                            wv
                        }
                        None => 1.0,
                    };
                    if w > 0.0 {
                        let s_c = ls.clamp(NORMAL_NLL_LOG_SIGMA_MIN, NORMAL_NLL_LOG_SIGMA_MAX);
                        let z = (mu - y) * inv_sigma_tile[j];
                        b_loss += w * (HALF_LN_2PI + s_c + 0.5 * z * z);
                        b_w += w;
                    }
                }
                tile_start += m;
            }
            Ok((b_loss, b_w, 0.0))
        },
        |bad_row| {
            let y = targets.at_f64(bad_row);
            if !y.is_finite() {
                return ArborError::InvalidFloat {
                    context: "targets",
                    index: bad_row,
                    value: y,
                };
            }
            let mu = scores[2 * bad_row];
            if !mu.is_finite() {
                return ArborError::InvalidFloat {
                    context: "scores",
                    index: 2 * bad_row,
                    value: mu,
                };
            }
            let ls = scores[2 * bad_row + 1];
            if !ls.is_finite() {
                return ArborError::InvalidFloat {
                    context: "scores",
                    index: 2 * bad_row + 1,
                    value: ls,
                };
            }
            let w = weights.map_or(1.0, |ws| ws.at_f64(bad_row));
            ArborError::InvalidFloat {
                context: "weights",
                index: bad_row,
                value: w,
            }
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
            reason: format!("computed NormalNLL loss is non-finite: {loss}"),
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
                let (idcg, _, _) =
                    lambdarank_query_idcg_and_range(FloatSlice::F32(qt), 0, m, ndcg_cut);
                let inv_idcg = 1.0 / idcg;
                let mut order: Vec<usize> = (0..m).collect();
                // Permutation and stop-gradient Burges weights fixed at base `scores`!
                order.sort_unstable_by(|&a, &b| {
                    scores[offset + b]
                        .total_cmp(&scores[offset + a])
                        .then_with(|| a.cmp(&b))
                });
                let has_spread = scores[offset + order[0]] > scores[offset + order[m - 1]];
                let mut sum_lambdas = 0.0_f64;
                let mut pairs: Vec<(usize, usize, f64)> = Vec::new();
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
                        let base_raw_ds = scores[offset + h] - scores[offset + l];
                        let d_ndcg_eff = if has_spread {
                            d_ndcg / (0.01 + base_raw_ds.abs())
                        } else {
                            d_ndcg
                        };
                        let (_, q0) = sigmoid_pair_f64(LAMBDARANK_SIGMA * base_raw_ds);
                        sum_lambdas += 2.0 * (LAMBDARANK_SIGMA * q0 * d_ndcg_eff);
                        pairs.push((h, l, d_ndcg_eff));
                    }
                }
                let norm_factor = if sum_lambdas > 0.0 {
                    (sum_lambdas.ln_1p() / sum_lambdas) / core::f64::consts::LN_2
                } else {
                    1.0 / core::f64::consts::LN_2
                };
                let w_q = w_opt.map_or(1.0, |ws| f64::from(ws[offset]));
                for (h, l, d_ndcg_eff) in pairs {
                    let ds = LAMBDARANK_SIGMA * (s[offset + h] - s[offset + l]);
                    // ln(1 + exp(-ds))
                    let pair_loss = if ds >= 0.0 {
                        (-ds).exp().ln_1p()
                    } else {
                        -ds + ds.exp().ln_1p()
                    };
                    total += w_q * norm_factor * d_ndcg_eff * pair_loss;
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
                    // Exact 1x diagonal curvature => hess == d^2 Phi / ds_i^2.
                    assert!(
                        (f64::from(gh[i].hess) - fd_h).abs() < 1e-5,
                        "LambdaRank hess FD mismatch k={ndcg_k} i={i}: hess={}, fd_h={fd_h}",
                        gh[i].hess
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

        // Finite-difference exactness against the truncated local tangent pair potential
        // Phi(s) = sum_{r_a < K, r_b > r_a, y differ} norm_factor * dNDCG_eff * ln(1 + exp(-(s_h - s_l))).
        let m = scores.len();
        let (idcg, _, _) =
            lambdarank_query_idcg_and_range(FloatSlice::F32(&targets), 0, m, k as usize);
        let inv_idcg = 1.0 / idcg;
        let has_spread = scores[0] > scores[m - 1];
        let mut sum_lambdas = 0.0_f64;
        let mut pairs: Vec<(usize, usize, f64)> = Vec::new();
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
                let base_raw_ds = scores[h] - scores[l];
                let d_ndcg_eff = if has_spread {
                    d_ndcg / (0.01 + base_raw_ds.abs())
                } else {
                    d_ndcg
                };
                let (_, q0) = sigmoid_pair_f64(LAMBDARANK_SIGMA * base_raw_ds);
                sum_lambdas += 2.0 * (LAMBDARANK_SIGMA * q0 * d_ndcg_eff);
                pairs.push((h, l, d_ndcg_eff));
            }
        }
        let norm_factor = if sum_lambdas > 0.0 {
            (sum_lambdas.ln_1p() / sum_lambdas) / core::f64::consts::LN_2
        } else {
            1.0 / core::f64::consts::LN_2
        };
        let potential = |s: &[f64]| -> f64 {
            let mut total = 0.0_f64;
            for &(h, l, d_ndcg_eff) in &pairs {
                let ds = LAMBDARANK_SIGMA * (s[h] - s[l]);
                let pair_loss = if ds >= 0.0 {
                    (-ds).exp().ln_1p()
                } else {
                    -ds + ds.exp().ln_1p()
                };
                total += norm_factor * d_ndcg_eff * pair_loss;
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
                (f64::from(gh_k[i].hess) - fd_h).abs() < 1e-5,
                "truncated hess FD mismatch i={i}: hess={}, fd={fd_h}",
                gh_k[i].hess
            );
        }
    }

    #[test]
    fn wp6b_3b_lambdarank_batched_equals_single_query_and_all_backends_zero_ulp() {
        use crate::types::GradHessF64;

        let pool1 = ThreadPool::new(1).unwrap();
        let pool4 = ThreadPool::new(if cfg!(miri) { 2 } else { 4 }).unwrap();

        // Mixed query sizes including every boundary (`1, 2, 7, 14, 31, 32, 33, 128`),
        // `m = 32 -> 33 -> 12` interleaved flush, `> 16` consecutive small queries (`batch_q == 16`),
        // and consecutive `m = 32` queries overflowing `512` pairs (`496 + 496 > 512`).
        let mut groups: Vec<u32> = vec![
            1, 2, 7, 14, 31, 32, 32, 33, 12, 128, 3, 4, 5, 6, 8, 9, 10, 11, 13, 15, 16, 17, 18, 19,
            20, 21, 22, 23, 24, 32, 33, 12,
        ];
        if !cfg!(miri) {
            groups.extend([1, 2, 31, 32, 33, 64, 14, 7, 32, 32, 12, 128]);
        }

        let mut rng = Xoshiro256PlusPlus::from_seed(0x6B3B_0001);
        let mut scores = Vec::new();
        let mut targets_f64 = Vec::new();
        let mut weights_f64 = Vec::new();
        for (q, &m) in groups.iter().enumerate() {
            let w_q = if q % 11 == 0 {
                0.0_f64
            } else {
                0.5 * (1 + (q % 5)) as f64
            };
            let tie_signed_zero = q % 7 == 1;
            let all_equal_rel = q % 9 == 0;
            for j in 0..m {
                let rel = if all_equal_rel {
                    2u32
                } else {
                    (rng.next_u64() % 5) as u32
                };
                let s = if tie_signed_zero || (q % 7 == 2 && j < 4) {
                    if j % 2 == 0 { -0.0_f64 } else { 0.0_f64 }
                } else {
                    (rng.next_f64() - 0.5) * 12.0
                };
                scores.push(s);
                targets_f64.push(f64::from(rel));
                weights_f64.push(w_q);
            }
        }
        let n = scores.len();

        let mut backends = vec![MathBackend::Scalar];
        if MathBackend::Avx2Fma.resolve().is_ok() {
            backends.push(MathBackend::Avx2Fma);
        }
        if MathBackend::Avx512.resolve().is_ok() {
            backends.push(MathBackend::Avx512);
        }

        let mut scratch1 = LambdaRankScratch::try_from_groups(&groups, 1).unwrap();
        let mut scratch4 =
            LambdaRankScratch::try_from_groups(&groups, pool4.num_threads()).unwrap();
        let mut single_ts = LambdaRankThreadScratch::with_max_group_len(128);
        let unit_discounts: Vec<f64> = (0..128).map(lambdarank_discount_f64).collect();

        for &ndcg_cut in &[1usize, 5, 32, usize::MAX] {
            let ndcg_u32 = u32::try_from(ndcg_cut).unwrap_or(u32::MAX);

            // Reference: direct `compute_lambdarank_single_query` (unbatched WP-6A-4 path)
            // under `MathBackend::Scalar`.
            let mut ref_gh64 = vec![GradHessF64::default(); n];
            let mut ref_gh32 = vec![GradHess::default(); n];
            let mut offset = 0usize;
            for &g in &groups {
                let m = g as usize;
                compute_lambdarank_single_query(
                    offset,
                    m,
                    &scores,
                    FloatSlice::F64(&targets_f64),
                    Some(FloatSlice::F64(&weights_f64)),
                    ndcg_cut,
                    &unit_discounts,
                    MathBackend::Scalar,
                    &mut ref_gh64[offset..offset + m],
                    &mut single_ts,
                )
                .unwrap();
                compute_lambdarank_single_query(
                    offset,
                    m,
                    &scores,
                    FloatSlice::F64(&targets_f64),
                    Some(FloatSlice::F64(&weights_f64)),
                    ndcg_cut,
                    &unit_discounts,
                    MathBackend::Scalar,
                    &mut ref_gh32[offset..offset + m],
                    &mut single_ts,
                )
                .unwrap();
                offset += m;
            }

            // Direct `compute_lambdarank_query_range` with exact `ndcg_cut` (including `usize::MAX`)
            // vs `compute_lambdarank_single_query`: must be 0-ULP bit-exact!
            let mut query_offsets = Vec::with_capacity(groups.len() + 1);
            query_offsets.push(0);
            let mut acc = 0usize;
            for &g in &groups {
                acc += g as usize;
                query_offsets.push(acc);
            }
            let mut range_gh64 = vec![GradHessF64::default(); n];
            compute_lambdarank_query_range(
                0,
                groups.len(),
                &query_offsets,
                &scores,
                FloatSlice::F64(&targets_f64),
                Some(FloatSlice::F64(&weights_f64)),
                ndcg_cut,
                &unit_discounts,
                MathBackend::Scalar,
                &mut range_gh64,
                &mut single_ts,
            )
            .unwrap();
            for i in 0..n {
                assert_eq!(
                    range_gh64[i].grad.to_bits(),
                    ref_gh64[i].grad.to_bits(),
                    "ndcg_cut={ndcg_cut} Batched==SingleQuery f64 grad mismatch at row {i}"
                );
                assert_eq!(
                    range_gh64[i].hess.to_bits(),
                    ref_gh64[i].hess.to_bits(),
                    "ndcg_cut={ndcg_cut} Batched==SingleQuery f64 hess mismatch at row {i}"
                );
            }

            // Verify every available backend (`Scalar == Avx2Fma == Avx512`) on BOTH 1T and NT
            // matches `SingleQuery(Scalar)` to 0 ULP (on Miri, `Scalar == Avx2Fma == Avx512` on the
            // same `scratch1` is still strict 0-ULP, while cross-scratch `1T == NT` allows tight
            // relative tolerance for Miri's intentional `f64::log2` nondeterminism).
            let mut scalar_1t_baseline: Option<Vec<GradHessF64>> = None;
            for &backend in &backends {
                let mut got64_1 = vec![GradHessF64::default(); n];
                let mut got64_4 = vec![GradHessF64::default(); n];
                let mut got32_4 = vec![GradHess::default(); n];
                compute_lambdarank_gradients_with_scratch_slice_backend(
                    &scores,
                    FloatSlice::F64(&targets_f64),
                    Some(FloatSlice::F64(&weights_f64)),
                    &groups,
                    ndcg_u32,
                    backend,
                    &mut got64_1,
                    &mut scratch1,
                    &pool1,
                )
                .unwrap();
                compute_lambdarank_gradients_with_scratch_slice_backend(
                    &scores,
                    FloatSlice::F64(&targets_f64),
                    Some(FloatSlice::F64(&weights_f64)),
                    &groups,
                    ndcg_u32,
                    backend,
                    &mut got64_4,
                    &mut scratch4,
                    &pool4,
                )
                .unwrap();
                compute_lambdarank_gradients_with_scratch_slice_backend(
                    &scores,
                    FloatSlice::F64(&targets_f64),
                    Some(FloatSlice::F64(&weights_f64)),
                    &groups,
                    ndcg_u32,
                    backend,
                    &mut got32_4,
                    &mut scratch4,
                    &pool4,
                )
                .unwrap();

                if let Some(base) = &scalar_1t_baseline {
                    for i in 0..n {
                        assert_eq!(
                            got64_1[i].grad.to_bits(),
                            base[i].grad.to_bits(),
                            "backend={backend:?}==Scalar ndcg={ndcg_u32} 0-ULP grad mismatch at row {i}"
                        );
                        assert_eq!(
                            got64_1[i].hess.to_bits(),
                            base[i].hess.to_bits(),
                            "backend={backend:?}==Scalar ndcg={ndcg_u32} 0-ULP hess mismatch at row {i}"
                        );
                    }
                } else {
                    scalar_1t_baseline = Some(got64_1.clone());
                }

                for i in 0..n {
                    #[cfg(not(miri))]
                    {
                        assert_eq!(
                            got64_1[i].grad.to_bits(),
                            ref_gh64[i].grad.to_bits(),
                            "backend={backend:?} ndcg={ndcg_u32} 1T f64 grad mismatch at row {i}"
                        );
                        assert_eq!(
                            got64_1[i].hess.to_bits(),
                            ref_gh64[i].hess.to_bits(),
                            "backend={backend:?} ndcg={ndcg_u32} 1T f64 hess mismatch at row {i}"
                        );
                        assert_eq!(
                            got64_4[i].grad.to_bits(),
                            ref_gh64[i].grad.to_bits(),
                            "backend={backend:?} ndcg={ndcg_u32} NT f64 grad mismatch at row {i}"
                        );
                        assert_eq!(
                            got64_4[i].hess.to_bits(),
                            ref_gh64[i].hess.to_bits(),
                            "backend={backend:?} ndcg={ndcg_u32} NT f64 hess mismatch at row {i}"
                        );
                        assert_eq!(
                            got32_4[i].grad.to_bits(),
                            ref_gh32[i].grad.to_bits(),
                            "backend={backend:?} ndcg={ndcg_u32} NT f32 grad mismatch at row {i}"
                        );
                        assert_eq!(
                            got32_4[i].hess.to_bits(),
                            ref_gh32[i].hess.to_bits(),
                            "backend={backend:?} ndcg={ndcg_u32} NT f32 hess mismatch at row {i}"
                        );
                    }
                    #[cfg(miri)]
                    {
                        let tg = ref_gh64[i].grad.abs().max(1.0) * 1e-11;
                        let th = ref_gh64[i].hess.abs().max(1.0) * 1e-11;
                        assert!((got64_1[i].grad - ref_gh64[i].grad).abs() <= tg);
                        assert!((got64_1[i].hess - ref_gh64[i].hess).abs() <= th);
                        assert!((got64_4[i].grad - ref_gh64[i].grad).abs() <= tg);
                        assert!((got64_4[i].hess - ref_gh64[i].hess).abs() <= th);
                        assert!(
                            (got32_4[i].grad - ref_gh32[i].grad).abs()
                                <= ref_gh32[i].grad.abs().max(1.0) * 1e-5
                        );
                        assert!(
                            (got32_4[i].hess - ref_gh32[i].hess).abs()
                                <= ref_gh32[i].hess.abs().max(1.0) * 1e-5
                        );
                    }
                }
            }
        }
    }

    #[test]
    fn issue4_offset_1e13_micro_1e_50_and_macro_weights_f64_kernels() {
        use crate::types::GradHessF64;

        let pool1 = ThreadPool::new(1).unwrap();
        let pool4 = ThreadPool::new(4).unwrap();
        let det = DeterminismConfig::new().with_deterministic(true);

        // 1. +1e13 offset invariance across N = 4096 (2 full 2048-row blocks, 64 under Miri).
        #[cfg(not(miri))]
        let n_off = 4096usize;
        #[cfg(miri)]
        let n_off = 64usize;

        let mut rng = Xoshiro256PlusPlus::from_seed(0x413);
        let y_base: Vec<f64> = (0..n_off).map(|_| rng.next_f64() * 2.0 - 1.0).collect();
        let y_shift: Vec<f64> = y_base.iter().map(|&y| 1e13_f64 + y).collect();
        let ulp_1e13 = 1e13_f64.next_up() - 1e13_f64;

        let l2_b1 = l2_init_score_slice(FloatSlice::F64(&y_base), None, &det, &pool1).unwrap();
        let l2_s1 = l2_init_score_slice(FloatSlice::F64(&y_shift), None, &det, &pool1).unwrap();
        let l2_s4 = l2_init_score_slice(FloatSlice::F64(&y_shift), None, &det, &pool4).unwrap();
        assert_eq!(l2_s1.to_bits(), l2_s4.to_bits());
        assert!(((l2_s1 - 1e13_f64) - l2_b1).abs() <= 4.0 * ulp_1e13);

        let hub_b =
            huber_init_score_slice(FloatSlice::F64(&y_base), None, 0.5, &det, &pool1).unwrap();
        let hub_s1 =
            huber_init_score_slice(FloatSlice::F64(&y_shift), None, 0.5, &det, &pool1).unwrap();
        let hub_s4 =
            huber_init_score_slice(FloatSlice::F64(&y_shift), None, 0.5, &det, &pool4).unwrap();
        assert_eq!(hub_s1.to_bits(), hub_s4.to_bits());
        assert!(((hub_s1 - 1e13_f64) - hub_b).abs() <= 4.0 * ulp_1e13);

        let l1_b = l1_init_score_slice(FloatSlice::F64(&y_base), None, &det, &pool1).unwrap();
        let l1_s = l1_init_score_slice(FloatSlice::F64(&y_shift), None, &det, &pool1).unwrap();
        assert!(((l1_s - 1e13_f64) - l1_b).abs() <= 4.0 * ulp_1e13);

        let q_b =
            quantile_init_score_slice(FloatSlice::F64(&y_base), None, 0.75, &det, &pool1).unwrap();
        let q_s =
            quantile_init_score_slice(FloatSlice::F64(&y_shift), None, 0.75, &det, &pool1).unwrap();
        assert!(((q_s - 1e13_f64) - q_b).abs() <= 4.0 * ulp_1e13);

        // 2. 1e-50 micro-scale equivariance (below f32::MIN_POSITIVE) including Huber bracket_tol fix!
        let s = 1e-50_f64;
        let y_micro: Vec<f64> = y_base[..64].iter().map(|&y| y * s).collect();
        let y_unit: Vec<f64> = y_base[..64].to_vec();
        let hub_unit =
            huber_init_score_slice(FloatSlice::F64(&y_unit), None, 0.5, &det, &pool1).unwrap();
        let hub_micro =
            huber_init_score_slice(FloatSlice::F64(&y_micro), None, 0.5 * s, &det, &pool1).unwrap();
        assert!(
            ((hub_micro / s) - hub_unit).abs() < 1e-11,
            "Huber 1e-50 bracket_tol regression: hub_micro/s={}, hub_unit={hub_unit}",
            hub_micro / s
        );

        let y_pois_micro: Vec<f64> = (0..32).map(|i| s * ((i as f64 * 0.1).exp())).collect();
        let pois_init =
            poisson_init_score_slice(FloatSlice::F64(&y_pois_micro), None, &det, &pool1).unwrap();
        assert!(pois_init.is_finite() && pois_init < -100.0);

        // GradHessF64 preserves 1e-50 gradients accurately where f32 underflows to 0.0.
        let scores_micro = vec![hub_micro; 64];
        let mut gh_f64 = vec![GradHessF64::default(); 64];
        compute_l2_gradients_slice(
            &scores_micro,
            FloatSlice::F64(&y_micro),
            None,
            &mut gh_f64,
            &pool4,
        )
        .unwrap();
        assert!(gh_f64.iter().any(|g| g.grad != 0.0 && g.grad.abs() < 1e-45));

        // 3. 1e40 overflow rejection on GradHess vs acceptance on GradHessF64; sum_w=inf rejected.
        let y_small = [1.0_f64, 2.0];
        let s_small = [0.5_f64, 1.5];
        let w_1e40 = [1e40_f64, 1e40];
        let mut out_f32 = [GradHess::default(); 2];
        assert!(matches!(
            compute_l2_gradients_slice(
                &s_small,
                FloatSlice::F64(&y_small),
                Some(FloatSlice::F64(&w_1e40)),
                &mut out_f32,
                &pool1,
            ),
            Err(ArborError::InvalidFloat { index: 0, .. })
        ));
        let mut out_f64 = [GradHessF64::default(); 2];
        compute_l2_gradients_slice(
            &s_small,
            FloatSlice::F64(&y_small),
            Some(FloatSlice::F64(&w_1e40)),
            &mut out_f64,
            &pool1,
        )
        .unwrap();
        assert_eq!(out_f64[0], GradHessF64::new(-0.5e40, 1e40));

        let w_overflow = [1e308_f64, 1e308];
        assert!(matches!(
            validate_weights_slice(FloatSlice::F64(&w_overflow), 2),
            Err(ArborError::InvalidData {
                context: "weights",
                ..
            })
        ));
        assert!(matches!(
            compute_l2_gradients_slice(
                &s_small,
                FloatSlice::F64(&y_small),
                Some(FloatSlice::F64(&w_overflow)),
                &mut out_f64,
                &pool1,
            ),
            Err(ArborError::InvalidData {
                context: "weights",
                ..
            })
        ));
    }

    #[test]
    fn issue8_mape_kernels_zero_extreme_targets_and_1t_nt_parity() {
        use crate::types::GradHessF64;

        let pool1 = ThreadPool::new(1).unwrap();
        let pool4 = ThreadPool::new(4).unwrap();
        let det = DeterminismConfig::new().with_deterministic(true);

        // Overflow-safe extreme target & score loss check.
        assert_eq!(mape_loss_sample(0.0, 2.5), 2.5);
        assert_eq!(mape_loss_sample(-0.0, -2.5), 2.5);
        assert_eq!(mape_loss_sample(-50.0, -40.0), 10.0 / 50.0);
        let extreme = mape_loss_sample(-1e307, 1e307);
        assert!(extreme.is_finite() && (extreme - 2.0).abs() < 1e-12);

        // Near-zero, zero, negative, and macro targets.
        let targets = [0.0_f64, -0.0, 1e-300, 0.5, -0.99, -50.0, 1e12];
        let scores = [0.25_f64, -0.25, 0.0, 0.5, -2.0, -40.0, 1e12 - 5.0];
        let weights = [1.0_f64, 2.0, 1.5, 0.0, 3.0, 2.5, 4.0];

        let init1 = mape_init_score(
            FloatSlice::F64(&targets),
            Some(FloatSlice::F64(&weights)),
            &det,
            &pool1,
        )
        .unwrap();
        let init4 = mape_init_score(
            FloatSlice::F64(&targets),
            Some(FloatSlice::F64(&weights)),
            &det,
            &pool4,
        )
        .unwrap();
        assert!(init1.is_finite());
        assert_eq!(init1.to_bits(), init4.to_bits());

        // Pathological subnormal weight + 1e308 target underflows effective weight sum -> InvalidData.
        let bad_y = [1e308_f64, 1e308];
        let bad_w = [1e-300_f64, 1e-300];
        assert!(matches!(
            mape_init_score(
                FloatSlice::F64(&bad_y),
                Some(FloatSlice::F64(&bad_w)),
                &det,
                &pool1,
            ),
            Err(ArborError::InvalidData {
                context: "mape_init_score",
                ..
            })
        ));

        let mut gh1 = vec![GradHessF64::default(); targets.len()];
        let mut gh4 = vec![GradHessF64::default(); targets.len()];
        compute_mape_gradients(
            &scores,
            FloatSlice::F64(&targets),
            Some(FloatSlice::F64(&weights)),
            &mut gh1,
            &pool1,
        )
        .unwrap();
        compute_mape_gradients(
            &scores,
            FloatSlice::F64(&targets),
            Some(FloatSlice::F64(&weights)),
            &mut gh4,
            &pool4,
        )
        .unwrap();
        assert_eq!(gh1, gh4);
        assert_eq!(gh1[3], GradHessF64::new(0.0, 0.0)); // zero weight
        assert_eq!(gh1[0], GradHessF64::new(1.0, 1.0)); // f > y, denom = 1.0
        assert_eq!(gh1[5], GradHessF64::new(2.5 / 50.0, 2.5));

        let loss1 = eval_mape_loss(
            &scores,
            FloatSlice::F64(&targets),
            Some(FloatSlice::F64(&weights)),
            &det,
            &pool1,
        )
        .unwrap();
        let loss4 = eval_mape_loss(
            &scores,
            FloatSlice::F64(&targets),
            Some(FloatSlice::F64(&weights)),
            &det,
            &pool4,
        )
        .unwrap();
        assert_eq!(loss1.to_bits(), loss4.to_bits());
        assert!(loss1.is_finite() && loss1 > 0.0);
    }

    #[test]
    fn issue8_multiclass_ova_zero_ulp_parity_with_k_binary_logloss() {
        use crate::types::GradHessF64;

        let pool1 = ThreadPool::new(1).unwrap();
        let pool4 = ThreadPool::new(4).unwrap();
        let det = DeterminismConfig::new().with_deterministic(true);

        #[cfg(not(miri))]
        let n = 4123usize;
        #[cfg(miri)]
        let n = 64usize;
        let k_classes = 4usize;

        let mut rng = Xoshiro256PlusPlus::from_seed(0x0FA4);
        let targets: Vec<f64> = (0..n).map(|i| ((i * 7 + 1) % k_classes) as f64).collect();
        let weights: Vec<f64> = (0..n)
            .map(|i| {
                if i % 11 == 0 {
                    0.0
                } else {
                    0.25 + rng.next_f64() * 3.0
                }
            })
            .collect();
        let scores: Vec<f64> = (0..n * k_classes)
            .map(|_| rng.next_f64() * 12.0 - 6.0)
            .collect();

        // 1. 0-ULP init_scores parity vs K independent binary_logloss_init_score_slice calls + 1T==4T.
        let ova_init1 = multiclass_ova_init_scores(
            FloatSlice::F64(&targets),
            Some(FloatSlice::F64(&weights)),
            k_classes as u32,
            &det,
            &pool1,
        )
        .unwrap();
        let ova_init4 = multiclass_ova_init_scores(
            FloatSlice::F64(&targets),
            Some(FloatSlice::F64(&weights)),
            k_classes as u32,
            &det,
            &pool4,
        )
        .unwrap();
        for k in 0..k_classes {
            #[cfg(not(miri))]
            assert_eq!(ova_init1[k].to_bits(), ova_init4[k].to_bits());
            #[cfg(miri)]
            assert!(ova_init1[k].to_bits().abs_diff(ova_init4[k].to_bits()) <= 16);
            let zk: Vec<f64> = targets
                .iter()
                .map(|&y| if y as usize == k { 1.0 } else { 0.0 })
                .collect();
            let bin_init = binary_logloss_init_score_slice(
                FloatSlice::F64(&zk),
                Some(FloatSlice::F64(&weights)),
                &det,
                &pool1,
            )
            .unwrap();
            #[cfg(not(miri))]
            assert_eq!(
                ova_init1[k].to_bits(),
                bin_init.to_bits(),
                "0-ULP OVA vs Binary init_score mismatch at class {k}"
            );
            #[cfg(miri)]
            assert!(
                ova_init1[k].to_bits().abs_diff(bin_init.to_bits()) <= 16,
                "OVA vs Binary init_score mismatch under Miri at class {k}"
            );
        }

        // Empty class & single-class fold safety.
        let sparse_cls = [0.0_f64, 2.0, 0.0, 2.0];
        let sparse_init =
            multiclass_ova_init_scores(FloatSlice::F64(&sparse_cls), None, 4, &det, &pool1)
                .unwrap();
        assert!(sparse_init.iter().all(|v| v.is_finite()));
        assert!((sparse_init[1] - ((1e-15_f64 / (1.0 - 1e-15)).ln())).abs() < 1e-12);

        // 2. 0-ULP gradient parity (both GradHess and GradHessF64, 1T == 4T, all & per-class).
        let mut ova_gh1 = vec![GradHessF64::default(); n * k_classes];
        let mut ova_gh4 = vec![GradHessF64::default(); n * k_classes];
        compute_multiclass_ova_gradients(
            &scores,
            FloatSlice::F64(&targets),
            Some(FloatSlice::F64(&weights)),
            k_classes as u32,
            &mut ova_gh1,
            &pool1,
        )
        .unwrap();
        compute_multiclass_ova_gradients(
            &scores,
            FloatSlice::F64(&targets),
            Some(FloatSlice::F64(&weights)),
            k_classes as u32,
            &mut ova_gh4,
            &pool4,
        )
        .unwrap();
        #[cfg(not(miri))]
        assert_eq!(ova_gh1, ova_gh4);
        #[cfg(miri)]
        for (a, b) in ova_gh1.iter().zip(&ova_gh4) {
            assert!((a.grad - b.grad).abs() <= 1e-12 * a.grad.abs().max(1.0));
            assert!((a.hess - b.hess).abs() <= 1e-12 * a.hess.abs().max(1.0));
        }

        for k in 0..k_classes {
            let zk: Vec<f64> = targets
                .iter()
                .map(|&y| if y as usize == k { 1.0 } else { 0.0 })
                .collect();
            let sk: Vec<f64> = (0..n).map(|r| scores[r * k_classes + k]).collect();
            let mut bin_gh = vec![GradHessF64::default(); n];
            compute_binary_logloss_gradients_slice(
                &sk,
                FloatSlice::F64(&zk),
                Some(FloatSlice::F64(&weights)),
                &mut bin_gh,
                &pool1,
            )
            .unwrap();
            let mut cls_gh = vec![GradHessF64::default(); n];
            compute_multiclass_ova_gradients_for_class(
                &scores,
                FloatSlice::F64(&targets),
                Some(FloatSlice::F64(&weights)),
                k_classes as u32,
                k,
                &mut cls_gh,
                &pool4,
            )
            .unwrap();
            #[cfg(not(miri))]
            {
                assert_eq!(&ova_gh1[k * n..(k + 1) * n], bin_gh.as_slice());
                assert_eq!(cls_gh, bin_gh);
            }
            #[cfg(miri)]
            {
                for (a, b) in ova_gh1[k * n..(k + 1) * n].iter().zip(&bin_gh) {
                    assert!((a.grad - b.grad).abs() <= 1e-12 * a.grad.abs().max(1.0));
                    assert!((a.hess - b.hess).abs() <= 1e-12 * a.hess.abs().max(1.0));
                }
                for (a, b) in cls_gh.iter().zip(&bin_gh) {
                    assert!((a.grad - b.grad).abs() <= 1e-12 * a.grad.abs().max(1.0));
                    assert!((a.hess - b.hess).abs() <= 1e-12 * a.hess.abs().max(1.0));
                }
            }
        }

        // 3. Loss parity: eval_multiclass_ova_loss == sum_k eval_binary_logloss_raw_slice.
        let ova_loss1 = eval_multiclass_ova_loss(
            &scores,
            FloatSlice::F64(&targets),
            Some(FloatSlice::F64(&weights)),
            k_classes as u32,
            &det,
            &pool1,
        )
        .unwrap();
        let ova_loss4 = eval_multiclass_ova_loss(
            &scores,
            FloatSlice::F64(&targets),
            Some(FloatSlice::F64(&weights)),
            k_classes as u32,
            &det,
            &pool4,
        )
        .unwrap();
        #[cfg(not(miri))]
        assert_eq!(ova_loss1.to_bits(), ova_loss4.to_bits());
        #[cfg(miri)]
        assert!((ova_loss1 - ova_loss4).abs() <= 1e-12 * ova_loss1.abs().max(1.0));
        let mut sum_bin_loss = 0.0_f64;
        for k in 0..k_classes {
            let zk: Vec<f64> = targets
                .iter()
                .map(|&y| if y as usize == k { 1.0 } else { 0.0 })
                .collect();
            let sk: Vec<f64> = (0..n).map(|r| scores[r * k_classes + k]).collect();
            sum_bin_loss += eval_binary_logloss_raw_slice(
                &sk,
                FloatSlice::F64(&zk),
                Some(FloatSlice::F64(&weights)),
                &det,
                &pool1,
            )
            .unwrap();
        }
        assert!((ova_loss1 - sum_bin_loss).abs() < 1e-12);
    }

    #[test]
    fn issue8_xendcg_degenerate_saturation_neumann_oracle_and_1t_nt_parity() {
        use crate::types::GradHessF64;

        let pool1 = ThreadPool::new(1).unwrap();
        let pool4 = ThreadPool::new(4).unwrap();
        let det = DeterminismConfig::new().with_deterministic(true);

        // 1. Degenerate groups: 1-item, all-zero, all-equal, and 0-weight -> exact (0.0, 0.0).
        let deg_groups = [1u32, 4, 3, 3];
        let deg_targets = [
            3.0_f64, // 1-item
            0.0, 0.0, 0.0, 0.0, // all-zero
            2.0, 2.0, 2.0, // all-equal
            3.0, 1.0, 0.0, // 0-weight query
        ];
        let deg_scores = [1.5, 0.2, -0.5, 0.9, 0.0, -1.0, 0.5, 2.0, 0.8, -0.4, 1.2];
        let deg_weights = [1.0_f64, 1.0, 1.0, 1.0, 1.0, 2.0, 2.0, 2.0, 0.0, 0.0, 0.0];
        let mut deg_gh = vec![GradHessF64::new(99.0, 99.0); deg_targets.len()];
        compute_xendcg_gradients(
            &deg_scores,
            FloatSlice::F64(&deg_targets),
            Some(FloatSlice::F64(&deg_weights)),
            &deg_groups,
            42,
            0,
            &mut deg_gh,
            &pool1,
        )
        .unwrap();
        assert!(deg_gh.iter().all(|&g| g == GradHessF64::new(0.0, 0.0)));

        // 2. Extreme margin saturation ([800, 0, -800] underflow + [720, 0, -1] subnormal):
        //    must remain finite, preserve zero-sum `<g, 1> == 0`, and match the exact analytical
        //    limit `g = [1 - phi_0/S_phi, -phi_1/S_phi, -phi_2/S_phi]` (not collapse `g_0 -> 0`).
        let sat_targets = [0.0_f64, 3.0, 1.0];
        let sat_groups = [3u32];
        let mut sat_rng = xendcg_query_rng(7, 3, 0);
        let sat_phi: Vec<f64> = sat_targets
            .iter()
            .map(|&y| ((1u64 << (y as u32)) as f64) - sat_rng.next_f64())
            .collect();
        let sat_s_phi: f64 = sat_phi.iter().sum();
        let sat_t1 = [
            1.0 - sat_phi[0] / sat_s_phi,
            -sat_phi[1] / sat_s_phi,
            -sat_phi[2] / sat_s_phi,
        ];
        for sat_scores in [[800.0_f64, 0.0, -800.0], [720.0_f64, 0.0, -1.0]] {
            let mut sat_f64 = [GradHessF64::default(); 3];
            let mut sat_f32 = [GradHess::default(); 3];
            compute_xendcg_gradients(
                &sat_scores,
                FloatSlice::F64(&sat_targets),
                None,
                &sat_groups,
                7,
                3,
                &mut sat_f64,
                &pool1,
            )
            .unwrap();
            compute_xendcg_gradients(
                &sat_scores,
                FloatSlice::F64(&sat_targets),
                None,
                &sat_groups,
                7,
                3,
                &mut sat_f32,
                &pool1,
            )
            .unwrap();
            assert!(
                sat_f64
                    .iter()
                    .all(|g| g.is_finite() && g.hess >= GLM_HESS_FLOOR)
            );
            assert!(sat_f32.iter().all(|g| g.is_finite() && g.hess > 0.0));
            let sum_g: f64 = sat_f64.iter().map(|g| g.grad).sum();
            assert!(
                sum_g.abs() < 1e-14,
                "xendcg saturation broke zero-sum for {sat_scores:?}: sum_g={sum_g}"
            );
            for i in 0..3 {
                assert!(
                    (sat_f64[i].grad - sat_t1[i]).abs() < 1e-14,
                    "xendcg saturation analytical limit mismatch for {sat_scores:?} at i={i}: got={}, expected={}",
                    sat_f64[i].grad,
                    sat_t1[i]
                );
            }
        }

        // 3. Moderate-gap algebraic oracle: argmax-split Neumann matches textbook (I + T + T^2) t1 < 1e-13.
        let mod_scores = [2.5_f64, -1.2, 0.4, 3.1, -0.7];
        let mod_targets = [2.0_f64, 0.0, 1.0, 4.0, 0.0];
        let m = mod_scores.len();
        let mut mod_gh = vec![GradHessF64::default(); m];
        compute_xendcg_gradients(
            &mod_scores,
            FloatSlice::F64(&mod_targets),
            None,
            &[m as u32],
            123,
            5,
            &mut mod_gh,
            &pool1,
        )
        .unwrap();
        // Textbook oracle in f64:
        let s_max = mod_scores.iter().copied().fold(f64::NEG_INFINITY, f64::max);
        let exps: Vec<f64> = mod_scores.iter().map(|&s| (s - s_max).exp()).collect();
        let z: f64 = exps.iter().sum();
        let rho: Vec<f64> = exps.iter().map(|&e| e / z).collect();
        let mut rng_oracle = xendcg_query_rng(123, 5, 0);
        let phi_tilde: Vec<f64> = mod_targets
            .iter()
            .map(|&y| ((1u64 << (y as u32)) as f64) - rng_oracle.next_f64())
            .collect();
        let s_phi: f64 = phi_tilde.iter().sum();
        let t1: Vec<f64> = (0..m).map(|i| rho[i] - phi_tilde[i] / s_phi).collect();
        let apply_t = |v: &[f64]| -> Vec<f64> {
            (0..m)
                .map(|i| {
                    let s: f64 = (0..m)
                        .filter(|&j| j != i)
                        .map(|j| v[j] / (1.0 - rho[j]))
                        .sum();
                    rho[i] * s
                })
                .collect()
        };
        let t2 = apply_t(&t1);
        let t3 = apply_t(&t2);
        for i in 0..m {
            let ref_g = t1[i] + t2[i] + t3[i];
            let ref_h = (rho[i] * (1.0 - rho[i])).max(GLM_HESS_FLOOR);
            assert!(
                (mod_gh[i].grad - ref_g).abs() < 1e-13,
                "Neumann grad mismatch i={i}: got={}, ref={ref_g}",
                mod_gh[i].grad
            );
            assert!(
                (mod_gh[i].hess - ref_h).abs() < 1e-13,
                "Neumann hess mismatch i={i}: got={}, ref={ref_h}",
                mod_gh[i].hess
            );
        }

        // 4. 0-ULP 1T == 4T parity across 64 queries with LambdaRankScratch + eval_ndcg_loss(None).
        #[cfg(not(miri))]
        let n_queries = 64usize;
        #[cfg(miri)]
        let n_queries = 8usize;
        let q_len = 6usize;
        let groups = vec![q_len as u32; n_queries];
        let total_rows = n_queries * q_len;
        let mut rng = Xoshiro256PlusPlus::from_seed(0x9876);
        let q_scores: Vec<f64> = (0..total_rows)
            .map(|_| rng.next_f64() * 8.0 - 4.0)
            .collect();
        let q_targets: Vec<f64> = (0..total_rows).map(|i| (i % 5) as f64).collect();
        let mut scratch1 = LambdaRankScratch::try_from_groups(&groups, 1).unwrap();
        let mut scratch4 = LambdaRankScratch::try_from_groups(&groups, 4).unwrap();
        let mut g1 = vec![GradHessF64::default(); total_rows];
        let mut g4 = vec![GradHessF64::default(); total_rows];

        compute_xendcg_gradients_with_scratch(
            &q_scores,
            FloatSlice::F64(&q_targets),
            None,
            &groups,
            2026,
            9,
            &mut g1,
            &mut scratch1,
            &pool1,
        )
        .unwrap();
        compute_xendcg_gradients_with_scratch(
            &q_scores,
            FloatSlice::F64(&q_targets),
            None,
            &groups,
            2026,
            9,
            &mut g4,
            &mut scratch4,
            &pool4,
        )
        .unwrap();
        for i in 0..total_rows {
            #[cfg(not(miri))]
            {
                assert_eq!(g1[i].grad.to_bits(), g4[i].grad.to_bits());
                assert_eq!(g1[i].hess.to_bits(), g4[i].hess.to_bits());
            }
            #[cfg(miri)]
            {
                assert!((g1[i].grad - g4[i].grad).abs() <= 1e-12 * g1[i].grad.abs().max(1.0));
                assert!((g1[i].hess - g4[i].hess).abs() <= 1e-12 * g1[i].hess.abs().max(1.0));
            }
        }

        // eval_ndcg_loss with None (full group) == Some(q_len) and 1T == 4T.
        let ndcg_full1 = eval_ndcg_loss_with_scratch(
            &q_scores,
            FloatSlice::F64(&q_targets),
            None,
            &groups,
            None,
            &det,
            &mut scratch1,
            &pool1,
        )
        .unwrap();
        let ndcg_full4 = eval_ndcg_loss_with_scratch(
            &q_scores,
            FloatSlice::F64(&q_targets),
            None,
            &groups,
            None,
            &det,
            &mut scratch4,
            &pool4,
        )
        .unwrap();
        let ndcg_cut = eval_ndcg_loss(
            &q_scores,
            FloatSlice::F64(&q_targets),
            None,
            &groups,
            Some(q_len as u32),
            &det,
            &pool1,
        )
        .unwrap();
        #[cfg(not(miri))]
        {
            assert_eq!(ndcg_full1.to_bits(), ndcg_full4.to_bits());
            assert_eq!(ndcg_full1.to_bits(), ndcg_cut.to_bits());
        }
        #[cfg(miri)]
        {
            assert!((ndcg_full1 - ndcg_full4).abs() <= 1e-12);
            assert!((ndcg_full1 - ndcg_cut).abs() <= 1e-12);
        }
    }

    #[test]
    fn multiclass_ova_invalid_target_reports_ova_context() {
        let pool = ThreadPool::new(1).unwrap();
        let det = DeterminismConfig::default();
        let bad_targets = [0.0_f64, 3.0, 1.0]; // class 3 is out of range for num_classes = 3
        let scores = [0.0_f64; 9];

        let err_init =
            multiclass_ova_init_scores(FloatSlice::F64(&bad_targets), None, 3, &det, &pool)
                .unwrap_err();
        assert!(
            matches!(
                err_init,
                ArborError::InvalidData {
                    context: "MulticlassOva::targets",
                    ..
                }
            ),
            "expected MulticlassOva::targets from init_scores, got {err_init:?}"
        );

        let mut gh_all = vec![crate::types::GradHessF64::default(); 9];
        let err_all = compute_multiclass_ova_gradients(
            &scores,
            FloatSlice::F64(&bad_targets),
            None,
            3,
            &mut gh_all,
            &pool,
        )
        .unwrap_err();
        assert!(
            matches!(
                err_all,
                ArborError::InvalidData {
                    context: "MulticlassOva::targets",
                    ..
                }
            ),
            "expected MulticlassOva::targets from compute_multiclass_ova_gradients, got {err_all:?}"
        );

        let mut gh_cls = vec![crate::types::GradHessF64::default(); 3];
        let err_cls = compute_multiclass_ova_gradients_for_class(
            &scores,
            FloatSlice::F64(&bad_targets),
            None,
            3,
            0,
            &mut gh_cls,
            &pool,
        )
        .unwrap_err();
        assert!(
            matches!(
                err_cls,
                ArborError::InvalidData {
                    context: "MulticlassOva::targets",
                    ..
                }
            ),
            "expected MulticlassOva::targets from compute_multiclass_ova_gradients_for_class, got {err_cls:?}"
        );

        let err_loss =
            eval_multiclass_ova_loss(&scores, FloatSlice::F64(&bad_targets), None, 3, &det, &pool)
                .unwrap_err();
        assert!(
            matches!(
                err_loss,
                ArborError::InvalidData {
                    context: "MulticlassOva::targets",
                    ..
                }
            ),
            "expected MulticlassOva::targets from eval_multiclass_ova_loss, got {err_loss:?}"
        );
    }

    #[test]
    fn softmax_exp_cache_dynamic_chunks_and_wave_reduce_3_bit_exact() {
        let pool1 = ThreadPool::new(1).unwrap();
        let pool4 = ThreadPool::new(4).unwrap();
        let n = if cfg!(miri) { 64 } else { 10_000 };
        let k_cases: &[usize] = if cfg!(miri) {
            &[3, 4, MAX_STACK_CLASSES, MAX_STACK_CLASSES + 1]
        } else {
            &[3, 4, 8, MAX_STACK_CLASSES, MAX_STACK_CLASSES + 3]
        };

        for &k in k_cases {
            let mut rng = Xoshiro256PlusPlus::from_seed(0x50F7_0000 + k as u64);
            let mut scores = Vec::with_capacity(n * k);
            let mut targets = Vec::with_capacity(n);
            let mut weights = Vec::with_capacity(n);
            for r in 0..n {
                for c in 0..k {
                    let s = if r == 0 && c == 0 {
                        500.0
                    } else if r == 0 && c == 1 {
                        -500.0
                    } else if r == 1 {
                        // Exact max tie across multiple classes
                        12.5
                    } else {
                        (rng.next_f64() - 0.5) * 20.0
                    };
                    scores.push(s);
                }
                targets.push((r % k) as f32);
                weights.push(if r % 19 == 0 {
                    0.0_f32
                } else {
                    0.25 + (r % 5) as f32
                });
            }

            let mut gh1 = vec![GradHess::default(); n * k];
            let mut gh4 = vec![GradHess::default(); n * k];
            compute_multiclass_softmax_gradients(
                &scores,
                &targets,
                Some(&weights),
                k as u32,
                &mut gh1,
                &pool1,
            )
            .unwrap();
            compute_multiclass_softmax_gradients(
                &scores,
                &targets,
                Some(&weights),
                k as u32,
                &mut gh4,
                &pool4,
            )
            .unwrap();

            // 1T == 4T 0-ULP bit identity across all classes and rows.
            // (Under Miri, libm `exp()` injects small per-call ULP noise.)
            for (i, (a, b)) in gh1.iter().zip(gh4.iter()).enumerate() {
                #[cfg(not(miri))]
                {
                    assert_eq!(a.grad.to_bits(), b.grad.to_bits(), "K={k} idx={i} grad");
                    assert_eq!(a.hess.to_bits(), b.hess.to_bits(), "K={k} idx={i} hess");
                }
                #[cfg(miri)]
                {
                    assert!(
                        (a.grad - b.grad).abs() <= 1e-6 * a.grad.abs().max(1.0),
                        "Miri K={k} idx={i} grad: {} vs {}",
                        a.grad,
                        b.grad
                    );
                    assert!(
                        (a.hess - b.hess).abs() <= 1e-6 * a.hess.abs().max(1.0),
                        "Miri K={k} idx={i} hess: {} vs {}",
                        a.hess,
                        b.hess
                    );
                }
            }

            // 0-ULP parity against uncached `multiclass_softmax_row_stats` + per-class oracle.
            let check_rows = if cfg!(miri) { n.min(8) } else { n.min(64) };
            for r in 0..check_rows {
                let row_scores = &scores[r * k..(r + 1) * k];
                let true_c = targets[r] as usize;
                let w64 = f64::from(weights[r]);
                let (max_s, argmax_k, sum_na, z) = multiclass_softmax_row_stats(row_scores);
                let mut row_g = vec![0.0_f64; k];
                let mut row_h = vec![0.0_f64; k];
                multiclass_softmax_row_grad_hess_f64(row_scores, true_c, &mut row_g, &mut row_h)
                    .unwrap();
                for c in 0..k {
                    let (ref_g, ref_h) = multiclass_class_grad_hess_from_stats(
                        row_scores[c],
                        c,
                        true_c,
                        max_s,
                        argmax_k,
                        sum_na,
                        z,
                    );
                    let expected = if w64 == 0.0 {
                        GradHess::default()
                    } else {
                        GradHess::from_f64_checked(ref_g * w64, ref_h * w64).unwrap()
                    };
                    let got = gh4[c * n + r];
                    #[cfg(not(miri))]
                    {
                        assert_eq!(
                            row_g[c].to_bits(),
                            ref_g.to_bits(),
                            "row_grad K={k} r={r} c={c}"
                        );
                        assert_eq!(
                            row_h[c].to_bits(),
                            ref_h.to_bits(),
                            "row_hess K={k} r={r} c={c}"
                        );
                        assert_eq!(got.grad.to_bits(), expected.grad.to_bits());
                        assert_eq!(got.hess.to_bits(), expected.hess.to_bits());
                    }
                    #[cfg(miri)]
                    {
                        assert!(
                            row_g[c].to_bits().abs_diff(ref_g.to_bits()) <= 64
                                || (row_g[c] - ref_g).abs() <= 1e-12 * ref_g.abs().max(1.0),
                            "Miri row_grad K={k} r={r} c={c}: {} vs {}",
                            row_g[c],
                            ref_g
                        );
                        assert!(
                            row_h[c].to_bits().abs_diff(ref_h.to_bits()) <= 64
                                || (row_h[c] - ref_h).abs() <= 1e-12 * ref_h.abs().max(1.0),
                            "Miri row_hess K={k} r={r} c={c}: {} vs {}",
                            row_h[c],
                            ref_h
                        );
                        assert!(
                            (got.grad - expected.grad).abs() <= 1e-6 * expected.grad.abs().max(1.0)
                        );
                        assert!(
                            (got.hess - expected.hess).abs() <= 1e-6 * expected.hess.abs().max(1.0)
                        );
                    }
                }
            }

            // Deterministic earliest-index error across multiple dynamic multiclass chunks.
            let mut bad_scores = scores.clone();
            bad_scores[(n - 2) * k] = f64::NAN;
            bad_scores[3 * k + 1] = f64::INFINITY;
            let err4 = compute_multiclass_softmax_gradients(
                &bad_scores,
                &targets,
                Some(&weights),
                k as u32,
                &mut gh4,
                &pool4,
            )
            .unwrap_err();
            assert!(
                matches!(
                    err4,
                    ArborError::InvalidFloat {
                        context: "scores",
                        index,
                        ..
                    } if index == 3 * k + 1
                ),
                "expected earliest bad score index {}, got {err4:?}",
                3 * k + 1
            );
        }

        // Verify 1-epoch (`num_blocks <= MAX_PARALLEL_SLOTS`) AND multi-wave (`num_blocks > MAX_PARALLEL_SLOTS`)
        // `wave_reduce_3` 0-ULP `1T == 4T` bit identity and earliest-index error determinism.
        let wave_cases: &[(usize, usize)] = if cfg!(miri) {
            &[(128, 8), (520, 8)] // 16 blocks (1 epoch) and 65 blocks (2 waves)
        } else {
            &[(30_000, 2048), (150_000, 2048)] // 15 blocks (1 epoch) and 74 blocks (2 waves)
        };
        for &(wn, bsz) in wave_cases {
            let block_fn =
                |start: usize, end: usize| -> core::result::Result<(f64, f64, f64), usize> {
                    let mut a = 0.0_f64;
                    let mut b = 0.0_f64;
                    let mut c = 0.0_f64;
                    for i in start..end {
                        let x = (i as f64 + 1.0) * 1e-3;
                        a += x * x;
                        b += (x + 0.1).recip();
                        c += if i % 2 == 0 { x } else { -0.5 * x };
                    }
                    Ok((a, b, c))
                };
            let build_err = |idx: usize| ArborError::InvalidFloat {
                context: "wave_reduce_3_test",
                index: idx,
                value: f64::NAN,
            };
            let r1 = wave_reduce_3(wn, bsz, &pool1, block_fn, build_err).unwrap();
            let r4 = wave_reduce_3(wn, bsz, &pool4, block_fn, build_err).unwrap();
            assert_eq!(r1.0.to_bits(), r4.0.to_bits(), "wave_reduce_3 n={wn} v0");
            assert_eq!(r1.1.to_bits(), r4.1.to_bits(), "wave_reduce_3 n={wn} v1");
            assert_eq!(r1.2.to_bits(), r4.2.to_bits(), "wave_reduce_3 n={wn} v2");

            // Earliest-index error when errors exist in multiple blocks.
            let bad_a = bsz + 3;
            let bad_b = wn - 1;
            let err_fn =
                |start: usize, end: usize| -> core::result::Result<(f64, f64, f64), usize> {
                    for i in start..end {
                        if i == bad_a || i == bad_b {
                            return Err(i);
                        }
                    }
                    Ok((1.0, 2.0, 3.0))
                };
            let e4 = wave_reduce_3(wn, bsz, &pool4, err_fn, build_err).unwrap_err();
            assert!(
                matches!(e4, ArborError::InvalidFloat { index, .. } if index == bad_a),
                "expected earliest error {bad_a}, got {e4:?}"
            );
        }
    }
}
