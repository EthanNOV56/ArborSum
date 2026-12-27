//! Evaluation metrics and validation early-stopping tracking for GBDT models.
//!
//! All metric computations are 100% safe Rust (`#![forbid(unsafe_code)]`), accumulate in `f64`
//! with fixed-block deterministic reductions (`1T == NT` `0`-ULP bit-exactness), perform zero
//! heap allocations inside [`Metric::evaluate_with_scratch`] when caller scratch is supplied,
//! and reject invalid lengths, non-finite floats, out-of-domain targets, malformed ranking
//! groups, and non-positive sample-weight sums with structured [`ArborError`] diagnostics.

#![forbid(unsafe_code)]

use core::sync::atomic::{AtomicU64, AtomicUsize, Ordering};
use std::sync::Mutex;

use arborsum_core::config::ObjectiveSpec;
use arborsum_core::dataset::check_slice_shape;
use arborsum_core::error::{ArborError, Result};
use arborsum_core::kernels::math::{
    MATH_TILE_LEN, MathBackend, exp_clamped_scaled_f64_into, exp_f64, exp_f64_into_with_backend,
    exp_shifted_f64_into, ln_1p_f64, ln_1p_f64_into_with_backend, ln_f64, ln_f64_into_with_backend,
};
use arborsum_core::kernels::objective::{
    GAMMA_SCORE_CLAMP, HALF_LN_2PI, NORMAL_NLL_LOG_SIGMA_MAX, NORMAL_NLL_LOG_SIGMA_MIN,
    gamma_deviance_from_ln_exp, quantile_loss_sample, validate_multi_quantile_alphas,
    validate_multi_rmse_targets_slice, validate_strictly_positive_targets_slice,
};
use arborsum_core::kernels::{BINARY_INIT_PROB_EPS, binary_logloss_sample, mape_loss_sample};
use arborsum_core::parallel::{CacheLineAligned, ThreadPool};
use arborsum_core::types::FloatSlice;

/// Fixed row-block granularity for deterministic metric reductions (`1T == NT` `0`-ULP).
const METRIC_BLOCK_SIZE: usize = 2048;

/// Minimum row count before fanning fixed blocks across [`ThreadPool`] workers.
const METRIC_PARALLEL_MIN_ROWS: usize = 4096;

/// Maximum stack-allocated worker slots per parallel wave (`0` heap allocations).
const MAX_METRIC_SLOTS: usize = 64;

/// Clamping bound for raw log-link margins in [`PoissonDeviance`] (matching `exp_link_f64`).
const POISSON_DEVIANCE_SCORE_CLAMP: f64 = 500.0;

/// Clamping bound for raw log-link margins in [`TweedieDeviance`].
const TWEEDIE_DEVIANCE_SCORE_CLAMP: f64 = 50.0;

/// Maximum integer relevance label accepted by [`NdcgAtK`] (`2^30 - 1` fits exactly in `f64`).
const MAX_NDCG_RELEVANCE: u32 = 30;

// ============================================================================
// Preserved M3 Free Functions & TrainingMetric
// ============================================================================

/// Per-iteration training objective evaluation record emitted during boosting.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct TrainingMetric {
    /// Zero-based boosting iteration index (`0..n_estimators`).
    pub iteration: usize,
    /// Metric identifier (e.g. `"l2_mse"` or `"binary_logloss"`).
    pub metric_name: &'static str,
    /// Evaluated weighted training loss after applying tree `iteration`.
    pub loss: f64,
}

fn validate_metric_inputs_slice(
    context: &'static str,
    predictions: &[f64],
    targets: FloatSlice<'_>,
    weights: Option<FloatSlice<'_>>,
) -> Result<usize> {
    let n = targets.len();
    if n == 0 {
        return Err(ArborError::InvalidData {
            context,
            reason: "targets must be non-empty".to_string(),
        });
    }
    if predictions.len() != n {
        return Err(ArborError::ShapeMismatch {
            context,
            expected: n,
            actual: predictions.len(),
        });
    }
    if let Some(ws) = weights
        && ws.len() != n
    {
        return Err(ArborError::ShapeMismatch {
            context: "weights",
            expected: n,
            actual: ws.len(),
        });
    }
    Ok(n)
}

#[inline]
fn check_weight_f64(idx: usize, weight: f64) -> Result<f64> {
    if !weight.is_finite() || weight < 0.0 {
        return Err(ArborError::InvalidFloat {
            context: "weights",
            index: idx,
            value: weight,
        });
    }
    Ok(canonicalize_zero(weight))
}

#[inline]
fn check_positive_weight_sum(sum_w: f64) -> Result<()> {
    if !sum_w.is_finite() || sum_w <= 0.0 {
        return Err(ArborError::InvalidData {
            context: "weights",
            reason: format!("total sample weight must be finite and > 0.0, got {sum_w}"),
        });
    }
    Ok(())
}

fn mse_slice(
    predictions: &[f64],
    targets: FloatSlice<'_>,
    weights: Option<FloatSlice<'_>>,
) -> Result<f64> {
    const CTX: &str = "metrics::mse";
    let n = validate_metric_inputs_slice(CTX, predictions, targets, weights)?;

    let mut sum_sq = 0.0_f64;
    let mut sum_w = 0.0_f64;
    for (i, &p) in predictions.iter().enumerate().take(n) {
        if !p.is_finite() {
            return Err(ArborError::InvalidFloat {
                context: "predictions",
                index: i,
                value: p,
            });
        }
        let y = targets.at_f64(i);
        if !y.is_finite() {
            return Err(ArborError::InvalidFloat {
                context: "targets",
                index: i,
                value: y,
            });
        }
        let w = match weights {
            Some(ws) => check_weight_f64(i, ws.at_f64(i))?,
            None => 1.0,
        };
        if w > 0.0 {
            let diff = p - y;
            sum_sq += w * (diff * diff);
            sum_w += w;
        }
    }

    check_positive_weight_sum(sum_w)?;
    let val = sum_sq / sum_w;
    if !val.is_finite() {
        return Err(ArborError::InvalidData {
            context: CTX,
            reason: format!("computed MSE is non-finite: {val}"),
        });
    }
    Ok(val)
}

/// Computes weighted mean squared error `sum(w_i * (pred_i - target_i)^2) / sum(w_i)`.
pub fn mse(predictions: &[f64], targets: &[f32], weights: Option<&[f32]>) -> Result<f64> {
    mse_slice(
        predictions,
        FloatSlice::F32(targets),
        weights.map(FloatSlice::F32),
    )
}

/// Computes weighted mean squared error on native `f64` targets and optional `f64` weights.
pub fn mse_f64(predictions: &[f64], targets: &[f64], weights: Option<&[f64]>) -> Result<f64> {
    mse_slice(
        predictions,
        FloatSlice::F64(targets),
        weights.map(FloatSlice::F64),
    )
}

/// Computes weighted root mean squared error `sqrt(mse(predictions, targets, weights))`.
pub fn rmse(predictions: &[f64], targets: &[f32], weights: Option<&[f32]>) -> Result<f64> {
    Ok(mse(predictions, targets, weights)?.sqrt())
}

/// Computes weighted root mean squared error on native `f64` targets and optional `f64` weights.
pub fn rmse_f64(predictions: &[f64], targets: &[f64], weights: Option<&[f64]>) -> Result<f64> {
    Ok(mse_f64(predictions, targets, weights)?.sqrt())
}

fn mape_slice(
    predictions: &[f64],
    targets: FloatSlice<'_>,
    weights: Option<FloatSlice<'_>>,
) -> Result<f64> {
    const CTX: &str = "metrics::mape";
    let n = validate_metric_inputs_slice(CTX, predictions, targets, weights)?;

    let mut sum_loss = 0.0_f64;
    let mut sum_w = 0.0_f64;
    for (i, &p) in predictions.iter().enumerate().take(n) {
        if !p.is_finite() {
            return Err(ArborError::InvalidFloat {
                context: "predictions",
                index: i,
                value: p,
            });
        }
        let y = targets.at_f64(i);
        if !y.is_finite() {
            return Err(ArborError::InvalidFloat {
                context: "targets",
                index: i,
                value: y,
            });
        }
        let w = match weights {
            Some(ws) => check_weight_f64(i, ws.at_f64(i))?,
            None => 1.0,
        };
        if w > 0.0 {
            sum_loss += w * mape_loss_sample(y, p);
            sum_w += w;
        }
    }

    check_positive_weight_sum(sum_w)?;
    let val = sum_loss / sum_w;
    if !val.is_finite() {
        return Err(ArborError::InvalidData {
            context: CTX,
            reason: format!("computed MAPE is non-finite: {val}"),
        });
    }
    Ok(val)
}

/// Computes weighted mean absolute percentage error with `max(1.0, |target_i|)` denominator guard.
pub fn mape(predictions: &[f64], targets: &[f32], weights: Option<&[f32]>) -> Result<f64> {
    mape_slice(
        predictions,
        FloatSlice::F32(targets),
        weights.map(FloatSlice::F32),
    )
}

/// Computes weighted mean absolute percentage error on native `f64` targets and optional `f64`
/// weights with `max(1.0, |target_i|)` denominator guard.
pub fn mape_f64(predictions: &[f64], targets: &[f64], weights: Option<&[f64]>) -> Result<f64> {
    mape_slice(
        predictions,
        FloatSlice::F64(targets),
        weights.map(FloatSlice::F64),
    )
}

fn r2_score_slice(
    predictions: &[f64],
    targets: FloatSlice<'_>,
    weights: Option<FloatSlice<'_>>,
) -> Result<f64> {
    const CTX: &str = "metrics::r2_score";
    let n = validate_metric_inputs_slice(CTX, predictions, targets, weights)?;

    let mut sum_wy = 0.0_f64;
    let mut sum_w = 0.0_f64;
    let mut min_y = f64::INFINITY;
    let mut max_y = f64::NEG_INFINITY;
    let mut max_w = 0.0_f64;
    for (i, &p) in predictions.iter().enumerate().take(n) {
        if !p.is_finite() {
            return Err(ArborError::InvalidFloat {
                context: "predictions",
                index: i,
                value: p,
            });
        }
        let y = targets.at_f64(i);
        if !y.is_finite() {
            return Err(ArborError::InvalidFloat {
                context: "targets",
                index: i,
                value: y,
            });
        }
        let w = match weights {
            Some(ws) => check_weight_f64(i, ws.at_f64(i))?,
            None => 1.0,
        };
        if w > 0.0 {
            sum_wy += w * y;
            sum_w += w;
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

    check_positive_weight_sum(sum_w)?;
    let subnormal_weights = weights.is_some() && max_w > 0.0 && max_w < f64::MIN_POSITIVE;
    let y_mean = if min_y == max_y {
        canonicalize_zero(min_y)
    } else if (min_y > 0.0 || max_y < 0.0) && (max_y - min_y) < 0.25 * min_y.abs().max(max_y.abs())
    {
        let anchor = (0.5 * min_y + 0.5 * max_y).clamp(min_y, max_y);
        let w_scale =
            if subnormal_weights || (max_w > 0.0 && !(max_w * (max_y - min_y)).is_finite()) {
                max_w
            } else {
                1.0
            };
        let mut sum_wd = 0.0_f64;
        let mut sum_ws = 0.0_f64;
        for i in 0..n {
            let w = weights.map_or(1.0, |ws| canonicalize_zero(ws.at_f64(i)));
            if w > 0.0 {
                let ws_i = w / w_scale;
                sum_wd += ws_i * (targets.at_f64(i) - anchor);
                sum_ws += ws_i;
            }
        }
        canonicalize_zero((anchor + sum_wd / sum_ws).clamp(min_y, max_y))
    } else if !subnormal_weights && sum_wy.is_finite() {
        canonicalize_zero((sum_wy / sum_w).clamp(min_y, max_y))
    } else {
        let mut sum_wd = 0.0_f64;
        let mut sum_ws = 0.0_f64;
        for i in 0..n {
            let w = weights.map_or(1.0, |ws| canonicalize_zero(ws.at_f64(i)));
            if w > 0.0 {
                let ws_i = w / max_w;
                sum_wd += ws_i * targets.at_f64(i);
                sum_ws += ws_i;
            }
        }
        canonicalize_zero((sum_wd / sum_ws).clamp(min_y, max_y))
    };

    let ss_w_scale = if subnormal_weights { max_w } else { 1.0 };
    let mut ss_res = 0.0_f64;
    let mut ss_tot = 0.0_f64;
    for (i, &pred) in predictions.iter().enumerate().take(n) {
        let w = weights.map_or(1.0, |ws| canonicalize_zero(ws.at_f64(i)));
        if w > 0.0 {
            let ws_i = w / ss_w_scale;
            let y = targets.at_f64(i);
            let r = y - pred;
            let t = y - y_mean;
            ss_res += ws_i * (r * r);
            ss_tot += ws_i * (t * t);
        }
    }

    if !ss_res.is_finite() || !ss_tot.is_finite() {
        return Err(ArborError::InvalidData {
            context: CTX,
            reason: "non-finite residual or total sum of squares".to_string(),
        });
    }
    if ss_tot == 0.0 {
        return Ok(if ss_res == 0.0 { 1.0 } else { 0.0 });
    }
    Ok(1.0 - (ss_res / ss_tot))
}

/// Computes weighted coefficient of determination `R^2 = 1 - SS_res / SS_tot`.
///
/// When `SS_tot == 0.0` (constant target across positive-weight rows), returns `1.0` if
/// `SS_res == 0.0` (exact fit) and `0.0` otherwise, never returning `NaN` or `-inf`.
pub fn r2_score(predictions: &[f64], targets: &[f32], weights: Option<&[f32]>) -> Result<f64> {
    r2_score_slice(
        predictions,
        FloatSlice::F32(targets),
        weights.map(FloatSlice::F32),
    )
}

/// Computes weighted coefficient of determination `R^2` on native `f64` targets and optional `f64`
/// weights (shift-invariant on offset-dominated targets such as `1e13 + signal`).
pub fn r2_score_f64(predictions: &[f64], targets: &[f64], weights: Option<&[f64]>) -> Result<f64> {
    r2_score_slice(
        predictions,
        FloatSlice::F64(targets),
        weights.map(FloatSlice::F64),
    )
}

fn binary_logloss_from_raw_slice(
    raw_scores: &[f64],
    targets: FloatSlice<'_>,
    weights: Option<FloatSlice<'_>>,
) -> Result<f64> {
    const CTX: &str = "metrics::binary_logloss_from_raw";
    let n = validate_metric_inputs_slice(CTX, raw_scores, targets, weights)?;

    let mut sum_loss = 0.0_f64;
    let mut sum_w = 0.0_f64;
    for (i, &f) in raw_scores.iter().enumerate().take(n) {
        if !f.is_finite() {
            return Err(ArborError::InvalidFloat {
                context: "raw_scores",
                index: i,
                value: f,
            });
        }
        let y = targets.at_f64(i);
        if !y.is_finite() || !(0.0..=1.0).contains(&y) {
            return Err(ArborError::InvalidFloat {
                context: "targets",
                index: i,
                value: y,
            });
        }
        let w = match weights {
            Some(ws) => check_weight_f64(i, ws.at_f64(i))?,
            None => 1.0,
        };
        if w > 0.0 {
            sum_loss += w * binary_logloss_sample(y, f);
            sum_w += w;
        }
    }

    check_positive_weight_sum(sum_w)?;
    let val = sum_loss / sum_w;
    if !val.is_finite() {
        return Err(ArborError::InvalidData {
            context: CTX,
            reason: format!("computed binary log-loss is non-finite: {val}"),
        });
    }
    Ok(val)
}

/// Computes weighted binary cross-entropy loss directly from raw log-odds margins without
/// overflow or `1 - p` cancellation (even for `|raw_score| > 40`).
pub fn binary_logloss_from_raw(
    raw_scores: &[f64],
    targets: &[f32],
    weights: Option<&[f32]>,
) -> Result<f64> {
    binary_logloss_from_raw_slice(
        raw_scores,
        FloatSlice::F32(targets),
        weights.map(FloatSlice::F32),
    )
}

/// Computes weighted binary cross-entropy loss from raw log-odds margins on native `f64` targets
/// and optional `f64` weights.
pub fn binary_logloss_from_raw_f64(
    raw_scores: &[f64],
    targets: &[f64],
    weights: Option<&[f64]>,
) -> Result<f64> {
    binary_logloss_from_raw_slice(
        raw_scores,
        FloatSlice::F64(targets),
        weights.map(FloatSlice::F64),
    )
}

fn binary_logloss_slice(
    probabilities: &[f64],
    targets: FloatSlice<'_>,
    weights: Option<FloatSlice<'_>>,
) -> Result<f64> {
    const CTX: &str = "metrics::binary_logloss";
    let n = validate_metric_inputs_slice(CTX, probabilities, targets, weights)?;

    let mut sum_loss = 0.0_f64;
    let mut sum_w = 0.0_f64;
    for (i, &p) in probabilities.iter().enumerate().take(n) {
        if !p.is_finite() || !(0.0..=1.0).contains(&p) {
            return Err(ArborError::InvalidFloat {
                context: "probabilities",
                index: i,
                value: p,
            });
        }
        let y = targets.at_f64(i);
        if !y.is_finite() || !(0.0..=1.0).contains(&y) {
            return Err(ArborError::InvalidFloat {
                context: "targets",
                index: i,
                value: y,
            });
        }
        let w = match weights {
            Some(ws) => check_weight_f64(i, ws.at_f64(i))?,
            None => 1.0,
        };
        if w > 0.0 {
            let p_c = p.clamp(BINARY_INIT_PROB_EPS, 1.0 - BINARY_INIT_PROB_EPS);
            let sample_loss = -(y * ln_f64(p_c) + (1.0 - y) * ln_f64(1.0 - p_c));
            sum_loss += w * sample_loss;
            sum_w += w;
        }
    }

    check_positive_weight_sum(sum_w)?;
    let val = sum_loss / sum_w;
    if !val.is_finite() {
        return Err(ArborError::InvalidData {
            context: CTX,
            reason: format!("computed binary log-loss is non-finite: {val}"),
        });
    }
    Ok(val)
}

/// Computes weighted binary cross-entropy loss from predicted probabilities in `[0.0, 1.0]`.
///
/// Probabilities are clamped to `[1e-15, 1.0 - 1e-15]` before taking logarithms so boundary
/// predictions `0.0` / `1.0` stay finite. For full precision on extreme margins (`|f| > 35`),
/// prefer [`binary_logloss_from_raw`].
pub fn binary_logloss(
    probabilities: &[f64],
    targets: &[f32],
    weights: Option<&[f32]>,
) -> Result<f64> {
    binary_logloss_slice(
        probabilities,
        FloatSlice::F32(targets),
        weights.map(FloatSlice::F32),
    )
}

/// Computes weighted binary cross-entropy loss from predicted probabilities on native `f64`
/// targets and optional `f64` weights.
pub fn binary_logloss_f64(
    probabilities: &[f64],
    targets: &[f64],
    weights: Option<&[f64]>,
) -> Result<f64> {
    binary_logloss_slice(
        probabilities,
        FloatSlice::F64(targets),
        weights.map(FloatSlice::F64),
    )
}

fn accuracy_at_threshold_slice(
    probabilities: &[f64],
    targets: FloatSlice<'_>,
    threshold: f64,
    weights: Option<FloatSlice<'_>>,
) -> Result<f64> {
    const CTX: &str = "metrics::accuracy_at_threshold";
    if !threshold.is_finite() {
        return Err(ArborError::InvalidConfig {
            field: "threshold",
            reason: format!("threshold must be finite, got {threshold}"),
        });
    }
    let n = validate_metric_inputs_slice(CTX, probabilities, targets, weights)?;

    let mut correct_w = 0.0_f64;
    let mut sum_w = 0.0_f64;
    for (i, &p) in probabilities.iter().enumerate().take(n) {
        if !p.is_finite() {
            return Err(ArborError::InvalidFloat {
                context: "probabilities",
                index: i,
                value: p,
            });
        }
        let y = targets.at_f64(i);
        if !y.is_finite() || !(0.0..=1.0).contains(&y) {
            return Err(ArborError::InvalidFloat {
                context: "targets",
                index: i,
                value: y,
            });
        }
        let w = match weights {
            Some(ws) => check_weight_f64(i, ws.at_f64(i))?,
            None => 1.0,
        };
        let pred_pos = p >= threshold;
        let true_pos = y >= 0.5;
        if pred_pos == true_pos {
            correct_w += w;
        }
        sum_w += w;
    }

    check_positive_weight_sum(sum_w)?;
    Ok(correct_w / sum_w)
}

/// Computes weighted binary classification accuracy using decision threshold `0.5`.
pub fn accuracy(probabilities: &[f64], targets: &[f32], weights: Option<&[f32]>) -> Result<f64> {
    accuracy_at_threshold(probabilities, targets, 0.5, weights)
}

/// Computes weighted binary classification accuracy at threshold `0.5` on native `f64` targets and
/// optional `f64` weights.
pub fn accuracy_f64(
    probabilities: &[f64],
    targets: &[f64],
    weights: Option<&[f64]>,
) -> Result<f64> {
    accuracy_at_threshold_f64(probabilities, targets, 0.5, weights)
}

/// Computes weighted binary classification accuracy at an explicit decision `threshold`.
pub fn accuracy_at_threshold(
    probabilities: &[f64],
    targets: &[f32],
    threshold: f64,
    weights: Option<&[f32]>,
) -> Result<f64> {
    accuracy_at_threshold_slice(
        probabilities,
        FloatSlice::F32(targets),
        threshold,
        weights.map(FloatSlice::F32),
    )
}

/// Computes weighted binary classification accuracy at an explicit decision `threshold` on native
/// `f64` targets and optional `f64` weights.
pub fn accuracy_at_threshold_f64(
    probabilities: &[f64],
    targets: &[f64],
    threshold: f64,
    weights: Option<&[f64]>,
) -> Result<f64> {
    accuracy_at_threshold_slice(
        probabilities,
        FloatSlice::F64(targets),
        threshold,
        weights.map(FloatSlice::F64),
    )
}

// ============================================================================
// M5 Extensible Metric Trait & EvalTargets
// ============================================================================

/// Borrowed target, optional sample-weight, optional ranking-group, and optional row-index
/// view passed to [`Metric`].
#[derive(Clone, Copy, Debug)]
pub struct EvalTargets<'a> {
    /// Per-sample ground-truth targets (`f32` or `f64`) of length `n_rows * metric.target_cols()`.
    pub targets: FloatSlice<'a>,
    /// Optional non-negative finite per-sample weights (`f32` or `f64`) of length `n_rows`.
    pub weights: Option<FloatSlice<'a>>,
    /// Optional ranking query group sizes (each `>= 1`, summing to `n_rows`).
    pub groups: Option<&'a [u32]>,
    /// Optional original row indices (`len == n_rows`) when evaluating a row subset, enabling
    /// zero-copy auxiliary column lookups by custom metrics.
    pub row_indices: Option<&'a [u32]>,
}

impl<'a> EvalTargets<'a> {
    /// Creates an unweighted, ungrouped `f32` evaluation target view.
    #[inline]
    pub const fn new(targets: &'a [f32]) -> Self {
        Self {
            targets: FloatSlice::F32(targets),
            weights: None,
            groups: None,
            row_indices: None,
        }
    }

    /// Creates an unweighted, ungrouped `f64` evaluation target view.
    #[inline]
    pub const fn new_f64(targets: &'a [f64]) -> Self {
        Self {
            targets: FloatSlice::F64(targets),
            weights: None,
            groups: None,
            row_indices: None,
        }
    }

    /// Creates an unweighted, ungrouped evaluation target view from a [`FloatSlice`].
    #[inline]
    pub const fn from_slice(targets: FloatSlice<'a>) -> Self {
        Self {
            targets,
            weights: None,
            groups: None,
            row_indices: None,
        }
    }

    /// Attaches optional `f32` per-sample weights of length `n_rows`.
    #[inline]
    pub const fn with_weights(mut self, weights: &'a [f32]) -> Self {
        self.weights = Some(FloatSlice::F32(weights));
        self
    }

    /// Attaches optional `f64` per-sample weights of length `n_rows`.
    #[inline]
    pub const fn with_weights_f64(mut self, weights: &'a [f64]) -> Self {
        self.weights = Some(FloatSlice::F64(weights));
        self
    }

    /// Attaches optional per-sample weights from a [`FloatSlice`] of length `n_rows`.
    #[inline]
    pub const fn with_weight_slice(mut self, weights: FloatSlice<'a>) -> Self {
        self.weights = Some(weights);
        self
    }

    /// Attaches optional ranking query groups summing to `n_rows`.
    #[inline]
    pub const fn with_groups(mut self, groups: &'a [u32]) -> Self {
        self.groups = Some(groups);
        self
    }

    /// Attaches optional original row indices for subset evaluation.
    #[inline]
    pub const fn with_row_indices(mut self, row_indices: &'a [u32]) -> Self {
        self.row_indices = Some(row_indices);
        self
    }

    /// Returns the number of target elements (`n_rows * target_cols`).
    #[inline]
    pub const fn len(&self) -> usize {
        self.targets.len()
    }

    /// Returns `true` when there are zero target elements.
    #[inline]
    pub const fn is_empty(&self) -> bool {
        self.targets.is_empty()
    }
}

/// Reusable pre-allocated scratch buffers threaded through [`Metric::evaluate_with_eval_scratch`]
/// so sorting or stateful custom metrics allocate zero heap bytes per evaluation round.
#[derive(Clone, Debug, Default)]
pub struct EvalScratch {
    /// Reusable `u32` sort-order / permutation buffer (used by [`BinaryAuc`], [`NdcgAtK`], and
    /// sorting custom metrics).
    pub order_buf: Vec<u32>,
    /// Reusable `f64` working buffer for custom metrics.
    pub f64_buf: Vec<f64>,
    /// Reusable `(f64, f64)` paired working buffer for custom metrics.
    pub pair_buf: Vec<(f64, f64)>,
}

impl EvalScratch {
    /// Creates an empty [`EvalScratch`].
    #[inline]
    pub const fn new() -> Self {
        Self {
            order_buf: Vec::new(),
            f64_buf: Vec::new(),
            pair_buf: Vec::new(),
        }
    }

    /// Pre-allocates `order_buf` (length `n_rows`) plus `f64_buf` and `pair_buf` capacities for
    /// `n_rows` validation rows.
    pub fn with_rows(n_rows: usize) -> Self {
        Self {
            order_buf: vec![0_u32; n_rows],
            f64_buf: Vec::with_capacity(n_rows),
            pair_buf: Vec::with_capacity(n_rows),
        }
    }

    /// Ensures `order_buf` has at least `len` elements and returns `&mut order_buf[..len]`.
    #[inline]
    pub fn ensure_order_len(&mut self, len: usize) -> &mut [u32] {
        if self.order_buf.len() < len {
            self.order_buf.resize(len, 0);
        }
        &mut self.order_buf[..len]
    }

    /// Ensures `f64_buf` has at least `len` elements and returns `&mut f64_buf[..len]`.
    #[inline]
    pub fn ensure_f64_len(&mut self, len: usize) -> &mut [f64] {
        if self.f64_buf.len() < len {
            self.f64_buf.resize(len, 0.0);
        }
        &mut self.f64_buf[..len]
    }

    /// Ensures `pair_buf` has at least `len` elements and returns `&mut pair_buf[..len]`.
    #[inline]
    pub fn ensure_pair_len(&mut self, len: usize) -> &mut [(f64, f64)] {
        if self.pair_buf.len() < len {
            self.pair_buf.resize(len, (0.0, 0.0));
        }
        &mut self.pair_buf[..len]
    }

    /// Clears lengths without releasing backing capacity.
    #[inline]
    pub fn clear(&mut self) {
        self.order_buf.clear();
        self.f64_buf.clear();
        self.pair_buf.clear();
    }
}

/// Extensible evaluation metric operating directly on raw additive ensemble margins (`raw_scores`).
///
/// Operating on raw margins (`raw_scores` of length `n_rows * self.num_outputs()`) allows
/// incremental validation tracking during boosting with zero raw-matrix re-scoring and zero
/// temporary probability buffer allocations.
pub trait Metric: Send + Sync + core::fmt::Debug {
    /// Short stable identifier recorded in [`TrainingMetric::metric_name`] (e.g. `"rmse"`, `"auc"`).
    fn name(&self) -> &'static str;

    /// Returns `true` when larger values indicate a better model ([`BinaryAuc`], [`NdcgAtK`]),
    /// and `false` when smaller values indicate a better model (losses, deviances, errors).
    fn higher_is_better(&self) -> bool {
        false
    }

    /// Expected number of raw margin outputs per row (`1` for scalar tasks, `K >= 2` for
    /// multi-output tasks).
    fn num_outputs(&self) -> usize {
        1
    }

    /// Expected number of target columns per row in [`EvalTargets::targets`] (default `1`;
    /// [`MultiRmse`] returns `num_targets`).
    fn target_cols(&self) -> usize {
        1
    }

    /// Optional one-time hook pre-sizing [`EvalScratch`] for `n_rows` validation rows.
    fn prepare_eval_scratch(&self, n_rows: usize, scratch: &mut EvalScratch) {
        let _ = scratch.ensure_order_len(n_rows);
    }

    /// Validates that `eval` targets, optional sample weights, and optional ranking groups satisfy
    /// this metric's domain invariants for `n_rows` rows.
    fn validate_targets(&self, eval: &EvalTargets<'_>, n_rows: usize) -> Result<()>;

    /// Evaluates the metric deterministically (`1T == NT` `0`-ULP when `pool` is used) over
    /// raw margins `raw_scores` (`len == n_rows * self.num_outputs()`).
    fn evaluate(
        &self,
        raw_scores: &[f64],
        eval: &EvalTargets<'_>,
        pool: &ThreadPool,
    ) -> Result<f64>;

    /// Zero-allocation evaluation entry point using a caller-supplied `order_scratch` buffer
    /// (of length `>= n_rows` for sorting-based metrics [`BinaryAuc`] and [`NdcgAtK`]).
    ///
    /// Default implementation delegates to [`Metric::evaluate`] (which already performs zero heap
    /// allocations for all non-sorting metrics).
    fn evaluate_with_scratch(
        &self,
        raw_scores: &[f64],
        eval: &EvalTargets<'_>,
        _order_scratch: &mut [u32],
        pool: &ThreadPool,
    ) -> Result<f64> {
        self.evaluate(raw_scores, eval, pool)
    }

    /// Zero-allocation evaluation entry point receiving reusable [`EvalScratch`] buffers.
    ///
    /// Default implementation delegates to [`Metric::evaluate_with_scratch`] using
    /// `scratch.order_buf`.
    fn evaluate_with_eval_scratch(
        &self,
        raw_scores: &[f64],
        eval: &EvalTargets<'_>,
        scratch: &mut EvalScratch,
        pool: &ThreadPool,
    ) -> Result<f64> {
        let tcols = self.target_cols().max(1);
        let n_rows = eval.targets.len() / tcols;
        let order = scratch.ensure_order_len(n_rows);
        self.evaluate_with_scratch(raw_scores, eval, order, pool)
    }
}

// ============================================================================
// Internal Zero-Alloc Deterministic Reductions & Domain Validators
// ============================================================================

#[inline]
fn canonicalize_zero(x: f64) -> f64 {
    if x == 0.0 { 0.0 } else { x }
}

/// Fixed-block wave reduction over `0..n` yielding bit-identical `1T == NT` `(sum_0, sum_1)`
/// pairs with zero heap allocations and deterministic earliest-index error reporting.
fn metric_wave_reduce_2<F, E>(
    n: usize,
    block_size: usize,
    min_parallel_items: usize,
    pool: &ThreadPool,
    block_fn: F,
    build_err: E,
) -> Result<(f64, f64)>
where
    F: Fn(usize, usize) -> core::result::Result<(f64, f64), usize> + Sync,
    E: Fn(usize) -> ArborError,
{
    let num_blocks = n.div_ceil(block_size);
    let wave_width = pool.num_threads().min(MAX_METRIC_SLOTS);

    if n < min_parallel_items || wave_width <= 1 || num_blocks <= 1 {
        let mut acc0 = 0.0_f64;
        let mut acc1 = 0.0_f64;
        for b in 0..num_blocks {
            let start = b * block_size;
            let end = (start + block_size).min(n);
            match block_fn(start, end) {
                Ok((v0, v1)) => {
                    acc0 += v0;
                    acc1 += v1;
                }
                Err(bad_idx) => return Err(build_err(bad_idx)),
            }
        }
        return Ok((acc0, acc1));
    }

    let slots: [CacheLineAligned<[AtomicU64; 2]>; MAX_METRIC_SLOTS] =
        [const { CacheLineAligned::new([AtomicU64::new(0), AtomicU64::new(0)]) }; MAX_METRIC_SLOTS];

    let mut acc0 = 0.0_f64;
    let mut acc1 = 0.0_f64;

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
                    Ok((v0, v1)) => {
                        slots[tid][0].store(v0.to_bits(), Ordering::Relaxed);
                        slots[tid][1].store(v1.to_bits(), Ordering::Relaxed);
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
            acc0 += f64::from_bits(slot[0].load(Ordering::Relaxed));
            acc1 += f64::from_bits(slot[1].load(Ordering::Relaxed));
        }

        wave_start += wave_len;
    }

    Ok((acc0, acc1))
}

#[inline]
fn reject_metric_groups(eval: &EvalTargets<'_>, metric_name: &'static str) -> Result<()> {
    if eval.groups.is_some() {
        return Err(ArborError::InvalidConfig {
            field: "groups",
            reason: format!("ranking groups are not supported by metric '{metric_name}'"),
        });
    }
    Ok(())
}

fn validate_target_slice_header(
    context: &'static str,
    eval: &EvalTargets<'_>,
    n_rows: usize,
) -> Result<()> {
    if n_rows == 0 {
        return Err(ArborError::InvalidData {
            context,
            reason: "targets must be non-empty".to_string(),
        });
    }
    if eval.targets.len() != n_rows {
        return Err(ArborError::ShapeMismatch {
            context: "targets",
            expected: n_rows,
            actual: eval.targets.len(),
        });
    }
    if let Some(ws) = eval.weights
        && ws.len() != n_rows
    {
        return Err(ArborError::ShapeMismatch {
            context: "weights",
            expected: n_rows,
            actual: ws.len(),
        });
    }
    Ok(())
}

fn validate_eval_header(
    context: &'static str,
    raw_scores: &[f64],
    eval: &EvalTargets<'_>,
    num_outputs: usize,
) -> Result<usize> {
    let n = eval.targets.len();
    if n == 0 {
        return Err(ArborError::InvalidData {
            context,
            reason: "targets must be non-empty".to_string(),
        });
    }
    check_slice_shape(context, raw_scores.len(), n, num_outputs)?;
    if let Some(ws) = eval.weights
        && ws.len() != n
    {
        return Err(ArborError::ShapeMismatch {
            context: "weights",
            expected: n,
            actual: ws.len(),
        });
    }
    Ok(n)
}

fn validate_optional_weights_positive_sum(weights: Option<FloatSlice<'_>>) -> Result<()> {
    if let Some(ws) = weights {
        let mut sum_w = 0.0_f64;
        for (idx, w) in ws.iter_f64().enumerate() {
            sum_w += check_weight_f64(idx, w)?;
        }
        check_positive_weight_sum(sum_w)?;
    }
    Ok(())
}

fn validate_finite_regression_targets(
    context: &'static str,
    metric_name: &'static str,
    eval: &EvalTargets<'_>,
    n_rows: usize,
) -> Result<()> {
    reject_metric_groups(eval, metric_name)?;
    validate_target_slice_header(context, eval, n_rows)?;
    for (idx, y) in eval.targets.iter_f64().enumerate() {
        if !y.is_finite() {
            return Err(ArborError::InvalidFloat {
                context: "targets",
                index: idx,
                value: y,
            });
        }
    }
    validate_optional_weights_positive_sum(eval.weights)
}

fn validate_non_negative_targets(
    context: &'static str,
    metric_name: &'static str,
    eval: &EvalTargets<'_>,
    n_rows: usize,
) -> Result<()> {
    reject_metric_groups(eval, metric_name)?;
    validate_target_slice_header(context, eval, n_rows)?;
    for (idx, y) in eval.targets.iter_f64().enumerate() {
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
                reason: format!("targets must be >= 0.0, got {y} at index {idx}"),
            });
        }
    }
    validate_optional_weights_positive_sum(eval.weights)
}

#[inline]
fn parse_class_label(y: f64, num_classes: usize) -> Option<usize> {
    if !y.is_finite() || y < 0.0 || y.fract() != 0.0 {
        return None;
    }
    let k = y as usize;
    if (k as f64) == y && k < num_classes {
        Some(k)
    } else {
        None
    }
}

#[inline]
fn parse_relevance_label(y: f64) -> Option<u32> {
    if !y.is_finite() || !(0.0..=(MAX_NDCG_RELEVANCE as f64)).contains(&y) || y.fract() != 0.0 {
        return None;
    }
    Some(y as u32)
}

#[derive(Clone, Copy)]
enum ScalarTargetDomain {
    AnyFinite,
    NonNegative,
    StrictlyPositive,
    UnitInterval,
}

impl ScalarTargetDomain {
    #[inline]
    fn accepts(self, y: f64) -> bool {
        if !y.is_finite() {
            return false;
        }
        match self {
            Self::AnyFinite => true,
            Self::NonNegative => y >= 0.0,
            Self::StrictlyPositive => y > 0.0,
            Self::UnitInterval => (0.0..=1.0).contains(&y),
        }
    }
}

fn diagnose_scalar_eval_error(
    context: &'static str,
    raw_scores: &[f64],
    eval: &EvalTargets<'_>,
    idx: usize,
    domain: ScalarTargetDomain,
) -> ArborError {
    let y = eval.targets.at_f64(idx);
    if !y.is_finite() {
        return ArborError::InvalidFloat {
            context: "targets",
            index: idx,
            value: y,
        };
    }
    match domain {
        ScalarTargetDomain::AnyFinite => {}
        ScalarTargetDomain::UnitInterval => {
            if !(0.0..=1.0).contains(&y) {
                return ArborError::InvalidFloat {
                    context: "targets",
                    index: idx,
                    value: y,
                };
            }
        }
        ScalarTargetDomain::NonNegative => {
            if y < 0.0 {
                return ArborError::InvalidData {
                    context,
                    reason: format!("targets must be >= 0.0, got {y} at index {idx}"),
                };
            }
        }
        ScalarTargetDomain::StrictlyPositive => {
            if y <= 0.0 {
                return ArborError::InvalidData {
                    context,
                    reason: format!("targets must be > 0.0, got {y} at index {idx}"),
                };
            }
        }
    }
    let f = raw_scores[idx];
    if !f.is_finite() {
        return ArborError::InvalidFloat {
            context: "raw_scores",
            index: idx,
            value: f,
        };
    }
    if let Some(ws) = eval.weights {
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

#[inline]
fn eval_weighted_scalar_loss<F>(
    context: &'static str,
    metric_name: &'static str,
    raw_scores: &[f64],
    eval: &EvalTargets<'_>,
    pool: &ThreadPool,
    domain: ScalarTargetDomain,
    sample_loss: F,
) -> Result<f64>
where
    F: Fn(f64, f64) -> f64 + Sync,
{
    reject_metric_groups(eval, metric_name)?;
    let n = validate_eval_header(context, raw_scores, eval, 1)?;

    let (sum_loss, sum_w) = metric_wave_reduce_2(
        n,
        METRIC_BLOCK_SIZE,
        METRIC_PARALLEL_MIN_ROWS,
        pool,
        |start, end| {
            let mut b_loss = 0.0_f64;
            let mut b_w = 0.0_f64;
            match eval.weights {
                Some(ws) => {
                    for (i, &f) in raw_scores.iter().enumerate().take(end).skip(start) {
                        let y = eval.targets.at_f64(i);
                        let w = ws.at_f64(i);
                        if !domain.accepts(y) || !f.is_finite() || !w.is_finite() || w < 0.0 {
                            return Err(i);
                        }
                        if w > 0.0 {
                            b_loss += w * sample_loss(y, f);
                            b_w += w;
                        }
                    }
                }
                None => {
                    for (i, &f) in raw_scores.iter().enumerate().take(end).skip(start) {
                        let y = eval.targets.at_f64(i);
                        if !domain.accepts(y) || !f.is_finite() {
                            return Err(i);
                        }
                        b_loss += sample_loss(y, f);
                    }
                    b_w = (end - start) as f64;
                }
            }
            Ok((b_loss, b_w))
        },
        |bad_idx| diagnose_scalar_eval_error(context, raw_scores, eval, bad_idx, domain),
    )?;

    check_positive_weight_sum(sum_w)?;
    let val = sum_loss / sum_w;
    if !val.is_finite() {
        return Err(ArborError::InvalidData {
            context,
            reason: format!("computed metric value is non-finite: {val}"),
        });
    }
    Ok(val)
}

// ============================================================================
// Built-in Metrics (10 Structs per m5_spec.md §3.6.1)
// ============================================================================

/// Weighted root mean squared error (`"rmse"`, lower is better).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct Rmse;

impl Metric for Rmse {
    #[inline]
    fn name(&self) -> &'static str {
        "rmse"
    }

    fn validate_targets(&self, eval: &EvalTargets<'_>, n_rows: usize) -> Result<()> {
        validate_finite_regression_targets("Rmse::targets", self.name(), eval, n_rows)
    }

    fn evaluate(
        &self,
        raw_scores: &[f64],
        eval: &EvalTargets<'_>,
        pool: &ThreadPool,
    ) -> Result<f64> {
        let mean_sq = eval_weighted_scalar_loss(
            "Rmse::evaluate",
            self.name(),
            raw_scores,
            eval,
            pool,
            ScalarTargetDomain::AnyFinite,
            |y, f| {
                let d = f - y;
                d * d
            },
        )?;
        Ok(mean_sq.sqrt())
    }
}

/// Weighted mean absolute error (`"l1"`, lower is better).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct Mae;

impl Metric for Mae {
    #[inline]
    fn name(&self) -> &'static str {
        "l1"
    }

    fn validate_targets(&self, eval: &EvalTargets<'_>, n_rows: usize) -> Result<()> {
        validate_finite_regression_targets("Mae::targets", self.name(), eval, n_rows)
    }

    fn evaluate(
        &self,
        raw_scores: &[f64],
        eval: &EvalTargets<'_>,
        pool: &ThreadPool,
    ) -> Result<f64> {
        eval_weighted_scalar_loss(
            "Mae::evaluate",
            self.name(),
            raw_scores,
            eval,
            pool,
            ScalarTargetDomain::AnyFinite,
            |y, f| (f - y).abs(),
        )
    }
}

/// Weighted mean absolute percentage error (`"mape"`, lower is better) with `max(1.0, |y_i|)`
/// denominator guard matching LightGBM `MAPEMetric`.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct Mape;

impl Metric for Mape {
    #[inline]
    fn name(&self) -> &'static str {
        "mape"
    }

    fn validate_targets(&self, eval: &EvalTargets<'_>, n_rows: usize) -> Result<()> {
        validate_finite_regression_targets("Mape::targets", self.name(), eval, n_rows)
    }

    fn evaluate(
        &self,
        raw_scores: &[f64],
        eval: &EvalTargets<'_>,
        pool: &ThreadPool,
    ) -> Result<f64> {
        eval_weighted_scalar_loss(
            "Mape::evaluate",
            self.name(),
            raw_scores,
            eval,
            pool,
            ScalarTargetDomain::AnyFinite,
            mape_loss_sample,
        )
    }
}

/// Weighted piecewise quadratic-linear Huber loss (`"huber"`, lower is better).
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct HuberLoss {
    delta: f64,
}

impl Default for HuberLoss {
    #[inline]
    fn default() -> Self {
        Self { delta: 1.0 }
    }
}

impl HuberLoss {
    /// Constructs a validated [`HuberLoss`] with positive finite transition threshold `delta`.
    pub fn new(delta: f64) -> Result<Self> {
        if !delta.is_finite() || delta <= 0.0 {
            return Err(ArborError::InvalidConfig {
                field: "delta",
                reason: format!("must be finite and > 0.0, got {delta}"),
            });
        }
        Ok(Self { delta })
    }

    /// Returns the Huber transition threshold `delta`.
    #[inline]
    pub const fn delta(&self) -> f64 {
        self.delta
    }
}

impl Metric for HuberLoss {
    #[inline]
    fn name(&self) -> &'static str {
        "huber"
    }

    fn validate_targets(&self, eval: &EvalTargets<'_>, n_rows: usize) -> Result<()> {
        validate_finite_regression_targets("HuberLoss::targets", self.name(), eval, n_rows)
    }

    fn evaluate(
        &self,
        raw_scores: &[f64],
        eval: &EvalTargets<'_>,
        pool: &ThreadPool,
    ) -> Result<f64> {
        let delta = self.delta;
        eval_weighted_scalar_loss(
            "HuberLoss::evaluate",
            self.name(),
            raw_scores,
            eval,
            pool,
            ScalarTargetDomain::AnyFinite,
            |y, f| {
                let abs_d = (f - y).abs();
                if abs_d <= delta {
                    0.5 * abs_d * abs_d
                } else {
                    delta * (abs_d - 0.5 * delta)
                }
            },
        )
    }
}

/// Weighted quantile (pinball) loss (`"quantile"`, lower is better).
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct QuantileLoss {
    alpha: f64,
}

impl Default for QuantileLoss {
    #[inline]
    fn default() -> Self {
        Self { alpha: 0.5 }
    }
}

impl QuantileLoss {
    /// Constructs a validated [`QuantileLoss`] with target quantile `alpha` in `(0.0, 1.0)`.
    pub fn new(alpha: f64) -> Result<Self> {
        if !alpha.is_finite() || alpha <= 0.0 || alpha >= 1.0 {
            return Err(ArborError::InvalidConfig {
                field: "alpha",
                reason: format!("must be finite and in (0.0, 1.0), got {alpha}"),
            });
        }
        Ok(Self { alpha })
    }

    /// Returns the target quantile `alpha`.
    #[inline]
    pub const fn alpha(&self) -> f64 {
        self.alpha
    }
}

impl Metric for QuantileLoss {
    #[inline]
    fn name(&self) -> &'static str {
        "quantile"
    }

    fn validate_targets(&self, eval: &EvalTargets<'_>, n_rows: usize) -> Result<()> {
        validate_finite_regression_targets("QuantileLoss::targets", self.name(), eval, n_rows)
    }

    fn evaluate(
        &self,
        raw_scores: &[f64],
        eval: &EvalTargets<'_>,
        pool: &ThreadPool,
    ) -> Result<f64> {
        let alpha = self.alpha;
        eval_weighted_scalar_loss(
            "QuantileLoss::evaluate",
            self.name(),
            raw_scores,
            eval,
            pool,
            ScalarTargetDomain::AnyFinite,
            |y, f| {
                let r = y - f;
                if r >= 0.0 {
                    alpha * r
                } else {
                    (alpha - 1.0) * r
                }
            },
        )
    }
}

/// Weighted normalized Poisson deviance (`"poisson_deviance"`, lower is better).
///
/// Raw log-link margins are clamped to `[-500.0, 500.0]` before exponentiation (`exp_link_f64`),
/// guaranteeing non-negative finite deviance for arbitrary finite margins and non-negative targets.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct PoissonDeviance;

impl Metric for PoissonDeviance {
    #[inline]
    fn name(&self) -> &'static str {
        "poisson_deviance"
    }

    fn validate_targets(&self, eval: &EvalTargets<'_>, n_rows: usize) -> Result<()> {
        validate_non_negative_targets("PoissonDeviance::targets", self.name(), eval, n_rows)
    }

    fn evaluate(
        &self,
        raw_scores: &[f64],
        eval: &EvalTargets<'_>,
        pool: &ThreadPool,
    ) -> Result<f64> {
        const CTX: &str = "PoissonDeviance::evaluate";
        reject_metric_groups(eval, self.name())?;
        let n = validate_eval_header(CTX, raw_scores, eval, 1)?;
        let backend = MathBackend::Auto.resolve()?;

        let (sum_loss, sum_w) = metric_wave_reduce_2(
            n,
            METRIC_BLOCK_SIZE,
            METRIC_PARALLEL_MIN_ROWS,
            pool,
            |start, end| {
                let mut mu_tile = [0.0_f64; MATH_TILE_LEN];
                let mut y_pos_tile = [1.0_f64; MATH_TILE_LEN];
                let mut ln_y_tile = [0.0_f64; MATH_TILE_LEN];
                let mut b_loss = 0.0_f64;
                let mut b_w = 0.0_f64;
                let mut tile_start = start;
                while tile_start < end {
                    let m = (end - tile_start).min(MATH_TILE_LEN);
                    let tile_scores = &raw_scores[tile_start..tile_start + m];
                    let _ = exp_clamped_scaled_f64_into(
                        tile_scores,
                        -POISSON_DEVIANCE_SCORE_CLAMP,
                        POISSON_DEVIANCE_SCORE_CLAMP,
                        1.0,
                        &mut mu_tile[..m],
                        backend,
                    );
                    let mut any_pos = false;
                    for (j, y_slot) in y_pos_tile.iter_mut().enumerate().take(m) {
                        let y = eval.targets.at_f64(tile_start + j);
                        if y.is_finite() && y > 0.0 {
                            *y_slot = y;
                            any_pos = true;
                        } else {
                            *y_slot = 1.0;
                        }
                    }
                    if any_pos {
                        let _ = ln_f64_into_with_backend(
                            &y_pos_tile[..m],
                            &mut ln_y_tile[..m],
                            backend,
                        );
                    }
                    for (j, &f) in tile_scores.iter().enumerate() {
                        let i = tile_start + j;
                        let y = eval.targets.at_f64(i);
                        if !ScalarTargetDomain::NonNegative.accepts(y) || !f.is_finite() {
                            return Err(i);
                        }
                        let w = match eval.weights {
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
                            let f_c = f
                                .clamp(-POISSON_DEVIANCE_SCORE_CLAMP, POISSON_DEVIANCE_SCORE_CLAMP);
                            let mu = mu_tile[j];
                            let term = if y > 0.0 {
                                y * (ln_y_tile[j] - f_c) - (y - mu)
                            } else {
                                mu
                            };
                            b_loss += w * (2.0 * term).max(0.0);
                            b_w += w;
                        }
                    }
                    tile_start += m;
                }
                Ok((b_loss, b_w))
            },
            |bad_idx| {
                diagnose_scalar_eval_error(
                    CTX,
                    raw_scores,
                    eval,
                    bad_idx,
                    ScalarTargetDomain::NonNegative,
                )
            },
        )?;

        check_positive_weight_sum(sum_w)?;
        let val = sum_loss / sum_w;
        if !val.is_finite() {
            return Err(ArborError::InvalidData {
                context: CTX,
                reason: format!("computed metric value is non-finite: {val}"),
            });
        }
        Ok(val)
    }
}

/// Weighted normalized Tweedie deviance (`"tweedie_deviance"`, lower is better).
///
/// Raw log-link margins are clamped to `[-50.0, 50.0]` so both `(1 - p) * f_c` and `(2 - p) * f_c`
/// stay safely inside `(-50.0, 50.0)` for all `variance_power` `p` in `(1.0, 2.0)`.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct TweedieDeviance {
    variance_power: f64,
}

impl Default for TweedieDeviance {
    #[inline]
    fn default() -> Self {
        Self {
            variance_power: 1.5,
        }
    }
}

impl TweedieDeviance {
    /// Constructs a validated [`TweedieDeviance`] with `variance_power` strictly in `(1.0, 2.0)`.
    pub fn new(variance_power: f64) -> Result<Self> {
        if !variance_power.is_finite() || variance_power <= 1.0 || variance_power >= 2.0 {
            return Err(ArborError::InvalidConfig {
                field: "variance_power",
                reason: format!("must be finite and in (1.0, 2.0), got {variance_power}"),
            });
        }
        Ok(Self { variance_power })
    }

    /// Returns the Tweedie variance power `p`.
    #[inline]
    pub const fn variance_power(&self) -> f64 {
        self.variance_power
    }
}

impl Metric for TweedieDeviance {
    #[inline]
    fn name(&self) -> &'static str {
        "tweedie_deviance"
    }

    fn validate_targets(&self, eval: &EvalTargets<'_>, n_rows: usize) -> Result<()> {
        validate_non_negative_targets("TweedieDeviance::targets", self.name(), eval, n_rows)
    }

    fn evaluate(
        &self,
        raw_scores: &[f64],
        eval: &EvalTargets<'_>,
        pool: &ThreadPool,
    ) -> Result<f64> {
        const CTX: &str = "TweedieDeviance::evaluate";
        reject_metric_groups(eval, self.name())?;
        let n = validate_eval_header(CTX, raw_scores, eval, 1)?;
        let backend = MathBackend::Auto.resolve()?;
        let p = self.variance_power;
        let one_minus_p = 1.0 - p;
        let two_minus_p = 2.0 - p;
        let denom_a = one_minus_p * two_minus_p;

        let (sum_loss, sum_w) = metric_wave_reduce_2(
            n,
            METRIC_BLOCK_SIZE,
            METRIC_PARALLEL_MIN_ROWS,
            pool,
            |start, end| {
                let mut e1_tile = [0.0_f64; MATH_TILE_LEN];
                let mut e2_tile = [0.0_f64; MATH_TILE_LEN];
                let mut b_loss = 0.0_f64;
                let mut b_w = 0.0_f64;
                let mut tile_start = start;
                while tile_start < end {
                    let m = (end - tile_start).min(MATH_TILE_LEN);
                    let tile_scores = &raw_scores[tile_start..tile_start + m];
                    let _ = exp_clamped_scaled_f64_into(
                        tile_scores,
                        -TWEEDIE_DEVIANCE_SCORE_CLAMP,
                        TWEEDIE_DEVIANCE_SCORE_CLAMP,
                        one_minus_p,
                        &mut e1_tile[..m],
                        backend,
                    );
                    let _ = exp_clamped_scaled_f64_into(
                        tile_scores,
                        -TWEEDIE_DEVIANCE_SCORE_CLAMP,
                        TWEEDIE_DEVIANCE_SCORE_CLAMP,
                        two_minus_p,
                        &mut e2_tile[..m],
                        backend,
                    );
                    for (j, &f) in tile_scores.iter().enumerate() {
                        let i = tile_start + j;
                        let y = eval.targets.at_f64(i);
                        if !ScalarTargetDomain::NonNegative.accepts(y) || !f.is_finite() {
                            return Err(i);
                        }
                        let w = match eval.weights {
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
                            let (a, b) = if y > 0.0 {
                                (y.powf(two_minus_p) / denom_a, y * e1_tile[j] / one_minus_p)
                            } else {
                                (0.0, 0.0)
                            };
                            let c = e2_tile[j] / two_minus_p;
                            b_loss += w * (2.0 * (a - b + c)).max(0.0);
                            b_w += w;
                        }
                    }
                    tile_start += m;
                }
                Ok((b_loss, b_w))
            },
            |bad_idx| {
                diagnose_scalar_eval_error(
                    CTX,
                    raw_scores,
                    eval,
                    bad_idx,
                    ScalarTargetDomain::NonNegative,
                )
            },
        )?;

        check_positive_weight_sum(sum_w)?;
        let val = sum_loss / sum_w;
        if !val.is_finite() {
            return Err(ArborError::InvalidData {
                context: CTX,
                reason: format!("computed metric value is non-finite: {val}"),
            });
        }
        Ok(val)
    }
}

/// Weighted binary cross-entropy loss evaluated from raw log-odds margins (`"binary_logloss"`,
/// lower is better).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct BinaryLogLoss;

impl Metric for BinaryLogLoss {
    #[inline]
    fn name(&self) -> &'static str {
        "binary_logloss"
    }

    fn validate_targets(&self, eval: &EvalTargets<'_>, n_rows: usize) -> Result<()> {
        reject_metric_groups(eval, self.name())?;
        validate_target_slice_header("BinaryLogLoss::targets", eval, n_rows)?;
        for (idx, y) in eval.targets.iter_f64().enumerate() {
            if !y.is_finite() || !(0.0..=1.0).contains(&y) {
                return Err(ArborError::InvalidFloat {
                    context: "targets",
                    index: idx,
                    value: y,
                });
            }
        }
        validate_optional_weights_positive_sum(eval.weights)
    }

    fn evaluate(
        &self,
        raw_scores: &[f64],
        eval: &EvalTargets<'_>,
        pool: &ThreadPool,
    ) -> Result<f64> {
        const CTX: &str = "BinaryLogLoss::evaluate";
        reject_metric_groups(eval, self.name())?;
        let n = validate_eval_header(CTX, raw_scores, eval, 1)?;
        let backend = MathBackend::Auto.resolve()?;

        let (sum_loss, sum_w) = metric_wave_reduce_2(
            n,
            METRIC_BLOCK_SIZE,
            METRIC_PARALLEL_MIN_ROWS,
            pool,
            |start, end| {
                let mut neg_abs_tile = [0.0_f64; MATH_TILE_LEN];
                let mut exp_tile = [0.0_f64; MATH_TILE_LEN];
                let mut ln1p_tile = [0.0_f64; MATH_TILE_LEN];
                let mut b_loss = 0.0_f64;
                let mut b_w = 0.0_f64;
                let mut tile_start = start;
                while tile_start < end {
                    let m = (end - tile_start).min(MATH_TILE_LEN);
                    let tile_scores = &raw_scores[tile_start..tile_start + m];
                    for (j, &f) in tile_scores.iter().enumerate() {
                        neg_abs_tile[j] = f64::from_bits(f.to_bits() | 0x8000_0000_0000_0000);
                    }
                    let _ =
                        exp_f64_into_with_backend(&neg_abs_tile[..m], &mut exp_tile[..m], backend);
                    let _ =
                        ln_1p_f64_into_with_backend(&exp_tile[..m], &mut ln1p_tile[..m], backend);
                    for (j, &f) in tile_scores.iter().enumerate() {
                        let i = tile_start + j;
                        let y = eval.targets.at_f64(i);
                        if !ScalarTargetDomain::UnitInterval.accepts(y) || !f.is_finite() {
                            return Err(i);
                        }
                        let w = match eval.weights {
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
                            let sample = if f >= 0.0 {
                                (1.0 - y) * f + ln1p_tile[j]
                            } else {
                                (-y) * f + ln1p_tile[j]
                            };
                            b_loss += w * sample;
                            b_w += w;
                        }
                    }
                    tile_start += m;
                }
                Ok((b_loss, b_w))
            },
            |bad_idx| {
                diagnose_scalar_eval_error(
                    CTX,
                    raw_scores,
                    eval,
                    bad_idx,
                    ScalarTargetDomain::UnitInterval,
                )
            },
        )?;

        check_positive_weight_sum(sum_w)?;
        let val = sum_loss / sum_w;
        if !val.is_finite() {
            return Err(ArborError::InvalidData {
                context: CTX,
                reason: format!("computed metric value is non-finite: {val}"),
            });
        }
        Ok(val)
    }
}

/// Weighted trapezoidal ROC-AUC evaluated directly on raw margins (`"auc"`, higher is better).
///
/// Evaluating directly on raw margins avoids sigmoid saturation tie-collapse at `|f| > 40`,
/// groups exact ties with exact `0.5` trapezoidal mid-rank credit, and performs zero heap
/// allocations when called via [`Metric::evaluate_with_scratch`].
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct BinaryAuc;

impl BinaryAuc {
    fn evaluate_into_scratch(
        &self,
        raw_scores: &[f64],
        eval: &EvalTargets<'_>,
        order_scratch: &mut [u32],
    ) -> Result<f64> {
        const CTX: &str = "BinaryAuc::evaluate";
        reject_metric_groups(eval, self.name())?;
        let n = validate_eval_header(CTX, raw_scores, eval, 1)?;
        if n > u32::MAX as usize {
            return Err(ArborError::InvalidData {
                context: CTX,
                reason: format!("row count {n} exceeds u32::MAX"),
            });
        }
        if order_scratch.len() < n {
            return Err(ArborError::ShapeMismatch {
                context: "BinaryAuc::order_scratch",
                expected: n,
                actual: order_scratch.len(),
            });
        }

        let mut active_len = 0usize;
        let mut total_pos_w = 0.0_f64;
        let mut total_neg_w = 0.0_f64;

        for (i, &f) in raw_scores.iter().enumerate().take(n) {
            let y = eval.targets.at_f64(i);
            if !y.is_finite() {
                return Err(ArborError::InvalidFloat {
                    context: "targets",
                    index: i,
                    value: y,
                });
            }
            if y != 0.0 && y != 1.0 {
                return Err(ArborError::InvalidData {
                    context: "BinaryAuc::targets",
                    reason: format!("binary AUC targets must be 0.0 or 1.0, got {y} at index {i}"),
                });
            }
            if !f.is_finite() {
                return Err(ArborError::InvalidFloat {
                    context: "raw_scores",
                    index: i,
                    value: f,
                });
            }
            let w = match eval.weights {
                Some(ws) => check_weight_f64(i, ws.at_f64(i))?,
                None => 1.0,
            };
            if w > 0.0 {
                if y == 1.0 {
                    total_pos_w += w;
                } else {
                    total_neg_w += w;
                }
                order_scratch[active_len] = i as u32;
                active_len += 1;
            }
        }

        if !total_pos_w.is_finite()
            || !total_neg_w.is_finite()
            || total_pos_w <= 0.0
            || total_neg_w <= 0.0
        {
            return Err(ArborError::InvalidData {
                context: "BinaryAuc",
                reason: format!(
                    "binary AUC requires finite positive total weight for both classes (pos_w={total_pos_w}, neg_w={total_neg_w})"
                ),
            });
        }

        let active = &mut order_scratch[..active_len];
        active.sort_unstable_by(|&a, &b| {
            let sa = canonicalize_zero(raw_scores[a as usize]);
            let sb = canonicalize_zero(raw_scores[b as usize]);
            sb.total_cmp(&sa).then_with(|| a.cmp(&b))
        });

        let mut area = 0.0_f64;
        let mut cum_tp = 0.0_f64;
        let mut pos = 0usize;
        while pos < active.len() {
            let group_score = canonicalize_zero(raw_scores[active[pos] as usize]);
            let mut group_pos_w = 0.0_f64;
            let mut group_neg_w = 0.0_f64;
            while pos < active.len() {
                let row = active[pos] as usize;
                if canonicalize_zero(raw_scores[row]) != group_score {
                    break;
                }
                let w = eval
                    .weights
                    .map_or(1.0, |ws| canonicalize_zero(ws.at_f64(row)));
                if eval.targets.at_f64(row) == 1.0 {
                    group_pos_w += w;
                } else {
                    group_neg_w += w;
                }
                pos += 1;
            }
            if group_neg_w > 0.0 {
                area += group_neg_w * (cum_tp + 0.5 * group_pos_w);
            }
            cum_tp += group_pos_w;
        }

        let denom = total_pos_w * total_neg_w;
        let auc = area / denom;
        if !auc.is_finite() {
            return Err(ArborError::InvalidData {
                context: CTX,
                reason: format!("computed binary AUC is non-finite: {auc}"),
            });
        }
        Ok(auc.clamp(0.0, 1.0))
    }
}

impl Metric for BinaryAuc {
    #[inline]
    fn name(&self) -> &'static str {
        "auc"
    }

    #[inline]
    fn higher_is_better(&self) -> bool {
        true
    }

    fn validate_targets(&self, eval: &EvalTargets<'_>, n_rows: usize) -> Result<()> {
        reject_metric_groups(eval, self.name())?;
        validate_target_slice_header("BinaryAuc::targets", eval, n_rows)?;
        let mut pos_w = 0.0_f64;
        let mut neg_w = 0.0_f64;
        for i in 0..n_rows {
            let y = eval.targets.at_f64(i);
            if !y.is_finite() {
                return Err(ArborError::InvalidFloat {
                    context: "targets",
                    index: i,
                    value: y,
                });
            }
            if y != 0.0 && y != 1.0 {
                return Err(ArborError::InvalidData {
                    context: "BinaryAuc::targets",
                    reason: format!("binary AUC targets must be 0.0 or 1.0, got {y} at index {i}"),
                });
            }
            let w = match eval.weights {
                Some(ws) => check_weight_f64(i, ws.at_f64(i))?,
                None => 1.0,
            };
            if w > 0.0 {
                if y == 1.0 {
                    pos_w += w;
                } else {
                    neg_w += w;
                }
            }
        }
        if !pos_w.is_finite() || !neg_w.is_finite() || pos_w <= 0.0 || neg_w <= 0.0 {
            return Err(ArborError::InvalidData {
                context: "BinaryAuc",
                reason: format!(
                    "binary AUC requires finite positive total weight for both classes (pos_w={pos_w}, neg_w={neg_w})"
                ),
            });
        }
        Ok(())
    }

    fn evaluate(
        &self,
        raw_scores: &[f64],
        eval: &EvalTargets<'_>,
        _pool: &ThreadPool,
    ) -> Result<f64> {
        reject_metric_groups(eval, self.name())?;
        let n = validate_eval_header("BinaryAuc::evaluate", raw_scores, eval, 1)?;
        let mut scratch = vec![0_u32; n];
        self.evaluate_into_scratch(raw_scores, eval, &mut scratch)
    }

    fn evaluate_with_scratch(
        &self,
        raw_scores: &[f64],
        eval: &EvalTargets<'_>,
        order_scratch: &mut [u32],
        _pool: &ThreadPool,
    ) -> Result<f64> {
        self.evaluate_into_scratch(raw_scores, eval, order_scratch)
    }
}

/// Weighted multiclass softmax cross-entropy loss (`"multi_logloss"`, lower is better).
///
/// Expects contiguous row-major `raw_scores` of length `n_rows * num_classes` (`raw_scores[i * K + k]`)
/// and exact integer class targets `y_i in 0..num_classes`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct MulticlassLogLoss {
    num_classes: usize,
}

impl MulticlassLogLoss {
    /// Constructs a validated [`MulticlassLogLoss`] for `num_classes >= 3`.
    pub fn new(num_classes: usize) -> Result<Self> {
        if num_classes < 3 {
            return Err(ArborError::InvalidConfig {
                field: "num_classes",
                reason: format!(
                    "must be >= 3 for MulticlassLogLoss (use BinaryLogLoss for 2 classes), got {num_classes}"
                ),
            });
        }
        Ok(Self { num_classes })
    }

    /// Returns the number of target classes `K`.
    #[inline]
    pub const fn num_classes(&self) -> usize {
        self.num_classes
    }
}

fn diagnose_multiclass_error(
    context_targets: &'static str,
    context_eval: &'static str,
    raw_scores: &[f64],
    eval: &EvalTargets<'_>,
    num_classes: usize,
    row_idx: usize,
) -> ArborError {
    let y = eval.targets.at_f64(row_idx);
    if !y.is_finite() {
        return ArborError::InvalidFloat {
            context: "targets",
            index: row_idx,
            value: y,
        };
    }
    if parse_class_label(y, num_classes).is_none() {
        return ArborError::InvalidData {
            context: context_targets,
            reason: format!(
                "class label must be an integer in 0..{num_classes}, got {y} at index {row_idx}"
            ),
        };
    }
    if let Some(ws) = eval.weights {
        let w = ws.at_f64(row_idx);
        if !w.is_finite() || w < 0.0 {
            return ArborError::InvalidFloat {
                context: "weights",
                index: row_idx,
                value: w,
            };
        }
    }
    let base = row_idx * num_classes;
    for k in 0..num_classes {
        let s = raw_scores[base + k];
        if !s.is_finite() {
            return ArborError::InvalidFloat {
                context: "raw_scores",
                index: base + k,
                value: s,
            };
        }
    }
    ArborError::InvalidData {
        context: context_eval,
        reason: format!("invalid multiclass row at index {row_idx}"),
    }
}

fn validate_multiclass_metric_targets(
    context_targets: &'static str,
    metric_name: &'static str,
    num_classes: usize,
    eval: &EvalTargets<'_>,
    n_rows: usize,
) -> Result<()> {
    reject_metric_groups(eval, metric_name)?;
    validate_target_slice_header(context_targets, eval, n_rows)?;
    for (idx, y) in eval.targets.iter_f64().enumerate() {
        if !y.is_finite() {
            return Err(ArborError::InvalidFloat {
                context: "targets",
                index: idx,
                value: y,
            });
        }
        if parse_class_label(y, num_classes).is_none() {
            return Err(ArborError::InvalidData {
                context: context_targets,
                reason: format!(
                    "class label must be an integer in 0..{num_classes}, got {y} at index {idx}"
                ),
            });
        }
    }
    validate_optional_weights_positive_sum(eval.weights)
}

#[derive(Clone, Copy)]
struct MulticlassMetricCtx {
    targets: &'static str,
    eval: &'static str,
    metric: &'static str,
}

#[inline]
fn eval_weighted_multiclass_metric<F>(
    ctx: MulticlassMetricCtx,
    num_classes: usize,
    raw_scores: &[f64],
    eval: &EvalTargets<'_>,
    pool: &ThreadPool,
    row_loss: F,
) -> Result<f64>
where
    F: Fn(&[f64], usize) -> f64 + Sync,
{
    reject_metric_groups(eval, ctx.metric)?;
    let n = validate_eval_header(ctx.eval, raw_scores, eval, num_classes)?;

    let (sum_loss, sum_w) = metric_wave_reduce_2(
        n,
        METRIC_BLOCK_SIZE,
        METRIC_PARALLEL_MIN_ROWS,
        pool,
        |start, end| {
            let mut b_loss = 0.0_f64;
            let mut b_w = 0.0_f64;
            for i in start..end {
                let Some(true_class) = parse_class_label(eval.targets.at_f64(i), num_classes)
                else {
                    return Err(i);
                };
                let w64 = match eval.weights {
                    Some(ws) => {
                        let w = ws.at_f64(i);
                        if !w.is_finite() || w < 0.0 {
                            return Err(i);
                        }
                        canonicalize_zero(w)
                    }
                    None => 1.0,
                };
                let row_scores = &raw_scores[i * num_classes..(i + 1) * num_classes];
                if row_scores.iter().any(|s| !s.is_finite()) {
                    return Err(i);
                }
                if w64 > 0.0 {
                    b_loss += w64 * row_loss(row_scores, true_class);
                    b_w += w64;
                }
            }
            Ok((b_loss, b_w))
        },
        |bad_row| {
            diagnose_multiclass_error(
                ctx.targets,
                ctx.eval,
                raw_scores,
                eval,
                num_classes,
                bad_row,
            )
        },
    )?;

    check_positive_weight_sum(sum_w)?;
    let val = sum_loss / sum_w;
    if !val.is_finite() {
        return Err(ArborError::InvalidData {
            context: ctx.eval,
            reason: format!("computed multiclass metric is non-finite: {val}"),
        });
    }
    Ok(val)
}

const METRIC_MC_ROW_BATCH_MAX_K: usize = 32;
const METRIC_MC_MAX_BATCH_ROWS: usize = MATH_TILE_LEN / 3 + 1;

impl Metric for MulticlassLogLoss {
    #[inline]
    fn name(&self) -> &'static str {
        "multi_logloss"
    }

    #[inline]
    fn num_outputs(&self) -> usize {
        self.num_classes
    }

    fn validate_targets(&self, eval: &EvalTargets<'_>, n_rows: usize) -> Result<()> {
        validate_multiclass_metric_targets(
            "MulticlassLogLoss::targets",
            self.name(),
            self.num_classes,
            eval,
            n_rows,
        )
    }

    fn evaluate(
        &self,
        raw_scores: &[f64],
        eval: &EvalTargets<'_>,
        pool: &ThreadPool,
    ) -> Result<f64> {
        const CTX: &str = "MulticlassLogLoss::evaluate";
        reject_metric_groups(eval, self.name())?;
        let k_total = self.num_classes;
        let n = validate_eval_header(CTX, raw_scores, eval, k_total)?;
        let backend = MathBackend::Auto.resolve()?;

        let (sum_loss, sum_w) = metric_wave_reduce_2(
            n,
            METRIC_BLOCK_SIZE,
            METRIC_PARALLEL_MIN_ROWS,
            pool,
            |start, end| {
                let mut b_loss = 0.0_f64;
                let mut b_w = 0.0_f64;
                if k_total <= METRIC_MC_ROW_BATCH_MAX_K {
                    let max_rows = (MATH_TILE_LEN / k_total).clamp(1, METRIC_MC_MAX_BATCH_ROWS);
                    let mut diff_tile = [0.0_f64; MATH_TILE_LEN];
                    let mut exp_tile = [0.0_f64; MATH_TILE_LEN];
                    let mut max_tile = [0.0_f64; METRIC_MC_MAX_BATCH_ROWS];
                    let mut y_tile = [0u8; METRIC_MC_MAX_BATCH_ROWS];
                    let mut w_tile = [0.0_f64; METRIC_MC_MAX_BATCH_ROWS];
                    let mut ln1p_in = [0.0_f64; METRIC_MC_MAX_BATCH_ROWS];
                    let mut ln1p_out = [0.0_f64; METRIC_MC_MAX_BATCH_ROWS];
                    let mut ln1p_row = [0u8; METRIC_MC_MAX_BATCH_ROWS];
                    let mut ln_in = [0.0_f64; METRIC_MC_MAX_BATCH_ROWS];
                    let mut ln_out = [0.0_f64; METRIC_MC_MAX_BATCH_ROWS];
                    let mut ln_row = [0u8; METRIC_MC_MAX_BATCH_ROWS];
                    let mut row_loss = [0.0_f64; METRIC_MC_MAX_BATCH_ROWS];

                    let mut tile_row = start;
                    while tile_row < end {
                        let m_rows = (end - tile_row).min(max_rows);
                        for r in 0..m_rows {
                            let i = tile_row + r;
                            let Some(true_class) =
                                parse_class_label(eval.targets.at_f64(i), k_total)
                            else {
                                return Err(i);
                            };
                            let w64 = match eval.weights {
                                Some(ws) => {
                                    let w = ws.at_f64(i);
                                    if !w.is_finite() || w < 0.0 {
                                        return Err(i);
                                    }
                                    canonicalize_zero(w)
                                }
                                None => 1.0,
                            };
                            let row_scores = &raw_scores[i * k_total..(i + 1) * k_total];
                            if row_scores.iter().any(|s| !s.is_finite()) {
                                return Err(i);
                            }
                            let mut max_s = f64::NEG_INFINITY;
                            for &s in row_scores {
                                if s > max_s {
                                    max_s = s;
                                }
                            }
                            y_tile[r] = true_class as u8;
                            w_tile[r] = w64;
                            max_tile[r] = max_s;
                            let base = r * k_total;
                            for k in 0..k_total {
                                diff_tile[base + k] = row_scores[k] - max_s;
                            }
                        }

                        let total_logits = m_rows * k_total;
                        let _ = exp_f64_into_with_backend(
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
                            let true_class = y_tile[r] as usize;
                            let row_exp = &exp_tile[r * k_total..(r + 1) * k_total];
                            let mut sum_other = 0.0_f64;
                            for (m, &e_m) in row_exp.iter().enumerate() {
                                if m != true_class {
                                    sum_other += e_m;
                                }
                            }
                            let i = tile_row + r;
                            let f_true = raw_scores[i * k_total + true_class];
                            if f_true == max_tile[r] {
                                ln1p_in[n_ln1p] = sum_other;
                                ln1p_row[n_ln1p] = r as u8;
                                n_ln1p += 1;
                            } else {
                                ln_in[n_ln] = row_exp[true_class] + sum_other;
                                ln_row[n_ln] = r as u8;
                                n_ln += 1;
                            }
                        }
                        if n_ln1p > 0 {
                            let _ = ln_1p_f64_into_with_backend(
                                &ln1p_in[..n_ln1p],
                                &mut ln1p_out[..n_ln1p],
                                backend,
                            );
                            for j in 0..n_ln1p {
                                row_loss[ln1p_row[j] as usize] = ln1p_out[j];
                            }
                        }
                        if n_ln > 0 {
                            let _ = ln_f64_into_with_backend(
                                &ln_in[..n_ln],
                                &mut ln_out[..n_ln],
                                backend,
                            );
                            for j in 0..n_ln {
                                let r = ln_row[j] as usize;
                                let i = tile_row + r;
                                let true_class = y_tile[r] as usize;
                                let f_true = raw_scores[i * k_total + true_class];
                                row_loss[r] = (ln_out[j] - (f_true - max_tile[r])).max(0.0);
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
                    for i in start..end {
                        let Some(true_class) = parse_class_label(eval.targets.at_f64(i), k_total)
                        else {
                            return Err(i);
                        };
                        let w64 = match eval.weights {
                            Some(ws) => {
                                let w = ws.at_f64(i);
                                if !w.is_finite() || w < 0.0 {
                                    return Err(i);
                                }
                                canonicalize_zero(w)
                            }
                            None => 1.0,
                        };
                        let row_scores = &raw_scores[i * k_total..(i + 1) * k_total];
                        if row_scores.iter().any(|s| !s.is_finite()) {
                            return Err(i);
                        }
                        if w64 > 0.0 {
                            let mut max_s = f64::NEG_INFINITY;
                            for &s in row_scores {
                                if s > max_s {
                                    max_s = s;
                                }
                            }
                            let mut sum_other = 0.0_f64;
                            let mut k_off = 0usize;
                            while k_off < k_total {
                                let m_k = (k_total - k_off).min(MATH_TILE_LEN);
                                let _ = exp_shifted_f64_into(
                                    &row_scores[k_off..k_off + m_k],
                                    max_s,
                                    &mut exp_tile[..m_k],
                                    backend,
                                );
                                for (j, &e_j) in exp_tile.iter().enumerate().take(m_k) {
                                    if k_off + j != true_class {
                                        sum_other += e_j;
                                    }
                                }
                                k_off += m_k;
                            }
                            let f_true = row_scores[true_class];
                            let loss = if f_true == max_s {
                                ln_1p_f64(sum_other)
                            } else {
                                let z = exp_f64(f_true - max_s) + sum_other;
                                (ln_f64(z) - (f_true - max_s)).max(0.0)
                            };
                            b_loss += w64 * loss;
                            b_w += w64;
                        }
                    }
                }
                Ok((b_loss, b_w))
            },
            |bad_row| {
                diagnose_multiclass_error(
                    "MulticlassLogLoss::targets",
                    CTX,
                    raw_scores,
                    eval,
                    k_total,
                    bad_row,
                )
            },
        )?;

        check_positive_weight_sum(sum_w)?;
        let val = sum_loss / sum_w;
        if !val.is_finite() {
            return Err(ArborError::InvalidData {
                context: CTX,
                reason: format!("computed multiclass metric is non-finite: {val}"),
            });
        }
        Ok(val)
    }
}

/// Weighted multiclass one-vs-all independent binary logistic cross-entropy loss
/// (`"multiclass_ova"`, lower is better).
///
/// Expects contiguous row-major `raw_scores` of length `n_rows * num_classes`
/// (`raw_scores[i * K + k]`) and exact integer class targets `y_i in 0..num_classes`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct MulticlassOvaLogLoss {
    num_classes: usize,
}

impl MulticlassOvaLogLoss {
    /// Constructs a validated [`MulticlassOvaLogLoss`] for `num_classes >= 3`.
    ///
    /// # Errors
    ///
    /// Returns [`ArborError::InvalidConfig`] when `num_classes < 3`.
    pub fn new(num_classes: usize) -> Result<Self> {
        if num_classes < 3 {
            return Err(ArborError::InvalidConfig {
                field: "num_classes",
                reason: format!(
                    "must be >= 3 for MulticlassOvaLogLoss (use BinaryLogLoss for 2 classes), got {num_classes}"
                ),
            });
        }
        Ok(Self { num_classes })
    }

    /// Returns the number of target classes `K`.
    #[inline]
    pub const fn num_classes(&self) -> usize {
        self.num_classes
    }
}

impl Metric for MulticlassOvaLogLoss {
    #[inline]
    fn name(&self) -> &'static str {
        "multiclass_ova"
    }

    #[inline]
    fn num_outputs(&self) -> usize {
        self.num_classes
    }

    fn validate_targets(&self, eval: &EvalTargets<'_>, n_rows: usize) -> Result<()> {
        validate_multiclass_metric_targets(
            "MulticlassOvaLogLoss::targets",
            self.name(),
            self.num_classes,
            eval,
            n_rows,
        )
    }

    fn evaluate(
        &self,
        raw_scores: &[f64],
        eval: &EvalTargets<'_>,
        pool: &ThreadPool,
    ) -> Result<f64> {
        const CTX: &str = "MulticlassOvaLogLoss::evaluate";
        reject_metric_groups(eval, self.name())?;
        let k_total = self.num_classes;
        let n = validate_eval_header(CTX, raw_scores, eval, k_total)?;
        let backend = MathBackend::Auto.resolve()?;

        let (sum_loss, sum_w) = metric_wave_reduce_2(
            n,
            METRIC_BLOCK_SIZE,
            METRIC_PARALLEL_MIN_ROWS,
            pool,
            |start, end| {
                let mut neg_abs_tile = [0.0_f64; MATH_TILE_LEN];
                let mut exp_tile = [0.0_f64; MATH_TILE_LEN];
                let mut ln1p_tile = [0.0_f64; MATH_TILE_LEN];
                let mut b_loss = 0.0_f64;
                let mut b_w = 0.0_f64;
                if k_total <= MATH_TILE_LEN {
                    let max_rows = (MATH_TILE_LEN / k_total).clamp(1, METRIC_MC_MAX_BATCH_ROWS);
                    let mut y_tile = [0usize; METRIC_MC_MAX_BATCH_ROWS];
                    let mut w_tile = [0.0_f64; METRIC_MC_MAX_BATCH_ROWS];
                    let mut tile_row = start;
                    while tile_row < end {
                        let m_rows = (end - tile_row).min(max_rows);
                        for r in 0..m_rows {
                            let i = tile_row + r;
                            let Some(true_class) =
                                parse_class_label(eval.targets.at_f64(i), k_total)
                            else {
                                return Err(i);
                            };
                            let w64 = match eval.weights {
                                Some(ws) => {
                                    let w = ws.at_f64(i);
                                    if !w.is_finite() || w < 0.0 {
                                        return Err(i);
                                    }
                                    canonicalize_zero(w)
                                }
                                None => 1.0,
                            };
                            let row_scores = &raw_scores[i * k_total..(i + 1) * k_total];
                            if row_scores.iter().any(|s| !s.is_finite()) {
                                return Err(i);
                            }
                            y_tile[r] = true_class;
                            w_tile[r] = w64;
                        }
                        let total_logits = m_rows * k_total;
                        let flat_scores =
                            &raw_scores[tile_row * k_total..(tile_row + m_rows) * k_total];
                        for (j, &s) in flat_scores.iter().enumerate() {
                            neg_abs_tile[j] = f64::from_bits(s.to_bits() | 0x8000_0000_0000_0000);
                        }
                        let _ = exp_f64_into_with_backend(
                            &neg_abs_tile[..total_logits],
                            &mut exp_tile[..total_logits],
                            backend,
                        );
                        let _ = ln_1p_f64_into_with_backend(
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
                                    sum += if s >= 0.0 {
                                        (1.0 - z) * s + ln1p_tile[base + k]
                                    } else {
                                        (-z) * s + ln1p_tile[base + k]
                                    };
                                }
                                b_loss += w64 * sum;
                                b_w += w64;
                            }
                        }
                        tile_row += m_rows;
                    }
                } else {
                    for i in start..end {
                        let Some(true_class) = parse_class_label(eval.targets.at_f64(i), k_total)
                        else {
                            return Err(i);
                        };
                        let w64 = match eval.weights {
                            Some(ws) => {
                                let w = ws.at_f64(i);
                                if !w.is_finite() || w < 0.0 {
                                    return Err(i);
                                }
                                canonicalize_zero(w)
                            }
                            None => 1.0,
                        };
                        let row_scores = &raw_scores[i * k_total..(i + 1) * k_total];
                        if row_scores.iter().any(|s| !s.is_finite()) {
                            return Err(i);
                        }
                        if w64 > 0.0 {
                            let mut sum = 0.0_f64;
                            let mut k_off = 0usize;
                            while k_off < k_total {
                                let m_k = (k_total - k_off).min(MATH_TILE_LEN);
                                let chunk = &row_scores[k_off..k_off + m_k];
                                for (j, &s) in chunk.iter().enumerate() {
                                    neg_abs_tile[j] =
                                        f64::from_bits(s.to_bits() | 0x8000_0000_0000_0000);
                                }
                                let _ = exp_f64_into_with_backend(
                                    &neg_abs_tile[..m_k],
                                    &mut exp_tile[..m_k],
                                    backend,
                                );
                                let _ = ln_1p_f64_into_with_backend(
                                    &exp_tile[..m_k],
                                    &mut ln1p_tile[..m_k],
                                    backend,
                                );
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
                Ok((b_loss, b_w))
            },
            |bad_row| {
                diagnose_multiclass_error(
                    "MulticlassOvaLogLoss::targets",
                    CTX,
                    raw_scores,
                    eval,
                    k_total,
                    bad_row,
                )
            },
        )?;

        check_positive_weight_sum(sum_w)?;
        let val = sum_loss / sum_w;
        if !val.is_finite() {
            return Err(ArborError::InvalidData {
                context: CTX,
                reason: format!("computed multiclass metric is non-finite: {val}"),
            });
        }
        Ok(val)
    }
}

/// Weighted multiclass classification error rate (`"multi_error"`, lower is better) using strict
/// `>` lowest-index argmax tie-breaking across raw margins (compatible with both
/// `MulticlassSoftmax` and `MulticlassOva`).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct MulticlassError {
    num_classes: usize,
}

impl MulticlassError {
    /// Constructs a validated [`MulticlassError`] for `num_classes >= 3`.
    ///
    /// # Errors
    ///
    /// Returns [`ArborError::InvalidConfig`] when `num_classes < 3`.
    pub fn new(num_classes: usize) -> Result<Self> {
        if num_classes < 3 {
            return Err(ArborError::InvalidConfig {
                field: "num_classes",
                reason: format!(
                    "must be >= 3 for MulticlassError (use binary metrics for 2 classes), got {num_classes}"
                ),
            });
        }
        Ok(Self { num_classes })
    }

    /// Returns the number of target classes `K`.
    #[inline]
    pub const fn num_classes(&self) -> usize {
        self.num_classes
    }
}

#[inline]
fn multiclass_row_error(row_scores: &[f64], true_class: usize) -> f64 {
    let mut best_k = 0usize;
    let mut best_s = row_scores[0];
    for (k, &s) in row_scores.iter().enumerate().skip(1) {
        if s > best_s {
            best_s = s;
            best_k = k;
        }
    }
    if best_k == true_class { 0.0 } else { 1.0 }
}

impl Metric for MulticlassError {
    #[inline]
    fn name(&self) -> &'static str {
        "multi_error"
    }

    #[inline]
    fn num_outputs(&self) -> usize {
        self.num_classes
    }

    fn validate_targets(&self, eval: &EvalTargets<'_>, n_rows: usize) -> Result<()> {
        validate_multiclass_metric_targets(
            "MulticlassError::targets",
            self.name(),
            self.num_classes,
            eval,
            n_rows,
        )
    }

    fn evaluate(
        &self,
        raw_scores: &[f64],
        eval: &EvalTargets<'_>,
        pool: &ThreadPool,
    ) -> Result<f64> {
        eval_weighted_multiclass_metric(
            MulticlassMetricCtx {
                targets: "MulticlassError::targets",
                eval: "MulticlassError::evaluate",
                metric: self.name(),
            },
            self.num_classes,
            raw_scores,
            eval,
            pool,
            multiclass_row_error,
        )
    }
}

/// Normalized Discounted Cumulative Gain (`"ndcg"`, higher is better).
///
/// Requires `eval.groups: Some(groups)` with each group size `>= 1` summing to `n_rows`, and
/// integer relevance labels `y_i in 0..=30`. Uses exact `2^y - 1` gains, `1 / log2(rank + 2)`
/// discounts, deterministic `(score DESC, local_idx ASC)` tie-breaking, exact `1.0` on
/// all-zero-relevance query groups (zero `NaN`s), and zero heap allocations when called via
/// [`Metric::evaluate_with_scratch`].
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct NdcgAtK {
    k: Option<u32>,
}

impl NdcgAtK {
    /// Constructs a validated [`NdcgAtK`] metric (`k = None` evaluates full-list NDCG;
    /// `k = Some(0)` is rejected with [`ArborError::InvalidConfig`]).
    pub fn new(k: Option<u32>) -> Result<Self> {
        if k == Some(0) {
            return Err(ArborError::InvalidConfig {
                field: "k",
                reason: "NDCG cutoff k must be >= 1 when Some, got 0".to_string(),
            });
        }
        Ok(Self { k })
    }

    /// Returns the optional top-`K` truncation cutoff (`None` means full query list).
    #[inline]
    pub const fn k(&self) -> Option<u32> {
        self.k
    }
}

#[inline]
fn ndcg_gain(rel: u32) -> f64 {
    ((1_u64 << rel) - 1) as f64
}

#[inline]
fn ndcg_discount(rank: usize) -> f64 {
    1.0 / ((rank + 2) as f64).log2()
}

fn validate_ndcg_groups<'a>(eval: &EvalTargets<'a>, n_rows: usize) -> Result<&'a [u32]> {
    let Some(groups) = eval.groups else {
        return Err(ArborError::InvalidConfig {
            field: "groups",
            reason: "NdcgAtK requires ranking groups".to_string(),
        });
    };
    if groups.is_empty() {
        return Err(ArborError::InvalidData {
            context: "NdcgAtK::groups",
            reason: "groups must not be empty".to_string(),
        });
    }
    let mut total = 0usize;
    for (g_idx, &g) in groups.iter().enumerate() {
        if g == 0 {
            return Err(ArborError::InvalidData {
                context: "NdcgAtK::groups",
                reason: format!("group size must be >= 1, got 0 at group {g_idx}"),
            });
        }
        total = total
            .checked_add(g as usize)
            .ok_or_else(|| ArborError::InvalidData {
                context: "NdcgAtK::groups",
                reason: "sum of group sizes overflows usize".to_string(),
            })?;
    }
    if total != n_rows {
        return Err(ArborError::ShapeMismatch {
            context: "NdcgAtK::groups",
            expected: n_rows,
            actual: total,
        });
    }
    Ok(groups)
}

fn diagnose_ndcg_error(raw_scores: &[f64], eval: &EvalTargets<'_>, idx: usize) -> ArborError {
    let y = eval.targets.at_f64(idx);
    if !y.is_finite() {
        return ArborError::InvalidFloat {
            context: "targets",
            index: idx,
            value: y,
        };
    }
    if parse_relevance_label(y).is_none() {
        return ArborError::InvalidData {
            context: "NdcgAtK::targets",
            reason: format!(
                "relevance label must be an integer in 0..={MAX_NDCG_RELEVANCE}, got {y} at index {idx}"
            ),
        };
    }
    let f = raw_scores[idx];
    if !f.is_finite() {
        return ArborError::InvalidFloat {
            context: "raw_scores",
            index: idx,
            value: f,
        };
    }
    if let Some(ws) = eval.weights {
        let w = ws.at_f64(idx);
        if !w.is_finite() || w < 0.0 {
            return ArborError::InvalidFloat {
                context: "weights",
                index: idx,
                value: w,
            };
        }
        if let Some(groups) = eval.groups {
            let mut start = 0usize;
            for &g in groups {
                let end = start + g as usize;
                if idx < end {
                    let w0 = ws.at_f64(start);
                    if canonicalize_zero(w) != canonicalize_zero(w0) {
                        return non_uniform_query_weight_error(start, idx, w0, w);
                    }
                    break;
                }
                start = end;
            }
        }
    }
    ArborError::InvalidData {
        context: "NdcgAtK::evaluate",
        reason: format!("invalid ranking row at index {idx}"),
    }
}

#[cold]
fn non_uniform_query_weight_error(
    query_start: usize,
    idx: usize,
    query_weight: f64,
    row_weight: f64,
) -> ArborError {
    ArborError::InvalidData {
        context: "NdcgAtK::weights",
        reason: format!(
            "sample weights must be uniform within each query group (query starting at row {query_start} has weight {query_weight}, but row {idx} has weight {row_weight})"
        ),
    }
}

/// Evaluates a contiguous block of query groups `groups[..]` starting at `base_row_offset`
/// using caller-provided disjoint `scratch_chunk` (`len == sum(groups)`), returning
/// `(sum_w_ndcg, sum_w)` or the earliest failing row index.
fn eval_ndcg_query_block(
    groups_block: &[u32],
    base_row_offset: usize,
    raw_scores: &[f64],
    eval: &EvalTargets<'_>,
    k_cut: usize,
    scratch_chunk: &mut [u32],
) -> core::result::Result<(f64, f64), usize> {
    let mut sum_ndcg = 0.0_f64;
    let mut sum_w = 0.0_f64;
    let mut local_offset = 0usize;

    for &g in groups_block {
        let m = g as usize;
        let start = base_row_offset + local_offset;
        let local_order = &mut scratch_chunk[local_offset..local_offset + m];
        local_offset += m;

        let mut counts = [0_u32; (MAX_NDCG_RELEVANCE as usize) + 1];
        let mut max_rel = 0_u32;
        let w0 = eval
            .weights
            .map_or(1.0, |ws| canonicalize_zero(ws.at_f64(start)));

        for j in 0..m {
            let idx = start + j;
            let Some(rel) = parse_relevance_label(eval.targets.at_f64(idx)) else {
                return Err(idx);
            };
            if !raw_scores[idx].is_finite() {
                return Err(idx);
            }
            if let Some(ws) = eval.weights {
                let w = ws.at_f64(idx);
                if !w.is_finite() || w < 0.0 || canonicalize_zero(w) != w0 {
                    return Err(idx);
                }
            }
            counts[rel as usize] += 1;
            if rel > max_rel {
                max_rel = rel;
            }
        }

        let w_q = w0;
        if w_q == 0.0 {
            continue;
        }

        let ndcg_q = if max_rel == 0 {
            1.0
        } else {
            let top = m.min(k_cut);
            let mut idcg = 0.0_f64;
            let mut rank = 0usize;
            for rel in (1_u32..=MAX_NDCG_RELEVANCE).rev() {
                let cnt = counts[rel as usize] as usize;
                if cnt == 0 {
                    continue;
                }
                let take = cnt.min(top - rank);
                let gain = ndcg_gain(rel);
                for _ in 0..take {
                    idcg += gain * ndcg_discount(rank);
                    rank += 1;
                }
                if rank == top {
                    break;
                }
            }

            for (j, slot) in local_order.iter_mut().enumerate() {
                *slot = j as u32;
            }

            let cmp = |&a: &u32, &b: &u32| {
                let sa = canonicalize_zero(raw_scores[start + a as usize]);
                let sb = canonicalize_zero(raw_scores[start + b as usize]);
                sb.total_cmp(&sa).then_with(|| a.cmp(&b))
            };
            if top < m {
                local_order.select_nth_unstable_by(top, cmp);
            }
            local_order[..top].sort_unstable_by(cmp);

            let mut dcg = 0.0_f64;
            for (r, &local_idx) in local_order[..top].iter().enumerate() {
                let rel = eval.targets.at_f64(start + local_idx as usize) as u32;
                if rel > 0 {
                    dcg += ndcg_gain(rel) * ndcg_discount(r);
                }
            }
            (dcg / idcg).clamp(0.0, 1.0)
        };

        sum_ndcg += w_q * ndcg_q;
        sum_w += w_q;
    }

    Ok((sum_ndcg, sum_w))
}

/// Cache-line-aligned per-worker query block payload for zero-allocation parallel NDCG reduction.
type NdcgWorkSlot<'a> = CacheLineAligned<Mutex<Option<(&'a [u32], usize, &'a mut [u32])>>>;

impl NdcgAtK {
    fn evaluate_into_scratch(
        &self,
        raw_scores: &[f64],
        eval: &EvalTargets<'_>,
        order_scratch: &mut [u32],
        pool: &ThreadPool,
    ) -> Result<f64> {
        const CTX: &str = "NdcgAtK::evaluate";
        let n = validate_eval_header(CTX, raw_scores, eval, 1)?;
        let groups = validate_ndcg_groups(eval, n)?;
        if order_scratch.len() < n {
            return Err(ArborError::ShapeMismatch {
                context: "NdcgAtK::order_scratch",
                expected: n,
                actual: order_scratch.len(),
            });
        }

        let k_cut = self.k.map_or(usize::MAX, |k| k as usize);
        let num_groups = groups.len();
        // Fixed block granularity depending strictly on `num_groups` (independent of thread count)
        // so `1T == NT` executes identical per-block sums and left-to-right block reduction (`0` ULPs).
        let group_block_size = if num_groups <= 128 { 1 } else { 16 };
        let num_blocks = num_groups.div_ceil(group_block_size);
        let wave_width = pool.num_threads().min(MAX_METRIC_SLOTS);

        let mut total_ndcg = 0.0_f64;
        let mut total_w = 0.0_f64;

        if n < METRIC_PARALLEL_MIN_ROWS || wave_width <= 1 || num_blocks <= 1 {
            let mut row_offset = 0usize;
            for b in 0..num_blocks {
                let g_start = b * group_block_size;
                let g_end = (g_start + group_block_size).min(num_groups);
                let g_slice = &groups[g_start..g_end];
                let block_rows: usize = g_slice.iter().map(|&g| g as usize).sum();
                let scratch_chunk = &mut order_scratch[row_offset..row_offset + block_rows];
                match eval_ndcg_query_block(
                    g_slice,
                    row_offset,
                    raw_scores,
                    eval,
                    k_cut,
                    scratch_chunk,
                ) {
                    Ok((b_ndcg, b_w)) => {
                        total_ndcg += b_ndcg;
                        total_w += b_w;
                    }
                    Err(bad_idx) => return Err(diagnose_ndcg_error(raw_scores, eval, bad_idx)),
                }
                row_offset += block_rows;
            }
        } else {
            let work_slots: [NdcgWorkSlot<'_>; MAX_METRIC_SLOTS] =
                [const { CacheLineAligned::new(Mutex::new(None)) }; MAX_METRIC_SLOTS];
            let acc_slots: [CacheLineAligned<[AtomicU64; 2]>; MAX_METRIC_SLOTS] =
                [const { CacheLineAligned::new([AtomicU64::new(0), AtomicU64::new(0)]) };
                    MAX_METRIC_SLOTS];

            let mut rest_scratch = &mut order_scratch[..n];
            let mut row_offset = 0usize;
            let mut wave_start = 0usize;

            while wave_start < num_blocks {
                let wave_len = (num_blocks - wave_start).min(wave_width);
                for (tid, slot) in work_slots.iter().take(wave_len).enumerate() {
                    let b = wave_start + tid;
                    let g_start = b * group_block_size;
                    let g_end = (g_start + group_block_size).min(num_groups);
                    let g_slice = &groups[g_start..g_end];
                    let block_rows: usize = g_slice.iter().map(|&g| g as usize).sum();
                    let (head, tail) = rest_scratch.split_at_mut(block_rows);
                    *slot.lock().unwrap_or_else(|e| e.into_inner()) =
                        Some((g_slice, row_offset, head));
                    row_offset += block_rows;
                    rest_scratch = tail;
                }

                let first_err = AtomicUsize::new(usize::MAX);
                pool.broadcast(|tid, _| {
                    if tid < wave_len
                        && let Some((g_slice, base_off, scratch_chunk)) = work_slots[tid]
                            .lock()
                            .unwrap_or_else(|e| e.into_inner())
                            .take()
                    {
                        match eval_ndcg_query_block(
                            g_slice,
                            base_off,
                            raw_scores,
                            eval,
                            k_cut,
                            scratch_chunk,
                        ) {
                            Ok((b_ndcg, b_w)) => {
                                acc_slots[tid][0].store(b_ndcg.to_bits(), Ordering::Relaxed);
                                acc_slots[tid][1].store(b_w.to_bits(), Ordering::Relaxed);
                            }
                            Err(bad_idx) => {
                                first_err.fetch_min(bad_idx, Ordering::Relaxed);
                            }
                        }
                    }
                });

                let err_idx = first_err.load(Ordering::Relaxed);
                if err_idx != usize::MAX {
                    return Err(diagnose_ndcg_error(raw_scores, eval, err_idx));
                }

                for slot in acc_slots.iter().take(wave_len) {
                    total_ndcg += f64::from_bits(slot[0].load(Ordering::Relaxed));
                    total_w += f64::from_bits(slot[1].load(Ordering::Relaxed));
                }

                wave_start += wave_len;
            }
        }

        check_positive_weight_sum(total_w)?;
        let val = total_ndcg / total_w;
        if !val.is_finite() {
            return Err(ArborError::InvalidData {
                context: CTX,
                reason: format!("computed NDCG is non-finite: {val}"),
            });
        }
        Ok(val.clamp(0.0, 1.0))
    }
}

impl Metric for NdcgAtK {
    #[inline]
    fn name(&self) -> &'static str {
        "ndcg"
    }

    #[inline]
    fn higher_is_better(&self) -> bool {
        true
    }

    fn validate_targets(&self, eval: &EvalTargets<'_>, n_rows: usize) -> Result<()> {
        validate_target_slice_header("NdcgAtK::targets", eval, n_rows)?;
        let groups = validate_ndcg_groups(eval, n_rows)?;

        let mut row_offset = 0usize;
        let mut sum_query_w = 0.0_f64;
        for &g in groups {
            let m = g as usize;
            let w0 = if let Some(ws) = eval.weights {
                check_weight_f64(row_offset, ws.at_f64(row_offset))?
            } else {
                1.0
            };
            for j in 0..m {
                let idx = row_offset + j;
                let y = eval.targets.at_f64(idx);
                if !y.is_finite() {
                    return Err(ArborError::InvalidFloat {
                        context: "targets",
                        index: idx,
                        value: y,
                    });
                }
                if parse_relevance_label(y).is_none() {
                    return Err(ArborError::InvalidData {
                        context: "NdcgAtK::targets",
                        reason: format!(
                            "relevance label must be an integer in 0..={MAX_NDCG_RELEVANCE}, got {y} at index {idx}"
                        ),
                    });
                }
                if let Some(ws) = eval.weights {
                    let w = check_weight_f64(idx, ws.at_f64(idx))?;
                    if w != w0 {
                        return Err(non_uniform_query_weight_error(
                            row_offset,
                            idx,
                            ws.at_f64(row_offset),
                            ws.at_f64(idx),
                        ));
                    }
                }
            }
            sum_query_w += w0;
            row_offset += m;
        }
        check_positive_weight_sum(sum_query_w)
    }

    fn evaluate(
        &self,
        raw_scores: &[f64],
        eval: &EvalTargets<'_>,
        pool: &ThreadPool,
    ) -> Result<f64> {
        let n = validate_eval_header("NdcgAtK::evaluate", raw_scores, eval, 1)?;
        let _ = validate_ndcg_groups(eval, n)?;
        let mut scratch = vec![0_u32; n];
        self.evaluate_into_scratch(raw_scores, eval, &mut scratch, pool)
    }

    fn evaluate_with_scratch(
        &self,
        raw_scores: &[f64],
        eval: &EvalTargets<'_>,
        order_scratch: &mut [u32],
        pool: &ThreadPool,
    ) -> Result<f64> {
        self.evaluate_into_scratch(raw_scores, eval, order_scratch, pool)
    }
}

// ============================================================================
// v0.3 Metrics: GammaDeviance, MultiRmse, MultiPinball, NormalNll
// ============================================================================

/// Weighted normalized Gamma unit deviance (`"gamma_deviance"`, lower is better) for strictly
/// positive targets `y_i > 0.0` and log-link raw margins.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct GammaDeviance;

impl Metric for GammaDeviance {
    #[inline]
    fn name(&self) -> &'static str {
        "gamma_deviance"
    }

    fn validate_targets(&self, eval: &EvalTargets<'_>, n_rows: usize) -> Result<()> {
        reject_metric_groups(eval, self.name())?;
        validate_target_slice_header("GammaDeviance::targets", eval, n_rows)?;
        validate_strictly_positive_targets_slice(eval.targets, n_rows, "GammaDeviance::targets")?;
        validate_optional_weights_positive_sum(eval.weights)
    }

    fn evaluate(
        &self,
        raw_scores: &[f64],
        eval: &EvalTargets<'_>,
        pool: &ThreadPool,
    ) -> Result<f64> {
        const CTX: &str = "GammaDeviance::evaluate";
        reject_metric_groups(eval, self.name())?;
        let n = validate_eval_header(CTX, raw_scores, eval, 1)?;
        let backend = MathBackend::Auto.resolve()?;

        let (sum_loss, sum_w) = metric_wave_reduce_2(
            n,
            METRIC_BLOCK_SIZE,
            METRIC_PARALLEL_MIN_ROWS,
            pool,
            |start, end| {
                let mut exp_neg_tile = [0.0_f64; MATH_TILE_LEN];
                let mut y_tile = [1.0_f64; MATH_TILE_LEN];
                let mut ln_y_tile = [0.0_f64; MATH_TILE_LEN];
                let mut b_loss = 0.0_f64;
                let mut b_w = 0.0_f64;
                let mut tile_start = start;
                while tile_start < end {
                    let m = (end - tile_start).min(MATH_TILE_LEN);
                    let tile_scores = &raw_scores[tile_start..tile_start + m];
                    let _ = exp_clamped_scaled_f64_into(
                        tile_scores,
                        -GAMMA_SCORE_CLAMP,
                        GAMMA_SCORE_CLAMP,
                        -1.0,
                        &mut exp_neg_tile[..m],
                        backend,
                    );
                    for (j, y_slot) in y_tile.iter_mut().enumerate().take(m) {
                        let y = eval.targets.at_f64(tile_start + j);
                        *y_slot = if y.is_finite() && y > 0.0 { y } else { 1.0 };
                    }
                    let _ = ln_f64_into_with_backend(&y_tile[..m], &mut ln_y_tile[..m], backend);
                    for (j, &f) in tile_scores.iter().enumerate() {
                        let i = tile_start + j;
                        let y = eval.targets.at_f64(i);
                        if !ScalarTargetDomain::StrictlyPositive.accepts(y) || !f.is_finite() {
                            return Err(i);
                        }
                        let w = match eval.weights {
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
                            let f_c = f.clamp(-GAMMA_SCORE_CLAMP, GAMMA_SCORE_CLAMP);
                            b_loss += w * gamma_deviance_from_ln_exp(
                                y,
                                f_c,
                                ln_y_tile[j],
                                exp_neg_tile[j],
                            );
                            b_w += w;
                        }
                    }
                    tile_start += m;
                }
                Ok((b_loss, b_w))
            },
            |bad_idx| {
                diagnose_scalar_eval_error(
                    CTX,
                    raw_scores,
                    eval,
                    bad_idx,
                    ScalarTargetDomain::StrictlyPositive,
                )
            },
        )?;

        check_positive_weight_sum(sum_w)?;
        let val = sum_loss / sum_w;
        if !val.is_finite() {
            return Err(ArborError::InvalidData {
                context: CTX,
                reason: format!("computed metric value is non-finite: {val}"),
            });
        }
        Ok(val)
    }
}

/// Weighted multi-target root mean squared error (`"multi_rmse"`, lower is better) for
/// `num_targets >= 2` contiguous row-major targets and predictions.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct MultiRmse {
    num_targets: usize,
}

impl MultiRmse {
    /// Constructs a validated [`MultiRmse`] metric requiring `num_targets >= 2`.
    pub fn new(num_targets: usize) -> Result<Self> {
        if num_targets < 2 {
            return Err(ArborError::InvalidConfig {
                field: "num_targets",
                reason: format!("must be >= 2 for MultiRmse, got {num_targets}"),
            });
        }
        Ok(Self { num_targets })
    }

    /// Returns the number of target columns `K`.
    #[inline]
    pub const fn num_targets(&self) -> usize {
        self.num_targets
    }
}

impl Metric for MultiRmse {
    #[inline]
    fn name(&self) -> &'static str {
        "multi_rmse"
    }

    #[inline]
    fn num_outputs(&self) -> usize {
        self.num_targets
    }

    #[inline]
    fn target_cols(&self) -> usize {
        self.num_targets
    }

    fn validate_targets(&self, eval: &EvalTargets<'_>, n_rows: usize) -> Result<()> {
        reject_metric_groups(eval, self.name())?;
        validate_multi_rmse_targets_slice(eval.targets, n_rows, self.num_targets)?;
        if let Some(ws) = eval.weights {
            if ws.len() != n_rows {
                return Err(ArborError::ShapeMismatch {
                    context: "weights",
                    expected: n_rows,
                    actual: ws.len(),
                });
            }
            validate_optional_weights_positive_sum(Some(ws))?;
        }
        Ok(())
    }

    fn evaluate(
        &self,
        raw_scores: &[f64],
        eval: &EvalTargets<'_>,
        pool: &ThreadPool,
    ) -> Result<f64> {
        const CTX: &str = "MultiRmse::evaluate";
        reject_metric_groups(eval, self.name())?;
        let k_total = self.num_targets;
        if eval.targets.is_empty() || !eval.targets.len().is_multiple_of(k_total) {
            return Err(ArborError::InvalidData {
                context: CTX,
                reason: format!(
                    "targets length ({}) must be a non-zero multiple of num_targets ({k_total})",
                    eval.targets.len()
                ),
            });
        }
        let n_rows = eval.targets.len() / k_total;
        check_slice_shape(CTX, raw_scores.len(), n_rows, k_total)?;
        if let Some(ws) = eval.weights
            && ws.len() != n_rows
        {
            return Err(ArborError::ShapeMismatch {
                context: "weights",
                expected: n_rows,
                actual: ws.len(),
            });
        }

        let (sum_sq, sum_w) = metric_wave_reduce_2(
            n_rows,
            METRIC_BLOCK_SIZE,
            METRIC_PARALLEL_MIN_ROWS,
            pool,
            |start, end| {
                let mut b_sq = 0.0_f64;
                let mut b_w = 0.0_f64;
                for i in start..end {
                    let w = match eval.weights {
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
                    let mut row_sq = 0.0_f64;
                    for k in 0..k_total {
                        let y = eval.targets.at_f64(base + k);
                        let f = raw_scores[base + k];
                        if !y.is_finite() || !f.is_finite() {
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
                Ok((b_sq, b_w))
            },
            |bad_row| {
                let base = bad_row * k_total;
                for k in 0..k_total {
                    let y = eval.targets.at_f64(base + k);
                    if !y.is_finite() {
                        return ArborError::InvalidFloat {
                            context: "targets",
                            index: base + k,
                            value: y,
                        };
                    }
                    let f = raw_scores[base + k];
                    if !f.is_finite() {
                        return ArborError::InvalidFloat {
                            context: "raw_scores",
                            index: base + k,
                            value: f,
                        };
                    }
                }
                let w = eval.weights.map_or(1.0, |ws| ws.at_f64(bad_row));
                ArborError::InvalidFloat {
                    context: "weights",
                    index: bad_row,
                    value: w,
                }
            },
        )?;

        check_positive_weight_sum(sum_w)?;
        let mean_sq = sum_sq / ((k_total as f64) * sum_w);
        if !mean_sq.is_finite() {
            return Err(ArborError::InvalidData {
                context: CTX,
                reason: format!("computed MultiRmse MSE is non-finite: {mean_sq}"),
            });
        }
        Ok(mean_sq.sqrt())
    }
}

/// Weighted mean multi-quantile pinball loss (`"multi_pinball"`, lower is better) across
/// strictly ascending `alphas` in `(0.0, 1.0)` for 1D targets and `K`-output raw margins.
#[derive(Clone, Debug, PartialEq)]
pub struct MultiPinball {
    alphas: Vec<f64>,
}

impl MultiPinball {
    /// Constructs a validated [`MultiPinball`] metric for strictly ascending `alphas` in `(0, 1)`.
    pub fn new(alphas: Vec<f64>) -> Result<Self> {
        validate_multi_quantile_alphas(&alphas)?;
        Ok(Self { alphas })
    }

    /// Returns the strictly ascending target quantiles.
    #[inline]
    pub fn alphas(&self) -> &[f64] {
        &self.alphas
    }
}

impl Metric for MultiPinball {
    #[inline]
    fn name(&self) -> &'static str {
        "multi_pinball"
    }

    #[inline]
    fn num_outputs(&self) -> usize {
        self.alphas.len()
    }

    fn validate_targets(&self, eval: &EvalTargets<'_>, n_rows: usize) -> Result<()> {
        validate_finite_regression_targets("MultiPinball::targets", self.name(), eval, n_rows)
    }

    fn evaluate(
        &self,
        raw_scores: &[f64],
        eval: &EvalTargets<'_>,
        pool: &ThreadPool,
    ) -> Result<f64> {
        const CTX: &str = "MultiPinball::evaluate";
        reject_metric_groups(eval, self.name())?;
        let k_total = self.alphas.len();
        let n = validate_eval_header(CTX, raw_scores, eval, k_total)?;

        let (sum_loss, sum_w) = metric_wave_reduce_2(
            n,
            METRIC_BLOCK_SIZE,
            METRIC_PARALLEL_MIN_ROWS,
            pool,
            |start, end| {
                let mut b_loss = 0.0_f64;
                let mut b_w = 0.0_f64;
                for i in start..end {
                    let y = eval.targets.at_f64(i);
                    if !y.is_finite() {
                        return Err(i);
                    }
                    let w = match eval.weights {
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
                    for (k, &alpha) in self.alphas.iter().enumerate() {
                        let f = raw_scores[base + k];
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
                Ok((b_loss, b_w))
            },
            |bad_row| {
                let y = eval.targets.at_f64(bad_row);
                if !y.is_finite() {
                    return ArborError::InvalidFloat {
                        context: "targets",
                        index: bad_row,
                        value: y,
                    };
                }
                let base = bad_row * k_total;
                for k in 0..k_total {
                    let f = raw_scores[base + k];
                    if !f.is_finite() {
                        return ArborError::InvalidFloat {
                            context: "raw_scores",
                            index: base + k,
                            value: f,
                        };
                    }
                }
                let w = eval.weights.map_or(1.0, |ws| ws.at_f64(bad_row));
                ArborError::InvalidFloat {
                    context: "weights",
                    index: bad_row,
                    value: w,
                }
            },
        )?;

        check_positive_weight_sum(sum_w)?;
        let val = sum_loss / ((k_total as f64) * sum_w);
        if !val.is_finite() {
            return Err(ArborError::InvalidData {
                context: CTX,
                reason: format!("computed MultiPinball loss is non-finite: {val}"),
            });
        }
        Ok(val)
    }
}

/// Weighted mean heteroscedastic Gaussian negative log-likelihood (`"normal_nll"`, lower is
/// better) evaluated directly on 2-output `[mu, log_sigma]` raw margins with `log_sigma` clamped
/// to `[-15.0, 15.0]`.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct NormalNll;

impl Metric for NormalNll {
    #[inline]
    fn name(&self) -> &'static str {
        "normal_nll"
    }

    #[inline]
    fn num_outputs(&self) -> usize {
        2
    }

    fn validate_targets(&self, eval: &EvalTargets<'_>, n_rows: usize) -> Result<()> {
        validate_finite_regression_targets("NormalNll::targets", self.name(), eval, n_rows)
    }

    fn evaluate(
        &self,
        raw_scores: &[f64],
        eval: &EvalTargets<'_>,
        pool: &ThreadPool,
    ) -> Result<f64> {
        const CTX: &str = "NormalNll::evaluate";
        reject_metric_groups(eval, self.name())?;
        let n = validate_eval_header(CTX, raw_scores, eval, 2)?;
        let backend = MathBackend::Auto.resolve()?;

        let (sum_loss, sum_w) = metric_wave_reduce_2(
            n,
            METRIC_BLOCK_SIZE,
            METRIC_PARALLEL_MIN_ROWS,
            pool,
            |start, end| {
                let mut ls_tile = [0.0_f64; MATH_TILE_LEN];
                let mut inv_sigma_tile = [0.0_f64; MATH_TILE_LEN];
                let mut b_loss = 0.0_f64;
                let mut b_w = 0.0_f64;
                let mut tile_start = start;
                while tile_start < end {
                    let m = (end - tile_start).min(MATH_TILE_LEN);
                    for (j, ls_slot) in ls_tile.iter_mut().enumerate().take(m) {
                        *ls_slot = raw_scores[2 * (tile_start + j) + 1];
                    }
                    let _ = exp_clamped_scaled_f64_into(
                        &ls_tile[..m],
                        NORMAL_NLL_LOG_SIGMA_MIN,
                        NORMAL_NLL_LOG_SIGMA_MAX,
                        -1.0,
                        &mut inv_sigma_tile[..m],
                        backend,
                    );
                    for j in 0..m {
                        let i = tile_start + j;
                        let y = eval.targets.at_f64(i);
                        let mu = raw_scores[2 * i];
                        let ls = ls_tile[j];
                        if !y.is_finite() || !mu.is_finite() || !ls.is_finite() {
                            return Err(i);
                        }
                        let w = match eval.weights {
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
                Ok((b_loss, b_w))
            },
            |bad_row| {
                let y = eval.targets.at_f64(bad_row);
                if !y.is_finite() {
                    return ArborError::InvalidFloat {
                        context: "targets",
                        index: bad_row,
                        value: y,
                    };
                }
                let mu = raw_scores[2 * bad_row];
                if !mu.is_finite() {
                    return ArborError::InvalidFloat {
                        context: "raw_scores",
                        index: 2 * bad_row,
                        value: mu,
                    };
                }
                let ls = raw_scores[2 * bad_row + 1];
                if !ls.is_finite() {
                    return ArborError::InvalidFloat {
                        context: "raw_scores",
                        index: 2 * bad_row + 1,
                        value: ls,
                    };
                }
                let w = eval.weights.map_or(1.0, |ws| ws.at_f64(bad_row));
                ArborError::InvalidFloat {
                    context: "weights",
                    index: bad_row,
                    value: w,
                }
            },
        )?;

        check_positive_weight_sum(sum_w)?;
        let val = sum_loss / sum_w;
        if !val.is_finite() {
            return Err(ArborError::InvalidData {
                context: CTX,
                reason: format!("computed NormalNll loss is non-finite: {val}"),
            });
        }
        Ok(val)
    }
}

// ============================================================================
// BuiltinMetric Static-Dispatch Enum
// ============================================================================

/// Zero-allocation static-dispatch enum over all 17 built-in [`Metric`] implementations.
#[derive(Clone, Debug, PartialEq)]
pub enum BuiltinMetric {
    /// Root mean squared error (`"rmse"`).
    Rmse(Rmse),
    /// Mean absolute error (`"l1"`).
    Mae(Mae),
    /// Mean absolute percentage error (`"mape"`).
    Mape(Mape),
    /// Piecewise quadratic-linear Huber loss (`"huber"`).
    HuberLoss(HuberLoss),
    /// Quantile pinball loss (`"quantile"`).
    QuantileLoss(QuantileLoss),
    /// Normalized Poisson deviance (`"poisson_deviance"`).
    PoissonDeviance(PoissonDeviance),
    /// Normalized Tweedie deviance (`"tweedie_deviance"`).
    TweedieDeviance(TweedieDeviance),
    /// Normalized Gamma deviance (`"gamma_deviance"`).
    GammaDeviance(GammaDeviance),
    /// Binary logistic cross-entropy loss (`"binary_logloss"`).
    BinaryLogLoss(BinaryLogLoss),
    /// Weighted ROC-AUC (`"auc"`).
    BinaryAuc(BinaryAuc),
    /// Multiclass softmax cross-entropy loss (`"multi_logloss"`).
    MulticlassLogLoss(MulticlassLogLoss),
    /// Multiclass one-vs-all binary logistic cross-entropy loss (`"multiclass_ova"`).
    MulticlassOvaLogLoss(MulticlassOvaLogLoss),
    /// Multiclass classification error rate (`"multi_error"`).
    MulticlassError(MulticlassError),
    /// Multi-target root mean squared error (`"multi_rmse"`).
    MultiRmse(MultiRmse),
    /// Mean multi-quantile pinball loss (`"multi_pinball"`).
    MultiPinball(MultiPinball),
    /// Heteroscedastic Gaussian negative log-likelihood (`"normal_nll"`).
    NormalNll(NormalNll),
    /// Ranking NDCG@K (`"ndcg"`).
    NdcgAtK(NdcgAtK),
}

impl BuiltinMetric {
    /// Returns the canonical default evaluation metric matching a validated [`ObjectiveSpec`].
    pub fn default_for_objective(spec: &ObjectiveSpec) -> Result<Self> {
        spec.validate()?;
        match spec {
            ObjectiveSpec::L2 => Ok(Self::Rmse(Rmse)),
            ObjectiveSpec::L1 => Ok(Self::Mae(Mae)),
            ObjectiveSpec::Mape => Ok(Self::Mape(Mape)),
            ObjectiveSpec::Huber { delta } => Ok(Self::HuberLoss(HuberLoss::new(*delta)?)),
            ObjectiveSpec::Quantile { alpha } => Ok(Self::QuantileLoss(QuantileLoss::new(*alpha)?)),
            ObjectiveSpec::Poisson { .. } => Ok(Self::PoissonDeviance(PoissonDeviance)),
            ObjectiveSpec::Tweedie { variance_power } => Ok(Self::TweedieDeviance(
                TweedieDeviance::new(*variance_power)?,
            )),
            ObjectiveSpec::Gamma => Ok(Self::GammaDeviance(GammaDeviance)),
            ObjectiveSpec::BinaryLogLoss => Ok(Self::BinaryLogLoss(BinaryLogLoss)),
            ObjectiveSpec::MulticlassSoftmax { num_classes } => Ok(Self::MulticlassLogLoss(
                MulticlassLogLoss::new(*num_classes as usize)?,
            )),
            ObjectiveSpec::MulticlassOva { num_classes } => Ok(Self::MulticlassOvaLogLoss(
                MulticlassOvaLogLoss::new(*num_classes as usize)?,
            )),
            ObjectiveSpec::MultiRMSE { num_targets } => {
                Ok(Self::MultiRmse(MultiRmse::new(*num_targets)?))
            }
            ObjectiveSpec::MultiQuantile { alphas } => {
                Ok(Self::MultiPinball(MultiPinball::new(alphas.clone())?))
            }
            ObjectiveSpec::NormalNLL => Ok(Self::NormalNll(NormalNll)),
            ObjectiveSpec::LambdaRank { ndcg_truncation } => {
                Ok(Self::NdcgAtK(NdcgAtK::new(Some(*ndcg_truncation))?))
            }
            ObjectiveSpec::XeNdcg { ndcg_truncation } => {
                Ok(Self::NdcgAtK(NdcgAtK::new(*ndcg_truncation)?))
            }
        }
    }
}

impl Metric for BuiltinMetric {
    #[inline]
    fn name(&self) -> &'static str {
        match self {
            Self::Rmse(m) => m.name(),
            Self::Mae(m) => m.name(),
            Self::Mape(m) => m.name(),
            Self::HuberLoss(m) => m.name(),
            Self::QuantileLoss(m) => m.name(),
            Self::PoissonDeviance(m) => m.name(),
            Self::TweedieDeviance(m) => m.name(),
            Self::GammaDeviance(m) => m.name(),
            Self::BinaryLogLoss(m) => m.name(),
            Self::BinaryAuc(m) => m.name(),
            Self::MulticlassLogLoss(m) => m.name(),
            Self::MulticlassOvaLogLoss(m) => m.name(),
            Self::MulticlassError(m) => m.name(),
            Self::MultiRmse(m) => m.name(),
            Self::MultiPinball(m) => m.name(),
            Self::NormalNll(m) => m.name(),
            Self::NdcgAtK(m) => m.name(),
        }
    }

    #[inline]
    fn higher_is_better(&self) -> bool {
        match self {
            Self::Rmse(m) => m.higher_is_better(),
            Self::Mae(m) => m.higher_is_better(),
            Self::Mape(m) => m.higher_is_better(),
            Self::HuberLoss(m) => m.higher_is_better(),
            Self::QuantileLoss(m) => m.higher_is_better(),
            Self::PoissonDeviance(m) => m.higher_is_better(),
            Self::TweedieDeviance(m) => m.higher_is_better(),
            Self::GammaDeviance(m) => m.higher_is_better(),
            Self::BinaryLogLoss(m) => m.higher_is_better(),
            Self::BinaryAuc(m) => m.higher_is_better(),
            Self::MulticlassLogLoss(m) => m.higher_is_better(),
            Self::MulticlassOvaLogLoss(m) => m.higher_is_better(),
            Self::MulticlassError(m) => m.higher_is_better(),
            Self::MultiRmse(m) => m.higher_is_better(),
            Self::MultiPinball(m) => m.higher_is_better(),
            Self::NormalNll(m) => m.higher_is_better(),
            Self::NdcgAtK(m) => m.higher_is_better(),
        }
    }

    #[inline]
    fn num_outputs(&self) -> usize {
        match self {
            Self::Rmse(m) => m.num_outputs(),
            Self::Mae(m) => m.num_outputs(),
            Self::Mape(m) => m.num_outputs(),
            Self::HuberLoss(m) => m.num_outputs(),
            Self::QuantileLoss(m) => m.num_outputs(),
            Self::PoissonDeviance(m) => m.num_outputs(),
            Self::TweedieDeviance(m) => m.num_outputs(),
            Self::GammaDeviance(m) => m.num_outputs(),
            Self::BinaryLogLoss(m) => m.num_outputs(),
            Self::BinaryAuc(m) => m.num_outputs(),
            Self::MulticlassLogLoss(m) => m.num_outputs(),
            Self::MulticlassOvaLogLoss(m) => m.num_outputs(),
            Self::MulticlassError(m) => m.num_outputs(),
            Self::MultiRmse(m) => m.num_outputs(),
            Self::MultiPinball(m) => m.num_outputs(),
            Self::NormalNll(m) => m.num_outputs(),
            Self::NdcgAtK(m) => m.num_outputs(),
        }
    }

    #[inline]
    fn target_cols(&self) -> usize {
        match self {
            Self::MultiRmse(m) => m.target_cols(),
            _ => 1,
        }
    }

    #[inline]
    fn validate_targets(&self, eval: &EvalTargets<'_>, n_rows: usize) -> Result<()> {
        match self {
            Self::Rmse(m) => m.validate_targets(eval, n_rows),
            Self::Mae(m) => m.validate_targets(eval, n_rows),
            Self::Mape(m) => m.validate_targets(eval, n_rows),
            Self::HuberLoss(m) => m.validate_targets(eval, n_rows),
            Self::QuantileLoss(m) => m.validate_targets(eval, n_rows),
            Self::PoissonDeviance(m) => m.validate_targets(eval, n_rows),
            Self::TweedieDeviance(m) => m.validate_targets(eval, n_rows),
            Self::GammaDeviance(m) => m.validate_targets(eval, n_rows),
            Self::BinaryLogLoss(m) => m.validate_targets(eval, n_rows),
            Self::BinaryAuc(m) => m.validate_targets(eval, n_rows),
            Self::MulticlassLogLoss(m) => m.validate_targets(eval, n_rows),
            Self::MulticlassOvaLogLoss(m) => m.validate_targets(eval, n_rows),
            Self::MulticlassError(m) => m.validate_targets(eval, n_rows),
            Self::MultiRmse(m) => m.validate_targets(eval, n_rows),
            Self::MultiPinball(m) => m.validate_targets(eval, n_rows),
            Self::NormalNll(m) => m.validate_targets(eval, n_rows),
            Self::NdcgAtK(m) => m.validate_targets(eval, n_rows),
        }
    }

    #[inline]
    fn evaluate(
        &self,
        raw_scores: &[f64],
        eval: &EvalTargets<'_>,
        pool: &ThreadPool,
    ) -> Result<f64> {
        match self {
            Self::Rmse(m) => m.evaluate(raw_scores, eval, pool),
            Self::Mae(m) => m.evaluate(raw_scores, eval, pool),
            Self::Mape(m) => m.evaluate(raw_scores, eval, pool),
            Self::HuberLoss(m) => m.evaluate(raw_scores, eval, pool),
            Self::QuantileLoss(m) => m.evaluate(raw_scores, eval, pool),
            Self::PoissonDeviance(m) => m.evaluate(raw_scores, eval, pool),
            Self::TweedieDeviance(m) => m.evaluate(raw_scores, eval, pool),
            Self::GammaDeviance(m) => m.evaluate(raw_scores, eval, pool),
            Self::BinaryLogLoss(m) => m.evaluate(raw_scores, eval, pool),
            Self::BinaryAuc(m) => m.evaluate(raw_scores, eval, pool),
            Self::MulticlassLogLoss(m) => m.evaluate(raw_scores, eval, pool),
            Self::MulticlassOvaLogLoss(m) => m.evaluate(raw_scores, eval, pool),
            Self::MulticlassError(m) => m.evaluate(raw_scores, eval, pool),
            Self::MultiRmse(m) => m.evaluate(raw_scores, eval, pool),
            Self::MultiPinball(m) => m.evaluate(raw_scores, eval, pool),
            Self::NormalNll(m) => m.evaluate(raw_scores, eval, pool),
            Self::NdcgAtK(m) => m.evaluate(raw_scores, eval, pool),
        }
    }

    #[inline]
    fn evaluate_with_scratch(
        &self,
        raw_scores: &[f64],
        eval: &EvalTargets<'_>,
        order_scratch: &mut [u32],
        pool: &ThreadPool,
    ) -> Result<f64> {
        match self {
            Self::Rmse(m) => m.evaluate_with_scratch(raw_scores, eval, order_scratch, pool),
            Self::Mae(m) => m.evaluate_with_scratch(raw_scores, eval, order_scratch, pool),
            Self::Mape(m) => m.evaluate_with_scratch(raw_scores, eval, order_scratch, pool),
            Self::HuberLoss(m) => m.evaluate_with_scratch(raw_scores, eval, order_scratch, pool),
            Self::QuantileLoss(m) => m.evaluate_with_scratch(raw_scores, eval, order_scratch, pool),
            Self::PoissonDeviance(m) => {
                m.evaluate_with_scratch(raw_scores, eval, order_scratch, pool)
            }
            Self::TweedieDeviance(m) => {
                m.evaluate_with_scratch(raw_scores, eval, order_scratch, pool)
            }
            Self::GammaDeviance(m) => {
                m.evaluate_with_scratch(raw_scores, eval, order_scratch, pool)
            }
            Self::BinaryLogLoss(m) => {
                m.evaluate_with_scratch(raw_scores, eval, order_scratch, pool)
            }
            Self::BinaryAuc(m) => m.evaluate_with_scratch(raw_scores, eval, order_scratch, pool),
            Self::MulticlassLogLoss(m) => {
                m.evaluate_with_scratch(raw_scores, eval, order_scratch, pool)
            }
            Self::MulticlassOvaLogLoss(m) => {
                m.evaluate_with_scratch(raw_scores, eval, order_scratch, pool)
            }
            Self::MulticlassError(m) => {
                m.evaluate_with_scratch(raw_scores, eval, order_scratch, pool)
            }
            Self::MultiRmse(m) => m.evaluate_with_scratch(raw_scores, eval, order_scratch, pool),
            Self::MultiPinball(m) => m.evaluate_with_scratch(raw_scores, eval, order_scratch, pool),
            Self::NormalNll(m) => m.evaluate_with_scratch(raw_scores, eval, order_scratch, pool),
            Self::NdcgAtK(m) => m.evaluate_with_scratch(raw_scores, eval, order_scratch, pool),
        }
    }
}

// ============================================================================
// Validation Early-Stopping Tracker
// ============================================================================

/// Outcome returned by [`EarlyStoppingTracker::record`] after evaluating a validation iteration.
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum EarlyStopAction {
    /// Current iteration strictly improved the best validation score (exceeding `rtol * |best|`).
    Improved,
    /// Current iteration did not improve, still within patience (`rounds_without_improvement < patience`).
    Continue,
    /// Patience exhausted (`rounds_without_improvement >= patience`): stop immediately and roll
    /// back to `best_iteration`.
    Stop {
        /// Zero-based index of the best validation iteration observed so far.
        best_iteration: usize,
        /// Best validation score observed at `best_iteration`.
        best_score: f64,
    },
}

/// Validation early-stopping tracker with optional relative improvement threshold (`rtol >= 0.0`).
#[derive(Clone, Debug)]
pub struct EarlyStoppingTracker {
    patience: u32,
    higher_is_better: bool,
    rtol: f64,
    best_iteration: Option<usize>,
    best_score: f64,
    rounds_without_improvement: u32,
}

impl EarlyStoppingTracker {
    /// Creates a new [`EarlyStoppingTracker`] with `rtol = 0.0`, requiring
    /// `early_stopping_rounds >= 1`.
    ///
    /// # Errors
    ///
    /// Returns [`ArborError::InvalidConfig`] when `early_stopping_rounds == 0`.
    pub fn new(early_stopping_rounds: u32, higher_is_better: bool) -> Result<Self> {
        Self::with_rtol(early_stopping_rounds, higher_is_better, 0.0)
    }

    /// Creates a new [`EarlyStoppingTracker`] with an explicit relative improvement tolerance
    /// `rtol >= 0.0` (finite).
    ///
    /// For minimization, a new score improves only when `score < best - rtol * best.abs()`.
    /// For maximization, a new score improves only when `score > best + rtol * best.abs()`.
    ///
    /// # Errors
    ///
    /// Returns [`ArborError::InvalidConfig`] when `early_stopping_rounds == 0`, or when `rtol`
    /// is negative or non-finite.
    pub fn with_rtol(
        early_stopping_rounds: u32,
        higher_is_better: bool,
        rtol: f64,
    ) -> Result<Self> {
        if early_stopping_rounds == 0 {
            return Err(ArborError::InvalidConfig {
                field: "early_stopping_rounds",
                reason: "must be >= 1, got 0".to_string(),
            });
        }
        if !rtol.is_finite() || rtol < 0.0 {
            return Err(ArborError::InvalidConfig {
                field: "rtol",
                reason: format!("must be finite and >= 0.0, got {rtol}"),
            });
        }
        Ok(Self {
            patience: early_stopping_rounds,
            higher_is_better,
            rtol: canonicalize_zero(rtol),
            best_iteration: None,
            best_score: if higher_is_better {
                f64::NEG_INFINITY
            } else {
                f64::INFINITY
            },
            rounds_without_improvement: 0,
        })
    }

    #[inline]
    fn is_improvement(&self, score: f64) -> bool {
        let best = self.best_score;
        if self.rtol == 0.0 {
            return if self.higher_is_better {
                score > best
            } else {
                score < best
            };
        }

        let delta = self.rtol * best.abs();
        if self.higher_is_better {
            if delta.is_finite() {
                score > best + delta
            } else if best < 0.0 {
                // `best + rtol * |best| = (rtol - 1) * (-best)` stays finite when `rtol` is near 2.
                score > (self.rtol - 1.0) * (-best)
            } else {
                false
            }
        } else if delta.is_finite() {
            score < best - delta
        } else if best > 0.0 {
            // `best - rtol * |best| = (1 - rtol) * best` stays finite when `rtol` is near 2.
            score < (1.0 - self.rtol) * best
        } else {
            false
        }
    }

    /// Records the validation `score` observed at zero-based `iteration`.
    ///
    /// Rejects non-finite (`NaN` / `±inf`) scores with [`ArborError::InvalidFloat`] without
    /// mutating tracker state.
    pub fn record(&mut self, iteration: usize, score: f64) -> Result<EarlyStopAction> {
        if !score.is_finite() {
            return Err(ArborError::InvalidFloat {
                context: "EarlyStoppingTracker::score",
                index: iteration,
                value: score,
            });
        }

        let Some(best_iter) = self.best_iteration else {
            self.best_iteration = Some(iteration);
            self.best_score = score;
            self.rounds_without_improvement = 0;
            return Ok(EarlyStopAction::Improved);
        };

        if self.is_improvement(score) {
            self.best_iteration = Some(iteration);
            self.best_score = score;
            self.rounds_without_improvement = 0;
            Ok(EarlyStopAction::Improved)
        } else {
            self.rounds_without_improvement = self.rounds_without_improvement.saturating_add(1);
            if self.rounds_without_improvement >= self.patience {
                Ok(EarlyStopAction::Stop {
                    best_iteration: best_iter,
                    best_score: self.best_score,
                })
            } else {
                Ok(EarlyStopAction::Continue)
            }
        }
    }

    /// Returns the configured patience (`early_stopping_rounds >= 1`).
    #[inline]
    pub const fn patience(&self) -> u32 {
        self.patience
    }

    /// Returns `true` if higher metric values are better.
    #[inline]
    pub const fn higher_is_better(&self) -> bool {
        self.higher_is_better
    }

    /// Returns the configured relative improvement tolerance (`>= 0.0`).
    #[inline]
    pub const fn rtol(&self) -> f64 {
        self.rtol
    }

    /// Returns the zero-based iteration index of the best recorded score (`None` before any record).
    #[inline]
    pub const fn best_iteration(&self) -> Option<usize> {
        self.best_iteration
    }

    /// Returns the best finite validation score recorded so far (`None` before any record).
    #[inline]
    pub const fn best_score(&self) -> Option<f64> {
        if self.best_iteration.is_some() {
            Some(self.best_score)
        } else {
            None
        }
    }

    /// Returns the number of consecutive recorded iterations without strict improvement.
    #[inline]
    pub const fn rounds_without_improvement(&self) -> u32 {
        self.rounds_without_improvement
    }

    /// Returns `true` when patience has been exhausted (`rounds_without_improvement >= patience`).
    #[inline]
    pub const fn should_stop(&self) -> bool {
        self.best_iteration.is_some() && self.rounds_without_improvement >= self.patience
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use arborsum_core::rng::Xoshiro256PlusPlus;

    #[test]
    fn regression_metrics_exact_weighted_and_constant_target() {
        let preds = [1.5, 2.5, 4.0, 5.0];
        let targets = [1.0_f32, 3.0, 3.0, 5.0];
        // Errors: 0.5, -0.5, 1.0, 0.0 -> squared: 0.25, 0.25, 1.0, 0.0 -> mean = 0.375
        let m = mse(&preds, &targets, None).unwrap();
        assert!((m - 0.375).abs() < 1e-15);
        assert!((rmse(&preds, &targets, None).unwrap() - 0.375_f64.sqrt()).abs() < 1e-15);

        // Weighted: weights [2, 2, 1, 3] -> sum_w = 8, sum_sq = 0.5 + 0.5 + 1.0 + 0 = 2.0 -> mse = 0.25
        let w = [2.0_f32, 2.0, 1.0, 3.0];
        assert!((mse(&preds, &targets, Some(&w)).unwrap() - 0.25).abs() < 1e-15);
        assert!((rmse(&preds, &targets, Some(&w)).unwrap() - 0.5).abs() < 1e-15);

        // Exact predictions yield R^2 = 1.0.
        let exact = [1.0_f64, 3.0, 3.0, 5.0];
        assert!((r2_score(&exact, &targets, None).unwrap() - 1.0).abs() < 1e-15);

        // Constant target edge cases: never NaN/-inf.
        let const_y = [2.0_f32; 4];
        assert_eq!(r2_score(&[2.0; 4], &const_y, None).unwrap(), 1.0);
        assert_eq!(r2_score(&[1.0; 4], &const_y, None).unwrap(), 0.0);
    }

    #[test]
    fn classification_metrics_accuracy_and_logloss() {
        let probs = [0.2, 0.8, 0.9, 0.4];
        let targets = [0.0_f32, 1.0, 1.0, 1.0];
        assert!((accuracy(&probs, &targets, None).unwrap() - 0.75).abs() < 1e-15);
        assert!((accuracy_at_threshold(&probs, &targets, 0.35, None).unwrap() - 1.0).abs() < 1e-15);

        let ll = binary_logloss(&probs, &targets, None).unwrap();
        let expected = -((0.8_f64.ln() + 0.8_f64.ln() + 0.9_f64.ln() + 0.4_f64.ln()) / 4.0);
        assert!((ll - expected).abs() < 1e-15);

        // Boundary probabilities stay finite and raw logloss handles |f| = 50 cleanly.
        assert!(
            binary_logloss(&[0.0, 1.0], &[1.0_f32, 0.0], None)
                .unwrap()
                .is_finite()
        );
        let extreme = binary_logloss_from_raw(&[50.0, -50.0], &[1.0_f32, 0.0], None).unwrap();
        assert!((extreme - (-50.0_f64).exp()).abs() <= 1e-35);
    }

    #[test]
    fn metrics_reject_invalid_inputs() {
        assert!(matches!(
            rmse(&[1.0], &[1.0_f32, 2.0], None),
            Err(ArborError::ShapeMismatch { .. })
        ));
        assert!(matches!(
            binary_logloss(&[1.5], &[1.0_f32], None),
            Err(ArborError::InvalidFloat { .. })
        ));
        assert!(matches!(
            accuracy(&[0.5], &[2.0_f32], None),
            Err(ArborError::InvalidFloat { .. })
        ));
        assert!(matches!(
            mse(&[1.0], &[1.0_f32], Some(&[0.0_f32])),
            Err(ArborError::InvalidData { .. })
        ));
    }

    // M5-T13: Regression built-in metrics (Rmse, Mae, HuberLoss, QuantileLoss)
    #[test]
    fn m5_t13_regression_metrics_exact_weighted_zero_weight_and_extreme() {
        let pool = ThreadPool::new(1).unwrap();
        let scores = [1.5, 2.5, 4.0, 5.0, -1000.0];
        let targets = [1.0_f32, 3.0, 3.0, 5.0, 1000.0];
        // Zero weight on index 4 excludes the extreme row from weighted value while validating it.
        let weights = [2.0_f32, 2.0, 1.0, 3.0, 0.0];

        let eval_w = EvalTargets::new(&targets).with_weights(&weights);
        let eval_unw = EvalTargets::new(&targets[..4]);

        // Rmse
        assert_eq!(Rmse.name(), "rmse");
        assert!(!Rmse.higher_is_better());
        assert_eq!(Rmse.num_outputs(), 1);
        Rmse.validate_targets(&eval_w, targets.len()).unwrap();
        assert!((Rmse.evaluate(&scores, &eval_w, &pool).unwrap() - 0.5).abs() < 1e-15);
        assert!(
            (Rmse.evaluate(&scores[..4], &eval_unw, &pool).unwrap() - 0.375_f64.sqrt()).abs()
                < 1e-15
        );

        // Mae: |d| = [0.5, 0.5, 1.0, 0.0] -> unweighted mean = 0.5; weighted = (1 + 1 + 1 + 0)/8 = 0.375
        assert_eq!(Mae.name(), "l1");
        assert!(!Mae.higher_is_better());
        assert!((Mae.evaluate(&scores[..4], &eval_unw, &pool).unwrap() - 0.5).abs() < 1e-15);
        assert!((Mae.evaluate(&scores, &eval_w, &pool).unwrap() - 0.375).abs() < 1e-15);

        // HuberLoss(delta = 0.75):
        // |d| = [0.5 (quad: 0.125), 0.5 (quad: 0.125), 1.0 (lin: 0.75*(1.0 - 0.375)=0.46875), 0.0]
        // weighted = (2*0.125 + 2*0.125 + 1*0.46875 + 0) / 8 = 0.96875 / 8 = 0.12109375
        let huber = HuberLoss::new(0.75).unwrap();
        assert_eq!(huber.name(), "huber");
        assert_eq!(huber.delta(), 0.75);
        assert!(!huber.higher_is_better());
        assert!((huber.evaluate(&scores, &eval_w, &pool).unwrap() - 0.121_093_75).abs() < 1e-15);

        // QuantileLoss(alpha = 0.25):
        // r = y - f = [-0.5, +0.5, -1.0, 0.0]
        // pinball: [0.75*0.5=0.375, 0.25*0.5=0.125, 0.75*1.0=0.75, 0.0]
        // weighted = (2*0.375 + 2*0.125 + 1*0.75 + 0) / 8 = 1.75 / 8 = 0.21875
        let q25 = QuantileLoss::new(0.25).unwrap();
        assert_eq!(q25.name(), "quantile");
        assert_eq!(q25.alpha(), 0.25);
        assert!((q25.evaluate(&scores, &eval_w, &pool).unwrap() - 0.21875).abs() < 1e-15);

        // Quantile(0.5) == 0.5 * Mae exactly.
        let q50 = QuantileLoss::new(0.5).unwrap();
        let mae_w = Mae.evaluate(&scores, &eval_w, &pool).unwrap();
        assert!((q50.evaluate(&scores, &eval_w, &pool).unwrap() - 0.5 * mae_w).abs() < 1e-15);

        // Extreme ±1000 margins remain strictly finite and exact.
        let ext_scores = [1000.0, -1000.0];
        let ext_y = [0.0_f32, 0.0];
        let ext_eval = EvalTargets::new(&ext_y);
        assert!((Rmse.evaluate(&ext_scores, &ext_eval, &pool).unwrap() - 1000.0).abs() < 1e-12);
        assert!((Mae.evaluate(&ext_scores, &ext_eval, &pool).unwrap() - 1000.0).abs() < 1e-12);
        assert!(
            (huber.evaluate(&ext_scores, &ext_eval, &pool).unwrap() - 0.75 * (1000.0 - 0.375))
                .abs()
                < 1e-12
        );
        assert!(
            (q25.evaluate(&ext_scores, &ext_eval, &pool).unwrap() - 0.5 * (750.0 + 250.0)).abs()
                < 1e-12
        );

        // Invalid constructor parameters rejected.
        for bad in [0.0, -1.0, f64::NAN, f64::INFINITY] {
            assert!(matches!(
                HuberLoss::new(bad),
                Err(ArborError::InvalidConfig { field: "delta", .. })
            ));
        }
        for bad in [0.0, 1.0, -0.1, 1.1, f64::NAN, f64::INFINITY] {
            assert!(matches!(
                QuantileLoss::new(bad),
                Err(ArborError::InvalidConfig { field: "alpha", .. })
            ));
        }
    }

    // M5-T13: PoissonDeviance and TweedieDeviance
    #[test]
    fn m5_t13_glm_deviance_metrics_exact_zero_and_extreme() {
        let pool = ThreadPool::new(1).unwrap();
        let tw = TweedieDeviance::new(1.5).unwrap();
        assert_eq!(PoissonDeviance.name(), "poisson_deviance");
        assert!(!PoissonDeviance.higher_is_better());
        assert_eq!(tw.name(), "tweedie_deviance");
        assert_eq!(tw.variance_power(), 1.5);
        assert!(!tw.higher_is_better());

        // Exact fit (f_i = ln(y_i)) gives ~0.0 deviance (within ~1-2 ULP of exp(ln(y))) for both.
        let y_pos = [1.0_f32, 4.0, 9.0];
        let f_exact = [0.0_f64, 4.0_f64.ln(), 9.0_f64.ln()];
        let eval_exact = EvalTargets::new(&y_pos);
        assert!(
            PoissonDeviance
                .evaluate(&f_exact, &eval_exact, &pool)
                .unwrap()
                <= 1e-14
        );
        assert!(tw.evaluate(&f_exact, &eval_exact, &pool).unwrap() <= 1e-14);

        // Hand-worked mixed y = [0.0, 2.0, 5.0] with weights [1.0, 3.0, 0.0] and f = [0.0, 1.0, 2.0]:
        // Row 0 (y=0, f=0, mu=1): Pois d = 2 * 1 = 2.0; Tw(1.5) d = 2 * (1 / 0.5) = 4.0
        // Row 1 (y=2, f=1, mu=e):
        //   Pois d = 2 * [2*(ln(2) - 1) - (2 - e)]
        //   Tw(1.5) d = 2 * [2^0.5 / (-0.25) - 2*exp(-0.5)/(-0.5) + exp(0.5)/0.5]
        // Row 2 has w=0 -> ignored.
        let y_mix = [0.0_f32, 2.0, 5.0];
        let f_mix = [0.0_f64, 1.0, 2.0];
        let w_mix = [1.0_f32, 3.0, 0.0];
        let eval_mix = EvalTargets::new(&y_mix).with_weights(&w_mix);

        let expected_pois =
            (1.0 * 2.0 + 3.0 * (2.0 * (2.0 * (2.0_f64.ln() - 1.0) - (2.0 - 1.0_f64.exp())))) / 4.0;
        let got_pois = PoissonDeviance.evaluate(&f_mix, &eval_mix, &pool).unwrap();
        assert!((got_pois - expected_pois).abs() < 1e-14);

        let tw_r1 = 2.0
            * (2.0_f64.powf(0.5) / (-0.5 * 0.5) - 2.0 * (-0.5_f64).exp() / (-0.5)
                + (0.5_f64).exp() / 0.5);
        let expected_tw = (1.0 * 4.0 + 3.0 * tw_r1) / 4.0;
        let got_tw = tw.evaluate(&f_mix, &eval_mix, &pool).unwrap();
        assert!((got_tw - expected_tw).abs() < 1e-14);

        // All-zero targets remain finite and well-defined.
        let y_zero = [0.0_f32; 3];
        let f_zero = [0.0_f64; 3];
        assert!(
            (PoissonDeviance
                .evaluate(&f_zero, &EvalTargets::new(&y_zero), &pool)
                .unwrap()
                - 2.0)
                .abs()
                < 1e-15
        );
        assert!(
            (tw.evaluate(&f_zero, &EvalTargets::new(&y_zero), &pool)
                .unwrap()
                - 4.0)
                .abs()
                < 1e-15
        );

        // Extreme ±1000 margins are clamped cleanly and remain finite and non-negative.
        let ext_f = [1000.0, -1000.0];
        let ext_y = [0.0_f32, 3.0];
        let p_ext = PoissonDeviance
            .evaluate(&ext_f, &EvalTargets::new(&ext_y), &pool)
            .unwrap();
        let t_ext = tw
            .evaluate(&ext_f, &EvalTargets::new(&ext_y), &pool)
            .unwrap();
        assert!(p_ext.is_finite() && p_ext >= 0.0);
        assert!(t_ext.is_finite() && t_ext >= 0.0);

        // Negative targets rejected with InvalidData; invalid variance_power rejected.
        assert!(matches!(
            PoissonDeviance.validate_targets(&EvalTargets::new(&[-0.1_f32, 1.0]), 2),
            Err(ArborError::InvalidData { .. })
        ));
        assert!(matches!(
            tw.evaluate(&[0.0, 0.0], &EvalTargets::new(&[1.0_f32, -1.0]), &pool),
            Err(ArborError::InvalidData { .. })
        ));
        for bad_p in [1.0, 2.0, 0.5, 2.5, f64::NAN, f64::INFINITY] {
            assert!(matches!(
                TweedieDeviance::new(bad_p),
                Err(ArborError::InvalidConfig {
                    field: "variance_power",
                    ..
                })
            ));
        }
    }

    // M5-T13: BinaryLogLoss and BinaryAuc (exact ties, weights, zero-weight, extreme margins)
    #[test]
    fn m5_t13_binary_logloss_and_auc_ties_weighted_and_errors() {
        let pool = ThreadPool::new(1).unwrap();

        // BinaryLogLoss extreme ±1000 stability + exact equivalence with binary_logloss_from_raw.
        assert_eq!(BinaryLogLoss.name(), "binary_logloss");
        assert!(!BinaryLogLoss.higher_is_better());
        let ll_scores = [1000.0, -1000.0, 1.2, -0.7, 500.0];
        let ll_y = [1.0_f32, 0.0, 1.0, 0.0, 0.0];
        let ll_w = [1.0_f32, 2.0, 3.0, 4.0, 0.0];
        let ll_eval = EvalTargets::new(&ll_y).with_weights(&ll_w);
        let m_ll = BinaryLogLoss.evaluate(&ll_scores, &ll_eval, &pool).unwrap();
        let f_ll = binary_logloss_from_raw(&ll_scores, &ll_y, Some(&ll_w)).unwrap();
        assert!((m_ll - f_ll).abs() < 1e-15);
        assert!(m_ll.is_finite() && m_ll > 0.0);

        // Wrong-side extreme margin ±1000 produces exact ~1000.0 finite loss.
        let wrong_ll = BinaryLogLoss
            .evaluate(
                &[1000.0, -1000.0],
                &EvalTargets::new(&[0.0_f32, 1.0]),
                &pool,
            )
            .unwrap();
        assert!((wrong_ll - 1000.0).abs() < 1e-12);

        // BinaryAuc
        assert_eq!(BinaryAuc.name(), "auc");
        assert!(BinaryAuc.higher_is_better());
        let mut scratch = vec![0_u32; 8];

        // 1. Perfect separation -> 1.0 (including extreme raw margins where sigmoid saturates to 1.0!).
        let sat_scores = [60.0, 50.0, 45.0, 40.0];
        let sat_y = [1.0_f32, 1.0, 0.0, 0.0];
        let auc_perf = BinaryAuc
            .evaluate_with_scratch(&sat_scores, &EvalTargets::new(&sat_y), &mut scratch, &pool)
            .unwrap();
        assert_eq!(auc_perf, 1.0);
        assert_eq!(
            auc_perf.to_bits(),
            BinaryAuc
                .evaluate(&sat_scores, &EvalTargets::new(&sat_y), &pool)
                .unwrap()
                .to_bits()
        );

        // 2. Inverted separation -> 0.0.
        assert_eq!(
            BinaryAuc
                .evaluate_with_scratch(
                    &[-10.0, -5.0, 5.0, 10.0],
                    &EvalTargets::new(&[1.0_f32, 1.0, 0.0, 0.0]),
                    &mut scratch,
                    &pool
                )
                .unwrap(),
            0.0
        );

        // 3. All-tied margins (including -0.0 vs +0.0) -> exact 0.5 regardless of weights.
        let tied_scores = [0.0, -0.0, 0.0, -0.0];
        let tied_y = [1.0_f32, 0.0, 1.0, 0.0];
        let tied_w = [2.0_f32, 3.0, 5.0, 7.0];
        let auc_tied = BinaryAuc
            .evaluate_with_scratch(
                &tied_scores,
                &EvalTargets::new(&tied_y).with_weights(&tied_w),
                &mut scratch,
                &pool,
            )
            .unwrap();
        assert!((auc_tied - 0.5).abs() < 1e-15);

        // 4. Hand-worked partial tie with weights + embedded zero-weight outlier:
        //    scores = [2.0, 1.0, 1.0, 0.0, -1000.0], y = [1, 1, 0, 0, 1], w = [1, 2, 3, 4, 0]
        //    Active concordant area = 3*(1 + 0.5*2) + 4*3 = 18; denom = 3 * 7 = 21 => 6/7.
        let part_scores = [2.0, 1.0, 1.0, 0.0, -1000.0];
        let part_y = [1.0_f32, 1.0, 0.0, 0.0, 1.0];
        let part_w = [1.0_f32, 2.0, 3.0, 4.0, 0.0];
        let auc_part = BinaryAuc
            .evaluate_with_scratch(
                &part_scores,
                &EvalTargets::new(&part_y).with_weights(&part_w),
                &mut scratch,
                &pool,
            )
            .unwrap();
        assert!((auc_part - (6.0 / 7.0)).abs() < 1e-15);

        // 5. Error cases: single class, zero-weighted class, non-binary target, short scratch.
        assert!(matches!(
            BinaryAuc.validate_targets(&EvalTargets::new(&[1.0_f32, 1.0]), 2),
            Err(ArborError::InvalidData { .. })
        ));
        assert!(matches!(
            BinaryAuc.evaluate(
                &[0.5, -0.5],
                &EvalTargets::new(&[1.0_f32, 0.0]).with_weights(&[1.0, 0.0]),
                &pool
            ),
            Err(ArborError::InvalidData { .. })
        ));
        assert!(matches!(
            BinaryAuc.validate_targets(&EvalTargets::new(&[0.0_f32, 0.5]), 2),
            Err(ArborError::InvalidData { .. })
        ));
        let mut tiny_scratch = [0_u32; 2];
        assert!(matches!(
            BinaryAuc.evaluate_with_scratch(
                &sat_scores,
                &EvalTargets::new(&sat_y),
                &mut tiny_scratch,
                &pool
            ),
            Err(ArborError::ShapeMismatch {
                context: "BinaryAuc::order_scratch",
                expected: 4,
                actual: 2,
            })
        ));
    }

    // M5-T13: MulticlassLogLoss
    #[test]
    fn m5_t13_multiclass_logloss_exact_tail_precision_and_validation() {
        let pool = ThreadPool::new(1).unwrap();
        let mc = MulticlassLogLoss::new(3).unwrap();
        assert_eq!(mc.name(), "multi_logloss");
        assert!(!mc.higher_is_better());
        assert_eq!(mc.num_outputs(), 3);
        assert_eq!(mc.num_classes(), 3);

        // Row 0: [0, 0, 0], y=0 -> ln(3)
        // Row 1: [2, 1, 0], y=1 -> ln(e^2 + e^1 + 1) - 1
        // Row 2: [-1000, 1000, 0], y=2 -> w=0 (ignored)
        let scores = [0.0, 0.0, 0.0, 2.0, 1.0, 0.0, -1000.0, 1000.0, 0.0];
        let y = [0.0_f32, 1.0, 2.0];
        let w = [1.0_f32, 3.0, 0.0];
        let eval = EvalTargets::new(&y).with_weights(&w);
        mc.validate_targets(&eval, 3).unwrap();

        let l0 = 3.0_f64.ln();
        let l1 = (2.0_f64.exp() + 1.0_f64.exp() + 1.0).ln() - 1.0;
        let expected = (1.0 * l0 + 3.0 * l1) / 4.0;
        let got = mc.evaluate(&scores, &eval, &pool).unwrap();
        assert!((got - expected).abs() < 1e-15);

        // Extreme confident margin [1000, 950, 950] with y = 0:
        // exact loss = ln(1 + 2 * exp(-50)) ≈ 2 * exp(-50) (must NOT cancel to 0.0!).
        let tail_scores = [1000.0, 950.0, 950.0];
        let tail_got = mc
            .evaluate(&tail_scores, &EvalTargets::new(&[0.0_f32]), &pool)
            .unwrap();
        let tail_exp = (2.0 * (-50.0_f64).exp()).ln_1p();
        assert!(tail_got > 0.0);
        assert!((tail_got - tail_exp).abs() <= 4.0 * f64::EPSILON * tail_exp);

        // Extreme misclassified margin [-1000, 1000, 1000] with y = 0:
        // exact loss = ln(2) + 2000.0 (completely finite!).
        let miss_got = mc
            .evaluate(
                &[-1000.0, 1000.0, 1000.0],
                &EvalTargets::new(&[0.0_f32]),
                &pool,
            )
            .unwrap();
        assert!((miss_got - (2.0_f64.ln() + 2000.0)).abs() < 1e-12);

        // Reject invalid K, labels, and raw_scores shape.
        for bad_k in [0, 1, 2] {
            assert!(matches!(
                MulticlassLogLoss::new(bad_k),
                Err(ArborError::InvalidConfig {
                    field: "num_classes",
                    ..
                })
            ));
        }
        assert!(matches!(
            mc.validate_targets(&EvalTargets::new(&[3.0_f32]), 1),
            Err(ArborError::InvalidData { .. })
        ));
        assert!(matches!(
            mc.validate_targets(&EvalTargets::new(&[1.5_f32]), 1),
            Err(ArborError::InvalidData { .. })
        ));
        assert!(matches!(
            mc.evaluate(&[0.0, 0.0], &EvalTargets::new(&[0.0_f32]), &pool),
            Err(ArborError::ShapeMismatch {
                expected: 3,
                actual: 2,
                ..
            })
        ));
    }

    // M5-T13: NdcgAtK (exact hand-worked DCG/IDCG, tie-breaking, degenerate groups, truncation)
    #[test]
    fn m5_t13_ndcg_at_k_exact_ties_truncation_and_degenerate_groups() {
        let pool = ThreadPool::new(1).unwrap();
        let ndcg3 = NdcgAtK::new(Some(3)).unwrap();
        let ndcg_all = NdcgAtK::new(None).unwrap();
        assert_eq!(ndcg3.name(), "ndcg");
        assert!(ndcg3.higher_is_better());
        assert_eq!(ndcg3.k(), Some(3));
        assert_eq!(ndcg_all.k(), None);

        // Query 0 (m = 4): y = [3, 0, 2, 1], scores = [0.5, 0.9, 0.5, -0.5]
        //   Tie-breaking `(score DESC, local_idx ASC)`:
        //   rank 0: local 1 (score 0.9, y=0, gain=0)
        //   rank 1: local 0 (score 0.5, y=3, gain=7)  -- beats local 2 by local_idx ASC!
        //   rank 2: local 2 (score 0.5, y=2, gain=3)
        //   rank 3: local 3 (score -0.5, y=1, gain=1)
        //   DCG@3 = 0/log2(2) + 7/log2(3) + 3/log2(4)
        //   IDCG@3 = 7/log2(2) + 3/log2(3) + 1/log2(4)
        // Query 1 (m = 3): all-zero relevance y = [0, 0, 0] -> NDCG = 1.0 (no NaN!)
        // Query 2 (m = 1): 1-row positive relevance y = [2] -> NDCG = 1.0
        // Query 3 (m = 2): all-equal positive relevance y = [2, 2] -> NDCG = 1.0
        // Query 4 (m = 2): zero-weighted query (w_q = 0.0) -> skipped from average
        let y = [
            3.0_f32, 0.0, 2.0, 1.0, // q0
            0.0, 0.0, 0.0, // q1
            2.0, // q2
            2.0, 2.0, // q3
            3.0, 0.0, // q4 (w=0)
        ];
        let scores = [
            0.5, 0.9, 0.5, -0.5, // q0
            -1000.0, 0.0, 1000.0, // q1
            42.0,   // q2
            -0.0, 0.0, // q3
            -10.0, 10.0, // q4
        ];
        let groups = [4_u32, 3, 1, 2, 2];
        let weights = [
            2.0_f32, 2.0, 2.0, 2.0, // q0 (w=2)
            1.0, 1.0, 1.0, // q1 (w=1)
            1.0, // q2 (w=1)
            4.0, 4.0, // q3 (w=4)
            0.0, 0.0, // q4 (w=0)
        ];
        let eval = EvalTargets::new(&y)
            .with_groups(&groups)
            .with_weights(&weights);
        ndcg3.validate_targets(&eval, y.len()).unwrap();

        let dcg0_3 = 7.0 / 3.0_f64.log2() + 3.0 / 4.0_f64.log2();
        let idcg0_3 = 7.0 / 2.0_f64.log2() + 3.0 / 3.0_f64.log2() + 1.0 / 4.0_f64.log2();
        let q0_ndcg3 = dcg0_3 / idcg0_3;
        let expected_3 = (2.0 * q0_ndcg3 + 1.0 * 1.0 + 1.0 * 1.0 + 4.0 * 1.0) / 8.0;

        let mut scratch = vec![0_u32; y.len()];
        let got_3 = ndcg3
            .evaluate_with_scratch(&scores, &eval, &mut scratch, &pool)
            .unwrap();
        assert!((got_3 - expected_3).abs() < 1e-15);
        assert_eq!(
            got_3.to_bits(),
            ndcg3.evaluate(&scores, &eval, &pool).unwrap().to_bits()
        );

        // Full-list NDCG includes rank 3 (local 3, y=1, gain=1, discount=1/log2(5)):
        let dcg0_all = dcg0_3 + 1.0 / 5.0_f64.log2();
        let idcg0_all = idcg0_3; // 4th ideal item has y=0 -> gain 0
        let expected_all = (2.0 * (dcg0_all / idcg0_all) + 6.0) / 8.0;
        let got_all = ndcg_all
            .evaluate_with_scratch(&scores, &eval, &mut scratch, &pool)
            .unwrap();
        assert!((got_all - expected_all).abs() < 1e-15);

        // -0.0 vs +0.0 tie-breaking respects local_idx ASC (local 0 before local 1).
        let tie_z_scores = [-0.0_f64, 0.0];
        let tie_z_y = [3.0_f32, 0.0];
        let tie_z_eval = EvalTargets::new(&tie_z_y).with_groups(&[2]);
        assert_eq!(
            ndcg_all
                .evaluate(&tie_z_scores, &tie_z_eval, &pool)
                .unwrap(),
            1.0
        );

        // Validation rejections
        assert!(matches!(
            NdcgAtK::new(Some(0)),
            Err(ArborError::InvalidConfig { field: "k", .. })
        ));
        assert!(matches!(
            ndcg3.validate_targets(&EvalTargets::new(&[1.0_f32, 0.0]), 2),
            Err(ArborError::InvalidConfig {
                field: "groups",
                ..
            })
        ));
        assert!(matches!(
            ndcg3.validate_targets(&EvalTargets::new(&[1.0_f32, 0.0]).with_groups(&[]), 2),
            Err(ArborError::InvalidData { .. })
        ));
        assert!(matches!(
            ndcg3.validate_targets(&EvalTargets::new(&[1.0_f32, 0.0]).with_groups(&[2, 0]), 2),
            Err(ArborError::InvalidData { .. })
        ));
        assert!(matches!(
            ndcg3.validate_targets(&EvalTargets::new(&[1.0_f32, 0.0]).with_groups(&[3]), 2),
            Err(ArborError::ShapeMismatch {
                expected: 2,
                actual: 3,
                ..
            })
        ));
        assert!(matches!(
            ndcg3.validate_targets(&EvalTargets::new(&[31.0_f32, 0.0]).with_groups(&[2]), 2),
            Err(ArborError::InvalidData { .. })
        ));
        assert!(matches!(
            ndcg3.validate_targets(&EvalTargets::new(&[1.5_f32, 0.0]).with_groups(&[2]), 2),
            Err(ArborError::InvalidData { .. })
        ));
        assert!(matches!(
            ndcg3.validate_targets(&EvalTargets::new(&[-1.0_f32, 0.0]).with_groups(&[2]), 2),
            Err(ArborError::InvalidData { .. })
        ));
        let mut short_scratch = [0_u32; 2];
        assert!(matches!(
            ndcg3.evaluate_with_scratch(&scores, &eval, &mut short_scratch, &pool),
            Err(ArborError::ShapeMismatch {
                context: "NdcgAtK::order_scratch",
                ..
            })
        ));
        // Query with uniform zero weight yields zero total query weight -> InvalidData.
        assert!(matches!(
            ndcg3.validate_targets(
                &EvalTargets::new(&[1.0_f32, 0.0])
                    .with_groups(&[2])
                    .with_weights(&[0.0, 0.0]),
                2
            ),
            Err(ArborError::InvalidData {
                context: "weights",
                ..
            })
        ));
    }

    // F1-1C: non-uniform sample weights within a query group are rejected; uniform per-query
    // weights (differing across queries) are accepted.
    #[test]
    fn f1_1c_ndcg_rejects_non_uniform_intra_query_weights() {
        let pool1 = ThreadPool::new(1).unwrap();
        let pool4 = ThreadPool::new(if cfg!(miri) { 2 } else { 4 }).unwrap();
        let ndcg = NdcgAtK::new(Some(3)).unwrap();
        let y = [2.0_f32, 0.0, 1.0, 1.0, 0.0, 3.0];
        let scores = [0.3_f64, 0.1, 0.9, 0.2, 0.5, 0.4];
        let groups = [3_u32, 3];
        let mut scratch = [0_u32; 6];

        // Uniform within each query, different across queries -> OK and weighted accordingly.
        let w_ok = [2.0_f32, 2.0, 2.0, 1.0, 1.0, 1.0];
        let eval_ok = EvalTargets::new(&y)
            .with_groups(&groups)
            .with_weights(&w_ok);
        ndcg.validate_targets(&eval_ok, 6).unwrap();
        let weighted = ndcg
            .evaluate_with_scratch(&scores, &eval_ok, &mut scratch, &pool1)
            .unwrap();
        let q0 = ndcg
            .evaluate(
                &scores[..3],
                &EvalTargets::new(&y[..3]).with_groups(&[3]),
                &pool1,
            )
            .unwrap();
        let q1 = ndcg
            .evaluate(
                &scores[3..],
                &EvalTargets::new(&y[3..]).with_groups(&[3]),
                &pool1,
            )
            .unwrap();
        assert!((weighted - (2.0 * q0 + q1) / 3.0).abs() < 1e-15);

        // Non-uniform inside query 1 (row 4 differs from row 3) -> InvalidData everywhere.
        let w_bad = [2.0_f32, 2.0, 2.0, 1.0, 0.5, 1.0];
        let eval_bad = EvalTargets::new(&y)
            .with_groups(&groups)
            .with_weights(&w_bad);
        assert!(matches!(
            ndcg.validate_targets(&eval_bad, 6),
            Err(ArborError::InvalidData {
                context: "NdcgAtK::weights",
                ..
            })
        ));
        for pool in [&pool1, &pool4] {
            assert!(matches!(
                ndcg.evaluate(&scores, &eval_bad, pool),
                Err(ArborError::InvalidData {
                    context: "NdcgAtK::weights",
                    ..
                })
            ));
            assert!(matches!(
                ndcg.evaluate_with_scratch(&scores, &eval_bad, &mut scratch, pool),
                Err(ArborError::InvalidData {
                    context: "NdcgAtK::weights",
                    ..
                })
            ));
        }

        // Zero vs positive weight within one query is also non-uniform.
        let w_zero_mix = [0.0_f32, 1.0, 1.0, 1.0, 1.0, 1.0];
        let eval_zero_mix = EvalTargets::new(&y)
            .with_groups(&groups)
            .with_weights(&w_zero_mix);
        assert!(matches!(
            ndcg.validate_targets(&eval_zero_mix, 6),
            Err(ArborError::InvalidData {
                context: "NdcgAtK::weights",
                ..
            })
        ));
        assert!(matches!(
            ndcg.evaluate(&scores, &eval_zero_mix, &pool1),
            Err(ArborError::InvalidData {
                context: "NdcgAtK::weights",
                ..
            })
        ));
    }

    // M5-T13: Differential exact oracle checks for BinaryAuc (vs O(N^2) pairwise Mann-Whitney)
    // and NdcgAtK (vs naive full-sort DCG/IDCG), plus zero-weight NaN/empty validation across all 10.
    #[test]
    fn m5_t13_differential_oracles_and_strict_domain_validation() {
        let pool = ThreadPool::new(1).unwrap();
        let mut rng = Xoshiro256PlusPlus::from_seed(0x00A0_C0DE_0013);

        // 1. BinaryAuc vs exact O(N^2) weighted Mann-Whitney U oracle with heavy ties & ±0.0.
        let n_auc = 80usize;
        let discrete_scores = [-5.0, -1.0, -0.0, 0.0, 1.0, 5.0, 60.0];
        let auc_scores: Vec<f64> = (0..n_auc)
            .map(|_| discrete_scores[(rng.next_u64() as usize) % discrete_scores.len()])
            .collect();
        let auc_y: Vec<f32> = (0..n_auc)
            .map(|_| {
                if rng.next_u64().is_multiple_of(3) {
                    1.0
                } else {
                    0.0
                }
            })
            .collect();
        let auc_w: Vec<f32> = (0..n_auc)
            .map(|i| {
                if i.is_multiple_of(9) {
                    0.0
                } else {
                    0.25 + (rng.next_u64() % 11) as f32 * 0.5
                }
            })
            .collect();

        let mut pair_concordant = 0.0_f64;
        let mut pair_total = 0.0_f64;
        for i in 0..n_auc {
            if auc_y[i] != 1.0 || auc_w[i] == 0.0 {
                continue;
            }
            let wi = f64::from(auc_w[i]);
            for j in 0..n_auc {
                if auc_y[j] != 0.0 || auc_w[j] == 0.0 {
                    continue;
                }
                let wj = f64::from(auc_w[j]);
                let pw = wi * wj;
                pair_total += pw;
                if auc_scores[i] > auc_scores[j] {
                    pair_concordant += pw;
                } else if auc_scores[i] == auc_scores[j] {
                    pair_concordant += 0.5 * pw;
                }
            }
        }
        let oracle_auc = pair_concordant / pair_total;
        let mut scratch = vec![0_u32; n_auc];
        let got_auc = BinaryAuc
            .evaluate_with_scratch(
                &auc_scores,
                &EvalTargets::new(&auc_y).with_weights(&auc_w),
                &mut scratch,
                &pool,
            )
            .unwrap();
        assert!(
            (got_auc - oracle_auc).abs() <= 1e-14,
            "BinaryAuc={got_auc:.17e} vs oracle={oracle_auc:.17e}"
        );

        // 2. NdcgAtK (select_nth + 31-bucket IDCG) vs naive full-sort oracle across cutoffs.
        let groups = [12_u32, 1, 7, 25, 4, 15];
        let n_rank: usize = groups.iter().map(|&g| g as usize).sum();
        let rank_scores: Vec<f64> = (0..n_rank)
            .map(|_| discrete_scores[(rng.next_u64() as usize) % discrete_scores.len()])
            .collect();
        let rank_y: Vec<f32> = (0..n_rank)
            .map(|i| {
                if (13..20).contains(&i) {
                    0.0 // all-zero query (group index 2: offset 13..20)
                } else {
                    (rng.next_u64() % 6) as f32
                }
            })
            .collect();
        let rank_eval = EvalTargets::new(&rank_y).with_groups(&groups);
        let mut r_scratch = vec![0_u32; n_rank];

        for k_opt in [Some(1_u32), Some(3), Some(10), Some(100), None] {
            let metric = NdcgAtK::new(k_opt).unwrap();
            let got = metric
                .evaluate_with_scratch(&rank_scores, &rank_eval, &mut r_scratch, &pool)
                .unwrap();

            // Naive full-sort reference per query.
            let mut sum_ndcg = 0.0_f64;
            let mut start = 0usize;
            for &g in &groups {
                let m = g as usize;
                let top = k_opt.map_or(m, |k| m.min(k as usize));
                let mut ideal: Vec<u32> = (0..m).map(|j| rank_y[start + j] as u32).collect();
                ideal.sort_by(|a, b| b.cmp(a));
                let idcg: f64 = ideal[..top]
                    .iter()
                    .enumerate()
                    .map(|(r, &rel)| (((1_u64 << rel) - 1) as f64) / ((r + 2) as f64).log2())
                    .sum();
                let q_ndcg = if idcg == 0.0 {
                    1.0
                } else {
                    let mut idx: Vec<usize> = (0..m).collect();
                    idx.sort_by(|&a, &b| {
                        let sa = if rank_scores[start + a] == 0.0 {
                            0.0
                        } else {
                            rank_scores[start + a]
                        };
                        let sb = if rank_scores[start + b] == 0.0 {
                            0.0
                        } else {
                            rank_scores[start + b]
                        };
                        sb.total_cmp(&sa).then_with(|| a.cmp(&b))
                    });
                    let dcg: f64 = idx[..top]
                        .iter()
                        .enumerate()
                        .map(|(r, &loc)| {
                            let rel = rank_y[start + loc] as u32;
                            (((1_u64 << rel) - 1) as f64) / ((r + 2) as f64).log2()
                        })
                        .sum();
                    dcg / idcg
                };
                sum_ndcg += q_ndcg;
                start += m;
            }
            let expected = sum_ndcg / (groups.len() as f64);
            assert!(
                (got - expected).abs() <= 1e-15,
                "NdcgAtK({k_opt:?})={got:.17e} vs oracle={expected:.17e}"
            );
        }

        // 3. Empty targets and NaN raw_score even on zero-weight row rejected across all 10 metrics.
        let empty_eval = EvalTargets::new(&[]);
        assert!(empty_eval.is_empty());
        let all_metrics: [BuiltinMetric; 10] = [
            BuiltinMetric::Rmse(Rmse),
            BuiltinMetric::Mae(Mae),
            BuiltinMetric::HuberLoss(HuberLoss::default()),
            BuiltinMetric::QuantileLoss(QuantileLoss::default()),
            BuiltinMetric::PoissonDeviance(PoissonDeviance),
            BuiltinMetric::TweedieDeviance(TweedieDeviance::default()),
            BuiltinMetric::BinaryLogLoss(BinaryLogLoss),
            BuiltinMetric::BinaryAuc(BinaryAuc),
            BuiltinMetric::MulticlassLogLoss(MulticlassLogLoss::new(3).unwrap()),
            BuiltinMetric::NdcgAtK(NdcgAtK::new(Some(5)).unwrap()),
        ];
        for m in all_metrics {
            assert!(m.validate_targets(&empty_eval, 0).is_err());
            assert!(m.evaluate(&[], &empty_eval, &pool).is_err());
        }

        // NaN score on a zero-weight row must STILL fail validation.
        let z_y = [0.0_f32, 1.0];
        let z_w = [0.0_f32, 1.0];
        let z_scores = [f64::NAN, 0.5];
        assert!(matches!(
            Rmse.evaluate(&z_scores, &EvalTargets::new(&z_y).with_weights(&z_w), &pool),
            Err(ArborError::InvalidFloat {
                context: "raw_scores",
                index: 0,
                ..
            })
        ));
        assert!(matches!(
            BinaryAuc.evaluate(
                &[f64::NAN, 0.5, -0.5],
                &EvalTargets::new(&[0.0_f32, 1.0, 0.0]).with_weights(&[0.0, 1.0, 1.0]),
                &pool
            ),
            Err(ArborError::InvalidFloat {
                context: "raw_scores",
                index: 0,
                ..
            })
        ));
        assert!(matches!(
            NdcgAtK::default().evaluate(
                &z_scores,
                &EvalTargets::new(&z_y)
                    .with_weights(&[1.0, 0.0])
                    .with_groups(&[2]),
                &pool
            ),
            Err(ArborError::InvalidFloat {
                context: "raw_scores",
                index: 0,
                ..
            })
        ));
    }

    // M5-T13: BuiltinMetric::default_for_objective
    #[test]
    fn m5_t13_builtin_metric_default_for_objective_all_variants() {
        let cases: &[(ObjectiveSpec, &str, bool, usize)] = &[
            (ObjectiveSpec::L2, "rmse", false, 1),
            (ObjectiveSpec::L1, "l1", false, 1),
            (ObjectiveSpec::Huber { delta: 1.5 }, "huber", false, 1),
            (ObjectiveSpec::Quantile { alpha: 0.9 }, "quantile", false, 1),
            (
                ObjectiveSpec::Poisson {
                    max_delta_step: 0.7,
                },
                "poisson_deviance",
                false,
                1,
            ),
            (
                ObjectiveSpec::Tweedie {
                    variance_power: 1.5,
                },
                "tweedie_deviance",
                false,
                1,
            ),
            (ObjectiveSpec::BinaryLogLoss, "binary_logloss", false, 1),
            (
                ObjectiveSpec::MulticlassSoftmax { num_classes: 5 },
                "multi_logloss",
                false,
                5,
            ),
            (
                ObjectiveSpec::LambdaRank {
                    ndcg_truncation: 10,
                },
                "ndcg",
                true,
                1,
            ),
        ];

        for (spec, expected_name, expected_hib, expected_outputs) in cases {
            let m = BuiltinMetric::default_for_objective(spec).unwrap();
            assert_eq!(m.name(), *expected_name);
            assert_eq!(m.higher_is_better(), *expected_hib);
            assert_eq!(m.num_outputs(), *expected_outputs);
        }

        // Invalid ObjectiveSpec rejected cleanly.
        assert!(matches!(
            BuiltinMetric::default_for_objective(&ObjectiveSpec::LambdaRank { ndcg_truncation: 0 }),
            Err(ArborError::InvalidConfig {
                field: "ndcg_truncation",
                ..
            })
        ));
    }

    // M5-T13: EarlyStoppingTracker state transitions and NaN/inf rejection
    #[test]
    fn m5_t13_early_stopping_tracker_state_machine() {
        assert!(matches!(
            EarlyStoppingTracker::new(0, false),
            Err(ArborError::InvalidConfig {
                field: "early_stopping_rounds",
                ..
            })
        ));

        // Lower-is-better with patience = 2
        let mut t = EarlyStoppingTracker::new(2, false).unwrap();
        assert_eq!(t.patience(), 2);
        assert!(!t.higher_is_better());
        assert_eq!(t.best_iteration(), None);
        assert_eq!(t.best_score(), None);
        assert_eq!(t.rounds_without_improvement(), 0);
        assert!(!t.should_stop());

        assert_eq!(t.record(0, 1.0).unwrap(), EarlyStopAction::Improved);
        assert_eq!(t.best_iteration(), Some(0));
        assert_eq!(t.best_score(), Some(1.0));
        assert_eq!(t.rounds_without_improvement(), 0);

        assert_eq!(t.record(1, 0.8).unwrap(), EarlyStopAction::Improved);
        assert_eq!(t.best_iteration(), Some(1));
        assert_eq!(t.best_score(), Some(0.8));

        // Equal score is NOT strict improvement.
        assert_eq!(t.record(2, 0.8).unwrap(), EarlyStopAction::Continue);
        assert_eq!(t.rounds_without_improvement(), 1);
        assert!(!t.should_stop());

        // Non-finite scores rejected without mutating state.
        for bad in [f64::NAN, f64::INFINITY, f64::NEG_INFINITY] {
            assert!(matches!(
                t.record(3, bad),
                Err(ArborError::InvalidFloat { index: 3, .. })
            ));
            assert_eq!(t.rounds_without_improvement(), 1);
            assert_eq!(t.best_iteration(), Some(1));
            assert!(!t.should_stop());
        }

        // Strict improvement resets patience counter.
        assert_eq!(t.record(3, 0.75).unwrap(), EarlyStopAction::Improved);
        assert_eq!(t.best_iteration(), Some(3));
        assert_eq!(t.best_score(), Some(0.75));
        assert_eq!(t.rounds_without_improvement(), 0);

        // Two non-improving rounds trigger Stop with rollback to iteration 3.
        assert_eq!(t.record(4, 0.76).unwrap(), EarlyStopAction::Continue);
        assert_eq!(t.rounds_without_improvement(), 1);
        assert_eq!(
            t.record(5, 0.75).unwrap(),
            EarlyStopAction::Stop {
                best_iteration: 3,
                best_score: 0.75,
            }
        );
        assert!(t.should_stop());
        assert_eq!(t.rounds_without_improvement(), 2);

        // Higher-is-better with patience = 1
        let mut hi = EarlyStoppingTracker::new(1, true).unwrap();
        assert!(hi.higher_is_better());
        assert_eq!(hi.record(0, 0.70).unwrap(), EarlyStopAction::Improved);
        assert_eq!(hi.record(1, 0.82).unwrap(), EarlyStopAction::Improved);
        assert_eq!(
            hi.record(2, 0.82).unwrap(),
            EarlyStopAction::Stop {
                best_iteration: 1,
                best_score: 0.82,
            }
        );
        assert!(hi.should_stop());
    }

    // M5-T13: Custom Metric trait implementation + dynamic dispatch
    #[test]
    fn m5_t13_custom_metric_trait_object_extensibility() {
        #[derive(Debug)]
        struct CustomR2;

        impl Metric for CustomR2 {
            fn name(&self) -> &'static str {
                "custom_r2"
            }

            fn higher_is_better(&self) -> bool {
                true
            }

            fn validate_targets(&self, eval: &EvalTargets<'_>, n_rows: usize) -> Result<()> {
                validate_finite_regression_targets("CustomR2::targets", self.name(), eval, n_rows)
            }

            fn evaluate(
                &self,
                raw_scores: &[f64],
                eval: &EvalTargets<'_>,
                _pool: &ThreadPool,
            ) -> Result<f64> {
                r2_score_slice(raw_scores, eval.targets, eval.weights)
            }
        }

        let pool = ThreadPool::new(1).unwrap();
        let metric: &dyn Metric = &CustomR2;
        let targets = [1.0_f32, 2.0, 3.0, 4.0];
        let eval = EvalTargets::new(&targets);
        metric.validate_targets(&eval, targets.len()).unwrap();

        let mut scratch = [0_u32; 4];
        let mut tracker = EarlyStoppingTracker::new(1, metric.higher_is_better()).unwrap();
        let s0 = metric
            .evaluate_with_scratch(&[1.5, 2.0, 2.5, 3.5], &eval, &mut scratch, &pool)
            .unwrap();
        let s1 = metric
            .evaluate_with_scratch(&[1.0, 2.0, 3.0, 4.0], &eval, &mut scratch, &pool)
            .unwrap();
        let s2 = metric
            .evaluate_with_scratch(&[1.2, 2.1, 2.8, 3.9], &eval, &mut scratch, &pool)
            .unwrap();

        assert_eq!(tracker.record(0, s0).unwrap(), EarlyStopAction::Improved);
        assert_eq!(tracker.record(1, s1).unwrap(), EarlyStopAction::Improved);
        assert_eq!(
            tracker.record(2, s2).unwrap(),
            EarlyStopAction::Stop {
                best_iteration: 1,
                best_score: 1.0,
            }
        );
    }

    // M5-T13: Group rejection on non-ranking metrics + 1T == NT earliest-index error determinism
    #[test]
    fn m5_t13_non_ranking_group_rejection_and_earliest_error_determinism() {
        let pool1 = ThreadPool::new(1).unwrap();
        let pool4 = ThreadPool::new(if cfg!(miri) { 2 } else { 4 }).unwrap();

        let y = [0.0_f32, 1.0, 0.0, 1.0];
        let eval_g = EvalTargets::new(&y).with_groups(&[2, 2]);
        let non_ranking: [BuiltinMetric; 9] = [
            BuiltinMetric::Rmse(Rmse),
            BuiltinMetric::Mae(Mae),
            BuiltinMetric::HuberLoss(HuberLoss::default()),
            BuiltinMetric::QuantileLoss(QuantileLoss::default()),
            BuiltinMetric::PoissonDeviance(PoissonDeviance),
            BuiltinMetric::TweedieDeviance(TweedieDeviance::default()),
            BuiltinMetric::BinaryLogLoss(BinaryLogLoss),
            BuiltinMetric::BinaryAuc(BinaryAuc),
            BuiltinMetric::MulticlassLogLoss(MulticlassLogLoss::new(3).unwrap()),
        ];
        for m in non_ranking {
            assert!(matches!(
                m.validate_targets(&eval_g, y.len()),
                Err(ArborError::InvalidConfig {
                    field: "groups",
                    ..
                })
            ));
        }

        // Earliest-index error determinism across 1T vs 4T above METRIC_PARALLEL_MIN_ROWS.
        #[cfg(not(miri))]
        let n = 10_000usize;
        #[cfg(miri)]
        let n = 128usize;

        let targets = vec![1.0_f32; n];
        let mut scores = vec![0.5_f64; n];
        let first_bad = n / 3;
        let second_bad = (2 * n) / 3;
        scores[first_bad] = f64::INFINITY;
        scores[second_bad] = f64::NAN;

        let e1 = Rmse
            .evaluate(&scores, &EvalTargets::new(&targets), &pool1)
            .unwrap_err();
        let e4 = Rmse
            .evaluate(&scores, &EvalTargets::new(&targets), &pool4)
            .unwrap_err();
        assert_eq!(e1, e4);
        assert!(matches!(
            e1,
            ArborError::InvalidFloat {
                context: "raw_scores",
                index,
                ..
            } if index == first_bad
        ));

        // Same check for MulticlassLogLoss (reports exact flat raw_scores index).
        let mc = MulticlassLogLoss::new(3).unwrap();
        let mc_y = vec![0.0_f32; n];
        let mut mc_scores = vec![0.1_f64; n * 3];
        mc_scores[first_bad * 3 + 2] = f64::NEG_INFINITY;
        mc_scores[second_bad * 3] = f64::NAN;
        let me1 = mc
            .evaluate(&mc_scores, &EvalTargets::new(&mc_y), &pool1)
            .unwrap_err();
        let me4 = mc
            .evaluate(&mc_scores, &EvalTargets::new(&mc_y), &pool4)
            .unwrap_err();
        assert_eq!(me1, me4);
        assert!(matches!(
            me1,
            ArborError::InvalidFloat {
                context: "raw_scores",
                index,
                ..
            } if index == first_bad * 3 + 2
        ));

        // Same earliest-index error determinism check for parallel NdcgAtK.
        let mut r_scores = vec![0.1_f64; n];
        r_scores[first_bad] = f64::INFINITY;
        r_scores[second_bad] = f64::NAN;
        let r_y = vec![1.0_f32; n];
        let r_groups: Vec<u32> = {
            let mut g = Vec::new();
            let mut left = n;
            while left > 0 {
                let sz = left.min(16);
                g.push(sz as u32);
                left -= sz;
            }
            g
        };
        let r_eval = EvalTargets::new(&r_y).with_groups(&r_groups);
        let ndcg = NdcgAtK::new(Some(5)).unwrap();
        let re1 = ndcg.evaluate(&r_scores, &r_eval, &pool1).unwrap_err();
        let re4 = ndcg.evaluate(&r_scores, &r_eval, &pool4).unwrap_err();
        assert_eq!(re1, re4);
        assert!(matches!(
            re1,
            ArborError::InvalidFloat {
                context: "raw_scores",
                index,
                ..
            } if index == first_bad
        ));
    }

    // M5-T13 / M5-T25: 0-ULP 1T == NT bit-for-bit determinism across ALL 10 built-in metrics
    #[test]
    fn m5_t13_1t_vs_nt_zero_ulp_determinism_all_10_metrics() {
        let pool1 = ThreadPool::new(1).unwrap();
        let pool4 = ThreadPool::new(if cfg!(miri) { 2 } else { 4 }).unwrap();

        #[cfg(not(miri))]
        let n = 10_000usize;
        #[cfg(miri)]
        let n = 128usize;

        let mut rng = Xoshiro256PlusPlus::from_seed(0x0005_E71C_5001);
        let scores: Vec<f64> = (0..n).map(|_| (rng.next_f64() - 0.5) * 10.0).collect();
        let reg_y: Vec<f32> = (0..n).map(|_| (rng.next_f32() - 0.5) * 20.0).collect();
        let pos_y: Vec<f32> = (0..n)
            .map(|i| {
                if i.is_multiple_of(11) {
                    0.0
                } else {
                    rng.next_f32() * 15.0 + 0.05
                }
            })
            .collect();
        let bin_y: Vec<f32> = (0..n)
            .map(|_| if rng.next_f32() > 0.45 { 1.0 } else { 0.0 })
            .collect();
        let weights: Vec<f32> = (0..n)
            .map(|i| {
                if i.is_multiple_of(17) {
                    0.0
                } else {
                    rng.next_f32() * 4.0 + 0.1
                }
            })
            .collect();

        let k = 4usize;
        let mc_scores: Vec<f64> = (0..n * k).map(|_| (rng.next_f64() - 0.5) * 8.0).collect();
        let mc_y: Vec<f32> = (0..n)
            .map(|_| (rng.next_u64() % (k as u64)) as f32)
            .collect();

        // Ranking dataset: mix of normal, 1-row, and all-zero-relevance query groups.
        let mut groups_many: Vec<u32> = Vec::new();
        let mut rem = n;
        let mut q_idx = 0usize;
        while rem > 0 {
            let sz = if q_idx.is_multiple_of(13) {
                1
            } else {
                (5 + (q_idx % 27)).min(rem)
            };
            groups_many.push(sz as u32);
            rem -= sz;
            q_idx += 1;
        }
        let mut rank_y = vec![0.0_f32; n];
        let mut off = 0usize;
        for (gi, &g) in groups_many.iter().enumerate() {
            let m = g as usize;
            if !gi.is_multiple_of(9) {
                for j in 0..m {
                    rank_y[off + j] = (rng.next_u64() % 5) as f32;
                }
            }
            off += m;
        }
        // Also test few large query groups (`num_groups <= 128` branch).
        let groups_few: Vec<u32> = {
            let num_q = 8usize;
            let base = n / num_q;
            let extra = n % num_q;
            (0..num_q)
                .map(|i| (base + usize::from(i < extra)) as u32)
                .collect()
        };

        let mut scratch1 = vec![0_u32; n];
        let mut scratch4 = vec![0_u32; n];

        let huber = HuberLoss::new(1.25).unwrap();
        let quantile = QuantileLoss::new(0.7).unwrap();
        let tweedie = TweedieDeviance::new(1.4).unwrap();
        let mc = MulticlassLogLoss::new(k).unwrap();
        let ndcg10 = NdcgAtK::new(Some(10)).unwrap();

        for w_opt in [None, Some(weights.as_slice())] {
            let eval_reg = EvalTargets {
                targets: FloatSlice::F32(&reg_y),
                weights: w_opt.map(FloatSlice::F32),
                groups: None,
                row_indices: None,
            };
            let eval_pos = EvalTargets {
                targets: FloatSlice::F32(&pos_y),
                weights: w_opt.map(FloatSlice::F32),
                groups: None,
                row_indices: None,
            };
            let eval_bin = EvalTargets {
                targets: FloatSlice::F32(&bin_y),
                weights: w_opt.map(FloatSlice::F32),
                groups: None,
                row_indices: None,
            };
            let eval_mc = EvalTargets {
                targets: FloatSlice::F32(&mc_y),
                weights: w_opt.map(FloatSlice::F32),
                groups: None,
                row_indices: None,
            };

            let assert_det = |m: &dyn Metric, sc: &[f64], ev: &EvalTargets<'_>| {
                let mut s1 = vec![0_u32; ev.len()];
                let mut s4 = vec![0_u32; ev.len()];
                let v1 = m.evaluate_with_scratch(sc, ev, &mut s1, &pool1).unwrap();
                let v4 = m.evaluate_with_scratch(sc, ev, &mut s4, &pool4).unwrap();
                assert!(v1.is_finite());
                #[cfg(not(miri))]
                assert_eq!(
                    v1.to_bits(),
                    v4.to_bits(),
                    "1T vs 4T mismatch for metric '{}': 1T={v1:.17e}, 4T={v4:.17e}",
                    m.name()
                );
                #[cfg(miri)]
                assert!((v1 - v4).abs() <= 1e-12);
            };

            assert_det(&Rmse, &scores, &eval_reg);
            assert_det(&Mae, &scores, &eval_reg);
            assert_det(&huber, &scores, &eval_reg);
            assert_det(&quantile, &scores, &eval_reg);
            assert_det(&PoissonDeviance, &scores, &eval_pos);
            assert_det(&tweedie, &scores, &eval_pos);
            assert_det(&BinaryLogLoss, &scores, &eval_bin);
            assert_det(&BinaryAuc, &scores, &eval_bin);
            assert_det(&mc, &mc_scores, &eval_mc);

            for grps in [&groups_many, &groups_few] {
                // NdcgAtK requires uniform sample weights within each query group.
                let q_weights: Option<Vec<f32>> = w_opt.map(|ws| {
                    let mut out = vec![0.0_f32; n];
                    let mut off = 0usize;
                    for &g in grps.iter() {
                        let m = g as usize;
                        out[off..off + m].fill(ws[off]);
                        off += m;
                    }
                    out
                });
                let eval_rank = EvalTargets {
                    targets: FloatSlice::F32(&rank_y),
                    weights: q_weights.as_deref().map(FloatSlice::F32),
                    groups: Some(grps.as_slice()),
                    row_indices: None,
                };
                let r1 = ndcg10
                    .evaluate_with_scratch(&scores, &eval_rank, &mut scratch1, &pool1)
                    .unwrap();
                let r4 = ndcg10
                    .evaluate_with_scratch(&scores, &eval_rank, &mut scratch4, &pool4)
                    .unwrap();
                assert!(r1.is_finite() && (0.0..=1.0).contains(&r1));
                #[cfg(not(miri))]
                assert_eq!(
                    r1.to_bits(),
                    r4.to_bits(),
                    "1T vs 4T mismatch for NdcgAtK (groups={}): 1T={r1:.17e}, 4T={r4:.17e}",
                    grps.len()
                );
                #[cfg(miri)]
                assert!((r1 - r4).abs() <= 1e-12);
            }
        }
    }

    // P2 Gap #9: Independent mathematical oracle & adversarial numerical vector sweep
    // (1e-50..1e13, subnormals, ±0.0, constant targets, zero weights, NaN/±inf & degenerate
    // slice rejections) for standalone `*_f64` metric helpers: `r2_score_f64`,
    // `accuracy_at_threshold_f64`, `binary_logloss_f64`, `mape_f64` (plus `mse_f64`,
    // `rmse_f64`, `binary_logloss_from_raw_f64`, `accuracy_f64`).
    #[test]
    fn p2_gap9_standalone_f64_metrics_independent_oracle_and_adversarial_scales() {
        const SCALES: [f64; 5] = [1e-50, 1e-9, 1.0, 1e8, 1e13];
        const SUBNORMAL: f64 = 5.0e-315;
        assert!(SUBNORMAL.is_subnormal());

        // Independent mathematical oracles using pure std f64 ops (no shared kernel helpers).
        let oracle_r2 = |preds: &[f64], y: &[f64], weights: Option<&[f64]>| -> f64 {
            let mut max_w = 0.0_f64;
            for i in 0..y.len() {
                let w = weights.map_or(1.0, |ws| ws[i]);
                if w > max_w {
                    max_w = w;
                }
            }
            let mut sum_w = 0.0_f64;
            let mut anchor = 0.0_f64;
            let mut has_pos = false;
            for i in 0..y.len() {
                let w = weights.map_or(1.0, |ws| ws[i]);
                if w > 0.0 {
                    if !has_pos {
                        anchor = y[i];
                        has_pos = true;
                    }
                    sum_w += w / max_w;
                }
            }
            let mut sum_wd = 0.0_f64;
            for i in 0..y.len() {
                let w = weights.map_or(1.0, |ws| ws[i]);
                if w > 0.0 {
                    sum_wd += (w / max_w) * (y[i] - anchor);
                }
            }
            let mean = anchor + sum_wd / sum_w;
            let mut ss_res = 0.0_f64;
            let mut ss_tot = 0.0_f64;
            for i in 0..y.len() {
                let w = weights.map_or(1.0, |ws| ws[i]);
                if w > 0.0 {
                    let wn = w / max_w;
                    let r = y[i] - preds[i];
                    let t = y[i] - mean;
                    ss_res += wn * r * r;
                    ss_tot += wn * t * t;
                }
            }
            if ss_tot == 0.0 {
                if ss_res == 0.0 { 1.0 } else { 0.0 }
            } else {
                1.0 - ss_res / ss_tot
            }
        };

        let oracle_mape = |preds: &[f64], y: &[f64], weights: Option<&[f64]>| -> f64 {
            let mut num = 0.0_f64;
            let mut den = 0.0_f64;
            for i in 0..y.len() {
                let w = weights.map_or(1.0, |ws| ws[i]);
                if w > 0.0 {
                    let denom = if y[i].abs() > 1.0 { y[i].abs() } else { 1.0 };
                    num += w * ((y[i] - preds[i]).abs() / denom);
                    den += w;
                }
            }
            num / den
        };

        let oracle_bin_ll = |probs: &[f64], y: &[f64], weights: Option<&[f64]>| -> f64 {
            let mut num = 0.0_f64;
            let mut den = 0.0_f64;
            for i in 0..y.len() {
                let w = weights.map_or(1.0, |ws| ws[i]);
                if w > 0.0 {
                    let pc = probs[i].clamp(1e-15, 1.0 - 1e-15);
                    let loss = -(y[i] * pc.ln() + (1.0 - y[i]) * (1.0 - pc).ln());
                    num += w * loss;
                    den += w;
                }
            }
            num / den
        };

        let oracle_acc = |probs: &[f64], y: &[f64], thr: f64, weights: Option<&[f64]>| -> f64 {
            let mut ok = 0.0_f64;
            let mut den = 0.0_f64;
            for i in 0..y.len() {
                let w = weights.map_or(1.0, |ws| ws[i]);
                if w > 0.0 {
                    if (probs[i] >= thr) == (y[i] >= 0.5) {
                        ok += w;
                    }
                    den += w;
                }
            }
            ok / den
        };

        // --------------------------------------------------------------------
        // 1. r2_score_f64: extreme scales, shift invariance at ±1e13, subnormals,
        //    ±0.0, constant targets, zero-weight masking, and error rejections.
        // --------------------------------------------------------------------
        let base_y = [-3.25_f64, -1.0, 0.0, 1.5, 4.75, 100.0];
        let base_p = [-2.75_f64, -1.25, 0.25, 1.0, 4.25, -999.0];
        let base_w = [2.0_f64, 0.5, 3.0, 1.5, 1.0, 0.0]; // last row masked by weight 0.0
        let ref_r2_unw = oracle_r2(&base_p[..5], &base_y[..5], None);
        let ref_r2_w = oracle_r2(&base_p, &base_y, Some(&base_w));

        for &s in &SCALES {
            let ys: Vec<f64> = base_y.iter().map(|&v| v * s).collect();
            let ps: Vec<f64> = base_p.iter().map(|&v| v * s).collect();
            let got_unw = r2_score_f64(&ps[..5], &ys[..5], None).unwrap();
            assert!(
                (got_unw - ref_r2_unw).abs() <= 1e-12,
                "r2_score_f64 scale={s:e}: got={got_unw}, oracle={ref_r2_unw}"
            );

            for &ws in &SCALES {
                let w_scaled: Vec<f64> = base_w.iter().map(|&w| w * ws).collect();
                let got_w = r2_score_f64(&ps, &ys, Some(&w_scaled)).unwrap();
                assert!(
                    (got_w - ref_r2_w).abs() <= 1e-12,
                    "r2_score_f64 scale={s:e} w_scale={ws:e}: got={got_w}, oracle={ref_r2_w}"
                );
            }
        }

        // Shift invariance on offset-dominated targets `±1e13 + signal` (and ±1e8).
        for &offset in &[1e8_f64, -1e8, 1e13, -1e13] {
            let y_shift: Vec<f64> = base_y.iter().map(|&v| offset + v).collect();
            let p_shift: Vec<f64> = base_p.iter().map(|&v| offset + v).collect();
            let got = r2_score_f64(&p_shift, &y_shift, Some(&base_w)).unwrap();
            assert!(
                (got - ref_r2_w).abs() <= 1e-9,
                "r2_score_f64 offset={offset:e}: got={got}, oracle={ref_r2_w}"
            );
        }

        // Constant targets (exact fit -> 1.0, imperfect fit -> 0.0), ±0.0, and subnormals.
        for &c in &[-1e13_f64, -0.0, 0.0, SUBNORMAL, 1e-50, 1.0, 1e13] {
            let y_const = [c, c, c, c];
            assert_eq!(r2_score_f64(&y_const, &y_const, None).unwrap(), 1.0);
            let p_off = [c + 1.0, c, c, c];
            assert_eq!(r2_score_f64(&p_off, &y_const, None).unwrap(), 0.0);
            // Imperfect prediction only on zero-weight row still counts as exact fit (1.0).
            let w_mask = [0.0, 1.0, 1.0, 1.0];
            assert_eq!(r2_score_f64(&p_off, &y_const, Some(&w_mask)).unwrap(), 1.0);
        }
        // Subnormal targets where `r*r` underflows to 0.0 return finite 1.0 without NaN.
        let sub_r2 = r2_score_f64(
            &[SUBNORMAL, -SUBNORMAL],
            &[SUBNORMAL, 2.0 * SUBNORMAL],
            None,
        )
        .unwrap();
        assert!(sub_r2.is_finite() && sub_r2 == 1.0);
        // Subnormal weights with normal residuals remain finite and match oracle.
        let w_sub = [
            SUBNORMAL,
            2.0 * SUBNORMAL,
            3.0 * SUBNORMAL,
            4.0 * SUBNORMAL,
            5.0 * SUBNORMAL,
        ];
        let got_sub_w = r2_score_f64(&base_p[..5], &base_y[..5], Some(&w_sub)).unwrap();
        let ref_sub_w = oracle_r2(&base_p[..5], &base_y[..5], Some(&w_sub));
        assert!((got_sub_w - ref_sub_w).abs() <= 1e-12);
        // Overflow in SS_res/SS_tot is cleanly rejected (no NaN/inf leak).
        assert!(matches!(
            r2_score_f64(&[0.0, 1e200], &[1e200, 0.0], None),
            Err(ArborError::InvalidData {
                context: "metrics::r2_score",
                ..
            })
        ));

        // --------------------------------------------------------------------
        // 2. mape_f64: extreme scales (1e-50..1e13), denominator guard max(1, |y|),
        //    subnormals, ±0.0, constant targets, zero-weight rows, and rejections.
        // --------------------------------------------------------------------
        let mape_y_unit = [-2.5_f64, -0.5, -0.0, 0.0, SUBNORMAL, 1.0, 4.0, 1e5];
        let mape_p_unit = [-2.0_f64, -0.25, 0.1, -0.1, 2.0 * SUBNORMAL, 1.5, 3.0, -1e9];
        let mape_w_unit = [1.0_f64, 2.0, 0.5, 1.5, 3.0, 2.5, 1.0, 0.0]; // last row masked
        for &s in &SCALES {
            let ys: Vec<f64> = mape_y_unit.iter().map(|&v| v * s).collect();
            let ps: Vec<f64> = mape_p_unit.iter().map(|&v| v * s).collect();
            let expected_unw = oracle_mape(&ps[..7], &ys[..7], None);
            let got_unw = mape_f64(&ps[..7], &ys[..7], None).unwrap();
            let tol = 1e-13 * expected_unw.abs().max(1e-300);
            assert!(
                (got_unw - expected_unw).abs() <= tol,
                "mape_f64 scale={s:e}: got={got_unw:e}, oracle={expected_unw:e}"
            );

            for &ws in &SCALES {
                let w_s: Vec<f64> = mape_w_unit.iter().map(|&w| w * ws).collect();
                let expected_w = oracle_mape(&ps, &ys, Some(&w_s));
                let got_w = mape_f64(&ps, &ys, Some(&w_s)).unwrap();
                let w_tol = 1e-13 * expected_w.abs().max(1e-300);
                assert!(
                    (got_w - expected_w).abs() <= w_tol,
                    "mape_f64 scale={s:e} w_scale={ws:e}: got={got_w:e}, oracle={expected_w:e}"
                );
            }
        }
        // Exact predictions yield 0.0 even on constant 0.0 / -0.0 / subnormal / 1e13 targets.
        for &c in &[-1e13_f64, -0.0, 0.0, SUBNORMAL, 1e-50, 1.0, 1e13] {
            let yc = [c, c, c];
            assert_eq!(mape_f64(&yc, &yc, None).unwrap(), 0.0);
        }
        // Subnormal weights remain finite and exact.
        let mape_w_sub = [SUBNORMAL, 2.0 * SUBNORMAL, 0.0];
        let got_ms = mape_f64(&[0.5, 2.0, 99.0], &[0.0, 4.0, -99.0], Some(&mape_w_sub)).unwrap();
        let ref_ms = oracle_mape(&[0.5, 2.0, 99.0], &[0.0, 4.0, -99.0], Some(&mape_w_sub));
        assert!((got_ms - ref_ms).abs() <= 1e-14);

        // --------------------------------------------------------------------
        // 3. binary_logloss_f64 (& binary_logloss_from_raw_f64): boundaries,
        //    subnormals, ±0.0, constant targets, weight scales 1e-50..1e13.
        // --------------------------------------------------------------------
        let bl_probs = [
            0.0_f64,
            -0.0,
            SUBNORMAL,
            1e-50,
            1e-15,
            1e-9,
            0.25,
            0.5,
            0.75,
            1.0 - 1e-9,
            1.0 - 1e-15,
            1.0,
            0.0, // zero-weight row
        ];
        let bl_y = [
            0.0_f64, -0.0, 1.0, 0.0, 1.0, 0.25, 0.0, 0.5, 1.0, 0.75, 0.0, 1.0, 1.0,
        ];
        let bl_w = [
            1.0_f64, 2.0, 0.5, 1.5, 0.25, 3.0, 1.0, 2.0, 1.0, 0.75, 1.25, 2.5, 0.0,
        ];
        let ref_bl_unw = oracle_bin_ll(&bl_probs[..12], &bl_y[..12], None);
        let got_bl_unw = binary_logloss_f64(&bl_probs[..12], &bl_y[..12], None).unwrap();
        assert!(
            (got_bl_unw - ref_bl_unw).abs() <= 1e-12 * ref_bl_unw.abs().max(1.0),
            "binary_logloss_f64 unw: got={got_bl_unw}, oracle={ref_bl_unw}"
        );
        let ref_bl_w = oracle_bin_ll(&bl_probs, &bl_y, Some(&bl_w));
        for &ws in &SCALES {
            let w_s: Vec<f64> = bl_w.iter().map(|&w| w * ws).collect();
            let got = binary_logloss_f64(&bl_probs, &bl_y, Some(&w_s)).unwrap();
            assert!(
                (got - ref_bl_w).abs() <= 1e-12 * ref_bl_w.abs().max(1.0),
                "binary_logloss_f64 w_scale={ws:e}: got={got}, oracle={ref_bl_w}"
            );
        }
        // Constant targets (all 0.0 and all 1.0) + subnormal weights.
        for &cy in &[0.0_f64, -0.0, 1.0] {
            let y_c = [cy, cy, cy];
            let p_c = [0.2, 0.5, 0.8];
            let w_sub_c = [SUBNORMAL, 3.0 * SUBNORMAL, 0.0];
            let got = binary_logloss_f64(&p_c, &y_c, Some(&w_sub_c)).unwrap();
            let exp = oracle_bin_ll(&p_c, &y_c, Some(&w_sub_c));
            assert!((got - exp).abs() <= 1e-13);
        }
        // binary_logloss_from_raw_f64 across extreme margins & weight scales.
        let raw_f = [-500.0_f64, -40.0, -1e-9, -0.0, 0.0, 1e-50, 40.0, 500.0];
        let raw_y = [0.0_f64, 1.0, 0.5, 0.0, 1.0, 0.25, 1.0, 0.0];
        let raw_w = [1.0_f64, 2.0, 0.5, 1.5, 3.0, 0.25, 1.0, 2.0];
        let oracle_raw_ll = |f: &[f64], y: &[f64], w: &[f64]| -> f64 {
            let mut num = 0.0_f64;
            let mut den = 0.0_f64;
            for i in 0..f.len() {
                if w[i] > 0.0 {
                    let loss = (-f[i].abs()).exp().ln_1p() + f[i].max(0.0) - y[i] * f[i];
                    num += w[i] * loss;
                    den += w[i];
                }
            }
            num / den
        };
        let ref_raw = oracle_raw_ll(&raw_f, &raw_y, &raw_w);
        for &ws in &SCALES {
            let w_s: Vec<f64> = raw_w.iter().map(|&w| w * ws).collect();
            let got = binary_logloss_from_raw_f64(&raw_f, &raw_y, Some(&w_s)).unwrap();
            assert!(
                (got - ref_raw).abs() <= 1e-12 * ref_raw.abs().max(1.0),
                "binary_logloss_from_raw_f64 w_scale={ws:e}: got={got}, oracle={ref_raw}"
            );
        }

        // --------------------------------------------------------------------
        // 4. accuracy_at_threshold_f64 (& accuracy_f64): exact >= boundary,
        //    ±0.0, subnormals, extreme thresholds & weights (1e-50..1e13),
        //    constant targets, zero weights, and rejections.
        // --------------------------------------------------------------------
        let acc_p = [
            -1e13_f64, -0.0, 0.0, SUBNORMAL, 1e-50, 0.4999999, 0.5, 1e13, -1.0,
        ];
        let acc_y = [0.0_f64, 1.0, 0.4999999, 0.5, 0.0, 1.0, 0.5, 1.0, 1.0];
        let acc_w = [1.0_f64, 2.0, 0.5, 3.0, 1.5, 2.5, 4.0, 1.0, 0.0]; // last row masked
        for &thr in &[-1e13_f64, -1e8, -0.0, 0.0, SUBNORMAL, 1e-50, 0.5, 1e8, 1e13] {
            let expected_unw = oracle_acc(&acc_p[..8], &acc_y[..8], thr, None);
            let got_unw = accuracy_at_threshold_f64(&acc_p[..8], &acc_y[..8], thr, None).unwrap();
            assert!(
                (got_unw - expected_unw).abs() <= 1e-15,
                "accuracy_at_threshold_f64 thr={thr:e}: got={got_unw}, oracle={expected_unw}"
            );
            let expected_w = oracle_acc(&acc_p, &acc_y, thr, Some(&acc_w));
            for &ws in &SCALES {
                let w_s: Vec<f64> = acc_w.iter().map(|&w| w * ws).collect();
                let got_w = accuracy_at_threshold_f64(&acc_p, &acc_y, thr, Some(&w_s)).unwrap();
                assert!(
                    (got_w - expected_w).abs() <= 1e-14,
                    "accuracy_at_threshold_f64 thr={thr:e} w_scale={ws:e}: got={got_w}, oracle={expected_w}"
                );
            }
        }
        // `accuracy_f64` matches `accuracy_at_threshold_f64(..., 0.5, ...)` bit-for-bit.
        assert_eq!(
            accuracy_f64(&acc_p, &acc_y, Some(&acc_w))
                .unwrap()
                .to_bits(),
            accuracy_at_threshold_f64(&acc_p, &acc_y, 0.5, Some(&acc_w))
                .unwrap()
                .to_bits()
        );
        // Constant targets (all 0.0 or all 1.0) & subnormal weights.
        for &cy in &[0.0_f64, -0.0, 1.0] {
            let yc = [cy, cy, cy];
            let pc = [-0.0, 0.0, SUBNORMAL];
            let w_sub_c = [SUBNORMAL, 2.0 * SUBNORMAL, 4.0 * SUBNORMAL];
            let got = accuracy_at_threshold_f64(&pc, &yc, 0.0, Some(&w_sub_c)).unwrap();
            let exp = oracle_acc(&pc, &yc, 0.0, Some(&w_sub_c));
            assert!((got - exp).abs() <= 1e-15);
        }

        // --------------------------------------------------------------------
        // 5. mse_f64 & rmse_f64 adversarial scale parity across 1e-50..1e13.
        // --------------------------------------------------------------------
        for &s in &SCALES {
            let ys: Vec<f64> = base_y.iter().map(|&v| v * s).collect();
            let ps: Vec<f64> = base_p.iter().map(|&v| v * s).collect();
            let mut sum_sq = 0.0_f64;
            let mut sum_w = 0.0_f64;
            for i in 0..ys.len() {
                if base_w[i] > 0.0 {
                    let d = ps[i] - ys[i];
                    sum_sq += base_w[i] * d * d;
                    sum_w += base_w[i];
                }
            }
            let expected_mse = sum_sq / sum_w;
            let got_mse = mse_f64(&ps, &ys, Some(&base_w)).unwrap();
            let got_rmse = rmse_f64(&ps, &ys, Some(&base_w)).unwrap();
            assert!((got_mse - expected_mse).abs() <= 1e-13 * expected_mse.abs().max(1e-300));
            assert_eq!(got_rmse.to_bits(), got_mse.sqrt().to_bits());
        }

        // --------------------------------------------------------------------
        // 6. Comprehensive degenerate / invalid input rejections across all 4 helpers.
        // --------------------------------------------------------------------
        // Empty slices
        assert!(matches!(
            r2_score_f64(&[], &[], None),
            Err(ArborError::InvalidData { .. })
        ));
        assert!(matches!(
            mape_f64(&[], &[], None),
            Err(ArborError::InvalidData { .. })
        ));
        assert!(matches!(
            binary_logloss_f64(&[], &[], None),
            Err(ArborError::InvalidData { .. })
        ));
        assert!(matches!(
            accuracy_at_threshold_f64(&[], &[], 0.5, None),
            Err(ArborError::InvalidData { .. })
        ));

        // Mismatched prediction / target / weight lengths
        assert!(matches!(
            r2_score_f64(&[1.0], &[1.0, 2.0], None),
            Err(ArborError::ShapeMismatch { .. })
        ));
        assert!(matches!(
            mape_f64(&[1.0, 2.0], &[1.0, 2.0], Some(&[1.0])),
            Err(ArborError::ShapeMismatch { .. })
        ));
        assert!(matches!(
            binary_logloss_f64(&[0.5], &[0.0, 1.0], None),
            Err(ArborError::ShapeMismatch { .. })
        ));
        assert!(matches!(
            accuracy_at_threshold_f64(&[0.5, 0.5], &[0.0, 1.0], 0.5, Some(&[1.0])),
            Err(ArborError::ShapeMismatch { .. })
        ));

        // All-zero weights (including -0.0)
        let z_w = [0.0_f64, -0.0];
        assert!(matches!(
            r2_score_f64(&[0.2, 0.8], &[0.0, 1.0], Some(&z_w)),
            Err(ArborError::InvalidData {
                context: "weights",
                ..
            })
        ));
        assert!(matches!(
            mape_f64(&[0.2, 0.8], &[0.0, 1.0], Some(&z_w)),
            Err(ArborError::InvalidData {
                context: "weights",
                ..
            })
        ));
        assert!(matches!(
            binary_logloss_f64(&[0.2, 0.8], &[0.0, 1.0], Some(&z_w)),
            Err(ArborError::InvalidData {
                context: "weights",
                ..
            })
        ));
        assert!(matches!(
            accuracy_at_threshold_f64(&[0.2, 0.8], &[0.0, 1.0], 0.5, Some(&z_w)),
            Err(ArborError::InvalidData {
                context: "weights",
                ..
            })
        ));

        // Non-finite predictions, targets, weights (even on zero-weight rows!)
        for &bad in &[f64::NAN, f64::INFINITY, f64::NEG_INFINITY] {
            // Bad prediction on zero-weight row 0
            assert!(matches!(
                r2_score_f64(&[bad, 1.0], &[0.0, 1.0], Some(&[0.0, 1.0])),
                Err(ArborError::InvalidFloat { index: 0, .. })
            ));
            assert!(matches!(
                mape_f64(&[bad, 1.0], &[0.0, 1.0], Some(&[0.0, 1.0])),
                Err(ArborError::InvalidFloat { index: 0, .. })
            ));
            assert!(matches!(
                binary_logloss_f64(&[bad, 0.5], &[0.0, 1.0], Some(&[0.0, 1.0])),
                Err(ArborError::InvalidFloat { index: 0, .. })
            ));
            assert!(matches!(
                accuracy_at_threshold_f64(&[bad, 0.5], &[0.0, 1.0], 0.5, Some(&[0.0, 1.0])),
                Err(ArborError::InvalidFloat { index: 0, .. })
            ));

            // Bad target on row 1
            assert!(matches!(
                r2_score_f64(&[0.5, 0.5], &[0.0, bad], Some(&[1.0, 0.0])),
                Err(ArborError::InvalidFloat { index: 1, .. })
            ));
            assert!(matches!(
                mape_f64(&[0.5, 0.5], &[0.0, bad], Some(&[1.0, 0.0])),
                Err(ArborError::InvalidFloat { index: 1, .. })
            ));
            assert!(matches!(
                binary_logloss_f64(&[0.5, 0.5], &[0.0, bad], Some(&[1.0, 0.0])),
                Err(ArborError::InvalidFloat { index: 1, .. })
            ));
            assert!(matches!(
                accuracy_at_threshold_f64(&[0.5, 0.5], &[0.0, bad], 0.5, Some(&[1.0, 0.0])),
                Err(ArborError::InvalidFloat { index: 1, .. })
            ));

            // Bad weight on row 1
            assert!(matches!(
                r2_score_f64(&[0.5, 0.5], &[0.0, 1.0], Some(&[1.0, bad])),
                Err(ArborError::InvalidFloat {
                    context: "weights",
                    index: 1,
                    ..
                })
            ));
            assert!(matches!(
                mape_f64(&[0.5, 0.5], &[0.0, 1.0], Some(&[1.0, bad])),
                Err(ArborError::InvalidFloat {
                    context: "weights",
                    index: 1,
                    ..
                })
            ));
            assert!(matches!(
                binary_logloss_f64(&[0.5, 0.5], &[0.0, 1.0], Some(&[1.0, bad])),
                Err(ArborError::InvalidFloat {
                    context: "weights",
                    index: 1,
                    ..
                })
            ));
            assert!(matches!(
                accuracy_at_threshold_f64(&[0.5, 0.5], &[0.0, 1.0], 0.5, Some(&[1.0, bad])),
                Err(ArborError::InvalidFloat {
                    context: "weights",
                    index: 1,
                    ..
                })
            ));

            // Non-finite threshold rejected cleanly
            assert!(matches!(
                accuracy_at_threshold_f64(&[0.5, 0.5], &[0.0, 1.0], bad, None),
                Err(ArborError::InvalidConfig {
                    field: "threshold",
                    ..
                })
            ));
        }

        // Negative weights & out-of-domain binary probabilities / targets
        for bad_w in [-1e-300_f64, -1.0] {
            assert!(r2_score_f64(&[0.5], &[0.5], Some(&[bad_w])).is_err());
            assert!(mape_f64(&[0.5], &[0.5], Some(&[bad_w])).is_err());
            assert!(binary_logloss_f64(&[0.5], &[0.5], Some(&[bad_w])).is_err());
            assert!(accuracy_at_threshold_f64(&[0.5], &[0.5], 0.5, Some(&[bad_w])).is_err());
        }
        for &bad_prob in &[-1e-15_f64, 1.0 + 1e-15] {
            assert!(matches!(
                binary_logloss_f64(&[bad_prob], &[0.5], None),
                Err(ArborError::InvalidFloat {
                    context: "probabilities",
                    index: 0,
                    ..
                })
            ));
        }
        for &bad_bin_y in &[-1e-15_f64, 1.0 + 1e-15] {
            assert!(matches!(
                binary_logloss_f64(&[0.5], &[bad_bin_y], None),
                Err(ArborError::InvalidFloat {
                    context: "targets",
                    index: 0,
                    ..
                })
            ));
            assert!(matches!(
                accuracy_at_threshold_f64(&[0.5], &[bad_bin_y], 0.5, None),
                Err(ArborError::InvalidFloat {
                    context: "targets",
                    index: 0,
                    ..
                })
            ));
        }
    }
}
