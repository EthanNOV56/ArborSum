//! Evaluation metrics for regression and binary classification GBDT models.
//!
//! All metric computations accumulate in `f64` with explicit validation of lengths,
//! floating-point finiteness, probability/target domains, and positive sample-weight sums.

#![forbid(unsafe_code)]

use arborsum_core::error::{ArborError, Result};
use arborsum_core::kernels::{BINARY_INIT_PROB_EPS, binary_logloss_sample};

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

fn validate_metric_inputs(
    context: &'static str,
    predictions: &[f64],
    targets: &[f32],
    weights: Option<&[f32]>,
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
fn check_weight(idx: usize, weight: f32) -> Result<f64> {
    if !weight.is_finite() || weight < 0.0 {
        return Err(ArborError::InvalidFloat {
            context: "weights",
            index: idx,
            value: f64::from(weight),
        });
    }
    Ok(f64::from(weight))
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

/// Computes weighted mean squared error `sum(w_i * (pred_i - target_i)^2) / sum(w_i)`.
pub fn mse(predictions: &[f64], targets: &[f32], weights: Option<&[f32]>) -> Result<f64> {
    const CTX: &str = "metrics::mse";
    let n = validate_metric_inputs(CTX, predictions, targets, weights)?;

    let mut sum_sq = 0.0_f64;
    let mut sum_w = 0.0_f64;
    for i in 0..n {
        let p = predictions[i];
        if !p.is_finite() {
            return Err(ArborError::InvalidFloat {
                context: "predictions",
                index: i,
                value: p,
            });
        }
        let y = targets[i];
        if !y.is_finite() {
            return Err(ArborError::InvalidFloat {
                context: "targets",
                index: i,
                value: f64::from(y),
            });
        }
        let w = match weights {
            Some(ws) => check_weight(i, ws[i])?,
            None => 1.0,
        };
        let diff = p - f64::from(y);
        sum_sq += w * (diff * diff);
        sum_w += w;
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

/// Computes weighted root mean squared error `sqrt(mse(predictions, targets, weights))`.
pub fn rmse(predictions: &[f64], targets: &[f32], weights: Option<&[f32]>) -> Result<f64> {
    Ok(mse(predictions, targets, weights)?.sqrt())
}

/// Computes weighted coefficient of determination `R^2 = 1 - SS_res / SS_tot`.
///
/// When `SS_tot == 0.0` (constant target across positive-weight rows), returns `1.0` if
/// `SS_res == 0.0` (exact fit) and `0.0` otherwise, never returning `NaN` or `-inf`.
pub fn r2_score(predictions: &[f64], targets: &[f32], weights: Option<&[f32]>) -> Result<f64> {
    const CTX: &str = "metrics::r2_score";
    let n = validate_metric_inputs(CTX, predictions, targets, weights)?;

    let mut sum_wy = 0.0_f64;
    let mut sum_w = 0.0_f64;
    for i in 0..n {
        let p = predictions[i];
        if !p.is_finite() {
            return Err(ArborError::InvalidFloat {
                context: "predictions",
                index: i,
                value: p,
            });
        }
        let y = targets[i];
        if !y.is_finite() {
            return Err(ArborError::InvalidFloat {
                context: "targets",
                index: i,
                value: f64::from(y),
            });
        }
        let w = match weights {
            Some(ws) => check_weight(i, ws[i])?,
            None => 1.0,
        };
        sum_wy += w * f64::from(y);
        sum_w += w;
    }

    check_positive_weight_sum(sum_w)?;
    let y_mean = sum_wy / sum_w;

    let mut ss_res = 0.0_f64;
    let mut ss_tot = 0.0_f64;
    for i in 0..n {
        let w = weights.map_or(1.0, |ws| f64::from(ws[i]));
        let y = f64::from(targets[i]);
        let r = y - predictions[i];
        let t = y - y_mean;
        ss_res += w * (r * r);
        ss_tot += w * (t * t);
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

/// Computes weighted binary cross-entropy loss directly from raw log-odds margins without
/// overflow or `1 - p` cancellation (even for `|raw_score| > 40`).
pub fn binary_logloss_from_raw(
    raw_scores: &[f64],
    targets: &[f32],
    weights: Option<&[f32]>,
) -> Result<f64> {
    const CTX: &str = "metrics::binary_logloss_from_raw";
    let n = validate_metric_inputs(CTX, raw_scores, targets, weights)?;

    let mut sum_loss = 0.0_f64;
    let mut sum_w = 0.0_f64;
    for i in 0..n {
        let f = raw_scores[i];
        if !f.is_finite() {
            return Err(ArborError::InvalidFloat {
                context: "raw_scores",
                index: i,
                value: f,
            });
        }
        let y = targets[i];
        if !y.is_finite() || !(0.0..=1.0).contains(&y) {
            return Err(ArborError::InvalidFloat {
                context: "targets",
                index: i,
                value: f64::from(y),
            });
        }
        let w = match weights {
            Some(ws) => check_weight(i, ws[i])?,
            None => 1.0,
        };
        if w > 0.0 {
            sum_loss += w * binary_logloss_sample(f64::from(y), f);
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
    const CTX: &str = "metrics::binary_logloss";
    let n = validate_metric_inputs(CTX, probabilities, targets, weights)?;

    let mut sum_loss = 0.0_f64;
    let mut sum_w = 0.0_f64;
    for i in 0..n {
        let p = probabilities[i];
        if !p.is_finite() || !(0.0..=1.0).contains(&p) {
            return Err(ArborError::InvalidFloat {
                context: "probabilities",
                index: i,
                value: p,
            });
        }
        let y = targets[i];
        if !y.is_finite() || !(0.0..=1.0).contains(&y) {
            return Err(ArborError::InvalidFloat {
                context: "targets",
                index: i,
                value: f64::from(y),
            });
        }
        let w = match weights {
            Some(ws) => check_weight(i, ws[i])?,
            None => 1.0,
        };
        if w > 0.0 {
            let p_c = p.clamp(BINARY_INIT_PROB_EPS, 1.0 - BINARY_INIT_PROB_EPS);
            let y64 = f64::from(y);
            let sample_loss = -(y64 * p_c.ln() + (1.0 - y64) * (1.0 - p_c).ln());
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

/// Computes weighted binary classification accuracy using decision threshold `0.5`.
pub fn accuracy(probabilities: &[f64], targets: &[f32], weights: Option<&[f32]>) -> Result<f64> {
    accuracy_at_threshold(probabilities, targets, 0.5, weights)
}

/// Computes weighted binary classification accuracy at an explicit decision `threshold`.
pub fn accuracy_at_threshold(
    probabilities: &[f64],
    targets: &[f32],
    threshold: f64,
    weights: Option<&[f32]>,
) -> Result<f64> {
    const CTX: &str = "metrics::accuracy_at_threshold";
    if !threshold.is_finite() {
        return Err(ArborError::InvalidConfig {
            field: "threshold",
            reason: format!("threshold must be finite, got {threshold}"),
        });
    }
    let n = validate_metric_inputs(CTX, probabilities, targets, weights)?;

    let mut correct_w = 0.0_f64;
    let mut sum_w = 0.0_f64;
    for i in 0..n {
        let p = probabilities[i];
        if !p.is_finite() {
            return Err(ArborError::InvalidFloat {
                context: "probabilities",
                index: i,
                value: p,
            });
        }
        let y = targets[i];
        if !y.is_finite() || !(0.0..=1.0).contains(&y) {
            return Err(ArborError::InvalidFloat {
                context: "targets",
                index: i,
                value: f64::from(y),
            });
        }
        let w = match weights {
            Some(ws) => check_weight(i, ws[i])?,
            None => 1.0,
        };
        let pred_pos = p >= threshold;
        let true_pos = f64::from(y) >= 0.5;
        if pred_pos == true_pos {
            correct_w += w;
        }
        sum_w += w;
    }

    check_positive_weight_sum(sum_w)?;
    Ok(correct_w / sum_w)
}

#[cfg(test)]
mod tests {
    use super::*;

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
}
