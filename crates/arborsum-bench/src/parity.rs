//! Numerical parity diagnostics and ground-truth evaluation metrics in `f64`.

use arborsum_core::{ArborError, Result};
use serde::{Deserialize, Serialize};

/// Cross-implementation prediction parity statistics computed in IEEE-754 `f64`.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct ParityMetrics {
    /// Number of compared prediction entries.
    pub count: usize,
    /// Maximum absolute elementwise difference `max_i |lhs[i] - rhs[i]|`.
    pub max_abs_diff: f64,
    /// First element index achieving `max_abs_diff`.
    pub max_abs_diff_index: usize,
    /// Mean absolute elementwise difference.
    pub mean_abs_diff: f64,
    /// Root mean squared elementwise difference.
    pub rmse: f64,
    /// Centered two-pass Pearson correlation coefficient in `[-1.0, 1.0]`.
    pub pearson_r: f64,
    /// Tie-averaged midrank Spearman rank correlation coefficient in `[-1.0, 1.0]`.
    pub spearman_rho: f64,
}

/// Regression ground-truth evaluation metrics in `f64`.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct RegressionEvalMetrics {
    /// Number of evaluated samples.
    pub count: usize,
    /// Model root mean squared error.
    pub rmse: f64,
    /// Constant-mean baseline RMSE (`sqrt(Var(y))`).
    pub null_rmse: f64,
    /// Coefficient of determination `1 - MSE / Var(y)` (or `0.0` if targets are constant).
    pub r2: f64,
}

/// Binary classification ground-truth evaluation metrics in `f64`.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct BinaryEvalMetrics {
    /// Number of evaluated samples.
    pub count: usize,
    /// Mean binary cross-entropy (log loss) with `p` clamped to `[1e-15, 1 - 1e-15]`.
    pub logloss: f64,
    /// Classification accuracy at threshold `p >= 0.5`.
    pub accuracy: f64,
    /// Fraction of positive (`1.0`) labels in `targets`.
    pub positive_rate: f64,
}

/// Computes exact `f64` numerical parity statistics between two equal-length prediction slices.
///
/// Rejects empty slices, mismatched lengths, and any `NaN` or `±inf` entry in either slice.
pub fn compute_parity(lhs: &[f64], rhs: &[f64]) -> Result<ParityMetrics> {
    if lhs.len() != rhs.len() {
        return Err(ArborError::ShapeMismatch {
            context: "compute_parity",
            expected: lhs.len(),
            actual: rhs.len(),
        });
    }
    if lhs.is_empty() {
        return Err(ArborError::InvalidData {
            context: "compute_parity",
            reason: "cannot compute parity on empty prediction vectors".to_string(),
        });
    }

    for (idx, &v) in lhs.iter().enumerate() {
        if !v.is_finite() {
            return Err(ArborError::InvalidFloat {
                context: "compute_parity::lhs",
                index: idx,
                value: v,
            });
        }
    }
    for (idx, &v) in rhs.iter().enumerate() {
        if !v.is_finite() {
            return Err(ArborError::InvalidFloat {
                context: "compute_parity::rhs",
                index: idx,
                value: v,
            });
        }
    }

    let n = lhs.len();
    let n_f64 = n as f64;

    let mut max_abs_diff = -1.0f64;
    let mut max_abs_diff_index = 0usize;
    let mut sum_abs_diff = 0.0f64;

    for (idx, (&a, &b)) in lhs.iter().zip(rhs.iter()).enumerate() {
        let diff = a - b;
        if !diff.is_finite() {
            return Err(ArborError::InvalidFloat {
                context: "compute_parity::diff",
                index: idx,
                value: diff,
            });
        }
        let abs_diff = diff.abs();
        if abs_diff > max_abs_diff {
            max_abs_diff = abs_diff;
            max_abs_diff_index = idx;
        }
        sum_abs_diff += abs_diff;
    }

    let mean_abs_diff = if sum_abs_diff.is_finite() {
        sum_abs_diff / n_f64
    } else {
        lhs.iter()
            .zip(rhs.iter())
            .map(|(&a, &b)| (a - b).abs() / n_f64)
            .sum()
    };

    let rmse = if max_abs_diff == 0.0 {
        0.0
    } else {
        let sum_scaled_sq: f64 = lhs
            .iter()
            .zip(rhs.iter())
            .map(|(&a, &b)| {
                let scaled = (a - b) / max_abs_diff;
                scaled * scaled
            })
            .sum();
        max_abs_diff * (sum_scaled_sq / n_f64).sqrt()
    };

    let pearson_r = pearson_correlation(lhs, rhs, max_abs_diff == 0.0);

    let ranks_lhs = compute_midranks(lhs);
    let ranks_rhs = compute_midranks(rhs);
    let spearman_rho = pearson_correlation(&ranks_lhs, &ranks_rhs, max_abs_diff == 0.0);

    Ok(ParityMetrics {
        count: n,
        max_abs_diff,
        max_abs_diff_index,
        mean_abs_diff,
        rmse,
        pearson_r,
        spearman_rho,
    })
}

/// Evaluates root mean squared error (RMSE) in `f64` against finite ground-truth regression targets.
pub fn eval_regression_rmse(targets: &[f32], preds: &[f64]) -> Result<f64> {
    Ok(eval_regression_metrics(targets, preds)?.rmse)
}

/// Evaluates RMSE, constant-mean baseline RMSE, and `R^2` for regression predictions.
pub fn eval_regression_metrics(targets: &[f32], preds: &[f64]) -> Result<RegressionEvalMetrics> {
    if targets.len() != preds.len() {
        return Err(ArborError::ShapeMismatch {
            context: "eval_regression_metrics",
            expected: targets.len(),
            actual: preds.len(),
        });
    }
    if targets.is_empty() {
        return Err(ArborError::InvalidData {
            context: "eval_regression_metrics",
            reason: "cannot evaluate empty target/prediction vectors".to_string(),
        });
    }

    let mut sum_y = 0.0f64;
    let mut sum_sq_err = 0.0f64;

    for (idx, (&y_f32, &p)) in targets.iter().zip(preds.iter()).enumerate() {
        let y = f64::from(y_f32);
        if !y.is_finite() {
            return Err(ArborError::InvalidFloat {
                context: "eval_regression_metrics::targets",
                index: idx,
                value: y,
            });
        }
        if !p.is_finite() {
            return Err(ArborError::InvalidFloat {
                context: "eval_regression_metrics::preds",
                index: idx,
                value: p,
            });
        }
        sum_y += y;
        let err = p - y;
        sum_sq_err += err * err;
    }

    let n = targets.len();
    let n_f64 = n as f64;
    let mean_y = sum_y / n_f64;
    let mut sum_sq_tot = 0.0f64;
    for &y_f32 in targets {
        let dy = f64::from(y_f32) - mean_y;
        sum_sq_tot += dy * dy;
    }

    let mse = sum_sq_err / n_f64;
    let var_y = sum_sq_tot / n_f64;
    let r2 = if var_y > 0.0 {
        1.0 - (mse / var_y)
    } else if mse == 0.0 {
        1.0
    } else {
        0.0
    };

    Ok(RegressionEvalMetrics {
        count: n,
        rmse: mse.sqrt(),
        null_rmse: var_y.sqrt(),
        r2,
    })
}

/// Evaluates binary log-loss and accuracy in `f64` for probabilities in `[0.0, 1.0]`.
///
/// Rejects empty inputs, shape mismatches, non-binary labels, and out-of-range or non-finite
/// probabilities.
pub fn eval_binary_metrics(targets: &[f32], probs: &[f64]) -> Result<BinaryEvalMetrics> {
    const PROB_EPS: f64 = 1e-15;

    if targets.len() != probs.len() {
        return Err(ArborError::ShapeMismatch {
            context: "eval_binary_metrics",
            expected: targets.len(),
            actual: probs.len(),
        });
    }
    if targets.is_empty() {
        return Err(ArborError::InvalidData {
            context: "eval_binary_metrics",
            reason: "cannot evaluate empty target/probability vectors".to_string(),
        });
    }

    let mut sum_logloss = 0.0f64;
    let mut correct: usize = 0;
    let mut positives: usize = 0;

    for (idx, (&y_f32, &prob)) in targets.iter().zip(probs.iter()).enumerate() {
        let y = f64::from(y_f32);
        if !y.is_finite() || (y != 0.0 && y != 1.0) {
            return Err(ArborError::InvalidData {
                context: "eval_binary_metrics::targets",
                reason: format!("target at index {idx} must be 0.0 or 1.0, got {y}"),
            });
        }
        if !prob.is_finite() || !(0.0..=1.0).contains(&prob) {
            return Err(ArborError::InvalidFloat {
                context: "eval_binary_metrics::probs",
                index: idx,
                value: prob,
            });
        }

        let is_pos = y == 1.0;
        if is_pos {
            positives += 1;
        }
        if (prob >= 0.5) == is_pos {
            correct += 1;
        }

        let p_clamped = prob.clamp(PROB_EPS, 1.0 - PROB_EPS);
        let loss = if is_pos {
            -p_clamped.ln()
        } else {
            -(1.0 - p_clamped).ln()
        };
        sum_logloss += loss;
    }

    let n = targets.len();
    let n_f64 = n as f64;
    Ok(BinaryEvalMetrics {
        count: n,
        logloss: sum_logloss / n_f64,
        accuracy: correct as f64 / n_f64,
        positive_rate: positives as f64 / n_f64,
    })
}

/// Computes exact 1-based tie-averaged midranks for a finite slice.
pub fn compute_midranks(values: &[f64]) -> Vec<f64> {
    let n = values.len();
    let mut order: Vec<usize> = (0..n).collect();
    order.sort_by(|&a, &b| {
        let va = if values[a] == 0.0 { 0.0 } else { values[a] };
        let vb = if values[b] == 0.0 { 0.0 } else { values[b] };
        va.total_cmp(&vb).then_with(|| a.cmp(&b))
    });

    let mut ranks = vec![0.0f64; n];
    let mut start = 0usize;
    while start < n {
        let v_start = values[order[start]];
        let mut end = start + 1;
        while end < n && values[order[end]] == v_start {
            end += 1;
        }
        // 1-based positions span (start + 1)..=end, so midrank = (start + 1 + end) / 2.
        let avg_rank = ((start + 1) as f64 + end as f64) * 0.5;
        for &orig_idx in &order[start..end] {
            ranks[orig_idx] = avg_rank;
        }
        start = end;
    }
    ranks
}

fn normalize_centered(vals: &[f64]) -> Option<Vec<f64>> {
    let max_abs = vals.iter().fold(0.0f64, |acc, &v| acc.max(v.abs()));
    if max_abs == 0.0 || !max_abs.is_finite() {
        return None;
    }

    let n_f64 = vals.len() as f64;
    let scaled: Vec<f64> = vals.iter().map(|&v| v / max_abs).collect();
    let mean_u = scaled.iter().copied().sum::<f64>() / n_f64;

    let mut centered = Vec::with_capacity(vals.len());
    let mut max_abs_du = 0.0f64;
    for u in scaled {
        let du = u - mean_u;
        max_abs_du = max_abs_du.max(du.abs());
        centered.push(du);
    }

    if max_abs_du == 0.0 || !max_abs_du.is_finite() {
        return None;
    }

    for du in &mut centered {
        *du /= max_abs_du;
    }
    Some(centered)
}

fn pearson_correlation(xs: &[f64], ys: &[f64], exact_identical: bool) -> f64 {
    let x0 = xs[0];
    let x_const = xs.iter().all(|&x| x == x0);
    let y0 = ys[0];
    let y_const = ys.iter().all(|&y| y == y0);

    if x_const || y_const {
        return if x_const && y_const && exact_identical {
            1.0
        } else {
            0.0
        };
    }

    let (Some(zx), Some(zy)) = (normalize_centered(xs), normalize_centered(ys)) else {
        return 0.0;
    };

    let mut cov = 0.0f64;
    let mut var_x = 0.0f64;
    let mut var_y = 0.0f64;

    for (&dx, &dy) in zx.iter().zip(zy.iter()) {
        cov += dx * dy;
        var_x += dx * dx;
        var_y += dy * dy;
    }

    let denom = var_x.sqrt() * var_y.sqrt();
    if denom == 0.0 || !denom.is_finite() {
        0.0
    } else {
        (cov / denom).clamp(-1.0, 1.0)
    }
}
