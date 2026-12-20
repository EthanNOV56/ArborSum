//! Numerical parity diagnostics and ground-truth evaluation metrics in `f64`.

use arborsum_core::kernels::{
    argmax_abs, dot, inf_norm, l1_norm, l2_diff_norm, l2_norm, linf_diff_norm, neumaier_sum, scal,
    vec_sub_into, widen_f32_to_f64,
};
use arborsum_core::{
    ArborError, Result, check_slice_shape, validate_finite_slice_f32, validate_finite_slice_f64,
};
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

    validate_finite_slice_f64("compute_parity::lhs", lhs)?;
    validate_finite_slice_f64("compute_parity::rhs", rhs)?;

    let n = lhs.len();
    let n_f64 = n as f64;

    let mut diff = vec![0.0_f64; n];
    if let Err(err) = vec_sub_into(&mut diff, lhs, rhs) {
        for (idx, (&a, &b)) in lhs.iter().zip(rhs.iter()).enumerate() {
            let d = a - b;
            if !d.is_finite() {
                return Err(ArborError::InvalidFloat {
                    context: "compute_parity::diff",
                    index: idx,
                    value: d,
                });
            }
        }
        return Err(err);
    }

    let max_abs_diff_index = argmax_abs(&diff)?.unwrap_or(0);
    let max_abs_diff = diff[max_abs_diff_index].abs();

    let sum_abs_diff = l1_norm(&diff);
    let mean_abs_diff = if sum_abs_diff.is_finite() {
        sum_abs_diff / n_f64
    } else {
        diff.iter().map(|&d| d.abs() / n_f64).sum()
    };

    let rmse = if max_abs_diff == 0.0 {
        0.0
    } else if let Ok(norm) = l2_diff_norm(lhs, rhs) {
        norm / n_f64.sqrt()
    } else {
        let sum_scaled_sq: f64 = diff
            .iter()
            .map(|&d| {
                let scaled = d / max_abs_diff;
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

    // Preserve lockstep (target, pred) earliest-index precedence on non-finite errors
    // while using LinearSpan's vectorizable slice validators on the clean fast path.
    let targets_res = validate_finite_slice_f32("eval_regression_metrics::targets", targets);
    let preds_res = validate_finite_slice_f64("eval_regression_metrics::preds", preds);
    match (targets_res, preds_res) {
        (Ok(()), Ok(())) => {}
        (Err(t_err), Ok(())) => return Err(t_err),
        (Ok(()), Err(p_err)) => return Err(p_err),
        (Err(t_err), Err(p_err)) => {
            let t_idx = match &t_err {
                ArborError::InvalidFloat { index, .. } => *index,
                _ => usize::MAX,
            };
            let p_idx = match &p_err {
                ArborError::InvalidFloat { index, .. } => *index,
                _ => usize::MAX,
            };
            return Err(if p_idx < t_idx { p_err } else { t_err });
        }
    }

    let n = targets.len();
    let n_f64 = n as f64;
    let sqrt_n = n_f64.sqrt();

    let mut y_f64 = vec![0.0_f64; n];
    widen_f32_to_f64(targets, &mut y_f64)?;

    let rmse = if let Ok(err_norm) = l2_diff_norm(preds, &y_f64) {
        err_norm / sqrt_n
    } else {
        // Fallback if ||preds - y||_2 itself overflows f64::MAX.
        let mut max_abs_err = 0.0_f64;
        for (&p, &y) in preds.iter().zip(&y_f64) {
            max_abs_err = max_abs_err.max((p - y).abs());
        }
        if max_abs_err == 0.0 || !max_abs_err.is_finite() {
            max_abs_err
        } else {
            let sum_scaled_sq: f64 = preds
                .iter()
                .zip(&y_f64)
                .map(|(&p, &y)| {
                    let s = (p - y) / max_abs_err;
                    s * s
                })
                .sum();
            max_abs_err * (sum_scaled_sq / n_f64).sqrt()
        }
    };

    let mean_y = neumaier_sum(&y_f64)? / n_f64;
    let dy: Vec<f64> = y_f64.iter().map(|&y| y - mean_y).collect();
    let null_rmse = l2_norm(&dy) / sqrt_n;

    let r2 = if null_rmse > 0.0 {
        let ratio = rmse / null_rmse;
        1.0 - ratio * ratio
    } else if rmse == 0.0 {
        1.0
    } else {
        0.0
    };

    Ok(RegressionEvalMetrics {
        count: n,
        rmse,
        null_rmse,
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
    let max_abs = inf_norm(vals);
    if max_abs == 0.0 || !max_abs.is_finite() {
        return None;
    }

    let n_f64 = vals.len() as f64;
    let scaled: Vec<f64> = vals.iter().map(|&v| v / max_abs).collect();
    let mean_u = neumaier_sum(&scaled).ok()? / n_f64;

    let mut centered: Vec<f64> = scaled.into_iter().map(|u| u - mean_u).collect();
    let max_abs_du = inf_norm(&centered);
    if max_abs_du == 0.0 || !max_abs_du.is_finite() {
        return None;
    }

    scal(1.0 / max_abs_du, &mut centered);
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

    let Ok(cov) = dot(&zx, &zy) else {
        return 0.0;
    };
    let denom = l2_norm(&zx) * l2_norm(&zy);
    if denom == 0.0 || !denom.is_finite() {
        0.0
    } else {
        (cov / denom).clamp(-1.0, 1.0)
    }
}

/// Computes the deterministic train/test split row count clamped to `[1, max(1, n_rows - 1)]`.
pub(crate) fn split_train_row_count(n_rows: usize, train_fraction: f64) -> usize {
    ((n_rows as f64) * train_fraction)
        .round()
        .clamp(1.0, (n_rows.saturating_sub(1)).max(1) as f64) as usize
}

/// Computes the exact median of a non-empty mutable `f64` timing/metric sample slice.
pub(crate) fn median_f64(samples: &mut [f64]) -> Result<f64> {
    if samples.is_empty() {
        return Err(ArborError::InvalidData {
            context: "median_f64",
            reason: "cannot compute median of empty timing slice".to_string(),
        });
    }
    samples.sort_by(f64::total_cmp);
    let n = samples.len();
    if n % 2 == 1 {
        Ok(samples[n / 2])
    } else {
        Ok(0.5 * (samples[n / 2 - 1] + samples[n / 2]))
    }
}

/// Computes the maximum absolute difference `max_i |a[i] - b[i]|` via LinearSpan's `linf_diff_norm`.
pub(crate) fn max_abs_diff_f64(a: &[f64], b: &[f64]) -> f64 {
    linf_diff_norm(a, b).unwrap_or(f64::NAN)
}

/// Asserts that two `f64` slices are bit-for-bit identical (`0`-ULP equality).
pub(crate) fn assert_f64_slice_bit_exact(
    context: &'static str,
    lhs: &[f64],
    rhs: &[f64],
) -> Result<()> {
    if lhs.len() != rhs.len() {
        return Err(ArborError::ShapeMismatch {
            context,
            expected: lhs.len(),
            actual: rhs.len(),
        });
    }
    for (idx, (&a, &b)) in lhs.iter().zip(rhs.iter()).enumerate() {
        if a.to_bits() != b.to_bits() {
            return Err(ArborError::InvalidData {
                context,
                reason: format!(
                    "0-ULP mismatch at index {idx}: lhs={a:e} (0x{:016x}) != rhs={b:e} (0x{:016x})",
                    a.to_bits(),
                    b.to_bits()
                ),
            });
        }
    }
    Ok(())
}

/// Evaluates top-1 multiclass classification accuracy from row-major probability matrix `probs`.
pub(crate) fn multiclass_accuracy_from_probs(
    targets: &[f32],
    probs: &[f64],
    num_classes: usize,
) -> Result<f64> {
    const CTX: &str = "multiclass_accuracy_from_probs";
    if targets.is_empty() {
        return Err(ArborError::InvalidData {
            context: CTX,
            reason: "empty targets".to_string(),
        });
    }
    check_slice_shape(CTX, probs.len(), targets.len(), num_classes)?;
    let mut correct = 0usize;
    for (row, &y) in targets.iter().enumerate() {
        let row_probs = &probs[row * num_classes..(row + 1) * num_classes];
        let mut best_k = 0usize;
        let mut best_p = f64::NEG_INFINITY;
        for (k, &p) in row_probs.iter().enumerate() {
            if !p.is_finite() {
                return Err(ArborError::InvalidFloat {
                    context: CTX,
                    index: row * num_classes + k,
                    value: p,
                });
            }
            if p > best_p {
                best_p = p;
                best_k = k;
            }
        }
        if best_k == (y as usize) {
            correct += 1;
        }
    }
    Ok(correct as f64 / targets.len() as f64)
}
