//! Exact split-gain mathematics, `path_smooth`, missing-value routing, and total-order tie-breaking.
//!
//! Neutralizes upstream C++ split-finding defects:
//! - **Trap T2:** Uses exact integer `u32` bin sample counts (never Hessian-interpolated `RoundInt`).
//! - **Trap T5:** Evaluates exact `-2 * obj(w) = -(2 G w + (H + lambda) w^2 + 2 alpha |w|)` when
//!   `max_delta_step` or `path_smooth` is active, and evaluates parent gain at the parent's actual
//!   weight `w_parent` without double-smoothing.
//! - **Trap T6:** Rejects non-finite gains and relative floating-point noise
//!   `<= min_split_gain.max(64 * EPS * |J_parent|)` with a strict total-order tie-breaker
//!   `(gain DESC, feature ASC, threshold_bin ASC, default_left DESC)`.
//! - **Trap T7:** Single-pass forward finite prefix scan using exact `meta.has_missing && counts[mb] > 0`,
//!   majority unseen-`NaN` routing (`default_left = left_cnt >= right_cnt`) when `miss_cnt == 0`,
//!   and explicit `{all finite} vs {NaN}` isolation at `threshold_bin = k_fin - 1` (`threshold = +inf`,
//!   `default_left = false`).

#![forbid(unsafe_code)]

use arborsum_core::config::{RegularizationConfig, TreeGrowthConfig};
use arborsum_core::dataset::FeatureColumnMeta;
use arborsum_core::types::HistBin;

/// `2^20` magnitude cancellation threshold matching `arborsum_core::kernels::histogram`.
const SCALAR_CANCELLATION_RATIO: f64 = 1_048_576.0;

/// Winning split candidate for a single leaf node.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct CandidateSplit {
    /// Pre-threshold split loss reduction `-2 * delta_obj` (`> 0.0`, finite).
    pub gain: f64,
    /// Zero-based logical feature index.
    pub feature: usize,
    /// Inclusive upper-bound bin index for numerical left routing (`bin <= threshold_bin`).
    pub threshold_bin: u16,
    /// Routing direction for `missing_bin` and unseen inference `NaN`s (`true` => left).
    pub default_left: bool,
    /// Unshrunk optimal/smoothed left-child leaf weight (prior to `* learning_rate`).
    pub left_weight: f64,
    /// Unshrunk optimal/smoothed right-child leaf weight (prior to `* learning_rate`).
    pub right_weight: f64,
    /// Exact left-child `(sum_grad, sum_hess)` in `f64`.
    pub left_sum: HistBin,
    /// Exact right-child `(sum_grad, sum_hess)` in `f64`.
    pub right_sum: HistBin,
    /// Exact left-child sample count (`>= min_child_samples`).
    pub left_count: u32,
    /// Exact right-child sample count (`>= min_child_samples`).
    pub right_count: u32,
}

impl CandidateSplit {
    /// Strict total-order tie-breaking comparator:
    /// `(gain DESC, feature ASC, threshold_bin ASC, default_left DESC)`.
    ///
    /// Never allows a non-finite (`NaN`/`±inf`) candidate to beat a finite candidate.
    #[inline]
    pub fn is_better_than(&self, other: &Self) -> bool {
        if !self.gain.is_finite() {
            return false;
        }
        if !other.gain.is_finite() {
            return true;
        }
        if self.gain != other.gain {
            self.gain > other.gain
        } else {
            (self.feature, self.threshold_bin, !self.default_left)
                < (other.feature, other.threshold_bin, !other.default_left)
        }
    }
}

/// Canonicalizes `-0.0` to `+0.0` while preserving all other IEEE-754 bit patterns.
#[inline]
pub(crate) fn canonicalize_zero(v: f64) -> f64 {
    if v == 0.0 { 0.0 } else { v }
}

/// L1 soft-thresholding operator `T_alpha(G)`.
#[inline]
pub fn soft_threshold_l1(sum_grad: f64, reg_alpha: f64) -> f64 {
    if sum_grad > reg_alpha {
        sum_grad - reg_alpha
    } else if sum_grad < -reg_alpha {
        sum_grad + reg_alpha
    } else {
        0.0
    }
}

/// Computes the unshrunk optimal/clamped/path-smoothed leaf weight `w`.
///
/// - Pass `parent_weight = None` for the root node (no `path_smooth` blending on root).
/// - Pass `parent_weight = Some(w_parent)` for non-root child nodes.
#[inline]
pub fn compute_leaf_weight(
    sum: HistBin,
    count: u32,
    reg: &RegularizationConfig,
    parent_weight: Option<f64>,
) -> f64 {
    let denom = sum.sum_hess + reg.reg_lambda;
    let w_raw = if denom <= 0.0 {
        0.0
    } else {
        -soft_threshold_l1(sum.sum_grad, reg.reg_alpha) / denom
    };
    let w_clamp = match reg.max_delta_step {
        Some(step) => w_raw.clamp(-step, step),
        None => w_raw,
    };
    let w = match parent_weight {
        Some(pw) if reg.path_smooth > 0.0 => {
            let c = f64::from(count);
            (c * w_clamp + reg.path_smooth * pw) / (c + reg.path_smooth)
        }
        _ => w_clamp,
    };
    canonicalize_zero(w)
}

/// Closed-form unconstrained leaf gain `T_alpha(G)^2 / (H + lambda)` (exact when
/// `max_delta_step.is_none() && path_smooth == 0.0`).
#[inline]
pub fn leaf_gain_unconstrained(sum: HistBin, reg: &RegularizationConfig) -> f64 {
    let denom = sum.sum_hess + reg.reg_lambda;
    if denom <= 0.0 {
        return 0.0;
    }
    let sg = soft_threshold_l1(sum.sum_grad, reg.reg_alpha);
    (sg * sg) / denom
}

/// Exact `-2 * obj(w) = -(2 G w + (H + lambda) w^2 + 2 alpha |w|)` leaf gain evaluated at
/// the actual leaf weight `weight`.
///
/// Exact under arbitrary combinations of `reg_alpha`, `reg_lambda`, `max_delta_step`, and
/// `path_smooth`, avoiding LightGBM's L1 + `path_smooth` sign/zero-drop defect (Trap T5).
#[inline]
pub fn leaf_gain_given_weight(sum: HistBin, reg: &RegularizationConfig, weight: f64) -> f64 {
    -(2.0 * sum.sum_grad * weight
        + (sum.sum_hess + reg.reg_lambda) * weight * weight
        + 2.0 * reg.reg_alpha * weight.abs())
}

/// Evaluates leaf gain using the closed-form formula when unconstrained and the exact
/// `-2 * obj(w)` formula whenever `max_delta_step` or `path_smooth` is active.
#[inline]
pub fn leaf_gain(sum: HistBin, reg: &RegularizationConfig, weight: f64) -> f64 {
    if reg.max_delta_step.is_none() && reg.path_smooth == 0.0 {
        leaf_gain_unconstrained(sum, reg)
    } else {
        leaf_gain_given_weight(sum, reg, weight)
    }
}

/// Checks whether scalar `parent - left` suffered negative Hessian or `> 20`-bit cancellation.
#[inline]
fn scalar_diff_cancelled(parent: HistBin, left: HistBin, diff: HistBin) -> bool {
    let dg = diff.sum_grad;
    let dh = diff.sum_hess;
    if !dg.is_finite() || !dh.is_finite() || dh < 0.0 {
        return true;
    }
    if parent.sum_hess > 0.0 && parent.sum_hess > SCALAR_CANCELLATION_RATIO * dh {
        return true;
    }
    let mg = parent.sum_grad.abs().max(left.sum_grad.abs());
    mg > SCALAR_CANCELLATION_RATIO * dg.abs().max(dh.max(0.0).sqrt())
}

/// Computes `right_sum = parent_sum - left_sum`, falling back to direct summation of the right
/// histogram suffix `hist[right_start..k_fin]` (plus optional `miss_bin`) whenever scalar
/// subtraction experiences `> 20`-bit cancellation (e.g., `1e12` vs `1.0` outlier weights).
#[inline]
fn right_sum_guarded(
    parent_sum: HistBin,
    left_sum: HistBin,
    hist: &[HistBin],
    counts: &[u32],
    right_start: usize,
    k_fin: usize,
    right_miss: Option<HistBin>,
) -> HistBin {
    let diff = HistBin::subtract(parent_sum, left_sum);
    if !scalar_diff_cancelled(parent_sum, left_sum, diff) {
        return diff;
    }
    let mut exact = HistBin::zero();
    for b in right_start..k_fin {
        if counts[b] > 0 {
            exact.add_assign(hist[b]);
        }
    }
    if let Some(mb) = right_miss {
        exact.add_assign(mb);
    }
    exact
}

/// Evaluates all valid numerical thresholds for `feature` in a single forward finite prefix pass.
///
/// Returns `Some(best)` iff at least one split satisfies exact `min_child_samples`,
/// `min_child_weight`, finite positive Hessians, and exceeds the relative floating-point noise
/// floor `min_split_gain.max(64 * f64::EPSILON * |parent_gain|)`.
#[allow(clippy::too_many_arguments)]
pub fn evaluate_numerical_feature_split(
    feature: usize,
    meta: &FeatureColumnMeta,
    hist: &[HistBin],
    counts: &[u32],
    parent_sum: HistBin,
    parent_count: u32,
    parent_weight: f64,
    growth: &TreeGrowthConfig,
    reg: &RegularizationConfig,
) -> Option<CandidateSplit> {
    if meta.is_trivial || meta.num_bins <= 1 {
        return None;
    }
    let nb = usize::from(meta.num_bins);
    if hist.len() < nb || counts.len() < nb {
        return None;
    }
    let k_fin = usize::from(meta.num_non_missing_bins());
    if k_fin == 0 {
        return None;
    }
    if parent_count < growth.min_child_samples.saturating_mul(2)
        || !parent_sum.sum_grad.is_finite()
        || !parent_sum.sum_hess.is_finite()
        || parent_sum.sum_hess <= 0.0
        || !parent_weight.is_finite()
    {
        return None;
    }

    let (miss_bin, miss_cnt) = if meta.has_missing {
        let mb = nb - 1;
        (hist[mb], counts[mb])
    } else {
        (HistBin::zero(), 0)
    };
    let total_fin_cnt = parent_count.saturating_sub(miss_cnt);

    let parent_gain = leaf_gain(parent_sum, reg, parent_weight);
    if !parent_gain.is_finite() {
        return None;
    }
    let gain_threshold = growth
        .min_split_gain
        .max(64.0 * f64::EPSILON * parent_gain.abs());

    let mut best: Option<CandidateSplit> = None;

    let eval_candidate = |best: &mut Option<CandidateSplit>,
                          threshold_bin: u16,
                          default_left: bool,
                          left_sum: HistBin,
                          left_cnt: u32,
                          right_sum: HistBin,
                          right_cnt: u32| {
        if left_cnt < growth.min_child_samples || right_cnt < growth.min_child_samples {
            return;
        }
        if !left_sum.sum_grad.is_finite()
            || !left_sum.sum_hess.is_finite()
            || !right_sum.sum_grad.is_finite()
            || !right_sum.sum_hess.is_finite()
        {
            return;
        }
        if left_sum.sum_hess <= 0.0
            || right_sum.sum_hess <= 0.0
            || left_sum.sum_hess < growth.min_child_weight
            || right_sum.sum_hess < growth.min_child_weight
        {
            return;
        }

        let left_weight = compute_leaf_weight(left_sum, left_cnt, reg, Some(parent_weight));
        let right_weight = compute_leaf_weight(right_sum, right_cnt, reg, Some(parent_weight));
        if !left_weight.is_finite() || !right_weight.is_finite() {
            return;
        }

        let left_gain = leaf_gain(left_sum, reg, left_weight);
        let right_gain = leaf_gain(right_sum, reg, right_weight);
        let gain = left_gain + right_gain - parent_gain;
        if !gain.is_finite() || gain <= gain_threshold {
            return;
        }

        let cand = CandidateSplit {
            gain,
            feature,
            threshold_bin,
            default_left,
            left_weight,
            right_weight,
            left_sum,
            right_sum,
            left_count: left_cnt,
            right_count: right_cnt,
        };
        if best.as_ref().is_none_or(|b| cand.is_better_than(b)) {
            *best = Some(cand);
        }
    };

    let mut fin_l_sum = HistBin::zero();
    let mut fin_l_cnt = 0u32;

    for t in 0..k_fin.saturating_sub(1) {
        let c = counts[t];
        if c == 0 {
            continue;
        }
        fin_l_sum.add_assign(hist[t]);
        fin_l_cnt = fin_l_cnt.saturating_add(c);

        // Interior thresholds only split non-empty finite subsets; pure `{all finite} vs {NaN}`
        // isolation is evaluated cleanly below at `t = k_fin - 1` (`threshold = +inf`).
        if fin_l_cnt == 0 || fin_l_cnt >= total_fin_cnt {
            continue;
        }

        let tb = t as u16;
        if miss_cnt == 0 {
            let Some(right_cnt) = parent_count.checked_sub(fin_l_cnt) else {
                continue;
            };
            let right_sum =
                right_sum_guarded(parent_sum, fin_l_sum, hist, counts, t + 1, k_fin, None);
            let default_left = fin_l_cnt >= right_cnt;
            eval_candidate(
                &mut best,
                tb,
                default_left,
                fin_l_sum,
                fin_l_cnt,
                right_sum,
                right_cnt,
            );
        } else {
            // Direction 1: route missing values LEFT (`default_left = true`).
            let left_cnt_dl = fin_l_cnt.saturating_add(miss_cnt);
            if let Some(right_cnt_dl) = parent_count.checked_sub(left_cnt_dl) {
                let mut left_sum_dl = fin_l_sum;
                left_sum_dl.add_assign(miss_bin);
                let right_sum_dl =
                    right_sum_guarded(parent_sum, left_sum_dl, hist, counts, t + 1, k_fin, None);
                eval_candidate(
                    &mut best,
                    tb,
                    true,
                    left_sum_dl,
                    left_cnt_dl,
                    right_sum_dl,
                    right_cnt_dl,
                );
            }

            // Direction 2: route missing values RIGHT (`default_left = false`).
            if let Some(right_cnt_dr) = parent_count.checked_sub(fin_l_cnt) {
                let right_sum_dr = right_sum_guarded(
                    parent_sum,
                    fin_l_sum,
                    hist,
                    counts,
                    t + 1,
                    k_fin,
                    Some(miss_bin),
                );
                eval_candidate(
                    &mut best,
                    tb,
                    false,
                    fin_l_sum,
                    fin_l_cnt,
                    right_sum_dr,
                    right_cnt_dr,
                );
            }
        }
    }

    // Boundary threshold `t = k_fin - 1` (`upper_bounds[k_fin - 1] == f64::INFINITY`):
    // isolates `{all finite}` (LEFT) vs `{NaN}` (RIGHT) with `default_left = false`.
    if miss_cnt > 0 && total_fin_cnt > 0 {
        let last_fin = k_fin - 1;
        if counts[last_fin] > 0 {
            fin_l_sum.add_assign(hist[last_fin]);
            fin_l_cnt = fin_l_cnt.saturating_add(counts[last_fin]);
        }
        if fin_l_cnt > 0 {
            eval_candidate(
                &mut best,
                last_fin as u16,
                false,
                fin_l_sum,
                fin_l_cnt,
                miss_bin,
                miss_cnt,
            );
        }
    }

    best
}

#[cfg(test)]
mod tests {
    use super::*;
    use arborsum_core::arena::PerThreadScratch;
    use arborsum_core::config::TreeGrowthPolicy;
    use arborsum_core::parallel::ThreadPool;
    use arborsum_core::types::FeatureKind;

    fn numerical_meta(num_bins: u16, has_missing: bool) -> FeatureColumnMeta {
        FeatureColumnMeta {
            kind: FeatureKind::Numerical,
            num_bins,
            default_bin: 0,
            most_freq_bin: 0,
            missing_bin: if has_missing {
                Some(num_bins - 1)
            } else {
                None
            },
            has_missing,
            is_trivial: num_bins == 1,
            sparse_rate: 0.5,
        }
    }

    fn permissive_growth(min_child_samples: u32, min_child_weight: f64) -> TreeGrowthConfig {
        TreeGrowthConfig {
            policy: TreeGrowthPolicy::LeafWise {
                num_leaves: 31,
                max_depth: None,
            },
            min_child_samples,
            min_child_weight,
            min_split_gain: 0.0,
        }
    }

    // M3-T18: Closed-form analytic split gain, L1/L2, max_delta_step, path_smooth (Trap T5 fix),
    // and relative noise floor rejection on constant target (Trap T6 fix).
    #[test]
    fn m3_t18_analytic_gain_l1_l2_max_delta_step_path_smooth_and_noise_floor() {
        // (a) 2-bin exact closed-form check with L1 + L2 soft-thresholding.
        let meta2 = numerical_meta(2, false);
        let hist2 = [
            HistBin {
                sum_grad: -10.0,
                sum_hess: 10.0,
            },
            HistBin {
                sum_grad: 2.0,
                sum_hess: 10.0,
            },
        ];
        let counts2 = [10u32, 10u32];
        let parent_sum = HistBin {
            sum_grad: -8.0,
            sum_hess: 20.0,
        };
        let parent_cnt = 20u32;

        // With reg_alpha = 3.0, reg_lambda = 2.0:
        // Bin 0: G=-10, |G|>3 => T=-7, w_L = 7/12, J_L = 49/12
        // Bin 1: G=2, |G|<=3 => T=0,  w_R = 0.0,  J_R = 0.0
        // Parent: G=-8 => T=-5, w_P = 5/22, J_P = 25/22
        // Expected gain = 49/12 + 0 - 25/22
        let reg_l1_l2 = RegularizationConfig {
            reg_alpha: 3.0,
            reg_lambda: 2.0,
            ..RegularizationConfig::default()
        };
        let growth = permissive_growth(2, 0.0);
        let pw = compute_leaf_weight(parent_sum, parent_cnt, &reg_l1_l2, None);
        assert!((pw - (5.0 / 22.0)).abs() < 1e-15);

        let split = evaluate_numerical_feature_split(
            0, &meta2, &hist2, &counts2, parent_sum, parent_cnt, pw, &growth, &reg_l1_l2,
        )
        .unwrap();
        assert_eq!(split.threshold_bin, 0);
        assert!((split.left_weight - (7.0 / 12.0)).abs() < 1e-15);
        assert_eq!(split.right_weight, 0.0);
        let expected_gain = 49.0 / 12.0 - 25.0 / 22.0;
        assert!((split.gain - expected_gain).abs() < 1e-14);

        // (b) LightGBM Trap T5 regression: BOTH reg_alpha > 0 AND path_smooth > 0
        // with |G_R| <= reg_alpha and parent_weight != 0!
        // Here Bin 1 has G_R = +2.0 (<= alpha = 3.0) so w_raw_R = 0, but path_smooth = 10.0
        // blends w_R = (10 * 0 + 10 * pw) / (10 + 10) = 0.5 * pw > 0!
        // Because G_R > 0 and w_R > 0, BOTH 2*G_R*w_R and 2*alpha*|w_R| are positive penalties,
        // making J_R strictly NEGATIVE! LightGBM drops both terms and overestimates J_R!
        let reg_smooth = RegularizationConfig {
            reg_alpha: 3.0,
            reg_lambda: 2.0,
            path_smooth: 10.0,
            max_delta_step: Some(0.5),
            ..RegularizationConfig::default()
        };
        // Parent is root -> unsmoothed, clamped to 0.5 (5/22 < 0.5 -> unchanged).
        let pw_s = compute_leaf_weight(parent_sum, parent_cnt, &reg_smooth, None);
        assert!((pw_s - (5.0 / 22.0)).abs() < 1e-15);

        // Left child: w_raw_L = 7/12 = 0.58333... -> clamped to 0.5 -> smoothed with pw_s:
        let expected_wl = (10.0 * 0.5 + 10.0 * pw_s) / 20.0;
        // Right child: w_raw_R = 0.0 -> clamped to 0.0 -> smoothed with pw_s:
        let expected_wr = (10.0 * 0.0 + 10.0 * pw_s) / 20.0;

        let exact_obj_gain = |s: HistBin, w: f64| -> f64 {
            -(2.0 * s.sum_grad * w + (s.sum_hess + 2.0) * w * w + 2.0 * 3.0 * w.abs())
        };
        let expected_jp = exact_obj_gain(parent_sum, pw_s);
        let expected_jl = exact_obj_gain(hist2[0], expected_wl);
        let expected_jr = exact_obj_gain(hist2[1], expected_wr);
        assert!(
            expected_jr < 0.0,
            "right gain must be strictly negative under L1 + path_smooth"
        );
        let expected_smooth_gain = expected_jl + expected_jr - expected_jp;

        let split_smooth = evaluate_numerical_feature_split(
            0,
            &meta2,
            &hist2,
            &counts2,
            parent_sum,
            parent_cnt,
            pw_s,
            &growth,
            &reg_smooth,
        )
        .unwrap();
        assert!((split_smooth.left_weight - expected_wl).abs() < 1e-15);
        assert!((split_smooth.right_weight - expected_wr).abs() < 1e-15);
        assert!((split_smooth.gain - expected_smooth_gain).abs() < 1e-14);

        // (c) 4-bin hand-verified split choosing exact optimal cut t=1 and rejecting constant-target noise.
        let meta4 = numerical_meta(4, false);
        let hist4 = [
            HistBin {
                sum_grad: -4.0,
                sum_hess: 4.0,
            },
            HistBin {
                sum_grad: -4.0,
                sum_hess: 4.0,
            },
            HistBin {
                sum_grad: 4.0,
                sum_hess: 4.0,
            },
            HistBin {
                sum_grad: 4.0,
                sum_hess: 4.0,
            },
        ];
        let counts4 = [4u32; 4];
        let p4 = HistBin {
            sum_grad: 0.0,
            sum_hess: 16.0,
        };
        let reg0 = RegularizationConfig::default();
        let best4 = evaluate_numerical_feature_split(
            0, &meta4, &hist4, &counts4, p4, 16, 0.0, &growth, &reg0,
        )
        .unwrap();
        assert_eq!(best4.threshold_bin, 1);
        // L=(-8, 8) -> J_L=8, R=(8, 8) -> J_R=8, P=(0, 16) -> J_P=0 => gain = 16.0
        assert!((best4.gain - 16.0).abs() < 1e-14);

        // Constant target with 1-ULP floating-point noise must be rejected by the 64*EPS*|J_P| floor.
        let noisy_g = 1.0e5_f64;
        let hist_const = [
            HistBin {
                sum_grad: noisy_g + 1e-11,
                sum_hess: 10.0,
            },
            HistBin {
                sum_grad: noisy_g - 1e-11,
                sum_hess: 10.0,
            },
        ];
        let p_const = HistBin {
            sum_grad: 2.0 * noisy_g,
            sum_hess: 20.0,
        };
        let pw_c = compute_leaf_weight(p_const, 20, &reg0, None);
        assert!(
            evaluate_numerical_feature_split(
                0,
                &meta2,
                &hist_const,
                &counts2,
                p_const,
                20,
                pw_c,
                &growth,
                &reg0,
            )
            .is_none(),
            "spurious FP noise <= 64*EPS*|J_P| must be rejected"
        );

        // Trap T6: NaN candidate must NEVER beat a finite candidate in CandidateSplit::is_better_than.
        let valid = CandidateSplit {
            gain: 1.0,
            feature: 5,
            threshold_bin: 2,
            default_left: true,
            left_weight: 0.1,
            right_weight: -0.1,
            left_sum: HistBin::zero(),
            right_sum: HistBin::zero(),
            left_count: 10,
            right_count: 10,
        };
        let nan_split = CandidateSplit {
            gain: f64::NAN,
            feature: 0, // smaller feature index — triggers XGBoost NeedReplace bug!
            ..valid
        };
        assert!(!nan_split.is_better_than(&valid));
        assert!(valid.is_better_than(&nan_split));
    }

    // M3-T19: Missing-value left-vs-right, `{all finite} vs {NaN}` isolation (including 2-bin
    // constant-finite + NaN column), and majority unseen-NaN routing when count_miss == 0.
    #[test]
    fn m3_t19_missing_value_routing_and_all_finite_vs_nan_isolation() {
        let growth = permissive_growth(5, 0.0);
        let reg = RegularizationConfig::default();

        // Case 1: Constant finite + NaN (2-bin column: bin 0 = finite, bin 1 = missing).
        // Finite rows (n=50): y = 0.0 -> g = +1.0 each (relative to mean 1.0), sum_g = +50, H = 50.
        // NaN rows (n=10): y = +5.0 -> g = -5.0 each, sum_g = -50, H = 10.
        let meta_2bin_miss = numerical_meta(2, true);
        let hist_2bin = [
            HistBin {
                sum_grad: 50.0,
                sum_hess: 50.0,
            },
            HistBin {
                sum_grad: -50.0,
                sum_hess: 10.0,
            },
        ];
        let cnt_2bin = [50u32, 10u32];
        let p_2bin = HistBin {
            sum_grad: 0.0,
            sum_hess: 60.0,
        };
        let s_2bin = evaluate_numerical_feature_split(
            0,
            &meta_2bin_miss,
            &hist_2bin,
            &cnt_2bin,
            p_2bin,
            60,
            0.0,
            &growth,
            &reg,
        )
        .unwrap();
        // Must pick boundary bin 0 (upper_bounds[0] == +inf) with default_left = false.
        assert_eq!(s_2bin.threshold_bin, 0);
        assert!(!s_2bin.default_left);
        assert_eq!(s_2bin.left_count, 50);
        assert_eq!(s_2bin.right_count, 10);

        // Case 2: Multi-bin finite column (3 finite bins + 1 missing bin) where all finite rows
        // have mean 0 and NaN rows have target +5 -> must isolate {all finite} vs {NaN} at
        // threshold_bin = 2 (k_fin - 1 -> upper_bounds[2] == +inf), default_left = false.
        let meta_4bin_miss = numerical_meta(4, true);
        let hist_iso = [
            HistBin {
                sum_grad: 15.0,
                sum_hess: 15.0,
            },
            HistBin {
                sum_grad: 20.0,
                sum_hess: 20.0,
            },
            HistBin {
                sum_grad: 15.0,
                sum_hess: 15.0,
            },
            HistBin {
                sum_grad: -50.0,
                sum_hess: 10.0,
            },
        ];
        let cnt_iso = [15u32, 20, 15, 10];
        let s_iso = evaluate_numerical_feature_split(
            0,
            &meta_4bin_miss,
            &hist_iso,
            &cnt_iso,
            p_2bin,
            60,
            0.0,
            &growth,
            &reg,
        )
        .unwrap();
        assert_eq!(s_iso.threshold_bin, 2);
        assert!(!s_iso.default_left);
        assert_eq!(s_iso.left_count, 50);
        assert_eq!(s_iso.right_count, 10);

        // Case 3: Missing values match LEFT finite bin (bin 0 has target +3, bin 1 has target -3,
        // NaN has target +3) -> must route missing LEFT (`default_left = true`, threshold_bin = 0).
        let meta_3bin_miss = numerical_meta(3, true);
        let hist_ml = [
            HistBin {
                sum_grad: -30.0,
                sum_hess: 10.0,
            },
            HistBin {
                sum_grad: 60.0,
                sum_hess: 20.0,
            },
            HistBin {
                sum_grad: -30.0,
                sum_hess: 10.0,
            },
        ];
        let cnt_ml = [10u32, 20, 10];
        let p_ml = HistBin {
            sum_grad: 0.0,
            sum_hess: 40.0,
        };
        let s_ml = evaluate_numerical_feature_split(
            0,
            &meta_3bin_miss,
            &hist_ml,
            &cnt_ml,
            p_ml,
            40,
            0.0,
            &growth,
            &reg,
        )
        .unwrap();
        assert_eq!(s_ml.threshold_bin, 0);
        assert!(s_ml.default_left);
        assert_eq!(s_ml.left_count, 20);
        assert_eq!(s_ml.right_count, 20);

        // Case 4: Missing values match RIGHT finite bin -> must route missing RIGHT (`default_left = false`).
        let hist_mr = [
            HistBin {
                sum_grad: 60.0,
                sum_hess: 20.0,
            },
            HistBin {
                sum_grad: -30.0,
                sum_hess: 10.0,
            },
            HistBin {
                sum_grad: -30.0,
                sum_hess: 10.0,
            },
        ];
        let cnt_mr = [20u32, 10, 10];
        let s_mr = evaluate_numerical_feature_split(
            0,
            &meta_3bin_miss,
            &hist_mr,
            &cnt_mr,
            p_ml,
            40,
            0.0,
            &growth,
            &reg,
        )
        .unwrap();
        assert_eq!(s_mr.threshold_bin, 0);
        assert!(!s_mr.default_left);
        assert_eq!(s_mr.left_count, 20);
        assert_eq!(s_mr.right_count, 20);

        // Case 5: count_miss == 0 -> majority-child routing `default_left == (left_count >= right_count)`.
        let hist_no_miss_left_maj = [
            HistBin {
                sum_grad: -30.0,
                sum_hess: 30.0,
            },
            HistBin {
                sum_grad: 30.0,
                sum_hess: 10.0,
            },
            HistBin::zero(),
        ];
        let cnt_left_maj = [30u32, 10, 0];
        let s_lm = evaluate_numerical_feature_split(
            0,
            &meta_3bin_miss,
            &hist_no_miss_left_maj,
            &cnt_left_maj,
            p_ml,
            40,
            0.0,
            &growth,
            &reg,
        )
        .unwrap();
        assert!(s_lm.default_left);
        assert_eq!(s_lm.left_count, 30);
        assert_eq!(s_lm.right_count, 10);

        let hist_no_miss_right_maj = [
            HistBin {
                sum_grad: -30.0,
                sum_hess: 10.0,
            },
            HistBin {
                sum_grad: 30.0,
                sum_hess: 30.0,
            },
            HistBin::zero(),
        ];
        let cnt_right_maj = [10u32, 30, 0];
        let s_rm = evaluate_numerical_feature_split(
            0,
            &meta_3bin_miss,
            &hist_no_miss_right_maj,
            &cnt_right_maj,
            p_ml,
            40,
            0.0,
            &growth,
            &reg,
        )
        .unwrap();
        assert!(!s_rm.default_left);
        assert_eq!(s_rm.left_count, 10);
        assert_eq!(s_rm.right_count, 30);
    }

    // M3-T20: Exact min_child_samples under heterogeneous Hessians (proving fix for LightGBM Trap T2).
    #[test]
    fn m3_t20_exact_min_child_samples_under_heterogeneous_hessians() {
        let meta = numerical_meta(2, false);
        // Binary log-loss leaf:
        // Bin 0: 99 saturated confident rows (p=0.9999 -> h ≈ 1e-4 each, total H = 99e-4 = 0.0099)
        // Bin 1: 1 uncertain row (p=0.5 -> h = 0.25, g = -0.5)
        // LightGBM's fake `RoundInt(0.25 * 100 / 0.2599)` hallucinates 96 rows in Bin 1!
        let hist = [
            HistBin {
                sum_grad: 0.0099,
                sum_hess: 0.0099,
            },
            HistBin {
                sum_grad: -0.5,
                sum_hess: 0.25,
            },
        ];
        let counts = [99u32, 1u32];
        let parent_sum = HistBin {
            sum_grad: 0.0099 - 0.5,
            sum_hess: 0.0099 + 0.25,
        };
        let growth = permissive_growth(10, 0.0);
        let reg = RegularizationConfig::default();
        let pw = compute_leaf_weight(parent_sum, 100, &reg, None);

        let split = evaluate_numerical_feature_split(
            0, &meta, &hist, &counts, parent_sum, 100, pw, &growth, &reg,
        );
        assert!(
            split.is_none(),
            "1-row bin must be rejected under min_child_samples=10 despite large Hessian"
        );
    }

    // M3-T21: Total-order tie-breaking across 1, 2, 4, and 8 threads.
    #[test]
    fn m3_t21_total_order_tie_breaking_across_threads() {
        let meta = numerical_meta(4, false);
        // Symmetric 4-bin histogram where threshold_bin=0 and threshold_bin=2 yield identical gain,
        // and threshold_bin=1 has strictly smaller gain.
        // Bin 0: g=-10, h=10; Bin 1: g=+5, h=10; Bin 2: g=-5, h=10; Bin 3: g=+10, h=10.
        // Wait: t=0: L=(-10,10) R=(+10,30) => J = 10 + 100/30 = 13.3333
        //       t=1: L=(-5,20)  R=(+5,20)  => J = 25/20 + 25/20 = 2.5
        //       t=2: L=(-10,30) R=(+10,10) => J = 100/30 + 10 = 13.3333 (exact tie with t=0!)
        let hist = [
            HistBin {
                sum_grad: -10.0,
                sum_hess: 10.0,
            },
            HistBin {
                sum_grad: 5.0,
                sum_hess: 10.0,
            },
            HistBin {
                sum_grad: -5.0,
                sum_hess: 10.0,
            },
            HistBin {
                sum_grad: 10.0,
                sum_hess: 10.0,
            },
        ];
        let counts = [10u32; 4];
        let parent_sum = HistBin {
            sum_grad: 0.0,
            sum_hess: 40.0,
        };
        let growth = permissive_growth(5, 0.0);
        let reg = RegularizationConfig::default();

        // Also test symmetric missing-value tie where default_left=true and default_left=false tie.
        let meta_miss = numerical_meta(3, true);
        let hist_miss_tie = [
            HistBin {
                sum_grad: -10.0,
                sum_hess: 10.0,
            },
            HistBin {
                sum_grad: 10.0,
                sum_hess: 10.0,
            },
            HistBin {
                sum_grad: 0.0,
                sum_hess: 10.0,
            },
        ];
        let counts_miss_tie = [10u32, 10, 10];
        let parent_miss = HistBin {
            sum_grad: 0.0,
            sum_hess: 30.0,
        };
        let tie_dl = evaluate_numerical_feature_split(
            0,
            &meta_miss,
            &hist_miss_tie,
            &counts_miss_tie,
            parent_miss,
            30,
            0.0,
            &growth,
            &reg,
        )
        .unwrap();
        assert!(
            tie_dl.default_left,
            "identical (gain, feature, threshold_bin) must prefer default_left=true"
        );

        // Two identical feature groups across 16 features evaluated on 1, 2, 4, 8 threads.
        let num_features = 16usize;
        let mut reference: Option<CandidateSplit> = None;
        for n_threads in [1usize, 2, 4, 8] {
            let pool = ThreadPool::new(n_threads).unwrap();
            let mut scratch =
                PerThreadScratch::<Option<CandidateSplit>>::try_new_default(n_threads).unwrap();

            scratch
                .for_each_thread(&pool, |tid, slot| {
                    *slot = None;
                    let base = num_features / n_threads;
                    let rem = num_features % n_threads;
                    let start = tid * base + tid.min(rem);
                    let end = start + base + usize::from(tid < rem);
                    for f in start..end {
                        if let Some(cand) = evaluate_numerical_feature_split(
                            f, &meta, &hist, &counts, parent_sum, 40, 0.0, &growth, &reg,
                        ) && slot.as_ref().is_none_or(|b| cand.is_better_than(b))
                        {
                            *slot = Some(cand);
                        }
                    }
                })
                .unwrap();

            let mut winner: Option<CandidateSplit> = None;
            for cand in scratch.iter().flatten() {
                if winner.as_ref().is_none_or(|b| cand.is_better_than(b)) {
                    winner = Some(*cand);
                }
            }
            let winner = winner.unwrap();
            assert_eq!(
                winner.feature, 0,
                "smaller feature must win on {n_threads}T"
            );
            assert_eq!(
                winner.threshold_bin, 0,
                "smaller threshold_bin must win on {n_threads}T"
            );
            if let Some(ref_w) = reference {
                assert_eq!(winner, ref_w);
            } else {
                reference = Some(winner);
            }
        }
    }
}
