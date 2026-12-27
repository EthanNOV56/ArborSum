//! Exact split-gain mathematics, `path_smooth`, missing-value routing, Fisher optimal categorical
//! partitioning, complement-aware `FlatTree` bitset encoding, monotone constraints, feature
//! interaction constraints, and total-order tie-breaking.
//!
//! Neutralizes upstream C++ split-finding defects:
//! - **Trap T2 / M5-Trap-07:** Uses exact integer `u32` bin sample counts for both numerical
//!   `min_child_samples` and categorical `min_data_per_group` (never Hessian-interpolated `RoundInt`).
//! - **Trap T5:** Evaluates exact `-2 * obj(w) = -(2 G w + (H + lambda) w^2 + 2 alpha |w|)` when
//!   `max_delta_step`, `path_smooth`, or monotone clamping is active, and evaluates parent gain
//!   consistently without double-smoothing or spurious `cat_l2` baseline drift.
//! - **Trap T6:** Rejects non-finite gains and relative floating-point noise
//!   `<= min_split_gain.max(64 * EPS * |J_parent|)` with a strict total-order tie-breaker
//!   `(gain DESC, feature ASC, threshold_bin ASC, default_left DESC)`.
//! - **Trap T7:** Single-pass forward finite prefix scan using exact `meta.has_missing && counts[mb] > 0`,
//!   majority unseen-`NaN` routing (`default_left = left_cnt >= right_cnt`) when `miss_cnt == 0`,
//!   and explicit `{all finite} vs {NaN}` isolation at `threshold_bin = k_fin - 1` (`threshold = +inf`,
//!   `default_left = false`).
//! - **M5-Trap-08:** Complement-aware `FlatTree::cat_bitsets` encoding (`0`-init + set Left when
//!   `!default_left`; `!0`-init + clear Right when `default_left`) guarantees 100% bit-identical
//!   routing between quantized `CategoricalBinMapper` + `SplitDecision` and raw-float `FlatTree`
//!   inference across mapped, inactive, rare-folded, unseen, negative, and `NaN` inputs.
//! - **M5-Trap-10:** Flat pre-allocated packed-`u64` [`InteractionTracker`] bitmasks perform `O(1)`
//!   feature eligibility tests and zero-allocation whole-path single-group propagation (every
//!   root-to-leaf path's feature set lies inside one constraint group, matching XGBoost/LightGBM).

#![forbid(unsafe_code)]

use arborsum_core::config::{RegularizationConfig, TreeGrowthConfig};
use arborsum_core::dataset::FeatureColumnMeta;
use arborsum_core::error::{ArborError, Result};
use arborsum_core::kernels::{KernelBackend, scan_unconstrained_numerical_split};
use arborsum_core::types::{FeatureKind, HistBin};

/// `2^20` magnitude cancellation threshold matching `arborsum_core::kernels::histogram`.
const SCALAR_CANCELLATION_RATIO: f64 = 1_048_576.0;

/// Guarded squared cancellation threshold (`R^2 * 0.999_999_999`), matching
/// `arborsum_core::kernels::histogram::CANCELLATION_R2_SAFE`: for `mg <= 1e150` and
/// `dh >= f64::MIN_POSITIVE`, `mg * mg <= SCALAR_CANCELLATION_R2_SAFE * dh` provably implies
/// `mg <= R * sqrt(dh)` across all IEEE-754 `f64` values without calling `.sqrt()`.
const SCALAR_CANCELLATION_R2_SAFE: f64 =
    SCALAR_CANCELLATION_RATIO * SCALAR_CANCELLATION_RATIO * 0.999_999_999;

/// Magnitude ceiling ensuring `mg * mg <= 1e300 < f64::MAX` never overflows in the fast squared guard.
const SCALAR_CANCELLATION_MG_SQ_LIMIT: f64 = 1.0e150;

/// Default maximum sorted Fisher prefix cuts evaluated per categorical feature (matches LightGBM).
pub const DEFAULT_MAX_CAT_THRESHOLD: u32 = 32;

/// Maximum raw integer category ID representable inside a `FlatTree` categorical bitset
/// (`u16::MAX` words * 64 bits - 1 = `4_194_239`).
pub const MAX_RAW_CAT_BITSET_ID: u32 = (u16::MAX as u32) * 64 - 1;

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

/// Closed feasible leaf-step interval `[min, max]` (unscaled, prior to `learning_rate`)
/// propagated from root (`[-inf, +inf]`) to children to guarantee global monotonicity.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct MonotoneBounds {
    /// Inclusive lower bound on unshrunk leaf weight (`-inf` when unbounded below).
    pub min: f64,
    /// Inclusive upper bound on unshrunk leaf weight (`+inf` when unbounded above).
    pub max: f64,
}

impl Default for MonotoneBounds {
    #[inline]
    fn default() -> Self {
        Self::UNCONSTRAINED
    }
}

impl MonotoneBounds {
    /// Unconstrained interval `[-inf, +inf]` used at tree root and when no monotone ancestor exists.
    pub const UNCONSTRAINED: Self = Self {
        min: f64::NEG_INFINITY,
        max: f64::INFINITY,
    };

    /// Constructs a validated closed interval `[min, max]`, rejecting `NaN` or `min > max`.
    pub fn try_new(min: f64, max: f64) -> Result<Self> {
        if min.is_nan() || max.is_nan() || min > max {
            return Err(ArborError::InvalidConfig {
                field: "monotone_bounds",
                reason: format!(
                    "invalid monotone bounds [{min}, {max}]: require non-NaN min <= max"
                ),
            });
        }
        Ok(Self {
            min: canonicalize_zero(min),
            max: canonicalize_zero(max),
        })
    }

    /// Returns `true` iff this interval is `[-inf, +inf]`.
    #[inline]
    pub fn is_unconstrained(self) -> bool {
        self.min == f64::NEG_INFINITY && self.max == f64::INFINITY
    }

    /// Returns `true` iff neither bound is `NaN` and `self.min <= self.max`.
    #[inline]
    pub fn is_valid(self) -> bool {
        !self.min.is_nan() && !self.max.is_nan() && self.min <= self.max
    }

    /// Clamps `weight` into `[self.min, self.max]`, canonicalizing `-0.0` to `+0.0`.
    ///
    /// If `self` is invalid (`NaN` or `min > max`), returns `canonicalize_zero(weight)` without
    /// panicking.
    #[inline]
    pub fn clamp(self, weight: f64) -> f64 {
        if !self.is_valid() || self.is_unconstrained() || !weight.is_finite() {
            canonicalize_zero(weight)
        } else {
            canonicalize_zero(weight.clamp(self.min, self.max))
        }
    }

    /// Propagates parent bounds `[L, U]` to `(left_bounds, right_bounds)` after splitting on a
    /// feature with constraint `monotone_sign in {-1, 0, +1}` and feasible child weights
    /// `(left_weight, right_weight)`.
    ///
    /// - `monotone_sign == 0` (unconstrained numerical or categorical): preserves `[L, U]`
    ///   identically to BOTH children.
    /// - `monotone_sign == +1` (`left_weight <= right_weight`): sets `mid = 0.5 * (w_L + w_R)`,
    ///   `left = [L, mid]`, `right = [mid, U]`.
    /// - `monotone_sign == -1` (`left_weight >= right_weight`): sets `mid = 0.5 * (w_L + w_R)`,
    ///   `left = [mid, U]`, `right = [L, mid]`.
    pub fn propagate(
        self,
        monotone_sign: i8,
        left_weight: f64,
        right_weight: f64,
    ) -> Result<(Self, Self)> {
        if !self.is_valid() {
            return Err(ArborError::InvalidConfig {
                field: "monotone_bounds",
                reason: format!(
                    "invalid parent monotone bounds [{}, {}]",
                    self.min, self.max
                ),
            });
        }
        if !left_weight.is_finite() {
            return Err(ArborError::InvalidFloat {
                context: "MonotoneBounds::propagate",
                index: 0,
                value: left_weight,
            });
        }
        if !right_weight.is_finite() {
            return Err(ArborError::InvalidFloat {
                context: "MonotoneBounds::propagate",
                index: 1,
                value: right_weight,
            });
        }
        if left_weight < self.min
            || left_weight > self.max
            || right_weight < self.min
            || right_weight > self.max
        {
            return Err(ArborError::InvalidData {
                context: "MonotoneBounds::propagate",
                reason: format!(
                    "child weights ({left_weight}, {right_weight}) lie outside parent bounds [{}, {}]",
                    self.min, self.max
                ),
            });
        }

        match monotone_sign {
            0 => Ok((self, self)),
            1 => {
                if left_weight > right_weight {
                    return Err(ArborError::InvalidData {
                        context: "MonotoneBounds::propagate",
                        reason: format!(
                            "positive monotone split requires left_weight ({left_weight}) <= right_weight ({right_weight})"
                        ),
                    });
                }
                let mid = safe_midpoint_in_bounds(left_weight, right_weight, self);
                Ok((
                    Self {
                        min: self.min,
                        max: mid,
                    },
                    Self {
                        min: mid,
                        max: self.max,
                    },
                ))
            }
            -1 => {
                if left_weight < right_weight {
                    return Err(ArborError::InvalidData {
                        context: "MonotoneBounds::propagate",
                        reason: format!(
                            "negative monotone split requires left_weight ({left_weight}) >= right_weight ({right_weight})"
                        ),
                    });
                }
                let mid = safe_midpoint_in_bounds(right_weight, left_weight, self);
                Ok((
                    Self {
                        min: mid,
                        max: self.max,
                    },
                    Self {
                        min: self.min,
                        max: mid,
                    },
                ))
            }
            other => Err(ArborError::InvalidConfig {
                field: "monotone_constraints",
                reason: format!("monotone constraint must be in {{-1, 0, +1}}, got {other}"),
            }),
        }
    }
}

/// Computes an overflow-free midpoint of `lo <= hi` guaranteed to lie inside both `[lo, hi]`
/// and `bounds`.
#[inline]
fn safe_midpoint_in_bounds(lo: f64, hi: f64, bounds: MonotoneBounds) -> f64 {
    debug_assert!(lo <= hi && bounds.is_valid());
    let mid = (0.5 * lo + 0.5 * hi)
        .clamp(lo, hi)
        .clamp(bounds.min, bounds.max);
    canonicalize_zero(mid)
}

/// Propagates parent [`MonotoneBounds`] to `(left_bounds, right_bounds)` using the midpoint rule.
#[inline]
pub fn propagate_monotone_bounds(
    parent: MonotoneBounds,
    monotone_sign: i8,
    left_weight: f64,
    right_weight: f64,
) -> Result<(MonotoneBounds, MonotoneBounds)> {
    parent.propagate(monotone_sign, left_weight, right_weight)
}

/// Validates a per-feature `monotone_constraints` slice against dataset `feature_kinds`.
///
/// Rejects length mismatches with [`ArborError::ShapeMismatch`], values outside `{-1, 0, +1}`
/// with [`ArborError::InvalidConfig`], and non-zero constraints on [`FeatureKind::Categorical`]
/// features with [`ArborError::InvalidConfig`].
pub fn validate_monotone_constraints(
    constraints: &[i8],
    feature_kinds: &[FeatureKind],
) -> Result<()> {
    if constraints.len() != feature_kinds.len() {
        return Err(ArborError::ShapeMismatch {
            context: "monotone_constraints",
            expected: feature_kinds.len(),
            actual: constraints.len(),
        });
    }
    for (feat, (&sign, &kind)) in constraints.iter().zip(feature_kinds.iter()).enumerate() {
        if !matches!(sign, -1..=1) {
            return Err(ArborError::InvalidConfig {
                field: "monotone_constraints",
                reason: format!(
                    "monotone constraint at feature {feat} must be in {{-1, 0, +1}}, got {sign}"
                ),
            });
        }
        if sign != 0 && matches!(kind, FeatureKind::Categorical { .. }) {
            return Err(ArborError::InvalidConfig {
                field: "monotone_constraints",
                reason: format!(
                    "cannot apply non-zero monotone constraint ({sign}) to categorical feature {feat}"
                ),
            });
        }
    }
    Ok(())
}

/// Computes the unshrunk optimal/clamped/path-smoothed leaf weight `w`, projected onto `bounds`.
#[inline]
pub fn compute_leaf_weight_with_bounds(
    sum: HistBin,
    count: u32,
    reg: &RegularizationConfig,
    parent_weight: Option<f64>,
    bounds: MonotoneBounds,
) -> f64 {
    let w = compute_leaf_weight(sum, count, reg, parent_weight);
    bounds.clamp(w)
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
/// Exact under arbitrary combinations of `reg_alpha`, `reg_lambda`, `max_delta_step`,
/// `path_smooth`, and monotone clamping, avoiding LightGBM's L1 + `path_smooth` sign/zero-drop
/// defect (Trap T5).
#[inline]
pub fn leaf_gain_given_weight(sum: HistBin, reg: &RegularizationConfig, weight: f64) -> f64 {
    -(2.0 * sum.sum_grad * weight
        + (sum.sum_hess + reg.reg_lambda) * weight * weight
        + 2.0 * reg.reg_alpha * weight.abs())
}

/// Exact `-2 * obj(w)` leaf score evaluated at an arbitrary weight `weight` with explicit
/// `reg_alpha` and `reg_lambda` penalties (returning `0.0` immediately when `weight == 0.0`).
#[inline]
pub fn compute_node_score_at_weight(
    sum_grad: f64,
    sum_hess: f64,
    weight: f64,
    reg_alpha: f64,
    reg_lambda: f64,
) -> f64 {
    if weight == 0.0 {
        return 0.0;
    }
    canonicalize_zero(
        -(2.0 * sum_grad * weight
            + (sum_hess + reg_lambda) * weight * weight
            + 2.0 * reg_alpha * weight.abs()),
    )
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

/// Evaluates leaf gain respecting optional monotone interval clamping (`bounds`).
///
/// When `bounds.is_unconstrained()`, delegates directly to [`leaf_gain`] to preserve bit-for-bit
/// `0`-ULP parity with unconstrained M3/M4 models. Whenever `bounds` is active, always evaluates
/// exact `-2 * obj(weight)` at the clamped `weight`.
#[inline]
pub fn leaf_gain_with_bounds(
    sum: HistBin,
    reg: &RegularizationConfig,
    weight: f64,
    bounds: MonotoneBounds,
) -> f64 {
    if bounds.is_unconstrained() {
        leaf_gain(sum, reg, weight)
    } else {
        leaf_gain_given_weight(sum, reg, weight)
    }
}

/// Exact slow-path cancellation guard using `.sqrt()`, invoked only on the `<0.01%` boundary or
/// extreme-magnitude cases where the squared fast-accept check is inconclusive.
#[cold]
#[inline(never)]
fn scalar_diff_cancelled_exact(parent: HistBin, left: HistBin, diff: HistBin) -> bool {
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

/// Checks whether scalar `parent - left` suffered negative Hessian or `> 20`-bit cancellation.
///
/// Provably boolean-identical to [`scalar_diff_cancelled_exact`] across all IEEE-754 `f64` inputs
/// while eliminating per-bin `.sqrt()` on `>99.99%` of bins via the two-sided squared fast-accept
/// guard matching `arborsum_core::kernels::histogram::check_bin_cancellation`.
#[inline]
pub(crate) fn scalar_diff_cancelled(parent: HistBin, left: HistBin, diff: HistBin) -> bool {
    let dg = diff.sum_grad;
    let dh = diff.sum_hess;
    if !dg.is_finite() || !dh.is_finite() || dh < 0.0 {
        return true;
    }
    if parent.sum_hess > 0.0 && parent.sum_hess > SCALAR_CANCELLATION_RATIO * dh {
        return true;
    }
    let mg = parent.sum_grad.abs().max(left.sum_grad.abs());
    if mg <= SCALAR_CANCELLATION_RATIO * dg.abs() {
        return false;
    }
    if mg <= SCALAR_CANCELLATION_MG_SQ_LIMIT
        && dh >= f64::MIN_POSITIVE
        && mg * mg <= SCALAR_CANCELLATION_R2_SAFE * dh
    {
        return false;
    }
    scalar_diff_cancelled_exact(parent, left, diff)
}

#[cold]
#[inline(never)]
fn right_sum_exact_fallback(
    hist: &[HistBin],
    counts: &[u32],
    right_start: usize,
    k_fin: usize,
    right_miss: Option<HistBin>,
) -> HistBin {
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
    right_sum_exact_fallback(hist, counts, right_start, k_fin, right_miss)
}

/// Fast unconstrained numerical split scan for the common path:
/// `reg_alpha == 0.0 && reg_lambda >= 0.0 && max_delta_step.is_none() && path_smooth == 0.0
///  && monotone_sign == 0 && bounds.is_unconstrained() && miss_cnt == 0`.
///
/// Delegates the full-feature scan to [`scan_unconstrained_numerical_split`] (single-entry SIMD
/// kernel on `x86_64`, `0`-ULP identical to the scalar oracle) and computes
/// `left_weight` and `right_weight` ONLY ONCE for the final winning bin.
#[allow(clippy::too_many_arguments)]
fn evaluate_numerical_feature_split_fast_unconstrained(
    feature: usize,
    hist: &[HistBin],
    counts: &[u32],
    k_fin: usize,
    parent_sum: HistBin,
    parent_count: u32,
    parent_weight: f64,
    parent_gain: f64,
    gain_threshold: f64,
    growth: &TreeGrowthConfig,
    reg: &RegularizationConfig,
    backend: KernelBackend,
) -> Option<CandidateSplit> {
    let winner = scan_unconstrained_numerical_split(
        hist,
        counts,
        k_fin,
        parent_sum,
        parent_count,
        parent_gain,
        gain_threshold,
        growth.min_child_samples,
        growth.min_child_weight,
        reg.reg_lambda,
        backend,
    )
    .ok()??;

    let best_rcnt = parent_count - winner.left_count;
    let default_left = winner.left_count >= best_rcnt;
    let left_weight = compute_leaf_weight_with_bounds(
        winner.left_sum,
        winner.left_count,
        reg,
        Some(parent_weight),
        MonotoneBounds::UNCONSTRAINED,
    );
    let right_weight = compute_leaf_weight_with_bounds(
        winner.right_sum,
        best_rcnt,
        reg,
        Some(parent_weight),
        MonotoneBounds::UNCONSTRAINED,
    );

    Some(CandidateSplit {
        gain: winner.gain,
        feature,
        threshold_bin: winner.threshold_bin,
        default_left,
        left_weight,
        right_weight,
        left_sum: winner.left_sum,
        right_sum: winner.right_sum,
        left_count: winner.left_count,
        right_count: best_rcnt,
    })
}

/// General numerical split scanner supporting L1 (`reg_alpha > 0`), `max_delta_step`,
/// `path_smooth`, monotone constraints/bounds, and missing-value routing. Also serves as the
/// authoritative scalar reference oracle for differential verification of
/// [`evaluate_numerical_feature_split_fast_unconstrained`].
#[allow(clippy::too_many_arguments)]
fn evaluate_numerical_feature_split_general(
    feature: usize,
    hist: &[HistBin],
    counts: &[u32],
    k_fin: usize,
    miss_bin: HistBin,
    miss_cnt: u32,
    total_fin_cnt: u32,
    parent_sum: HistBin,
    parent_count: u32,
    parent_weight: f64,
    parent_gain: f64,
    gain_threshold: f64,
    growth: &TreeGrowthConfig,
    reg: &RegularizationConfig,
    monotone_sign: i8,
    bounds: MonotoneBounds,
) -> Option<CandidateSplit> {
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

        let left_weight =
            compute_leaf_weight_with_bounds(left_sum, left_cnt, reg, Some(parent_weight), bounds);
        let right_weight =
            compute_leaf_weight_with_bounds(right_sum, right_cnt, reg, Some(parent_weight), bounds);
        if !left_weight.is_finite() || !right_weight.is_finite() {
            return;
        }

        if (monotone_sign == 1 && left_weight > right_weight)
            || (monotone_sign == -1 && left_weight < right_weight)
        {
            return;
        }

        let left_gain = leaf_gain_with_bounds(left_sum, reg, left_weight, bounds);
        let right_gain = leaf_gain_with_bounds(right_sum, reg, right_weight, bounds);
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

/// Evaluates all valid numerical thresholds for `feature` in a single forward finite prefix pass.
///
/// Preserves the exact M3 signature by delegating to
/// [`evaluate_numerical_feature_split_with_bounds`] with `monotone_sign = 0` and
/// [`MonotoneBounds::UNCONSTRAINED`].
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
    evaluate_numerical_feature_split_with_bounds(
        feature,
        meta,
        hist,
        counts,
        parent_sum,
        parent_count,
        parent_weight,
        growth,
        reg,
        0,
        MonotoneBounds::UNCONSTRAINED,
    )
}

/// Evaluates all valid numerical thresholds for `feature` under optional monotone constraint
/// `monotone_sign in {-1, 0, +1}` and ancestor interval `bounds`.
///
/// Returns `Some(best)` iff at least one split satisfies exact `min_child_samples`,
/// `min_child_weight`, finite positive Hessians, monotone ordering (`w_L <= w_R` for `+1`,
/// `w_L >= w_R` for `-1`) after clamping into `bounds`, and exceeds the relative floating-point
/// noise floor `min_split_gain.max(64 * f64::EPSILON * |parent_gain|)`.
#[allow(clippy::too_many_arguments)]
pub fn evaluate_numerical_feature_split_with_bounds(
    feature: usize,
    meta: &FeatureColumnMeta,
    hist: &[HistBin],
    counts: &[u32],
    parent_sum: HistBin,
    parent_count: u32,
    parent_weight: f64,
    growth: &TreeGrowthConfig,
    reg: &RegularizationConfig,
    monotone_sign: i8,
    bounds: MonotoneBounds,
) -> Option<CandidateSplit> {
    evaluate_numerical_feature_split_with_bounds_backend(
        feature,
        meta,
        hist,
        counts,
        parent_sum,
        parent_count,
        parent_weight,
        growth,
        reg,
        monotone_sign,
        bounds,
        KernelBackend::Auto,
    )
}

/// Internal variant of [`evaluate_numerical_feature_split_with_bounds`] accepting a pre-resolved
/// [`KernelBackend`] from [`crate::builder::GbdtWorkspace`] to avoid redundant per-feature
/// backend resolution on hot unconstrained scans.
#[allow(clippy::too_many_arguments)]
pub(crate) fn evaluate_numerical_feature_split_with_bounds_backend(
    feature: usize,
    meta: &FeatureColumnMeta,
    hist: &[HistBin],
    counts: &[u32],
    parent_sum: HistBin,
    parent_count: u32,
    parent_weight: f64,
    growth: &TreeGrowthConfig,
    reg: &RegularizationConfig,
    monotone_sign: i8,
    bounds: MonotoneBounds,
    backend: KernelBackend,
) -> Option<CandidateSplit> {
    if !matches!(monotone_sign, -1..=1) || !bounds.is_valid() {
        return None;
    }
    if bounds.min == bounds.max {
        return None;
    }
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

    let parent_gain = leaf_gain_with_bounds(parent_sum, reg, parent_weight, bounds);
    if !parent_gain.is_finite() {
        return None;
    }
    let gain_threshold = growth
        .min_split_gain
        .max(64.0 * f64::EPSILON * parent_gain.abs());

    if reg.reg_alpha == 0.0
        && reg.reg_lambda >= 0.0
        && reg.max_delta_step.is_none()
        && reg.path_smooth == 0.0
        && monotone_sign == 0
        && bounds.is_unconstrained()
        && miss_cnt == 0
    {
        return evaluate_numerical_feature_split_fast_unconstrained(
            feature,
            hist,
            counts,
            k_fin,
            parent_sum,
            parent_count,
            parent_weight,
            parent_gain,
            gain_threshold,
            growth,
            reg,
            backend,
        );
    }

    evaluate_numerical_feature_split_general(
        feature,
        hist,
        counts,
        k_fin,
        miss_bin,
        miss_cnt,
        total_fin_cnt,
        parent_sum,
        parent_count,
        parent_weight,
        parent_gain,
        gain_threshold,
        growth,
        reg,
        monotone_sign,
        bounds,
    )
}

/// Explicit categorical split hyperparameters passed alongside [`RegularizationConfig`]
/// (`min_data_per_group`, `max_cat_threshold`, and standalone missing-branch control).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct CategoricalSplitParams {
    /// Minimum exact integer sample count required on each side of a categorical split (`>= 1`).
    pub min_data_per_group: u32,
    /// Maximum number of sorted Fisher prefix cut boundaries evaluated when
    /// `active_bins > reg.max_cat_to_onehot` (`>= 1`, default `32`).
    pub max_cat_threshold: u32,
    /// Whether standalone `{missing_bin} vs {all active non-missing}` splits are allowed when
    /// missing samples exist in the node (default `true`).
    pub allow_missing_branch: bool,
}

impl Default for CategoricalSplitParams {
    #[inline]
    fn default() -> Self {
        Self {
            min_data_per_group: 1,
            max_cat_threshold: DEFAULT_MAX_CAT_THRESHOLD,
            allow_missing_branch: true,
        }
    }
}

impl CategoricalSplitParams {
    /// Constructs categorical split parameters with `allow_missing_branch = true`.
    #[inline]
    pub const fn new(min_data_per_group: u32, max_cat_threshold: u32) -> Self {
        Self {
            min_data_per_group,
            max_cat_threshold,
            allow_missing_branch: true,
        }
    }

    /// Validates that `min_data_per_group >= 1` and `max_cat_threshold >= 1`.
    pub fn validate(&self) -> Result<()> {
        if self.min_data_per_group == 0 {
            return Err(ArborError::InvalidConfig {
                field: "min_data_per_group",
                reason: "must be >= 1, got 0".to_string(),
            });
        }
        if self.max_cat_threshold == 0 {
            return Err(ArborError::InvalidConfig {
                field: "max_cat_threshold",
                reason: "must be >= 1, got 0".to_string(),
            });
        }
        Ok(())
    }
}

/// Active non-missing categorical histogram bin entry sorted during Fisher optimal partitioning.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct CatBinEntry {
    /// Quantized bin index in `0..num_non_missing_bins`.
    pub bin_id: u16,
    /// Exact integer sample count in this bin (`>= 1`).
    pub count: u32,
    /// Exact `f64` sum of gradients and hessians in this bin.
    pub sum: HistBin,
    /// Empirical-Bayes smoothed Fisher ordering ratio `sum_grad / (sum_hess + cat_smooth)`.
    pub ratio: f64,
}

/// Pre-allocated zero-allocation scratch workspace for Fisher categorical split evaluation
/// and quantized left-bitset construction.
///
/// Once allocated with [`SplitWorkspace::with_max_bins`], repeated calls to
/// [`evaluate_categorical_feature_split`] and [`SplitWorkspace::save_current_as_best_categorical`]
/// perform zero heap allocations across all nodes and boosting iterations.
#[derive(Clone, Debug, Default)]
pub struct SplitWorkspace {
    cat_entries: Vec<CatBinEntry>,
    cat_left_bins: Vec<u16>,
    quant_left_bitset: Vec<u64>,
    best_cat_left_bins: Vec<u16>,
    best_quant_left_bitset: Vec<u64>,
    vec_left_sums: Vec<HistBin>,
    vec_active_sums: Vec<HistBin>,
    vec_parent_gains: Vec<f64>,
}

impl SplitWorkspace {
    /// Creates an empty [`SplitWorkspace`] (allocating lazily on first use).
    #[inline]
    pub fn new() -> Self {
        Self::default()
    }

    /// Pre-allocates all scratch buffers for features with up to `max_bins` discrete bins so
    /// hot split-finding loops perform zero heap allocations.
    pub fn with_max_bins(max_bins: usize) -> Self {
        Self::with_max_bins_and_outputs(max_bins, 1)
    }

    /// Pre-allocates all scratch buffers for features with up to `max_bins` discrete bins and
    /// vector leaves of dimension up to `max_outputs` (`>= 1`).
    pub fn with_max_bins_and_outputs(max_bins: usize, max_outputs: usize) -> Self {
        let max_words = max_bins.div_ceil(64);
        let k_cap = max_outputs.max(1);
        Self {
            cat_entries: Vec::with_capacity(max_bins),
            cat_left_bins: Vec::with_capacity(max_bins),
            quant_left_bitset: Vec::with_capacity(max_words),
            best_cat_left_bins: Vec::with_capacity(max_bins),
            best_quant_left_bitset: Vec::with_capacity(max_words),
            vec_left_sums: Vec::with_capacity(k_cap),
            vec_active_sums: Vec::with_capacity(k_cap),
            vec_parent_gains: Vec::with_capacity(k_cap),
        }
    }

    /// Clears the saved best categorical split state at the start of a node's feature scan.
    #[inline]
    pub fn clear_best_categorical(&mut self) {
        self.best_cat_left_bins.clear();
        self.best_quant_left_bitset.clear();
    }

    /// Copies the most recently evaluated categorical split's left bins and quantized bitset
    /// into the saved best-split buffers without reallocating.
    #[inline]
    pub fn save_current_as_best_categorical(&mut self) {
        self.best_cat_left_bins.clear();
        self.best_cat_left_bins
            .extend_from_slice(&self.cat_left_bins);
        self.best_quant_left_bitset.clear();
        self.best_quant_left_bitset
            .extend_from_slice(&self.quant_left_bitset);
    }

    /// Non-missing quantized bin IDs assigned to the Left child by the most recent
    /// [`evaluate_categorical_feature_split`] call (strictly ascending; empty for pure
    /// missingness splits or `None`).
    #[inline]
    pub fn cat_left_bins(&self) -> &[u16] {
        &self.cat_left_bins
    }

    /// Packed `u64` non-missing quantized bin bitset corresponding to [`Self::cat_left_bins`].
    #[inline]
    pub fn quant_left_bitset(&self) -> &[u64] {
        &self.quant_left_bitset
    }

    /// Non-missing quantized bin IDs saved by [`Self::save_current_as_best_categorical`].
    #[inline]
    pub fn best_cat_left_bins(&self) -> &[u16] {
        &self.best_cat_left_bins
    }

    /// Packed `u64` non-missing quantized bin bitset saved by
    /// [`Self::save_current_as_best_categorical`].
    #[inline]
    pub fn best_quant_left_bitset(&self) -> &[u64] {
        &self.best_quant_left_bitset
    }

    /// Current capacity of the internal Fisher sort scratch buffer.
    #[inline]
    pub fn cat_entries_capacity(&self) -> usize {
        self.cat_entries.capacity()
    }
}

/// Internal winning categorical subset descriptor avoiding allocations inside candidate loops.
#[derive(Clone, Copy, Debug)]
enum CatWinnerKind {
    OneHot(u16),
    PureMissing,
    FisherPrefix(usize),
}

/// Guarded right-child sum for one-hot categorical candidates (`parent - left`, falling back to
/// exact remaining-entry summation on `> 20`-bit cancellation).
#[inline]
fn right_sum_cat_onehot_guarded(
    parent_sum: HistBin,
    left_sum: HistBin,
    entries: &[CatBinEntry],
    skip_idx: usize,
    right_miss: Option<HistBin>,
) -> HistBin {
    let diff = HistBin::subtract(parent_sum, left_sum);
    if !scalar_diff_cancelled(parent_sum, left_sum, diff) {
        return diff;
    }
    let mut exact = HistBin::zero();
    for (idx, entry) in entries.iter().enumerate() {
        if idx != skip_idx {
            exact.add_assign(entry.sum);
        }
    }
    if let Some(mb) = right_miss {
        exact.add_assign(mb);
    }
    exact
}

/// Guarded right-child sum for Fisher sorted categorical prefix candidates (`parent - left`,
/// falling back to exact suffix summation on `> 20`-bit cancellation).
#[inline]
fn right_sum_cat_fisher_guarded(
    parent_sum: HistBin,
    left_sum: HistBin,
    entries: &[CatBinEntry],
    right_start: usize,
    right_miss: Option<HistBin>,
) -> HistBin {
    let diff = HistBin::subtract(parent_sum, left_sum);
    if !scalar_diff_cancelled(parent_sum, left_sum, diff) {
        return diff;
    }
    let mut exact = HistBin::zero();
    for entry in &entries[right_start..] {
        exact.add_assign(entry.sum);
    }
    if let Some(mb) = right_miss {
        exact.add_assign(mb);
    }
    exact
}

/// Evaluates optimal categorical partitioning for `feature` using exact one-vs-rest splits when
/// `active_bins <= reg.max_cat_to_onehot` and exact Fisher `O(K log K)` sorted prefix scanning
/// when `active_bins > reg.max_cat_to_onehot`.
///
/// # Invariants
/// - Uses exact integer `counts[b]` (`u32`) for `min_child_samples.max(cat_params.min_data_per_group)`
///   (never Hessian-interpolated fake counts).
/// - Rejects non-categorical columns, non-zero `monotone_sign`, invalid `MonotoneBounds`, and
///   invalid `CategoricalSplitParams` / categorical regularization fields with structured
///   [`ArborError::InvalidConfig`].
/// - Preserves ancestor monotone interval `bounds` identically on both children by clamping child
///   weights into `bounds` and evaluating exact `-2 * obj(w)`.
/// - Populates `workspace.cat_left_bins()` (strictly ascending non-missing left bin IDs) and
///   `workspace.quant_left_bitset()` with zero heap allocations when `workspace` is pre-sized via
///   [`SplitWorkspace::with_max_bins`].
#[allow(clippy::too_many_arguments)]
pub fn evaluate_categorical_feature_split(
    feature: usize,
    meta: &FeatureColumnMeta,
    hist: &[HistBin],
    counts: &[u32],
    parent_sum: HistBin,
    parent_count: u32,
    parent_weight: f64,
    growth: &TreeGrowthConfig,
    reg: &RegularizationConfig,
    cat_params: CategoricalSplitParams,
    monotone_sign: i8,
    bounds: MonotoneBounds,
    workspace: &mut SplitWorkspace,
) -> Result<Option<CandidateSplit>> {
    workspace.cat_left_bins.clear();
    workspace.quant_left_bitset.clear();

    if !matches!(meta.kind, FeatureKind::Categorical { .. }) {
        return Err(ArborError::InvalidConfig {
            field: "feature_kind",
            reason: format!(
                "evaluate_categorical_feature_split requires FeatureKind::Categorical at feature {feature}"
            ),
        });
    }
    if !matches!(monotone_sign, -1..=1) {
        return Err(ArborError::InvalidConfig {
            field: "monotone_constraints",
            reason: format!(
                "monotone constraint at feature {feature} must be in {{-1, 0, +1}}, got {monotone_sign}"
            ),
        });
    }
    if monotone_sign != 0 {
        return Err(ArborError::InvalidConfig {
            field: "monotone_constraints",
            reason: format!(
                "cannot apply non-zero monotone constraint ({monotone_sign}) to categorical feature {feature}"
            ),
        });
    }
    cat_params.validate()?;
    if !bounds.is_valid() {
        return Err(ArborError::InvalidConfig {
            field: "monotone_bounds",
            reason: format!(
                "invalid monotone bounds [{}, {}]: require non-NaN min <= max",
                bounds.min, bounds.max
            ),
        });
    }
    if !reg.cat_l2.is_finite() || reg.cat_l2 < 0.0 {
        return Err(ArborError::InvalidConfig {
            field: "cat_l2",
            reason: format!("must be finite and >= 0.0, got {}", reg.cat_l2),
        });
    }
    if !reg.cat_smooth.is_finite() || reg.cat_smooth < 0.0 {
        return Err(ArborError::InvalidConfig {
            field: "cat_smooth",
            reason: format!("must be finite and >= 0.0, got {}", reg.cat_smooth),
        });
    }
    if reg.max_cat_to_onehot == 0 {
        return Err(ArborError::InvalidConfig {
            field: "max_cat_to_onehot",
            reason: "must be >= 1, got 0".to_string(),
        });
    }

    if meta.is_trivial || meta.num_bins <= 1 || bounds.min == bounds.max {
        return Ok(None);
    }
    let nb = usize::from(meta.num_bins);
    if hist.len() < nb || counts.len() < nb {
        return Ok(None);
    }
    let k_non_missing = usize::from(meta.num_non_missing_bins());
    if k_non_missing == 0 {
        return Ok(None);
    }

    let eff_min_samples = growth.min_child_samples.max(cat_params.min_data_per_group);
    if parent_count < eff_min_samples.saturating_mul(2)
        || !parent_sum.sum_grad.is_finite()
        || !parent_sum.sum_hess.is_finite()
        || parent_sum.sum_hess <= 0.0
        || !parent_weight.is_finite()
    {
        return Ok(None);
    }

    let (miss_bin, miss_cnt, miss_bin_id) = if meta.has_missing {
        let mb = meta.missing_bin.map_or(nb - 1, usize::from);
        if mb >= nb {
            return Ok(None);
        }
        (hist[mb], counts[mb], mb as u16)
    } else {
        (HistBin::zero(), 0, k_non_missing as u16)
    };
    if miss_cnt > 0
        && (!miss_bin.sum_grad.is_finite()
            || !miss_bin.sum_hess.is_finite()
            || miss_bin.sum_hess < 0.0)
    {
        return Ok(None);
    }

    workspace.cat_entries.clear();
    let mut active_total_sum = HistBin::zero();
    let mut active_total_cnt = 0u32;
    for (b, &c) in counts.iter().enumerate().take(k_non_missing) {
        if c == 0 {
            continue;
        }
        let bin = hist[b];
        if !bin.sum_grad.is_finite() || !bin.sum_hess.is_finite() || bin.sum_hess < 0.0 {
            return Ok(None);
        }
        let denom = bin.sum_hess + reg.cat_smooth;
        let ratio = if denom > 0.0 {
            canonicalize_zero(bin.sum_grad / denom)
        } else {
            0.0
        };
        workspace.cat_entries.push(CatBinEntry {
            bin_id: b as u16,
            count: c,
            sum: bin,
            ratio,
        });
        active_total_sum.add_assign(bin);
        active_total_cnt = active_total_cnt.saturating_add(c);
    }

    let k_act = workspace.cat_entries.len();
    if k_act == 0 {
        return Ok(None);
    }
    if k_act == 1 && (miss_cnt == 0 || !cat_params.allow_missing_branch) {
        return Ok(None);
    }

    let cat_reg = RegularizationConfig {
        reg_lambda: reg.reg_lambda + reg.cat_l2,
        ..*reg
    };
    let parent_eval_weight = if reg.cat_l2 > 0.0 {
        compute_leaf_weight_with_bounds(parent_sum, parent_count, &cat_reg, None, bounds)
    } else {
        parent_weight
    };
    let parent_gain = leaf_gain_with_bounds(parent_sum, &cat_reg, parent_eval_weight, bounds);
    if !parent_gain.is_finite() {
        return Ok(None);
    }
    let gain_threshold = growth
        .min_split_gain
        .max(64.0 * f64::EPSILON * parent_gain.abs());

    let mut best: Option<(CandidateSplit, CatWinnerKind)> = None;

    let eval_candidate = |best: &mut Option<(CandidateSplit, CatWinnerKind)>,
                          cut_rank: u16,
                          default_left: bool,
                          left_sum: HistBin,
                          left_cnt: u32,
                          right_sum: HistBin,
                          right_cnt: u32,
                          kind: CatWinnerKind| {
        if left_cnt < eff_min_samples || right_cnt < eff_min_samples {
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

        let left_weight = compute_leaf_weight_with_bounds(
            left_sum,
            left_cnt,
            &cat_reg,
            Some(parent_weight),
            bounds,
        );
        let right_weight = compute_leaf_weight_with_bounds(
            right_sum,
            right_cnt,
            &cat_reg,
            Some(parent_weight),
            bounds,
        );
        if !left_weight.is_finite() || !right_weight.is_finite() {
            return;
        }

        let left_gain = leaf_gain_with_bounds(left_sum, &cat_reg, left_weight, bounds);
        let right_gain = leaf_gain_with_bounds(right_sum, &cat_reg, right_weight, bounds);
        let gain = left_gain + right_gain - parent_gain;
        if !gain.is_finite() || gain <= gain_threshold {
            return;
        }

        let cand = CandidateSplit {
            gain,
            feature,
            threshold_bin: cut_rank,
            default_left,
            left_weight,
            right_weight,
            left_sum,
            right_sum,
            left_count: left_cnt,
            right_count: right_cnt,
        };
        if best.as_ref().is_none_or(|(b, _)| cand.is_better_than(b)) {
            *best = Some((cand, kind));
        }
    };

    if k_act <= reg.max_cat_to_onehot as usize {
        // Regime A: Exact one-vs-rest splits with bidirectional missing routing.
        let entries = workspace.cat_entries.as_slice();
        for (idx, entry) in entries.iter().enumerate() {
            let cut_rank = entry.bin_id;

            // Direction 1: `default_left = false` (missing -> Right).
            if let Some(right_cnt) = parent_count.checked_sub(entry.count) {
                let right_sum = right_sum_cat_onehot_guarded(
                    parent_sum,
                    entry.sum,
                    entries,
                    idx,
                    (miss_cnt > 0).then_some(miss_bin),
                );
                eval_candidate(
                    &mut best,
                    cut_rank,
                    false,
                    entry.sum,
                    entry.count,
                    right_sum,
                    right_cnt,
                    CatWinnerKind::OneHot(entry.bin_id),
                );
            }

            // Direction 2: `default_left = true` (missing -> Left), evaluated iff `miss_cnt > 0`.
            if miss_cnt > 0 {
                let left_cnt_dl = entry.count.saturating_add(miss_cnt);
                if let Some(right_cnt_dl) = parent_count.checked_sub(left_cnt_dl) {
                    let mut left_sum_dl = entry.sum;
                    left_sum_dl.add_assign(miss_bin);
                    let right_sum_dl =
                        right_sum_cat_onehot_guarded(parent_sum, left_sum_dl, entries, idx, None);
                    eval_candidate(
                        &mut best,
                        cut_rank,
                        true,
                        left_sum_dl,
                        left_cnt_dl,
                        right_sum_dl,
                        right_cnt_dl,
                        CatWinnerKind::OneHot(entry.bin_id),
                    );
                }
            }
        }

        // Pure missingness branch: `Left = {missing_bin}` (`default_left = true`) vs `Right = {all active}`.
        if cat_params.allow_missing_branch && miss_cnt > 0 && active_total_cnt > 0 {
            eval_candidate(
                &mut best,
                miss_bin_id,
                true,
                miss_bin,
                miss_cnt,
                active_total_sum,
                active_total_cnt,
                CatWinnerKind::PureMissing,
            );
        }
    } else {
        // Regime B: Exact Fisher `O(K log K)` sorted prefix scan.
        workspace.cat_entries.sort_unstable_by(|a, b| {
            a.ratio
                .total_cmp(&b.ratio)
                .then_with(|| a.bin_id.cmp(&b.bin_id))
        });
        let entries = workspace.cat_entries.as_slice();

        // Pure missingness branch (`p = 0, default_left = true`): `Left = {missing}` vs `Right = {all active}`.
        if cat_params.allow_missing_branch && miss_cnt > 0 && active_total_cnt > 0 {
            eval_candidate(
                &mut best,
                0,
                true,
                miss_bin,
                miss_cnt,
                active_total_sum,
                active_total_cnt,
                CatWinnerKind::PureMissing,
            );
        }

        let max_thr = cat_params.max_cat_threshold as usize;
        let scan_all = k_act - 1 <= max_thr;
        let left_cuts = max_thr / 2;
        let right_cuts = max_thr - left_cuts;

        let mut prefix_sum = HistBin::zero();
        let mut prefix_cnt = 0u32;

        for p in 1..k_act {
            let e = entries[p - 1];
            prefix_sum.add_assign(e.sum);
            prefix_cnt = prefix_cnt.saturating_add(e.count);

            if !scan_all && p > left_cuts && p < k_act - right_cuts {
                continue;
            }

            let cut_rank = p as u16;

            // Direction 1: `default_left = false` (missing -> Right).
            if let Some(right_cnt) = parent_count.checked_sub(prefix_cnt) {
                let right_sum = right_sum_cat_fisher_guarded(
                    parent_sum,
                    prefix_sum,
                    entries,
                    p,
                    (miss_cnt > 0).then_some(miss_bin),
                );
                eval_candidate(
                    &mut best,
                    cut_rank,
                    false,
                    prefix_sum,
                    prefix_cnt,
                    right_sum,
                    right_cnt,
                    CatWinnerKind::FisherPrefix(p),
                );
            }

            // Direction 2: `default_left = true` (missing -> Left), evaluated iff `miss_cnt > 0`.
            if miss_cnt > 0 {
                let left_cnt_dl = prefix_cnt.saturating_add(miss_cnt);
                if let Some(right_cnt_dl) = parent_count.checked_sub(left_cnt_dl) {
                    let mut left_sum_dl = prefix_sum;
                    left_sum_dl.add_assign(miss_bin);
                    let right_sum_dl =
                        right_sum_cat_fisher_guarded(parent_sum, left_sum_dl, entries, p, None);
                    eval_candidate(
                        &mut best,
                        cut_rank,
                        true,
                        left_sum_dl,
                        left_cnt_dl,
                        right_sum_dl,
                        right_cnt_dl,
                        CatWinnerKind::FisherPrefix(p),
                    );
                }
            }
        }
    }

    let Some((winner, kind)) = best else {
        return Ok(None);
    };

    match kind {
        CatWinnerKind::OneHot(bin_id) => {
            workspace.cat_left_bins.push(bin_id);
        }
        CatWinnerKind::PureMissing => {}
        CatWinnerKind::FisherPrefix(p) => {
            for entry in &workspace.cat_entries[..p] {
                workspace.cat_left_bins.push(entry.bin_id);
            }
            workspace.cat_left_bins.sort_unstable();
        }
    }

    fill_quantized_categorical_bitset(
        &workspace.cat_left_bins,
        k_non_missing as u16,
        &mut workspace.quant_left_bitset,
    );

    Ok(Some(winner))
}

/// Returns `true` iff bit `idx` is set inside packed `u64` bitset `words`.
#[inline]
fn bitset_contains(words: &[u64], idx: usize) -> bool {
    let w = idx >> 6;
    words
        .get(w)
        .is_some_and(|&word| ((word >> (idx & 63)) & 1) != 0)
}

/// Populates `out_words` with a packed `u64` bitset over `0..num_non_missing_bins` setting bit
/// `b` to `1` for every `b` in `left_bins` (`b < num_non_missing_bins`).
///
/// Performs zero heap allocations when `out_words.capacity() >= num_non_missing_bins.div_ceil(64)`.
pub fn fill_quantized_categorical_bitset(
    left_bins: &[u16],
    num_non_missing_bins: u16,
    out_words: &mut Vec<u64>,
) {
    let n = usize::from(num_non_missing_bins);
    let words = n.div_ceil(64).max(1);
    out_words.clear();
    out_words.resize(words, 0u64);
    for &b in left_bins {
        let idx = usize::from(b);
        if idx < n {
            out_words[idx >> 6] |= 1u64 << (idx & 63);
        }
    }
}

/// Populates `out_words` with a packed `u64` bitset over `0..num_bins` combining `left_bins`
/// and optional `missing_bin` routing (`default_left`), suitable for `O(1)` quantized OOB /
/// incremental validation traversal.
///
/// Performs zero heap allocations when `out_words.capacity() >= num_bins.div_ceil(64)`.
pub fn fill_quantized_categorical_bitset_with_missing(
    left_bins: &[u16],
    missing_bin: Option<u16>,
    default_left: bool,
    num_bins: u16,
    out_words: &mut Vec<u64>,
) {
    let n = usize::from(num_bins);
    let words = n.div_ceil(64).max(1);
    out_words.clear();
    out_words.resize(words, 0u64);
    for &b in left_bins {
        let idx = usize::from(b);
        if idx < n {
            out_words[idx >> 6] |= 1u64 << (idx & 63);
        }
    }
    if let Some(mb) = missing_bin {
        let idx = usize::from(mb);
        if idx < n {
            let bit = 1u64 << (idx & 63);
            if default_left {
                out_words[idx >> 6] |= bit;
            } else {
                out_words[idx >> 6] &= !bit;
            }
        }
    }
}

/// Encodes a quantized categorical split (`quant_left_bitset` + `default_left`) into
/// complement-aware raw-category `u64` bitset words appended to `out_cat_bitsets`, returning
/// `(cat_bitset_offset, cat_bitset_words)` for [`arborsum_core::tree::TreeNode::categorical_split`].
///
/// # Complement-Aware Bit-Identical Alignment Contract
/// Let `k = bin_to_category.len()` be the number of mapped non-missing bins (`0..k`), where bit
/// `b` of `quant_left_bitset` is `1` iff non-missing bin `b` routes LEFT:
/// - When `default_left == false`: allocates `num_words` zero-initialized words (`0` => Right)
///   and sets bit `bin_to_category[b]` to `1` (Left) for every `b` with `is_left(b) == true`.
/// - When `default_left == true`: allocates `num_words` all-ones words (`u64::MAX` => Left) and
///   clears bit `bin_to_category[b]` to `0` (Right) for every `b` with `is_left(b) == false`.
///
/// Guarantees 100% bit-identical routing between quantized `CategoricalBinMapper::lookup` +
/// `SplitDecision` and raw-float `FlatTree::predict_row_f64` across mapped, inactive, rare-folded,
/// unseen (in-range and out-of-range), negative, and `NaN` inputs.
pub fn encode_raw_categorical_bitset(
    bin_to_category: &[u32],
    quant_left_bitset: &[u64],
    default_left: bool,
    out_cat_bitsets: &mut Vec<u64>,
) -> Result<(u32, u16)> {
    const CTX: &str = "encode_raw_categorical_bitset";

    let mut max_cat = 0u32;
    if !default_left {
        for (b, &cat_id) in bin_to_category.iter().enumerate() {
            if bitset_contains(quant_left_bitset, b) && cat_id > max_cat {
                max_cat = cat_id;
            }
        }
    } else {
        for (b, &cat_id) in bin_to_category.iter().enumerate() {
            if !bitset_contains(quant_left_bitset, b) && cat_id > max_cat {
                max_cat = cat_id;
            }
        }
    }

    if max_cat > MAX_RAW_CAT_BITSET_ID {
        return Err(ArborError::InvalidData {
            context: CTX,
            reason: format!(
                "raw category ID {max_cat} exceeds maximum FlatTree bitset category ID {MAX_RAW_CAT_BITSET_ID}"
            ),
        });
    }

    let num_words = ((max_cat as usize) >> 6) + 1;
    let num_words_u16 = u16::try_from(num_words).map_err(|_| ArborError::InvalidData {
        context: CTX,
        reason: format!("categorical bitset word count {num_words} exceeds u16::MAX"),
    })?;

    let start = out_cat_bitsets.len();
    let offset = u32::try_from(start).map_err(|_| ArborError::InvalidData {
        context: CTX,
        reason: format!("cat_bitsets offset {start} exceeds u32::MAX"),
    })?;
    let end = start
        .checked_add(num_words)
        .filter(|&e| u32::try_from(e).is_ok())
        .ok_or_else(|| ArborError::InvalidData {
            context: CTX,
            reason: format!("cat_bitsets end ({start} + {num_words}) exceeds u32::MAX"),
        })?;

    let fill_word = if default_left { u64::MAX } else { 0u64 };
    out_cat_bitsets.resize(end, fill_word);
    let slice = &mut out_cat_bitsets[start..end];

    if !default_left {
        for (b, &cat_id) in bin_to_category.iter().enumerate() {
            if bitset_contains(quant_left_bitset, b) {
                slice[(cat_id >> 6) as usize] |= 1u64 << (cat_id & 63);
            }
        }
    } else {
        for (b, &cat_id) in bin_to_category.iter().enumerate() {
            if !bitset_contains(quant_left_bitset, b) {
                slice[(cat_id >> 6) as usize] &= !(1u64 << (cat_id & 63));
            }
        }
    }

    Ok((offset, num_words_u16))
}

/// Zero-allocation flat packed-`u64` feature interaction constraint tracker with exact
/// whole-path single-group semantics (matching XGBoost `FeatureInteractionConstraintHost` and
/// LightGBM `ColSampler` interaction constraints).
///
/// For every node, the tracker keeps three flat packed bitmasks:
/// - `P` (path features): distinct features split on along the root-to-node path,
/// - `R` (relevant groups): constraint groups `G_m` containing every feature in `P`,
/// - `Allowed = P ∪ ⋃_{m ∈ R} G_m`: features eligible to split at this node.
///
/// Splitting on feature `f` sets `P' = P ∪ {f}`, `R' = R ∩ groups(f)`, and
/// `Allowed' = P' ∪ ⋃_{m ∈ R'} G_m`. Hence the full feature set of every root-to-leaf path either
/// has at most one distinct feature or lies entirely inside a single constraint group. A feature
/// listed in no group has `groups(f) = ∅`, so once it is split on, only itself remains allowed.
///
/// All tables are pre-allocated in [`InteractionTracker::try_new`]; [`Self::reset_tree`] and
/// [`Self::propagate_split`] perform zero heap allocations.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct InteractionTracker {
    active: bool,
    n_features: usize,
    n_groups: usize,
    max_nodes: usize,
    words_per_mask: usize,
    group_words: usize,
    last_word_mask: u64,
    last_group_word_mask: u64,
    /// `n_features * group_words`: bit `m` of row `f` set iff `f ∈ G_m`.
    feature_group_masks: Vec<u64>,
    /// `n_groups * words_per_mask`: bit `f` of row `m` set iff `f ∈ G_m`.
    group_feature_masks: Vec<u64>,
    /// `max_nodes * words_per_mask`: per-node path feature set `P`.
    node_path_masks: Vec<u64>,
    /// `max_nodes * group_words`: per-node relevant group set `R`.
    node_relevant_groups: Vec<u64>,
    /// `max_nodes * words_per_mask`: per-node allowed feature set.
    node_allowed_masks: Vec<u64>,
}

/// Returns the valid-bit mask of the final word covering `n_bits` bits (`u64::MAX` when
/// `n_bits` is a multiple of 64, `0` when `n_bits == 0`).
#[inline]
const fn tail_word_mask(n_bits: usize) -> u64 {
    if n_bits == 0 {
        0
    } else if n_bits & 63 == 0 {
        u64::MAX
    } else {
        (1u64 << (n_bits & 63)) - 1
    }
}

impl InteractionTracker {
    /// Creates an inactive (unconstrained) tracker that allows all features `0..n_features`
    /// with zero allocated memory.
    #[inline]
    pub fn unconstrained(n_features: usize) -> Self {
        Self {
            active: false,
            n_features,
            n_groups: 0,
            max_nodes: 0,
            words_per_mask: 0,
            group_words: 0,
            last_word_mask: 0,
            last_group_word_mask: 0,
            feature_group_masks: Vec::new(),
            group_feature_masks: Vec::new(),
            node_path_masks: Vec::new(),
            node_relevant_groups: Vec::new(),
            node_allowed_masks: Vec::new(),
        }
    }

    /// Constructs and validates an active packed-`u64` [`InteractionTracker`] for `n_features`
    /// features and up to `max_nodes` tree-build nodes.
    ///
    /// - Rejects `n_features == 0` or `max_nodes == 0` with [`ArborError::InvalidData`].
    /// - Rejects any empty group (`group.is_empty()`) or out-of-bounds feature index
    ///   (`feat >= n_features`) with [`ArborError::InvalidConfig`].
    /// - Any feature not mentioned in `groups` cannot interact with any other feature.
    pub fn try_new(n_features: usize, max_nodes: usize, groups: &[Vec<usize>]) -> Result<Self> {
        const CTX: &str = "InteractionTracker::try_new";
        if n_features == 0 {
            return Err(ArborError::InvalidData {
                context: CTX,
                reason: "n_features must be >= 1, got 0".to_string(),
            });
        }
        if max_nodes == 0 {
            return Err(ArborError::InvalidData {
                context: CTX,
                reason: "max_nodes must be >= 1, got 0".to_string(),
            });
        }
        for (g_idx, group) in groups.iter().enumerate() {
            if group.is_empty() {
                return Err(ArborError::InvalidConfig {
                    field: "interaction_constraints",
                    reason: format!("interaction constraint group {g_idx} must not be empty"),
                });
            }
            for &feat in group {
                if feat >= n_features {
                    return Err(ArborError::InvalidConfig {
                        field: "interaction_constraints",
                        reason: format!(
                            "feature index {feat} in group {g_idx} out of bounds for n_features={n_features}"
                        ),
                    });
                }
            }
        }

        let n_groups = groups.len();
        let words_per_mask = n_features.div_ceil(64);
        let group_words = n_groups.div_ceil(64).max(1);
        let overflow = |what: &str| ArborError::InvalidData {
            context: CTX,
            reason: format!("{what} size overflow"),
        };
        let fg_len = n_features
            .checked_mul(group_words)
            .ok_or_else(|| overflow("feature_group_masks"))?;
        let gf_len = n_groups
            .checked_mul(words_per_mask)
            .ok_or_else(|| overflow("group_feature_masks"))?;
        let node_feat_len = max_nodes
            .checked_mul(words_per_mask)
            .ok_or_else(|| overflow("node feature masks"))?;
        let node_group_len = max_nodes
            .checked_mul(group_words)
            .ok_or_else(|| overflow("node_relevant_groups"))?;

        let mut feature_group_masks = vec![0u64; fg_len];
        let mut group_feature_masks = vec![0u64; gf_len];
        for (m, group) in groups.iter().enumerate() {
            for &feat in group {
                feature_group_masks[feat * group_words + (m >> 6)] |= 1u64 << (m & 63);
                group_feature_masks[m * words_per_mask + (feat >> 6)] |= 1u64 << (feat & 63);
            }
        }

        let mut tracker = Self {
            active: true,
            n_features,
            n_groups,
            max_nodes,
            words_per_mask,
            group_words,
            last_word_mask: tail_word_mask(n_features),
            last_group_word_mask: tail_word_mask(n_groups),
            feature_group_masks,
            group_feature_masks,
            node_path_masks: vec![0u64; node_feat_len],
            node_relevant_groups: vec![0u64; node_group_len],
            node_allowed_masks: vec![0u64; node_feat_len],
        };
        tracker.reset_tree();
        Ok(tracker)
    }

    /// Resets root node `0` to `P = ∅`, `R = all groups`, `Allowed = all features`
    /// (`0` allocations).
    #[inline]
    pub fn reset_tree(&mut self) {
        if !self.active {
            return;
        }
        let w = self.words_per_mask;
        let gw = self.group_words;
        self.node_path_masks[..w].fill(0);
        let allowed = &mut self.node_allowed_masks[..w];
        allowed.fill(u64::MAX);
        allowed[w - 1] &= self.last_word_mask;
        let relevant = &mut self.node_relevant_groups[..gw];
        if self.n_groups == 0 {
            relevant.fill(0);
        } else {
            relevant.fill(u64::MAX);
            relevant[gw - 1] &= self.last_group_word_mask;
        }
    }

    /// Returns `true` when interaction constraints are active.
    #[inline]
    pub const fn is_active(&self) -> bool {
        self.active
    }

    /// Number of logical features covered by this tracker.
    #[inline]
    pub const fn n_features(&self) -> usize {
        self.n_features
    }

    /// Number of interaction constraint groups (`0` when inactive).
    #[inline]
    pub const fn n_groups(&self) -> usize {
        self.n_groups
    }

    /// Maximum node capacity pre-allocated in this tracker (`0` when inactive).
    #[inline]
    pub const fn max_nodes(&self) -> usize {
        self.max_nodes
    }

    /// Number of `u64` words per feature bitmask (`n_features.div_ceil(64)` when active, `0` when inactive).
    #[inline]
    pub const fn words_per_mask(&self) -> usize {
        self.words_per_mask
    }

    /// `O(1)` bit test returning `true` iff `feature` is permitted to split at `node_id`.
    #[inline]
    pub fn is_feature_allowed(&self, node_id: usize, feature: usize) -> bool {
        if feature >= self.n_features {
            return false;
        }
        if !self.active {
            return true;
        }
        if node_id >= self.max_nodes {
            return false;
        }
        let word = self.node_allowed_masks[node_id * self.words_per_mask + (feature >> 6)];
        ((word >> (feature & 63)) & 1) != 0
    }

    /// Returns the packed `u64` allowed feature bitmask for `node_id` (or `None` if inactive/OOB).
    #[inline]
    pub fn node_allowed_mask(&self, node_id: usize) -> Option<&[u64]> {
        if !self.active || node_id >= self.max_nodes {
            return None;
        }
        let start = node_id * self.words_per_mask;
        Some(&self.node_allowed_masks[start..start + self.words_per_mask])
    }

    /// Returns the packed `u64` path feature set `P` for `node_id` (or `None` if inactive/OOB).
    #[inline]
    pub fn node_path_mask(&self, node_id: usize) -> Option<&[u64]> {
        if !self.active || node_id >= self.max_nodes {
            return None;
        }
        let start = node_id * self.words_per_mask;
        Some(&self.node_path_masks[start..start + self.words_per_mask])
    }

    /// Propagates `P' = P ∪ {f}`, `R' = R ∩ groups(f)`, `Allowed' = P' ∪ ⋃_{m ∈ R'} G_m` from
    /// `parent_id` to both `left_id` and `right_id` with zero heap allocations.
    ///
    /// `left_id` or `right_id` may alias `parent_id` (in-place overwrite), but `left_id` and
    /// `right_id` must be distinct. Rejects out-of-bounds node/feature indices, `left_id ==
    /// right_id`, or splitting on a feature forbidden at `parent_id` with
    /// [`ArborError::InvalidData`].
    pub fn propagate_split(
        &mut self,
        parent_id: usize,
        split_feature: usize,
        left_id: usize,
        right_id: usize,
    ) -> Result<()> {
        const CTX: &str = "InteractionTracker::propagate_split";
        if split_feature >= self.n_features {
            return Err(ArborError::InvalidData {
                context: CTX,
                reason: format!(
                    "split_feature {split_feature} out of bounds for n_features={}",
                    self.n_features
                ),
            });
        }
        if !self.active {
            return Ok(());
        }
        if parent_id >= self.max_nodes || left_id >= self.max_nodes || right_id >= self.max_nodes {
            return Err(ArborError::InvalidData {
                context: CTX,
                reason: format!(
                    "node IDs (parent={parent_id}, left={left_id}, right={right_id}) out of bounds for max_nodes={}",
                    self.max_nodes
                ),
            });
        }
        if left_id == right_id {
            return Err(ArborError::InvalidData {
                context: CTX,
                reason: format!("left_id and right_id must be distinct (both {left_id})"),
            });
        }
        if !self.is_feature_allowed(parent_id, split_feature) {
            return Err(ArborError::InvalidData {
                context: CTX,
                reason: format!(
                    "feature {split_feature} is forbidden by interaction constraints at node {parent_id}"
                ),
            });
        }

        // Compute into the child that does not alias the parent, then copy to the other child.
        let (dst, other) = if left_id == parent_id {
            (right_id, left_id)
        } else {
            (left_id, right_id)
        };

        let w = self.words_per_mask;
        let gw = self.group_words;
        let (p_off, d_off, o_off) = (parent_id * w, dst * w, other * w);
        let (pg_off, dg_off, og_off) = (parent_id * gw, dst * gw, other * gw);
        let fg_off = split_feature * gw;

        // P' = P ∪ {f}; Allowed' initialized to P'.
        for idx in 0..w {
            let word = self.node_path_masks[p_off + idx];
            self.node_path_masks[d_off + idx] = word;
            self.node_allowed_masks[d_off + idx] = word;
        }
        let f_bit = 1u64 << (split_feature & 63);
        self.node_path_masks[d_off + (split_feature >> 6)] |= f_bit;
        self.node_allowed_masks[d_off + (split_feature >> 6)] |= f_bit;

        // R' = R ∩ groups(f); Allowed' |= G_m for every m ∈ R'.
        for gidx in 0..gw {
            let r_word =
                self.node_relevant_groups[pg_off + gidx] & self.feature_group_masks[fg_off + gidx];
            self.node_relevant_groups[dg_off + gidx] = r_word;
            let mut bits = r_word;
            while bits != 0 {
                let m = (gidx << 6) + bits.trailing_zeros() as usize;
                bits &= bits - 1;
                let g_off = m * w;
                for idx in 0..w {
                    self.node_allowed_masks[d_off + idx] |= self.group_feature_masks[g_off + idx];
                }
            }
        }

        self.node_path_masks.copy_within(d_off..d_off + w, o_off);
        self.node_allowed_masks.copy_within(d_off..d_off + w, o_off);
        self.node_relevant_groups
            .copy_within(dg_off..dg_off + gw, og_off);
        Ok(())
    }

    /// Copies every feature in `candidates` that is allowed at `node_id` into `out` (clearing
    /// `out` first; zero heap allocations when `out.capacity() >= candidates.len()`).
    #[inline]
    pub fn filter_allowed_features(
        &self,
        node_id: usize,
        candidates: &[usize],
        out: &mut Vec<usize>,
    ) {
        out.clear();
        for &feat in candidates {
            if self.is_feature_allowed(node_id, feat) {
                out.push(feat);
            }
        }
    }
}

// ============================================================================
// Vector-Leaf Split Evaluators (K >= 2 Outputs, Single Node)
// ============================================================================

/// Winning split candidate for a single vector-leaf node (`K >= 2` outputs).
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct VectorCandidateSplit {
    /// Summed split loss reduction across all `K` outputs (`> gain_threshold`, finite).
    pub gain: f64,
    /// Zero-based logical feature index.
    pub feature: usize,
    /// Inclusive upper-bound numerical bin index (or categorical cut rank).
    pub threshold_bin: u16,
    /// Routing direction for `missing_bin` and unseen inference `NaN`s (`true` => left).
    pub default_left: bool,
    /// Exact integer left-child sample count (`>= eff_min_samples`).
    pub left_count: u32,
    /// Exact integer right-child sample count (`>= eff_min_samples`).
    pub right_count: u32,
}

impl VectorCandidateSplit {
    /// Strict total-order tie-breaking comparator:
    /// `(gain DESC, feature ASC, threshold_bin ASC, default_left DESC)`.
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

#[inline]
#[allow(clippy::too_many_arguments)]
fn vector_right_sum_num_guarded(
    parent_sum: HistBin,
    left_sum: HistBin,
    hist: &[HistBin],
    counts: &[u32],
    k_outputs: usize,
    out_k: usize,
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
            exact.add_assign(hist[b * k_outputs + out_k]);
        }
    }
    if let Some(mb) = right_miss {
        exact.add_assign(mb);
    }
    exact
}

#[inline]
#[allow(clippy::too_many_arguments)]
fn vector_right_sum_cat_onehot_guarded(
    parent_sum: HistBin,
    left_sum: HistBin,
    hist: &[HistBin],
    entries: &[CatBinEntry],
    skip_idx: usize,
    k_outputs: usize,
    out_k: usize,
    right_miss: Option<HistBin>,
) -> HistBin {
    let diff = HistBin::subtract(parent_sum, left_sum);
    if !scalar_diff_cancelled(parent_sum, left_sum, diff) {
        return diff;
    }
    let mut exact = HistBin::zero();
    for (idx, entry) in entries.iter().enumerate() {
        if idx != skip_idx {
            exact.add_assign(hist[usize::from(entry.bin_id) * k_outputs + out_k]);
        }
    }
    if let Some(mb) = right_miss {
        exact.add_assign(mb);
    }
    exact
}

#[inline]
#[allow(clippy::too_many_arguments)]
fn vector_right_sum_cat_fisher_guarded(
    parent_sum: HistBin,
    left_sum: HistBin,
    hist: &[HistBin],
    entries: &[CatBinEntry],
    right_start: usize,
    k_outputs: usize,
    out_k: usize,
    right_miss: Option<HistBin>,
) -> HistBin {
    let diff = HistBin::subtract(parent_sum, left_sum);
    if !scalar_diff_cancelled(parent_sum, left_sum, diff) {
        return diff;
    }
    let mut exact = HistBin::zero();
    for entry in &entries[right_start..] {
        exact.add_assign(hist[usize::from(entry.bin_id) * k_outputs + out_k]);
    }
    if let Some(mb) = right_miss {
        exact.add_assign(mb);
    }
    exact
}

/// Evaluates all valid numerical thresholds for a single vector-leaf node (`K >= 1` outputs)
/// using output-contiguous histograms `hist[bin * K + k]` and shared `counts[bin]`.
///
/// Matches the exact multi-output gain formula, cancellation-guarded right-sum fallback,
/// monotone constraint handling, and total-order tie-breaking of the single-cell oblivious
/// level-0 rule. Performs zero heap allocations when `workspace` is pre-sized via
/// [`SplitWorkspace::with_max_bins_and_outputs`].
#[allow(clippy::too_many_arguments)]
pub fn evaluate_vector_numerical_feature_split(
    feature: usize,
    meta: &FeatureColumnMeta,
    hist: &[HistBin],
    counts: &[u32],
    k_outputs: usize,
    parent_sums: &[HistBin],
    parent_count: u32,
    parent_weights: &[f64],
    growth: &TreeGrowthConfig,
    reg: &RegularizationConfig,
    monotone_sign: i8,
    bounds: &[MonotoneBounds],
    workspace: &mut SplitWorkspace,
) -> Option<VectorCandidateSplit> {
    if k_outputs == 0
        || !matches!(monotone_sign, -1..=1)
        || meta.is_trivial
        || meta.num_bins <= 1
        || parent_sums.len() != k_outputs
        || parent_weights.len() != k_outputs
        || bounds.len() != k_outputs
    {
        return None;
    }
    let nb = usize::from(meta.num_bins);
    if hist.len() < nb.checked_mul(k_outputs)? || counts.len() < nb {
        return None;
    }
    let k_fin = usize::from(meta.num_non_missing_bins());
    if k_fin == 0
        || parent_count < growth.min_child_samples.saturating_mul(2)
        || counts[usize::from(meta.most_freq_bin)] == parent_count
    {
        return None;
    }

    workspace.vec_parent_gains.clear();
    let mut parent_gain_abs_sum = 0.0_f64;
    let mut any_open_bound = false;
    let mut all_unconstrained = true;
    for k in 0..k_outputs {
        let b = bounds[k];
        if !b.is_valid()
            || !parent_sums[k].sum_grad.is_finite()
            || !parent_sums[k].sum_hess.is_finite()
            || !parent_weights[k].is_finite()
        {
            return None;
        }
        if b.min != b.max {
            any_open_bound = true;
        }
        if !b.is_unconstrained() {
            all_unconstrained = false;
        }
        let pg = leaf_gain_with_bounds(parent_sums[k], reg, parent_weights[k], b);
        if !pg.is_finite() {
            return None;
        }
        workspace.vec_parent_gains.push(pg);
        parent_gain_abs_sum += pg.abs();
    }
    if !any_open_bound {
        return None;
    }

    let gain_threshold = growth
        .min_split_gain
        .max(64.0 * f64::EPSILON * parent_gain_abs_sum);

    let (miss_offset, miss_cnt) = if meta.has_missing {
        let mb = nb - 1;
        (Some(mb * k_outputs), counts[mb])
    } else {
        (None, 0)
    };
    let total_fin_cnt = parent_count.saturating_sub(miss_cnt);

    // Exact 0-ULP unconstrained fast path (`reg_alpha == 0 && max_delta_step.is_none() &&
    // path_smooth == 0 && monotone_sign == 0 && all_unconstrained`), handling BOTH `miss_cnt == 0`
    // and `miss_cnt > 0`: eliminates redundant per-bin weight divisions (`compute_leaf_weight`)
    // and constraint branches.
    if reg.reg_alpha == 0.0
        && reg.max_delta_step.is_none()
        && reg.path_smooth == 0.0
        && monotone_sign == 0
        && all_unconstrained
        && k_outputs <= 16
    {
        let min_child_samples = growth.min_child_samples;
        let min_child_weight = growth.min_child_weight;
        let reg_lambda = reg.reg_lambda;
        let parent_gains = workspace.vec_parent_gains.as_slice();
        let mut best: Option<VectorCandidateSplit> = None;
        let mut left_sums = [HistBin::zero(); 16];
        let mut miss_bins = [HistBin::zero(); 16];
        if let Some(mo) = miss_offset {
            miss_bins[..k_outputs].copy_from_slice(&hist[mo..mo + k_outputs]);
        }

        let eval_fast = |best: &mut Option<VectorCandidateSplit>,
                         threshold_bin: u16,
                         default_left: bool,
                         left_cnt: u32,
                         right_cnt: u32,
                         left_sums: &[HistBin; 16],
                         add_miss_left: bool,
                         right_start: usize,
                         right_has_miss: bool| {
            if left_cnt < min_child_samples || right_cnt < min_child_samples {
                return;
            }
            let mut total_gain = 0.0_f64;
            let mut any_valid_output = false;
            for k in 0..k_outputs {
                let mut l_sum = left_sums[k];
                if add_miss_left {
                    l_sum.add_assign(miss_bins[k]);
                }
                let r_miss = right_has_miss.then_some(miss_bins[k]);
                let r_sum = if right_start >= k_fin && right_has_miss {
                    miss_bins[k]
                } else {
                    vector_right_sum_num_guarded(
                        parent_sums[k],
                        l_sum,
                        hist,
                        counts,
                        k_outputs,
                        k,
                        right_start,
                        k_fin,
                        r_miss,
                    )
                };
                if !l_sum.sum_grad.is_finite()
                    || !l_sum.sum_hess.is_finite()
                    || !r_sum.sum_grad.is_finite()
                    || !r_sum.sum_hess.is_finite()
                    || l_sum.sum_hess <= 0.0
                    || r_sum.sum_hess <= 0.0
                    || l_sum.sum_hess < min_child_weight
                    || r_sum.sum_hess < min_child_weight
                {
                    continue;
                }
                let dl = l_sum.sum_hess + reg_lambda;
                let dr = r_sum.sum_hess + reg_lambda;
                if dl <= 0.0 || dr <= 0.0 {
                    continue;
                }
                if (dl < 1e-150 && !(-l_sum.sum_grad / dl).is_finite())
                    || (dr < 1e-150 && !(-r_sum.sum_grad / dr).is_finite())
                {
                    continue;
                }
                let lg = (l_sum.sum_grad * l_sum.sum_grad) / dl;
                let rg = (r_sum.sum_grad * r_sum.sum_grad) / dr;
                total_gain += lg + rg - parent_gains[k];
                any_valid_output = true;
            }
            if !any_valid_output || !total_gain.is_finite() || total_gain <= gain_threshold {
                return;
            }
            let cand = VectorCandidateSplit {
                gain: total_gain,
                feature,
                threshold_bin,
                default_left,
                left_count: left_cnt,
                right_count: right_cnt,
            };
            if best.as_ref().is_none_or(|b| cand.is_better_than(b)) {
                *best = Some(cand);
            }
        };

        let mut fin_l_cnt = 0u32;
        if miss_cnt == 0 {
            macro_rules! scan_no_miss_k {
                ($k_const:expr) => {{
                    let mut ls = [HistBin::zero(); $k_const];
                    let mut ps = [HistBin::zero(); $k_const];
                    let mut pg = [0.0_f64; $k_const];
                    ps.copy_from_slice(&parent_sums[..$k_const]);
                    pg.copy_from_slice(&parent_gains[..$k_const]);
                    for (t, &c) in counts.iter().enumerate().take(k_fin.saturating_sub(1)) {
                        if c == 0 {
                            continue;
                        }
                        let bin_off = t * $k_const;
                        for k in 0..$k_const {
                            ls[k].add_assign(hist[bin_off + k]);
                        }
                        fin_l_cnt = fin_l_cnt.saturating_add(c);
                        if fin_l_cnt < min_child_samples {
                            continue;
                        }
                        let Some(right_cnt) = parent_count.checked_sub(fin_l_cnt) else {
                            break;
                        };
                        if right_cnt < min_child_samples {
                            break;
                        }
                        let mut total_gain = 0.0_f64;
                        let mut any_valid = false;
                        for k in 0..$k_const {
                            let l_sum = ls[k];
                            let r_sum = vector_right_sum_num_guarded(
                                ps[k],
                                l_sum,
                                hist,
                                counts,
                                $k_const,
                                k,
                                t + 1,
                                k_fin,
                                None,
                            );
                            if !l_sum.sum_grad.is_finite()
                                || !l_sum.sum_hess.is_finite()
                                || !r_sum.sum_grad.is_finite()
                                || !r_sum.sum_hess.is_finite()
                                || l_sum.sum_hess <= 0.0
                                || r_sum.sum_hess <= 0.0
                                || l_sum.sum_hess < min_child_weight
                                || r_sum.sum_hess < min_child_weight
                            {
                                continue;
                            }
                            let dl = l_sum.sum_hess + reg_lambda;
                            let dr = r_sum.sum_hess + reg_lambda;
                            if dl <= 0.0 || dr <= 0.0 {
                                continue;
                            }
                            if (dl < 1e-150 && !(-l_sum.sum_grad / dl).is_finite())
                                || (dr < 1e-150 && !(-r_sum.sum_grad / dr).is_finite())
                            {
                                continue;
                            }
                            let lg = (l_sum.sum_grad * l_sum.sum_grad) / dl;
                            let rg = (r_sum.sum_grad * r_sum.sum_grad) / dr;
                            total_gain += lg + rg - pg[k];
                            any_valid = true;
                        }
                        if !any_valid || !total_gain.is_finite() || total_gain <= gain_threshold {
                            continue;
                        }
                        let cand = VectorCandidateSplit {
                            gain: total_gain,
                            feature,
                            threshold_bin: t as u16,
                            default_left: fin_l_cnt >= right_cnt,
                            left_count: fin_l_cnt,
                            right_count: right_cnt,
                        };
                        if best.as_ref().is_none_or(|b| cand.is_better_than(b)) {
                            best = Some(cand);
                        }
                    }
                }};
            }
            match k_outputs {
                2 => scan_no_miss_k!(2),
                3 => scan_no_miss_k!(3),
                4 => scan_no_miss_k!(4),
                7 => scan_no_miss_k!(7),
                _ => {
                    for (t, &c) in counts.iter().enumerate().take(k_fin.saturating_sub(1)) {
                        if c == 0 {
                            continue;
                        }
                        let bin_off = t * k_outputs;
                        for k in 0..k_outputs {
                            left_sums[k].add_assign(hist[bin_off + k]);
                        }
                        fin_l_cnt = fin_l_cnt.saturating_add(c);
                        if fin_l_cnt < min_child_samples {
                            continue;
                        }
                        let Some(right_cnt) = parent_count.checked_sub(fin_l_cnt) else {
                            break;
                        };
                        if right_cnt < min_child_samples {
                            break;
                        }
                        eval_fast(
                            &mut best,
                            t as u16,
                            fin_l_cnt >= right_cnt,
                            fin_l_cnt,
                            right_cnt,
                            &left_sums,
                            false,
                            t + 1,
                            false,
                        );
                    }
                }
            }
        } else {
            for (t, &c) in counts.iter().enumerate().take(k_fin.saturating_sub(1)) {
                if c == 0 {
                    continue;
                }
                let bin_off = t * k_outputs;
                for k in 0..k_outputs {
                    left_sums[k].add_assign(hist[bin_off + k]);
                }
                fin_l_cnt = fin_l_cnt.saturating_add(c);
                if fin_l_cnt == 0 || fin_l_cnt >= total_fin_cnt {
                    continue;
                }
                let tb = t as u16;
                let left_cnt_dl = fin_l_cnt.saturating_add(miss_cnt);
                if let Some(right_cnt_dl) = parent_count.checked_sub(left_cnt_dl) {
                    eval_fast(
                        &mut best,
                        tb,
                        true,
                        left_cnt_dl,
                        right_cnt_dl,
                        &left_sums,
                        true,
                        t + 1,
                        false,
                    );
                }
                if let Some(right_cnt_dr) = parent_count.checked_sub(fin_l_cnt) {
                    eval_fast(
                        &mut best,
                        tb,
                        false,
                        fin_l_cnt,
                        right_cnt_dr,
                        &left_sums,
                        false,
                        t + 1,
                        true,
                    );
                }
            }
            if total_fin_cnt > 0 {
                let last_fin = k_fin - 1;
                if counts[last_fin] > 0 {
                    let bin_off = last_fin * k_outputs;
                    for k in 0..k_outputs {
                        left_sums[k].add_assign(hist[bin_off + k]);
                    }
                    fin_l_cnt = fin_l_cnt.saturating_add(counts[last_fin]);
                }
                if fin_l_cnt > 0 {
                    eval_fast(
                        &mut best,
                        last_fin as u16,
                        false,
                        fin_l_cnt,
                        miss_cnt,
                        &left_sums,
                        false,
                        k_fin,
                        true,
                    );
                }
            }
        }
        return best;
    }

    workspace.vec_left_sums.clear();
    workspace.vec_left_sums.resize(k_outputs, HistBin::zero());

    let mut best: Option<VectorCandidateSplit> = None;

    let eval_cand = |best: &mut Option<VectorCandidateSplit>,
                     threshold_bin: u16,
                     default_left: bool,
                     left_cnt: u32,
                     right_cnt: u32,
                     left_sums: &[HistBin],
                     add_miss_left: bool,
                     right_start: usize,
                     right_has_miss: bool,
                     parent_gains: &[f64]| {
        if left_cnt < growth.min_child_samples || right_cnt < growth.min_child_samples {
            return;
        }
        let mut total_gain = 0.0_f64;
        let mut any_valid_output = false;
        for k in 0..k_outputs {
            let mut l_sum = left_sums[k];
            if add_miss_left && let Some(mo) = miss_offset {
                l_sum.add_assign(hist[mo + k]);
            }
            let r_miss = if right_has_miss {
                miss_offset.map(|mo| hist[mo + k])
            } else {
                None
            };
            let r_sum = if right_start >= k_fin && right_has_miss {
                r_miss.unwrap_or_else(HistBin::zero)
            } else {
                vector_right_sum_num_guarded(
                    parent_sums[k],
                    l_sum,
                    hist,
                    counts,
                    k_outputs,
                    k,
                    right_start,
                    k_fin,
                    r_miss,
                )
            };

            if !l_sum.sum_grad.is_finite()
                || !l_sum.sum_hess.is_finite()
                || !r_sum.sum_grad.is_finite()
                || !r_sum.sum_hess.is_finite()
                || l_sum.sum_hess <= 0.0
                || r_sum.sum_hess <= 0.0
                || l_sum.sum_hess < growth.min_child_weight
                || r_sum.sum_hess < growth.min_child_weight
            {
                continue;
            }
            let b = bounds[k];
            let wl =
                compute_leaf_weight_with_bounds(l_sum, left_cnt, reg, Some(parent_weights[k]), b);
            let wr =
                compute_leaf_weight_with_bounds(r_sum, right_cnt, reg, Some(parent_weights[k]), b);
            if !wl.is_finite() || !wr.is_finite() {
                continue;
            }
            if (monotone_sign == 1 && wl > wr) || (monotone_sign == -1 && wl < wr) {
                return;
            }
            let lg = leaf_gain_with_bounds(l_sum, reg, wl, b);
            let rg = leaf_gain_with_bounds(r_sum, reg, wr, b);
            total_gain += lg + rg - parent_gains[k];
            any_valid_output = true;
        }
        if !any_valid_output || !total_gain.is_finite() || total_gain <= gain_threshold {
            return;
        }
        let cand = VectorCandidateSplit {
            gain: total_gain,
            feature,
            threshold_bin,
            default_left,
            left_count: left_cnt,
            right_count: right_cnt,
        };
        if best.as_ref().is_none_or(|b| cand.is_better_than(b)) {
            *best = Some(cand);
        }
    };

    let mut fin_l_cnt = 0u32;
    for (t, &c) in counts.iter().enumerate().take(k_fin.saturating_sub(1)) {
        if c == 0 {
            continue;
        }
        let bin_off = t * k_outputs;
        for k in 0..k_outputs {
            workspace.vec_left_sums[k].add_assign(hist[bin_off + k]);
        }
        fin_l_cnt = fin_l_cnt.saturating_add(c);

        if fin_l_cnt == 0 || fin_l_cnt >= total_fin_cnt {
            continue;
        }
        let tb = t as u16;
        if miss_cnt == 0 {
            let Some(right_cnt) = parent_count.checked_sub(fin_l_cnt) else {
                continue;
            };
            let default_left = fin_l_cnt >= right_cnt;
            eval_cand(
                &mut best,
                tb,
                default_left,
                fin_l_cnt,
                right_cnt,
                &workspace.vec_left_sums,
                false,
                t + 1,
                false,
                &workspace.vec_parent_gains,
            );
        } else {
            let left_cnt_dl = fin_l_cnt.saturating_add(miss_cnt);
            if let Some(right_cnt_dl) = parent_count.checked_sub(left_cnt_dl) {
                eval_cand(
                    &mut best,
                    tb,
                    true,
                    left_cnt_dl,
                    right_cnt_dl,
                    &workspace.vec_left_sums,
                    true,
                    t + 1,
                    false,
                    &workspace.vec_parent_gains,
                );
            }
            if let Some(right_cnt_dr) = parent_count.checked_sub(fin_l_cnt) {
                eval_cand(
                    &mut best,
                    tb,
                    false,
                    fin_l_cnt,
                    right_cnt_dr,
                    &workspace.vec_left_sums,
                    false,
                    t + 1,
                    true,
                    &workspace.vec_parent_gains,
                );
            }
        }
    }

    // Pure `{all finite} vs {NaN}` boundary split at `t = k_fin - 1`.
    if miss_cnt > 0 && total_fin_cnt > 0 {
        let last_fin = k_fin - 1;
        if counts[last_fin] > 0 {
            let bin_off = last_fin * k_outputs;
            for k in 0..k_outputs {
                workspace.vec_left_sums[k].add_assign(hist[bin_off + k]);
            }
            fin_l_cnt = fin_l_cnt.saturating_add(counts[last_fin]);
        }
        if fin_l_cnt > 0 {
            eval_cand(
                &mut best,
                last_fin as u16,
                false,
                fin_l_cnt,
                miss_cnt,
                &workspace.vec_left_sums,
                false,
                k_fin,
                true,
                &workspace.vec_parent_gains,
            );
        }
    }

    best
}

/// Evaluates optimal categorical partitioning for a single vector-leaf node (`K >= 1` outputs)
/// using exact one-vs-rest when `k_act <= max_cat_to_onehot` and dominant-output Fisher sorting
/// (`k* = argmax_k sum_b G_{b,k}^2 / (H_{b,k} + cat_smooth)`) when `k_act > max_cat_to_onehot`.
#[allow(clippy::too_many_arguments)]
pub fn evaluate_vector_categorical_feature_split(
    feature: usize,
    meta: &FeatureColumnMeta,
    hist: &[HistBin],
    counts: &[u32],
    k_outputs: usize,
    parent_sums: &[HistBin],
    parent_count: u32,
    parent_weights: &[f64],
    growth: &TreeGrowthConfig,
    reg: &RegularizationConfig,
    cat_params: CategoricalSplitParams,
    monotone_sign: i8,
    bounds: &[MonotoneBounds],
    workspace: &mut SplitWorkspace,
) -> Result<Option<VectorCandidateSplit>> {
    workspace.cat_left_bins.clear();
    workspace.quant_left_bitset.clear();

    if !matches!(meta.kind, FeatureKind::Categorical { .. }) {
        return Err(ArborError::InvalidConfig {
            field: "feature_kind",
            reason: format!(
                "evaluate_vector_categorical_feature_split requires FeatureKind::Categorical at feature {feature}"
            ),
        });
    }
    if monotone_sign != 0 {
        return Err(ArborError::InvalidConfig {
            field: "monotone_constraints",
            reason: format!(
                "cannot apply non-zero monotone constraint ({monotone_sign}) to categorical feature {feature}"
            ),
        });
    }
    cat_params.validate()?;
    if k_outputs == 0
        || parent_sums.len() != k_outputs
        || parent_weights.len() != k_outputs
        || bounds.len() != k_outputs
    {
        return Ok(None);
    }
    if meta.is_trivial || meta.num_bins <= 1 {
        return Ok(None);
    }
    let nb = usize::from(meta.num_bins);
    if hist.len() < nb.saturating_mul(k_outputs) || counts.len() < nb {
        return Ok(None);
    }
    let k_non_missing = usize::from(meta.num_non_missing_bins());
    if k_non_missing == 0 {
        return Ok(None);
    }

    let eff_min_samples = growth.min_child_samples.max(cat_params.min_data_per_group);
    if parent_count < eff_min_samples.saturating_mul(2) {
        return Ok(None);
    }

    let (miss_offset, miss_cnt, miss_bin_id) = if meta.has_missing {
        let mb = meta.missing_bin.map_or(nb - 1, usize::from);
        if mb >= nb {
            return Ok(None);
        }
        (Some(mb * k_outputs), counts[mb], mb as u16)
    } else {
        (None, 0, k_non_missing as u16)
    };

    let cat_reg = RegularizationConfig {
        reg_lambda: reg.reg_lambda + reg.cat_l2,
        ..*reg
    };
    workspace.vec_parent_gains.clear();
    let mut parent_gain_abs_sum = 0.0_f64;
    let mut any_open_bound = false;
    for k in 0..k_outputs {
        let b = bounds[k];
        if !b.is_valid()
            || !parent_sums[k].sum_grad.is_finite()
            || !parent_sums[k].sum_hess.is_finite()
            || !parent_weights[k].is_finite()
        {
            return Ok(None);
        }
        if b.min != b.max {
            any_open_bound = true;
        }
        let pw_eval = if reg.cat_l2 > 0.0 {
            compute_leaf_weight_with_bounds(parent_sums[k], parent_count, &cat_reg, None, b)
        } else {
            parent_weights[k]
        };
        let pg = leaf_gain_with_bounds(parent_sums[k], &cat_reg, pw_eval, b);
        if !pg.is_finite() {
            return Ok(None);
        }
        workspace.vec_parent_gains.push(pg);
        parent_gain_abs_sum += pg.abs();
    }
    if !any_open_bound {
        return Ok(None);
    }
    let gain_threshold = growth
        .min_split_gain
        .max(64.0 * f64::EPSILON * parent_gain_abs_sum);

    workspace.cat_entries.clear();
    workspace.vec_active_sums.clear();
    workspace.vec_active_sums.resize(k_outputs, HistBin::zero());
    let mut active_total_cnt = 0u32;
    for (b, &c) in counts.iter().enumerate().take(k_non_missing) {
        if c == 0 {
            continue;
        }
        let off = b * k_outputs;
        for k in 0..k_outputs {
            let hb = hist[off + k];
            if !hb.sum_grad.is_finite() || !hb.sum_hess.is_finite() || hb.sum_hess < 0.0 {
                return Ok(None);
            }
            workspace.vec_active_sums[k].add_assign(hb);
        }
        workspace.cat_entries.push(CatBinEntry {
            bin_id: b as u16,
            count: c,
            sum: HistBin::zero(),
            ratio: 0.0,
        });
        active_total_cnt = active_total_cnt.saturating_add(c);
    }

    let k_act = workspace.cat_entries.len();
    if k_act == 0 || (k_act == 1 && (miss_cnt == 0 || !cat_params.allow_missing_branch)) {
        return Ok(None);
    }

    let mut best: Option<(VectorCandidateSplit, CatWinnerKind)> = None;

    let eval_cand_slice = |best: &mut Option<(VectorCandidateSplit, CatWinnerKind)>,
                           cut_rank: u16,
                           default_left: bool,
                           left_cnt: u32,
                           right_cnt: u32,
                           left_sums: &[HistBin],
                           right_fn: &dyn Fn(usize, HistBin) -> HistBin,
                           kind: CatWinnerKind,
                           parent_gains: &[f64]| {
        if left_cnt < eff_min_samples || right_cnt < eff_min_samples {
            return;
        }
        let mut total_gain = 0.0_f64;
        let mut any_valid_output = false;
        for k in 0..k_outputs {
            let l_sum = left_sums[k];
            let r_sum = right_fn(k, l_sum);
            if !l_sum.sum_grad.is_finite()
                || !l_sum.sum_hess.is_finite()
                || !r_sum.sum_grad.is_finite()
                || !r_sum.sum_hess.is_finite()
                || l_sum.sum_hess <= 0.0
                || r_sum.sum_hess <= 0.0
                || l_sum.sum_hess < growth.min_child_weight
                || r_sum.sum_hess < growth.min_child_weight
            {
                continue;
            }
            let b = bounds[k];
            let wl = compute_leaf_weight_with_bounds(
                l_sum,
                left_cnt,
                &cat_reg,
                Some(parent_weights[k]),
                b,
            );
            let wr = compute_leaf_weight_with_bounds(
                r_sum,
                right_cnt,
                &cat_reg,
                Some(parent_weights[k]),
                b,
            );
            if !wl.is_finite() || !wr.is_finite() {
                continue;
            }
            let lg = leaf_gain_with_bounds(l_sum, &cat_reg, wl, b);
            let rg = leaf_gain_with_bounds(r_sum, &cat_reg, wr, b);
            total_gain += lg + rg - parent_gains[k];
            any_valid_output = true;
        }
        if !any_valid_output || !total_gain.is_finite() || total_gain <= gain_threshold {
            return;
        }
        let cand = VectorCandidateSplit {
            gain: total_gain,
            feature,
            threshold_bin: cut_rank,
            default_left,
            left_count: left_cnt,
            right_count: right_cnt,
        };
        if best.as_ref().is_none_or(|(b, _)| cand.is_better_than(b)) {
            *best = Some((cand, kind));
        }
    };

    workspace.vec_left_sums.clear();
    workspace.vec_left_sums.resize(k_outputs, HistBin::zero());

    if k_act <= reg.max_cat_to_onehot as usize {
        let entries = workspace.cat_entries.as_slice();
        let parent_gains = workspace.vec_parent_gains.as_slice();
        for (idx, entry) in entries.iter().enumerate() {
            let cut_rank = entry.bin_id;
            let bin_off = usize::from(entry.bin_id) * k_outputs;

            if let Some(right_cnt) = parent_count.checked_sub(entry.count) {
                workspace.vec_left_sums[..k_outputs]
                    .copy_from_slice(&hist[bin_off..bin_off + k_outputs]);
                let rfn = |k: usize, ls: HistBin| {
                    let r_miss = (miss_cnt > 0).then(|| hist[miss_offset.unwrap() + k]);
                    vector_right_sum_cat_onehot_guarded(
                        parent_sums[k],
                        ls,
                        hist,
                        entries,
                        idx,
                        k_outputs,
                        k,
                        r_miss,
                    )
                };
                eval_cand_slice(
                    &mut best,
                    cut_rank,
                    false,
                    entry.count,
                    right_cnt,
                    &workspace.vec_left_sums,
                    &rfn,
                    CatWinnerKind::OneHot(entry.bin_id),
                    parent_gains,
                );
            }

            if miss_cnt > 0
                && let Some(mo) = miss_offset
            {
                let left_cnt_dl = entry.count.saturating_add(miss_cnt);
                if let Some(right_cnt_dl) = parent_count.checked_sub(left_cnt_dl) {
                    for k in 0..k_outputs {
                        let mut ls = hist[bin_off + k];
                        ls.add_assign(hist[mo + k]);
                        workspace.vec_left_sums[k] = ls;
                    }
                    let rfn = |k: usize, ls: HistBin| {
                        vector_right_sum_cat_onehot_guarded(
                            parent_sums[k],
                            ls,
                            hist,
                            entries,
                            idx,
                            k_outputs,
                            k,
                            None,
                        )
                    };
                    eval_cand_slice(
                        &mut best,
                        cut_rank,
                        true,
                        left_cnt_dl,
                        right_cnt_dl,
                        &workspace.vec_left_sums,
                        &rfn,
                        CatWinnerKind::OneHot(entry.bin_id),
                        parent_gains,
                    );
                }
            }
        }

        if cat_params.allow_missing_branch
            && miss_cnt > 0
            && active_total_cnt > 0
            && let Some(mo) = miss_offset
        {
            workspace.vec_left_sums[..k_outputs].copy_from_slice(&hist[mo..mo + k_outputs]);
            let active_sums = workspace.vec_active_sums.as_slice();
            let rfn = |k: usize, _ls: HistBin| active_sums[k];
            eval_cand_slice(
                &mut best,
                miss_bin_id,
                true,
                miss_cnt,
                active_total_cnt,
                &workspace.vec_left_sums,
                &rfn,
                CatWinnerKind::PureMissing,
                parent_gains,
            );
        }
    } else {
        // Dominant Fisher output k* = argmax_k sum_b G_{b,k}^2 / (H_{b,k} + cat_smooth) (ties k ASC).
        let mut best_k = 0usize;
        let mut best_score = f64::NEG_INFINITY;
        for k in 0..k_outputs {
            let mut score = 0.0_f64;
            for entry in &workspace.cat_entries {
                let hb = hist[usize::from(entry.bin_id) * k_outputs + k];
                let denom = hb.sum_hess + reg.cat_smooth;
                if denom > 0.0 {
                    score += (hb.sum_grad * hb.sum_grad) / denom;
                }
            }
            if score > best_score {
                best_score = score;
                best_k = k;
            }
        }
        for entry in &mut workspace.cat_entries {
            let hb = hist[usize::from(entry.bin_id) * k_outputs + best_k];
            let denom = hb.sum_hess + reg.cat_smooth;
            entry.ratio = if denom > 0.0 {
                canonicalize_zero(hb.sum_grad / denom)
            } else {
                0.0
            };
        }
        workspace.cat_entries.sort_unstable_by(|a, b| {
            a.ratio
                .total_cmp(&b.ratio)
                .then_with(|| a.bin_id.cmp(&b.bin_id))
        });

        let entries = workspace.cat_entries.as_slice();
        let parent_gains = workspace.vec_parent_gains.as_slice();
        let active_sums = workspace.vec_active_sums.as_slice();

        if cat_params.allow_missing_branch
            && miss_cnt > 0
            && active_total_cnt > 0
            && let Some(mo) = miss_offset
        {
            workspace.vec_left_sums[..k_outputs].copy_from_slice(&hist[mo..mo + k_outputs]);
            let rfn = |k: usize, _ls: HistBin| active_sums[k];
            eval_cand_slice(
                &mut best,
                0,
                true,
                miss_cnt,
                active_total_cnt,
                &workspace.vec_left_sums,
                &rfn,
                CatWinnerKind::PureMissing,
                parent_gains,
            );
        }

        let max_thr = cat_params.max_cat_threshold as usize;
        let scan_all = k_act - 1 <= max_thr;
        let left_cuts = max_thr / 2;
        let right_cuts = max_thr - left_cuts;

        workspace.vec_left_sums.fill(HistBin::zero());
        let mut prefix_cnt = 0u32;
        for (p_idx, entry) in entries.iter().enumerate().take(k_act - 1) {
            let bin_off = usize::from(entry.bin_id) * k_outputs;
            for k in 0..k_outputs {
                workspace.vec_left_sums[k].add_assign(hist[bin_off + k]);
            }
            prefix_cnt = prefix_cnt.saturating_add(entry.count);
            let p = p_idx + 1;
            let keep = scan_all || p <= left_cuts || (k_act - p) <= right_cuts;
            if !keep {
                continue;
            }
            let cut_rank = p as u16;
            if let Some(right_cnt) = parent_count.checked_sub(prefix_cnt) {
                let rfn = |k: usize, ls: HistBin| {
                    let r_miss = (miss_cnt > 0).then(|| hist[miss_offset.unwrap() + k]);
                    vector_right_sum_cat_fisher_guarded(
                        parent_sums[k],
                        ls,
                        hist,
                        entries,
                        p,
                        k_outputs,
                        k,
                        r_miss,
                    )
                };
                eval_cand_slice(
                    &mut best,
                    cut_rank,
                    false,
                    prefix_cnt,
                    right_cnt,
                    &workspace.vec_left_sums,
                    &rfn,
                    CatWinnerKind::FisherPrefix(p),
                    parent_gains,
                );
            }
            if miss_cnt > 0
                && let Some(mo) = miss_offset
            {
                let left_cnt_dl = prefix_cnt.saturating_add(miss_cnt);
                if let Some(right_cnt_dl) = parent_count.checked_sub(left_cnt_dl) {
                    for k in 0..k_outputs {
                        workspace.vec_left_sums[k].add_assign(hist[mo + k]);
                    }
                    let rfn = |k: usize, ls: HistBin| {
                        vector_right_sum_cat_fisher_guarded(
                            parent_sums[k],
                            ls,
                            hist,
                            entries,
                            p,
                            k_outputs,
                            k,
                            None,
                        )
                    };
                    eval_cand_slice(
                        &mut best,
                        cut_rank,
                        true,
                        left_cnt_dl,
                        right_cnt_dl,
                        &workspace.vec_left_sums,
                        &rfn,
                        CatWinnerKind::FisherPrefix(p),
                        parent_gains,
                    );
                    for k in 0..k_outputs {
                        workspace.vec_left_sums[k] =
                            HistBin::subtract(workspace.vec_left_sums[k], hist[mo + k]);
                    }
                }
            }
        }
    }

    let Some((winner, kind)) = best else {
        return Ok(None);
    };

    match kind {
        CatWinnerKind::OneHot(bin_id) => {
            workspace.cat_left_bins.push(bin_id);
        }
        CatWinnerKind::PureMissing => {}
        CatWinnerKind::FisherPrefix(p) => {
            for entry in &workspace.cat_entries[..p] {
                workspace.cat_left_bins.push(entry.bin_id);
            }
            workspace.cat_left_bins.sort_unstable();
        }
    }
    let quant_words = nb.div_ceil(64);
    workspace.quant_left_bitset.resize(quant_words, 0u64);
    fill_quantized_categorical_bitset_with_missing(
        &workspace.cat_left_bins,
        meta.missing_bin,
        winner.default_left,
        meta.num_bins,
        &mut workspace.quant_left_bitset,
    );

    Ok(Some(winner))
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

    fn categorical_meta(cardinality: u32, num_bins: u16, has_missing: bool) -> FeatureColumnMeta {
        FeatureColumnMeta {
            kind: FeatureKind::Categorical { cardinality },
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

    /// Brute-force subset oracle enumerating ALL non-empty bipartitions of `active_bins` (plus
    /// optional `miss_bin`) for unconstrained Fisher optimality verification.
    #[allow(clippy::too_many_arguments)]
    fn brute_force_best_categorical_gain(
        hist: &[HistBin],
        counts: &[u32],
        k_non_missing: usize,
        miss: Option<(HistBin, u32)>,
        parent_sum: HistBin,
        parent_count: u32,
        growth: &TreeGrowthConfig,
        reg: &RegularizationConfig,
        min_data_per_group: u32,
        one_hot_only: bool,
    ) -> Option<f64> {
        let active: Vec<usize> = (0..k_non_missing).filter(|&b| counts[b] > 0).collect();
        let k = active.len();
        if k == 0 {
            return None;
        }
        let eff_min = growth.min_child_samples.max(min_data_per_group);
        let cat_reg = RegularizationConfig {
            reg_lambda: reg.reg_lambda + reg.cat_l2,
            ..*reg
        };
        let parent_w = compute_leaf_weight(parent_sum, parent_count, &cat_reg, None);
        let parent_gain = leaf_gain(parent_sum, &cat_reg, parent_w);
        let gain_threshold = growth
            .min_split_gain
            .max(64.0 * f64::EPSILON * parent_gain.abs());

        let has_miss_rows = miss.is_some_and(|(_, c)| c > 0);
        let (miss_sum, miss_cnt) = miss.unwrap_or((HistBin::zero(), 0));

        let mut best_gain: Option<f64> = None;
        let mut eval = |left_sum: HistBin, left_cnt: u32, right_sum: HistBin, right_cnt: u32| {
            if left_cnt < eff_min
                || right_cnt < eff_min
                || left_sum.sum_hess <= 0.0
                || right_sum.sum_hess <= 0.0
                || left_sum.sum_hess < growth.min_child_weight
                || right_sum.sum_hess < growth.min_child_weight
            {
                return;
            }
            let lw = compute_leaf_weight(left_sum, left_cnt, &cat_reg, Some(parent_w));
            let rw = compute_leaf_weight(right_sum, right_cnt, &cat_reg, Some(parent_w));
            let g = leaf_gain(left_sum, &cat_reg, lw) + leaf_gain(right_sum, &cat_reg, rw)
                - parent_gain;
            if g.is_finite() && g > gain_threshold && best_gain.is_none_or(|b| g > b) {
                best_gain = Some(g);
            }
        };

        if one_hot_only {
            for &b in &active {
                let mut r_sum = HistBin::zero();
                let mut r_cnt = 0u32;
                for &o in &active {
                    if o != b {
                        r_sum.add_assign(hist[o]);
                        r_cnt += counts[o];
                    }
                }
                if has_miss_rows {
                    let mut r_with_m = r_sum;
                    r_with_m.add_assign(miss_sum);
                    eval(hist[b], counts[b], r_with_m, r_cnt + miss_cnt);

                    let mut l_with_m = hist[b];
                    l_with_m.add_assign(miss_sum);
                    eval(l_with_m, counts[b] + miss_cnt, r_sum, r_cnt);
                } else {
                    eval(hist[b], counts[b], r_sum, r_cnt);
                }
            }
            if has_miss_rows {
                let mut act_sum = HistBin::zero();
                let mut act_cnt = 0u32;
                for &b in &active {
                    act_sum.add_assign(hist[b]);
                    act_cnt += counts[b];
                }
                eval(miss_sum, miss_cnt, act_sum, act_cnt);
            }
            return best_gain;
        }

        // Exhaustive subset enumeration over all 2^(k + has_miss) - 2 bipartitions.
        let total_items = k + usize::from(has_miss_rows);
        let max_mask = 1u32 << (total_items - 1);
        for mask in 1..max_mask {
            let mut l_sum = HistBin::zero();
            let mut l_cnt = 0u32;
            let mut r_sum = HistBin::zero();
            let mut r_cnt = 0u32;
            for (bit, &b) in active.iter().enumerate() {
                if ((mask >> bit) & 1) != 0 {
                    l_sum.add_assign(hist[b]);
                    l_cnt += counts[b];
                } else {
                    r_sum.add_assign(hist[b]);
                    r_cnt += counts[b];
                }
            }
            if has_miss_rows {
                if ((mask >> k) & 1) != 0 {
                    l_sum.add_assign(miss_sum);
                    l_cnt += miss_cnt;
                } else {
                    r_sum.add_assign(miss_sum);
                    r_cnt += miss_cnt;
                }
            }
            eval(l_sum, l_cnt, r_sum, r_cnt);
        }
        best_gain
    }

    // M5-T08: Exact Fisher O(K log K) categorical split parity vs exhaustive 2^(K-1)-1 / 2^K-1
    // subset enumeration across K in {2, 3, 4, 5, 8, 12}, missing payloads, cat_l2 >= 0,
    // both one-hot and sorted regimes, cancellation guard, and zero workspace reallocations.
    #[test]
    fn m5_t08_fisher_categorical_exact_bruteforce_oracle_parity() {
        use arborsum_core::rng::SplitMix64;

        let mut rng = SplitMix64::new(0x5EED_F15E_0000_0008);
        let next_f64 = |r: &mut SplitMix64| -> f64 {
            let bits = r.next_u64() >> 11;
            (bits as f64) * (1.0 / ((1u64 << 53) as f64))
        };

        let growth = permissive_growth(1, 0.0);
        let mut ws = SplitWorkspace::with_max_bins(64);
        let initial_cap = ws.cat_entries_capacity();
        let initial_ptr = ws.cat_entries.as_ptr();

        for &k in &[2usize, 3, 4, 5, 8, 12] {
            for &has_missing in &[false, true] {
                for &cat_l2 in &[0.0_f64, 2.5, 10.0] {
                    for trial in 0..4 {
                        let nb = k + usize::from(has_missing);
                        let meta = categorical_meta((k + 4) as u32, nb as u16, has_missing);
                        let mut hist = vec![HistBin::zero(); nb];
                        let mut counts = vec![0u32; nb];
                        let mut parent_sum = HistBin::zero();
                        let mut parent_cnt = 0u32;

                        for b in 0..nb {
                            let c = 2 + ((rng.next_u64() % 18) as u32);
                            let h = (c as f64) * (0.2 + 2.0 * next_f64(&mut rng));
                            let g = if trial == 3 && b == 1 {
                                // Inject an exact Fisher ratio tie with bin 0.
                                (hist[0].sum_grad / hist[0].sum_hess) * h
                            } else {
                                (next_f64(&mut rng) * 2.0 - 1.0) * 5.0 * h
                            };
                            hist[b] = HistBin {
                                sum_grad: g,
                                sum_hess: h,
                            };
                            counts[b] = c;
                            parent_sum.add_assign(hist[b]);
                            parent_cnt += c;
                        }

                        // (a) Fisher sorted regime (`max_cat_to_onehot = 1`): exact global 2^K parity.
                        let reg_fisher = RegularizationConfig {
                            reg_alpha: 0.0,
                            reg_lambda: if trial % 2 == 0 { 0.0 } else { 1.0 },
                            cat_l2,
                            cat_smooth: 0.0,
                            max_cat_to_onehot: 1,
                            ..RegularizationConfig::default()
                        };
                        let params = CategoricalSplitParams::new(1, 64);
                        let pw = compute_leaf_weight(parent_sum, parent_cnt, &reg_fisher, None);

                        let got = evaluate_categorical_feature_split(
                            0,
                            &meta,
                            &hist,
                            &counts,
                            parent_sum,
                            parent_cnt,
                            pw,
                            &growth,
                            &reg_fisher,
                            params,
                            0,
                            MonotoneBounds::UNCONSTRAINED,
                            &mut ws,
                        )
                        .unwrap();

                        let miss_opt = has_missing.then_some((hist[nb - 1], counts[nb - 1]));
                        let oracle = brute_force_best_categorical_gain(
                            &hist,
                            &counts,
                            k,
                            miss_opt,
                            parent_sum,
                            parent_cnt,
                            &growth,
                            &reg_fisher,
                            1,
                            false,
                        );

                        match (got, oracle) {
                            (Some(split), Some(expected_gain)) => {
                                assert!(
                                    (split.gain - expected_gain).abs()
                                        < 1e-11 * expected_gain.abs().max(1.0),
                                    "Fisher mismatch for K={k}, has_missing={has_missing}, cat_l2={cat_l2}, trial={trial}: got={}, oracle={expected_gain}",
                                    split.gain
                                );
                                // Verify workspace left_bins + default_left exactly reconstruct left/right sums and counts.
                                let mut recon_l_sum = HistBin::zero();
                                let mut recon_l_cnt = 0u32;
                                let mut prev_b: Option<u16> = None;
                                for &b in ws.cat_left_bins() {
                                    if let Some(pb) = prev_b {
                                        assert!(pb < b, "cat_left_bins must be strictly ascending");
                                    }
                                    prev_b = Some(b);
                                    assert!(bitset_contains(
                                        ws.quant_left_bitset(),
                                        usize::from(b)
                                    ));
                                    recon_l_sum.add_assign(hist[usize::from(b)]);
                                    recon_l_cnt += counts[usize::from(b)];
                                }
                                if has_missing && split.default_left {
                                    recon_l_sum.add_assign(hist[nb - 1]);
                                    recon_l_cnt += counts[nb - 1];
                                }
                                assert_eq!(recon_l_cnt, split.left_count);
                                assert_eq!(parent_cnt - recon_l_cnt, split.right_count);
                                assert!(
                                    (recon_l_sum.sum_grad - split.left_sum.sum_grad).abs() < 1e-11
                                );
                                assert!(
                                    (recon_l_sum.sum_hess - split.left_sum.sum_hess).abs() < 1e-11
                                );
                            }
                            (None, None) => {}
                            (g, o) => panic!(
                                "Fisher Some/None mismatch for K={k}, has_missing={has_missing}, cat_l2={cat_l2}: got={g:?}, oracle={o:?}"
                            ),
                        }

                        // (b) One-hot regime (`max_cat_to_onehot = 4`) for K <= 4.
                        if k <= 4 {
                            let reg_oh = RegularizationConfig {
                                max_cat_to_onehot: 4,
                                ..reg_fisher
                            };
                            let got_oh = evaluate_categorical_feature_split(
                                0,
                                &meta,
                                &hist,
                                &counts,
                                parent_sum,
                                parent_cnt,
                                pw,
                                &growth,
                                &reg_oh,
                                params,
                                0,
                                MonotoneBounds::UNCONSTRAINED,
                                &mut ws,
                            )
                            .unwrap();
                            let oracle_oh = brute_force_best_categorical_gain(
                                &hist, &counts, k, miss_opt, parent_sum, parent_cnt, &growth,
                                &reg_oh, 1, true,
                            );
                            match (got_oh, oracle_oh) {
                                (Some(s), Some(exp)) => {
                                    assert!(
                                        (s.gain - exp).abs() < 1e-11 * exp.abs().max(1.0),
                                        "One-hot mismatch for K={k}: got={}, oracle={exp}",
                                        s.gain
                                    );
                                    assert!(ws.cat_left_bins().len() <= 1);
                                    // For K in {2, 3}, one-hot MUST equal full 2^K optimum.
                                    if k <= 3
                                        && let Some(full_opt) = oracle
                                    {
                                        assert!(
                                            (s.gain - full_opt).abs()
                                                < 1e-11 * full_opt.abs().max(1.0)
                                        );
                                    }
                                }
                                (None, None) => {}
                                (g, o) => {
                                    panic!("One-hot Some/None mismatch: got={g:?}, oracle={o:?}")
                                }
                            }
                        }
                    }
                }
            }
        }

        // Planted K=4 2-vs-2 split: max_cat_to_onehot=4 picks 1-vs-3, max_cat_to_onehot=3 uses Fisher
        // and recovers the exact optimal 2-vs-2 split {0, 2} vs {1, 3}.
        let meta4 = categorical_meta(4, 4, false);
        let hist4 = [
            HistBin {
                sum_grad: -100.0,
                sum_hess: 10.0,
            },
            HistBin {
                sum_grad: 100.0,
                sum_hess: 10.0,
            },
            HistBin {
                sum_grad: -100.0,
                sum_hess: 10.0,
            },
            HistBin {
                sum_grad: 100.0,
                sum_hess: 10.0,
            },
        ];
        let cnt4 = [10u32; 4];
        let p4 = HistBin {
            sum_grad: 0.0,
            sum_hess: 40.0,
        };
        let reg_oh4 = RegularizationConfig {
            cat_l2: 0.0,
            cat_smooth: 0.0,
            max_cat_to_onehot: 4,
            ..RegularizationConfig::default()
        };
        let split_oh4 = evaluate_categorical_feature_split(
            0,
            &meta4,
            &hist4,
            &cnt4,
            p4,
            40,
            0.0,
            &growth,
            &reg_oh4,
            CategoricalSplitParams::default(),
            0,
            MonotoneBounds::UNCONSTRAINED,
            &mut ws,
        )
        .unwrap()
        .unwrap();
        assert_eq!(ws.cat_left_bins().len(), 1);

        let reg_fisher4 = RegularizationConfig {
            max_cat_to_onehot: 3,
            ..reg_oh4
        };
        let split_f4 = evaluate_categorical_feature_split(
            0,
            &meta4,
            &hist4,
            &cnt4,
            p4,
            40,
            0.0,
            &growth,
            &reg_fisher4,
            CategoricalSplitParams::default(),
            0,
            MonotoneBounds::UNCONSTRAINED,
            &mut ws,
        )
        .unwrap()
        .unwrap();
        assert_eq!(ws.cat_left_bins(), &[0, 2]);
        assert!((split_f4.gain - 4000.0).abs() < 1e-11);
        assert!(split_f4.gain > split_oh4.gain * 2.5);

        // Cancellation guard test: extreme 1e12 weight in bin 0 vs 1.0 weight in bins 1..3.
        let meta_cancel = categorical_meta(4, 4, false);
        let hist_cancel = [
            HistBin {
                sum_grad: -1e12,
                sum_hess: 1e12,
            },
            HistBin {
                sum_grad: 1.0,
                sum_hess: 1.0,
            },
            HistBin {
                sum_grad: 2.0,
                sum_hess: 1.0,
            },
            HistBin {
                sum_grad: 3.0,
                sum_hess: 1.0,
            },
        ];
        let p_cancel = HistBin {
            sum_grad: -1e12 + 6.0,
            sum_hess: 1e12 + 3.0,
        };
        let pw_cancel = compute_leaf_weight(p_cancel, 40, &reg_fisher4, None);
        let s_cancel = evaluate_categorical_feature_split(
            0,
            &meta_cancel,
            &hist_cancel,
            &cnt4,
            p_cancel,
            40,
            pw_cancel,
            &growth,
            &reg_fisher4,
            CategoricalSplitParams::default(),
            0,
            MonotoneBounds::UNCONSTRAINED,
            &mut ws,
        )
        .unwrap()
        .unwrap();
        assert_eq!(ws.cat_left_bins(), &[0]);
        assert!((s_cancel.right_sum.sum_grad - 6.0).abs() < 1e-12);
        assert!((s_cancel.right_sum.sum_hess - 3.0).abs() < 1e-12);

        // Zero workspace reallocation invariant across all trials.
        assert_eq!(ws.cat_entries_capacity(), initial_cap);
        assert_eq!(ws.cat_entries.as_ptr(), initial_ptr);
    }

    // M5-T09: Categorical regularization (`cat_smooth`, `cat_l2`, `min_data_per_group`,
    // `max_cat_threshold`), bidirectional `missing_bin` routing, `allow_missing_branch`,
    // multi-thread total-order tie-breaking, and strict invalid-input rejection.
    #[test]
    fn m5_t09_categorical_regularization_missing_routing_and_tie_breaking() {
        let mut ws = SplitWorkspace::with_max_bins(64);
        let growth1 = permissive_growth(1, 0.0);

        // (a) `cat_smooth` suppresses a 1-sample extreme-ratio outlier bin.
        // Bin 0: 1 noisy outlier (g = -10.0, h = 0.1 -> raw ratio = -100.0, smoothed(100) = -0.1)
        // Bin 1: 50 clean negative-grad samples (g = -100.0, h = 50.0 -> raw ratio = -2.0, smoothed(100) = -0.667)
        // Bin 2: 50 clean positive-grad samples (g = +100.0, h = 50.0 -> raw ratio = +2.0, smoothed(100) = +0.667)
        // Bin 3: 50 clean positive-grad samples (g = +110.0, h = 50.0 -> raw ratio = +2.2, smoothed(100) = +0.733)
        // Bin 4: 50 neutral samples (g = 0.0, h = 50.0 -> ratio = 0.0)
        // Under cat_smooth=0, sorted order is [0 (-100), 1 (-2), 4 (0), 2 (+2), 3 (+2.2)] => bin 0 grouped with bin 1.
        // Under cat_smooth=100, sorted order is [1 (-0.667), 0 (-0.1), 4 (0), 2 (+0.667), 3 (+0.733)] => bin 1 isolated first!
        let meta5 = categorical_meta(5, 5, false);
        let hist_sm = [
            HistBin {
                sum_grad: -10.0,
                sum_hess: 0.1,
            },
            HistBin {
                sum_grad: -100.0,
                sum_hess: 50.0,
            },
            HistBin {
                sum_grad: 100.0,
                sum_hess: 50.0,
            },
            HistBin {
                sum_grad: 110.0,
                sum_hess: 50.0,
            },
            HistBin {
                sum_grad: 0.0,
                sum_hess: 50.0,
            },
        ];
        let cnt_sm = [1u32, 50, 50, 50, 50];
        let p_sm = HistBin {
            sum_grad: 100.0,
            sum_hess: 200.1,
        };
        let reg_no_smooth = RegularizationConfig {
            cat_l2: 0.0,
            cat_smooth: 0.0,
            max_cat_to_onehot: 1,
            ..RegularizationConfig::default()
        };
        let pw_sm = compute_leaf_weight(p_sm, 201, &reg_no_smooth, None);
        // Require max_cat_threshold=2 so only cut p=1 and p=4 are evaluated, highlighting ordering.
        let s_no_sm = evaluate_categorical_feature_split(
            0,
            &meta5,
            &hist_sm,
            &cnt_sm,
            p_sm,
            201,
            pw_sm,
            &permissive_growth(10, 0.0),
            &reg_no_smooth,
            CategoricalSplitParams::new(10, 2),
            0,
            MonotoneBounds::UNCONSTRAINED,
            &mut ws,
        )
        .unwrap()
        .unwrap();
        // With cat_smooth=0, p=1 has count 1 < 10 (rejected!), so p=4 wins (bin 3 goes right).
        assert_eq!(ws.cat_left_bins(), &[0, 1, 2, 4]);

        let reg_high_smooth = RegularizationConfig {
            cat_smooth: 100.0,
            ..reg_no_smooth
        };
        let s_hi_sm = evaluate_categorical_feature_split(
            0,
            &meta5,
            &hist_sm,
            &cnt_sm,
            p_sm,
            201,
            pw_sm,
            &permissive_growth(10, 0.0),
            &reg_high_smooth,
            CategoricalSplitParams::new(10, 2),
            0,
            MonotoneBounds::UNCONSTRAINED,
            &mut ws,
        )
        .unwrap()
        .unwrap();
        // With cat_smooth=100, bin 1 (count=50) moves ahead of noisy 1-sample bin 0 to p=1 and wins!
        assert_eq!(ws.cat_left_bins(), &[1]);
        assert!(s_hi_sm.gain > s_no_sm.gain);

        // (b) `cat_l2` strictly penalizes gain AND never produces fake positive gain on a constant
        // target even when `bounds` / `max_delta_step` / `path_smooth` are active!
        let meta2 = categorical_meta(2, 2, false);
        let hist_const = [
            HistBin {
                sum_grad: -10.0,
                sum_hess: 10.0,
            },
            HistBin {
                sum_grad: -10.0,
                sum_hess: 10.0,
            },
        ];
        let cnt_const = [10u32, 10];
        let p_const = HistBin {
            sum_grad: -20.0,
            sum_hess: 20.0,
        };
        let reg_high_cat_l2 = RegularizationConfig {
            reg_alpha: 0.5,
            reg_lambda: 0.0,
            max_delta_step: Some(2.0),
            path_smooth: 5.0,
            cat_l2: 100.0,
            cat_smooth: 0.0,
            max_cat_to_onehot: 4,
            ..RegularizationConfig::default()
        };
        let pw_const = compute_leaf_weight(p_const, 20, &RegularizationConfig::default(), None);
        let bounds_tight = MonotoneBounds::try_new(0.0, 0.5).unwrap();
        assert!(
            evaluate_categorical_feature_split(
                0,
                &meta2,
                &hist_const,
                &cnt_const,
                p_const,
                20,
                pw_const,
                &growth1,
                &reg_high_cat_l2,
                CategoricalSplitParams::default(),
                0,
                bounds_tight,
                &mut ws,
            )
            .unwrap()
            .is_none(),
            "constant target with cat_l2=100 + bounds + path_smooth must NEVER emit fake positive gain"
        );

        // Higher cat_l2 strictly reduces gain on a real signal.
        let hist_sig = [
            HistBin {
                sum_grad: -20.0,
                sum_hess: 10.0,
            },
            HistBin {
                sum_grad: 20.0,
                sum_hess: 10.0,
            },
        ];
        let p_sig = HistBin {
            sum_grad: 0.0,
            sum_hess: 20.0,
        };
        let reg_l2_0 = RegularizationConfig {
            cat_l2: 0.0,
            ..RegularizationConfig::default()
        };
        let reg_l2_20 = RegularizationConfig {
            cat_l2: 20.0,
            ..RegularizationConfig::default()
        };
        let g0 = evaluate_categorical_feature_split(
            0,
            &meta2,
            &hist_sig,
            &cnt_const,
            p_sig,
            20,
            0.0,
            &growth1,
            &reg_l2_0,
            CategoricalSplitParams::default(),
            0,
            MonotoneBounds::UNCONSTRAINED,
            &mut ws,
        )
        .unwrap()
        .unwrap()
        .gain;
        let g20 = evaluate_categorical_feature_split(
            0,
            &meta2,
            &hist_sig,
            &cnt_const,
            p_sig,
            20,
            0.0,
            &growth1,
            &reg_l2_20,
            CategoricalSplitParams::default(),
            0,
            MonotoneBounds::UNCONSTRAINED,
            &mut ws,
        )
        .unwrap()
        .unwrap()
        .gain;
        assert!((g0 - 80.0).abs() < 1e-12);
        assert!((g20 - (800.0 / 30.0)).abs() < 1e-12);
        assert!(g20 < g0);

        // (c) Exact integer `u32` `min_data_per_group` (Trap M5-Trap-07: heterogeneous Hessians).
        // Bin 0: 99 confident rows (H=0.0099); Bin 1: 1 uncertain row (H=0.25, huge Hessian fraction).
        let hist_het = [
            HistBin {
                sum_grad: 0.0099,
                sum_hess: 0.0099,
            },
            HistBin {
                sum_grad: -0.5,
                sum_hess: 0.25,
            },
        ];
        let cnt_het = [99u32, 1];
        let p_het = HistBin {
            sum_grad: 0.0099 - 0.5,
            sum_hess: 0.2599,
        };
        let pw_het = compute_leaf_weight(p_het, 100, &reg_l2_0, None);
        assert!(
            evaluate_categorical_feature_split(
                0,
                &meta2,
                &hist_het,
                &cnt_het,
                p_het,
                100,
                pw_het,
                &growth1,
                &reg_l2_0,
                CategoricalSplitParams::new(10, 32),
                0,
                MonotoneBounds::UNCONSTRAINED,
                &mut ws,
            )
            .unwrap()
            .is_none(),
            "1-sample bin must be rejected by exact min_data_per_group=10 despite 96% Hessian mass"
        );

        // Strict boundary check: min_data_per_group=50 rejects 49 vs 51, accepts 50 vs 50.
        let cnt_49_51 = [49u32, 51];
        let cnt_50_50 = [50u32, 50];
        assert!(
            evaluate_categorical_feature_split(
                0,
                &meta2,
                &hist_sig,
                &cnt_49_51,
                p_sig,
                100,
                0.0,
                &growth1,
                &reg_l2_0,
                CategoricalSplitParams::new(50, 32),
                0,
                MonotoneBounds::UNCONSTRAINED,
                &mut ws,
            )
            .unwrap()
            .is_none()
        );
        assert!(
            evaluate_categorical_feature_split(
                0,
                &meta2,
                &hist_sig,
                &cnt_50_50,
                p_sig,
                100,
                0.0,
                &growth1,
                &reg_l2_0,
                CategoricalSplitParams::new(50, 32),
                0,
                MonotoneBounds::UNCONSTRAINED,
                &mut ws,
            )
            .unwrap()
            .is_some()
        );

        // (d) `max_cat_threshold` scans negative/positive ratio ends when K_act - 1 > max_cat_threshold.
        let k_big = 20usize;
        let meta_big = categorical_meta(20, 20, false);
        let mut hist_big = Vec::with_capacity(k_big);
        let mut cnt_big = vec![10u32; k_big];
        let mut p_big = HistBin::zero();
        for i in 0..k_big {
            // Bins 0..10 have g = -10 - 0.01*(10-i); bins 10..20 have g = +10 + 0.01*(i-10).
            // Unique global peak is at middle cut p = 10.
            let g = if i < 10 {
                -10.0 - 0.01 * ((10 - i) as f64)
            } else {
                10.0 + 0.01 * ((i - 10) as f64)
            };
            let b = HistBin {
                sum_grad: g,
                sum_hess: 10.0,
            };
            hist_big.push(b);
            p_big.add_assign(b);
        }
        let reg_f = RegularizationConfig {
            cat_l2: 0.0,
            cat_smooth: 0.0,
            max_cat_to_onehot: 1,
            ..RegularizationConfig::default()
        };
        let s_capped = evaluate_categorical_feature_split(
            0,
            &meta_big,
            &hist_big,
            &cnt_big,
            p_big,
            200,
            0.0,
            &growth1,
            &reg_f,
            CategoricalSplitParams::new(1, 6),
            0,
            MonotoneBounds::UNCONSTRAINED,
            &mut ws,
        )
        .unwrap()
        .unwrap();
        assert!(
            ws.cat_left_bins().len() == 3 || ws.cat_left_bins().len() == 17,
            "max_cat_threshold=6 must restrict cuts to p<=3 or p>=17, got len={}",
            ws.cat_left_bins().len()
        );
        let s_full = evaluate_categorical_feature_split(
            0,
            &meta_big,
            &hist_big,
            &cnt_big,
            p_big,
            200,
            0.0,
            &growth1,
            &reg_f,
            CategoricalSplitParams::new(1, 32),
            0,
            MonotoneBounds::UNCONSTRAINED,
            &mut ws,
        )
        .unwrap()
        .unwrap();
        assert_eq!(ws.cat_left_bins().len(), 10);
        assert!(s_full.gain > s_capped.gain);
        cnt_big.clear();

        // (e) Bidirectional `missing_bin` routing + `allow_missing_branch`.
        let meta3m = categorical_meta(4, 4, true); // bins 0,1,2 non-missing, bin 3 missing
        let p_m = HistBin {
            sum_grad: 0.0,
            sum_hess: 40.0,
        };
        // Missing matches bin 0 (negative grad) -> default_left = true.
        let hist_ml = [
            HistBin {
                sum_grad: -30.0,
                sum_hess: 10.0,
            },
            HistBin {
                sum_grad: 30.0,
                sum_hess: 10.0,
            },
            HistBin {
                sum_grad: 30.0,
                sum_hess: 10.0,
            },
            HistBin {
                sum_grad: -30.0,
                sum_hess: 10.0,
            },
        ];
        let cnt_m = [10u32, 10, 10, 10];
        let s_ml = evaluate_categorical_feature_split(
            0,
            &meta3m,
            &hist_ml,
            &cnt_m,
            p_m,
            40,
            0.0,
            &growth1,
            &reg_f,
            CategoricalSplitParams::default(),
            0,
            MonotoneBounds::UNCONSTRAINED,
            &mut ws,
        )
        .unwrap()
        .unwrap();
        assert!(s_ml.default_left);
        assert_eq!(ws.cat_left_bins(), &[0]);
        assert_eq!(s_ml.left_count, 20);

        // Missing matches bins 1,2 (positive grad) -> default_left = false.
        let hist_mr = [
            HistBin {
                sum_grad: -60.0,
                sum_hess: 10.0,
            },
            HistBin {
                sum_grad: 20.0,
                sum_hess: 10.0,
            },
            HistBin {
                sum_grad: 20.0,
                sum_hess: 10.0,
            },
            HistBin {
                sum_grad: 20.0,
                sum_hess: 10.0,
            },
        ];
        let s_mr = evaluate_categorical_feature_split(
            0,
            &meta3m,
            &hist_mr,
            &cnt_m,
            p_m,
            40,
            0.0,
            &growth1,
            &reg_f,
            CategoricalSplitParams::default(),
            0,
            MonotoneBounds::UNCONSTRAINED,
            &mut ws,
        )
        .unwrap()
        .unwrap();
        assert!(!s_mr.default_left);
        assert_eq!(ws.cat_left_bins(), &[0]);
        assert_eq!(s_mr.left_count, 10);
        assert_eq!(s_mr.right_count, 30);

        // Pure missingness split: all active categories have g=+10, missing has g=-30.
        let hist_pm = [
            HistBin {
                sum_grad: 10.0,
                sum_hess: 10.0,
            },
            HistBin {
                sum_grad: 10.0,
                sum_hess: 10.0,
            },
            HistBin {
                sum_grad: 10.0,
                sum_hess: 10.0,
            },
            HistBin {
                sum_grad: -30.0,
                sum_hess: 10.0,
            },
        ];
        let s_pm = evaluate_categorical_feature_split(
            0,
            &meta3m,
            &hist_pm,
            &cnt_m,
            p_m,
            40,
            0.0,
            &growth1,
            &reg_f,
            CategoricalSplitParams::default(),
            0,
            MonotoneBounds::UNCONSTRAINED,
            &mut ws,
        )
        .unwrap()
        .unwrap();
        assert!(s_pm.default_left);
        assert!(ws.cat_left_bins().is_empty());
        assert_eq!(s_pm.left_count, 10);
        assert_eq!(s_pm.right_count, 30);

        // With `allow_missing_branch = false`, pure missingness is suppressed; K_act==1 + missing -> None.
        let no_miss_branch = CategoricalSplitParams {
            allow_missing_branch: false,
            ..CategoricalSplitParams::default()
        };
        let meta1m = categorical_meta(2, 2, true);
        let hist_1m = [
            HistBin {
                sum_grad: 30.0,
                sum_hess: 10.0,
            },
            HistBin {
                sum_grad: -30.0,
                sum_hess: 10.0,
            },
        ];
        let cnt_1m = [10u32, 10];
        let p_1m = HistBin {
            sum_grad: 0.0,
            sum_hess: 20.0,
        };
        assert!(
            evaluate_categorical_feature_split(
                0,
                &meta1m,
                &hist_1m,
                &cnt_1m,
                p_1m,
                20,
                0.0,
                &growth1,
                &reg_f,
                CategoricalSplitParams::default(),
                0,
                MonotoneBounds::UNCONSTRAINED,
                &mut ws,
            )
            .unwrap()
            .is_some()
        );
        assert!(
            evaluate_categorical_feature_split(
                0,
                &meta1m,
                &hist_1m,
                &cnt_1m,
                p_1m,
                20,
                0.0,
                &growth1,
                &reg_f,
                no_miss_branch,
                0,
                MonotoneBounds::UNCONSTRAINED,
                &mut ws,
            )
            .unwrap()
            .is_none()
        );

        // (f) Total-order tie-breaking across 1, 2, 4, 8 threads + `save_current_as_best_categorical`.
        let num_features = 12usize;
        let mut ref_winner: Option<(CandidateSplit, Vec<u16>)> = None;
        for n_threads in [1usize, 2, 4, 8] {
            let pool = ThreadPool::new(n_threads).unwrap();
            let mut scratch =
                PerThreadScratch::<(Option<CandidateSplit>, SplitWorkspace)>::try_new_with(
                    n_threads,
                    |_| (None, SplitWorkspace::with_max_bins(16)),
                )
                .unwrap();
            scratch
                .for_each_thread(&pool, |tid, (slot_best, tws)| {
                    *slot_best = None;
                    tws.clear_best_categorical();
                    let base = num_features / n_threads;
                    let rem = num_features % n_threads;
                    let start = tid * base + tid.min(rem);
                    let end = start + base + usize::from(tid < rem);
                    for f in start..end {
                        if let Some(cand) = evaluate_categorical_feature_split(
                            f,
                            &meta3m,
                            &hist_ml,
                            &cnt_m,
                            p_m,
                            40,
                            0.0,
                            &growth1,
                            &reg_f,
                            CategoricalSplitParams::default(),
                            0,
                            MonotoneBounds::UNCONSTRAINED,
                            tws,
                        )
                        .unwrap()
                            && slot_best.as_ref().is_none_or(|b| cand.is_better_than(b))
                        {
                            *slot_best = Some(cand);
                            tws.save_current_as_best_categorical();
                        }
                    }
                })
                .unwrap();

            let mut best: Option<(CandidateSplit, Vec<u16>)> = None;
            for (cand_opt, tws) in scratch.iter() {
                if let Some(cand) = *cand_opt
                    && best.as_ref().is_none_or(|(b, _)| cand.is_better_than(b))
                {
                    best = Some((cand, tws.best_cat_left_bins().to_vec()));
                }
            }
            let best = best.unwrap();
            assert_eq!(best.0.feature, 0);
            if let Some(ref r) = ref_winner {
                assert_eq!(&best, r);
            } else {
                ref_winner = Some(best);
            }
        }

        // (g) Explicit structured error rejections on invalid categorical inputs.
        assert!(matches!(
            evaluate_categorical_feature_split(
                0,
                &numerical_meta(4, false),
                &hist_ml,
                &cnt_m,
                p_m,
                40,
                0.0,
                &growth1,
                &reg_f,
                CategoricalSplitParams::default(),
                0,
                MonotoneBounds::UNCONSTRAINED,
                &mut ws,
            ),
            Err(ArborError::InvalidConfig {
                field: "feature_kind",
                ..
            })
        ));
        for bad_sign in [-1i8, 1i8, 2i8] {
            assert!(matches!(
                evaluate_categorical_feature_split(
                    0,
                    &meta3m,
                    &hist_ml,
                    &cnt_m,
                    p_m,
                    40,
                    0.0,
                    &growth1,
                    &reg_f,
                    CategoricalSplitParams::default(),
                    bad_sign,
                    MonotoneBounds::UNCONSTRAINED,
                    &mut ws,
                ),
                Err(ArborError::InvalidConfig {
                    field: "monotone_constraints",
                    ..
                })
            ));
        }
        assert!(matches!(
            evaluate_categorical_feature_split(
                0,
                &meta3m,
                &hist_ml,
                &cnt_m,
                p_m,
                40,
                0.0,
                &growth1,
                &reg_f,
                CategoricalSplitParams::new(0, 32),
                0,
                MonotoneBounds::UNCONSTRAINED,
                &mut ws,
            ),
            Err(ArborError::InvalidConfig {
                field: "min_data_per_group",
                ..
            })
        ));
        assert!(matches!(
            evaluate_categorical_feature_split(
                0,
                &meta3m,
                &hist_ml,
                &cnt_m,
                p_m,
                40,
                0.0,
                &growth1,
                &reg_f,
                CategoricalSplitParams::new(1, 0),
                0,
                MonotoneBounds::UNCONSTRAINED,
                &mut ws,
            ),
            Err(ArborError::InvalidConfig {
                field: "max_cat_threshold",
                ..
            })
        ));
        assert!(matches!(
            evaluate_categorical_feature_split(
                0,
                &meta3m,
                &hist_ml,
                &cnt_m,
                p_m,
                40,
                0.0,
                &growth1,
                &reg_f,
                CategoricalSplitParams::default(),
                0,
                MonotoneBounds { min: 2.0, max: 1.0 },
                &mut ws,
            ),
            Err(ArborError::InvalidConfig {
                field: "monotone_bounds",
                ..
            })
        ));
        assert!(matches!(
            evaluate_categorical_feature_split(
                0,
                &meta3m,
                &hist_ml,
                &cnt_m,
                p_m,
                40,
                0.0,
                &growth1,
                &RegularizationConfig {
                    cat_l2: -1.0,
                    ..reg_f
                },
                CategoricalSplitParams::default(),
                0,
                MonotoneBounds::UNCONSTRAINED,
                &mut ws,
            ),
            Err(ArborError::InvalidConfig {
                field: "cat_l2",
                ..
            })
        ));
        assert!(matches!(
            evaluate_categorical_feature_split(
                0,
                &meta3m,
                &hist_ml,
                &cnt_m,
                p_m,
                40,
                0.0,
                &growth1,
                &RegularizationConfig {
                    cat_smooth: f64::NAN,
                    ..reg_f
                },
                CategoricalSplitParams::default(),
                0,
                MonotoneBounds::UNCONSTRAINED,
                &mut ws,
            ),
            Err(ArborError::InvalidConfig {
                field: "cat_smooth",
                ..
            })
        ));
        assert!(matches!(
            evaluate_categorical_feature_split(
                0,
                &meta3m,
                &hist_ml,
                &cnt_m,
                p_m,
                40,
                0.0,
                &growth1,
                &RegularizationConfig {
                    max_cat_to_onehot: 0,
                    ..reg_f
                },
                CategoricalSplitParams::default(),
                0,
                MonotoneBounds::UNCONSTRAINED,
                &mut ws,
            ),
            Err(ArborError::InvalidConfig {
                field: "max_cat_to_onehot",
                ..
            })
        ));

        // Zero-Hessian active bin with `cat_smooth == 0.0` must never produce NaN ratios or NaN gains.
        let hist_zero_h = [
            HistBin {
                sum_grad: 0.0,
                sum_hess: 0.0,
            },
            HistBin {
                sum_grad: -20.0,
                sum_hess: 10.0,
            },
            HistBin {
                sum_grad: 20.0,
                sum_hess: 10.0,
            },
            HistBin::zero(),
        ];
        let cnt_zero_h = [5u32, 10, 10, 0];
        let p_zero_h = HistBin {
            sum_grad: 0.0,
            sum_hess: 20.0,
        };
        let s_zh = evaluate_categorical_feature_split(
            0,
            &meta3m,
            &hist_zero_h,
            &cnt_zero_h,
            p_zero_h,
            25,
            0.0,
            &growth1,
            &reg_f,
            CategoricalSplitParams::default(),
            0,
            MonotoneBounds::UNCONSTRAINED,
            &mut ws,
        )
        .unwrap()
        .unwrap();
        assert!(
            s_zh.gain.is_finite() && s_zh.left_weight.is_finite() && s_zh.right_weight.is_finite()
        );
        assert!(
            !s_zh.default_left,
            "miss_cnt == 0 must emit canonical default_left = false"
        );
    }

    // M5-T10: Exhaustive differential parity proof between quantized `CategoricalBinMapper` +
    // `SplitDecision` and raw-float `FlatTree::predict_row_f64` / `predict_row_f32` via
    // complement-aware `encode_raw_categorical_bitset` across mapped, inactive, rare-folded,
    // unseen (in-range and out-of-range), negative, fractional, and `NaN` inputs.
    #[test]
    fn m5_t10_complement_aware_raw_cat_bitset_flattree_exhaustive_parity() {
        use arborsum_core::binning::{BinLookup, BinMapper, BinMapperKind};
        use arborsum_core::config::BinningConfig;
        use arborsum_core::partition::{SplitDecision, SplitKind};
        use arborsum_core::tree::{FlatTree, TreeNode};

        let bin_cfg = BinningConfig {
            max_bin: 64,
            min_data_in_bin: 3,
            ..BinningConfig::default()
        };

        // Dataset 1 (`has_missing = true`): frequent categories across multiple u64 words
        // (0, 1, 5, 63, 64, 65, 127, 128, 150), rare categories folded into missing_bin
        // (2, 66, 130 with count=1 < min_data_in_bin=3), plus explicit NaN and -1.0.
        let mut train_with_miss = Vec::new();
        for &cat in &[0.0_f64, 1.0, 5.0, 63.0, 64.0, 65.0, 127.0, 128.0, 150.0] {
            for _ in 0..5 {
                train_with_miss.push(cat);
            }
        }
        train_with_miss.extend_from_slice(&[2.0, 66.0, 130.0, f64::NAN, -1.0]);
        let mapper_with_miss = BinMapper::fit_column(
            &train_with_miss,
            FeatureKind::Categorical { cardinality: 200 },
            &bin_cfg,
        )
        .unwrap();
        assert!(mapper_with_miss.has_missing());
        assert!(mapper_with_miss.missing_bin().is_some());

        // Dataset 2 (`has_missing = false`): all observed categories frequent, zero missing values.
        let mut train_no_miss = Vec::new();
        for &cat in &[0.0_f64, 3.0, 64.0, 129.0] {
            for _ in 0..5 {
                train_no_miss.push(cat);
            }
        }
        let mapper_no_miss = BinMapper::fit_column(
            &train_no_miss,
            FeatureKind::Categorical { cardinality: 200 },
            &bin_cfg,
        )
        .unwrap();
        assert!(!mapper_no_miss.has_missing());
        assert!(mapper_no_miss.missing_bin().is_none());

        let verify_parity = |mapper: &BinMapper, left_bins: &[u16], default_left: bool| {
            let BinMapperKind::Categorical(cat_mapper) = mapper.kind() else {
                panic!("expected categorical mapper");
            };
            let bin_to_cat = cat_mapper.bin_to_category();
            let k_non_missing = mapper.num_non_missing_bins();

            let mut quant_words = Vec::new();
            fill_quantized_categorical_bitset(left_bins, k_non_missing, &mut quant_words);
            let decision = SplitDecision {
                kind: SplitKind::CategoricalBitset {
                    left_bitset: &quant_words,
                },
                missing_bin: mapper.missing_bin(),
                default_left,
            };

            let mut quant_with_miss = Vec::new();
            fill_quantized_categorical_bitset_with_missing(
                left_bins,
                mapper.missing_bin(),
                default_left,
                mapper.num_bins(),
                &mut quant_with_miss,
            );

            let mut raw_cat_bitsets = Vec::new();
            let (offset, num_words) = encode_raw_categorical_bitset(
                bin_to_cat,
                &quant_words,
                default_left,
                &mut raw_cat_bitsets,
            )
            .unwrap();
            assert_eq!(offset, 0);
            assert!(num_words >= 1);

            let nodes = [
                TreeNode::categorical_split(0, offset, num_words, 1, 2, default_left, 0),
                TreeNode::leaf(1.0, 0, 1),
                TreeNode::leaf(-1.0, 1, 1),
            ];
            let tree = FlatTree::try_new(1, &nodes, None, raw_cat_bitsets).unwrap();

            // Build exhaustive probe list: all 0..250 integers, -0.0, huge unseen, negative, NaN.
            let mut probes: Vec<f64> = (0..250).map(f64::from).collect();
            probes.extend_from_slice(&[
                -0.0,
                10_000.0,
                1_000_000.0,
                f64::from(u32::MAX) + 5.0,
                -1.0,
                -42.0,
                f64::NAN,
            ]);

            for &val in &probes {
                let quant_go_left = match mapper.lookup(val).unwrap() {
                    BinLookup::Bin(b) => {
                        let d_res = decision.eval_bin(b);
                        let qwm_res = bitset_contains(&quant_with_miss, usize::from(b));
                        assert_eq!(
                            d_res, qwm_res,
                            "quant_with_miss mismatch at val={val}, bin={b}"
                        );
                        d_res
                    }
                    BinLookup::UnseenMissing => default_left,
                };
                let raw_pred_f64 = tree.predict_row_f64(&[val]).unwrap();
                let raw_go_left = raw_pred_f64 > 0.0;
                assert_eq!(
                    quant_go_left,
                    raw_go_left,
                    "PARITY FAILURE for val={val:?}, default_left={default_left}, has_missing={}: quant={quant_go_left}, raw={raw_go_left}",
                    mapper.has_missing()
                );

                // Also verify f32 inference path for values representable in f32 without precision loss.
                if val.is_nan() || val.abs() <= 1_000_000.0 {
                    let raw_pred_f32 = tree.predict_row_f32(&[val as f32]).unwrap();
                    assert_eq!(raw_pred_f32, raw_pred_f64);
                }
            }

            // Fractional floats MUST fail with InvalidData on both quantized and raw paths.
            assert!(matches!(
                mapper.lookup(2.5),
                Err(ArborError::InvalidData { .. })
            ));
            assert!(matches!(
                tree.predict_row_f64(&[2.5]),
                Err(ArborError::InvalidData { .. })
            ));

            // ±inf MUST fail with InvalidFloat on both quantized and raw paths.
            for inf in [f64::INFINITY, f64::NEG_INFINITY] {
                assert!(matches!(
                    mapper.lookup(inf),
                    Err(ArborError::InvalidFloat { .. })
                ));
                assert!(matches!(
                    tree.predict_row_f64(&[inf]),
                    Err(ArborError::InvalidFloat { .. })
                ));
            }
        };

        // Pick a subset leaving some mapped bins inactive/right across multiple u64 words.
        verify_parity(&mapper_with_miss, &[0, 3, 5, 8], false);
        verify_parity(&mapper_with_miss, &[0, 3, 5, 8], true);
        // Pure missingness split (`left_bins = []`, `default_left = true`).
        verify_parity(&mapper_with_miss, &[], true);
        // Single-bin left split & all-non-missing left split.
        verify_parity(&mapper_with_miss, &[1], false);
        verify_parity(&mapper_with_miss, &[1], true);
        // Mapper without missing_bin (`has_missing = false`).
        verify_parity(&mapper_no_miss, &[0, 2], false);
        verify_parity(&mapper_no_miss, &[0, 2], true);

        // End-to-end chain: `evaluate_categorical_feature_split` with inactive (count=0) mapped
        // bins -> `ws.quant_left_bitset()` -> `encode_raw_categorical_bitset` -> `FlatTree` parity!
        let meta_chain = FeatureColumnMeta {
            kind: mapper_with_miss.feature_kind(),
            num_bins: mapper_with_miss.num_bins(),
            default_bin: mapper_with_miss.default_bin(),
            most_freq_bin: mapper_with_miss.most_freq_bin(),
            missing_bin: mapper_with_miss.missing_bin(),
            has_missing: mapper_with_miss.has_missing(),
            is_trivial: mapper_with_miss.is_trivial(),
            sparse_rate: mapper_with_miss.sparse_rate(),
        };
        let nb_c = usize::from(meta_chain.num_bins);
        let k_nm_c = usize::from(meta_chain.num_non_missing_bins());
        let mut ws_c = SplitWorkspace::with_max_bins(nb_c);
        let reg_c = RegularizationConfig {
            cat_l2: 0.0,
            cat_smooth: 0.0,
            max_cat_to_onehot: 1,
            ..RegularizationConfig::default()
        };
        let growth_c = permissive_growth(1, 0.0);
        for &miss_sign in &[-1.0_f64, 1.0_f64] {
            let mut hist_c = vec![HistBin::zero(); nb_c];
            let mut cnt_c = vec![0u32; nb_c];
            let mut p_c = HistBin::zero();
            let mut pc_c = 0u32;
            for b in 0..k_nm_c {
                // Leave bins 1 and 4 completely inactive (`counts == 0`) in this node!
                if b == 1 || b == 4 {
                    continue;
                }
                let g = if b % 2 == 0 { -25.0 } else { 25.0 };
                hist_c[b] = HistBin {
                    sum_grad: g,
                    sum_hess: 10.0,
                };
                cnt_c[b] = 10;
                p_c.add_assign(hist_c[b]);
                pc_c += 10;
            }
            // Missing bin matches either negative-grad (Left) or positive-grad (Right) group.
            hist_c[nb_c - 1] = HistBin {
                sum_grad: 25.0 * miss_sign,
                sum_hess: 10.0,
            };
            cnt_c[nb_c - 1] = 10;
            p_c.add_assign(hist_c[nb_c - 1]);
            pc_c += 10;

            let pw_c = compute_leaf_weight(p_c, pc_c, &reg_c, None);
            let split_c = evaluate_categorical_feature_split(
                0,
                &meta_chain,
                &hist_c,
                &cnt_c,
                p_c,
                pc_c,
                pw_c,
                &growth_c,
                &reg_c,
                CategoricalSplitParams::default(),
                0,
                MonotoneBounds::UNCONSTRAINED,
                &mut ws_c,
            )
            .unwrap()
            .unwrap();
            assert_eq!(split_c.default_left, miss_sign < 0.0);
            verify_parity(
                &mapper_with_miss,
                ws_c.cat_left_bins(),
                split_c.default_left,
            );
        }

        // Overflow rejection: raw category ID exceeding MAX_RAW_CAT_BITSET_ID must return InvalidData.
        let mut out = Vec::new();
        assert!(matches!(
            encode_raw_categorical_bitset(&[MAX_RAW_CAT_BITSET_ID + 1], &[1u64], false, &mut out),
            Err(ArborError::InvalidData { .. })
        ));
    }

    // M5-T11: Monotone split enforcement (`{-1, 0, +1}`), midpoint child bound propagation,
    // compatibility with `reg_alpha`/`reg_lambda`/`max_delta_step`/`path_smooth`, ancestor bound
    // clamping on numerical + categorical splits, and deep tree induction proof.
    #[test]
    fn m5_t11_monotone_bounds_enforcement_midpoint_propagation_and_regularization() {
        let meta = numerical_meta(4, false);
        let growth = permissive_growth(5, 0.0);
        let reg0 = RegularizationConfig::default();

        // Decreasing target across bins: w_L > w_R (bin 0..1: y = +4 -> g = -40; bin 2..3: y = -4 -> g = +40).
        let hist_dec = [
            HistBin {
                sum_grad: -20.0,
                sum_hess: 5.0,
            },
            HistBin {
                sum_grad: -20.0,
                sum_hess: 5.0,
            },
            HistBin {
                sum_grad: 20.0,
                sum_hess: 5.0,
            },
            HistBin {
                sum_grad: 20.0,
                sum_hess: 5.0,
            },
        ];
        let cnt4 = [5u32; 4];
        let p4 = HistBin {
            sum_grad: 0.0,
            sum_hess: 20.0,
        };

        // Positive monotone (+1) MUST reject every split of a decreasing signal.
        assert!(
            evaluate_numerical_feature_split_with_bounds(
                0,
                &meta,
                &hist_dec,
                &cnt4,
                p4,
                20,
                0.0,
                &growth,
                &reg0,
                1,
                MonotoneBounds::UNCONSTRAINED,
            )
            .is_none()
        );
        // Negative monotone (-1) MUST accept the optimal cut t=1 with w_L = +4.0 >= w_R = -4.0.
        let s_dec = evaluate_numerical_feature_split_with_bounds(
            0,
            &meta,
            &hist_dec,
            &cnt4,
            p4,
            20,
            0.0,
            &growth,
            &reg0,
            -1,
            MonotoneBounds::UNCONSTRAINED,
        )
        .unwrap();
        assert_eq!(s_dec.threshold_bin, 1);
        assert!((s_dec.left_weight - 4.0).abs() < 1e-14);
        assert!((s_dec.right_weight - (-4.0)).abs() < 1e-14);

        let (lb_neg, rb_neg) = propagate_monotone_bounds(
            MonotoneBounds::UNCONSTRAINED,
            -1,
            s_dec.left_weight,
            s_dec.right_weight,
        )
        .unwrap();
        assert_eq!(
            lb_neg,
            MonotoneBounds {
                min: 0.0,
                max: f64::INFINITY
            }
        );
        assert_eq!(
            rb_neg,
            MonotoneBounds {
                min: f64::NEG_INFINITY,
                max: 0.0
            }
        );
        assert!(lb_neg.min >= rb_neg.max);

        // Increasing target across bins: w_L < w_R.
        let hist_inc = [
            HistBin {
                sum_grad: 20.0,
                sum_hess: 5.0,
            },
            HistBin {
                sum_grad: 20.0,
                sum_hess: 5.0,
            },
            HistBin {
                sum_grad: -20.0,
                sum_hess: 5.0,
            },
            HistBin {
                sum_grad: -20.0,
                sum_hess: 5.0,
            },
        ];
        assert!(
            evaluate_numerical_feature_split_with_bounds(
                0,
                &meta,
                &hist_inc,
                &cnt4,
                p4,
                20,
                0.0,
                &growth,
                &reg0,
                -1,
                MonotoneBounds::UNCONSTRAINED,
            )
            .is_none()
        );
        let s_inc = evaluate_numerical_feature_split_with_bounds(
            0,
            &meta,
            &hist_inc,
            &cnt4,
            p4,
            20,
            0.0,
            &growth,
            &reg0,
            1,
            MonotoneBounds::UNCONSTRAINED,
        )
        .unwrap();
        assert!((s_inc.left_weight - (-4.0)).abs() < 1e-14);
        assert!((s_inc.right_weight - 4.0).abs() < 1e-14);
        let (lb_pos, rb_pos) = propagate_monotone_bounds(
            MonotoneBounds::UNCONSTRAINED,
            1,
            s_inc.left_weight,
            s_inc.right_weight,
        )
        .unwrap();
        assert_eq!(
            lb_pos,
            MonotoneBounds {
                min: f64::NEG_INFINITY,
                max: 0.0
            }
        );
        assert_eq!(
            rb_pos,
            MonotoneBounds {
                min: 0.0,
                max: f64::INFINITY
            }
        );
        assert!(lb_pos.max <= rb_pos.min);

        // Clamped gain exactness with reg_alpha + reg_lambda + max_delta_step + path_smooth + bounds.
        let reg_combo = RegularizationConfig {
            reg_alpha: 2.0,
            reg_lambda: 1.5,
            max_delta_step: Some(3.0),
            path_smooth: 4.0,
            ..RegularizationConfig::default()
        };
        let bounds_box = MonotoneBounds::try_new(-1.0, 2.0).unwrap();
        let pw_box = compute_leaf_weight_with_bounds(p4, 20, &reg_combo, None, bounds_box);
        assert_eq!(pw_box, 0.0);
        let s_box = evaluate_numerical_feature_split_with_bounds(
            0, &meta, &hist_inc, &cnt4, p4, 20, pw_box, &growth, &reg_combo, 1, bounds_box,
        )
        .unwrap();
        assert!(s_box.left_weight >= bounds_box.min && s_box.left_weight <= bounds_box.max);
        assert!(s_box.right_weight >= bounds_box.min && s_box.right_weight <= bounds_box.max);
        assert!(s_box.left_weight <= s_box.right_weight);
        let expected_gain = compute_node_score_at_weight(
            s_box.left_sum.sum_grad,
            s_box.left_sum.sum_hess,
            s_box.left_weight,
            reg_combo.reg_alpha,
            reg_combo.reg_lambda,
        ) + compute_node_score_at_weight(
            s_box.right_sum.sum_grad,
            s_box.right_sum.sum_hess,
            s_box.right_weight,
            reg_combo.reg_alpha,
            reg_combo.reg_lambda,
        ) - compute_node_score_at_weight(
            p4.sum_grad,
            p4.sum_hess,
            pw_box,
            reg_combo.reg_alpha,
            reg_combo.reg_lambda,
        );
        assert!((s_box.gain - expected_gain).abs() < 1e-13);

        // Regression test: when `bounds` clamps BOTH children to the exact same boundary value
        // (e.g. both unconstrained weights > 2.0, bounds = [-1.0, 0.5]), clamped gain MUST be <= 0 -> None!
        let meta2 = numerical_meta(2, false);
        let hist_all_pos = [
            HistBin {
                sum_grad: -20.0,
                sum_hess: 10.0,
            }, // w_unconstrained = 2.0
            HistBin {
                sum_grad: -40.0,
                sum_hess: 10.0,
            }, // w_unconstrained = 4.0
        ];
        let p_all_pos = HistBin {
            sum_grad: -60.0,
            sum_hess: 20.0,
        };
        let cap_bounds = MonotoneBounds::try_new(-1.0, 0.5).unwrap();
        let pw_cap = compute_leaf_weight_with_bounds(p_all_pos, 20, &reg0, None, cap_bounds);
        assert_eq!(pw_cap, 0.5);
        assert!(
            evaluate_numerical_feature_split_with_bounds(
                0,
                &meta2,
                &hist_all_pos,
                &[10, 10],
                p_all_pos,
                20,
                pw_cap,
                &growth,
                &reg0,
                1,
                cap_bounds,
            )
            .is_none(),
            "clamping both children to same bound must give zero gain, not leak unconstrained gain"
        );

        // Zero-width bounds [c, c] must return None.
        let deg_bounds = MonotoneBounds::try_new(1.5, 1.5).unwrap();
        assert!(
            evaluate_numerical_feature_split_with_bounds(
                0, &meta, &hist_inc, &cnt4, p4, 20, 1.5, &growth, &reg0, 0, deg_bounds,
            )
            .is_none()
        );

        // Categorical split respects ancestor bounds `[L, U]` and propagates `[L, U]` unchanged to both children.
        let cat_meta = categorical_meta(3, 3, false);
        let cat_hist = [
            HistBin {
                sum_grad: -50.0,
                sum_hess: 10.0,
            },
            HistBin {
                sum_grad: 50.0,
                sum_hess: 10.0,
            },
            HistBin {
                sum_grad: 0.0,
                sum_hess: 10.0,
            },
        ];
        let cat_p = HistBin {
            sum_grad: 0.0,
            sum_hess: 30.0,
        };
        let mut ws = SplitWorkspace::with_max_bins(8);
        let reg_cat = RegularizationConfig {
            cat_l2: 0.0,
            cat_smooth: 0.0,
            ..reg0
        };
        let cat_s = evaluate_categorical_feature_split(
            2,
            &cat_meta,
            &cat_hist,
            &[10, 10, 10],
            cat_p,
            30,
            0.0,
            &growth,
            &reg_cat,
            CategoricalSplitParams::default(),
            0,
            bounds_box,
            &mut ws,
        )
        .unwrap()
        .unwrap();
        assert!(cat_s.left_weight >= bounds_box.min && cat_s.left_weight <= bounds_box.max);
        assert!(cat_s.right_weight >= bounds_box.min && cat_s.right_weight <= bounds_box.max);
        let (clb, crb) =
            propagate_monotone_bounds(bounds_box, 0, cat_s.left_weight, cat_s.right_weight)
                .unwrap();
        assert_eq!(clb, bounds_box);
        assert_eq!(crb, bounds_box);

        // Deep multi-level simulated split tree induction test:
        // Root splits on +1 -> children split on -1 and categorical(0) -> grandchildren split on +1.
        // Verify every descendant leaf satisfies every ancestor's midpoint inequality.
        let root_b = MonotoneBounds::UNCONSTRAINED;
        let (n1_b, n2_b) = propagate_monotone_bounds(root_b, 1, -2.0, 6.0).unwrap(); // mid = 2.0
        assert_eq!(n1_b.max, 2.0);
        assert_eq!(n2_b.min, 2.0);
        let (n3_b, n4_b) = propagate_monotone_bounds(n1_b, -1, 1.0, -3.0).unwrap(); // mid = -1.0, n3=[-1, 2], n4=[-inf, -1]
        let (n5_b, n6_b) = propagate_monotone_bounds(n2_b, 0, 5.0, 3.0).unwrap(); // categorical preserves [2, +inf]
        let (n7_b, n8_b) = propagate_monotone_bounds(n5_b, 1, 2.5, 5.5).unwrap(); // mid = 4.0
        let left_descendants = [n3_b, n4_b];
        let right_descendants = [n6_b, n7_b, n8_b];
        for lb in left_descendants {
            for rb in right_descendants {
                assert!(
                    lb.max <= rb.min,
                    "all left descendants ({lb:?}) must stay <= all right descendants ({rb:?})"
                );
            }
        }
        assert!(n3_b.min >= n4_b.max);
        assert!(n7_b.max <= n8_b.min);

        // Near-f64::MAX midpoint must not overflow.
        let huge = f64::MAX * 0.75;
        let (hb_l, hb_r) =
            propagate_monotone_bounds(MonotoneBounds::UNCONSTRAINED, 1, huge * 0.8, huge).unwrap();
        assert!(hb_l.max.is_finite() && hb_r.min.is_finite() && hb_l.max == hb_r.min);

        // Numerical split with missing_bin + monotone_sign = +1:
        // Bin 0: w = -1 (g=+10, h=10), Bin 1: w = +1 (g=-10, h=10), Missing: w = +5 (g=-50, h=10).
        // Routing missing LEFT yields w_L = (-10+50)/20 = +2.0 > w_R = +1.0 (VIOLATES +1 -> rejected!).
        // Routing missing RIGHT yields w_L = -1.0 <= w_R = +3.0 (VALID -> accepted with default_left=false!).
        let meta_3m = numerical_meta(3, true);
        let hist_3m = [
            HistBin {
                sum_grad: 10.0,
                sum_hess: 10.0,
            },
            HistBin {
                sum_grad: -10.0,
                sum_hess: 10.0,
            },
            HistBin {
                sum_grad: -50.0,
                sum_hess: 10.0,
            },
        ];
        let cnt_3m = [10u32, 10, 10];
        let p_3m = HistBin {
            sum_grad: -50.0,
            sum_hess: 30.0,
        };
        let pw_3m = compute_leaf_weight(p_3m, 30, &reg0, None);
        let s_3m = evaluate_numerical_feature_split_with_bounds(
            0,
            &meta_3m,
            &hist_3m,
            &cnt_3m,
            p_3m,
            30,
            pw_3m,
            &growth,
            &reg0,
            1,
            MonotoneBounds::UNCONSTRAINED,
        )
        .unwrap();
        assert!(!s_3m.default_left);
        assert!(s_3m.left_weight <= s_3m.right_weight);

        // Bit-for-bit delegation equivalence between M3 `evaluate_numerical_feature_split` and
        // `evaluate_numerical_feature_split_with_bounds(..., 0, MonotoneBounds::UNCONSTRAINED)`.
        let legacy = evaluate_numerical_feature_split(
            0, &meta_3m, &hist_3m, &cnt_3m, p_3m, 30, pw_3m, &growth, &reg0,
        );
        let bounded0 = evaluate_numerical_feature_split_with_bounds(
            0,
            &meta_3m,
            &hist_3m,
            &cnt_3m,
            p_3m,
            30,
            pw_3m,
            &growth,
            &reg0,
            0,
            MonotoneBounds::UNCONSTRAINED,
        );
        assert_eq!(legacy, bounded0);

        // Validation error checks.
        assert!(matches!(
            MonotoneBounds::try_new(2.0, 1.0),
            Err(ArborError::InvalidConfig {
                field: "monotone_bounds",
                ..
            })
        ));
        assert!(matches!(
            MonotoneBounds::try_new(f64::NAN, 1.0),
            Err(ArborError::InvalidConfig {
                field: "monotone_bounds",
                ..
            })
        ));
        assert!(matches!(
            propagate_monotone_bounds(MonotoneBounds::UNCONSTRAINED, 1, 2.0, 1.0),
            Err(ArborError::InvalidData { .. })
        ));
        assert!(matches!(
            propagate_monotone_bounds(MonotoneBounds::UNCONSTRAINED, 2, 1.0, 2.0),
            Err(ArborError::InvalidConfig {
                field: "monotone_constraints",
                ..
            })
        ));
        let kinds = [
            FeatureKind::Numerical,
            FeatureKind::Numerical,
            FeatureKind::Categorical { cardinality: 5 },
        ];
        assert!(validate_monotone_constraints(&[1, -1, 0], &kinds).is_ok());
        assert!(matches!(
            validate_monotone_constraints(&[1, -1], &kinds),
            Err(ArborError::ShapeMismatch { .. })
        ));
        assert!(matches!(
            validate_monotone_constraints(&[1, 2, 0], &kinds),
            Err(ArborError::InvalidConfig {
                field: "monotone_constraints",
                ..
            })
        ));
        assert!(matches!(
            validate_monotone_constraints(&[0, 0, 1], &kinds),
            Err(ArborError::InvalidConfig {
                field: "monotone_constraints",
                ..
            })
        ));
    }

    // M5-T12: Packed-u64 `InteractionTracker` overlapping groups, unmentioned singletons,
    // multi-word bit boundaries (200 features), exhaustive path legality proof, zero loop
    // reallocations, and explicit validation rejections.
    #[test]
    fn m5_t12_interaction_tracker_packed_u64_zero_alloc_and_validation() {
        // (a) Overlapping groups [[0, 1], [1, 2]], unmentioned singleton 3, disjoint [4, 5].
        let groups = vec![vec![0, 1], vec![1, 2], vec![4, 5]];
        let mut tracker = InteractionTracker::try_new(6, 32, &groups).unwrap();
        assert!(tracker.is_active());
        assert_eq!(tracker.words_per_mask(), 1);
        assert_eq!(tracker.n_features(), 6);

        // Root allows all 6 features (and rejects OOB feature 6).
        for f in 0..6 {
            assert!(tracker.is_feature_allowed(0, f));
        }
        assert!(!tracker.is_feature_allowed(0, 6));
        assert_eq!(tracker.node_allowed_mask(0), Some(&[0b0011_1111u64][..]));

        // Root splits on feature 1 -> children 1, 2 allow U(1) = {0, 1, 2}.
        tracker.propagate_split(0, 1, 1, 2).unwrap();
        assert_eq!(tracker.node_allowed_mask(1), Some(&[0b0000_0111u64][..]));
        assert_eq!(tracker.node_allowed_mask(2), Some(&[0b0000_0111u64][..]));

        // Node 1 splits on feature 0 -> children 3, 4 allow {0, 1, 2} & {0, 1} = {0, 1} (2 now forbidden!).
        tracker.propagate_split(1, 0, 3, 4).unwrap();
        assert_eq!(tracker.node_allowed_mask(3), Some(&[0b0000_0011u64][..]));
        assert!(!tracker.is_feature_allowed(3, 2));
        // Attempting to split on forbidden feature 2 at node 3 must return Err(InvalidData).
        assert!(matches!(
            tracker.propagate_split(3, 2, 5, 6),
            Err(ArborError::InvalidData { .. })
        ));

        // Node 2 splits on feature 2 -> children 5, 6 allow {0, 1, 2} & {1, 2} = {1, 2} (0 now forbidden!).
        tracker.propagate_split(2, 2, 5, 6).unwrap();
        assert_eq!(tracker.node_allowed_mask(5), Some(&[0b0000_0110u64][..]));
        assert!(!tracker.is_feature_allowed(5, 0));

        // Reset tree and split root on unmentioned singleton 3 -> child allows ONLY {3}.
        tracker.reset_tree();
        tracker.propagate_split(0, 3, 1, 2).unwrap();
        assert_eq!(tracker.node_allowed_mask(1), Some(&[0b0000_1000u64][..]));

        // Exhaustive path verification up to depth 4: every legal path's distinct feature set MUST
        // have at most one feature or lie entirely inside a single group (whole-path semantics).
        fn check_all_paths(
            tracker: &mut InteractionTracker,
            groups: &[Vec<usize>],
            node_id: usize,
            depth: usize,
            path: &mut Vec<usize>,
        ) {
            assert!(
                path_fits_single_group(path, groups),
                "illegal multi-group interaction on path {path:?}"
            );
            if depth == 0 {
                return;
            }
            let child_l = node_id * 2 + 1;
            let child_r = node_id * 2 + 2;
            for f in 0..tracker.n_features() {
                if tracker.is_feature_allowed(node_id, f) {
                    tracker
                        .propagate_split(node_id, f, child_l, child_r)
                        .unwrap();
                    path.push(f);
                    check_all_paths(tracker, groups, child_l, depth - 1, path);
                    path.pop();
                }
            }
        }
        tracker.reset_tree();
        let mut path = Vec::new();
        check_all_paths(&mut tracker, &groups, 0, 4, &mut path);

        // (b) Multi-word high-dimensional test (n_features = 200 -> words_per_mask = 4),
        // crossing word boundaries 63/64, 127/128, and checking tail bit masking (200..256 == 0).
        let big_groups = vec![vec![0, 63, 64, 199], vec![64, 127, 128]];
        let mut big = InteractionTracker::try_new(200, 16, &big_groups).unwrap();
        assert_eq!(big.words_per_mask(), 4);
        let root_mask = big.node_allowed_mask(0).unwrap();
        assert_eq!(root_mask[0], u64::MAX);
        assert_eq!(root_mask[1], u64::MAX);
        assert_eq!(root_mask[2], u64::MAX);
        // Word 3 covers bits 192..200 (8 bits => 0xFF); bits 200..256 MUST be zero!
        assert_eq!(root_mask[3], 0xFFu64);

        let mask_ptr = big.node_allowed_masks.as_ptr();
        let mask_cap = big.node_allowed_masks.capacity();
        let all_feats: Vec<usize> = (0..200).collect();
        let mut filtered = Vec::with_capacity(200);
        let filt_ptr = filtered.as_ptr();
        let filt_cap = filtered.capacity();

        for _ in 0..50 {
            big.reset_tree();
            big.propagate_split(0, 64, 1, 2).unwrap();
            big.filter_allowed_features(1, &all_feats, &mut filtered);
            assert_eq!(filtered, vec![0, 63, 64, 127, 128, 199]);

            big.propagate_split(1, 199, 3, 4).unwrap();
            big.filter_allowed_features(3, &all_feats, &mut filtered);
            assert_eq!(filtered, vec![0, 63, 64, 199]);
        }
        // Zero reallocation proof on both tracker and filter output buffer.
        assert_eq!(big.node_allowed_masks.as_ptr(), mask_ptr);
        assert_eq!(big.node_allowed_masks.capacity(), mask_cap);
        assert_eq!(filtered.as_ptr(), filt_ptr);
        assert_eq!(filtered.capacity(), filt_cap);

        // (c) Exact word-boundary `n_features = 64` & `n_features = 65`, duplicate entries in a group,
        // and self-overwrite `left_id == parent_id` aliasing safety.
        let mut t64 = InteractionTracker::try_new(64, 4, &[vec![0, 0, 63, 63]]).unwrap();
        assert_eq!(t64.words_per_mask(), 1);
        assert_eq!(t64.node_allowed_mask(0), Some(&[u64::MAX][..]));
        t64.propagate_split(0, 63, 0, 1).unwrap();
        assert_eq!(
            t64.node_allowed_mask(0),
            Some(&[(1u64 << 0) | (1u64 << 63)][..])
        );
        assert_eq!(
            t64.node_allowed_mask(1),
            Some(&[(1u64 << 0) | (1u64 << 63)][..])
        );

        let t65 = InteractionTracker::try_new(65, 4, &[vec![63, 64]]).unwrap();
        assert_eq!(t65.words_per_mask(), 2);
        assert_eq!(t65.node_allowed_mask(0), Some(&[u64::MAX, 1u64][..]));
        assert!(t65.is_feature_allowed(0, 64));
        assert!(!t65.is_feature_allowed(0, 65));

        // (d) Empty groups slice => every feature is an isolated singleton `{f}`.
        let mut all_singletons = InteractionTracker::try_new(4, 8, &[]).unwrap();
        all_singletons.propagate_split(0, 2, 1, 2).unwrap();
        for f in 0..4 {
            assert_eq!(all_singletons.is_feature_allowed(1, f), f == 2);
        }

        // (d) Unconstrained tracker => 0 allocated memory, allows all features in 0..n_features.
        let mut uncon = InteractionTracker::unconstrained(10);
        assert!(!uncon.is_active());
        assert_eq!(uncon.words_per_mask(), 0);
        assert!(uncon.is_feature_allowed(0, 9));
        assert!(!uncon.is_feature_allowed(0, 10));
        uncon.propagate_split(0, 5, 1, 2).unwrap();
        assert!(matches!(
            uncon.propagate_split(0, 10, 1, 2),
            Err(ArborError::InvalidData { .. })
        ));

        // (e) Validation rejections.
        assert!(matches!(
            InteractionTracker::try_new(0, 8, &[]),
            Err(ArborError::InvalidData { .. })
        ));
        assert!(matches!(
            InteractionTracker::try_new(4, 0, &[]),
            Err(ArborError::InvalidData { .. })
        ));
        assert!(matches!(
            InteractionTracker::try_new(4, 8, &[vec![]]),
            Err(ArborError::InvalidConfig {
                field: "interaction_constraints",
                ..
            })
        ));
        assert!(matches!(
            InteractionTracker::try_new(4, 8, &[vec![0, 4]]),
            Err(ArborError::InvalidConfig {
                field: "interaction_constraints",
                ..
            })
        ));
        assert!(matches!(
            tracker.propagate_split(0, 0, 1, 32),
            Err(ArborError::InvalidData { .. })
        ));
        assert!(matches!(
            tracker.propagate_split(0, 0, 1, 1),
            Err(ArborError::InvalidData { .. })
        ));
    }

    /// Brute-force oracle: `true` iff the distinct features of `path` number at most one or all
    /// lie inside a single constraint group.
    fn path_fits_single_group(path: &[usize], groups: &[Vec<usize>]) -> bool {
        let mut distinct: Vec<usize> = path.to_vec();
        distinct.sort_unstable();
        distinct.dedup();
        distinct.len() <= 1
            || groups
                .iter()
                .any(|g| distinct.iter().all(|f| g.contains(f)))
    }

    // F1-1B regression: whole-path single-group interaction semantics (XGBoost `constraints.cc`,
    // LightGBM `col_sampler.hpp`). Triangle counter-example plus randomized brute-force
    // allowed-set equivalence across multi-word features (> 64) and multi-word groups (> 64).
    #[test]
    fn f1_1b_interaction_tracker_whole_path_single_group_semantics() {
        use arborsum_core::rng::SplitMix64;

        // (a) Triangle counter-example: pairwise semantics would allow {0, 1, 2}; whole-path forbids it.
        let tri = vec![vec![0, 1], vec![1, 2], vec![0, 2]];
        let mut t = InteractionTracker::try_new(3, 8, &tri).unwrap();
        t.propagate_split(0, 0, 1, 2).unwrap();
        assert!(t.is_feature_allowed(1, 0));
        assert!(t.is_feature_allowed(1, 1));
        assert!(t.is_feature_allowed(1, 2));
        t.propagate_split(1, 1, 3, 4).unwrap();
        assert!(t.is_feature_allowed(3, 0));
        assert!(t.is_feature_allowed(3, 1));
        assert!(
            !t.is_feature_allowed(3, 2),
            "path {{0, 1}} must forbid feature 2 (no single group contains {{0, 1, 2}})"
        );
        assert_eq!(t.node_path_mask(3), Some(&[0b011u64][..]));
        assert!(matches!(
            t.propagate_split(3, 2, 5, 6),
            Err(ArborError::InvalidData { .. })
        ));
        // Re-splitting on a path feature keeps the allowed set unchanged.
        t.propagate_split(3, 0, 5, 6).unwrap();
        assert_eq!(t.node_allowed_mask(5), Some(&[0b011u64][..]));

        // (b) Unlisted feature split at a non-root node collapses to the path itself.
        let mut u = InteractionTracker::try_new(4, 8, &[vec![0, 1, 2]]).unwrap();
        u.propagate_split(0, 3, 1, 2).unwrap();
        assert_eq!(u.node_allowed_mask(1), Some(&[0b1000u64][..]));
        u.propagate_split(1, 3, 3, 4).unwrap();
        assert_eq!(u.node_allowed_mask(3), Some(&[0b1000u64][..]));

        // (c) Randomized brute-force equivalence: allowed(node, g) <=> P ∪ {g} fits a single group,
        // over 130 features (3 words) and 70 groups (2 group words), with aliasing children.
        let mut rng = SplitMix64::new(0xF11B_0000_0000_0001);
        let n_features = 130usize;
        let depth = 8usize;
        let mut random_groups: Vec<Vec<usize>> = Vec::with_capacity(70);
        for m in 0..70usize {
            let size = 1 + (rng.next_u64() % 6) as usize;
            let mut g: Vec<usize> = (0..size)
                .map(|_| (rng.next_u64() % (n_features as u64 - 10)) as usize)
                .collect();
            // Cluster a few groups across word boundaries 63/64 and 127/128.
            if m % 7 == 0 {
                g.extend_from_slice(&[63, 64, 127, 128]);
            }
            random_groups.push(g);
        }
        // Features 120..130 are never listed in any group (singletons), except via the boundary cluster.
        let max_nodes = depth + 2;
        let mut rt = InteractionTracker::try_new(n_features, max_nodes, &random_groups).unwrap();
        assert_eq!(rt.n_groups(), 70);
        let mut path: Vec<usize> = Vec::with_capacity(depth);
        let mut allowed_buf: Vec<usize> = Vec::with_capacity(n_features);
        let all_feats: Vec<usize> = (0..n_features).collect();

        for walk in 0..400usize {
            rt.reset_tree();
            path.clear();
            let mut node = 0usize;
            for step in 0..depth {
                // Brute-force allowed-set equivalence at the current node.
                for g in 0..n_features {
                    path.push(g);
                    let expected = path_fits_single_group(&path, &random_groups);
                    path.pop();
                    assert_eq!(
                        rt.is_feature_allowed(node, g),
                        expected,
                        "walk {walk}, step {step}: allowed({g}) mismatch on path {path:?}"
                    );
                }
                rt.filter_allowed_features(node, &all_feats, &mut allowed_buf);
                assert!(!allowed_buf.is_empty());
                let f = allowed_buf[(rng.next_u64() % allowed_buf.len() as u64) as usize];
                // Alternate child-aliasing patterns: (node+1, scratch) and (node, scratch) in-place.
                let scratch = max_nodes - 1;
                if walk % 2 == 0 {
                    rt.propagate_split(node, f, node + 1, scratch).unwrap();
                    node += 1;
                } else {
                    rt.propagate_split(node, f, node, scratch).unwrap();
                    assert_eq!(rt.node_allowed_mask(node), rt.node_allowed_mask(scratch));
                    assert_eq!(rt.node_path_mask(node), rt.node_path_mask(scratch));
                }
                path.push(f);
                assert!(path_fits_single_group(&path, &random_groups));
            }
        }
    }

    fn assert_candidate_split_bits_eq(
        fast: Option<CandidateSplit>,
        general: Option<CandidateSplit>,
        ctx: &str,
    ) {
        match (fast, general) {
            (None, None) => {}
            (Some(a), Some(b)) => {
                assert_eq!(a.feature, b.feature, "{ctx}: feature mismatch");
                assert_eq!(
                    a.threshold_bin, b.threshold_bin,
                    "{ctx}: threshold_bin mismatch"
                );
                assert_eq!(
                    a.default_left, b.default_left,
                    "{ctx}: default_left mismatch"
                );
                assert_eq!(a.left_count, b.left_count, "{ctx}: left_count mismatch");
                assert_eq!(a.right_count, b.right_count, "{ctx}: right_count mismatch");
                assert_eq!(
                    a.gain.to_bits(),
                    b.gain.to_bits(),
                    "{ctx}: gain 0-ULP mismatch ({} vs {})",
                    a.gain,
                    b.gain
                );
                assert_eq!(
                    a.left_weight.to_bits(),
                    b.left_weight.to_bits(),
                    "{ctx}: left_weight 0-ULP mismatch ({} vs {})",
                    a.left_weight,
                    b.left_weight
                );
                assert_eq!(
                    a.right_weight.to_bits(),
                    b.right_weight.to_bits(),
                    "{ctx}: right_weight 0-ULP mismatch ({} vs {})",
                    a.right_weight,
                    b.right_weight
                );
                assert_eq!(
                    a.left_sum.sum_grad.to_bits(),
                    b.left_sum.sum_grad.to_bits(),
                    "{ctx}: left_sum.sum_grad mismatch"
                );
                assert_eq!(
                    a.left_sum.sum_hess.to_bits(),
                    b.left_sum.sum_hess.to_bits(),
                    "{ctx}: left_sum.sum_hess mismatch"
                );
                assert_eq!(
                    a.right_sum.sum_grad.to_bits(),
                    b.right_sum.sum_grad.to_bits(),
                    "{ctx}: right_sum.sum_grad mismatch"
                );
                assert_eq!(
                    a.right_sum.sum_hess.to_bits(),
                    b.right_sum.sum_hess.to_bits(),
                    "{ctx}: right_sum.sum_hess mismatch"
                );
            }
            (a, b) => panic!("{ctx}: fast={a:?} != general={b:?}"),
        }
    }

    #[test]
    fn scalar_diff_cancelled_matches_exact_oracle_across_boundaries_and_extremes() {
        use arborsum_core::rng::Xoshiro256PlusPlus;
        let mut rng = Xoshiro256PlusPlus::from_seed(0xC41C_5EED_0001);
        let scales = [
            0.0,
            -0.0,
            f64::from_bits(1),
            f64::MIN_POSITIVE,
            1e-300,
            1e-50,
            1e-12,
            1.0,
            1e6,
            1e12,
            1e13,
            1e149,
            1e150,
            1e151,
            1e200,
            1e300,
            f64::MAX,
            f64::INFINITY,
            f64::NEG_INFINITY,
            f64::NAN,
        ];

        // Adversarial scale matrix + exact boundary probes around R * sqrt(dh).
        for &dh in &scales {
            let boundary_mg = if dh.is_finite() && dh > 0.0 {
                SCALAR_CANCELLATION_RATIO * dh.sqrt()
            } else {
                1.0
            };
            let mg_probes = [
                0.0,
                boundary_mg * (1.0 - 1e-6),
                boundary_mg * (1.0 - 1e-9),
                boundary_mg * (1.0 - 1e-12),
                boundary_mg,
                boundary_mg * (1.0 + 1e-12),
                boundary_mg * (1.0 + 1e-6),
                1e150,
                1e200,
                f64::INFINITY,
                f64::NAN,
            ];
            for &mg in &mg_probes {
                for &dg in &[
                    0.0,
                    1e-12,
                    mg / SCALAR_CANCELLATION_RATIO,
                    mg,
                    -mg,
                    f64::NAN,
                ] {
                    let parent = HistBin {
                        sum_grad: mg,
                        sum_hess: if dh.is_finite() { dh.abs() + 1.0 } else { dh },
                    };
                    let left = HistBin {
                        sum_grad: -mg * 0.5,
                        sum_hess: 1.0,
                    };
                    let diff = HistBin {
                        sum_grad: dg,
                        sum_hess: dh,
                    };
                    assert_eq!(
                        scalar_diff_cancelled(parent, left, diff),
                        scalar_diff_cancelled_exact(parent, left, diff),
                        "mismatch for parent={parent:?}, left={left:?}, diff={diff:?}"
                    );
                }
            }
        }

        // Randomized stress sweep.
        for _ in 0..10_000 {
            let pg = (rng.next_f64() - 0.5) * 10f64.powi((rng.next_u64() % 40) as i32 - 20);
            let lg = (rng.next_f64() - 0.5) * 10f64.powi((rng.next_u64() % 40) as i32 - 20);
            let ph = rng.next_f64() * 10f64.powi((rng.next_u64() % 40) as i32 - 20);
            let lh = rng.next_f64() * ph;
            let parent = HistBin {
                sum_grad: pg,
                sum_hess: ph,
            };
            let left = HistBin {
                sum_grad: lg,
                sum_hess: lh,
            };
            let diff = HistBin::subtract(parent, left);
            assert_eq!(
                scalar_diff_cancelled(parent, left, diff),
                scalar_diff_cancelled_exact(parent, left, diff),
                "random mismatch for parent={parent:?}, left={left:?}, diff={diff:?}"
            );
        }
    }

    #[test]
    fn fast_unconstrained_split_matches_general_oracle_zero_ulp_random_and_adversarial() {
        use arborsum_core::rng::Xoshiro256PlusPlus;
        let mut rng = Xoshiro256PlusPlus::from_seed(0xFA57_5B17_2026);
        let run_compare = |hist: &[HistBin],
                           counts: &[u32],
                           parent_sum: HistBin,
                           parent_count: u32,
                           growth: &TreeGrowthConfig,
                           reg: &RegularizationConfig,
                           ctx: &str| {
            let k_fin = hist.len();
            let parent_weight = compute_leaf_weight_with_bounds(
                parent_sum,
                parent_count,
                reg,
                None,
                MonotoneBounds::UNCONSTRAINED,
            );
            let parent_gain = leaf_gain_with_bounds(
                parent_sum,
                reg,
                parent_weight,
                MonotoneBounds::UNCONSTRAINED,
            );
            let gain_threshold = growth
                .min_split_gain
                .max(64.0 * f64::EPSILON * parent_gain.abs());
            let fast = evaluate_numerical_feature_split_fast_unconstrained(
                7,
                hist,
                counts,
                k_fin,
                parent_sum,
                parent_count,
                parent_weight,
                parent_gain,
                gain_threshold,
                growth,
                reg,
                KernelBackend::Auto,
            );
            let general = evaluate_numerical_feature_split_general(
                7,
                hist,
                counts,
                k_fin,
                HistBin::zero(),
                0,
                parent_count,
                parent_sum,
                parent_count,
                parent_weight,
                parent_gain,
                gain_threshold,
                growth,
                reg,
                0,
                MonotoneBounds::UNCONSTRAINED,
            );
            assert_candidate_split_bits_eq(fast, general, ctx);
        };

        // 1. Random histograms across batch boundary lengths (2..=300, incl. 63, 64, 65, 128, 255).
        let lengths = [
            2usize, 3, 4, 7, 16, 63, 64, 65, 66, 127, 128, 129, 255, 256, 300,
        ];
        let lambdas = [0.0, 1e-8, 1.0, 25.0];
        for &nb in &lengths {
            for &lambda in &lambdas {
                let mut hist = vec![HistBin::zero(); nb];
                let mut counts = vec![0u32; nb];
                let mut psum = HistBin::zero();
                let mut pcnt = 0u32;
                for b in 0..nb {
                    if rng.next_u64().is_multiple_of(5) {
                        continue;
                    }
                    let c = ((rng.next_u64() % 20) + 1) as u32;
                    let g = (rng.next_f64() - 0.5) * 100.0;
                    let h = rng.next_f64() * 10.0 + 1e-4;
                    hist[b] = HistBin {
                        sum_grad: g,
                        sum_hess: h,
                    };
                    counts[b] = c;
                    psum.add_assign(hist[b]);
                    pcnt += c;
                }
                if pcnt < 4 || psum.sum_hess <= 0.0 {
                    continue;
                }
                let growth = TreeGrowthConfig {
                    min_child_samples: 2,
                    min_child_weight: 1e-3,
                    min_split_gain: if lambda == 25.0 { 0.5 } else { 0.0 },
                    ..TreeGrowthConfig::default()
                };
                let reg = RegularizationConfig {
                    reg_lambda: lambda,
                    reg_alpha: 0.0,
                    max_delta_step: None,
                    path_smooth: 0.0,
                    ..RegularizationConfig::default()
                };
                run_compare(
                    &hist,
                    &counts,
                    psum,
                    pcnt,
                    &growth,
                    &reg,
                    &format!("random nb={nb} lambda={lambda}"),
                );
            }
        }

        // 2. Exact gain ties (symmetric histogram across batch boundaries -> leftmost bin must win).
        {
            let nb = 132usize;
            let mut hist = vec![HistBin::zero(); nb];
            let mut counts = vec![10u32; nb];
            for (b, slot) in hist.iter_mut().enumerate().take(nb) {
                let sign = if b < nb / 2 { -1.0 } else { 1.0 };
                *slot = HistBin {
                    sum_grad: sign * 5.0,
                    sum_hess: 2.0,
                };
            }
            // Make bins 64 and 65 produce identical mirror-symmetric splits.
            hist[64] = HistBin::zero();
            hist[65] = HistBin::zero();
            counts[64] = 0;
            counts[65] = 0;
            let mut psum = HistBin::zero();
            let mut pcnt = 0u32;
            for b in 0..nb {
                psum.add_assign(hist[b]);
                pcnt += counts[b];
            }
            let growth = TreeGrowthConfig {
                min_child_samples: 1,
                min_child_weight: 0.0,
                min_split_gain: 0.0,
                ..TreeGrowthConfig::default()
            };
            let reg = RegularizationConfig {
                reg_lambda: 1.0,
                ..RegularizationConfig::default()
            };
            run_compare(&hist, &counts, psum, pcnt, &growth, &reg, "exact ties");
        }

        // 3. Cancellation triggers (1e13 / 1e12 outlier + 1.0 / 1e-50 scale).
        for &(big, small) in &[(1e12, 1.0), (1e13, 1e-50), (1e12, 1e-8)] {
            let hist = [
                HistBin {
                    sum_grad: big,
                    sum_hess: big,
                },
                HistBin {
                    sum_grad: -big,
                    sum_hess: 1.0,
                },
                HistBin {
                    sum_grad: small,
                    sum_hess: small.max(1e-12),
                },
                HistBin {
                    sum_grad: -2.0 * small,
                    sum_hess: small.max(1e-12),
                },
            ];
            let counts = [5u32, 5, 5, 5];
            let mut psum = HistBin::zero();
            for h in &hist {
                psum.add_assign(*h);
            }
            let growth = TreeGrowthConfig {
                min_child_samples: 1,
                min_child_weight: 0.0,
                min_split_gain: 0.0,
                ..TreeGrowthConfig::default()
            };
            let reg = RegularizationConfig {
                reg_lambda: 0.0,
                ..RegularizationConfig::default()
            };
            run_compare(
                &hist,
                &counts,
                psum,
                20,
                &growth,
                &reg,
                &format!("cancellation big={big} small={small}"),
            );
        }

        // 3b. 2,048-row `2^40` row-order `leaf_total` vs bin-bucketed `hist` rounding drift
        //     counterexample: `parent_sum.sum_hess = 2^40`, `hist = [2^40, 2043 * 2^-15, 2^-15]`,
        //     `min_child_weight = 0.05`, `min_child_samples = 1` -> `fast_unconstrained == general`
        //     at `0` ULP and both MUST accept `t = 0`.
        {
            const H_TOTAL: f64 = (1u64 << 40) as f64;
            const H_SMALL: f64 = 1.0 / (1u32 << 15) as f64;
            let hist_drift = [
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
            let counts_drift = [4u32, 2_043, 1];
            let psum_drift = HistBin {
                sum_grad: 2_044.0,
                sum_hess: H_TOTAL,
            };
            let growth_drift = TreeGrowthConfig {
                min_child_samples: 1,
                min_child_weight: 0.05,
                min_split_gain: 0.0,
                ..TreeGrowthConfig::default()
            };
            let reg_drift = RegularizationConfig {
                reg_lambda: 1.0,
                ..RegularizationConfig::default()
            };
            run_compare(
                &hist_drift,
                &counts_drift,
                psum_drift,
                2_048,
                &growth_drift,
                &reg_drift,
                "2048-row 2^40 row-order drift regression",
            );
            let parent_weight = compute_leaf_weight_with_bounds(
                psum_drift,
                2_048,
                &reg_drift,
                None,
                MonotoneBounds::UNCONSTRAINED,
            );
            let parent_gain = leaf_gain_with_bounds(
                psum_drift,
                &reg_drift,
                parent_weight,
                MonotoneBounds::UNCONSTRAINED,
            );
            let fast_drift = evaluate_numerical_feature_split_fast_unconstrained(
                7,
                &hist_drift,
                &counts_drift,
                3,
                psum_drift,
                2_048,
                parent_weight,
                parent_gain,
                64.0 * f64::EPSILON * parent_gain.abs(),
                &growth_drift,
                &reg_drift,
                KernelBackend::Auto,
            )
            .expect("fast_unconstrained must accept t = 0 on 2048-row 2^40 drift case");
            assert_eq!(fast_drift.threshold_bin, 0);
            assert_eq!(fast_drift.left_count, 4);
            assert_eq!(fast_drift.right_count, 2_044);
            assert_eq!(fast_drift.right_sum.sum_hess, 2_044.0 * H_SMALL);
        }

        // 4. Zero hessians, negative intermediate hessian, NaN bin, subnormal denom weight overflow,
        //    and negative/zero-gain rejection.
        {
            let hist_zero_h = [
                HistBin {
                    sum_grad: 1.0,
                    sum_hess: 0.0,
                },
                HistBin {
                    sum_grad: -1.0,
                    sum_hess: 2.0,
                },
                HistBin {
                    sum_grad: 2.0,
                    sum_hess: 2.0,
                },
            ];
            let counts = [3u32, 3, 3];
            let psum = HistBin {
                sum_grad: 2.0,
                sum_hess: 4.0,
            };
            let growth = TreeGrowthConfig {
                min_child_samples: 1,
                min_child_weight: 0.0,
                min_split_gain: 0.0,
                ..TreeGrowthConfig::default()
            };
            let reg = RegularizationConfig {
                reg_lambda: 0.0,
                ..RegularizationConfig::default()
            };
            run_compare(
                &hist_zero_h,
                &counts,
                psum,
                9,
                &growth,
                &reg,
                "zero hessian",
            );

            // Subnormal denom (`1e-320`) where `left_weight = -g / d` overflows to `-inf`
            // while `(g * g) / d = 1e-15 / 1e-320 = 1e305` stays finite!
            let hist_subnormal = [
                HistBin {
                    sum_grad: 1e-7,
                    sum_hess: 1e-320,
                },
                HistBin {
                    sum_grad: -1.0,
                    sum_hess: 2.0,
                },
                HistBin {
                    sum_grad: 3.0,
                    sum_hess: 2.0,
                },
            ];
            let psum_sub = HistBin {
                sum_grad: 2.0 + 1e-7,
                sum_hess: 4.0,
            };
            run_compare(
                &hist_subnormal,
                &counts,
                psum_sub,
                9,
                &growth,
                &reg,
                "subnormal denom weight overflow",
            );

            // NaN in middle bin must be rejected cleanly without poisoning earlier valid winner.
            let hist_nan = [
                HistBin {
                    sum_grad: -10.0,
                    sum_hess: 2.0,
                },
                HistBin {
                    sum_grad: f64::NAN,
                    sum_hess: 2.0,
                },
                HistBin {
                    sum_grad: 10.0,
                    sum_hess: 2.0,
                },
            ];
            let psum_nan = HistBin {
                sum_grad: 0.0,
                sum_hess: 6.0,
            };
            run_compare(
                &hist_nan,
                &counts,
                psum_nan,
                9,
                &growth,
                &reg,
                "nan bin guard",
            );

            // Negative gain / pure noise rejection (constant ratio g/h across all bins).
            let hist_flat = [
                HistBin {
                    sum_grad: 2.0,
                    sum_hess: 1.0,
                },
                HistBin {
                    sum_grad: 4.0,
                    sum_hess: 2.0,
                },
                HistBin {
                    sum_grad: 6.0,
                    sum_hess: 3.0,
                },
            ];
            let psum_flat = HistBin {
                sum_grad: 12.0,
                sum_hess: 6.0,
            };
            run_compare(
                &hist_flat,
                &counts,
                psum_flat,
                9,
                &growth,
                &reg,
                "zero/negative gain noise floor",
            );
        }
    }

    // ========================================================================
    // Direct Independent Brute-Force Oracles for Vector-Leaf Split Evaluators
    // (P1 Gap #7 — ZERO shared helpers with production split code!)
    // ========================================================================

    /// Pure mathematical L1/L2/max_delta_step/path_smooth/monotone leaf weight (independent oracle).
    #[allow(clippy::too_many_arguments)]
    fn oracle_vec_leaf_weight(
        g: f64,
        h: f64,
        cnt: u32,
        reg_alpha: f64,
        reg_lambda: f64,
        max_delta_step: Option<f64>,
        path_smooth: f64,
        parent_w: Option<f64>,
        bmin: f64,
        bmax: f64,
    ) -> f64 {
        let denom = h + reg_lambda;
        let sg = if g > reg_alpha {
            g - reg_alpha
        } else if g < -reg_alpha {
            g + reg_alpha
        } else {
            0.0
        };
        let w_raw = if denom <= 0.0 { 0.0 } else { -sg / denom };
        let w_c = match max_delta_step {
            Some(s) => w_raw.clamp(-s, s),
            None => w_raw,
        };
        let w_s = match parent_w {
            Some(pw) if path_smooth > 0.0 => {
                let c = f64::from(cnt);
                (c * w_c + path_smooth * pw) / (c + path_smooth)
            }
            _ => w_c,
        };
        let w_b = if bmin == f64::NEG_INFINITY && bmax == f64::INFINITY || !w_s.is_finite() {
            w_s
        } else {
            w_s.clamp(bmin, bmax)
        };
        if w_b == 0.0 { 0.0 } else { w_b }
    }

    /// Pure mathematical `-2 * obj(w)` leaf score (independent oracle).
    fn oracle_vec_leaf_score(
        g: f64,
        h: f64,
        w: f64,
        reg_alpha: f64,
        reg_lambda: f64,
        unconstrained: bool,
    ) -> f64 {
        if unconstrained {
            let denom = h + reg_lambda;
            if denom <= 0.0 {
                return 0.0;
            }
            let sg = if g > reg_alpha {
                g - reg_alpha
            } else if g < -reg_alpha {
                g + reg_alpha
            } else {
                0.0
            };
            (sg * sg) / denom
        } else {
            -(2.0 * g * w + (h + reg_lambda) * w * w + 2.0 * reg_alpha * w.abs())
        }
    }

    /// Completely independent unpruned brute-force oracle for `evaluate_vector_numerical_feature_split`.
    /// Directly sums left and right bins from scratch (never using subtraction or fast-path shortcuts).
    #[allow(clippy::too_many_arguments)]
    fn oracle_bruteforce_vector_numerical(
        feature: usize,
        meta: &FeatureColumnMeta,
        hist: &[HistBin],
        counts: &[u32],
        k_outputs: usize,
        parent_sums: &[HistBin],
        parent_count: u32,
        parent_weights: &[f64],
        growth: &TreeGrowthConfig,
        reg: &RegularizationConfig,
        monotone_sign: i8,
        bounds: &[MonotoneBounds],
    ) -> Option<VectorCandidateSplit> {
        let nb = usize::from(meta.num_bins);
        let k_fin = usize::from(meta.num_non_missing_bins());
        let miss_bin = if meta.has_missing { Some(nb - 1) } else { None };
        let miss_cnt = miss_bin.map_or(0, |mb| counts[mb]);
        let total_fin_cnt = parent_count.saturating_sub(miss_cnt);

        let mut parent_gains = Vec::with_capacity(k_outputs);
        let mut pg_abs = 0.0_f64;
        for k in 0..k_outputs {
            let b = bounds[k];
            let unc = b.min == f64::NEG_INFINITY
                && b.max == f64::INFINITY
                && reg.max_delta_step.is_none()
                && reg.path_smooth == 0.0;
            let pg = oracle_vec_leaf_score(
                parent_sums[k].sum_grad,
                parent_sums[k].sum_hess,
                parent_weights[k],
                reg.reg_alpha,
                reg.reg_lambda,
                unc,
            );
            parent_gains.push(pg);
            pg_abs += pg.abs();
        }
        let gain_thr = growth.min_split_gain.max(64.0 * f64::EPSILON * pg_abs);

        let mut best: Option<VectorCandidateSplit> = None;

        let mut try_split = |tb: u16, dl: bool, left_bins: &[usize], right_bins: &[usize]| {
            let l_cnt: u32 = left_bins.iter().map(|&b| counts[b]).sum();
            let r_cnt: u32 = right_bins.iter().map(|&b| counts[b]).sum();
            if l_cnt < growth.min_child_samples || r_cnt < growth.min_child_samples {
                return;
            }
            let mut total_gain = 0.0_f64;
            let mut any_valid = false;
            for k in 0..k_outputs {
                let mut lg_sum = 0.0_f64;
                let mut lh_sum = 0.0_f64;
                for &b in left_bins {
                    if counts[b] > 0 {
                        lg_sum += hist[b * k_outputs + k].sum_grad;
                        lh_sum += hist[b * k_outputs + k].sum_hess;
                    }
                }
                let mut rg_sum = 0.0_f64;
                let mut rh_sum = 0.0_f64;
                for &b in right_bins {
                    if counts[b] > 0 {
                        rg_sum += hist[b * k_outputs + k].sum_grad;
                        rh_sum += hist[b * k_outputs + k].sum_hess;
                    }
                }
                if !lg_sum.is_finite()
                    || !lh_sum.is_finite()
                    || !rg_sum.is_finite()
                    || !rh_sum.is_finite()
                    || lh_sum <= 0.0
                    || rh_sum <= 0.0
                    || lh_sum < growth.min_child_weight
                    || rh_sum < growth.min_child_weight
                {
                    continue;
                }
                let b = bounds[k];
                let wl = oracle_vec_leaf_weight(
                    lg_sum,
                    lh_sum,
                    l_cnt,
                    reg.reg_alpha,
                    reg.reg_lambda,
                    reg.max_delta_step,
                    reg.path_smooth,
                    Some(parent_weights[k]),
                    b.min,
                    b.max,
                );
                let wr = oracle_vec_leaf_weight(
                    rg_sum,
                    rh_sum,
                    r_cnt,
                    reg.reg_alpha,
                    reg.reg_lambda,
                    reg.max_delta_step,
                    reg.path_smooth,
                    Some(parent_weights[k]),
                    b.min,
                    b.max,
                );
                if !wl.is_finite() || !wr.is_finite() {
                    continue;
                }
                if (monotone_sign == 1 && wl > wr) || (monotone_sign == -1 && wl < wr) {
                    return;
                }
                let unc = b.min == f64::NEG_INFINITY
                    && b.max == f64::INFINITY
                    && reg.max_delta_step.is_none()
                    && reg.path_smooth == 0.0;
                let jl =
                    oracle_vec_leaf_score(lg_sum, lh_sum, wl, reg.reg_alpha, reg.reg_lambda, unc);
                let jr =
                    oracle_vec_leaf_score(rg_sum, rh_sum, wr, reg.reg_alpha, reg.reg_lambda, unc);
                total_gain += jl + jr - parent_gains[k];
                any_valid = true;
            }
            if !any_valid || !total_gain.is_finite() || total_gain <= gain_thr {
                return;
            }
            let cand = VectorCandidateSplit {
                gain: total_gain,
                feature,
                threshold_bin: tb,
                default_left: dl,
                left_count: l_cnt,
                right_count: r_cnt,
            };
            let better = match best {
                None => true,
                Some(b_cur) => {
                    if cand.gain != b_cur.gain {
                        cand.gain > b_cur.gain
                    } else {
                        (cand.feature, cand.threshold_bin, !cand.default_left)
                            < (b_cur.feature, b_cur.threshold_bin, !b_cur.default_left)
                    }
                }
            };
            if better {
                best = Some(cand);
            }
        };

        for t in 0..k_fin.saturating_sub(1) {
            if counts[t] == 0 {
                continue;
            }
            let fin_l: Vec<usize> = (0..=t).collect();
            let fin_r: Vec<usize> = (t + 1..k_fin).collect();
            let fin_l_cnt: u32 = fin_l.iter().map(|&b| counts[b]).sum();
            if fin_l_cnt == 0 || fin_l_cnt >= total_fin_cnt {
                continue;
            }
            if miss_cnt == 0 {
                let r_cnt = parent_count - fin_l_cnt;
                try_split(t as u16, fin_l_cnt >= r_cnt, &fin_l, &fin_r);
            } else {
                let mb = miss_bin.unwrap();
                let mut l_dl = fin_l.clone();
                l_dl.push(mb);
                try_split(t as u16, true, &l_dl, &fin_r);
                let mut r_dr = fin_r;
                r_dr.push(mb);
                try_split(t as u16, false, &fin_l, &r_dr);
            }
        }
        if miss_cnt > 0 && total_fin_cnt > 0 {
            let mb = miss_bin.unwrap();
            let all_fin: Vec<usize> = (0..k_fin).collect();
            try_split((k_fin - 1) as u16, false, &all_fin, &[mb]);
        }
        best
    }

    #[test]
    fn vector_numerical_split_independent_bruteforce_oracle_regularization_scales_and_errors() {
        use arborsum_core::rng::Xoshiro256PlusPlus;
        let mut rng = Xoshiro256PlusPlus::from_seed(0xEC70_9001);

        // 1. Exhaustive sweep across K in {1, 2, 3, 4, 5, 7, 11, 17} (hitting specialized
        //    unconstrained fast paths K in {2,3,4,7}, generic K<=16, and general K>16),
        //    with and without ~18% NaN missing bin, plus L1/L2/max_delta_step/path_smooth/monotone.
        let reg_configs = [
            RegularizationConfig {
                reg_lambda: 1.0,
                ..RegularizationConfig::default()
            },
            RegularizationConfig {
                reg_alpha: 1.5,
                reg_lambda: 2.0,
                max_delta_step: Some(0.6),
                path_smooth: 5.0,
                ..RegularizationConfig::default()
            },
            RegularizationConfig {
                reg_alpha: 0.25,
                reg_lambda: 0.0,
                max_delta_step: None,
                path_smooth: 3.0,
                ..RegularizationConfig::default()
            },
        ];

        for &k_outputs in &[1usize, 2, 3, 4, 5, 7, 11, 17] {
            for &has_missing in &[false, true] {
                let nb = if has_missing { 13usize } else { 12usize };
                let k_fin = if has_missing { nb - 1 } else { nb };
                let meta = numerical_meta(nb as u16, has_missing);

                let mut hist = vec![HistBin::zero(); nb * k_outputs];
                let mut counts = vec![0u32; nb];
                let mut parent_sums = vec![HistBin::zero(); k_outputs];
                let mut parent_count = 0u32;

                // ~18% NaN missing bin when `has_missing == true`.
                let total_rows = 200u32;
                let miss_rows = if has_missing { 36u32 } else { 0u32 }; // 18%
                let fin_rows = total_rows - miss_rows;
                for b in 0..k_fin {
                    if b == 3 {
                        continue; // empty interior bin
                    }
                    let c = (fin_rows / (k_fin as u32 - 1)).max(2);
                    counts[b] = c;
                    parent_count += c;
                    for k in 0..k_outputs {
                        let sign = if b < k_fin / 2 { -1.0 } else { 1.0 };
                        let g =
                            sign * (1.0 + 0.5 * (k as f64)) * (0.4 + rng.next_f64()) * f64::from(c);
                        let h = (0.5 + rng.next_f64()) * f64::from(c);
                        hist[b * k_outputs + k] = HistBin {
                            sum_grad: g,
                            sum_hess: h,
                        };
                        parent_sums[k].add_assign(hist[b * k_outputs + k]);
                    }
                }
                if has_missing {
                    let mb = nb - 1;
                    counts[mb] = miss_rows;
                    parent_count += miss_rows;
                    for k in 0..k_outputs {
                        let g = (rng.next_f64() * 4.0 - 2.0) * f64::from(miss_rows);
                        let h = (0.5 + rng.next_f64()) * f64::from(miss_rows);
                        hist[mb * k_outputs + k] = HistBin {
                            sum_grad: g,
                            sum_hess: h,
                        };
                        parent_sums[k].add_assign(hist[mb * k_outputs + k]);
                    }
                }

                let growth = permissive_growth(4, 1e-3);
                let mut ws = SplitWorkspace::with_max_bins_and_outputs(nb, k_outputs);

                for (r_idx, reg) in reg_configs.iter().enumerate() {
                    let mono_signs: &[i8] = if r_idx == 1 { &[-1, 0, 1] } else { &[0] };
                    for &mono in mono_signs {
                        let bounds: Vec<MonotoneBounds> = if mono != 0 {
                            (0..k_outputs)
                                .map(|k| {
                                    if k % 2 == 0 {
                                        MonotoneBounds::try_new(-0.8, 0.8).unwrap()
                                    } else {
                                        MonotoneBounds::UNCONSTRAINED
                                    }
                                })
                                .collect()
                        } else {
                            vec![MonotoneBounds::UNCONSTRAINED; k_outputs]
                        };
                        let parent_weights: Vec<f64> = (0..k_outputs)
                            .map(|k| {
                                oracle_vec_leaf_weight(
                                    parent_sums[k].sum_grad,
                                    parent_sums[k].sum_hess,
                                    parent_count,
                                    reg.reg_alpha,
                                    reg.reg_lambda,
                                    reg.max_delta_step,
                                    0.0,
                                    None,
                                    bounds[k].min,
                                    bounds[k].max,
                                )
                            })
                            .collect();

                        let got = evaluate_vector_numerical_feature_split(
                            3,
                            &meta,
                            &hist,
                            &counts,
                            k_outputs,
                            &parent_sums,
                            parent_count,
                            &parent_weights,
                            &growth,
                            reg,
                            mono,
                            &bounds,
                            &mut ws,
                        );
                        let expected = oracle_bruteforce_vector_numerical(
                            3,
                            &meta,
                            &hist,
                            &counts,
                            k_outputs,
                            &parent_sums,
                            parent_count,
                            &parent_weights,
                            &growth,
                            reg,
                            mono,
                            &bounds,
                        );
                        match (got, expected) {
                            (None, None) => {}
                            (Some(g), Some(e)) => {
                                assert_eq!(
                                    g.threshold_bin, e.threshold_bin,
                                    "vec num threshold mismatch K={k_outputs} miss={has_missing} reg={r_idx} mono={mono}"
                                );
                                assert_eq!(g.default_left, e.default_left);
                                assert_eq!(g.left_count, e.left_count);
                                assert_eq!(g.right_count, e.right_count);
                                let tol = 1e-12 * e.gain.abs().max(1.0);
                                assert!(
                                    (g.gain - e.gain).abs() <= tol,
                                    "vec num gain mismatch K={k_outputs} miss={has_missing} reg={r_idx} mono={mono}: {} vs {}",
                                    g.gain,
                                    e.gain
                                );
                            }
                            other => panic!(
                                "vec num Some/None mismatch K={k_outputs} miss={has_missing} reg={r_idx} mono={mono}: {other:?}"
                            ),
                        }
                    }
                }
            }
        }

        // 2. Pure `{all finite} vs {NaN}` isolation when finite bins are flat and missing bin differs.
        {
            let k_outputs = 4usize;
            let meta = numerical_meta(4, true); // 3 finite bins + 1 missing bin
            let mut hist = vec![HistBin::zero(); 4 * k_outputs];
            let counts = [20u32, 30, 32, 18]; // 18% missing
            let mut parent_sums = vec![HistBin::zero(); k_outputs];
            for b in 0..3 {
                for k in 0..k_outputs {
                    hist[b * k_outputs + k] = HistBin {
                        sum_grad: f64::from(counts[b]) * (1.0 + k as f64),
                        sum_hess: f64::from(counts[b]),
                    };
                    parent_sums[k].add_assign(hist[b * k_outputs + k]);
                }
            }
            for k in 0..k_outputs {
                hist[3 * k_outputs + k] = HistBin {
                    sum_grad: -18.0 * (5.0 + k as f64),
                    sum_hess: 18.0,
                };
                parent_sums[k].add_assign(hist[3 * k_outputs + k]);
            }
            let reg = RegularizationConfig::default();
            let growth = permissive_growth(5, 0.0);
            let bounds = vec![MonotoneBounds::UNCONSTRAINED; k_outputs];
            let pws: Vec<f64> = parent_sums
                .iter()
                .map(|s| -s.sum_grad / (s.sum_hess + reg.reg_lambda))
                .collect();
            let mut ws = SplitWorkspace::with_max_bins_and_outputs(4, k_outputs);
            let got = evaluate_vector_numerical_feature_split(
                0,
                &meta,
                &hist,
                &counts,
                k_outputs,
                &parent_sums,
                100,
                &pws,
                &growth,
                &reg,
                0,
                &bounds,
                &mut ws,
            )
            .unwrap();
            let exp = oracle_bruteforce_vector_numerical(
                0,
                &meta,
                &hist,
                &counts,
                k_outputs,
                &parent_sums,
                100,
                &pws,
                &growth,
                &reg,
                0,
                &bounds,
            )
            .unwrap();
            assert_eq!(got.threshold_bin, 2);
            assert!(!got.default_left);
            assert_eq!(got.left_count, 82);
            assert_eq!(got.right_count, 18);
            assert!((got.gain - exp.gain).abs() <= 1e-12 * exp.gain.abs());
        }

        // 3. Adversarial extreme scales `1e-50..1e13` + `1e12 vs 1.0` cancellation + subnormal denom.
        for &scale in &[1e-50_f64, 1e-9, 1.0, 1e8, 1e13] {
            let k_outputs = 3usize;
            let meta = numerical_meta(4, false);
            let counts = [10u32, 10, 10, 10];
            let mut hist = vec![HistBin::zero(); 4 * k_outputs];
            let mut parent_sums = vec![HistBin::zero(); k_outputs];
            for b in 0..4 {
                let sign = if b < 2 { -1.0 } else { 1.0 };
                for k in 0..k_outputs {
                    hist[b * k_outputs + k] = HistBin {
                        sum_grad: sign * scale * (1.0 + 0.5 * (k as f64)),
                        sum_hess: scale.max(1e-30) * (1.0 + 0.25 * (k as f64)),
                    };
                    parent_sums[k].add_assign(hist[b * k_outputs + k]);
                }
            }
            let reg = RegularizationConfig {
                reg_lambda: 0.0,
                ..RegularizationConfig::default()
            };
            let growth = permissive_growth(2, 0.0);
            let bounds = vec![MonotoneBounds::UNCONSTRAINED; k_outputs];
            let pws: Vec<f64> = parent_sums
                .iter()
                .map(|s| -s.sum_grad / s.sum_hess)
                .collect();
            let mut ws = SplitWorkspace::with_max_bins_and_outputs(4, k_outputs);
            let got = evaluate_vector_numerical_feature_split(
                0,
                &meta,
                &hist,
                &counts,
                k_outputs,
                &parent_sums,
                40,
                &pws,
                &growth,
                &reg,
                0,
                &bounds,
                &mut ws,
            )
            .unwrap();
            let exp = oracle_bruteforce_vector_numerical(
                0,
                &meta,
                &hist,
                &counts,
                k_outputs,
                &parent_sums,
                40,
                &pws,
                &growth,
                &reg,
                0,
                &bounds,
            )
            .unwrap();
            assert_eq!(got.threshold_bin, exp.threshold_bin);
            assert!(got.gain.is_finite() && got.gain > 0.0);
            let tol = 1e-12 * exp.gain.abs().max(1e-300);
            assert!((got.gain - exp.gain).abs() <= tol);
        }

        // 4. Fail-closed invalid inputs returning `None`.
        {
            let meta = numerical_meta(4, false);
            let hist = vec![
                HistBin {
                    sum_grad: 1.0,
                    sum_hess: 1.0,
                };
                8
            ];
            let counts = [5u32; 4];
            let psum = [HistBin {
                sum_grad: 4.0,
                sum_hess: 4.0,
            }; 2];
            let pws = [-1.0_f64; 2];
            let bounds = [MonotoneBounds::UNCONSTRAINED; 2];
            let growth = permissive_growth(2, 0.0);
            let reg = RegularizationConfig::default();
            let mut ws = SplitWorkspace::with_max_bins_and_outputs(4, 2);

            // k_outputs == 0
            assert!(
                evaluate_vector_numerical_feature_split(
                    0,
                    &meta,
                    &hist,
                    &counts,
                    0,
                    &[],
                    20,
                    &[],
                    &growth,
                    &reg,
                    0,
                    &[],
                    &mut ws
                )
                .is_none()
            );
            // Invalid monotone_sign
            assert!(
                evaluate_vector_numerical_feature_split(
                    0, &meta, &hist, &counts, 2, &psum, 20, &pws, &growth, &reg, 2, &bounds,
                    &mut ws
                )
                .is_none()
            );
            // Shape mismatch on parent_sums / hist / counts
            assert!(
                evaluate_vector_numerical_feature_split(
                    0,
                    &meta,
                    &hist[..4],
                    &counts,
                    2,
                    &psum,
                    20,
                    &pws,
                    &growth,
                    &reg,
                    0,
                    &bounds,
                    &mut ws
                )
                .is_none()
            );
            // Degenerate zero-width bounds on all outputs
            let closed_bounds = [MonotoneBounds::try_new(0.5, 0.5).unwrap(); 2];
            assert!(
                evaluate_vector_numerical_feature_split(
                    0,
                    &meta,
                    &hist,
                    &counts,
                    2,
                    &psum,
                    20,
                    &pws,
                    &growth,
                    &reg,
                    0,
                    &closed_bounds,
                    &mut ws
                )
                .is_none()
            );
            // Non-finite parent_sum
            let nan_psum = [
                HistBin {
                    sum_grad: f64::NAN,
                    sum_hess: 4.0,
                },
                psum[1],
            ];
            assert!(
                evaluate_vector_numerical_feature_split(
                    0, &meta, &hist, &counts, 2, &nan_psum, 20, &pws, &growth, &reg, 0, &bounds,
                    &mut ws
                )
                .is_none()
            );
        }
    }

    /// Independent unpruned brute-force oracle for `evaluate_vector_categorical_feature_split`.
    /// Covers both the one-hot regime (`k_act <= max_cat_to_onehot`) and dominant-output Fisher
    /// projection regime (`k_act > max_cat_to_onehot`), directly summing left/right bins from
    /// scratch without any production helper calls.
    #[allow(clippy::too_many_arguments)]
    fn oracle_bruteforce_vector_categorical(
        feature: usize,
        meta: &FeatureColumnMeta,
        hist: &[HistBin],
        counts: &[u32],
        k_outputs: usize,
        parent_sums: &[HistBin],
        parent_count: u32,
        parent_weights: &[f64],
        growth: &TreeGrowthConfig,
        reg: &RegularizationConfig,
        cat_params: CategoricalSplitParams,
        bounds: &[MonotoneBounds],
    ) -> Option<(VectorCandidateSplit, Vec<u16>)> {
        let nb = usize::from(meta.num_bins);
        let k_non_missing = usize::from(meta.num_non_missing_bins());
        let miss_bin = if meta.has_missing {
            Some(meta.missing_bin.map_or(nb - 1, usize::from))
        } else {
            None
        };
        let miss_cnt = miss_bin.map_or(0, |mb| counts[mb]);
        let eff_min = growth.min_child_samples.max(cat_params.min_data_per_group);
        let eff_lambda = reg.reg_lambda + reg.cat_l2;

        let mut active: Vec<usize> = (0..k_non_missing).filter(|&b| counts[b] > 0).collect();
        let k_act = active.len();
        if k_act == 0 || (k_act == 1 && (miss_cnt == 0 || !cat_params.allow_missing_branch)) {
            return None;
        }
        let active_cnt: u32 = active.iter().map(|&b| counts[b]).sum();

        let mut parent_gains = Vec::with_capacity(k_outputs);
        let mut pg_abs = 0.0_f64;
        for k in 0..k_outputs {
            let b = bounds[k];
            let unc = b.min == f64::NEG_INFINITY
                && b.max == f64::INFINITY
                && reg.max_delta_step.is_none()
                && reg.path_smooth == 0.0;
            let pw_eval = if reg.cat_l2 > 0.0 {
                oracle_vec_leaf_weight(
                    parent_sums[k].sum_grad,
                    parent_sums[k].sum_hess,
                    parent_count,
                    reg.reg_alpha,
                    eff_lambda,
                    reg.max_delta_step,
                    0.0,
                    None,
                    b.min,
                    b.max,
                )
            } else {
                parent_weights[k]
            };
            let pg = oracle_vec_leaf_score(
                parent_sums[k].sum_grad,
                parent_sums[k].sum_hess,
                pw_eval,
                reg.reg_alpha,
                eff_lambda,
                unc,
            );
            parent_gains.push(pg);
            pg_abs += pg.abs();
        }
        let gain_thr = growth.min_split_gain.max(64.0 * f64::EPSILON * pg_abs);

        let mut best: Option<(VectorCandidateSplit, Vec<u16>)> = None;

        let mut eval_partition = |cut_rank: u16,
                                  dl: bool,
                                  left_non_miss: &[usize],
                                  left_bins_all: &[usize],
                                  right_bins_all: &[usize]| {
            let l_cnt: u32 = left_bins_all.iter().map(|&b| counts[b]).sum();
            let r_cnt: u32 = right_bins_all.iter().map(|&b| counts[b]).sum();
            if l_cnt < eff_min || r_cnt < eff_min {
                return;
            }
            let mut total_gain = 0.0_f64;
            let mut any_valid = false;
            for k in 0..k_outputs {
                let mut lg = 0.0_f64;
                let mut lh = 0.0_f64;
                for &b in left_bins_all {
                    lg += hist[b * k_outputs + k].sum_grad;
                    lh += hist[b * k_outputs + k].sum_hess;
                }
                let mut rg = 0.0_f64;
                let mut rh = 0.0_f64;
                for &b in right_bins_all {
                    rg += hist[b * k_outputs + k].sum_grad;
                    rh += hist[b * k_outputs + k].sum_hess;
                }
                if !lg.is_finite()
                    || !lh.is_finite()
                    || !rg.is_finite()
                    || !rh.is_finite()
                    || lh <= 0.0
                    || rh <= 0.0
                    || lh < growth.min_child_weight
                    || rh < growth.min_child_weight
                {
                    continue;
                }
                let b = bounds[k];
                let wl = oracle_vec_leaf_weight(
                    lg,
                    lh,
                    l_cnt,
                    reg.reg_alpha,
                    eff_lambda,
                    reg.max_delta_step,
                    reg.path_smooth,
                    Some(parent_weights[k]),
                    b.min,
                    b.max,
                );
                let wr = oracle_vec_leaf_weight(
                    rg,
                    rh,
                    r_cnt,
                    reg.reg_alpha,
                    eff_lambda,
                    reg.max_delta_step,
                    reg.path_smooth,
                    Some(parent_weights[k]),
                    b.min,
                    b.max,
                );
                if !wl.is_finite() || !wr.is_finite() {
                    continue;
                }
                let unc = b.min == f64::NEG_INFINITY
                    && b.max == f64::INFINITY
                    && reg.max_delta_step.is_none()
                    && reg.path_smooth == 0.0;
                let jl = oracle_vec_leaf_score(lg, lh, wl, reg.reg_alpha, eff_lambda, unc);
                let jr = oracle_vec_leaf_score(rg, rh, wr, reg.reg_alpha, eff_lambda, unc);
                total_gain += jl + jr - parent_gains[k];
                any_valid = true;
            }
            if !any_valid || !total_gain.is_finite() || total_gain <= gain_thr {
                return;
            }
            let cand = VectorCandidateSplit {
                gain: total_gain,
                feature,
                threshold_bin: cut_rank,
                default_left: dl,
                left_count: l_cnt,
                right_count: r_cnt,
            };
            let better = match &best {
                None => true,
                Some((b_cur, _)) => {
                    if cand.gain != b_cur.gain {
                        cand.gain > b_cur.gain
                    } else {
                        (cand.feature, cand.threshold_bin, !cand.default_left)
                            < (b_cur.feature, b_cur.threshold_bin, !b_cur.default_left)
                    }
                }
            };
            if better {
                let mut lb: Vec<u16> = left_non_miss.iter().map(|&b| b as u16).collect();
                lb.sort_unstable();
                best = Some((cand, lb));
            }
        };

        if k_act <= reg.max_cat_to_onehot as usize {
            for (idx, &b) in active.iter().enumerate() {
                let others: Vec<usize> = active
                    .iter()
                    .enumerate()
                    .filter(|&(j, _)| j != idx)
                    .map(|(_, &x)| x)
                    .collect();
                let mut r_no_dl = others.clone();
                if miss_cnt > 0 {
                    r_no_dl.push(miss_bin.unwrap());
                }
                eval_partition(b as u16, false, &[b], &[b], &r_no_dl);
                if miss_cnt > 0 {
                    eval_partition(b as u16, true, &[b], &[b, miss_bin.unwrap()], &others);
                }
            }
            if cat_params.allow_missing_branch && miss_cnt > 0 && active_cnt > 0 {
                let mb = miss_bin.unwrap();
                eval_partition(mb as u16, true, &[], &[mb], &active);
            }
        } else {
            let mut best_k = 0usize;
            let mut best_score = f64::NEG_INFINITY;
            for k in 0..k_outputs {
                let mut sc = 0.0_f64;
                for &b in &active {
                    let hb = hist[b * k_outputs + k];
                    let d = hb.sum_hess + reg.cat_smooth;
                    if d > 0.0 {
                        sc += (hb.sum_grad * hb.sum_grad) / d;
                    }
                }
                if sc > best_score {
                    best_score = sc;
                    best_k = k;
                }
            }
            active.sort_by(|&a, &b| {
                let ra = {
                    let hb = hist[a * k_outputs + best_k];
                    let d = hb.sum_hess + reg.cat_smooth;
                    let r = if d > 0.0 { hb.sum_grad / d } else { 0.0 };
                    if r == 0.0 { 0.0 } else { r }
                };
                let rb = {
                    let hb = hist[b * k_outputs + best_k];
                    let d = hb.sum_hess + reg.cat_smooth;
                    let r = if d > 0.0 { hb.sum_grad / d } else { 0.0 };
                    if r == 0.0 { 0.0 } else { r }
                };
                ra.total_cmp(&rb).then_with(|| a.cmp(&b))
            });

            if cat_params.allow_missing_branch && miss_cnt > 0 && active_cnt > 0 {
                let mb = miss_bin.unwrap();
                eval_partition(0, true, &[], &[mb], &active);
            }

            let max_thr = cat_params.max_cat_threshold as usize;
            let scan_all = k_act - 1 <= max_thr;
            let left_cuts = max_thr / 2;
            let right_cuts = max_thr - left_cuts;

            for p in 1..k_act {
                if !(scan_all || p <= left_cuts || (k_act - p) <= right_cuts) {
                    continue;
                }
                let left_s = &active[..p];
                let right_s = &active[p..];
                let mut r_no_dl = right_s.to_vec();
                if miss_cnt > 0 {
                    r_no_dl.push(miss_bin.unwrap());
                }
                eval_partition(p as u16, false, left_s, left_s, &r_no_dl);
                if miss_cnt > 0 {
                    let mut l_dl = left_s.to_vec();
                    l_dl.push(miss_bin.unwrap());
                    eval_partition(p as u16, true, left_s, &l_dl, right_s);
                }
            }
        }
        best
    }

    #[test]
    fn vector_categorical_split_bruteforce_bitmask_projection_scales_and_errors() {
        use arborsum_core::rng::Xoshiro256PlusPlus;
        let mut rng = Xoshiro256PlusPlus::from_seed(0xCA7E_9002);

        let make_cat_meta = |num_bins: u16, has_missing: bool| FeatureColumnMeta {
            kind: FeatureKind::Categorical {
                cardinality: u32::from(num_bins),
            },
            num_bins,
            default_bin: 0,
            most_freq_bin: 0,
            missing_bin: has_missing.then_some(num_bins - 1),
            has_missing,
            is_trivial: num_bins <= 1,
            sparse_rate: 0.0,
        };

        // 1. Exact 2^B bitmask enumeration optimality verification for B <= 12 (B in {4, 8, 12})
        //    on collinear multi-output gradients (proving dominant-output Fisher sorting finds the
        //    globally optimal subset among all 2^{B-1}-1 partitions!).
        for &b_cats in &[4usize, 8, 12] {
            let k_outputs = 3usize;
            let meta = make_cat_meta(b_cats as u16, false);
            let mut hist = vec![HistBin::zero(); b_cats * k_outputs];
            let mut counts = vec![0u32; b_cats];
            let mut parent_sums = vec![HistBin::zero(); k_outputs];
            let mut parent_count = 0u32;
            let k_scales = [1.0_f64, -2.5, 0.75];
            for b in 0..b_cats {
                let c = 5 + (b as u32 % 4);
                counts[b] = c;
                parent_count += c;
                let base_r = rng.next_f64() * 4.0 - 2.0;
                let h = 1.0 + rng.next_f64() * 3.0;
                for k in 0..k_outputs {
                    hist[b * k_outputs + k] = HistBin {
                        sum_grad: base_r * k_scales[k] * h,
                        sum_hess: h,
                    };
                    parent_sums[k].add_assign(hist[b * k_outputs + k]);
                }
            }
            let reg = RegularizationConfig {
                reg_lambda: 1.0,
                cat_l2: 2.0,
                cat_smooth: 0.0,
                max_cat_to_onehot: 1, // force Fisher projection regime
                ..RegularizationConfig::default()
            };
            let growth = permissive_growth(2, 0.0);
            let cat_params = CategoricalSplitParams::new(2, 32);
            let bounds = vec![MonotoneBounds::UNCONSTRAINED; k_outputs];
            let pws: Vec<f64> = parent_sums
                .iter()
                .map(|s| -s.sum_grad / (s.sum_hess + reg.reg_lambda))
                .collect();
            let mut ws = SplitWorkspace::with_max_bins_and_outputs(b_cats, k_outputs);

            let got = evaluate_vector_categorical_feature_split(
                2,
                &meta,
                &hist,
                &counts,
                k_outputs,
                &parent_sums,
                parent_count,
                &pws,
                &growth,
                &reg,
                cat_params,
                0,
                &bounds,
                &mut ws,
            )
            .unwrap()
            .unwrap();

            // Exhaustive 2^{B-1}-1 bitmask enumeration oracle:
            let eff_lambda = reg.reg_lambda + reg.cat_l2;
            let parent_gain: f64 = parent_sums
                .iter()
                .map(|s| (s.sum_grad * s.sum_grad) / (s.sum_hess + eff_lambda))
                .sum();
            let mut best_bitmask_gain = f64::NEG_INFINITY;
            for mask in 1u32..(1u32 << (b_cats - 1)) {
                let mut l_cnt = 0u32;
                for (b, &c) in counts.iter().enumerate() {
                    if ((mask >> b) & 1) != 0 {
                        l_cnt += c;
                    }
                }
                let r_cnt = parent_count - l_cnt;
                if l_cnt < 2 || r_cnt < 2 {
                    continue;
                }
                let mut tot = 0.0_f64;
                for k in 0..k_outputs {
                    let (mut lg, mut lh, mut rg, mut rh) = (0.0, 0.0, 0.0, 0.0);
                    for b in 0..b_cats {
                        let hb = hist[b * k_outputs + k];
                        if ((mask >> b) & 1) != 0 {
                            lg += hb.sum_grad;
                            lh += hb.sum_hess;
                        } else {
                            rg += hb.sum_grad;
                            rh += hb.sum_hess;
                        }
                    }
                    tot += (lg * lg) / (lh + eff_lambda) + (rg * rg) / (rh + eff_lambda);
                }
                let gain = tot - parent_gain;
                if gain > best_bitmask_gain {
                    best_bitmask_gain = gain;
                }
            }
            assert!(
                (got.gain - best_bitmask_gain).abs() <= 1e-11 * best_bitmask_gain.abs().max(1.0),
                "B={b_cats} Fisher gain {} != global 2^B bitmask optimum {}",
                got.gain,
                best_bitmask_gain
            );
        }

        // 2. Full parity sweep across BOTH one-hot (`B <= max_cat_to_onehot`), `B <= 12` Fisher,
        //    AND `B > 12` (`B in {13, 18, 40}` including `max_cat_threshold` truncation) with
        //    independent `K`-output projections, L1/L2/cat_l2/cat_smooth/max_delta_step/path_smooth,
        //    18% NaN missing bin, and quantized bitset verification.
        let reg_variants = [
            RegularizationConfig {
                reg_lambda: 1.0,
                cat_l2: 4.0,
                cat_smooth: 5.0,
                max_cat_to_onehot: 4,
                ..RegularizationConfig::default()
            },
            RegularizationConfig {
                reg_alpha: 1.25,
                reg_lambda: 2.0,
                cat_l2: 3.0,
                cat_smooth: 2.0,
                max_delta_step: Some(0.75),
                path_smooth: 6.0,
                max_cat_to_onehot: 2,
                ..RegularizationConfig::default()
            },
        ];

        for &(b_non_miss, has_missing, max_thr) in &[
            (3usize, false, 32u32),
            (4, true, 32),   // one-hot with 18% NaN
            (9, true, 32),   // B <= 12 Fisher with 18% NaN
            (13, false, 32), // B > 12 K-coordinate dominant-output Fisher
            (18, true, 10),  // B > 12 with `max_cat_threshold` prefix/suffix cap + 18% NaN
            (40, true, 16),  // high-cardinality B > 12 + 18% NaN
        ] {
            for &k_outputs in &[2usize, 4, 7] {
                let nb = b_non_miss + usize::from(has_missing);
                let meta = make_cat_meta(nb as u16, has_missing);
                let mut hist = vec![HistBin::zero(); nb * k_outputs];
                let mut counts = vec![0u32; nb];
                let mut parent_sums = vec![HistBin::zero(); k_outputs];
                let mut parent_count = 0u32;

                let mut active_rows = 0u32;
                for b in 0..b_non_miss {
                    if b_non_miss >= 8 && b == 2 {
                        continue; // inactive empty bin
                    }
                    let c = 4 + ((b as u32 * 3) % 7);
                    counts[b] = c;
                    active_rows += c;
                    parent_count += c;
                    for k in 0..k_outputs {
                        let g =
                            (rng.next_f64() * 6.0 - 3.0) * f64::from(c) * (1.0 + 0.3 * k as f64);
                        let h = (0.5 + rng.next_f64()) * f64::from(c);
                        hist[b * k_outputs + k] = HistBin {
                            sum_grad: g,
                            sum_hess: h,
                        };
                        parent_sums[k].add_assign(hist[b * k_outputs + k]);
                    }
                }
                if has_missing {
                    let mb = nb - 1;
                    // ~18% missing
                    let miss_c = ((active_rows as f64) * 0.22).round().max(4.0) as u32;
                    counts[mb] = miss_c;
                    parent_count += miss_c;
                    for k in 0..k_outputs {
                        let g = (rng.next_f64() * 8.0 - 4.0) * f64::from(miss_c);
                        let h = (0.5 + rng.next_f64()) * f64::from(miss_c);
                        hist[mb * k_outputs + k] = HistBin {
                            sum_grad: g,
                            sum_hess: h,
                        };
                        parent_sums[k].add_assign(hist[mb * k_outputs + k]);
                    }
                }

                let growth = permissive_growth(3, 1e-3);
                let cat_params = CategoricalSplitParams {
                    min_data_per_group: 4,
                    max_cat_threshold: max_thr,
                    allow_missing_branch: true,
                };
                let bounds = vec![MonotoneBounds::UNCONSTRAINED; k_outputs];
                let mut ws = SplitWorkspace::with_max_bins_and_outputs(nb, k_outputs);

                for (r_idx, reg) in reg_variants.iter().enumerate() {
                    let pws: Vec<f64> = (0..k_outputs)
                        .map(|k| {
                            oracle_vec_leaf_weight(
                                parent_sums[k].sum_grad,
                                parent_sums[k].sum_hess,
                                parent_count,
                                reg.reg_alpha,
                                reg.reg_lambda,
                                reg.max_delta_step,
                                0.0,
                                None,
                                bounds[k].min,
                                bounds[k].max,
                            )
                        })
                        .collect();

                    let got = evaluate_vector_categorical_feature_split(
                        5,
                        &meta,
                        &hist,
                        &counts,
                        k_outputs,
                        &parent_sums,
                        parent_count,
                        &pws,
                        &growth,
                        reg,
                        cat_params,
                        0,
                        &bounds,
                        &mut ws,
                    )
                    .unwrap();
                    let expected = oracle_bruteforce_vector_categorical(
                        5,
                        &meta,
                        &hist,
                        &counts,
                        k_outputs,
                        &parent_sums,
                        parent_count,
                        &pws,
                        &growth,
                        reg,
                        cat_params,
                        &bounds,
                    );
                    match (got, expected) {
                        (None, None) => {
                            assert!(ws.cat_left_bins().is_empty());
                            assert!(ws.quant_left_bitset().is_empty());
                        }
                        (Some(g), Some((e, exp_left_bins))) => {
                            assert_eq!(
                                g.threshold_bin, e.threshold_bin,
                                "vec cat threshold_bin mismatch B={b_non_miss} K={k_outputs} reg={r_idx}"
                            );
                            assert_eq!(g.default_left, e.default_left);
                            assert_eq!(g.left_count, e.left_count);
                            assert_eq!(g.right_count, e.right_count);
                            let tol = 1e-11 * e.gain.abs().max(1.0);
                            assert!(
                                (g.gain - e.gain).abs() <= tol,
                                "vec cat gain mismatch B={b_non_miss} K={k_outputs} reg={r_idx}: {} vs {}",
                                g.gain,
                                e.gain
                            );
                            assert_eq!(ws.cat_left_bins(), exp_left_bins.as_slice());
                            // Verify quantized bitset matches `exp_left_bins` + `default_left` on every bin!
                            let bits = ws.quant_left_bitset();
                            for b in 0..nb {
                                let in_bitset = ((bits[b >> 6] >> (b & 63)) & 1) != 0;
                                let expected_in = if Some(b as u16) == meta.missing_bin {
                                    g.default_left
                                } else {
                                    exp_left_bins.binary_search(&(b as u16)).is_ok()
                                };
                                assert_eq!(
                                    in_bitset, expected_in,
                                    "bitset mismatch at bin={b} B={b_non_miss} K={k_outputs}"
                                );
                            }
                        }
                        other => panic!(
                            "vec cat Some/None mismatch B={b_non_miss} K={k_outputs} reg={r_idx}: {other:?}"
                        ),
                    }
                }
            }
        }

        // 3. Adversarial scales `1e-50..1e13` + `1e12 vs 1.0` cancellation guard on categorical vector split.
        for &scale in &[1e-50_f64, 1e-9, 1.0, 1e8, 1e13] {
            let b_cats = 6usize;
            let k_outputs = 3usize;
            let meta = make_cat_meta(b_cats as u16, false);
            let counts = [6u32; 6];
            let mut hist = vec![HistBin::zero(); b_cats * k_outputs];
            let mut parent_sums = vec![HistBin::zero(); k_outputs];
            for b in 0..b_cats {
                let sign = if b % 2 == 0 { -1.0 } else { 1.0 };
                for k in 0..k_outputs {
                    hist[b * k_outputs + k] = HistBin {
                        sum_grad: sign * scale * (1.0 + 0.5 * k as f64),
                        sum_hess: scale.max(1e-30) * (1.0 + 0.25 * k as f64),
                    };
                    parent_sums[k].add_assign(hist[b * k_outputs + k]);
                }
            }
            let reg = RegularizationConfig {
                reg_lambda: 0.0,
                cat_l2: 0.0,
                cat_smooth: 0.0,
                max_cat_to_onehot: 2,
                ..RegularizationConfig::default()
            };
            let growth = permissive_growth(2, 0.0);
            let cat_params = CategoricalSplitParams::new(2, 32);
            let bounds = vec![MonotoneBounds::UNCONSTRAINED; k_outputs];
            let pws: Vec<f64> = parent_sums
                .iter()
                .map(|s| -s.sum_grad / s.sum_hess)
                .collect();
            let mut ws = SplitWorkspace::with_max_bins_and_outputs(b_cats, k_outputs);
            let got = evaluate_vector_categorical_feature_split(
                0,
                &meta,
                &hist,
                &counts,
                k_outputs,
                &parent_sums,
                36,
                &pws,
                &growth,
                &reg,
                cat_params,
                0,
                &bounds,
                &mut ws,
            )
            .unwrap()
            .unwrap();
            let (exp, exp_bins) = oracle_bruteforce_vector_categorical(
                0,
                &meta,
                &hist,
                &counts,
                k_outputs,
                &parent_sums,
                36,
                &pws,
                &growth,
                &reg,
                cat_params,
                &bounds,
            )
            .unwrap();
            assert!(got.gain.is_finite() && got.gain > 0.0);
            assert_eq!(ws.cat_left_bins(), exp_bins.as_slice());
            let tol = 1e-11 * exp.gain.abs().max(1e-300);
            assert!((got.gain - exp.gain).abs() <= tol);
        }

        // 4. Fail-closed error paths.
        {
            let k_outputs = 2usize;
            let cat_meta = make_cat_meta(4, false);
            let num_meta = numerical_meta(4, false);
            let hist = vec![
                HistBin {
                    sum_grad: 1.0,
                    sum_hess: 1.0,
                };
                8
            ];
            let counts = [5u32; 4];
            let psum = [HistBin {
                sum_grad: 4.0,
                sum_hess: 4.0,
            }; 2];
            let pws = [-1.0_f64; 2];
            let bounds = [MonotoneBounds::UNCONSTRAINED; 2];
            let growth = permissive_growth(2, 0.0);
            let reg = RegularizationConfig::default();
            let cat_params = CategoricalSplitParams::default();
            let mut ws = SplitWorkspace::with_max_bins_and_outputs(4, 2);

            // Wrong FeatureKind -> Err(InvalidConfig { field: "feature_kind", .. })
            assert!(matches!(
                evaluate_vector_categorical_feature_split(
                    0, &num_meta, &hist, &counts, k_outputs, &psum, 20, &pws, &growth, &reg,
                    cat_params, 0, &bounds, &mut ws
                ),
                Err(ArborError::InvalidConfig {
                    field: "feature_kind",
                    ..
                })
            ));
            // Non-zero monotone constraint on categorical -> Err(InvalidConfig { field: "monotone_constraints", .. })
            assert!(matches!(
                evaluate_vector_categorical_feature_split(
                    0, &cat_meta, &hist, &counts, k_outputs, &psum, 20, &pws, &growth, &reg,
                    cat_params, 1, &bounds, &mut ws
                ),
                Err(ArborError::InvalidConfig {
                    field: "monotone_constraints",
                    ..
                })
            ));
            // Invalid CategoricalSplitParams -> Err(InvalidConfig)
            assert!(matches!(
                evaluate_vector_categorical_feature_split(
                    0,
                    &cat_meta,
                    &hist,
                    &counts,
                    k_outputs,
                    &psum,
                    20,
                    &pws,
                    &growth,
                    &reg,
                    CategoricalSplitParams {
                        min_data_per_group: 0,
                        ..cat_params
                    },
                    0,
                    &bounds,
                    &mut ws
                ),
                Err(ArborError::InvalidConfig {
                    field: "min_data_per_group",
                    ..
                })
            ));
            assert!(matches!(
                evaluate_vector_categorical_feature_split(
                    0,
                    &cat_meta,
                    &hist,
                    &counts,
                    k_outputs,
                    &psum,
                    20,
                    &pws,
                    &growth,
                    &reg,
                    CategoricalSplitParams {
                        max_cat_threshold: 0,
                        ..cat_params
                    },
                    0,
                    &bounds,
                    &mut ws
                ),
                Err(ArborError::InvalidConfig {
                    field: "max_cat_threshold",
                    ..
                })
            ));
            // Negative Hessian bin -> Ok(None) cleanly
            let mut neg_hist = hist.clone();
            neg_hist[0].sum_hess = -1.0;
            assert!(
                evaluate_vector_categorical_feature_split(
                    0, &cat_meta, &neg_hist, &counts, k_outputs, &psum, 20, &pws, &growth, &reg,
                    cat_params, 0, &bounds, &mut ws
                )
                .unwrap()
                .is_none()
            );
            // Zero outputs -> Ok(None) cleanly
            assert!(
                evaluate_vector_categorical_feature_split(
                    0,
                    &cat_meta,
                    &hist,
                    &counts,
                    0,
                    &[],
                    20,
                    &[],
                    &growth,
                    &reg,
                    cat_params,
                    0,
                    &[],
                    &mut ws
                )
                .unwrap()
                .is_none()
            );
        }
    }
}
