//! First-principles impurity reduction mathematics, split evaluation kernels,
//! target preprocessing, and complement-aware categorical bitset encoding.
//!
//! Key numerical invariants upheld in this module:
//! - **Cancellation-free centered MSE (`M7-Trap-FOR-01`):** Regression targets are centered by
//!   their exact `f64` global weighted mean $\bar{y}_0$ before `f32` `GradHess` packing, and MSE
//!   gain uses the algebraically factored identity
//!   $\Delta I = \frac{W_L W_R}{W_{\text{root}} W_P}(\mu_L - \mu_R)^2 \ge 0.0$.
//! - **Cancellation-free Gini & Entropy (`K >= 2`):** Binary and multiclass Gini use the exact
//!   factored squared probability-difference identity, and base-2 Shannon entropy accumulates
//!   strictly non-negative $-W_{U, c}\log_2(W_{U, c} / W_U)$ terms.
//! - **Optimal & Equivariant Categorical Splitting:** Exact $O(m \log m)$ Fisher/Breiman optimal
//!   sorting for regression and binary classification; exact $2^{m-1} - 1$ subset enumeration for
//!   multiclass $m \le 8$ and class-permutation-equivariant $O(K m \log m)$ one-vs-rest +
//!   per-class probability sweeps for $m > 8$.
//! - **Complement-Aware Raw Categorical Bitsets (`M7-Trap-FOR-07`):** Guarantees `0`-ULP routing
//!   parity between quantized training/OOB traversal and raw-float `FlatTree` inference across
//!   mapped, inactive, rare-folded, unseen, negative, and `NaN` inputs.

use core::cmp::Ordering;

use arborsum_core::kernels::{
    ForestClassificationCriterion, KernelBackend, ln_f64, scan_forest_multiclass_numerical_split,
};
use arborsum_core::{
    ArborError, FeatureColumnMeta, FeatureKind, FloatSlice, GradHess, GradHessF64,
    GradHessPrecision, HistBin, Result, ThreadPool, Xoshiro256PlusPlus, canonicalize_f64,
    validate_l2_targets_slice, validate_weights_slice, weighted_mean_f64_deterministic,
};

use crate::config::ClassificationCriterion;

/// Maximum raw category ID representable inside [`arborsum_core::FlatTree`] (`u16` word count).
pub const MAX_RAW_CAT_BITSET_ID: u32 = (u16::MAX as u32) * 64 - 1;

/// Maximum supported number of distinct classification classes (`K <= 4096`).
pub const MAX_FOREST_CLASSES: usize = 4096;

/// Noise floor for dimensionless classification impurity decreases. Regression uses root variance.
pub const MIN_SPLIT_GAIN_EPS: f64 = 1e-15;

/// Internal task discriminator governing histogram storage and impurity evaluation.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum ForestTask {
    Regression,
    BinaryClassification(ClassificationCriterion),
    MulticlassClassification {
        criterion: ClassificationCriterion,
        num_classes: usize,
    },
}

/// Split search policy: optimal exhaustive scan (CART / RF) or randomized cuts (ExtraTrees).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum CutSelection {
    Best,
    ExtraRandom { n_random_splits: u32 },
}

/// Precision-dispatched prepared per-sample `(grad, hess)` pairs for Regression and Binary tasks.
#[derive(Clone, Debug)]
pub(crate) enum PreparedGradHess {
    F32(Vec<GradHess>),
    F64(Vec<GradHessF64>),
}

/// Scalar node summary for Regression (`sum_grad = S_U`, `sum_hess = W_U`) and Binary
/// Classification (`sum_grad = W_{U, 1}`, `sum_hess = W_U`).
#[derive(Clone, Copy, Debug, Default)]
pub(crate) struct ScalarNodeStats {
    pub sum_grad: f64,
    pub sum_hess: f64,
    pub count: u32,
}

/// Threshold/criteria constraints passed to split evaluators.
#[derive(Clone, Copy, Debug)]
pub(crate) struct SplitEvalParams {
    pub min_samples_leaf: u32,
    pub min_impurity_decrease: f64,
    pub w_root: f64,
    pub inv_w_root: f64,
    pub cut_selection: CutSelection,
    pub allow_zero_gain_fallback: bool,
    pub kernel_backend: KernelBackend,
}

/// Zero-allocation winning split descriptor; categorical left-bitset payload lives in
/// [`SplitEvalScratch::best_cat_bitset`].
#[derive(Clone, Copy, Debug)]
pub(crate) struct SplitCandidate {
    pub feature: u32,
    pub gain: f64,
    pub is_categorical: bool,
    /// Numerical upper-bound bin index, or lowest active left bin index for categorical tie-breaking.
    pub threshold_bin: u16,
    pub default_left: bool,
    pub missing_bin: Option<u16>,
    /// Number of valid `u64` words in `SplitEvalScratch::best_cat_bitset`.
    pub cat_words: u16,
}

#[derive(Clone, Copy, Debug, Default)]
struct CatOrderEntry {
    bin: u16,
    key: f64,
}

/// Pre-allocated per-worker scratch workspace for zero-allocation split evaluation across
/// numerical, categorical, binary, regression, multiclass, and ExtraTrees splits.
#[derive(Clone, Debug)]
pub(crate) struct SplitEvalScratch {
    cat_entries: Vec<CatOrderEntry>,
    active_bins: Vec<u16>,
    cand_cat_bitset: Vec<u64>,
    best_cat_bitset: Vec<u64>,
    fallback_cat_bitset: Vec<u64>,
    et_subset_mask: Vec<u64>,
    mc_fin_w: Vec<f64>,
    mc_miss_w: Vec<f64>,
    mc_left_w: Vec<f64>,
    mc_right_w: Vec<f64>,
    mc_trial_w: Vec<f64>,
    mc_scan_scratch: Vec<f64>,
    best: Option<SplitCandidate>,
    fallback: Option<(f64, SplitCandidate)>,
}

impl SplitEvalScratch {
    /// Pre-allocates reusable split evaluation buffers sized for `max_cat_bins` and `num_classes`.
    pub(crate) fn new(max_cat_bins: usize, num_classes: usize) -> Self {
        let cat_cap = max_cat_bins.max(1);
        let cat_words = cat_cap.div_ceil(64).max(1);
        let mc_cap = if num_classes >= 3 { num_classes } else { 0 };
        let mc_scan_cap = if num_classes > 64 {
            num_classes.saturating_mul(4)
        } else {
            0
        };
        Self {
            cat_entries: Vec::with_capacity(cat_cap),
            active_bins: Vec::with_capacity(cat_cap),
            cand_cat_bitset: vec![0u64; cat_words],
            best_cat_bitset: vec![0u64; cat_words],
            fallback_cat_bitset: vec![0u64; cat_words],
            et_subset_mask: vec![0u64; cat_words],
            mc_fin_w: vec![0.0_f64; mc_cap],
            mc_miss_w: vec![0.0_f64; mc_cap],
            mc_left_w: vec![0.0_f64; mc_cap],
            mc_right_w: vec![0.0_f64; mc_cap],
            mc_trial_w: vec![0.0_f64; mc_cap],
            mc_scan_scratch: vec![0.0_f64; mc_scan_cap],
            best: None,
            fallback: None,
        }
    }

    #[inline]
    pub(crate) fn reset_node(&mut self) {
        self.best = None;
        self.fallback = None;
    }

    #[inline]
    pub(crate) fn best(&self) -> Option<SplitCandidate> {
        self.best.or_else(|| self.fallback.map(|(_, c)| c))
    }

    #[inline]
    pub(crate) fn best_cat_bitset(&self) -> &[u64] {
        if let Some(b) = self.best {
            if b.is_categorical {
                return &self.best_cat_bitset[..usize::from(b.cat_words)];
            }
            return &[];
        }
        if let Some((_, fb)) = self.fallback
            && fb.is_categorical
        {
            return &self.fallback_cat_bitset[..usize::from(fb.cat_words)];
        }
        &[]
    }

    #[inline]
    fn try_accept_numerical(
        &mut self,
        cand: SplitCandidate,
        w_l: f64,
        w_r: f64,
        params: &SplitEvalParams,
    ) {
        if cand.gain.is_finite() && cand.gain > params.min_impurity_decrease {
            let replace = match self.best {
                None => true,
                Some(best) => is_better_candidate(&cand, &[], &best, &[]),
            };
            if replace {
                self.best = Some(cand);
            }
            return;
        }
        if self.best.is_none() && params.allow_zero_gain_fallback && w_l > 0.0 && w_r > 0.0 {
            let balance = w_l.min(w_r);
            let fb_cand = SplitCandidate { gain: 0.0, ..cand };
            let replace = match self.fallback {
                None => true,
                Some((best_bal, best_fb)) => {
                    is_better_fallback(balance, &fb_cand, &[], best_bal, &best_fb, &[])
                }
            };
            if replace {
                self.fallback = Some((balance, fb_cand));
            }
        }
    }

    #[inline]
    fn try_accept_categorical(
        &mut self,
        cand: SplitCandidate,
        cat_words: usize,
        w_l: f64,
        w_r: f64,
        params: &SplitEvalParams,
    ) {
        if cand.gain.is_finite() && cand.gain > params.min_impurity_decrease {
            let replace = match self.best {
                None => true,
                Some(best) => {
                    let best_words = usize::from(best.cat_words);
                    is_better_candidate(
                        &cand,
                        &self.cand_cat_bitset[..cat_words],
                        &best,
                        &self.best_cat_bitset[..best_words],
                    )
                }
            };
            if replace {
                self.best_cat_bitset[..cat_words]
                    .copy_from_slice(&self.cand_cat_bitset[..cat_words]);
                self.best = Some(cand);
            }
            return;
        }
        if self.best.is_none() && params.allow_zero_gain_fallback && w_l > 0.0 && w_r > 0.0 {
            let balance = w_l.min(w_r);
            let fb_cand = SplitCandidate { gain: 0.0, ..cand };
            let replace = match self.fallback {
                None => true,
                Some((best_bal, best_fb)) => {
                    let best_words = usize::from(best_fb.cat_words);
                    is_better_fallback(
                        balance,
                        &fb_cand,
                        &self.cand_cat_bitset[..cat_words],
                        best_bal,
                        &best_fb,
                        &self.fallback_cat_bitset[..best_words],
                    )
                }
            };
            if replace {
                self.fallback_cat_bitset[..cat_words]
                    .copy_from_slice(&self.cand_cat_bitset[..cat_words]);
                self.fallback = Some((balance, fb_cand));
            }
        }
    }
}

/// Strict total-order tie-breaker for zero-gain balanced fallback splits:
/// `(balance DESC, feature ASC, threshold_bin ASC, default_left DESC, quant_left_bitset ASC)`.
#[inline]
fn is_better_fallback(
    balance: f64,
    cand: &SplitCandidate,
    cand_bitset: &[u64],
    best_bal: f64,
    best: &SplitCandidate,
    best_bitset: &[u64],
) -> bool {
    if balance != best_bal {
        return balance > best_bal;
    }
    if cand.feature != best.feature {
        return cand.feature < best.feature;
    }
    if cand.threshold_bin != best.threshold_bin {
        return cand.threshold_bin < best.threshold_bin;
    }
    if cand.default_left != best.default_left {
        return cand.default_left;
    }
    if cand.is_categorical && best.is_categorical {
        return cand_bitset < best_bitset;
    }
    false
}

/// Strict total-order tie-breaker: `(gain DESC, feature ASC, threshold_bin ASC, default_left DESC,
/// quant_left_bitset ASC)`.
#[inline]
fn is_better_candidate(
    cand: &SplitCandidate,
    cand_bitset: &[u64],
    best: &SplitCandidate,
    best_bitset: &[u64],
) -> bool {
    if cand.gain != best.gain {
        return cand.gain > best.gain;
    }
    if cand.feature != best.feature {
        return cand.feature < best.feature;
    }
    if cand.threshold_bin != best.threshold_bin {
        return cand.threshold_bin < best.threshold_bin;
    }
    if cand.default_left != best.default_left {
        return cand.default_left;
    }
    if cand.is_categorical && best.is_categorical {
        return cand_bitset < best_bitset;
    }
    false
}

/// Returns `true` if bit `idx` is set in packed `u64` slice `words`.
#[inline]
pub fn bitset_contains(words: &[u64], idx: usize) -> bool {
    let w = idx >> 6;
    words
        .get(w)
        .is_some_and(|&word| ((word >> (idx & 63)) & 1) != 0)
}

#[inline]
fn set_bitset_bit(words: &mut [u64], idx: usize) {
    words[idx >> 6] |= 1u64 << (idx & 63);
}

/// Encodes a quantized categorical split (`quant_left_bitset` + `default_left`) into
/// complement-aware raw-category `u64` bitset words appended to `out_cat_bitsets`, returning
/// `(cat_bitset_offset, cat_bitset_words)` for [`arborsum_core::TreeNode::categorical_split`].
///
/// # Complement-Aware Bit-Identical Routing (`M7-Trap-FOR-07`)
/// - When `default_left == false`: initializes words to `0` (Right) and sets bit
///   `bin_to_category[b]` to `1` (Left) for every non-missing bin `b` with `is_left(b)`.
/// - When `default_left == true`: initializes words to `u64::MAX` (Left) and clears bit
///   `bin_to_category[b]` to `0` (Right) for every non-missing bin `b` with `!is_left(b)`.
///
/// Guarantees `0`-ULP routing parity between quantized training/OOB evaluation and raw-float
/// `FlatTree` inference across mapped, inactive, rare-folded, unseen, negative, and `NaN` inputs.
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

/// Prepared regression targets & weights in canonicalized `f64` plus precision-matched `GradHess*`.
pub(crate) struct PreparedRegressionData {
    pub y_bar_0: f64,
    pub base_gh: PreparedGradHess,
    pub targets_f64: Vec<f64>,
    pub weights_f64: Option<Vec<f64>>,
}

/// Validates regression targets and optional sample weights (`f32` or `f64`), computes the exact
/// shift-invariant `f64` global weighted target mean $\bar{y}_0$, and packs centered
/// `(w_i * (y_i - y_bar_0), w_i)` into [`PreparedGradHess`] (`F32` or `F64`).
pub(crate) fn prepare_regression_targets(
    targets: FloatSlice<'_>,
    sample_weight: Option<FloatSlice<'_>>,
    n_rows: usize,
    precision: GradHessPrecision,
    block_size: usize,
    pool: &ThreadPool,
) -> Result<PreparedRegressionData> {
    validate_l2_targets_slice(targets, n_rows)?;
    if let Some(w) = sample_weight {
        validate_weights_slice(w, n_rows)?;
    }

    let y_bar_0 = weighted_mean_f64_deterministic(targets, sample_weight, block_size, pool)?;
    if !y_bar_0.is_finite() {
        return Err(ArborError::InvalidData {
            context: "prepare_regression_targets",
            reason: format!("global weighted target mean is non-finite ({y_bar_0})"),
        });
    }

    let mut targets_f64 = Vec::with_capacity(n_rows);
    for y in targets.iter_f64() {
        targets_f64.push(canonicalize_f64(y));
    }

    let weights_f64 = sample_weight.map(|ws| {
        let mut out = Vec::with_capacity(n_rows);
        for w in ws.iter_f64() {
            out.push(canonicalize_f64(w));
        }
        out
    });

    let base_gh = match precision {
        GradHessPrecision::F32 => {
            let mut gh = Vec::with_capacity(n_rows);
            match weights_f64.as_deref() {
                Some(w) => {
                    for (idx, (&yi, &wi)) in targets_f64.iter().zip(w.iter()).enumerate() {
                        let wf32 = wi as f32;
                        if !wf32.is_finite() {
                            return Err(ArborError::InvalidFloat {
                                context: "prepare_regression_targets",
                                index: idx,
                                value: wi,
                            });
                        }
                        let g64 = wi * (yi - y_bar_0);
                        let g32 = g64 as f32;
                        if !g32.is_finite() {
                            return Err(ArborError::InvalidFloat {
                                context: "prepare_regression_targets",
                                index: idx,
                                value: g64,
                            });
                        }
                        gh.push(GradHess::new(g32, wf32));
                    }
                }
                None => {
                    for (idx, &yi) in targets_f64.iter().enumerate() {
                        let g64 = yi - y_bar_0;
                        let g32 = g64 as f32;
                        if !g32.is_finite() {
                            return Err(ArborError::InvalidFloat {
                                context: "prepare_regression_targets",
                                index: idx,
                                value: g64,
                            });
                        }
                        gh.push(GradHess::new(g32, 1.0_f32));
                    }
                }
            }
            PreparedGradHess::F32(gh)
        }
        GradHessPrecision::F64 => {
            let mut gh = Vec::with_capacity(n_rows);
            match weights_f64.as_deref() {
                Some(w) => {
                    for (idx, (&yi, &wi)) in targets_f64.iter().zip(w.iter()).enumerate() {
                        let g64 = wi * (yi - y_bar_0);
                        if !g64.is_finite() {
                            return Err(ArborError::InvalidFloat {
                                context: "prepare_regression_targets",
                                index: idx,
                                value: g64,
                            });
                        }
                        gh.push(GradHessF64::new(g64, wi));
                    }
                }
                None => {
                    for (idx, &yi) in targets_f64.iter().enumerate() {
                        let g64 = yi - y_bar_0;
                        if !g64.is_finite() {
                            return Err(ArborError::InvalidFloat {
                                context: "prepare_regression_targets",
                                index: idx,
                                value: g64,
                            });
                        }
                        gh.push(GradHessF64::new(g64, 1.0_f64));
                    }
                }
            }
            PreparedGradHess::F64(gh)
        }
    };

    Ok(PreparedRegressionData {
        y_bar_0,
        base_gh,
        targets_f64,
        weights_f64,
    })
}

/// Prepared classification targets & weights (hard integer `0..K`, single-class binary folds, or
/// opt-in soft `[0.0, 1.0]` binary targets).
pub(crate) struct PreparedClassificationData {
    pub num_classes: usize,
    pub labels: Vec<u16>,
    pub targets_f64: Vec<f64>,
    pub binary_gh: Option<PreparedGradHess>,
    pub weights_f64: Option<Vec<f64>>,
}

/// Validates classification targets (`f32` or `f64`) and optional sample weights, returning
/// prepared labels, canonicalized `targets_f64`, optional binary [`PreparedGradHess`], and
/// canonicalized `f64` weights.
pub(crate) fn prepare_classification_targets(
    targets: FloatSlice<'_>,
    sample_weight: Option<FloatSlice<'_>>,
    n_rows: usize,
    precision: GradHessPrecision,
    soft_binary_targets: bool,
) -> Result<PreparedClassificationData> {
    const CTX: &str = "prepare_classification_targets";
    if n_rows == 0 {
        return Err(ArborError::InvalidData {
            context: CTX,
            reason: "n_rows must be >= 1, got 0".to_string(),
        });
    }
    if targets.len() != n_rows {
        return Err(ArborError::ShapeMismatch {
            context: "targets",
            expected: n_rows,
            actual: targets.len(),
        });
    }
    if let Some(w) = sample_weight {
        validate_weights_slice(w, n_rows)?;
    }

    let weights_f64 = sample_weight.map(|ws| {
        let mut out = Vec::with_capacity(n_rows);
        for w in ws.iter_f64() {
            out.push(canonicalize_f64(w));
        }
        out
    });

    let mut labels = Vec::with_capacity(n_rows);
    let mut targets_f64 = Vec::with_capacity(n_rows);

    let num_classes = if soft_binary_targets {
        for (idx, y) in targets.iter_f64().enumerate() {
            if !y.is_finite() {
                return Err(ArborError::InvalidFloat {
                    context: "targets",
                    index: idx,
                    value: y,
                });
            }
            let yf = canonicalize_f64(y);
            if !(0.0..=1.0).contains(&yf) {
                return Err(ArborError::InvalidData {
                    context: "targets",
                    reason: format!(
                        "soft binary target at index {idx} must be in [0.0, 1.0], got {yf}"
                    ),
                });
            }
            targets_f64.push(yf);
            labels.push(u16::from(yf >= 0.5));
        }
        2usize
    } else {
        let mut max_class: u16 = 0;
        for (idx, y) in targets.iter_f64().enumerate() {
            if !y.is_finite() {
                return Err(ArborError::InvalidFloat {
                    context: "targets",
                    index: idx,
                    value: y,
                });
            }
            let yf = canonicalize_f64(y);
            if yf < 0.0 || yf.fract() != 0.0 || yf >= (MAX_FOREST_CLASSES as f64) {
                return Err(ArborError::InvalidData {
                    context: "targets",
                    reason: format!(
                        "classification target at index {idx} must be an integer in 0..{MAX_FOREST_CLASSES}, got {yf}"
                    ),
                });
            }
            let cls = yf as u16;
            if cls > max_class {
                max_class = cls;
            }
            targets_f64.push(yf);
            labels.push(cls);
        }
        // Single-class all-zero fold maps cleanly to binary K = 2 (`p_1 = 0.0`, symmetric with all-1).
        (usize::from(max_class) + 1).max(2)
    };

    if !(2..=MAX_FOREST_CLASSES).contains(&num_classes) {
        return Err(ArborError::InvalidData {
            context: "targets",
            reason: format!(
                "classification requires between 2 and {MAX_FOREST_CLASSES} classes, inferred {num_classes}"
            ),
        });
    }

    let binary_gh = if num_classes == 2 {
        match precision {
            GradHessPrecision::F32 => {
                let mut gh = Vec::with_capacity(n_rows);
                match weights_f64.as_deref() {
                    Some(w) => {
                        for (idx, (&yi, &wi)) in targets_f64.iter().zip(w.iter()).enumerate() {
                            let wf32 = wi as f32;
                            if !wf32.is_finite() {
                                return Err(ArborError::InvalidFloat {
                                    context: "prepare_classification_targets",
                                    index: idx,
                                    value: wi,
                                });
                            }
                            let g64 = wi * yi;
                            let g32 = g64 as f32;
                            if !g32.is_finite() {
                                return Err(ArborError::InvalidFloat {
                                    context: "prepare_classification_targets",
                                    index: idx,
                                    value: g64,
                                });
                            }
                            gh.push(GradHess::new(g32, wf32));
                        }
                    }
                    None => {
                        for &yi in &targets_f64 {
                            gh.push(GradHess::new(yi as f32, 1.0_f32));
                        }
                    }
                }
                Some(PreparedGradHess::F32(gh))
            }
            GradHessPrecision::F64 => {
                let mut gh = Vec::with_capacity(n_rows);
                match weights_f64.as_deref() {
                    Some(w) => {
                        for (&yi, &wi) in targets_f64.iter().zip(w.iter()) {
                            gh.push(GradHessF64::new(wi * yi, wi));
                        }
                    }
                    None => {
                        for &yi in &targets_f64 {
                            gh.push(GradHessF64::new(yi, 1.0_f64));
                        }
                    }
                }
                Some(PreparedGradHess::F64(gh))
            }
        }
    } else {
        None
    };

    Ok(PreparedClassificationData {
        num_classes,
        labels,
        targets_f64,
        binary_gh,
        weights_f64,
    })
}

/// Cancellation-free factored MSE impurity decrease:
/// $\Delta I_{\text{MSE}}(P \to L, R) = \frac{W_L W_R}{W_{\text{root}} W_P}(\mu_L - \mu_R)^2 \ge 0.0$.
#[inline]
pub fn mse_split_gain(s_l: f64, w_l: f64, s_r: f64, w_r: f64, w_p: f64, inv_w_root: f64) -> f64 {
    if w_l <= 0.0 || w_r <= 0.0 || w_p <= 0.0 {
        return 0.0;
    }
    let mu_l = s_l / w_l;
    let mu_r = s_r / w_r;
    let diff = mu_l - mu_r;
    (((w_l * w_r) / w_p) * (diff * diff) * inv_w_root).max(0.0)
}

/// Cancellation-free binary ($K = 2$) Gini impurity decrease:
/// $\Delta I_{\text{Gini}}(P \to L, R) = 2 \frac{W_L W_R}{W_{\text{root}} W_P}(p_{L, 1} - p_{R, 1})^2 \ge 0.0$.
#[inline]
pub fn binary_gini_split_gain(
    w1_l: f64,
    w_l: f64,
    w1_r: f64,
    w_r: f64,
    w_p: f64,
    inv_w_root: f64,
) -> f64 {
    if w_l <= 0.0 || w_r <= 0.0 || w_p <= 0.0 {
        return 0.0;
    }
    let p1_l = (w1_l / w_l).clamp(0.0, 1.0);
    let p1_r = (w1_r / w_r).clamp(0.0, 1.0);
    let diff = p1_l - p1_r;
    (2.0 * ((w_l * w_r) / w_p) * (diff * diff) * inv_w_root).max(0.0)
}

/// Cancellation-free weighted binary base-2 entropy $E(W_U) = -\sum_{c \in \{0,1\}} W_{U,c} \log_2(W_{U,c} / W_U) \ge 0$.
#[inline]
pub fn binary_weighted_entropy(w1: f64, w_total: f64) -> f64 {
    if w_total <= 0.0 {
        return 0.0;
    }
    let c1 = w1.clamp(0.0, w_total);
    let c0 = (w_total - c1).max(0.0);
    let mut e = 0.0_f64;
    if c0 > 0.0 && c0 < w_total {
        e -= c0 * (c0 / w_total).log2();
    }
    if c1 > 0.0 && c1 < w_total {
        e -= c1 * (c1 / w_total).log2();
    }
    e.max(0.0)
}

/// Base-2 binary entropy weighted impurity decrease.
#[inline]
pub fn binary_entropy_split_gain(
    parent_entropy: f64,
    w1_l: f64,
    w_l: f64,
    w1_r: f64,
    w_r: f64,
    inv_w_root: f64,
) -> f64 {
    if w_l <= 0.0 || w_r <= 0.0 {
        return 0.0;
    }
    let e_l = binary_weighted_entropy(w1_l, w_l);
    let e_r = binary_weighted_entropy(w1_r, w_r);
    ((parent_entropy - e_l - e_r) * inv_w_root).max(0.0)
}

/// Cancellation-free weighted binary natural-log entropy (nats):
/// $E_{\ln}(W_U) = -\sum_{c \in \{0,1\}} W_{U,c} \ln(W_{U,c} / W_U) \ge 0$.
#[inline]
pub fn binary_weighted_entropy_ln(w1: f64, w_total: f64) -> f64 {
    if w_total <= 0.0 {
        return 0.0;
    }
    let c1 = w1.clamp(0.0, w_total);
    let c0 = (w_total - c1).max(0.0);
    let mut e = 0.0_f64;
    if c0 > 0.0 && c0 < w_total {
        e -= c0 * (c0 / w_total).ln();
    }
    if c1 > 0.0 && c1 < w_total {
        e -= c1 * (c1 / w_total).ln();
    }
    e.max(0.0)
}

/// Natural-log binary entropy weighted impurity decrease (nats).
#[inline]
pub fn binary_entropy_ln_split_gain(
    parent_entropy: f64,
    w1_l: f64,
    w_l: f64,
    w1_r: f64,
    w_r: f64,
    inv_w_root: f64,
) -> f64 {
    if w_l <= 0.0 || w_r <= 0.0 {
        return 0.0;
    }
    let e_l = binary_weighted_entropy_ln(w1_l, w_l);
    let e_r = binary_weighted_entropy_ln(w1_r, w_r);
    ((parent_entropy - e_l - e_r) * inv_w_root).max(0.0)
}

/// Cancellation-free multiclass ($K \ge 2$) Gini impurity decrease:
/// $\Delta I_{\text{Gini}}(P \to L, R) = \frac{W_L W_R}{W_{\text{root}} W_P} \sum_{c=0}^{K-1}(p_{L,c} - p_{R,c})^2 \ge 0.0$.
#[inline]
pub fn multiclass_gini_split_gain(
    left_w: &[f64],
    w_l: f64,
    right_w: &[f64],
    w_r: f64,
    w_p: f64,
    inv_w_root: f64,
) -> f64 {
    if w_l <= 0.0 || w_r <= 0.0 || w_p <= 0.0 {
        return 0.0;
    }
    if w_l >= 1.0e-250 && w_r >= 1.0e-250 && w_p <= 1.0e250 && inv_w_root.is_finite() {
        let inv_wl = 1.0 / w_l;
        let inv_wr = 1.0 / w_r;
        let mut sum_sq_diff = 0.0_f64;
        for (&lw, &rw) in left_w.iter().zip(right_w.iter()) {
            let d = lw.max(0.0) * inv_wl - rw.max(0.0) * inv_wr;
            sum_sq_diff += d * d;
        }
        (((w_l / w_p) * (w_r * inv_w_root)) * sum_sq_diff).max(0.0)
    } else {
        let mut sum_sq_diff = 0.0_f64;
        for (&lw, &rw) in left_w.iter().zip(right_w.iter()) {
            let d = (lw.max(0.0) / w_l) - (rw.max(0.0) / w_r);
            sum_sq_diff += d * d;
        }
        let scale = if inv_w_root.is_finite() {
            (w_l / w_p) * (w_r * inv_w_root)
        } else {
            (w_l / w_p) * (w_r / w_p)
        };
        (scale * sum_sq_diff).max(0.0)
    }
}

/// Unweighted multiclass natural-log Shannon entropy $H_{\ln}(W_U) = -\sum_c p_c \ln(p_c) \ge 0$
/// matching L0 `forest_hist` (`ln_f64`, subnormal-safe `0`-ULP).
#[inline]
fn multiclass_unweighted_entropy_ln(class_w: &[f64], w_total: f64) -> f64 {
    if w_total <= 0.0 || !w_total.is_finite() {
        return 0.0;
    }
    let use_inv = w_total >= 1.0e-250;
    let inv_w = if use_inv { 1.0 / w_total } else { 0.0 };
    let mut h_ln = 0.0_f64;
    for &wc in class_w {
        let p = if use_inv { wc * inv_w } else { wc / w_total };
        if wc > 0.0 && wc < w_total && p > 0.0 && p < 1.0 {
            h_ln -= p * ln_f64(p);
        }
    }
    h_ln.max(0.0)
}

/// Cancellation-free weighted multiclass base-2 Shannon entropy:
/// $E(W_U) = -\sum_{c: W_{U,c} > 0} W_{U,c} \log_2(W_{U,c} / W_U) \ge 0.0$.
#[inline]
pub fn multiclass_weighted_entropy(class_w: &[f64], w_total: f64) -> f64 {
    if w_total <= 0.0 || !w_total.is_finite() {
        return 0.0;
    }
    let imp = multiclass_unweighted_entropy_ln(class_w, w_total) * core::f64::consts::LOG2_E;
    (w_total * imp).max(0.0)
}

/// Base-2 multiclass Shannon entropy weighted impurity decrease.
#[inline]
pub fn multiclass_entropy_split_gain(
    parent_entropy: f64,
    left_w: &[f64],
    w_l: f64,
    right_w: &[f64],
    w_r: f64,
    inv_w_root: f64,
) -> f64 {
    if w_l <= 0.0 || w_r <= 0.0 {
        return 0.0;
    }
    let e_l = multiclass_weighted_entropy(left_w, w_l);
    let e_r = multiclass_weighted_entropy(right_w, w_r);
    ((parent_entropy - (e_l + e_r)) * inv_w_root).max(0.0)
}

/// Cancellation-free weighted multiclass natural-log Shannon entropy (nats):
/// $E_{\ln}(W_U) = -\sum_{c: W_{U,c} > 0} W_{U,c} \ln(W_{U,c} / W_U) \ge 0.0$.
#[inline]
pub fn multiclass_weighted_entropy_ln(class_w: &[f64], w_total: f64) -> f64 {
    if w_total <= 0.0 || !w_total.is_finite() {
        return 0.0;
    }
    let imp = multiclass_unweighted_entropy_ln(class_w, w_total);
    (w_total * imp).max(0.0)
}

/// Natural-log multiclass Shannon entropy weighted impurity decrease (nats).
#[inline]
pub fn multiclass_entropy_ln_split_gain(
    parent_entropy: f64,
    left_w: &[f64],
    w_l: f64,
    right_w: &[f64],
    w_r: f64,
    inv_w_root: f64,
) -> f64 {
    if w_l <= 0.0 || w_r <= 0.0 {
        return 0.0;
    }
    let e_l = multiclass_weighted_entropy_ln(left_w, w_l);
    let e_r = multiclass_weighted_entropy_ln(right_w, w_r);
    ((parent_entropy - (e_l + e_r)) * inv_w_root).max(0.0)
}

/// Maximum structure sample count (`65,536`, `512 KiB` `f64` table) for precomputing exact integer
/// `n * ln(n)` lookup tables in unweighted exact classification contexts.
pub(crate) const MAX_EXACT_INT_XLNX_LEN: usize = 65_536;

/// Precomputes `table[0..=max_n]` with `table[n] = (n as f64) * (n as f64).ln()` for `n >= 2`
/// and `table[0] = table[1] = 0.0`.
pub(crate) fn build_unit_xlnx_table(max_n: usize) -> Vec<f64> {
    let mut table = vec![0.0_f64; max_n + 1];
    for (n, slot) in table.iter_mut().enumerate().skip(2) {
        let nf = n as f64;
        *slot = nf * nf.ln();
    }
    table
}

/// Returns exact IEEE-754 power-of-2 `(scale, inv_scale)` (`scale = 2^{-(e + 2)}`,
/// `inv_scale = 2^{e + 2}`, `scale * inv_scale == 1.0`) for `w in [1e-250, 1e250]` such that
/// `w * scale in [0.25, 0.5)` with zero significand rounding.
///
/// Keeping `w * scale < 0.5` guarantees that every child weight `w_u * scale` and per-class weight
/// `w_{u, c} * scale` stays strictly below `1.0` (even under row- vs sorted-order floating-point
/// summation drift), so `-(x * ln(x)) >= 0.0` is strictly non-negative without cancellation across `1.0`.
#[inline(always)]
pub(crate) fn pow2_norm_scale(w: f64) -> Option<(f64, f64)> {
    if !(1e-250..=1e250).contains(&w) {
        return None;
    }
    let biased_exp = ((w.to_bits() >> 52) & 0x7ff) as i32;
    let e = biased_exp - 1023;
    let scale_bits = ((1021 - e) as u64) << 52;
    let inv_scale_bits = ((1025 + e) as u64) << 52;
    Some((f64::from_bits(scale_bits), f64::from_bits(inv_scale_bits)))
}

/// Evaluates `-x * ln(x) >= 0.0` for power-of-2 normalized weight `x in [0.0, 1.0)`.
#[inline(always)]
pub(crate) fn neg_x_ln_x_unit(x: f64) -> f64 {
    if x > 0.0 {
        (-(x * x.ln())).max(0.0)
    } else {
        0.0
    }
}

/// Conservative IEEE-754 absolute error upper bound on unscaled integer-table child entropy
/// `(n_L * ln(n_L) + n_R * ln(n_R)) - sum_c (n_{L,c} * ln(n_{L,c}) + n_{R,c} * ln(n_{R,c}))`
/// relative to exact `E_ln(L) + E_ln(R)` (or `LN_2 * (E_2(L) + E_2(R))`).
#[inline(always)]
pub(crate) fn entropy_int_table_err_bound(
    num_classes: usize,
    max_tot_xlnx: f64,
    parent_ent_ln: f64,
    parent_n: u32,
) -> f64 {
    let factor = 16.0 * ((4 * num_classes + 16) as f64) * f64::EPSILON;
    factor * (max_tot_xlnx + parent_ent_ln + f64::from(parent_n) + 1.0) + 1e-290
}

/// Conservative IEEE-754 absolute error upper bound on power-of-2 normalized (`w * scale < 0.55`)
/// child entropy `(S_L - B_L) + (S_R - B_R)` relative to `scale * (E_ln(L) + E_ln(R))`.
///
/// Since `0 <= -u * ln(u) <= e^{-1} < 0.37` for all `u in [0, 1]`, `S_L + S_R < 0.74 * K` holds
/// uniformly across all weight distributions (including `2^40` near-pure weight ratios and subnormals).
#[inline(always)]
pub(crate) fn entropy_scaled_err_bound(num_classes: usize) -> f64 {
    32.0 * ((4 * num_classes + 16) as f64) * (num_classes as f64) * f64::EPSILON + 1e-290
}

/// Proven Pearson $\chi^2$ / KL upper-bound prefactor for division-free binary (`K = 2`)
/// `Entropy` and `EntropyLn` split pre-filtering:
///
/// By $\ln(u) \le u - 1$ for all $u > 0$, for any binary partition $P = L \sqcup R$ with
/// $W_L + W_R = W_P$ and $w_{1,L} + w_{1,R} = S_P$:
/// $$E_{\ln}(P) - E_{\ln}(L) - E_{\ln}(R) \le \frac{W_P}{S_P (W_P - S_P)} \frac{(w_{1,L} W_R - w_{1,R} W_L)^2}{W_L W_R}.$$
///
/// Returns `0.0` (disabling the fast pre-filter) when extreme class imbalance (`> 1e12` scale)
/// or non-finite intermediates occur.
#[inline(always)]
pub(crate) fn binary_entropy_chi2_filter_scale(
    criterion: ClassificationCriterion,
    sum_grad: f64,
    sum_hess: f64,
) -> f64 {
    let s1 = sum_grad;
    let s0 = sum_hess - sum_grad;
    if s1 <= 0.0 || s0 <= 0.0 || sum_hess <= 0.0 {
        return 0.0;
    }
    let denom = s1 * s0;
    if denom <= 0.0 || !denom.is_finite() {
        return 0.0;
    }
    let base = (sum_hess * sum_hess) / denom;
    let scaled = match criterion {
        ClassificationCriterion::EntropyLn => base,
        ClassificationCriterion::Entropy => base * core::f64::consts::LOG2_E,
        ClassificationCriterion::Gini => 2.0,
    };
    if scaled.is_finite() && scaled <= 1e12 {
        scaled * (1.0 + 1e-11)
    } else {
        0.0
    }
}

/// Evaluates per-node classification impurity $I(u) \ge 0.0$ for binary ($K = 2$) nodes.
#[inline]
pub(crate) fn binary_node_impurity(
    criterion: ClassificationCriterion,
    w1: f64,
    w_total: f64,
) -> f64 {
    if w_total <= 0.0 {
        return 0.0;
    }
    let imp = match criterion {
        ClassificationCriterion::Gini => {
            let p1 = (w1 / w_total).clamp(0.0, 1.0);
            2.0 * p1 * (1.0 - p1)
        }
        ClassificationCriterion::Entropy => binary_weighted_entropy(w1, w_total) / w_total,
        ClassificationCriterion::EntropyLn => binary_weighted_entropy_ln(w1, w_total) / w_total,
    };
    canonicalize_f64(imp.max(0.0))
}

/// Evaluates per-node classification impurity $I(u) \ge 0.0$ for multiclass ($K \ge 3$) nodes.
#[inline]
pub(crate) fn multiclass_node_impurity(
    criterion: ClassificationCriterion,
    class_w: &[f64],
    w_total: f64,
) -> f64 {
    if w_total <= 0.0 || !w_total.is_finite() {
        return 0.0;
    }
    let imp = match criterion {
        ClassificationCriterion::Gini => {
            let use_inv = w_total >= 1.0e-250;
            let inv_w = if use_inv { 1.0 / w_total } else { 0.0 };
            let mut sum_sq = 0.0_f64;
            for &wc in class_w {
                let p = if use_inv {
                    (wc * inv_w).clamp(0.0, 1.0)
                } else {
                    (wc / w_total).clamp(0.0, 1.0)
                };
                sum_sq += p * p;
            }
            (1.0 - sum_sq).max(0.0)
        }
        ClassificationCriterion::Entropy => {
            multiclass_unweighted_entropy_ln(class_w, w_total) * core::f64::consts::LOG2_E
        }
        ClassificationCriterion::EntropyLn => multiclass_unweighted_entropy_ln(class_w, w_total),
    };
    canonicalize_f64(imp.max(0.0))
}

#[inline]
#[allow(clippy::too_many_arguments)]
pub(crate) fn eval_scalar_gain(
    task: ForestTask,
    parent_entropy: f64,
    s_l: f64,
    w_l: f64,
    s_r: f64,
    w_r: f64,
    w_p: f64,
    inv_w_root: f64,
) -> f64 {
    match task {
        ForestTask::Regression => mse_split_gain(s_l, w_l, s_r, w_r, w_p, inv_w_root),
        ForestTask::BinaryClassification(ClassificationCriterion::Gini) => {
            binary_gini_split_gain(s_l, w_l, s_r, w_r, w_p, inv_w_root)
        }
        ForestTask::BinaryClassification(ClassificationCriterion::Entropy) => {
            binary_entropy_split_gain(parent_entropy, s_l, w_l, s_r, w_r, inv_w_root)
        }
        ForestTask::BinaryClassification(ClassificationCriterion::EntropyLn) => {
            binary_entropy_ln_split_gain(parent_entropy, s_l, w_l, s_r, w_r, inv_w_root)
        }
        ForestTask::MulticlassClassification { .. } => 0.0,
    }
}

#[inline]
#[allow(clippy::too_many_arguments)]
pub(crate) fn eval_multiclass_gain(
    criterion: ClassificationCriterion,
    parent_entropy: f64,
    left_w: &[f64],
    w_l: f64,
    right_w: &[f64],
    w_r: f64,
    w_p: f64,
    inv_w_root: f64,
) -> f64 {
    match criterion {
        ClassificationCriterion::Gini => {
            multiclass_gini_split_gain(left_w, w_l, right_w, w_r, w_p, inv_w_root)
        }
        ClassificationCriterion::Entropy => {
            multiclass_entropy_split_gain(parent_entropy, left_w, w_l, right_w, w_r, inv_w_root)
        }
        ClassificationCriterion::EntropyLn => {
            multiclass_entropy_ln_split_gain(parent_entropy, left_w, w_l, right_w, w_r, inv_w_root)
        }
    }
}

/// Returns `true` if `counts[..num_bins]` has at least 2 non-empty bins (i.e. feature is
/// non-constant on the current node).
#[inline]
pub(crate) fn is_feature_non_constant(counts: &[u32], num_bins: usize) -> bool {
    let mut non_empty = 0u32;
    for &c in &counts[..num_bins] {
        if c > 0 {
            non_empty += 1;
            if non_empty >= 2 {
                return true;
            }
        }
    }
    false
}

/// Evaluates candidate splits for a single feature on Regression or Binary Classification ($K=2$),
/// returning `true` if the feature was non-constant at this node.
#[allow(clippy::too_many_arguments)]
pub(crate) fn evaluate_scalar_feature(
    feature: u32,
    meta: &FeatureColumnMeta,
    hist: &[HistBin],
    counts: &[u32],
    parent: ScalarNodeStats,
    task: ForestTask,
    params: &SplitEvalParams,
    rng: &mut Xoshiro256PlusPlus,
    scratch: &mut SplitEvalScratch,
) -> bool {
    let nb = usize::from(meta.num_bins);
    if nb < 2 || !is_feature_non_constant(counts, nb) {
        return false;
    }

    let parent_entropy = match task {
        ForestTask::BinaryClassification(ClassificationCriterion::Entropy) => {
            binary_weighted_entropy(parent.sum_grad, parent.sum_hess)
        }
        ForestTask::BinaryClassification(ClassificationCriterion::EntropyLn) => {
            binary_weighted_entropy_ln(parent.sum_grad, parent.sum_hess)
        }
        _ => 0.0,
    };

    match meta.kind {
        FeatureKind::Numerical => {
            evaluate_scalar_numerical(
                feature,
                meta,
                hist,
                counts,
                parent,
                parent_entropy,
                task,
                params,
                rng,
                scratch,
            );
        }
        FeatureKind::Categorical { .. } => {
            evaluate_scalar_categorical(
                feature,
                meta,
                hist,
                counts,
                parent,
                parent_entropy,
                task,
                params,
                rng,
                scratch,
            );
        }
    }
    true
}

#[allow(clippy::too_many_arguments)]
fn evaluate_scalar_numerical(
    feature: u32,
    meta: &FeatureColumnMeta,
    hist: &[HistBin],
    counts: &[u32],
    parent: ScalarNodeStats,
    parent_entropy: f64,
    task: ForestTask,
    params: &SplitEvalParams,
    rng: &mut Xoshiro256PlusPlus,
    scratch: &mut SplitEvalScratch,
) {
    let k_fin = usize::from(meta.num_non_missing_bins());
    if k_fin == 0 {
        return;
    }
    let (miss_g, miss_w, miss_n) = match meta.missing_bin {
        Some(mb) => {
            let i = usize::from(mb);
            (hist[i].sum_grad, hist[i].sum_hess, counts[i])
        }
        None => (0.0, 0.0, 0u32),
    };
    let fin_g = parent.sum_grad - miss_g;
    let fin_w = (parent.sum_hess - miss_w).max(0.0);
    let fin_n = parent.count.saturating_sub(miss_n);

    match params.cut_selection {
        CutSelection::Best => {
            let mut pref_g = 0.0_f64;
            let mut pref_w = 0.0_f64;
            let mut pref_n = 0u32;

            for b in 0..k_fin.saturating_sub(1) {
                pref_g += hist[b].sum_grad;
                pref_w += hist[b].sum_hess;
                pref_n += counts[b];

                let suf_n = fin_n.saturating_sub(pref_n);
                if pref_n == 0 || suf_n == 0 {
                    continue;
                }
                let suf_g = fin_g - pref_g;
                let suf_w = (fin_w - pref_w).max(0.0);

                if miss_n > 0 {
                    // Direction 1: default_left = true (L = pref + miss, R = suf)
                    let l_n = pref_n + miss_n;
                    if l_n >= params.min_samples_leaf && suf_n >= params.min_samples_leaf {
                        let wl = pref_w + miss_w;
                        let gain = eval_scalar_gain(
                            task,
                            parent_entropy,
                            pref_g + miss_g,
                            wl,
                            suf_g,
                            suf_w,
                            parent.sum_hess,
                            params.inv_w_root,
                        );
                        scratch.try_accept_numerical(
                            SplitCandidate {
                                feature,
                                gain,
                                is_categorical: false,
                                threshold_bin: b as u16,
                                default_left: true,
                                missing_bin: meta.missing_bin,
                                cat_words: 0,
                            },
                            wl,
                            suf_w,
                            params,
                        );
                    }
                    // Direction 2: default_left = false (L = pref, R = suf + miss)
                    let r_n = suf_n + miss_n;
                    if pref_n >= params.min_samples_leaf && r_n >= params.min_samples_leaf {
                        let wr = suf_w + miss_w;
                        let gain = eval_scalar_gain(
                            task,
                            parent_entropy,
                            pref_g,
                            pref_w,
                            suf_g + miss_g,
                            wr,
                            parent.sum_hess,
                            params.inv_w_root,
                        );
                        scratch.try_accept_numerical(
                            SplitCandidate {
                                feature,
                                gain,
                                is_categorical: false,
                                threshold_bin: b as u16,
                                default_left: false,
                                missing_bin: meta.missing_bin,
                                cat_words: 0,
                            },
                            pref_w,
                            wr,
                            params,
                        );
                    }
                } else if pref_n >= params.min_samples_leaf && suf_n >= params.min_samples_leaf {
                    let gain = eval_scalar_gain(
                        task,
                        parent_entropy,
                        pref_g,
                        pref_w,
                        suf_g,
                        suf_w,
                        parent.sum_hess,
                        params.inv_w_root,
                    );
                    scratch.try_accept_numerical(
                        SplitCandidate {
                            feature,
                            gain,
                            is_categorical: false,
                            threshold_bin: b as u16,
                            default_left: pref_n >= suf_n,
                            missing_bin: meta.missing_bin,
                            cat_words: 0,
                        },
                        pref_w,
                        suf_w,
                        params,
                    );
                }
            }

            // Pure missing-isolation cut `{all finite} vs {NaN}` at `threshold_bin = k_fin - 1` (`+inf`).
            if miss_n > 0 && fin_n >= params.min_samples_leaf && miss_n >= params.min_samples_leaf {
                let gain = eval_scalar_gain(
                    task,
                    parent_entropy,
                    fin_g,
                    fin_w,
                    miss_g,
                    miss_w,
                    parent.sum_hess,
                    params.inv_w_root,
                );
                scratch.try_accept_numerical(
                    SplitCandidate {
                        feature,
                        gain,
                        is_categorical: false,
                        threshold_bin: (k_fin - 1) as u16,
                        default_left: false,
                        missing_bin: meta.missing_bin,
                        cat_words: 0,
                    },
                    fin_w,
                    miss_w,
                    params,
                );
            }
        }
        CutSelection::ExtraRandom { n_random_splits } => {
            let mut b_min = usize::MAX;
            let mut b_max = 0usize;
            for (b, &cnt) in counts[..k_fin].iter().enumerate() {
                if cnt > 0 {
                    if b_min == usize::MAX {
                        b_min = b;
                    }
                    b_max = b;
                }
            }
            if b_min == usize::MAX {
                return;
            }
            if b_min == b_max {
                // Only `{all finite} vs {NaN}` is possible when `miss_n > 0`.
                if miss_n > 0
                    && fin_n >= params.min_samples_leaf
                    && miss_n >= params.min_samples_leaf
                {
                    let gain = eval_scalar_gain(
                        task,
                        parent_entropy,
                        fin_g,
                        fin_w,
                        miss_g,
                        miss_w,
                        parent.sum_hess,
                        params.inv_w_root,
                    );
                    scratch.try_accept_numerical(
                        SplitCandidate {
                            feature,
                            gain,
                            is_categorical: false,
                            threshold_bin: (k_fin - 1) as u16,
                            default_left: false,
                            missing_bin: meta.missing_bin,
                            cat_words: 0,
                        },
                        fin_w,
                        miss_w,
                        params,
                    );
                }
                return;
            }

            let span = b_max - b_min;
            for _ in 0..n_random_splits {
                let t_bin = b_min + rng.next_usize_below(span);
                let mut pref_g = 0.0_f64;
                let mut pref_w = 0.0_f64;
                let mut pref_n = 0u32;
                for b in b_min..=t_bin {
                    pref_g += hist[b].sum_grad;
                    pref_w += hist[b].sum_hess;
                    pref_n += counts[b];
                }
                let suf_n = fin_n.saturating_sub(pref_n);
                let suf_g = fin_g - pref_g;
                let suf_w = (fin_w - pref_w).max(0.0);

                if miss_n > 0 {
                    let l_n = pref_n + miss_n;
                    if l_n >= params.min_samples_leaf && suf_n >= params.min_samples_leaf {
                        let wl = pref_w + miss_w;
                        let gain = eval_scalar_gain(
                            task,
                            parent_entropy,
                            pref_g + miss_g,
                            wl,
                            suf_g,
                            suf_w,
                            parent.sum_hess,
                            params.inv_w_root,
                        );
                        scratch.try_accept_numerical(
                            SplitCandidate {
                                feature,
                                gain,
                                is_categorical: false,
                                threshold_bin: t_bin as u16,
                                default_left: true,
                                missing_bin: meta.missing_bin,
                                cat_words: 0,
                            },
                            wl,
                            suf_w,
                            params,
                        );
                    }
                    let r_n = suf_n + miss_n;
                    if pref_n >= params.min_samples_leaf && r_n >= params.min_samples_leaf {
                        let wr = suf_w + miss_w;
                        let gain = eval_scalar_gain(
                            task,
                            parent_entropy,
                            pref_g,
                            pref_w,
                            suf_g + miss_g,
                            wr,
                            parent.sum_hess,
                            params.inv_w_root,
                        );
                        scratch.try_accept_numerical(
                            SplitCandidate {
                                feature,
                                gain,
                                is_categorical: false,
                                threshold_bin: t_bin as u16,
                                default_left: false,
                                missing_bin: meta.missing_bin,
                                cat_words: 0,
                            },
                            pref_w,
                            wr,
                            params,
                        );
                    }
                } else if pref_n >= params.min_samples_leaf && suf_n >= params.min_samples_leaf {
                    let gain = eval_scalar_gain(
                        task,
                        parent_entropy,
                        pref_g,
                        pref_w,
                        suf_g,
                        suf_w,
                        parent.sum_hess,
                        params.inv_w_root,
                    );
                    scratch.try_accept_numerical(
                        SplitCandidate {
                            feature,
                            gain,
                            is_categorical: false,
                            threshold_bin: t_bin as u16,
                            default_left: pref_n >= suf_n,
                            missing_bin: meta.missing_bin,
                            cat_words: 0,
                        },
                        pref_w,
                        suf_w,
                        params,
                    );
                }
            }
        }
    }
}

#[allow(clippy::too_many_arguments)]
fn evaluate_scalar_categorical(
    feature: u32,
    meta: &FeatureColumnMeta,
    hist: &[HistBin],
    counts: &[u32],
    parent: ScalarNodeStats,
    parent_entropy: f64,
    task: ForestTask,
    params: &SplitEvalParams,
    rng: &mut Xoshiro256PlusPlus,
    scratch: &mut SplitEvalScratch,
) {
    let k_fin = usize::from(meta.num_non_missing_bins());
    if k_fin == 0 {
        return;
    }
    let cat_words = k_fin.div_ceil(64).max(1);
    let (miss_g, miss_w, miss_n) = match meta.missing_bin {
        Some(mb) => {
            let i = usize::from(mb);
            (hist[i].sum_grad, hist[i].sum_hess, counts[i])
        }
        None => (0.0, 0.0, 0u32),
    };
    let fin_g = parent.sum_grad - miss_g;
    let fin_w = (parent.sum_hess - miss_w).max(0.0);
    let fin_n = parent.count.saturating_sub(miss_n);

    scratch.cat_entries.clear();
    for b in 0..k_fin {
        if counts[b] > 0 {
            let h = hist[b];
            let key = if h.sum_hess > 0.0 {
                canonicalize_f64(h.sum_grad / h.sum_hess)
            } else {
                0.0
            };
            scratch
                .cat_entries
                .push(CatOrderEntry { bin: b as u16, key });
        }
    }
    let m = scratch.cat_entries.len();
    if m == 0 {
        return;
    }

    if m == 1 {
        if miss_n > 0 && fin_n >= params.min_samples_leaf && miss_n >= params.min_samples_leaf {
            let gain = eval_scalar_gain(
                task,
                parent_entropy,
                fin_g,
                fin_w,
                miss_g,
                miss_w,
                parent.sum_hess,
                params.inv_w_root,
            );
            let only_bin = scratch.cat_entries[0].bin;
            scratch.cand_cat_bitset[..cat_words].fill(0);
            set_bitset_bit(&mut scratch.cand_cat_bitset, usize::from(only_bin));
            scratch.try_accept_categorical(
                SplitCandidate {
                    feature,
                    gain,
                    is_categorical: true,
                    threshold_bin: only_bin,
                    default_left: false,
                    missing_bin: meta.missing_bin,
                    cat_words: cat_words as u16,
                },
                cat_words,
                fin_w,
                miss_w,
                params,
            );
        }
        return;
    }

    match params.cut_selection {
        CutSelection::Best => {
            // Exact Fisher / Breiman Theorem 4.5 optimal sort by `(mu_b, bin_id)`.
            scratch
                .cat_entries
                .sort_unstable_by(|a, b| match a.key.total_cmp(&b.key) {
                    Ordering::Equal => a.bin.cmp(&b.bin),
                    other => other,
                });

            scratch.cand_cat_bitset[..cat_words].fill(0);
            let mut pref_g = 0.0_f64;
            let mut pref_w = 0.0_f64;
            let mut pref_n = 0u32;
            let mut lowest_left_bin = u16::MAX;

            for i in 0..(m - 1) {
                let b = scratch.cat_entries[i].bin;
                let bi = usize::from(b);
                if b < lowest_left_bin {
                    lowest_left_bin = b;
                }
                set_bitset_bit(&mut scratch.cand_cat_bitset, bi);
                pref_g += hist[bi].sum_grad;
                pref_w += hist[bi].sum_hess;
                pref_n += counts[bi];

                let suf_n = fin_n.saturating_sub(pref_n);
                let suf_g = fin_g - pref_g;
                let suf_w = (fin_w - pref_w).max(0.0);

                if miss_n > 0 {
                    let l_n = pref_n + miss_n;
                    if l_n >= params.min_samples_leaf && suf_n >= params.min_samples_leaf {
                        let wl = pref_w + miss_w;
                        let gain = eval_scalar_gain(
                            task,
                            parent_entropy,
                            pref_g + miss_g,
                            wl,
                            suf_g,
                            suf_w,
                            parent.sum_hess,
                            params.inv_w_root,
                        );
                        scratch.try_accept_categorical(
                            SplitCandidate {
                                feature,
                                gain,
                                is_categorical: true,
                                threshold_bin: lowest_left_bin,
                                default_left: true,
                                missing_bin: meta.missing_bin,
                                cat_words: cat_words as u16,
                            },
                            cat_words,
                            wl,
                            suf_w,
                            params,
                        );
                    }
                    let r_n = suf_n + miss_n;
                    if pref_n >= params.min_samples_leaf && r_n >= params.min_samples_leaf {
                        let wr = suf_w + miss_w;
                        let gain = eval_scalar_gain(
                            task,
                            parent_entropy,
                            pref_g,
                            pref_w,
                            suf_g + miss_g,
                            wr,
                            parent.sum_hess,
                            params.inv_w_root,
                        );
                        scratch.try_accept_categorical(
                            SplitCandidate {
                                feature,
                                gain,
                                is_categorical: true,
                                threshold_bin: lowest_left_bin,
                                default_left: false,
                                missing_bin: meta.missing_bin,
                                cat_words: cat_words as u16,
                            },
                            cat_words,
                            pref_w,
                            wr,
                            params,
                        );
                    }
                } else if pref_n >= params.min_samples_leaf && suf_n >= params.min_samples_leaf {
                    let gain = eval_scalar_gain(
                        task,
                        parent_entropy,
                        pref_g,
                        pref_w,
                        suf_g,
                        suf_w,
                        parent.sum_hess,
                        params.inv_w_root,
                    );
                    scratch.try_accept_categorical(
                        SplitCandidate {
                            feature,
                            gain,
                            is_categorical: true,
                            threshold_bin: lowest_left_bin,
                            default_left: pref_n >= suf_n,
                            missing_bin: meta.missing_bin,
                            cat_words: cat_words as u16,
                        },
                        cat_words,
                        pref_w,
                        suf_w,
                        params,
                    );
                }
            }

            // `{all mapped active categories} vs {missing}`.
            if miss_n > 0 && fin_n >= params.min_samples_leaf && miss_n >= params.min_samples_leaf {
                let last_b = scratch.cat_entries[m - 1].bin;
                if last_b < lowest_left_bin {
                    lowest_left_bin = last_b;
                }
                set_bitset_bit(&mut scratch.cand_cat_bitset, usize::from(last_b));
                let gain = eval_scalar_gain(
                    task,
                    parent_entropy,
                    fin_g,
                    fin_w,
                    miss_g,
                    miss_w,
                    parent.sum_hess,
                    params.inv_w_root,
                );
                scratch.try_accept_categorical(
                    SplitCandidate {
                        feature,
                        gain,
                        is_categorical: true,
                        threshold_bin: lowest_left_bin,
                        default_left: false,
                        missing_bin: meta.missing_bin,
                        cat_words: cat_words as u16,
                    },
                    cat_words,
                    fin_w,
                    miss_w,
                    params,
                );
            }
        }
        CutSelection::ExtraRandom { n_random_splits } => {
            let mask_words = m.div_ceil(64);
            for _ in 0..n_random_splits {
                draw_uniform_proper_subset_mask(m, rng, &mut scratch.et_subset_mask[..mask_words]);
                scratch.cand_cat_bitset[..cat_words].fill(0);
                let mut l_g = 0.0_f64;
                let mut l_w = 0.0_f64;
                let mut l_n = 0u32;
                let mut lowest_left_bin = u16::MAX;

                for idx in 0..m {
                    if bitset_contains(&scratch.et_subset_mask[..mask_words], idx) {
                        let b = scratch.cat_entries[idx].bin;
                        let bi = usize::from(b);
                        if b < lowest_left_bin {
                            lowest_left_bin = b;
                        }
                        set_bitset_bit(&mut scratch.cand_cat_bitset, bi);
                        l_g += hist[bi].sum_grad;
                        l_w += hist[bi].sum_hess;
                        l_n += counts[bi];
                    }
                }
                let r_n = fin_n.saturating_sub(l_n);
                let r_g = fin_g - l_g;
                let r_w = (fin_w - l_w).max(0.0);

                if miss_n > 0 {
                    if l_n + miss_n >= params.min_samples_leaf && r_n >= params.min_samples_leaf {
                        let wl = l_w + miss_w;
                        let gain = eval_scalar_gain(
                            task,
                            parent_entropy,
                            l_g + miss_g,
                            wl,
                            r_g,
                            r_w,
                            parent.sum_hess,
                            params.inv_w_root,
                        );
                        scratch.try_accept_categorical(
                            SplitCandidate {
                                feature,
                                gain,
                                is_categorical: true,
                                threshold_bin: lowest_left_bin,
                                default_left: true,
                                missing_bin: meta.missing_bin,
                                cat_words: cat_words as u16,
                            },
                            cat_words,
                            wl,
                            r_w,
                            params,
                        );
                    }
                    if l_n >= params.min_samples_leaf && r_n + miss_n >= params.min_samples_leaf {
                        let wr = r_w + miss_w;
                        let gain = eval_scalar_gain(
                            task,
                            parent_entropy,
                            l_g,
                            l_w,
                            r_g + miss_g,
                            wr,
                            parent.sum_hess,
                            params.inv_w_root,
                        );
                        scratch.try_accept_categorical(
                            SplitCandidate {
                                feature,
                                gain,
                                is_categorical: true,
                                threshold_bin: lowest_left_bin,
                                default_left: false,
                                missing_bin: meta.missing_bin,
                                cat_words: cat_words as u16,
                            },
                            cat_words,
                            l_w,
                            wr,
                            params,
                        );
                    }
                } else if l_n >= params.min_samples_leaf && r_n >= params.min_samples_leaf {
                    let gain = eval_scalar_gain(
                        task,
                        parent_entropy,
                        l_g,
                        l_w,
                        r_g,
                        r_w,
                        parent.sum_hess,
                        params.inv_w_root,
                    );
                    scratch.try_accept_categorical(
                        SplitCandidate {
                            feature,
                            gain,
                            is_categorical: true,
                            threshold_bin: lowest_left_bin,
                            default_left: l_n >= r_n,
                            missing_bin: meta.missing_bin,
                            cat_words: cat_words as u16,
                        },
                        cat_words,
                        l_w,
                        r_w,
                        params,
                    );
                }
            }
        }
    }
}

/// Draws a uniform random non-empty proper subset mask of `0..m` (`m >= 2`) into `out_mask`.
///
/// Acceptance probability per trial is $1 - 2^{1 - m} \ge 0.5$, yielding exact uniform
/// probability $\frac{1}{2^m - 2}$ over all proper non-empty subsets with zero heap allocations.
fn draw_uniform_proper_subset_mask(m: usize, rng: &mut Xoshiro256PlusPlus, out_mask: &mut [u64]) {
    debug_assert!(m >= 2);
    let words = m.div_ceil(64);
    let tail_bits = m & 63;
    let tail_mask = if tail_bits == 0 {
        u64::MAX
    } else {
        (1u64 << tail_bits) - 1
    };

    loop {
        let mut ones = 0usize;
        for (w_idx, slot) in out_mask[..words].iter_mut().enumerate() {
            let mut word = rng.next_u64();
            if w_idx + 1 == words {
                word &= tail_mask;
            }
            *slot = word;
            ones += word.count_ones() as usize;
        }
        if ones > 0 && ones < m {
            return;
        }
    }
}

#[inline]
fn to_forest_criterion(criterion: ClassificationCriterion) -> ForestClassificationCriterion {
    match criterion {
        ClassificationCriterion::Gini => ForestClassificationCriterion::Gini,
        ClassificationCriterion::Entropy => ForestClassificationCriterion::Entropy,
        ClassificationCriterion::EntropyLn => ForestClassificationCriterion::EntropyLn,
    }
}

/// Evaluates candidate splits for a single feature on Multiclass Classification ($K \ge 3$),
/// returning `Ok(true)` if the feature was non-constant at this node.
#[allow(clippy::too_many_arguments)]
pub(crate) fn evaluate_multiclass_feature(
    feature: u32,
    meta: &FeatureColumnMeta,
    class_weights: &[f64],
    counts: &[u32],
    parent_cw: &[f64],
    parent_w: f64,
    parent_n: u32,
    criterion: ClassificationCriterion,
    params: &SplitEvalParams,
    rng: &mut Xoshiro256PlusPlus,
    scratch: &mut SplitEvalScratch,
) -> Result<bool> {
    let nb = usize::from(meta.num_bins);
    if nb < 2 || !is_feature_non_constant(counts, nb) {
        return Ok(false);
    }

    match meta.kind {
        FeatureKind::Numerical => {
            if matches!(params.cut_selection, CutSelection::Best) {
                let k_fin = usize::from(meta.num_non_missing_bins());
                if k_fin > 0 {
                    let scan = scan_forest_multiclass_numerical_split(
                        class_weights,
                        counts,
                        nb,
                        k_fin,
                        meta.missing_bin,
                        parent_cw.len(),
                        parent_cw,
                        parent_w,
                        parent_n,
                        params.w_root,
                        params.inv_w_root,
                        to_forest_criterion(criterion),
                        params.min_impurity_decrease,
                        params.min_samples_leaf,
                        params.allow_zero_gain_fallback,
                        &mut scratch.mc_scan_scratch,
                        params.kernel_backend,
                    )?;
                    if let Some(w) = scan.best {
                        scratch.try_accept_numerical(
                            SplitCandidate {
                                feature,
                                gain: w.gain,
                                is_categorical: false,
                                threshold_bin: w.threshold_bin,
                                default_left: w.default_left,
                                missing_bin: meta.missing_bin,
                                cat_words: 0,
                            },
                            w.left_weight,
                            w.right_weight,
                            params,
                        );
                    } else if let Some(fb) = scan.fallback {
                        scratch.try_accept_numerical(
                            SplitCandidate {
                                feature,
                                gain: 0.0,
                                is_categorical: false,
                                threshold_bin: fb.threshold_bin,
                                default_left: fb.default_left,
                                missing_bin: meta.missing_bin,
                                cat_words: 0,
                            },
                            fb.left_weight,
                            fb.right_weight,
                            params,
                        );
                    }
                }
                return Ok(true);
            }
            let parent_entropy = match criterion {
                ClassificationCriterion::Gini => 0.0,
                ClassificationCriterion::Entropy => {
                    multiclass_weighted_entropy(parent_cw, parent_w)
                }
                ClassificationCriterion::EntropyLn => {
                    multiclass_weighted_entropy_ln(parent_cw, parent_w)
                }
            };
            evaluate_multiclass_numerical_extra_random(
                feature,
                meta,
                class_weights,
                counts,
                parent_cw,
                parent_w,
                parent_n,
                parent_entropy,
                criterion,
                params,
                rng,
                scratch,
            );
        }
        FeatureKind::Categorical { .. } => {
            let parent_entropy = match criterion {
                ClassificationCriterion::Gini => 0.0,
                ClassificationCriterion::Entropy => {
                    multiclass_weighted_entropy(parent_cw, parent_w)
                }
                ClassificationCriterion::EntropyLn => {
                    multiclass_weighted_entropy_ln(parent_cw, parent_w)
                }
            };
            evaluate_multiclass_categorical(
                feature,
                meta,
                class_weights,
                counts,
                parent_cw,
                parent_w,
                parent_n,
                parent_entropy,
                criterion,
                params,
                rng,
                scratch,
            );
        }
    }
    Ok(true)
}

/// Adds two already-validated non-negative finite per-class weight slices into `dst`.
///
/// `mc_left_w`/`mc_right_w` and `mc_miss_w` are disjoint subsets of the finite parent class-weight
/// totals (`parent_cw[c] <= parent_w`), so elementwise `a[c] + b[c]` cannot overflow or produce
/// `NaN` and is `0`-ULP identical to `vec_add_into`. Using a direct inline slice loop avoids
/// per-candidate SIMD dispatch and `vzeroupper` overhead on short slices (`K = 3..7`) inside the
/// missing-value split hot loop while preserving non-mutating scratch semantics (no `+=`/`-=`
/// cancellation drift on `mc_left_w`/`mc_right_w`).
#[inline]
fn add_class_weights_into(dst: &mut [f64], a: &[f64], b: &[f64]) {
    debug_assert_eq!(dst.len(), a.len());
    debug_assert_eq!(dst.len(), b.len());
    for ((out, &lhs), &rhs) in dst.iter_mut().zip(a.iter()).zip(b.iter()) {
        *out = lhs + rhs;
    }
}

#[allow(clippy::too_many_arguments)]
fn eval_mc_split_with_missing_numerical(
    feature: u32,
    threshold_bin: u16,
    missing_bin: Option<u16>,
    pref_n: u32,
    suf_n: u32,
    miss_n: u32,
    pref_w: f64,
    suf_w: f64,
    miss_w: f64,
    parent_w: f64,
    parent_entropy: f64,
    criterion: ClassificationCriterion,
    params: &SplitEvalParams,
    scratch: &mut SplitEvalScratch,
) {
    if miss_n > 0 {
        // Direction 1: default_left = true (L = pref + miss, R = suf)
        if pref_n + miss_n >= params.min_samples_leaf && suf_n >= params.min_samples_leaf {
            add_class_weights_into(
                &mut scratch.mc_trial_w,
                &scratch.mc_left_w,
                &scratch.mc_miss_w,
            );
            let wl = pref_w + miss_w;
            let gain = eval_multiclass_gain(
                criterion,
                parent_entropy,
                &scratch.mc_trial_w,
                wl,
                &scratch.mc_right_w,
                suf_w,
                parent_w,
                params.inv_w_root,
            );
            scratch.try_accept_numerical(
                SplitCandidate {
                    feature,
                    gain,
                    is_categorical: false,
                    threshold_bin,
                    default_left: true,
                    missing_bin,
                    cat_words: 0,
                },
                wl,
                suf_w,
                params,
            );
        }
        // Direction 2: default_left = false (L = pref, R = suf + miss)
        if pref_n >= params.min_samples_leaf && suf_n + miss_n >= params.min_samples_leaf {
            add_class_weights_into(
                &mut scratch.mc_trial_w,
                &scratch.mc_right_w,
                &scratch.mc_miss_w,
            );
            let wr = suf_w + miss_w;
            let gain = eval_multiclass_gain(
                criterion,
                parent_entropy,
                &scratch.mc_left_w,
                pref_w,
                &scratch.mc_trial_w,
                wr,
                parent_w,
                params.inv_w_root,
            );
            scratch.try_accept_numerical(
                SplitCandidate {
                    feature,
                    gain,
                    is_categorical: false,
                    threshold_bin,
                    default_left: false,
                    missing_bin,
                    cat_words: 0,
                },
                pref_w,
                wr,
                params,
            );
        }
    } else if pref_n >= params.min_samples_leaf && suf_n >= params.min_samples_leaf {
        let gain = eval_multiclass_gain(
            criterion,
            parent_entropy,
            &scratch.mc_left_w,
            pref_w,
            &scratch.mc_right_w,
            suf_w,
            parent_w,
            params.inv_w_root,
        );
        scratch.try_accept_numerical(
            SplitCandidate {
                feature,
                gain,
                is_categorical: false,
                threshold_bin,
                default_left: pref_n >= suf_n,
                missing_bin,
                cat_words: 0,
            },
            pref_w,
            suf_w,
            params,
        );
    }
}

#[allow(clippy::too_many_arguments)]
fn eval_mc_split_with_missing_categorical(
    feature: u32,
    lowest_left_bin: u16,
    cat_words: usize,
    missing_bin: Option<u16>,
    l_n: u32,
    r_n: u32,
    miss_n: u32,
    l_w: f64,
    r_w: f64,
    miss_w: f64,
    parent_w: f64,
    parent_entropy: f64,
    criterion: ClassificationCriterion,
    params: &SplitEvalParams,
    scratch: &mut SplitEvalScratch,
) {
    if miss_n > 0 {
        if l_n + miss_n >= params.min_samples_leaf && r_n >= params.min_samples_leaf {
            add_class_weights_into(
                &mut scratch.mc_trial_w,
                &scratch.mc_left_w,
                &scratch.mc_miss_w,
            );
            let wl = l_w + miss_w;
            let gain = eval_multiclass_gain(
                criterion,
                parent_entropy,
                &scratch.mc_trial_w,
                wl,
                &scratch.mc_right_w,
                r_w,
                parent_w,
                params.inv_w_root,
            );
            scratch.try_accept_categorical(
                SplitCandidate {
                    feature,
                    gain,
                    is_categorical: true,
                    threshold_bin: lowest_left_bin,
                    default_left: true,
                    missing_bin,
                    cat_words: cat_words as u16,
                },
                cat_words,
                wl,
                r_w,
                params,
            );
        }
        if l_n >= params.min_samples_leaf && r_n + miss_n >= params.min_samples_leaf {
            add_class_weights_into(
                &mut scratch.mc_trial_w,
                &scratch.mc_right_w,
                &scratch.mc_miss_w,
            );
            let wr = r_w + miss_w;
            let gain = eval_multiclass_gain(
                criterion,
                parent_entropy,
                &scratch.mc_left_w,
                l_w,
                &scratch.mc_trial_w,
                wr,
                parent_w,
                params.inv_w_root,
            );
            scratch.try_accept_categorical(
                SplitCandidate {
                    feature,
                    gain,
                    is_categorical: true,
                    threshold_bin: lowest_left_bin,
                    default_left: false,
                    missing_bin,
                    cat_words: cat_words as u16,
                },
                cat_words,
                l_w,
                wr,
                params,
            );
        }
    } else if l_n >= params.min_samples_leaf && r_n >= params.min_samples_leaf {
        let gain = eval_multiclass_gain(
            criterion,
            parent_entropy,
            &scratch.mc_left_w,
            l_w,
            &scratch.mc_right_w,
            r_w,
            parent_w,
            params.inv_w_root,
        );
        scratch.try_accept_categorical(
            SplitCandidate {
                feature,
                gain,
                is_categorical: true,
                threshold_bin: lowest_left_bin,
                default_left: l_n >= r_n,
                missing_bin,
                cat_words: cat_words as u16,
            },
            cat_words,
            l_w,
            r_w,
            params,
        );
    }
}

#[allow(clippy::too_many_arguments)]
fn evaluate_multiclass_numerical_extra_random(
    feature: u32,
    meta: &FeatureColumnMeta,
    class_weights: &[f64],
    counts: &[u32],
    parent_cw: &[f64],
    parent_w: f64,
    parent_n: u32,
    parent_entropy: f64,
    criterion: ClassificationCriterion,
    params: &SplitEvalParams,
    rng: &mut Xoshiro256PlusPlus,
    scratch: &mut SplitEvalScratch,
) {
    let CutSelection::ExtraRandom { n_random_splits } = params.cut_selection else {
        return;
    };
    let k_fin = usize::from(meta.num_non_missing_bins());
    if k_fin == 0 {
        return;
    }
    let k = parent_cw.len();

    let mut miss_w = 0.0_f64;
    let miss_n = match meta.missing_bin {
        Some(mb) => {
            let mbi = usize::from(mb);
            let off = mbi * k;
            for c in 0..k {
                let w = class_weights[off + c];
                scratch.mc_miss_w[c] = w;
                miss_w += w;
            }
            counts[mbi]
        }
        None => {
            scratch.mc_miss_w.fill(0.0);
            0u32
        }
    };
    let fin_n = parent_n.saturating_sub(miss_n);
    let mut fin_w = 0.0_f64;
    for c in 0..k {
        let w = (parent_cw[c] - scratch.mc_miss_w[c]).max(0.0);
        scratch.mc_fin_w[c] = w;
        fin_w += w;
    }

    let mut b_min = usize::MAX;
    let mut b_max = 0usize;
    for (b, &cnt) in counts[..k_fin].iter().enumerate() {
        if cnt > 0 {
            if b_min == usize::MAX {
                b_min = b;
            }
            b_max = b;
        }
    }
    if b_min == usize::MAX {
        return;
    }
    if b_min == b_max {
        if miss_n > 0 && fin_n >= params.min_samples_leaf && miss_n >= params.min_samples_leaf {
            let gain = eval_multiclass_gain(
                criterion,
                parent_entropy,
                &scratch.mc_fin_w,
                fin_w,
                &scratch.mc_miss_w,
                miss_w,
                parent_w,
                params.inv_w_root,
            );
            scratch.try_accept_numerical(
                SplitCandidate {
                    feature,
                    gain,
                    is_categorical: false,
                    threshold_bin: (k_fin - 1) as u16,
                    default_left: false,
                    missing_bin: meta.missing_bin,
                    cat_words: 0,
                },
                fin_w,
                miss_w,
                params,
            );
        }
        return;
    }

    let span = b_max - b_min;
    for _ in 0..n_random_splits {
        let t_bin = b_min + rng.next_usize_below(span);
        scratch.mc_left_w.fill(0.0);
        let mut pref_w = 0.0_f64;
        let mut pref_n = 0u32;
        for (b, &bin_cnt) in counts.iter().enumerate().take(t_bin + 1).skip(b_min) {
            let off = b * k;
            for c in 0..k {
                let w = class_weights[off + c];
                scratch.mc_left_w[c] += w;
                pref_w += w;
            }
            pref_n += bin_cnt;
        }
        let suf_n = fin_n.saturating_sub(pref_n);
        let suf_w = (fin_w - pref_w).max(0.0);
        for c in 0..k {
            scratch.mc_right_w[c] = (scratch.mc_fin_w[c] - scratch.mc_left_w[c]).max(0.0);
        }
        eval_mc_split_with_missing_numerical(
            feature,
            t_bin as u16,
            meta.missing_bin,
            pref_n,
            suf_n,
            miss_n,
            pref_w,
            suf_w,
            miss_w,
            parent_w,
            parent_entropy,
            criterion,
            params,
            scratch,
        );
    }
}

#[allow(clippy::too_many_arguments)]
fn evaluate_multiclass_categorical(
    feature: u32,
    meta: &FeatureColumnMeta,
    class_weights: &[f64],
    counts: &[u32],
    parent_cw: &[f64],
    parent_w: f64,
    parent_n: u32,
    parent_entropy: f64,
    criterion: ClassificationCriterion,
    params: &SplitEvalParams,
    rng: &mut Xoshiro256PlusPlus,
    scratch: &mut SplitEvalScratch,
) {
    let k_fin = usize::from(meta.num_non_missing_bins());
    if k_fin == 0 {
        return;
    }
    let k = parent_cw.len();
    let cat_words = k_fin.div_ceil(64).max(1);

    let mut miss_w = 0.0_f64;
    let miss_n = match meta.missing_bin {
        Some(mb) => {
            let mbi = usize::from(mb);
            let off = mbi * k;
            for c in 0..k {
                let w = class_weights[off + c];
                scratch.mc_miss_w[c] = w;
                miss_w += w;
            }
            counts[mbi]
        }
        None => {
            scratch.mc_miss_w.fill(0.0);
            0u32
        }
    };
    let fin_n = parent_n.saturating_sub(miss_n);
    let mut fin_w = 0.0_f64;
    for c in 0..k {
        let w = (parent_cw[c] - scratch.mc_miss_w[c]).max(0.0);
        scratch.mc_fin_w[c] = w;
        fin_w += w;
    }

    scratch.active_bins.clear();
    for (b, &cnt) in counts[..k_fin].iter().enumerate() {
        if cnt > 0 {
            scratch.active_bins.push(b as u16);
        }
    }
    let m = scratch.active_bins.len();
    if m == 0 {
        return;
    }
    if m == 1 {
        if miss_n > 0 && fin_n >= params.min_samples_leaf && miss_n >= params.min_samples_leaf {
            let gain = eval_multiclass_gain(
                criterion,
                parent_entropy,
                &scratch.mc_fin_w,
                fin_w,
                &scratch.mc_miss_w,
                miss_w,
                parent_w,
                params.inv_w_root,
            );
            let only_bin = scratch.active_bins[0];
            scratch.cand_cat_bitset[..cat_words].fill(0);
            set_bitset_bit(&mut scratch.cand_cat_bitset, usize::from(only_bin));
            scratch.try_accept_categorical(
                SplitCandidate {
                    feature,
                    gain,
                    is_categorical: true,
                    threshold_bin: only_bin,
                    default_left: false,
                    missing_bin: meta.missing_bin,
                    cat_words: cat_words as u16,
                },
                cat_words,
                fin_w,
                miss_w,
                params,
            );
        }
        return;
    }

    match params.cut_selection {
        CutSelection::Best => {
            if m <= 8 {
                // Exact enumeration over all `2^(m - 1) - 1 <= 127` non-empty proper subsets
                // (fixing `active_bins[m - 1]` to Right by symmetry; both missing placements tested).
                let total_masks = 1usize << (m - 1);
                for mask in 1..total_masks {
                    scratch.cand_cat_bitset[..cat_words].fill(0);
                    scratch.mc_left_w.fill(0.0);
                    let mut l_w = 0.0_f64;
                    let mut l_n = 0u32;
                    let mut lowest_left_bin = u16::MAX;
                    for idx in 0..(m - 1) {
                        if ((mask >> idx) & 1) != 0 {
                            let b = scratch.active_bins[idx];
                            let bi = usize::from(b);
                            if b < lowest_left_bin {
                                lowest_left_bin = b;
                            }
                            set_bitset_bit(&mut scratch.cand_cat_bitset, bi);
                            let off = bi * k;
                            for c in 0..k {
                                let w = class_weights[off + c];
                                scratch.mc_left_w[c] += w;
                                l_w += w;
                            }
                            l_n += counts[bi];
                        }
                    }
                    let r_n = fin_n.saturating_sub(l_n);
                    let r_w = (fin_w - l_w).max(0.0);
                    for c in 0..k {
                        scratch.mc_right_w[c] =
                            (scratch.mc_fin_w[c] - scratch.mc_left_w[c]).max(0.0);
                    }
                    eval_mc_split_with_missing_categorical(
                        feature,
                        lowest_left_bin,
                        cat_words,
                        meta.missing_bin,
                        l_n,
                        r_n,
                        miss_n,
                        l_w,
                        r_w,
                        miss_w,
                        parent_w,
                        parent_entropy,
                        criterion,
                        params,
                        scratch,
                    );
                }
            } else {
                // 1. Evaluate all `m` one-vs-rest splits.
                for idx in 0..m {
                    let b = scratch.active_bins[idx];
                    let bi = usize::from(b);
                    scratch.cand_cat_bitset[..cat_words].fill(0);
                    set_bitset_bit(&mut scratch.cand_cat_bitset, bi);
                    let off = bi * k;
                    let mut l_w = 0.0_f64;
                    for c in 0..k {
                        let w = class_weights[off + c];
                        scratch.mc_left_w[c] = w;
                        scratch.mc_right_w[c] = (scratch.mc_fin_w[c] - w).max(0.0);
                        l_w += w;
                    }
                    let l_n = counts[bi];
                    let r_n = fin_n.saturating_sub(l_n);
                    let r_w = (fin_w - l_w).max(0.0);
                    eval_mc_split_with_missing_categorical(
                        feature,
                        b,
                        cat_words,
                        meta.missing_bin,
                        l_n,
                        r_n,
                        miss_n,
                        l_w,
                        r_w,
                        miss_w,
                        parent_w,
                        parent_entropy,
                        criterion,
                        params,
                        scratch,
                    );
                }

                // 2. Class-permutation-equivariant prefix sweeps along each class `c in 0..K`.
                for class_idx in 0..k {
                    scratch.cat_entries.clear();
                    for idx in 0..m {
                        let b = scratch.active_bins[idx];
                        let bi = usize::from(b);
                        let off = bi * k;
                        let mut wb = 0.0_f64;
                        for c in 0..k {
                            wb += class_weights[off + c];
                        }
                        let key = if wb > 0.0 {
                            canonicalize_f64(class_weights[off + class_idx] / wb)
                        } else {
                            0.0
                        };
                        scratch.cat_entries.push(CatOrderEntry { bin: b, key });
                    }
                    scratch
                        .cat_entries
                        .sort_unstable_by(|a, b| match a.key.total_cmp(&b.key) {
                            Ordering::Equal => a.bin.cmp(&b.bin),
                            other => other,
                        });

                    scratch.cand_cat_bitset[..cat_words].fill(0);
                    scratch.mc_left_w.fill(0.0);
                    let mut l_w = 0.0_f64;
                    let mut l_n = 0u32;
                    let mut lowest_left_bin = u16::MAX;
                    for i in 0..(m - 1) {
                        let b = scratch.cat_entries[i].bin;
                        let bi = usize::from(b);
                        if b < lowest_left_bin {
                            lowest_left_bin = b;
                        }
                        set_bitset_bit(&mut scratch.cand_cat_bitset, bi);
                        let off = bi * k;
                        for c in 0..k {
                            let w = class_weights[off + c];
                            scratch.mc_left_w[c] += w;
                            l_w += w;
                        }
                        l_n += counts[bi];
                        let r_n = fin_n.saturating_sub(l_n);
                        let r_w = (fin_w - l_w).max(0.0);
                        for c in 0..k {
                            scratch.mc_right_w[c] =
                                (scratch.mc_fin_w[c] - scratch.mc_left_w[c]).max(0.0);
                        }
                        eval_mc_split_with_missing_categorical(
                            feature,
                            lowest_left_bin,
                            cat_words,
                            meta.missing_bin,
                            l_n,
                            r_n,
                            miss_n,
                            l_w,
                            r_w,
                            miss_w,
                            parent_w,
                            parent_entropy,
                            criterion,
                            params,
                            scratch,
                        );
                    }
                }
            }

            // `{all active non-missing bins} vs {missing}`.
            if miss_n > 0 && fin_n >= params.min_samples_leaf && miss_n >= params.min_samples_leaf {
                scratch.cand_cat_bitset[..cat_words].fill(0);
                let mut lowest_left_bin = u16::MAX;
                for idx in 0..m {
                    let b = scratch.active_bins[idx];
                    if b < lowest_left_bin {
                        lowest_left_bin = b;
                    }
                    set_bitset_bit(&mut scratch.cand_cat_bitset, usize::from(b));
                }
                let gain = eval_multiclass_gain(
                    criterion,
                    parent_entropy,
                    &scratch.mc_fin_w,
                    fin_w,
                    &scratch.mc_miss_w,
                    miss_w,
                    parent_w,
                    params.inv_w_root,
                );
                scratch.try_accept_categorical(
                    SplitCandidate {
                        feature,
                        gain,
                        is_categorical: true,
                        threshold_bin: lowest_left_bin,
                        default_left: false,
                        missing_bin: meta.missing_bin,
                        cat_words: cat_words as u16,
                    },
                    cat_words,
                    fin_w,
                    miss_w,
                    params,
                );
            }
        }
        CutSelection::ExtraRandom { n_random_splits } => {
            let mask_words = m.div_ceil(64);
            for _ in 0..n_random_splits {
                draw_uniform_proper_subset_mask(m, rng, &mut scratch.et_subset_mask[..mask_words]);
                scratch.cand_cat_bitset[..cat_words].fill(0);
                scratch.mc_left_w.fill(0.0);
                let mut l_w = 0.0_f64;
                let mut l_n = 0u32;
                let mut lowest_left_bin = u16::MAX;

                for idx in 0..m {
                    if bitset_contains(&scratch.et_subset_mask[..mask_words], idx) {
                        let b = scratch.active_bins[idx];
                        let bi = usize::from(b);
                        if b < lowest_left_bin {
                            lowest_left_bin = b;
                        }
                        set_bitset_bit(&mut scratch.cand_cat_bitset, bi);
                        let off = bi * k;
                        for c in 0..k {
                            let w = class_weights[off + c];
                            scratch.mc_left_w[c] += w;
                            l_w += w;
                        }
                        l_n += counts[bi];
                    }
                }
                let r_n = fin_n.saturating_sub(l_n);
                let r_w = (fin_w - l_w).max(0.0);
                for c in 0..k {
                    scratch.mc_right_w[c] = (scratch.mc_fin_w[c] - scratch.mc_left_w[c]).max(0.0);
                }
                eval_mc_split_with_missing_categorical(
                    feature,
                    lowest_left_bin,
                    cat_words,
                    meta.missing_bin,
                    l_n,
                    r_n,
                    miss_n,
                    l_w,
                    r_w,
                    miss_w,
                    parent_w,
                    parent_entropy,
                    criterion,
                    params,
                    scratch,
                );
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn pow2_norm_scale_and_chi2_entropy_bounds_are_exact_and_sound() {
        for &w in &[
            1e-250_f64,
            1e-162,
            1e-50,
            1e-9,
            0.5,
            1.0,
            1.999_999_999_999_999_8,
            2.0,
            4096.0,
            1e8,
            1e13,
            1e250,
        ] {
            let (s, inv_s) = pow2_norm_scale(w).expect("in range");
            assert_eq!((s * inv_s).to_bits(), 1.0_f64.to_bits());
            let ws = w * s;
            assert!(
                (0.25..0.5).contains(&ws),
                "w={w:e}: expected w*s in [0.25, 0.5), got {ws}"
            );
            assert_eq!((ws * inv_s).to_bits(), w.to_bits());
        }
        assert!(pow2_norm_scale(1e-260).is_none());
        assert!(pow2_norm_scale(1e260).is_none());
        assert!(pow2_norm_scale(0.0).is_none());
        assert!(pow2_norm_scale(f64::NAN).is_none());

        // Verify binary Pearson chi^2 upper bound holds strictly across diverse (w1_l, w_l, w1_r, w_r).
        let mut rng = Xoshiro256PlusPlus::from_seed(0xE472_0911);
        for _ in 0..2_000 {
            let w_l = 0.01 + 100.0 * rng.next_f64();
            let w_r = 0.01 + 100.0 * rng.next_f64();
            let w1_l = w_l * rng.next_f64();
            let w1_r = w_r * rng.next_f64();
            let w_p = w_l + w_r;
            let s_p = w1_l + w1_r;
            let inv_w_root = 1.0 / w_p;

            for crit in [
                ClassificationCriterion::EntropyLn,
                ClassificationCriterion::Entropy,
            ] {
                let scale = binary_entropy_chi2_filter_scale(crit, s_p, w_p);
                if scale > 0.0 {
                    let parent_ent = match crit {
                        ClassificationCriterion::EntropyLn => binary_weighted_entropy_ln(s_p, w_p),
                        ClassificationCriterion::Entropy => binary_weighted_entropy(s_p, w_p),
                        ClassificationCriterion::Gini => 0.0,
                    };
                    let exact_gain = match crit {
                        ClassificationCriterion::EntropyLn => binary_entropy_ln_split_gain(
                            parent_ent, w1_l, w_l, w1_r, w_r, inv_w_root,
                        ),
                        ClassificationCriterion::Entropy => {
                            binary_entropy_split_gain(parent_ent, w1_l, w_l, w1_r, w_r, inv_w_root)
                        }
                        ClassificationCriterion::Gini => 0.0,
                    };
                    let num = w1_l * w_r - w1_r * w_l;
                    let upper_gain = scale * inv_w_root * (num * num) / (w_p * w_l * w_r);
                    assert!(
                        upper_gain + 1e-15 >= exact_gain,
                        "{crit:?}: chi2 upper {upper_gain:e} < exact {exact_gain:e}"
                    );
                }
            }
        }
    }
}
