//! Extensible GBDT loss objectives and all 9 built-in objective implementations (`L2`, `L1`,
//! `Huber`, `Quantile`, `Poisson`, `Tweedie`, `BinaryLogLoss`, `MulticlassSoftmax`, `LambdaRank`).
//!
//! This module is 100% safe Rust (`#![forbid(unsafe_code)]`) and delegates all numerical
//! primitives directly to `arborsum_core::kernels::objective`.

#![forbid(unsafe_code)]

use arborsum_core::config::{DeterminismConfig, ObjectiveSpec, RegularizationConfig};
use arborsum_core::error::{ArborError, Result};
use arborsum_core::kernels::{
    LambdaRankScratch, QuantileRenewalParams, binary_logloss_init_score,
    compute_binary_logloss_gradients, compute_huber_gradients, compute_l1_gradients,
    compute_l2_gradients, compute_lambdarank_gradients, compute_lambdarank_gradients_with_scratch,
    compute_multiclass_softmax_gradients, compute_multiclass_softmax_gradients_for_class,
    compute_poisson_gradients, compute_quantile_gradients, compute_tweedie_gradients,
    eval_binary_logloss_raw, eval_huber_loss, eval_l1_mae, eval_l2_mse, eval_lambdarank_ndcg_loss,
    eval_lambdarank_ndcg_loss_with_scratch, eval_multiclass_softmax_loss, eval_poisson_loss,
    eval_quantile_loss, eval_tweedie_loss, huber_init_score, l1_init_score, l2_init_score,
    multiclass_softmax_init_scores, poisson_init_score, quantile_init_score,
    solve_regularized_weighted_quantile_in_place, tweedie_init_score, validate_binary_targets,
    validate_l2_targets, validate_lambdarank_query_weights, validate_lambdarank_targets_and_groups,
    validate_multiclass_targets, validate_non_negative_targets, validate_weights,
};
use arborsum_core::parallel::ThreadPool;
use arborsum_core::tree::PostTransform;
use arborsum_core::types::GradHess;

/// Validated target, optional sample-weight, and optional ranking-group view for training.
#[derive(Clone, Copy, Debug)]
pub struct TrainingTargets<'a> {
    /// Per-sample target values of length `n_rows`.
    pub targets: &'a [f32],
    /// Optional non-negative finite per-sample weights of length `n_rows`.
    pub weights: Option<&'a [f32]>,
    /// Optional query group row counts (required by `LambdaRank`; rejected by non-ranking objectives).
    pub groups: Option<&'a [u32]>,
}

impl<'a> TrainingTargets<'a> {
    /// Creates an unweighted, ungrouped target view.
    #[inline]
    pub const fn new(targets: &'a [f32]) -> Self {
        Self {
            targets,
            weights: None,
            groups: None,
        }
    }

    /// Attaches optional per-sample weights.
    #[inline]
    pub const fn with_weights(mut self, weights: &'a [f32]) -> Self {
        self.weights = Some(weights);
        self
    }

    /// Attaches optional ranking query groups.
    #[inline]
    pub const fn with_groups(mut self, groups: &'a [u32]) -> Self {
        self.groups = Some(groups);
        self
    }
}

/// Read-only context passed to [`Objective::renew_leaf_value`] for objectives whose optimal leaf
/// step is non-quadratic (`L1`, `Quantile`).
#[derive(Clone, Copy, Debug)]
pub struct LeafRenewalContext<'a> {
    /// Active row indices belonging to this leaf (`len >= 1`).
    pub leaf_rows: &'a [u32],
    /// Current additive training margins `f_i^{(t-1)}` (`len == n_rows`).
    pub scores: &'a [f64],
    /// Validated training targets and optional sample weights.
    pub targets: &'a TrainingTargets<'a>,
    /// Optional per-row GOSS weight multipliers (`len == n_rows`, `1.0` for `top_k`, `fact` for
    /// `other_k`; `None` when GOSS is inactive).
    pub goss_multipliers: Option<&'a [f64]>,
    /// Tree regularization parameters (`reg_alpha`, `reg_lambda`, `max_delta_step`, `path_smooth`).
    pub regularization: &'a RegularizationConfig,
    /// Unshrunk parent node weight (`None` for the root leaf, `Some(w_parent)` for non-root
    /// leaves so `path_smooth` blends `(n * w_clamp + path_smooth * w_parent) / (n + path_smooth)`).
    pub parent_weight: Option<f64>,
    /// Closed lower monotone constraint bound for this leaf (unscaled step, before `learning_rate`).
    pub min_bound: f64,
    /// Closed upper monotone constraint bound for this leaf (unscaled step, before `learning_rate`).
    pub max_bound: f64,
}

/// Extensible GBDT loss objective supporting scalar regression/classification, zero-allocation
/// regularized leaf renewal (`L1`/`Quantile`), multi-output (`MulticlassSoftmax`), and pairwise
/// ranking (`LambdaRank`).
pub trait Objective: Send + Sync + core::fmt::Debug {
    /// Canonical lowercase objective identifier.
    fn name(&self) -> &'static str;

    /// Canonical default training metric identifier for this objective.
    fn default_metric_name(&self) -> &'static str {
        self.name()
    }

    /// Number of raw margin outputs per sample (`1` for regression/binary/ranking, `K >= 3` for
    /// multiclass).
    fn num_outputs(&self) -> usize {
        1
    }

    /// Link transformation applied to raw additive margins during prediction.
    fn post_transform(&self) -> PostTransform {
        PostTransform::Identity
    }

    /// Effective symmetric absolute leaf step bound combining `RegularizationConfig::max_delta_step`
    /// with any objective-specific step cap (e.g. `Poisson { max_delta_step }`).
    fn effective_max_delta_step(&self, reg_max_delta_step: Option<f64>) -> Option<f64> {
        reg_max_delta_step
    }

    /// Validates targets, optional sample weights, and optional ranking groups against `n_rows`.
    fn validate_targets(&self, data: &TrainingTargets<'_>, n_rows: usize) -> Result<()>;

    /// Computes initial raw margin scores (length `== self.num_outputs()`) deterministically.
    fn init_scores(
        &self,
        data: &TrainingTargets<'_>,
        determinism: &DeterminismConfig,
        pool: &ThreadPool,
    ) -> Result<Vec<f64>>;

    /// Computes sample-level `(grad, hess)` pairs for output `output_idx` into `out_gh[0..n_rows]`.
    fn compute_gradients(
        &self,
        scores: &[f64],
        data: &TrainingTargets<'_>,
        output_idx: usize,
        out_gh: &mut [GradHess],
        pool: &ThreadPool,
    ) -> Result<()>;

    /// Computes sample-level `(grad, hess)` pairs across all `K = num_outputs()` outputs in
    /// class-major layout `out_gh[k * n_rows + row]` from row-major `scores[row * K + k]`.
    fn compute_all_gradients(
        &self,
        scores: &[f64],
        data: &TrainingTargets<'_>,
        out_gh: &mut [GradHess],
        pool: &ThreadPool,
    ) -> Result<()> {
        let k = self.num_outputs();
        if k == 1 {
            return self.compute_gradients(scores, data, 0, out_gh, pool);
        }
        let n_rows = data.targets.len();
        let expected = n_rows
            .checked_mul(k)
            .ok_or_else(|| ArborError::InvalidData {
                context: "Objective::compute_all_gradients",
                reason: format!("n_rows ({n_rows}) * num_outputs ({k}) overflows usize"),
            })?;
        if out_gh.len() != expected {
            return Err(ArborError::ShapeMismatch {
                context: "Objective::compute_all_gradients",
                expected,
                actual: out_gh.len(),
            });
        }
        for out_idx in 0..k {
            let dst = &mut out_gh[out_idx * n_rows..(out_idx + 1) * n_rows];
            self.compute_gradients(scores, data, out_idx, dst, pool)?;
        }
        Ok(())
    }

    /// Evaluates the deterministic training objective loss over `scores` and `data`.
    fn eval_loss(
        &self,
        scores: &[f64],
        data: &TrainingTargets<'_>,
        determinism: &DeterminismConfig,
        pool: &ThreadPool,
    ) -> Result<f64> {
        let _ = (scores, data, determinism, pool);
        Err(ArborError::InvalidConfig {
            field: "objective",
            reason: format!(
                "eval_loss is not implemented for custom objective '{}'",
                self.name()
            ),
        })
    }

    /// Returns `true` if leaf weights require post-split renewal (`L1`, `Quantile`).
    fn needs_leaf_renewal(&self) -> bool {
        false
    }

    /// Optionally renews a terminal leaf value (unscaled step, prior to `learning_rate`) using
    /// pre-allocated `scratch` (`len >= ctx.leaf_rows.len() + usize::from(reg_alpha > 0.0)`) with
    /// zero heap allocations.
    fn renew_leaf_value(
        &self,
        current_leaf_value: f64,
        _ctx: &LeafRenewalContext<'_>,
        _scratch: &mut [(f64, f64)],
    ) -> Result<f64> {
        Ok(current_leaf_value)
    }
}

#[inline]
fn reject_groups(data: &TrainingTargets<'_>, objective_name: &'static str) -> Result<()> {
    if data.groups.is_some() {
        return Err(ArborError::InvalidConfig {
            field: "groups",
            reason: format!("ranking groups are not supported by objective '{objective_name}'"),
        });
    }
    Ok(())
}

#[inline]
fn require_groups<'a>(data: &TrainingTargets<'a>) -> Result<&'a [u32]> {
    data.groups.ok_or_else(|| ArborError::InvalidConfig {
        field: "groups",
        reason: "LambdaRank requires ranking query groups (groups: Some(...))".to_string(),
    })
}

#[inline]
fn check_scalar_output_idx(output_idx: usize, context: &'static str) -> Result<()> {
    if output_idx != 0 {
        return Err(ArborError::InvalidData {
            context,
            reason: format!("output_idx {output_idx} out of bounds for single-output objective"),
        });
    }
    Ok(())
}

/// Zero-allocation helper populating `scratch` from `LeafRenewalContext` and solving the exact
/// 1D convex regularized weighted quantile/median problem with monotone box projection.
fn renew_quantile_leaf_value(
    loss_scale: f64,
    alpha: f64,
    ctx: &LeafRenewalContext<'_>,
    scratch: &mut [(f64, f64)],
) -> Result<f64> {
    const CTX: &str = "Objective::renew_leaf_value";
    let n_rows = ctx.targets.targets.len();
    if ctx.scores.len() != n_rows {
        return Err(ArborError::ShapeMismatch {
            context: CTX,
            expected: n_rows,
            actual: ctx.scores.len(),
        });
    }
    if let Some(ws) = ctx.targets.weights
        && ws.len() != n_rows
    {
        return Err(ArborError::ShapeMismatch {
            context: "weights",
            expected: n_rows,
            actual: ws.len(),
        });
    }
    if let Some(gm) = ctx.goss_multipliers
        && gm.len() != n_rows
    {
        return Err(ArborError::ShapeMismatch {
            context: "goss_multipliers",
            expected: n_rows,
            actual: gm.len(),
        });
    }

    let m = ctx.leaf_rows.len();
    let required_scratch = m + usize::from(ctx.regularization.reg_alpha > 0.0);
    if scratch.len() < required_scratch {
        return Err(ArborError::ShapeMismatch {
            context: CTX,
            expected: required_scratch,
            actual: scratch.len(),
        });
    }

    for (slot_idx, &row_u32) in ctx.leaf_rows.iter().enumerate() {
        let row = row_u32 as usize;
        if row >= n_rows {
            return Err(ArborError::InvalidData {
                context: CTX,
                reason: format!("leaf row index {row} out of bounds for n_rows={n_rows}"),
            });
        }
        let y = ctx.targets.targets[row];
        let f = ctx.scores[row];
        if !y.is_finite() {
            return Err(ArborError::InvalidFloat {
                context: "targets",
                index: row,
                value: f64::from(y),
            });
        }
        if !f.is_finite() {
            return Err(ArborError::InvalidFloat {
                context: "scores",
                index: row,
                value: f,
            });
        }
        let w_base = match ctx.targets.weights {
            Some(ws) => {
                let w = ws[row];
                if !w.is_finite() || w < 0.0 {
                    return Err(ArborError::InvalidFloat {
                        context: "weights",
                        index: row,
                        value: f64::from(w),
                    });
                }
                f64::from(w)
            }
            None => 1.0,
        };
        let w_goss = match ctx.goss_multipliers {
            Some(gm) => {
                let mult = gm[row];
                if !mult.is_finite() || mult < 0.0 {
                    return Err(ArborError::InvalidFloat {
                        context: "goss_multipliers",
                        index: row,
                        value: mult,
                    });
                }
                mult
            }
            None => 1.0,
        };
        scratch[slot_idx] = (f64::from(y) - f, w_base * w_goss);
    }

    solve_regularized_weighted_quantile_in_place(
        scratch,
        m,
        QuantileRenewalParams {
            loss_scale,
            alpha,
            leaf_sample_count: m,
            reg_alpha: ctx.regularization.reg_alpha,
            reg_lambda: ctx.regularization.reg_lambda,
            path_smooth: ctx.regularization.path_smooth,
            parent_weight: ctx.parent_weight,
            max_delta_step: ctx.regularization.max_delta_step,
            min_bound: ctx.min_bound,
            max_bound: ctx.max_bound,
        },
    )
}

/// Mean squared error (`L2`) regression objective (`PostTransform::Identity`).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct L2Objective;

impl Objective for L2Objective {
    #[inline]
    fn name(&self) -> &'static str {
        "l2"
    }

    #[inline]
    fn default_metric_name(&self) -> &'static str {
        "l2_mse"
    }

    #[inline]
    fn post_transform(&self) -> PostTransform {
        PostTransform::Identity
    }

    fn validate_targets(&self, data: &TrainingTargets<'_>, n_rows: usize) -> Result<()> {
        reject_groups(data, self.name())?;
        validate_l2_targets(data.targets, n_rows)?;
        if let Some(weights) = data.weights {
            validate_weights(weights, n_rows)?;
        }
        Ok(())
    }

    fn init_scores(
        &self,
        data: &TrainingTargets<'_>,
        determinism: &DeterminismConfig,
        pool: &ThreadPool,
    ) -> Result<Vec<f64>> {
        reject_groups(data, self.name())?;
        let init = l2_init_score(data.targets, data.weights, determinism, pool)?;
        Ok(vec![init])
    }

    fn compute_gradients(
        &self,
        scores: &[f64],
        data: &TrainingTargets<'_>,
        output_idx: usize,
        out_gh: &mut [GradHess],
        pool: &ThreadPool,
    ) -> Result<()> {
        reject_groups(data, self.name())?;
        check_scalar_output_idx(output_idx, "L2Objective::compute_gradients")?;
        compute_l2_gradients(scores, data.targets, data.weights, out_gh, pool)
    }

    fn eval_loss(
        &self,
        scores: &[f64],
        data: &TrainingTargets<'_>,
        determinism: &DeterminismConfig,
        pool: &ThreadPool,
    ) -> Result<f64> {
        reject_groups(data, self.name())?;
        eval_l2_mse(scores, data.targets, data.weights, determinism, pool)
    }
}

/// Mean absolute error (`L1`) regression objective (`PostTransform::Identity`) with exact
/// zero-allocation regularized weighted median leaf renewal.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct L1Objective;

impl Objective for L1Objective {
    #[inline]
    fn name(&self) -> &'static str {
        "l1"
    }

    #[inline]
    fn post_transform(&self) -> PostTransform {
        PostTransform::Identity
    }

    fn validate_targets(&self, data: &TrainingTargets<'_>, n_rows: usize) -> Result<()> {
        reject_groups(data, self.name())?;
        validate_l2_targets(data.targets, n_rows)?;
        if let Some(weights) = data.weights {
            validate_weights(weights, n_rows)?;
        }
        Ok(())
    }

    fn init_scores(
        &self,
        data: &TrainingTargets<'_>,
        determinism: &DeterminismConfig,
        pool: &ThreadPool,
    ) -> Result<Vec<f64>> {
        reject_groups(data, self.name())?;
        let init = l1_init_score(data.targets, data.weights, determinism, pool)?;
        Ok(vec![init])
    }

    fn compute_gradients(
        &self,
        scores: &[f64],
        data: &TrainingTargets<'_>,
        output_idx: usize,
        out_gh: &mut [GradHess],
        pool: &ThreadPool,
    ) -> Result<()> {
        reject_groups(data, self.name())?;
        check_scalar_output_idx(output_idx, "L1Objective::compute_gradients")?;
        compute_l1_gradients(scores, data.targets, data.weights, out_gh, pool)
    }

    fn eval_loss(
        &self,
        scores: &[f64],
        data: &TrainingTargets<'_>,
        determinism: &DeterminismConfig,
        pool: &ThreadPool,
    ) -> Result<f64> {
        reject_groups(data, self.name())?;
        eval_l1_mae(scores, data.targets, data.weights, determinism, pool)
    }

    #[inline]
    fn needs_leaf_renewal(&self) -> bool {
        true
    }

    fn renew_leaf_value(
        &self,
        _current_leaf_value: f64,
        ctx: &LeafRenewalContext<'_>,
        scratch: &mut [(f64, f64)],
    ) -> Result<f64> {
        renew_quantile_leaf_value(2.0, 0.5, ctx, scratch)
    }
}

/// Exact piecewise quadratic-linear `Huber` regression objective (`PostTransform::Identity`)
/// with outlier-robust safeguarded Newton-bisection M-estimator initialization.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct HuberObjective {
    /// Positive finite transition threshold `delta > 0.0`.
    pub delta: f64,
}

impl HuberObjective {
    /// Constructs a validated [`HuberObjective`], rejecting non-positive or non-finite `delta`.
    pub fn try_new(delta: f64) -> Result<Self> {
        ObjectiveSpec::Huber { delta }.validate()?;
        Ok(Self { delta })
    }
}

impl Objective for HuberObjective {
    #[inline]
    fn name(&self) -> &'static str {
        "huber"
    }

    #[inline]
    fn post_transform(&self) -> PostTransform {
        PostTransform::Identity
    }

    fn validate_targets(&self, data: &TrainingTargets<'_>, n_rows: usize) -> Result<()> {
        ObjectiveSpec::Huber { delta: self.delta }.validate()?;
        reject_groups(data, self.name())?;
        validate_l2_targets(data.targets, n_rows)?;
        if let Some(weights) = data.weights {
            validate_weights(weights, n_rows)?;
        }
        Ok(())
    }

    fn init_scores(
        &self,
        data: &TrainingTargets<'_>,
        determinism: &DeterminismConfig,
        pool: &ThreadPool,
    ) -> Result<Vec<f64>> {
        reject_groups(data, self.name())?;
        let init = huber_init_score(data.targets, data.weights, self.delta, determinism, pool)?;
        Ok(vec![init])
    }

    fn compute_gradients(
        &self,
        scores: &[f64],
        data: &TrainingTargets<'_>,
        output_idx: usize,
        out_gh: &mut [GradHess],
        pool: &ThreadPool,
    ) -> Result<()> {
        reject_groups(data, self.name())?;
        check_scalar_output_idx(output_idx, "HuberObjective::compute_gradients")?;
        compute_huber_gradients(scores, data.targets, data.weights, self.delta, out_gh, pool)
    }

    fn eval_loss(
        &self,
        scores: &[f64],
        data: &TrainingTargets<'_>,
        determinism: &DeterminismConfig,
        pool: &ThreadPool,
    ) -> Result<f64> {
        reject_groups(data, self.name())?;
        eval_huber_loss(
            scores,
            data.targets,
            data.weights,
            self.delta,
            determinism,
            pool,
        )
    }
}

/// Pinball (`Quantile`) regression objective (`PostTransform::Identity`) with exact
/// zero-allocation regularized weighted `alpha`-quantile leaf renewal.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct QuantileObjective {
    /// Target quantile strictly in `(0.0, 1.0)`.
    pub alpha: f64,
}

impl QuantileObjective {
    /// Constructs a validated [`QuantileObjective`], rejecting `alpha` outside `(0.0, 1.0)`.
    pub fn try_new(alpha: f64) -> Result<Self> {
        ObjectiveSpec::Quantile { alpha }.validate()?;
        Ok(Self { alpha })
    }
}

impl Objective for QuantileObjective {
    #[inline]
    fn name(&self) -> &'static str {
        "quantile"
    }

    #[inline]
    fn post_transform(&self) -> PostTransform {
        PostTransform::Identity
    }

    fn validate_targets(&self, data: &TrainingTargets<'_>, n_rows: usize) -> Result<()> {
        ObjectiveSpec::Quantile { alpha: self.alpha }.validate()?;
        reject_groups(data, self.name())?;
        validate_l2_targets(data.targets, n_rows)?;
        if let Some(weights) = data.weights {
            validate_weights(weights, n_rows)?;
        }
        Ok(())
    }

    fn init_scores(
        &self,
        data: &TrainingTargets<'_>,
        determinism: &DeterminismConfig,
        pool: &ThreadPool,
    ) -> Result<Vec<f64>> {
        reject_groups(data, self.name())?;
        let init = quantile_init_score(data.targets, data.weights, self.alpha, determinism, pool)?;
        Ok(vec![init])
    }

    fn compute_gradients(
        &self,
        scores: &[f64],
        data: &TrainingTargets<'_>,
        output_idx: usize,
        out_gh: &mut [GradHess],
        pool: &ThreadPool,
    ) -> Result<()> {
        reject_groups(data, self.name())?;
        check_scalar_output_idx(output_idx, "QuantileObjective::compute_gradients")?;
        compute_quantile_gradients(scores, data.targets, data.weights, self.alpha, out_gh, pool)
    }

    fn eval_loss(
        &self,
        scores: &[f64],
        data: &TrainingTargets<'_>,
        determinism: &DeterminismConfig,
        pool: &ThreadPool,
    ) -> Result<f64> {
        reject_groups(data, self.name())?;
        eval_quantile_loss(
            scores,
            data.targets,
            data.weights,
            self.alpha,
            determinism,
            pool,
        )
    }

    #[inline]
    fn needs_leaf_renewal(&self) -> bool {
        true
    }

    fn renew_leaf_value(
        &self,
        _current_leaf_value: f64,
        ctx: &LeafRenewalContext<'_>,
        scratch: &mut [(f64, f64)],
    ) -> Result<f64> {
        ObjectiveSpec::Quantile { alpha: self.alpha }.validate()?;
        renew_quantile_leaf_value(1.0, self.alpha, ctx, scratch)
    }
}

/// Clamped log-link `Poisson` count regression objective (`PostTransform::Exp`) enforcing
/// `max_delta_step` as a true symmetric leaf step cap without distorting the Hessian.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct PoissonObjective {
    /// Positive finite maximum step size per tree.
    pub max_delta_step: f64,
}

impl PoissonObjective {
    /// Constructs a validated [`PoissonObjective`], rejecting non-positive or non-finite steps.
    pub fn try_new(max_delta_step: f64) -> Result<Self> {
        ObjectiveSpec::Poisson { max_delta_step }.validate()?;
        Ok(Self { max_delta_step })
    }
}

impl Objective for PoissonObjective {
    #[inline]
    fn name(&self) -> &'static str {
        "poisson"
    }

    #[inline]
    fn post_transform(&self) -> PostTransform {
        PostTransform::Exp
    }

    #[inline]
    fn effective_max_delta_step(&self, reg_max_delta_step: Option<f64>) -> Option<f64> {
        Some(match reg_max_delta_step {
            Some(reg_step) => reg_step.min(self.max_delta_step),
            None => self.max_delta_step,
        })
    }

    fn validate_targets(&self, data: &TrainingTargets<'_>, n_rows: usize) -> Result<()> {
        ObjectiveSpec::Poisson {
            max_delta_step: self.max_delta_step,
        }
        .validate()?;
        reject_groups(data, self.name())?;
        validate_non_negative_targets(data.targets, n_rows, "Poisson::targets")?;
        if let Some(weights) = data.weights {
            validate_weights(weights, n_rows)?;
        }
        Ok(())
    }

    fn init_scores(
        &self,
        data: &TrainingTargets<'_>,
        determinism: &DeterminismConfig,
        pool: &ThreadPool,
    ) -> Result<Vec<f64>> {
        ObjectiveSpec::Poisson {
            max_delta_step: self.max_delta_step,
        }
        .validate()?;
        reject_groups(data, self.name())?;
        let init = poisson_init_score(data.targets, data.weights, determinism, pool)?;
        Ok(vec![init])
    }

    fn compute_gradients(
        &self,
        scores: &[f64],
        data: &TrainingTargets<'_>,
        output_idx: usize,
        out_gh: &mut [GradHess],
        pool: &ThreadPool,
    ) -> Result<()> {
        ObjectiveSpec::Poisson {
            max_delta_step: self.max_delta_step,
        }
        .validate()?;
        reject_groups(data, self.name())?;
        check_scalar_output_idx(output_idx, "PoissonObjective::compute_gradients")?;
        compute_poisson_gradients(scores, data.targets, data.weights, out_gh, pool)
    }

    fn eval_loss(
        &self,
        scores: &[f64],
        data: &TrainingTargets<'_>,
        determinism: &DeterminismConfig,
        pool: &ThreadPool,
    ) -> Result<f64> {
        ObjectiveSpec::Poisson {
            max_delta_step: self.max_delta_step,
        }
        .validate()?;
        reject_groups(data, self.name())?;
        eval_poisson_loss(scores, data.targets, data.weights, determinism, pool)
    }
}

/// Clamped log-link `Tweedie` compound Poisson-Gamma regression objective (`PostTransform::Exp`,
/// `1.0 < variance_power < 2.0`).
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct TweedieObjective {
    /// Variance power strictly in `(1.0, 2.0)`.
    pub variance_power: f64,
}

impl TweedieObjective {
    /// Constructs a validated [`TweedieObjective`], rejecting `variance_power` outside `(1.0, 2.0)`.
    pub fn try_new(variance_power: f64) -> Result<Self> {
        ObjectiveSpec::Tweedie { variance_power }.validate()?;
        Ok(Self { variance_power })
    }
}

impl Objective for TweedieObjective {
    #[inline]
    fn name(&self) -> &'static str {
        "tweedie"
    }

    #[inline]
    fn post_transform(&self) -> PostTransform {
        PostTransform::Exp
    }

    fn validate_targets(&self, data: &TrainingTargets<'_>, n_rows: usize) -> Result<()> {
        ObjectiveSpec::Tweedie {
            variance_power: self.variance_power,
        }
        .validate()?;
        reject_groups(data, self.name())?;
        validate_non_negative_targets(data.targets, n_rows, "Tweedie::targets")?;
        if let Some(weights) = data.weights {
            validate_weights(weights, n_rows)?;
        }
        Ok(())
    }

    fn init_scores(
        &self,
        data: &TrainingTargets<'_>,
        determinism: &DeterminismConfig,
        pool: &ThreadPool,
    ) -> Result<Vec<f64>> {
        reject_groups(data, self.name())?;
        let init = tweedie_init_score(
            data.targets,
            data.weights,
            self.variance_power,
            determinism,
            pool,
        )?;
        Ok(vec![init])
    }

    fn compute_gradients(
        &self,
        scores: &[f64],
        data: &TrainingTargets<'_>,
        output_idx: usize,
        out_gh: &mut [GradHess],
        pool: &ThreadPool,
    ) -> Result<()> {
        reject_groups(data, self.name())?;
        check_scalar_output_idx(output_idx, "TweedieObjective::compute_gradients")?;
        compute_tweedie_gradients(
            scores,
            data.targets,
            data.weights,
            self.variance_power,
            out_gh,
            pool,
        )
    }

    fn eval_loss(
        &self,
        scores: &[f64],
        data: &TrainingTargets<'_>,
        determinism: &DeterminismConfig,
        pool: &ThreadPool,
    ) -> Result<f64> {
        reject_groups(data, self.name())?;
        eval_tweedie_loss(
            scores,
            data.targets,
            data.weights,
            self.variance_power,
            determinism,
            pool,
        )
    }
}

/// Binary logistic cross-entropy objective (`PostTransform::Sigmoid`).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct BinaryLogLossObjective;

impl Objective for BinaryLogLossObjective {
    #[inline]
    fn name(&self) -> &'static str {
        "binary_logloss"
    }

    #[inline]
    fn post_transform(&self) -> PostTransform {
        PostTransform::Sigmoid
    }

    fn validate_targets(&self, data: &TrainingTargets<'_>, n_rows: usize) -> Result<()> {
        reject_groups(data, self.name())?;
        validate_binary_targets(data.targets, n_rows)?;
        if let Some(weights) = data.weights {
            validate_weights(weights, n_rows)?;
        }
        Ok(())
    }

    fn init_scores(
        &self,
        data: &TrainingTargets<'_>,
        determinism: &DeterminismConfig,
        pool: &ThreadPool,
    ) -> Result<Vec<f64>> {
        reject_groups(data, self.name())?;
        let init = binary_logloss_init_score(data.targets, data.weights, determinism, pool)?;
        Ok(vec![init])
    }

    fn compute_gradients(
        &self,
        scores: &[f64],
        data: &TrainingTargets<'_>,
        output_idx: usize,
        out_gh: &mut [GradHess],
        pool: &ThreadPool,
    ) -> Result<()> {
        reject_groups(data, self.name())?;
        check_scalar_output_idx(output_idx, "BinaryLogLossObjective::compute_gradients")?;
        compute_binary_logloss_gradients(scores, data.targets, data.weights, out_gh, pool)
    }

    fn eval_loss(
        &self,
        scores: &[f64],
        data: &TrainingTargets<'_>,
        determinism: &DeterminismConfig,
        pool: &ThreadPool,
    ) -> Result<f64> {
        reject_groups(data, self.name())?;
        eval_binary_logloss_raw(scores, data.targets, data.weights, determinism, pool)
    }
}

/// Multiclass softmax cross-entropy objective (`PostTransform::Softmax`, `num_classes >= 3`)
/// with cancellation-free `q_k` and Böhning's tight `2 * p_k * q_k` diagonal majorizer.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct MulticlassSoftmaxObjective {
    /// Number of target classes (`>= 3`).
    pub num_classes: u32,
}

impl MulticlassSoftmaxObjective {
    /// Constructs a validated [`MulticlassSoftmaxObjective`], rejecting `num_classes < 3`.
    pub fn try_new(num_classes: u32) -> Result<Self> {
        ObjectiveSpec::MulticlassSoftmax { num_classes }.validate()?;
        Ok(Self { num_classes })
    }
}

impl Objective for MulticlassSoftmaxObjective {
    #[inline]
    fn name(&self) -> &'static str {
        "multiclass_softmax"
    }

    #[inline]
    fn default_metric_name(&self) -> &'static str {
        "multi_logloss"
    }

    #[inline]
    fn num_outputs(&self) -> usize {
        self.num_classes as usize
    }

    #[inline]
    fn post_transform(&self) -> PostTransform {
        PostTransform::Softmax
    }

    fn validate_targets(&self, data: &TrainingTargets<'_>, n_rows: usize) -> Result<()> {
        reject_groups(data, self.name())?;
        validate_multiclass_targets(data.targets, n_rows, self.num_classes)?;
        if let Some(weights) = data.weights {
            validate_weights(weights, n_rows)?;
        }
        Ok(())
    }

    fn init_scores(
        &self,
        data: &TrainingTargets<'_>,
        determinism: &DeterminismConfig,
        pool: &ThreadPool,
    ) -> Result<Vec<f64>> {
        reject_groups(data, self.name())?;
        multiclass_softmax_init_scores(
            data.targets,
            data.weights,
            self.num_classes,
            determinism,
            pool,
        )
    }

    fn compute_gradients(
        &self,
        scores: &[f64],
        data: &TrainingTargets<'_>,
        output_idx: usize,
        out_gh: &mut [GradHess],
        pool: &ThreadPool,
    ) -> Result<()> {
        reject_groups(data, self.name())?;
        compute_multiclass_softmax_gradients_for_class(
            scores,
            data.targets,
            data.weights,
            self.num_classes,
            output_idx,
            out_gh,
            pool,
        )
    }

    fn compute_all_gradients(
        &self,
        scores: &[f64],
        data: &TrainingTargets<'_>,
        out_gh: &mut [GradHess],
        pool: &ThreadPool,
    ) -> Result<()> {
        reject_groups(data, self.name())?;
        compute_multiclass_softmax_gradients(
            scores,
            data.targets,
            data.weights,
            self.num_classes,
            out_gh,
            pool,
        )
    }

    fn eval_loss(
        &self,
        scores: &[f64],
        data: &TrainingTargets<'_>,
        determinism: &DeterminismConfig,
        pool: &ThreadPool,
    ) -> Result<f64> {
        reject_groups(data, self.name())?;
        eval_multiclass_softmax_loss(
            scores,
            data.targets,
            data.weights,
            self.num_classes,
            determinism,
            pool,
        )
    }
}

/// Pairwise `LambdaRank` objective optimizing `NDCG@ndcg_truncation` (`PostTransform::Identity`)
/// with zero-`NaN` degenerate group handling and zero-allocation pre-sized query scratch support.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct LambdaRankObjective {
    /// Positive NDCG evaluation truncation cutoff (`>= 1`).
    pub ndcg_truncation: u32,
}

impl LambdaRankObjective {
    /// Constructs a validated [`LambdaRankObjective`], rejecting `ndcg_truncation == 0`.
    pub fn try_new(ndcg_truncation: u32) -> Result<Self> {
        ObjectiveSpec::LambdaRank { ndcg_truncation }.validate()?;
        Ok(Self { ndcg_truncation })
    }

    /// Zero-allocation gradient computation reusing pre-allocated [`LambdaRankScratch`].
    pub fn compute_gradients_with_scratch(
        &self,
        scores: &[f64],
        data: &TrainingTargets<'_>,
        out_gh: &mut [GradHess],
        scratch: &mut LambdaRankScratch,
        pool: &ThreadPool,
    ) -> Result<()> {
        let groups = require_groups(data)?;
        compute_lambdarank_gradients_with_scratch(
            scores,
            data.targets,
            data.weights,
            groups,
            self.ndcg_truncation,
            out_gh,
            scratch,
            pool,
        )
    }

    /// Zero-allocation loss evaluation (`1.0 - weighted_mean_NDCG@K`) reusing [`LambdaRankScratch`].
    pub fn eval_loss_with_scratch(
        &self,
        scores: &[f64],
        data: &TrainingTargets<'_>,
        determinism: &DeterminismConfig,
        scratch: &mut LambdaRankScratch,
        pool: &ThreadPool,
    ) -> Result<f64> {
        let groups = require_groups(data)?;
        eval_lambdarank_ndcg_loss_with_scratch(
            scores,
            data.targets,
            data.weights,
            groups,
            self.ndcg_truncation,
            determinism,
            scratch,
            pool,
        )
    }
}

impl Objective for LambdaRankObjective {
    #[inline]
    fn name(&self) -> &'static str {
        "lambdarank"
    }

    #[inline]
    fn default_metric_name(&self) -> &'static str {
        "ndcg"
    }

    #[inline]
    fn post_transform(&self) -> PostTransform {
        PostTransform::Identity
    }

    fn validate_targets(&self, data: &TrainingTargets<'_>, n_rows: usize) -> Result<()> {
        ObjectiveSpec::LambdaRank {
            ndcg_truncation: self.ndcg_truncation,
        }
        .validate()?;
        let groups = require_groups(data)?;
        let _max_group_len = validate_lambdarank_targets_and_groups(data.targets, groups, n_rows)?;
        if let Some(weights) = data.weights {
            validate_lambdarank_query_weights(weights, groups, n_rows)?;
        }
        Ok(())
    }

    fn init_scores(
        &self,
        data: &TrainingTargets<'_>,
        determinism: &DeterminismConfig,
        _pool: &ThreadPool,
    ) -> Result<Vec<f64>> {
        determinism.validate()?;
        self.validate_targets(data, data.targets.len())?;
        Ok(vec![0.0])
    }

    fn compute_gradients(
        &self,
        scores: &[f64],
        data: &TrainingTargets<'_>,
        output_idx: usize,
        out_gh: &mut [GradHess],
        pool: &ThreadPool,
    ) -> Result<()> {
        check_scalar_output_idx(output_idx, "LambdaRankObjective::compute_gradients")?;
        let groups = require_groups(data)?;
        compute_lambdarank_gradients(
            scores,
            data.targets,
            data.weights,
            groups,
            self.ndcg_truncation,
            out_gh,
            pool,
        )
    }

    fn eval_loss(
        &self,
        scores: &[f64],
        data: &TrainingTargets<'_>,
        determinism: &DeterminismConfig,
        pool: &ThreadPool,
    ) -> Result<f64> {
        let groups = require_groups(data)?;
        eval_lambdarank_ndcg_loss(
            scores,
            data.targets,
            data.weights,
            groups,
            self.ndcg_truncation,
            determinism,
            pool,
        )
    }
}

/// Validates that `spec` is supported by Milestone M3 (`L2` or `BinaryLogLoss`).
///
/// All Milestone M5 objectives (`L1`, `Huber`, `Quantile`, `Poisson`, `Tweedie`,
/// `MulticlassSoftmax`, `LambdaRank`) are rejected explicitly with [`ArborError::InvalidConfig`].
pub fn validate_supported_objective(spec: ObjectiveSpec) -> Result<()> {
    spec.validate()?;
    match spec {
        ObjectiveSpec::L2 | ObjectiveSpec::BinaryLogLoss => Ok(()),
        ObjectiveSpec::L1 => Err(ArborError::InvalidConfig {
            field: "objective",
            reason: "ObjectiveSpec::L1 is not yet implemented in M3 (planned for M5)".to_string(),
        }),
        ObjectiveSpec::Huber { .. } => Err(ArborError::InvalidConfig {
            field: "objective",
            reason: "ObjectiveSpec::Huber is not yet implemented in M3 (planned for M5)"
                .to_string(),
        }),
        ObjectiveSpec::Quantile { .. } => Err(ArborError::InvalidConfig {
            field: "objective",
            reason: "ObjectiveSpec::Quantile is not yet implemented in M3 (planned for M5)"
                .to_string(),
        }),
        ObjectiveSpec::Poisson { .. } => Err(ArborError::InvalidConfig {
            field: "objective",
            reason: "ObjectiveSpec::Poisson is not yet implemented in M3 (planned for M5)"
                .to_string(),
        }),
        ObjectiveSpec::Tweedie { .. } => Err(ArborError::InvalidConfig {
            field: "objective",
            reason: "ObjectiveSpec::Tweedie is not yet implemented in M3 (planned for M5)"
                .to_string(),
        }),
        ObjectiveSpec::MulticlassSoftmax { .. } => Err(ArborError::InvalidConfig {
            field: "objective",
            reason:
                "ObjectiveSpec::MulticlassSoftmax is not yet implemented in M3 (planned for M5)"
                    .to_string(),
        }),
        ObjectiveSpec::LambdaRank { .. } => Err(ArborError::InvalidConfig {
            field: "objective",
            reason: "ObjectiveSpec::LambdaRank is not yet implemented in M3 (planned for M5)"
                .to_string(),
        }),
    }
}

/// Instantiates a boxed [`Objective`] implementation for any validated [`ObjectiveSpec`].
pub fn objective_from_spec(spec: ObjectiveSpec) -> Result<Box<dyn Objective>> {
    spec.validate()?;
    match spec {
        ObjectiveSpec::L2 => Ok(Box::new(L2Objective)),
        ObjectiveSpec::L1 => Ok(Box::new(L1Objective)),
        ObjectiveSpec::Huber { delta } => Ok(Box::new(HuberObjective { delta })),
        ObjectiveSpec::Quantile { alpha } => Ok(Box::new(QuantileObjective { alpha })),
        ObjectiveSpec::Poisson { max_delta_step } => {
            Ok(Box::new(PoissonObjective { max_delta_step }))
        }
        ObjectiveSpec::Tweedie { variance_power } => {
            Ok(Box::new(TweedieObjective { variance_power }))
        }
        ObjectiveSpec::BinaryLogLoss => Ok(Box::new(BinaryLogLossObjective)),
        ObjectiveSpec::MulticlassSoftmax { num_classes } => {
            Ok(Box::new(MulticlassSoftmaxObjective { num_classes }))
        }
        ObjectiveSpec::LambdaRank { ndcg_truncation } => {
            Ok(Box::new(LambdaRankObjective { ndcg_truncation }))
        }
    }
}

/// Zero-allocation static-dispatch enum over all 9 built-in objectives used inside `GbdtWorkspace`.
#[derive(Clone, Copy, Debug, PartialEq)]
pub(crate) enum BuiltinObjective {
    L2(L2Objective),
    L1(L1Objective),
    Huber(HuberObjective),
    Quantile(QuantileObjective),
    Poisson(PoissonObjective),
    Tweedie(TweedieObjective),
    BinaryLogLoss(BinaryLogLossObjective),
    MulticlassSoftmax(MulticlassSoftmaxObjective),
    LambdaRank(LambdaRankObjective),
}

impl BuiltinObjective {
    #[inline]
    pub(crate) fn from_spec(spec: ObjectiveSpec) -> Result<Self> {
        spec.validate()?;
        match spec {
            ObjectiveSpec::L2 => Ok(Self::L2(L2Objective)),
            ObjectiveSpec::L1 => Ok(Self::L1(L1Objective)),
            ObjectiveSpec::Huber { delta } => Ok(Self::Huber(HuberObjective { delta })),
            ObjectiveSpec::Quantile { alpha } => Ok(Self::Quantile(QuantileObjective { alpha })),
            ObjectiveSpec::Poisson { max_delta_step } => {
                Ok(Self::Poisson(PoissonObjective { max_delta_step }))
            }
            ObjectiveSpec::Tweedie { variance_power } => {
                Ok(Self::Tweedie(TweedieObjective { variance_power }))
            }
            ObjectiveSpec::BinaryLogLoss => Ok(Self::BinaryLogLoss(BinaryLogLossObjective)),
            ObjectiveSpec::MulticlassSoftmax { num_classes } => {
                Ok(Self::MulticlassSoftmax(MulticlassSoftmaxObjective {
                    num_classes,
                }))
            }
            ObjectiveSpec::LambdaRank { ndcg_truncation } => {
                Ok(Self::LambdaRank(LambdaRankObjective { ndcg_truncation }))
            }
        }
    }

    #[inline]
    pub(crate) const fn metric_name(self) -> &'static str {
        match self {
            Self::L2(_) => "l2_mse",
            Self::L1(_) => "l1",
            Self::Huber(_) => "huber",
            Self::Quantile(_) => "quantile",
            Self::Poisson(_) => "poisson",
            Self::Tweedie(_) => "tweedie",
            Self::BinaryLogLoss(_) => "binary_logloss",
            Self::MulticlassSoftmax(_) => "multi_logloss",
            Self::LambdaRank(_) => "ndcg",
        }
    }

    #[inline]
    pub(crate) fn init_scalar_score(
        self,
        data: &TrainingTargets<'_>,
        determinism: &DeterminismConfig,
        pool: &ThreadPool,
    ) -> Result<f64> {
        match self {
            Self::L2(obj) => {
                reject_groups(data, obj.name())?;
                l2_init_score(data.targets, data.weights, determinism, pool)
            }
            Self::L1(obj) => {
                reject_groups(data, obj.name())?;
                l1_init_score(data.targets, data.weights, determinism, pool)
            }
            Self::Huber(obj) => {
                reject_groups(data, obj.name())?;
                huber_init_score(data.targets, data.weights, obj.delta, determinism, pool)
            }
            Self::Quantile(obj) => {
                reject_groups(data, obj.name())?;
                quantile_init_score(data.targets, data.weights, obj.alpha, determinism, pool)
            }
            Self::Poisson(obj) => {
                reject_groups(data, obj.name())?;
                poisson_init_score(data.targets, data.weights, determinism, pool)
            }
            Self::Tweedie(obj) => {
                reject_groups(data, obj.name())?;
                tweedie_init_score(
                    data.targets,
                    data.weights,
                    obj.variance_power,
                    determinism,
                    pool,
                )
            }
            Self::BinaryLogLoss(obj) => {
                reject_groups(data, obj.name())?;
                binary_logloss_init_score(data.targets, data.weights, determinism, pool)
            }
            Self::MulticlassSoftmax(_) => Err(ArborError::InvalidData {
                context: "BuiltinObjective::init_scalar_score",
                reason: "MulticlassSoftmax is multi-output; use init_scores instead".to_string(),
            }),
            Self::LambdaRank(obj) => {
                determinism.validate()?;
                obj.validate_targets(data, data.targets.len())?;
                Ok(0.0)
            }
        }
    }

    #[allow(dead_code)]
    #[inline]
    pub(crate) fn compute_all_gradients_with_scratch(
        self,
        scores: &[f64],
        data: &TrainingTargets<'_>,
        out_gh: &mut [GradHess],
        lambdarank_scratch: Option<&mut LambdaRankScratch>,
        pool: &ThreadPool,
    ) -> Result<()> {
        match self {
            Self::LambdaRank(obj) => match lambdarank_scratch {
                Some(scratch) => {
                    obj.compute_gradients_with_scratch(scores, data, out_gh, scratch, pool)
                }
                None => obj.compute_gradients(scores, data, 0, out_gh, pool),
            },
            _ => self.compute_all_gradients(scores, data, out_gh, pool),
        }
    }

    #[inline]
    pub(crate) fn eval_loss(
        self,
        scores: &[f64],
        data: &TrainingTargets<'_>,
        determinism: &DeterminismConfig,
        pool: &ThreadPool,
    ) -> Result<f64> {
        Objective::eval_loss(&self, scores, data, determinism, pool)
    }

    #[allow(dead_code)]
    #[inline]
    pub(crate) fn eval_loss_with_scratch(
        self,
        scores: &[f64],
        data: &TrainingTargets<'_>,
        determinism: &DeterminismConfig,
        lambdarank_scratch: Option<&mut LambdaRankScratch>,
        pool: &ThreadPool,
    ) -> Result<f64> {
        match self {
            Self::LambdaRank(obj) => match lambdarank_scratch {
                Some(scratch) => {
                    obj.eval_loss_with_scratch(scores, data, determinism, scratch, pool)
                }
                None => obj.eval_loss(scores, data, determinism, pool),
            },
            _ => Objective::eval_loss(&self, scores, data, determinism, pool),
        }
    }
}

impl Objective for BuiltinObjective {
    #[inline]
    fn name(&self) -> &'static str {
        match self {
            Self::L2(o) => o.name(),
            Self::L1(o) => o.name(),
            Self::Huber(o) => o.name(),
            Self::Quantile(o) => o.name(),
            Self::Poisson(o) => o.name(),
            Self::Tweedie(o) => o.name(),
            Self::BinaryLogLoss(o) => o.name(),
            Self::MulticlassSoftmax(o) => o.name(),
            Self::LambdaRank(o) => o.name(),
        }
    }

    #[inline]
    fn default_metric_name(&self) -> &'static str {
        self.metric_name()
    }

    #[inline]
    fn num_outputs(&self) -> usize {
        match self {
            Self::L2(o) => o.num_outputs(),
            Self::L1(o) => o.num_outputs(),
            Self::Huber(o) => o.num_outputs(),
            Self::Quantile(o) => o.num_outputs(),
            Self::Poisson(o) => o.num_outputs(),
            Self::Tweedie(o) => o.num_outputs(),
            Self::BinaryLogLoss(o) => o.num_outputs(),
            Self::MulticlassSoftmax(o) => o.num_outputs(),
            Self::LambdaRank(o) => o.num_outputs(),
        }
    }

    #[inline]
    fn post_transform(&self) -> PostTransform {
        match self {
            Self::L2(o) => o.post_transform(),
            Self::L1(o) => o.post_transform(),
            Self::Huber(o) => o.post_transform(),
            Self::Quantile(o) => o.post_transform(),
            Self::Poisson(o) => o.post_transform(),
            Self::Tweedie(o) => o.post_transform(),
            Self::BinaryLogLoss(o) => o.post_transform(),
            Self::MulticlassSoftmax(o) => o.post_transform(),
            Self::LambdaRank(o) => o.post_transform(),
        }
    }

    #[inline]
    fn effective_max_delta_step(&self, reg_max_delta_step: Option<f64>) -> Option<f64> {
        match self {
            Self::Poisson(o) => o.effective_max_delta_step(reg_max_delta_step),
            _ => reg_max_delta_step,
        }
    }

    #[inline]
    fn validate_targets(&self, data: &TrainingTargets<'_>, n_rows: usize) -> Result<()> {
        match self {
            Self::L2(o) => o.validate_targets(data, n_rows),
            Self::L1(o) => o.validate_targets(data, n_rows),
            Self::Huber(o) => o.validate_targets(data, n_rows),
            Self::Quantile(o) => o.validate_targets(data, n_rows),
            Self::Poisson(o) => o.validate_targets(data, n_rows),
            Self::Tweedie(o) => o.validate_targets(data, n_rows),
            Self::BinaryLogLoss(o) => o.validate_targets(data, n_rows),
            Self::MulticlassSoftmax(o) => o.validate_targets(data, n_rows),
            Self::LambdaRank(o) => o.validate_targets(data, n_rows),
        }
    }

    #[inline]
    fn init_scores(
        &self,
        data: &TrainingTargets<'_>,
        determinism: &DeterminismConfig,
        pool: &ThreadPool,
    ) -> Result<Vec<f64>> {
        match self {
            Self::L2(o) => o.init_scores(data, determinism, pool),
            Self::L1(o) => o.init_scores(data, determinism, pool),
            Self::Huber(o) => o.init_scores(data, determinism, pool),
            Self::Quantile(o) => o.init_scores(data, determinism, pool),
            Self::Poisson(o) => o.init_scores(data, determinism, pool),
            Self::Tweedie(o) => o.init_scores(data, determinism, pool),
            Self::BinaryLogLoss(o) => o.init_scores(data, determinism, pool),
            Self::MulticlassSoftmax(o) => o.init_scores(data, determinism, pool),
            Self::LambdaRank(o) => o.init_scores(data, determinism, pool),
        }
    }

    #[inline]
    fn compute_gradients(
        &self,
        scores: &[f64],
        data: &TrainingTargets<'_>,
        output_idx: usize,
        out_gh: &mut [GradHess],
        pool: &ThreadPool,
    ) -> Result<()> {
        match self {
            Self::L2(o) => o.compute_gradients(scores, data, output_idx, out_gh, pool),
            Self::L1(o) => o.compute_gradients(scores, data, output_idx, out_gh, pool),
            Self::Huber(o) => o.compute_gradients(scores, data, output_idx, out_gh, pool),
            Self::Quantile(o) => o.compute_gradients(scores, data, output_idx, out_gh, pool),
            Self::Poisson(o) => o.compute_gradients(scores, data, output_idx, out_gh, pool),
            Self::Tweedie(o) => o.compute_gradients(scores, data, output_idx, out_gh, pool),
            Self::BinaryLogLoss(o) => o.compute_gradients(scores, data, output_idx, out_gh, pool),
            Self::MulticlassSoftmax(o) => {
                o.compute_gradients(scores, data, output_idx, out_gh, pool)
            }
            Self::LambdaRank(o) => o.compute_gradients(scores, data, output_idx, out_gh, pool),
        }
    }

    #[inline]
    fn compute_all_gradients(
        &self,
        scores: &[f64],
        data: &TrainingTargets<'_>,
        out_gh: &mut [GradHess],
        pool: &ThreadPool,
    ) -> Result<()> {
        match self {
            Self::MulticlassSoftmax(o) => o.compute_all_gradients(scores, data, out_gh, pool),
            _ => self.compute_gradients(scores, data, 0, out_gh, pool),
        }
    }

    #[inline]
    fn eval_loss(
        &self,
        scores: &[f64],
        data: &TrainingTargets<'_>,
        determinism: &DeterminismConfig,
        pool: &ThreadPool,
    ) -> Result<f64> {
        match self {
            Self::L2(o) => o.eval_loss(scores, data, determinism, pool),
            Self::L1(o) => o.eval_loss(scores, data, determinism, pool),
            Self::Huber(o) => o.eval_loss(scores, data, determinism, pool),
            Self::Quantile(o) => o.eval_loss(scores, data, determinism, pool),
            Self::Poisson(o) => o.eval_loss(scores, data, determinism, pool),
            Self::Tweedie(o) => o.eval_loss(scores, data, determinism, pool),
            Self::BinaryLogLoss(o) => o.eval_loss(scores, data, determinism, pool),
            Self::MulticlassSoftmax(o) => o.eval_loss(scores, data, determinism, pool),
            Self::LambdaRank(o) => o.eval_loss(scores, data, determinism, pool),
        }
    }

    #[inline]
    fn needs_leaf_renewal(&self) -> bool {
        matches!(self, Self::L1(_) | Self::Quantile(_))
    }

    #[inline]
    fn renew_leaf_value(
        &self,
        current_leaf_value: f64,
        ctx: &LeafRenewalContext<'_>,
        scratch: &mut [(f64, f64)],
    ) -> Result<f64> {
        match self {
            Self::L1(o) => o.renew_leaf_value(current_leaf_value, ctx, scratch),
            Self::Quantile(o) => o.renew_leaf_value(current_leaf_value, ctx, scratch),
            _ => Ok(current_leaf_value),
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn all_nine_objectives_instantiate_and_m3_gate_is_preserved() {
        let specs = [
            (
                ObjectiveSpec::L2,
                "l2",
                "l2_mse",
                1,
                PostTransform::Identity,
                false,
            ),
            (
                ObjectiveSpec::L1,
                "l1",
                "l1",
                1,
                PostTransform::Identity,
                true,
            ),
            (
                ObjectiveSpec::Huber { delta: 1.5 },
                "huber",
                "huber",
                1,
                PostTransform::Identity,
                false,
            ),
            (
                ObjectiveSpec::Quantile { alpha: 0.25 },
                "quantile",
                "quantile",
                1,
                PostTransform::Identity,
                true,
            ),
            (
                ObjectiveSpec::Poisson {
                    max_delta_step: 0.7,
                },
                "poisson",
                "poisson",
                1,
                PostTransform::Exp,
                false,
            ),
            (
                ObjectiveSpec::Tweedie {
                    variance_power: 1.5,
                },
                "tweedie",
                "tweedie",
                1,
                PostTransform::Exp,
                false,
            ),
            (
                ObjectiveSpec::BinaryLogLoss,
                "binary_logloss",
                "binary_logloss",
                1,
                PostTransform::Sigmoid,
                false,
            ),
            (
                ObjectiveSpec::MulticlassSoftmax { num_classes: 4 },
                "multiclass_softmax",
                "multi_logloss",
                4,
                PostTransform::Softmax,
                false,
            ),
            (
                ObjectiveSpec::LambdaRank {
                    ndcg_truncation: 10,
                },
                "lambdarank",
                "ndcg",
                1,
                PostTransform::Identity,
                false,
            ),
        ];

        for (spec, name, metric, outputs, transform, renewal) in specs {
            let boxed = objective_from_spec(spec).unwrap();
            assert_eq!(boxed.name(), name);
            assert_eq!(boxed.default_metric_name(), metric);
            assert_eq!(boxed.num_outputs(), outputs);
            assert_eq!(boxed.post_transform(), transform);
            assert_eq!(boxed.needs_leaf_renewal(), renewal);

            let builtin = BuiltinObjective::from_spec(spec).unwrap();
            assert_eq!(builtin.name(), name);
            assert_eq!(builtin.metric_name(), metric);
            assert_eq!(builtin.num_outputs(), outputs);
            assert_eq!(builtin.post_transform(), transform);
            assert_eq!(builtin.needs_leaf_renewal(), renewal);
        }

        // Wave 1A preservation: M3 gate stays intact until Wave 2A removes it.
        assert!(validate_supported_objective(ObjectiveSpec::L2).is_ok());
        assert!(validate_supported_objective(ObjectiveSpec::BinaryLogLoss).is_ok());
        for m5_spec in [
            ObjectiveSpec::L1,
            ObjectiveSpec::Huber { delta: 1.0 },
            ObjectiveSpec::Quantile { alpha: 0.5 },
            ObjectiveSpec::Poisson {
                max_delta_step: 0.7,
            },
            ObjectiveSpec::Tweedie {
                variance_power: 1.5,
            },
            ObjectiveSpec::MulticlassSoftmax { num_classes: 3 },
            ObjectiveSpec::LambdaRank {
                ndcg_truncation: 10,
            },
        ] {
            assert!(matches!(
                validate_supported_objective(m5_spec),
                Err(ArborError::InvalidConfig {
                    field: "objective",
                    ..
                })
            ));
        }
    }

    #[test]
    fn poisson_effective_max_delta_step_combines_min_cleanly() {
        let p = PoissonObjective::try_new(0.7).unwrap();
        assert_eq!(p.effective_max_delta_step(None), Some(0.7));
        assert_eq!(p.effective_max_delta_step(Some(1.5)), Some(0.7));
        assert_eq!(p.effective_max_delta_step(Some(0.3)), Some(0.3));
        assert_eq!(L2Objective.effective_max_delta_step(None), None);
        assert_eq!(L2Objective.effective_max_delta_step(Some(0.5)), Some(0.5));
    }

    #[test]
    fn non_ranking_objectives_reject_groups_and_lambdarank_requires_groups() {
        let pool = ThreadPool::new(1).unwrap();
        let det = DeterminismConfig::default();
        let y = [0.0_f32, 1.0, 2.0, 1.0];
        let y_bin = [0.0_f32, 1.0, 0.0, 1.0];
        let groups = [2_u32, 2];
        let with_groups = TrainingTargets::new(&y).with_groups(&groups);
        let bin_with_groups = TrainingTargets::new(&y_bin).with_groups(&groups);

        let non_ranking_specs = [
            ObjectiveSpec::L2,
            ObjectiveSpec::L1,
            ObjectiveSpec::Huber { delta: 1.0 },
            ObjectiveSpec::Quantile { alpha: 0.5 },
            ObjectiveSpec::Poisson {
                max_delta_step: 0.7,
            },
            ObjectiveSpec::Tweedie {
                variance_power: 1.5,
            },
            ObjectiveSpec::MulticlassSoftmax { num_classes: 3 },
        ];
        for spec in non_ranking_specs {
            let obj = BuiltinObjective::from_spec(spec).unwrap();
            assert!(matches!(
                obj.validate_targets(&with_groups, y.len()),
                Err(ArborError::InvalidConfig {
                    field: "groups",
                    ..
                })
            ));
            assert!(matches!(
                obj.init_scores(&with_groups, &det, &pool),
                Err(ArborError::InvalidConfig {
                    field: "groups",
                    ..
                })
            ));
        }

        let bin_obj = BuiltinObjective::BinaryLogLoss(BinaryLogLossObjective);
        assert!(matches!(
            bin_obj.validate_targets(&bin_with_groups, y_bin.len()),
            Err(ArborError::InvalidConfig {
                field: "groups",
                ..
            })
        ));

        let lr = LambdaRankObjective::try_new(5).unwrap();
        assert!(matches!(
            lr.validate_targets(&TrainingTargets::new(&y), y.len()),
            Err(ArborError::InvalidConfig {
                field: "groups",
                ..
            })
        ));
        assert!(lr.validate_targets(&with_groups, y.len()).is_ok());
        assert_eq!(
            lr.init_scores(&with_groups, &det, &pool).unwrap(),
            vec![0.0]
        );
        // Non-uniform intra-query weights rejected by LambdaRank::validate_targets (F1-1C).
        let bad_intra_w = [1.0_f32, 2.0, 1.0, 1.0];
        let bad_lr_data = with_groups.with_weights(&bad_intra_w);
        assert!(matches!(
            lr.validate_targets(&bad_lr_data, y.len()),
            Err(ArborError::InvalidData {
                context: "LambdaRank::weights",
                ..
            })
        ));

        let scores = [0.1_f64, 0.2, 0.3, 0.4];
        let mut gh = [GradHess::default(); 4];
        assert!(matches!(
            lr.compute_gradients(&scores, &with_groups, 1, &mut gh, &pool),
            Err(ArborError::InvalidData { .. })
        ));
    }

    // M5-T03 (leaf renewal contract via stack-allocated scratch, GOSS multipliers, monotone clamping)
    #[test]
    fn l1_and_quantile_renew_leaf_value_uses_preallocated_scratch_with_goss_and_bounds() {
        let targets_raw = [1.0_f32, 3.0, 10.0, 20.0, 50.0];
        let scores = [0.0_f64, 1.0, 2.0, 5.0, 10.0];
        // Residuals: [1.0, 2.0, 8.0, 15.0, 40.0]
        let weights = [1.0_f32, 2.0, 1.0, 1.0, 1.0];
        let goss = [1.0_f64, 1.0, 4.0, 1.0, 4.0];
        let leaf_rows = [0u32, 1, 2, 3, 4];
        let targets = TrainingTargets::new(&targets_raw).with_weights(&weights);

        let reg_unreg = RegularizationConfig::default();
        let ctx_unreg = LeafRenewalContext {
            leaf_rows: &leaf_rows,
            scores: &scores,
            targets: &targets,
            goss_multipliers: Some(&goss),
            regularization: &reg_unreg,
            parent_weight: None,
            min_bound: f64::NEG_INFINITY,
            max_bound: f64::INFINITY,
        };
        // Exact-size stack scratch (0 heap allocations!).
        let mut stack_scratch = [(0.0_f64, 0.0_f64); 6];

        // Effective weights: [1, 2, 4, 1, 4], sum = 12.
        // L1 (alpha = 0.5): threshold = 6. Cumulative: 1 (r=1), 3 (r=2), 7 (r=8) -> median = 8.0!
        let l1_val = L1Objective
            .renew_leaf_value(0.0, &ctx_unreg, &mut stack_scratch)
            .unwrap();
        assert_eq!(l1_val, 8.0);

        // Quantile(0.25): threshold = 3.0 -> exact tie at r=2 (cum=3) & r=8 -> (1-0.25)*2 + 0.25*8 = 3.5!
        let q25 = QuantileObjective::try_new(0.25).unwrap();
        let q_val = q25
            .renew_leaf_value(0.0, &ctx_unreg, &mut stack_scratch)
            .unwrap();
        assert!((q_val - 3.5).abs() < 1e-12);

        // Monotone box + max_delta_step + reg_alpha + reg_lambda + path_smooth.
        let reg_full = RegularizationConfig {
            reg_alpha: 1.5,
            reg_lambda: 0.5,
            max_delta_step: Some(6.0),
            path_smooth: 2.0,
            ..RegularizationConfig::default()
        };
        let ctx_bounded = LeafRenewalContext {
            leaf_rows: &leaf_rows,
            scores: &scores,
            targets: &targets,
            goss_multipliers: Some(&goss),
            regularization: &reg_full,
            parent_weight: Some(2.0),
            min_bound: -1.0,
            max_bound: 4.5,
        };
        let l1_bounded = BuiltinObjective::L1(L1Objective)
            .renew_leaf_value(0.0, &ctx_bounded, &mut stack_scratch)
            .unwrap();
        assert!(
            (-1.0..=4.5).contains(&l1_bounded),
            "renewed leaf value {l1_bounded} violated monotone bounds"
        );

        // Undersized stack scratch when reg_alpha > 0 must fail cleanly with ShapeMismatch.
        let mut too_small = [(0.0_f64, 0.0_f64); 5];
        assert!(matches!(
            L1Objective.renew_leaf_value(0.0, &ctx_bounded, &mut too_small),
            Err(ArborError::ShapeMismatch {
                expected: 6,
                actual: 5,
                ..
            })
        ));
    }

    #[test]
    fn multiclass_and_lambdarank_builtin_trait_dispatch_and_scratch_parity() {
        let pool = ThreadPool::new(2).unwrap();
        let det = DeterminismConfig {
            seed: 99,
            deterministic: true,
            deterministic_row_block_size: 32,
        };

        // MulticlassSoftmax: compute_all_gradients matches per-class compute_gradients bit-for-bit.
        let mc = BuiltinObjective::from_spec(ObjectiveSpec::MulticlassSoftmax { num_classes: 3 })
            .unwrap();
        let mc_y = [0.0_f32, 1.0, 2.0, 1.0, 0.0, 2.0];
        let mc_data = TrainingTargets::new(&mc_y);
        let init = mc.init_scores(&mc_data, &det, &pool).unwrap();
        assert_eq!(init.len(), 3);
        assert!(matches!(
            mc.init_scalar_score(&mc_data, &det, &pool),
            Err(ArborError::InvalidData { .. })
        ));
        let mc_scores: Vec<f64> = (0..mc_y.len() * 3)
            .map(|i| ((i % 7) as f64 - 3.0) * 0.4)
            .collect();
        let mut all_gh = vec![GradHess::default(); mc_y.len() * 3];
        mc.compute_all_gradients(&mc_scores, &mc_data, &mut all_gh, &pool)
            .unwrap();
        for k in 0..3 {
            let mut one_gh = vec![GradHess::default(); mc_y.len()];
            mc.compute_gradients(&mc_scores, &mc_data, k, &mut one_gh, &pool)
                .unwrap();
            assert_eq!(&all_gh[k * mc_y.len()..(k + 1) * mc_y.len()], &one_gh[..]);
        }
        let mc_loss = mc.eval_loss(&mc_scores, &mc_data, &det, &pool).unwrap();
        assert!(mc_loss.is_finite() && mc_loss > 0.0);

        // LambdaRank: scratch and non-scratch paths match bit-for-bit.
        let lr =
            BuiltinObjective::from_spec(ObjectiveSpec::LambdaRank { ndcg_truncation: 3 }).unwrap();
        let lr_y = [3.0_f32, 0.0, 1.0, 2.0, 0.0, 0.0];
        let lr_groups = [4u32, 2];
        let lr_data = TrainingTargets::new(&lr_y).with_groups(&lr_groups);
        let lr_scores = [0.5_f64, 1.2, -0.3, 0.8, 0.1, -0.1];
        let mut scratch = LambdaRankScratch::try_from_groups(&lr_groups, 2).unwrap();
        let mut gh_alloc = vec![GradHess::default(); lr_y.len()];
        let mut gh_scratch = vec![GradHess::default(); lr_y.len()];
        lr.compute_all_gradients(&lr_scores, &lr_data, &mut gh_alloc, &pool)
            .unwrap();
        lr.compute_all_gradients_with_scratch(
            &lr_scores,
            &lr_data,
            &mut gh_scratch,
            Some(&mut scratch),
            &pool,
        )
        .unwrap();
        assert_eq!(gh_alloc, gh_scratch);
        let l_alloc = lr.eval_loss(&lr_scores, &lr_data, &det, &pool).unwrap();
        let l_scratch = lr
            .eval_loss_with_scratch(&lr_scores, &lr_data, &det, Some(&mut scratch), &pool)
            .unwrap();
        assert_eq!(l_alloc.to_bits(), l_scratch.to_bits());
    }
}
