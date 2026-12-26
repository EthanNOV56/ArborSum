//! Extensible GBDT loss objectives and all 12 built-in objective implementations (`L2`, `L1`,
//! `Mape`, `Huber`, `Quantile`, `Poisson`, `Tweedie`, `BinaryLogLoss`, `MulticlassSoftmax`,
//! `MulticlassOva`, `LambdaRank`, `XeNdcg`).
//!
//! This module is 100% safe Rust (`#![forbid(unsafe_code)]`) and delegates all numerical
//! primitives directly to `arborsum_core::kernels::objective`.

#![forbid(unsafe_code)]

use arborsum_core::config::{
    BoostingConfig, DeterminismConfig, ObjectiveSpec, RegularizationConfig,
};
use arborsum_core::dataset::check_slice_shape;
use arborsum_core::error::{ArborError, Result};
use arborsum_core::kernels::objective::{
    compute_gamma_gradients_slice, compute_multi_quantile_gradients_for_output_slice,
    compute_multi_quantile_gradients_slice, compute_multi_rmse_gradients_for_output_slice,
    compute_multi_rmse_gradients_slice, compute_normal_nll_gradients_for_output_slice,
    compute_normal_nll_gradients_slice, eval_gamma_loss_slice, eval_multi_quantile_loss_slice,
    eval_multi_rmse_mse_slice, eval_normal_nll_loss_slice, gamma_init_score_slice,
    multi_quantile_init_scores_slice, multi_rmse_init_scores_slice, normal_nll_init_scores_slice,
    validate_multi_quantile_alphas, validate_multi_rmse_targets_slice,
    validate_strictly_positive_targets_slice,
};
use arborsum_core::kernels::{
    LambdaRankScratch, QuantileRenewalParams, binary_logloss_init_score_slice,
    compute_binary_logloss_gradients_slice, compute_huber_gradients_slice,
    compute_l1_gradients_slice, compute_l2_gradients_slice, compute_lambdarank_gradients_slice,
    compute_lambdarank_gradients_with_scratch_slice, compute_mape_gradients,
    compute_multiclass_ova_gradients, compute_multiclass_ova_gradients_for_class,
    compute_multiclass_softmax_gradients_for_class_slice,
    compute_multiclass_softmax_gradients_slice, compute_poisson_gradients_slice,
    compute_quantile_gradients_slice, compute_tweedie_gradients_slice, compute_xendcg_gradients,
    compute_xendcg_gradients_with_scratch, eval_binary_logloss_raw_slice, eval_huber_loss_slice,
    eval_l1_mae_slice, eval_l2_mse_slice, eval_mape_loss, eval_multiclass_ova_loss,
    eval_multiclass_softmax_loss_slice, eval_ndcg_loss, eval_ndcg_loss_with_scratch,
    eval_poisson_loss_slice, eval_quantile_loss_slice, eval_tweedie_loss_slice,
    huber_init_score_slice, l1_init_score_slice, l2_init_score_slice, mape_init_score,
    multiclass_ova_init_scores, multiclass_softmax_init_scores_slice, poisson_init_score_slice,
    quantile_init_score_slice, solve_regularized_weighted_quantile_in_place,
    tweedie_init_score_slice, validate_binary_targets_slice, validate_l2_targets_slice,
    validate_lambdarank_query_weights_slice, validate_lambdarank_targets_and_groups_slice,
    validate_multiclass_targets_slice, validate_non_negative_targets_slice, validate_weights_slice,
};
use arborsum_core::parallel::ThreadPool;
use arborsum_core::tree::PostTransform;
use arborsum_core::types::{FloatSlice, GradHess, GradHessF64};

/// Validated target, optional sample-weight, optional ranking-group, and optional row-index
/// view for training.
#[derive(Clone, Copy, Debug)]
pub struct TrainingTargets<'a> {
    /// Per-sample target values (`f32` or `f64`) of length `n_rows * objective.target_cols()`.
    pub targets: FloatSlice<'a>,
    /// Optional non-negative finite per-sample weights (`f32` or `f64`) of length `n_rows`.
    pub weights: Option<FloatSlice<'a>>,
    /// Optional query group row counts (required by `LambdaRank` and `XeNdcg`; rejected by
    /// non-ranking objectives).
    pub groups: Option<&'a [u32]>,
    /// Optional original row indices (`len == n_rows`) when training on a row subset
    /// (`FitOptions::with_train_rows`), enabling zero-copy auxiliary column lookups by custom
    /// objectives.
    pub row_indices: Option<&'a [u32]>,
}

impl<'a> TrainingTargets<'a> {
    /// Creates an unweighted, ungrouped `f32` target view.
    #[inline]
    pub const fn new(targets: &'a [f32]) -> Self {
        Self {
            targets: FloatSlice::F32(targets),
            weights: None,
            groups: None,
            row_indices: None,
        }
    }

    /// Creates an unweighted, ungrouped `f64` target view.
    #[inline]
    pub const fn new_f64(targets: &'a [f64]) -> Self {
        Self {
            targets: FloatSlice::F64(targets),
            weights: None,
            groups: None,
            row_indices: None,
        }
    }

    /// Creates an unweighted, ungrouped target view from a [`FloatSlice`].
    #[inline]
    pub const fn from_slice(targets: FloatSlice<'a>) -> Self {
        Self {
            targets,
            weights: None,
            groups: None,
            row_indices: None,
        }
    }

    /// Attaches optional `f32` per-sample weights.
    #[inline]
    pub const fn with_weights(mut self, weights: &'a [f32]) -> Self {
        self.weights = Some(FloatSlice::F32(weights));
        self
    }

    /// Attaches optional `f64` per-sample weights.
    #[inline]
    pub const fn with_weights_f64(mut self, weights: &'a [f64]) -> Self {
        self.weights = Some(FloatSlice::F64(weights));
        self
    }

    /// Attaches optional per-sample weights from a [`FloatSlice`].
    #[inline]
    pub const fn with_weight_slice(mut self, weights: FloatSlice<'a>) -> Self {
        self.weights = Some(weights);
        self
    }

    /// Attaches optional ranking query groups.
    #[inline]
    pub const fn with_groups(mut self, groups: &'a [u32]) -> Self {
        self.groups = Some(groups);
        self
    }

    /// Attaches optional original row indices for subset training (`with_train_rows`).
    #[inline]
    pub const fn with_row_indices(mut self, row_indices: &'a [u32]) -> Self {
        self.row_indices = Some(row_indices);
        self
    }
}

/// Reusable pre-allocated scratch buffers threaded through [`Objective`] gradient and loss
/// evaluations so stateful or sorting custom objectives allocate zero heap bytes per iteration.
#[derive(Clone, Debug, Default)]
pub struct ObjectiveScratch {
    /// Reusable `u32` permutation / index buffer.
    pub u32_buf: Vec<u32>,
    /// Reusable `f64` scalar / cumulative working buffer.
    pub f64_buf: Vec<f64>,
    /// Reusable `(f64, f64)` paired working buffer.
    pub pair_buf: Vec<(f64, f64)>,
}

impl ObjectiveScratch {
    /// Creates an empty [`ObjectiveScratch`].
    #[inline]
    pub const fn new() -> Self {
        Self {
            u32_buf: Vec::new(),
            f64_buf: Vec::new(),
            pair_buf: Vec::new(),
        }
    }

    /// Pre-allocates `u32_buf`, `f64_buf`, and `pair_buf` capacities for `n_rows` samples.
    pub fn with_capacity(n_rows: usize) -> Self {
        Self {
            u32_buf: Vec::with_capacity(n_rows),
            f64_buf: Vec::with_capacity(n_rows),
            pair_buf: Vec::with_capacity(n_rows),
        }
    }

    /// Ensures `u32_buf` has at least `len` elements and returns `&mut u32_buf[..len]`.
    #[inline]
    pub fn ensure_u32_len(&mut self, len: usize) -> &mut [u32] {
        if self.u32_buf.len() < len {
            self.u32_buf.resize(len, 0);
        }
        &mut self.u32_buf[..len]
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
        self.u32_buf.clear();
        self.f64_buf.clear();
        self.pair_buf.clear();
    }
}

/// Read-only context passed to [`Objective::renew_leaf_value`] for objectives whose optimal leaf
/// step is non-quadratic (`L1`, `Mape`, `Quantile`, `MultiQuantile`).
#[derive(Clone, Copy, Debug)]
pub struct LeafRenewalContext<'a> {
    /// Active row indices belonging to this leaf (`len >= 0`; may be empty for oblivious cells).
    pub leaf_rows: &'a [u32],
    /// Current additive training margins `f_{i, k}^{(t-1)}` (`len == n_rows * num_outputs`,
    /// row-major).
    pub scores: &'a [f64],
    /// Validated training targets and optional sample weights.
    pub targets: &'a TrainingTargets<'a>,
    /// Optional per-row GOSS weight multipliers (`len == n_rows`, `1.0` for `top_k`, `fact` for
    /// `other_k`; `None` when GOSS is inactive).
    pub goss_multipliers: Option<&'a [f64]>,
    /// Tree regularization parameters. Built-in L1 and quantile objectives use
    /// `reg_lambda` only for split selection, keeping renewal in residual units.
    pub regularization: &'a RegularizationConfig,
    /// Unshrunk parent weight for path smoothing. Absent at the root and
    /// when residual renewal does not need a parent estimate.
    pub parent_weight: Option<f64>,
    /// Closed lower monotone constraint bound for this leaf (unscaled step, before `learning_rate`).
    pub min_bound: f64,
    /// Closed upper monotone constraint bound for this leaf (unscaled step, before `learning_rate`).
    pub max_bound: f64,
    /// Zero-based output channel being renewed (`0` for scalar objectives, `0..num_outputs` for
    /// multi-output objectives such as `MultiQuantile`).
    pub output_idx: usize,
    /// Total number of raw margin outputs per row (`>= 1`).
    pub num_outputs: usize,
}

/// Extensible GBDT loss objective supporting scalar regression/classification, zero-allocation
/// regularized leaf renewal (`L1`/`Mape`/`Quantile`/`MultiQuantile`), multi-output
/// (`MulticlassSoftmax`/`MulticlassOva`/`MultiRMSE`/`MultiQuantile`/`NormalNLL`), pairwise/listwise
/// ranking (`LambdaRank`/`XeNdcg`), and zero-alloc custom objectives via [`ObjectiveScratch`].
pub trait Objective: Send + Sync + core::fmt::Debug {
    /// Canonical lowercase objective identifier.
    fn name(&self) -> &'static str;

    /// Canonical default training metric identifier for this objective.
    fn default_metric_name(&self) -> &'static str {
        self.name()
    }

    /// Number of raw margin outputs per sample (`1` for scalar tasks, `K >= 2` for multi-output).
    fn num_outputs(&self) -> usize {
        1
    }

    /// Number of target columns per sample in [`TrainingTargets::targets`] (default `1`;
    /// `MultiRMSE` returns `num_targets`, whereas `MultiQuantile`/`NormalNLL`/`Multiclass*`
    /// return `1` while `num_outputs() == K`).
    fn target_cols(&self) -> usize {
        1
    }

    /// Link transformation applied to raw additive margins during prediction.
    fn post_transform(&self) -> PostTransform {
        PostTransform::Identity
    }

    /// Validates compatibility between this objective and the full [`BoostingConfig`] upfront
    /// (allowing custom or built-in objectives to reject unsupported GOSS, boosting mode,
    /// precision, or growth policies cleanly before training starts).
    fn validate_config(&self, _config: &BoostingConfig) -> Result<()> {
        Ok(())
    }

    /// Optional one-time hook called once during workspace construction to pre-size
    /// [`ObjectiveScratch`] buffers for `n_rows` training samples so iteration-loop gradient and
    /// loss calls perform zero heap allocations.
    fn prepare_scratch(&self, _n_rows: usize, _scratch: &mut ObjectiveScratch) {}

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
        let tcols = self.target_cols().max(1);
        if !data.targets.len().is_multiple_of(tcols) {
            return Err(ArborError::InvalidData {
                context: "Objective::compute_all_gradients",
                reason: format!(
                    "targets len ({}) is not a multiple of target_cols ({tcols})",
                    data.targets.len()
                ),
            });
        }
        let n_rows = data.targets.len() / tcols;
        check_slice_shape("Objective::compute_all_gradients", out_gh.len(), n_rows, k)?;
        for out_idx in 0..k {
            let dst = &mut out_gh[out_idx * n_rows..(out_idx + 1) * n_rows];
            self.compute_gradients(scores, data, out_idx, dst, pool)?;
        }
        Ok(())
    }

    /// Zero-allocation gradient computation entry point receiving reusable [`ObjectiveScratch`].
    ///
    /// Default implementation delegates to [`Objective::compute_all_gradients`].
    fn compute_all_gradients_with_scratch(
        &self,
        scores: &[f64],
        data: &TrainingTargets<'_>,
        out_gh: &mut [GradHess],
        _scratch: &mut ObjectiveScratch,
        pool: &ThreadPool,
    ) -> Result<()> {
        self.compute_all_gradients(scores, data, out_gh, pool)
    }

    /// Computes full-precision `f64` sample-level `(grad, hess)` pairs for output `output_idx`
    /// into `out_gh[0..n_rows]` (used under `GradHessPrecision::F64`).
    ///
    /// # Errors
    ///
    /// Returns [`ArborError::InvalidConfig`] (`field: "grad_hess_precision"`) by default for
    /// custom objectives that have not implemented native `f64` gradient evaluation.
    fn compute_gradients_f64(
        &self,
        scores: &[f64],
        data: &TrainingTargets<'_>,
        output_idx: usize,
        out_gh: &mut [GradHessF64],
        pool: &ThreadPool,
    ) -> Result<()> {
        let _ = (scores, data, output_idx, out_gh, pool);
        Err(ArborError::InvalidConfig {
            field: "grad_hess_precision",
            reason: format!(
                "custom objective '{}' does not implement Objective::compute_gradients_f64 required for GradHessPrecision::F64",
                self.name()
            ),
        })
    }

    /// Computes full-precision `f64` sample-level `(grad, hess)` pairs across all
    /// `K = num_outputs()` outputs in class-major layout `out_gh[k * n_rows + row]` from
    /// row-major `scores[row * K + k]`.
    fn compute_all_gradients_f64(
        &self,
        scores: &[f64],
        data: &TrainingTargets<'_>,
        out_gh: &mut [GradHessF64],
        pool: &ThreadPool,
    ) -> Result<()> {
        let k = self.num_outputs();
        if k == 1 {
            return self.compute_gradients_f64(scores, data, 0, out_gh, pool);
        }
        let tcols = self.target_cols().max(1);
        if !data.targets.len().is_multiple_of(tcols) {
            return Err(ArborError::InvalidData {
                context: "Objective::compute_all_gradients_f64",
                reason: format!(
                    "targets len ({}) is not a multiple of target_cols ({tcols})",
                    data.targets.len()
                ),
            });
        }
        let n_rows = data.targets.len() / tcols;
        check_slice_shape(
            "Objective::compute_all_gradients_f64",
            out_gh.len(),
            n_rows,
            k,
        )?;
        for out_idx in 0..k {
            let dst = &mut out_gh[out_idx * n_rows..(out_idx + 1) * n_rows];
            self.compute_gradients_f64(scores, data, out_idx, dst, pool)?;
        }
        Ok(())
    }

    /// Zero-allocation `f64` gradient computation entry point receiving reusable
    /// [`ObjectiveScratch`].
    ///
    /// Default implementation delegates to [`Objective::compute_all_gradients_f64`].
    fn compute_all_gradients_f64_with_scratch(
        &self,
        scores: &[f64],
        data: &TrainingTargets<'_>,
        out_gh: &mut [GradHessF64],
        _scratch: &mut ObjectiveScratch,
        pool: &ThreadPool,
    ) -> Result<()> {
        self.compute_all_gradients_f64(scores, data, out_gh, pool)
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

    /// Zero-allocation training loss evaluation receiving reusable [`ObjectiveScratch`].
    ///
    /// Default implementation delegates to [`Objective::eval_loss`].
    fn eval_loss_with_scratch(
        &self,
        scores: &[f64],
        data: &TrainingTargets<'_>,
        determinism: &DeterminismConfig,
        _scratch: &mut ObjectiveScratch,
        pool: &ThreadPool,
    ) -> Result<f64> {
        self.eval_loss(scores, data, determinism, pool)
    }

    /// Returns `true` if leaf weights require post-split renewal (`L1`, `Quantile`).
    fn needs_leaf_renewal(&self) -> bool {
        self.renews_in_residual_units()
    }

    /// Return `true` when split weights and renewed values have different units.
    /// This enables parent-first renewal for smoothing and monotone separators.
    /// The renewal callback must then also accept internal nodes' row ranges.
    fn renews_in_residual_units(&self) -> bool {
        false
    }

    /// Optionally renews a node value (unscaled step, prior to `learning_rate`) using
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
fn require_groups<'a>(
    data: &TrainingTargets<'a>,
    objective_name: &'static str,
) -> Result<&'a [u32]> {
    data.groups.ok_or_else(|| ArborError::InvalidConfig {
        field: "groups",
        reason: format!("{objective_name} requires ranking query groups (groups: Some(...))"),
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
///
/// When `divide_weight_by_mape_denom` is `true`, effective sample weights are divided by
/// `max(1.0, |y_i|)` prior to GOSS multiplication (LightGBM `RegressionMAPELOSS` renewal).
fn renew_quantile_leaf_value(
    loss_scale: f64,
    alpha: f64,
    divide_weight_by_mape_denom: bool,
    ctx: &LeafRenewalContext<'_>,
    scratch: &mut [(f64, f64)],
) -> Result<f64> {
    const CTX: &str = "Objective::renew_leaf_value";
    let n_rows = ctx.targets.targets.len();
    let num_outputs = ctx.num_outputs;
    if num_outputs == 0 {
        return Err(ArborError::InvalidData {
            context: CTX,
            reason: "LeafRenewalContext::num_outputs must be >= 1, got 0".to_string(),
        });
    }
    if ctx.output_idx >= num_outputs {
        return Err(ArborError::InvalidData {
            context: CTX,
            reason: format!(
                "LeafRenewalContext::output_idx ({}) out of bounds for num_outputs={num_outputs}",
                ctx.output_idx
            ),
        });
    }
    check_slice_shape(CTX, ctx.scores.len(), n_rows, num_outputs)?;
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

    let out_idx = ctx.output_idx;
    if ctx.targets.weights.is_none()
        && ctx.goss_multipliers.is_none()
        && !divide_weight_by_mape_denom
    {
        let scores = ctx.scores;
        match ctx.targets.targets {
            FloatSlice::F32(ys) => {
                for (dst, &row_u32) in scratch[..m].iter_mut().zip(ctx.leaf_rows.iter()) {
                    let row = row_u32 as usize;
                    if row >= n_rows {
                        return Err(ArborError::InvalidData {
                            context: CTX,
                            reason: format!(
                                "leaf row index {row} out of bounds for n_rows={n_rows}"
                            ),
                        });
                    }
                    let y = f64::from(ys[row]);
                    let f = scores[row * num_outputs + out_idx];
                    if !y.is_finite() {
                        return Err(ArborError::InvalidFloat {
                            context: "targets",
                            index: row,
                            value: y,
                        });
                    }
                    if !f.is_finite() {
                        return Err(ArborError::InvalidFloat {
                            context: "scores",
                            index: row * num_outputs + out_idx,
                            value: f,
                        });
                    }
                    *dst = (y - f, 1.0);
                }
            }
            FloatSlice::F64(ys) => {
                for (dst, &row_u32) in scratch[..m].iter_mut().zip(ctx.leaf_rows.iter()) {
                    let row = row_u32 as usize;
                    if row >= n_rows {
                        return Err(ArborError::InvalidData {
                            context: CTX,
                            reason: format!(
                                "leaf row index {row} out of bounds for n_rows={n_rows}"
                            ),
                        });
                    }
                    let y = ys[row];
                    let f = scores[row * num_outputs + out_idx];
                    if !y.is_finite() {
                        return Err(ArborError::InvalidFloat {
                            context: "targets",
                            index: row,
                            value: y,
                        });
                    }
                    if !f.is_finite() {
                        return Err(ArborError::InvalidFloat {
                            context: "scores",
                            index: row * num_outputs + out_idx,
                            value: f,
                        });
                    }
                    *dst = (y - f, 1.0);
                }
            }
        }
    } else {
        for (slot_idx, &row_u32) in ctx.leaf_rows.iter().enumerate() {
            let row = row_u32 as usize;
            if row >= n_rows {
                return Err(ArborError::InvalidData {
                    context: CTX,
                    reason: format!("leaf row index {row} out of bounds for n_rows={n_rows}"),
                });
            }
            let y = ctx.targets.targets.at_f64(row);
            let f = ctx.scores[row * num_outputs + out_idx];
            if !y.is_finite() {
                return Err(ArborError::InvalidFloat {
                    context: "targets",
                    index: row,
                    value: y,
                });
            }
            if !f.is_finite() {
                return Err(ArborError::InvalidFloat {
                    context: "scores",
                    index: row * num_outputs + out_idx,
                    value: f,
                });
            }
            let w_base = match ctx.targets.weights {
                Some(ws) => {
                    let w = ws.at_f64(row);
                    if !w.is_finite() || w < 0.0 {
                        return Err(ArborError::InvalidFloat {
                            context: "weights",
                            index: row,
                            value: w,
                        });
                    }
                    w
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
            let w_eff = if divide_weight_by_mape_denom {
                (w_base / y.abs().max(1.0)) * w_goss
            } else {
                w_base * w_goss
            };
            scratch[slot_idx] = (y - f, w_eff);
        }
    }

    solve_regularized_weighted_quantile_in_place(
        scratch,
        m,
        QuantileRenewalParams {
            loss_scale,
            alpha,
            leaf_sample_count: m,
            reg_alpha: ctx.regularization.reg_alpha,
            // The split penalty is in pseudo-Hessian units. Applying the same
            // coefficient to a squared residual would depend on target units.
            reg_lambda: 0.0,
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
        validate_l2_targets_slice(data.targets, n_rows)?;
        if let Some(weights) = data.weights {
            validate_weights_slice(weights, n_rows)?;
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
        let init = l2_init_score_slice(data.targets, data.weights, determinism, pool)?;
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
        compute_l2_gradients_slice(scores, data.targets, data.weights, out_gh, pool)
    }

    fn compute_gradients_f64(
        &self,
        scores: &[f64],
        data: &TrainingTargets<'_>,
        output_idx: usize,
        out_gh: &mut [GradHessF64],
        pool: &ThreadPool,
    ) -> Result<()> {
        reject_groups(data, self.name())?;
        check_scalar_output_idx(output_idx, "L2Objective::compute_gradients_f64")?;
        compute_l2_gradients_slice(scores, data.targets, data.weights, out_gh, pool)
    }

    fn eval_loss(
        &self,
        scores: &[f64],
        data: &TrainingTargets<'_>,
        determinism: &DeterminismConfig,
        pool: &ThreadPool,
    ) -> Result<f64> {
        reject_groups(data, self.name())?;
        eval_l2_mse_slice(scores, data.targets, data.weights, determinism, pool)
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
        validate_l2_targets_slice(data.targets, n_rows)?;
        if let Some(weights) = data.weights {
            validate_weights_slice(weights, n_rows)?;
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
        let init = l1_init_score_slice(data.targets, data.weights, determinism, pool)?;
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
        compute_l1_gradients_slice(scores, data.targets, data.weights, out_gh, pool)
    }

    fn compute_gradients_f64(
        &self,
        scores: &[f64],
        data: &TrainingTargets<'_>,
        output_idx: usize,
        out_gh: &mut [GradHessF64],
        pool: &ThreadPool,
    ) -> Result<()> {
        reject_groups(data, self.name())?;
        check_scalar_output_idx(output_idx, "L1Objective::compute_gradients_f64")?;
        compute_l1_gradients_slice(scores, data.targets, data.weights, out_gh, pool)
    }

    fn eval_loss(
        &self,
        scores: &[f64],
        data: &TrainingTargets<'_>,
        determinism: &DeterminismConfig,
        pool: &ThreadPool,
    ) -> Result<f64> {
        reject_groups(data, self.name())?;
        eval_l1_mae_slice(scores, data.targets, data.weights, determinism, pool)
    }

    #[inline]
    fn renews_in_residual_units(&self) -> bool {
        true
    }

    fn renew_leaf_value(
        &self,
        _current_leaf_value: f64,
        ctx: &LeafRenewalContext<'_>,
        scratch: &mut [(f64, f64)],
    ) -> Result<f64> {
        renew_quantile_leaf_value(2.0, 0.5, false, ctx, scratch)
    }
}

/// Mean absolute percentage error (`MAPE`) regression objective (`PostTransform::Identity`) with
/// `max(1.0, |y_i|)` denominator guard and exact zero-allocation weighted median leaf renewal.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct MapeObjective;

impl Objective for MapeObjective {
    #[inline]
    fn name(&self) -> &'static str {
        "mape"
    }

    #[inline]
    fn post_transform(&self) -> PostTransform {
        PostTransform::Identity
    }

    fn validate_targets(&self, data: &TrainingTargets<'_>, n_rows: usize) -> Result<()> {
        reject_groups(data, self.name())?;
        validate_l2_targets_slice(data.targets, n_rows)?;
        if let Some(weights) = data.weights {
            validate_weights_slice(weights, n_rows)?;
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
        let init = mape_init_score(data.targets, data.weights, determinism, pool)?;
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
        check_scalar_output_idx(output_idx, "MapeObjective::compute_gradients")?;
        compute_mape_gradients(scores, data.targets, data.weights, out_gh, pool)
    }

    fn compute_gradients_f64(
        &self,
        scores: &[f64],
        data: &TrainingTargets<'_>,
        output_idx: usize,
        out_gh: &mut [GradHessF64],
        pool: &ThreadPool,
    ) -> Result<()> {
        reject_groups(data, self.name())?;
        check_scalar_output_idx(output_idx, "MapeObjective::compute_gradients_f64")?;
        compute_mape_gradients(scores, data.targets, data.weights, out_gh, pool)
    }

    fn eval_loss(
        &self,
        scores: &[f64],
        data: &TrainingTargets<'_>,
        determinism: &DeterminismConfig,
        pool: &ThreadPool,
    ) -> Result<f64> {
        reject_groups(data, self.name())?;
        eval_mape_loss(scores, data.targets, data.weights, determinism, pool)
    }

    #[inline]
    fn renews_in_residual_units(&self) -> bool {
        true
    }

    fn renew_leaf_value(
        &self,
        _current_leaf_value: f64,
        ctx: &LeafRenewalContext<'_>,
        scratch: &mut [(f64, f64)],
    ) -> Result<f64> {
        renew_quantile_leaf_value(2.0, 0.5, true, ctx, scratch)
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
        validate_l2_targets_slice(data.targets, n_rows)?;
        if let Some(weights) = data.weights {
            validate_weights_slice(weights, n_rows)?;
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
        let init =
            huber_init_score_slice(data.targets, data.weights, self.delta, determinism, pool)?;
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
        compute_huber_gradients_slice(scores, data.targets, data.weights, self.delta, out_gh, pool)
    }

    fn compute_gradients_f64(
        &self,
        scores: &[f64],
        data: &TrainingTargets<'_>,
        output_idx: usize,
        out_gh: &mut [GradHessF64],
        pool: &ThreadPool,
    ) -> Result<()> {
        reject_groups(data, self.name())?;
        check_scalar_output_idx(output_idx, "HuberObjective::compute_gradients_f64")?;
        compute_huber_gradients_slice(scores, data.targets, data.weights, self.delta, out_gh, pool)
    }

    fn eval_loss(
        &self,
        scores: &[f64],
        data: &TrainingTargets<'_>,
        determinism: &DeterminismConfig,
        pool: &ThreadPool,
    ) -> Result<f64> {
        reject_groups(data, self.name())?;
        eval_huber_loss_slice(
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
        validate_l2_targets_slice(data.targets, n_rows)?;
        if let Some(weights) = data.weights {
            validate_weights_slice(weights, n_rows)?;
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
        let init =
            quantile_init_score_slice(data.targets, data.weights, self.alpha, determinism, pool)?;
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
        compute_quantile_gradients_slice(
            scores,
            data.targets,
            data.weights,
            self.alpha,
            out_gh,
            pool,
        )
    }

    fn compute_gradients_f64(
        &self,
        scores: &[f64],
        data: &TrainingTargets<'_>,
        output_idx: usize,
        out_gh: &mut [GradHessF64],
        pool: &ThreadPool,
    ) -> Result<()> {
        reject_groups(data, self.name())?;
        check_scalar_output_idx(output_idx, "QuantileObjective::compute_gradients_f64")?;
        compute_quantile_gradients_slice(
            scores,
            data.targets,
            data.weights,
            self.alpha,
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
        eval_quantile_loss_slice(
            scores,
            data.targets,
            data.weights,
            self.alpha,
            determinism,
            pool,
        )
    }

    #[inline]
    fn renews_in_residual_units(&self) -> bool {
        true
    }

    fn renew_leaf_value(
        &self,
        _current_leaf_value: f64,
        ctx: &LeafRenewalContext<'_>,
        scratch: &mut [(f64, f64)],
    ) -> Result<f64> {
        ObjectiveSpec::Quantile { alpha: self.alpha }.validate()?;
        renew_quantile_leaf_value(1.0, self.alpha, false, ctx, scratch)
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
        validate_non_negative_targets_slice(data.targets, n_rows, "Poisson::targets")?;
        if let Some(weights) = data.weights {
            validate_weights_slice(weights, n_rows)?;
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
        let init = poisson_init_score_slice(data.targets, data.weights, determinism, pool)?;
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
        compute_poisson_gradients_slice(scores, data.targets, data.weights, out_gh, pool)
    }

    fn compute_gradients_f64(
        &self,
        scores: &[f64],
        data: &TrainingTargets<'_>,
        output_idx: usize,
        out_gh: &mut [GradHessF64],
        pool: &ThreadPool,
    ) -> Result<()> {
        ObjectiveSpec::Poisson {
            max_delta_step: self.max_delta_step,
        }
        .validate()?;
        reject_groups(data, self.name())?;
        check_scalar_output_idx(output_idx, "PoissonObjective::compute_gradients_f64")?;
        compute_poisson_gradients_slice(scores, data.targets, data.weights, out_gh, pool)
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
        eval_poisson_loss_slice(scores, data.targets, data.weights, determinism, pool)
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
        validate_non_negative_targets_slice(data.targets, n_rows, "Tweedie::targets")?;
        if let Some(weights) = data.weights {
            validate_weights_slice(weights, n_rows)?;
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
        let init = tweedie_init_score_slice(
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
        compute_tweedie_gradients_slice(
            scores,
            data.targets,
            data.weights,
            self.variance_power,
            out_gh,
            pool,
        )
    }

    fn compute_gradients_f64(
        &self,
        scores: &[f64],
        data: &TrainingTargets<'_>,
        output_idx: usize,
        out_gh: &mut [GradHessF64],
        pool: &ThreadPool,
    ) -> Result<()> {
        reject_groups(data, self.name())?;
        check_scalar_output_idx(output_idx, "TweedieObjective::compute_gradients_f64")?;
        compute_tweedie_gradients_slice(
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
        eval_tweedie_loss_slice(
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
        validate_binary_targets_slice(data.targets, n_rows)?;
        if let Some(weights) = data.weights {
            validate_weights_slice(weights, n_rows)?;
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
        let init = binary_logloss_init_score_slice(data.targets, data.weights, determinism, pool)?;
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
        compute_binary_logloss_gradients_slice(scores, data.targets, data.weights, out_gh, pool)
    }

    fn compute_gradients_f64(
        &self,
        scores: &[f64],
        data: &TrainingTargets<'_>,
        output_idx: usize,
        out_gh: &mut [GradHessF64],
        pool: &ThreadPool,
    ) -> Result<()> {
        reject_groups(data, self.name())?;
        check_scalar_output_idx(output_idx, "BinaryLogLossObjective::compute_gradients_f64")?;
        compute_binary_logloss_gradients_slice(scores, data.targets, data.weights, out_gh, pool)
    }

    fn eval_loss(
        &self,
        scores: &[f64],
        data: &TrainingTargets<'_>,
        determinism: &DeterminismConfig,
        pool: &ThreadPool,
    ) -> Result<f64> {
        reject_groups(data, self.name())?;
        eval_binary_logloss_raw_slice(scores, data.targets, data.weights, determinism, pool)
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
        ObjectiveSpec::MulticlassSoftmax {
            num_classes: self.num_classes,
        }
        .validate()?;
        reject_groups(data, self.name())?;
        validate_multiclass_targets_slice(data.targets, n_rows, self.num_classes)?;
        if let Some(weights) = data.weights {
            validate_weights_slice(weights, n_rows)?;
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
        multiclass_softmax_init_scores_slice(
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
        compute_multiclass_softmax_gradients_for_class_slice(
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
        compute_multiclass_softmax_gradients_slice(
            scores,
            data.targets,
            data.weights,
            self.num_classes,
            out_gh,
            pool,
        )
    }

    fn compute_gradients_f64(
        &self,
        scores: &[f64],
        data: &TrainingTargets<'_>,
        output_idx: usize,
        out_gh: &mut [GradHessF64],
        pool: &ThreadPool,
    ) -> Result<()> {
        reject_groups(data, self.name())?;
        compute_multiclass_softmax_gradients_for_class_slice(
            scores,
            data.targets,
            data.weights,
            self.num_classes,
            output_idx,
            out_gh,
            pool,
        )
    }

    fn compute_all_gradients_f64(
        &self,
        scores: &[f64],
        data: &TrainingTargets<'_>,
        out_gh: &mut [GradHessF64],
        pool: &ThreadPool,
    ) -> Result<()> {
        reject_groups(data, self.name())?;
        compute_multiclass_softmax_gradients_slice(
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
        eval_multiclass_softmax_loss_slice(
            scores,
            data.targets,
            data.weights,
            self.num_classes,
            determinism,
            pool,
        )
    }
}

/// Multiclass one-vs-all independent binary logistic cross-entropy objective
/// (`PostTransform::Sigmoid`, `num_classes >= 3`) with `0`-ULP per-class parity against `K`
/// independent [`BinaryLogLossObjective`] boosters.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct MulticlassOvaObjective {
    /// Number of target classes (`>= 3`).
    pub num_classes: u32,
}

impl MulticlassOvaObjective {
    /// Constructs a validated [`MulticlassOvaObjective`], rejecting `num_classes < 3`.
    ///
    /// # Errors
    ///
    /// Returns [`ArborError::InvalidConfig`] when `num_classes < 3`.
    pub fn try_new(num_classes: u32) -> Result<Self> {
        ObjectiveSpec::MulticlassOva { num_classes }.validate()?;
        Ok(Self { num_classes })
    }
}

impl Objective for MulticlassOvaObjective {
    #[inline]
    fn name(&self) -> &'static str {
        "multiclass_ova"
    }

    #[inline]
    fn default_metric_name(&self) -> &'static str {
        "multiclass_ova"
    }

    #[inline]
    fn num_outputs(&self) -> usize {
        self.num_classes as usize
    }

    #[inline]
    fn post_transform(&self) -> PostTransform {
        PostTransform::Sigmoid
    }

    fn validate_targets(&self, data: &TrainingTargets<'_>, n_rows: usize) -> Result<()> {
        ObjectiveSpec::MulticlassOva {
            num_classes: self.num_classes,
        }
        .validate()?;
        reject_groups(data, self.name())?;
        validate_multiclass_targets_slice(data.targets, n_rows, self.num_classes)?;
        if let Some(weights) = data.weights {
            validate_weights_slice(weights, n_rows)?;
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
        multiclass_ova_init_scores(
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
        compute_multiclass_ova_gradients_for_class(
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
        compute_multiclass_ova_gradients(
            scores,
            data.targets,
            data.weights,
            self.num_classes,
            out_gh,
            pool,
        )
    }

    fn compute_gradients_f64(
        &self,
        scores: &[f64],
        data: &TrainingTargets<'_>,
        output_idx: usize,
        out_gh: &mut [GradHessF64],
        pool: &ThreadPool,
    ) -> Result<()> {
        reject_groups(data, self.name())?;
        compute_multiclass_ova_gradients_for_class(
            scores,
            data.targets,
            data.weights,
            self.num_classes,
            output_idx,
            out_gh,
            pool,
        )
    }

    fn compute_all_gradients_f64(
        &self,
        scores: &[f64],
        data: &TrainingTargets<'_>,
        out_gh: &mut [GradHessF64],
        pool: &ThreadPool,
    ) -> Result<()> {
        reject_groups(data, self.name())?;
        compute_multiclass_ova_gradients(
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
        eval_multiclass_ova_loss(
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

    /// Zero-allocation `f32` gradient computation reusing pre-allocated [`LambdaRankScratch`].
    pub fn compute_gradients_with_scratch(
        &self,
        scores: &[f64],
        data: &TrainingTargets<'_>,
        out_gh: &mut [GradHess],
        scratch: &mut LambdaRankScratch,
        pool: &ThreadPool,
    ) -> Result<()> {
        let groups = require_groups(data, "LambdaRank")?;
        compute_lambdarank_gradients_with_scratch_slice(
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

    /// Zero-allocation `f64` gradient computation reusing pre-allocated [`LambdaRankScratch`].
    pub fn compute_gradients_with_scratch_f64(
        &self,
        scores: &[f64],
        data: &TrainingTargets<'_>,
        out_gh: &mut [GradHessF64],
        scratch: &mut LambdaRankScratch,
        pool: &ThreadPool,
    ) -> Result<()> {
        let groups = require_groups(data, "LambdaRank")?;
        compute_lambdarank_gradients_with_scratch_slice(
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
        let groups = require_groups(data, "LambdaRank")?;
        eval_ndcg_loss_with_scratch(
            scores,
            data.targets,
            data.weights,
            groups,
            Some(self.ndcg_truncation),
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
        let groups = require_groups(data, "LambdaRank")?;
        let _max_group_len =
            validate_lambdarank_targets_and_groups_slice(data.targets, groups, n_rows)?;
        if let Some(weights) = data.weights {
            validate_lambdarank_query_weights_slice(weights, groups, n_rows)?;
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
        let groups = require_groups(data, "LambdaRank")?;
        compute_lambdarank_gradients_slice(
            scores,
            data.targets,
            data.weights,
            groups,
            self.ndcg_truncation,
            out_gh,
            pool,
        )
    }

    fn compute_gradients_f64(
        &self,
        scores: &[f64],
        data: &TrainingTargets<'_>,
        output_idx: usize,
        out_gh: &mut [GradHessF64],
        pool: &ThreadPool,
    ) -> Result<()> {
        check_scalar_output_idx(output_idx, "LambdaRankObjective::compute_gradients_f64")?;
        let groups = require_groups(data, "LambdaRank")?;
        compute_lambdarank_gradients_slice(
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
        let groups = require_groups(data, "LambdaRank")?;
        eval_ndcg_loss(
            scores,
            data.targets,
            data.weights,
            groups,
            Some(self.ndcg_truncation),
            determinism,
            pool,
        )
    }
}

/// Listwise cross-entropy NDCG (`XeNdcg`) ranking objective (Bruch 2020 / LightGBM `rank_xendcg`)
/// using the cancellation-free argmax-split 3rd-order Neumann preconditioner and stateless
/// per-query deterministic RNG (`0`-ULP `1T == NT`).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct XeNdcgObjective {
    /// Optional NDCG evaluation truncation cutoff (`Some(k >= 1)` or `None` for full-group NDCG).
    pub ndcg_truncation: Option<u32>,
}

impl XeNdcgObjective {
    /// Constructs a validated [`XeNdcgObjective`], rejecting `Some(0)`.
    ///
    /// # Errors
    ///
    /// Returns [`ArborError::InvalidConfig`] when `ndcg_truncation == Some(0)`.
    pub fn try_new(ndcg_truncation: Option<u32>) -> Result<Self> {
        ObjectiveSpec::XeNdcg { ndcg_truncation }.validate()?;
        Ok(Self { ndcg_truncation })
    }

    /// Zero-allocation `f32` XE-NDCG gradient computation reusing pre-allocated
    /// [`LambdaRankScratch`] with explicit `(seed, iter_idx)` for stateless `1T == NT` parity.
    ///
    /// # Errors
    ///
    /// Returns an error on invalid groups, targets, weights, or undersized scratch/output slices.
    #[allow(clippy::too_many_arguments)]
    pub fn compute_gradients_with_scratch(
        &self,
        scores: &[f64],
        data: &TrainingTargets<'_>,
        seed: u64,
        iter_idx: u64,
        out_gh: &mut [GradHess],
        scratch: &mut LambdaRankScratch,
        pool: &ThreadPool,
    ) -> Result<()> {
        let groups = require_groups(data, "XeNdcg")?;
        compute_xendcg_gradients_with_scratch(
            scores,
            data.targets,
            data.weights,
            groups,
            seed,
            iter_idx,
            out_gh,
            scratch,
            pool,
        )
    }

    /// Zero-allocation `f64` XE-NDCG gradient computation reusing pre-allocated
    /// [`LambdaRankScratch`] with explicit `(seed, iter_idx)` for stateless `1T == NT` parity.
    ///
    /// # Errors
    ///
    /// Returns an error on invalid groups, targets, weights, or undersized scratch/output slices.
    #[allow(clippy::too_many_arguments)]
    pub fn compute_gradients_with_scratch_f64(
        &self,
        scores: &[f64],
        data: &TrainingTargets<'_>,
        seed: u64,
        iter_idx: u64,
        out_gh: &mut [GradHessF64],
        scratch: &mut LambdaRankScratch,
        pool: &ThreadPool,
    ) -> Result<()> {
        let groups = require_groups(data, "XeNdcg")?;
        compute_xendcg_gradients_with_scratch(
            scores,
            data.targets,
            data.weights,
            groups,
            seed,
            iter_idx,
            out_gh,
            scratch,
            pool,
        )
    }

    /// Zero-allocation loss evaluation (`1.0 - weighted_mean_NDCG`) reusing [`LambdaRankScratch`].
    ///
    /// # Errors
    ///
    /// Returns an error on invalid groups, targets, weights, or undersized scratch.
    pub fn eval_loss_with_scratch(
        &self,
        scores: &[f64],
        data: &TrainingTargets<'_>,
        determinism: &DeterminismConfig,
        scratch: &mut LambdaRankScratch,
        pool: &ThreadPool,
    ) -> Result<f64> {
        let groups = require_groups(data, "XeNdcg")?;
        eval_ndcg_loss_with_scratch(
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

impl Objective for XeNdcgObjective {
    #[inline]
    fn name(&self) -> &'static str {
        "xendcg"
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
        ObjectiveSpec::XeNdcg {
            ndcg_truncation: self.ndcg_truncation,
        }
        .validate()?;
        let groups = require_groups(data, "XeNdcg")?;
        let _max_group_len =
            validate_lambdarank_targets_and_groups_slice(data.targets, groups, n_rows)?;
        if let Some(weights) = data.weights {
            validate_lambdarank_query_weights_slice(weights, groups, n_rows)?;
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
        check_scalar_output_idx(output_idx, "XeNdcgObjective::compute_gradients")?;
        let groups = require_groups(data, "XeNdcg")?;
        compute_xendcg_gradients(
            scores,
            data.targets,
            data.weights,
            groups,
            0,
            0,
            out_gh,
            pool,
        )
    }

    fn compute_gradients_f64(
        &self,
        scores: &[f64],
        data: &TrainingTargets<'_>,
        output_idx: usize,
        out_gh: &mut [GradHessF64],
        pool: &ThreadPool,
    ) -> Result<()> {
        check_scalar_output_idx(output_idx, "XeNdcgObjective::compute_gradients_f64")?;
        let groups = require_groups(data, "XeNdcg")?;
        compute_xendcg_gradients(
            scores,
            data.targets,
            data.weights,
            groups,
            0,
            0,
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
        let groups = require_groups(data, "XeNdcg")?;
        eval_ndcg_loss(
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

/// Clamped log-link `Gamma` regression objective (`PostTransform::Exp`, strictly positive
/// targets `y_i > 0.0`).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct GammaObjective;

impl Objective for GammaObjective {
    #[inline]
    fn name(&self) -> &'static str {
        "gamma"
    }

    #[inline]
    fn default_metric_name(&self) -> &'static str {
        "gamma_deviance"
    }

    #[inline]
    fn post_transform(&self) -> PostTransform {
        PostTransform::Exp
    }

    fn validate_targets(&self, data: &TrainingTargets<'_>, n_rows: usize) -> Result<()> {
        reject_groups(data, self.name())?;
        validate_strictly_positive_targets_slice(data.targets, n_rows, "Gamma::targets")?;
        if let Some(weights) = data.weights {
            validate_weights_slice(weights, n_rows)?;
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
        let init = gamma_init_score_slice(data.targets, data.weights, determinism, pool)?;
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
        check_scalar_output_idx(output_idx, "GammaObjective::compute_gradients")?;
        compute_gamma_gradients_slice(scores, data.targets, data.weights, out_gh, pool)
    }

    fn compute_gradients_f64(
        &self,
        scores: &[f64],
        data: &TrainingTargets<'_>,
        output_idx: usize,
        out_gh: &mut [GradHessF64],
        pool: &ThreadPool,
    ) -> Result<()> {
        reject_groups(data, self.name())?;
        check_scalar_output_idx(output_idx, "GammaObjective::compute_gradients_f64")?;
        compute_gamma_gradients_slice(scores, data.targets, data.weights, out_gh, pool)
    }

    fn eval_loss(
        &self,
        scores: &[f64],
        data: &TrainingTargets<'_>,
        determinism: &DeterminismConfig,
        pool: &ThreadPool,
    ) -> Result<f64> {
        reject_groups(data, self.name())?;
        eval_gamma_loss_slice(scores, data.targets, data.weights, determinism, pool)
    }
}

/// Multi-target squared error (`MultiRMSE`) regression objective (`target_cols = K`,
/// `num_outputs = K`, `K >= 2`, `PostTransform::Identity`) expecting contiguous row-major targets
/// of shape `(n_rows, K)`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct MultiRmseObjective {
    /// Number of regression target columns (`>= 2`).
    pub num_targets: usize,
}

impl MultiRmseObjective {
    /// Constructs a validated [`MultiRmseObjective`], rejecting `num_targets < 2`.
    pub fn try_new(num_targets: usize) -> Result<Self> {
        ObjectiveSpec::MultiRMSE { num_targets }.validate()?;
        Ok(Self { num_targets })
    }
}

impl Objective for MultiRmseObjective {
    #[inline]
    fn name(&self) -> &'static str {
        "multi_rmse"
    }

    #[inline]
    fn default_metric_name(&self) -> &'static str {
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

    #[inline]
    fn post_transform(&self) -> PostTransform {
        PostTransform::Identity
    }

    fn validate_targets(&self, data: &TrainingTargets<'_>, n_rows: usize) -> Result<()> {
        ObjectiveSpec::MultiRMSE {
            num_targets: self.num_targets,
        }
        .validate()?;
        reject_groups(data, self.name())?;
        validate_multi_rmse_targets_slice(data.targets, n_rows, self.num_targets)?;
        if let Some(weights) = data.weights {
            validate_weights_slice(weights, n_rows)?;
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
        multi_rmse_init_scores_slice(
            data.targets,
            data.weights,
            self.num_targets,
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
        compute_multi_rmse_gradients_for_output_slice(
            scores,
            data.targets,
            data.weights,
            self.num_targets,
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
        compute_multi_rmse_gradients_slice(
            scores,
            data.targets,
            data.weights,
            self.num_targets,
            out_gh,
            pool,
        )
    }

    fn compute_gradients_f64(
        &self,
        scores: &[f64],
        data: &TrainingTargets<'_>,
        output_idx: usize,
        out_gh: &mut [GradHessF64],
        pool: &ThreadPool,
    ) -> Result<()> {
        reject_groups(data, self.name())?;
        compute_multi_rmse_gradients_for_output_slice(
            scores,
            data.targets,
            data.weights,
            self.num_targets,
            output_idx,
            out_gh,
            pool,
        )
    }

    fn compute_all_gradients_f64(
        &self,
        scores: &[f64],
        data: &TrainingTargets<'_>,
        out_gh: &mut [GradHessF64],
        pool: &ThreadPool,
    ) -> Result<()> {
        reject_groups(data, self.name())?;
        compute_multi_rmse_gradients_slice(
            scores,
            data.targets,
            data.weights,
            self.num_targets,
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
        eval_multi_rmse_mse_slice(
            scores,
            data.targets,
            data.weights,
            self.num_targets,
            determinism,
            pool,
        )
    }
}

/// Simultaneous multi-quantile (`MultiQuantile`) pinball objective (`target_cols = 1`,
/// `num_outputs = alphas.len()`, `PostTransform::Identity`) with zero-allocation per-`alpha_k`
/// regularized weighted quantile leaf renewal.
#[derive(Clone, Debug, PartialEq)]
pub struct MultiQuantileObjective {
    /// Strictly ascending target quantiles in `(0.0, 1.0)`.
    pub alphas: Vec<f64>,
}

impl MultiQuantileObjective {
    /// Constructs a validated [`MultiQuantileObjective`], rejecting empty, out-of-range, or
    /// non-strictly-ascending `alphas`.
    pub fn try_new(alphas: Vec<f64>) -> Result<Self> {
        validate_multi_quantile_alphas(&alphas)?;
        Ok(Self { alphas })
    }
}

impl Objective for MultiQuantileObjective {
    #[inline]
    fn name(&self) -> &'static str {
        "multi_quantile"
    }

    #[inline]
    fn default_metric_name(&self) -> &'static str {
        "multi_pinball"
    }

    #[inline]
    fn num_outputs(&self) -> usize {
        self.alphas.len()
    }

    #[inline]
    fn target_cols(&self) -> usize {
        1
    }

    #[inline]
    fn post_transform(&self) -> PostTransform {
        PostTransform::Identity
    }

    fn validate_targets(&self, data: &TrainingTargets<'_>, n_rows: usize) -> Result<()> {
        validate_multi_quantile_alphas(&self.alphas)?;
        reject_groups(data, self.name())?;
        validate_l2_targets_slice(data.targets, n_rows)?;
        if let Some(weights) = data.weights {
            validate_weights_slice(weights, n_rows)?;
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
        multi_quantile_init_scores_slice(
            data.targets,
            data.weights,
            &self.alphas,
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
        compute_multi_quantile_gradients_for_output_slice(
            scores,
            data.targets,
            data.weights,
            &self.alphas,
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
        compute_multi_quantile_gradients_slice(
            scores,
            data.targets,
            data.weights,
            &self.alphas,
            out_gh,
            pool,
        )
    }

    fn compute_gradients_f64(
        &self,
        scores: &[f64],
        data: &TrainingTargets<'_>,
        output_idx: usize,
        out_gh: &mut [GradHessF64],
        pool: &ThreadPool,
    ) -> Result<()> {
        reject_groups(data, self.name())?;
        compute_multi_quantile_gradients_for_output_slice(
            scores,
            data.targets,
            data.weights,
            &self.alphas,
            output_idx,
            out_gh,
            pool,
        )
    }

    fn compute_all_gradients_f64(
        &self,
        scores: &[f64],
        data: &TrainingTargets<'_>,
        out_gh: &mut [GradHessF64],
        pool: &ThreadPool,
    ) -> Result<()> {
        reject_groups(data, self.name())?;
        compute_multi_quantile_gradients_slice(
            scores,
            data.targets,
            data.weights,
            &self.alphas,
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
        eval_multi_quantile_loss_slice(
            scores,
            data.targets,
            data.weights,
            &self.alphas,
            determinism,
            pool,
        )
    }

    #[inline]
    fn renews_in_residual_units(&self) -> bool {
        true
    }

    fn renew_leaf_value(
        &self,
        _current_leaf_value: f64,
        ctx: &LeafRenewalContext<'_>,
        scratch: &mut [(f64, f64)],
    ) -> Result<f64> {
        validate_multi_quantile_alphas(&self.alphas)?;
        let alpha = *self
            .alphas
            .get(ctx.output_idx)
            .ok_or_else(|| ArborError::InvalidData {
                context: "MultiQuantileObjective::renew_leaf_value",
                reason: format!(
                    "output_idx ({}) out of bounds for alphas.len()={}",
                    ctx.output_idx,
                    self.alphas.len()
                ),
            })?;
        renew_quantile_leaf_value(1.0, alpha, false, ctx, scratch)
    }
}

/// Distributional heteroscedastic Gaussian negative log-likelihood (`NormalNLL`) objective
/// (`target_cols = 1`, `num_outputs = 2` for `[mu, log_sigma]`, `PostTransform::Identity`) with
/// `log_sigma` clamping `[-15.0, 15.0]` and exact positive Hessian floors.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct NormalNllObjective;

impl Objective for NormalNllObjective {
    #[inline]
    fn name(&self) -> &'static str {
        "normal_nll"
    }

    #[inline]
    fn default_metric_name(&self) -> &'static str {
        "normal_nll"
    }

    #[inline]
    fn num_outputs(&self) -> usize {
        2
    }

    #[inline]
    fn target_cols(&self) -> usize {
        1
    }

    #[inline]
    fn post_transform(&self) -> PostTransform {
        PostTransform::Identity
    }

    fn validate_targets(&self, data: &TrainingTargets<'_>, n_rows: usize) -> Result<()> {
        reject_groups(data, self.name())?;
        validate_l2_targets_slice(data.targets, n_rows)?;
        if let Some(weights) = data.weights {
            validate_weights_slice(weights, n_rows)?;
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
        normal_nll_init_scores_slice(data.targets, data.weights, determinism, pool)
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
        compute_normal_nll_gradients_for_output_slice(
            scores,
            data.targets,
            data.weights,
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
        compute_normal_nll_gradients_slice(scores, data.targets, data.weights, out_gh, pool)
    }

    fn compute_gradients_f64(
        &self,
        scores: &[f64],
        data: &TrainingTargets<'_>,
        output_idx: usize,
        out_gh: &mut [GradHessF64],
        pool: &ThreadPool,
    ) -> Result<()> {
        reject_groups(data, self.name())?;
        compute_normal_nll_gradients_for_output_slice(
            scores,
            data.targets,
            data.weights,
            output_idx,
            out_gh,
            pool,
        )
    }

    fn compute_all_gradients_f64(
        &self,
        scores: &[f64],
        data: &TrainingTargets<'_>,
        out_gh: &mut [GradHessF64],
        pool: &ThreadPool,
    ) -> Result<()> {
        reject_groups(data, self.name())?;
        compute_normal_nll_gradients_slice(scores, data.targets, data.weights, out_gh, pool)
    }

    fn eval_loss(
        &self,
        scores: &[f64],
        data: &TrainingTargets<'_>,
        determinism: &DeterminismConfig,
        pool: &ThreadPool,
    ) -> Result<f64> {
        reject_groups(data, self.name())?;
        eval_normal_nll_loss_slice(scores, data.targets, data.weights, determinism, pool)
    }
}

/// Validates that `spec` is a supported built-in [`ObjectiveSpec`] (`L2`, `L1`, `Mape`, `Huber`,
/// `Quantile`, `Poisson`, `Tweedie`, `Gamma`, `BinaryLogLoss`, `MulticlassSoftmax`,
/// `MulticlassOva`, `MultiRMSE`, `MultiQuantile`, `NormalNLL`, `LambdaRank`, `XeNdcg`).
pub fn validate_supported_objective(spec: ObjectiveSpec) -> Result<()> {
    spec.validate()
}

/// Instantiates a boxed [`Objective`] implementation for any validated [`ObjectiveSpec`].
pub fn objective_from_spec(spec: ObjectiveSpec) -> Result<Box<dyn Objective>> {
    spec.validate()?;
    match spec {
        ObjectiveSpec::L2 => Ok(Box::new(L2Objective)),
        ObjectiveSpec::L1 => Ok(Box::new(L1Objective)),
        ObjectiveSpec::Mape => Ok(Box::new(MapeObjective)),
        ObjectiveSpec::Huber { delta } => Ok(Box::new(HuberObjective { delta })),
        ObjectiveSpec::Quantile { alpha } => Ok(Box::new(QuantileObjective { alpha })),
        ObjectiveSpec::Poisson { max_delta_step } => {
            Ok(Box::new(PoissonObjective { max_delta_step }))
        }
        ObjectiveSpec::Tweedie { variance_power } => {
            Ok(Box::new(TweedieObjective { variance_power }))
        }
        ObjectiveSpec::Gamma => Ok(Box::new(GammaObjective)),
        ObjectiveSpec::BinaryLogLoss => Ok(Box::new(BinaryLogLossObjective)),
        ObjectiveSpec::MulticlassSoftmax { num_classes } => {
            Ok(Box::new(MulticlassSoftmaxObjective { num_classes }))
        }
        ObjectiveSpec::MulticlassOva { num_classes } => {
            Ok(Box::new(MulticlassOvaObjective { num_classes }))
        }
        ObjectiveSpec::MultiRMSE { num_targets } => {
            Ok(Box::new(MultiRmseObjective { num_targets }))
        }
        ObjectiveSpec::MultiQuantile { alphas } => Ok(Box::new(MultiQuantileObjective { alphas })),
        ObjectiveSpec::NormalNLL => Ok(Box::new(NormalNllObjective)),
        ObjectiveSpec::LambdaRank { ndcg_truncation } => {
            Ok(Box::new(LambdaRankObjective { ndcg_truncation }))
        }
        ObjectiveSpec::XeNdcg { ndcg_truncation } => {
            Ok(Box::new(XeNdcgObjective { ndcg_truncation }))
        }
    }
}

/// Zero-allocation static-dispatch enum over all 16 built-in objectives used inside `GbdtWorkspace`.
#[derive(Clone, Debug, PartialEq)]
pub(crate) enum BuiltinObjective {
    L2(L2Objective),
    L1(L1Objective),
    Mape(MapeObjective),
    Huber(HuberObjective),
    Quantile(QuantileObjective),
    Poisson(PoissonObjective),
    Tweedie(TweedieObjective),
    Gamma(GammaObjective),
    BinaryLogLoss(BinaryLogLossObjective),
    MulticlassSoftmax(MulticlassSoftmaxObjective),
    MulticlassOva(MulticlassOvaObjective),
    MultiRmse(MultiRmseObjective),
    MultiQuantile(MultiQuantileObjective),
    NormalNll(NormalNllObjective),
    LambdaRank(LambdaRankObjective),
    XeNdcg(XeNdcgObjective),
}

impl BuiltinObjective {
    #[inline]
    pub(crate) fn from_spec(spec: ObjectiveSpec) -> Result<Self> {
        spec.validate()?;
        match spec {
            ObjectiveSpec::L2 => Ok(Self::L2(L2Objective)),
            ObjectiveSpec::L1 => Ok(Self::L1(L1Objective)),
            ObjectiveSpec::Mape => Ok(Self::Mape(MapeObjective)),
            ObjectiveSpec::Huber { delta } => Ok(Self::Huber(HuberObjective { delta })),
            ObjectiveSpec::Quantile { alpha } => Ok(Self::Quantile(QuantileObjective { alpha })),
            ObjectiveSpec::Poisson { max_delta_step } => {
                Ok(Self::Poisson(PoissonObjective { max_delta_step }))
            }
            ObjectiveSpec::Tweedie { variance_power } => {
                Ok(Self::Tweedie(TweedieObjective { variance_power }))
            }
            ObjectiveSpec::Gamma => Ok(Self::Gamma(GammaObjective)),
            ObjectiveSpec::BinaryLogLoss => Ok(Self::BinaryLogLoss(BinaryLogLossObjective)),
            ObjectiveSpec::MulticlassSoftmax { num_classes } => {
                Ok(Self::MulticlassSoftmax(MulticlassSoftmaxObjective {
                    num_classes,
                }))
            }
            ObjectiveSpec::MulticlassOva { num_classes } => {
                Ok(Self::MulticlassOva(MulticlassOvaObjective { num_classes }))
            }
            ObjectiveSpec::MultiRMSE { num_targets } => {
                Ok(Self::MultiRmse(MultiRmseObjective { num_targets }))
            }
            ObjectiveSpec::MultiQuantile { alphas } => {
                Ok(Self::MultiQuantile(MultiQuantileObjective { alphas }))
            }
            ObjectiveSpec::NormalNLL => Ok(Self::NormalNll(NormalNllObjective)),
            ObjectiveSpec::LambdaRank { ndcg_truncation } => {
                Ok(Self::LambdaRank(LambdaRankObjective { ndcg_truncation }))
            }
            ObjectiveSpec::XeNdcg { ndcg_truncation } => {
                Ok(Self::XeNdcg(XeNdcgObjective { ndcg_truncation }))
            }
        }
    }

    #[inline]
    pub(crate) const fn metric_name(&self) -> &'static str {
        match self {
            Self::L2(_) => "l2_mse",
            Self::L1(_) => "l1",
            Self::Mape(_) => "mape",
            Self::Huber(_) => "huber",
            Self::Quantile(_) => "quantile",
            Self::Poisson(_) => "poisson",
            Self::Tweedie(_) => "tweedie",
            Self::Gamma(_) => "gamma_deviance",
            Self::BinaryLogLoss(_) => "binary_logloss",
            Self::MulticlassSoftmax(_) => "multi_logloss",
            Self::MulticlassOva(_) => "multiclass_ova",
            Self::MultiRmse(_) => "multi_rmse",
            Self::MultiQuantile(_) => "multi_pinball",
            Self::NormalNll(_) => "normal_nll",
            Self::LambdaRank(_) | Self::XeNdcg(_) => "ndcg",
        }
    }

    #[inline]
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn compute_all_gradients_with_scratch(
        &self,
        scores: &[f64],
        data: &TrainingTargets<'_>,
        seed: u64,
        iter_idx: u64,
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
            Self::XeNdcg(obj) => match lambdarank_scratch {
                Some(scratch) => obj.compute_gradients_with_scratch(
                    scores, data, seed, iter_idx, out_gh, scratch, pool,
                ),
                None => {
                    let groups = require_groups(data, "XeNdcg")?;
                    compute_xendcg_gradients(
                        scores,
                        data.targets,
                        data.weights,
                        groups,
                        seed,
                        iter_idx,
                        out_gh,
                        pool,
                    )
                }
            },
            _ => self.compute_all_gradients(scores, data, out_gh, pool),
        }
    }

    #[inline]
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn compute_all_gradients_with_scratch_f64(
        &self,
        scores: &[f64],
        data: &TrainingTargets<'_>,
        seed: u64,
        iter_idx: u64,
        out_gh: &mut [GradHessF64],
        lambdarank_scratch: Option<&mut LambdaRankScratch>,
        pool: &ThreadPool,
    ) -> Result<()> {
        match self {
            Self::LambdaRank(obj) => match lambdarank_scratch {
                Some(scratch) => {
                    obj.compute_gradients_with_scratch_f64(scores, data, out_gh, scratch, pool)
                }
                None => obj.compute_gradients_f64(scores, data, 0, out_gh, pool),
            },
            Self::XeNdcg(obj) => match lambdarank_scratch {
                Some(scratch) => obj.compute_gradients_with_scratch_f64(
                    scores, data, seed, iter_idx, out_gh, scratch, pool,
                ),
                None => {
                    let groups = require_groups(data, "XeNdcg")?;
                    compute_xendcg_gradients(
                        scores,
                        data.targets,
                        data.weights,
                        groups,
                        seed,
                        iter_idx,
                        out_gh,
                        pool,
                    )
                }
            },
            _ => self.compute_all_gradients_f64(scores, data, out_gh, pool),
        }
    }

    #[inline]
    pub(crate) fn eval_loss_with_scratch(
        &self,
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
            Self::XeNdcg(obj) => match lambdarank_scratch {
                Some(scratch) => {
                    obj.eval_loss_with_scratch(scores, data, determinism, scratch, pool)
                }
                None => obj.eval_loss(scores, data, determinism, pool),
            },
            _ => Objective::eval_loss(self, scores, data, determinism, pool),
        }
    }
}

impl Objective for BuiltinObjective {
    #[inline]
    fn name(&self) -> &'static str {
        match self {
            Self::L2(o) => o.name(),
            Self::L1(o) => o.name(),
            Self::Mape(o) => o.name(),
            Self::Huber(o) => o.name(),
            Self::Quantile(o) => o.name(),
            Self::Poisson(o) => o.name(),
            Self::Tweedie(o) => o.name(),
            Self::Gamma(o) => o.name(),
            Self::BinaryLogLoss(o) => o.name(),
            Self::MulticlassSoftmax(o) => o.name(),
            Self::MulticlassOva(o) => o.name(),
            Self::MultiRmse(o) => o.name(),
            Self::MultiQuantile(o) => o.name(),
            Self::NormalNll(o) => o.name(),
            Self::LambdaRank(o) => o.name(),
            Self::XeNdcg(o) => o.name(),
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
            Self::Mape(o) => o.num_outputs(),
            Self::Huber(o) => o.num_outputs(),
            Self::Quantile(o) => o.num_outputs(),
            Self::Poisson(o) => o.num_outputs(),
            Self::Tweedie(o) => o.num_outputs(),
            Self::Gamma(o) => o.num_outputs(),
            Self::BinaryLogLoss(o) => o.num_outputs(),
            Self::MulticlassSoftmax(o) => o.num_outputs(),
            Self::MulticlassOva(o) => o.num_outputs(),
            Self::MultiRmse(o) => o.num_outputs(),
            Self::MultiQuantile(o) => o.num_outputs(),
            Self::NormalNll(o) => o.num_outputs(),
            Self::LambdaRank(o) => o.num_outputs(),
            Self::XeNdcg(o) => o.num_outputs(),
        }
    }

    #[inline]
    fn target_cols(&self) -> usize {
        match self {
            Self::MultiRmse(o) => o.target_cols(),
            _ => 1,
        }
    }

    #[inline]
    fn post_transform(&self) -> PostTransform {
        match self {
            Self::L2(o) => o.post_transform(),
            Self::L1(o) => o.post_transform(),
            Self::Mape(o) => o.post_transform(),
            Self::Huber(o) => o.post_transform(),
            Self::Quantile(o) => o.post_transform(),
            Self::Poisson(o) => o.post_transform(),
            Self::Tweedie(o) => o.post_transform(),
            Self::Gamma(o) => o.post_transform(),
            Self::BinaryLogLoss(o) => o.post_transform(),
            Self::MulticlassSoftmax(o) => o.post_transform(),
            Self::MulticlassOva(o) => o.post_transform(),
            Self::MultiRmse(o) => o.post_transform(),
            Self::MultiQuantile(o) => o.post_transform(),
            Self::NormalNll(o) => o.post_transform(),
            Self::LambdaRank(o) => o.post_transform(),
            Self::XeNdcg(o) => o.post_transform(),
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
            Self::Mape(o) => o.validate_targets(data, n_rows),
            Self::Huber(o) => o.validate_targets(data, n_rows),
            Self::Quantile(o) => o.validate_targets(data, n_rows),
            Self::Poisson(o) => o.validate_targets(data, n_rows),
            Self::Tweedie(o) => o.validate_targets(data, n_rows),
            Self::Gamma(o) => o.validate_targets(data, n_rows),
            Self::BinaryLogLoss(o) => o.validate_targets(data, n_rows),
            Self::MulticlassSoftmax(o) => o.validate_targets(data, n_rows),
            Self::MulticlassOva(o) => o.validate_targets(data, n_rows),
            Self::MultiRmse(o) => o.validate_targets(data, n_rows),
            Self::MultiQuantile(o) => o.validate_targets(data, n_rows),
            Self::NormalNll(o) => o.validate_targets(data, n_rows),
            Self::LambdaRank(o) => o.validate_targets(data, n_rows),
            Self::XeNdcg(o) => o.validate_targets(data, n_rows),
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
            Self::Mape(o) => o.init_scores(data, determinism, pool),
            Self::Huber(o) => o.init_scores(data, determinism, pool),
            Self::Quantile(o) => o.init_scores(data, determinism, pool),
            Self::Poisson(o) => o.init_scores(data, determinism, pool),
            Self::Tweedie(o) => o.init_scores(data, determinism, pool),
            Self::Gamma(o) => o.init_scores(data, determinism, pool),
            Self::BinaryLogLoss(o) => o.init_scores(data, determinism, pool),
            Self::MulticlassSoftmax(o) => o.init_scores(data, determinism, pool),
            Self::MulticlassOva(o) => o.init_scores(data, determinism, pool),
            Self::MultiRmse(o) => o.init_scores(data, determinism, pool),
            Self::MultiQuantile(o) => o.init_scores(data, determinism, pool),
            Self::NormalNll(o) => o.init_scores(data, determinism, pool),
            Self::LambdaRank(o) => o.init_scores(data, determinism, pool),
            Self::XeNdcg(o) => o.init_scores(data, determinism, pool),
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
            Self::Mape(o) => o.compute_gradients(scores, data, output_idx, out_gh, pool),
            Self::Huber(o) => o.compute_gradients(scores, data, output_idx, out_gh, pool),
            Self::Quantile(o) => o.compute_gradients(scores, data, output_idx, out_gh, pool),
            Self::Poisson(o) => o.compute_gradients(scores, data, output_idx, out_gh, pool),
            Self::Tweedie(o) => o.compute_gradients(scores, data, output_idx, out_gh, pool),
            Self::Gamma(o) => o.compute_gradients(scores, data, output_idx, out_gh, pool),
            Self::BinaryLogLoss(o) => o.compute_gradients(scores, data, output_idx, out_gh, pool),
            Self::MulticlassSoftmax(o) => {
                o.compute_gradients(scores, data, output_idx, out_gh, pool)
            }
            Self::MulticlassOva(o) => o.compute_gradients(scores, data, output_idx, out_gh, pool),
            Self::MultiRmse(o) => o.compute_gradients(scores, data, output_idx, out_gh, pool),
            Self::MultiQuantile(o) => o.compute_gradients(scores, data, output_idx, out_gh, pool),
            Self::NormalNll(o) => o.compute_gradients(scores, data, output_idx, out_gh, pool),
            Self::LambdaRank(o) => o.compute_gradients(scores, data, output_idx, out_gh, pool),
            Self::XeNdcg(o) => o.compute_gradients(scores, data, output_idx, out_gh, pool),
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
            Self::MulticlassOva(o) => o.compute_all_gradients(scores, data, out_gh, pool),
            Self::MultiRmse(o) => o.compute_all_gradients(scores, data, out_gh, pool),
            Self::MultiQuantile(o) => o.compute_all_gradients(scores, data, out_gh, pool),
            Self::NormalNll(o) => o.compute_all_gradients(scores, data, out_gh, pool),
            _ => self.compute_gradients(scores, data, 0, out_gh, pool),
        }
    }

    #[inline]
    fn compute_gradients_f64(
        &self,
        scores: &[f64],
        data: &TrainingTargets<'_>,
        output_idx: usize,
        out_gh: &mut [GradHessF64],
        pool: &ThreadPool,
    ) -> Result<()> {
        match self {
            Self::L2(o) => o.compute_gradients_f64(scores, data, output_idx, out_gh, pool),
            Self::L1(o) => o.compute_gradients_f64(scores, data, output_idx, out_gh, pool),
            Self::Mape(o) => o.compute_gradients_f64(scores, data, output_idx, out_gh, pool),
            Self::Huber(o) => o.compute_gradients_f64(scores, data, output_idx, out_gh, pool),
            Self::Quantile(o) => o.compute_gradients_f64(scores, data, output_idx, out_gh, pool),
            Self::Poisson(o) => o.compute_gradients_f64(scores, data, output_idx, out_gh, pool),
            Self::Tweedie(o) => o.compute_gradients_f64(scores, data, output_idx, out_gh, pool),
            Self::Gamma(o) => o.compute_gradients_f64(scores, data, output_idx, out_gh, pool),
            Self::BinaryLogLoss(o) => {
                o.compute_gradients_f64(scores, data, output_idx, out_gh, pool)
            }
            Self::MulticlassSoftmax(o) => {
                o.compute_gradients_f64(scores, data, output_idx, out_gh, pool)
            }
            Self::MulticlassOva(o) => {
                o.compute_gradients_f64(scores, data, output_idx, out_gh, pool)
            }
            Self::MultiRmse(o) => o.compute_gradients_f64(scores, data, output_idx, out_gh, pool),
            Self::MultiQuantile(o) => {
                o.compute_gradients_f64(scores, data, output_idx, out_gh, pool)
            }
            Self::NormalNll(o) => o.compute_gradients_f64(scores, data, output_idx, out_gh, pool),
            Self::LambdaRank(o) => o.compute_gradients_f64(scores, data, output_idx, out_gh, pool),
            Self::XeNdcg(o) => o.compute_gradients_f64(scores, data, output_idx, out_gh, pool),
        }
    }

    #[inline]
    fn compute_all_gradients_f64(
        &self,
        scores: &[f64],
        data: &TrainingTargets<'_>,
        out_gh: &mut [GradHessF64],
        pool: &ThreadPool,
    ) -> Result<()> {
        match self {
            Self::MulticlassSoftmax(o) => o.compute_all_gradients_f64(scores, data, out_gh, pool),
            Self::MulticlassOva(o) => o.compute_all_gradients_f64(scores, data, out_gh, pool),
            Self::MultiRmse(o) => o.compute_all_gradients_f64(scores, data, out_gh, pool),
            Self::MultiQuantile(o) => o.compute_all_gradients_f64(scores, data, out_gh, pool),
            Self::NormalNll(o) => o.compute_all_gradients_f64(scores, data, out_gh, pool),
            _ => self.compute_gradients_f64(scores, data, 0, out_gh, pool),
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
            Self::Mape(o) => o.eval_loss(scores, data, determinism, pool),
            Self::Huber(o) => o.eval_loss(scores, data, determinism, pool),
            Self::Quantile(o) => o.eval_loss(scores, data, determinism, pool),
            Self::Poisson(o) => o.eval_loss(scores, data, determinism, pool),
            Self::Tweedie(o) => o.eval_loss(scores, data, determinism, pool),
            Self::Gamma(o) => o.eval_loss(scores, data, determinism, pool),
            Self::BinaryLogLoss(o) => o.eval_loss(scores, data, determinism, pool),
            Self::MulticlassSoftmax(o) => o.eval_loss(scores, data, determinism, pool),
            Self::MulticlassOva(o) => o.eval_loss(scores, data, determinism, pool),
            Self::MultiRmse(o) => o.eval_loss(scores, data, determinism, pool),
            Self::MultiQuantile(o) => o.eval_loss(scores, data, determinism, pool),
            Self::NormalNll(o) => o.eval_loss(scores, data, determinism, pool),
            Self::LambdaRank(o) => o.eval_loss(scores, data, determinism, pool),
            Self::XeNdcg(o) => o.eval_loss(scores, data, determinism, pool),
        }
    }

    #[inline]
    fn renews_in_residual_units(&self) -> bool {
        matches!(
            self,
            Self::L1(_) | Self::Mape(_) | Self::Quantile(_) | Self::MultiQuantile(_)
        )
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
            Self::Mape(o) => o.renew_leaf_value(current_leaf_value, ctx, scratch),
            Self::Quantile(o) => o.renew_leaf_value(current_leaf_value, ctx, scratch),
            Self::MultiQuantile(o) => o.renew_leaf_value(current_leaf_value, ctx, scratch),
            _ => Ok(current_leaf_value),
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn all_twelve_objectives_instantiate_and_validate_cleanly() {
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
                ObjectiveSpec::Mape,
                "mape",
                "mape",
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
                ObjectiveSpec::MulticlassOva { num_classes: 4 },
                "multiclass_ova",
                "multiclass_ova",
                4,
                PostTransform::Sigmoid,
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
            (
                ObjectiveSpec::XeNdcg {
                    ndcg_truncation: None,
                },
                "xendcg",
                "ndcg",
                1,
                PostTransform::Identity,
                false,
            ),
        ];

        for (spec, name, metric, outputs, transform, renewal) in specs {
            assert!(validate_supported_objective(spec.clone()).is_ok());

            let boxed = objective_from_spec(spec.clone()).unwrap();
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

        for invalid_spec in [
            ObjectiveSpec::Huber { delta: 0.0 },
            ObjectiveSpec::Quantile { alpha: 1.0 },
            ObjectiveSpec::Poisson {
                max_delta_step: 0.0,
            },
            ObjectiveSpec::Tweedie {
                variance_power: 2.0,
            },
            ObjectiveSpec::MulticlassSoftmax { num_classes: 2 },
            ObjectiveSpec::LambdaRank { ndcg_truncation: 0 },
        ] {
            assert!(matches!(
                validate_supported_objective(invalid_spec),
                Err(ArborError::InvalidConfig { .. })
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
            output_idx: 0,
            num_outputs: 1,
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
            output_idx: 0,
            num_outputs: 1,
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
            0,
            0,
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
