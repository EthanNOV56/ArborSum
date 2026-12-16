//! Extensible GBDT loss objectives and built-in `L2` / `BinaryLogLoss` implementations.
//!
//! This module is 100% safe Rust (`#![forbid(unsafe_code)]`) and delegates all numerical
//! primitives directly to `arborsum_core::kernels::objective`.

#![forbid(unsafe_code)]

use arborsum_core::config::{DeterminismConfig, ObjectiveSpec};
use arborsum_core::error::{ArborError, Result};
use arborsum_core::kernels::{
    binary_logloss_init_score, compute_binary_logloss_gradients, compute_l2_gradients,
    eval_binary_logloss_raw, eval_l2_mse, l2_init_score, validate_binary_targets,
    validate_l2_targets, validate_weights,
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
    /// Query group row counts (used by M5 `LambdaRank`; rejected as unsupported in M3).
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

    /// Attaches optional ranking query groups (rejected in M3).
    #[inline]
    pub const fn with_groups(mut self, groups: &'a [u32]) -> Self {
        self.groups = Some(groups);
        self
    }
}

/// Extensible GBDT loss objective supporting scalar (M3), leaf-renewal (`L1`/`Quantile`, M5),
/// multiclass (`num_outputs > 1`, M5), and pairwise ranking (`groups`, M5) without API churn.
pub trait Objective: Send + Sync + core::fmt::Debug {
    /// Canonical lowercase objective identifier.
    fn name(&self) -> &'static str;

    /// Number of raw margin outputs per sample (`1` for regression and binary classification).
    fn num_outputs(&self) -> usize {
        1
    }

    /// Link transformation applied to raw additive margins during prediction.
    fn post_transform(&self) -> PostTransform {
        PostTransform::Identity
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

    /// Computes sample-level `(grad, hess)` pairs for output `output_idx` into `out_gh`.
    fn compute_gradients(
        &self,
        scores: &[f64],
        data: &TrainingTargets<'_>,
        output_idx: usize,
        out_gh: &mut [GradHess],
        pool: &ThreadPool,
    ) -> Result<()>;

    /// Returns `true` if leaf weights require post-split renewal (e.g. `L1` / `Quantile`).
    fn needs_leaf_renewal(&self) -> bool {
        false
    }

    /// Optionally renews a terminal leaf value from exact leaf sample indices and raw scores.
    fn renew_leaf_value(
        &self,
        current_leaf_value: f64,
        _leaf_indices: &[u32],
        _scores: &[f64],
        _data: &TrainingTargets<'_>,
        _output_idx: usize,
    ) -> Result<f64> {
        Ok(current_leaf_value)
    }
}

#[inline]
fn reject_groups(data: &TrainingTargets<'_>, objective_name: &'static str) -> Result<()> {
    if data.groups.is_some() {
        return Err(ArborError::InvalidConfig {
            field: "groups",
            reason: format!(
                "ranking groups are not supported by objective '{objective_name}' in M3 (planned for M5 LambdaRank)"
            ),
        });
    }
    Ok(())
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

/// Mean squared error (`L2`) regression objective (`PostTransform::Identity`).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct L2Objective;

impl Objective for L2Objective {
    #[inline]
    fn name(&self) -> &'static str {
        "l2"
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

/// Instantiates a boxed [`Objective`] implementation for a supported M3 [`ObjectiveSpec`].
pub fn objective_from_spec(spec: ObjectiveSpec) -> Result<Box<dyn Objective>> {
    validate_supported_objective(spec)?;
    match spec {
        ObjectiveSpec::L2 => Ok(Box::new(L2Objective)),
        ObjectiveSpec::BinaryLogLoss => Ok(Box::new(BinaryLogLossObjective)),
        _ => unreachable!("validate_supported_objective accepts only L2 and BinaryLogLoss"),
    }
}

/// Zero-allocation static-dispatch enum over built-in M3 objectives used inside `GbdtWorkspace`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum BuiltinObjective {
    L2(L2Objective),
    BinaryLogLoss(BinaryLogLossObjective),
}

impl BuiltinObjective {
    #[inline]
    pub(crate) fn from_spec(spec: ObjectiveSpec) -> Result<Self> {
        validate_supported_objective(spec)?;
        match spec {
            ObjectiveSpec::L2 => Ok(Self::L2(L2Objective)),
            ObjectiveSpec::BinaryLogLoss => Ok(Self::BinaryLogLoss(BinaryLogLossObjective)),
            _ => unreachable!("validate_supported_objective accepts only L2 and BinaryLogLoss"),
        }
    }

    #[inline]
    pub(crate) const fn metric_name(self) -> &'static str {
        match self {
            Self::L2(_) => "l2_mse",
            Self::BinaryLogLoss(_) => "binary_logloss",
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
            Self::BinaryLogLoss(obj) => {
                reject_groups(data, obj.name())?;
                binary_logloss_init_score(data.targets, data.weights, determinism, pool)
            }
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
        match self {
            Self::L2(_) => eval_l2_mse(scores, data.targets, data.weights, determinism, pool),
            Self::BinaryLogLoss(_) => {
                eval_binary_logloss_raw(scores, data.targets, data.weights, determinism, pool)
            }
        }
    }
}

impl Objective for BuiltinObjective {
    #[inline]
    fn name(&self) -> &'static str {
        match self {
            Self::L2(o) => o.name(),
            Self::BinaryLogLoss(o) => o.name(),
        }
    }

    #[inline]
    fn num_outputs(&self) -> usize {
        match self {
            Self::L2(o) => o.num_outputs(),
            Self::BinaryLogLoss(o) => o.num_outputs(),
        }
    }

    #[inline]
    fn post_transform(&self) -> PostTransform {
        match self {
            Self::L2(o) => o.post_transform(),
            Self::BinaryLogLoss(o) => o.post_transform(),
        }
    }

    #[inline]
    fn validate_targets(&self, data: &TrainingTargets<'_>, n_rows: usize) -> Result<()> {
        match self {
            Self::L2(o) => o.validate_targets(data, n_rows),
            Self::BinaryLogLoss(o) => o.validate_targets(data, n_rows),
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
            Self::BinaryLogLoss(o) => o.init_scores(data, determinism, pool),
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
            Self::BinaryLogLoss(o) => o.compute_gradients(scores, data, output_idx, out_gh, pool),
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn supported_objectives_instantiate_and_reject_m5_variants() {
        let l2 = objective_from_spec(ObjectiveSpec::L2).unwrap();
        assert_eq!(l2.name(), "l2");
        assert_eq!(l2.num_outputs(), 1);
        assert_eq!(l2.post_transform(), PostTransform::Identity);
        assert!(!l2.needs_leaf_renewal());

        let bin = objective_from_spec(ObjectiveSpec::BinaryLogLoss).unwrap();
        assert_eq!(bin.name(), "binary_logloss");
        assert_eq!(bin.num_outputs(), 1);
        assert_eq!(bin.post_transform(), PostTransform::Sigmoid);

        let unsupported = [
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
        ];
        for spec in unsupported {
            assert!(matches!(
                objective_from_spec(spec),
                Err(ArborError::InvalidConfig {
                    field: "objective",
                    ..
                })
            ));
        }
    }

    #[test]
    fn objectives_reject_ranking_groups_and_bad_output_idx() {
        let pool = ThreadPool::new(1).unwrap();
        let det = DeterminismConfig::default();
        let y = [0.0_f32, 1.0, 0.0, 1.0];
        let groups = [2_u32, 2];
        let data_with_groups = TrainingTargets::new(&y).with_groups(&groups);

        for obj in [
            BuiltinObjective::L2(L2Objective),
            BuiltinObjective::BinaryLogLoss(BinaryLogLossObjective),
        ] {
            assert!(matches!(
                obj.validate_targets(&data_with_groups, y.len()),
                Err(ArborError::InvalidConfig {
                    field: "groups",
                    ..
                })
            ));
            assert!(matches!(
                obj.init_scores(&data_with_groups, &det, &pool),
                Err(ArborError::InvalidConfig {
                    field: "groups",
                    ..
                })
            ));

            let scores = [0.0_f64; 4];
            let mut gh = [GradHess::default(); 4];
            assert!(matches!(
                obj.compute_gradients(&scores, &TrainingTargets::new(&y), 1, &mut gh, &pool),
                Err(ArborError::InvalidData { .. })
            ));
        }
    }
}
