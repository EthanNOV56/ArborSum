//! User-facing [`GbdtBooster`] training driver and [`GbdtModel`] inference container.
//!
//! All code in this module is 100% safe Rust (`#![forbid(unsafe_code)]`).

#![forbid(unsafe_code)]

use arborsum_core::binning::BinMappers;
use arborsum_core::config::BoostingConfig;
use arborsum_core::dataset::{QuantizedDataset, RowBlockView, RowMajorView};
use arborsum_core::error::{ArborError, Result};
use arborsum_core::parallel::ThreadPool;
use arborsum_core::tree::TreeEnsemble;
use arborsum_core::types::FeatureKind;

use crate::builder::{GbdtWorkspace, validate_dataset_and_mappers};
use crate::metrics::TrainingMetric;
use crate::objective::{
    BuiltinObjective, Objective, TrainingTargets, validate_supported_objective,
};

/// Minimum `(rows * trees)` work threshold before spawning a multi-thread pool for convenience
/// allocating batch predictions when the caller does not supply an existing [`ThreadPool`].
const CONVENIENCE_PARALLEL_PREDICT_WORK: usize = 8_192;

/// Optional training modifiers passed to [`GbdtBooster`] `*_with_options` and `*_with_pool` APIs.
#[derive(Clone, Copy, Debug, Default)]
pub struct FitOptions<'a> {
    /// Optional non-negative finite per-sample weights of length `n_rows`.
    pub sample_weight: Option<&'a [f32]>,
    /// Optional finite initial raw margins of length `n_rows`.
    ///
    /// When supplied, boosting starts from `init_score[i]` and the resulting [`TreeEnsemble`]
    /// stores `base_scores = [0.0]` (predicting the additive residual correction).
    pub init_score: Option<&'a [f64]>,
    /// Optional per-column feature domains of length `n_cols` (defaults to all
    /// [`FeatureKind::Numerical`]; [`FeatureKind::Categorical`] is explicitly rejected in M3).
    pub feature_kinds: Option<&'a [FeatureKind]>,
    /// Optional ranking query group sizes (explicitly rejected in M3; planned for M5 `LambdaRank`).
    pub groups: Option<&'a [u32]>,
}

impl<'a> FitOptions<'a> {
    /// Constructs default empty options (unweighted, auto-initialized, all-numerical, ungrouped).
    #[inline]
    pub const fn new() -> Self {
        Self {
            sample_weight: None,
            init_score: None,
            feature_kinds: None,
            groups: None,
        }
    }

    /// Attaches per-sample training weights of length `n_rows`.
    #[inline]
    pub const fn with_sample_weight(mut self, sample_weight: &'a [f32]) -> Self {
        self.sample_weight = Some(sample_weight);
        self
    }

    /// Attaches custom per-row initial raw margins of length `n_rows`.
    #[inline]
    pub const fn with_init_score(mut self, init_score: &'a [f64]) -> Self {
        self.init_score = Some(init_score);
        self
    }

    /// Attaches explicit per-feature [`FeatureKind`] descriptors of length `n_cols`.
    #[inline]
    pub const fn with_feature_kinds(mut self, feature_kinds: &'a [FeatureKind]) -> Self {
        self.feature_kinds = Some(feature_kinds);
        self
    }

    /// Attaches ranking query group sizes (rejected with [`ArborError::InvalidConfig`] in M3).
    #[inline]
    pub const fn with_groups(mut self, groups: &'a [u32]) -> Self {
        self.groups = Some(groups);
        self
    }
}

/// Validated GBDT training driver supporting `L2` regression and `BinaryLogLoss` classification
/// across leaf-wise and depth-wise tree growth policies.
#[derive(Clone, Debug)]
pub struct GbdtBooster {
    config: BoostingConfig,
}

impl GbdtBooster {
    /// Creates a validated [`GbdtBooster`] from `config`.
    ///
    /// Explicitly rejects invalid hyperparameters and M5 objectives (`L1`, `Huber`, `Quantile`,
    /// `Poisson`, `Tweedie`, `MulticlassSoftmax`, `LambdaRank`) with [`ArborError::InvalidConfig`].
    pub fn new(config: BoostingConfig) -> Result<Self> {
        config.validate()?;
        validate_supported_objective(config.objective)?;
        Ok(Self { config })
    }

    /// Returns the validated [`BoostingConfig`] governing this booster.
    #[inline]
    pub fn config(&self) -> &BoostingConfig {
        &self.config
    }

    /// Fits a [`GbdtModel`] directly from a validated row-major `f32` matrix view.
    pub fn fit_row_major_f32(
        &self,
        features: RowMajorView<'_, f32>,
        targets: &[f32],
    ) -> Result<GbdtModel> {
        self.fit_block_with_options(RowBlockView::from(features), targets, FitOptions::default())
    }

    /// Fits a [`GbdtModel`] from a row-major `f32` matrix view with optional weights, initial
    /// scores, or feature kinds.
    pub fn fit_row_major_f32_with_options(
        &self,
        features: RowMajorView<'_, f32>,
        targets: &[f32],
        options: FitOptions<'_>,
    ) -> Result<GbdtModel> {
        self.fit_block_with_options(RowBlockView::from(features), targets, options)
    }

    /// Fits a [`GbdtModel`] directly from a validated row-major `f64` matrix view.
    pub fn fit_row_major_f64(
        &self,
        features: RowMajorView<'_, f64>,
        targets: &[f32],
    ) -> Result<GbdtModel> {
        self.fit_block_with_options(RowBlockView::from(features), targets, FitOptions::default())
    }

    /// Fits a [`GbdtModel`] from a row-major `f64` matrix view with optional weights, initial
    /// scores, or feature kinds.
    pub fn fit_row_major_f64_with_options(
        &self,
        features: RowMajorView<'_, f64>,
        targets: &[f32],
        options: FitOptions<'_>,
    ) -> Result<GbdtModel> {
        self.fit_block_with_options(RowBlockView::from(features), targets, options)
    }

    /// Fits a [`GbdtModel`] from any zero-copy [`RowBlockView`] (`RowMajor`, `ColMajor`, or `Csr`;
    /// `f32` or `f64`).
    pub fn fit_block(&self, features: RowBlockView<'_>, targets: &[f32]) -> Result<GbdtModel> {
        self.fit_block_with_options(features, targets, FitOptions::default())
    }

    /// Fits a [`GbdtModel`] from any zero-copy [`RowBlockView`] with [`FitOptions`].
    pub fn fit_block_with_options(
        &self,
        features: RowBlockView<'_>,
        targets: &[f32],
        options: FitOptions<'_>,
    ) -> Result<GbdtModel> {
        let pool = ThreadPool::from_config(&self.config.parallelism)?;
        self.fit_block_with_pool(features, targets, options, &pool)
    }

    /// Fits a [`GbdtModel`] from any zero-copy [`RowBlockView`] reusing an existing [`ThreadPool`].
    pub fn fit_block_with_pool(
        &self,
        features: RowBlockView<'_>,
        targets: &[f32],
        options: FitOptions<'_>,
        pool: &ThreadPool,
    ) -> Result<GbdtModel> {
        let n_rows = features.n_rows();
        let n_cols = features.n_cols();

        // Fail fast on unsupported options / invalid targets before quantizing the raw matrix.
        let objective = BuiltinObjective::from_spec(self.config.objective)?;
        let train_targets = TrainingTargets {
            targets,
            weights: options.sample_weight,
            groups: options.groups,
        };
        objective.validate_targets(&train_targets, n_rows)?;
        validate_optional_init_score(options.init_score, n_rows)?;

        let kinds_buf: Vec<FeatureKind>;
        let feature_kinds: &[FeatureKind] = match options.feature_kinds {
            Some(kinds) => {
                validate_numerical_feature_kinds(kinds, n_cols)?;
                kinds
            }
            None => {
                kinds_buf = vec![FeatureKind::Numerical; n_cols];
                &kinds_buf
            }
        };

        let (dataset, mappers) = QuantizedDataset::from_block(
            features,
            feature_kinds,
            &self.config.binning,
            &self.config.determinism,
            pool,
        )?;
        self.fit_quantized_with_pool(&dataset, &mappers, targets, options, pool)
    }

    /// Fits a [`GbdtModel`] directly on a pre-quantized [`QuantizedDataset`] and [`BinMappers`].
    pub fn fit_quantized(
        &self,
        dataset: &QuantizedDataset,
        mappers: &BinMappers,
        targets: &[f32],
    ) -> Result<GbdtModel> {
        self.fit_quantized_with_options(dataset, mappers, targets, FitOptions::default())
    }

    /// Fits a [`GbdtModel`] on a pre-quantized [`QuantizedDataset`] with [`FitOptions`].
    pub fn fit_quantized_with_options(
        &self,
        dataset: &QuantizedDataset,
        mappers: &BinMappers,
        targets: &[f32],
        options: FitOptions<'_>,
    ) -> Result<GbdtModel> {
        let pool = ThreadPool::from_config(&self.config.parallelism)?;
        self.fit_quantized_with_pool(dataset, mappers, targets, options, &pool)
    }

    /// Fits a [`GbdtModel`] on a pre-quantized [`QuantizedDataset`] reusing an existing
    /// [`ThreadPool`] (ideal for phase-isolated benchmarking of quantization vs boosting).
    pub fn fit_quantized_with_pool(
        &self,
        dataset: &QuantizedDataset,
        mappers: &BinMappers,
        targets: &[f32],
        options: FitOptions<'_>,
        pool: &ThreadPool,
    ) -> Result<GbdtModel> {
        if let Some(kinds) = options.feature_kinds {
            validate_numerical_feature_kinds(kinds, dataset.n_features())?;
        }
        validate_dataset_and_mappers(dataset, mappers)?;

        let objective = BuiltinObjective::from_spec(self.config.objective)?;
        let train_targets = TrainingTargets {
            targets,
            weights: options.sample_weight,
            groups: options.groups,
        };
        objective.validate_targets(&train_targets, dataset.n_rows())?;
        validate_optional_init_score(options.init_score, dataset.n_rows())?;

        let mut workspace = GbdtWorkspace::try_new(&self.config, dataset, mappers, pool)?;
        let base_score =
            workspace.init_scores_from_targets(&train_targets, options.init_score, pool)?;
        let mut tree_buf = workspace.allocate_tree_buffer();

        let n_estimators = self.config.n_estimators as usize;
        let mut ensemble = TreeEnsemble::try_empty(
            dataset.n_features(),
            vec![base_score],
            objective.post_transform(),
        )?;
        ensemble.reserve_trees(n_estimators);

        let mut training_metrics = Vec::with_capacity(n_estimators);
        let metric_name = workspace.metric_name();

        for iter_idx in 0..n_estimators {
            let tree = workspace.build_next_tree(
                iter_idx,
                0,
                dataset,
                mappers,
                &train_targets,
                pool,
                &mut tree_buf,
            )?;
            ensemble.push_tree(tree)?;
            let loss = workspace.eval_training_loss(&train_targets, pool)?;
            training_metrics.push(TrainingMetric {
                iteration: iter_idx,
                metric_name,
                loss,
            });
        }

        Ok(GbdtModel {
            config: self.config.clone(),
            ensemble,
            mappers: mappers.clone(),
            feature_importance_split: workspace.feature_importance_split().to_vec(),
            feature_importance_gain: workspace.feature_importance_gain().to_vec(),
            training_metrics,
        })
    }
}

/// Fitted GBDT model holding the validated [`TreeEnsemble`], training [`BinMappers`], feature
/// importance statistics, and per-iteration training loss history.
#[derive(Clone, Debug, PartialEq)]
pub struct GbdtModel {
    config: BoostingConfig,
    ensemble: TreeEnsemble,
    mappers: BinMappers,
    feature_importance_split: Vec<u64>,
    feature_importance_gain: Vec<f64>,
    training_metrics: Vec<TrainingMetric>,
}

impl GbdtModel {
    /// Training configuration used to fit this model.
    #[inline]
    pub fn config(&self) -> &BoostingConfig {
        &self.config
    }

    /// Underlying validated cache-aligned [`TreeEnsemble`].
    #[inline]
    pub fn ensemble(&self) -> &TreeEnsemble {
        &self.ensemble
    }

    /// Training-time [`BinMappers`] fitted for all features.
    #[inline]
    pub fn mappers(&self) -> &BinMappers {
        &self.mappers
    }

    /// Expected input feature count (`>= 1`).
    #[inline]
    pub fn n_features(&self) -> usize {
        self.ensemble.n_features()
    }

    /// Number of trees in the ensemble.
    #[inline]
    pub fn num_trees(&self) -> usize {
        self.ensemble.num_trees()
    }

    /// Total number of internal tree splits performed on each feature across the ensemble.
    #[inline]
    pub fn feature_importance_split(&self) -> &[u64] {
        &self.feature_importance_split
    }

    /// Cumulative split loss reduction (`-2 * delta_obj`) attributed to each feature across the ensemble.
    #[inline]
    pub fn feature_importance_gain(&self) -> &[f64] {
        &self.feature_importance_gain
    }

    /// Per-iteration training evaluation metrics collected during fitting.
    #[inline]
    pub fn training_metrics(&self) -> &[TrainingMetric] {
        &self.training_metrics
    }

    /// Predicts the raw additive margin for a single `f32` feature row.
    #[inline]
    pub fn predict_row_raw_f32(&self, row: &[f32]) -> Result<f64> {
        self.ensemble.predict_row_raw_f32(row)
    }

    /// Predicts the raw additive margin for a single `f64` feature row.
    #[inline]
    pub fn predict_row_raw_f64(&self, row: &[f64]) -> Result<f64> {
        self.ensemble.predict_row_raw_f64(row)
    }

    /// Predicts the post-transformed output (identity for `L2`, sigmoid probability for
    /// `BinaryLogLoss`) for a single `f32` feature row.
    #[inline]
    pub fn predict_row_f32(&self, row: &[f32]) -> Result<f64> {
        self.ensemble.predict_row_f32(row)
    }

    /// Predicts the post-transformed output for a single `f64` feature row.
    #[inline]
    pub fn predict_row_f64(&self, row: &[f64]) -> Result<f64> {
        self.ensemble.predict_row_f64(row)
    }

    /// Zero-allocation batch raw-margin prediction over a row-major `f32` view into `out`.
    #[inline]
    pub fn predict_raw_row_major_f32_into(
        &self,
        view: RowMajorView<'_, f32>,
        out: &mut [f64],
        pool: &ThreadPool,
    ) -> Result<()> {
        self.ensemble
            .predict_row_major_f32_into(view, true, out, pool)
    }

    /// Zero-allocation batch raw-margin prediction over a row-major `f64` view into `out`.
    #[inline]
    pub fn predict_raw_row_major_f64_into(
        &self,
        view: RowMajorView<'_, f64>,
        out: &mut [f64],
        pool: &ThreadPool,
    ) -> Result<()> {
        self.ensemble
            .predict_row_major_f64_into(view, true, out, pool)
    }

    /// Zero-allocation batch raw-margin prediction over any [`RowBlockView`] into `out`.
    #[inline]
    pub fn predict_raw_block_into(
        &self,
        view: RowBlockView<'_>,
        out: &mut [f64],
        pool: &ThreadPool,
    ) -> Result<()> {
        self.ensemble.predict_block_into(view, true, out, pool)
    }

    /// Zero-allocation batch post-transformed prediction over a row-major `f32` view into `out`.
    #[inline]
    pub fn predict_row_major_f32_into(
        &self,
        view: RowMajorView<'_, f32>,
        out: &mut [f64],
        pool: &ThreadPool,
    ) -> Result<()> {
        self.ensemble
            .predict_row_major_f32_into(view, false, out, pool)
    }

    /// Zero-allocation batch post-transformed prediction over a row-major `f64` view into `out`.
    #[inline]
    pub fn predict_row_major_f64_into(
        &self,
        view: RowMajorView<'_, f64>,
        out: &mut [f64],
        pool: &ThreadPool,
    ) -> Result<()> {
        self.ensemble
            .predict_row_major_f64_into(view, false, out, pool)
    }

    /// Zero-allocation batch post-transformed prediction over any [`RowBlockView`] into `out`.
    #[inline]
    pub fn predict_block_into(
        &self,
        view: RowBlockView<'_>,
        out: &mut [f64],
        pool: &ThreadPool,
    ) -> Result<()> {
        self.ensemble.predict_block_into(view, false, out, pool)
    }

    /// Predicts raw additive margins for a row-major `f32` matrix view.
    pub fn predict_raw_row_major_f32(&self, view: RowMajorView<'_, f32>) -> Result<Vec<f64>> {
        self.predict_block_alloc(RowBlockView::from(view), true)
    }

    /// Predicts raw additive margins for a row-major `f64` matrix view.
    pub fn predict_raw_row_major_f64(&self, view: RowMajorView<'_, f64>) -> Result<Vec<f64>> {
        self.predict_block_alloc(RowBlockView::from(view), true)
    }

    /// Predicts raw additive margins for any [`RowBlockView`].
    pub fn predict_raw_block(&self, view: RowBlockView<'_>) -> Result<Vec<f64>> {
        self.predict_block_alloc(view, true)
    }

    /// Predicts post-transformed outputs for a row-major `f32` matrix view.
    pub fn predict_row_major_f32(&self, view: RowMajorView<'_, f32>) -> Result<Vec<f64>> {
        self.predict_block_alloc(RowBlockView::from(view), false)
    }

    /// Predicts post-transformed outputs for a row-major `f64` matrix view.
    pub fn predict_row_major_f64(&self, view: RowMajorView<'_, f64>) -> Result<Vec<f64>> {
        self.predict_block_alloc(RowBlockView::from(view), false)
    }

    /// Predicts post-transformed outputs for any [`RowBlockView`].
    pub fn predict_block(&self, view: RowBlockView<'_>) -> Result<Vec<f64>> {
        self.predict_block_alloc(view, false)
    }

    fn predict_block_alloc(&self, view: RowBlockView<'_>, raw_margin: bool) -> Result<Vec<f64>> {
        let work = view.n_rows().saturating_mul(self.num_trees().max(1));
        let pool = if work < CONVENIENCE_PARALLEL_PREDICT_WORK {
            ThreadPool::new(1)?
        } else {
            ThreadPool::from_config(&self.config.parallelism)?
        };
        self.ensemble.predict_block(view, raw_margin, &pool)
    }
}

fn validate_numerical_feature_kinds(kinds: &[FeatureKind], expected_cols: usize) -> Result<()> {
    if kinds.len() != expected_cols {
        return Err(ArborError::ShapeMismatch {
            context: "GbdtBooster::feature_kinds",
            expected: expected_cols,
            actual: kinds.len(),
        });
    }
    for (col, &kind) in kinds.iter().enumerate() {
        if matches!(kind, FeatureKind::Categorical { .. }) {
            return Err(ArborError::InvalidConfig {
                field: "feature_kinds",
                reason: format!(
                    "FeatureKind::Categorical at column {col} is not yet supported in M3 (planned for M5)"
                ),
            });
        }
    }
    Ok(())
}

fn validate_optional_init_score(init_score: Option<&[f64]>, expected_rows: usize) -> Result<()> {
    let Some(scores) = init_score else {
        return Ok(());
    };
    if scores.len() != expected_rows {
        return Err(ArborError::ShapeMismatch {
            context: "init_score",
            expected: expected_rows,
            actual: scores.len(),
        });
    }
    for (idx, &v) in scores.iter().enumerate() {
        if !v.is_finite() {
            return Err(ArborError::InvalidFloat {
                context: "init_score",
                index: idx,
                value: v,
            });
        }
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::metrics;
    use arborsum_core::config::{DeterminismConfig, ObjectiveSpec, TreeGrowthPolicy};
    use arborsum_core::dataset::{ColMajorView, CsrView};
    use arborsum_core::synthetic::{SyntheticDataset, SyntheticSpec, WorkloadKind, WorkloadScale};

    // M3-T28: Input view invariance (RowMajor == ColMajor == Csr, f32 == f64).
    #[test]
    fn m3_t28_input_view_invariance_row_col_csr_f32_f64() {
        let n_rows = 240usize;
        let n_cols = 8usize;
        let mut rm_f32 = vec![0.0_f32; n_rows * n_cols];
        let mut targets = vec![0.0_f32; n_rows];

        for r in 0..n_rows {
            for c in 0..n_cols {
                let v = if (r + c * 3) % 19 == 0 {
                    f32::NAN
                } else if (r + c) % 4 == 0 {
                    0.0_f32
                } else {
                    (((r * 13 + c * 7) % 29) as f32) - 14.0
                };
                rm_f32[r * n_cols + c] = v;
            }
            let x0 = rm_f32[r * n_cols];
            let x1 = rm_f32[r * n_cols + 1];
            let f0 = if x0.is_nan() { 3.0 } else { x0 * 0.25 };
            let f1 = if x1.is_nan() { -2.0 } else { x1 * -0.15 };
            targets[r] = f0 + f1 + if (r % 5) == 0 { 1.5 } else { -0.5 };
        }
        let rm_f64: Vec<f64> = rm_f32.iter().map(|&v| f64::from(v)).collect();

        let mut cm_f32 = Vec::with_capacity(n_rows * n_cols);
        let mut cm_f64 = Vec::with_capacity(n_rows * n_cols);
        for c in 0..n_cols {
            for r in 0..n_rows {
                cm_f32.push(rm_f32[r * n_cols + c]);
                cm_f64.push(rm_f64[r * n_cols + c]);
            }
        }

        let mut indptr = Vec::with_capacity(n_rows + 1);
        let mut indices = Vec::new();
        let mut csr_f32_vals = Vec::new();
        let mut csr_f64_vals = Vec::new();
        indptr.push(0);
        for r in 0..n_rows {
            for c in 0..n_cols {
                let v = rm_f32[r * n_cols + c];
                if v.is_nan() || v != 0.0 {
                    indices.push(c as u32);
                    csr_f32_vals.push(v);
                    csr_f64_vals.push(f64::from(v));
                }
            }
            indptr.push(csr_f32_vals.len());
        }

        let mut cfg = BoostingConfig {
            objective: ObjectiveSpec::L2,
            n_estimators: 12,
            learning_rate: 0.15,
            subsample: 0.8,
            colsample_bytree: 0.75,
            colsample_bynode: 0.75,
            ..BoostingConfig::default()
        };
        cfg.growth.policy = TreeGrowthPolicy::LeafWise {
            num_leaves: 11,
            max_depth: Some(5),
        };
        cfg.growth.min_child_samples = 4;
        cfg.determinism = DeterminismConfig {
            seed: 777,
            deterministic: true,
            deterministic_row_block_size: 64,
        };
        cfg.parallelism.num_threads = Some(2);

        let booster = GbdtBooster::new(cfg).unwrap();
        let v_rm32 = RowMajorView::try_new(&rm_f32, n_rows, n_cols).unwrap();
        let v_rm64 = RowMajorView::try_new(&rm_f64, n_rows, n_cols).unwrap();
        let v_cm32 = ColMajorView::try_new(&cm_f32, n_rows, n_cols).unwrap();
        let v_cm64 = ColMajorView::try_new(&cm_f64, n_rows, n_cols).unwrap();
        let v_csr32 = CsrView::try_new(n_rows, n_cols, &indptr, &indices, &csr_f32_vals).unwrap();
        let v_csr64 = CsrView::try_new(n_rows, n_cols, &indptr, &indices, &csr_f64_vals).unwrap();

        let m_rm32 = booster.fit_row_major_f32(v_rm32, &targets).unwrap();
        let m_rm64 = booster.fit_row_major_f64(v_rm64, &targets).unwrap();
        let m_cm32 = booster
            .fit_block(RowBlockView::from(v_cm32), &targets)
            .unwrap();
        let m_cm64 = booster
            .fit_block(RowBlockView::from(v_cm64), &targets)
            .unwrap();
        let m_csr32 = booster
            .fit_block(RowBlockView::from(v_csr32), &targets)
            .unwrap();
        let m_csr64 = booster
            .fit_block(RowBlockView::from(v_csr64), &targets)
            .unwrap();

        assert_eq!(m_rm32, m_rm64);
        assert_eq!(m_rm32, m_cm32);
        assert_eq!(m_rm32, m_cm64);
        assert_eq!(m_rm32, m_csr32);
        assert_eq!(m_rm32, m_csr64);

        let p_rm32 = m_rm32.predict_row_major_f32(v_rm32).unwrap();
        let p_rm64 = m_rm64.predict_row_major_f64(v_rm64).unwrap();
        let p_cm32 = m_cm32.predict_block(RowBlockView::from(v_cm32)).unwrap();
        let p_cm64 = m_cm64.predict_block(RowBlockView::from(v_cm64)).unwrap();
        let p_csr32 = m_csr32.predict_block(RowBlockView::from(v_csr32)).unwrap();
        let p_csr64 = m_csr64.predict_block(RowBlockView::from(v_csr64)).unwrap();

        for other in [&p_rm64, &p_cm32, &p_cm64, &p_csr32, &p_csr64] {
            for (r, (&a, &b)) in p_rm32.iter().zip(other.iter()).enumerate() {
                assert_eq!(
                    a.to_bits(),
                    b.to_bits(),
                    "prediction bit mismatch at row {r}"
                );
            }
        }
    }

    // M3-T29: Explicit unsupported-feature rejection (M5 objectives, groups, Categorical).
    #[test]
    fn m3_t29_explicit_unsupported_feature_rejection() {
        let unsupported_objectives = [
            ObjectiveSpec::L1,
            ObjectiveSpec::Huber { delta: 1.5 },
            ObjectiveSpec::Quantile { alpha: 0.5 },
            ObjectiveSpec::Poisson {
                max_delta_step: 0.7,
            },
            ObjectiveSpec::Tweedie {
                variance_power: 1.5,
            },
            ObjectiveSpec::MulticlassSoftmax { num_classes: 4 },
            ObjectiveSpec::LambdaRank {
                ndcg_truncation: 10,
            },
        ];

        for obj in unsupported_objectives {
            let cfg = BoostingConfig {
                objective: obj,
                ..BoostingConfig::default()
            };
            assert!(
                matches!(
                    GbdtBooster::new(cfg),
                    Err(ArborError::InvalidConfig {
                        field: "objective",
                        ..
                    })
                ),
                "expected InvalidConfig for unsupported objective {obj:?}"
            );
        }

        // Valid booster rejecting `groups: Some(..)` and `FeatureKind::Categorical`.
        let booster = GbdtBooster::new(BoostingConfig::default()).unwrap();
        let feats = [0.0_f32, 1.0, 2.0, 3.0, 1.0, 0.0, 2.0, 1.0];
        let targets = [1.0_f32, 2.0, 3.0, 4.0];
        let view = RowMajorView::try_new(&feats, 4, 2).unwrap();

        let groups = [2_u32, 2];
        assert!(matches!(
            booster.fit_row_major_f32_with_options(
                view,
                &targets,
                FitOptions::new().with_groups(&groups)
            ),
            Err(ArborError::InvalidConfig {
                field: "groups",
                ..
            })
        ));

        let cat_kinds = [
            FeatureKind::Numerical,
            FeatureKind::Categorical { cardinality: 4 },
        ];
        assert!(matches!(
            booster.fit_row_major_f32_with_options(
                view,
                &targets,
                FitOptions::new().with_feature_kinds(&cat_kinds),
            ),
            Err(ArborError::InvalidConfig {
                field: "feature_kinds",
                ..
            })
        ));

        // Also reject pre-quantized dataset carrying a categorical column!
        let pool = ThreadPool::new(1).unwrap();
        let (cat_ds, cat_mappers) = QuantizedDataset::from_row_major_f32(
            view,
            &cat_kinds,
            &booster.config().binning,
            &booster.config().determinism,
            &pool,
        )
        .unwrap();
        assert!(matches!(
            booster.fit_quantized(&cat_ds, &cat_mappers, &targets),
            Err(ArborError::InvalidConfig {
                field: "feature_kinds",
                ..
            })
        ));
    }

    #[test]
    fn sample_weight_init_score_and_feature_importance_work_end_to_end() {
        let ds = SyntheticDataset::generate(&SyntheticSpec::for_workload(
            WorkloadKind::DenseRegression,
            WorkloadScale::Smoke,
            13,
        ))
        .unwrap();
        let view = RowMajorView::try_new(&ds.features, ds.n_rows, ds.n_cols).unwrap();
        let weights: Vec<f32> = (0..ds.n_rows)
            .map(|r| if r % 3 == 0 { 2.0 } else { 1.0 })
            .collect();

        let mut cfg = BoostingConfig {
            objective: ObjectiveSpec::L2,
            n_estimators: 30,
            learning_rate: 0.1,
            ..BoostingConfig::default()
        };
        cfg.parallelism.num_threads = Some(2);
        let booster = GbdtBooster::new(cfg).unwrap();

        // First fit without init_score to obtain the exact weighted mean base_score.
        let model_base = booster
            .fit_row_major_f32_with_options(
                view,
                &ds.targets,
                FitOptions::new().with_sample_weight(&weights),
            )
            .unwrap();
        let base_score = model_base.ensemble().base_scores()[0];

        // Passing constant `init_score = vec![base_score; n_rows]` must match `init_score = None`
        // identically on all predictions (`init_score[i] + delta[i] == pred_base[i]`)!
        let const_init = vec![base_score; ds.n_rows];
        let model = booster
            .fit_row_major_f32_with_options(
                view,
                &ds.targets,
                FitOptions::new()
                    .with_sample_weight(&weights)
                    .with_init_score(&const_init),
            )
            .unwrap();

        assert_eq!(model.ensemble().base_scores(), &[0.0]);
        assert_eq!(model.num_trees(), 30);
        assert_eq!(model.n_features(), ds.n_cols);
        assert_eq!(model.feature_importance_split().len(), ds.n_cols);
        assert_eq!(model.feature_importance_gain().len(), ds.n_cols);

        let total_splits: u64 = model.feature_importance_split().iter().sum();
        let expected_internal_nodes: u64 = model
            .ensemble()
            .trees()
            .iter()
            .map(|t| (t.num_leaves() - 1) as u64)
            .sum();
        assert_eq!(total_splits, expected_internal_nodes);
        assert!(model.feature_importance_gain().iter().sum::<f64>() > 0.0);

        let preds_base = model_base.predict_row_major_f32(view).unwrap();
        let delta_preds = model.predict_raw_row_major_f32(view).unwrap();
        let combined: Vec<f64> = delta_preds
            .iter()
            .zip(&const_init)
            .map(|(&d, &s)| d + s)
            .collect();
        for (r, (&a, &b)) in combined.iter().zip(&preds_base).enumerate() {
            assert!(
                (a - b).abs() < 1e-12,
                "constant init_score mismatch at row {r}: {a} vs {b}"
            );
        }
        let rmse_after = metrics::rmse(&combined, &ds.targets, Some(&weights)).unwrap();
        let rmse_before = metrics::rmse(&const_init, &ds.targets, Some(&weights)).unwrap();
        assert!(rmse_after < rmse_before * 0.5);

        // Verify quantized OOB score updates during training match raw-float FlatTree inference
        // bit-for-bit on every training row when subsample < 1.0 and NaNs are present!
        let bin_ds = SyntheticDataset::generate(&SyntheticSpec::for_workload(
            WorkloadKind::DenseBinary,
            WorkloadScale::Smoke,
            99,
        ))
        .unwrap();
        let bin_view =
            RowMajorView::try_new(&bin_ds.features, bin_ds.n_rows, bin_ds.n_cols).unwrap();
        let mut sub_cfg = BoostingConfig {
            objective: ObjectiveSpec::BinaryLogLoss,
            n_estimators: 12,
            learning_rate: 0.1,
            subsample: 0.65,
            colsample_bytree: 0.8,
            colsample_bynode: 0.8,
            ..BoostingConfig::default()
        };
        sub_cfg.determinism.deterministic = true;
        sub_cfg.parallelism.num_threads = Some(4);
        let pool = ThreadPool::new(4).unwrap();
        let (qds, qmappers) = QuantizedDataset::from_row_major_f32(
            bin_view,
            &bin_ds.feature_kinds,
            &sub_cfg.binning,
            &sub_cfg.determinism,
            &pool,
        )
        .unwrap();
        let mut ws = GbdtWorkspace::try_new(&sub_cfg, &qds, &qmappers, &pool).unwrap();
        let mut tbuf = ws.allocate_tree_buffer();
        let tt = TrainingTargets::new(&bin_ds.targets);
        let base = ws.init_scores_from_targets(&tt, None, &pool).unwrap();
        let mut ens = TreeEnsemble::try_empty(
            qds.n_features(),
            vec![base],
            arborsum_core::tree::PostTransform::Sigmoid,
        )
        .unwrap();
        for it in 0..sub_cfg.n_estimators as usize {
            let tree = ws
                .build_next_tree(it, 0, &qds, &qmappers, &tt, &pool, &mut tbuf)
                .unwrap();
            ens.push_tree(tree).unwrap();
        }
        let mut raw_infer = vec![0.0_f64; bin_ds.n_rows];
        ens.predict_row_major_f32_into(bin_view, true, &mut raw_infer, &pool)
            .unwrap();
        for (r, (&train_score, &infer_score)) in ws.scores().iter().zip(&raw_infer).enumerate() {
            assert_eq!(
                train_score.to_bits(),
                infer_score.to_bits(),
                "training score vs FlatTree raw inference mismatch at row {r}: {train_score} vs {infer_score}"
            );
        }
    }

    #[test]
    fn m4_model_fit_block_view_invariance_with_efb_and_row_major_modes() {
        use arborsum_core::config::{BinningConfig, ParallelMode, ParallelismConfig};

        let synth = SyntheticDataset::generate(&SyntheticSpec {
            kind: WorkloadKind::WideSparseEfb,
            scale: WorkloadScale::Smoke,
            n_rows: 400,
            n_cols: 64,
            seed: 2026,
        })
        .unwrap();
        let csr = synth.to_csr().unwrap();
        let rm_view = RowMajorView::try_new(&synth.features, synth.n_rows, synth.n_cols).unwrap();
        let csr_view = csr.as_view().unwrap();

        let mut cfg_auto = BoostingConfig {
            objective: ObjectiveSpec::L2,
            n_estimators: 8,
            learning_rate: 0.1,
            subsample: 0.8,
            colsample_bytree: 0.8,
            colsample_bynode: 0.8,
            binning: BinningConfig {
                max_bin: 64,
                min_data_in_bin: 2,
                subsample_for_bin: synth.n_rows,
                enable_efb: true,
                max_efb_conflict_rate: 1e-4,
                sparse_threshold: 0.7,
            },
            determinism: DeterminismConfig {
                seed: 88,
                deterministic: true,
                deterministic_row_block_size: 128,
            },
            parallelism: ParallelismConfig {
                num_threads: Some(2),
                mode: ParallelMode::Auto,
            },
            ..BoostingConfig::default()
        };
        cfg_auto.growth.min_child_samples = 4;

        let mut cfg_row = cfg_auto.clone();
        cfg_row.parallelism.mode = ParallelMode::ForceRowWise;

        let m_rm_auto = GbdtBooster::new(cfg_auto)
            .unwrap()
            .fit_row_major_f32(rm_view, &synth.targets)
            .unwrap();
        let m_csr_row = GbdtBooster::new(cfg_row)
            .unwrap()
            .fit_block(RowBlockView::from(csr_view), &synth.targets)
            .unwrap();

        assert_eq!(m_rm_auto.ensemble(), m_csr_row.ensemble());
        assert_eq!(m_rm_auto.mappers(), m_csr_row.mappers());
        assert_eq!(
            m_rm_auto.feature_importance_split(),
            m_csr_row.feature_importance_split()
        );
        for (f, (&ga, &gb)) in m_rm_auto
            .feature_importance_gain()
            .iter()
            .zip(m_csr_row.feature_importance_gain())
            .enumerate()
        {
            assert_eq!(
                ga.to_bits(),
                gb.to_bits(),
                "gain importance bit mismatch at feature {f}"
            );
        }
        assert_eq!(
            m_rm_auto.training_metrics().len(),
            m_csr_row.training_metrics().len()
        );
        for (i, (ma, mb)) in m_rm_auto
            .training_metrics()
            .iter()
            .zip(m_csr_row.training_metrics())
            .enumerate()
        {
            assert_eq!(ma.iteration, mb.iteration);
            assert_eq!(ma.metric_name, mb.metric_name);
            assert_eq!(
                ma.loss.to_bits(),
                mb.loss.to_bits(),
                "training metric bit mismatch at iter {i}"
            );
        }
        let p_rm = m_rm_auto.predict_row_major_f32(rm_view).unwrap();
        let p_csr = m_csr_row
            .predict_block(RowBlockView::from(csr_view))
            .unwrap();
        for (r, (&a, &b)) in p_rm.iter().zip(&p_csr).enumerate() {
            assert_eq!(a.to_bits(), b.to_bits(), "bit mismatch at row {r}");
        }
    }
}
