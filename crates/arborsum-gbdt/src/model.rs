//! User-facing [`GbdtBooster`] training driver and [`GbdtModel`] inference container.
//!
//! All code in this module is 100% safe Rust (`#![forbid(unsafe_code)]`).

#![forbid(unsafe_code)]

use core::ops::Range;
use core::sync::atomic::{AtomicUsize, Ordering};
use std::sync::Mutex;

use arborsum_core::binning::{BinLookup, BinMapper, BinMappers};
use arborsum_core::config::{BoostingConfig, BoostingType, MultiOutputStrategy, TreeGrowthPolicy};
use arborsum_core::dataset::{
    ColMajorView, CsrView, QuantizedDataset, RowBlockView, RowMajorView, check_slice_shape,
    validate_finite_slice_f64,
};
use arborsum_core::error::{ArborError, Result};
use arborsum_core::parallel::{CacheLineAligned, ThreadPool};
use arborsum_core::tree::TreeEnsemble;
use arborsum_core::types::{FeatureKind, FloatSlice};

use crate::builder::{
    EVAL_UNSEEN_MISSING_BIN, GbdtWorkspace, ObjectiveDispatch, TrainingMemoryEstimate,
    estimate_training_bytes, estimate_training_memory, eval_ensemble_into_block_bins_scores,
    eval_ensemble_into_quantized_scores, validate_dataset_and_mappers, validate_feature_kinds,
    validate_row_subset,
};
use crate::metrics::{
    BuiltinMetric, EarlyStopAction, EarlyStoppingTracker, EvalScratch, EvalTargets, Metric,
    TrainingMetric,
};
use crate::objective::{
    BuiltinObjective, Objective, TrainingTargets, validate_supported_objective,
};
use crate::split::{InteractionTracker, validate_monotone_constraints};

/// Minimum `(rows * trees)` work threshold before spawning a multi-thread pool for convenience
/// allocating batch predictions when the caller does not supply an existing [`ThreadPool`].
const CONVENIENCE_PARALLEL_PREDICT_WORK: usize = 8_192;

/// Minimum `(rows * cols)` cell count before parallelizing upfront validation-block quantization.
const PARALLEL_EVAL_QUANT_CELLS: usize = 16_384;

/// Maximum stack-allocated worker slots for parallel upfront validation quantization.
const MAX_EVAL_QUANT_SLOTS: usize = 64;

/// Feature matrix source for an [`EvalSet`] passed via [`FitOptions::eval_set`].
#[derive(Clone, Copy, Debug)]
pub enum EvalFeatures<'a> {
    /// Raw `f32`/`f64` feature block quantized once upfront using the fitted training [`BinMappers`].
    Block(RowBlockView<'a>),
    /// Pre-quantized validation dataset sharing the training [`BinMappers`] schema.
    Quantized(&'a QuantizedDataset),
    /// Zero-copy row subset of a shared pre-quantized [`QuantizedDataset`] without copying
    /// feature columns.
    QuantizedSubset {
        /// Shared pre-quantized dataset.
        dataset: &'a QuantizedDataset,
        /// Validated in-bounds row indices into `dataset` (`len >= 1`, each `< dataset.n_rows()`).
        rows: &'a [u32],
    },
}

impl EvalFeatures<'_> {
    /// Number of validation rows.
    #[inline]
    pub fn n_rows(&self) -> usize {
        match self {
            Self::Block(b) => b.n_rows(),
            Self::Quantized(q) => q.n_rows(),
            Self::QuantizedSubset { rows, .. } => rows.len(),
        }
    }

    /// Number of validation feature columns.
    #[inline]
    pub fn n_cols(&self) -> usize {
        match self {
            Self::Block(b) => b.n_cols(),
            Self::Quantized(q) => q.n_features(),
            Self::QuantizedSubset { dataset, .. } => dataset.n_features(),
        }
    }
}

/// Validation dataset and optional evaluation metric used for incremental per-iteration validation
/// tracking and optional early stopping during GBDT training.
#[derive(Clone, Copy, Debug)]
pub struct EvalSet<'a> {
    /// Validation feature matrix (raw block or pre-quantized dataset).
    pub features: EvalFeatures<'a>,
    /// Validation target values (`f32` or `f64`) of length `n_val_rows`.
    pub targets: FloatSlice<'a>,
    /// Optional non-negative finite validation sample weights (`f32` or `f64`) of length `n_val_rows`.
    pub sample_weight: Option<FloatSlice<'a>>,
    /// Optional finite validation initial raw margins of length `n_val_rows * num_outputs`.
    pub init_score: Option<&'a [f64]>,
    /// Optional validation ranking query groups (required for ranking metrics like `NdcgAtK`).
    pub groups: Option<&'a [u32]>,
    /// Optional explicit or custom [`Metric`]; when `None`, defaults to the canonical built-in
    /// metric matching `BoostingConfig::objective`.
    pub metric: Option<&'a dyn Metric>,
}

impl<'a> EvalSet<'a> {
    /// Constructs an [`EvalSet`] from any zero-copy [`RowBlockView`] and `f32` target slice.
    #[inline]
    pub const fn from_block(features: RowBlockView<'a>, targets: &'a [f32]) -> Self {
        Self::from_block_targets(features, FloatSlice::F32(targets))
    }

    /// Constructs an [`EvalSet`] from any zero-copy [`RowBlockView`] and `f64` target slice.
    #[inline]
    pub const fn from_block_f64(features: RowBlockView<'a>, targets: &'a [f64]) -> Self {
        Self::from_block_targets(features, FloatSlice::F64(targets))
    }

    /// Constructs an [`EvalSet`] from any zero-copy [`RowBlockView`] and [`FloatSlice`] targets.
    #[inline]
    pub const fn from_block_targets(features: RowBlockView<'a>, targets: FloatSlice<'a>) -> Self {
        Self {
            features: EvalFeatures::Block(features),
            targets,
            sample_weight: None,
            init_score: None,
            groups: None,
            metric: None,
        }
    }

    /// Constructs an [`EvalSet`] from a row-major `f32` matrix view and `f32` target slice.
    #[inline]
    pub const fn from_row_major_f32(features: RowMajorView<'a, f32>, targets: &'a [f32]) -> Self {
        Self::from_block(RowBlockView::RowMajorF32(features), targets)
    }

    /// Constructs an [`EvalSet`] from a row-major `f64` matrix view and `f64` target slice.
    #[inline]
    pub const fn from_row_major_f64(features: RowMajorView<'a, f64>, targets: &'a [f64]) -> Self {
        Self::from_block_f64(RowBlockView::RowMajorF64(features), targets)
    }

    /// Constructs an [`EvalSet`] directly from a pre-quantized [`QuantizedDataset`] and `f32` targets.
    #[inline]
    pub const fn from_quantized(dataset: &'a QuantizedDataset, targets: &'a [f32]) -> Self {
        Self::from_quantized_targets(dataset, FloatSlice::F32(targets))
    }

    /// Constructs an [`EvalSet`] directly from a pre-quantized [`QuantizedDataset`] and `f64` targets.
    #[inline]
    pub const fn from_quantized_f64(dataset: &'a QuantizedDataset, targets: &'a [f64]) -> Self {
        Self::from_quantized_targets(dataset, FloatSlice::F64(targets))
    }

    /// Constructs an [`EvalSet`] directly from a pre-quantized [`QuantizedDataset`] and
    /// [`FloatSlice`] targets.
    #[inline]
    pub const fn from_quantized_targets(
        dataset: &'a QuantizedDataset,
        targets: FloatSlice<'a>,
    ) -> Self {
        Self {
            features: EvalFeatures::Quantized(dataset),
            targets,
            sample_weight: None,
            init_score: None,
            groups: None,
            metric: None,
        }
    }

    /// Constructs an [`EvalSet`] from a zero-copy row subset of a shared pre-quantized
    /// [`QuantizedDataset`] and `f32` targets aligned 1:1 with `rows`.
    #[inline]
    pub const fn from_quantized_subset(
        dataset: &'a QuantizedDataset,
        rows: &'a [u32],
        targets: &'a [f32],
    ) -> Self {
        Self::from_quantized_subset_targets(dataset, rows, FloatSlice::F32(targets))
    }

    /// Constructs an [`EvalSet`] from a zero-copy row subset of a shared pre-quantized
    /// [`QuantizedDataset`] and `f64` targets aligned 1:1 with `rows`.
    #[inline]
    pub const fn from_quantized_subset_f64(
        dataset: &'a QuantizedDataset,
        rows: &'a [u32],
        targets: &'a [f64],
    ) -> Self {
        Self::from_quantized_subset_targets(dataset, rows, FloatSlice::F64(targets))
    }

    /// Constructs an [`EvalSet`] from a zero-copy row subset of a shared pre-quantized
    /// [`QuantizedDataset`] and [`FloatSlice`] targets aligned 1:1 with `rows`.
    #[inline]
    pub const fn from_quantized_subset_targets(
        dataset: &'a QuantizedDataset,
        rows: &'a [u32],
        targets: FloatSlice<'a>,
    ) -> Self {
        Self {
            features: EvalFeatures::QuantizedSubset { dataset, rows },
            targets,
            sample_weight: None,
            init_score: None,
            groups: None,
            metric: None,
        }
    }

    /// Attaches `f32` validation sample weights of length `n_val_rows`.
    #[inline]
    pub const fn with_sample_weight(mut self, sample_weight: &'a [f32]) -> Self {
        self.sample_weight = Some(FloatSlice::F32(sample_weight));
        self
    }

    /// Attaches `f64` validation sample weights of length `n_val_rows`.
    #[inline]
    pub const fn with_sample_weight_f64(mut self, sample_weight: &'a [f64]) -> Self {
        self.sample_weight = Some(FloatSlice::F64(sample_weight));
        self
    }

    /// Attaches validation sample weights from a [`FloatSlice`] of length `n_val_rows`.
    #[inline]
    pub const fn with_sample_weight_slice(mut self, sample_weight: FloatSlice<'a>) -> Self {
        self.sample_weight = Some(sample_weight);
        self
    }

    /// Attaches validation initial raw margins of length `n_val_rows * num_outputs`.
    #[inline]
    pub const fn with_init_score(mut self, init_score: &'a [f64]) -> Self {
        self.init_score = Some(init_score);
        self
    }

    /// Attaches validation ranking query groups.
    #[inline]
    pub const fn with_groups(mut self, groups: &'a [u32]) -> Self {
        self.groups = Some(groups);
        self
    }

    /// Attaches an explicit built-in or custom [`Metric`] for validation scoring & early stopping.
    #[inline]
    pub const fn with_metric(mut self, metric: &'a dyn Metric) -> Self {
        self.metric = Some(metric);
        self
    }
}

/// Optional training modifiers passed to [`GbdtBooster`] `*_with_options` and `*_with_pool` APIs.
#[derive(Clone, Copy, Debug, Default)]
pub struct FitOptions<'a> {
    /// Optional non-negative finite per-sample weights (`f32` or `f64`) of length `n_rows`.
    pub sample_weight: Option<FloatSlice<'a>>,
    /// Optional finite initial raw margins of length `n_rows * num_outputs` (row-major).
    ///
    /// When supplied, boosting starts from `init_score` and the resulting [`TreeEnsemble`]
    /// stores `base_scores = vec![0.0; num_outputs]` (predicting the additive residual correction).
    pub init_score: Option<&'a [f64]>,
    /// Optional per-column feature domains of length `n_cols` (defaults to all
    /// [`FeatureKind::Numerical`]; supports both numerical and [`FeatureKind::Categorical`]).
    pub feature_kinds: Option<&'a [FeatureKind]>,
    /// Optional ranking query group sizes (required by `LambdaRank` and `XeNdcg`; rejected by
    /// non-ranking objectives).
    pub groups: Option<&'a [u32]>,
    /// Optional validation set for incremental per-iteration scoring and early stopping.
    pub eval_set: Option<EvalSet<'a>>,
    /// Optional user-defined custom [`Objective`] overriding `BoostingConfig::objective`.
    pub custom_objective: Option<&'a dyn Objective>,
    /// Relative improvement tolerance (`>= 0.0`, finite, default `0.0`) used by validation
    /// [`EarlyStoppingTracker`]: minimization requires `score < best - rtol * |best|`,
    /// maximization requires `score > best + rtol * |best|`.
    pub early_stopping_rtol: f64,
    /// Optional zero-copy row-subset indices (`len >= 1`, strictly unique, each `< dataset.n_rows()`)
    /// for training directly on a shared [`QuantizedDataset`] (or raw feature matrix) without
    /// re-binning or copying feature columns.
    ///
    /// When `Some(rows)`, `targets` (`len == rows.len() * objective.target_cols()`),
    /// `sample_weight` (`len == rows.len()`), `init_score` (`len == rows.len() * num_outputs`),
    /// and `groups` (summing to `rows.len()`) are aligned 1:1 with `rows`, and
    /// [`TrainingTargets::row_indices`] receives `Some(rows)`.
    pub train_rows: Option<&'a [u32]>,
}

impl<'a> FitOptions<'a> {
    /// Constructs default empty options (unweighted, auto-initialized, all-numerical, ungrouped,
    /// `early_stopping_rtol = 0.0`, full dataset).
    #[inline]
    pub const fn new() -> Self {
        Self {
            sample_weight: None,
            init_score: None,
            feature_kinds: None,
            groups: None,
            eval_set: None,
            custom_objective: None,
            early_stopping_rtol: 0.0,
            train_rows: None,
        }
    }

    /// Attaches `f32` per-sample training weights of length `n_rows`.
    #[inline]
    pub const fn with_sample_weight(mut self, sample_weight: &'a [f32]) -> Self {
        self.sample_weight = Some(FloatSlice::F32(sample_weight));
        self
    }

    /// Attaches `f64` per-sample training weights of length `n_rows`.
    #[inline]
    pub const fn with_sample_weight_f64(mut self, sample_weight: &'a [f64]) -> Self {
        self.sample_weight = Some(FloatSlice::F64(sample_weight));
        self
    }

    /// Attaches per-sample training weights from a [`FloatSlice`] of length `n_rows`.
    #[inline]
    pub const fn with_sample_weight_slice(mut self, sample_weight: FloatSlice<'a>) -> Self {
        self.sample_weight = Some(sample_weight);
        self
    }

    /// Attaches custom per-row initial raw margins of length `n_rows * num_outputs` (row-major).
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

    /// Attaches ranking query group sizes (required by `LambdaRank` and `XeNdcg`).
    #[inline]
    pub const fn with_groups(mut self, groups: &'a [u32]) -> Self {
        self.groups = Some(groups);
        self
    }

    /// Attaches a validation [`EvalSet`] for incremental validation scoring and early stopping.
    #[inline]
    pub const fn with_eval_set(mut self, eval_set: EvalSet<'a>) -> Self {
        self.eval_set = Some(eval_set);
        self
    }

    /// Attaches a user-defined custom [`Objective`] implementation.
    #[inline]
    pub const fn with_custom_objective(mut self, objective: &'a dyn Objective) -> Self {
        self.custom_objective = Some(objective);
        self
    }

    /// Sets the relative improvement tolerance (`>= 0.0`, finite) for validation early stopping.
    #[inline]
    pub const fn with_early_stopping_rtol(mut self, rtol: f64) -> Self {
        self.early_stopping_rtol = rtol;
        self
    }

    /// Restricts training to a zero-copy row subset `train_rows` of the supplied dataset without
    /// re-binning or copying feature columns (must be non-empty, in-bounds, and strictly unique).
    #[inline]
    pub const fn with_train_rows(mut self, train_rows: &'a [u32]) -> Self {
        self.train_rows = Some(train_rows);
        self
    }
}

/// Validated GBDT training driver supporting all 16 built-in objectives (`L2`, `L1`, `Mape`,
/// `Huber`, `Quantile`, `Poisson`, `Tweedie`, `Gamma`, `BinaryLogLoss`, `MulticlassSoftmax`,
/// `MulticlassOva`, `MultiRMSE`, `MultiQuantile`, `NormalNLL`, `LambdaRank`, `XeNdcg`),
/// `LeafWise`/`DepthWise`/`Oblivious` tree growth, `SeparateTrees`/`VectorLeaf` multi-output
/// layouts, `Gbdt`/`Rf`/`Dart` boosting modes, native `f64` targets/weights &
/// `GradHessPrecision::{F32, F64}`, custom `&dyn Objective`, Fisher optimal categorical splits,
/// GOSS, monotone & interaction constraints, zero-copy row-subset training/eval, incremental
/// `fit_continue` continuation, and incremental `EvalSet` early stopping with optional `rtol`.
#[derive(Clone, Debug)]
pub struct GbdtBooster {
    config: BoostingConfig,
}

impl GbdtBooster {
    /// Creates a validated [`GbdtBooster`] from `config`, rejecting invalid hyperparameters with
    /// [`ArborError::InvalidConfig`].
    pub fn new(config: BoostingConfig) -> Result<Self> {
        config.validate()?;
        validate_supported_objective(config.objective.clone())?;
        Ok(Self { config })
    }

    /// Returns the validated [`BoostingConfig`] governing this booster.
    #[inline]
    pub fn config(&self) -> &BoostingConfig {
        &self.config
    }

    /// Estimates structured pre-flight training memory requirements (in bytes) for
    /// `(n_rows, n_features)` under this booster's configuration.
    ///
    /// # Errors
    ///
    /// Returns an error if `n_rows == 0`, `n_features == 0`, constraints do not match
    /// `n_features`, or byte arithmetic overflows `usize`.
    pub fn estimate_training_memory(
        &self,
        n_rows: usize,
        n_features: usize,
    ) -> Result<TrainingMemoryEstimate> {
        estimate_training_memory(n_rows, n_features, &self.config)
    }

    /// Estimates total peak training bytes (`quantize + fit`) for `(n_rows, n_features)` under
    /// this booster's configuration.
    ///
    /// # Errors
    ///
    /// Propagates errors from [`Self::estimate_training_memory`].
    pub fn estimate_training_bytes(&self, n_rows: usize, n_features: usize) -> Result<usize> {
        estimate_training_bytes(n_rows, n_features, &self.config)
    }

    /// Fits a [`GbdtModel`] directly from a validated row-major `f32` matrix view and `f32` targets.
    pub fn fit_row_major_f32(
        &self,
        features: RowMajorView<'_, f32>,
        targets: &[f32],
    ) -> Result<GbdtModel> {
        self.fit_block_with_options(RowBlockView::from(features), targets, FitOptions::default())
    }

    /// Fits a [`GbdtModel`] from a row-major `f32` matrix view and `f32` targets with [`FitOptions`].
    pub fn fit_row_major_f32_with_options(
        &self,
        features: RowMajorView<'_, f32>,
        targets: &[f32],
        options: FitOptions<'_>,
    ) -> Result<GbdtModel> {
        self.fit_block_with_options(RowBlockView::from(features), targets, options)
    }

    /// Fits a [`GbdtModel`] directly from a validated row-major `f64` matrix view and `f64` targets.
    pub fn fit_row_major_f64(
        &self,
        features: RowMajorView<'_, f64>,
        targets: &[f64],
    ) -> Result<GbdtModel> {
        self.fit_block_f64_with_options(
            RowBlockView::from(features),
            targets,
            FitOptions::default(),
        )
    }

    /// Fits a [`GbdtModel`] from a row-major `f64` matrix view and `f64` targets with [`FitOptions`].
    pub fn fit_row_major_f64_with_options(
        &self,
        features: RowMajorView<'_, f64>,
        targets: &[f64],
        options: FitOptions<'_>,
    ) -> Result<GbdtModel> {
        self.fit_block_f64_with_options(RowBlockView::from(features), targets, options)
    }

    /// Fits a [`GbdtModel`] from any zero-copy [`RowBlockView`] and `f32` targets.
    pub fn fit_block(&self, features: RowBlockView<'_>, targets: &[f32]) -> Result<GbdtModel> {
        self.fit_block_with_options(features, targets, FitOptions::default())
    }

    /// Fits a [`GbdtModel`] from any zero-copy [`RowBlockView`] and `f32` targets with [`FitOptions`].
    pub fn fit_block_with_options(
        &self,
        features: RowBlockView<'_>,
        targets: &[f32],
        options: FitOptions<'_>,
    ) -> Result<GbdtModel> {
        let pool = ThreadPool::from_config(&self.config.parallelism)?;
        self.fit_block_targets_with_pool(features, FloatSlice::F32(targets), options, &pool)
    }

    /// Fits a [`GbdtModel`] from any zero-copy [`RowBlockView`] and `f32` targets reusing an
    /// existing [`ThreadPool`].
    pub fn fit_block_with_pool(
        &self,
        features: RowBlockView<'_>,
        targets: &[f32],
        options: FitOptions<'_>,
        pool: &ThreadPool,
    ) -> Result<GbdtModel> {
        self.fit_block_targets_with_pool(features, FloatSlice::F32(targets), options, pool)
    }

    /// Fits a [`GbdtModel`] from any zero-copy [`RowBlockView`] and native `f64` targets.
    pub fn fit_block_f64(&self, features: RowBlockView<'_>, targets: &[f64]) -> Result<GbdtModel> {
        self.fit_block_f64_with_options(features, targets, FitOptions::default())
    }

    /// Fits a [`GbdtModel`] from any zero-copy [`RowBlockView`] and native `f64` targets with
    /// [`FitOptions`].
    pub fn fit_block_f64_with_options(
        &self,
        features: RowBlockView<'_>,
        targets: &[f64],
        options: FitOptions<'_>,
    ) -> Result<GbdtModel> {
        let pool = ThreadPool::from_config(&self.config.parallelism)?;
        self.fit_block_targets_with_pool(features, FloatSlice::F64(targets), options, &pool)
    }

    /// Fits a [`GbdtModel`] from any zero-copy [`RowBlockView`] and native `f64` targets reusing
    /// an existing [`ThreadPool`].
    pub fn fit_block_f64_with_pool(
        &self,
        features: RowBlockView<'_>,
        targets: &[f64],
        options: FitOptions<'_>,
        pool: &ThreadPool,
    ) -> Result<GbdtModel> {
        self.fit_block_targets_with_pool(features, FloatSlice::F64(targets), options, pool)
    }

    /// Fits a [`GbdtModel`] from any zero-copy [`RowBlockView`] and [`FloatSlice`] targets reusing
    /// an existing [`ThreadPool`].
    pub fn fit_block_targets_with_pool(
        &self,
        features: RowBlockView<'_>,
        targets: FloatSlice<'_>,
        options: FitOptions<'_>,
        pool: &ThreadPool,
    ) -> Result<GbdtModel> {
        let n_rows = features.n_rows();
        let n_cols = features.n_cols();

        validate_early_stopping_rtol(options.early_stopping_rtol)?;

        // Fail fast on unsupported options / invalid targets / invalid constraints before
        // quantizing the raw matrix.
        if self.config.early_stopping_rounds.is_some() && options.eval_set.is_none() {
            return Err(ArborError::InvalidConfig {
                field: "early_stopping_rounds",
                reason: "early_stopping_rounds requires FitOptions::eval_set to be provided"
                    .to_string(),
            });
        }

        let n_train = match options.train_rows {
            Some(rows) => {
                let _ = validate_row_subset("FitOptions::train_rows", rows, n_rows, true)?;
                rows.len()
            }
            None => n_rows,
        };

        let resolved = self.resolve_objective(options.custom_objective)?;
        let objective = resolved.as_dispatch();
        let num_outputs = objective.num_outputs();
        if num_outputs == 0 {
            return Err(ArborError::InvalidConfig {
                field: "objective",
                reason: "objective num_outputs must be >= 1, got 0".to_string(),
            });
        }
        let train_targets = TrainingTargets {
            targets,
            weights: options.sample_weight,
            groups: options.groups,
            row_indices: options.train_rows,
        };
        objective.validate_targets(&train_targets, n_train)?;
        validate_optional_init_score(options.init_score, n_train, num_outputs)?;

        let kinds_buf: Vec<FeatureKind>;
        let feature_kinds: &[FeatureKind] = match options.feature_kinds {
            Some(kinds) => {
                validate_feature_kinds(kinds, n_cols)?;
                kinds
            }
            None => {
                kinds_buf = vec![FeatureKind::Numerical; n_cols];
                &kinds_buf
            }
        };
        if let Some(mc) = &self.config.monotone_constraints {
            validate_monotone_constraints(mc, feature_kinds)?;
        }
        if let Some(ic) = &self.config.interaction_constraints {
            let _ = InteractionTracker::try_new(n_cols, 1, ic)?;
        }
        if let Some(eval_set) = options.eval_set {
            let _ = self.validate_eval_set_header(
                eval_set,
                n_cols,
                num_outputs,
                objective.target_cols(),
                options.custom_objective.is_some(),
            )?;
        }

        let (dataset, mappers) = QuantizedDataset::from_block(
            features,
            feature_kinds,
            &self.config.binning,
            &self.config.determinism,
            pool,
        )?;
        self.fit_quantized_targets_with_pool(&dataset, &mappers, targets, options, pool)
    }

    /// Fits a [`GbdtModel`] directly on a pre-quantized [`QuantizedDataset`] and `f32` targets.
    pub fn fit_quantized(
        &self,
        dataset: &QuantizedDataset,
        mappers: &BinMappers,
        targets: &[f32],
    ) -> Result<GbdtModel> {
        self.fit_quantized_with_options(dataset, mappers, targets, FitOptions::default())
    }

    /// Fits a [`GbdtModel`] on a pre-quantized [`QuantizedDataset`] and `f32` targets with [`FitOptions`].
    pub fn fit_quantized_with_options(
        &self,
        dataset: &QuantizedDataset,
        mappers: &BinMappers,
        targets: &[f32],
        options: FitOptions<'_>,
    ) -> Result<GbdtModel> {
        let pool = ThreadPool::from_config(&self.config.parallelism)?;
        self.fit_quantized_targets_with_pool(
            dataset,
            mappers,
            FloatSlice::F32(targets),
            options,
            &pool,
        )
    }

    /// Fits a [`GbdtModel`] on a pre-quantized [`QuantizedDataset`] and `f32` targets reusing an
    /// existing [`ThreadPool`].
    pub fn fit_quantized_with_pool(
        &self,
        dataset: &QuantizedDataset,
        mappers: &BinMappers,
        targets: &[f32],
        options: FitOptions<'_>,
        pool: &ThreadPool,
    ) -> Result<GbdtModel> {
        self.fit_quantized_targets_with_pool(
            dataset,
            mappers,
            FloatSlice::F32(targets),
            options,
            pool,
        )
    }

    /// Fits a [`GbdtModel`] directly on a pre-quantized [`QuantizedDataset`] and native `f64` targets.
    pub fn fit_quantized_f64(
        &self,
        dataset: &QuantizedDataset,
        mappers: &BinMappers,
        targets: &[f64],
    ) -> Result<GbdtModel> {
        self.fit_quantized_f64_with_options(dataset, mappers, targets, FitOptions::default())
    }

    /// Fits a [`GbdtModel`] on a pre-quantized [`QuantizedDataset`] and native `f64` targets with
    /// [`FitOptions`].
    pub fn fit_quantized_f64_with_options(
        &self,
        dataset: &QuantizedDataset,
        mappers: &BinMappers,
        targets: &[f64],
        options: FitOptions<'_>,
    ) -> Result<GbdtModel> {
        let pool = ThreadPool::from_config(&self.config.parallelism)?;
        self.fit_quantized_targets_with_pool(
            dataset,
            mappers,
            FloatSlice::F64(targets),
            options,
            &pool,
        )
    }

    /// Fits a [`GbdtModel`] on a pre-quantized [`QuantizedDataset`] and native `f64` targets
    /// reusing an existing [`ThreadPool`].
    pub fn fit_quantized_f64_with_pool(
        &self,
        dataset: &QuantizedDataset,
        mappers: &BinMappers,
        targets: &[f64],
        options: FitOptions<'_>,
        pool: &ThreadPool,
    ) -> Result<GbdtModel> {
        self.fit_quantized_targets_with_pool(
            dataset,
            mappers,
            FloatSlice::F64(targets),
            options,
            pool,
        )
    }

    /// Fits a [`GbdtModel`] on a pre-quantized [`QuantizedDataset`] and [`FloatSlice`] targets
    /// reusing an existing [`ThreadPool`] (ideal for phase-isolated benchmarking of quantization
    /// vs boosting).
    pub fn fit_quantized_targets_with_pool(
        &self,
        dataset: &QuantizedDataset,
        mappers: &BinMappers,
        targets: FloatSlice<'_>,
        options: FitOptions<'_>,
        pool: &ThreadPool,
    ) -> Result<GbdtModel> {
        validate_early_stopping_rtol(options.early_stopping_rtol)?;

        if self.config.early_stopping_rounds.is_some() && options.eval_set.is_none() {
            return Err(ArborError::InvalidConfig {
                field: "early_stopping_rounds",
                reason: "early_stopping_rounds requires FitOptions::eval_set to be provided"
                    .to_string(),
            });
        }

        if let Some(kinds) = options.feature_kinds {
            validate_feature_kinds(kinds, dataset.n_features())?;
            if kinds != dataset.feature_kinds() {
                return Err(ArborError::InvalidData {
                    context: "GbdtBooster::fit_quantized_with_pool",
                    reason:
                        "FitOptions::feature_kinds disagree with QuantizedDataset feature_kinds"
                            .to_string(),
                });
            }
        }
        validate_dataset_and_mappers(dataset, mappers)?;

        let n_train = match options.train_rows {
            Some(rows) => {
                let _ =
                    validate_row_subset("FitOptions::train_rows", rows, dataset.n_rows(), true)?;
                rows.len()
            }
            None => dataset.n_rows(),
        };

        let resolved = self.resolve_objective(options.custom_objective)?;
        let objective = resolved.as_dispatch();
        let num_outputs = objective.num_outputs();
        if num_outputs == 0 {
            return Err(ArborError::InvalidConfig {
                field: "objective",
                reason: "objective num_outputs must be >= 1, got 0".to_string(),
            });
        }
        let train_targets = TrainingTargets {
            targets,
            weights: options.sample_weight,
            groups: options.groups,
            row_indices: options.train_rows,
        };
        objective.validate_targets(&train_targets, n_train)?;
        validate_optional_init_score(options.init_score, n_train, num_outputs)?;

        let mut workspace = GbdtWorkspace::try_new_with_train_rows(
            &self.config,
            options.custom_objective,
            options.train_rows,
            dataset,
            mappers,
            pool,
        )?;
        let base_scores =
            workspace.init_scores_impl(objective, &train_targets, options.init_score, pool)?;

        let n_estimators = self.config.n_estimators as usize;
        let trees_per_iter = workspace.trees_per_iteration();
        let leaf_vector_dim = workspace.leaf_vector_dim();
        let is_oblivious = workspace.is_oblivious();
        let total_trees_cap =
            n_estimators
                .checked_mul(trees_per_iter)
                .ok_or_else(|| ArborError::InvalidData {
                    context: "GbdtBooster::fit_quantized_with_pool",
                    reason: "n_estimators * trees_per_iteration overflows usize".to_string(),
                })?;
        let mut ensemble = if is_oblivious {
            TreeEnsemble::try_empty_oblivious(
                dataset.n_features(),
                base_scores.clone(),
                objective.post_transform(),
                leaf_vector_dim as u32,
            )?
        } else if leaf_vector_dim >= 2 {
            TreeEnsemble::try_empty_with_leaf_dim(
                dataset.n_features(),
                base_scores.clone(),
                objective.post_transform(),
                leaf_vector_dim as u32,
            )?
        } else {
            TreeEnsemble::try_empty(
                dataset.n_features(),
                base_scores.clone(),
                objective.post_transform(),
            )?
        };
        ensemble.reserve_trees(total_trees_cap);

        let mut eval_state = match options.eval_set {
            Some(eval_set) => Some(self.prepare_eval_state(
                eval_set,
                dataset.n_features(),
                num_outputs,
                objective.target_cols(),
                options.custom_objective.is_some(),
                &base_scores,
                options.early_stopping_rtol,
                mappers,
                pool,
            )?),
            None => None,
        };

        let mut training_metrics = Vec::with_capacity(n_estimators);
        let mut eval_metrics = if eval_state.is_some() {
            Vec::with_capacity(n_estimators)
        } else {
            Vec::new()
        };
        let early_stopping = self.config.early_stopping_rounds.is_some();
        if early_stopping && let Some(es) = &mut eval_state {
            let baseline = es.metric.evaluate_with_eval_scratch(
                &es.scores,
                &es.targets,
                &mut es.eval_scratch,
                pool,
            )?;
            es.tracker.record(0, baseline)?;
        }

        self.run_boosting_rounds(
            0,
            n_estimators,
            &mut workspace,
            &mut ensemble,
            objective,
            dataset,
            mappers,
            &train_targets,
            &mut eval_state,
            &mut training_metrics,
            &mut eval_metrics,
            pool,
        )?;

        let (best_prefix, best_score) = match eval_state {
            Some(es) => (es.tracker.best_iteration(), es.tracker.best_score()),
            None => (None, None),
        };
        let best_iteration = best_prefix.and_then(|n| n.checked_sub(1));
        let (feature_importance_split, feature_importance_gain) = if early_stopping
            && let Some(n) = best_prefix
            && n * trees_per_iter < ensemble.num_trees()
        {
            // This includes budget exhaustion during the patience window.
            ensemble.truncate_trees(n * trees_per_iter)?;
            recompute_feature_importance(&ensemble)
        } else {
            (
                workspace.feature_importance_split().to_vec(),
                workspace.feature_importance_gain().to_vec(),
            )
        };

        if matches!(self.config.boosting, BoostingType::Rf) {
            let m_final = ensemble.num_trees() / trees_per_iter;
            if m_final >= 1 {
                ensemble.scale_all_trees(1.0 / (m_final as f64))?;
            }
        }

        Ok(GbdtModel {
            config: self.config.clone(),
            ensemble,
            mappers: mappers.clone(),
            feature_importance_split,
            feature_importance_gain,
            training_metrics,
            eval_metrics,
            best_iteration,
            best_score,
        })
    }

    /// Incrementally continues training an existing [`GbdtModel`] for `additional_rounds`
    /// (`>= 1`) on a pre-quantized [`QuantizedDataset`] and `f32` targets.
    ///
    /// Uses strictly round-indexed deterministic PRNG streams (`prev_iters .. prev_iters +
    /// additional_rounds`) and exact left-to-right quantized score reconstruction so continuing
    /// `50 + 50` rounds matches a single `100`-round fit bit-for-bit (`0` ULP) under
    /// `deterministic = true` across `LeafWise`, `DepthWise`, `Oblivious`, `VectorLeaf`,
    /// `SeparateTrees`, `GOSS`, row/column subsampling, and custom objectives.
    pub fn fit_continue(
        &self,
        prev_model: &GbdtModel,
        dataset: &QuantizedDataset,
        mappers: &BinMappers,
        targets: &[f32],
        additional_rounds: u32,
    ) -> Result<GbdtModel> {
        self.fit_continue_with_options(
            prev_model,
            dataset,
            mappers,
            targets,
            additional_rounds,
            FitOptions::default(),
        )
    }

    /// Incrementally continues training an existing [`GbdtModel`] for `additional_rounds`
    /// (`>= 1`) with [`FitOptions`] and `f32` targets.
    pub fn fit_continue_with_options(
        &self,
        prev_model: &GbdtModel,
        dataset: &QuantizedDataset,
        mappers: &BinMappers,
        targets: &[f32],
        additional_rounds: u32,
        options: FitOptions<'_>,
    ) -> Result<GbdtModel> {
        let pool = ThreadPool::from_config(&self.config.parallelism)?;
        self.fit_continue_targets_with_pool(
            prev_model,
            dataset,
            mappers,
            FloatSlice::F32(targets),
            additional_rounds,
            options,
            &pool,
        )
    }

    /// Incrementally continues training an existing [`GbdtModel`] for `additional_rounds`
    /// (`>= 1`) on a pre-quantized [`QuantizedDataset`] and native `f64` targets.
    pub fn fit_continue_f64(
        &self,
        prev_model: &GbdtModel,
        dataset: &QuantizedDataset,
        mappers: &BinMappers,
        targets: &[f64],
        additional_rounds: u32,
    ) -> Result<GbdtModel> {
        self.fit_continue_f64_with_options(
            prev_model,
            dataset,
            mappers,
            targets,
            additional_rounds,
            FitOptions::default(),
        )
    }

    /// Incrementally continues training an existing [`GbdtModel`] for `additional_rounds`
    /// (`>= 1`) with [`FitOptions`] and native `f64` targets.
    pub fn fit_continue_f64_with_options(
        &self,
        prev_model: &GbdtModel,
        dataset: &QuantizedDataset,
        mappers: &BinMappers,
        targets: &[f64],
        additional_rounds: u32,
        options: FitOptions<'_>,
    ) -> Result<GbdtModel> {
        let pool = ThreadPool::from_config(&self.config.parallelism)?;
        self.fit_continue_targets_with_pool(
            prev_model,
            dataset,
            mappers,
            FloatSlice::F64(targets),
            additional_rounds,
            options,
            &pool,
        )
    }

    /// Incrementally continues training an existing [`GbdtModel`] for `additional_rounds`
    /// (`>= 1`) using [`FloatSlice`] targets and a caller-provided [`ThreadPool`].
    ///
    /// Fails closed on `additional_rounds == 0`, unsupported boosting modes (`Rf`/`Dart`), or
    /// any model/config/schema mismatch (`n_features`, `mappers`, `num_outputs`,
    /// `post_transform`, `objective`, `leaf_vector_dim`, `multi_output_strategy`,
    /// `Oblivious` vs `FlatTree` storage).
    #[allow(clippy::too_many_arguments)]
    pub fn fit_continue_targets_with_pool(
        &self,
        prev_model: &GbdtModel,
        dataset: &QuantizedDataset,
        mappers: &BinMappers,
        targets: FloatSlice<'_>,
        additional_rounds: u32,
        options: FitOptions<'_>,
        pool: &ThreadPool,
    ) -> Result<GbdtModel> {
        const CTX: &str = "GbdtBooster::fit_continue";
        if additional_rounds == 0 {
            return Err(ArborError::InvalidConfig {
                field: "additional_rounds",
                reason: "must be >= 1, got 0".to_string(),
            });
        }
        validate_early_stopping_rtol(options.early_stopping_rtol)?;

        if self.config.early_stopping_rounds.is_some() && options.eval_set.is_none() {
            return Err(ArborError::InvalidConfig {
                field: "early_stopping_rounds",
                reason: "early_stopping_rounds requires FitOptions::eval_set to be provided"
                    .to_string(),
            });
        }

        match self.config.boosting {
            BoostingType::Gbdt => {}
            BoostingType::Rf => {
                return Err(ArborError::InvalidConfig {
                    field: "boosting",
                    reason: "fit_continue is not supported for BoostingType::Rf because fitted RF trees are already scaled by 1/M".to_string(),
                });
            }
            BoostingType::Dart(_) => {
                return Err(ArborError::InvalidConfig {
                    field: "boosting",
                    reason: "fit_continue is not supported for BoostingType::Dart because historical dropout weights and rescaled fit scores are not persisted in GbdtModel".to_string(),
                });
            }
        }
        if prev_model.config().boosting != self.config.boosting {
            return Err(ArborError::InvalidConfig {
                field: "boosting",
                reason: format!(
                    "booster boosting mode {:?} does not match prev_model boosting mode {:?}",
                    self.config.boosting,
                    prev_model.config().boosting
                ),
            });
        }

        if dataset.n_features() != prev_model.n_features() {
            return Err(ArborError::ShapeMismatch {
                context: CTX,
                expected: prev_model.n_features(),
                actual: dataset.n_features(),
            });
        }
        if let Some(kinds) = options.feature_kinds {
            validate_feature_kinds(kinds, dataset.n_features())?;
            if kinds != dataset.feature_kinds() {
                return Err(ArborError::InvalidData {
                    context: CTX,
                    reason:
                        "FitOptions::feature_kinds disagree with QuantizedDataset feature_kinds"
                            .to_string(),
                });
            }
        }
        validate_dataset_and_mappers(dataset, mappers)?;
        if mappers != prev_model.mappers() {
            return Err(ArborError::InvalidData {
                context: CTX,
                reason: "mappers do not match prev_model.mappers()".to_string(),
            });
        }

        let n_train = match options.train_rows {
            Some(rows) => {
                let _ =
                    validate_row_subset("FitOptions::train_rows", rows, dataset.n_rows(), true)?;
                rows.len()
            }
            None => dataset.n_rows(),
        };

        let resolved = self.resolve_objective(options.custom_objective)?;
        let objective = resolved.as_dispatch();
        let num_outputs = objective.num_outputs();
        if num_outputs == 0 {
            return Err(ArborError::InvalidConfig {
                field: "objective",
                reason: "objective num_outputs must be >= 1, got 0".to_string(),
            });
        }
        if prev_model.num_outputs() != num_outputs {
            return Err(ArborError::InvalidConfig {
                field: "objective",
                reason: format!(
                    "prev_model num_outputs ({}) does not match booster objective num_outputs ({num_outputs})",
                    prev_model.num_outputs()
                ),
            });
        }
        if prev_model.ensemble().post_transform() != objective.post_transform() {
            return Err(ArborError::InvalidConfig {
                field: "objective",
                reason: format!(
                    "prev_model post_transform ({:?}) does not match booster objective post_transform ({:?})",
                    prev_model.ensemble().post_transform(),
                    objective.post_transform()
                ),
            });
        }
        if options.custom_objective.is_none()
            && prev_model.config().objective != self.config.objective
        {
            return Err(ArborError::InvalidConfig {
                field: "objective",
                reason: format!(
                    "prev_model objective ({:?}) does not match booster objective ({:?})",
                    prev_model.config().objective,
                    self.config.objective
                ),
            });
        }

        let is_oblivious = matches!(
            self.config.growth.policy,
            TreeGrowthPolicy::Oblivious { .. }
        );
        if prev_model.ensemble().oblivious_trees().is_some() != is_oblivious {
            return Err(ArborError::InvalidConfig {
                field: "growth.policy",
                reason: "cannot continue an ObliviousTree model with a FlatTree growth policy or vice versa".to_string(),
            });
        }
        let expected_leaf_dim = if self.config.multi_output_strategy
            == MultiOutputStrategy::VectorLeaf
            && num_outputs >= 2
        {
            num_outputs
        } else {
            1
        };
        if prev_model.ensemble().leaf_vector_dim() as usize != expected_leaf_dim {
            return Err(ArborError::InvalidConfig {
                field: "multi_output_strategy",
                reason: format!(
                    "prev_model leaf_vector_dim ({}) does not match booster expected leaf_vector_dim ({expected_leaf_dim})",
                    prev_model.ensemble().leaf_vector_dim()
                ),
            });
        }
        if num_outputs >= 2
            && prev_model.config().multi_output_strategy != self.config.multi_output_strategy
        {
            return Err(ArborError::InvalidConfig {
                field: "multi_output_strategy",
                reason: format!(
                    "prev_model multi_output_strategy ({:?}) does not match booster ({:?})",
                    prev_model.config().multi_output_strategy,
                    self.config.multi_output_strategy
                ),
            });
        }

        let trees_per_iter = num_outputs / expected_leaf_dim;
        if !prev_model.num_trees().is_multiple_of(trees_per_iter) {
            return Err(ArborError::InvalidData {
                context: CTX,
                reason: format!(
                    "prev_model num_trees ({}) is not a multiple of trees_per_iteration ({trees_per_iter})",
                    prev_model.num_trees()
                ),
            });
        }
        let prev_iters = prev_model.num_trees() / trees_per_iter;
        let end_iter = prev_iters
            .checked_add(additional_rounds as usize)
            .ok_or_else(|| ArborError::InvalidConfig {
                field: "additional_rounds",
                reason: "prev_iterations + additional_rounds overflows usize".to_string(),
            })?;
        let end_iter_u32 = u32::try_from(end_iter).map_err(|_| ArborError::InvalidConfig {
            field: "additional_rounds",
            reason: format!("total iterations ({end_iter}) exceeds u32::MAX"),
        })?;

        if options.init_score.is_some()
            && prev_model
                .ensemble()
                .base_scores()
                .iter()
                .any(|&b| b != 0.0)
        {
            return Err(ArborError::InvalidConfig {
                field: "init_score",
                reason: "FitOptions::init_score cannot be supplied to fit_continue when prev_model has non-zero base_scores".to_string(),
            });
        }

        let train_targets = TrainingTargets {
            targets,
            weights: options.sample_weight,
            groups: options.groups,
            row_indices: options.train_rows,
        };
        objective.validate_targets(&train_targets, n_train)?;
        validate_optional_init_score(options.init_score, n_train, num_outputs)?;

        let mut effective_config = self.config.clone();
        effective_config.n_estimators = end_iter_u32;

        let mut workspace = GbdtWorkspace::try_new_with_train_rows(
            &effective_config,
            options.custom_objective,
            options.train_rows,
            dataset,
            mappers,
            pool,
        )?;
        workspace.init_continue_state_impl(
            objective,
            prev_model.ensemble(),
            prev_model.feature_importance_split(),
            prev_model.feature_importance_gain(),
            dataset,
            mappers,
            &train_targets,
            options.init_score,
            pool,
        )?;

        let mut ensemble = prev_model.ensemble().clone();
        let add_trees = (additional_rounds as usize)
            .checked_mul(trees_per_iter)
            .ok_or_else(|| ArborError::InvalidData {
                context: CTX,
                reason: "additional_rounds * trees_per_iteration overflows usize".to_string(),
            })?;
        ensemble.reserve_trees(add_trees);

        let mut eval_state = match options.eval_set {
            Some(eval_set) => {
                let mut es = self.prepare_eval_state(
                    eval_set,
                    dataset.n_features(),
                    num_outputs,
                    objective.target_cols(),
                    options.custom_objective.is_some(),
                    prev_model.ensemble().base_scores(),
                    options.early_stopping_rtol,
                    mappers,
                    pool,
                )?;
                match &es.features {
                    PreparedEvalFeatures::Quantized(qd) => {
                        eval_ensemble_into_quantized_scores(
                            prev_model.ensemble(),
                            mappers,
                            qd,
                            None,
                            &mut es.scores,
                            pool,
                        )?;
                    }
                    PreparedEvalFeatures::QuantizedSubset { dataset: qd, rows } => {
                        eval_ensemble_into_quantized_scores(
                            prev_model.ensemble(),
                            mappers,
                            qd,
                            Some(rows),
                            &mut es.scores,
                            pool,
                        )?;
                    }
                    PreparedEvalFeatures::BlockBins { bins, n_rows } => {
                        eval_ensemble_into_block_bins_scores(
                            prev_model.ensemble(),
                            mappers,
                            bins,
                            *n_rows,
                            &mut es.scores,
                            pool,
                        )?;
                    }
                }
                Some(es)
            }
            None => None,
        };

        let mut training_metrics = prev_model.training_metrics().to_vec();
        training_metrics.reserve(additional_rounds as usize);
        let mut eval_metrics = prev_model.eval_metrics().to_vec();
        if eval_state.is_some() {
            eval_metrics.reserve(additional_rounds as usize);
        }

        let early_stopping = effective_config.early_stopping_rounds.is_some();
        if let Some(es) = &mut eval_state {
            if early_stopping {
                let baseline = es.metric.evaluate_with_eval_scratch(
                    &es.scores,
                    &es.targets,
                    &mut es.eval_scratch,
                    pool,
                )?;
                es.tracker.record(prev_iters, baseline)?;
            } else if !prev_model.eval_metrics().is_empty()
                && prev_model
                    .eval_metrics()
                    .last()
                    .is_some_and(|m| m.metric_name == es.metric.name())
            {
                for m in prev_model.eval_metrics() {
                    let _ = es.tracker.record(m.iteration + 1, m.loss)?;
                }
            }
        }

        self.run_boosting_rounds(
            prev_iters,
            end_iter,
            &mut workspace,
            &mut ensemble,
            objective,
            dataset,
            mappers,
            &train_targets,
            &mut eval_state,
            &mut training_metrics,
            &mut eval_metrics,
            pool,
        )?;

        let (best_iteration, best_score, feature_importance_split, feature_importance_gain) =
            if let Some(es) = eval_state {
                let best_prefix = es.tracker.best_iteration();
                let best_score = es.tracker.best_score();
                let best_iter = best_prefix.and_then(|n| n.checked_sub(1));
                let (imp_split, imp_gain) = if early_stopping
                    && let Some(n) = best_prefix
                    && n * trees_per_iter < ensemble.num_trees()
                {
                    ensemble.truncate_trees(n * trees_per_iter)?;
                    recompute_feature_importance(&ensemble)
                } else {
                    (
                        workspace.feature_importance_split().to_vec(),
                        workspace.feature_importance_gain().to_vec(),
                    )
                };
                (best_iter, best_score, imp_split, imp_gain)
            } else {
                // No eval_set during continuation: preserve previous best_iteration/best_score
                // only when valid for the expanded non-empty ensemble.
                let (bi, bs) = match (prev_model.best_iteration(), prev_model.best_score()) {
                    (Some(i), Some(s)) => (Some(i), Some(s)),
                    _ => (None, None),
                };
                (
                    bi,
                    bs,
                    workspace.feature_importance_split().to_vec(),
                    workspace.feature_importance_gain().to_vec(),
                )
            };

        Ok(GbdtModel {
            config: effective_config,
            ensemble,
            mappers: mappers.clone(),
            feature_importance_split,
            feature_importance_gain,
            training_metrics,
            eval_metrics,
            best_iteration,
            best_score,
        })
    }

    #[allow(clippy::too_many_arguments)]
    fn run_boosting_rounds(
        &self,
        start_iter: usize,
        end_iter: usize,
        workspace: &mut GbdtWorkspace,
        ensemble: &mut TreeEnsemble,
        objective: ObjectiveDispatch<'_>,
        dataset: &QuantizedDataset,
        mappers: &BinMappers,
        train_targets: &TrainingTargets<'_>,
        eval_state: &mut Option<PreparedEvalState<'_>>,
        training_metrics: &mut Vec<TrainingMetric>,
        eval_metrics: &mut Vec<TrainingMetric>,
        pool: &ThreadPool,
    ) -> Result<()> {
        let n_features = dataset.n_features();
        let trees_per_iter = workspace.trees_per_iteration();
        let is_oblivious = workspace.is_oblivious();
        let is_rf = matches!(self.config.boosting, BoostingType::Rf);
        let is_dart = matches!(self.config.boosting, BoostingType::Dart(_));
        let early_stopping = self.config.early_stopping_rounds.is_some();
        let metric_name = objective.default_metric_name();

        let mut flat_buf = if is_oblivious {
            None
        } else {
            Some(workspace.allocate_tree_buffer())
        };
        let mut oblivious_buf = if is_oblivious {
            Some(workspace.allocate_oblivious_tree_buffer())
        } else {
            None
        };

        for iter_idx in start_iter..end_iter {
            workspace.prepare_iteration_gradients_impl(
                iter_idx,
                Some(dataset),
                objective,
                train_targets,
                pool,
            )?;

            // For DART rounds with active dropout, apply exact `v_new - v_old` leaf rescaling
            // deltas to validation scores BEFORE `workspace` rescales `dart_quant_nodes`, and
            // rescale the dropped `TreeEnsemble` trees by `alpha_drop`.
            if is_dart && workspace.dart_has_dropped() {
                let alpha_drop = workspace.dart_current_drop_scale();
                if let Some(es) = eval_state.as_mut() {
                    match &es.features {
                        PreparedEvalFeatures::Quantized(qd) => {
                            workspace.apply_dart_dropped_delta_to_quantized_eval(
                                qd,
                                &mut es.scores,
                                pool,
                            )?;
                        }
                        PreparedEvalFeatures::QuantizedSubset { dataset: qd, rows } => {
                            workspace.apply_dart_dropped_delta_to_quantized_subset_eval(
                                qd,
                                rows,
                                &mut es.scores,
                                pool,
                            )?;
                        }
                        PreparedEvalFeatures::BlockBins { bins, n_rows } => {
                            workspace.apply_dart_dropped_delta_to_block_eval(
                                bins,
                                *n_rows,
                                &mut es.scores,
                                pool,
                            )?;
                        }
                    }
                }
                for &s in workspace.dart_dropped_iters() {
                    for c in 0..trees_per_iter {
                        ensemble.scale_tree(s * trees_per_iter + c, alpha_drop)?;
                    }
                }
            }

            for output_idx in 0..trees_per_iter {
                if is_oblivious {
                    let ob_buf = oblivious_buf.as_mut().unwrap();
                    workspace.build_oblivious_tree_for_output_impl(
                        iter_idx,
                        output_idx,
                        objective,
                        dataset,
                        mappers,
                        train_targets,
                        pool,
                        ob_buf,
                    )?;
                    let tree = ob_buf.to_oblivious_tree(n_features)?;
                    ensemble.push_oblivious_tree(tree)?;
                } else {
                    let tree_buf = flat_buf.as_mut().unwrap();
                    workspace.build_tree_for_output_impl(
                        iter_idx,
                        output_idx,
                        objective,
                        dataset,
                        mappers,
                        train_targets,
                        pool,
                        tree_buf,
                    )?;
                    let tree = tree_buf.to_flat_tree(n_features)?;
                    ensemble.push_tree(tree)?;
                }

                if let Some(es) = eval_state.as_mut() {
                    let target_buf = if is_rf {
                        &mut es.rf_val_tree_sum
                    } else {
                        &mut es.scores
                    };
                    match &es.features {
                        PreparedEvalFeatures::Quantized(qd) => {
                            workspace.update_quantized_scores_for_last_tree(
                                qd, output_idx, target_buf, pool,
                            )?;
                        }
                        PreparedEvalFeatures::QuantizedSubset { dataset: qd, rows } => {
                            workspace.update_quantized_subset_scores_for_last_tree(
                                qd, rows, output_idx, target_buf, pool,
                            )?;
                        }
                        PreparedEvalFeatures::BlockBins { bins, n_rows } => {
                            workspace.update_eval_block_scores_for_last_tree(
                                bins, *n_rows, output_idx, target_buf, pool,
                            )?;
                        }
                    }
                }
            }

            if is_rf && let Some(es) = eval_state.as_mut() {
                let m = (iter_idx + 1) as f64;
                for ((dst, &init_s), &sum_s) in es
                    .scores
                    .iter_mut()
                    .zip(es.val_init_scores.iter())
                    .zip(es.rf_val_tree_sum.iter())
                {
                    *dst = init_s + sum_s / m;
                }
            }

            match workspace.eval_training_loss_impl(objective, train_targets, pool) {
                Ok(loss) => training_metrics.push(TrainingMetric {
                    iteration: iter_idx,
                    metric_name,
                    loss,
                }),
                Err(ArborError::InvalidConfig {
                    field: "objective", ..
                }) if matches!(objective, ObjectiveDispatch::Custom(_)) => {}
                Err(err) => return Err(err),
            }

            if let Some(es) = eval_state.as_mut() {
                let val_score = es.metric.evaluate_with_eval_scratch(
                    &es.scores,
                    &es.targets,
                    &mut es.eval_scratch,
                    pool,
                )?;
                eval_metrics.push(TrainingMetric {
                    iteration: iter_idx,
                    metric_name: es.metric.name(),
                    loss: val_score,
                });
                let action = es.tracker.record(iter_idx + 1, val_score)?;
                if early_stopping && matches!(action, EarlyStopAction::Stop { .. }) {
                    break;
                }
            }
        }
        Ok(())
    }

    fn resolve_objective<'a>(
        &self,
        custom_objective: Option<&'a dyn Objective>,
    ) -> Result<ResolvedObjective<'a>> {
        match custom_objective {
            Some(obj) => Ok(ResolvedObjective::Custom(obj)),
            None => Ok(ResolvedObjective::Builtin(BuiltinObjective::from_spec(
                self.config.objective.clone(),
            )?)),
        }
    }

    fn validate_eval_set_header<'a>(
        &self,
        eval_set: EvalSet<'a>,
        n_features: usize,
        num_outputs: usize,
        target_cols: usize,
        has_custom_objective: bool,
    ) -> Result<(MetricDispatch<'a>, EvalTargets<'a>, usize)> {
        let n_val_rows = eval_set.features.n_rows();
        let n_val_cols = eval_set.features.n_cols();
        if n_val_cols != n_features {
            return Err(ArborError::ShapeMismatch {
                context: "eval_set.features",
                expected: n_features,
                actual: n_val_cols,
            });
        }
        if n_val_rows == 0 {
            return Err(ArborError::InvalidData {
                context: "eval_set.features",
                reason: "validation set must contain at least 1 row".to_string(),
            });
        }
        let row_indices = match eval_set.features {
            EvalFeatures::QuantizedSubset { dataset, rows } => {
                let _ = validate_row_subset("eval_set.features", rows, dataset.n_rows(), false)?;
                Some(rows)
            }
            EvalFeatures::Block(_) | EvalFeatures::Quantized(_) => None,
        };
        let metric = match eval_set.metric {
            Some(m) => MetricDispatch::Custom(m),
            None if has_custom_objective => {
                return Err(ArborError::InvalidConfig {
                    field: "eval_set.metric",
                    reason: "FitOptions::custom_objective requires an explicit EvalSet::metric (cannot silently fall back to a default built-in validation metric)".to_string(),
                });
            }
            None => MetricDispatch::Builtin(BuiltinMetric::default_for_objective(
                &self.config.objective,
            )?),
        };
        if metric.num_outputs() != num_outputs {
            return Err(ArborError::InvalidConfig {
                field: "eval_set.metric",
                reason: format!(
                    "validation metric '{}' expects {} outputs, but objective produces {num_outputs}",
                    metric.name(),
                    metric.num_outputs()
                ),
            });
        }
        if metric.target_cols() != target_cols {
            return Err(ArborError::InvalidConfig {
                field: "eval_set.metric",
                reason: format!(
                    "validation metric '{}' expects {} target columns, but objective expects {target_cols}",
                    metric.name(),
                    metric.target_cols()
                ),
            });
        }
        let targets = EvalTargets {
            targets: eval_set.targets,
            weights: eval_set.sample_weight,
            groups: eval_set.groups,
            row_indices,
        };
        metric.validate_targets(&targets, n_val_rows)?;
        validate_optional_init_score(eval_set.init_score, n_val_rows, num_outputs)?;
        Ok((metric, targets, n_val_rows))
    }

    #[allow(clippy::too_many_arguments)]
    fn prepare_eval_state<'a>(
        &self,
        eval_set: EvalSet<'a>,
        n_features: usize,
        num_outputs: usize,
        target_cols: usize,
        has_custom_objective: bool,
        base_scores: &[f64],
        early_stopping_rtol: f64,
        mappers: &BinMappers,
        pool: &ThreadPool,
    ) -> Result<PreparedEvalState<'a>> {
        let (metric, targets, n_val_rows) = self.validate_eval_set_header(
            eval_set,
            n_features,
            num_outputs,
            target_cols,
            has_custom_objective,
        )?;

        let features = match eval_set.features {
            EvalFeatures::Quantized(qd) => {
                validate_dataset_and_mappers(qd, mappers)?;
                PreparedEvalFeatures::Quantized(qd)
            }
            EvalFeatures::QuantizedSubset { dataset: qd, rows } => {
                validate_dataset_and_mappers(qd, mappers)?;
                PreparedEvalFeatures::QuantizedSubset { dataset: qd, rows }
            }
            EvalFeatures::Block(block) => {
                let bins = quantize_eval_block(block, mappers, pool)?;
                PreparedEvalFeatures::BlockBins {
                    bins,
                    n_rows: n_val_rows,
                }
            }
        };

        let total_scores =
            n_val_rows
                .checked_mul(num_outputs)
                .ok_or_else(|| ArborError::InvalidData {
                    context: "eval_set.scores",
                    reason: "n_val_rows * num_outputs overflow".to_string(),
                })?;
        let mut scores = vec![0.0_f64; total_scores];
        if let Some(val_init) = eval_set.init_score {
            scores.copy_from_slice(val_init);
        } else if num_outputs == 1 {
            scores.fill(base_scores[0]);
        } else {
            for row_chunk in scores.chunks_exact_mut(num_outputs) {
                row_chunk.copy_from_slice(base_scores);
            }
        }
        let (val_init_scores, rf_val_tree_sum) = if matches!(self.config.boosting, BoostingType::Rf)
        {
            (scores.clone(), vec![0.0_f64; total_scores])
        } else {
            (Vec::new(), Vec::new())
        };

        let patience = self.config.early_stopping_rounds.unwrap_or(u32::MAX);
        let tracker = EarlyStoppingTracker::with_rtol(
            patience,
            metric.higher_is_better(),
            early_stopping_rtol,
        )?;

        let mut eval_scratch = EvalScratch::new();
        metric.prepare_eval_scratch(n_val_rows, &mut eval_scratch);

        Ok(PreparedEvalState {
            features,
            targets,
            metric,
            scores,
            val_init_scores,
            rf_val_tree_sum,
            eval_scratch,
            tracker,
        })
    }
}

/// Fitted GBDT model holding the validated [`TreeEnsemble`], training [`BinMappers`], feature
/// importance statistics, per-iteration training loss history, and optional validation history /
/// early-stopping metadata.
#[derive(Clone, Debug, PartialEq)]
pub struct GbdtModel {
    config: BoostingConfig,
    ensemble: TreeEnsemble,
    mappers: BinMappers,
    feature_importance_split: Vec<u64>,
    feature_importance_gain: Vec<f64>,
    training_metrics: Vec<TrainingMetric>,
    eval_metrics: Vec<TrainingMetric>,
    best_iteration: Option<usize>,
    best_score: Option<f64>,
}

impl GbdtModel {
    /// Constructs a validated [`GbdtModel`] from deserialized components, enforcing every
    /// configuration, feature-count, constraint, importance, and metric invariant.
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn from_validated_parts(
        config: BoostingConfig,
        ensemble: TreeEnsemble,
        mappers: BinMappers,
        feature_importance_split: Vec<u64>,
        feature_importance_gain: Vec<f64>,
        training_metrics: Vec<TrainingMetric>,
        eval_metrics: Vec<TrainingMetric>,
        best_iteration: Option<usize>,
        best_score: Option<f64>,
    ) -> Result<Self> {
        const CTX: &str = "GbdtModel::from_validated_parts";
        config.validate()?;

        let is_oblivious = matches!(config.growth.policy, TreeGrowthPolicy::Oblivious { .. });
        if ensemble.oblivious_trees().is_some() != is_oblivious {
            return Err(ArborError::InvalidData {
                context: CTX,
                reason:
                    "ensemble tree storage (Flat vs Oblivious) disagrees with config.growth.policy"
                        .to_string(),
            });
        }
        if ensemble.leaf_vector_dim() >= 2
            && config.multi_output_strategy != MultiOutputStrategy::VectorLeaf
        {
            return Err(ArborError::InvalidData {
                context: CTX,
                reason: "vector-leaf ensemble requires MultiOutputStrategy::VectorLeaf in config"
                    .to_string(),
            });
        }

        let n_features = ensemble.n_features();
        if mappers.len() != n_features {
            return Err(ArborError::ShapeMismatch {
                context: "GbdtModel::mappers",
                expected: n_features,
                actual: mappers.len(),
            });
        }
        if feature_importance_split.len() != n_features {
            return Err(ArborError::ShapeMismatch {
                context: "GbdtModel::feature_importance_split",
                expected: n_features,
                actual: feature_importance_split.len(),
            });
        }
        if feature_importance_gain.len() != n_features {
            return Err(ArborError::ShapeMismatch {
                context: "GbdtModel::feature_importance_gain",
                expected: n_features,
                actual: feature_importance_gain.len(),
            });
        }
        for (idx, &gain) in feature_importance_gain.iter().enumerate() {
            if !gain.is_finite() {
                return Err(ArborError::InvalidFloat {
                    context: "GbdtModel::feature_importance_gain",
                    index: idx,
                    value: gain,
                });
            }
            if gain < 0.0 {
                return Err(ArborError::InvalidData {
                    context: CTX,
                    reason: format!("feature_importance_gain[{idx}] must be >= 0.0, got {gain}"),
                });
            }
        }

        if let Some(mc) = &config.monotone_constraints {
            let kinds: Vec<FeatureKind> = mappers.iter().map(BinMapper::feature_kind).collect();
            validate_monotone_constraints(mc, &kinds)?;
        }
        if let Some(ic) = &config.interaction_constraints {
            let _ = InteractionTracker::try_new(n_features, 1, ic)?;
        }

        for (idx, m) in training_metrics.iter().enumerate() {
            if !m.loss.is_finite() {
                return Err(ArborError::InvalidFloat {
                    context: "GbdtModel::training_metrics",
                    index: idx,
                    value: m.loss,
                });
            }
        }
        for (idx, m) in eval_metrics.iter().enumerate() {
            if !m.loss.is_finite() {
                return Err(ArborError::InvalidFloat {
                    context: "GbdtModel::eval_metrics",
                    index: idx,
                    value: m.loss,
                });
            }
        }
        match (best_iteration, best_score) {
            (None, None) => {}
            (iteration, Some(score))
                if iteration.is_some()
                    || (config.early_stopping_rounds.is_some()
                        && ensemble.num_trees() == 0
                        && !eval_metrics.is_empty()) =>
            {
                if !score.is_finite() {
                    return Err(ArborError::InvalidFloat {
                        context: "GbdtModel::best_score",
                        index: 0,
                        value: score,
                    });
                }
            }
            _ => {
                return Err(ArborError::InvalidData {
                    context: CTX,
                    reason: "inconsistent validation score and iteration for the retained ensemble"
                        .to_string(),
                });
            }
        }

        Ok(Self {
            config,
            ensemble,
            mappers,
            feature_importance_split,
            feature_importance_gain,
            training_metrics,
            eval_metrics,
            best_iteration,
            best_score,
        })
    }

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

    /// Consumes this [`GbdtModel`] and returns ownership of its [`TreeEnsemble`] without cloning,
    /// allowing inference-only callers to discard training [`BinMappers`] and metric histories.
    #[inline]
    pub fn into_ensemble(self) -> TreeEnsemble {
        self.ensemble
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

    /// Number of raw/post-transformed outputs per sample (`1` for scalar tasks, `K >= 3` for multiclass).
    #[inline]
    pub fn num_outputs(&self) -> usize {
        self.ensemble.num_outputs()
    }

    /// Number of trees in the ensemble (equals `(best_iteration + 1) * trees_per_iteration()`
    /// when truncated by early stopping).
    #[inline]
    pub fn num_trees(&self) -> usize {
        self.ensemble.num_trees()
    }

    /// Number of outputs stored per leaf (`1` for scalar trees, `num_outputs` for vector-leaf).
    #[inline]
    pub fn leaf_vector_dim(&self) -> usize {
        self.ensemble.leaf_vector_dim() as usize
    }

    /// Number of trees emitted per boosting iteration (`num_outputs() / leaf_vector_dim()`).
    #[inline]
    pub fn trees_per_iteration(&self) -> usize {
        self.ensemble.trees_per_iteration()
    }

    /// Number of completed boosting iterations retained in the ensemble.
    #[inline]
    pub fn num_iterations(&self) -> usize {
        self.ensemble.num_trees() / self.ensemble.trees_per_iteration()
    }

    /// Total number of internal tree splits performed on each feature across the retained ensemble.
    #[inline]
    pub fn feature_importance_split(&self) -> &[u64] {
        &self.feature_importance_split
    }

    /// Cumulative split loss reduction (`-2 * delta_obj`) attributed to each feature across the
    /// retained ensemble.
    #[inline]
    pub fn feature_importance_gain(&self) -> &[f64] {
        &self.feature_importance_gain
    }

    /// Per-iteration training evaluation metrics collected during fitting.
    #[inline]
    pub fn training_metrics(&self) -> &[TrainingMetric] {
        &self.training_metrics
    }

    /// Per-iteration validation evaluation metrics across all executed iterations (empty when no
    /// [`EvalSet`] was supplied).
    #[inline]
    pub fn eval_metrics(&self) -> &[TrainingMetric] {
        &self.eval_metrics
    }

    /// Zero-based iteration index achieving the best validation score. Returns
    /// `None` without validation or when the initial zero-tree baseline wins.
    #[inline]
    pub fn best_iteration(&self) -> Option<usize> {
        self.best_iteration
    }

    /// Best validation score, including the initial scores when early stopping
    /// is enabled. Returns `None` without validation.
    #[inline]
    pub fn best_score(&self) -> Option<f64> {
        self.best_score
    }

    /// Predicts the raw additive margin for a single `f32` feature row (scalar single-output models).
    #[inline]
    pub fn predict_row_raw_f32(&self, row: &[f32]) -> Result<f64> {
        self.ensemble.predict_row_raw_f32(row)
    }

    /// Predicts the raw additive margin for a single `f64` feature row (scalar single-output models).
    #[inline]
    pub fn predict_row_raw_f64(&self, row: &[f64]) -> Result<f64> {
        self.ensemble.predict_row_raw_f64(row)
    }

    /// Predicts the post-transformed output (identity, sigmoid, exp) for a single `f32` feature row
    /// (scalar single-output models).
    #[inline]
    pub fn predict_row_f32(&self, row: &[f32]) -> Result<f64> {
        self.ensemble.predict_row_f32(row)
    }

    /// Predicts the post-transformed output for a single `f64` feature row (scalar single-output models).
    #[inline]
    pub fn predict_row_f64(&self, row: &[f64]) -> Result<f64> {
        self.ensemble.predict_row_f64(row)
    }

    /// Predicts raw additive margins into `out` (`len == self.num_outputs()`) for a single `f32`
    /// feature row (supports both scalar and multi-output models with zero allocations).
    #[inline]
    pub fn predict_row_raw_into_f32(&self, row: &[f32], out: &mut [f64]) -> Result<()> {
        self.ensemble.predict_row_raw_f32_into(row, out)
    }

    /// Predicts raw additive margins into `out` (`len == self.num_outputs()`) for a single `f64`
    /// feature row (supports both scalar and multi-output models with zero allocations).
    #[inline]
    pub fn predict_row_raw_into_f64(&self, row: &[f64], out: &mut [f64]) -> Result<()> {
        self.ensemble.predict_row_raw_f64_into(row, out)
    }

    /// Predicts post-transformed outputs (identity, sigmoid, exp, or softmax simplex) into `out`
    /// (`len == self.num_outputs()`) for a single `f32` feature row with zero allocations.
    #[inline]
    pub fn predict_row_into_f32(&self, row: &[f32], out: &mut [f64]) -> Result<()> {
        self.ensemble.predict_row_f32_into(row, out)
    }

    /// Predicts post-transformed outputs into `out` (`len == self.num_outputs()`) for a single
    /// `f64` feature row with zero allocations.
    #[inline]
    pub fn predict_row_into_f64(&self, row: &[f64], out: &mut [f64]) -> Result<()> {
        self.ensemble.predict_row_f64_into(row, out)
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

    /// Predicts a row-major `f32` batch on the calling thread without a pool
    /// or heap allocation. Set `raw_margin` to skip the output transform.
    #[inline]
    pub fn predict_row_major_f32_seq_into(
        &self,
        view: RowMajorView<'_, f32>,
        raw_margin: bool,
        out: &mut [f64],
    ) -> Result<()> {
        self.ensemble
            .predict_row_major_f32_seq_into(view, raw_margin, out)
    }

    /// Predicts a row-major `f64` batch on the calling thread without a pool
    /// or heap allocation. Set `raw_margin` to skip the output transform.
    #[inline]
    pub fn predict_row_major_f64_seq_into(
        &self,
        view: RowMajorView<'_, f64>,
        raw_margin: bool,
        out: &mut [f64],
    ) -> Result<()> {
        self.ensemble
            .predict_row_major_f64_seq_into(view, raw_margin, out)
    }

    /// Predicts a column-major `f32` batch on the calling thread without a pool
    /// or heap allocation. Set `raw_margin` to skip the output transform.
    #[inline]
    pub fn predict_col_major_f32_seq_into(
        &self,
        view: ColMajorView<'_, f32>,
        raw_margin: bool,
        out: &mut [f64],
    ) -> Result<()> {
        self.ensemble
            .predict_col_major_f32_seq_into(view, raw_margin, out)
    }

    /// Predicts a column-major `f64` batch on the calling thread without a pool
    /// or heap allocation. Set `raw_margin` to skip the output transform.
    #[inline]
    pub fn predict_col_major_f64_seq_into(
        &self,
        view: ColMajorView<'_, f64>,
        raw_margin: bool,
        out: &mut [f64],
    ) -> Result<()> {
        self.ensemble
            .predict_col_major_f64_seq_into(view, raw_margin, out)
    }

    /// Predicts a CSR `f32` batch on the calling thread without constructing a [`ThreadPool`].
    /// Set `raw_margin` to skip the output transform.
    #[inline]
    pub fn predict_csr_f32_seq_into(
        &self,
        view: CsrView<'_, f32>,
        raw_margin: bool,
        out: &mut [f64],
    ) -> Result<()> {
        self.ensemble
            .predict_csr_f32_seq_into(view, raw_margin, out)
    }

    /// Predicts a CSR `f64` batch on the calling thread without constructing a [`ThreadPool`].
    /// Set `raw_margin` to skip the output transform.
    #[inline]
    pub fn predict_csr_f64_seq_into(
        &self,
        view: CsrView<'_, f64>,
        raw_margin: bool,
        out: &mut [f64],
    ) -> Result<()> {
        self.ensemble
            .predict_csr_f64_seq_into(view, raw_margin, out)
    }

    /// Predicts any [`RowBlockView`] batch on the calling thread without constructing a
    /// [`ThreadPool`] (zero heap allocations on dense `RowMajor*` and `ColMajor*` views).
    /// Set `raw_margin` to skip the output transform.
    #[inline]
    pub fn predict_block_seq_into(
        &self,
        view: RowBlockView<'_>,
        raw_margin: bool,
        out: &mut [f64],
    ) -> Result<()> {
        self.ensemble.predict_block_seq_into(view, raw_margin, out)
    }

    /// Predicts raw additive margins for a row-major `f32` batch on the calling thread without a
    /// pool or heap allocation.
    #[inline]
    pub fn predict_raw_row_major_f32_seq_into(
        &self,
        view: RowMajorView<'_, f32>,
        out: &mut [f64],
    ) -> Result<()> {
        self.ensemble
            .predict_row_major_f32_seq_into(view, true, out)
    }

    /// Predicts raw additive margins for a row-major `f64` batch on the calling thread without a
    /// pool or heap allocation.
    #[inline]
    pub fn predict_raw_row_major_f64_seq_into(
        &self,
        view: RowMajorView<'_, f64>,
        out: &mut [f64],
    ) -> Result<()> {
        self.ensemble
            .predict_row_major_f64_seq_into(view, true, out)
    }

    /// Predicts raw additive margins for a column-major `f32` batch on the calling thread without
    /// a pool or heap allocation.
    #[inline]
    pub fn predict_raw_col_major_f32_seq_into(
        &self,
        view: ColMajorView<'_, f32>,
        out: &mut [f64],
    ) -> Result<()> {
        self.ensemble
            .predict_col_major_f32_seq_into(view, true, out)
    }

    /// Predicts raw additive margins for a column-major `f64` batch on the calling thread without
    /// a pool or heap allocation.
    #[inline]
    pub fn predict_raw_col_major_f64_seq_into(
        &self,
        view: ColMajorView<'_, f64>,
        out: &mut [f64],
    ) -> Result<()> {
        self.ensemble
            .predict_col_major_f64_seq_into(view, true, out)
    }

    /// Predicts raw additive margins for a CSR `f32` batch on the calling thread without a pool.
    #[inline]
    pub fn predict_raw_csr_f32_seq_into(
        &self,
        view: CsrView<'_, f32>,
        out: &mut [f64],
    ) -> Result<()> {
        self.ensemble.predict_csr_f32_seq_into(view, true, out)
    }

    /// Predicts raw additive margins for a CSR `f64` batch on the calling thread without a pool.
    #[inline]
    pub fn predict_raw_csr_f64_seq_into(
        &self,
        view: CsrView<'_, f64>,
        out: &mut [f64],
    ) -> Result<()> {
        self.ensemble.predict_csr_f64_seq_into(view, true, out)
    }

    /// Predicts raw additive margins for any [`RowBlockView`] batch on the calling thread without
    /// constructing a [`ThreadPool`].
    #[inline]
    pub fn predict_raw_block_seq_into(
        &self,
        view: RowBlockView<'_>,
        out: &mut [f64],
    ) -> Result<()> {
        self.ensemble.predict_block_seq_into(view, true, out)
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

    /// Non-mutating pool-free sequential batch inference evaluating only `tree_range` of trees
    /// (starting from `base_scores()` and applying `post_transform()` when `!raw_margin`).
    ///
    /// Validates `tree_range.start <= tree_range.end <= self.num_trees()` and alignment with
    /// `self.trees_per_iteration()`, matching `truncate_trees(k)` + `predict_block_seq_into` to
    /// `0` ULP for `0..k` with zero heap allocations.
    #[inline]
    pub fn predict_block_with_range_seq_into(
        &self,
        view: RowBlockView<'_>,
        tree_range: Range<usize>,
        raw_margin: bool,
        out: &mut [f64],
    ) -> Result<()> {
        self.ensemble
            .predict_block_with_range_seq_into(view, tree_range, raw_margin, out)
    }

    /// Non-mutating zero-allocation parallel batch inference evaluating only `tree_range` of
    /// trees, bit-for-bit (`0` ULP) identical to [`Self::predict_block_with_range_seq_into`].
    #[inline]
    pub fn predict_block_with_range_into(
        &self,
        view: RowBlockView<'_>,
        tree_range: Range<usize>,
        raw_margin: bool,
        out: &mut [f64],
        pool: &ThreadPool,
    ) -> Result<()> {
        self.ensemble
            .predict_block_with_range_into(view, tree_range, raw_margin, out, pool)
    }

    /// Pool-free sequential batch leaf-index routing over any [`RowBlockView`], writing a
    /// row-major `view.n_rows() * self.num_trees()` matrix of `u32` leaf IDs into `out_leaves`
    /// with zero heap allocations.
    #[inline]
    pub fn predict_leaf_matrix_seq_into(
        &self,
        view: RowBlockView<'_>,
        out_leaves: &mut [u32],
    ) -> Result<()> {
        self.ensemble.predict_leaf_matrix_seq_into(view, out_leaves)
    }

    /// Zero-allocation parallel batch leaf-index routing over any [`RowBlockView`], writing a
    /// row-major `view.n_rows() * self.num_trees()` matrix of `u32` leaf IDs into `out_leaves`,
    /// bit-for-bit identical to [`Self::predict_leaf_matrix_seq_into`].
    #[inline]
    pub fn predict_leaf_matrix_into(
        &self,
        view: RowBlockView<'_>,
        out_leaves: &mut [u32],
        pool: &ThreadPool,
    ) -> Result<()> {
        self.ensemble
            .predict_leaf_matrix_into(view, out_leaves, pool)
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
        if work < CONVENIENCE_PARALLEL_PREDICT_WORK {
            let len = view
                .n_rows()
                .checked_mul(self.num_outputs())
                .ok_or_else(|| ArborError::InvalidData {
                    context: "GbdtModel::predict_block",
                    reason: "n_rows * num_outputs overflow".to_string(),
                })?;
            let mut out = vec![0.0_f64; len];
            self.ensemble
                .predict_block_seq_into(view, raw_margin, &mut out)?;
            return Ok(out);
        }
        let pool = ThreadPool::from_config(&self.config.parallelism)?;
        self.ensemble.predict_block(view, raw_margin, &pool)
    }
}

#[derive(Clone, Debug)]
enum ResolvedObjective<'a> {
    Builtin(BuiltinObjective),
    Custom(&'a dyn Objective),
}

impl<'a> ResolvedObjective<'a> {
    #[inline]
    fn as_dispatch(&self) -> ObjectiveDispatch<'_> {
        match self {
            Self::Builtin(o) => ObjectiveDispatch::Builtin(o),
            Self::Custom(o) => ObjectiveDispatch::Custom(*o),
        }
    }
}

#[derive(Clone, Debug)]
enum MetricDispatch<'a> {
    Builtin(BuiltinMetric),
    Custom(&'a dyn Metric),
}

impl MetricDispatch<'_> {
    #[inline]
    fn name(&self) -> &'static str {
        match self {
            Self::Builtin(m) => m.name(),
            Self::Custom(m) => m.name(),
        }
    }

    #[inline]
    fn higher_is_better(&self) -> bool {
        match self {
            Self::Builtin(m) => m.higher_is_better(),
            Self::Custom(m) => m.higher_is_better(),
        }
    }

    #[inline]
    fn num_outputs(&self) -> usize {
        match self {
            Self::Builtin(m) => m.num_outputs(),
            Self::Custom(m) => m.num_outputs(),
        }
    }

    #[inline]
    fn target_cols(&self) -> usize {
        match self {
            Self::Builtin(m) => m.target_cols(),
            Self::Custom(m) => m.target_cols(),
        }
    }

    #[inline]
    fn prepare_eval_scratch(&self, n_rows: usize, scratch: &mut EvalScratch) {
        match self {
            Self::Builtin(m) => m.prepare_eval_scratch(n_rows, scratch),
            Self::Custom(m) => m.prepare_eval_scratch(n_rows, scratch),
        }
    }

    #[inline]
    fn validate_targets(&self, eval: &EvalTargets<'_>, n_rows: usize) -> Result<()> {
        match self {
            Self::Builtin(m) => m.validate_targets(eval, n_rows),
            Self::Custom(m) => m.validate_targets(eval, n_rows),
        }
    }

    #[inline]
    fn evaluate_with_eval_scratch(
        &self,
        raw_scores: &[f64],
        eval: &EvalTargets<'_>,
        scratch: &mut EvalScratch,
        pool: &ThreadPool,
    ) -> Result<f64> {
        match self {
            Self::Builtin(m) => m.evaluate_with_eval_scratch(raw_scores, eval, scratch, pool),
            Self::Custom(m) => m.evaluate_with_eval_scratch(raw_scores, eval, scratch, pool),
        }
    }
}

enum PreparedEvalFeatures<'a> {
    Quantized(&'a QuantizedDataset),
    QuantizedSubset {
        dataset: &'a QuantizedDataset,
        rows: &'a [u32],
    },
    BlockBins {
        bins: Vec<u16>,
        n_rows: usize,
    },
}

struct PreparedEvalState<'a> {
    features: PreparedEvalFeatures<'a>,
    targets: EvalTargets<'a>,
    metric: MetricDispatch<'a>,
    scores: Vec<f64>,
    val_init_scores: Vec<f64>,
    rf_val_tree_sum: Vec<f64>,
    eval_scratch: EvalScratch,
    tracker: EarlyStoppingTracker,
}

fn recompute_feature_importance(ensemble: &TreeEnsemble) -> (Vec<u64>, Vec<f64>) {
    let n_features = ensemble.n_features();
    let mut split_counts = vec![0_u64; n_features];
    let mut gain_sums = vec![0.0_f64; n_features];
    match ensemble.tree_storage() {
        arborsum_core::EnsembleTrees::Flat(trees) => {
            for tree in trees {
                let nodes = tree.nodes();
                let stats = tree.stats();
                for (idx, node) in nodes.iter().enumerate() {
                    if !node.is_leaf() {
                        let feat = node.feature as usize;
                        split_counts[feat] += 1;
                        if let Some(st) = stats {
                            gain_sums[feat] += st[idx].split_gain;
                        }
                    }
                }
            }
        }
        arborsum_core::EnsembleTrees::Oblivious(trees) => {
            for tree in trees {
                let gains = tree.level_split_gains();
                for (lvl, split) in tree.splits().iter().enumerate() {
                    let feat = split.feature as usize;
                    split_counts[feat] += 1;
                    if let Some(gs) = gains {
                        gain_sums[feat] += gs[lvl];
                    }
                }
            }
        }
    }
    (split_counts, gain_sums)
}

#[inline]
fn lookup_to_eval_bin(mapper: &BinMapper, val: f64) -> Result<u16> {
    match mapper.lookup(val)? {
        BinLookup::Bin(b) => Ok(b),
        BinLookup::UnseenMissing => Ok(EVAL_UNSEEN_MISSING_BIN),
    }
}

type EvalQuantChunkSlot<'a> = CacheLineAligned<Mutex<Option<(Range<usize>, &'a mut [u16])>>>;

/// Quantizes a raw validation [`RowBlockView`] once upfront into a row-major `Vec<u16>` bin matrix
/// using the fitted training [`BinMappers`], preserving bit-exact `FlatTree` routing for unseen
/// `NaN`s, rare-folded categories, and out-of-range categories via [`EVAL_UNSEEN_MISSING_BIN`].
fn quantize_eval_block(
    block: RowBlockView<'_>,
    mappers: &BinMappers,
    pool: &ThreadPool,
) -> Result<Vec<u16>> {
    const CTX: &str = "GbdtBooster::quantize_eval_block";
    let n_rows = block.n_rows();
    let n_cols = block.n_cols();
    if n_cols != mappers.len() {
        return Err(ArborError::ShapeMismatch {
            context: CTX,
            expected: mappers.len(),
            actual: n_cols,
        });
    }
    let total_cells = n_rows
        .checked_mul(n_cols)
        .ok_or_else(|| ArborError::InvalidData {
            context: CTX,
            reason: "n_val_rows * n_features overflow".to_string(),
        })?;
    let mut out = vec![0_u16; total_cells];
    let mapper_slice = mappers.as_slice();

    let zero_bins: Vec<u16> = match block {
        RowBlockView::CsrF32(_) | RowBlockView::CsrF64(_) => {
            let mut zb = Vec::with_capacity(n_cols);
            for m in mapper_slice {
                zb.push(lookup_to_eval_bin(m, 0.0)?);
            }
            zb
        }
        _ => Vec::new(),
    };

    let quantize_chunk = |row_range: Range<usize>, dst: &mut [u16]| -> Result<()> {
        let base_row = row_range.start;
        match block {
            RowBlockView::RowMajorF32(v) => {
                for r in row_range {
                    let src = v.row(r)?;
                    let row_dst = &mut dst[(r - base_row) * n_cols..(r - base_row + 1) * n_cols];
                    for (c, (&val, slot)) in src.iter().zip(row_dst.iter_mut()).enumerate() {
                        *slot = lookup_to_eval_bin(&mapper_slice[c], f64::from(val))?;
                    }
                }
            }
            RowBlockView::RowMajorF64(v) => {
                for r in row_range {
                    let src = v.row(r)?;
                    let row_dst = &mut dst[(r - base_row) * n_cols..(r - base_row + 1) * n_cols];
                    for (c, (&val, slot)) in src.iter().zip(row_dst.iter_mut()).enumerate() {
                        *slot = lookup_to_eval_bin(&mapper_slice[c], val)?;
                    }
                }
            }
            RowBlockView::ColMajorF32(v) => {
                for c in 0..n_cols {
                    let col = v.col(c)?;
                    let mapper = &mapper_slice[c];
                    for r in row_range.clone() {
                        dst[(r - base_row) * n_cols + c] =
                            lookup_to_eval_bin(mapper, f64::from(col[r]))?;
                    }
                }
            }
            RowBlockView::ColMajorF64(v) => {
                for c in 0..n_cols {
                    let col = v.col(c)?;
                    let mapper = &mapper_slice[c];
                    for r in row_range.clone() {
                        dst[(r - base_row) * n_cols + c] = lookup_to_eval_bin(mapper, col[r])?;
                    }
                }
            }
            RowBlockView::CsrF32(v) => {
                for r in row_range {
                    let row_dst = &mut dst[(r - base_row) * n_cols..(r - base_row + 1) * n_cols];
                    row_dst.copy_from_slice(&zero_bins);
                    let (cols, vals) = v.row(r)?;
                    for (&c_u32, &val) in cols.iter().zip(vals.iter()) {
                        let c = c_u32 as usize;
                        row_dst[c] = lookup_to_eval_bin(&mapper_slice[c], f64::from(val))?;
                    }
                }
            }
            RowBlockView::CsrF64(v) => {
                for r in row_range {
                    let row_dst = &mut dst[(r - base_row) * n_cols..(r - base_row + 1) * n_cols];
                    row_dst.copy_from_slice(&zero_bins);
                    let (cols, vals) = v.row(r)?;
                    for (&c_u32, &val) in cols.iter().zip(vals.iter()) {
                        let c = c_u32 as usize;
                        row_dst[c] = lookup_to_eval_bin(&mapper_slice[c], val)?;
                    }
                }
            }
        }
        Ok(())
    };

    if total_cells < PARALLEL_EVAL_QUANT_CELLS || pool.num_threads() <= 1 || n_rows <= 1 {
        quantize_chunk(0..n_rows, &mut out)?;
        return Ok(out);
    }

    let parts = pool
        .num_threads()
        .min(n_rows)
        .clamp(1, MAX_EVAL_QUANT_SLOTS);
    let slots: [EvalQuantChunkSlot<'_>; MAX_EVAL_QUANT_SLOTS] =
        [const { CacheLineAligned::new(Mutex::new(None)) }; MAX_EVAL_QUANT_SLOTS];
    let base = n_rows / parts;
    let rem = n_rows % parts;
    let mut rest: &mut [u16] = &mut out;
    let mut row_off = 0usize;

    for (tid, slot) in slots.iter().take(parts).enumerate() {
        let len = base + usize::from(tid < rem);
        let (head, tail) = rest.split_at_mut(len * n_cols);
        *slot.lock().unwrap_or_else(|e| e.into_inner()) = Some((row_off..row_off + len, head));
        row_off += len;
        rest = tail;
    }

    let first_err_tid = AtomicUsize::new(usize::MAX);
    let first_err: Mutex<Option<ArborError>> = Mutex::new(None);

    pool.broadcast(|tid, _| {
        if tid >= parts {
            return;
        }
        let Some((row_range, dst)) = slots[tid].lock().unwrap_or_else(|e| e.into_inner()).take()
        else {
            return;
        };
        if let Err(err) = quantize_chunk(row_range, dst)
            && tid < first_err_tid.fetch_min(tid, Ordering::Relaxed)
        {
            *first_err.lock().unwrap_or_else(|e| e.into_inner()) = Some(err);
        }
    });

    if first_err_tid.load(Ordering::Relaxed) != usize::MAX {
        return Err(first_err
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .take()
            .unwrap_or_else(|| ArborError::InvalidData {
                context: CTX,
                reason: "parallel validation quantization failed".to_string(),
            }));
    }
    Ok(out)
}

fn validate_optional_init_score(
    init_score: Option<&[f64]>,
    expected_rows: usize,
    num_outputs: usize,
) -> Result<()> {
    let Some(scores) = init_score else {
        return Ok(());
    };
    check_slice_shape("init_score", scores.len(), expected_rows, num_outputs)?;
    validate_finite_slice_f64("init_score", scores)?;
    Ok(())
}

fn validate_early_stopping_rtol(rtol: f64) -> Result<()> {
    if !rtol.is_finite() || rtol < 0.0 {
        return Err(ArborError::InvalidConfig {
            field: "early_stopping_rtol",
            reason: format!("must be finite and >= 0.0, got {rtol}"),
        });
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

        let targets_f64: Vec<f64> = targets.iter().map(|&y| f64::from(y)).collect();
        let m_rm32 = booster.fit_row_major_f32(v_rm32, &targets).unwrap();
        let m_rm64 = booster.fit_row_major_f64(v_rm64, &targets_f64).unwrap();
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

    // M3-T29 (updated for M5 & Wave 2): All 12 built-in objectives & Categorical features are live,
    // while invalid hyperparameters, mismatched groups/constraints/early-stopping, and out-of-range
    // categorical cardinalities fail explicitly with structured errors (zero silent clamping).
    #[test]
    fn m3_t29_explicit_invalid_config_and_domain_rejection() {
        // 1. All 12 valid built-in objectives instantiate cleanly.
        let valid_objectives = [
            ObjectiveSpec::L2,
            ObjectiveSpec::L1,
            ObjectiveSpec::Mape,
            ObjectiveSpec::Huber { delta: 1.5 },
            ObjectiveSpec::Quantile { alpha: 0.5 },
            ObjectiveSpec::Poisson {
                max_delta_step: 0.7,
            },
            ObjectiveSpec::Tweedie {
                variance_power: 1.5,
            },
            ObjectiveSpec::BinaryLogLoss,
            ObjectiveSpec::MulticlassSoftmax { num_classes: 4 },
            ObjectiveSpec::MulticlassOva { num_classes: 4 },
            ObjectiveSpec::LambdaRank {
                ndcg_truncation: 10,
            },
            ObjectiveSpec::XeNdcg {
                ndcg_truncation: None,
            },
        ];
        for obj in valid_objectives {
            let cfg = BoostingConfig {
                objective: obj.clone(),
                ..BoostingConfig::default()
            };
            assert!(
                GbdtBooster::new(cfg).is_ok(),
                "expected valid objective {obj:?} to succeed"
            );
        }

        // 2. Invalid objective parameters fail explicitly.
        for bad_obj in [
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
            let cfg = BoostingConfig {
                objective: bad_obj.clone(),
                ..BoostingConfig::default()
            };
            assert!(
                matches!(GbdtBooster::new(cfg), Err(ArborError::InvalidConfig { .. })),
                "expected InvalidConfig for invalid objective {bad_obj:?}"
            );
        }

        let feats = [0.0_f32, 1.0, 2.0, 3.0, 1.0, 0.0, 2.0, 1.0];
        let targets = [1.0_f32, 2.0, 3.0, 4.0];
        let view = RowMajorView::try_new(&feats, 4, 2).unwrap();

        // 3. Non-ranking objective rejects `groups: Some(..)`; LambdaRank rejects `groups: None`.
        let booster = GbdtBooster::new(BoostingConfig::default()).unwrap();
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
        let rank_booster = GbdtBooster::new(BoostingConfig {
            objective: ObjectiveSpec::LambdaRank { ndcg_truncation: 5 },
            ..BoostingConfig::default()
        })
        .unwrap();
        assert!(matches!(
            rank_booster.fit_row_major_f32(view, &[0.0, 1.0, 2.0, 0.0]),
            Err(ArborError::InvalidConfig {
                field: "groups",
                ..
            })
        ));

        // 4. `early_stopping_rounds: Some(..)` without `eval_set` fails explicitly.
        let es_booster = GbdtBooster::new(BoostingConfig {
            early_stopping_rounds: Some(5),
            ..BoostingConfig::default()
        })
        .unwrap();
        assert!(matches!(
            es_booster.fit_row_major_f32(view, &targets),
            Err(ArborError::InvalidConfig {
                field: "early_stopping_rounds",
                ..
            })
        ));

        // 5. Out-of-range categorical cardinality (> MAX_RAW_CAT_BITSET_ID + 1) fails explicitly.
        let bad_cat_kinds = [
            FeatureKind::Numerical,
            FeatureKind::Categorical {
                cardinality: crate::split::MAX_RAW_CAT_BITSET_ID + 2,
            },
        ];
        assert!(matches!(
            booster.fit_row_major_f32_with_options(
                view,
                &targets,
                FitOptions::new().with_feature_kinds(&bad_cat_kinds),
            ),
            Err(ArborError::InvalidConfig {
                field: "feature_kinds",
                ..
            })
        ));

        // 6. Non-zero monotone constraint on categorical column fails explicitly.
        let cat_kinds = [
            FeatureKind::Numerical,
            FeatureKind::Categorical { cardinality: 4 },
        ];
        let mono_cat_booster = GbdtBooster::new(BoostingConfig {
            monotone_constraints: Some(vec![0, 1]),
            ..BoostingConfig::default()
        })
        .unwrap();
        assert!(matches!(
            mono_cat_booster.fit_row_major_f32_with_options(
                view,
                &targets,
                FitOptions::new().with_feature_kinds(&cat_kinds),
            ),
            Err(ArborError::InvalidConfig {
                field: "monotone_constraints",
                ..
            })
        ));

        // 7. Out-of-bounds feature index in interaction_constraints fails explicitly.
        let ic_oob_booster = GbdtBooster::new(BoostingConfig {
            interaction_constraints: Some(vec![vec![0, 9]]),
            ..BoostingConfig::default()
        })
        .unwrap();
        assert!(matches!(
            ic_oob_booster.fit_row_major_f32(view, &targets),
            Err(ArborError::InvalidConfig {
                field: "interaction_constraints",
                ..
            })
        ));

        // 8. Wrong init_score length for MulticlassSoftmax fails with ShapeMismatch.
        let mc_booster = GbdtBooster::new(BoostingConfig {
            objective: ObjectiveSpec::MulticlassSoftmax { num_classes: 3 },
            ..BoostingConfig::default()
        })
        .unwrap();
        assert!(matches!(
            mc_booster.fit_row_major_f32_with_options(
                view,
                &[0.0, 1.0, 2.0, 0.0],
                FitOptions::new().with_init_score(&[0.0; 4]),
            ),
            Err(ArborError::ShapeMismatch {
                context: "init_score",
                expected: 12,
                actual: 4,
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
            .flat_trees()
            .unwrap()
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

        // 0-ULP RowMajor == Csr invariance under BOTH ParallelMode::Auto and ParallelMode::ForceRowWise.
        let m_rm_auto = GbdtBooster::new(cfg_auto.clone())
            .unwrap()
            .fit_row_major_f32(rm_view, &synth.targets)
            .unwrap();
        let m_csr_auto = GbdtBooster::new(cfg_auto)
            .unwrap()
            .fit_block(RowBlockView::from(csr_view), &synth.targets)
            .unwrap();
        let m_rm_row = GbdtBooster::new(cfg_row.clone())
            .unwrap()
            .fit_row_major_f32(rm_view, &synth.targets)
            .unwrap();
        let m_csr_row = GbdtBooster::new(cfg_row)
            .unwrap()
            .fit_block(RowBlockView::from(csr_view), &synth.targets)
            .unwrap();

        for (label, m_rm, m_csr) in [
            ("Auto", &m_rm_auto, &m_csr_auto),
            ("ForceRowWise", &m_rm_row, &m_csr_row),
        ] {
            assert_eq!(m_rm.ensemble(), m_csr.ensemble(), "{label}: ensemble");
            assert_eq!(m_rm.mappers(), m_csr.mappers(), "{label}: mappers");
            assert_eq!(
                m_rm.feature_importance_split(),
                m_csr.feature_importance_split(),
                "{label}: split importance"
            );
            for (f, (&ga, &gb)) in m_rm
                .feature_importance_gain()
                .iter()
                .zip(m_csr.feature_importance_gain())
                .enumerate()
            {
                assert_eq!(
                    ga.to_bits(),
                    gb.to_bits(),
                    "{label}: gain importance bit mismatch at feature {f}"
                );
            }
            assert_eq!(
                m_rm.training_metrics().len(),
                m_csr.training_metrics().len()
            );
            for (i, (ma, mb)) in m_rm
                .training_metrics()
                .iter()
                .zip(m_csr.training_metrics())
                .enumerate()
            {
                assert_eq!(ma.iteration, mb.iteration);
                assert_eq!(ma.metric_name, mb.metric_name);
                assert_eq!(
                    ma.loss.to_bits(),
                    mb.loss.to_bits(),
                    "{label}: training metric bit mismatch at iter {i}"
                );
            }
            let p_rm = m_rm.predict_row_major_f32(rm_view).unwrap();
            let p_csr = m_csr.predict_block(RowBlockView::from(csr_view)).unwrap();
            for (r, (&a, &b)) in p_rm.iter().zip(&p_csr).enumerate() {
                assert_eq!(a.to_bits(), b.to_bits(), "{label}: bit mismatch at row {r}");
            }
        }

        // Cross-mode Auto vs ForceRowWise numerical parity.
        let p_auto = m_rm_auto.predict_row_major_f32(rm_view).unwrap();
        let p_row = m_rm_row.predict_row_major_f32(rm_view).unwrap();
        let max_cross_diff = p_auto
            .iter()
            .zip(&p_row)
            .map(|(&a, &b)| (a - b).abs())
            .fold(0.0_f64, f64::max);
        assert!(
            max_cross_diff <= 1e-12,
            "Auto vs ForceRowWise max_abs_diff={max_cross_diff:.3e}"
        );
    }

    // ========================================================================
    // Milestone M5 End-to-End Integration Tests (M5-T14 .. M5-T22, M5-T25)
    // ========================================================================

    fn assert_models_bit_exact(a: &GbdtModel, b: &GbdtModel, label: &str) {
        assert_eq!(a.ensemble(), b.ensemble(), "{label}: TreeEnsemble mismatch");
        assert_eq!(a.mappers(), b.mappers(), "{label}: BinMappers mismatch");
        assert_eq!(
            a.feature_importance_split(),
            b.feature_importance_split(),
            "{label}: split importance mismatch"
        );
        for (f, (&ga, &gb)) in a
            .feature_importance_gain()
            .iter()
            .zip(b.feature_importance_gain())
            .enumerate()
        {
            assert_eq!(
                ga.to_bits(),
                gb.to_bits(),
                "{label}: gain importance bit mismatch at feature {f}"
            );
        }
        assert_eq!(
            a.training_metrics().len(),
            b.training_metrics().len(),
            "{label}: training_metrics len mismatch"
        );
        for (i, (ma, mb)) in a
            .training_metrics()
            .iter()
            .zip(b.training_metrics())
            .enumerate()
        {
            assert_eq!(ma.iteration, mb.iteration);
            assert_eq!(ma.metric_name, mb.metric_name);
            assert_eq!(
                ma.loss.to_bits(),
                mb.loss.to_bits(),
                "{label}: training metric bit mismatch at iter {i}"
            );
        }
        assert_eq!(
            a.eval_metrics().len(),
            b.eval_metrics().len(),
            "{label}: eval_metrics len mismatch"
        );
        for (i, (ma, mb)) in a.eval_metrics().iter().zip(b.eval_metrics()).enumerate() {
            assert_eq!(ma.iteration, mb.iteration);
            assert_eq!(ma.metric_name, mb.metric_name);
            assert_eq!(
                ma.loss.to_bits(),
                mb.loss.to_bits(),
                "{label}: eval metric bit mismatch at iter {i}"
            );
        }
        assert_eq!(
            a.best_iteration(),
            b.best_iteration(),
            "{label}: best_iteration mismatch"
        );
        match (a.best_score(), b.best_score()) {
            (Some(sa), Some(sb)) => assert_eq!(
                sa.to_bits(),
                sb.to_bits(),
                "{label}: best_score bit mismatch"
            ),
            (None, None) => {}
            _ => panic!("{label}: best_score presence mismatch"),
        }
    }

    // M5-T14: End-to-end 1-tree exact leaf median / quantile recovery under 1e6 outlier
    // + multi-tree Quantile(0.1) < Quantile(0.5) < Quantile(0.9) ordering.
    #[test]
    fn m5_t14_l1_and_quantile_exact_leaf_renewal_and_ordering() {
        // Part A: 1-tree exact recovery with learning_rate=1.0, reg_lambda=0.0, reg_alpha=0.0
        // on 2 crisp step leaves where leaf 0 has a massive 1e6 outlier.
        // Leaf 0 (x <= 0.0): 11 samples sorted: [-10, -8, -6, -5, -4, -3, -2, -1, 0, 1, 1e6]
        //   -> median = -3.0, 0.25-quantile = -6.0 (rank 0.25*11 = 2.75 -> idx 2 = -6.0),
        //      0.75-quantile = 0.0 (rank 0.75*11 = 8.25 -> idx 8 = 0.0)
        // Leaf 1 (x > 0.0):  11 samples sorted: [10, 11, 12, 13, 14, 15, 16, 17, 18, 19, 20]
        //   -> median = 15.0, 0.25-quantile = 12.0, 0.75-quantile = 18.0
        let leaf0_y = [
            -10.0_f32, -8.0, -6.0, -5.0, -4.0, -3.0, -2.0, -1.0, 0.0, 1.0, 1.0e6,
        ];
        let leaf1_y = [
            10.0_f32, 11.0, 12.0, 13.0, 14.0, 15.0, 16.0, 17.0, 18.0, 19.0, 20.0,
        ];
        let mut features = Vec::with_capacity(22);
        let mut targets = Vec::with_capacity(22);
        for &y in &leaf0_y {
            features.push(-1.0_f32);
            targets.push(y);
        }
        for &y in &leaf1_y {
            features.push(1.0_f32);
            targets.push(y);
        }
        let view = RowMajorView::try_new(&features, 22, 1).unwrap();

        let make_1tree_cfg = |objective: ObjectiveSpec| {
            let mut cfg = BoostingConfig {
                objective,
                n_estimators: 1,
                learning_rate: 1.0,
                ..BoostingConfig::default()
            };
            cfg.growth.policy = TreeGrowthPolicy::LeafWise {
                num_leaves: 2,
                max_depth: Some(1),
            };
            cfg.growth.min_child_samples = 5;
            cfg.growth.min_child_weight = 1e-6;
            cfg.regularization.reg_lambda = 0.0;
            cfg.regularization.reg_alpha = 0.0;
            cfg.parallelism.num_threads = Some(2);
            cfg
        };

        let l1_model = GbdtBooster::new(make_1tree_cfg(ObjectiveSpec::L1))
            .unwrap()
            .fit_row_major_f32(view, &targets)
            .unwrap();
        let pred_l0 = l1_model.predict_row_f32(&[-1.0]).unwrap();
        let pred_l1 = l1_model.predict_row_f32(&[1.0]).unwrap();
        assert!(
            (pred_l0 - (-3.0)).abs() < 1e-6,
            "L1 leaf 0 median expected -3.0 (immune to 1e6 outlier), got {pred_l0}"
        );
        assert!(
            (pred_l1 - 15.0).abs() < 1e-6,
            "L1 leaf 1 median expected 15.0, got {pred_l1}"
        );

        for (alpha, exp0, exp1) in [(0.25, -6.0, 12.0), (0.5, -3.0, 15.0), (0.75, 0.0, 18.0)] {
            let q_model = GbdtBooster::new(make_1tree_cfg(ObjectiveSpec::Quantile { alpha }))
                .unwrap()
                .fit_row_major_f32(view, &targets)
                .unwrap();
            let p0 = q_model.predict_row_f32(&[-1.0]).unwrap();
            let p1 = q_model.predict_row_f32(&[1.0]).unwrap();
            assert!(
                (p0 - exp0).abs() < 1e-6,
                "Quantile({alpha}) leaf 0 expected {exp0}, got {p0}"
            );
            assert!(
                (p1 - exp1).abs() < 1e-6,
                "Quantile({alpha}) leaf 1 expected {exp1}, got {p1}"
            );
        }

        // Part B: Multi-tree heteroscedastic Quantile(0.1) < Quantile(0.5) < Quantile(0.9) ordering.
        let mut rng = arborsum_core::rng::Xoshiro256PlusPlus::from_seed(514);
        let n_rows = 600usize;
        let n_cols = 4usize;
        let mut x = vec![0.0_f32; n_rows * n_cols];
        let mut y = vec![0.0_f32; n_rows];
        for r in 0..n_rows {
            let x0 = rng.next_f64() * 4.0 - 2.0;
            let x1 = rng.next_f64() * 2.0 - 1.0;
            let x2 = rng.next_f64();
            let x3 = rng.next_f64();
            x[r * n_cols] = x0 as f32;
            x[r * n_cols + 1] = x1 as f32;
            x[r * n_cols + 2] = x2 as f32;
            x[r * n_cols + 3] = x3 as f32;
            let (z, _) = rng.next_normal_pair();
            let sigma = 0.5 + 0.6 * x0.abs();
            y[r] = (2.0 * x0 - 1.5 * x1 + sigma * z) as f32;
        }
        let h_view = RowMajorView::try_new(&x, n_rows, n_cols).unwrap();

        let fit_q = |alpha: f64| {
            let mut cfg = BoostingConfig {
                objective: ObjectiveSpec::Quantile { alpha },
                n_estimators: 25,
                learning_rate: 0.1,
                ..BoostingConfig::default()
            };
            cfg.growth.policy = TreeGrowthPolicy::LeafWise {
                num_leaves: 8,
                max_depth: Some(4),
            };
            cfg.growth.min_child_samples = 10;
            cfg.parallelism.num_threads = Some(2);
            let m = GbdtBooster::new(cfg)
                .unwrap()
                .fit_row_major_f32(h_view, &y)
                .unwrap();
            assert!(
                m.training_metrics().last().unwrap().loss
                    < m.training_metrics().first().unwrap().loss,
                "Quantile({alpha}) training loss must decrease"
            );
            m.predict_row_major_f32(h_view).unwrap()
        };

        let p10 = fit_q(0.1);
        let p50 = fit_q(0.5);
        let p90 = fit_q(0.9);
        let ordered_10_50 = p10.iter().zip(&p50).filter(|&(&a, &b)| a < b).count();
        let ordered_50_90 = p50.iter().zip(&p90).filter(|&(&a, &b)| a < b).count();
        assert!(
            ordered_10_50 >= (n_rows * 95) / 100,
            "expected >=95% p10 < p50 ordering, got {ordered_10_50}/{n_rows}"
        );
        assert!(
            ordered_50_90 >= (n_rows * 95) / 100,
            "expected >=95% p50 < p90 ordering, got {ordered_50_90}/{n_rows}"
        );
    }

    // M5-T15: End-to-end Huber, Poisson, and Tweedie convergence, outlier robustness,
    // PostTransform::Exp link-scale inference, and Poisson effective_max_delta_step.
    #[test]
    fn m5_t15_huber_poisson_and_tweedie_convergence_and_exp_link() {
        let mut rng = arborsum_core::rng::Xoshiro256PlusPlus::from_seed(515);
        let n_rows = 600usize;
        let n_cols = 4usize;
        let mut x = vec![0.0_f32; n_rows * n_cols];
        let mut y_huber = vec![0.0_f32; n_rows];
        let mut y_pois = vec![0.0_f32; n_rows];
        let mut y_tweedie = vec![0.0_f32; n_rows];

        for r in 0..n_rows {
            let x0 = rng.next_f64() * 2.0 - 1.0;
            let x1 = rng.next_f64() * 2.0 - 1.0;
            let x2 = rng.next_f64() * 2.0 - 1.0;
            let x3 = rng.next_f64() * 2.0 - 1.0;
            x[r * n_cols] = x0 as f32;
            x[r * n_cols + 1] = x1 as f32;
            x[r * n_cols + 2] = x2 as f32;
            x[r * n_cols + 3] = x3 as f32;

            let lin = 0.8 * x0 - 0.6 * x1 + 0.35 * x2;
            // Inject massive target outlier at row 0 for Huber robustness.
            y_huber[r] = if r == 0 {
                1.0e6_f32
            } else {
                (3.0 * lin) as f32
            };
            // Smooth log-link count/positive targets for Poisson & Tweedie.
            let mu = (0.7 + lin).exp();
            y_pois[r] = (mu.round().max(0.0)) as f32;
            y_tweedie[r] = if r % 11 == 0 {
                0.0_f32
            } else {
                (mu * (0.9 + 0.2 * rng.next_f64())) as f32
            };
        }
        let view = RowMajorView::try_new(&x, n_rows, n_cols).unwrap();

        // 1. Huber
        let mut huber_cfg = BoostingConfig {
            objective: ObjectiveSpec::Huber { delta: 1.0 },
            n_estimators: 35,
            learning_rate: 0.1,
            ..BoostingConfig::default()
        };
        huber_cfg.growth.min_child_samples = 8;
        huber_cfg.parallelism.num_threads = Some(2);
        let huber_model = GbdtBooster::new(huber_cfg)
            .unwrap()
            .fit_row_major_f32(view, &y_huber)
            .unwrap();
        assert!(
            huber_model.training_metrics().last().unwrap().loss
                < huber_model.training_metrics().first().unwrap().loss,
            "Huber training loss must decrease"
        );
        let huber_preds = huber_model.predict_row_major_f32(view).unwrap();
        let inlier_r2 = metrics::r2_score(&huber_preds[1..], &y_huber[1..], None).unwrap();
        assert!(
            inlier_r2 > 0.85,
            "Huber must stay accurate despite 1e6 outlier (inlier R^2={inlier_r2})"
        );

        // 2. Poisson (verifying PostTransform::Exp & effective_max_delta_step clamping)
        let mut pois_cfg = BoostingConfig {
            objective: ObjectiveSpec::Poisson {
                max_delta_step: 0.5,
            },
            n_estimators: 40,
            learning_rate: 0.1,
            ..BoostingConfig::default()
        };
        pois_cfg.growth.min_child_samples = 8;
        pois_cfg.regularization.max_delta_step = None;
        pois_cfg.parallelism.num_threads = Some(2);
        let pois_model = GbdtBooster::new(pois_cfg)
            .unwrap()
            .fit_row_major_f32(view, &y_pois)
            .unwrap();
        assert!(
            pois_model.training_metrics().last().unwrap().loss
                < pois_model.training_metrics().first().unwrap().loss
        );
        // Every leaf value must obey |leaf_val| <= learning_rate * effective_max_delta_step.
        for tree in pois_model.ensemble().flat_trees().unwrap() {
            for node in tree.nodes() {
                if node.is_leaf() {
                    assert!(
                        node.leaf_value().abs() <= 0.1 * 0.5 + 1e-12,
                        "Poisson leaf {} exceeded lr * max_delta_step",
                        node.leaf_value()
                    );
                }
            }
        }
        let pois_preds = pois_model.predict_row_major_f32(view).unwrap();
        let pois_raw = pois_model.predict_raw_row_major_f32(view).unwrap();
        for (r, (&p, &raw)) in pois_preds.iter().zip(&pois_raw).enumerate() {
            assert!(p.is_finite() && p > 0.0);
            assert_eq!(
                p.to_bits(),
                arborsum_core::exp_link_f64(raw).to_bits(),
                "Poisson Exp link mismatch at row {r}"
            );
        }
        let pois_r2 = metrics::r2_score(&pois_preds, &y_pois, None).unwrap();
        assert!(
            pois_r2 > 0.85,
            "Poisson R^2 on log-link count targets must be > 0.85, got {pois_r2}"
        );

        // 3. Tweedie (variance_power = 1.5)
        let mut tw_cfg = BoostingConfig {
            objective: ObjectiveSpec::Tweedie {
                variance_power: 1.5,
            },
            n_estimators: 40,
            learning_rate: 0.1,
            ..BoostingConfig::default()
        };
        tw_cfg.growth.min_child_samples = 8;
        tw_cfg.parallelism.num_threads = Some(2);
        let tw_model = GbdtBooster::new(tw_cfg)
            .unwrap()
            .fit_row_major_f32(view, &y_tweedie)
            .unwrap();
        assert!(
            tw_model.training_metrics().last().unwrap().loss
                < tw_model.training_metrics().first().unwrap().loss
        );
        let tw_preds = tw_model.predict_row_major_f32(view).unwrap();
        assert!(tw_preds.iter().all(|&p| p.is_finite() && p > 0.0));
        let tw_r2 = metrics::r2_score(&tw_preds, &y_tweedie, None).unwrap();
        assert!(
            tw_r2 > 0.70,
            "Tweedie R^2 on zero-inflated compound targets must be > 0.70, got {tw_r2}"
        );
        // Verify pure non-zero subset achieves > 0.85 R^2.
        let nz_preds: Vec<f64> = tw_preds
            .iter()
            .enumerate()
            .filter(|&(i, _)| i % 11 != 0)
            .map(|(_, &v)| v)
            .collect();
        let nz_y: Vec<f32> = y_tweedie
            .iter()
            .enumerate()
            .filter(|&(i, _)| i % 11 != 0)
            .map(|(_, &v)| v)
            .collect();
        let tw_nz_r2 = metrics::r2_score(&nz_preds, &nz_y, None).unwrap();
        assert!(
            tw_nz_r2 > 0.85,
            "Tweedie positive-claim R^2 must be > 0.85, got {tw_nz_r2}"
        );
    }

    // M5-T16: End-to-end MulticlassSoftmax (K = 4) training, row-major probability simplex,
    // single-row into-buffer parity, monotonic multi_logloss, and > 92% held-out accuracy.
    #[test]
    fn m5_t16_multiclass_softmax_simplex_and_accuracy() {
        const K: usize = 4;
        const N_TRAIN: usize = 600;
        const N_TEST: usize = 200;
        const N_COLS: usize = 6;
        let centers: [[f64; 4]; K] = [
            [-2.2, -2.2, 0.5, -0.5],
            [-2.2, 2.2, -0.5, 0.5],
            [2.2, -2.2, 0.5, 0.5],
            [2.2, 2.2, -0.5, -0.5],
        ];
        let mut rng = arborsum_core::rng::Xoshiro256PlusPlus::from_seed(516);
        let make_data = |n: usize, rng: &mut arborsum_core::rng::Xoshiro256PlusPlus| {
            let mut x = vec![0.0_f32; n * N_COLS];
            let mut y = vec![0.0_f32; n];
            for r in 0..n {
                let cls = r % K;
                y[r] = cls as f32;
                for c in 0..4 {
                    let (z, _) = rng.next_normal_pair();
                    x[r * N_COLS + c] = (centers[cls][c] + 0.65 * z) as f32;
                }
                let (z1, z2) = rng.next_normal_pair();
                x[r * N_COLS + 4] = z1 as f32;
                x[r * N_COLS + 5] = z2 as f32;
            }
            (x, y)
        };
        let (x_tr, y_tr) = make_data(N_TRAIN, &mut rng);
        let (x_te, y_te) = make_data(N_TEST, &mut rng);
        let tr_view = RowMajorView::try_new(&x_tr, N_TRAIN, N_COLS).unwrap();
        let te_view = RowMajorView::try_new(&x_te, N_TEST, N_COLS).unwrap();

        let mut cfg = BoostingConfig {
            objective: ObjectiveSpec::MulticlassSoftmax {
                num_classes: K as u32,
            },
            n_estimators: 30,
            learning_rate: 0.12,
            ..BoostingConfig::default()
        };
        cfg.growth.policy = TreeGrowthPolicy::LeafWise {
            num_leaves: 8,
            max_depth: Some(4),
        };
        cfg.growth.min_child_samples = 6;
        cfg.parallelism.num_threads = Some(2);

        let model = GbdtBooster::new(cfg)
            .unwrap()
            .fit_row_major_f32(tr_view, &y_tr)
            .unwrap();
        assert_eq!(model.num_outputs(), K);
        assert_eq!(model.num_trees(), 30 * K);

        // Monotonically decreasing training multi_logloss.
        let t_metrics = model.training_metrics();
        assert_eq!(t_metrics.len(), 30);
        assert_eq!(t_metrics[0].metric_name, "multi_logloss");
        for w in t_metrics.windows(2) {
            assert!(
                w[1].loss <= w[0].loss + 1e-12,
                "MulticlassSoftmax training loss increased: {} -> {}",
                w[0].loss,
                w[1].loss
            );
        }

        let probs = model.predict_row_major_f32(te_view).unwrap();
        let raw = model.predict_raw_row_major_f32(te_view).unwrap();
        assert_eq!(probs.len(), N_TEST * K);
        assert_eq!(raw.len(), N_TEST * K);

        let mut correct = 0usize;
        let mut row_probs = [0.0_f64; K];
        let mut row_raw = [0.0_f64; K];
        let mut row_f64 = [0.0_f64; N_COLS];
        let mut row_probs_f64 = [0.0_f64; K];
        let mut row_raw_f64 = [0.0_f64; K];

        for r in 0..N_TEST {
            let p_row = &probs[r * K..(r + 1) * K];
            let r_row = &raw[r * K..(r + 1) * K];
            let sum_p: f64 = p_row.iter().sum();
            assert!(
                (sum_p - 1.0).abs() < 1e-12,
                "simplex sum mismatch at row {r}: {sum_p}"
            );
            assert!(p_row.iter().all(|&p| p > 0.0 && p < 1.0));

            let x_row = &x_te[r * N_COLS..(r + 1) * N_COLS];
            for c in 0..N_COLS {
                row_f64[c] = f64::from(x_row[c]);
            }
            model.predict_row_into_f32(x_row, &mut row_probs).unwrap();
            model.predict_row_raw_into_f32(x_row, &mut row_raw).unwrap();
            model
                .predict_row_into_f64(&row_f64, &mut row_probs_f64)
                .unwrap();
            model
                .predict_row_raw_into_f64(&row_f64, &mut row_raw_f64)
                .unwrap();
            for c in 0..K {
                assert_eq!(row_probs[c].to_bits(), p_row[c].to_bits());
                assert_eq!(row_raw[c].to_bits(), r_row[c].to_bits());
                assert_eq!(row_probs_f64[c].to_bits(), p_row[c].to_bits());
                assert_eq!(row_raw_f64[c].to_bits(), r_row[c].to_bits());
            }

            let pred_cls = p_row
                .iter()
                .enumerate()
                .max_by(|a, b| a.1.total_cmp(b.1))
                .unwrap()
                .0;
            if pred_cls == (y_te[r] as usize) {
                correct += 1;
            }
        }

        let acc = (correct as f64) / (N_TEST as f64);
        assert!(
            acc > 0.92,
            "expected MulticlassSoftmax K=4 held-out accuracy > 0.92, got {acc}"
        );
    }

    // M5-T17: End-to-end LambdaRank (ndcg_at: 5 & 100) with mixed normal + 1-row + all-equal
    // + all-zero degenerate query groups and zero NaNs.
    #[test]
    fn m5_t17_lambdarank_with_degenerate_query_groups_and_zero_nans() {
        let mut rng = arborsum_core::rng::Xoshiro256PlusPlus::from_seed(517);
        const N_COLS: usize = 5;
        let mut features = Vec::new();
        let mut targets = Vec::new();
        let mut groups = Vec::new();

        // 40 normal queries (size 10) + embedded degenerate groups (1-row, all-zero, all-equal).
        for q in 0..46usize {
            if q == 5 {
                // 1-row query
                groups.push(1_u32);
                for _ in 0..N_COLS {
                    features.push(rng.next_f32());
                }
                targets.push(2.0_f32);
                continue;
            }
            if q == 15 {
                // All-zero relevance query (IDCG == 0)
                groups.push(6_u32);
                for _ in 0..6 {
                    for _ in 0..N_COLS {
                        features.push(rng.next_f32());
                    }
                    targets.push(0.0_f32);
                }
                continue;
            }
            if q == 25 {
                // All-equal positive relevance query
                groups.push(5_u32);
                for _ in 0..5 {
                    for _ in 0..N_COLS {
                        features.push(rng.next_f32());
                    }
                    targets.push(2.0_f32);
                }
                continue;
            }
            groups.push(10_u32);
            for _ in 0..10 {
                let x0 = rng.next_f64() * 2.0 - 1.0;
                let x1 = rng.next_f64() * 2.0 - 1.0;
                let x2 = rng.next_f64() * 2.0 - 1.0;
                let x3 = rng.next_f64();
                let x4 = rng.next_f64();
                let sig = 1.6 * x0 - 1.1 * x1 + 0.5 * x2;
                let rel = if sig > 1.2 {
                    3.0_f32
                } else if sig > 0.2 {
                    2.0_f32
                } else if sig > -0.7 {
                    1.0_f32
                } else {
                    0.0_f32
                };
                features
                    .extend_from_slice(&[x0 as f32, x1 as f32, x2 as f32, x3 as f32, x4 as f32]);
                targets.push(rel);
            }
        }
        let n_rows = targets.len();
        let view = RowMajorView::try_new(&features, n_rows, N_COLS).unwrap();
        let pool = ThreadPool::new(2).unwrap();

        for ndcg_truncation in [5_u32, 100_u32] {
            let mut cfg = BoostingConfig {
                objective: ObjectiveSpec::LambdaRank { ndcg_truncation },
                n_estimators: 35,
                learning_rate: 0.12,
                ..BoostingConfig::default()
            };
            cfg.growth.policy = TreeGrowthPolicy::LeafWise {
                num_leaves: 8,
                max_depth: Some(4),
            };
            cfg.growth.min_child_samples = 6;
            cfg.parallelism.num_threads = Some(2);

            let model = GbdtBooster::new(cfg)
                .unwrap()
                .fit_row_major_f32_with_options(
                    view,
                    &targets,
                    FitOptions::new().with_groups(&groups),
                )
                .unwrap();

            let preds = model.predict_row_major_f32(view).unwrap();
            assert!(preds.iter().all(|v| v.is_finite()));
            assert!(
                model
                    .feature_importance_gain()
                    .iter()
                    .all(|v| v.is_finite())
            );
            assert!(model.training_metrics().iter().all(|m| m.loss.is_finite()));
            for tree in model.ensemble().flat_trees().unwrap() {
                for node in tree.nodes() {
                    if node.is_leaf() {
                        assert!(node.leaf_value().is_finite());
                    }
                }
            }

            let eval_targets = EvalTargets::new(&targets).with_groups(&groups);
            let ndcg_metric = metrics::NdcgAtK::new(Some(ndcg_truncation)).unwrap();
            let base_zeros = vec![0.0_f64; n_rows];
            let base_ndcg = ndcg_metric
                .evaluate(&base_zeros, &eval_targets, &pool)
                .unwrap();
            let fit_ndcg = ndcg_metric.evaluate(&preds, &eval_targets, &pool).unwrap();
            assert!(
                fit_ndcg > 0.90 && fit_ndcg > base_ndcg + 0.15,
                "LambdaRank(ndcg@{ndcg_truncation}) expected NDCG > 0.90 (baseline={base_ndcg:.4}, fit={fit_ndcg:.4})"
            );
        }
    }

    // M5-T18: End-to-end Fisher Categorical GBDT on WorkloadKind::CategoricalRich beats numerical
    // baseline AND achieves 0-ULP raw-float vs quantized routing parity across mapped, rare-folded,
    // unseen (code=9999), negative (-1.0), and NaN categorical entries.
    #[test]
    fn m5_t18_fisher_categorical_rich_beats_numerical_and_zero_ulp_raw_vs_quant_parity() {
        let ds = SyntheticDataset::generate(&SyntheticSpec {
            kind: WorkloadKind::CategoricalRich,
            scale: WorkloadScale::Smoke,
            n_rows: 1_600,
            n_cols: 16,
            seed: 518,
        })
        .unwrap();
        let split_row = 1_200usize;
        let tr_view =
            RowMajorView::try_new(&ds.features[..split_row * ds.n_cols], split_row, ds.n_cols)
                .unwrap();
        let te_view = RowMajorView::try_new(
            &ds.features[split_row * ds.n_cols..],
            ds.n_rows - split_row,
            ds.n_cols,
        )
        .unwrap();

        let make_cfg = || {
            let mut cfg = BoostingConfig {
                objective: ObjectiveSpec::BinaryLogLoss,
                n_estimators: 30,
                learning_rate: 0.1,
                ..BoostingConfig::default()
            };
            cfg.growth.policy = TreeGrowthPolicy::LeafWise {
                num_leaves: 15,
                max_depth: Some(5),
            };
            cfg.growth.min_child_samples = 8;
            cfg.regularization.cat_smooth = 5.0;
            cfg.regularization.cat_l2 = 2.0;
            cfg.parallelism.num_threads = Some(2);
            cfg
        };

        let cat_model = GbdtBooster::new(make_cfg())
            .unwrap()
            .fit_row_major_f32_with_options(
                tr_view,
                &ds.targets[..split_row],
                FitOptions::new().with_feature_kinds(&ds.feature_kinds),
            )
            .unwrap();
        assert!(
            cat_model
                .ensemble()
                .flat_trees()
                .unwrap()
                .iter()
                .any(arborsum_core::FlatTree::has_categorical_splits),
            "expected Fisher categorical splits on CategoricalRich"
        );

        // Numerical baseline treating every column as FeatureKind::Numerical.
        let num_kinds = vec![FeatureKind::Numerical; ds.n_cols];
        let num_model = GbdtBooster::new(make_cfg())
            .unwrap()
            .fit_row_major_f32_with_options(
                tr_view,
                &ds.targets[..split_row],
                FitOptions::new().with_feature_kinds(&num_kinds),
            )
            .unwrap();

        let cat_raw_te = cat_model.predict_raw_row_major_f32(te_view).unwrap();
        let num_raw_te = num_model.predict_raw_row_major_f32(te_view).unwrap();
        let cat_ll =
            metrics::binary_logloss_from_raw(&cat_raw_te, &ds.targets[split_row..], None).unwrap();
        let num_ll =
            metrics::binary_logloss_from_raw(&num_raw_te, &ds.targets[split_row..], None).unwrap();
        assert!(
            cat_ll < num_ll,
            "Fisher categorical logloss ({cat_ll:.6}) should beat numerical baseline ({num_ll:.6})"
        );

        // Construct adversarial test block containing mapped, rare-folded, unseen (9999),
        // negative (-1.0), and NaN categorical entries, and verify 0-ULP exact equivalence
        // between incremental EvalSet QuantTreeNode scoring and FlatTree::predict_raw_row_major_f32!
        let n_adv = 120usize;
        let mut adv_feats =
            ds.features[split_row * ds.n_cols..(split_row + n_adv) * ds.n_cols].to_vec();
        let adv_targets = ds.targets[split_row..split_row + n_adv].to_vec();
        let cat_cols: Vec<usize> = ds
            .feature_kinds
            .iter()
            .enumerate()
            .filter_map(|(c, k)| matches!(k, FeatureKind::Categorical { .. }).then_some(c))
            .collect();
        assert!(!cat_cols.is_empty());
        for r in 0..n_adv {
            for (ci, &col) in cat_cols.iter().enumerate() {
                match (r + ci) % 7 {
                    0 => adv_feats[r * ds.n_cols + col] = 9999.0_f32, // unseen out-of-range
                    1 => adv_feats[r * ds.n_cols + col] = -1.0_f32,   // negative -> missing
                    2 => adv_feats[r * ds.n_cols + col] = f32::NAN,   // NaN -> missing
                    _ => {}                                           // mapped or rare-folded
                }
            }
        }
        let adv_view = RowMajorView::try_new(&adv_feats, n_adv, ds.n_cols).unwrap();
        let eval_set = EvalSet::from_row_major_f32(adv_view, &adv_targets);
        let cat_with_eval = GbdtBooster::new(make_cfg())
            .unwrap()
            .fit_row_major_f32_with_options(
                tr_view,
                &ds.targets[..split_row],
                FitOptions::new()
                    .with_feature_kinds(&ds.feature_kinds)
                    .with_eval_set(eval_set),
            )
            .unwrap();
        let raw_adv = cat_with_eval.predict_raw_row_major_f32(adv_view).unwrap();
        let pool = ThreadPool::new(2).unwrap();
        let batch_ll = metrics::BinaryLogLoss
            .evaluate(&raw_adv, &EvalTargets::new(&adv_targets), &pool)
            .unwrap();
        let incr_ll = cat_with_eval.eval_metrics().last().unwrap().loss;
        assert_eq!(
            incr_ll.to_bits(),
            batch_ll.to_bits(),
            "0-ULP parity failed between incremental QuantTreeNode EvalSet ({incr_ll}) and raw FlatTree ({batch_ll}) on adversarial categoricals"
        );
    }

    // M5-T19: Global Monotonicity Proof across 10,000 random test pairs across L2, L1,
    // Quantile, Poisson, BinaryLogLoss, and MulticlassSoftmax (including reg_alpha > 0,
    // max_delta_step, path_smooth, and mixed unconstrained categorical feature!).
    #[test]
    fn m5_t19_global_monotonicity_proof_10000_pairs_all_objectives() {
        const N_ROWS: usize = 360;
        const N_COLS: usize = 6;
        let mono = vec![1_i8, -1, 0, 1, -1, 0];
        let kinds = [
            FeatureKind::Numerical,
            FeatureKind::Numerical,
            FeatureKind::Categorical { cardinality: 8 },
            FeatureKind::Numerical,
            FeatureKind::Numerical,
            FeatureKind::Numerical,
        ];

        let mut rng = arborsum_core::rng::Xoshiro256PlusPlus::from_seed(519);
        let mut x = vec![0.0_f32; N_ROWS * N_COLS];
        let mut y_reg = vec![0.0_f32; N_ROWS];
        let mut y_pos = vec![0.0_f32; N_ROWS];
        let mut y_bin = vec![0.0_f32; N_ROWS];
        let mut y_mc = vec![0.0_f32; N_ROWS];

        for r in 0..N_ROWS {
            let x0 = rng.next_f64() * 4.0 - 2.0;
            let x1 = rng.next_f64() * 4.0 - 2.0;
            let cat2 = (r % 8) as f64;
            let x3 = rng.next_f64() * 4.0 - 2.0;
            let x4 = rng.next_f64() * 4.0 - 2.0;
            let x5 = rng.next_f64() * 4.0 - 2.0;
            x[r * N_COLS] = x0 as f32;
            x[r * N_COLS + 1] = x1 as f32;
            x[r * N_COLS + 2] = cat2 as f32;
            x[r * N_COLS + 3] = x3 as f32;
            x[r * N_COLS + 4] = x4 as f32;
            x[r * N_COLS + 5] = x5 as f32;

            // Deliberately add conflicting noise/non-monotonicity to stress constraint enforcement.
            let (noise, _) = rng.next_normal_pair();
            let base = 1.2 * x0 - 1.0 * x1 + 0.8 * x3 - 0.7 * x4 - 0.4 * x0 * x4
                + if ((cat2 as usize) & 1) == 0 {
                    0.5
                } else {
                    -0.5
                }
                + 0.8 * noise;
            y_reg[r] = base as f32;
            y_pos[r] = (0.3 * base).exp().clamp(0.01, 50.0) as f32;
            y_bin[r] = if base > 0.0 { 1.0_f32 } else { 0.0_f32 };
            y_mc[r] = if base < -1.0 {
                0.0_f32
            } else if base < 1.0 {
                1.0_f32
            } else {
                2.0_f32
            };
        }
        let view = RowMajorView::try_new(&x, N_ROWS, N_COLS).unwrap();

        let cases: [(&str, ObjectiveSpec, &[f32]); 6] = [
            ("L2", ObjectiveSpec::L2, &y_reg),
            ("L1", ObjectiveSpec::L1, &y_reg),
            (
                "Quantile(0.7)",
                ObjectiveSpec::Quantile { alpha: 0.7 },
                &y_reg,
            ),
            (
                "Poisson",
                ObjectiveSpec::Poisson {
                    max_delta_step: 0.7,
                },
                &y_pos,
            ),
            ("BinaryLogLoss", ObjectiveSpec::BinaryLogLoss, &y_bin),
            (
                "MulticlassSoftmax(3)",
                ObjectiveSpec::MulticlassSoftmax { num_classes: 3 },
                &y_mc,
            ),
        ];

        let constrained_feats = [(0usize, 1_i8), (1, -1), (3, 1), (4, -1)];
        let mut test_rng = arborsum_core::rng::Xoshiro256PlusPlus::from_seed(5190);
        // Generate 2,500 random base points x 4 constrained features = 10,000 test pairs!
        let mut base_pts = Vec::with_capacity(2_500);
        for _ in 0..2_500 {
            let mut pt = [0.0_f32; N_COLS];
            pt[0] = (test_rng.next_f64() * 5.0 - 2.5) as f32;
            pt[1] = (test_rng.next_f64() * 5.0 - 2.5) as f32;
            pt[2] = (test_rng.next_usize_below(9)) as f32; // includes unseen cat 8
            pt[3] = (test_rng.next_f64() * 5.0 - 2.5) as f32;
            pt[4] = (test_rng.next_f64() * 5.0 - 2.5) as f32;
            pt[5] = (test_rng.next_f64() * 5.0 - 2.5) as f32;
            let delta = (0.05 + test_rng.next_f64() * 2.5) as f32;
            base_pts.push((pt, delta));
        }

        for (label, obj, y) in cases {
            let mut cfg = BoostingConfig {
                objective: obj,
                n_estimators: 12,
                learning_rate: 0.15,
                monotone_constraints: Some(mono.clone()),
                ..BoostingConfig::default()
            };
            cfg.growth.policy = TreeGrowthPolicy::LeafWise {
                num_leaves: 10,
                max_depth: Some(5),
            };
            cfg.growth.min_child_samples = 6;
            cfg.regularization.reg_alpha = 0.25;
            cfg.regularization.reg_lambda = 1.0;
            cfg.regularization.max_delta_step = Some(1.5);
            cfg.regularization.path_smooth = 1.5;
            cfg.parallelism.num_threads = Some(2);

            let model = GbdtBooster::new(cfg)
                .unwrap()
                .fit_row_major_f32_with_options(
                    view,
                    y,
                    FitOptions::new().with_feature_kinds(&kinds),
                )
                .unwrap();

            let k = model.num_outputs();
            let mut out_lo = vec![0.0_f64; k];
            let mut out_hi = vec![0.0_f64; k];
            let mut checked_pairs = 0usize;

            for &(pt, delta) in &base_pts {
                // Verify on raw margins for multi-output (softmax couples classes) and post-transformed
                // output for scalar (Identity/Sigmoid/Exp are strictly monotone).
                if k == 1 {
                    let f_lo = model.predict_row_f32(&pt).unwrap();
                    for &(feat, sign) in &constrained_feats {
                        let mut pt_hi = pt;
                        pt_hi[feat] += delta;
                        let f_hi = model.predict_row_f32(&pt_hi).unwrap();
                        if sign > 0 {
                            assert!(
                                f_hi >= f_lo,
                                "{label}: +1 monotonicity violation on feat {feat}: f({pt:?})={f_lo} > f({pt_hi:?})={f_hi}"
                            );
                        } else {
                            assert!(
                                f_hi <= f_lo,
                                "{label}: -1 monotonicity violation on feat {feat}: f({pt:?})={f_lo} < f({pt_hi:?})={f_hi}"
                            );
                        }
                        checked_pairs += 1;
                    }
                } else {
                    model.predict_row_raw_into_f32(&pt, &mut out_lo).unwrap();
                    for &(feat, sign) in &constrained_feats {
                        let mut pt_hi = pt;
                        pt_hi[feat] += delta;
                        model.predict_row_raw_into_f32(&pt_hi, &mut out_hi).unwrap();
                        for c in 0..k {
                            if sign > 0 {
                                assert!(
                                    out_hi[c] >= out_lo[c],
                                    "{label} class {c}: +1 raw monotonicity violation on feat {feat}: {} > {}",
                                    out_lo[c],
                                    out_hi[c]
                                );
                            } else {
                                assert!(
                                    out_hi[c] <= out_lo[c],
                                    "{label} class {c}: -1 raw monotonicity violation on feat {feat}: {} < {}",
                                    out_lo[c],
                                    out_hi[c]
                                );
                            }
                        }
                        checked_pairs += 1;
                    }
                }
            }
            assert_eq!(checked_pairs, 10_000);
        }
    }

    // M5-T20: Whole-path single-group interaction constraints structural proof across entire
    // fitted TreeEnsemble, including both disjoint groups + unlisted singletons AND the
    // Erratum E1 triangle counter-example `[[0, 1], [1, 2], [0, 2]]`.
    #[test]
    fn m5_t20_structural_whole_path_interaction_constraints_proof() {
        fn assert_ensemble_obeys_interaction_groups(
            ensemble: &TreeEnsemble,
            groups: &[Vec<usize>],
            label: &str,
        ) {
            let mut total_paths = 0usize;
            for (t_idx, tree) in ensemble.flat_trees().unwrap().iter().enumerate() {
                let nodes = tree.nodes();
                let mut stack: Vec<(usize, Vec<usize>)> = vec![(0, Vec::new())];
                while let Some((idx, mut path_feats)) = stack.pop() {
                    let node = nodes[idx];
                    if node.is_leaf() {
                        path_feats.sort_unstable();
                        path_feats.dedup();
                        if path_feats.len() > 1 {
                            let valid = groups
                                .iter()
                                .any(|g| path_feats.iter().all(|f| g.contains(f)));
                            assert!(
                                valid,
                                "{label}: tree {t_idx} leaf {idx} has illegal path feature set {path_feats:?} not contained in any single group of {groups:?}"
                            );
                        }
                        total_paths += 1;
                    } else {
                        let f = node.feature as usize;
                        let mut left_path = path_feats.clone();
                        left_path.push(f);
                        path_feats.push(f);
                        stack.push((node.left_child as usize, left_path));
                        stack.push((node.right_child_or_leaf_id as usize, path_feats));
                    }
                }
            }
            assert!(total_paths > 0);
        }

        let mut rng = arborsum_core::rng::Xoshiro256PlusPlus::from_seed(520);
        let n_rows = 500usize;

        // Part A: Disjoint groups [[0, 1], [2, 3]] with unlisted singleton features 4 and 5.
        let n_cols_a = 6usize;
        let mut x_a = vec![0.0_f32; n_rows * n_cols_a];
        let mut y_a = vec![0.0_f32; n_rows];
        for r in 0..n_rows {
            let mut f = [0.0_f64; 6];
            for c in 0..6 {
                f[c] = rng.next_f64() * 2.0 - 1.0;
                x_a[r * n_cols_a + c] = f[c] as f32;
            }
            // Deliberately include illegal cross-group terms (x0*x2, x4*x5) to ensure
            // constraints actively prune them!
            y_a[r] = (2.0 * f[0] * f[1]
                + 2.0 * f[2] * f[3]
                + 1.5 * f[0] * f[2]
                + 1.5 * f[4] * f[5]
                + f[4]) as f32;
        }
        let groups_a = vec![vec![0, 1], vec![2, 3]];
        let mut cfg_a = BoostingConfig {
            objective: ObjectiveSpec::L2,
            n_estimators: 25,
            learning_rate: 0.1,
            interaction_constraints: Some(groups_a.clone()),
            ..BoostingConfig::default()
        };
        cfg_a.growth.policy = TreeGrowthPolicy::LeafWise {
            num_leaves: 15,
            max_depth: Some(6),
        };
        cfg_a.growth.min_child_samples = 5;
        cfg_a.parallelism.num_threads = Some(2);

        let model_a = GbdtBooster::new(cfg_a)
            .unwrap()
            .fit_row_major_f32(RowMajorView::try_new(&x_a, n_rows, n_cols_a).unwrap(), &y_a)
            .unwrap();
        assert_ensemble_obeys_interaction_groups(model_a.ensemble(), &groups_a, "disjoint-6feat");

        // Part B: Erratum E1 triangle counter-example [[0, 1], [1, 2], [0, 2]] on pure 3-way
        // interaction y = x0 * x1 * x2 (pairwise intersection would illegally allow 0 -> 1 -> 2!).
        let n_cols_b = 3usize;
        let mut x_b = vec![0.0_f32; n_rows * n_cols_b];
        let mut y_b = vec![0.0_f32; n_rows];
        for r in 0..n_rows {
            let x0 = if rng.next_f64() < 0.5 { -1.0 } else { 1.0 };
            let x1 = if rng.next_f64() < 0.5 { -1.0 } else { 1.0 };
            let x2 = if rng.next_f64() < 0.5 { -1.0 } else { 1.0 };
            x_b[r * 3] = (x0 + 0.1 * rng.next_f64()) as f32;
            x_b[r * 3 + 1] = (x1 + 0.1 * rng.next_f64()) as f32;
            x_b[r * 3 + 2] = (x2 + 0.1 * rng.next_f64()) as f32;
            y_b[r] = (3.0 * x0 * x1 * x2 + 0.5 * x0 * x1 + 0.5 * x1 * x2) as f32;
        }
        let groups_b = vec![vec![0, 1], vec![1, 2], vec![0, 2]];
        let mut cfg_b = BoostingConfig {
            objective: ObjectiveSpec::L2,
            n_estimators: 25,
            learning_rate: 0.15,
            interaction_constraints: Some(groups_b.clone()),
            ..BoostingConfig::default()
        };
        cfg_b.growth.policy = TreeGrowthPolicy::LeafWise {
            num_leaves: 15,
            max_depth: Some(6),
        };
        cfg_b.growth.min_child_samples = 5;
        cfg_b.parallelism.num_threads = Some(2);

        let model_b = GbdtBooster::new(cfg_b)
            .unwrap()
            .fit_row_major_f32(RowMajorView::try_new(&x_b, n_rows, n_cols_b).unwrap(), &y_b)
            .unwrap();
        assert_ensemble_obeys_interaction_groups(model_b.ensemble(), &groups_b, "triangle-E1");
    }

    // M5-T21: GOSS accuracy, exact top_k + other_k tie-explosion immunity on L1 iteration 0,
    // small-N fallback, and BinaryLogLoss + L1 + MulticlassSoftmax compatibility.
    #[test]
    fn m5_t21_goss_tie_immunity_accuracy_and_multi_output_compatibility() {
        let ds = SyntheticDataset::generate(&SyntheticSpec {
            kind: WorkloadKind::DenseRegression,
            scale: WorkloadScale::Smoke,
            n_rows: 1_200,
            n_cols: 12,
            seed: 521,
        })
        .unwrap();
        let split = 960usize;
        let tr_view =
            RowMajorView::try_new(&ds.features[..split * ds.n_cols], split, ds.n_cols).unwrap();
        let te_view = RowMajorView::try_new(
            &ds.features[split * ds.n_cols..],
            ds.n_rows - split,
            ds.n_cols,
        )
        .unwrap();

        // 1. Tie-explosion immunity on L1 iteration 0 where ALL |g_i| == 1.0:
        //    must select exact top_k + other_k rows (never 100% of rows!).
        let pool = ThreadPool::new(2).unwrap();
        let (qds, mappers) = QuantizedDataset::from_row_major_f32(
            tr_view,
            &ds.feature_kinds,
            &BoostingConfig::default().binning,
            &BoostingConfig::default().determinism,
            &pool,
        )
        .unwrap();
        let goss = arborsum_core::GossConfig {
            top_rate: 0.2,
            other_rate: 0.1,
        };
        let mut l1_goss_cfg = BoostingConfig {
            objective: ObjectiveSpec::L1,
            n_estimators: 5,
            learning_rate: 0.1,
            goss: Some(goss),
            ..BoostingConfig::default()
        };
        l1_goss_cfg.growth.min_child_samples = 5;
        l1_goss_cfg.parallelism.num_threads = Some(2);
        let mut ws = GbdtWorkspace::try_new(&l1_goss_cfg, &qds, &mappers, &pool).unwrap();
        let tt = TrainingTargets::new(&ds.targets[..split]);
        let _ = ws.init_scores_from_targets(&tt, None, &pool).unwrap();
        let mut tbuf = ws.allocate_tree_buffer();
        ws.build_next_tree_into_buffer(0, 0, &qds, &mappers, &tt, &pool, &mut tbuf)
            .unwrap();
        let expected_top = ((split as f64) * 0.2).floor() as usize;
        let expected_other = ((split as f64) * 0.1).floor() as usize;
        assert_eq!(
            ws.last_bag_rows(),
            expected_top + expected_other,
            "GOSS on L1 iter 0 must select exact top_k + other_k rows even when all |g_i| == 1.0"
        );

        // 2. L2 GOSS vs Full-Data validation RMSE within 3%.
        let make_l2_cfg = |use_goss: bool| {
            let mut cfg = BoostingConfig {
                objective: ObjectiveSpec::L2,
                n_estimators: 40,
                learning_rate: 0.1,
                goss: use_goss.then_some(arborsum_core::GossConfig {
                    top_rate: 0.25,
                    other_rate: 0.15,
                }),
                ..BoostingConfig::default()
            };
            cfg.growth.policy = TreeGrowthPolicy::LeafWise {
                num_leaves: 15,
                max_depth: Some(5),
            };
            cfg.growth.min_child_samples = 6;
            cfg.parallelism.num_threads = Some(2);
            cfg
        };
        let full_m = GbdtBooster::new(make_l2_cfg(false))
            .unwrap()
            .fit_row_major_f32(tr_view, &ds.targets[..split])
            .unwrap();
        let goss_m = GbdtBooster::new(make_l2_cfg(true))
            .unwrap()
            .fit_row_major_f32(tr_view, &ds.targets[..split])
            .unwrap();
        let full_rmse = metrics::rmse(
            &full_m.predict_row_major_f32(te_view).unwrap(),
            &ds.targets[split..],
            None,
        )
        .unwrap();
        let goss_rmse = metrics::rmse(
            &goss_m.predict_row_major_f32(te_view).unwrap(),
            &ds.targets[split..],
            None,
        )
        .unwrap();
        assert!(
            goss_rmse <= full_rmse * 1.03,
            "GOSS validation RMSE ({goss_rmse:.4}) exceeded full-data RMSE ({full_rmse:.4}) by > 3%"
        );

        // 3. GOSS works cleanly with BinaryLogLoss, L1, and MulticlassSoftmax(K=4).
        let y_bin: Vec<f32> = ds.targets[..split]
            .iter()
            .map(|&v| if v > 0.0 { 1.0 } else { 0.0 })
            .collect();
        let mut bin_cfg = make_l2_cfg(true);
        bin_cfg.objective = ObjectiveSpec::BinaryLogLoss;
        bin_cfg.n_estimators = 15;
        let bin_m = GbdtBooster::new(bin_cfg)
            .unwrap()
            .fit_row_major_f32(tr_view, &y_bin)
            .unwrap();
        assert!(
            bin_m.training_metrics().last().unwrap().loss
                < bin_m.training_metrics().first().unwrap().loss
        );

        let mut l1_cfg = make_l2_cfg(true);
        l1_cfg.objective = ObjectiveSpec::L1;
        l1_cfg.n_estimators = 15;
        let l1_m = GbdtBooster::new(l1_cfg)
            .unwrap()
            .fit_row_major_f32(tr_view, &ds.targets[..split])
            .unwrap();
        assert!(
            l1_m.training_metrics().last().unwrap().loss
                < l1_m.training_metrics().first().unwrap().loss
        );

        let y_mc: Vec<f32> = ds.targets[..split]
            .iter()
            .map(|&v| {
                if v < -1.0 {
                    0.0
                } else if v < 0.0 {
                    1.0
                } else if v < 1.0 {
                    2.0
                } else {
                    3.0
                }
            })
            .collect();
        let mut mc_cfg = make_l2_cfg(true);
        mc_cfg.objective = ObjectiveSpec::MulticlassSoftmax { num_classes: 4 };
        mc_cfg.n_estimators = 12;
        let mc_m = GbdtBooster::new(mc_cfg)
            .unwrap()
            .fit_row_major_f32(tr_view, &y_mc)
            .unwrap();
        assert_eq!(mc_m.num_trees(), 48);
        assert!(
            mc_m.training_metrics().last().unwrap().loss
                < mc_m.training_metrics().first().unwrap().loss
        );

        // 4. Small-N degenerate fallback (N=8 -> top_k=1, other_k=0 -> full dataset cleanly).
        let tiny_view = RowMajorView::try_new(&ds.features[..8 * ds.n_cols], 8, ds.n_cols).unwrap();
        let mut tiny_cfg = make_l2_cfg(true);
        tiny_cfg.goss = Some(arborsum_core::GossConfig {
            top_rate: 0.2,
            other_rate: 0.1,
        });
        tiny_cfg.n_estimators = 3;
        tiny_cfg.growth.min_child_samples = 2;
        let tiny_m = GbdtBooster::new(tiny_cfg)
            .unwrap()
            .fit_row_major_f32(tiny_view, &ds.targets[..8])
            .unwrap();
        assert_eq!(tiny_m.num_trees(), 3);
    }

    // M5-T22: Incremental EvalSet early stopping, 0-ULP batch parity, ensemble truncation,
    // retained-tree feature-importance consistency, EvalFeatures::Quantized, and multi-output ES.
    #[test]
    fn m5_t22_incremental_eval_set_early_stopping_truncation_and_importance_consistency() {
        let mut rng = arborsum_core::rng::Xoshiro256PlusPlus::from_seed(522);
        const N_TRAIN: usize = 300;
        const N_VAL: usize = 200;
        const N_COLS: usize = 10;

        let make_data = |n: usize, rng: &mut arborsum_core::rng::Xoshiro256PlusPlus| {
            let mut x = vec![0.0_f32; n * N_COLS];
            let mut y = vec![0.0_f32; n];
            for r in 0..n {
                for c in 0..N_COLS {
                    let (z, _) = rng.next_normal_pair();
                    x[r * N_COLS + c] = z as f32;
                }
                let (noise, _) = rng.next_normal_pair();
                // High noise so aggressive overfit triggers clear validation degradation!
                y[r] = (1.5 * f64::from(x[r * N_COLS]) - 1.2 * f64::from(x[r * N_COLS + 1])
                    + 2.2 * noise) as f32;
            }
            (x, y)
        };
        let (x_tr, y_tr) = make_data(N_TRAIN, &mut rng);
        let (x_va, y_va) = make_data(N_VAL, &mut rng);
        let tr_view = RowMajorView::try_new(&x_tr, N_TRAIN, N_COLS).unwrap();
        let va_view = RowMajorView::try_new(&x_va, N_VAL, N_COLS).unwrap();

        let make_es_cfg = |n_estimators: u32, patience: Option<u32>| {
            let mut cfg = BoostingConfig {
                objective: ObjectiveSpec::L2,
                n_estimators,
                learning_rate: 0.25,
                early_stopping_rounds: patience,
                ..BoostingConfig::default()
            };
            cfg.growth.policy = TreeGrowthPolicy::LeafWise {
                num_leaves: 16,
                max_depth: Some(6),
            };
            cfg.growth.min_child_samples = 4;
            cfg.regularization.reg_lambda = 0.1;
            cfg.parallelism.num_threads = Some(2);
            cfg
        };

        let es_model = GbdtBooster::new(make_es_cfg(150, Some(10)))
            .unwrap()
            .fit_row_major_f32_with_options(
                tr_view,
                &y_tr,
                FitOptions::new().with_eval_set(EvalSet::from_row_major_f32(va_view, &y_va)),
            )
            .unwrap();

        let best_iter = es_model
            .best_iteration()
            .expect("best_iteration must be Some");
        let best_score = es_model.best_score().expect("best_score must be Some");
        assert!(
            es_model.num_trees() < 150,
            "expected early stopping before 150 trees, got {}",
            es_model.num_trees()
        );
        assert_eq!(es_model.num_trees(), best_iter + 1);
        assert_eq!(es_model.eval_metrics().len(), best_iter + 1 + 10);
        assert_eq!(
            es_model.eval_metrics()[best_iter].loss.to_bits(),
            best_score.to_bits()
        );

        // 0-ULP parity between incremental eval_metrics[best_iter] and batch Rmse on truncated model.
        let pool = ThreadPool::new(2).unwrap();
        let raw_val_preds = es_model.predict_raw_row_major_f32(va_view).unwrap();
        let batch_rmse = metrics::Rmse
            .evaluate(&raw_val_preds, &EvalTargets::new(&y_va), &pool)
            .unwrap();
        assert_eq!(
            best_score.to_bits(),
            batch_rmse.to_bits(),
            "0-ULP parity mismatch: incremental best_score={best_score} vs batch={batch_rmse}"
        );

        // Retained-tree feature importance matches a fresh model trained for exact `best_iter + 1` rounds!
        let ref_model = GbdtBooster::new(make_es_cfg((best_iter + 1) as u32, None))
            .unwrap()
            .fit_row_major_f32(tr_view, &y_tr)
            .unwrap();
        assert_eq!(es_model.ensemble(), ref_model.ensemble());
        assert_eq!(
            es_model.feature_importance_split(),
            ref_model.feature_importance_split()
        );
        for (f, (&a, &b)) in es_model
            .feature_importance_gain()
            .iter()
            .zip(ref_model.feature_importance_gain())
            .enumerate()
        {
            assert_eq!(
                a.to_bits(),
                b.to_bits(),
                "truncated feature_importance_gain mismatch at feature {f}"
            );
        }

        // Also test EvalFeatures::Quantized matches EvalFeatures::Block bit-for-bit!
        let (tr_qds, mappers) = QuantizedDataset::from_row_major_f32(
            tr_view,
            &[FeatureKind::Numerical; N_COLS],
            &make_es_cfg(150, Some(10)).binning,
            &make_es_cfg(150, Some(10)).determinism,
            &pool,
        )
        .unwrap();
        let mut sq = arborsum_core::StreamingQuantizer::try_from_mappers(
            mappers.clone(),
            N_VAL,
            make_es_cfg(150, Some(10)).binning.sparse_threshold,
        )
        .unwrap();
        sq.push_pass2(RowBlockView::from(va_view), &pool).unwrap();
        let (va_qds, _) = sq.finish().unwrap();
        let es_q_model = GbdtBooster::new(make_es_cfg(150, Some(10)))
            .unwrap()
            .fit_quantized_with_pool(
                &tr_qds,
                &mappers,
                &y_tr,
                FitOptions::new().with_eval_set(EvalSet::from_quantized(&va_qds, &y_va)),
                &pool,
            )
            .unwrap();
        assert_models_bit_exact(&es_model, &es_q_model, "EvalFeatures::Block vs Quantized");

        // Multi-output MulticlassSoftmax (K=3) early stopping truncates cleanly to `(best_iter + 1) * 3`.
        let y_tr_mc: Vec<f32> = y_tr
            .iter()
            .map(|&v| {
                if v < -1.0 {
                    0.0
                } else if v < 1.0 {
                    1.0
                } else {
                    2.0
                }
            })
            .collect();
        let y_va_mc: Vec<f32> = y_va
            .iter()
            .map(|&v| {
                if v < -1.0 {
                    0.0
                } else if v < 1.0 {
                    1.0
                } else {
                    2.0
                }
            })
            .collect();
        let mut mc_cfg = make_es_cfg(120, Some(6));
        mc_cfg.objective = ObjectiveSpec::MulticlassSoftmax { num_classes: 3 };
        let mc_es = GbdtBooster::new(mc_cfg)
            .unwrap()
            .fit_row_major_f32_with_options(
                tr_view,
                &y_tr_mc,
                FitOptions::new().with_eval_set(EvalSet::from_row_major_f32(va_view, &y_va_mc)),
            )
            .unwrap();
        let mc_best = mc_es.best_iteration().unwrap();
        assert!(mc_es.num_trees() < 120 * 3);
        assert_eq!(mc_es.num_trees(), (mc_best + 1) * 3);
        let mc_raw_va = mc_es.predict_raw_row_major_f32(va_view).unwrap();
        let mc_batch = metrics::MulticlassLogLoss::new(3)
            .unwrap()
            .evaluate(&mc_raw_va, &EvalTargets::new(&y_va_mc), &pool)
            .unwrap();
        assert_eq!(
            mc_es.best_score().unwrap().to_bits(),
            mc_batch.to_bits(),
            "0-ULP multiclass early-stop metric mismatch"
        );
    }

    // M5-T25: 1T == NT (4T) 0-ULP Bit-for-Bit Determinism across the M5 feature matrix:
    // the 9 M5 objectives (all 12 built-in objectives are covered in `wave2b_parity_and_f64.rs`),
    // Fisher categoricals, GOSS, Monotone + Interaction constraints,
    // and incremental EvalSet early stopping (BinaryAuc, MulticlassLogLoss, NdcgAtK).
    #[test]
    fn m5_t25_1t_eq_4t_zero_ulp_determinism_across_all_m5_features() {
        let mut rng = arborsum_core::rng::Xoshiro256PlusPlus::from_seed(525);
        const N_TR: usize = 320;
        const N_VA: usize = 120;
        const N_COLS: usize = 8;

        let kinds = [
            FeatureKind::Numerical,
            FeatureKind::Numerical,
            FeatureKind::Categorical { cardinality: 12 },
            FeatureKind::Numerical,
            FeatureKind::Numerical,
            FeatureKind::Categorical { cardinality: 40 },
            FeatureKind::Numerical,
            FeatureKind::Numerical,
        ];

        let make_data = |n: usize, rng: &mut arborsum_core::rng::Xoshiro256PlusPlus| {
            let mut x = vec![0.0_f32; n * N_COLS];
            let mut y_reg = vec![0.0_f32; n];
            let mut y_pos = vec![0.0_f32; n];
            let mut y_bin = vec![0.0_f32; n];
            let mut y_mc = vec![0.0_f32; n];
            let mut y_rank = vec![0.0_f32; n];
            for r in 0..n {
                for c in 0..N_COLS {
                    x[r * N_COLS + c] = match kinds[c] {
                        FeatureKind::Numerical => {
                            if (r + c * 5) % 23 == 0 {
                                f32::NAN
                            } else {
                                (rng.next_f64() * 4.0 - 2.0) as f32
                            }
                        }
                        FeatureKind::Categorical { cardinality } => {
                            if (r + c) % 19 == 0 {
                                f32::NAN
                            } else {
                                (rng.next_usize_below(cardinality as usize)) as f32
                            }
                        }
                    };
                }
                let x0 = if x[r * N_COLS].is_nan() {
                    0.5
                } else {
                    f64::from(x[r * N_COLS])
                };
                let x1 = if x[r * N_COLS + 1].is_nan() {
                    -0.5
                } else {
                    f64::from(x[r * N_COLS + 1])
                };
                let c2 = if x[r * N_COLS + 2].is_nan() {
                    0.0
                } else {
                    f64::from(x[r * N_COLS + 2])
                };
                let (noise, _) = rng.next_normal_pair();
                let sig = 1.1 * x0 - 0.9 * x1
                    + if matches!((c2 as usize) % 3, 0) {
                        0.8
                    } else {
                        -0.4
                    }
                    + 0.5 * noise;
                y_reg[r] = sig as f32;
                y_pos[r] = (0.3 * sig).exp().clamp(0.05, 40.0) as f32;
                y_bin[r] = if sig > 0.0 { 1.0 } else { 0.0 };
                y_mc[r] = if sig < -1.0 {
                    0.0
                } else if sig < 0.0 {
                    1.0
                } else if sig < 1.0 {
                    2.0
                } else {
                    3.0
                };
                y_rank[r] = if sig < -1.0 {
                    0.0
                } else if sig < 0.0 {
                    1.0
                } else if sig < 1.0 {
                    2.0
                } else {
                    3.0
                };
            }
            (x, y_reg, y_pos, y_bin, y_mc, y_rank)
        };

        let (x_tr, y_tr_reg, y_tr_pos, y_tr_bin, y_tr_mc, y_tr_rank) = make_data(N_TR, &mut rng);
        let (x_va, y_va_reg, y_va_pos, y_va_bin, y_va_mc, y_va_rank) = make_data(N_VA, &mut rng);
        let tr_view = RowMajorView::try_new(&x_tr, N_TR, N_COLS).unwrap();
        let va_view = RowMajorView::try_new(&x_va, N_VA, N_COLS).unwrap();
        let groups_tr = vec![10_u32; N_TR / 10];
        let groups_va = vec![10_u32; N_VA / 10];

        let run_and_compare =
            |label: &str, mut base_cfg: BoostingConfig, y_tr: &[f32], opts: FitOptions<'_>| {
                base_cfg.determinism = DeterminismConfig {
                    seed: 202605,
                    deterministic: true,
                    deterministic_row_block_size: 64,
                };
                let mut cfg_1t = base_cfg.clone();
                cfg_1t.parallelism.num_threads = Some(1);
                let mut cfg_4t = base_cfg;
                cfg_4t.parallelism.num_threads = Some(4);

                let m1 = GbdtBooster::new(cfg_1t)
                    .unwrap()
                    .fit_row_major_f32_with_options(tr_view, y_tr, opts)
                    .unwrap();
                let m4 = GbdtBooster::new(cfg_4t)
                    .unwrap()
                    .fit_row_major_f32_with_options(tr_view, y_tr, opts)
                    .unwrap();

                assert_models_bit_exact(&m1, &m4, label);
                let p1 = m1.predict_row_major_f32(va_view).unwrap();
                let p4 = m4.predict_row_major_f32(va_view).unwrap();
                for (i, (&a, &b)) in p1.iter().zip(&p4).enumerate() {
                    assert_eq!(
                        a.to_bits(),
                        b.to_bits(),
                        "{label}: pred bit mismatch at {i}"
                    );
                }
            };

        let base_cfg = |obj: ObjectiveSpec| {
            let mut c = BoostingConfig {
                objective: obj,
                n_estimators: 8,
                learning_rate: 0.12,
                ..BoostingConfig::default()
            };
            c.growth.policy = TreeGrowthPolicy::LeafWise {
                num_leaves: 8,
                max_depth: Some(4),
            };
            c.growth.min_child_samples = 5;
            c
        };

        // The 9 M5 objectives + Fisher categoricals + EvalSet (full 12 objectives covered in
        // `tests/wave2b_parity_and_f64.rs`)!
        let opts_cat = FitOptions::new().with_feature_kinds(&kinds);
        run_and_compare(
            "L2+Cat",
            base_cfg(ObjectiveSpec::L2),
            &y_tr_reg,
            opts_cat.with_eval_set(EvalSet::from_row_major_f32(va_view, &y_va_reg)),
        );
        run_and_compare(
            "L1+Cat+Mono+Inter+GOSS",
            {
                let mut c = base_cfg(ObjectiveSpec::L1);
                c.goss = Some(arborsum_core::GossConfig {
                    top_rate: 0.25,
                    other_rate: 0.15,
                });
                c.monotone_constraints = Some(vec![1, -1, 0, 1, 0, 0, -1, 0]);
                c.interaction_constraints = Some(vec![vec![0, 1, 2], vec![3, 4, 5], vec![6, 7]]);
                c.regularization.reg_alpha = 0.2;
                c.regularization.path_smooth = 1.0;
                c
            },
            &y_tr_reg,
            opts_cat.with_eval_set(EvalSet::from_row_major_f32(va_view, &y_va_reg)),
        );
        run_and_compare(
            "Huber+Cat",
            base_cfg(ObjectiveSpec::Huber { delta: 1.0 }),
            &y_tr_reg,
            opts_cat.with_eval_set(EvalSet::from_row_major_f32(va_view, &y_va_reg)),
        );
        run_and_compare(
            "Quantile+Cat+Mono",
            {
                let mut c = base_cfg(ObjectiveSpec::Quantile { alpha: 0.3 });
                c.monotone_constraints = Some(vec![1, -1, 0, 0, 0, 0, 0, 0]);
                c
            },
            &y_tr_reg,
            opts_cat.with_eval_set(EvalSet::from_row_major_f32(va_view, &y_va_reg)),
        );
        run_and_compare(
            "Poisson+Cat",
            base_cfg(ObjectiveSpec::Poisson {
                max_delta_step: 0.7,
            }),
            &y_tr_pos,
            opts_cat.with_eval_set(EvalSet::from_row_major_f32(va_view, &y_va_pos)),
        );
        run_and_compare(
            "Tweedie+Cat",
            base_cfg(ObjectiveSpec::Tweedie {
                variance_power: 1.5,
            }),
            &y_tr_pos,
            opts_cat.with_eval_set(EvalSet::from_row_major_f32(va_view, &y_va_pos)),
        );
        run_and_compare(
            "BinaryLogLoss+Cat+BinaryAuc+ES",
            {
                let mut c = base_cfg(ObjectiveSpec::BinaryLogLoss);
                c.n_estimators = 16;
                c.early_stopping_rounds = Some(4);
                c
            },
            &y_tr_bin,
            opts_cat.with_eval_set(
                EvalSet::from_row_major_f32(va_view, &y_va_bin).with_metric(&metrics::BinaryAuc),
            ),
        );
        run_and_compare(
            "MulticlassSoftmax+Cat+GOSS+ES",
            {
                let mut c = base_cfg(ObjectiveSpec::MulticlassSoftmax { num_classes: 4 });
                c.n_estimators = 12;
                c.early_stopping_rounds = Some(4);
                c.goss = Some(arborsum_core::GossConfig {
                    top_rate: 0.3,
                    other_rate: 0.2,
                });
                c
            },
            &y_tr_mc,
            opts_cat.with_eval_set(EvalSet::from_row_major_f32(va_view, &y_va_mc)),
        );
        run_and_compare(
            "LambdaRank+Cat+NdcgAtK+ES",
            {
                let mut c = base_cfg(ObjectiveSpec::LambdaRank { ndcg_truncation: 5 });
                c.n_estimators = 12;
                c.early_stopping_rounds = Some(4);
                c
            },
            &y_tr_rank,
            opts_cat.with_groups(&groups_tr).with_eval_set(
                EvalSet::from_row_major_f32(va_view, &y_va_rank).with_groups(&groups_va),
            ),
        );
    }
}
