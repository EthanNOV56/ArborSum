//! ArborSum — Pure-Rust, CPU-first tree-model suite.
//!
//! `arborsum` is the L2 public facade crate unifying ArborSum's complete workspace under a single
//! `#![forbid(unsafe_code)]` entry point:
//!
//! - [`prelude`]: Ergonomic curated imports (`use arborsum::prelude::*;`) for everyday training,
//!   inference, serialization, and TreeSHAP explainability.
//! - [`core`]: L0 LinearSpan-backed numeric primitives (`FloatSlice`, `GradHess`, `GradHessF64`),
//!   structured [`ArborError`] / [`Result`], strict non-clamping configs (`GradHessPrecision`,
//!   `BoostingType`, `DartConfig`, `MultiOutputStrategy`, `TreeGrowthPolicy`), SIMD histogram
//!   kernels, streaming quantization & EFB, flat & symmetric oblivious tree IR ([`FlatTree`],
//!   [`ObliviousTree`], [`ObliviousSplit`], [`ObliviousLeafStat`], [`EnsembleTrees`],
//!   [`TreeEnsemble`]), leaf-ID routing, and tiled/sequential CPU inference.
//! - [`io`]: Zero-dependency `.arbor` binary (v3 envelope / v3 GBDT section with v1/v2 backward
//!   compatibility), strict RFC-8259 JSON, and bidirectional LightGBM `.txt` / XGBoost `.json`
//!   model codecs.
//! - [`gbdt`]: L1 histogram Gradient Boosted Decision Trees ([`GbdtBooster`], [`GbdtModel`],
//!   16 built-in objectives including `Gamma`, `MultiRMSE`, `MultiQuantile`, and `NormalNLL` +
//!   custom [`Objective`] / [`ObjectiveScratch`] / [`LeafRenewalContext`], 17 built-in metrics +
//!   custom [`Metric`] / [`EvalScratch`], `LeafWise`/`DepthWise`/`Oblivious` growth,
//!   `SeparateTrees`/`VectorLeaf` multi-output layouts, `Gbdt`/`Rf`/`Dart` boosting modes,
//!   incremental `fit_continue` & zero-copy `with_train_rows`, `f32`/`f64` targets and gradient
//!   precision, Fisher categoricals, GOSS, monotone & interaction constraints, `rtol` early
//!   stopping, pre-flight memory estimation, and pool-free sequential prediction).
//! - [`forest`]: L1 decision trees and forest ensembles — standalone CART ([`CartRegressor`],
//!   [`CartClassifier`]), bagged Random Forests ([`RandomForestRegressor`],
//!   [`RandomForestClassifier`]), ExtraTrees ([`ExtraTreesRegressor`], [`ExtraTreesClassifier`],
//!   both `Histogram` and `Exact`), continuous [`IsolationForest`], honest subsampling & leaf
//!   pruning ([`HonestConfig`]), clustered/stratified/paired half-sample sampling
//!   ([`SamplingStrategy`], [`TreeGroupProvenance`]), leaf membership & zero-allocation sparse
//!   kernel weights / weighted order-statistic quantiles ([`ForestLeafMembership`],
//!   [`KernelWeightsWorkspace`], [`SparseKernelWeights`], [`WeightedQuantileWorkspace`]), exact
//!   numerical splitting ([`SplitStrategy::Exact`]), and user-supplied custom exact & quantized
//!   histogram split rules ([`ExactSplitRule`], [`ExactCustomForestBuilder`],
//!   [`HistogramSplitRule`], [`NodeRelabeler`], [`HistogramCustomForestBuilder`]).
//! - [`shap`]: L1 universal TreeSHAP explainability operating on any [`TreeEnsemble`] (both
//!   greedy [`FlatTree`] and symmetric [`ObliviousTree`], scalar and multi-output vector-leaf) —
//!   exact $O(T L \lceil D/2 \rceil)$ Gauss-Legendre Linear TreeSHAP, $O(T L D^2)$ division-free
//!   Path-Dependent TreeSHAP, zero-allocation symmetric pairwise SHAP interactions
//!   ([`TreeShapExplainer::allocate_interaction_workspace`],
//!   [`TreeShapExplainer::explain_interactions_block_with_workspace_into`]), exact Interventional
//!   TreeSHAP, and empirical background-cover calibration.
//!
//! # Examples
//!
//! ## Train a Deterministic GBDT and Explain It with Exact Linear TreeSHAP
//!
//! ```
//! use arborsum::prelude::*;
//!
//! let n_rows = 64usize;
//! let n_cols = 3usize;
//! let mut x = vec![0.0_f32; n_rows * n_cols];
//! let mut y = vec![0.0_f32; n_rows];
//! for r in 0..n_rows {
//!     let x0 = (r as f32) / (n_rows as f32);
//!     let x1 = ((r * 7) % 13) as f32 / 13.0;
//!     x[r * n_cols] = x0;
//!     x[r * n_cols + 1] = x1;
//!     x[r * n_cols + 2] = 0.0; // constant dummy feature
//!     y[r] = 4.0 * x0 - 2.0 * x1;
//! }
//! let view = RowMajorView::try_new(&x, n_rows, n_cols)?;
//!
//! let cfg = BoostingConfig::l2()
//!     .with_n_estimators(16)
//!     .with_learning_rate(0.15)
//!     .with_leaf_wise(8, Some(4))
//!     .with_min_child_samples(4)
//!     .with_reg_lambda(1.0)
//!     .with_threads(1)
//!     .with_deterministic(true);
//!
//! let model = GbdtBooster::new(cfg)?.fit_row_major_f32(view, &y)?;
//! let explainer = TreeShapExplainer::from_ensemble(model.ensemble())?;
//!
//! let row = [0.75_f32, 0.25, 0.0];
//! let shap = explainer.explain_row_f32(&row)?;
//! let raw_pred = model.predict_row_raw_f32(&row)?;
//!
//! // Efficiency (Local Accuracy): sum(phi_j) + bias == f_raw(x).
//! assert!((shap.iter().sum::<f64>() - raw_pred).abs() < 1e-11);
//! // Dummy feature receives exact 0.0 attribution.
//! assert_eq!(shap[2], 0.0);
//! # Ok::<(), ArborError>(())
//! ```
//!
//! ## Random Forest with Out-of-Bag Scoring, Isolation Forest, and `.arbor` Serialization
//!
//! ```
//! use arborsum::prelude::*;
//!
//! let n_rows = 64usize;
//! let n_cols = 2usize;
//! let mut x = vec![0.0_f32; n_rows * n_cols];
//! let mut y = vec![0.0_f32; n_rows];
//! for r in 0..n_rows {
//!     let x0 = (r as f32 - 32.0) * 0.05;
//!     let x1 = ((r * 5) % 17) as f32 * 0.05;
//!     x[r * n_cols] = x0;
//!     x[r * n_cols + 1] = x1;
//!     y[r] = 2.0 * x0 + x1;
//! }
//! let view = RowMajorView::try_new(&x, n_rows, n_cols)?;
//!
//! let rf = RandomForestRegressor::new(
//!     RandomForestConfig::default()
//!         .with_n_trees(16)
//!         .with_max_depth(6)
//!         .with_oob_score(true)
//!         .with_threads(1)
//!         .with_seed(42),
//! )?
//! .fit_row_major_f32(view, &y)?;
//! assert!(rf.oob_score().is_some());
//!
//! // Any fitted ensemble serializes losslessly to `.arbor` v1 binary bytes.
//! let bytes = rf.ensemble().to_arbor_bytes();
//! let restored = TreeEnsemble::from_arbor_bytes(&bytes)?;
//! assert_eq!(
//!     rf.predict_row_f32(&[0.5, 0.2])?.to_bits(),
//!     restored.predict_row_f32(&[0.5, 0.2])?.to_bits(),
//! );
//!
//! // Continuous Isolation Forest shares the same `TreeEnsemble` IR.
//! let iso = IsolationForest::new(
//!     IsolationForestConfig::default()
//!         .with_n_trees(16)
//!         .with_max_samples(SubsampleSpec::Count(64))
//!         .with_threads(1)
//!         .with_seed(7),
//! )?
//! .fit_row_major_f32(view)?;
//! assert!(iso.anomaly_score_row_f32(&[20.0, 20.0])? > iso.anomaly_score_row_f32(&[0.0, 0.4])?);
//! # Ok::<(), ArborError>(())
//! ```

#![forbid(unsafe_code)]

pub use arborsum_core as core;
pub use arborsum_core::io;
pub use arborsum_forest as forest;
pub use arborsum_forest::{exact, histogram_custom, membership, sampling};
pub use arborsum_gbdt as gbdt;
pub use arborsum_gbdt::metrics;
pub use arborsum_shap as shap;

pub use arborsum_core::{
    ArborError, BinMapper, BinMappers, BinningConfig, BoostingConfig, BoostingType, BundledColumn,
    ChannelSample, ColMajorView, CpuTopology, CsrView, DartConfig, DeterminismConfig,
    EnsembleTrees, FeatureBundle, FeatureColumn, FeatureColumnMeta, FeatureKind, FlatTree,
    FloatSlice, FloatSliceIter, GossConfig, GradHess, GradHessF64, GradHessPrecision,
    KernelBackend, MAX_OBLIVIOUS_DEPTH, MultiOutputStrategy, ObjectiveSpec, ObliviousLeafStat,
    ObliviousSplit, ObliviousTree, ParallelBackend, ParallelMode, ParallelismConfig,
    PartitionBackend, PartitionColumn, PostTransform, QuantizedDataset, RegularizationConfig,
    Result, RowBlockView, RowMajorView, SplitDecision, SplitKind, SplitSufficientStatsF64,
    SubtractionStatus, SufficientStatsF64, TargetSlice, ThreadPool, TreeEnsemble, TreeGrowthConfig,
    TreeGrowthPolicy, WeightSlice, accum_channel_bundle_raw_contiguous,
    accum_channel_bundle_raw_indexed, accumulate_indexed_sums_f64, accumulate_leaf_stats_by_id_f64,
    accumulate_split_stats_f64, build_channel_bundle_histograms_contiguous,
    build_channel_bundle_histograms_indexed, build_channel_bundle_subfeature_histogram_indexed,
    build_channel_column_histogram_contiguous, build_channel_column_histogram_indexed,
    count_split_indices, gather_channel_values_indexed, in_outer_rayon_worker,
    is_in_parallel_worker, merge_channel_histograms_in_place, pack_channel_values_interleaved,
    partition_indices_into, reconstruct_channel_most_freq_bin, subtract_channel_histograms,
    subtract_channel_histograms_in_place, sum_channel_values_contiguous,
    sum_channel_values_indexed,
};
pub use arborsum_forest::{
    CartClassifier, CartConfig, CartRegressor, ClassificationCriterion, CustomFitError,
    ExactCustomForestBuilder, ExactCustomForestWorkspace, ExactForestWorkspace, ExactSplitRule,
    ExtraTreesClassifier, ExtraTreesConfig, ExtraTreesRegressor, FeatureHistogramView,
    FittedCartClassifier, FittedCartRegressor, FittedExactCustomForest, FittedExtraTreesClassifier,
    FittedExtraTreesRegressor, FittedHistogramCustomForest, FittedIsolationForest,
    FittedMultiChannelCustomForest, FittedRandomForestClassifier, FittedRandomForestRegressor,
    ForestConfig, ForestFitOptions, ForestLeafMembership, HistogramCustomFitError,
    HistogramCustomForestBuilder, HistogramCustomForestWorkspace, HistogramNodeContext,
    HistogramSplitChoice, HistogramSplitKind, HistogramSplitRule, HonestConfig,
    IdentityLeafMeanEstimator, IdentityRelabeler, IsolationForest, IsolationForestConfig,
    KernelWeightsWorkspace, LeafEstimationContext, LeafValueEstimator, MaxFeatures,
    MultiChannelCustomFitError, MultiChannelCustomForestBuilder, MultiChannelCustomForestWorkspace,
    MultiChannelFeatureHistogramView, MultiChannelFitResult, MultiChannelHistogramNodeContext,
    MultiChannelHistogramSplitRule, MultiChannelNodeRelabeler, NodeRelabeler, NodeSplitContext,
    NumericalSplitChoice, RandomForestClassifier, RandomForestConfig, RandomForestRegressor,
    RegressionCriterion, SamplingStrategy, SortedNumericalFeature, SparseKernelWeights,
    SplitStrategy, SubsampleSpec, TreeGroupProvenance, TreeSamplePlan, TreeSampleSplit,
    WeightedQuantileWorkspace, WeightedTargetsRelabeler,
};
pub use arborsum_gbdt::{
    BinaryAuc, BinaryLogLoss, BuiltinMetric, EarlyStopAction, EarlyStoppingTracker, EvalFeatures,
    EvalScratch, EvalSet, EvalTargets, FitOptions, GBDT_MODEL_JSON_FORMAT, GBDT_MODEL_JSON_VERSION,
    GBDT_SECTION_VERSION, GammaDeviance, GammaObjective, GbdtBooster, GbdtModel, HuberLoss,
    LeafRenewalContext, Mae, Mape, MapeObjective, Metric, MultiPinball, MultiQuantileObjective,
    MultiRmse, MultiRmseObjective, MulticlassError, MulticlassLogLoss, MulticlassOvaLogLoss,
    MulticlassOvaObjective, NdcgAtK, NormalNll, NormalNllObjective, Objective, ObjectiveScratch,
    PoissonDeviance, QuantileLoss, Rmse, TrainingMemoryEstimate, TrainingMetric, TrainingTargets,
    TweedieDeviance, XeNdcgObjective, estimate_quantized_training_memory, estimate_training_bytes,
    estimate_training_memory,
};
pub use arborsum_shap::{
    CoverSource, InterventionalTreeShapExplainer, ShapInteractionLayout, ShapOutputLayout,
    ShapWorkspace, TreeShapAlgorithm, TreeShapConfig, TreeShapExplainer,
};

/// Curated everyday imports for ArborSum GBDT, Forest ensembles, model I/O, and TreeSHAP.
///
/// Intentionally omits the single-parameter [`crate::Result`] alias so `use arborsum::prelude::*;`
/// never shadows [`std::result::Result`].
pub mod prelude {
    pub use crate::{
        ArborError, BinaryAuc, BinaryLogLoss, BinningConfig, BoostingConfig, BoostingType,
        CartClassifier, CartConfig, CartRegressor, ChannelSample, ClassificationCriterion,
        ColMajorView, CoverSource, CpuTopology, CsrView, CustomFitError, DartConfig,
        DeterminismConfig, EarlyStopAction, EarlyStoppingTracker, EnsembleTrees, EvalFeatures,
        EvalScratch, EvalSet, ExactCustomForestBuilder, ExactCustomForestWorkspace,
        ExactForestWorkspace, ExactSplitRule, ExtraTreesClassifier, ExtraTreesConfig,
        ExtraTreesRegressor, FeatureHistogramView, FeatureKind, FitOptions, FittedCartClassifier,
        FittedCartRegressor, FittedExactCustomForest, FittedExtraTreesClassifier,
        FittedExtraTreesRegressor, FittedHistogramCustomForest, FittedIsolationForest,
        FittedMultiChannelCustomForest, FittedRandomForestClassifier, FittedRandomForestRegressor,
        FlatTree, FloatSlice, ForestConfig, ForestFitOptions, ForestLeafMembership, GammaDeviance,
        GammaObjective, GbdtBooster, GbdtModel, GossConfig, GradHess, GradHessF64,
        GradHessPrecision, HistogramCustomFitError, HistogramCustomForestBuilder,
        HistogramCustomForestWorkspace, HistogramNodeContext, HistogramSplitChoice,
        HistogramSplitKind, HistogramSplitRule, HonestConfig, HuberLoss, IdentityLeafMeanEstimator,
        IdentityRelabeler, InterventionalTreeShapExplainer, IsolationForest, IsolationForestConfig,
        KernelBackend, KernelWeightsWorkspace, LeafEstimationContext, LeafRenewalContext,
        LeafValueEstimator, MAX_OBLIVIOUS_DEPTH, Mae, Mape, MapeObjective, MaxFeatures, Metric,
        MultiChannelCustomFitError, MultiChannelCustomForestBuilder,
        MultiChannelCustomForestWorkspace, MultiChannelFeatureHistogramView, MultiChannelFitResult,
        MultiChannelHistogramNodeContext, MultiChannelHistogramSplitRule,
        MultiChannelNodeRelabeler, MultiOutputStrategy, MultiPinball, MultiQuantileObjective,
        MultiRmse, MultiRmseObjective, MulticlassError, MulticlassLogLoss, MulticlassOvaLogLoss,
        MulticlassOvaObjective, NdcgAtK, NodeRelabeler, NodeSplitContext, NormalNll,
        NormalNllObjective, NumericalSplitChoice, Objective, ObjectiveScratch, ObjectiveSpec,
        ObliviousLeafStat, ObliviousSplit, ObliviousTree, ParallelBackend, ParallelMode,
        ParallelismConfig, PartitionBackend, PartitionColumn, PoissonDeviance, PostTransform,
        QuantileLoss, RandomForestClassifier, RandomForestConfig, RandomForestRegressor,
        RegressionCriterion, RegularizationConfig, Rmse, RowBlockView, RowMajorView,
        SamplingStrategy, ShapInteractionLayout, ShapOutputLayout, ShapWorkspace,
        SortedNumericalFeature, SparseKernelWeights, SplitDecision, SplitKind, SplitStrategy,
        SplitSufficientStatsF64, SubsampleSpec, SubtractionStatus, SufficientStatsF64, TargetSlice,
        ThreadPool, TrainingMemoryEstimate, TreeEnsemble, TreeGroupProvenance, TreeGrowthConfig,
        TreeGrowthPolicy, TreeSamplePlan, TreeSampleSplit, TreeShapAlgorithm, TreeShapConfig,
        TreeShapExplainer, TweedieDeviance, WeightSlice, WeightedQuantileWorkspace,
        WeightedTargetsRelabeler, XeNdcgObjective, accumulate_indexed_sums_f64,
        accumulate_leaf_stats_by_id_f64, accumulate_split_stats_f64, count_split_indices,
        estimate_quantized_training_memory, estimate_training_bytes, estimate_training_memory,
        partition_indices_into,
    };
}

/// Semantic version of the ArborSum workspace crate.
pub const VERSION: &str = env!("CARGO_PKG_VERSION");
