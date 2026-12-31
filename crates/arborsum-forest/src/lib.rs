//! Decision tree and forest ensemble algorithms for ArborSum.
//!
//! `arborsum-forest` is a 100% safe-Rust (`#![forbid(unsafe_code)]`) L1
//! crate built strictly atop `arborsum-core`. It implements four production tree-ensemble families
//! that emit native [`arborsum_core::TreeEnsemble`] models compatible with `.arbor` v1 / JSON /
//! LightGBM / XGBoost codecs and TreeSHAP explainers:
//!
//! - **CART ([`CartRegressor`], [`CartClassifier`]):** Standalone histogram-accelerated regression
//!   and binary/multiclass (`Gini` & base-2 `Entropy`) decision trees with intra-tree parallelism,
//!   exact Fisher/Breiman categorical partitioning, and native `NaN` routing.
//! - **Random Forest ([`RandomForestRegressor`], [`RandomForestClassifier`]):** Tree-parallel
//!   bagged ensembles (Breiman 2001) featuring monotone `DoubleIndexBuf` multinomial bootstrapping,
//!   adaptive dual-path `mtry` vs smaller-child subtraction, exact row-parallel `0`-ULP Out-of-Bag
//!   (OOB) predictions & scores, and normalized Mean Decrease in Impurity (MDI) importances.
//! - **ExtraTrees ([`ExtraTreesRegressor`], [`ExtraTreesClassifier`]):** Extremely Randomized Trees
//!   (Geurts, Ernst & Wehenkel 2006) supporting `n_random_splits >= 1` uniform continuous bin cuts
//!   and exact uniform proper-subset categorical partitions.
//! - **Isolation Forest ([`IsolationForest`]):** Continuous raw-float anomaly detection (Liu, Ting
//!   & Zhou 2008) with an exact compile-time 65-entry harmonic LUT + Euler-Maclaurin $c(n)$
//!   normalizer and direct [`arborsum_core::FlatTree`] mean-path-length inference.
//!
//! # Key Guarantees
//!
//! - **Cancellation-Free MSE:** Centers targets by exact `f64` global weighted mean $\bar{y}_0$
//!   before `f32` `GradHess` packing and evaluates factored
//!   $\Delta I = \frac{W_L W_R}{W_{\text{root}} W_P}(\mu_L - \mu_R)^2 \ge 0$.
//! - **Bit-Exact `0`-ULP `1T == NT` Determinism:** Independent per-tree PRNG streams and
//!   row-parallel OOB evaluation guarantee identical models, predictions, OOB scores, and MDI
//!   vectors across `1T`, `2T`, `4T`, and `8T`.
//! - **Zero-Allocation Hot Loops:** Pre-allocated per-thread workspaces ([`ForestBuilderWorkspace`],
//!   [`IsolationBuilderWorkspace`]) and `*_into` batch predictors execute zero heap allocations.
//!
//! # Examples
//!
//! ## Random Forest Regression with Out-of-Bag Scoring
//!
//! ```rust
//! use arborsum_core::RowMajorView;
//! use arborsum_forest::{MaxFeatures, RandomForestConfig, RandomForestRegressor};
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
//!     x[r * n_cols + 2] = 0.25;
//!     y[r] = 4.0 * x0 - 2.0 * x1;
//! }
//! let view = RowMajorView::try_new(&x, n_rows, n_cols)?;
//!
//! let cfg = RandomForestConfig::default()
//!     .with_n_trees(16)
//!     .with_max_depth(6)
//!     .with_max_features(MaxFeatures::All)
//!     .with_oob_score(true)
//!     .with_threads(2)
//!     .with_seed(42);
//!
//! let model = RandomForestRegressor::new(cfg)?.fit_row_major_f32(view, &y)?;
//! assert!(model.oob_score().is_some());
//! let pred = model.predict_row_f32(&[0.5, 0.5, 0.25])?;
//! assert!(pred.is_finite());
//! # Ok::<(), arborsum_core::ArborError>(())
//! ```
//!
//! ## Continuous Isolation Forest Anomaly Detection
//!
//! ```rust
//! use arborsum_core::RowMajorView;
//! use arborsum_forest::{IsolationForest, IsolationForestConfig, SubsampleSpec};
//!
//! let mut data = Vec::with_capacity(64 * 2);
//! for i in 0..60 {
//!     let v = (i as f32 - 30.0) * 0.02;
//!     data.push(v);
//!     data.push(-v);
//! }
//! // Inject 4 extreme outliers far from the cluster.
//! for _ in 0..4 {
//!     data.push(25.0);
//!     data.push(-25.0);
//! }
//! let view = RowMajorView::try_new(&data, 64, 2)?;
//!
//! let cfg = IsolationForestConfig::default()
//!     .with_n_trees(32)
//!     .with_max_samples(SubsampleSpec::Count(64))
//!     .with_contamination(0.0625)
//!     .with_seed(7);
//!
//! let model = IsolationForest::new(cfg)?.fit_row_major_f32(view)?;
//! let normal_score = model.anomaly_score_row_f32(&[0.0, 0.0])?;
//! let outlier_score = model.anomaly_score_row_f32(&[25.0, -25.0])?;
//! assert!(outlier_score > normal_score);
//! # Ok::<(), arborsum_core::ArborError>(())
//! ```

#![forbid(unsafe_code)]

pub mod builder;
pub mod config;
pub mod exact;
pub mod histogram_custom;
pub mod impurity;
pub mod isolation;
pub mod membership;
pub mod models;
pub mod sampling;

pub use arborsum_core::{
    ArborError, BinMappers, BinningConfig, ColMajorView, CsrView, DeterminismConfig, FeatureKind,
    FlatTree, FloatSlice, GradHessPrecision, ParallelismConfig, PostTransform, QuantizedDataset,
    Result, RowBlockView, RowMajorView, TargetSlice, ThreadPool, TreeEnsemble, WeightSlice,
};

pub use builder::{CompiledForestTreeBuf, ForestBuilderWorkspace};
pub use config::{
    CartConfig, ClassificationCriterion, ExtraTreesConfig, ForestConfig, ForestFitOptions,
    HonestConfig, IsolationForestConfig, MAX_FOREST_DEPTH, MaxFeatures, RandomForestConfig,
    RegressionCriterion, SamplingStrategy, SplitStrategy, SubsampleSpec,
};
pub use exact::{
    CustomFitError, ExactCustomForestBuilder, ExactCustomForestWorkspace, ExactForestWorkspace,
    ExactSplitRule, FittedExactCustomForest, NodeSplitContext, NumericalSplitChoice,
    SortedNumericalFeature, TreeSampleSplit,
};
pub use histogram_custom::{
    FeatureHistogramView, FittedHistogramCustomForest, FittedMultiChannelCustomForest,
    HistogramCustomFitError, HistogramCustomForestBuilder, HistogramCustomForestWorkspace,
    HistogramNodeContext, HistogramSplitChoice, HistogramSplitKind, HistogramSplitRule,
    IdentityLeafMeanEstimator, IdentityRelabeler, LeafEstimationContext, LeafValueEstimator,
    MultiChannelCustomFitError, MultiChannelCustomForestBuilder, MultiChannelCustomForestWorkspace,
    MultiChannelFeatureHistogramView, MultiChannelFitResult, MultiChannelHistogramNodeContext,
    MultiChannelHistogramSplitRule, MultiChannelNodeRelabeler, NodeRelabeler,
    WeightedTargetsRelabeler,
};
pub use impurity::{
    MAX_FOREST_CLASSES, MAX_RAW_CAT_BITSET_ID, MIN_SPLIT_GAIN_EPS, binary_entropy_ln_split_gain,
    binary_entropy_split_gain, binary_gini_split_gain, binary_weighted_entropy,
    binary_weighted_entropy_ln, bitset_contains, encode_raw_categorical_bitset, mse_split_gain,
    multiclass_entropy_ln_split_gain, multiclass_entropy_split_gain, multiclass_gini_split_gain,
    multiclass_weighted_entropy, multiclass_weighted_entropy_ln,
};
pub use isolation::{
    FittedIsolationForest, IsolationBuilderWorkspace, IsolationForest,
    anomaly_score_from_mean_path, average_path_length,
};
pub use membership::{
    ForestLeafMembership, KernelWeightsWorkspace, SparseKernelWeights, WeightedQuantileWorkspace,
};
pub use models::{
    CartClassifier, CartRegressor, ExtraTreesClassifier, ExtraTreesRegressor, FittedCartClassifier,
    FittedCartRegressor, FittedExtraTreesClassifier, FittedExtraTreesRegressor,
    FittedRandomForestClassifier, FittedRandomForestRegressor, RandomForestClassifier,
    RandomForestRegressor,
};
pub use sampling::{TreeGroupProvenance, TreeSamplePlan};

#[cfg(test)]
mod tests {
    use super::*;
    use arborsum_core::{
        ColMajorView, CsrView, SyntheticDataset, SyntheticSpec, WorkloadKind, WorkloadScale,
        Xoshiro256PlusPlus,
    };

    fn assert_send_sync<T: Send + Sync>() {}

    #[test]
    fn all_public_forest_types_are_send_and_sync() {
        assert_send_sync::<CartRegressor>();
        assert_send_sync::<FittedCartRegressor>();
        assert_send_sync::<CartClassifier>();
        assert_send_sync::<FittedCartClassifier>();
        assert_send_sync::<RandomForestRegressor>();
        assert_send_sync::<FittedRandomForestRegressor>();
        assert_send_sync::<RandomForestClassifier>();
        assert_send_sync::<FittedRandomForestClassifier>();
        assert_send_sync::<ExtraTreesRegressor>();
        assert_send_sync::<FittedExtraTreesRegressor>();
        assert_send_sync::<ExtraTreesClassifier>();
        assert_send_sync::<FittedExtraTreesClassifier>();
        assert_send_sync::<IsolationForest>();
        assert_send_sync::<FittedIsolationForest>();
        assert_send_sync::<FittedExactCustomForest>();
        assert_send_sync::<FittedHistogramCustomForest>();
        assert_send_sync::<FittedMultiChannelCustomForest>();
        assert_send_sync::<MultiChannelCustomForestBuilder>();
        assert_send_sync::<IdentityLeafMeanEstimator<'static>>();
        assert_send_sync::<WeightedTargetsRelabeler<'static>>();
        assert_send_sync::<ForestLeafMembership>();
        assert_send_sync::<KernelWeightsWorkspace>();
        assert_send_sync::<SparseKernelWeights>();
        assert_send_sync::<WeightedQuantileWorkspace>();
        assert_send_sync::<SamplingStrategy>();
        assert_send_sync::<TreeGroupProvenance>();
        assert_send_sync::<TreeSamplePlan>();
        assert_send_sync::<IdentityRelabeler>();
        assert_send_sync::<ExactForestWorkspace>();
    }

    fn r2_score(preds: &[f64], targets: &[f32]) -> f64 {
        let n = targets.len() as f64;
        let mean = targets.iter().map(|&y| f64::from(y)).sum::<f64>() / n;
        let ss_res: f64 = preds
            .iter()
            .zip(targets)
            .map(|(&p, &y)| {
                let d = f64::from(y) - p;
                d * d
            })
            .sum();
        let ss_tot: f64 = targets
            .iter()
            .map(|&y| {
                let d = f64::from(y) - mean;
                d * d
            })
            .sum();
        1.0 - ss_res / ss_tot
    }

    fn accuracy_u32(preds: &[u32], targets: &[f32]) -> f64 {
        let correct = preds
            .iter()
            .zip(targets)
            .filter(|&(&p, &y)| p == (y as u32))
            .count();
        (correct as f64) / (targets.len() as f64)
    }

    fn roc_auc(scores: &[f64], is_pos: &[bool]) -> f64 {
        let mut pairs: Vec<(f64, bool)> =
            scores.iter().copied().zip(is_pos.iter().copied()).collect();
        pairs.sort_by(|a, b| a.0.total_cmp(&b.0));
        let mut rank_sum = 0.0_f64;
        let mut n_pos = 0usize;
        let mut n_neg = 0usize;
        let mut i = 0usize;
        while i < pairs.len() {
            let mut j = i + 1;
            while j < pairs.len() && pairs[j].0 == pairs[i].0 {
                j += 1;
            }
            let avg_rank = 0.5 * ((i + 1 + j) as f64);
            for &(_, pos) in &pairs[i..j] {
                if pos {
                    rank_sum += avg_rank;
                    n_pos += 1;
                } else {
                    n_neg += 1;
                }
            }
            i = j;
        }
        (rank_sum - (n_pos * (n_pos + 1)) as f64 / 2.0) / ((n_pos * n_neg) as f64)
    }

    fn make_multiclass_dataset(
        n_rows: usize,
        n_cols: usize,
        n_classes: usize,
        seed: u64,
    ) -> (Vec<f32>, Vec<f32>) {
        let mut rng = Xoshiro256PlusPlus::from_seed(seed);
        let mut x = vec![0.0_f32; n_rows * n_cols];
        let mut y = vec![0.0_f32; n_rows];
        for r in 0..n_rows {
            let cls = r % n_classes;
            let angle = (cls as f64) * (2.0 * core::f64::consts::PI / (n_classes as f64));
            let cx = 2.6 * angle.cos();
            let cy = 2.6 * angle.sin();
            let (z0, z1) = rng.next_normal_pair();
            x[r * n_cols] = (cx + 0.65 * z0) as f32;
            x[r * n_cols + 1] = (cy + 0.65 * z1) as f32;
            for c in 2..n_cols {
                let (zn, _) = rng.next_normal_pair();
                x[r * n_cols + c] = zn as f32;
            }
            y[r] = cls as f32;
        }
        (x, y)
    }

    // M7-T01: Strict non-clamping validation across all configuration structs, enums,
    // conversions, and fluent builders.
    #[test]
    fn m7_t01_strict_non_clamping_config_validation_and_conversions() {
        // Default configs validate cleanly.
        assert!(ForestConfig::default().validate().is_ok());
        assert!(CartConfig::default().validate().is_ok());
        assert!(RandomForestConfig::default().validate().is_ok());
        assert!(ExtraTreesConfig::default().validate().is_ok());
        assert!(IsolationForestConfig::default().validate().is_ok());

        // From<ForestConfig> conversions preserve fields without silent clamping.
        let fc = ForestConfig::default()
            .with_n_trees(25)
            .with_max_depth(8)
            .with_min_samples_leaf(3)
            .with_max_features(4)
            .with_threads(2)
            .with_seed(99)
            .with_deterministic(true);
        assert!(fc.validate().is_ok());
        let rf_from_fc = RandomForestConfig::from(fc);
        assert_eq!(rf_from_fc.n_trees, 25);
        assert_eq!(rf_from_fc.max_depth, Some(8));
        assert_eq!(rf_from_fc.min_samples_leaf, 3);
        assert_eq!(rf_from_fc.max_features, Some(MaxFeatures::Count(4)));
        assert_eq!(rf_from_fc.parallelism.num_threads, Some(2));
        assert_eq!(rf_from_fc.determinism.seed, 99);
        assert!(rf_from_fc.determinism.deterministic);
        assert!(rf_from_fc.validate().is_ok());

        let cart_from_fc = CartConfig::from(fc);
        assert_eq!(cart_from_fc.max_depth, Some(8));
        assert_eq!(cart_from_fc.min_samples_leaf, 3);
        assert_eq!(cart_from_fc.max_features, MaxFeatures::Count(4));
        assert!(cart_from_fc.validate().is_ok());

        // MaxFeatures validation & resolution.
        for bad in [
            MaxFeatures::Count(0),
            MaxFeatures::Fraction(0.0),
            MaxFeatures::Fraction(-0.1),
            MaxFeatures::Fraction(1.01),
            MaxFeatures::Fraction(f64::NAN),
            MaxFeatures::Fraction(f64::INFINITY),
        ] {
            assert!(matches!(
                bad.validate(),
                Err(ArborError::InvalidConfig {
                    field: "max_features",
                    ..
                })
            ));
        }
        assert_eq!(MaxFeatures::All.resolve(16).unwrap(), 16);
        assert_eq!(MaxFeatures::Sqrt.resolve(16).unwrap(), 4);
        assert_eq!(MaxFeatures::Log2.resolve(16).unwrap(), 4);
        assert_eq!(MaxFeatures::Fraction(0.25).resolve(16).unwrap(), 4);
        assert_eq!(MaxFeatures::Count(50).resolve(16).unwrap(), 16);

        // SubsampleSpec validation & resolution.
        for bad in [
            SubsampleSpec::Count(0),
            SubsampleSpec::Fraction(0.0),
            SubsampleSpec::Fraction(-0.5),
            SubsampleSpec::Fraction(1.5),
            SubsampleSpec::Fraction(f64::NAN),
            SubsampleSpec::Fraction(f64::NEG_INFINITY),
        ] {
            assert!(matches!(
                bad.validate(),
                Err(ArborError::InvalidConfig {
                    field: "max_samples",
                    ..
                })
            ));
        }
        assert_eq!(SubsampleSpec::Count(256).resolve(100, true).unwrap(), 100);
        assert!(matches!(
            SubsampleSpec::Count(256).resolve(100, false),
            Err(ArborError::InvalidConfig {
                field: "max_samples",
                ..
            })
        ));
        assert_eq!(
            SubsampleSpec::Fraction(0.5).resolve(100, false).unwrap(),
            50
        );

        // CartConfig accepts max_depth = Some(0) and rejects > MAX_FOREST_DEPTH.
        assert!(CartConfig::default().with_max_depth(0).validate().is_ok());
        assert!(matches!(
            CartConfig::default()
                .with_max_depth(MAX_FOREST_DEPTH + 1)
                .validate(),
            Err(ArborError::InvalidConfig {
                field: "max_depth",
                ..
            })
        ));
        assert!(matches!(
            CartConfig::default().with_min_samples_split(1).validate(),
            Err(ArborError::InvalidConfig {
                field: "min_samples_split",
                ..
            })
        ));
        assert!(matches!(
            CartConfig::default().with_min_samples_leaf(0).validate(),
            Err(ArborError::InvalidConfig {
                field: "min_samples_leaf",
                ..
            })
        ));
        for bad_imp in [-1e-9, f64::NAN, f64::INFINITY] {
            assert!(matches!(
                CartConfig::default()
                    .with_min_impurity_decrease(bad_imp)
                    .validate(),
                Err(ArborError::InvalidConfig {
                    field: "min_impurity_decrease",
                    ..
                })
            ));
        }

        // RandomForestConfig rejections.
        assert!(matches!(
            RandomForestConfig::default().with_n_trees(0).validate(),
            Err(ArborError::InvalidConfig {
                field: "n_trees",
                ..
            })
        ));
        assert!(matches!(
            RandomForestConfig::default()
                .with_bootstrap(false)
                .with_oob_score(true)
                .validate(),
            Err(ArborError::InvalidConfig {
                field: "oob_score",
                ..
            })
        ));
        assert!(matches!(
            RandomForestConfig::default().with_threads(0).validate(),
            Err(ArborError::InvalidConfig {
                field: "num_threads",
                ..
            })
        ));

        // ExtraTreesConfig rejections.
        assert!(matches!(
            ExtraTreesConfig::default()
                .with_n_random_splits(0)
                .validate(),
            Err(ArborError::InvalidConfig {
                field: "n_random_splits",
                ..
            })
        ));
        assert!(matches!(
            ExtraTreesConfig::default().with_oob_score(true).validate(),
            Err(ArborError::InvalidConfig {
                field: "oob_score",
                ..
            })
        ));
        // Valid ExtraTrees OOB via subsampling without replacement (`Fraction(0.75)`).
        assert!(
            ExtraTreesConfig::default()
                .with_bootstrap(false)
                .with_max_samples(SubsampleSpec::Fraction(0.75))
                .with_oob_score(true)
                .validate()
                .is_ok()
        );

        // IsolationForestConfig rejections.
        assert!(matches!(
            IsolationForestConfig::default().with_n_trees(0).validate(),
            Err(ArborError::InvalidConfig {
                field: "n_trees",
                ..
            })
        ));
        for bad_c in [0.0, -0.05, 0.5001, 1.0, f64::NAN, f64::INFINITY] {
            assert!(matches!(
                IsolationForestConfig::default()
                    .with_contamination(bad_c)
                    .validate(),
                Err(ArborError::InvalidConfig {
                    field: "contamination",
                    ..
                })
            ));
        }
    }

    // M7-T02: Centered MSE variance-reduction cancellation immunity (`M7-Trap-FOR-01`).
    #[test]
    fn m7_t02_centered_mse_cancellation_immunity_at_1e8_shift() {
        let n_rows = 256usize;
        let n_cols = 4usize;
        let mut rng = Xoshiro256PlusPlus::from_seed(702);
        let mut x = vec![0.0_f32; n_rows * n_cols];
        let mut y_base = vec![0.0_f32; n_rows];
        let mut y_shifted = vec![0.0_f32; n_rows];
        let shift = 1.0e8_f64;

        // Use exact multiples of 16.0 so `y_base + 1e8` is represented with 0 rounding loss in f32!
        for r in 0..n_rows {
            let x0 = (rng.next_f64() * 2.0 - 1.0) as f32;
            let x1 = (rng.next_f64() * 2.0 - 1.0) as f32;
            x[r * n_cols] = x0;
            x[r * n_cols + 1] = x1;
            x[r * n_cols + 2] = (rng.next_f64() * 2.0 - 1.0) as f32;
            x[r * n_cols + 3] = (rng.next_f64() * 2.0 - 1.0) as f32;

            let signal_bin = if x0 < 0.0 {
                if x1 < 0.0 { -48.0 } else { -16.0 }
            } else if x1 < 0.0 {
                16.0
            } else {
                48.0
            };
            y_base[r] = signal_bin as f32;
            y_shifted[r] = (signal_bin + shift) as f32;
            assert_eq!(f64::from(y_shifted[r]) - shift, f64::from(y_base[r]));
        }

        let view = RowMajorView::try_new(&x, n_rows, n_cols).unwrap();
        let cart_cfg = CartConfig::default()
            .with_max_depth(5)
            .with_threads(2)
            .with_seed(702);
        let m_base = CartRegressor::new(cart_cfg)
            .unwrap()
            .fit_row_major_f32(view, &y_base)
            .unwrap();
        let m_shift = CartRegressor::new(cart_cfg)
            .unwrap()
            .fit_row_major_f32(view, &y_shifted)
            .unwrap();

        // Identical tree split structure!
        let nodes_base = m_base.ensemble().flat_trees().unwrap()[0].nodes();
        let nodes_shift = m_shift.ensemble().flat_trees().unwrap()[0].nodes();
        assert_eq!(nodes_base.len(), nodes_shift.len());
        for (nb, ns) in nodes_base.iter().zip(nodes_shift.iter()) {
            assert_eq!(nb.is_leaf(), ns.is_leaf());
            if !nb.is_leaf() {
                assert_eq!(nb.feature, ns.feature);
                assert_eq!(nb.threshold().to_bits(), ns.threshold().to_bits());
                assert_eq!(nb.left_child, ns.left_child);
                assert_eq!(nb.right_child(), ns.right_child());
            }
        }

        // Predictions shifted by exactly +1e8 (relative error << 1e-6).
        let p_base = m_base.predict_row_major_f32(view).unwrap();
        let p_shift = m_shift.predict_row_major_f32(view).unwrap();
        for (i, (&pb, &ps)) in p_base.iter().zip(&p_shift).enumerate() {
            let expected = pb + shift;
            let rel_err = (ps - expected).abs() / shift;
            assert!(
                rel_err < 1e-12,
                "row {i}: expected {expected}, got {ps}, rel_err={rel_err}"
            );
        }

        // Also verify direct `mse_split_gain` non-negativity and exactness under 1e8 shift
        // (at 1e8, 1 ULP in f64 is 1.49e-8, whereas naive S_L^2/W_L + S_R^2/W_R - S_P^2/W_P
        // completely collapses to O(128.0) garbage).
        let g = mse_split_gain(
            1.0e10 + 10.0,
            100.0,
            1.0e10 - 10.0,
            100.0,
            200.0,
            1.0 / 200.0,
        );
        assert!((g - 0.01).abs() < 1e-6, "expected ~0.01, got {g}");
        let g_centered = mse_split_gain(10.0, 100.0, -10.0, 100.0, 200.0, 1.0 / 200.0);
        assert!(
            (g_centered - 0.01).abs() < 1e-15,
            "expected exact 0.01, got {g_centered}"
        );
    }

    // M7-T03: CART Regressor & Classifier (`Gini` & `Entropy`, `K=2` & `K=4`), sample weights,
    // hyperparameter bounds, and Fisher / exact 2^(m-1) categorical + NaN routing parity.
    #[test]
    fn m7_t03_cart_exact_recovery_weights_categorical_and_nan_routing() {
        // 1. Piecewise-constant regression recovery with NaN + categorical feature.
        let n_rows = 300usize;
        let n_cols = 3usize;
        let mut x = vec![0.0_f32; n_rows * n_cols];
        let mut y_reg = vec![0.0_f32; n_rows];
        let mut y_bin = vec![0.0_f32; n_rows];
        let mut y_mc = vec![0.0_f32; n_rows];

        for r in 0..n_rows {
            let cat = (r % 6) as u32;
            let is_nan = r % 15 == 0;
            let x0 = if is_nan {
                f32::NAN
            } else if r % 2 == 0 {
                -2.0
            } else {
                2.0
            };
            x[r * n_cols] = x0;
            x[r * n_cols + 1] = cat as f32;
            x[r * n_cols + 2] = (r % 5) as f32;

            // True function depends on categorical subset {1, 4} and x0 (including NaN).
            let cat_hi = matches!(cat, 1 | 4);
            let reg_val = match (is_nan, x0 < 0.0, cat_hi) {
                (true, _, true) => 12.0_f32,
                (true, _, false) => -12.0_f32,
                (false, true, true) => 5.0_f32,
                (false, true, false) => -5.0_f32,
                (false, false, true) => 20.0_f32,
                (false, false, false) => 1.0_f32,
            };
            y_reg[r] = reg_val;
            y_bin[r] = if reg_val > 2.0 { 1.0 } else { 0.0 };
            y_mc[r] = match (is_nan, cat_hi, x0 < 0.0) {
                (true, _, _) => 3.0,
                (false, true, true) => 0.0,
                (false, true, false) => 1.0,
                (false, false, _) => 2.0,
            };
        }
        let kinds = [
            FeatureKind::Numerical,
            FeatureKind::Categorical { cardinality: 8 },
            FeatureKind::Numerical,
        ];
        let view = RowMajorView::try_new(&x, n_rows, n_cols).unwrap();

        let cart_reg = CartRegressor::new(CartConfig::default().with_max_depth(6).with_threads(2))
            .unwrap()
            .fit_block(
                RowBlockView::from(view),
                &y_reg,
                ForestFitOptions::new().with_feature_kinds(&kinds),
            )
            .unwrap();
        let preds_reg = cart_reg.predict_row_major_f32(view).unwrap();
        let r2 = r2_score(&preds_reg, &y_reg);
        assert!(r2 > 0.999, "expected exact CART R^2 > 0.999, got {r2}");
        assert!(cart_reg.ensemble().flat_trees().unwrap()[0].has_categorical_splits());

        // Test rare/unseen category routing (category 7 never seen in training) + NaN without error.
        let unseen_pred = cart_reg.predict_row_f32(&[f32::NAN, 7.0, 0.0]).unwrap();
        assert!(unseen_pred.is_finite());

        // 2. Binary & Multiclass (K=4) CART across both Gini and Entropy criteria.
        for criterion in [
            ClassificationCriterion::Gini,
            ClassificationCriterion::Entropy,
        ] {
            let clf_bin = CartClassifier::new(
                CartConfig::default().with_max_depth(6).with_threads(2),
                criterion,
            )
            .unwrap()
            .fit_block(
                RowBlockView::from(view),
                &y_bin,
                ForestFitOptions::new().with_feature_kinds(&kinds),
            )
            .unwrap();
            let acc_bin = accuracy_u32(&clf_bin.predict_class_row_major_f32(view).unwrap(), &y_bin);
            assert!(
                (acc_bin - 1.0).abs() < 1e-12,
                "expected exact binary CART accuracy 1.0 ({criterion:?}), got {acc_bin}"
            );

            let clf_mc = CartClassifier::new(
                CartConfig::default().with_max_depth(6).with_threads(2),
                criterion,
            )
            .unwrap()
            .fit_block(
                RowBlockView::from(view),
                &y_mc,
                ForestFitOptions::new().with_feature_kinds(&kinds),
            )
            .unwrap();
            assert_eq!(clf_mc.num_classes(), 4);
            assert_eq!(clf_mc.num_trees(), 1);
            assert_eq!(clf_mc.ensemble().num_trees(), 4);
            let acc_mc = accuracy_u32(&clf_mc.predict_class_row_major_f32(view).unwrap(), &y_mc);
            assert!(
                (acc_mc - 1.0).abs() < 1e-12,
                "expected exact multiclass CART accuracy 1.0 ({criterion:?}), got {acc_mc}"
            );
        }

        // 3. Respects max_depth, min_samples_leaf, min_impurity_decrease, and sample_weight.
        let shallow = CartRegressor::new(
            CartConfig::default()
                .with_max_depth(2)
                .with_min_samples_leaf(20),
        )
        .unwrap()
        .fit_block(
            RowBlockView::from(view),
            &y_reg,
            ForestFitOptions::new().with_feature_kinds(&kinds),
        )
        .unwrap();
        assert!(shallow.ensemble().flat_trees().unwrap()[0].max_depth() <= 2);
        for stat in shallow.ensemble().flat_trees().unwrap()[0].stats().unwrap() {
            assert!(stat.sample_count >= 20);
        }

        let stump = CartRegressor::new(CartConfig::default().with_min_impurity_decrease(1e6))
            .unwrap()
            .fit_row_major_f32(view, &y_reg)
            .unwrap();
        assert_eq!(stump.ensemble().flat_trees().unwrap()[0].num_leaves(), 1);
        assert!(stump.feature_importances().iter().all(|&v| v == 0.0));

        // Sample weights shift leaf means cleanly toward upweighted rows.
        let mut weights = vec![1.0_f32; n_rows];
        for (i, w) in weights.iter_mut().enumerate() {
            if y_reg[i] > 10.0 {
                *w = 100.0;
            }
        }
        let weighted_stump =
            CartRegressor::new(CartConfig::default().with_min_impurity_decrease(1e9))
                .unwrap()
                .fit_block(
                    RowBlockView::from(view),
                    &y_reg,
                    ForestFitOptions::new().with_sample_weight(&weights),
                )
                .unwrap();
        let unweighted_stump =
            CartRegressor::new(CartConfig::default().with_min_impurity_decrease(1e9))
                .unwrap()
                .fit_row_major_f32(view, &y_reg)
                .unwrap();
        assert!(
            weighted_stump.predict_row_f32(&[0.0, 0.0, 0.0]).unwrap()
                > unweighted_stump.predict_row_f32(&[0.0, 0.0, 0.0]).unwrap() + 5.0
        );
    }

    fn make_friedman1_dataset(n_rows: usize, n_cols: usize, seed: u64) -> (Vec<f32>, Vec<f32>) {
        let mut rng = Xoshiro256PlusPlus::from_seed(seed);
        let mut x = vec![0.0_f32; n_rows * n_cols];
        let mut y = vec![0.0_f32; n_rows];
        for r in 0..n_rows {
            for c in 0..n_cols {
                x[r * n_cols + c] = rng.next_f64() as f32;
            }
            let x0 = f64::from(x[r * n_cols]);
            let x1 = f64::from(x[r * n_cols + 1]);
            let x2 = f64::from(x[r * n_cols + 2]);
            let x3 = f64::from(x[r * n_cols + 3]);
            let x4 = f64::from(x[r * n_cols + 4]);
            let (eps, _) = rng.next_normal_pair();
            y[r] = (10.0 * (core::f64::consts::PI * x0 * x1).sin()
                + 20.0 * (x2 - 0.5) * (x2 - 0.5)
                + 10.0 * x3
                + 5.0 * x4
                + 0.5 * eps) as f32;
        }
        (x, y)
    }

    // M7-T04: RandomForestRegressor & RandomForestClassifier (`K=2, K=4`) statistical accuracy,
    // OOB parity, single-tree manual OOB oracle (`0` ULP, zero in-bag leakage), & MDI ranking.
    #[test]
    fn m7_t04_random_forest_accuracy_oob_zero_ulp_oracle_and_mdi() {
        // 1a. Nonlinear Friedman #1 regression (`R^2 > 0.85`, `> CartRegressor`, `|OOB - test| < 0.06`,
        //     and MDI strictly separates signal features 0..5 from pure noise features 5..10).
        let (fx, fy) = make_friedman1_dataset(1_500, 10, 7049);
        let f_split = 1_200usize;
        let f_tr = RowMajorView::try_new(&fx[..f_split * 10], f_split, 10).unwrap();
        let f_te = RowMajorView::try_new(&fx[f_split * 10..], 300, 10).unwrap();

        let f_cart = CartRegressor::new(CartConfig::default().with_threads(2).with_seed(7049))
            .unwrap()
            .fit_row_major_f32(f_tr, &fy[..f_split])
            .unwrap();
        let f_cart_r2 = r2_score(&f_cart.predict_row_major_f32(f_te).unwrap(), &fy[f_split..]);

        let f_rf = RandomForestRegressor::new(
            RandomForestConfig::default()
                .with_n_trees(80)
                .with_oob_score(true)
                .with_threads(4)
                .with_seed(7049),
        )
        .unwrap()
        .fit_row_major_f32(f_tr, &fy[..f_split])
        .unwrap();
        let f_rf_test_r2 = r2_score(&f_rf.predict_row_major_f32(f_te).unwrap(), &fy[f_split..]);
        let f_rf_oob_r2 = f_rf.oob_score().unwrap();
        assert!(
            f_rf_test_r2 > 0.82,
            "expected Friedman#1 RF held-out R^2 > 0.82, got {f_rf_test_r2}"
        );
        assert!(
            f_rf_test_r2 > f_cart_r2,
            "expected RF R^2 ({f_rf_test_r2}) > single CART R^2 ({f_cart_r2})"
        );
        assert!(
            (f_rf_oob_r2 - f_rf_test_r2).abs() < 0.06,
            "expected |OOB R^2 ({f_rf_oob_r2}) - test R^2 ({f_rf_test_r2})| < 0.06"
        );
        let f_mdi = f_rf.feature_importances();
        assert!((f_mdi.iter().sum::<f64>() - 1.0).abs() < 1e-12);
        let min_signal = f_mdi[..5].iter().copied().fold(f64::INFINITY, f64::min);
        let max_noise = f_mdi[5..].iter().copied().fold(0.0_f64, f64::max);
        assert!(
            min_signal > max_noise,
            "expected all 5 signal features ({min_signal:.4}) > max noise ({max_noise:.4})"
        );

        // 1b. DenseRegression with missing values (`R^2 > 0.80`, `> CartRegressor`, `|OOB - test| < 0.06`).
        let ds = SyntheticDataset::generate(&SyntheticSpec {
            kind: WorkloadKind::DenseRegression,
            scale: WorkloadScale::Smoke,
            n_rows: 8_000,
            n_cols: 8,
            seed: 704,
        })
        .unwrap();
        let split = 6_400usize;
        let tr =
            RowMajorView::try_new(&ds.features[..split * ds.n_cols], split, ds.n_cols).unwrap();
        let te = RowMajorView::try_new(
            &ds.features[split * ds.n_cols..],
            ds.n_rows - split,
            ds.n_cols,
        )
        .unwrap();

        let cart = CartRegressor::new(CartConfig::default().with_threads(2).with_seed(704))
            .unwrap()
            .fit_row_major_f32(tr, &ds.targets[..split])
            .unwrap();
        let cart_r2 = r2_score(
            &cart.predict_row_major_f32(te).unwrap(),
            &ds.targets[split..],
        );

        let rf_cfg = RandomForestConfig::default()
            .with_n_trees(80)
            .with_oob_score(true)
            .with_threads(4)
            .with_seed(704);
        let rf = RandomForestRegressor::new(rf_cfg)
            .unwrap()
            .fit_row_major_f32(tr, &ds.targets[..split])
            .unwrap();
        let rf_preds = rf.predict_row_major_f32(te).unwrap();
        let rf_test_r2 = r2_score(&rf_preds, &ds.targets[split..]);
        let rf_oob_r2 = rf.oob_score().unwrap();

        assert!(
            rf_test_r2 > 0.80,
            "expected DenseRegression RF held-out R^2 > 0.80, got {rf_test_r2}"
        );
        assert!(
            rf_test_r2 > cart_r2,
            "expected DenseRegression RF R^2 ({rf_test_r2}) > single CART R^2 ({cart_r2})"
        );
        assert!(
            (rf_oob_r2 - rf_test_r2).abs() < 0.06,
            "expected |OOB R^2 ({rf_oob_r2}) - test R^2 ({rf_test_r2})| < 0.06"
        );

        let mdi = rf.feature_importances();
        let mdi_sum: f64 = mdi.iter().sum();
        assert!((mdi_sum - 1.0).abs() < 1e-12, "MDI sum = {mdi_sum}");
        assert!(mdi.iter().all(|&v| v >= 0.0 && v.is_finite()));

        // 2. Single-tree OOB manual oracle: for T=1 tree, every OOB row prediction must match
        //    `model.predict_row_f32(row)` to `0` ULP, and every in-bag row must be `NaN`!
        let one_tree_rf = RandomForestRegressor::new(
            RandomForestConfig::default()
                .with_n_trees(1)
                .with_max_depth(6)
                .with_oob_score(true)
                .with_threads(1)
                .with_seed(7041),
        )
        .unwrap()
        .fit_row_major_f32(f_tr, &fy[..f_split])
        .unwrap();
        let oob_preds = one_tree_rf.oob_predictions().unwrap();
        let mut oob_seen = 0usize;
        let mut in_bag_seen = 0usize;
        for r in 0..f_split {
            if oob_preds[r].is_nan() {
                in_bag_seen += 1;
            } else {
                oob_seen += 1;
                let row = &fx[r * 10..(r + 1) * 10];
                let raw_pred = one_tree_rf.predict_row_f32(row).unwrap();
                assert_eq!(
                    oob_preds[r].to_bits(),
                    raw_pred.to_bits(),
                    "single-tree OOB oracle mismatch at row {r}: oob={} vs raw={}",
                    oob_preds[r],
                    raw_pred
                );
            }
        }
        // Expected OOB fraction for N=1200 bootstrap is ~(1 - 1/e) ≈ 36.8%.
        assert!(oob_seen > 350 && in_bag_seen > 650);

        // 3. Binary & Multiclass (K=4) RandomForestClassifier accuracy > 0.85 + MDI signal rank.
        let (x_bin, y_bin) = make_multiclass_dataset(1_200, 8, 2, 7042);
        let b_split = 900usize;
        let b_tr = RowMajorView::try_new(&x_bin[..b_split * 8], b_split, 8).unwrap();
        let b_te = RowMajorView::try_new(&x_bin[b_split * 8..], 300, 8).unwrap();
        let rf_bin = RandomForestClassifier::new(
            RandomForestConfig::default()
                .with_n_trees(50)
                .with_oob_score(true)
                .with_threads(4)
                .with_seed(7042),
            ClassificationCriterion::Gini,
        )
        .unwrap()
        .fit_row_major_f32(b_tr, &y_bin[..b_split])
        .unwrap();
        let bin_acc = accuracy_u32(
            &rf_bin.predict_class_row_major_f32(b_te).unwrap(),
            &y_bin[b_split..],
        );
        assert!(
            bin_acc > 0.90,
            "expected binary RF acc > 0.90, got {bin_acc}"
        );
        assert!(rf_bin.oob_score().unwrap() > 0.90);

        let (x_mc, y_mc) = make_multiclass_dataset(1_200, 8, 4, 7043);
        let mc_tr = RowMajorView::try_new(&x_mc[..b_split * 8], b_split, 8).unwrap();
        let mc_te = RowMajorView::try_new(&x_mc[b_split * 8..], 300, 8).unwrap();
        let rf_mc = RandomForestClassifier::new(
            RandomForestConfig::default()
                .with_n_trees(60)
                .with_oob_score(true)
                .with_threads(4)
                .with_seed(7043),
            ClassificationCriterion::Entropy,
        )
        .unwrap()
        .fit_row_major_f32(mc_tr, &y_mc[..b_split])
        .unwrap();
        let mc_acc = accuracy_u32(
            &rf_mc.predict_class_row_major_f32(mc_te).unwrap(),
            &y_mc[b_split..],
        );
        assert!(mc_acc > 0.90, "expected K=4 RF acc > 0.90, got {mc_acc}");
        assert!(rf_mc.oob_score().unwrap() > 0.90);
        // True signal features 0 and 1 must dominate MDI importances.
        let mc_mdi = rf_mc.feature_importances();
        assert!((mc_mdi.iter().sum::<f64>() - 1.0).abs() < 1e-12);
        let noise_max = mc_mdi[2..].iter().copied().fold(0.0_f64, f64::max);
        assert!(
            mc_mdi[0] > noise_max && mc_mdi[1] > noise_max,
            "expected signal features [0, 1] ({:.3}, {:.3}) > max noise ({:.3})",
            mc_mdi[0],
            mc_mdi[1],
            noise_max
        );
    }

    // M7-T05: Multiclass (`K >= 3`) single-traversal `predict_proba_*` vs `ensemble().predict_*`
    // 0-ULP bit-identity across RowMajor, ColMajor, and Csr (`M7-Trap-FOR-04`).
    #[test]
    fn m7_t05_multiclass_predict_proba_matches_ensemble_zero_ulp_all_layouts() {
        let n_rows = 240usize;
        let n_cols = 6usize;
        let (x, y) = make_multiclass_dataset(n_rows, n_cols, 4, 705);
        let rm_view = RowMajorView::try_new(&x, n_rows, n_cols).unwrap();

        let clf = RandomForestClassifier::new(
            RandomForestConfig::default()
                .with_n_trees(25)
                .with_max_depth(8)
                .with_threads(4)
                .with_seed(705),
            ClassificationCriterion::Gini,
        )
        .unwrap()
        .fit_row_major_f32(rm_view, &y)
        .unwrap();
        assert_eq!(clf.num_classes(), 4);
        assert_eq!(clf.num_trees(), 25);
        assert_eq!(clf.ensemble().num_outputs(), 4);
        assert_eq!(clf.ensemble().num_trees(), 100);

        // Construct equivalent ColMajor and Csr views of the exact same data.
        let mut col_data = vec![0.0_f32; n_rows * n_cols];
        for r in 0..n_rows {
            for c in 0..n_cols {
                col_data[c * n_rows + r] = x[r * n_cols + c];
            }
        }
        let cm_view = ColMajorView::try_new(&col_data, n_rows, n_cols).unwrap();

        let mut indptr = Vec::with_capacity(n_rows + 1);
        let mut indices = Vec::new();
        let mut values = Vec::new();
        indptr.push(0usize);
        for r in 0..n_rows {
            for c in 0..n_cols {
                let v = x[r * n_cols + c];
                if v != 0.0 {
                    indices.push(c as u32);
                    values.push(v);
                }
            }
            indptr.push(indices.len());
        }
        let csr_view = CsrView::try_new(n_rows, n_cols, &indptr, &indices, &values).unwrap();

        let pool = ThreadPool::new(4).unwrap();
        let mut ens_out = vec![0.0_f64; n_rows * 4];
        clf.ensemble()
            .predict_block_into(RowBlockView::from(rm_view), false, &mut ens_out, &pool)
            .unwrap();

        for (label, view) in [
            ("RowMajorF32", RowBlockView::from(rm_view)),
            ("ColMajorF32", RowBlockView::from(cm_view)),
            ("CsrF32", RowBlockView::from(csr_view)),
        ] {
            let mut proba_out = vec![0.0_f64; n_rows * 4];
            clf.predict_proba_block_into(view, &mut proba_out, &pool)
                .unwrap();
            for (i, (&p, &e)) in proba_out.iter().zip(&ens_out).enumerate() {
                assert_eq!(
                    p.to_bits(),
                    e.to_bits(),
                    "{label}: 0-ULP mismatch at idx {i}: proba={p} vs ensemble={e}"
                );
            }
            for r in 0..n_rows {
                let sum: f64 = proba_out[r * 4..(r + 1) * 4].iter().sum();
                assert!(
                    (sum - 1.0).abs() < 1e-14,
                    "{label} row {r}: probability sum {sum} != 1.0"
                );
            }
        }

        // Single-row f32 & f64 must also match `ens_out` bit-for-bit.
        let mut single_f32 = [0.0_f64; 4];
        let mut single_f64 = [0.0_f64; 4];
        let row0_f32 = &x[0..n_cols];
        let row0_f64: Vec<f64> = row0_f32.iter().map(|&v| f64::from(v)).collect();
        clf.predict_proba_row_f32_into(row0_f32, &mut single_f32)
            .unwrap();
        clf.predict_proba_row_f64_into(&row0_f64, &mut single_f64)
            .unwrap();
        for c in 0..4 {
            assert_eq!(single_f32[c].to_bits(), ens_out[c].to_bits());
            assert_eq!(single_f64[c].to_bits(), ens_out[c].to_bits());
        }
    }

    // M7-T06: ExtraTreesRegressor & ExtraTreesClassifier randomized cuts & fit quality.
    #[test]
    fn m7_t06_extra_trees_randomized_splits_and_accuracy() {
        assert!(!ExtraTreesConfig::default().bootstrap);
        assert_eq!(ExtraTreesConfig::default().n_random_splits, 1);

        let (fx, fy) = make_friedman1_dataset(1_500, 10, 706);
        let split = 1_200usize;
        let tr = RowMajorView::try_new(&fx[..split * 10], split, 10).unwrap();
        let te = RowMajorView::try_new(&fx[split * 10..], 300, 10).unwrap();

        for n_splits in [1u32, 4u32] {
            let et = ExtraTreesRegressor::new(
                ExtraTreesConfig::default()
                    .with_n_trees(80)
                    .with_max_depth(16)
                    .with_min_samples_leaf(2)
                    .with_n_random_splits(n_splits)
                    .with_threads(4)
                    .with_seed(706),
            )
            .unwrap()
            .fit_row_major_f32(tr, &fy[..split])
            .unwrap();
            let r2 = r2_score(&et.predict_row_major_f32(te).unwrap(), &fy[split..]);
            assert!(
                r2 > 0.82,
                "expected ExtraTreesRegressor (n_random_splits={n_splits}) R^2 > 0.82, got {r2}"
            );
        }

        // ExtraTreesClassifier on CategoricalRich (numerical + categorical proper-subset random splits)
        // with subsampling OOB enabled.
        let cat_ds = SyntheticDataset::generate(&SyntheticSpec {
            kind: WorkloadKind::CategoricalRich,
            scale: WorkloadScale::Smoke,
            n_rows: 1_200,
            n_cols: 12,
            seed: 7062,
        })
        .unwrap();
        let c_split = 900usize;
        let c_tr = RowMajorView::try_new(
            &cat_ds.features[..c_split * cat_ds.n_cols],
            c_split,
            cat_ds.n_cols,
        )
        .unwrap();
        let c_te = RowMajorView::try_new(
            &cat_ds.features[c_split * cat_ds.n_cols..],
            cat_ds.n_rows - c_split,
            cat_ds.n_cols,
        )
        .unwrap();
        let et_cat = ExtraTreesClassifier::new(
            ExtraTreesConfig::default()
                .with_n_trees(60)
                .with_n_random_splits(4)
                .with_max_samples(SubsampleSpec::Fraction(0.8))
                .with_oob_score(true)
                .with_threads(4)
                .with_seed(7062),
            ClassificationCriterion::Gini,
        )
        .unwrap()
        .fit_block(
            RowBlockView::from(c_tr),
            &cat_ds.targets[..c_split],
            ForestFitOptions::new().with_feature_kinds(&cat_ds.feature_kinds),
        )
        .unwrap();
        assert!(
            et_cat
                .ensemble()
                .flat_trees()
                .unwrap()
                .iter()
                .any(FlatTree::has_categorical_splits)
        );
        let cat_oob_acc = et_cat.oob_score().unwrap();
        let cat_test_acc = accuracy_u32(
            &et_cat.predict_class_row_major_f32(c_te).unwrap(),
            &cat_ds.targets[c_split..],
        );
        let cat_test_proba = et_cat.predict_proba_row_major_f32(c_te).unwrap();
        let cat_p1: Vec<f64> = (0..cat_test_proba.len() / 2)
            .map(|r| cat_test_proba[2 * r + 1])
            .collect();
        let cat_pos: Vec<bool> = cat_ds.targets[c_split..]
            .iter()
            .map(|&y| y >= 0.5)
            .collect();
        let cat_auc = roc_auc(&cat_p1, &cat_pos);
        assert!(
            cat_auc > 0.70,
            "expected CategoricalRich ExtraTrees ROC-AUC > 0.70, got {cat_auc}"
        );
        assert!(
            cat_oob_acc > 0.60 && cat_test_acc > 0.60,
            "expected CategoricalRich ExtraTrees acc > 0.60 (oob={cat_oob_acc}, test={cat_test_acc})"
        );
        assert!(
            (cat_oob_acc - cat_test_acc).abs() < 0.08,
            "expected |OOB ({cat_oob_acc}) - test ({cat_test_acc})| < 0.08"
        );

        // ExtraTreesClassifier multiclass accuracy > 0.84.
        let (x_mc, y_mc) = make_multiclass_dataset(1_200, 8, 4, 7063);
        let mc_tr = RowMajorView::try_new(&x_mc[..900 * 8], 900, 8).unwrap();
        let mc_te = RowMajorView::try_new(&x_mc[900 * 8..], 300, 8).unwrap();
        let et_mc = ExtraTreesClassifier::new(
            ExtraTreesConfig::default()
                .with_n_trees(60)
                .with_n_random_splits(2)
                .with_threads(4)
                .with_seed(7063),
            ClassificationCriterion::Entropy,
        )
        .unwrap()
        .fit_row_major_f32(mc_tr, &y_mc[..900])
        .unwrap();
        let acc = accuracy_u32(
            &et_mc.predict_class_row_major_f32(mc_te).unwrap(),
            &y_mc[900..],
        );
        assert!(acc > 0.84, "expected ExtraTrees K=4 acc > 0.84, got {acc}");
    }

    // M7-T07: IsolationForest exact `c(n)`, `FlatTree` mean-path equivalence (`0` ULP),
    // ROC-AUC > 0.97 on 6-sigma outliers, `NaN` support, and `±inf` rejection (`M7-Trap-FOR-06`).
    #[test]
    fn m7_t07_isolation_forest_exact_cn_flattree_equivalence_and_outlier_auc() {
        // 1. Exact `c(n)` values & LUT/Euler-Maclaurin accuracy up to n = 10,000.
        assert_eq!(average_path_length(0), 0.0);
        assert_eq!(average_path_length(1), 0.0);
        assert_eq!(average_path_length(2), 1.0);
        assert_eq!(
            average_path_length(3).to_bits(),
            (5.0_f64 / 3.0_f64).to_bits()
        );

        let mut h_sum = 0.0_f64;
        let mut h_comp = 0.0_f64;
        let mut prev_c = 0.0_f64;
        for n in 2u32..=10_000 {
            let term = 1.0 / f64::from(n - 1);
            let y = term - h_comp;
            let t = h_sum + y;
            h_comp = (t - h_sum) - y;
            h_sum = t;

            let c_exact = 2.0 * h_sum - (2.0 * f64::from(n - 1)) / f64::from(n);
            let c_fast = average_path_length(n);
            let rel_err = (c_fast - c_exact).abs() / c_exact.max(1.0);
            assert!(
                rel_err < 1e-15,
                "c({n}) rel_err={rel_err:e} (fast={c_fast}, exact={c_exact})"
            );
            assert!(c_fast > prev_c, "c(n) must be strictly increasing at n={n}");
            prev_c = c_fast;
        }

        // 2. Gaussian inliers + injected 6-sigma outliers + NaNs.
        let n_inliers = 950usize;
        let n_outliers = 50usize;
        let n_rows = n_inliers + n_outliers;
        let n_cols = 6usize;
        let mut rng = Xoshiro256PlusPlus::from_seed(707);
        let mut data = vec![0.0_f32; n_rows * n_cols];
        let mut is_outlier = vec![false; n_rows];

        for r in 0..n_inliers {
            for c in 0..n_cols {
                let (z, _) = rng.next_normal_pair();
                data[r * n_cols + c] = z as f32;
            }
        }
        // Inject occasional NaNs in inliers.
        for r in (0..n_inliers).step_by(47) {
            data[r * n_cols + (r % n_cols)] = f32::NAN;
        }
        for r in n_inliers..n_rows {
            is_outlier[r] = true;
            for c in 0..n_cols {
                let (z, _) = rng.next_normal_pair();
                let sign = if (r + c) % 2 == 0 { 1.0 } else { -1.0 };
                data[r * n_cols + c] = (sign * 6.0 + 0.3 * z) as f32;
            }
        }

        let view = RowMajorView::try_new(&data, n_rows, n_cols).unwrap();
        let model = IsolationForest::new(
            IsolationForestConfig::default()
                .with_n_trees(100)
                .with_max_samples(SubsampleSpec::Count(256))
                .with_contamination(0.05)
                .with_threads(4)
                .with_seed(707),
        )
        .unwrap()
        .fit_row_major_f32(view)
        .unwrap();

        let scores = model.anomaly_score_row_major_f32(view).unwrap();
        let auc = roc_auc(&scores, &is_outlier);
        assert!(
            auc > 0.97,
            "expected IsolationForest ROC-AUC > 0.97 on 6-sigma outliers, got {auc}"
        );

        // 3. Direct tree-walk `E[h(x)]` matches `ensemble().predict_row_f64(x)` to `0` ULP!
        let n_trees_f = model.num_trees() as f64;
        for probe in [0usize, 47, 500, n_inliers, n_rows - 1] {
            let row_f64: Vec<f64> = data[probe * n_cols..(probe + 1) * n_cols]
                .iter()
                .map(|&v| f64::from(v))
                .collect();
            let ens_eh = model.ensemble().predict_row_f64(&row_f64).unwrap();
            let mut manual_eh = 0.0_f64;
            for tree in model.ensemble().flat_trees().unwrap() {
                let nodes = tree.nodes();
                let stats = tree.stats().unwrap();
                let mut idx = 0usize;
                let mut depth = 0u32;
                while !nodes[idx].is_leaf() {
                    let n = &nodes[idx];
                    let v = row_f64[n.feature as usize];
                    let left = if v.is_nan() {
                        n.default_left()
                    } else {
                        v <= n.threshold()
                    };
                    idx = if left {
                        n.left_child as usize
                    } else {
                        n.right_child() as usize
                    };
                    depth += 1;
                }
                let leaf_contrib =
                    (f64::from(depth) + average_path_length(stats[idx].sample_count)) / n_trees_f;
                manual_eh += leaf_contrib;
            }
            assert_eq!(
                ens_eh.to_bits(),
                manual_eh.to_bits(),
                "probe row {probe}: FlatTree E[h(x)]={ens_eh} != manual walk {manual_eh}"
            );
            assert_eq!(
                model.anomaly_score_row_f64(&row_f64).unwrap().to_bits(),
                scores[probe].to_bits()
            );
        }

        // 4. Rejects `±inf` upfront at lexicographically earliest `(row, col)`.
        let mut bad_data = data.clone();
        bad_data[10 * n_cols + 4] = f32::NEG_INFINITY;
        bad_data[3 * n_cols + 2] = f32::INFINITY;
        let bad_view = RowMajorView::try_new(&bad_data, n_rows, n_cols).unwrap();
        let err = IsolationForest::new(IsolationForestConfig::default().with_threads(4))
            .unwrap()
            .fit_row_major_f32(bad_view)
            .unwrap_err();
        assert!(matches!(
            err,
            ArborError::InvalidFloat { index, value, .. }
                if index == 3 * n_cols + 2 && value == f64::INFINITY
        ));
    }

    // M7-T08: 0-ULP `1T == 2T == 4T == 8T` Determinism across all 4 model families!
    #[test]
    fn m7_t08_zero_ulp_determinism_1t_2t_4t_8t_all_four_families() {
        let ds = SyntheticDataset::generate(&SyntheticSpec {
            kind: WorkloadKind::CategoricalRich,
            scale: WorkloadScale::Smoke,
            n_rows: 500,
            n_cols: 12,
            seed: 708,
        })
        .unwrap();
        let view = RowMajorView::try_new(&ds.features, ds.n_rows, ds.n_cols).unwrap();
        let (x_mc, y_mc) = make_multiclass_dataset(400, 8, 4, 7081);
        let mc_view = RowMajorView::try_new(&x_mc, 400, 8).unwrap();

        let thread_counts = [1usize, 2, 4, 8];

        // 1. CartRegressor (regression) + CartClassifier (K=4 multiclass).
        let mut ref_cart_reg_bytes = Vec::new();
        let mut ref_cart_reg_preds = Vec::new();
        let mut ref_cart_reg_mdi = Vec::new();
        for &nt in &thread_counts {
            let m = CartRegressor::new(
                CartConfig::default()
                    .with_max_depth(8)
                    .with_threads(nt)
                    .with_seed(708)
                    .with_deterministic(true),
            )
            .unwrap()
            .fit_block(
                RowBlockView::from(view),
                &ds.targets,
                ForestFitOptions::new().with_feature_kinds(&ds.feature_kinds),
            )
            .unwrap();
            let bytes = m.ensemble().to_arbor_bytes();
            let preds = m.predict_row_major_f32(view).unwrap();
            let mdi = m.feature_importances().to_vec();
            if nt == 1 {
                ref_cart_reg_bytes = bytes;
                ref_cart_reg_preds = preds;
                ref_cart_reg_mdi = mdi;
            } else {
                assert_eq!(bytes, ref_cart_reg_bytes, "CART reg bytes 1T vs {nt}T");
                assert_bits_eq(&preds, &ref_cart_reg_preds, "CART reg preds");
                assert_bits_eq(&mdi, &ref_cart_reg_mdi, "CART reg mdi");
            }
        }

        // 1b. CartClassifier (K=2 & K=4) 1T == 2T == 4T == 8T determinism.
        let mut ref_cart_bin_bytes = Vec::new();
        let mut ref_cart_mc_bytes = Vec::new();
        for &nt in &thread_counts {
            let mb = CartClassifier::new(
                CartConfig::default()
                    .with_max_depth(8)
                    .with_threads(nt)
                    .with_seed(708)
                    .with_deterministic(true),
                ClassificationCriterion::Gini,
            )
            .unwrap()
            .fit_block(
                RowBlockView::from(view),
                &ds.targets,
                ForestFitOptions::new().with_feature_kinds(&ds.feature_kinds),
            )
            .unwrap();
            let mm = CartClassifier::new(
                CartConfig::default()
                    .with_max_depth(8)
                    .with_threads(nt)
                    .with_seed(7081)
                    .with_deterministic(true),
                ClassificationCriterion::Entropy,
            )
            .unwrap()
            .fit_row_major_f32(mc_view, &y_mc)
            .unwrap();
            let bb = mb.ensemble().to_arbor_bytes();
            let bm = mm.ensemble().to_arbor_bytes();
            if nt == 1 {
                ref_cart_bin_bytes = bb;
                ref_cart_mc_bytes = bm;
            } else {
                assert_eq!(bb, ref_cart_bin_bytes, "CART bin bytes 1T vs {nt}T");
                assert_eq!(bm, ref_cart_mc_bytes, "CART K=4 bytes 1T vs {nt}T");
            }
        }

        // 2. RandomForestRegressor (with OOB) & RandomForestClassifier (K=4, with OOB).
        let mut ref_rf_bytes = Vec::new();
        let mut ref_rf_preds = Vec::new();
        let mut ref_rf_oob_preds = Vec::new();
        let mut ref_rf_oob_score = 0.0_f64;
        let mut ref_rf_mdi = Vec::new();
        for &nt in &thread_counts {
            let m = RandomForestRegressor::new(
                RandomForestConfig::default()
                    .with_n_trees(24)
                    .with_max_depth(8)
                    .with_max_features(MaxFeatures::Sqrt)
                    .with_oob_score(true)
                    .with_threads(nt)
                    .with_seed(708),
            )
            .unwrap()
            .fit_block(
                RowBlockView::from(view),
                &ds.targets,
                ForestFitOptions::new().with_feature_kinds(&ds.feature_kinds),
            )
            .unwrap();
            let bytes = m.ensemble().to_arbor_bytes();
            let preds = m.predict_row_major_f32(view).unwrap();
            let oob_p = m.oob_predictions().unwrap().to_vec();
            let oob_s = m.oob_score().unwrap();
            let mdi = m.feature_importances().to_vec();
            if nt == 1 {
                ref_rf_bytes = bytes;
                ref_rf_preds = preds;
                ref_rf_oob_preds = oob_p;
                ref_rf_oob_score = oob_s;
                ref_rf_mdi = mdi;
            } else {
                assert_eq!(bytes, ref_rf_bytes, "RF reg bytes 1T vs {nt}T");
                assert_bits_eq(&preds, &ref_rf_preds, "RF reg preds");
                assert_bits_eq(&oob_p, &ref_rf_oob_preds, "RF reg oob preds");
                assert_eq!(
                    oob_s.to_bits(),
                    ref_rf_oob_score.to_bits(),
                    "RF reg oob score"
                );
                assert_bits_eq(&mdi, &ref_rf_mdi, "RF reg mdi");
            }
        }

        let mut ref_rf_mc_bytes = Vec::new();
        let mut ref_rf_mc_proba = Vec::new();
        let mut ref_rf_mc_oob = Vec::new();
        let mut ref_rf_mc_oob_score = 0.0_f64;
        for &nt in &thread_counts {
            let m = RandomForestClassifier::new(
                RandomForestConfig::default()
                    .with_n_trees(20)
                    .with_max_depth(7)
                    .with_oob_score(true)
                    .with_threads(nt)
                    .with_seed(7081),
                ClassificationCriterion::Gini,
            )
            .unwrap()
            .fit_row_major_f32(mc_view, &y_mc)
            .unwrap();
            let bytes = m.ensemble().to_arbor_bytes();
            let proba = m.predict_proba_row_major_f32(mc_view).unwrap();
            let oob_df = m.oob_decision_function().unwrap().to_vec();
            let oob_s = m.oob_score().unwrap();
            if nt == 1 {
                ref_rf_mc_bytes = bytes;
                ref_rf_mc_proba = proba;
                ref_rf_mc_oob = oob_df;
                ref_rf_mc_oob_score = oob_s;
            } else {
                assert_eq!(bytes, ref_rf_mc_bytes, "RF K=4 bytes 1T vs {nt}T");
                assert_bits_eq(&proba, &ref_rf_mc_proba, "RF K=4 proba");
                assert_bits_eq(&oob_df, &ref_rf_mc_oob, "RF K=4 oob df");
                assert_eq!(oob_s.to_bits(), ref_rf_mc_oob_score.to_bits());
            }
        }

        // 3. ExtraTreesRegressor (with OOB subsampling & categoricals).
        let mut ref_et_bytes = Vec::new();
        let mut ref_et_preds = Vec::new();
        let mut ref_et_oob = Vec::new();
        let mut ref_et_mdi = Vec::new();
        for &nt in &thread_counts {
            let m = ExtraTreesRegressor::new(
                ExtraTreesConfig::default()
                    .with_n_trees(20)
                    .with_max_depth(8)
                    .with_n_random_splits(2)
                    .with_max_samples(SubsampleSpec::Fraction(0.75))
                    .with_oob_score(true)
                    .with_threads(nt)
                    .with_seed(7082),
            )
            .unwrap()
            .fit_block(
                RowBlockView::from(view),
                &ds.targets,
                ForestFitOptions::new().with_feature_kinds(&ds.feature_kinds),
            )
            .unwrap();
            let bytes = m.ensemble().to_arbor_bytes();
            let preds = m.predict_row_major_f32(view).unwrap();
            let oob = m.oob_predictions().unwrap().to_vec();
            let mdi = m.feature_importances().to_vec();
            if nt == 1 {
                ref_et_bytes = bytes;
                ref_et_preds = preds;
                ref_et_oob = oob;
                ref_et_mdi = mdi;
            } else {
                assert_eq!(bytes, ref_et_bytes, "ET bytes 1T vs {nt}T");
                assert_bits_eq(&preds, &ref_et_preds, "ET preds");
                assert_bits_eq(&oob, &ref_et_oob, "ET oob");
                assert_bits_eq(&mdi, &ref_et_mdi, "ET mdi");
            }
        }

        let mut ref_et_clf_bytes = Vec::new();
        let mut ref_et_clf_proba = Vec::new();
        for &nt in &thread_counts {
            let m = ExtraTreesClassifier::new(
                ExtraTreesConfig::default()
                    .with_n_trees(16)
                    .with_max_depth(7)
                    .with_n_random_splits(2)
                    .with_threads(nt)
                    .with_seed(7084),
                ClassificationCriterion::Entropy,
            )
            .unwrap()
            .fit_row_major_f32(mc_view, &y_mc)
            .unwrap();
            let bytes = m.ensemble().to_arbor_bytes();
            let proba = m.predict_proba_row_major_f32(mc_view).unwrap();
            if nt == 1 {
                ref_et_clf_bytes = bytes;
                ref_et_clf_proba = proba;
            } else {
                assert_eq!(bytes, ref_et_clf_bytes, "ET clf bytes 1T vs {nt}T");
                assert_bits_eq(&proba, &ref_et_clf_proba, "ET clf proba");
            }
        }

        // 4. IsolationForest.
        let mut ref_iso_bytes = Vec::new();
        let mut ref_iso_scores = Vec::new();
        let mut ref_iso_thresh = 0.0_f64;
        for &nt in &thread_counts {
            let m = IsolationForest::new(
                IsolationForestConfig::default()
                    .with_n_trees(32)
                    .with_max_samples(SubsampleSpec::Count(128))
                    .with_threads(nt)
                    .with_seed(7083),
            )
            .unwrap()
            .fit_row_major_f32(mc_view)
            .unwrap();
            let bytes = m.ensemble().to_arbor_bytes();
            let scores = m.anomaly_score_row_major_f32(mc_view).unwrap();
            let thresh = m.threshold();
            if nt == 1 {
                ref_iso_bytes = bytes;
                ref_iso_scores = scores;
                ref_iso_thresh = thresh;
            } else {
                assert_eq!(bytes, ref_iso_bytes, "Iso bytes 1T vs {nt}T");
                assert_bits_eq(&scores, &ref_iso_scores, "Iso scores");
                assert_eq!(thresh.to_bits(), ref_iso_thresh.to_bits(), "Iso thresh");
            }
        }
    }

    fn assert_bits_eq(a: &[f64], b: &[f64], ctx: &str) {
        assert_eq!(a.len(), b.len(), "{ctx}: len mismatch");
        for (i, (&x, &y)) in a.iter().zip(b.iter()).enumerate() {
            if x.is_nan() && y.is_nan() {
                continue;
            }
            assert_eq!(
                x.to_bits(),
                y.to_bits(),
                "{ctx} idx {i}: {x} (0x{:016x}) != {y} (0x{:016x})",
                x.to_bits(),
                y.to_bits()
            );
        }
    }

    // M7-T09: EFB-bundled `WideSparseEfb` & `DenseU4`/`DenseU16` (`max_bin = 512`) compatibility.
    #[test]
    fn m7_t09_efb_bundled_wide_sparse_and_dense_u16_compatibility() {
        let wide = SyntheticDataset::generate(&SyntheticSpec {
            kind: WorkloadKind::WideSparseEfb,
            scale: WorkloadScale::Smoke,
            n_rows: 1_000,
            n_cols: 64,
            seed: 709,
        })
        .unwrap();
        let view = RowMajorView::try_new(&wide.features, wide.n_rows, wide.n_cols).unwrap();
        let pool = ThreadPool::new(4).unwrap();
        let det = DeterminismConfig {
            seed: 709,
            deterministic: true,
            ..DeterminismConfig::default()
        };

        // Quantize with EFB enabled vs disabled (zero conflict rate ensures exact lossless bundling).
        let bin_efb = BinningConfig {
            enable_efb: true,
            max_efb_conflict_rate: 0.0,
            ..BinningConfig::default()
        };
        let bin_no_efb = BinningConfig {
            enable_efb: false,
            ..BinningConfig::default()
        };
        let (ds_efb, mappers_efb) =
            QuantizedDataset::from_row_major_f32(view, &wide.feature_kinds, &bin_efb, &det, &pool)
                .unwrap();
        let (ds_raw, mappers_raw) = QuantizedDataset::from_row_major_f32(
            view,
            &wide.feature_kinds,
            &bin_no_efb,
            &det,
            &pool,
        )
        .unwrap();
        assert!(
            ds_efb.num_bundles() > 0,
            "expected WideSparseEfb to form >= 1 EFB bundle"
        );

        // Test BOTH `mtry = All` (subtraction path) and `mtry = Sqrt` (1-slot L1d path) on RF & ET!
        for mf in [MaxFeatures::All, MaxFeatures::Sqrt] {
            let rf_cfg = RandomForestConfig::default()
                .with_n_trees(16)
                .with_max_depth(8)
                .with_max_features(mf)
                .with_oob_score(true)
                .with_threads(4)
                .with_seed(709);
            let rf_efb = RandomForestRegressor::new(rf_cfg)
                .unwrap()
                .fit_quantized(&ds_efb, &mappers_efb, &wide.targets, None)
                .unwrap();
            let rf_raw = RandomForestRegressor::new(rf_cfg)
                .unwrap()
                .fit_quantized(&ds_raw, &mappers_raw, &wide.targets, None)
                .unwrap();

            let p_efb = rf_efb.predict_row_major_f32(view).unwrap();
            let p_raw = rf_raw.predict_row_major_f32(view).unwrap();
            let max_diff = p_efb
                .iter()
                .zip(&p_raw)
                .map(|(&a, &b)| (a - b).abs())
                .fold(0.0_f64, f64::max);
            assert!(
                max_diff < 1e-10,
                "RF ({mf:?}) EFB vs unbundled max_diff={max_diff}"
            );
            assert!(
                (rf_efb.oob_score().unwrap() - rf_raw.oob_score().unwrap()).abs() < 1e-10,
                "RF ({mf:?}) EFB vs unbundled OOB mismatch"
            );

            // ExtraTrees on EFB.
            let et_cfg = ExtraTreesConfig::default()
                .with_n_trees(16)
                .with_max_depth(8)
                .with_max_features(mf)
                .with_max_samples(SubsampleSpec::Fraction(0.8))
                .with_oob_score(true)
                .with_threads(4)
                .with_seed(7091);
            let et_efb = ExtraTreesRegressor::new(et_cfg)
                .unwrap()
                .fit_quantized(&ds_efb, &mappers_efb, &wide.targets, None)
                .unwrap();
            let et_raw = ExtraTreesRegressor::new(et_cfg)
                .unwrap()
                .fit_quantized(&ds_raw, &mappers_raw, &wide.targets, None)
                .unwrap();
            let ep_efb = et_efb.predict_row_major_f32(view).unwrap();
            let ep_raw = et_raw.predict_row_major_f32(view).unwrap();
            let e_max_diff = ep_efb
                .iter()
                .zip(&ep_raw)
                .map(|(&a, &b)| (a - b).abs())
                .fold(0.0_f64, f64::max);
            assert!(
                e_max_diff < 1e-10,
                "ExtraTrees ({mf:?}) EFB vs unbundled max_diff={e_max_diff}"
            );
        }

        // Multiclass (K=4) on EFB-bundled dataset!
        let mc_targets: Vec<f32> = wide
            .targets
            .iter()
            .enumerate()
            .map(|(i, &y)| ((y.abs() as usize + i) % 4) as f32)
            .collect();
        let rf_mc_efb = RandomForestClassifier::new(
            RandomForestConfig::default()
                .with_n_trees(12)
                .with_max_depth(6)
                .with_oob_score(true)
                .with_threads(4)
                .with_seed(7092),
            ClassificationCriterion::Gini,
        )
        .unwrap()
        .fit_quantized(&ds_efb, &mappers_efb, &mc_targets, None)
        .unwrap();
        let rf_mc_raw = RandomForestClassifier::new(
            RandomForestConfig::default()
                .with_n_trees(12)
                .with_max_depth(6)
                .with_oob_score(true)
                .with_threads(4)
                .with_seed(7092),
            ClassificationCriterion::Gini,
        )
        .unwrap()
        .fit_quantized(&ds_raw, &mappers_raw, &mc_targets, None)
        .unwrap();
        assert_bits_eq(
            &rf_mc_efb.predict_proba_row_major_f32(view).unwrap(),
            &rf_mc_raw.predict_proba_row_major_f32(view).unwrap(),
            "RF K=4 EFB vs unbundled",
        );

        // `DenseU16` (`max_bin = 512`) and `DenseU4` (`<= 16` bins) compatibility.
        let n_rows_u16 = 1_500usize;
        let n_cols_u16 = 3usize;
        let mut x_u16 = vec![0.0_f32; n_rows_u16 * n_cols_u16];
        let mut y_u16 = vec![0.0_f32; n_rows_u16];
        for r in 0..n_rows_u16 {
            x_u16[r * n_cols_u16] = r as f32; // 1500 distinct -> DenseU16 under max_bin=512
            x_u16[r * n_cols_u16 + 1] = (r % 8) as f32; // 8 distinct -> DenseU4
            x_u16[r * n_cols_u16 + 2] = ((r * 13) % 100) as f32; // DenseU8
            y_u16[r] = (r as f32) * 0.01 + ((r % 8) as f32) * 2.0;
        }
        let u16_view = RowMajorView::try_new(&x_u16, n_rows_u16, n_cols_u16).unwrap();
        let u16_bin = BinningConfig {
            max_bin: 512,
            min_data_in_bin: 1,
            enable_efb: false,
            ..BinningConfig::default()
        };
        let rf_u16 = RandomForestRegressor::new(
            RandomForestConfig::default()
                .with_n_trees(16)
                .with_max_depth(8)
                .with_binning(u16_bin)
                .with_oob_score(true)
                .with_threads(4)
                .with_seed(7093),
        )
        .unwrap()
        .fit_row_major_f32(u16_view, &y_u16)
        .unwrap();
        let mappers = rf_u16
            .bin_mappers()
            .expect("Histogram mode stores BinMappers");
        assert!(mappers[0].num_bins() > 256);
        assert!(mappers[1].num_bins() <= 16);
        assert!(rf_u16.oob_score().unwrap() > 0.95);
    }

    #[test]
    fn m7_adversarial_edge_cases_high_card_mc_cat_rare_folding_degenerate_and_iso_layouts() {
        // 1. Multiclass (K=4) categorical feature with m > 8 active categories (m = 14) + rare
        //    folding (`max_bin = 10` < 14) + NaNs, verifying exact 0-ULP OOB vs raw FlatTree
        //    complement-aware bitset routing (`M7-Trap-FOR-07`) and exact recovery.
        let n_rows = 420usize;
        let n_cols = 2usize;
        let mut x = vec![0.0_f32; n_rows * n_cols];
        let mut y = vec![0.0_f32; n_rows];
        for r in 0..n_rows {
            let cat = if r % 21 == 0 {
                f32::NAN
            } else if r % 19 == 0 {
                // Rare categories 11, 12, 13 (folded into missing_bin under max_bin = 10)
                (11 + (r % 3)) as f32
            } else {
                (r % 11) as f32
            };
            x[r * n_cols] = cat;
            x[r * n_cols + 1] = ((r % 7) as f32) - 3.0;
            y[r] = if cat.is_nan() {
                3.0
            } else {
                let c = cat as u32;
                match c {
                    0..=2 => 0.0,
                    3..=5 => 1.0,
                    6..=8 => 2.0,
                    _ => 3.0,
                }
            };
        }
        let kinds = [
            FeatureKind::Categorical { cardinality: 16 },
            FeatureKind::Numerical,
        ];
        let view = RowMajorView::try_new(&x, n_rows, n_cols).unwrap();

        // High-cardinality m > 8 path (`max_bin = 32` keeps all 14 categories un-folded).
        let mc_hi = CartClassifier::new(
            CartConfig::default()
                .with_max_depth(6)
                .with_binning(BinningConfig {
                    max_bin: 32,
                    min_data_in_bin: 1,
                    ..BinningConfig::default()
                }),
            ClassificationCriterion::Gini,
        )
        .unwrap()
        .fit_block(
            RowBlockView::from(view),
            &y,
            ForestFitOptions::new().with_feature_kinds(&kinds),
        )
        .unwrap();
        let hi_acc = accuracy_u32(&mc_hi.predict_class_row_major_f32(view).unwrap(), &y);
        assert!(
            (hi_acc - 1.0).abs() < 1e-12,
            "expected exact recovery on m=14 multiclass categorical, got {hi_acc}"
        );

        // Rare-folded categorical single-tree RF with OOB: every OOB row prediction (including
        // rare-folded categories 11..=13 and NaN!) must match raw-float `predict_proba_row_f32_into`
        // to `0` ULP!
        let folded_rf = RandomForestClassifier::new(
            RandomForestConfig::default()
                .with_n_trees(1)
                .with_max_depth(5)
                .with_max_features(MaxFeatures::All)
                .with_oob_score(true)
                .with_binning(BinningConfig {
                    max_bin: 10,
                    min_data_in_bin: 1,
                    ..BinningConfig::default()
                })
                .with_seed(777),
            ClassificationCriterion::Entropy,
        )
        .unwrap()
        .fit_block(
            RowBlockView::from(view),
            &y,
            ForestFitOptions::new().with_feature_kinds(&kinds),
        )
        .unwrap();
        let oob_df = folded_rf.oob_decision_function().unwrap();
        let mut raw_buf = [0.0_f64; 4];
        let mut checked_oob = 0usize;
        for r in 0..n_rows {
            let oob_row = &oob_df[r * 4..(r + 1) * 4];
            if !oob_row[0].is_nan() {
                checked_oob += 1;
                let row = &x[r * n_cols..(r + 1) * n_cols];
                folded_rf
                    .predict_proba_row_f32_into(row, &mut raw_buf)
                    .unwrap();
                assert_bits_eq(oob_row, &raw_buf, "rare-folded OOB vs raw FlatTree");
            }
        }
        assert!(checked_oob > 100);

        // 2. Degenerate all-constant, all-NaN, 1-row, and zero-weight bootstrap safety.
        let const_x = vec![42.0_f32; 32 * 3];
        let const_y = vec![7.5_f32; 32];
        let const_view = RowMajorView::try_new(&const_x, 32, 3).unwrap();
        let const_rf = RandomForestRegressor::new(
            RandomForestConfig::default()
                .with_n_trees(8)
                .with_oob_score(true)
                .with_seed(11),
        )
        .unwrap()
        .fit_row_major_f32(const_view, &const_y)
        .unwrap();
        assert_eq!(const_rf.oob_score().unwrap(), 0.0);
        assert!(const_rf.feature_importances().iter().all(|&v| v == 0.0));
        assert!((const_rf.predict_row_f32(&[42.0, 42.0, 42.0]).unwrap() - 7.5).abs() < 1e-12);

        let all_nan_x = vec![f32::NAN; 16 * 2];
        let all_nan_view = RowMajorView::try_new(&all_nan_x, 16, 2).unwrap();
        let iso_nan = IsolationForest::new(
            IsolationForestConfig::default()
                .with_n_trees(8)
                .with_max_samples(SubsampleSpec::Count(16))
                .with_seed(12),
        )
        .unwrap()
        .fit_row_major_f32(all_nan_view)
        .unwrap();
        let s_nan = iso_nan
            .anomaly_score_row_f32(&[f32::NAN, f32::NAN])
            .unwrap();
        assert!((s_nan - 0.5).abs() < 1e-12, "all-NaN iForest score={s_nan}");

        // 1-row IsolationForest -> c(1) == 0.0 -> score == 0.5.
        let one_row = RowMajorView::try_new(&[1.0_f32, 2.0_f32], 1, 2).unwrap();
        let iso_one = IsolationForest::new(
            IsolationForestConfig::default()
                .with_n_trees(4)
                .with_seed(13),
        )
        .unwrap()
        .fit_row_major_f32(one_row)
        .unwrap();
        assert_eq!(iso_one.subsample_size(), 1);
        assert_eq!(iso_one.normalization_c(), 0.0);
        assert_eq!(iso_one.anomaly_score_row_f32(&[1.0, 2.0]).unwrap(), 0.5);

        // Zero OOB rows observed -> returns `Some(NaN)` OOB score and all-`NaN` predictions without `Err` (#18.2).
        let no_oob = ExtraTreesRegressor::new(
            ExtraTreesConfig::default()
                .with_n_trees(4)
                .with_bootstrap(false)
                .with_max_samples(SubsampleSpec::Count(32))
                .with_oob_score(true),
        )
        .unwrap()
        .fit_row_major_f32(const_view, &const_y)
        .unwrap();
        assert!(no_oob.oob_score().unwrap().is_nan());
        assert!(no_oob.oob_predictions().unwrap().iter().all(|v| v.is_nan()));

        // 3. IsolationForest 0-ULP layout parity across RowMajor, ColMajor, and Csr + .arbor roundtrip!
        let mut rng = Xoshiro256PlusPlus::from_seed(778);
        let iso_rows = 200usize;
        let iso_cols = 5usize;
        let mut iso_rm = vec![0.0_f32; iso_rows * iso_cols];
        for (i, v) in iso_rm.iter_mut().enumerate() {
            if i % 3 != 0 {
                let (z, _) = rng.next_normal_pair();
                *v = z as f32;
            }
        }
        let mut iso_cm = vec![0.0_f32; iso_rows * iso_cols];
        for r in 0..iso_rows {
            for c in 0..iso_cols {
                iso_cm[c * iso_rows + r] = iso_rm[r * iso_cols + c];
            }
        }
        let mut indptr = Vec::with_capacity(iso_rows + 1);
        let mut indices = Vec::new();
        let mut values = Vec::new();
        indptr.push(0usize);
        for r in 0..iso_rows {
            for c in 0..iso_cols {
                let v = iso_rm[r * iso_cols + c];
                if v != 0.0 {
                    indices.push(c as u32);
                    values.push(v);
                }
            }
            indptr.push(indices.len());
        }
        let v_rm = RowMajorView::try_new(&iso_rm, iso_rows, iso_cols).unwrap();
        let v_cm = ColMajorView::try_new(&iso_cm, iso_rows, iso_cols).unwrap();
        let v_csr = CsrView::try_new(iso_rows, iso_cols, &indptr, &indices, &values).unwrap();

        let iso_cfg = IsolationForestConfig::default()
            .with_n_trees(20)
            .with_max_samples(SubsampleSpec::Count(64))
            .with_threads(4)
            .with_seed(778);
        let m_rm = IsolationForest::new(iso_cfg)
            .unwrap()
            .fit_block(RowBlockView::from(v_rm))
            .unwrap();
        let m_cm = IsolationForest::new(iso_cfg)
            .unwrap()
            .fit_block(RowBlockView::from(v_cm))
            .unwrap();
        let m_csr = IsolationForest::new(iso_cfg)
            .unwrap()
            .fit_block(RowBlockView::from(v_csr))
            .unwrap();
        assert_eq!(m_rm.ensemble(), m_cm.ensemble());
        assert_eq!(m_rm.ensemble(), m_csr.ensemble());
        assert_bits_eq(
            &m_rm.anomaly_score_block(RowBlockView::from(v_rm)).unwrap(),
            &m_cm.anomaly_score_block(RowBlockView::from(v_cm)).unwrap(),
            "IsolationForest RowMajor vs ColMajor",
        );
        assert_bits_eq(
            &m_rm.anomaly_score_block(RowBlockView::from(v_rm)).unwrap(),
            &m_csr
                .anomaly_score_block(RowBlockView::from(v_csr))
                .unwrap(),
            "IsolationForest RowMajor vs Csr",
        );

        // .arbor v1 binary roundtrip preserves fitted IsolationForest & RF ensembles bit-for-bit.
        let iso_bytes = m_rm.ensemble().to_arbor_bytes();
        let iso_dec = TreeEnsemble::from_arbor_bytes(&iso_bytes).unwrap();
        assert_eq!(&iso_dec, m_rm.ensemble());
        let rf_bytes = folded_rf.ensemble().to_arbor_bytes();
        let rf_dec = TreeEnsemble::from_arbor_bytes(&rf_bytes).unwrap();
        assert_eq!(&rf_dec, folded_rf.ensemble());
    }
}
