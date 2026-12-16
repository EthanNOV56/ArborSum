//! Milestone M5 full industrial GBDT benchmark, differential parity, and verification suite.
//!
//! `m5_bench` is implemented entirely in safe Rust (`#![forbid(unsafe_code)]`) with zero
//! non-test `.unwrap()`/`.expect()`/`panic!()` calls and exposes three reproducible benchmark
//! suites via `arborsum-bench bench-m5`:
//!
//! 1. **Categorical Parity (`categorical-parity`)**:
//!    - Canonical [`WorkloadKind::CategoricalRich`] across both binary classification
//!      (`BinaryLogLoss`, reporting `logloss` / `auc` / `accuracy`) and continuous regression
//!      (`L2`, reporting `rmse` / `r2`).
//!    - Head-to-head comparison of ArborSum exact Fisher categorical partitioning
//!      (`arborsum-fisher`) vs ArborSum numerical-code baseline (`arborsum-numerical-baseline`),
//!      native C++ LightGBM (`lightgbm-cat`, `categorical_feature=...`), and XGBoost
//!      (`xgboost-cat`, `--cat-cols ...`).
//!    - Verifies `1T == NT` `0`-ULP determinism and `0`-ULP raw-float vs quantized parity on
//!      adversarial categorical rows containing mapped, rare-folded, unseen (`9999`), negative
//!      (`-1`), and `NaN` entries.
//! 2. **Objectives Suite (`objectives-suite`)**:
//!    - Head-to-head parity and throughput across all 7 new Milestone M5 objectives:
//!      `L1`, `Huber(1.0)`, `Quantile(0.1)`, `Quantile(0.9)`, `Poisson(0.7)`, `Tweedie(1.5)`,
//!      `MulticlassSoftmax(K=4)`, and `LambdaRank(ndcg@5)` (with embedded 1-row, all-zero, and
//!      all-equal degenerate query groups).
//!    - Reports task-appropriate validation metrics (`MAE`, `Huber`, `Pinball`,
//!      `PoissonDeviance`, `TweedieDeviance`, `MultiLogLoss` + `accuracy`, `NDCG@5`), cross-engine
//!      prediction parity against LightGBM and `xgb_oracle`, phase timings, peak RSS, and
//!      `1T == NT` `0`-ULP determinism.
//! 3. **Constraints, GOSS & Early Stopping (`constraints-early-stop`)**:
//!    - **GOSS** (`top_rate = 0.2, other_rate = 0.1`) vs full-data GBDT and LightGBM GOSS
//!      (`data_sample_strategy=goss`): boost/total speedup, validation RMSE delta, and `1T == NT`
//!      `0`-ULP determinism.
//!    - **Monotone Constraints** (`[+1, -1, 0, +1, -1, 0, ...]`) on both `L2` and `L1` (where
//!      LightGBM aborts via `Log::Fatal`): verifies `0 / 10,000` global monotonicity violations,
//!      overhead, metric, and `1T == NT` `0`-ULP determinism.
//!    - **Interaction Constraints** (`[[0, 1], [2, 3]]`): walks every root-to-leaf path across the
//!      entire fitted ensemble to prove `0` illegal whole-path interactions.
//!    - **Incremental `EvalSet` Early Stopping** across built-in loss (`Rmse`), `BinaryAuc`, and
//!      `NdcgAtK(5)`: verifies `best_iteration`, truncated `num_trees()`, `0`-ULP incremental vs
//!      batch evaluation parity, and speedup over naive post-hoc full-ensemble batch evaluation.

#![forbid(unsafe_code)]

use std::collections::BTreeMap;
use std::ffi::OsStr;
use std::fmt::Write as _;
use std::fs::File;
use std::io::{BufWriter, Write as _};
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicU64, Ordering};
use std::time::Instant;

use arborsum::{
    ArborError, BinaryAuc, BinaryLogLoss, BoostingConfig, EvalSet, EvalTargets, FeatureKind,
    FitOptions, GbdtBooster, GbdtModel, GossConfig, HuberLoss, Mae, Metric, MulticlassLogLoss,
    NdcgAtK, ObjectiveSpec, PoissonDeviance, QuantileLoss, Result, Rmse, RowBlockView,
    RowMajorView, TreeGrowthConfig, TreeGrowthPolicy, TweedieDeviance,
};
use arborsum_core::config::MAX_LEAF_WISE_LEAVES;
use arborsum_core::{
    BinningConfig, CpuTopology, DEFAULT_SPIN_ITERS, DeterminismConfig, FlatTree, ParallelMode,
    ParallelismConfig, QuantizedDataset, RegularizationConfig, SplitMix64, SyntheticDataset,
    SyntheticSpec, ThreadPool, TreeEnsemble, WorkloadKind, WorkloadScale, Xoshiro256PlusPlus,
};
use serde::{Deserialize, Serialize};

use crate::csv_io::{read_predictions_file, write_dataset_csv_file};
use crate::m1_bench::TopologySummary;
use crate::oracle::{
    DEFAULT_LIGHTGBM_EXE, DEFAULT_XGBOOST_EXE, ENV_LIGHTGBM_BIN, ENV_XGBOOST_BIN, ResolvedBinary,
    XgbPhaseMetrics, categorical_feature_indices, resolve_oracle_binary_with,
};
use crate::parity::{ParityMetrics, compute_parity, eval_binary_metrics, eval_regression_metrics};
use crate::perf::{
    CommandRunOptions, PerfAvailability, PerfStatSummary, probe_perf_availability,
    read_self_peak_rss_kb, run_monitored_command, validate_cpu_list,
};

static M5_WORKDIR_NONCE: AtomicU64 = AtomicU64::new(0);

/// Number of random pairwise checks enforced for every monotone constraint verification.
pub const M5_MONOTONE_CHECK_PAIRS: usize = 10_000;

/// Benchmark suite selector for `arborsum-bench bench-m5`.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "kebab-case")]
pub enum M5Suite {
    /// Run all three Milestone M5 suites (`categorical-parity`, `objectives-suite`, `constraints-early-stop`).
    #[default]
    All,
    /// Run only Suite 1 (`CategoricalRich` Fisher categorical parity vs LightGBM and XGBoost).
    CategoricalParity,
    /// Run only Suite 2 (all 7 new M5 objectives vs LightGBM and XGBoost).
    ObjectivesSuite,
    /// Run only Suite 3 (GOSS, monotone/interaction constraints, and incremental early stopping).
    ConstraintsEarlyStop,
}

impl M5Suite {
    /// Canonical kebab-case CLI/report identifier.
    #[must_use]
    pub const fn slug(self) -> &'static str {
        match self {
            Self::All => "all",
            Self::CategoricalParity => "categorical-parity",
            Self::ObjectivesSuite => "objectives-suite",
            Self::ConstraintsEarlyStop => "constraints-early-stop",
        }
    }

    #[inline]
    const fn includes_categorical_parity(self) -> bool {
        matches!(self, Self::All | Self::CategoricalParity)
    }

    #[inline]
    const fn includes_objectives_suite(self) -> bool {
        matches!(self, Self::All | Self::ObjectivesSuite)
    }

    #[inline]
    const fn includes_constraints_early_stop(self) -> bool {
        matches!(self, Self::All | Self::ConstraintsEarlyStop)
    }
}

/// Dataset scale tier for `arborsum-bench bench-m5`.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "kebab-case")]
pub enum M5Scale {
    /// Fast smoke scale for CI and quick verification (`< 5s` full suite).
    Smoke,
    /// Medium scale for iterative benchmarking and C++ parity checks.
    #[default]
    Standard,
    /// Full scale for production throughput and hardware-counter profiling.
    Full,
}

impl M5Scale {
    /// Canonical kebab-case CLI/report identifier.
    #[must_use]
    pub const fn slug(self) -> &'static str {
        match self {
            Self::Smoke => "smoke",
            Self::Standard => "standard",
            Self::Full => "full",
        }
    }
}

impl From<WorkloadScale> for M5Scale {
    fn from(value: WorkloadScale) -> Self {
        match value {
            WorkloadScale::Smoke => Self::Smoke,
            WorkloadScale::Standard => Self::Standard,
            WorkloadScale::Full => Self::Full,
        }
    }
}

impl From<M5Scale> for WorkloadScale {
    fn from(value: M5Scale) -> Self {
        match value {
            M5Scale::Smoke => Self::Smoke,
            M5Scale::Standard => Self::Standard,
            M5Scale::Full => Self::Full,
        }
    }
}

/// Engine variant executed across Milestone M5 comparison suites.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Serialize, Deserialize)]
#[serde(rename_all = "kebab-case")]
pub enum M5Engine {
    /// ArborSum with native Fisher optimal categorical partitioning.
    ArborsumFisher,
    /// ArborSum treating categorical codes as numerical values (ablation baseline).
    ArborsumNumericalBaseline,
    /// ArborSum standard GBDT (full data).
    Arborsum,
    /// ArborSum with GOSS (`top_rate = 0.2, other_rate = 0.1`).
    ArborsumGoss,
    /// Native C++ LightGBM CLI (`force_col_wise=true`).
    Lightgbm,
    /// Native C++ LightGBM CLI with GOSS (`data_sample_strategy=goss`).
    LightgbmGoss,
    /// Native C++ XGBoost C-API oracle (`xgb_oracle`, `--grow-policy lossguide`).
    Xgboost,
}

impl M5Engine {
    /// Stable kebab-case identifier for JSON, Markdown, and perf-worker routing.
    #[must_use]
    pub const fn slug(self) -> &'static str {
        match self {
            Self::ArborsumFisher => "arborsum-fisher",
            Self::ArborsumNumericalBaseline => "arborsum-numerical-baseline",
            Self::Arborsum => "arborsum",
            Self::ArborsumGoss => "arborsum-goss",
            Self::Lightgbm => "lightgbm",
            Self::LightgbmGoss => "lightgbm-goss",
            Self::Xgboost => "xgboost",
        }
    }
}

/// Validated configuration for [`run_m5_bench`] and `arborsum-bench bench-m5`.
#[derive(Clone, Debug, PartialEq)]
pub struct M5BenchConfig {
    /// Selected benchmark suite (`all`, `categorical-parity`, `objectives-suite`, `constraints-early-stop`).
    pub suite: M5Suite,
    /// Dataset scale tier (`--smoke` overrides this to [`M5Scale::Smoke`]).
    pub scale: M5Scale,
    /// Master deterministic PRNG seed for dataset generation and model training.
    pub seed: u64,
    /// Explicit thread count (`None` auto-detects L3-coherent cores via [`CpuTopology::detect`]).
    pub threads: Option<usize>,
    /// Timed repeat count (`None` resolves to `1` smoke, `3` standard, `5` full; `Some(0)` rejected).
    pub repeats: Option<usize>,
    /// Busy-wait spin iterations before OS parking inside [`ThreadPool`].
    pub spin_iters: u32,
    /// Boosting iterations (`None` resolves to `10` smoke, `50` standard, `100` full; `Some(0)` rejected).
    pub n_estimators: Option<u32>,
    /// Boosting learning rate (`eta`, default `0.1`).
    pub learning_rate: f64,
    /// Maximum leaves per tree for leaf-wise / `lossguide` growth (default `31`).
    pub num_leaves: u32,
    /// Enable `deterministic = true` bit-exact `1T == NT` mode.
    pub deterministic: bool,
    /// Fraction of rows assigned to the training split (`(0.0, 1.0)`, default `0.8`).
    pub train_fraction: f64,
    /// Fast smoke override (`true` forces [`M5Scale::Smoke`]).
    pub smoke: bool,
    /// Collect Linux `perf stat -x, --no-scale` hardware counters via isolated worker runs.
    pub perf_stat: bool,
    /// Optional CPU affinity list passed to `taskset -c <LIST>` outside `perf stat`.
    pub pin_cpus: Option<String>,
    /// Optional persistent working directory for oracle CSVs, models, and prediction files.
    pub work_dir: Option<PathBuf>,
    /// Explicit LightGBM executable override (`--lightgbm-bin`).
    pub lightgbm_bin: Option<PathBuf>,
    /// Explicit `xgb_oracle` executable override (`--xgboost-bin`).
    pub xgboost_bin: Option<PathBuf>,
    /// Return an explicit error if required external oracle binaries cannot be resolved.
    pub require_oracles: bool,
}

impl Default for M5BenchConfig {
    fn default() -> Self {
        Self {
            suite: M5Suite::All,
            scale: M5Scale::Standard,
            seed: 42,
            threads: None,
            repeats: None,
            spin_iters: DEFAULT_SPIN_ITERS,
            n_estimators: None,
            learning_rate: 0.1,
            num_leaves: 31,
            deterministic: true,
            train_fraction: 0.8,
            smoke: false,
            perf_stat: false,
            pin_cpus: None,
            work_dir: None,
            lightgbm_bin: None,
            xgboost_bin: None,
            require_oracles: false,
        }
    }
}

impl M5BenchConfig {
    /// Returns the effective scale tier (`Smoke` whenever `self.smoke` is set).
    #[must_use]
    pub const fn effective_scale(&self) -> M5Scale {
        if self.smoke {
            M5Scale::Smoke
        } else {
            self.scale
        }
    }

    /// Returns `true` when running at [`M5Scale::Smoke`].
    #[must_use]
    pub const fn is_smoke(&self) -> bool {
        matches!(self.effective_scale(), M5Scale::Smoke)
    }

    /// Returns the resolved repeat count (`1` smoke, `3` standard, `5` full).
    #[must_use]
    pub const fn effective_repeats(&self) -> usize {
        match self.repeats {
            Some(r) => r,
            None => match self.effective_scale() {
                M5Scale::Smoke => 1,
                M5Scale::Standard => 3,
                M5Scale::Full => 5,
            },
        }
    }

    /// Returns the resolved boosting iteration count (`10` smoke, `50` standard, `100` full).
    #[must_use]
    pub const fn effective_n_estimators(&self) -> u32 {
        match self.n_estimators {
            Some(n) => n,
            None => match self.effective_scale() {
                M5Scale::Smoke => 10,
                M5Scale::Standard => 50,
                M5Scale::Full => 100,
            },
        }
    }

    /// Strictly validates all CLI flags and hyperparameters without silent clamping,
    /// returning the resolved thread count.
    pub fn validate(&self, topology: &CpuTopology) -> Result<usize> {
        let parallel_cfg = ParallelismConfig {
            num_threads: self.threads,
            mode: ParallelMode::Auto,
        };
        let effective_threads = topology.resolve_num_threads(&parallel_cfg)?;

        if let Some(0) = self.repeats {
            return Err(ArborError::InvalidConfig {
                field: "repeats",
                reason: "must be >= 1, got 0".to_string(),
            });
        }
        if let Some(0) = self.n_estimators {
            return Err(ArborError::InvalidConfig {
                field: "n_estimators",
                reason: "must be >= 1, got 0".to_string(),
            });
        }
        if !self.learning_rate.is_finite() || self.learning_rate <= 0.0 {
            return Err(ArborError::InvalidConfig {
                field: "learning_rate",
                reason: format!("must be finite and > 0.0, got {}", self.learning_rate),
            });
        }
        if !(2..=MAX_LEAF_WISE_LEAVES).contains(&self.num_leaves) {
            return Err(ArborError::InvalidConfig {
                field: "num_leaves",
                reason: format!(
                    "must be in 2..={MAX_LEAF_WISE_LEAVES}, got {}",
                    self.num_leaves
                ),
            });
        }
        if !self.train_fraction.is_finite()
            || self.train_fraction <= 0.0
            || self.train_fraction >= 1.0
        {
            return Err(ArborError::InvalidConfig {
                field: "train_fraction",
                reason: format!(
                    "must be finite and strictly in (0.0, 1.0), got {}",
                    self.train_fraction
                ),
            });
        }
        if let Some(cpulist) = &self.pin_cpus {
            validate_cpu_list(cpulist)?;
        }
        Ok(effective_threads)
    }
}

// ============================================================================
// Structured Report Schemas (JSON + GFM Markdown)
// ============================================================================

/// Task-appropriate validation quality metrics for a single engine run.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct M5ValidationMetric {
    /// Primary task metric name (e.g. `"binary_logloss"`, `"rmse"`, `"mae"`, `"huber"`,
    /// `"pinball"`, `"poisson_deviance"`, `"tweedie_deviance"`, `"multi_logloss"`, `"ndcg@5"`).
    pub primary_name: String,
    /// Primary task metric value on the held-out test split.
    pub primary_value: f64,
    /// Whether larger values of `primary_value` are better.
    pub primary_higher_is_better: bool,
    /// Optional secondary metric name (e.g. `"auc"`, `"r2"`, `"accuracy"`).
    #[serde(skip_serializing_if = "Option::is_none")]
    pub secondary_name: Option<String>,
    /// Optional secondary metric value.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub secondary_value: Option<f64>,
    /// Optional tertiary metric name (e.g. `"accuracy"` for binary tasks reporting logloss + AUC + accuracy).
    #[serde(skip_serializing_if = "Option::is_none")]
    pub tertiary_name: Option<String>,
    /// Optional tertiary metric value.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub tertiary_value: Option<f64>,
}

/// Captured timing, memory, validation quality, and verification telemetry for one engine run.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct M5EngineRunMetrics {
    /// Quantization wall time in milliseconds (`Some` for ArborSum, `None` for C++ CLIs).
    #[serde(skip_serializing_if = "Option::is_none")]
    pub quantize_ms: Option<f64>,
    /// Pure boosting wall time in milliseconds (`Some` for ArborSum, `None` for C++ CLIs).
    #[serde(skip_serializing_if = "Option::is_none")]
    pub boost_ms: Option<f64>,
    /// Combined training wall time (`quantize_ms + boost_ms` for ArborSum, train wall ms for oracles).
    pub train_total_ms: f64,
    /// Held-out prediction wall time in milliseconds.
    pub predict_ms: f64,
    /// Boosting throughput in trees per second (`num_trees / (boost_ms_or_train_ms / 1000)`).
    pub trees_per_sec: f64,
    /// Peak resident set size in KiB, when available.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub peak_rss_kb: Option<u64>,
    /// Task-appropriate validation quality metrics on the held-out split.
    pub validation: M5ValidationMetric,
    /// Total fitted trees in the ensemble (`Some` for ArborSum).
    #[serde(skip_serializing_if = "Option::is_none")]
    pub num_trees: Option<usize>,
    /// Count of categorical internal split nodes across the ensemble (Suite 1 ArborSum Fisher).
    #[serde(skip_serializing_if = "Option::is_none")]
    pub categorical_split_count: Option<usize>,
    /// Whether `1T == NT` `0`-ULP determinism passed (`Some(true)` for ArborSum when deterministic).
    #[serde(skip_serializing_if = "Option::is_none")]
    pub determinism_1t_vs_nt_verified: Option<bool>,
    /// Phase timing breakdown reported by `xgb_oracle --metrics-json-out`.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub xgb_phases: Option<XgbPhaseMetrics>,
    /// Hardware performance counters collected via `perf stat -x, --no-scale`.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub perf_stat: Option<PerfStatSummary>,
}

/// Execution outcome for an engine run.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(tag = "status", rename_all = "snake_case")]
pub enum M5RunStatus {
    /// Engine executed cleanly and produced validated predictions.
    Completed(Box<M5EngineRunMetrics>),
    /// External C++ oracle binary was unavailable and skipped gracefully.
    Skipped {
        /// Human-readable skip diagnostic.
        reason: String,
    },
}

/// Per-engine entry inside a comparison task.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct M5EngineReport {
    /// Engine variant identifier.
    pub engine: M5Engine,
    /// Completed metrics or graceful skip status.
    pub outcome: M5RunStatus,
}

/// Cross-engine numerical parity comparison over shared held-out predictions.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct M5ParityReport {
    /// Left-hand engine in `compute_parity(lhs, rhs)`.
    pub lhs_engine: M5Engine,
    /// Right-hand engine in `compute_parity(lhs, rhs)`.
    pub rhs_engine: M5Engine,
    /// Exact `f64` prediction parity diagnostics.
    pub metrics: ParityMetrics,
}

/// Suite 1 report for one task (`binary` or `regression`) on canonical `WorkloadKind::CategoricalRich`.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct M5CategoricalTaskReport {
    /// Task identifier (`"categorical-rich-binary"` or `"categorical-rich-regression"`).
    pub task_id: String,
    /// Objective label (`"BinaryLogLoss"` or `"L2"`).
    pub objective: String,
    /// Total dataset rows (`n_train + n_test`).
    pub n_rows: usize,
    /// Training rows.
    pub n_train: usize,
    /// Test rows.
    pub n_test: usize,
    /// Total feature columns.
    pub n_cols: usize,
    /// Zero-based categorical column indices.
    pub categorical_cols: Vec<usize>,
    /// Maximum categorical cardinality present in this dataset.
    pub max_cardinality: u32,
    /// Canonical 64-bit dataset checksum (`0x{:016x}`).
    pub dataset_checksum_hex: String,
    /// Whether ArborSum Fisher beat ArborSum numerical-code baseline on primary validation metric.
    pub fisher_beats_numerical_baseline: bool,
    /// Whether `1T == NT` `0`-ULP determinism passed on `arborsum-fisher`.
    pub determinism_1t_vs_nt_verified: bool,
    /// Number of adversarial rows tested for raw-float vs quantized categorical parity
    /// (mapped + rare-folded + unseen `9999` + negative `-1` + `NaN`).
    pub raw_vs_quant_adversarial_rows: usize,
    /// Whether raw-float `FlatTree` inference matched quantized `QuantTreeNode` scoring to `0` ULPs.
    pub raw_vs_quant_zero_ulp_verified: bool,
    /// Absolute difference between raw-float and quantized evaluation on the adversarial slice (`0.0`).
    pub raw_vs_quant_max_abs_diff: f64,
    /// Per-engine runs (`arborsum-fisher`, `arborsum-numerical-baseline`, `lightgbm`, `xgboost`).
    pub runs: Vec<M5EngineReport>,
    /// Cross-engine numerical parity diagnostics.
    pub parity: Vec<M5ParityReport>,
}

/// Suite 2 report for one of the 7 new Milestone M5 objective benchmark cases.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct M5ObjectiveCaseReport {
    /// Stable case slug (`"l1"`, `"huber"`, `"quantile-p10"`, `"quantile-p90"`, `"poisson"`,
    /// `"tweedie-p15"`, `"multiclass-k4"`, `"lambdarank-ndcg5"`).
    pub case_id: String,
    /// Human-readable objective description.
    pub objective_label: String,
    /// Output width per row (`1` for scalar/ranking, `4` for `MulticlassSoftmax(K=4)`).
    pub num_outputs: usize,
    /// Training rows.
    pub n_train: usize,
    /// Test rows.
    pub n_test: usize,
    /// Feature columns.
    pub n_cols: usize,
    /// Count of embedded degenerate ranking groups (1-row, all-zero, all-equal) for `LambdaRank`.
    pub degenerate_groups_embedded: usize,
    /// Whether `1T == NT` `0`-ULP determinism passed on ArborSum.
    pub determinism_1t_vs_nt_verified: bool,
    /// Whether predictions and metrics contained zero `NaN` or `±inf` entries.
    pub zero_nan_verified: bool,
    /// Per-engine runs (`arborsum`, `lightgbm`, `xgboost`).
    pub runs: Vec<M5EngineReport>,
    /// Cross-engine numerical parity diagnostics.
    pub parity: Vec<M5ParityReport>,
}

/// Suite 3A report comparing GOSS (`top_rate = 0.2, other_rate = 0.1`) vs full-data GBDT and LightGBM GOSS.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct M5GossReport {
    /// Training rows.
    pub n_train: usize,
    /// Test rows.
    pub n_test: usize,
    /// Feature columns.
    pub n_cols: usize,
    /// Configured `top_rate`.
    pub top_rate: f64,
    /// Configured `other_rate`.
    pub other_rate: f64,
    /// ArborSum full-data pure boosting time (ms).
    pub arborsum_full_boost_ms: f64,
    /// ArborSum full-data total training time (ms).
    pub arborsum_full_train_total_ms: f64,
    /// ArborSum full-data validation RMSE.
    pub arborsum_full_rmse: f64,
    /// ArborSum full-data validation `R^2`.
    pub arborsum_full_r2: f64,
    /// ArborSum GOSS pure boosting time (ms).
    pub arborsum_goss_boost_ms: f64,
    /// ArborSum GOSS total training time (ms).
    pub arborsum_goss_train_total_ms: f64,
    /// ArborSum GOSS validation RMSE.
    pub arborsum_goss_rmse: f64,
    /// ArborSum GOSS validation `R^2`.
    pub arborsum_goss_r2: f64,
    /// Boost-loop speedup (`arborsum_full_boost_ms / arborsum_goss_boost_ms`).
    pub goss_boost_speedup: f64,
    /// Total training speedup (`arborsum_full_train_total_ms / arborsum_goss_train_total_ms`).
    pub goss_total_speedup: f64,
    /// Signed validation RMSE delta (`goss_rmse - full_rmse`).
    pub rmse_delta: f64,
    /// Relative validation RMSE delta in percent (`100 * rmse_delta / full_rmse`).
    pub rmse_rel_delta_pct: f64,
    /// Whether `1T == NT` `0`-ULP determinism passed for ArborSum GOSS.
    pub determinism_1t_vs_nt_verified: bool,
    /// Hardware counters for ArborSum GOSS, when `--perf-stat` is active.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub arborsum_goss_perf_stat: Option<PerfStatSummary>,
    /// Native C++ LightGBM GOSS (`data_sample_strategy=goss`) outcome.
    pub lightgbm_goss: M5RunStatus,
    /// Cross-engine parity between ArborSum GOSS and LightGBM GOSS (when LightGBM ran).
    #[serde(skip_serializing_if = "Option::is_none")]
    pub goss_vs_lightgbm_parity: Option<ParityMetrics>,
}

/// Suite 3B report verifying global monotonicity across `10,000` random pairwise perturbations.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct M5MonotoneReport {
    /// Objective slug (`"l2"` or `"l1"`).
    pub objective: String,
    /// Validation metric name (`"rmse"` or `"mae"`).
    pub metric_name: String,
    /// Training rows.
    pub n_train: usize,
    /// Test rows.
    pub n_test: usize,
    /// Feature columns.
    pub n_cols: usize,
    /// Monotone constraint vector (`{-1, 0, +1}`).
    pub constraints: Vec<i8>,
    /// Unconstrained boosting time (ms).
    pub unconstrained_boost_ms: f64,
    /// Monotone-constrained boosting time (ms).
    pub constrained_boost_ms: f64,
    /// Percentage timing overhead (`100 * (constrained - unconstrained) / unconstrained`).
    pub overhead_pct: f64,
    /// Unconstrained validation metric.
    pub unconstrained_metric: f64,
    /// Monotone-constrained validation metric.
    pub constrained_metric: f64,
    /// Number of random `(x, x + delta * e_j)` test pairs evaluated (`10,000`).
    pub checked_pairs: usize,
    /// Count of global monotonicity violations (`0` required).
    pub violations: usize,
    /// Whether `1T == NT` `0`-ULP determinism passed on the constrained model.
    pub determinism_1t_vs_nt_verified: bool,
    /// Upstream compatibility note (highlighting LightGBM's `L1 + monotone` fatal crash).
    pub upstream_note: String,
    /// Hardware counters when `--perf-stat` is active.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub perf_stat: Option<PerfStatSummary>,
}

/// Suite 3C report verifying whole-path single-group feature interaction constraints across an ensemble.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct M5InteractionReport {
    /// Training rows.
    pub n_train: usize,
    /// Test rows.
    pub n_test: usize,
    /// Feature columns.
    pub n_cols: usize,
    /// Configured allowed interaction groups (`[[0, 1], [2, 3]]`).
    pub groups: Vec<Vec<usize>>,
    /// Unconstrained boosting time (ms).
    pub unconstrained_boost_ms: f64,
    /// Interaction-constrained boosting time (ms).
    pub constrained_boost_ms: f64,
    /// Percentage timing overhead.
    pub overhead_pct: f64,
    /// Unconstrained validation RMSE.
    pub unconstrained_rmse: f64,
    /// Interaction-constrained validation RMSE.
    pub constrained_rmse: f64,
    /// Number of fitted trees verified.
    pub num_trees: usize,
    /// Total root-to-leaf paths audited across all trees in the ensemble.
    pub total_paths_checked: usize,
    /// Count of root-to-leaf paths violating whole-path single-group containment (`0` required).
    pub illegal_paths: usize,
    /// Whether `1T == NT` `0`-ULP determinism passed on the constrained model.
    pub determinism_1t_vs_nt_verified: bool,
    /// Hardware counters when `--perf-stat` is active.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub perf_stat: Option<PerfStatSummary>,
}

/// Suite 3D report verifying incremental `EvalSet` early stopping, truncation, and `0`-ULP batch parity.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct M5EarlyStoppingReport {
    /// Case identifier (`"l2-builtin-rmse"`, `"binary-auc"`, `"lambdarank-ndcg5"`).
    pub case_id: String,
    /// Objective label.
    pub objective: String,
    /// Validation metric name (`"rmse"`, `"auc"`, `"ndcg"`).
    pub metric_name: String,
    /// Whether higher metric values are better.
    pub higher_is_better: bool,
    /// Training rows.
    pub n_train: usize,
    /// Validation rows.
    pub n_val: usize,
    /// Configured maximum boosting iterations (`n_estimators`).
    pub max_estimators: u32,
    /// Configured `early_stopping_rounds` patience.
    pub patience: u32,
    /// Total boosting iterations actually executed before stopping.
    pub executed_iterations: usize,
    /// Zero-based `best_iteration` reported by [`GbdtModel::best_iteration`].
    pub best_iteration: usize,
    /// Best validation score reported by [`GbdtModel::best_score`].
    pub best_score: f64,
    /// Truncated ensemble tree count (`(best_iteration + 1) * num_outputs`).
    pub retained_trees: usize,
    /// Whether training stopped strictly before `max_estimators`.
    pub stopped_early: bool,
    /// Whether incremental `EvalSet` validation score matched batch `Metric::evaluate` to `0` ULPs.
    pub incremental_vs_batch_zero_ulp: bool,
    /// Maximum absolute difference between incremental and batch validation metrics across all executed iterations (`0.0`).
    pub incremental_vs_batch_max_abs_diff: f64,
    /// Whether `1T == NT` `0`-ULP determinism passed (same `best_iteration`, `best_score`, and truncated trees).
    pub determinism_1t_vs_nt_verified: bool,
    /// Wall time for incremental `EvalSet` early-stopping fit (ms).
    pub incremental_fit_ms: f64,
    /// Wall time for training without eval over `executed_iterations` trees (ms).
    pub fit_without_eval_ms: f64,
    /// Wall time for naive post-hoc full-ensemble batch re-evaluation across `0..executed_iterations` (ms).
    pub naive_batch_eval_ms: f64,
    /// End-to-end speedup of incremental early stopping vs `fit_without_eval_ms + naive_batch_eval_ms`.
    pub incremental_vs_naive_speedup: f64,
    /// Hardware counters when `--perf-stat` is active.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub perf_stat: Option<PerfStatSummary>,
}

/// Consolidated Suite 3 report (`constraints-early-stop`).
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct M5ConstraintsEarlyStopReport {
    /// Suite 3A: GOSS vs full-data GBDT and LightGBM GOSS.
    pub goss: M5GossReport,
    /// Suite 3B: Monotone constraints on `L2` and `L1` (`0 / 10,000` violations).
    pub monotone: Vec<M5MonotoneReport>,
    /// Suite 3C: Interaction constraints whole-path proof (`0` illegal paths).
    pub interaction: M5InteractionReport,
    /// Suite 3D: Incremental `EvalSet` early stopping (`Rmse`, `BinaryAuc`, `NdcgAtK`).
    pub early_stopping: Vec<M5EarlyStoppingReport>,
}

/// Top-level structured report emitted by `arborsum-bench bench-m5`.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct M5BenchReport {
    /// Workspace facade version (`arborsum::VERSION`).
    pub arborsum_version: String,
    /// Selected benchmark suite slug.
    pub suite: String,
    /// Effective dataset scale slug.
    pub scale: String,
    /// Master deterministic PRNG seed.
    pub seed: u64,
    /// Explicit CLI thread override, if supplied.
    pub requested_threads: Option<usize>,
    /// Effective resolved thread count.
    pub effective_threads: usize,
    /// Explicit CLI repeat override, if supplied.
    pub requested_repeats: Option<usize>,
    /// Effective resolved repeat count (`>= 1`).
    pub effective_repeats: usize,
    /// Configured [`ThreadPool`] spin iterations.
    pub spin_iters: u32,
    /// Whether fast `--smoke` settings were active.
    pub smoke: bool,
    /// Effective boosting iterations.
    pub n_estimators: u32,
    /// Configured learning rate (`eta`).
    pub learning_rate: f64,
    /// Configured `num_leaves`.
    pub num_leaves: u32,
    /// Whether `deterministic = true` mode was active.
    pub deterministic: bool,
    /// Optional CPU affinity mask passed via `--pin-cpus`.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub pin_cpus: Option<String>,
    /// Preflight `perf stat` availability result when `--perf-stat` was requested.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub perf_availability: Option<PerfAvailability>,
    /// Resolved LightGBM executable path, if found.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub lightgbm_binary: Option<String>,
    /// Resolved `xgb_oracle` executable path, if found.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub xgboost_binary: Option<String>,
    /// Detected host CPU and L3-cache topology.
    pub topology: TopologySummary,
    /// Suite 1: `CategoricalRich` binary & regression parity reports.
    pub categorical_parity: Vec<M5CategoricalTaskReport>,
    /// Suite 2: All 7 new M5 objective parity & speed reports.
    pub objectives_suite: Vec<M5ObjectiveCaseReport>,
    /// Suite 3: GOSS, monotone/interaction constraints, and incremental early stopping.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub constraints_early_stop: Option<M5ConstraintsEarlyStopReport>,
}

// ============================================================================
// Public Entrypoints
// ============================================================================

/// Executes the Milestone M5 benchmark suite using live process environment variables for
/// C++ oracle discovery (`ARBORSUM_LIGHTGBM_BIN`, `ARBORSUM_XGBOOST_BIN`, `PATH`).
pub fn run_m5_bench(config: &M5BenchConfig) -> Result<M5BenchReport> {
    let lgb_env = std::env::var_os(ENV_LIGHTGBM_BIN);
    let xgb_env = std::env::var_os(ENV_XGBOOST_BIN);
    let path_env = std::env::var_os("PATH");
    run_m5_bench_with_env(
        config,
        lgb_env.as_deref(),
        xgb_env.as_deref(),
        path_env.as_deref(),
    )
}

/// Executes the Milestone M5 benchmark suite with explicit environment overrides for
/// deterministic integration testing.
pub fn run_m5_bench_with_env(
    config: &M5BenchConfig,
    lgb_env: Option<&OsStr>,
    xgb_env: Option<&OsStr>,
    path_env: Option<&OsStr>,
) -> Result<M5BenchReport> {
    let topology = CpuTopology::detect();
    let effective_threads = config.validate(&topology)?;
    let effective_scale = config.effective_scale();
    let effective_repeats = config.effective_repeats();
    let effective_n_estimators = config.effective_n_estimators();

    let lgb_bin = resolve_oracle_binary_with(
        config.lightgbm_bin.as_deref(),
        lgb_env,
        path_env,
        ENV_LIGHTGBM_BIN,
        DEFAULT_LIGHTGBM_EXE,
    )?;
    let xgb_bin = resolve_oracle_binary_with(
        config.xgboost_bin.as_deref(),
        xgb_env,
        path_env,
        ENV_XGBOOST_BIN,
        DEFAULT_XGBOOST_EXE,
    )?;

    if config.require_oracles {
        let mut missing = Vec::new();
        if lgb_bin.is_none() {
            missing.push(format!(
                "LightGBM (--lightgbm-bin / {ENV_LIGHTGBM_BIN} / '{DEFAULT_LIGHTGBM_EXE}' on PATH)"
            ));
        }
        let needs_xgb =
            config.suite.includes_categorical_parity() || config.suite.includes_objectives_suite();
        if needs_xgb && xgb_bin.is_none() {
            missing.push(format!(
                "XGBoost (--xgboost-bin / {ENV_XGBOOST_BIN} / '{DEFAULT_XGBOOST_EXE}' on PATH)"
            ));
        }
        if !missing.is_empty() {
            return Err(ArborError::InvalidConfig {
                field: "require_oracles",
                reason: format!("missing required oracle binary: {}", missing.join("; ")),
            });
        }
    }

    let perf_availability = config.perf_stat.then(probe_perf_availability);
    let perf_active = matches!(perf_availability, Some(PerfAvailability::Available { .. }));

    let pool_nt = ThreadPool::with_spin_iters(effective_threads, config.spin_iters)?;
    let pool_1t = ThreadPool::with_spin_iters(1, config.spin_iters)?;
    let work_guard = M5WorkDirHandle::prepare(config.work_dir.as_deref())?;

    let categorical_parity = if config.suite.includes_categorical_parity() {
        run_suite1_categorical_parity(
            config,
            effective_scale,
            effective_threads,
            effective_repeats,
            effective_n_estimators,
            lgb_bin.as_ref(),
            xgb_bin.as_ref(),
            perf_active,
            work_guard.path(),
            &pool_nt,
            &pool_1t,
        )?
    } else {
        Vec::new()
    };

    let objectives_suite = if config.suite.includes_objectives_suite() {
        run_suite2_objectives(
            config,
            effective_scale,
            effective_threads,
            effective_repeats,
            effective_n_estimators,
            lgb_bin.as_ref(),
            xgb_bin.as_ref(),
            perf_active,
            work_guard.path(),
            &pool_nt,
            &pool_1t,
        )?
    } else {
        Vec::new()
    };

    let constraints_early_stop = if config.suite.includes_constraints_early_stop() {
        Some(run_suite3_constraints_and_early_stopping(
            config,
            effective_scale,
            effective_threads,
            effective_repeats,
            effective_n_estimators,
            lgb_bin.as_ref(),
            perf_active,
            work_guard.path(),
            &pool_nt,
            &pool_1t,
        )?)
    } else {
        None
    };

    Ok(M5BenchReport {
        arborsum_version: arborsum::VERSION.to_string(),
        suite: config.suite.slug().to_string(),
        scale: effective_scale.slug().to_string(),
        seed: config.seed,
        requested_threads: config.threads,
        effective_threads,
        requested_repeats: config.repeats,
        effective_repeats,
        spin_iters: config.spin_iters,
        smoke: config.is_smoke(),
        n_estimators: effective_n_estimators,
        learning_rate: config.learning_rate,
        num_leaves: config.num_leaves,
        deterministic: config.deterministic,
        pin_cpus: config.pin_cpus.clone(),
        perf_availability,
        lightgbm_binary: lgb_bin.map(|b| b.path.display().to_string()),
        xgboost_binary: xgb_bin.map(|b| b.path.display().to_string()),
        topology: TopologySummary::from_topology(&topology),
        categorical_parity,
        objectives_suite,
        constraints_early_stop,
    })
}

/// Runs a single isolated ArborSum benchmark target for `--perf-stat` worker instrumentation.
///
/// Supported `worker_spec` formats:
/// - `cat:<categorical-rich-binary|categorical-rich-regression>:<arborsum-fisher|arborsum-numerical-baseline>`
/// - `obj:<l1|huber|quantile-p10|quantile-p90|poisson|tweedie-p15|multiclass-k4|lambdarank-ndcg5>`
/// - `constraint:<goss|monotone-l2|monotone-l1|interaction|early-stop-l2>`
pub fn run_m5_perf_worker(config: &M5BenchConfig, worker_spec: &str) -> Result<()> {
    let topology = CpuTopology::detect();
    let effective_threads = config.validate(&topology)?;
    let scale = config.effective_scale();
    let n_estimators = config.effective_n_estimators();
    let pool = ThreadPool::with_spin_iters(effective_threads, config.spin_iters)?;

    let parts: Vec<&str> = worker_spec.split(':').collect();
    match parts.as_slice() {
        ["cat", task_id, engine_slug] => {
            let is_binary = match *task_id {
                "categorical-rich-binary" => true,
                "categorical-rich-regression" => false,
                _ => {
                    return Err(ArborError::InvalidConfig {
                        field: "perf_worker",
                        reason: format!("unknown M5 categorical task '{task_id}'"),
                    });
                }
            };
            let use_fisher = match *engine_slug {
                "arborsum-fisher" => true,
                "arborsum-numerical-baseline" => false,
                _ => {
                    return Err(ArborError::InvalidConfig {
                        field: "perf_worker",
                        reason: format!("unknown M5 categorical engine '{engine_slug}'"),
                    });
                }
            };
            let (base_ds, reg_targets) = generate_categorical_rich_pair(scale, config.seed)?;
            let mut ds = base_ds;
            if !is_binary {
                ds.targets = reg_targets;
            }
            let train_rows = split_train_row_count(ds.n_rows, config.train_fraction);
            let (train_ds, _) = ds.split_train_test(train_rows)?;
            let kinds = if use_fisher {
                train_ds.feature_kinds.clone()
            } else {
                vec![FeatureKind::Numerical; train_ds.n_cols]
            };
            let objective = if is_binary {
                ObjectiveSpec::BinaryLogLoss
            } else {
                ObjectiveSpec::L2
            };
            let cfg = build_m5_boosting_config(
                objective,
                n_estimators,
                config.learning_rate,
                config.num_leaves,
                effective_threads,
                config.deterministic,
                config.seed,
                true,
            );
            let train_view =
                RowMajorView::try_new(&train_ds.features, train_ds.n_rows, train_ds.n_cols)?;
            let (qds, mappers) = QuantizedDataset::from_row_major_f32(
                train_view,
                &kinds,
                &cfg.binning,
                &cfg.determinism,
                &pool,
            )?;
            let booster = GbdtBooster::new(cfg)?;
            let model = booster.fit_quantized_with_pool(
                &qds,
                &mappers,
                &train_ds.targets,
                FitOptions::new().with_feature_kinds(&kinds),
                &pool,
            )?;
            std::hint::black_box(model.num_trees());
            Ok(())
        }
        ["obj", case_id] => {
            let case = ObjectiveBenchCase::from_slug(case_id)?;
            let data = generate_objective_dataset(case, scale, config.seed, config.train_fraction)?;
            let cfg = build_m5_boosting_config(
                case.objective_spec(),
                n_estimators,
                config.learning_rate,
                config.num_leaves,
                effective_threads,
                config.deterministic,
                config.seed,
                false,
            );
            let train_view =
                RowMajorView::try_new(&data.train.features, data.train.n_rows, data.train.n_cols)?;
            let (qds, mappers) = QuantizedDataset::from_row_major_f32(
                train_view,
                &data.train.feature_kinds,
                &cfg.binning,
                &cfg.determinism,
                &pool,
            )?;
            let mut opts = FitOptions::new().with_feature_kinds(&data.train.feature_kinds);
            if let Some(groups) = data.train_groups.as_deref() {
                opts = opts.with_groups(groups);
            }
            let booster = GbdtBooster::new(cfg)?;
            let model = booster.fit_quantized_with_pool(
                &qds,
                &mappers,
                &data.train.targets,
                opts,
                &pool,
            )?;
            std::hint::black_box(model.num_trees());
            Ok(())
        }
        ["constraint", target] => match *target {
            "goss" => {
                let ds = generate_goss_dataset(scale, config.seed)?;
                let train_rows = split_train_row_count(ds.n_rows, config.train_fraction);
                let (train_ds, _) = ds.split_train_test(train_rows)?;
                let mut cfg = build_m5_boosting_config(
                    ObjectiveSpec::L2,
                    n_estimators,
                    config.learning_rate,
                    config.num_leaves,
                    effective_threads,
                    config.deterministic,
                    config.seed,
                    false,
                );
                cfg.goss = Some(GossConfig {
                    top_rate: 0.2,
                    other_rate: 0.1,
                });
                let train_view =
                    RowMajorView::try_new(&train_ds.features, train_ds.n_rows, train_ds.n_cols)?;
                let model = GbdtBooster::new(cfg)?.fit_block_with_pool(
                    RowBlockView::from(train_view),
                    &train_ds.targets,
                    FitOptions::new(),
                    &pool,
                )?;
                std::hint::black_box(model.num_trees());
                Ok(())
            }
            "monotone-l2" | "monotone-l1" => {
                let objective = if *target == "monotone-l1" {
                    ObjectiveSpec::L1
                } else {
                    ObjectiveSpec::L2
                };
                let (train_ds, _, constraints) =
                    generate_monotone_dataset(scale, config.seed, config.train_fraction)?;
                let mut cfg = build_m5_boosting_config(
                    objective,
                    n_estimators,
                    config.learning_rate,
                    config.num_leaves,
                    effective_threads,
                    config.deterministic,
                    config.seed,
                    false,
                );
                cfg.monotone_constraints = Some(constraints);
                let train_view =
                    RowMajorView::try_new(&train_ds.features, train_ds.n_rows, train_ds.n_cols)?;
                let model = GbdtBooster::new(cfg)?.fit_block_with_pool(
                    RowBlockView::from(train_view),
                    &train_ds.targets,
                    FitOptions::new(),
                    &pool,
                )?;
                std::hint::black_box(model.num_trees());
                Ok(())
            }
            "interaction" => {
                let (train_ds, _, groups) =
                    generate_interaction_dataset(scale, config.seed, config.train_fraction)?;
                let mut cfg = build_m5_boosting_config(
                    ObjectiveSpec::L2,
                    n_estimators,
                    config.learning_rate,
                    config.num_leaves,
                    effective_threads,
                    config.deterministic,
                    config.seed,
                    false,
                );
                cfg.interaction_constraints = Some(groups);
                let train_view =
                    RowMajorView::try_new(&train_ds.features, train_ds.n_rows, train_ds.n_cols)?;
                let model = GbdtBooster::new(cfg)?.fit_block_with_pool(
                    RowBlockView::from(train_view),
                    &train_ds.targets,
                    FitOptions::new(),
                    &pool,
                )?;
                std::hint::black_box(model.num_trees());
                Ok(())
            }
            "early-stop-l2" => {
                let es = generate_early_stop_l2_dataset(scale, config.seed)?;
                let mut cfg = build_early_stop_config(
                    ObjectiveSpec::L2,
                    es.max_estimators,
                    Some(es.patience),
                    effective_threads,
                    config.deterministic,
                    config.seed,
                );
                cfg.growth.min_child_samples = 4;
                let tr_view =
                    RowMajorView::try_new(&es.train.features, es.train.n_rows, es.train.n_cols)?;
                let va_view =
                    RowMajorView::try_new(&es.val.features, es.val.n_rows, es.val.n_cols)?;
                let model = GbdtBooster::new(cfg)?.fit_block_with_pool(
                    RowBlockView::from(tr_view),
                    &es.train.targets,
                    FitOptions::new()
                        .with_eval_set(EvalSet::from_row_major_f32(va_view, &es.val.targets)),
                    &pool,
                )?;
                std::hint::black_box(model.num_trees());
                Ok(())
            }
            _ => Err(ArborError::InvalidConfig {
                field: "perf_worker",
                reason: format!("unknown M5 constraint perf-worker target '{target}'"),
            }),
        },
        _ => Err(ArborError::InvalidConfig {
            field: "perf_worker",
            reason: format!(
                "invalid M5 perf-worker spec '{worker_spec}'; expected 'cat:<task>:<engine>', 'obj:<case>', or 'constraint:<target>'"
            ),
        }),
    }
}

// ============================================================================
// Suite 1: Categorical Parity (`WorkloadKind::CategoricalRich`)
// ============================================================================

#[allow(clippy::too_many_arguments)]
fn run_suite1_categorical_parity(
    config: &M5BenchConfig,
    scale: M5Scale,
    effective_threads: usize,
    effective_repeats: usize,
    n_estimators: u32,
    lgb_bin: Option<&ResolvedBinary>,
    xgb_bin: Option<&ResolvedBinary>,
    perf_active: bool,
    root_work_dir: &Path,
    pool_nt: &ThreadPool,
    pool_1t: &ThreadPool,
) -> Result<Vec<M5CategoricalTaskReport>> {
    let (base_ds, reg_targets) = generate_categorical_rich_pair(scale, config.seed)?;
    let reg_ds = SyntheticDataset {
        name: base_ds.name,
        kind: WorkloadKind::DenseRegression,
        n_rows: base_ds.n_rows,
        n_cols: base_ds.n_cols,
        feature_kinds: base_ds.feature_kinds.clone(),
        features: base_ds.features.clone(),
        targets: reg_targets,
        weights: None,
    };

    let tasks = [
        (
            "categorical-rich-binary",
            ObjectiveSpec::BinaryLogLoss,
            "BinaryLogLoss",
            &base_ds,
        ),
        (
            "categorical-rich-regression",
            ObjectiveSpec::L2,
            "L2",
            &reg_ds,
        ),
    ];

    let mut reports = Vec::with_capacity(tasks.len());
    for (task_id, objective, obj_label, full_ds) in tasks {
        let checksum = full_ds.checksum_u64();
        let train_rows = split_train_row_count(full_ds.n_rows, config.train_fraction);
        let (train_ds, test_ds) = full_ds.split_train_test(train_rows)?;
        let cat_cols = categorical_feature_indices(&train_ds.feature_kinds);
        let max_cardinality = train_ds
            .feature_kinds
            .iter()
            .filter_map(|k| match *k {
                FeatureKind::Categorical { cardinality } => Some(cardinality),
                FeatureKind::Numerical => None,
            })
            .max()
            .unwrap_or(0);

        let task_dir = root_work_dir.join(task_id);
        std::fs::create_dir_all(&task_dir).map_err(|err| ArborError::Io {
            context: "run_suite1_categorical_parity",
            message: format!("failed creating '{}': {err}", task_dir.display()),
        })?;

        let mut runs = Vec::new();
        let mut preds_by_engine: BTreeMap<M5Engine, Vec<f64>> = BTreeMap::new();

        // 1. ArborSum Fisher Categorical
        let (mut fisher_metrics, fisher_preds, fisher_model, fisher_det_ok) =
            run_arborsum_categorical_engine(
                config,
                objective,
                n_estimators,
                effective_threads,
                effective_repeats,
                &train_ds,
                &test_ds,
                &train_ds.feature_kinds,
                pool_nt,
                pool_1t,
            )?;
        if fisher_metrics.categorical_split_count.unwrap_or(0) == 0 {
            return Err(ArborError::InvalidData {
                context: "suite1::arborsum_fisher",
                reason: format!("{task_id}: Fisher model emitted 0 categorical splits"),
            });
        }
        if perf_active {
            let (perf, rss) = collect_m5_perf_stat(
                config,
                effective_threads,
                format!("cat:{task_id}:{}", M5Engine::ArborsumFisher.slug()),
            )?;
            fisher_metrics.perf_stat = perf;
            if rss.is_some() {
                fisher_metrics.peak_rss_kb = rss;
            }
        }

        // Verify 0-ULP raw-float vs quantized categorical parity on adversarial rows
        // (mapped + rare-folded + unseen 9999 + negative -1 + NaN).
        let (adv_rows, raw_vs_quant_ok, raw_vs_quant_diff) =
            verify_adversarial_raw_vs_quant_categorical_parity(
                config,
                objective,
                n_estimators,
                effective_threads,
                &train_ds,
                &test_ds,
                &cat_cols,
                &fisher_model,
                pool_nt,
            )?;

        let fisher_primary = fisher_metrics.validation.primary_value;
        preds_by_engine.insert(M5Engine::ArborsumFisher, fisher_preds);
        runs.push(M5EngineReport {
            engine: M5Engine::ArborsumFisher,
            outcome: M5RunStatus::Completed(Box::new(fisher_metrics)),
        });

        // 2. ArborSum Numerical-Code Baseline
        let num_kinds = vec![FeatureKind::Numerical; train_ds.n_cols];
        let (mut num_metrics, num_preds, _num_model, _num_det_ok) =
            run_arborsum_categorical_engine(
                config,
                objective,
                n_estimators,
                effective_threads,
                effective_repeats,
                &train_ds,
                &test_ds,
                &num_kinds,
                pool_nt,
                pool_1t,
            )?;
        if perf_active {
            let (perf, rss) = collect_m5_perf_stat(
                config,
                effective_threads,
                format!(
                    "cat:{task_id}:{}",
                    M5Engine::ArborsumNumericalBaseline.slug()
                ),
            )?;
            num_metrics.perf_stat = perf;
            if rss.is_some() {
                num_metrics.peak_rss_kb = rss;
            }
        }
        let num_primary = num_metrics.validation.primary_value;
        let fisher_beats_numerical_baseline = fisher_primary < num_primary;
        preds_by_engine.insert(M5Engine::ArborsumNumericalBaseline, num_preds);
        runs.push(M5EngineReport {
            engine: M5Engine::ArborsumNumericalBaseline,
            outcome: M5RunStatus::Completed(Box::new(num_metrics)),
        });

        // Materialize shared CSVs only when at least one C++ oracle binary is available.
        let train_csv = task_dir.join("train.csv");
        let test_csv = task_dir.join("test.csv");
        if lgb_bin.is_some() || xgb_bin.is_some() {
            let _ = write_dataset_csv_file(&train_ds, &train_csv)?;
            let _ = write_dataset_csv_file(&test_ds, &test_csv)?;
        }

        // 3. LightGBM Categorical
        match lgb_bin {
            Some(bin) => {
                let (lgb_metrics, lgb_preds) = run_lightgbm_m5(
                    &bin.path,
                    &LgbRunSpec {
                        tag: format!("{task_id}_lgb"),
                        objective: if matches!(objective, ObjectiveSpec::BinaryLogLoss) {
                            "binary".to_string()
                        } else {
                            "regression".to_string()
                        },
                        extra_params: vec![
                            "cat_smooth=10.0".to_string(),
                            "cat_l2=10.0".to_string(),
                            "max_cat_to_onehot=4".to_string(),
                            "min_data_per_group=1".to_string(),
                        ],
                        cat_cols: &cat_cols,
                        num_outputs: 1,
                        boost_from_average: true,
                        train_rows: train_ds.n_rows,
                        test_rows: test_ds.n_rows,
                        n_estimators,
                        effective_threads,
                    },
                    &train_csv,
                    &test_csv,
                    &task_dir,
                    config,
                    perf_active,
                    |preds| {
                        evaluate_cat_task_predictions(objective, &test_ds.targets, preds, pool_nt)
                    },
                )?;
                preds_by_engine.insert(M5Engine::Lightgbm, lgb_preds);
                runs.push(M5EngineReport {
                    engine: M5Engine::Lightgbm,
                    outcome: M5RunStatus::Completed(Box::new(lgb_metrics)),
                });
            }
            None => {
                runs.push(M5EngineReport {
                    engine: M5Engine::Lightgbm,
                    outcome: M5RunStatus::Skipped {
                        reason: format!(
                            "{ENV_LIGHTGBM_BIN} not set and '{DEFAULT_LIGHTGBM_EXE}' not found on PATH"
                        ),
                    },
                });
            }
        }

        // 4. XGBoost Categorical (`--cat-cols ...`)
        match xgb_bin {
            Some(bin) => {
                let (xgb_metrics, xgb_preds) = run_xgboost_m5(
                    &bin.path,
                    &XgbRunSpec {
                        tag: format!("{task_id}_xgb"),
                        objective: if matches!(objective, ObjectiveSpec::BinaryLogLoss) {
                            "binary:logistic".to_string()
                        } else {
                            "reg:squarederror".to_string()
                        },
                        extra_args: Vec::new(),
                        cat_cols: &cat_cols,
                        train_group_file: None,
                        num_outputs: 1,
                        test_rows: test_ds.n_rows,
                        n_estimators,
                        effective_threads,
                    },
                    &train_csv,
                    &test_csv,
                    &task_dir,
                    config,
                    perf_active,
                    |preds| {
                        evaluate_cat_task_predictions(objective, &test_ds.targets, preds, pool_nt)
                    },
                )?;
                preds_by_engine.insert(M5Engine::Xgboost, xgb_preds);
                runs.push(M5EngineReport {
                    engine: M5Engine::Xgboost,
                    outcome: M5RunStatus::Completed(Box::new(xgb_metrics)),
                });
            }
            None => {
                runs.push(M5EngineReport {
                    engine: M5Engine::Xgboost,
                    outcome: M5RunStatus::Skipped {
                        reason: format!(
                            "{ENV_XGBOOST_BIN} not set and '{DEFAULT_XGBOOST_EXE}' not found on PATH"
                        ),
                    },
                });
            }
        }

        let parity_pairs = [
            (
                M5Engine::ArborsumFisher,
                M5Engine::ArborsumNumericalBaseline,
            ),
            (M5Engine::ArborsumFisher, M5Engine::Lightgbm),
            (M5Engine::ArborsumFisher, M5Engine::Xgboost),
            (M5Engine::Lightgbm, M5Engine::Xgboost),
        ];
        let parity = compute_engine_parity_pairs(&preds_by_engine, &parity_pairs)?;

        reports.push(M5CategoricalTaskReport {
            task_id: task_id.to_string(),
            objective: obj_label.to_string(),
            n_rows: full_ds.n_rows,
            n_train: train_ds.n_rows,
            n_test: test_ds.n_rows,
            n_cols: full_ds.n_cols,
            categorical_cols: cat_cols,
            max_cardinality,
            dataset_checksum_hex: format!("0x{checksum:016x}"),
            fisher_beats_numerical_baseline,
            determinism_1t_vs_nt_verified: fisher_det_ok,
            raw_vs_quant_adversarial_rows: adv_rows,
            raw_vs_quant_zero_ulp_verified: raw_vs_quant_ok,
            raw_vs_quant_max_abs_diff: raw_vs_quant_diff,
            runs,
            parity,
        });
    }

    Ok(reports)
}

#[allow(clippy::too_many_arguments)]
fn run_arborsum_categorical_engine(
    config: &M5BenchConfig,
    objective: ObjectiveSpec,
    n_estimators: u32,
    effective_threads: usize,
    repeats: usize,
    train_ds: &SyntheticDataset,
    test_ds: &SyntheticDataset,
    feature_kinds: &[FeatureKind],
    pool_nt: &ThreadPool,
    pool_1t: &ThreadPool,
) -> Result<(M5EngineRunMetrics, Vec<f64>, GbdtModel, bool)> {
    let cfg = build_m5_boosting_config(
        objective,
        n_estimators,
        config.learning_rate,
        config.num_leaves,
        effective_threads,
        config.deterministic,
        config.seed,
        true,
    );
    let train_view = RowMajorView::try_new(&train_ds.features, train_ds.n_rows, train_ds.n_cols)?;
    let test_view = RowMajorView::try_new(&test_ds.features, test_ds.n_rows, test_ds.n_cols)?;
    let fit_opts = FitOptions::new().with_feature_kinds(feature_kinds);

    let mut quant_samples = Vec::with_capacity(repeats);
    let mut boost_samples = Vec::with_capacity(repeats);
    let mut pred_samples = Vec::with_capacity(repeats);
    let mut last_qds = None;
    let mut last_mappers = None;
    let mut last_model = None;
    let mut last_raw_preds = Vec::new();
    let mut last_preds = Vec::new();

    for _ in 0..repeats {
        let t_q = Instant::now();
        let (qds, mappers) = QuantizedDataset::from_row_major_f32(
            train_view,
            feature_kinds,
            &cfg.binning,
            &cfg.determinism,
            pool_nt,
        )?;
        quant_samples.push(t_q.elapsed().as_secs_f64() * 1000.0);

        let booster = GbdtBooster::new(cfg.clone())?;
        let t_b = Instant::now();
        let model = booster.fit_quantized_with_pool(
            &qds,
            &mappers,
            &train_ds.targets,
            fit_opts,
            pool_nt,
        )?;
        boost_samples.push(t_b.elapsed().as_secs_f64() * 1000.0);

        let mut preds = vec![0.0_f64; test_ds.n_rows * model.num_outputs()];
        let t_p = Instant::now();
        model.predict_row_major_f32_into(test_view, &mut preds, pool_nt)?;
        pred_samples.push(t_p.elapsed().as_secs_f64() * 1000.0);

        let mut raw_preds = vec![0.0_f64; test_ds.n_rows * model.num_outputs()];
        model.predict_raw_row_major_f32_into(test_view, &mut raw_preds, pool_nt)?;

        last_qds = Some(qds);
        last_mappers = Some(mappers);
        last_model = Some(model);
        last_raw_preds = raw_preds;
        last_preds = preds;
    }

    let (Some(qds), Some(mappers), Some(model)) = (last_qds, last_mappers, last_model) else {
        return Err(ArborError::InvalidData {
            context: "run_arborsum_categorical_engine",
            reason: "no benchmark repeat executed".to_string(),
        });
    };

    let det_ok = if config.deterministic {
        verify_1t_vs_nt_model_determinism(
            &cfg,
            &qds,
            &mappers,
            &model,
            &last_raw_preds,
            train_view,
            test_view,
            &train_ds.targets,
            feature_kinds,
            None,
            effective_threads,
            config.spin_iters,
            pool_1t,
        )?;
        true
    } else {
        false
    };

    let quantize_ms = median_f64(&mut quant_samples)?;
    let boost_ms = median_f64(&mut boost_samples)?;
    let predict_ms = median_f64(&mut pred_samples)?;
    let train_total_ms = quantize_ms + boost_ms;
    let cat_splits = count_categorical_splits(model.ensemble());
    let validation = evaluate_cat_task_arborsum(
        objective,
        &test_ds.targets,
        &last_raw_preds,
        &last_preds,
        pool_nt,
    )?;

    let metrics = M5EngineRunMetrics {
        quantize_ms: Some(quantize_ms),
        boost_ms: Some(boost_ms),
        train_total_ms,
        predict_ms,
        trees_per_sec: trees_per_second(model.num_trees(), boost_ms),
        peak_rss_kb: read_self_peak_rss_kb(),
        validation,
        num_trees: Some(model.num_trees()),
        categorical_split_count: Some(cat_splits),
        determinism_1t_vs_nt_verified: config.deterministic.then_some(det_ok),
        xgb_phases: None,
        perf_stat: None,
    };

    Ok((metrics, last_preds, model, det_ok))
}

#[allow(clippy::too_many_arguments)]
fn verify_adversarial_raw_vs_quant_categorical_parity(
    config: &M5BenchConfig,
    objective: ObjectiveSpec,
    n_estimators: u32,
    effective_threads: usize,
    train_ds: &SyntheticDataset,
    test_ds: &SyntheticDataset,
    cat_cols: &[usize],
    ref_model: &GbdtModel,
    pool: &ThreadPool,
) -> Result<(usize, bool, f64)> {
    let n_adv = test_ds.n_rows.min(180);
    let n_cols = test_ds.n_cols;
    let mut adv_feats = test_ds.features[..n_adv * n_cols].to_vec();
    let adv_targets = test_ds.targets[..n_adv].to_vec();

    // Inject unseen out-of-range (9999.0), negative (-1.0), and NaN categorical codes alongside
    // existing mapped & Zipf rare-folded categories across every categorical column.
    for r in 0..n_adv {
        for (ci, &col) in cat_cols.iter().enumerate() {
            match (r + ci) % 7 {
                0 => adv_feats[r * n_cols + col] = 9999.0_f32,
                1 => adv_feats[r * n_cols + col] = -1.0_f32,
                2 => adv_feats[r * n_cols + col] = f32::NAN,
                _ => {}
            }
        }
    }

    let train_view = RowMajorView::try_new(&train_ds.features, train_ds.n_rows, n_cols)?;
    let adv_view = RowMajorView::try_new(&adv_feats, n_adv, n_cols)?;
    let check_trees = n_estimators.min(if config.is_smoke() { n_estimators } else { 15 });
    let cfg = build_m5_boosting_config(
        objective,
        check_trees,
        config.learning_rate,
        config.num_leaves,
        effective_threads,
        config.deterministic,
        config.seed,
        true,
    );

    let eval_set = EvalSet::from_row_major_f32(adv_view, &adv_targets);
    let model_with_eval = GbdtBooster::new(cfg)?.fit_block_with_pool(
        RowBlockView::from(train_view),
        &train_ds.targets,
        FitOptions::new()
            .with_feature_kinds(&train_ds.feature_kinds)
            .with_eval_set(eval_set),
        pool,
    )?;

    if check_trees == n_estimators && model_with_eval.ensemble() != ref_model.ensemble() {
        return Err(ArborError::InvalidData {
            context: "suite1::raw_vs_quant_parity",
            reason: "adding EvalSet altered fitted categorical ensemble".to_string(),
        });
    }

    let incr_loss = model_with_eval
        .eval_metrics()
        .last()
        .map(|m| m.loss)
        .ok_or_else(|| ArborError::InvalidData {
            context: "suite1::raw_vs_quant_parity",
            reason: "EvalSet produced empty eval_metrics".to_string(),
        })?;
    let raw_adv = model_with_eval.predict_raw_row_major_f32(adv_view)?;
    let batch_loss = match objective {
        ObjectiveSpec::BinaryLogLoss => {
            BinaryLogLoss.evaluate(&raw_adv, &EvalTargets::new(&adv_targets), pool)?
        }
        ObjectiveSpec::L2 => Rmse.evaluate(&raw_adv, &EvalTargets::new(&adv_targets), pool)?,
        _ => {
            return Err(ArborError::InvalidConfig {
                field: "objective",
                reason: "unexpected objective in Suite 1 categorical parity".to_string(),
            });
        }
    };
    let diff = (incr_loss - batch_loss).abs();
    if incr_loss.to_bits() != batch_loss.to_bits() {
        return Err(ArborError::InvalidData {
            context: "suite1::raw_vs_quant_parity",
            reason: format!(
                "0-ULP raw-float vs quantized mismatch on adversarial categoricals: quant={incr_loss:e} (0x{:016x}) != raw={batch_loss:e} (0x{:016x})",
                incr_loss.to_bits(),
                batch_loss.to_bits()
            ),
        });
    }
    Ok((n_adv, true, diff))
}

fn evaluate_cat_task_arborsum(
    objective: ObjectiveSpec,
    targets: &[f32],
    raw_preds: &[f64],
    preds: &[f64],
    pool: &ThreadPool,
) -> Result<M5ValidationMetric> {
    match objective {
        ObjectiveSpec::BinaryLogLoss => {
            let logloss = BinaryLogLoss.evaluate(raw_preds, &EvalTargets::new(targets), pool)?;
            let auc = BinaryAuc.evaluate(raw_preds, &EvalTargets::new(targets), pool)?;
            let bin = eval_binary_metrics(targets, preds)?;
            Ok(M5ValidationMetric {
                primary_name: "binary_logloss".to_string(),
                primary_value: logloss,
                primary_higher_is_better: false,
                secondary_name: Some("auc".to_string()),
                secondary_value: Some(auc),
                tertiary_name: Some("accuracy".to_string()),
                tertiary_value: Some(bin.accuracy),
            })
        }
        ObjectiveSpec::L2 => {
            let reg = eval_regression_metrics(targets, preds)?;
            Ok(M5ValidationMetric {
                primary_name: "rmse".to_string(),
                primary_value: reg.rmse,
                primary_higher_is_better: false,
                secondary_name: Some("r2".to_string()),
                secondary_value: Some(reg.r2),
                tertiary_name: None,
                tertiary_value: None,
            })
        }
        _ => Err(ArborError::InvalidConfig {
            field: "objective",
            reason: "unsupported categorical task objective".to_string(),
        }),
    }
}

fn evaluate_cat_task_predictions(
    objective: ObjectiveSpec,
    targets: &[f32],
    preds: &[f64],
    pool: &ThreadPool,
) -> Result<M5ValidationMetric> {
    match objective {
        ObjectiveSpec::BinaryLogLoss => {
            let bin = eval_binary_metrics(targets, preds)?;
            let auc = BinaryAuc.evaluate(preds, &EvalTargets::new(targets), pool)?;
            Ok(M5ValidationMetric {
                primary_name: "binary_logloss".to_string(),
                primary_value: bin.logloss,
                primary_higher_is_better: false,
                secondary_name: Some("auc".to_string()),
                secondary_value: Some(auc),
                tertiary_name: Some("accuracy".to_string()),
                tertiary_value: Some(bin.accuracy),
            })
        }
        ObjectiveSpec::L2 => {
            let reg = eval_regression_metrics(targets, preds)?;
            Ok(M5ValidationMetric {
                primary_name: "rmse".to_string(),
                primary_value: reg.rmse,
                primary_higher_is_better: false,
                secondary_name: Some("r2".to_string()),
                secondary_value: Some(reg.r2),
                tertiary_name: None,
                tertiary_value: None,
            })
        }
        _ => Err(ArborError::InvalidConfig {
            field: "objective",
            reason: "unsupported categorical task objective".to_string(),
        }),
    }
}

// ============================================================================
// Suite 2: All 7 New M5 Objectives vs LightGBM & XGBoost
// ============================================================================

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum ObjectiveBenchCase {
    L1,
    Huber,
    QuantileP10,
    QuantileP90,
    Poisson,
    TweedieP15,
    MulticlassK4,
    LambdaRankNdcg5,
}

impl ObjectiveBenchCase {
    const ALL: [Self; 8] = [
        Self::L1,
        Self::Huber,
        Self::QuantileP10,
        Self::QuantileP90,
        Self::Poisson,
        Self::TweedieP15,
        Self::MulticlassK4,
        Self::LambdaRankNdcg5,
    ];

    const fn slug(self) -> &'static str {
        match self {
            Self::L1 => "l1",
            Self::Huber => "huber",
            Self::QuantileP10 => "quantile-p10",
            Self::QuantileP90 => "quantile-p90",
            Self::Poisson => "poisson",
            Self::TweedieP15 => "tweedie-p15",
            Self::MulticlassK4 => "multiclass-k4",
            Self::LambdaRankNdcg5 => "lambdarank-ndcg5",
        }
    }

    fn from_slug(slug: &str) -> Result<Self> {
        match slug {
            "l1" => Ok(Self::L1),
            "huber" => Ok(Self::Huber),
            "quantile-p10" => Ok(Self::QuantileP10),
            "quantile-p90" => Ok(Self::QuantileP90),
            "poisson" => Ok(Self::Poisson),
            "tweedie-p15" => Ok(Self::TweedieP15),
            "multiclass-k4" => Ok(Self::MulticlassK4),
            "lambdarank-ndcg5" => Ok(Self::LambdaRankNdcg5),
            _ => Err(ArborError::InvalidConfig {
                field: "perf_worker",
                reason: format!("unknown M5 objective case '{slug}'"),
            }),
        }
    }

    const fn label(self) -> &'static str {
        match self {
            Self::L1 => "L1 (MAE)",
            Self::Huber => "Huber (delta=1.0)",
            Self::QuantileP10 => "Quantile (alpha=0.1)",
            Self::QuantileP90 => "Quantile (alpha=0.9)",
            Self::Poisson => "Poisson (max_delta_step=0.7)",
            Self::TweedieP15 => "Tweedie (p=1.5)",
            Self::MulticlassK4 => "MulticlassSoftmax (K=4)",
            Self::LambdaRankNdcg5 => "LambdaRank (ndcg@5)",
        }
    }

    const fn objective_spec(self) -> ObjectiveSpec {
        match self {
            Self::L1 => ObjectiveSpec::L1,
            Self::Huber => ObjectiveSpec::Huber { delta: 1.0 },
            Self::QuantileP10 => ObjectiveSpec::Quantile { alpha: 0.1 },
            Self::QuantileP90 => ObjectiveSpec::Quantile { alpha: 0.9 },
            Self::Poisson => ObjectiveSpec::Poisson {
                max_delta_step: 0.7,
            },
            Self::TweedieP15 => ObjectiveSpec::Tweedie {
                variance_power: 1.5,
            },
            Self::MulticlassK4 => ObjectiveSpec::MulticlassSoftmax { num_classes: 4 },
            Self::LambdaRankNdcg5 => ObjectiveSpec::LambdaRank { ndcg_truncation: 5 },
        }
    }

    const fn num_outputs(self) -> usize {
        match self {
            Self::MulticlassK4 => 4,
            _ => 1,
        }
    }

    fn lightgbm_objective_and_params(self) -> (&'static str, Vec<String>, bool) {
        match self {
            Self::L1 => ("regression_l1", Vec::new(), true),
            Self::Huber => ("huber", vec!["alpha=1.0".to_string()], true),
            Self::QuantileP10 => ("quantile", vec!["alpha=0.1".to_string()], true),
            Self::QuantileP90 => ("quantile", vec!["alpha=0.9".to_string()], true),
            Self::Poisson => (
                "poisson",
                vec!["poisson_max_delta_step=0.7".to_string()],
                true,
            ),
            Self::TweedieP15 => (
                "tweedie",
                vec!["tweedie_variance_power=1.5".to_string()],
                true,
            ),
            Self::MulticlassK4 => ("multiclass", vec!["num_class=4".to_string()], true),
            Self::LambdaRankNdcg5 => (
                "lambdarank",
                vec![
                    "lambdarank_truncation_level=5".to_string(),
                    "eval_at=5".to_string(),
                ],
                false,
            ),
        }
    }

    fn xgboost_objective_and_args(self) -> (&'static str, Vec<String>) {
        match self {
            Self::L1 => ("reg:absoluteerror", Vec::new()),
            Self::Huber => (
                "reg:pseudohubererror",
                vec!["--huber-slope".to_string(), "1.0".to_string()],
            ),
            Self::QuantileP10 => (
                "reg:quantileerror",
                vec!["--quantile-alpha".to_string(), "0.1".to_string()],
            ),
            Self::QuantileP90 => (
                "reg:quantileerror",
                vec!["--quantile-alpha".to_string(), "0.9".to_string()],
            ),
            Self::Poisson => ("count:poisson", Vec::new()),
            Self::TweedieP15 => (
                "reg:tweedie",
                vec!["--tweedie-variance-power".to_string(), "1.5".to_string()],
            ),
            Self::MulticlassK4 => (
                "multi:softprob",
                vec!["--num-class".to_string(), "4".to_string()],
            ),
            Self::LambdaRankNdcg5 => ("rank:ndcg", Vec::new()),
        }
    }
}

struct ObjectiveBenchData {
    train: SyntheticDataset,
    test: SyntheticDataset,
    train_groups: Option<Vec<u32>>,
    test_groups: Option<Vec<u32>>,
    degenerate_groups_embedded: usize,
}

#[allow(clippy::too_many_arguments)]
fn run_suite2_objectives(
    config: &M5BenchConfig,
    scale: M5Scale,
    effective_threads: usize,
    effective_repeats: usize,
    n_estimators: u32,
    lgb_bin: Option<&ResolvedBinary>,
    xgb_bin: Option<&ResolvedBinary>,
    perf_active: bool,
    root_work_dir: &Path,
    pool_nt: &ThreadPool,
    pool_1t: &ThreadPool,
) -> Result<Vec<M5ObjectiveCaseReport>> {
    let mut reports = Vec::with_capacity(ObjectiveBenchCase::ALL.len());

    for case in ObjectiveBenchCase::ALL {
        let data = generate_objective_dataset(case, scale, config.seed, config.train_fraction)?;
        let case_dir = root_work_dir.join(format!("obj_{}", case.slug()));
        std::fs::create_dir_all(&case_dir).map_err(|err| ArborError::Io {
            context: "run_suite2_objectives",
            message: format!("failed creating '{}': {err}", case_dir.display()),
        })?;

        let mut runs = Vec::new();
        let mut preds_by_engine: BTreeMap<M5Engine, Vec<f64>> = BTreeMap::new();

        // 1. ArborSum
        let (mut arbor_metrics, arbor_preds, det_ok, zero_nan_ok) = run_arborsum_objective_case(
            case,
            config,
            n_estimators,
            effective_threads,
            effective_repeats,
            &data,
            pool_nt,
            pool_1t,
        )?;
        if perf_active {
            let (perf, rss) =
                collect_m5_perf_stat(config, effective_threads, format!("obj:{}", case.slug()))?;
            arbor_metrics.perf_stat = perf;
            if rss.is_some() {
                arbor_metrics.peak_rss_kb = rss;
            }
        }
        preds_by_engine.insert(M5Engine::Arborsum, arbor_preds);
        runs.push(M5EngineReport {
            engine: M5Engine::Arborsum,
            outcome: M5RunStatus::Completed(Box::new(arbor_metrics)),
        });

        let train_csv = case_dir.join("train.csv");
        let test_csv = case_dir.join("test.csv");
        let xgb_group_path = case_dir.join("train_groups.txt");
        if lgb_bin.is_some() || xgb_bin.is_some() {
            let _ = write_dataset_csv_file(&data.train, &train_csv)?;
            let _ = write_dataset_csv_file(&data.test, &test_csv)?;
            if let Some(groups) = data.train_groups.as_deref() {
                // LightGBM discovers `<train_csv>.query` automatically alongside `data=<train_csv>`.
                let lgb_query_path = case_dir.join("train.csv.query");
                write_groups_file(groups, &lgb_query_path)?;
                write_groups_file(groups, &xgb_group_path)?;
            }
        }

        // 2. LightGBM
        match lgb_bin {
            Some(bin) => {
                let (lgb_obj, lgb_extra, boost_from_avg) = case.lightgbm_objective_and_params();
                let (lgb_metrics, lgb_preds) = run_lightgbm_m5(
                    &bin.path,
                    &LgbRunSpec {
                        tag: format!("obj_{}_lgb", case.slug()),
                        objective: lgb_obj.to_string(),
                        extra_params: lgb_extra,
                        cat_cols: &[],
                        num_outputs: case.num_outputs(),
                        boost_from_average: boost_from_avg,
                        train_rows: data.train.n_rows,
                        test_rows: data.test.n_rows,
                        n_estimators,
                        effective_threads,
                    },
                    &train_csv,
                    &test_csv,
                    &case_dir,
                    config,
                    perf_active,
                    |preds| {
                        evaluate_objective_oracle_predictions(
                            case,
                            &data.test.targets,
                            data.test_groups.as_deref(),
                            preds,
                            pool_nt,
                        )
                    },
                )?;
                preds_by_engine.insert(M5Engine::Lightgbm, lgb_preds);
                runs.push(M5EngineReport {
                    engine: M5Engine::Lightgbm,
                    outcome: M5RunStatus::Completed(Box::new(lgb_metrics)),
                });
            }
            None => {
                runs.push(M5EngineReport {
                    engine: M5Engine::Lightgbm,
                    outcome: M5RunStatus::Skipped {
                        reason: format!(
                            "{ENV_LIGHTGBM_BIN} not set and '{DEFAULT_LIGHTGBM_EXE}' not found on PATH"
                        ),
                    },
                });
            }
        }

        // 3. XGBoost (`xgb_oracle`)
        match xgb_bin {
            Some(bin) => {
                let (xgb_obj, xgb_extra) = case.xgboost_objective_and_args();
                let (xgb_metrics, xgb_preds) = run_xgboost_m5(
                    &bin.path,
                    &XgbRunSpec {
                        tag: format!("obj_{}_xgb", case.slug()),
                        objective: xgb_obj.to_string(),
                        extra_args: xgb_extra,
                        cat_cols: &[],
                        train_group_file: data
                            .train_groups
                            .as_ref()
                            .map(|_| xgb_group_path.as_path()),
                        num_outputs: case.num_outputs(),
                        test_rows: data.test.n_rows,
                        n_estimators,
                        effective_threads,
                    },
                    &train_csv,
                    &test_csv,
                    &case_dir,
                    config,
                    perf_active,
                    |preds| {
                        evaluate_objective_oracle_predictions(
                            case,
                            &data.test.targets,
                            data.test_groups.as_deref(),
                            preds,
                            pool_nt,
                        )
                    },
                )?;
                preds_by_engine.insert(M5Engine::Xgboost, xgb_preds);
                runs.push(M5EngineReport {
                    engine: M5Engine::Xgboost,
                    outcome: M5RunStatus::Completed(Box::new(xgb_metrics)),
                });
            }
            None => {
                runs.push(M5EngineReport {
                    engine: M5Engine::Xgboost,
                    outcome: M5RunStatus::Skipped {
                        reason: format!(
                            "{ENV_XGBOOST_BIN} not set and '{DEFAULT_XGBOOST_EXE}' not found on PATH"
                        ),
                    },
                });
            }
        }

        let parity_pairs = [
            (M5Engine::Arborsum, M5Engine::Lightgbm),
            (M5Engine::Arborsum, M5Engine::Xgboost),
            (M5Engine::Lightgbm, M5Engine::Xgboost),
        ];
        let parity = compute_engine_parity_pairs(&preds_by_engine, &parity_pairs)?;

        reports.push(M5ObjectiveCaseReport {
            case_id: case.slug().to_string(),
            objective_label: case.label().to_string(),
            num_outputs: case.num_outputs(),
            n_train: data.train.n_rows,
            n_test: data.test.n_rows,
            n_cols: data.train.n_cols,
            degenerate_groups_embedded: data.degenerate_groups_embedded,
            determinism_1t_vs_nt_verified: det_ok,
            zero_nan_verified: zero_nan_ok,
            runs,
            parity,
        });
    }

    Ok(reports)
}

#[allow(clippy::too_many_arguments)]
fn run_arborsum_objective_case(
    case: ObjectiveBenchCase,
    config: &M5BenchConfig,
    n_estimators: u32,
    effective_threads: usize,
    repeats: usize,
    data: &ObjectiveBenchData,
    pool_nt: &ThreadPool,
    pool_1t: &ThreadPool,
) -> Result<(M5EngineRunMetrics, Vec<f64>, bool, bool)> {
    let cfg = build_m5_boosting_config(
        case.objective_spec(),
        n_estimators,
        config.learning_rate,
        config.num_leaves,
        effective_threads,
        config.deterministic,
        config.seed,
        false,
    );
    let train_view =
        RowMajorView::try_new(&data.train.features, data.train.n_rows, data.train.n_cols)?;
    let test_view = RowMajorView::try_new(&data.test.features, data.test.n_rows, data.test.n_cols)?;
    let mut fit_opts = FitOptions::new().with_feature_kinds(&data.train.feature_kinds);
    if let Some(groups) = data.train_groups.as_deref() {
        fit_opts = fit_opts.with_groups(groups);
    }

    let mut quant_samples = Vec::with_capacity(repeats);
    let mut boost_samples = Vec::with_capacity(repeats);
    let mut pred_samples = Vec::with_capacity(repeats);
    let mut last_qds = None;
    let mut last_mappers = None;
    let mut last_model = None;
    let mut last_raw_preds = Vec::new();
    let mut last_preds = Vec::new();

    for _ in 0..repeats {
        let t_q = Instant::now();
        let (qds, mappers) = QuantizedDataset::from_row_major_f32(
            train_view,
            &data.train.feature_kinds,
            &cfg.binning,
            &cfg.determinism,
            pool_nt,
        )?;
        quant_samples.push(t_q.elapsed().as_secs_f64() * 1000.0);

        let booster = GbdtBooster::new(cfg.clone())?;
        let t_b = Instant::now();
        let model = booster.fit_quantized_with_pool(
            &qds,
            &mappers,
            &data.train.targets,
            fit_opts,
            pool_nt,
        )?;
        boost_samples.push(t_b.elapsed().as_secs_f64() * 1000.0);

        let mut preds = vec![0.0_f64; data.test.n_rows * model.num_outputs()];
        let t_p = Instant::now();
        model.predict_row_major_f32_into(test_view, &mut preds, pool_nt)?;
        pred_samples.push(t_p.elapsed().as_secs_f64() * 1000.0);

        let mut raw_preds = vec![0.0_f64; data.test.n_rows * model.num_outputs()];
        model.predict_raw_row_major_f32_into(test_view, &mut raw_preds, pool_nt)?;

        last_qds = Some(qds);
        last_mappers = Some(mappers);
        last_model = Some(model);
        last_raw_preds = raw_preds;
        last_preds = preds;
    }

    let (Some(qds), Some(mappers), Some(model)) = (last_qds, last_mappers, last_model) else {
        return Err(ArborError::InvalidData {
            context: "run_arborsum_objective_case",
            reason: "no benchmark repeat executed".to_string(),
        });
    };

    let zero_nan_ok = last_raw_preds.iter().all(|v| v.is_finite())
        && last_preds.iter().all(|v| v.is_finite())
        && model.ensemble().trees().iter().all(|t| {
            t.nodes().iter().all(|n| {
                if n.is_leaf() {
                    n.threshold_or_value.is_finite()
                } else {
                    !n.threshold_or_value.is_nan()
                }
            })
        });
    if !zero_nan_ok {
        return Err(ArborError::InvalidData {
            context: "run_arborsum_objective_case",
            reason: format!(
                "{}: non-finite value detected in model or predictions",
                case.slug()
            ),
        });
    }

    let det_ok = if config.deterministic {
        verify_1t_vs_nt_model_determinism(
            &cfg,
            &qds,
            &mappers,
            &model,
            &last_raw_preds,
            train_view,
            test_view,
            &data.train.targets,
            &data.train.feature_kinds,
            data.train_groups.as_deref(),
            effective_threads,
            config.spin_iters,
            pool_1t,
        )?;
        true
    } else {
        false
    };

    let quantize_ms = median_f64(&mut quant_samples)?;
    let boost_ms = median_f64(&mut boost_samples)?;
    let predict_ms = median_f64(&mut pred_samples)?;
    let train_total_ms = quantize_ms + boost_ms;
    let validation = evaluate_objective_arborsum(
        case,
        &data.test.targets,
        data.test_groups.as_deref(),
        &last_raw_preds,
        &last_preds,
        pool_nt,
    )?;

    let metrics = M5EngineRunMetrics {
        quantize_ms: Some(quantize_ms),
        boost_ms: Some(boost_ms),
        train_total_ms,
        predict_ms,
        trees_per_sec: trees_per_second(model.num_trees(), boost_ms),
        peak_rss_kb: read_self_peak_rss_kb(),
        validation,
        num_trees: Some(model.num_trees()),
        categorical_split_count: None,
        determinism_1t_vs_nt_verified: config.deterministic.then_some(det_ok),
        xgb_phases: None,
        perf_stat: None,
    };

    Ok((metrics, last_preds, det_ok, zero_nan_ok))
}

fn evaluate_objective_arborsum(
    case: ObjectiveBenchCase,
    targets: &[f32],
    groups: Option<&[u32]>,
    raw_preds: &[f64],
    preds: &[f64],
    pool: &ThreadPool,
) -> Result<M5ValidationMetric> {
    let mut eval = EvalTargets::new(targets);
    if let Some(g) = groups {
        eval = eval.with_groups(g);
    }
    match case {
        ObjectiveBenchCase::L1 => Ok(M5ValidationMetric {
            primary_name: "mae".to_string(),
            primary_value: Mae.evaluate(raw_preds, &eval, pool)?,
            primary_higher_is_better: false,
            secondary_name: None,
            secondary_value: None,
            tertiary_name: None,
            tertiary_value: None,
        }),
        ObjectiveBenchCase::Huber => Ok(M5ValidationMetric {
            primary_name: "huber".to_string(),
            primary_value: HuberLoss::new(1.0)?.evaluate(raw_preds, &eval, pool)?,
            primary_higher_is_better: false,
            secondary_name: None,
            secondary_value: None,
            tertiary_name: None,
            tertiary_value: None,
        }),
        ObjectiveBenchCase::QuantileP10 => Ok(M5ValidationMetric {
            primary_name: "pinball@0.1".to_string(),
            primary_value: QuantileLoss::new(0.1)?.evaluate(raw_preds, &eval, pool)?,
            primary_higher_is_better: false,
            secondary_name: None,
            secondary_value: None,
            tertiary_name: None,
            tertiary_value: None,
        }),
        ObjectiveBenchCase::QuantileP90 => Ok(M5ValidationMetric {
            primary_name: "pinball@0.9".to_string(),
            primary_value: QuantileLoss::new(0.9)?.evaluate(raw_preds, &eval, pool)?,
            primary_higher_is_better: false,
            secondary_name: None,
            secondary_value: None,
            tertiary_name: None,
            tertiary_value: None,
        }),
        ObjectiveBenchCase::Poisson => Ok(M5ValidationMetric {
            primary_name: "poisson_deviance".to_string(),
            primary_value: PoissonDeviance.evaluate(raw_preds, &eval, pool)?,
            primary_higher_is_better: false,
            secondary_name: None,
            secondary_value: None,
            tertiary_name: None,
            tertiary_value: None,
        }),
        ObjectiveBenchCase::TweedieP15 => Ok(M5ValidationMetric {
            primary_name: "tweedie_deviance".to_string(),
            primary_value: TweedieDeviance::new(1.5)?.evaluate(raw_preds, &eval, pool)?,
            primary_higher_is_better: false,
            secondary_name: None,
            secondary_value: None,
            tertiary_name: None,
            tertiary_value: None,
        }),
        ObjectiveBenchCase::MulticlassK4 => {
            let loss = MulticlassLogLoss::new(4)?.evaluate(raw_preds, &eval, pool)?;
            let acc = multiclass_accuracy_from_probs(targets, preds, 4)?;
            Ok(M5ValidationMetric {
                primary_name: "multi_logloss".to_string(),
                primary_value: loss,
                primary_higher_is_better: false,
                secondary_name: Some("accuracy".to_string()),
                secondary_value: Some(acc),
                tertiary_name: None,
                tertiary_value: None,
            })
        }
        ObjectiveBenchCase::LambdaRankNdcg5 => Ok(M5ValidationMetric {
            primary_name: "ndcg@5".to_string(),
            primary_value: NdcgAtK::new(Some(5))?.evaluate(raw_preds, &eval, pool)?,
            primary_higher_is_better: true,
            secondary_name: None,
            secondary_value: None,
            tertiary_name: None,
            tertiary_value: None,
        }),
    }
}

fn evaluate_objective_oracle_predictions(
    case: ObjectiveBenchCase,
    targets: &[f32],
    groups: Option<&[u32]>,
    preds: &[f64],
    pool: &ThreadPool,
) -> Result<M5ValidationMetric> {
    let mut eval = EvalTargets::new(targets);
    if let Some(g) = groups {
        eval = eval.with_groups(g);
    }
    match case {
        ObjectiveBenchCase::L1
        | ObjectiveBenchCase::Huber
        | ObjectiveBenchCase::QuantileP10
        | ObjectiveBenchCase::QuantileP90
        | ObjectiveBenchCase::LambdaRankNdcg5 => {
            evaluate_objective_arborsum(case, targets, groups, preds, preds, pool)
        }
        ObjectiveBenchCase::Poisson => {
            let log_mu: Vec<f64> = preds.iter().map(|&mu| mu.max(1e-300).ln()).collect();
            Ok(M5ValidationMetric {
                primary_name: "poisson_deviance".to_string(),
                primary_value: PoissonDeviance.evaluate(&log_mu, &eval, pool)?,
                primary_higher_is_better: false,
                secondary_name: None,
                secondary_value: None,
                tertiary_name: None,
                tertiary_value: None,
            })
        }
        ObjectiveBenchCase::TweedieP15 => {
            let log_mu: Vec<f64> = preds
                .iter()
                .map(|&mu| mu.max(1e-20).ln().clamp(-50.0, 50.0))
                .collect();
            Ok(M5ValidationMetric {
                primary_name: "tweedie_deviance".to_string(),
                primary_value: TweedieDeviance::new(1.5)?.evaluate(&log_mu, &eval, pool)?,
                primary_higher_is_better: false,
                secondary_name: None,
                secondary_value: None,
                tertiary_name: None,
                tertiary_value: None,
            })
        }
        ObjectiveBenchCase::MulticlassK4 => {
            let log_p: Vec<f64> = preds.iter().map(|&p| p.clamp(1e-15, 1.0).ln()).collect();
            let loss = MulticlassLogLoss::new(4)?.evaluate(&log_p, &eval, pool)?;
            let acc = multiclass_accuracy_from_probs(targets, preds, 4)?;
            Ok(M5ValidationMetric {
                primary_name: "multi_logloss".to_string(),
                primary_value: loss,
                primary_higher_is_better: false,
                secondary_name: Some("accuracy".to_string()),
                secondary_value: Some(acc),
                tertiary_name: None,
                tertiary_value: None,
            })
        }
    }
}

fn multiclass_accuracy_from_probs(
    targets: &[f32],
    probs: &[f64],
    num_classes: usize,
) -> Result<f64> {
    let expected =
        targets
            .len()
            .checked_mul(num_classes)
            .ok_or_else(|| ArborError::InvalidData {
                context: "multiclass_accuracy_from_probs",
                reason: "n_rows * num_classes overflow".to_string(),
            })?;
    if probs.len() != expected {
        return Err(ArborError::ShapeMismatch {
            context: "multiclass_accuracy_from_probs",
            expected,
            actual: probs.len(),
        });
    }
    if targets.is_empty() {
        return Err(ArborError::InvalidData {
            context: "multiclass_accuracy_from_probs",
            reason: "empty target slice".to_string(),
        });
    }

    let mut correct = 0usize;
    for (row, &y) in targets.iter().enumerate() {
        let row_probs = &probs[row * num_classes..(row + 1) * num_classes];
        let mut best_k = 0usize;
        let mut best_p = f64::NEG_INFINITY;
        for (k, &p) in row_probs.iter().enumerate() {
            if !p.is_finite() {
                return Err(ArborError::InvalidFloat {
                    context: "multiclass_accuracy_from_probs",
                    index: row * num_classes + k,
                    value: p,
                });
            }
            if p > best_p {
                best_p = p;
                best_k = k;
            }
        }
        if best_k == (y as usize) {
            correct += 1;
        }
    }
    Ok(correct as f64 / targets.len() as f64)
}

// ============================================================================
// Suite 3: GOSS, Monotone Constraints, Interaction Constraints & Early Stopping
// ============================================================================

#[allow(clippy::too_many_arguments)]
fn run_suite3_constraints_and_early_stopping(
    config: &M5BenchConfig,
    scale: M5Scale,
    effective_threads: usize,
    effective_repeats: usize,
    n_estimators: u32,
    lgb_bin: Option<&ResolvedBinary>,
    perf_active: bool,
    root_work_dir: &Path,
    pool_nt: &ThreadPool,
    pool_1t: &ThreadPool,
) -> Result<M5ConstraintsEarlyStopReport> {
    let goss = run_suite3a_goss(
        config,
        scale,
        effective_threads,
        effective_repeats,
        n_estimators,
        lgb_bin,
        perf_active,
        root_work_dir,
        pool_nt,
        pool_1t,
    )?;

    let monotone = run_suite3b_monotone_constraints(
        config,
        scale,
        effective_threads,
        effective_repeats,
        n_estimators,
        perf_active,
        pool_nt,
        pool_1t,
    )?;

    let interaction = run_suite3c_interaction_constraints(
        config,
        scale,
        effective_threads,
        effective_repeats,
        n_estimators,
        perf_active,
        pool_nt,
        pool_1t,
    )?;

    let early_stopping = run_suite3d_early_stopping(
        config,
        scale,
        effective_threads,
        perf_active,
        pool_nt,
        pool_1t,
    )?;

    Ok(M5ConstraintsEarlyStopReport {
        goss,
        monotone,
        interaction,
        early_stopping,
    })
}

#[allow(clippy::too_many_arguments)]
fn run_suite3a_goss(
    config: &M5BenchConfig,
    scale: M5Scale,
    effective_threads: usize,
    repeats: usize,
    n_estimators: u32,
    lgb_bin: Option<&ResolvedBinary>,
    perf_active: bool,
    root_work_dir: &Path,
    pool_nt: &ThreadPool,
    pool_1t: &ThreadPool,
) -> Result<M5GossReport> {
    const TOP_RATE: f64 = 0.2;
    const OTHER_RATE: f64 = 0.1;

    let ds = generate_goss_dataset(scale, config.seed)?;
    let train_rows = split_train_row_count(ds.n_rows, config.train_fraction);
    let (train_ds, test_ds) = ds.split_train_test(train_rows)?;
    let train_view = RowMajorView::try_new(&train_ds.features, train_ds.n_rows, train_ds.n_cols)?;
    let test_view = RowMajorView::try_new(&test_ds.features, test_ds.n_rows, test_ds.n_cols)?;

    let full_cfg = build_m5_boosting_config(
        ObjectiveSpec::L2,
        n_estimators,
        config.learning_rate,
        config.num_leaves,
        effective_threads,
        config.deterministic,
        config.seed,
        false,
    );
    let mut goss_cfg = full_cfg.clone();
    goss_cfg.goss = Some(GossConfig {
        top_rate: TOP_RATE,
        other_rate: OTHER_RATE,
    });

    // Quantize once for fair boost-loop comparison, and also time quantization cleanly.
    let t_q = Instant::now();
    let (qds, mappers) = QuantizedDataset::from_row_major_f32(
        train_view,
        &train_ds.feature_kinds,
        &full_cfg.binning,
        &full_cfg.determinism,
        pool_nt,
    )?;
    let quant_ms = t_q.elapsed().as_secs_f64() * 1000.0;

    let mut full_boost_samples = Vec::with_capacity(repeats);
    let mut goss_boost_samples = Vec::with_capacity(repeats);
    let mut full_model_opt = None;
    let mut goss_model_opt = None;

    for _ in 0..repeats {
        let fb = GbdtBooster::new(full_cfg.clone())?;
        let t_f = Instant::now();
        let fm = fb.fit_quantized_with_pool(
            &qds,
            &mappers,
            &train_ds.targets,
            FitOptions::new(),
            pool_nt,
        )?;
        full_boost_samples.push(t_f.elapsed().as_secs_f64() * 1000.0);
        full_model_opt = Some(fm);

        let gb = GbdtBooster::new(goss_cfg.clone())?;
        let t_g = Instant::now();
        let gm = gb.fit_quantized_with_pool(
            &qds,
            &mappers,
            &train_ds.targets,
            FitOptions::new(),
            pool_nt,
        )?;
        goss_boost_samples.push(t_g.elapsed().as_secs_f64() * 1000.0);
        goss_model_opt = Some(gm);
    }

    let (Some(full_model), Some(goss_model)) = (full_model_opt, goss_model_opt) else {
        return Err(ArborError::InvalidData {
            context: "run_suite3a_goss",
            reason: "no GOSS repeat executed".to_string(),
        });
    };

    let full_preds = full_model.predict_row_major_f32(test_view)?;
    let goss_preds = goss_model.predict_row_major_f32(test_view)?;
    let full_eval = eval_regression_metrics(&test_ds.targets, &full_preds)?;
    let goss_eval = eval_regression_metrics(&test_ds.targets, &goss_preds)?;

    let det_ok = if config.deterministic {
        verify_1t_vs_nt_model_determinism(
            &goss_cfg,
            &qds,
            &mappers,
            &goss_model,
            &goss_preds,
            train_view,
            test_view,
            &train_ds.targets,
            &train_ds.feature_kinds,
            None,
            effective_threads,
            config.spin_iters,
            pool_1t,
        )?;
        true
    } else {
        false
    };

    let arborsum_full_boost_ms = median_f64(&mut full_boost_samples)?;
    let arborsum_goss_boost_ms = median_f64(&mut goss_boost_samples)?;
    let arborsum_full_train_total_ms = quant_ms + arborsum_full_boost_ms;
    let arborsum_goss_train_total_ms = quant_ms + arborsum_goss_boost_ms;

    let arborsum_goss_perf_stat = if perf_active {
        collect_m5_perf_stat(config, effective_threads, "constraint:goss".to_string())?.0
    } else {
        None
    };

    // LightGBM GOSS (`data_sample_strategy=goss`)
    let (lightgbm_goss, goss_vs_lightgbm_parity) = match lgb_bin {
        Some(bin) => {
            let goss_dir = root_work_dir.join("goss");
            std::fs::create_dir_all(&goss_dir).map_err(|err| ArborError::Io {
                context: "run_suite3a_goss",
                message: format!("failed creating '{}': {err}", goss_dir.display()),
            })?;
            let train_csv = goss_dir.join("train.csv");
            let test_csv = goss_dir.join("test.csv");
            let _ = write_dataset_csv_file(&train_ds, &train_csv)?;
            let _ = write_dataset_csv_file(&test_ds, &test_csv)?;

            let (lgb_metrics, lgb_preds) = run_lightgbm_m5(
                &bin.path,
                &LgbRunSpec {
                    tag: "goss_lgb".to_string(),
                    objective: "regression".to_string(),
                    extra_params: vec![
                        "data_sample_strategy=goss".to_string(),
                        format!("top_rate={TOP_RATE}"),
                        format!("other_rate={OTHER_RATE}"),
                    ],
                    cat_cols: &[],
                    num_outputs: 1,
                    boost_from_average: true,
                    train_rows: train_ds.n_rows,
                    test_rows: test_ds.n_rows,
                    n_estimators,
                    effective_threads,
                },
                &train_csv,
                &test_csv,
                &goss_dir,
                config,
                perf_active,
                |preds| {
                    let reg = eval_regression_metrics(&test_ds.targets, preds)?;
                    Ok(M5ValidationMetric {
                        primary_name: "rmse".to_string(),
                        primary_value: reg.rmse,
                        primary_higher_is_better: false,
                        secondary_name: Some("r2".to_string()),
                        secondary_value: Some(reg.r2),
                        tertiary_name: None,
                        tertiary_value: None,
                    })
                },
            )?;
            let parity = compute_parity(&goss_preds, &lgb_preds)?;
            (M5RunStatus::Completed(Box::new(lgb_metrics)), Some(parity))
        }
        None => (
            M5RunStatus::Skipped {
                reason: format!(
                    "{ENV_LIGHTGBM_BIN} not set and '{DEFAULT_LIGHTGBM_EXE}' not found on PATH"
                ),
            },
            None,
        ),
    };

    let rmse_delta = goss_eval.rmse - full_eval.rmse;
    let rmse_rel_delta_pct = if full_eval.rmse > 0.0 {
        100.0 * rmse_delta / full_eval.rmse
    } else {
        0.0
    };

    Ok(M5GossReport {
        n_train: train_ds.n_rows,
        n_test: test_ds.n_rows,
        n_cols: train_ds.n_cols,
        top_rate: TOP_RATE,
        other_rate: OTHER_RATE,
        arborsum_full_boost_ms,
        arborsum_full_train_total_ms,
        arborsum_full_rmse: full_eval.rmse,
        arborsum_full_r2: full_eval.r2,
        arborsum_goss_boost_ms,
        arborsum_goss_train_total_ms,
        arborsum_goss_rmse: goss_eval.rmse,
        arborsum_goss_r2: goss_eval.r2,
        goss_boost_speedup: arborsum_full_boost_ms / arborsum_goss_boost_ms.max(1e-9),
        goss_total_speedup: arborsum_full_train_total_ms / arborsum_goss_train_total_ms.max(1e-9),
        rmse_delta,
        rmse_rel_delta_pct,
        determinism_1t_vs_nt_verified: det_ok,
        arborsum_goss_perf_stat,
        lightgbm_goss,
        goss_vs_lightgbm_parity,
    })
}

#[allow(clippy::too_many_arguments)]
fn run_suite3b_monotone_constraints(
    config: &M5BenchConfig,
    scale: M5Scale,
    effective_threads: usize,
    repeats: usize,
    n_estimators: u32,
    perf_active: bool,
    pool_nt: &ThreadPool,
    pool_1t: &ThreadPool,
) -> Result<Vec<M5MonotoneReport>> {
    let (train_ds, test_ds, constraints) =
        generate_monotone_dataset(scale, config.seed, config.train_fraction)?;
    let train_view = RowMajorView::try_new(&train_ds.features, train_ds.n_rows, train_ds.n_cols)?;
    let test_view = RowMajorView::try_new(&test_ds.features, test_ds.n_rows, test_ds.n_cols)?;

    let base_cfg = build_m5_boosting_config(
        ObjectiveSpec::L2,
        n_estimators,
        config.learning_rate,
        config.num_leaves,
        effective_threads,
        config.deterministic,
        config.seed,
        false,
    );
    let (qds, mappers) = QuantizedDataset::from_row_major_f32(
        train_view,
        &train_ds.feature_kinds,
        &base_cfg.binning,
        &base_cfg.determinism,
        pool_nt,
    )?;

    let cases = [
        (
            "l2",
            "rmse",
            ObjectiveSpec::L2,
            "Supported by LightGBM & XGBoost; ArborSum enforces midpoint bound propagation with 0 violations.",
            "constraint:monotone-l2",
        ),
        (
            "l1",
            "mae",
            ObjectiveSpec::L1,
            "LightGBM aborts via Log::Fatal on L1 + monotone_constraints; ArborSum regularized quantile leaf renewal enforces global monotonicity with 0 violations.",
            "constraint:monotone-l1",
        ),
    ];

    let mut reports = Vec::with_capacity(cases.len());
    for (obj_slug, metric_name, objective, note, worker_target) in cases {
        let unc_cfg = build_m5_boosting_config(
            objective,
            n_estimators,
            config.learning_rate,
            config.num_leaves,
            effective_threads,
            config.deterministic,
            config.seed,
            false,
        );
        let mut con_cfg = unc_cfg.clone();
        con_cfg.monotone_constraints = Some(constraints.clone());

        let mut unc_samples = Vec::with_capacity(repeats);
        let mut con_samples = Vec::with_capacity(repeats);
        let mut unc_model_opt = None;
        let mut con_model_opt = None;

        for _ in 0..repeats {
            let ub = GbdtBooster::new(unc_cfg.clone())?;
            let t_u = Instant::now();
            let um = ub.fit_quantized_with_pool(
                &qds,
                &mappers,
                &train_ds.targets,
                FitOptions::new(),
                pool_nt,
            )?;
            unc_samples.push(t_u.elapsed().as_secs_f64() * 1000.0);
            unc_model_opt = Some(um);

            let cb = GbdtBooster::new(con_cfg.clone())?;
            let t_c = Instant::now();
            let cm = cb.fit_quantized_with_pool(
                &qds,
                &mappers,
                &train_ds.targets,
                FitOptions::new(),
                pool_nt,
            )?;
            con_samples.push(t_c.elapsed().as_secs_f64() * 1000.0);
            con_model_opt = Some(cm);
        }

        let (Some(unc_model), Some(con_model)) = (unc_model_opt, con_model_opt) else {
            return Err(ArborError::InvalidData {
                context: "run_suite3b_monotone_constraints",
                reason: "no monotone repeat executed".to_string(),
            });
        };

        let unc_preds = unc_model.predict_row_major_f32(test_view)?;
        let con_preds = con_model.predict_row_major_f32(test_view)?;
        let eval_targets = EvalTargets::new(&test_ds.targets);
        let (unconstrained_metric, constrained_metric) = match objective {
            ObjectiveSpec::L2 => (
                Rmse.evaluate(&unc_preds, &eval_targets, pool_nt)?,
                Rmse.evaluate(&con_preds, &eval_targets, pool_nt)?,
            ),
            ObjectiveSpec::L1 => (
                Mae.evaluate(&unc_preds, &eval_targets, pool_nt)?,
                Mae.evaluate(&con_preds, &eval_targets, pool_nt)?,
            ),
            _ => (0.0, 0.0),
        };

        // Audit 10,000 random (x, x + delta * e_j) pairs across all constrained features!
        let (checked_pairs, violations) = verify_global_monotonicity_10000_pairs(
            &con_model,
            &constraints,
            config.seed ^ if obj_slug == "l1" { 0x51A1 } else { 0x52A2 },
        )?;
        if violations != 0 {
            return Err(ArborError::InvalidData {
                context: "run_suite3b_monotone_constraints",
                reason: format!(
                    "monotone constraint violation on {obj_slug}: {violations}/{checked_pairs}"
                ),
            });
        }

        let det_ok = if config.deterministic {
            verify_1t_vs_nt_model_determinism(
                &con_cfg,
                &qds,
                &mappers,
                &con_model,
                &con_preds,
                train_view,
                test_view,
                &train_ds.targets,
                &train_ds.feature_kinds,
                None,
                effective_threads,
                config.spin_iters,
                pool_1t,
            )?;
            true
        } else {
            false
        };

        let unconstrained_boost_ms = median_f64(&mut unc_samples)?;
        let constrained_boost_ms = median_f64(&mut con_samples)?;
        let overhead_pct = 100.0 * (constrained_boost_ms - unconstrained_boost_ms)
            / unconstrained_boost_ms.max(1e-9);

        let perf_stat = if perf_active {
            collect_m5_perf_stat(config, effective_threads, worker_target.to_string())?.0
        } else {
            None
        };

        reports.push(M5MonotoneReport {
            objective: obj_slug.to_string(),
            metric_name: metric_name.to_string(),
            n_train: train_ds.n_rows,
            n_test: test_ds.n_rows,
            n_cols: train_ds.n_cols,
            constraints: constraints.clone(),
            unconstrained_boost_ms,
            constrained_boost_ms,
            overhead_pct,
            unconstrained_metric,
            constrained_metric,
            checked_pairs,
            violations,
            determinism_1t_vs_nt_verified: det_ok,
            upstream_note: note.to_string(),
            perf_stat,
        });
    }

    Ok(reports)
}

fn verify_global_monotonicity_10000_pairs(
    model: &GbdtModel,
    constraints: &[i8],
    seed: u64,
) -> Result<(usize, usize)> {
    let n_cols = constraints.len();
    let constrained_feats: Vec<(usize, i8)> = constraints
        .iter()
        .enumerate()
        .filter_map(|(f, &s)| (s != 0).then_some((f, s)))
        .collect();
    if constrained_feats.is_empty() {
        return Err(ArborError::InvalidConfig {
            field: "monotone_constraints",
            reason: "expected at least one non-zero monotone constraint".to_string(),
        });
    }

    let n_base_pts = M5_MONOTONE_CHECK_PAIRS.div_ceil(constrained_feats.len());
    let mut rng = Xoshiro256PlusPlus::from_seed(seed);
    let mut pt = vec![0.0_f32; n_cols];
    let mut pt_hi = vec![0.0_f32; n_cols];
    let mut checked = 0usize;
    let mut violations = 0usize;

    for _ in 0..n_base_pts {
        for slot in &mut pt {
            *slot = (rng.next_f64() * 5.0 - 2.5) as f32;
        }
        let delta = (0.05 + rng.next_f64() * 2.5) as f32;
        let f_lo = model.predict_row_f32(&pt)?;
        for &(feat, sign) in &constrained_feats {
            if checked >= M5_MONOTONE_CHECK_PAIRS {
                break;
            }
            pt_hi.copy_from_slice(&pt);
            pt_hi[feat] += delta;
            let f_hi = model.predict_row_f32(&pt_hi)?;
            let violated = if sign > 0 { f_hi < f_lo } else { f_hi > f_lo };
            if violated {
                violations += 1;
            }
            checked += 1;
        }
    }

    Ok((checked, violations))
}

#[allow(clippy::too_many_arguments)]
fn run_suite3c_interaction_constraints(
    config: &M5BenchConfig,
    scale: M5Scale,
    effective_threads: usize,
    repeats: usize,
    n_estimators: u32,
    perf_active: bool,
    pool_nt: &ThreadPool,
    pool_1t: &ThreadPool,
) -> Result<M5InteractionReport> {
    let (train_ds, test_ds, groups) =
        generate_interaction_dataset(scale, config.seed, config.train_fraction)?;
    let train_view = RowMajorView::try_new(&train_ds.features, train_ds.n_rows, train_ds.n_cols)?;
    let test_view = RowMajorView::try_new(&test_ds.features, test_ds.n_rows, test_ds.n_cols)?;

    let unc_cfg = build_m5_boosting_config(
        ObjectiveSpec::L2,
        n_estimators,
        config.learning_rate,
        config.num_leaves,
        effective_threads,
        config.deterministic,
        config.seed,
        false,
    );
    let mut con_cfg = unc_cfg.clone();
    con_cfg.interaction_constraints = Some(groups.clone());

    let (qds, mappers) = QuantizedDataset::from_row_major_f32(
        train_view,
        &train_ds.feature_kinds,
        &unc_cfg.binning,
        &unc_cfg.determinism,
        pool_nt,
    )?;

    let mut unc_samples = Vec::with_capacity(repeats);
    let mut con_samples = Vec::with_capacity(repeats);
    let mut unc_model_opt = None;
    let mut con_model_opt = None;

    for _ in 0..repeats {
        let ub = GbdtBooster::new(unc_cfg.clone())?;
        let t_u = Instant::now();
        let um = ub.fit_quantized_with_pool(
            &qds,
            &mappers,
            &train_ds.targets,
            FitOptions::new(),
            pool_nt,
        )?;
        unc_samples.push(t_u.elapsed().as_secs_f64() * 1000.0);
        unc_model_opt = Some(um);

        let cb = GbdtBooster::new(con_cfg.clone())?;
        let t_c = Instant::now();
        let cm = cb.fit_quantized_with_pool(
            &qds,
            &mappers,
            &train_ds.targets,
            FitOptions::new(),
            pool_nt,
        )?;
        con_samples.push(t_c.elapsed().as_secs_f64() * 1000.0);
        con_model_opt = Some(cm);
    }

    let (Some(unc_model), Some(con_model)) = (unc_model_opt, con_model_opt) else {
        return Err(ArborError::InvalidData {
            context: "run_suite3c_interaction_constraints",
            reason: "no interaction repeat executed".to_string(),
        });
    };

    let unc_preds = unc_model.predict_row_major_f32(test_view)?;
    let con_preds = con_model.predict_row_major_f32(test_view)?;
    let unconstrained_rmse = eval_regression_metrics(&test_ds.targets, &unc_preds)?.rmse;
    let constrained_rmse = eval_regression_metrics(&test_ds.targets, &con_preds)?.rmse;

    let (total_paths_checked, illegal_paths) =
        audit_whole_path_interaction_constraints(con_model.ensemble(), &groups);
    if illegal_paths != 0 {
        return Err(ArborError::InvalidData {
            context: "run_suite3c_interaction_constraints",
            reason: format!(
                "found {illegal_paths} illegal whole-path interactions across {total_paths_checked} paths"
            ),
        });
    }

    let det_ok = if config.deterministic {
        verify_1t_vs_nt_model_determinism(
            &con_cfg,
            &qds,
            &mappers,
            &con_model,
            &con_preds,
            train_view,
            test_view,
            &train_ds.targets,
            &train_ds.feature_kinds,
            None,
            effective_threads,
            config.spin_iters,
            pool_1t,
        )?;
        true
    } else {
        false
    };

    let unconstrained_boost_ms = median_f64(&mut unc_samples)?;
    let constrained_boost_ms = median_f64(&mut con_samples)?;
    let overhead_pct =
        100.0 * (constrained_boost_ms - unconstrained_boost_ms) / unconstrained_boost_ms.max(1e-9);
    let perf_stat = if perf_active {
        collect_m5_perf_stat(
            config,
            effective_threads,
            "constraint:interaction".to_string(),
        )?
        .0
    } else {
        None
    };

    Ok(M5InteractionReport {
        n_train: train_ds.n_rows,
        n_test: test_ds.n_rows,
        n_cols: train_ds.n_cols,
        groups,
        unconstrained_boost_ms,
        constrained_boost_ms,
        overhead_pct,
        unconstrained_rmse,
        constrained_rmse,
        num_trees: con_model.num_trees(),
        total_paths_checked,
        illegal_paths,
        determinism_1t_vs_nt_verified: det_ok,
        perf_stat,
    })
}

fn audit_whole_path_interaction_constraints(
    ensemble: &TreeEnsemble,
    groups: &[Vec<usize>],
) -> (usize, usize) {
    let mut total_paths = 0usize;
    let mut illegal_paths = 0usize;

    for tree in ensemble.trees() {
        let nodes = tree.nodes();
        let mut stack: Vec<(usize, Vec<usize>)> = vec![(0, Vec::new())];
        while let Some((idx, mut path_feats)) = stack.pop() {
            let Some(&node) = nodes.get(idx) else {
                continue;
            };
            if node.is_leaf() {
                path_feats.sort_unstable();
                path_feats.dedup();
                if path_feats.len() > 1 {
                    let valid = groups
                        .iter()
                        .any(|g| path_feats.iter().all(|f| g.contains(f)));
                    if !valid {
                        illegal_paths += 1;
                    }
                }
                total_paths += 1;
            } else {
                let feat = node.feature as usize;
                let mut left_path = path_feats.clone();
                left_path.push(feat);
                path_feats.push(feat);
                stack.push((node.left_child as usize, left_path));
                stack.push((node.right_child() as usize, path_feats));
            }
        }
    }

    (total_paths, illegal_paths)
}

fn run_suite3d_early_stopping(
    config: &M5BenchConfig,
    scale: M5Scale,
    effective_threads: usize,
    perf_active: bool,
    pool_nt: &ThreadPool,
    pool_1t: &ThreadPool,
) -> Result<Vec<M5EarlyStoppingReport>> {
    let mut reports = Vec::with_capacity(3);

    // Case 1: Built-in L2 / Rmse early stopping
    let l2_es = generate_early_stop_l2_dataset(scale, config.seed)?;
    let l2_rep = run_single_early_stopping_case(
        "l2-builtin-rmse",
        "L2",
        ObjectiveSpec::L2,
        None,
        &Rmse,
        &l2_es.train,
        &l2_es.val,
        l2_es.train_groups.as_deref(),
        l2_es.val_groups.as_deref(),
        l2_es.max_estimators,
        l2_es.patience,
        config,
        effective_threads,
        if perf_active {
            Some("constraint:early-stop-l2")
        } else {
            None
        },
        pool_nt,
        pool_1t,
    )?;
    reports.push(l2_rep);

    // Case 2: BinaryLogLoss with explicit higher-is-better BinaryAuc metric
    let bin_es = generate_early_stop_binary_dataset(scale, config.seed)?;
    let bin_rep = run_single_early_stopping_case(
        "binary-auc",
        "BinaryLogLoss",
        ObjectiveSpec::BinaryLogLoss,
        Some(&BinaryAuc),
        &BinaryAuc,
        &bin_es.train,
        &bin_es.val,
        bin_es.train_groups.as_deref(),
        bin_es.val_groups.as_deref(),
        bin_es.max_estimators,
        bin_es.patience,
        config,
        effective_threads,
        None,
        pool_nt,
        pool_1t,
    )?;
    reports.push(bin_rep);

    // Case 3: LambdaRank with explicit higher-is-better NdcgAtK(5) metric
    let rk_es = generate_early_stop_ranking_dataset(scale, config.seed)?;
    let ndcg5 = NdcgAtK::new(Some(5))?;
    let rk_rep = run_single_early_stopping_case(
        "lambdarank-ndcg5",
        "LambdaRank(ndcg@5)",
        ObjectiveSpec::LambdaRank { ndcg_truncation: 5 },
        Some(&ndcg5),
        &ndcg5,
        &rk_es.train,
        &rk_es.val,
        rk_es.train_groups.as_deref(),
        rk_es.val_groups.as_deref(),
        rk_es.max_estimators,
        rk_es.patience,
        config,
        effective_threads,
        None,
        pool_nt,
        pool_1t,
    )?;
    reports.push(rk_rep);

    Ok(reports)
}

#[allow(clippy::too_many_arguments)]
fn run_single_early_stopping_case(
    case_id: &str,
    objective_label: &str,
    objective: ObjectiveSpec,
    explicit_metric: Option<&dyn Metric>,
    verify_metric: &dyn Metric,
    train_ds: &SyntheticDataset,
    val_ds: &SyntheticDataset,
    train_groups: Option<&[u32]>,
    val_groups: Option<&[u32]>,
    max_estimators: u32,
    patience: u32,
    config: &M5BenchConfig,
    effective_threads: usize,
    perf_worker_target: Option<&str>,
    pool_nt: &ThreadPool,
    pool_1t: &ThreadPool,
) -> Result<M5EarlyStoppingReport> {
    let tr_view = RowMajorView::try_new(&train_ds.features, train_ds.n_rows, train_ds.n_cols)?;
    let va_view = RowMajorView::try_new(&val_ds.features, val_ds.n_rows, val_ds.n_cols)?;

    let es_cfg = build_early_stop_config(
        objective,
        max_estimators,
        Some(patience),
        effective_threads,
        config.deterministic,
        config.seed,
    );

    let (qds, mappers) = QuantizedDataset::from_row_major_f32(
        tr_view,
        &train_ds.feature_kinds,
        &es_cfg.binning,
        &es_cfg.determinism,
        pool_nt,
    )?;

    let mut eval_set = EvalSet::from_row_major_f32(va_view, &val_ds.targets);
    if let Some(g) = val_groups {
        eval_set = eval_set.with_groups(g);
    }
    if let Some(m) = explicit_metric {
        eval_set = eval_set.with_metric(m);
    }
    let mut fit_opts = FitOptions::new().with_eval_set(eval_set);
    if let Some(g) = train_groups {
        fit_opts = fit_opts.with_groups(g);
    }

    let es_booster = GbdtBooster::new(es_cfg.clone())?;
    let t_inc = Instant::now();
    let es_model =
        es_booster.fit_quantized_with_pool(&qds, &mappers, &train_ds.targets, fit_opts, pool_nt)?;
    let incremental_fit_ms = t_inc.elapsed().as_secs_f64() * 1000.0;

    let best_iteration = es_model
        .best_iteration()
        .ok_or_else(|| ArborError::InvalidData {
            context: "suite3d::early_stopping",
            reason: format!("{case_id}: missing best_iteration"),
        })?;
    let best_score = es_model
        .best_score()
        .ok_or_else(|| ArborError::InvalidData {
            context: "suite3d::early_stopping",
            reason: format!("{case_id}: missing best_score"),
        })?;
    let executed_iterations = es_model.eval_metrics().len();
    let retained_trees = es_model.num_trees();
    let expected_retained = (best_iteration + 1) * es_model.num_outputs();
    let stopped_early = executed_iterations < (max_estimators as usize);
    if stopped_early && retained_trees != expected_retained {
        return Err(ArborError::InvalidData {
            context: "suite3d::early_stopping",
            reason: format!(
                "{case_id}: expected truncated num_trees={expected_retained}, got {retained_trees}"
            ),
        });
    }

    // Fit full un-truncated trajectory over `executed_iterations` without EvalSet to measure
    // pure training time + naive post-hoc full-ensemble batch re-evaluation cost and verify
    // 0-ULP parity at every single executed iteration!
    let ref_cfg = build_early_stop_config(
        objective,
        executed_iterations as u32,
        None,
        effective_threads,
        config.deterministic,
        config.seed,
    );
    let mut ref_opts = FitOptions::new();
    if let Some(g) = train_groups {
        ref_opts = ref_opts.with_groups(g);
    }
    let ref_booster = GbdtBooster::new(ref_cfg)?;
    let t_fit_only = Instant::now();
    let ref_model = ref_booster.fit_quantized_with_pool(
        &qds,
        &mappers,
        &train_ds.targets,
        ref_opts,
        pool_nt,
    )?;
    let fit_without_eval_ms = t_fit_only.elapsed().as_secs_f64() * 1000.0;

    // Measure naive O(T^2) batch full-ensemble re-evaluation across all executed iterations
    // while checking 0-ULP parity against incremental `es_model.eval_metrics()[t].loss`.
    let mut eval_targets = EvalTargets::new(&val_ds.targets);
    if let Some(g) = val_groups {
        eval_targets = eval_targets.with_groups(g);
    }
    let ref_ens = ref_model.ensemble();
    let mut prefix_ens = TreeEnsemble::try_empty(
        ref_ens.n_features(),
        ref_ens.base_scores().to_vec(),
        ref_ens.post_transform(),
    )?;
    let mut batch_raw_buf = vec![0.0_f64; val_ds.n_rows * ref_ens.num_outputs()];
    let mut naive_batch_eval_ms = 0.0_f64;
    let mut max_abs_diff = 0.0_f64;
    let mut all_zero_ulp = true;

    for (iter_idx, incr_rec) in es_model.eval_metrics().iter().enumerate() {
        let base_t = iter_idx * ref_ens.num_outputs();
        for k in 0..ref_ens.num_outputs() {
            prefix_ens.push_tree(ref_ens.trees()[base_t + k].clone())?;
        }
        let t_eval = Instant::now();
        prefix_ens.predict_row_major_f32_into(va_view, true, &mut batch_raw_buf, pool_nt)?;
        let batch_score = verify_metric.evaluate(&batch_raw_buf, &eval_targets, pool_nt)?;
        naive_batch_eval_ms += t_eval.elapsed().as_secs_f64() * 1000.0;

        let diff = (incr_rec.loss - batch_score).abs();
        if diff > max_abs_diff {
            max_abs_diff = diff;
        }
        if incr_rec.loss.to_bits() != batch_score.to_bits() {
            all_zero_ulp = false;
        }
    }

    // Also verify final truncated `es_model` directly matches `best_score` to 0 ULPs.
    let truncated_raw = es_model.predict_raw_row_major_f32(va_view)?;
    let truncated_batch = verify_metric.evaluate(&truncated_raw, &eval_targets, pool_nt)?;
    if truncated_batch.to_bits() != best_score.to_bits() {
        all_zero_ulp = false;
        max_abs_diff = max_abs_diff.max((truncated_batch - best_score).abs());
    }
    if !all_zero_ulp {
        return Err(ArborError::InvalidData {
            context: "suite3d::early_stopping",
            reason: format!(
                "{case_id}: incremental vs batch 0-ULP mismatch (max_abs_diff={max_abs_diff:e})"
            ),
        });
    }

    // 1T == NT 0-ULP determinism check for early stopping.
    let det_ok = if config.deterministic {
        let owned_alt_pool = if effective_threads == 1 {
            Some(ThreadPool::with_spin_iters(2, config.spin_iters)?)
        } else {
            None
        };
        let alt_pool = owned_alt_pool.as_ref().unwrap_or(pool_1t);
        let alt_cfg = build_early_stop_config(
            objective,
            max_estimators,
            Some(patience),
            alt_pool.num_threads(),
            true,
            config.seed,
        );
        let alt_model = GbdtBooster::new(alt_cfg)?.fit_block_with_pool(
            RowBlockView::from(tr_view),
            &train_ds.targets,
            fit_opts,
            alt_pool,
        )?;
        if alt_model.best_iteration() != es_model.best_iteration()
            || alt_model.best_score().map(f64::to_bits) != es_model.best_score().map(f64::to_bits)
            || alt_model.ensemble() != es_model.ensemble()
        {
            return Err(ArborError::InvalidData {
                context: "suite3d::early_stopping::determinism",
                reason: format!("{case_id}: 1T vs NT early stopping diverged"),
            });
        }
        true
    } else {
        false
    };

    let naive_total_ms = fit_without_eval_ms + naive_batch_eval_ms;
    let incremental_vs_naive_speedup = naive_total_ms / incremental_fit_ms.max(1e-9);

    let perf_stat = match perf_worker_target {
        Some(target) => collect_m5_perf_stat(config, effective_threads, target.to_string())?.0,
        None => None,
    };

    Ok(M5EarlyStoppingReport {
        case_id: case_id.to_string(),
        objective: objective_label.to_string(),
        metric_name: verify_metric.name().to_string(),
        higher_is_better: verify_metric.higher_is_better(),
        n_train: train_ds.n_rows,
        n_val: val_ds.n_rows,
        max_estimators,
        patience,
        executed_iterations,
        best_iteration,
        best_score,
        retained_trees,
        stopped_early,
        incremental_vs_batch_zero_ulp: all_zero_ulp,
        incremental_vs_batch_max_abs_diff: max_abs_diff,
        determinism_1t_vs_nt_verified: det_ok,
        incremental_fit_ms,
        fit_without_eval_ms,
        naive_batch_eval_ms,
        incremental_vs_naive_speedup,
        perf_stat,
    })
}

// ============================================================================
// Shared C++ Oracle Runners (`lightgbm` & `xgb_oracle`) and Perf Workers
// ============================================================================

struct LgbRunSpec<'a> {
    tag: String,
    objective: String,
    extra_params: Vec<String>,
    cat_cols: &'a [usize],
    num_outputs: usize,
    boost_from_average: bool,
    train_rows: usize,
    test_rows: usize,
    n_estimators: u32,
    effective_threads: usize,
}

#[allow(clippy::too_many_arguments)]
fn run_lightgbm_m5<F>(
    lgb_bin: &Path,
    spec: &LgbRunSpec<'_>,
    train_csv: &Path,
    test_csv: &Path,
    work_dir: &Path,
    cfg: &M5BenchConfig,
    perf_active: bool,
    eval_fn: F,
) -> Result<(M5EngineRunMetrics, Vec<f64>)>
where
    F: FnOnce(&[f64]) -> Result<M5ValidationMetric>,
{
    let model_path = work_dir.join(format!("{}_model.txt", spec.tag));
    let pred_path = work_dir.join(format!("{}_pred.txt", spec.tag));
    let lgb_seed = (cfg.seed & (i32::MAX as u64)) as i32;
    let bin_sample_cnt = spec.train_rows.max(200_000);

    let mut train_args = vec![
        "task=train".to_string(),
        "boosting_type=gbdt".to_string(),
        "device_type=cpu".to_string(),
        format!("data={}", train_csv.display()),
        "header=false".to_string(),
        "label_column=0".to_string(),
        "precise_float_parser=true".to_string(),
        format!("objective={}", spec.objective),
        format!("num_iterations={}", spec.n_estimators),
        format!("learning_rate={}", cfg.learning_rate),
        "max_bin=255".to_string(),
        "min_data_in_bin=1".to_string(),
        format!("bin_construct_sample_cnt={bin_sample_cnt}"),
        "feature_pre_filter=false".to_string(),
        format!("num_leaves={}", cfg.num_leaves),
        "max_depth=-1".to_string(),
        "min_data_in_leaf=5".to_string(),
        "min_sum_hessian_in_leaf=1.0".to_string(),
        "lambda_l2=1.0".to_string(),
        "lambda_l1=0.0".to_string(),
        "min_gain_to_split=0.0".to_string(),
        format!("num_threads={}", spec.effective_threads),
        format!("seed={lgb_seed}"),
        format!("deterministic={}", cfg.deterministic),
        "force_col_wise=true".to_string(),
        format!("boost_from_average={}", spec.boost_from_average),
        format!("output_model={}", model_path.display()),
        "verbosity=1".to_string(),
    ];
    if !spec.cat_cols.is_empty() {
        train_args.push(format!(
            "categorical_feature={}",
            join_usize_csv(spec.cat_cols)
        ));
    }
    train_args.extend(spec.extra_params.iter().cloned());

    let train_opts = CommandRunOptions {
        pin_cpus: cfg.pin_cpus.clone(),
        perf_stat: perf_active,
        measure_rss_via_time: true,
        scratch_dir: Some(work_dir.to_path_buf()),
    };
    let train_out = run_monitored_command(lgb_bin, &train_args, &train_opts)?;
    if !train_out.status.success() {
        return Err(ArborError::Io {
            context: "run_lightgbm_m5::train",
            message: format!(
                "lightgbm ({}) exited with {}:\nstdout: {}\nstderr: {}",
                spec.tag,
                train_out.status,
                truncate_diagnostic(&train_out.stdout),
                truncate_diagnostic(&train_out.stderr),
            ),
        });
    }

    let pred_args = vec![
        "task=predict".to_string(),
        format!("data={}", test_csv.display()),
        "header=false".to_string(),
        "label_column=0".to_string(),
        "precise_float_parser=true".to_string(),
        format!("input_model={}", model_path.display()),
        format!("output_result={}", pred_path.display()),
        "predict_raw_score=false".to_string(),
        format!("num_threads={}", spec.effective_threads),
        "verbosity=0".to_string(),
    ];
    let pred_opts = CommandRunOptions {
        pin_cpus: cfg.pin_cpus.clone(),
        perf_stat: false,
        measure_rss_via_time: false,
        scratch_dir: Some(work_dir.to_path_buf()),
    };
    let pred_out = run_monitored_command(lgb_bin, &pred_args, &pred_opts)?;
    if !pred_out.status.success() {
        return Err(ArborError::Io {
            context: "run_lightgbm_m5::predict",
            message: format!(
                "lightgbm ({} predict) exited with {}:\nstdout: {}\nstderr: {}",
                spec.tag,
                pred_out.status,
                truncate_diagnostic(&pred_out.stdout),
                truncate_diagnostic(&pred_out.stderr),
            ),
        });
    }

    let preds = read_predictions_file(&pred_path, spec.test_rows, spec.num_outputs, true)?;
    let validation = eval_fn(&preds)?;
    let total_trees = (spec.n_estimators as usize).saturating_mul(spec.num_outputs);

    Ok((
        M5EngineRunMetrics {
            quantize_ms: None,
            boost_ms: None,
            train_total_ms: train_out.wall_ms,
            predict_ms: pred_out.wall_ms,
            trees_per_sec: trees_per_second(total_trees, train_out.wall_ms),
            peak_rss_kb: train_out.peak_rss_kb,
            validation,
            num_trees: Some(total_trees),
            categorical_split_count: None,
            determinism_1t_vs_nt_verified: None,
            xgb_phases: None,
            perf_stat: train_out.perf,
        },
        preds,
    ))
}

struct XgbRunSpec<'a> {
    tag: String,
    objective: String,
    extra_args: Vec<String>,
    cat_cols: &'a [usize],
    train_group_file: Option<&'a Path>,
    num_outputs: usize,
    test_rows: usize,
    n_estimators: u32,
    effective_threads: usize,
}

#[allow(clippy::too_many_arguments)]
fn run_xgboost_m5<F>(
    xgb_bin: &Path,
    spec: &XgbRunSpec<'_>,
    train_csv: &Path,
    test_csv: &Path,
    work_dir: &Path,
    cfg: &M5BenchConfig,
    perf_active: bool,
    eval_fn: F,
) -> Result<(M5EngineRunMetrics, Vec<f64>)>
where
    F: FnOnce(&[f64]) -> Result<M5ValidationMetric>,
{
    let pred_path = work_dir.join(format!("{}_pred.txt", spec.tag));
    let metrics_path = work_dir.join(format!("{}_metrics.json", spec.tag));

    let mut args = vec![
        "--train-csv".to_string(),
        train_csv.display().to_string(),
        "--test-csv".to_string(),
        test_csv.display().to_string(),
        "--pred-out".to_string(),
        pred_path.display().to_string(),
        "--metrics-json-out".to_string(),
        metrics_path.display().to_string(),
        "--objective".to_string(),
        spec.objective.clone(),
        "--n-estimators".to_string(),
        spec.n_estimators.to_string(),
        "--learning-rate".to_string(),
        cfg.learning_rate.to_string(),
        "--max-bin".to_string(),
        "255".to_string(),
        "--grow-policy".to_string(),
        "lossguide".to_string(),
        "--max-leaves".to_string(),
        cfg.num_leaves.to_string(),
        "--max-depth".to_string(),
        "0".to_string(),
        "--min-child-weight".to_string(),
        "1.0".to_string(),
        "--reg-lambda".to_string(),
        "1.0".to_string(),
        "--reg-alpha".to_string(),
        "0.0".to_string(),
        "--min-split-loss".to_string(),
        "0.0".to_string(),
        "--nthread".to_string(),
        spec.effective_threads.to_string(),
        "--seed".to_string(),
        (cfg.seed & (i64::MAX as u64)).to_string(),
        "--raw-margin".to_string(),
        "0".to_string(),
    ];
    if !spec.cat_cols.is_empty() {
        args.push("--cat-cols".to_string());
        args.push(join_usize_csv(spec.cat_cols));
    }
    if let Some(group_path) = spec.train_group_file {
        args.push("--train-group".to_string());
        args.push(group_path.display().to_string());
    }
    args.extend(spec.extra_args.iter().cloned());

    let opts = CommandRunOptions {
        pin_cpus: cfg.pin_cpus.clone(),
        perf_stat: perf_active,
        measure_rss_via_time: false,
        scratch_dir: Some(work_dir.to_path_buf()),
    };
    let out = run_monitored_command(xgb_bin, &args, &opts)?;
    if !out.status.success() {
        return Err(ArborError::Io {
            context: "run_xgboost_m5",
            message: format!(
                "xgb_oracle ({}) exited with {}:\nstdout: {}\nstderr: {}",
                spec.tag,
                out.status,
                truncate_diagnostic(&out.stdout),
                truncate_diagnostic(&out.stderr),
            ),
        });
    }

    let preds = read_predictions_file(&pred_path, spec.test_rows, spec.num_outputs, true)?;
    let validation = eval_fn(&preds)?;

    let metrics_text = std::fs::read_to_string(&metrics_path).map_err(|err| ArborError::Io {
        context: "run_xgboost_m5::metrics_json",
        message: format!("failed to read '{}': {err}", metrics_path.display()),
    })?;
    let phases: XgbPhaseMetrics =
        serde_json::from_str(&metrics_text).map_err(|err| ArborError::InvalidData {
            context: "run_xgboost_m5::metrics_json",
            reason: format!("malformed xgb_oracle metrics JSON: {err}"),
        })?;
    let peak_rss_kb = u64::try_from(phases.peak_rss_kb).ok();
    let total_trees = (spec.n_estimators as usize).saturating_mul(spec.num_outputs);

    Ok((
        M5EngineRunMetrics {
            quantize_ms: None,
            boost_ms: None,
            train_total_ms: phases.train_wall_ms,
            predict_ms: phases.predict_wall_ms,
            trees_per_sec: trees_per_second(total_trees, phases.train_wall_ms),
            peak_rss_kb,
            validation,
            num_trees: Some(total_trees),
            categorical_split_count: None,
            determinism_1t_vs_nt_verified: None,
            xgb_phases: Some(phases),
            perf_stat: out.perf,
        },
        preds,
    ))
}

fn collect_m5_perf_stat(
    config: &M5BenchConfig,
    effective_threads: usize,
    worker_spec: String,
) -> Result<(Option<PerfStatSummary>, Option<u64>)> {
    let Ok(exe) = std::env::current_exe() else {
        return Ok((None, None));
    };
    let opts = CommandRunOptions {
        pin_cpus: config.pin_cpus.clone(),
        perf_stat: true,
        measure_rss_via_time: true,
        scratch_dir: None,
    };
    let mut args = vec![
        "bench-m5".to_string(),
        "--scale".to_string(),
        config.effective_scale().slug().to_string(),
        "--seed".to_string(),
        config.seed.to_string(),
        "--threads".to_string(),
        effective_threads.to_string(),
        "--repeats".to_string(),
        config.effective_repeats().to_string(),
        "--spin-iters".to_string(),
        config.spin_iters.to_string(),
        "--n-estimators".to_string(),
        config.effective_n_estimators().to_string(),
        "--learning-rate".to_string(),
        config.learning_rate.to_string(),
        "--num-leaves".to_string(),
        config.num_leaves.to_string(),
        "--deterministic".to_string(),
        config.deterministic.to_string(),
        "--perf-worker".to_string(),
        worker_spec.clone(),
    ];
    if config.is_smoke() {
        args.push("--smoke".to_string());
    }
    let outcome = run_monitored_command(&exe, &args, &opts)?;
    if !outcome.status.success() {
        return Err(ArborError::InvalidData {
            context: "collect_m5_perf_stat",
            reason: format!(
                "perf-worker '{worker_spec}' failed ({}): {}",
                outcome.status,
                outcome.stderr.trim()
            ),
        });
    }
    Ok((outcome.perf, outcome.peak_rss_kb))
}

// ============================================================================
// Deterministic Synthetic Generators for M5 Suites
// ============================================================================

fn generate_categorical_rich_pair(
    scale: M5Scale,
    seed: u64,
) -> Result<(SyntheticDataset, Vec<f32>)> {
    let (n_rows, n_cols) = match scale {
        M5Scale::Smoke => (1_000, 16),
        M5Scale::Standard => (40_000, 24),
        M5Scale::Full => (100_000, 32),
    };
    let ds = SyntheticSpec {
        kind: WorkloadKind::CategoricalRich,
        scale: scale.into(),
        n_rows,
        n_cols,
        seed,
    }
    .generate()?;

    // Build a deterministic continuous regression target on the exact same CategoricalRich feature
    // matrix with strong non-monotone categorical subset signals so Fisher partitioning cleanly
    // outperforms naive ordinal-code numerical splits.
    let mut rng = Xoshiro256PlusPlus::from_seed(seed ^ 0x51C0_4E61);
    let cat_cols = categorical_feature_indices(&ds.feature_kinds);
    let mut reg_targets = Vec::with_capacity(n_rows);
    for row in 0..n_rows {
        let base = row * n_cols;
        let mut y = 0.0_f64;
        for (ci, &col) in cat_cols.iter().enumerate() {
            let v = ds.features[base + col];
            if v.is_nan() {
                y += if ci % 2 == 0 { 0.85 } else { -0.85 };
            } else {
                let code = v as u64;
                let h = SplitMix64::new(
                    seed ^ ((col as u64 + 1).wrapping_mul(0x9E37_79B9_7F4A_7C15)) ^ code,
                )
                .next_u64();
                let sign = if (h & 1) == 1 { 1.0 } else { -1.0 };
                let weight = if ci < 4 { 1.3 } else { 0.45 };
                y += weight * sign;
            }
        }
        let first_num = cat_cols.len();
        if first_num + 2 < n_cols {
            let x0 = f64::from(ds.features[base + first_num]);
            let x1 = f64::from(ds.features[base + first_num + 1]);
            let x2 = f64::from(ds.features[base + first_num + 2]);
            if x0.is_finite() && x1.is_finite() {
                y += 0.7 * x0 * x1;
            }
            if x2.is_finite() {
                y -= 0.5 * x2;
            }
        }
        let (noise, _) = rng.next_normal_pair();
        reg_targets.push((y + 0.35 * noise) as f32);
    }

    Ok((ds, reg_targets))
}

fn generate_objective_dataset(
    case: ObjectiveBenchCase,
    scale: M5Scale,
    seed: u64,
    train_fraction: f64,
) -> Result<ObjectiveBenchData> {
    let (n_rows, n_cols) = match scale {
        M5Scale::Smoke => (1_000, 16),
        M5Scale::Standard => (20_000, 24),
        M5Scale::Full => (50_000, 32),
    };

    if matches!(case, ObjectiveBenchCase::LambdaRankNdcg5) {
        return generate_lambdarank_dataset(scale, n_cols, seed ^ 0x5207);
    }

    let case_seed = seed
        ^ match case {
            ObjectiveBenchCase::L1 => 0x5201,
            ObjectiveBenchCase::Huber => 0x5202,
            ObjectiveBenchCase::QuantileP10 => 0x5203,
            ObjectiveBenchCase::QuantileP90 => 0x5203,
            ObjectiveBenchCase::Poisson => 0x5205,
            ObjectiveBenchCase::TweedieP15 => 0x5206,
            ObjectiveBenchCase::MulticlassK4 => 0x5208,
            ObjectiveBenchCase::LambdaRankNdcg5 => 0x5207,
        };

    let mut rng = Xoshiro256PlusPlus::from_seed(case_seed);
    let mut features = vec![0.0_f32; n_rows * n_cols];
    let mut targets = vec![0.0_f32; n_rows];

    for (row, target_slot) in targets.iter_mut().enumerate() {
        let base = row * n_cols;
        let mut x = [0.0_f64; 6];
        let mut col = 0usize;
        while col < n_cols {
            let (z0, z1) = rng.next_normal_pair();
            for (offset, z) in [(0, z0), (1, z1)] {
                let c = col + offset;
                if c >= n_cols {
                    break;
                }
                let val = match case {
                    ObjectiveBenchCase::Poisson | ObjectiveBenchCase::TweedieP15 => {
                        z.clamp(-2.5, 2.5) * 0.6
                    }
                    _ => z,
                };
                if c < x.len() {
                    x[c] = val;
                }
                let is_nan = rng.next_f64() < 0.02;
                features[base + c] = if is_nan { f32::NAN } else { val as f32 };
            }
            col += 2;
        }

        let (eps, eps2) = rng.next_normal_pair();
        let y = match case {
            ObjectiveBenchCase::L1 | ObjectiveBenchCase::Huber => {
                let clean =
                    1.5 * x[0] - 1.2 * x[1] + 0.9 * x[2] * x[3] + 0.6 * x[4].max(0.0) - 0.5 * x[5];
                let outlier = if rng.next_f64() < 0.05 {
                    if eps2 >= 0.0 { 6.0 } else { -6.0 }
                } else {
                    0.35 * eps
                };
                clean + outlier
            }
            ObjectiveBenchCase::QuantileP10 | ObjectiveBenchCase::QuantileP90 => {
                let mu = 1.4 * x[0] - 1.0 * x[1] + 0.8 * x[2] * x[3] - 0.5 * x[5];
                let sigma = 0.35 + 0.85 * x[4].abs().min(2.5);
                mu + sigma * eps
            }
            ObjectiveBenchCase::Poisson => {
                let eta = (0.6 + 0.55 * x[0] - 0.45 * x[1] + 0.35 * x[2] * x[3] - 0.25 * x[4])
                    .clamp(-2.0, 2.4);
                sample_poisson_knuth(eta.exp(), &mut rng) as f64
            }
            ObjectiveBenchCase::TweedieP15 => {
                let eta = (0.4 + 0.5 * x[0] - 0.4 * x[1] + 0.3 * x[2] * x[3] - 0.2 * x[4])
                    .clamp(-1.8, 2.0);
                let mu = eta.exp();
                let zero_prob = (-mu.sqrt()).exp().clamp(0.05, 0.75);
                if rng.next_f64() < zero_prob {
                    0.0
                } else {
                    // Positive Gamma-like severity scaled to keep mean close to mu.
                    let u1 = rng.next_f64().clamp(1e-9, 1.0 - 1e-9);
                    let u2 = rng.next_f64().clamp(1e-9, 1.0 - 1e-9);
                    let gamma_shape2 = -u1.ln() - u2.ln();
                    (mu / (1.0 - zero_prob)) * 0.5 * gamma_shape2
                }
            }
            ObjectiveBenchCase::MulticlassK4 => {
                let logits = [
                    1.6 * x[0] + 1.1 * x[1] - 0.6 * x[4],
                    -1.5 * x[0] + 1.3 * x[2] + 0.7 * x[4],
                    1.4 * x[1] - 1.4 * x[2] + 1.0 * x[3],
                    -1.3 * x[3] + 1.1 * x[0] * x[1] - 0.8 * x[5],
                ];
                let max_l = logits.iter().copied().fold(f64::NEG_INFINITY, f64::max);
                let mut exps = [0.0_f64; 4];
                let mut z = 0.0_f64;
                for (k, &l) in logits.iter().enumerate() {
                    let e = (l - max_l).exp();
                    exps[k] = e;
                    z += e;
                }
                let u = rng.next_f64() * z;
                let mut acc = 0.0_f64;
                let mut chosen = 3usize;
                for (k, &e) in exps.iter().enumerate() {
                    acc += e;
                    if u <= acc {
                        chosen = k;
                        break;
                    }
                }
                chosen as f64
            }
            ObjectiveBenchCase::LambdaRankNdcg5 => 0.0,
        };
        *target_slot = y as f32;
    }

    let ds = SyntheticDataset {
        name: case.slug(),
        kind: WorkloadKind::DenseRegression,
        n_rows,
        n_cols,
        feature_kinds: vec![FeatureKind::Numerical; n_cols],
        features,
        targets,
        weights: None,
    };
    let train_rows = split_train_row_count(n_rows, train_fraction);
    let (train, test) = ds.split_train_test(train_rows)?;
    Ok(ObjectiveBenchData {
        train,
        test,
        train_groups: None,
        test_groups: None,
        degenerate_groups_embedded: 0,
    })
}

fn generate_lambdarank_dataset(
    scale: M5Scale,
    n_cols: usize,
    seed: u64,
) -> Result<ObjectiveBenchData> {
    let (n_train_queries, n_test_queries) = match scale {
        M5Scale::Smoke => (55usize, 18usize),
        M5Scale::Standard => (900usize, 240usize),
        M5Scale::Full => (2_400usize, 600usize),
    };

    let mut rng = Xoshiro256PlusPlus::from_seed(seed);
    let (train, train_groups, degen_train) =
        build_ranking_split(n_train_queries, n_cols, &mut rng, 0.45);
    let (test, test_groups, degen_test) =
        build_ranking_split(n_test_queries, n_cols, &mut rng, 0.45);

    Ok(ObjectiveBenchData {
        train,
        test,
        train_groups: Some(train_groups),
        test_groups: Some(test_groups),
        degenerate_groups_embedded: degen_train + degen_test,
    })
}

fn build_ranking_split(
    n_queries: usize,
    n_cols: usize,
    rng: &mut Xoshiro256PlusPlus,
    noise_scale: f64,
) -> (SyntheticDataset, Vec<u32>, usize) {
    let mut features = Vec::new();
    let mut targets = Vec::new();
    let mut groups = Vec::with_capacity(n_queries);
    let mut degenerate_count = 0usize;

    for q in 0..n_queries {
        // Embed 1-row, all-zero-relevance, and all-equal-relevance degenerate query groups!
        let mode = if q % 11 == 3 {
            degenerate_count += 1;
            1u8 // 1-row degenerate group
        } else if q % 13 == 5 {
            degenerate_count += 1;
            2u8 // all-zero-relevance group
        } else if q % 17 == 7 {
            degenerate_count += 1;
            3u8 // all-equal-nonzero group
        } else {
            0u8 // normal discriminative query group
        };

        let group_len: usize = match mode {
            1 => 1,
            2 => 6,
            3 => 5,
            _ => 10 + (q % 9),
        };
        groups.push(group_len as u32);

        for _ in 0..group_len {
            let mut x = [0.0_f64; 5];
            let mut col = 0usize;
            while col < n_cols {
                let (z0, z1) = rng.next_normal_pair();
                for (offset, z) in [(0, z0), (1, z1)] {
                    let c = col + offset;
                    if c >= n_cols {
                        break;
                    }
                    if c < x.len() {
                        x[c] = z;
                    }
                    let is_nan = rng.next_f64() < 0.015;
                    features.push(if is_nan { f32::NAN } else { z as f32 });
                }
                col += 2;
            }
            let (eps, _) = rng.next_normal_pair();
            let rel: f32 = match mode {
                1 => 1.0,
                2 => 0.0,
                3 => 2.0,
                _ => {
                    let s = 1.4 * x[0] - 1.1 * x[1]
                        + 0.8 * x[2] * x[3]
                        + 0.5 * x[4]
                        + noise_scale * eps;
                    if s < -1.1 {
                        0.0
                    } else if s < 0.0 {
                        1.0
                    } else if s < 1.1 {
                        2.0
                    } else if s < 2.2 {
                        3.0
                    } else {
                        4.0
                    }
                }
            };
            targets.push(rel);
        }
    }

    let n_rows = targets.len();
    let ds = SyntheticDataset {
        name: "lambdarank-ndcg5",
        kind: WorkloadKind::DenseRegression,
        n_rows,
        n_cols,
        feature_kinds: vec![FeatureKind::Numerical; n_cols],
        features,
        targets,
        weights: None,
    };
    (ds, groups, degenerate_count)
}

fn generate_goss_dataset(scale: M5Scale, seed: u64) -> Result<SyntheticDataset> {
    let (n_rows, n_cols) = match scale {
        M5Scale::Smoke => (2_000, 16),
        M5Scale::Standard => (40_000, 24),
        M5Scale::Full => (100_000, 32),
    };
    SyntheticSpec {
        kind: WorkloadKind::DenseRegression,
        scale: scale.into(),
        n_rows,
        n_cols,
        seed: seed ^ 0x5301,
    }
    .generate()
}

fn generate_monotone_dataset(
    scale: M5Scale,
    seed: u64,
    train_fraction: f64,
) -> Result<(SyntheticDataset, SyntheticDataset, Vec<i8>)> {
    let (n_rows, n_cols) = match scale {
        M5Scale::Smoke => (1_200, 12),
        M5Scale::Standard => (20_000, 12),
        M5Scale::Full => (50_000, 12),
    };
    let mut constraints = vec![0_i8; n_cols];
    constraints[0] = 1;
    constraints[1] = -1;
    constraints[3] = 1;
    constraints[4] = -1;

    let mut rng = Xoshiro256PlusPlus::from_seed(seed ^ 0x5302);
    let mut features = vec![0.0_f32; n_rows * n_cols];
    let mut targets = vec![0.0_f32; n_rows];

    for (row, target_slot) in targets.iter_mut().enumerate() {
        let base = row * n_cols;
        let mut x = [0.0_f64; 6];
        for c in 0..n_cols {
            let val = rng.next_f64() * 4.0 - 2.0;
            if c < x.len() {
                x[c] = val;
            }
            features[base + c] = val as f32;
        }
        let (noise, _) = rng.next_normal_pair();
        // Include slight non-monotone cross-term + noise so constraints actively bind during splits.
        let y = 1.4 * x[0] - 1.2 * x[1] + 0.9 * x[3] - 0.8 * x[4] + 0.5 * x[2] * x[5]
            - 0.25 * x[0] * x[4]
            + 0.65 * noise;
        *target_slot = y as f32;
    }

    let ds = SyntheticDataset {
        name: "monotone-constraints",
        kind: WorkloadKind::DenseRegression,
        n_rows,
        n_cols,
        feature_kinds: vec![FeatureKind::Numerical; n_cols],
        features,
        targets,
        weights: None,
    };
    let train_rows = split_train_row_count(n_rows, train_fraction);
    let (train, test) = ds.split_train_test(train_rows)?;
    Ok((train, test, constraints))
}

fn generate_interaction_dataset(
    scale: M5Scale,
    seed: u64,
    train_fraction: f64,
) -> Result<(SyntheticDataset, SyntheticDataset, Vec<Vec<usize>>)> {
    let (n_rows, n_cols) = match scale {
        M5Scale::Smoke => (1_200, 8),
        M5Scale::Standard => (20_000, 8),
        M5Scale::Full => (50_000, 8),
    };
    let groups = vec![vec![0, 1], vec![2, 3]];

    let mut rng = Xoshiro256PlusPlus::from_seed(seed ^ 0x5303);
    let mut features = vec![0.0_f32; n_rows * n_cols];
    let mut targets = vec![0.0_f32; n_rows];

    for (row, target_slot) in targets.iter_mut().enumerate() {
        let base = row * n_cols;
        let mut x = [0.0_f64; 8];
        for c in 0..n_cols {
            let val = rng.next_f64() * 2.0 - 1.0;
            x[c] = val;
            features[base + c] = val as f32;
        }
        let (noise, _) = rng.next_normal_pair();
        // Mix allowed interactions (x0*x1, x2*x3) with forbidden cross-group terms (x0*x2, x4*x5).
        let y = 2.0 * x[0] * x[1]
            + 2.0 * x[2] * x[3]
            + 1.5 * x[0] * x[2]
            + 1.5 * x[4] * x[5]
            + x[4]
            + 0.4 * noise;
        *target_slot = y as f32;
    }

    let ds = SyntheticDataset {
        name: "interaction-constraints",
        kind: WorkloadKind::DenseRegression,
        n_rows,
        n_cols,
        feature_kinds: vec![FeatureKind::Numerical; n_cols],
        features,
        targets,
        weights: None,
    };
    let train_rows = split_train_row_count(n_rows, train_fraction);
    let (train, test) = ds.split_train_test(train_rows)?;
    Ok((train, test, groups))
}

struct EarlyStopDataset {
    train: SyntheticDataset,
    val: SyntheticDataset,
    train_groups: Option<Vec<u32>>,
    val_groups: Option<Vec<u32>>,
    max_estimators: u32,
    patience: u32,
}

fn generate_early_stop_l2_dataset(scale: M5Scale, seed: u64) -> Result<EarlyStopDataset> {
    let (n_train, n_val, n_cols, max_est, patience) = match scale {
        M5Scale::Smoke => (320usize, 200usize, 10usize, 80u32, 8u32),
        M5Scale::Standard => (2_500usize, 1_200usize, 14usize, 150u32, 12u32),
        M5Scale::Full => (8_000usize, 3_000usize, 16usize, 200u32, 15u32),
    };
    let mut rng = Xoshiro256PlusPlus::from_seed(seed ^ 0x5304);
    let make = |n: usize, r: &mut Xoshiro256PlusPlus| {
        let mut features = vec![0.0_f32; n * n_cols];
        let mut targets = vec![0.0_f32; n];
        for i in 0..n {
            for c in 0..n_cols {
                let (z, _) = r.next_normal_pair();
                features[i * n_cols + c] = z as f32;
            }
            let (noise, _) = r.next_normal_pair();
            targets[i] = (1.5 * f64::from(features[i * n_cols])
                - 1.2 * f64::from(features[i * n_cols + 1])
                + 2.4 * noise) as f32;
        }
        SyntheticDataset {
            name: "early-stop-l2",
            kind: WorkloadKind::DenseRegression,
            n_rows: n,
            n_cols,
            feature_kinds: vec![FeatureKind::Numerical; n_cols],
            features,
            targets,
            weights: None,
        }
    };
    Ok(EarlyStopDataset {
        train: make(n_train, &mut rng),
        val: make(n_val, &mut rng),
        train_groups: None,
        val_groups: None,
        max_estimators: max_est,
        patience,
    })
}

fn generate_early_stop_binary_dataset(scale: M5Scale, seed: u64) -> Result<EarlyStopDataset> {
    let (n_train, n_val, n_cols, max_est, patience) = match scale {
        M5Scale::Smoke => (360usize, 240usize, 10usize, 80u32, 8u32),
        M5Scale::Standard => (2_500usize, 1_200usize, 14usize, 150u32, 12u32),
        M5Scale::Full => (8_000usize, 3_000usize, 16usize, 200u32, 15u32),
    };
    let mut rng = Xoshiro256PlusPlus::from_seed(seed ^ 0x5305);
    let make = |n: usize, r: &mut Xoshiro256PlusPlus| {
        let mut features = vec![0.0_f32; n * n_cols];
        let mut targets = vec![0.0_f32; n];
        for i in 0..n {
            for c in 0..n_cols {
                let (z, _) = r.next_normal_pair();
                features[i * n_cols + c] = z as f32;
            }
            let eta =
                1.1 * f64::from(features[i * n_cols]) - 0.9 * f64::from(features[i * n_cols + 1]);
            let p = 1.0 / (1.0 + (-eta).exp());
            targets[i] = if r.next_f64() < p { 1.0 } else { 0.0 };
        }
        SyntheticDataset {
            name: "early-stop-binary",
            kind: WorkloadKind::DenseBinary,
            n_rows: n,
            n_cols,
            feature_kinds: vec![FeatureKind::Numerical; n_cols],
            features,
            targets,
            weights: None,
        }
    };
    Ok(EarlyStopDataset {
        train: make(n_train, &mut rng),
        val: make(n_val, &mut rng),
        train_groups: None,
        val_groups: None,
        max_estimators: max_est,
        patience,
    })
}

fn generate_early_stop_ranking_dataset(scale: M5Scale, seed: u64) -> Result<EarlyStopDataset> {
    let (n_tr_q, n_va_q, n_cols, max_est, patience) = match scale {
        M5Scale::Smoke => (30usize, 18usize, 10usize, 80u32, 8u32),
        M5Scale::Standard => (180usize, 90usize, 14usize, 150u32, 12u32),
        M5Scale::Full => (480usize, 200usize, 16usize, 200u32, 15u32),
    };
    let mut rng = Xoshiro256PlusPlus::from_seed(seed ^ 0x5306);
    let (tr, tr_g, _) = build_ranking_split(n_tr_q, n_cols, &mut rng, 1.9);
    let (va, va_g, _) = build_ranking_split(n_va_q, n_cols, &mut rng, 1.9);
    Ok(EarlyStopDataset {
        train: tr,
        val: va,
        train_groups: Some(tr_g),
        val_groups: Some(va_g),
        max_estimators: max_est,
        patience,
    })
}

fn sample_poisson_knuth(lambda: f64, rng: &mut Xoshiro256PlusPlus) -> u32 {
    let l = (-lambda).exp();
    let mut k = 0u32;
    let mut p = 1.0_f64;
    loop {
        k = k.saturating_add(1);
        p *= rng.next_f64().max(1e-16);
        if p <= l || k >= 64 {
            return k - 1;
        }
    }
}

// ============================================================================
// Markdown Renderer (GitHub-Flavored Markdown)
// ============================================================================

/// Renders a structured [`M5BenchReport`] as a GitHub-Flavored Markdown report.
#[must_use]
pub fn render_m5_bench_markdown(report: &M5BenchReport) -> String {
    let mut out = String::with_capacity(8192);
    let _ = writeln!(
        out,
        "# ArborSum M5 Full Industrial GBDT & C++ Parity Report\n"
    );
    let _ = writeln!(out, "- **ArborSum version:** `{}`", report.arborsum_version);
    let _ = writeln!(
        out,
        "- **Suite / Scale / Smoke:** `{}` / `{}` / `{}`",
        report.suite, report.scale, report.smoke
    );
    let _ = writeln!(
        out,
        "- **Threads / Repeats / Seed:** `{}` (requested: `{:?}`) / `{}` / `{}`",
        report.effective_threads, report.requested_threads, report.effective_repeats, report.seed
    );
    let _ = writeln!(
        out,
        "- **Hyperparameters:** `n_estimators={}`, `learning_rate={}`, `num_leaves={}`, `deterministic={}`",
        report.n_estimators, report.learning_rate, report.num_leaves, report.deterministic
    );
    let _ = writeln!(
        out,
        "- **CPU Topology:** online=`{}` ({}), allowed=`{}` ({}), l3_coherent=`{}` ({}), default_threads=`{}`",
        format_cpu_list(&report.topology.online_cpus),
        report.topology.online_cpus.len(),
        format_cpu_list(&report.topology.allowed_cpus),
        report.topology.allowed_cpus.len(),
        format_cpu_list(&report.topology.l3_coherent_cpus),
        report.topology.l3_coherent_cpus.len(),
        report.topology.default_num_threads
    );
    if let Some(pin) = &report.pin_cpus {
        let _ = writeln!(out, "- **CPU pinning (`taskset -c`):** `{pin}`");
    }
    if let Some(avail) = &report.perf_availability {
        let _ = writeln!(
            out,
            "- **Perf stat availability:** `{}`",
            format_perf_availability(avail)
        );
    }
    let _ = writeln!(
        out,
        "- **LightGBM binary:** `{}`",
        report.lightgbm_binary.as_deref().unwrap_or("not found")
    );
    let _ = writeln!(
        out,
        "- **XGBoost (`xgb_oracle`) binary:** `{}`\n",
        report.xgboost_binary.as_deref().unwrap_or("not found")
    );

    // Suite 1: Categorical Parity
    if !report.categorical_parity.is_empty() {
        let _ = writeln!(
            out,
            "## Suite 1: Categorical Parity (`WorkloadKind::CategoricalRich`)\n"
        );
        let _ = writeln!(
            out,
            "| Task | Engine | Status | Validation Metrics | Quantize (ms) | Boost (ms) | Train Total (ms) | Predict (ms) | Peak RSS (MiB) | 1T==NT | Raw==Quant (0-ULP) |"
        );
        let _ = writeln!(
            out,
            "| :--- | :--- | :--- | :--- | ---: | ---: | ---: | ---: | ---: | :---: | :---: |"
        );
        for task in &report.categorical_parity {
            for run in &task.runs {
                match &run.outcome {
                    M5RunStatus::Completed(m) => {
                        let raw_quant = if run.engine == M5Engine::ArborsumFisher {
                            if task.raw_vs_quant_zero_ulp_verified {
                                format!("PASS ({} adv)", task.raw_vs_quant_adversarial_rows)
                            } else {
                                "FAIL".to_string()
                            }
                        } else {
                            "-".to_string()
                        };
                        let _ = writeln!(
                            out,
                            "| `{}` | `{}` | ok | {} | {} | {} | {:.2} | {:.2} | {} | {} | {} |",
                            task.task_id,
                            run.engine.slug(),
                            format_validation_metric(&m.validation),
                            fmt_opt_f64(m.quantize_ms, 2),
                            fmt_opt_f64(m.boost_ms, 2),
                            m.train_total_ms,
                            m.predict_ms,
                            fmt_opt_mib(m.peak_rss_kb),
                            fmt_opt_pass(m.determinism_1t_vs_nt_verified),
                            raw_quant,
                        );
                    }
                    M5RunStatus::Skipped { reason } => {
                        let _ = writeln!(
                            out,
                            "| `{}` | `{}` | skipped | {} | - | - | - | - | - | - | - |",
                            task.task_id,
                            run.engine.slug(),
                            escape_md_cell(reason),
                        );
                    }
                }
            }
        }
        out.push('\n');

        let has_cat_parity = report
            .categorical_parity
            .iter()
            .any(|t| !t.parity.is_empty());
        if has_cat_parity {
            let _ = writeln!(out, "### Categorical Cross-Engine Prediction Parity\n");
            let _ = writeln!(
                out,
                "| Task | Pair | Max Abs Diff | Mean Abs Diff | RMSE | Pearson r | Spearman rho |"
            );
            let _ = writeln!(out, "| :--- | :--- | ---: | ---: | ---: | ---: | ---: |");
            for task in &report.categorical_parity {
                for p in &task.parity {
                    let _ = writeln!(
                        out,
                        "| `{}` | `{}` vs `{}` | {:.6e} | {:.6e} | {:.6e} | {:.6} | {:.6} |",
                        task.task_id,
                        p.lhs_engine.slug(),
                        p.rhs_engine.slug(),
                        p.metrics.max_abs_diff,
                        p.metrics.mean_abs_diff,
                        p.metrics.rmse,
                        p.metrics.pearson_r,
                        p.metrics.spearman_rho,
                    );
                }
            }
            out.push('\n');
        }
    }

    // Suite 2: All 7 New M5 Objectives
    if !report.objectives_suite.is_empty() {
        let _ = writeln!(
            out,
            "## Suite 2: All 7 New M5 Objectives vs LightGBM & XGBoost\n"
        );
        let _ = writeln!(
            out,
            "| Case | Objective | Engine | Status | Validation Metrics | Quantize (ms) | Boost (ms) | Train Total (ms) | Predict (ms) | Trees/s | Peak RSS (MiB) | 1T==NT |"
        );
        let _ = writeln!(
            out,
            "| :--- | :--- | :--- | :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: | :---: |"
        );
        for case in &report.objectives_suite {
            for run in &case.runs {
                match &run.outcome {
                    M5RunStatus::Completed(m) => {
                        let _ = writeln!(
                            out,
                            "| `{}` | {} | `{}` | ok | {} | {} | {} | {:.2} | {:.2} | {:.1} | {} | {} |",
                            case.case_id,
                            case.objective_label,
                            run.engine.slug(),
                            format_validation_metric(&m.validation),
                            fmt_opt_f64(m.quantize_ms, 2),
                            fmt_opt_f64(m.boost_ms, 2),
                            m.train_total_ms,
                            m.predict_ms,
                            m.trees_per_sec,
                            fmt_opt_mib(m.peak_rss_kb),
                            fmt_opt_pass(m.determinism_1t_vs_nt_verified),
                        );
                    }
                    M5RunStatus::Skipped { reason } => {
                        let _ = writeln!(
                            out,
                            "| `{}` | {} | `{}` | skipped | {} | - | - | - | - | - | - | - |",
                            case.case_id,
                            case.objective_label,
                            run.engine.slug(),
                            escape_md_cell(reason),
                        );
                    }
                }
            }
        }
        out.push('\n');

        let has_obj_parity = report.objectives_suite.iter().any(|c| !c.parity.is_empty());
        if has_obj_parity {
            let _ = writeln!(out, "### Objectives Cross-Engine Prediction Parity\n");
            let _ = writeln!(
                out,
                "| Case | Pair | Max Abs Diff | Mean Abs Diff | RMSE | Pearson r | Spearman rho |"
            );
            let _ = writeln!(out, "| :--- | :--- | ---: | ---: | ---: | ---: | ---: |");
            for case in &report.objectives_suite {
                for p in &case.parity {
                    let _ = writeln!(
                        out,
                        "| `{}` | `{}` vs `{}` | {:.6e} | {:.6e} | {:.6e} | {:.6} | {:.6} |",
                        case.case_id,
                        p.lhs_engine.slug(),
                        p.rhs_engine.slug(),
                        p.metrics.max_abs_diff,
                        p.metrics.mean_abs_diff,
                        p.metrics.rmse,
                        p.metrics.pearson_r,
                        p.metrics.spearman_rho,
                    );
                }
            }
            out.push('\n');
        }
    }

    // Suite 3: Constraints, GOSS & Early Stopping
    if let Some(s3) = &report.constraints_early_stop {
        let _ = writeln!(
            out,
            "## Suite 3: GOSS, Monotone & Interaction Constraints, and Early Stopping\n"
        );

        let g = &s3.goss;
        let _ = writeln!(
            out,
            "### 3A. GOSS (`top_rate={}`, `other_rate={}`) vs Full-Data GBDT & LightGBM GOSS\n",
            g.top_rate, g.other_rate
        );
        let _ = writeln!(
            out,
            "| Engine | Status | Boost (ms) | Train Total (ms) | Speedup | Val RMSE | RMSE Delta | 1T==NT |"
        );
        let _ = writeln!(
            out,
            "| :--- | :--- | ---: | ---: | ---: | ---: | ---: | :---: |"
        );
        let _ = writeln!(
            out,
            "| `arborsum-full` | ok | {:.2} | {:.2} | 1.00x | {:.5} | baseline | - |",
            g.arborsum_full_boost_ms, g.arborsum_full_train_total_ms, g.arborsum_full_rmse
        );
        let _ = writeln!(
            out,
            "| `arborsum-goss` | ok | {:.2} | {:.2} | {:.2}x (boost) | {:.5} | {:+.5} ({:+.2}%) | {} |",
            g.arborsum_goss_boost_ms,
            g.arborsum_goss_train_total_ms,
            g.goss_boost_speedup,
            g.arborsum_goss_rmse,
            g.rmse_delta,
            g.rmse_rel_delta_pct,
            if g.determinism_1t_vs_nt_verified {
                "PASS"
            } else {
                "SKIP"
            }
        );
        match &g.lightgbm_goss {
            M5RunStatus::Completed(m) => {
                let _ = writeln!(
                    out,
                    "| `lightgbm-goss` | ok | - | {:.2} | - | {:.5} | - | - |",
                    m.train_total_ms, m.validation.primary_value
                );
            }
            M5RunStatus::Skipped { reason } => {
                let _ = writeln!(
                    out,
                    "| `lightgbm-goss` | skipped | - | - | - | {} | - | - |",
                    escape_md_cell(reason)
                );
            }
        }
        out.push('\n');

        let _ = writeln!(
            out,
            "### 3B. Monotone Constraints (`0 / {}` Global Violations Proof)\n",
            M5_MONOTONE_CHECK_PAIRS
        );
        let _ = writeln!(
            out,
            "| Objective | Metric | Unconstrained (ms) | Constrained (ms) | Overhead | Unconstrained Metric | Constrained Metric | Violations | 1T==NT | Note |"
        );
        let _ = writeln!(
            out,
            "| :--- | :--- | ---: | ---: | ---: | ---: | ---: | :---: | :---: | :--- |"
        );
        for m in &s3.monotone {
            let _ = writeln!(
                out,
                "| `{}` | `{}` | {:.2} | {:.2} | {:+.1}% | {:.5} | {:.5} | {}/{} | {} | {} |",
                m.objective,
                m.metric_name,
                m.unconstrained_boost_ms,
                m.constrained_boost_ms,
                m.overhead_pct,
                m.unconstrained_metric,
                m.constrained_metric,
                m.violations,
                m.checked_pairs,
                if m.determinism_1t_vs_nt_verified {
                    "PASS"
                } else {
                    "SKIP"
                },
                escape_md_cell(&m.upstream_note),
            );
        }
        out.push('\n');

        let ic = &s3.interaction;
        let _ = writeln!(
            out,
            "### 3C. Interaction Constraints (`{:?}` Whole-Path Structural Proof)\n",
            ic.groups
        );
        let _ = writeln!(
            out,
            "| Trees | Paths Audited | Illegal Paths | Unconstrained (ms) | Constrained (ms) | Overhead | Unconstrained RMSE | Constrained RMSE | 1T==NT |"
        );
        let _ = writeln!(
            out,
            "| ---: | ---: | :---: | ---: | ---: | ---: | ---: | ---: | :---: |"
        );
        let _ = writeln!(
            out,
            "| {} | {} | {} | {:.2} | {:.2} | {:+.1}% | {:.5} | {:.5} | {} |\n",
            ic.num_trees,
            ic.total_paths_checked,
            ic.illegal_paths,
            ic.unconstrained_boost_ms,
            ic.constrained_boost_ms,
            ic.overhead_pct,
            ic.unconstrained_rmse,
            ic.constrained_rmse,
            if ic.determinism_1t_vs_nt_verified {
                "PASS"
            } else {
                "SKIP"
            },
        );

        let _ = writeln!(
            out,
            "### 3D. Incremental `EvalSet` Early Stopping (`0`-ULP Batch Parity & Speedup)\n"
        );
        let _ = writeln!(
            out,
            "| Case | Objective | Metric | Best Iter | Retained / Max | Best Score | Incr Fit (ms) | Naive Fit+Batch (ms) | Speedup | Incr==Batch (0-ULP) | 1T==NT |"
        );
        let _ = writeln!(
            out,
            "| :--- | :--- | :--- | ---: | :---: | ---: | ---: | ---: | ---: | :---: | :---: |"
        );
        for es in &s3.early_stopping {
            let _ = writeln!(
                out,
                "| `{}` | `{}` | `{}` | {} | {} / {} | {:.5} | {:.2} | {:.2} | {:.2}x | {} | {} |",
                es.case_id,
                es.objective,
                es.metric_name,
                es.best_iteration,
                es.retained_trees,
                es.max_estimators,
                es.best_score,
                es.incremental_fit_ms,
                es.fit_without_eval_ms + es.naive_batch_eval_ms,
                es.incremental_vs_naive_speedup,
                if es.incremental_vs_batch_zero_ulp {
                    "PASS"
                } else {
                    "FAIL"
                },
                if es.determinism_1t_vs_nt_verified {
                    "PASS"
                } else {
                    "SKIP"
                },
            );
        }
        out.push('\n');
    }

    // Hardware PMU Counters (when collected)
    let mut perf_rows: Vec<(String, String, &PerfStatSummary)> = Vec::new();
    for task in &report.categorical_parity {
        for run in &task.runs {
            if let M5RunStatus::Completed(m) = &run.outcome
                && let Some(perf) = &m.perf_stat
            {
                perf_rows.push((task.task_id.clone(), run.engine.slug().to_string(), perf));
            }
        }
    }
    for case in &report.objectives_suite {
        for run in &case.runs {
            if let M5RunStatus::Completed(m) = &run.outcome
                && let Some(perf) = &m.perf_stat
            {
                perf_rows.push((case.case_id.clone(), run.engine.slug().to_string(), perf));
            }
        }
    }
    if let Some(s3) = &report.constraints_early_stop {
        if let Some(perf) = &s3.goss.arborsum_goss_perf_stat {
            perf_rows.push(("goss".to_string(), "arborsum-goss".to_string(), perf));
        }
        if let M5RunStatus::Completed(m) = &s3.goss.lightgbm_goss
            && let Some(perf) = &m.perf_stat
        {
            perf_rows.push(("goss".to_string(), "lightgbm-goss".to_string(), perf));
        }
        for m in &s3.monotone {
            if let Some(perf) = &m.perf_stat {
                perf_rows.push((
                    format!("monotone-{}", m.objective),
                    "arborsum".to_string(),
                    perf,
                ));
            }
        }
        if let Some(perf) = &s3.interaction.perf_stat {
            perf_rows.push(("interaction".to_string(), "arborsum".to_string(), perf));
        }
        for es in &s3.early_stopping {
            if let Some(perf) = &es.perf_stat {
                perf_rows.push((es.case_id.clone(), "arborsum".to_string(), perf));
            }
        }
    }
    if !perf_rows.is_empty() {
        let _ = writeln!(
            out,
            "## Hardware PMU Counters (`perf stat -x, --no-scale`)\n"
        );
        let _ = writeln!(
            out,
            "| Target | Engine | Cycles | Instructions | IPC | L1d Core Miss | LLC Miss | Branch Miss |"
        );
        let _ = writeln!(
            out,
            "| :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: |"
        );
        for (target, label, perf) in perf_rows {
            let _ = writeln!(
                out,
                "| `{}` | `{}` | {} | {} | {} | {} | {} | {} |",
                target,
                label,
                fmt_opt_u64(perf.totals.cycles),
                fmt_opt_u64(perf.totals.instructions),
                fmt_opt_f64(perf.derived.ipc, 3),
                fmt_opt_pct(perf.derived.l1d_miss_rate_core),
                fmt_opt_pct(perf.derived.cache_miss_rate),
                fmt_opt_pct(perf.derived.branch_miss_rate),
            );
        }
        out.push('\n');
    }

    out
}

// ============================================================================
// Private Helpers
// ============================================================================

#[allow(clippy::too_many_arguments)]
fn build_m5_boosting_config(
    objective: ObjectiveSpec,
    n_estimators: u32,
    learning_rate: f64,
    num_leaves: u32,
    threads: usize,
    deterministic: bool,
    seed: u64,
    categorical_reg: bool,
) -> BoostingConfig {
    let mut regularization = RegularizationConfig {
        reg_lambda: 1.0,
        reg_alpha: 0.0,
        ..RegularizationConfig::default()
    };
    if categorical_reg {
        regularization.cat_smooth = 10.0;
        regularization.cat_l2 = 10.0;
        regularization.max_cat_to_onehot = 4;
        regularization.min_data_per_group = 1;
    }

    BoostingConfig {
        objective,
        n_estimators,
        learning_rate,
        subsample: 1.0,
        colsample_bytree: 1.0,
        colsample_bynode: 1.0,
        growth: TreeGrowthConfig {
            policy: TreeGrowthPolicy::LeafWise {
                num_leaves,
                max_depth: None,
            },
            min_child_samples: 5,
            min_child_weight: 1.0,
            min_split_gain: 0.0,
        },
        regularization,
        binning: BinningConfig::default(),
        parallelism: ParallelismConfig {
            num_threads: Some(threads),
            mode: ParallelMode::Auto,
        },
        determinism: DeterminismConfig {
            deterministic,
            seed,
            ..DeterminismConfig::default()
        },
        goss: None,
        monotone_constraints: None,
        interaction_constraints: None,
        early_stopping_rounds: None,
    }
}

fn build_early_stop_config(
    objective: ObjectiveSpec,
    n_estimators: u32,
    early_stopping_rounds: Option<u32>,
    threads: usize,
    deterministic: bool,
    seed: u64,
) -> BoostingConfig {
    let mut cfg = build_m5_boosting_config(
        objective,
        n_estimators,
        0.25,
        16,
        threads,
        deterministic,
        seed,
        false,
    );
    cfg.growth.policy = TreeGrowthPolicy::LeafWise {
        num_leaves: 16,
        max_depth: Some(6),
    };
    cfg.growth.min_child_samples = 4;
    cfg.regularization.reg_lambda = 0.05;
    cfg.early_stopping_rounds = early_stopping_rounds;
    cfg
}

#[allow(clippy::too_many_arguments)]
fn verify_1t_vs_nt_model_determinism(
    base_cfg: &BoostingConfig,
    qds_nt: &QuantizedDataset,
    mappers_nt: &arborsum_core::BinMappers,
    model_nt: &GbdtModel,
    raw_preds_nt: &[f64],
    train_view: RowMajorView<'_, f32>,
    test_view: RowMajorView<'_, f32>,
    train_targets: &[f32],
    feature_kinds: &[FeatureKind],
    train_groups: Option<&[u32]>,
    effective_threads: usize,
    spin_iters: u32,
    pool_1t: &ThreadPool,
) -> Result<()> {
    let owned_alt_pool = if effective_threads == 1 {
        Some(ThreadPool::with_spin_iters(2, spin_iters)?)
    } else {
        None
    };
    let alt_pool = owned_alt_pool.as_ref().unwrap_or(pool_1t);
    let alt_threads = alt_pool.num_threads();

    let mut alt_cfg = base_cfg.clone();
    alt_cfg.parallelism.num_threads = Some(alt_threads);
    let check_iters = base_cfg.n_estimators.min(12);
    alt_cfg.n_estimators = check_iters;

    let (qds_alt, mappers_alt) = QuantizedDataset::from_row_major_f32(
        train_view,
        feature_kinds,
        &alt_cfg.binning,
        &alt_cfg.determinism,
        alt_pool,
    )?;
    if qds_nt != &qds_alt || mappers_nt != &mappers_alt {
        return Err(ArborError::InvalidData {
            context: "m5_bench::determinism",
            reason: format!(
                "quantization diverged between {effective_threads}T and {alt_threads}T"
            ),
        });
    }

    let mut fit_opts = FitOptions::new().with_feature_kinds(feature_kinds);
    if let Some(g) = train_groups {
        fit_opts = fit_opts.with_groups(g);
    }
    let alt_model = GbdtBooster::new(alt_cfg)?.fit_quantized_with_pool(
        &qds_alt,
        &mappers_alt,
        train_targets,
        fit_opts,
        alt_pool,
    )?;

    let check_trees = (check_iters as usize) * model_nt.num_outputs();
    if model_nt.ensemble().base_scores() != alt_model.ensemble().base_scores()
        || model_nt.ensemble().trees().get(..check_trees) != Some(alt_model.ensemble().trees())
    {
        return Err(ArborError::InvalidData {
            context: "m5_bench::determinism",
            reason: format!(
                "ensemble diverged between {effective_threads}T and {alt_threads}T over {check_trees} trees"
            ),
        });
    }

    if check_iters == base_cfg.n_estimators {
        let mut alt_raw = vec![0.0_f64; raw_preds_nt.len()];
        alt_model.predict_raw_row_major_f32_into(test_view, &mut alt_raw, alt_pool)?;
        for (idx, (&a, &b)) in raw_preds_nt.iter().zip(alt_raw.iter()).enumerate() {
            if a.to_bits() != b.to_bits() {
                return Err(ArborError::InvalidData {
                    context: "m5_bench::determinism",
                    reason: format!(
                        "prediction 0-ULP mismatch at index {idx}: {effective_threads}T={a:e} != {alt_threads}T={b:e}"
                    ),
                });
            }
        }
    }

    Ok(())
}

fn count_categorical_splits(ensemble: &TreeEnsemble) -> usize {
    ensemble
        .trees()
        .iter()
        .map(|tree: &FlatTree| {
            tree.nodes()
                .iter()
                .filter(|node| !node.is_leaf() && node.is_categorical())
                .count()
        })
        .sum()
}

fn compute_engine_parity_pairs(
    preds_by_engine: &BTreeMap<M5Engine, Vec<f64>>,
    pairs: &[(M5Engine, M5Engine)],
) -> Result<Vec<M5ParityReport>> {
    let mut out = Vec::new();
    for &(lhs_engine, rhs_engine) in pairs {
        if let (Some(lhs), Some(rhs)) = (
            preds_by_engine.get(&lhs_engine),
            preds_by_engine.get(&rhs_engine),
        ) {
            let metrics = compute_parity(lhs, rhs)?;
            out.push(M5ParityReport {
                lhs_engine,
                rhs_engine,
                metrics,
            });
        }
    }
    Ok(out)
}

fn write_groups_file(groups: &[u32], path: &Path) -> Result<()> {
    let file = File::create(path).map_err(|err| ArborError::Io {
        context: "write_groups_file",
        message: format!("failed to create '{}': {err}", path.display()),
    })?;
    let mut writer = BufWriter::new(file);
    for &g in groups {
        writeln!(writer, "{g}").map_err(|err| ArborError::Io {
            context: "write_groups_file",
            message: format!("failed writing '{}': {err}", path.display()),
        })?;
    }
    writer.flush().map_err(|err| ArborError::Io {
        context: "write_groups_file",
        message: format!("failed flushing '{}': {err}", path.display()),
    })?;
    Ok(())
}

fn split_train_row_count(n_rows: usize, train_fraction: f64) -> usize {
    ((n_rows as f64) * train_fraction)
        .round()
        .clamp(1.0, (n_rows.saturating_sub(1)).max(1) as f64) as usize
}

fn median_f64(samples: &mut [f64]) -> Result<f64> {
    if samples.is_empty() {
        return Err(ArborError::InvalidData {
            context: "median_f64",
            reason: "cannot compute median of empty timing slice".to_string(),
        });
    }
    samples.sort_by(f64::total_cmp);
    let n = samples.len();
    if n % 2 == 1 {
        Ok(samples[n / 2])
    } else {
        Ok(0.5 * (samples[n / 2 - 1] + samples[n / 2]))
    }
}

fn trees_per_second(num_trees: usize, elapsed_ms: f64) -> f64 {
    let secs = (elapsed_ms * 1e-3).max(1e-9);
    num_trees as f64 / secs
}

fn join_usize_csv(values: &[usize]) -> String {
    let mut out = String::new();
    for (idx, v) in values.iter().enumerate() {
        if idx > 0 {
            out.push(',');
        }
        let _ = write!(&mut out, "{v}");
    }
    out
}

fn format_validation_metric(m: &M5ValidationMetric) -> String {
    let mut s = format!("{}={:.5}", m.primary_name, m.primary_value);
    if let (Some(name), Some(val)) = (&m.secondary_name, m.secondary_value) {
        if name == "accuracy" {
            let _ = write!(s, ", {name}={:.2}%", val * 100.0);
        } else {
            let _ = write!(s, ", {name}={val:.4}");
        }
    }
    if let (Some(name), Some(val)) = (&m.tertiary_name, m.tertiary_value) {
        if name == "accuracy" {
            let _ = write!(s, ", {name}={:.2}%", val * 100.0);
        } else {
            let _ = write!(s, ", {name}={val:.4}");
        }
    }
    s
}

fn format_perf_availability(avail: &PerfAvailability) -> String {
    match avail {
        PerfAvailability::Available {
            paranoid_level,
            hybrid_pmus,
        } => {
            let lvl = paranoid_level.map_or_else(|| "unknown".to_string(), |v| v.to_string());
            let pmus = if hybrid_pmus.is_empty() {
                "standard".to_string()
            } else {
                hybrid_pmus.join(", ")
            };
            format!("available (perf_event_paranoid={lvl}, pmus=[{pmus}])")
        }
        PerfAvailability::BlockedByParanoid { level } => {
            format!("blocked (perf_event_paranoid={level})")
        }
        PerfAvailability::Unavailable { reason } => format!("unavailable ({reason})"),
    }
}

fn format_cpu_list(cpus: &[u32]) -> String {
    if cpus.is_empty() {
        return "none".to_string();
    }
    let mut out = String::new();
    let mut idx = 0usize;
    while idx < cpus.len() {
        let start = cpus[idx];
        let mut end = start;
        while idx + 1 < cpus.len() && cpus[idx + 1] == end.saturating_add(1) {
            idx += 1;
            end = cpus[idx];
        }
        if !out.is_empty() {
            out.push(',');
        }
        if start == end {
            let _ = write!(out, "{start}");
        } else {
            let _ = write!(out, "{start}-{end}");
        }
        idx += 1;
    }
    out
}

fn escape_md_cell(s: &str) -> String {
    s.replace('|', "\\|").replace('\n', " ")
}

fn fmt_opt_u64(v: Option<u64>) -> String {
    v.map_or_else(|| "-".to_string(), |n| n.to_string())
}

fn fmt_opt_f64(v: Option<f64>, decimals: usize) -> String {
    v.map_or_else(|| "-".to_string(), |n| format!("{n:.decimals$}"))
}

fn fmt_opt_mib(kb: Option<u64>) -> String {
    kb.map_or_else(|| "-".to_string(), |v| format!("{:.2}", v as f64 / 1024.0))
}

fn fmt_opt_pct(v: Option<f64>) -> String {
    v.map_or_else(|| "-".to_string(), |n| format!("{:.2}%", n * 100.0))
}

fn fmt_opt_pass(v: Option<bool>) -> String {
    match v {
        Some(true) => "PASS".to_string(),
        Some(false) => "FAIL".to_string(),
        None => "-".to_string(),
    }
}

fn truncate_diagnostic(text: &str) -> String {
    const MAX_LEN: usize = 600;
    let trimmed = text.trim();
    if trimmed.len() <= MAX_LEN {
        trimmed.to_string()
    } else {
        let mut end = MAX_LEN;
        while end > 0 && !trimmed.is_char_boundary(end) {
            end -= 1;
        }
        format!("{}...(truncated)", &trimmed[..end])
    }
}

struct M5WorkDirHandle {
    path: PathBuf,
    cleanup_on_drop: bool,
}

impl M5WorkDirHandle {
    fn prepare(user_dir: Option<&Path>) -> Result<Self> {
        if let Some(dir) = user_dir {
            std::fs::create_dir_all(dir).map_err(|err| ArborError::Io {
                context: "M5WorkDirHandle::prepare",
                message: format!("failed creating work-dir '{}': {err}", dir.display()),
            })?;
            return Ok(Self {
                path: dir.to_path_buf(),
                cleanup_on_drop: false,
            });
        }

        let pid = std::process::id();
        let nonce = M5_WORKDIR_NONCE.fetch_add(1, Ordering::Relaxed);
        let dir = std::env::temp_dir().join(format!("arborsum-m5-bench-{pid}-{nonce}"));
        std::fs::create_dir_all(&dir).map_err(|err| ArborError::Io {
            context: "M5WorkDirHandle::prepare",
            message: format!("failed creating temp work-dir '{}': {err}", dir.display()),
        })?;
        Ok(Self {
            path: dir,
            cleanup_on_drop: true,
        })
    }

    fn path(&self) -> &Path {
        &self.path
    }
}

impl Drop for M5WorkDirHandle {
    fn drop(&mut self) {
        if self.cleanup_on_drop {
            let _ = std::fs::remove_dir_all(&self.path);
        }
    }
}
