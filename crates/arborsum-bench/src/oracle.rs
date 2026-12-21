//! Differential C++ oracle discovery, aligned invocation, and cross-oracle comparison.
//!
//! Supports LightGBM CLI (`force_col_wise=true` and `force_row_wise=true`) and the
//! companion `xgb_oracle` C-API driver (`lossguide`, plus optional `depthwise`) over
//! identical headerless CSV train/test splits.
//!
//! Binary discovery never relies on hardcoded machine-local paths:
//! - LightGBM: `--lightgbm-bin` -> `ARBORSUM_LIGHTGBM_BIN` -> `PATH` (`lightgbm`)
//! - XGBoost:  `--xgboost-bin`  -> `ARBORSUM_XGBOOST_BIN`  -> `PATH` (`xgb_oracle`)

use std::collections::BTreeMap;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicU64, Ordering};
use std::time::Instant;

use arborsum_core::{
    ArborError, FeatureKind, Result, SyntheticDataset, SyntheticSpec, WorkloadKind, WorkloadScale,
};
use serde::{Deserialize, Serialize};

use crate::csv_io::{read_predictions_file, write_dataset_csv_file};
use crate::env_manifest::RunEnvironment;
use crate::parity::{
    BinaryEvalMetrics, ParityMetrics, RegressionEvalMetrics, compute_parity, eval_binary_metrics,
    eval_regression_metrics,
};
use crate::perf::{
    CommandRunOptions, PerfAvailability, PerfStatSummary, probe_perf_availability,
    run_monitored_command, validate_cpu_list,
};

/// Environment variable overriding LightGBM binary discovery.
pub const ENV_LIGHTGBM_BIN: &str = "ARBORSUM_LIGHTGBM_BIN";
/// Environment variable overriding `xgb_oracle` binary discovery.
pub const ENV_XGBOOST_BIN: &str = "ARBORSUM_XGBOOST_BIN";
/// Default LightGBM executable name searched on `PATH`.
pub const DEFAULT_LIGHTGBM_EXE: &str = "lightgbm";
/// Default XGBoost oracle executable name searched on `PATH`.
pub const DEFAULT_XGBOOST_EXE: &str = "xgb_oracle";

static WORKDIR_NONCE: AtomicU64 = AtomicU64::new(0);

/// Mechanism through which an oracle binary was located.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum OracleDiscoverySource {
    /// Explicit CLI flag (`--lightgbm-bin` or `--xgboost-bin`).
    CliFlag,
    /// Environment variable (`ARBORSUM_LIGHTGBM_BIN` or `ARBORSUM_XGBOOST_BIN`).
    EnvVar,
    /// Executable resolved via `PATH`.
    PathLookup,
}

/// Resolved external oracle executable path and discovery provenance.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct ResolvedBinary {
    /// Filesystem path to the executable binary.
    pub path: PathBuf,
    /// How the binary path was discovered.
    pub source: OracleDiscoverySource,
}

/// Oracle engine variant executed in a comparison run.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Serialize, Deserialize)]
#[serde(rename_all = "kebab-case")]
pub enum OracleEngine {
    /// LightGBM CLI with `force_col_wise=true`.
    LightgbmCol,
    /// LightGBM CLI with `force_row_wise=true`.
    LightgbmRow,
    /// `xgb_oracle` with `--grow-policy lossguide` (leaf-wise parity with LightGBM).
    XgboostLossguide,
    /// `xgb_oracle` with `--grow-policy depthwise` (optional depth-wise baseline).
    XgboostDepthwise,
}

impl OracleEngine {
    /// Stable kebab-case identifier for reports and tables.
    pub const fn slug(self) -> &'static str {
        match self {
            Self::LightgbmCol => "lightgbm-col",
            Self::LightgbmRow => "lightgbm-row",
            Self::XgboostLossguide => "xgboost-lossguide",
            Self::XgboostDepthwise => "xgboost-depthwise",
        }
    }
}

/// Phase-isolated timing and memory telemetry emitted by `xgb_oracle --metrics-json-out`.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct XgbPhaseMetrics {
    /// Runtime XGBoost C library version string (`major.minor.patch`).
    pub xgboost_version: String,
    /// Number of training rows loaded by `xgb_oracle`.
    pub n_train: usize,
    /// Number of test rows loaded by `xgb_oracle`.
    pub n_test: usize,
    /// Number of feature columns loaded by `xgb_oracle`.
    pub n_features: usize,
    /// Number of boosting iterations executed.
    pub n_estimators: u64,
    /// Wall time spent parsing train and test CSV files (ms).
    pub csv_parse_ms: f64,
    /// Wall time constructing train and test `DMatrix` handles (ms).
    pub dmatrix_init_ms: f64,
    /// Wall time of iteration 0 (includes quantile sketch and `GHistIndexMatrix` build, ms).
    pub iter0_ms: f64,
    /// Wall time of iterations `1..n_estimators` (ms).
    pub iter1_to_n_ms: f64,
    /// Total training loop wall time (`iter0_ms + iter1_to_n_ms`, ms).
    pub train_wall_ms: f64,
    /// Wall time of `XGBoosterPredictFromDMatrix` (ms).
    pub predict_wall_ms: f64,
    /// Process peak RSS reported by `getrusage(RUSAGE_SELF)` in KiB (`-1` if unavailable).
    pub peak_rss_kb: i64,
}

/// Ground-truth evaluation metrics on the held-out test split.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(tag = "task", rename_all = "snake_case")]
pub enum GroundTruthEval {
    /// Regression evaluation (`rmse`, `null_rmse`, `r2`).
    Regression(RegressionEvalMetrics),
    /// Binary classification evaluation (`logloss`, `accuracy`, `positive_rate`).
    Binary(BinaryEvalMetrics),
}

/// Captured timing, peak RSS, ground-truth quality, and optional hardware counters for one run.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct OracleRunMetrics {
    /// Training wall-clock duration in milliseconds.
    pub train_wall_ms: f64,
    /// Prediction wall-clock duration in milliseconds.
    pub predict_wall_ms: f64,
    /// Combined end-to-end subprocess wall-clock time in milliseconds.
    pub total_wall_ms: f64,
    /// Peak resident set size in KiB, when available.
    pub peak_rss_kb: Option<u64>,
    /// Test-split ground-truth evaluation metrics.
    pub eval: GroundTruthEval,
    /// Internal phase timing breakdown from `xgb_oracle --metrics-json-out`, when applicable.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub xgb_phases: Option<XgbPhaseMetrics>,
    /// Hardware performance counter summary from `perf stat -x, --no-scale`, when collected.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub perf_stat: Option<PerfStatSummary>,
}

/// Outcome of an individual oracle engine execution.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(tag = "status", rename_all = "snake_case")]
pub enum OracleRunStatus {
    /// Engine ran cleanly and produced valid predictions.
    Completed(Box<OracleRunMetrics>),
    /// Engine was skipped because its external binary was not configured or found on `PATH`.
    Skipped {
        /// Human-readable explanation for skipping this engine.
        reason: String,
    },
}

/// Report entry for a single oracle engine on a single workload.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct OracleEngineReport {
    /// Oracle engine identifier.
    pub engine: OracleEngine,
    /// Completed metrics or skipped reason.
    pub outcome: OracleRunStatus,
}

/// Cross-oracle numerical parity entry comparing two completed engines on the same test split.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct ParityComparisonReport {
    /// Left-hand engine in `compute_parity(lhs, rhs)`.
    pub lhs_engine: OracleEngine,
    /// Right-hand engine in `compute_parity(lhs, rhs)`.
    pub rhs_engine: OracleEngine,
    /// Computed `f64` prediction parity metrics.
    pub metrics: ParityMetrics,
}

/// Per-workload report aggregating dataset metadata, engine runs, and cross-oracle parity.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct WorkloadOracleReport {
    /// Canonical workload slug (e.g. `"dense-regression"`).
    pub workload: String,
    /// Task type (`"regression"` or `"binary"`).
    pub task: String,
    /// Preset scale slug (`"smoke"`, `"standard"`, `"full"`).
    pub scale: String,
    /// Deterministic dataset PRNG seed.
    pub seed: u64,
    /// Total dataset rows (`n_train + n_test`).
    pub n_rows: usize,
    /// Training split row count.
    pub n_train: usize,
    /// Held-out test split row count.
    pub n_test: usize,
    /// Number of feature columns.
    pub n_cols: usize,
    /// Zero-based indices of categorical feature columns passed to both oracles.
    pub categorical_cols: Vec<usize>,
    /// Canonical 64-bit FNV-1a dataset checksum formatted as `0x{:016x}`.
    pub dataset_checksum_hex: String,
    /// Time spent generating the synthetic dataset in milliseconds.
    pub generate_ms: f64,
    /// Time spent writing shared `train.csv` and `test.csv` in milliseconds.
    pub csv_write_ms: f64,
    /// Individual oracle engine execution outcomes.
    pub runs: Vec<OracleEngineReport>,
    /// Pairwise cross-oracle prediction parity diagnostics.
    pub parity: Vec<ParityComparisonReport>,
}

/// Top-level structured report emitted by `arborsum-bench oracle-compare`.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct OracleCompareReport {
    /// Workspace facade version (`arborsum::VERSION`).
    pub arborsum_version: String,
    /// Runtime hardware, toolchain, and Git provenance manifest.
    #[serde(default)]
    pub environment: RunEnvironment,
    /// Preset scale slug.
    pub scale: String,
    /// PRNG seed used for dataset generation and tree builders.
    pub seed: u64,
    /// Thread count configured for oracle execution.
    pub threads: usize,
    /// Number of boosting iterations.
    pub n_estimators: u32,
    /// Boosting learning rate (`eta`).
    pub learning_rate: f64,
    /// Maximum leaves per tree for leaf-wise / `lossguide` growth.
    pub num_leaves: u32,
    /// Maximum histogram bins per feature.
    pub max_bin: u16,
    /// Optional explicit tree depth cap (`None` = unconstrained for leaf-wise).
    pub max_depth: Option<u32>,
    /// LightGBM `min_data_in_leaf` (`1` matches XGBoost's hessian-only eligibility).
    pub min_data_in_leaf: u32,
    /// Minimum child hessian sum (`min_sum_hessian_in_leaf` / `min_child_weight`).
    pub min_child_weight: f64,
    /// L2 leaf weight regularization (`lambda_l2` / `reg_lambda`).
    pub reg_lambda: f64,
    /// L1 leaf weight regularization (`lambda_l1` / `reg_alpha`).
    pub reg_alpha: f64,
    /// Minimum split loss reduction (`min_gain_to_split` / `min_split_loss`).
    pub min_split_gain: f64,
    /// Whether LightGBM `deterministic=true` was passed.
    pub deterministic: bool,
    /// Optional CPU affinity list wrapped via `taskset -c`.
    pub pin_cpus: Option<String>,
    /// Whether `--perf-stat` was requested.
    pub perf_stat_requested: bool,
    /// Result of preflight `perf stat` probing when `--perf-stat` was requested.
    pub perf_availability: Option<PerfAvailability>,
    /// Resolved LightGBM executable path, if found.
    pub lightgbm_binary: Option<String>,
    /// Resolved `xgb_oracle` executable path, if found.
    pub xgboost_binary: Option<String>,
    /// Per-workload comparison reports.
    pub workloads: Vec<WorkloadOracleReport>,
}

/// Validated configuration for `run_oracle_compare`.
#[derive(Clone, Debug, PartialEq)]
pub struct OracleCompareConfig {
    /// Workloads to evaluate in order.
    pub workloads: Vec<WorkloadKind>,
    /// Dataset scale tier.
    pub scale: WorkloadScale,
    /// Deterministic seed for synthetic data and oracle runs.
    pub seed: u64,
    /// Thread count passed to LightGBM and `xgb_oracle`.
    pub threads: usize,
    /// Number of boosting rounds.
    pub n_estimators: u32,
    /// Learning rate (`eta`).
    pub learning_rate: f64,
    /// Maximum leaves per tree (`num_leaves` / `max_leaves`).
    pub num_leaves: u32,
    /// Maximum histogram bins (`max_bin`).
    pub max_bin: u16,
    /// Optional tree depth cap (`None` -> LightGBM `-1`, XGBoost `lossguide` `0`).
    pub max_depth: Option<u32>,
    /// LightGBM `min_data_in_leaf` (default `1` for XGBoost split-eligibility parity).
    pub min_data_in_leaf: u32,
    /// Minimum child hessian sum (`min_sum_hessian_in_leaf` / `min_child_weight`).
    pub min_child_weight: f64,
    /// L2 regularization (`lambda_l2` / `reg_lambda`).
    pub reg_lambda: f64,
    /// L1 regularization (`lambda_l1` / `reg_alpha`).
    pub reg_alpha: f64,
    /// Minimum split gain (`min_gain_to_split` / `min_split_loss`).
    pub min_split_gain: f64,
    /// Pass `deterministic=true` to LightGBM.
    pub deterministic: bool,
    /// Fraction of rows assigned to the training split (`(0.0, 1.0)`).
    pub train_fraction: f64,
    /// Also evaluate `xgb_oracle` with `--grow-policy depthwise`.
    pub include_xgb_depthwise: bool,
    /// Optional CPU list passed to `taskset -c <LIST>` outside `perf stat`.
    pub pin_cpus: Option<String>,
    /// Optional persistent working directory for CSVs, models, and prediction files.
    pub work_dir: Option<PathBuf>,
    /// Explicit LightGBM binary path override (`--lightgbm-bin`).
    pub lightgbm_bin: Option<PathBuf>,
    /// Explicit `xgb_oracle` binary path override (`--xgboost-bin`).
    pub xgboost_bin: Option<PathBuf>,
    /// Collect Linux `perf stat -x, --no-scale` counters during training.
    pub perf_stat: bool,
    /// Fail immediately with an explicit error if either oracle binary is missing.
    pub require_oracles: bool,
}

impl Default for OracleCompareConfig {
    fn default() -> Self {
        Self {
            workloads: WorkloadKind::ALL.to_vec(),
            scale: WorkloadScale::Smoke,
            seed: 42,
            threads: 4,
            n_estimators: 50,
            learning_rate: 0.1,
            num_leaves: 31,
            max_bin: 255,
            max_depth: None,
            min_data_in_leaf: 1,
            min_child_weight: 1.0,
            reg_lambda: 1.0,
            reg_alpha: 0.0,
            min_split_gain: 0.0,
            deterministic: true,
            train_fraction: 0.8,
            include_xgb_depthwise: false,
            pin_cpus: None,
            work_dir: None,
            lightgbm_bin: None,
            xgboost_bin: None,
            perf_stat: false,
            require_oracles: false,
        }
    }
}

impl OracleCompareConfig {
    /// Strictly validates all benchmark hyperparameters without silent clamping.
    pub fn validate(&self) -> Result<()> {
        if self.workloads.is_empty() {
            return Err(ArborError::InvalidConfig {
                field: "workloads",
                reason: "at least one workload must be selected".to_string(),
            });
        }
        if self.threads == 0 {
            return Err(ArborError::InvalidConfig {
                field: "threads",
                reason: "must be >= 1, got 0".to_string(),
            });
        }
        if self.n_estimators == 0 {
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
        if self.num_leaves < 2 {
            return Err(ArborError::InvalidConfig {
                field: "num_leaves",
                reason: format!("must be >= 2, got {}", self.num_leaves),
            });
        }
        if self.max_bin < 2 {
            return Err(ArborError::InvalidConfig {
                field: "max_bin",
                reason: format!("must be >= 2, got {}", self.max_bin),
            });
        }
        if self.max_depth == Some(0) {
            return Err(ArborError::InvalidConfig {
                field: "max_depth",
                reason: "must be >= 1 when specified, got 0".to_string(),
            });
        }
        if self.min_data_in_leaf == 0 {
            return Err(ArborError::InvalidConfig {
                field: "min_data_in_leaf",
                reason: "must be >= 1, got 0".to_string(),
            });
        }
        if !self.min_child_weight.is_finite() || self.min_child_weight < 0.0 {
            return Err(ArborError::InvalidConfig {
                field: "min_child_weight",
                reason: format!("must be finite and >= 0.0, got {}", self.min_child_weight),
            });
        }
        if !self.reg_lambda.is_finite() || self.reg_lambda < 0.0 {
            return Err(ArborError::InvalidConfig {
                field: "reg_lambda",
                reason: format!("must be finite and >= 0.0, got {}", self.reg_lambda),
            });
        }
        if !self.reg_alpha.is_finite() || self.reg_alpha < 0.0 {
            return Err(ArborError::InvalidConfig {
                field: "reg_alpha",
                reason: format!("must be finite and >= 0.0, got {}", self.reg_alpha),
            });
        }
        if !self.min_split_gain.is_finite() || self.min_split_gain < 0.0 {
            return Err(ArborError::InvalidConfig {
                field: "min_split_gain",
                reason: format!("must be finite and >= 0.0, got {}", self.min_split_gain),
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
        Ok(())
    }
}

/// Returns the sorted zero-based feature indices of all categorical columns.
pub fn categorical_feature_indices(feature_kinds: &[FeatureKind]) -> Vec<usize> {
    feature_kinds
        .iter()
        .enumerate()
        .filter_map(|(idx, kind)| matches!(kind, FeatureKind::Categorical { .. }).then_some(idx))
        .collect()
}

/// Deterministic, side-effect-free binary resolution helper accepting explicit environment inputs.
pub fn resolve_oracle_binary_with(
    cli_override: Option<&Path>,
    env_val: Option<&std::ffi::OsStr>,
    path_env: Option<&std::ffi::OsStr>,
    env_var_name: &str,
    default_exe_name: &str,
) -> Result<Option<ResolvedBinary>> {
    if let Some(path) = cli_override {
        if is_executable_file(path) {
            return Ok(Some(ResolvedBinary {
                path: path.to_path_buf(),
                source: OracleDiscoverySource::CliFlag,
            }));
        }
        return Err(ArborError::InvalidConfig {
            field: "oracle_bin",
            reason: format!(
                "specified binary '{}' does not exist or is not executable",
                path.display()
            ),
        });
    }

    if let Some(raw_env) = env_val
        && !raw_env.is_empty()
    {
        let path = PathBuf::from(raw_env);
        if is_executable_file(&path) {
            return Ok(Some(ResolvedBinary {
                path,
                source: OracleDiscoverySource::EnvVar,
            }));
        }
        return Err(ArborError::InvalidConfig {
            field: "oracle_bin",
            reason: format!(
                "environment variable {env_var_name}='{}' does not point to an executable file",
                path.display()
            ),
        });
    }

    if let Some(paths) = path_env {
        for dir in std::env::split_paths(paths) {
            let candidate = dir.join(default_exe_name);
            if is_executable_file(&candidate) {
                return Ok(Some(ResolvedBinary {
                    path: candidate,
                    source: OracleDiscoverySource::PathLookup,
                }));
            }
        }
    }

    Ok(None)
}

/// Runs the aligned LightGBM and XGBoost differential benchmark suite.
pub fn run_oracle_compare(cfg: &OracleCompareConfig) -> Result<OracleCompareReport> {
    let lgb_env = std::env::var_os(ENV_LIGHTGBM_BIN);
    let xgb_env = std::env::var_os(ENV_XGBOOST_BIN);
    let path_env = std::env::var_os("PATH");
    run_oracle_compare_with_env(
        cfg,
        lgb_env.as_deref(),
        xgb_env.as_deref(),
        path_env.as_deref(),
    )
}

/// Runs the differential benchmark suite with explicit environment values for deterministic tests.
pub fn run_oracle_compare_with_env(
    cfg: &OracleCompareConfig,
    lgb_env: Option<&std::ffi::OsStr>,
    xgb_env: Option<&std::ffi::OsStr>,
    path_env: Option<&std::ffi::OsStr>,
) -> Result<OracleCompareReport> {
    cfg.validate()?;

    let lgb_bin = resolve_oracle_binary_with(
        cfg.lightgbm_bin.as_deref(),
        lgb_env,
        path_env,
        ENV_LIGHTGBM_BIN,
        DEFAULT_LIGHTGBM_EXE,
    )?;
    let xgb_bin = resolve_oracle_binary_with(
        cfg.xgboost_bin.as_deref(),
        xgb_env,
        path_env,
        ENV_XGBOOST_BIN,
        DEFAULT_XGBOOST_EXE,
    )?;

    if cfg.require_oracles {
        let mut missing = Vec::new();
        if lgb_bin.is_none() {
            missing.push(format!(
                "LightGBM (--lightgbm-bin / {ENV_LIGHTGBM_BIN} / '{DEFAULT_LIGHTGBM_EXE}' on PATH)"
            ));
        }
        if xgb_bin.is_none() {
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

    let perf_availability = cfg.perf_stat.then(probe_perf_availability);
    let perf_active = matches!(perf_availability, Some(PerfAvailability::Available { .. }));

    let work_guard = WorkDirHandle::prepare(cfg.work_dir.as_deref())?;
    let mut workload_reports = Vec::with_capacity(cfg.workloads.len());

    for &kind in &cfg.workloads {
        let report = run_single_workload(
            kind,
            cfg,
            lgb_bin.as_ref(),
            xgb_bin.as_ref(),
            perf_active,
            work_guard.path(),
        )?;
        workload_reports.push(report);
    }

    Ok(OracleCompareReport {
        arborsum_version: arborsum::VERSION.to_string(),
        environment: RunEnvironment::detect_default(),
        scale: scale_slug(cfg.scale).to_string(),
        seed: cfg.seed,
        threads: cfg.threads,
        n_estimators: cfg.n_estimators,
        learning_rate: cfg.learning_rate,
        num_leaves: cfg.num_leaves,
        max_bin: cfg.max_bin,
        max_depth: cfg.max_depth,
        min_data_in_leaf: cfg.min_data_in_leaf,
        min_child_weight: cfg.min_child_weight,
        reg_lambda: cfg.reg_lambda,
        reg_alpha: cfg.reg_alpha,
        min_split_gain: cfg.min_split_gain,
        deterministic: cfg.deterministic,
        pin_cpus: cfg.pin_cpus.clone(),
        perf_stat_requested: cfg.perf_stat,
        perf_availability,
        lightgbm_binary: lgb_bin.map(|b| b.path.display().to_string()),
        xgboost_binary: xgb_bin.map(|b| b.path.display().to_string()),
        workloads: workload_reports,
    })
}

/// Stable string slug for a [`WorkloadScale`].
pub const fn scale_slug(scale: WorkloadScale) -> &'static str {
    match scale {
        WorkloadScale::Smoke => "smoke",
        WorkloadScale::Standard => "standard",
        WorkloadScale::Full => "full",
    }
}

fn run_single_workload(
    kind: WorkloadKind,
    cfg: &OracleCompareConfig,
    lgb_bin: Option<&ResolvedBinary>,
    xgb_bin: Option<&ResolvedBinary>,
    perf_active: bool,
    root_work_dir: &Path,
) -> Result<WorkloadOracleReport> {
    let spec = SyntheticSpec::for_workload(kind, cfg.scale, cfg.seed);
    let t_gen = Instant::now();
    let dataset = spec.generate()?;
    let generate_ms = t_gen.elapsed().as_secs_f64() * 1000.0;
    let checksum = dataset.checksum_u64();

    let train_rows = ((dataset.n_rows as f64) * cfg.train_fraction)
        .round()
        .clamp(1.0, (dataset.n_rows - 1) as f64) as usize;
    let (train_ds, test_ds) = dataset.split_train_test(train_rows)?;
    let cat_cols = categorical_feature_indices(&dataset.feature_kinds);

    let wl_dir = root_work_dir.join(kind.slug());
    std::fs::create_dir_all(&wl_dir).map_err(|err| ArborError::Io {
        context: "run_single_workload",
        message: format!(
            "failed creating workload directory '{}': {err}",
            wl_dir.display()
        ),
    })?;

    let train_csv = wl_dir.join("train.csv");
    let test_csv = wl_dir.join("test.csv");
    let t_csv = Instant::now();
    let _ = write_dataset_csv_file(&train_ds, &train_csv)?;
    let _ = write_dataset_csv_file(&test_ds, &test_csv)?;
    let csv_write_ms = t_csv.elapsed().as_secs_f64() * 1000.0;

    let mut runs = Vec::new();
    let mut predictions_by_engine: BTreeMap<OracleEngine, Vec<f64>> = BTreeMap::new();

    // 1. LightGBM col-wise and row-wise
    for (engine, col_wise) in [
        (OracleEngine::LightgbmCol, true),
        (OracleEngine::LightgbmRow, false),
    ] {
        match lgb_bin {
            Some(bin) => {
                let (metrics, preds) = run_lightgbm_engine(
                    &bin.path,
                    col_wise,
                    &train_ds,
                    &test_ds,
                    &cat_cols,
                    &train_csv,
                    &test_csv,
                    &wl_dir,
                    cfg,
                    perf_active,
                )?;
                predictions_by_engine.insert(engine, preds);
                runs.push(OracleEngineReport {
                    engine,
                    outcome: OracleRunStatus::Completed(Box::new(metrics)),
                });
            }
            None => {
                runs.push(OracleEngineReport {
                    engine,
                    outcome: OracleRunStatus::Skipped {
                        reason: format!(
                            "{ENV_LIGHTGBM_BIN} not set and '{DEFAULT_LIGHTGBM_EXE}' not found on PATH"
                        ),
                    },
                });
            }
        }
    }

    // 2. XGBoost lossguide (+ optional depthwise)
    let mut xgb_modes = vec![(OracleEngine::XgboostLossguide, "lossguide")];
    if cfg.include_xgb_depthwise {
        xgb_modes.push((OracleEngine::XgboostDepthwise, "depthwise"));
    }

    for (engine, grow_policy) in xgb_modes {
        match xgb_bin {
            Some(bin) => {
                let (metrics, preds) = run_xgb_oracle_engine(
                    &bin.path,
                    grow_policy,
                    &test_ds,
                    &cat_cols,
                    &train_csv,
                    &test_csv,
                    &wl_dir,
                    cfg,
                    perf_active,
                )?;
                predictions_by_engine.insert(engine, preds);
                runs.push(OracleEngineReport {
                    engine,
                    outcome: OracleRunStatus::Completed(Box::new(metrics)),
                });
            }
            None => {
                runs.push(OracleEngineReport {
                    engine,
                    outcome: OracleRunStatus::Skipped {
                        reason: format!(
                            "{ENV_XGBOOST_BIN} not set and '{DEFAULT_XGBOOST_EXE}' not found on PATH"
                        ),
                    },
                });
            }
        }
    }

    // 3. Cross-oracle prediction parity pairs
    let candidate_pairs = [
        (OracleEngine::LightgbmCol, OracleEngine::LightgbmRow),
        (OracleEngine::LightgbmCol, OracleEngine::XgboostLossguide),
        (OracleEngine::LightgbmRow, OracleEngine::XgboostLossguide),
        (
            OracleEngine::XgboostLossguide,
            OracleEngine::XgboostDepthwise,
        ),
    ];
    let mut parity = Vec::new();
    for (lhs_engine, rhs_engine) in candidate_pairs {
        if let (Some(lhs), Some(rhs)) = (
            predictions_by_engine.get(&lhs_engine),
            predictions_by_engine.get(&rhs_engine),
        ) {
            let metrics = compute_parity(lhs, rhs)?;
            parity.push(ParityComparisonReport {
                lhs_engine,
                rhs_engine,
                metrics,
            });
        }
    }

    Ok(WorkloadOracleReport {
        workload: kind.slug().to_string(),
        task: if kind.is_binary() {
            "binary".to_string()
        } else {
            "regression".to_string()
        },
        scale: scale_slug(cfg.scale).to_string(),
        seed: cfg.seed,
        n_rows: dataset.n_rows,
        n_train: train_ds.n_rows,
        n_test: test_ds.n_rows,
        n_cols: dataset.n_cols,
        categorical_cols: cat_cols,
        dataset_checksum_hex: format!("0x{checksum:016x}"),
        generate_ms,
        csv_write_ms,
        runs,
        parity,
    })
}

#[allow(clippy::too_many_arguments)]
fn run_lightgbm_engine(
    lgb_bin: &Path,
    force_col_wise: bool,
    train_ds: &SyntheticDataset,
    test_ds: &SyntheticDataset,
    cat_cols: &[usize],
    train_csv: &Path,
    test_csv: &Path,
    wl_dir: &Path,
    cfg: &OracleCompareConfig,
    perf_active: bool,
) -> Result<(OracleRunMetrics, Vec<f64>)> {
    let tag = if force_col_wise { "lgb_col" } else { "lgb_row" };
    let model_path = wl_dir.join(format!("{tag}_model.txt"));
    let pred_path = wl_dir.join(format!("{tag}_pred.txt"));

    let objective = if train_ds.kind.is_binary() {
        "binary"
    } else {
        "regression"
    };
    let max_depth_str = match cfg.max_depth {
        Some(d) => d.to_string(),
        None => "-1".to_string(),
    };
    let lgb_seed = (cfg.seed & (i32::MAX as u64)) as i32;
    let bin_sample_cnt = train_ds.n_rows.max(200_000);

    let mut train_args = vec![
        "task=train".to_string(),
        "boosting_type=gbdt".to_string(),
        "device_type=cpu".to_string(),
        format!("data={}", train_csv.display()),
        "header=false".to_string(),
        "label_column=0".to_string(),
        "precise_float_parser=true".to_string(),
        format!("objective={objective}"),
        format!("num_iterations={}", cfg.n_estimators),
        format!("learning_rate={}", cfg.learning_rate),
        format!("max_bin={}", cfg.max_bin),
        "min_data_in_bin=1".to_string(),
        format!("bin_construct_sample_cnt={bin_sample_cnt}"),
        "feature_pre_filter=false".to_string(),
        format!("num_leaves={}", cfg.num_leaves),
        format!("max_depth={max_depth_str}"),
        format!("min_data_in_leaf={}", cfg.min_data_in_leaf),
        format!("min_sum_hessian_in_leaf={}", cfg.min_child_weight),
        format!("lambda_l2={}", cfg.reg_lambda),
        format!("lambda_l1={}", cfg.reg_alpha),
        format!("min_gain_to_split={}", cfg.min_split_gain),
        format!("num_threads={}", cfg.threads),
        format!("seed={lgb_seed}"),
        format!("deterministic={}", cfg.deterministic),
        if force_col_wise {
            "force_col_wise=true".to_string()
        } else {
            "force_row_wise=true".to_string()
        },
        "boost_from_average=true".to_string(),
        format!("output_model={}", model_path.display()),
        "verbosity=1".to_string(),
    ];

    if !cat_cols.is_empty() {
        let joined = join_usize_csv(cat_cols);
        train_args.push(format!("categorical_feature={joined}"));
    }

    let train_opts = CommandRunOptions {
        pin_cpus: cfg.pin_cpus.clone(),
        perf_stat: perf_active,
        measure_rss_via_time: true,
        scratch_dir: Some(wl_dir.to_path_buf()),
    };
    let train_out = run_monitored_command(lgb_bin, &train_args, &train_opts)?;
    if !train_out.status.success() {
        return Err(ArborError::Io {
            context: "run_lightgbm_engine::train",
            message: format!(
                "lightgbm ({tag}) exited with {}:\nstdout: {}\nstderr: {}",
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
        format!("num_threads={}", cfg.threads),
        "verbosity=0".to_string(),
    ];
    let pred_opts = CommandRunOptions {
        pin_cpus: cfg.pin_cpus.clone(),
        perf_stat: false,
        measure_rss_via_time: false,
        scratch_dir: Some(wl_dir.to_path_buf()),
    };
    let pred_out = run_monitored_command(lgb_bin, &pred_args, &pred_opts)?;
    if !pred_out.status.success() {
        return Err(ArborError::Io {
            context: "run_lightgbm_engine::predict",
            message: format!(
                "lightgbm ({tag} predict) exited with {}:\nstdout: {}\nstderr: {}",
                pred_out.status,
                truncate_diagnostic(&pred_out.stdout),
                truncate_diagnostic(&pred_out.stderr),
            ),
        });
    }

    let preds = read_predictions_file(&pred_path, test_ds.n_rows, 1, true)?;
    let eval = evaluate_predictions(test_ds, &preds)?;

    Ok((
        OracleRunMetrics {
            train_wall_ms: train_out.wall_ms,
            predict_wall_ms: pred_out.wall_ms,
            total_wall_ms: train_out.wall_ms + pred_out.wall_ms,
            peak_rss_kb: train_out.peak_rss_kb,
            eval,
            xgb_phases: None,
            perf_stat: train_out.perf,
        },
        preds,
    ))
}

#[allow(clippy::too_many_arguments)]
fn run_xgb_oracle_engine(
    xgb_bin: &Path,
    grow_policy: &str,
    test_ds: &SyntheticDataset,
    cat_cols: &[usize],
    train_csv: &Path,
    test_csv: &Path,
    wl_dir: &Path,
    cfg: &OracleCompareConfig,
    perf_active: bool,
) -> Result<(OracleRunMetrics, Vec<f64>)> {
    let tag = format!("xgb_{grow_policy}");
    let pred_path = wl_dir.join(format!("{tag}_pred.txt"));
    let metrics_path = wl_dir.join(format!("{tag}_metrics.json"));

    let objective = if test_ds.kind.is_binary() {
        "binary:logistic"
    } else {
        "reg:squarederror"
    };
    let (max_leaves, max_depth) = if grow_policy == "depthwise" {
        (0u32, cfg.max_depth.unwrap_or(6))
    } else {
        (cfg.num_leaves, cfg.max_depth.unwrap_or(0))
    };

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
        objective.to_string(),
        "--n-estimators".to_string(),
        cfg.n_estimators.to_string(),
        "--learning-rate".to_string(),
        cfg.learning_rate.to_string(),
        "--max-bin".to_string(),
        cfg.max_bin.to_string(),
        "--grow-policy".to_string(),
        grow_policy.to_string(),
        "--max-leaves".to_string(),
        max_leaves.to_string(),
        "--max-depth".to_string(),
        max_depth.to_string(),
        "--min-child-weight".to_string(),
        cfg.min_child_weight.to_string(),
        "--reg-lambda".to_string(),
        cfg.reg_lambda.to_string(),
        "--reg-alpha".to_string(),
        cfg.reg_alpha.to_string(),
        "--min-split-loss".to_string(),
        cfg.min_split_gain.to_string(),
        "--nthread".to_string(),
        cfg.threads.to_string(),
        "--seed".to_string(),
        (cfg.seed & (i64::MAX as u64)).to_string(),
        "--raw-margin".to_string(),
        "0".to_string(),
    ];

    if !cat_cols.is_empty() {
        args.push("--cat-cols".to_string());
        args.push(join_usize_csv(cat_cols));
    }

    let opts = CommandRunOptions {
        pin_cpus: cfg.pin_cpus.clone(),
        perf_stat: perf_active,
        measure_rss_via_time: false,
        scratch_dir: Some(wl_dir.to_path_buf()),
    };
    let out = run_monitored_command(xgb_bin, &args, &opts)?;
    if !out.status.success() {
        return Err(ArborError::Io {
            context: "run_xgb_oracle_engine",
            message: format!(
                "xgb_oracle ({grow_policy}) exited with {}:\nstdout: {}\nstderr: {}",
                out.status,
                truncate_diagnostic(&out.stdout),
                truncate_diagnostic(&out.stderr),
            ),
        });
    }

    let preds = read_predictions_file(&pred_path, test_ds.n_rows, 1, true)?;
    let eval = evaluate_predictions(test_ds, &preds)?;

    let metrics_text = std::fs::read_to_string(&metrics_path).map_err(|err| ArborError::Io {
        context: "run_xgb_oracle_engine::metrics_json",
        message: format!("failed to read '{}': {err}", metrics_path.display()),
    })?;
    let phases: XgbPhaseMetrics =
        serde_json::from_str(&metrics_text).map_err(|err| ArborError::InvalidData {
            context: "run_xgb_oracle_engine::metrics_json",
            reason: format!("malformed xgb_oracle metrics JSON: {err}"),
        })?;

    let peak_rss_kb = u64::try_from(phases.peak_rss_kb).ok();

    Ok((
        OracleRunMetrics {
            train_wall_ms: phases.train_wall_ms,
            predict_wall_ms: phases.predict_wall_ms,
            total_wall_ms: out.wall_ms,
            peak_rss_kb,
            eval,
            xgb_phases: Some(phases),
            perf_stat: out.perf,
        },
        preds,
    ))
}

fn evaluate_predictions(test_ds: &SyntheticDataset, preds: &[f64]) -> Result<GroundTruthEval> {
    if test_ds.kind.is_binary() {
        Ok(GroundTruthEval::Binary(eval_binary_metrics(
            &test_ds.targets,
            preds,
        )?))
    } else {
        Ok(GroundTruthEval::Regression(eval_regression_metrics(
            &test_ds.targets,
            preds,
        )?))
    }
}

fn join_usize_csv(values: &[usize]) -> String {
    let mut out = String::new();
    for (idx, v) in values.iter().enumerate() {
        if idx > 0 {
            out.push(',');
        }
        use std::fmt::Write as _;
        let _ = write!(&mut out, "{v}");
    }
    out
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

fn is_executable_file(path: &Path) -> bool {
    let Ok(meta) = std::fs::metadata(path) else {
        return false;
    };
    if !meta.is_file() {
        return false;
    }
    #[cfg(unix)]
    {
        use std::os::unix::fs::PermissionsExt;
        (meta.permissions().mode() & 0o111) != 0
    }
    #[cfg(not(unix))]
    {
        true
    }
}

struct WorkDirHandle {
    path: PathBuf,
    cleanup_on_drop: bool,
}

impl WorkDirHandle {
    fn prepare(user_dir: Option<&Path>) -> Result<Self> {
        if let Some(dir) = user_dir {
            std::fs::create_dir_all(dir).map_err(|err| ArborError::Io {
                context: "WorkDirHandle::prepare",
                message: format!("failed creating work-dir '{}': {err}", dir.display()),
            })?;
            return Ok(Self {
                path: dir.to_path_buf(),
                cleanup_on_drop: false,
            });
        }

        let pid = std::process::id();
        let nonce = WORKDIR_NONCE.fetch_add(1, Ordering::Relaxed);
        let dir = std::env::temp_dir().join(format!("arborsum-bench-{pid}-{nonce}"));
        std::fs::create_dir_all(&dir).map_err(|err| ArborError::Io {
            context: "WorkDirHandle::prepare",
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

impl Drop for WorkDirHandle {
    fn drop(&mut self) {
        if self.cleanup_on_drop {
            let _ = std::fs::remove_dir_all(&self.path);
        }
    }
}
