//! Milestone M7 benchmarks for `arborsum-forest` (CART, Random Forest, ExtraTrees,
//! Isolation Forest), `arborsum-shap` (`O(TLD^2)` Path-Dependent vs `O(TLD)` Gauss-Legendre
//! Linear TreeSHAP depth scaling), and universal cross-model `&TreeEnsemble` explainability.
//!
//! `m7_bench` is implemented entirely in safe Rust (`#![forbid(unsafe_code)]`) with zero
//! non-test `.unwrap()`/`.expect()`/`panic!()` calls and exposes three reproducible benchmark
//! suites via `arborsum-bench bench-m7`:
//!
//! 1. **Forest (`forest`)**:
//!    - Evaluates CART, Random Forest (with exact OOB), ExtraTrees, and Isolation Forest across
//!      `dense-regression`, `dense-binary`, `categorical-rich`, `multiclass-k4`, and
//!      `isolation-outliers`, reporting `1T` & `NT` fit latency (`ms`, `trees/s`), batch inference
//!      throughput (`Mrows/s`), scaling speedup, OOB vs held-out parity, Isolation Forest ROC-AUC,
//!      strict `0`-ULP `1T == NT` verification, and optional `--perf-stat` hardware counters.
//! 2. **SHAP Scaling (`shap-scaling`)**:
//!    - Sweeps depth-controlled ensembles across `D in {4, 6, 8, 12, 16}` comparing `O(TLD^2)`
//!      Path-Dependent TreeSHAP against `O(TLD)` Gauss-Legendre Linear TreeSHAP (`us/row`,
//!      `rows/s`, speedup ratio, `1T -> NT` scaling), enforcing Efficiency `< 1e-11`, Linear vs
//!      Path-Dependent parity `< 1e-10`, `0`-ULP `1T == NT` determinism, and optional `--perf-stat`.
//! 3. **Cross-Model Explainability (`cross-model`)**:
//!    - Audits universal `&TreeEnsemble` TreeSHAP across GBDT (`L2`, `BinaryLogLoss`,
//!      `MulticlassSoftmax K=4`, `CategoricalRich`), Random Forest (Regressor & `K=4` Classifier
//!      with `sum_c phi_{j,c} == 0`), ExtraTrees, Isolation Forest (`E[h(x)]`), and imported
//!      LightGBM `.txt` / XGBoost `.json` (`InterventionalTreeShapExplainer` and
//!      `TreeShapExplainer::from_background_cover`) models.

#![forbid(unsafe_code)]

use std::fmt::Write as _;
use std::hint::black_box;
use std::time::Instant;

use arborsum::prelude::*;
use arborsum_core::{
    CpuTopology, DEFAULT_SPIN_ITERS, LEAF_NODE_INDEX, SyntheticDataset, SyntheticSpec, TreeNode,
    TreeNodeStat, WorkloadKind, WorkloadScale, Xoshiro256PlusPlus, is_avx2_available,
};
use serde::{Deserialize, Serialize};

use crate::m1_bench::TopologySummary;
use crate::parity::eval_regression_metrics;
use crate::perf::{
    CommandRunOptions, PerfAvailability, PerfStatSummary, probe_perf_availability,
    run_monitored_command, validate_cpu_list,
};

/// Maximum allowed Efficiency (Local Accuracy) residual `|sum(phi_j) + phi_0 - f_raw(x)|`.
pub const M7_EFFICIENCY_TOL: f64 = 1e-11;

/// Maximum allowed absolute difference between Gauss-Legendre Linear and Path-Dependent TreeSHAP.
pub const M7_LINEAR_PD_PARITY_TOL: f64 = 1e-10;

/// Canonical tree depths swept by Suite 2 (`shap-scaling`).
pub const M7_SHAP_DEPTHS: [u32; 5] = [4, 6, 8, 12, 16];

// ============================================================================
// Public Configuration & Suite Enums
// ============================================================================

/// Benchmark suite selector for `arborsum-bench bench-m7`.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "kebab-case")]
pub enum M7Suite {
    /// Run all three Milestone M7 suites (`forest`, `shap-scaling`, `cross-model`).
    #[default]
    All,
    /// Run only Suite 1 (`arborsum-forest` throughput, OOB parity, ROC-AUC, and scaling).
    Forest,
    /// Run only Suite 2 (`O(TLD^2)` Path-Dependent vs `O(TLD)` Linear TreeSHAP depth scaling).
    ShapScaling,
    /// Run only Suite 3 (universal `&TreeEnsemble` explainability audit across all model families).
    CrossModel,
}

impl M7Suite {
    /// Canonical kebab-case CLI/report identifier.
    #[must_use]
    pub const fn slug(self) -> &'static str {
        match self {
            Self::All => "all",
            Self::Forest => "forest",
            Self::ShapScaling => "shap-scaling",
            Self::CrossModel => "cross-model",
        }
    }

    #[inline]
    const fn includes_forest(self) -> bool {
        matches!(self, Self::All | Self::Forest)
    }

    #[inline]
    const fn includes_shap_scaling(self) -> bool {
        matches!(self, Self::All | Self::ShapScaling)
    }

    #[inline]
    const fn includes_cross_model(self) -> bool {
        matches!(self, Self::All | Self::CrossModel)
    }
}

/// Dataset scale tier for `arborsum-bench bench-m7`.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "kebab-case")]
pub enum M7Scale {
    /// Fast smoke scale for CI and quick verification.
    Smoke,
    /// Medium scale for iterative benchmarking and parity verification.
    #[default]
    Standard,
    /// Full scale for multi-core CPU throughput and hardware-counter profiling.
    Full,
}

impl M7Scale {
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

impl From<WorkloadScale> for M7Scale {
    fn from(value: WorkloadScale) -> Self {
        match value {
            WorkloadScale::Smoke => Self::Smoke,
            WorkloadScale::Standard => Self::Standard,
            WorkloadScale::Full => Self::Full,
        }
    }
}

impl From<M7Scale> for WorkloadScale {
    fn from(value: M7Scale) -> Self {
        match value {
            M7Scale::Smoke => Self::Smoke,
            M7Scale::Standard => Self::Standard,
            M7Scale::Full => Self::Full,
        }
    }
}

/// Validated configuration for [`run_m7_bench`] and `arborsum-bench bench-m7`.
#[derive(Clone, Debug, PartialEq)]
pub struct M7BenchConfig {
    /// Selected benchmark suite (`all`, `forest`, `shap-scaling`, `cross-model`).
    pub suite: M7Suite,
    /// Dataset scale tier (`--smoke` overrides this to [`M7Scale::Smoke`]).
    pub scale: M7Scale,
    /// Explicit thread count (`None` auto-detects L3-coherent cores via [`CpuTopology::detect`]).
    pub threads: Option<usize>,
    /// Timed repeat count (`None` resolves to `1` smoke, `3` standard, `5` full; `Some(0)` rejected).
    pub repeats: Option<usize>,
    /// Busy-wait spin iterations before OS parking inside [`ThreadPool`].
    pub spin_iters: u32,
    /// Master deterministic PRNG seed.
    pub seed: u64,
    /// Fast smoke override (`true` forces [`M7Scale::Smoke`]).
    pub smoke: bool,
    /// Collect Linux `perf stat -x, --no-scale` hardware counters via isolated worker runs.
    pub perf_stat: bool,
    /// Optional CPU affinity list passed to `taskset -c <LIST>` outside `perf stat`.
    pub pin_cpus: Option<String>,
    /// Fraction of rows assigned to the training split (`(0.0, 1.0)`, default `0.8`).
    pub train_fraction: f64,
}

impl Default for M7BenchConfig {
    fn default() -> Self {
        Self {
            suite: M7Suite::All,
            scale: M7Scale::Standard,
            threads: None,
            repeats: None,
            spin_iters: DEFAULT_SPIN_ITERS,
            seed: 42,
            smoke: false,
            perf_stat: false,
            pin_cpus: None,
            train_fraction: 0.8,
        }
    }
}

impl M7BenchConfig {
    /// Returns the effective scale tier (`Smoke` whenever `self.smoke` is set).
    #[must_use]
    pub const fn effective_scale(&self) -> M7Scale {
        if self.smoke {
            M7Scale::Smoke
        } else {
            self.scale
        }
    }

    /// Returns `true` when running at [`M7Scale::Smoke`].
    #[must_use]
    pub const fn is_smoke(&self) -> bool {
        matches!(self.effective_scale(), M7Scale::Smoke)
    }

    /// Returns the resolved measurement repeat count (`1` smoke, `3` standard, `5` full).
    #[must_use]
    pub const fn effective_repeats(&self) -> usize {
        match self.repeats {
            Some(r) => r,
            None => match self.effective_scale() {
                M7Scale::Smoke => 1,
                M7Scale::Standard => 3,
                M7Scale::Full => 5,
            },
        }
    }

    /// Strictly validates all CLI flags and hyperparameters without silent clamping,
    /// returning the resolved thread count.
    pub fn validate(&self, topology: &CpuTopology) -> arborsum::Result<usize> {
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
// Structured Report Types (JSON + GFM Markdown)
// ============================================================================

/// Suite 1 (`forest`) benchmark entry for one `(workload, model)` pair.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct M7ForestBenchEntry {
    /// Workload identifier (`"dense-regression"`, `"dense-binary"`, `"categorical-rich"`,
    /// `"multiclass-k4"`, `"isolation-outliers"`).
    pub workload: String,
    /// Model family (`"cart"`, `"random-forest"`, `"extra-trees"`, `"isolation-forest"`).
    pub model: String,
    /// Training row count.
    pub n_train: usize,
    /// Evaluation / test row count.
    pub n_test: usize,
    /// Feature column count.
    pub n_cols: usize,
    /// Fitted logical tree count.
    pub num_trees: usize,
    /// 1-thread median fit wall time in milliseconds.
    pub fit_1t_ms: f64,
    /// N-thread median fit wall time in milliseconds.
    pub fit_nt_ms: f64,
    /// Parallel fit speedup (`fit_1t_ms / fit_nt_ms`).
    pub fit_scaling_speedup: f64,
    /// N-thread fit throughput in trees per second.
    pub trees_per_sec_nt: f64,
    /// 1-thread batch inference throughput in million rows per second.
    pub predict_1t_mrows_per_sec: f64,
    /// N-thread batch inference throughput in million rows per second.
    pub predict_nt_mrows_per_sec: f64,
    /// Held-out quality metric name (`"r2"`, `"accuracy"`, or `"roc_auc"`).
    pub metric_name: String,
    /// Held-out quality metric value.
    pub test_metric: f64,
    /// Optional exact Out-of-Bag score (`R^2` or accuracy).
    #[serde(skip_serializing_if = "Option::is_none")]
    pub oob_metric: Option<f64>,
    /// Optional `|oob_metric - test_metric|` parity difference.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub oob_test_abs_diff: Option<f64>,
    /// Strict `0`-ULP `1T == NT` determinism verification across predictions, OOB, and MDI.
    pub zero_ulp_1t_vs_nt: bool,
    /// For multiclass classifiers, strict `0`-ULP `predict_proba == ensemble()` verification.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub proba_ensemble_zero_ulp: Option<bool>,
    /// Optional hardware counter summary collected on the N-thread fit path.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub perf_stat: Option<PerfStatSummary>,
}

/// Suite 2 (`shap-scaling`) benchmark entry for one depth `D in {4, 6, 8, 12, 16}`.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct M7ShapScalingEntry {
    /// Requested tree depth `D`.
    pub depth: u32,
    /// Observed maximum tree depth across the ensemble (must equal `depth`).
    pub actual_max_depth: u32,
    /// Number of trees in the benchmark ensemble.
    pub num_trees: usize,
    /// Number of leaves per tree.
    pub leaves_per_tree: usize,
    /// Number of feature columns.
    pub n_cols: usize,
    /// Number of rows explained per batch.
    pub n_rows: usize,
    /// 1-thread Gauss-Legendre Linear TreeSHAP latency (`us/row`).
    pub linear_1t_us_per_row: f64,
    /// N-thread Gauss-Legendre Linear TreeSHAP latency (`us/row`).
    pub linear_nt_us_per_row: f64,
    /// N-thread Gauss-Legendre Linear TreeSHAP throughput (`rows/s`).
    pub linear_nt_rows_per_sec: f64,
    /// Parallel scaling speedup for Linear TreeSHAP (`linear_1t / linear_nt`).
    pub linear_scaling_speedup: f64,
    /// 1-thread Path-Dependent TreeSHAP latency (`us/row`).
    pub path_dep_1t_us_per_row: f64,
    /// N-thread Path-Dependent TreeSHAP latency (`us/row`).
    pub path_dep_nt_us_per_row: f64,
    /// N-thread Path-Dependent TreeSHAP throughput (`rows/s`).
    pub path_dep_nt_rows_per_sec: f64,
    /// Algorithmic speedup on 1T (`path_dep_1t / linear_1t`).
    pub linear_vs_path_dep_speedup_1t: f64,
    /// Algorithmic speedup on NT (`path_dep_nt / linear_nt`).
    pub linear_vs_path_dep_speedup_nt: f64,
    /// Maximum absolute difference between Linear and Path-Dependent attributions (`< 1e-10`).
    pub max_abs_diff_linear_vs_pd: f64,
    /// Maximum Efficiency residual for Linear TreeSHAP (`< 1e-11`).
    pub efficiency_max_residual_linear: f64,
    /// Maximum Efficiency residual for Path-Dependent TreeSHAP (`< 1e-11`).
    pub efficiency_max_residual_pd: f64,
    /// Strict `0`-ULP `1T == NT` verification for both Linear and Path-Dependent TreeSHAP.
    pub zero_ulp_1t_vs_nt: bool,
    /// Optional `perf stat` counters collected on the N-thread Linear TreeSHAP worker.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub perf_stat_linear: Option<PerfStatSummary>,
    /// Optional `perf stat` counters collected on the N-thread Path-Dependent TreeSHAP worker.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub perf_stat_path_dep: Option<PerfStatSummary>,
}

/// Suite 3 (`cross-model`) universal `&TreeEnsemble` explainability audit entry.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct M7CrossModelEntry {
    /// Stable audit scenario identifier.
    pub model_id: String,
    /// Model family label (`"gbdt"`, `"random-forest"`, `"extra-trees"`, `"isolation-forest"`,
    /// `"lightgbm-interop"`, `"xgboost-interop"`).
    pub family: String,
    /// Explainer mode (`"tree-shap-linear+pd"`, `"interventional"`, or `"bg-cover-linear+pd"`).
    pub explainer_kind: String,
    /// Number of trees in the underlying `TreeEnsemble`.
    pub num_trees: usize,
    /// Number of raw outputs (`1` or `4`).
    pub num_outputs: usize,
    /// Feature column count.
    pub n_cols: usize,
    /// Number of explained test rows.
    pub n_rows: usize,
    /// N-thread batch explanation latency (`us/row`).
    pub explain_us_per_row: f64,
    /// Maximum Efficiency residual (`< 1e-11`).
    pub efficiency_max_residual: f64,
    /// Maximum Linear vs Path-Dependent attribution difference (`< 1e-10`), when applicable.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub linear_vs_path_dep_max_diff: Option<f64>,
    /// For multiclass probability forests, `max_{r, j} |sum_c phi_{j, c}(x_r)|` (`< 1e-11`).
    #[serde(skip_serializing_if = "Option::is_none")]
    pub multiclass_zero_sum_residual: Option<f64>,
    /// Strict `0`-ULP `1T == NT` bit-exactness verification.
    pub zero_ulp_1t_vs_nt: bool,
    /// Whether all numerical and determinism gates passed.
    pub passed: bool,
}

/// Top-level structured report emitted by `arborsum-bench bench-m7`.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct M7BenchReport {
    /// Workspace facade version (`arborsum::VERSION`).
    pub arborsum_version: String,
    /// Selected suite slug.
    pub suite: String,
    /// Effective scale slug.
    pub scale: String,
    /// Master deterministic PRNG seed.
    pub seed: u64,
    /// User-requested thread count (`None` if auto-detected).
    pub requested_threads: Option<usize>,
    /// Resolved active thread count.
    pub effective_threads: usize,
    /// User-requested repeat count (`None` if scale default).
    pub requested_repeats: Option<usize>,
    /// Resolved timed repeat count.
    pub effective_repeats: usize,
    /// Spin iterations configured on [`ThreadPool`].
    pub spin_iters: u32,
    /// Whether host CPU supports AVX2.
    pub avx2_available: bool,
    /// Whether `--smoke` mode was active.
    pub smoke: bool,
    /// Optional CPU affinity list passed via `taskset -c`.
    pub pin_cpus: Option<String>,
    /// Preflight `perf stat` probe result when `--perf-stat` was requested.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub perf_availability: Option<PerfAvailability>,
    /// Detected host CPU topology.
    pub topology: TopologySummary,
    /// Suite 1 (`forest`) results.
    pub forest: Vec<M7ForestBenchEntry>,
    /// Suite 2 (`shap-scaling`) results.
    pub shap_scaling: Vec<M7ShapScalingEntry>,
    /// Suite 3 (`cross-model`) results.
    pub cross_model: Vec<M7CrossModelEntry>,
}

// ============================================================================
// Top-Level Entrypoints & Perf Worker Dispatch
// ============================================================================

/// Runs the configured Milestone M7 benchmark suites.
pub fn run_m7_bench(config: &M7BenchConfig) -> arborsum::Result<M7BenchReport> {
    let topology = CpuTopology::detect();
    let effective_threads = config.validate(&topology)?;
    let effective_scale = config.effective_scale();
    let effective_repeats = config.effective_repeats();
    let avx2_available = is_avx2_available();

    let perf_availability = config.perf_stat.then(probe_perf_availability);
    let perf_active = matches!(perf_availability, Some(PerfAvailability::Available { .. }));

    let pool_1t = ThreadPool::with_spin_iters(1, config.spin_iters)?;
    let pool_nt = ThreadPool::with_spin_iters(effective_threads, config.spin_iters)?;

    let forest = if config.suite.includes_forest() {
        run_suite1_forest(
            config,
            effective_scale,
            effective_threads,
            effective_repeats,
            perf_active,
            &pool_1t,
            &pool_nt,
        )?
    } else {
        Vec::new()
    };

    let shap_scaling = if config.suite.includes_shap_scaling() {
        run_suite2_shap_scaling(
            config,
            effective_scale,
            effective_threads,
            effective_repeats,
            perf_active,
            &pool_1t,
            &pool_nt,
        )?
    } else {
        Vec::new()
    };

    let cross_model = if config.suite.includes_cross_model() {
        run_suite3_cross_model(
            config,
            effective_scale,
            effective_threads,
            effective_repeats,
            &pool_1t,
            &pool_nt,
        )?
    } else {
        Vec::new()
    };

    Ok(M7BenchReport {
        arborsum_version: arborsum::VERSION.to_string(),
        suite: config.suite.slug().to_string(),
        scale: effective_scale.slug().to_string(),
        seed: config.seed,
        requested_threads: config.threads,
        effective_threads,
        requested_repeats: config.repeats,
        effective_repeats,
        spin_iters: config.spin_iters,
        avx2_available,
        smoke: config.is_smoke(),
        pin_cpus: config.pin_cpus.clone(),
        perf_availability,
        topology: TopologySummary::from_topology(&topology),
        forest,
        shap_scaling,
        cross_model,
    })
}

/// Internal single-target worker entrypoint invoked under outer `taskset -c` +
/// `LC_NUMERIC=C perf stat -x, --no-scale` when `--perf-stat` is enabled on `bench-m7`.
///
/// Supported `worker_spec` formats:
/// - `forest:<workload>:<model>` (e.g. `forest:dense-regression:random-forest`,
///   `forest:multiclass-k4:random-forest`, `forest:isolation-outliers:isolation-forest`)
/// - `shap:<algo>:d<depth>` (e.g. `shap:linear:d16`, `shap:path-dependent:d16`)
pub fn run_m7_perf_worker(config: &M7BenchConfig, worker_spec: &str) -> arborsum::Result<()> {
    let topology = CpuTopology::detect();
    let effective_threads = config.validate(&topology)?;
    let scale = config.effective_scale();
    let repeats = config.effective_repeats();

    let Some((prefix, rest)) = worker_spec.split_once(':') else {
        return Err(ArborError::InvalidConfig {
            field: "perf_worker",
            reason: format!("expected '<kind>:<target>', got '{worker_spec}'"),
        });
    };

    match prefix {
        "forest" => {
            let Some((workload, model)) = rest.split_once(':') else {
                return Err(ArborError::InvalidConfig {
                    field: "perf_worker",
                    reason: format!("expected 'forest:<workload>:<model>', got '{worker_spec}'"),
                });
            };
            run_forest_perf_worker_target(workload, model, config, scale, effective_threads)
        }
        "shap" => {
            let Some((algo_str, depth_str)) = rest.split_once(':') else {
                return Err(ArborError::InvalidConfig {
                    field: "perf_worker",
                    reason: format!("expected 'shap:<algo>:d<depth>', got '{worker_spec}'"),
                });
            };
            let algo = match algo_str {
                "linear" => TreeShapAlgorithm::Linear,
                "path-dependent" => TreeShapAlgorithm::PathDependent,
                other => {
                    return Err(ArborError::InvalidConfig {
                        field: "perf_worker",
                        reason: format!("unknown shap algorithm '{other}' in '{worker_spec}'"),
                    });
                }
            };
            let Some(num_str) = depth_str.strip_prefix('d') else {
                return Err(ArborError::InvalidConfig {
                    field: "perf_worker",
                    reason: format!("expected 'd<depth>', got '{depth_str}' in '{worker_spec}'"),
                });
            };
            let depth: u32 = num_str.parse().map_err(|_| ArborError::InvalidConfig {
                field: "perf_worker",
                reason: format!("invalid depth '{depth_str}' in '{worker_spec}'"),
            })?;
            if !M7_SHAP_DEPTHS.contains(&depth) {
                return Err(ArborError::InvalidConfig {
                    field: "perf_worker",
                    reason: format!(
                        "depth {depth} not in supported M7_SHAP_DEPTHS {M7_SHAP_DEPTHS:?}"
                    ),
                });
            }
            let pool = ThreadPool::with_spin_iters(effective_threads, config.spin_iters)?;
            run_shap_perf_worker_target(algo, depth, scale, config.seed, repeats, &pool)
        }
        other => Err(ArborError::InvalidConfig {
            field: "perf_worker",
            reason: format!("unknown perf-worker kind '{other}' in '{worker_spec}'"),
        }),
    }
}

// ============================================================================
// Suite 1: Forest Throughput, OOB Parity, ROC-AUC, & 1T == NT Scaling
// ============================================================================

const fn forest_supervised_dims(scale: M7Scale) -> (usize, usize, u32, u32) {
    // (n_rows, n_cols, n_trees, max_depth)
    match scale {
        M7Scale::Smoke => (600, 12, 12, 8),
        M7Scale::Standard => (10_000, 24, 50, 12),
        M7Scale::Full => (40_000, 32, 100, 14),
    }
}

const fn forest_multiclass_dims(scale: M7Scale) -> (usize, usize, u32, u32) {
    match scale {
        M7Scale::Smoke => (600, 12, 12, 8),
        M7Scale::Standard => (8_000, 20, 50, 10),
        M7Scale::Full => (24_000, 24, 100, 12),
    }
}

const fn forest_isolation_dims(scale: M7Scale) -> (usize, usize, u32, usize) {
    // (n_rows, n_cols, n_trees, psi)
    match scale {
        M7Scale::Smoke => (600, 12, 32, 128),
        M7Scale::Standard => (20_000, 24, 100, 256),
        M7Scale::Full => (100_000, 32, 200, 256),
    }
}

fn run_suite1_forest(
    config: &M7BenchConfig,
    scale: M7Scale,
    effective_threads: usize,
    repeats: usize,
    perf_active: bool,
    pool_1t: &ThreadPool,
    pool_nt: &ThreadPool,
) -> arborsum::Result<Vec<M7ForestBenchEntry>> {
    let mut entries = Vec::with_capacity(8);
    let (n_rows, n_cols, n_trees, max_depth) = forest_supervised_dims(scale);
    let n_train = split_train_row_count(n_rows, config.train_fraction);

    // 1. DenseRegression: CART, RandomForest (with OOB), ExtraTrees.
    let reg_ds = SyntheticDataset::generate(&SyntheticSpec {
        kind: WorkloadKind::DenseRegression,
        scale: scale.into(),
        n_rows,
        n_cols,
        seed: config.seed ^ 0x7101,
    })?;
    let (reg_tr_ds, reg_te_ds) = reg_ds.split_train_test(n_train)?;
    let reg_tr = RowMajorView::try_new(&reg_tr_ds.features, reg_tr_ds.n_rows, reg_tr_ds.n_cols)?;
    let reg_te = RowMajorView::try_new(&reg_te_ds.features, reg_te_ds.n_rows, reg_te_ds.n_cols)?;

    entries.push(bench_cart_regressor(
        "dense-regression",
        reg_tr,
        &reg_tr_ds.targets,
        reg_te,
        &reg_te_ds.targets,
        max_depth,
        config,
        effective_threads,
        repeats,
        perf_active,
        pool_1t,
        pool_nt,
    )?);
    entries.push(bench_rf_regressor(
        "dense-regression",
        reg_tr,
        &reg_tr_ds.targets,
        reg_te,
        &reg_te_ds.targets,
        n_trees,
        max_depth,
        config,
        effective_threads,
        repeats,
        perf_active,
        pool_1t,
        pool_nt,
    )?);
    entries.push(bench_et_regressor(
        "dense-regression",
        reg_tr,
        &reg_tr_ds.targets,
        reg_te,
        &reg_te_ds.targets,
        n_trees,
        max_depth,
        config,
        effective_threads,
        repeats,
        perf_active,
        pool_1t,
        pool_nt,
    )?);

    // 2. DenseBinary: RandomForest (with OOB) & ExtraTrees.
    let bin_ds = SyntheticDataset::generate(&SyntheticSpec {
        kind: WorkloadKind::DenseBinary,
        scale: scale.into(),
        n_rows,
        n_cols,
        seed: config.seed ^ 0x7102,
    })?;
    let (bin_tr_ds, bin_te_ds) = bin_ds.split_train_test(n_train)?;
    let bin_tr = RowMajorView::try_new(&bin_tr_ds.features, bin_tr_ds.n_rows, bin_tr_ds.n_cols)?;
    let bin_te = RowMajorView::try_new(&bin_te_ds.features, bin_te_ds.n_rows, bin_te_ds.n_cols)?;

    entries.push(bench_rf_classifier(
        "dense-binary",
        bin_tr,
        &bin_tr_ds.targets,
        bin_te,
        &bin_te_ds.targets,
        None,
        n_trees,
        max_depth,
        config,
        effective_threads,
        repeats,
        perf_active,
        pool_1t,
        pool_nt,
    )?);
    entries.push(bench_et_classifier(
        "dense-binary",
        bin_tr,
        &bin_tr_ds.targets,
        bin_te,
        &bin_te_ds.targets,
        None,
        n_trees,
        max_depth,
        config,
        effective_threads,
        repeats,
        perf_active,
        pool_1t,
        pool_nt,
    )?);

    // 3. CategoricalRich: RandomForestClassifier with native Fisher/Breiman categoricals.
    let cat_cols = n_cols.min(16);
    let cat_ds = SyntheticDataset::generate(&SyntheticSpec {
        kind: WorkloadKind::CategoricalRich,
        scale: scale.into(),
        n_rows,
        n_cols: cat_cols,
        seed: config.seed ^ 0x7103,
    })?;
    let (cat_tr_ds, cat_te_ds) = cat_ds.split_train_test(n_train)?;
    let cat_tr = RowMajorView::try_new(&cat_tr_ds.features, cat_tr_ds.n_rows, cat_tr_ds.n_cols)?;
    let cat_te = RowMajorView::try_new(&cat_te_ds.features, cat_te_ds.n_rows, cat_te_ds.n_cols)?;
    entries.push(bench_rf_classifier(
        "categorical-rich",
        cat_tr,
        &cat_tr_ds.targets,
        cat_te,
        &cat_te_ds.targets,
        Some(&cat_ds.feature_kinds),
        n_trees,
        max_depth.min(10),
        config,
        effective_threads,
        repeats,
        perf_active,
        pool_1t,
        pool_nt,
    )?);

    // 4. Multiclass (K = 4): RandomForestClassifier verifying 0-ULP predict_proba == ensemble().
    let (mc_rows, mc_cols, mc_trees, mc_depth) = forest_multiclass_dims(scale);
    let mc_train_rows = split_train_row_count(mc_rows, config.train_fraction);
    let (mc_x, mc_y) = generate_multiclass_blobs(mc_rows, mc_cols, 4, config.seed ^ 0x7104);
    let mc_tr = RowMajorView::try_new(&mc_x[..mc_train_rows * mc_cols], mc_train_rows, mc_cols)?;
    let mc_te = RowMajorView::try_new(
        &mc_x[mc_train_rows * mc_cols..],
        mc_rows - mc_train_rows,
        mc_cols,
    )?;
    entries.push(bench_rf_classifier(
        "multiclass-k4",
        mc_tr,
        &mc_y[..mc_train_rows],
        mc_te,
        &mc_y[mc_train_rows..],
        None,
        mc_trees,
        mc_depth,
        config,
        effective_threads,
        repeats,
        perf_active,
        pool_1t,
        pool_nt,
    )?);

    // 5. IsolationOutliers: IsolationForest continuous anomaly detection + ROC-AUC.
    let (iso_rows, iso_cols, iso_trees, iso_psi) = forest_isolation_dims(scale);
    let (iso_x, iso_labels) = generate_isolation_outliers(iso_rows, iso_cols, config.seed ^ 0x7105);
    let iso_view = RowMajorView::try_new(&iso_x, iso_rows, iso_cols)?;
    entries.push(bench_isolation_forest(
        "isolation-outliers",
        iso_view,
        &iso_labels,
        iso_trees,
        iso_psi,
        config,
        effective_threads,
        repeats,
        perf_active,
        pool_1t,
        pool_nt,
    )?);

    Ok(entries)
}

#[allow(clippy::too_many_arguments)]
fn bench_cart_regressor(
    workload: &str,
    train: RowMajorView<'_, f32>,
    y_train: &[f32],
    test: RowMajorView<'_, f32>,
    y_test: &[f32],
    max_depth: u32,
    config: &M7BenchConfig,
    effective_threads: usize,
    repeats: usize,
    perf_active: bool,
    pool_1t: &ThreadPool,
    pool_nt: &ThreadPool,
) -> arborsum::Result<M7ForestBenchEntry> {
    let cfg_1t = CartConfig::default()
        .with_max_depth(max_depth)
        .with_threads(1)
        .with_seed(config.seed);
    let cfg_nt = cfg_1t.with_threads(effective_threads);

    let (m1, fit_1t_ms) = time_repeated_op(repeats, || {
        CartRegressor::new(cfg_1t)?.fit_row_major_f32(black_box(train), black_box(y_train))
    })?;
    let (mnt, fit_nt_ms) = time_repeated_op(repeats, || {
        CartRegressor::new(cfg_nt)?.fit_row_major_f32(black_box(train), black_box(y_train))
    })?;

    let mut p1 = vec![0.0_f64; test.n_rows()];
    let mut pnt = vec![0.0_f64; test.n_rows()];
    let (_, pred_1t_ms) = time_repeated_op(repeats, || {
        m1.predict_block_into(black_box(test.into()), black_box(&mut p1), pool_1t)?;
        black_box(p1[0]);
        Ok(())
    })?;
    let (_, pred_nt_ms) = time_repeated_op(repeats, || {
        mnt.predict_block_into(black_box(test.into()), black_box(&mut pnt), pool_nt)?;
        black_box(pnt[0]);
        Ok(())
    })?;

    assert_f64_slice_bit_exact("m7::cart::1t_vs_nt_preds", &p1, &pnt)?;
    assert_f64_slice_bit_exact(
        "m7::cart::1t_vs_nt_mdi",
        m1.feature_importances(),
        mnt.feature_importances(),
    )?;

    let test_r2 = eval_regression_metrics(y_test, &pnt)?.r2;
    let perf_stat = if perf_active {
        collect_m7_perf_stat(config, effective_threads, format!("forest:{workload}:cart"))?
    } else {
        None
    };

    Ok(M7ForestBenchEntry {
        workload: workload.to_string(),
        model: "cart".to_string(),
        n_train: train.n_rows(),
        n_test: test.n_rows(),
        n_cols: train.n_cols(),
        num_trees: mnt.num_trees(),
        fit_1t_ms,
        fit_nt_ms,
        fit_scaling_speedup: fit_1t_ms / fit_nt_ms.max(1e-9),
        trees_per_sec_nt: (mnt.num_trees() as f64) / (fit_nt_ms.max(1e-6) * 1e-3),
        predict_1t_mrows_per_sec: (test.n_rows() as f64) / (pred_1t_ms.max(1e-6) * 1e3),
        predict_nt_mrows_per_sec: (test.n_rows() as f64) / (pred_nt_ms.max(1e-6) * 1e3),
        metric_name: "r2".to_string(),
        test_metric: test_r2,
        oob_metric: None,
        oob_test_abs_diff: None,
        zero_ulp_1t_vs_nt: true,
        proba_ensemble_zero_ulp: None,
        perf_stat,
    })
}

#[allow(clippy::too_many_arguments)]
fn bench_rf_regressor(
    workload: &str,
    train: RowMajorView<'_, f32>,
    y_train: &[f32],
    test: RowMajorView<'_, f32>,
    y_test: &[f32],
    n_trees: u32,
    max_depth: u32,
    config: &M7BenchConfig,
    effective_threads: usize,
    repeats: usize,
    perf_active: bool,
    pool_1t: &ThreadPool,
    pool_nt: &ThreadPool,
) -> arborsum::Result<M7ForestBenchEntry> {
    let cfg_1t = RandomForestConfig::default()
        .with_n_trees(n_trees)
        .with_max_depth(max_depth)
        .with_oob_score(true)
        .with_threads(1)
        .with_seed(config.seed);
    let cfg_nt = cfg_1t.with_threads(effective_threads);

    let (m1, fit_1t_ms) = time_repeated_op(repeats, || {
        RandomForestRegressor::new(cfg_1t)?.fit_row_major_f32(black_box(train), black_box(y_train))
    })?;
    let (mnt, fit_nt_ms) = time_repeated_op(repeats, || {
        RandomForestRegressor::new(cfg_nt)?.fit_row_major_f32(black_box(train), black_box(y_train))
    })?;

    let mut p1 = vec![0.0_f64; test.n_rows()];
    let mut pnt = vec![0.0_f64; test.n_rows()];
    let (_, pred_1t_ms) = time_repeated_op(repeats, || {
        m1.predict_block_into(black_box(test.into()), black_box(&mut p1), pool_1t)?;
        black_box(p1[0]);
        Ok(())
    })?;
    let (_, pred_nt_ms) = time_repeated_op(repeats, || {
        mnt.predict_block_into(black_box(test.into()), black_box(&mut pnt), pool_nt)?;
        black_box(pnt[0]);
        Ok(())
    })?;

    assert_f64_slice_bit_exact("m7::rf_reg::1t_vs_nt_preds", &p1, &pnt)?;
    assert_f64_slice_bit_exact(
        "m7::rf_reg::1t_vs_nt_mdi",
        m1.feature_importances(),
        mnt.feature_importances(),
    )?;
    let oob_1t = m1.oob_score().ok_or_else(|| ArborError::InvalidData {
        context: "m7::rf_reg::oob_1t",
        reason: "expected Some(oob_score)".to_string(),
    })?;
    let oob_nt = mnt.oob_score().ok_or_else(|| ArborError::InvalidData {
        context: "m7::rf_reg::oob_nt",
        reason: "expected Some(oob_score)".to_string(),
    })?;
    if oob_1t.to_bits() != oob_nt.to_bits() {
        return Err(ArborError::InvalidData {
            context: "m7::rf_reg::1t_vs_nt_oob",
            reason: format!("OOB score 0-ULP mismatch: 1T={oob_1t:?} vs NT={oob_nt:?}"),
        });
    }

    let test_r2 = eval_regression_metrics(y_test, &pnt)?.r2;
    let perf_stat = if perf_active {
        collect_m7_perf_stat(
            config,
            effective_threads,
            format!("forest:{workload}:random-forest"),
        )?
    } else {
        None
    };

    Ok(M7ForestBenchEntry {
        workload: workload.to_string(),
        model: "random-forest".to_string(),
        n_train: train.n_rows(),
        n_test: test.n_rows(),
        n_cols: train.n_cols(),
        num_trees: mnt.num_trees(),
        fit_1t_ms,
        fit_nt_ms,
        fit_scaling_speedup: fit_1t_ms / fit_nt_ms.max(1e-9),
        trees_per_sec_nt: (mnt.num_trees() as f64) / (fit_nt_ms.max(1e-6) * 1e-3),
        predict_1t_mrows_per_sec: (test.n_rows() as f64) / (pred_1t_ms.max(1e-6) * 1e3),
        predict_nt_mrows_per_sec: (test.n_rows() as f64) / (pred_nt_ms.max(1e-6) * 1e3),
        metric_name: "r2".to_string(),
        test_metric: test_r2,
        oob_metric: Some(oob_nt),
        oob_test_abs_diff: Some((oob_nt - test_r2).abs()),
        zero_ulp_1t_vs_nt: true,
        proba_ensemble_zero_ulp: None,
        perf_stat,
    })
}

#[allow(clippy::too_many_arguments)]
fn bench_et_regressor(
    workload: &str,
    train: RowMajorView<'_, f32>,
    y_train: &[f32],
    test: RowMajorView<'_, f32>,
    y_test: &[f32],
    n_trees: u32,
    max_depth: u32,
    config: &M7BenchConfig,
    effective_threads: usize,
    repeats: usize,
    perf_active: bool,
    pool_1t: &ThreadPool,
    pool_nt: &ThreadPool,
) -> arborsum::Result<M7ForestBenchEntry> {
    let cfg_1t = ExtraTreesConfig::default()
        .with_n_trees(n_trees)
        .with_max_depth(max_depth)
        .with_n_random_splits(1)
        .with_threads(1)
        .with_seed(config.seed);
    let cfg_nt = cfg_1t.with_threads(effective_threads);

    let (m1, fit_1t_ms) = time_repeated_op(repeats, || {
        ExtraTreesRegressor::new(cfg_1t)?.fit_row_major_f32(black_box(train), black_box(y_train))
    })?;
    let (mnt, fit_nt_ms) = time_repeated_op(repeats, || {
        ExtraTreesRegressor::new(cfg_nt)?.fit_row_major_f32(black_box(train), black_box(y_train))
    })?;

    let mut p1 = vec![0.0_f64; test.n_rows()];
    let mut pnt = vec![0.0_f64; test.n_rows()];
    let (_, pred_1t_ms) = time_repeated_op(repeats, || {
        m1.predict_block_into(black_box(test.into()), black_box(&mut p1), pool_1t)?;
        black_box(p1[0]);
        Ok(())
    })?;
    let (_, pred_nt_ms) = time_repeated_op(repeats, || {
        mnt.predict_block_into(black_box(test.into()), black_box(&mut pnt), pool_nt)?;
        black_box(pnt[0]);
        Ok(())
    })?;

    assert_f64_slice_bit_exact("m7::et_reg::1t_vs_nt_preds", &p1, &pnt)?;
    assert_f64_slice_bit_exact(
        "m7::et_reg::1t_vs_nt_mdi",
        m1.feature_importances(),
        mnt.feature_importances(),
    )?;

    let test_r2 = eval_regression_metrics(y_test, &pnt)?.r2;
    let perf_stat = if perf_active {
        collect_m7_perf_stat(
            config,
            effective_threads,
            format!("forest:{workload}:extra-trees"),
        )?
    } else {
        None
    };

    Ok(M7ForestBenchEntry {
        workload: workload.to_string(),
        model: "extra-trees".to_string(),
        n_train: train.n_rows(),
        n_test: test.n_rows(),
        n_cols: train.n_cols(),
        num_trees: mnt.num_trees(),
        fit_1t_ms,
        fit_nt_ms,
        fit_scaling_speedup: fit_1t_ms / fit_nt_ms.max(1e-9),
        trees_per_sec_nt: (mnt.num_trees() as f64) / (fit_nt_ms.max(1e-6) * 1e-3),
        predict_1t_mrows_per_sec: (test.n_rows() as f64) / (pred_1t_ms.max(1e-6) * 1e3),
        predict_nt_mrows_per_sec: (test.n_rows() as f64) / (pred_nt_ms.max(1e-6) * 1e3),
        metric_name: "r2".to_string(),
        test_metric: test_r2,
        oob_metric: None,
        oob_test_abs_diff: None,
        zero_ulp_1t_vs_nt: true,
        proba_ensemble_zero_ulp: None,
        perf_stat,
    })
}

#[allow(clippy::too_many_arguments)]
fn bench_rf_classifier(
    workload: &str,
    train: RowMajorView<'_, f32>,
    y_train: &[f32],
    test: RowMajorView<'_, f32>,
    y_test: &[f32],
    feature_kinds: Option<&[FeatureKind]>,
    n_trees: u32,
    max_depth: u32,
    config: &M7BenchConfig,
    effective_threads: usize,
    repeats: usize,
    perf_active: bool,
    pool_1t: &ThreadPool,
    pool_nt: &ThreadPool,
) -> arborsum::Result<M7ForestBenchEntry> {
    let cfg_1t = RandomForestConfig::default()
        .with_n_trees(n_trees)
        .with_max_depth(max_depth)
        .with_oob_score(true)
        .with_threads(1)
        .with_seed(config.seed);
    let cfg_nt = cfg_1t.with_threads(effective_threads);

    let opts = match feature_kinds {
        Some(kinds) => ForestFitOptions::new().with_feature_kinds(kinds),
        None => ForestFitOptions::new(),
    };

    let (m1, fit_1t_ms) = time_repeated_op(repeats, || {
        RandomForestClassifier::new(cfg_1t, ClassificationCriterion::Gini)?.fit_block(
            black_box(train.into()),
            black_box(y_train),
            opts,
        )
    })?;
    let (mnt, fit_nt_ms) = time_repeated_op(repeats, || {
        RandomForestClassifier::new(cfg_nt, ClassificationCriterion::Gini)?.fit_block(
            black_box(train.into()),
            black_box(y_train),
            opts,
        )
    })?;

    let k = mnt.num_classes();
    let mut p1 = vec![0.0_f64; test.n_rows() * k];
    let mut pnt = vec![0.0_f64; test.n_rows() * k];
    let (_, pred_1t_ms) = time_repeated_op(repeats, || {
        m1.predict_proba_block_into(black_box(test.into()), black_box(&mut p1), pool_1t)?;
        black_box(p1[0]);
        Ok(())
    })?;
    let (_, pred_nt_ms) = time_repeated_op(repeats, || {
        mnt.predict_proba_block_into(black_box(test.into()), black_box(&mut pnt), pool_nt)?;
        black_box(pnt[0]);
        Ok(())
    })?;

    assert_f64_slice_bit_exact("m7::rf_clf::1t_vs_nt_proba", &p1, &pnt)?;
    assert_f64_slice_bit_exact(
        "m7::rf_clf::1t_vs_nt_mdi",
        m1.feature_importances(),
        mnt.feature_importances(),
    )?;
    let oob_1t = m1.oob_score().ok_or_else(|| ArborError::InvalidData {
        context: "m7::rf_clf::oob_1t",
        reason: "expected Some(oob_score)".to_string(),
    })?;
    let oob_nt = mnt.oob_score().ok_or_else(|| ArborError::InvalidData {
        context: "m7::rf_clf::oob_nt",
        reason: "expected Some(oob_score)".to_string(),
    })?;
    if oob_1t.to_bits() != oob_nt.to_bits() {
        return Err(ArborError::InvalidData {
            context: "m7::rf_clf::1t_vs_nt_oob",
            reason: format!("OOB accuracy 0-ULP mismatch: 1T={oob_1t:?} vs NT={oob_nt:?}"),
        });
    }

    let proba_ensemble_zero_ulp = if k >= 3 {
        let ens_proba = mnt.ensemble().predict_block(test.into(), false, pool_nt)?;
        assert_f64_slice_bit_exact("m7::rf_clf::proba_vs_ensemble", &pnt, &ens_proba)?;
        Some(true)
    } else {
        None
    };

    let test_acc = classification_accuracy_from_proba(y_test, &pnt, k)?;
    let perf_stat = if perf_active {
        collect_m7_perf_stat(
            config,
            effective_threads,
            format!("forest:{workload}:random-forest"),
        )?
    } else {
        None
    };

    Ok(M7ForestBenchEntry {
        workload: workload.to_string(),
        model: "random-forest".to_string(),
        n_train: train.n_rows(),
        n_test: test.n_rows(),
        n_cols: train.n_cols(),
        num_trees: mnt.num_trees(),
        fit_1t_ms,
        fit_nt_ms,
        fit_scaling_speedup: fit_1t_ms / fit_nt_ms.max(1e-9),
        trees_per_sec_nt: (mnt.num_trees() as f64) / (fit_nt_ms.max(1e-6) * 1e-3),
        predict_1t_mrows_per_sec: (test.n_rows() as f64) / (pred_1t_ms.max(1e-6) * 1e3),
        predict_nt_mrows_per_sec: (test.n_rows() as f64) / (pred_nt_ms.max(1e-6) * 1e3),
        metric_name: "accuracy".to_string(),
        test_metric: test_acc,
        oob_metric: Some(oob_nt),
        oob_test_abs_diff: Some((oob_nt - test_acc).abs()),
        zero_ulp_1t_vs_nt: true,
        proba_ensemble_zero_ulp,
        perf_stat,
    })
}

#[allow(clippy::too_many_arguments)]
fn bench_et_classifier(
    workload: &str,
    train: RowMajorView<'_, f32>,
    y_train: &[f32],
    test: RowMajorView<'_, f32>,
    y_test: &[f32],
    feature_kinds: Option<&[FeatureKind]>,
    n_trees: u32,
    max_depth: u32,
    config: &M7BenchConfig,
    effective_threads: usize,
    repeats: usize,
    perf_active: bool,
    pool_1t: &ThreadPool,
    pool_nt: &ThreadPool,
) -> arborsum::Result<M7ForestBenchEntry> {
    let cfg_1t = ExtraTreesConfig::default()
        .with_n_trees(n_trees)
        .with_max_depth(max_depth)
        .with_n_random_splits(1)
        .with_threads(1)
        .with_seed(config.seed);
    let cfg_nt = cfg_1t.with_threads(effective_threads);

    let opts = match feature_kinds {
        Some(kinds) => ForestFitOptions::new().with_feature_kinds(kinds),
        None => ForestFitOptions::new(),
    };

    let (m1, fit_1t_ms) = time_repeated_op(repeats, || {
        ExtraTreesClassifier::new(cfg_1t, ClassificationCriterion::Gini)?.fit_block(
            black_box(train.into()),
            black_box(y_train),
            opts,
        )
    })?;
    let (mnt, fit_nt_ms) = time_repeated_op(repeats, || {
        ExtraTreesClassifier::new(cfg_nt, ClassificationCriterion::Gini)?.fit_block(
            black_box(train.into()),
            black_box(y_train),
            opts,
        )
    })?;

    let k = mnt.num_classes();
    let mut p1 = vec![0.0_f64; test.n_rows() * k];
    let mut pnt = vec![0.0_f64; test.n_rows() * k];
    let (_, pred_1t_ms) = time_repeated_op(repeats, || {
        m1.predict_proba_block_into(black_box(test.into()), black_box(&mut p1), pool_1t)?;
        black_box(p1[0]);
        Ok(())
    })?;
    let (_, pred_nt_ms) = time_repeated_op(repeats, || {
        mnt.predict_proba_block_into(black_box(test.into()), black_box(&mut pnt), pool_nt)?;
        black_box(pnt[0]);
        Ok(())
    })?;

    assert_f64_slice_bit_exact("m7::et_clf::1t_vs_nt_proba", &p1, &pnt)?;
    assert_f64_slice_bit_exact(
        "m7::et_clf::1t_vs_nt_mdi",
        m1.feature_importances(),
        mnt.feature_importances(),
    )?;

    let test_acc = classification_accuracy_from_proba(y_test, &pnt, k)?;
    let perf_stat = if perf_active {
        collect_m7_perf_stat(
            config,
            effective_threads,
            format!("forest:{workload}:extra-trees"),
        )?
    } else {
        None
    };

    Ok(M7ForestBenchEntry {
        workload: workload.to_string(),
        model: "extra-trees".to_string(),
        n_train: train.n_rows(),
        n_test: test.n_rows(),
        n_cols: train.n_cols(),
        num_trees: mnt.num_trees(),
        fit_1t_ms,
        fit_nt_ms,
        fit_scaling_speedup: fit_1t_ms / fit_nt_ms.max(1e-9),
        trees_per_sec_nt: (mnt.num_trees() as f64) / (fit_nt_ms.max(1e-6) * 1e-3),
        predict_1t_mrows_per_sec: (test.n_rows() as f64) / (pred_1t_ms.max(1e-6) * 1e3),
        predict_nt_mrows_per_sec: (test.n_rows() as f64) / (pred_nt_ms.max(1e-6) * 1e3),
        metric_name: "accuracy".to_string(),
        test_metric: test_acc,
        oob_metric: None,
        oob_test_abs_diff: None,
        zero_ulp_1t_vs_nt: true,
        proba_ensemble_zero_ulp: None,
        perf_stat,
    })
}

#[allow(clippy::too_many_arguments)]
fn bench_isolation_forest(
    workload: &str,
    view: RowMajorView<'_, f32>,
    is_outlier: &[bool],
    n_trees: u32,
    psi: usize,
    config: &M7BenchConfig,
    effective_threads: usize,
    repeats: usize,
    perf_active: bool,
    pool_1t: &ThreadPool,
    pool_nt: &ThreadPool,
) -> arborsum::Result<M7ForestBenchEntry> {
    let cfg_1t = IsolationForestConfig::default()
        .with_n_trees(n_trees)
        .with_max_samples(SubsampleSpec::Count(psi))
        .with_contamination(0.05)
        .with_threads(1)
        .with_seed(config.seed);
    let cfg_nt = cfg_1t.with_threads(effective_threads);

    let (m1, fit_1t_ms) = time_repeated_op(repeats, || {
        IsolationForest::new(cfg_1t)?.fit_row_major_f32(black_box(view))
    })?;
    let (mnt, fit_nt_ms) = time_repeated_op(repeats, || {
        IsolationForest::new(cfg_nt)?.fit_row_major_f32(black_box(view))
    })?;

    let mut s1 = vec![0.0_f64; view.n_rows()];
    let mut snt = vec![0.0_f64; view.n_rows()];
    let (_, pred_1t_ms) = time_repeated_op(repeats, || {
        m1.anomaly_score_block_into(black_box(view.into()), black_box(&mut s1), pool_1t)?;
        black_box(s1[0]);
        Ok(())
    })?;
    let (_, pred_nt_ms) = time_repeated_op(repeats, || {
        mnt.anomaly_score_block_into(black_box(view.into()), black_box(&mut snt), pool_nt)?;
        black_box(snt[0]);
        Ok(())
    })?;

    assert_f64_slice_bit_exact("m7::iso::1t_vs_nt_scores", &s1, &snt)?;
    if m1.threshold().to_bits() != mnt.threshold().to_bits() {
        return Err(ArborError::InvalidData {
            context: "m7::iso::1t_vs_nt_threshold",
            reason: format!(
                "IsolationForest threshold 0-ULP mismatch: 1T={:?} vs NT={:?}",
                m1.threshold(),
                mnt.threshold()
            ),
        });
    }

    let auc = compute_roc_auc(&snt, is_outlier)?;
    let perf_stat = if perf_active {
        collect_m7_perf_stat(
            config,
            effective_threads,
            format!("forest:{workload}:isolation-forest"),
        )?
    } else {
        None
    };

    Ok(M7ForestBenchEntry {
        workload: workload.to_string(),
        model: "isolation-forest".to_string(),
        n_train: view.n_rows(),
        n_test: view.n_rows(),
        n_cols: view.n_cols(),
        num_trees: mnt.num_trees(),
        fit_1t_ms,
        fit_nt_ms,
        fit_scaling_speedup: fit_1t_ms / fit_nt_ms.max(1e-9),
        trees_per_sec_nt: (mnt.num_trees() as f64) / (fit_nt_ms.max(1e-6) * 1e-3),
        predict_1t_mrows_per_sec: (view.n_rows() as f64) / (pred_1t_ms.max(1e-6) * 1e3),
        predict_nt_mrows_per_sec: (view.n_rows() as f64) / (pred_nt_ms.max(1e-6) * 1e3),
        metric_name: "roc_auc".to_string(),
        test_metric: auc,
        oob_metric: None,
        oob_test_abs_diff: None,
        zero_ulp_1t_vs_nt: true,
        proba_ensemble_zero_ulp: None,
        perf_stat,
    })
}

fn run_forest_perf_worker_target(
    workload: &str,
    model: &str,
    config: &M7BenchConfig,
    scale: M7Scale,
    effective_threads: usize,
) -> arborsum::Result<()> {
    let (n_rows, n_cols, n_trees, max_depth) = forest_supervised_dims(scale);
    let n_train = split_train_row_count(n_rows, config.train_fraction);

    match (workload, model) {
        ("dense-regression", "cart") => {
            let ds = SyntheticDataset::generate(&SyntheticSpec {
                kind: WorkloadKind::DenseRegression,
                scale: scale.into(),
                n_rows,
                n_cols,
                seed: config.seed ^ 0x7101,
            })?;
            let (tr_ds, _) = ds.split_train_test(n_train)?;
            let tr = RowMajorView::try_new(&tr_ds.features, tr_ds.n_rows, tr_ds.n_cols)?;
            let cfg = CartConfig::default()
                .with_max_depth(max_depth)
                .with_threads(effective_threads)
                .with_seed(config.seed);
            let fitted = CartRegressor::new(cfg)?.fit_row_major_f32(tr, &tr_ds.targets)?;
            black_box(fitted.num_trees());
            Ok(())
        }
        ("dense-regression", "random-forest") => {
            let ds = SyntheticDataset::generate(&SyntheticSpec {
                kind: WorkloadKind::DenseRegression,
                scale: scale.into(),
                n_rows,
                n_cols,
                seed: config.seed ^ 0x7101,
            })?;
            let (tr_ds, _) = ds.split_train_test(n_train)?;
            let tr = RowMajorView::try_new(&tr_ds.features, tr_ds.n_rows, tr_ds.n_cols)?;
            let cfg = RandomForestConfig::default()
                .with_n_trees(n_trees)
                .with_max_depth(max_depth)
                .with_oob_score(true)
                .with_threads(effective_threads)
                .with_seed(config.seed);
            let fitted = RandomForestRegressor::new(cfg)?.fit_row_major_f32(tr, &tr_ds.targets)?;
            black_box(fitted.num_trees());
            Ok(())
        }
        ("dense-regression", "extra-trees") => {
            let ds = SyntheticDataset::generate(&SyntheticSpec {
                kind: WorkloadKind::DenseRegression,
                scale: scale.into(),
                n_rows,
                n_cols,
                seed: config.seed ^ 0x7101,
            })?;
            let (tr_ds, _) = ds.split_train_test(n_train)?;
            let tr = RowMajorView::try_new(&tr_ds.features, tr_ds.n_rows, tr_ds.n_cols)?;
            let cfg = ExtraTreesConfig::default()
                .with_n_trees(n_trees)
                .with_max_depth(max_depth)
                .with_threads(effective_threads)
                .with_seed(config.seed);
            let fitted = ExtraTreesRegressor::new(cfg)?.fit_row_major_f32(tr, &tr_ds.targets)?;
            black_box(fitted.num_trees());
            Ok(())
        }
        ("dense-binary", "random-forest") => {
            let ds = SyntheticDataset::generate(&SyntheticSpec {
                kind: WorkloadKind::DenseBinary,
                scale: scale.into(),
                n_rows,
                n_cols,
                seed: config.seed ^ 0x7102,
            })?;
            let (tr_ds, _) = ds.split_train_test(n_train)?;
            let tr = RowMajorView::try_new(&tr_ds.features, tr_ds.n_rows, tr_ds.n_cols)?;
            let cfg = RandomForestConfig::default()
                .with_n_trees(n_trees)
                .with_max_depth(max_depth)
                .with_oob_score(true)
                .with_threads(effective_threads)
                .with_seed(config.seed);
            let fitted = RandomForestClassifier::new(cfg, ClassificationCriterion::Gini)?
                .fit_row_major_f32(tr, &tr_ds.targets)?;
            black_box(fitted.num_trees());
            Ok(())
        }
        ("dense-binary", "extra-trees") => {
            let ds = SyntheticDataset::generate(&SyntheticSpec {
                kind: WorkloadKind::DenseBinary,
                scale: scale.into(),
                n_rows,
                n_cols,
                seed: config.seed ^ 0x7102,
            })?;
            let (tr_ds, _) = ds.split_train_test(n_train)?;
            let tr = RowMajorView::try_new(&tr_ds.features, tr_ds.n_rows, tr_ds.n_cols)?;
            let cfg = ExtraTreesConfig::default()
                .with_n_trees(n_trees)
                .with_max_depth(max_depth)
                .with_threads(effective_threads)
                .with_seed(config.seed);
            let fitted = ExtraTreesClassifier::new(cfg, ClassificationCriterion::Gini)?
                .fit_row_major_f32(tr, &tr_ds.targets)?;
            black_box(fitted.num_trees());
            Ok(())
        }
        ("categorical-rich", "random-forest") => {
            let cat_cols = n_cols.min(16);
            let ds = SyntheticDataset::generate(&SyntheticSpec {
                kind: WorkloadKind::CategoricalRich,
                scale: scale.into(),
                n_rows,
                n_cols: cat_cols,
                seed: config.seed ^ 0x7103,
            })?;
            let (tr_ds, _) = ds.split_train_test(n_train)?;
            let tr = RowMajorView::try_new(&tr_ds.features, tr_ds.n_rows, tr_ds.n_cols)?;
            let cfg = RandomForestConfig::default()
                .with_n_trees(n_trees)
                .with_max_depth(max_depth.min(10))
                .with_oob_score(true)
                .with_threads(effective_threads)
                .with_seed(config.seed);
            let fitted = RandomForestClassifier::new(cfg, ClassificationCriterion::Gini)?
                .fit_block(
                    tr.into(),
                    &tr_ds.targets,
                    ForestFitOptions::new().with_feature_kinds(&ds.feature_kinds),
                )?;
            black_box(fitted.num_trees());
            Ok(())
        }
        ("multiclass-k4", "random-forest") => {
            let (mc_rows, mc_cols, mc_trees, mc_depth) = forest_multiclass_dims(scale);
            let mc_train_rows = split_train_row_count(mc_rows, config.train_fraction);
            let (mc_x, mc_y) = generate_multiclass_blobs(mc_rows, mc_cols, 4, config.seed ^ 0x7104);
            let tr =
                RowMajorView::try_new(&mc_x[..mc_train_rows * mc_cols], mc_train_rows, mc_cols)?;
            let cfg = RandomForestConfig::default()
                .with_n_trees(mc_trees)
                .with_max_depth(mc_depth)
                .with_oob_score(true)
                .with_threads(effective_threads)
                .with_seed(config.seed);
            let fitted = RandomForestClassifier::new(cfg, ClassificationCriterion::Gini)?
                .fit_row_major_f32(tr, &mc_y[..mc_train_rows])?;
            black_box(fitted.num_trees());
            Ok(())
        }
        ("isolation-outliers", "isolation-forest") => {
            let (iso_rows, iso_cols, iso_trees, iso_psi) = forest_isolation_dims(scale);
            let (iso_x, _) = generate_isolation_outliers(iso_rows, iso_cols, config.seed ^ 0x7105);
            let view = RowMajorView::try_new(&iso_x, iso_rows, iso_cols)?;
            let cfg = IsolationForestConfig::default()
                .with_n_trees(iso_trees)
                .with_max_samples(SubsampleSpec::Count(iso_psi))
                .with_contamination(0.05)
                .with_threads(effective_threads)
                .with_seed(config.seed);
            let fitted = IsolationForest::new(cfg)?.fit_row_major_f32(view)?;
            black_box(fitted.num_trees());
            Ok(())
        }
        _ => Err(ArborError::InvalidConfig {
            field: "perf_worker",
            reason: format!("unknown forest perf-worker target '{workload}:{model}'"),
        }),
    }
}

// ============================================================================
// Suite 2: TreeSHAP Depth Scaling (`D in {4, 6, 8, 12, 16}`)
// ============================================================================

const fn shap_scaling_dims(scale: M7Scale) -> (usize, usize, usize) {
    // (num_trees, n_cols, n_rows)
    match scale {
        M7Scale::Smoke => (16, 24, 24),
        M7Scale::Standard => (100, 24, 256),
        M7Scale::Full => (100, 24, 1_024),
    }
}

fn run_suite2_shap_scaling(
    config: &M7BenchConfig,
    scale: M7Scale,
    effective_threads: usize,
    repeats: usize,
    perf_active: bool,
    pool_1t: &ThreadPool,
    pool_nt: &ThreadPool,
) -> arborsum::Result<Vec<M7ShapScalingEntry>> {
    let (num_trees, n_cols, n_rows) = shap_scaling_dims(scale);
    let x = generate_shap_probe_matrix(n_rows, n_cols, config.seed ^ 0x7200);
    let view = RowMajorView::try_new(&x, n_rows, n_cols)?;
    let layout = ShapOutputLayout {
        n_rows,
        n_features: n_cols,
    };
    let buf_len = layout.checked_buffer_len()?;

    let mut entries = Vec::with_capacity(M7_SHAP_DEPTHS.len());
    for &depth in &M7_SHAP_DEPTHS {
        let ensemble = build_depth_controlled_ensemble(
            n_cols,
            num_trees,
            depth,
            config.seed ^ 0x7201 ^ u64::from(depth),
        )?;
        let actual_max_depth = ensemble
            .trees()
            .iter()
            .map(FlatTree::max_depth)
            .max()
            .unwrap_or(0);
        if actual_max_depth != depth {
            return Err(ArborError::InvalidData {
                context: "m7::shap_scaling::depth",
                reason: format!("expected actual_max_depth == {depth}, got {actual_max_depth}"),
            });
        }
        let leaves_per_tree = ensemble.trees()[0].num_leaves() as usize;
        let raw_preds = ensemble.predict_block(view.into(), true, pool_nt)?;

        let exp_lin = TreeShapExplainer::new(
            &ensemble,
            TreeShapConfig::new()
                .with_algorithm(TreeShapAlgorithm::Linear)
                .with_threads(effective_threads),
        )?;
        let exp_pd = TreeShapExplainer::new(
            &ensemble,
            TreeShapConfig::new()
                .with_algorithm(TreeShapAlgorithm::PathDependent)
                .with_threads(effective_threads),
        )?;

        let mut ws_lin_1t = exp_lin.allocate_workspace(1)?;
        let mut ws_lin_nt = exp_lin.allocate_workspace(effective_threads)?;
        let mut ws_pd_1t = exp_pd.allocate_workspace(1)?;
        let mut ws_pd_nt = exp_pd.allocate_workspace(effective_threads)?;

        let mut phi_lin_1t = vec![0.0_f64; buf_len];
        let mut phi_lin_nt = vec![0.0_f64; buf_len];
        let mut phi_pd_1t = vec![0.0_f64; buf_len];
        let mut phi_pd_nt = vec![0.0_f64; buf_len];

        // Warmup once per variant.
        exp_lin.explain_block_with_workspace_into(
            view.into(),
            &mut phi_lin_1t,
            &mut ws_lin_1t,
            pool_1t,
        )?;
        exp_lin.explain_block_with_workspace_into(
            view.into(),
            &mut phi_lin_nt,
            &mut ws_lin_nt,
            pool_nt,
        )?;
        exp_pd.explain_block_with_workspace_into(
            view.into(),
            &mut phi_pd_1t,
            &mut ws_pd_1t,
            pool_1t,
        )?;
        exp_pd.explain_block_with_workspace_into(
            view.into(),
            &mut phi_pd_nt,
            &mut ws_pd_nt,
            pool_nt,
        )?;

        let (_, lin_1t_ms) = time_repeated_op(repeats, || {
            exp_lin.explain_block_with_workspace_into(
                black_box(view.into()),
                black_box(&mut phi_lin_1t),
                &mut ws_lin_1t,
                pool_1t,
            )?;
            black_box(phi_lin_1t[0]);
            Ok(())
        })?;
        let (_, lin_nt_ms) = time_repeated_op(repeats, || {
            exp_lin.explain_block_with_workspace_into(
                black_box(view.into()),
                black_box(&mut phi_lin_nt),
                &mut ws_lin_nt,
                pool_nt,
            )?;
            black_box(phi_lin_nt[0]);
            Ok(())
        })?;
        let (_, pd_1t_ms) = time_repeated_op(repeats, || {
            exp_pd.explain_block_with_workspace_into(
                black_box(view.into()),
                black_box(&mut phi_pd_1t),
                &mut ws_pd_1t,
                pool_1t,
            )?;
            black_box(phi_pd_1t[0]);
            Ok(())
        })?;
        let (_, pd_nt_ms) = time_repeated_op(repeats, || {
            exp_pd.explain_block_with_workspace_into(
                black_box(view.into()),
                black_box(&mut phi_pd_nt),
                &mut ws_pd_nt,
                pool_nt,
            )?;
            black_box(phi_pd_nt[0]);
            Ok(())
        })?;

        // Strict 0-ULP 1T == NT verification for both algorithms.
        assert_f64_slice_bit_exact("m7::shap::linear_1t_vs_nt", &phi_lin_1t, &phi_lin_nt)?;
        assert_f64_slice_bit_exact("m7::shap::pd_1t_vs_nt", &phi_pd_1t, &phi_pd_nt)?;

        // Strict Efficiency < 1e-11 and Linear vs PathDependent < 1e-10 gates.
        let eff_lin = max_efficiency_residual(&phi_lin_nt, &raw_preds, n_rows, n_cols, 1);
        let eff_pd = max_efficiency_residual(&phi_pd_nt, &raw_preds, n_rows, n_cols, 1);
        let lin_vs_pd = max_abs_diff_f64(&phi_lin_nt, &phi_pd_nt);

        if eff_lin >= M7_EFFICIENCY_TOL {
            return Err(ArborError::InvalidData {
                context: "m7::shap::efficiency_linear",
                reason: format!("depth {depth}: residual {eff_lin:e} >= {M7_EFFICIENCY_TOL:e}"),
            });
        }
        if eff_pd >= M7_EFFICIENCY_TOL {
            return Err(ArborError::InvalidData {
                context: "m7::shap::efficiency_pd",
                reason: format!("depth {depth}: residual {eff_pd:e} >= {M7_EFFICIENCY_TOL:e}"),
            });
        }
        if lin_vs_pd >= M7_LINEAR_PD_PARITY_TOL {
            return Err(ArborError::InvalidData {
                context: "m7::shap::linear_vs_pd",
                reason: format!(
                    "depth {depth}: max_abs_diff {lin_vs_pd:e} >= {M7_LINEAR_PD_PARITY_TOL:e}"
                ),
            });
        }

        let (perf_stat_linear, perf_stat_path_dep) = if perf_active {
            let p_lin =
                collect_m7_perf_stat(config, effective_threads, format!("shap:linear:d{depth}"))?;
            let p_pd = collect_m7_perf_stat(
                config,
                effective_threads,
                format!("shap:path-dependent:d{depth}"),
            )?;
            (p_lin, p_pd)
        } else {
            (None, None)
        };

        let linear_1t_us = (lin_1t_ms * 1_000.0) / (n_rows as f64);
        let linear_nt_us = (lin_nt_ms * 1_000.0) / (n_rows as f64);
        let pd_1t_us = (pd_1t_ms * 1_000.0) / (n_rows as f64);
        let pd_nt_us = (pd_nt_ms * 1_000.0) / (n_rows as f64);

        entries.push(M7ShapScalingEntry {
            depth,
            actual_max_depth,
            num_trees,
            leaves_per_tree,
            n_cols,
            n_rows,
            linear_1t_us_per_row: linear_1t_us,
            linear_nt_us_per_row: linear_nt_us,
            linear_nt_rows_per_sec: (n_rows as f64) / (lin_nt_ms.max(1e-6) * 1e-3),
            linear_scaling_speedup: linear_1t_us / linear_nt_us.max(1e-9),
            path_dep_1t_us_per_row: pd_1t_us,
            path_dep_nt_us_per_row: pd_nt_us,
            path_dep_nt_rows_per_sec: (n_rows as f64) / (pd_nt_ms.max(1e-6) * 1e-3),
            linear_vs_path_dep_speedup_1t: pd_1t_us / linear_1t_us.max(1e-9),
            linear_vs_path_dep_speedup_nt: pd_nt_us / linear_nt_us.max(1e-9),
            max_abs_diff_linear_vs_pd: lin_vs_pd,
            efficiency_max_residual_linear: eff_lin,
            efficiency_max_residual_pd: eff_pd,
            zero_ulp_1t_vs_nt: true,
            perf_stat_linear,
            perf_stat_path_dep,
        });
    }

    Ok(entries)
}

fn run_shap_perf_worker_target(
    algo: TreeShapAlgorithm,
    depth: u32,
    scale: M7Scale,
    seed: u64,
    repeats: usize,
    pool: &ThreadPool,
) -> arborsum::Result<()> {
    let (num_trees, n_cols, n_rows) = shap_scaling_dims(scale);
    let x = generate_shap_probe_matrix(n_rows, n_cols, seed ^ 0x7200);
    let view = RowMajorView::try_new(&x, n_rows, n_cols)?;
    let ensemble = build_depth_controlled_ensemble(
        n_cols,
        num_trees,
        depth,
        seed ^ 0x7201 ^ u64::from(depth),
    )?;
    let exp = TreeShapExplainer::new(
        &ensemble,
        TreeShapConfig::new()
            .with_algorithm(algo)
            .with_threads(pool.num_threads()),
    )?;
    let mut ws = exp.allocate_workspace(pool.num_threads())?;
    let layout = ShapOutputLayout {
        n_rows,
        n_features: n_cols,
    };
    let mut out = vec![0.0_f64; layout.checked_buffer_len()?];
    for _ in 0..repeats.max(1) {
        exp.explain_block_with_workspace_into(
            black_box(view.into()),
            black_box(&mut out),
            &mut ws,
            pool,
        )?;
        black_box(out[0]);
    }
    Ok(())
}

// ============================================================================
// Suite 3: Universal `&TreeEnsemble` Cross-Model Explainability Audit
// ============================================================================

const fn cross_model_dims(scale: M7Scale) -> (usize, usize, usize, u32) {
    // (n_train, n_explain_rows, n_bg_rows, n_trees)
    match scale {
        M7Scale::Smoke => (240, 24, 32, 12),
        M7Scale::Standard => (1_500, 128, 64, 32),
        M7Scale::Full => (4_000, 256, 128, 50),
    }
}

fn run_suite3_cross_model(
    config: &M7BenchConfig,
    scale: M7Scale,
    effective_threads: usize,
    repeats: usize,
    pool_1t: &ThreadPool,
    pool_nt: &ThreadPool,
) -> arborsum::Result<Vec<M7CrossModelEntry>> {
    let (n_train, n_explain, n_bg, n_trees) = cross_model_dims(scale);
    let n_total = n_train + n_explain;
    let mut entries = Vec::with_capacity(11);

    // 1. GBDT L2
    let l2_ds = SyntheticDataset::generate(&SyntheticSpec {
        kind: WorkloadKind::DenseRegression,
        scale: scale.into(),
        n_rows: n_total,
        n_cols: 10,
        seed: config.seed ^ 0x7301,
    })?;
    let (l2_tr_ds, l2_te_ds) = l2_ds.split_train_test(n_train)?;
    let l2_tr = RowMajorView::try_new(&l2_tr_ds.features, l2_tr_ds.n_rows, l2_tr_ds.n_cols)?;
    let l2_te = RowMajorView::try_new(&l2_te_ds.features, l2_te_ds.n_rows, l2_te_ds.n_cols)?;
    let gbdt_l2 = GbdtBooster::new(
        BoostingConfig::l2()
            .with_n_estimators(n_trees)
            .with_learning_rate(0.1)
            .with_leaf_wise(15, Some(5))
            .with_min_child_samples(5)
            .with_reg_lambda(1.0)
            .with_threads(effective_threads)
            .with_seed(config.seed ^ 0x7301)
            .with_deterministic(true),
    )?
    .fit_row_major_f32(l2_tr, &l2_tr_ds.targets)?;
    entries.push(audit_tree_shap_ensemble(
        "gbdt-l2",
        "gbdt",
        gbdt_l2.ensemble(),
        l2_te,
        false,
        repeats,
        pool_1t,
        pool_nt,
    )?);

    // 2. GBDT BinaryLogLoss
    let bin_ds = SyntheticDataset::generate(&SyntheticSpec {
        kind: WorkloadKind::DenseBinary,
        scale: scale.into(),
        n_rows: n_total,
        n_cols: 10,
        seed: config.seed ^ 0x7302,
    })?;
    let (bin_tr_ds, bin_te_ds) = bin_ds.split_train_test(n_train)?;
    let bin_tr = RowMajorView::try_new(&bin_tr_ds.features, bin_tr_ds.n_rows, bin_tr_ds.n_cols)?;
    let bin_te = RowMajorView::try_new(&bin_te_ds.features, bin_te_ds.n_rows, bin_te_ds.n_cols)?;
    let gbdt_bin = GbdtBooster::new(
        BoostingConfig::binary()
            .with_n_estimators(n_trees)
            .with_learning_rate(0.1)
            .with_depth_wise(4, Some(15))
            .with_min_child_samples(5)
            .with_reg_lambda(1.0)
            .with_threads(effective_threads)
            .with_seed(config.seed ^ 0x7302)
            .with_deterministic(true),
    )?
    .fit_row_major_f32(bin_tr, &bin_tr_ds.targets)?;
    entries.push(audit_tree_shap_ensemble(
        "gbdt-binary",
        "gbdt",
        gbdt_bin.ensemble(),
        bin_te,
        false,
        repeats,
        pool_1t,
        pool_nt,
    )?);

    // 3. GBDT Multiclass (K = 4)
    let (mc_x, mc_y) = generate_multiclass_blobs(n_total, 8, 4, config.seed ^ 0x7303);
    let mc_tr = RowMajorView::try_new(&mc_x[..n_train * 8], n_train, 8)?;
    let mc_te = RowMajorView::try_new(&mc_x[n_train * 8..], n_explain, 8)?;
    let gbdt_mc = GbdtBooster::new(
        BoostingConfig::multiclass(4)
            .with_n_estimators((n_trees / 2).max(6))
            .with_learning_rate(0.12)
            .with_leaf_wise(9, Some(4))
            .with_min_child_samples(5)
            .with_reg_lambda(1.0)
            .with_threads(effective_threads)
            .with_seed(config.seed ^ 0x7303)
            .with_deterministic(true),
    )?
    .fit_row_major_f32(mc_tr, &mc_y[..n_train])?;
    entries.push(audit_tree_shap_ensemble(
        "gbdt-multiclass-k4",
        "gbdt",
        gbdt_mc.ensemble(),
        mc_te,
        false,
        repeats,
        pool_1t,
        pool_nt,
    )?);

    // 4. GBDT CategoricalRich (with NaN missing values) — also feeds LightGBM/XGBoost interop.
    let cat_ds = SyntheticDataset::generate(&SyntheticSpec {
        kind: WorkloadKind::CategoricalRich,
        scale: scale.into(),
        n_rows: n_total,
        n_cols: 10,
        seed: config.seed ^ 0x7304,
    })?;
    let mut cat_feats = cat_ds.features.clone();
    for r in (0..cat_ds.n_rows).step_by(11) {
        cat_feats[r * 10] = f32::NAN;
    }
    let cat_tr = RowMajorView::try_new(&cat_feats[..n_train * 10], n_train, 10)?;
    let cat_bg = RowMajorView::try_new(&cat_feats[..n_bg * 10], n_bg, 10)?;
    let cat_te = RowMajorView::try_new(&cat_feats[n_train * 10..], n_explain, 10)?;
    let gbdt_cat = GbdtBooster::new(
        BoostingConfig::binary()
            .with_n_estimators(n_trees)
            .with_learning_rate(0.12)
            .with_leaf_wise(9, Some(4))
            .with_min_child_samples(5)
            .with_reg_lambda(1.0)
            .with_threads(effective_threads)
            .with_seed(config.seed ^ 0x7304)
            .with_deterministic(true),
    )?
    .fit_row_major_f32_with_options(
        cat_tr,
        &cat_ds.targets[..n_train],
        FitOptions::new().with_feature_kinds(&cat_ds.feature_kinds),
    )?;
    entries.push(audit_tree_shap_ensemble(
        "gbdt-categorical",
        "gbdt",
        gbdt_cat.ensemble(),
        cat_te,
        false,
        repeats,
        pool_1t,
        pool_nt,
    )?);

    // 5. RandomForestRegressor
    let rf_reg = RandomForestRegressor::new(
        RandomForestConfig::default()
            .with_n_trees(n_trees)
            .with_max_depth(6)
            .with_threads(effective_threads)
            .with_seed(config.seed ^ 0x7305),
    )?
    .fit_row_major_f32(l2_tr, &l2_tr_ds.targets)?;
    entries.push(audit_tree_shap_ensemble(
        "rf-regressor",
        "random-forest",
        rf_reg.ensemble(),
        l2_te,
        false,
        repeats,
        pool_1t,
        pool_nt,
    )?);

    // 6. RandomForestClassifier (K = 4) with multiclass probability zero-sum check
    let rf_mc = RandomForestClassifier::new(
        RandomForestConfig::default()
            .with_n_trees(n_trees)
            .with_max_depth(6)
            .with_threads(effective_threads)
            .with_seed(config.seed ^ 0x7306),
        ClassificationCriterion::Gini,
    )?
    .fit_row_major_f32(mc_tr, &mc_y[..n_train])?;
    entries.push(audit_tree_shap_ensemble(
        "rf-classifier-k4",
        "random-forest",
        rf_mc.ensemble(),
        mc_te,
        true,
        repeats,
        pool_1t,
        pool_nt,
    )?);

    // 7. ExtraTreesRegressor
    let et_reg = ExtraTreesRegressor::new(
        ExtraTreesConfig::default()
            .with_n_trees(n_trees)
            .with_max_depth(6)
            .with_threads(effective_threads)
            .with_seed(config.seed ^ 0x7307),
    )?
    .fit_row_major_f32(l2_tr, &l2_tr_ds.targets)?;
    entries.push(audit_tree_shap_ensemble(
        "extratrees-regressor",
        "extra-trees",
        et_reg.ensemble(),
        l2_te,
        false,
        repeats,
        pool_1t,
        pool_nt,
    )?);

    // 8. IsolationForest (`E[h(x)]` attribution)
    let (iso_x, _) = generate_isolation_outliers(n_total, 6, config.seed ^ 0x7308);
    let iso_tr = RowMajorView::try_new(&iso_x[..n_train * 6], n_train, 6)?;
    let iso_te = RowMajorView::try_new(&iso_x[n_train * 6..], n_explain, 6)?;
    let iso = IsolationForest::new(
        IsolationForestConfig::default()
            .with_n_trees(n_trees)
            .with_max_samples(SubsampleSpec::Count(128))
            .with_threads(effective_threads)
            .with_seed(config.seed ^ 0x7308),
    )?
    .fit_row_major_f32(iso_tr)?;
    entries.push(audit_tree_shap_ensemble(
        "isolation-forest",
        "isolation-forest",
        iso.ensemble(),
        iso_te,
        false,
        repeats,
        pool_1t,
        pool_nt,
    )?);

    // 9. LightGBM `.txt` interop (exported categorical GBDT -> re-imported -> conserved covers).
    let lgb_txt = gbdt_cat.to_lightgbm_text()?;
    let lgb_ens = TreeEnsemble::from_lightgbm_text(&lgb_txt)?;
    entries.push(audit_tree_shap_ensemble(
        "lightgbm-txt-interop",
        "lightgbm-interop",
        &lgb_ens,
        cat_te,
        false,
        repeats,
        pool_1t,
        pool_nt,
    )?);

    // 10 & 11. XGBoost `.json` interop (`stats == None`, extended routing) -> Interventional AND
    //          empirical background-cover Linear+PathDependent.
    let xgb_json = gbdt_cat.to_xgboost_json()?;
    let xgb_ens = TreeEnsemble::from_xgboost_json(&xgb_json)?;
    entries.push(audit_interventional_ensemble(
        "xgboost-json-interventional",
        "xgboost-interop",
        &xgb_ens,
        cat_bg,
        cat_te,
        repeats,
        pool_1t,
        pool_nt,
    )?);
    entries.push(audit_bg_cover_ensemble(
        "xgboost-json-bg-cover",
        "xgboost-interop",
        &xgb_ens,
        cat_bg,
        cat_te,
        repeats,
        pool_1t,
        pool_nt,
    )?);

    Ok(entries)
}

#[allow(clippy::too_many_arguments)]
fn audit_tree_shap_ensemble(
    model_id: &str,
    family: &str,
    ensemble: &TreeEnsemble,
    test_view: RowMajorView<'_, f32>,
    check_multiclass_zero_sum: bool,
    repeats: usize,
    pool_1t: &ThreadPool,
    pool_nt: &ThreadPool,
) -> arborsum::Result<M7CrossModelEntry> {
    let n_rows = test_view.n_rows();
    let n_cols = test_view.n_cols();
    let num_outputs = ensemble.num_outputs();
    let raw_preds = ensemble.predict_block(test_view.into(), true, pool_nt)?;

    let exp_lin = TreeShapExplainer::new(
        ensemble,
        TreeShapConfig::new()
            .with_algorithm(TreeShapAlgorithm::Linear)
            .with_threads(pool_nt.num_threads()),
    )?;
    let exp_pd = TreeShapExplainer::new(
        ensemble,
        TreeShapConfig::new()
            .with_algorithm(TreeShapAlgorithm::PathDependent)
            .with_threads(pool_nt.num_threads()),
    )?;

    run_dual_shap_audit(
        model_id,
        family,
        "tree-shap-linear+pd",
        ensemble.num_trees(),
        num_outputs,
        n_cols,
        n_rows,
        test_view,
        &raw_preds,
        &exp_lin,
        &exp_pd,
        check_multiclass_zero_sum,
        repeats,
        pool_1t,
        pool_nt,
    )
}

#[allow(clippy::too_many_arguments)]
fn audit_bg_cover_ensemble(
    model_id: &str,
    family: &str,
    ensemble: &TreeEnsemble,
    bg_view: RowMajorView<'_, f32>,
    test_view: RowMajorView<'_, f32>,
    repeats: usize,
    pool_1t: &ThreadPool,
    pool_nt: &ThreadPool,
) -> arborsum::Result<M7CrossModelEntry> {
    let n_rows = test_view.n_rows();
    let n_cols = test_view.n_cols();
    let num_outputs = ensemble.num_outputs();
    let raw_preds = ensemble.predict_block(test_view.into(), true, pool_nt)?;

    let exp_lin = TreeShapExplainer::from_background_cover(
        ensemble,
        bg_view.into(),
        TreeShapConfig::new()
            .with_algorithm(TreeShapAlgorithm::Linear)
            .with_threads(pool_nt.num_threads()),
        pool_nt,
    )?;
    let exp_pd = TreeShapExplainer::from_background_cover(
        ensemble,
        bg_view.into(),
        TreeShapConfig::new()
            .with_algorithm(TreeShapAlgorithm::PathDependent)
            .with_threads(pool_nt.num_threads()),
        pool_nt,
    )?;

    run_dual_shap_audit(
        model_id,
        family,
        "bg-cover-linear+pd",
        ensemble.num_trees(),
        num_outputs,
        n_cols,
        n_rows,
        test_view,
        &raw_preds,
        &exp_lin,
        &exp_pd,
        false,
        repeats,
        pool_1t,
        pool_nt,
    )
}

#[allow(clippy::too_many_arguments)]
fn run_dual_shap_audit(
    model_id: &str,
    family: &str,
    explainer_kind: &str,
    num_trees: usize,
    num_outputs: usize,
    n_cols: usize,
    n_rows: usize,
    test_view: RowMajorView<'_, f32>,
    raw_preds: &[f64],
    exp_lin: &TreeShapExplainer,
    exp_pd: &TreeShapExplainer,
    check_multiclass_zero_sum: bool,
    repeats: usize,
    pool_1t: &ThreadPool,
    pool_nt: &ThreadPool,
) -> arborsum::Result<M7CrossModelEntry> {
    let layout = ShapOutputLayout {
        n_rows,
        n_features: n_cols,
    };
    let buf_len = layout.checked_multi_output_buffer_len(num_outputs)?;
    let mut phi_lin_1t = vec![0.0_f64; buf_len];
    let mut phi_lin_nt = vec![0.0_f64; buf_len];
    let mut phi_pd_nt = vec![0.0_f64; buf_len];

    let mut ws_lin_1t = exp_lin.allocate_workspace(1)?;
    let mut ws_lin_nt = exp_lin.allocate_workspace(pool_nt.num_threads())?;
    let mut ws_pd_nt = exp_pd.allocate_workspace(pool_nt.num_threads())?;

    exp_lin.explain_block_with_workspace_into(
        test_view.into(),
        &mut phi_lin_1t,
        &mut ws_lin_1t,
        pool_1t,
    )?;
    let (_, lin_nt_ms) = time_repeated_op(repeats, || {
        exp_lin.explain_block_with_workspace_into(
            black_box(test_view.into()),
            black_box(&mut phi_lin_nt),
            &mut ws_lin_nt,
            pool_nt,
        )?;
        black_box(phi_lin_nt[0]);
        Ok(())
    })?;
    exp_pd.explain_block_with_workspace_into(
        test_view.into(),
        &mut phi_pd_nt,
        &mut ws_pd_nt,
        pool_nt,
    )?;

    assert_f64_slice_bit_exact("m7::cross_model::1t_vs_nt", &phi_lin_1t, &phi_lin_nt)?;
    let eff_lin = max_efficiency_residual(&phi_lin_nt, raw_preds, n_rows, n_cols, num_outputs);
    let eff_pd = max_efficiency_residual(&phi_pd_nt, raw_preds, n_rows, n_cols, num_outputs);
    let efficiency_max_residual = eff_lin.max(eff_pd);
    let linear_vs_pd = max_abs_diff_f64(&phi_lin_nt, &phi_pd_nt);

    if efficiency_max_residual >= M7_EFFICIENCY_TOL {
        return Err(ArborError::InvalidData {
            context: "m7::cross_model::efficiency",
            reason: format!(
                "{model_id}: efficiency residual {efficiency_max_residual:e} >= {M7_EFFICIENCY_TOL:e}"
            ),
        });
    }
    if linear_vs_pd >= M7_LINEAR_PD_PARITY_TOL {
        return Err(ArborError::InvalidData {
            context: "m7::cross_model::linear_vs_pd",
            reason: format!(
                "{model_id}: linear vs pd diff {linear_vs_pd:e} >= {M7_LINEAR_PD_PARITY_TOL:e}"
            ),
        });
    }

    let multiclass_zero_sum_residual = if check_multiclass_zero_sum {
        let mut max_zs = 0.0_f64;
        for r in 0..n_rows {
            for j in 0..n_cols {
                let sum_c: f64 = (0..num_outputs)
                    .map(|c| phi_lin_nt[(r * num_outputs + c) * (n_cols + 1) + j])
                    .sum();
                max_zs = max_zs.max(sum_c.abs());
            }
        }
        if max_zs >= M7_EFFICIENCY_TOL {
            return Err(ArborError::InvalidData {
                context: "m7::cross_model::multiclass_zero_sum",
                reason: format!(
                    "{model_id}: sum_c phi residual {max_zs:e} >= {M7_EFFICIENCY_TOL:e}"
                ),
            });
        }
        Some(max_zs)
    } else {
        None
    };

    Ok(M7CrossModelEntry {
        model_id: model_id.to_string(),
        family: family.to_string(),
        explainer_kind: explainer_kind.to_string(),
        num_trees,
        num_outputs,
        n_cols,
        n_rows,
        explain_us_per_row: (lin_nt_ms * 1_000.0) / (n_rows as f64),
        efficiency_max_residual,
        linear_vs_path_dep_max_diff: Some(linear_vs_pd),
        multiclass_zero_sum_residual,
        zero_ulp_1t_vs_nt: true,
        passed: true,
    })
}

#[allow(clippy::too_many_arguments)]
fn audit_interventional_ensemble(
    model_id: &str,
    family: &str,
    ensemble: &TreeEnsemble,
    bg_view: RowMajorView<'_, f32>,
    test_view: RowMajorView<'_, f32>,
    repeats: usize,
    pool_1t: &ThreadPool,
    pool_nt: &ThreadPool,
) -> arborsum::Result<M7CrossModelEntry> {
    let n_rows = test_view.n_rows();
    let n_cols = test_view.n_cols();
    let num_outputs = ensemble.num_outputs();
    let raw_preds = ensemble.predict_block(test_view.into(), true, pool_nt)?;

    let int_exp = InterventionalTreeShapExplainer::new(
        ensemble,
        bg_view.into(),
        ParallelismConfig::new().with_threads(pool_nt.num_threads()),
    )?;
    let layout = ShapOutputLayout {
        n_rows,
        n_features: n_cols,
    };
    let buf_len = layout.checked_multi_output_buffer_len(num_outputs)?;
    let mut phi_1t = vec![0.0_f64; buf_len];
    let mut phi_nt = vec![0.0_f64; buf_len];
    let mut ws_1t = int_exp.allocate_workspace(1)?;
    let mut ws_nt = int_exp.allocate_workspace(pool_nt.num_threads())?;

    int_exp.explain_block_with_workspace_into(
        test_view.into(),
        &mut phi_1t,
        &mut ws_1t,
        pool_1t,
    )?;
    let (_, nt_ms) = time_repeated_op(repeats, || {
        int_exp.explain_block_with_workspace_into(
            black_box(test_view.into()),
            black_box(&mut phi_nt),
            &mut ws_nt,
            pool_nt,
        )?;
        black_box(phi_nt[0]);
        Ok(())
    })?;

    assert_f64_slice_bit_exact("m7::cross_model::interventional_1t_vs_nt", &phi_1t, &phi_nt)?;
    let eff = max_efficiency_residual(&phi_nt, &raw_preds, n_rows, n_cols, num_outputs);
    if eff >= M7_EFFICIENCY_TOL {
        return Err(ArborError::InvalidData {
            context: "m7::cross_model::interventional_efficiency",
            reason: format!("{model_id}: efficiency residual {eff:e} >= {M7_EFFICIENCY_TOL:e}"),
        });
    }

    Ok(M7CrossModelEntry {
        model_id: model_id.to_string(),
        family: family.to_string(),
        explainer_kind: "interventional".to_string(),
        num_trees: ensemble.num_trees(),
        num_outputs,
        n_cols,
        n_rows,
        explain_us_per_row: (nt_ms * 1_000.0) / (n_rows as f64),
        efficiency_max_residual: eff,
        linear_vs_path_dep_max_diff: None,
        multiclass_zero_sum_residual: None,
        zero_ulp_1t_vs_nt: true,
        passed: true,
    })
}

// ============================================================================
// Deterministic Depth-Controlled Tree Builder & Synthetic Generators
// ============================================================================

#[derive(Clone, Copy)]
struct BuildNode {
    is_leaf: bool,
    feature: u32,
    threshold: f64,
    default_left: bool,
    left_child: usize,
    right_child: usize,
    leaf_value: f64,
    sample_count: u32,
    sum_hess: f64,
}

fn build_complete_subtree(
    depth_remaining: u32,
    n_cols: usize,
    leaf_scale: f64,
    rng: &mut Xoshiro256PlusPlus,
    nodes: &mut Vec<BuildNode>,
) -> usize {
    if depth_remaining == 0 {
        let count = 10 + (rng.next_u64() % 40) as u32;
        let idx = nodes.len();
        nodes.push(BuildNode {
            is_leaf: true,
            feature: 0,
            threshold: 0.0,
            default_left: true,
            left_child: 0,
            right_child: 0,
            leaf_value: (rng.next_f64() * 2.0 - 1.0) * leaf_scale,
            sample_count: count,
            sum_hess: f64::from(count),
        });
        return idx;
    }
    let idx = nodes.len();
    nodes.push(BuildNode {
        is_leaf: false,
        feature: rng.next_usize_below(n_cols) as u32,
        threshold: rng.next_f64() * 2.0 - 1.0,
        default_left: (rng.next_u64() & 1) == 0,
        left_child: 0,
        right_child: 0,
        leaf_value: 0.0,
        sample_count: 0,
        sum_hess: 0.0,
    });
    let lc = build_complete_subtree(depth_remaining - 1, n_cols, leaf_scale, rng, nodes);
    let rc = build_complete_subtree(depth_remaining - 1, n_cols, leaf_scale, rng, nodes);
    let sc = nodes[lc]
        .sample_count
        .saturating_add(nodes[rc].sample_count);
    let sh = nodes[lc].sum_hess + nodes[rc].sum_hess;
    nodes[idx].left_child = lc;
    nodes[idx].right_child = rc;
    nodes[idx].sample_count = sc;
    nodes[idx].sum_hess = sh;
    idx
}

fn build_spined_depth_subtree(
    depth_remaining: u32,
    core_depth: u32,
    n_cols: usize,
    leaf_scale: f64,
    rng: &mut Xoshiro256PlusPlus,
    nodes: &mut Vec<BuildNode>,
) -> usize {
    if depth_remaining <= core_depth {
        return build_complete_subtree(depth_remaining, n_cols, leaf_scale, rng, nodes);
    }
    let idx = nodes.len();
    let deep_on_left = (rng.next_u64() & 1) == 0;
    nodes.push(BuildNode {
        is_leaf: false,
        feature: rng.next_usize_below(n_cols) as u32,
        threshold: rng.next_f64() * 2.0 - 1.0,
        default_left: (rng.next_u64() & 1) == 0,
        left_child: 0,
        right_child: 0,
        leaf_value: 0.0,
        sample_count: 0,
        sum_hess: 0.0,
    });
    let side_depth = if depth_remaining <= core_depth + 3 {
        1
    } else {
        0
    };
    let (lc, rc) = if deep_on_left {
        let deep = build_spined_depth_subtree(
            depth_remaining - 1,
            core_depth,
            n_cols,
            leaf_scale,
            rng,
            nodes,
        );
        let side = build_complete_subtree(side_depth, n_cols, leaf_scale, rng, nodes);
        (deep, side)
    } else {
        let side = build_complete_subtree(side_depth, n_cols, leaf_scale, rng, nodes);
        let deep = build_spined_depth_subtree(
            depth_remaining - 1,
            core_depth,
            n_cols,
            leaf_scale,
            rng,
            nodes,
        );
        (side, deep)
    };
    let sc = nodes[lc]
        .sample_count
        .saturating_add(nodes[rc].sample_count);
    let sh = nodes[lc].sum_hess + nodes[rc].sum_hess;
    nodes[idx].left_child = lc;
    nodes[idx].right_child = rc;
    nodes[idx].sample_count = sc;
    nodes[idx].sum_hess = sh;
    idx
}

fn compile_build_nodes_to_flat_tree(
    n_cols: usize,
    build_nodes: &[BuildNode],
    root: usize,
) -> arborsum::Result<FlatTree> {
    struct BfsItem {
        build_idx: usize,
        parent_bfs: u32,
        depth: u8,
    }
    let mut queue = Vec::with_capacity(build_nodes.len());
    let mut flat_nodes = Vec::with_capacity(build_nodes.len());
    let mut stats = Vec::with_capacity(build_nodes.len());
    queue.push(BfsItem {
        build_idx: root,
        parent_bfs: LEAF_NODE_INDEX,
        depth: 0,
    });

    let mut head = 0usize;
    let mut next_leaf_id = 0u32;
    while head < queue.len() {
        let item = &queue[head];
        let bfs_idx = head as u32;
        let b_idx = item.build_idx;
        let parent_bfs = item.parent_bfs;
        let depth = item.depth;
        head += 1;

        let bn = build_nodes[b_idx];
        if bn.is_leaf {
            let lid = next_leaf_id;
            next_leaf_id += 1;
            flat_nodes.push(TreeNode::leaf(bn.leaf_value, lid, depth));
            stats.push(TreeNodeStat {
                sum_hess: bn.sum_hess,
                base_value: bn.leaf_value,
                split_gain: 0.0,
                sample_count: bn.sample_count,
                parent: parent_bfs,
            });
        } else {
            let lc_bfs = queue.len() as u32;
            queue.push(BfsItem {
                build_idx: bn.left_child,
                parent_bfs: bfs_idx,
                depth: depth.saturating_add(1),
            });
            let rc_bfs = queue.len() as u32;
            queue.push(BfsItem {
                build_idx: bn.right_child,
                parent_bfs: bfs_idx,
                depth: depth.saturating_add(1),
            });
            flat_nodes.push(TreeNode::numerical_split(
                bn.feature,
                bn.threshold,
                lc_bfs,
                rc_bfs,
                bn.default_left,
                depth,
            ));
            stats.push(TreeNodeStat {
                sum_hess: bn.sum_hess,
                base_value: 0.0,
                split_gain: 1.0,
                sample_count: bn.sample_count,
                parent: parent_bfs,
            });
        }
    }

    FlatTree::try_new(n_cols, &flat_nodes, Some(stats), Vec::new())
}

fn build_depth_controlled_ensemble(
    n_cols: usize,
    num_trees: usize,
    target_depth: u32,
    seed: u64,
) -> arborsum::Result<TreeEnsemble> {
    let mut rng = Xoshiro256PlusPlus::from_seed(seed);
    let mut trees = Vec::with_capacity(num_trees);
    let leaf_scale = 1.0 / (num_trees as f64);
    let mut build_nodes = Vec::with_capacity(140);

    for _ in 0..num_trees {
        build_nodes.clear();
        let root = if target_depth <= 6 {
            build_complete_subtree(target_depth, n_cols, leaf_scale, &mut rng, &mut build_nodes)
        } else {
            build_spined_depth_subtree(
                target_depth,
                5,
                n_cols,
                leaf_scale,
                &mut rng,
                &mut build_nodes,
            )
        };
        trees.push(compile_build_nodes_to_flat_tree(
            n_cols,
            &build_nodes,
            root,
        )?);
    }

    TreeEnsemble::try_new(n_cols, vec![0.25], PostTransform::Identity, trees)
}

fn generate_shap_probe_matrix(n_rows: usize, n_cols: usize, seed: u64) -> Vec<f32> {
    let mut rng = Xoshiro256PlusPlus::from_seed(seed);
    let mut x = vec![0.0_f32; n_rows * n_cols];
    for (idx, slot) in x.iter_mut().enumerate() {
        *slot = if idx.is_multiple_of(97) {
            f32::NAN
        } else {
            (rng.next_f64() * 2.4 - 1.2) as f32
        };
    }
    x
}

fn generate_multiclass_blobs(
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
        let (z0, z1) = rng.next_normal_pair();
        x[r * n_cols] = (2.5 * angle.cos() + 0.65 * z0) as f32;
        x[r * n_cols + 1] = (2.5 * angle.sin() + 0.65 * z1) as f32;
        for c in 2..n_cols {
            let (zn, _) = rng.next_normal_pair();
            x[r * n_cols + c] = zn as f32;
        }
        y[r] = cls as f32;
    }
    (x, y)
}

fn generate_isolation_outliers(n_rows: usize, n_cols: usize, seed: u64) -> (Vec<f32>, Vec<bool>) {
    let mut rng = Xoshiro256PlusPlus::from_seed(seed);
    let n_outliers = (n_rows / 20).max(1);
    let n_inliers = n_rows.saturating_sub(n_outliers);
    let mut x = vec![0.0_f32; n_rows * n_cols];
    let mut labels = vec![false; n_rows];

    for r in 0..n_inliers {
        for c in 0..n_cols {
            let (z, _) = rng.next_normal_pair();
            x[r * n_cols + c] = z as f32;
        }
    }
    for (offset, label_slot) in labels.iter_mut().enumerate().skip(n_inliers) {
        *label_slot = true;
        for c in 0..n_cols {
            let (z, _) = rng.next_normal_pair();
            let sign = if (offset + c).is_multiple_of(2) {
                1.0
            } else {
                -1.0
            };
            x[offset * n_cols + c] = (sign * 6.0 + 0.3 * z) as f32;
        }
    }
    (x, labels)
}

// ============================================================================
// Perf Stat Subprocess Helper & Numerical Helpers
// ============================================================================

fn collect_m7_perf_stat(
    config: &M7BenchConfig,
    effective_threads: usize,
    worker_spec: String,
) -> arborsum::Result<Option<PerfStatSummary>> {
    let Ok(exe) = std::env::current_exe() else {
        return Ok(None);
    };
    let opts = CommandRunOptions {
        pin_cpus: config.pin_cpus.clone(),
        perf_stat: true,
        measure_rss_via_time: true,
        scratch_dir: None,
    };
    let mut args = vec![
        "bench-m7".to_string(),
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
        "--perf-worker".to_string(),
        worker_spec.clone(),
    ];
    if config.is_smoke() {
        args.push("--smoke".to_string());
    }
    let outcome = run_monitored_command(&exe, &args, &opts)?;
    if !outcome.status.success() {
        return Err(ArborError::InvalidData {
            context: "collect_m7_perf_stat",
            reason: format!(
                "perf-worker '{worker_spec}' failed ({}): {}",
                outcome.status,
                outcome.stderr.trim()
            ),
        });
    }
    Ok(outcome.perf)
}

fn time_repeated_op<T, F>(repeats: usize, mut op: F) -> arborsum::Result<(T, f64)>
where
    F: FnMut() -> arborsum::Result<T>,
{
    let mut times_ms = Vec::with_capacity(repeats);
    let mut last = None;
    for _ in 0..repeats {
        let t0 = Instant::now();
        let val = op()?;
        let dt = t0.elapsed().as_secs_f64() * 1_000.0;
        times_ms.push(dt);
        last = Some(val);
    }
    let val = last.ok_or_else(|| ArborError::InvalidData {
        context: "m7::time_repeated_op",
        reason: "repeats must be >= 1".to_string(),
    })?;
    Ok((val, median_f64(&mut times_ms)?))
}

fn median_f64(samples: &mut [f64]) -> arborsum::Result<f64> {
    if samples.is_empty() {
        return Err(ArborError::InvalidData {
            context: "m7::median_f64",
            reason: "empty timing sample slice".to_string(),
        });
    }
    samples.sort_by(f64::total_cmp);
    let mid = samples.len() / 2;
    if samples.len().is_multiple_of(2) {
        Ok(0.5 * (samples[mid - 1] + samples[mid]))
    } else {
        Ok(samples[mid])
    }
}

fn split_train_row_count(n_rows: usize, train_fraction: f64) -> usize {
    ((n_rows as f64) * train_fraction)
        .round()
        .clamp(1.0, (n_rows.saturating_sub(1)).max(1) as f64) as usize
}

fn max_abs_diff_f64(a: &[f64], b: &[f64]) -> f64 {
    a.iter()
        .zip(b.iter())
        .fold(0.0_f64, |acc, (&x, &y)| acc.max((x - y).abs()))
}

fn max_efficiency_residual(
    shap_values: &[f64],
    raw_preds: &[f64],
    n_rows: usize,
    n_cols: usize,
    num_outputs: usize,
) -> f64 {
    let stride = n_cols + 1;
    let mut max_err = 0.0_f64;
    for r in 0..n_rows {
        for k in 0..num_outputs {
            let base = (r * num_outputs + k) * stride;
            let sum: f64 = shap_values[base..base + stride].iter().sum();
            let pred = raw_preds[r * num_outputs + k];
            max_err = max_err.max((sum - pred).abs());
        }
    }
    max_err
}

fn assert_f64_slice_bit_exact(
    context: &'static str,
    lhs: &[f64],
    rhs: &[f64],
) -> arborsum::Result<()> {
    if lhs.len() != rhs.len() {
        return Err(ArborError::ShapeMismatch {
            context,
            expected: lhs.len(),
            actual: rhs.len(),
        });
    }
    for (idx, (&a, &b)) in lhs.iter().zip(rhs.iter()).enumerate() {
        if a.to_bits() != b.to_bits() {
            return Err(ArborError::InvalidData {
                context,
                reason: format!(
                    "0-ULP mismatch at index {idx}: lhs={a:?} (0x{:016x}) vs rhs={b:?} (0x{:016x})",
                    a.to_bits(),
                    b.to_bits()
                ),
            });
        }
    }
    Ok(())
}

fn classification_accuracy_from_proba(
    targets: &[f32],
    probs: &[f64],
    num_classes: usize,
) -> arborsum::Result<f64> {
    if targets.is_empty() {
        return Err(ArborError::InvalidData {
            context: "m7::classification_accuracy_from_proba",
            reason: "empty targets".to_string(),
        });
    }
    let expected =
        targets
            .len()
            .checked_mul(num_classes)
            .ok_or_else(|| ArborError::InvalidData {
                context: "m7::classification_accuracy_from_proba",
                reason: "n_rows * num_classes overflow".to_string(),
            })?;
    if probs.len() != expected {
        return Err(ArborError::ShapeMismatch {
            context: "m7::classification_accuracy_from_proba",
            expected,
            actual: probs.len(),
        });
    }
    let mut correct = 0usize;
    for (r, &y) in targets.iter().enumerate() {
        let row = &probs[r * num_classes..(r + 1) * num_classes];
        let mut best_k = 0usize;
        let mut best_p = f64::NEG_INFINITY;
        for (k, &p) in row.iter().enumerate() {
            if !p.is_finite() {
                return Err(ArborError::InvalidFloat {
                    context: "m7::classification_accuracy_from_proba",
                    index: r * num_classes + k,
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
    Ok((correct as f64) / (targets.len() as f64))
}

fn compute_roc_auc(scores: &[f64], is_pos: &[bool]) -> arborsum::Result<f64> {
    if scores.len() != is_pos.len() || scores.is_empty() {
        return Err(ArborError::ShapeMismatch {
            context: "m7::compute_roc_auc",
            expected: is_pos.len(),
            actual: scores.len(),
        });
    }
    let mut pairs: Vec<(f64, bool)> = scores.iter().copied().zip(is_pos.iter().copied()).collect();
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
    if n_pos == 0 || n_neg == 0 {
        return Err(ArborError::InvalidData {
            context: "m7::compute_roc_auc",
            reason: "ROC-AUC requires both positive and negative samples".to_string(),
        });
    }
    Ok((rank_sum - ((n_pos * (n_pos + 1)) as f64) * 0.5) / ((n_pos * n_neg) as f64))
}

// ============================================================================
// GitHub-Flavored Markdown Report Renderer
// ============================================================================

/// Renders an [`M7BenchReport`] as a deterministic GitHub-Flavored Markdown report.
pub fn render_m7_bench_markdown(report: &M7BenchReport) -> String {
    let mut out = String::new();
    let _ = writeln!(
        out,
        "# ArborSum M7 Forest Ensembles & TreeSHAP Benchmark Report\n"
    );
    let _ = writeln!(out, "- **ArborSum version:** `{}`", report.arborsum_version);
    let _ = writeln!(out, "- **Suite:** `{}`", report.suite);
    let _ = writeln!(
        out,
        "- **Scale:** `{}` (smoke={})",
        report.scale, report.smoke
    );
    let _ = writeln!(
        out,
        "- **Threads:** {} (requested: {}, online CPUs: {}, AVX2: {})",
        report.effective_threads,
        report
            .requested_threads
            .map_or_else(|| "auto".to_string(), |t| t.to_string()),
        report.topology.online_cpus.len(),
        report.avx2_available
    );
    let _ = writeln!(
        out,
        "- **Repeats:** {} | **Seed:** `{}` | **Pin CPUs:** `{}`\n",
        report.effective_repeats,
        report.seed,
        report.pin_cpus.as_deref().unwrap_or("none")
    );

    if !report.forest.is_empty() {
        let _ = writeln!(
            out,
            "## Suite 1: Forest Ensembles Throughput, OOB Parity, & Scaling (`forest`)\n"
        );
        let _ = writeln!(
            out,
            "| Workload | Model | Train | Trees | Fit 1T (ms) | Fit NT (ms) | Scaling | Trees/s (NT) | Pred NT (Mrows/s) | Test Metric | OOB | |OOB-Test| | 1T==NT | IPC |\n\
             | :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | :--- | ---: | ---: | :---: | ---: |"
        );
        for e in &report.forest {
            let oob = e
                .oob_metric
                .map_or_else(|| "—".to_string(), |v| format!("{v:.4}"));
            let oob_diff = e
                .oob_test_abs_diff
                .map_or_else(|| "—".to_string(), |v| format!("{v:.4}"));
            let ipc = e
                .perf_stat
                .as_ref()
                .and_then(|p| p.derived.ipc)
                .map_or_else(|| "—".to_string(), |v| format!("{v:.2}"));
            let _ = writeln!(
                out,
                "| `{}` | `{}` | {} | {} | {:.2} | {:.2} | {:.2}x | {:.1} | {:.2} | {}={:.4} | {} | {} | {} | {} |",
                e.workload,
                e.model,
                e.n_train,
                e.num_trees,
                e.fit_1t_ms,
                e.fit_nt_ms,
                e.fit_scaling_speedup,
                e.trees_per_sec_nt,
                e.predict_nt_mrows_per_sec,
                e.metric_name,
                e.test_metric,
                oob,
                oob_diff,
                if e.zero_ulp_1t_vs_nt { "yes" } else { "no" },
                ipc
            );
        }
        out.push('\n');
    }

    if !report.shap_scaling.is_empty() {
        let _ = writeln!(
            out,
            "## Suite 2: TreeSHAP Depth Scaling (`O(TLD^2)` Path-Dependent vs `O(TLD)` Gauss-Legendre Linear)\n"
        );
        let _ = writeln!(
            out,
            "| Depth | Trees | Leaves | Rows | Linear 1T (us/r) | Linear NT (us/r) | PD NT (us/r) | Speedup (NT) | Lin Scale | Max Diff | Eff Res | 1T==NT | IPC (Lin/PD) |\n\
             | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | :---: | :--- |"
        );
        for e in &report.shap_scaling {
            let ipc_lin = e
                .perf_stat_linear
                .as_ref()
                .and_then(|p| p.derived.ipc)
                .map_or_else(|| "—".to_string(), |v| format!("{v:.2}"));
            let ipc_pd = e
                .perf_stat_path_dep
                .as_ref()
                .and_then(|p| p.derived.ipc)
                .map_or_else(|| "—".to_string(), |v| format!("{v:.2}"));
            let eff = e
                .efficiency_max_residual_linear
                .max(e.efficiency_max_residual_pd);
            let _ = writeln!(
                out,
                "| {} | {} | {} | {} | {:.2} | {:.2} | {:.2} | {:.2}x | {:.2}x | {:.2e} | {:.2e} | {} | {}/{} |",
                e.depth,
                e.num_trees,
                e.leaves_per_tree,
                e.n_rows,
                e.linear_1t_us_per_row,
                e.linear_nt_us_per_row,
                e.path_dep_nt_us_per_row,
                e.linear_vs_path_dep_speedup_nt,
                e.linear_scaling_speedup,
                e.max_abs_diff_linear_vs_pd,
                eff,
                if e.zero_ulp_1t_vs_nt { "yes" } else { "no" },
                ipc_lin,
                ipc_pd
            );
        }
        out.push('\n');
    }

    if !report.cross_model.is_empty() {
        let _ = writeln!(
            out,
            "## Suite 3: Universal `&TreeEnsemble` Cross-Model Explainability Audit (`cross-model`)\n"
        );
        let _ = writeln!(
            out,
            "| Model ID | Family | Explainer | Trees | Outputs | Rows | Latency (us/r) | Eff Residual | Lin vs PD | Sum_c Zero-Sum | 1T==NT | Status |\n\
             | :--- | :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | :---: | :---: |"
        );
        for e in &report.cross_model {
            let lin_pd = e
                .linear_vs_path_dep_max_diff
                .map_or_else(|| "—".to_string(), |v| format!("{v:.2e}"));
            let zs = e
                .multiclass_zero_sum_residual
                .map_or_else(|| "—".to_string(), |v| format!("{v:.2e}"));
            let _ = writeln!(
                out,
                "| `{}` | `{}` | `{}` | {} | {} | {} | {:.2} | {:.2e} | {} | {} | {} | {} |",
                e.model_id,
                e.family,
                e.explainer_kind,
                e.num_trees,
                e.num_outputs,
                e.n_rows,
                e.explain_us_per_row,
                e.efficiency_max_residual,
                lin_pd,
                zs,
                if e.zero_ulp_1t_vs_nt { "yes" } else { "no" },
                if e.passed { "PASS" } else { "FAIL" }
            );
        }
        out.push('\n');
    }

    out
}
