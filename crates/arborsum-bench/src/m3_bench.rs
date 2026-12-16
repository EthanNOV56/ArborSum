//! Milestone M3 histogram micro-kernels, C++ oracle parity, and CPU inference latency benchmarks.
//!
//! `m3_bench` is implemented entirely in safe Rust (`#![forbid(unsafe_code)]`) and provides
//! three reproducible benchmark suites exposed via `arborsum-bench bench-m3`:
//!
//! 1. **Histogram Micro-Kernels (`micro-kernels`)**:
//!    - Head-to-head [`KernelBackend::Scalar`] vs [`KernelBackend::Avx2`] throughput (`Mrows/s` /
//!      `Mbins/s`, `GB/s`, speedup ratio, and strict `0`-ULP bitwise `assert_eq!` parity) across:
//!      - `hist_dense_contiguous_uniform`
//!      - `hist_dense_contiguous_heavy_dup` (`80%` repeated bin `0`, isolating 4-buffer unrolling)
//!      - `hist_dense_indexed_32k` (pre-gathered [`OrderedGradBuf`] + AVX2 software prefetch)
//!      - `hist_sparse_95pct` & `hist_sparse_99_5pct` (`SparseU8` + `O(1)` `most_freq_bin` vs `DenseU8`)
//!      - `hist_subtract_100f_x_256b` (`25,600`-bin guarded subtraction) and `hist_merge_100f_x_256b`
//! 2. **End-to-End GBDT & C++ Differential Oracle Parity (`oracle-parity`)**:
//!    - Evaluates the four numerical canonical workloads (`DenseRegression`, `DenseBinary`,
//!      `StreamingQuantPanel`, `WideSparseEfb`) on identical `80% / 20%` train/test splits across
//!      `arborsum-leafwise` (phase-isolated `quantize_ms`, `boost_ms`, `train_total_ms`,
//!      `predict_ms`, `peak_rss_kb`, optional `--perf-stat`, and `1T == NT` bit-exact determinism
//!      verification), optional `arborsum-depthwise` (`--include-depthwise`), `lightgbm-col`,
//!      `lightgbm-row`, `xgboost-lossguide`, and optional `xgboost-depthwise`.
//!    - Reports held-out ground-truth metrics (`RMSE` / `R^2` or `LogLoss` / `Accuracy`) and
//!      pairwise [`ParityMetrics`] (`max_abs_diff`, `mean_abs_diff`, `rmse`, `pearson_r`,
//!      `spearman_rho`).
//! 3. **CPU Inference Latency & Batch Scaling (`inference-latency`)**:
//!    - Trains `50`-tree and `200`-tree `num_leaves = 31` models (`50` trees in `--smoke`) on
//!      `DenseRegression` and measures single-row `predict_row_f32` / `predict_row_f64` latency
//!      (`p50`, `p95`, `p99` in `ns/row`) plus zero-allocation batch `predict_row_major_f32_into`
//!      (`1T` vs `NT` `Mrows/s`, `ns/row`, scaling speedup, and `0`-ULP `1T == NT` & `single == batch`
//!      verification).

#![forbid(unsafe_code)]

use std::collections::BTreeMap;
use std::ffi::OsStr;
use std::fmt::Write as _;
use std::hint::black_box;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicU64, Ordering};
use std::time::Instant;

use arborsum::{
    BoostingConfig, FitOptions, GbdtBooster, GbdtModel, ObjectiveSpec, RowMajorView,
    TreeGrowthConfig, TreeGrowthPolicy,
};
use arborsum_core::config::{MAX_DEPTH_WISE_DEPTH, MAX_LEAF_WISE_DEPTH, MAX_LEAF_WISE_LEAVES};
use arborsum_core::{
    AlignedVec, ArborError, BinningConfig, CpuTopology, DEFAULT_SPIN_ITERS, DeterminismConfig,
    FeatureColumn, GradHess, HistBin, KernelBackend, OrderedGradBuf, ParallelMode,
    ParallelismConfig, QuantizedDataset, RegularizationConfig, Result, SplitMix64,
    SubtractionStatus, SyntheticDataset, SyntheticSpec, ThreadPool, WorkloadKind, WorkloadScale,
    build_histogram_dense_u8_contiguous, build_histogram_dense_u8_indexed,
    build_histogram_sparse_contiguous, gather_ordered_grads, is_avx2_available, merge_histograms,
    subtract_histograms,
};
use serde::{Deserialize, Serialize};

use crate::csv_io::{read_predictions_file, write_dataset_csv_file};
use crate::m1_bench::{LatencyStats, TopologySummary};
use crate::oracle::{
    DEFAULT_LIGHTGBM_EXE, DEFAULT_XGBOOST_EXE, ENV_LIGHTGBM_BIN, ENV_XGBOOST_BIN, GroundTruthEval,
    ResolvedBinary, XgbPhaseMetrics, resolve_oracle_binary_with, scale_slug,
};
use crate::parity::{ParityMetrics, compute_parity, eval_binary_metrics, eval_regression_metrics};
use crate::perf::{
    CommandRunOptions, PerfAvailability, PerfStatSummary, probe_perf_availability,
    read_self_peak_rss_kb, run_monitored_command, validate_cpu_list,
};

/// The four canonical numerical workloads supported by Milestone M3 GBDT training.
pub const M3_NUMERICAL_WORKLOADS: [WorkloadKind; 4] = [
    WorkloadKind::DenseRegression,
    WorkloadKind::DenseBinary,
    WorkloadKind::StreamingQuantPanel,
    WorkloadKind::WideSparseEfb,
];

/// Deterministic master seed for Milestone M3 micro-kernel datasets.
const M3_MICRO_SEED: u64 = 0xD1B5_4A32_D192_ED03;

const FNV1A_OFFSET: u64 = 0xcbf2_9ce4_8422_2325;
const FNV1A_PRIME: u64 = 0x0000_0100_0000_01b3;

/// Logical bytes read per row for contiguous dense histogram accumulation (`1B bin + 8B GradHess`).
const DENSE_CONTIG_BYTES_PER_ROW: usize = 9;
/// Logical bytes read per row for indexed dense histogram accumulation (`4B idx + 1B bin + 8B GradHess`).
const DENSE_INDEXED_BYTES_PER_ROW: usize = 13;
/// Logical bytes moved per bin for guarded subtraction or merge (`3 * (16B HistBin + 4B u32)`).
const HIST_BIN_OP_BYTES_PER_BIN: usize = 60;
/// Number of bins in the `100` features x `256` bins subtraction/merge micro-benchmark.
const SUBTRACT_BENCH_BINS: usize = 100 * 256;

static M3_WORKDIR_NONCE: AtomicU64 = AtomicU64::new(0);

/// Benchmark suite selector for `arborsum-bench bench-m3`.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "kebab-case")]
pub enum M3Suite {
    /// Run all three Milestone M3 suites (`micro-kernels`, `oracle-parity`, `inference-latency`).
    #[default]
    All,
    /// Run only the scalar vs AVX2 and sparse vs dense histogram micro-kernel suite.
    MicroKernels,
    /// Run only the end-to-end ArborSum vs LightGBM / XGBoost parity and timing suite.
    OracleParity,
    /// Run only the single-row latency and zero-alloc batch CPU inference scaling suite.
    InferenceLatency,
}

impl M3Suite {
    /// Canonical kebab-case CLI/report identifier.
    #[must_use]
    pub const fn slug(self) -> &'static str {
        match self {
            Self::All => "all",
            Self::MicroKernels => "micro-kernels",
            Self::OracleParity => "oracle-parity",
            Self::InferenceLatency => "inference-latency",
        }
    }

    #[inline]
    const fn includes_micro_kernels(self) -> bool {
        matches!(self, Self::All | Self::MicroKernels)
    }

    #[inline]
    const fn includes_oracle_parity(self) -> bool {
        matches!(self, Self::All | Self::OracleParity)
    }

    #[inline]
    const fn includes_inference_latency(self) -> bool {
        matches!(self, Self::All | Self::InferenceLatency)
    }
}

/// Dataset scale and iteration tier for `arborsum-bench bench-m3`.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "kebab-case")]
pub enum M3Scale {
    /// Fast smoke scale for CI and unit verification.
    Smoke,
    /// Medium scale for iterative benchmarking and C++ parity checks.
    #[default]
    Standard,
    /// Full scale for memory bandwidth, cache, and full-scale parity benchmarks.
    Full,
}

impl M3Scale {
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

impl From<WorkloadScale> for M3Scale {
    fn from(value: WorkloadScale) -> Self {
        match value {
            WorkloadScale::Smoke => Self::Smoke,
            WorkloadScale::Standard => Self::Standard,
            WorkloadScale::Full => Self::Full,
        }
    }
}

impl From<M3Scale> for WorkloadScale {
    fn from(value: M3Scale) -> Self {
        match value {
            M3Scale::Smoke => Self::Smoke,
            M3Scale::Standard => Self::Standard,
            M3Scale::Full => Self::Full,
        }
    }
}

/// Backend filter for M3 histogram micro-kernel benchmarks.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "kebab-case")]
pub enum M3BackendMode {
    /// Benchmark both [`KernelBackend::Scalar`] and [`KernelBackend::Avx2`] head-to-head
    /// (falling back to Scalar-only if AVX2 is unsupported on the host CPU).
    #[default]
    Both,
    /// Benchmark only [`KernelBackend::Scalar`] (plus `SparseU8` on sparse benchmarks).
    Scalar,
    /// Benchmark only [`KernelBackend::Avx2`] (returns an error if AVX2 is unavailable).
    Avx2,
}

impl M3BackendMode {
    /// Canonical kebab-case CLI/report identifier.
    #[must_use]
    pub const fn slug(self) -> &'static str {
        match self {
            Self::Both => "both",
            Self::Scalar => "scalar",
            Self::Avx2 => "avx2",
        }
    }

    #[inline]
    const fn run_scalar(self) -> bool {
        matches!(self, Self::Both | Self::Scalar)
    }

    #[inline]
    const fn run_avx2(self) -> bool {
        matches!(self, Self::Both | Self::Avx2)
    }
}

/// Engine variant executed in the Milestone M3 `oracle-parity` suite.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Serialize, Deserialize)]
#[serde(rename_all = "kebab-case")]
pub enum M3OracleEngine {
    /// ArborSum pure-Rust histogram GBDT (`TreeGrowthPolicy::LeafWise`).
    ArborsumLeafwise,
    /// ArborSum pure-Rust histogram GBDT (`TreeGrowthPolicy::DepthWise`).
    ArborsumDepthwise,
    /// LightGBM CLI with `force_col_wise=true`.
    LightgbmCol,
    /// LightGBM CLI with `force_row_wise=true`.
    LightgbmRow,
    /// `xgb_oracle` with `--grow-policy lossguide`.
    XgboostLossguide,
    /// `xgb_oracle` with `--grow-policy depthwise`.
    XgboostDepthwise,
}

impl M3OracleEngine {
    /// Stable kebab-case engine slug for reports and tables.
    #[must_use]
    pub const fn slug(self) -> &'static str {
        match self {
            Self::ArborsumLeafwise => "arborsum-leafwise",
            Self::ArborsumDepthwise => "arborsum-depthwise",
            Self::LightgbmCol => "lightgbm-col",
            Self::LightgbmRow => "lightgbm-row",
            Self::XgboostLossguide => "xgboost-lossguide",
            Self::XgboostDepthwise => "xgboost-depthwise",
        }
    }
}

/// Configuration for [`run_m3_bench`] and `arborsum-bench bench-m3`.
#[derive(Clone, Debug, PartialEq)]
pub struct M3BenchConfig {
    /// Selected benchmark suite (`all`, `micro-kernels`, `oracle-parity`, `inference-latency`).
    pub suite: M3Suite,
    /// Dataset scale tier (`--smoke` overrides this to [`M3Scale::Smoke`]).
    pub scale: M3Scale,
    /// Numerical workloads evaluated by `oracle-parity`.
    pub workloads: Vec<WorkloadKind>,
    /// Master deterministic PRNG seed for dataset generation and model training.
    pub seed: u64,
    /// Explicit thread count (`None` auto-detects L3-coherent cores via [`CpuTopology::detect`]).
    pub threads: Option<usize>,
    /// Busy-wait spin iterations before OS parking inside [`ThreadPool`].
    pub spin_iters: u32,
    /// Micro-kernel backend filter (`both`, `scalar`, `avx2`).
    pub backend: M3BackendMode,
    /// Fast smoke override (`true` forces [`M3Scale::Smoke`] and 50-tree inference only).
    pub smoke: bool,
    /// Boosting iterations for `oracle-parity` (default `50`).
    pub n_estimators: u32,
    /// Boosting learning rate (`eta`, default `0.1`).
    pub learning_rate: f64,
    /// Maximum leaves per tree for leaf-wise / `lossguide` growth (default `31`).
    pub num_leaves: u32,
    /// Maximum histogram bins per feature (default `255`).
    pub max_bin: u16,
    /// Optional explicit tree depth cap (`None` = unconstrained for leaf-wise, `6` for depth-wise).
    pub max_depth: Option<u32>,
    /// Minimum sample count per child leaf (`1` matches XGBoost's hessian-only eligibility).
    pub min_child_samples: u32,
    /// Minimum child Hessian sum (`min_sum_hessian_in_leaf` / `min_child_weight`, default `1.0`).
    pub min_child_weight: f64,
    /// L2 leaf weight regularization (`lambda_l2` / `reg_lambda`, default `1.0`).
    pub reg_lambda: f64,
    /// L1 leaf weight regularization (`lambda_l1` / `reg_alpha`, default `0.0`).
    pub reg_alpha: f64,
    /// Minimum split loss reduction (`min_gain_to_split` / `min_split_loss`, default `0.0`).
    pub min_split_gain: f64,
    /// Enable `deterministic = true` bit-exact `1T == NT` training mode (default `true`).
    pub deterministic: bool,
    /// Also evaluate `arborsum-depthwise` and `xgboost-depthwise` in `oracle-parity`.
    pub include_depthwise: bool,
    /// Fraction of rows assigned to the training split (`(0.0, 1.0)`, default `0.8`).
    pub train_fraction: f64,
    /// Optional CPU affinity list passed to `taskset -c <LIST>` outside `perf stat`.
    pub pin_cpus: Option<String>,
    /// Optional persistent working directory for oracle CSVs, models, and predictions.
    pub work_dir: Option<PathBuf>,
    /// Explicit LightGBM executable override (`--lightgbm-bin`).
    pub lightgbm_bin: Option<PathBuf>,
    /// Explicit `xgb_oracle` executable override (`--xgboost-bin`).
    pub xgboost_bin: Option<PathBuf>,
    /// Collect Linux `perf stat -x, --no-scale` hardware counters via isolated worker runs.
    pub perf_stat: bool,
    /// Return an explicit error if either LightGBM or `xgb_oracle` is unavailable.
    pub require_oracles: bool,
}

impl Default for M3BenchConfig {
    fn default() -> Self {
        Self {
            suite: M3Suite::All,
            scale: M3Scale::Standard,
            workloads: M3_NUMERICAL_WORKLOADS.to_vec(),
            seed: 42,
            threads: None,
            spin_iters: DEFAULT_SPIN_ITERS,
            backend: M3BackendMode::Both,
            smoke: false,
            n_estimators: 50,
            learning_rate: 0.1,
            num_leaves: 31,
            max_bin: 255,
            max_depth: None,
            min_child_samples: 1,
            min_child_weight: 1.0,
            reg_lambda: 1.0,
            reg_alpha: 0.0,
            min_split_gain: 0.0,
            deterministic: true,
            include_depthwise: false,
            train_fraction: 0.8,
            pin_cpus: None,
            work_dir: None,
            lightgbm_bin: None,
            xgboost_bin: None,
            perf_stat: false,
            require_oracles: false,
        }
    }
}

impl M3BenchConfig {
    /// Returns the effective scale tier (`Smoke` whenever `self.smoke` is set).
    #[must_use]
    pub const fn effective_scale(&self) -> M3Scale {
        if self.smoke {
            M3Scale::Smoke
        } else {
            self.scale
        }
    }

    /// Returns `true` when running at [`M3Scale::Smoke`].
    #[must_use]
    pub const fn is_smoke(&self) -> bool {
        matches!(self.effective_scale(), M3Scale::Smoke)
    }

    /// Strictly validates all CLI flags and hyperparameters without silent clamping,
    /// returning the effective resolved thread count.
    pub fn validate(&self, topology: &CpuTopology) -> Result<usize> {
        let parallel_cfg = ParallelismConfig {
            num_threads: self.threads,
            mode: ParallelMode::Auto,
        };
        let effective_threads = topology.resolve_num_threads(&parallel_cfg)?;

        if let Some(cpulist) = &self.pin_cpus {
            validate_cpu_list(cpulist)?;
        }

        if matches!(self.backend, M3BackendMode::Avx2)
            && self.suite.includes_micro_kernels()
            && !is_avx2_available()
        {
            return Err(ArborError::InvalidConfig {
                field: "backend",
                reason: "backend=avx2 requested, but AVX2 is unavailable on this CPU".to_string(),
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
        if !(2..=MAX_LEAF_WISE_LEAVES).contains(&self.num_leaves) {
            return Err(ArborError::InvalidConfig {
                field: "num_leaves",
                reason: format!(
                    "must be in 2..={MAX_LEAF_WISE_LEAVES}, got {}",
                    self.num_leaves
                ),
            });
        }
        if self.max_bin < 2 {
            return Err(ArborError::InvalidConfig {
                field: "max_bin",
                reason: format!("must be >= 2, got {}", self.max_bin),
            });
        }
        if let Some(d) = self.max_depth {
            let max_allowed = if self.include_depthwise {
                MAX_DEPTH_WISE_DEPTH
            } else {
                MAX_LEAF_WISE_DEPTH
            };
            if !(1..=max_allowed).contains(&d) {
                return Err(ArborError::InvalidConfig {
                    field: "max_depth",
                    reason: format!("must be in 1..={max_allowed} when specified, got {d}"),
                });
            }
        }
        if self.min_child_samples == 0 {
            return Err(ArborError::InvalidConfig {
                field: "min_child_samples",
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

        if self.suite.includes_oracle_parity() {
            if self.workloads.is_empty() {
                return Err(ArborError::InvalidConfig {
                    field: "workloads",
                    reason: "at least one numerical workload must be selected".to_string(),
                });
            }
            for &wl in &self.workloads {
                if matches!(wl, WorkloadKind::CategoricalRich) {
                    return Err(ArborError::InvalidConfig {
                        field: "workloads",
                        reason: "categorical-rich is not supported in Milestone M3 (categorical Fisher splits are scheduled for Milestone M5)".to_string(),
                    });
                }
            }
        }

        Ok(effective_threads)
    }

    fn build_boosting_config(
        &self,
        objective: ObjectiveSpec,
        policy: TreeGrowthPolicy,
        n_estimators: u32,
        n_train: usize,
        num_threads: usize,
    ) -> BoostingConfig {
        BoostingConfig {
            objective,
            n_estimators,
            learning_rate: self.learning_rate,
            subsample: 1.0,
            colsample_bytree: 1.0,
            colsample_bynode: 1.0,
            binning: BinningConfig {
                max_bin: self.max_bin,
                min_data_in_bin: 1,
                subsample_for_bin: n_train.max(200_000),
                ..BinningConfig::default()
            },
            growth: TreeGrowthConfig {
                policy,
                min_child_samples: self.min_child_samples,
                min_child_weight: self.min_child_weight,
                min_split_gain: self.min_split_gain,
            },
            regularization: RegularizationConfig {
                reg_alpha: self.reg_alpha,
                reg_lambda: self.reg_lambda,
                ..RegularizationConfig::default()
            },
            parallelism: ParallelismConfig {
                num_threads: Some(num_threads),
                mode: ParallelMode::Auto,
            },
            determinism: DeterminismConfig {
                seed: self.seed,
                deterministic: self.deterministic,
                ..DeterminismConfig::default()
            },
            ..BoostingConfig::default()
        }
    }
}

/// Measured histogram micro-kernel entry in [`M3BenchReport`].
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct MicroKernelBenchEntry {
    /// Canonical micro-benchmark identifier (e.g. `"hist_dense_contiguous_uniform"`).
    pub benchmark: String,
    /// Implementation variant (e.g. `"scalar"`, `"avx2"`, `"dense_u8_scalar"`, `"sparse_u8"`).
    pub variant: String,
    /// Kernel backend slug (`"scalar"`, `"avx2"`, `"sparse-scalar"`).
    pub backend: String,
    /// Primary throughput item count per call (rows for build kernels, bins for subtract/merge).
    pub items_per_call: usize,
    /// Throughput item unit (`"rows"` or `"bins"`).
    pub item_unit: String,
    /// Number of histogram bins processed.
    pub num_bins: usize,
    /// Logical data bytes processed per call.
    pub logical_bytes_per_call: usize,
    /// Number of warmup iterations executed before timing.
    pub warmup_iters: usize,
    /// Total timed logical iterations (`timed_samples * batch_size`).
    pub timed_iters: usize,
    /// Number of calls grouped per clock sample.
    pub batch_size: usize,
    /// Latency distribution per logical call in nanoseconds.
    pub stats: LatencyStats,
    /// Median throughput in million items per second (`Mrows/s` or `Mbins/s`).
    pub throughput_m_items_per_sec: f64,
    /// Median logical bandwidth in `GB/s`.
    pub throughput_gb_per_sec: f64,
    /// Whether strict `0`-ULP bitwise parity against the scalar reference passed.
    pub bit_exact_verified: bool,
    /// Deterministic 64-bit FNV-1a checksum over `(hist_bits, counts)`.
    pub checksum_u64: u64,
    /// Hex-formatted `0x{:016x}` checksum representation.
    pub checksum_hex: String,
    /// Hardware performance counters when `--perf-stat` succeeded on Linux.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub perf_stat: Option<PerfStatSummary>,
}

/// Paired speedup comparison between baseline and optimized micro-kernel variants.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct MicroKernelSpeedupSummary {
    /// Canonical micro-benchmark identifier.
    pub benchmark: String,
    /// Baseline variant identifier (numerator latency).
    pub baseline_variant: String,
    /// Optimized variant identifier (denominator latency).
    pub optimized_variant: String,
    /// Baseline median latency per call (ns).
    pub baseline_median_ns: f64,
    /// Optimized median latency per call (ns).
    pub optimized_median_ns: f64,
    /// Median speedup ratio (`baseline_median_ns / optimized_median_ns`).
    pub median_speedup_ratio: f64,
    /// Baseline mean latency per call (ns).
    pub baseline_mean_ns: f64,
    /// Optimized mean latency per call (ns).
    pub optimized_mean_ns: f64,
    /// Mean speedup ratio (`baseline_mean_ns / optimized_mean_ns`).
    pub mean_speedup_ratio: f64,
}

/// Captured phase timings, RSS, ground-truth accuracy, determinism check, and PMU counters
/// for one engine in the M3 `oracle-parity` suite.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct M3OracleRunMetrics {
    /// Quantization phase wall time in milliseconds (populated for ArborSum).
    #[serde(skip_serializing_if = "Option::is_none")]
    pub quantize_ms: Option<f64>,
    /// Boosting phase wall time in milliseconds (populated for ArborSum).
    #[serde(skip_serializing_if = "Option::is_none")]
    pub boost_ms: Option<f64>,
    /// Total training wall time (`quantize_ms + boost_ms` for ArborSum, train wall for C++ oracles).
    pub train_total_ms: f64,
    /// Held-out test prediction wall time in milliseconds.
    pub predict_ms: f64,
    /// Peak resident set size in KiB, when available.
    pub peak_rss_kb: Option<u64>,
    /// Held-out test split ground-truth evaluation metrics.
    pub eval: GroundTruthEval,
    /// Number of fitted trees (populated for ArborSum).
    #[serde(skip_serializing_if = "Option::is_none")]
    pub num_trees: Option<usize>,
    /// Total terminal leaves across the fitted ensemble (populated for ArborSum).
    #[serde(skip_serializing_if = "Option::is_none")]
    pub total_leaves: Option<usize>,
    /// Quantized training dataset heap footprint in bytes (populated for ArborSum).
    #[serde(skip_serializing_if = "Option::is_none")]
    pub quantized_memory_bytes: Option<usize>,
    /// Whether strict `0`-ULP `1T == NT` determinism verification passed (ArborSum, `deterministic=true`).
    #[serde(skip_serializing_if = "Option::is_none")]
    pub determinism_1t_vs_nt_verified: Option<bool>,
    /// Number of trees verified bit-for-bit between 1T and NT (ArborSum, `deterministic=true`).
    #[serde(skip_serializing_if = "Option::is_none")]
    pub determinism_checked_trees: Option<usize>,
    /// Internal phase timing breakdown from `xgb_oracle --metrics-json-out`.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub xgb_phases: Option<XgbPhaseMetrics>,
    /// Hardware performance counter summary from `perf stat -x, --no-scale`, when collected.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub perf_stat: Option<PerfStatSummary>,
}

/// Execution outcome for one engine in the M3 `oracle-parity` suite.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(tag = "status", rename_all = "snake_case")]
pub enum M3OracleRunStatus {
    /// Engine executed cleanly and produced validated test predictions.
    Completed(Box<M3OracleRunMetrics>),
    /// External C++ oracle binary was unavailable and gracefully skipped.
    Skipped {
        /// Human-readable reason explaining why the engine was skipped.
        reason: String,
    },
}

/// Engine outcome record within a single [`M3WorkloadParityReport`].
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct M3OracleEngineReport {
    /// Engine identifier.
    pub engine: M3OracleEngine,
    /// Completed metrics or graceful skip reason.
    pub outcome: M3OracleRunStatus,
}

/// Pairwise numerical parity report comparing two completed engines on identical test rows.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct M3ParityComparisonReport {
    /// Left-hand engine in `compute_parity(lhs, rhs)`.
    pub lhs_engine: M3OracleEngine,
    /// Right-hand engine in `compute_parity(lhs, rhs)`.
    pub rhs_engine: M3OracleEngine,
    /// Computed `f64` prediction parity metrics.
    pub metrics: ParityMetrics,
}

/// Per-workload report for the Milestone M3 `oracle-parity` suite.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct M3WorkloadParityReport {
    /// Canonical workload slug.
    pub workload: String,
    /// Task type (`"regression"` or `"binary"`).
    pub task: String,
    /// Effective scale slug.
    pub scale: String,
    /// Deterministic PRNG seed.
    pub seed: u64,
    /// Total dataset rows (`n_train + n_test`).
    pub n_rows: usize,
    /// Training split row count (`80%`).
    pub n_train: usize,
    /// Held-out test split row count (`20%`).
    pub n_test: usize,
    /// Feature column count.
    pub n_cols: usize,
    /// Canonical 64-bit FNV-1a dataset checksum (`0x{:016x}`).
    pub dataset_checksum_hex: String,
    /// Synthetic dataset generation time in milliseconds.
    pub generate_ms: f64,
    /// Shared CSV serialization time in milliseconds (`0.0` if no external oracles ran).
    pub csv_write_ms: f64,
    /// Engine run outcomes (ArborSum + LightGBM + XGBoost).
    pub runs: Vec<M3OracleEngineReport>,
    /// Pairwise cross-engine prediction parity metrics.
    pub parity: Vec<M3ParityComparisonReport>,
}

/// Measured CPU inference latency and batch scaling entry for one tree-count tier.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct InferenceLatencyEntry {
    /// Workload slug (`"dense-regression"`).
    pub workload: String,
    /// Number of trees in the trained ensemble (`50` or `200`).
    pub n_trees: usize,
    /// Configured `num_leaves` target (`31`).
    pub num_leaves: u32,
    /// Sum of terminal leaves across all trees in the ensemble.
    pub total_leaves: usize,
    /// Number of input features.
    pub n_features: usize,
    /// Number of test rows evaluated in batch inference.
    pub n_test_rows: usize,
    /// Multi-thread worker count used for `batch_nt`.
    pub threads: usize,
    /// Number of timed single-row samples per input precision (`f32` / `f64`).
    pub single_row_samples: usize,
    /// Number of timed full-batch iterations per thread count (`1T` / `NT`).
    pub batch_timed_iters: usize,
    /// Single-row `predict_row_f32` latency distribution in `ns/row`.
    pub single_f32_stats: LatencyStats,
    /// Single-row `predict_row_f64` latency distribution in `ns/row`.
    pub single_f64_stats: LatencyStats,
    /// Single-thread zero-alloc batch `predict_row_major_f32_into` latency distribution (ns/batch).
    pub batch_1t_stats: LatencyStats,
    /// Single-thread batch median latency per row (`ns/row`).
    pub batch_1t_ns_per_row: f64,
    /// Single-thread batch median throughput (`Mrows/s`).
    pub batch_1t_mrows_per_sec: f64,
    /// Multi-thread zero-alloc batch `predict_row_major_f32_into` latency distribution (ns/batch).
    pub batch_nt_stats: LatencyStats,
    /// Multi-thread batch median latency per row (`ns/row`).
    pub batch_nt_ns_per_row: f64,
    /// Multi-thread batch median throughput (`Mrows/s`).
    pub batch_nt_mrows_per_sec: f64,
    /// Batch scaling speedup (`batch_1t_stats.median_ns / batch_nt_stats.median_ns`).
    pub batch_scaling_speedup: f64,
    /// Whether `predict_row_f32 == predict_row_f64 == predict_row_major_f32_into` passed (`0` ULP).
    pub single_vs_batch_bit_exact: bool,
    /// Whether `batch_1t == batch_nt` passed (`0` ULP).
    pub batch_1t_vs_nt_bit_exact: bool,
    /// Deterministic 64-bit FNV-1a checksum over batch prediction `f64` bit patterns.
    pub checksum_u64: u64,
    /// Hex-formatted `0x{:016x}` prediction checksum.
    pub checksum_hex: String,
}

/// Top-level structured report emitted by `arborsum-bench bench-m3`.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct M3BenchReport {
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
    /// Effective worker thread count resolved against host topology.
    pub effective_threads: usize,
    /// Configured [`ThreadPool`] spin iterations.
    pub spin_iters: u32,
    /// Selected micro-kernel backend filter slug.
    pub backend_mode: String,
    /// Whether the host CPU supports runtime AVX2.
    pub avx2_available: bool,
    /// Whether fast `--smoke` settings were used.
    pub smoke: bool,
    /// Configured `n_estimators` for `oracle-parity`.
    pub n_estimators: u32,
    /// Configured `learning_rate`.
    pub learning_rate: f64,
    /// Configured `num_leaves`.
    pub num_leaves: u32,
    /// Configured `max_bin`.
    pub max_bin: u16,
    /// Configured optional `max_depth`.
    pub max_depth: Option<u32>,
    /// Configured `min_child_samples`.
    pub min_child_samples: u32,
    /// Configured `min_child_weight`.
    pub min_child_weight: f64,
    /// Configured `reg_lambda`.
    pub reg_lambda: f64,
    /// Configured `reg_alpha`.
    pub reg_alpha: f64,
    /// Configured `min_split_gain`.
    pub min_split_gain: f64,
    /// Whether `deterministic = true` mode was active.
    pub deterministic: bool,
    /// Whether depth-wise engines were included in `oracle-parity`.
    pub include_depthwise: bool,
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
    /// Suite 1 (`micro-kernels`) results.
    pub micro_kernels: Vec<MicroKernelBenchEntry>,
    /// Suite 1 derived AVX2-vs-Scalar and Sparse-vs-Dense speedup ratios.
    pub micro_kernel_speedups: Vec<MicroKernelSpeedupSummary>,
    /// Suite 2 (`oracle-parity`) per-workload results.
    pub oracle_parity: Vec<M3WorkloadParityReport>,
    /// Suite 3 (`inference-latency`) results.
    pub inference_latency: Vec<InferenceLatencyEntry>,
}

/// Runs the configured Milestone M3 benchmark suites using ambient process environment variables
/// for C++ oracle binary discovery.
pub fn run_m3_bench(config: &M3BenchConfig) -> Result<M3BenchReport> {
    let lgb_env = std::env::var_os(ENV_LIGHTGBM_BIN);
    let xgb_env = std::env::var_os(ENV_XGBOOST_BIN);
    let path_env = std::env::var_os("PATH");
    run_m3_bench_with_env(
        config,
        lgb_env.as_deref(),
        xgb_env.as_deref(),
        path_env.as_deref(),
    )
}

/// Runs the configured Milestone M3 benchmark suites with explicit environment variables for
/// deterministic testing of oracle discovery, graceful skipping, and mock-oracle parity.
pub fn run_m3_bench_with_env(
    config: &M3BenchConfig,
    lgb_env: Option<&OsStr>,
    xgb_env: Option<&OsStr>,
    path_env: Option<&OsStr>,
) -> Result<M3BenchReport> {
    let topology = CpuTopology::detect();
    let effective_threads = config.validate(&topology)?;
    let effective_scale = config.effective_scale();
    let avx2_available = is_avx2_available();

    let (lgb_bin, xgb_bin) = if config.suite.includes_oracle_parity() {
        let lgb = resolve_oracle_binary_with(
            config.lightgbm_bin.as_deref(),
            lgb_env,
            path_env,
            ENV_LIGHTGBM_BIN,
            DEFAULT_LIGHTGBM_EXE,
        )?;
        let xgb = resolve_oracle_binary_with(
            config.xgboost_bin.as_deref(),
            xgb_env,
            path_env,
            ENV_XGBOOST_BIN,
            DEFAULT_XGBOOST_EXE,
        )?;
        if config.require_oracles {
            let mut missing = Vec::new();
            if lgb.is_none() {
                missing.push(format!(
                    "LightGBM (--lightgbm-bin / {ENV_LIGHTGBM_BIN} / '{DEFAULT_LIGHTGBM_EXE}' on PATH)"
                ));
            }
            if xgb.is_none() {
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
        (lgb, xgb)
    } else {
        (None, None)
    };

    let perf_availability = config.perf_stat.then(probe_perf_availability);
    let can_collect_perf = matches!(perf_availability, Some(PerfAvailability::Available { .. }));

    let pool_nt = ThreadPool::with_spin_iters(effective_threads, config.spin_iters)?;
    let pool_1t = ThreadPool::with_spin_iters(1, config.spin_iters)?;

    let mut micro_kernels = Vec::new();
    let mut micro_kernel_speedups = Vec::new();
    if config.suite.includes_micro_kernels() {
        let mut entries =
            run_micro_kernel_suite(config, effective_scale, avx2_available, &pool_1t)?;
        if can_collect_perf {
            attach_micro_kernel_perf_stat(config, effective_threads, &mut entries)?;
        }
        collect_micro_kernel_speedups(&entries, &mut micro_kernel_speedups);
        micro_kernels = entries;
    }

    let mut oracle_parity = Vec::new();
    if config.suite.includes_oracle_parity() {
        oracle_parity = run_oracle_parity_suite(
            config,
            effective_scale,
            effective_threads,
            lgb_bin.as_ref(),
            xgb_bin.as_ref(),
            can_collect_perf,
            &pool_nt,
            &pool_1t,
        )?;
    }

    let mut inference_latency = Vec::new();
    if config.suite.includes_inference_latency() {
        inference_latency =
            run_inference_latency_suite(config, effective_scale, &pool_nt, &pool_1t)?;
    }

    Ok(M3BenchReport {
        arborsum_version: arborsum::VERSION.to_string(),
        suite: config.suite.slug().to_string(),
        scale: effective_scale.slug().to_string(),
        seed: config.seed,
        requested_threads: config.threads,
        effective_threads,
        spin_iters: config.spin_iters,
        backend_mode: config.backend.slug().to_string(),
        avx2_available,
        smoke: config.is_smoke(),
        n_estimators: config.n_estimators,
        learning_rate: config.learning_rate,
        num_leaves: config.num_leaves,
        max_bin: config.max_bin,
        max_depth: config.max_depth,
        min_child_samples: config.min_child_samples,
        min_child_weight: config.min_child_weight,
        reg_lambda: config.reg_lambda,
        reg_alpha: config.reg_alpha,
        min_split_gain: config.min_split_gain,
        deterministic: config.deterministic,
        include_depthwise: config.include_depthwise,
        pin_cpus: config.pin_cpus.clone(),
        perf_availability,
        lightgbm_binary: lgb_bin.map(|b| b.path.display().to_string()),
        xgboost_binary: xgb_bin.map(|b| b.path.display().to_string()),
        topology: TopologySummary::from_topology(&topology),
        micro_kernels,
        micro_kernel_speedups,
        oracle_parity,
        inference_latency,
    })
}

/// Internal single-target worker entrypoint invoked under outer `taskset -c` + `perf stat -x, --no-scale`
/// when `--perf-stat` is enabled on `arborsum-bench bench-m3`.
///
/// Supported `worker_spec` formats:
/// - `micro:<benchmark>:<variant>` (e.g. `micro:hist_dense_contiguous_uniform:avx2`)
/// - `oracle:<workload-slug>:<engine-slug>` (e.g. `oracle:dense-regression:arborsum-leafwise`)
pub fn run_m3_perf_worker(config: &M3BenchConfig, worker_spec: &str) -> Result<()> {
    let mut parts = worker_spec.splitn(3, ':');
    let (Some(kind), Some(target), Some(variant)) = (parts.next(), parts.next(), parts.next())
    else {
        return Err(ArborError::InvalidConfig {
            field: "perf_worker",
            reason: format!(
                "expected 'micro:<benchmark>:<variant>' or 'oracle:<workload>:<engine>', got '{worker_spec}'"
            ),
        });
    };

    let topology = CpuTopology::detect();
    let effective_threads = config.validate(&topology)?;
    let effective_scale = config.effective_scale();
    let pool_nt = ThreadPool::with_spin_iters(effective_threads, config.spin_iters)?;
    let pool_1t = ThreadPool::with_spin_iters(1, config.spin_iters)?;

    match kind {
        "micro" => {
            let entry = run_single_micro_kernel_worker(target, variant, effective_scale, &pool_1t)?;
            black_box(entry.checksum_u64);
            Ok(())
        }
        "oracle" => {
            let wl_kind = parse_numerical_workload_slug(target)?;
            let policy = match variant {
                "arborsum-leafwise" => TreeGrowthPolicy::LeafWise {
                    num_leaves: config.num_leaves,
                    max_depth: config.max_depth,
                },
                "arborsum-depthwise" => TreeGrowthPolicy::DepthWise {
                    max_depth: config.max_depth.unwrap_or(6),
                    max_leaves: None,
                },
                _ => {
                    return Err(ArborError::InvalidConfig {
                        field: "perf_worker",
                        reason: format!("unsupported oracle perf-worker engine '{variant}'"),
                    });
                }
            };
            let spec = SyntheticSpec::for_workload(wl_kind, effective_scale.into(), config.seed);
            let dataset = spec.generate()?;
            let train_rows = split_train_row_count(dataset.n_rows, config.train_fraction);
            let (train_ds, test_ds) = dataset.split_train_test(train_rows)?;
            let objective = if wl_kind.is_binary() {
                ObjectiveSpec::BinaryLogLoss
            } else {
                ObjectiveSpec::L2
            };
            let boost_cfg = config.build_boosting_config(
                objective,
                policy,
                config.n_estimators,
                train_ds.n_rows,
                effective_threads,
            );
            let train_view =
                RowMajorView::try_new(&train_ds.features, train_ds.n_rows, train_ds.n_cols)?;
            let (qds, mappers) = QuantizedDataset::from_row_major_f32(
                train_view,
                &train_ds.feature_kinds,
                &boost_cfg.binning,
                &boost_cfg.determinism,
                &pool_nt,
            )?;
            let booster = GbdtBooster::new(boost_cfg)?;
            let model = booster.fit_quantized_with_pool(
                &qds,
                &mappers,
                &train_ds.targets,
                FitOptions::new().with_feature_kinds(&train_ds.feature_kinds),
                &pool_nt,
            )?;
            let test_view =
                RowMajorView::try_new(&test_ds.features, test_ds.n_rows, test_ds.n_cols)?;
            let mut preds = vec![0.0f64; test_ds.n_rows];
            model.predict_row_major_f32_into(test_view, &mut preds, &pool_nt)?;
            black_box(checksum_f64_slice(&preds));
            Ok(())
        }
        _ => Err(ArborError::InvalidConfig {
            field: "perf_worker",
            reason: format!("unknown perf-worker kind '{kind}' in '{worker_spec}'"),
        }),
    }
}

// ============================================================================
// Suite 1: Histogram Micro-Kernels (`micro-kernels`)
// ============================================================================

struct DenseMicroSpec {
    name: &'static str,
    n_rows: usize,
    num_bins: u16,
    heavy_dup_80pct: bool,
    warmup_iters: usize,
    timed_iters: usize,
    seed: u64,
}

fn dense_micro_dims(scale: M3Scale) -> (usize, usize, usize) {
    match scale {
        M3Scale::Smoke => (8_192, 2, 10),
        M3Scale::Standard => (262_144, 3, 25),
        M3Scale::Full => (1_000_000, 5, 40),
    }
}

fn indexed_micro_dims(scale: M3Scale) -> (usize, usize, usize, usize) {
    match scale {
        M3Scale::Smoke => (16_384, 4_096, 2, 15),
        M3Scale::Standard => (262_144, 32_768, 5, 50),
        M3Scale::Full => (1_000_000, 32_768, 10, 100),
    }
}

fn sparse_micro_dims(scale: M3Scale) -> (usize, usize, usize) {
    match scale {
        M3Scale::Smoke => (8_192, 2, 10),
        M3Scale::Standard => (262_144, 3, 30),
        M3Scale::Full => (1_000_000, 5, 50),
    }
}

fn subtract_micro_dims(scale: M3Scale) -> (usize, usize, usize) {
    match scale {
        M3Scale::Smoke => (2, 15, 1),
        M3Scale::Standard => (5, 40, 4),
        M3Scale::Full => (10, 60, 10),
    }
}

fn generate_non_dyadic_grads(n_rows: usize, seed: u64) -> Result<AlignedVec<GradHess, 64>> {
    let mut out = AlignedVec::<GradHess, 64>::try_zeroed(n_rows)?;
    let mut rng = SplitMix64::new(seed);
    for slot in out.as_mut_slice() {
        let u = ((rng.next_u64() >> 40) as f32) * (1.0 / 16_777_216.0);
        let v = ((rng.next_u64() >> 40) as f32) * (1.0 / 16_777_216.0);
        let grad = (u * 2.0 - 1.0) * 1.37_f32;
        let hess = 0.05_f32 + v * 0.95_f32;
        *slot = GradHess::new(grad, hess);
    }
    Ok(out)
}

/// Generates exact dyadic `(grad, hess)` multiples of `1/64` so that `f64` sums up to 1M rows
/// remain exact in all summation/subtraction orders, allowing strict `0`-ULP `SparseU8 == DenseU8`.
fn generate_exact_dyadic_grads(n_rows: usize, seed: u64) -> Result<AlignedVec<GradHess, 64>> {
    let mut out = AlignedVec::<GradHess, 64>::try_zeroed(n_rows)?;
    let mut rng = SplitMix64::new(seed);
    for slot in out.as_mut_slice() {
        let x = rng.next_u64();
        let g_int = ((x & 0x1FF) as i32) - 256;
        let h_int = 1 + (((x >> 16) & 0x7F) as i32);
        *slot = GradHess::new((g_int as f32) * (1.0 / 64.0), (h_int as f32) * (1.0 / 64.0));
    }
    Ok(out)
}

fn generate_dense_bins(
    n_rows: usize,
    num_bins: u16,
    heavy_dup_80pct: bool,
    seed: u64,
) -> Result<AlignedVec<u8, 64>> {
    let mut out = AlignedVec::<u8, 64>::try_zeroed(n_rows)?;
    let mut rng = SplitMix64::new(seed);
    let nb = u64::from(num_bins);
    let nb_nonzero = nb.saturating_sub(1).max(1);
    for slot in out.as_mut_slice() {
        let x = rng.next_u64();
        *slot = if heavy_dup_80pct {
            if (x % 10) < 8 {
                0
            } else {
                (1 + ((x >> 12) % nb_nonzero)) as u8
            }
        } else {
            ((x >> 8) % nb) as u8
        };
    }
    Ok(out)
}

fn run_micro_kernel_suite(
    config: &M3BenchConfig,
    scale: M3Scale,
    avx2_available: bool,
    pool_1t: &ThreadPool,
) -> Result<Vec<MicroKernelBenchEntry>> {
    let run_scalar = config.backend.run_scalar();
    let run_avx2 = config.backend.run_avx2()
        && (avx2_available || matches!(config.backend, M3BackendMode::Avx2));
    let mut entries = Vec::new();

    let (dense_rows, dense_warm, dense_iters) = dense_micro_dims(scale);

    // 1. Dense contiguous uniform (256 bins)
    run_dense_contiguous_pair(
        &DenseMicroSpec {
            name: "hist_dense_contiguous_uniform",
            n_rows: dense_rows,
            num_bins: 256,
            heavy_dup_80pct: false,
            warmup_iters: dense_warm,
            timed_iters: dense_iters,
            seed: M3_MICRO_SEED ^ 0x101,
        },
        run_scalar,
        run_avx2,
        &mut entries,
    )?;

    // 2. Dense contiguous heavy-duplicate (80% repeated bin 0)
    run_dense_contiguous_pair(
        &DenseMicroSpec {
            name: "hist_dense_contiguous_heavy_dup",
            n_rows: dense_rows,
            num_bins: 256,
            heavy_dup_80pct: true,
            warmup_iters: dense_warm,
            timed_iters: dense_iters,
            seed: M3_MICRO_SEED ^ 0x202,
        },
        run_scalar,
        run_avx2,
        &mut entries,
    )?;

    // 3. Dense indexed 32k leaf (pre-gathered OrderedGradBuf + _mm_prefetch)
    run_dense_indexed_pair(scale, run_scalar, run_avx2, pool_1t, &mut entries)?;

    // 4. Sparse 95% (5% non-default) & Sparse 99.5% (0.5% non-default) vs DenseU8
    run_sparse_vs_dense_group(
        "hist_sparse_95pct",
        50,
        scale,
        run_scalar,
        run_avx2,
        M3_MICRO_SEED ^ 0x404,
        &mut entries,
    )?;
    run_sparse_vs_dense_group(
        "hist_sparse_99_5pct",
        5,
        scale,
        run_scalar,
        run_avx2,
        M3_MICRO_SEED ^ 0x505,
        &mut entries,
    )?;

    // 5. 100 features x 256 bins guarded subtraction & merge
    run_subtract_and_merge_pairs(scale, run_scalar, run_avx2, &mut entries)?;

    Ok(entries)
}

fn run_dense_contiguous_pair(
    spec: &DenseMicroSpec,
    run_scalar: bool,
    run_avx2: bool,
    out_entries: &mut Vec<MicroKernelBenchEntry>,
) -> Result<()> {
    let bins = generate_dense_bins(spec.n_rows, spec.num_bins, spec.heavy_dup_80pct, spec.seed)?;
    let grads = generate_non_dyadic_grads(spec.n_rows, spec.seed ^ 0x9999)?;
    let nb = usize::from(spec.num_bins);

    // Compute authoritative scalar reference once for 0-ULP verification.
    let mut ref_hist = AlignedVec::<HistBin, 64>::try_zeroed(nb)?;
    let mut ref_counts = AlignedVec::<u32, 64>::try_zeroed(nb)?;
    build_histogram_dense_u8_contiguous(
        bins.as_slice(),
        grads.as_slice(),
        spec.num_bins,
        ref_hist.as_mut_slice(),
        ref_counts.as_mut_slice(),
        KernelBackend::Scalar,
    )?;

    let mut out_hist = AlignedVec::<HistBin, 64>::try_zeroed(nb)?;
    let mut out_counts = AlignedVec::<u32, 64>::try_zeroed(nb)?;

    let mut variants = Vec::with_capacity(2);
    if run_scalar {
        variants.push(("scalar", "scalar", KernelBackend::Scalar));
    }
    if run_avx2 {
        variants.push(("avx2", "avx2", KernelBackend::Avx2));
    }

    for (variant_name, backend_slug, backend) in variants {
        for _ in 0..spec.warmup_iters {
            build_histogram_dense_u8_contiguous(
                black_box(bins.as_slice()),
                black_box(grads.as_slice()),
                spec.num_bins,
                out_hist.as_mut_slice(),
                out_counts.as_mut_slice(),
                backend,
            )?;
            black_box((out_hist.as_ptr(), out_counts.as_ptr()));
        }

        let mut durations = Vec::with_capacity(spec.timed_iters);
        for _ in 0..spec.timed_iters {
            let t0 = Instant::now();
            build_histogram_dense_u8_contiguous(
                black_box(bins.as_slice()),
                black_box(grads.as_slice()),
                spec.num_bins,
                black_box(out_hist.as_mut_slice()),
                black_box(out_counts.as_mut_slice()),
                backend,
            )?;
            let dt = t0.elapsed().as_nanos();
            black_box((out_hist.as_slice()[0], out_counts.as_slice()[0]));
            durations.push(dt);
        }

        assert_hist_bit_exact(
            spec.name,
            variant_name,
            ref_hist.as_slice(),
            ref_counts.as_slice(),
            out_hist.as_slice(),
            out_counts.as_slice(),
        )?;

        out_entries.push(build_micro_entry(
            spec.name,
            variant_name,
            backend_slug,
            spec.n_rows,
            "rows",
            nb,
            spec.n_rows * DENSE_CONTIG_BYTES_PER_ROW,
            spec.warmup_iters,
            spec.timed_iters,
            1,
            &durations,
            out_hist.as_slice(),
            out_counts.as_slice(),
        )?);
    }

    Ok(())
}

fn run_dense_indexed_pair(
    scale: M3Scale,
    run_scalar: bool,
    run_avx2: bool,
    pool_1t: &ThreadPool,
    out_entries: &mut Vec<MicroKernelBenchEntry>,
) -> Result<()> {
    let (total_rows, leaf_rows, warmup_iters, timed_iters) = indexed_micro_dims(scale);
    let num_bins = 256u16;
    let nb = usize::from(num_bins);
    let seed = M3_MICRO_SEED ^ 0x303;

    let bins = generate_dense_bins(total_rows, num_bins, false, seed)?;
    let source_grads = generate_non_dyadic_grads(total_rows, seed ^ 0x7777)?;

    // Deterministic sorted subset of `leaf_rows` spread across `0..total_rows` to stress random gather.
    let mut indices = AlignedVec::<u32, 64>::try_with_capacity(leaf_rows)?;
    let mut rng = SplitMix64::new(seed ^ 0x4242);
    let mut selected = 0usize;
    for r in 0..total_rows {
        let rem_rows = total_rows - r;
        let rem_need = leaf_rows - selected;
        if rem_need == 0 {
            break;
        }
        if (rng.next_u64() % (rem_rows as u64)) < (rem_need as u64) {
            indices.try_push(r as u32)?;
            selected += 1;
        }
    }

    let mut ordered_buf = OrderedGradBuf::try_new(leaf_rows)?;
    let ordered_grads = gather_ordered_grads(
        &mut ordered_buf,
        source_grads.as_slice(),
        indices.as_slice(),
        pool_1t,
    )?;

    let mut ref_hist = AlignedVec::<HistBin, 64>::try_zeroed(nb)?;
    let mut ref_counts = AlignedVec::<u32, 64>::try_zeroed(nb)?;
    build_histogram_dense_u8_indexed(
        bins.as_slice(),
        indices.as_slice(),
        ordered_grads,
        num_bins,
        ref_hist.as_mut_slice(),
        ref_counts.as_mut_slice(),
        KernelBackend::Scalar,
    )?;

    let mut out_hist = AlignedVec::<HistBin, 64>::try_zeroed(nb)?;
    let mut out_counts = AlignedVec::<u32, 64>::try_zeroed(nb)?;

    let mut variants = Vec::with_capacity(2);
    if run_scalar {
        variants.push(("scalar", "scalar", KernelBackend::Scalar));
    }
    if run_avx2 {
        variants.push(("avx2", "avx2", KernelBackend::Avx2));
    }

    for (variant_name, backend_slug, backend) in variants {
        for _ in 0..warmup_iters {
            build_histogram_dense_u8_indexed(
                black_box(bins.as_slice()),
                black_box(indices.as_slice()),
                black_box(ordered_grads),
                num_bins,
                out_hist.as_mut_slice(),
                out_counts.as_mut_slice(),
                backend,
            )?;
            black_box((out_hist.as_ptr(), out_counts.as_ptr()));
        }

        let mut durations = Vec::with_capacity(timed_iters);
        for _ in 0..timed_iters {
            let t0 = Instant::now();
            build_histogram_dense_u8_indexed(
                black_box(bins.as_slice()),
                black_box(indices.as_slice()),
                black_box(ordered_grads),
                num_bins,
                black_box(out_hist.as_mut_slice()),
                black_box(out_counts.as_mut_slice()),
                backend,
            )?;
            let dt = t0.elapsed().as_nanos();
            black_box((out_hist.as_slice()[0], out_counts.as_slice()[0]));
            durations.push(dt);
        }

        assert_hist_bit_exact(
            "hist_dense_indexed_32k",
            variant_name,
            ref_hist.as_slice(),
            ref_counts.as_slice(),
            out_hist.as_slice(),
            out_counts.as_slice(),
        )?;

        out_entries.push(build_micro_entry(
            "hist_dense_indexed_32k",
            variant_name,
            backend_slug,
            leaf_rows,
            "rows",
            nb,
            leaf_rows * DENSE_INDEXED_BYTES_PER_ROW,
            warmup_iters,
            timed_iters,
            1,
            &durations,
            out_hist.as_slice(),
            out_counts.as_slice(),
        )?);
    }

    Ok(())
}

#[allow(clippy::too_many_arguments)]
fn run_sparse_vs_dense_group(
    name: &'static str,
    density_per_mille: u64,
    scale: M3Scale,
    run_scalar: bool,
    run_avx2: bool,
    seed: u64,
    out_entries: &mut Vec<MicroKernelBenchEntry>,
) -> Result<()> {
    let (n_rows, warmup_iters, timed_iters) = sparse_micro_dims(scale);
    let num_bins = 64u16;
    let nb = usize::from(num_bins);
    let most_freq_bin = 0u8;

    let mut rng = SplitMix64::new(seed);
    let mut dense_bins = AlignedVec::<u8, 64>::try_zeroed(n_rows)?;
    let mut rows_tmp = Vec::new();
    let mut vals_tmp = Vec::new();
    for r in 0..n_rows {
        let x = rng.next_u64();
        if (x % 1_000) < density_per_mille {
            let b = 1u8 + (((x >> 16) % (u64::from(num_bins) - 1)) as u8);
            dense_bins.as_mut_slice()[r] = b;
            rows_tmp.push(r as u32);
            vals_tmp.push(b);
        }
    }
    let mut row_indices = AlignedVec::<u32, 64>::try_with_capacity(rows_tmp.len())?;
    let mut sparse_bins = AlignedVec::<u8, 64>::try_with_capacity(vals_tmp.len())?;
    for (&r, &b) in rows_tmp.iter().zip(vals_tmp.iter()) {
        row_indices.try_push(r)?;
        sparse_bins.try_push(b)?;
    }
    let sparse_col = FeatureColumn::SparseU8 {
        num_rows: n_rows,
        row_indices,
        bins: sparse_bins,
        most_freq_bin,
    };

    // Exact dyadic gradients guarantee 0-ULP bitwise identity across DenseU8 4-buffer and
    // SparseU8 O(1) most_freq_bin subtraction.
    let grads = generate_exact_dyadic_grads(n_rows, seed ^ 0xBEEF)?;
    let mut leaf_total = HistBin::zero();
    for &gh in grads.as_slice() {
        leaf_total.accumulate(gh);
    }

    let mut ref_hist = AlignedVec::<HistBin, 64>::try_zeroed(nb)?;
    let mut ref_counts = AlignedVec::<u32, 64>::try_zeroed(nb)?;
    build_histogram_dense_u8_contiguous(
        dense_bins.as_slice(),
        grads.as_slice(),
        num_bins,
        ref_hist.as_mut_slice(),
        ref_counts.as_mut_slice(),
        KernelBackend::Scalar,
    )?;

    let mut out_hist = AlignedVec::<HistBin, 64>::try_zeroed(nb)?;
    let mut out_counts = AlignedVec::<u32, 64>::try_zeroed(nb)?;

    // DenseU8 baselines (Scalar and/or AVX2)
    let mut dense_variants = Vec::with_capacity(2);
    if run_scalar {
        dense_variants.push(("dense_u8_scalar", "scalar", KernelBackend::Scalar));
    }
    if run_avx2 {
        dense_variants.push(("dense_u8_avx2", "avx2", KernelBackend::Avx2));
    }
    for (variant_name, backend_slug, backend) in dense_variants {
        for _ in 0..warmup_iters {
            build_histogram_dense_u8_contiguous(
                black_box(dense_bins.as_slice()),
                black_box(grads.as_slice()),
                num_bins,
                out_hist.as_mut_slice(),
                out_counts.as_mut_slice(),
                backend,
            )?;
            black_box((out_hist.as_ptr(), out_counts.as_ptr()));
        }
        let mut durations = Vec::with_capacity(timed_iters);
        for _ in 0..timed_iters {
            let t0 = Instant::now();
            build_histogram_dense_u8_contiguous(
                black_box(dense_bins.as_slice()),
                black_box(grads.as_slice()),
                num_bins,
                black_box(out_hist.as_mut_slice()),
                black_box(out_counts.as_mut_slice()),
                backend,
            )?;
            let dt = t0.elapsed().as_nanos();
            black_box((out_hist.as_slice()[0], out_counts.as_slice()[0]));
            durations.push(dt);
        }
        assert_hist_bit_exact(
            name,
            variant_name,
            ref_hist.as_slice(),
            ref_counts.as_slice(),
            out_hist.as_slice(),
            out_counts.as_slice(),
        )?;
        out_entries.push(build_micro_entry(
            name,
            variant_name,
            backend_slug,
            n_rows,
            "rows",
            nb,
            n_rows * DENSE_CONTIG_BYTES_PER_ROW,
            warmup_iters,
            timed_iters,
            1,
            &durations,
            out_hist.as_slice(),
            out_counts.as_slice(),
        )?);
    }

    // SparseU8 O(nnz) + O(1) most_freq_bin reconstruction
    for _ in 0..warmup_iters {
        build_histogram_sparse_contiguous(
            black_box(&sparse_col),
            num_bins,
            0..n_rows,
            black_box(grads.as_slice()),
            leaf_total,
            out_hist.as_mut_slice(),
            out_counts.as_mut_slice(),
        )?;
        black_box((out_hist.as_ptr(), out_counts.as_ptr()));
    }
    let mut durations = Vec::with_capacity(timed_iters);
    for _ in 0..timed_iters {
        let t0 = Instant::now();
        build_histogram_sparse_contiguous(
            black_box(&sparse_col),
            num_bins,
            0..n_rows,
            black_box(grads.as_slice()),
            leaf_total,
            black_box(out_hist.as_mut_slice()),
            black_box(out_counts.as_mut_slice()),
        )?;
        let dt = t0.elapsed().as_nanos();
        black_box((out_hist.as_slice()[0], out_counts.as_slice()[0]));
        durations.push(dt);
    }
    assert_hist_bit_exact(
        name,
        "sparse_u8",
        ref_hist.as_slice(),
        ref_counts.as_slice(),
        out_hist.as_slice(),
        out_counts.as_slice(),
    )?;
    out_entries.push(build_micro_entry(
        name,
        "sparse_u8",
        "sparse-scalar",
        n_rows,
        "rows",
        nb,
        n_rows * DENSE_CONTIG_BYTES_PER_ROW,
        warmup_iters,
        timed_iters,
        1,
        &durations,
        out_hist.as_slice(),
        out_counts.as_slice(),
    )?);

    Ok(())
}

struct SubtractMergeInputs {
    parent_hist: AlignedVec<HistBin, 64>,
    parent_counts: AlignedVec<u32, 64>,
    built_hist: AlignedVec<HistBin, 64>,
    built_counts: AlignedVec<u32, 64>,
}

fn build_subtract_merge_inputs(n_bins: usize, seed: u64) -> Result<SubtractMergeInputs> {
    let mut parent_hist = AlignedVec::<HistBin, 64>::try_zeroed(n_bins)?;
    let mut parent_counts = AlignedVec::<u32, 64>::try_zeroed(n_bins)?;
    let mut built_hist = AlignedVec::<HistBin, 64>::try_zeroed(n_bins)?;
    let mut built_counts = AlignedVec::<u32, 64>::try_zeroed(n_bins)?;

    let mut rng = SplitMix64::new(seed);
    for i in 0..n_bins {
        let x = rng.next_u64();
        let b_cnt = 10 + ((x & 0x3F) as u32);
        let rem_cnt = if (x >> 8).is_multiple_of(10) {
            0
        } else {
            10 + (((x >> 12) & 0x7F) as u32)
        };
        let bg = (((x >> 24) & 0xFFFF) as f64 / 65_535.0) * 40.0 - 20.0;
        let bh = 5.0 + (((x >> 40) & 0xFFFF) as f64 / 65_535.0) * 50.0;
        let rg = if rem_cnt == 0 {
            0.0
        } else {
            (((x >> 16) & 0xFFFF) as f64 / 65_535.0) * 60.0 - 30.0
        };
        let rh = if rem_cnt == 0 {
            0.0
        } else {
            8.0 + (((x >> 32) & 0xFFFF) as f64 / 65_535.0) * 80.0
        };

        built_counts.as_mut_slice()[i] = b_cnt;
        built_hist.as_mut_slice()[i] = HistBin {
            sum_grad: bg,
            sum_hess: bh,
        };
        parent_counts.as_mut_slice()[i] = b_cnt + rem_cnt;
        parent_hist.as_mut_slice()[i] = HistBin {
            sum_grad: bg + rg,
            sum_hess: bh + rh,
        };
    }

    Ok(SubtractMergeInputs {
        parent_hist,
        parent_counts,
        built_hist,
        built_counts,
    })
}

fn run_subtract_and_merge_pairs(
    scale: M3Scale,
    run_scalar: bool,
    run_avx2: bool,
    out_entries: &mut Vec<MicroKernelBenchEntry>,
) -> Result<()> {
    let (warmup_iters, timed_iters, batch_size) = subtract_micro_dims(scale);
    let n_bins = SUBTRACT_BENCH_BINS;
    let SubtractMergeInputs {
        parent_hist,
        parent_counts,
        built_hist,
        built_counts,
    } = build_subtract_merge_inputs(n_bins, M3_MICRO_SEED ^ 0x606)?;

    // Reference guarded subtraction
    let mut ref_sub_hist = AlignedVec::<HistBin, 64>::try_zeroed(n_bins)?;
    let mut ref_sub_counts = AlignedVec::<u32, 64>::try_zeroed(n_bins)?;
    let ref_status = subtract_histograms(
        parent_hist.as_slice(),
        parent_counts.as_slice(),
        built_hist.as_slice(),
        built_counts.as_slice(),
        ref_sub_hist.as_mut_slice(),
        ref_sub_counts.as_mut_slice(),
        KernelBackend::Scalar,
    )?;
    if ref_status != SubtractionStatus::Exact {
        return Err(ArborError::InvalidData {
            context: "hist_subtract_100f_x_256b",
            reason: format!("expected SubtractionStatus::Exact, got {ref_status:?}"),
        });
    }

    // Reference merge (`parent + built`)
    let mut ref_merge_hist = parent_hist.clone();
    let mut ref_merge_counts = parent_counts.clone();
    merge_histograms(
        ref_merge_hist.as_mut_slice(),
        ref_merge_counts.as_mut_slice(),
        built_hist.as_slice(),
        built_counts.as_slice(),
        KernelBackend::Scalar,
    )?;

    let mut dst_hist = AlignedVec::<HistBin, 64>::try_zeroed(n_bins)?;
    let mut dst_counts = AlignedVec::<u32, 64>::try_zeroed(n_bins)?;

    let mut variants = Vec::with_capacity(2);
    if run_scalar {
        variants.push(("scalar", "scalar", KernelBackend::Scalar));
    }
    if run_avx2 {
        variants.push(("avx2", "avx2", KernelBackend::Avx2));
    }

    // 5A. Guarded subtraction (`hist_subtract_100f_x_256b`)
    for &(variant_name, backend_slug, backend) in &variants {
        for _ in 0..warmup_iters {
            for _ in 0..batch_size {
                let status = subtract_histograms(
                    black_box(parent_hist.as_slice()),
                    black_box(parent_counts.as_slice()),
                    black_box(built_hist.as_slice()),
                    black_box(built_counts.as_slice()),
                    dst_hist.as_mut_slice(),
                    dst_counts.as_mut_slice(),
                    backend,
                )?;
                black_box(status);
            }
        }

        let mut durations = Vec::with_capacity(timed_iters);
        let mut last_status = SubtractionStatus::Exact;
        for _ in 0..timed_iters {
            let t0 = Instant::now();
            for _ in 0..batch_size {
                last_status = subtract_histograms(
                    black_box(parent_hist.as_slice()),
                    black_box(parent_counts.as_slice()),
                    black_box(built_hist.as_slice()),
                    black_box(built_counts.as_slice()),
                    black_box(dst_hist.as_mut_slice()),
                    black_box(dst_counts.as_mut_slice()),
                    backend,
                )?;
                black_box(last_status);
            }
            let dt = t0.elapsed().as_nanos();
            black_box((dst_hist.as_slice()[0], dst_counts.as_slice()[0]));
            durations.push(dt);
        }

        if last_status != ref_status {
            return Err(ArborError::InvalidData {
                context: "hist_subtract_100f_x_256b",
                reason: format!(
                    "{variant_name}: SubtractionStatus mismatch ({last_status:?} != {ref_status:?})"
                ),
            });
        }
        assert_hist_bit_exact(
            "hist_subtract_100f_x_256b",
            variant_name,
            ref_sub_hist.as_slice(),
            ref_sub_counts.as_slice(),
            dst_hist.as_slice(),
            dst_counts.as_slice(),
        )?;

        out_entries.push(build_micro_entry(
            "hist_subtract_100f_x_256b",
            variant_name,
            backend_slug,
            n_bins,
            "bins",
            n_bins,
            n_bins * HIST_BIN_OP_BYTES_PER_BIN,
            warmup_iters,
            timed_iters * batch_size,
            batch_size,
            &durations,
            dst_hist.as_slice(),
            dst_counts.as_slice(),
        )?);
    }

    // 5B. Histogram merge (`hist_merge_100f_x_256b`)
    for &(variant_name, backend_slug, backend) in &variants {
        for _ in 0..warmup_iters {
            dst_hist
                .as_mut_slice()
                .copy_from_slice(parent_hist.as_slice());
            dst_counts
                .as_mut_slice()
                .copy_from_slice(parent_counts.as_slice());
            merge_histograms(
                dst_hist.as_mut_slice(),
                dst_counts.as_mut_slice(),
                black_box(built_hist.as_slice()),
                black_box(built_counts.as_slice()),
                backend,
            )?;
            black_box((dst_hist.as_ptr(), dst_counts.as_ptr()));
        }

        let mut durations = Vec::with_capacity(timed_iters);
        for _ in 0..timed_iters {
            dst_hist
                .as_mut_slice()
                .copy_from_slice(parent_hist.as_slice());
            dst_counts
                .as_mut_slice()
                .copy_from_slice(parent_counts.as_slice());
            let t0 = Instant::now();
            merge_histograms(
                black_box(dst_hist.as_mut_slice()),
                black_box(dst_counts.as_mut_slice()),
                black_box(built_hist.as_slice()),
                black_box(built_counts.as_slice()),
                backend,
            )?;
            let dt = t0.elapsed().as_nanos();
            black_box((dst_hist.as_slice()[0], dst_counts.as_slice()[0]));
            durations.push(dt);
        }

        assert_hist_bit_exact(
            "hist_merge_100f_x_256b",
            variant_name,
            ref_merge_hist.as_slice(),
            ref_merge_counts.as_slice(),
            dst_hist.as_slice(),
            dst_counts.as_slice(),
        )?;

        out_entries.push(build_micro_entry(
            "hist_merge_100f_x_256b",
            variant_name,
            backend_slug,
            n_bins,
            "bins",
            n_bins,
            n_bins * HIST_BIN_OP_BYTES_PER_BIN,
            warmup_iters,
            timed_iters,
            1,
            &durations,
            dst_hist.as_slice(),
            dst_counts.as_slice(),
        )?);
    }

    Ok(())
}

fn run_single_micro_kernel_worker(
    benchmark: &str,
    variant: &str,
    scale: M3Scale,
    pool_1t: &ThreadPool,
) -> Result<MicroKernelBenchEntry> {
    let mut entries = Vec::new();
    let (dense_rows, dense_warm, dense_iters) = dense_micro_dims(scale);
    let run_scalar = matches!(variant, "scalar" | "dense_u8_scalar");
    let run_avx2 = matches!(variant, "avx2" | "dense_u8_avx2");

    match benchmark {
        "hist_dense_contiguous_uniform" => run_dense_contiguous_pair(
            &DenseMicroSpec {
                name: "hist_dense_contiguous_uniform",
                n_rows: dense_rows,
                num_bins: 256,
                heavy_dup_80pct: false,
                warmup_iters: dense_warm,
                timed_iters: dense_iters,
                seed: M3_MICRO_SEED ^ 0x101,
            },
            run_scalar,
            run_avx2,
            &mut entries,
        )?,
        "hist_dense_contiguous_heavy_dup" => run_dense_contiguous_pair(
            &DenseMicroSpec {
                name: "hist_dense_contiguous_heavy_dup",
                n_rows: dense_rows,
                num_bins: 256,
                heavy_dup_80pct: true,
                warmup_iters: dense_warm,
                timed_iters: dense_iters,
                seed: M3_MICRO_SEED ^ 0x202,
            },
            run_scalar,
            run_avx2,
            &mut entries,
        )?,
        "hist_dense_indexed_32k" => {
            run_dense_indexed_pair(scale, run_scalar, run_avx2, pool_1t, &mut entries)?
        }
        "hist_sparse_95pct" => run_sparse_vs_dense_group(
            "hist_sparse_95pct",
            50,
            scale,
            run_scalar,
            run_avx2,
            M3_MICRO_SEED ^ 0x404,
            &mut entries,
        )?,
        "hist_sparse_99_5pct" => run_sparse_vs_dense_group(
            "hist_sparse_99_5pct",
            5,
            scale,
            run_scalar,
            run_avx2,
            M3_MICRO_SEED ^ 0x505,
            &mut entries,
        )?,
        "hist_subtract_100f_x_256b" | "hist_merge_100f_x_256b" => {
            run_subtract_and_merge_pairs(scale, run_scalar, run_avx2, &mut entries)?
        }
        _ => {
            return Err(ArborError::InvalidConfig {
                field: "perf_worker",
                reason: format!("unknown micro-kernel benchmark '{benchmark}'"),
            });
        }
    }

    entries
        .into_iter()
        .find(|e| e.benchmark == benchmark && e.variant == variant)
        .ok_or_else(|| ArborError::InvalidConfig {
            field: "perf_worker",
            reason: format!("unknown micro-kernel variant '{variant}' for '{benchmark}'"),
        })
}

fn attach_micro_kernel_perf_stat(
    config: &M3BenchConfig,
    effective_threads: usize,
    entries: &mut [MicroKernelBenchEntry],
) -> Result<()> {
    let Ok(exe) = std::env::current_exe() else {
        return Ok(());
    };
    let opts = CommandRunOptions {
        pin_cpus: config.pin_cpus.clone(),
        perf_stat: true,
        measure_rss_via_time: false,
        scratch_dir: None,
    };

    for entry in entries {
        let mut args = vec![
            "bench-m3".to_string(),
            "--scale".to_string(),
            config.effective_scale().slug().to_string(),
            "--threads".to_string(),
            effective_threads.to_string(),
            "--spin-iters".to_string(),
            config.spin_iters.to_string(),
            "--perf-worker".to_string(),
            format!("micro:{}:{}", entry.benchmark, entry.variant),
        ];
        if config.is_smoke() {
            args.push("--smoke".to_string());
        }
        let outcome = run_monitored_command(&exe, &args, &opts)?;
        if !outcome.status.success() {
            return Err(ArborError::InvalidData {
                context: "attach_micro_kernel_perf_stat",
                reason: format!(
                    "perf-worker micro:{}:{} failed ({}): {}",
                    entry.benchmark,
                    entry.variant,
                    outcome.status,
                    outcome.stderr.trim()
                ),
            });
        }
        entry.perf_stat = outcome.perf;
    }

    Ok(())
}

#[allow(clippy::too_many_arguments)]
fn build_micro_entry(
    benchmark: &str,
    variant: &str,
    backend: &str,
    items_per_call: usize,
    item_unit: &str,
    num_bins: usize,
    logical_bytes_per_call: usize,
    warmup_iters: usize,
    timed_iters: usize,
    batch_size: usize,
    durations_ns: &[u128],
    hist: &[HistBin],
    counts: &[u32],
) -> Result<MicroKernelBenchEntry> {
    let stats = compute_latency_stats_from_durations(durations_ns, batch_size)?;
    let median_secs = (stats.median_ns * 1e-9).max(1e-12);
    let checksum_u64 = checksum_histogram(hist, counts);

    Ok(MicroKernelBenchEntry {
        benchmark: benchmark.to_string(),
        variant: variant.to_string(),
        backend: backend.to_string(),
        items_per_call,
        item_unit: item_unit.to_string(),
        num_bins,
        logical_bytes_per_call,
        warmup_iters,
        timed_iters,
        batch_size,
        stats,
        throughput_m_items_per_sec: (items_per_call as f64) / median_secs / 1e6,
        throughput_gb_per_sec: (logical_bytes_per_call as f64) / median_secs / 1e9,
        bit_exact_verified: true,
        checksum_u64,
        checksum_hex: format!("0x{checksum_u64:016x}"),
        perf_stat: None,
    })
}

fn assert_hist_bit_exact(
    benchmark: &str,
    variant: &str,
    ref_hist: &[HistBin],
    ref_counts: &[u32],
    got_hist: &[HistBin],
    got_counts: &[u32],
) -> Result<()> {
    if ref_hist.len() != got_hist.len() || ref_counts.len() != got_counts.len() {
        return Err(ArborError::ShapeMismatch {
            context: "assert_hist_bit_exact",
            expected: ref_hist.len(),
            actual: got_hist.len(),
        });
    }
    for (idx, ((&r_h, &g_h), (&r_c, &g_c))) in ref_hist
        .iter()
        .zip(got_hist.iter())
        .zip(ref_counts.iter().zip(got_counts.iter()))
        .enumerate()
    {
        if r_c != g_c {
            return Err(ArborError::InvalidData {
                context: "assert_hist_bit_exact",
                reason: format!(
                    "{benchmark}/{variant}: bin {idx} count mismatch (expected {r_c}, got {g_c})"
                ),
            });
        }
        if r_h.sum_grad.to_bits() != g_h.sum_grad.to_bits()
            || r_h.sum_hess.to_bits() != g_h.sum_hess.to_bits()
        {
            return Err(ArborError::InvalidData {
                context: "assert_hist_bit_exact",
                reason: format!(
                    "{benchmark}/{variant}: bin {idx} 0-ULP mismatch: expected ({:e} [0x{:016x}], {:e} [0x{:016x}]), got ({:e} [0x{:016x}], {:e} [0x{:016x}])",
                    r_h.sum_grad,
                    r_h.sum_grad.to_bits(),
                    r_h.sum_hess,
                    r_h.sum_hess.to_bits(),
                    g_h.sum_grad,
                    g_h.sum_grad.to_bits(),
                    g_h.sum_hess,
                    g_h.sum_hess.to_bits(),
                ),
            });
        }
    }
    Ok(())
}

fn collect_micro_kernel_speedups(
    entries: &[MicroKernelBenchEntry],
    out: &mut Vec<MicroKernelSpeedupSummary>,
) {
    let mut seen: Vec<&str> = Vec::new();
    for e in entries {
        if !seen.contains(&e.benchmark.as_str()) {
            seen.push(e.benchmark.as_str());
        }
    }
    for bench in seen {
        push_micro_speedup(entries, bench, "scalar", "avx2", out);
        push_micro_speedup(entries, bench, "dense_u8_scalar", "dense_u8_avx2", out);
        push_micro_speedup(entries, bench, "dense_u8_scalar", "sparse_u8", out);
        push_micro_speedup(entries, bench, "dense_u8_avx2", "sparse_u8", out);
    }
}

fn push_micro_speedup(
    entries: &[MicroKernelBenchEntry],
    benchmark: &str,
    baseline_variant: &str,
    optimized_variant: &str,
    out: &mut Vec<MicroKernelSpeedupSummary>,
) {
    let base = entries
        .iter()
        .find(|e| e.benchmark == benchmark && e.variant == baseline_variant);
    let opt = entries
        .iter()
        .find(|e| e.benchmark == benchmark && e.variant == optimized_variant);
    if let (Some(b), Some(o)) = (base, opt) {
        out.push(MicroKernelSpeedupSummary {
            benchmark: benchmark.to_string(),
            baseline_variant: baseline_variant.to_string(),
            optimized_variant: optimized_variant.to_string(),
            baseline_median_ns: b.stats.median_ns,
            optimized_median_ns: o.stats.median_ns,
            median_speedup_ratio: b.stats.median_ns / o.stats.median_ns.max(1e-9),
            baseline_mean_ns: b.stats.mean_ns,
            optimized_mean_ns: o.stats.mean_ns,
            mean_speedup_ratio: b.stats.mean_ns / o.stats.mean_ns.max(1e-9),
        });
    }
}

// ============================================================================
// Suite 2: Oracle Parity (`oracle-parity`)
// ============================================================================

#[allow(clippy::too_many_arguments)]
fn run_oracle_parity_suite(
    config: &M3BenchConfig,
    scale: M3Scale,
    effective_threads: usize,
    lgb_bin: Option<&ResolvedBinary>,
    xgb_bin: Option<&ResolvedBinary>,
    can_collect_perf: bool,
    pool_nt: &ThreadPool,
    pool_1t: &ThreadPool,
) -> Result<Vec<M3WorkloadParityReport>> {
    let has_external = lgb_bin.is_some() || xgb_bin.is_some();
    let work_guard = if has_external {
        Some(M3WorkDirHandle::prepare(config.work_dir.as_deref())?)
    } else {
        None
    };

    let mut reports = Vec::with_capacity(config.workloads.len());
    for &kind in &config.workloads {
        reports.push(run_single_oracle_parity_workload(
            kind,
            config,
            scale,
            effective_threads,
            lgb_bin,
            xgb_bin,
            can_collect_perf,
            work_guard.as_ref().map(M3WorkDirHandle::path),
            pool_nt,
            pool_1t,
        )?);
    }
    Ok(reports)
}

#[allow(clippy::too_many_arguments)]
fn run_single_oracle_parity_workload(
    kind: WorkloadKind,
    config: &M3BenchConfig,
    scale: M3Scale,
    effective_threads: usize,
    lgb_bin: Option<&ResolvedBinary>,
    xgb_bin: Option<&ResolvedBinary>,
    can_collect_perf: bool,
    root_work_dir: Option<&Path>,
    pool_nt: &ThreadPool,
    pool_1t: &ThreadPool,
) -> Result<M3WorkloadParityReport> {
    let wl_scale: WorkloadScale = scale.into();
    let spec = SyntheticSpec::for_workload(kind, wl_scale, config.seed);
    let t_gen = Instant::now();
    let dataset = spec.generate()?;
    let generate_ms = t_gen.elapsed().as_secs_f64() * 1000.0;
    let checksum = dataset.checksum_u64();

    let train_rows = split_train_row_count(dataset.n_rows, config.train_fraction);
    let (train_ds, test_ds) = dataset.split_train_test(train_rows)?;

    let mut runs = Vec::new();
    let mut predictions_by_engine: BTreeMap<M3OracleEngine, Vec<f64>> = BTreeMap::new();

    // 1. ArborSum Leaf-Wise (always) and optional Depth-Wise (`--include-depthwise`)
    let mut arborsum_engines = vec![(
        M3OracleEngine::ArborsumLeafwise,
        TreeGrowthPolicy::LeafWise {
            num_leaves: config.num_leaves,
            max_depth: config.max_depth,
        },
    )];
    if config.include_depthwise {
        arborsum_engines.push((
            M3OracleEngine::ArborsumDepthwise,
            TreeGrowthPolicy::DepthWise {
                max_depth: config.max_depth.unwrap_or(6),
                max_leaves: None,
            },
        ));
    }

    for (engine, policy) in arborsum_engines {
        let (mut metrics, preds) = run_arborsum_engine(
            kind,
            policy,
            scale,
            effective_threads,
            &train_ds,
            &test_ds,
            config,
            pool_nt,
            pool_1t,
        )?;
        if can_collect_perf {
            let (perf_stat, worker_rss) =
                collect_arborsum_oracle_perf_stat(config, effective_threads, kind, engine)?;
            metrics.perf_stat = perf_stat;
            if worker_rss.is_some() {
                metrics.peak_rss_kb = worker_rss;
            }
        }
        predictions_by_engine.insert(engine, preds);
        runs.push(M3OracleEngineReport {
            engine,
            outcome: M3OracleRunStatus::Completed(Box::new(metrics)),
        });
    }

    // 2. Shared CSV serialization only when at least one external C++ oracle binary is present.
    let mut csv_write_ms = 0.0f64;
    let mut wl_paths: Option<(PathBuf, PathBuf, PathBuf)> = None;
    if let Some(root_dir) = root_work_dir {
        let wl_dir = root_dir.join(kind.slug());
        std::fs::create_dir_all(&wl_dir).map_err(|err| ArborError::Io {
            context: "run_single_oracle_parity_workload",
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
        csv_write_ms = t_csv.elapsed().as_secs_f64() * 1000.0;
        wl_paths = Some((wl_dir, train_csv, test_csv));
    }

    // 3. LightGBM col-wise and row-wise
    for (engine, force_col_wise) in [
        (M3OracleEngine::LightgbmCol, true),
        (M3OracleEngine::LightgbmRow, false),
    ] {
        match (lgb_bin, &wl_paths) {
            (Some(bin), Some((wl_dir, train_csv, test_csv))) => {
                let (metrics, preds) = run_lightgbm_m3_engine(
                    &bin.path,
                    force_col_wise,
                    effective_threads,
                    &train_ds,
                    &test_ds,
                    train_csv,
                    test_csv,
                    wl_dir,
                    config,
                    can_collect_perf,
                )?;
                predictions_by_engine.insert(engine, preds);
                runs.push(M3OracleEngineReport {
                    engine,
                    outcome: M3OracleRunStatus::Completed(Box::new(metrics)),
                });
            }
            _ => {
                runs.push(M3OracleEngineReport {
                    engine,
                    outcome: M3OracleRunStatus::Skipped {
                        reason: format!(
                            "{ENV_LIGHTGBM_BIN} not set and '{DEFAULT_LIGHTGBM_EXE}' not found on PATH"
                        ),
                    },
                });
            }
        }
    }

    // 4. XGBoost lossguide (+ optional depthwise when `--include-depthwise`)
    let mut xgb_modes = vec![(M3OracleEngine::XgboostLossguide, "lossguide")];
    if config.include_depthwise {
        xgb_modes.push((M3OracleEngine::XgboostDepthwise, "depthwise"));
    }
    for (engine, grow_policy) in xgb_modes {
        match (xgb_bin, &wl_paths) {
            (Some(bin), Some((wl_dir, train_csv, test_csv))) => {
                let (metrics, preds) = run_xgb_m3_engine(
                    &bin.path,
                    grow_policy,
                    effective_threads,
                    &test_ds,
                    train_csv,
                    test_csv,
                    wl_dir,
                    config,
                    can_collect_perf,
                )?;
                predictions_by_engine.insert(engine, preds);
                runs.push(M3OracleEngineReport {
                    engine,
                    outcome: M3OracleRunStatus::Completed(Box::new(metrics)),
                });
            }
            _ => {
                runs.push(M3OracleEngineReport {
                    engine,
                    outcome: M3OracleRunStatus::Skipped {
                        reason: format!(
                            "{ENV_XGBOOST_BIN} not set and '{DEFAULT_XGBOOST_EXE}' not found on PATH"
                        ),
                    },
                });
            }
        }
    }

    // 5. Pairwise cross-engine numerical parity diagnostics
    let candidate_pairs = [
        (
            M3OracleEngine::ArborsumLeafwise,
            M3OracleEngine::LightgbmCol,
        ),
        (
            M3OracleEngine::ArborsumLeafwise,
            M3OracleEngine::LightgbmRow,
        ),
        (
            M3OracleEngine::ArborsumLeafwise,
            M3OracleEngine::XgboostLossguide,
        ),
        (
            M3OracleEngine::ArborsumLeafwise,
            M3OracleEngine::ArborsumDepthwise,
        ),
        (
            M3OracleEngine::ArborsumDepthwise,
            M3OracleEngine::XgboostDepthwise,
        ),
        (M3OracleEngine::LightgbmCol, M3OracleEngine::LightgbmRow),
        (
            M3OracleEngine::LightgbmCol,
            M3OracleEngine::XgboostLossguide,
        ),
        (
            M3OracleEngine::XgboostLossguide,
            M3OracleEngine::XgboostDepthwise,
        ),
    ];
    let mut parity = Vec::new();
    for (lhs_engine, rhs_engine) in candidate_pairs {
        if let (Some(lhs), Some(rhs)) = (
            predictions_by_engine.get(&lhs_engine),
            predictions_by_engine.get(&rhs_engine),
        ) {
            let metrics = compute_parity(lhs, rhs)?;
            parity.push(M3ParityComparisonReport {
                lhs_engine,
                rhs_engine,
                metrics,
            });
        }
    }

    Ok(M3WorkloadParityReport {
        workload: kind.slug().to_string(),
        task: if kind.is_binary() {
            "binary".to_string()
        } else {
            "regression".to_string()
        },
        scale: scale_slug(wl_scale).to_string(),
        seed: config.seed,
        n_rows: dataset.n_rows,
        n_train: train_ds.n_rows,
        n_test: test_ds.n_rows,
        n_cols: dataset.n_cols,
        dataset_checksum_hex: format!("0x{checksum:016x}"),
        generate_ms,
        csv_write_ms,
        runs,
        parity,
    })
}

#[allow(clippy::too_many_arguments)]
fn run_arborsum_engine(
    kind: WorkloadKind,
    policy: TreeGrowthPolicy,
    scale: M3Scale,
    effective_threads: usize,
    train_ds: &SyntheticDataset,
    test_ds: &SyntheticDataset,
    config: &M3BenchConfig,
    pool_nt: &ThreadPool,
    pool_1t: &ThreadPool,
) -> Result<(M3OracleRunMetrics, Vec<f64>)> {
    let objective = if kind.is_binary() {
        ObjectiveSpec::BinaryLogLoss
    } else {
        ObjectiveSpec::L2
    };
    let boost_cfg = config.build_boosting_config(
        objective,
        policy,
        config.n_estimators,
        train_ds.n_rows,
        effective_threads,
    );
    let train_view = RowMajorView::try_new(&train_ds.features, train_ds.n_rows, train_ds.n_cols)?;
    let test_view = RowMajorView::try_new(&test_ds.features, test_ds.n_rows, test_ds.n_cols)?;
    let fit_opts = FitOptions::new().with_feature_kinds(&train_ds.feature_kinds);

    // Phase 1: Quantization
    let t_quant = Instant::now();
    let (qds, mappers) = QuantizedDataset::from_row_major_f32(
        train_view,
        &train_ds.feature_kinds,
        &boost_cfg.binning,
        &boost_cfg.determinism,
        pool_nt,
    )?;
    let quantize_ms = t_quant.elapsed().as_secs_f64() * 1000.0;

    // Phase 2: Boosting
    let booster = GbdtBooster::new(boost_cfg)?;
    let t_boost = Instant::now();
    let model =
        booster.fit_quantized_with_pool(&qds, &mappers, &train_ds.targets, fit_opts, pool_nt)?;
    let boost_ms = t_boost.elapsed().as_secs_f64() * 1000.0;
    let train_total_ms = quantize_ms + boost_ms;

    // Phase 3: Zero-alloc batch prediction
    let mut preds = vec![0.0f64; test_ds.n_rows];
    let t_pred = Instant::now();
    model.predict_row_major_f32_into(test_view, &mut preds, pool_nt)?;
    let predict_ms = t_pred.elapsed().as_secs_f64() * 1000.0;

    // Strict `1T == NT` determinism verification when `deterministic == true`
    let (det_verified, det_checked_trees) = if config.deterministic {
        let check_trees = match scale {
            M3Scale::Smoke | M3Scale::Standard => config.n_estimators,
            M3Scale::Full => config.n_estimators.min(5),
        };
        let owned_alt_pool = if effective_threads == 1 {
            Some(ThreadPool::with_spin_iters(2, config.spin_iters)?)
        } else {
            None
        };
        let alt_pool = owned_alt_pool.as_ref().unwrap_or(pool_1t);
        let alt_threads = alt_pool.num_threads();

        let alt_cfg = config.build_boosting_config(
            objective,
            policy,
            check_trees,
            train_ds.n_rows,
            alt_threads,
        );
        let (qds_alt, mappers_alt) = QuantizedDataset::from_row_major_f32(
            train_view,
            &train_ds.feature_kinds,
            &alt_cfg.binning,
            &alt_cfg.determinism,
            alt_pool,
        )?;
        if qds != qds_alt || mappers != mappers_alt {
            return Err(ArborError::InvalidData {
                context: "run_arborsum_engine::determinism",
                reason: format!(
                    "{}: quantization diverged between {effective_threads}T and {alt_threads}T",
                    kind.slug()
                ),
            });
        }
        let alt_booster = GbdtBooster::new(alt_cfg)?;
        let alt_model = alt_booster.fit_quantized_with_pool(
            &qds_alt,
            &mappers_alt,
            &train_ds.targets,
            fit_opts,
            alt_pool,
        )?;
        let check_n = check_trees as usize;
        if model.ensemble().base_scores() != alt_model.ensemble().base_scores()
            || model.ensemble().trees().get(..check_n) != Some(alt_model.ensemble().trees())
        {
            return Err(ArborError::InvalidData {
                context: "run_arborsum_engine::determinism",
                reason: format!(
                    "{}: fitted ensemble diverged between {effective_threads}T and {alt_threads}T over {check_n} trees",
                    kind.slug()
                ),
            });
        }

        let mut preds_alt = vec![0.0f64; test_ds.n_rows];
        model.predict_row_major_f32_into(test_view, &mut preds_alt, alt_pool)?;
        assert_f64_slice_bit_exact("run_arborsum_engine::determinism", &preds, &preds_alt)?;

        (Some(true), Some(check_n))
    } else {
        (None, None)
    };

    let eval = evaluate_predictions(test_ds, &preds)?;
    let total_leaves: usize = model
        .ensemble()
        .trees()
        .iter()
        .map(|t| t.num_leaves() as usize)
        .sum();

    Ok((
        M3OracleRunMetrics {
            quantize_ms: Some(quantize_ms),
            boost_ms: Some(boost_ms),
            train_total_ms,
            predict_ms,
            peak_rss_kb: read_self_peak_rss_kb(),
            eval,
            num_trees: Some(model.num_trees()),
            total_leaves: Some(total_leaves),
            quantized_memory_bytes: Some(qds.memory_bytes()),
            determinism_1t_vs_nt_verified: det_verified,
            determinism_checked_trees: det_checked_trees,
            xgb_phases: None,
            perf_stat: None,
        },
        preds,
    ))
}

fn collect_arborsum_oracle_perf_stat(
    config: &M3BenchConfig,
    effective_threads: usize,
    kind: WorkloadKind,
    engine: M3OracleEngine,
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
        "bench-m3".to_string(),
        "--scale".to_string(),
        config.effective_scale().slug().to_string(),
        "--seed".to_string(),
        config.seed.to_string(),
        "--threads".to_string(),
        effective_threads.to_string(),
        "--spin-iters".to_string(),
        config.spin_iters.to_string(),
        "--n-estimators".to_string(),
        config.n_estimators.to_string(),
        "--learning-rate".to_string(),
        config.learning_rate.to_string(),
        "--num-leaves".to_string(),
        config.num_leaves.to_string(),
        "--max-bin".to_string(),
        config.max_bin.to_string(),
        "--min-child-samples".to_string(),
        config.min_child_samples.to_string(),
        "--min-child-weight".to_string(),
        config.min_child_weight.to_string(),
        "--reg-lambda".to_string(),
        config.reg_lambda.to_string(),
        "--reg-alpha".to_string(),
        config.reg_alpha.to_string(),
        "--min-split-gain".to_string(),
        config.min_split_gain.to_string(),
        "--deterministic".to_string(),
        config.deterministic.to_string(),
        "--perf-worker".to_string(),
        format!("oracle:{}:{}", kind.slug(), engine.slug()),
    ];
    if let Some(d) = config.max_depth {
        args.push("--max-depth".to_string());
        args.push(d.to_string());
    }
    if config.include_depthwise {
        args.push("--include-depthwise".to_string());
    }
    if config.is_smoke() {
        args.push("--smoke".to_string());
    }

    let outcome = run_monitored_command(&exe, &args, &opts)?;
    if !outcome.status.success() {
        return Err(ArborError::InvalidData {
            context: "collect_arborsum_oracle_perf_stat",
            reason: format!(
                "perf-worker oracle:{}:{} failed ({}): {}",
                kind.slug(),
                engine.slug(),
                outcome.status,
                outcome.stderr.trim()
            ),
        });
    }
    Ok((outcome.perf, outcome.peak_rss_kb))
}

#[allow(clippy::too_many_arguments)]
fn run_lightgbm_m3_engine(
    lgb_bin: &Path,
    force_col_wise: bool,
    effective_threads: usize,
    train_ds: &SyntheticDataset,
    test_ds: &SyntheticDataset,
    train_csv: &Path,
    test_csv: &Path,
    wl_dir: &Path,
    cfg: &M3BenchConfig,
    perf_active: bool,
) -> Result<(M3OracleRunMetrics, Vec<f64>)> {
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

    let train_args = vec![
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
        format!("min_data_in_leaf={}", cfg.min_child_samples),
        format!("min_sum_hessian_in_leaf={}", cfg.min_child_weight),
        format!("lambda_l2={}", cfg.reg_lambda),
        format!("lambda_l1={}", cfg.reg_alpha),
        format!("min_gain_to_split={}", cfg.min_split_gain),
        format!("num_threads={effective_threads}"),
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

    let train_opts = CommandRunOptions {
        pin_cpus: cfg.pin_cpus.clone(),
        perf_stat: perf_active,
        measure_rss_via_time: true,
        scratch_dir: Some(wl_dir.to_path_buf()),
    };
    let train_out = run_monitored_command(lgb_bin, &train_args, &train_opts)?;
    if !train_out.status.success() {
        return Err(ArborError::Io {
            context: "run_lightgbm_m3_engine::train",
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
        format!("num_threads={effective_threads}"),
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
            context: "run_lightgbm_m3_engine::predict",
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
        M3OracleRunMetrics {
            quantize_ms: None,
            boost_ms: None,
            train_total_ms: train_out.wall_ms,
            predict_ms: pred_out.wall_ms,
            peak_rss_kb: train_out.peak_rss_kb,
            eval,
            num_trees: None,
            total_leaves: None,
            quantized_memory_bytes: None,
            determinism_1t_vs_nt_verified: None,
            determinism_checked_trees: None,
            xgb_phases: None,
            perf_stat: train_out.perf,
        },
        preds,
    ))
}

#[allow(clippy::too_many_arguments)]
fn run_xgb_m3_engine(
    xgb_bin: &Path,
    grow_policy: &str,
    effective_threads: usize,
    test_ds: &SyntheticDataset,
    train_csv: &Path,
    test_csv: &Path,
    wl_dir: &Path,
    cfg: &M3BenchConfig,
    perf_active: bool,
) -> Result<(M3OracleRunMetrics, Vec<f64>)> {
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

    let args = vec![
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
        effective_threads.to_string(),
        "--seed".to_string(),
        (cfg.seed & (i64::MAX as u64)).to_string(),
        "--raw-margin".to_string(),
        "0".to_string(),
    ];

    let opts = CommandRunOptions {
        pin_cpus: cfg.pin_cpus.clone(),
        perf_stat: perf_active,
        measure_rss_via_time: false,
        scratch_dir: Some(wl_dir.to_path_buf()),
    };
    let out = run_monitored_command(xgb_bin, &args, &opts)?;
    if !out.status.success() {
        return Err(ArborError::Io {
            context: "run_xgb_m3_engine",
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
        context: "run_xgb_m3_engine::metrics_json",
        message: format!("failed to read '{}': {err}", metrics_path.display()),
    })?;
    let phases: XgbPhaseMetrics =
        serde_json::from_str(&metrics_text).map_err(|err| ArborError::InvalidData {
            context: "run_xgb_m3_engine::metrics_json",
            reason: format!("malformed xgb_oracle metrics JSON: {err}"),
        })?;
    let peak_rss_kb = u64::try_from(phases.peak_rss_kb).ok();

    Ok((
        M3OracleRunMetrics {
            quantize_ms: None,
            boost_ms: None,
            train_total_ms: phases.train_wall_ms,
            predict_ms: phases.predict_wall_ms,
            peak_rss_kb,
            eval,
            num_trees: None,
            total_leaves: None,
            quantized_memory_bytes: None,
            determinism_1t_vs_nt_verified: None,
            determinism_checked_trees: None,
            xgb_phases: Some(phases),
            perf_stat: out.perf,
        },
        preds,
    ))
}

// ============================================================================
// Suite 3: CPU Inference Latency & Batch Scaling (`inference-latency`)
// ============================================================================

fn run_inference_latency_suite(
    config: &M3BenchConfig,
    scale: M3Scale,
    pool_nt: &ThreadPool,
    pool_1t: &ThreadPool,
) -> Result<Vec<InferenceLatencyEntry>> {
    let (n_rows, n_cols, tree_counts, single_warmup, single_samples, batch_warmup, batch_iters): (
        usize,
        usize,
        &[u32],
        usize,
        usize,
        usize,
        usize,
    ) = match scale {
        M3Scale::Smoke => (2_000, 24, &[50], 64, 400, 2, 10),
        M3Scale::Standard => (50_000, 64, &[50, 200], 512, 2_000, 3, 25),
        M3Scale::Full => (100_000, 64, &[50, 200], 2_000, 10_000, 5, 40),
    };

    let spec = SyntheticSpec {
        kind: WorkloadKind::DenseRegression,
        scale: scale.into(),
        n_rows,
        n_cols,
        seed: config.seed,
    };
    let dataset = spec.generate()?;
    let train_rows = split_train_row_count(dataset.n_rows, config.train_fraction);
    let (train_ds, test_ds) = dataset.split_train_test(train_rows)?;

    let train_view = RowMajorView::try_new(&train_ds.features, train_ds.n_rows, train_ds.n_cols)?;
    let test_view = RowMajorView::try_new(&test_ds.features, test_ds.n_rows, test_ds.n_cols)?;
    let test_features_f64: Vec<f64> = test_ds.features.iter().map(|&v| f64::from(v)).collect();

    // Quantize once and reuse across `50`-tree and `200`-tree model fits.
    let base_policy = TreeGrowthPolicy::LeafWise {
        num_leaves: config.num_leaves,
        max_depth: config.max_depth,
    };
    let quant_cfg = config.build_boosting_config(
        ObjectiveSpec::L2,
        base_policy,
        50,
        train_ds.n_rows,
        pool_nt.num_threads(),
    );
    let (qds, mappers) = QuantizedDataset::from_row_major_f32(
        train_view,
        &train_ds.feature_kinds,
        &quant_cfg.binning,
        &quant_cfg.determinism,
        pool_nt,
    )?;

    // Pre-allocate all prediction output buffers outside timed loops.
    let mut single_f32_preds = vec![0.0f64; test_ds.n_rows];
    let mut single_f64_preds = vec![0.0f64; test_ds.n_rows];
    let mut batch_out_1t = vec![0.0f64; test_ds.n_rows];
    let mut batch_out_nt = vec![0.0f64; test_ds.n_rows];

    let mut entries = Vec::with_capacity(tree_counts.len());
    for &n_trees in tree_counts {
        let boost_cfg = config.build_boosting_config(
            ObjectiveSpec::L2,
            base_policy,
            n_trees,
            train_ds.n_rows,
            pool_nt.num_threads(),
        );
        let booster = GbdtBooster::new(boost_cfg)?;
        let model = booster.fit_quantized_with_pool(
            &qds,
            &mappers,
            &train_ds.targets,
            FitOptions::new().with_feature_kinds(&train_ds.feature_kinds),
            pool_nt,
        )?;

        entries.push(measure_model_inference(
            &model,
            &test_ds,
            test_view,
            &test_features_f64,
            single_warmup,
            single_samples,
            batch_warmup,
            batch_iters,
            &mut single_f32_preds,
            &mut single_f64_preds,
            &mut batch_out_1t,
            &mut batch_out_nt,
            pool_1t,
            pool_nt,
        )?);
    }

    Ok(entries)
}

#[allow(clippy::too_many_arguments)]
fn measure_model_inference(
    model: &GbdtModel,
    test_ds: &SyntheticDataset,
    test_view: RowMajorView<'_, f32>,
    test_features_f64: &[f64],
    single_warmup: usize,
    single_samples: usize,
    batch_warmup: usize,
    batch_iters: usize,
    single_f32_preds: &mut [f64],
    single_f64_preds: &mut [f64],
    batch_out_1t: &mut [f64],
    batch_out_nt: &mut [f64],
    pool_1t: &ThreadPool,
    pool_nt: &ThreadPool,
) -> Result<InferenceLatencyEntry> {
    let n_test = test_ds.n_rows;
    let n_cols = test_ds.n_cols;

    // 1. Single-row `predict_row_f32`
    for i in 0..single_warmup {
        let r = i % n_test;
        let row = &test_ds.features[r * n_cols..(r + 1) * n_cols];
        black_box(model.predict_row_f32(black_box(row))?);
    }
    let mut single_f32_ns = Vec::with_capacity(single_samples);
    for i in 0..single_samples {
        let r = i % n_test;
        let row = &test_ds.features[r * n_cols..(r + 1) * n_cols];
        let t0 = Instant::now();
        let pred = model.predict_row_f32(black_box(row))?;
        let dt = t0.elapsed().as_nanos();
        black_box(pred);
        single_f32_ns.push(dt);
    }
    for (r, slot) in single_f32_preds.iter_mut().enumerate() {
        let row = &test_ds.features[r * n_cols..(r + 1) * n_cols];
        *slot = model.predict_row_f32(row)?;
    }

    // 2. Single-row `predict_row_f64`
    for i in 0..single_warmup {
        let r = i % n_test;
        let row = &test_features_f64[r * n_cols..(r + 1) * n_cols];
        black_box(model.predict_row_f64(black_box(row))?);
    }
    let mut single_f64_ns = Vec::with_capacity(single_samples);
    for i in 0..single_samples {
        let r = i % n_test;
        let row = &test_features_f64[r * n_cols..(r + 1) * n_cols];
        let t0 = Instant::now();
        let pred = model.predict_row_f64(black_box(row))?;
        let dt = t0.elapsed().as_nanos();
        black_box(pred);
        single_f64_ns.push(dt);
    }
    for (r, slot) in single_f64_preds.iter_mut().enumerate() {
        let row = &test_features_f64[r * n_cols..(r + 1) * n_cols];
        *slot = model.predict_row_f64(row)?;
    }

    // 3. Zero-alloc batch `predict_row_major_f32_into` (1T)
    for _ in 0..batch_warmup {
        model.predict_row_major_f32_into(black_box(test_view), batch_out_1t, pool_1t)?;
        black_box(batch_out_1t.as_ptr());
    }
    let mut batch_1t_ns = Vec::with_capacity(batch_iters);
    for _ in 0..batch_iters {
        let t0 = Instant::now();
        model.predict_row_major_f32_into(black_box(test_view), black_box(batch_out_1t), pool_1t)?;
        let dt = t0.elapsed().as_nanos();
        black_box(batch_out_1t[0]);
        batch_1t_ns.push(dt);
    }

    // 4. Zero-alloc batch `predict_row_major_f32_into` (NT)
    for _ in 0..batch_warmup {
        model.predict_row_major_f32_into(black_box(test_view), batch_out_nt, pool_nt)?;
        black_box(batch_out_nt.as_ptr());
    }
    let mut batch_nt_ns = Vec::with_capacity(batch_iters);
    for _ in 0..batch_iters {
        let t0 = Instant::now();
        model.predict_row_major_f32_into(black_box(test_view), black_box(batch_out_nt), pool_nt)?;
        let dt = t0.elapsed().as_nanos();
        black_box(batch_out_nt[0]);
        batch_nt_ns.push(dt);
    }

    // 5. Strict 0-ULP verification: `single_f32 == single_f64 == batch_1t == batch_nt`
    assert_f64_slice_bit_exact(
        "inference::single_f32_vs_f64",
        single_f32_preds,
        single_f64_preds,
    )?;
    assert_f64_slice_bit_exact("inference::single_vs_batch", single_f32_preds, batch_out_1t)?;
    assert_f64_slice_bit_exact("inference::batch_1t_vs_nt", batch_out_1t, batch_out_nt)?;

    let single_f32_stats = compute_latency_stats_from_durations(&single_f32_ns, 1)?;
    let single_f64_stats = compute_latency_stats_from_durations(&single_f64_ns, 1)?;
    let batch_1t_stats = compute_latency_stats_from_durations(&batch_1t_ns, 1)?;
    let batch_nt_stats = compute_latency_stats_from_durations(&batch_nt_ns, 1)?;

    let n_test_f64 = n_test.max(1) as f64;
    let batch_1t_secs = (batch_1t_stats.median_ns * 1e-9).max(1e-12);
    let batch_nt_secs = (batch_nt_stats.median_ns * 1e-9).max(1e-12);
    let total_leaves: usize = model
        .ensemble()
        .trees()
        .iter()
        .map(|t| t.num_leaves() as usize)
        .sum();
    let num_leaves = match model.config().growth.policy {
        TreeGrowthPolicy::LeafWise { num_leaves, .. } => num_leaves,
        TreeGrowthPolicy::DepthWise { max_leaves, .. } => max_leaves.unwrap_or(0),
    };
    let checksum_u64 = checksum_f64_slice(batch_out_nt);

    Ok(InferenceLatencyEntry {
        workload: test_ds.kind.slug().to_string(),
        n_trees: model.num_trees(),
        num_leaves,
        total_leaves,
        n_features: n_cols,
        n_test_rows: n_test,
        threads: pool_nt.num_threads(),
        single_row_samples: single_samples,
        batch_timed_iters: batch_iters,
        single_f32_stats,
        single_f64_stats,
        batch_1t_ns_per_row: batch_1t_stats.median_ns / n_test_f64,
        batch_1t_mrows_per_sec: n_test_f64 / batch_1t_secs / 1e6,
        batch_1t_stats,
        batch_nt_ns_per_row: batch_nt_stats.median_ns / n_test_f64,
        batch_nt_mrows_per_sec: n_test_f64 / batch_nt_secs / 1e6,
        batch_scaling_speedup: batch_1t_stats.median_ns / batch_nt_stats.median_ns.max(1e-9),
        batch_nt_stats,
        single_vs_batch_bit_exact: true,
        batch_1t_vs_nt_bit_exact: true,
        checksum_u64,
        checksum_hex: format!("0x{checksum_u64:016x}"),
    })
}

// ============================================================================
// Markdown Rendering
// ============================================================================

/// Renders an [`M3BenchReport`] as GitHub-Flavored Markdown tables.
#[must_use]
pub fn render_m3_bench_markdown(report: &M3BenchReport) -> String {
    let mut out = String::new();
    let _ = writeln!(
        out,
        "# ArborSum M3 Benchmark & C++ Parity Report (v{})\n",
        report.arborsum_version
    );

    let thread_origin = match report.requested_threads {
        Some(n) => format!("{n} (explicit)"),
        None => format!("{} (topology auto)", report.effective_threads),
    };
    let mode = if report.smoke { "smoke" } else { "full" };
    let depth_str = report
        .max_depth
        .map_or_else(|| "unconstrained".to_string(), |d| d.to_string());
    let pin_str = report.pin_cpus.as_deref().unwrap_or("unpinned");

    let _ = writeln!(
        out,
        "- **Config:** suite=`{}`, scale=`{}`, seed=`{}`, threads=`{}`, spin_iters=`{}`, backend=`{}`, avx2_available=`{}`, mode=`{}`, pin_cpus=`{}`",
        report.suite,
        report.scale,
        report.seed,
        thread_origin,
        report.spin_iters,
        report.backend_mode,
        report.avx2_available,
        mode,
        pin_str
    );
    let _ = writeln!(
        out,
        "- **GBDT Alignment:** n_estimators=`{}`, lr=`{}`, num_leaves=`{}`, max_bin=`{}`, max_depth=`{}`, min_child_samples=`{}`, min_child_weight=`{}`, reg_lambda=`{}`, reg_alpha=`{}`, min_split_gain=`{}`, deterministic=`{}`, include_depthwise=`{}`",
        report.n_estimators,
        report.learning_rate,
        report.num_leaves,
        report.max_bin,
        depth_str,
        report.min_child_samples,
        report.min_child_weight,
        report.reg_lambda,
        report.reg_alpha,
        report.min_split_gain,
        report.deterministic,
        report.include_depthwise
    );
    let _ = writeln!(
        out,
        "- **CPU Topology:** online=`{}` ({}), allowed=`{}` ({}), l3_coherent=`{}` ({}), off_ring=`{}` ({}), available_parallelism=`{}`, default_threads=`{}`, sysfs_detected=`{}`",
        format_cpu_list(&report.topology.online_cpus),
        report.topology.online_cpus.len(),
        format_cpu_list(&report.topology.allowed_cpus),
        report.topology.allowed_cpus.len(),
        format_cpu_list(&report.topology.l3_coherent_cpus),
        report.topology.l3_coherent_cpus.len(),
        format_cpu_list(&report.topology.off_ring_cpus),
        report.topology.off_ring_cpus.len(),
        report.topology.available_parallelism,
        report.topology.default_num_threads,
        report.topology.sysfs_detected
    );
    if !report.oracle_parity.is_empty() {
        let _ = writeln!(
            out,
            "- **LightGBM:** `{}`",
            report.lightgbm_binary.as_deref().unwrap_or("not found")
        );
        let _ = writeln!(
            out,
            "- **XGBoost (`xgb_oracle`):** `{}`",
            report.xgboost_binary.as_deref().unwrap_or("not found")
        );
    }
    if let Some(avail) = &report.perf_availability {
        let _ = writeln!(
            out,
            "- **`perf stat` Status:** {}",
            format_perf_availability(avail)
        );
    }
    out.push('\n');

    // Section 1: Micro-Kernels
    if !report.micro_kernels.is_empty() {
        let _ = writeln!(
            out,
            "## Histogram Micro-Kernels (Scalar vs AVX2 & Sparse vs Dense)\n"
        );
        let _ = writeln!(
            out,
            "| Benchmark | Variant | Backend | Items | Bins | Median (us) | P95 (us) | Mean (us) | Mitems/s | GB/s | 0-ULP | Checksum |"
        );
        let _ = writeln!(
            out,
            "| :--- | :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | :---: | :--- |"
        );
        for m in &report.micro_kernels {
            let _ = writeln!(
                out,
                "| `{}` | `{}` | `{}` | {} {} | {} | {:.2} | {:.2} | {:.2} | {:.2} | {:.2} | {} | `{}` |",
                m.benchmark,
                m.variant,
                m.backend,
                m.items_per_call,
                m.item_unit,
                m.num_bins,
                m.stats.median_ns * 1e-3,
                m.stats.p95_ns * 1e-3,
                m.stats.mean_ns * 1e-3,
                m.throughput_m_items_per_sec,
                m.throughput_gb_per_sec,
                if m.bit_exact_verified { "PASS" } else { "FAIL" },
                m.checksum_hex
            );
        }
        out.push('\n');
    }

    if !report.micro_kernel_speedups.is_empty() {
        let _ = writeln!(out, "## Micro-Kernel Speedup Ratios\n");
        let _ = writeln!(
            out,
            "| Benchmark | Baseline | Optimized | Baseline Median (us) | Optimized Median (us) | Speedup (Median) | Speedup (Mean) |"
        );
        let _ = writeln!(out, "| :--- | :--- | :--- | ---: | ---: | ---: | ---: |");
        for s in &report.micro_kernel_speedups {
            let _ = writeln!(
                out,
                "| `{}` | `{}` | `{}` | {:.2} | {:.2} | {:.2}x | {:.2}x |",
                s.benchmark,
                s.baseline_variant,
                s.optimized_variant,
                s.baseline_median_ns * 1e-3,
                s.optimized_median_ns * 1e-3,
                s.median_speedup_ratio,
                s.mean_speedup_ratio
            );
        }
        out.push('\n');
    }

    // Section 2: Oracle Parity
    if !report.oracle_parity.is_empty() {
        let _ = writeln!(
            out,
            "## End-to-End GBDT & C++ Oracle Quality, Timing & Peak RSS\n"
        );
        let _ = writeln!(
            out,
            "| Workload | Engine | Status | Ground-Truth Metric | Quantize (ms) | Boost (ms) | Train Total (ms) | Predict (ms) | Peak RSS (MiB) | 1T==NT | Extra |"
        );
        let _ = writeln!(
            out,
            "| :--- | :--- | :--- | :--- | ---: | ---: | ---: | ---: | ---: | :---: | :--- |"
        );
        for wl in &report.oracle_parity {
            for run in &wl.runs {
                match &run.outcome {
                    M3OracleRunStatus::Completed(m) => {
                        let metric_str = match &m.eval {
                            GroundTruthEval::Regression(reg) => {
                                format!("RMSE={:.5} (R2={:.4})", reg.rmse, reg.r2)
                            }
                            GroundTruthEval::Binary(bin) => {
                                format!(
                                    "LogLoss={:.5} (Acc={:.2}%)",
                                    bin.logloss,
                                    bin.accuracy * 100.0
                                )
                            }
                        };
                        let quant_str = m
                            .quantize_ms
                            .map_or_else(|| "-".to_string(), |v| format!("{v:.2}"));
                        let boost_str = m
                            .boost_ms
                            .map_or_else(|| "-".to_string(), |v| format!("{v:.2}"));
                        let rss_str = m.peak_rss_kb.map_or_else(
                            || "-".to_string(),
                            |kb| format!("{:.2}", kb as f64 / 1024.0),
                        );
                        let det_str =
                            match (m.determinism_1t_vs_nt_verified, m.determinism_checked_trees) {
                                (Some(true), Some(n)) => format!("PASS ({n}t)"),
                                (Some(false), _) => "FAIL".to_string(),
                                _ => "-".to_string(),
                            };
                        let extra_str = if let Some(p) = &m.xgb_phases {
                            format!(
                                "csv={:.1}, dmat={:.1}, i0={:.1}, i1..n={:.1}",
                                p.csv_parse_ms, p.dmatrix_init_ms, p.iter0_ms, p.iter1_to_n_ms
                            )
                        } else if let (Some(trees), Some(leaves)) = (m.num_trees, m.total_leaves) {
                            format!("trees={trees}, leaves={leaves}")
                        } else {
                            "-".to_string()
                        };
                        let _ = writeln!(
                            out,
                            "| `{}` | `{}` | ok | {} | {} | {} | {:.2} | {:.2} | {} | {} | {} |",
                            wl.workload,
                            run.engine.slug(),
                            metric_str,
                            quant_str,
                            boost_str,
                            m.train_total_ms,
                            m.predict_ms,
                            rss_str,
                            det_str,
                            extra_str
                        );
                    }
                    M3OracleRunStatus::Skipped { reason } => {
                        let _ = writeln!(
                            out,
                            "| `{}` | `{}` | skipped | {} | - | - | - | - | - | - | - |",
                            wl.workload,
                            run.engine.slug(),
                            escape_md_cell(reason)
                        );
                    }
                }
            }
        }
        out.push('\n');

        let has_parity = report.oracle_parity.iter().any(|wl| !wl.parity.is_empty());
        if has_parity {
            let _ = writeln!(out, "## Cross-Engine Numerical Parity\n");
            let _ = writeln!(
                out,
                "| Workload | Pair | Max Abs Diff | Mean Abs Diff | RMSE | Pearson r | Spearman rho |"
            );
            let _ = writeln!(out, "| :--- | :--- | ---: | ---: | ---: | ---: | ---: |");
            for wl in &report.oracle_parity {
                for p in &wl.parity {
                    let _ = writeln!(
                        out,
                        "| `{}` | `{}` vs `{}` | {:.6e} | {:.6e} | {:.6e} | {:.6} | {:.6} |",
                        wl.workload,
                        p.lhs_engine.slug(),
                        p.rhs_engine.slug(),
                        p.metrics.max_abs_diff,
                        p.metrics.mean_abs_diff,
                        p.metrics.rmse,
                        p.metrics.pearson_r,
                        p.metrics.spearman_rho
                    );
                }
            }
            out.push('\n');
        }
    }

    // Section 3: Inference Latency & Batch Scaling
    if !report.inference_latency.is_empty() {
        let _ = writeln!(out, "## CPU Inference Latency & Zero-Alloc Batch Scaling\n");
        let _ = writeln!(
            out,
            "| Trees | Leaves | Test Rows | f32 Single p50/p95/p99 (ns) | f64 Single p50/p95/p99 (ns) | Batch 1T (ns/row) | Batch 1T (Mrows/s) | Batch NT (ns/row) | Batch NT (Mrows/s) | Scaling | 0-ULP | Checksum |"
        );
        let _ = writeln!(
            out,
            "| ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | :---: | :--- |"
        );
        for inf in &report.inference_latency {
            let exact = inf.single_vs_batch_bit_exact && inf.batch_1t_vs_nt_bit_exact;
            let _ = writeln!(
                out,
                "| {} | {} | {} | {:.1} / {:.1} / {:.1} | {:.1} / {:.1} / {:.1} | {:.2} | {:.2} | {:.2} | {:.2} | {:.2}x ({}T) | {} | `{}` |",
                inf.n_trees,
                inf.total_leaves,
                inf.n_test_rows,
                inf.single_f32_stats.median_ns,
                inf.single_f32_stats.p95_ns,
                inf.single_f32_stats.p99_ns,
                inf.single_f64_stats.median_ns,
                inf.single_f64_stats.p95_ns,
                inf.single_f64_stats.p99_ns,
                inf.batch_1t_ns_per_row,
                inf.batch_1t_mrows_per_sec,
                inf.batch_nt_ns_per_row,
                inf.batch_nt_mrows_per_sec,
                inf.batch_scaling_speedup,
                inf.threads,
                if exact { "PASS" } else { "FAIL" },
                inf.checksum_hex
            );
        }
        out.push('\n');
    }

    // Section 4: Hardware PMU Counters (when collected)
    let mut perf_rows: Vec<(String, String, &PerfStatSummary)> = Vec::new();
    for m in &report.micro_kernels {
        if let Some(perf) = &m.perf_stat {
            perf_rows.push((m.benchmark.clone(), m.variant.clone(), perf));
        }
    }
    for wl in &report.oracle_parity {
        for run in &wl.runs {
            if let M3OracleRunStatus::Completed(m) = &run.outcome
                && let Some(perf) = &m.perf_stat
            {
                perf_rows.push((wl.workload.clone(), run.engine.slug().to_string(), perf));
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
            "| Target | Variant / Engine | Cycles | Instructions | IPC | L1d Core Miss | LLC Miss | Branch Miss |"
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
// Private Utilities
// ============================================================================

fn parse_numerical_workload_slug(slug: &str) -> Result<WorkloadKind> {
    match slug {
        "dense-regression" | "dense-reg" => Ok(WorkloadKind::DenseRegression),
        "dense-binary" | "dense-bin" => Ok(WorkloadKind::DenseBinary),
        "streaming-quant-panel" | "quant-panel" => Ok(WorkloadKind::StreamingQuantPanel),
        "wide-sparse-efb" | "wide-sparse" => Ok(WorkloadKind::WideSparseEfb),
        _ => Err(ArborError::InvalidConfig {
            field: "perf_worker",
            reason: format!("unknown numerical workload slug '{slug}'"),
        }),
    }
}

fn split_train_row_count(n_rows: usize, train_fraction: f64) -> usize {
    ((n_rows as f64) * train_fraction)
        .round()
        .clamp(1.0, (n_rows.saturating_sub(1)).max(1) as f64) as usize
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

fn assert_f64_slice_bit_exact(context: &'static str, lhs: &[f64], rhs: &[f64]) -> Result<()> {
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
                    "0-ULP mismatch at index {idx}: lhs={a:e} (0x{:016x}) != rhs={b:e} (0x{:016x})",
                    a.to_bits(),
                    b.to_bits()
                ),
            });
        }
    }
    Ok(())
}

#[inline]
fn fnv1a_u64(mut hash: u64, word: u64) -> u64 {
    hash ^= word;
    hash.wrapping_mul(FNV1A_PRIME)
}

fn checksum_histogram(hist: &[HistBin], counts: &[u32]) -> u64 {
    let mut hash = FNV1A_OFFSET;
    hash = fnv1a_u64(hash, hist.len() as u64);
    for (&h, &c) in hist.iter().zip(counts.iter()) {
        hash = fnv1a_u64(hash, h.sum_grad.to_bits());
        hash = fnv1a_u64(hash, h.sum_hess.to_bits());
        hash = fnv1a_u64(hash, u64::from(c));
    }
    hash
}

fn checksum_f64_slice(values: &[f64]) -> u64 {
    let mut hash = FNV1A_OFFSET;
    hash = fnv1a_u64(hash, values.len() as u64);
    for &v in values {
        hash = fnv1a_u64(hash, v.to_bits());
    }
    hash
}

fn compute_latency_stats_from_durations(
    durations_ns: &[u128],
    batch_size: usize,
) -> Result<LatencyStats> {
    if durations_ns.is_empty() || batch_size == 0 {
        return Err(ArborError::InvalidData {
            context: "compute_latency_stats_from_durations",
            reason: format!(
                "invalid timing samples (len={}, batch_size={batch_size})",
                durations_ns.len()
            ),
        });
    }

    let n = durations_ns.len();
    let divisor = batch_size as f64;
    let mut samples = Vec::with_capacity(n);
    let mut sum_ns = 0.0f64;
    let mut total_raw_ns = 0u128;

    for &raw in durations_ns {
        total_raw_ns = total_raw_ns.saturating_add(raw);
        let dt = (raw as f64) / divisor;
        samples.push(dt);
        sum_ns += dt;
    }

    samples.sort_by(f64::total_cmp);

    let quantile = |q: f64| -> f64 {
        let pos = q * (n as f64);
        let idx = if pos <= 1.0 {
            0
        } else {
            (pos.ceil() as usize).saturating_sub(1).min(n - 1)
        };
        samples.get(idx).copied().unwrap_or(0.0)
    };

    let min_ns = samples.first().copied().unwrap_or(0.0);
    let max_ns = samples.last().copied().unwrap_or(0.0);
    let median_ns = if n % 2 == 1 {
        samples.get(n / 2).copied().unwrap_or(0.0)
    } else {
        let lo = samples.get(n / 2 - 1).copied().unwrap_or(0.0);
        let hi = samples.get(n / 2).copied().unwrap_or(0.0);
        0.5 * (lo + hi)
    };

    Ok(LatencyStats {
        min_ns,
        median_ns,
        p95_ns: quantile(0.95),
        p99_ns: quantile(0.99),
        max_ns,
        mean_ns: sum_ns / (n as f64),
        total_ms: (total_raw_ns as f64) * 1e-6,
    })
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

fn fmt_opt_pct(v: Option<f64>) -> String {
    v.map_or_else(|| "-".to_string(), |n| format!("{:.2}%", n * 100.0))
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

struct M3WorkDirHandle {
    path: PathBuf,
    cleanup_on_drop: bool,
}

impl M3WorkDirHandle {
    fn prepare(user_dir: Option<&Path>) -> Result<Self> {
        if let Some(dir) = user_dir {
            std::fs::create_dir_all(dir).map_err(|err| ArborError::Io {
                context: "M3WorkDirHandle::prepare",
                message: format!("failed creating work-dir '{}': {err}", dir.display()),
            })?;
            return Ok(Self {
                path: dir.to_path_buf(),
                cleanup_on_drop: false,
            });
        }

        let pid = std::process::id();
        let nonce = M3_WORKDIR_NONCE.fetch_add(1, Ordering::Relaxed);
        let dir = std::env::temp_dir().join(format!("arborsum-m3-bench-{pid}-{nonce}"));
        std::fs::create_dir_all(&dir).map_err(|err| ArborError::Io {
            context: "M3WorkDirHandle::prepare",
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

impl Drop for M3WorkDirHandle {
    fn drop(&mut self) {
        if self.cleanup_on_drop {
            let _ = std::fs::remove_dir_all(&self.path);
        }
    }
}
