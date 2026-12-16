//! Milestone M6 zero-dependency serialization, live bidirectional LightGBM/XGBoost interop,
//! safe branchless/array-layout CPU inference, and hardware-counter training sprint benchmarks.
//!
//! `m6_bench` is implemented entirely in safe Rust (`#![forbid(unsafe_code)]`) with zero
//! non-test `.unwrap()`/`.expect()`/`panic!()` calls and exposes three reproducible benchmark
//! suites via `arborsum-bench bench-m6`:
//!
//! 1. **Interop Parity (`interop-parity`)**:
//!    - Native `.arbor` v1 binary (`GbdtModel::to_arbor_bytes`/`from_arbor_bytes` plus
//!      `TreeEnsemble::from_arbor_bytes`) and strict RFC-8259 JSON (`to_json_string`/
//!      `from_json_str`) round-trips asserting `0`-ULP bit-exact `GbdtModel` predictions, byte
//!      sizes, and save/load throughput (`MB/s`).
//!    - Bidirectional self and live C++ LightGBM `.txt` interop across `L2`, `BinaryLogLoss`,
//!      `Poisson`, `MulticlassSoftmax(K=4)`, and `CategoricalRich` asserting
//!      `max_abs_diff <= 1e-12` in both directions (`LightGBM -> ArborSum` and
//!      `ArborSum -> LightGBM`).
//!    - Bidirectional self and live C++ XGBoost `.json` interop across the same five tasks
//!      asserting `max_abs_diff <= 1e-5` against live C++ `xgb_oracle` `f32` predictions
//!      (`--model-out` and `--model-in`) AND `max_abs_diff <= 1e-12` against `f64` round-trip.
//! 2. **Inference Sprint (`inference-sprint`)**:
//!    - Benchmarks safe branchless `FlatArrayTree<6>` (`depth=6`), 8-row deep ILP (`depth=8`),
//!      `0`-depth constant stumps, `ColMajor` stack row-tile transpose, `Csr` sparse batch
//!      inference, and mixed categorical ensembles across `1T` & `NT` (`RowMajor`/`ColMajor`/
//!      `Csr`, `f32`/`f64`, `50t`/`200t`, `10k` rows), verifying `0`-ULP `single == 1T == NT`
//!      and reporting `ns/row`, `Mrows/s`, scaling speedup, and optional `--perf-stat` counters.
//! 3. **Training Sprint (`training-sprint`)**:
//!    - Re-measures the M3/M4/M5 hotspot micro-kernels (`hist_subtract_100f_x_256b`,
//!      `hist_dense_u8_16b_heavy_dup`, `hist_dense_u16_2048_indexed`) and end-to-end workloads
//!      (`wide-sparse-efb`, `dense-u4-lowcard`, `dense-regression`, `multiclass-k4`) head-to-head
//!      against native C++ LightGBM and `xgb_oracle` with `1T == NT` `0`-ULP determinism checks
//!      and optional `--perf-stat` hardware counters.

#![forbid(unsafe_code)]

use std::collections::BTreeMap;
use std::ffi::OsStr;
use std::fmt::Write as _;
use std::fs::File;
use std::hint::black_box;
use std::io::{BufWriter, Write as _};
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicU64, Ordering};
use std::time::Instant;

use arborsum::{
    ArborError, BoostingConfig, ColMajorView, CsrView, EvalTargets, FeatureKind, FitOptions,
    FlatTree, GbdtBooster, GbdtModel, Metric, MulticlassLogLoss, ObjectiveSpec, PostTransform,
    Result, RowBlockView, RowMajorView, TreeEnsemble, TreeGrowthConfig, TreeGrowthPolicy,
};
use arborsum_core::{
    AlignedVec, BinningConfig, CpuTopology, DEFAULT_SPIN_ITERS, DeterminismConfig, GradHess,
    HistBin, KernelBackend, OrderedGradBuf, ParallelMode, ParallelismConfig, QuantizedDataset,
    RegularizationConfig, SplitMix64, SubtractionStatus, SyntheticDataset, SyntheticSpec,
    ThreadPool, TreeNode, WorkloadKind, WorkloadScale, Xoshiro256PlusPlus,
    build_histogram_dense_u8_contiguous, build_histogram_dense_u16_indexed, gather_ordered_grads,
    is_avx2_available, subtract_histograms,
};
use serde::{Deserialize, Serialize};

use crate::csv_io::{CSV_WRITE_BUF_BYTES, read_predictions_file, write_dataset_csv_file};
use crate::m1_bench::TopologySummary;
use crate::oracle::{
    DEFAULT_LIGHTGBM_EXE, DEFAULT_XGBOOST_EXE, ENV_LIGHTGBM_BIN, ENV_XGBOOST_BIN, ResolvedBinary,
    XgbPhaseMetrics, categorical_feature_indices, resolve_oracle_binary_with,
};
use crate::parity::{ParityMetrics, compute_parity, eval_regression_metrics};
use crate::perf::{
    CommandRunOptions, PerfAvailability, PerfStatSummary, probe_perf_availability,
    read_self_peak_rss_kb, run_monitored_command, validate_cpu_list,
};

/// Maximum allowed absolute prediction difference for exact `f64` LightGBM bidirectional interop.
pub const M6_LGB_PARITY_TOL: f64 = 1e-12;

/// Maximum allowed absolute prediction difference against live C++ XGBoost `f32` predictions.
pub const M6_XGB_F32_PARITY_TOL: f64 = 1e-5;

/// Maximum allowed absolute prediction difference for `f64` XGBoost JSON round-trip consistency.
pub const M6_XGB_F64_ROUNDTRIP_TOL: f64 = 1e-12;

const M6_MICRO_SEED: u64 = 0xA6B0_5406_C0DE_6006;
const SUBTRACT_BENCH_BINS: usize = 100 * 256;
const HIST_BIN_OP_BYTES_PER_BIN: usize = 60;
const DENSE_U8_CONTIG_BYTES_PER_ROW: usize = 9;
const DENSE_U16_INDEXED_BYTES_PER_ROW: usize = 14;

static M6_WORKDIR_NONCE: AtomicU64 = AtomicU64::new(0);

// ============================================================================
// Public Configuration & Suite Enums
// ============================================================================

/// Benchmark suite selector for `arborsum-bench bench-m6`.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "kebab-case")]
pub enum M6Suite {
    /// Run all three Milestone M6 suites (`interop-parity`, `inference-sprint`, `training-sprint`).
    #[default]
    All,
    /// Run only Suite 1 (native `.arbor`/JSON codecs and bidirectional LightGBM/XGBoost interop).
    InteropParity,
    /// Run only Suite 2 (safe `FlatArrayTree<6>`, 8-row ILP, stumps, `ColMajor`/`Csr`, mixed cat).
    InferenceSprint,
    /// Run only Suite 3 (hotspot subtraction/histogram micro-kernels and M3/M4/M5 training sprint).
    TrainingSprint,
}

impl M6Suite {
    /// Canonical kebab-case CLI/report identifier.
    #[must_use]
    pub const fn slug(self) -> &'static str {
        match self {
            Self::All => "all",
            Self::InteropParity => "interop-parity",
            Self::InferenceSprint => "inference-sprint",
            Self::TrainingSprint => "training-sprint",
        }
    }

    #[inline]
    const fn includes_interop_parity(self) -> bool {
        matches!(self, Self::All | Self::InteropParity)
    }

    #[inline]
    const fn includes_inference_sprint(self) -> bool {
        matches!(self, Self::All | Self::InferenceSprint)
    }

    #[inline]
    const fn includes_training_sprint(self) -> bool {
        matches!(self, Self::All | Self::TrainingSprint)
    }
}

/// Dataset scale tier for `arborsum-bench bench-m6`.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "kebab-case")]
pub enum M6Scale {
    /// Fast smoke scale for CI and quick verification.
    Smoke,
    /// Medium scale for iterative benchmarking and C++ interop/parity verification.
    #[default]
    Standard,
    /// Full scale matching M3/M4/M5 production CPU profiling dimensions.
    Full,
}

impl M6Scale {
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

impl From<WorkloadScale> for M6Scale {
    fn from(value: WorkloadScale) -> Self {
        match value {
            WorkloadScale::Smoke => Self::Smoke,
            WorkloadScale::Standard => Self::Standard,
            WorkloadScale::Full => Self::Full,
        }
    }
}

impl From<M6Scale> for WorkloadScale {
    fn from(value: M6Scale) -> Self {
        match value {
            M6Scale::Smoke => Self::Smoke,
            M6Scale::Standard => Self::Standard,
            M6Scale::Full => Self::Full,
        }
    }
}

/// Validated configuration for [`run_m6_bench`] and `arborsum-bench bench-m6`.
#[derive(Clone, Debug, PartialEq)]
pub struct M6BenchConfig {
    /// Selected benchmark suite (`all`, `interop-parity`, `inference-sprint`, `training-sprint`).
    pub suite: M6Suite,
    /// Dataset scale tier (`--smoke` overrides this to [`M6Scale::Smoke`]).
    pub scale: M6Scale,
    /// Explicit thread count (`None` auto-detects L3-coherent cores via [`CpuTopology::detect`]).
    pub threads: Option<usize>,
    /// Timed repeat count (`None` resolves to `1` smoke, `3` standard, `5` full; `Some(0)` rejected).
    pub repeats: Option<usize>,
    /// Busy-wait spin iterations before OS parking inside [`ThreadPool`].
    pub spin_iters: u32,
    /// Master deterministic PRNG seed for dataset generation and model training.
    pub seed: u64,
    /// Fast smoke override (`true` forces [`M6Scale::Smoke`]).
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
    /// Return an explicit error if either LightGBM or `xgb_oracle` cannot be resolved.
    pub require_oracles: bool,
    /// Fraction of rows assigned to the training split (`(0.0, 1.0)`, default `0.8`).
    pub train_fraction: f64,
}

impl Default for M6BenchConfig {
    fn default() -> Self {
        Self {
            suite: M6Suite::All,
            scale: M6Scale::Standard,
            threads: None,
            repeats: None,
            spin_iters: DEFAULT_SPIN_ITERS,
            seed: 42,
            smoke: false,
            perf_stat: false,
            pin_cpus: None,
            work_dir: None,
            lightgbm_bin: None,
            xgboost_bin: None,
            require_oracles: false,
            train_fraction: 0.8,
        }
    }
}

impl M6BenchConfig {
    /// Returns the effective scale tier (`Smoke` whenever `self.smoke` is set).
    #[must_use]
    pub const fn effective_scale(&self) -> M6Scale {
        if self.smoke {
            M6Scale::Smoke
        } else {
            self.scale
        }
    }

    /// Returns `true` when running at [`M6Scale::Smoke`].
    #[must_use]
    pub const fn is_smoke(&self) -> bool {
        matches!(self.effective_scale(), M6Scale::Smoke)
    }

    /// Returns the resolved measurement repeat count (`1` smoke, `3` standard, `5` full).
    #[must_use]
    pub const fn effective_repeats(&self) -> usize {
        match self.repeats {
            Some(r) => r,
            None => match self.effective_scale() {
                M6Scale::Smoke => 1,
                M6Scale::Standard => 3,
                M6Scale::Full => 5,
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

/// Codec benchmark entry measuring size, latency, throughput, and prediction fidelity.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct M6CodecBenchEntry {
    /// Codec identifier (`"arbor-v1"`, `"native-json"`, `"lightgbm-txt-self"`, `"xgboost-json-self"`).
    pub codec: String,
    /// Encoded payload length in bytes.
    pub encoded_bytes: usize,
    /// Median serialization latency in milliseconds.
    pub save_ms: f64,
    /// Median deserialization latency in milliseconds.
    pub load_ms: f64,
    /// Serialization throughput in MiB/s (`encoded_bytes / (save_ms / 1e3) / 1e6`).
    pub save_mb_per_sec: f64,
    /// Deserialization throughput in MiB/s (`encoded_bytes / (load_ms / 1e3) / 1e6`).
    pub load_mb_per_sec: f64,
    /// Maximum absolute prediction difference vs the original `GbdtModel`.
    pub max_abs_diff: f64,
    /// Whether predictions matched `0`-ULP bit-for-bit (`f64::to_bits()`).
    pub zero_ulp_verified: bool,
    /// Optional `f64` round-trip check (`imported -> export -> reimport`, `<= 1e-12`).
    #[serde(skip_serializing_if = "Option::is_none")]
    pub f64_roundtrip_max_abs_diff: Option<f64>,
}

/// Completed live C++ interop measurement for one direction.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct M6LiveInteropMetrics {
    /// Encoded model file size in bytes.
    pub model_bytes: usize,
    /// Import or export codec time in milliseconds.
    pub codec_ms: f64,
    /// External C++ oracle predict wall time in milliseconds.
    pub oracle_predict_ms: f64,
    /// ArborSum batch prediction time in milliseconds.
    pub arborsum_predict_ms: f64,
    /// Cross-framework prediction parity statistics.
    pub parity: ParityMetrics,
    /// Tolerance gate enforced for this direction (`1e-12` LightGBM, `1e-5` live XGBoost `f32`).
    pub tolerance_gate: f64,
    /// Whether `parity.max_abs_diff <= tolerance_gate`.
    pub gate_passed: bool,
    /// Optional `f64` round-trip difference (`<= 1e-12` for XGBoost JSON re-serialization).
    #[serde(skip_serializing_if = "Option::is_none")]
    pub f64_roundtrip_max_abs_diff: Option<f64>,
    /// Whether the `f64` round-trip check passed (`<= 1e-12`), when applicable.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub f64_roundtrip_passed: Option<bool>,
}

/// Outcome of one live C++ bidirectional interop direction.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(tag = "status", rename_all = "snake_case")]
pub enum M6LiveInteropStatus {
    /// Live C++ binary ran and passed the exact parity gate.
    Completed(Box<M6LiveInteropMetrics>),
    /// Live C++ binary was unavailable (`--require-oracles` not set).
    Skipped {
        /// Human-readable skip explanation.
        reason: String,
    },
}

/// One live C++ interop direction (`lightgbm-to-arborsum`, `arborsum-to-lightgbm`, etc.).
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct M6LiveInteropEntry {
    /// Direction identifier.
    pub direction: String,
    /// Completed metrics or skipped status.
    pub outcome: M6LiveInteropStatus,
}

/// Suite 1 (`interop-parity`) report for one objective / dataset task.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct M6InteropTaskReport {
    /// Task identifier (`"l2"`, `"binary"`, `"poisson"`, `"multiclass-k4"`, `"categorical-rich"`).
    pub task_id: String,
    /// Objective label.
    pub objective: String,
    /// Training split row count.
    pub n_train: usize,
    /// Test split row count.
    pub n_test: usize,
    /// Feature column count.
    pub n_cols: usize,
    /// Output dimension (`1` or `4`).
    pub num_outputs: usize,
    /// Categorical column indices.
    pub categorical_cols: Vec<usize>,
    /// Fitted ArborSum tree count.
    pub num_trees: usize,
    /// Native `.arbor`, native JSON, and self LightGBM/XGBoost codec results.
    pub native_codecs: Vec<M6CodecBenchEntry>,
    /// Live C++ bidirectional LightGBM and XGBoost interop results.
    pub live_interop: Vec<M6LiveInteropEntry>,
}

/// Suite 2 (`inference-sprint`) entry for one tree topology, matrix layout, and float width.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct M6InferenceSprintEntry {
    /// Stable scenario identifier (also used by `--perf-worker`).
    pub scenario: String,
    /// Human-readable kernel/path exercised (`FlatArrayTree<6>`, `8-row ILP (d=8)`, etc.).
    pub fast_path: String,
    /// Matrix layout (`"row-major"`, `"col-major"`, `"csr"`).
    pub layout: String,
    /// Input scalar type (`"f32"` or `"f64"`).
    pub dtype: String,
    /// Number of trees in the ensemble (`50` or `200`).
    pub num_trees: usize,
    /// Maximum depth observed across trees in the ensemble.
    pub max_tree_depth: u32,
    /// Whether the ensemble contains categorical splits.
    pub has_categorical_splits: bool,
    /// Number of inference rows evaluated per batch.
    pub n_rows: usize,
    /// Number of feature columns.
    pub n_cols: usize,
    /// Single-row median latency in nanoseconds per row.
    pub single_ns_per_row: f64,
    /// 1-thread batch median latency in nanoseconds per row.
    pub batch_1t_ns_per_row: f64,
    /// 1-thread batch throughput in million rows per second.
    pub batch_1t_mrows_per_sec: f64,
    /// N-thread batch median latency in nanoseconds per row.
    pub batch_nt_ns_per_row: f64,
    /// N-thread batch throughput in million rows per second.
    pub batch_nt_mrows_per_sec: f64,
    /// Scaling speedup (`batch_1t_ns_per_row / batch_nt_ns_per_row`).
    pub scaling_speedup: f64,
    /// Strict `0`-ULP verification that `single == 1T == NT`.
    pub zero_ulp_verified: bool,
    /// Optional `perf stat` counters collected on the N-thread batch path.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub perf_stat: Option<PerfStatSummary>,
}

/// Suite 3A hotspot micro-kernel benchmark entry (`Scalar` vs `Avx2`).
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct M6MicroKernelEntry {
    /// Kernel benchmark identifier (`"hist_subtract_100f_x_256b"`, etc.).
    pub benchmark: String,
    /// Variant backend (`"scalar"` or `"avx2"`).
    pub variant: String,
    /// Logical element count processed per invocation (`bins` or `rows`).
    pub elements: usize,
    /// Logical bytes moved per invocation.
    pub bytes_moved: usize,
    /// Median execution time in microseconds.
    pub median_us: f64,
    /// Effective memory bandwidth in GB/s (`bytes_moved / (median_us * 1e3)`).
    pub gb_per_sec: f64,
    /// Speedup relative to the corresponding scalar variant (`1.0` for scalar itself).
    pub speedup_vs_scalar: f64,
    /// Strict `0`-ULP bitwise equivalence vs safe scalar reference.
    pub zero_ulp_verified: bool,
    /// Optional `perf stat` hardware counters.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub perf_stat: Option<PerfStatSummary>,
}

/// Engine identifier used in Suite 3B (`training-sprint`).
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Serialize, Deserialize)]
#[serde(rename_all = "kebab-case")]
pub enum M6TrainEngine {
    /// ArborSum default `ParallelMode::Auto`.
    ArborsumAuto,
    /// ArborSum `enable_efb = false`.
    ArborsumUnbundled,
    /// ArborSum `enable_efb = true`, `max_efb_conflict_rate = 0.0` (lossless).
    ArborsumEfbLossless,
    /// ArborSum `enable_efb = true`, `max_efb_conflict_rate = 1e-4` (lossy).
    ArborsumEfbLossy,
    /// Native C++ LightGBM CLI (`force_col_wise=true`).
    LightgbmCol,
    /// Native C++ XGBoost C-API oracle (`xgb_oracle`, `lossguide`).
    XgboostLossguide,
}

impl M6TrainEngine {
    /// Stable kebab-case engine slug.
    #[must_use]
    pub const fn slug(self) -> &'static str {
        match self {
            Self::ArborsumAuto => "arborsum-auto",
            Self::ArborsumUnbundled => "arborsum-unbundled",
            Self::ArborsumEfbLossless => "arborsum-efb-lossless",
            Self::ArborsumEfbLossy => "arborsum-efb-lossy",
            Self::LightgbmCol => "lightgbm-col",
            Self::XgboostLossguide => "xgboost-lossguide",
        }
    }
}

/// Validation metric summary for Suite 3B training workloads.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct M6TrainEvalMetric {
    /// Primary metric name (`"rmse"` or `"multi_logloss"`).
    pub primary_name: String,
    /// Primary metric value.
    pub primary_value: f64,
    /// Secondary metric name (`"r2"` or `"accuracy"`).
    pub secondary_name: String,
    /// Secondary metric value.
    pub secondary_value: f64,
}

/// Metrics collected for one engine on one Suite 3B workload.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct M6TrainEngineMetrics {
    /// Quantization (+ EFB) wall time in milliseconds (ArborSum only).
    #[serde(skip_serializing_if = "Option::is_none")]
    pub quantize_ms: Option<f64>,
    /// Boosting loop wall time in milliseconds (ArborSum only).
    #[serde(skip_serializing_if = "Option::is_none")]
    pub boost_ms: Option<f64>,
    /// Combined training wall time in milliseconds.
    pub train_total_ms: f64,
    /// Test-split batch prediction time in milliseconds.
    pub predict_ms: f64,
    /// Peak resident set size in KiB, when available.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub peak_rss_kb: Option<u64>,
    /// Held-out validation quality.
    pub eval: M6TrainEvalMetric,
    /// Quantized dataset storage bytes (ArborSum only).
    #[serde(skip_serializing_if = "Option::is_none")]
    pub quantized_storage_bytes: Option<usize>,
    /// Number of EFB bundles formed (ArborSum only).
    #[serde(skip_serializing_if = "Option::is_none")]
    pub num_bundles: Option<usize>,
    /// Number of active execution groups (ArborSum only).
    #[serde(skip_serializing_if = "Option::is_none")]
    pub execution_groups: Option<usize>,
    /// Count of `DenseU4` columns (ArborSum only).
    #[serde(skip_serializing_if = "Option::is_none")]
    pub dense_u4_columns: Option<usize>,
    /// Strict `1T == NT` `0`-ULP determinism verification result (ArborSum only).
    #[serde(skip_serializing_if = "Option::is_none")]
    pub determinism_1t_vs_nt_verified: Option<bool>,
    /// Internal phase timings from `xgb_oracle`, when applicable.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub xgb_phases: Option<XgbPhaseMetrics>,
    /// Optional `perf stat` hardware counters.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub perf_stat: Option<PerfStatSummary>,
}

/// Execution outcome for one Suite 3B engine run.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(tag = "status", rename_all = "snake_case")]
pub enum M6TrainRunStatus {
    /// Engine completed cleanly.
    Completed(Box<M6TrainEngineMetrics>),
    /// External oracle binary was unavailable.
    Skipped {
        /// Human-readable skip reason.
        reason: String,
    },
}

/// Per-engine entry inside a Suite 3B workload report.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct M6TrainEngineReport {
    /// Engine variant.
    pub engine: M6TrainEngine,
    /// Completed metrics or skipped reason.
    pub outcome: M6TrainRunStatus,
}

/// Pairwise prediction parity comparison for Suite 3B.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct M6TrainParityEntry {
    /// Left-hand engine.
    pub lhs_engine: M6TrainEngine,
    /// Right-hand engine.
    pub rhs_engine: M6TrainEngine,
    /// Computed prediction parity diagnostics.
    pub metrics: ParityMetrics,
}

/// Suite 3B report for one hotspot training workload.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct M6TrainingWorkloadReport {
    /// Workload slug (`"wide-sparse-efb"`, `"dense-u4-lowcard"`, `"dense-regression"`, `"multiclass-k4"`).
    pub workload: String,
    /// Objective label.
    pub objective: String,
    /// Training rows.
    pub n_train: usize,
    /// Test rows.
    pub n_test: usize,
    /// Feature columns.
    pub n_cols: usize,
    /// Boosting iterations.
    pub n_estimators: u32,
    /// Maximum leaves per tree.
    pub num_leaves: u32,
    /// Maximum histogram bins.
    pub max_bin: u16,
    /// Whether internal invariants (`1T == NT`, lossless EFB `0`-ULP) passed.
    pub internal_invariants_verified: bool,
    /// Individual engine outcomes.
    pub runs: Vec<M6TrainEngineReport>,
    /// Pairwise cross-engine prediction parity.
    pub parity: Vec<M6TrainParityEntry>,
}

/// Combined Suite 3 (`training-sprint`) report.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct M6TrainingSprintReport {
    /// Suite 3A hotspot micro-kernel entries.
    pub micro_kernels: Vec<M6MicroKernelEntry>,
    /// Suite 3B end-to-end hotspot workload reports.
    pub workloads: Vec<M6TrainingWorkloadReport>,
}

/// Top-level structured report emitted by `arborsum-bench bench-m6`.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct M6BenchReport {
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
    /// Resolved LightGBM executable path, if found.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub lightgbm_binary: Option<String>,
    /// Resolved `xgb_oracle` executable path, if found.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub xgboost_binary: Option<String>,
    /// Detected host CPU topology.
    pub topology: TopologySummary,
    /// Suite 1 (`interop-parity`) results.
    pub interop_parity: Vec<M6InteropTaskReport>,
    /// Suite 2 (`inference-sprint`) results.
    pub inference_sprint: Vec<M6InferenceSprintEntry>,
    /// Suite 3 (`training-sprint`) results.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub training_sprint: Option<M6TrainingSprintReport>,
}

// ============================================================================
// Top-Level Entrypoints & Perf Worker Dispatch
// ============================================================================

/// Runs the configured Milestone M6 benchmark suites using ambient environment variables
/// for LightGBM and `xgb_oracle` binary discovery.
pub fn run_m6_bench(config: &M6BenchConfig) -> Result<M6BenchReport> {
    let lgb_env = std::env::var_os(ENV_LIGHTGBM_BIN);
    let xgb_env = std::env::var_os(ENV_XGBOOST_BIN);
    let path_env = std::env::var_os("PATH");
    run_m6_bench_with_env(
        config,
        lgb_env.as_deref(),
        xgb_env.as_deref(),
        path_env.as_deref(),
    )
}

/// Runs the configured Milestone M6 benchmark suites with explicit environment values for
/// deterministic testing of oracle discovery, graceful skipping, and mock-oracle interop.
pub fn run_m6_bench_with_env(
    config: &M6BenchConfig,
    lgb_env: Option<&OsStr>,
    xgb_env: Option<&OsStr>,
    path_env: Option<&OsStr>,
) -> Result<M6BenchReport> {
    let topology = CpuTopology::detect();
    let effective_threads = config.validate(&topology)?;
    let effective_scale = config.effective_scale();
    let effective_repeats = config.effective_repeats();
    let avx2_available = is_avx2_available();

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

    let perf_availability = config.perf_stat.then(probe_perf_availability);
    let perf_active = matches!(perf_availability, Some(PerfAvailability::Available { .. }));

    let pool_nt = ThreadPool::with_spin_iters(effective_threads, config.spin_iters)?;
    let pool_1t = ThreadPool::with_spin_iters(1, config.spin_iters)?;

    let needs_workdir = (config.suite.includes_interop_parity()
        || config.suite.includes_training_sprint())
        && (lgb_bin.is_some() || xgb_bin.is_some());
    let work_guard = if needs_workdir {
        Some(M6WorkDirHandle::prepare(config.work_dir.as_deref())?)
    } else {
        None
    };

    let mut interop_parity = Vec::new();
    if config.suite.includes_interop_parity() {
        interop_parity = run_suite1_interop_parity(
            config,
            effective_scale,
            effective_threads,
            effective_repeats,
            lgb_bin.as_ref(),
            xgb_bin.as_ref(),
            work_guard.as_ref().map(M6WorkDirHandle::path),
            &pool_nt,
        )?;
    }

    let mut inference_sprint = Vec::new();
    if config.suite.includes_inference_sprint() {
        inference_sprint = run_suite2_inference_sprint(
            config,
            effective_scale,
            effective_threads,
            effective_repeats,
            perf_active,
            &pool_1t,
            &pool_nt,
        )?;
    }

    let mut training_sprint = None;
    if config.suite.includes_training_sprint() {
        training_sprint = Some(run_suite3_training_sprint(
            config,
            effective_scale,
            effective_threads,
            effective_repeats,
            avx2_available,
            lgb_bin.as_ref(),
            xgb_bin.as_ref(),
            perf_active,
            work_guard.as_ref().map(M6WorkDirHandle::path),
            &pool_1t,
            &pool_nt,
        )?);
    }

    Ok(M6BenchReport {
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
        lightgbm_binary: lgb_bin.map(|b| b.path.display().to_string()),
        xgboost_binary: xgb_bin.map(|b| b.path.display().to_string()),
        topology: TopologySummary::from_topology(&topology),
        interop_parity,
        inference_sprint,
        training_sprint,
    })
}

/// Internal single-target worker entrypoint invoked under outer `taskset -c` + `perf stat -x, --no-scale`
/// when `--perf-stat` is enabled on `arborsum-bench bench-m6`.
///
/// Supported `worker_spec` formats:
/// - `infer:<scenario>:<num_trees>:<threads>` (e.g. `infer:flat_array_d6_row_f32:50:4`)
/// - `micro:<benchmark>:<variant>` (e.g. `micro:hist_subtract_100f_x_256b:avx2`)
/// - `train:<workload>:<engine>` (e.g. `train:wide-sparse-efb:arborsum-efb-lossless`)
pub fn run_m6_perf_worker(config: &M6BenchConfig, worker_spec: &str) -> Result<()> {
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
        "infer" => {
            let mut parts = rest.split(':');
            let (Some(scenario), Some(trees_str), Some(thr_str), None) =
                (parts.next(), parts.next(), parts.next(), parts.next())
            else {
                return Err(ArborError::InvalidConfig {
                    field: "perf_worker",
                    reason: format!(
                        "expected 'infer:<scenario>:<num_trees>:<threads>', got '{worker_spec}'"
                    ),
                });
            };
            let num_trees: u32 = trees_str.parse().map_err(|_| ArborError::InvalidConfig {
                field: "perf_worker",
                reason: format!("invalid tree count '{trees_str}' in '{worker_spec}'"),
            })?;
            let worker_threads: usize = thr_str.parse().map_err(|_| ArborError::InvalidConfig {
                field: "perf_worker",
                reason: format!("invalid thread count '{thr_str}' in '{worker_spec}'"),
            })?;
            if num_trees == 0 || worker_threads == 0 {
                return Err(ArborError::InvalidConfig {
                    field: "perf_worker",
                    reason: format!("num_trees and threads must be >= 1 in '{worker_spec}'"),
                });
            }
            let pool = ThreadPool::with_spin_iters(worker_threads, config.spin_iters)?;
            run_infer_perf_worker_target(scenario, num_trees, scale, config.seed, repeats, &pool)
        }
        "micro" => {
            let Some((bench_name, variant)) = rest.split_once(':') else {
                return Err(ArborError::InvalidConfig {
                    field: "perf_worker",
                    reason: format!("expected 'micro:<benchmark>:<variant>', got '{worker_spec}'"),
                });
            };
            let pool_1t = ThreadPool::with_spin_iters(1, config.spin_iters)?;
            run_micro_perf_worker_target(bench_name, variant, scale, &pool_1t)
        }
        "train" => {
            let Some((wl_slug, eng_slug)) = rest.split_once(':') else {
                return Err(ArborError::InvalidConfig {
                    field: "perf_worker",
                    reason: format!("expected 'train:<workload>:<engine>', got '{worker_spec}'"),
                });
            };
            let pool_nt = ThreadPool::with_spin_iters(effective_threads, config.spin_iters)?;
            run_train_perf_worker_target(wl_slug, eng_slug, config, scale, &pool_nt)
        }
        other => Err(ArborError::InvalidConfig {
            field: "perf_worker",
            reason: format!("unknown perf-worker kind '{other}' in '{worker_spec}'"),
        }),
    }
}

// ============================================================================
// Suite 1: Native Codecs & Bidirectional Live C++ Interop (`interop-parity`)
// ============================================================================

#[derive(Clone, Copy)]
enum InteropTaskKind {
    L2,
    BinaryLogLoss,
    Poisson,
    MulticlassK4,
    CategoricalRich,
}

impl InteropTaskKind {
    const ALL: [Self; 5] = [
        Self::L2,
        Self::BinaryLogLoss,
        Self::Poisson,
        Self::MulticlassK4,
        Self::CategoricalRich,
    ];

    const fn slug(self) -> &'static str {
        match self {
            Self::L2 => "l2",
            Self::BinaryLogLoss => "binary",
            Self::Poisson => "poisson",
            Self::MulticlassK4 => "multiclass-k4",
            Self::CategoricalRich => "categorical-rich",
        }
    }

    const fn objective_spec(self) -> ObjectiveSpec {
        match self {
            Self::L2 => ObjectiveSpec::L2,
            Self::BinaryLogLoss | Self::CategoricalRich => ObjectiveSpec::BinaryLogLoss,
            Self::Poisson => ObjectiveSpec::Poisson {
                max_delta_step: 0.7,
            },
            Self::MulticlassK4 => ObjectiveSpec::MulticlassSoftmax { num_classes: 4 },
        }
    }

    const fn objective_label(self) -> &'static str {
        match self {
            Self::L2 => "L2",
            Self::BinaryLogLoss => "BinaryLogLoss",
            Self::Poisson => "Poisson",
            Self::MulticlassK4 => "MulticlassSoftmax(K=4)",
            Self::CategoricalRich => "BinaryLogLoss (CategoricalRich)",
        }
    }

    const fn lgb_objective(self) -> &'static str {
        match self {
            Self::L2 => "regression",
            Self::BinaryLogLoss | Self::CategoricalRich => "binary",
            Self::Poisson => "poisson",
            Self::MulticlassK4 => "multiclass",
        }
    }

    const fn xgb_objective(self) -> &'static str {
        match self {
            Self::L2 => "reg:squarederror",
            Self::BinaryLogLoss | Self::CategoricalRich => "binary:logistic",
            Self::Poisson => "count:poisson",
            Self::MulticlassK4 => "multi:softprob",
        }
    }

    const fn num_outputs(self) -> usize {
        match self {
            Self::MulticlassK4 => 4,
            _ => 1,
        }
    }
}

fn interop_scale_dims(scale: M6Scale) -> (usize, usize, u32, u32) {
    match scale {
        M6Scale::Smoke => (400, 12, 8, 15),
        M6Scale::Standard => (4_000, 20, 25, 31),
        M6Scale::Full => (16_000, 24, 40, 31),
    }
}

fn generate_interop_task_dataset(
    task: InteropTaskKind,
    scale: M6Scale,
    seed: u64,
    train_fraction: f64,
) -> Result<(SyntheticDataset, SyntheticDataset)> {
    let (n_rows, n_cols, _, _) = interop_scale_dims(scale);

    if matches!(task, InteropTaskKind::CategoricalRich) {
        let mut ds = SyntheticSpec {
            kind: WorkloadKind::CategoricalRich,
            scale: scale.into(),
            n_rows,
            n_cols,
            seed: seed ^ 0x6105,
        }
        .generate()?;
        // Inject ~4% MCAR NaNs and exact 0.0 values on select columns so categorical and
        // numerical missing-value traps are exercised end-to-end.
        let mut rng = SplitMix64::new(seed ^ 0x6105_CAFE);
        let cat_cols = categorical_feature_indices(&ds.feature_kinds);
        for r in 0..ds.n_rows {
            let base = r * ds.n_cols;
            if rng.next_u64().is_multiple_of(25)
                && let Some(&cc) = cat_cols.first()
            {
                ds.features[base + cc] = f32::NAN;
            }
            for c in 0..ds.n_cols {
                if matches!(ds.feature_kinds[c], FeatureKind::Numerical) {
                    let u = rng.next_u64() % 100;
                    if c % 2 == 0 && u < 4 {
                        ds.features[base + c] = f32::NAN;
                    } else if u == 50 {
                        ds.features[base + c] = 0.0;
                    }
                }
            }
        }
        let train_rows = split_train_row_count(ds.n_rows, train_fraction);
        return ds.split_train_test(train_rows);
    }

    let task_salt = match task {
        InteropTaskKind::L2 => 0x6101_u64,
        InteropTaskKind::BinaryLogLoss => 0x6102_u64,
        InteropTaskKind::Poisson => 0x6103_u64,
        InteropTaskKind::MulticlassK4 => 0x6104_u64,
        InteropTaskKind::CategoricalRich => 0x6105_u64,
    };
    let mut rng = Xoshiro256PlusPlus::from_seed(seed ^ task_salt);
    let mut features = vec![0.0_f32; n_rows * n_cols];
    let mut targets = vec![0.0_f32; n_rows];

    for (r, target_slot) in targets.iter_mut().enumerate() {
        let base = r * n_cols;
        let mut x = [0.0_f64; 6];
        for c in 0..n_cols {
            let raw = (rng.next_f64() * 2.0 - 1.0) * 2.2;
            // Even columns get ~4% MCAR NaNs (MissingType::NaN); odd columns stay 0-NaN
            // (MissingType::None in LightGBM) so both missingness modes are tested live.
            let mcar = rng.next_u64() % 100;
            let v_f32 = if c % 2 == 0 && mcar < 4 {
                f32::NAN
            } else if mcar == 50 {
                0.0_f32
            } else {
                raw as f32
            };
            features[base + c] = v_f32;
            if c < x.len() {
                x[c] = if v_f32.is_nan() {
                    0.0
                } else {
                    f64::from(v_f32)
                };
            }
        }

        let signal = 1.2 * x[0] - 0.9 * x[1] + 0.65 * x[0] * x[2] - 0.5 * x[3] + 0.4 * x[4];
        let noise = (rng.next_f64() - 0.5) * 0.6;
        let y = match task {
            InteropTaskKind::L2 => signal + noise,
            InteropTaskKind::BinaryLogLoss => {
                let p = 1.0 / (1.0 + (-signal).exp());
                if rng.next_f64() < p { 1.0 } else { 0.0 }
            }
            InteropTaskKind::Poisson => {
                let mu = (0.35 + 0.45 * x[0] - 0.35 * x[1] + 0.25 * x[2])
                    .clamp(-1.8, 1.8)
                    .exp();
                sample_poisson_knuth(mu, &mut rng) as f64
            }
            InteropTaskKind::MulticlassK4 => {
                let logits = [
                    1.5 * x[0] + 0.9 * x[1] - 0.5 * x[4],
                    -1.4 * x[0] + 1.2 * x[2] + 0.6 * x[4],
                    1.3 * x[1] - 1.3 * x[2] + 0.9 * x[3],
                    -1.2 * x[3] + 0.9 * x[0] * x[1] - 0.7 * x[5],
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
                let mut cls = 3usize;
                for (k, &e) in exps.iter().enumerate() {
                    acc += e;
                    if u <= acc {
                        cls = k;
                        break;
                    }
                }
                cls as f64
            }
            InteropTaskKind::CategoricalRich => 0.0,
        };
        *target_slot = y as f32;
    }

    let ds = SyntheticDataset {
        name: task.slug(),
        kind: if matches!(task, InteropTaskKind::BinaryLogLoss) {
            WorkloadKind::DenseBinary
        } else {
            WorkloadKind::DenseRegression
        },
        n_rows,
        n_cols,
        feature_kinds: vec![FeatureKind::Numerical; n_cols],
        features,
        targets,
        weights: None,
    };
    let train_rows = split_train_row_count(n_rows, train_fraction);
    ds.split_train_test(train_rows)
}

#[allow(clippy::too_many_arguments)]
fn run_suite1_interop_parity(
    config: &M6BenchConfig,
    scale: M6Scale,
    effective_threads: usize,
    repeats: usize,
    lgb_bin: Option<&ResolvedBinary>,
    xgb_bin: Option<&ResolvedBinary>,
    root_work_dir: Option<&Path>,
    pool_nt: &ThreadPool,
) -> Result<Vec<M6InteropTaskReport>> {
    let (_, _, n_estimators, num_leaves) = interop_scale_dims(scale);
    let mut reports = Vec::with_capacity(InteropTaskKind::ALL.len());

    for task in InteropTaskKind::ALL {
        let (train_ds, test_ds) =
            generate_interop_task_dataset(task, scale, config.seed, config.train_fraction)?;
        let cat_cols = categorical_feature_indices(&train_ds.feature_kinds);
        let num_outputs = task.num_outputs();

        let train_view =
            RowMajorView::try_new(&train_ds.features, train_ds.n_rows, train_ds.n_cols)?;
        let test_view_f32 =
            RowMajorView::try_new(&test_ds.features, test_ds.n_rows, test_ds.n_cols)?;
        let test_f64: Vec<f64> = test_ds.features.iter().map(|&v| f64::from(v)).collect();
        let test_view_f64 = RowMajorView::try_new(&test_f64, test_ds.n_rows, test_ds.n_cols)?;

        // Fit deterministic ArborSum GbdtModel.
        let mut cfg = BoostingConfig {
            objective: task.objective_spec(),
            n_estimators,
            learning_rate: 0.1,
            binning: BinningConfig {
                max_bin: 255,
                min_data_in_bin: 1,
                subsample_for_bin: train_ds.n_rows.max(200_000),
                enable_efb: false,
                max_efb_conflict_rate: 0.0,
                sparse_threshold: 0.7,
            },
            growth: TreeGrowthConfig {
                policy: TreeGrowthPolicy::LeafWise {
                    num_leaves,
                    max_depth: Some(6),
                },
                min_child_samples: 5,
                min_child_weight: 1.0,
                min_split_gain: 0.0,
            },
            regularization: RegularizationConfig {
                reg_lambda: 1.0,
                reg_alpha: 0.0,
                ..RegularizationConfig::default()
            },
            parallelism: ParallelismConfig {
                num_threads: Some(effective_threads),
                mode: ParallelMode::Auto,
            },
            determinism: DeterminismConfig {
                seed: config.seed,
                deterministic: true,
                deterministic_row_block_size: 4_096,
            },
            ..BoostingConfig::default()
        };
        if matches!(task, InteropTaskKind::CategoricalRich) {
            cfg.growth.min_child_samples = 6;
        }
        let model = GbdtBooster::new(cfg)?.fit_block_with_pool(
            train_view.into(),
            &train_ds.targets,
            FitOptions::new().with_feature_kinds(&train_ds.feature_kinds),
            pool_nt,
        )?;

        let mut arbor_preds_f32 = vec![0.0_f64; test_ds.n_rows * num_outputs];
        let mut arbor_preds_f64 = vec![0.0_f64; test_ds.n_rows * num_outputs];
        let t_arbor_pred = Instant::now();
        model.predict_row_major_f32_into(test_view_f32, &mut arbor_preds_f32, pool_nt)?;
        let arbor_pred_ms = t_arbor_pred.elapsed().as_secs_f64() * 1000.0;
        model.predict_row_major_f64_into(test_view_f64, &mut arbor_preds_f64, pool_nt)?;
        assert_f64_slice_bit_exact(
            "m6::interop::arbor_f32_vs_f64",
            &arbor_preds_f32,
            &arbor_preds_f64,
        )?;

        // --------------------------------------------------------------------
        // Native & Self-Round-Trip Codec Benchmarks
        // --------------------------------------------------------------------
        let mut native_codecs = Vec::with_capacity(4);

        // 1. `.arbor` v1 binary
        let (arbor_bytes, arbor_save_ms) =
            time_repeated_op(repeats, || Ok(model.to_arbor_bytes()))?;
        let (reloaded_bin, arbor_load_ms) =
            time_repeated_op(repeats, || GbdtModel::from_arbor_bytes(&arbor_bytes))?;
        let reloaded_ens = TreeEnsemble::from_arbor_bytes(&arbor_bytes)?;
        let mut bin_preds = vec![0.0_f64; test_ds.n_rows * num_outputs];
        reloaded_bin.predict_row_major_f64_into(test_view_f64, &mut bin_preds, pool_nt)?;
        assert_f64_slice_bit_exact("m6::interop::arbor_v1_gbdt", &arbor_preds_f64, &bin_preds)?;
        let mut bin_ens_preds = vec![0.0_f64; test_ds.n_rows * num_outputs];
        reloaded_ens.predict_row_major_f64_into(
            test_view_f64,
            false,
            &mut bin_ens_preds,
            pool_nt,
        )?;
        assert_f64_slice_bit_exact(
            "m6::interop::arbor_v1_ensemble",
            &arbor_preds_f64,
            &bin_ens_preds,
        )?;
        native_codecs.push(build_codec_entry(
            "arbor-v1",
            arbor_bytes.len(),
            arbor_save_ms,
            arbor_load_ms,
            0.0,
            true,
            None,
        ));

        // 2. Native RFC-8259 JSON
        let (json_str, json_save_ms) = time_repeated_op(repeats, || model.to_json_string())?;
        let (reloaded_json, json_load_ms) =
            time_repeated_op(repeats, || GbdtModel::from_json_str(&json_str))?;
        let mut json_preds = vec![0.0_f64; test_ds.n_rows * num_outputs];
        reloaded_json.predict_row_major_f64_into(test_view_f64, &mut json_preds, pool_nt)?;
        assert_f64_slice_bit_exact("m6::interop::native_json", &arbor_preds_f64, &json_preds)?;
        native_codecs.push(build_codec_entry(
            "native-json",
            json_str.len(),
            json_save_ms,
            json_load_ms,
            0.0,
            true,
            None,
        ));

        // 3. LightGBM `.txt` self export -> re-import
        let (arbor_lgb_txt, lgb_save_ms) = time_repeated_op(repeats, || model.to_lightgbm_text())?;
        let (reloaded_lgb_self, lgb_load_ms) =
            time_repeated_op(repeats, || TreeEnsemble::from_lightgbm_text(&arbor_lgb_txt))?;
        let mut lgb_self_preds = vec![0.0_f64; test_ds.n_rows * num_outputs];
        reloaded_lgb_self.predict_row_major_f64_into(
            test_view_f64,
            false,
            &mut lgb_self_preds,
            pool_nt,
        )?;
        let lgb_self_diff = max_abs_diff_f64(&arbor_preds_f64, &lgb_self_preds);
        if lgb_self_diff > M6_LGB_PARITY_TOL {
            return Err(ArborError::InvalidData {
                context: "m6::interop::lightgbm_self",
                reason: format!(
                    "{}: self LightGBM .txt round-trip max_abs_diff={lgb_self_diff:e} > {M6_LGB_PARITY_TOL:e}",
                    task.slug()
                ),
            });
        }
        let lgb_self_zero_ulp = is_bit_exact_f64(&arbor_preds_f64, &lgb_self_preds);
        native_codecs.push(build_codec_entry(
            "lightgbm-txt-self",
            arbor_lgb_txt.len(),
            lgb_save_ms,
            lgb_load_ms,
            lgb_self_diff,
            lgb_self_zero_ulp,
            Some(lgb_self_diff),
        ));

        // 4. XGBoost `.json` self export -> re-import + f64 re-export round-trip
        let (arbor_xgb_json, xgb_save_ms) = time_repeated_op(repeats, || model.to_xgboost_json())?;
        let (reloaded_xgb_self, xgb_load_ms) =
            time_repeated_op(repeats, || TreeEnsemble::from_xgboost_json(&arbor_xgb_json))?;
        let mut xgb_self_preds = vec![0.0_f64; test_ds.n_rows * num_outputs];
        reloaded_xgb_self.predict_row_major_f32_into(
            test_view_f32,
            false,
            &mut xgb_self_preds,
            pool_nt,
        )?;
        let xgb_self_diff = max_abs_diff_f64(&arbor_preds_f32, &xgb_self_preds);
        if xgb_self_diff > M6_XGB_F32_PARITY_TOL {
            return Err(ArborError::InvalidData {
                context: "m6::interop::xgboost_self",
                reason: format!(
                    "{}: self XGBoost .json round-trip max_abs_diff={xgb_self_diff:e} > {M6_XGB_F32_PARITY_TOL:e}",
                    task.slug()
                ),
            });
        }
        // Verify f64 round-trip idempotence (`imported -> to_xgboost_json -> from_xgboost_json <= 1e-12`).
        let xgb_f64_rt_diff = verify_xgboost_f64_roundtrip(
            &reloaded_xgb_self,
            test_view_f64,
            num_outputs,
            pool_nt,
            task.slug(),
        )?;
        native_codecs.push(build_codec_entry(
            "xgboost-json-self",
            arbor_xgb_json.len(),
            xgb_save_ms,
            xgb_load_ms,
            xgb_self_diff,
            xgb_self_diff == 0.0,
            Some(xgb_f64_rt_diff),
        ));

        // --------------------------------------------------------------------
        // Live C++ Bidirectional Interop (LightGBM & XGBoost)
        // --------------------------------------------------------------------
        let mut live_interop = Vec::with_capacity(4);
        let task_dir = if let Some(root) = root_work_dir {
            let dir = root.join("interop").join(task.slug());
            std::fs::create_dir_all(&dir).map_err(|err| ArborError::Io {
                context: "run_suite1_interop_parity",
                message: format!("failed creating '{}': {err}", dir.display()),
            })?;
            let train_csv = dir.join("train.csv");
            let test_csv = dir.join("test_exact.csv");
            let _ = write_dataset_csv_file(&train_ds, &train_csv)?;
            let _ = write_exact_f64_csv_file(
                &test_ds.targets,
                &test_f64,
                test_ds.n_rows,
                test_ds.n_cols,
                &test_csv,
            )?;
            Some((dir, train_csv, test_csv))
        } else {
            None
        };

        // Direction 1 & 2: Live C++ LightGBM <-> ArborSum
        match (lgb_bin, &task_dir) {
            (Some(bin), Some((dir, train_csv, test_csv))) => {
                // Direction 1: LightGBM -> ArborSum
                let m_lgb_to_arbor = run_live_lightgbm_to_arborsum(
                    &bin.path,
                    task,
                    &cat_cols,
                    train_ds.n_rows,
                    test_ds.n_rows,
                    test_view_f64,
                    n_estimators,
                    num_leaves,
                    effective_threads,
                    config.seed,
                    config.pin_cpus.as_deref(),
                    train_csv,
                    test_csv,
                    dir,
                    pool_nt,
                )?;
                live_interop.push(M6LiveInteropEntry {
                    direction: "lightgbm-to-arborsum".to_string(),
                    outcome: M6LiveInteropStatus::Completed(Box::new(m_lgb_to_arbor)),
                });

                // Direction 2: ArborSum -> LightGBM
                let m_arbor_to_lgb = run_live_arborsum_to_lightgbm(
                    &bin.path,
                    task,
                    &arbor_lgb_txt,
                    lgb_save_ms,
                    arbor_pred_ms,
                    &arbor_preds_f64,
                    test_ds.n_rows,
                    effective_threads,
                    config.pin_cpus.as_deref(),
                    test_csv,
                    dir,
                )?;
                live_interop.push(M6LiveInteropEntry {
                    direction: "arborsum-to-lightgbm".to_string(),
                    outcome: M6LiveInteropStatus::Completed(Box::new(m_arbor_to_lgb)),
                });
            }
            _ => {
                let reason = format!(
                    "{ENV_LIGHTGBM_BIN} not set and '{DEFAULT_LIGHTGBM_EXE}' not found on PATH"
                );
                live_interop.push(M6LiveInteropEntry {
                    direction: "lightgbm-to-arborsum".to_string(),
                    outcome: M6LiveInteropStatus::Skipped {
                        reason: reason.clone(),
                    },
                });
                live_interop.push(M6LiveInteropEntry {
                    direction: "arborsum-to-lightgbm".to_string(),
                    outcome: M6LiveInteropStatus::Skipped { reason },
                });
            }
        }

        // Direction 3 & 4: Live C++ XGBoost <-> ArborSum
        match (xgb_bin, &task_dir) {
            (Some(bin), Some((dir, train_csv, test_csv))) => {
                // Direction 3: XGBoost -> ArborSum
                let m_xgb_to_arbor = run_live_xgboost_to_arborsum(
                    &bin.path,
                    task,
                    &cat_cols,
                    test_ds.n_rows,
                    test_view_f32,
                    test_view_f64,
                    n_estimators,
                    num_leaves,
                    effective_threads,
                    config.seed,
                    config.pin_cpus.as_deref(),
                    train_csv,
                    test_csv,
                    dir,
                    pool_nt,
                )?;
                live_interop.push(M6LiveInteropEntry {
                    direction: "xgboost-to-arborsum".to_string(),
                    outcome: M6LiveInteropStatus::Completed(Box::new(m_xgb_to_arbor)),
                });

                // Direction 4: ArborSum -> XGBoost (`--model-in`)
                let m_arbor_to_xgb = run_live_arborsum_to_xgboost(
                    &bin.path,
                    task,
                    &cat_cols,
                    &arbor_xgb_json,
                    xgb_save_ms,
                    arbor_pred_ms,
                    &arbor_preds_f32,
                    xgb_f64_rt_diff,
                    test_ds.n_rows,
                    effective_threads,
                    config.pin_cpus.as_deref(),
                    test_csv,
                    dir,
                )?;
                live_interop.push(M6LiveInteropEntry {
                    direction: "arborsum-to-xgboost".to_string(),
                    outcome: M6LiveInteropStatus::Completed(Box::new(m_arbor_to_xgb)),
                });
            }
            _ => {
                let reason = format!(
                    "{ENV_XGBOOST_BIN} not set and '{DEFAULT_XGBOOST_EXE}' not found on PATH"
                );
                live_interop.push(M6LiveInteropEntry {
                    direction: "xgboost-to-arborsum".to_string(),
                    outcome: M6LiveInteropStatus::Skipped {
                        reason: reason.clone(),
                    },
                });
                live_interop.push(M6LiveInteropEntry {
                    direction: "arborsum-to-xgboost".to_string(),
                    outcome: M6LiveInteropStatus::Skipped { reason },
                });
            }
        }

        reports.push(M6InteropTaskReport {
            task_id: task.slug().to_string(),
            objective: task.objective_label().to_string(),
            n_train: train_ds.n_rows,
            n_test: test_ds.n_rows,
            n_cols: train_ds.n_cols,
            num_outputs,
            categorical_cols: cat_cols,
            num_trees: model.num_trees(),
            native_codecs,
            live_interop,
        });
    }

    Ok(reports)
}

#[allow(clippy::too_many_arguments)]
fn run_live_lightgbm_to_arborsum(
    lgb_bin: &Path,
    task: InteropTaskKind,
    cat_cols: &[usize],
    train_rows: usize,
    test_rows: usize,
    test_view_f64: RowMajorView<'_, f64>,
    n_estimators: u32,
    num_leaves: u32,
    effective_threads: usize,
    seed: u64,
    pin_cpus: Option<&str>,
    train_csv: &Path,
    test_csv: &Path,
    task_dir: &Path,
    pool_nt: &ThreadPool,
) -> Result<M6LiveInteropMetrics> {
    let model_path = task_dir.join("lgb_live_model.txt");
    let pred_path = task_dir.join("lgb_live_pred.txt");
    let lgb_seed = (seed & (i32::MAX as u64)) as i32;
    let bin_sample_cnt = train_rows.max(200_000);

    let mut train_args = vec![
        "task=train".to_string(),
        "boosting_type=gbdt".to_string(),
        "device_type=cpu".to_string(),
        format!("data={}", train_csv.display()),
        "header=false".to_string(),
        "label_column=0".to_string(),
        "precise_float_parser=true".to_string(),
        format!("objective={}", task.lgb_objective()),
        format!("num_iterations={n_estimators}"),
        "learning_rate=0.1".to_string(),
        "max_bin=255".to_string(),
        "min_data_in_bin=1".to_string(),
        format!("bin_construct_sample_cnt={bin_sample_cnt}"),
        "enable_bundle=false".to_string(),
        format!("num_leaves={num_leaves}"),
        "max_depth=6".to_string(),
        "min_data_in_leaf=5".to_string(),
        "min_sum_hessian_in_leaf=1.0".to_string(),
        "lambda_l2=1.0".to_string(),
        "lambda_l1=0.0".to_string(),
        "min_gain_to_split=0.0".to_string(),
        "force_col_wise=true".to_string(),
        "deterministic=true".to_string(),
        format!("seed={lgb_seed}"),
        format!("num_threads={effective_threads}"),
        format!("output_model={}", model_path.display()),
        "verbosity=0".to_string(),
    ];
    if matches!(task, InteropTaskKind::Poisson) {
        train_args.push("poisson_max_delta_step=0.7".to_string());
    }
    if matches!(task, InteropTaskKind::MulticlassK4) {
        train_args.push("num_class=4".to_string());
    }
    if !cat_cols.is_empty() {
        train_args.push(format!("categorical_feature={}", join_usize_csv(cat_cols)));
    }

    let cmd_opts = CommandRunOptions {
        pin_cpus: pin_cpus.map(str::to_string),
        perf_stat: false,
        measure_rss_via_time: false,
        scratch_dir: Some(task_dir.to_path_buf()),
    };
    let train_out = run_monitored_command(lgb_bin, &train_args, &cmd_opts)?;
    if !train_out.status.success() {
        return Err(ArborError::Io {
            context: "run_live_lightgbm_to_arborsum::train",
            message: format!(
                "lightgbm ({}) train exited with {}:\nstdout: {}\nstderr: {}",
                task.slug(),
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
    let pred_out = run_monitored_command(lgb_bin, &pred_args, &cmd_opts)?;
    if !pred_out.status.success() {
        return Err(ArborError::Io {
            context: "run_live_lightgbm_to_arborsum::predict",
            message: format!(
                "lightgbm ({}) predict exited with {}:\nstdout: {}\nstderr: {}",
                task.slug(),
                pred_out.status,
                truncate_diagnostic(&pred_out.stdout),
                truncate_diagnostic(&pred_out.stderr),
            ),
        });
    }

    let num_outputs = task.num_outputs();
    let lgb_preds = read_predictions_file(&pred_path, test_rows, num_outputs, true)?;
    let model_text = std::fs::read_to_string(&model_path).map_err(|err| ArborError::Io {
        context: "run_live_lightgbm_to_arborsum::read_model",
        message: format!("failed to read '{}': {err}", model_path.display()),
    })?;

    let t_import = Instant::now();
    let ensemble = TreeEnsemble::from_lightgbm_text(&model_text)?;
    let codec_ms = t_import.elapsed().as_secs_f64() * 1000.0;

    let mut arbor_preds = vec![0.0_f64; test_rows * num_outputs];
    let t_pred = Instant::now();
    ensemble.predict_row_major_f64_into(test_view_f64, false, &mut arbor_preds, pool_nt)?;
    let arborsum_predict_ms = t_pred.elapsed().as_secs_f64() * 1000.0;

    let parity = compute_parity(&lgb_preds, &arbor_preds)?;
    let gate_passed = parity.max_abs_diff <= M6_LGB_PARITY_TOL;
    if !gate_passed {
        return Err(ArborError::InvalidData {
            context: "m6::interop::lightgbm_to_arborsum",
            reason: format!(
                "{}: live LightGBM -> ArborSum max_abs_diff={:e} exceeded {M6_LGB_PARITY_TOL:e} (at idx {})",
                task.slug(),
                parity.max_abs_diff,
                parity.max_abs_diff_index,
            ),
        });
    }

    Ok(M6LiveInteropMetrics {
        model_bytes: model_text.len(),
        codec_ms,
        oracle_predict_ms: pred_out.wall_ms,
        arborsum_predict_ms,
        parity,
        tolerance_gate: M6_LGB_PARITY_TOL,
        gate_passed,
        f64_roundtrip_max_abs_diff: None,
        f64_roundtrip_passed: None,
    })
}

#[allow(clippy::too_many_arguments)]
fn run_live_arborsum_to_lightgbm(
    lgb_bin: &Path,
    task: InteropTaskKind,
    arbor_lgb_txt: &str,
    codec_ms: f64,
    arborsum_predict_ms: f64,
    arbor_preds_f64: &[f64],
    test_rows: usize,
    effective_threads: usize,
    pin_cpus: Option<&str>,
    test_csv: &Path,
    task_dir: &Path,
) -> Result<M6LiveInteropMetrics> {
    let model_path = task_dir.join("arbor_export_lgb.txt");
    let pred_path = task_dir.join("arbor_export_lgb_pred.txt");
    std::fs::write(&model_path, arbor_lgb_txt).map_err(|err| ArborError::Io {
        context: "run_live_arborsum_to_lightgbm::write_model",
        message: format!("failed writing '{}': {err}", model_path.display()),
    })?;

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
    let cmd_opts = CommandRunOptions {
        pin_cpus: pin_cpus.map(str::to_string),
        perf_stat: false,
        measure_rss_via_time: false,
        scratch_dir: Some(task_dir.to_path_buf()),
    };
    let pred_out = run_monitored_command(lgb_bin, &pred_args, &cmd_opts)?;
    if !pred_out.status.success() {
        return Err(ArborError::Io {
            context: "run_live_arborsum_to_lightgbm::predict",
            message: format!(
                "lightgbm ({}) predict on ArborSum export exited with {}:\nstdout: {}\nstderr: {}",
                task.slug(),
                pred_out.status,
                truncate_diagnostic(&pred_out.stdout),
                truncate_diagnostic(&pred_out.stderr),
            ),
        });
    }

    let lgb_preds = read_predictions_file(&pred_path, test_rows, task.num_outputs(), true)?;
    let parity = compute_parity(arbor_preds_f64, &lgb_preds)?;
    let gate_passed = parity.max_abs_diff <= M6_LGB_PARITY_TOL;
    if !gate_passed {
        return Err(ArborError::InvalidData {
            context: "m6::interop::arborsum_to_lightgbm",
            reason: format!(
                "{}: live ArborSum -> LightGBM max_abs_diff={:e} exceeded {M6_LGB_PARITY_TOL:e} (at idx {})",
                task.slug(),
                parity.max_abs_diff,
                parity.max_abs_diff_index,
            ),
        });
    }

    Ok(M6LiveInteropMetrics {
        model_bytes: arbor_lgb_txt.len(),
        codec_ms,
        oracle_predict_ms: pred_out.wall_ms,
        arborsum_predict_ms,
        parity,
        tolerance_gate: M6_LGB_PARITY_TOL,
        gate_passed,
        f64_roundtrip_max_abs_diff: None,
        f64_roundtrip_passed: None,
    })
}

#[allow(clippy::too_many_arguments)]
fn run_live_xgboost_to_arborsum(
    xgb_bin: &Path,
    task: InteropTaskKind,
    cat_cols: &[usize],
    test_rows: usize,
    test_view_f32: RowMajorView<'_, f32>,
    test_view_f64: RowMajorView<'_, f64>,
    n_estimators: u32,
    num_leaves: u32,
    effective_threads: usize,
    seed: u64,
    pin_cpus: Option<&str>,
    train_csv: &Path,
    test_csv: &Path,
    task_dir: &Path,
    pool_nt: &ThreadPool,
) -> Result<M6LiveInteropMetrics> {
    let model_path = task_dir.join("xgb_live_model.json");
    let pred_path = task_dir.join("xgb_live_pred.txt");
    let metrics_path = task_dir.join("xgb_live_metrics.json");

    let mut args = vec![
        "--train-csv".to_string(),
        train_csv.display().to_string(),
        "--test-csv".to_string(),
        test_csv.display().to_string(),
        "--pred-out".to_string(),
        pred_path.display().to_string(),
        "--model-out".to_string(),
        model_path.display().to_string(),
        "--metrics-json-out".to_string(),
        metrics_path.display().to_string(),
        "--objective".to_string(),
        task.xgb_objective().to_string(),
        "--n-estimators".to_string(),
        n_estimators.to_string(),
        "--learning-rate".to_string(),
        "0.1".to_string(),
        "--max-bin".to_string(),
        "255".to_string(),
        "--grow-policy".to_string(),
        "lossguide".to_string(),
        "--max-leaves".to_string(),
        num_leaves.to_string(),
        "--max-depth".to_string(),
        "6".to_string(),
        "--min-child-weight".to_string(),
        "1.0".to_string(),
        "--reg-lambda".to_string(),
        "1.0".to_string(),
        "--reg-alpha".to_string(),
        "0.0".to_string(),
        "--min-split-loss".to_string(),
        "0.0".to_string(),
        "--nthread".to_string(),
        effective_threads.to_string(),
        "--seed".to_string(),
        (seed & (i64::MAX as u64)).to_string(),
        "--raw-margin".to_string(),
        "0".to_string(),
    ];
    if matches!(task, InteropTaskKind::MulticlassK4) {
        args.push("--num-class".to_string());
        args.push("4".to_string());
    }
    if !cat_cols.is_empty() {
        args.push("--cat-cols".to_string());
        args.push(join_usize_csv(cat_cols));
    }

    let cmd_opts = CommandRunOptions {
        pin_cpus: pin_cpus.map(str::to_string),
        perf_stat: false,
        measure_rss_via_time: false,
        scratch_dir: Some(task_dir.to_path_buf()),
    };
    let out = run_monitored_command(xgb_bin, &args, &cmd_opts)?;
    if !out.status.success() {
        return Err(ArborError::Io {
            context: "run_live_xgboost_to_arborsum",
            message: format!(
                "xgb_oracle ({}) train exited with {}:\nstdout: {}\nstderr: {}",
                task.slug(),
                out.status,
                truncate_diagnostic(&out.stdout),
                truncate_diagnostic(&out.stderr),
            ),
        });
    }

    let num_outputs = task.num_outputs();
    let xgb_preds = read_predictions_file(&pred_path, test_rows, num_outputs, true)?;
    let metrics_text = std::fs::read_to_string(&metrics_path).map_err(|err| ArborError::Io {
        context: "run_live_xgboost_to_arborsum::metrics_json",
        message: format!("failed reading '{}': {err}", metrics_path.display()),
    })?;
    let phases: XgbPhaseMetrics =
        serde_json::from_str(&metrics_text).map_err(|err| ArborError::InvalidData {
            context: "run_live_xgboost_to_arborsum::metrics_json",
            reason: format!("malformed xgb_oracle metrics JSON: {err}"),
        })?;

    let xgb_json = std::fs::read_to_string(&model_path).map_err(|err| ArborError::Io {
        context: "run_live_xgboost_to_arborsum::read_model",
        message: format!("failed reading '{}': {err}", model_path.display()),
    })?;

    let t_import = Instant::now();
    let ensemble = TreeEnsemble::from_xgboost_json(&xgb_json)?;
    let codec_ms = t_import.elapsed().as_secs_f64() * 1000.0;

    let mut arbor_preds = vec![0.0_f64; test_rows * num_outputs];
    let t_pred = Instant::now();
    ensemble.predict_row_major_f32_into(test_view_f32, false, &mut arbor_preds, pool_nt)?;
    let arborsum_predict_ms = t_pred.elapsed().as_secs_f64() * 1000.0;

    let parity = compute_parity(&xgb_preds, &arbor_preds)?;
    let gate_passed = parity.max_abs_diff <= M6_XGB_F32_PARITY_TOL;
    if !gate_passed {
        return Err(ArborError::InvalidData {
            context: "m6::interop::xgboost_to_arborsum",
            reason: format!(
                "{}: live XGBoost -> ArborSum max_abs_diff={:e} exceeded {M6_XGB_F32_PARITY_TOL:e} (at idx {})",
                task.slug(),
                parity.max_abs_diff,
                parity.max_abs_diff_index,
            ),
        });
    }

    let f64_rt_diff =
        verify_xgboost_f64_roundtrip(&ensemble, test_view_f64, num_outputs, pool_nt, task.slug())?;

    Ok(M6LiveInteropMetrics {
        model_bytes: xgb_json.len(),
        codec_ms,
        oracle_predict_ms: phases.predict_wall_ms,
        arborsum_predict_ms,
        parity,
        tolerance_gate: M6_XGB_F32_PARITY_TOL,
        gate_passed,
        f64_roundtrip_max_abs_diff: Some(f64_rt_diff),
        f64_roundtrip_passed: Some(f64_rt_diff <= M6_XGB_F64_ROUNDTRIP_TOL),
    })
}

#[allow(clippy::too_many_arguments)]
fn run_live_arborsum_to_xgboost(
    xgb_bin: &Path,
    task: InteropTaskKind,
    cat_cols: &[usize],
    arbor_xgb_json: &str,
    codec_ms: f64,
    arborsum_predict_ms: f64,
    arbor_preds_f32: &[f64],
    xgb_f64_rt_diff: f64,
    test_rows: usize,
    effective_threads: usize,
    pin_cpus: Option<&str>,
    test_csv: &Path,
    task_dir: &Path,
) -> Result<M6LiveInteropMetrics> {
    let model_path = task_dir.join("arbor_export_xgb.json");
    let pred_path = task_dir.join("arbor_export_xgb_pred.txt");
    let metrics_path = task_dir.join("arbor_export_xgb_metrics.json");

    std::fs::write(&model_path, arbor_xgb_json).map_err(|err| ArborError::Io {
        context: "run_live_arborsum_to_xgboost::write_model",
        message: format!("failed writing '{}': {err}", model_path.display()),
    })?;

    let mut args = vec![
        "--model-in".to_string(),
        model_path.display().to_string(),
        "--test-csv".to_string(),
        test_csv.display().to_string(),
        "--pred-out".to_string(),
        pred_path.display().to_string(),
        "--metrics-json-out".to_string(),
        metrics_path.display().to_string(),
        "--nthread".to_string(),
        effective_threads.to_string(),
        "--raw-margin".to_string(),
        "0".to_string(),
    ];
    if !cat_cols.is_empty() {
        args.push("--cat-cols".to_string());
        args.push(join_usize_csv(cat_cols));
    }

    let cmd_opts = CommandRunOptions {
        pin_cpus: pin_cpus.map(str::to_string),
        perf_stat: false,
        measure_rss_via_time: false,
        scratch_dir: Some(task_dir.to_path_buf()),
    };
    let out = run_monitored_command(xgb_bin, &args, &cmd_opts)?;
    if !out.status.success() {
        return Err(ArborError::Io {
            context: "run_live_arborsum_to_xgboost",
            message: format!(
                "xgb_oracle --model-in ({}) exited with {}:\nstdout: {}\nstderr: {}",
                task.slug(),
                out.status,
                truncate_diagnostic(&out.stdout),
                truncate_diagnostic(&out.stderr),
            ),
        });
    }

    let xgb_preds = read_predictions_file(&pred_path, test_rows, task.num_outputs(), true)?;
    let metrics_text = std::fs::read_to_string(&metrics_path).map_err(|err| ArborError::Io {
        context: "run_live_arborsum_to_xgboost::metrics_json",
        message: format!("failed reading '{}': {err}", metrics_path.display()),
    })?;
    let phases: XgbPhaseMetrics =
        serde_json::from_str(&metrics_text).map_err(|err| ArborError::InvalidData {
            context: "run_live_arborsum_to_xgboost::metrics_json",
            reason: format!("malformed xgb_oracle metrics JSON: {err}"),
        })?;

    let parity = compute_parity(arbor_preds_f32, &xgb_preds)?;
    let gate_passed = parity.max_abs_diff <= M6_XGB_F32_PARITY_TOL;
    if !gate_passed {
        return Err(ArborError::InvalidData {
            context: "m6::interop::arborsum_to_xgboost",
            reason: format!(
                "{}: live ArborSum -> XGBoost max_abs_diff={:e} exceeded {M6_XGB_F32_PARITY_TOL:e} (at idx {})",
                task.slug(),
                parity.max_abs_diff,
                parity.max_abs_diff_index,
            ),
        });
    }

    Ok(M6LiveInteropMetrics {
        model_bytes: arbor_xgb_json.len(),
        codec_ms,
        oracle_predict_ms: phases.predict_wall_ms,
        arborsum_predict_ms,
        parity,
        tolerance_gate: M6_XGB_F32_PARITY_TOL,
        gate_passed,
        f64_roundtrip_max_abs_diff: Some(xgb_f64_rt_diff),
        f64_roundtrip_passed: Some(xgb_f64_rt_diff <= M6_XGB_F64_ROUNDTRIP_TOL),
    })
}

fn verify_xgboost_f64_roundtrip(
    ensemble: &TreeEnsemble,
    test_view_f64: RowMajorView<'_, f64>,
    num_outputs: usize,
    pool: &ThreadPool,
    task_slug: &str,
) -> Result<f64> {
    let re_json = ensemble.to_xgboost_json()?;
    let re_ens = TreeEnsemble::from_xgboost_json(&re_json)?;
    let mut p_orig = vec![0.0_f64; test_view_f64.n_rows() * num_outputs];
    let mut p_re = vec![0.0_f64; test_view_f64.n_rows() * num_outputs];
    ensemble.predict_row_major_f64_into(test_view_f64, false, &mut p_orig, pool)?;
    re_ens.predict_row_major_f64_into(test_view_f64, false, &mut p_re, pool)?;
    let diff = max_abs_diff_f64(&p_orig, &p_re);
    if diff > M6_XGB_F64_ROUNDTRIP_TOL {
        return Err(ArborError::InvalidData {
            context: "verify_xgboost_f64_roundtrip",
            reason: format!(
                "{task_slug}: XGBoost f64 round-trip max_abs_diff={diff:e} > {M6_XGB_F64_ROUNDTRIP_TOL:e}"
            ),
        });
    }
    Ok(diff)
}

fn build_codec_entry(
    codec: &str,
    encoded_bytes: usize,
    save_ms: f64,
    load_ms: f64,
    max_abs_diff: f64,
    zero_ulp_verified: bool,
    f64_roundtrip_max_abs_diff: Option<f64>,
) -> M6CodecBenchEntry {
    let mb = encoded_bytes as f64 / 1_000_000.0;
    M6CodecBenchEntry {
        codec: codec.to_string(),
        encoded_bytes,
        save_ms,
        load_ms,
        save_mb_per_sec: mb / (save_ms.max(1e-6) / 1000.0),
        load_mb_per_sec: mb / (load_ms.max(1e-6) / 1000.0),
        max_abs_diff,
        zero_ulp_verified,
        f64_roundtrip_max_abs_diff,
    }
}

// ============================================================================
// Suite 2: Safe Branchless / Array-Layout CPU Inference (`inference-sprint`)
// ============================================================================

#[derive(Clone, Copy)]
enum InferLayoutKind {
    RowMajorF32,
    RowMajorF64,
    ColMajorF32,
    ColMajorF64,
    CsrF32,
    CsrF64,
}

impl InferLayoutKind {
    const fn layout_slug(self) -> &'static str {
        match self {
            Self::RowMajorF32 | Self::RowMajorF64 => "row-major",
            Self::ColMajorF32 | Self::ColMajorF64 => "col-major",
            Self::CsrF32 | Self::CsrF64 => "csr",
        }
    }

    const fn dtype_slug(self) -> &'static str {
        match self {
            Self::RowMajorF32 | Self::ColMajorF32 | Self::CsrF32 => "f32",
            Self::RowMajorF64 | Self::ColMajorF64 | Self::CsrF64 => "f64",
        }
    }
}

struct InferMatrixViews {
    n_rows: usize,
    n_cols: usize,
    rm_f32: Vec<f32>,
    rm_f64: Vec<f64>,
    cm_f32: Vec<f32>,
    cm_f64: Vec<f64>,
    csr_indptr: Vec<usize>,
    csr_indices: Vec<u32>,
    csr_vals_f32: Vec<f32>,
    csr_vals_f64: Vec<f64>,
}

impl InferMatrixViews {
    fn from_row_major_f32(rm_f32: Vec<f32>, n_rows: usize, n_cols: usize) -> Self {
        let rm_f64: Vec<f64> = rm_f32.iter().map(|&v| f64::from(v)).collect();
        let mut cm_f32 = Vec::with_capacity(n_rows * n_cols);
        let mut cm_f64 = Vec::with_capacity(n_rows * n_cols);
        for c in 0..n_cols {
            for r in 0..n_rows {
                let v = rm_f32[r * n_cols + c];
                cm_f32.push(v);
                cm_f64.push(f64::from(v));
            }
        }
        let mut csr_indptr = Vec::with_capacity(n_rows + 1);
        let mut csr_indices = Vec::new();
        let mut csr_vals_f32 = Vec::new();
        let mut csr_vals_f64 = Vec::new();
        csr_indptr.push(0);
        for r in 0..n_rows {
            let base = r * n_cols;
            for c in 0..n_cols {
                let v = rm_f32[base + c];
                if v.is_nan() || v != 0.0 {
                    csr_indices.push(c as u32);
                    csr_vals_f32.push(v);
                    csr_vals_f64.push(f64::from(v));
                }
            }
            csr_indptr.push(csr_indices.len());
        }
        Self {
            n_rows,
            n_cols,
            rm_f32,
            rm_f64,
            cm_f32,
            cm_f64,
            csr_indptr,
            csr_indices,
            csr_vals_f32,
            csr_vals_f64,
        }
    }

    fn as_block(&self, layout: InferLayoutKind) -> Result<RowBlockView<'_>> {
        match layout {
            InferLayoutKind::RowMajorF32 => {
                Ok(RowMajorView::try_new(&self.rm_f32, self.n_rows, self.n_cols)?.into())
            }
            InferLayoutKind::RowMajorF64 => {
                Ok(RowMajorView::try_new(&self.rm_f64, self.n_rows, self.n_cols)?.into())
            }
            InferLayoutKind::ColMajorF32 => {
                Ok(ColMajorView::try_new(&self.cm_f32, self.n_rows, self.n_cols)?.into())
            }
            InferLayoutKind::ColMajorF64 => {
                Ok(ColMajorView::try_new(&self.cm_f64, self.n_rows, self.n_cols)?.into())
            }
            InferLayoutKind::CsrF32 => Ok(CsrView::try_new(
                self.n_rows,
                self.n_cols,
                &self.csr_indptr,
                &self.csr_indices,
                &self.csr_vals_f32,
            )?
            .into()),
            InferLayoutKind::CsrF64 => Ok(CsrView::try_new(
                self.n_rows,
                self.n_cols,
                &self.csr_indptr,
                &self.csr_indices,
                &self.csr_vals_f64,
            )?
            .into()),
        }
    }
}

fn inference_scale_params(scale: M6Scale) -> (usize, usize, &'static [u32], usize, usize, usize) {
    // (n_train, n_infer_rows, tree_counts, single_samples, batch_warmup, batch_iters)
    match scale {
        M6Scale::Smoke => (512, 1_024, &[50], 128, 1, 3),
        M6Scale::Standard => (4_000, 10_000, &[50, 200], 1_000, 2, 10),
        M6Scale::Full => (8_000, 10_000, &[50, 200], 2_000, 3, 20),
    }
}

fn build_synthetic_numerical_infer_ensemble(
    n_features: usize,
    num_trees: usize,
    target_depth: u8,
    seed: u64,
) -> Result<TreeEnsemble> {
    let mut rng = Xoshiro256PlusPlus::from_seed(seed);
    let mut trees = Vec::with_capacity(num_trees);
    for _ in 0..num_trees {
        if target_depth == 0 {
            let val = (rng.next_f64() - 0.5) * 0.25;
            trees.push(FlatTree::try_stump(n_features, val, None)?);
        } else {
            // Complete balanced binary tree of exact depth `target_depth` (`2^d - 1` internal, `2^d` leaves).
            let n_internal = (1usize << usize::from(target_depth)) - 1;
            let n_leaves = 1usize << usize::from(target_depth);
            let mut nodes = Vec::with_capacity(n_internal + n_leaves);
            for idx in 0..n_internal {
                let depth = ((idx + 1).ilog2()) as u8;
                let feat = ((rng.next_u64() as usize) % n_features) as u32;
                let thresh = (rng.next_f64() - 0.5) * 3.0;
                let dft_left = (rng.next_u64() & 1) == 0;
                let left = (2 * idx + 1) as u32;
                let right = (2 * idx + 2) as u32;
                nodes.push(TreeNode::numerical_split(
                    feat, thresh, left, right, dft_left, depth,
                ));
            }
            for leaf_id in 0..n_leaves {
                let val = (rng.next_f64() - 0.5) * 0.2;
                nodes.push(TreeNode::leaf(val, leaf_id as u32, target_depth));
            }
            trees.push(FlatTree::try_new(n_features, &nodes, None, Vec::new())?);
        }
    }
    TreeEnsemble::try_new(n_features, vec![0.125], PostTransform::Identity, trees)
}

fn build_mixed_categorical_infer_ensemble(
    train_ds: &SyntheticDataset,
    num_trees: u32,
    seed: u64,
    pool: &ThreadPool,
) -> Result<TreeEnsemble> {
    // Fit half categorical trees on `CategoricalRich` and interleave pure-numerical trees so the
    // M6 mixed-ensemble numerical fast path (`!tree.has_categorical_splits()`) is actively exercised.
    let n_cat_trees = (num_trees / 2).max(1);
    let n_num_trees = (num_trees as usize).saturating_sub(n_cat_trees as usize);

    let cfg = BoostingConfig {
        objective: ObjectiveSpec::BinaryLogLoss,
        n_estimators: n_cat_trees,
        learning_rate: 0.1,
        growth: TreeGrowthConfig {
            policy: TreeGrowthPolicy::LeafWise {
                num_leaves: 15,
                max_depth: Some(5),
            },
            min_child_samples: 5,
            min_child_weight: 1.0,
            min_split_gain: 0.0,
        },
        parallelism: ParallelismConfig {
            num_threads: Some(pool.num_threads()),
            mode: ParallelMode::Auto,
        },
        determinism: DeterminismConfig {
            seed,
            deterministic: true,
            deterministic_row_block_size: 4_096,
        },
        ..BoostingConfig::default()
    };
    let train_view = RowMajorView::try_new(&train_ds.features, train_ds.n_rows, train_ds.n_cols)?;
    let cat_model = GbdtBooster::new(cfg)?.fit_block_with_pool(
        train_view.into(),
        &train_ds.targets,
        FitOptions::new().with_feature_kinds(&train_ds.feature_kinds),
        pool,
    )?;

    let num_cols: Vec<usize> = train_ds
        .feature_kinds
        .iter()
        .enumerate()
        .filter_map(|(i, k)| matches!(k, FeatureKind::Numerical).then_some(i))
        .collect();
    let num_col_pool = if num_cols.is_empty() {
        vec![0usize]
    } else {
        num_cols
    };
    let mut rng = Xoshiro256PlusPlus::from_seed(seed ^ 0x62CA_7001);
    let mut mixed_trees = Vec::with_capacity(num_trees as usize);
    let cat_trees = cat_model.ensemble().trees();
    for i in 0..cat_trees.len().max(n_num_trees) {
        if i < cat_trees.len() {
            mixed_trees.push(cat_trees[i].clone());
        }
        if i < n_num_trees {
            // Pure-numerical depth-5 tree on numerical columns only.
            let n_internal = (1usize << 5) - 1;
            let n_leaves = 1usize << 5;
            let mut nodes = Vec::with_capacity(n_internal + n_leaves);
            for idx in 0..n_internal {
                let depth = ((idx + 1).ilog2()) as u8;
                let feat = num_col_pool[(rng.next_u64() as usize) % num_col_pool.len()] as u32;
                let thresh = (rng.next_f64() - 0.5) * 2.5;
                let dft_left = (rng.next_u64() & 1) == 0;
                nodes.push(TreeNode::numerical_split(
                    feat,
                    thresh,
                    (2 * idx + 1) as u32,
                    (2 * idx + 2) as u32,
                    dft_left,
                    depth,
                ));
            }
            for leaf_id in 0..n_leaves {
                nodes.push(TreeNode::leaf(
                    (rng.next_f64() - 0.5) * 0.15,
                    leaf_id as u32,
                    5,
                ));
            }
            mixed_trees.push(FlatTree::try_new(
                train_ds.n_cols,
                &nodes,
                None,
                Vec::new(),
            )?);
        }
    }

    TreeEnsemble::try_new(
        train_ds.n_cols,
        cat_model.ensemble().base_scores().to_vec(),
        PostTransform::Sigmoid,
        mixed_trees,
    )
}

fn generate_infer_numerical_matrix(n_rows: usize, n_cols: usize, seed: u64) -> InferMatrixViews {
    let mut rng = Xoshiro256PlusPlus::from_seed(seed);
    let mut rm = vec![0.0_f32; n_rows * n_cols];
    for slot in &mut rm {
        let u = rng.next_u64() % 100;
        *slot = if u < 3 {
            f32::NAN
        } else if u < 28 {
            0.0_f32
        } else {
            ((rng.next_f64() * 2.0 - 1.0) * 2.5) as f32
        };
    }
    InferMatrixViews::from_row_major_f32(rm, n_rows, n_cols)
}

#[allow(clippy::too_many_arguments)]
fn run_suite2_inference_sprint(
    config: &M6BenchConfig,
    scale: M6Scale,
    effective_threads: usize,
    repeats: usize,
    perf_active: bool,
    pool_1t: &ThreadPool,
    pool_nt: &ThreadPool,
) -> Result<Vec<M6InferenceSprintEntry>> {
    let (n_cat_train, n_infer_rows, tree_counts, single_samples, batch_warmup, base_iters) =
        inference_scale_params(scale);
    let batch_iters = base_iters.max(repeats);
    const NUM_COLS: usize = 20;

    let num_views = generate_infer_numerical_matrix(n_infer_rows, NUM_COLS, config.seed ^ 0x6201);

    let cat_ds = SyntheticSpec {
        kind: WorkloadKind::CategoricalRich,
        scale: scale.into(),
        n_rows: n_cat_train + n_infer_rows,
        n_cols: 16,
        seed: config.seed ^ 0x6202,
    }
    .generate()?;
    let (cat_train, cat_test) = cat_ds.split_train_test(n_cat_train)?;
    let cat_views = InferMatrixViews::from_row_major_f32(
        cat_test.features.clone(),
        cat_test.n_rows,
        cat_test.n_cols,
    );

    let mut entries = Vec::new();
    for &n_trees in tree_counts {
        let d6_ens = build_synthetic_numerical_infer_ensemble(
            NUM_COLS,
            n_trees as usize,
            6,
            config.seed ^ 0x62D6 ^ u64::from(n_trees),
        )?;
        let d8_ens = build_synthetic_numerical_infer_ensemble(
            NUM_COLS,
            n_trees as usize,
            8,
            config.seed ^ 0x62D8 ^ u64::from(n_trees),
        )?;
        let d0_ens = build_synthetic_numerical_infer_ensemble(
            NUM_COLS,
            n_trees as usize,
            0,
            config.seed ^ 0x62D0 ^ u64::from(n_trees),
        )?;
        let mixed_ens = build_mixed_categorical_infer_ensemble(
            &cat_train,
            n_trees,
            config.seed ^ 0x62CA ^ u64::from(n_trees),
            pool_nt,
        )?;

        let specs: Vec<(
            &str,
            &str,
            &TreeEnsemble,
            &InferMatrixViews,
            InferLayoutKind,
        )> = vec![
            (
                "flat_array_d6_row_f32",
                "FlatArrayTree<6> (8-row branchless)",
                &d6_ens,
                &num_views,
                InferLayoutKind::RowMajorF32,
            ),
            (
                "flat_array_d6_row_f64",
                "FlatArrayTree<6> (8-row branchless)",
                &d6_ens,
                &num_views,
                InferLayoutKind::RowMajorF64,
            ),
            (
                "flat_array_d6_col_f32",
                "ColMajor stack tile + FlatArrayTree<6>",
                &d6_ens,
                &num_views,
                InferLayoutKind::ColMajorF32,
            ),
            (
                "flat_array_d6_col_f64",
                "ColMajor stack tile + FlatArrayTree<6>",
                &d6_ens,
                &num_views,
                InferLayoutKind::ColMajorF64,
            ),
            (
                "flat_array_d6_csr_f32",
                "Csr + FlatArrayTree<6>",
                &d6_ens,
                &num_views,
                InferLayoutKind::CsrF32,
            ),
            (
                "flat_array_d6_csr_f64",
                "Csr + FlatArrayTree<6>",
                &d6_ens,
                &num_views,
                InferLayoutKind::CsrF64,
            ),
            (
                "deep_ilp8_d8_row_f32",
                "8-row deep ILP (depth=8)",
                &d8_ens,
                &num_views,
                InferLayoutKind::RowMajorF32,
            ),
            (
                "stump_d0_row_f32",
                "0-depth constant stump fast path",
                &d0_ens,
                &num_views,
                InferLayoutKind::RowMajorF32,
            ),
            (
                "mixed_cat_row_f32",
                "Mixed categorical + numerical fast path",
                &mixed_ens,
                &cat_views,
                InferLayoutKind::RowMajorF32,
            ),
            (
                "mixed_cat_col_f32",
                "Mixed categorical + ColMajor stack tile",
                &mixed_ens,
                &cat_views,
                InferLayoutKind::ColMajorF32,
            ),
        ];

        for (scenario, fast_path, ens, views, layout) in specs {
            let mut entry = measure_infer_scenario(
                scenario,
                fast_path,
                ens,
                views,
                layout,
                single_samples,
                batch_warmup,
                batch_iters,
                pool_1t,
                pool_nt,
            )?;
            if perf_active {
                let worker = format!("infer:{scenario}:{n_trees}:{effective_threads}");
                entry.perf_stat = collect_m6_perf_stat(config, effective_threads, worker)?.0;
            }
            entries.push(entry);
        }
    }

    Ok(entries)
}

#[allow(clippy::too_many_arguments)]
fn measure_infer_scenario(
    scenario: &str,
    fast_path: &str,
    ensemble: &TreeEnsemble,
    views: &InferMatrixViews,
    layout: InferLayoutKind,
    single_samples: usize,
    batch_warmup: usize,
    batch_iters: usize,
    pool_1t: &ThreadPool,
    pool_nt: &ThreadPool,
) -> Result<M6InferenceSprintEntry> {
    let n_rows = views.n_rows;
    let n_cols = views.n_cols;
    let block = views.as_block(layout)?;

    // 1. Single-row reference predictions + latency
    let mut single_ref = vec![0.0_f64; n_rows];
    match layout {
        InferLayoutKind::RowMajorF32 | InferLayoutKind::ColMajorF32 | InferLayoutKind::CsrF32 => {
            for (r, slot) in single_ref.iter_mut().enumerate() {
                *slot = ensemble.predict_row_f32(&views.rm_f32[r * n_cols..(r + 1) * n_cols])?;
            }
        }
        InferLayoutKind::RowMajorF64 | InferLayoutKind::ColMajorF64 | InferLayoutKind::CsrF64 => {
            for (r, slot) in single_ref.iter_mut().enumerate() {
                *slot = ensemble.predict_row_f64(&views.rm_f64[r * n_cols..(r + 1) * n_cols])?;
            }
        }
    }

    let mut single_ns = Vec::with_capacity(single_samples);
    for i in 0..single_samples {
        let r = i % n_rows;
        let t0 = Instant::now();
        let pred =
            match layout {
                InferLayoutKind::RowMajorF32
                | InferLayoutKind::ColMajorF32
                | InferLayoutKind::CsrF32 => ensemble
                    .predict_row_f32(black_box(&views.rm_f32[r * n_cols..(r + 1) * n_cols]))?,
                InferLayoutKind::RowMajorF64
                | InferLayoutKind::ColMajorF64
                | InferLayoutKind::CsrF64 => ensemble
                    .predict_row_f64(black_box(&views.rm_f64[r * n_cols..(r + 1) * n_cols]))?,
            };
        let dt = t0.elapsed().as_nanos() as f64;
        black_box(pred);
        single_ns.push(dt);
    }

    // 2. 1-thread batch
    let mut out_1t = vec![0.0_f64; n_rows];
    for _ in 0..batch_warmup {
        ensemble.predict_block_into(black_box(block), false, &mut out_1t, pool_1t)?;
        black_box(out_1t[0]);
    }
    let mut batch_1t_ns = Vec::with_capacity(batch_iters);
    for _ in 0..batch_iters {
        let t0 = Instant::now();
        ensemble.predict_block_into(black_box(block), false, black_box(&mut out_1t), pool_1t)?;
        let dt = t0.elapsed().as_nanos() as f64;
        black_box(out_1t[0]);
        batch_1t_ns.push(dt);
    }

    // 3. N-thread batch
    let mut out_nt = vec![0.0_f64; n_rows];
    for _ in 0..batch_warmup {
        ensemble.predict_block_into(black_box(block), false, &mut out_nt, pool_nt)?;
        black_box(out_nt[0]);
    }
    let mut batch_nt_ns = Vec::with_capacity(batch_iters);
    for _ in 0..batch_iters {
        let t0 = Instant::now();
        ensemble.predict_block_into(black_box(block), false, black_box(&mut out_nt), pool_nt)?;
        let dt = t0.elapsed().as_nanos() as f64;
        black_box(out_nt[0]);
        batch_nt_ns.push(dt);
    }

    // 4. Strict 0-ULP verification: `single == 1T == NT`
    assert_f64_slice_bit_exact("m6::infer::single_vs_1t", &single_ref, &out_1t)?;
    assert_f64_slice_bit_exact("m6::infer::1t_vs_nt", &out_1t, &out_nt)?;

    let single_ns_per_row = median_f64(&mut single_ns)?;
    let med_1t_ns = median_f64(&mut batch_1t_ns)?;
    let med_nt_ns = median_f64(&mut batch_nt_ns)?;
    let batch_1t_ns_per_row = med_1t_ns / (n_rows as f64);
    let batch_nt_ns_per_row = med_nt_ns / (n_rows as f64);
    let batch_1t_mrows_per_sec = (n_rows as f64) / (med_1t_ns.max(1.0) * 1e-3);
    let batch_nt_mrows_per_sec = (n_rows as f64) / (med_nt_ns.max(1.0) * 1e-3);
    let scaling_speedup = batch_1t_ns_per_row / batch_nt_ns_per_row.max(1e-9);
    let max_tree_depth = ensemble
        .trees()
        .iter()
        .map(FlatTree::max_depth)
        .max()
        .unwrap_or(0);

    Ok(M6InferenceSprintEntry {
        scenario: scenario.to_string(),
        fast_path: fast_path.to_string(),
        layout: layout.layout_slug().to_string(),
        dtype: layout.dtype_slug().to_string(),
        num_trees: ensemble.num_trees(),
        max_tree_depth,
        has_categorical_splits: ensemble.has_categorical_splits(),
        n_rows,
        n_cols,
        single_ns_per_row,
        batch_1t_ns_per_row,
        batch_1t_mrows_per_sec,
        batch_nt_ns_per_row,
        batch_nt_mrows_per_sec,
        scaling_speedup,
        zero_ulp_verified: true,
        perf_stat: None,
    })
}

fn run_infer_perf_worker_target(
    scenario: &str,
    num_trees: u32,
    scale: M6Scale,
    seed: u64,
    repeats: usize,
    pool: &ThreadPool,
) -> Result<()> {
    let (n_cat_train, n_infer_rows, _, _, _, base_iters) = inference_scale_params(scale);
    let iters = base_iters.max(repeats);
    let (ens, views, layout) = match scenario {
        "flat_array_d6_row_f32" => (
            build_synthetic_numerical_infer_ensemble(
                20,
                num_trees as usize,
                6,
                seed ^ 0x62D6 ^ u64::from(num_trees),
            )?,
            generate_infer_numerical_matrix(n_infer_rows, 20, seed ^ 0x6201),
            InferLayoutKind::RowMajorF32,
        ),
        "flat_array_d6_row_f64" => (
            build_synthetic_numerical_infer_ensemble(
                20,
                num_trees as usize,
                6,
                seed ^ 0x62D6 ^ u64::from(num_trees),
            )?,
            generate_infer_numerical_matrix(n_infer_rows, 20, seed ^ 0x6201),
            InferLayoutKind::RowMajorF64,
        ),
        "flat_array_d6_col_f32" => (
            build_synthetic_numerical_infer_ensemble(
                20,
                num_trees as usize,
                6,
                seed ^ 0x62D6 ^ u64::from(num_trees),
            )?,
            generate_infer_numerical_matrix(n_infer_rows, 20, seed ^ 0x6201),
            InferLayoutKind::ColMajorF32,
        ),
        "flat_array_d6_col_f64" => (
            build_synthetic_numerical_infer_ensemble(
                20,
                num_trees as usize,
                6,
                seed ^ 0x62D6 ^ u64::from(num_trees),
            )?,
            generate_infer_numerical_matrix(n_infer_rows, 20, seed ^ 0x6201),
            InferLayoutKind::ColMajorF64,
        ),
        "flat_array_d6_csr_f32" => (
            build_synthetic_numerical_infer_ensemble(
                20,
                num_trees as usize,
                6,
                seed ^ 0x62D6 ^ u64::from(num_trees),
            )?,
            generate_infer_numerical_matrix(n_infer_rows, 20, seed ^ 0x6201),
            InferLayoutKind::CsrF32,
        ),
        "flat_array_d6_csr_f64" => (
            build_synthetic_numerical_infer_ensemble(
                20,
                num_trees as usize,
                6,
                seed ^ 0x62D6 ^ u64::from(num_trees),
            )?,
            generate_infer_numerical_matrix(n_infer_rows, 20, seed ^ 0x6201),
            InferLayoutKind::CsrF64,
        ),
        "deep_ilp8_d8_row_f32" => (
            build_synthetic_numerical_infer_ensemble(
                20,
                num_trees as usize,
                8,
                seed ^ 0x62D8 ^ u64::from(num_trees),
            )?,
            generate_infer_numerical_matrix(n_infer_rows, 20, seed ^ 0x6201),
            InferLayoutKind::RowMajorF32,
        ),
        "stump_d0_row_f32" => (
            build_synthetic_numerical_infer_ensemble(
                20,
                num_trees as usize,
                0,
                seed ^ 0x62D0 ^ u64::from(num_trees),
            )?,
            generate_infer_numerical_matrix(n_infer_rows, 20, seed ^ 0x6201),
            InferLayoutKind::RowMajorF32,
        ),
        "mixed_cat_row_f32" | "mixed_cat_col_f32" => {
            let cat_ds = SyntheticSpec {
                kind: WorkloadKind::CategoricalRich,
                scale: scale.into(),
                n_rows: n_cat_train + n_infer_rows,
                n_cols: 16,
                seed: seed ^ 0x6202,
            }
            .generate()?;
            let (cat_train, cat_test) = cat_ds.split_train_test(n_cat_train)?;
            let ens = build_mixed_categorical_infer_ensemble(
                &cat_train,
                num_trees,
                seed ^ 0x62CA ^ u64::from(num_trees),
                pool,
            )?;
            let views = InferMatrixViews::from_row_major_f32(
                cat_test.features,
                cat_test.n_rows,
                cat_test.n_cols,
            );
            let lay = if scenario == "mixed_cat_col_f32" {
                InferLayoutKind::ColMajorF32
            } else {
                InferLayoutKind::RowMajorF32
            };
            (ens, views, lay)
        }
        other => {
            return Err(ArborError::InvalidConfig {
                field: "perf_worker",
                reason: format!("unknown inference scenario '{other}'"),
            });
        }
    };

    let block = views.as_block(layout)?;
    let mut out = vec![0.0_f64; views.n_rows];
    for _ in 0..iters {
        ens.predict_block_into(black_box(block), false, black_box(&mut out), pool)?;
        black_box(out[0]);
    }
    Ok(())
}

// ============================================================================
// Suite 3: Hardware-Counter Training Sprint (`training-sprint`)
// ============================================================================

#[derive(Clone, Copy)]
enum M6TrainWorkload {
    WideSparseEfb,
    DenseU4Lowcard,
    DenseRegression,
    MulticlassK4,
}

impl M6TrainWorkload {
    const ALL: [Self; 4] = [
        Self::WideSparseEfb,
        Self::DenseU4Lowcard,
        Self::DenseRegression,
        Self::MulticlassK4,
    ];

    const fn slug(self) -> &'static str {
        match self {
            Self::WideSparseEfb => "wide-sparse-efb",
            Self::DenseU4Lowcard => "dense-u4-lowcard",
            Self::DenseRegression => "dense-regression",
            Self::MulticlassK4 => "multiclass-k4",
        }
    }

    fn from_slug(s: &str) -> Result<Self> {
        match s {
            "wide-sparse-efb" => Ok(Self::WideSparseEfb),
            "dense-u4-lowcard" => Ok(Self::DenseU4Lowcard),
            "dense-regression" => Ok(Self::DenseRegression),
            "multiclass-k4" => Ok(Self::MulticlassK4),
            other => Err(ArborError::InvalidConfig {
                field: "perf_worker",
                reason: format!("unknown training-sprint workload '{other}'"),
            }),
        }
    }

    const fn max_bin(self) -> u16 {
        match self {
            Self::DenseU4Lowcard => 16,
            Self::WideSparseEfb | Self::DenseRegression | Self::MulticlassK4 => 255,
        }
    }

    const fn objective(self) -> ObjectiveSpec {
        match self {
            Self::MulticlassK4 => ObjectiveSpec::MulticlassSoftmax { num_classes: 4 },
            _ => ObjectiveSpec::L2,
        }
    }

    const fn objective_label(self) -> &'static str {
        match self {
            Self::MulticlassK4 => "MulticlassSoftmax(K=4)",
            _ => "L2",
        }
    }

    const fn num_outputs(self) -> usize {
        match self {
            Self::MulticlassK4 => 4,
            _ => 1,
        }
    }

    const fn dims(self, scale: M6Scale) -> (usize, usize, u32, u32, f64) {
        // (n_rows, n_cols, n_estimators, num_leaves, learning_rate)
        match (self, scale) {
            (Self::WideSparseEfb, M6Scale::Smoke) => (1_000, 100, 8, 31, 0.05),
            (Self::WideSparseEfb, M6Scale::Standard) => (40_000, 400, 50, 63, 0.05),
            (Self::WideSparseEfb, M6Scale::Full) => (200_000, 1_000, 100, 63, 0.05),

            (Self::DenseU4Lowcard, M6Scale::Smoke) => (1_000, 24, 8, 31, 0.05),
            (Self::DenseU4Lowcard, M6Scale::Standard) => (50_000, 32, 50, 63, 0.05),
            (Self::DenseU4Lowcard, M6Scale::Full) => (200_000, 32, 100, 63, 0.05),

            (Self::DenseRegression, M6Scale::Smoke) => (1_000, 24, 8, 31, 0.1),
            (Self::DenseRegression, M6Scale::Standard) => (50_000, 64, 50, 31, 0.1),
            (Self::DenseRegression, M6Scale::Full) => (100_000, 100, 200, 31, 0.1),

            (Self::MulticlassK4, M6Scale::Smoke) => (1_000, 20, 8, 31, 0.1),
            (Self::MulticlassK4, M6Scale::Standard) => (30_000, 24, 50, 31, 0.1),
            (Self::MulticlassK4, M6Scale::Full) => (50_000, 24, 100, 31, 0.1),
        }
    }
}

#[allow(clippy::too_many_arguments)]
fn run_suite3_training_sprint(
    config: &M6BenchConfig,
    scale: M6Scale,
    effective_threads: usize,
    repeats: usize,
    avx2_available: bool,
    lgb_bin: Option<&ResolvedBinary>,
    xgb_bin: Option<&ResolvedBinary>,
    perf_active: bool,
    root_work_dir: Option<&Path>,
    pool_1t: &ThreadPool,
    pool_nt: &ThreadPool,
) -> Result<M6TrainingSprintReport> {
    let mut micro_kernels = run_suite3a_hotspot_micro_kernels(scale, avx2_available, pool_1t)?;
    if perf_active {
        for entry in &mut micro_kernels {
            let spec = format!("micro:{}:{}", entry.benchmark, entry.variant);
            entry.perf_stat = collect_m6_perf_stat(config, effective_threads, spec)?.0;
        }
    }

    let mut workloads = Vec::with_capacity(M6TrainWorkload::ALL.len());
    for wl in M6TrainWorkload::ALL {
        workloads.push(run_suite3b_workload(
            wl,
            config,
            scale,
            effective_threads,
            repeats,
            lgb_bin,
            xgb_bin,
            perf_active,
            root_work_dir,
            pool_1t,
            pool_nt,
        )?);
    }

    Ok(M6TrainingSprintReport {
        micro_kernels,
        workloads,
    })
}

fn run_suite3a_hotspot_micro_kernels(
    scale: M6Scale,
    avx2_available: bool,
    pool_1t: &ThreadPool,
) -> Result<Vec<M6MicroKernelEntry>> {
    let mut entries = Vec::with_capacity(6);
    let backends: Vec<(&str, KernelBackend)> = if avx2_available {
        vec![
            ("scalar", KernelBackend::Scalar),
            ("avx2", KernelBackend::Avx2),
        ]
    } else {
        vec![("scalar", KernelBackend::Scalar)]
    };

    // 1. `hist_subtract_100f_x_256b` (Hotspot A — M6-Perf-01)
    run_hist_subtract_micro(scale, &backends, &mut entries)?;

    // 2. `hist_dense_u8_16b_heavy_dup` (Hotspot C — M6-Perf-03 zero-GPR vcvtps2pd)
    run_hist_u8_heavy_dup_micro(scale, &backends, &mut entries)?;

    // 3. `hist_dense_u16_2048_indexed` (Hotspot D — M6-Perf-04 >512-bin regression fix)
    run_hist_u16_indexed_2048_micro(scale, &backends, pool_1t, &mut entries)?;

    Ok(entries)
}

fn run_hist_subtract_micro(
    scale: M6Scale,
    backends: &[(&str, KernelBackend)],
    out: &mut Vec<M6MicroKernelEntry>,
) -> Result<()> {
    let (warmup, iters, batch) = match scale {
        M6Scale::Smoke => (2usize, 8usize, 1usize),
        M6Scale::Standard => (5, 30, 4),
        M6Scale::Full => (10, 50, 10),
    };
    let n_bins = SUBTRACT_BENCH_BINS;
    let mut parent_hist = AlignedVec::<HistBin, 64>::try_zeroed(n_bins)?;
    let mut parent_counts = AlignedVec::<u32, 64>::try_zeroed(n_bins)?;
    let mut built_hist = AlignedVec::<HistBin, 64>::try_zeroed(n_bins)?;
    let mut built_counts = AlignedVec::<u32, 64>::try_zeroed(n_bins)?;

    let mut rng = SplitMix64::new(M6_MICRO_SEED ^ 0x0101);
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

    let mut ref_hist = AlignedVec::<HistBin, 64>::try_zeroed(n_bins)?;
    let mut ref_counts = AlignedVec::<u32, 64>::try_zeroed(n_bins)?;
    let ref_status = subtract_histograms(
        parent_hist.as_slice(),
        parent_counts.as_slice(),
        built_hist.as_slice(),
        built_counts.as_slice(),
        ref_hist.as_mut_slice(),
        ref_counts.as_mut_slice(),
        KernelBackend::Scalar,
    )?;
    if ref_status != SubtractionStatus::Exact {
        return Err(ArborError::InvalidData {
            context: "hist_subtract_100f_x_256b",
            reason: format!("expected SubtractionStatus::Exact, got {ref_status:?}"),
        });
    }

    let mut dst_hist = AlignedVec::<HistBin, 64>::try_zeroed(n_bins)?;
    let mut dst_counts = AlignedVec::<u32, 64>::try_zeroed(n_bins)?;
    let bytes_moved = n_bins * HIST_BIN_OP_BYTES_PER_BIN;
    let mut scalar_us = None;

    for &(variant, backend) in backends {
        for _ in 0..warmup {
            for _ in 0..batch {
                let st = subtract_histograms(
                    black_box(parent_hist.as_slice()),
                    black_box(parent_counts.as_slice()),
                    black_box(built_hist.as_slice()),
                    black_box(built_counts.as_slice()),
                    dst_hist.as_mut_slice(),
                    dst_counts.as_mut_slice(),
                    backend,
                )?;
                black_box(st);
            }
        }
        let mut samples_us = Vec::with_capacity(iters);
        for _ in 0..iters {
            let t0 = Instant::now();
            for _ in 0..batch {
                let st = subtract_histograms(
                    black_box(parent_hist.as_slice()),
                    black_box(parent_counts.as_slice()),
                    black_box(built_hist.as_slice()),
                    black_box(built_counts.as_slice()),
                    black_box(dst_hist.as_mut_slice()),
                    black_box(dst_counts.as_mut_slice()),
                    backend,
                )?;
                black_box(st);
            }
            samples_us.push((t0.elapsed().as_nanos() as f64) / (1000.0 * batch as f64));
        }
        assert_hist_bit_exact(
            "hist_subtract_100f_x_256b",
            variant,
            ref_hist.as_slice(),
            ref_counts.as_slice(),
            dst_hist.as_slice(),
            dst_counts.as_slice(),
        )?;
        let median_us = median_f64(&mut samples_us)?;
        if variant == "scalar" {
            scalar_us = Some(median_us);
        }
        let gb_per_sec = (bytes_moved as f64) / (median_us.max(1e-6) * 1e3);
        let speedup = scalar_us.map_or(1.0, |s| s / median_us.max(1e-6));
        out.push(M6MicroKernelEntry {
            benchmark: "hist_subtract_100f_x_256b".to_string(),
            variant: variant.to_string(),
            elements: n_bins,
            bytes_moved,
            median_us,
            gb_per_sec,
            speedup_vs_scalar: speedup,
            zero_ulp_verified: true,
            perf_stat: None,
        });
    }
    Ok(())
}

fn run_hist_u8_heavy_dup_micro(
    scale: M6Scale,
    backends: &[(&str, KernelBackend)],
    out: &mut Vec<M6MicroKernelEntry>,
) -> Result<()> {
    let (n_rows, warmup, iters) = match scale {
        M6Scale::Smoke => (8_192usize, 2usize, 8usize),
        M6Scale::Standard => (262_144, 3, 20),
        M6Scale::Full => (1_000_000, 5, 35),
    };
    const NUM_BINS: u16 = 16;
    let mut bins = AlignedVec::<u8, 64>::try_zeroed(n_rows)?;
    let mut grads = AlignedVec::<GradHess, 64>::try_zeroed(n_rows)?;
    let mut rng = SplitMix64::new(M6_MICRO_SEED ^ 0x0202);
    for i in 0..n_rows {
        let x = rng.next_u64();
        bins.as_mut_slice()[i] = if (x % 10) < 8 {
            0
        } else {
            1 + (((x >> 8) % 15) as u8)
        };
        let u = ((x >> 40) as f32) * (1.0 / 16_777_216.0);
        let v = (((x >> 16) & 0xFF_FFFF) as f32) * (1.0 / 16_777_216.0);
        grads.as_mut_slice()[i] = GradHess::new((u * 2.0 - 1.0) * 1.4, 0.1 + v);
    }

    let mut ref_hist = AlignedVec::<HistBin, 64>::try_zeroed(usize::from(NUM_BINS))?;
    let mut ref_counts = AlignedVec::<u32, 64>::try_zeroed(usize::from(NUM_BINS))?;
    build_histogram_dense_u8_contiguous(
        bins.as_slice(),
        grads.as_slice(),
        NUM_BINS,
        ref_hist.as_mut_slice(),
        ref_counts.as_mut_slice(),
        KernelBackend::Scalar,
    )?;

    let mut dst_hist = AlignedVec::<HistBin, 64>::try_zeroed(usize::from(NUM_BINS))?;
    let mut dst_counts = AlignedVec::<u32, 64>::try_zeroed(usize::from(NUM_BINS))?;
    let bytes_moved = n_rows * DENSE_U8_CONTIG_BYTES_PER_ROW;
    let mut scalar_us = None;

    for &(variant, backend) in backends {
        for _ in 0..warmup {
            build_histogram_dense_u8_contiguous(
                black_box(bins.as_slice()),
                black_box(grads.as_slice()),
                NUM_BINS,
                dst_hist.as_mut_slice(),
                dst_counts.as_mut_slice(),
                backend,
            )?;
            black_box(dst_hist.as_slice()[0]);
        }
        let mut samples_us = Vec::with_capacity(iters);
        for _ in 0..iters {
            let t0 = Instant::now();
            build_histogram_dense_u8_contiguous(
                black_box(bins.as_slice()),
                black_box(grads.as_slice()),
                NUM_BINS,
                black_box(dst_hist.as_mut_slice()),
                black_box(dst_counts.as_mut_slice()),
                backend,
            )?;
            samples_us.push(t0.elapsed().as_nanos() as f64 / 1000.0);
            black_box(dst_hist.as_slice()[0]);
        }
        assert_hist_bit_exact(
            "hist_dense_u8_16b_heavy_dup",
            variant,
            ref_hist.as_slice(),
            ref_counts.as_slice(),
            dst_hist.as_slice(),
            dst_counts.as_slice(),
        )?;
        let median_us = median_f64(&mut samples_us)?;
        if variant == "scalar" {
            scalar_us = Some(median_us);
        }
        let gb_per_sec = (bytes_moved as f64) / (median_us.max(1e-6) * 1e3);
        let speedup = scalar_us.map_or(1.0, |s| s / median_us.max(1e-6));
        out.push(M6MicroKernelEntry {
            benchmark: "hist_dense_u8_16b_heavy_dup".to_string(),
            variant: variant.to_string(),
            elements: n_rows,
            bytes_moved,
            median_us,
            gb_per_sec,
            speedup_vs_scalar: speedup,
            zero_ulp_verified: true,
            perf_stat: None,
        });
    }
    Ok(())
}

fn run_hist_u16_indexed_2048_micro(
    scale: M6Scale,
    backends: &[(&str, KernelBackend)],
    pool_1t: &ThreadPool,
    out: &mut Vec<M6MicroKernelEntry>,
) -> Result<()> {
    let (total_rows, leaf_rows, warmup, iters) = match scale {
        M6Scale::Smoke => (16_384usize, 4_096usize, 2usize, 8usize),
        M6Scale::Standard => (262_144, 32_768, 3, 25),
        M6Scale::Full => (1_000_000, 32_768, 5, 50),
    };
    const NUM_BINS: u16 = 2_048;
    let mut bins = AlignedVec::<u16, 64>::try_zeroed(total_rows)?;
    let mut grads = AlignedVec::<GradHess, 64>::try_zeroed(total_rows)?;
    let mut rng = SplitMix64::new(M6_MICRO_SEED ^ 0x0303);
    for i in 0..total_rows {
        let x = rng.next_u64();
        bins.as_mut_slice()[i] = (x % u64::from(NUM_BINS)) as u16;
        let u = ((x >> 40) as f32) * (1.0 / 16_777_216.0);
        let v = (((x >> 16) & 0xFF_FFFF) as f32) * (1.0 / 16_777_216.0);
        grads.as_mut_slice()[i] = GradHess::new((u * 2.0 - 1.0) * 1.3, 0.1 + v);
    }

    let mut leaf_indices = AlignedVec::<u32, 64>::try_zeroed(leaf_rows)?;
    let stride = (total_rows / leaf_rows).max(1);
    for (i, slot) in leaf_indices.as_mut_slice().iter_mut().enumerate() {
        let jitter = (rng.next_u64() as usize) % stride;
        *slot = ((i * stride + jitter) % total_rows) as u32;
    }
    let mut ordered_buf = OrderedGradBuf::try_new(leaf_rows)?;
    let ordered_grads = gather_ordered_grads(
        &mut ordered_buf,
        grads.as_slice(),
        leaf_indices.as_slice(),
        pool_1t,
    )?;

    let mut ref_hist = AlignedVec::<HistBin, 64>::try_zeroed(usize::from(NUM_BINS))?;
    let mut ref_counts = AlignedVec::<u32, 64>::try_zeroed(usize::from(NUM_BINS))?;
    build_histogram_dense_u16_indexed(
        bins.as_slice(),
        leaf_indices.as_slice(),
        ordered_grads,
        NUM_BINS,
        ref_hist.as_mut_slice(),
        ref_counts.as_mut_slice(),
        KernelBackend::Scalar,
    )?;

    let mut dst_hist = AlignedVec::<HistBin, 64>::try_zeroed(usize::from(NUM_BINS))?;
    let mut dst_counts = AlignedVec::<u32, 64>::try_zeroed(usize::from(NUM_BINS))?;
    let bytes_moved = leaf_rows * DENSE_U16_INDEXED_BYTES_PER_ROW;
    let mut scalar_us = None;

    for &(variant, backend) in backends {
        for _ in 0..warmup {
            build_histogram_dense_u16_indexed(
                black_box(bins.as_slice()),
                black_box(leaf_indices.as_slice()),
                black_box(ordered_grads),
                NUM_BINS,
                dst_hist.as_mut_slice(),
                dst_counts.as_mut_slice(),
                backend,
            )?;
            black_box(dst_hist.as_slice()[0]);
        }
        let mut samples_us = Vec::with_capacity(iters);
        for _ in 0..iters {
            let t0 = Instant::now();
            build_histogram_dense_u16_indexed(
                black_box(bins.as_slice()),
                black_box(leaf_indices.as_slice()),
                black_box(ordered_grads),
                NUM_BINS,
                black_box(dst_hist.as_mut_slice()),
                black_box(dst_counts.as_mut_slice()),
                backend,
            )?;
            samples_us.push(t0.elapsed().as_nanos() as f64 / 1000.0);
            black_box(dst_hist.as_slice()[0]);
        }
        assert_hist_bit_exact(
            "hist_dense_u16_2048_indexed",
            variant,
            ref_hist.as_slice(),
            ref_counts.as_slice(),
            dst_hist.as_slice(),
            dst_counts.as_slice(),
        )?;
        let median_us = median_f64(&mut samples_us)?;
        if variant == "scalar" {
            scalar_us = Some(median_us);
        }
        let gb_per_sec = (bytes_moved as f64) / (median_us.max(1e-6) * 1e3);
        let speedup = scalar_us.map_or(1.0, |s| s / median_us.max(1e-6));
        out.push(M6MicroKernelEntry {
            benchmark: "hist_dense_u16_2048_indexed".to_string(),
            variant: variant.to_string(),
            elements: leaf_rows,
            bytes_moved,
            median_us,
            gb_per_sec,
            speedup_vs_scalar: speedup,
            zero_ulp_verified: true,
            perf_stat: None,
        });
    }
    Ok(())
}

fn run_micro_perf_worker_target(
    bench_name: &str,
    variant: &str,
    scale: M6Scale,
    pool_1t: &ThreadPool,
) -> Result<()> {
    let backend = match variant {
        "scalar" => KernelBackend::Scalar,
        "avx2" => KernelBackend::Avx2,
        other => {
            return Err(ArborError::InvalidConfig {
                field: "perf_worker",
                reason: format!("unknown micro variant '{other}'"),
            });
        }
    };
    let mut entries = Vec::new();
    match bench_name {
        "hist_subtract_100f_x_256b" => {
            run_hist_subtract_micro(scale, &[(variant, backend)], &mut entries)?;
        }
        "hist_dense_u8_16b_heavy_dup" => {
            run_hist_u8_heavy_dup_micro(scale, &[(variant, backend)], &mut entries)?;
        }
        "hist_dense_u16_2048_indexed" => {
            run_hist_u16_indexed_2048_micro(scale, &[(variant, backend)], pool_1t, &mut entries)?;
        }
        other => {
            return Err(ArborError::InvalidConfig {
                field: "perf_worker",
                reason: format!("unknown micro benchmark '{other}'"),
            });
        }
    }
    black_box(entries.len());
    Ok(())
}

fn generate_training_sprint_dataset(
    wl: M6TrainWorkload,
    scale: M6Scale,
    seed: u64,
    train_fraction: f64,
) -> Result<(SyntheticDataset, SyntheticDataset)> {
    let (n_rows, n_cols, _, _, _) = wl.dims(scale);
    let ds = match wl {
        M6TrainWorkload::WideSparseEfb => SyntheticSpec {
            kind: WorkloadKind::WideSparseEfb,
            scale: scale.into(),
            n_rows,
            n_cols,
            seed: seed ^ 0x4002,
        }
        .generate()?,
        M6TrainWorkload::DenseU4Lowcard => {
            generate_dense_u4_lowcard_dataset(n_rows, n_cols, seed ^ 0x4001)?
        }
        M6TrainWorkload::DenseRegression => SyntheticSpec {
            kind: WorkloadKind::DenseRegression,
            scale: scale.into(),
            n_rows,
            n_cols,
            seed: seed ^ 0x3001,
        }
        .generate()?,
        M6TrainWorkload::MulticlassK4 => {
            generate_multiclass_k4_dataset(n_rows, n_cols, seed ^ 0x5007)?
        }
    };
    let train_rows = split_train_row_count(ds.n_rows, train_fraction);
    ds.split_train_test(train_rows)
}

#[allow(clippy::too_many_arguments)]
fn run_suite3b_workload(
    wl: M6TrainWorkload,
    config: &M6BenchConfig,
    scale: M6Scale,
    effective_threads: usize,
    repeats: usize,
    lgb_bin: Option<&ResolvedBinary>,
    xgb_bin: Option<&ResolvedBinary>,
    perf_active: bool,
    root_work_dir: Option<&Path>,
    pool_1t: &ThreadPool,
    pool_nt: &ThreadPool,
) -> Result<M6TrainingWorkloadReport> {
    let (_, _, n_estimators, num_leaves, learning_rate) = wl.dims(scale);
    let (train_ds, test_ds) =
        generate_training_sprint_dataset(wl, scale, config.seed, config.train_fraction)?;

    let arborsum_engines: &[M6TrainEngine] = match wl {
        M6TrainWorkload::WideSparseEfb => &[
            M6TrainEngine::ArborsumUnbundled,
            M6TrainEngine::ArborsumEfbLossless,
            M6TrainEngine::ArborsumEfbLossy,
        ],
        M6TrainWorkload::DenseU4Lowcard
        | M6TrainWorkload::DenseRegression
        | M6TrainWorkload::MulticlassK4 => &[M6TrainEngine::ArborsumAuto],
    };

    let mut runs = Vec::new();
    let mut preds_by_engine: BTreeMap<M6TrainEngine, Vec<f64>> = BTreeMap::new();
    let mut internal_invariants_verified = true;

    for &engine in arborsum_engines {
        let (mut metrics, preds) = run_arborsum_train_engine(
            wl,
            engine,
            scale,
            effective_threads,
            repeats,
            n_estimators,
            num_leaves,
            learning_rate,
            &train_ds,
            &test_ds,
            config.seed,
            config.spin_iters,
            pool_1t,
            pool_nt,
        )?;
        if metrics.determinism_1t_vs_nt_verified != Some(true) {
            internal_invariants_verified = false;
        }
        if perf_active {
            let worker = format!("train:{}:{}", wl.slug(), engine.slug());
            let (perf, rss) = collect_m6_perf_stat(config, effective_threads, worker)?;
            metrics.perf_stat = perf;
            if rss.is_some() {
                metrics.peak_rss_kb = rss;
            }
        }
        preds_by_engine.insert(engine, preds);
        runs.push(M6TrainEngineReport {
            engine,
            outcome: M6TrainRunStatus::Completed(Box::new(metrics)),
        });
    }

    // Verify 0-ULP `arborsum-unbundled == arborsum-efb-lossless` on `WideSparseEfb`.
    if matches!(wl, M6TrainWorkload::WideSparseEfb)
        && let (Some(unb), Some(lossless)) = (
            preds_by_engine.get(&M6TrainEngine::ArborsumUnbundled),
            preds_by_engine.get(&M6TrainEngine::ArborsumEfbLossless),
        )
    {
        assert_f64_slice_bit_exact("m6::train::efb_unbundled_vs_lossless", unb, lossless)?;
    }

    let wl_paths = if let Some(root) = root_work_dir {
        let dir = root.join("train").join(wl.slug());
        std::fs::create_dir_all(&dir).map_err(|err| ArborError::Io {
            context: "run_suite3b_workload",
            message: format!("failed creating '{}': {err}", dir.display()),
        })?;
        let train_csv = dir.join("train.csv");
        let test_csv = dir.join("test.csv");
        let _ = write_dataset_csv_file(&train_ds, &train_csv)?;
        let _ = write_dataset_csv_file(&test_ds, &test_csv)?;
        Some((dir, train_csv, test_csv))
    } else {
        None
    };

    // LightGBM (`lightgbm-col`)
    match (lgb_bin, &wl_paths) {
        (Some(bin), Some((dir, train_csv, test_csv))) => {
            let (metrics, preds) = run_lightgbm_train_engine(
                &bin.path,
                wl,
                effective_threads,
                n_estimators,
                num_leaves,
                learning_rate,
                &train_ds,
                &test_ds,
                train_csv,
                test_csv,
                dir,
                config.seed,
                config.pin_cpus.as_deref(),
                perf_active,
                pool_nt,
            )?;
            preds_by_engine.insert(M6TrainEngine::LightgbmCol, preds);
            runs.push(M6TrainEngineReport {
                engine: M6TrainEngine::LightgbmCol,
                outcome: M6TrainRunStatus::Completed(Box::new(metrics)),
            });
        }
        _ => {
            runs.push(M6TrainEngineReport {
                engine: M6TrainEngine::LightgbmCol,
                outcome: M6TrainRunStatus::Skipped {
                    reason: format!(
                        "{ENV_LIGHTGBM_BIN} not set and '{DEFAULT_LIGHTGBM_EXE}' not found on PATH"
                    ),
                },
            });
        }
    }

    // XGBoost (`xgboost-lossguide`)
    match (xgb_bin, &wl_paths) {
        (Some(bin), Some((dir, train_csv, test_csv))) => {
            let (metrics, preds) = run_xgboost_train_engine(
                &bin.path,
                wl,
                effective_threads,
                n_estimators,
                num_leaves,
                learning_rate,
                &test_ds,
                train_csv,
                test_csv,
                dir,
                config.seed,
                config.pin_cpus.as_deref(),
                perf_active,
                pool_nt,
            )?;
            preds_by_engine.insert(M6TrainEngine::XgboostLossguide, preds);
            runs.push(M6TrainEngineReport {
                engine: M6TrainEngine::XgboostLossguide,
                outcome: M6TrainRunStatus::Completed(Box::new(metrics)),
            });
        }
        _ => {
            runs.push(M6TrainEngineReport {
                engine: M6TrainEngine::XgboostLossguide,
                outcome: M6TrainRunStatus::Skipped {
                    reason: format!(
                        "{ENV_XGBOOST_BIN} not set and '{DEFAULT_XGBOOST_EXE}' not found on PATH"
                    ),
                },
            });
        }
    }

    // Pairwise parity
    let candidate_pairs: &[(M6TrainEngine, M6TrainEngine)] = match wl {
        M6TrainWorkload::WideSparseEfb => &[
            (
                M6TrainEngine::ArborsumUnbundled,
                M6TrainEngine::ArborsumEfbLossless,
            ),
            (
                M6TrainEngine::ArborsumUnbundled,
                M6TrainEngine::ArborsumEfbLossy,
            ),
            (M6TrainEngine::ArborsumEfbLossy, M6TrainEngine::LightgbmCol),
            (
                M6TrainEngine::ArborsumEfbLossy,
                M6TrainEngine::XgboostLossguide,
            ),
            (M6TrainEngine::LightgbmCol, M6TrainEngine::XgboostLossguide),
        ],
        M6TrainWorkload::DenseU4Lowcard
        | M6TrainWorkload::DenseRegression
        | M6TrainWorkload::MulticlassK4 => &[
            (M6TrainEngine::ArborsumAuto, M6TrainEngine::LightgbmCol),
            (M6TrainEngine::ArborsumAuto, M6TrainEngine::XgboostLossguide),
            (M6TrainEngine::LightgbmCol, M6TrainEngine::XgboostLossguide),
        ],
    };
    let mut parity = Vec::new();
    for &(lhs_engine, rhs_engine) in candidate_pairs {
        if let (Some(lhs), Some(rhs)) = (
            preds_by_engine.get(&lhs_engine),
            preds_by_engine.get(&rhs_engine),
        ) {
            parity.push(M6TrainParityEntry {
                lhs_engine,
                rhs_engine,
                metrics: compute_parity(lhs, rhs)?,
            });
        }
    }

    Ok(M6TrainingWorkloadReport {
        workload: wl.slug().to_string(),
        objective: wl.objective_label().to_string(),
        n_train: train_ds.n_rows,
        n_test: test_ds.n_rows,
        n_cols: train_ds.n_cols,
        n_estimators,
        num_leaves,
        max_bin: wl.max_bin(),
        internal_invariants_verified,
        runs,
        parity,
    })
}

fn train_engine_efb_params(wl: M6TrainWorkload, engine: M6TrainEngine) -> Result<(bool, f64)> {
    match (wl, engine) {
        (M6TrainWorkload::WideSparseEfb, M6TrainEngine::ArborsumUnbundled) => Ok((false, 0.0)),
        (M6TrainWorkload::WideSparseEfb, M6TrainEngine::ArborsumEfbLossless) => Ok((true, 0.0)),
        (M6TrainWorkload::WideSparseEfb, M6TrainEngine::ArborsumEfbLossy) => Ok((true, 1e-4)),
        (
            M6TrainWorkload::DenseU4Lowcard
            | M6TrainWorkload::DenseRegression
            | M6TrainWorkload::MulticlassK4,
            M6TrainEngine::ArborsumAuto,
        ) => Ok((false, 0.0)),
        _ => Err(ArborError::InvalidConfig {
            field: "perf_worker",
            reason: format!(
                "engine '{}' is not an ArborSum engine for workload '{}'",
                engine.slug(),
                wl.slug()
            ),
        }),
    }
}

#[allow(clippy::too_many_arguments)]
fn build_train_boosting_config(
    wl: M6TrainWorkload,
    n_estimators: u32,
    num_leaves: u32,
    learning_rate: f64,
    n_train: usize,
    threads: usize,
    enable_efb: bool,
    conflict_rate: f64,
    seed: u64,
) -> BoostingConfig {
    BoostingConfig {
        objective: wl.objective(),
        n_estimators,
        learning_rate,
        binning: BinningConfig {
            max_bin: wl.max_bin(),
            min_data_in_bin: 1,
            subsample_for_bin: n_train.max(200_000),
            enable_efb,
            max_efb_conflict_rate: conflict_rate,
            sparse_threshold: 0.7,
        },
        growth: TreeGrowthConfig {
            policy: TreeGrowthPolicy::LeafWise {
                num_leaves,
                max_depth: None,
            },
            min_child_samples: 1,
            min_child_weight: 1.0,
            min_split_gain: 0.0,
        },
        regularization: RegularizationConfig {
            reg_lambda: 1.0,
            reg_alpha: 0.0,
            ..RegularizationConfig::default()
        },
        parallelism: ParallelismConfig {
            num_threads: Some(threads),
            mode: ParallelMode::Auto,
        },
        determinism: DeterminismConfig {
            seed,
            deterministic: true,
            deterministic_row_block_size: 4_096,
        },
        ..BoostingConfig::default()
    }
}

#[allow(clippy::too_many_arguments)]
fn run_arborsum_train_engine(
    wl: M6TrainWorkload,
    engine: M6TrainEngine,
    scale: M6Scale,
    effective_threads: usize,
    repeats: usize,
    n_estimators: u32,
    num_leaves: u32,
    learning_rate: f64,
    train_ds: &SyntheticDataset,
    test_ds: &SyntheticDataset,
    seed: u64,
    spin_iters: u32,
    pool_1t: &ThreadPool,
    pool_nt: &ThreadPool,
) -> Result<(M6TrainEngineMetrics, Vec<f64>)> {
    let (enable_efb, conflict_rate) = train_engine_efb_params(wl, engine)?;
    let cfg = build_train_boosting_config(
        wl,
        n_estimators,
        num_leaves,
        learning_rate,
        train_ds.n_rows,
        effective_threads,
        enable_efb,
        conflict_rate,
        seed,
    );
    let train_view = RowMajorView::try_new(&train_ds.features, train_ds.n_rows, train_ds.n_cols)?;
    let test_view = RowMajorView::try_new(&test_ds.features, test_ds.n_rows, test_ds.n_cols)?;
    let fit_opts = FitOptions::new().with_feature_kinds(&train_ds.feature_kinds);

    let mut quant_samples = Vec::with_capacity(repeats);
    let mut boost_samples = Vec::with_capacity(repeats);
    let mut pred_samples = Vec::with_capacity(repeats);
    let mut last_qds = None;
    let mut last_mappers = None;
    let mut last_model = None;
    let mut last_preds = Vec::new();
    let mut last_raw = Vec::new();

    for _ in 0..repeats {
        let t_q = Instant::now();
        let (qds, mappers) = QuantizedDataset::from_row_major_f32(
            train_view,
            &train_ds.feature_kinds,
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

        let mut preds = vec![0.0_f64; test_ds.n_rows * wl.num_outputs()];
        let t_p = Instant::now();
        model.predict_row_major_f32_into(test_view, &mut preds, pool_nt)?;
        pred_samples.push(t_p.elapsed().as_secs_f64() * 1000.0);

        let mut raw = vec![0.0_f64; test_ds.n_rows * wl.num_outputs()];
        model.predict_raw_row_major_f32_into(test_view, &mut raw, pool_nt)?;

        last_qds = Some(qds);
        last_mappers = Some(mappers);
        last_model = Some(model);
        last_preds = preds;
        last_raw = raw;
    }

    let (Some(qds), Some(mappers), Some(model)) = (last_qds, last_mappers, last_model) else {
        return Err(ArborError::InvalidData {
            context: "run_arborsum_train_engine",
            reason: "no benchmark repeat executed".to_string(),
        });
    };

    let dense_u4_columns = qds.columns().iter().filter(|c| c.is_dense_u4()).count();
    if matches!(wl, M6TrainWorkload::DenseU4Lowcard) && dense_u4_columns != train_ds.n_cols {
        return Err(ArborError::InvalidData {
            context: "run_arborsum_train_engine::dense_u4_lowcard",
            reason: format!(
                "expected all {} columns to use DenseU4, got {dense_u4_columns}",
                train_ds.n_cols
            ),
        });
    }

    // Strict `1T == NT` bit-exact determinism verification
    let check_trees = match scale {
        M6Scale::Smoke => n_estimators,
        M6Scale::Standard => n_estimators.min(6),
        M6Scale::Full => n_estimators.min(3),
    };
    let owned_alt_pool = if effective_threads == 1 {
        Some(ThreadPool::with_spin_iters(2, spin_iters)?)
    } else {
        None
    };
    let alt_pool = owned_alt_pool.as_ref().unwrap_or(pool_1t);
    let alt_cfg = build_train_boosting_config(
        wl,
        check_trees,
        num_leaves,
        learning_rate,
        train_ds.n_rows,
        alt_pool.num_threads(),
        enable_efb,
        conflict_rate,
        seed,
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
            context: "run_arborsum_train_engine::determinism",
            reason: format!(
                "{}/{}: quantization diverged between {effective_threads}T and {}T",
                wl.slug(),
                engine.slug(),
                alt_pool.num_threads(),
            ),
        });
    }
    let alt_model = GbdtBooster::new(alt_cfg)?.fit_quantized_with_pool(
        &qds_alt,
        &mappers_alt,
        &train_ds.targets,
        fit_opts,
        alt_pool,
    )?;
    let check_n = (check_trees as usize) * wl.num_outputs();
    if model.ensemble().base_scores() != alt_model.ensemble().base_scores()
        || model.ensemble().trees().get(..check_n) != Some(alt_model.ensemble().trees())
    {
        return Err(ArborError::InvalidData {
            context: "run_arborsum_train_engine::determinism",
            reason: format!(
                "{}/{}: ensemble diverged between {effective_threads}T and {}T",
                wl.slug(),
                engine.slug(),
                alt_pool.num_threads(),
            ),
        });
    }

    let quantize_ms = median_f64(&mut quant_samples)?;
    let boost_ms = median_f64(&mut boost_samples)?;
    let predict_ms = median_f64(&mut pred_samples)?;
    let eval = evaluate_train_predictions(wl, &test_ds.targets, &last_raw, &last_preds, pool_nt)?;

    Ok((
        M6TrainEngineMetrics {
            quantize_ms: Some(quantize_ms),
            boost_ms: Some(boost_ms),
            train_total_ms: quantize_ms + boost_ms,
            predict_ms,
            peak_rss_kb: read_self_peak_rss_kb(),
            eval,
            quantized_storage_bytes: Some(qds.storage_bytes()),
            num_bundles: Some(qds.num_bundles()),
            execution_groups: Some(qds.execution_groups().len()),
            dense_u4_columns: Some(dense_u4_columns),
            determinism_1t_vs_nt_verified: Some(true),
            xgb_phases: None,
            perf_stat: None,
        },
        last_preds,
    ))
}

#[allow(clippy::too_many_arguments)]
fn run_lightgbm_train_engine(
    lgb_bin: &Path,
    wl: M6TrainWorkload,
    effective_threads: usize,
    n_estimators: u32,
    num_leaves: u32,
    learning_rate: f64,
    train_ds: &SyntheticDataset,
    test_ds: &SyntheticDataset,
    train_csv: &Path,
    test_csv: &Path,
    wl_dir: &Path,
    seed: u64,
    pin_cpus: Option<&str>,
    perf_active: bool,
    pool_nt: &ThreadPool,
) -> Result<(M6TrainEngineMetrics, Vec<f64>)> {
    let model_path = wl_dir.join("lgb_col_model.txt");
    let pred_path = wl_dir.join("lgb_col_pred.txt");
    let lgb_seed = (seed & (i32::MAX as u64)) as i32;
    let bin_sample_cnt = train_ds.n_rows.max(200_000);
    let enable_bundle = matches!(wl, M6TrainWorkload::WideSparseEfb);

    let mut train_args = vec![
        "task=train".to_string(),
        "boosting_type=gbdt".to_string(),
        "device_type=cpu".to_string(),
        format!("data={}", train_csv.display()),
        "header=false".to_string(),
        "label_column=0".to_string(),
        "precise_float_parser=true".to_string(),
        format!(
            "objective={}",
            if matches!(wl, M6TrainWorkload::MulticlassK4) {
                "multiclass"
            } else {
                "regression"
            }
        ),
        format!("num_iterations={n_estimators}"),
        format!("learning_rate={learning_rate}"),
        format!("max_bin={}", wl.max_bin()),
        "min_data_in_bin=1".to_string(),
        format!("bin_construct_sample_cnt={bin_sample_cnt}"),
        format!("enable_bundle={enable_bundle}"),
        format!("num_leaves={num_leaves}"),
        "max_depth=-1".to_string(),
        "min_data_in_leaf=1".to_string(),
        "min_sum_hessian_in_leaf=1.0".to_string(),
        "lambda_l2=1.0".to_string(),
        "lambda_l1=0.0".to_string(),
        "min_gain_to_split=0.0".to_string(),
        "force_col_wise=true".to_string(),
        "deterministic=true".to_string(),
        format!("seed={lgb_seed}"),
        format!("num_threads={effective_threads}"),
        format!("output_model={}", model_path.display()),
        "verbosity=0".to_string(),
    ];
    if matches!(wl, M6TrainWorkload::MulticlassK4) {
        train_args.push("num_class=4".to_string());
    }

    let train_opts = CommandRunOptions {
        pin_cpus: pin_cpus.map(str::to_string),
        perf_stat: perf_active,
        measure_rss_via_time: true,
        scratch_dir: Some(wl_dir.to_path_buf()),
    };
    let train_out = run_monitored_command(lgb_bin, &train_args, &train_opts)?;
    if !train_out.status.success() {
        return Err(ArborError::Io {
            context: "run_lightgbm_train_engine::train",
            message: format!(
                "lightgbm ({}) train exited with {}:\nstdout: {}\nstderr: {}",
                wl.slug(),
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
        pin_cpus: pin_cpus.map(str::to_string),
        perf_stat: false,
        measure_rss_via_time: false,
        scratch_dir: Some(wl_dir.to_path_buf()),
    };
    let pred_out = run_monitored_command(lgb_bin, &pred_args, &pred_opts)?;
    if !pred_out.status.success() {
        return Err(ArborError::Io {
            context: "run_lightgbm_train_engine::predict",
            message: format!(
                "lightgbm ({}) predict exited with {}:\nstdout: {}\nstderr: {}",
                wl.slug(),
                pred_out.status,
                truncate_diagnostic(&pred_out.stdout),
                truncate_diagnostic(&pred_out.stderr),
            ),
        });
    }

    let preds = read_predictions_file(&pred_path, test_ds.n_rows, wl.num_outputs(), true)?;
    let eval = evaluate_oracle_train_predictions(wl, &test_ds.targets, &preds, pool_nt)?;

    Ok((
        M6TrainEngineMetrics {
            quantize_ms: None,
            boost_ms: None,
            train_total_ms: train_out.wall_ms,
            predict_ms: pred_out.wall_ms,
            peak_rss_kb: train_out.peak_rss_kb,
            eval,
            quantized_storage_bytes: None,
            num_bundles: None,
            execution_groups: None,
            dense_u4_columns: None,
            determinism_1t_vs_nt_verified: None,
            xgb_phases: None,
            perf_stat: train_out.perf,
        },
        preds,
    ))
}

#[allow(clippy::too_many_arguments)]
fn run_xgboost_train_engine(
    xgb_bin: &Path,
    wl: M6TrainWorkload,
    effective_threads: usize,
    n_estimators: u32,
    num_leaves: u32,
    learning_rate: f64,
    test_ds: &SyntheticDataset,
    train_csv: &Path,
    test_csv: &Path,
    wl_dir: &Path,
    seed: u64,
    pin_cpus: Option<&str>,
    perf_active: bool,
    pool_nt: &ThreadPool,
) -> Result<(M6TrainEngineMetrics, Vec<f64>)> {
    let pred_path = wl_dir.join("xgb_lossguide_pred.txt");
    let metrics_path = wl_dir.join("xgb_lossguide_metrics.json");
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
        if matches!(wl, M6TrainWorkload::MulticlassK4) {
            "multi:softprob".to_string()
        } else {
            "reg:squarederror".to_string()
        },
        "--n-estimators".to_string(),
        n_estimators.to_string(),
        "--learning-rate".to_string(),
        learning_rate.to_string(),
        "--max-bin".to_string(),
        wl.max_bin().to_string(),
        "--grow-policy".to_string(),
        "lossguide".to_string(),
        "--max-leaves".to_string(),
        num_leaves.to_string(),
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
        effective_threads.to_string(),
        "--seed".to_string(),
        (seed & (i64::MAX as u64)).to_string(),
        "--raw-margin".to_string(),
        "0".to_string(),
    ];
    if matches!(wl, M6TrainWorkload::MulticlassK4) {
        args.push("--num-class".to_string());
        args.push("4".to_string());
    }

    let opts = CommandRunOptions {
        pin_cpus: pin_cpus.map(str::to_string),
        perf_stat: perf_active,
        measure_rss_via_time: false,
        scratch_dir: Some(wl_dir.to_path_buf()),
    };
    let out = run_monitored_command(xgb_bin, &args, &opts)?;
    if !out.status.success() {
        return Err(ArborError::Io {
            context: "run_xgboost_train_engine",
            message: format!(
                "xgb_oracle ({}) exited with {}:\nstdout: {}\nstderr: {}",
                wl.slug(),
                out.status,
                truncate_diagnostic(&out.stdout),
                truncate_diagnostic(&out.stderr),
            ),
        });
    }

    let preds = read_predictions_file(&pred_path, test_ds.n_rows, wl.num_outputs(), true)?;
    let metrics_text = std::fs::read_to_string(&metrics_path).map_err(|err| ArborError::Io {
        context: "run_xgboost_train_engine::metrics_json",
        message: format!("failed reading '{}': {err}", metrics_path.display()),
    })?;
    let phases: XgbPhaseMetrics =
        serde_json::from_str(&metrics_text).map_err(|err| ArborError::InvalidData {
            context: "run_xgboost_train_engine::metrics_json",
            reason: format!("malformed xgb_oracle metrics JSON: {err}"),
        })?;
    let peak_rss_kb = u64::try_from(phases.peak_rss_kb).ok();
    let eval = evaluate_oracle_train_predictions(wl, &test_ds.targets, &preds, pool_nt)?;

    Ok((
        M6TrainEngineMetrics {
            quantize_ms: None,
            boost_ms: None,
            train_total_ms: phases.train_wall_ms,
            predict_ms: phases.predict_wall_ms,
            peak_rss_kb,
            eval,
            quantized_storage_bytes: None,
            num_bundles: None,
            execution_groups: None,
            dense_u4_columns: None,
            determinism_1t_vs_nt_verified: None,
            xgb_phases: Some(phases),
            perf_stat: out.perf,
        },
        preds,
    ))
}

fn run_train_perf_worker_target(
    wl_slug: &str,
    eng_slug: &str,
    config: &M6BenchConfig,
    scale: M6Scale,
    pool_nt: &ThreadPool,
) -> Result<()> {
    let wl = M6TrainWorkload::from_slug(wl_slug)?;
    let engine = match eng_slug {
        "arborsum-auto" => M6TrainEngine::ArborsumAuto,
        "arborsum-unbundled" => M6TrainEngine::ArborsumUnbundled,
        "arborsum-efb-lossless" => M6TrainEngine::ArborsumEfbLossless,
        "arborsum-efb-lossy" => M6TrainEngine::ArborsumEfbLossy,
        other => {
            return Err(ArborError::InvalidConfig {
                field: "perf_worker",
                reason: format!("unknown ArborSum training engine '{other}'"),
            });
        }
    };
    let (enable_efb, conflict_rate) = train_engine_efb_params(wl, engine)?;
    let (_, _, n_estimators, num_leaves, learning_rate) = wl.dims(scale);
    let (train_ds, test_ds) =
        generate_training_sprint_dataset(wl, scale, config.seed, config.train_fraction)?;
    let cfg = build_train_boosting_config(
        wl,
        n_estimators,
        num_leaves,
        learning_rate,
        train_ds.n_rows,
        pool_nt.num_threads(),
        enable_efb,
        conflict_rate,
        config.seed,
    );
    let train_view = RowMajorView::try_new(&train_ds.features, train_ds.n_rows, train_ds.n_cols)?;
    let test_view = RowMajorView::try_new(&test_ds.features, test_ds.n_rows, test_ds.n_cols)?;
    let (qds, mappers) = QuantizedDataset::from_row_major_f32(
        train_view,
        &train_ds.feature_kinds,
        &cfg.binning,
        &cfg.determinism,
        pool_nt,
    )?;
    let model = GbdtBooster::new(cfg)?.fit_quantized_with_pool(
        &qds,
        &mappers,
        &train_ds.targets,
        FitOptions::new().with_feature_kinds(&train_ds.feature_kinds),
        pool_nt,
    )?;
    let mut preds = vec![0.0_f64; test_ds.n_rows * wl.num_outputs()];
    model.predict_row_major_f32_into(test_view, &mut preds, pool_nt)?;
    black_box(preds[0]);
    Ok(())
}

fn evaluate_train_predictions(
    wl: M6TrainWorkload,
    targets: &[f32],
    raw_preds: &[f64],
    preds: &[f64],
    pool: &ThreadPool,
) -> Result<M6TrainEvalMetric> {
    match wl {
        M6TrainWorkload::MulticlassK4 => {
            let eval = EvalTargets::new(targets);
            let loss = MulticlassLogLoss::new(4)?.evaluate(raw_preds, &eval, pool)?;
            let acc = multiclass_accuracy_from_probs(targets, preds, 4)?;
            Ok(M6TrainEvalMetric {
                primary_name: "multi_logloss".to_string(),
                primary_value: loss,
                secondary_name: "accuracy".to_string(),
                secondary_value: acc,
            })
        }
        _ => {
            let reg = eval_regression_metrics(targets, preds)?;
            Ok(M6TrainEvalMetric {
                primary_name: "rmse".to_string(),
                primary_value: reg.rmse,
                secondary_name: "r2".to_string(),
                secondary_value: reg.r2,
            })
        }
    }
}

fn evaluate_oracle_train_predictions(
    wl: M6TrainWorkload,
    targets: &[f32],
    preds: &[f64],
    pool: &ThreadPool,
) -> Result<M6TrainEvalMetric> {
    match wl {
        M6TrainWorkload::MulticlassK4 => {
            let log_p: Vec<f64> = preds.iter().map(|&p| p.clamp(1e-15, 1.0).ln()).collect();
            evaluate_train_predictions(wl, targets, &log_p, preds, pool)
        }
        _ => evaluate_train_predictions(wl, targets, preds, preds, pool),
    }
}

// ============================================================================
// Perf Stat Subprocess Helper
// ============================================================================

fn collect_m6_perf_stat(
    config: &M6BenchConfig,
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
        "bench-m6".to_string(),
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
            context: "collect_m6_perf_stat",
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
// Deterministic Synthetic Dataset Generators (Matching M4/M5)
// ============================================================================

fn generate_dense_u4_lowcard_dataset(
    n_rows: usize,
    n_cols: usize,
    seed: u64,
) -> Result<SyntheticDataset> {
    let mut rng = Xoshiro256PlusPlus::from_seed(seed);
    let mut features = vec![0.0_f32; n_rows * n_cols];
    let mut targets = vec![0.0_f32; n_rows];

    let mut weights = Vec::with_capacity(n_cols);
    for c in 0..n_cols {
        let h = SplitMix64::new(seed ^ ((c as u64 + 1) * 0x9E37_79B9)).next_u64();
        let w = ((h >> 11) as f64 / ((1u64 << 53) as f64) - 0.5) * 1.4;
        weights.push(w);
    }

    for (row, target_slot) in targets.iter_mut().enumerate() {
        let base = row * n_cols;
        let mut y = 0.0_f64;
        let mut x0 = 0.0_f64;
        let mut x1 = 0.0_f64;
        let mut x2 = 0.0_f64;

        for (col, &w) in weights.iter().enumerate() {
            let val_u16 = if row < 16 {
                row as u16
            } else {
                let u = rng.next_u64();
                if (u % 100) < 35 {
                    if (col & 1) == 1 { 7u16 } else { 0u16 }
                } else {
                    ((u >> 8) & 15) as u16
                }
            };
            let v = f64::from(val_u16);
            features[base + col] = if (col & 1) == 1 {
                f32::from(val_u16) - 7.0
            } else {
                f32::from(val_u16)
            };
            let centered = (v - 7.5) / 7.5;
            y += w * centered;
            if col == 0 {
                x0 = centered;
            } else if col == 1 {
                x1 = centered;
            } else if col == 2 {
                x2 = centered;
            }
        }
        y += 1.25 * x0 * x1 - 0.85 * (x2 * x2) + if x0 > 0.1 && x1 < -0.1 { 0.9 } else { -0.3 };
        let noise = ((rng.next_u64() >> 11) as f64 / ((1u64 << 53) as f64) - 0.5) * 0.4;
        *target_slot = (y + noise) as f32;
    }

    Ok(SyntheticDataset {
        name: "dense-u4-lowcard",
        kind: WorkloadKind::DenseRegression,
        n_rows,
        n_cols,
        feature_kinds: vec![FeatureKind::Numerical; n_cols],
        features,
        targets,
        weights: None,
    })
}

fn generate_multiclass_k4_dataset(
    n_rows: usize,
    n_cols: usize,
    seed: u64,
) -> Result<SyntheticDataset> {
    let mut rng = Xoshiro256PlusPlus::from_seed(seed);
    let mut features = vec![0.0_f32; n_rows * n_cols];
    let mut targets = vec![0.0_f32; n_rows];

    for (row, target_slot) in targets.iter_mut().enumerate() {
        let base = row * n_cols;
        let mut x = [0.0_f64; 6];
        for c in 0..n_cols {
            let v = ((rng.next_f64() * 2.0 - 1.0) * 2.2) as f32;
            features[base + c] = v;
            if c < x.len() {
                x[c] = f64::from(v);
            }
        }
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
        *target_slot = chosen as f32;
    }

    Ok(SyntheticDataset {
        name: "multiclass-k4",
        kind: WorkloadKind::DenseRegression,
        n_rows,
        n_cols,
        feature_kinds: vec![FeatureKind::Numerical; n_cols],
        features,
        targets,
        weights: None,
    })
}

fn sample_poisson_knuth(lambda: f64, rng: &mut Xoshiro256PlusPlus) -> u32 {
    let l = (-lambda.clamp(1e-6, 20.0)).exp();
    let mut k = 0u32;
    let mut p = 1.0_f64;
    loop {
        k = k.saturating_add(1);
        let u = rng.next_f64().clamp(1e-15, 1.0);
        p *= u;
        if p <= l || k >= 64 {
            return k.saturating_sub(1);
        }
    }
}

// ============================================================================
// Utility & Exactness Helpers
// ============================================================================

/// Writes headerless CSV formatting `f64` feature cells via exact shortest Ryū `Display`,
/// guaranteeing `0`-ULP identical values across C++ LightGBM `strtod`, `xgb_oracle` `strtof`,
/// and Rust `RowMajorView<f32>`/`RowMajorView<f64>`.
fn write_exact_f64_csv_file(
    targets: &[f32],
    features_f64: &[f64],
    n_rows: usize,
    n_cols: usize,
    path: &Path,
) -> Result<u64> {
    let file = File::create(path).map_err(|err| ArborError::Io {
        context: "write_exact_f64_csv_file",
        message: format!("failed to create '{}': {err}", path.display()),
    })?;
    let mut writer = BufWriter::with_capacity(CSV_WRITE_BUF_BYTES, file);
    let mut line = String::with_capacity(n_cols.saturating_mul(24).max(64));
    let mut written = 0u64;

    for (row, &y) in targets.iter().enumerate().take(n_rows) {
        line.clear();
        if !y.is_finite() {
            return Err(ArborError::InvalidFloat {
                context: "write_exact_f64_csv_file::targets",
                index: row,
                value: f64::from(y),
            });
        }
        if y == 0.0 {
            line.push('0');
        } else {
            let _ = write!(line, "{y}");
        }
        let base = row * n_cols;
        for col in 0..n_cols {
            line.push(',');
            let v = features_f64[base + col];
            if v.is_nan() {
                line.push_str("NaN");
            } else if v.is_infinite() {
                return Err(ArborError::InvalidFloat {
                    context: "write_exact_f64_csv_file::features",
                    index: base + col,
                    value: v,
                });
            } else if v == 0.0 {
                line.push('0');
            } else {
                let _ = write!(line, "{v}");
            }
        }
        line.push('\n');
        let bytes = line.as_bytes();
        writer.write_all(bytes).map_err(|err| ArborError::Io {
            context: "write_exact_f64_csv_file",
            message: format!("failed writing row {row}: {err}"),
        })?;
        written = written.saturating_add(bytes.len() as u64);
    }
    writer.flush().map_err(|err| ArborError::Io {
        context: "write_exact_f64_csv_file",
        message: format!("failed flushing '{}': {err}", path.display()),
    })?;
    Ok(written)
}

fn time_repeated_op<T, F>(repeats: usize, mut op: F) -> Result<(T, f64)>
where
    F: FnMut() -> Result<T>,
{
    let mut times_ms = Vec::with_capacity(repeats);
    let mut last = None;
    for _ in 0..repeats {
        let t0 = Instant::now();
        let val = op()?;
        let dt = t0.elapsed().as_secs_f64() * 1000.0;
        times_ms.push(dt);
        last = Some(val);
    }
    let val = last.ok_or_else(|| ArborError::InvalidData {
        context: "time_repeated_op",
        reason: "repeats must be >= 1".to_string(),
    })?;
    Ok((val, median_f64(&mut times_ms)?))
}

fn median_f64(samples: &mut [f64]) -> Result<f64> {
    if samples.is_empty() {
        return Err(ArborError::InvalidData {
            context: "median_f64",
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

fn is_bit_exact_f64(a: &[f64], b: &[f64]) -> bool {
    a.len() == b.len()
        && a.iter()
            .zip(b.iter())
            .all(|(&x, &y)| x.to_bits() == y.to_bits())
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
                    "0-ULP mismatch at index {idx}: lhs={a:?} (0x{:016x}) vs rhs={b:?} (0x{:016x})",
                    a.to_bits(),
                    b.to_bits()
                ),
            });
        }
    }
    Ok(())
}

fn assert_hist_bit_exact(
    bench: &str,
    variant: &str,
    ref_hist: &[HistBin],
    ref_counts: &[u32],
    got_hist: &[HistBin],
    got_counts: &[u32],
) -> Result<()> {
    if ref_hist.len() != got_hist.len() || ref_counts.len() != got_counts.len() {
        return Err(ArborError::InvalidData {
            context: "m6::assert_hist_bit_exact",
            reason: format!("{bench}/{variant}: histogram length mismatch"),
        });
    }
    for (idx, ((rh, rc), (gh, gc))) in ref_hist
        .iter()
        .zip(ref_counts.iter())
        .zip(got_hist.iter().zip(got_counts.iter()))
        .enumerate()
    {
        if rc != gc
            || rh.sum_grad.to_bits() != gh.sum_grad.to_bits()
            || rh.sum_hess.to_bits() != gh.sum_hess.to_bits()
        {
            return Err(ArborError::InvalidData {
                context: "m6::assert_hist_bit_exact",
                reason: format!(
                    "{bench}/{variant} bin {idx}: ref=({:?},{:?},{rc}) vs got=({:?},{:?},{gc})",
                    rh.sum_grad, rh.sum_hess, gh.sum_grad, gh.sum_hess
                ),
            });
        }
    }
    Ok(())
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
            reason: "empty targets".to_string(),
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
                    context: "multiclass_accuracy_from_probs",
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
    Ok(correct as f64 / targets.len() as f64)
}

fn join_usize_csv(vals: &[usize]) -> String {
    let mut out = String::new();
    for (idx, &v) in vals.iter().enumerate() {
        if idx > 0 {
            out.push(',');
        }
        let _ = write!(out, "{v}");
    }
    out
}

fn truncate_diagnostic(s: &str) -> String {
    const LIMIT: usize = 600;
    let trimmed = s.trim();
    if trimmed.len() <= LIMIT {
        trimmed.to_string()
    } else {
        let mut end = LIMIT;
        while !trimmed.is_char_boundary(end) {
            end -= 1;
        }
        format!("{}... (truncated)", &trimmed[..end])
    }
}

struct M6WorkDirHandle {
    path: PathBuf,
    cleanup_on_drop: bool,
}

impl M6WorkDirHandle {
    fn prepare(explicit: Option<&Path>) -> Result<Self> {
        if let Some(dir) = explicit {
            std::fs::create_dir_all(dir).map_err(|err| ArborError::Io {
                context: "M6WorkDirHandle::prepare",
                message: format!("failed creating '{}': {err}", dir.display()),
            })?;
            return Ok(Self {
                path: dir.to_path_buf(),
                cleanup_on_drop: false,
            });
        }
        let pid = std::process::id();
        let nonce = M6_WORKDIR_NONCE.fetch_add(1, Ordering::Relaxed);
        let dir = std::env::temp_dir().join(format!("arborsum_m6_{pid}_{nonce}"));
        std::fs::create_dir_all(&dir).map_err(|err| ArborError::Io {
            context: "M6WorkDirHandle::prepare",
            message: format!("failed creating '{}': {err}", dir.display()),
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

impl Drop for M6WorkDirHandle {
    fn drop(&mut self) {
        if self.cleanup_on_drop {
            let _ = std::fs::remove_dir_all(&self.path);
        }
    }
}

// ============================================================================
// GitHub-Flavored Markdown Report Renderer
// ============================================================================

/// Renders an [`M6BenchReport`] as a deterministic GitHub-Flavored Markdown report.
pub fn render_m6_bench_markdown(report: &M6BenchReport) -> String {
    let mut out = String::new();
    let _ = writeln!(
        out,
        "# ArborSum M6 Serialization, Interop & CPU Performance Sprint Report\n"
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
        "- **Repeats:** {} | **Seed:** `{}` | **Pin CPUs:** `{}`",
        report.effective_repeats,
        report.seed,
        report.pin_cpus.as_deref().unwrap_or("none")
    );
    let _ = writeln!(
        out,
        "- **Oracles:** LightGBM={}, XGBoost={}\n",
        if report.lightgbm_binary.is_some() {
            "available"
        } else {
            "not found"
        },
        if report.xgboost_binary.is_some() {
            "available"
        } else {
            "not found"
        }
    );

    if !report.interop_parity.is_empty() {
        let _ = writeln!(
            out,
            "## Suite 1: Native Codecs & Live Bidirectional C++ Interop (`interop-parity`)\n"
        );
        let _ = writeln!(
            out,
            "### Native & Self-Round-Trip Codecs\n\
             | Task | Codec | Size (B) | Save (ms) | Load (ms) | Save (MB/s) | Load (MB/s) | Max Abs Diff | 0-ULP | f64 RT Diff |\n\
             | :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: | :---: | ---: |"
        );
        for task in &report.interop_parity {
            for c in &task.native_codecs {
                let rt = c
                    .f64_roundtrip_max_abs_diff
                    .map_or_else(|| "—".to_string(), |d| format!("{d:.3e}"));
                let _ = writeln!(
                    out,
                    "| `{}` | `{}` | {} | {:.3} | {:.3} | {:.1} | {:.1} | {:.3e} | {} | {} |",
                    task.task_id,
                    c.codec,
                    c.encoded_bytes,
                    c.save_ms,
                    c.load_ms,
                    c.save_mb_per_sec,
                    c.load_mb_per_sec,
                    c.max_abs_diff,
                    if c.zero_ulp_verified { "yes" } else { "no" },
                    rt
                );
            }
        }

        let _ = writeln!(
            out,
            "\n### Live C++ Bidirectional Interop (LightGBM `<= 1e-12`, XGBoost `<= 1e-5` f32 / `<= 1e-12` f64 RT)\n\
             | Task | Direction | Status | Model (B) | Max Abs Diff | Gate | f64 RT Diff | Oracle Pred (ms) | ArborSum Pred (ms) |\n\
             | :--- | :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: |"
        );
        for task in &report.interop_parity {
            for entry in &task.live_interop {
                match &entry.outcome {
                    M6LiveInteropStatus::Completed(m) => {
                        let rt = m
                            .f64_roundtrip_max_abs_diff
                            .map_or_else(|| "—".to_string(), |d| format!("{d:.3e}"));
                        let _ = writeln!(
                            out,
                            "| `{}` | `{}` | PASS | {} | {:.3e} | <= {:.0e} | {} | {:.3} | {:.3} |",
                            task.task_id,
                            entry.direction,
                            m.model_bytes,
                            m.parity.max_abs_diff,
                            m.tolerance_gate,
                            rt,
                            m.oracle_predict_ms,
                            m.arborsum_predict_ms
                        );
                    }
                    M6LiveInteropStatus::Skipped { reason } => {
                        let _ = writeln!(
                            out,
                            "| `{}` | `{}` | skipped ({}) | — | — | — | — | — | — |",
                            task.task_id, entry.direction, reason
                        );
                    }
                }
            }
        }
        out.push('\n');
    }

    if !report.inference_sprint.is_empty() {
        let _ = writeln!(
            out,
            "## Suite 2: Safe Branchless & Array-Layout CPU Inference (`inference-sprint`)\n"
        );
        let _ = writeln!(
            out,
            "| Scenario | Path | Layout | Type | Trees | MaxD | Rows | Single (ns/r) | 1T (ns/r) | 1T (Mrows/s) | NT (ns/r) | NT (Mrows/s) | Scaling | 0-ULP | IPC |\n\
             | :--- | :--- | :--- | :---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | :---: | ---: |"
        );
        for e in &report.inference_sprint {
            let ipc = e
                .perf_stat
                .as_ref()
                .and_then(|p| p.derived.ipc)
                .map_or_else(|| "—".to_string(), |v| format!("{v:.2}"));
            let _ = writeln!(
                out,
                "| `{}` | {} | `{}` | `{}` | {} | {} | {} | {:.1} | {:.1} | {:.2} | {:.1} | {:.2} | {:.2}x | {} | {} |",
                e.scenario,
                e.fast_path,
                e.layout,
                e.dtype,
                e.num_trees,
                e.max_tree_depth,
                e.n_rows,
                e.single_ns_per_row,
                e.batch_1t_ns_per_row,
                e.batch_1t_mrows_per_sec,
                e.batch_nt_ns_per_row,
                e.batch_nt_mrows_per_sec,
                e.scaling_speedup,
                if e.zero_ulp_verified { "yes" } else { "no" },
                ipc
            );
        }
        out.push('\n');
    }

    if let Some(s3) = &report.training_sprint {
        let _ = writeln!(
            out,
            "## Suite 3: Hardware-Counter Training Sprint (`training-sprint`)\n"
        );
        let _ = writeln!(
            out,
            "### Suite 3A: Hotspot Micro-Kernels (`0`-ULP Scalar vs AVX2)\n\
             | Benchmark | Variant | Elements | Median (us) | Bandwidth (GB/s) | Speedup vs Scalar | 0-ULP | IPC |\n\
             | :--- | :--- | ---: | ---: | ---: | ---: | :---: | ---: |"
        );
        for k in &s3.micro_kernels {
            let ipc = k
                .perf_stat
                .as_ref()
                .and_then(|p| p.derived.ipc)
                .map_or_else(|| "—".to_string(), |v| format!("{v:.2}"));
            let _ = writeln!(
                out,
                "| `{}` | `{}` | {} | {:.2} | {:.2} | {:.2}x | {} | {} |",
                k.benchmark,
                k.variant,
                k.elements,
                k.median_us,
                k.gb_per_sec,
                k.speedup_vs_scalar,
                if k.zero_ulp_verified { "yes" } else { "no" },
                ipc
            );
        }

        let _ = writeln!(
            out,
            "\n### Suite 3B: End-to-End Hotspot Workloads vs LightGBM & XGBoost\n\
             | Workload | Engine | Quant (ms) | Boost (ms) | Total (ms) | Pred (ms) | Metric | Storage (KiB) | Bundles | 1T==NT | IPC |\n\
             | :--- | :--- | ---: | ---: | ---: | ---: | :--- | ---: | ---: | :---: | ---: |"
        );
        for wl in &s3.workloads {
            for r in &wl.runs {
                match &r.outcome {
                    M6TrainRunStatus::Completed(m) => {
                        let q = m
                            .quantize_ms
                            .map_or_else(|| "—".to_string(), |v| format!("{v:.2}"));
                        let b = m
                            .boost_ms
                            .map_or_else(|| "—".to_string(), |v| format!("{v:.2}"));
                        let stor = m.quantized_storage_bytes.map_or_else(
                            || "—".to_string(),
                            |v| format!("{:.1}", v as f64 / 1024.0),
                        );
                        let bundles = m
                            .num_bundles
                            .map_or_else(|| "—".to_string(), |v| v.to_string());
                        let det = m
                            .determinism_1t_vs_nt_verified
                            .map_or("—", |ok| if ok { "yes" } else { "no" });
                        let ipc = m
                            .perf_stat
                            .as_ref()
                            .and_then(|p| p.derived.ipc)
                            .map_or_else(|| "—".to_string(), |v| format!("{v:.2}"));
                        let _ = writeln!(
                            out,
                            "| `{}` | `{}` | {} | {} | {:.2} | {:.2} | {}={:.4} ({}={:.4}) | {} | {} | {} | {} |",
                            wl.workload,
                            r.engine.slug(),
                            q,
                            b,
                            m.train_total_ms,
                            m.predict_ms,
                            m.eval.primary_name,
                            m.eval.primary_value,
                            m.eval.secondary_name,
                            m.eval.secondary_value,
                            stor,
                            bundles,
                            det,
                            ipc
                        );
                    }
                    M6TrainRunStatus::Skipped { reason } => {
                        let _ = writeln!(
                            out,
                            "| `{}` | `{}` | skipped ({}) | — | — | — | — | — | — | — | — |",
                            wl.workload,
                            r.engine.slug(),
                            reason
                        );
                    }
                }
            }
        }
    }

    out
}
