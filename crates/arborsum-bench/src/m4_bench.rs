//! Milestone M4 compression kernels, `RowMajorMultiValBin` mode-switching crossover,
//! Exclusive Feature Bundling (EFB), and C++ differential oracle benchmarks.
//!
//! `m4_bench` is implemented entirely in safe Rust (`#![forbid(unsafe_code)]`) with zero
//! non-test `.unwrap()`/`.expect()` calls and exposes three reproducible benchmark suites
//! via `arborsum-bench bench-m4`:
//!
//! 1. **Compression Kernels & `DataPartition` Tuning (`compression-kernels`)**:
//!    - Storage footprint verification for [`FeatureColumn::DenseU4`] (`0.50 B/row` vs `1.00 B/row`
//!      [`FeatureColumn::DenseU8`] with `most_freq_bin > 0`) and [`FeatureColumn::DenseU16`]
//!      (`2.00 B/row` vs `5.40–6.00 B/row` [`FeatureColumn::SparseU16`]).
//!    - `0`-ULP bitwise [`KernelBackend::Scalar`] vs [`KernelBackend::Avx2`] histogram kernels
//!      across `DenseU4` (contiguous `1M`, indexed `250k` & `32k`, vs `DenseU8`) and `DenseU16`
//!      (`384` bins L1d 4-buffer regime & `2,048` bins 1-buffer prefetched regime).
//!    - [`DataPartition`] `DenseU4` (`vpshufb`), `DenseU8` `32k` leaf (`65,536`-row L2-resident
//!      serial threshold), moderate-sparse `95%` outer-nonzero run-copy, and ultra-sparse `99.9%`
//!      serial bypass benchmarks with exact ordered index verification (`1T == NT`).
//!    - `WideSparseEfb` EFB bundling (`enable_efb = true` vs `false`): bundle count, storage
//!      footprint, standalone bundling latency, boosting speedup, and lossless
//!      (`max_efb_conflict_rate = 0.0`) `0`-ULP training & prediction parity.
//! 2. **Col-Wise vs Row-Wise Cost-Model Switching (`mode-switching`)**:
//!    - Feature-count crossover sweep (`F in {4, 8, 16, 32, 64, 128}` full, `{4, 8, 16, 32, 64}`
//!      standard, `{4, 16, 64}` smoke) across [`ParallelMode::ForceColWise`],
//!      [`ParallelMode::ForceRowWise`], and [`ParallelMode::Auto`], verifying `0`-ULP
//!      `1T == NT` bit identity within each mode (plus `Auto == active family` and tight
//!      cross-mode `ColWise` vs `RowWise` numerical parity) under `deterministic = true`
//!      and `0 B` [`arborsum_core::RowMajorMultiValBin`] allocation above the 256 KiB L1-dTLB
//!      and wave-utilization thresholds.
//!    - `WideSparseEfb` verification that [`ParallelMode::Auto`] selects `ColWise` (`0 B`
//!      `RowMajorMultiValBin`) while quantifying EFB `on` vs `off` boosting speedup.
//! 3. **Flagship M4 C++ Differential Oracle Parity (`oracle-parity`)**:
//!    - Apples-to-apples wall time, storage footprint, peak RSS, held-out RMSE, and pairwise
//!      [`ParityMetrics`] against native C++ LightGBM (`lightgbm-col`, `lightgbm-row`,
//!      `lightgbm-col-nobundle`) and XGBoost (`xgboost-lossguide`) on:
//!      - `dense-u4-lowcard` (low-cardinality `<= 16` bins with `most_freq_bin > 0` on half the columns)
//!      - `wide-sparse-efb` (`WideSparseEfb` comparing Unbundled, Lossless EFB, Lossy EFB, LightGBM EFB on/off, XGBoost)
//!      - `low-feat-high-row` (`8`-feature dense regression highlighting `RowMajorMultiValBin` + `Auto`)

#![forbid(unsafe_code)]

use std::collections::BTreeMap;
use std::ffi::OsStr;
use std::fmt::Write as _;
use std::hint::black_box;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicU64, Ordering};
use std::time::Instant;

use arborsum::gbdt::GbdtWorkspace;
use arborsum::{
    BoostingConfig, FitOptions, GbdtBooster, GbdtModel, ObjectiveSpec, RowMajorView,
    TreeGrowthConfig, TreeGrowthPolicy,
};
use arborsum_core::config::MAX_LEAF_WISE_LEAVES;
use arborsum_core::{
    AlignedVec, ArborError, BinningConfig, CpuTopology, DEFAULT_SPIN_ITERS, DataPartition,
    DeterminismConfig, DoubleIndexBuf, EfbSpec, FeatureColumn, FeatureKind, GradHess, HistBin,
    KernelBackend, NodeRange, OrderedGradBuf, ParallelMode, ParallelismConfig, PartitionBackend,
    PartitionColumn, QuantizedDataset, RegularizationConfig, Result, SplitDecision, SplitKind,
    SplitMix64, SyntheticDataset, SyntheticSpec, ThreadPool, WorkloadKind, WorkloadScale,
    Xoshiro256PlusPlus, build_efb_bundles, build_histogram_dense_u4_contiguous,
    build_histogram_dense_u4_indexed, build_histogram_dense_u8_contiguous,
    build_histogram_dense_u8_indexed, build_histogram_dense_u16_contiguous,
    build_histogram_dense_u16_indexed, gather_ordered_grads, is_avx2_available,
};
use serde::{Deserialize, Serialize};

use crate::csv_io::{read_predictions_file, write_dataset_csv_file};
use crate::env_manifest::{RunEnvironment, append_environment_markdown};
use crate::m1_bench::{LatencyStats, TopologySummary, compute_latency_stats_from_durations};
use crate::oracle::{
    DEFAULT_LIGHTGBM_EXE, DEFAULT_XGBOOST_EXE, ENV_LIGHTGBM_BIN, ENV_XGBOOST_BIN, GroundTruthEval,
    ResolvedBinary, XgbPhaseMetrics, resolve_oracle_binary_with,
};
use crate::parity::{
    ParityMetrics, assert_f64_slice_bit_exact, compute_parity, eval_regression_metrics, median_f64,
    split_train_row_count,
};
use crate::perf::{
    CommandRunOptions, PerfAvailability, PerfStatSummary, probe_perf_availability,
    read_self_peak_rss_kb, run_monitored_command, validate_cpu_list,
};

/// Deterministic master seed for Milestone M4 compression and partitioning micro-kernels.
const M4_MICRO_SEED: u64 = 0xA4B0_5404_C0DE_4004;

/// 64-entry L1 dTLB working-set ceiling matching `arborsum-gbdt` (`256 KiB`).
const ROW_WISE_MAX_HIST_BYTES: usize = 262_144;
/// L1d cache working-set ceiling (`48 KiB`) matching `arborsum-gbdt` (`ROW_WISE_L1D_HIST_BYTES`).
const ROW_WISE_L1D_HIST_BYTES: usize = 49_152;
/// Auto-mode active execution group threshold matching `arborsum-gbdt`.
const ROW_WISE_MAX_AUTO_GROUPS: usize = 24;
/// Auto-mode minimum row count matching `arborsum-gbdt`.
const ROW_WISE_AUTO_MIN_ROWS: usize = 4_096;

const FNV1A_OFFSET: u64 = 0xcbf2_9ce4_8422_2325;
const FNV1A_PRIME: u64 = 0x0000_0100_0000_01b3;

static M4_WORKDIR_NONCE: AtomicU64 = AtomicU64::new(0);

/// Benchmark suite selector for `arborsum-bench bench-m4`.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "kebab-case")]
pub enum M4Suite {
    /// Run all three Milestone M4 suites (`compression-kernels`, `mode-switching`, `oracle-parity`).
    #[default]
    All,
    /// Run only Suite 1 (`DenseU4`/`DenseU16` storage & kernels, `DataPartition` tuning, EFB bundling).
    CompressionKernels,
    /// Run only Suite 2 (`RowMajorMultiValBin` vs `ColWise` crossover and `WideSparseEfb` cost model).
    ModeSwitching,
    /// Run only Suite 3 (flagship M4 workloads vs LightGBM and XGBoost).
    OracleParity,
}

impl M4Suite {
    /// Canonical kebab-case CLI/report identifier.
    #[must_use]
    pub const fn slug(self) -> &'static str {
        match self {
            Self::All => "all",
            Self::CompressionKernels => "compression-kernels",
            Self::ModeSwitching => "mode-switching",
            Self::OracleParity => "oracle-parity",
        }
    }

    #[inline]
    const fn includes_compression_kernels(self) -> bool {
        matches!(self, Self::All | Self::CompressionKernels)
    }

    #[inline]
    const fn includes_mode_switching(self) -> bool {
        matches!(self, Self::All | Self::ModeSwitching)
    }

    #[inline]
    const fn includes_oracle_parity(self) -> bool {
        matches!(self, Self::All | Self::OracleParity)
    }
}

/// Dataset scale tier for `arborsum-bench bench-m4`.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "kebab-case")]
pub enum M4Scale {
    /// Fast smoke scale for CI and quick verification.
    Smoke,
    /// Medium scale for iterative benchmarking.
    Standard,
    /// Full scale (`1M` rows / `200k x 1000` EFB) for production CPU profiling.
    #[default]
    Full,
}

impl M4Scale {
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

impl From<WorkloadScale> for M4Scale {
    fn from(value: WorkloadScale) -> Self {
        match value {
            WorkloadScale::Smoke => Self::Smoke,
            WorkloadScale::Standard => Self::Standard,
            WorkloadScale::Full => Self::Full,
        }
    }
}

impl From<M4Scale> for WorkloadScale {
    fn from(value: M4Scale) -> Self {
        match value {
            M4Scale::Smoke => Self::Smoke,
            M4Scale::Standard => Self::Standard,
            M4Scale::Full => Self::Full,
        }
    }
}

/// Kernel backend filter for Milestone M4 micro-benchmarks.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "kebab-case")]
pub enum M4BackendMode {
    /// Benchmark both Scalar and AVX2 head-to-head (falls back to Scalar-only if AVX2 is unsupported).
    #[default]
    Both,
    /// Benchmark only safe Scalar kernels.
    Scalar,
    /// Benchmark only AVX2 kernels (returns an explicit error if AVX2 is unavailable).
    Avx2,
}

impl M4BackendMode {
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

/// Flagship Milestone M4 workloads evaluated in Suite 3 (`oracle-parity`).
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Serialize, Deserialize)]
#[serde(rename_all = "kebab-case")]
pub enum M4OracleWorkload {
    /// Low-cardinality `<= 16`-bin dense regression (`most_freq_bin > 0` on 16/32 cols) highlighting `DenseU4`.
    DenseU4Lowcard,
    /// Wide sparse multi-hot regression (`WideSparseEfb`) highlighting EFB bundling & memory reclamation.
    WideSparseEfb,
    /// Low-feature (`16`-col) high-row dense regression highlighting `RowMajorMultiValBin` + `Auto`.
    LowFeatHighRow,
}

impl M4OracleWorkload {
    /// All three flagship M4 oracle-parity workloads in canonical order.
    pub const ALL: [Self; 3] = [
        Self::DenseU4Lowcard,
        Self::WideSparseEfb,
        Self::LowFeatHighRow,
    ];

    /// Stable kebab-case identifier for CLI, JSON, and Markdown tables.
    #[must_use]
    pub const fn slug(self) -> &'static str {
        match self {
            Self::DenseU4Lowcard => "dense-u4-lowcard",
            Self::WideSparseEfb => "wide-sparse-efb",
            Self::LowFeatHighRow => "low-feat-high-row",
        }
    }

    /// Maximum histogram bins configured for this flagship workload.
    #[must_use]
    pub const fn max_bin(self) -> u16 {
        match self {
            Self::DenseU4Lowcard => 16,
            Self::WideSparseEfb | Self::LowFeatHighRow => 255,
        }
    }
}

/// Engine variant executed in the Milestone M4 `oracle-parity` suite.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Serialize, Deserialize)]
#[serde(rename_all = "kebab-case")]
pub enum M4OracleEngine {
    /// ArborSum with [`ParallelMode::Auto`] (`DenseU4` or `RowMajorMultiValBin` cost-model path).
    ArborsumAuto,
    /// ArborSum with [`ParallelMode::ForceColWise`] baseline.
    ArborsumColwise,
    /// ArborSum with `enable_efb = false` and [`ParallelMode::Auto`].
    ArborsumUnbundled,
    /// ArborSum with `enable_efb = true`, `max_efb_conflict_rate = 0.0` (strictly lossless EFB).
    ArborsumEfbLossless,
    /// ArborSum with `enable_efb = true`, `max_efb_conflict_rate = 1e-4` (default EFB).
    ArborsumEfbLossy,
    /// LightGBM CLI with `force_col_wise=true` (`enable_bundle=true`).
    LightgbmCol,
    /// LightGBM CLI with `force_col_wise=true` and `enable_bundle=false`.
    LightgbmColNoBundle,
    /// LightGBM CLI with `force_row_wise=true` (`enable_bundle=true`).
    LightgbmRow,
    /// `xgb_oracle` with `--grow-policy lossguide`.
    XgboostLossguide,
}

impl M4OracleEngine {
    /// Stable kebab-case engine slug for reports and CLI workers.
    #[must_use]
    pub const fn slug(self) -> &'static str {
        match self {
            Self::ArborsumAuto => "arborsum-auto",
            Self::ArborsumColwise => "arborsum-colwise",
            Self::ArborsumUnbundled => "arborsum-unbundled",
            Self::ArborsumEfbLossless => "arborsum-efb-lossless",
            Self::ArborsumEfbLossy => "arborsum-efb-lossy",
            Self::LightgbmCol => "lightgbm-col",
            Self::LightgbmColNoBundle => "lightgbm-col-nobundle",
            Self::LightgbmRow => "lightgbm-row",
            Self::XgboostLossguide => "xgboost-lossguide",
        }
    }
}

/// Validated configuration for [`run_m4_bench`] and `arborsum-bench bench-m4`.
#[derive(Clone, Debug, PartialEq)]
pub struct M4BenchConfig {
    /// Selected benchmark suite (`all`, `compression-kernels`, `mode-switching`, `oracle-parity`).
    pub suite: M4Suite,
    /// Dataset scale tier (`--smoke` overrides this to [`M4Scale::Smoke`]).
    pub scale: M4Scale,
    /// Flagship M4 workloads evaluated by `oracle-parity`.
    pub workloads: Vec<M4OracleWorkload>,
    /// Master deterministic PRNG seed for dataset generation and model training.
    pub seed: u64,
    /// Explicit thread count (`None` auto-detects L3-coherent cores via [`CpuTopology::detect`]).
    pub threads: Option<usize>,
    /// Number of timed measurement repeats (`None` resolves to `1` in smoke, `5` otherwise; `Some(0)` rejected).
    pub repeats: Option<usize>,
    /// Busy-wait spin iterations before OS parking inside [`ThreadPool`].
    pub spin_iters: u32,
    /// Micro-kernel backend filter (`both`, `scalar`, `avx2`).
    pub backend: M4BackendMode,
    /// Fast smoke override (`true` forces [`M4Scale::Smoke`]).
    pub smoke: bool,
    /// Boosting iterations for `oracle-parity` (`None` resolves to `10` smoke, `50` standard, `100` full).
    pub n_estimators: Option<u32>,
    /// Boosting learning rate (`eta`, default `0.05`).
    pub learning_rate: f64,
    /// Maximum leaves per tree for leaf-wise / `lossguide` growth (default `63`).
    pub num_leaves: u32,
    /// Enable `deterministic = true` per-mode bit-exact `1T == NT` (`Auto` matching its active
    /// deterministic family) with cross-mode numerical parity.
    pub deterministic: bool,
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

impl Default for M4BenchConfig {
    fn default() -> Self {
        Self {
            suite: M4Suite::All,
            scale: M4Scale::Full,
            workloads: M4OracleWorkload::ALL.to_vec(),
            seed: 42,
            threads: None,
            repeats: None,
            spin_iters: DEFAULT_SPIN_ITERS,
            backend: M4BackendMode::Both,
            smoke: false,
            n_estimators: None,
            learning_rate: 0.05,
            num_leaves: 63,
            deterministic: true,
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

impl M4BenchConfig {
    /// Returns the effective scale tier (`Smoke` whenever `self.smoke` is set).
    #[must_use]
    pub const fn effective_scale(&self) -> M4Scale {
        if self.smoke {
            M4Scale::Smoke
        } else {
            self.scale
        }
    }

    /// Returns `true` when running at [`M4Scale::Smoke`].
    #[must_use]
    pub const fn is_smoke(&self) -> bool {
        matches!(self.effective_scale(), M4Scale::Smoke)
    }

    /// Returns the resolved repeat count (`1` default in smoke, `5` default otherwise).
    #[must_use]
    pub const fn effective_repeats(&self) -> usize {
        match self.repeats {
            Some(r) => r,
            None => match self.effective_scale() {
                M4Scale::Smoke => 1,
                M4Scale::Standard => 3,
                M4Scale::Full => 5,
            },
        }
    }

    /// Returns the resolved boosting iteration count for `oracle-parity`.
    #[must_use]
    pub const fn effective_n_estimators(&self) -> u32 {
        match self.n_estimators {
            Some(n) => n,
            None => match self.effective_scale() {
                M4Scale::Smoke => 10,
                M4Scale::Standard => 50,
                M4Scale::Full => 100,
            },
        }
    }

    /// Strictly validates all CLI flags and hyperparameters without silent clamping,
    /// returning the effective resolved thread count.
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
        if matches!(self.backend, M4BackendMode::Avx2)
            && self.suite.includes_compression_kernels()
            && !is_avx2_available()
        {
            return Err(ArborError::InvalidConfig {
                field: "backend",
                reason: "backend=avx2 requested, but AVX2 is unavailable on this CPU".to_string(),
            });
        }
        if self.suite.includes_oracle_parity() && self.workloads.is_empty() {
            return Err(ArborError::InvalidConfig {
                field: "workloads",
                reason: "at least one M4 oracle workload must be selected".to_string(),
            });
        }

        Ok(effective_threads)
    }

    #[allow(clippy::too_many_arguments)]
    fn build_boosting_config(
        &self,
        n_estimators: u32,
        num_leaves: u32,
        max_bin: u16,
        n_train: usize,
        num_threads: usize,
        parallel_mode: ParallelMode,
        enable_efb: bool,
        max_efb_conflict_rate: f64,
    ) -> BoostingConfig {
        BoostingConfig {
            objective: ObjectiveSpec::L2,
            n_estimators,
            learning_rate: self.learning_rate,
            subsample: 1.0,
            colsample_bytree: 1.0,
            colsample_bynode: 1.0,
            binning: BinningConfig {
                max_bin,
                min_data_in_bin: 1,
                subsample_for_bin: n_train.max(200_000),
                enable_efb,
                max_efb_conflict_rate,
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
                reg_alpha: 0.0,
                reg_lambda: 1.0,
                ..RegularizationConfig::default()
            },
            parallelism: ParallelismConfig {
                num_threads: Some(num_threads),
                mode: parallel_mode,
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

// ============================================================================
// Structured Report Types
// ============================================================================

/// Storage footprint comparison between compact M4 dense layouts (`DenseU4`, `DenseU16`)
/// and baseline layouts (`DenseU8`, `SparseU16`).
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct M4StorageFootprintEntry {
    /// Comparison identifier (e.g. `"dense_u4_vs_dense_u8"`).
    pub benchmark: String,
    /// Number of rows evaluated.
    pub n_rows: usize,
    /// Distinct bin count (`num_bins`).
    pub num_bins: u16,
    /// Most frequent bin index (`> 0` exercises zero LightGBM `+1` demotion).
    pub most_freq_bin: u16,
    /// Fraction of rows taking `most_freq_bin`.
    pub sparse_rate: f64,
    /// Compact M4 layout label (e.g. `"DenseU4"`, `"DenseU16"`).
    pub compact_layout: String,
    /// Exact payload bytes via [`FeatureColumn::storage_bytes`] for the compact layout.
    pub compact_storage_bytes: usize,
    /// Bytes per row for the compact layout.
    pub compact_bytes_per_row: f64,
    /// Baseline layout label (e.g. `"DenseU8"`, `"SparseU16"`).
    pub baseline_layout: String,
    /// Exact payload bytes via [`FeatureColumn::storage_bytes`] for the baseline layout.
    pub baseline_storage_bytes: usize,
    /// Bytes per row for the baseline layout.
    pub baseline_bytes_per_row: f64,
    /// Memory reduction ratio (`baseline_storage_bytes / compact_storage_bytes`).
    pub compression_ratio: f64,
    /// Confirms live `QuantizedDataset::from_row_major_f32` selected the expected M4 compact layout.
    pub quantizer_layout_verified: bool,
}

/// Measured histogram micro-kernel entry in Suite 1 (`compression-kernels`).
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct M4KernelBenchEntry {
    /// Benchmark name (e.g. `"hist_dense_u4_contiguous"`, `"hist_dense_u16_384_contiguous"`).
    pub benchmark: String,
    /// Variant name (e.g. `"dense_u4_scalar"`, `"dense_u4_avx2"`, `"dense_u8_avx2"`, `"scalar"`, `"avx2"`).
    pub variant: String,
    /// Backend slug (`"scalar"` or `"avx2"`).
    pub backend: String,
    /// Number of rows accumulated per call.
    pub n_rows: usize,
    /// Number of histogram bins (`16`, `384`, `2048`).
    pub num_bins: usize,
    /// Logical bytes streamed per call.
    pub logical_bytes_per_call: usize,
    /// Warmup iterations executed prior to timing.
    pub warmup_iters: usize,
    /// Timed measurement iterations executed.
    pub timed_iters: usize,
    /// Latency distribution per call in nanoseconds.
    pub stats: LatencyStats,
    /// Median row throughput (`Mrows/s`).
    pub throughput_mrows_per_sec: f64,
    /// Median logical bandwidth (`GB/s`).
    pub throughput_gb_per_sec: f64,
    /// Whether strict `0`-ULP bitwise parity against the scalar oracle passed.
    pub bit_exact_verified: bool,
    /// Deterministic 64-bit FNV-1a checksum over `(hist_bits, counts)`.
    pub checksum_u64: u64,
    /// Hex-formatted `0x{:016x}` checksum.
    pub checksum_hex: String,
    /// Hardware performance counters when `--perf-stat` succeeded.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub perf_stat: Option<PerfStatSummary>,
}

/// Measured [`DataPartition`] micro-kernel entry in Suite 1 (`compression-kernels`).
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct M4PartitionBenchEntry {
    /// Benchmark name (e.g. `"partition_dense_u4_1m"`, `"partition_sparse_95_active"`).
    pub benchmark: String,
    /// Variant name (e.g. `"dense_u4_avx2_nt"`, `"sparse_1t"`).
    pub variant: String,
    /// Backend slug (`"scalar"` or `"avx2"`).
    pub backend: String,
    /// Worker thread count executed for this variant.
    pub threads: usize,
    /// Total dataset rows in the column.
    pub n_rows: usize,
    /// Partitioned leaf slice length (`NodeRange::len`).
    pub leaf_rows: usize,
    /// Left child count produced by the split.
    pub left_count: usize,
    /// Right child count produced by the split.
    pub right_count: usize,
    /// Whether `deterministic = true` order-preserving mode was active.
    pub deterministic: bool,
    /// Warmup iterations executed.
    pub warmup_iters: usize,
    /// Timed iterations executed.
    pub timed_iters: usize,
    /// Latency distribution per partition call in nanoseconds.
    pub stats: LatencyStats,
    /// Median throughput (`Mrows/s`).
    pub throughput_mrows_per_sec: f64,
    /// Whether exact index parity vs the 1T scalar reference passed.
    pub bit_exact_verified: bool,
    /// Ordered 64-bit FNV-1a checksum over partitioned `(left, right)` indices.
    pub ordered_checksum_u64: u64,
    /// Hex-formatted `0x{:016x}` checksum.
    pub ordered_checksum_hex: String,
    /// Hardware performance counters when `--perf-stat` succeeded.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub perf_stat: Option<PerfStatSummary>,
}

/// Paired speedup summary comparing a baseline and optimized variant.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct M4SpeedupSummary {
    /// Benchmark identifier.
    pub benchmark: String,
    /// Baseline variant identifier (numerator latency).
    pub baseline_variant: String,
    /// Optimized variant identifier (denominator latency).
    pub optimized_variant: String,
    /// Baseline median latency (ns).
    pub baseline_median_ns: f64,
    /// Optimized median latency (ns).
    pub optimized_median_ns: f64,
    /// Median speedup ratio (`baseline_median_ns / optimized_median_ns`).
    pub median_speedup_ratio: f64,
}

/// Regression check comparing `NT` vs `1T` latency on tuned small-leaf and ultra-sparse partitions.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct M4PartitionTuningCheck {
    /// Partition workload identifier.
    pub benchmark: String,
    /// Multi-thread worker count `NT`.
    pub threads: usize,
    /// Single-thread median latency in microseconds.
    pub median_1t_us: f64,
    /// Multi-thread median latency in microseconds.
    pub median_nt_us: f64,
    /// Ratio `median_nt_us / median_1t_us` (`<= 1.15` indicates no parallel barrier regression).
    pub nt_over_1t_ratio: f64,
    /// Single-thread median throughput (`Mrows/s`).
    pub mrows_per_sec_1t: f64,
    /// Multi-thread median throughput (`Mrows/s`).
    pub mrows_per_sec_nt: f64,
}

/// `WideSparseEfb` Exclusive Feature Bundling compression, latency, and lossless `0`-ULP
/// training/prediction parity report inside Suite 1 (`compression-kernels`).
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct M4EfbCompressionReport {
    /// Total generated dataset rows.
    pub n_rows: usize,
    /// Training split row count.
    pub n_train: usize,
    /// Held-out test split row count.
    pub n_test: usize,
    /// Total feature count.
    pub n_cols: usize,
    /// Number of trees trained for lossless `0`-ULP verification.
    pub num_trees: u32,
    /// Non-trivial execution groups when `enable_efb = false`.
    pub unbundled_exec_groups: usize,
    /// Active execution groups when `enable_efb = true, max_efb_conflict_rate = 0.0`.
    pub efb_lossless_exec_groups: usize,
    /// Active execution groups when `enable_efb = true, max_efb_conflict_rate = 1e-4`.
    pub efb_lossy_exec_groups: usize,
    /// Number of multi-feature bundles created under `max_efb_conflict_rate = 0.0`.
    pub lossless_num_bundles: usize,
    /// Number of logical features placed into lossless EFB bundles.
    pub lossless_bundled_features: usize,
    /// Number of multi-feature bundles created under `max_efb_conflict_rate = 1e-4`.
    pub lossy_num_bundles: usize,
    /// Number of logical features placed into lossy EFB bundles.
    pub lossy_bundled_features: usize,
    /// Raw dense `f32` matrix bytes (`n_train * n_cols * 4`).
    pub raw_f32_bytes: usize,
    /// Exact payload bytes (`QuantizedDataset::storage_bytes`) with `enable_efb = false`.
    pub unbundled_storage_bytes: usize,
    /// Exact payload bytes with lossless EFB (`max_efb_conflict_rate = 0.0`).
    pub efb_lossless_storage_bytes: usize,
    /// Exact payload bytes with default lossy EFB (`max_efb_conflict_rate = 1e-4`).
    pub efb_lossy_storage_bytes: usize,
    /// Ratio `unbundled_storage_bytes / efb_lossless_storage_bytes`.
    pub lossless_compression_vs_unbundled: f64,
    /// Ratio `unbundled_storage_bytes / efb_lossy_storage_bytes`.
    pub lossy_compression_vs_unbundled: f64,
    /// Ratio `raw_f32_bytes / efb_lossy_storage_bytes`.
    pub lossy_compression_vs_f32: f64,
    /// Full quantization wall time with `enable_efb = false` (ms).
    pub quantize_unbundled_ms: f64,
    /// Full quantization + EFB wall time with `max_efb_conflict_rate = 0.0` (ms).
    pub quantize_efb_lossless_ms: f64,
    /// Full quantization + EFB wall time with `max_efb_conflict_rate = 1e-4` (ms).
    pub quantize_efb_lossy_ms: f64,
    /// Standalone [`build_efb_bundles`] wall time for `max_efb_conflict_rate = 0.0` (ms).
    pub bundling_lossless_ms: f64,
    /// Standalone [`build_efb_bundles`] wall time for `max_efb_conflict_rate = 1e-4` (ms).
    pub bundling_lossy_ms: f64,
    /// Deterministic tree-fitting wall time on unbundled dataset (ms).
    pub fit_unbundled_ms: f64,
    /// Deterministic tree-fitting wall time on lossless EFB dataset (ms).
    pub fit_efb_lossless_ms: f64,
    /// Deterministic tree-fitting wall time on default lossy EFB dataset (ms).
    pub fit_efb_lossy_ms: f64,
    /// Whether unbundled and lossless EFB produced `0`-ULP identical trees & test predictions.
    pub lossless_train_predict_bit_exact: bool,
    /// Maximum absolute prediction difference between unbundled and lossless EFB (`0.0`).
    pub lossless_max_abs_pred_diff: f64,
}

/// One feature-count point along the Suite 2 (`mode-switching`) `ColWise` vs `RowWise` vs `Auto` curve.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct M4ModeSwitchingSweepEntry {
    /// Training row count.
    pub n_rows: usize,
    /// Feature column count `F`.
    pub n_features: usize,
    /// Configured `max_bin` (`255`).
    pub num_bins: u16,
    /// Number of boosting iterations fitted per mode.
    pub n_trees: u32,
    /// Maximum leaves per tree.
    pub num_leaves: u32,
    /// Multi-thread worker count `NT`.
    pub threads: usize,
    /// Per-thread full-slot histogram working set (`total_padded_bins * 20` bytes).
    pub slot_hist_bytes: usize,
    /// Median `RowMajorMultiValBin` build time (ms).
    pub row_major_build_ms: f64,
    /// `RowMajorMultiValBin` bytes allocated under [`ParallelMode::ForceColWise`] (`0`).
    pub col_wise_row_major_bytes: usize,
    /// `RowMajorMultiValBin` bytes allocated under [`ParallelMode::ForceRowWise`].
    pub row_wise_row_major_bytes: usize,
    /// Whether [`ParallelMode::Auto`] materialized a `RowMajorMultiValBin` table.
    pub auto_has_row_major_bin: bool,
    /// `RowMajorMultiValBin` bytes allocated under [`ParallelMode::Auto`] (`0` when `ColWise`).
    pub auto_row_major_bytes: usize,
    /// Whether `auto_has_row_major_bin` matched the analytic L1-dTLB & wave-utilization cost model.
    pub auto_cost_model_verified: bool,
    /// Median tree-fitting wall time under [`ParallelMode::ForceColWise`] (ms).
    pub col_wise_fit_ms: f64,
    /// Median tree-fitting wall time under [`ParallelMode::ForceRowWise`] (ms).
    pub row_wise_fit_ms: f64,
    /// Median tree-fitting wall time under [`ParallelMode::Auto`] (ms).
    pub auto_fit_ms: f64,
    /// Speedup of `ForceRowWise` over `ForceColWise` (`col_wise_fit_ms / row_wise_fit_ms`).
    pub row_vs_col_speedup: f64,
    /// Speedup of `Auto` over `ForceColWise` (`col_wise_fit_ms / auto_fit_ms`).
    pub auto_vs_col_speedup: f64,
    /// Whether `1T == NT` passed at `0` ULPs within each mode (`ForceColWise`, `ForceRowWise`,
    /// `Auto`), `Auto` matched its active family at `0` ULPs, and `ColWise` vs `RowWise` passed
    /// numerical parity (`deterministic=true`).
    pub bit_exact_all_modes_and_threads: bool,
    /// Number of trees cross-checked bit-for-bit against `1T`.
    pub checked_1t_trees: usize,
    /// Deterministic 64-bit FNV-1a checksum over training predictions.
    pub checksum_u64: u64,
    /// Hex-formatted `0x{:016x}` checksum.
    pub checksum_hex: String,
}

/// Suite 2 `WideSparseEfb` verification proving `Auto` selects `ColWise` (`0 B` `RowMajorMultiValBin`)
/// while measuring EFB `on` vs `off` speedup.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct M4ModeSwitchingWideSparseReport {
    /// Training row count.
    pub n_rows: usize,
    /// Total feature count.
    pub n_cols: usize,
    /// Number of trees fitted.
    pub n_trees: u32,
    /// Maximum leaves per tree.
    pub num_leaves: u32,
    /// Multi-thread worker count `NT`.
    pub threads: usize,
    /// Per-thread histogram slot footprint when unbundled (bytes).
    pub unbundled_slot_hist_bytes: usize,
    /// Per-thread histogram slot footprint under lossless EFB (bytes).
    pub efb_lossless_slot_hist_bytes: usize,
    /// Per-thread histogram slot footprint under lossy EFB (bytes).
    pub efb_lossy_slot_hist_bytes: usize,
    /// Whether `Auto` materialized `RowMajorMultiValBin` for unbundled (`false`).
    pub unbundled_auto_has_row_major_bin: bool,
    /// Whether `Auto` materialized `RowMajorMultiValBin` for lossless EFB (`false`).
    pub efb_lossless_auto_has_row_major_bin: bool,
    /// Whether `Auto` materialized `RowMajorMultiValBin` for lossy EFB (`false`).
    pub efb_lossy_auto_has_row_major_bin: bool,
    /// `RowMajorMultiValBin` bytes allocated under `Auto` for unbundled (`0`).
    pub unbundled_row_major_bytes: usize,
    /// `RowMajorMultiValBin` bytes allocated under `Auto` for lossless EFB (`0`).
    pub efb_lossless_row_major_bytes: usize,
    /// `RowMajorMultiValBin` bytes allocated under `Auto` for lossy EFB (`0`).
    pub efb_lossy_row_major_bytes: usize,
    /// Active execution groups when unbundled.
    pub unbundled_exec_groups: usize,
    /// Active execution groups under lossless EFB.
    pub efb_lossless_exec_groups: usize,
    /// Active execution groups under lossy EFB.
    pub efb_lossy_exec_groups: usize,
    /// Multi-feature bundle count under lossless EFB.
    pub lossless_num_bundles: usize,
    /// Multi-feature bundle count under lossy EFB.
    pub lossy_num_bundles: usize,
    /// Quantized storage bytes when unbundled.
    pub unbundled_storage_bytes: usize,
    /// Quantized storage bytes under lossless EFB.
    pub efb_lossless_storage_bytes: usize,
    /// Quantized storage bytes under lossy EFB.
    pub efb_lossy_storage_bytes: usize,
    /// Median tree-fitting wall time when unbundled (ms).
    pub unbundled_fit_ms: f64,
    /// Median tree-fitting wall time under lossless EFB (ms).
    pub efb_lossless_fit_ms: f64,
    /// Median tree-fitting wall time under lossy EFB (ms).
    pub efb_lossy_fit_ms: f64,
    /// Boosting speedup of lossless EFB over unbundled.
    pub efb_lossless_vs_unbundled_speedup: f64,
    /// Boosting speedup of lossy EFB over unbundled.
    pub efb_lossy_vs_unbundled_speedup: f64,
    /// Whether unbundled and lossless EFB matched to `0` ULPs under `deterministic = true`.
    pub lossless_bit_exact_verified: bool,
    /// Whether `Auto` allocated strictly `0` bytes for `RowMajorMultiValBin` across all 3 variants.
    pub auto_zero_row_major_verified: bool,
}

/// Captured phase timings, storage telemetry, accuracy, determinism, and PMU counters for one
/// engine run in Suite 3 (`oracle-parity`).
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct M4OracleRunMetrics {
    /// Quantization (+ EFB coloring) wall time in milliseconds (ArborSum).
    #[serde(skip_serializing_if = "Option::is_none")]
    pub quantize_ms: Option<f64>,
    /// Boosting wall time in milliseconds (ArborSum).
    #[serde(skip_serializing_if = "Option::is_none")]
    pub boost_ms: Option<f64>,
    /// Combined training wall time (`quantize_ms + boost_ms` for ArborSum, train wall for C++ oracles).
    pub train_total_ms: f64,
    /// Held-out test prediction wall time in milliseconds.
    pub predict_ms: f64,
    /// Peak resident set size in KiB, when available.
    pub peak_rss_kb: Option<u64>,
    /// Held-out test split ground-truth evaluation metrics.
    pub eval: GroundTruthEval,
    /// Fitted tree count (ArborSum).
    #[serde(skip_serializing_if = "Option::is_none")]
    pub num_trees: Option<usize>,
    /// Total terminal leaves across all trees (ArborSum).
    #[serde(skip_serializing_if = "Option::is_none")]
    pub total_leaves: Option<usize>,
    /// Exact active quantized column + bundle payload bytes (ArborSum).
    #[serde(skip_serializing_if = "Option::is_none")]
    pub quantized_storage_bytes: Option<usize>,
    /// Exact materialized `RowMajorMultiValBin` payload bytes (`0` when `ColWise`, ArborSum).
    #[serde(skip_serializing_if = "Option::is_none")]
    pub row_major_storage_bytes: Option<usize>,
    /// Number of columns stored as [`FeatureColumn::DenseU4`] (ArborSum).
    #[serde(skip_serializing_if = "Option::is_none")]
    pub dense_u4_columns: Option<usize>,
    /// Number of EFB bundles constructed (ArborSum).
    #[serde(skip_serializing_if = "Option::is_none")]
    pub num_bundles: Option<usize>,
    /// Number of active [`arborsum_core::ExecutionGroup`]s (ArborSum).
    #[serde(skip_serializing_if = "Option::is_none")]
    pub execution_groups: Option<usize>,
    /// Whether `1T == NT` determinism verification passed (ArborSum, `deterministic = true`).
    #[serde(skip_serializing_if = "Option::is_none")]
    pub determinism_1t_vs_nt_verified: Option<bool>,
    /// Number of trees verified bit-for-bit against `1T`.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub determinism_checked_trees: Option<usize>,
    /// Internal phase timing breakdown from `xgb_oracle --metrics-json-out`.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub xgb_phases: Option<XgbPhaseMetrics>,
    /// Hardware performance counter summary from `perf stat -x, --no-scale`, when collected.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub perf_stat: Option<PerfStatSummary>,
}

/// Execution outcome for one engine in Suite 3 (`oracle-parity`).
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(tag = "status", rename_all = "snake_case")]
pub enum M4OracleRunStatus {
    /// Engine ran cleanly and produced validated test predictions.
    Completed(Box<M4OracleRunMetrics>),
    /// External C++ oracle binary was unavailable and gracefully skipped.
    Skipped {
        /// Human-readable explanation for skipping this engine.
        reason: String,
    },
}

/// Single engine record within a [`M4WorkloadOracleReport`].
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct M4OracleEngineReport {
    /// Engine identifier.
    pub engine: M4OracleEngine,
    /// Completed metrics or graceful skip reason.
    pub outcome: M4OracleRunStatus,
}

/// Pairwise numerical parity report comparing two completed engines on identical test rows.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct M4ParityComparisonReport {
    /// Left-hand engine in `compute_parity(lhs, rhs)`.
    pub lhs_engine: M4OracleEngine,
    /// Right-hand engine in `compute_parity(lhs, rhs)`.
    pub rhs_engine: M4OracleEngine,
    /// Computed `f64` prediction parity diagnostics.
    pub metrics: ParityMetrics,
}

/// Per-workload report for Suite 3 (`oracle-parity`).
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct M4WorkloadOracleReport {
    /// Flagship workload slug (`"dense-u4-lowcard"`, `"wide-sparse-efb"`, `"low-feat-high-row"`).
    pub workload: String,
    /// Task type (`"regression"`).
    pub task: String,
    /// Effective scale slug.
    pub scale: String,
    /// Deterministic PRNG seed.
    pub seed: u64,
    /// Maximum histogram bins configured for this workload (`16` or `255`).
    pub max_bin: u16,
    /// Total dataset rows (`n_train + n_test`).
    pub n_rows: usize,
    /// Training split row count.
    pub n_train: usize,
    /// Held-out test split row count.
    pub n_test: usize,
    /// Feature column count.
    pub n_cols: usize,
    /// Canonical 64-bit FNV-1a dataset checksum (`0x{:016x}`).
    pub dataset_checksum_hex: String,
    /// Dataset generation wall time (ms).
    pub generate_ms: f64,
    /// Shared CSV write time (`0.0` when no external oracles ran).
    pub csv_write_ms: f64,
    /// Whether flagship `0`-ULP internal invariance check passed (e.g. `Unbundled == Lossless EFB`,
    /// `Auto == ColWise`).
    pub internal_bit_exact_verified: bool,
    /// Completed or skipped engine runs.
    pub runs: Vec<M4OracleEngineReport>,
    /// Pairwise cross-engine numerical parity metrics.
    pub parity: Vec<M4ParityComparisonReport>,
}

/// Top-level structured report emitted by `arborsum-bench bench-m4`.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct M4BenchReport {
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
    /// Selected micro-kernel backend filter slug.
    pub backend_mode: String,
    /// Whether runtime AVX2 is supported on the host CPU.
    pub avx2_available: bool,
    /// Whether fast `--smoke` settings were active.
    pub smoke: bool,
    /// Effective boosting iterations for `oracle-parity`.
    pub n_estimators: u32,
    /// Configured `learning_rate`.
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
    /// Runtime hardware, toolchain, and Git provenance manifest.
    #[serde(default)]
    pub environment: RunEnvironment,
    /// Suite 1: storage footprint comparisons (`DenseU4` vs `DenseU8`, `DenseU16` vs `SparseU16`).
    pub storage_footprints: Vec<M4StorageFootprintEntry>,
    /// Suite 1: `DenseU4` & `DenseU16` histogram micro-kernels.
    pub histogram_kernels: Vec<M4KernelBenchEntry>,
    /// Suite 1: `DataPartition` `DenseU4` & tuned sparse/small-leaf micro-kernels.
    pub partition_kernels: Vec<M4PartitionBenchEntry>,
    /// Suite 1: derived micro-kernel speedup summaries.
    pub kernel_speedups: Vec<M4SpeedupSummary>,
    /// Suite 1: `NT` vs `1T` partition tuning checks.
    pub partition_tuning_checks: Vec<M4PartitionTuningCheck>,
    /// Suite 1: `WideSparseEfb` EFB bundling & lossless `0`-ULP parity summary.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub efb_compression: Option<M4EfbCompressionReport>,
    /// Suite 2: `RowMajorMultiValBin` vs `ColWise` feature-count crossover sweep.
    pub mode_switching_sweep: Vec<M4ModeSwitchingSweepEntry>,
    /// Suite 2: `WideSparseEfb` `Auto == ColWise` (`0 B`) and EFB `on` vs `off` speedup summary.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub mode_switching_wide_sparse: Option<M4ModeSwitchingWideSparseReport>,
    /// Suite 3: flagship M4 C++ differential oracle parity reports.
    pub oracle_parity: Vec<M4WorkloadOracleReport>,
}

// ============================================================================
// Public Entrypoints
// ============================================================================

/// Runs the configured Milestone M4 benchmark suites using ambient environment variables
/// for C++ oracle discovery (`ARBORSUM_LIGHTGBM_BIN`, `ARBORSUM_XGBOOST_BIN`, `PATH`).
pub fn run_m4_bench(config: &M4BenchConfig) -> Result<M4BenchReport> {
    let lgb_env = std::env::var_os(ENV_LIGHTGBM_BIN);
    let xgb_env = std::env::var_os(ENV_XGBOOST_BIN);
    let path_env = std::env::var_os("PATH");
    run_m4_bench_with_env(
        config,
        lgb_env.as_deref(),
        xgb_env.as_deref(),
        path_env.as_deref(),
    )
}

/// Runs the configured Milestone M4 benchmark suites with explicit environment variables
/// for deterministic integration testing of oracle discovery, graceful skipping, and mocks.
pub fn run_m4_bench_with_env(
    config: &M4BenchConfig,
    lgb_env: Option<&OsStr>,
    xgb_env: Option<&OsStr>,
    path_env: Option<&OsStr>,
) -> Result<M4BenchReport> {
    let topology = CpuTopology::detect();
    let effective_threads = config.validate(&topology)?;
    let effective_scale = config.effective_scale();
    let effective_repeats = config.effective_repeats();
    let effective_n_estimators = config.effective_n_estimators();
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

    let mut storage_footprints = Vec::new();
    let mut histogram_kernels = Vec::new();
    let mut partition_kernels = Vec::new();
    let mut kernel_speedups = Vec::new();
    let mut partition_tuning_checks = Vec::new();
    let mut efb_compression = None;

    if config.suite.includes_compression_kernels() {
        let suite1 = run_compression_kernels_suite(
            config,
            effective_scale,
            effective_repeats,
            avx2_available,
            &pool_nt,
            &pool_1t,
        )?;
        storage_footprints = suite1.storage_footprints;
        histogram_kernels = suite1.histogram_kernels;
        partition_kernels = suite1.partition_kernels;
        if can_collect_perf {
            attach_m4_kernel_perf_stat(
                config,
                effective_threads,
                effective_repeats,
                &mut histogram_kernels,
                &mut partition_kernels,
            )?;
        }
        collect_m4_speedups(&histogram_kernels, &partition_kernels, &mut kernel_speedups);
        collect_partition_tuning_checks(
            &partition_kernels,
            effective_threads,
            &mut partition_tuning_checks,
        );
        efb_compression = Some(suite1.efb_compression);
    }

    let mut mode_switching_sweep = Vec::new();
    let mut mode_switching_wide_sparse = None;
    if config.suite.includes_mode_switching() {
        let suite2 = run_mode_switching_suite(
            config,
            effective_scale,
            effective_repeats,
            &pool_nt,
            &pool_1t,
        )?;
        mode_switching_sweep = suite2.sweep;
        mode_switching_wide_sparse = Some(suite2.wide_sparse);
    }

    let mut oracle_parity = Vec::new();
    if config.suite.includes_oracle_parity() {
        oracle_parity = run_oracle_parity_suite(
            config,
            effective_scale,
            effective_threads,
            effective_n_estimators,
            lgb_bin.as_ref(),
            xgb_bin.as_ref(),
            can_collect_perf,
            &pool_nt,
            &pool_1t,
        )?;
    }

    Ok(M4BenchReport {
        arborsum_version: arborsum::VERSION.to_string(),
        suite: config.suite.slug().to_string(),
        scale: effective_scale.slug().to_string(),
        seed: config.seed,
        requested_threads: config.threads,
        effective_threads,
        requested_repeats: config.repeats,
        effective_repeats,
        spin_iters: config.spin_iters,
        backend_mode: config.backend.slug().to_string(),
        avx2_available,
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
        environment: RunEnvironment::detect(&topology),
        storage_footprints,
        histogram_kernels,
        partition_kernels,
        kernel_speedups,
        partition_tuning_checks,
        efb_compression,
        mode_switching_sweep,
        mode_switching_wide_sparse,
        oracle_parity,
    })
}

/// Internal single-target worker invoked under outer `taskset -c` + `perf stat -x, --no-scale`
/// when `--perf-stat` is enabled on `arborsum-bench bench-m4`.
///
/// Supported `worker_spec` formats:
/// - `hist:<benchmark>:<variant>` (e.g. `hist:hist_dense_u4_contiguous:dense_u4_avx2`)
/// - `part:<benchmark>:<variant>` (e.g. `part:partition_dense_u4_1m:dense_u4_avx2_nt`)
/// - `oracle:<workload-slug>:<engine-slug>` (e.g. `oracle:dense-u4-lowcard:arborsum-auto`)
pub fn run_m4_perf_worker(config: &M4BenchConfig, worker_spec: &str) -> Result<()> {
    let mut parts = worker_spec.splitn(3, ':');
    let (Some(kind), Some(target), Some(variant)) = (parts.next(), parts.next(), parts.next())
    else {
        return Err(ArborError::InvalidConfig {
            field: "perf_worker",
            reason: format!(
                "expected 'hist:<bench>:<variant>', 'part:<bench>:<variant>', or 'oracle:<workload>:<engine>', got '{worker_spec}'"
            ),
        });
    };

    let topology = CpuTopology::detect();
    let effective_threads = config.validate(&topology)?;
    let effective_scale = config.effective_scale();
    let effective_repeats = config.effective_repeats();
    let effective_n_estimators = config.effective_n_estimators();
    let pool_nt = ThreadPool::with_spin_iters(effective_threads, config.spin_iters)?;
    let pool_1t = ThreadPool::with_spin_iters(1, config.spin_iters)?;

    match kind {
        "hist" => {
            let entry = run_single_hist_worker(
                target,
                variant,
                effective_scale,
                effective_repeats,
                &pool_1t,
            )?;
            black_box(entry.checksum_u64);
            Ok(())
        }
        "part" => {
            let entry = run_single_partition_worker(
                target,
                variant,
                effective_scale,
                effective_repeats,
                config.deterministic,
                &pool_nt,
                &pool_1t,
            )?;
            black_box(entry.ordered_checksum_u64);
            Ok(())
        }
        "oracle" => {
            let wl = parse_m4_oracle_workload_slug(target)?;
            let engine = parse_m4_arborsum_engine_slug(variant)?;
            let dataset = generate_m4_oracle_dataset(wl, effective_scale, config.seed)?;
            let train_rows = split_train_row_count(dataset.n_rows, config.train_fraction);
            let (train_ds, test_ds) = dataset.split_train_test(train_rows)?;
            let (parallel_mode, enable_efb, conflict_rate) = arborsum_engine_params(wl, engine)?;
            let boost_cfg = config.build_boosting_config(
                effective_n_estimators,
                config.num_leaves,
                wl.max_bin(),
                train_ds.n_rows,
                effective_threads,
                parallel_mode,
                enable_efb,
                conflict_rate,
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
// Suite 1: Compression Kernels & DataPartition Tuning
// ============================================================================

struct Suite1Results {
    storage_footprints: Vec<M4StorageFootprintEntry>,
    histogram_kernels: Vec<M4KernelBenchEntry>,
    partition_kernels: Vec<M4PartitionBenchEntry>,
    efb_compression: M4EfbCompressionReport,
}

fn kernel_dims(scale: M4Scale, repeats: usize) -> (usize, usize, usize, usize, usize) {
    match scale {
        M4Scale::Smoke => (8_192, 2_048, 1_024, 1, repeats.max(1)),
        M4Scale::Standard => (200_000, 50_000, 16_384, 2, (repeats * 3).max(6)),
        M4Scale::Full => (1_000_000, 250_000, 32_768, 3, (repeats * 4).max(10)),
    }
}

fn partition_dims(scale: M4Scale, repeats: usize) -> (usize, usize, usize, usize, usize) {
    match scale {
        M4Scale::Smoke => (8_192, 2_048, 2_048, 1, repeats.max(1)),
        M4Scale::Standard => (200_000, 16_384, 32_768, 2, (repeats * 2).max(5)),
        M4Scale::Full => (1_000_000, 32_768, 65_536, 3, (repeats * 4).max(10)),
    }
}

fn run_compression_kernels_suite(
    config: &M4BenchConfig,
    scale: M4Scale,
    repeats: usize,
    avx2_available: bool,
    pool_nt: &ThreadPool,
    pool_1t: &ThreadPool,
) -> Result<Suite1Results> {
    let run_scalar = config.backend.run_scalar();
    let run_avx2 = config.backend.run_avx2()
        && (avx2_available || matches!(config.backend, M4BackendMode::Avx2));
    let (n_rows, leaf_250k, leaf_32k, warmup, timed) = kernel_dims(scale, repeats);

    // 1. Storage footprint verification (DenseU4 vs DenseU8; DenseU16 vs SparseU16)
    let storage_footprints = run_storage_footprint_checks(n_rows, pool_nt)?;

    // 2. DenseU4 & DenseU16 histogram micro-kernels
    let mut histogram_kernels = Vec::new();
    run_dense_u4_hist_suite(
        n_rows,
        leaf_250k,
        leaf_32k,
        warmup,
        timed,
        run_scalar,
        run_avx2,
        pool_1t,
        &mut histogram_kernels,
    )?;
    run_dense_u16_hist_pair(
        "hist_dense_u16_384_contiguous",
        "hist_dense_u16_384_indexed",
        n_rows,
        leaf_32k,
        384,
        warmup,
        timed,
        run_scalar,
        run_avx2,
        M4_MICRO_SEED ^ 0x384,
        pool_1t,
        &mut histogram_kernels,
    )?;
    run_dense_u16_hist_pair(
        "hist_dense_u16_2048_contiguous",
        "hist_dense_u16_2048_indexed",
        n_rows,
        leaf_32k,
        2_048,
        warmup,
        timed,
        run_scalar,
        run_avx2,
        M4_MICRO_SEED ^ 0x2048,
        pool_1t,
        &mut histogram_kernels,
    )?;

    // 3. DataPartition DenseU4 & M4 tuning checks
    let mut partition_kernels = Vec::new();
    run_m4_partition_suite(
        scale,
        repeats,
        config.deterministic,
        run_scalar,
        run_avx2,
        pool_nt,
        pool_1t,
        &mut partition_kernels,
    )?;

    // 4. WideSparseEfb EFB bundling & lossless 0-ULP training/prediction parity
    let efb_compression = run_efb_compression_micro(config, scale, pool_nt)?;

    Ok(Suite1Results {
        storage_footprints,
        histogram_kernels,
        partition_kernels,
        efb_compression,
    })
}

fn run_storage_footprint_checks(
    n_rows: usize,
    pool: &ThreadPool,
) -> Result<Vec<M4StorageFootprintEntry>> {
    let mut out = Vec::with_capacity(4);

    // 1. DenseU4 vs DenseU8 (`num_bins = 16`, `most_freq_bin = 7` -> zero LightGBM `+1` demotion)
    let (u4_col, u8_col) = generate_u4_and_u8_columns(n_rows, 16, 7, 0.35, M4_MICRO_SEED ^ 0x11)?;
    let u4_bytes = u4_col.storage_bytes();
    let u8_bytes = u8_col.storage_bytes();
    if u4_bytes != n_rows.div_ceil(2) || u8_bytes != n_rows {
        return Err(ArborError::InvalidData {
            context: "run_storage_footprint_checks::dense_u4",
            reason: format!(
                "unexpected storage_bytes: DenseU4={u4_bytes} (expected {}), DenseU8={u8_bytes} (expected {n_rows})",
                n_rows.div_ceil(2)
            ),
        });
    }

    // Verify live streaming quantizer selects `FeatureColumn::DenseU4` when `num_bins == 16` & `most_freq_bin > 0`.
    // Using signed ordinal values `-7.0..=8.0` places numeric `0.0` at bin `7 > 0` with ~35% mode,
    // triggering LightGBM's `+1` demotion while ArborSum retains `0.50 B/row` `DenseU4`.
    let probe_rows = n_rows.min(4_096);
    let mut probe_f32 = Vec::with_capacity(probe_rows);
    let mut rng = SplitMix64::new(M4_MICRO_SEED ^ 0x12);
    for r in 0..probe_rows {
        let bin = if r < 16 {
            r as u16
        } else if (rng.next_u64() % 100) < 35 {
            7u16
        } else {
            (rng.next_u64() % 16) as u16
        };
        probe_f32.push(f32::from(bin) - 7.0);
    }
    let probe_view = RowMajorView::try_new(&probe_f32, probe_rows, 1)?;
    let probe_binning = BinningConfig {
        max_bin: 16,
        min_data_in_bin: 1,
        subsample_for_bin: probe_rows,
        enable_efb: false,
        max_efb_conflict_rate: 0.0,
        sparse_threshold: 0.7,
    };
    let probe_det = DeterminismConfig {
        seed: M4_MICRO_SEED,
        deterministic: true,
        ..DeterminismConfig::default()
    };
    let (probe_qds, _) = QuantizedDataset::from_row_major_f32(
        probe_view,
        &[FeatureKind::Numerical],
        &probe_binning,
        &probe_det,
        pool,
    )?;
    let meta0 = probe_qds.column_meta(0)?;
    let col0 = probe_qds.column(0)?;
    let quantizer_u4_ok = col0.is_dense_u4()
        && meta0.num_bins == 16
        && meta0.most_freq_bin > 0
        && col0.storage_bytes() == probe_rows.div_ceil(2);
    if !quantizer_u4_ok {
        return Err(ArborError::InvalidData {
            context: "run_storage_footprint_checks::quantizer_u4",
            reason: format!(
                "expected DenseU4 with num_bins=16 and mfb>0, got is_dense_u4={}, num_bins={}, mfb={}, bytes={}",
                col0.is_dense_u4(),
                meta0.num_bins,
                meta0.most_freq_bin,
                col0.storage_bytes()
            ),
        });
    }

    out.push(M4StorageFootprintEntry {
        benchmark: "dense_u4_vs_dense_u8".to_string(),
        n_rows,
        num_bins: 16,
        most_freq_bin: 7,
        sparse_rate: 0.35,
        compact_layout: "DenseU4".to_string(),
        compact_storage_bytes: u4_bytes,
        compact_bytes_per_row: u4_bytes as f64 / n_rows as f64,
        baseline_layout: "DenseU8".to_string(),
        baseline_storage_bytes: u8_bytes,
        baseline_bytes_per_row: u8_bytes as f64 / n_rows as f64,
        compression_ratio: u8_bytes as f64 / u4_bytes.max(1) as f64,
        quantizer_layout_verified: quantizer_u4_ok,
    });

    // 2. DenseU16 vs SparseU16 (`384`, `512` uniform, and `2048` bins)
    for &(label, num_bins, sparse_pct, seed_salt) in &[
        ("dense_u16_384_vs_sparse_u16", 384u16, 10u64, 0x21u64),
        ("dense_u16_512_vs_sparse_u16_dense", 512u16, 0u64, 0x22u64),
        ("dense_u16_2048_vs_sparse_u16", 2_048u16, 10u64, 0x23u64),
    ] {
        let (dense_col, sparse_col, actual_sparse_rate) = generate_u16_dense_and_sparse_columns(
            n_rows,
            num_bins,
            sparse_pct,
            M4_MICRO_SEED ^ seed_salt,
        )?;
        let d_bytes = dense_col.storage_bytes();
        let s_bytes = sparse_col.storage_bytes();
        if d_bytes != n_rows * 2 {
            return Err(ArborError::InvalidData {
                context: "run_storage_footprint_checks::dense_u16",
                reason: format!(
                    "{label}: expected DenseU16 storage_bytes={}, got {d_bytes}",
                    n_rows * 2
                ),
            });
        }

        // Verify live quantizer selects `DenseU16` for `num_bins > 256` with `sparse_rate < 0.7`.
        let p_rows = usize::from(num_bins) * 2;
        let mut p_f32 = Vec::with_capacity(p_rows);
        for r in 0..p_rows {
            p_f32.push((r % usize::from(num_bins)) as f32);
        }
        let p_view = RowMajorView::try_new(&p_f32, p_rows, 1)?;
        let p_binning = BinningConfig {
            max_bin: num_bins,
            min_data_in_bin: 1,
            subsample_for_bin: p_rows,
            enable_efb: false,
            max_efb_conflict_rate: 0.0,
            sparse_threshold: 0.7,
        };
        let (p_qds, _) = QuantizedDataset::from_row_major_f32(
            p_view,
            &[FeatureKind::Numerical],
            &p_binning,
            &probe_det,
            pool,
        )?;
        let p_col = p_qds.column(0)?;
        let quantizer_u16_ok = p_col.is_dense_u16() && p_col.storage_bytes() == p_rows * 2;
        if !quantizer_u16_ok {
            return Err(ArborError::InvalidData {
                context: "run_storage_footprint_checks::quantizer_u16",
                reason: format!(
                    "{label}: expected DenseU16 from quantizer, got is_dense_u16={}, bytes={}",
                    p_col.is_dense_u16(),
                    p_col.storage_bytes()
                ),
            });
        }

        out.push(M4StorageFootprintEntry {
            benchmark: label.to_string(),
            n_rows,
            num_bins,
            most_freq_bin: 0,
            sparse_rate: actual_sparse_rate,
            compact_layout: "DenseU16".to_string(),
            compact_storage_bytes: d_bytes,
            compact_bytes_per_row: d_bytes as f64 / n_rows as f64,
            baseline_layout: "SparseU16".to_string(),
            baseline_storage_bytes: s_bytes,
            baseline_bytes_per_row: s_bytes as f64 / n_rows as f64,
            compression_ratio: s_bytes as f64 / d_bytes.max(1) as f64,
            quantizer_layout_verified: quantizer_u16_ok,
        });
    }

    Ok(out)
}

#[allow(clippy::too_many_arguments)]
fn run_dense_u4_hist_suite(
    n_rows: usize,
    leaf_250k: usize,
    leaf_32k: usize,
    warmup_iters: usize,
    timed_iters: usize,
    run_scalar: bool,
    run_avx2: bool,
    pool_1t: &ThreadPool,
    out_entries: &mut Vec<M4KernelBenchEntry>,
) -> Result<()> {
    const NUM_BINS: u16 = 16;
    const NB: usize = 16;
    let (u4_col, u8_col) =
        generate_u4_and_u8_columns(n_rows, NUM_BINS, 7, 0.35, M4_MICRO_SEED ^ 0x44)?;
    let grads = generate_non_dyadic_grads(n_rows, M4_MICRO_SEED ^ 0x45)?;
    let (packed_bins, u8_bins) = match (&u4_col, &u8_col) {
        (FeatureColumn::DenseU4 { packed_bins, .. }, FeatureColumn::DenseU8 { bins }) => {
            (packed_bins.as_slice(), bins.as_slice())
        }
        _ => {
            return Err(ArborError::InvalidData {
                context: "run_dense_u4_hist_suite",
                reason: "expected DenseU4 and DenseU8 columns".to_string(),
            });
        }
    };

    // 1. Contiguous root (`n_rows`)
    let mut ref_hist = AlignedVec::<HistBin, 64>::try_zeroed(NB)?;
    let mut ref_counts = AlignedVec::<u32, 64>::try_zeroed(NB)?;
    build_histogram_dense_u4_contiguous(
        packed_bins,
        n_rows,
        0..n_rows,
        grads.as_slice(),
        NUM_BINS,
        ref_hist.as_mut_slice(),
        ref_counts.as_mut_slice(),
        KernelBackend::Scalar,
    )?;

    let mut out_hist = AlignedVec::<HistBin, 64>::try_zeroed(NB)?;
    let mut out_counts = AlignedVec::<u32, 64>::try_zeroed(NB)?;

    let mut contig_variants: Vec<(&str, &str, bool, KernelBackend)> = Vec::with_capacity(4);
    if run_scalar {
        contig_variants.push(("dense_u4_scalar", "scalar", true, KernelBackend::Scalar));
        contig_variants.push(("dense_u8_scalar", "scalar", false, KernelBackend::Scalar));
    }
    if run_avx2 {
        contig_variants.push(("dense_u4_avx2", "avx2", true, KernelBackend::Avx2));
        contig_variants.push(("dense_u8_avx2", "avx2", false, KernelBackend::Avx2));
    }

    for (variant_name, backend_slug, is_u4, backend) in contig_variants {
        for _ in 0..warmup_iters {
            if is_u4 {
                build_histogram_dense_u4_contiguous(
                    black_box(packed_bins),
                    n_rows,
                    0..n_rows,
                    black_box(grads.as_slice()),
                    NUM_BINS,
                    out_hist.as_mut_slice(),
                    out_counts.as_mut_slice(),
                    backend,
                )?;
            } else {
                build_histogram_dense_u8_contiguous(
                    black_box(u8_bins),
                    black_box(grads.as_slice()),
                    NUM_BINS,
                    out_hist.as_mut_slice(),
                    out_counts.as_mut_slice(),
                    backend,
                )?;
            }
            black_box((out_hist.as_ptr(), out_counts.as_ptr()));
        }
        let mut durations = Vec::with_capacity(timed_iters);
        for _ in 0..timed_iters {
            let t0 = Instant::now();
            if is_u4 {
                build_histogram_dense_u4_contiguous(
                    black_box(packed_bins),
                    n_rows,
                    0..n_rows,
                    black_box(grads.as_slice()),
                    NUM_BINS,
                    black_box(out_hist.as_mut_slice()),
                    black_box(out_counts.as_mut_slice()),
                    backend,
                )?;
            } else {
                build_histogram_dense_u8_contiguous(
                    black_box(u8_bins),
                    black_box(grads.as_slice()),
                    NUM_BINS,
                    black_box(out_hist.as_mut_slice()),
                    black_box(out_counts.as_mut_slice()),
                    backend,
                )?;
            }
            let dt = t0.elapsed().as_nanos();
            black_box((out_hist.as_slice()[0], out_counts.as_slice()[0]));
            durations.push(dt);
        }
        assert_hist_bit_exact(
            "hist_dense_u4_contiguous",
            variant_name,
            ref_hist.as_slice(),
            ref_counts.as_slice(),
            out_hist.as_slice(),
            out_counts.as_slice(),
        )?;
        let logical_bytes = if is_u4 {
            n_rows.div_ceil(2) + n_rows * 8
        } else {
            n_rows + n_rows * 8
        };
        out_entries.push(build_m4_kernel_entry(
            "hist_dense_u4_contiguous",
            variant_name,
            backend_slug,
            n_rows,
            NB,
            logical_bytes,
            warmup_iters,
            timed_iters,
            &durations,
            out_hist.as_slice(),
            out_counts.as_slice(),
        )?);
    }

    // 2. Indexed leaves (`250k` and `32k` scaled)
    for &(bench_name, leaf_rows, salt) in &[
        ("hist_dense_u4_indexed_250k", leaf_250k, 0x250u64),
        ("hist_dense_u4_indexed_32k", leaf_32k, 0x32u64),
    ] {
        let indices = generate_sorted_subset_indices(n_rows, leaf_rows, M4_MICRO_SEED ^ salt)?;
        let mut ordered_buf = OrderedGradBuf::try_new(leaf_rows)?;
        let ordered_grads = gather_ordered_grads(
            &mut ordered_buf,
            grads.as_slice(),
            indices.as_slice(),
            pool_1t,
        )?;

        build_histogram_dense_u4_indexed(
            packed_bins,
            n_rows,
            indices.as_slice(),
            ordered_grads,
            NUM_BINS,
            ref_hist.as_mut_slice(),
            ref_counts.as_mut_slice(),
            KernelBackend::Scalar,
        )?;

        let mut idx_variants: Vec<(&str, &str, bool, KernelBackend)> = Vec::with_capacity(4);
        if run_scalar {
            idx_variants.push(("dense_u4_scalar", "scalar", true, KernelBackend::Scalar));
            idx_variants.push(("dense_u8_scalar", "scalar", false, KernelBackend::Scalar));
        }
        if run_avx2 {
            idx_variants.push(("dense_u4_avx2", "avx2", true, KernelBackend::Avx2));
            idx_variants.push(("dense_u8_avx2", "avx2", false, KernelBackend::Avx2));
        }

        for (variant_name, backend_slug, is_u4, backend) in idx_variants {
            for _ in 0..warmup_iters {
                if is_u4 {
                    build_histogram_dense_u4_indexed(
                        black_box(packed_bins),
                        n_rows,
                        black_box(indices.as_slice()),
                        black_box(ordered_grads),
                        NUM_BINS,
                        out_hist.as_mut_slice(),
                        out_counts.as_mut_slice(),
                        backend,
                    )?;
                } else {
                    build_histogram_dense_u8_indexed(
                        black_box(u8_bins),
                        black_box(indices.as_slice()),
                        black_box(ordered_grads),
                        NUM_BINS,
                        out_hist.as_mut_slice(),
                        out_counts.as_mut_slice(),
                        backend,
                    )?;
                }
                black_box((out_hist.as_ptr(), out_counts.as_ptr()));
            }
            let mut durations = Vec::with_capacity(timed_iters);
            for _ in 0..timed_iters {
                let t0 = Instant::now();
                if is_u4 {
                    build_histogram_dense_u4_indexed(
                        black_box(packed_bins),
                        n_rows,
                        black_box(indices.as_slice()),
                        black_box(ordered_grads),
                        NUM_BINS,
                        black_box(out_hist.as_mut_slice()),
                        black_box(out_counts.as_mut_slice()),
                        backend,
                    )?;
                } else {
                    build_histogram_dense_u8_indexed(
                        black_box(u8_bins),
                        black_box(indices.as_slice()),
                        black_box(ordered_grads),
                        NUM_BINS,
                        black_box(out_hist.as_mut_slice()),
                        black_box(out_counts.as_mut_slice()),
                        backend,
                    )?;
                }
                let dt = t0.elapsed().as_nanos();
                black_box((out_hist.as_slice()[0], out_counts.as_slice()[0]));
                durations.push(dt);
            }
            assert_hist_bit_exact(
                bench_name,
                variant_name,
                ref_hist.as_slice(),
                ref_counts.as_slice(),
                out_hist.as_slice(),
                out_counts.as_slice(),
            )?;
            // 4B index + 8B GradHess + 0.5B or 1B bin
            let logical_bytes = if is_u4 {
                leaf_rows.div_ceil(2) + leaf_rows * 12
            } else {
                leaf_rows * 13
            };
            out_entries.push(build_m4_kernel_entry(
                bench_name,
                variant_name,
                backend_slug,
                leaf_rows,
                NB,
                logical_bytes,
                warmup_iters,
                timed_iters,
                &durations,
                out_hist.as_slice(),
                out_counts.as_slice(),
            )?);
        }
    }

    Ok(())
}

#[allow(clippy::too_many_arguments)]
fn run_dense_u16_hist_pair(
    contig_name: &'static str,
    indexed_name: &'static str,
    n_rows: usize,
    leaf_rows: usize,
    num_bins: u16,
    warmup_iters: usize,
    timed_iters: usize,
    run_scalar: bool,
    run_avx2: bool,
    seed: u64,
    pool_1t: &ThreadPool,
    out_entries: &mut Vec<M4KernelBenchEntry>,
) -> Result<()> {
    let nb = usize::from(num_bins);
    let (dense_col, _, _) = generate_u16_dense_and_sparse_columns(n_rows, num_bins, 10, seed)?;
    let bins = match &dense_col {
        FeatureColumn::DenseU16 { bins } => bins.as_slice(),
        _ => {
            return Err(ArborError::InvalidData {
                context: "run_dense_u16_hist_pair",
                reason: "expected DenseU16 column".to_string(),
            });
        }
    };
    let grads = generate_non_dyadic_grads(n_rows, seed ^ 0x99)?;

    let mut ref_hist = AlignedVec::<HistBin, 64>::try_zeroed(nb)?;
    let mut ref_counts = AlignedVec::<u32, 64>::try_zeroed(nb)?;
    let mut out_hist = AlignedVec::<HistBin, 64>::try_zeroed(nb)?;
    let mut out_counts = AlignedVec::<u32, 64>::try_zeroed(nb)?;

    let mut variants = Vec::with_capacity(2);
    if run_scalar {
        variants.push(("scalar", "scalar", KernelBackend::Scalar));
    }
    if run_avx2 {
        variants.push(("avx2", "avx2", KernelBackend::Avx2));
    }

    // 1. Contiguous
    build_histogram_dense_u16_contiguous(
        bins,
        0..n_rows,
        grads.as_slice(),
        num_bins,
        ref_hist.as_mut_slice(),
        ref_counts.as_mut_slice(),
        KernelBackend::Scalar,
    )?;

    for &(variant_name, backend_slug, backend) in &variants {
        for _ in 0..warmup_iters {
            build_histogram_dense_u16_contiguous(
                black_box(bins),
                0..n_rows,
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
            build_histogram_dense_u16_contiguous(
                black_box(bins),
                0..n_rows,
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
            contig_name,
            variant_name,
            ref_hist.as_slice(),
            ref_counts.as_slice(),
            out_hist.as_slice(),
            out_counts.as_slice(),
        )?;
        out_entries.push(build_m4_kernel_entry(
            contig_name,
            variant_name,
            backend_slug,
            n_rows,
            nb,
            n_rows * 10, // 2B u16 bin + 8B GradHess
            warmup_iters,
            timed_iters,
            &durations,
            out_hist.as_slice(),
            out_counts.as_slice(),
        )?);
    }

    // 2. Indexed leaf
    let indices = generate_sorted_subset_indices(n_rows, leaf_rows, seed ^ 0x55)?;
    let mut ordered_buf = OrderedGradBuf::try_new(leaf_rows)?;
    let ordered_grads = gather_ordered_grads(
        &mut ordered_buf,
        grads.as_slice(),
        indices.as_slice(),
        pool_1t,
    )?;

    build_histogram_dense_u16_indexed(
        bins,
        indices.as_slice(),
        ordered_grads,
        num_bins,
        ref_hist.as_mut_slice(),
        ref_counts.as_mut_slice(),
        KernelBackend::Scalar,
    )?;

    for &(variant_name, backend_slug, backend) in &variants {
        for _ in 0..warmup_iters {
            build_histogram_dense_u16_indexed(
                black_box(bins),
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
            build_histogram_dense_u16_indexed(
                black_box(bins),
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
            indexed_name,
            variant_name,
            ref_hist.as_slice(),
            ref_counts.as_slice(),
            out_hist.as_slice(),
            out_counts.as_slice(),
        )?;
        out_entries.push(build_m4_kernel_entry(
            indexed_name,
            variant_name,
            backend_slug,
            leaf_rows,
            nb,
            leaf_rows * 14, // 4B idx + 2B u16 bin + 8B GradHess
            warmup_iters,
            timed_iters,
            &durations,
            out_hist.as_slice(),
            out_counts.as_slice(),
        )?);
    }

    Ok(())
}

#[allow(clippy::too_many_arguments)]
fn run_m4_partition_suite(
    scale: M4Scale,
    repeats: usize,
    deterministic: bool,
    run_scalar: bool,
    run_avx2: bool,
    pool_nt: &ThreadPool,
    pool_1t: &ThreadPool,
    out_entries: &mut Vec<M4PartitionBenchEntry>,
) -> Result<()> {
    let (n_rows, leaf_32k, leaf_64k, warmup, timed) = partition_dims(scale, repeats);
    let det_cfg = DeterminismConfig {
        seed: M4_MICRO_SEED,
        deterministic,
        ..DeterminismConfig::default()
    };
    let fast_backend = if run_avx2 {
        PartitionBackend::Avx2
    } else {
        PartitionBackend::Scalar
    };
    let fast_backend_slug = if run_avx2 { "avx2" } else { "scalar" };

    // Shared DenseU4 & DenseU8 columns (`16` bins, `most_freq_bin = 7`, 50/50 split at `threshold = 7`)
    let (u4_col, u8_col) = generate_u4_and_u8_columns(n_rows, 16, 7, 0.20, M4_MICRO_SEED ^ 0x70)?;
    let u4_part_col = u4_col.as_partition_column_with_bins(16)?;
    let u8_part_col = u8_col.as_partition_column_with_bins(16)?;
    let u4_decision = SplitDecision {
        kind: SplitKind::Numerical { threshold: 7 },
        missing_bin: None,
        default_left: true,
    };

    // 1. DenseU4 full root partition (`1M` rows scaled): Scalar vs AVX2 on 1T and NT + DenseU8 ref
    let root_indices: Vec<u32> = (0..n_rows as u32).collect();
    let root_range = NodeRange::new(0, n_rows);
    let (ref_l, ref_r, ref_csum) = compute_partition_reference(
        n_rows,
        &root_indices,
        root_range,
        u4_part_col,
        u4_decision,
        &det_cfg,
        pool_1t,
    )?;

    let mut u4_root_variants: Vec<(
        &str,
        &str,
        PartitionColumn<'_>,
        PartitionBackend,
        &ThreadPool,
    )> = Vec::new();
    if run_scalar {
        u4_root_variants.push((
            "dense_u4_scalar_1t",
            "scalar",
            u4_part_col,
            PartitionBackend::Scalar,
            pool_1t,
        ));
        u4_root_variants.push((
            "dense_u4_scalar_nt",
            "scalar",
            u4_part_col,
            PartitionBackend::Scalar,
            pool_nt,
        ));
    }
    if run_avx2 {
        u4_root_variants.push((
            "dense_u4_avx2_1t",
            "avx2",
            u4_part_col,
            PartitionBackend::Avx2,
            pool_1t,
        ));
        u4_root_variants.push((
            "dense_u4_avx2_nt",
            "avx2",
            u4_part_col,
            PartitionBackend::Avx2,
            pool_nt,
        ));
    }
    u4_root_variants.push((
        "dense_u8_ref_nt",
        fast_backend_slug,
        u8_part_col,
        fast_backend,
        pool_nt,
    ));

    for (variant, backend_slug, col, backend, pool) in u4_root_variants {
        out_entries.push(bench_partition_variant(
            "partition_dense_u4_1m",
            variant,
            backend_slug,
            n_rows,
            &root_indices,
            root_range,
            col,
            u4_decision,
            backend,
            &det_cfg,
            pool,
            warmup,
            timed,
            (ref_l, ref_r, ref_csum),
        )?);
    }

    // 2. Scattered 32k leaf (`DenseU4` and `DenseU8`) checking M4-T9 `65,536`-row L2 serial threshold
    let leaf32_subset = generate_sorted_subset_indices(n_rows, leaf_32k, M4_MICRO_SEED ^ 0x71)?;
    let mut leaf32_full = vec![0u32; n_rows];
    leaf32_full[..leaf_32k].copy_from_slice(leaf32_subset.as_slice());
    let leaf32_range = NodeRange::new(0, leaf_32k);
    let ref_leaf32 = compute_partition_reference(
        n_rows,
        &leaf32_full,
        leaf32_range,
        u4_part_col,
        u4_decision,
        &det_cfg,
        pool_1t,
    )?;

    if run_scalar {
        out_entries.push(bench_partition_variant(
            "partition_dense_u4_scattered_leaf_32k",
            "scalar_1t",
            "scalar",
            n_rows,
            &leaf32_full,
            leaf32_range,
            u4_part_col,
            u4_decision,
            PartitionBackend::Scalar,
            &det_cfg,
            pool_1t,
            warmup,
            timed,
            ref_leaf32,
        )?);
    }
    if run_avx2 {
        out_entries.push(bench_partition_variant(
            "partition_dense_u4_scattered_leaf_32k",
            "avx2_1t",
            "avx2",
            n_rows,
            &leaf32_full,
            leaf32_range,
            u4_part_col,
            u4_decision,
            PartitionBackend::Avx2,
            &det_cfg,
            pool_1t,
            warmup,
            timed,
            ref_leaf32,
        )?);
        out_entries.push(bench_partition_variant(
            "partition_dense_u4_scattered_leaf_32k",
            "avx2_nt",
            "avx2",
            n_rows,
            &leaf32_full,
            leaf32_range,
            u4_part_col,
            u4_decision,
            PartitionBackend::Avx2,
            &det_cfg,
            pool_nt,
            warmup,
            timed,
            ref_leaf32,
        )?);
    } else if run_scalar {
        out_entries.push(bench_partition_variant(
            "partition_dense_u4_scattered_leaf_32k",
            "scalar_nt",
            "scalar",
            n_rows,
            &leaf32_full,
            leaf32_range,
            u4_part_col,
            u4_decision,
            PartitionBackend::Scalar,
            &det_cfg,
            pool_nt,
            warmup,
            timed,
            ref_leaf32,
        )?);
    }

    // DenseU8 32k scattered leaf (`1T` vs `NT`)
    out_entries.push(bench_partition_variant(
        "partition_dense_u8_scattered_leaf_32k",
        "1t",
        fast_backend_slug,
        n_rows,
        &leaf32_full,
        leaf32_range,
        u8_part_col,
        u4_decision,
        fast_backend,
        &det_cfg,
        pool_1t,
        warmup,
        timed,
        ref_leaf32,
    )?);
    out_entries.push(bench_partition_variant(
        "partition_dense_u8_scattered_leaf_32k",
        "nt",
        fast_backend_slug,
        n_rows,
        &leaf32_full,
        leaf32_range,
        u8_part_col,
        u4_decision,
        fast_backend,
        &det_cfg,
        pool_nt,
        warmup,
        timed,
        ref_leaf32,
    )?);

    // 3. Sparse 95% (`5%` non-default, outer-nonzero bulk run-copy)
    let sparse95 = generate_sparse_u8_column(n_rows, 64, 50, M4_MICRO_SEED ^ 0x72)?;
    let sparse95_part = sparse95.as_partition_column_with_bins(64)?;
    let sparse_decision = SplitDecision {
        kind: SplitKind::Numerical { threshold: 31 },
        missing_bin: None,
        default_left: true,
    };
    let ref_s95 = compute_partition_reference(
        n_rows,
        &root_indices,
        root_range,
        sparse95_part,
        sparse_decision,
        &det_cfg,
        pool_1t,
    )?;
    for (variant, pool) in [("1t", pool_1t), ("nt", pool_nt)] {
        out_entries.push(bench_partition_variant(
            "partition_sparse_95_active",
            variant,
            "scalar",
            n_rows,
            &root_indices,
            root_range,
            sparse95_part,
            sparse_decision,
            PartitionBackend::Scalar,
            &det_cfg,
            pool,
            warmup,
            timed,
            ref_s95,
        )?);
    }

    // 4. Sparse 99.9% active (`0.1%` non-default, ultra-sparse upfront serial bypass)
    let sparse999 = generate_sparse_u8_column(n_rows, 64, 1, M4_MICRO_SEED ^ 0x73)?;
    let sparse999_part = sparse999.as_partition_column_with_bins(64)?;
    let ref_s999 = compute_partition_reference(
        n_rows,
        &root_indices,
        root_range,
        sparse999_part,
        sparse_decision,
        &det_cfg,
        pool_1t,
    )?;
    for (variant, pool) in [("1t", pool_1t), ("nt", pool_nt)] {
        out_entries.push(bench_partition_variant(
            "partition_sparse_999_active",
            variant,
            "scalar",
            n_rows,
            &root_indices,
            root_range,
            sparse999_part,
            sparse_decision,
            PartitionBackend::Scalar,
            &det_cfg,
            pool,
            warmup,
            timed,
            ref_s999,
        )?);
    }

    // 5. Sparse 99.9% omitted-only `64k` leaf (`lo == hi` O(log nnz) no-op)
    let sparse999_omitted =
        generate_sparse_u8_column_tail_only(n_rows, 64, leaf_64k, 1, M4_MICRO_SEED ^ 0x74)?;
    let sparse999_omitted_part = sparse999_omitted.as_partition_column_with_bins(64)?;
    let leaf64_range = NodeRange::new(0, leaf_64k);
    let ref_s999_omitted = compute_partition_reference(
        n_rows,
        &root_indices,
        leaf64_range,
        sparse999_omitted_part,
        sparse_decision,
        &det_cfg,
        pool_1t,
    )?;
    for (variant, pool) in [("1t", pool_1t), ("nt", pool_nt)] {
        out_entries.push(bench_partition_variant(
            "partition_sparse_999_omitted_leaf_64k",
            variant,
            "scalar",
            n_rows,
            &root_indices,
            leaf64_range,
            sparse999_omitted_part,
            sparse_decision,
            PartitionBackend::Scalar,
            &det_cfg,
            pool,
            warmup,
            timed,
            ref_s999_omitted,
        )?);
    }

    Ok(())
}

fn compute_partition_reference(
    n_rows: usize,
    init_active: &[u32],
    range: NodeRange,
    column: PartitionColumn<'_>,
    decision: SplitDecision<'_>,
    det_cfg: &DeterminismConfig,
    pool_1t: &ThreadPool,
) -> Result<(usize, usize, u64)> {
    let mut part = DataPartition::try_new(n_rows, 1)?.with_backend(PartitionBackend::Scalar);
    let mut buf = DoubleIndexBuf::try_new(n_rows)?;
    buf.active_mut().copy_from_slice(init_active);
    let (left, right) = part.split(&mut buf, range, column, decision, det_cfg, pool_1t)?;
    let csum = checksum_partition_slice(buf.active(), left, right);
    Ok((left.len, right.len, csum))
}

#[allow(clippy::too_many_arguments)]
fn bench_partition_variant(
    benchmark: &str,
    variant: &str,
    backend_slug: &str,
    n_rows: usize,
    init_active: &[u32],
    range: NodeRange,
    column: PartitionColumn<'_>,
    decision: SplitDecision<'_>,
    backend: PartitionBackend,
    det_cfg: &DeterminismConfig,
    pool: &ThreadPool,
    warmup_iters: usize,
    timed_iters: usize,
    reference: (usize, usize, u64),
) -> Result<M4PartitionBenchEntry> {
    let threads = pool.num_threads();
    let mut part = DataPartition::try_new(n_rows, threads)?.with_backend(backend);
    let mut buf = DoubleIndexBuf::try_new(n_rows)?;

    for _ in 0..warmup_iters {
        buf.active_mut()[range.as_range()].copy_from_slice(&init_active[range.as_range()]);
        let res = part.split(&mut buf, range, column, decision, det_cfg, pool)?;
        black_box(res);
    }

    let mut durations = Vec::with_capacity(timed_iters);
    let mut last_left = NodeRange::new(0, 0);
    let mut last_right = NodeRange::new(0, 0);
    for _ in 0..timed_iters {
        buf.active_mut()[range.as_range()].copy_from_slice(&init_active[range.as_range()]);
        let t0 = Instant::now();
        let (l, r) = part.split(&mut buf, range, column, decision, det_cfg, pool)?;
        let dt = t0.elapsed().as_nanos();
        black_box((l, r, buf.active()[range.start]));
        last_left = l;
        last_right = r;
        durations.push(dt);
    }

    let got_csum = checksum_partition_slice(buf.active(), last_left, last_right);
    let (ref_l, ref_r, ref_csum) = reference;
    if last_left.len != ref_l || last_right.len != ref_r {
        return Err(ArborError::InvalidData {
            context: "bench_partition_variant",
            reason: format!(
                "{benchmark}/{variant}: split count mismatch (got ({}, {}), expected ({ref_l}, {ref_r}))",
                last_left.len, last_right.len
            ),
        });
    }
    if det_cfg.deterministic && got_csum != ref_csum {
        return Err(ArborError::InvalidData {
            context: "bench_partition_variant",
            reason: format!(
                "{benchmark}/{variant}: ordered index checksum mismatch (got 0x{got_csum:016x}, expected 0x{ref_csum:016x})"
            ),
        });
    }

    let stats = compute_latency_stats_from_durations(&durations, 1)?;
    let median_secs = (stats.median_ns * 1e-9).max(1e-12);
    Ok(M4PartitionBenchEntry {
        benchmark: benchmark.to_string(),
        variant: variant.to_string(),
        backend: backend_slug.to_string(),
        threads,
        n_rows,
        leaf_rows: range.len,
        left_count: last_left.len,
        right_count: last_right.len,
        deterministic: det_cfg.deterministic,
        warmup_iters,
        timed_iters,
        throughput_mrows_per_sec: (range.len as f64) / median_secs / 1e6,
        stats,
        bit_exact_verified: true,
        ordered_checksum_u64: got_csum,
        ordered_checksum_hex: format!("0x{got_csum:016x}"),
        perf_stat: None,
    })
}

fn run_efb_compression_micro(
    config: &M4BenchConfig,
    scale: M4Scale,
    pool_nt: &ThreadPool,
) -> Result<M4EfbCompressionReport> {
    let wl_scale: WorkloadScale = scale.into();
    let num_trees = match scale {
        M4Scale::Smoke => 5,
        M4Scale::Standard => 10,
        M4Scale::Full => 15,
    };
    let spec = SyntheticSpec::for_workload(WorkloadKind::WideSparseEfb, wl_scale, config.seed);
    let dataset = spec.generate()?;
    let train_rows = split_train_row_count(dataset.n_rows, config.train_fraction);
    let (train_ds, test_ds) = dataset.split_train_test(train_rows)?;
    let train_view = RowMajorView::try_new(&train_ds.features, train_ds.n_rows, train_ds.n_cols)?;
    let test_view = RowMajorView::try_new(&test_ds.features, test_ds.n_rows, test_ds.n_cols)?;
    let fit_opts = FitOptions::new().with_feature_kinds(&train_ds.feature_kinds);

    let cfg_unb = config.build_boosting_config(
        num_trees,
        31,
        255,
        train_ds.n_rows,
        pool_nt.num_threads(),
        ParallelMode::Auto,
        false,
        0.0,
    );
    let cfg_lossless = config.build_boosting_config(
        num_trees,
        31,
        255,
        train_ds.n_rows,
        pool_nt.num_threads(),
        ParallelMode::Auto,
        true,
        0.0,
    );
    let cfg_lossy = config.build_boosting_config(
        num_trees,
        31,
        255,
        train_ds.n_rows,
        pool_nt.num_threads(),
        ParallelMode::Auto,
        true,
        1e-4,
    );

    // 1. Unbundled quantization
    let t_qu = Instant::now();
    let (qds_unb, mappers_unb) = QuantizedDataset::from_row_major_f32(
        train_view,
        &train_ds.feature_kinds,
        &cfg_unb.binning,
        &cfg_unb.determinism,
        pool_nt,
    )?;
    let quantize_unbundled_ms = t_qu.elapsed().as_secs_f64() * 1000.0;

    // 2. Standalone EFB graph coloring & bundling timing (lossless & lossy)
    let t_bl0 = Instant::now();
    let efb_set_lossless = build_efb_bundles(
        qds_unb.n_rows(),
        qds_unb.columns(),
        qds_unb.column_metas(),
        EfbSpec::from_binning_config(&cfg_lossless.binning)?,
        pool_nt,
    )?;
    let bundling_lossless_ms = t_bl0.elapsed().as_secs_f64() * 1000.0;
    black_box(efb_set_lossless.bundles.len());

    let t_bl1 = Instant::now();
    let efb_set_lossy = build_efb_bundles(
        qds_unb.n_rows(),
        qds_unb.columns(),
        qds_unb.column_metas(),
        EfbSpec::from_binning_config(&cfg_lossy.binning)?,
        pool_nt,
    )?;
    let bundling_lossy_ms = t_bl1.elapsed().as_secs_f64() * 1000.0;
    black_box(efb_set_lossy.bundles.len());

    // 3. Full streaming quantization with EFB lossless & lossy
    let t_q0 = Instant::now();
    let (qds_lossless, mappers_lossless) = QuantizedDataset::from_row_major_f32(
        train_view,
        &train_ds.feature_kinds,
        &cfg_lossless.binning,
        &cfg_lossless.determinism,
        pool_nt,
    )?;
    let quantize_efb_lossless_ms = t_q0.elapsed().as_secs_f64() * 1000.0;

    let t_q1 = Instant::now();
    let (qds_lossy, mappers_lossy) = QuantizedDataset::from_row_major_f32(
        train_view,
        &train_ds.feature_kinds,
        &cfg_lossy.binning,
        &cfg_lossy.determinism,
        pool_nt,
    )?;
    let quantize_efb_lossy_ms = t_q1.elapsed().as_secs_f64() * 1000.0;

    // 4. Deterministic fit & 0-ULP lossless parity verification
    let booster_unb = GbdtBooster::new(cfg_unb)?;
    let t_fu = Instant::now();
    let model_unb = booster_unb.fit_quantized_with_pool(
        &qds_unb,
        &mappers_unb,
        &train_ds.targets,
        fit_opts,
        pool_nt,
    )?;
    let fit_unbundled_ms = t_fu.elapsed().as_secs_f64() * 1000.0;

    let booster_lossless = GbdtBooster::new(cfg_lossless)?;
    let t_f0 = Instant::now();
    let model_lossless = booster_lossless.fit_quantized_with_pool(
        &qds_lossless,
        &mappers_lossless,
        &train_ds.targets,
        fit_opts,
        pool_nt,
    )?;
    let fit_efb_lossless_ms = t_f0.elapsed().as_secs_f64() * 1000.0;

    let booster_lossy = GbdtBooster::new(cfg_lossy)?;
    let t_f1 = Instant::now();
    let model_lossy = booster_lossy.fit_quantized_with_pool(
        &qds_lossy,
        &mappers_lossy,
        &train_ds.targets,
        fit_opts,
        pool_nt,
    )?;
    let fit_efb_lossy_ms = t_f1.elapsed().as_secs_f64() * 1000.0;
    black_box(model_lossy.num_trees());

    let mut preds_unb = vec![0.0f64; test_ds.n_rows];
    let mut preds_lossless = vec![0.0f64; test_ds.n_rows];
    model_unb.predict_row_major_f32_into(test_view, &mut preds_unb, pool_nt)?;
    model_lossless.predict_row_major_f32_into(test_view, &mut preds_lossless, pool_nt)?;

    let mut lossless_max_abs_pred_diff = 0.0f64;
    for (&a, &b) in preds_unb.iter().zip(preds_lossless.iter()) {
        lossless_max_abs_pred_diff = lossless_max_abs_pred_diff.max((a - b).abs());
    }
    let lossless_train_predict_bit_exact = if config.deterministic {
        if model_unb.ensemble().base_scores() != model_lossless.ensemble().base_scores()
            || model_unb.ensemble().flat_trees().unwrap()
                != model_lossless.ensemble().flat_trees().unwrap()
        {
            return Err(ArborError::InvalidData {
                context: "run_efb_compression_micro",
                reason: "lossless EFB (max_efb_conflict_rate=0.0) ensemble diverged from unbundled under deterministic=true".to_string(),
            });
        }
        assert_f64_slice_bit_exact(
            "run_efb_compression_micro::lossless_preds",
            &preds_unb,
            &preds_lossless,
        )?;
        true
    } else {
        lossless_max_abs_pred_diff == 0.0
    };

    let raw_f32_bytes = train_ds.n_rows * train_ds.n_cols * 4;
    let unbundled_storage_bytes = qds_unb.storage_bytes();
    let efb_lossless_storage_bytes = qds_lossless.storage_bytes();
    let efb_lossy_storage_bytes = qds_lossy.storage_bytes();
    let lossless_bundled_features: usize = qds_lossless
        .bundles()
        .iter()
        .map(|b| b.sub_features().len())
        .sum();
    let lossy_bundled_features: usize = qds_lossy
        .bundles()
        .iter()
        .map(|b| b.sub_features().len())
        .sum();

    Ok(M4EfbCompressionReport {
        n_rows: dataset.n_rows,
        n_train: train_ds.n_rows,
        n_test: test_ds.n_rows,
        n_cols: dataset.n_cols,
        num_trees,
        unbundled_exec_groups: qds_unb.execution_groups().len(),
        efb_lossless_exec_groups: qds_lossless.execution_groups().len(),
        efb_lossy_exec_groups: qds_lossy.execution_groups().len(),
        lossless_num_bundles: qds_lossless.num_bundles(),
        lossless_bundled_features,
        lossy_num_bundles: qds_lossy.num_bundles(),
        lossy_bundled_features,
        raw_f32_bytes,
        unbundled_storage_bytes,
        efb_lossless_storage_bytes,
        efb_lossy_storage_bytes,
        lossless_compression_vs_unbundled: unbundled_storage_bytes as f64
            / efb_lossless_storage_bytes.max(1) as f64,
        lossy_compression_vs_unbundled: unbundled_storage_bytes as f64
            / efb_lossy_storage_bytes.max(1) as f64,
        lossy_compression_vs_f32: raw_f32_bytes as f64 / efb_lossy_storage_bytes.max(1) as f64,
        quantize_unbundled_ms,
        quantize_efb_lossless_ms,
        quantize_efb_lossy_ms,
        bundling_lossless_ms,
        bundling_lossy_ms,
        fit_unbundled_ms,
        fit_efb_lossless_ms,
        fit_efb_lossy_ms,
        lossless_train_predict_bit_exact,
        lossless_max_abs_pred_diff,
    })
}

fn collect_m4_speedups(
    hist_entries: &[M4KernelBenchEntry],
    part_entries: &[M4PartitionBenchEntry],
    out: &mut Vec<M4SpeedupSummary>,
) {
    let mut seen_hist: Vec<&str> = Vec::new();
    for e in hist_entries {
        if !seen_hist.contains(&e.benchmark.as_str()) {
            seen_hist.push(e.benchmark.as_str());
        }
    }
    for bench in seen_hist {
        push_hist_speedup(hist_entries, bench, "dense_u4_scalar", "dense_u4_avx2", out);
        push_hist_speedup(hist_entries, bench, "dense_u8_avx2", "dense_u4_avx2", out);
        push_hist_speedup(
            hist_entries,
            bench,
            "dense_u8_scalar",
            "dense_u4_scalar",
            out,
        );
        push_hist_speedup(hist_entries, bench, "scalar", "avx2", out);
    }

    let mut seen_part: Vec<&str> = Vec::new();
    for e in part_entries {
        if !seen_part.contains(&e.benchmark.as_str()) {
            seen_part.push(e.benchmark.as_str());
        }
    }
    for bench in seen_part {
        push_part_speedup(
            part_entries,
            bench,
            "dense_u4_scalar_1t",
            "dense_u4_avx2_1t",
            out,
        );
        push_part_speedup(
            part_entries,
            bench,
            "dense_u4_scalar_nt",
            "dense_u4_avx2_nt",
            out,
        );
        push_part_speedup(
            part_entries,
            bench,
            "dense_u8_ref_nt",
            "dense_u4_avx2_nt",
            out,
        );
        push_part_speedup(part_entries, bench, "scalar_1t", "avx2_1t", out);
        push_part_speedup(part_entries, bench, "1t", "nt", out);
    }
}

fn push_hist_speedup(
    entries: &[M4KernelBenchEntry],
    benchmark: &str,
    baseline: &str,
    optimized: &str,
    out: &mut Vec<M4SpeedupSummary>,
) {
    let base = entries
        .iter()
        .find(|e| e.benchmark == benchmark && e.variant == baseline);
    let opt = entries
        .iter()
        .find(|e| e.benchmark == benchmark && e.variant == optimized);
    if let (Some(b), Some(o)) = (base, opt) {
        out.push(M4SpeedupSummary {
            benchmark: benchmark.to_string(),
            baseline_variant: baseline.to_string(),
            optimized_variant: optimized.to_string(),
            baseline_median_ns: b.stats.median_ns,
            optimized_median_ns: o.stats.median_ns,
            median_speedup_ratio: b.stats.median_ns / o.stats.median_ns.max(1e-9),
        });
    }
}

fn push_part_speedup(
    entries: &[M4PartitionBenchEntry],
    benchmark: &str,
    baseline: &str,
    optimized: &str,
    out: &mut Vec<M4SpeedupSummary>,
) {
    let base = entries
        .iter()
        .find(|e| e.benchmark == benchmark && e.variant == baseline);
    let opt = entries
        .iter()
        .find(|e| e.benchmark == benchmark && e.variant == optimized);
    if let (Some(b), Some(o)) = (base, opt) {
        out.push(M4SpeedupSummary {
            benchmark: benchmark.to_string(),
            baseline_variant: baseline.to_string(),
            optimized_variant: optimized.to_string(),
            baseline_median_ns: b.stats.median_ns,
            optimized_median_ns: o.stats.median_ns,
            median_speedup_ratio: b.stats.median_ns / o.stats.median_ns.max(1e-9),
        });
    }
}

fn collect_partition_tuning_checks(
    part_entries: &[M4PartitionBenchEntry],
    threads: usize,
    out: &mut Vec<M4PartitionTuningCheck>,
) {
    for &(bench, v1, vnt) in &[
        (
            "partition_dense_u4_scattered_leaf_32k",
            "avx2_1t",
            "avx2_nt",
        ),
        (
            "partition_dense_u4_scattered_leaf_32k",
            "scalar_1t",
            "scalar_nt",
        ),
        ("partition_dense_u8_scattered_leaf_32k", "1t", "nt"),
        ("partition_sparse_95_active", "1t", "nt"),
        ("partition_sparse_999_active", "1t", "nt"),
        ("partition_sparse_999_omitted_leaf_64k", "1t", "nt"),
    ] {
        let e1 = part_entries
            .iter()
            .find(|e| e.benchmark == bench && e.variant == v1);
        let ent = part_entries
            .iter()
            .find(|e| e.benchmark == bench && e.variant == vnt);
        if let (Some(a), Some(b)) = (e1, ent) {
            if out.iter().any(|c| c.benchmark == bench) {
                continue;
            }
            out.push(M4PartitionTuningCheck {
                benchmark: bench.to_string(),
                threads,
                median_1t_us: a.stats.median_ns * 1e-3,
                median_nt_us: b.stats.median_ns * 1e-3,
                nt_over_1t_ratio: b.stats.median_ns / a.stats.median_ns.max(1e-9),
                mrows_per_sec_1t: a.throughput_mrows_per_sec,
                mrows_per_sec_nt: b.throughput_mrows_per_sec,
            });
        }
    }
}

fn run_single_hist_worker(
    benchmark: &str,
    variant: &str,
    scale: M4Scale,
    repeats: usize,
    pool_1t: &ThreadPool,
) -> Result<M4KernelBenchEntry> {
    let (n_rows, leaf_250k, leaf_32k, warmup, timed) = kernel_dims(scale, repeats);
    let run_scalar = matches!(variant, "scalar" | "dense_u4_scalar" | "dense_u8_scalar");
    let run_avx2 = matches!(variant, "avx2" | "dense_u4_avx2" | "dense_u8_avx2");
    let mut entries = Vec::new();
    match benchmark {
        "hist_dense_u4_contiguous" | "hist_dense_u4_indexed_250k" | "hist_dense_u4_indexed_32k" => {
            run_dense_u4_hist_suite(
                n_rows,
                leaf_250k,
                leaf_32k,
                warmup,
                timed,
                run_scalar,
                run_avx2,
                pool_1t,
                &mut entries,
            )?;
        }
        "hist_dense_u16_384_contiguous" | "hist_dense_u16_384_indexed" => {
            run_dense_u16_hist_pair(
                "hist_dense_u16_384_contiguous",
                "hist_dense_u16_384_indexed",
                n_rows,
                leaf_32k,
                384,
                warmup,
                timed,
                run_scalar,
                run_avx2,
                M4_MICRO_SEED ^ 0x384,
                pool_1t,
                &mut entries,
            )?;
        }
        "hist_dense_u16_2048_contiguous" | "hist_dense_u16_2048_indexed" => {
            run_dense_u16_hist_pair(
                "hist_dense_u16_2048_contiguous",
                "hist_dense_u16_2048_indexed",
                n_rows,
                leaf_32k,
                2_048,
                warmup,
                timed,
                run_scalar,
                run_avx2,
                M4_MICRO_SEED ^ 0x2048,
                pool_1t,
                &mut entries,
            )?;
        }
        _ => {
            return Err(ArborError::InvalidConfig {
                field: "perf_worker",
                reason: format!("unknown M4 histogram benchmark '{benchmark}'"),
            });
        }
    }

    entries
        .into_iter()
        .find(|e| e.benchmark == benchmark && e.variant == variant)
        .ok_or_else(|| ArborError::InvalidConfig {
            field: "perf_worker",
            reason: format!("unknown histogram variant '{variant}' for '{benchmark}'"),
        })
}

fn run_single_partition_worker(
    benchmark: &str,
    variant: &str,
    scale: M4Scale,
    repeats: usize,
    deterministic: bool,
    pool_nt: &ThreadPool,
    pool_1t: &ThreadPool,
) -> Result<M4PartitionBenchEntry> {
    let mut entries = Vec::new();
    let avx2 = is_avx2_available();
    run_m4_partition_suite(
        scale,
        repeats,
        deterministic,
        true,
        avx2,
        pool_nt,
        pool_1t,
        &mut entries,
    )?;
    entries
        .into_iter()
        .find(|e| e.benchmark == benchmark && e.variant == variant)
        .ok_or_else(|| ArborError::InvalidConfig {
            field: "perf_worker",
            reason: format!("unknown partition target '{benchmark}:{variant}'"),
        })
}

fn attach_m4_kernel_perf_stat(
    config: &M4BenchConfig,
    effective_threads: usize,
    effective_repeats: usize,
    hist_entries: &mut [M4KernelBenchEntry],
    part_entries: &mut [M4PartitionBenchEntry],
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

    for entry in hist_entries {
        let args = build_m4_worker_args(
            config,
            effective_threads,
            effective_repeats,
            format!("hist:{}:{}", entry.benchmark, entry.variant),
        );
        let outcome = run_monitored_command(&exe, &args, &opts)?;
        if !outcome.status.success() {
            return Err(ArborError::InvalidData {
                context: "attach_m4_kernel_perf_stat::hist",
                reason: format!(
                    "perf-worker hist:{}:{} failed ({}): {}",
                    entry.benchmark,
                    entry.variant,
                    outcome.status,
                    outcome.stderr.trim()
                ),
            });
        }
        entry.perf_stat = outcome.perf;
    }

    for entry in part_entries {
        let args = build_m4_worker_args(
            config,
            effective_threads,
            effective_repeats,
            format!("part:{}:{}", entry.benchmark, entry.variant),
        );
        let outcome = run_monitored_command(&exe, &args, &opts)?;
        if !outcome.status.success() {
            return Err(ArborError::InvalidData {
                context: "attach_m4_kernel_perf_stat::part",
                reason: format!(
                    "perf-worker part:{}:{} failed ({}): {}",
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

// ============================================================================
// Suite 2: RowMajorMultiValBin vs ColWise Mode-Switching Crossover
// ============================================================================

struct Suite2Results {
    sweep: Vec<M4ModeSwitchingSweepEntry>,
    wide_sparse: M4ModeSwitchingWideSparseReport,
}

fn run_mode_switching_suite(
    config: &M4BenchConfig,
    scale: M4Scale,
    repeats: usize,
    pool_nt: &ThreadPool,
    pool_1t: &ThreadPool,
) -> Result<Suite2Results> {
    let (n_rows, feat_counts, n_trees, num_leaves): (usize, &[usize], u32, u32) = match scale {
        // `8_192 >= ROW_WISE_AUTO_MIN_ROWS (4_096)` ensures `Auto` genuinely materializes
        // `RowMajorMultiValBin` for `F = 4` (`<= 48 KiB` L1d) and allocates `0 B` for `F in {16, 64}` even in smoke!
        M4Scale::Smoke => (8_192, &[4, 16, 64], 5, 15),
        M4Scale::Standard => (40_000, &[4, 8, 16, 32, 64], 15, 31),
        M4Scale::Full => (1_000_000, &[4, 8, 16, 32, 64, 128], 20, 63),
    };

    let threads = pool_nt.num_threads();
    let mut sweep = Vec::with_capacity(feat_counts.len());

    for &n_features in feat_counts {
        let dataset = generate_dense_crossover_dataset(
            n_rows,
            n_features,
            config.seed ^ (n_features as u64).wrapping_mul(0x9E37_79B9),
        )?;
        let view = RowMajorView::try_new(&dataset.features, dataset.n_rows, dataset.n_cols)?;
        let base_cfg = config.build_boosting_config(
            n_trees,
            num_leaves,
            255,
            dataset.n_rows,
            threads,
            ParallelMode::Auto,
            false,
            0.0,
        );
        let (qds, mappers) = QuantizedDataset::from_row_major_f32(
            view,
            &dataset.feature_kinds,
            &base_cfg.binning,
            &base_cfg.determinism,
            pool_nt,
        )?;
        let layout = qds.build_leaf_hist_layout()?;
        let slot_hist_bytes = layout
            .total_padded_bins()
            .saturating_mul(core::mem::size_of::<HistBin>() + core::mem::size_of::<u32>());
        let n_exec_groups = qds.execution_groups().len();

        // Measure standalone `RowMajorMultiValBin` materialization time.
        let mut build_ms_samples = Vec::with_capacity(repeats);
        let mut rm_bytes_direct = 0usize;
        for _ in 0..repeats {
            let t0 = Instant::now();
            let rm =
                qds.build_row_major_bin(&layout, base_cfg.binning.sparse_threshold, pool_nt)?;
            let dt = t0.elapsed().as_secs_f64() * 1000.0;
            rm_bytes_direct = rm.storage_bytes();
            black_box(rm_bytes_direct);
            build_ms_samples.push(dt);
        }
        let row_major_build_ms = median_f64(&mut build_ms_samples)?;

        // Inspect workspace materialization for all three `ParallelMode`s.
        let cfg_col = config.build_boosting_config(
            n_trees,
            num_leaves,
            255,
            dataset.n_rows,
            threads,
            ParallelMode::ForceColWise,
            false,
            0.0,
        );
        let cfg_row = config.build_boosting_config(
            n_trees,
            num_leaves,
            255,
            dataset.n_rows,
            threads,
            ParallelMode::ForceRowWise,
            false,
            0.0,
        );
        let cfg_auto = config.build_boosting_config(
            n_trees,
            num_leaves,
            255,
            dataset.n_rows,
            threads,
            ParallelMode::Auto,
            false,
            0.0,
        );

        let ws_col = GbdtWorkspace::try_new(&cfg_col, &qds, &mappers, pool_nt)?;
        let ws_row = GbdtWorkspace::try_new(&cfg_row, &qds, &mappers, pool_nt)?;
        let ws_auto = GbdtWorkspace::try_new(&cfg_auto, &qds, &mappers, pool_nt)?;

        let col_wise_row_major_bytes = ws_col.row_major_storage_bytes();
        let row_wise_row_major_bytes = ws_row.row_major_storage_bytes();
        let auto_has_row_major_bin = ws_auto.has_row_major_bin();
        let auto_row_major_bytes = ws_auto.row_major_storage_bytes();

        let expected_auto = if config.deterministic {
            threads > 1
                && n_rows >= ROW_WISE_AUTO_MIN_ROWS
                && slot_hist_bytes <= ROW_WISE_L1D_HIST_BYTES
                && n_exec_groups > 0
                && n_exec_groups <= ROW_WISE_MAX_AUTO_GROUPS
                && n_features <= ROW_WISE_MAX_AUTO_GROUPS
        } else {
            let max_nondet_groups = (2 * threads).max(ROW_WISE_MAX_AUTO_GROUPS);
            threads > 1
                && n_rows >= ROW_WISE_AUTO_MIN_ROWS
                && slot_hist_bytes <= ROW_WISE_MAX_HIST_BYTES
                && (slot_hist_bytes <= ROW_WISE_L1D_HIST_BYTES || n_exec_groups < threads)
                && n_exec_groups > 0
                && n_exec_groups <= max_nondet_groups
                && n_features <= max_nondet_groups
        };
        let auto_cost_model_verified = !ws_col.has_row_major_bin()
            && col_wise_row_major_bytes == 0
            && ws_row.has_row_major_bin()
            && row_wise_row_major_bytes == rm_bytes_direct
            && auto_has_row_major_bin == expected_auto
            && if auto_has_row_major_bin {
                auto_row_major_bytes == rm_bytes_direct
            } else {
                auto_row_major_bytes == 0
            };
        if !auto_cost_model_verified {
            return Err(ArborError::InvalidData {
                context: "run_mode_switching_suite::cost_model",
                reason: format!(
                    "F={n_features} (threads={threads}, slot_hist_bytes={slot_hist_bytes}, groups={n_exec_groups}): expected auto_has_row_major_bin={expected_auto}, got {auto_has_row_major_bin} (bytes={auto_row_major_bytes})"
                ),
            });
        }
        drop((ws_col, ws_row, ws_auto));

        // Time boosting across `ForceColWise`, `ForceRowWise`, and `Auto` on `NT`.
        let fit_opts = FitOptions::new().with_feature_kinds(&dataset.feature_kinds);
        let (col_wise_fit_ms, model_col) = time_repeated_fit(
            &cfg_col,
            &qds,
            &mappers,
            &dataset.targets,
            fit_opts,
            pool_nt,
            repeats,
        )?;
        let (row_wise_fit_ms, model_row) = time_repeated_fit(
            &cfg_row,
            &qds,
            &mappers,
            &dataset.targets,
            fit_opts,
            pool_nt,
            repeats,
        )?;
        let (auto_fit_ms, model_auto) = time_repeated_fit(
            &cfg_auto,
            &qds,
            &mappers,
            &dataset.targets,
            fit_opts,
            pool_nt,
            repeats,
        )?;

        // Predict subset (up to 4,096 rows) for bitwise prediction verification & checksum.
        let pred_rows = n_rows.min(4_096);
        let pred_view = RowMajorView::try_new(
            &dataset.features[..pred_rows * n_features],
            pred_rows,
            n_features,
        )?;
        let mut p_col = vec![0.0f64; pred_rows];
        let mut p_row = vec![0.0f64; pred_rows];
        let mut p_auto = vec![0.0f64; pred_rows];
        model_col.predict_row_major_f32_into(pred_view, &mut p_col, pool_nt)?;
        model_row.predict_row_major_f32_into(pred_view, &mut p_row, pool_nt)?;
        model_auto.predict_row_major_f32_into(pred_view, &mut p_auto, pool_nt)?;

        let mut checked_1t_trees = 0usize;
        let bit_exact_all_modes_and_threads = if config.deterministic {
            // `Auto` must match its active thread-count-independent deterministic family
            // (`ForceRowWise` when `auto_row_wise_family`, `ForceColWise` otherwise) at `0` ULP,
            // including under `--threads 1` where `1T` skips `RowMajorMultiValBin` allocation.
            let auto_row_wise_family = n_rows >= ROW_WISE_AUTO_MIN_ROWS
                && slot_hist_bytes <= ROW_WISE_L1D_HIST_BYTES
                && n_exec_groups > 0
                && n_exec_groups <= ROW_WISE_MAX_AUTO_GROUPS
                && n_features <= ROW_WISE_MAX_AUTO_GROUPS;
            let (expected_family_label, expected_family_model, expected_family_preds) =
                if auto_row_wise_family {
                    ("ForceRowWise", &model_row, &p_row)
                } else {
                    ("ForceColWise", &model_col, &p_col)
                };
            if expected_family_model.ensemble().base_scores() != model_auto.ensemble().base_scores()
                || expected_family_model.ensemble().flat_trees().unwrap()
                    != model_auto.ensemble().flat_trees().unwrap()
            {
                return Err(ArborError::InvalidData {
                    context: "run_mode_switching_suite::0ulp",
                    reason: format!("F={n_features}: {expected_family_label} != Auto ensemble"),
                });
            }
            assert_f64_slice_bit_exact(
                "mode_switching::family_vs_auto",
                expected_family_preds,
                &p_auto,
            )?;

            // Cross-mode `ForceColWise` vs `ForceRowWise` numerical parity.
            let cross_parity = compute_parity(&p_col, &p_row)?;
            let rmse_col = eval_regression_metrics(&dataset.targets[..pred_rows], &p_col)?.rmse;
            let rmse_row = eval_regression_metrics(&dataset.targets[..pred_rows], &p_row)?.rmse;
            let rel_rmse_diff = (rmse_col - rmse_row).abs() / rmse_col.max(1e-12);
            if !cross_parity.max_abs_diff.is_finite()
                || (cross_parity.max_abs_diff > 1e-12 && rel_rmse_diff > 1e-3)
            {
                return Err(ArborError::InvalidData {
                    context: "run_mode_switching_suite::cross_mode_parity",
                    reason: format!(
                        "F={n_features}: ForceColWise vs ForceRowWise parity exceeded tolerance (max_abs_diff={:.3e}, rel_rmse_diff={rel_rmse_diff:.3e})",
                        cross_parity.max_abs_diff
                    ),
                });
            }

            // Cross-check `1T == NT` at `0` ULP within EACH mode (all trees in smoke/standard,
            // up to 3 trees in full).
            let check_trees = match scale {
                M4Scale::Smoke | M4Scale::Standard => n_trees,
                M4Scale::Full => n_trees.min(3),
            };
            let check_n = check_trees as usize;
            for (mode, model_nt) in [
                (ParallelMode::ForceColWise, &model_col),
                (ParallelMode::ForceRowWise, &model_row),
                (ParallelMode::Auto, &model_auto),
            ] {
                let cfg_1t = config.build_boosting_config(
                    check_trees,
                    num_leaves,
                    255,
                    dataset.n_rows,
                    1,
                    mode,
                    false,
                    0.0,
                );
                let booster_1t = GbdtBooster::new(cfg_1t)?;
                let model_1t = booster_1t.fit_quantized_with_pool(
                    &qds,
                    &mappers,
                    &dataset.targets,
                    fit_opts,
                    pool_1t,
                )?;
                if model_nt.ensemble().base_scores() != model_1t.ensemble().base_scores()
                    || model_nt.ensemble().flat_trees().unwrap().get(..check_n)
                        != Some(model_1t.ensemble().flat_trees().unwrap())
                {
                    return Err(ArborError::InvalidData {
                        context: "run_mode_switching_suite::1t_vs_nt",
                        reason: format!(
                            "F={n_features} mode={mode:?}: 1T != {threads}T ensemble divergence over {check_n} trees"
                        ),
                    });
                }
            }
            checked_1t_trees = check_n;
            true
        } else {
            false
        };

        let checksum_u64 = checksum_f64_slice(&p_auto);
        sweep.push(M4ModeSwitchingSweepEntry {
            n_rows,
            n_features,
            num_bins: 255,
            n_trees,
            num_leaves,
            threads,
            slot_hist_bytes,
            row_major_build_ms,
            col_wise_row_major_bytes,
            row_wise_row_major_bytes,
            auto_has_row_major_bin,
            auto_row_major_bytes,
            auto_cost_model_verified,
            col_wise_fit_ms,
            row_wise_fit_ms,
            auto_fit_ms,
            row_vs_col_speedup: col_wise_fit_ms / row_wise_fit_ms.max(1e-9),
            auto_vs_col_speedup: col_wise_fit_ms / auto_fit_ms.max(1e-9),
            bit_exact_all_modes_and_threads,
            checked_1t_trees,
            checksum_u64,
            checksum_hex: format!("0x{checksum_u64:016x}"),
        });
    }

    // Wide sparse (`WideSparseEfb`): verify `Auto` chooses `ColWise` (`0 B` `RowMajorMultiValBin`)
    // and measure EFB `on` vs `off` speedup.
    let wide_sparse = run_mode_switching_wide_sparse(config, scale, repeats, pool_nt)?;

    Ok(Suite2Results { sweep, wide_sparse })
}

fn run_mode_switching_wide_sparse(
    config: &M4BenchConfig,
    scale: M4Scale,
    repeats: usize,
    pool_nt: &ThreadPool,
) -> Result<M4ModeSwitchingWideSparseReport> {
    // In smoke use `4_096 x 400` so `n_rows >= ROW_WISE_AUTO_MIN_ROWS` AND `slot_hist_bytes > 256 KiB`
    // (`Auto` truly rejects row-wise via the L1-dTLB / group-count cost model, not row count!).
    let (n_rows, n_cols, n_trees, num_leaves) = match scale {
        M4Scale::Smoke => (4_096, 400, 5, 15),
        M4Scale::Standard => (40_000, 400, 15, 31),
        M4Scale::Full => (200_000, 1_000, 20, 63),
    };
    let spec = SyntheticSpec {
        kind: WorkloadKind::WideSparseEfb,
        scale: scale.into(),
        n_rows,
        n_cols,
        seed: config.seed ^ 0xEFB2,
    };
    let dataset = spec.generate()?;
    let view = RowMajorView::try_new(&dataset.features, dataset.n_rows, dataset.n_cols)?;
    let fit_opts = FitOptions::new().with_feature_kinds(&dataset.feature_kinds);
    let threads = pool_nt.num_threads();

    let cfg_unb = config.build_boosting_config(
        n_trees,
        num_leaves,
        255,
        dataset.n_rows,
        threads,
        ParallelMode::Auto,
        false,
        0.0,
    );
    let cfg_lossless = config.build_boosting_config(
        n_trees,
        num_leaves,
        255,
        dataset.n_rows,
        threads,
        ParallelMode::Auto,
        true,
        0.0,
    );
    let cfg_lossy = config.build_boosting_config(
        n_trees,
        num_leaves,
        255,
        dataset.n_rows,
        threads,
        ParallelMode::Auto,
        true,
        1e-4,
    );

    let (qds_unb, mappers_unb) = QuantizedDataset::from_row_major_f32(
        view,
        &dataset.feature_kinds,
        &cfg_unb.binning,
        &cfg_unb.determinism,
        pool_nt,
    )?;
    let (qds_lossless, mappers_lossless) = QuantizedDataset::from_row_major_f32(
        view,
        &dataset.feature_kinds,
        &cfg_lossless.binning,
        &cfg_lossless.determinism,
        pool_nt,
    )?;
    let (qds_lossy, mappers_lossy) = QuantizedDataset::from_row_major_f32(
        view,
        &dataset.feature_kinds,
        &cfg_lossy.binning,
        &cfg_lossy.determinism,
        pool_nt,
    )?;

    let slot_bytes = |q: &QuantizedDataset| -> Result<usize> {
        Ok(q.build_leaf_hist_layout()?
            .total_padded_bins()
            .saturating_mul(core::mem::size_of::<HistBin>() + core::mem::size_of::<u32>()))
    };
    let unbundled_slot_hist_bytes = slot_bytes(&qds_unb)?;
    let efb_lossless_slot_hist_bytes = slot_bytes(&qds_lossless)?;
    let efb_lossy_slot_hist_bytes = slot_bytes(&qds_lossy)?;

    let ws_unb = GbdtWorkspace::try_new(&cfg_unb, &qds_unb, &mappers_unb, pool_nt)?;
    let ws_lossless =
        GbdtWorkspace::try_new(&cfg_lossless, &qds_lossless, &mappers_lossless, pool_nt)?;
    let ws_lossy = GbdtWorkspace::try_new(&cfg_lossy, &qds_lossy, &mappers_lossy, pool_nt)?;

    let unbundled_auto_has_row_major_bin = ws_unb.has_row_major_bin();
    let efb_lossless_auto_has_row_major_bin = ws_lossless.has_row_major_bin();
    let efb_lossy_auto_has_row_major_bin = ws_lossy.has_row_major_bin();
    let unbundled_row_major_bytes = ws_unb.row_major_storage_bytes();
    let efb_lossless_row_major_bytes = ws_lossless.row_major_storage_bytes();
    let efb_lossy_row_major_bytes = ws_lossy.row_major_storage_bytes();

    let auto_zero_row_major_verified = !unbundled_auto_has_row_major_bin
        && !efb_lossless_auto_has_row_major_bin
        && !efb_lossy_auto_has_row_major_bin
        && unbundled_row_major_bytes == 0
        && efb_lossless_row_major_bytes == 0
        && efb_lossy_row_major_bytes == 0;
    if !auto_zero_row_major_verified {
        return Err(ArborError::InvalidData {
            context: "run_mode_switching_wide_sparse",
            reason: format!(
                "expected Auto to select ColWise (0 B RowMajorMultiValBin) on WideSparseEfb, got bytes=({unbundled_row_major_bytes}, {efb_lossless_row_major_bytes}, {efb_lossy_row_major_bytes})"
            ),
        });
    }
    drop((ws_unb, ws_lossless, ws_lossy));

    let (unbundled_fit_ms, model_unb) = time_repeated_fit(
        &cfg_unb,
        &qds_unb,
        &mappers_unb,
        &dataset.targets,
        fit_opts,
        pool_nt,
        repeats,
    )?;
    let (efb_lossless_fit_ms, model_lossless) = time_repeated_fit(
        &cfg_lossless,
        &qds_lossless,
        &mappers_lossless,
        &dataset.targets,
        fit_opts,
        pool_nt,
        repeats,
    )?;
    let (efb_lossy_fit_ms, model_lossy) = time_repeated_fit(
        &cfg_lossy,
        &qds_lossy,
        &mappers_lossy,
        &dataset.targets,
        fit_opts,
        pool_nt,
        repeats,
    )?;
    black_box(model_lossy.num_trees());

    let lossless_bit_exact_verified = if config.deterministic {
        if model_unb.ensemble().base_scores() != model_lossless.ensemble().base_scores()
            || model_unb.ensemble().flat_trees().unwrap()
                != model_lossless.ensemble().flat_trees().unwrap()
        {
            return Err(ArborError::InvalidData {
                context: "run_mode_switching_wide_sparse::lossless",
                reason: "WideSparseEfb unbundled != lossless EFB ensemble under deterministic=true"
                    .to_string(),
            });
        }
        true
    } else {
        false
    };

    Ok(M4ModeSwitchingWideSparseReport {
        n_rows,
        n_cols,
        n_trees,
        num_leaves,
        threads,
        unbundled_slot_hist_bytes,
        efb_lossless_slot_hist_bytes,
        efb_lossy_slot_hist_bytes,
        unbundled_auto_has_row_major_bin,
        efb_lossless_auto_has_row_major_bin,
        efb_lossy_auto_has_row_major_bin,
        unbundled_row_major_bytes,
        efb_lossless_row_major_bytes,
        efb_lossy_row_major_bytes,
        unbundled_exec_groups: qds_unb.execution_groups().len(),
        efb_lossless_exec_groups: qds_lossless.execution_groups().len(),
        efb_lossy_exec_groups: qds_lossy.execution_groups().len(),
        lossless_num_bundles: qds_lossless.num_bundles(),
        lossy_num_bundles: qds_lossy.num_bundles(),
        unbundled_storage_bytes: qds_unb.storage_bytes(),
        efb_lossless_storage_bytes: qds_lossless.storage_bytes(),
        efb_lossy_storage_bytes: qds_lossy.storage_bytes(),
        unbundled_fit_ms,
        efb_lossless_fit_ms,
        efb_lossy_fit_ms,
        efb_lossless_vs_unbundled_speedup: unbundled_fit_ms / efb_lossless_fit_ms.max(1e-9),
        efb_lossy_vs_unbundled_speedup: unbundled_fit_ms / efb_lossy_fit_ms.max(1e-9),
        lossless_bit_exact_verified,
        auto_zero_row_major_verified,
    })
}

fn time_repeated_fit(
    cfg: &BoostingConfig,
    qds: &QuantizedDataset,
    mappers: &arborsum_core::BinMappers,
    targets: &[f32],
    fit_opts: FitOptions<'_>,
    pool: &ThreadPool,
    repeats: usize,
) -> Result<(f64, GbdtModel)> {
    let booster = GbdtBooster::new(cfg.clone())?;
    let mut times_ms = Vec::with_capacity(repeats);
    let mut last_model: Option<GbdtModel> = None;
    for _ in 0..repeats {
        let t0 = Instant::now();
        let model = booster.fit_quantized_with_pool(qds, mappers, targets, fit_opts, pool)?;
        let dt = t0.elapsed().as_secs_f64() * 1000.0;
        black_box(model.num_trees());
        times_ms.push(dt);
        last_model = Some(model);
    }
    let median_ms = median_f64(&mut times_ms)?;
    let model = last_model.ok_or_else(|| ArborError::InvalidData {
        context: "time_repeated_fit",
        reason: "repeats must be >= 1".to_string(),
    })?;
    Ok((median_ms, model))
}

// ============================================================================
// Suite 3: Flagship M4 C++ Differential Oracle Parity (`oracle-parity`)
// ============================================================================

#[allow(clippy::too_many_arguments)]
fn run_oracle_parity_suite(
    config: &M4BenchConfig,
    scale: M4Scale,
    effective_threads: usize,
    n_estimators: u32,
    lgb_bin: Option<&ResolvedBinary>,
    xgb_bin: Option<&ResolvedBinary>,
    can_collect_perf: bool,
    pool_nt: &ThreadPool,
    pool_1t: &ThreadPool,
) -> Result<Vec<M4WorkloadOracleReport>> {
    let has_external = lgb_bin.is_some() || xgb_bin.is_some();
    let work_guard = if has_external {
        Some(M4WorkDirHandle::prepare(config.work_dir.as_deref())?)
    } else {
        None
    };

    let mut reports = Vec::with_capacity(config.workloads.len());
    for &wl in &config.workloads {
        reports.push(run_single_m4_oracle_workload(
            wl,
            config,
            scale,
            effective_threads,
            n_estimators,
            lgb_bin,
            xgb_bin,
            can_collect_perf,
            work_guard.as_ref().map(M4WorkDirHandle::path),
            pool_nt,
            pool_1t,
        )?);
    }
    Ok(reports)
}

#[allow(clippy::too_many_arguments)]
fn run_single_m4_oracle_workload(
    wl: M4OracleWorkload,
    config: &M4BenchConfig,
    scale: M4Scale,
    effective_threads: usize,
    n_estimators: u32,
    lgb_bin: Option<&ResolvedBinary>,
    xgb_bin: Option<&ResolvedBinary>,
    can_collect_perf: bool,
    root_work_dir: Option<&Path>,
    pool_nt: &ThreadPool,
    pool_1t: &ThreadPool,
) -> Result<M4WorkloadOracleReport> {
    let t_gen = Instant::now();
    let dataset = generate_m4_oracle_dataset(wl, scale, config.seed)?;
    let generate_ms = t_gen.elapsed().as_secs_f64() * 1000.0;
    let checksum = dataset.checksum_u64();

    let train_rows = split_train_row_count(dataset.n_rows, config.train_fraction);
    let (train_ds, test_ds) = dataset.split_train_test(train_rows)?;

    let mut runs = Vec::new();
    let mut predictions_by_engine: BTreeMap<M4OracleEngine, Vec<f64>> = BTreeMap::new();
    let mut models_by_engine: BTreeMap<M4OracleEngine, GbdtModel> = BTreeMap::new();

    // 1. ArborSum engines for this flagship workload
    let arborsum_engines: &[M4OracleEngine] = match wl {
        M4OracleWorkload::DenseU4Lowcard => &[M4OracleEngine::ArborsumAuto],
        M4OracleWorkload::WideSparseEfb => &[
            M4OracleEngine::ArborsumUnbundled,
            M4OracleEngine::ArborsumEfbLossless,
            M4OracleEngine::ArborsumEfbLossy,
        ],
        M4OracleWorkload::LowFeatHighRow => &[
            M4OracleEngine::ArborsumAuto,
            M4OracleEngine::ArborsumColwise,
        ],
    };

    for &engine in arborsum_engines {
        let (mut metrics, preds, model) = run_arborsum_m4_engine(
            wl,
            engine,
            scale,
            effective_threads,
            n_estimators,
            &train_ds,
            &test_ds,
            config,
            pool_nt,
            pool_1t,
        )?;
        if can_collect_perf {
            let (perf_stat, worker_rss) =
                collect_arborsum_m4_oracle_perf_stat(config, effective_threads, wl, engine)?;
            metrics.perf_stat = perf_stat;
            if worker_rss.is_some() {
                metrics.peak_rss_kb = worker_rss;
            }
        }
        predictions_by_engine.insert(engine, preds);
        models_by_engine.insert(engine, model);
        runs.push(M4OracleEngineReport {
            engine,
            outcome: M4OracleRunStatus::Completed(Box::new(metrics)),
        });
    }

    // Internal flagship invariance checks (strict 0-ULP under `deterministic = true`)
    let internal_bit_exact_verified = match wl {
        M4OracleWorkload::DenseU4Lowcard => true,
        M4OracleWorkload::WideSparseEfb => {
            if config.deterministic {
                if let (Some(m_unb), Some(m_l0), Some(p_unb), Some(p_l0)) = (
                    models_by_engine.get(&M4OracleEngine::ArborsumUnbundled),
                    models_by_engine.get(&M4OracleEngine::ArborsumEfbLossless),
                    predictions_by_engine.get(&M4OracleEngine::ArborsumUnbundled),
                    predictions_by_engine.get(&M4OracleEngine::ArborsumEfbLossless),
                ) {
                    if m_unb.ensemble().flat_trees().unwrap()
                        != m_l0.ensemble().flat_trees().unwrap()
                    {
                        return Err(ArborError::InvalidData {
                            context: "run_single_m4_oracle_workload::wide_sparse_efb",
                            reason: "Unbundled != Lossless EFB ensemble under deterministic=true"
                                .to_string(),
                        });
                    }
                    assert_f64_slice_bit_exact(
                        "oracle::wide_sparse_efb_unb_vs_lossless",
                        p_unb,
                        p_l0,
                    )?;
                }
                true
            } else {
                true
            }
        }
        M4OracleWorkload::LowFeatHighRow => {
            if config.deterministic {
                if let (Some(p_auto), Some(p_col)) = (
                    predictions_by_engine.get(&M4OracleEngine::ArborsumAuto),
                    predictions_by_engine.get(&M4OracleEngine::ArborsumColwise),
                ) {
                    let parity = compute_parity(p_auto, p_col)?;
                    let rmse_auto = eval_regression_metrics(&test_ds.targets, p_auto)?.rmse;
                    let rmse_col = eval_regression_metrics(&test_ds.targets, p_col)?.rmse;
                    let rel_rmse = (rmse_auto - rmse_col).abs() / rmse_col.max(1e-12);
                    if !parity.max_abs_diff.is_finite()
                        || (parity.max_abs_diff > 1e-12 && rel_rmse > 1e-3)
                    {
                        return Err(ArborError::InvalidData {
                            context: "run_single_m4_oracle_workload::low_feat_high_row",
                            reason: format!(
                                "Auto vs ForceColWise parity exceeded tolerance under deterministic=true (max_abs_diff={:.3e}, rel_rmse={rel_rmse:.3e})",
                                parity.max_abs_diff
                            ),
                        });
                    }
                }
                true
            } else {
                true
            }
        }
    };

    // 2. Shared CSV serialization only when at least one external C++ oracle binary is present.
    let mut csv_write_ms = 0.0f64;
    let mut wl_paths: Option<(PathBuf, PathBuf, PathBuf)> = None;
    if let Some(root_dir) = root_work_dir {
        let wl_dir = root_dir.join(wl.slug());
        std::fs::create_dir_all(&wl_dir).map_err(|err| ArborError::Io {
            context: "run_single_m4_oracle_workload",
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

    // 3. LightGBM engines (`lightgbm-col`, `lightgbm-row`, plus `lightgbm-col-nobundle` on EFB)
    let mut lgb_variants = vec![
        (M4OracleEngine::LightgbmCol, true, true),
        (M4OracleEngine::LightgbmRow, false, true),
    ];
    if matches!(wl, M4OracleWorkload::WideSparseEfb) {
        lgb_variants.insert(1, (M4OracleEngine::LightgbmColNoBundle, true, false));
    }

    for (engine, force_col_wise, enable_bundle) in lgb_variants {
        match (lgb_bin, &wl_paths) {
            (Some(bin), Some((wl_dir, train_csv, test_csv))) => {
                let (metrics, preds) = run_lightgbm_m4_engine(
                    &bin.path,
                    engine,
                    force_col_wise,
                    enable_bundle,
                    wl.max_bin(),
                    effective_threads,
                    n_estimators,
                    &train_ds,
                    &test_ds,
                    train_csv,
                    test_csv,
                    wl_dir,
                    config,
                    can_collect_perf,
                )?;
                predictions_by_engine.insert(engine, preds);
                runs.push(M4OracleEngineReport {
                    engine,
                    outcome: M4OracleRunStatus::Completed(Box::new(metrics)),
                });
            }
            _ => {
                runs.push(M4OracleEngineReport {
                    engine,
                    outcome: M4OracleRunStatus::Skipped {
                        reason: format!(
                            "{ENV_LIGHTGBM_BIN} not set and '{DEFAULT_LIGHTGBM_EXE}' not found on PATH"
                        ),
                    },
                });
            }
        }
    }

    // 4. XGBoost (`xgboost-lossguide`)
    match (xgb_bin, &wl_paths) {
        (Some(bin), Some((wl_dir, train_csv, test_csv))) => {
            let (metrics, preds) = run_xgb_m4_engine(
                &bin.path,
                wl.max_bin(),
                effective_threads,
                n_estimators,
                &test_ds,
                train_csv,
                test_csv,
                wl_dir,
                config,
                can_collect_perf,
            )?;
            predictions_by_engine.insert(M4OracleEngine::XgboostLossguide, preds);
            runs.push(M4OracleEngineReport {
                engine: M4OracleEngine::XgboostLossguide,
                outcome: M4OracleRunStatus::Completed(Box::new(metrics)),
            });
        }
        _ => {
            runs.push(M4OracleEngineReport {
                engine: M4OracleEngine::XgboostLossguide,
                outcome: M4OracleRunStatus::Skipped {
                    reason: format!(
                        "{ENV_XGBOOST_BIN} not set and '{DEFAULT_XGBOOST_EXE}' not found on PATH"
                    ),
                },
            });
        }
    }

    // 5. Pairwise cross-engine numerical parity diagnostics
    let candidate_pairs: &[(M4OracleEngine, M4OracleEngine)] = match wl {
        M4OracleWorkload::DenseU4Lowcard => &[
            (M4OracleEngine::ArborsumAuto, M4OracleEngine::LightgbmCol),
            (M4OracleEngine::ArborsumAuto, M4OracleEngine::LightgbmRow),
            (
                M4OracleEngine::ArborsumAuto,
                M4OracleEngine::XgboostLossguide,
            ),
            (
                M4OracleEngine::LightgbmCol,
                M4OracleEngine::XgboostLossguide,
            ),
        ],
        M4OracleWorkload::WideSparseEfb => &[
            (
                M4OracleEngine::ArborsumUnbundled,
                M4OracleEngine::ArborsumEfbLossless,
            ),
            (
                M4OracleEngine::ArborsumUnbundled,
                M4OracleEngine::ArborsumEfbLossy,
            ),
            (
                M4OracleEngine::ArborsumEfbLossy,
                M4OracleEngine::LightgbmCol,
            ),
            (
                M4OracleEngine::ArborsumEfbLossy,
                M4OracleEngine::LightgbmColNoBundle,
            ),
            (
                M4OracleEngine::ArborsumEfbLossy,
                M4OracleEngine::LightgbmRow,
            ),
            (
                M4OracleEngine::ArborsumEfbLossy,
                M4OracleEngine::XgboostLossguide,
            ),
            (
                M4OracleEngine::LightgbmCol,
                M4OracleEngine::XgboostLossguide,
            ),
        ],
        M4OracleWorkload::LowFeatHighRow => &[
            (
                M4OracleEngine::ArborsumAuto,
                M4OracleEngine::ArborsumColwise,
            ),
            (M4OracleEngine::ArborsumAuto, M4OracleEngine::LightgbmCol),
            (M4OracleEngine::ArborsumAuto, M4OracleEngine::LightgbmRow),
            (
                M4OracleEngine::ArborsumAuto,
                M4OracleEngine::XgboostLossguide,
            ),
            (
                M4OracleEngine::LightgbmRow,
                M4OracleEngine::XgboostLossguide,
            ),
        ],
    };

    let mut parity = Vec::new();
    for &(lhs_engine, rhs_engine) in candidate_pairs {
        if let (Some(lhs), Some(rhs)) = (
            predictions_by_engine.get(&lhs_engine),
            predictions_by_engine.get(&rhs_engine),
        ) {
            let metrics = compute_parity(lhs, rhs)?;
            parity.push(M4ParityComparisonReport {
                lhs_engine,
                rhs_engine,
                metrics,
            });
        }
    }

    Ok(M4WorkloadOracleReport {
        workload: wl.slug().to_string(),
        task: "regression".to_string(),
        scale: scale.slug().to_string(),
        seed: config.seed,
        max_bin: wl.max_bin(),
        n_rows: dataset.n_rows,
        n_train: train_ds.n_rows,
        n_test: test_ds.n_rows,
        n_cols: dataset.n_cols,
        dataset_checksum_hex: format!("0x{checksum:016x}"),
        generate_ms,
        csv_write_ms,
        internal_bit_exact_verified,
        runs,
        parity,
    })
}

fn arborsum_engine_params(
    wl: M4OracleWorkload,
    engine: M4OracleEngine,
) -> Result<(ParallelMode, bool, f64)> {
    match (wl, engine) {
        (M4OracleWorkload::DenseU4Lowcard, M4OracleEngine::ArborsumAuto) => {
            Ok((ParallelMode::Auto, false, 0.0))
        }
        (M4OracleWorkload::WideSparseEfb, M4OracleEngine::ArborsumUnbundled) => {
            Ok((ParallelMode::Auto, false, 0.0))
        }
        (M4OracleWorkload::WideSparseEfb, M4OracleEngine::ArborsumEfbLossless) => {
            Ok((ParallelMode::Auto, true, 0.0))
        }
        (M4OracleWorkload::WideSparseEfb, M4OracleEngine::ArborsumEfbLossy) => {
            Ok((ParallelMode::Auto, true, 1e-4))
        }
        (M4OracleWorkload::LowFeatHighRow, M4OracleEngine::ArborsumAuto) => {
            Ok((ParallelMode::Auto, false, 0.0))
        }
        (M4OracleWorkload::LowFeatHighRow, M4OracleEngine::ArborsumColwise) => {
            Ok((ParallelMode::ForceColWise, false, 0.0))
        }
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
fn run_arborsum_m4_engine(
    wl: M4OracleWorkload,
    engine: M4OracleEngine,
    scale: M4Scale,
    effective_threads: usize,
    n_estimators: u32,
    train_ds: &SyntheticDataset,
    test_ds: &SyntheticDataset,
    config: &M4BenchConfig,
    pool_nt: &ThreadPool,
    pool_1t: &ThreadPool,
) -> Result<(M4OracleRunMetrics, Vec<f64>, GbdtModel)> {
    let (parallel_mode, enable_efb, conflict_rate) = arborsum_engine_params(wl, engine)?;
    let boost_cfg = config.build_boosting_config(
        n_estimators,
        config.num_leaves,
        wl.max_bin(),
        train_ds.n_rows,
        effective_threads,
        parallel_mode,
        enable_efb,
        conflict_rate,
    );
    let train_view = RowMajorView::try_new(&train_ds.features, train_ds.n_rows, train_ds.n_cols)?;
    let test_view = RowMajorView::try_new(&test_ds.features, test_ds.n_rows, test_ds.n_cols)?;
    let fit_opts = FitOptions::new().with_feature_kinds(&train_ds.feature_kinds);

    // Phase 1: Quantization (+ EFB coloring when enabled)
    let t_quant = Instant::now();
    let (qds, mappers) = QuantizedDataset::from_row_major_f32(
        train_view,
        &train_ds.feature_kinds,
        &boost_cfg.binning,
        &boost_cfg.determinism,
        pool_nt,
    )?;
    let quantize_ms = t_quant.elapsed().as_secs_f64() * 1000.0;

    // Inspect workspace `RowMajorMultiValBin` footprint once.
    let ws_probe = GbdtWorkspace::try_new(&boost_cfg, &qds, &mappers, pool_nt)?;
    let row_major_storage_bytes = ws_probe.row_major_storage_bytes();
    drop(ws_probe);

    // Verify flagship storage properties
    let dense_u4_columns = qds.columns().iter().filter(|c| c.is_dense_u4()).count();
    if matches!(wl, M4OracleWorkload::DenseU4Lowcard) && dense_u4_columns != train_ds.n_cols {
        return Err(ArborError::InvalidData {
            context: "run_arborsum_m4_engine::dense_u4_lowcard",
            reason: format!(
                "expected all {} columns to use DenseU4, got {dense_u4_columns}",
                train_ds.n_cols
            ),
        });
    }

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
            M4Scale::Smoke => n_estimators,
            M4Scale::Standard => n_estimators.min(10),
            M4Scale::Full => n_estimators.min(3),
        };
        let owned_alt_pool = if effective_threads == 1 {
            Some(ThreadPool::with_spin_iters(2, config.spin_iters)?)
        } else {
            None
        };
        let alt_pool = owned_alt_pool.as_ref().unwrap_or(pool_1t);
        let alt_threads = alt_pool.num_threads();

        let alt_cfg = config.build_boosting_config(
            check_trees,
            config.num_leaves,
            wl.max_bin(),
            train_ds.n_rows,
            alt_threads,
            parallel_mode,
            enable_efb,
            conflict_rate,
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
                context: "run_arborsum_m4_engine::determinism",
                reason: format!(
                    "{}/{}: quantization diverged between {effective_threads}T and {alt_threads}T",
                    wl.slug(),
                    engine.slug()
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
            || model.ensemble().flat_trees().unwrap().get(..check_n)
                != Some(alt_model.ensemble().flat_trees().unwrap())
        {
            return Err(ArborError::InvalidData {
                context: "run_arborsum_m4_engine::determinism",
                reason: format!(
                    "{}/{}: ensemble diverged between {effective_threads}T and {alt_threads}T over {check_n} trees",
                    wl.slug(),
                    engine.slug()
                ),
            });
        }
        (Some(true), Some(check_n))
    } else {
        (None, None)
    };

    let eval = GroundTruthEval::Regression(eval_regression_metrics(&test_ds.targets, &preds)?);
    let total_leaves: usize = model
        .ensemble()
        .flat_trees()
        .unwrap()
        .iter()
        .map(|t| t.num_leaves() as usize)
        .sum();

    Ok((
        M4OracleRunMetrics {
            quantize_ms: Some(quantize_ms),
            boost_ms: Some(boost_ms),
            train_total_ms,
            predict_ms,
            peak_rss_kb: read_self_peak_rss_kb(),
            eval,
            num_trees: Some(model.num_trees()),
            total_leaves: Some(total_leaves),
            quantized_storage_bytes: Some(qds.storage_bytes()),
            row_major_storage_bytes: Some(row_major_storage_bytes),
            dense_u4_columns: Some(dense_u4_columns),
            num_bundles: Some(qds.num_bundles()),
            execution_groups: Some(qds.execution_groups().len()),
            determinism_1t_vs_nt_verified: det_verified,
            determinism_checked_trees: det_checked_trees,
            xgb_phases: None,
            perf_stat: None,
        },
        preds,
        model,
    ))
}

fn collect_arborsum_m4_oracle_perf_stat(
    config: &M4BenchConfig,
    effective_threads: usize,
    wl: M4OracleWorkload,
    engine: M4OracleEngine,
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
    let args = build_m4_worker_args(
        config,
        effective_threads,
        config.effective_repeats(),
        format!("oracle:{}:{}", wl.slug(), engine.slug()),
    );
    let outcome = run_monitored_command(&exe, &args, &opts)?;
    if !outcome.status.success() {
        return Err(ArborError::InvalidData {
            context: "collect_arborsum_m4_oracle_perf_stat",
            reason: format!(
                "perf-worker oracle:{}:{} failed ({}): {}",
                wl.slug(),
                engine.slug(),
                outcome.status,
                outcome.stderr.trim()
            ),
        });
    }
    Ok((outcome.perf, outcome.peak_rss_kb))
}

fn build_m4_worker_args(
    config: &M4BenchConfig,
    effective_threads: usize,
    effective_repeats: usize,
    worker_spec: String,
) -> Vec<String> {
    let mut args = vec![
        "bench-m4".to_string(),
        "--scale".to_string(),
        config.effective_scale().slug().to_string(),
        "--seed".to_string(),
        config.seed.to_string(),
        "--threads".to_string(),
        effective_threads.to_string(),
        "--repeats".to_string(),
        effective_repeats.to_string(),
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
        worker_spec,
    ];
    if config.is_smoke() {
        args.push("--smoke".to_string());
    }
    args
}

#[allow(clippy::too_many_arguments)]
fn run_lightgbm_m4_engine(
    lgb_bin: &Path,
    engine: M4OracleEngine,
    force_col_wise: bool,
    enable_bundle: bool,
    max_bin: u16,
    effective_threads: usize,
    n_estimators: u32,
    train_ds: &SyntheticDataset,
    test_ds: &SyntheticDataset,
    train_csv: &Path,
    test_csv: &Path,
    wl_dir: &Path,
    cfg: &M4BenchConfig,
    perf_active: bool,
) -> Result<(M4OracleRunMetrics, Vec<f64>)> {
    let tag = engine.slug().replace('-', "_");
    let model_path = wl_dir.join(format!("{tag}_model.txt"));
    let pred_path = wl_dir.join(format!("{tag}_pred.txt"));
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
        "objective=regression".to_string(),
        format!("num_iterations={n_estimators}"),
        format!("learning_rate={}", cfg.learning_rate),
        format!("max_bin={max_bin}"),
        "min_data_in_bin=1".to_string(),
        format!("bin_construct_sample_cnt={bin_sample_cnt}"),
        format!("enable_bundle={enable_bundle}"),
        "feature_pre_filter=false".to_string(),
        format!("num_leaves={}", cfg.num_leaves),
        "max_depth=-1".to_string(),
        "min_data_in_leaf=1".to_string(),
        "min_sum_hessian_in_leaf=1.0".to_string(),
        "lambda_l2=1.0".to_string(),
        "lambda_l1=0.0".to_string(),
        "min_gain_to_split=0.0".to_string(),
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
            context: "run_lightgbm_m4_engine::train",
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
            context: "run_lightgbm_m4_engine::predict",
            message: format!(
                "lightgbm ({tag} predict) exited with {}:\nstdout: {}\nstderr: {}",
                pred_out.status,
                truncate_diagnostic(&pred_out.stdout),
                truncate_diagnostic(&pred_out.stderr),
            ),
        });
    }

    let preds = read_predictions_file(&pred_path, test_ds.n_rows, 1, true)?;
    let eval = GroundTruthEval::Regression(eval_regression_metrics(&test_ds.targets, &preds)?);

    Ok((
        M4OracleRunMetrics {
            quantize_ms: None,
            boost_ms: None,
            train_total_ms: train_out.wall_ms,
            predict_ms: pred_out.wall_ms,
            peak_rss_kb: train_out.peak_rss_kb,
            eval,
            num_trees: None,
            total_leaves: None,
            quantized_storage_bytes: None,
            row_major_storage_bytes: None,
            dense_u4_columns: None,
            num_bundles: None,
            execution_groups: None,
            determinism_1t_vs_nt_verified: None,
            determinism_checked_trees: None,
            xgb_phases: None,
            perf_stat: train_out.perf,
        },
        preds,
    ))
}

#[allow(clippy::too_many_arguments)]
fn run_xgb_m4_engine(
    xgb_bin: &Path,
    max_bin: u16,
    effective_threads: usize,
    n_estimators: u32,
    test_ds: &SyntheticDataset,
    train_csv: &Path,
    test_csv: &Path,
    wl_dir: &Path,
    cfg: &M4BenchConfig,
    perf_active: bool,
) -> Result<(M4OracleRunMetrics, Vec<f64>)> {
    let pred_path = wl_dir.join("xgb_lossguide_pred.txt");
    let metrics_path = wl_dir.join("xgb_lossguide_metrics.json");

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
        "reg:squarederror".to_string(),
        "--n-estimators".to_string(),
        n_estimators.to_string(),
        "--learning-rate".to_string(),
        cfg.learning_rate.to_string(),
        "--max-bin".to_string(),
        max_bin.to_string(),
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
            context: "run_xgb_m4_engine",
            message: format!(
                "xgb_oracle (lossguide) exited with {}:\nstdout: {}\nstderr: {}",
                out.status,
                truncate_diagnostic(&out.stdout),
                truncate_diagnostic(&out.stderr),
            ),
        });
    }

    let preds = read_predictions_file(&pred_path, test_ds.n_rows, 1, true)?;
    let eval = GroundTruthEval::Regression(eval_regression_metrics(&test_ds.targets, &preds)?);
    let metrics_text = std::fs::read_to_string(&metrics_path).map_err(|err| ArborError::Io {
        context: "run_xgb_m4_engine::metrics_json",
        message: format!("failed to read '{}': {err}", metrics_path.display()),
    })?;
    let phases: XgbPhaseMetrics =
        serde_json::from_str(&metrics_text).map_err(|err| ArborError::InvalidData {
            context: "run_xgb_m4_engine::metrics_json",
            reason: format!("malformed xgb_oracle metrics JSON: {err}"),
        })?;
    let peak_rss_kb = u64::try_from(phases.peak_rss_kb).ok();

    Ok((
        M4OracleRunMetrics {
            quantize_ms: None,
            boost_ms: None,
            train_total_ms: phases.train_wall_ms,
            predict_ms: phases.predict_wall_ms,
            peak_rss_kb,
            eval,
            num_trees: None,
            total_leaves: None,
            quantized_storage_bytes: None,
            row_major_storage_bytes: None,
            dense_u4_columns: None,
            num_bundles: None,
            execution_groups: None,
            determinism_1t_vs_nt_verified: None,
            determinism_checked_trees: None,
            xgb_phases: Some(phases),
            perf_stat: out.perf,
        },
        preds,
    ))
}

// ============================================================================
// Deterministic Synthetic Generators for M4 Workloads & Kernels
// ============================================================================

fn generate_m4_oracle_dataset(
    wl: M4OracleWorkload,
    scale: M4Scale,
    seed: u64,
) -> Result<SyntheticDataset> {
    match wl {
        M4OracleWorkload::DenseU4Lowcard => {
            let n_rows = match scale {
                M4Scale::Smoke => 4_000,
                M4Scale::Standard => 100_000,
                M4Scale::Full => 1_000_000,
            };
            generate_dense_u4_lowcard_dataset(n_rows, 32, seed ^ 0x4001)
        }
        M4OracleWorkload::WideSparseEfb => {
            let (n_rows, n_cols) = match scale {
                M4Scale::Smoke => (2_000, 120),
                M4Scale::Standard => (40_000, 400),
                M4Scale::Full => (200_000, 1_000),
            };
            let spec = SyntheticSpec {
                kind: WorkloadKind::WideSparseEfb,
                scale: scale.into(),
                n_rows,
                n_cols,
                seed: seed ^ 0x4002,
            };
            spec.generate()
        }
        M4OracleWorkload::LowFeatHighRow => {
            // In smoke use `8_192` rows (`train_rows = 6_554 >= ROW_WISE_AUTO_MIN_ROWS (4_096)`)
            // and `8` features (`40 KiB <= ROW_WISE_L1D_HIST_BYTES (48 KiB)`)
            // so `Auto` genuinely materializes `RowMajorMultiValBin` even in `--smoke`.
            let n_rows = match scale {
                M4Scale::Smoke => 8_192,
                M4Scale::Standard => 100_000,
                M4Scale::Full => 1_000_000,
            };
            generate_dense_crossover_dataset(n_rows, 8, seed ^ 0x4003)
        }
    }
}

/// Generates a deterministic `n_rows x n_cols` low-cardinality ordinal regression dataset
/// where every feature takes 16 distinct integer-valued finite floats `0.0..=15.0` and
/// half of all columns have `most_freq_bin > 0` (`~35%` mode at bin `7`, `sparse_rate < 0.70`),
/// guaranteeing `DenseU4` (`0.50 B/row`) in ArborSum across 100% of columns.
fn generate_dense_u4_lowcard_dataset(
    n_rows: usize,
    n_cols: usize,
    seed: u64,
) -> Result<SyntheticDataset> {
    let mut rng = Xoshiro256PlusPlus::from_seed(seed);
    let mut features = vec![0.0f32; n_rows * n_cols];
    let mut targets = vec![0.0f32; n_rows];

    let mut weights = Vec::with_capacity(n_cols);
    for c in 0..n_cols {
        let h = SplitMix64::new(seed ^ ((c as u64 + 1) * 0x9E37_79B9)).next_u64();
        let w = ((h >> 11) as f64 / ((1u64 << 53) as f64) - 0.5) * 1.4;
        weights.push(w);
    }

    for (row, target_slot) in targets.iter_mut().enumerate() {
        let base = row * n_cols;
        let mut y = 0.0f64;
        let mut x0 = 0.0f64;
        let mut x1 = 0.0f64;
        let mut x2 = 0.0f64;

        for (col, &w) in weights.iter().enumerate() {
            let val_u16 = if row < 16 {
                row as u16
            } else {
                let u = rng.next_u64();
                // Odd columns have `most_freq_bin = 7 > 0` (35% density -> DenseU4, not sparse);
                // even columns have `most_freq_bin = 0` (35% density -> DenseU4, not sparse).
                if (u % 100) < 35 {
                    if (col & 1) == 1 { 7u16 } else { 0u16 }
                } else {
                    ((u >> 8) & 15) as u16
                }
            };
            let v = f64::from(val_u16);
            // Odd columns span `-7.0..=8.0` so numeric `0.0` sits at `bin 7 > 0` (`most_freq_bin == 7`),
            // while even columns span `0.0..=15.0` (`most_freq_bin == 0`).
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
        // Nonlinear tree interactions + bounded uniform noise.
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

/// Generates a deterministic continuous `n_rows x n_cols` dense numerical regression dataset
/// for `mode-switching` sweeps (`F in {4..128}`) and `low-feat-high-row` (`8` features).
fn generate_dense_crossover_dataset(
    n_rows: usize,
    n_cols: usize,
    seed: u64,
) -> Result<SyntheticDataset> {
    let mut rng = Xoshiro256PlusPlus::from_seed(seed);
    let mut features = vec![0.0f32; n_rows * n_cols];
    let mut targets = vec![0.0f32; n_rows];

    let mut weights = Vec::with_capacity(n_cols);
    for c in 0..n_cols {
        let h = SplitMix64::new(seed ^ ((c as u64 + 1) * 0xBF58_476D)).next_u64();
        let w = ((h >> 11) as f64 / ((1u64 << 53) as f64) - 0.5) * 1.6;
        weights.push(w);
    }

    for (row, target_slot) in targets.iter_mut().enumerate() {
        let base = row * n_cols;
        let mut y = 0.0f64;
        let mut first4 = [0.0f64; 4];

        for (col, &w) in weights.iter().enumerate() {
            let u = ((rng.next_u64() >> 40) as f64) / 16_777_216.0;
            let x = (u * 2.0 - 1.0) * 3.0;
            features[base + col] = x as f32;
            if col < 4 {
                first4[col] = x;
            }
            if col < 16 {
                y += w * x;
            }
        }
        let interact = 0.55 * first4[0] * first4[1] - 0.35 * first4[2].abs()
            + if first4[3] > 0.5 { 0.8 } else { -0.4 };
        let noise = ((rng.next_u64() >> 11) as f64 / ((1u64 << 53) as f64) - 0.5) * 0.5;
        *target_slot = (y + interact + noise) as f32;
    }

    Ok(SyntheticDataset {
        name: "low-feat-high-row",
        kind: WorkloadKind::DenseRegression,
        n_rows,
        n_cols,
        feature_kinds: vec![FeatureKind::Numerical; n_cols],
        features,
        targets,
        weights: None,
    })
}

fn generate_non_dyadic_grads(n_rows: usize, seed: u64) -> Result<AlignedVec<GradHess, 64>> {
    let mut out = AlignedVec::<GradHess, 64>::try_zeroed(n_rows)?;
    let mut rng = SplitMix64::new(seed);
    for slot in out.as_mut_slice() {
        let u = ((rng.next_u64() >> 40) as f32) * (1.0 / 16_777_216.0);
        let v = ((rng.next_u64() >> 40) as f32) * (1.0 / 16_777_216.0);
        *slot = GradHess::new((u * 2.0 - 1.0) * 1.37_f32, 0.05_f32 + v * 0.95_f32);
    }
    Ok(out)
}

fn generate_u4_and_u8_columns(
    n_rows: usize,
    num_bins: u16,
    most_freq_bin: u8,
    mfb_rate: f64,
    seed: u64,
) -> Result<(FeatureColumn, FeatureColumn)> {
    let mut packed = AlignedVec::<u8, 64>::try_zeroed(n_rows.div_ceil(2))?;
    let mut u8_bins = AlignedVec::<u8, 64>::try_zeroed(n_rows)?;
    let mut rng = SplitMix64::new(seed);
    let nb = u64::from(num_bins);
    let mfb_thresh = (mfb_rate * 1000.0).round() as u64;

    for r in 0..n_rows {
        let x = rng.next_u64();
        let b = if (x % 1000) < mfb_thresh {
            most_freq_bin
        } else {
            ((x >> 16) % nb) as u8
        };
        u8_bins.as_mut_slice()[r] = b;
        let slot = &mut packed.as_mut_slice()[r >> 1];
        if (r & 1) == 0 {
            *slot = (*slot & 0xF0) | (b & 0x0F);
        } else {
            *slot = (*slot & 0x0F) | ((b & 0x0F) << 4);
        }
    }

    let u4_col = FeatureColumn::try_new_dense_u4(n_rows, packed, num_bins)?;
    let u8_col = FeatureColumn::try_new_dense_u8(u8_bins, num_bins)?;
    Ok((u4_col, u8_col))
}

fn generate_u16_dense_and_sparse_columns(
    n_rows: usize,
    num_bins: u16,
    sparse_pct: u64,
    seed: u64,
) -> Result<(FeatureColumn, FeatureColumn, f64)> {
    let mut dense = AlignedVec::<u16, 64>::try_zeroed(n_rows)?;
    let mut rows_tmp = Vec::new();
    let mut bins_tmp = Vec::new();
    let mut rng = SplitMix64::new(seed);
    let nb = u64::from(num_bins);
    let nb_nonzero = nb.saturating_sub(1).max(1);
    let mut zero_count = 0usize;

    for r in 0..n_rows {
        let x = rng.next_u64();
        let b = if sparse_pct > 0 && (x % 100) < sparse_pct {
            0u16
        } else if sparse_pct > 0 {
            1u16 + (((x >> 16) % nb_nonzero) as u16)
        } else {
            ((x >> 16) % nb) as u16
        };
        dense.as_mut_slice()[r] = b;
        if b == 0 {
            zero_count += 1;
        } else {
            rows_tmp.push(r as u32);
            bins_tmp.push(b);
        }
    }

    let mut row_indices = AlignedVec::<u32, 64>::try_with_capacity(rows_tmp.len())?;
    let mut sparse_bins = AlignedVec::<u16, 64>::try_with_capacity(bins_tmp.len())?;
    for (&r, &b) in rows_tmp.iter().zip(bins_tmp.iter()) {
        row_indices.try_push(r)?;
        sparse_bins.try_push(b)?;
    }

    let dense_col = FeatureColumn::try_new_dense_u16(dense, num_bins)?;
    let sparse_col =
        FeatureColumn::try_new_sparse_u16(n_rows, num_bins, row_indices, sparse_bins, 0)?;
    let actual_sparse_rate = zero_count as f64 / n_rows.max(1) as f64;
    Ok((dense_col, sparse_col, actual_sparse_rate))
}

fn generate_sparse_u8_column(
    n_rows: usize,
    num_bins: u16,
    density_per_mille: u64,
    seed: u64,
) -> Result<FeatureColumn> {
    let mut rng = SplitMix64::new(seed);
    let mut rows_tmp = Vec::new();
    let mut bins_tmp = Vec::new();
    let nb_nonzero = u64::from(num_bins).saturating_sub(1).max(1);
    for r in 0..n_rows {
        let x = rng.next_u64();
        if (x % 1_000) < density_per_mille {
            rows_tmp.push(r as u32);
            bins_tmp.push(1u8 + (((x >> 16) % nb_nonzero) as u8));
        }
    }
    let mut row_indices = AlignedVec::<u32, 64>::try_with_capacity(rows_tmp.len())?;
    let mut sparse_bins = AlignedVec::<u8, 64>::try_with_capacity(bins_tmp.len())?;
    for (&r, &b) in rows_tmp.iter().zip(bins_tmp.iter()) {
        row_indices.try_push(r)?;
        sparse_bins.try_push(b)?;
    }
    FeatureColumn::try_new_sparse_u8(n_rows, num_bins, row_indices, sparse_bins, 0)
}

fn generate_sparse_u8_column_tail_only(
    n_rows: usize,
    num_bins: u16,
    omitted_prefix_len: usize,
    density_per_mille: u64,
    seed: u64,
) -> Result<FeatureColumn> {
    let mut rng = SplitMix64::new(seed);
    let mut rows_tmp = Vec::new();
    let mut bins_tmp = Vec::new();
    let nb_nonzero = u64::from(num_bins).saturating_sub(1).max(1);
    for r in omitted_prefix_len..n_rows {
        let x = rng.next_u64();
        if (x % 1_000) < density_per_mille {
            rows_tmp.push(r as u32);
            bins_tmp.push(1u8 + (((x >> 16) % nb_nonzero) as u8));
        }
    }
    let mut row_indices = AlignedVec::<u32, 64>::try_with_capacity(rows_tmp.len())?;
    let mut sparse_bins = AlignedVec::<u8, 64>::try_with_capacity(bins_tmp.len())?;
    for (&r, &b) in rows_tmp.iter().zip(bins_tmp.iter()) {
        row_indices.try_push(r)?;
        sparse_bins.try_push(b)?;
    }
    FeatureColumn::try_new_sparse_u8(n_rows, num_bins, row_indices, sparse_bins, 0)
}

fn generate_sorted_subset_indices(
    total_rows: usize,
    leaf_rows: usize,
    seed: u64,
) -> Result<AlignedVec<u32, 64>> {
    let mut indices = AlignedVec::<u32, 64>::try_with_capacity(leaf_rows)?;
    let mut rng = SplitMix64::new(seed);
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
    Ok(indices)
}

// ============================================================================
// Markdown Rendering
// ============================================================================

/// Renders an [`M4BenchReport`] as GitHub-Flavored Markdown tables.
#[must_use]
pub fn render_m4_bench_markdown(report: &M4BenchReport) -> String {
    let mut out = String::new();
    let _ = writeln!(
        out,
        "# ArborSum M4 Compression, Mode-Switching & C++ Parity Report (v{})\n",
        report.arborsum_version
    );
    append_environment_markdown(&mut out, &report.environment);

    let thread_origin = match report.requested_threads {
        Some(n) => format!("{n} (explicit)"),
        None => format!("{} (topology auto)", report.effective_threads),
    };
    let pin_str = report.pin_cpus.as_deref().unwrap_or("unpinned");
    let _ = writeln!(
        out,
        "- **Config:** suite=`{}`, scale=`{}`, seed=`{}`, threads=`{}`, repeats=`{}`, spin_iters=`{}`, backend=`{}`, avx2_available=`{}`, smoke=`{}`, pin_cpus=`{}`",
        report.suite,
        report.scale,
        report.seed,
        thread_origin,
        report.effective_repeats,
        report.spin_iters,
        report.backend_mode,
        report.avx2_available,
        report.smoke,
        pin_str
    );
    let _ = writeln!(
        out,
        "- **GBDT Settings:** n_estimators=`{}`, lr=`{}`, num_leaves=`{}`, deterministic=`{}`",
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

    // Suite 1A: Storage Footprints
    if !report.storage_footprints.is_empty() {
        let _ = writeln!(
            out,
            "## Storage Footprint Compression (`DenseU4` & `DenseU16`)\n"
        );
        let _ = writeln!(
            out,
            "| Benchmark | Rows | Bins | MFB | Compact | Compact B/row | Baseline | Baseline B/row | Compression | Quantizer |"
        );
        let _ = writeln!(
            out,
            "| :--- | ---: | ---: | ---: | :--- | ---: | :--- | ---: | ---: | :---: |"
        );
        for s in &report.storage_footprints {
            let _ = writeln!(
                out,
                "| `{}` | {} | {} | {} | `{}` | {:.2} | `{}` | {:.2} | {:.2}x | {} |",
                s.benchmark,
                s.n_rows,
                s.num_bins,
                s.most_freq_bin,
                s.compact_layout,
                s.compact_bytes_per_row,
                s.baseline_layout,
                s.baseline_bytes_per_row,
                s.compression_ratio,
                if s.quantizer_layout_verified {
                    "PASS"
                } else {
                    "FAIL"
                }
            );
        }
        out.push('\n');
    }

    // Suite 1B: Histogram Micro-Kernels
    if !report.histogram_kernels.is_empty() {
        let _ = writeln!(
            out,
            "## Compression Histogram Micro-Kernels (`DenseU4` & `DenseU16`)\n"
        );
        let _ = writeln!(
            out,
            "| Benchmark | Variant | Backend | Rows | Bins | Median (us) | P95 (us) | Mrows/s | GB/s | 0-ULP | Checksum |"
        );
        let _ = writeln!(
            out,
            "| :--- | :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: | :---: | :--- |"
        );
        for k in &report.histogram_kernels {
            let _ = writeln!(
                out,
                "| `{}` | `{}` | `{}` | {} | {} | {:.2} | {:.2} | {:.2} | {:.2} | {} | `{}` |",
                k.benchmark,
                k.variant,
                k.backend,
                k.n_rows,
                k.num_bins,
                k.stats.median_ns * 1e-3,
                k.stats.p95_ns * 1e-3,
                k.throughput_mrows_per_sec,
                k.throughput_gb_per_sec,
                if k.bit_exact_verified { "PASS" } else { "FAIL" },
                k.checksum_hex
            );
        }
        out.push('\n');
    }

    // Suite 1C: DataPartition Micro-Kernels & Tuning Checks
    if !report.partition_kernels.is_empty() {
        let _ = writeln!(out, "## `DataPartition` `DenseU4` & M4 Tuning Benchmarks\n");
        let _ = writeln!(
            out,
            "| Benchmark | Variant | Backend | Threads | Leaf Rows | Median (us) | P95 (us) | Mrows/s | 0-ULP | Checksum |"
        );
        let _ = writeln!(
            out,
            "| :--- | :--- | :--- | ---: | ---: | ---: | ---: | ---: | :---: | :--- |"
        );
        for p in &report.partition_kernels {
            let _ = writeln!(
                out,
                "| `{}` | `{}` | `{}` | {} | {} | {:.2} | {:.2} | {:.2} | {} | `{}` |",
                p.benchmark,
                p.variant,
                p.backend,
                p.threads,
                p.leaf_rows,
                p.stats.median_ns * 1e-3,
                p.stats.p95_ns * 1e-3,
                p.throughput_mrows_per_sec,
                if p.bit_exact_verified { "PASS" } else { "FAIL" },
                p.ordered_checksum_hex
            );
        }
        out.push('\n');
    }

    if !report.partition_tuning_checks.is_empty() {
        let _ = writeln!(
            out,
            "## `DataPartition` `NT` vs `1T` Barrier-Regression Checks\n"
        );
        let _ = writeln!(
            out,
            "| Benchmark | Threads | 1T Median (us) | NT Median (us) | NT/1T Ratio | 1T Mrows/s | NT Mrows/s |"
        );
        let _ = writeln!(out, "| :--- | ---: | ---: | ---: | ---: | ---: | ---: |");
        for c in &report.partition_tuning_checks {
            let _ = writeln!(
                out,
                "| `{}` | {} | {:.2} | {:.2} | {:.2}x | {:.2} | {:.2} |",
                c.benchmark,
                c.threads,
                c.median_1t_us,
                c.median_nt_us,
                c.nt_over_1t_ratio,
                c.mrows_per_sec_1t,
                c.mrows_per_sec_nt
            );
        }
        out.push('\n');
    }

    if !report.kernel_speedups.is_empty() {
        let _ = writeln!(out, "## Compression Kernel Speedup Ratios\n");
        let _ = writeln!(
            out,
            "| Benchmark | Baseline | Optimized | Baseline Median (us) | Optimized Median (us) | Speedup |"
        );
        let _ = writeln!(out, "| :--- | :--- | :--- | ---: | ---: | ---: |");
        for s in &report.kernel_speedups {
            let _ = writeln!(
                out,
                "| `{}` | `{}` | `{}` | {:.2} | {:.2} | {:.2}x |",
                s.benchmark,
                s.baseline_variant,
                s.optimized_variant,
                s.baseline_median_ns * 1e-3,
                s.optimized_median_ns * 1e-3,
                s.median_speedup_ratio
            );
        }
        out.push('\n');
    }

    // Suite 1D: WideSparseEfb EFB Compression Summary
    if let Some(efb) = &report.efb_compression {
        let _ = writeln!(
            out,
            "## Exclusive Feature Bundling (`WideSparseEfb`, `{}x{}` train)\n",
            efb.n_train, efb.n_cols
        );
        let _ = writeln!(
            out,
            "| Variant | Exec Groups | Bundles | Storage (MiB) | vs Unbundled | Bundling (ms) | Quantize (ms) | Fit (ms) | Lossless 0-ULP |"
        );
        let _ = writeln!(
            out,
            "| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | :---: |"
        );
        let _ = writeln!(
            out,
            "| `unbundled` | {} | 0 | {:.2} | 1.00x | - | {:.2} | {:.2} | baseline |",
            efb.unbundled_exec_groups,
            efb.unbundled_storage_bytes as f64 / (1024.0 * 1024.0),
            efb.quantize_unbundled_ms,
            efb.fit_unbundled_ms
        );
        let _ = writeln!(
            out,
            "| `efb-lossless (0.0)` | {} | {} | {:.2} | {:.2}x | {:.2} | {:.2} | {:.2} | {} (max_diff={:.2e}) |",
            efb.efb_lossless_exec_groups,
            efb.lossless_num_bundles,
            efb.efb_lossless_storage_bytes as f64 / (1024.0 * 1024.0),
            efb.lossless_compression_vs_unbundled,
            efb.bundling_lossless_ms,
            efb.quantize_efb_lossless_ms,
            efb.fit_efb_lossless_ms,
            if efb.lossless_train_predict_bit_exact {
                "PASS"
            } else {
                "FAIL"
            },
            efb.lossless_max_abs_pred_diff
        );
        let _ = writeln!(
            out,
            "| `efb-lossy (1e-4)` | {} | {} | {:.2} | {:.2}x ({:.1}x vs f32) | {:.2} | {:.2} | {:.2} | - |",
            efb.efb_lossy_exec_groups,
            efb.lossy_num_bundles,
            efb.efb_lossy_storage_bytes as f64 / (1024.0 * 1024.0),
            efb.lossy_compression_vs_unbundled,
            efb.lossy_compression_vs_f32,
            efb.bundling_lossy_ms,
            efb.quantize_efb_lossy_ms,
            efb.fit_efb_lossy_ms
        );
        out.push('\n');
    }

    // Suite 2: Mode-Switching Crossover
    if !report.mode_switching_sweep.is_empty() {
        let _ = writeln!(
            out,
            "## Col-Wise vs Row-Wise (`RowMajorMultiValBin`) Cost-Model Crossover\n"
        );
        let _ = writeln!(
            out,
            "| Rows | Features | Slot Hist (KiB) | RM Build (ms) | RM Bytes (MiB) | Auto RM? | ColWise Fit (ms) | RowWise Fit (ms) | Auto Fit (ms) | Row/Col | Auto/Col | 0-ULP (All Modes + 1T==NT) |"
        );
        let _ = writeln!(
            out,
            "| ---: | ---: | ---: | ---: | ---: | :---: | ---: | ---: | ---: | ---: | ---: | :---: |"
        );
        for m in &report.mode_switching_sweep {
            let _ = writeln!(
                out,
                "| {} | {} | {:.1} | {:.2} | {:.2} | {} ({} B) | {:.2} | {:.2} | {:.2} | {:.2}x | {:.2}x | {} ({}t) |",
                m.n_rows,
                m.n_features,
                m.slot_hist_bytes as f64 / 1024.0,
                m.row_major_build_ms,
                m.row_wise_row_major_bytes as f64 / (1024.0 * 1024.0),
                if m.auto_has_row_major_bin {
                    "yes"
                } else {
                    "no"
                },
                m.auto_row_major_bytes,
                m.col_wise_fit_ms,
                m.row_wise_fit_ms,
                m.auto_fit_ms,
                m.row_vs_col_speedup,
                m.auto_vs_col_speedup,
                if m.bit_exact_all_modes_and_threads {
                    "PASS"
                } else {
                    "SKIP"
                },
                m.checked_1t_trees
            );
        }
        out.push('\n');
    }

    if let Some(ws) = &report.mode_switching_wide_sparse {
        let _ = writeln!(
            out,
            "## Mode-Switching `WideSparseEfb` (`{}x{}`, `Auto` = `ColWise`, `0 B` RowMajor)\n",
            ws.n_rows, ws.n_cols
        );
        let _ = writeln!(
            out,
            "| Variant | Exec Groups | Bundles | Slot Hist (KiB) | Auto RM Bytes | Fit (ms) | Speedup vs Unbundled |"
        );
        let _ = writeln!(out, "| :--- | ---: | ---: | ---: | ---: | ---: | ---: |");
        let _ = writeln!(
            out,
            "| `unbundled` | {} | 0 | {:.1} | {} | {:.2} | 1.00x |",
            ws.unbundled_exec_groups,
            ws.unbundled_slot_hist_bytes as f64 / 1024.0,
            ws.unbundled_row_major_bytes,
            ws.unbundled_fit_ms
        );
        let _ = writeln!(
            out,
            "| `efb-lossless (0.0)` | {} | {} | {:.1} | {} | {:.2} | {:.2}x |",
            ws.efb_lossless_exec_groups,
            ws.lossless_num_bundles,
            ws.efb_lossless_slot_hist_bytes as f64 / 1024.0,
            ws.efb_lossless_row_major_bytes,
            ws.efb_lossless_fit_ms,
            ws.efb_lossless_vs_unbundled_speedup
        );
        let _ = writeln!(
            out,
            "| `efb-lossy (1e-4)` | {} | {} | {:.1} | {} | {:.2} | {:.2}x |",
            ws.efb_lossy_exec_groups,
            ws.lossy_num_bundles,
            ws.efb_lossy_slot_hist_bytes as f64 / 1024.0,
            ws.efb_lossy_row_major_bytes,
            ws.efb_lossy_fit_ms,
            ws.efb_lossy_vs_unbundled_speedup
        );
        out.push('\n');
    }

    // Suite 3: Oracle Parity
    if !report.oracle_parity.is_empty() {
        let _ = writeln!(
            out,
            "## Flagship M4 Workloads vs Native C++ LightGBM & XGBoost\n"
        );
        let _ = writeln!(
            out,
            "| Workload | Engine | Status | Validation Metric | Storage (MiB) | Quantize (ms) | Boost (ms) | Train Total (ms) | Predict (ms) | Peak RSS (MiB) | 1T==NT | Extra |"
        );
        let _ = writeln!(
            out,
            "| :--- | :--- | :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: | :---: | :--- |"
        );
        for wl in &report.oracle_parity {
            for run in &wl.runs {
                match &run.outcome {
                    M4OracleRunStatus::Completed(m) => {
                        let metric_str = match &m.eval {
                            GroundTruthEval::Regression(r) => {
                                format!("RMSE={:.5} (R2={:.4})", r.rmse, r.r2)
                            }
                            GroundTruthEval::Binary(b) => {
                                format!("LogLoss={:.5} (Acc={:.2}%)", b.logloss, b.accuracy * 100.0)
                            }
                        };
                        let storage_str = m.quantized_storage_bytes.map_or_else(
                            || "-".to_string(),
                            |b| format!("{:.2}", b as f64 / (1024.0 * 1024.0)),
                        );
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
                        } else if let (Some(groups), Some(bundles), Some(u4), Some(rm)) = (
                            m.execution_groups,
                            m.num_bundles,
                            m.dense_u4_columns,
                            m.row_major_storage_bytes,
                        ) {
                            format!("groups={groups}, bundles={bundles}, u4={u4}, rm={rm}B")
                        } else {
                            "-".to_string()
                        };
                        let _ = writeln!(
                            out,
                            "| `{}` | `{}` | ok | {} | {} | {} | {} | {:.2} | {:.2} | {} | {} | {} |",
                            wl.workload,
                            run.engine.slug(),
                            metric_str,
                            storage_str,
                            quant_str,
                            boost_str,
                            m.train_total_ms,
                            m.predict_ms,
                            rss_str,
                            det_str,
                            extra_str
                        );
                    }
                    M4OracleRunStatus::Skipped { reason } => {
                        let _ = writeln!(
                            out,
                            "| `{}` | `{}` | skipped | {} | - | - | - | - | - | - | - | - |",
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

    // Hardware PMU Counters (when collected)
    let mut perf_rows: Vec<(String, String, &PerfStatSummary)> = Vec::new();
    for k in &report.histogram_kernels {
        if let Some(perf) = &k.perf_stat {
            perf_rows.push((k.benchmark.clone(), k.variant.clone(), perf));
        }
    }
    for p in &report.partition_kernels {
        if let Some(perf) = &p.perf_stat {
            perf_rows.push((p.benchmark.clone(), p.variant.clone(), perf));
        }
    }
    for wl in &report.oracle_parity {
        for run in &wl.runs {
            if let M4OracleRunStatus::Completed(m) = &run.outcome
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

#[allow(clippy::too_many_arguments)]
fn build_m4_kernel_entry(
    benchmark: &str,
    variant: &str,
    backend: &str,
    n_rows: usize,
    num_bins: usize,
    logical_bytes_per_call: usize,
    warmup_iters: usize,
    timed_iters: usize,
    durations_ns: &[u128],
    hist: &[HistBin],
    counts: &[u32],
) -> Result<M4KernelBenchEntry> {
    let stats = compute_latency_stats_from_durations(durations_ns, 1)?;
    let median_secs = (stats.median_ns * 1e-9).max(1e-12);
    let checksum_u64 = checksum_histogram(hist, counts);

    Ok(M4KernelBenchEntry {
        benchmark: benchmark.to_string(),
        variant: variant.to_string(),
        backend: backend.to_string(),
        n_rows,
        num_bins,
        logical_bytes_per_call,
        warmup_iters,
        timed_iters,
        stats,
        throughput_mrows_per_sec: (n_rows as f64) / median_secs / 1e6,
        throughput_gb_per_sec: (logical_bytes_per_call as f64) / median_secs / 1e9,
        bit_exact_verified: true,
        checksum_u64,
        checksum_hex: format!("0x{checksum_u64:016x}"),
        perf_stat: None,
    })
}

fn parse_m4_oracle_workload_slug(slug: &str) -> Result<M4OracleWorkload> {
    match slug {
        "dense-u4-lowcard" => Ok(M4OracleWorkload::DenseU4Lowcard),
        "wide-sparse-efb" => Ok(M4OracleWorkload::WideSparseEfb),
        "low-feat-high-row" => Ok(M4OracleWorkload::LowFeatHighRow),
        _ => Err(ArborError::InvalidConfig {
            field: "perf_worker",
            reason: format!("unknown M4 oracle workload slug '{slug}'"),
        }),
    }
}

fn parse_m4_arborsum_engine_slug(slug: &str) -> Result<M4OracleEngine> {
    match slug {
        "arborsum-auto" => Ok(M4OracleEngine::ArborsumAuto),
        "arborsum-colwise" => Ok(M4OracleEngine::ArborsumColwise),
        "arborsum-unbundled" => Ok(M4OracleEngine::ArborsumUnbundled),
        "arborsum-efb-lossless" => Ok(M4OracleEngine::ArborsumEfbLossless),
        "arborsum-efb-lossy" => Ok(M4OracleEngine::ArborsumEfbLossy),
        _ => Err(ArborError::InvalidConfig {
            field: "perf_worker",
            reason: format!("unsupported M4 ArborSum engine slug '{slug}'"),
        }),
    }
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

fn checksum_partition_slice(active: &[u32], left: NodeRange, right: NodeRange) -> u64 {
    let mut hash = FNV1A_OFFSET;
    hash = fnv1a_u64(hash, left.len as u64);
    hash = fnv1a_u64(hash, right.len as u64);
    for &idx in &active[left.as_range()] {
        hash = fnv1a_u64(hash, u64::from(idx));
    }
    hash = fnv1a_u64(hash, 0xFFFF_FFFF_FFFF_FFFF);
    for &idx in &active[right.as_range()] {
        hash = fnv1a_u64(hash, u64::from(idx));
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

struct M4WorkDirHandle {
    path: PathBuf,
    cleanup_on_drop: bool,
}

impl M4WorkDirHandle {
    fn prepare(user_dir: Option<&Path>) -> Result<Self> {
        if let Some(dir) = user_dir {
            std::fs::create_dir_all(dir).map_err(|err| ArborError::Io {
                context: "M4WorkDirHandle::prepare",
                message: format!("failed creating work-dir '{}': {err}", dir.display()),
            })?;
            return Ok(Self {
                path: dir.to_path_buf(),
                cleanup_on_drop: false,
            });
        }

        let pid = std::process::id();
        let nonce = M4_WORKDIR_NONCE.fetch_add(1, Ordering::Relaxed);
        let dir = std::env::temp_dir().join(format!("arborsum-m4-bench-{pid}-{nonce}"));
        std::fs::create_dir_all(&dir).map_err(|err| ArborError::Io {
            context: "M4WorkDirHandle::prepare",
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

impl Drop for M4WorkDirHandle {
    fn drop(&mut self) {
        if self.cleanup_on_drop {
            let _ = std::fs::remove_dir_all(&self.path);
        }
    }
}
