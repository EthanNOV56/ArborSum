//! Milestone M2 streaming quantization and SIMD/branchless sample partitioning micro-benchmarks.
//!
//! `m2_bench` is implemented entirely in safe Rust (`#![forbid(unsafe_code)]`) and provides
//! reproducible micro-benchmarks with bit-exact checksum verification for Milestone M2:
//!
//! 1. **Streaming Quantization (`streaming-quantize` / `quantize-dense` / `quantize-sparse`)**:
//!    - `dense_row_stream`: Two-pass streaming quantization of dense `f32` row blocks through
//!      [`StreamingRowBlockBuilder`] into 64-byte aligned `DenseU8` columns, reporting Pass-1 ms,
//!      Pass-2 ms, total latency distribution, `Mrows/s`, `GB/s`, [`QuantizedDataset::memory_bytes`],
//!      and exact compression ratios vs `f32` and `f64`.
//!    - `wide_sparse_csr_stream`: Zero-copy [`CsrView`] streaming quantization of `WideSparseEfb`
//!      into mixed `DenseU8` + `SparseU8` columns with zero dummy gap entries and bit-exact column
//!      parity verified against [`RowMajorView`] quantization.
//! 2. **Dense Sample Partitioning (`partition-dense`)**:
//!    - Benchmarks `root_contiguous_50_50`, `scattered_leaf_32k_50_50`, and
//!      `categorical_bitset_50_50` across branchy scalar, safe branchless scalar
//!      ([`PartitionBackend::Scalar`]), deterministic 1T/NT AVX2 ([`PartitionBackend::Avx2`]),
//!      and fast hybrid-locality NT AVX2, asserting bit-exact ordered/multiset parity and
//!      reporting head-to-head AVX2-vs-Scalar speedup ratios and optional Linux `perf stat` counters.
//! 3. **Sparse Sample Partitioning (`partition-sparse`)**:
//!    - Benchmarks `95%`-sparse active splits, `99.9%`-sparse active splits, and `99.9%`-sparse
//!      omitted-block (`lo == hi`) leaf splits against an expanded `DenseU8` reference column with
//!      bit-exact parity verification.

#![forbid(unsafe_code)]

use std::fmt::Write as _;
use std::hint::black_box;
use std::time::Instant;

use arborsum_core::{
    AlignedVec, ArborError, BinningConfig, CpuTopology, CsrView, DEFAULT_SPIN_ITERS,
    DEFAULT_STREAMING_BLOCK_ROWS, DataPartition, DeterminismConfig, DoubleIndexBuf, FeatureColumn,
    NodeRange, ParallelMode, ParallelismConfig, PartitionBackend, PartitionColumn,
    QuantizedDataset, Result, RowBlockView, RowMajorView, SplitDecision, SplitKind, SplitMix64,
    StreamingRowBlockBuilder, SyntheticSpec, ThreadPool, WorkloadKind, WorkloadScale,
    is_avx2_available, is_partition_avx512_available,
};
use serde::{Deserialize, Serialize};

use crate::env_manifest::{RunEnvironment, append_environment_markdown};
use crate::m1_bench::{LatencyStats, TopologySummary, compute_latency_stats_from_durations};
use crate::perf::{
    CommandRunOptions, PerfAvailability, PerfStatSummary, probe_perf_availability,
    run_monitored_command, validate_cpu_list,
};

/// Deterministic master seed for all Milestone M2 micro-benchmarks.
const M2_BENCH_SEED: u64 = 0x9E37_79B9_7F4A_7C15;

const FNV1A_OFFSET: u64 = 0xcbf2_9ce4_8422_2325;
const FNV1A_PRIME: u64 = 0x0000_0100_0000_01b3;

/// Logical bytes moved per row for dense `u8` partitioning (`4B idx read + 1B bin read + 4B idx write`).
const DENSE_PARTITION_BYTES_PER_ROW: usize = 9;

/// Logical bytes moved per row for sparse partitioning (`4B idx read + 4B idx write`).
const SPARSE_PARTITION_BYTES_PER_ROW: usize = 8;

/// Micro-benchmark suite selector for `arborsum-bench bench-m2`.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "kebab-case")]
pub enum M2Suite {
    /// Execute all M2 quantization and partitioning micro-benchmarks.
    #[default]
    All,
    /// Execute both dense and sparse streaming quantization benchmarks.
    StreamingQuantize,
    /// Execute only the dense row-major streaming quantization benchmark.
    QuantizeDense,
    /// Execute only the wide-sparse CSR streaming quantization benchmark.
    QuantizeSparse,
    /// Execute only the dense `u8` sample partitioning benchmarks.
    PartitionDense,
    /// Execute only the sparse `u8` sample partitioning benchmarks.
    PartitionSparse,
}

impl M2Suite {
    /// Canonical kebab-case CLI/report identifier.
    #[must_use]
    pub const fn slug(self) -> &'static str {
        match self {
            Self::All => "all",
            Self::StreamingQuantize => "streaming-quantize",
            Self::QuantizeDense => "quantize-dense",
            Self::QuantizeSparse => "quantize-sparse",
            Self::PartitionDense => "partition-dense",
            Self::PartitionSparse => "partition-sparse",
        }
    }

    #[inline]
    const fn includes_quantize_dense(self) -> bool {
        matches!(
            self,
            Self::All | Self::StreamingQuantize | Self::QuantizeDense
        )
    }

    #[inline]
    const fn includes_quantize_sparse(self) -> bool {
        matches!(
            self,
            Self::All | Self::StreamingQuantize | Self::QuantizeSparse
        )
    }

    #[inline]
    const fn includes_partition_dense(self) -> bool {
        matches!(self, Self::All | Self::PartitionDense)
    }

    #[inline]
    const fn includes_partition_sparse(self) -> bool {
        matches!(self, Self::All | Self::PartitionSparse)
    }
}

/// Dataset size and iteration tier for `arborsum-bench bench-m2`.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "kebab-case")]
pub enum M2Scale {
    /// Fast smoke scale for CI and unit verification.
    Smoke,
    /// Medium scale for iterative benchmarking.
    Standard,
    /// Full scale matching the M2 specification (`1M x 64` quantize, `1M` dense partition, `250k` sparse).
    #[default]
    Full,
}

impl M2Scale {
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

impl From<WorkloadScale> for M2Scale {
    fn from(value: WorkloadScale) -> Self {
        match value {
            WorkloadScale::Smoke => Self::Smoke,
            WorkloadScale::Standard => Self::Standard,
            WorkloadScale::Full => Self::Full,
        }
    }
}

impl From<M2Scale> for WorkloadScale {
    fn from(value: M2Scale) -> Self {
        match value {
            M2Scale::Smoke => Self::Smoke,
            M2Scale::Standard => Self::Standard,
            M2Scale::Full => Self::Full,
        }
    }
}

/// Determinism filter for M2 partitioning benchmarks.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "kebab-case")]
pub enum M2DeterminismMode {
    /// Execute both `deterministic = true` and `deterministic = false` variants.
    #[default]
    Both,
    /// Execute only `deterministic = true` order-preserving variants.
    True,
    /// Execute only `deterministic = false` hybrid-locality fast variants.
    False,
}

impl M2DeterminismMode {
    /// Canonical kebab-case CLI/report identifier.
    #[must_use]
    pub const fn slug(self) -> &'static str {
        match self {
            Self::Both => "both",
            Self::True => "true",
            Self::False => "false",
        }
    }

    #[inline]
    const fn run_deterministic(self) -> bool {
        matches!(self, Self::Both | Self::True)
    }

    #[inline]
    const fn run_fast(self) -> bool {
        matches!(self, Self::Both | Self::False)
    }
}

/// Partition kernel backend filter for M2 dense partitioning benchmarks.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "kebab-case")]
pub enum M2BackendMode {
    /// Benchmark both [`PartitionBackend::Scalar`] and [`PartitionBackend::Avx2`] head-to-head
    /// (falling back to Scalar-only if AVX2 is unsupported on the host CPU).
    #[default]
    Both,
    /// Benchmark only [`PartitionBackend::Scalar`] (plus branchy scalar baseline).
    Scalar,
    /// Benchmark only [`PartitionBackend::Avx2`] (returns an error if AVX2 is unavailable).
    Avx2,
}

impl M2BackendMode {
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

/// Configuration for [`run_m2_bench`].
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct M2BenchConfig {
    /// Benchmark suite to execute.
    pub suite: M2Suite,
    /// Dataset scale tier (`--smoke` overrides this to [`M2Scale::Smoke`]).
    pub scale: M2Scale,
    /// Explicit thread count (`None` selects `CpuTopology::detect().default_num_threads()`).
    pub threads: Option<usize>,
    /// Busy-wait spin iterations before OS parking inside [`ThreadPool`].
    pub spin_iters: u32,
    /// Determinism mode filter for partition benchmarks.
    pub deterministic: M2DeterminismMode,
    /// Backend filter (`both`, `scalar`, `avx2`) for dense partition benchmarks.
    pub backend: M2BackendMode,
    /// Fast smoke mode override (`true` forces [`M2Scale::Smoke`]).
    pub smoke: bool,
    /// Collect Linux `perf stat -x, --no-scale` hardware counters for dense partition variants.
    pub perf_stat: bool,
    /// Optional CPU affinity list passed to `taskset -c <LIST>` outside `perf stat`.
    pub pin_cpus: Option<String>,
}

impl Default for M2BenchConfig {
    fn default() -> Self {
        Self {
            suite: M2Suite::All,
            scale: M2Scale::Full,
            threads: None,
            spin_iters: DEFAULT_SPIN_ITERS,
            deterministic: M2DeterminismMode::Both,
            backend: M2BackendMode::Both,
            smoke: false,
            perf_stat: false,
            pin_cpus: None,
        }
    }
}

impl M2BenchConfig {
    /// Returns the effective scale tier (`Smoke` when `self.smoke` is set).
    #[must_use]
    pub const fn effective_scale(&self) -> M2Scale {
        if self.smoke {
            M2Scale::Smoke
        } else {
            self.scale
        }
    }

    /// Returns `true` when running in fast smoke mode.
    #[must_use]
    pub const fn is_smoke(&self) -> bool {
        matches!(self.effective_scale(), M2Scale::Smoke)
    }

    /// Validates configuration against `topology` and returns the effective thread count.
    pub fn validate(&self, topology: &CpuTopology) -> Result<usize> {
        let parallel_cfg = ParallelismConfig {
            num_threads: self.threads,
            mode: ParallelMode::Auto,
        };
        let effective_threads = topology.resolve_num_threads(&parallel_cfg)?;
        if let Some(cpulist) = &self.pin_cpus {
            validate_cpu_list(cpulist)?;
        }
        if matches!(self.backend, M2BackendMode::Avx2)
            && self.suite.includes_partition_dense()
            && !is_avx2_available()
        {
            return Err(ArborError::InvalidConfig {
                field: "backend",
                reason: "backend=avx2 requested, but AVX2 is unavailable on this CPU".to_string(),
            });
        }
        Ok(effective_threads)
    }
}

/// Measured streaming quantization benchmark entry in [`M2BenchReport`].
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct QuantizeBenchEntry {
    /// Canonical benchmark name (`"dense_row_stream"` or `"wide_sparse_csr_stream"`).
    pub benchmark: String,
    /// Input stream format slug (`"row-major-f32"` or `"csr-f32"`).
    pub input_format: String,
    /// Number of rows ingested.
    pub n_rows: usize,
    /// Number of feature columns ingested.
    pub n_cols: usize,
    /// Streaming `RowBlock` chunk height.
    pub block_rows: usize,
    /// Effective worker thread count.
    pub threads: usize,
    /// Warmup iterations executed prior to timing.
    pub warmup_iters: usize,
    /// Timed iterations measured.
    pub timed_iters: usize,
    /// Equivalent dense `f32` matrix byte size (`n_rows * n_cols * 4`).
    pub raw_f32_bytes: usize,
    /// Equivalent dense `f64` matrix byte size (`n_rows * n_cols * 8`).
    pub raw_f64_bytes: usize,
    /// Physical input payload size in bytes (dense buffer or CSR arrays).
    pub physical_input_bytes: usize,
    /// Explicit CSR non-zero entry count, when streaming `CsrView`.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub csr_nnz: Option<usize>,
    /// Explicit CSR density (`nnz / (n_rows * n_cols)`), when streaming `CsrView`.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub csr_density: Option<f64>,
    /// Total quantized dataset heap footprint from [`QuantizedDataset::memory_bytes`].
    pub quantized_memory_bytes: usize,
    /// Column payload heap footprint from [`QuantizedDataset::column_data_bytes`].
    pub column_data_bytes: usize,
    /// Compression ratio vs dense `f32` (`raw_f32_bytes / quantized_memory_bytes`).
    pub compression_vs_f32: f64,
    /// Compression ratio vs dense `f64` (`raw_f64_bytes / quantized_memory_bytes`).
    pub compression_vs_f64: f64,
    /// Count of `FeatureColumn::Trivial` columns.
    pub num_trivial_cols: usize,
    /// Count of `FeatureColumn::DenseU8` columns.
    pub num_dense_u8_cols: usize,
    /// Count of `FeatureColumn::SparseU8` columns.
    pub num_sparse_u8_cols: usize,
    /// Count of `FeatureColumn::SparseU16` columns.
    pub num_sparse_u16_cols: usize,
    /// Total stored non-default entries across sparse columns (zero dummy gap pairs).
    pub sparse_total_nnz: usize,
    /// Median Pass-1 duration (reservoir ingestion + parallel `BinMappers` fit) in ms.
    pub pass1_median_ms: f64,
    /// Mean Pass-1 duration in ms.
    pub pass1_mean_ms: f64,
    /// Median Pass-2 duration (streaming quantization + finalization) in ms.
    pub pass2_median_ms: f64,
    /// Mean Pass-2 duration in ms.
    pub pass2_mean_ms: f64,
    /// Total end-to-end Pass-1 + Pass-2 latency distribution (ns / ms).
    pub total_stats: LatencyStats,
    /// Median end-to-end ingestion throughput in million rows per second (`Mrows/s`).
    pub throughput_mrows_per_sec: f64,
    /// Median end-to-end ingestion throughput in million feature cells per second (`Mcells/s`).
    pub throughput_mcells_per_sec: f64,
    /// Median dense-equivalent `f32` ingestion bandwidth (`GB/s`).
    pub logical_gb_per_sec: f64,
    /// Median physical input ingestion bandwidth (`GB/s`).
    pub physical_gb_per_sec: f64,
    /// Whether bit-exact parity (`1T == NT` or `CsrView == RowMajorView`) passed.
    pub parity_verified: bool,
    /// Canonical 64-bit FNV-1a checksum over the quantized dataset.
    pub checksum_u64: u64,
    /// Hex-formatted `0x{:016x}` representation of `checksum_u64`.
    pub checksum_hex: String,
}

/// Measured sample partitioning benchmark entry in [`M2BenchReport`].
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct PartitionBenchEntry {
    /// Suite slug (`"partition-dense"` or `"partition-sparse"`).
    pub suite: String,
    /// Canonical workload identifier (e.g. `"root_contiguous_50_50"`).
    pub workload: String,
    /// Variant identifier (e.g. `"scalar_branchless_1t"`, `"avx2_det_nt"`, `"sparse_det_1t"`).
    pub variant: String,
    /// Effective kernel backend slug (`"scalar-branchy"`, `"scalar"`, `"avx2"`, `"auto"`).
    pub backend: String,
    /// Whether `deterministic = true` order-preserving partitioning was active.
    pub deterministic: bool,
    /// Effective thread count executed for this variant.
    pub threads: usize,
    /// Total backing dataset row count.
    pub total_rows: usize,
    /// Number of active rows partitioned per split call.
    pub partitioned_rows: usize,
    /// Number of warmup iterations executed before timing.
    pub warmup_iters: usize,
    /// Number of timed logical iterations.
    pub timed_iters: usize,
    /// Number of logical split calls grouped per clock sample (`> 1` for sub-us omitted-leaf splits).
    pub batch_size: usize,
    /// Per-split latency statistics in nanoseconds.
    pub stats: LatencyStats,
    /// Median split throughput in million rows per second (`Mrows/s`).
    pub throughput_mrows_per_sec: f64,
    /// Median algorithmic data-movement bandwidth (`GB/s`).
    pub throughput_gb_per_sec: f64,
    /// Number of samples routed to the left child.
    pub left_count: usize,
    /// Number of samples routed to the right child.
    pub right_count: usize,
    /// Exact order-sensitive 64-bit FNV-1a checksum over `(left_count, right_count, active[range])`.
    pub ordered_checksum_u64: u64,
    /// Hex-formatted `0x{:016x}` order-sensitive checksum.
    pub ordered_checksum_hex: String,
    /// Order-independent 64-bit multiset checksum verifying exact left/right partition sets.
    pub multiset_checksum_u64: u64,
    /// Hex-formatted `0x{:016x}` multiset checksum.
    pub multiset_checksum_hex: String,
    /// Hardware performance counter summary when `--perf-stat` succeeded on Linux.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub perf_stat: Option<PerfStatSummary>,
}

/// Paired speedup comparison between a baseline and optimized partition variant.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct PartitionSpeedupSummary {
    /// Suite slug (`"partition-dense"` or `"partition-sparse"`).
    pub suite: String,
    /// Canonical workload identifier.
    pub workload: String,
    /// Baseline variant identifier (numerator latency).
    pub baseline_variant: String,
    /// Optimized variant identifier (denominator latency).
    pub optimized_variant: String,
    /// Baseline median latency per split (ns).
    pub baseline_median_ns: f64,
    /// Optimized median latency per split (ns).
    pub optimized_median_ns: f64,
    /// Median speedup ratio (`baseline_median_ns / optimized_median_ns`).
    pub median_speedup_ratio: f64,
    /// Baseline mean latency per split (ns).
    pub baseline_mean_ns: f64,
    /// Optimized mean latency per split (ns).
    pub optimized_mean_ns: f64,
    /// Mean speedup ratio (`baseline_mean_ns / optimized_mean_ns`).
    pub mean_speedup_ratio: f64,
}

/// Top-level structured report emitted by `arborsum-bench bench-m2`.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct M2BenchReport {
    /// Workspace facade version (`arborsum::VERSION`).
    pub arborsum_version: String,
    /// Selected benchmark suite slug.
    pub suite: String,
    /// Effective dataset scale slug.
    pub scale: String,
    /// Explicit CLI thread override, if any.
    pub requested_threads: Option<usize>,
    /// Effective worker thread count executed.
    pub effective_threads: usize,
    /// Configured [`ThreadPool`] busy-wait spin iterations.
    pub spin_iters: u32,
    /// Selected determinism filter slug.
    pub deterministic_mode: String,
    /// Selected partition backend filter slug.
    pub backend_mode: String,
    /// Whether the host CPU supports AVX2 at runtime.
    pub avx2_available: bool,
    /// Whether fast `--smoke` dimensions and iteration counts were used.
    pub smoke: bool,
    /// Optional CPU affinity mask configured via `--pin-cpus`.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub pin_cpus: Option<String>,
    /// Preflight `perf stat` availability result when `--perf-stat` was requested.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub perf_availability: Option<PerfAvailability>,
    /// Detected host CPU and L3-cache topology.
    pub topology: TopologySummary,
    /// Runtime hardware, toolchain, and Git provenance manifest.
    #[serde(default)]
    pub environment: RunEnvironment,
    /// Streaming quantization benchmark results.
    pub quantize_entries: Vec<QuantizeBenchEntry>,
    /// Dense and sparse sample partitioning benchmark results.
    pub partition_entries: Vec<PartitionBenchEntry>,
    /// Derived AVX2-vs-Scalar and Sparse-vs-Dense speedup ratios.
    pub speedups: Vec<PartitionSpeedupSummary>,
}

/// Executes the configured Milestone M2 micro-benchmarks and returns a structured report.
pub fn run_m2_bench(config: &M2BenchConfig) -> Result<M2BenchReport> {
    let topology = CpuTopology::detect();
    let effective_threads = config.validate(&topology)?;
    let effective_scale = config.effective_scale();
    let avx2_available = is_avx2_available();

    let perf_availability = config.perf_stat.then(probe_perf_availability);
    let can_collect_perf = matches!(perf_availability, Some(PerfAvailability::Available { .. }));

    let pool_nt = ThreadPool::with_spin_iters(effective_threads, config.spin_iters)?;
    let pool_1t = ThreadPool::with_spin_iters(1, config.spin_iters)?;

    let mut quantize_entries = Vec::new();
    let mut partition_entries = Vec::new();
    let mut speedups = Vec::new();

    if config.suite.includes_quantize_dense() {
        quantize_entries.push(bench_dense_row_stream(effective_scale, &pool_nt, &pool_1t)?);
    }

    if config.suite.includes_quantize_sparse() {
        quantize_entries.push(bench_wide_sparse_csr_stream(effective_scale, &pool_nt)?);
    }

    if config.suite.includes_partition_dense() {
        let mut dense_entries =
            run_partition_dense_suite(config, effective_scale, avx2_available, &pool_nt, &pool_1t)?;
        if can_collect_perf {
            attach_perf_stat_counters(config, effective_threads, &mut dense_entries)?;
        }
        collect_dense_speedups(&dense_entries, &mut speedups);
        partition_entries.extend(dense_entries);
    }

    if config.suite.includes_partition_sparse() {
        let sparse_entries =
            run_partition_sparse_suite(config.deterministic, effective_scale, &pool_nt, &pool_1t)?;
        collect_sparse_speedups(&sparse_entries, &mut speedups);
        partition_entries.extend(sparse_entries);
    }

    Ok(M2BenchReport {
        arborsum_version: arborsum::VERSION.to_string(),
        suite: config.suite.slug().to_string(),
        scale: effective_scale.slug().to_string(),
        requested_threads: config.threads,
        effective_threads,
        spin_iters: config.spin_iters,
        deterministic_mode: config.deterministic.slug().to_string(),
        backend_mode: config.backend.slug().to_string(),
        avx2_available,
        smoke: config.is_smoke(),
        pin_cpus: config.pin_cpus.clone(),
        perf_availability,
        topology: TopologySummary::from_topology(&topology),
        environment: RunEnvironment::detect(&topology),
        quantize_entries,
        partition_entries,
        speedups,
    })
}

/// Internal single-variant worker entrypoint invoked under `taskset` + `perf stat --no-scale`
/// when `--perf-stat` is enabled on `arborsum-bench bench-m2`.
pub fn run_m2_perf_worker(config: &M2BenchConfig, worker_spec: &str) -> Result<()> {
    let Some((workload_name, variant_name)) = worker_spec.split_once(':') else {
        return Err(ArborError::InvalidConfig {
            field: "perf_worker",
            reason: format!("expected '<workload>:<variant>', got '{worker_spec}'"),
        });
    };

    let topology = CpuTopology::detect();
    let effective_threads = config.validate(&topology)?;
    let effective_scale = config.effective_scale();
    let pool_nt = ThreadPool::with_spin_iters(effective_threads, config.spin_iters)?;
    let pool_1t = ThreadPool::with_spin_iters(1, config.spin_iters)?;

    let workloads = build_dense_partition_workloads(effective_scale)?;
    let Some(wl) = workloads.iter().find(|w| w.name == workload_name) else {
        return Err(ArborError::InvalidConfig {
            field: "perf_worker",
            reason: format!("unknown partition-dense workload '{workload_name}'"),
        });
    };

    let expected = compute_dense_partition_reference(wl)?;
    let det_block_size = det_block_size_for_scale(effective_scale);

    let entry = match variant_name {
        "scalar_branchy_1t" => bench_dense_branchy_variant(wl, &expected)?,
        "scalar_branchless_1t" => bench_dense_data_partition_variant(
            wl,
            &expected,
            DenseVariantSpec {
                variant: "scalar_branchless_1t",
                backend: PartitionBackend::Scalar,
                backend_slug: "scalar",
                deterministic: true,
                det_block_size,
            },
            &pool_1t,
        )?,
        "scalar_det_nt" => bench_dense_data_partition_variant(
            wl,
            &expected,
            DenseVariantSpec {
                variant: "scalar_det_nt",
                backend: PartitionBackend::Scalar,
                backend_slug: "scalar",
                deterministic: true,
                det_block_size,
            },
            &pool_nt,
        )?,
        "scalar_fast_nt" => bench_dense_data_partition_variant(
            wl,
            &expected,
            DenseVariantSpec {
                variant: "scalar_fast_nt",
                backend: PartitionBackend::Scalar,
                backend_slug: "scalar",
                deterministic: false,
                det_block_size,
            },
            &pool_nt,
        )?,
        "avx2_det_1t" => bench_dense_data_partition_variant(
            wl,
            &expected,
            DenseVariantSpec {
                variant: "avx2_det_1t",
                backend: PartitionBackend::Avx2,
                backend_slug: "avx2",
                deterministic: true,
                det_block_size,
            },
            &pool_1t,
        )?,
        "avx2_det_nt" => bench_dense_data_partition_variant(
            wl,
            &expected,
            DenseVariantSpec {
                variant: "avx2_det_nt",
                backend: PartitionBackend::Avx2,
                backend_slug: "avx2",
                deterministic: true,
                det_block_size,
            },
            &pool_nt,
        )?,
        "avx2_fast_nt" => bench_dense_data_partition_variant(
            wl,
            &expected,
            DenseVariantSpec {
                variant: "avx2_fast_nt",
                backend: PartitionBackend::Avx2,
                backend_slug: "avx2",
                deterministic: false,
                det_block_size,
            },
            &pool_nt,
        )?,
        _ => {
            return Err(ArborError::InvalidConfig {
                field: "perf_worker",
                reason: format!("unknown partition-dense variant '{variant_name}'"),
            });
        }
    };

    black_box(entry.ordered_checksum_u64 ^ entry.multiset_checksum_u64);
    Ok(())
}

/// Renders an [`M2BenchReport`] as GitHub-Flavored Markdown tables.
#[must_use]
pub fn render_m2_bench_markdown(report: &M2BenchReport) -> String {
    let mut out = String::new();
    let _ = writeln!(
        out,
        "# ArborSum M2 Micro-Benchmark Report (v{})\n",
        report.arborsum_version
    );
    append_environment_markdown(&mut out, &report.environment);

    let thread_origin = match report.requested_threads {
        Some(n) => format!("{n} (explicit)"),
        None => format!("{} (topology auto)", report.effective_threads),
    };
    let mode = if report.smoke { "smoke" } else { "full" };
    let pin_str = report.pin_cpus.as_deref().unwrap_or("unpinned");
    let _ = writeln!(
        out,
        "- **Config:** suite=`{}`, scale=`{}`, threads=`{}`, spin_iters=`{}`, deterministic=`{}`, backend=`{}`, avx2_available=`{}`, mode=`{}`, pin_cpus=`{}`",
        report.suite,
        report.scale,
        thread_origin,
        report.spin_iters,
        report.deterministic_mode,
        report.backend_mode,
        report.avx2_available,
        mode,
        pin_str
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
    if let Some(avail) = &report.perf_availability {
        let _ = writeln!(
            out,
            "- **`perf stat` Status:** {}",
            format_perf_availability(avail)
        );
    }
    out.push('\n');

    if !report.quantize_entries.is_empty() {
        let _ = writeln!(out, "## Streaming Quantization Throughput\n");
        let _ = writeln!(
            out,
            "| Benchmark | Format | Shape | Block | Threads | Pass 1 (ms) | Pass 2 (ms) | Median (ms) | P95 (ms) | Mean (ms) | Mrows/s | Logical GB/s | Physical GB/s | Parity | Checksum |"
        );
        let _ = writeln!(
            out,
            "| :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | :---: | :--- |"
        );
        for q in &report.quantize_entries {
            let _ = writeln!(
                out,
                "| `{}` | `{}` | {} x {} | {} | {} | {:.2} | {:.2} | {:.2} | {:.2} | {:.2} | {:.2} | {:.2} | {:.2} | {} | `{}` |",
                q.benchmark,
                q.input_format,
                q.n_rows,
                q.n_cols,
                q.block_rows,
                q.threads,
                q.pass1_median_ms,
                q.pass2_median_ms,
                q.total_stats.median_ns * 1e-6,
                q.total_stats.p95_ns * 1e-6,
                q.total_stats.mean_ns * 1e-6,
                q.throughput_mrows_per_sec,
                q.logical_gb_per_sec,
                q.physical_gb_per_sec,
                if q.parity_verified { "PASS" } else { "FAIL" },
                q.checksum_hex
            );
        }

        let _ = writeln!(out, "\n## Quantized Memory Footprint & Compression\n");
        let _ = writeln!(
            out,
            "| Benchmark | Raw f32 (MiB) | Raw f64 (MiB) | Quantized (MiB) | Ratio vs f32 | Ratio vs f64 | DenseU8 | SparseU8 | SparseU16 | Trivial | Sparse NNZ |"
        );
        let _ = writeln!(
            out,
            "| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |"
        );
        for q in &report.quantize_entries {
            let mib = 1024.0 * 1024.0;
            let _ = writeln!(
                out,
                "| `{}` | {:.2} | {:.2} | {:.2} | {:.2}x | {:.2}x | {} | {} | {} | {} | {} |",
                q.benchmark,
                q.raw_f32_bytes as f64 / mib,
                q.raw_f64_bytes as f64 / mib,
                q.quantized_memory_bytes as f64 / mib,
                q.compression_vs_f32,
                q.compression_vs_f64,
                q.num_dense_u8_cols,
                q.num_sparse_u8_cols,
                q.num_sparse_u16_cols,
                q.num_trivial_cols,
                q.sparse_total_nnz
            );
        }
        out.push('\n');
    }

    if !report.partition_entries.is_empty() {
        let _ = writeln!(out, "## Sample Partitioning Throughput & Latency\n");
        let _ = writeln!(
            out,
            "| Suite | Workload | Variant | Backend | Det | Threads | Rows | Median (us) | P95 (us) | Mean (us) | Mrows/s | GB/s | Left / Right | Multiset Checksum |"
        );
        let _ = writeln!(
            out,
            "| :--- | :--- | :--- | :--- | :---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | :--- |"
        );
        for p in &report.partition_entries {
            let _ = writeln!(
                out,
                "| `{}` | `{}` | `{}` | `{}` | {} | {} | {} | {:.2} | {:.2} | {:.2} | {:.2} | {:.2} | {} / {} | `{}` |",
                p.suite,
                p.workload,
                p.variant,
                p.backend,
                p.deterministic,
                p.threads,
                p.partitioned_rows,
                p.stats.median_ns * 1e-3,
                p.stats.p95_ns * 1e-3,
                p.stats.mean_ns * 1e-3,
                p.throughput_mrows_per_sec,
                p.throughput_gb_per_sec,
                p.left_count,
                p.right_count,
                p.multiset_checksum_hex
            );
        }
        out.push('\n');
    }

    if !report.speedups.is_empty() {
        let _ = writeln!(
            out,
            "## Speedup Ratios (AVX2 vs Scalar & Sparse vs Dense)\n"
        );
        let _ = writeln!(
            out,
            "| Suite | Workload | Baseline | Optimized | Baseline Median (us) | Optimized Median (us) | Speedup (Median) | Speedup (Mean) |"
        );
        let _ = writeln!(
            out,
            "| :--- | :--- | :--- | :--- | ---: | ---: | ---: | ---: |"
        );
        for s in &report.speedups {
            let _ = writeln!(
                out,
                "| `{}` | `{}` | `{}` | `{}` | {:.2} | {:.2} | {:.2}x | {:.2}x |",
                s.suite,
                s.workload,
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

    let perf_rows: Vec<&PartitionBenchEntry> = report
        .partition_entries
        .iter()
        .filter(|e| e.perf_stat.is_some())
        .collect();
    if !perf_rows.is_empty() {
        let _ = writeln!(
            out,
            "## Hardware Performance Counters (`perf stat --no-scale`)\n"
        );
        let _ = writeln!(
            out,
            "| Workload | Variant | IPC | Branches | Branch Misses | Branch Miss % | LLC Miss % | L1d Core Miss % |"
        );
        let _ = writeln!(
            out,
            "| :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: |"
        );
        for p in perf_rows {
            if let Some(perf) = &p.perf_stat {
                let ipc = perf
                    .derived
                    .ipc
                    .map_or_else(|| "-".to_string(), |v| format!("{v:.2}"));
                let branches = perf
                    .totals
                    .branch_instructions
                    .map_or_else(|| "-".to_string(), |v| v.to_string());
                let branch_misses = perf
                    .totals
                    .branch_misses
                    .map_or_else(|| "-".to_string(), |v| v.to_string());
                let branch_pct = perf
                    .derived
                    .branch_miss_rate
                    .map_or_else(|| "-".to_string(), |v| format!("{:.2}%", v * 100.0));
                let llc_pct = perf
                    .derived
                    .cache_miss_rate
                    .map_or_else(|| "-".to_string(), |v| format!("{:.2}%", v * 100.0));
                let l1d_pct = perf
                    .derived
                    .l1d_miss_rate_core
                    .map_or_else(|| "-".to_string(), |v| format!("{:.2}%", v * 100.0));
                let _ = writeln!(
                    out,
                    "| `{}` | `{}` | {} | {} | {} | {} | {} | {} |",
                    p.workload,
                    p.variant,
                    ipc,
                    branches,
                    branch_misses,
                    branch_pct,
                    llc_pct,
                    l1d_pct
                );
            }
        }
        out.push('\n');
    }

    out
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

#[inline]
fn fnv1a_u64(mut hash: u64, word: u64) -> u64 {
    hash ^= word;
    hash.wrapping_mul(FNV1A_PRIME)
}

#[inline]
fn fnv1a_bytes_fast(mut hash: u64, bytes: &[u8]) -> u64 {
    let (chunks, rem) = bytes.as_chunks::<8>();
    for &arr in chunks {
        hash = fnv1a_u64(hash, u64::from_le_bytes(arr));
    }
    for &b in rem {
        hash ^= u64::from(b);
        hash = hash.wrapping_mul(FNV1A_PRIME);
    }
    hash
}

#[inline]
fn fnv1a_u32_slice(mut hash: u64, slice: &[u32]) -> u64 {
    let (chunks, rem) = slice.as_chunks::<2>();
    for &[a, b] in chunks {
        let word = u64::from(a) | (u64::from(b) << 32);
        hash = fnv1a_u64(hash, word);
    }
    if let Some(&tail) = rem.first() {
        hash = fnv1a_u64(hash, u64::from(tail));
    }
    hash
}

#[inline]
fn fnv1a_u16_slice(mut hash: u64, slice: &[u16]) -> u64 {
    let (chunks, rem) = slice.as_chunks::<4>();
    for &[a, b, c, d] in chunks {
        let word =
            u64::from(a) | (u64::from(b) << 16) | (u64::from(c) << 32) | (u64::from(d) << 48);
        hash = fnv1a_u64(hash, word);
    }
    for &v in rem {
        hash = fnv1a_u64(hash, u64::from(v));
    }
    hash
}

#[inline]
fn splitmix_mix64(mut z: u64) -> u64 {
    z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
    z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
    z ^ (z >> 31)
}

/// Computes a deterministic 64-bit FNV-1a checksum over all columns and metadata of `dataset`.
fn quantized_dataset_checksum(dataset: &QuantizedDataset) -> u64 {
    let mut hash = FNV1A_OFFSET;
    hash = fnv1a_u64(hash, dataset.n_rows() as u64);
    hash = fnv1a_u64(hash, dataset.n_features() as u64);

    for (col, meta) in dataset.columns().iter().zip(dataset.column_metas().iter()) {
        hash = fnv1a_u64(hash, u64::from(meta.num_bins));
        hash = fnv1a_u64(hash, u64::from(meta.default_bin));
        hash = fnv1a_u64(hash, u64::from(meta.most_freq_bin));
        hash = fnv1a_u64(hash, meta.missing_bin.map_or(u64::MAX, u64::from));
        match col {
            FeatureColumn::Trivial { num_rows } => {
                hash = fnv1a_u64(hash, 0);
                hash = fnv1a_u64(hash, *num_rows as u64);
            }
            FeatureColumn::DenseU4 {
                num_rows,
                packed_bins,
            } => {
                hash = fnv1a_u64(hash, 4);
                hash = fnv1a_u64(hash, *num_rows as u64);
                hash = fnv1a_bytes_fast(hash, packed_bins.as_slice());
            }
            FeatureColumn::DenseU8 { bins } => {
                hash = fnv1a_u64(hash, 1);
                hash = fnv1a_u64(hash, bins.len() as u64);
                hash = fnv1a_bytes_fast(hash, bins.as_slice());
            }
            FeatureColumn::DenseU16 { bins } => {
                hash = fnv1a_u64(hash, 5);
                hash = fnv1a_u64(hash, bins.len() as u64);
                hash = fnv1a_u16_slice(hash, bins.as_slice());
            }
            FeatureColumn::SparseU8 {
                num_rows,
                row_indices,
                bins,
                most_freq_bin,
            } => {
                hash = fnv1a_u64(hash, 2);
                hash = fnv1a_u64(hash, *num_rows as u64);
                hash = fnv1a_u64(hash, u64::from(*most_freq_bin));
                hash = fnv1a_u64(hash, row_indices.len() as u64);
                hash = fnv1a_u32_slice(hash, row_indices.as_slice());
                hash = fnv1a_bytes_fast(hash, bins.as_slice());
            }
            FeatureColumn::SparseU16 {
                num_rows,
                row_indices,
                bins,
                most_freq_bin,
            } => {
                hash = fnv1a_u64(hash, 3);
                hash = fnv1a_u64(hash, *num_rows as u64);
                hash = fnv1a_u64(hash, u64::from(*most_freq_bin));
                hash = fnv1a_u64(hash, row_indices.len() as u64);
                hash = fnv1a_u32_slice(hash, row_indices.as_slice());
                hash = fnv1a_u16_slice(hash, bins.as_slice());
            }
        }
    }

    hash
}

/// Counts column storage layouts and total sparse non-default entries across a [`QuantizedDataset`].
fn summarize_column_layouts(dataset: &QuantizedDataset) -> (usize, usize, usize, usize, usize) {
    let mut trivial = 0usize;
    let mut dense_u8 = 0usize;
    let mut sparse_u8 = 0usize;
    let mut sparse_u16 = 0usize;
    let mut sparse_nnz = 0usize;

    for col in dataset.columns() {
        match col {
            FeatureColumn::Trivial { .. } => trivial += 1,
            FeatureColumn::DenseU4 { .. }
            | FeatureColumn::DenseU8 { .. }
            | FeatureColumn::DenseU16 { .. } => dense_u8 += 1,
            FeatureColumn::SparseU8 { row_indices, .. } => {
                sparse_u8 += 1;
                sparse_nnz += row_indices.len();
            }
            FeatureColumn::SparseU16 { row_indices, .. } => {
                sparse_u16 += 1;
                sparse_nnz += row_indices.len();
            }
        }
    }

    (trivial, dense_u8, sparse_u8, sparse_u16, sparse_nnz)
}

/// Benchmark 1A: Streaming row-major `f32` quantization through [`StreamingRowBlockBuilder`].
fn bench_dense_row_stream(
    scale: M2Scale,
    pool_nt: &ThreadPool,
    pool_1t: &ThreadPool,
) -> Result<QuantizeBenchEntry> {
    let (n_rows, n_cols, block_rows, subsample_for_bin, warmup_iters, timed_iters) = match scale {
        M2Scale::Smoke => (2_000usize, 24usize, 512usize, 1_024usize, 1usize, 3usize),
        M2Scale::Standard => (
            200_000usize,
            64usize,
            DEFAULT_STREAMING_BLOCK_ROWS,
            200_000usize,
            1usize,
            5usize,
        ),
        M2Scale::Full => (
            1_000_000usize,
            64usize,
            DEFAULT_STREAMING_BLOCK_ROWS,
            200_000usize,
            1usize,
            5usize,
        ),
    };

    let spec = SyntheticSpec {
        kind: WorkloadKind::DenseRegression,
        scale: scale.into(),
        n_rows,
        n_cols,
        seed: M2_BENCH_SEED,
    };
    let ds = spec.generate()?;
    let view = RowMajorView::try_new(&ds.features, ds.n_rows, ds.n_cols)?;
    let binning = BinningConfig {
        subsample_for_bin,
        ..BinningConfig::default()
    };
    let det_cfg = DeterminismConfig {
        seed: M2_BENCH_SEED,
        deterministic: true,
        ..DeterminismConfig::default()
    };

    let run_once = |pool: &ThreadPool| -> Result<(u128, u128, QuantizedDataset)> {
        let t1 = Instant::now();
        let mut builder =
            StreamingRowBlockBuilder::try_new(ds.feature_kinds.clone(), binning, det_cfg)?;
        let mut start = 0usize;
        while start < n_rows {
            let end = (start + block_rows).min(n_rows);
            let sub = view.slice_rows(start..end)?;
            builder.push_pass1(black_box(RowBlockView::from(sub)), pool)?;
            start = end;
        }
        let mut quantizer = builder.finish_pass1(pool)?;
        let p1_ns = t1.elapsed().as_nanos();

        let t2 = Instant::now();
        let mut start = 0usize;
        while start < n_rows {
            let end = (start + block_rows).min(n_rows);
            let sub = view.slice_rows(start..end)?;
            quantizer.push_pass2(black_box(RowBlockView::from(sub)), pool)?;
            start = end;
        }
        let (qds, mappers) = quantizer.finish()?;
        let p2_ns = t2.elapsed().as_nanos();
        black_box(mappers.len());
        Ok((p1_ns, p2_ns, qds))
    };

    for _ in 0..warmup_iters {
        let (_, _, qds) = run_once(pool_nt)?;
        black_box(qds.memory_bytes());
    }

    let mut p1_samples = Vec::with_capacity(timed_iters);
    let mut p2_samples = Vec::with_capacity(timed_iters);
    let mut total_samples = Vec::with_capacity(timed_iters);
    let mut expected_checksum: Option<u64> = None;
    let mut last_qds: Option<QuantizedDataset> = None;

    for _ in 0..timed_iters {
        let (p1_ns, p2_ns, qds) = run_once(pool_nt)?;
        let csum = black_box(quantized_dataset_checksum(&qds));
        if let Some(prev) = expected_checksum {
            if csum != prev {
                return Err(ArborError::InvalidData {
                    context: "bench_dense_row_stream",
                    reason: format!(
                        "nondeterministic quantized checksum across iterations: expected 0x{prev:016x}, got 0x{csum:016x}"
                    ),
                });
            }
        } else {
            expected_checksum = Some(csum);
        }
        p1_samples.push(p1_ns);
        p2_samples.push(p2_ns);
        total_samples.push(p1_ns.saturating_add(p2_ns));
        last_qds = Some(qds);
    }

    let Some(qds) = last_qds else {
        return Err(ArborError::InvalidData {
            context: "bench_dense_row_stream",
            reason: "no timed quantization iterations executed".to_string(),
        });
    };
    let checksum_u64 = expected_checksum.unwrap_or(0);

    // Verify 1T vs NT bit-exact quantization determinism (full matrix in smoke; 4,096-row prefix in larger scales).
    let verify_rows = n_rows.min(4_096);
    let verify_view = view.slice_rows(0..verify_rows)?;
    let (q_1t, m_1t) = QuantizedDataset::from_row_major_f32(
        verify_view,
        &ds.feature_kinds,
        &binning,
        &det_cfg,
        pool_1t,
    )?;
    let (q_nt, m_nt) = QuantizedDataset::from_row_major_f32(
        verify_view,
        &ds.feature_kinds,
        &binning,
        &det_cfg,
        pool_nt,
    )?;
    if q_1t != q_nt || m_1t != m_nt {
        return Err(ArborError::InvalidData {
            context: "bench_dense_row_stream",
            reason:
                "1T vs NT streaming quantization produced differing QuantizedDataset or BinMappers"
                    .to_string(),
        });
    }

    let p1_stats = compute_latency_stats_from_durations(&p1_samples, 1)?;
    let p2_stats = compute_latency_stats_from_durations(&p2_samples, 1)?;
    let total_stats = compute_latency_stats_from_durations(&total_samples, 1)?;

    let raw_f32_bytes = n_rows * n_cols * core::mem::size_of::<f32>();
    let raw_f64_bytes = n_rows * n_cols * core::mem::size_of::<f64>();
    let quantized_memory_bytes = qds.memory_bytes();
    let column_data_bytes = qds.column_data_bytes();
    let median_secs = (total_stats.median_ns * 1e-9).max(1e-12);
    let (
        num_trivial_cols,
        num_dense_u8_cols,
        num_sparse_u8_cols,
        num_sparse_u16_cols,
        sparse_total_nnz,
    ) = summarize_column_layouts(&qds);

    Ok(QuantizeBenchEntry {
        benchmark: "dense_row_stream".to_string(),
        input_format: "row-major-f32".to_string(),
        n_rows,
        n_cols,
        block_rows,
        threads: pool_nt.num_threads(),
        warmup_iters,
        timed_iters,
        raw_f32_bytes,
        raw_f64_bytes,
        physical_input_bytes: raw_f32_bytes,
        csr_nnz: None,
        csr_density: None,
        quantized_memory_bytes,
        column_data_bytes,
        compression_vs_f32: (raw_f32_bytes as f64) / (quantized_memory_bytes.max(1) as f64),
        compression_vs_f64: (raw_f64_bytes as f64) / (quantized_memory_bytes.max(1) as f64),
        num_trivial_cols,
        num_dense_u8_cols,
        num_sparse_u8_cols,
        num_sparse_u16_cols,
        sparse_total_nnz,
        pass1_median_ms: p1_stats.median_ns * 1e-6,
        pass1_mean_ms: p1_stats.mean_ns * 1e-6,
        pass2_median_ms: p2_stats.median_ns * 1e-6,
        pass2_mean_ms: p2_stats.mean_ns * 1e-6,
        total_stats,
        throughput_mrows_per_sec: (n_rows as f64) / median_secs / 1e6,
        throughput_mcells_per_sec: ((n_rows * n_cols) as f64) / median_secs / 1e6,
        logical_gb_per_sec: (raw_f32_bytes as f64) / median_secs / 1e9,
        physical_gb_per_sec: (raw_f32_bytes as f64) / median_secs / 1e9,
        parity_verified: true,
        checksum_u64,
        checksum_hex: format!("0x{checksum_u64:016x}"),
    })
}

/// Benchmark 1B: Zero-copy [`CsrView`] streaming quantization of `WideSparseEfb` with
/// bit-exact [`RowMajorView`] parity verification.
fn bench_wide_sparse_csr_stream(scale: M2Scale, pool: &ThreadPool) -> Result<QuantizeBenchEntry> {
    // Spec §6.2: `WideSparseEfb` (`40,000 x 400` standard/full CSR or `2,000 x 120` smoke).
    let (wl_scale, block_rows, subsample_for_bin, warmup_iters, timed_iters) = match scale {
        M2Scale::Smoke => (WorkloadScale::Smoke, 512usize, 1_024usize, 1usize, 3usize),
        M2Scale::Standard | M2Scale::Full => (
            WorkloadScale::Standard,
            DEFAULT_STREAMING_BLOCK_ROWS,
            40_000usize,
            1usize,
            5usize,
        ),
    };

    let spec = SyntheticSpec::for_workload(WorkloadKind::WideSparseEfb, wl_scale, M2_BENCH_SEED);
    let ds = spec.generate()?;
    let csr = ds.to_csr()?;
    let csr_view = CsrView::from_csr_matrix(&csr)?;
    let n_rows = ds.n_rows;
    let n_cols = ds.n_cols;

    let binning = BinningConfig {
        subsample_for_bin,
        enable_efb: false,
        ..BinningConfig::default()
    };
    let det_cfg = DeterminismConfig {
        seed: M2_BENCH_SEED,
        deterministic: true,
        ..DeterminismConfig::default()
    };

    let run_once = || -> Result<(u128, u128, QuantizedDataset, arborsum_core::BinMappers)> {
        let t1 = Instant::now();
        let mut builder =
            StreamingRowBlockBuilder::try_new(ds.feature_kinds.clone(), binning, det_cfg)?;
        let mut start = 0usize;
        while start < n_rows {
            let end = (start + block_rows).min(n_rows);
            let sub = csr_view.slice_rows(start..end)?;
            builder.push_pass1(black_box(RowBlockView::from(sub)), pool)?;
            start = end;
        }
        let mut quantizer = builder.finish_pass1(pool)?;
        let p1_ns = t1.elapsed().as_nanos();

        let t2 = Instant::now();
        let mut start = 0usize;
        while start < n_rows {
            let end = (start + block_rows).min(n_rows);
            let sub = csr_view.slice_rows(start..end)?;
            quantizer.push_pass2(black_box(RowBlockView::from(sub)), pool)?;
            start = end;
        }
        let (qds, mappers) = quantizer.finish()?;
        let p2_ns = t2.elapsed().as_nanos();
        Ok((p1_ns, p2_ns, qds, mappers))
    };

    for _ in 0..warmup_iters {
        let (_, _, qds, mappers) = run_once()?;
        black_box((qds.memory_bytes(), mappers.len()));
    }

    let mut p1_samples = Vec::with_capacity(timed_iters);
    let mut p2_samples = Vec::with_capacity(timed_iters);
    let mut total_samples = Vec::with_capacity(timed_iters);
    let mut expected_checksum: Option<u64> = None;
    let mut last_result: Option<(QuantizedDataset, arborsum_core::BinMappers)> = None;

    for _ in 0..timed_iters {
        let (p1_ns, p2_ns, qds, mappers) = run_once()?;
        let csum = black_box(quantized_dataset_checksum(&qds));
        if let Some(prev) = expected_checksum {
            if csum != prev {
                return Err(ArborError::InvalidData {
                    context: "bench_wide_sparse_csr_stream",
                    reason: format!(
                        "nondeterministic CSR quantized checksum: expected 0x{prev:016x}, got 0x{csum:016x}"
                    ),
                });
            }
        } else {
            expected_checksum = Some(csum);
        }
        p1_samples.push(p1_ns);
        p2_samples.push(p2_ns);
        total_samples.push(p1_ns.saturating_add(p2_ns));
        last_result = Some((qds, mappers));
    }

    let Some((qds_csr, mappers_csr)) = last_result else {
        return Err(ArborError::InvalidData {
            context: "bench_wide_sparse_csr_stream",
            reason: "no timed CSR quantization iterations executed".to_string(),
        });
    };
    let checksum_u64 = expected_checksum.unwrap_or(0);

    // Mandatory spec verification: bit-exact column equality between `CsrView` and `RowMajorView`.
    let rm_view = RowMajorView::try_new(&ds.features, n_rows, n_cols)?;
    let (qds_dense, mappers_dense) =
        QuantizedDataset::from_row_major_f32(rm_view, &ds.feature_kinds, &binning, &det_cfg, pool)?;
    if qds_csr != qds_dense || mappers_csr != mappers_dense {
        return Err(ArborError::InvalidData {
            context: "bench_wide_sparse_csr_stream",
            reason: "CsrView streaming quantization diverged from RowMajorView quantization"
                .to_string(),
        });
    }

    let p1_stats = compute_latency_stats_from_durations(&p1_samples, 1)?;
    let p2_stats = compute_latency_stats_from_durations(&p2_samples, 1)?;
    let total_stats = compute_latency_stats_from_durations(&total_samples, 1)?;

    let raw_f32_bytes = n_rows * n_cols * core::mem::size_of::<f32>();
    let raw_f64_bytes = n_rows * n_cols * core::mem::size_of::<f64>();
    let physical_input_bytes = csr.indptr.len() * core::mem::size_of::<usize>()
        + csr.indices.len() * core::mem::size_of::<u32>()
        + csr.values.len() * core::mem::size_of::<f32>();
    let quantized_memory_bytes = qds_csr.memory_bytes();
    let column_data_bytes = qds_csr.column_data_bytes();
    let median_secs = (total_stats.median_ns * 1e-9).max(1e-12);
    let (
        num_trivial_cols,
        num_dense_u8_cols,
        num_sparse_u8_cols,
        num_sparse_u16_cols,
        sparse_total_nnz,
    ) = summarize_column_layouts(&qds_csr);

    Ok(QuantizeBenchEntry {
        benchmark: "wide_sparse_csr_stream".to_string(),
        input_format: "csr-f32".to_string(),
        n_rows,
        n_cols,
        block_rows,
        threads: pool.num_threads(),
        warmup_iters,
        timed_iters,
        raw_f32_bytes,
        raw_f64_bytes,
        physical_input_bytes,
        csr_nnz: Some(csr.nnz()),
        csr_density: Some(csr.density()),
        quantized_memory_bytes,
        column_data_bytes,
        compression_vs_f32: (raw_f32_bytes as f64) / (quantized_memory_bytes.max(1) as f64),
        compression_vs_f64: (raw_f64_bytes as f64) / (quantized_memory_bytes.max(1) as f64),
        num_trivial_cols,
        num_dense_u8_cols,
        num_sparse_u8_cols,
        num_sparse_u16_cols,
        sparse_total_nnz,
        pass1_median_ms: p1_stats.median_ns * 1e-6,
        pass1_mean_ms: p1_stats.mean_ns * 1e-6,
        pass2_median_ms: p2_stats.median_ns * 1e-6,
        pass2_mean_ms: p2_stats.mean_ns * 1e-6,
        total_stats,
        throughput_mrows_per_sec: (n_rows as f64) / median_secs / 1e6,
        throughput_mcells_per_sec: ((n_rows * n_cols) as f64) / median_secs / 1e6,
        logical_gb_per_sec: (raw_f32_bytes as f64) / median_secs / 1e9,
        physical_gb_per_sec: (physical_input_bytes as f64) / median_secs / 1e9,
        parity_verified: true,
        checksum_u64,
        checksum_hex: format!("0x{checksum_u64:016x}"),
    })
}

/// Owned split rule for benchmark workloads (numerical threshold or categorical bitset).
#[derive(Clone, Debug)]
enum OwnedSplitKind {
    Numerical { threshold: u16 },
    CategoricalBitset { words: Vec<u64> },
}

#[derive(Clone, Debug)]
struct OwnedSplitDecision {
    kind: OwnedSplitKind,
    missing_bin: Option<u16>,
    default_left: bool,
}

impl OwnedSplitDecision {
    #[inline]
    fn as_decision(&self) -> SplitDecision<'_> {
        let kind = match &self.kind {
            OwnedSplitKind::Numerical { threshold } => SplitKind::Numerical {
                threshold: *threshold,
            },
            OwnedSplitKind::CategoricalBitset { words } => SplitKind::CategoricalBitset {
                left_bitset: words.as_slice(),
            },
        };
        SplitDecision {
            kind,
            missing_bin: self.missing_bin,
            default_left: self.default_left,
        }
    }
}

/// Deterministic dense `u8` sample partitioning workload.
struct DensePartitionWorkload {
    name: &'static str,
    total_rows: usize,
    num_bins: u16,
    bins: AlignedVec<u8, 64>,
    range: NodeRange,
    initial_indices: Vec<u32>,
    decision: OwnedSplitDecision,
    warmup_iters: usize,
    timed_iters: usize,
}

/// Exact reference output fingerprint for verifying partition variants.
#[derive(Clone, Copy, Debug)]
struct PartitionReference {
    left_count: usize,
    right_count: usize,
    ordered_checksum: u64,
    multiset_checksum: u64,
}

#[inline]
fn det_block_size_for_scale(scale: M2Scale) -> usize {
    match scale {
        // Exercises parallel deterministic prefix-sum even on `1,024`-row smoke leaves.
        M2Scale::Smoke => 512,
        M2Scale::Standard | M2Scale::Full => 2_048,
    }
}

fn generate_dense_numerical_bins(n_rows: usize, seed: u64) -> Result<AlignedVec<u8, 64>> {
    let mut bins = AlignedVec::<u8, 64>::try_zeroed(n_rows)?;
    let mut rng = SplitMix64::new(seed);
    // 255 bins: 0..=253 finite uniform, 254 = missing (~5% missing rate).
    for slot in bins.as_mut_slice() {
        let x = rng.next_u64();
        let is_missing = x.is_multiple_of(20);
        *slot = if is_missing {
            254
        } else {
            ((x >> 8) % 254) as u8
        };
    }
    Ok(bins)
}

fn generate_dense_categorical_bins(n_rows: usize, seed: u64) -> Result<AlignedVec<u8, 64>> {
    let mut bins = AlignedVec::<u8, 64>::try_zeroed(n_rows)?;
    let mut rng = SplitMix64::new(seed);
    // 65 bins: 0..64 categories + bin 64 missing (~2% missing rate).
    for slot in bins.as_mut_slice() {
        let x = rng.next_u64();
        let is_missing = x.is_multiple_of(50);
        *slot = if is_missing {
            64
        } else {
            ((x >> 8) & 63) as u8
        };
    }
    Ok(bins)
}

fn build_scattered_sorted_indices(
    total_rows: usize,
    leaf_rows: usize,
    seed: u64,
) -> Result<Vec<u32>> {
    if leaf_rows == 0 || leaf_rows > total_rows {
        return Err(ArborError::InvalidData {
            context: "build_scattered_sorted_indices",
            reason: format!("invalid leaf_rows={leaf_rows} for total_rows={total_rows}"),
        });
    }
    let stride = total_rows / leaf_rows;
    let mut rng = SplitMix64::new(seed);
    let mut out = Vec::with_capacity(leaf_rows);
    for k in 0..leaf_rows {
        let base = k * stride;
        let jitter = if stride > 1 {
            (rng.next_u64() as usize) % stride
        } else {
            0
        };
        out.push((base + jitter) as u32);
    }
    Ok(out)
}

fn build_dense_partition_workloads(scale: M2Scale) -> Result<Vec<DensePartitionWorkload>> {
    let (total_rows, leaf_rows, root_warm, root_iters, leaf_warm, leaf_iters) = match scale {
        M2Scale::Smoke => (4_096usize, 1_024usize, 2usize, 10usize, 2usize, 10usize),
        M2Scale::Standard => (250_000usize, 32_768usize, 3usize, 20usize, 5usize, 40usize),
        M2Scale::Full => (
            1_000_000usize,
            32_768usize,
            5usize,
            30usize,
            5usize,
            60usize,
        ),
    };

    let num_bins_data = generate_dense_numerical_bins(total_rows, M2_BENCH_SEED ^ 0x101)?;
    let full_indices: Vec<u32> = (0..total_rows).map(|i| i as u32).collect();

    // 1. `root_contiguous_50_50`: 0..N contiguous, 50% split + 5% NaN routed left.
    let root_wl = DensePartitionWorkload {
        name: "root_contiguous_50_50",
        total_rows,
        num_bins: 255,
        bins: num_bins_data.clone(),
        range: NodeRange::new(0, total_rows),
        initial_indices: full_indices.clone(),
        decision: OwnedSplitDecision {
            kind: OwnedSplitKind::Numerical { threshold: 120 },
            missing_bin: Some(254),
            default_left: true,
        },
        warmup_iters: root_warm,
        timed_iters: root_iters,
    };

    // 2. `scattered_leaf_32k_50_50`: 32,768 scattered sorted indices across N rows (1,024 in smoke).
    let leaf_indices =
        build_scattered_sorted_indices(total_rows, leaf_rows, M2_BENCH_SEED ^ 0x202)?;
    let leaf_start = 64usize.min(total_rows - leaf_rows);
    let leaf_wl = DensePartitionWorkload {
        name: "scattered_leaf_32k_50_50",
        total_rows,
        num_bins: 255,
        bins: num_bins_data,
        range: NodeRange::new(leaf_start, leaf_rows),
        initial_indices: leaf_indices,
        decision: OwnedSplitDecision {
            kind: OwnedSplitKind::Numerical { threshold: 120 },
            missing_bin: Some(254),
            default_left: true,
        },
        warmup_iters: leaf_warm,
        timed_iters: leaf_iters,
    };

    // 3. `categorical_bitset_50_50`: 0..N, 64-category alternating bitset split.
    let cat_bins = generate_dense_categorical_bins(total_rows, M2_BENCH_SEED ^ 0x303)?;
    let cat_wl = DensePartitionWorkload {
        name: "categorical_bitset_50_50",
        total_rows,
        num_bins: 65,
        bins: cat_bins,
        range: NodeRange::new(0, total_rows),
        initial_indices: full_indices,
        decision: OwnedSplitDecision {
            kind: OwnedSplitKind::CategoricalBitset {
                words: vec![0xAAAA_AAAA_AAAA_AAAAu64],
            },
            missing_bin: Some(64),
            default_left: false,
        },
        warmup_iters: root_warm,
        timed_iters: root_iters,
    };

    Ok(vec![root_wl, leaf_wl, cat_wl])
}

/// Computes exact ordered and order-independent multiset checksums for a partitioned slice.
fn compute_partition_checksums(
    active: &[u32],
    left_range: NodeRange,
    right_range: NodeRange,
) -> Result<(u64, u64)> {
    let Some(left_slice) = active.get(left_range.as_range()) else {
        return Err(ArborError::InvalidData {
            context: "compute_partition_checksums",
            reason: "left_range out of bounds".to_string(),
        });
    };
    let Some(right_slice) = active.get(right_range.as_range()) else {
        return Err(ArborError::InvalidData {
            context: "compute_partition_checksums",
            reason: "right_range out of bounds".to_string(),
        });
    };

    let mut ordered = FNV1A_OFFSET;
    ordered = fnv1a_u64(ordered, left_slice.len() as u64);
    ordered = fnv1a_u64(ordered, right_slice.len() as u64);
    ordered = fnv1a_u32_slice(ordered, left_slice);
    ordered = fnv1a_u32_slice(ordered, right_slice);

    let summarize_multiset = |slice: &[u32]| -> (u64, u64, u64) {
        let mut xor_acc = 0u64;
        let mut sum_a = 0u64;
        let mut sum_b = 0u64;
        for &rid in slice {
            let h1 = splitmix_mix64(u64::from(rid));
            let h2 = splitmix_mix64(u64::from(rid) ^ 0x9E37_79B9_7F4A_7C15);
            xor_acc ^= h1;
            sum_a = sum_a.wrapping_add(h1);
            sum_b = sum_b.wrapping_add(h2);
        }
        (xor_acc, sum_a, sum_b)
    };

    let (lx, la, lb) = summarize_multiset(left_slice);
    let (rx, ra, rb) = summarize_multiset(right_slice);

    let mut multiset = FNV1A_OFFSET;
    multiset = fnv1a_u64(multiset, left_slice.len() as u64);
    multiset = fnv1a_u64(multiset, right_slice.len() as u64);
    multiset = fnv1a_u64(multiset, lx);
    multiset = fnv1a_u64(multiset, la);
    multiset = fnv1a_u64(multiset, lb);
    multiset = fnv1a_u64(multiset, rx);
    multiset = fnv1a_u64(multiset, ra);
    multiset = fnv1a_u64(multiset, rb);

    Ok((ordered, multiset))
}

fn compute_dense_partition_reference(wl: &DensePartitionWorkload) -> Result<PartitionReference> {
    let decision = wl.decision.as_decision();
    let bins = wl.bins.as_slice();
    let mut left = Vec::with_capacity(wl.initial_indices.len());
    let mut right = Vec::with_capacity(wl.initial_indices.len());

    for &rid in &wl.initial_indices {
        let Some(&b) = bins.get(rid as usize) else {
            return Err(ArborError::InvalidData {
                context: "compute_dense_partition_reference",
                reason: format!("index {rid} out of bounds for len={}", bins.len()),
            });
        };
        if decision.eval_bin(u16::from(b)) {
            left.push(rid);
        } else {
            right.push(rid);
        }
    }

    let left_count = left.len();
    let right_count = right.len();
    let mut combined = Vec::with_capacity(left_count + right_count);
    combined.extend_from_slice(&left);
    combined.extend_from_slice(&right);

    let (ordered_checksum, multiset_checksum) = compute_partition_checksums(
        &combined,
        NodeRange::new(0, left_count),
        NodeRange::new(left_count, right_count),
    )?;
    Ok(PartitionReference {
        left_count,
        right_count,
        ordered_checksum,
        multiset_checksum,
    })
}

struct VerifyPartitionCtx<'a> {
    context: &'static str,
    workload: &'a str,
    variant: &'a str,
    range: NodeRange,
    require_ordered: bool,
}

fn verify_partition_result(
    ctx: &VerifyPartitionCtx<'_>,
    children: (NodeRange, NodeRange),
    active: &[u32],
    expected: &PartitionReference,
) -> Result<(u64, u64)> {
    let (left_range, right_range) = children;
    if left_range.start != ctx.range.start
        || right_range.start != ctx.range.start + left_range.len
        || left_range.len + right_range.len != ctx.range.len
    {
        return Err(ArborError::InvalidData {
            context: ctx.context,
            reason: format!(
                "{}/{}: invalid child ranges left={left_range:?} right={right_range:?} for parent={:?}",
                ctx.workload, ctx.variant, ctx.range
            ),
        });
    }
    if left_range.len != expected.left_count || right_range.len != expected.right_count {
        return Err(ArborError::InvalidData {
            context: ctx.context,
            reason: format!(
                "{}/{}: split count mismatch expected ({}, {}), got ({}, {})",
                ctx.workload,
                ctx.variant,
                expected.left_count,
                expected.right_count,
                left_range.len,
                right_range.len
            ),
        });
    }

    let (ordered, multiset) = compute_partition_checksums(active, left_range, right_range)?;
    if multiset != expected.multiset_checksum {
        return Err(ArborError::InvalidData {
            context: ctx.context,
            reason: format!(
                "{}/{}: multiset checksum mismatch expected 0x{:016x}, got 0x{multiset:016x}",
                ctx.workload, ctx.variant, expected.multiset_checksum
            ),
        });
    }
    if ctx.require_ordered && ordered != expected.ordered_checksum {
        return Err(ArborError::InvalidData {
            context: ctx.context,
            reason: format!(
                "{}/{}: ordered checksum mismatch expected 0x{:016x}, got 0x{ordered:016x}",
                ctx.workload, ctx.variant, expected.ordered_checksum
            ),
        });
    }

    Ok((ordered, multiset))
}

/// Safe branchy scalar baseline demonstrating branch-misprediction cost on 50/50 splits.
fn split_dense_u8_scalar_branchy(
    indices: &mut DoubleIndexBuf,
    range: NodeRange,
    bins: &[u8],
    decision: SplitDecision<'_>,
) -> Result<(NodeRange, NodeRange)> {
    let (active_all, scratch_all) = indices.both_mut();
    let active = &mut active_all[range.as_range()];
    let scratch = &mut scratch_all[range.as_range()];

    let mut n_left = 0usize;
    let mut n_right = 0usize;
    for i in 0..active.len() {
        let rid = active[i];
        let Some(&b) = bins.get(rid as usize) else {
            return Err(ArborError::InvalidData {
                context: "split_dense_u8_scalar_branchy",
                reason: format!("sample index {rid} out of bounds for len={}", bins.len()),
            });
        };
        let go_left = decision.eval_bin(u16::from(b));
        if black_box(go_left) {
            active[n_left] = rid;
            n_left += 1;
        } else {
            scratch[n_right] = rid;
            n_right += 1;
        }
    }
    if n_right > 0 {
        active[n_left..range.len].copy_from_slice(&scratch[..n_right]);
    }
    Ok((
        NodeRange::new(range.start, n_left),
        NodeRange::new(range.start + n_left, n_right),
    ))
}

struct DenseVariantSpec {
    variant: &'static str,
    backend: PartitionBackend,
    backend_slug: &'static str,
    deterministic: bool,
    det_block_size: usize,
}

fn bench_dense_branchy_variant(
    wl: &DensePartitionWorkload,
    expected: &PartitionReference,
) -> Result<PartitionBenchEntry> {
    let mut indices = DoubleIndexBuf::try_new(wl.total_rows)?;
    let decision = wl.decision.as_decision();
    let bins = black_box(wl.bins.as_slice());

    for _ in 0..wl.warmup_iters {
        indices.active_mut()[wl.range.as_range()].copy_from_slice(&wl.initial_indices);
        let res = split_dense_u8_scalar_branchy(&mut indices, wl.range, bins, decision)?;
        black_box(res);
    }

    let mut durations_ns = Vec::with_capacity(wl.timed_iters);
    let mut last_ranges = (NodeRange::new(0, 0), NodeRange::new(0, 0));

    for _ in 0..wl.timed_iters {
        indices.active_mut()[wl.range.as_range()].copy_from_slice(&wl.initial_indices);
        let t0 = Instant::now();
        let ranges =
            split_dense_u8_scalar_branchy(black_box(&mut indices), wl.range, bins, decision)?;
        let dt_ns = t0.elapsed().as_nanos();
        black_box((ranges, indices.active().as_ptr()));
        durations_ns.push(dt_ns);
        last_ranges = ranges;
    }

    let (ordered, multiset) = verify_partition_result(
        &VerifyPartitionCtx {
            context: "bench_dense_branchy_variant",
            workload: wl.name,
            variant: "scalar_branchy_1t",
            range: wl.range,
            require_ordered: true,
        },
        last_ranges,
        indices.active(),
        expected,
    )?;

    let stats = compute_latency_stats_from_durations(&durations_ns, 1)?;
    let median_secs = (stats.median_ns * 1e-9).max(1e-12);
    let rows = wl.range.len;
    let logical_bytes = rows * DENSE_PARTITION_BYTES_PER_ROW;

    Ok(PartitionBenchEntry {
        suite: "partition-dense".to_string(),
        workload: wl.name.to_string(),
        variant: "scalar_branchy_1t".to_string(),
        backend: "scalar-branchy".to_string(),
        deterministic: true,
        threads: 1,
        total_rows: wl.total_rows,
        partitioned_rows: rows,
        warmup_iters: wl.warmup_iters,
        timed_iters: wl.timed_iters,
        batch_size: 1,
        stats,
        throughput_mrows_per_sec: (rows as f64) / median_secs / 1e6,
        throughput_gb_per_sec: (logical_bytes as f64) / median_secs / 1e9,
        left_count: last_ranges.0.len,
        right_count: last_ranges.1.len,
        ordered_checksum_u64: ordered,
        ordered_checksum_hex: format!("0x{ordered:016x}"),
        multiset_checksum_u64: multiset,
        multiset_checksum_hex: format!("0x{multiset:016x}"),
        perf_stat: None,
    })
}

fn bench_dense_data_partition_variant(
    wl: &DensePartitionWorkload,
    expected: &PartitionReference,
    spec: DenseVariantSpec,
    pool: &ThreadPool,
) -> Result<PartitionBenchEntry> {
    let mut indices = DoubleIndexBuf::try_new(wl.total_rows)?;
    let mut partitioner =
        DataPartition::try_new(wl.total_rows, pool.num_threads())?.with_backend(spec.backend);
    let column = PartitionColumn::DenseU8 {
        bins: wl.bins.as_slice(),
        num_bins: wl.num_bins,
    };
    let decision = wl.decision.as_decision();
    let det_cfg = DeterminismConfig {
        seed: M2_BENCH_SEED,
        deterministic: spec.deterministic,
        deterministic_row_block_size: spec.det_block_size,
    };

    for _ in 0..wl.warmup_iters {
        indices.active_mut()[wl.range.as_range()].copy_from_slice(&wl.initial_indices);
        let res = partitioner.split(&mut indices, wl.range, column, decision, &det_cfg, pool)?;
        black_box(res);
    }

    let mut durations_ns = Vec::with_capacity(wl.timed_iters);
    let mut last_ranges = (NodeRange::new(0, 0), NodeRange::new(0, 0));

    for _ in 0..wl.timed_iters {
        indices.active_mut()[wl.range.as_range()].copy_from_slice(&wl.initial_indices);
        let t0 = Instant::now();
        let ranges = partitioner.split(
            black_box(&mut indices),
            wl.range,
            column,
            decision,
            &det_cfg,
            pool,
        )?;
        let dt_ns = t0.elapsed().as_nanos();
        black_box((ranges, indices.active().as_ptr()));
        durations_ns.push(dt_ns);
        last_ranges = ranges;
    }

    let (ordered, multiset) = verify_partition_result(
        &VerifyPartitionCtx {
            context: "bench_dense_data_partition_variant",
            workload: wl.name,
            variant: spec.variant,
            range: wl.range,
            require_ordered: spec.deterministic,
        },
        last_ranges,
        indices.active(),
        expected,
    )?;

    let stats = compute_latency_stats_from_durations(&durations_ns, 1)?;
    let median_secs = (stats.median_ns * 1e-9).max(1e-12);
    let rows = wl.range.len;
    let logical_bytes = rows * DENSE_PARTITION_BYTES_PER_ROW;

    Ok(PartitionBenchEntry {
        suite: "partition-dense".to_string(),
        workload: wl.name.to_string(),
        variant: spec.variant.to_string(),
        backend: spec.backend_slug.to_string(),
        deterministic: spec.deterministic,
        threads: pool.num_threads(),
        total_rows: wl.total_rows,
        partitioned_rows: rows,
        warmup_iters: wl.warmup_iters,
        timed_iters: wl.timed_iters,
        batch_size: 1,
        stats,
        throughput_mrows_per_sec: (rows as f64) / median_secs / 1e6,
        throughput_gb_per_sec: (logical_bytes as f64) / median_secs / 1e9,
        left_count: last_ranges.0.len,
        right_count: last_ranges.1.len,
        ordered_checksum_u64: ordered,
        ordered_checksum_hex: format!("0x{ordered:016x}"),
        multiset_checksum_u64: multiset,
        multiset_checksum_hex: format!("0x{multiset:016x}"),
        perf_stat: None,
    })
}

fn run_partition_dense_suite(
    config: &M2BenchConfig,
    scale: M2Scale,
    avx2_available: bool,
    pool_nt: &ThreadPool,
    pool_1t: &ThreadPool,
) -> Result<Vec<PartitionBenchEntry>> {
    let workloads = build_dense_partition_workloads(scale)?;
    let det_block_size = det_block_size_for_scale(scale);
    let run_avx2 = config.backend.run_avx2()
        && (avx2_available || matches!(config.backend, M2BackendMode::Avx2));
    let multi_thread = pool_nt.num_threads() > 1;
    let mut entries = Vec::new();

    for wl in &workloads {
        let expected = compute_dense_partition_reference(wl)?;

        if config.backend.run_scalar() {
            if config.deterministic.run_deterministic() {
                entries.push(bench_dense_branchy_variant(wl, &expected)?);
                entries.push(bench_dense_data_partition_variant(
                    wl,
                    &expected,
                    DenseVariantSpec {
                        variant: "scalar_branchless_1t",
                        backend: PartitionBackend::Scalar,
                        backend_slug: "scalar",
                        deterministic: true,
                        det_block_size,
                    },
                    pool_1t,
                )?);
                if multi_thread {
                    entries.push(bench_dense_data_partition_variant(
                        wl,
                        &expected,
                        DenseVariantSpec {
                            variant: "scalar_det_nt",
                            backend: PartitionBackend::Scalar,
                            backend_slug: "scalar",
                            deterministic: true,
                            det_block_size,
                        },
                        pool_nt,
                    )?);
                }
            }
            if config.deterministic.run_fast() && !run_avx2 {
                entries.push(bench_dense_data_partition_variant(
                    wl,
                    &expected,
                    DenseVariantSpec {
                        variant: "scalar_fast_nt",
                        backend: PartitionBackend::Scalar,
                        backend_slug: "scalar",
                        deterministic: false,
                        det_block_size,
                    },
                    pool_nt,
                )?);
            }
        }

        if run_avx2 {
            if config.deterministic.run_deterministic() {
                let avx1 = bench_dense_data_partition_variant(
                    wl,
                    &expected,
                    DenseVariantSpec {
                        variant: "avx2_det_1t",
                        backend: PartitionBackend::Avx2,
                        backend_slug: "avx2",
                        deterministic: true,
                        det_block_size,
                    },
                    pool_1t,
                )?;
                let avx1_ordered = avx1.ordered_checksum_u64;
                entries.push(avx1);

                if multi_thread {
                    let avx_nt = bench_dense_data_partition_variant(
                        wl,
                        &expected,
                        DenseVariantSpec {
                            variant: "avx2_det_nt",
                            backend: PartitionBackend::Avx2,
                            backend_slug: "avx2",
                            deterministic: true,
                            det_block_size,
                        },
                        pool_nt,
                    )?;
                    if avx_nt.ordered_checksum_u64 != avx1_ordered {
                        return Err(ArborError::InvalidData {
                            context: "run_partition_dense_suite",
                            reason: format!(
                                "{}: deterministic 1T AVX2 checksum (0x{avx1_ordered:016x}) != NT AVX2 checksum ({})",
                                wl.name, avx_nt.ordered_checksum_hex
                            ),
                        });
                    }
                    entries.push(avx_nt);
                }
            }
            if config.deterministic.run_fast() {
                entries.push(bench_dense_data_partition_variant(
                    wl,
                    &expected,
                    DenseVariantSpec {
                        variant: "avx2_fast_nt",
                        backend: PartitionBackend::Avx2,
                        backend_slug: "avx2",
                        deterministic: false,
                        det_block_size,
                    },
                    pool_nt,
                )?);
            }
        }

        if matches!(config.backend, M2BackendMode::Both) && is_partition_avx512_available() {
            if config.deterministic.run_deterministic() {
                let avx512_1 = bench_dense_data_partition_variant(
                    wl,
                    &expected,
                    DenseVariantSpec {
                        variant: "avx512_det_1t",
                        backend: PartitionBackend::Avx512,
                        backend_slug: "avx512",
                        deterministic: true,
                        det_block_size,
                    },
                    pool_1t,
                )?;
                let avx512_1_ordered = avx512_1.ordered_checksum_u64;
                entries.push(avx512_1);

                if multi_thread {
                    let avx512_nt = bench_dense_data_partition_variant(
                        wl,
                        &expected,
                        DenseVariantSpec {
                            variant: "avx512_det_nt",
                            backend: PartitionBackend::Avx512,
                            backend_slug: "avx512",
                            deterministic: true,
                            det_block_size,
                        },
                        pool_nt,
                    )?;
                    if avx512_nt.ordered_checksum_u64 != avx512_1_ordered {
                        return Err(ArborError::InvalidData {
                            context: "run_partition_dense_suite",
                            reason: format!(
                                "{}: deterministic 1T AVX-512 checksum (0x{avx512_1_ordered:016x}) != NT AVX-512 checksum ({})",
                                wl.name, avx512_nt.ordered_checksum_hex
                            ),
                        });
                    }
                    entries.push(avx512_nt);
                }
            }
            if config.deterministic.run_fast() {
                entries.push(bench_dense_data_partition_variant(
                    wl,
                    &expected,
                    DenseVariantSpec {
                        variant: "avx512_fast_nt",
                        backend: PartitionBackend::Avx512,
                        backend_slug: "avx512",
                        deterministic: false,
                        det_block_size,
                    },
                    pool_nt,
                )?);
            }
        }
    }

    Ok(entries)
}

fn attach_perf_stat_counters(
    config: &M2BenchConfig,
    effective_threads: usize,
    entries: &mut [PartitionBenchEntry],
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
            "bench-m2".to_string(),
            "--scale".to_string(),
            config.effective_scale().slug().to_string(),
            "--threads".to_string(),
            effective_threads.to_string(),
            "--spin-iters".to_string(),
            config.spin_iters.to_string(),
            "--perf-worker".to_string(),
            format!("{}:{}", entry.workload, entry.variant),
        ];
        if config.is_smoke() {
            args.push("--smoke".to_string());
        }
        let outcome = run_monitored_command(&exe, &args, &opts)?;
        if !outcome.status.success() {
            return Err(ArborError::InvalidData {
                context: "attach_perf_stat_counters",
                reason: format!(
                    "perf-worker {}:{} failed ({}): {}",
                    entry.workload,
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

/// Deterministic sparse `u8` sample partitioning workload paired with its expanded `DenseU8` oracle.
struct SparsePartitionWorkload {
    name: &'static str,
    total_rows: usize,
    num_bins: u16,
    row_indices: AlignedVec<u32, 64>,
    sparse_bins: AlignedVec<u8, 64>,
    most_freq_bin: u8,
    expanded_dense_bins: AlignedVec<u8, 64>,
    range: NodeRange,
    initial_indices: Vec<u32>,
    decision: OwnedSplitDecision,
    warmup_iters: usize,
    timed_iters: usize,
    sparse_batch_size: usize,
    omitted_gap: bool,
}

fn build_sparse_column(
    total_rows: usize,
    density_per_mille: u64,
    excluded_range: Option<NodeRange>,
    seed: u64,
) -> Result<(AlignedVec<u32, 64>, AlignedVec<u8, 64>, AlignedVec<u8, 64>)> {
    let mut rng = SplitMix64::new(seed);
    let mut dense = AlignedVec::<u8, 64>::try_zeroed(total_rows)?;
    let mut rows_tmp = Vec::new();
    let mut vals_tmp = Vec::new();

    for r in 0..total_rows {
        if let Some(ex) = excluded_range
            && r >= ex.start
            && r < ex.end()
        {
            continue;
        }
        let x = rng.next_u64();
        if (x % 1_000) < density_per_mille {
            let b = 1u8 + (((x >> 16) % 63) as u8);
            rows_tmp.push(r as u32);
            vals_tmp.push(b);
            dense[r] = b;
        }
    }

    let mut row_indices = AlignedVec::<u32, 64>::try_with_capacity(rows_tmp.len())?;
    let mut sparse_bins = AlignedVec::<u8, 64>::try_with_capacity(vals_tmp.len())?;
    for (&r, &b) in rows_tmp.iter().zip(vals_tmp.iter()) {
        row_indices.try_push(r)?;
        sparse_bins.try_push(b)?;
    }

    Ok((row_indices, sparse_bins, dense))
}

fn build_sparse_partition_workloads(scale: M2Scale) -> Result<Vec<SparsePartitionWorkload>> {
    let (
        total_rows,
        omitted_leaf_rows,
        active_warm,
        active_iters,
        omitted_warm,
        omitted_iters,
        omitted_batch,
    ) = match scale {
        M2Scale::Smoke => (
            4_096usize, 1_024usize, 2usize, 10usize, 5usize, 20usize, 10usize,
        ),
        M2Scale::Standard => (
            100_000usize,
            8_192usize,
            3usize,
            20usize,
            10usize,
            50usize,
            50usize,
        ),
        M2Scale::Full => (
            250_000usize,
            16_384usize,
            5usize,
            30usize,
            10usize,
            100usize,
            100usize,
        ),
    };

    let full_indices: Vec<u32> = (0..total_rows).map(|i| i as u32).collect();
    let active_decision = OwnedSplitDecision {
        kind: OwnedSplitKind::Numerical { threshold: 31 },
        missing_bin: None,
        default_left: false,
    };

    // 1. 95%-sparse (5% non-default = 50 per mille).
    let (ri_95, sb_95, dense_95) =
        build_sparse_column(total_rows, 50, None, M2_BENCH_SEED ^ 0x404)?;
    let wl_95 = SparsePartitionWorkload {
        name: "sparse_95_active",
        total_rows,
        num_bins: 64,
        row_indices: ri_95,
        sparse_bins: sb_95,
        most_freq_bin: 0,
        expanded_dense_bins: dense_95,
        range: NodeRange::new(0, total_rows),
        initial_indices: full_indices.clone(),
        decision: active_decision.clone(),
        warmup_iters: active_warm,
        timed_iters: active_iters,
        sparse_batch_size: 1,
        omitted_gap: false,
    };

    // 2. 99.9%-sparse (0.1% non-default = 1 per mille), exercising galloping run-copy.
    let (ri_999, sb_999, dense_999) =
        build_sparse_column(total_rows, 1, None, M2_BENCH_SEED ^ 0x505)?;
    let wl_999 = SparsePartitionWorkload {
        name: "sparse_999_active",
        total_rows,
        num_bins: 64,
        row_indices: ri_999,
        sparse_bins: sb_999,
        most_freq_bin: 0,
        expanded_dense_bins: dense_999,
        range: NodeRange::new(0, total_rows),
        initial_indices: full_indices,
        decision: active_decision.clone(),
        warmup_iters: active_warm,
        timed_iters: active_iters,
        sparse_batch_size: 1,
        omitted_gap: false,
    };

    // 3. 99.9%-sparse omitted-block leaf (`lo == hi`), exercising O(log nnz) zero-touch bypass.
    let gap_start = total_rows / 4;
    let gap_range = NodeRange::new(gap_start, omitted_leaf_rows);
    let (ri_gap, sb_gap, dense_gap) =
        build_sparse_column(total_rows, 1, Some(gap_range), M2_BENCH_SEED ^ 0x606)?;
    let gap_indices: Vec<u32> = (gap_start..gap_start + omitted_leaf_rows)
        .map(|i| i as u32)
        .collect();
    let wl_gap = SparsePartitionWorkload {
        name: "sparse_999_omitted_leaf",
        total_rows,
        num_bins: 64,
        row_indices: ri_gap,
        sparse_bins: sb_gap,
        most_freq_bin: 0,
        expanded_dense_bins: dense_gap,
        range: gap_range,
        initial_indices: gap_indices,
        decision: active_decision,
        warmup_iters: omitted_warm,
        timed_iters: omitted_iters,
        sparse_batch_size: omitted_batch,
        omitted_gap: true,
    };

    Ok(vec![wl_95, wl_999, wl_gap])
}

fn compute_sparse_partition_reference(wl: &SparsePartitionWorkload) -> Result<PartitionReference> {
    let decision = wl.decision.as_decision();
    let dense = wl.expanded_dense_bins.as_slice();
    let mut left = Vec::with_capacity(wl.initial_indices.len());
    let mut right = Vec::with_capacity(wl.initial_indices.len());

    for &rid in &wl.initial_indices {
        let Some(&b) = dense.get(rid as usize) else {
            return Err(ArborError::InvalidData {
                context: "compute_sparse_partition_reference",
                reason: format!("index {rid} out of bounds for len={}", dense.len()),
            });
        };
        if decision.eval_bin(u16::from(b)) {
            left.push(rid);
        } else {
            right.push(rid);
        }
    }

    let left_count = left.len();
    let right_count = right.len();
    let mut combined = Vec::with_capacity(left_count + right_count);
    combined.extend_from_slice(&left);
    combined.extend_from_slice(&right);

    let (ordered_checksum, multiset_checksum) = compute_partition_checksums(
        &combined,
        NodeRange::new(0, left_count),
        NodeRange::new(left_count, right_count),
    )?;
    Ok(PartitionReference {
        left_count,
        right_count,
        ordered_checksum,
        multiset_checksum,
    })
}

struct SparseVariantSpec {
    variant: &'static str,
    use_dense_ref: bool,
    deterministic: bool,
    det_block_size: usize,
    batch_size: usize,
}

fn bench_sparse_variant(
    wl: &SparsePartitionWorkload,
    expected: &PartitionReference,
    spec: SparseVariantSpec,
    pool: &ThreadPool,
) -> Result<PartitionBenchEntry> {
    let mut indices = DoubleIndexBuf::try_new(wl.total_rows)?;
    let mut partitioner = DataPartition::try_new(wl.total_rows, pool.num_threads())?;
    let column = if spec.use_dense_ref {
        PartitionColumn::DenseU8 {
            bins: wl.expanded_dense_bins.as_slice(),
            num_bins: wl.num_bins,
        }
    } else {
        PartitionColumn::SparseU8 {
            num_rows: wl.total_rows,
            num_bins: wl.num_bins,
            row_indices: wl.row_indices.as_slice(),
            bins: wl.sparse_bins.as_slice(),
            most_freq_bin: wl.most_freq_bin,
        }
    };
    let decision = wl.decision.as_decision();
    let det_cfg = DeterminismConfig {
        seed: M2_BENCH_SEED,
        deterministic: spec.deterministic,
        deterministic_row_block_size: spec.det_block_size,
    };

    let batch = spec.batch_size.max(1);
    for _ in 0..wl.warmup_iters {
        indices.active_mut()[wl.range.as_range()].copy_from_slice(&wl.initial_indices);
        for _ in 0..batch {
            let res =
                partitioner.split(&mut indices, wl.range, column, decision, &det_cfg, pool)?;
            black_box(res);
        }
    }

    let mut durations_ns = Vec::with_capacity(wl.timed_iters);
    let mut last_ranges = (NodeRange::new(0, 0), NodeRange::new(0, 0));

    for _ in 0..wl.timed_iters {
        indices.active_mut()[wl.range.as_range()].copy_from_slice(&wl.initial_indices);
        let t0 = Instant::now();
        for _ in 0..batch {
            last_ranges = partitioner.split(
                black_box(&mut indices),
                wl.range,
                column,
                decision,
                &det_cfg,
                pool,
            )?;
            black_box(last_ranges);
        }
        let dt_ns = t0.elapsed().as_nanos();
        black_box(indices.active().as_ptr());
        durations_ns.push(dt_ns);
    }

    if wl.omitted_gap
        && !spec.use_dense_ref
        && indices.active()[wl.range.as_range()] != wl.initial_indices
    {
        return Err(ArborError::InvalidData {
            context: "bench_sparse_variant",
            reason: format!(
                "{}/{}: omitted-block sparse split unexpectedly mutated active indices",
                wl.name, spec.variant
            ),
        });
    }

    let (ordered, multiset) = verify_partition_result(
        &VerifyPartitionCtx {
            context: "bench_sparse_variant",
            workload: wl.name,
            variant: spec.variant,
            range: wl.range,
            require_ordered: spec.deterministic,
        },
        last_ranges,
        indices.active(),
        expected,
    )?;

    let stats = compute_latency_stats_from_durations(&durations_ns, batch)?;
    let median_secs = (stats.median_ns * 1e-9).max(1e-12);
    let rows = wl.range.len;
    let bytes_per_row = if spec.use_dense_ref {
        DENSE_PARTITION_BYTES_PER_ROW
    } else {
        SPARSE_PARTITION_BYTES_PER_ROW
    };
    let logical_bytes = rows * bytes_per_row;

    Ok(PartitionBenchEntry {
        suite: "partition-sparse".to_string(),
        workload: wl.name.to_string(),
        variant: spec.variant.to_string(),
        backend: if spec.use_dense_ref {
            "auto".to_string()
        } else {
            "scalar".to_string()
        },
        deterministic: spec.deterministic,
        threads: pool.num_threads(),
        total_rows: wl.total_rows,
        partitioned_rows: rows,
        warmup_iters: wl.warmup_iters,
        timed_iters: wl.timed_iters * batch,
        batch_size: batch,
        stats,
        throughput_mrows_per_sec: (rows as f64) / median_secs / 1e6,
        throughput_gb_per_sec: (logical_bytes as f64) / median_secs / 1e9,
        left_count: last_ranges.0.len,
        right_count: last_ranges.1.len,
        ordered_checksum_u64: ordered,
        ordered_checksum_hex: format!("0x{ordered:016x}"),
        multiset_checksum_u64: multiset,
        multiset_checksum_hex: format!("0x{multiset:016x}"),
        perf_stat: None,
    })
}

fn run_partition_sparse_suite(
    det_mode: M2DeterminismMode,
    scale: M2Scale,
    pool_nt: &ThreadPool,
    pool_1t: &ThreadPool,
) -> Result<Vec<PartitionBenchEntry>> {
    let workloads = build_sparse_partition_workloads(scale)?;
    let det_block_size = det_block_size_for_scale(scale);
    let multi_thread = pool_nt.num_threads() > 1;
    let mut entries = Vec::new();

    for wl in &workloads {
        let expected = compute_sparse_partition_reference(wl)?;

        // Expanded `DenseU8` 1T reference baseline for Sparse-vs-Dense parity & speedup.
        let dense_ref = bench_sparse_variant(
            wl,
            &expected,
            SparseVariantSpec {
                variant: "dense_ref_1t",
                use_dense_ref: true,
                deterministic: true,
                det_block_size,
                batch_size: 1,
            },
            pool_1t,
        )?;
        let ref_ordered = dense_ref.ordered_checksum_u64;
        entries.push(dense_ref);

        if det_mode.run_deterministic() {
            let sp1 = bench_sparse_variant(
                wl,
                &expected,
                SparseVariantSpec {
                    variant: "sparse_det_1t",
                    use_dense_ref: false,
                    deterministic: true,
                    det_block_size,
                    batch_size: wl.sparse_batch_size,
                },
                pool_1t,
            )?;
            if sp1.ordered_checksum_u64 != ref_ordered {
                return Err(ArborError::InvalidData {
                    context: "run_partition_sparse_suite",
                    reason: format!(
                        "{}: sparse_det_1t checksum ({}) != dense_ref_1t checksum (0x{ref_ordered:016x})",
                        wl.name, sp1.ordered_checksum_hex
                    ),
                });
            }
            entries.push(sp1);

            if multi_thread {
                let sp_nt = bench_sparse_variant(
                    wl,
                    &expected,
                    SparseVariantSpec {
                        variant: "sparse_det_nt",
                        use_dense_ref: false,
                        deterministic: true,
                        det_block_size,
                        batch_size: wl.sparse_batch_size,
                    },
                    pool_nt,
                )?;
                if sp_nt.ordered_checksum_u64 != ref_ordered {
                    return Err(ArborError::InvalidData {
                        context: "run_partition_sparse_suite",
                        reason: format!(
                            "{}: sparse_det_nt checksum ({}) != dense_ref_1t checksum (0x{ref_ordered:016x})",
                            wl.name, sp_nt.ordered_checksum_hex
                        ),
                    });
                }
                entries.push(sp_nt);
            }
        }

        if det_mode.run_fast() {
            entries.push(bench_sparse_variant(
                wl,
                &expected,
                SparseVariantSpec {
                    variant: "sparse_fast_nt",
                    use_dense_ref: false,
                    deterministic: false,
                    det_block_size,
                    batch_size: wl.sparse_batch_size,
                },
                pool_nt,
            )?);
        }
    }

    Ok(entries)
}

fn push_speedup_if_present(
    entries: &[PartitionBenchEntry],
    workload: &str,
    baseline_variant: &str,
    optimized_variant: &str,
    out: &mut Vec<PartitionSpeedupSummary>,
) {
    let base = entries
        .iter()
        .find(|e| e.workload == workload && e.variant == baseline_variant);
    let opt = entries
        .iter()
        .find(|e| e.workload == workload && e.variant == optimized_variant);
    if let (Some(b), Some(o)) = (base, opt) {
        let median_ratio = b.stats.median_ns / o.stats.median_ns.max(1e-9);
        let mean_ratio = b.stats.mean_ns / o.stats.mean_ns.max(1e-9);
        out.push(PartitionSpeedupSummary {
            suite: b.suite.clone(),
            workload: workload.to_string(),
            baseline_variant: baseline_variant.to_string(),
            optimized_variant: optimized_variant.to_string(),
            baseline_median_ns: b.stats.median_ns,
            optimized_median_ns: o.stats.median_ns,
            median_speedup_ratio: median_ratio,
            baseline_mean_ns: b.stats.mean_ns,
            optimized_mean_ns: o.stats.mean_ns,
            mean_speedup_ratio: mean_ratio,
        });
    }
}

fn collect_dense_speedups(entries: &[PartitionBenchEntry], out: &mut Vec<PartitionSpeedupSummary>) {
    let mut seen_workloads: Vec<&str> = Vec::new();
    for e in entries {
        if !seen_workloads.contains(&e.workload.as_str()) {
            seen_workloads.push(e.workload.as_str());
        }
    }
    for wl in seen_workloads {
        push_speedup_if_present(
            entries,
            wl,
            "scalar_branchy_1t",
            "scalar_branchless_1t",
            out,
        );
        push_speedup_if_present(entries, wl, "scalar_branchy_1t", "avx2_det_1t", out);
        push_speedup_if_present(entries, wl, "scalar_branchless_1t", "avx2_det_1t", out);
        push_speedup_if_present(entries, wl, "scalar_det_nt", "avx2_det_nt", out);
        push_speedup_if_present(entries, wl, "scalar_branchy_1t", "avx2_fast_nt", out);
        push_speedup_if_present(entries, wl, "avx2_det_nt", "avx2_fast_nt", out);
    }
}

fn collect_sparse_speedups(
    entries: &[PartitionBenchEntry],
    out: &mut Vec<PartitionSpeedupSummary>,
) {
    let mut seen_workloads: Vec<&str> = Vec::new();
    for e in entries {
        if !seen_workloads.contains(&e.workload.as_str()) {
            seen_workloads.push(e.workload.as_str());
        }
    }
    for wl in seen_workloads {
        push_speedup_if_present(entries, wl, "dense_ref_1t", "sparse_det_1t", out);
        push_speedup_if_present(entries, wl, "dense_ref_1t", "sparse_det_nt", out);
        push_speedup_if_present(entries, wl, "dense_ref_1t", "sparse_fast_nt", out);
    }
}
