//! Milestone M1 parallel runtime, cache-padding, and scratch-arena micro-benchmarks.
//!
//! `m1_bench` is implemented entirely in safe Rust (`#![forbid(unsafe_code)]`) and provides
//! five reproducible micro-benchmarks for evaluating fork-join synchronization, hybrid-CPU
//! load balancing, cache-line padding, and scratch-arena reuse:
//!
//! 1. `empty_barrier`: Fork-join barrier latency over `50,000` warm iterations (`1,000` batches
//!    of `50` barriers) using [`ThreadPool::broadcast`] and 128-byte [`CachePadded`] slots.
//! 2. `small_leaf_64x256`: `64` features x `256` rows column-wise histogram construction
//!    comparing balanced `static` vs work-claiming `dynamic` scheduling.
//! 3. `med_leaf_64x4096`: `64` features x `4,096` rows column-wise histogram construction
//!    comparing balanced `static` vs work-claiming `dynamic` scheduling.
//! 4. `false_sharing`: Unpadded `Vec<AtomicU64>` vs 128-byte `Vec<CachePadded<AtomicU64>>`
//!    contention (`65,536` atomic RMW updates per thread per iteration).
//! 5. `arena_reuse`: Fresh per-iteration heap `Vec` allocations vs zero-allocation
//!    [`TrainingScratchArena`] reuse on `64` features x `4,096` rows.

#![forbid(unsafe_code)]

use std::fmt::Write as _;
use std::hint::black_box;
use std::ops::Range;
use std::sync::Mutex;
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::time::{Duration, Instant};

use arborsum_core::{
    AlignedVec, ArborError, ArenaSpec, CachePadded, CpuTopology, DEFAULT_SPIN_ITERS, GradHess,
    HistBin, OrderedGradBuf, ParallelMode, ParallelismConfig, Result, SplitMix64, ThreadPool,
    TrainingScratchArena,
};
use serde::{Deserialize, Serialize};

use crate::env_manifest::{RunEnvironment, append_environment_markdown};

/// Feature count for leaf-histogram and arena-reuse benchmarks (matches C++ baseline).
pub const M1_NUM_FEATURES: usize = 64;

/// Histogram bin count per feature (`256 * 16 B = 4,096 B` L1d-resident per feature).
pub const M1_NUM_BINS: usize = 256;

/// Row count for `small_leaf_64x256`.
pub const M1_SMALL_LEAF_ROWS: usize = 256;

/// Row count for `med_leaf_64x4096` and `arena_reuse`.
pub const M1_MED_LEAF_ROWS: usize = 4_096;

/// Deterministic SplitMix64 master seed for leaf-histogram and arena workloads.
const M1_BENCH_SEED: u64 = 0x517c_c1b7_2722_0a95;

/// Minimum warmup duration in full mode for `empty_barrier` so CPU frequency scaling settles.
const FULL_BARRIER_MIN_WARMUP: Duration = Duration::from_millis(50);

/// Maximum allowed `f64` conservation error between bin sums and exact row sums.
const CONSERVATION_TOL: f64 = 1e-9;

/// Micro-benchmark suite selector for `arborsum-bench bench-m1`.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "kebab-case")]
pub enum M1Suite {
    /// Execute all five M1 micro-benchmarks.
    #[default]
    All,
    /// Execute only `empty_barrier`.
    EmptyBarrier,
    /// Execute only `small_leaf_64x256`.
    SmallLeaf,
    /// Execute only `med_leaf_64x4096`.
    MedLeaf,
    /// Execute only `false_sharing`.
    FalseSharing,
    /// Execute only `arena_reuse`.
    ArenaReuse,
}

impl M1Suite {
    /// Canonical kebab-case CLI/report identifier.
    #[must_use]
    pub const fn slug(self) -> &'static str {
        match self {
            Self::All => "all",
            Self::EmptyBarrier => "empty-barrier",
            Self::SmallLeaf => "small-leaf",
            Self::MedLeaf => "med-leaf",
            Self::FalseSharing => "false-sharing",
            Self::ArenaReuse => "arena-reuse",
        }
    }

    #[inline]
    const fn includes(self, target: Self) -> bool {
        matches!(self, Self::All) || (self as u8) == (target as u8)
    }
}

/// Scheduling policy selector for `small_leaf_64x256` and `med_leaf_64x4096`.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "kebab-case")]
pub enum LeafSchedule {
    /// Run both `static` and `dynamic` schedules and emit their ratio.
    #[default]
    Both,
    /// Run balanced static feature partitioning only.
    Static,
    /// Run atomic work-claiming dynamic feature scheduling (`chunk = 1`) only.
    Dynamic,
}

impl LeafSchedule {
    /// Canonical kebab-case CLI/report identifier.
    #[must_use]
    pub const fn slug(self) -> &'static str {
        match self {
            Self::Both => "both",
            Self::Static => "static",
            Self::Dynamic => "dynamic",
        }
    }

    #[inline]
    const fn run_static(self) -> bool {
        matches!(self, Self::Both | Self::Static)
    }

    #[inline]
    const fn run_dynamic(self) -> bool {
        matches!(self, Self::Both | Self::Dynamic)
    }
}

/// Configuration for [`run_m1_bench`].
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct M1BenchConfig {
    /// Benchmark suite to execute.
    pub suite: M1Suite,
    /// Scheduling policy for leaf-histogram benchmarks.
    pub schedule: LeafSchedule,
    /// Explicit thread count (`None` selects `CpuTopology::detect().default_num_threads()`).
    pub threads: Option<usize>,
    /// Spin iterations before OS parking inside [`ThreadPool`].
    pub spin_iters: u32,
    /// Fast smoke iteration counts (`< 50 ms`) for CI and unit verification.
    pub smoke: bool,
}

impl Default for M1BenchConfig {
    fn default() -> Self {
        Self {
            suite: M1Suite::All,
            schedule: LeafSchedule::Both,
            threads: None,
            spin_iters: DEFAULT_SPIN_ITERS,
            smoke: false,
        }
    }
}

impl M1BenchConfig {
    /// Validates configuration against `topology` and returns the effective thread count.
    pub fn resolve_threads(&self, topology: &CpuTopology) -> Result<usize> {
        let parallel_cfg = ParallelismConfig {
            num_threads: self.threads,
            mode: ParallelMode::Auto,
        };
        topology.resolve_num_threads(&parallel_cfg)
    }
}

/// Serializable summary of [`CpuTopology::detect`].
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct TopologySummary {
    /// All online logical CPU IDs.
    pub online_cpus: Vec<u32>,
    /// Logical CPU IDs allowed by current process affinity mask.
    pub allowed_cpus: Vec<u32>,
    /// Allowed logical CPU IDs attached to a shared Level-3 cache.
    pub l3_coherent_cpus: Vec<u32>,
    /// Allowed off-ring L3-less logical CPU IDs on hybrid hosts.
    pub off_ring_cpus: Vec<u32>,
    /// OS-reported available parallelism (`std::thread::available_parallelism()`).
    pub available_parallelism: usize,
    /// Automatic default thread count selected when `--threads` is omitted.
    pub default_num_threads: usize,
    /// Whether detailed Linux sysfs topology was parsed.
    pub sysfs_detected: bool,
    /// Whether the allowed CPU mask includes off-ring L3-less cores.
    pub has_off_ring_cores: bool,
}

impl TopologySummary {
    /// Captures a serializable snapshot from `topology`.
    #[must_use]
    pub fn from_topology(topology: &CpuTopology) -> Self {
        Self {
            online_cpus: topology.online_cpus().to_vec(),
            allowed_cpus: topology.allowed_cpus().to_vec(),
            l3_coherent_cpus: topology.l3_coherent_cpus().to_vec(),
            off_ring_cpus: topology.off_ring_cpus().to_vec(),
            available_parallelism: topology.available_parallelism(),
            default_num_threads: topology.default_num_threads(),
            sysfs_detected: topology.is_sysfs_detected(),
            has_off_ring_cores: topology.has_off_ring_cores(),
        }
    }
}

/// Per-iteration latency summary statistics in nanoseconds.
#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize)]
pub struct LatencyStats {
    /// Minimum observed latency per logical iteration (ns).
    pub min_ns: f64,
    /// Median (`p50`) latency per logical iteration (ns).
    pub median_ns: f64,
    /// 95th-percentile latency per logical iteration (ns).
    pub p95_ns: f64,
    /// 99th-percentile latency per logical iteration (ns).
    pub p99_ns: f64,
    /// Maximum observed latency per logical iteration (ns).
    pub max_ns: f64,
    /// Arithmetic mean latency per logical iteration (ns).
    pub mean_ns: f64,
    /// Total elapsed wall time across all timed iterations (ms).
    pub total_ms: f64,
}

/// Single measured benchmark variant entry in [`M1BenchReport`].
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct M1BenchEntry {
    /// Canonical benchmark name (e.g. `"empty_barrier"`, `"small_leaf_64x256"`).
    pub benchmark: String,
    /// Variant or schedule name (e.g. `"broadcast"`, `"static"`, `"dynamic"`, `"unpadded"`).
    pub variant: String,
    /// Effective thread count used for this measurement.
    pub threads: usize,
    /// Number of warmup iterations executed before timing.
    pub warmup_iters: usize,
    /// Number of timed logical iterations.
    pub timed_iters: usize,
    /// Number of logical iterations grouped per clock sample (`> 1` for sub-ns barrier resolution).
    pub batch_size: usize,
    /// Latency distribution per logical iteration.
    pub stats: LatencyStats,
    /// Anti-DCE deterministic 64-bit checksum.
    pub checksum_u64: u64,
    /// Hex-formatted `0x{:016x}` checksum representation.
    pub checksum_hex: String,
    /// Maximum absolute error against the sequential `f64` reference oracle (leaf histograms).
    #[serde(skip_serializing_if = "Option::is_none")]
    pub max_ref_error: Option<f64>,
}

/// Speedup ratio comparing a paired baseline variant against an optimized variant.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct M1RatioSummary {
    /// Canonical benchmark name.
    pub benchmark: String,
    /// Baseline variant slug (numerator).
    pub baseline_variant: String,
    /// Optimized variant slug (denominator).
    pub optimized_variant: String,
    /// Baseline median latency per logical iteration (ns).
    pub baseline_median_ns: f64,
    /// Optimized median latency per logical iteration (ns).
    pub optimized_median_ns: f64,
    /// Median speedup ratio (`baseline_median_ns / optimized_median_ns`).
    pub median_speedup_ratio: f64,
    /// Baseline mean latency per logical iteration (ns).
    pub baseline_mean_ns: f64,
    /// Optimized mean latency per logical iteration (ns).
    pub optimized_mean_ns: f64,
    /// Mean speedup ratio (`baseline_mean_ns / optimized_mean_ns`).
    pub mean_speedup_ratio: f64,
}

/// Top-level structured report emitted by `arborsum-bench bench-m1`.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct M1BenchReport {
    /// Workspace facade version (`arborsum::VERSION`).
    pub arborsum_version: String,
    /// Selected benchmark suite slug.
    pub suite: String,
    /// Selected leaf-histogram scheduling policy slug.
    pub schedule: String,
    /// Explicit CLI thread override, if any.
    pub requested_threads: Option<usize>,
    /// Effective worker thread count executed.
    pub effective_threads: usize,
    /// Configured [`ThreadPool`] busy-wait spin iterations.
    pub spin_iters: u32,
    /// Whether fast `--smoke` iteration counts were used.
    pub smoke: bool,
    /// Detected host CPU and L3-cache topology.
    pub topology: TopologySummary,
    /// Runtime hardware, toolchain, and Git provenance manifest.
    #[serde(default)]
    pub environment: RunEnvironment,
    /// Measured micro-benchmark entries.
    pub entries: Vec<M1BenchEntry>,
    /// Derived baseline-vs-optimized speedup ratios.
    pub ratios: Vec<M1RatioSummary>,
}

/// Executes the configured Milestone M1 micro-benchmarks and returns a structured report.
pub fn run_m1_bench(config: &M1BenchConfig) -> Result<M1BenchReport> {
    let topology = CpuTopology::detect();
    let effective_threads = config.resolve_threads(&topology)?;
    let pool = ThreadPool::with_spin_iters(effective_threads, config.spin_iters)?;

    let mut entries = Vec::new();
    let mut ratios = Vec::new();

    if config.suite.includes(M1Suite::EmptyBarrier) {
        entries.push(bench_empty_barrier(&pool, config.smoke)?);
    }

    if config.suite.includes(M1Suite::SmallLeaf) {
        let spec = LeafSuiteSpec {
            bench_name: "small_leaf_64x256",
            nrows: M1_SMALL_LEAF_ROWS,
            warmup_iters: if config.smoke { 5 } else { 200 },
            timed_iters: if config.smoke { 20 } else { 5_000 },
        };
        run_leaf_suite(spec, config.schedule, &pool, &mut entries, &mut ratios)?;
    }

    if config.suite.includes(M1Suite::MedLeaf) {
        let spec = LeafSuiteSpec {
            bench_name: "med_leaf_64x4096",
            nrows: M1_MED_LEAF_ROWS,
            warmup_iters: if config.smoke { 3 } else { 50 },
            timed_iters: if config.smoke { 10 } else { 1_000 },
        };
        run_leaf_suite(spec, config.schedule, &pool, &mut entries, &mut ratios)?;
    }

    if config.suite.includes(M1Suite::FalseSharing) {
        let (unpadded, padded, ratio) = bench_false_sharing(&pool, config.smoke)?;
        entries.push(unpadded);
        entries.push(padded);
        ratios.push(ratio);
    }

    if config.suite.includes(M1Suite::ArenaReuse) {
        let (heap_vec, arena_reuse, ratio) = bench_arena_reuse(effective_threads, config.smoke)?;
        entries.push(heap_vec);
        entries.push(arena_reuse);
        ratios.push(ratio);
    }

    Ok(M1BenchReport {
        arborsum_version: arborsum::VERSION.to_string(),
        suite: config.suite.slug().to_string(),
        schedule: config.schedule.slug().to_string(),
        requested_threads: config.threads,
        effective_threads,
        spin_iters: config.spin_iters,
        smoke: config.smoke,
        topology: TopologySummary::from_topology(&topology),
        environment: RunEnvironment::detect(&topology),
        entries,
        ratios,
    })
}

/// Computes the exact sequential reference checksum for a leaf-histogram workload of shape
/// `64 x nrows` executed for `timed_iters` iterations.
///
/// Used both internally to verify `static` and `dynamic` schedules and externally in
/// differential parity tests.
pub fn compute_leaf_reference_checksum(nrows: usize, timed_iters: usize) -> Result<u64> {
    let data = LeafBenchData::generate(nrows)?;
    let reference = LeafReference::compute(&data)?;
    Ok(reference.expected_timed_checksum(timed_iters))
}

/// Renders an [`M1BenchReport`] as GitHub-Flavored Markdown tables.
#[must_use]
pub fn render_m1_bench_markdown(report: &M1BenchReport) -> String {
    let mut out = String::new();
    let _ = writeln!(
        out,
        "# ArborSum M1 Micro-Benchmark Report (v{})\n",
        report.arborsum_version
    );
    append_environment_markdown(&mut out, &report.environment);

    let thread_origin = match report.requested_threads {
        Some(n) => format!("{n} (explicit)"),
        None => format!("{} (topology auto)", report.effective_threads),
    };
    let mode = if report.smoke { "smoke" } else { "full" };
    let _ = writeln!(
        out,
        "- **Config:** suite=`{}`, schedule=`{}`, threads=`{}`, spin_iters=`{}`, mode=`{}`",
        report.suite, report.schedule, thread_origin, report.spin_iters, mode
    );
    let _ = writeln!(
        out,
        "- **CPU Topology:** online=`{}` ({}), allowed=`{}` ({}), l3_coherent=`{}` ({}), off_ring=`{}` ({}), available_parallelism=`{}`, default_threads=`{}`, sysfs_detected=`{}`\n",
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

    let _ = writeln!(out, "## Micro-Benchmark Latencies\n");
    let _ = writeln!(
        out,
        "| Benchmark | Variant | Threads | Iters | Batch | Median (ns) | P95 (ns) | Mean (ns) | Total (ms) | Ref Err | Checksum |"
    );
    let _ = writeln!(
        out,
        "| :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | :--- |"
    );
    for e in &report.entries {
        let err_cell = match e.max_ref_error {
            Some(err) => format!("{err:.1e}"),
            None => "-".to_string(),
        };
        let _ = writeln!(
            out,
            "| `{}` | `{}` | {} | {} | {} | {:.2} | {:.2} | {:.2} | {:.3} | {} | `{}` |",
            e.benchmark,
            e.variant,
            e.threads,
            e.timed_iters,
            e.batch_size,
            e.stats.median_ns,
            e.stats.p95_ns,
            e.stats.mean_ns,
            e.stats.total_ms,
            err_cell,
            e.checksum_hex
        );
    }

    if !report.ratios.is_empty() {
        let _ = writeln!(out, "\n## Speedup & Schedule Ratios\n");
        let _ = writeln!(
            out,
            "| Benchmark | Baseline | Optimized | Baseline Median (ns) | Optimized Median (ns) | Speedup (Median) | Speedup (Mean) |"
        );
        let _ = writeln!(out, "| :--- | :--- | :--- | ---: | ---: | ---: | ---: |");
        for r in &report.ratios {
            let _ = writeln!(
                out,
                "| `{}` | `{}` | `{}` | {:.2} | {:.2} | {:.2}x | {:.2}x |",
                r.benchmark,
                r.baseline_variant,
                r.optimized_variant,
                r.baseline_median_ns,
                r.optimized_median_ns,
                r.median_speedup_ratio,
                r.mean_speedup_ratio
            );
        }
    }

    out
}

/// Formats a sorted slice of CPU IDs as a compact Linux CPU range string (e.g., `"0-5,8,10-13"`).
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

/// Computes exact per-iteration latency statistics from raw nanosecond durations.
pub(crate) fn compute_latency_stats_from_durations(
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

/// Computes exact per-iteration latency statistics from monotonic nanosecond timestamp marks.
fn compute_latency_stats(marks: &[u128], batch_size: usize) -> Result<LatencyStats> {
    if marks.len() < 2 || batch_size == 0 {
        return Err(ArborError::InvalidData {
            context: "compute_latency_stats",
            reason: format!(
                "invalid timing marks (len={}, batch_size={batch_size})",
                marks.len()
            ),
        });
    }

    let n = marks.len() - 1;
    let divisor = batch_size as f64;
    let mut samples = Vec::with_capacity(n);
    let mut sum = 0.0f64;

    for pair in marks.windows(2) {
        let dt_ns = pair[1].saturating_sub(pair[0]) as f64 / divisor;
        samples.push(dt_ns);
        sum += dt_ns;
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
    let total_ns = marks
        .last()
        .copied()
        .unwrap_or(0)
        .saturating_sub(marks.first().copied().unwrap_or(0));

    Ok(LatencyStats {
        min_ns,
        median_ns,
        p95_ns: quantile(0.95),
        p99_ns: quantile(0.99),
        max_ns,
        mean_ns: sum / (n as f64),
        total_ms: (total_ns as f64) * 1e-6,
    })
}

fn build_ratio(
    benchmark: &str,
    baseline: &M1BenchEntry,
    optimized: &M1BenchEntry,
) -> M1RatioSummary {
    let median_ratio = baseline.stats.median_ns / optimized.stats.median_ns.max(1e-9);
    let mean_ratio = baseline.stats.mean_ns / optimized.stats.mean_ns.max(1e-9);
    M1RatioSummary {
        benchmark: benchmark.to_string(),
        baseline_variant: baseline.variant.clone(),
        optimized_variant: optimized.variant.clone(),
        baseline_median_ns: baseline.stats.median_ns,
        optimized_median_ns: optimized.stats.median_ns,
        median_speedup_ratio: median_ratio,
        baseline_mean_ns: baseline.stats.mean_ns,
        optimized_mean_ns: optimized.stats.mean_ns,
        mean_speedup_ratio: mean_ratio,
    }
}

/// Benchmark 1: Empty fork-join barrier latency via [`ThreadPool::broadcast`] + 128B padded slots.
fn bench_empty_barrier(pool: &ThreadPool, smoke: bool) -> Result<M1BenchEntry> {
    let num_threads = pool.num_threads();
    let min_warmup_iters = if smoke { 20usize } else { 1_000usize };
    let num_batches = if smoke { 20usize } else { 1_000usize };
    let batch_size = if smoke { 10usize } else { 50usize };
    let timed_iters = num_batches * batch_size;

    let slots: Vec<CachePadded<AtomicU64>> = (0..num_threads)
        .map(|_| CachePadded::new(AtomicU64::new(0)))
        .collect();

    let warm_start = Instant::now();
    let mut actual_warmup = 0usize;
    while actual_warmup < min_warmup_iters
        || (!smoke && warm_start.elapsed() < FULL_BARRIER_MIN_WARMUP)
    {
        let inc = black_box(1u64);
        pool.broadcast(|tid, _| {
            if let Some(slot) = slots.get(tid) {
                let cur = slot.load(Ordering::Relaxed);
                slot.store(cur.wrapping_add(inc), Ordering::Relaxed);
            }
        });
        actual_warmup += 1;
    }

    for slot in &slots {
        slot.store(0, Ordering::Relaxed);
    }

    let mut marks = vec![0u128; num_batches + 1];
    let origin = Instant::now();
    if let Some(first) = marks.first_mut() {
        *first = origin.elapsed().as_nanos();
    }
    for mark in marks.iter_mut().skip(1) {
        for _ in 0..batch_size {
            let inc = black_box(1u64);
            pool.broadcast(|tid, _| {
                if let Some(slot) = slots.get(tid) {
                    let cur = slot.load(Ordering::Relaxed);
                    slot.store(cur.wrapping_add(inc), Ordering::Relaxed);
                }
            });
        }
        black_box(&slots);
        *mark = origin.elapsed().as_nanos();
    }

    let mut total = 0u64;
    for slot in &slots {
        total = total.wrapping_add(slot.load(Ordering::Relaxed));
    }
    let expected = (timed_iters as u64).wrapping_mul(num_threads as u64);
    if total != expected {
        return Err(ArborError::InvalidData {
            context: "bench_empty_barrier",
            reason: format!("barrier checksum mismatch: expected {expected}, observed {total}"),
        });
    }

    let checksum = black_box(total);
    let stats = compute_latency_stats(&marks, batch_size)?;
    Ok(M1BenchEntry {
        benchmark: "empty_barrier".to_string(),
        variant: "broadcast".to_string(),
        threads: num_threads,
        warmup_iters: actual_warmup,
        timed_iters,
        batch_size,
        stats,
        checksum_u64: checksum,
        checksum_hex: format!("0x{checksum:016x}"),
        max_ref_error: None,
    })
}

/// Deterministic column-major `u8` bin matrix and interleaved `(grad, hess)` pairs
/// generated from [`SplitMix64`] for leaf-histogram benchmarking.
struct LeafBenchData {
    nrows: usize,
    bins: AlignedVec<u8, 64>,
    gh: OrderedGradBuf,
    expected_g: f64,
    expected_h: f64,
}

impl LeafBenchData {
    fn generate(nrows: usize) -> Result<Self> {
        if nrows == 0 {
            return Err(ArborError::InvalidConfig {
                field: "nrows",
                reason: "must be >= 1".to_string(),
            });
        }
        let mut rng = SplitMix64::new(M1_BENCH_SEED ^ (nrows as u64));
        let mut gh = OrderedGradBuf::try_new(nrows)?;
        let mut expected_g = 0.0f64;
        let mut expected_h = 0.0f64;
        for slot in gh.as_mut_slice() {
            let x = rng.next_u64();
            let g = (((x & 0xFFFF) as i32) - 32_768) as f32 * (1.0f32 / 32_768.0f32);
            let h = 0.05f32 + (((x >> 16) & 0xFFFF) as f32) * (0.95f32 / 65_536.0f32);
            *slot = GradHess::new(g, h);
            expected_g += f64::from(g);
            expected_h += f64::from(h);
        }

        let total_cells =
            M1_NUM_FEATURES
                .checked_mul(nrows)
                .ok_or_else(|| ArborError::InvalidConfig {
                    field: "nrows",
                    reason: format!("feature-row product overflows for nrows={nrows}"),
                })?;
        let mut bins = AlignedVec::<u8, 64>::try_zeroed(total_cells)?;
        for bin in bins.as_mut_slice() {
            *bin = (rng.next_u64() & 0xFF) as u8;
        }

        Ok(Self {
            nrows,
            bins,
            gh,
            expected_g,
            expected_h,
        })
    }
}

/// Sequential reference oracle holding exact `64 x 256` histograms for zero-error verification.
struct LeafReference {
    hists: Vec<[HistBin; M1_NUM_BINS]>,
}

impl LeafReference {
    fn compute(data: &LeafBenchData) -> Result<Self> {
        let bins = data.bins.as_slice();
        let gh = data.gh.as_slice();
        let nrows = data.nrows;
        let mut hists = Vec::with_capacity(M1_NUM_FEATURES);

        for f in 0..M1_NUM_FEATURES {
            let start = f * nrows;
            let Some(col) = bins.get(start..start + nrows) else {
                return Err(ArborError::InvalidData {
                    context: "LeafReference::compute",
                    reason: format!("column {f} out of bounds"),
                });
            };
            let mut hist = [HistBin::zero(); M1_NUM_BINS];
            accumulate_feature_bins(col, gh, &mut hist);

            let (mut sg, mut sh) = (0.0f64, 0.0f64);
            for b in &hist {
                sg += b.sum_grad;
                sh += b.sum_hess;
            }
            let err_g = (sg - data.expected_g).abs();
            let err_h = (sh - data.expected_h).abs();
            if err_g > CONSERVATION_TOL
                || err_h > CONSERVATION_TOL
                || !sg.is_finite()
                || !sh.is_finite()
            {
                return Err(ArborError::InvalidData {
                    context: "LeafReference::compute",
                    reason: format!(
                        "reference histogram conservation failed on feature {f}: err_g={err_g:.3e}, err_h={err_h:.3e}"
                    ),
                });
            }
            hists.push(hist);
        }

        Ok(Self { hists })
    }

    fn expected_timed_checksum(&self, timed_iters: usize) -> u64 {
        let mut acc = 0u64;
        for iter in 0..timed_iters {
            let f = iter & (M1_NUM_FEATURES - 1);
            let b = iter & (M1_NUM_BINS - 1);
            if let Some(hist) = self.hists.get(f) {
                acc = acc.wrapping_add(mix_probe_tag(f, iter, hist[b]));
            }
        }
        acc
    }
}

/// Shared 256 KiB (`64` features x `256` bins) 64-byte aligned leaf histogram store with
/// 128-byte isolated mutex headers to eliminate lock-word false sharing across features.
type FeatureHistStore = Vec<CachePadded<Mutex<AlignedVec<HistBin, 64>>>>;

fn allocate_feature_hists() -> Result<FeatureHistStore> {
    let mut store = Vec::with_capacity(M1_NUM_FEATURES);
    for _ in 0..M1_NUM_FEATURES {
        let buf = AlignedVec::<HistBin, 64>::try_zeroed(M1_NUM_BINS)?;
        store.push(CachePadded::new(Mutex::new(buf)));
    }
    Ok(store)
}

fn zero_feature_hists(store: &mut FeatureHistStore) -> Result<()> {
    for (f, slot) in store.iter_mut().enumerate() {
        let hist = slot.get_mut().map_err(|_| ArborError::InvalidData {
            context: "zero_feature_hists",
            reason: format!("feature {f} histogram mutex poisoned"),
        })?;
        hist.zero_fill();
    }
    Ok(())
}

#[inline]
fn accumulate_feature_bins(col: &[u8], gh: &[GradHess], hist: &mut [HistBin; M1_NUM_BINS]) {
    for (&bin, &pair) in col.iter().zip(gh.iter()) {
        let slot = &mut hist[usize::from(bin)];
        slot.sum_grad += f64::from(pair.grad);
        slot.sum_hess += f64::from(pair.hess);
    }
}

#[inline]
fn mix_probe_tag(feature: usize, iter: usize, bin: HistBin) -> u64 {
    let g_bits = bin.sum_grad.to_bits();
    let h_bits = bin.sum_hess.to_bits();
    let mut x = g_bits
        ^ h_bits.rotate_left(17)
        ^ (feature as u64).wrapping_mul(0x9E37_79B9_7F4A_7C15)
        ^ (iter as u64).wrapping_mul(0xBF58_476D_1CE4_E5B9);
    x ^= x >> 30;
    x = x.wrapping_mul(0x94D0_49BB_1331_11EB);
    x ^ (x >> 31)
}

#[inline]
fn build_feature_range(
    feat_range: Range<usize>,
    bins: &[u8],
    gh: &[GradHess],
    nrows: usize,
    feature_hists: &FeatureHistStore,
    lock_error: &AtomicBool,
) {
    for f in feat_range {
        let col_start = f * nrows;
        let (Some(col), Some(slot_lock)) =
            (bins.get(col_start..col_start + nrows), feature_hists.get(f))
        else {
            lock_error.store(true, Ordering::Relaxed);
            continue;
        };
        let Ok(mut guard) = slot_lock.try_lock() else {
            lock_error.store(true, Ordering::Relaxed);
            continue;
        };
        guard.zero_fill();
        let Ok(hist_arr) = <&mut [HistBin; M1_NUM_BINS]>::try_from(guard.as_mut_slice()) else {
            lock_error.store(true, Ordering::Relaxed);
            continue;
        };
        accumulate_feature_bins(col, gh, hist_arr);
    }
}

fn dispatch_leaf_pass(
    is_dynamic: bool,
    pool: &ThreadPool,
    bins: &[u8],
    gh: &[GradHess],
    nrows: usize,
    feature_hists: &FeatureHistStore,
    lock_error: &AtomicBool,
) {
    if is_dynamic {
        pool.for_each_dynamic(M1_NUM_FEATURES, 1, |_tid, range| {
            build_feature_range(range, bins, gh, nrows, feature_hists, lock_error);
        });
    } else {
        pool.for_each_range(M1_NUM_FEATURES, 1, |range| {
            build_feature_range(range, bins, gh, nrows, feature_hists, lock_error);
        });
    }
}

fn verify_materialized_hists(
    bench_name: &str,
    data: &LeafBenchData,
    reference: &LeafReference,
    feature_hists: &mut FeatureHistStore,
) -> Result<f64> {
    if feature_hists.len() != M1_NUM_FEATURES {
        return Err(ArborError::InvalidData {
            context: "verify_materialized_hists",
            reason: format!(
                "{bench_name}: expected {M1_NUM_FEATURES} feature slots, got {}",
                feature_hists.len()
            ),
        });
    }

    let mut max_ref_err = 0.0f64;
    let mut max_conservation_err = 0.0f64;

    for (f, (slot, expected_hist)) in feature_hists
        .iter_mut()
        .zip(reference.hists.iter())
        .enumerate()
    {
        let hist = slot.get_mut().map_err(|_| ArborError::InvalidData {
            context: "verify_materialized_hists",
            reason: format!("{bench_name}: feature {f} histogram mutex poisoned"),
        })?;
        let slice = hist.as_slice();
        if slice.len() != M1_NUM_BINS {
            return Err(ArborError::InvalidData {
                context: "verify_materialized_hists",
                reason: format!(
                    "{bench_name}: feature {f} expected {M1_NUM_BINS} bins, got {}",
                    slice.len()
                ),
            });
        }

        let mut sg = 0.0f64;
        let mut sh = 0.0f64;
        for (obs, exp) in slice.iter().zip(expected_hist.iter()) {
            let dg = (obs.sum_grad - exp.sum_grad).abs();
            let dh = (obs.sum_hess - exp.sum_hess).abs();
            if !dg.is_finite() || !dh.is_finite() {
                max_ref_err = f64::INFINITY;
            } else {
                max_ref_err = max_ref_err.max(dg).max(dh);
            }
            sg += obs.sum_grad;
            sh += obs.sum_hess;
        }
        let cg = (sg - data.expected_g).abs();
        let ch = (sh - data.expected_h).abs();
        max_conservation_err = max_conservation_err.max(cg).max(ch);
    }

    if max_ref_err != 0.0 || !max_ref_err.is_finite() || max_conservation_err > CONSERVATION_TOL {
        return Err(ArborError::InvalidData {
            context: "verify_materialized_hists",
            reason: format!(
                "{bench_name}: numerical verification failed (max_ref_err={max_ref_err:.3e}, conservation_err={max_conservation_err:.3e})"
            ),
        });
    }

    Ok(max_ref_err)
}

struct LeafSuiteSpec {
    bench_name: &'static str,
    nrows: usize,
    warmup_iters: usize,
    timed_iters: usize,
}

fn run_leaf_suite(
    spec: LeafSuiteSpec,
    schedule: LeafSchedule,
    pool: &ThreadPool,
    entries: &mut Vec<M1BenchEntry>,
    ratios: &mut Vec<M1RatioSummary>,
) -> Result<()> {
    let data = LeafBenchData::generate(spec.nrows)?;
    let reference = LeafReference::compute(&data)?;

    let mut static_entry = None;
    let mut dynamic_entry = None;

    if schedule.run_static() {
        let entry = bench_leaf_variant(&spec, false, &data, &reference, pool)?;
        static_entry = Some(entry.clone());
        entries.push(entry);
    }

    if schedule.run_dynamic() {
        let entry = bench_leaf_variant(&spec, true, &data, &reference, pool)?;
        dynamic_entry = Some(entry.clone());
        entries.push(entry);
    }

    if let (Some(st), Some(dyn_e)) = (static_entry.as_ref(), dynamic_entry.as_ref()) {
        if st.checksum_u64 != dyn_e.checksum_u64 {
            return Err(ArborError::InvalidData {
                context: "run_leaf_suite",
                reason: format!(
                    "{}: static checksum ({}) != dynamic checksum ({})",
                    spec.bench_name, st.checksum_hex, dyn_e.checksum_hex
                ),
            });
        }
        ratios.push(build_ratio(spec.bench_name, st, dyn_e));
    }

    Ok(())
}

/// Benchmarks a single leaf-histogram scheduling mode (`static` via [`ThreadPool::for_each_range`]
/// vs `dynamic` via [`ThreadPool::for_each_dynamic`]) over a simultaneously materialized `256 KiB`
/// (`64` x `256` [`HistBin`]) output store, and verifies exact `0.0` error against [`LeafReference`].
fn bench_leaf_variant(
    spec: &LeafSuiteSpec,
    is_dynamic: bool,
    data: &LeafBenchData,
    reference: &LeafReference,
    pool: &ThreadPool,
) -> Result<M1BenchEntry> {
    let bench_name = spec.bench_name;
    let warmup_iters = spec.warmup_iters;
    let timed_iters = spec.timed_iters;
    if timed_iters == 0 {
        return Err(ArborError::InvalidConfig {
            field: "timed_iters",
            reason: "must be >= 1".to_string(),
        });
    }

    let num_threads = pool.num_threads();
    let mut feature_hists = allocate_feature_hists()?;
    let lock_error = AtomicBool::new(false);
    let bins = black_box(data.bins.as_slice());
    let gh = black_box(data.gh.as_slice());
    let nrows = data.nrows;

    // Warmup pass.
    for _ in 0..warmup_iters {
        dispatch_leaf_pass(
            is_dynamic,
            pool,
            bins,
            gh,
            nrows,
            &feature_hists,
            &lock_error,
        );
    }
    if lock_error.swap(false, Ordering::Relaxed) {
        return Err(ArborError::InvalidData {
            context: "bench_leaf_variant",
            reason: format!("{bench_name}: unexpected feature lock contention during warmup"),
        });
    }

    // Clear materialized histograms before timed pass so post-loop verification cannot observe
    // stale warmup contents.
    zero_feature_hists(&mut feature_hists)?;

    // Timed pass: one post-barrier caller-side probe at `(iter & 63, iter & 255)` per iteration.
    let mut observed_checksum = 0u64;
    let mut marks = vec![0u128; timed_iters + 1];
    let origin = Instant::now();
    if let Some(first) = marks.first_mut() {
        *first = origin.elapsed().as_nanos();
    }
    for (iter, mark) in marks.iter_mut().skip(1).enumerate() {
        dispatch_leaf_pass(
            is_dynamic,
            pool,
            bins,
            gh,
            nrows,
            &feature_hists,
            &lock_error,
        );

        let probe_f = iter & (M1_NUM_FEATURES - 1);
        let probe_b = iter & (M1_NUM_BINS - 1);
        let Some(probe_slot) = feature_hists.get_mut(probe_f) else {
            return Err(ArborError::InvalidData {
                context: "bench_leaf_variant",
                reason: format!("{bench_name}: probe feature {probe_f} out of bounds"),
            });
        };
        let probe_hist = probe_slot.get_mut().map_err(|_| ArborError::InvalidData {
            context: "bench_leaf_variant",
            reason: format!("{bench_name}: feature {probe_f} mutex poisoned"),
        })?;
        let Some(&probe_bin) = probe_hist.as_slice().get(probe_b) else {
            return Err(ArborError::InvalidData {
                context: "bench_leaf_variant",
                reason: format!("{bench_name}: probe bin {probe_b} out of bounds"),
            });
        };
        observed_checksum = observed_checksum.wrapping_add(mix_probe_tag(probe_f, iter, probe_bin));
        black_box(probe_hist.as_ptr());
        *mark = origin.elapsed().as_nanos();
    }

    if lock_error.load(Ordering::Relaxed) {
        return Err(ArborError::InvalidData {
            context: "bench_leaf_variant",
            reason: format!("{bench_name}: unexpected feature lock contention during timed pass"),
        });
    }

    // Verify timed-loop post-barrier probe checksum against the sequential reference oracle.
    let expected_checksum = reference.expected_timed_checksum(timed_iters);
    if observed_checksum != expected_checksum {
        return Err(ArborError::InvalidData {
            context: "bench_leaf_variant",
            reason: format!(
                "{bench_name} ({}) timed checksum mismatch: expected 0x{expected_checksum:016x}, got 0x{observed_checksum:016x}",
                if is_dynamic { "dynamic" } else { "static" }
            ),
        });
    }

    // Verify all 64 simultaneously materialized histograms (16,384 HistBins = 256 KiB) directly
    // against LeafReference with exact 0.0 error.
    let max_ref_err = verify_materialized_hists(bench_name, data, reference, &mut feature_hists)?;

    let checksum = black_box(observed_checksum);
    let stats = compute_latency_stats(&marks, 1)?;
    Ok(M1BenchEntry {
        benchmark: bench_name.to_string(),
        variant: if is_dynamic { "dynamic" } else { "static" }.to_string(),
        threads: num_threads,
        warmup_iters,
        timed_iters,
        batch_size: 1,
        stats,
        checksum_u64: checksum,
        checksum_hex: format!("0x{checksum:016x}"),
        max_ref_error: Some(max_ref_err),
    })
}

/// Benchmark 4: False sharing on unpadded `Vec<AtomicU64>` vs 128B `Vec<CachePadded<AtomicU64>>`.
fn bench_false_sharing(
    pool: &ThreadPool,
    smoke: bool,
) -> Result<(M1BenchEntry, M1BenchEntry, M1RatioSummary)> {
    let num_threads = pool.num_threads();
    let warmup_iters = if smoke { 2usize } else { 10usize };
    let timed_iters = if smoke { 10usize } else { 200usize };
    let ops_per_thread = if smoke { 256usize } else { 65_536usize };
    let expected = (timed_iters as u64)
        .wrapping_mul(ops_per_thread as u64)
        .wrapping_mul(num_threads as u64);

    // Variant A: Unpadded 8-byte stride AtomicU64 vector (cache-line false sharing).
    let unpadded: Vec<AtomicU64> = (0..num_threads).map(|_| AtomicU64::new(0)).collect();
    for _ in 0..warmup_iters {
        let step = black_box(1u64);
        pool.broadcast(|tid, _| {
            if let Some(counter) = unpadded.get(tid) {
                for _ in 0..ops_per_thread {
                    counter.fetch_add(step, Ordering::Relaxed);
                }
            }
        });
    }
    for c in &unpadded {
        c.store(0, Ordering::Relaxed);
    }
    let mut unpadded_marks = vec![0u128; timed_iters + 1];
    let origin = Instant::now();
    if let Some(first) = unpadded_marks.first_mut() {
        *first = origin.elapsed().as_nanos();
    }
    for mark in unpadded_marks.iter_mut().skip(1) {
        let step = black_box(1u64);
        pool.broadcast(|tid, _| {
            if let Some(counter) = unpadded.get(tid) {
                for _ in 0..ops_per_thread {
                    counter.fetch_add(step, Ordering::Relaxed);
                }
            }
        });
        black_box(&unpadded);
        *mark = origin.elapsed().as_nanos();
    }
    let unpadded_sum: u64 = unpadded
        .iter()
        .fold(0u64, |acc, c| acc.wrapping_add(c.load(Ordering::Relaxed)));
    if unpadded_sum != expected {
        return Err(ArborError::InvalidData {
            context: "bench_false_sharing",
            reason: format!(
                "unpadded atomic sum mismatch: expected {expected}, observed {unpadded_sum}"
            ),
        });
    }
    let unpadded_entry = M1BenchEntry {
        benchmark: "false_sharing".to_string(),
        variant: "unpadded".to_string(),
        threads: num_threads,
        warmup_iters,
        timed_iters,
        batch_size: 1,
        stats: compute_latency_stats(&unpadded_marks, 1)?,
        checksum_u64: black_box(unpadded_sum),
        checksum_hex: format!("0x{unpadded_sum:016x}"),
        max_ref_error: None,
    };

    // Variant B: 128-byte CachePadded<AtomicU64> vector (zero L1/L2/prefetcher false sharing).
    let padded: Vec<CachePadded<AtomicU64>> = (0..num_threads)
        .map(|_| CachePadded::new(AtomicU64::new(0)))
        .collect();
    for _ in 0..warmup_iters {
        let step = black_box(1u64);
        pool.broadcast(|tid, _| {
            if let Some(counter) = padded.get(tid) {
                for _ in 0..ops_per_thread {
                    counter.fetch_add(step, Ordering::Relaxed);
                }
            }
        });
    }
    for c in &padded {
        c.store(0, Ordering::Relaxed);
    }
    let mut padded_marks = vec![0u128; timed_iters + 1];
    let origin = Instant::now();
    if let Some(first) = padded_marks.first_mut() {
        *first = origin.elapsed().as_nanos();
    }
    for mark in padded_marks.iter_mut().skip(1) {
        let step = black_box(1u64);
        pool.broadcast(|tid, _| {
            if let Some(counter) = padded.get(tid) {
                for _ in 0..ops_per_thread {
                    counter.fetch_add(step, Ordering::Relaxed);
                }
            }
        });
        black_box(&padded);
        *mark = origin.elapsed().as_nanos();
    }
    let padded_sum: u64 = padded
        .iter()
        .fold(0u64, |acc, c| acc.wrapping_add(c.load(Ordering::Relaxed)));
    if padded_sum != expected {
        return Err(ArborError::InvalidData {
            context: "bench_false_sharing",
            reason: format!(
                "padded atomic sum mismatch: expected {expected}, observed {padded_sum}"
            ),
        });
    }
    let padded_entry = M1BenchEntry {
        benchmark: "false_sharing".to_string(),
        variant: "cache_padded_128b".to_string(),
        threads: num_threads,
        warmup_iters,
        timed_iters,
        batch_size: 1,
        stats: compute_latency_stats(&padded_marks, 1)?,
        checksum_u64: black_box(padded_sum),
        checksum_hex: format!("0x{padded_sum:016x}"),
        max_ref_error: None,
    };

    let ratio = build_ratio("false_sharing", &unpadded_entry, &padded_entry);
    Ok((unpadded_entry, padded_entry, ratio))
}

#[inline]
fn partition_indices(active: &[u32], scratch: &mut [u32], split_flags: &[u8]) {
    let mut left = 0usize;
    let mut right = scratch.len();
    for &row in active {
        let idx = row as usize;
        let go_left = split_flags.get(idx).copied().unwrap_or(0) == 0;
        if go_left {
            if let Some(dst) = scratch.get_mut(left) {
                *dst = row;
            }
            left += 1;
        } else {
            right = right.saturating_sub(1);
            if let Some(dst) = scratch.get_mut(right) {
                *dst = row;
            }
        }
    }
}

/// Benchmark 5: Per-iteration fresh heap `Vec` allocations vs [`TrainingScratchArena`] reuse
/// on `64` features x `4,096` rows.
fn bench_arena_reuse(
    num_threads: usize,
    smoke: bool,
) -> Result<(M1BenchEntry, M1BenchEntry, M1RatioSummary)> {
    let nrows = M1_MED_LEAF_ROWS;
    let warmup_iters = if smoke { 3usize } else { 50usize };
    let timed_iters = if smoke { 20usize } else { 2_000usize };

    let mut rng = SplitMix64::new(M1_BENCH_SEED ^ 0xA2E4_A001u64);
    let mut source_gh = Vec::with_capacity(nrows);
    let mut split_flags = Vec::with_capacity(nrows);
    for _ in 0..nrows {
        let x = rng.next_u64();
        let g = (((x & 0xFFFF) as i32) - 32_768) as f32 * (1.0f32 / 32_768.0f32);
        let h = 0.05f32 + (((x >> 16) & 0xFFFF) as f32) * (0.95f32 / 65_536.0f32);
        source_gh.push(GradHess::new(g, h));
        split_flags.push(((x >> 32) & 1) as u8);
    }

    let source_slice = black_box(source_gh.as_slice());
    let flags_slice = black_box(split_flags.as_slice());
    let total_bins = M1_NUM_FEATURES * M1_NUM_BINS;

    // Variant A: Fresh heap Vec allocations every iteration.
    let mut heap_active: Vec<u32> = (0..nrows as u32).collect();
    for iter in 0..warmup_iters {
        let _ = run_heap_iter(
            iter,
            total_bins,
            source_slice,
            flags_slice,
            &mut heap_active,
        );
    }
    for (i, slot) in heap_active.iter_mut().enumerate() {
        *slot = i as u32;
    }

    let mut heap_checksum = 0u64;
    let mut heap_marks = vec![0u128; timed_iters + 1];
    let origin = Instant::now();
    if let Some(first) = heap_marks.first_mut() {
        *first = origin.elapsed().as_nanos();
    }
    for (iter, mark) in heap_marks.iter_mut().skip(1).enumerate() {
        let tag = run_heap_iter(
            iter,
            total_bins,
            source_slice,
            flags_slice,
            &mut heap_active,
        );
        heap_checksum = heap_checksum.wrapping_add(tag);
        *mark = origin.elapsed().as_nanos();
    }

    let heap_entry = M1BenchEntry {
        benchmark: "arena_reuse".to_string(),
        variant: "per_iter_heap_vec".to_string(),
        threads: 1,
        warmup_iters,
        timed_iters,
        batch_size: 1,
        stats: compute_latency_stats(&heap_marks, 1)?,
        checksum_u64: black_box(heap_checksum),
        checksum_hex: format!("0x{heap_checksum:016x}"),
        max_ref_error: None,
    };

    // Variant B: Pre-allocated TrainingScratchArena zero-allocation reuse.
    let spec = ArenaSpec {
        num_rows: nrows,
        hist_slots: M1_NUM_FEATURES,
        bins_per_slot: M1_NUM_BINS,
        num_threads,
    };
    let mut arena = TrainingScratchArena::try_new(spec)?;
    for iter in 0..warmup_iters {
        let _ = run_arena_iter(iter, source_slice, flags_slice, &mut arena)?;
    }
    arena.reset_for_tree();

    let mut arena_checksum = 0u64;
    let mut arena_marks = vec![0u128; timed_iters + 1];
    let origin = Instant::now();
    if let Some(first) = arena_marks.first_mut() {
        *first = origin.elapsed().as_nanos();
    }
    for (iter, mark) in arena_marks.iter_mut().skip(1).enumerate() {
        let tag = run_arena_iter(iter, source_slice, flags_slice, &mut arena)?;
        arena_checksum = arena_checksum.wrapping_add(tag);
        *mark = origin.elapsed().as_nanos();
    }

    if heap_checksum != arena_checksum {
        return Err(ArborError::InvalidData {
            context: "bench_arena_reuse",
            reason: format!(
                "arena_reuse checksum mismatch: heap=0x{heap_checksum:016x}, arena=0x{arena_checksum:016x}"
            ),
        });
    }

    let arena_entry = M1BenchEntry {
        benchmark: "arena_reuse".to_string(),
        variant: "scratch_arena_reuse".to_string(),
        threads: 1,
        warmup_iters,
        timed_iters,
        batch_size: 1,
        stats: compute_latency_stats(&arena_marks, 1)?,
        checksum_u64: black_box(arena_checksum),
        checksum_hex: format!("0x{arena_checksum:016x}"),
        max_ref_error: None,
    };

    let ratio = build_ratio("arena_reuse", &heap_entry, &arena_entry);
    Ok((heap_entry, arena_entry, ratio))
}

#[inline]
fn run_heap_iter(
    iter: usize,
    total_bins: usize,
    source_gh: &[GradHess],
    split_flags: &[u8],
    active_indices: &mut Vec<u32>,
) -> u64 {
    let nrows = source_gh.len();
    let mut hists = vec![HistBin::zero(); total_bins];
    let mut ordered = Vec::<GradHess>::with_capacity(nrows);
    for &idx in active_indices.iter() {
        if let Some(&gh) = source_gh.get(idx as usize) {
            ordered.push(gh);
        }
    }
    for f in 0..M1_NUM_FEATURES {
        let bin = (f.wrapping_add(iter)) & (M1_NUM_BINS - 1);
        let hist_idx = f * M1_NUM_BINS + bin;
        if let (Some(slot), Some(&gh)) = (hists.get_mut(hist_idx), ordered.get(f)) {
            slot.accumulate(gh);
        }
    }
    let mut scratch = vec![0u32; nrows];
    partition_indices(
        active_indices.as_slice(),
        scratch.as_mut_slice(),
        split_flags,
    );
    *active_indices = scratch;

    let probe_f = iter & (M1_NUM_FEATURES - 1);
    let probe_bin = (probe_f.wrapping_add(iter)) & (M1_NUM_BINS - 1);
    let probe = hists
        .get(probe_f * M1_NUM_BINS + probe_bin)
        .copied()
        .unwrap_or_else(HistBin::zero);
    let idx_sample = active_indices.get(iter % nrows).copied().unwrap_or(0);
    black_box(hists.as_ptr());
    black_box(ordered.as_ptr());
    mix_probe_tag(probe_f, iter, probe) ^ u64::from(idx_sample)
}

#[inline]
fn run_arena_iter(
    iter: usize,
    source_gh: &[GradHess],
    split_flags: &[u8],
    arena: &mut TrainingScratchArena<()>,
) -> Result<u64> {
    let nrows = source_gh.len();
    arena.histograms.zero_all();
    let gathered = arena
        .ordered_grads
        .gather_from_indices(source_gh, arena.indices.active())?;
    for f in 0..M1_NUM_FEATURES {
        let slot = arena.histograms.get_slot_mut(f)?;
        let bin = (f.wrapping_add(iter)) & (M1_NUM_BINS - 1);
        if let (Some(dst), Some(&gh)) = (slot.get_mut(bin), gathered.get(f)) {
            dst.accumulate(gh);
        }
    }
    let (active, scratch) = arena.indices.active_and_scratch_mut();
    partition_indices(active, scratch, split_flags);
    arena.indices.swap();

    let probe_f = iter & (M1_NUM_FEATURES - 1);
    let probe_bin = (probe_f.wrapping_add(iter)) & (M1_NUM_BINS - 1);
    let probe_slot = arena.histograms.get_slot(probe_f)?;
    let probe = probe_slot
        .get(probe_bin)
        .copied()
        .unwrap_or_else(HistBin::zero);
    let idx_sample = arena
        .indices
        .active()
        .get(iter % nrows)
        .copied()
        .unwrap_or(0);
    black_box(probe_slot.as_ptr());
    black_box(arena.ordered_grads.as_slice().as_ptr());
    Ok(mix_probe_tag(probe_f, iter, probe) ^ u64::from(idx_sample))
}

#[cfg(test)]
mod tests {
    use std::collections::HashSet;

    use super::*;

    #[test]
    fn materialized_feature_hists_are_64_distinct_256kib_bit_exact_across_schedules_and_threads() {
        for nrows in [M1_SMALL_LEAF_ROWS, M1_MED_LEAF_ROWS] {
            let data = LeafBenchData::generate(nrows).expect("generate leaf bench data");
            let reference = LeafReference::compute(&data).expect("compute sequential reference");

            for threads in [1usize, 3, 4] {
                let pool = ThreadPool::new(threads).expect("create thread pool");

                for is_dynamic in [false, true] {
                    let mut feature_hists =
                        allocate_feature_hists().expect("allocate 64-feature store");
                    assert_eq!(feature_hists.len(), M1_NUM_FEATURES);

                    // Verify 128B header isolation across adjacent feature mutexes.
                    for pair in feature_hists.windows(2) {
                        let a = core::ptr::from_ref(&pair[0]).addr();
                        let b = core::ptr::from_ref(&pair[1]).addr();
                        assert!(
                            b.saturating_sub(a) >= 128,
                            "feature mutex headers must be separated by >= 128B"
                        );
                    }

                    // Verify 64 distinct 64B-aligned backing buffers (64 * 256 = 16,384 HistBins = 256 KiB).
                    let mut distinct_ptrs = HashSet::with_capacity(M1_NUM_FEATURES);
                    let mut total_bins = 0usize;
                    for slot in &mut feature_hists {
                        let hist = slot.get_mut().expect("unpoisoned mutex");
                        assert_eq!(hist.len(), M1_NUM_BINS);
                        let addr = hist.as_ptr().addr();
                        assert_eq!(addr % 64, 0, "feature histogram buffer must be 64B-aligned");
                        assert!(distinct_ptrs.insert(addr), "feature buffers must not alias");
                        total_bins += hist.len();
                    }
                    assert_eq!(total_bins, M1_NUM_FEATURES * M1_NUM_BINS);
                    assert_eq!(
                        total_bins * core::mem::size_of::<HistBin>(),
                        256 * 1024,
                        "simultaneous leaf output store must be 256 KiB"
                    );

                    let lock_error = AtomicBool::new(false);
                    dispatch_leaf_pass(
                        is_dynamic,
                        &pool,
                        data.bins.as_slice(),
                        data.gh.as_slice(),
                        nrows,
                        &feature_hists,
                        &lock_error,
                    );
                    assert!(
                        !lock_error.load(Ordering::Relaxed),
                        "zero lock contention allowed across disjoint features"
                    );

                    // Verify all 16,384 simultaneously materialized HistBins are bit-for-bit exact.
                    let mut feature_signatures = HashSet::with_capacity(M1_NUM_FEATURES);
                    for (f, (slot, exp_hist)) in feature_hists
                        .iter_mut()
                        .zip(reference.hists.iter())
                        .enumerate()
                    {
                        let hist = slot.get_mut().expect("unpoisoned mutex");
                        let mut sig = 0u64;
                        for (b, (obs, exp)) in
                            hist.as_slice().iter().zip(exp_hist.iter()).enumerate()
                        {
                            assert_eq!(
                                obs.sum_grad.to_bits(),
                                exp.sum_grad.to_bits(),
                                "grad bit mismatch at feature {f}, bin {b} (nrows={nrows}, threads={threads}, dynamic={is_dynamic})"
                            );
                            assert_eq!(
                                obs.sum_hess.to_bits(),
                                exp.sum_hess.to_bits(),
                                "hess bit mismatch at feature {f}, bin {b} (nrows={nrows}, threads={threads}, dynamic={is_dynamic})"
                            );
                            sig = sig.wrapping_add(mix_probe_tag(f, b, *obs));
                        }
                        feature_signatures.insert(sig);
                    }
                    assert_eq!(
                        feature_signatures.len(),
                        M1_NUM_FEATURES,
                        "all 64 features must materialize distinct histograms"
                    );

                    let max_err = verify_materialized_hists(
                        "regression_test",
                        &data,
                        &reference,
                        &mut feature_hists,
                    )
                    .expect("verify_materialized_hists must succeed");
                    assert_eq!(max_err, 0.0);
                }
            }
        }
    }
}
