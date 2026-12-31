//! Complex-Scenario Regression Suite (`bench-complex`) and Mandatory Host-Load Pre-Flight Gate.
//!
//! `complex_bench` is built entirely in safe Rust (`#![forbid(unsafe_code)]`) with zero non-test
//! `.unwrap()`/`.expect()`/`panic!()` calls and zero hardcoded host assumptions (`AGENTS.md` §1.5).
//!
//! It serves two coupled purposes:
//!
//! 1. **Mandatory Host-Load Pre-Flight Gate** (portable across Linux `/proc` and Windows CIM):
//!    - Samples host CPU utilization (default: 3 samples over ~6s) and available physical RAM
//!      before timed runs.
//!    - Default strict gate requires `avg_cpu_pct < 15.0`, `max_cpu_pct < 25.0`, and
//!      `free_ram_gib >= 6.0`. When violated (unless `--allow-loaded` is explicitly supplied),
//!      prints exact telemetry and aborts with a non-zero exit so no A/B performance decisions
//!      are ever made on noisy hosts.
//!    - `--allow-loaded` permits non-timed diagnostic runs while unconditionally marking
//!      `"valid_for_ab": false` in both JSON and Markdown reports.
//!    - `--smoke` runs tiny functional sanity dimensions (skipping long timing, also marking
//!      `"valid_for_ab": false`).
//! 2. **Complex-Scenario Regression Suite (`S1`–`S10`)**:
//!    Designed to catch real-world multi-component regressions missed by isolated unit
//!    microbenchmarks AND prevent large L3 / 3D V-Cache (`96 MiB`) from hiding memory-bandwidth
//!    and prefetch cliffs:
//!    - **S1 (`s1-llc-mixed-gbdt`)**: LLC-exceeding (`>128 MiB` quantized/raw working set at
//!      standard/full scale) tall+wide mixed dense/sparse/NaN/categorical GBDT across
//!      `1T`, `min(8, NT)`, `NT`, and both `det` & `nondet`.
//!    - **S2 (`s2-highclass-vl-efb`)**: High-class `K=7` & `K=20` `Oblivious` & `FlatTree`
//!      `VectorLeaf` vs `SeparateTrees` + EFB + `18% NaN`.
//!    - **S3 (`s3-transcendental-objectives`)**: Log-link / transcendental-heavy end-to-end
//!      training & scoring (`Poisson`, `Gamma`, `Tweedie`, `NormalNLL` FlatTree & Oblivious VL,
//!      `LambdaRank`, `MulticlassSoftmax`).
//!    - **S4 (`s4-forest-complex`)**: Deep-tree (`d=12`, `d=16`) forest + short-slice `K=3,7`
//!      `18% NaN` multiclass RF + `Honest` + `HistogramCustom` +
//!      `SparseKernelWeights::weighted_quantiles_into`.
//!    - **S5 (`s5-four-regime-inference`)**: 4-regime inference (`B = 1, 8, 32, 64, 100_000`
//!      across `d=6`, unbalanced LeafWise `d=9..12`, `Oblivious`, `VectorLeaf`, `ColMajor`
//!      power-of-2 stride `65536` vs `65537`, `predict_leaf_matrix_into`).
//!    - **S6 (`s6-treeshap-complex`)**: TreeSHAP complex mix (`Linear`, `PathDependent`,
//!      `Interventional bg=64`, pairwise `Interactions P=32`, deep `d=72`, `Oblivious VL K=7`).
//!    - **S7 (`s7-composite-pipeline`)**: End-to-end composite pipeline (`StreamingQuantizer` ->
//!      `with_train_rows` -> `fit_continue` -> `predict_block_with_range` -> TreeSHAP).
//!    - **S8 (`s8-cross-isa-determinism`)**: Cross-ISA telemetry + `0`-ULP `det=true` canary
//!      checksums ready for forced-AVX2 vs AVX-512 verification (with optional JSON baseline diff).
//!    - **S9 (`s9-parallel-reuse-and-rayon`)**: Cached-pool cold vs warm repeated convenience
//!      `predict_block` & `explain_block` across `N in {100, 500, 2000, 10000}` + crossover check,
//!      plus optional `#[cfg(feature = "rayon")]` outer `rayon::par_iter` K-fold cross-fitting
//!      wall-clock scaling and `0`-ULP parity vs sequential `1T`.
//!    - **S10 (`s10-extensible-multichannel-and-l0`)**: Multi-channel `C in {2, 8}` vector-leaf
//!      (`dim = C`) `MultiChannelCustomForestBuilder` (`1T` vs `NT`, `0`-ULP check) + standalone
//!      L0 `decode_feature_rows_into`, `partition_indices_into`, and `accumulate_split_stats_f64`
//!      throughput (`1T` & `NT`).

#![forbid(unsafe_code)]

use std::collections::BTreeMap;
use std::convert::Infallible;
use std::fmt::Write as _;
use std::hint::black_box;
use std::path::{Path, PathBuf};
#[cfg(target_os = "windows")]
use std::process::Command;
use std::sync::Mutex;
#[cfg(target_os = "linux")]
use std::time::Duration;
use std::time::Instant;

use arborsum::prelude::*;
use arborsum::{EvalTargets, QuantizedDataset};
use arborsum_core::kernels::neumaier_sum;
use arborsum_core::{
    CpuTopology, DEFAULT_SPIN_ITERS, HistBin, KernelBackend, LEAF_NODE_INDEX,
    StreamingRowBlockBuilder, TreeNode, TreeNodeStat, WorkloadScale, Xoshiro256PlusPlus,
    is_avx2_available, is_avx512_available, scan_unconstrained_numerical_split,
};
#[cfg(feature = "rayon")]
use rayon::prelude::*;
use serde::{Deserialize, Serialize};

use crate::env_manifest::{RunEnvironment, append_environment_markdown};
use crate::m1_bench::TopologySummary;
use crate::parity::{assert_f64_slice_bit_exact, median_f64};

/// Default maximum allowed mean host CPU utilization (%) for valid A/B timing.
pub const DEFAULT_MAX_AVG_CPU_PCT: f64 = 15.0;

/// Default maximum allowed peak host CPU utilization (%) across pre-flight samples.
pub const DEFAULT_MAX_PEAK_CPU_PCT: f64 = 25.0;

/// Default minimum required available physical RAM (GiB) before timed runs.
pub const DEFAULT_MIN_FREE_RAM_GIB: f64 = 6.0;

/// Default number of host CPU utilization samples collected by the pre-flight gate.
pub const DEFAULT_LOAD_SAMPLE_COUNT: usize = 3;

/// Default sampling interval (ms) per host CPU sample (`3 * 2000ms = 6s`).
pub const DEFAULT_LOAD_SAMPLE_INTERVAL_MS: u64 = 2_000;

/// Fast sampling interval (ms) per host CPU sample in `--smoke` mode (`3 * 500ms = 1.5s`).
pub const SMOKE_LOAD_SAMPLE_INTERVAL_MS: u64 = 500;

/// Canonical micro-to-macro batch sizes tested in S5 at standard/full scale.
pub const S5_BATCH_SIZES_STANDARD: [usize; 5] = [1, 8, 32, 64, 100_000];

/// Smoke batch sizes tested in S5 (`--smoke` skips the 100k macro allocation).
pub const S5_BATCH_SIZES_SMOKE: [usize; 5] = [1, 8, 32, 64, 2_048];

/// Power-of-2 column stride used in S5 to expose cache-set-aliasing cliffs.
pub const S5_COL_STRIDE_POW2: usize = 65_536;

/// Odd-padded column stride paired with [`S5_COL_STRIDE_POW2`] in S5.
pub const S5_COL_STRIDE_ODD: usize = 65_537;

const KIB_PER_GIB: f64 = 1024.0 * 1024.0;
const BYTES_PER_MIB: f64 = 1024.0 * 1024.0;

// ============================================================================
// Public Configuration, Scenario Filter & Host-Load Gate Types
// ============================================================================

/// Scale tier for `arborsum-bench bench-complex`.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "kebab-case")]
pub enum ComplexScale {
    /// Tiny functional sanity mode (skips long timing; `"valid_for_ab": false`).
    Smoke,
    /// Standard regression scale (S1 raw working set `>128 MiB`, S5 `B=100_000`).
    #[default]
    Standard,
    /// Full LLC-busting scale (S1 quantized dataset alone `>128 MiB` to exceed 96 MiB V-Cache).
    Full,
}

impl ComplexScale {
    /// Canonical kebab-case identifier.
    #[must_use]
    pub const fn slug(self) -> &'static str {
        match self {
            Self::Smoke => "smoke",
            Self::Standard => "standard",
            Self::Full => "full",
        }
    }
}

impl From<WorkloadScale> for ComplexScale {
    fn from(value: WorkloadScale) -> Self {
        match value {
            WorkloadScale::Smoke => Self::Smoke,
            WorkloadScale::Standard => Self::Standard,
            WorkloadScale::Full => Self::Full,
        }
    }
}

/// Individual scenarios (`S1`–`S10`) in `bench-complex`.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
#[serde(rename_all = "kebab-case")]
pub enum ComplexScenario {
    /// S1: LLC-exceeding (`>128 MiB`) mixed dense/sparse/NaN/categorical GBDT (`1T`, `min(8,NT)`, `NT`, `det`/`nondet`).
    S1,
    /// S2: High-class `K=7` & `K=20` `Oblivious` & `FlatTree` `VectorLeaf` vs `SeparateTrees` + EFB + `18% NaN`.
    S2,
    /// S3: Log-link & transcendental-heavy objectives (`Poisson`, `Gamma`, `Tweedie`, `NormalNLL`, `LambdaRank`, `MulticlassSoftmax`).
    S3,
    /// S4: Deep-tree (`d=12`, `d=16`) forest + short-slice `K=3,7` `18% NaN` multiclass RF + `Honest` + `HistogramCustom` + `weighted_quantiles_into`.
    S4,
    /// S5: 4-regime inference (`B=1,8,32,64,100k`, `d=6`, LeafWise `d=9..12`, `Oblivious`, `VectorLeaf`, `ColMajor` stride `65536` vs `65537`, `predict_leaf_matrix_into`).
    S5,
    /// S6: TreeSHAP complex mix (`Linear`, `PathDependent`, `Interventional bg=64`, `Interactions P=32`, deep `d=72`, `Oblivious VL K=7`).
    S6,
    /// S7: End-to-end composite pipeline (`StreamingQuantizer` -> `with_train_rows` -> `fit_continue` -> `predict_block_with_range` -> SHAP).
    S7,
    /// S8: Cross-ISA telemetry + `0`-ULP `det=true` canary checksums.
    S8,
    /// S9: Cached-pool cold vs warm reuse (`predict_block` & `explain_block`) + optional outer-Rayon K-fold cross-fitting.
    S9,
    /// S10: Extensible multi-channel (`C in {2, 8}`) vector-leaf custom forest + standalone L0 `decode`/`partition`/`accumulate_split_stats_f64`.
    S10,
}

impl ComplexScenario {
    /// All ten scenarios in canonical order.
    pub const ALL: [Self; 10] = [
        Self::S1,
        Self::S2,
        Self::S3,
        Self::S4,
        Self::S5,
        Self::S6,
        Self::S7,
        Self::S8,
        Self::S9,
        Self::S10,
    ];

    /// Short canonical identifier (`"s1"`..`"s10"`).
    #[must_use]
    pub const fn short_id(self) -> &'static str {
        match self {
            Self::S1 => "s1",
            Self::S2 => "s2",
            Self::S3 => "s3",
            Self::S4 => "s4",
            Self::S5 => "s5",
            Self::S6 => "s6",
            Self::S7 => "s7",
            Self::S8 => "s8",
            Self::S9 => "s9",
            Self::S10 => "s10",
        }
    }

    /// Descriptive kebab-case slug.
    #[must_use]
    pub const fn slug(self) -> &'static str {
        match self {
            Self::S1 => "s1-llc-mixed-gbdt",
            Self::S2 => "s2-highclass-vl-efb",
            Self::S3 => "s3-transcendental-objectives",
            Self::S4 => "s4-forest-complex",
            Self::S5 => "s5-four-regime-inference",
            Self::S6 => "s6-treeshap-complex",
            Self::S7 => "s7-composite-pipeline",
            Self::S8 => "s8-cross-isa-determinism",
            Self::S9 => "s9-parallel-reuse-and-rayon",
            Self::S10 => "s10-extensible-multichannel-and-l0",
        }
    }
}

/// Parses a `--scenario` filter string (`"all"`, `"s1"`, `"s1,s5,s9,s10"`, or full slugs) into a
/// deduplicated, ordered list of [`ComplexScenario`] values.
pub fn parse_scenario_filter(filter: &str) -> arborsum::Result<Vec<ComplexScenario>> {
    let trimmed = filter.trim();
    if trimmed.is_empty() || trimmed.eq_ignore_ascii_case("all") {
        return Ok(ComplexScenario::ALL.to_vec());
    }
    let mut selected = Vec::new();
    for raw_tok in trimmed.split(',') {
        let tok = raw_tok.trim().to_ascii_lowercase();
        if tok.is_empty() {
            return Err(ArborError::InvalidConfig {
                field: "scenario",
                reason: format!("empty token in scenario filter '{filter}'"),
            });
        }
        if tok == "all" {
            return Ok(ComplexScenario::ALL.to_vec());
        }
        let matched = match tok.as_str() {
            "s1" | "1" | "s1-llc-mixed-gbdt" | "llc" | "gbdt" => ComplexScenario::S1,
            "s2" | "2" | "s2-highclass-vl-efb" | "vl" | "efb" => ComplexScenario::S2,
            "s3" | "3" | "s3-transcendental-objectives" | "objectives" | "transcendental" => {
                ComplexScenario::S3
            }
            "s4" | "4" | "s4-forest-complex" | "forest" => ComplexScenario::S4,
            "s5" | "5" | "s5-four-regime-inference" | "inference" => ComplexScenario::S5,
            "s6" | "6" | "s6-treeshap-complex" | "shap" | "treeshap" => ComplexScenario::S6,
            "s7" | "7" | "s7-composite-pipeline" | "pipeline" => ComplexScenario::S7,
            "s8" | "8" | "s8-cross-isa-determinism" | "isa" | "determinism" => ComplexScenario::S8,
            "s9" | "9" | "s9-parallel-reuse-and-rayon" | "parallel" | "rayon" | "reuse" => {
                ComplexScenario::S9
            }
            "s10"
            | "10"
            | "s10-extensible-multichannel-and-l0"
            | "extensible"
            | "multichannel"
            | "l0" => ComplexScenario::S10,
            _ => {
                return Err(ArborError::InvalidConfig {
                    field: "scenario",
                    reason: format!(
                        "unknown scenario '{raw_tok}'; expected 'all' or comma-separated s1..s10"
                    ),
                });
            }
        };
        if !selected.contains(&matched) {
            selected.push(matched);
        }
    }
    selected.sort_unstable();
    Ok(selected)
}

/// Thresholds and sampling cadence for the mandatory Host-Load Pre-Flight Gate.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct HostLoadThresholds {
    /// Strict upper bound on mean CPU utilization (%) across pre-flight samples (`avg < max_avg`).
    pub max_avg_cpu_pct: f64,
    /// Strict upper bound on peak CPU utilization (%) across pre-flight samples (`max < max_peak`).
    pub max_peak_cpu_pct: f64,
    /// Minimum required available/free physical RAM in GiB (`free >= min_free`).
    pub min_free_ram_gib: f64,
    /// Number of CPU utilization samples collected (default: `3`).
    pub sample_count: usize,
    /// Sampling interval in milliseconds per sample (default: `2000`, smoke: `500`).
    pub sample_interval_ms: u64,
}

impl Default for HostLoadThresholds {
    fn default() -> Self {
        Self {
            max_avg_cpu_pct: DEFAULT_MAX_AVG_CPU_PCT,
            max_peak_cpu_pct: DEFAULT_MAX_PEAK_CPU_PCT,
            min_free_ram_gib: DEFAULT_MIN_FREE_RAM_GIB,
            sample_count: DEFAULT_LOAD_SAMPLE_COUNT,
            sample_interval_ms: DEFAULT_LOAD_SAMPLE_INTERVAL_MS,
        }
    }
}

impl HostLoadThresholds {
    /// Strictly validates threshold configuration without silent clamping.
    pub fn validate(&self) -> arborsum::Result<()> {
        if !self.max_avg_cpu_pct.is_finite()
            || self.max_avg_cpu_pct <= 0.0
            || self.max_avg_cpu_pct > 100.0
        {
            return Err(ArborError::InvalidConfig {
                field: "max_avg_cpu_pct",
                reason: format!("must be in (0, 100], got {}", self.max_avg_cpu_pct),
            });
        }
        if !self.max_peak_cpu_pct.is_finite()
            || self.max_peak_cpu_pct <= 0.0
            || self.max_peak_cpu_pct > 100.0
        {
            return Err(ArborError::InvalidConfig {
                field: "max_peak_cpu_pct",
                reason: format!("must be in (0, 100], got {}", self.max_peak_cpu_pct),
            });
        }
        if !self.min_free_ram_gib.is_finite() || self.min_free_ram_gib < 0.0 {
            return Err(ArborError::InvalidConfig {
                field: "min_free_ram_gib",
                reason: format!("must be finite and >= 0, got {}", self.min_free_ram_gib),
            });
        }
        if self.sample_count == 0 {
            return Err(ArborError::InvalidConfig {
                field: "load_samples",
                reason: "must be >= 1, got 0".to_string(),
            });
        }
        if self.sample_interval_ms < 50 {
            return Err(ArborError::InvalidConfig {
                field: "load_interval_ms",
                reason: format!("must be >= 50 ms, got {}", self.sample_interval_ms),
            });
        }
        Ok(())
    }
}

/// Measured host CPU load and available RAM telemetry produced by the pre-flight gate.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct HostLoadTelemetry {
    /// Portable telemetry backend (`"linux-procfs"`, `"windows-cim"`, or `"unavailable"`).
    pub source: String,
    /// Per-interval host CPU utilization percentages (`0.0..=100.0`).
    pub cpu_samples_pct: Vec<f64>,
    /// Sampling interval per sample in milliseconds.
    pub sample_interval_ms: u64,
    /// Mean CPU utilization (%) across `cpu_samples_pct`.
    pub avg_cpu_pct: f64,
    /// Peak CPU utilization (%) across `cpu_samples_pct`.
    pub max_cpu_pct: f64,
    /// Available/free physical RAM in GiB.
    pub free_ram_gib: f64,
    /// Total installed physical RAM in GiB, when readable.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub total_ram_gib: Option<f64>,
    /// Thresholds applied during pre-flight evaluation.
    pub thresholds: HostLoadThresholds,
    /// `true` iff all CPU and RAM thresholds passed cleanly.
    pub gate_passed: bool,
    /// Exact gate failure diagnostics (empty when `gate_passed == true`).
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub failure_reasons: Vec<String>,
}

impl HostLoadTelemetry {
    /// Formats a concise single-paragraph diagnostic summary suitable for stderr / logs.
    #[must_use]
    pub fn format_summary(&self) -> String {
        let samples_str: Vec<String> = self
            .cpu_samples_pct
            .iter()
            .map(|v| format!("{v:.1}%"))
            .collect();
        let total_str = self
            .total_ram_gib
            .map_or_else(String::new, |t| format!(" / {t:.2} GiB total"));
        let status = if self.gate_passed {
            "PASS"
        } else {
            "BUSY/FAIL"
        };
        let mut msg = format!(
            "Host-Load Gate [{status}] ({source}): CPU samples=[{samples}] ({n}x{ms}ms), avg={avg:.1}% (limit <{max_avg:.1}%), max={peak:.1}% (limit <{max_peak:.1}%), free RAM={free:.2} GiB{total_str} (limit >={min_ram:.1} GiB)",
            source = self.source,
            samples = samples_str.join(", "),
            n = self.cpu_samples_pct.len(),
            ms = self.sample_interval_ms,
            avg = self.avg_cpu_pct,
            max_avg = self.thresholds.max_avg_cpu_pct,
            peak = self.max_cpu_pct,
            max_peak = self.thresholds.max_peak_cpu_pct,
            free = self.free_ram_gib,
            min_ram = self.thresholds.min_free_ram_gib,
        );
        if !self.failure_reasons.is_empty() {
            let _ = write!(msg, "; reasons: {}", self.failure_reasons.join("; "));
        }
        msg
    }
}

/// Validated configuration for [`run_complex_bench`] and `arborsum-bench bench-complex`.
#[derive(Clone, Debug, PartialEq)]
pub struct ComplexBenchConfig {
    /// Dataset & iteration scale (`--smoke` forces [`ComplexScale::Smoke`]).
    pub scale: ComplexScale,
    /// Selected scenarios (`S1`–`S8`).
    pub scenarios: Vec<ComplexScenario>,
    /// Explicit thread count (`None` auto-detects L3-coherent cores via [`CpuTopology::detect`]).
    pub threads: Option<usize>,
    /// Timed repeat count (`None` resolves to `1` smoke, `3` standard, `5` full).
    pub repeats: Option<usize>,
    /// Busy-wait spin iterations before OS parking inside [`ThreadPool`].
    pub spin_iters: u32,
    /// Master deterministic PRNG seed.
    pub seed: u64,
    /// Fast functional sanity override (`true` forces [`ComplexScale::Smoke`] & `valid_for_ab = false`).
    pub smoke: bool,
    /// Bypass host-load abort gate for non-timed diagnostics (unconditionally sets `valid_for_ab = false`).
    pub allow_loaded: bool,
    /// Host-load pre-flight thresholds and sampling cadence.
    pub load_thresholds: HostLoadThresholds,
    /// Optional path to a previously saved `bench-complex` JSON report for S8 cross-ISA checksum diffing.
    pub compare_isa_json: Option<PathBuf>,
}

impl Default for ComplexBenchConfig {
    fn default() -> Self {
        Self {
            scale: ComplexScale::Standard,
            scenarios: ComplexScenario::ALL.to_vec(),
            threads: None,
            repeats: None,
            spin_iters: DEFAULT_SPIN_ITERS,
            seed: 42,
            smoke: false,
            allow_loaded: false,
            load_thresholds: HostLoadThresholds::default(),
            compare_isa_json: None,
        }
    }
}

impl ComplexBenchConfig {
    /// Returns the effective scale tier (`Smoke` whenever `self.smoke` is set).
    #[must_use]
    pub const fn effective_scale(&self) -> ComplexScale {
        if self.smoke {
            ComplexScale::Smoke
        } else {
            self.scale
        }
    }

    /// Returns `true` when running at [`ComplexScale::Smoke`].
    #[must_use]
    pub const fn is_smoke(&self) -> bool {
        matches!(self.effective_scale(), ComplexScale::Smoke)
    }

    /// Returns the resolved measurement repeat count (`1` smoke, `3` standard, `5` full).
    #[must_use]
    pub const fn effective_repeats(&self) -> usize {
        match self.repeats {
            Some(r) => r,
            None => match self.effective_scale() {
                ComplexScale::Smoke => 1,
                ComplexScale::Standard => 3,
                ComplexScale::Full => 5,
            },
        }
    }

    /// Strictly validates all configuration fields, returning the resolved `NT` thread count.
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
        if self.scenarios.is_empty() {
            return Err(ArborError::InvalidConfig {
                field: "scenario",
                reason: "at least one scenario must be selected".to_string(),
            });
        }
        self.load_thresholds.validate()?;
        Ok(effective_threads)
    }

    #[inline]
    fn includes(&self, scenario: ComplexScenario) -> bool {
        self.scenarios.contains(&scenario)
    }
}

// ============================================================================
// Portable Host-Load Pre-Flight Gate (Linux `/proc` + Windows CIM)
// ============================================================================

/// Evaluates raw CPU samples and available RAM against [`HostLoadThresholds`].
#[must_use]
pub fn evaluate_host_load_gate(
    source: impl Into<String>,
    cpu_samples_pct: Vec<f64>,
    free_ram_gib: f64,
    total_ram_gib: Option<f64>,
    thresholds: &HostLoadThresholds,
) -> HostLoadTelemetry {
    let mut failure_reasons = Vec::new();
    let (avg_cpu_pct, max_cpu_pct) = if cpu_samples_pct.is_empty() {
        failure_reasons.push("no CPU utilization samples collected".to_string());
        (100.0, 100.0)
    } else {
        let mut sum = 0.0_f64;
        let mut peak = 0.0_f64;
        for &v in &cpu_samples_pct {
            if !v.is_finite() {
                failure_reasons.push(format!("non-finite CPU sample: {v}"));
            } else {
                sum += v;
                if v > peak {
                    peak = v;
                }
            }
        }
        (sum / (cpu_samples_pct.len() as f64), peak)
    };

    if !avg_cpu_pct.is_finite() || avg_cpu_pct >= thresholds.max_avg_cpu_pct {
        failure_reasons.push(format!(
            "avg CPU {avg_cpu_pct:.1}% >= {:.1}% threshold",
            thresholds.max_avg_cpu_pct
        ));
    }
    if !max_cpu_pct.is_finite() || max_cpu_pct >= thresholds.max_peak_cpu_pct {
        failure_reasons.push(format!(
            "max CPU {max_cpu_pct:.1}% >= {:.1}% threshold",
            thresholds.max_peak_cpu_pct
        ));
    }
    if !free_ram_gib.is_finite() || free_ram_gib < thresholds.min_free_ram_gib {
        failure_reasons.push(format!(
            "free RAM {free_ram_gib:.2} GiB < {:.1} GiB threshold",
            thresholds.min_free_ram_gib
        ));
    }

    HostLoadTelemetry {
        source: source.into(),
        cpu_samples_pct,
        sample_interval_ms: thresholds.sample_interval_ms,
        avg_cpu_pct,
        max_cpu_pct,
        free_ram_gib,
        total_ram_gib,
        thresholds: thresholds.clone(),
        gate_passed: failure_reasons.is_empty(),
        failure_reasons,
    }
}

/// Parses aggregate `(idle_ticks, total_ticks)` from Linux `/proc/stat` text.
#[must_use]
pub fn parse_linux_proc_stat_cpu(content: &str) -> Option<(u64, u64)> {
    for line in content.lines() {
        let trimmed = line.trim();
        let Some(rest) = trimmed.strip_prefix("cpu ") else {
            continue;
        };
        let mut fields = rest
            .split_whitespace()
            .filter_map(|tok| tok.parse::<u64>().ok());
        let user = fields.next()?;
        let nice = fields.next()?;
        let system = fields.next()?;
        let idle = fields.next()?;
        let iowait = fields.next().unwrap_or(0);
        let mut total = user
            .saturating_add(nice)
            .saturating_add(system)
            .saturating_add(idle)
            .saturating_add(iowait);
        for extra in fields {
            total = total.saturating_add(extra);
        }
        let idle_all = idle.saturating_add(iowait);
        return Some((idle_all, total));
    }
    None
}

/// Parses `(free_or_available_gib, total_gib)` from Linux `/proc/meminfo` text.
#[must_use]
pub fn parse_linux_proc_meminfo_gib(content: &str) -> Option<(f64, Option<f64>)> {
    let mut mem_total_kib: Option<u64> = None;
    let mut mem_available_kib: Option<u64> = None;
    let mut mem_free_kib: Option<u64> = None;
    let mut buffers_kib: u64 = 0;
    let mut cached_kib: u64 = 0;

    for line in content.lines() {
        let Some((key, rest)) = line.split_once(':') else {
            continue;
        };
        let Some(val_kib) = rest
            .split_whitespace()
            .next()
            .and_then(|s| s.parse::<u64>().ok())
        else {
            continue;
        };
        match key.trim() {
            "MemTotal" => mem_total_kib = Some(val_kib),
            "MemAvailable" => mem_available_kib = Some(val_kib),
            "MemFree" => mem_free_kib = Some(val_kib),
            "Buffers" => buffers_kib = val_kib,
            "Cached" => cached_kib = val_kib,
            _ => {}
        }
    }

    let avail_kib = mem_available_kib.or_else(|| {
        mem_free_kib.map(|f| f.saturating_add(buffers_kib).saturating_add(cached_kib))
    })?;
    let free_gib = (avail_kib as f64) / KIB_PER_GIB;
    let total_gib = mem_total_kib.map(|t| (t as f64) / KIB_PER_GIB);
    Some((free_gib, total_gib))
}

/// Parses structured key=value lines emitted by the Windows CIM telemetry probe.
///
/// Expected format (invariant decimal formatting):
/// ```text
/// total_kib=32614380
/// free_kib=14900000
/// sample=7.42
/// sample=6.15
/// sample=8.01
/// ```
pub fn parse_windows_cim_telemetry(output: &str) -> arborsum::Result<(Vec<f64>, f64, Option<f64>)> {
    let mut total_kib: Option<u64> = None;
    let mut free_kib: Option<u64> = None;
    let mut samples: Vec<f64> = Vec::new();

    for raw_line in output.lines() {
        let line = raw_line.trim();
        if line.is_empty() {
            continue;
        }
        let Some((k, v)) = line.split_once('=') else {
            continue;
        };
        let key = k.trim();
        let val = v.trim();
        match key {
            "total_kib" => {
                total_kib = val.parse::<u64>().ok();
            }
            "free_kib" => {
                free_kib = val.parse::<u64>().ok();
            }
            "sample" => {
                let parsed: f64 = val.parse().map_err(|_| ArborError::InvalidData {
                    context: "complex_bench::parse_windows_cim_telemetry",
                    reason: format!("invalid CPU sample '{val}'"),
                })?;
                if !parsed.is_finite() {
                    return Err(ArborError::InvalidData {
                        context: "complex_bench::parse_windows_cim_telemetry",
                        reason: format!("non-finite CPU sample '{val}'"),
                    });
                }
                samples.push(parsed.clamp(0.0, 100.0));
            }
            _ => {}
        }
    }

    let free = free_kib.ok_or_else(|| ArborError::InvalidData {
        context: "complex_bench::parse_windows_cim_telemetry",
        reason: "missing 'free_kib' from Windows CIM telemetry".to_string(),
    })?;
    if samples.is_empty() {
        return Err(ArborError::InvalidData {
            context: "complex_bench::parse_windows_cim_telemetry",
            reason: "no CPU 'sample=' lines returned from Windows CIM telemetry".to_string(),
        });
    }
    let free_gib = (free as f64) / KIB_PER_GIB;
    let total_gib = total_kib.map(|t| (t as f64) / KIB_PER_GIB);
    Ok((samples, free_gib, total_gib))
}

#[cfg(target_os = "linux")]
fn probe_host_load_platform(
    thresholds: &HostLoadThresholds,
) -> arborsum::Result<HostLoadTelemetry> {
    let mem_txt = std::fs::read_to_string("/proc/meminfo").map_err(|e| ArborError::Io {
        context: "complex_bench::host_load_gate",
        message: format!("failed to read /proc/meminfo: {e}"),
    })?;
    let (free_ram_gib, total_ram_gib) =
        parse_linux_proc_meminfo_gib(&mem_txt).ok_or_else(|| ArborError::InvalidData {
            context: "complex_bench::host_load_gate",
            reason: "failed to parse MemAvailable/MemFree from /proc/meminfo".to_string(),
        })?;

    let read_stat = || -> arborsum::Result<(u64, u64)> {
        let s = std::fs::read_to_string("/proc/stat").map_err(|e| ArborError::Io {
            context: "complex_bench::host_load_gate",
            message: format!("failed to read /proc/stat: {e}"),
        })?;
        parse_linux_proc_stat_cpu(&s).ok_or_else(|| ArborError::InvalidData {
            context: "complex_bench::host_load_gate",
            reason: "failed to parse aggregate cpu line from /proc/stat".to_string(),
        })
    };

    let mut samples = Vec::with_capacity(thresholds.sample_count);
    let mut prev = read_stat()?;
    for _ in 0..thresholds.sample_count {
        std::thread::sleep(Duration::from_millis(thresholds.sample_interval_ms));
        let cur = read_stat()?;
        let d_idle = cur.0.saturating_sub(prev.0);
        let d_total = cur.1.saturating_sub(prev.1);
        let pct = if d_total == 0 {
            0.0
        } else {
            ((1.0 - (d_idle as f64) / (d_total as f64)) * 100.0).clamp(0.0, 100.0)
        };
        samples.push(pct);
        prev = cur;
    }

    Ok(evaluate_host_load_gate(
        "linux-procfs",
        samples,
        free_ram_gib,
        total_ram_gib,
        thresholds,
    ))
}

#[cfg(target_os = "windows")]
fn probe_host_load_platform(
    thresholds: &HostLoadThresholds,
) -> arborsum::Result<HostLoadTelemetry> {
    let n = thresholds.sample_count;
    let ms = thresholds.sample_interval_ms;
    // Locale-independent CIM query (`Win32_OperatingSystem` + raw `Win32_PerfRawData_PerfOS_Processor`).
    // All samples are collected inside a single PowerShell invocation to minimize process overhead.
    let ps_script = format!(
        concat!(
            "$inv = [System.Globalization.CultureInfo]::InvariantCulture; ",
            "$os = Get-CimInstance Win32_OperatingSystem; ",
            "Write-Output ('total_kib=' + $os.TotalVisibleMemorySize); ",
            "Write-Output ('free_kib=' + $os.FreePhysicalMemory); ",
            "$prev = Get-CimInstance Win32_PerfRawData_PerfOS_Processor -Filter \"Name='_Total'\"; ",
            "for ($i = 0; $i -lt {n}; $i++) {{ ",
            "  Start-Sleep -Milliseconds {ms}; ",
            "  $cur = Get-CimInstance Win32_PerfRawData_PerfOS_Processor -Filter \"Name='_Total'\"; ",
            "  $dt = [double]($cur.TimeStamp_Sys100NS - $prev.TimeStamp_Sys100NS); ",
            "  $dp = [double]($cur.PercentProcessorTime - $prev.PercentProcessorTime); ",
            "  $pct = if ($dt -gt 0) {{ (1.0 - ($dp / $dt)) * 100.0 }} else {{ 0.0 }}; ",
            "  if ($pct -lt 0.0) {{ $pct = 0.0 }}; ",
            "  if ($pct -gt 100.0) {{ $pct = 100.0 }}; ",
            "  Write-Output ('sample=' + $pct.ToString('F4', $inv)); ",
            "  $prev = $cur; ",
            "}}"
        ),
        n = n,
        ms = ms
    );

    let output = Command::new("powershell")
        .args(["-NoProfile", "-NonInteractive", "-Command", &ps_script])
        .output()
        .map_err(|e| ArborError::Io {
            context: "complex_bench::host_load_gate",
            message: format!("failed to invoke PowerShell CIM telemetry: {e}"),
        })?;

    if !output.status.success() {
        let stderr = String::from_utf8_lossy(&output.stderr);
        return Err(ArborError::Io {
            context: "complex_bench::host_load_gate",
            message: format!(
                "PowerShell CIM telemetry exited with {}: {}",
                output.status,
                stderr.trim()
            ),
        });
    }

    let stdout = String::from_utf8_lossy(&output.stdout);
    let (samples, free_ram_gib, total_ram_gib) = parse_windows_cim_telemetry(&stdout)?;
    Ok(evaluate_host_load_gate(
        "windows-cim",
        samples,
        free_ram_gib,
        total_ram_gib,
        thresholds,
    ))
}

#[cfg(not(any(target_os = "linux", target_os = "windows")))]
fn probe_host_load_platform(
    thresholds: &HostLoadThresholds,
) -> arborsum::Result<HostLoadTelemetry> {
    let _ = thresholds;
    Err(ArborError::Io {
        context: "complex_bench::host_load_gate",
        message: format!(
            "host-load telemetry is not implemented for OS '{}'; pass --allow-loaded for non-timed diagnostics",
            std::env::consts::OS
        ),
    })
}

/// Samples current host CPU utilization and free RAM and enforces the pre-flight gate.
///
/// - When `allow_loaded == false` and the gate fails (or telemetry cannot be read), prints exact
///   telemetry to `stderr` and returns an error (causing non-zero CLI exit).
/// - When `allow_loaded == true`, always returns [`HostLoadTelemetry`] (even if busy or
///   unavailable) so the caller can mark `"valid_for_ab": false`.
pub fn check_host_load_gate(
    thresholds: &HostLoadThresholds,
    allow_loaded: bool,
) -> arborsum::Result<HostLoadTelemetry> {
    thresholds.validate()?;
    match probe_host_load_platform(thresholds) {
        Ok(telemetry) => {
            if !telemetry.gate_passed {
                let summary = telemetry.format_summary();
                if allow_loaded {
                    eprintln!("[bench-complex] WARNING (--allow-loaded): {summary}");
                    eprintln!(
                        "[bench-complex] Output will be marked valid_for_ab=false (non-timed diagnostic only)."
                    );
                } else {
                    eprintln!("[bench-complex] ABORT: {summary}");
                    eprintln!(
                        "[bench-complex] Refusing timed A/B run on a loaded host. Wait for idle host or pass --allow-loaded for non-timed diagnostics."
                    );
                    return Err(ArborError::InvalidData {
                        context: "bench-complex::host_load_gate",
                        reason: summary,
                    });
                }
            }
            Ok(telemetry)
        }
        Err(err) => {
            if allow_loaded {
                eprintln!(
                    "[bench-complex] WARNING (--allow-loaded): host-load probe failed ({err}); proceeding with valid_for_ab=false."
                );
                Ok(HostLoadTelemetry {
                    source: "unavailable".to_string(),
                    cpu_samples_pct: Vec::new(),
                    sample_interval_ms: thresholds.sample_interval_ms,
                    avg_cpu_pct: f64::NAN,
                    max_cpu_pct: f64::NAN,
                    free_ram_gib: 0.0,
                    total_ram_gib: None,
                    thresholds: thresholds.clone(),
                    gate_passed: false,
                    failure_reasons: vec![err.to_string()],
                })
            } else {
                eprintln!("[bench-complex] ABORT: host-load telemetry unavailable ({err}).");
                Err(err)
            }
        }
    }
}

// ============================================================================
// ISA Telemetry & Deterministic Bit-Exact Checksums
// ============================================================================

/// Detailed ISA & SIMD dispatch telemetry captured for every `bench-complex` report and S8.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct IsaTelemetry {
    /// Target CPU architecture (`std::env::consts::ARCH`).
    pub target_arch: String,
    /// Target operating system (`std::env::consts::OS`).
    pub target_os: String,
    /// Build optimization profile (`"release"` or `"debug"`).
    pub build_profile: String,
    /// Compile-time SIMD features enabled in this binary.
    pub compiled_features: Vec<String>,
    /// Runtime-detected CPU SIMD features (including AVX-512 sub-features on `x86_64`).
    pub runtime_features: Vec<String>,
    /// Whether ArborSum's runtime AVX2 kernel dispatch is active.
    pub avx2_available: bool,
    /// Whether full AVX-512 (`f` + `dq` + `bw` + `vl`) is present on the host CPU.
    pub avx512_host_capable: bool,
    /// Active ArborSum `KernelBackend` resolved on this host.
    pub active_kernel_backend: String,
}

/// Detects compiled & runtime SIMD capabilities without unsafe code or CPU-model sniffing.
#[must_use]
pub fn detect_isa_telemetry() -> IsaTelemetry {
    let mut compiled = Vec::new();
    let mut runtime = Vec::new();

    #[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
    let avx512_host_capable = {
        if cfg!(target_feature = "sse4.2") {
            compiled.push("sse4.2".to_string());
        }
        if cfg!(target_feature = "avx2") {
            compiled.push("avx2".to_string());
        }
        if cfg!(target_feature = "fma") {
            compiled.push("fma".to_string());
        }
        if cfg!(target_feature = "avx512f") {
            compiled.push("avx512f".to_string());
        }
        if cfg!(target_feature = "avx512dq") {
            compiled.push("avx512dq".to_string());
        }
        if cfg!(target_feature = "avx512bw") {
            compiled.push("avx512bw".to_string());
        }
        if cfg!(target_feature = "avx512vl") {
            compiled.push("avx512vl".to_string());
        }
        if cfg!(target_feature = "avx512vnni") {
            compiled.push("avx512vnni".to_string());
        }

        if std::arch::is_x86_feature_detected!("sse4.2") {
            runtime.push("sse4.2".to_string());
        }
        if std::arch::is_x86_feature_detected!("avx2") {
            runtime.push("avx2".to_string());
        }
        if std::arch::is_x86_feature_detected!("fma") {
            runtime.push("fma".to_string());
        }
        let has_f = std::arch::is_x86_feature_detected!("avx512f");
        let has_dq = std::arch::is_x86_feature_detected!("avx512dq");
        let has_bw = std::arch::is_x86_feature_detected!("avx512bw");
        let has_vl = std::arch::is_x86_feature_detected!("avx512vl");
        let has_vnni = std::arch::is_x86_feature_detected!("avx512vnni");
        if has_f {
            runtime.push("avx512f".to_string());
        }
        if has_dq {
            runtime.push("avx512dq".to_string());
        }
        if has_bw {
            runtime.push("avx512bw".to_string());
        }
        if has_vl {
            runtime.push("avx512vl".to_string());
        }
        if has_vnni {
            runtime.push("avx512vnni".to_string());
        }
        has_f && has_dq && has_bw && has_vl
    };

    #[cfg(not(any(target_arch = "x86", target_arch = "x86_64")))]
    let avx512_host_capable = false;

    #[cfg(target_arch = "aarch64")]
    {
        if cfg!(target_feature = "neon") {
            compiled.push("neon".to_string());
        }
        if std::arch::is_aarch64_feature_detected!("neon") {
            runtime.push("neon".to_string());
        }
    }

    let avx2_available = is_avx2_available();
    let active_kernel_backend = if is_avx512_available() {
        "avx512".to_string()
    } else if avx2_available {
        "avx2".to_string()
    } else {
        "scalar".to_string()
    };

    IsaTelemetry {
        target_arch: std::env::consts::ARCH.to_string(),
        target_os: std::env::consts::OS.to_string(),
        build_profile: if cfg!(debug_assertions) {
            "debug".to_string()
        } else {
            "release".to_string()
        },
        compiled_features: compiled,
        runtime_features: runtime,
        avx2_available,
        avx512_host_capable,
        active_kernel_backend,
    }
}

/// Computes a deterministic 64-bit FNV-1a hex digest over exact IEEE-754 `f64::to_bits()` bytes.
#[must_use]
pub fn checksum_f64_bits(values: &[f64]) -> String {
    let mut hash: u64 = 0xcbf2_9ce4_8422_2325;
    for &v in values {
        for b in v.to_bits().to_le_bytes() {
            hash ^= u64::from(b);
            hash = hash.wrapping_mul(0x0000_0100_0000_01b3);
        }
    }
    format!("{hash:016x}")
}

/// Computes a deterministic 64-bit FNV-1a hex digest over little-endian `u32` bytes.
#[must_use]
pub fn checksum_u32(values: &[u32]) -> String {
    let mut hash: u64 = 0xcbf2_9ce4_8422_2325;
    for &v in values {
        for b in v.to_le_bytes() {
            hash ^= u64::from(b);
            hash = hash.wrapping_mul(0x0000_0100_0000_01b3);
        }
    }
    format!("{hash:016x}")
}

// ============================================================================
// Structured Report Types (S1–S8)
// ============================================================================

/// One `(threads, deterministic)` measurement point in S1.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct S1RunEntry {
    /// Thread count used for this run (`1`, `min(8, NT)`, or `NT`).
    pub threads: usize,
    /// Whether `deterministic = true` was enabled.
    pub deterministic: bool,
    /// Median boosting fit wall time (ms) on the pre-quantized LLC-exceeding dataset.
    pub fit_ms: f64,
    /// Median prediction time (ms) on the evaluation slice.
    pub predict_ms: f64,
    /// Throughput in million training samples per tree per second (`n_rows * n_trees / fit_s / 1e6`).
    pub mrow_trees_per_sec: f64,
    /// Speedup relative to `1T` in the same determinism mode.
    pub scaling_vs_1t: f64,
    /// Exact IEEE-754 FNV-1a digest of holdout predictions.
    pub pred_checksum: String,
}

/// S1 report: LLC-exceeding mixed dense/sparse/NaN/categorical GBDT.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct S1LlcMixedReport {
    /// Training row count.
    pub n_rows: usize,
    /// Total feature count (`n_dense_nan + n_sparse + n_categorical`).
    pub n_cols: usize,
    /// Dense numerical columns (with ~15% NaN missingness).
    pub n_dense_nan: usize,
    /// Zero-inflated sparse columns (~90% zero, eligible for EFB).
    pub n_sparse: usize,
    /// Zipf-skewed categorical columns.
    pub n_categorical: usize,
    /// Number of boosting iterations.
    pub n_estimators: u32,
    /// Raw `f32` matrix working set size in MiB.
    pub raw_working_set_mib: f64,
    /// Quantized dataset memory footprint in MiB (`QuantizedDataset::memory_bytes()`).
    pub quantized_working_set_mib: f64,
    /// Number of EFB bundles formed during quantization.
    pub num_efb_bundles: usize,
    /// One-time `NT` quantization wall time (ms).
    pub quantize_nt_ms: f64,
    /// Thread counts evaluated (`[1, min(8, NT), NT]` deduplicated).
    pub thread_sweep: Vec<usize>,
    /// Per-`(threads, deterministic)` training measurements.
    pub runs: Vec<S1RunEntry>,
    /// `true` iff every `det=true` run across the thread sweep matched `1T` bit-for-bit (`0` ULP).
    pub zero_ulp_det_across_threads: bool,
    /// Ratio `nondet_nt_ms / det_nt_ms` (`<= 1.0` expected; `> 1.0` flags a `nondet` straggler).
    pub nondet_vs_det_nt_ratio: f64,
}

/// One `(K, tree_type, strategy)` training entry in S2.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct S2HighClassEntry {
    /// Case identifier (e.g. `"k7-oblivious-vl"`, `"k20-flattree-sep"`).
    pub case_id: String,
    /// Number of classes `K` (`7` or `20`).
    pub num_classes: u32,
    /// Growth policy label (`"oblivious-d6"` or `"flattree-lw31-d6"`).
    pub tree_layout: String,
    /// Multi-output strategy (`"vector-leaf"` or `"separate-trees"`).
    pub multi_output: String,
    /// 1-thread `det=true` fit time (ms), when measured.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub fit_1t_det_ms: Option<f64>,
    /// N-thread `det=true` fit time (ms).
    pub fit_nt_det_ms: f64,
    /// N-thread `det=false` fit time (ms), when measured (tracks `#24` `nondet` straggler).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub fit_nt_nondet_ms: Option<f64>,
    /// Ratio `fit_nt_nondet_ms / fit_nt_det_ms`, when measured.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub nondet_vs_det_ratio: Option<f64>,
    /// Speedup of `VectorLeaf` vs matching `SeparateTrees` at `NT det=true`, when applicable.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub speedup_vs_separate_nt: Option<f64>,
    /// Evaluation multiclass log-loss on holdout rows.
    pub eval_logloss: f64,
    /// `0`-ULP `1T == NT` parity under `det=true` (when `1T` was measured).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub zero_ulp_1t_vs_nt: Option<bool>,
    /// Exact IEEE-754 FNV-1a checksum of holdout raw predictions (`NT det`).
    pub pred_checksum: String,
}

/// S2 report: High-class `K=7` & `K=20` `Oblivious`/`FlatTree` `VectorLeaf` vs `SeparateTrees` + EFB + `18% NaN`.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct S2HighClassReport {
    /// Training rows.
    pub n_rows: usize,
    /// Total features (dense w/ `18% NaN` + mutually exclusive sparse EFB blocks).
    pub n_cols: usize,
    /// Boosting iterations.
    pub n_estimators: u32,
    /// Actual NaN fraction in the dense feature block.
    pub nan_rate: f64,
    /// Number of EFB bundles formed (`> 0` verifies EFB active).
    pub num_efb_bundles: usize,
    /// Per-configuration results.
    pub entries: Vec<S2HighClassEntry>,
}

/// One objective end-to-end training & scoring entry in S3.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct S3ObjectiveEntry {
    /// Case identifier (e.g. `"poisson"`, `"gamma"`, `"normal-nll-oblivious-vl"`).
    pub case_id: String,
    /// Objective & layout description.
    pub detail: String,
    /// 1-thread `det=true` fit time (ms).
    pub fit_1t_ms: f64,
    /// N-thread `det=true` fit time (ms).
    pub fit_nt_ms: f64,
    /// Parallel training scaling (`fit_1t_ms / fit_nt_ms`).
    pub fit_scaling: f64,
    /// 1-thread sequential transformed prediction time (ms) on holdout rows.
    pub predict_1t_ms: f64,
    /// N-thread parallel transformed prediction time (ms) on holdout rows.
    pub predict_nt_ms: f64,
    /// Evaluation metric name (e.g. `"poisson_deviance"`, `"normal_nll"`, `"ndcg@5"`).
    pub metric_name: String,
    /// Holdout evaluation metric value.
    pub eval_metric: f64,
    /// `0`-ULP `1T == NT` parity for both trained model predictions and scoring.
    pub zero_ulp_1t_vs_nt: bool,
    /// Exact IEEE-754 FNV-1a checksum of transformed holdout predictions.
    pub pred_checksum: String,
}

/// S3 report: Log-link / transcendental-heavy objectives end-to-end.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct S3ObjectivesReport {
    /// Training rows.
    pub n_train: usize,
    /// Evaluation rows.
    pub n_eval: usize,
    /// Feature columns.
    pub n_cols: usize,
    /// Boosting iterations.
    pub n_estimators: u32,
    /// Per-objective results.
    pub entries: Vec<S3ObjectiveEntry>,
}

/// Deep forest (`d=12`, `d=16`) training & inference entry in S4.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct S4DeepForestEntry {
    /// Case label (`"et-d12"`, `"et-d16"`).
    pub case_id: String,
    /// Configured `max_depth`.
    pub target_depth: u32,
    /// Actual maximum tree depth reached.
    pub actual_max_depth: u32,
    /// Mean leaves per tree across the ensemble.
    pub mean_leaves_per_tree: f64,
    /// 1-thread fit time (ms).
    pub fit_1t_ms: f64,
    /// N-thread fit time (ms).
    pub fit_nt_ms: f64,
    /// 1-thread RowMajor predict time (ms).
    pub predict_rm_1t_ms: f64,
    /// N-thread RowMajor predict time (ms).
    pub predict_rm_nt_ms: f64,
    /// N-thread ColMajor predict time (ms).
    pub predict_cm_nt_ms: f64,
    /// `0`-ULP `1T == NT` parity across fit and RowMajor/ColMajor predict.
    pub zero_ulp_exact: bool,
    /// Exact IEEE-754 FNV-1a checksum of holdout predictions.
    pub pred_checksum: String,
}

/// Generic training/query entry for S4 sub-cases (multiclass RF, Honest, HistogramCustom, weighted quantiles).
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct S4SubcaseEntry {
    /// Case identifier (e.g. `"rf-mc-k3-nan18"`, `"rf-mc-k7-nan18"`, `"rf-honest"`, `"hist-custom-mse"`, `"weighted-quantiles"`).
    pub case_id: String,
    /// Descriptive details.
    pub detail: String,
    /// 1-thread wall time (ms).
    pub time_1t_ms: f64,
    /// N-thread wall time (ms).
    pub time_nt_ms: f64,
    /// Parallel scaling speedup (`time_1t_ms / time_nt_ms`).
    pub scaling_speedup: f64,
    /// `0`-ULP `1T == NT` parity (plus OOB / monotonicity checks where applicable).
    pub zero_ulp_1t_vs_nt: bool,
    /// Exact IEEE-754 FNV-1a checksum of output predictions / quantiles.
    pub checksum: String,
}

/// S4 report: Deep forest + short-slice multiclass RF (`K=3,7` `18% NaN`) + Honest + HistogramCustom + weighted quantiles.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct S4ForestComplexReport {
    /// Training rows.
    pub n_rows: usize,
    /// Feature count.
    pub n_cols: usize,
    /// Tree count.
    pub n_trees: u32,
    /// Query rows for kernel weights & weighted quantiles.
    pub n_queries: usize,
    /// Deep-tree (`d=12`, `d=16`) forest entries.
    pub deep_forest: Vec<S4DeepForestEntry>,
    /// Short-slice multiclass RF (`K=3,7` `18% NaN`), Honest, HistogramCustom, kernel weights, and `weighted_quantiles_into`.
    pub subcases: Vec<S4SubcaseEntry>,
}

/// One `(model, batch_size)` measurement in S5.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct S5BatchEntry {
    /// Model identifier (`"flat-d6"`, `"flat-lw-unbalanced-d12"`, `"oblivious-d6"`, `"oblivious-d6-vl-k7"`).
    pub model_id: String,
    /// Actual maximum tree depth in the ensemble.
    pub actual_max_depth: u32,
    /// Number of trees.
    pub num_trees: usize,
    /// Number of outputs per row.
    pub num_outputs: usize,
    /// Batch size `B` (`1`, `8`, `32`, `64`, `100_000` or `2_048` in smoke).
    pub batch_size: usize,
    /// Pool-free sequential `*_seq_into` median latency (ms).
    pub seq_ms: f64,
    /// Parallel `predict_block_into` (`NT`) median latency (ms).
    pub par_nt_ms: f64,
    /// Sequential per-row latency in microseconds.
    pub seq_us_per_row: f64,
    /// Parallel `NT` throughput in million rows per second.
    pub par_nt_mrows_per_sec: f64,
    /// `0`-ULP `seq == par_nt` parity.
    pub zero_ulp_seq_vs_par: bool,
    /// Exact IEEE-754 FNV-1a checksum of predictions.
    pub pred_checksum: String,
}

/// Power-of-2 (`65536`) vs odd (`65537`) `ColMajor` stride aliasing measurement in S5.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct S5StrideEntry {
    /// Model identifier.
    pub model_id: String,
    /// Rows evaluated.
    pub n_rows: usize,
    /// Stride `65536` (`1T seq` ms).
    pub stride_pow2_1t_ms: f64,
    /// Stride `65537` (`1T seq` ms).
    pub stride_odd_1t_ms: f64,
    /// Stride `65536` (`NT` ms).
    pub stride_pow2_nt_ms: f64,
    /// Stride `65537` (`NT` ms).
    pub stride_odd_nt_ms: f64,
    /// Aliasing penalty ratio at `NT` (`stride_pow2_nt_ms / stride_odd_nt_ms`).
    pub pow2_vs_odd_nt_ratio: f64,
    /// `0`-ULP exact equality across strides and `1T`/`NT`.
    pub zero_ulp_exact: bool,
}

/// `predict_leaf_matrix_into` entry in S5.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct S5LeafMatrixEntry {
    /// Model identifier.
    pub model_id: String,
    /// Rows evaluated.
    pub n_rows: usize,
    /// Trees in ensemble.
    pub num_trees: usize,
    /// 1-thread sequential `predict_leaf_matrix_seq_into` time (ms).
    pub seq_ms: f64,
    /// N-thread parallel `predict_leaf_matrix_into` time (ms).
    pub par_nt_ms: f64,
    /// Parallel scaling speedup (`seq_ms / par_nt_ms`).
    pub scaling_speedup: f64,
    /// Exact `u32` leaf-matrix equality (`seq == par_nt`).
    pub exact_match: bool,
    /// Exact `u32` FNV-1a checksum of the leaf matrix.
    pub leaf_checksum: String,
}

/// S5 report: 4-regime inference + power-of-2 `ColMajor` stride + `predict_leaf_matrix_into`.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct S5InferenceReport {
    /// Feature count.
    pub n_cols: usize,
    /// Micro-to-macro batch sweep entries.
    pub batch_sweep: Vec<S5BatchEntry>,
    /// Power-of-2 (`65536`) vs odd (`65537`) `ColMajor` stride aliasing entries.
    pub col_stride_aliasing: Vec<S5StrideEntry>,
    /// `predict_leaf_matrix_into` entries.
    pub leaf_matrix: Vec<S5LeafMatrixEntry>,
}

/// One TreeSHAP sub-case in S6.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct S6ShapEntry {
    /// Case identifier (`"linear-flat-d6"`, `"path-dependent-flat-d6"`, `"interventional-bg64"`,
    /// `"interactions-p32"`, `"deep-linear-d72"`, `"oblivious-vl-k7-linear"`, `"oblivious-vl-k7-pd"`).
    pub case_id: String,
    /// Feature count `P`.
    pub n_features: usize,
    /// Trees in ensemble.
    pub num_trees: usize,
    /// Actual maximum tree depth.
    pub max_depth: u32,
    /// Output dimension `K`.
    pub num_outputs: usize,
    /// Evaluation rows explained.
    pub n_eval_rows: usize,
    /// 1-thread explain wall time (ms).
    pub time_1t_ms: f64,
    /// N-thread explain wall time (ms).
    pub time_nt_ms: f64,
    /// Per-row latency at `NT` (microseconds).
    pub us_per_row_nt: f64,
    /// Parallel scaling speedup (`time_1t_ms / time_nt_ms`).
    pub scaling_speedup: f64,
    /// Maximum efficiency residual `|sum(phi) + bias - f_raw(x)|`.
    pub max_efficiency_err: f64,
    /// Maximum symmetry residual `|Phi[i,j] - Phi[j,i]|` (for pairwise interactions).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub max_symmetry_err: Option<f64>,
    /// Maximum absolute diff vs companion algorithm (`Linear` vs `PathDependent`), when applicable.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub max_cross_alg_diff: Option<f64>,
    /// `0`-ULP `1T == NT` parity.
    pub zero_ulp_1t_vs_nt: bool,
    /// Exact IEEE-754 FNV-1a checksum of SHAP output buffer.
    pub shap_checksum: String,
}

/// S6 report: TreeSHAP complex mix.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct S6ShapComplexReport {
    /// Per-mode TreeSHAP measurements.
    pub entries: Vec<S6ShapEntry>,
}

/// S7 report: End-to-end composite pipeline (`StreamingQuantizer` -> `with_train_rows` ->
/// `fit_continue` -> `predict_block_with_range` -> TreeSHAP).
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct S7CompositePipelineReport {
    /// Total streamed rows.
    pub total_rows: usize,
    /// Row-subset training rows (`with_train_rows`).
    pub train_subset_rows: usize,
    /// Holdout evaluation rows.
    pub holdout_rows: usize,
    /// Feature columns (mixed numerical + categorical + NaN).
    pub n_cols: usize,
    /// Streamed chunk count.
    pub n_chunks: usize,
    /// Initial boosting rounds.
    pub initial_trees: u32,
    /// Added continuation rounds (`fit_continue`).
    pub continue_trees: u32,
    /// Stage 1: `StreamingRowBlockBuilder` + `StreamingQuantizer` time (ms).
    pub streaming_quantize_ms: f64,
    /// Stage 2: `fit_quantized_with_options(with_train_rows)` time (ms).
    pub fit_subset_ms: f64,
    /// Stage 3: `fit_continue_with_options` time (ms).
    pub fit_continue_ms: f64,
    /// Stage 4: `predict_block_with_range_into` (half & full tree ranges) time (ms).
    pub predict_range_ms: f64,
    /// Stage 5: `TreeShapExplainer` on holdout rows time (ms).
    pub shap_ms: f64,
    /// Sum of stages 1..5 (ms).
    pub total_pipeline_ms: f64,
    /// `0`-ULP parity between `fit_subset + fit_continue` and one-shot training on the same rows.
    pub zero_ulp_continue_vs_oneshot: bool,
    /// `0`-ULP parity between `1T seq` and `NT pool` on `predict_block_with_range` and SHAP.
    pub zero_ulp_range_and_shap_1t_vs_nt: bool,
    /// Maximum TreeSHAP efficiency residual on holdout rows.
    pub max_shap_efficiency_err: f64,
    /// Exact IEEE-754 FNV-1a checksum of final holdout predictions.
    pub pred_checksum: String,
    /// Exact IEEE-754 FNV-1a checksum of holdout SHAP values.
    pub shap_checksum: String,
}

/// One deterministic canary digest in S8.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct S8CanaryDigest {
    /// Stable canary identifier.
    pub canary_id: String,
    /// Exact 64-bit IEEE-754 FNV-1a hex digest (`16` lowercase hex chars).
    pub digest_hex: String,
    /// Whether internal `0`-ULP invariance held (`1T == NT` or `Scalar == Fast` under `det=true`).
    pub zero_ulp_internal_exact: bool,
    /// Short description of what this canary covers.
    pub detail: String,
}

/// Optional cross-ISA comparison against a saved baseline JSON report.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct S8BaselineComparison {
    /// Baseline binary ISA backend string recorded in the compared JSON report.
    pub baseline_backend: String,
    /// Baseline runtime SIMD features recorded in the compared JSON report.
    pub baseline_runtime_features: Vec<String>,
    /// Number of overlapping canaries compared.
    pub compared_canaries: usize,
    /// Number of canaries with `0`-ULP identical digests.
    pub exact_matches: usize,
    /// Canary IDs whose digests differed (empty when cross-ISA `0`-ULP exact).
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub mismatched_canaries: Vec<String>,
}

/// S8 report: Cross-ISA telemetry + deterministic `0`-ULP canary digests.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct S8CrossIsaReport {
    /// Captured host/binary ISA telemetry.
    pub isa: IsaTelemetry,
    /// Deterministic (`det=true`) canary checksums across split-scan, GBDT, inference, SHAP, and objectives.
    pub canaries: Vec<S8CanaryDigest>,
    /// `true` iff every canary passed its internal `0`-ULP check.
    pub all_internal_zero_ulp: bool,
    /// Optional diff against a saved baseline report (`--compare-isa-json`).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub baseline_comparison: Option<S8BaselineComparison>,
}

/// Complete structured report returned by [`run_complex_bench`].
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct ComplexBenchReport {
    /// ArborSum workspace crate version.
    pub arborsum_version: String,
    /// Effective scale tier (`"smoke"`, `"standard"`, or `"full"`).
    pub scale: String,
    /// Selected scenario IDs (`["s1", ..., "s8"]`).
    pub scenarios: Vec<String>,
    /// Whether `--smoke` mode was active.
    pub smoke: bool,
    /// Whether `--allow-loaded` was explicitly passed.
    pub allow_loaded: bool,
    /// `true` iff host-load gate passed AND `!allow_loaded` AND `!smoke`.
    pub valid_for_ab: bool,
    /// Human-readable explanation of `valid_for_ab`.
    pub ab_validity_reason: String,
    /// Resolved `NT` thread count.
    pub effective_threads: usize,
    /// Measurement repeat count.
    pub repeats: usize,
    /// Thread pool busy-wait spin iterations.
    pub spin_iters: u32,
    /// Master deterministic PRNG seed.
    pub seed: u64,
    /// Mandatory pre-flight host CPU/RAM load telemetry.
    pub host_load: HostLoadTelemetry,
    /// Detailed ISA & SIMD capability telemetry.
    pub isa: IsaTelemetry,
    /// Detected CPU topology summary.
    pub topology: TopologySummary,
    /// Full runtime Git/toolchain/hardware provenance manifest.
    pub environment: RunEnvironment,
    /// Scenario S1 report (when selected).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub s1_llc_mixed: Option<S1LlcMixedReport>,
    /// Scenario S2 report (when selected).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub s2_highclass_vl_efb: Option<S2HighClassReport>,
    /// Scenario S3 report (when selected).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub s3_objectives: Option<S3ObjectivesReport>,
    /// Scenario S4 report (when selected).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub s4_forest_complex: Option<S4ForestComplexReport>,
    /// Scenario S5 report (when selected).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub s5_inference: Option<S5InferenceReport>,
    /// Scenario S6 report (when selected).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub s6_shap: Option<S6ShapComplexReport>,
    /// Scenario S7 report (when selected).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub s7_pipeline: Option<S7CompositePipelineReport>,
    /// Scenario S8 report (when selected).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub s8_cross_isa: Option<S8CrossIsaReport>,
    /// Scenario S9 report (when selected).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub s9_parallel_reuse: Option<S9ParallelReuseReport>,
    /// Scenario S10 report (when selected).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub s10_extensible: Option<S10ExtensibleReport>,
}

/// Cold vs warmed cached-pool convenience latency entry for one batch size `N` in S9.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct S9ReuseEntry {
    /// Batch size `N` (`100`, `500`, `2000`, `10000` at standard/full).
    pub batch_size: usize,
    /// Whether `TreeEnsemble::would_parallelize_predict` selected parallel execution.
    pub predict_would_parallelize: bool,
    /// Cold convenience `predict_block` latency (ms) immediately after `ThreadPool::clear_cache()`.
    pub predict_cold_ms: f64,
    /// Warmed convenience `predict_block` latency (ms) reusing the cached pool.
    pub predict_warm_ms: f64,
    /// Cold-to-warm latency ratio (`predict_cold_ms / predict_warm_ms`).
    pub predict_cold_vs_warm_ratio: f64,
    /// `0`-ULP parity of convenience `predict_block` vs sequential `predict_block_seq_into`.
    pub predict_zero_ulp_vs_seq: bool,
    /// Whether `TreeShapExplainer::would_parallelize` selected parallel execution.
    pub explain_would_parallelize: bool,
    /// Cold convenience `explain_block` latency (ms) immediately after `ThreadPool::clear_cache()`.
    pub explain_cold_ms: f64,
    /// Warmed convenience `explain_block` latency (ms) reusing the cached pool.
    pub explain_warm_ms: f64,
    /// Cold-to-warm latency ratio (`explain_cold_ms / explain_warm_ms`).
    pub explain_cold_vs_warm_ratio: f64,
    /// `0`-ULP parity of convenience `explain_block` vs sequential `explain_block_seq_into`.
    pub explain_zero_ulp_vs_seq: bool,
}

/// Outer `rayon::par_iter` K-fold cross-fitting scaling & parity summary in S9.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct S9RayonKFoldReport {
    /// Number of folds `K`.
    pub k_folds: usize,
    /// Total rows partitioned across `K` folds.
    pub n_rows: usize,
    /// Feature columns.
    pub n_cols: usize,
    /// Boosting iterations per fold.
    pub n_estimators: u32,
    /// Holdout rows explained per fold via `TreeShapExplainer::explain_block`.
    pub shap_rows_per_fold: usize,
    /// Sequential `1T` K-fold wall-clock time (ms).
    pub seq_1t_ms: f64,
    /// Outer `rayon::par_iter` K-fold wall-clock time (ms).
    pub rayon_par_ms: f64,
    /// Wall-clock speedup (`seq_1t_ms / rayon_par_ms`).
    pub wall_scaling: f64,
    /// `0`-ULP bitwise parity of all fold predictions and SHAP outputs vs sequential `1T`.
    pub zero_ulp_vs_seq_1t: bool,
    /// Exact IEEE-754 FNV-1a checksum of concatenated fold predictions.
    pub pred_checksum: String,
    /// Exact IEEE-754 FNV-1a checksum of concatenated fold SHAP attributions.
    pub shap_checksum: String,
}

/// S9 report: Cached-pool reuse, small-work crossovers, and outer-Rayon K-fold cross-fitting (`#26`).
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct S9ParallelReuseReport {
    /// Feature count for the reuse sweep model.
    pub n_cols: usize,
    /// Trees in the reuse sweep model.
    pub num_trees: usize,
    /// Configured `NT` thread count for convenience calls.
    pub threads: usize,
    /// Whether `arborsum-bench` was compiled with `--features rayon`.
    pub rayon_feature_enabled: bool,
    /// Cold vs warm convenience `predict_block` & `explain_block` sweep entries.
    pub reuse_sweep: Vec<S9ReuseEntry>,
    /// Outer `rayon::par_iter` K-fold cross-fitting report (present when compiled with `feature = "rayon"`).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub rayon_kfold: Option<S9RayonKFoldReport>,
}

/// Multi-channel `C` vector-leaf (`dim = C`) custom forest measurement entry in S10.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct S10MultiChannelForestEntry {
    /// Case identifier (e.g. `"mc-c2-dim2-inv"`, `"mc-c8-dim8-inv"`, `"mc-c8-dim8-node-dep"`).
    pub case_id: String,
    /// Number of histogram channels `C`.
    pub num_channels: usize,
    /// Vector-leaf output dimension `dim`.
    pub leaf_vector_dim: usize,
    /// Whether `MultiChannelNodeRelabeler::IS_NODE_INVARIANT` was `true`.
    pub node_invariant: bool,
    /// 1-thread fit wall time (ms) on the pre-quantized dataset.
    pub fit_1t_ms: f64,
    /// N-thread fit wall time (ms) on the pre-quantized dataset.
    pub fit_nt_ms: f64,
    /// Parallel fit scaling speedup (`fit_1t_ms / fit_nt_ms`).
    pub fit_scaling: f64,
    /// 1-thread sequential vector-leaf predict time (ms).
    pub predict_1t_ms: f64,
    /// N-thread parallel vector-leaf predict time (ms).
    pub predict_nt_ms: f64,
    /// `0`-ULP `1T == NT` parity on holdout vector predictions.
    pub zero_ulp_1t_vs_nt: bool,
    /// Exact IEEE-754 FNV-1a checksum of holdout vector predictions.
    pub pred_checksum: String,
}

/// Standalone L0 extensible primitive throughput entry (`1T` & `NT`) in S10.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct S10L0PrimitiveEntry {
    /// Operation identifier (e.g. `"decode-dense-u8"`, `"partition-dense-u8"`, `"split-stats-weighted"`).
    pub op_id: String,
    /// Total rows processed per timed pass (`n_tasks * query_rows`).
    pub total_rows_per_pass: usize,
    /// Optional 1-thread forced-Scalar baseline time (ms) when backend-selectable.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub scalar_1t_ms: Option<f64>,
    /// 1-thread `Auto` wall time (ms).
    pub time_1t_ms: f64,
    /// N-thread `Auto` wall time (ms).
    pub time_nt_ms: f64,
    /// 1-thread throughput in million rows per second.
    pub throughput_1t_mrows_per_sec: f64,
    /// N-thread throughput in million rows per second.
    pub throughput_nt_mrows_per_sec: f64,
    /// Parallel scaling speedup (`time_1t_ms / time_nt_ms`).
    pub scaling_speedup: f64,
    /// Exact `Scalar == Auto` and `1T == NT` parity.
    pub zero_ulp_exact: bool,
    /// Exact FNV-1a digest of output data.
    pub checksum: String,
}

/// S10 report: Multi-channel vector-leaf custom forest (`C in {2, 8}`) & standalone L0 primitives (`#21/#27`).
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct S10ExtensibleReport {
    /// Forest training rows.
    pub n_rows: usize,
    /// Forest feature columns.
    pub n_cols: usize,
    /// Trees in each custom forest.
    pub n_trees: u32,
    /// Holdout evaluation rows for vector-leaf prediction.
    pub n_eval: usize,
    /// Standalone L0 dataset row count.
    pub l0_n_rows: usize,
    /// Active query indices per L0 task.
    pub l0_query_rows: usize,
    /// Parallel task count used for `1T` vs `NT` L0 throughput sweeps.
    pub l0_tasks: usize,
    /// Multi-channel `C in {2, 8}` vector-leaf custom forest entries.
    pub multichannel_forests: Vec<S10MultiChannelForestEntry>,
    /// Standalone L0 `decode_feature_rows_into`, `partition_indices_into`, and `accumulate_split_stats_f64` entries.
    pub l0_primitives: Vec<S10L0PrimitiveEntry>,
}

// ============================================================================
// Internal Helpers: Timing, Synthetic Data & Custom Forest Rule
// ============================================================================

#[inline]
fn safe_ratio(num: f64, den: f64) -> f64 {
    if den > 0.0 && num.is_finite() && den.is_finite() {
        num / den
    } else {
        0.0
    }
}

fn time_median_ms<F>(warmups: usize, repeats: usize, mut f: F) -> arborsum::Result<f64>
where
    F: FnMut() -> arborsum::Result<()>,
{
    for _ in 0..warmups {
        f()?;
    }
    let mut samples = Vec::with_capacity(repeats);
    for _ in 0..repeats {
        let t0 = Instant::now();
        f()?;
        samples.push(t0.elapsed().as_secs_f64() * 1_000.0);
    }
    median_f64(&mut samples)
}

fn build_thread_sweep(nt: usize) -> Vec<usize> {
    let mut v = vec![1usize, nt.min(8), nt];
    v.sort_unstable();
    v.dedup();
    v
}

/// Generates a deterministic dense `f32` matrix with controlled `nan_rate` and a continuous signal.
fn gen_dense_signal_f32(
    n_rows: usize,
    n_cols: usize,
    nan_rate: f64,
    seed: u64,
) -> (Vec<f32>, Vec<f64>) {
    let mut rng = Xoshiro256PlusPlus::from_seed(seed);
    let mut x = vec![0.0_f32; n_rows * n_cols];
    let mut signal = vec![0.0_f64; n_rows];
    for (r, sig_slot) in signal.iter_mut().enumerate() {
        let base = r * n_cols;
        let mut s = 0.0_f64;
        for c in 0..n_cols {
            if nan_rate > 0.0 && rng.next_f64() < nan_rate {
                x[base + c] = f32::NAN;
            } else {
                let v = (rng.next_f64() - 0.5) * 4.0;
                x[base + c] = v as f32;
                if c < 8 {
                    let w = match c {
                        0 => 1.5,
                        1 => -1.2,
                        2 => 0.9,
                        3 => -0.7,
                        4 => 0.55,
                        5 => -0.45,
                        6 => 0.35,
                        _ => -0.25,
                    };
                    s += w * v;
                }
            }
        }
        let x0 = f64::from(x[base]);
        let x1 = if n_cols > 1 {
            f64::from(x[base + 1])
        } else {
            0.0
        };
        if x0.is_finite() && x1.is_finite() {
            s += 0.35 * (x0 * x1).clamp(-4.0, 4.0);
        }
        *sig_slot = s + (rng.next_f64() - 0.5) * 0.3;
    }
    (x, signal)
}

/// Transposes a row-major `f32` matrix `(n_rows, n_cols)` into a column-major buffer with
/// column stride `col_stride >= n_rows`.
fn transpose_to_col_major_strided(
    row_major: &[f32],
    n_rows: usize,
    n_cols: usize,
    col_stride: usize,
) -> Vec<f32> {
    let mut col_major = vec![0.0_f32; n_cols * col_stride];
    for r in 0..n_rows {
        let row_off = r * n_cols;
        for c in 0..n_cols {
            col_major[c * col_stride + r] = row_major[row_off + c];
        }
    }
    col_major
}

/// Custom MSE [`HistogramSplitRule`] used by S4 (`HistogramCustomForestBuilder`).
struct ComplexHistMseRule;

impl HistogramSplitRule<()> for ComplexHistMseRule {
    type Scratch = ();
    type Error = core::convert::Infallible;

    fn make_scratch(&self, _max_bins: usize) -> core::result::Result<(), Self::Error> {
        Ok(())
    }

    fn score_histogram(
        &self,
        node: &HistogramNodeContext<'_>,
        feature: &FeatureHistogramView<'_>,
        _ctx: &(),
        _cat_bitset_out: &mut [u64],
        _scratch: &mut Self::Scratch,
    ) -> core::result::Result<Option<HistogramSplitChoice>, Self::Error> {
        let k_fin = feature.meta.num_non_missing_bins() as usize;
        if k_fin < 2 {
            return Ok(None);
        }
        let total_n = node.structure_rows.len() as u32;
        let (miss_g, miss_h, miss_n) = match feature.meta.missing_bin {
            Some(mb) => {
                let idx = mb as usize;
                (
                    feature.bins[idx].sum_grad,
                    feature.bins[idx].sum_hess,
                    feature.counts[idx],
                )
            }
            None => (0.0, 0.0, 0),
        };
        let mut best: Option<HistogramSplitChoice> = None;
        let mut gl = 0.0_f64;
        let mut hl = 0.0_f64;
        let mut nl = 0u32;
        for b in 0..(k_fin - 1) {
            gl += feature.bins[b].sum_grad;
            hl += feature.bins[b].sum_hess;
            nl += feature.counts[b];
            let eval_dir = |dl: Option<bool>, best: &mut Option<HistogramSplitChoice>| {
                let (l_g, l_h, l_n) = if dl == Some(true) {
                    (gl + miss_g, hl + miss_h, nl + miss_n)
                } else {
                    (gl, hl, nl)
                };
                let r_n = total_n.saturating_sub(l_n);
                if l_n < node.min_samples_leaf || r_n < node.min_samples_leaf {
                    return;
                }
                let r_g = node.sum_grad - l_g;
                let r_h = node.sum_hess - l_h;
                if l_h <= 0.0 || r_h <= 0.0 {
                    return;
                }
                let diff = l_g / l_h - r_g / r_h;
                let score = (l_h * r_h) / (node.sum_hess * node.root_weight) * diff * diff;
                if score >= node.min_split_score && best.is_none_or(|prev| score > prev.score) {
                    *best = Some(HistogramSplitChoice {
                        kind: HistogramSplitKind::Numerical {
                            threshold_bin: b as u16,
                        },
                        default_left: dl,
                        score,
                    });
                }
            };
            if miss_n == 0 {
                eval_dir(None, &mut best);
            } else {
                eval_dir(Some(false), &mut best);
                eval_dir(Some(true), &mut best);
            }
        }
        Ok(best)
    }
}

/// Builds a deterministic deep synthetic [`TreeEnsemble`] (`max_depth == target_depth`, e.g. `72`)
/// with valid positive cover statistics to exercise dynamic-quadrature Linear TreeSHAP.
fn build_deep_shap_ensemble(
    n_features: usize,
    n_trees: usize,
    target_depth: u32,
    seed: u64,
) -> arborsum::Result<TreeEnsemble> {
    let mut rng = Xoshiro256PlusPlus::from_seed(seed);
    let mut trees = Vec::with_capacity(n_trees);
    let d_usize = target_depth as usize;
    let n_nodes = 2 * d_usize + 1;

    for t in 0..n_trees {
        let mut nodes = Vec::with_capacity(n_nodes);
        let mut stats = vec![
            TreeNodeStat {
                sum_hess: 0.0,
                base_value: 0.0,
                split_gain: 0.0,
                sample_count: 1,
                parent: LEAF_NODE_INDEX,
            };
            n_nodes
        ];

        for d in 0..d_usize {
            let idx = (2 * d) as u32;
            let u8_d = d.min(usize::from(u8::MAX)) as u8;
            let leaf_u8_d = (d + 1).min(usize::from(u8::MAX)) as u8;
            let feat = ((d * 5 + t * 7) % n_features) as u32;
            let thr = (rng.next_f64() - 0.5) * 1.8;
            let default_left = ((d + t) & 1) == 0;
            nodes.push(TreeNode::numerical_split(
                feat,
                thr,
                idx + 1,
                idx + 2,
                default_left,
                u8_d,
            ));

            let leaf_val = (rng.next_f64() - 0.5) * 0.25;
            nodes.push(TreeNode::leaf(leaf_val, d as u32, leaf_u8_d));
            let leaf_cnt = 10u32 + ((d + t) as u32 % 7);
            stats[2 * d + 1] = TreeNodeStat {
                sum_hess: f64::from(leaf_cnt),
                base_value: leaf_val,
                split_gain: 0.0,
                sample_count: leaf_cnt,
                parent: idx,
            };
        }

        let last_leaf_val = (rng.next_f64() - 0.5) * 0.25;
        nodes.push(TreeNode::leaf(
            last_leaf_val,
            target_depth,
            d_usize.min(usize::from(u8::MAX)) as u8,
        ));
        let last_cnt = 12u32 + (t as u32 % 5);
        stats[2 * d_usize] = TreeNodeStat {
            sum_hess: f64::from(last_cnt),
            base_value: last_leaf_val,
            split_gain: 0.0,
            sample_count: last_cnt,
            parent: (2 * (d_usize - 1)) as u32,
        };

        for d in (0..d_usize).rev() {
            let left = stats[2 * d + 1];
            let right = stats[2 * d + 2];
            let sum_h = left.sum_hess + right.sum_hess;
            let cnt = left.sample_count + right.sample_count;
            let base_v =
                (left.sum_hess * left.base_value + right.sum_hess * right.base_value) / sum_h;
            let parent = if d == 0 {
                LEAF_NODE_INDEX
            } else {
                (2 * (d - 1)) as u32
            };
            stats[2 * d] = TreeNodeStat {
                sum_hess: sum_h,
                base_value: base_v,
                split_gain: 1.0,
                sample_count: cnt,
                parent,
            };
            stats[2 * d + 2].parent = (2 * d) as u32;
        }

        trees.push(FlatTree::try_new(
            n_features,
            &nodes,
            Some(stats),
            Vec::new(),
        )?);
    }

    TreeEnsemble::try_new(n_features, vec![0.25_f64], PostTransform::Identity, trees)
}

// ============================================================================
// Scenario S1: LLC-Exceeding (>128 MiB) Mixed Dense/Sparse/NaN/Categorical GBDT
// ============================================================================

fn run_s1_llc_mixed(
    scale: ComplexScale,
    repeats: usize,
    seed: u64,
    spin_iters: u32,
    nt: usize,
    pool_nt: &ThreadPool,
) -> arborsum::Result<S1LlcMixedReport> {
    // At Standard: 300k x 256 f32 = 307.2 MiB raw (>128 MiB working set).
    // At Full: 520k x 320 f32 = 665.6 MiB raw, quantized dataset alone >128 MiB (exceeds 96 MiB 3D V-Cache).
    let (n_rows, n_dense_nan, n_sparse, n_categorical, n_est, eval_rows) = match scale {
        ComplexScale::Smoke => (2_048usize, 24usize, 16usize, 8usize, 6u32, 256usize),
        ComplexScale::Standard => (300_000usize, 160usize, 64usize, 32usize, 20u32, 4_096usize),
        ComplexScale::Full => (520_000usize, 200usize, 80usize, 40usize, 32u32, 8_192usize),
    };
    let n_cols = n_dense_nan + n_sparse + n_categorical;
    let warmups = usize::from(scale != ComplexScale::Smoke);

    let mut kinds = Vec::with_capacity(n_cols);
    kinds.resize(n_dense_nan + n_sparse, FeatureKind::Numerical);
    kinds.resize(n_cols, FeatureKind::Categorical { cardinality: 32 });

    let mut rng = Xoshiro256PlusPlus::from_seed(seed ^ 0x5100_0001);
    let mut x_raw = vec![0.0_f32; n_rows * n_cols];
    let mut y = vec![0.0_f32; n_rows];

    // Fast deterministic mixed generator:
    // - `0..n_dense_nan`: dense numerical with ~15% NaN missingness.
    // - `n_dense_nan..n_dense_nan+n_sparse`: mutually-exclusive 4-feature sparse groups (~90% zero).
    // - `n_dense_nan+n_sparse..n_cols`: Zipf-like integer categorical codes in `0..32` (with ~5% NaN).
    for (r, y_slot) in y.iter_mut().enumerate() {
        let base = r * n_cols;
        let mut sig = 0.0_f64;

        for c in 0..n_dense_nan {
            let u = rng.next_u64();
            if (u & 0xFF) < 38 {
                // ~14.8% NaN
                x_raw[base + c] = f32::NAN;
            } else {
                let v = (((u >> 8) & 0xFFFF) as f64) * (1.0 / 65535.0) * 4.0 - 2.0;
                x_raw[base + c] = v as f32;
                if c < 6 {
                    sig += if (c & 1) == 0 { 0.8 * v } else { -0.6 * v };
                }
            }
        }

        // Sparse mutually-exclusive groups of 4 columns (each group activates at most 1 col ~32% of rows).
        let sparse_start = n_dense_nan;
        let n_groups = n_sparse / 4;
        for g in 0..n_groups {
            let u = rng.next_u64();
            if (u & 0xFF) < 82 {
                let sub = ((u >> 8) as usize) & 3;
                let col = sparse_start + g * 4 + sub;
                let v = (((u >> 16) & 0xFF) as f32) * (1.0 / 255.0) + 0.1;
                x_raw[base + col] = v;
                if g < 3 {
                    sig += 0.4 * f64::from(v) * if (sub & 1) == 0 { 1.0 } else { -1.0 };
                }
            }
        }

        // Zipf-skewed categorical columns.
        let cat_start = n_dense_nan + n_sparse;
        for c in 0..n_categorical {
            let u = rng.next_u64();
            if (u & 0xFF) < 12 {
                x_raw[base + cat_start + c] = f32::NAN;
            } else {
                let bucket = u.trailing_zeros().min(31);
                let cat = (bucket.wrapping_add(((u >> 12) as u32) % 7)) % 32;
                x_raw[base + cat_start + c] = cat as f32;
                if c < 4 {
                    sig += if (cat & 1) == 0 { 0.35 } else { -0.35 };
                }
            }
        }

        let noise = ((rng.next_u64() & 0xFFFF) as f64 / 65535.0 - 0.5) * 0.5;
        *y_slot = (sig + noise) as f32;
    }

    let raw_working_set_mib = (x_raw.len() * core::mem::size_of::<f32>()) as f64 / BYTES_PER_MIB;
    let eval_n = eval_rows.min(n_rows);
    let x_eval = x_raw[..eval_n * n_cols].to_vec();

    let binning = BinningConfig::default().with_efb(true);
    let det_cfg = DeterminismConfig::default();

    let t_q0 = Instant::now();
    let (qds, mappers) = QuantizedDataset::from_block(
        RowBlockView::from(RowMajorView::try_new(&x_raw, n_rows, n_cols)?),
        &kinds,
        &binning,
        &det_cfg,
        pool_nt,
    )?;
    let quantize_nt_ms = t_q0.elapsed().as_secs_f64() * 1_000.0;
    let quantized_working_set_mib = (qds.memory_bytes() as f64) / BYTES_PER_MIB;
    let num_efb_bundles = qds.num_bundles();

    // Free raw matrix before training sweep to keep peak RAM lean on large Full runs.
    drop(x_raw);

    let eval_view = RowMajorView::try_new(&x_eval, eval_n, n_cols)?;
    let thread_sweep = build_thread_sweep(nt);
    let mut runs = Vec::with_capacity(thread_sweep.len() * 2);

    let mut det_1t_preds: Option<Vec<f64>> = None;
    let mut zero_ulp_det_across_threads = true;
    let mut det_nt_ms = 0.0_f64;
    let mut nondet_nt_ms = 0.0_f64;

    for &deterministic in &[true, false] {
        let mut base_1t_ms = 0.0_f64;
        for &threads in &thread_sweep {
            let pool = ThreadPool::with_spin_iters(threads, spin_iters)?;
            let cfg = BoostingConfig::l2()
                .with_leaf_wise(31, Some(6))
                .with_n_estimators(n_est)
                .with_learning_rate(0.1)
                .with_min_child_samples(20)
                .with_efb(true)
                .with_deterministic(deterministic)
                .with_threads(threads)
                .with_seed(seed ^ 0x5100_00AA);
            let booster = GbdtBooster::new(cfg)?;

            let mut model_opt = None;
            let fit_ms = time_median_ms(warmups, repeats, || {
                let m = booster.fit_quantized_with_pool(
                    &qds,
                    &mappers,
                    &y,
                    FitOptions::new(),
                    &pool,
                )?;
                black_box(m.num_trees());
                model_opt = Some(m);
                Ok(())
            })?;
            let model = model_opt.ok_or_else(|| ArborError::InvalidData {
                context: "complex_bench::s1",
                reason: "missing fitted S1 model".to_string(),
            })?;

            let mut preds = vec![0.0_f64; eval_n];
            let predict_ms = time_median_ms(warmups, repeats, || {
                model.predict_block_into(RowBlockView::from(eval_view), &mut preds, &pool)?;
                black_box(&preds);
                Ok(())
            })?;

            if threads == 1 {
                base_1t_ms = fit_ms;
            }
            if deterministic {
                if let Some(ref ref_p) = det_1t_preds {
                    if assert_f64_slice_bit_exact("complex_bench::s1_det", ref_p, &preds).is_err() {
                        zero_ulp_det_across_threads = false;
                    }
                } else {
                    det_1t_preds = Some(preds.clone());
                }
                if threads == nt {
                    det_nt_ms = fit_ms;
                }
            } else if threads == nt {
                nondet_nt_ms = fit_ms;
            }

            let mrow_trees_per_sec =
                safe_ratio((n_rows as f64) * f64::from(n_est), fit_ms * 1_000.0);
            runs.push(S1RunEntry {
                threads,
                deterministic,
                fit_ms,
                predict_ms,
                mrow_trees_per_sec,
                scaling_vs_1t: safe_ratio(base_1t_ms, fit_ms),
                pred_checksum: checksum_f64_bits(&preds),
            });
        }
    }

    Ok(S1LlcMixedReport {
        n_rows,
        n_cols,
        n_dense_nan,
        n_sparse,
        n_categorical,
        n_estimators: n_est,
        raw_working_set_mib,
        quantized_working_set_mib,
        num_efb_bundles,
        quantize_nt_ms,
        thread_sweep,
        runs,
        zero_ulp_det_across_threads,
        nondet_vs_det_nt_ratio: safe_ratio(nondet_nt_ms, det_nt_ms),
    })
}

// ============================================================================
// Scenario S2: High-Class K=7 & K=20 Oblivious & FlatTree VL vs Separate + EFB + 18% NaN
// ============================================================================

fn run_s2_highclass_vl_efb(
    scale: ComplexScale,
    repeats: usize,
    seed: u64,
    pool_1t: &ThreadPool,
    pool_nt: &ThreadPool,
) -> arborsum::Result<S2HighClassReport> {
    const NAN_RATE: f64 = 0.18;
    let (n_rows, n_dense, n_sparse, n_est, n_eval) = match scale {
        ComplexScale::Smoke => (512usize, 12usize, 12usize, 4u32, 128usize),
        ComplexScale::Standard => (12_000usize, 24usize, 24usize, 16u32, 1_024usize),
        ComplexScale::Full => (40_000usize, 32usize, 32usize, 24u32, 4_096usize),
    };
    let n_cols = n_dense + n_sparse;
    let warmups = usize::from(scale != ComplexScale::Smoke);
    let nt = pool_nt.num_threads();

    let total_rows = n_rows + n_eval;
    let mut rng = Xoshiro256PlusPlus::from_seed(seed ^ 0x5200_0001);
    let mut x = vec![0.0_f32; total_rows * n_cols];
    let mut signal = vec![0.0_f64; total_rows];

    for (r, sig_slot) in signal.iter_mut().enumerate() {
        let base = r * n_cols;
        let mut s = 0.0_f64;
        for c in 0..n_dense {
            if rng.next_f64() < NAN_RATE {
                x[base + c] = f32::NAN;
            } else {
                let v = (rng.next_f64() - 0.5) * 4.0;
                x[base + c] = v as f32;
                if c < 6 {
                    s += if (c & 1) == 0 { 1.1 * v } else { -0.9 * v };
                }
            }
        }
        // Mutually exclusive sparse 4-column blocks to trigger EFB bundling cleanly.
        let n_groups = n_sparse / 4;
        for g in 0..n_groups {
            let u = rng.next_f64();
            if u < 0.30 {
                let sub = (rng.next_u64() as usize) & 3;
                let col = n_dense + g * 4 + sub;
                let v = (rng.next_f64() * 2.0 + 0.2) as f32;
                x[base + col] = v;
                if g < 2 {
                    s += 0.5 * f64::from(v) * ((sub as f64) - 1.5);
                }
            }
        }
        *sig_slot = s + (rng.next_f64() - 0.5) * 0.4;
    }

    let x_tr = &x[..n_rows * n_cols];
    let x_ev = &x[n_rows * n_cols..];
    let rm_tr = RowMajorView::try_new(x_tr, n_rows, n_cols)?;
    let rm_ev = RowMajorView::try_new(x_ev, n_eval, n_cols)?;

    let kinds = vec![FeatureKind::Numerical; n_cols];
    let binning = BinningConfig::default().with_efb(true);
    let (qds, mappers) = QuantizedDataset::from_block(
        RowBlockView::from(rm_tr),
        &kinds,
        &binning,
        &DeterminismConfig::default(),
        pool_nt,
    )?;
    let num_efb_bundles = qds.num_bundles();

    let mut entries = Vec::with_capacity(8);

    for &k_cls in &[7u32, 20u32] {
        let k_usize = k_cls as usize;
        let make_labels = |sigs: &[f64]| -> Vec<f32> {
            sigs.iter()
                .enumerate()
                .map(|(i, &s)| {
                    if i < k_usize {
                        i as f32
                    } else {
                        let norm = ((s + 6.0) / 12.0).clamp(0.0, 0.999_999);
                        ((norm * f64::from(k_cls)).floor() as u32).min(k_cls - 1) as f32
                    }
                })
                .collect()
        };
        let y_tr = make_labels(&signal[..n_rows]);
        let y_ev = make_labels(&signal[n_rows..]);
        let metric = MulticlassLogLoss::new(k_usize)?;
        let eval_targets = EvalTargets::new(&y_ev);

        // SeparateTrees reference times at NT det for Oblivious and FlatTree.
        let mut sep_oblivious_nt_ms = 0.0_f64;
        let mut sep_flat_nt_ms = 0.0_f64;

        // Order: SeparateTrees first so VectorLeaf can compute `speedup_vs_separate_nt` directly.
        let configs: [(&str, &str, &str, bool, MultiOutputStrategy, bool, bool); 4] = [
            (
                "oblivious-sep",
                "oblivious-d6",
                "separate-trees",
                true,
                MultiOutputStrategy::SeparateTrees,
                false,
                false,
            ),
            (
                "oblivious-vl",
                "oblivious-d6",
                "vector-leaf",
                true,
                MultiOutputStrategy::VectorLeaf,
                true,
                true,
            ),
            (
                "flattree-sep",
                "flattree-lw31-d6",
                "separate-trees",
                false,
                MultiOutputStrategy::SeparateTrees,
                false,
                false,
            ),
            (
                "flattree-vl",
                "flattree-lw31-d6",
                "vector-leaf",
                false,
                MultiOutputStrategy::VectorLeaf,
                true,
                false,
            ),
        ];

        for (tag, layout_label, mo_label, is_oblivious, strategy, measure_1t, measure_nondet) in
            configs
        {
            let build_cfg = |threads: usize, det: bool| {
                let base = BoostingConfig::multiclass(k_cls)
                    .with_multi_output_strategy(strategy)
                    .with_n_estimators(n_est)
                    .with_learning_rate(0.1)
                    .with_min_child_samples(10)
                    .with_efb(true)
                    .with_deterministic(det)
                    .with_threads(threads)
                    .with_seed(seed ^ 0x5200_0100 ^ u64::from(k_cls));
                if is_oblivious {
                    base.with_oblivious(6)
                } else {
                    base.with_leaf_wise(31, Some(6))
                }
            };

            let b_nt_det = GbdtBooster::new(build_cfg(nt, true))?;
            let mut m_nt_opt = None;
            let fit_nt_det_ms = time_median_ms(warmups, repeats, || {
                let m = b_nt_det.fit_quantized_with_pool(
                    &qds,
                    &mappers,
                    &y_tr,
                    FitOptions::new(),
                    pool_nt,
                )?;
                black_box(m.num_trees());
                m_nt_opt = Some(m);
                Ok(())
            })?;
            let m_nt = m_nt_opt.ok_or_else(|| ArborError::InvalidData {
                context: "complex_bench::s2",
                reason: format!("missing NT model for k{k_cls}-{tag}"),
            })?;

            let mut raw_nt = vec![0.0_f64; n_eval * k_usize];
            m_nt.predict_raw_block_into(RowBlockView::from(rm_ev), &mut raw_nt, pool_nt)?;
            let eval_logloss = metric.evaluate(&raw_nt, &eval_targets, pool_nt)?;

            let (fit_1t_det_ms, zero_ulp_1t_vs_nt) = if measure_1t {
                let b_1t_det = GbdtBooster::new(build_cfg(1, true))?;
                let mut m_1t_opt = None;
                let t1 = time_median_ms(warmups, repeats, || {
                    let m = b_1t_det.fit_quantized_with_pool(
                        &qds,
                        &mappers,
                        &y_tr,
                        FitOptions::new(),
                        pool_1t,
                    )?;
                    black_box(m.num_trees());
                    m_1t_opt = Some(m);
                    Ok(())
                })?;
                let m_1t = m_1t_opt.ok_or_else(|| ArborError::InvalidData {
                    context: "complex_bench::s2",
                    reason: format!("missing 1T model for k{k_cls}-{tag}"),
                })?;
                let mut raw_1t = vec![0.0_f64; n_eval * k_usize];
                m_1t.predict_raw_block_into(RowBlockView::from(rm_ev), &mut raw_1t, pool_1t)?;
                let exact =
                    assert_f64_slice_bit_exact("complex_bench::s2_1t_nt", &raw_1t, &raw_nt).is_ok();
                (Some(t1), Some(exact))
            } else {
                (None, None)
            };

            let (fit_nt_nondet_ms, nondet_vs_det_ratio) = if measure_nondet {
                let b_nondet = GbdtBooster::new(build_cfg(nt, false))?;
                let t_nd = time_median_ms(warmups, repeats, || {
                    let m = b_nondet.fit_quantized_with_pool(
                        &qds,
                        &mappers,
                        &y_tr,
                        FitOptions::new(),
                        pool_nt,
                    )?;
                    black_box(m.num_trees());
                    Ok(())
                })?;
                (Some(t_nd), Some(safe_ratio(t_nd, fit_nt_det_ms)))
            } else {
                (None, None)
            };

            let speedup_vs_separate_nt = match (is_oblivious, strategy) {
                (true, MultiOutputStrategy::SeparateTrees) => {
                    sep_oblivious_nt_ms = fit_nt_det_ms;
                    None
                }
                (true, MultiOutputStrategy::VectorLeaf) => {
                    Some(safe_ratio(sep_oblivious_nt_ms, fit_nt_det_ms))
                }
                (false, MultiOutputStrategy::SeparateTrees) => {
                    sep_flat_nt_ms = fit_nt_det_ms;
                    None
                }
                (false, MultiOutputStrategy::VectorLeaf) => {
                    Some(safe_ratio(sep_flat_nt_ms, fit_nt_det_ms))
                }
            };

            entries.push(S2HighClassEntry {
                case_id: format!("k{k_cls}-{tag}"),
                num_classes: k_cls,
                tree_layout: layout_label.to_string(),
                multi_output: mo_label.to_string(),
                fit_1t_det_ms,
                fit_nt_det_ms,
                fit_nt_nondet_ms,
                nondet_vs_det_ratio,
                speedup_vs_separate_nt,
                eval_logloss,
                zero_ulp_1t_vs_nt,
                pred_checksum: checksum_f64_bits(&raw_nt),
            });
        }
    }

    Ok(S2HighClassReport {
        n_rows,
        n_cols,
        n_estimators: n_est,
        nan_rate: NAN_RATE,
        num_efb_bundles,
        entries,
    })
}

// ============================================================================
// Scenario S3: Log-Link / Transcendental-Heavy Objectives End-to-End
// ============================================================================

fn build_ranking_groups(n_rows: usize, seed: u64) -> Vec<u32> {
    let mut rng = Xoshiro256PlusPlus::from_seed(seed);
    let mut groups = Vec::new();
    let mut rem = n_rows;
    // Embed a 1-row degenerate group early to exercise boundary handling.
    if rem > 16 {
        groups.push(1);
        rem -= 1;
    }
    while rem > 0 {
        let g = (8 + (rng.next_u64() as usize % 13)).min(rem);
        groups.push(g as u32);
        rem -= g;
    }
    groups
}

fn run_s3_objectives(
    scale: ComplexScale,
    repeats: usize,
    seed: u64,
    pool_1t: &ThreadPool,
    pool_nt: &ThreadPool,
) -> arborsum::Result<S3ObjectivesReport> {
    let (n_train, n_eval, n_cols, n_est) = match scale {
        ComplexScale::Smoke => (512usize, 256usize, 16usize, 6u32),
        ComplexScale::Standard => (20_000usize, 10_000usize, 32usize, 24u32),
        ComplexScale::Full => (100_000usize, 50_000usize, 48usize, 40u32),
    };
    let warmups = usize::from(scale != ComplexScale::Smoke);
    let nt = pool_nt.num_threads();

    let (x_all, sig_all) = gen_dense_signal_f32(n_train + n_eval, n_cols, 0.04, seed ^ 0x5300_0001);
    let x_tr = &x_all[..n_train * n_cols];
    let x_ev = &x_all[n_train * n_cols..];
    let sig_tr = &sig_all[..n_train];
    let sig_ev = &sig_all[n_train..];
    let rm_tr = RowMajorView::try_new(x_tr, n_train, n_cols)?;
    let rm_ev = RowMajorView::try_new(x_ev, n_eval, n_cols)?;

    let kinds = vec![FeatureKind::Numerical; n_cols];
    let (qds, mappers) = QuantizedDataset::from_block(
        RowBlockView::from(rm_tr),
        &kinds,
        &BinningConfig::default(),
        &DeterminismConfig::default(),
        pool_nt,
    )?;

    // Build domain-valid targets for all 6 objectives.
    let mut rng_t = Xoshiro256PlusPlus::from_seed(seed ^ 0x5300_0002);
    let make_poisson = |sigs: &[f64], rng: &mut Xoshiro256PlusPlus| -> Vec<f32> {
        sigs.iter()
            .map(|&s| {
                let rate = (0.35 * s).clamp(-2.5, 2.5).exp();
                let jitter = (rng.next_f64() * 2.0).floor();
                (rate.round() + jitter).max(0.0) as f32
            })
            .collect()
    };
    let make_gamma = |sigs: &[f64], rng: &mut Xoshiro256PlusPlus| -> Vec<f32> {
        sigs.iter()
            .map(|&s| {
                ((0.3 * s).clamp(-2.0, 2.0).exp() * (0.7 + 0.6 * rng.next_f64())).max(0.05) as f32
            })
            .collect()
    };
    let make_tweedie = |sigs: &[f64], rng: &mut Xoshiro256PlusPlus| -> Vec<f32> {
        sigs.iter()
            .map(|&s| {
                if rng.next_f64() < 0.30 {
                    0.0_f32
                } else {
                    ((0.35 * s).clamp(-2.0, 2.0).exp() * (0.5 + rng.next_f64())).max(0.05) as f32
                }
            })
            .collect()
    };
    let make_normal_nll = |sigs: &[f64], x_mat: &[f32], rng: &mut Xoshiro256PlusPlus| -> Vec<f32> {
        sigs.iter()
            .enumerate()
            .map(|(r, &s)| {
                let x0 = f64::from(x_mat[r * n_cols]);
                let sigma = if x0.is_finite() {
                    (0.35 * x0).clamp(-1.2, 1.2).exp() * 0.5
                } else {
                    0.5
                };
                let z = (rng.next_f64() + rng.next_f64() + rng.next_f64() - 1.5) * 1.4;
                (s + sigma * z) as f32
            })
            .collect()
    };
    let make_rank = |sigs: &[f64]| -> Vec<f32> {
        sigs.iter()
            .map(|&s| (((s + 4.0) / 8.0).clamp(0.0, 0.999) * 5.0).floor() as f32)
            .collect()
    };
    let make_mc7 = |sigs: &[f64]| -> Vec<f32> {
        sigs.iter()
            .enumerate()
            .map(|(i, &s)| {
                if i < 7 {
                    i as f32
                } else {
                    ((((s + 4.5) / 9.0).clamp(0.0, 0.999_999) * 7.0).floor() as u32).min(6) as f32
                }
            })
            .collect()
    };

    let y_pois_tr = make_poisson(sig_tr, &mut rng_t);
    let y_pois_ev = make_poisson(sig_ev, &mut rng_t);
    let y_gam_tr = make_gamma(sig_tr, &mut rng_t);
    let y_gam_ev = make_gamma(sig_ev, &mut rng_t);
    let y_tw_tr = make_tweedie(sig_tr, &mut rng_t);
    let y_tw_ev = make_tweedie(sig_ev, &mut rng_t);
    let y_nll_tr = make_normal_nll(sig_tr, x_tr, &mut rng_t);
    let y_nll_ev = make_normal_nll(sig_ev, x_ev, &mut rng_t);
    let mut y_rank_tr = make_rank(sig_tr);
    let y_rank_ev = make_rank(sig_ev);
    let grp_tr = build_ranking_groups(n_train, seed ^ 0x5300_0003);
    let grp_ev = build_ranking_groups(n_eval, seed ^ 0x5300_0004);
    // Embed an all-zero relevance group in training data (second group) to guard degenerate ranking.
    if grp_tr.len() >= 2 {
        let start = grp_tr[0] as usize;
        let end = (start + grp_tr[1] as usize).min(y_rank_tr.len());
        for v in &mut y_rank_tr[start..end] {
            *v = 0.0;
        }
    }
    let y_mc7_tr = make_mc7(sig_tr);
    let y_mc7_ev = make_mc7(sig_ev);

    let mut entries = Vec::with_capacity(8);

    #[allow(clippy::too_many_arguments)]
    let mut run_obj = |case_id: &str,
                       detail: &str,
                       base_cfg: BoostingConfig,
                       y_tr: &[f32],
                       y_ev: &[f32],
                       tr_groups: Option<&[u32]>,
                       ev_groups: Option<&[u32]>,
                       metric_name: &str,
                       metric: &dyn Metric|
     -> arborsum::Result<()> {
        let b1 = GbdtBooster::new(base_cfg.clone().with_threads(1))?;
        let bnt = GbdtBooster::new(base_cfg.with_threads(nt))?;
        let mut opts = FitOptions::new();
        if let Some(g) = tr_groups {
            opts = opts.with_groups(g);
        }

        let mut m1_opt = None;
        let fit_1t_ms = time_median_ms(warmups, repeats, || {
            let m = b1.fit_quantized_with_pool(&qds, &mappers, y_tr, opts, pool_1t)?;
            black_box(m.num_trees());
            m1_opt = Some(m);
            Ok(())
        })?;
        let mut mnt_opt = None;
        let fit_nt_ms = time_median_ms(warmups, repeats, || {
            let m = bnt.fit_quantized_with_pool(&qds, &mappers, y_tr, opts, pool_nt)?;
            black_box(m.num_trees());
            mnt_opt = Some(m);
            Ok(())
        })?;
        let m1 = m1_opt.ok_or_else(|| ArborError::InvalidData {
            context: "complex_bench::s3",
            reason: format!("missing 1T model for {case_id}"),
        })?;
        let mnt = mnt_opt.ok_or_else(|| ArborError::InvalidData {
            context: "complex_bench::s3",
            reason: format!("missing NT model for {case_id}"),
        })?;

        let k_out = mnt.ensemble().num_outputs();
        let mut pred_1t = vec![0.0_f64; n_eval * k_out];
        let mut pred_nt = vec![0.0_f64; n_eval * k_out];
        let mut raw_nt = vec![0.0_f64; n_eval * k_out];

        let predict_1t_ms = time_median_ms(warmups, repeats, || {
            m1.predict_block_seq_into(RowBlockView::from(rm_ev), false, &mut pred_1t)?;
            black_box(&pred_1t);
            Ok(())
        })?;
        let predict_nt_ms = time_median_ms(warmups, repeats, || {
            mnt.predict_block_into(RowBlockView::from(rm_ev), &mut pred_nt, pool_nt)?;
            black_box(&pred_nt);
            Ok(())
        })?;
        mnt.predict_raw_block_into(RowBlockView::from(rm_ev), &mut raw_nt, pool_nt)?;

        let mut ev_t = EvalTargets::new(y_ev);
        if let Some(g) = ev_groups {
            ev_t = ev_t.with_groups(g);
        }
        let eval_metric = metric.evaluate(&raw_nt, &ev_t, pool_nt)?;
        let zero_ulp =
            assert_f64_slice_bit_exact("complex_bench::s3_pred", &pred_1t, &pred_nt).is_ok();

        entries.push(S3ObjectiveEntry {
            case_id: case_id.to_string(),
            detail: detail.to_string(),
            fit_1t_ms,
            fit_nt_ms,
            fit_scaling: safe_ratio(fit_1t_ms, fit_nt_ms),
            predict_1t_ms,
            predict_nt_ms,
            metric_name: metric_name.to_string(),
            eval_metric,
            zero_ulp_1t_vs_nt: zero_ulp,
            pred_checksum: checksum_f64_bits(&pred_nt),
        });
        Ok(())
    };

    let common = |cfg: BoostingConfig, salt: u64| {
        cfg.with_leaf_wise(31, Some(6))
            .with_n_estimators(n_est)
            .with_learning_rate(0.1)
            .with_min_child_samples(10)
            .with_deterministic(true)
            .with_seed(seed ^ salt)
    };

    run_obj(
        "poisson",
        "Poisson(max_delta_step=0.7), LeafWise(31,d=6)",
        common(BoostingConfig::poisson(0.7), 0x5301),
        &y_pois_tr,
        &y_pois_ev,
        None,
        None,
        "poisson_deviance",
        &PoissonDeviance,
    )?;

    run_obj(
        "gamma",
        "Gamma, LeafWise(31,d=6)",
        common(BoostingConfig::gamma(), 0x5302),
        &y_gam_tr,
        &y_gam_ev,
        None,
        None,
        "gamma_deviance",
        &GammaDeviance,
    )?;

    let tw_metric = TweedieDeviance::new(1.5)?;
    run_obj(
        "tweedie-p15",
        "Tweedie(p=1.5), LeafWise(31,d=6)",
        common(BoostingConfig::tweedie(1.5), 0x5303),
        &y_tw_tr,
        &y_tw_ev,
        None,
        None,
        "tweedie_deviance",
        &tw_metric,
    )?;

    run_obj(
        "normal-nll-flat-sep",
        "NormalNLL, LeafWise(31,d=6), SeparateTrees",
        common(
            BoostingConfig::normal_nll()
                .with_multi_output_strategy(MultiOutputStrategy::SeparateTrees),
            0x5304,
        ),
        &y_nll_tr,
        &y_nll_ev,
        None,
        None,
        "normal_nll",
        &NormalNll,
    )?;

    run_obj(
        "normal-nll-oblivious-vl",
        "NormalNLL, Oblivious(6), VectorLeaf (#24 residual guard)",
        BoostingConfig::normal_nll()
            .with_oblivious(6)
            .with_multi_output_strategy(MultiOutputStrategy::VectorLeaf)
            .with_n_estimators(n_est)
            .with_learning_rate(0.1)
            .with_min_child_samples(10)
            .with_deterministic(true)
            .with_seed(seed ^ 0x5305),
        &y_nll_tr,
        &y_nll_ev,
        None,
        None,
        "normal_nll",
        &NormalNll,
    )?;

    let ndcg5 = NdcgAtK::new(Some(5))?;
    run_obj(
        "lambdarank-ndcg5",
        "LambdaRank(ndcg@5), LeafWise(31,d=6) + degenerate groups",
        common(BoostingConfig::lambdarank(5), 0x5306),
        &y_rank_tr,
        &y_rank_ev,
        Some(&grp_tr),
        Some(&grp_ev),
        "ndcg@5",
        &ndcg5,
    )?;

    let mc_ll = MulticlassLogLoss::new(7)?;
    run_obj(
        "multiclass-softmax-k7",
        "MulticlassSoftmax(K=7), LeafWise(31,d=6), VectorLeaf",
        common(
            BoostingConfig::multiclass(7)
                .with_multi_output_strategy(MultiOutputStrategy::VectorLeaf),
            0x5307,
        ),
        &y_mc7_tr,
        &y_mc7_ev,
        None,
        None,
        "multiclass_logloss",
        &mc_ll,
    )?;

    Ok(S3ObjectivesReport {
        n_train,
        n_eval,
        n_cols,
        n_estimators: n_est,
        entries,
    })
}

// ============================================================================
// Scenario S4: Deep Forest (d=12, d=16) + Multiclass RF (K=3,7, 18% NaN) +
//              Honest + HistogramCustom + SparseKernelWeights::weighted_quantiles_into
// ============================================================================

fn run_s4_forest_complex(
    scale: ComplexScale,
    repeats: usize,
    seed: u64,
    pool_1t: &ThreadPool,
    pool_nt: &ThreadPool,
) -> arborsum::Result<S4ForestComplexReport> {
    let (n_rows, n_cols, n_trees, n_queries) = match scale {
        ComplexScale::Smoke => (512usize, 16usize, 8u32, 128usize),
        ComplexScale::Standard => (6_000usize, 24usize, 48u32, 1_024usize),
        ComplexScale::Full => (20_000usize, 32usize, 100u32, 4_096usize),
    };
    let warmups = usize::from(scale != ComplexScale::Smoke);
    let nt = pool_nt.num_threads();

    let (x_reg, sig_reg) = gen_dense_signal_f32(n_rows, n_cols, 0.02, seed ^ 0x5400_0001);
    let y_reg_f32: Vec<f32> = sig_reg.iter().map(|&v| v as f32).collect();
    let y_reg_f64: Vec<f64> = sig_reg;
    let rm_reg = RowMajorView::try_new(&x_reg, n_rows, n_cols)?;

    let (x_eval, _) = gen_dense_signal_f32(n_queries, n_cols, 0.02, seed ^ 0x5400_0002);
    let rm_eval = RowMajorView::try_new(&x_eval, n_queries, n_cols)?;
    let cm_eval_buf = transpose_to_col_major_strided(&x_eval, n_queries, n_cols, n_queries);
    let cm_eval = ColMajorView::try_new(&cm_eval_buf, n_queries, n_cols)?;

    // 1. Deep-tree forests: d=12 and d=16 (training + RowMajor/ColMajor predict).
    let mut deep_forest = Vec::with_capacity(2);
    for &target_depth in &[12u32, 16u32] {
        let base_cfg = ExtraTreesConfig::default()
            .with_n_trees(n_trees)
            .with_max_depth(target_depth)
            .with_min_samples_leaf(1)
            .with_max_features(MaxFeatures::Sqrt)
            .with_seed(seed ^ 0x5400_0100 ^ u64::from(target_depth));
        let et1 = ExtraTreesRegressor::new(base_cfg.with_threads(1))?;
        let etnt = ExtraTreesRegressor::new(base_cfg.with_threads(nt))?;

        let mut m1_opt = None;
        let fit_1t_ms = time_median_ms(warmups, repeats, || {
            let m = et1.fit_row_major_f32(rm_reg, &y_reg_f32)?;
            black_box(m.ensemble().num_trees());
            m1_opt = Some(m);
            Ok(())
        })?;
        let mut mnt_opt = None;
        let fit_nt_ms = time_median_ms(warmups, repeats, || {
            let m = etnt.fit_row_major_f32(rm_reg, &y_reg_f32)?;
            black_box(m.ensemble().num_trees());
            mnt_opt = Some(m);
            Ok(())
        })?;
        let m1 = m1_opt.ok_or_else(|| ArborError::InvalidData {
            context: "complex_bench::s4_deep",
            reason: format!("missing 1T deep forest d={target_depth}"),
        })?;
        let mnt = mnt_opt.ok_or_else(|| ArborError::InvalidData {
            context: "complex_bench::s4_deep",
            reason: format!("missing NT deep forest d={target_depth}"),
        })?;

        let ens = mnt.ensemble();
        let actual_max_depth = ens.max_depth();
        let total_leaves: usize = ens
            .flat_trees()
            .map(|ts| ts.iter().map(|t| t.num_leaves() as usize).sum())
            .unwrap_or(0);
        let mean_leaves = safe_ratio(total_leaves as f64, ens.num_trees() as f64);

        let mut p1_rm = vec![0.0_f64; n_queries];
        let mut pnt_rm = vec![0.0_f64; n_queries];
        let mut pnt_cm = vec![0.0_f64; n_queries];

        let predict_rm_1t_ms = time_median_ms(warmups, repeats, || {
            m1.predict_block_into(RowBlockView::from(rm_eval), &mut p1_rm, pool_1t)?;
            black_box(&p1_rm);
            Ok(())
        })?;
        let predict_rm_nt_ms = time_median_ms(warmups, repeats, || {
            mnt.predict_block_into(RowBlockView::from(rm_eval), &mut pnt_rm, pool_nt)?;
            black_box(&pnt_rm);
            Ok(())
        })?;
        let predict_cm_nt_ms = time_median_ms(warmups, repeats, || {
            mnt.predict_block_into(RowBlockView::from(cm_eval), &mut pnt_cm, pool_nt)?;
            black_box(&pnt_cm);
            Ok(())
        })?;

        let exact = assert_f64_slice_bit_exact("complex_bench::s4_deep_rm", &p1_rm, &pnt_rm)
            .is_ok()
            && assert_f64_slice_bit_exact("complex_bench::s4_deep_cm", &pnt_rm, &pnt_cm).is_ok();

        deep_forest.push(S4DeepForestEntry {
            case_id: format!("et-d{target_depth}"),
            target_depth,
            actual_max_depth,
            mean_leaves_per_tree: mean_leaves,
            fit_1t_ms,
            fit_nt_ms,
            predict_rm_1t_ms,
            predict_rm_nt_ms,
            predict_cm_nt_ms,
            zero_ulp_exact: exact,
            pred_checksum: checksum_f64_bits(&pnt_rm),
        });
    }

    let mut subcases = Vec::with_capacity(6);

    // 2. Short-slice K=3 and K=7 multiclass Histogram RF with 18% NaN + OOB (`ls#37` guard).
    let (x_nan18, sig_nan18) = gen_dense_signal_f32(n_rows, n_cols, 0.18, seed ^ 0x5400_0200);
    let rm_nan18 = RowMajorView::try_new(&x_nan18, n_rows, n_cols)?;
    let check_n = n_rows.min(256);
    let rm_nan18_chk = RowMajorView::try_new(&x_nan18[..check_n * n_cols], check_n, n_cols)?;

    for &k_cls in &[3usize, 7usize] {
        let y_cls: Vec<f32> = sig_nan18
            .iter()
            .enumerate()
            .map(|(i, &s)| {
                if i < k_cls {
                    i as f32
                } else {
                    ((((s + 5.0) / 10.0).clamp(0.0, 0.999_999) * (k_cls as f64)).floor() as usize)
                        .min(k_cls - 1) as f32
                }
            })
            .collect();

        let base = RandomForestConfig::default()
            .with_n_trees(n_trees)
            .with_split_strategy(SplitStrategy::Histogram)
            .with_max_depth(10)
            .with_min_samples_leaf(3)
            .with_max_features(MaxFeatures::Sqrt)
            .with_oob_score(true)
            .with_seed(seed ^ 0x5400_0210 ^ (k_cls as u64));
        let rf1 = RandomForestClassifier::new(base.with_threads(1), ClassificationCriterion::Gini)?;
        let rfnt =
            RandomForestClassifier::new(base.with_threads(nt), ClassificationCriterion::Gini)?;

        let mut m1_opt = None;
        let t1 = time_median_ms(warmups, repeats, || {
            let m = rf1.fit_row_major_f32(rm_nan18, &y_cls)?;
            black_box(m.ensemble().num_trees());
            m1_opt = Some(m);
            Ok(())
        })?;
        let mut mnt_opt = None;
        let tnt = time_median_ms(warmups, repeats, || {
            let m = rfnt.fit_row_major_f32(rm_nan18, &y_cls)?;
            black_box(m.ensemble().num_trees());
            mnt_opt = Some(m);
            Ok(())
        })?;
        let m1 = m1_opt.ok_or_else(|| ArborError::InvalidData {
            context: "complex_bench::s4_mc_rf",
            reason: format!("missing 1T multiclass RF K={k_cls}"),
        })?;
        let mnt = mnt_opt.ok_or_else(|| ArborError::InvalidData {
            context: "complex_bench::s4_mc_rf",
            reason: format!("missing NT multiclass RF K={k_cls}"),
        })?;

        let p1 = m1.predict_proba_row_major_f32(rm_nan18_chk)?;
        let pnt = mnt.predict_proba_row_major_f32(rm_nan18_chk)?;
        let oob_ok = match (m1.oob_decision_function(), mnt.oob_decision_function()) {
            (Some(a), Some(b)) => {
                a.len() == b.len()
                    && a.iter()
                        .zip(b.iter())
                        .all(|(x, y)| x.to_bits() == y.to_bits())
            }
            _ => false,
        };
        let oob_acc = mnt.oob_score().unwrap_or(f64::NAN);
        subcases.push(S4SubcaseEntry {
            case_id: format!("rf-mc-k{k_cls}-nan18"),
            detail: format!("Histogram RF, Gini, K={k_cls}, 18% NaN, OOB={oob_acc:.3}"),
            time_1t_ms: t1,
            time_nt_ms: tnt,
            scaling_speedup: safe_ratio(t1, tnt),
            zero_ulp_1t_vs_nt: oob_ok
                && oob_acc.is_finite()
                && assert_f64_slice_bit_exact("complex_bench::s4_mc", &p1, &pnt).is_ok(),
            checksum: checksum_f64_bits(&pnt),
        });
    }

    // 3. Honest RF + leaf membership + SparseKernelWeights extraction.
    let honest_base = RandomForestConfig::default()
        .with_n_trees(n_trees)
        .with_max_depth(10)
        .with_min_samples_leaf(4)
        .with_max_features(MaxFeatures::Sqrt)
        .with_bootstrap(false)
        .with_max_samples(SubsampleSpec::Fraction(0.5))
        .with_honesty(HonestConfig::new(0.5))
        .with_leaf_membership(true)
        .with_seed(seed ^ 0x5400_0300);
    let h1 = RandomForestRegressor::new(honest_base.with_threads(1))?;
    let hnt = RandomForestRegressor::new(honest_base.with_threads(nt))?;

    let mut hm1_opt = None;
    let ht1 = time_median_ms(warmups, repeats, || {
        let m = h1.fit_row_major_f32(rm_reg, &y_reg_f32)?;
        black_box(m.ensemble().num_trees());
        hm1_opt = Some(m);
        Ok(())
    })?;
    let mut hmnt_opt = None;
    let htnt = time_median_ms(warmups, repeats, || {
        let m = hnt.fit_row_major_f32(rm_reg, &y_reg_f32)?;
        black_box(m.ensemble().num_trees());
        hmnt_opt = Some(m);
        Ok(())
    })?;
    let hm1 = hm1_opt.ok_or_else(|| ArborError::InvalidData {
        context: "complex_bench::s4_honest",
        reason: "missing 1T Honest RF".to_string(),
    })?;
    let hmnt = hmnt_opt.ok_or_else(|| ArborError::InvalidData {
        context: "complex_bench::s4_honest",
        reason: "missing NT Honest RF".to_string(),
    })?;
    let hp1 = hm1.predict_row_major_f32(rm_eval)?;
    let hpnt = hmnt.predict_row_major_f32(rm_eval)?;
    subcases.push(S4SubcaseEntry {
        case_id: "rf-honest".to_string(),
        detail: "RandomForestRegressor + HonestConfig(0.5) + leaf_membership".to_string(),
        time_1t_ms: ht1,
        time_nt_ms: htnt,
        scaling_speedup: safe_ratio(ht1, htnt),
        zero_ulp_1t_vs_nt: assert_f64_slice_bit_exact("complex_bench::s4_honest", &hp1, &hpnt)
            .is_ok(),
        checksum: checksum_f64_bits(&hpnt),
    });

    // 4. HistogramCustomForestBuilder with custom MSE rule + IdentityRelabeler.
    {
        let base = HistogramCustomForestBuilder::new(n_trees)
            .with_max_depth(10)
            .with_min_samples_leaf(4)
            .with_max_features(MaxFeatures::Sqrt)
            .with_leaf_membership(true)
            .with_seed(seed ^ 0x5400_0400);
        let b1 = base.with_threads(1);
        let bnt = base.with_threads(nt);
        let map_err = |e: HistogramCustomFitError<
            core::convert::Infallible,
            core::convert::Infallible,
        >| match e {
            HistogramCustomFitError::Arbor(a) => a,
            HistogramCustomFitError::Rule(x) | HistogramCustomFitError::Relabeler(x) => match x {},
        };
        let mut c1_opt = None;
        let ct1 = time_median_ms(warmups, repeats, || {
            let m = b1
                .fit_block_with_pool(
                    RowBlockView::from(rm_reg),
                    &ComplexHistMseRule,
                    &IdentityRelabeler,
                    &(),
                    ForestFitOptions::new(),
                    Some(&y_reg_f64),
                    pool_1t,
                )
                .map_err(map_err)?;
            black_box(m.num_trees());
            c1_opt = Some(m);
            Ok(())
        })?;
        let mut cnt_opt = None;
        let ctnt = time_median_ms(warmups, repeats, || {
            let m = bnt
                .fit_block_with_pool(
                    RowBlockView::from(rm_reg),
                    &ComplexHistMseRule,
                    &IdentityRelabeler,
                    &(),
                    ForestFitOptions::new(),
                    Some(&y_reg_f64),
                    pool_nt,
                )
                .map_err(map_err)?;
            black_box(m.num_trees());
            cnt_opt = Some(m);
            Ok(())
        })?;
        let c1 = c1_opt.ok_or_else(|| ArborError::InvalidData {
            context: "complex_bench::s4_hist_custom",
            reason: "missing 1T HistogramCustom forest".to_string(),
        })?;
        let cnt = cnt_opt.ok_or_else(|| ArborError::InvalidData {
            context: "complex_bench::s4_hist_custom",
            reason: "missing NT HistogramCustom forest".to_string(),
        })?;
        let mut cp1 = vec![0.0_f64; n_queries];
        let mut cpnt = vec![0.0_f64; n_queries];
        c1.predict_block_seq_into(RowBlockView::from(rm_eval), &mut cp1)?;
        cnt.predict_block_into(RowBlockView::from(rm_eval), &mut cpnt, pool_nt)?;
        subcases.push(S4SubcaseEntry {
            case_id: "histogram-custom-mse".to_string(),
            detail: "HistogramCustomForestBuilder + IdentityRelabeler".to_string(),
            time_1t_ms: ct1,
            time_nt_ms: ctnt,
            scaling_speedup: safe_ratio(ct1, ctnt),
            zero_ulp_1t_vs_nt: assert_f64_slice_bit_exact("complex_bench::s4_hc", &cp1, &cpnt)
                .is_ok(),
            checksum: checksum_f64_bits(&cpnt),
        });
    }

    // 5. SparseKernelWeights extraction (zero-alloc KernelWeightsWorkspace steady-state path) +
    //    `weighted_quantiles_into` (1T seq vs NT pool).
    {
        let mut kw_ws_1t = hmnt.allocate_kernel_weights_workspace(n_queries, 1)?;
        let mut kw_ws_nt = hmnt.allocate_kernel_weights_workspace(n_queries, nt)?;
        let mut kw_seq = SparseKernelWeights::with_capacity(n_queries, 0, n_rows);
        let mut kw_par = SparseKernelWeights::with_capacity(n_queries, 0, n_rows);
        // Prime steady-state CSR capacity once before timed loop so zero-alloc Roofline is measured.
        hmnt.kernel_weights_block_seq_with_workspace_into(
            RowBlockView::from(rm_eval),
            &mut kw_ws_1t,
            &mut kw_seq,
        )?;
        hmnt.kernel_weights_block_with_workspace_into(
            RowBlockView::from(rm_eval),
            &mut kw_ws_nt,
            &mut kw_par,
            pool_nt,
        )?;

        let kw_1t_ms = time_median_ms(warmups, repeats, || {
            hmnt.kernel_weights_block_seq_with_workspace_into(
                RowBlockView::from(rm_eval),
                &mut kw_ws_1t,
                &mut kw_seq,
            )?;
            black_box(kw_seq.nnz());
            Ok(())
        })?;
        let kw_nt_ms = time_median_ms(warmups, repeats, || {
            hmnt.kernel_weights_block_with_workspace_into(
                RowBlockView::from(rm_eval),
                &mut kw_ws_nt,
                &mut kw_par,
                pool_nt,
            )?;
            black_box(kw_par.nnz());
            Ok(())
        })?;
        let kw_exact = kw_seq.indptr() == kw_par.indptr()
            && kw_seq.indices() == kw_par.indices()
            && assert_f64_slice_bit_exact("complex_bench::s4_kw", kw_seq.values(), kw_par.values())
                .is_ok();
        subcases.push(S4SubcaseEntry {
            case_id: "sparse-kernel-weights".to_string(),
            detail: format!("Honest RF SparseKernelWeights (nnz={})", kw_par.nnz()),
            time_1t_ms: kw_1t_ms,
            time_nt_ms: kw_nt_ms,
            scaling_speedup: safe_ratio(kw_1t_ms, kw_nt_ms),
            zero_ulp_1t_vs_nt: kw_exact,
            checksum: checksum_f64_bits(kw_par.values()),
        });

        let alphas = [0.10_f64, 0.25, 0.50, 0.75, 0.90];
        let n_q = kw_par.n_query_rows();
        let mut q_seq = vec![0.0_f64; n_q * alphas.len()];
        let mut q_par = vec![0.0_f64; n_q * alphas.len()];
        let wq_1t_ms = time_median_ms(warmups, repeats, || {
            kw_par.weighted_quantiles_seq_into(&y_reg_f64, &alphas, &mut q_seq)?;
            black_box(&q_seq);
            Ok(())
        })?;
        let wq_nt_ms = time_median_ms(warmups, repeats, || {
            kw_par.weighted_quantiles_into(&y_reg_f64, &alphas, &mut q_par, pool_nt)?;
            black_box(&q_par);
            Ok(())
        })?;
        let mut monotone_ok = true;
        for r in 0..n_q {
            let row = &q_par[r * alphas.len()..(r + 1) * alphas.len()];
            for w in row.windows(2) {
                if !w[0].is_finite() || !w[1].is_finite() || w[0] > w[1] + 1e-12 {
                    monotone_ok = false;
                    break;
                }
            }
        }
        subcases.push(S4SubcaseEntry {
            case_id: "weighted-quantiles-into".to_string(),
            detail: format!("5 quantiles x {n_q} queries (nnz={})", kw_par.nnz()),
            time_1t_ms: wq_1t_ms,
            time_nt_ms: wq_nt_ms,
            scaling_speedup: safe_ratio(wq_1t_ms, wq_nt_ms),
            zero_ulp_1t_vs_nt: monotone_ok
                && assert_f64_slice_bit_exact("complex_bench::s4_wq", &q_seq, &q_par).is_ok(),
            checksum: checksum_f64_bits(&q_par),
        });
    }

    Ok(S4ForestComplexReport {
        n_rows,
        n_cols,
        n_trees,
        n_queries,
        deep_forest,
        subcases,
    })
}

// ============================================================================
// Scenario S5: 4-Regime Inference + Power-of-2 ColMajor Stride + Leaf Matrix
// ============================================================================

fn run_s5_inference(
    scale: ComplexScale,
    repeats: usize,
    seed: u64,
    pool_nt: &ThreadPool,
) -> arborsum::Result<S5InferenceReport> {
    let (fit_rows, n_cols, n_trees, batch_sizes, stride_eval_rows, lm_rows) = match scale {
        ComplexScale::Smoke => (
            1_024usize,
            16usize,
            16u32,
            S5_BATCH_SIZES_SMOKE,
            1_024usize,
            1_024usize,
        ),
        ComplexScale::Standard => (
            12_000usize,
            32usize,
            64u32,
            S5_BATCH_SIZES_STANDARD,
            S5_COL_STRIDE_POW2,
            32_768usize,
        ),
        ComplexScale::Full => (
            20_000usize,
            32usize,
            100u32,
            S5_BATCH_SIZES_STANDARD,
            S5_COL_STRIDE_POW2,
            65_536usize,
        ),
    };
    let warmups = usize::from(scale != ComplexScale::Smoke);
    let nt = pool_nt.num_threads();

    let (x_fit, sig_fit) = gen_dense_signal_f32(fit_rows, n_cols, 0.05, seed ^ 0x5500_0001);
    let y_reg: Vec<f32> = sig_fit.iter().map(|&v| v as f32).collect();
    let y_mc7: Vec<f32> = sig_fit
        .iter()
        .enumerate()
        .map(|(i, &s)| {
            if i < 7 {
                i as f32
            } else {
                ((((s + 5.0) / 10.0).clamp(0.0, 0.999_999) * 7.0).floor() as u32).min(6) as f32
            }
        })
        .collect();
    let rm_fit = RowMajorView::try_new(&x_fit, fit_rows, n_cols)?;

    let flat_d6 = GbdtBooster::new(
        BoostingConfig::l2()
            .with_leaf_wise(64, Some(6))
            .with_n_estimators(n_trees)
            .with_learning_rate(0.1)
            .with_min_child_samples(5)
            .with_deterministic(true)
            .with_threads(nt)
            .with_seed(seed ^ 0x5501),
    )?
    .fit_row_major_f32(rm_fit, &y_reg)?;

    // Unbalanced LeafWise d=9..12 (directly probes `#24` residual #2: max_depth > 6 B=32 gap).
    let flat_unbal_d12 = GbdtBooster::new(
        BoostingConfig::l2()
            .with_leaf_wise(127, Some(12))
            .with_n_estimators(n_trees)
            .with_learning_rate(0.1)
            .with_min_child_samples(2)
            .with_deterministic(true)
            .with_threads(nt)
            .with_seed(seed ^ 0x5502),
    )?
    .fit_row_major_f32(rm_fit, &y_reg)?;

    let ob_d6 = GbdtBooster::new(
        BoostingConfig::l2()
            .with_oblivious(6)
            .with_n_estimators(n_trees)
            .with_learning_rate(0.1)
            .with_min_child_samples(5)
            .with_deterministic(true)
            .with_threads(nt)
            .with_seed(seed ^ 0x5503),
    )?
    .fit_row_major_f32(rm_fit, &y_reg)?;

    let ob_vl_k7 = GbdtBooster::new(
        BoostingConfig::multiclass(7)
            .with_oblivious(6)
            .with_multi_output_strategy(MultiOutputStrategy::VectorLeaf)
            .with_n_estimators(n_trees.min(48))
            .with_learning_rate(0.1)
            .with_min_child_samples(5)
            .with_deterministic(true)
            .with_threads(nt)
            .with_seed(seed ^ 0x5504),
    )?
    .fit_row_major_f32(rm_fit, &y_mc7)?;

    let max_b = batch_sizes.iter().copied().max().unwrap_or(2_048);
    let (x_eval_large, _) = gen_dense_signal_f32(max_b, n_cols, 0.05, seed ^ 0x5500_0009);

    let models: [(&str, &GbdtModel); 4] = [
        ("flat-d6", &flat_d6),
        ("flat-lw-unbalanced-d12", &flat_unbal_d12),
        ("oblivious-d6", &ob_d6),
        ("oblivious-d6-vl-k7", &ob_vl_k7),
    ];

    let mut batch_sweep = Vec::with_capacity(models.len() * batch_sizes.len());
    for (model_id, model) in models {
        let ens = model.ensemble();
        let k_out = ens.num_outputs();
        for &b in &batch_sizes {
            let view = RowMajorView::try_new(&x_eval_large[..b * n_cols], b, n_cols)?;
            let block = RowBlockView::from(view);
            let mut out_seq = vec![0.0_f64; b * k_out];
            let mut out_par = vec![0.0_f64; b * k_out];

            // For tiny micro-batches (B <= 64), average over inner loop to overcome timer jitter.
            let inner = match (scale, b) {
                (ComplexScale::Smoke, _) => 1usize,
                (_, 1..=8) => 200usize,
                (_, 9..=64) => 50usize,
                _ => 1usize,
            };

            let seq_total_ms = time_median_ms(warmups, repeats, || {
                for _ in 0..inner {
                    ens.predict_block_seq_into(block, true, &mut out_seq)?;
                    black_box(&out_seq);
                }
                Ok(())
            })?;
            let par_total_ms = time_median_ms(warmups, repeats, || {
                for _ in 0..inner {
                    ens.predict_block_into(block, true, &mut out_par, pool_nt)?;
                    black_box(&out_par);
                }
                Ok(())
            })?;

            let seq_ms = seq_total_ms / (inner as f64);
            let par_nt_ms = par_total_ms / (inner as f64);
            let exact =
                assert_f64_slice_bit_exact("complex_bench::s5_batch", &out_seq, &out_par).is_ok();

            batch_sweep.push(S5BatchEntry {
                model_id: model_id.to_string(),
                actual_max_depth: ens.max_depth(),
                num_trees: ens.num_trees(),
                num_outputs: k_out,
                batch_size: b,
                seq_ms,
                par_nt_ms,
                seq_us_per_row: safe_ratio(seq_ms * 1_000.0, b as f64),
                par_nt_mrows_per_sec: safe_ratio(b as f64, par_nt_ms * 1_000.0),
                zero_ulp_seq_vs_par: exact,
                pred_checksum: checksum_f64_bits(&out_par),
            });
        }
    }

    // Power-of-2 (65536) vs odd (65537) ColMajor stride cache-set-aliasing check.
    let stride_rows = stride_eval_rows.min(max_b);
    let cm_pow2_buf = transpose_to_col_major_strided(
        &x_eval_large[..stride_rows * n_cols],
        stride_rows,
        n_cols,
        S5_COL_STRIDE_POW2,
    );
    let cm_odd_buf = transpose_to_col_major_strided(
        &x_eval_large[..stride_rows * n_cols],
        stride_rows,
        n_cols,
        S5_COL_STRIDE_ODD,
    );
    let cm_pow2 =
        ColMajorView::try_new_strided(&cm_pow2_buf, stride_rows, n_cols, S5_COL_STRIDE_POW2)?;
    let cm_odd =
        ColMajorView::try_new_strided(&cm_odd_buf, stride_rows, n_cols, S5_COL_STRIDE_ODD)?;

    let mut col_stride_aliasing = Vec::with_capacity(2);
    for (model_id, model) in [
        ("flat-lw-unbalanced-d12", &flat_unbal_d12),
        ("oblivious-d6", &ob_d6),
    ] {
        let ens = model.ensemble();
        let mut p_pow2_1t = vec![0.0_f64; stride_rows];
        let mut p_odd_1t = vec![0.0_f64; stride_rows];
        let mut p_pow2_nt = vec![0.0_f64; stride_rows];
        let mut p_odd_nt = vec![0.0_f64; stride_rows];

        let stride_pow2_1t_ms = time_median_ms(warmups, repeats, || {
            ens.predict_block_seq_into(RowBlockView::from(cm_pow2), true, &mut p_pow2_1t)?;
            black_box(&p_pow2_1t);
            Ok(())
        })?;
        let stride_odd_1t_ms = time_median_ms(warmups, repeats, || {
            ens.predict_block_seq_into(RowBlockView::from(cm_odd), true, &mut p_odd_1t)?;
            black_box(&p_odd_1t);
            Ok(())
        })?;
        let stride_pow2_nt_ms = time_median_ms(warmups, repeats, || {
            ens.predict_block_into(RowBlockView::from(cm_pow2), true, &mut p_pow2_nt, pool_nt)?;
            black_box(&p_pow2_nt);
            Ok(())
        })?;
        let stride_odd_nt_ms = time_median_ms(warmups, repeats, || {
            ens.predict_block_into(RowBlockView::from(cm_odd), true, &mut p_odd_nt, pool_nt)?;
            black_box(&p_odd_nt);
            Ok(())
        })?;

        let exact = assert_f64_slice_bit_exact("complex_bench::s5_s1", &p_pow2_1t, &p_odd_1t)
            .is_ok()
            && assert_f64_slice_bit_exact("complex_bench::s5_s2", &p_pow2_1t, &p_pow2_nt).is_ok()
            && assert_f64_slice_bit_exact("complex_bench::s5_s3", &p_pow2_nt, &p_odd_nt).is_ok();

        col_stride_aliasing.push(S5StrideEntry {
            model_id: model_id.to_string(),
            n_rows: stride_rows,
            stride_pow2_1t_ms,
            stride_odd_1t_ms,
            stride_pow2_nt_ms,
            stride_odd_nt_ms,
            pow2_vs_odd_nt_ratio: safe_ratio(stride_pow2_nt_ms, stride_odd_nt_ms),
            zero_ulp_exact: exact,
        });
    }

    // `predict_leaf_matrix_into` on unbalanced FlatTree d=9..12 and Oblivious(6).
    let lm_n = lm_rows.min(max_b);
    let lm_view = RowMajorView::try_new(&x_eval_large[..lm_n * n_cols], lm_n, n_cols)?;
    let lm_block = RowBlockView::from(lm_view);
    let mut leaf_matrix = Vec::with_capacity(2);
    for (model_id, model) in [
        ("flat-lw-unbalanced-d12", &flat_unbal_d12),
        ("oblivious-d6", &ob_d6),
    ] {
        let n_t = model.num_trees();
        let mut lm_seq = vec![0u32; lm_n * n_t];
        let mut lm_par = vec![0u32; lm_n * n_t];
        let seq_ms = time_median_ms(warmups, repeats, || {
            model.predict_leaf_matrix_seq_into(lm_block, &mut lm_seq)?;
            black_box(&lm_seq);
            Ok(())
        })?;
        let par_nt_ms = time_median_ms(warmups, repeats, || {
            model.predict_leaf_matrix_into(lm_block, &mut lm_par, pool_nt)?;
            black_box(&lm_par);
            Ok(())
        })?;
        leaf_matrix.push(S5LeafMatrixEntry {
            model_id: model_id.to_string(),
            n_rows: lm_n,
            num_trees: n_t,
            seq_ms,
            par_nt_ms,
            scaling_speedup: safe_ratio(seq_ms, par_nt_ms),
            exact_match: lm_seq == lm_par,
            leaf_checksum: checksum_u32(&lm_par),
        });
    }

    Ok(S5InferenceReport {
        n_cols,
        batch_sweep,
        col_stride_aliasing,
        leaf_matrix,
    })
}

// ============================================================================
// Scenario S6: TreeSHAP Complex Mix
// ============================================================================

fn run_s6_shap_complex(
    scale: ComplexScale,
    repeats: usize,
    seed: u64,
    pool_1t: &ThreadPool,
    pool_nt: &ThreadPool,
) -> arborsum::Result<S6ShapComplexReport> {
    let (fit_rows, n_eval, n_inter_eval, n_trees, deep_trees) = match scale {
        ComplexScale::Smoke => (512usize, 32usize, 12usize, 8u32, 4usize),
        ComplexScale::Standard => (4_096usize, 256usize, 64usize, 32u32, 8usize),
        ComplexScale::Full => (8_192usize, 512usize, 128usize, 48u32, 16usize),
    };
    let warmups = usize::from(scale != ComplexScale::Smoke);
    let nt = pool_nt.num_threads();
    let p_dim = 32usize;

    let (x_tr, sig_tr) = gen_dense_signal_f32(fit_rows, p_dim, 0.04, seed ^ 0x5600_0001);
    let (x_ev, _) = gen_dense_signal_f32(n_eval.max(64), p_dim, 0.04, seed ^ 0x5600_0002);
    let y_reg: Vec<f32> = sig_tr.iter().map(|&v| v as f32).collect();
    let y_mc7: Vec<f32> = sig_tr
        .iter()
        .enumerate()
        .map(|(i, &s)| {
            if i < 7 {
                i as f32
            } else {
                ((((s + 5.0) / 10.0).clamp(0.0, 0.999_999) * 7.0).floor() as u32).min(6) as f32
            }
        })
        .collect();

    let rm_tr = RowMajorView::try_new(&x_tr, fit_rows, p_dim)?;
    let rm_ev = RowMajorView::try_new(&x_ev[..n_eval * p_dim], n_eval, p_dim)?;
    let ev_block = RowBlockView::from(rm_ev);
    let rm_bg64 = RowMajorView::try_new(&x_tr[..64 * p_dim], 64, p_dim)?;

    let flat_model = GbdtBooster::new(
        BoostingConfig::l2()
            .with_leaf_wise(31, Some(6))
            .with_n_estimators(n_trees)
            .with_learning_rate(0.1)
            .with_min_child_samples(8)
            .with_deterministic(true)
            .with_threads(nt)
            .with_seed(seed ^ 0x5601),
    )?
    .fit_row_major_f32(rm_tr, &y_reg)?;

    let ob_vl_k7 = GbdtBooster::new(
        BoostingConfig::multiclass(7)
            .with_oblivious(6)
            .with_multi_output_strategy(MultiOutputStrategy::VectorLeaf)
            .with_n_estimators(n_trees)
            .with_learning_rate(0.1)
            .with_min_child_samples(8)
            .with_deterministic(true)
            .with_threads(nt)
            .with_seed(seed ^ 0x5602),
    )?
    .fit_row_major_f32(rm_tr, &y_mc7)?;

    let mut entries = Vec::with_capacity(7);

    // Helper for standard TreeShapExplainer (Linear / PathDependent) efficiency check.
    let compute_max_eff = |shap_buf: &[f64],
                           raw_preds: &[f64],
                           n_rows: usize,
                           p: usize,
                           k: usize|
     -> arborsum::Result<f64> {
        let stride = p + 1;
        let mut max_err = 0.0_f64;
        for r in 0..n_rows {
            for c in 0..k {
                let off = (r * k + c) * stride;
                let s = neumaier_sum(&shap_buf[off..off + stride])?;
                let err = (s - raw_preds[r * k + c]).abs();
                if err > max_err {
                    max_err = err;
                }
            }
        }
        Ok(max_err)
    };

    // 1 & 2. FlatTree d=6: Linear vs PathDependent
    let mut flat_raw = vec![0.0_f64; n_eval];
    flat_model.predict_raw_row_major_f32_seq_into(rm_ev, &mut flat_raw)?;

    let exp_lin = TreeShapExplainer::new(
        flat_model.ensemble(),
        TreeShapConfig {
            algorithm: TreeShapAlgorithm::Linear,
            cover_source: CoverSource::Auto,
            parallelism: ParallelismConfig::default(),
        },
    )?;
    let exp_pd = TreeShapExplainer::new(
        flat_model.ensemble(),
        TreeShapConfig {
            algorithm: TreeShapAlgorithm::PathDependent,
            cover_source: CoverSource::Auto,
            parallelism: ParallelismConfig::default(),
        },
    )?;

    let flat_len = n_eval * (p_dim + 1);
    let mut lin_1t = vec![0.0_f64; flat_len];
    let mut lin_nt = vec![0.0_f64; flat_len];
    let mut ws_l1 = exp_lin.allocate_workspace(1)?;
    let mut ws_lnt = exp_lin.allocate_workspace(nt)?;
    let lin_1t_ms = time_median_ms(warmups, repeats, || {
        exp_lin.explain_block_with_workspace_into(ev_block, &mut lin_1t, &mut ws_l1, pool_1t)?;
        black_box(&lin_1t);
        Ok(())
    })?;
    let lin_nt_ms = time_median_ms(warmups, repeats, || {
        exp_lin.explain_block_with_workspace_into(ev_block, &mut lin_nt, &mut ws_lnt, pool_nt)?;
        black_box(&lin_nt);
        Ok(())
    })?;

    let mut pd_1t = vec![0.0_f64; flat_len];
    let mut pd_nt = vec![0.0_f64; flat_len];
    let mut ws_p1 = exp_pd.allocate_workspace(1)?;
    let mut ws_pnt = exp_pd.allocate_workspace(nt)?;
    let pd_1t_ms = time_median_ms(warmups, repeats, || {
        exp_pd.explain_block_with_workspace_into(ev_block, &mut pd_1t, &mut ws_p1, pool_1t)?;
        black_box(&pd_1t);
        Ok(())
    })?;
    let pd_nt_ms = time_median_ms(warmups, repeats, || {
        exp_pd.explain_block_with_workspace_into(ev_block, &mut pd_nt, &mut ws_pnt, pool_nt)?;
        black_box(&pd_nt);
        Ok(())
    })?;

    let lin_vs_pd = lin_nt
        .iter()
        .zip(pd_nt.iter())
        .fold(0.0_f64, |acc, (&a, &b)| acc.max((a - b).abs()));

    entries.push(S6ShapEntry {
        case_id: "linear-flat-d6".to_string(),
        n_features: p_dim,
        num_trees: flat_model.num_trees(),
        max_depth: flat_model.ensemble().max_depth(),
        num_outputs: 1,
        n_eval_rows: n_eval,
        time_1t_ms: lin_1t_ms,
        time_nt_ms: lin_nt_ms,
        us_per_row_nt: safe_ratio(lin_nt_ms * 1_000.0, n_eval as f64),
        scaling_speedup: safe_ratio(lin_1t_ms, lin_nt_ms),
        max_efficiency_err: compute_max_eff(&lin_nt, &flat_raw, n_eval, p_dim, 1)?,
        max_symmetry_err: None,
        max_cross_alg_diff: Some(lin_vs_pd),
        zero_ulp_1t_vs_nt: assert_f64_slice_bit_exact("complex_bench::s6_lin", &lin_1t, &lin_nt)
            .is_ok(),
        shap_checksum: checksum_f64_bits(&lin_nt),
    });

    entries.push(S6ShapEntry {
        case_id: "path-dependent-flat-d6".to_string(),
        n_features: p_dim,
        num_trees: flat_model.num_trees(),
        max_depth: flat_model.ensemble().max_depth(),
        num_outputs: 1,
        n_eval_rows: n_eval,
        time_1t_ms: pd_1t_ms,
        time_nt_ms: pd_nt_ms,
        us_per_row_nt: safe_ratio(pd_nt_ms * 1_000.0, n_eval as f64),
        scaling_speedup: safe_ratio(pd_1t_ms, pd_nt_ms),
        max_efficiency_err: compute_max_eff(&pd_nt, &flat_raw, n_eval, p_dim, 1)?,
        max_symmetry_err: None,
        max_cross_alg_diff: Some(lin_vs_pd),
        zero_ulp_1t_vs_nt: assert_f64_slice_bit_exact("complex_bench::s6_pd", &pd_1t, &pd_nt)
            .is_ok(),
        shap_checksum: checksum_f64_bits(&pd_nt),
    });

    // 3. Interventional TreeSHAP (`bg = 64`).
    {
        let exp_int = InterventionalTreeShapExplainer::new(
            flat_model.ensemble(),
            RowBlockView::from(rm_bg64),
            ParallelismConfig::default(),
        )?;
        let mut int_1t = vec![0.0_f64; flat_len];
        let mut int_nt = vec![0.0_f64; flat_len];
        let mut ws_i1 = exp_int.allocate_workspace(1)?;
        let mut ws_int = exp_int.allocate_workspace(nt)?;

        let int_1t_ms = time_median_ms(warmups, repeats, || {
            exp_int.explain_block_with_workspace_into(
                ev_block,
                &mut int_1t,
                &mut ws_i1,
                pool_1t,
            )?;
            black_box(&int_1t);
            Ok(())
        })?;
        let int_nt_ms = time_median_ms(warmups, repeats, || {
            exp_int.explain_block_with_workspace_into(
                ev_block,
                &mut int_nt,
                &mut ws_int,
                pool_nt,
            )?;
            black_box(&int_nt);
            Ok(())
        })?;
        entries.push(S6ShapEntry {
            case_id: "interventional-bg64".to_string(),
            n_features: p_dim,
            num_trees: flat_model.num_trees(),
            max_depth: flat_model.ensemble().max_depth(),
            num_outputs: 1,
            n_eval_rows: n_eval,
            time_1t_ms: int_1t_ms,
            time_nt_ms: int_nt_ms,
            us_per_row_nt: safe_ratio(int_nt_ms * 1_000.0, n_eval as f64),
            scaling_speedup: safe_ratio(int_1t_ms, int_nt_ms),
            max_efficiency_err: compute_max_eff(&int_nt, &flat_raw, n_eval, p_dim, 1)?,
            max_symmetry_err: None,
            max_cross_alg_diff: None,
            zero_ulp_1t_vs_nt: assert_f64_slice_bit_exact(
                "complex_bench::s6_int",
                &int_1t,
                &int_nt,
            )
            .is_ok(),
            shap_checksum: checksum_f64_bits(&int_nt),
        });
    }

    // 4. Pairwise Interactions (`P = 32`, zero-alloc interaction workspace steady-state path).
    {
        let inter_view = RowMajorView::try_new(&x_ev[..n_inter_eval * p_dim], n_inter_eval, p_dim)?;
        let inter_block = RowBlockView::from(inter_view);
        let buf_len = ShapInteractionLayout {
            n_rows: n_inter_eval,
            n_features: p_dim,
            num_outputs: 1,
        }
        .checked_buffer_len()?;
        let mut out_1t = vec![0.0_f64; buf_len];
        let mut out_nt = vec![0.0_f64; buf_len];
        let mut ws_inter_1t = exp_lin.allocate_interaction_workspace(1)?;
        let mut ws_inter_nt = exp_lin.allocate_interaction_workspace(nt)?;
        let t1 = time_median_ms(warmups, repeats, || {
            exp_lin.explain_interactions_block_seq_with_workspace_into(
                inter_block,
                &mut out_1t,
                &mut ws_inter_1t,
            )?;
            black_box(&out_1t);
            Ok(())
        })?;
        let tnt = time_median_ms(warmups, repeats, || {
            exp_lin.explain_interactions_block_with_workspace_into(
                inter_block,
                &mut out_nt,
                &mut ws_inter_nt,
                pool_nt,
            )?;
            black_box(&out_nt);
            Ok(())
        })?;

        let stride = p_dim * p_dim + 1;
        let mut max_sym = 0.0_f64;
        let mut max_eff = 0.0_f64;
        for (r, &raw_p) in flat_raw.iter().enumerate().take(n_inter_eval) {
            let row = &out_nt[r * stride..(r + 1) * stride];
            let s = neumaier_sum(row)?;
            max_eff = max_eff.max((s - raw_p).abs());
            for i in 0..p_dim {
                for j in (i + 1)..p_dim {
                    max_sym = max_sym.max((row[i * p_dim + j] - row[j * p_dim + i]).abs());
                }
            }
        }
        entries.push(S6ShapEntry {
            case_id: "interactions-p32".to_string(),
            n_features: p_dim,
            num_trees: flat_model.num_trees(),
            max_depth: flat_model.ensemble().max_depth(),
            num_outputs: 1,
            n_eval_rows: n_inter_eval,
            time_1t_ms: t1,
            time_nt_ms: tnt,
            us_per_row_nt: safe_ratio(tnt * 1_000.0, n_inter_eval as f64),
            scaling_speedup: safe_ratio(t1, tnt),
            max_efficiency_err: max_eff,
            max_symmetry_err: Some(max_sym),
            max_cross_alg_diff: None,
            zero_ulp_1t_vs_nt: assert_f64_slice_bit_exact(
                "complex_bench::s6_inter",
                &out_1t,
                &out_nt,
            )
            .is_ok(),
            shap_checksum: checksum_f64_bits(&out_nt),
        });
    }

    // 5. Deep `d = 72` dynamic-quadrature Linear TreeSHAP.
    {
        let deep_ens = build_deep_shap_ensemble(p_dim, deep_trees, 72, seed ^ 0x5600_0072)?;
        let exp_deep = TreeShapExplainer::from_ensemble(&deep_ens)?;
        let deep_rows = n_eval.min(128);
        let deep_view = RowMajorView::try_new(&x_ev[..deep_rows * p_dim], deep_rows, p_dim)?;
        let deep_block = RowBlockView::from(deep_view);
        let mut deep_raw = vec![0.0_f64; deep_rows];
        deep_ens.predict_row_major_f32_seq_into(deep_view, false, &mut deep_raw)?;

        let deep_len = deep_rows * (p_dim + 1);
        let mut d_1t = vec![0.0_f64; deep_len];
        let mut d_nt = vec![0.0_f64; deep_len];
        let mut ws1 = exp_deep.allocate_workspace(1)?;
        let mut wsnt = exp_deep.allocate_workspace(nt)?;
        let t1 = time_median_ms(warmups, repeats, || {
            exp_deep.explain_block_with_workspace_into(deep_block, &mut d_1t, &mut ws1, pool_1t)?;
            black_box(&d_1t);
            Ok(())
        })?;
        let tnt = time_median_ms(warmups, repeats, || {
            exp_deep
                .explain_block_with_workspace_into(deep_block, &mut d_nt, &mut wsnt, pool_nt)?;
            black_box(&d_nt);
            Ok(())
        })?;
        entries.push(S6ShapEntry {
            case_id: "deep-linear-d72".to_string(),
            n_features: p_dim,
            num_trees: deep_ens.num_trees(),
            max_depth: deep_ens.max_depth(),
            num_outputs: 1,
            n_eval_rows: deep_rows,
            time_1t_ms: t1,
            time_nt_ms: tnt,
            us_per_row_nt: safe_ratio(tnt * 1_000.0, deep_rows as f64),
            scaling_speedup: safe_ratio(t1, tnt),
            max_efficiency_err: compute_max_eff(&d_nt, &deep_raw, deep_rows, p_dim, 1)?,
            max_symmetry_err: None,
            max_cross_alg_diff: None,
            zero_ulp_1t_vs_nt: assert_f64_slice_bit_exact("complex_bench::s6_d72", &d_1t, &d_nt)
                .is_ok(),
            shap_checksum: checksum_f64_bits(&d_nt),
        });
    }

    // 6. Oblivious(6) VectorLeaf K=7 (Linear + PathDependent).
    {
        let k_out = ob_vl_k7.ensemble().num_outputs();
        let mut ob_raw = vec![0.0_f64; n_eval * k_out];
        ob_vl_k7.predict_raw_block_into(ev_block, &mut ob_raw, pool_nt)?;
        let ob_len = n_eval * k_out * (p_dim + 1);

        let exp_ob_lin = TreeShapExplainer::new(
            ob_vl_k7.ensemble(),
            TreeShapConfig {
                algorithm: TreeShapAlgorithm::Linear,
                cover_source: CoverSource::Auto,
                parallelism: ParallelismConfig::default(),
            },
        )?;
        let exp_ob_pd = TreeShapExplainer::new(
            ob_vl_k7.ensemble(),
            TreeShapConfig {
                algorithm: TreeShapAlgorithm::PathDependent,
                cover_source: CoverSource::Auto,
                parallelism: ParallelismConfig::default(),
            },
        )?;

        let mut ol_1t = vec![0.0_f64; ob_len];
        let mut ol_nt = vec![0.0_f64; ob_len];
        let mut wsl1 = exp_ob_lin.allocate_workspace(1)?;
        let mut wslnt = exp_ob_lin.allocate_workspace(nt)?;
        let ol_1t_ms = time_median_ms(warmups, repeats, || {
            exp_ob_lin
                .explain_block_with_workspace_into(ev_block, &mut ol_1t, &mut wsl1, pool_1t)?;
            black_box(&ol_1t);
            Ok(())
        })?;
        let ol_nt_ms = time_median_ms(warmups, repeats, || {
            exp_ob_lin
                .explain_block_with_workspace_into(ev_block, &mut ol_nt, &mut wslnt, pool_nt)?;
            black_box(&ol_nt);
            Ok(())
        })?;

        let mut op_1t = vec![0.0_f64; ob_len];
        let mut op_nt = vec![0.0_f64; ob_len];
        let mut wsp1 = exp_ob_pd.allocate_workspace(1)?;
        let mut wspnt = exp_ob_pd.allocate_workspace(nt)?;
        let op_1t_ms = time_median_ms(warmups, repeats, || {
            exp_ob_pd
                .explain_block_with_workspace_into(ev_block, &mut op_1t, &mut wsp1, pool_1t)?;
            black_box(&op_1t);
            Ok(())
        })?;
        let op_nt_ms = time_median_ms(warmups, repeats, || {
            exp_ob_pd
                .explain_block_with_workspace_into(ev_block, &mut op_nt, &mut wspnt, pool_nt)?;
            black_box(&op_nt);
            Ok(())
        })?;

        let diff = ol_nt
            .iter()
            .zip(op_nt.iter())
            .fold(0.0_f64, |acc, (&a, &b)| acc.max((a - b).abs()));

        entries.push(S6ShapEntry {
            case_id: "oblivious-vl-k7-linear".to_string(),
            n_features: p_dim,
            num_trees: ob_vl_k7.num_trees(),
            max_depth: ob_vl_k7.ensemble().max_depth(),
            num_outputs: k_out,
            n_eval_rows: n_eval,
            time_1t_ms: ol_1t_ms,
            time_nt_ms: ol_nt_ms,
            us_per_row_nt: safe_ratio(ol_nt_ms * 1_000.0, n_eval as f64),
            scaling_speedup: safe_ratio(ol_1t_ms, ol_nt_ms),
            max_efficiency_err: compute_max_eff(&ol_nt, &ob_raw, n_eval, p_dim, k_out)?,
            max_symmetry_err: None,
            max_cross_alg_diff: Some(diff),
            zero_ulp_1t_vs_nt: assert_f64_slice_bit_exact("complex_bench::s6_ol", &ol_1t, &ol_nt)
                .is_ok(),
            shap_checksum: checksum_f64_bits(&ol_nt),
        });
        entries.push(S6ShapEntry {
            case_id: "oblivious-vl-k7-pd".to_string(),
            n_features: p_dim,
            num_trees: ob_vl_k7.num_trees(),
            max_depth: ob_vl_k7.ensemble().max_depth(),
            num_outputs: k_out,
            n_eval_rows: n_eval,
            time_1t_ms: op_1t_ms,
            time_nt_ms: op_nt_ms,
            us_per_row_nt: safe_ratio(op_nt_ms * 1_000.0, n_eval as f64),
            scaling_speedup: safe_ratio(op_1t_ms, op_nt_ms),
            max_efficiency_err: compute_max_eff(&op_nt, &ob_raw, n_eval, p_dim, k_out)?,
            max_symmetry_err: None,
            max_cross_alg_diff: Some(diff),
            zero_ulp_1t_vs_nt: assert_f64_slice_bit_exact("complex_bench::s6_op", &op_1t, &op_nt)
                .is_ok(),
            shap_checksum: checksum_f64_bits(&op_nt),
        });
    }

    Ok(S6ShapComplexReport { entries })
}

// ============================================================================
// Scenario S7: End-to-End Composite Pipeline
// ============================================================================

fn run_s7_composite_pipeline(
    scale: ComplexScale,
    repeats: usize,
    seed: u64,
    pool_1t: &ThreadPool,
    pool_nt: &ThreadPool,
) -> arborsum::Result<S7CompositePipelineReport> {
    let (total_rows, n_cols, n_chunks, initial_trees, continue_trees, shap_rows) = match scale {
        ComplexScale::Smoke => (1_024usize, 16usize, 4usize, 6u32, 6u32, 32usize),
        ComplexScale::Standard => (40_000usize, 32usize, 8usize, 24u32, 24u32, 256usize),
        ComplexScale::Full => (120_000usize, 48usize, 12usize, 40u32, 40u32, 512usize),
    };
    let warmups = usize::from(scale != ComplexScale::Smoke);
    let nt = pool_nt.num_threads();

    let (mut x_all, sig_all) = gen_dense_signal_f32(total_rows, n_cols, 0.06, seed ^ 0x5700_0001);
    let n_cat = (n_cols / 4).max(1);
    let n_num = n_cols - n_cat;
    let mut kinds = vec![FeatureKind::Numerical; n_num];
    kinds.resize(n_cols, FeatureKind::Categorical { cardinality: 16 });
    // Populate categorical tail columns with integer category codes.
    let mut rng_c = Xoshiro256PlusPlus::from_seed(seed ^ 0x5700_0002);
    for r in 0..total_rows {
        for c in n_num..n_cols {
            let v = (rng_c.next_u64() % 16) as f32;
            x_all[r * n_cols + c] = v;
        }
    }
    let y_all: Vec<f32> = sig_all.iter().map(|&v| v as f32).collect();

    // Stage 1: StreamingRowBlockBuilder (Pass 1) -> StreamingQuantizer (Pass 2) across `n_chunks`.
    let chunk_rows = total_rows / n_chunks;
    let mut qds_mappers_opt = None;
    let streaming_quantize_ms = time_median_ms(warmups, repeats, || {
        let mut builder = StreamingRowBlockBuilder::try_new(
            kinds.clone(),
            BinningConfig::default().with_efb(true),
            DeterminismConfig::default(),
        )?;
        for ch in 0..n_chunks {
            let start = ch * chunk_rows;
            let end = if ch + 1 == n_chunks {
                total_rows
            } else {
                start + chunk_rows
            };
            let view =
                RowMajorView::try_new(&x_all[start * n_cols..end * n_cols], end - start, n_cols)?;
            builder.push_pass1(RowBlockView::from(view), pool_nt)?;
        }
        let mut quantizer = builder.finish_pass1(pool_nt)?;
        for ch in 0..n_chunks {
            let start = ch * chunk_rows;
            let end = if ch + 1 == n_chunks {
                total_rows
            } else {
                start + chunk_rows
            };
            let view =
                RowMajorView::try_new(&x_all[start * n_cols..end * n_cols], end - start, n_cols)?;
            quantizer.push_pass2(RowBlockView::from(view), pool_nt)?;
        }
        let pair = quantizer.finish()?;
        black_box(pair.0.memory_bytes());
        qds_mappers_opt = Some(pair);
        Ok(())
    })?;
    let (qds, mappers) = qds_mappers_opt.ok_or_else(|| ArborError::InvalidData {
        context: "complex_bench::s7",
        reason: "missing streamed QuantizedDataset".to_string(),
    })?;

    // Stage 2: Zero-copy row-subset training (`with_train_rows`, 80% of rows).
    let train_subset_rows = (total_rows * 4) / 5;
    let holdout_rows = total_rows - train_subset_rows;
    let train_rows: Vec<u32> = (0..train_subset_rows as u32).collect();
    let y_sub = &y_all[..train_subset_rows];
    let opts = FitOptions::new().with_train_rows(&train_rows);

    let base_cfg = BoostingConfig::l2()
        .with_leaf_wise(31, Some(6))
        .with_n_estimators(initial_trees)
        .with_learning_rate(0.1)
        .with_min_child_samples(10)
        .with_deterministic(true)
        .with_threads(nt)
        .with_seed(seed ^ 0x5700_0010);
    let booster = GbdtBooster::new(base_cfg.clone())?;

    let mut base_model_opt = None;
    let fit_subset_ms = time_median_ms(warmups, repeats, || {
        let m = booster.fit_quantized_with_pool(&qds, &mappers, y_sub, opts, pool_nt)?;
        black_box(m.num_trees());
        base_model_opt = Some(m);
        Ok(())
    })?;
    let base_model = base_model_opt.ok_or_else(|| ArborError::InvalidData {
        context: "complex_bench::s7",
        reason: "missing Stage-2 subset model".to_string(),
    })?;

    // Stage 3: `fit_continue_with_options` (+ 0-ULP verification vs one-shot).
    let mut cont_model_opt = None;
    let fit_continue_ms = time_median_ms(warmups, repeats, || {
        let m = booster.fit_continue_with_options(
            &base_model,
            &qds,
            &mappers,
            y_sub,
            continue_trees,
            opts,
        )?;
        black_box(m.num_trees());
        cont_model_opt = Some(m);
        Ok(())
    })?;
    let cont_model = cont_model_opt.ok_or_else(|| ArborError::InvalidData {
        context: "complex_bench::s7",
        reason: "missing Stage-3 continued model".to_string(),
    })?;

    let oneshot_model =
        GbdtBooster::new(base_cfg.with_n_estimators(initial_trees + continue_trees))?
            .fit_quantized_with_pool(&qds, &mappers, y_sub, opts, pool_nt)?;
    let zero_ulp_continue_vs_oneshot = cont_model.ensemble() == oneshot_model.ensemble();

    // Stage 4: `predict_block_with_range_into` (half & full tree ranges on holdout rows).
    let x_holdout = &x_all[train_subset_rows * n_cols..];
    let holdout_view = RowMajorView::try_new(x_holdout, holdout_rows, n_cols)?;
    let holdout_block = RowBlockView::from(holdout_view);
    let half_t = initial_trees as usize;
    let full_t = cont_model.num_trees();

    let mut p_half_seq = vec![0.0_f64; holdout_rows];
    let mut p_half_par = vec![0.0_f64; holdout_rows];
    let mut p_full_seq = vec![0.0_f64; holdout_rows];
    let mut p_full_par = vec![0.0_f64; holdout_rows];

    cont_model.predict_block_with_range_seq_into(
        holdout_block,
        0..half_t,
        true,
        &mut p_half_seq,
    )?;
    cont_model.predict_block_with_range_seq_into(
        holdout_block,
        0..full_t,
        true,
        &mut p_full_seq,
    )?;

    let predict_range_ms = time_median_ms(warmups, repeats, || {
        cont_model.predict_block_with_range_into(
            holdout_block,
            0..half_t,
            true,
            &mut p_half_par,
            pool_nt,
        )?;
        cont_model.predict_block_with_range_into(
            holdout_block,
            0..full_t,
            true,
            &mut p_full_par,
            pool_nt,
        )?;
        black_box(&p_full_par);
        Ok(())
    })?;
    let range_exact =
        assert_f64_slice_bit_exact("complex_bench::s7_half", &p_half_seq, &p_half_par).is_ok()
            && assert_f64_slice_bit_exact("complex_bench::s7_full", &p_full_seq, &p_full_par)
                .is_ok();

    // Stage 5: TreeSHAP on holdout slice.
    let s_rows = shap_rows.min(holdout_rows);
    let shap_view = RowMajorView::try_new(&x_holdout[..s_rows * n_cols], s_rows, n_cols)?;
    let shap_block = RowBlockView::from(shap_view);
    let explainer = TreeShapExplainer::from_ensemble(cont_model.ensemble())?;
    let mut ws1 = explainer.allocate_workspace(1)?;
    let mut wsnt = explainer.allocate_workspace(nt)?;
    let stride = n_cols + 1;
    let mut shap_1t = vec![0.0_f64; s_rows * stride];
    let mut shap_nt = vec![0.0_f64; s_rows * stride];

    explainer.explain_block_with_workspace_into(shap_block, &mut shap_1t, &mut ws1, pool_1t)?;
    let shap_ms = time_median_ms(warmups, repeats, || {
        explainer.explain_block_with_workspace_into(
            shap_block,
            &mut shap_nt,
            &mut wsnt,
            pool_nt,
        )?;
        black_box(&shap_nt);
        Ok(())
    })?;
    let shap_exact =
        assert_f64_slice_bit_exact("complex_bench::s7_shap", &shap_1t, &shap_nt).is_ok();

    let mut raw_holdout = vec![0.0_f64; s_rows];
    cont_model.predict_raw_row_major_f32_seq_into(shap_view, &mut raw_holdout)?;
    let mut max_shap_efficiency_err = 0.0_f64;
    for (r, &rp) in raw_holdout.iter().enumerate() {
        let sum_phi = neumaier_sum(&shap_nt[r * stride..(r + 1) * stride])?;
        max_shap_efficiency_err = max_shap_efficiency_err.max((sum_phi - rp).abs());
    }

    let total_pipeline_ms =
        streaming_quantize_ms + fit_subset_ms + fit_continue_ms + predict_range_ms + shap_ms;

    Ok(S7CompositePipelineReport {
        total_rows,
        train_subset_rows,
        holdout_rows,
        n_cols,
        n_chunks,
        initial_trees,
        continue_trees,
        streaming_quantize_ms,
        fit_subset_ms,
        fit_continue_ms,
        predict_range_ms,
        shap_ms,
        total_pipeline_ms,
        zero_ulp_continue_vs_oneshot,
        zero_ulp_range_and_shap_1t_vs_nt: range_exact && shap_exact,
        max_shap_efficiency_err,
        pred_checksum: checksum_f64_bits(&p_full_par),
        shap_checksum: checksum_f64_bits(&shap_nt),
    })
}

// ============================================================================
// Scenario S8: Cross-ISA / Deterministic Consistency Hook
// ============================================================================

/// Compares S8 canary digests from the current run against a baseline report's S8 section.
#[must_use]
pub fn compare_s8_digests(
    current: &[S8CanaryDigest],
    baseline: &S8CrossIsaReport,
) -> S8BaselineComparison {
    let base_map: BTreeMap<&str, &str> = baseline
        .canaries
        .iter()
        .map(|c| (c.canary_id.as_str(), c.digest_hex.as_str()))
        .collect();
    let mut compared = 0usize;
    let mut exact = 0usize;
    let mut mismatched = Vec::new();
    for c in current {
        if let Some(&base_hex) = base_map.get(c.canary_id.as_str()) {
            compared += 1;
            if base_hex == c.digest_hex {
                exact += 1;
            } else {
                mismatched.push(c.canary_id.clone());
            }
        }
    }
    S8BaselineComparison {
        baseline_backend: baseline.isa.active_kernel_backend.clone(),
        baseline_runtime_features: baseline.isa.runtime_features.clone(),
        compared_canaries: compared,
        exact_matches: exact,
        mismatched_canaries: mismatched,
    }
}

fn load_baseline_s8(path: &Path) -> arborsum::Result<S8CrossIsaReport> {
    let text = std::fs::read_to_string(path).map_err(|e| ArborError::Io {
        context: "complex_bench::compare_isa_json",
        message: format!("failed to read '{}': {e}", path.display()),
    })?;
    let report: ComplexBenchReport = serde_json::from_str(&text).map_err(|e| ArborError::Io {
        context: "complex_bench::compare_isa_json",
        message: format!("failed to parse baseline JSON '{}': {e}", path.display()),
    })?;
    report.s8_cross_isa.ok_or_else(|| ArborError::InvalidData {
        context: "complex_bench::compare_isa_json",
        reason: "baseline JSON report does not contain an s8_cross_isa section".to_string(),
    })
}

fn run_s8_cross_isa(
    seed: u64,
    isa: &IsaTelemetry,
    compare_isa_json: Option<&Path>,
    pool_1t: &ThreadPool,
    pool_nt: &ThreadPool,
) -> arborsum::Result<S8CrossIsaReport> {
    // Fixed deterministic dimensions independent of scale so smoke/standard/full S8 digests
    // are directly comparable across commits and across forced-AVX2 vs AVX-512 runs!
    const N_ROWS: usize = 768;
    const N_COLS: usize = 20;
    const N_EVAL: usize = 128;
    const N_EST: u32 = 12;
    let nt = pool_nt.num_threads();

    let mut canaries = Vec::with_capacity(5);

    // Canary 1: `scan_unconstrained_numerical_split` (`Scalar` vs `Auto` at k_fin=64 & k_fin=255).
    {
        let mut rng = Xoshiro256PlusPlus::from_seed(seed ^ 0x5800_0001);
        let mut digest_vals = Vec::new();
        let mut exact = true;
        for &k_fin in &[64usize, 255usize] {
            let mut bins = vec![HistBin::default(); k_fin];
            let mut counts = vec![0u32; k_fin];
            let mut sum_g = 0.0_f64;
            let mut sum_h = 0.0_f64;
            let mut total_cnt = 0u32;
            for (b, cnt_slot) in bins.iter_mut().zip(counts.iter_mut()) {
                let g = (rng.next_f64() - 0.5) * 40.0;
                let h = rng.next_f64() * 12.0 + 0.5;
                let c = (rng.next_u64() % 20 + 1) as u32;
                *b = HistBin {
                    sum_grad: g,
                    sum_hess: h,
                };
                *cnt_slot = c;
                sum_g += g;
                sum_h += h;
                total_cnt += c;
            }
            let parent_sum = HistBin {
                sum_grad: sum_g,
                sum_hess: sum_h,
            };
            let parent_gain = (sum_g * sum_g) / (sum_h + 1.0);
            let s_res = scan_unconstrained_numerical_split(
                &bins,
                &counts,
                k_fin,
                parent_sum,
                total_cnt,
                parent_gain,
                0.0,
                2,
                1.0,
                1.0,
                KernelBackend::Scalar,
            )?;
            let f_res = scan_unconstrained_numerical_split(
                &bins,
                &counts,
                k_fin,
                parent_sum,
                total_cnt,
                parent_gain,
                0.0,
                2,
                1.0,
                1.0,
                KernelBackend::Auto,
            )?;
            match (s_res, f_res) {
                (Some(a), Some(b)) => {
                    if a.threshold_bin != b.threshold_bin
                        || a.left_count != b.left_count
                        || a.gain.to_bits() != b.gain.to_bits()
                    {
                        exact = false;
                    }
                    digest_vals.push(f64::from(b.threshold_bin));
                    digest_vals.push(f64::from(b.left_count));
                    digest_vals.push(b.gain);
                }
                (None, None) => {
                    digest_vals.push(-1.0);
                }
                _ => {
                    exact = false;
                }
            }
        }
        canaries.push(S8CanaryDigest {
            canary_id: "split-scan-k64-k255".to_string(),
            digest_hex: checksum_f64_bits(&digest_vals),
            zero_ulp_internal_exact: exact,
            detail: "scan_unconstrained_numerical_split Scalar == Auto (k_fin=64, 255)".to_string(),
        });
    }

    let (x_tr, sig_tr) = gen_dense_signal_f32(N_ROWS, N_COLS, 0.12, seed ^ 0x5800_0002);
    let (x_ev, _) = gen_dense_signal_f32(N_EVAL, N_COLS, 0.12, seed ^ 0x5800_0003);
    let y_reg: Vec<f32> = sig_tr.iter().map(|&v| v as f32).collect();
    let y_mc7: Vec<f32> = sig_tr
        .iter()
        .enumerate()
        .map(|(i, &s)| {
            if i < 7 {
                i as f32
            } else {
                ((((s + 5.0) / 10.0).clamp(0.0, 0.999_999) * 7.0).floor() as u32).min(6) as f32
            }
        })
        .collect();
    let rm_tr = RowMajorView::try_new(&x_tr, N_ROWS, N_COLS)?;
    let rm_ev = RowMajorView::try_new(&x_ev, N_EVAL, N_COLS)?;

    // Canary 2: Deterministic GBDT LeafWise + Oblivious VL K=7 (`1T == NT`).
    let m_lw_1 = GbdtBooster::new(
        BoostingConfig::l2()
            .with_leaf_wise(31, Some(6))
            .with_n_estimators(N_EST)
            .with_learning_rate(0.1)
            .with_min_child_samples(6)
            .with_deterministic(true)
            .with_threads(1)
            .with_seed(seed ^ 0x5810),
    )?
    .fit_row_major_f32(rm_tr, &y_reg)?;
    let m_lw_nt = GbdtBooster::new(
        BoostingConfig::l2()
            .with_leaf_wise(31, Some(6))
            .with_n_estimators(N_EST)
            .with_learning_rate(0.1)
            .with_min_child_samples(6)
            .with_deterministic(true)
            .with_threads(nt)
            .with_seed(seed ^ 0x5810),
    )?
    .fit_row_major_f32(rm_tr, &y_reg)?;

    let m_ob_1 = GbdtBooster::new(
        BoostingConfig::multiclass(7)
            .with_oblivious(6)
            .with_multi_output_strategy(MultiOutputStrategy::VectorLeaf)
            .with_n_estimators(N_EST)
            .with_learning_rate(0.1)
            .with_min_child_samples(6)
            .with_deterministic(true)
            .with_threads(1)
            .with_seed(seed ^ 0x5811),
    )?
    .fit_row_major_f32(rm_tr, &y_mc7)?;
    let m_ob_nt = GbdtBooster::new(
        BoostingConfig::multiclass(7)
            .with_oblivious(6)
            .with_multi_output_strategy(MultiOutputStrategy::VectorLeaf)
            .with_n_estimators(N_EST)
            .with_learning_rate(0.1)
            .with_min_child_samples(6)
            .with_deterministic(true)
            .with_threads(nt)
            .with_seed(seed ^ 0x5811),
    )?
    .fit_row_major_f32(rm_tr, &y_mc7)?;

    let mut p_lw_1 = vec![0.0_f64; N_EVAL];
    let mut p_lw_nt = vec![0.0_f64; N_EVAL];
    let mut p_ob_1 = vec![0.0_f64; N_EVAL * 7];
    let mut p_ob_nt = vec![0.0_f64; N_EVAL * 7];
    m_lw_1.predict_block_seq_into(RowBlockView::from(rm_ev), false, &mut p_lw_1)?;
    m_lw_nt.predict_block_into(RowBlockView::from(rm_ev), &mut p_lw_nt, pool_nt)?;
    m_ob_1.predict_block_seq_into(RowBlockView::from(rm_ev), false, &mut p_ob_1)?;
    m_ob_nt.predict_block_into(RowBlockView::from(rm_ev), &mut p_ob_nt, pool_nt)?;

    let mut gbdt_comb = p_lw_nt.clone();
    gbdt_comb.extend_from_slice(&p_ob_nt);
    canaries.push(S8CanaryDigest {
        canary_id: "gbdt-lw-and-oblivious-vl-k7".to_string(),
        digest_hex: checksum_f64_bits(&gbdt_comb),
        zero_ulp_internal_exact: m_lw_1.ensemble() == m_lw_nt.ensemble()
            && m_ob_1.ensemble() == m_ob_nt.ensemble()
            && assert_f64_slice_bit_exact("complex_bench::s8_lw", &p_lw_1, &p_lw_nt).is_ok()
            && assert_f64_slice_bit_exact("complex_bench::s8_ob", &p_ob_1, &p_ob_nt).is_ok(),
        detail: "LeafWise L2 + Oblivious(6) VectorLeaf K=7 (1T == NT, det=true)".to_string(),
    });

    // Canary 3: Inference seq vs 1T vs NT across RowMajor & ColMajor.
    {
        let cm_buf = transpose_to_col_major_strided(&x_ev, N_EVAL, N_COLS, N_EVAL);
        let cm_ev = ColMajorView::try_new(&cm_buf, N_EVAL, N_COLS)?;
        let mut p_cm_nt = vec![0.0_f64; N_EVAL];
        let mut p_ob_cm = vec![0.0_f64; N_EVAL * 7];
        m_lw_nt.predict_block_into(RowBlockView::from(cm_ev), &mut p_cm_nt, pool_nt)?;
        m_ob_nt.predict_block_into(RowBlockView::from(cm_ev), &mut p_ob_cm, pool_nt)?;
        let exact = assert_f64_slice_bit_exact("complex_bench::s8_inf1", &p_lw_nt, &p_cm_nt)
            .is_ok()
            && assert_f64_slice_bit_exact("complex_bench::s8_inf2", &p_ob_nt, &p_ob_cm).is_ok();
        let mut inf_comb = p_cm_nt;
        inf_comb.extend_from_slice(&p_ob_cm);
        canaries.push(S8CanaryDigest {
            canary_id: "inference-rm-cm-seq-par".to_string(),
            digest_hex: checksum_f64_bits(&inf_comb),
            zero_ulp_internal_exact: exact,
            detail: "FlatTree + Oblivious VL RowMajor == ColMajor, seq == NT".to_string(),
        });
    }

    // Canary 4: TreeSHAP Linear + PathDependent (`1T == NT`).
    {
        let exp_lin = TreeShapExplainer::from_ensemble(m_ob_nt.ensemble())?;
        let mut s1 = vec![0.0_f64; N_EVAL * 7 * (N_COLS + 1)];
        let mut snt = vec![0.0_f64; N_EVAL * 7 * (N_COLS + 1)];
        let mut ws1 = exp_lin.allocate_workspace(1)?;
        let mut wsnt = exp_lin.allocate_workspace(nt)?;
        exp_lin.explain_block_with_workspace_into(
            RowBlockView::from(rm_ev),
            &mut s1,
            &mut ws1,
            pool_1t,
        )?;
        exp_lin.explain_block_with_workspace_into(
            RowBlockView::from(rm_ev),
            &mut snt,
            &mut wsnt,
            pool_nt,
        )?;
        canaries.push(S8CanaryDigest {
            canary_id: "treeshap-oblivious-vl-k7".to_string(),
            digest_hex: checksum_f64_bits(&snt),
            zero_ulp_internal_exact: assert_f64_slice_bit_exact(
                "complex_bench::s8_shap",
                &s1,
                &snt,
            )
            .is_ok(),
            detail: "Linear TreeSHAP on Oblivious(6) VectorLeaf K=7 (1T == NT)".to_string(),
        });
    }

    // Canary 5: Transcendental objectives (Poisson + Gamma + NormalNLL) `1T == NT`.
    {
        let y_pos: Vec<f32> = sig_tr
            .iter()
            .map(|&s| (0.25 * s).clamp(-2.0, 2.0).exp().max(0.1) as f32)
            .collect();
        let mut all_p = Vec::new();
        let mut exact = true;
        for (cfg_base, y_target) in [
            (BoostingConfig::poisson(0.7), &y_pos),
            (BoostingConfig::gamma(), &y_pos),
            (
                BoostingConfig::normal_nll()
                    .with_multi_output_strategy(MultiOutputStrategy::VectorLeaf),
                &y_reg,
            ),
        ] {
            let c = cfg_base
                .with_leaf_wise(15, Some(5))
                .with_n_estimators(8)
                .with_learning_rate(0.1)
                .with_min_child_samples(6)
                .with_deterministic(true)
                .with_seed(seed ^ 0x5820);
            let m1 =
                GbdtBooster::new(c.clone().with_threads(1))?.fit_row_major_f32(rm_tr, y_target)?;
            let mnt = GbdtBooster::new(c.with_threads(nt))?.fit_row_major_f32(rm_tr, y_target)?;
            let k_out = mnt.ensemble().num_outputs();
            let mut p1 = vec![0.0_f64; N_EVAL * k_out];
            let mut pnt = vec![0.0_f64; N_EVAL * k_out];
            m1.predict_block_seq_into(RowBlockView::from(rm_ev), false, &mut p1)?;
            mnt.predict_block_into(RowBlockView::from(rm_ev), &mut pnt, pool_nt)?;
            if assert_f64_slice_bit_exact("complex_bench::s8_obj", &p1, &pnt).is_err() {
                exact = false;
            }
            all_p.extend_from_slice(&pnt);
        }
        canaries.push(S8CanaryDigest {
            canary_id: "transcendental-poisson-gamma-nll".to_string(),
            digest_hex: checksum_f64_bits(&all_p),
            zero_ulp_internal_exact: exact,
            detail: "Poisson + Gamma + NormalNLL end-to-end (1T == NT, det=true)".to_string(),
        });
    }

    let all_internal_zero_ulp = canaries.iter().all(|c| c.zero_ulp_internal_exact);
    let baseline_comparison = match compare_isa_json {
        Some(path) => {
            let base = load_baseline_s8(path)?;
            Some(compare_s8_digests(&canaries, &base))
        }
        None => None,
    };

    Ok(S8CrossIsaReport {
        isa: isa.clone(),
        canaries,
        all_internal_zero_ulp,
        baseline_comparison,
    })
}

// ============================================================================
// Scenario S9: Cached-Pool Reuse, Crossovers & Outer-Rayon K-Fold (#26)
// ============================================================================

fn run_s9_parallel_reuse(
    scale: ComplexScale,
    repeats: usize,
    seed: u64,
    effective_threads: usize,
) -> arborsum::Result<S9ParallelReuseReport> {
    let (n_train, n_cols, n_est, batch_sizes, pred_warm_iters, shap_warm_iters) = match scale {
        ComplexScale::Smoke => (
            192usize,
            12usize,
            8u32,
            [32usize, 64, 128, 256],
            2usize,
            1usize,
        ),
        ComplexScale::Standard => (
            4_096usize,
            32usize,
            32u32,
            [100usize, 500, 2_000, 10_000],
            5usize,
            3usize,
        ),
        ComplexScale::Full => (
            8_192usize,
            32usize,
            48u32,
            [100usize, 500, 2_000, 10_000],
            7usize,
            3usize,
        ),
    };

    let (x_tr, sig_tr) = gen_dense_signal_f32(n_train, n_cols, 0.05, seed ^ 0x5901);
    let y_tr: Vec<f32> = sig_tr.iter().map(|&v| v as f32).collect();
    let rm_tr = RowMajorView::try_new(&x_tr, n_train, n_cols)?;

    let cfg_model = BoostingConfig::l2()
        .with_leaf_wise(31, Some(6))
        .with_n_estimators(n_est)
        .with_learning_rate(0.1)
        .with_min_child_samples(8)
        .with_reg_lambda(1.0)
        .with_deterministic(true)
        .with_threads(effective_threads)
        .with_seed(seed ^ 0x5902);
    let model = GbdtBooster::new(cfg_model)?.fit_row_major_f32(rm_tr, &y_tr)?;

    let explainer = TreeShapExplainer::new(
        model.ensemble(),
        TreeShapConfig::default()
            .with_algorithm(TreeShapAlgorithm::Linear)
            .with_threads(effective_threads),
    )?;

    let max_b = batch_sizes[batch_sizes.len() - 1];
    let (x_eval, _) = gen_dense_signal_f32(max_b, n_cols, 0.05, seed ^ 0x5903);

    let mut reuse_sweep = Vec::with_capacity(batch_sizes.len());
    for &b in &batch_sizes {
        let rm_b = RowMajorView::try_new(&x_eval[..b * n_cols], b, n_cols)?;
        let view_b = RowBlockView::from(rm_b);

        // 1. Convenience `predict_block` cold vs warmed cached-pool latency + crossover.
        let predict_would_parallelize = model
            .ensemble()
            .would_parallelize_predict(b, 0..model.num_trees());

        let mut pred_seq = vec![0.0_f64; b];
        model.predict_block_seq_into(view_b, false, &mut pred_seq)?;

        let mut cold_pred_samples = Vec::with_capacity(repeats);
        let mut last_pred = Vec::new();
        for _ in 0..repeats {
            ThreadPool::clear_cache();
            let t0 = Instant::now();
            last_pred = model.predict_block(view_b)?;
            cold_pred_samples.push(t0.elapsed().as_secs_f64() * 1_000.0);
            black_box(&last_pred);
        }
        let predict_cold_ms = median_f64(&mut cold_pred_samples)?;
        let predict_zero_ulp_vs_seq =
            assert_f64_slice_bit_exact("complex_bench::s9_pred", &pred_seq, &last_pred).is_ok();

        // Warm pool (already populated by the final cold iteration above; do 1 explicit warmup).
        let _ = black_box(model.predict_block(view_b)?);
        let mut warm_pred_samples = Vec::with_capacity(repeats);
        for _ in 0..repeats {
            let t0 = Instant::now();
            for _ in 0..pred_warm_iters {
                let p = model.predict_block(view_b)?;
                black_box(&p);
            }
            warm_pred_samples
                .push((t0.elapsed().as_secs_f64() * 1_000.0) / (pred_warm_iters as f64));
        }
        let predict_warm_ms = median_f64(&mut warm_pred_samples)?;

        // 2. Convenience `explain_block` cold vs warmed cached-pool latency + crossover.
        let explain_would_parallelize = explainer.would_parallelize(b);
        let mut shap_seq = vec![0.0_f64; b * (n_cols + 1)];
        explainer.explain_block_seq_into(view_b, &mut shap_seq)?;

        let mut cold_shap_samples = Vec::with_capacity(repeats);
        let mut last_shap = Vec::new();
        for _ in 0..repeats {
            ThreadPool::clear_cache();
            let t0 = Instant::now();
            last_shap = explainer.explain_block(view_b)?;
            cold_shap_samples.push(t0.elapsed().as_secs_f64() * 1_000.0);
            black_box(&last_shap);
        }
        let explain_cold_ms = median_f64(&mut cold_shap_samples)?;
        let explain_zero_ulp_vs_seq =
            assert_f64_slice_bit_exact("complex_bench::s9_shap", &shap_seq, &last_shap).is_ok();

        let _ = black_box(explainer.explain_block(view_b)?);
        let mut warm_shap_samples = Vec::with_capacity(repeats);
        for _ in 0..repeats {
            let t0 = Instant::now();
            for _ in 0..shap_warm_iters {
                let s = explainer.explain_block(view_b)?;
                black_box(&s);
            }
            warm_shap_samples
                .push((t0.elapsed().as_secs_f64() * 1_000.0) / (shap_warm_iters as f64));
        }
        let explain_warm_ms = median_f64(&mut warm_shap_samples)?;

        reuse_sweep.push(S9ReuseEntry {
            batch_size: b,
            predict_would_parallelize,
            predict_cold_ms,
            predict_warm_ms,
            predict_cold_vs_warm_ratio: safe_ratio(predict_cold_ms, predict_warm_ms),
            predict_zero_ulp_vs_seq,
            explain_would_parallelize,
            explain_cold_ms,
            explain_warm_ms,
            explain_cold_vs_warm_ratio: safe_ratio(explain_cold_ms, explain_warm_ms),
            explain_zero_ulp_vs_seq,
        });
    }

    #[cfg(feature = "rayon")]
    let rayon_kfold = Some(run_s9_rayon_kfold(scale, repeats, seed)?);
    #[cfg(not(feature = "rayon"))]
    let rayon_kfold = None;

    Ok(S9ParallelReuseReport {
        n_cols,
        num_trees: model.num_trees(),
        threads: effective_threads,
        rayon_feature_enabled: cfg!(feature = "rayon"),
        reuse_sweep,
        rayon_kfold,
    })
}

#[cfg(feature = "rayon")]
fn run_s9_rayon_kfold(
    scale: ComplexScale,
    repeats: usize,
    seed: u64,
) -> arborsum::Result<S9RayonKFoldReport> {
    let (k_folds, n_rows, n_cols, n_est, shap_rows_per_fold) = match scale {
        ComplexScale::Smoke => (4usize, 256usize, 12usize, 6u32, 16usize),
        ComplexScale::Standard => (8usize, 4_096usize, 24usize, 16u32, 64usize),
        ComplexScale::Full => (8usize, 8_192usize, 24usize, 24u32, 128usize),
    };

    let (x_all, sig_all) = gen_dense_signal_f32(n_rows, n_cols, 0.05, seed ^ 0x5910);
    let y_all: Vec<f32> = sig_all.iter().map(|&v| v as f32).collect();

    struct FoldData {
        x_tr: Vec<f32>,
        y_tr: Vec<f32>,
        n_tr: usize,
        x_val: Vec<f32>,
        n_val: usize,
        fold_seed: u64,
    }

    let fold_size = n_rows / k_folds;
    let mut folds = Vec::with_capacity(k_folds);
    for f in 0..k_folds {
        let val_start = f * fold_size;
        let val_end = if f + 1 == k_folds {
            n_rows
        } else {
            val_start + fold_size
        };
        let n_val = val_end - val_start;
        let n_tr = n_rows - n_val;
        let mut x_tr = Vec::with_capacity(n_tr * n_cols);
        let mut y_tr = Vec::with_capacity(n_tr);
        let mut x_val = Vec::with_capacity(n_val * n_cols);
        for r in 0..n_rows {
            let row = &x_all[r * n_cols..(r + 1) * n_cols];
            if r >= val_start && r < val_end {
                x_val.extend_from_slice(row);
            } else {
                x_tr.extend_from_slice(row);
                y_tr.push(y_all[r]);
            }
        }
        folds.push(FoldData {
            x_tr,
            y_tr,
            n_tr,
            x_val,
            n_val,
            fold_seed: seed ^ (0x5920_u64.wrapping_add((f as u64) * 131)),
        });
    }

    let run_one_fold =
        |fd: &FoldData, threads: Option<usize>| -> arborsum::Result<(Vec<f64>, Vec<f64>)> {
            let rm_tr = RowMajorView::try_new(&fd.x_tr, fd.n_tr, n_cols)?;
            let rm_val = RowMajorView::try_new(&fd.x_val, fd.n_val, n_cols)?;
            let n_shap = fd.n_val.min(shap_rows_per_fold);
            let rm_shap = RowMajorView::try_new(&fd.x_val[..n_shap * n_cols], n_shap, n_cols)?;

            let mut cfg = BoostingConfig::l2()
                .with_leaf_wise(31, Some(6))
                .with_n_estimators(n_est)
                .with_learning_rate(0.1)
                .with_min_child_samples(8)
                .with_reg_lambda(1.0)
                .with_deterministic(true)
                .with_seed(fd.fold_seed);
            cfg.parallelism.num_threads = threads;

            let model = GbdtBooster::new(cfg)?.fit_block(RowBlockView::from(rm_tr), &fd.y_tr)?;
            let preds = model.predict_block(RowBlockView::from(rm_val))?;

            let mut shap_cfg = TreeShapConfig::default().with_algorithm(TreeShapAlgorithm::Linear);
            shap_cfg.parallelism.num_threads = threads;
            let explainer = TreeShapExplainer::new(model.ensemble(), shap_cfg)?;
            let shaps = explainer.explain_block(RowBlockView::from(rm_shap))?;
            Ok((preds, shaps))
        };

    // Sequential 1T reference across all K folds.
    let mut seq_preds = Vec::new();
    let mut seq_shaps = Vec::new();
    let seq_1t_ms = time_median_ms(0, repeats, || {
        seq_preds.clear();
        seq_shaps.clear();
        for fd in &folds {
            let (p, s) = run_one_fold(fd, Some(1))?;
            seq_preds.extend_from_slice(&p);
            seq_shaps.extend_from_slice(&s);
        }
        black_box(&seq_preds);
        black_box(&seq_shaps);
        Ok(())
    })?;

    // Outer `rayon::par_iter` K-fold cross-fitting (`num_threads = None` tests auto-nesting!).
    let mut par_preds = Vec::new();
    let mut par_shaps = Vec::new();
    let rayon_par_ms = time_median_ms(1, repeats, || {
        let fold_results: arborsum::Result<Vec<(Vec<f64>, Vec<f64>)>> =
            folds.par_iter().map(|fd| run_one_fold(fd, None)).collect();
        let collected = fold_results?;
        par_preds.clear();
        par_shaps.clear();
        for (p, s) in collected {
            par_preds.extend_from_slice(&p);
            par_shaps.extend_from_slice(&s);
        }
        black_box(&par_preds);
        black_box(&par_shaps);
        Ok(())
    })?;

    let pred_exact =
        assert_f64_slice_bit_exact("complex_bench::s9_kfold_pred", &seq_preds, &par_preds).is_ok();
    let shap_exact =
        assert_f64_slice_bit_exact("complex_bench::s9_kfold_shap", &seq_shaps, &par_shaps).is_ok();

    Ok(S9RayonKFoldReport {
        k_folds,
        n_rows,
        n_cols,
        n_estimators: n_est,
        shap_rows_per_fold,
        seq_1t_ms,
        rayon_par_ms,
        wall_scaling: safe_ratio(seq_1t_ms, rayon_par_ms),
        zero_ulp_vs_seq_1t: pred_exact && shap_exact,
        pred_checksum: checksum_f64_bits(&par_preds),
        shap_checksum: checksum_f64_bits(&par_shaps),
    })
}

// ============================================================================
// Scenario S10: Extensible Multi-Channel Forests & L0 Primitives (#21 / #27)
// ============================================================================

/// Pure domain-neutral `C`-channel centered target relabeler emitting exact `num_channels = C`
/// channels (`C == dim`).
///
/// - `INVARIANT = true`: centers each channel by its global mean (enabling guarded sibling
///   histogram subtraction inside `MultiChannelCustomForestBuilder`).
/// - `INVARIANT = false`: centers each channel by the **current node's** mean (fail-closed
///   direct child histogram rebuild at every node).
struct S10CenteredChannelRelabeler<'a, const INVARIANT: bool> {
    targets: &'a [f64],
    dim: usize,
    global_means: Vec<f64>,
}

impl<'a, const INVARIANT: bool> S10CenteredChannelRelabeler<'a, INVARIANT> {
    fn new(targets: &'a [f64], n_rows: usize, dim: usize) -> Self {
        let mut global_means = vec![0.0_f64; dim];
        if n_rows > 0 {
            let inv_n = 1.0 / (n_rows as f64);
            for c in 0..dim {
                let mut acc = 0.0_f64;
                for r in 0..n_rows {
                    acc += targets[r * dim + c];
                }
                global_means[c] = acc * inv_n;
            }
        }
        Self {
            targets,
            dim,
            global_means,
        }
    }
}

impl<const INVARIANT: bool> MultiChannelNodeRelabeler<()>
    for S10CenteredChannelRelabeler<'_, INVARIANT>
{
    const IS_NODE_INVARIANT: bool = INVARIANT;

    type Scratch = Vec<f64>;
    type Error = Infallible;

    fn num_channels(&self, _ctx: &()) -> usize {
        self.dim
    }

    fn make_scratch(
        &self,
        _max_node_samples: usize,
        num_channels: usize,
    ) -> std::result::Result<Self::Scratch, Self::Error> {
        Ok(vec![0.0_f64; num_channels])
    }

    fn relabel_node(
        &self,
        node: &NodeSplitContext<'_>,
        _ctx: &(),
        out_channel_values: &mut [f64],
        scratch: &mut Self::Scratch,
    ) -> std::result::Result<bool, Self::Error> {
        let c_dim = self.dim;
        if node.structure_rows.is_empty() {
            return Ok(false);
        }
        if INVARIANT {
            for (i, &r_u32) in node.structure_rows.iter().enumerate() {
                let r = r_u32 as usize;
                let src = &self.targets[r * c_dim..(r + 1) * c_dim];
                let dst = &mut out_channel_values[i * c_dim..(i + 1) * c_dim];
                for ch in 0..c_dim {
                    dst[ch] = src[ch] - self.global_means[ch];
                }
            }
        } else {
            scratch[..c_dim].fill(0.0);
            for &r_u32 in node.structure_rows {
                let r = r_u32 as usize;
                let src = &self.targets[r * c_dim..(r + 1) * c_dim];
                for ch in 0..c_dim {
                    scratch[ch] += src[ch];
                }
            }
            let inv_n = 1.0 / (node.structure_rows.len() as f64);
            for m in &mut scratch[..c_dim] {
                *m *= inv_n;
            }
            for (i, &r_u32) in node.structure_rows.iter().enumerate() {
                let r = r_u32 as usize;
                let src = &self.targets[r * c_dim..(r + 1) * c_dim];
                let dst = &mut out_channel_values[i * c_dim..(i + 1) * c_dim];
                for ch in 0..c_dim {
                    dst[ch] = src[ch] - scratch[ch];
                }
            }
        }
        Ok(true)
    }
}

/// Pure domain-neutral `C`-channel unweighted variance-reduction split rule over
/// `MultiChannelFeatureHistogramView` (`sums[bin * C + c]` and `counts[bin]`).
#[derive(Clone, Copy, Debug)]
struct S10MultiChannelVarianceRule;

impl MultiChannelHistogramSplitRule<()> for S10MultiChannelVarianceRule {
    type Scratch = Vec<f64>;
    type Error = Infallible;

    fn make_scratch(
        &self,
        _max_bins: usize,
        num_channels: usize,
    ) -> std::result::Result<Self::Scratch, Self::Error> {
        Ok(vec![0.0_f64; num_channels * 2])
    }

    fn score_histogram(
        &self,
        node: &MultiChannelHistogramNodeContext<'_>,
        feature: &MultiChannelFeatureHistogramView<'_>,
        _ctx: &(),
        _cat_bitset_out: &mut [u64],
        scratch: &mut Self::Scratch,
    ) -> std::result::Result<Option<HistogramSplitChoice>, Self::Error> {
        if !matches!(feature.meta.kind, FeatureKind::Numerical) {
            return Ok(None);
        }
        let c = feature.num_channels;
        let k_fin = usize::from(feature.meta.num_non_missing_bins());
        if k_fin < 2 {
            return Ok(None);
        }
        let miss_bin = feature
            .meta
            .missing_bin
            .filter(|_| feature.meta.has_missing);
        let miss_cnt = miss_bin.map_or(0u32, |mb| feature.counts[usize::from(mb)]);
        let tot_cnt = node.sample_count;
        let min_leaf = node.min_samples_leaf;

        let (left_buf, miss_left_buf) = scratch.split_at_mut(c);
        left_buf.fill(0.0);

        let inv_n_tot = 1.0 / f64::from(tot_cnt);
        let mut parent_sq = 0.0_f64;
        for &sp in node.node_sums.iter().take(c) {
            parent_sq += sp * sp;
        }
        let parent_term = parent_sq * inv_n_tot;

        let eval_score = |l_sums: &[f64], l_cnt: u32, r_cnt: u32| -> Option<f64> {
            let inv_l = 1.0 / f64::from(l_cnt);
            let inv_r = 1.0 / f64::from(r_cnt);
            let mut sum_l_sq = 0.0_f64;
            let mut sum_r_sq = 0.0_f64;
            for ch in 0..c {
                let sl = l_sums[ch];
                let sr = node.node_sums[ch] - sl;
                sum_l_sq += sl * sl;
                sum_r_sq += sr * sr;
            }
            let gain = sum_l_sq * inv_l + sum_r_sq * inv_r - parent_term;
            if gain.is_finite() && gain > 1e-18 {
                Some(gain)
            } else {
                None
            }
        };

        let mut fin_l_cnt = 0u32;
        let mut best: Option<HistogramSplitChoice> = None;
        let consider =
            |best: &mut Option<HistogramSplitChoice>, tb: u16, dl: Option<bool>, score: f64| {
                let replace = match *best {
                    None => true,
                    Some(prev) => {
                        if score != prev.score {
                            score > prev.score
                        } else {
                            let prev_tb = match prev.kind {
                                HistogramSplitKind::Numerical { threshold_bin } => threshold_bin,
                                HistogramSplitKind::Categorical { .. } => u16::MAX,
                            };
                            if tb != prev_tb {
                                tb < prev_tb
                            } else {
                                dl.unwrap_or(false) && !prev.default_left.unwrap_or(false)
                            }
                        }
                    }
                };
                if replace {
                    *best = Some(HistogramSplitChoice {
                        kind: HistogramSplitKind::Numerical { threshold_bin: tb },
                        default_left: dl,
                        score,
                    });
                }
            };

        for b in 0..k_fin {
            let cnt_b = feature.counts[b];
            if cnt_b > 0 {
                let bs = feature.bin_sums(b);
                for ch in 0..c {
                    left_buf[ch] += bs[ch];
                }
                fin_l_cnt += cnt_b;
            }
            if b + 1 >= k_fin && miss_cnt == 0 {
                continue;
            }
            if miss_cnt == 0 {
                let r_cnt = tot_cnt.saturating_sub(fin_l_cnt);
                if fin_l_cnt >= min_leaf
                    && r_cnt >= min_leaf
                    && let Some(score) = eval_score(left_buf, fin_l_cnt, r_cnt)
                {
                    consider(&mut best, b as u16, None, score);
                }
            } else if let Some(mb) = miss_bin {
                let r_cnt_dr = tot_cnt.saturating_sub(fin_l_cnt);
                if fin_l_cnt >= min_leaf
                    && r_cnt_dr >= min_leaf
                    && let Some(score) = eval_score(left_buf, fin_l_cnt, r_cnt_dr)
                {
                    consider(&mut best, b as u16, Some(false), score);
                }
                let l_cnt_dl = fin_l_cnt + miss_cnt;
                let r_cnt_dl = tot_cnt.saturating_sub(l_cnt_dl);
                if b + 1 < k_fin && l_cnt_dl >= min_leaf && r_cnt_dl >= min_leaf {
                    let mb_sums = feature.bin_sums(usize::from(mb));
                    for ch in 0..c {
                        miss_left_buf[ch] = left_buf[ch] + mb_sums[ch];
                    }
                    if let Some(score) = eval_score(&miss_left_buf[..c], l_cnt_dl, r_cnt_dl) {
                        consider(&mut best, b as u16, Some(true), score);
                    }
                }
            }
        }
        Ok(best)
    }
}

fn map_mc_fit_err<RE: std::fmt::Display, LE: std::fmt::Display, EE: std::fmt::Display>(
    err: MultiChannelCustomFitError<RE, LE, EE>,
) -> ArborError {
    match err {
        MultiChannelCustomFitError::Arbor(core_err) => core_err,
        other => ArborError::InvalidData {
            context: "complex_bench::s10_multichannel",
            reason: format!("{other}"),
        },
    }
}

fn run_s10_extensible(
    scale: ComplexScale,
    repeats: usize,
    seed: u64,
    pool_1t: &ThreadPool,
    pool_nt: &ThreadPool,
) -> arborsum::Result<S10ExtensibleReport> {
    let (n_rows, n_cols, n_trees, max_depth, n_eval, l0_n_rows, l0_query_rows) = match scale {
        ComplexScale::Smoke => (256usize, 12usize, 4u32, 4u32, 64usize, 1_024usize, 512usize),
        ComplexScale::Standard => (
            8_000usize,
            32usize,
            32u32,
            8u32,
            2_000usize,
            65_536usize,
            32_768usize,
        ),
        ComplexScale::Full => (
            16_000usize,
            48usize,
            48u32,
            8u32,
            4_000usize,
            131_072usize,
            65_536usize,
        ),
    };

    // ------------------------------------------------------------------------
    // Part 1: Multi-Channel C in {2, 8} Vector-Leaf (`dim = C`) Custom Forests
    // ------------------------------------------------------------------------
    let (x_tr, sig_tr) = gen_dense_signal_f32(n_rows, n_cols, 0.08, seed ^ 0x5A01);
    let (x_ev, _) = gen_dense_signal_f32(n_eval, n_cols, 0.08, seed ^ 0x5A02);
    let rm_tr = RowMajorView::try_new(&x_tr, n_rows, n_cols)?;
    let rm_ev = RowMajorView::try_new(&x_ev, n_eval, n_cols)?;
    let kinds = vec![FeatureKind::Numerical; n_cols];
    let binning = BinningConfig::default();
    let det_cfg = DeterminismConfig::default().with_seed(seed ^ 0x5A03);
    let (qds, mappers) = QuantizedDataset::from_block(
        RowBlockView::from(rm_tr),
        &kinds,
        &binning,
        &det_cfg,
        pool_nt,
    )?;

    let make_targets = |dim: usize, t_seed: u64| -> Vec<f64> {
        let mut rng = Xoshiro256PlusPlus::from_seed(t_seed);
        let mut out = vec![0.0_f64; n_rows * dim];
        for r in 0..n_rows {
            let s = sig_tr[r];
            let f0 = f64::from(x_tr[r * n_cols]);
            let f1 = f64::from(x_tr[r * n_cols + 1]);
            let x0 = if f0.is_finite() { f0 } else { 0.0 };
            let x1 = if f1.is_finite() { f1 } else { 0.0 };
            for d in 0..dim {
                let phase = ((d + 1) as f64) * 0.45;
                let mix = if (d & 1) == 0 { x0 } else { -x1 };
                let noise = (rng.next_f64() - 0.5) * 0.25;
                out[r * dim + d] = phase * s + 0.3 * mix + noise;
            }
        }
        out
    };

    let mut multichannel_forests = Vec::with_capacity(3);
    let rule = S10MultiChannelVarianceRule;

    // Helper closure factory for (case_id, dim, node_invariant).
    for &(case_id, dim, node_invariant, c_seed) in &[
        ("mc-c2-dim2-inv", 2usize, true, seed ^ 0x5A11),
        ("mc-c8-dim8-inv", 8usize, true, seed ^ 0x5A12),
        ("mc-c8-dim8-node-dep", 8usize, false, seed ^ 0x5A13),
    ] {
        let targets = make_targets(dim, c_seed);
        let estimator = IdentityLeafMeanEstimator::with_dim(&targets, dim)?;
        let builder_1t = MultiChannelCustomForestBuilder::new(n_trees)
            .with_max_depth(Some(max_depth))
            .with_min_samples_leaf(4)
            .with_max_features(MaxFeatures::Sqrt)
            .with_channel_precision(GradHessPrecision::F64)
            .with_leaf_membership(false)
            .with_threads(1)
            .with_deterministic(true)
            .with_seed(c_seed);
        let builder_nt = builder_1t.with_threads(pool_nt.num_threads());

        let mut model_1t: Option<FittedMultiChannelCustomForest> = None;
        let mut model_nt: Option<FittedMultiChannelCustomForest> = None;

        let fit_1t_ms = if node_invariant {
            let rel = S10CenteredChannelRelabeler::<true>::new(&targets, n_rows, dim);
            time_median_ms(0, repeats, || {
                let m = builder_1t
                    .fit_quantized_with_pool(
                        &qds,
                        &mappers,
                        &rule,
                        &rel,
                        &estimator,
                        &(),
                        None,
                        None,
                        pool_1t,
                    )
                    .map_err(map_mc_fit_err)?;
                model_1t = Some(m);
                Ok(())
            })?
        } else {
            let rel = S10CenteredChannelRelabeler::<false>::new(&targets, n_rows, dim);
            time_median_ms(0, repeats, || {
                let m = builder_1t
                    .fit_quantized_with_pool(
                        &qds,
                        &mappers,
                        &rule,
                        &rel,
                        &estimator,
                        &(),
                        None,
                        None,
                        pool_1t,
                    )
                    .map_err(map_mc_fit_err)?;
                model_1t = Some(m);
                Ok(())
            })?
        };

        let fit_nt_ms = if node_invariant {
            let rel = S10CenteredChannelRelabeler::<true>::new(&targets, n_rows, dim);
            time_median_ms(1, repeats, || {
                let m = builder_nt
                    .fit_quantized_with_pool(
                        &qds,
                        &mappers,
                        &rule,
                        &rel,
                        &estimator,
                        &(),
                        None,
                        None,
                        pool_nt,
                    )
                    .map_err(map_mc_fit_err)?;
                model_nt = Some(m);
                Ok(())
            })?
        } else {
            let rel = S10CenteredChannelRelabeler::<false>::new(&targets, n_rows, dim);
            time_median_ms(1, repeats, || {
                let m = builder_nt
                    .fit_quantized_with_pool(
                        &qds,
                        &mappers,
                        &rule,
                        &rel,
                        &estimator,
                        &(),
                        None,
                        None,
                        pool_nt,
                    )
                    .map_err(map_mc_fit_err)?;
                model_nt = Some(m);
                Ok(())
            })?
        };

        let m1 = model_1t.ok_or_else(|| ArborError::InvalidData {
            context: "complex_bench::s10_multichannel",
            reason: "missing 1T model".to_string(),
        })?;
        let mnt = model_nt.ok_or_else(|| ArborError::InvalidData {
            context: "complex_bench::s10_multichannel",
            reason: "missing NT model".to_string(),
        })?;

        let mut pred_1t = vec![0.0_f64; n_eval * dim];
        let mut pred_nt = vec![0.0_f64; n_eval * dim];
        let predict_1t_ms = time_median_ms(1, repeats, || {
            m1.predict_block_seq_into(RowBlockView::from(rm_ev), &mut pred_1t)?;
            black_box(&pred_1t);
            Ok(())
        })?;
        let predict_nt_ms = time_median_ms(1, repeats, || {
            mnt.predict_block_into(RowBlockView::from(rm_ev), &mut pred_nt, pool_nt)?;
            black_box(&pred_nt);
            Ok(())
        })?;

        let zero_ulp_1t_vs_nt = mnt.ensemble().num_outputs() == dim
            && assert_f64_slice_bit_exact("complex_bench::s10_mc_pred", &pred_1t, &pred_nt).is_ok();

        multichannel_forests.push(S10MultiChannelForestEntry {
            case_id: case_id.to_string(),
            num_channels: dim,
            leaf_vector_dim: dim,
            node_invariant,
            fit_1t_ms,
            fit_nt_ms,
            fit_scaling: safe_ratio(fit_1t_ms, fit_nt_ms),
            predict_1t_ms,
            predict_nt_ms,
            zero_ulp_1t_vs_nt,
            pred_checksum: checksum_f64_bits(&pred_nt),
        });
    }

    // ------------------------------------------------------------------------
    // Part 2: Standalone L0 Primitives Throughput (`1T` & `NT`, `0`-ULP)
    // ------------------------------------------------------------------------
    // Construct a mixed quantized dataset containing DenseU4 (f0), DenseU8 (f1),
    // SparseU8 (f2), and EFB BundledDenseU8 (f3..f6).
    let l0_cols = 7usize;
    let mut l0_x = vec![0.0_f32; l0_n_rows * l0_cols];
    let mut l0_rng = Xoshiro256PlusPlus::from_seed(seed ^ 0x5A20);
    for r in 0..l0_n_rows {
        let base = r * l0_cols;
        // f0: low-cardinality DenseU4 (12 discrete values)
        l0_x[base] = (r % 12) as f32;
        // f1: dense continuous DenseU8 (255 bins)
        l0_x[base + 1] = ((l0_rng.next_f64() - 0.5) * 100.0) as f32;
        // f2: ~5% non-zero SparseU8
        l0_x[base + 2] = if r % 20 == 0 {
            (1.0 + l0_rng.next_f64() * 20.0) as f32
        } else {
            0.0
        };
        // f3..f6: 4 mutually-exclusive sparse indicators bundled by EFB into BundledDenseU8
        let slot = r % 16;
        l0_x[base + 3] = if slot == 1 { (1 + (r % 7)) as f32 } else { 0.0 };
        l0_x[base + 4] = if slot == 2 { (1 + (r % 7)) as f32 } else { 0.0 };
        l0_x[base + 5] = if slot == 3 { (1 + (r % 7)) as f32 } else { 0.0 };
        l0_x[base + 6] = if slot == 4 { (1 + (r % 7)) as f32 } else { 0.0 };
    }
    let l0_rm = RowMajorView::try_new(&l0_x, l0_n_rows, l0_cols)?;
    let l0_kinds = vec![FeatureKind::Numerical; l0_cols];
    let l0_binning = BinningConfig::default().with_efb(true);
    let (l0_qds, _) = QuantizedDataset::from_block(
        RowBlockView::from(l0_rm),
        &l0_kinds,
        &l0_binning,
        &det_cfg,
        pool_nt,
    )?;

    // Build sorted active row indices of length `l0_query_rows` (every 2nd row).
    let query_rows: Vec<u32> = (0..l0_query_rows)
        .map(|i| ((i * 2) % l0_n_rows) as u32)
        .collect();
    let mut l0_values = vec![0.0_f64; l0_n_rows];
    let mut l0_weights = vec![0.0_f64; l0_n_rows];
    for r in 0..l0_n_rows {
        l0_values[r] = (l0_rng.next_f64() - 0.5) * 20.0;
        l0_weights[r] = 0.25 + l0_rng.next_f64() * 2.0;
    }

    let n_threads = pool_nt.num_threads();
    let l0_tasks = n_threads.max(4);
    let total_rows_per_pass = l0_tasks * l0_query_rows;
    let mut l0_primitives = Vec::with_capacity(8);

    // 2a. `decode_feature_rows_into` across DenseU4, DenseU8, SparseU8, and EFB Bundled feature.
    for &(op_id, feat_idx) in &[
        ("decode-dense-u4", 0usize),
        ("decode-dense-u8", 1usize),
        ("decode-sparse-u8", 2usize),
        ("decode-efb-subfeat", 3usize),
    ] {
        let mut out_1t = vec![0u16; l0_query_rows];
        let time_1t_ms = time_median_ms(1, repeats, || {
            for _ in 0..l0_tasks {
                l0_qds.decode_feature_rows_into(feat_idx, &query_rows, &mut out_1t)?;
            }
            black_box(&out_1t);
            Ok(())
        })?;

        let worker_bufs: Vec<Mutex<Vec<u16>>> = (0..n_threads)
            .map(|_| Mutex::new(vec![0u16; l0_query_rows]))
            .collect();
        let err_slot: Mutex<Option<ArborError>> = Mutex::new(None);
        let time_nt_ms = time_median_ms(1, repeats, || {
            pool_nt.broadcast(|tid, active| {
                let start = (tid * l0_tasks) / active;
                let end = ((tid + 1) * l0_tasks) / active;
                if start >= end {
                    return;
                }
                let mut buf = worker_bufs[tid].lock().unwrap_or_else(|e| e.into_inner());
                for _ in start..end {
                    if let Err(err) =
                        l0_qds.decode_feature_rows_into(feat_idx, &query_rows, &mut buf)
                    {
                        let mut guard = err_slot.lock().unwrap_or_else(|e| e.into_inner());
                        if guard.is_none() {
                            *guard = Some(err);
                        }
                        break;
                    }
                }
                black_box(&*buf);
            });
            if let Some(err) = err_slot.lock().unwrap_or_else(|e| e.into_inner()).take() {
                return Err(err);
            }
            Ok(())
        })?;

        let nt_first = worker_bufs[0]
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .clone();
        let zero_ulp_exact = out_1t == nt_first;
        let out_u32: Vec<u32> = out_1t.iter().map(|&b| u32::from(b)).collect();
        let rows_m = (total_rows_per_pass as f64) / 1e6;
        l0_primitives.push(S10L0PrimitiveEntry {
            op_id: op_id.to_string(),
            total_rows_per_pass,
            scalar_1t_ms: None,
            time_1t_ms,
            time_nt_ms,
            throughput_1t_mrows_per_sec: safe_ratio(rows_m, time_1t_ms / 1_000.0),
            throughput_nt_mrows_per_sec: safe_ratio(rows_m, time_nt_ms / 1_000.0),
            scaling_speedup: safe_ratio(time_1t_ms, time_nt_ms),
            zero_ulp_exact,
            checksum: checksum_u32(&out_u32),
        });
    }

    // 2b. `partition_indices_into` on DenseU8 (f1) and EFB sub-feature (f3).
    for &(op_id, feat_idx) in &[
        ("partition-dense-u8", 1usize),
        ("partition-efb-subfeat", 3usize),
    ] {
        let pcol = l0_qds.partition_column(feat_idx)?;
        let meta = l0_qds.column_meta(feat_idx)?;
        let thresh = (meta.num_non_missing_bins() / 2).max(1) - 1;
        let decision = SplitDecision {
            kind: SplitKind::Numerical { threshold: thresh },
            missing_bin: meta.missing_bin.filter(|_| meta.has_missing),
            default_left: true,
        };

        let mut sc_l = vec![0u32; l0_query_rows];
        let mut sc_r = vec![0u32; l0_query_rows];
        let mut sc_counts = (0usize, 0usize);
        let scalar_1t_ms = time_median_ms(1, repeats, || {
            for _ in 0..l0_tasks {
                sc_counts = partition_indices_into(
                    &query_rows,
                    pcol,
                    decision,
                    &mut sc_l,
                    &mut sc_r,
                    PartitionBackend::Scalar,
                )?;
            }
            black_box(&sc_l[..sc_counts.0]);
            black_box(&sc_r[..sc_counts.1]);
            Ok(())
        })?;

        let mut auto_l = vec![0u32; l0_query_rows];
        let mut auto_r = vec![0u32; l0_query_rows];
        let mut auto_counts = (0usize, 0usize);
        let time_1t_ms = time_median_ms(1, repeats, || {
            for _ in 0..l0_tasks {
                auto_counts = partition_indices_into(
                    &query_rows,
                    pcol,
                    decision,
                    &mut auto_l,
                    &mut auto_r,
                    PartitionBackend::Auto,
                )?;
            }
            black_box(&auto_l[..auto_counts.0]);
            black_box(&auto_r[..auto_counts.1]);
            Ok(())
        })?;

        type PartitionWorkerSlot = (Vec<u32>, Vec<u32>, (usize, usize));
        let worker_bufs: Vec<Mutex<PartitionWorkerSlot>> = (0..n_threads)
            .map(|_| Mutex::new((vec![0u32; l0_query_rows], vec![0u32; l0_query_rows], (0, 0))))
            .collect();
        let err_slot: Mutex<Option<ArborError>> = Mutex::new(None);
        let time_nt_ms = time_median_ms(1, repeats, || {
            pool_nt.broadcast(|tid, active| {
                let start = (tid * l0_tasks) / active;
                let end = ((tid + 1) * l0_tasks) / active;
                if start >= end {
                    return;
                }
                let mut guard = worker_bufs[tid].lock().unwrap_or_else(|e| e.into_inner());
                let (ref mut wl, ref mut wr, ref mut wc) = *guard;
                for _ in start..end {
                    match partition_indices_into(
                        &query_rows,
                        pcol,
                        decision,
                        wl,
                        wr,
                        PartitionBackend::Auto,
                    ) {
                        Ok(cnt) => *wc = cnt,
                        Err(err) => {
                            let mut eg = err_slot.lock().unwrap_or_else(|e| e.into_inner());
                            if eg.is_none() {
                                *eg = Some(err);
                            }
                            break;
                        }
                    }
                }
                black_box(&wl[..wc.0]);
                black_box(&wr[..wc.1]);
            });
            if let Some(err) = err_slot.lock().unwrap_or_else(|e| e.into_inner()).take() {
                return Err(err);
            }
            Ok(())
        })?;

        let (cnt_l, cnt_r) =
            count_split_indices(&query_rows, pcol, decision, PartitionBackend::Auto)?;
        let nt_guard = worker_bufs[0].lock().unwrap_or_else(|e| e.into_inner());
        let exact = sc_counts == auto_counts
            && auto_counts == (cnt_l, cnt_r)
            && auto_counts == nt_guard.2
            && sc_l[..sc_counts.0] == auto_l[..auto_counts.0]
            && sc_r[..sc_counts.1] == auto_r[..auto_counts.1]
            && auto_l[..auto_counts.0] == nt_guard.0[..nt_guard.2.0]
            && auto_r[..auto_counts.1] == nt_guard.1[..nt_guard.2.1];
        drop(nt_guard);

        let mut combined = Vec::with_capacity(l0_query_rows);
        combined.extend_from_slice(&auto_l[..auto_counts.0]);
        combined.extend_from_slice(&auto_r[..auto_counts.1]);
        let rows_m = (total_rows_per_pass as f64) / 1e6;
        l0_primitives.push(S10L0PrimitiveEntry {
            op_id: op_id.to_string(),
            total_rows_per_pass,
            scalar_1t_ms: Some(scalar_1t_ms),
            time_1t_ms,
            time_nt_ms,
            throughput_1t_mrows_per_sec: safe_ratio(rows_m, time_1t_ms / 1_000.0),
            throughput_nt_mrows_per_sec: safe_ratio(rows_m, time_nt_ms / 1_000.0),
            scaling_speedup: safe_ratio(time_1t_ms, time_nt_ms),
            zero_ulp_exact: exact,
            checksum: checksum_u32(&combined),
        });
    }

    // 2c. `accumulate_split_stats_f64` (unweighted & weighted) on DenseU8 (f1).
    {
        let pcol = l0_qds.partition_column(1)?;
        let meta = l0_qds.column_meta(1)?;
        let thresh = (meta.num_non_missing_bins() / 2).max(1) - 1;
        let decision = SplitDecision {
            kind: SplitKind::Numerical { threshold: thresh },
            missing_bin: meta.missing_bin.filter(|_| meta.has_missing),
            default_left: true,
        };

        for &(op_id, use_weights) in &[
            ("split-stats-unweighted", false),
            ("split-stats-weighted", true),
        ] {
            let weights_opt = if use_weights {
                Some(l0_weights.as_slice())
            } else {
                None
            };
            let mut sc_stat = SplitSufficientStatsF64::default();
            let scalar_1t_ms = time_median_ms(1, repeats, || {
                for _ in 0..l0_tasks {
                    sc_stat = accumulate_split_stats_f64(
                        &query_rows,
                        &l0_values,
                        weights_opt,
                        pcol,
                        decision,
                        KernelBackend::Scalar,
                    )?;
                }
                black_box(sc_stat);
                Ok(())
            })?;

            let mut auto_stat = SplitSufficientStatsF64::default();
            let time_1t_ms = time_median_ms(1, repeats, || {
                for _ in 0..l0_tasks {
                    auto_stat = accumulate_split_stats_f64(
                        &query_rows,
                        &l0_values,
                        weights_opt,
                        pcol,
                        decision,
                        KernelBackend::Auto,
                    )?;
                }
                black_box(auto_stat);
                Ok(())
            })?;

            let worker_stats: Vec<Mutex<SplitSufficientStatsF64>> = (0..n_threads)
                .map(|_| Mutex::new(SplitSufficientStatsF64::default()))
                .collect();
            let err_slot: Mutex<Option<ArborError>> = Mutex::new(None);
            let time_nt_ms = time_median_ms(1, repeats, || {
                pool_nt.broadcast(|tid, active| {
                    let start = (tid * l0_tasks) / active;
                    let end = ((tid + 1) * l0_tasks) / active;
                    if start >= end {
                        return;
                    }
                    let mut last = SplitSufficientStatsF64::default();
                    for _ in start..end {
                        match accumulate_split_stats_f64(
                            &query_rows,
                            &l0_values,
                            weights_opt,
                            pcol,
                            decision,
                            KernelBackend::Auto,
                        ) {
                            Ok(st) => last = st,
                            Err(err) => {
                                let mut eg = err_slot.lock().unwrap_or_else(|e| e.into_inner());
                                if eg.is_none() {
                                    *eg = Some(err);
                                }
                                break;
                            }
                        }
                    }
                    *worker_stats[tid].lock().unwrap_or_else(|e| e.into_inner()) = last;
                    black_box(last);
                });
                if let Some(err) = err_slot.lock().unwrap_or_else(|e| e.into_inner()).take() {
                    return Err(err);
                }
                Ok(())
            })?;

            let nt_stat = *worker_stats[0].lock().unwrap_or_else(|e| e.into_inner());
            let pack = |st: SplitSufficientStatsF64| -> [f64; 6] {
                [
                    f64::from(st.left_count),
                    st.left_sum_w,
                    st.left_sum_wy,
                    f64::from(st.right_count),
                    st.right_sum_w,
                    st.right_sum_wy,
                ]
            };
            let sc_v = pack(sc_stat);
            let auto_v = pack(auto_stat);
            let nt_v = pack(nt_stat);
            let exact = assert_f64_slice_bit_exact("s10_stats_sc", &sc_v, &auto_v).is_ok()
                && assert_f64_slice_bit_exact("s10_stats_nt", &auto_v, &nt_v).is_ok();
            let rows_m = (total_rows_per_pass as f64) / 1e6;
            l0_primitives.push(S10L0PrimitiveEntry {
                op_id: op_id.to_string(),
                total_rows_per_pass,
                scalar_1t_ms: Some(scalar_1t_ms),
                time_1t_ms,
                time_nt_ms,
                throughput_1t_mrows_per_sec: safe_ratio(rows_m, time_1t_ms / 1_000.0),
                throughput_nt_mrows_per_sec: safe_ratio(rows_m, time_nt_ms / 1_000.0),
                scaling_speedup: safe_ratio(time_1t_ms, time_nt_ms),
                zero_ulp_exact: exact,
                checksum: checksum_f64_bits(&auto_v),
            });
        }
    }

    Ok(S10ExtensibleReport {
        n_rows,
        n_cols,
        n_trees,
        n_eval,
        l0_n_rows,
        l0_query_rows,
        l0_tasks,
        multichannel_forests,
        l0_primitives,
    })
}

// ============================================================================
// Public Runner & Markdown Renderer
// ============================================================================

/// Executes the Host-Load Pre-Flight Gate followed by all selected `S1`–`S10` complex scenarios.
pub fn run_complex_bench(cfg: &ComplexBenchConfig) -> arborsum::Result<ComplexBenchReport> {
    let topology = CpuTopology::detect();
    let effective_threads = cfg.validate(&topology)?;
    let effective_scale = cfg.effective_scale();
    let repeats = cfg.effective_repeats();

    // Mandatory pre-flight host-load check BEFORE allocating or timing anything.
    let host_load = check_host_load_gate(&cfg.load_thresholds, cfg.allow_loaded)?;

    let (valid_for_ab, ab_validity_reason) = if cfg.allow_loaded {
        (
            false,
            if host_load.gate_passed {
                "marked invalid for A/B because --allow-loaded was explicitly passed".to_string()
            } else {
                format!(
                    "marked invalid for A/B because --allow-loaded bypassed busy host ({})",
                    host_load.failure_reasons.join("; ")
                )
            },
        )
    } else if cfg.is_smoke() {
        (
            false,
            "smoke functional sanity mode (tiny dimensions, skips timed A/B cadence)".to_string(),
        )
    } else if !host_load.gate_passed {
        (
            false,
            format!(
                "host-load pre-flight gate failed ({})",
                host_load.failure_reasons.join("; ")
            ),
        )
    } else {
        (
            true,
            "quiet-host pre-flight gate passed at timed scale".to_string(),
        )
    };

    let isa = detect_isa_telemetry();
    let pool_1t = ThreadPool::with_spin_iters(1, cfg.spin_iters)?;
    let pool_nt = ThreadPool::with_spin_iters(effective_threads, cfg.spin_iters)?;

    let s1_llc_mixed = if cfg.includes(ComplexScenario::S1) {
        Some(run_s1_llc_mixed(
            effective_scale,
            repeats,
            cfg.seed,
            cfg.spin_iters,
            effective_threads,
            &pool_nt,
        )?)
    } else {
        None
    };

    let s2_highclass_vl_efb = if cfg.includes(ComplexScenario::S2) {
        Some(run_s2_highclass_vl_efb(
            effective_scale,
            repeats,
            cfg.seed,
            &pool_1t,
            &pool_nt,
        )?)
    } else {
        None
    };

    let s3_objectives = if cfg.includes(ComplexScenario::S3) {
        Some(run_s3_objectives(
            effective_scale,
            repeats,
            cfg.seed,
            &pool_1t,
            &pool_nt,
        )?)
    } else {
        None
    };

    let s4_forest_complex = if cfg.includes(ComplexScenario::S4) {
        Some(run_s4_forest_complex(
            effective_scale,
            repeats,
            cfg.seed,
            &pool_1t,
            &pool_nt,
        )?)
    } else {
        None
    };

    let s5_inference = if cfg.includes(ComplexScenario::S5) {
        Some(run_s5_inference(
            effective_scale,
            repeats,
            cfg.seed,
            &pool_nt,
        )?)
    } else {
        None
    };

    let s6_shap = if cfg.includes(ComplexScenario::S6) {
        Some(run_s6_shap_complex(
            effective_scale,
            repeats,
            cfg.seed,
            &pool_1t,
            &pool_nt,
        )?)
    } else {
        None
    };

    let s7_pipeline = if cfg.includes(ComplexScenario::S7) {
        Some(run_s7_composite_pipeline(
            effective_scale,
            repeats,
            cfg.seed,
            &pool_1t,
            &pool_nt,
        )?)
    } else {
        None
    };

    let s8_cross_isa = if cfg.includes(ComplexScenario::S8) {
        Some(run_s8_cross_isa(
            cfg.seed,
            &isa,
            cfg.compare_isa_json.as_deref(),
            &pool_1t,
            &pool_nt,
        )?)
    } else {
        None
    };

    let s9_parallel_reuse = if cfg.includes(ComplexScenario::S9) {
        Some(run_s9_parallel_reuse(
            effective_scale,
            repeats,
            cfg.seed,
            effective_threads,
        )?)
    } else {
        None
    };

    let s10_extensible = if cfg.includes(ComplexScenario::S10) {
        Some(run_s10_extensible(
            effective_scale,
            repeats,
            cfg.seed,
            &pool_1t,
            &pool_nt,
        )?)
    } else {
        None
    };

    Ok(ComplexBenchReport {
        arborsum_version: arborsum::VERSION.to_string(),
        scale: effective_scale.slug().to_string(),
        scenarios: cfg
            .scenarios
            .iter()
            .map(|s| s.short_id().to_string())
            .collect(),
        smoke: cfg.is_smoke(),
        allow_loaded: cfg.allow_loaded,
        valid_for_ab,
        ab_validity_reason,
        effective_threads,
        repeats,
        spin_iters: cfg.spin_iters,
        seed: cfg.seed,
        host_load,
        isa,
        topology: TopologySummary::from_topology(&topology),
        environment: RunEnvironment::detect(&topology),
        s1_llc_mixed,
        s2_highclass_vl_efb,
        s3_objectives,
        s4_forest_complex,
        s5_inference,
        s6_shap,
        s7_pipeline,
        s8_cross_isa,
        s9_parallel_reuse,
        s10_extensible,
    })
}

/// Renders a [`ComplexBenchReport`] into a GitHub-Flavored Markdown report.
#[must_use]
pub fn render_complex_bench_markdown(report: &ComplexBenchReport) -> String {
    let mut out = String::with_capacity(8_192);
    let _ = writeln!(
        out,
        "# ArborSum Complex-Scenario Regression Suite (`bench-complex`)"
    );
    let _ = writeln!(out);
    let _ = writeln!(
        out,
        "- **Valid for A/B:** `{}` ({})",
        report.valid_for_ab, report.ab_validity_reason
    );
    let _ = writeln!(
        out,
        "- **Host-Load Gate:** {}",
        report.host_load.format_summary()
    );
    let _ = writeln!(
        out,
        "- **Run Config:** scale=`{}` · scenarios=`[{}]` · threads=`{}` · repeats=`{}` · seed=`{}` · allow_loaded=`{}`",
        report.scale,
        report.scenarios.join(", "),
        report.effective_threads,
        report.repeats,
        report.seed,
        report.allow_loaded
    );
    let _ = writeln!(
        out,
        "- **ISA Telemetry:** backend=`{}` · avx2=`{}` · avx512_host=`{}` · runtime=`[{}]` · compiled=`[{}]`",
        report.isa.active_kernel_backend,
        report.isa.avx2_available,
        report.isa.avx512_host_capable,
        report.isa.runtime_features.join(", "),
        report.isa.compiled_features.join(", "),
    );
    append_environment_markdown(&mut out, &report.environment);
    let _ = writeln!(out);

    if let Some(s1) = &report.s1_llc_mixed {
        let _ = writeln!(
            out,
            "## S1: LLC-Exceeding Mixed Dense/Sparse/NaN/Categorical GBDT (`{} x {}`, `{}T` est)",
            s1.n_rows, s1.n_cols, s1.n_estimators
        );
        let _ = writeln!(
            out,
            "- Raw working set: `{:.1} MiB` · Quantized dataset: `{:.1} MiB` · EFB bundles: `{}` · Quantize `NT`: `{:.2} ms` · `det` 0-ULP across threads: `{}` · `nondet/det (NT)`: `{:.3}x`",
            s1.raw_working_set_mib,
            s1.quantized_working_set_mib,
            s1.num_efb_bundles,
            s1.quantize_nt_ms,
            s1.zero_ulp_det_across_threads,
            s1.nondet_vs_det_nt_ratio
        );
        let _ = writeln!(out);
        let _ = writeln!(
            out,
            "| Threads | Mode | Fit (ms) | Predict (ms) | Mrow·trees/s | Scaling vs 1T | Pred Checksum |"
        );
        let _ = writeln!(out, "| ---: | :---: | ---: | ---: | ---: | ---: | :---: |");
        for r in &s1.runs {
            let mode = if r.deterministic { "det" } else { "nondet" };
            let _ = writeln!(
                out,
                "| {} | `{}` | {:.2} | {:.2} | {:.2} | {:.2}x | `{}` |",
                r.threads,
                mode,
                r.fit_ms,
                r.predict_ms,
                r.mrow_trees_per_sec,
                r.scaling_vs_1t,
                r.pred_checksum
            );
        }
        let _ = writeln!(out);
    }

    if let Some(s2) = &report.s2_highclass_vl_efb {
        let _ = writeln!(
            out,
            "## S2: High-Class `K=7,20` `Oblivious` & `FlatTree` `VectorLeaf` vs `SeparateTrees` + EFB + `18% NaN`"
        );
        let _ = writeln!(
            out,
            "- Dataset: `{} x {}` · `n_est={}` · `NaN={:.0}%` · EFB bundles=`{}`",
            s2.n_rows,
            s2.n_cols,
            s2.n_estimators,
            s2.nan_rate * 100.0,
            s2.num_efb_bundles
        );
        let _ = writeln!(out);
        let _ = writeln!(
            out,
            "| Case | K | Layout | Strategy | 1T det (ms) | NT det (ms) | NT nondet (ms) | nondet/det | vs Sep (NT) | LogLoss | 0-ULP | Checksum |"
        );
        let _ = writeln!(
            out,
            "| :--- | ---: | :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: | :---: | :---: |"
        );
        for e in &s2.entries {
            let t1 = e
                .fit_1t_det_ms
                .map_or_else(|| "-".to_string(), |v| format!("{v:.2}"));
            let tnd = e
                .fit_nt_nondet_ms
                .map_or_else(|| "-".to_string(), |v| format!("{v:.2}"));
            let ndr = e
                .nondet_vs_det_ratio
                .map_or_else(|| "-".to_string(), |v| format!("{v:.3}x"));
            let sep = e
                .speedup_vs_separate_nt
                .map_or_else(|| "-".to_string(), |v| format!("{v:.2}x"));
            let z = e
                .zero_ulp_1t_vs_nt
                .map_or_else(|| "-".to_string(), |b| b.to_string());
            let _ = writeln!(
                out,
                "| `{}` | {} | `{}` | `{}` | {} | {:.2} | {} | {} | {} | {:.4} | `{}` | `{}` |",
                e.case_id,
                e.num_classes,
                e.tree_layout,
                e.multi_output,
                t1,
                e.fit_nt_det_ms,
                tnd,
                ndr,
                sep,
                e.eval_logloss,
                z,
                e.pred_checksum
            );
        }
        let _ = writeln!(out);
    }

    if let Some(s3) = &report.s3_objectives {
        let _ = writeln!(
            out,
            "## S3: Transcendental & Log-Link Objectives (`{} train / {} eval x {}`, `{}T`)",
            s3.n_train, s3.n_eval, s3.n_cols, s3.n_estimators
        );
        let _ = writeln!(out);
        let _ = writeln!(
            out,
            "| Case | Fit 1T (ms) | Fit NT (ms) | Scaling | Pred 1T (ms) | Pred NT (ms) | Metric | Eval | 0-ULP | Checksum |"
        );
        let _ = writeln!(
            out,
            "| :--- | ---: | ---: | ---: | ---: | ---: | :--- | ---: | :---: | :---: |"
        );
        for e in &s3.entries {
            let _ = writeln!(
                out,
                "| `{}` | {:.2} | {:.2} | {:.2}x | {:.2} | {:.2} | `{}` | {:.4} | `{}` | `{}` |",
                e.case_id,
                e.fit_1t_ms,
                e.fit_nt_ms,
                e.fit_scaling,
                e.predict_1t_ms,
                e.predict_nt_ms,
                e.metric_name,
                e.eval_metric,
                e.zero_ulp_1t_vs_nt,
                e.pred_checksum
            );
        }
        let _ = writeln!(out);
    }

    if let Some(s4) = &report.s4_forest_complex {
        let _ = writeln!(
            out,
            "## S4: Complex Forest Suite (`{} x {}`, `{} trees`, `{} queries`)",
            s4.n_rows, s4.n_cols, s4.n_trees, s4.n_queries
        );
        let _ = writeln!(out);
        let _ = writeln!(
            out,
            "| Deep Forest | Target D | Actual D | Mean Leaves | Fit 1T (ms) | Fit NT (ms) | Pred RM 1T (ms) | Pred RM NT (ms) | Pred CM NT (ms) | 0-ULP | Checksum |"
        );
        let _ = writeln!(
            out,
            "| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | :---: | :---: |"
        );
        for d in &s4.deep_forest {
            let _ = writeln!(
                out,
                "| `{}` | {} | {} | {:.1} | {:.2} | {:.2} | {:.2} | {:.2} | {:.2} | `{}` | `{}` |",
                d.case_id,
                d.target_depth,
                d.actual_max_depth,
                d.mean_leaves_per_tree,
                d.fit_1t_ms,
                d.fit_nt_ms,
                d.predict_rm_1t_ms,
                d.predict_rm_nt_ms,
                d.predict_cm_nt_ms,
                d.zero_ulp_exact,
                d.pred_checksum
            );
        }
        let _ = writeln!(out);
        let _ = writeln!(
            out,
            "| Forest Sub-case | 1T (ms) | NT (ms) | Scaling | 0-ULP | Checksum | Detail |"
        );
        let _ = writeln!(out, "| :--- | ---: | ---: | ---: | :---: | :---: | :--- |");
        for sub in &s4.subcases {
            let _ = writeln!(
                out,
                "| `{}` | {:.2} | {:.2} | {:.2}x | `{}` | `{}` | {} |",
                sub.case_id,
                sub.time_1t_ms,
                sub.time_nt_ms,
                sub.scaling_speedup,
                sub.zero_ulp_1t_vs_nt,
                sub.checksum,
                sub.detail
            );
        }
        let _ = writeln!(out);
    }

    if let Some(s5) = &report.s5_inference {
        let _ = writeln!(out, "## S5: 4-Regime Inference (`P = {}`)", s5.n_cols);
        let _ = writeln!(out);
        let _ = writeln!(
            out,
            "| Model | Max D | Trees | K | Batch B | Seq (ms) | Par NT (ms) | Seq us/row | Par Mrows/s | 0-ULP | Checksum |"
        );
        let _ = writeln!(
            out,
            "| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | :---: | :---: |"
        );
        for b in &s5.batch_sweep {
            let _ = writeln!(
                out,
                "| `{}` | {} | {} | {} | {} | {:.4} | {:.4} | {:.3} | {:.2} | `{}` | `{}` |",
                b.model_id,
                b.actual_max_depth,
                b.num_trees,
                b.num_outputs,
                b.batch_size,
                b.seq_ms,
                b.par_nt_ms,
                b.seq_us_per_row,
                b.par_nt_mrows_per_sec,
                b.zero_ulp_seq_vs_par,
                b.pred_checksum
            );
        }
        let _ = writeln!(out);
        let _ = writeln!(
            out,
            "| ColMajor Stride Aliasing | Rows | 65536 1T (ms) | 65537 1T (ms) | 65536 NT (ms) | 65537 NT (ms) | 65536/65537 (NT) | 0-ULP |"
        );
        let _ = writeln!(
            out,
            "| :--- | ---: | ---: | ---: | ---: | ---: | ---: | :---: |"
        );
        for s in &s5.col_stride_aliasing {
            let _ = writeln!(
                out,
                "| `{}` | {} | {:.3} | {:.3} | {:.3} | {:.3} | {:.3}x | `{}` |",
                s.model_id,
                s.n_rows,
                s.stride_pow2_1t_ms,
                s.stride_odd_1t_ms,
                s.stride_pow2_nt_ms,
                s.stride_odd_nt_ms,
                s.pow2_vs_odd_nt_ratio,
                s.zero_ulp_exact
            );
        }
        let _ = writeln!(out);
        let _ = writeln!(
            out,
            "| Leaf Matrix | Rows | Trees | Seq (ms) | Par NT (ms) | Scaling | Exact | Checksum |"
        );
        let _ = writeln!(
            out,
            "| :--- | ---: | ---: | ---: | ---: | ---: | :---: | :---: |"
        );
        for l in &s5.leaf_matrix {
            let _ = writeln!(
                out,
                "| `{}` | {} | {} | {:.3} | {:.3} | {:.2}x | `{}` | `{}` |",
                l.model_id,
                l.n_rows,
                l.num_trees,
                l.seq_ms,
                l.par_nt_ms,
                l.scaling_speedup,
                l.exact_match,
                l.leaf_checksum
            );
        }
        let _ = writeln!(out);
    }

    if let Some(s6) = &report.s6_shap {
        let _ = writeln!(out, "## S6: TreeSHAP Complex Mix");
        let _ = writeln!(out);
        let _ = writeln!(
            out,
            "| Case | P | Trees | D | K | Rows | 1T (ms) | NT (ms) | NT us/row | Scaling | Eff Err | Sym Err | Alg Diff | 0-ULP | Checksum |"
        );
        let _ = writeln!(
            out,
            "| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | :---: | :---: |"
        );
        for e in &s6.entries {
            let sym = e
                .max_symmetry_err
                .map_or_else(|| "-".to_string(), |v| format!("{v:.2e}"));
            let alg = e
                .max_cross_alg_diff
                .map_or_else(|| "-".to_string(), |v| format!("{v:.2e}"));
            let _ = writeln!(
                out,
                "| `{}` | {} | {} | {} | {} | {} | {:.2} | {:.2} | {:.2} | {:.2}x | {:.2e} | {} | {} | `{}` | `{}` |",
                e.case_id,
                e.n_features,
                e.num_trees,
                e.max_depth,
                e.num_outputs,
                e.n_eval_rows,
                e.time_1t_ms,
                e.time_nt_ms,
                e.us_per_row_nt,
                e.scaling_speedup,
                e.max_efficiency_err,
                sym,
                alg,
                e.zero_ulp_1t_vs_nt,
                e.shap_checksum
            );
        }
        let _ = writeln!(out);
    }

    if let Some(s7) = &report.s7_pipeline {
        let _ = writeln!(
            out,
            "## S7: End-to-End Composite Pipeline (`{} total` -> `{} subset` / `{} holdout`, `{} cols`, `{} chunks`)",
            s7.total_rows, s7.train_subset_rows, s7.holdout_rows, s7.n_cols, s7.n_chunks
        );
        let _ = writeln!(
            out,
            "- Continue == one-shot (0-ULP): `{}` · Range & SHAP 1T==NT (0-ULP): `{}` · Max SHAP eff err: `{:.2e}` · Pred checksum: `{}` · SHAP checksum: `{}`",
            s7.zero_ulp_continue_vs_oneshot,
            s7.zero_ulp_range_and_shap_1t_vs_nt,
            s7.max_shap_efficiency_err,
            s7.pred_checksum,
            s7.shap_checksum
        );
        let _ = writeln!(out);
        let _ = writeln!(out, "| Pipeline Stage | Median Wall Time (ms) |");
        let _ = writeln!(out, "| :--- | ---: |");
        let _ = writeln!(
            out,
            "| 1. `StreamingQuantizer` (`{} chunks`) | {:.2} |",
            s7.n_chunks, s7.streaming_quantize_ms
        );
        let _ = writeln!(
            out,
            "| 2. `fit_quantized` + `with_train_rows` (`{}T`) | {:.2} |",
            s7.initial_trees, s7.fit_subset_ms
        );
        let _ = writeln!(
            out,
            "| 3. `fit_continue` (`+{}T`) | {:.2} |",
            s7.continue_trees, s7.fit_continue_ms
        );
        let _ = writeln!(
            out,
            "| 4. `predict_block_with_range` (half + full) | {:.2} |",
            s7.predict_range_ms
        );
        let _ = writeln!(
            out,
            "| 5. `TreeShapExplainer` (holdout) | {:.2} |",
            s7.shap_ms
        );
        let _ = writeln!(
            out,
            "| **Total Composite Pipeline** | **{:.2}** |",
            s7.total_pipeline_ms
        );
        let _ = writeln!(out);
    }

    if let Some(s8) = &report.s8_cross_isa {
        let _ = writeln!(
            out,
            "## S8: Cross-ISA / Deterministic Consistency Hook (`all_internal_zero_ulp={}`)",
            s8.all_internal_zero_ulp
        );
        if let Some(cmp) = &s8.baseline_comparison {
            let _ = writeln!(
                out,
                "- **Cross-ISA Baseline Diff:** baseline_backend=`{}` · matched=`{}/{}` · mismatched=`[{}]`",
                cmp.baseline_backend,
                cmp.exact_matches,
                cmp.compared_canaries,
                cmp.mismatched_canaries.join(", ")
            );
        }
        let _ = writeln!(out);
        let _ = writeln!(
            out,
            "| Canary | 0-ULP Internal | Digest (FNV-1a 64-bit) | Detail |"
        );
        let _ = writeln!(out, "| :--- | :---: | :---: | :--- |");
        for c in &s8.canaries {
            let _ = writeln!(
                out,
                "| `{}` | `{}` | `{}` | {} |",
                c.canary_id, c.zero_ulp_internal_exact, c.digest_hex, c.detail
            );
        }
        let _ = writeln!(out);
    }

    if let Some(s9) = &report.s9_parallel_reuse {
        let _ = writeln!(
            out,
            "## S9: Cached-Pool Reuse, Crossovers & Outer-Rayon K-Fold (`P = {}`, `{}T`, `threads = {}`, `rayon = {}`)",
            s9.n_cols, s9.num_trees, s9.threads, s9.rayon_feature_enabled
        );
        let _ = writeln!(out);
        let _ = writeln!(
            out,
            "| Batch N | Pred Par? | Pred Cold (ms) | Pred Warm (ms) | Cold/Warm | Pred 0-ULP | SHAP Par? | SHAP Cold (ms) | SHAP Warm (ms) | Cold/Warm | SHAP 0-ULP |"
        );
        let _ = writeln!(
            out,
            "| ---: | :---: | ---: | ---: | ---: | :---: | :---: | ---: | ---: | ---: | :---: |"
        );
        for e in &s9.reuse_sweep {
            let _ = writeln!(
                out,
                "| {} | `{}` | {:.4} | {:.4} | {:.2}x | `{}` | `{}` | {:.4} | {:.4} | {:.2}x | `{}` |",
                e.batch_size,
                e.predict_would_parallelize,
                e.predict_cold_ms,
                e.predict_warm_ms,
                e.predict_cold_vs_warm_ratio,
                e.predict_zero_ulp_vs_seq,
                e.explain_would_parallelize,
                e.explain_cold_ms,
                e.explain_warm_ms,
                e.explain_cold_vs_warm_ratio,
                e.explain_zero_ulp_vs_seq
            );
        }
        let _ = writeln!(out);
        if let Some(kf) = &s9.rayon_kfold {
            let _ = writeln!(
                out,
                "- **Outer `rayon::par_iter` {k}-Fold Cross-Fitting** (`{n} x {p}`, `{t}T`, `{sr}` SHAP rows/fold): Seq `1T` = `{s1:.2} ms` · Rayon Par = `{sp:.2} ms` · Wall Scaling = **`{sc:.2}x`** · 0-ULP vs `1T` = `{z}` · Pred Checksum = `{pc}` · SHAP Checksum = `{sc_hex}`",
                k = kf.k_folds,
                n = kf.n_rows,
                p = kf.n_cols,
                t = kf.n_estimators,
                sr = kf.shap_rows_per_fold,
                s1 = kf.seq_1t_ms,
                sp = kf.rayon_par_ms,
                sc = kf.wall_scaling,
                z = kf.zero_ulp_vs_seq_1t,
                pc = kf.pred_checksum,
                sc_hex = kf.shap_checksum
            );
        } else {
            let _ = writeln!(
                out,
                "- *Outer `rayon::par_iter` K-fold cross-fitting skipped (rebuild with `--features arborsum-bench/rayon` to enable).*"
            );
        }
        let _ = writeln!(out);
    }

    if let Some(s10) = &report.s10_extensible {
        let _ = writeln!(
            out,
            "## S10: Extensible Multi-Channel Vector-Leaf Forests & L0 Primitives (`{} x {}`, `{} trees`, `{} eval`)",
            s10.n_rows, s10.n_cols, s10.n_trees, s10.n_eval
        );
        let _ = writeln!(out);
        let _ = writeln!(
            out,
            "| Case | C | dim | Invariant | Fit 1T (ms) | Fit NT (ms) | Fit Scaling | Pred 1T (ms) | Pred NT (ms) | 0-ULP | Checksum |"
        );
        let _ = writeln!(
            out,
            "| :--- | ---: | ---: | :---: | ---: | ---: | ---: | ---: | ---: | :---: | :---: |"
        );
        for e in &s10.multichannel_forests {
            let _ = writeln!(
                out,
                "| `{}` | {} | {} | `{}` | {:.2} | {:.2} | {:.2}x | {:.3} | {:.3} | `{}` | `{}` |",
                e.case_id,
                e.num_channels,
                e.leaf_vector_dim,
                e.node_invariant,
                e.fit_1t_ms,
                e.fit_nt_ms,
                e.fit_scaling,
                e.predict_1t_ms,
                e.predict_nt_ms,
                e.zero_ulp_1t_vs_nt,
                e.pred_checksum
            );
        }
        let _ = writeln!(out);
        let _ = writeln!(
            out,
            "- **Standalone L0 Primitives** (`{} rows`, `{} query rows x {} tasks`):",
            s10.l0_n_rows, s10.l0_query_rows, s10.l0_tasks
        );
        let _ = writeln!(out);
        let _ = writeln!(
            out,
            "| L0 Primitive | Rows/Pass | Scalar 1T (ms) | Auto 1T (ms) | Auto NT (ms) | 1T Mrows/s | NT Mrows/s | Scaling | 0-ULP | Checksum |"
        );
        let _ = writeln!(
            out,
            "| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | :---: | :---: |"
        );
        for op in &s10.l0_primitives {
            let sc = op
                .scalar_1t_ms
                .map_or_else(|| "-".to_string(), |v| format!("{v:.3}"));
            let _ = writeln!(
                out,
                "| `{}` | {} | {} | {:.3} | {:.3} | {:.1} | {:.1} | {:.2}x | `{}` | `{}` |",
                op.op_id,
                op.total_rows_per_pass,
                sc,
                op.time_1t_ms,
                op.time_nt_ms,
                op.throughput_1t_mrows_per_sec,
                op.throughput_nt_mrows_per_sec,
                op.scaling_speedup,
                op.zero_ulp_exact,
                op.checksum
            );
        }
        let _ = writeln!(out);
    }

    out
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn linux_proc_stat_and_meminfo_parsers_extract_exact_values() {
        let stat = "\
cpu  10132153 290696 3084719 46828483 16683 0 25195 0 0 0
cpu0 1393280 32966 572056 13343292 6130 0 17875 0 0 0
";
        let (idle, total) = parse_linux_proc_stat_cpu(stat).expect("parse /proc/stat");
        assert_eq!(idle, 46_828_483 + 16_683);
        assert_eq!(
            total,
            10_132_153 + 290_696 + 3_084_719 + 46_828_483 + 16_683 + 25_195
        );

        let meminfo = "\
MemTotal:       32604160 kB
MemFree:         2100000 kB
MemAvailable:   15728640 kB
Buffers:          500000 kB
Cached:          8000000 kB
";
        let (free_gib, total_gib) =
            parse_linux_proc_meminfo_gib(meminfo).expect("parse /proc/meminfo");
        assert!((free_gib - 15.0).abs() < 1e-6);
        assert!((total_gib.expect("total") - (32_604_160.0 / KIB_PER_GIB)).abs() < 1e-6);

        // Fallback when MemAvailable is absent (older kernels).
        let legacy_meminfo = "\
MemTotal:       16777216 kB
MemFree:         4194304 kB
Buffers:         1048576 kB
Cached:          2097152 kB
";
        let (legacy_free, _) =
            parse_linux_proc_meminfo_gib(legacy_meminfo).expect("parse legacy meminfo");
        assert!((legacy_free - 7.0).abs() < 1e-6);
    }

    #[test]
    fn windows_cim_parser_handles_valid_clamped_and_malformed_inputs() {
        let raw = "\
total_kib=32614380
free_kib=14680064
sample=6.2500
sample=12.5000
sample=9.7500
";
        let (samples, free_gib, total_gib) =
            parse_windows_cim_telemetry(raw).expect("parse valid Windows CIM");
        assert_eq!(samples, vec![6.25, 12.5, 9.75]);
        assert!((free_gib - 14.0).abs() < 1e-6);
        assert!(total_gib.expect("total") > 30.0);

        assert!(parse_windows_cim_telemetry("total_kib=100\nsample=5.0\n").is_err());
        assert!(parse_windows_cim_telemetry("free_kib=100\n").is_err());
        assert!(parse_windows_cim_telemetry("free_kib=100\nsample=NaN\n").is_err());
    }

    #[test]
    fn host_load_gate_enforces_exact_cpu_and_ram_thresholds() {
        let t = HostLoadThresholds::default();

        // Quiet host passes.
        let ok = evaluate_host_load_gate("test", vec![5.0, 12.0, 8.0], 12.0, Some(32.0), &t);
        assert!(ok.gate_passed);
        assert!(ok.failure_reasons.is_empty());

        // Avg CPU exactly at 15.0% fails strict `< 15%`.
        let hi_avg = evaluate_host_load_gate("test", vec![15.0, 15.0, 15.0], 12.0, Some(32.0), &t);
        assert!(!hi_avg.gate_passed);
        assert!(hi_avg.failure_reasons.iter().any(|r| r.contains("avg CPU")));

        // Peak CPU at 25.0% fails strict `< 25%` even if avg < 15%.
        let hi_peak = evaluate_host_load_gate("test", vec![2.0, 25.0, 3.0], 12.0, Some(32.0), &t);
        assert!(!hi_peak.gate_passed);
        assert!(
            hi_peak
                .failure_reasons
                .iter()
                .any(|r| r.contains("max CPU"))
        );

        // Free RAM below 6.0 GiB fails.
        let low_ram = evaluate_host_load_gate("test", vec![2.0, 3.0, 4.0], 5.99, Some(16.0), &t);
        assert!(!low_ram.gate_passed);
        assert!(
            low_ram
                .failure_reasons
                .iter()
                .any(|r| r.contains("free RAM"))
        );

        // Free RAM exactly at 6.0 GiB passes `>= 6.0`.
        let edge_ram = evaluate_host_load_gate("test", vec![2.0, 3.0, 4.0], 6.0, Some(16.0), &t);
        assert!(edge_ram.gate_passed);
    }

    #[test]
    fn scenario_filter_parses_all_subsets_slugs_and_rejects_invalid() {
        assert_eq!(parse_scenario_filter("all").unwrap(), ComplexScenario::ALL);
        assert_eq!(
            parse_scenario_filter("s8,s1,s5,s1").unwrap(),
            vec![
                ComplexScenario::S1,
                ComplexScenario::S5,
                ComplexScenario::S8
            ]
        );
        assert_eq!(
            parse_scenario_filter("s3-transcendental-objectives,shap,s9,extensible").unwrap(),
            vec![
                ComplexScenario::S3,
                ComplexScenario::S6,
                ComplexScenario::S9,
                ComplexScenario::S10
            ]
        );
        assert!(parse_scenario_filter("s99").is_err());
        assert!(parse_scenario_filter("s1,,s2").is_err());
    }

    #[test]
    fn s8_digest_comparison_detects_exact_match_and_mismatch() {
        let isa = detect_isa_telemetry();
        let expected_backend = if is_avx512_available() {
            "avx512"
        } else if is_avx2_available() {
            "avx2"
        } else {
            "scalar"
        };
        assert_eq!(isa.active_kernel_backend, expected_backend);
        let base = S8CrossIsaReport {
            isa: isa.clone(),
            canaries: vec![
                S8CanaryDigest {
                    canary_id: "c1".to_string(),
                    digest_hex: "0123456789abcdef".to_string(),
                    zero_ulp_internal_exact: true,
                    detail: "test".to_string(),
                },
                S8CanaryDigest {
                    canary_id: "c2".to_string(),
                    digest_hex: "fedcba9876543210".to_string(),
                    zero_ulp_internal_exact: true,
                    detail: "test".to_string(),
                },
            ],
            all_internal_zero_ulp: true,
            baseline_comparison: None,
        };
        let same = compare_s8_digests(&base.canaries, &base);
        assert_eq!(same.compared_canaries, 2);
        assert_eq!(same.exact_matches, 2);
        assert!(same.mismatched_canaries.is_empty());

        let mut modified = base.canaries.clone();
        modified[1].digest_hex = "0000000000000000".to_string();
        let diff = compare_s8_digests(&modified, &base);
        assert_eq!(diff.exact_matches, 1);
        assert_eq!(diff.mismatched_canaries, vec!["c2".to_string()]);
    }

    #[test]
    fn smoke_allow_loaded_runs_all_eight_scenarios_and_marks_invalid_for_ab() {
        let cfg = ComplexBenchConfig {
            scale: ComplexScale::Smoke,
            scenarios: ComplexScenario::ALL.to_vec(),
            threads: Some(2),
            repeats: Some(1),
            smoke: true,
            allow_loaded: true,
            load_thresholds: HostLoadThresholds {
                sample_count: 1,
                sample_interval_ms: 100,
                ..HostLoadThresholds::default()
            },
            ..ComplexBenchConfig::default()
        };
        let report = run_complex_bench(&cfg).expect("smoke bench-complex");
        assert!(!report.valid_for_ab);
        assert!(report.allow_loaded);
        assert!(report.smoke);

        let s1 = report.s1_llc_mixed.as_ref().expect("S1 present");
        assert!(s1.zero_ulp_det_across_threads);
        assert!(s1.num_efb_bundles > 0);

        let s2 = report.s2_highclass_vl_efb.as_ref().expect("S2 present");
        assert!(s2.num_efb_bundles > 0);
        assert_eq!(s2.entries.len(), 8);
        assert!(
            s2.entries
                .iter()
                .all(|e| e.zero_ulp_1t_vs_nt != Some(false))
        );

        let s3 = report.s3_objectives.as_ref().expect("S3 present");
        assert_eq!(s3.entries.len(), 7);
        assert!(
            s3.entries
                .iter()
                .all(|e| e.zero_ulp_1t_vs_nt && e.eval_metric.is_finite())
        );

        let s4 = report.s4_forest_complex.as_ref().expect("S4 present");
        assert_eq!(s4.deep_forest.len(), 2);
        assert!(s4.deep_forest.iter().all(|d| d.zero_ulp_exact));
        assert_eq!(s4.subcases.len(), 6);
        assert!(s4.subcases.iter().all(|sub| sub.zero_ulp_1t_vs_nt));

        let s5 = report.s5_inference.as_ref().expect("S5 present");
        assert_eq!(s5.batch_sweep.len(), 20);
        assert!(s5.batch_sweep.iter().all(|b| b.zero_ulp_seq_vs_par));
        assert_eq!(s5.col_stride_aliasing.len(), 2);
        assert!(s5.col_stride_aliasing.iter().all(|s| s.zero_ulp_exact));
        assert_eq!(s5.leaf_matrix.len(), 2);
        assert!(s5.leaf_matrix.iter().all(|l| l.exact_match));

        let s6 = report.s6_shap.as_ref().expect("S6 present");
        assert_eq!(s6.entries.len(), 7);
        for e in &s6.entries {
            assert!(e.zero_ulp_1t_vs_nt, "S6 {} 1T!=NT", e.case_id);
            assert!(
                e.max_efficiency_err < 1e-9,
                "S6 {} eff={}",
                e.case_id,
                e.max_efficiency_err
            );
            if let Some(sym) = e.max_symmetry_err {
                assert!(sym < 1e-10, "S6 {} sym={sym}", e.case_id);
            }
            if let Some(diff) = e.max_cross_alg_diff {
                assert!(diff < 1e-10, "S6 {} alg_diff={diff}", e.case_id);
            }
        }

        let s7 = report.s7_pipeline.as_ref().expect("S7 present");
        assert!(s7.zero_ulp_continue_vs_oneshot);
        assert!(s7.zero_ulp_range_and_shap_1t_vs_nt);
        assert!(s7.max_shap_efficiency_err < 1e-9);

        let s8 = report.s8_cross_isa.as_ref().expect("S8 present");
        assert!(s8.all_internal_zero_ulp);
        assert_eq!(s8.canaries.len(), 5);

        let s9 = report.s9_parallel_reuse.as_ref().expect("S9 present");
        assert_eq!(s9.reuse_sweep.len(), 4);
        assert!(
            s9.reuse_sweep
                .iter()
                .all(|e| e.predict_zero_ulp_vs_seq && e.explain_zero_ulp_vs_seq)
        );
        #[cfg(feature = "rayon")]
        {
            let kf = s9.rayon_kfold.as_ref().expect("S9 rayon_kfold present");
            assert!(kf.zero_ulp_vs_seq_1t);
            assert!(kf.wall_scaling > 0.0);
        }
        #[cfg(not(feature = "rayon"))]
        {
            assert!(s9.rayon_kfold.is_none());
        }

        let s10 = report.s10_extensible.as_ref().expect("S10 present");
        assert_eq!(s10.multichannel_forests.len(), 3);
        assert!(s10.multichannel_forests.iter().all(|e| e.zero_ulp_1t_vs_nt));
        assert_eq!(s10.l0_primitives.len(), 8);
        assert!(s10.l0_primitives.iter().all(|op| op.zero_ulp_exact));

        let json = serde_json::to_string_pretty(&report).expect("serialize ComplexBenchReport");
        let roundtrip: ComplexBenchReport =
            serde_json::from_str(&json).expect("deserialize ComplexBenchReport");
        assert_eq!(roundtrip.s8_cross_isa, report.s8_cross_isa);
        assert_eq!(roundtrip.s9_parallel_reuse, report.s9_parallel_reuse);
        assert_eq!(roundtrip.s10_extensible, report.s10_extensible);

        let md = render_complex_bench_markdown(&report);
        assert!(md.contains("bench-complex"));
        assert!(md.contains("Valid for A/B:** `false`"));
        assert!(md.contains("## S1:"));
        assert!(md.contains("## S8:"));
        assert!(md.contains("## S9:"));
        assert!(md.contains("## S10:"));

        // OSS hygiene check: zero machine-local paths leaked in JSON or Markdown.
        for text in [&json, &md] {
            assert!(!text.contains("/home/"), "leaked /home/");
            assert!(!text.contains("/Users/"), "leaked /Users/");
            assert!(!text.contains("C:\\"), "leaked C:\\");
        }
    }
}
