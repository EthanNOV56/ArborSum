//! Extended cross-ecosystem rival benchmarks covering:
//!
//! 1. **Suite 1 (`inference`) — 4-Regime Inference Comparison** on identical exported
//!    LightGBM `.txt` and XGBoost `.json` trees (plus matched depth-6 CatBoost):
//!    - Regime 1 (`B = 1` online warm): `p50`, `p95`, `p99`, `mean` (µs) over `>= 10k` queries.
//!    - Regime 2 (`B in {8, 32, 64}` micro-batch): median µs & Mrows/s at `1T`.
//!    - Regime 3/4 (`B = 100,000` offline large-batch): ms & Mrows/s at `1T` & `NT`, plus
//!      `max_abs_diff` numerical parity vs the reference LightGBM / XGBoost predictions.
//! 2. **Suite 2 (`real`) — Real-World Public Tabular Datasets** via portable out-of-repo
//!    dataset cache (`--data-dir` / `ARBORSUM_BENCH_DATA_DIR`, zero hardcoded paths):
//!    - California Housing (`20,640 x 8`, 80/20): `L2`, `Huber(1.0)` (Huber + MAE),
//!      `Quantile(0.9)`, `RF Exact` & `RF Hist`, and `TreeSHAP` parity + `1T`/`NT` timings.
//!    - Covertype (`581,012 x 54`, 7-class, 80/20): `MulticlassSoftmax` (LogLoss & Top-1
//!      Accuracy) + `NT` training & prediction timings.
//! 3. **Suite 3 (`scale`) — Large-Scale Synthetic GBDT Scaling** (`250k x 64` and `1M x 32`,
//!    `L2` & `BinaryLogLoss`, `1T` & `NT`, `deterministic = true` and `deterministic = false`):
//!    - Evaluates RMSE/LogLoss parity, `1T` & `NT` train/predict wall-clock, `T_det / T_nondet`
//!      ratios, and isolated OS peak RSS across ArborSum, LightGBM, XGBoost, and CatBoost.

#![forbid(unsafe_code)]

use std::collections::BTreeMap;
use std::env;
use std::ffi::OsStr;
use std::fmt::Write as _;
use std::fs;
use std::hint::black_box;
use std::path::{Path, PathBuf};
use std::process::Command;
use std::sync::atomic::{AtomicU64, Ordering};
use std::time::Instant;

use arborsum::EvalTargets;
use arborsum::prelude::*;
use arborsum_core::{CpuTopology, DEFAULT_SPIN_ITERS, WorkloadScale, Xoshiro256PlusPlus};
use serde::{Deserialize, Serialize};

use crate::env_manifest::{RunEnvironment, append_environment_markdown};
use crate::m1_bench::TopologySummary;
use crate::parity::{max_abs_diff_f64, median_f64};
use crate::perf::read_self_peak_rss_kb;
use crate::rivals_bench::{
    ENV_BENCH_PYTHON, RIVALS_LGB_INTEROP_TOL, RIVALS_SHAP_F64_TOL, RIVALS_SHAP_XGB_F32_TOL,
    RIVALS_XGB_INTEROP_TOL, RuntimeDiscoverySource, resolve_runtime_binary_with,
};

/// Environment variable overriding the portable out-of-repo dataset cache directory.
pub const ENV_BENCH_DATA_DIR: &str = "ARBORSUM_BENCH_DATA_DIR";

static EXT_WORK_DIR_COUNTER: AtomicU64 = AtomicU64::new(0);

// ============================================================================
// Public Configuration & Enums
// ============================================================================

/// Suite selector for `arborsum-bench bench-rivals-ext`.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "kebab-case")]
pub enum RivalsExtSuite {
    /// Run all three extended rival suites (`inference`, `real`, `scale`).
    #[default]
    All,
    /// Suite 1: 4-regime inference comparison vs ONNX/`lleaves`/Treelite/YDF/LGB/XGB/CB.
    Inference,
    /// Suite 2: Real-world public datasets (California Housing + Covertype).
    Real,
    /// Suite 3: Large-scale synthetic GBDT scaling (`250k x 64` & `1M x 32`, det vs non-det).
    Scale,
}

impl RivalsExtSuite {
    /// Canonical kebab-case slug.
    #[must_use]
    pub const fn slug(self) -> &'static str {
        match self {
            Self::All => "all",
            Self::Inference => "inference",
            Self::Real => "real",
            Self::Scale => "scale",
        }
    }

    #[inline]
    const fn includes_inference(self) -> bool {
        matches!(self, Self::All | Self::Inference)
    }

    #[inline]
    const fn includes_real(self) -> bool {
        matches!(self, Self::All | Self::Real)
    }

    #[inline]
    const fn includes_scale(self) -> bool {
        matches!(self, Self::All | Self::Scale)
    }
}

/// Dataset scale tier for `arborsum-bench bench-rivals-ext`.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "kebab-case")]
pub enum RivalsExtScale {
    /// Fast smoke dimensions for CI and quick verification.
    Smoke,
    /// Standard benchmark dimensions (`B=100k`, full real datasets, `250k x 64` & `1M x 32`).
    #[default]
    Standard,
    /// Full scale for deeper sweeps.
    Full,
}

impl RivalsExtScale {
    /// Canonical kebab-case slug.
    #[must_use]
    pub const fn slug(self) -> &'static str {
        match self {
            Self::Smoke => "smoke",
            Self::Standard => "standard",
            Self::Full => "full",
        }
    }
}

impl From<WorkloadScale> for RivalsExtScale {
    fn from(value: WorkloadScale) -> Self {
        match value {
            WorkloadScale::Smoke => Self::Smoke,
            WorkloadScale::Standard => Self::Standard,
            WorkloadScale::Full => Self::Full,
        }
    }
}

/// Validated configuration for [`run_rivals_ext_bench`] and `arborsum-bench bench-rivals-ext`.
#[derive(Clone, Debug, PartialEq)]
pub struct RivalsExtBenchConfig {
    /// Selected suite (`all`, `inference`, `real`, `scale`).
    pub suite: RivalsExtSuite,
    /// Scale tier (`--smoke` overrides to [`RivalsExtScale::Smoke`]).
    pub scale: RivalsExtScale,
    /// Explicit thread count (`None` auto-detects L3-coherent cores).
    pub threads: Option<usize>,
    /// Timed repeat count (`None` resolves to `1` smoke, `3` standard, `5` full; `Some(0)` rejected).
    pub repeats: Option<usize>,
    /// Busy-wait spin iterations for ArborSum [`ThreadPool`].
    pub spin_iters: u32,
    /// Master deterministic PRNG seed.
    pub seed: u64,
    /// Fast smoke override.
    pub smoke: bool,
    /// Explicit Python interpreter override.
    pub python_bin: Option<PathBuf>,
    /// Optional out-of-repo dataset cache directory override (`--data-dir`).
    pub data_dir: Option<PathBuf>,
    /// Optional override for `rival_ext_driver.py` script path.
    pub driver_script: Option<PathBuf>,
    /// Optional persistent working directory (temporary dir cleaned on drop when `None`).
    pub work_dir: Option<PathBuf>,
    /// Whether Suite 3 spawns an isolated child `arborsum-bench --scale-worker` process for exact
    /// per-engine peak RSS (`true` in CLI, set `false` in unit/mock tests).
    pub isolate_arborsum_scale_rss: bool,
}

impl Default for RivalsExtBenchConfig {
    fn default() -> Self {
        Self {
            suite: RivalsExtSuite::All,
            scale: RivalsExtScale::Standard,
            threads: None,
            repeats: None,
            spin_iters: DEFAULT_SPIN_ITERS,
            seed: 42,
            smoke: false,
            python_bin: None,
            data_dir: None,
            driver_script: None,
            work_dir: None,
            isolate_arborsum_scale_rss: false,
        }
    }
}

impl RivalsExtBenchConfig {
    /// Effective scale tier (`Smoke` whenever `self.smoke` is set).
    #[must_use]
    pub const fn effective_scale(&self) -> RivalsExtScale {
        if self.smoke {
            RivalsExtScale::Smoke
        } else {
            self.scale
        }
    }

    /// Resolved repeat count (`1` smoke, `3` standard, `5` full).
    #[must_use]
    pub const fn effective_repeats(&self) -> usize {
        match self.repeats {
            Some(r) => r,
            None => match self.effective_scale() {
                RivalsExtScale::Smoke => 1,
                RivalsExtScale::Standard => 3,
                RivalsExtScale::Full => 5,
            },
        }
    }

    /// Strictly validates all flags without silent clamping, returning the resolved thread count.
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
        Ok(effective_threads)
    }
}

/// Resolves the portable dataset cache directory with precedence:
/// CLI flag (`--data-dir`) -> environment variable (`ARBORSUM_BENCH_DATA_DIR`) -> `None`.
#[must_use]
pub fn resolve_data_dir_with(
    cli_override: Option<&Path>,
    env_value: Option<&OsStr>,
) -> (Option<PathBuf>, RuntimeDiscoverySource) {
    if let Some(p) = cli_override {
        return (Some(p.to_path_buf()), RuntimeDiscoverySource::CliFlag);
    }
    if let Some(val) = env_value {
        let s = val.to_string_lossy();
        let trimmed = s.trim();
        if !trimmed.is_empty() {
            return (Some(PathBuf::from(trimmed)), RuntimeDiscoverySource::EnvVar);
        }
    }
    (None, RuntimeDiscoverySource::NotFound)
}

fn resolve_ext_driver_script(override_path: Option<&Path>) -> arborsum::Result<PathBuf> {
    if let Some(p) = override_path {
        if p.is_file() {
            return Ok(p.to_path_buf());
        }
        return Err(ArborError::Io {
            context: "bench_rivals_ext::resolve_driver_script",
            message: format!("driver script '{}' does not exist", p.display()),
        });
    }

    let manifest_candidate = PathBuf::from(env!("CARGO_MANIFEST_DIR"))
        .join("tools")
        .join("rival_ext_driver.py");
    if manifest_candidate.is_file() {
        return Ok(manifest_candidate);
    }

    let rel_candidate = PathBuf::from("crates")
        .join("arborsum-bench")
        .join("tools")
        .join("rival_ext_driver.py");
    if rel_candidate.is_file() {
        return Ok(rel_candidate);
    }

    Err(ArborError::Io {
        context: "bench_rivals_ext::resolve_driver_script",
        message: "unable to locate tools/rival_ext_driver.py; pass --driver-script <PATH>"
            .to_string(),
    })
}

// ============================================================================
// Structured Report Types (JSON + GFM Markdown)
// ============================================================================

/// Suite 1 Regime 1: `B = 1` online warm latency quantiles (`p50`, `p95`, `p99`, `mean`) in µs.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct InferOnlineEntry {
    /// Source model (`"lightgbm"` or `"xgboost"`).
    pub source: String,
    /// Inference engine identifier.
    pub engine: String,
    /// Number of timed single-row queries.
    pub n_queries: usize,
    /// Median (`p50`) latency in microseconds.
    pub p50_us: f64,
    /// 95th percentile (`p95`) latency in microseconds.
    pub p95_us: f64,
    /// 99th percentile (`p99`) latency in microseconds.
    pub p99_us: f64,
    /// Mean latency in microseconds.
    pub mean_us: f64,
    /// Descriptive note.
    pub note: String,
}

/// Suite 1 Regime 2: `B in {8, 32, 64}` micro-batch latency (µs) and throughput (Mrows/s) at 1T.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct InferMicroEntry {
    /// Source model (`"lightgbm"` or `"xgboost"`).
    pub source: String,
    /// Inference engine identifier.
    pub engine: String,
    /// Batch size (`8`, `32`, or `64`).
    pub batch_size: usize,
    /// Median batch latency in microseconds.
    pub latency_us: f64,
    /// Throughput in million rows per second (`Mrows/s`).
    pub mrows_per_s: f64,
    /// Descriptive note.
    pub note: String,
}

/// Suite 1 Regime 3/4: Large-batch offline throughput (`1T` & `NT`) and exact numerical parity.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct InferLargeEntry {
    /// Source model (`"lightgbm"` or `"xgboost"`).
    pub source: String,
    /// Inference engine identifier.
    pub engine: String,
    /// Number of rows evaluated (`100,000` in standard).
    pub n_rows: usize,
    /// 1-thread median wall time in milliseconds.
    pub time_1t_ms: f64,
    /// 1-thread throughput in Mrows/s.
    pub mrows_1t: f64,
    /// N-thread median wall time in milliseconds.
    pub time_nt_ms: f64,
    /// N-thread throughput in Mrows/s.
    pub mrows_nt: f64,
    /// Maximum absolute prediction difference against the source reference engine (`0.0` for ref).
    pub max_abs_diff: f64,
    /// Optional parity pass indicator (`None` for engines trained on own trees like CatBoost).
    #[serde(skip_serializing_if = "Option::is_none")]
    pub parity_pass: Option<bool>,
    /// Descriptive note.
    pub note: String,
}

/// Suite 2a: Real-world California Housing training & evaluation entry.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct RealModelEntry {
    /// Dataset name (`"california_housing"` or `"covtype"`).
    pub dataset: String,
    /// Task identifier (`"cal-l2"`, `"cal-huber"`, `"cal-quantile90"`, `"cal-rf"`, `"covtype-mc"`).
    pub task: String,
    /// Engine label (`"arborsum"`, `"arborsum-exact"`, `"arborsum-hist"`, `"lightgbm"`, etc.).
    pub engine: String,
    /// Primary ground-truth metric name (`"rmse"`, `"huber(1.0)"`, `"pinball(0.9)"`, `"logloss"`).
    pub metric_name: String,
    /// Primary metric value evaluated in Rust (`f64`).
    pub metric_value: f64,
    /// Optional secondary metric name (e.g., `"mae"` for Huber, `"top1_acc"` for Covertype).
    #[serde(skip_serializing_if = "Option::is_none")]
    pub secondary_metric_name: Option<String>,
    /// Optional secondary metric value.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub secondary_metric_value: Option<f64>,
    /// Optional 1-thread training wall time in ms (`None` for NT-only Covertype).
    #[serde(skip_serializing_if = "Option::is_none")]
    pub train_1t_ms: Option<f64>,
    /// N-thread training wall time in ms.
    pub train_nt_ms: f64,
    /// Optional 1-thread predict wall time in ms.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub predict_1t_ms: Option<f64>,
    /// N-thread predict wall time in ms.
    pub predict_nt_ms: f64,
    /// Descriptive note.
    pub note: String,
}

/// Suite 2a: California Housing TreeSHAP exact parity & speed entry.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct RealShapEntry {
    /// Model source (`"lightgbm"` or `"xgboost"`).
    pub model_source: String,
    /// TreeSHAP mode (`"linear-treeshap"`, `"path-dependent"`).
    pub mode: String,
    /// Rival engine (`"shap-cpp"`, `"lightgbm-pred-contrib"`, `"xgboost-pred-contribs"`).
    pub rival_engine: String,
    /// Maximum absolute difference across all attributions + bias.
    pub max_abs_diff: f64,
    /// Parity tolerance (`1e-10` for `f64`, `1e-4` for XGBoost `f32`).
    pub tolerance: f64,
    /// Whether `max_abs_diff <= tolerance`.
    pub parity_pass: bool,
    /// ArborSum 1T wall time in ms.
    pub arborsum_1t_ms: f64,
    /// ArborSum NT wall time in ms.
    pub arborsum_nt_ms: f64,
    /// Rival 1T wall time in ms.
    pub rival_1t_ms: f64,
    /// Optional rival NT wall time in ms.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub rival_nt_ms: Option<f64>,
    /// Descriptive note.
    pub note: String,
}

/// Suite 3: Large-scale synthetic GBDT entry (`250k x 64` & `1M x 32`).
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct ScaleGbdtEntry {
    /// Workload identifier (`"250k_x_64_l2"`, `"1m_x_32_binary"`, etc.).
    pub workload_id: String,
    /// Row count of training split.
    pub n_train: usize,
    /// Feature count.
    pub n_cols: usize,
    /// Number of boosting iterations.
    pub n_trees: u32,
    /// Objective slug (`"l2"` or `"binary"`).
    pub objective: String,
    /// Engine label (`"arborsum-det"`, `"arborsum-nondet"`, `"lightgbm"`, `"xgboost"`, `"catboost"`).
    pub engine: String,
    /// Ground-truth metric name (`"rmse"` or `"binary_logloss"`).
    pub metric_name: String,
    /// Ground-truth metric value on held-out test set.
    pub metric_value: f64,
    /// 1-thread training wall time in ms.
    pub train_1t_ms: f64,
    /// N-thread training wall time in ms.
    pub train_nt_ms: f64,
    /// 1-thread prediction wall time in ms.
    pub predict_1t_ms: f64,
    /// N-thread prediction wall time in ms.
    pub predict_nt_ms: f64,
    /// Isolated peak RSS in MiB at 1T.
    pub peak_rss_1t_mib: f64,
    /// Isolated peak RSS in MiB at NT.
    pub peak_rss_nt_mib: f64,
    /// Descriptive note.
    pub note: String,
}

/// Suite 3 summary comparing ArborSum `deterministic=true` vs `deterministic=false`.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct ScaleDetRatioEntry {
    /// Workload identifier.
    pub workload_id: String,
    /// `T_det(1T) / T_nondet(1T)`.
    pub train_1t_det_over_nondet: f64,
    /// `T_det(NT) / T_nondet(NT)`.
    pub train_nt_det_over_nondet: f64,
    /// `|metric(det) - metric(nondet)|`.
    pub metric_abs_diff: f64,
}

/// Top-level report emitted by `arborsum-bench bench-rivals-ext`.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct RivalsExtBenchReport {
    /// Workspace version (`arborsum::VERSION`).
    pub arborsum_version: String,
    /// Selected suite slug.
    pub suite: String,
    /// Effective scale slug.
    pub scale: String,
    /// Whether `--smoke` was active.
    pub smoke: bool,
    /// Effective N-thread count.
    pub effective_threads: usize,
    /// Effective repeat count.
    pub repeats: usize,
    /// Master PRNG seed.
    pub seed: u64,
    /// Python discovery source.
    pub python_discovery: RuntimeDiscoverySource,
    /// Dataset cache directory discovery source.
    pub data_dir_discovery: RuntimeDiscoverySource,
    /// Detected Python & rival library versions (including specialized inference engines).
    pub rival_versions: BTreeMap<String, String>,
    /// Host CPU topology snapshot.
    pub topology: TopologySummary,
    /// Runtime hardware, toolchain, and Git provenance manifest.
    #[serde(default)]
    pub environment: RunEnvironment,
    /// Suite 1 Regime 1: Online `B=1` warm latency quantiles.
    pub infer_online: Vec<InferOnlineEntry>,
    /// Suite 1 Regime 2: Micro-batch `B in {8, 32, 64}` latency & throughput.
    pub infer_micro: Vec<InferMicroEntry>,
    /// Suite 1 Regime 3/4: Large-batch `1T`/`NT` throughput & parity.
    pub infer_large: Vec<InferLargeEntry>,
    /// Suite 2: Real-world dataset model parity & timing entries.
    pub real_models: Vec<RealModelEntry>,
    /// Suite 2: California Housing TreeSHAP parity & timing entries.
    pub real_shap: Vec<RealShapEntry>,
    /// Suite 3: Large-scale synthetic GBDT entries.
    pub scale_gbdt: Vec<ScaleGbdtEntry>,
    /// Suite 3: ArborSum `T_det / T_nondet` ratios.
    pub scale_det_ratios: Vec<ScaleDetRatioEntry>,
    /// Honest diagnostics for any unavailable engine or dataset.
    pub diagnostics: Vec<String>,
}

// ============================================================================
// TempDir, Binary I/O, Percentile, and Metric Helpers
// ============================================================================

struct ExtTempWorkDir {
    path: PathBuf,
    cleanup: bool,
}

impl ExtTempWorkDir {
    fn acquire(explicit: Option<&Path>) -> arborsum::Result<Self> {
        if let Some(p) = explicit {
            fs::create_dir_all(p).map_err(|err| ArborError::Io {
                context: "bench_rivals_ext::work_dir",
                message: format!("failed creating work dir '{}': {err}", p.display()),
            })?;
            return Ok(Self {
                path: p.to_path_buf(),
                cleanup: false,
            });
        }
        let id = EXT_WORK_DIR_COUNTER.fetch_add(1, Ordering::Relaxed);
        let pid = std::process::id();
        let path = env::temp_dir().join(format!("arborsum_rivals_ext_{pid}_{id}"));
        fs::create_dir_all(&path).map_err(|err| ArborError::Io {
            context: "bench_rivals_ext::work_dir",
            message: format!("failed creating temp dir '{}': {err}", path.display()),
        })?;
        Ok(Self {
            path,
            cleanup: true,
        })
    }
}

impl Drop for ExtTempWorkDir {
    fn drop(&mut self) {
        if self.cleanup {
            let _ = fs::remove_dir_all(&self.path);
        }
    }
}

fn write_f32_bin(path: &Path, data: &[f32]) -> arborsum::Result<String> {
    let mut bytes = Vec::with_capacity(data.len() * 4);
    for &v in data {
        bytes.extend_from_slice(&v.to_le_bytes());
    }
    fs::write(path, bytes).map_err(|err| ArborError::Io {
        context: "bench_rivals_ext::write_f32_bin",
        message: format!("failed writing '{}': {err}", path.display()),
    })?;
    Ok(path.display().to_string())
}

fn read_f32_bin(path: &str, expected_len: usize) -> arborsum::Result<Vec<f32>> {
    let bytes = fs::read(path).map_err(|err| ArborError::Io {
        context: "bench_rivals_ext::read_f32_bin",
        message: format!("failed reading '{path}': {err}"),
    })?;
    let expected_bytes = expected_len * 4;
    if bytes.len() != expected_bytes {
        return Err(ArborError::ShapeMismatch {
            context: "bench_rivals_ext::read_f32_bin",
            expected: expected_bytes,
            actual: bytes.len(),
        });
    }
    let (chunks, _) = bytes.as_chunks::<4>();
    let mut out = Vec::with_capacity(expected_len);
    for &arr in chunks {
        out.push(f32::from_le_bytes(arr));
    }
    Ok(out)
}

fn read_f64_bin(path: &str, expected_len: usize) -> arborsum::Result<Vec<f64>> {
    let bytes = fs::read(path).map_err(|err| ArborError::Io {
        context: "bench_rivals_ext::read_f64_bin",
        message: format!("failed reading '{path}': {err}"),
    })?;
    let expected_bytes = expected_len * 8;
    if bytes.len() != expected_bytes {
        return Err(ArborError::ShapeMismatch {
            context: "bench_rivals_ext::read_f64_bin",
            expected: expected_bytes,
            actual: bytes.len(),
        });
    }
    let (chunks, _) = bytes.as_chunks::<8>();
    let mut out = Vec::with_capacity(expected_len);
    for &arr in chunks {
        out.push(f64::from_le_bytes(arr));
    }
    Ok(out)
}

fn write_f64_bin(path: &Path, data: &[f64]) -> arborsum::Result<()> {
    let mut bytes = Vec::with_capacity(data.len() * 8);
    for &v in data {
        bytes.extend_from_slice(&v.to_le_bytes());
    }
    fs::write(path, bytes).map_err(|err| ArborError::Io {
        context: "bench_rivals_ext::write_f64_bin",
        message: format!("failed writing '{}': {err}", path.display()),
    })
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

fn percentile_sorted(sorted: &[f64], pct: f64) -> f64 {
    if sorted.is_empty() {
        return 0.0;
    }
    if sorted.len() == 1 {
        return sorted[0];
    }
    let pos = (pct / 100.0) * ((sorted.len() - 1) as f64);
    let lo = pos.floor() as usize;
    let hi = (lo + 1).min(sorted.len() - 1);
    let frac = pos - (lo as f64);
    sorted[lo] + frac * (sorted[hi] - sorted[lo])
}

fn time_online_us<F>(
    n_warmup: usize,
    n_queries: usize,
    mut f: F,
) -> arborsum::Result<(f64, f64, f64, f64)>
where
    F: FnMut(usize) -> arborsum::Result<()>,
{
    for i in 0..n_warmup {
        f(i)?;
    }
    let mut lat_us = Vec::with_capacity(n_queries);
    let mut sum_us = 0.0_f64;
    for i in 0..n_queries {
        let t0 = Instant::now();
        f(i)?;
        let us = t0.elapsed().as_secs_f64() * 1e6;
        sum_us += us;
        lat_us.push(us);
    }
    lat_us.sort_by(f64::total_cmp);
    let p50 = percentile_sorted(&lat_us, 50.0);
    let p95 = percentile_sorted(&lat_us, 95.0);
    let p99 = percentile_sorted(&lat_us, 99.0);
    let mean = sum_us / (n_queries.max(1) as f64);
    Ok((p50, p95, p99, mean))
}

fn multiclass_accuracy_from_logits(
    targets: &[f32],
    logits: &[f64],
    num_classes: usize,
) -> arborsum::Result<f64> {
    if targets.is_empty() {
        return Err(ArborError::InvalidData {
            context: "multiclass_accuracy_from_logits",
            reason: "empty targets".to_string(),
        });
    }
    let expected = targets.len() * num_classes;
    if logits.len() != expected {
        return Err(ArborError::ShapeMismatch {
            context: "multiclass_accuracy_from_logits",
            expected,
            actual: logits.len(),
        });
    }
    let mut correct = 0usize;
    for (r, &y) in targets.iter().enumerate() {
        let row = &logits[r * num_classes..(r + 1) * num_classes];
        let mut best_k = 0usize;
        let mut best_v = f64::NEG_INFINITY;
        for (k, &v) in row.iter().enumerate() {
            if !v.is_finite() {
                return Err(ArborError::InvalidFloat {
                    context: "multiclass_accuracy_from_logits",
                    index: r * num_classes + k,
                    value: v,
                });
            }
            if v > best_v {
                best_v = v;
                best_k = k;
            }
        }
        if best_k == (y as usize) {
            correct += 1;
        }
    }
    Ok((correct as f64) / (targets.len() as f64))
}

// ============================================================================
// Synthetic Generators (Inference + Large-Scale GBDT)
// ============================================================================

fn generate_regression_and_binary(
    n_rows: usize,
    n_cols: usize,
    seed: u64,
) -> (Vec<f32>, Vec<f32>, Vec<f32>) {
    let mut rng = Xoshiro256PlusPlus::from_seed(seed);
    let mut x = vec![0.0_f32; n_rows * n_cols];
    let mut y_reg = vec![0.0_f32; n_rows];
    let mut y_bin = vec![0.0_f32; n_rows];

    for r in 0..n_rows {
        let base = r * n_cols;
        let mut s = 0.0_f64;
        for c in 0..n_cols {
            let v = (rng.next_f64() - 0.5) * 4.0;
            x[base + c] = v as f32;
            match c {
                0 => s += 1.7 * v + 0.3 * v * v,
                1 => s -= 1.3 * v,
                2 => s += 0.9 * v.sin(),
                3 => s -= 0.7 * v,
                4 => s += 0.5 * v,
                5 => s -= 0.4 * v,
                6 => s += 0.25 * (v * v - 1.0),
                7 => s -= 0.2 * v,
                _ => {}
            }
        }
        let noise = (rng.next_f64() - 0.5) * 0.65;
        let y = s + noise;
        y_reg[r] = y as f32;
        y_bin[r] = if y > 0.2 { 1.0 } else { 0.0 };
    }
    (x, y_reg, y_bin)
}

// ============================================================================
// Driver Request / Response Schemas
// ============================================================================

#[derive(Serialize)]
struct ExtDriverRequest {
    work_dir: String,
    threads_nt: usize,
    warmups: usize,
    repeats: usize,
    seed: u64,
    inference: Option<ExtInferReq>,
    real: Option<ExtRealReq>,
    scale: Option<ExtScaleReq>,
}

#[derive(Serialize)]
struct ExtInferReq {
    n_train: usize,
    n_large: usize,
    n_cols: usize,
    n_trees: u32,
    max_depth: u32,
    num_leaves: u32,
    n_online_queries: usize,
    micro_batches: Vec<usize>,
    x_train_f32: String,
    y_train_f32: String,
    x_large_f32: String,
}

#[derive(Serialize)]
struct ExtRealReq {
    data_dir: Option<String>,
    smoke: bool,
    cal_n_trees: u32,
    cal_rf_trees: u32,
    cal_shap_eval: usize,
    cov_rounds: u32,
}

#[derive(Serialize)]
struct ExtScaleReq {
    workloads: Vec<ExtScaleWorkloadReq>,
}

#[derive(Clone, Serialize, Deserialize)]
struct ExtScaleWorkloadReq {
    workload_id: String,
    objective: String,
    n_train: usize,
    n_test: usize,
    n_cols: usize,
    n_trees: u32,
    x_train_f32: String,
    y_train_f32: String,
    x_test_f32: String,
}

#[derive(Deserialize)]
struct ExtDriverResponse {
    versions: BTreeMap<String, String>,
    inference: Option<ExtInferResp>,
    real: Option<ExtRealResp>,
    scale: Option<ExtScaleResp>,
}

#[derive(Deserialize)]
struct ExtInferResp {
    lgb_model_path: String,
    xgb_model_path: String,
    lgb_ref_pred_path: String,
    xgb_ref_pred_path: String,
    online: Vec<InferOnlineEntry>,
    micro: Vec<InferMicroEntry>,
    large: Vec<ExtInferLargeItem>,
    unavailable: Vec<String>,
}

#[derive(Deserialize)]
struct ExtInferLargeItem {
    source: String,
    engine: String,
    n_rows: usize,
    time_1t_ms: f64,
    mrows_1t: f64,
    time_nt_ms: f64,
    mrows_nt: f64,
    max_abs_diff: f64,
    note: String,
}

#[derive(Deserialize)]
struct ExtRealResp {
    california: Option<ExtCaliforniaResp>,
    covtype: Option<ExtCovtypeResp>,
    unavailable: Vec<String>,
}

#[derive(Deserialize)]
struct ExtCaliforniaResp {
    n_train: usize,
    n_test: usize,
    n_cols: usize,
    n_shap_eval: usize,
    x_train_f32: String,
    y_train_f32: String,
    x_test_f32: String,
    y_test_f32: String,
    lgb_model_path: String,
    xgb_model_path: String,
    models: Vec<ExtCalModelItem>,
    shap: ExtCalShapResp,
}

#[derive(Deserialize)]
struct ExtCalModelItem {
    task: String,
    engine: String,
    train_1t_ms: f64,
    train_nt_ms: f64,
    predict_1t_ms: f64,
    predict_nt_ms: f64,
    pred_path: String,
    note: String,
}

#[derive(Deserialize)]
struct ExtCalShapResp {
    lgb_pc_path: String,
    lgb_pc_1t_ms: f64,
    lgb_pc_nt_ms: f64,
    shap_lgb_path: String,
    shap_lgb_1t_ms: f64,
    xgb_pc_path: String,
    xgb_pc_1t_ms: f64,
    xgb_pc_nt_ms: f64,
    shap_xgb_path: String,
    shap_xgb_1t_ms: f64,
}

#[derive(Deserialize)]
struct ExtCovtypeResp {
    n_train: usize,
    n_test: usize,
    n_cols: usize,
    num_classes: usize,
    rounds: u32,
    x_train_f32: String,
    y_train_f32: String,
    x_test_f32: String,
    y_test_f32: String,
    models: Vec<ExtCovModelItem>,
}

#[derive(Deserialize)]
struct ExtCovModelItem {
    engine: String,
    #[serde(default)]
    train_1t_ms: Option<f64>,
    train_nt_ms: f64,
    #[serde(default)]
    predict_1t_ms: Option<f64>,
    predict_nt_ms: f64,
    raw_pred_path: String,
    note: String,
}

#[derive(Deserialize)]
struct ExtScaleResp {
    entries: Vec<ExtScaleRivalItem>,
}

#[derive(Deserialize)]
struct ExtScaleRivalItem {
    workload_id: String,
    objective: String,
    engine: String,
    train_1t_ms: f64,
    train_nt_ms: f64,
    predict_1t_ms: f64,
    predict_nt_ms: f64,
    peak_rss_1t_kb: u64,
    peak_rss_nt_kb: u64,
    raw_pred_path: String,
    note: String,
}

// ============================================================================
// Suite 3 Isolated Worker for Exact ArborSum Peak RSS
// ============================================================================

#[derive(Serialize, Deserialize)]
struct ArborScaleWorkerReq {
    objective: String,
    deterministic: bool,
    n_train: usize,
    n_test: usize,
    n_cols: usize,
    n_trees: u32,
    threads: usize,
    spin_iters: u32,
    seed: u64,
    x_train_f32: String,
    y_train_f32: String,
    x_test_f32: String,
    pred_out: String,
}

#[derive(Serialize, Deserialize)]
struct ArborScaleWorkerResp {
    train_ms: f64,
    predict_ms: f64,
    peak_rss_kb: u64,
}

/// Internal single-target worker executed when `arborsum-bench bench-rivals-ext --scale-worker`
/// is spawned to capture clean, uncontaminated OS peak RSS (`VmHWM`) for a single ArborSum
/// Suite 3 configuration.
pub fn run_rivals_ext_scale_worker(spec: &str) -> arborsum::Result<()> {
    let (req_path, resp_path) = spec
        .split_once("::")
        .ok_or_else(|| ArborError::InvalidConfig {
            field: "scale_worker",
            reason: "expected '<req_json>::<resp_json>' worker specification".to_string(),
        })?;
    let text = fs::read_to_string(req_path).map_err(|err| ArborError::Io {
        context: "bench_rivals_ext::scale_worker",
        message: format!("failed reading '{req_path}': {err}"),
    })?;
    let req: ArborScaleWorkerReq = serde_json::from_str(&text).map_err(|err| ArborError::Io {
        context: "bench_rivals_ext::scale_worker",
        message: format!("failed parsing worker request: {err}"),
    })?;
    let resp = execute_arbor_scale_single(&req)?;
    let out_json = serde_json::to_string(&resp).map_err(|err| ArborError::Io {
        context: "bench_rivals_ext::scale_worker",
        message: format!("failed serializing worker response: {err}"),
    })?;
    fs::write(resp_path, out_json).map_err(|err| ArborError::Io {
        context: "bench_rivals_ext::scale_worker",
        message: format!("failed writing '{resp_path}': {err}"),
    })
}

fn execute_arbor_scale_single(req: &ArborScaleWorkerReq) -> arborsum::Result<ArborScaleWorkerResp> {
    let x_tr = read_f32_bin(&req.x_train_f32, req.n_train * req.n_cols)?;
    let y_tr = read_f32_bin(&req.y_train_f32, req.n_train)?;
    let x_te = read_f32_bin(&req.x_test_f32, req.n_test * req.n_cols)?;

    let rm_tr = RowMajorView::try_new(&x_tr, req.n_train, req.n_cols)?;
    let rm_te = RowMajorView::try_new(&x_te, req.n_test, req.n_cols)?;

    let base_cfg = match req.objective.as_str() {
        "l2" => BoostingConfig::l2(),
        "binary" => BoostingConfig::binary(),
        other => {
            return Err(ArborError::InvalidData {
                context: "bench_rivals_ext::scale",
                reason: format!("unknown objective '{other}'"),
            });
        }
    };
    let cfg = base_cfg
        .with_n_estimators(req.n_trees)
        .with_learning_rate(0.1)
        .with_leaf_wise(31, Some(6))
        .with_max_bin(255)
        .with_reg_lambda(1.0)
        .with_min_child_samples(20)
        .with_min_child_weight(1.0)
        .with_seed(req.seed)
        .with_deterministic(req.deterministic)
        .with_threads(req.threads);

    let booster = GbdtBooster::new(cfg)?;
    let t0 = Instant::now();
    let model = booster.fit_row_major_f32(rm_tr, &y_tr)?;
    let train_ms = t0.elapsed().as_secs_f64() * 1_000.0;

    let pool = ThreadPool::with_spin_iters(req.threads, req.spin_iters)?;
    let mut preds = vec![0.0_f64; req.n_test];
    // Short warmup on prefix before timing full test batch.
    let warm_n = req.n_test.min(64);
    let warm_view = RowMajorView::try_new(&x_te[..warm_n * req.n_cols], warm_n, req.n_cols)?;
    model
        .ensemble()
        .predict_row_major_f32_into(warm_view, true, &mut preds[..warm_n], &pool)?;

    let p0 = Instant::now();
    if req.threads == 1 {
        model
            .ensemble()
            .predict_row_major_f32_seq_into(rm_te, true, &mut preds)?;
    } else {
        model
            .ensemble()
            .predict_row_major_f32_into(rm_te, true, &mut preds, &pool)?;
    }
    black_box(&preds);
    let predict_ms = p0.elapsed().as_secs_f64() * 1_000.0;

    write_f64_bin(Path::new(&req.pred_out), &preds)?;
    let peak_rss_kb = read_self_peak_rss_kb().unwrap_or(0);
    Ok(ArborScaleWorkerResp {
        train_ms,
        predict_ms,
        peak_rss_kb,
    })
}

fn run_arbor_scale_case(
    work_dir: &Path,
    tag: &str,
    req: &ArborScaleWorkerReq,
    isolate_subprocess: bool,
) -> arborsum::Result<ArborScaleWorkerResp> {
    if !isolate_subprocess {
        return execute_arbor_scale_single(req);
    }
    let exe = env::current_exe().map_err(|err| ArborError::Io {
        context: "bench_rivals_ext::spawn_scale_worker",
        message: format!("failed resolving current_exe: {err}"),
    })?;
    let req_p = work_dir.join(format!("arbor_scale_req_{tag}.json"));
    let resp_p = work_dir.join(format!("arbor_scale_resp_{tag}.json"));
    let req_json = serde_json::to_string(req).map_err(|err| ArborError::Io {
        context: "bench_rivals_ext::spawn_scale_worker",
        message: format!("failed serializing worker request: {err}"),
    })?;
    fs::write(&req_p, req_json).map_err(|err| ArborError::Io {
        context: "bench_rivals_ext::spawn_scale_worker",
        message: format!("failed writing '{}': {err}", req_p.display()),
    })?;
    let spec = format!("{}::{}", req_p.display(), resp_p.display());
    let out = Command::new(&exe)
        .args(["bench-rivals-ext", "--scale-worker", &spec])
        .output()
        .map_err(|err| ArborError::Io {
            context: "bench_rivals_ext::spawn_scale_worker",
            message: format!("failed spawning '{}': {err}", exe.display()),
        })?;
    if !out.status.success() {
        return Err(ArborError::Io {
            context: "bench_rivals_ext::spawn_scale_worker",
            message: format!(
                "scale worker failed ({}): stderr={}",
                out.status,
                String::from_utf8_lossy(&out.stderr)
            ),
        });
    }
    let resp_text = fs::read_to_string(&resp_p).map_err(|err| ArborError::Io {
        context: "bench_rivals_ext::spawn_scale_worker",
        message: format!("failed reading '{}': {err}", resp_p.display()),
    })?;
    serde_json::from_str(&resp_text).map_err(|err| ArborError::Io {
        context: "bench_rivals_ext::spawn_scale_worker",
        message: format!("failed parsing worker response: {err}"),
    })
}

// ============================================================================
// Suite Evaluators (ArborSum Side + Python Rival Integration)
// ============================================================================

#[allow(clippy::too_many_arguments)]
fn evaluate_inference_suite(
    x_train: &[f32],
    y_train: &[f32],
    n_train: usize,
    n_trees: u32,
    max_depth: u32,
    seed: u64,
    x_large: &[f32],
    n_large: usize,
    n_cols: usize,
    n_online_queries: usize,
    micro_batches: &[usize],
    warmups: usize,
    repeats: usize,
    pool_nt: &ThreadPool,
    rival: &ExtInferResp,
) -> arborsum::Result<(
    Vec<InferOnlineEntry>,
    Vec<InferMicroEntry>,
    Vec<InferLargeEntry>,
)> {
    let pool_size = n_large.min(1024);
    let online_warmup = (n_online_queries / 20).clamp(50, 500);
    let micro_repeats = (repeats * 5).max(15);
    let micro_warmups = (warmups * 2).max(3);

    // Pre-convert the 1,024-row online query pool to `f64` for `predict_row_f64`.
    let x_pool_f64: Vec<f64> = x_large[..pool_size * n_cols]
        .iter()
        .map(|&v| f64::from(v))
        .collect();
    let rm_large = RowMajorView::try_new(x_large, n_large, n_cols)?;

    let mut online_all = Vec::new();
    let mut micro_all = Vec::new();
    let mut large_all = Vec::new();

    let sources: [(&str, &str, &str, f64); 2] = [
        (
            "lightgbm",
            &rival.lgb_model_path,
            &rival.lgb_ref_pred_path,
            RIVALS_LGB_INTEROP_TOL,
        ),
        (
            "xgboost",
            &rival.xgb_model_path,
            &rival.xgb_ref_pred_path,
            RIVALS_XGB_INTEROP_TOL,
        ),
    ];

    for (src, model_path, ref_pred_path, tol) in sources {
        if model_path.is_empty() {
            continue;
        }
        let content = fs::read_to_string(model_path).map_err(|err| ArborError::Io {
            context: "bench_rivals_ext::inference",
            message: format!("failed reading '{model_path}': {err}"),
        })?;
        let ens = if src == "lightgbm" {
            TreeEnsemble::from_lightgbm_text(&content)?
        } else {
            TreeEnsemble::from_xgboost_json(&content)?
        };
        let ref_preds = read_f64_bin(ref_pred_path, n_large)?;

        // Regime 1: B=1 online warm (`predict_row_f64`, `predict_row_f32`, `predict_block_seq_into`)
        let (p50, p95, p99, mean) = time_online_us(online_warmup, n_online_queries, |i| {
            let off = (i % pool_size) * n_cols;
            let v = ens.predict_row_f64(&x_pool_f64[off..off + n_cols])?;
            black_box(v);
            Ok(())
        })?;
        online_all.push(InferOnlineEntry {
            source: src.to_string(),
            engine: "arborsum-row-f64".to_string(),
            n_queries: n_online_queries,
            p50_us: p50,
            p95_us: p95,
            p99_us: p99,
            mean_us: mean,
            note: "predict_row_f64".to_string(),
        });

        let (p50_32, p95_32, p99_32, mean_32) =
            time_online_us(online_warmup, n_online_queries, |i| {
                let off = (i % pool_size) * n_cols;
                let v = ens.predict_row_f32(&x_large[off..off + n_cols])?;
                black_box(v);
                Ok(())
            })?;
        online_all.push(InferOnlineEntry {
            source: src.to_string(),
            engine: "arborsum-row-f32".to_string(),
            n_queries: n_online_queries,
            p50_us: p50_32,
            p95_us: p95_32,
            p99_us: p99_32,
            mean_us: mean_32,
            note: "predict_row_f32".to_string(),
        });

        let mut out1 = [0.0_f64; 1];
        let (p50_s, p95_s, p99_s, mean_s) = time_online_us(online_warmup, n_online_queries, |i| {
            let off = (i % pool_size) * n_cols;
            let rv = RowMajorView::try_new(&x_large[off..off + n_cols], 1, n_cols)?;
            ens.predict_block_seq_into(RowBlockView::from(rv), false, &mut out1)?;
            black_box(out1[0]);
            Ok(())
        })?;
        online_all.push(InferOnlineEntry {
            source: src.to_string(),
            engine: "arborsum-seq-b1".to_string(),
            n_queries: n_online_queries,
            p50_us: p50_s,
            p95_us: p95_s,
            p99_us: p99_s,
            mean_us: mean_s,
            note: "predict_block_seq_into(B=1)".to_string(),
        });

        // Append rival online entries for this source right after ArborSum.
        for r in rival.online.iter().filter(|e| e.source == src) {
            online_all.push(r.clone());
        }

        // Regime 2: B in {8, 32, 64} micro-batch (`predict_block_seq_into` at 1T)
        for &b in micro_batches {
            let rv = RowMajorView::try_new(&x_large[..b * n_cols], b, n_cols)?;
            let blk = RowBlockView::from(rv);
            let mut out_b = vec![0.0_f64; b];
            let med_ms = time_median_ms(micro_warmups, micro_repeats, || {
                ens.predict_block_seq_into(blk, false, &mut out_b)?;
                black_box(&out_b);
                Ok(())
            })?;
            let med_us = med_ms * 1_000.0;
            let mrows = if med_ms > 0.0 {
                ((b as f64) / (med_ms * 1e-3)) / 1e6
            } else {
                0.0
            };
            micro_all.push(InferMicroEntry {
                source: src.to_string(),
                engine: "arborsum-seq".to_string(),
                batch_size: b,
                latency_us: med_us,
                mrows_per_s: mrows,
                note: "predict_block_seq_into".to_string(),
            });
            for r in rival
                .micro
                .iter()
                .filter(|e| e.source == src && e.batch_size == b)
            {
                micro_all.push(r.clone());
            }
        }

        // Regime 3/4: Large batch (1T seq vs NT par + parity vs ref)
        let mut out_1t = vec![0.0_f64; n_large];
        let mut out_nt = vec![0.0_f64; n_large];
        let t1_ms = time_median_ms(warmups, repeats, || {
            ens.predict_row_major_f32_seq_into(rm_large, false, &mut out_1t)?;
            black_box(&out_1t);
            Ok(())
        })?;
        let tnt_ms = time_median_ms(warmups, repeats, || {
            ens.predict_row_major_f32_into(rm_large, false, &mut out_nt, pool_nt)?;
            black_box(&out_nt);
            Ok(())
        })?;
        let diff_1t_nt = max_abs_diff_f64(&out_1t, &out_nt);
        let diff_ref =
            max_abs_diff_f64(&out_1t, &ref_preds).max(max_abs_diff_f64(&out_nt, &ref_preds));
        large_all.push(InferLargeEntry {
            source: src.to_string(),
            engine: "arborsum".to_string(),
            n_rows: n_large,
            time_1t_ms: t1_ms,
            mrows_1t: ((n_large as f64) / (t1_ms * 1e-3)) / 1e6,
            time_nt_ms: tnt_ms,
            mrows_nt: ((n_large as f64) / (tnt_ms * 1e-3)) / 1e6,
            max_abs_diff: diff_ref,
            parity_pass: Some(diff_ref <= tol && diff_1t_nt == 0.0),
            note: format!("1T==NT diff={diff_1t_nt:.0e}"),
        });

        for r in rival.large.iter().filter(|e| e.source == src) {
            let p_pass = if r.engine == "catboost" {
                None
            } else if r.engine == "onnxruntime" || r.engine == "ydf-quickscorer" || src == "xgboost"
            {
                Some(r.max_abs_diff <= RIVALS_XGB_INTEROP_TOL)
            } else {
                Some(r.max_abs_diff <= RIVALS_LGB_INTEROP_TOL)
            };
            large_all.push(InferLargeEntry {
                source: r.source.clone(),
                engine: r.engine.clone(),
                n_rows: r.n_rows,
                time_1t_ms: r.time_1t_ms,
                mrows_1t: r.mrows_1t,
                time_nt_ms: r.time_nt_ms,
                mrows_nt: r.mrows_nt,
                max_abs_diff: r.max_abs_diff,
                parity_pass: p_pass,
                note: r.note.clone(),
            });
        }

        // For the LightGBM source block (which includes CatBoost depth-6 oblivious), also
        // benchmark ArborSum's matched Oblivious depth-6 ensemble across all 4 inference regimes.
        if src == "lightgbm" {
            let rm_tr = RowMajorView::try_new(x_train, n_train, n_cols)?;
            let ob_cfg = BoostingConfig::l2()
                .with_n_estimators(n_trees)
                .with_learning_rate(0.1)
                .with_oblivious(max_depth as usize)
                .with_max_bin(254)
                .with_reg_lambda(1.0)
                .with_min_child_samples(20)
                .with_seed(seed)
                .with_deterministic(true)
                .with_threads(pool_nt.num_threads());
            let ob_model = GbdtBooster::new(ob_cfg)?.fit_row_major_f32(rm_tr, y_train)?;
            let ob_ens = ob_model.ensemble();

            let (p50, p95, p99, mean) = time_online_us(online_warmup, n_online_queries, |i| {
                let off = (i % pool_size) * n_cols;
                let v = ob_ens.predict_row_f32(&x_large[off..off + n_cols])?;
                black_box(v);
                Ok(())
            })?;
            online_all.push(InferOnlineEntry {
                source: src.to_string(),
                engine: "arborsum-oblivious-d6".to_string(),
                n_queries: n_online_queries,
                p50_us: p50,
                p95_us: p95,
                p99_us: p99,
                mean_us: mean,
                note: "matched depth-6 oblivious (own trees)".to_string(),
            });

            for &b in micro_batches {
                let rv = RowMajorView::try_new(&x_large[..b * n_cols], b, n_cols)?;
                let blk = RowBlockView::from(rv);
                let mut out_b = vec![0.0_f64; b];
                let med_ms = time_median_ms(micro_warmups, micro_repeats, || {
                    ob_ens.predict_block_seq_into(blk, false, &mut out_b)?;
                    black_box(&out_b);
                    Ok(())
                })?;
                let med_us = med_ms * 1_000.0;
                let mrows = if med_ms > 0.0 {
                    ((b as f64) / (med_ms * 1e-3)) / 1e6
                } else {
                    0.0
                };
                micro_all.push(InferMicroEntry {
                    source: src.to_string(),
                    engine: "arborsum-oblivious-d6".to_string(),
                    batch_size: b,
                    latency_us: med_us,
                    mrows_per_s: mrows,
                    note: "matched depth-6 oblivious (own trees)".to_string(),
                });
            }

            let mut ob_1t = vec![0.0_f64; n_large];
            let mut ob_nt = vec![0.0_f64; n_large];
            let ob_t1_ms = time_median_ms(warmups, repeats, || {
                ob_ens.predict_row_major_f32_seq_into(rm_large, false, &mut ob_1t)?;
                black_box(&ob_1t);
                Ok(())
            })?;
            let ob_tnt_ms = time_median_ms(warmups, repeats, || {
                ob_ens.predict_row_major_f32_into(rm_large, false, &mut ob_nt, pool_nt)?;
                black_box(&ob_nt);
                Ok(())
            })?;
            let ob_diff = max_abs_diff_f64(&ob_1t, &ob_nt);
            large_all.push(InferLargeEntry {
                source: src.to_string(),
                engine: "arborsum-oblivious-d6".to_string(),
                n_rows: n_large,
                time_1t_ms: ob_t1_ms,
                mrows_1t: ((n_large as f64) / (ob_t1_ms * 1e-3)) / 1e6,
                time_nt_ms: ob_tnt_ms,
                mrows_nt: ((n_large as f64) / (ob_tnt_ms * 1e-3)) / 1e6,
                max_abs_diff: ob_diff,
                parity_pass: None,
                note: format!("matched depth-6 oblivious (1T==NT diff={ob_diff:.0e})"),
            });
        }
    }

    Ok((online_all, micro_all, large_all))
}

#[allow(clippy::too_many_arguments)]
fn evaluate_real_suite(
    cal_n_trees: u32,
    cal_rf_trees: u32,
    warmups: usize,
    repeats: usize,
    seed: u64,
    pool_1t: &ThreadPool,
    pool_nt: &ThreadPool,
    rival: &ExtRealResp,
) -> arborsum::Result<(Vec<RealModelEntry>, Vec<RealShapEntry>)> {
    let n_threads = pool_nt.num_threads();
    let mut models_out = Vec::new();
    let mut shap_out = Vec::new();

    // --- 2a. California Housing ---
    if let Some(cal) = &rival.california {
        let x_tr = read_f32_bin(&cal.x_train_f32, cal.n_train * cal.n_cols)?;
        let y_tr = read_f32_bin(&cal.y_train_f32, cal.n_train)?;
        let x_te = read_f32_bin(&cal.x_test_f32, cal.n_test * cal.n_cols)?;
        let y_te = read_f32_bin(&cal.y_test_f32, cal.n_test)?;
        let rm_tr = RowMajorView::try_new(&x_tr, cal.n_train, cal.n_cols)?;
        let rm_te = RowMajorView::try_new(&x_te, cal.n_test, cal.n_cols)?;
        let targets = EvalTargets::new(&y_te);

        let gbdt_tasks: [(&str, BoostingConfig, &str); 3] = [
            (
                "cal-l2",
                BoostingConfig::l2().with_n_estimators(cal_n_trees),
                "rmse",
            ),
            (
                "cal-huber",
                BoostingConfig::huber(1.0).with_n_estimators(cal_n_trees),
                "huber(1.0)",
            ),
            (
                "cal-quantile90",
                BoostingConfig::quantile(0.9).with_n_estimators(cal_n_trees),
                "pinball(0.9)",
            ),
        ];

        for (task, base_cfg, metric_name) in gbdt_tasks {
            let cfg_common = base_cfg
                .with_learning_rate(0.1)
                .with_leaf_wise(31, Some(6))
                .with_max_bin(255)
                .with_reg_lambda(1.0)
                .with_min_child_samples(20)
                .with_min_child_weight(1.0)
                .with_seed(seed)
                .with_deterministic(true);
            let b1 = GbdtBooster::new(cfg_common.clone().with_threads(1))?;
            let bnt = GbdtBooster::new(cfg_common.with_threads(n_threads))?;

            let t1 = time_median_ms(warmups, repeats, || {
                let m = b1.fit_row_major_f32(rm_tr, &y_tr)?;
                black_box(m.num_trees());
                Ok(())
            })?;
            let mut fitted = None;
            let tnt = time_median_ms(warmups, repeats, || {
                let m = bnt.fit_row_major_f32(rm_tr, &y_tr)?;
                black_box(m.num_trees());
                fitted = Some(m);
                Ok(())
            })?;
            let model = fitted.ok_or_else(|| ArborError::InvalidData {
                context: "bench_rivals_ext::cal",
                reason: format!("missing fitted model for {task}"),
            })?;

            let mut pred = vec![0.0_f64; cal.n_test];
            let p1 = time_median_ms(warmups, repeats, || {
                model
                    .ensemble()
                    .predict_row_major_f32_seq_into(rm_te, true, &mut pred)?;
                black_box(&pred);
                Ok(())
            })?;
            let pnt = time_median_ms(warmups, repeats, || {
                model
                    .ensemble()
                    .predict_row_major_f32_into(rm_te, true, &mut pred, pool_nt)?;
                black_box(&pred);
                Ok(())
            })?;

            let (mval, sec_name, sec_val) = eval_cal_metrics(task, &pred, &targets, pool_1t)?;
            models_out.push(RealModelEntry {
                dataset: "california_housing".to_string(),
                task: task.to_string(),
                engine: "arborsum".to_string(),
                metric_name: metric_name.to_string(),
                metric_value: mval,
                secondary_metric_name: sec_name.map(str::to_string),
                secondary_metric_value: sec_val,
                train_1t_ms: Some(t1),
                train_nt_ms: tnt,
                predict_1t_ms: Some(p1),
                predict_nt_ms: pnt,
                note: "det=true".to_string(),
            });

            for item in cal.models.iter().filter(|m| m.task == task) {
                let rp = read_f64_bin(&item.pred_path, cal.n_test)?;
                let (rmval, rsec_n, rsec_v) = eval_cal_metrics(task, &rp, &targets, pool_1t)?;
                models_out.push(RealModelEntry {
                    dataset: "california_housing".to_string(),
                    task: task.to_string(),
                    engine: item.engine.clone(),
                    metric_name: metric_name.to_string(),
                    metric_value: rmval,
                    secondary_metric_name: rsec_n.map(str::to_string),
                    secondary_metric_value: rsec_v,
                    train_1t_ms: Some(item.train_1t_ms),
                    train_nt_ms: item.train_nt_ms,
                    predict_1t_ms: Some(item.predict_1t_ms),
                    predict_nt_ms: item.predict_nt_ms,
                    note: item.note.clone(),
                });
            }
        }

        // California Housing RF Exact & RF Hist vs scikit-learn
        for (eng_label, strat) in [
            ("arborsum-hist", SplitStrategy::Histogram),
            ("arborsum-exact", SplitStrategy::Exact),
        ] {
            let rf_cfg = RandomForestConfig::default()
                .with_n_trees(cal_rf_trees)
                .with_split_strategy(strat)
                .with_max_depth(12)
                .with_min_samples_leaf(2)
                .with_max_features(MaxFeatures::Sqrt)
                .with_seed(seed);
            let rf1 = RandomForestRegressor::new(rf_cfg.with_threads(1))?;
            let rfnt = RandomForestRegressor::new(rf_cfg.with_threads(n_threads))?;

            let t1 = time_median_ms(warmups, repeats, || {
                let m = rf1.fit_row_major_f32(rm_tr, &y_tr)?;
                black_box(m.ensemble().num_trees());
                Ok(())
            })?;
            let mut fitted = None;
            let tnt = time_median_ms(warmups, repeats, || {
                let m = rfnt.fit_row_major_f32(rm_tr, &y_tr)?;
                black_box(m.ensemble().num_trees());
                fitted = Some(m);
                Ok(())
            })?;
            let m = fitted.ok_or_else(|| ArborError::InvalidData {
                context: "bench_rivals_ext::cal_rf",
                reason: "missing RF model".to_string(),
            })?;
            let mut out = vec![0.0_f64; cal.n_test];
            let p1 = time_median_ms(warmups, repeats, || {
                m.predict_block_into(RowBlockView::from(rm_te), &mut out, pool_1t)?;
                black_box(&out);
                Ok(())
            })?;
            let pnt = time_median_ms(warmups, repeats, || {
                m.predict_block_into(RowBlockView::from(rm_te), &mut out, pool_nt)?;
                black_box(&out);
                Ok(())
            })?;
            let rmse_val = Rmse.evaluate(&out, &targets, pool_1t)?;
            models_out.push(RealModelEntry {
                dataset: "california_housing".to_string(),
                task: "cal-rf".to_string(),
                engine: eng_label.to_string(),
                metric_name: "rmse".to_string(),
                metric_value: rmse_val,
                secondary_metric_name: None,
                secondary_metric_value: None,
                train_1t_ms: Some(t1),
                train_nt_ms: tnt,
                predict_1t_ms: Some(p1),
                predict_nt_ms: pnt,
                note: format!("trees={cal_rf_trees}, depth=12"),
            });
        }
        for item in cal.models.iter().filter(|m| m.task == "cal-rf") {
            let rp = read_f64_bin(&item.pred_path, cal.n_test)?;
            let rmse_val = Rmse.evaluate(&rp, &targets, pool_1t)?;
            models_out.push(RealModelEntry {
                dataset: "california_housing".to_string(),
                task: "cal-rf".to_string(),
                engine: item.engine.clone(),
                metric_name: "rmse".to_string(),
                metric_value: rmse_val,
                secondary_metric_name: None,
                secondary_metric_value: None,
                train_1t_ms: Some(item.train_1t_ms),
                train_nt_ms: item.train_nt_ms,
                predict_1t_ms: Some(item.predict_1t_ms),
                predict_nt_ms: item.predict_nt_ms,
                note: item.note.clone(),
            });
        }

        // California Housing TreeSHAP parity on exact LightGBM & XGBoost L2 models
        let n_ev = cal.n_shap_eval;
        let ev_view = RowMajorView::try_new(&x_te[..n_ev * cal.n_cols], n_ev, cal.n_cols)?;
        let ev_blk = RowBlockView::from(ev_view);
        let tr_blk = RowBlockView::from(rm_tr);
        let main_len = n_ev * (cal.n_cols + 1);

        if !cal.lgb_model_path.is_empty() {
            let lgb_txt =
                fs::read_to_string(&cal.lgb_model_path).map_err(|err| ArborError::Io {
                    context: "bench_rivals_ext::cal_shap",
                    message: format!("failed reading '{}': {err}", cal.lgb_model_path),
                })?;
            let lgb_ens = TreeEnsemble::from_lightgbm_text(&lgb_txt)?;
            let shap_ref = read_f64_bin(&cal.shap.shap_lgb_path, main_len)?;
            let lgb_pc = read_f64_bin(&cal.shap.lgb_pc_path, main_len)?;

            for (mode_name, algo) in [
                ("linear-treeshap", TreeShapAlgorithm::Linear),
                ("path-dependent", TreeShapAlgorithm::PathDependent),
            ] {
                let exp = TreeShapExplainer::new(
                    &lgb_ens,
                    TreeShapConfig {
                        algorithm: algo,
                        cover_source: CoverSource::Auto,
                        parallelism: ParallelismConfig::default(),
                    },
                )?;
                let mut out_s = vec![0.0_f64; main_len];
                let t1 = time_median_ms(warmups, repeats, || {
                    exp.explain_block_into(ev_blk, &mut out_s, pool_1t)?;
                    black_box(&out_s);
                    Ok(())
                })?;
                let tnt = time_median_ms(warmups, repeats, || {
                    exp.explain_block_into(ev_blk, &mut out_s, pool_nt)?;
                    black_box(&out_s);
                    Ok(())
                })?;
                let d_shap = max_abs_diff_f64(&out_s, &shap_ref);
                shap_out.push(RealShapEntry {
                    model_source: "lightgbm".to_string(),
                    mode: mode_name.to_string(),
                    rival_engine: "shap-cpp".to_string(),
                    max_abs_diff: d_shap,
                    tolerance: RIVALS_SHAP_F64_TOL,
                    parity_pass: d_shap <= RIVALS_SHAP_F64_TOL,
                    arborsum_1t_ms: t1,
                    arborsum_nt_ms: tnt,
                    rival_1t_ms: cal.shap.shap_lgb_1t_ms,
                    rival_nt_ms: None,
                    note: format!("eval={n_ev} rows, shap 1T"),
                });
                if algo == TreeShapAlgorithm::Linear {
                    let d_pc = max_abs_diff_f64(&out_s, &lgb_pc);
                    shap_out.push(RealShapEntry {
                        model_source: "lightgbm".to_string(),
                        mode: mode_name.to_string(),
                        rival_engine: "lightgbm-pred-contrib".to_string(),
                        max_abs_diff: d_pc,
                        tolerance: RIVALS_SHAP_F64_TOL,
                        parity_pass: d_pc <= RIVALS_SHAP_F64_TOL,
                        arborsum_1t_ms: t1,
                        arborsum_nt_ms: tnt,
                        rival_1t_ms: cal.shap.lgb_pc_1t_ms,
                        rival_nt_ms: Some(cal.shap.lgb_pc_nt_ms),
                        note: format!("eval={n_ev} rows, exact .txt"),
                    });
                }
            }
        }

        if !cal.xgb_model_path.is_empty() {
            let xgb_json =
                fs::read_to_string(&cal.xgb_model_path).map_err(|err| ArborError::Io {
                    context: "bench_rivals_ext::cal_shap",
                    message: format!("failed reading '{}': {err}", cal.xgb_model_path),
                })?;
            let xgb_ens = TreeEnsemble::from_xgboost_json(&xgb_json)?;
            let xgb_exp = TreeShapExplainer::from_background_cover(
                &xgb_ens,
                tr_blk,
                TreeShapConfig {
                    algorithm: TreeShapAlgorithm::Linear,
                    cover_source: CoverSource::Auto,
                    parallelism: ParallelismConfig::default(),
                },
                pool_nt,
            )?;
            let mut out_x = vec![0.0_f64; main_len];
            let t1 = time_median_ms(warmups, repeats, || {
                xgb_exp.explain_block_into(ev_blk, &mut out_x, pool_1t)?;
                black_box(&out_x);
                Ok(())
            })?;
            let tnt = time_median_ms(warmups, repeats, || {
                xgb_exp.explain_block_into(ev_blk, &mut out_x, pool_nt)?;
                black_box(&out_x);
                Ok(())
            })?;
            let shap_x = read_f64_bin(&cal.shap.shap_xgb_path, main_len)?;
            let xgb_pc = read_f64_bin(&cal.shap.xgb_pc_path, main_len)?;
            let d_sx = max_abs_diff_f64(&out_x, &shap_x);
            let d_xp = max_abs_diff_f64(&out_x, &xgb_pc);
            shap_out.push(RealShapEntry {
                model_source: "xgboost".to_string(),
                mode: "linear-treeshap".to_string(),
                rival_engine: "shap-cpp".to_string(),
                max_abs_diff: d_sx,
                tolerance: RIVALS_SHAP_XGB_F32_TOL,
                parity_pass: d_sx <= RIVALS_SHAP_XGB_F32_TOL,
                arborsum_1t_ms: t1,
                arborsum_nt_ms: tnt,
                rival_1t_ms: cal.shap.shap_xgb_1t_ms,
                rival_nt_ms: None,
                note: "XGB f32, bg_cover(train)".to_string(),
            });
            shap_out.push(RealShapEntry {
                model_source: "xgboost".to_string(),
                mode: "linear-treeshap".to_string(),
                rival_engine: "xgboost-pred-contribs".to_string(),
                max_abs_diff: d_xp,
                tolerance: RIVALS_SHAP_XGB_F32_TOL,
                parity_pass: d_xp <= RIVALS_SHAP_XGB_F32_TOL,
                arborsum_1t_ms: t1,
                arborsum_nt_ms: tnt,
                rival_1t_ms: cal.shap.xgb_pc_1t_ms,
                rival_nt_ms: Some(cal.shap.xgb_pc_nt_ms),
                note: "XGB f32, bg_cover(train)".to_string(),
            });
        }
    }

    // --- 2b. Covertype (581,012 x 54, 7-class, LeafWise NT + Oblivious VectorLeaf 1T/NT vs CatBoost) ---
    if let Some(cov) = &rival.covtype {
        let x_tr = read_f32_bin(&cov.x_train_f32, cov.n_train * cov.n_cols)?;
        let y_tr = read_f32_bin(&cov.y_train_f32, cov.n_train)?;
        let x_te = read_f32_bin(&cov.x_test_f32, cov.n_test * cov.n_cols)?;
        let y_te = read_f32_bin(&cov.y_test_f32, cov.n_test)?;
        let rm_tr = RowMajorView::try_new(&x_tr, cov.n_train, cov.n_cols)?;
        let rm_te = RowMajorView::try_new(&x_te, cov.n_test, cov.n_cols)?;
        let targets = EvalTargets::new(&y_te);
        let mc_loss = MulticlassLogLoss::new(cov.num_classes)?;

        // 1. ArborSum LeafWise SeparateTrees (NT)
        for (eng_label, det_flag) in [("arborsum-det", true), ("arborsum-nondet", false)] {
            let cfg = BoostingConfig::multiclass(cov.num_classes as u32)
                .with_n_estimators(cov.rounds)
                .with_learning_rate(0.1)
                .with_leaf_wise(31, Some(6))
                .with_max_bin(255)
                .with_reg_lambda(1.0)
                .with_min_child_samples(20)
                .with_min_child_weight(1.0)
                .with_seed(seed)
                .with_deterministic(det_flag)
                .with_threads(n_threads);
            let booster = GbdtBooster::new(cfg)?;
            let t0 = Instant::now();
            let model = booster.fit_row_major_f32(rm_tr, &y_tr)?;
            let train_nt_ms = t0.elapsed().as_secs_f64() * 1_000.0;

            let mut raw = vec![0.0_f64; cov.n_test * cov.num_classes];
            let pred_nt_ms = time_median_ms(1, repeats.max(1), || {
                model
                    .ensemble()
                    .predict_row_major_f32_into(rm_te, true, &mut raw, pool_nt)?;
                black_box(&raw);
                Ok(())
            })?;
            let mrows_nt = ((cov.n_test as f64) / (pred_nt_ms * 1e-3)) / 1e6;
            let ll = mc_loss.evaluate(&raw, &targets, pool_1t)?;
            let acc = multiclass_accuracy_from_logits(&y_te, &raw, cov.num_classes)?;
            models_out.push(RealModelEntry {
                dataset: "covtype".to_string(),
                task: "covtype-multiclass".to_string(),
                engine: eng_label.to_string(),
                metric_name: "multiclass_logloss".to_string(),
                metric_value: ll,
                secondary_metric_name: Some("top1_acc".to_string()),
                secondary_metric_value: Some(acc),
                train_1t_ms: None,
                train_nt_ms,
                predict_1t_ms: None,
                predict_nt_ms: pred_nt_ms,
                note: format!(
                    "rounds={}, det={det_flag}, NT={mrows_nt:.2} Mrows/s",
                    cov.rounds
                ),
            });
        }

        // 2. ArborSum Oblivious depth-6 + VectorLeaf (1T & NT, matched hyperparams with CatBoost)
        for (eng_label, det_flag) in [
            ("arborsum-oblivious-vl-det", true),
            ("arborsum-oblivious-vl-nondet", false),
        ] {
            let base_cfg = BoostingConfig::multiclass(cov.num_classes as u32)
                .with_n_estimators(cov.rounds)
                .with_learning_rate(0.1)
                .with_oblivious(6)
                .with_multi_output_strategy(MultiOutputStrategy::VectorLeaf)
                .with_max_bin(254)
                .with_reg_lambda(1.0)
                .with_min_child_samples(20)
                .with_min_child_weight(1.0)
                .with_seed(seed)
                .with_deterministic(det_flag);

            let b1 = GbdtBooster::new(base_cfg.clone().with_threads(1))?;
            let t1_0 = Instant::now();
            let m1 = b1.fit_row_major_f32(rm_tr, &y_tr)?;
            black_box(m1.num_trees());
            let train_1t_ms = t1_0.elapsed().as_secs_f64() * 1_000.0;

            let bnt = GbdtBooster::new(base_cfg.with_threads(n_threads))?;
            let tnt_0 = Instant::now();
            let model = bnt.fit_row_major_f32(rm_tr, &y_tr)?;
            let train_nt_ms = tnt_0.elapsed().as_secs_f64() * 1_000.0;

            let mut raw = vec![0.0_f64; cov.n_test * cov.num_classes];
            let pred_1t_ms = time_median_ms(1, repeats.max(1), || {
                model
                    .ensemble()
                    .predict_row_major_f32_seq_into(rm_te, true, &mut raw)?;
                black_box(&raw);
                Ok(())
            })?;
            let pred_nt_ms = time_median_ms(1, repeats.max(1), || {
                model
                    .ensemble()
                    .predict_row_major_f32_into(rm_te, true, &mut raw, pool_nt)?;
                black_box(&raw);
                Ok(())
            })?;
            let mrows_1t = ((cov.n_test as f64) / (pred_1t_ms * 1e-3)) / 1e6;
            let mrows_nt = ((cov.n_test as f64) / (pred_nt_ms * 1e-3)) / 1e6;
            let ll = mc_loss.evaluate(&raw, &targets, pool_1t)?;
            let acc = multiclass_accuracy_from_logits(&y_te, &raw, cov.num_classes)?;
            models_out.push(RealModelEntry {
                dataset: "covtype".to_string(),
                task: "covtype-multiclass".to_string(),
                engine: eng_label.to_string(),
                metric_name: "multiclass_logloss".to_string(),
                metric_value: ll,
                secondary_metric_name: Some("top1_acc".to_string()),
                secondary_metric_value: Some(acc),
                train_1t_ms: Some(train_1t_ms),
                train_nt_ms,
                predict_1t_ms: Some(pred_1t_ms),
                predict_nt_ms: pred_nt_ms,
                note: format!(
                    "oblivious d=6 VectorLeaf, det={det_flag}, 1T={mrows_1t:.2} / NT={mrows_nt:.2} Mrows/s"
                ),
            });
        }

        for item in &cov.models {
            let raw = read_f64_bin(&item.raw_pred_path, cov.n_test * cov.num_classes)?;
            let ll = mc_loss.evaluate(&raw, &targets, pool_1t)?;
            let acc = multiclass_accuracy_from_logits(&y_te, &raw, cov.num_classes)?;
            let mrows_nt = ((cov.n_test as f64) / (item.predict_nt_ms * 1e-3)) / 1e6;
            let note = match item.predict_1t_ms {
                Some(p1) if p1 > 0.0 => {
                    let mrows_1t = ((cov.n_test as f64) / (p1 * 1e-3)) / 1e6;
                    format!("{}, 1T={mrows_1t:.2} / NT={mrows_nt:.2} Mrows/s", item.note)
                }
                _ => format!("{}, NT={mrows_nt:.2} Mrows/s", item.note),
            };
            models_out.push(RealModelEntry {
                dataset: "covtype".to_string(),
                task: "covtype-multiclass".to_string(),
                engine: item.engine.clone(),
                metric_name: "multiclass_logloss".to_string(),
                metric_value: ll,
                secondary_metric_name: Some("top1_acc".to_string()),
                secondary_metric_value: Some(acc),
                train_1t_ms: item.train_1t_ms,
                train_nt_ms: item.train_nt_ms,
                predict_1t_ms: item.predict_1t_ms,
                predict_nt_ms: item.predict_nt_ms,
                note,
            });
        }
    }

    Ok((models_out, shap_out))
}

fn eval_cal_metrics(
    task: &str,
    preds: &[f64],
    targets: &EvalTargets<'_>,
    pool_1t: &ThreadPool,
) -> arborsum::Result<(f64, Option<&'static str>, Option<f64>)> {
    match task {
        "cal-l2" => Ok((Rmse.evaluate(preds, targets, pool_1t)?, None, None)),
        "cal-huber" => {
            let hub = HuberLoss::new(1.0)?.evaluate(preds, targets, pool_1t)?;
            let mae = Mae.evaluate(preds, targets, pool_1t)?;
            Ok((hub, Some("mae"), Some(mae)))
        }
        "cal-quantile90" => Ok((
            QuantileLoss::new(0.9)?.evaluate(preds, targets, pool_1t)?,
            None,
            None,
        )),
        other => Err(ArborError::InvalidData {
            context: "bench_rivals_ext::eval_cal_metrics",
            reason: format!("unknown California Housing task '{other}'"),
        }),
    }
}

struct ScaleWorkloadData {
    req: ExtScaleWorkloadReq,
    y_test: Vec<f32>,
}

#[allow(clippy::too_many_arguments)]
fn evaluate_scale_suite(
    work_dir: &Path,
    workloads: &[ScaleWorkloadData],
    effective_threads: usize,
    spin_iters: u32,
    seed: u64,
    isolate_subprocess: bool,
    pool_1t: &ThreadPool,
    rival: &ExtScaleResp,
) -> arborsum::Result<(Vec<ScaleGbdtEntry>, Vec<ScaleDetRatioEntry>)> {
    let mut entries = Vec::new();
    let mut det_ratios = Vec::new();

    for wl in workloads {
        let targets = EvalTargets::new(&wl.y_test);
        let metric_name = if wl.req.objective == "l2" {
            "rmse"
        } else {
            "binary_logloss"
        };

        let mut det_rec: Option<(f64, f64, f64)> = None;
        let mut nondet_rec: Option<(f64, f64, f64)> = None;

        for (eng_label, det_flag) in [("arborsum-det", true), ("arborsum-nondet", false)] {
            let pred_1t_path = work_dir
                .join(format!(
                    "arbor_scale_pred_{}_{}_1t.f64",
                    wl.req.workload_id, eng_label
                ))
                .display()
                .to_string();
            let pred_nt_path = work_dir
                .join(format!(
                    "arbor_scale_pred_{}_{}_nt.f64",
                    wl.req.workload_id, eng_label
                ))
                .display()
                .to_string();

            let r1 = run_arbor_scale_case(
                work_dir,
                &format!("{}_{}_1t", wl.req.workload_id, eng_label),
                &ArborScaleWorkerReq {
                    objective: wl.req.objective.clone(),
                    deterministic: det_flag,
                    n_train: wl.req.n_train,
                    n_test: wl.req.n_test,
                    n_cols: wl.req.n_cols,
                    n_trees: wl.req.n_trees,
                    threads: 1,
                    spin_iters,
                    seed,
                    x_train_f32: wl.req.x_train_f32.clone(),
                    y_train_f32: wl.req.y_train_f32.clone(),
                    x_test_f32: wl.req.x_test_f32.clone(),
                    pred_out: pred_1t_path,
                },
                isolate_subprocess,
            )?;

            let rnt = run_arbor_scale_case(
                work_dir,
                &format!("{}_{}_nt", wl.req.workload_id, eng_label),
                &ArborScaleWorkerReq {
                    objective: wl.req.objective.clone(),
                    deterministic: det_flag,
                    n_train: wl.req.n_train,
                    n_test: wl.req.n_test,
                    n_cols: wl.req.n_cols,
                    n_trees: wl.req.n_trees,
                    threads: effective_threads,
                    spin_iters,
                    seed,
                    x_train_f32: wl.req.x_train_f32.clone(),
                    y_train_f32: wl.req.y_train_f32.clone(),
                    x_test_f32: wl.req.x_test_f32.clone(),
                    pred_out: pred_nt_path.clone(),
                },
                isolate_subprocess,
            )?;

            let raw_nt = read_f64_bin(&pred_nt_path, wl.req.n_test)?;
            let mval = eval_scale_metric(&wl.req.objective, &raw_nt, &targets, pool_1t)?;
            if det_flag {
                det_rec = Some((r1.train_ms, rnt.train_ms, mval));
            } else {
                nondet_rec = Some((r1.train_ms, rnt.train_ms, mval));
            }

            entries.push(ScaleGbdtEntry {
                workload_id: wl.req.workload_id.clone(),
                n_train: wl.req.n_train,
                n_cols: wl.req.n_cols,
                n_trees: wl.req.n_trees,
                objective: wl.req.objective.clone(),
                engine: eng_label.to_string(),
                metric_name: metric_name.to_string(),
                metric_value: mval,
                train_1t_ms: r1.train_ms,
                train_nt_ms: rnt.train_ms,
                predict_1t_ms: r1.predict_ms,
                predict_nt_ms: rnt.predict_ms,
                peak_rss_1t_mib: (r1.peak_rss_kb as f64) / 1024.0,
                peak_rss_nt_mib: (rnt.peak_rss_kb as f64) / 1024.0,
                note: format!("det={det_flag}"),
            });
        }

        if let (Some((d1, dnt, dm)), Some((n1, nnt, nm))) = (det_rec, nondet_rec) {
            det_ratios.push(ScaleDetRatioEntry {
                workload_id: wl.req.workload_id.clone(),
                train_1t_det_over_nondet: if n1 > 0.0 { d1 / n1 } else { 0.0 },
                train_nt_det_over_nondet: if nnt > 0.0 { dnt / nnt } else { 0.0 },
                metric_abs_diff: (dm - nm).abs(),
            });
        }

        for item in rival
            .entries
            .iter()
            .filter(|e| e.workload_id == wl.req.workload_id)
        {
            let raw_nt = read_f64_bin(&item.raw_pred_path, wl.req.n_test)?;
            let mval = eval_scale_metric(&item.objective, &raw_nt, &targets, pool_1t)?;
            entries.push(ScaleGbdtEntry {
                workload_id: wl.req.workload_id.clone(),
                n_train: wl.req.n_train,
                n_cols: wl.req.n_cols,
                n_trees: wl.req.n_trees,
                objective: wl.req.objective.clone(),
                engine: item.engine.clone(),
                metric_name: metric_name.to_string(),
                metric_value: mval,
                train_1t_ms: item.train_1t_ms,
                train_nt_ms: item.train_nt_ms,
                predict_1t_ms: item.predict_1t_ms,
                predict_nt_ms: item.predict_nt_ms,
                peak_rss_1t_mib: (item.peak_rss_1t_kb as f64) / 1024.0,
                peak_rss_nt_mib: (item.peak_rss_nt_kb as f64) / 1024.0,
                note: item.note.clone(),
            });
        }
    }

    Ok((entries, det_ratios))
}

fn eval_scale_metric(
    objective: &str,
    raw_preds: &[f64],
    targets: &EvalTargets<'_>,
    pool_1t: &ThreadPool,
) -> arborsum::Result<f64> {
    match objective {
        "l2" => Rmse.evaluate(raw_preds, targets, pool_1t),
        "binary" => BinaryLogLoss.evaluate(raw_preds, targets, pool_1t),
        other => Err(ArborError::InvalidData {
            context: "bench_rivals_ext::eval_scale_metric",
            reason: format!("unknown objective '{other}'"),
        }),
    }
}

// ============================================================================
// Public Entrypoint & Markdown Renderer
// ============================================================================

/// Runs `arborsum-bench bench-rivals-ext` with injectable environment lookups (for deterministic unit tests).
pub fn run_rivals_ext_bench_with_env(
    cfg: &RivalsExtBenchConfig,
    py_env: Option<&OsStr>,
    data_dir_env: Option<&OsStr>,
    path_env: Option<&OsStr>,
) -> arborsum::Result<RivalsExtBenchReport> {
    let topology = CpuTopology::detect();
    let effective_threads = cfg.validate(&topology)?;
    let effective_scale = cfg.effective_scale();
    let repeats = cfg.effective_repeats();
    let warmups = usize::from(effective_scale != RivalsExtScale::Smoke);

    let (py_path_opt, py_source) =
        resolve_runtime_binary_with(cfg.python_bin.as_deref(), py_env, path_env, "python3");
    let py_bin = py_path_opt.ok_or_else(|| ArborError::InvalidConfig {
        field: "python_bin",
        reason: format!(
            "Python interpreter not found; pass --python-bin <PATH>, set {ENV_BENCH_PYTHON}, or ensure python3 is on PATH"
        ),
    })?;
    let driver_script = resolve_ext_driver_script(cfg.driver_script.as_deref())?;
    let (data_dir_opt, data_dir_source) =
        resolve_data_dir_with(cfg.data_dir.as_deref(), data_dir_env);

    let work_dir = ExtTempWorkDir::acquire(cfg.work_dir.as_deref())?;
    let pool_1t = ThreadPool::with_spin_iters(1, cfg.spin_iters)?;
    let pool_nt = ThreadPool::with_spin_iters(effective_threads, cfg.spin_iters)?;

    // Dimensions per scale tier.
    let (inf_tr, inf_large, inf_p, inf_trees, inf_online_q) = match effective_scale {
        RivalsExtScale::Smoke => (1_200usize, 4_000usize, 20usize, 16u32, 1_000usize),
        RivalsExtScale::Standard => (16_000usize, 100_000usize, 20usize, 100u32, 10_000usize),
        RivalsExtScale::Full => (24_000usize, 200_000usize, 20usize, 100u32, 20_000usize),
    };
    let inf_micro_batches = vec![8usize, 32usize, 64usize];

    let (cal_trees, cal_rf_trees, cal_shap_eval, cov_rounds) = match effective_scale {
        RivalsExtScale::Smoke => (12u32, 16u32, 32usize, 5u32),
        RivalsExtScale::Standard => (100u32, 100u32, 256usize, 25u32),
        RivalsExtScale::Full => (100u32, 100u32, 512usize, 30u32),
    };

    // Suite 1 data materialization.
    let infer_data = if cfg.suite.includes_inference() {
        let (x_tr, y_tr, _) = generate_regression_and_binary(inf_tr, inf_p, cfg.seed ^ 0x1AFE_0001);
        let (x_lg, _, _) = generate_regression_and_binary(inf_large, inf_p, cfg.seed ^ 0x1AFE_0002);
        let req = ExtInferReq {
            n_train: inf_tr,
            n_large: inf_large,
            n_cols: inf_p,
            n_trees: inf_trees,
            max_depth: 6,
            num_leaves: 31,
            n_online_queries: inf_online_q,
            micro_batches: inf_micro_batches.clone(),
            x_train_f32: write_f32_bin(&work_dir.path.join("infer_x_tr.bin"), &x_tr)?,
            y_train_f32: write_f32_bin(&work_dir.path.join("infer_y_tr.bin"), &y_tr)?,
            x_large_f32: write_f32_bin(&work_dir.path.join("infer_x_lg.bin"), &x_lg)?,
        };
        Some((x_tr, y_tr, x_lg, req))
    } else {
        None
    };

    // Suite 2 request.
    let real_req = if cfg.suite.includes_real() {
        Some(ExtRealReq {
            data_dir: data_dir_opt.as_ref().map(|p| p.display().to_string()),
            smoke: effective_scale == RivalsExtScale::Smoke,
            cal_n_trees: cal_trees,
            cal_rf_trees,
            cal_shap_eval,
            cov_rounds,
        })
    } else {
        None
    };

    // Suite 3 data materialization (reusing shared X matrices across L2 & Binary per shape).
    let scale_workloads = if cfg.suite.includes_scale() {
        let shapes: Vec<(&str, usize, usize, usize, u32)> = match effective_scale {
            RivalsExtScale::Smoke => vec![
                ("4k_x_16", 4_000, 1_000, 16, 10),
                ("8k_x_12", 8_000, 2_000, 12, 10),
            ],
            RivalsExtScale::Standard => vec![
                ("250k_x_64", 250_000, 25_000, 64, 50),
                ("1m_x_32", 1_000_000, 50_000, 32, 50),
            ],
            RivalsExtScale::Full => vec![
                ("250k_x_64", 250_000, 25_000, 64, 100),
                ("1m_x_32", 1_000_000, 50_000, 32, 100),
            ],
        };
        let mut out_wls = Vec::with_capacity(shapes.len() * 2);
        for (idx, (tag, n_tr, n_te, n_c, n_t)) in shapes.into_iter().enumerate() {
            let (x_tr, y_reg_tr, y_bin_tr) = generate_regression_and_binary(
                n_tr,
                n_c,
                cfg.seed ^ (0x5CA1_0000 + (idx as u64) * 2),
            );
            let (x_te, y_reg_te, y_bin_te) = generate_regression_and_binary(
                n_te,
                n_c,
                cfg.seed ^ (0x5CA1_0001 + (idx as u64) * 2),
            );
            let x_tr_p =
                write_f32_bin(&work_dir.path.join(format!("scale_{tag}_x_tr.bin")), &x_tr)?;
            let x_te_p =
                write_f32_bin(&work_dir.path.join(format!("scale_{tag}_x_te.bin")), &x_te)?;
            let y_reg_p = write_f32_bin(
                &work_dir.path.join(format!("scale_{tag}_y_reg.bin")),
                &y_reg_tr,
            )?;
            let y_bin_p = write_f32_bin(
                &work_dir.path.join(format!("scale_{tag}_y_bin.bin")),
                &y_bin_tr,
            )?;

            out_wls.push(ScaleWorkloadData {
                req: ExtScaleWorkloadReq {
                    workload_id: format!("{tag}_l2"),
                    objective: "l2".to_string(),
                    n_train: n_tr,
                    n_test: n_te,
                    n_cols: n_c,
                    n_trees: n_t,
                    x_train_f32: x_tr_p.clone(),
                    y_train_f32: y_reg_p,
                    x_test_f32: x_te_p.clone(),
                },
                y_test: y_reg_te,
            });
            out_wls.push(ScaleWorkloadData {
                req: ExtScaleWorkloadReq {
                    workload_id: format!("{tag}_binary"),
                    objective: "binary".to_string(),
                    n_train: n_tr,
                    n_test: n_te,
                    n_cols: n_c,
                    n_trees: n_t,
                    x_train_f32: x_tr_p,
                    y_train_f32: y_bin_p,
                    x_test_f32: x_te_p,
                },
                y_test: y_bin_te,
            });
        }
        Some(out_wls)
    } else {
        None
    };

    // Invoke Python driver once across all requested suites.
    let req_path = work_dir.path.join("ext_request.json");
    let resp_path = work_dir.path.join("ext_response.json");
    let req_payload = ExtDriverRequest {
        work_dir: work_dir.path.display().to_string(),
        threads_nt: effective_threads,
        warmups,
        repeats,
        seed: cfg.seed,
        inference: infer_data.as_ref().map(|(_, _, _, r)| ExtInferReq {
            n_train: r.n_train,
            n_large: r.n_large,
            n_cols: r.n_cols,
            n_trees: r.n_trees,
            max_depth: r.max_depth,
            num_leaves: r.num_leaves,
            n_online_queries: r.n_online_queries,
            micro_batches: r.micro_batches.clone(),
            x_train_f32: r.x_train_f32.clone(),
            y_train_f32: r.y_train_f32.clone(),
            x_large_f32: r.x_large_f32.clone(),
        }),
        real: real_req,
        scale: scale_workloads.as_ref().map(|wls| ExtScaleReq {
            workloads: wls.iter().map(|w| w.req.clone()).collect(),
        }),
    };
    let req_json = serde_json::to_string_pretty(&req_payload).map_err(|err| ArborError::Io {
        context: "bench_rivals_ext::serialize_request",
        message: format!("failed serializing driver request: {err}"),
    })?;
    fs::write(&req_path, req_json).map_err(|err| ArborError::Io {
        context: "bench_rivals_ext::write_request",
        message: format!("failed writing '{}': {err}", req_path.display()),
    })?;

    let output = Command::new(&py_bin)
        .arg(&driver_script)
        .arg(&req_path)
        .arg(&resp_path)
        .output()
        .map_err(|err| ArborError::Io {
            context: "bench_rivals_ext::spawn_driver",
            message: format!("failed spawning '{}': {err}", py_bin.display()),
        })?;
    if !output.status.success() {
        let stderr = String::from_utf8_lossy(&output.stderr);
        let stdout = String::from_utf8_lossy(&output.stdout);
        return Err(ArborError::Io {
            context: "bench_rivals_ext::driver_failed",
            message: format!(
                "rival_ext_driver.py exited with {}: stderr={stderr} stdout={stdout}",
                output.status
            ),
        });
    }

    let resp_text = fs::read_to_string(&resp_path).map_err(|err| ArborError::Io {
        context: "bench_rivals_ext::read_response",
        message: format!("failed reading '{}': {err}", resp_path.display()),
    })?;
    let resp: ExtDriverResponse =
        serde_json::from_str(&resp_text).map_err(|err| ArborError::Io {
            context: "bench_rivals_ext::parse_response",
            message: format!("failed parsing driver JSON: {err}"),
        })?;

    let mut diagnostics = Vec::new();

    let (infer_online, infer_micro, infer_large) = match (&infer_data, &resp.inference) {
        (Some((x_tr, y_tr, x_lg, _)), Some(r)) => {
            diagnostics.extend(r.unavailable.iter().cloned());
            evaluate_inference_suite(
                x_tr,
                y_tr,
                inf_tr,
                inf_trees,
                6,
                cfg.seed,
                x_lg,
                inf_large,
                inf_p,
                inf_online_q,
                &inf_micro_batches,
                warmups,
                repeats,
                &pool_nt,
                r,
            )?
        }
        _ => (Vec::new(), Vec::new(), Vec::new()),
    };

    let (real_models, real_shap) = match &resp.real {
        Some(r) => {
            diagnostics.extend(r.unavailable.iter().cloned());
            evaluate_real_suite(
                cal_trees,
                cal_rf_trees,
                warmups,
                repeats,
                cfg.seed,
                &pool_1t,
                &pool_nt,
                r,
            )?
        }
        None => (Vec::new(), Vec::new()),
    };

    let (scale_gbdt, scale_det_ratios) = match (&scale_workloads, &resp.scale) {
        (Some(wls), Some(r)) => evaluate_scale_suite(
            &work_dir.path,
            wls,
            effective_threads,
            cfg.spin_iters,
            cfg.seed,
            cfg.isolate_arborsum_scale_rss,
            &pool_1t,
            r,
        )?,
        _ => (Vec::new(), Vec::new()),
    };

    Ok(RivalsExtBenchReport {
        arborsum_version: arborsum::VERSION.to_string(),
        suite: cfg.suite.slug().to_string(),
        scale: effective_scale.slug().to_string(),
        smoke: cfg.smoke || matches!(effective_scale, RivalsExtScale::Smoke),
        effective_threads,
        repeats,
        seed: cfg.seed,
        python_discovery: py_source,
        data_dir_discovery: data_dir_source,
        rival_versions: resp.versions,
        topology: TopologySummary::from_topology(&topology),
        environment: RunEnvironment::detect(&topology),
        infer_online,
        infer_micro,
        infer_large,
        real_models,
        real_shap,
        scale_gbdt,
        scale_det_ratios,
        diagnostics,
    })
}

/// Runs `arborsum-bench bench-rivals-ext` using process environment variables.
pub fn run_rivals_ext_bench(cfg: &RivalsExtBenchConfig) -> arborsum::Result<RivalsExtBenchReport> {
    run_rivals_ext_bench_with_env(
        cfg,
        env::var_os(ENV_BENCH_PYTHON).as_deref(),
        env::var_os(ENV_BENCH_DATA_DIR).as_deref(),
        env::var_os("PATH").as_deref(),
    )
}

/// Renders a [`RivalsExtBenchReport`] as GitHub-Flavored Markdown tables.
#[must_use]
pub fn render_rivals_ext_bench_markdown(report: &RivalsExtBenchReport) -> String {
    let mut out = String::new();
    let _ = writeln!(
        out,
        "# ArborSum Extended Rival Benchmark Report: 4-Regime Inference, Real Datasets & Large-Scale GBDT (v{})\n",
        report.arborsum_version
    );
    append_environment_markdown(&mut out, &report.environment);
    let _ = writeln!(
        out,
        "- **Config:** suite=`{}`, scale=`{}`, threads=`1T / {}T`, repeats=`{}`, seed=`{}`",
        report.suite, report.scale, report.effective_threads, report.repeats, report.seed
    );
    let vers: Vec<String> = report
        .rival_versions
        .iter()
        .map(|(k, v)| format!("{k}=={v}"))
        .collect();
    let _ = writeln!(out, "- **Rivals:** {}", vers.join(", "));
    if !report.diagnostics.is_empty() {
        let _ = writeln!(out, "- **Diagnostics:** {}", report.diagnostics.join("; "));
    }
    out.push('\n');

    if !report.infer_online.is_empty() {
        let _ = writeln!(
            out,
            "## Suite 1 — Regime 1: Online Single-Row (`B = 1`) Warm Latency\n"
        );
        let _ = writeln!(
            out,
            "| Source | Engine | Queries | p50 (µs) | p95 (µs) | p99 (µs) | Mean (µs) | Note |"
        );
        let _ = writeln!(
            out,
            "| :--- | :--- | ---: | ---: | ---: | ---: | ---: | :--- |"
        );
        for e in &report.infer_online {
            let _ = writeln!(
                out,
                "| `{}` | `{}` | {} | {:.3} | {:.3} | {:.3} | {:.3} | {} |",
                e.source, e.engine, e.n_queries, e.p50_us, e.p95_us, e.p99_us, e.mean_us, e.note
            );
        }
        out.push('\n');
    }

    if !report.infer_micro.is_empty() {
        let _ = writeln!(
            out,
            "## Suite 1 — Regime 2: Micro-Batch (`B in {{8, 32, 64}}`, `1T`)\n"
        );
        let _ = writeln!(
            out,
            "| Source | Batch | Engine | Latency (µs) | Throughput (Mrows/s) | Note |"
        );
        let _ = writeln!(out, "| :--- | ---: | :--- | ---: | ---: | :--- |");
        for e in &report.infer_micro {
            let _ = writeln!(
                out,
                "| `{}` | {} | `{}` | {:.2} | {:.3} | {} |",
                e.source, e.batch_size, e.engine, e.latency_us, e.mrows_per_s, e.note
            );
        }
        out.push('\n');
    }

    if !report.infer_large.is_empty() {
        let _ = writeln!(
            out,
            "## Suite 1 — Regimes 3 & 4: Large-Batch Offline (`1T` & `{}T`) + Numerical Parity\n",
            report.effective_threads
        );
        let _ = writeln!(
            out,
            "| Source | Engine | Rows | 1T (ms) | 1T (Mrows/s) | NT (ms) | NT (Mrows/s) | Max Abs Diff | Parity | Note |"
        );
        let _ = writeln!(
            out,
            "| :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: | :---: | :--- |"
        );
        for e in &report.infer_large {
            let parity = match e.parity_pass {
                Some(true) => "PASS",
                Some(false) => "FAIL",
                None => "-",
            };
            let _ = writeln!(
                out,
                "| `{}` | `{}` | {} | {:.2} | {:.3} | {:.2} | {:.3} | {:.2e} | {} | {} |",
                e.source,
                e.engine,
                e.n_rows,
                e.time_1t_ms,
                e.mrows_1t,
                e.time_nt_ms,
                e.mrows_nt,
                e.max_abs_diff,
                parity,
                e.note
            );
        }
        out.push('\n');
    }

    if !report.real_models.is_empty() {
        let _ = writeln!(
            out,
            "## Suite 2a/2b: Real-World Public Datasets (California Housing & Covertype, `1T` / `{}T`)\n",
            report.effective_threads
        );
        let _ = writeln!(
            out,
            "| Dataset | Task | Engine | Metric | Value | Secondary | Train 1T (ms) | Train NT (ms) | Pred 1T (ms) | Pred NT (ms) | Note |"
        );
        let _ = writeln!(
            out,
            "| :--- | :--- | :--- | :--- | ---: | :--- | ---: | ---: | ---: | ---: | :--- |"
        );
        for e in &report.real_models {
            let sec = match (&e.secondary_metric_name, e.secondary_metric_value) {
                (Some(n), Some(v)) => format!("{n}={v:.5}"),
                _ => "-".to_string(),
            };
            let t1 = e
                .train_1t_ms
                .map_or_else(|| "-".to_string(), |v| format!("{v:.2}"));
            let p1 = e
                .predict_1t_ms
                .map_or_else(|| "-".to_string(), |v| format!("{v:.3}"));
            let _ = writeln!(
                out,
                "| `{}` | `{}` | `{}` | `{}` | {:.5} | {} | {} | {:.2} | {} | {:.3} | {} |",
                e.dataset,
                e.task,
                e.engine,
                e.metric_name,
                e.metric_value,
                sec,
                t1,
                e.train_nt_ms,
                p1,
                e.predict_nt_ms,
                e.note
            );
        }
        out.push('\n');
    }

    if !report.real_shap.is_empty() {
        let _ = writeln!(
            out,
            "## Suite 2a: California Housing TreeSHAP Parity & Speed (`1T` & `{}T`)\n",
            report.effective_threads
        );
        let _ = writeln!(
            out,
            "| Model | Mode | Rival | Max Abs Diff | Tol | Parity | Arbor 1T (ms) | Arbor NT (ms) | Rival 1T (ms) | Rival NT (ms) | Note |"
        );
        let _ = writeln!(
            out,
            "| :--- | :--- | :--- | ---: | ---: | :---: | ---: | ---: | ---: | ---: | :--- |"
        );
        for e in &report.real_shap {
            let rnt = e
                .rival_nt_ms
                .map_or_else(|| "-".to_string(), |v| format!("{v:.3}"));
            let _ = writeln!(
                out,
                "| `{}` | `{}` | `{}` | {:.2e} | {:.0e} | {} | {:.3} | {:.3} | {:.3} | {} | {} |",
                e.model_source,
                e.mode,
                e.rival_engine,
                e.max_abs_diff,
                e.tolerance,
                if e.parity_pass { "PASS" } else { "FAIL" },
                e.arborsum_1t_ms,
                e.arborsum_nt_ms,
                e.rival_1t_ms,
                rnt,
                e.note
            );
        }
        out.push('\n');
    }

    if !report.scale_gbdt.is_empty() {
        let _ = writeln!(
            out,
            "## Suite 3: Large-Scale Synthetic GBDT Scaling (`1T` & `{}T` + Isolated Peak RSS)\n",
            report.effective_threads
        );
        let _ = writeln!(
            out,
            "| Workload | Engine | Metric | Value | Train 1T (ms) | Train NT (ms) | Pred 1T (ms) | Pred NT (ms) | RSS 1T (MiB) | RSS NT (MiB) | Note |"
        );
        let _ = writeln!(
            out,
            "| :--- | :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | :--- |"
        );
        for e in &report.scale_gbdt {
            let _ = writeln!(
                out,
                "| `{}` | `{}` | `{}` | {:.5} | {:.1} | {:.1} | {:.2} | {:.2} | {:.1} | {:.1} | {} |",
                e.workload_id,
                e.engine,
                e.metric_name,
                e.metric_value,
                e.train_1t_ms,
                e.train_nt_ms,
                e.predict_1t_ms,
                e.predict_nt_ms,
                e.peak_rss_1t_mib,
                e.peak_rss_nt_mib,
                e.note
            );
        }
        out.push('\n');
    }

    if !report.scale_det_ratios.is_empty() {
        let _ = writeln!(
            out,
            "### Suite 3 Determinism Overhead (`T_det / T_nondet`)\n"
        );
        let _ = writeln!(
            out,
            "| Workload | `T_det / T_nondet` (1T) | `T_det / T_nondet` ({}T) | `|metric_det - metric_nondet|` |",
            report.effective_threads
        );
        let _ = writeln!(out, "| :--- | ---: | ---: | ---: |");
        for r in &report.scale_det_ratios {
            let _ = writeln!(
                out,
                "| `{}` | {:.3}x | {:.3}x | {:.2e} |",
                r.workload_id,
                r.train_1t_det_over_nondet,
                r.train_nt_det_over_nondet,
                r.metric_abs_diff
            );
        }
        out.push('\n');
    }

    out
}
