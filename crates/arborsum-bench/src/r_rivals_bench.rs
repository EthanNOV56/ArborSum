//! Cross-ecosystem R forest (random forest, extra-trees, and honest forest) rival benchmarks
//! comparing `arborsum-forest` against R `ranger` (Random Forest & ExtraTrees regression /
//! classification across medium and large scaling tiers) and R `grf` (Honest `regression_forest` +
//! `SparseKernelWeights` vs `grf::get_forest_weights()`).
//!
//! `r_rivals_bench` is implemented entirely in safe Rust (`#![forbid(unsafe_code)]`) with zero
//! non-test `.unwrap()`/`.expect()`/`panic!()` calls and zero hardcoded machine paths:
//!
//! - `Rscript` discovery order: `--rscript-bin` -> `ARBORSUM_BENCH_RSCRIPT` -> `PATH` (`Rscript`).
//! - R library directory order: `--r-libs-dir` -> `ARBORSUM_BENCH_R_LIBS` (prepended to
//!   `R_LIBS_USER` on the child `Rscript` process).
//! - All input matrices and predictions are exchanged via exact IEEE-754 little-endian `f64`
//!   binary files (`readBin` / `writeBin` in R — zero CSV rounding loss), while all rival kernel
//!   timings measure pure in-process execution after warmup at matched `1T` and `NT` (`num.threads`).
//! - All test and OOB metrics (RMSE, MSE, $R^2$, multiclass accuracy) are computed in Rust using
//!   identical `f64` evaluators across ArborSum and every R rival.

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
use arborsum_core::kernels::neumaier_sum;
use arborsum_core::{CpuTopology, DEFAULT_SPIN_ITERS, WorkloadScale, Xoshiro256PlusPlus};
use serde::{Deserialize, Serialize};

use crate::env_manifest::{RunEnvironment, append_environment_markdown};
use crate::m1_bench::TopologySummary;
use crate::parity::{assert_f64_slice_bit_exact, median_f64, multiclass_accuracy_from_probs};
use crate::rivals_bench::{ENV_BENCH_RSCRIPT, RuntimeDiscoverySource, resolve_runtime_binary_with};

/// Environment variable overriding the optional isolated R package library directory (`R_LIBS_USER`).
pub const ENV_BENCH_R_LIBS: &str = "ARBORSUM_BENCH_R_LIBS";

static WORK_DIR_COUNTER: AtomicU64 = AtomicU64::new(0);

// ============================================================================
// Public Configuration & Enums
// ============================================================================

/// Suite selector for `arborsum-bench bench-r-rivals`.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "kebab-case")]
pub enum RRivalsSuite {
    /// Run both Suite 1 (`ranger`) and Suite 2 (`grf`).
    #[default]
    All,
    /// Suite 1: ArborSum (`Hist` & `Exact`) vs R `ranger` (RF & ExtraTrees, Reg & Clf, 8k & 50k).
    Ranger,
    /// Suite 2: ArborSum (`HonestConfig` + `SparseKernelWeights`) vs R `grf`.
    Grf,
}

impl RRivalsSuite {
    /// Canonical kebab-case slug.
    #[must_use]
    pub const fn slug(self) -> &'static str {
        match self {
            Self::All => "all",
            Self::Ranger => "ranger",
            Self::Grf => "grf",
        }
    }

    #[inline]
    const fn includes_ranger(self) -> bool {
        matches!(self, Self::All | Self::Ranger)
    }

    #[inline]
    const fn includes_grf(self) -> bool {
        matches!(self, Self::All | Self::Grf)
    }
}

/// Dataset scale tier for `arborsum-bench bench-r-rivals`.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "kebab-case")]
pub enum RRivalsScale {
    /// Fast smoke dimensions for CI and quick verification.
    Smoke,
    /// Standard cross-ecosystem benchmark dimensions (`8k x 16` + `50k x 20` for `ranger`, `8k x 16` for `grf`).
    #[default]
    Standard,
    /// Full scale with larger tree counts and query batches.
    Full,
}

impl RRivalsScale {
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

impl From<WorkloadScale> for RRivalsScale {
    fn from(value: WorkloadScale) -> Self {
        match value {
            WorkloadScale::Smoke => Self::Smoke,
            WorkloadScale::Standard => Self::Standard,
            WorkloadScale::Full => Self::Full,
        }
    }
}

/// Validated configuration for [`run_r_rivals_bench`] and `arborsum-bench bench-r-rivals`.
#[derive(Clone, Debug, PartialEq)]
pub struct RRivalsBenchConfig {
    /// Selected suite (`all`, `ranger`, `grf`).
    pub suite: RRivalsSuite,
    /// Scale tier (`--smoke` overrides to [`RRivalsScale::Smoke`]).
    pub scale: RRivalsScale,
    /// Explicit N-thread count (`None` auto-detects L3-coherent cores).
    pub threads: Option<usize>,
    /// Timed repeat count (`None` resolves to `1` smoke, `3` standard, `5` full; `Some(0)` rejected).
    pub repeats: Option<usize>,
    /// Busy-wait spin iterations for ArborSum [`ThreadPool`].
    pub spin_iters: u32,
    /// Master deterministic PRNG seed.
    pub seed: u64,
    /// Fast smoke override.
    pub smoke: bool,
    /// Explicit `Rscript` executable override (`--rscript-bin`).
    pub rscript_bin: Option<PathBuf>,
    /// Explicit R library directory override (`--r-libs-dir`, sets `R_LIBS_USER`).
    pub r_libs_dir: Option<PathBuf>,
    /// Explicit override for `tools/rival_r_driver.R`.
    pub driver_script: Option<PathBuf>,
    /// Optional persistent working directory (auto-cleaned temp dir when `None`).
    pub work_dir: Option<PathBuf>,
}

impl Default for RRivalsBenchConfig {
    fn default() -> Self {
        Self {
            suite: RRivalsSuite::All,
            scale: RRivalsScale::Standard,
            threads: None,
            repeats: None,
            spin_iters: DEFAULT_SPIN_ITERS,
            seed: 42,
            smoke: false,
            rscript_bin: None,
            r_libs_dir: None,
            driver_script: None,
            work_dir: None,
        }
    }
}

impl RRivalsBenchConfig {
    /// Effective scale tier (`Smoke` whenever `self.smoke` is set).
    #[must_use]
    pub const fn effective_scale(&self) -> RRivalsScale {
        if self.smoke {
            RRivalsScale::Smoke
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
                RRivalsScale::Smoke => 1,
                RRivalsScale::Standard => 3,
                RRivalsScale::Full => 5,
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

// ============================================================================
// Portable R Discovery Helpers (Zero Hardcoded Machine Paths)
// ============================================================================

/// Resolves an optional R library directory with strict precedence:
/// CLI flag (`--r-libs-dir`) -> environment variable (`ARBORSUM_BENCH_R_LIBS`) -> `NotFound`.
#[must_use]
pub fn resolve_r_libs_dir_with(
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

fn resolve_r_driver_script(override_path: Option<&Path>) -> arborsum::Result<PathBuf> {
    if let Some(p) = override_path {
        if p.is_file() {
            return Ok(p.to_path_buf());
        }
        return Err(ArborError::Io {
            context: "bench_r_rivals::resolve_r_driver_script",
            message: format!("R driver script '{}' does not exist", p.display()),
        });
    }

    let manifest_candidate = PathBuf::from(env!("CARGO_MANIFEST_DIR"))
        .join("tools")
        .join("rival_r_driver.R");
    if manifest_candidate.is_file() {
        return Ok(manifest_candidate);
    }

    let rel_candidate = PathBuf::from("crates")
        .join("arborsum-bench")
        .join("tools")
        .join("rival_r_driver.R");
    if rel_candidate.is_file() {
        return Ok(rel_candidate);
    }

    Err(ArborError::Io {
        context: "bench_r_rivals::resolve_r_driver_script",
        message: "unable to locate tools/rival_r_driver.R; pass --driver-script <PATH>".to_string(),
    })
}

fn build_r_libs_user_env(r_libs_dir: &Path, existing_r_libs_user: Option<&OsStr>) -> String {
    let mut paths = vec![r_libs_dir.to_path_buf()];
    if let Some(existing) = existing_r_libs_user {
        for p in env::split_paths(existing) {
            if !p.as_os_str().is_empty() && p != r_libs_dir {
                paths.push(p);
            }
        }
    }
    env::join_paths(&paths)
        .map(|s| s.to_string_lossy().into_owned())
        .unwrap_or_else(|_| r_libs_dir.display().to_string())
}

// ============================================================================
// Structured Report Types (JSON + GFM Markdown)
// ============================================================================

/// Suite 1: ArborSum (`Hist` & `Exact`) vs R `ranger` accuracy, OOB, and `1T`/`NT` speed entry.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct RRivalsRangerEntry {
    /// Dataset tier slug (`"standard-8k"`, `"large-50k"`, etc.).
    pub dataset_tier: String,
    /// Training row count.
    pub n_train: usize,
    /// Held-out test row count.
    pub n_test: usize,
    /// Feature column count.
    pub n_cols: usize,
    /// Number of trees in the forest.
    pub n_trees: u32,
    /// Model case (`"rf-reg"`, `"rf-clf"`, `"et-reg"`, `"et-clf"`).
    pub case_id: String,
    /// Engine label (`"arborsum-hist"`, `"arborsum-exact"`, `"ranger"`).
    pub engine: String,
    /// Metric name (`"rmse"` or `"accuracy"`).
    pub metric_name: String,
    /// Whether higher metric is better (`false` for RMSE, `true` for Accuracy).
    pub higher_is_better: bool,
    /// Held-out test metric value.
    pub test_metric: f64,
    /// Out-of-Bag metric value evaluated on identical finite OOB rows.
    pub oob_metric: f64,
    /// Number of training rows with valid finite OOB predictions.
    pub oob_valid_rows: usize,
    /// Relative test metric delta vs `ranger`: `(self - ranger) / |ranger| * 100.0`.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub test_delta_vs_ranger_pct: Option<f64>,
    /// 1-thread median fit wall time (ms).
    pub train_1t_ms: f64,
    /// N-thread median fit wall time (ms).
    pub train_nt_ms: f64,
    /// 1-thread median test predict wall time (ms).
    pub predict_1t_ms: f64,
    /// N-thread median test predict wall time (ms).
    pub predict_nt_ms: f64,
    /// `ranger_train_1t_ms / self.train_1t_ms` (`> 1.0` means ArborSum is faster).
    #[serde(skip_serializing_if = "Option::is_none")]
    pub train_1t_speedup_vs_ranger: Option<f64>,
    /// `ranger_train_nt_ms / self.train_nt_ms` (`> 1.0` means ArborSum is faster).
    #[serde(skip_serializing_if = "Option::is_none")]
    pub train_nt_speedup_vs_ranger: Option<f64>,
    /// `ranger_predict_nt_ms / self.predict_nt_ms` (`> 1.0` means ArborSum is faster).
    #[serde(skip_serializing_if = "Option::is_none")]
    pub predict_nt_speedup_vs_ranger: Option<f64>,
    /// Additional context note.
    pub note: String,
}

/// Suite 2a: Honest Regression Forest accuracy, OOB MSE, and `1T`/`NT` speed vs R `grf`.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct RRivalsGrfHonestEntry {
    /// Engine label (`"arborsum-honest-hist"`, `"arborsum-honest-exact"`, `"grf"`).
    pub engine: String,
    /// Training row count.
    pub n_train: usize,
    /// Held-out test row count.
    pub n_test: usize,
    /// Feature column count.
    pub n_cols: usize,
    /// Number of trees in the honest forest.
    pub n_trees: u32,
    /// Held-out test RMSE.
    pub test_rmse: f64,
    /// Out-of-Bag MSE evaluated on valid finite OOB rows.
    pub oob_mse: f64,
    /// Out-of-Bag $R^2$ evaluated on valid finite OOB rows.
    pub oob_r2: f64,
    /// Number of training rows with valid finite OOB predictions.
    pub oob_valid_rows: usize,
    /// 1-thread median fit wall time (ms).
    pub train_1t_ms: f64,
    /// N-thread median fit wall time (ms).
    pub train_nt_ms: f64,
    /// 1-thread median test predict wall time (ms).
    pub predict_1t_ms: f64,
    /// N-thread median test predict wall time (ms).
    pub predict_nt_ms: f64,
    /// `grf_train_1t_ms / self.train_1t_ms`.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub train_1t_speedup_vs_grf: Option<f64>,
    /// `grf_train_nt_ms / self.train_nt_ms`.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub train_nt_speedup_vs_grf: Option<f64>,
    /// `grf_predict_nt_ms / self.predict_nt_ms`.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub predict_nt_speedup_vs_grf: Option<f64>,
    /// Additional context note.
    pub note: String,
}

/// Suite 2b: Sparse forest kernel weight extraction throughput & CSR memory vs `grf::get_forest_weights()`.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct RRivalsKernelWeightsEntry {
    /// Engine label (`"arborsum-honest-hist"`, `"arborsum-honest-exact"`, `"grf"`).
    pub engine: String,
    /// Sparse matrix format (`"SparseKernelWeights (CSR)"` or `"Matrix::dgCMatrix (CSC)"`).
    pub storage_format: String,
    /// Training row count (`n_cols` of weight matrix).
    pub n_train_rows: usize,
    /// Query row count (`n_rows` of weight matrix).
    pub n_query_rows: usize,
    /// Number of trees in the forest.
    pub n_trees: u32,
    /// Total non-zero weight entries across all query rows.
    pub nnz: usize,
    /// Mean non-zero entries per query row (`nnz / n_query_rows`).
    pub avg_nnz_per_query: f64,
    /// Exact sparse matrix structural payload bytes (`indptr/indices/values` or `p/i/x`).
    pub csr_payload_bytes: usize,
    /// Auxiliary memory bytes (`ForestLeafMembership` bytes for ArborSum; R `object.size` for `grf`).
    pub aux_bytes: usize,
    /// 1-thread median kernel-weight extraction wall time (ms).
    pub extract_1t_ms: f64,
    /// N-thread median kernel-weight extraction wall time (ms).
    pub extract_nt_ms: f64,
    /// 1-thread query throughput (`kQueries / s`).
    pub kqueries_per_sec_1t: f64,
    /// N-thread query throughput (`kQueries / s`).
    pub kqueries_per_sec_nt: f64,
    /// `grf_extract_1t_ms / self.extract_1t_ms`.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub extract_1t_speedup_vs_grf: Option<f64>,
    /// `grf_extract_nt_ms / self.extract_nt_ms`.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub extract_nt_speedup_vs_grf: Option<f64>,
    /// Maximum row-sum conservation residual `max_q |sum_i alpha_{q,i} - 1.0|`.
    pub max_row_sum_err: f64,
    /// Linear smoother identity check `max_q |sum_i alpha_{q,i} * y_i - pred(x_q)|`.
    pub weight_pred_max_diff: f64,
    /// Whether `1T == NT` kernel weights are bit-identical (`0` ULP) for ArborSum.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub zero_ulp_1t_vs_nt: Option<bool>,
    /// Additional context note.
    pub note: String,
}

/// Top-level structured report emitted by `arborsum-bench bench-r-rivals`.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct RRivalsBenchReport {
    /// Workspace version (`arborsum::VERSION`).
    pub arborsum_version: String,
    /// Selected suite slug (`"all"`, `"ranger"`, `"grf"`).
    pub suite: String,
    /// Effective scale slug (`"smoke"`, `"standard"`, `"full"`).
    pub scale: String,
    /// Whether `--smoke` was active.
    pub smoke: bool,
    /// Effective N-thread count.
    pub effective_threads: usize,
    /// Effective repeat count.
    pub repeats: usize,
    /// Master PRNG seed.
    pub seed: u64,
    /// `Rscript` discovery source.
    pub rscript_discovery: RuntimeDiscoverySource,
    /// `R_LIBS_USER` directory discovery source.
    pub r_libs_discovery: RuntimeDiscoverySource,
    /// Detected R and package versions (`R`, `jsonlite`, `Matrix`, `ranger`, `grf`).
    pub rival_versions: BTreeMap<String, String>,
    /// Host CPU topology snapshot.
    pub topology: TopologySummary,
    /// Runtime hardware, toolchain, and Git provenance manifest.
    #[serde(default)]
    pub environment: RunEnvironment,
    /// Suite 1: ArborSum vs `ranger` entries across all dataset tiers.
    pub ranger: Vec<RRivalsRangerEntry>,
    /// Suite 2a: Honest Regression Forest vs `grf` entries.
    pub grf_honest: Vec<RRivalsGrfHonestEntry>,
    /// Suite 2b: `SparseKernelWeights` vs `grf::get_forest_weights()` entries.
    pub grf_kernel_weights: Vec<RRivalsKernelWeightsEntry>,
}

// ============================================================================
// Binary I/O, Timing, Evaluation, and TempDir Helpers
// ============================================================================

struct TempWorkDir {
    path: PathBuf,
    cleanup: bool,
}

impl TempWorkDir {
    fn acquire(explicit: Option<&Path>) -> arborsum::Result<Self> {
        if let Some(p) = explicit {
            fs::create_dir_all(p).map_err(|err| ArborError::Io {
                context: "bench_r_rivals::work_dir",
                message: format!("failed creating work dir '{}': {err}", p.display()),
            })?;
            return Ok(Self {
                path: p.to_path_buf(),
                cleanup: false,
            });
        }
        let id = WORK_DIR_COUNTER.fetch_add(1, Ordering::Relaxed);
        let pid = std::process::id();
        let path = env::temp_dir().join(format!("arborsum_r_rivals_{pid}_{id}"));
        fs::create_dir_all(&path).map_err(|err| ArborError::Io {
            context: "bench_r_rivals::work_dir",
            message: format!("failed creating temp dir '{}': {err}", path.display()),
        })?;
        Ok(Self {
            path,
            cleanup: true,
        })
    }
}

impl Drop for TempWorkDir {
    fn drop(&mut self) {
        if self.cleanup {
            let _ = fs::remove_dir_all(&self.path);
        }
    }
}

fn write_f32_as_f64_bin(path: &Path, data: &[f32]) -> arborsum::Result<String> {
    let mut bytes = Vec::with_capacity(data.len() * 8);
    for &v in data {
        bytes.extend_from_slice(&f64::from(v).to_le_bytes());
    }
    fs::write(path, bytes).map_err(|err| ArborError::Io {
        context: "bench_r_rivals::write_f32_as_f64_bin",
        message: format!("failed writing '{}': {err}", path.display()),
    })?;
    Ok(path.display().to_string())
}

fn read_f64_bin(path: &str, expected_len: usize) -> arborsum::Result<Vec<f64>> {
    let bytes = fs::read(path).map_err(|err| ArborError::Io {
        context: "bench_r_rivals::read_f64_bin",
        message: format!("failed reading '{path}': {err}"),
    })?;
    let expected_bytes = expected_len * 8;
    if bytes.len() != expected_bytes {
        return Err(ArborError::ShapeMismatch {
            context: "bench_r_rivals::read_f64_bin",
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

#[inline]
fn safe_ratio(num: f64, den: f64) -> f64 {
    if den > 0.0 && num.is_finite() && den.is_finite() {
        num / den
    } else {
        0.0
    }
}

fn eval_oob_regression(
    targets: &[f32],
    oob_preds: &[f64],
) -> arborsum::Result<(f64, f64, f64, usize)> {
    if targets.len() != oob_preds.len() {
        return Err(ArborError::ShapeMismatch {
            context: "bench_r_rivals::eval_oob_regression",
            expected: targets.len(),
            actual: oob_preds.len(),
        });
    }
    let mut valid = 0usize;
    let mut sq_errs = Vec::with_capacity(targets.len());
    let mut valid_ys = Vec::with_capacity(targets.len());
    for (&y, &p) in targets.iter().zip(oob_preds.iter()) {
        if p.is_finite() {
            let yf = f64::from(y);
            let d = p - yf;
            sq_errs.push(d * d);
            valid_ys.push(yf);
            valid += 1;
        }
    }
    if valid == 0 {
        return Ok((f64::NAN, f64::NAN, f64::NAN, 0));
    }
    let mse = neumaier_sum(&sq_errs)? / (valid as f64);
    let rmse = mse.sqrt();
    let mean_y = neumaier_sum(&valid_ys)? / (valid as f64);
    let tot_sq: Vec<f64> = valid_ys
        .iter()
        .map(|&y| {
            let d = y - mean_y;
            d * d
        })
        .collect();
    let var_y = neumaier_sum(&tot_sq)? / (valid as f64);
    let r2 = if var_y > 0.0 {
        1.0 - mse / var_y
    } else if mse == 0.0 {
        1.0
    } else {
        0.0
    };
    Ok((rmse, mse, r2, valid))
}

fn eval_oob_multiclass_accuracy(
    targets: &[f32],
    oob_probs: &[f64],
    num_classes: usize,
) -> arborsum::Result<(f64, usize)> {
    let expected = targets.len() * num_classes;
    if oob_probs.len() != expected {
        return Err(ArborError::ShapeMismatch {
            context: "bench_r_rivals::eval_oob_multiclass_accuracy",
            expected,
            actual: oob_probs.len(),
        });
    }
    let mut valid = 0usize;
    let mut correct = 0usize;
    for (r, &y) in targets.iter().enumerate() {
        let row = &oob_probs[r * num_classes..(r + 1) * num_classes];
        if !row.iter().all(|v| v.is_finite()) {
            continue;
        }
        valid += 1;
        let mut best_k = 0usize;
        let mut best_p = f64::NEG_INFINITY;
        for (k, &p) in row.iter().enumerate() {
            if p > best_p {
                best_p = p;
                best_k = k;
            }
        }
        if best_k == (y as usize) {
            correct += 1;
        }
    }
    if valid == 0 {
        return Ok((f64::NAN, 0));
    }
    Ok((correct as f64 / valid as f64, valid))
}

fn sparse_kernel_weights_bytes(kw: &SparseKernelWeights) -> usize {
    std::mem::size_of_val(kw.indptr())
        + std::mem::size_of_val(kw.indices())
        + std::mem::size_of_val(kw.values())
}

fn leaf_membership_bytes(mem: &ForestLeafMembership) -> usize {
    std::mem::size_of_val(mem.tree_leaf_offsets())
        + std::mem::size_of_val(mem.leaf_indptr())
        + std::mem::size_of_val(mem.train_indices())
        + std::mem::size_of_val(mem.leaf_weights())
}

// ============================================================================
// Deterministic Synthetic Forest Datasets
// ============================================================================

struct ForestDatasetSplit {
    tier: String,
    n_train: usize,
    n_test: usize,
    n_cols: usize,
    n_trees: u32,
    max_depth: u32,
    min_samples_leaf: u32,
    x_train: Vec<f32>,
    x_test: Vec<f32>,
    y_reg_train: Vec<f32>,
    y_reg_test: Vec<f32>,
    y_cls_train: Vec<f32>,
    y_cls_test: Vec<f32>,
}

#[allow(clippy::too_many_arguments)]
fn generate_forest_split(
    tier: &str,
    n_train: usize,
    n_test: usize,
    n_cols: usize,
    n_trees: u32,
    max_depth: u32,
    min_samples_leaf: u32,
    seed: u64,
) -> ForestDatasetSplit {
    let n_total = n_train + n_test;
    let mut rng = Xoshiro256PlusPlus::from_seed(seed);
    let mut x_all = vec![0.0_f32; n_total * n_cols];
    let mut y_reg = vec![0.0_f32; n_total];
    let mut y_cls = vec![0.0_f32; n_total];

    for r in 0..n_total {
        let base = r * n_cols;
        let mut s = 0.0_f64;
        for c in 0..n_cols {
            let v = (rng.next_f64() - 0.5) * 4.0;
            x_all[base + c] = v as f32;
            match c {
                0 => s += 1.8 * v + 0.35 * v * v,
                1 => s -= 1.4 * v,
                2 => s += 0.9 * v.sin(),
                3 => s -= 0.7 * v,
                4 => s += 0.5 * v,
                5 => s -= 0.4 * v,
                _ => {}
            }
        }
        let x0 = f64::from(x_all[base]);
        let x1 = f64::from(x_all[base + 1]);
        s += 0.35 * x0 * x1;
        let noise = (rng.next_f64() - 0.5) * 0.6;
        let y = s + noise;
        y_reg[r] = y as f32;
        y_cls[r] = if y < -1.2 {
            0.0
        } else if y < 0.2 {
            1.0
        } else if y < 1.6 {
            2.0
        } else {
            3.0
        };
    }

    let split_x = n_train * n_cols;
    ForestDatasetSplit {
        tier: tier.to_string(),
        n_train,
        n_test,
        n_cols,
        n_trees,
        max_depth,
        min_samples_leaf,
        x_train: x_all[..split_x].to_vec(),
        x_test: x_all[split_x..].to_vec(),
        y_reg_train: y_reg[..n_train].to_vec(),
        y_reg_test: y_reg[n_train..].to_vec(),
        y_cls_train: y_cls[..n_train].to_vec(),
        y_cls_test: y_cls[n_train..].to_vec(),
    }
}

struct GrfDatasetSplit {
    n_train: usize,
    n_test: usize,
    n_query: usize,
    n_cols: usize,
    n_trees: u32,
    min_node_size: u32,
    sample_fraction: f64,
    honesty_fraction: f64,
    x_train: Vec<f32>,
    y_train: Vec<f32>,
    x_test: Vec<f32>,
    y_test: Vec<f32>,
    x_query: Vec<f32>,
}

fn generate_grf_split(
    n_train: usize,
    n_test: usize,
    n_query: usize,
    n_cols: usize,
    n_trees: u32,
    min_node_size: u32,
    seed: u64,
) -> GrfDatasetSplit {
    let split = generate_forest_split(
        "grf-honest",
        n_train,
        n_test + n_query,
        n_cols,
        n_trees,
        0,
        min_node_size,
        seed,
    );
    let te_end = n_test * n_cols;
    let q_end = (n_test + n_query) * n_cols;
    GrfDatasetSplit {
        n_train,
        n_test,
        n_query,
        n_cols,
        n_trees,
        min_node_size,
        sample_fraction: 0.5,
        honesty_fraction: 0.5,
        x_train: split.x_train,
        y_train: split.y_reg_train,
        x_test: split.x_test[..te_end].to_vec(),
        y_test: split.y_reg_test[..n_test].to_vec(),
        x_query: split.x_test[te_end..q_end].to_vec(),
    }
}

// ============================================================================
// R Driver Request / Response Wire Protocol
// ============================================================================

#[derive(Serialize)]
struct RDriverRequest {
    work_dir: String,
    threads_nt: usize,
    warmups: usize,
    repeats: usize,
    seed: u64,
    #[serde(skip_serializing_if = "Option::is_none")]
    ranger: Option<RDriverRangerReq>,
    #[serde(skip_serializing_if = "Option::is_none")]
    grf: Option<RDriverGrfReq>,
}

#[derive(Serialize)]
struct RDriverRangerReq {
    datasets: Vec<RDriverRangerDatasetReq>,
}

#[derive(Serialize)]
struct RDriverRangerDatasetReq {
    dataset_tier: String,
    n_train: usize,
    n_test: usize,
    n_cols: usize,
    n_trees: u32,
    max_depth: u32,
    min_samples_leaf: u32,
    mtry: usize,
    n_classes: usize,
    x_train_f64: String,
    x_test_f64: String,
    y_reg_train_f64: String,
    y_cls_train_f64: String,
}

#[derive(Serialize)]
struct RDriverGrfReq {
    n_train: usize,
    n_test: usize,
    n_query: usize,
    n_cols: usize,
    n_trees: u32,
    mtry: usize,
    min_node_size: u32,
    sample_fraction: f64,
    honesty_fraction: f64,
    x_train_f64: String,
    y_train_f64: String,
    x_test_f64: String,
    x_query_f64: String,
}

#[derive(Deserialize)]
struct RDriverResponse {
    versions: BTreeMap<String, String>,
    #[serde(default)]
    ranger: Option<RDriverRangerResp>,
    #[serde(default)]
    grf: Option<RDriverGrfResp>,
}

#[derive(Deserialize)]
struct RDriverRangerResp {
    entries: Vec<RDriverRangerEntryResp>,
}

#[derive(Deserialize)]
struct RDriverRangerEntryResp {
    dataset_tier: String,
    case_id: String,
    train_1t_ms: f64,
    train_nt_ms: f64,
    predict_1t_ms: f64,
    predict_nt_ms: f64,
    test_pred_path: String,
    oob_pred_path: String,
}

#[derive(Deserialize)]
struct RDriverGrfResp {
    train_1t_ms: f64,
    train_nt_ms: f64,
    predict_1t_ms: f64,
    predict_nt_ms: f64,
    test_pred_path: String,
    oob_pred_path: String,
    weights_1t_ms: f64,
    weights_nt_ms: f64,
    weights_nnz: usize,
    csr_payload_bytes: f64,
    r_object_size_bytes: f64,
    storage_class: String,
    max_row_sum_err: f64,
    weight_pred_max_diff: f64,
}

// ============================================================================
// Suite 1: ArborSum (Hist & Exact) vs R `ranger`
// ============================================================================

#[allow(clippy::too_many_arguments)]
fn evaluate_ranger_suite(
    datasets: &[ForestDatasetSplit],
    warmups: usize,
    repeats: usize,
    seed: u64,
    pool_1t: &ThreadPool,
    pool_nt: &ThreadPool,
    rival: Option<&RDriverRangerResp>,
) -> arborsum::Result<Vec<RRivalsRangerEntry>> {
    let n_threads = pool_nt.num_threads();
    let mut entries = Vec::with_capacity(datasets.len() * 10);

    for ds in datasets {
        let rm_tr = RowMajorView::try_new(&ds.x_train, ds.n_train, ds.n_cols)?;
        let rm_te = RowMajorView::try_new(&ds.x_test, ds.n_test, ds.n_cols)?;
        let reg_targets = EvalTargets::new(&ds.y_reg_test);

        let find_rival = |case_id: &str| -> Option<&RDriverRangerEntryResp> {
            rival.and_then(|r| {
                r.entries
                    .iter()
                    .find(|e| e.dataset_tier == ds.tier && e.case_id == case_id)
            })
        };

        // Track ranger baselines per case for speedup/delta annotation.
        let mut ranger_baselines: BTreeMap<String, (f64, f64, f64, f64)> = BTreeMap::new();
        let tier_start_idx = entries.len();

        // 1. RandomForestRegressor (Histogram & Exact vs ranger variance)
        for (eng_label, strat) in [
            ("arborsum-hist", SplitStrategy::Histogram),
            ("arborsum-exact", SplitStrategy::Exact),
        ] {
            let base = RandomForestConfig::default()
                .with_n_trees(ds.n_trees)
                .with_split_strategy(strat)
                .with_max_depth(ds.max_depth)
                .with_min_samples_leaf(ds.min_samples_leaf)
                .with_max_features(MaxFeatures::Sqrt)
                .with_bootstrap(true)
                .with_oob_score(true)
                .with_seed(seed);
            let rf1 = RandomForestRegressor::new(base.with_threads(1))?;
            let rfnt = RandomForestRegressor::new(base.with_threads(n_threads))?;

            let t1 = time_median_ms(warmups, repeats, || {
                let m = rf1.fit_row_major_f32(rm_tr, &ds.y_reg_train)?;
                black_box(m.ensemble().num_trees());
                Ok(())
            })?;
            let mut fitted = None;
            let tnt = time_median_ms(warmups, repeats, || {
                let m = rfnt.fit_row_major_f32(rm_tr, &ds.y_reg_train)?;
                black_box(m.ensemble().num_trees());
                fitted = Some(m);
                Ok(())
            })?;
            let m = fitted.ok_or_else(|| ArborError::InvalidData {
                context: "bench_r_rivals::ranger",
                reason: "missing fitted rf-reg".to_string(),
            })?;
            let mut out = vec![0.0_f64; ds.n_test];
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
            let test_rmse = Rmse.evaluate(&out, &reg_targets, pool_1t)?;
            let oob_preds = m.oob_predictions().ok_or_else(|| ArborError::InvalidData {
                context: "bench_r_rivals::ranger",
                reason: "missing OOB predictions on rf-reg".to_string(),
            })?;
            let (oob_rmse, _, _, oob_valid) = eval_oob_regression(&ds.y_reg_train, oob_preds)?;
            entries.push(RRivalsRangerEntry {
                dataset_tier: ds.tier.clone(),
                n_train: ds.n_train,
                n_test: ds.n_test,
                n_cols: ds.n_cols,
                n_trees: ds.n_trees,
                case_id: "rf-reg".to_string(),
                engine: eng_label.to_string(),
                metric_name: "rmse".to_string(),
                higher_is_better: false,
                test_metric: test_rmse,
                oob_metric: oob_rmse,
                oob_valid_rows: oob_valid,
                test_delta_vs_ranger_pct: None,
                train_1t_ms: t1,
                train_nt_ms: tnt,
                predict_1t_ms: p1,
                predict_nt_ms: pnt,
                train_1t_speedup_vs_ranger: None,
                train_nt_speedup_vs_ranger: None,
                predict_nt_speedup_vs_ranger: None,
                note: "bootstrap=true, mtry=sqrt".to_string(),
            });
        }
        if let Some(rv) = find_rival("rf-reg") {
            let test_preds = read_f64_bin(&rv.test_pred_path, ds.n_test)?;
            let oob_preds = read_f64_bin(&rv.oob_pred_path, ds.n_train)?;
            let test_rmse = Rmse.evaluate(&test_preds, &reg_targets, pool_1t)?;
            let (oob_rmse, _, _, oob_valid) = eval_oob_regression(&ds.y_reg_train, &oob_preds)?;
            ranger_baselines.insert(
                "rf-reg".to_string(),
                (test_rmse, rv.train_1t_ms, rv.train_nt_ms, rv.predict_nt_ms),
            );
            entries.push(RRivalsRangerEntry {
                dataset_tier: ds.tier.clone(),
                n_train: ds.n_train,
                n_test: ds.n_test,
                n_cols: ds.n_cols,
                n_trees: ds.n_trees,
                case_id: "rf-reg".to_string(),
                engine: "ranger".to_string(),
                metric_name: "rmse".to_string(),
                higher_is_better: false,
                test_metric: test_rmse,
                oob_metric: oob_rmse,
                oob_valid_rows: oob_valid,
                test_delta_vs_ranger_pct: Some(0.0),
                train_1t_ms: rv.train_1t_ms,
                train_nt_ms: rv.train_nt_ms,
                predict_1t_ms: rv.predict_1t_ms,
                predict_nt_ms: rv.predict_nt_ms,
                train_1t_speedup_vs_ranger: Some(1.0),
                train_nt_speedup_vs_ranger: Some(1.0),
                predict_nt_speedup_vs_ranger: Some(1.0),
                note: "splitrule=variance".to_string(),
            });
        }

        // 2. RandomForestClassifier (Histogram & Exact vs ranger gini probability forest)
        for (eng_label, strat) in [
            ("arborsum-hist", SplitStrategy::Histogram),
            ("arborsum-exact", SplitStrategy::Exact),
        ] {
            let base = RandomForestConfig::default()
                .with_n_trees(ds.n_trees)
                .with_split_strategy(strat)
                .with_max_depth(ds.max_depth)
                .with_min_samples_leaf(ds.min_samples_leaf)
                .with_max_features(MaxFeatures::Sqrt)
                .with_bootstrap(true)
                .with_oob_score(true)
                .with_seed(seed);
            let rf1 =
                RandomForestClassifier::new(base.with_threads(1), ClassificationCriterion::Gini)?;
            let rfnt = RandomForestClassifier::new(
                base.with_threads(n_threads),
                ClassificationCriterion::Gini,
            )?;

            let t1 = time_median_ms(warmups, repeats, || {
                let m = rf1.fit_row_major_f32(rm_tr, &ds.y_cls_train)?;
                black_box(m.ensemble().num_trees());
                Ok(())
            })?;
            let mut fitted = None;
            let tnt = time_median_ms(warmups, repeats, || {
                let m = rfnt.fit_row_major_f32(rm_tr, &ds.y_cls_train)?;
                black_box(m.ensemble().num_trees());
                fitted = Some(m);
                Ok(())
            })?;
            let m = fitted.ok_or_else(|| ArborError::InvalidData {
                context: "bench_r_rivals::ranger",
                reason: "missing fitted rf-clf".to_string(),
            })?;
            let mut out = vec![0.0_f64; ds.n_test * 4];
            let p1 = time_median_ms(warmups, repeats, || {
                m.predict_proba_block_into(RowBlockView::from(rm_te), &mut out, pool_1t)?;
                black_box(&out);
                Ok(())
            })?;
            let pnt = time_median_ms(warmups, repeats, || {
                m.predict_proba_block_into(RowBlockView::from(rm_te), &mut out, pool_nt)?;
                black_box(&out);
                Ok(())
            })?;
            let test_acc = multiclass_accuracy_from_probs(&ds.y_cls_test, &out, 4)?;
            let oob_probs = m
                .oob_decision_function()
                .ok_or_else(|| ArborError::InvalidData {
                    context: "bench_r_rivals::ranger",
                    reason: "missing OOB decision function on rf-clf".to_string(),
                })?;
            let (oob_acc, oob_valid) = eval_oob_multiclass_accuracy(&ds.y_cls_train, oob_probs, 4)?;
            entries.push(RRivalsRangerEntry {
                dataset_tier: ds.tier.clone(),
                n_train: ds.n_train,
                n_test: ds.n_test,
                n_cols: ds.n_cols,
                n_trees: ds.n_trees,
                case_id: "rf-clf".to_string(),
                engine: eng_label.to_string(),
                metric_name: "accuracy".to_string(),
                higher_is_better: true,
                test_metric: test_acc,
                oob_metric: oob_acc,
                oob_valid_rows: oob_valid,
                test_delta_vs_ranger_pct: None,
                train_1t_ms: t1,
                train_nt_ms: tnt,
                predict_1t_ms: p1,
                predict_nt_ms: pnt,
                train_1t_speedup_vs_ranger: None,
                train_nt_speedup_vs_ranger: None,
                predict_nt_speedup_vs_ranger: None,
                note: "gini, K=4, soft-voting".to_string(),
            });
        }
        if let Some(rv) = find_rival("rf-clf") {
            let test_probs = read_f64_bin(&rv.test_pred_path, ds.n_test * 4)?;
            let oob_probs = read_f64_bin(&rv.oob_pred_path, ds.n_train * 4)?;
            let test_acc = multiclass_accuracy_from_probs(&ds.y_cls_test, &test_probs, 4)?;
            let (oob_acc, oob_valid) =
                eval_oob_multiclass_accuracy(&ds.y_cls_train, &oob_probs, 4)?;
            ranger_baselines.insert(
                "rf-clf".to_string(),
                (test_acc, rv.train_1t_ms, rv.train_nt_ms, rv.predict_nt_ms),
            );
            entries.push(RRivalsRangerEntry {
                dataset_tier: ds.tier.clone(),
                n_train: ds.n_train,
                n_test: ds.n_test,
                n_cols: ds.n_cols,
                n_trees: ds.n_trees,
                case_id: "rf-clf".to_string(),
                engine: "ranger".to_string(),
                metric_name: "accuracy".to_string(),
                higher_is_better: true,
                test_metric: test_acc,
                oob_metric: oob_acc,
                oob_valid_rows: oob_valid,
                test_delta_vs_ranger_pct: Some(0.0),
                train_1t_ms: rv.train_1t_ms,
                train_nt_ms: rv.train_nt_ms,
                predict_1t_ms: rv.predict_1t_ms,
                predict_nt_ms: rv.predict_nt_ms,
                train_1t_speedup_vs_ranger: Some(1.0),
                train_nt_speedup_vs_ranger: Some(1.0),
                predict_nt_speedup_vs_ranger: Some(1.0),
                note: "splitrule=gini, probability=TRUE".to_string(),
            });
        }

        // 3. ExtraTreesRegressor (Histogram & Exact vs ranger extratrees)
        for (eng_label, strat) in [
            ("arborsum-hist", SplitStrategy::Histogram),
            ("arborsum-exact", SplitStrategy::Exact),
        ] {
            let base = ExtraTreesConfig::default()
                .with_n_trees(ds.n_trees)
                .with_split_strategy(strat)
                .with_max_depth(ds.max_depth)
                .with_min_samples_leaf(ds.min_samples_leaf)
                .with_max_features(MaxFeatures::Sqrt)
                .with_bootstrap(true)
                .with_oob_score(true)
                .with_n_random_splits(1)
                .with_seed(seed);
            let et1 = ExtraTreesRegressor::new(base.with_threads(1))?;
            let etnt = ExtraTreesRegressor::new(base.with_threads(n_threads))?;

            let t1 = time_median_ms(warmups, repeats, || {
                let m = et1.fit_row_major_f32(rm_tr, &ds.y_reg_train)?;
                black_box(m.ensemble().num_trees());
                Ok(())
            })?;
            let mut fitted = None;
            let tnt = time_median_ms(warmups, repeats, || {
                let m = etnt.fit_row_major_f32(rm_tr, &ds.y_reg_train)?;
                black_box(m.ensemble().num_trees());
                fitted = Some(m);
                Ok(())
            })?;
            let m = fitted.ok_or_else(|| ArborError::InvalidData {
                context: "bench_r_rivals::ranger",
                reason: "missing fitted et-reg".to_string(),
            })?;
            let mut out = vec![0.0_f64; ds.n_test];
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
            let test_rmse = Rmse.evaluate(&out, &reg_targets, pool_1t)?;
            let oob_preds = m.oob_predictions().ok_or_else(|| ArborError::InvalidData {
                context: "bench_r_rivals::ranger",
                reason: "missing OOB predictions on et-reg".to_string(),
            })?;
            let (oob_rmse, _, _, oob_valid) = eval_oob_regression(&ds.y_reg_train, oob_preds)?;
            entries.push(RRivalsRangerEntry {
                dataset_tier: ds.tier.clone(),
                n_train: ds.n_train,
                n_test: ds.n_test,
                n_cols: ds.n_cols,
                n_trees: ds.n_trees,
                case_id: "et-reg".to_string(),
                engine: eng_label.to_string(),
                metric_name: "rmse".to_string(),
                higher_is_better: false,
                test_metric: test_rmse,
                oob_metric: oob_rmse,
                oob_valid_rows: oob_valid,
                test_delta_vs_ranger_pct: None,
                train_1t_ms: t1,
                train_nt_ms: tnt,
                predict_1t_ms: p1,
                predict_nt_ms: pnt,
                train_1t_speedup_vs_ranger: None,
                train_nt_speedup_vs_ranger: None,
                predict_nt_speedup_vs_ranger: None,
                note: "n_random_splits=1, bootstrap=true".to_string(),
            });
        }
        if let Some(rv) = find_rival("et-reg") {
            let test_preds = read_f64_bin(&rv.test_pred_path, ds.n_test)?;
            let oob_preds = read_f64_bin(&rv.oob_pred_path, ds.n_train)?;
            let test_rmse = Rmse.evaluate(&test_preds, &reg_targets, pool_1t)?;
            let (oob_rmse, _, _, oob_valid) = eval_oob_regression(&ds.y_reg_train, &oob_preds)?;
            ranger_baselines.insert(
                "et-reg".to_string(),
                (test_rmse, rv.train_1t_ms, rv.train_nt_ms, rv.predict_nt_ms),
            );
            entries.push(RRivalsRangerEntry {
                dataset_tier: ds.tier.clone(),
                n_train: ds.n_train,
                n_test: ds.n_test,
                n_cols: ds.n_cols,
                n_trees: ds.n_trees,
                case_id: "et-reg".to_string(),
                engine: "ranger".to_string(),
                metric_name: "rmse".to_string(),
                higher_is_better: false,
                test_metric: test_rmse,
                oob_metric: oob_rmse,
                oob_valid_rows: oob_valid,
                test_delta_vs_ranger_pct: Some(0.0),
                train_1t_ms: rv.train_1t_ms,
                train_nt_ms: rv.train_nt_ms,
                predict_1t_ms: rv.predict_1t_ms,
                predict_nt_ms: rv.predict_nt_ms,
                train_1t_speedup_vs_ranger: Some(1.0),
                train_nt_speedup_vs_ranger: Some(1.0),
                predict_nt_speedup_vs_ranger: Some(1.0),
                note: "splitrule=extratrees, num.random.splits=1".to_string(),
            });
        }

        // 4. ExtraTreesClassifier (Histogram & Exact vs ranger extratrees probability forest)
        for (eng_label, strat) in [
            ("arborsum-hist", SplitStrategy::Histogram),
            ("arborsum-exact", SplitStrategy::Exact),
        ] {
            let base = ExtraTreesConfig::default()
                .with_n_trees(ds.n_trees)
                .with_split_strategy(strat)
                .with_max_depth(ds.max_depth)
                .with_min_samples_leaf(ds.min_samples_leaf)
                .with_max_features(MaxFeatures::Sqrt)
                .with_bootstrap(true)
                .with_oob_score(true)
                .with_n_random_splits(1)
                .with_seed(seed);
            let et1 =
                ExtraTreesClassifier::new(base.with_threads(1), ClassificationCriterion::Gini)?;
            let etnt = ExtraTreesClassifier::new(
                base.with_threads(n_threads),
                ClassificationCriterion::Gini,
            )?;

            let t1 = time_median_ms(warmups, repeats, || {
                let m = et1.fit_row_major_f32(rm_tr, &ds.y_cls_train)?;
                black_box(m.ensemble().num_trees());
                Ok(())
            })?;
            let mut fitted = None;
            let tnt = time_median_ms(warmups, repeats, || {
                let m = etnt.fit_row_major_f32(rm_tr, &ds.y_cls_train)?;
                black_box(m.ensemble().num_trees());
                fitted = Some(m);
                Ok(())
            })?;
            let m = fitted.ok_or_else(|| ArborError::InvalidData {
                context: "bench_r_rivals::ranger",
                reason: "missing fitted et-clf".to_string(),
            })?;
            let mut out = vec![0.0_f64; ds.n_test * 4];
            let p1 = time_median_ms(warmups, repeats, || {
                m.predict_proba_block_into(RowBlockView::from(rm_te), &mut out, pool_1t)?;
                black_box(&out);
                Ok(())
            })?;
            let pnt = time_median_ms(warmups, repeats, || {
                m.predict_proba_block_into(RowBlockView::from(rm_te), &mut out, pool_nt)?;
                black_box(&out);
                Ok(())
            })?;
            let test_acc = multiclass_accuracy_from_probs(&ds.y_cls_test, &out, 4)?;
            let oob_probs = m
                .oob_decision_function()
                .ok_or_else(|| ArborError::InvalidData {
                    context: "bench_r_rivals::ranger",
                    reason: "missing OOB decision function on et-clf".to_string(),
                })?;
            let (oob_acc, oob_valid) = eval_oob_multiclass_accuracy(&ds.y_cls_train, oob_probs, 4)?;
            entries.push(RRivalsRangerEntry {
                dataset_tier: ds.tier.clone(),
                n_train: ds.n_train,
                n_test: ds.n_test,
                n_cols: ds.n_cols,
                n_trees: ds.n_trees,
                case_id: "et-clf".to_string(),
                engine: eng_label.to_string(),
                metric_name: "accuracy".to_string(),
                higher_is_better: true,
                test_metric: test_acc,
                oob_metric: oob_acc,
                oob_valid_rows: oob_valid,
                test_delta_vs_ranger_pct: None,
                train_1t_ms: t1,
                train_nt_ms: tnt,
                predict_1t_ms: p1,
                predict_nt_ms: pnt,
                train_1t_speedup_vs_ranger: None,
                train_nt_speedup_vs_ranger: None,
                predict_nt_speedup_vs_ranger: None,
                note: "gini, n_random_splits=1, bootstrap=true".to_string(),
            });
        }
        if let Some(rv) = find_rival("et-clf") {
            let test_probs = read_f64_bin(&rv.test_pred_path, ds.n_test * 4)?;
            let oob_probs = read_f64_bin(&rv.oob_pred_path, ds.n_train * 4)?;
            let test_acc = multiclass_accuracy_from_probs(&ds.y_cls_test, &test_probs, 4)?;
            let (oob_acc, oob_valid) =
                eval_oob_multiclass_accuracy(&ds.y_cls_train, &oob_probs, 4)?;
            ranger_baselines.insert(
                "et-clf".to_string(),
                (test_acc, rv.train_1t_ms, rv.train_nt_ms, rv.predict_nt_ms),
            );
            entries.push(RRivalsRangerEntry {
                dataset_tier: ds.tier.clone(),
                n_train: ds.n_train,
                n_test: ds.n_test,
                n_cols: ds.n_cols,
                n_trees: ds.n_trees,
                case_id: "et-clf".to_string(),
                engine: "ranger".to_string(),
                metric_name: "accuracy".to_string(),
                higher_is_better: true,
                test_metric: test_acc,
                oob_metric: oob_acc,
                oob_valid_rows: oob_valid,
                test_delta_vs_ranger_pct: Some(0.0),
                train_1t_ms: rv.train_1t_ms,
                train_nt_ms: rv.train_nt_ms,
                predict_1t_ms: rv.predict_1t_ms,
                predict_nt_ms: rv.predict_nt_ms,
                train_1t_speedup_vs_ranger: Some(1.0),
                train_nt_speedup_vs_ranger: Some(1.0),
                predict_nt_speedup_vs_ranger: Some(1.0),
                note: "splitrule=extratrees, probability=TRUE".to_string(),
            });
        }

        // Backfill relative deltas & speedups vs ranger for this tier.
        for e in &mut entries[tier_start_idx..] {
            if e.engine != "ranger"
                && let Some(&(r_metric, r_t1, r_tnt, r_pnt)) = ranger_baselines.get(&e.case_id)
            {
                if r_metric.abs() > 1e-12 {
                    e.test_delta_vs_ranger_pct =
                        Some(((e.test_metric - r_metric) / r_metric.abs()) * 100.0);
                }
                e.train_1t_speedup_vs_ranger = Some(safe_ratio(r_t1, e.train_1t_ms));
                e.train_nt_speedup_vs_ranger = Some(safe_ratio(r_tnt, e.train_nt_ms));
                e.predict_nt_speedup_vs_ranger = Some(safe_ratio(r_pnt, e.predict_nt_ms));
            }
        }
    }

    Ok(entries)
}

// ============================================================================
// Suite 2: Honest Regression Forest + SparseKernelWeights vs R `grf`
// ============================================================================

#[allow(clippy::too_many_arguments)]
fn evaluate_grf_suite(
    ds: &GrfDatasetSplit,
    warmups: usize,
    repeats: usize,
    seed: u64,
    pool_1t: &ThreadPool,
    pool_nt: &ThreadPool,
    rival: Option<&RDriverGrfResp>,
) -> arborsum::Result<(Vec<RRivalsGrfHonestEntry>, Vec<RRivalsKernelWeightsEntry>)> {
    let n_threads = pool_nt.num_threads();
    let rm_tr = RowMajorView::try_new(&ds.x_train, ds.n_train, ds.n_cols)?;
    let rm_te = RowMajorView::try_new(&ds.x_test, ds.n_test, ds.n_cols)?;
    let rm_q = RowMajorView::try_new(&ds.x_query, ds.n_query, ds.n_cols)?;
    let query_block = RowBlockView::from(rm_q);
    let te_targets = EvalTargets::new(&ds.y_test);

    let mut honest_entries = Vec::with_capacity(3);
    let mut kw_entries = Vec::with_capacity(3);

    for (eng_label, strat) in [
        ("arborsum-honest-hist", SplitStrategy::Histogram),
        ("arborsum-honest-exact", SplitStrategy::Exact),
    ] {
        let base = RandomForestConfig::default()
            .with_n_trees(ds.n_trees)
            .with_split_strategy(strat)
            .with_bootstrap(false)
            .with_max_samples(SubsampleSpec::Fraction(ds.sample_fraction))
            .with_honesty(HonestConfig::new(ds.honesty_fraction))
            .with_min_samples_leaf(ds.min_node_size)
            .with_max_features(MaxFeatures::Sqrt)
            .with_oob_score(true)
            .with_leaf_membership(true)
            .with_seed(seed);
        let rf1 = RandomForestRegressor::new(base.with_threads(1))?;
        let rfnt = RandomForestRegressor::new(base.with_threads(n_threads))?;

        let t1 = time_median_ms(warmups, repeats, || {
            let m = rf1.fit_row_major_f32(rm_tr, &ds.y_train)?;
            black_box(m.ensemble().num_trees());
            Ok(())
        })?;
        let mut fitted = None;
        let tnt = time_median_ms(warmups, repeats, || {
            let m = rfnt.fit_row_major_f32(rm_tr, &ds.y_train)?;
            black_box(m.ensemble().num_trees());
            fitted = Some(m);
            Ok(())
        })?;
        let m = fitted.ok_or_else(|| ArborError::InvalidData {
            context: "bench_r_rivals::grf",
            reason: "missing fitted honest forest".to_string(),
        })?;

        let mut pred_te = vec![0.0_f64; ds.n_test];
        let p1 = time_median_ms(warmups, repeats, || {
            m.predict_block_into(RowBlockView::from(rm_te), &mut pred_te, pool_1t)?;
            black_box(&pred_te);
            Ok(())
        })?;
        let pnt = time_median_ms(warmups, repeats, || {
            m.predict_block_into(RowBlockView::from(rm_te), &mut pred_te, pool_nt)?;
            black_box(&pred_te);
            Ok(())
        })?;
        let test_rmse = Rmse.evaluate(&pred_te, &te_targets, pool_1t)?;

        let oob_preds = m.oob_predictions().ok_or_else(|| ArborError::InvalidData {
            context: "bench_r_rivals::grf",
            reason: "missing OOB predictions on honest forest".to_string(),
        })?;
        let (_, oob_mse, oob_r2, oob_valid) = eval_oob_regression(&ds.y_train, oob_preds)?;

        honest_entries.push(RRivalsGrfHonestEntry {
            engine: eng_label.to_string(),
            n_train: ds.n_train,
            n_test: ds.n_test,
            n_cols: ds.n_cols,
            n_trees: ds.n_trees,
            test_rmse,
            oob_mse,
            oob_r2,
            oob_valid_rows: oob_valid,
            train_1t_ms: t1,
            train_nt_ms: tnt,
            predict_1t_ms: p1,
            predict_nt_ms: pnt,
            train_1t_speedup_vs_grf: None,
            train_nt_speedup_vs_grf: None,
            predict_nt_speedup_vs_grf: None,
            note: "honesty=0.5, subsample=0.5, unbounded depth, leaf_membership=true".to_string(),
        });

        // SparseKernelWeights extraction throughput, CSR memory, and linear smoother identity.
        let mem = m.leaf_membership().ok_or_else(|| ArborError::InvalidData {
            context: "bench_r_rivals::grf",
            reason: "missing ForestLeafMembership on honest forest".to_string(),
        })?;
        let mut kw_1t: Option<SparseKernelWeights> = None;
        let kw_1t_ms = time_median_ms(warmups, repeats, || {
            let kw = m.kernel_weights_block_seq(query_block)?;
            black_box(kw.nnz());
            kw_1t = Some(kw);
            Ok(())
        })?;
        let mut kw_nt: Option<SparseKernelWeights> = None;
        let kw_nt_ms = time_median_ms(warmups, repeats, || {
            let kw = m.kernel_weights_block_with_pool(query_block, pool_nt)?;
            black_box(kw.nnz());
            kw_nt = Some(kw);
            Ok(())
        })?;
        let kw1 = kw_1t.ok_or_else(|| ArborError::InvalidData {
            context: "bench_r_rivals::grf",
            reason: "missing 1T SparseKernelWeights".to_string(),
        })?;
        let kwnt = kw_nt.ok_or_else(|| ArborError::InvalidData {
            context: "bench_r_rivals::grf",
            reason: "missing NT SparseKernelWeights".to_string(),
        })?;
        let zero_ulp = kw1.indptr() == kwnt.indptr()
            && kw1.indices() == kwnt.indices()
            && assert_f64_slice_bit_exact("bench_r_rivals::kw", kw1.values(), kwnt.values())
                .is_ok();

        let mut pred_q = vec![0.0_f64; ds.n_query];
        m.predict_block_into(query_block, &mut pred_q, pool_nt)?;
        let mut max_row_sum_err = 0.0_f64;
        let mut weight_pred_max_diff = 0.0_f64;
        for (q, &pq) in pred_q.iter().enumerate() {
            let (cols, vals) = kwnt.row(q)?;
            let row_sum_err = (neumaier_sum(vals)? - 1.0).abs();
            if row_sum_err > max_row_sum_err {
                max_row_sum_err = row_sum_err;
            }
            let mut dot = 0.0_f64;
            for (&col, &w) in cols.iter().zip(vals.iter()) {
                dot += w * f64::from(ds.y_train[col as usize]);
            }
            let diff = (dot - pq).abs();
            if diff > weight_pred_max_diff {
                weight_pred_max_diff = diff;
            }
        }

        kw_entries.push(RRivalsKernelWeightsEntry {
            engine: eng_label.to_string(),
            storage_format: "SparseKernelWeights (CSR)".to_string(),
            n_train_rows: ds.n_train,
            n_query_rows: ds.n_query,
            n_trees: ds.n_trees,
            nnz: kwnt.nnz(),
            avg_nnz_per_query: safe_ratio(kwnt.nnz() as f64, ds.n_query as f64),
            csr_payload_bytes: sparse_kernel_weights_bytes(&kwnt),
            aux_bytes: leaf_membership_bytes(mem),
            extract_1t_ms: kw_1t_ms,
            extract_nt_ms: kw_nt_ms,
            kqueries_per_sec_1t: safe_ratio(ds.n_query as f64, kw_1t_ms),
            kqueries_per_sec_nt: safe_ratio(ds.n_query as f64, kw_nt_ms),
            extract_1t_speedup_vs_grf: None,
            extract_nt_speedup_vs_grf: None,
            max_row_sum_err,
            weight_pred_max_diff,
            zero_ulp_1t_vs_nt: Some(zero_ulp),
            note: "aux_bytes = ForestLeafMembership CSR".to_string(),
        });
    }

    if let Some(rv) = rival {
        let test_preds = read_f64_bin(&rv.test_pred_path, ds.n_test)?;
        let oob_preds = read_f64_bin(&rv.oob_pred_path, ds.n_train)?;
        let test_rmse = Rmse.evaluate(&test_preds, &te_targets, pool_1t)?;
        let (_, oob_mse, oob_r2, oob_valid) = eval_oob_regression(&ds.y_train, &oob_preds)?;

        for e in &mut honest_entries {
            e.train_1t_speedup_vs_grf = Some(safe_ratio(rv.train_1t_ms, e.train_1t_ms));
            e.train_nt_speedup_vs_grf = Some(safe_ratio(rv.train_nt_ms, e.train_nt_ms));
            e.predict_nt_speedup_vs_grf = Some(safe_ratio(rv.predict_nt_ms, e.predict_nt_ms));
        }

        honest_entries.push(RRivalsGrfHonestEntry {
            engine: "grf".to_string(),
            n_train: ds.n_train,
            n_test: ds.n_test,
            n_cols: ds.n_cols,
            n_trees: ds.n_trees,
            test_rmse,
            oob_mse,
            oob_r2,
            oob_valid_rows: oob_valid,
            train_1t_ms: rv.train_1t_ms,
            train_nt_ms: rv.train_nt_ms,
            predict_1t_ms: rv.predict_1t_ms,
            predict_nt_ms: rv.predict_nt_ms,
            train_1t_speedup_vs_grf: Some(1.0),
            train_nt_speedup_vs_grf: Some(1.0),
            predict_nt_speedup_vs_grf: Some(1.0),
            note: "regression_forest(honesty=TRUE, ci.group.size=1, alpha=0.05)".to_string(),
        });

        for e in &mut kw_entries {
            e.extract_1t_speedup_vs_grf = Some(safe_ratio(rv.weights_1t_ms, e.extract_1t_ms));
            e.extract_nt_speedup_vs_grf = Some(safe_ratio(rv.weights_nt_ms, e.extract_nt_ms));
        }

        kw_entries.push(RRivalsKernelWeightsEntry {
            engine: "grf".to_string(),
            storage_format: format!("Matrix::{} (CSC)", rv.storage_class),
            n_train_rows: ds.n_train,
            n_query_rows: ds.n_query,
            n_trees: ds.n_trees,
            nnz: rv.weights_nnz,
            avg_nnz_per_query: safe_ratio(rv.weights_nnz as f64, ds.n_query as f64),
            csr_payload_bytes: rv.csr_payload_bytes.round().max(0.0) as usize,
            aux_bytes: rv.r_object_size_bytes.round().max(0.0) as usize,
            extract_1t_ms: rv.weights_1t_ms,
            extract_nt_ms: rv.weights_nt_ms,
            kqueries_per_sec_1t: safe_ratio(ds.n_query as f64, rv.weights_1t_ms),
            kqueries_per_sec_nt: safe_ratio(ds.n_query as f64, rv.weights_nt_ms),
            extract_1t_speedup_vs_grf: Some(1.0),
            extract_nt_speedup_vs_grf: Some(1.0),
            max_row_sum_err: rv.max_row_sum_err,
            weight_pred_max_diff: rv.weight_pred_max_diff,
            zero_ulp_1t_vs_nt: None,
            note: "aux_bytes = R object.size(get_forest_weights)".to_string(),
        });
    }

    Ok((honest_entries, kw_entries))
}

// ============================================================================
// Public Entrypoints & Markdown Renderer
// ============================================================================

/// Runs `arborsum-bench bench-r-rivals` with injectable environment lookups (for deterministic unit tests).
pub fn run_r_rivals_bench_with_env(
    cfg: &RRivalsBenchConfig,
    rscript_env: Option<&OsStr>,
    r_libs_env: Option<&OsStr>,
    path_env: Option<&OsStr>,
) -> arborsum::Result<RRivalsBenchReport> {
    let topology = CpuTopology::detect();
    let effective_threads = cfg.validate(&topology)?;
    let effective_scale = cfg.effective_scale();
    let repeats = cfg.effective_repeats();
    let warmups = usize::from(effective_scale != RRivalsScale::Smoke);

    let (rscript_opt, rscript_source) =
        resolve_runtime_binary_with(cfg.rscript_bin.as_deref(), rscript_env, path_env, "Rscript");
    let rscript_bin = rscript_opt.ok_or_else(|| ArborError::InvalidConfig {
        field: "rscript_bin",
        reason: format!(
            "Rscript executable not found; pass --rscript-bin <PATH>, set {ENV_BENCH_RSCRIPT}, or ensure Rscript is on PATH"
        ),
    })?;
    let (r_libs_opt, r_libs_source) =
        resolve_r_libs_dir_with(cfg.r_libs_dir.as_deref(), r_libs_env);
    let driver_script = resolve_r_driver_script(cfg.driver_script.as_deref())?;

    let work_dir = TempWorkDir::acquire(cfg.work_dir.as_deref())?;
    let pool_1t = ThreadPool::with_spin_iters(1, cfg.spin_iters)?;
    let pool_nt = ThreadPool::with_spin_iters(effective_threads, cfg.spin_iters)?;

    // Build Suite 1 (`ranger`) datasets: medium (`8k x 16`) + large (`50k x 20`) scaling tiers.
    let ranger_datasets = if cfg.suite.includes_ranger() {
        match effective_scale {
            RRivalsScale::Smoke => vec![
                generate_forest_split(
                    "smoke-small",
                    600,
                    150,
                    10,
                    16,
                    8,
                    4,
                    cfg.seed ^ 0x2A6E_0001,
                ),
                generate_forest_split(
                    "smoke-large",
                    1_200,
                    300,
                    12,
                    16,
                    8,
                    4,
                    cfg.seed ^ 0x2A6E_0002,
                ),
            ],
            RRivalsScale::Standard => vec![
                generate_forest_split(
                    "standard-8k",
                    8_000,
                    2_000,
                    16,
                    64,
                    10,
                    4,
                    cfg.seed ^ 0x2A6E_0001,
                ),
                generate_forest_split(
                    "large-50k",
                    50_000,
                    5_000,
                    20,
                    64,
                    10,
                    4,
                    cfg.seed ^ 0x2A6E_0002,
                ),
            ],
            RRivalsScale::Full => vec![
                generate_forest_split(
                    "standard-8k",
                    8_000,
                    2_000,
                    16,
                    100,
                    10,
                    4,
                    cfg.seed ^ 0x2A6E_0001,
                ),
                generate_forest_split(
                    "large-50k",
                    50_000,
                    10_000,
                    20,
                    100,
                    10,
                    4,
                    cfg.seed ^ 0x2A6E_0002,
                ),
            ],
        }
    } else {
        Vec::new()
    };

    let ranger_req = if !ranger_datasets.is_empty() {
        let mut ds_reqs = Vec::with_capacity(ranger_datasets.len());
        for ds in &ranger_datasets {
            let mtry = MaxFeatures::Sqrt.resolve(ds.n_cols)?;
            ds_reqs.push(RDriverRangerDatasetReq {
                dataset_tier: ds.tier.clone(),
                n_train: ds.n_train,
                n_test: ds.n_test,
                n_cols: ds.n_cols,
                n_trees: ds.n_trees,
                max_depth: ds.max_depth,
                min_samples_leaf: ds.min_samples_leaf,
                mtry,
                n_classes: 4,
                x_train_f64: write_f32_as_f64_bin(
                    &work_dir.path.join(format!("rng_{}_x_tr.f64", ds.tier)),
                    &ds.x_train,
                )?,
                x_test_f64: write_f32_as_f64_bin(
                    &work_dir.path.join(format!("rng_{}_x_te.f64", ds.tier)),
                    &ds.x_test,
                )?,
                y_reg_train_f64: write_f32_as_f64_bin(
                    &work_dir.path.join(format!("rng_{}_y_reg.f64", ds.tier)),
                    &ds.y_reg_train,
                )?,
                y_cls_train_f64: write_f32_as_f64_bin(
                    &work_dir.path.join(format!("rng_{}_y_cls.f64", ds.tier)),
                    &ds.y_cls_train,
                )?,
            });
        }
        Some(RDriverRangerReq { datasets: ds_reqs })
    } else {
        None
    };

    // Build Suite 2 (`grf`) Honest RF + SparseKernelWeights dataset.
    let grf_dataset = if cfg.suite.includes_grf() {
        let (n_tr, n_te, n_q, n_cols, n_trees) = match effective_scale {
            RRivalsScale::Smoke => (600, 150, 128, 10, 32u32),
            RRivalsScale::Standard => (8_000, 2_000, 1_000, 16, 200u32),
            RRivalsScale::Full => (20_000, 5_000, 2_000, 20, 400u32),
        };
        Some(generate_grf_split(
            n_tr,
            n_te,
            n_q,
            n_cols,
            n_trees,
            5,
            cfg.seed ^ 0x62F0_0001,
        ))
    } else {
        None
    };

    let grf_req = if let Some(ds) = &grf_dataset {
        let mtry = MaxFeatures::Sqrt.resolve(ds.n_cols)?;
        Some(RDriverGrfReq {
            n_train: ds.n_train,
            n_test: ds.n_test,
            n_query: ds.n_query,
            n_cols: ds.n_cols,
            n_trees: ds.n_trees,
            mtry,
            min_node_size: ds.min_node_size,
            sample_fraction: ds.sample_fraction,
            honesty_fraction: ds.honesty_fraction,
            x_train_f64: write_f32_as_f64_bin(&work_dir.path.join("grf_x_tr.f64"), &ds.x_train)?,
            y_train_f64: write_f32_as_f64_bin(&work_dir.path.join("grf_y_tr.f64"), &ds.y_train)?,
            x_test_f64: write_f32_as_f64_bin(&work_dir.path.join("grf_x_te.f64"), &ds.x_test)?,
            x_query_f64: write_f32_as_f64_bin(&work_dir.path.join("grf_x_q.f64"), &ds.x_query)?,
        })
    } else {
        None
    };

    // Invoke R driver once across all requested suites.
    let req_path = work_dir.path.join("r_request.json");
    let resp_path = work_dir.path.join("r_response.json");
    let req_payload = RDriverRequest {
        work_dir: work_dir.path.display().to_string(),
        threads_nt: effective_threads,
        warmups,
        repeats,
        seed: cfg.seed,
        ranger: ranger_req,
        grf: grf_req,
    };
    let req_json = serde_json::to_string_pretty(&req_payload).map_err(|err| ArborError::Io {
        context: "bench_r_rivals::serialize_request",
        message: format!("failed serializing R driver request: {err}"),
    })?;
    fs::write(&req_path, req_json).map_err(|err| ArborError::Io {
        context: "bench_r_rivals::write_request",
        message: format!("failed writing '{}': {err}", req_path.display()),
    })?;

    let mut cmd = Command::new(&rscript_bin);
    cmd.arg(&driver_script)
        .arg(&req_path)
        .arg(&resp_path)
        .env("OPENBLAS_NUM_THREADS", "1")
        .env("MKL_NUM_THREADS", "1");
    if let Some(dir) = &r_libs_opt {
        let merged = build_r_libs_user_env(dir, env::var_os("R_LIBS_USER").as_deref());
        cmd.env("R_LIBS_USER", merged);
    }
    let output = cmd.output().map_err(|err| ArborError::Io {
        context: "bench_r_rivals::spawn_driver",
        message: format!("failed spawning '{}': {err}", rscript_bin.display()),
    })?;
    if !output.status.success() {
        let stderr = String::from_utf8_lossy(&output.stderr);
        let stdout = String::from_utf8_lossy(&output.stdout);
        return Err(ArborError::Io {
            context: "bench_r_rivals::driver_failed",
            message: format!(
                "rival_r_driver.R exited with {}: stderr={stderr} stdout={stdout}",
                output.status
            ),
        });
    }

    let resp_text = fs::read_to_string(&resp_path).map_err(|err| ArborError::Io {
        context: "bench_r_rivals::read_response",
        message: format!("failed reading '{}': {err}", resp_path.display()),
    })?;
    let resp: RDriverResponse = serde_json::from_str(&resp_text).map_err(|err| ArborError::Io {
        context: "bench_r_rivals::parse_response",
        message: format!("failed parsing R driver JSON: {err}"),
    })?;

    let ranger = if !ranger_datasets.is_empty() {
        evaluate_ranger_suite(
            &ranger_datasets,
            warmups,
            repeats,
            cfg.seed,
            &pool_1t,
            &pool_nt,
            resp.ranger.as_ref(),
        )?
    } else {
        Vec::new()
    };

    let (grf_honest, grf_kernel_weights) = if let Some(ds) = &grf_dataset {
        evaluate_grf_suite(
            ds,
            warmups,
            repeats,
            cfg.seed,
            &pool_1t,
            &pool_nt,
            resp.grf.as_ref(),
        )?
    } else {
        (Vec::new(), Vec::new())
    };

    Ok(RRivalsBenchReport {
        arborsum_version: arborsum::VERSION.to_string(),
        suite: cfg.suite.slug().to_string(),
        scale: effective_scale.slug().to_string(),
        smoke: cfg.smoke || matches!(effective_scale, RRivalsScale::Smoke),
        effective_threads,
        repeats,
        seed: cfg.seed,
        rscript_discovery: rscript_source,
        r_libs_discovery: r_libs_source,
        rival_versions: resp.versions,
        topology: TopologySummary::from_topology(&topology),
        environment: RunEnvironment::detect(&topology),
        ranger,
        grf_honest,
        grf_kernel_weights,
    })
}

/// Runs `arborsum-bench bench-r-rivals` using process environment variables.
pub fn run_r_rivals_bench(cfg: &RRivalsBenchConfig) -> arborsum::Result<RRivalsBenchReport> {
    run_r_rivals_bench_with_env(
        cfg,
        env::var_os(ENV_BENCH_RSCRIPT).as_deref(),
        env::var_os(ENV_BENCH_R_LIBS).as_deref(),
        env::var_os("PATH").as_deref(),
    )
}

fn fmt_opt_speedup(v: Option<f64>) -> String {
    v.map_or_else(|| "-".to_string(), |s| format!("{s:.2}x"))
}

fn fmt_mib(bytes: usize) -> String {
    format!("{:.2} MiB", (bytes as f64) / (1024.0 * 1024.0))
}

/// Renders an [`RRivalsBenchReport`] as GitHub-Flavored Markdown tables.
#[must_use]
pub fn render_r_rivals_bench_markdown(report: &RRivalsBenchReport) -> String {
    let mut out = String::new();
    let _ = writeln!(
        out,
        "# ArborSum R Forest (Random Forest, ExtraTrees & Honest Forest) Rival Benchmark Report (v{})\n",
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
    let _ = writeln!(out, "- **R Rivals:** {}\n", vers.join(", "));

    if !report.ranger.is_empty() {
        let _ = writeln!(
            out,
            "## Suite 1: ArborSum (`Hist` & `Exact`) vs R `ranger` (`1T` & `{}T`)\n",
            report.effective_threads
        );
        let _ = writeln!(
            out,
            "| Tier (N x P, T) | Case | Engine | Metric | Test | OOB | Test Delta vs ranger | Train 1T (ms) | Train NT (ms) | 1T vs ranger | NT vs ranger | Pred 1T (ms) | Pred NT (ms) |"
        );
        let _ = writeln!(
            out,
            "| :--- | :--- | :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |"
        );
        for e in &report.ranger {
            let delta = if e.engine == "ranger" {
                "-".to_string()
            } else {
                e.test_delta_vs_ranger_pct
                    .map_or_else(|| "-".to_string(), |d| format!("{d:+.2}%"))
            };
            let _ = writeln!(
                out,
                "| `{}` ({}x{}, {}) | `{}` | `{}` | `{}` | {:.5} | {:.5} | {} | {:.2} | {:.2} | {} | {} | {:.3} | {:.3} |",
                e.dataset_tier,
                e.n_train,
                e.n_cols,
                e.n_trees,
                e.case_id,
                e.engine,
                e.metric_name,
                e.test_metric,
                e.oob_metric,
                delta,
                e.train_1t_ms,
                e.train_nt_ms,
                if e.engine == "ranger" {
                    "-".to_string()
                } else {
                    fmt_opt_speedup(e.train_1t_speedup_vs_ranger)
                },
                if e.engine == "ranger" {
                    "-".to_string()
                } else {
                    fmt_opt_speedup(e.train_nt_speedup_vs_ranger)
                },
                e.predict_1t_ms,
                e.predict_nt_ms,
            );
        }
        out.push('\n');
    }

    if !report.grf_honest.is_empty() {
        let _ = writeln!(
            out,
            "## Suite 2a: Honest Regression Forest vs R `grf` (`1T` & `{}T`)\n",
            report.effective_threads
        );
        let _ = writeln!(
            out,
            "| Engine | N x P (T) | Test RMSE | OOB MSE | OOB R^2 | Train 1T (ms) | Train NT (ms) | 1T vs grf | NT vs grf | Pred 1T (ms) | Pred NT (ms) | Note |"
        );
        let _ = writeln!(
            out,
            "| :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | :--- |"
        );
        for e in &report.grf_honest {
            let _ = writeln!(
                out,
                "| `{}` | {}x{} ({}) | {:.5} | {:.5} | {:.5} | {:.2} | {:.2} | {} | {} | {:.3} | {:.3} | {} |",
                e.engine,
                e.n_train,
                e.n_cols,
                e.n_trees,
                e.test_rmse,
                e.oob_mse,
                e.oob_r2,
                e.train_1t_ms,
                e.train_nt_ms,
                if e.engine == "grf" {
                    "-".to_string()
                } else {
                    fmt_opt_speedup(e.train_1t_speedup_vs_grf)
                },
                if e.engine == "grf" {
                    "-".to_string()
                } else {
                    fmt_opt_speedup(e.train_nt_speedup_vs_grf)
                },
                e.predict_1t_ms,
                e.predict_nt_ms,
                e.note,
            );
        }
        out.push('\n');
    }

    if !report.grf_kernel_weights.is_empty() {
        let _ = writeln!(
            out,
            "## Suite 2b: `SparseKernelWeights` vs `grf::get_forest_weights()` (`1T` & `{}T`)\n",
            report.effective_threads
        );
        let _ = writeln!(
            out,
            "| Engine | Format | Queries x Train | NNZ (avg/q) | CSR Payload | Aux Mem | Extract 1T (ms) | Extract NT (ms) | kQ/s (NT) | 1T vs grf | NT vs grf | RowSum Err | W*y Diff |"
        );
        let _ = writeln!(
            out,
            "| :--- | :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |"
        );
        for e in &report.grf_kernel_weights {
            let _ = writeln!(
                out,
                "| `{}` | {} | {}x{} | {} ({:.1}) | {} | {} | {:.2} | {:.2} | {:.2} | {} | {} | {:.2e} | {:.2e} |",
                e.engine,
                e.storage_format,
                e.n_query_rows,
                e.n_train_rows,
                e.nnz,
                e.avg_nnz_per_query,
                fmt_mib(e.csr_payload_bytes),
                fmt_mib(e.aux_bytes),
                e.extract_1t_ms,
                e.extract_nt_ms,
                e.kqueries_per_sec_nt,
                if e.engine == "grf" {
                    "-".to_string()
                } else {
                    fmt_opt_speedup(e.extract_1t_speedup_vs_grf)
                },
                if e.engine == "grf" {
                    "-".to_string()
                } else {
                    fmt_opt_speedup(e.extract_nt_speedup_vs_grf)
                },
                e.max_row_sum_err,
                e.weight_pred_max_diff,
            );
        }
        out.push('\n');
    }

    out
}
