//! Cross-ecosystem accuracy parity and `1T`/`NT` speed benchmarks comparing ArborSum against
//! mature Python libraries (LightGBM, XGBoost, CatBoost, scikit-learn, upstream `shap`) and
//! optional R (`Rscript`) discovery.
//!
//! `rivals_bench` is implemented entirely in safe Rust (`#![forbid(unsafe_code)]`) with zero
//! non-test `.unwrap()`/`.expect()`/`panic!()` calls and zero hardcoded machine paths:
//!
//! - Python interpreter discovery order: `--python-bin` -> `ARBORSUM_BENCH_PYTHON` -> `PATH` (`python3`).
//! - Optional R discovery order: `--rscript-bin` -> `ARBORSUM_BENCH_RSCRIPT` -> `PATH` (`Rscript`).
//! - All input matrices and outputs are exchanged via exact IEEE-754 little-endian `.bin`/`.f64`
//!   files (zero CSV rounding loss), while all rival kernel timings are measured in-process via
//!   `time.perf_counter()` after warmup (excluding Python startup and disk I/O).
//! - All ground-truth metrics and parity residuals (`max_abs_diff`) are computed in Rust using
//!   identical `f64` evaluators across ArborSum and every rival.

#![forbid(unsafe_code)]

use std::collections::BTreeMap;
use std::env;
use std::ffi::OsStr;
use std::fmt::Write as _;
use std::fs;
use std::hint::black_box;
use std::path::{Path, PathBuf};
use std::process::Command;
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::time::Instant;

use arborsum::prelude::*;
use arborsum::{EvalTargets, QuantizedDataset};
use arborsum_core::{
    CpuTopology, DEFAULT_SPIN_ITERS, MathBackend, PerThreadScratch, WorkloadScale,
    Xoshiro256PlusPlus, exp_f64_into_with_backend, ln_1p_f64_into_with_backend,
    ln_f64_into_with_backend, sigmoid_pair_f64_into,
};
use serde::{Deserialize, Serialize};

use crate::env_manifest::{RunEnvironment, append_environment_markdown};
use crate::m1_bench::TopologySummary;
use crate::parity::{
    assert_f64_slice_bit_exact, max_abs_diff_f64, median_f64, multiclass_accuracy_from_probs,
};

/// Environment variable overriding Python interpreter discovery for `bench-rivals`.
pub const ENV_BENCH_PYTHON: &str = "ARBORSUM_BENCH_PYTHON";

/// Environment variable overriding optional `Rscript` discovery for `bench-rivals`.
pub const ENV_BENCH_RSCRIPT: &str = "ARBORSUM_BENCH_RSCRIPT";

/// Strict parity tolerance for imported LightGBM (`f64` thresholds) inference.
pub const RIVALS_LGB_INTEROP_TOL: f64 = 1e-12;

/// Strict parity tolerance for imported XGBoost (`f32` thresholds) inference.
pub const RIVALS_XGB_INTEROP_TOL: f64 = 1e-5;

/// Strict parity tolerance for exact tie-free CART vs scikit-learn `DecisionTree*`.
pub const RIVALS_CART_EXACT_TOL: f64 = 1e-10;

/// Strict parity tolerance for `f64` TreeSHAP vs upstream `shap` C++ / LightGBM `pred_contrib`.
pub const RIVALS_SHAP_F64_TOL: f64 = 1e-10;

/// Parity tolerance for interventional TreeSHAP against upstream `shap`'s C++ `tree_shap_indep`
/// kernel, which computes per-`(tree, background)` contributions in `f32` (`~1e-7` rounding)
/// before accumulating into `f64`. ArborSum itself stays exact `f64` and is separately gated
/// against `<= RIVALS_LGB_INTEROP_TOL` (`1e-12`) Shapley efficiency error.
pub const RIVALS_SHAP_INTERVENTIONAL_F32_TOL: f64 = 1e-5;

/// Strict parity tolerance for `f32` XGBoost `pred_contribs` / `pred_interactions`.
pub const RIVALS_SHAP_XGB_F32_TOL: f64 = 1e-4;

/// Maximum allowed ULP difference vs NumPy / SciPy libm for `kernels::math` elementary ops.
pub const RIVALS_MATH_MAX_ULP: u64 = 2;

/// Maximum allowed relative error vs NumPy / SciPy for `kernels::math` elementary ops.
pub const RIVALS_MATH_REL_TOL: f64 = 2e-15;

static WORK_DIR_COUNTER: AtomicU64 = AtomicU64::new(0);

// ============================================================================
// Public Configuration & Enums
// ============================================================================

/// Suite selector for `arborsum-bench bench-rivals`.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "kebab-case")]
pub enum RivalsSuite {
    /// Run all four cross-ecosystem suites (`gbdt`, `forest`, `shap`, `math`).
    #[default]
    All,
    /// Suite 1: GBDT (18 objectives/modes incl. `fit_continue` + imported model inference parity).
    Gbdt,
    /// Suite 2: Forest (Exact CART parity + RF/ET/IsolationForest vs scikit-learn).
    Forest,
    /// Suite 3: TreeSHAP & Interactions (vs upstream `shap` C++, LGB, XGB, CatBoost oblivious).
    Shap,
    /// Suite 4: Elementary Math Kernels (`kernels::math`) vs NumPy / SciPy.
    Math,
}

impl RivalsSuite {
    /// Canonical kebab-case slug.
    #[must_use]
    pub const fn slug(self) -> &'static str {
        match self {
            Self::All => "all",
            Self::Gbdt => "gbdt",
            Self::Forest => "forest",
            Self::Shap => "shap",
            Self::Math => "math",
        }
    }

    #[inline]
    const fn includes_gbdt(self) -> bool {
        matches!(self, Self::All | Self::Gbdt)
    }

    #[inline]
    const fn includes_forest(self) -> bool {
        matches!(self, Self::All | Self::Forest)
    }

    #[inline]
    const fn includes_shap(self) -> bool {
        matches!(self, Self::All | Self::Shap)
    }

    #[inline]
    const fn includes_math(self) -> bool {
        matches!(self, Self::All | Self::Math)
    }
}

/// Dataset scale tier for `arborsum-bench bench-rivals`.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "kebab-case")]
pub enum RivalsScale {
    /// Fast smoke dimensions for CI/verification.
    Smoke,
    /// Standard cross-ecosystem benchmark dimensions.
    #[default]
    Standard,
    /// Full scale for deeper multi-core comparisons.
    Full,
}

impl RivalsScale {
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

impl From<WorkloadScale> for RivalsScale {
    fn from(value: WorkloadScale) -> Self {
        match value {
            WorkloadScale::Smoke => Self::Smoke,
            WorkloadScale::Standard => Self::Standard,
            WorkloadScale::Full => Self::Full,
        }
    }
}

/// Discovery source recorded for external Python/R interpreters.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "kebab-case")]
pub enum RuntimeDiscoverySource {
    /// Explicit CLI flag (`--python-bin` / `--rscript-bin`).
    CliFlag,
    /// Environment variable (`ARBORSUM_BENCH_PYTHON` / `ARBORSUM_BENCH_RSCRIPT`).
    EnvVar,
    /// Resolved via `PATH`.
    PathSearch,
    /// Not found on host.
    NotFound,
}

/// Validated configuration for [`run_rivals_bench`] and `arborsum-bench bench-rivals`.
#[derive(Clone, Debug, PartialEq)]
pub struct RivalsBenchConfig {
    /// Selected suite (`all`, `gbdt`, `forest`, `shap`).
    pub suite: RivalsSuite,
    /// Scale tier (`--smoke` overrides to [`RivalsScale::Smoke`]).
    pub scale: RivalsScale,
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
    /// Optional `Rscript` executable override.
    pub rscript_bin: Option<PathBuf>,
    /// Optional override for `rival_driver.py` script path.
    pub driver_script: Option<PathBuf>,
    /// Optional persistent working directory (temporary dir cleaned on drop when `None`).
    pub work_dir: Option<PathBuf>,
}

impl Default for RivalsBenchConfig {
    fn default() -> Self {
        Self {
            suite: RivalsSuite::All,
            scale: RivalsScale::Standard,
            threads: None,
            repeats: None,
            spin_iters: DEFAULT_SPIN_ITERS,
            seed: 42,
            smoke: false,
            python_bin: None,
            rscript_bin: None,
            driver_script: None,
            work_dir: None,
        }
    }
}

impl RivalsBenchConfig {
    /// Effective scale tier (`Smoke` whenever `self.smoke` is set).
    #[must_use]
    pub const fn effective_scale(&self) -> RivalsScale {
        if self.smoke {
            RivalsScale::Smoke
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
                RivalsScale::Smoke => 1,
                RivalsScale::Standard => 3,
                RivalsScale::Full => 5,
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
// Portable Executable Discovery (Zero Hardcoded Machine Paths)
// ============================================================================

/// Resolves an external runtime binary with strict precedence:
/// CLI flag -> environment variable -> `PATH` lookup.
#[must_use]
pub fn resolve_runtime_binary_with(
    cli_override: Option<&Path>,
    env_value: Option<&OsStr>,
    path_env: Option<&OsStr>,
    default_exe: &str,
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
    if let Some(paths) = path_env {
        for dir in env::split_paths(paths) {
            let candidate = dir.join(default_exe);
            if candidate.is_file() {
                return (Some(candidate), RuntimeDiscoverySource::PathSearch);
            }
        }
    }
    (None, RuntimeDiscoverySource::NotFound)
}

fn resolve_driver_script(override_path: Option<&Path>) -> arborsum::Result<PathBuf> {
    if let Some(p) = override_path {
        if p.is_file() {
            return Ok(p.to_path_buf());
        }
        return Err(ArborError::Io {
            context: "bench_rivals::resolve_driver_script",
            message: format!("driver script '{}' does not exist", p.display()),
        });
    }

    let manifest_candidate = PathBuf::from(env!("CARGO_MANIFEST_DIR"))
        .join("tools")
        .join("rival_driver.py");
    if manifest_candidate.is_file() {
        return Ok(manifest_candidate);
    }

    let rel_candidate = PathBuf::from("crates")
        .join("arborsum-bench")
        .join("tools")
        .join("rival_driver.py");
    if rel_candidate.is_file() {
        return Ok(rel_candidate);
    }

    Err(ArborError::Io {
        context: "bench_rivals::resolve_driver_script",
        message: "unable to locate tools/rival_driver.py; pass --driver-script <PATH>".to_string(),
    })
}

fn probe_optional_r_packages(rscript: Option<&Path>) -> String {
    let Some(bin) = rscript else {
        return "not found (skipped)".to_string();
    };
    let out = Command::new(bin)
        .args([
            "-e",
            "cat(paste0('ranger=', requireNamespace('ranger', quietly=TRUE), ',grf=', requireNamespace('grf', quietly=TRUE)))",
        ])
        .output();
    match out {
        Ok(o) if o.status.success() => {
            let text = String::from_utf8_lossy(&o.stdout).trim().to_string();
            format!("detected ({text}; optional R rivals skipped when packages absent)")
        }
        Ok(o) => format!("probe exited {} (skipped)", o.status),
        Err(err) => format!("probe failed: {err} (skipped)"),
    }
}

// ============================================================================
// Structured Report Types (JSON + GFM Markdown)
// ============================================================================

/// Suite 1a: GBDT cross-ecosystem training & prediction entry.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct RivalsGbdtEntry {
    /// Objective / mode identifier (`"l2"`, `"binary"`, `"multiclass-softmax"`, etc.).
    pub task: String,
    /// Engine name (`"arborsum"`, `"lightgbm"`, `"xgboost"`, `"catboost"`).
    pub engine: String,
    /// Ground-truth metric name (`"rmse"`, `"binary_logloss"`, `"ndcg@10"`, etc.).
    pub metric_name: String,
    /// Whether higher metric is better.
    pub higher_is_better: bool,
    /// Ground-truth metric value evaluated in Rust on held-out test raw margins.
    pub metric_value: f64,
    /// Relative delta vs ArborSum (`(engine - arborsum) / |arborsum| * 100.0`, `0.0` for ArborSum).
    pub rel_diff_vs_arborsum_pct: f64,
    /// 1-thread median training wall time in milliseconds.
    pub train_1t_ms: f64,
    /// N-thread median training wall time in milliseconds.
    pub train_nt_ms: f64,
    /// 1-thread median batch inference wall time in milliseconds.
    pub predict_1t_ms: f64,
    /// N-thread median batch inference wall time in milliseconds.
    pub predict_nt_ms: f64,
    /// Optional note (e.g., `"pseudo-huber"`, `"YetiRank"`).
    pub note: String,
}

/// Suite 1b: Imported LightGBM / XGBoost exact inference parity & speed entry.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct RivalsInteropEntry {
    /// Task label (`"l2"`, `"binary"`, `"multiclass-softmax"`, `"multiclass-ova"`, `"poisson"`).
    pub task: String,
    /// Exported model source (`"lightgbm"` or `"xgboost"`).
    pub source: String,
    /// Number of imported trees.
    pub num_trees: usize,
    /// Maximum absolute raw-margin difference `|arborsum_raw - rival_raw|`.
    pub max_abs_diff_raw: f64,
    /// Maximum absolute post-transformed difference `|arborsum_post - rival_post|`.
    pub max_abs_diff_post: f64,
    /// Tolerance threshold (`1e-12` LGB, `1e-5` XGB).
    pub tolerance: f64,
    /// Whether both raw and post diffs satisfy `<= tolerance`.
    pub parity_pass: bool,
    /// ArborSum 1-thread inference wall time in milliseconds.
    pub arborsum_1t_ms: f64,
    /// ArborSum N-thread inference wall time in milliseconds.
    pub arborsum_nt_ms: f64,
    /// Rival 1-thread inference wall time in milliseconds.
    pub rival_1t_ms: f64,
    /// Rival N-thread inference wall time in milliseconds.
    pub rival_nt_ms: f64,
}

/// Suite 2a: Exact single-tree CART vs scikit-learn `DecisionTree*` parity entry.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct RivalsCartParityEntry {
    /// Case identifier (`"cart-reg-exact"`, `"cart-clf-exact-gini"`, `"cart-clf-exact-entropy-ln"`).
    pub case_id: String,
    /// Maximum absolute prediction/probability difference vs scikit-learn.
    pub max_abs_diff: f64,
    /// Strict tolerance (`1e-10`).
    pub tolerance: f64,
    /// Whether `max_abs_diff <= tolerance`.
    pub parity_pass: bool,
    /// ArborSum 1T fit wall time in milliseconds.
    pub arborsum_fit_1t_ms: f64,
    /// scikit-learn 1T fit wall time in milliseconds.
    pub sklearn_fit_1t_ms: f64,
    /// ArborSum 1T predict wall time in milliseconds.
    pub arborsum_predict_1t_ms: f64,
    /// scikit-learn 1T predict wall time in milliseconds.
    pub sklearn_predict_1t_ms: f64,
}

/// Suite 2b: Forest ensemble (RF / ET / IsolationForest) vs scikit-learn entry.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct RivalsForestEntry {
    /// Case identifier (`"rf-reg"`, `"rf-clf"`, `"et-reg"`, `"et-clf"`, `"isolation-forest"`).
    pub case_id: String,
    /// Engine label (`"arborsum-hist"`, `"arborsum-exact"`, `"arborsum"`, `"sklearn"`).
    pub engine: String,
    /// Evaluation metric name (`"rmse"`, `"accuracy"`, `"roc_auc"`).
    pub metric_name: String,
    /// Evaluation metric value.
    pub metric_value: f64,
    /// 1-thread fit wall time in milliseconds.
    pub train_1t_ms: f64,
    /// N-thread fit wall time in milliseconds.
    pub train_nt_ms: f64,
    /// 1-thread predict wall time in milliseconds.
    pub predict_1t_ms: f64,
    /// N-thread predict wall time in milliseconds.
    pub predict_nt_ms: f64,
}

/// Suite 3: TreeSHAP & Interactions exact parity and speed entry.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct RivalsShapEntry {
    /// Model source (`"lightgbm"` or `"xgboost"`).
    pub model_source: String,
    /// Mode (`"path-dependent-linear"`, `"path-dependent-exact"`, `"interventional"`, `"interactions"`).
    pub mode: String,
    /// Rival engine (`"shap-cpp"`, `"lightgbm-pred-contrib"`, `"xgboost-pred-contribs"`, `"xgboost-pred-interactions"`).
    pub rival_engine: String,
    /// Maximum absolute difference across all attributions (and bias).
    pub max_abs_diff: f64,
    /// Parity tolerance (`1e-10` for `f64` rivals, `1e-4` for `f32` XGBoost).
    pub tolerance: f64,
    /// Whether `max_abs_diff <= tolerance`.
    pub parity_pass: bool,
    /// ArborSum 1T pure explain wall time in milliseconds.
    pub arborsum_1t_ms: f64,
    /// ArborSum NT pure explain wall time in milliseconds.
    pub arborsum_nt_ms: f64,
    /// Optional 1T empirical cover calibration (`from_background_cover`) wall time in milliseconds
    /// for imported ensembles lacking native node-cover metadata (e.g. XGBoost `.json`).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub arborsum_cover_calib_1t_ms: Option<f64>,
    /// Optional NT empirical cover calibration (`from_background_cover`) wall time in milliseconds.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub arborsum_cover_calib_nt_ms: Option<f64>,
    /// Optional 1T end-to-end (`arborsum_cover_calib_1t_ms + arborsum_1t_ms`) wall time in ms.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub arborsum_total_1t_ms: Option<f64>,
    /// Optional NT end-to-end (`arborsum_cover_calib_nt_ms + arborsum_nt_ms`) wall time in ms.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub arborsum_total_nt_ms: Option<f64>,
    /// Rival 1T explain wall time in milliseconds.
    pub rival_1t_ms: f64,
    /// Optional rival NT explain wall time in milliseconds (`None` for single-threaded `shap` wheel).
    #[serde(skip_serializing_if = "Option::is_none")]
    pub rival_nt_ms: Option<f64>,
    /// Note explaining thread model or cover source.
    pub note: String,
}

/// Suite 4: Elementary Math Kernels (`kernels::math`) parity & throughput vs NumPy / SciPy.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct RivalsMathEntry {
    /// Kernel identifier (`"exp_f64"`, `"ln_f64"`, `"ln_1p_f64"`, `"sigmoid_pair_f64"`).
    pub kernel: String,
    /// Rival engine identifier (`"numpy.exp"`, `"numpy.log"`, `"numpy.log1p"`, `"scipy.special.expit"`).
    pub rival_engine: String,
    /// Number of `f64` elements evaluated (including adversarial `1e-50..1e13` & subnormals).
    pub n_elems: usize,
    /// Maximum ULP distance across all finite elements vs NumPy / SciPy.
    pub max_ulp_diff: u64,
    /// Maximum relative error `|a - b| / max(|b|, 1e-300)` vs NumPy / SciPy.
    pub max_rel_diff: f64,
    /// Whether `max_ulp_diff <= RIVALS_MATH_MAX_ULP` (or `max_rel_diff <= RIVALS_MATH_REL_TOL`)
    /// and `0`-ULP `1T == NT` holds.
    pub parity_pass: bool,
    /// Strict `0`-ULP `1T == NT` determinism verification.
    pub zero_ulp_1t_vs_nt: bool,
    /// ArborSum 1-thread wall time in milliseconds.
    pub arborsum_1t_ms: f64,
    /// ArborSum N-thread wall time in milliseconds.
    pub arborsum_nt_ms: f64,
    /// Rival (NumPy / SciPy) 1-thread wall time in milliseconds.
    pub rival_1t_ms: f64,
}

/// Top-level report emitted by `arborsum-bench bench-rivals`.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct RivalsBenchReport {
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
    /// Optional R discovery status.
    pub r_status: String,
    /// Detected Python & rival library versions.
    pub rival_versions: BTreeMap<String, String>,
    /// Host CPU topology snapshot.
    pub topology: TopologySummary,
    /// Runtime hardware, toolchain, and Git provenance manifest.
    #[serde(default)]
    pub environment: RunEnvironment,
    /// Suite 1a: GBDT training & prediction parity/speed entries.
    pub gbdt: Vec<RivalsGbdtEntry>,
    /// Suite 1b: Imported LightGBM / XGBoost exact inference parity entries.
    pub gbdt_interop: Vec<RivalsInteropEntry>,
    /// Suite 2a: Exact CART vs scikit-learn parity entries.
    pub forest_cart_parity: Vec<RivalsCartParityEntry>,
    /// Suite 2b: Forest ensemble vs scikit-learn entries.
    pub forest_ensembles: Vec<RivalsForestEntry>,
    /// Suite 3: TreeSHAP & Interactions vs `shap` / LGB / XGB / CatBoost entries.
    pub shap: Vec<RivalsShapEntry>,
    /// Suite 4: Elementary math kernels (`kernels::math`) vs NumPy / SciPy entries.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub math_kernels: Vec<RivalsMathEntry>,
}

// ============================================================================
// Binary I/O, Timing, and TempDir Guard Helpers
// ============================================================================

struct TempWorkDir {
    path: PathBuf,
    cleanup: bool,
}

impl TempWorkDir {
    fn acquire(explicit: Option<&Path>) -> arborsum::Result<Self> {
        if let Some(p) = explicit {
            fs::create_dir_all(p).map_err(|err| ArborError::Io {
                context: "bench_rivals::work_dir",
                message: format!("failed creating work dir '{}': {err}", p.display()),
            })?;
            return Ok(Self {
                path: p.to_path_buf(),
                cleanup: false,
            });
        }
        let id = WORK_DIR_COUNTER.fetch_add(1, Ordering::Relaxed);
        let pid = std::process::id();
        let path = env::temp_dir().join(format!("arborsum_rivals_{pid}_{id}"));
        fs::create_dir_all(&path).map_err(|err| ArborError::Io {
            context: "bench_rivals::work_dir",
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

fn write_f32_bin(path: &Path, data: &[f32]) -> arborsum::Result<String> {
    let mut bytes = Vec::with_capacity(data.len() * 4);
    for &v in data {
        bytes.extend_from_slice(&v.to_le_bytes());
    }
    fs::write(path, bytes).map_err(|err| ArborError::Io {
        context: "bench_rivals::write_f32_bin",
        message: format!("failed writing '{}': {err}", path.display()),
    })?;
    Ok(path.display().to_string())
}

fn write_f64_bin(path: &Path, data: &[f64]) -> arborsum::Result<String> {
    let mut bytes = Vec::with_capacity(data.len() * 8);
    for &v in data {
        bytes.extend_from_slice(&v.to_le_bytes());
    }
    fs::write(path, bytes).map_err(|err| ArborError::Io {
        context: "bench_rivals::write_f64_bin",
        message: format!("failed writing '{}': {err}", path.display()),
    })?;
    Ok(path.display().to_string())
}

fn write_u32_bin(path: &Path, data: &[u32]) -> arborsum::Result<String> {
    let mut bytes = Vec::with_capacity(data.len() * 4);
    for &v in data {
        bytes.extend_from_slice(&v.to_le_bytes());
    }
    fs::write(path, bytes).map_err(|err| ArborError::Io {
        context: "bench_rivals::write_u32_bin",
        message: format!("failed writing '{}': {err}", path.display()),
    })?;
    Ok(path.display().to_string())
}

fn read_f64_bin(path: &str, expected_len: usize) -> arborsum::Result<Vec<f64>> {
    let bytes = fs::read(path).map_err(|err| ArborError::Io {
        context: "bench_rivals::read_f64_bin",
        message: format!("failed reading '{path}': {err}"),
    })?;
    let expected_bytes = expected_len * 8;
    if bytes.len() != expected_bytes {
        return Err(ArborError::ShapeMismatch {
            context: "bench_rivals::read_f64_bin",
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

// ============================================================================
// Deterministic Synthetic Datasets
// ============================================================================

struct GbdtDatasetSplit {
    n_train: usize,
    n_test: usize,
    n_cols: usize,
    x_train: Vec<f32>,
    x_test: Vec<f32>,
    y_reg_train: Vec<f32>,
    y_reg_test: Vec<f32>,
    y_bin_train: Vec<f32>,
    y_bin_test: Vec<f32>,
    y_mc_train: Vec<f32>,
    y_mc_test: Vec<f32>,
    y_pos_train: Vec<f32>,
    y_pos_test: Vec<f32>,
    y_rank_train: Vec<f32>,
    y_rank_test: Vec<f32>,
    y_multi_train: Vec<f32>,
    y_multi_test: Vec<f32>,
    rank_groups_train: Vec<u32>,
    rank_groups_test: Vec<u32>,
}

fn build_groups(n_rows: usize, group_size: usize) -> Vec<u32> {
    let mut groups = Vec::with_capacity(n_rows.div_ceil(group_size));
    let mut rem = n_rows;
    while rem > 0 {
        let g = rem.min(group_size);
        groups.push(g as u32);
        rem -= g;
    }
    groups
}

fn generate_gbdt_split(
    n_train: usize,
    n_test: usize,
    n_cols: usize,
    seed: u64,
) -> GbdtDatasetSplit {
    let n_total = n_train + n_test;
    let mut rng = Xoshiro256PlusPlus::from_seed(seed ^ 0xA1B2_0001);
    let mut x_all = vec![0.0_f32; n_total * n_cols];
    let mut y_reg = vec![0.0_f32; n_total];
    let mut y_bin = vec![0.0_f32; n_total];
    let mut y_mc = vec![0.0_f32; n_total];
    let mut y_pos = vec![0.0_f32; n_total];
    let mut y_rank = vec![0.0_f32; n_total];
    let mut y_multi = vec![0.0_f32; n_total * 3];

    for r in 0..n_total {
        let base = r * n_cols;
        let mut s = 0.0_f64;
        for c in 0..n_cols {
            let v = (rng.next_f64() - 0.5) * 4.0;
            x_all[base + c] = v as f32;
            match c {
                0 => s += 1.8 * v + 0.35 * v * v,
                1 => s -= 1.4 * v,
                2 => s += 0.9 * (v.sin()),
                3 => s -= 0.7 * v,
                4 => s += 0.5 * v,
                5 => s -= 0.4 * v,
                _ => {}
            }
        }
        let noise = (rng.next_f64() - 0.5) * 0.6;
        let y = s + noise;
        y_reg[r] = y as f32;
        y_bin[r] = if y > 0.25 { 1.0 } else { 0.0 };
        y_mc[r] = if y < -1.1 {
            0.0
        } else if y < 0.2 {
            1.0
        } else if y < 1.5 {
            2.0
        } else {
            3.0
        };
        // Strictly positive smooth target for MAPE / Poisson / Tweedie / Gamma.
        y_pos[r] = ((0.35 * y).clamp(-2.5, 2.5).exp() * 2.5 + 0.5) as f32;
        y_rank[r] = ((y + 3.0).clamp(0.0, 4.99)).floor() as f32;
        // Correlated 3-target matrix for MultiRMSE (K = 3).
        let x0 = f64::from(x_all[base]);
        let x1 = f64::from(x_all[base + 1]);
        let x2 = f64::from(x_all[base + 2.min(n_cols - 1)]);
        let x3 = f64::from(x_all[base + 3.min(n_cols - 1)]);
        let n1 = (rng.next_f64() - 0.5) * 0.5;
        let n2 = (rng.next_f64() - 0.5) * 0.5;
        y_multi[r * 3] = y as f32;
        y_multi[r * 3 + 1] = (0.6 * y - 0.8 * x0 + 0.5 * x2 + n1) as f32;
        y_multi[r * 3 + 2] = (-0.5 * y + 0.9 * x1 - 0.6 * x3 + n2) as f32;
    }

    let split_x = n_train * n_cols;
    GbdtDatasetSplit {
        n_train,
        n_test,
        n_cols,
        x_train: x_all[..split_x].to_vec(),
        x_test: x_all[split_x..].to_vec(),
        y_reg_train: y_reg[..n_train].to_vec(),
        y_reg_test: y_reg[n_train..].to_vec(),
        y_bin_train: y_bin[..n_train].to_vec(),
        y_bin_test: y_bin[n_train..].to_vec(),
        y_mc_train: y_mc[..n_train].to_vec(),
        y_mc_test: y_mc[n_train..].to_vec(),
        y_pos_train: y_pos[..n_train].to_vec(),
        y_pos_test: y_pos[n_train..].to_vec(),
        y_rank_train: y_rank[..n_train].to_vec(),
        y_rank_test: y_rank[n_train..].to_vec(),
        y_multi_train: y_multi[..n_train * 3].to_vec(),
        y_multi_test: y_multi[n_train * 3..].to_vec(),
        rank_groups_train: build_groups(n_train, 20),
        rank_groups_test: build_groups(n_test, 20),
    }
}

/// Generates a strictly tie-free continuous `f64` dataset (all unique feature values per column,
/// zero `NaN`s) for exact CART vs scikit-learn split & prediction parity (`<= 1e-10`).
struct CartExactData {
    n_train: usize,
    n_test: usize,
    n_cols: usize,
    x_train: Vec<f64>,
    x_test: Vec<f64>,
    y_reg_train: Vec<f64>,
    y_cls_train: Vec<f64>,
}

fn generate_cart_exact_data(
    n_train: usize,
    n_test: usize,
    n_cols: usize,
    seed: u64,
) -> CartExactData {
    let n_total = n_train + n_test;
    let mut rng = Xoshiro256PlusPlus::from_seed(seed ^ 0xCA27_0001);
    let mut x_all = vec![0.0_f64; n_total * n_cols];
    let mut y_reg = vec![0.0_f64; n_total];
    let mut y_cls = vec![0.0_f64; n_total];

    for r in 0..n_total {
        let base = r * n_cols;
        let mut s = 0.0_f64;
        for c in 0..n_cols {
            // Add tiny unique deterministic row offset so every column value is strictly distinct.
            let v = (rng.next_f64() - 0.5) * 6.0 + (r as f64) * 1.13e-7 + (c as f64) * 3.7e-6;
            x_all[base + c] = v;
            match c {
                0 => s += 2.1 * v + 0.4 * v * v,
                1 => s -= 1.6 * v,
                2 => s += 1.1 * v.sin(),
                3 => s -= 0.8 * v,
                _ => s += 0.05 * v,
            }
        }
        let y = s + (rng.next_f64() - 0.5) * 0.35;
        y_reg[r] = y;
        y_cls[r] = if y < -1.2 {
            0.0
        } else if y < 0.3 {
            1.0
        } else if y < 2.0 {
            2.0
        } else {
            3.0
        };
    }

    let split_x = n_train * n_cols;
    CartExactData {
        n_train,
        n_test,
        n_cols,
        x_train: x_all[..split_x].to_vec(),
        x_test: x_all[split_x..].to_vec(),
        y_reg_train: y_reg[..n_train].to_vec(),
        y_cls_train: y_cls[..n_train].to_vec(),
    }
}

struct IsolationData {
    n_rows: usize,
    n_cols: usize,
    x_f32: Vec<f32>,
    is_outlier: Vec<f32>,
}

fn generate_isolation_data(n_rows: usize, n_cols: usize, seed: u64) -> IsolationData {
    let mut rng = Xoshiro256PlusPlus::from_seed(seed ^ 0x150F_0001);
    let n_outliers = (n_rows / 20).max(8);
    let mut x_f32 = vec![0.0_f32; n_rows * n_cols];
    let mut is_outlier = vec![0.0_f32; n_rows];

    for (r, flag) in is_outlier.iter_mut().enumerate() {
        let outlier = r < n_outliers;
        *flag = if outlier { 1.0 } else { 0.0 };
        let base = r * n_cols;
        for c in 0..n_cols {
            let v = if outlier {
                let sign = if (r + c).is_multiple_of(2) { 1.0 } else { -1.0 };
                sign * (6.0 + rng.next_f64() * 3.0)
            } else {
                (rng.next_f64() - 0.5) * 2.0
            };
            x_f32[base + c] = v as f32;
        }
    }
    IsolationData {
        n_rows,
        n_cols,
        x_f32,
        is_outlier,
    }
}

// ============================================================================
// Driver Request / Response Schemas
// ============================================================================

#[derive(Serialize)]
struct DriverRequest {
    work_dir: String,
    threads_nt: usize,
    warmups: usize,
    repeats: usize,
    seed: u64,
    gbdt: Option<DriverGbdtReq>,
    forest: Option<DriverForestReq>,
    shap: Option<DriverShapReq>,
    #[serde(skip_serializing_if = "Option::is_none")]
    math: Option<DriverMathReq>,
}

#[derive(Serialize)]
struct DriverMathReq {
    n_elems: usize,
    x_exp_f64: String,
    x_ln_f64: String,
    x_ln1p_f64: String,
    x_sigmoid_f64: String,
}

#[derive(Serialize)]
struct DriverGbdtReq {
    n_train: usize,
    n_test: usize,
    n_cols: usize,
    n_estimators: u32,
    n_estimators_multiclass: u32,
    max_depth: u32,
    num_leaves: u32,
    learning_rate: f64,
    reg_lambda: f64,
    max_bin: u16,
    x_train_f32: String,
    x_test_f32: String,
    y_reg_train: String,
    y_bin_train: String,
    y_mc_train: String,
    y_pos_train: String,
    y_rank_train: String,
    y_multi_train: String,
    rank_groups_train: String,
}

#[derive(Serialize)]
struct DriverForestReq {
    cart_n_train: usize,
    cart_n_test: usize,
    cart_n_cols: usize,
    cart_max_depth: u32,
    cart_min_samples_leaf: u32,
    cart_x_train_f64: String,
    cart_x_test_f64: String,
    cart_y_reg_train_f64: String,
    cart_y_cls_train_f64: String,
    n_train: usize,
    n_test: usize,
    n_cols: usize,
    n_trees: u32,
    max_depth: u32,
    min_samples_leaf: u32,
    x_train_f32: String,
    x_test_f32: String,
    y_reg_train: String,
    y_cls_train: String,
    iso_n_rows: usize,
    iso_n_cols: usize,
    iso_n_trees: u32,
    iso_x_f32: String,
}

#[derive(Serialize)]
struct DriverShapReq {
    n_train: usize,
    n_eval: usize,
    n_bg: usize,
    n_cols: usize,
    n_trees: u32,
    max_depth: u32,
    x_train_f32: String,
    y_train_f32: String,
    y_mc_train_f32: String,
    x_eval_f32: String,
    x_bg_f32: String,
}

#[derive(Deserialize)]
struct DriverResponse {
    versions: BTreeMap<String, String>,
    gbdt: Option<DriverGbdtResp>,
    forest: Option<DriverForestResp>,
    shap: Option<DriverShapResp>,
    #[serde(default)]
    math: Option<DriverMathResp>,
}

#[derive(Deserialize)]
struct DriverMathResp {
    entries: Vec<DriverMathItem>,
}

#[derive(Deserialize)]
struct DriverMathItem {
    kernel: String,
    rival_engine: String,
    rival_1t_ms: f64,
    out_path: String,
}

#[derive(Deserialize)]
struct DriverGbdtResp {
    training: Vec<DriverGbdtTrainItem>,
    exported_models: Vec<DriverExportedModel>,
}

#[derive(Deserialize)]
struct DriverGbdtTrainItem {
    task: String,
    engine: String,
    train_1t_ms: f64,
    train_nt_ms: f64,
    predict_1t_ms: f64,
    predict_nt_ms: f64,
    raw_pred_path: String,
    note: String,
}

#[derive(Deserialize)]
struct DriverExportedModel {
    task: String,
    source: String,
    model_path: String,
    raw_pred_path: String,
    post_pred_path: String,
    rival_predict_1t_ms: f64,
    rival_predict_nt_ms: f64,
}

#[derive(Deserialize)]
struct DriverForestResp {
    cart: Vec<DriverCartItem>,
    ensembles: Vec<DriverForestEnsItem>,
}

#[derive(Deserialize)]
struct DriverCartItem {
    case_id: String,
    fit_1t_ms: f64,
    predict_1t_ms: f64,
    pred_path: String,
}

#[derive(Deserialize)]
struct DriverForestEnsItem {
    case_id: String,
    train_1t_ms: f64,
    train_nt_ms: f64,
    predict_1t_ms: f64,
    predict_nt_ms: f64,
    pred_path: String,
}

#[derive(Deserialize)]
struct DriverShapResp {
    lgb_model_path: String,
    xgb_model_path: String,
    lgb_pred_contrib_path: String,
    lgb_pred_contrib_1t_ms: f64,
    lgb_pred_contrib_nt_ms: f64,
    shap_lgb_pd_path: String,
    shap_lgb_pd_1t_ms: f64,
    shap_lgb_int_path: String,
    shap_lgb_int_1t_ms: f64,
    shap_lgb_inter_path: String,
    shap_lgb_inter_1t_ms: f64,
    xgb_pred_contribs_path: String,
    xgb_pred_contribs_1t_ms: f64,
    xgb_pred_contribs_nt_ms: f64,
    xgb_pred_interactions_path: String,
    xgb_pred_interactions_1t_ms: f64,
    xgb_pred_interactions_nt_ms: f64,
    shap_xgb_pd_path: String,
    shap_xgb_pd_1t_ms: f64,
    shap_xgb_inter_path: String,
    shap_xgb_inter_1t_ms: f64,
    #[serde(default)]
    cb_mc_shap_1t_ms: Option<f64>,
    #[serde(default)]
    cb_mc_shap_nt_ms: Option<f64>,
    #[serde(default)]
    shap_cb_mc_1t_ms: Option<f64>,
    #[serde(default)]
    cb_mc_inter_1t_ms: Option<f64>,
    #[serde(default)]
    cb_mc_inter_nt_ms: Option<f64>,
    #[serde(default)]
    cb_reg_inter_1t_ms: Option<f64>,
    #[serde(default)]
    cb_reg_inter_nt_ms: Option<f64>,
    #[serde(default)]
    shap_cb_reg_int_1t_ms: Option<f64>,
}

// ============================================================================
// Metric Evaluation Helpers
// ============================================================================

fn eval_gbdt_metric(
    task: &str,
    raw_preds: &[f64],
    split: &GbdtDatasetSplit,
    pool_1t: &ThreadPool,
) -> arborsum::Result<(&'static str, bool, f64)> {
    let targets_reg = EvalTargets::new(&split.y_reg_test);
    let targets_bin = EvalTargets::new(&split.y_bin_test);
    let targets_mc = EvalTargets::new(&split.y_mc_test);
    let targets_pos = EvalTargets::new(&split.y_pos_test);
    let targets_multi = EvalTargets::new(&split.y_multi_test);
    let targets_rank = EvalTargets {
        targets: FloatSlice::F32(&split.y_rank_test),
        weights: None,
        groups: Some(&split.rank_groups_test),
        row_indices: None,
    };

    match task {
        "l2" | "l2-fit-continue" | "rf" | "dart" => Ok((
            "rmse",
            false,
            Rmse.evaluate(raw_preds, &targets_reg, pool_1t)?,
        )),
        "binary" => Ok((
            "binary_logloss",
            false,
            BinaryLogLoss.evaluate(raw_preds, &targets_bin, pool_1t)?,
        )),
        "multiclass-softmax" => Ok((
            "multiclass_logloss",
            false,
            MulticlassLogLoss::new(4)?.evaluate(raw_preds, &targets_mc, pool_1t)?,
        )),
        "multiclass-ova" => Ok((
            "multiclass_ova_logloss",
            false,
            MulticlassOvaLogLoss::new(4)?.evaluate(raw_preds, &targets_mc, pool_1t)?,
        )),
        "huber" => Ok((
            "huber(1.0)",
            false,
            HuberLoss::new(1.0)?.evaluate(raw_preds, &targets_reg, pool_1t)?,
        )),
        "quantile" => Ok((
            "pinball(0.7)",
            false,
            QuantileLoss::new(0.7)?.evaluate(raw_preds, &targets_reg, pool_1t)?,
        )),
        "mape" => Ok((
            "mape",
            false,
            Mape.evaluate(raw_preds, &targets_pos, pool_1t)?,
        )),
        "poisson" => Ok((
            "poisson_dev",
            false,
            PoissonDeviance.evaluate(raw_preds, &targets_pos, pool_1t)?,
        )),
        "tweedie" => Ok((
            "tweedie_dev(1.5)",
            false,
            TweedieDeviance::new(1.5)?.evaluate(raw_preds, &targets_pos, pool_1t)?,
        )),
        "gamma" => Ok((
            "gamma_deviance",
            false,
            GammaDeviance.evaluate(raw_preds, &targets_pos, pool_1t)?,
        )),
        "multi-rmse" => Ok((
            "multi_rmse(K=3)",
            false,
            MultiRmse::new(3)?.evaluate(raw_preds, &targets_multi, pool_1t)?,
        )),
        "multi-quantile" => Ok((
            "multi_pinball(0.1,0.5,0.9)",
            false,
            MultiPinball::new(vec![0.1, 0.5, 0.9])?.evaluate(raw_preds, &targets_reg, pool_1t)?,
        )),
        "normal-nll" => Ok((
            "normal_nll",
            false,
            NormalNll.evaluate(raw_preds, &targets_reg, pool_1t)?,
        )),
        "lambdarank" | "xendcg" => Ok((
            "ndcg@10",
            true,
            NdcgAtK::new(Some(10))?.evaluate(raw_preds, &targets_rank, pool_1t)?,
        )),
        other => Err(ArborError::InvalidData {
            context: "bench_rivals::eval_gbdt_metric",
            reason: format!("unknown GBDT task '{other}'"),
        }),
    }
}

fn task_num_outputs(task: &str) -> usize {
    match task {
        "multiclass-softmax" | "multiclass-ova" => 4,
        "multi-rmse" | "multi-quantile" => 3,
        "normal-nll" => 2,
        _ => 1,
    }
}

fn rel_diff_pct(val: f64, baseline: f64) -> f64 {
    let denom = baseline.abs().max(1e-12);
    ((val - baseline) / denom) * 100.0
}

// ============================================================================
// Suite Runners (ArborSum side + Python Driver comparison)
// ============================================================================

#[allow(clippy::too_many_arguments)]
fn evaluate_gbdt_suite(
    split: &GbdtDatasetSplit,
    n_est: u32,
    n_est_mc: u32,
    max_depth: u32,
    num_leaves: u32,
    lr: f64,
    reg_lambda: f64,
    max_bin: u16,
    warmups: usize,
    repeats: usize,
    seed: u64,
    pool_1t: &ThreadPool,
    pool_nt: &ThreadPool,
    rival: &DriverGbdtResp,
) -> arborsum::Result<(Vec<RivalsGbdtEntry>, Vec<RivalsInteropEntry>)> {
    let n_threads = pool_nt.num_threads();
    let rm_tr = RowMajorView::try_new(&split.x_train, split.n_train, split.n_cols)?;
    let rm_te = RowMajorView::try_new(&split.x_test, split.n_test, split.n_cols)?;

    type GbdtTaskSpec<'a> = (&'static str, BoostingConfig, &'a [f32], Option<&'a [u32]>);
    let specs: Vec<GbdtTaskSpec<'_>> = vec![
        (
            "l2",
            BoostingConfig::l2().with_n_estimators(n_est),
            &split.y_reg_train,
            None,
        ),
        (
            "binary",
            BoostingConfig::binary().with_n_estimators(n_est),
            &split.y_bin_train,
            None,
        ),
        (
            "multiclass-softmax",
            BoostingConfig::multiclass(4).with_n_estimators(n_est_mc),
            &split.y_mc_train,
            None,
        ),
        (
            "multiclass-ova",
            BoostingConfig::multiclass_ova(4).with_n_estimators(n_est_mc),
            &split.y_mc_train,
            None,
        ),
        (
            "huber",
            BoostingConfig::huber(1.0).with_n_estimators(n_est),
            &split.y_reg_train,
            None,
        ),
        (
            "quantile",
            BoostingConfig::quantile(0.7).with_n_estimators(n_est),
            &split.y_reg_train,
            None,
        ),
        (
            "mape",
            BoostingConfig::mape().with_n_estimators(n_est),
            &split.y_pos_train,
            None,
        ),
        (
            "poisson",
            BoostingConfig::poisson(0.7).with_n_estimators(n_est),
            &split.y_pos_train,
            None,
        ),
        (
            "tweedie",
            BoostingConfig::tweedie(1.5).with_n_estimators(n_est),
            &split.y_pos_train,
            None,
        ),
        (
            "lambdarank",
            // Match LightGBM's default `lambdarank_truncation_level = 30` and XGBoost's
            // full-group training horizon while continuing to evaluate held-out `NdcgAtK(10)`.
            BoostingConfig::lambdarank(30).with_n_estimators(n_est),
            &split.y_rank_train,
            Some(&split.rank_groups_train),
        ),
        (
            "xendcg",
            BoostingConfig::xendcg_at(10).with_n_estimators(n_est),
            &split.y_rank_train,
            Some(&split.rank_groups_train),
        ),
        (
            "rf",
            BoostingConfig::l2()
                .with_rf()
                .with_n_estimators(n_est)
                .with_learning_rate(1.0)
                .with_subsample(0.8)
                .with_colsample_bytree(0.8),
            &split.y_reg_train,
            None,
        ),
        (
            "dart",
            BoostingConfig::l2()
                .with_dart(DartConfig::default())
                .with_n_estimators(n_est),
            &split.y_reg_train,
            None,
        ),
        (
            "gamma",
            BoostingConfig::gamma().with_n_estimators(n_est),
            &split.y_pos_train,
            None,
        ),
        (
            "multi-rmse",
            BoostingConfig::multi_rmse(3)
                .with_multi_output_strategy(MultiOutputStrategy::VectorLeaf)
                .with_n_estimators(n_est_mc),
            &split.y_multi_train,
            None,
        ),
        (
            "multi-quantile",
            BoostingConfig::multi_quantile(vec![0.1, 0.5, 0.9])
                .with_multi_output_strategy(MultiOutputStrategy::VectorLeaf)
                .with_n_estimators(n_est_mc),
            &split.y_reg_train,
            None,
        ),
        (
            "normal-nll",
            BoostingConfig::normal_nll()
                .with_multi_output_strategy(MultiOutputStrategy::VectorLeaf)
                .with_n_estimators(n_est),
            &split.y_reg_train,
            None,
        ),
    ];

    let mut entries = Vec::new();
    let mut arborsum_metrics: BTreeMap<String, f64> = BTreeMap::new();

    for (task, base, y_tr, groups) in specs {
        let base_lr = if task == "rf" { 1.0 } else { lr };
        let cfg_common = {
            let c = base
                .with_learning_rate(base_lr)
                .with_max_bin(max_bin)
                .with_reg_lambda(reg_lambda)
                .with_min_child_samples(20)
                .with_min_child_weight(1.0)
                .with_seed(seed)
                .with_deterministic(true);
            // Match CatBoost `RMSEWithUncertainty` symmetric depth-6 (`2^6 = 64` leaves)
            // topology transparently on `normal-nll` (sole rival is CatBoost).
            if task == "normal-nll" {
                c.with_oblivious(max_depth as usize)
            } else {
                c.with_leaf_wise(num_leaves, Some(max_depth))
            }
        };

        let b1 = GbdtBooster::new(cfg_common.clone().with_threads(1))?;
        let bnt = GbdtBooster::new(cfg_common.with_threads(n_threads))?;
        let opts = FitOptions {
            groups,
            ..FitOptions::default()
        };

        let train_1t_ms = time_median_ms(warmups, repeats, || {
            let m = b1.fit_row_major_f32_with_options(rm_tr, y_tr, opts)?;
            black_box(m.num_trees());
            Ok(())
        })?;

        let mut fitted: Option<GbdtModel> = None;
        let train_nt_ms = time_median_ms(warmups, repeats, || {
            let m = bnt.fit_row_major_f32_with_options(rm_tr, y_tr, opts)?;
            black_box(m.num_trees());
            fitted = Some(m);
            Ok(())
        })?;
        let model = fitted.ok_or_else(|| ArborError::InvalidData {
            context: "bench_rivals::gbdt",
            reason: format!("missing fitted ArborSum model for {task}"),
        })?;

        let k_out = task_num_outputs(task);
        let mut raw_buf = vec![0.0_f64; split.n_test * k_out];
        let pred_1t_ms = time_median_ms(warmups, repeats, || {
            model
                .ensemble()
                .predict_row_major_f32_into(rm_te, true, &mut raw_buf, pool_1t)?;
            black_box(&raw_buf);
            Ok(())
        })?;
        let pred_nt_ms = time_median_ms(warmups, repeats, || {
            model
                .ensemble()
                .predict_row_major_f32_into(rm_te, true, &mut raw_buf, pool_nt)?;
            black_box(&raw_buf);
            Ok(())
        })?;

        let (metric_name, higher_is_better, metric_value) =
            eval_gbdt_metric(task, &raw_buf, split, pool_1t)?;
        arborsum_metrics.insert(task.to_string(), metric_value);
        entries.push(RivalsGbdtEntry {
            task: task.to_string(),
            engine: "arborsum".to_string(),
            metric_name: metric_name.to_string(),
            higher_is_better,
            metric_value,
            rel_diff_vs_arborsum_pct: 0.0,
            train_1t_ms,
            train_nt_ms,
            predict_1t_ms: pred_1t_ms,
            predict_nt_ms: pred_nt_ms,
            note: if task == "normal-nll" {
                format!("oblivious d={max_depth} VectorLeaf (matched w/ CB)")
            } else {
                String::new()
            },
        });

        // Attach rival entries for this task immediately after ArborSum for clean table grouping.
        for item in rival.training.iter().filter(|r| r.task == task) {
            let rival_raw = read_f64_bin(&item.raw_pred_path, split.n_test * k_out)?;
            let (m_name, hib, m_val) = eval_gbdt_metric(task, &rival_raw, split, pool_1t)?;
            let base_val = arborsum_metrics.get(task).copied().unwrap_or(m_val);
            entries.push(RivalsGbdtEntry {
                task: task.to_string(),
                engine: item.engine.clone(),
                metric_name: m_name.to_string(),
                higher_is_better: hib,
                metric_value: m_val,
                rel_diff_vs_arborsum_pct: rel_diff_pct(m_val, base_val),
                train_1t_ms: item.train_1t_ms,
                train_nt_ms: item.train_nt_ms,
                predict_1t_ms: item.predict_1t_ms,
                predict_nt_ms: item.predict_nt_ms,
                note: item.note.clone(),
            });
        }
    }

    // 18. L2 incremental continuation (`fit_continue` vs one-shot 0-ULP + LightGBM/XGBoost).
    {
        let task = "l2-fit-continue";
        let r1 = (n_est / 2).max(1);
        let r2 = (n_est - r1).max(1);
        let kinds = vec![FeatureKind::Numerical; split.n_cols];
        let (qds, mappers) = QuantizedDataset::from_block(
            RowBlockView::from(rm_tr),
            &kinds,
            &BinningConfig::default().with_max_bin(max_bin),
            &DeterminismConfig::default(),
            pool_nt,
        )?;
        let base_cfg = BoostingConfig::l2()
            .with_leaf_wise(num_leaves, Some(max_depth))
            .with_learning_rate(lr)
            .with_max_bin(max_bin)
            .with_reg_lambda(reg_lambda)
            .with_min_child_samples(20)
            .with_min_child_weight(1.0)
            .with_seed(seed)
            .with_deterministic(true);
        let b1_first = GbdtBooster::new(base_cfg.clone().with_n_estimators(r1).with_threads(1))?;
        let bnt_first = GbdtBooster::new(
            base_cfg
                .clone()
                .with_n_estimators(r1)
                .with_threads(n_threads),
        )?;
        let b1_cont =
            GbdtBooster::new(base_cfg.clone().with_n_estimators(r1 + r2).with_threads(1))?;
        let bnt_cont = GbdtBooster::new(
            base_cfg
                .clone()
                .with_n_estimators(r1 + r2)
                .with_threads(n_threads),
        )?;
        let oneshot = bnt_cont.fit_quantized_with_pool(
            &qds,
            &mappers,
            &split.y_reg_train,
            FitOptions::new(),
            pool_nt,
        )?;

        let train_1t_ms = time_median_ms(warmups, repeats, || {
            let first = b1_first.fit_quantized_with_pool(
                &qds,
                &mappers,
                &split.y_reg_train,
                FitOptions::new(),
                pool_1t,
            )?;
            let m = b1_cont.fit_continue_with_options(
                &first,
                &qds,
                &mappers,
                &split.y_reg_train,
                r2,
                FitOptions::new(),
            )?;
            black_box(m.num_trees());
            Ok(())
        })?;
        let mut fitted_cont: Option<GbdtModel> = None;
        let train_nt_ms = time_median_ms(warmups, repeats, || {
            let first = bnt_first.fit_quantized_with_pool(
                &qds,
                &mappers,
                &split.y_reg_train,
                FitOptions::new(),
                pool_nt,
            )?;
            let m = bnt_cont.fit_continue_with_options(
                &first,
                &qds,
                &mappers,
                &split.y_reg_train,
                r2,
                FitOptions::new(),
            )?;
            black_box(m.num_trees());
            fitted_cont = Some(m);
            Ok(())
        })?;
        let cont_model = fitted_cont.ok_or_else(|| ArborError::InvalidData {
            context: "bench_rivals::fit_continue",
            reason: "missing continued model".to_string(),
        })?;
        let exact_oneshot = cont_model.ensemble() == oneshot.ensemble();

        let mut raw_buf = vec![0.0_f64; split.n_test];
        let pred_1t_ms = time_median_ms(warmups, repeats, || {
            cont_model
                .ensemble()
                .predict_row_major_f32_into(rm_te, true, &mut raw_buf, pool_1t)?;
            black_box(&raw_buf);
            Ok(())
        })?;
        let pred_nt_ms = time_median_ms(warmups, repeats, || {
            cont_model
                .ensemble()
                .predict_row_major_f32_into(rm_te, true, &mut raw_buf, pool_nt)?;
            black_box(&raw_buf);
            Ok(())
        })?;
        let (metric_name, higher_is_better, metric_value) =
            eval_gbdt_metric(task, &raw_buf, split, pool_1t)?;
        arborsum_metrics.insert(task.to_string(), metric_value);
        entries.push(RivalsGbdtEntry {
            task: task.to_string(),
            engine: "arborsum".to_string(),
            metric_name: metric_name.to_string(),
            higher_is_better,
            metric_value,
            rel_diff_vs_arborsum_pct: 0.0,
            train_1t_ms,
            train_nt_ms,
            predict_1t_ms: pred_1t_ms,
            predict_nt_ms: pred_nt_ms,
            note: format!("fit_continue ({r1}+{r2} rounds, 0-ULP==oneshot:{exact_oneshot})"),
        });

        for item in rival.training.iter().filter(|r| r.task == task) {
            let rival_raw = read_f64_bin(&item.raw_pred_path, split.n_test)?;
            let (m_name, hib, m_val) = eval_gbdt_metric(task, &rival_raw, split, pool_1t)?;
            let base_val = arborsum_metrics.get(task).copied().unwrap_or(m_val);
            entries.push(RivalsGbdtEntry {
                task: task.to_string(),
                engine: item.engine.clone(),
                metric_name: m_name.to_string(),
                higher_is_better: hib,
                metric_value: m_val,
                rel_diff_vs_arborsum_pct: rel_diff_pct(m_val, base_val),
                train_1t_ms: item.train_1t_ms,
                train_nt_ms: item.train_nt_ms,
                predict_1t_ms: item.predict_1t_ms,
                predict_nt_ms: item.predict_nt_ms,
                note: item.note.clone(),
            });
        }
    }

    // Suite 1b: Imported LightGBM / XGBoost exact inference parity & speed.
    let mut interop = Vec::with_capacity(rival.exported_models.len());
    for exp in &rival.exported_models {
        let content = fs::read_to_string(&exp.model_path).map_err(|err| ArborError::Io {
            context: "bench_rivals::interop",
            message: format!("failed reading '{}': {err}", exp.model_path),
        })?;
        let ens = match exp.source.as_str() {
            "lightgbm" => TreeEnsemble::from_lightgbm_text(&content)?,
            "xgboost" => TreeEnsemble::from_xgboost_json(&content)?,
            other => {
                return Err(ArborError::InvalidData {
                    context: "bench_rivals::interop",
                    reason: format!("unknown interop source '{other}'"),
                });
            }
        };
        let k_out = ens.num_outputs();
        let rival_raw = read_f64_bin(&exp.raw_pred_path, split.n_test * k_out)?;
        let rival_post = read_f64_bin(&exp.post_pred_path, split.n_test * k_out)?;

        let mut arbor_raw = vec![0.0_f64; split.n_test * k_out];
        let mut arbor_post = vec![0.0_f64; split.n_test * k_out];
        ens.predict_row_major_f32_into(rm_te, true, &mut arbor_raw, pool_1t)?;

        let arborsum_1t_ms = time_median_ms(warmups, repeats, || {
            ens.predict_row_major_f32_into(rm_te, false, &mut arbor_post, pool_1t)?;
            black_box(&arbor_post);
            Ok(())
        })?;
        let arborsum_nt_ms = time_median_ms(warmups, repeats, || {
            ens.predict_row_major_f32_into(rm_te, false, &mut arbor_post, pool_nt)?;
            black_box(&arbor_post);
            Ok(())
        })?;

        let max_raw = max_abs_diff_f64(&arbor_raw, &rival_raw);
        let max_post = max_abs_diff_f64(&arbor_post, &rival_post);
        let tol = if exp.source == "lightgbm" {
            RIVALS_LGB_INTEROP_TOL
        } else {
            RIVALS_XGB_INTEROP_TOL
        };
        interop.push(RivalsInteropEntry {
            task: exp.task.clone(),
            source: exp.source.clone(),
            num_trees: ens.num_trees(),
            max_abs_diff_raw: max_raw,
            max_abs_diff_post: max_post,
            tolerance: tol,
            parity_pass: max_raw <= tol && max_post <= tol,
            arborsum_1t_ms,
            arborsum_nt_ms,
            rival_1t_ms: exp.rival_predict_1t_ms,
            rival_nt_ms: exp.rival_predict_nt_ms,
        });
    }

    Ok((entries, interop))
}

#[allow(clippy::too_many_arguments)]
fn evaluate_forest_suite(
    cart_data: &CartExactData,
    cart_depth: u32,
    cart_min_leaf: u32,
    split: &GbdtDatasetSplit,
    iso: &IsolationData,
    n_trees: u32,
    max_depth: u32,
    min_leaf: u32,
    iso_trees: u32,
    warmups: usize,
    repeats: usize,
    seed: u64,
    pool_1t: &ThreadPool,
    pool_nt: &ThreadPool,
    rival: &DriverForestResp,
) -> arborsum::Result<(Vec<RivalsCartParityEntry>, Vec<RivalsForestEntry>)> {
    let n_threads = pool_nt.num_threads();

    // 2a: Exact single-tree CART vs scikit-learn DecisionTree*
    let cx_tr = RowMajorView::try_new(&cart_data.x_train, cart_data.n_train, cart_data.n_cols)?;
    let cx_te = RowMajorView::try_new(&cart_data.x_test, cart_data.n_test, cart_data.n_cols)?;

    let mut cart_parity = Vec::with_capacity(3);
    for sk in &rival.cart {
        match sk.case_id.as_str() {
            "cart-reg-exact" => {
                let cart = CartRegressor::new(
                    CartConfig::default()
                        .with_split_strategy(SplitStrategy::Exact)
                        .with_max_depth(cart_depth)
                        .with_min_samples_leaf(cart_min_leaf)
                        .with_threads(1)
                        .with_seed(seed),
                )?;
                let mut fitted = None;
                let fit_ms = time_median_ms(warmups, repeats, || {
                    let m = cart.fit_row_major_f64(cx_tr, &cart_data.y_reg_train)?;
                    black_box(m.ensemble().num_trees());
                    fitted = Some(m);
                    Ok(())
                })?;
                let model = fitted.ok_or_else(|| ArborError::InvalidData {
                    context: "bench_rivals::cart",
                    reason: "missing cart reg".to_string(),
                })?;
                let mut out = vec![0.0_f64; cart_data.n_test];
                let pred_ms = time_median_ms(warmups, repeats, || {
                    model.predict_row_major_f64_seq_into(cx_te, &mut out)?;
                    black_box(&out);
                    Ok(())
                })?;
                let sk_pred = read_f64_bin(&sk.pred_path, cart_data.n_test)?;
                let diff = max_abs_diff_f64(&out, &sk_pred);
                cart_parity.push(RivalsCartParityEntry {
                    case_id: sk.case_id.clone(),
                    max_abs_diff: diff,
                    tolerance: RIVALS_CART_EXACT_TOL,
                    parity_pass: diff <= RIVALS_CART_EXACT_TOL,
                    arborsum_fit_1t_ms: fit_ms,
                    sklearn_fit_1t_ms: sk.fit_1t_ms,
                    arborsum_predict_1t_ms: pred_ms,
                    sklearn_predict_1t_ms: sk.predict_1t_ms,
                });
            }
            "cart-clf-exact-gini" | "cart-clf-exact-entropy-ln" => {
                let crit = if sk.case_id == "cart-clf-exact-gini" {
                    ClassificationCriterion::Gini
                } else {
                    ClassificationCriterion::EntropyLn
                };
                let cart = CartClassifier::new(
                    CartConfig::default()
                        .with_split_strategy(SplitStrategy::Exact)
                        .with_max_depth(cart_depth)
                        .with_min_samples_leaf(cart_min_leaf)
                        .with_threads(1)
                        .with_seed(seed),
                    crit,
                )?;
                let mut fitted = None;
                let fit_ms = time_median_ms(warmups, repeats, || {
                    let m = cart.fit_row_major_f64(cx_tr, &cart_data.y_cls_train)?;
                    black_box(m.ensemble().num_trees());
                    fitted = Some(m);
                    Ok(())
                })?;
                let model = fitted.ok_or_else(|| ArborError::InvalidData {
                    context: "bench_rivals::cart",
                    reason: "missing cart clf".to_string(),
                })?;
                let mut out = vec![0.0_f64; cart_data.n_test * 4];
                let pred_ms = time_median_ms(warmups, repeats, || {
                    model.predict_proba_row_major_f64_seq_into(cx_te, &mut out)?;
                    black_box(&out);
                    Ok(())
                })?;
                let sk_pred = read_f64_bin(&sk.pred_path, cart_data.n_test * 4)?;
                let diff = max_abs_diff_f64(&out, &sk_pred);
                cart_parity.push(RivalsCartParityEntry {
                    case_id: sk.case_id.clone(),
                    max_abs_diff: diff,
                    tolerance: RIVALS_CART_EXACT_TOL,
                    parity_pass: diff <= RIVALS_CART_EXACT_TOL,
                    arborsum_fit_1t_ms: fit_ms,
                    sklearn_fit_1t_ms: sk.fit_1t_ms,
                    arborsum_predict_1t_ms: pred_ms,
                    sklearn_predict_1t_ms: sk.predict_1t_ms,
                });
            }
            _ => {}
        }
    }

    // 2b: Forest Ensembles (RF Reg/Clf Hist & Exact, ET Reg/Clf, IsolationForest vs sklearn)
    let rm_tr = RowMajorView::try_new(&split.x_train, split.n_train, split.n_cols)?;
    let rm_te = RowMajorView::try_new(&split.x_test, split.n_test, split.n_cols)?;
    let reg_targets = EvalTargets::new(&split.y_reg_test);
    let iso_view = RowMajorView::try_new(&iso.x_f32, iso.n_rows, iso.n_cols)?;
    let iso_targets = EvalTargets::new(&iso.is_outlier);

    let mut ensembles = Vec::new();
    let find_sk = |id: &str| rival.ensembles.iter().find(|e| e.case_id == id);

    // RF Regressor (Histogram & Exact vs sklearn)
    for (eng_label, strat) in [
        ("arborsum-hist", SplitStrategy::Histogram),
        ("arborsum-exact", SplitStrategy::Exact),
    ] {
        let base = RandomForestConfig::default()
            .with_n_trees(n_trees)
            .with_split_strategy(strat)
            .with_max_depth(max_depth)
            .with_min_samples_leaf(min_leaf)
            .with_max_features(MaxFeatures::Sqrt)
            .with_seed(seed);
        let rf1 = RandomForestRegressor::new(base.with_threads(1))?;
        let rfnt = RandomForestRegressor::new(base.with_threads(n_threads))?;
        let t1 = time_median_ms(warmups, repeats, || {
            let m = rf1.fit_row_major_f32(rm_tr, &split.y_reg_train)?;
            black_box(m.ensemble().num_trees());
            Ok(())
        })?;
        let mut fitted = None;
        let tnt = time_median_ms(warmups, repeats, || {
            let m = rfnt.fit_row_major_f32(rm_tr, &split.y_reg_train)?;
            black_box(m.ensemble().num_trees());
            fitted = Some(m);
            Ok(())
        })?;
        let m = fitted.ok_or_else(|| ArborError::InvalidData {
            context: "bench_rivals::forest",
            reason: "missing rf-reg".to_string(),
        })?;
        let mut out = vec![0.0_f64; split.n_test];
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
        let rmse_val = Rmse.evaluate(&out, &reg_targets, pool_1t)?;
        ensembles.push(RivalsForestEntry {
            case_id: "rf-reg".to_string(),
            engine: eng_label.to_string(),
            metric_name: "rmse".to_string(),
            metric_value: rmse_val,
            train_1t_ms: t1,
            train_nt_ms: tnt,
            predict_1t_ms: p1,
            predict_nt_ms: pnt,
        });
    }
    if let Some(sk) = find_sk("rf-reg") {
        let preds = read_f64_bin(&sk.pred_path, split.n_test)?;
        let rmse_val = Rmse.evaluate(&preds, &reg_targets, pool_1t)?;
        ensembles.push(RivalsForestEntry {
            case_id: "rf-reg".to_string(),
            engine: "sklearn".to_string(),
            metric_name: "rmse".to_string(),
            metric_value: rmse_val,
            train_1t_ms: sk.train_1t_ms,
            train_nt_ms: sk.train_nt_ms,
            predict_1t_ms: sk.predict_1t_ms,
            predict_nt_ms: sk.predict_nt_ms,
        });
    }

    // RF Classifier (Histogram & Exact vs sklearn)
    for (eng_label, strat) in [
        ("arborsum-hist", SplitStrategy::Histogram),
        ("arborsum-exact", SplitStrategy::Exact),
    ] {
        let base = RandomForestConfig::default()
            .with_n_trees(n_trees)
            .with_split_strategy(strat)
            .with_max_depth(max_depth)
            .with_min_samples_leaf(min_leaf)
            .with_max_features(MaxFeatures::Sqrt)
            .with_seed(seed);
        let rf1 = RandomForestClassifier::new(base.with_threads(1), ClassificationCriterion::Gini)?;
        let rfnt = RandomForestClassifier::new(
            base.with_threads(n_threads),
            ClassificationCriterion::Gini,
        )?;
        let t1 = time_median_ms(warmups, repeats, || {
            let m = rf1.fit_row_major_f32(rm_tr, &split.y_mc_train)?;
            black_box(m.ensemble().num_trees());
            Ok(())
        })?;
        let mut fitted = None;
        let tnt = time_median_ms(warmups, repeats, || {
            let m = rfnt.fit_row_major_f32(rm_tr, &split.y_mc_train)?;
            black_box(m.ensemble().num_trees());
            fitted = Some(m);
            Ok(())
        })?;
        let m = fitted.ok_or_else(|| ArborError::InvalidData {
            context: "bench_rivals::forest",
            reason: "missing rf-clf".to_string(),
        })?;
        let mut out = vec![0.0_f64; split.n_test * 4];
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
        let acc = multiclass_accuracy_from_probs(&split.y_mc_test, &out, 4)?;
        ensembles.push(RivalsForestEntry {
            case_id: "rf-clf".to_string(),
            engine: eng_label.to_string(),
            metric_name: "accuracy".to_string(),
            metric_value: acc,
            train_1t_ms: t1,
            train_nt_ms: tnt,
            predict_1t_ms: p1,
            predict_nt_ms: pnt,
        });
    }
    if let Some(sk) = find_sk("rf-clf") {
        let probs = read_f64_bin(&sk.pred_path, split.n_test * 4)?;
        let acc = multiclass_accuracy_from_probs(&split.y_mc_test, &probs, 4)?;
        ensembles.push(RivalsForestEntry {
            case_id: "rf-clf".to_string(),
            engine: "sklearn".to_string(),
            metric_name: "accuracy".to_string(),
            metric_value: acc,
            train_1t_ms: sk.train_1t_ms,
            train_nt_ms: sk.train_nt_ms,
            predict_1t_ms: sk.predict_1t_ms,
            predict_nt_ms: sk.predict_nt_ms,
        });
    }

    // ExtraTrees Regressor (Histogram & Exact vs sklearn)
    for (eng_label, strat) in [
        ("arborsum-hist", SplitStrategy::Histogram),
        ("arborsum-exact", SplitStrategy::Exact),
    ] {
        let base = ExtraTreesConfig::default()
            .with_n_trees(n_trees)
            .with_split_strategy(strat)
            .with_max_depth(max_depth)
            .with_min_samples_leaf(min_leaf)
            .with_max_features(MaxFeatures::Sqrt)
            .with_seed(seed);
        let et1 = ExtraTreesRegressor::new(base.with_threads(1))?;
        let etnt = ExtraTreesRegressor::new(base.with_threads(n_threads))?;
        let t1 = time_median_ms(warmups, repeats, || {
            let m = et1.fit_row_major_f32(rm_tr, &split.y_reg_train)?;
            black_box(m.ensemble().num_trees());
            Ok(())
        })?;
        let mut fitted = None;
        let tnt = time_median_ms(warmups, repeats, || {
            let m = etnt.fit_row_major_f32(rm_tr, &split.y_reg_train)?;
            black_box(m.ensemble().num_trees());
            fitted = Some(m);
            Ok(())
        })?;
        let m = fitted.ok_or_else(|| ArborError::InvalidData {
            context: "bench_rivals::forest",
            reason: "missing et-reg".to_string(),
        })?;
        let mut out = vec![0.0_f64; split.n_test];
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
        let rmse_val = Rmse.evaluate(&out, &reg_targets, pool_1t)?;
        ensembles.push(RivalsForestEntry {
            case_id: "et-reg".to_string(),
            engine: eng_label.to_string(),
            metric_name: "rmse".to_string(),
            metric_value: rmse_val,
            train_1t_ms: t1,
            train_nt_ms: tnt,
            predict_1t_ms: p1,
            predict_nt_ms: pnt,
        });
    }
    if let Some(sk) = find_sk("et-reg") {
        let preds = read_f64_bin(&sk.pred_path, split.n_test)?;
        let rmse_val = Rmse.evaluate(&preds, &reg_targets, pool_1t)?;
        ensembles.push(RivalsForestEntry {
            case_id: "et-reg".to_string(),
            engine: "sklearn".to_string(),
            metric_name: "rmse".to_string(),
            metric_value: rmse_val,
            train_1t_ms: sk.train_1t_ms,
            train_nt_ms: sk.train_nt_ms,
            predict_1t_ms: sk.predict_1t_ms,
            predict_nt_ms: sk.predict_nt_ms,
        });
    }

    // ExtraTrees Classifier (Histogram & Exact vs sklearn)
    for (eng_label, strat) in [
        ("arborsum-hist", SplitStrategy::Histogram),
        ("arborsum-exact", SplitStrategy::Exact),
    ] {
        let base = ExtraTreesConfig::default()
            .with_n_trees(n_trees)
            .with_split_strategy(strat)
            .with_max_depth(max_depth)
            .with_min_samples_leaf(min_leaf)
            .with_max_features(MaxFeatures::Sqrt)
            .with_seed(seed);
        let et1 = ExtraTreesClassifier::new(base.with_threads(1), ClassificationCriterion::Gini)?;
        let etnt =
            ExtraTreesClassifier::new(base.with_threads(n_threads), ClassificationCriterion::Gini)?;
        let t1 = time_median_ms(warmups, repeats, || {
            let m = et1.fit_row_major_f32(rm_tr, &split.y_mc_train)?;
            black_box(m.ensemble().num_trees());
            Ok(())
        })?;
        let mut fitted = None;
        let tnt = time_median_ms(warmups, repeats, || {
            let m = etnt.fit_row_major_f32(rm_tr, &split.y_mc_train)?;
            black_box(m.ensemble().num_trees());
            fitted = Some(m);
            Ok(())
        })?;
        let m = fitted.ok_or_else(|| ArborError::InvalidData {
            context: "bench_rivals::forest",
            reason: "missing et-clf".to_string(),
        })?;
        let mut out = vec![0.0_f64; split.n_test * 4];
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
        let acc = multiclass_accuracy_from_probs(&split.y_mc_test, &out, 4)?;
        ensembles.push(RivalsForestEntry {
            case_id: "et-clf".to_string(),
            engine: eng_label.to_string(),
            metric_name: "accuracy".to_string(),
            metric_value: acc,
            train_1t_ms: t1,
            train_nt_ms: tnt,
            predict_1t_ms: p1,
            predict_nt_ms: pnt,
        });
    }
    if let Some(sk) = find_sk("et-clf") {
        let probs = read_f64_bin(&sk.pred_path, split.n_test * 4)?;
        let acc = multiclass_accuracy_from_probs(&split.y_mc_test, &probs, 4)?;
        ensembles.push(RivalsForestEntry {
            case_id: "et-clf".to_string(),
            engine: "sklearn".to_string(),
            metric_name: "accuracy".to_string(),
            metric_value: acc,
            train_1t_ms: sk.train_1t_ms,
            train_nt_ms: sk.train_nt_ms,
            predict_1t_ms: sk.predict_1t_ms,
            predict_nt_ms: sk.predict_nt_ms,
        });
    }

    // IsolationForest
    {
        let base = IsolationForestConfig::default()
            .with_n_trees(iso_trees)
            .with_max_samples(SubsampleSpec::Count(iso.n_rows.min(256)))
            .with_seed(seed);
        let if1 = IsolationForest::new(base.with_threads(1))?;
        let ifnt = IsolationForest::new(base.with_threads(n_threads))?;
        let t1 = time_median_ms(warmups, repeats, || {
            let m = if1.fit_row_major_f32(iso_view)?;
            black_box(m.ensemble().num_trees());
            Ok(())
        })?;
        let mut fitted = None;
        let tnt = time_median_ms(warmups, repeats, || {
            let m = ifnt.fit_row_major_f32(iso_view)?;
            black_box(m.ensemble().num_trees());
            fitted = Some(m);
            Ok(())
        })?;
        let m = fitted.ok_or_else(|| ArborError::InvalidData {
            context: "bench_rivals::forest",
            reason: "missing isolation-forest".to_string(),
        })?;
        let mut scores = vec![0.0_f64; iso.n_rows];
        let p1 = time_median_ms(warmups, repeats, || {
            m.anomaly_score_block_into(RowBlockView::from(iso_view), &mut scores, pool_1t)?;
            black_box(&scores);
            Ok(())
        })?;
        let pnt = time_median_ms(warmups, repeats, || {
            m.anomaly_score_block_into(RowBlockView::from(iso_view), &mut scores, pool_nt)?;
            black_box(&scores);
            Ok(())
        })?;
        let auc = BinaryAuc.evaluate(&scores, &iso_targets, pool_1t)?;
        ensembles.push(RivalsForestEntry {
            case_id: "isolation-forest".to_string(),
            engine: "arborsum".to_string(),
            metric_name: "roc_auc".to_string(),
            metric_value: auc,
            train_1t_ms: t1,
            train_nt_ms: tnt,
            predict_1t_ms: p1,
            predict_nt_ms: pnt,
        });
    }
    if let Some(sk) = find_sk("isolation-forest") {
        let scores = read_f64_bin(&sk.pred_path, iso.n_rows)?;
        let auc = BinaryAuc.evaluate(&scores, &iso_targets, pool_1t)?;
        ensembles.push(RivalsForestEntry {
            case_id: "isolation-forest".to_string(),
            engine: "sklearn".to_string(),
            metric_name: "roc_auc".to_string(),
            metric_value: auc,
            train_1t_ms: sk.train_1t_ms,
            train_nt_ms: sk.train_nt_ms,
            predict_1t_ms: sk.predict_1t_ms,
            predict_nt_ms: sk.predict_nt_ms,
        });
    }

    Ok((cart_parity, ensembles))
}

#[allow(clippy::too_many_arguments)]
fn evaluate_shap_suite(
    x_train: &[f32],
    y_mc_train: &[f32],
    n_train: usize,
    x_eval: &[f32],
    n_eval: usize,
    x_bg: &[f32],
    n_bg: usize,
    n_cols: usize,
    n_trees: u32,
    max_depth: u32,
    seed: u64,
    warmups: usize,
    repeats: usize,
    pool_1t: &ThreadPool,
    pool_nt: &ThreadPool,
    rival: &DriverShapResp,
) -> arborsum::Result<Vec<RivalsShapEntry>> {
    let eval_view = RowMajorView::try_new(x_eval, n_eval, n_cols)?;
    let eval_block = RowBlockView::from(eval_view);
    let train_block = RowBlockView::from(RowMajorView::try_new(x_train, n_train, n_cols)?);
    let bg_block = RowBlockView::from(RowMajorView::try_new(x_bg, n_bg, n_cols)?);

    let main_len = n_eval * (n_cols + 1);
    let inter_len = n_eval * (n_cols * n_cols + 1);

    // Import exact LightGBM and XGBoost models saved by Python driver.
    let lgb_txt = fs::read_to_string(&rival.lgb_model_path).map_err(|err| ArborError::Io {
        context: "bench_rivals::shap",
        message: format!("failed reading '{}': {err}", rival.lgb_model_path),
    })?;
    let lgb_ens = TreeEnsemble::from_lightgbm_text(&lgb_txt)?;

    let xgb_json = fs::read_to_string(&rival.xgb_model_path).map_err(|err| ArborError::Io {
        context: "bench_rivals::shap",
        message: format!("failed reading '{}': {err}", rival.xgb_model_path),
    })?;
    let xgb_ens = TreeEnsemble::from_xgboost_json(&xgb_json)?;

    let mut entries = Vec::with_capacity(8);

    // --- LightGBM model: Linear, PathDependent, Interventional, Interactions ---
    let lgb_exp_lin = TreeShapExplainer::new(
        &lgb_ens,
        TreeShapConfig {
            algorithm: TreeShapAlgorithm::Linear,
            cover_source: CoverSource::Auto,
            parallelism: ParallelismConfig::default(),
        },
    )?;
    let mut out_lgb_lin = vec![0.0_f64; main_len];
    let lgb_lin_1t = time_median_ms(warmups, repeats, || {
        lgb_exp_lin.explain_block_into(eval_block, &mut out_lgb_lin, pool_1t)?;
        black_box(&out_lgb_lin);
        Ok(())
    })?;
    let lgb_lin_nt = time_median_ms(warmups, repeats, || {
        lgb_exp_lin.explain_block_into(eval_block, &mut out_lgb_lin, pool_nt)?;
        black_box(&out_lgb_lin);
        Ok(())
    })?;

    let shap_lgb_pd = read_f64_bin(&rival.shap_lgb_pd_path, main_len)?;
    let lgb_pc = read_f64_bin(&rival.lgb_pred_contrib_path, main_len)?;
    let diff_lgb_shap = max_abs_diff_f64(&out_lgb_lin, &shap_lgb_pd);
    let diff_lgb_pc = max_abs_diff_f64(&out_lgb_lin, &lgb_pc);

    entries.push(RivalsShapEntry {
        model_source: "lightgbm".to_string(),
        mode: "linear-treeshap".to_string(),
        rival_engine: "shap-cpp".to_string(),
        max_abs_diff: diff_lgb_shap,
        tolerance: RIVALS_SHAP_F64_TOL,
        parity_pass: diff_lgb_shap <= RIVALS_SHAP_F64_TOL,
        arborsum_1t_ms: lgb_lin_1t,
        arborsum_nt_ms: lgb_lin_nt,
        arborsum_cover_calib_1t_ms: None,
        arborsum_cover_calib_nt_ms: None,
        arborsum_total_1t_ms: None,
        arborsum_total_nt_ms: None,
        rival_1t_ms: rival.shap_lgb_pd_1t_ms,
        rival_nt_ms: None,
        note: "shap wheel is 1T C++".to_string(),
    });
    entries.push(RivalsShapEntry {
        model_source: "lightgbm".to_string(),
        mode: "linear-treeshap".to_string(),
        rival_engine: "lightgbm-pred-contrib".to_string(),
        max_abs_diff: diff_lgb_pc,
        tolerance: RIVALS_SHAP_F64_TOL,
        parity_pass: diff_lgb_pc <= RIVALS_SHAP_F64_TOL,
        arborsum_1t_ms: lgb_lin_1t,
        arborsum_nt_ms: lgb_lin_nt,
        arborsum_cover_calib_1t_ms: None,
        arborsum_cover_calib_nt_ms: None,
        arborsum_total_1t_ms: None,
        arborsum_total_nt_ms: None,
        rival_1t_ms: rival.lgb_pred_contrib_1t_ms,
        rival_nt_ms: Some(rival.lgb_pred_contrib_nt_ms),
        note: "exact imported .txt".to_string(),
    });

    // PathDependent mode on LightGBM model
    let lgb_exp_pd = TreeShapExplainer::new(
        &lgb_ens,
        TreeShapConfig {
            algorithm: TreeShapAlgorithm::PathDependent,
            cover_source: CoverSource::Auto,
            parallelism: ParallelismConfig::default(),
        },
    )?;
    let mut out_lgb_pd = vec![0.0_f64; main_len];
    let lgb_pd_1t = time_median_ms(warmups, repeats, || {
        lgb_exp_pd.explain_block_into(eval_block, &mut out_lgb_pd, pool_1t)?;
        black_box(&out_lgb_pd);
        Ok(())
    })?;
    let lgb_pd_nt = time_median_ms(warmups, repeats, || {
        lgb_exp_pd.explain_block_into(eval_block, &mut out_lgb_pd, pool_nt)?;
        black_box(&out_lgb_pd);
        Ok(())
    })?;
    let diff_lgb_pd = max_abs_diff_f64(&out_lgb_pd, &shap_lgb_pd);
    entries.push(RivalsShapEntry {
        model_source: "lightgbm".to_string(),
        mode: "path-dependent".to_string(),
        rival_engine: "shap-cpp".to_string(),
        max_abs_diff: diff_lgb_pd,
        tolerance: RIVALS_SHAP_F64_TOL,
        parity_pass: diff_lgb_pd <= RIVALS_SHAP_F64_TOL,
        arborsum_1t_ms: lgb_pd_1t,
        arborsum_nt_ms: lgb_pd_nt,
        arborsum_cover_calib_1t_ms: None,
        arborsum_cover_calib_nt_ms: None,
        arborsum_total_1t_ms: None,
        arborsum_total_nt_ms: None,
        rival_1t_ms: rival.shap_lgb_pd_1t_ms,
        rival_nt_ms: None,
        note: "O(TLD^2) vs shap 1T".to_string(),
    });

    // Interventional TreeSHAP on LightGBM model
    let lgb_exp_int =
        InterventionalTreeShapExplainer::new(&lgb_ens, bg_block, ParallelismConfig::default())?;
    let mut out_lgb_int = vec![0.0_f64; main_len];
    let lgb_int_1t = time_median_ms(warmups, repeats, || {
        lgb_exp_int.explain_block_into(eval_block, &mut out_lgb_int, pool_1t)?;
        black_box(&out_lgb_int);
        Ok(())
    })?;
    let lgb_int_nt = time_median_ms(warmups, repeats, || {
        lgb_exp_int.explain_block_into(eval_block, &mut out_lgb_int, pool_nt)?;
        black_box(&out_lgb_int);
        Ok(())
    })?;
    let shap_lgb_int = read_f64_bin(&rival.shap_lgb_int_path, main_len)?;
    let diff_lgb_int = max_abs_diff_f64(&out_lgb_int, &shap_lgb_int);
    let mut pred_lgb_eval = vec![0.0_f64; n_eval];
    lgb_ens.predict_block_into(eval_block, true, &mut pred_lgb_eval, pool_1t)?;
    let stride = n_cols + 1;
    let mut arbor_int_eff_err = 0.0_f64;
    for r in 0..n_eval {
        let row_sum: f64 = out_lgb_int[r * stride..(r + 1) * stride].iter().sum();
        let err = (row_sum - pred_lgb_eval[r]).abs();
        if err > arbor_int_eff_err {
            arbor_int_eff_err = err;
        }
    }
    entries.push(RivalsShapEntry {
        model_source: "lightgbm".to_string(),
        mode: "interventional".to_string(),
        rival_engine: "shap-cpp".to_string(),
        max_abs_diff: diff_lgb_int,
        tolerance: RIVALS_SHAP_INTERVENTIONAL_F32_TOL,
        parity_pass: diff_lgb_int <= RIVALS_SHAP_INTERVENTIONAL_F32_TOL
            && arbor_int_eff_err <= RIVALS_LGB_INTEROP_TOL,
        arborsum_1t_ms: lgb_int_1t,
        arborsum_nt_ms: lgb_int_nt,
        arborsum_cover_calib_1t_ms: None,
        arborsum_cover_calib_nt_ms: None,
        arborsum_total_1t_ms: None,
        arborsum_total_nt_ms: None,
        rival_1t_ms: rival.shap_lgb_int_1t_ms,
        rival_nt_ms: None,
        note: format!("bg={n_bg}, arbor_eff={arbor_int_eff_err:.2e}; shap C++ indep uses f32"),
    });

    // Pairwise Interactions on LightGBM model
    let mut out_lgb_inter = vec![0.0_f64; inter_len];
    let lgb_inter_1t = time_median_ms(warmups, repeats, || {
        lgb_exp_lin.explain_interactions_block_into(eval_block, &mut out_lgb_inter, pool_1t)?;
        black_box(&out_lgb_inter);
        Ok(())
    })?;
    let lgb_inter_nt = time_median_ms(warmups, repeats, || {
        lgb_exp_lin.explain_interactions_block_into(eval_block, &mut out_lgb_inter, pool_nt)?;
        black_box(&out_lgb_inter);
        Ok(())
    })?;
    let shap_lgb_inter = read_f64_bin(&rival.shap_lgb_inter_path, inter_len)?;
    let diff_lgb_inter = max_abs_diff_f64(&out_lgb_inter, &shap_lgb_inter);
    entries.push(RivalsShapEntry {
        model_source: "lightgbm".to_string(),
        mode: "interactions".to_string(),
        rival_engine: "shap-cpp".to_string(),
        max_abs_diff: diff_lgb_inter,
        tolerance: RIVALS_SHAP_F64_TOL,
        parity_pass: diff_lgb_inter <= RIVALS_SHAP_F64_TOL,
        arborsum_1t_ms: lgb_inter_1t,
        arborsum_nt_ms: lgb_inter_nt,
        arborsum_cover_calib_1t_ms: None,
        arborsum_cover_calib_nt_ms: None,
        arborsum_total_1t_ms: None,
        arborsum_total_nt_ms: None,
        rival_1t_ms: rival.shap_lgb_inter_1t_ms,
        rival_nt_ms: None,
        note: "P x P symmetric + bias".to_string(),
    });

    // --- XGBoost model: calibrate exact covers via from_background_cover(x_train) ---
    // For unweighted L2 regression, XGBoost `sum_hessian` equals exact `x_train` node counts.
    // Measure empirical cover calibration separately from pure `explain_block_into` so both
    // apples-to-apples pure TreeSHAP speed and end-to-end (calibrate + explain) speed are reported.
    let xgb_shap_cfg = TreeShapConfig {
        algorithm: TreeShapAlgorithm::Linear,
        cover_source: CoverSource::Auto,
        parallelism: ParallelismConfig::default(),
    };
    let xgb_calib_1t = time_median_ms(warmups, repeats, || {
        let exp =
            TreeShapExplainer::from_background_cover(&xgb_ens, train_block, xgb_shap_cfg, pool_1t)?;
        black_box(&exp);
        Ok(())
    })?;
    let xgb_calib_nt = time_median_ms(warmups, repeats, || {
        let exp =
            TreeShapExplainer::from_background_cover(&xgb_ens, train_block, xgb_shap_cfg, pool_nt)?;
        black_box(&exp);
        Ok(())
    })?;
    let xgb_exp_lin =
        TreeShapExplainer::from_background_cover(&xgb_ens, train_block, xgb_shap_cfg, pool_nt)?;
    let mut out_xgb_lin = vec![0.0_f64; main_len];
    let xgb_lin_1t = time_median_ms(warmups, repeats, || {
        xgb_exp_lin.explain_block_into(eval_block, &mut out_xgb_lin, pool_1t)?;
        black_box(&out_xgb_lin);
        Ok(())
    })?;
    let xgb_lin_nt = time_median_ms(warmups, repeats, || {
        xgb_exp_lin.explain_block_into(eval_block, &mut out_xgb_lin, pool_nt)?;
        black_box(&out_xgb_lin);
        Ok(())
    })?;
    let shap_xgb_pd = read_f64_bin(&rival.shap_xgb_pd_path, main_len)?;
    let xgb_pc = read_f64_bin(&rival.xgb_pred_contribs_path, main_len)?;
    let diff_xgb_shap = max_abs_diff_f64(&out_xgb_lin, &shap_xgb_pd);
    let diff_xgb_pc = max_abs_diff_f64(&out_xgb_lin, &xgb_pc);
    let xgb_lin_total_1t = xgb_calib_1t + xgb_lin_1t;
    let xgb_lin_total_nt = xgb_calib_nt + xgb_lin_nt;
    let xgb_lin_note = format!(
        "pure explain; cover_calib(train) 1T={xgb_calib_1t:.3}ms NT={xgb_calib_nt:.3}ms, e2e 1T={xgb_lin_total_1t:.3}ms NT={xgb_lin_total_nt:.3}ms; XGB f32"
    );
    entries.push(RivalsShapEntry {
        model_source: "xgboost".to_string(),
        mode: "linear-treeshap".to_string(),
        rival_engine: "shap-cpp".to_string(),
        max_abs_diff: diff_xgb_shap,
        tolerance: RIVALS_SHAP_XGB_F32_TOL,
        parity_pass: diff_xgb_shap <= RIVALS_SHAP_XGB_F32_TOL,
        arborsum_1t_ms: xgb_lin_1t,
        arborsum_nt_ms: xgb_lin_nt,
        arborsum_cover_calib_1t_ms: Some(xgb_calib_1t),
        arborsum_cover_calib_nt_ms: Some(xgb_calib_nt),
        arborsum_total_1t_ms: Some(xgb_lin_total_1t),
        arborsum_total_nt_ms: Some(xgb_lin_total_nt),
        rival_1t_ms: rival.shap_xgb_pd_1t_ms,
        rival_nt_ms: None,
        note: xgb_lin_note.clone(),
    });
    entries.push(RivalsShapEntry {
        model_source: "xgboost".to_string(),
        mode: "linear-treeshap".to_string(),
        rival_engine: "xgboost-pred-contribs".to_string(),
        max_abs_diff: diff_xgb_pc,
        tolerance: RIVALS_SHAP_XGB_F32_TOL,
        parity_pass: diff_xgb_pc <= RIVALS_SHAP_XGB_F32_TOL,
        arborsum_1t_ms: xgb_lin_1t,
        arborsum_nt_ms: xgb_lin_nt,
        arborsum_cover_calib_1t_ms: Some(xgb_calib_1t),
        arborsum_cover_calib_nt_ms: Some(xgb_calib_nt),
        arborsum_total_1t_ms: Some(xgb_lin_total_1t),
        arborsum_total_nt_ms: Some(xgb_lin_total_nt),
        rival_1t_ms: rival.xgb_pred_contribs_1t_ms,
        rival_nt_ms: Some(rival.xgb_pred_contribs_nt_ms),
        note: xgb_lin_note,
    });

    // Pairwise Interactions on XGBoost model
    let mut out_xgb_inter = vec![0.0_f64; inter_len];
    let xgb_inter_1t = time_median_ms(warmups, repeats, || {
        xgb_exp_lin.explain_interactions_block_into(eval_block, &mut out_xgb_inter, pool_1t)?;
        black_box(&out_xgb_inter);
        Ok(())
    })?;
    let xgb_inter_nt = time_median_ms(warmups, repeats, || {
        xgb_exp_lin.explain_interactions_block_into(eval_block, &mut out_xgb_inter, pool_nt)?;
        black_box(&out_xgb_inter);
        Ok(())
    })?;
    let shap_xgb_inter = read_f64_bin(&rival.shap_xgb_inter_path, inter_len)?;
    let xgb_pi = read_f64_bin(&rival.xgb_pred_interactions_path, inter_len)?;
    let diff_xgb_inter_shap = max_abs_diff_f64(&out_xgb_inter, &shap_xgb_inter);
    let diff_xgb_pi = max_abs_diff_f64(&out_xgb_inter, &xgb_pi);
    let xgb_inter_total_1t = xgb_calib_1t + xgb_inter_1t;
    let xgb_inter_total_nt = xgb_calib_nt + xgb_inter_nt;
    entries.push(RivalsShapEntry {
        model_source: "xgboost".to_string(),
        mode: "interactions".to_string(),
        rival_engine: "shap-cpp".to_string(),
        max_abs_diff: diff_xgb_inter_shap,
        tolerance: RIVALS_SHAP_XGB_F32_TOL,
        parity_pass: diff_xgb_inter_shap <= RIVALS_SHAP_XGB_F32_TOL,
        arborsum_1t_ms: xgb_inter_1t,
        arborsum_nt_ms: xgb_inter_nt,
        arborsum_cover_calib_1t_ms: Some(xgb_calib_1t),
        arborsum_cover_calib_nt_ms: Some(xgb_calib_nt),
        arborsum_total_1t_ms: Some(xgb_inter_total_1t),
        arborsum_total_nt_ms: Some(xgb_inter_total_nt),
        rival_1t_ms: rival.shap_xgb_inter_1t_ms,
        rival_nt_ms: None,
        note: format!(
            "pure explain; cover_calib(train) 1T={xgb_calib_1t:.3}ms NT={xgb_calib_nt:.3}ms; XGB f32 thresholds/outputs"
        ),
    });
    entries.push(RivalsShapEntry {
        model_source: "xgboost".to_string(),
        mode: "interactions".to_string(),
        rival_engine: "xgboost-pred-interactions".to_string(),
        max_abs_diff: diff_xgb_pi,
        tolerance: RIVALS_SHAP_XGB_F32_TOL,
        parity_pass: diff_xgb_pi <= RIVALS_SHAP_XGB_F32_TOL,
        arborsum_1t_ms: xgb_inter_1t,
        arborsum_nt_ms: xgb_inter_nt,
        arborsum_cover_calib_1t_ms: Some(xgb_calib_1t),
        arborsum_cover_calib_nt_ms: Some(xgb_calib_nt),
        arborsum_total_1t_ms: Some(xgb_inter_total_1t),
        arborsum_total_nt_ms: Some(xgb_inter_total_nt),
        rival_1t_ms: rival.xgb_pred_interactions_1t_ms,
        rival_nt_ms: Some(rival.xgb_pred_interactions_nt_ms),
        note: format!(
            "pure explain; cover_calib(train) 1T={xgb_calib_1t:.3}ms NT={xgb_calib_nt:.3}ms; XGB f32 outputs"
        ),
    });

    // --- Multi-output Oblivious VectorLeaf (K = 4, depth = max_depth) TreeSHAP,
    //     Pairwise Interactions, and Interventional TreeSHAP ---
    let ob_entries = evaluate_oblivious_shap_cases(
        x_train, y_mc_train, n_train, eval_block, n_eval, bg_block, n_bg, n_cols, n_trees,
        max_depth, seed, warmups, repeats, pool_1t, pool_nt, rival,
    )?;
    entries.extend(ob_entries);

    Ok(entries)
}

#[allow(clippy::too_many_arguments)]
fn evaluate_oblivious_shap_cases(
    x_train: &[f32],
    y_mc_train: &[f32],
    n_train: usize,
    eval_block: RowBlockView<'_>,
    n_eval: usize,
    bg_block: RowBlockView<'_>,
    n_bg: usize,
    n_cols: usize,
    n_trees: u32,
    max_depth: u32,
    seed: u64,
    warmups: usize,
    repeats: usize,
    pool_1t: &ThreadPool,
    pool_nt: &ThreadPool,
    rival: &DriverShapResp,
) -> arborsum::Result<Vec<RivalsShapEntry>> {
    let stride = n_cols + 1;
    let mut entries = Vec::with_capacity(4);

    // Native ObliviousTree carries exact ObliviousLeafStat (zero cover calibration needed).
    // Verify Linear == PathDependent, multi-output Efficiency, pairwise Interactions axioms,
    // and Interventional background-mean + Efficiency; compare timing vs CatBoost / shap.
    let rm_tr = RowMajorView::try_new(x_train, n_train, n_cols)?;
    let ob_mc_model = GbdtBooster::new(
        BoostingConfig::multiclass(4)
            .with_oblivious(max_depth as usize)
            .with_multi_output_strategy(MultiOutputStrategy::VectorLeaf)
            .with_n_estimators(n_trees)
            .with_learning_rate(0.1)
            .with_reg_lambda(1.0)
            .with_min_child_samples(10)
            .with_deterministic(true)
            .with_seed(seed)
            .with_threads(pool_nt.num_threads()),
    )?
    .fit_row_major_f32(rm_tr, y_mc_train)?;
    let ob_ens = ob_mc_model.ensemble();
    let ob_lin_exp = TreeShapExplainer::new(
        ob_ens,
        TreeShapConfig {
            algorithm: TreeShapAlgorithm::Linear,
            cover_source: CoverSource::Auto,
            parallelism: ParallelismConfig::default(),
        },
    )?;
    let ob_pd_exp = TreeShapExplainer::new(
        ob_ens,
        TreeShapConfig {
            algorithm: TreeShapAlgorithm::PathDependent,
            cover_source: CoverSource::Auto,
            parallelism: ParallelismConfig::default(),
        },
    )?;
    let ob_buf_len = ShapOutputLayout {
        n_rows: n_eval,
        n_features: n_cols,
    }
    .checked_multi_output_buffer_len(4)?;
    let mut ob_lin_1t_buf = vec![0.0_f64; ob_buf_len];
    let mut ob_lin_nt_buf = vec![0.0_f64; ob_buf_len];
    let mut ob_pd_buf = vec![0.0_f64; ob_buf_len];
    let ob_lin_1t_ms = time_median_ms(warmups, repeats, || {
        ob_lin_exp.explain_block_into(eval_block, &mut ob_lin_1t_buf, pool_1t)?;
        black_box(&ob_lin_1t_buf);
        Ok(())
    })?;
    let ob_lin_nt_ms = time_median_ms(warmups, repeats, || {
        ob_lin_exp.explain_block_into(eval_block, &mut ob_lin_nt_buf, pool_nt)?;
        black_box(&ob_lin_nt_buf);
        Ok(())
    })?;
    let ob_pd_1t_ms = time_median_ms(warmups, repeats, || {
        ob_pd_exp.explain_block_into(eval_block, &mut ob_pd_buf, pool_1t)?;
        black_box(&ob_pd_buf);
        Ok(())
    })?;
    let ob_diff_lin_pd = max_abs_diff_f64(&ob_lin_1t_buf, &ob_pd_buf);
    let ob_diff_1t_nt = max_abs_diff_f64(&ob_lin_1t_buf, &ob_lin_nt_buf);
    let mut ob_raw_eval = vec![0.0_f64; n_eval * 4];
    ob_ens.predict_block_into(eval_block, true, &mut ob_raw_eval, pool_1t)?;
    let mut ob_eff_err = 0.0_f64;
    for r in 0..n_eval {
        for k in 0..4 {
            let base = (r * 4 + k) * stride;
            let s: f64 = ob_lin_1t_buf[base..base + stride].iter().sum();
            ob_eff_err = ob_eff_err.max((s - ob_raw_eval[r * 4 + k]).abs());
        }
    }
    let ob_oracle_err = ob_diff_lin_pd.max(ob_eff_err).max(ob_diff_1t_nt);
    entries.push(RivalsShapEntry {
        model_source: "arborsum-oblivious-vl-mc4".to_string(),
        mode: "linear-treeshap".to_string(),
        rival_engine: if rival.cb_mc_shap_1t_ms.is_some() {
            "catboost-shap-values".to_string()
        } else {
            "arborsum-path-dependent-oracle".to_string()
        },
        max_abs_diff: ob_oracle_err,
        tolerance: RIVALS_SHAP_F64_TOL,
        parity_pass: ob_oracle_err <= RIVALS_SHAP_F64_TOL,
        arborsum_1t_ms: ob_lin_1t_ms,
        arborsum_nt_ms: ob_lin_nt_ms,
        arborsum_cover_calib_1t_ms: None,
        arborsum_cover_calib_nt_ms: None,
        arborsum_total_1t_ms: None,
        arborsum_total_nt_ms: None,
        rival_1t_ms: rival.cb_mc_shap_1t_ms.unwrap_or(ob_pd_1t_ms),
        rival_nt_ms: rival.cb_mc_shap_nt_ms,
        note: format!(
            "K=4 d={max_depth} T={n_trees}; native ObliviousLeafStat (0 calib), lin_vs_pd={ob_diff_lin_pd:.2e}, eff={ob_eff_err:.2e}, pd_1t={ob_pd_1t_ms:.2}ms"
        ),
    });
    if let Some(shap_cb_1t) = rival.shap_cb_mc_1t_ms {
        entries.push(RivalsShapEntry {
            model_source: "arborsum-oblivious-vl-mc4".to_string(),
            mode: "linear-treeshap".to_string(),
            rival_engine: "shap-cpp-catboost".to_string(),
            max_abs_diff: ob_oracle_err,
            tolerance: RIVALS_SHAP_F64_TOL,
            parity_pass: ob_oracle_err <= RIVALS_SHAP_F64_TOL,
            arborsum_1t_ms: ob_lin_1t_ms,
            arborsum_nt_ms: ob_lin_nt_ms,
            arborsum_cover_calib_1t_ms: None,
            arborsum_cover_calib_nt_ms: None,
            arborsum_total_1t_ms: None,
            arborsum_total_nt_ms: None,
            rival_1t_ms: shap_cb_1t,
            rival_nt_ms: None,
            note: format!(
                "K=4 d={max_depth} T={n_trees}; matched CatBoost oblivious vs shap 1T C++"
            ),
        });
    }

    // --- Multi-output Oblivious VectorLeaf (K = 4) Pairwise Interactions (zero-alloc workspace) ---
    {
        let ob_inter_len = ShapInteractionLayout {
            n_rows: n_eval,
            n_features: n_cols,
            num_outputs: 4,
        }
        .checked_buffer_len()?;
        let mut ob_inter_1t = vec![0.0_f64; ob_inter_len];
        let mut ob_inter_nt = vec![0.0_f64; ob_inter_len];
        let mut ob_ws_1t = ob_lin_exp.allocate_interaction_workspace(1)?;
        let mut ob_ws_nt = ob_lin_exp.allocate_interaction_workspace(pool_nt.num_threads())?;
        let ob_inter_1t_ms = time_median_ms(warmups, repeats, || {
            ob_lin_exp.explain_interactions_block_seq_with_workspace_into(
                eval_block,
                &mut ob_inter_1t,
                &mut ob_ws_1t,
            )?;
            black_box(&ob_inter_1t);
            Ok(())
        })?;
        let ob_inter_nt_ms = time_median_ms(warmups, repeats, || {
            ob_lin_exp.explain_interactions_block_with_workspace_into(
                eval_block,
                &mut ob_inter_nt,
                &mut ob_ws_nt,
                pool_nt,
            )?;
            black_box(&ob_inter_nt);
            Ok(())
        })?;
        let ob_inter_1t_nt = max_abs_diff_f64(&ob_inter_1t, &ob_inter_nt);
        let inter_stride = n_cols * n_cols + 1;
        let mut ob_inter_sym_err = 0.0_f64;
        let mut ob_inter_row_err = 0.0_f64;
        let mut ob_inter_eff_err = 0.0_f64;
        for r in 0..n_eval {
            for k in 0..4 {
                let mat = &ob_inter_nt[(r * 4 + k) * inter_stride..(r * 4 + k + 1) * inter_stride];
                let main_row = &ob_lin_1t_buf[(r * 4 + k) * stride..(r * 4 + k + 1) * stride];
                let grand_sum: f64 = mat.iter().sum();
                ob_inter_eff_err = ob_inter_eff_err.max((grand_sum - ob_raw_eval[r * 4 + k]).abs());
                for i in 0..n_cols {
                    let mut row_s = 0.0_f64;
                    for j in 0..n_cols {
                        row_s += mat[i * n_cols + j];
                        if j > i {
                            ob_inter_sym_err = ob_inter_sym_err
                                .max((mat[i * n_cols + j] - mat[j * n_cols + i]).abs());
                        }
                    }
                    ob_inter_row_err = ob_inter_row_err.max((row_s - main_row[i]).abs());
                }
            }
        }
        let ob_inter_err = ob_inter_1t_nt
            .max(ob_inter_sym_err)
            .max(ob_inter_row_err)
            .max(ob_inter_eff_err);
        let (rival_engine, rival_1t, rival_nt) = if let Some(t1) = rival.cb_mc_inter_1t_ms {
            (
                "catboost-shap-interactions".to_string(),
                t1,
                rival.cb_mc_inter_nt_ms,
            )
        } else if let Some(t1) = rival.cb_reg_inter_1t_ms {
            (
                "catboost-reg-shap-interactions".to_string(),
                t1,
                rival.cb_reg_inter_nt_ms,
            )
        } else {
            (
                "arborsum-axiom-oracle".to_string(),
                ob_inter_1t_ms,
                Some(ob_inter_nt_ms),
            )
        };
        entries.push(RivalsShapEntry {
            model_source: "arborsum-oblivious-vl-mc4".to_string(),
            mode: "interactions".to_string(),
            rival_engine,
            max_abs_diff: ob_inter_err,
            tolerance: RIVALS_SHAP_F64_TOL,
            parity_pass: ob_inter_err <= RIVALS_SHAP_F64_TOL,
            arborsum_1t_ms: ob_inter_1t_ms,
            arborsum_nt_ms: ob_inter_nt_ms,
            arborsum_cover_calib_1t_ms: None,
            arborsum_cover_calib_nt_ms: None,
            arborsum_total_1t_ms: None,
            arborsum_total_nt_ms: None,
            rival_1t_ms: rival_1t,
            rival_nt_ms: rival_nt,
            note: format!(
                "K=4 d={max_depth} T={n_trees}; zero-alloc ws, sym={ob_inter_sym_err:.2e}, row_sum={ob_inter_row_err:.2e}, eff={ob_inter_eff_err:.2e}"
            ),
        });
    }

    // --- Multi-output Oblivious VectorLeaf (K = 4) Interventional TreeSHAP ---
    {
        let ob_int_exp =
            InterventionalTreeShapExplainer::new(ob_ens, bg_block, ParallelismConfig::default())?;
        let mut ob_int_1t = vec![0.0_f64; ob_buf_len];
        let mut ob_int_nt = vec![0.0_f64; ob_buf_len];
        let mut ob_iws_1t = ob_int_exp.allocate_workspace(1)?;
        let mut ob_iws_nt = ob_int_exp.allocate_workspace(pool_nt.num_threads())?;
        let ob_int_1t_ms = time_median_ms(warmups, repeats, || {
            ob_int_exp.explain_block_with_workspace_into(
                eval_block,
                &mut ob_int_1t,
                &mut ob_iws_1t,
                pool_1t,
            )?;
            black_box(&ob_int_1t);
            Ok(())
        })?;
        let ob_int_nt_ms = time_median_ms(warmups, repeats, || {
            ob_int_exp.explain_block_with_workspace_into(
                eval_block,
                &mut ob_int_nt,
                &mut ob_iws_nt,
                pool_nt,
            )?;
            black_box(&ob_int_nt);
            Ok(())
        })?;
        let ob_int_1t_nt = max_abs_diff_f64(&ob_int_1t, &ob_int_nt);
        let mut bg_raw = vec![0.0_f64; n_bg * 4];
        ob_ens.predict_block_into(bg_block, true, &mut bg_raw, pool_1t)?;
        let mut bg_mean = [0.0_f64; 4];
        for r in 0..n_bg {
            for k in 0..4 {
                bg_mean[k] += bg_raw[r * 4 + k];
            }
        }
        for m in &mut bg_mean {
            *m /= n_bg as f64;
        }
        let mut ob_int_eff_err = 0.0_f64;
        let mut ob_int_bias_err = 0.0_f64;
        for r in 0..n_eval {
            for k in 0..4 {
                let base = (r * 4 + k) * stride;
                let s: f64 = ob_int_nt[base..base + stride].iter().sum();
                ob_int_eff_err = ob_int_eff_err.max((s - ob_raw_eval[r * 4 + k]).abs());
                ob_int_bias_err =
                    ob_int_bias_err.max((ob_int_nt[base + n_cols] - bg_mean[k]).abs());
            }
        }
        let ob_int_err = ob_int_1t_nt.max(ob_int_eff_err).max(ob_int_bias_err);
        entries.push(RivalsShapEntry {
            model_source: "arborsum-oblivious-vl-mc4".to_string(),
            mode: "interventional".to_string(),
            rival_engine: if rival.shap_cb_reg_int_1t_ms.is_some() {
                "shap-cpp-catboost".to_string()
            } else {
                "arborsum-bg-efficiency-oracle".to_string()
            },
            max_abs_diff: ob_int_err,
            tolerance: RIVALS_SHAP_F64_TOL,
            parity_pass: ob_int_err <= RIVALS_SHAP_F64_TOL,
            arborsum_1t_ms: ob_int_1t_ms,
            arborsum_nt_ms: ob_int_nt_ms,
            arborsum_cover_calib_1t_ms: None,
            arborsum_cover_calib_nt_ms: None,
            arborsum_total_1t_ms: None,
            arborsum_total_nt_ms: None,
            rival_1t_ms: rival.shap_cb_reg_int_1t_ms.unwrap_or(ob_int_1t_ms),
            rival_nt_ms: None,
            note: format!(
                "K=4 d={max_depth} T={n_trees} bg={n_bg}; eff={ob_int_eff_err:.2e}, bias_err={ob_int_bias_err:.2e}"
            ),
        });
    }

    Ok(entries)
}

struct MathInputs {
    n_elems: usize,
    x_exp: Vec<f64>,
    x_ln: Vec<f64>,
    x_ln1p: Vec<f64>,
    x_sig: Vec<f64>,
}

fn generate_math_inputs(n_elems: usize, seed: u64) -> MathInputs {
    let mut rng = Xoshiro256PlusPlus::from_seed(seed ^ 0x4D41_7468);
    let mut x_exp = vec![0.0_f64; n_elems];
    let mut x_ln = vec![0.0_f64; n_elems];
    let mut x_ln1p = vec![0.0_f64; n_elems];
    let mut x_sig = vec![0.0_f64; n_elems];
    for i in 0..n_elems {
        let u = rng.next_f64();
        x_exp[i] = (u - 0.5) * 40.0;
        x_ln[i] = (10.0_f64).powf((u - 0.5) * 20.0);
        x_ln1p[i] = if i.is_multiple_of(4) {
            (u - 0.5) * 1e-6
        } else {
            u * 100.0 - 0.99
        };
        x_sig[i] = (u - 0.5) * 80.0;
    }
    if n_elems >= 8 {
        x_exp[0..6].copy_from_slice(&[-50.0, -1e-9, -0.0, 0.0, 1e-50, 50.0]);
        x_ln[0..6].copy_from_slice(&[1e-50, 1e-9, 1.0, 1e8, 1e13, 5e-315]);
        x_ln1p[0..6].copy_from_slice(&[-0.999_999, -1e-9, -0.0, 0.0, 1e-50, 1e13]);
        x_sig[0..6].copy_from_slice(&[-500.0, -40.0, -0.0, 0.0, 40.0, 500.0]);
    }
    MathInputs {
        n_elems,
        x_exp,
        x_ln,
        x_ln1p,
        x_sig,
    }
}

fn ulp_distance_f64(a: f64, b: f64) -> u64 {
    if a == b {
        return 0;
    }
    if a.is_nan() && b.is_nan() {
        return 0;
    }
    if !a.is_finite() || !b.is_finite() {
        return u64::MAX;
    }
    let to_ordered = |v: f64| -> i64 {
        let bits = v.to_bits() as i64;
        if bits < 0 { i64::MIN - bits } else { bits }
    };
    to_ordered(a).abs_diff(to_ordered(b))
}

fn evaluate_math_suite(
    inputs: &MathInputs,
    warmups: usize,
    repeats: usize,
    pool_nt: &ThreadPool,
    rival: &DriverMathResp,
) -> arborsum::Result<Vec<RivalsMathEntry>> {
    let n = inputs.n_elems;
    let nt = pool_nt.num_threads();
    let shard_len = n.div_ceil(nt);
    let mut out_entries = Vec::with_capacity(rival.entries.len());

    for item in &rival.entries {
        let rival_vals = read_f64_bin(&item.out_path, n)?;
        let mut arbor_1t = vec![0.0_f64; n];

        let (arbor_1t_ms, arbor_nt_ms, zero_1nt) = match item.kernel.as_str() {
            "exp_f64" | "ln_f64" | "ln_1p_f64" => {
                type UnaryMathOp = fn(&[f64], &mut [f64], MathBackend) -> arborsum::Result<()>;
                let (src, op): (&[f64], UnaryMathOp) = match item.kernel.as_str() {
                    "exp_f64" => (&inputs.x_exp, exp_f64_into_with_backend),
                    "ln_f64" => (&inputs.x_ln, ln_f64_into_with_backend),
                    _ => (&inputs.x_ln1p, ln_1p_f64_into_with_backend),
                };
                let mut shards = PerThreadScratch::try_new_with(nt, |tid| {
                    let start = (tid * shard_len).min(n);
                    let end = (start + shard_len).min(n);
                    vec![0.0_f64; end - start]
                })?;
                let t1 = time_median_ms(warmups, repeats, || {
                    op(src, &mut arbor_1t, MathBackend::Auto)?;
                    black_box(&arbor_1t);
                    Ok(())
                })?;
                let tnt = time_median_ms(warmups, repeats, || {
                    let err_flag = AtomicBool::new(false);
                    shards.for_each_thread(pool_nt, |tid, dst| {
                        let start = (tid * shard_len).min(n);
                        let end = (start + shard_len).min(n);
                        if start < end && op(&src[start..end], dst, MathBackend::Auto).is_err() {
                            err_flag.store(true, Ordering::Relaxed);
                        }
                    })?;
                    if err_flag.load(Ordering::Relaxed) {
                        return Err(ArborError::InvalidData {
                            context: "bench_rivals::math",
                            reason: format!("parallel {} failed", item.kernel),
                        });
                    }
                    black_box(shards.iter().next());
                    Ok(())
                })?;
                let mut exact = true;
                for (tid, shard) in shards.iter().enumerate() {
                    let start = (tid * shard_len).min(n);
                    let end = (start + shard_len).min(n);
                    if assert_f64_slice_bit_exact(
                        "bench_rivals::math_1nt",
                        &arbor_1t[start..end],
                        shard,
                    )
                    .is_err()
                    {
                        exact = false;
                        break;
                    }
                }
                (t1, tnt, exact)
            }
            "sigmoid_pair_f64" => {
                let mut q_1t = vec![0.0_f64; n];
                let mut pq_shards = PerThreadScratch::try_new_with(nt, |tid| {
                    let start = (tid * shard_len).min(n);
                    let end = (start + shard_len).min(n);
                    (vec![0.0_f64; end - start], vec![0.0_f64; end - start])
                })?;
                let t1 = time_median_ms(warmups, repeats, || {
                    sigmoid_pair_f64_into(
                        &inputs.x_sig,
                        &mut arbor_1t,
                        &mut q_1t,
                        MathBackend::Auto,
                    )?;
                    black_box((&arbor_1t, &q_1t));
                    Ok(())
                })?;
                let tnt = time_median_ms(warmups, repeats, || {
                    let err_flag = AtomicBool::new(false);
                    pq_shards.for_each_thread(pool_nt, |tid, (p_sh, q_sh)| {
                        let start = (tid * shard_len).min(n);
                        let end = (start + shard_len).min(n);
                        if start < end
                            && sigmoid_pair_f64_into(
                                &inputs.x_sig[start..end],
                                p_sh,
                                q_sh,
                                MathBackend::Auto,
                            )
                            .is_err()
                        {
                            err_flag.store(true, Ordering::Relaxed);
                        }
                    })?;
                    if err_flag.load(Ordering::Relaxed) {
                        return Err(ArborError::InvalidData {
                            context: "bench_rivals::math",
                            reason: "parallel sigmoid_pair_f64 failed".to_string(),
                        });
                    }
                    black_box(pq_shards.iter().next());
                    Ok(())
                })?;
                let mut exact = true;
                for (tid, (p_sh, q_sh)) in pq_shards.iter().enumerate() {
                    let start = (tid * shard_len).min(n);
                    let end = (start + shard_len).min(n);
                    if assert_f64_slice_bit_exact(
                        "bench_rivals::math_sig_p",
                        &arbor_1t[start..end],
                        p_sh,
                    )
                    .is_err()
                        || assert_f64_slice_bit_exact(
                            "bench_rivals::math_sig_q",
                            &q_1t[start..end],
                            q_sh,
                        )
                        .is_err()
                    {
                        exact = false;
                        break;
                    }
                }
                (t1, tnt, exact)
            }
            other => {
                return Err(ArborError::InvalidData {
                    context: "bench_rivals::math",
                    reason: format!("unknown math kernel '{other}'"),
                });
            }
        };

        let mut max_ulp = 0u64;
        let mut max_rel = 0.0_f64;
        for (&a, &b) in arbor_1t.iter().zip(rival_vals.iter()) {
            let ulp = ulp_distance_f64(a, b);
            if ulp > max_ulp {
                max_ulp = ulp;
            }
            let rel = if a == b {
                0.0
            } else {
                (a - b).abs() / b.abs().max(1e-300)
            };
            if rel > max_rel {
                max_rel = rel;
            }
        }
        let parity_pass =
            zero_1nt && (max_ulp <= RIVALS_MATH_MAX_ULP || max_rel <= RIVALS_MATH_REL_TOL);

        out_entries.push(RivalsMathEntry {
            kernel: item.kernel.clone(),
            rival_engine: item.rival_engine.clone(),
            n_elems: n,
            max_ulp_diff: max_ulp,
            max_rel_diff: max_rel,
            parity_pass,
            zero_ulp_1t_vs_nt: zero_1nt,
            arborsum_1t_ms: arbor_1t_ms,
            arborsum_nt_ms: arbor_nt_ms,
            rival_1t_ms: item.rival_1t_ms,
        });
    }

    Ok(out_entries)
}

// ============================================================================
// Public Entrypoint & Markdown Renderer
// ============================================================================

/// Runs `arborsum-bench bench-rivals` with injectable environment lookups (for deterministic unit tests).
pub fn run_rivals_bench_with_env(
    cfg: &RivalsBenchConfig,
    py_env: Option<&OsStr>,
    r_env: Option<&OsStr>,
    path_env: Option<&OsStr>,
) -> arborsum::Result<RivalsBenchReport> {
    let topology = CpuTopology::detect();
    let effective_threads = cfg.validate(&topology)?;
    let effective_scale = cfg.effective_scale();
    let repeats = cfg.effective_repeats();
    let warmups = usize::from(effective_scale != RivalsScale::Smoke);

    let (py_path_opt, py_source) =
        resolve_runtime_binary_with(cfg.python_bin.as_deref(), py_env, path_env, "python3");
    let py_bin = py_path_opt.ok_or_else(|| ArborError::InvalidConfig {
        field: "python_bin",
        reason: format!(
            "Python interpreter not found; pass --python-bin <PATH>, set {ENV_BENCH_PYTHON}, or ensure python3 is on PATH"
        ),
    })?;
    let driver_script = resolve_driver_script(cfg.driver_script.as_deref())?;

    let (r_path_opt, _) =
        resolve_runtime_binary_with(cfg.rscript_bin.as_deref(), r_env, path_env, "Rscript");
    let r_status = probe_optional_r_packages(r_path_opt.as_deref());

    let work_dir = TempWorkDir::acquire(cfg.work_dir.as_deref())?;
    let pool_1t = ThreadPool::with_spin_iters(1, cfg.spin_iters)?;
    let pool_nt = ThreadPool::with_spin_iters(effective_threads, cfg.spin_iters)?;

    // Scale dimensions.
    let (gbdt_tr, gbdt_te, gbdt_p, gbdt_est, gbdt_est_mc) = match effective_scale {
        RivalsScale::Smoke => (1_000, 250, 12, 12u32, 6u32),
        RivalsScale::Standard => (16_000, 4_000, 20, 50u32, 20u32),
        RivalsScale::Full => (40_000, 10_000, 32, 80u32, 30u32),
    };
    let gbdt_max_depth = 6u32;
    let gbdt_num_leaves = 31u32;
    let gbdt_lr = 0.1_f64;
    let gbdt_reg_lambda = 1.0_f64;
    let gbdt_max_bin = 255u16;

    let (cart_tr, cart_te, cart_p, cart_depth, cart_min_leaf) = match effective_scale {
        RivalsScale::Smoke => (300, 100, 6, 4u32, 4u32),
        RivalsScale::Standard => (2_000, 500, 10, 5u32, 4u32),
        RivalsScale::Full => (4_000, 1_000, 12, 6u32, 4u32),
    };
    let (for_tr, for_te, for_p, for_trees, for_depth, for_min_leaf, iso_n, iso_trees) =
        match effective_scale {
            RivalsScale::Smoke => (600, 150, 10, 16u32, 6u32, 4u32, 400usize, 32u32),
            RivalsScale::Standard => (8_000, 2_000, 16, 64u32, 10u32, 4u32, 4_000usize, 100u32),
            RivalsScale::Full => (20_000, 5_000, 20, 100u32, 12u32, 4u32, 10_000usize, 100u32),
        };
    let (shap_tr, shap_eval, shap_bg, shap_p, shap_trees, shap_depth) = match effective_scale {
        RivalsScale::Smoke => (400, 24, 24, 8, 10u32, 5u32),
        RivalsScale::Standard => (4_000, 256, 64, 16, 50u32, 6u32),
        RivalsScale::Full => (8_000, 512, 100, 20, 100u32, 6u32),
    };
    let math_n = match effective_scale {
        RivalsScale::Smoke => 4_096usize,
        RivalsScale::Standard => 262_144usize,
        RivalsScale::Full => 1_048_576usize,
    };

    // Materialize exact binary inputs for requested suites.
    let gbdt_split = if cfg.suite.includes_gbdt() {
        Some(generate_gbdt_split(gbdt_tr, gbdt_te, gbdt_p, cfg.seed))
    } else {
        None
    };
    let gbdt_req = if let Some(s) = &gbdt_split {
        Some(DriverGbdtReq {
            n_train: s.n_train,
            n_test: s.n_test,
            n_cols: s.n_cols,
            n_estimators: gbdt_est,
            n_estimators_multiclass: gbdt_est_mc,
            max_depth: gbdt_max_depth,
            num_leaves: gbdt_num_leaves,
            learning_rate: gbdt_lr,
            reg_lambda: gbdt_reg_lambda,
            max_bin: gbdt_max_bin,
            x_train_f32: write_f32_bin(&work_dir.path.join("gbdt_x_tr.bin"), &s.x_train)?,
            x_test_f32: write_f32_bin(&work_dir.path.join("gbdt_x_te.bin"), &s.x_test)?,
            y_reg_train: write_f32_bin(&work_dir.path.join("gbdt_y_reg.bin"), &s.y_reg_train)?,
            y_bin_train: write_f32_bin(&work_dir.path.join("gbdt_y_bin.bin"), &s.y_bin_train)?,
            y_mc_train: write_f32_bin(&work_dir.path.join("gbdt_y_mc.bin"), &s.y_mc_train)?,
            y_pos_train: write_f32_bin(&work_dir.path.join("gbdt_y_pos.bin"), &s.y_pos_train)?,
            y_rank_train: write_f32_bin(&work_dir.path.join("gbdt_y_rank.bin"), &s.y_rank_train)?,
            y_multi_train: write_f32_bin(
                &work_dir.path.join("gbdt_y_multi.bin"),
                &s.y_multi_train,
            )?,
            rank_groups_train: write_u32_bin(
                &work_dir.path.join("gbdt_rank_grp.bin"),
                &s.rank_groups_train,
            )?,
        })
    } else {
        None
    };

    let forest_data = if cfg.suite.includes_forest() {
        let cart = generate_cart_exact_data(cart_tr, cart_te, cart_p, cfg.seed);
        let ens = generate_gbdt_split(for_tr, for_te, for_p, cfg.seed ^ 0xF02E_1111);
        let iso = generate_isolation_data(iso_n, for_p, cfg.seed ^ 0xF02E_2222);
        Some((cart, ens, iso))
    } else {
        None
    };
    let forest_req = if let Some((cart, ens, iso)) = &forest_data {
        Some(DriverForestReq {
            cart_n_train: cart.n_train,
            cart_n_test: cart.n_test,
            cart_n_cols: cart.n_cols,
            cart_max_depth: cart_depth,
            cart_min_samples_leaf: cart_min_leaf,
            cart_x_train_f64: write_f64_bin(&work_dir.path.join("cart_x_tr.bin"), &cart.x_train)?,
            cart_x_test_f64: write_f64_bin(&work_dir.path.join("cart_x_te.bin"), &cart.x_test)?,
            cart_y_reg_train_f64: write_f64_bin(
                &work_dir.path.join("cart_y_reg.bin"),
                &cart.y_reg_train,
            )?,
            cart_y_cls_train_f64: write_f64_bin(
                &work_dir.path.join("cart_y_cls.bin"),
                &cart.y_cls_train,
            )?,
            n_train: ens.n_train,
            n_test: ens.n_test,
            n_cols: ens.n_cols,
            n_trees: for_trees,
            max_depth: for_depth,
            min_samples_leaf: for_min_leaf,
            x_train_f32: write_f32_bin(&work_dir.path.join("for_x_tr.bin"), &ens.x_train)?,
            x_test_f32: write_f32_bin(&work_dir.path.join("for_x_te.bin"), &ens.x_test)?,
            y_reg_train: write_f32_bin(&work_dir.path.join("for_y_reg.bin"), &ens.y_reg_train)?,
            y_cls_train: write_f32_bin(&work_dir.path.join("for_y_cls.bin"), &ens.y_mc_train)?,
            iso_n_rows: iso.n_rows,
            iso_n_cols: iso.n_cols,
            iso_n_trees: iso_trees,
            iso_x_f32: write_f32_bin(&work_dir.path.join("iso_x.bin"), &iso.x_f32)?,
        })
    } else {
        None
    };

    let shap_data = if cfg.suite.includes_shap() {
        Some(generate_gbdt_split(
            shap_tr,
            shap_eval + shap_bg,
            shap_p,
            cfg.seed ^ 0x54A9_2222,
        ))
    } else {
        None
    };
    let shap_req = if let Some(s) = &shap_data {
        let eval_slice = &s.x_test[..shap_eval * shap_p];
        let bg_slice = &s.x_test[shap_eval * shap_p..(shap_eval + shap_bg) * shap_p];
        Some(DriverShapReq {
            n_train: shap_tr,
            n_eval: shap_eval,
            n_bg: shap_bg,
            n_cols: shap_p,
            n_trees: shap_trees,
            max_depth: shap_depth,
            x_train_f32: write_f32_bin(&work_dir.path.join("shap_x_tr.bin"), &s.x_train)?,
            y_train_f32: write_f32_bin(&work_dir.path.join("shap_y_tr.bin"), &s.y_reg_train)?,
            y_mc_train_f32: write_f32_bin(&work_dir.path.join("shap_y_mc_tr.bin"), &s.y_mc_train)?,
            x_eval_f32: write_f32_bin(&work_dir.path.join("shap_x_ev.bin"), eval_slice)?,
            x_bg_f32: write_f32_bin(&work_dir.path.join("shap_x_bg.bin"), bg_slice)?,
        })
    } else {
        None
    };

    let math_data = if cfg.suite.includes_math() {
        Some(generate_math_inputs(math_n, cfg.seed))
    } else {
        None
    };
    let math_req = if let Some(m) = &math_data {
        Some(DriverMathReq {
            n_elems: m.n_elems,
            x_exp_f64: write_f64_bin(&work_dir.path.join("math_x_exp.bin"), &m.x_exp)?,
            x_ln_f64: write_f64_bin(&work_dir.path.join("math_x_ln.bin"), &m.x_ln)?,
            x_ln1p_f64: write_f64_bin(&work_dir.path.join("math_x_ln1p.bin"), &m.x_ln1p)?,
            x_sigmoid_f64: write_f64_bin(&work_dir.path.join("math_x_sig.bin"), &m.x_sig)?,
        })
    } else {
        None
    };

    // Invoke Python rival driver once across all requested suites.
    let req_path = work_dir.path.join("request.json");
    let resp_path = work_dir.path.join("response.json");
    let req_payload = DriverRequest {
        work_dir: work_dir.path.display().to_string(),
        threads_nt: effective_threads,
        warmups,
        repeats,
        seed: cfg.seed,
        gbdt: gbdt_req,
        forest: forest_req,
        shap: shap_req,
        math: math_req,
    };
    let req_json = serde_json::to_string_pretty(&req_payload).map_err(|err| ArborError::Io {
        context: "bench_rivals::serialize_request",
        message: format!("failed serializing driver request: {err}"),
    })?;
    fs::write(&req_path, req_json).map_err(|err| ArborError::Io {
        context: "bench_rivals::write_request",
        message: format!("failed writing '{}': {err}", req_path.display()),
    })?;

    let output = Command::new(&py_bin)
        .arg(&driver_script)
        .arg(&req_path)
        .arg(&resp_path)
        .output()
        .map_err(|err| ArborError::Io {
            context: "bench_rivals::spawn_driver",
            message: format!("failed spawning '{}': {err}", py_bin.display()),
        })?;
    if !output.status.success() {
        let stderr = String::from_utf8_lossy(&output.stderr);
        let stdout = String::from_utf8_lossy(&output.stdout);
        return Err(ArborError::Io {
            context: "bench_rivals::driver_failed",
            message: format!(
                "rival_driver.py exited with {}: stderr={stderr} stdout={stdout}",
                output.status
            ),
        });
    }

    let resp_text = fs::read_to_string(&resp_path).map_err(|err| ArborError::Io {
        context: "bench_rivals::read_response",
        message: format!("failed reading '{}': {err}", resp_path.display()),
    })?;
    let resp: DriverResponse = serde_json::from_str(&resp_text).map_err(|err| ArborError::Io {
        context: "bench_rivals::parse_response",
        message: format!("failed parsing driver JSON: {err}"),
    })?;

    let (gbdt, gbdt_interop) = match (&gbdt_split, &resp.gbdt) {
        (Some(split), Some(r)) => evaluate_gbdt_suite(
            split,
            gbdt_est,
            gbdt_est_mc,
            gbdt_max_depth,
            gbdt_num_leaves,
            gbdt_lr,
            gbdt_reg_lambda,
            gbdt_max_bin,
            warmups,
            repeats,
            cfg.seed,
            &pool_1t,
            &pool_nt,
            r,
        )?,
        _ => (Vec::new(), Vec::new()),
    };

    let (forest_cart_parity, forest_ensembles) = match (&forest_data, &resp.forest) {
        (Some((cart, ens, iso)), Some(r)) => evaluate_forest_suite(
            cart,
            cart_depth,
            cart_min_leaf,
            ens,
            iso,
            for_trees,
            for_depth,
            for_min_leaf,
            iso_trees,
            warmups,
            repeats,
            cfg.seed,
            &pool_1t,
            &pool_nt,
            r,
        )?,
        _ => (Vec::new(), Vec::new()),
    };

    let shap = match (&shap_data, &resp.shap) {
        (Some(s), Some(r)) => {
            let eval_slice = &s.x_test[..shap_eval * shap_p];
            let bg_slice = &s.x_test[shap_eval * shap_p..(shap_eval + shap_bg) * shap_p];
            evaluate_shap_suite(
                &s.x_train,
                &s.y_mc_train,
                shap_tr,
                eval_slice,
                shap_eval,
                bg_slice,
                shap_bg,
                shap_p,
                shap_trees,
                shap_depth,
                cfg.seed,
                warmups,
                repeats,
                &pool_1t,
                &pool_nt,
                r,
            )?
        }
        _ => Vec::new(),
    };

    let math_kernels = match (&math_data, &resp.math) {
        (Some(inputs), Some(r)) => evaluate_math_suite(inputs, warmups, repeats, &pool_nt, r)?,
        _ => Vec::new(),
    };

    Ok(RivalsBenchReport {
        arborsum_version: arborsum::VERSION.to_string(),
        suite: cfg.suite.slug().to_string(),
        scale: effective_scale.slug().to_string(),
        smoke: cfg.smoke || matches!(effective_scale, RivalsScale::Smoke),
        effective_threads,
        repeats,
        seed: cfg.seed,
        python_discovery: py_source,
        r_status,
        rival_versions: resp.versions,
        topology: TopologySummary::from_topology(&topology),
        environment: RunEnvironment::detect(&topology),
        gbdt,
        gbdt_interop,
        forest_cart_parity,
        forest_ensembles,
        shap,
        math_kernels,
    })
}

/// Runs `arborsum-bench bench-rivals` using process environment variables.
pub fn run_rivals_bench(cfg: &RivalsBenchConfig) -> arborsum::Result<RivalsBenchReport> {
    run_rivals_bench_with_env(
        cfg,
        env::var_os(ENV_BENCH_PYTHON).as_deref(),
        env::var_os(ENV_BENCH_RSCRIPT).as_deref(),
        env::var_os("PATH").as_deref(),
    )
}

/// Renders a [`RivalsBenchReport`] as GitHub-Flavored Markdown tables.
#[must_use]
pub fn render_rivals_bench_markdown(report: &RivalsBenchReport) -> String {
    let mut out = String::new();
    let _ = writeln!(
        out,
        "# ArborSum Cross-Ecosystem Rival Benchmark & Parity Report (v{})\n",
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
    let _ = writeln!(out, "- **Optional R (`Rscript`):** {}\n", report.r_status);

    if !report.gbdt.is_empty() {
        let _ = writeln!(
            out,
            "## Suite 1a: GBDT Training & Inference Parity (`1T` & `{}T`)\n",
            report.effective_threads
        );
        let _ = writeln!(
            out,
            "| Task | Engine | Metric | Value | Delta vs ArborSum | Train 1T (ms) | Train NT (ms) | Pred 1T (ms) | Pred NT (ms) | Note |"
        );
        let _ = writeln!(
            out,
            "| :--- | :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: | :--- |"
        );
        for e in &report.gbdt {
            let delta = if e.engine == "arborsum" {
                "-".to_string()
            } else {
                format!("{:+.2}%", e.rel_diff_vs_arborsum_pct)
            };
            let _ = writeln!(
                out,
                "| `{}` | `{}` | `{}` | {:.5} | {} | {:.2} | {:.2} | {:.3} | {:.3} | {} |",
                e.task,
                e.engine,
                e.metric_name,
                e.metric_value,
                delta,
                e.train_1t_ms,
                e.train_nt_ms,
                e.predict_1t_ms,
                e.predict_nt_ms,
                e.note
            );
        }
        out.push('\n');
    }

    if !report.gbdt_interop.is_empty() {
        let _ = writeln!(
            out,
            "## Suite 1b: Imported LightGBM / XGBoost Exact Inference Parity & Speed\n"
        );
        let _ = writeln!(
            out,
            "| Task | Source | Trees | Max Diff Raw | Max Diff Post | Tol | Parity | Arbor 1T (ms) | Rival 1T (ms) | Arbor NT (ms) | Rival NT (ms) |"
        );
        let _ = writeln!(
            out,
            "| :--- | :--- | ---: | ---: | ---: | ---: | :---: | ---: | ---: | ---: | ---: |"
        );
        for e in &report.gbdt_interop {
            let _ = writeln!(
                out,
                "| `{}` | `{}` | {} | {:.2e} | {:.2e} | {:.0e} | {} | {:.3} | {:.3} | {:.3} | {:.3} |",
                e.task,
                e.source,
                e.num_trees,
                e.max_abs_diff_raw,
                e.max_abs_diff_post,
                e.tolerance,
                if e.parity_pass { "PASS" } else { "FAIL" },
                e.arborsum_1t_ms,
                e.rival_1t_ms,
                e.arborsum_nt_ms,
                e.rival_nt_ms
            );
        }
        out.push('\n');
    }

    if !report.forest_cart_parity.is_empty() {
        let _ = writeln!(
            out,
            "## Suite 2a: Exact Single-Tree CART Parity vs scikit-learn\n"
        );
        let _ = writeln!(
            out,
            "| Case | Max Abs Diff | Tol | Parity | Arbor Fit 1T (ms) | sklearn Fit 1T (ms) | Arbor Pred 1T (ms) | sklearn Pred 1T (ms) |"
        );
        let _ = writeln!(
            out,
            "| :--- | ---: | ---: | :---: | ---: | ---: | ---: | ---: |"
        );
        for e in &report.forest_cart_parity {
            let _ = writeln!(
                out,
                "| `{}` | {:.2e} | {:.0e} | {} | {:.3} | {:.3} | {:.3} | {:.3} |",
                e.case_id,
                e.max_abs_diff,
                e.tolerance,
                if e.parity_pass { "PASS" } else { "FAIL" },
                e.arborsum_fit_1t_ms,
                e.sklearn_fit_1t_ms,
                e.arborsum_predict_1t_ms,
                e.sklearn_predict_1t_ms
            );
        }
        out.push('\n');
    }

    if !report.forest_ensembles.is_empty() {
        let _ = writeln!(
            out,
            "## Suite 2b: Forest Ensembles vs scikit-learn (`1T` & `{}T`)\n",
            report.effective_threads
        );
        let _ = writeln!(
            out,
            "| Case | Engine | Metric | Value | Train 1T (ms) | Train NT (ms) | Pred 1T (ms) | Pred NT (ms) |"
        );
        let _ = writeln!(
            out,
            "| :--- | :--- | :--- | ---: | ---: | ---: | ---: | ---: |"
        );
        for e in &report.forest_ensembles {
            let _ = writeln!(
                out,
                "| `{}` | `{}` | `{}` | {:.5} | {:.2} | {:.2} | {:.3} | {:.3} |",
                e.case_id,
                e.engine,
                e.metric_name,
                e.metric_value,
                e.train_1t_ms,
                e.train_nt_ms,
                e.predict_1t_ms,
                e.predict_nt_ms
            );
        }
        out.push('\n');
    }

    if !report.shap.is_empty() {
        let _ = writeln!(
            out,
            "## Suite 3: TreeSHAP & Interactions vs `shap` C++ / LightGBM / XGBoost (`1T` & `{}T`)\n",
            report.effective_threads
        );
        let _ = writeln!(
            out,
            "| Model | Mode | Rival | Max Abs Diff | Tol | Parity | Arbor Explain 1T (ms) | Arbor Explain NT (ms) | Cover Calib 1T (ms) | Cover Calib NT (ms) | Arbor E2E 1T (ms) | Arbor E2E NT (ms) | Rival 1T (ms) | Rival NT (ms) | Note |"
        );
        let _ = writeln!(
            out,
            "| :--- | :--- | :--- | ---: | ---: | :---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | :--- |"
        );
        let fmt_opt = |v: Option<f64>| v.map_or_else(|| "-".to_string(), |x| format!("{x:.3}"));
        for e in &report.shap {
            let _ = writeln!(
                out,
                "| `{}` | `{}` | `{}` | {:.2e} | {:.0e} | {} | {:.3} | {:.3} | {} | {} | {} | {} | {:.3} | {} | {} |",
                e.model_source,
                e.mode,
                e.rival_engine,
                e.max_abs_diff,
                e.tolerance,
                if e.parity_pass { "PASS" } else { "FAIL" },
                e.arborsum_1t_ms,
                e.arborsum_nt_ms,
                fmt_opt(e.arborsum_cover_calib_1t_ms),
                fmt_opt(e.arborsum_cover_calib_nt_ms),
                fmt_opt(e.arborsum_total_1t_ms),
                fmt_opt(e.arborsum_total_nt_ms),
                e.rival_1t_ms,
                fmt_opt(e.rival_nt_ms),
                e.note
            );
        }
        out.push('\n');
    }

    if !report.math_kernels.is_empty() {
        let _ = writeln!(
            out,
            "## Suite 4: Elementary Math Kernels (`kernels::math`) vs NumPy / SciPy (`1T` & `{}T`)\n",
            report.effective_threads
        );
        let _ = writeln!(
            out,
            "| Kernel | Rival | N | Max ULP | Max Rel Diff | 1T==NT | Parity | Arbor 1T (ms) | Arbor NT (ms) | Rival 1T (ms) |"
        );
        let _ = writeln!(
            out,
            "| :--- | :--- | ---: | ---: | ---: | :---: | :---: | ---: | ---: | ---: |"
        );
        for e in &report.math_kernels {
            let _ = writeln!(
                out,
                "| `{}` | `{}` | {} | {} | {:.2e} | {} | {} | {:.3} | {:.3} | {:.3} |",
                e.kernel,
                e.rival_engine,
                e.n_elems,
                e.max_ulp_diff,
                e.max_rel_diff,
                if e.zero_ulp_1t_vs_nt { "PASS" } else { "FAIL" },
                if e.parity_pass { "PASS" } else { "FAIL" },
                e.arborsum_1t_ms,
                e.arborsum_nt_ms,
                e.rival_1t_ms,
            );
        }
        out.push('\n');
    }

    out
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn rivals_shap_entry_backward_compatible_serde_and_split_timing_markdown() {
        // Legacy JSON lacking the 4 optional cover calibration / end-to-end fields must parse.
        let legacy_json = r#"{
            "model_source": "xgboost",
            "mode": "linear-treeshap",
            "rival_engine": "shap-cpp",
            "max_abs_diff": 1.2e-5,
            "tolerance": 1e-4,
            "parity_pass": true,
            "arborsum_1t_ms": 1.42,
            "arborsum_nt_ms": 0.31,
            "rival_1t_ms": 5.10,
            "note": "legacy"
        }"#;
        let parsed: RivalsShapEntry = serde_json::from_str(legacy_json).unwrap();
        assert_eq!(parsed.arborsum_cover_calib_1t_ms, None);
        assert_eq!(parsed.arborsum_cover_calib_nt_ms, None);
        assert_eq!(parsed.arborsum_total_1t_ms, None);
        assert_eq!(parsed.arborsum_total_nt_ms, None);

        let split_entry = RivalsShapEntry {
            model_source: "xgboost".to_string(),
            mode: "linear-treeshap".to_string(),
            rival_engine: "shap-cpp".to_string(),
            max_abs_diff: 1.2e-5,
            tolerance: 1e-4,
            parity_pass: true,
            arborsum_1t_ms: 1.42,
            arborsum_nt_ms: 0.31,
            arborsum_cover_calib_1t_ms: Some(3.96),
            arborsum_cover_calib_nt_ms: Some(0.62),
            arborsum_total_1t_ms: Some(5.38),
            arborsum_total_nt_ms: Some(0.93),
            rival_1t_ms: 5.10,
            rival_nt_ms: None,
            note: "pure explain; cover_calib(train) 1T=3.960ms NT=0.620ms".to_string(),
        };
        let encoded = serde_json::to_string(&split_entry).unwrap();
        let decoded: RivalsShapEntry = serde_json::from_str(&encoded).unwrap();
        assert_eq!(decoded, split_entry);
    }

    #[test]
    fn p2_gap11_math_suite_and_oblivious_shap_interactions_interventional_unit_parity() {
        let pool_1t = ThreadPool::new(1).unwrap();
        let pool_2t = ThreadPool::new(2).unwrap();

        // 1. Direct verification of `evaluate_math_suite` against pure std f64 libm references.
        let tmp = TempWorkDir::acquire(None).unwrap();
        let inputs = generate_math_inputs(512, 42);
        let ref_exp: Vec<f64> = inputs.x_exp.iter().map(|&x| x.exp()).collect();
        let ref_ln: Vec<f64> = inputs.x_ln.iter().map(|&x| x.ln()).collect();
        let ref_ln1p: Vec<f64> = inputs.x_ln1p.iter().map(|&x| x.ln_1p()).collect();
        let ref_sig: Vec<f64> = inputs
            .x_sig
            .iter()
            .map(|&x| {
                if x >= 0.0 {
                    1.0 / (1.0 + (-x).exp())
                } else {
                    let e = x.exp();
                    e / (1.0 + e)
                }
            })
            .collect();
        let resp = DriverMathResp {
            entries: vec![
                DriverMathItem {
                    kernel: "exp_f64".to_string(),
                    rival_engine: "std::f64::exp".to_string(),
                    rival_1t_ms: 0.1,
                    out_path: write_f64_bin(&tmp.path.join("exp.f64"), &ref_exp).unwrap(),
                },
                DriverMathItem {
                    kernel: "ln_f64".to_string(),
                    rival_engine: "std::f64::ln".to_string(),
                    rival_1t_ms: 0.1,
                    out_path: write_f64_bin(&tmp.path.join("ln.f64"), &ref_ln).unwrap(),
                },
                DriverMathItem {
                    kernel: "ln_1p_f64".to_string(),
                    rival_engine: "std::f64::ln_1p".to_string(),
                    rival_1t_ms: 0.1,
                    out_path: write_f64_bin(&tmp.path.join("ln1p.f64"), &ref_ln1p).unwrap(),
                },
                DriverMathItem {
                    kernel: "sigmoid_pair_f64".to_string(),
                    rival_engine: "std::f64::sigmoid".to_string(),
                    rival_1t_ms: 0.1,
                    out_path: write_f64_bin(&tmp.path.join("sig.f64"), &ref_sig).unwrap(),
                },
            ],
        };
        let math_entries = evaluate_math_suite(&inputs, 0, 1, &pool_2t, &resp).unwrap();
        assert_eq!(math_entries.len(), 4);
        for e in &math_entries {
            assert!(
                e.parity_pass && e.zero_ulp_1t_vs_nt,
                "math suite failed for {}: ulp={}, rel={:e}",
                e.kernel,
                e.max_ulp_diff,
                e.max_rel_diff
            );
        }

        // 2. Direct verification of Oblivious VectorLeaf SHAP Linear, Interactions, & Interventional.
        let split = generate_gbdt_split(200, 32, 6, 77);
        let eval_view = RowMajorView::try_new(&split.x_test[..16 * 6], 16, 6).unwrap();
        let bg_view = RowMajorView::try_new(&split.x_test[16 * 6..32 * 6], 16, 6).unwrap();
        let dummy_shap_resp = DriverShapResp {
            lgb_model_path: String::new(),
            xgb_model_path: String::new(),
            lgb_pred_contrib_path: String::new(),
            lgb_pred_contrib_1t_ms: 0.0,
            lgb_pred_contrib_nt_ms: 0.0,
            shap_lgb_pd_path: String::new(),
            shap_lgb_pd_1t_ms: 0.0,
            shap_lgb_int_path: String::new(),
            shap_lgb_int_1t_ms: 0.0,
            shap_lgb_inter_path: String::new(),
            shap_lgb_inter_1t_ms: 0.0,
            xgb_pred_contribs_path: String::new(),
            xgb_pred_contribs_1t_ms: 0.0,
            xgb_pred_contribs_nt_ms: 0.0,
            xgb_pred_interactions_path: String::new(),
            xgb_pred_interactions_1t_ms: 0.0,
            xgb_pred_interactions_nt_ms: 0.0,
            shap_xgb_pd_path: String::new(),
            shap_xgb_pd_1t_ms: 0.0,
            shap_xgb_inter_path: String::new(),
            shap_xgb_inter_1t_ms: 0.0,
            cb_mc_shap_1t_ms: Some(1.0),
            cb_mc_shap_nt_ms: Some(0.5),
            shap_cb_mc_1t_ms: Some(2.0),
            cb_mc_inter_1t_ms: Some(3.0),
            cb_mc_inter_nt_ms: Some(1.5),
            cb_reg_inter_1t_ms: None,
            cb_reg_inter_nt_ms: None,
            shap_cb_reg_int_1t_ms: Some(1.2),
        };
        let ob_entries = evaluate_oblivious_shap_cases(
            &split.x_train,
            &split.y_mc_train,
            split.n_train,
            RowBlockView::from(eval_view),
            16,
            RowBlockView::from(bg_view),
            16,
            6,
            6,
            4,
            77,
            0,
            1,
            &pool_1t,
            &pool_2t,
            &dummy_shap_resp,
        )
        .unwrap();
        assert_eq!(ob_entries.len(), 4);
        assert!(ob_entries.iter().any(|e| e.mode == "interactions"));
        assert!(ob_entries.iter().any(|e| e.mode == "interventional"));
        for e in &ob_entries {
            assert!(
                e.parity_pass,
                "oblivious shap {} ({}) failed: diff={:e}",
                e.mode, e.rival_engine, e.max_abs_diff
            );
        }
    }
}
