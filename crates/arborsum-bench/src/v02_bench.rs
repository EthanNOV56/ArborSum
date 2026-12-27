//! Tier-A regression benchmarks closing the unmeasured `v0.2.1` hot-path blind spots.
//!
//! `v02_bench` is implemented entirely in safe Rust (`#![forbid(unsafe_code)]`) with zero
//! non-test `.unwrap()`/`.expect()`/`panic!()` calls and exposes five reproducible suites via
//! `arborsum-bench bench-v02`:
//!
//! 1. **Binning (`binning`)**:
//!    - Compares `StreamingRowBlockBuilder::push_pass1` (`1T` & `NT`) across `ColMajorView`
//!      packed vs strided (`f32` and `f64`), `RowMajorView` (`f32` and `f64`), and `CsrView`
//!      (`f32`), guarding against Issue #9 packed `ColMajorView` 1T regressions.
//! 2. **Core Kernels (`kernels`)**:
//!    - `scan_unconstrained_numerical_split` (`Scalar` vs `Avx2`, `k_fin in {64, 255}`, `1T` & `NT`),
//!    - `*_f64` vs `*_f32` histogram kernels (`dense_u8_contiguous`, `dense_u8_indexed`,
//!      `dense_u4_contiguous`, `sparse_contiguous`, `1T` & `NT`),
//!    - `det_block` and `det_multi_block` (`contiguous` & `indexed`, `f32` & `f64`, `1T` & `NT`),
//!    - `FlatTree::predict_leaf_f32` / `predict_leaf_block_seq_into` / `visit_leaf_block_seq`,
//!    - `TreeEnsemble::*_seq_into` vs parallel `predict_row_major_f32_into` micro-batch sweep
//!      (`B in {1, 8, 32, 64}`),
//!    - large-batch `TreeEnsemble::predict_block_into` across `RowMajor` and `ColMajor` packed &
//!      strided (`f32` and `f64`) views.
//! 3. **GBDT (`gbdt`)**:
//!    - `1T` & `NT` training for `Gbdt` (`F32` baseline vs `GradHessPrecision::F64` + `f64` targets),
//!      `BoostingType::Rf`, `BoostingType::Dart`, `ObjectiveSpec::Mape`,
//!      `ObjectiveSpec::MulticlassOva`, and `ObjectiveSpec::XeNdcg`, plus `GbdtModel::*_seq_into`
//!      micro-batch predict sweep (`B in {1, 8, 32, 64}`).
//! 4. **Forest (`forest`)**:
//!    - `1T` & `NT` training for `SplitStrategy::Exact` (`CartRegressor` `f64` vs Histogram,
//!      `CartClassifier` `Gini` / `EntropyLn`), `RandomForestRegressor` with `HonestConfig` +
//!      `leaf_membership` (`Exact` `f64` & `Histogram` `f32`), and `ExactCustomForestBuilder`,
//!      plus `ForestLeafMembership` + `SparseKernelWeights` extraction (`1T` seq vs `NT` pool),
//!      `*_seq_into` micro-batch predict sweep (`B in {1, 8, 32, 64}`), multiclass Histogram
//!      RF/ET with `~18%` `NaN` missingness & OOB (`K = 7`), and deep `d12` Forest predict.
//! 5. **SHAP (`shap`)**:
//!    - `TreeShapExplainer::explain_interactions_block_into` (`1T` & `NT`) across feature counts
//!      with `0`-ULP `1T == NT`, interaction symmetry, and sum-to-margin efficiency checks, plus
//!      deep `max_depth > 64` dynamic-quadrature Linear TreeSHAP (`1T` & `NT`).

#![forbid(unsafe_code)]

use std::fmt::Write as _;
use std::hint::black_box;
use std::sync::atomic::{AtomicBool, Ordering};
use std::time::Instant;

use arborsum::prelude::*;
use arborsum_core::kernels::neumaier_sum;
use arborsum_core::{
    AlignedVec, CpuTopology, DEFAULT_SPIN_ITERS, FeatureColumn, FeatureColumnMeta, HistBin,
    KernelBackend, LEAF_NODE_INDEX, MathBackend, PerThreadScratch, PostTransform,
    StreamingRowBlockBuilder, TreeNode, TreeNodeStat, WorkloadScale, Xoshiro256PlusPlus,
    build_column_histogram_det_block_contiguous, build_column_histogram_det_block_contiguous_f64,
    build_column_histogram_det_multi_block_contiguous,
    build_column_histogram_det_multi_block_contiguous_f64,
    build_column_histogram_det_multi_block_indexed,
    build_column_histogram_det_multi_block_indexed_f64, build_histogram_dense_u4_contiguous,
    build_histogram_dense_u4_contiguous_f64, build_histogram_dense_u8_contiguous,
    build_histogram_dense_u8_contiguous_f64, build_histogram_dense_u8_indexed,
    build_histogram_dense_u8_indexed_f64, build_histogram_sparse_contiguous,
    build_histogram_sparse_contiguous_f64, exp_f64_into_with_backend, is_avx2_available,
    is_avx2_fma_available, is_avx512_available, ln_1p_f64_into_with_backend,
    ln_f64_into_with_backend, merge_histograms, scan_unconstrained_numerical_split,
    sigmoid_pair_f64_into,
};
use serde::{Deserialize, Serialize};

use crate::env_manifest::{RunEnvironment, append_environment_markdown};
use crate::m1_bench::TopologySummary;
use crate::parity::{assert_f64_slice_bit_exact, median_f64};

/// Canonical micro-batch sizes swept for `*_seq_into` vs parallel crossover measurement.
pub const V02_MICRO_BATCH_SIZES: [usize; 4] = [1, 8, 32, 64];

/// Stride padding (elements) applied to strided `ColMajorView` inputs in Suite 1 (`binning`).
pub const V02_COL_STRIDE_PAD: usize = 17;

/// Deterministic row-block size used by `det_multi_block` histogram benchmarks.
pub const V02_DET_BLOCK_ROWS: usize = 4_096;

/// Maximum allowed SHAP interaction symmetry residual `|Phi[i, j] - Phi[j, i]|`.
pub const V02_SHAP_SYMMETRY_TOL: f64 = 1e-11;

/// Maximum allowed SHAP interaction efficiency residual `|sum(Phi) + bias - f_raw(x)|`.
pub const V02_SHAP_EFFICIENCY_TOL: f64 = 1e-10;

/// Maximum allowed `SparseKernelWeights` row-sum residual `|sum_i alpha_{q,i} - 1.0|`.
pub const V02_KERNEL_WEIGHT_SUM_TOL: f64 = 1e-12;

// ============================================================================
// Public Configuration & Suite Enums
// ============================================================================

/// Benchmark suite selector for `arborsum-bench bench-v02`.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "kebab-case")]
pub enum V02Suite {
    /// Run all five Tier-A `v0.2.1` suites (`binning`, `kernels`, `gbdt`, `forest`, `shap`).
    #[default]
    All,
    /// Suite 1: Data/Binning `push_pass1` (`ColMajor` packed/strided, `RowMajor`, `Csr`).
    Binning,
    /// Suite 2: Core Kernels (split scan, `*_f64` hist, `det_block`, leaf predict, `*_seq_into`).
    Kernels,
    /// Suite 3: GBDT (`Rf`, `Dart`, `Mape`, `MulticlassOva`, `XeNdcg`, `F64`, `*_seq_into`).
    Gbdt,
    /// Suite 4: Forest (`Exact`, `Honest`, `Custom`, `SparseKernelWeights`, `f64`, `*_seq_into`).
    Forest,
    /// Suite 5: SHAP (`explain_interactions_block_into`).
    Shap,
}

impl V02Suite {
    /// Canonical kebab-case CLI/report identifier.
    #[must_use]
    pub const fn slug(self) -> &'static str {
        match self {
            Self::All => "all",
            Self::Binning => "binning",
            Self::Kernels => "kernels",
            Self::Gbdt => "gbdt",
            Self::Forest => "forest",
            Self::Shap => "shap",
        }
    }

    #[inline]
    const fn includes_binning(self) -> bool {
        matches!(self, Self::All | Self::Binning)
    }

    #[inline]
    const fn includes_kernels(self) -> bool {
        matches!(self, Self::All | Self::Kernels)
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
}

/// Dataset scale tier for `arborsum-bench bench-v02`.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "kebab-case")]
pub enum V02Scale {
    /// Fast smoke scale for CI and quick verification.
    Smoke,
    /// Standard Tier-A regression scale.
    #[default]
    Standard,
    /// Full scale for deeper cache/scaling sweeps.
    Full,
}

impl V02Scale {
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

impl From<WorkloadScale> for V02Scale {
    fn from(value: WorkloadScale) -> Self {
        match value {
            WorkloadScale::Smoke => Self::Smoke,
            WorkloadScale::Standard => Self::Standard,
            WorkloadScale::Full => Self::Full,
        }
    }
}

/// Validated configuration for [`run_v02_bench`] and `arborsum-bench bench-v02`.
#[derive(Clone, Debug, PartialEq)]
pub struct V02BenchConfig {
    /// Selected benchmark suite (`all`, `binning`, `kernels`, `gbdt`, `forest`, `shap`).
    pub suite: V02Suite,
    /// Dataset scale tier (`--smoke` overrides this to [`V02Scale::Smoke`]).
    pub scale: V02Scale,
    /// Explicit thread count (`None` auto-detects L3-coherent cores via [`CpuTopology::detect`]).
    pub threads: Option<usize>,
    /// Timed repeat count (`None` resolves to `1` smoke, `3` standard, `5` full; `Some(0)` rejected).
    pub repeats: Option<usize>,
    /// Busy-wait spin iterations before OS parking inside [`ThreadPool`].
    pub spin_iters: u32,
    /// Master deterministic PRNG seed.
    pub seed: u64,
    /// Fast smoke override (`true` forces [`V02Scale::Smoke`]).
    pub smoke: bool,
}

impl Default for V02BenchConfig {
    fn default() -> Self {
        Self {
            suite: V02Suite::All,
            scale: V02Scale::Standard,
            threads: None,
            repeats: None,
            spin_iters: DEFAULT_SPIN_ITERS,
            seed: 42,
            smoke: false,
        }
    }
}

impl V02BenchConfig {
    /// Returns the effective scale tier (`Smoke` whenever `self.smoke` is set).
    #[must_use]
    pub const fn effective_scale(&self) -> V02Scale {
        if self.smoke {
            V02Scale::Smoke
        } else {
            self.scale
        }
    }

    /// Returns `true` when running at [`V02Scale::Smoke`].
    #[must_use]
    pub const fn is_smoke(&self) -> bool {
        matches!(self.effective_scale(), V02Scale::Smoke)
    }

    /// Returns the resolved measurement repeat count (`1` smoke, `3` standard, `5` full).
    #[must_use]
    pub const fn effective_repeats(&self) -> usize {
        match self.repeats {
            Some(r) => r,
            None => match self.effective_scale() {
                V02Scale::Smoke => 1,
                V02Scale::Standard => 3,
                V02Scale::Full => 5,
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
// Structured Report Types (JSON + GFM Markdown)
// ============================================================================

/// Suite 1 (`binning`) entry for `StreamingRowBlockBuilder::push_pass1`.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct V02BinningEntry {
    /// Input view label (e.g. `"col-major-f32-packed"`, `"col-major-f32-strided"`).
    pub view: String,
    /// Matrix rows ingested.
    pub n_rows: usize,
    /// Feature columns ingested.
    pub n_cols: usize,
    /// Effective column stride for `ColMajorView` (`None` for row-major / CSR).
    #[serde(skip_serializing_if = "Option::is_none")]
    pub col_stride: Option<usize>,
    /// 1-thread median `push_pass1` time in milliseconds.
    pub time_1t_ms: f64,
    /// N-thread median `push_pass1` time in milliseconds.
    pub time_nt_ms: f64,
    /// 1-thread throughput in million cells per second.
    pub mcells_per_sec_1t: f64,
    /// N-thread throughput in million cells per second.
    pub mcells_per_sec_nt: f64,
    /// Parallel scaling speedup (`time_1t_ms / time_nt_ms`).
    pub scaling_speedup: f64,
    /// Exact agreement of global missing/zero counts between 1T and NT (and reference view).
    pub counts_exact: bool,
}

/// Suite 1 packed-vs-strided `ColMajorView` regression ratios.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct V02BinningSummary {
    /// Per-view `push_pass1` measurements.
    pub entries: Vec<V02BinningEntry>,
    /// Ratio `col_major_f32_packed_1t_ms / col_major_f32_strided_1t_ms` (`<= 1.05` expected).
    pub col_f32_packed_vs_strided_1t_ratio: f64,
    /// Ratio `col_major_f64_packed_1t_ms / col_major_f64_strided_1t_ms` (`<= 1.05` expected).
    pub col_f64_packed_vs_strided_1t_ratio: f64,
}

/// Suite 2a: `scan_unconstrained_numerical_split` benchmark entry.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct V02SplitScanEntry {
    /// Number of finite bins scanned (`k_fin`).
    pub k_fin: usize,
    /// Number of feature histograms scanned per timed batch.
    pub n_features: usize,
    /// Inner scan repetitions per timed measurement.
    pub inner_iters: usize,
    /// 1-thread scalar median latency per feature scan in nanoseconds.
    pub scalar_1t_ns_per_feat: f64,
    /// 1-thread AVX2/Auto median latency per feature scan in nanoseconds.
    pub fast_1t_ns_per_feat: f64,
    /// N-thread AVX2/Auto median latency per feature scan in nanoseconds.
    pub fast_nt_ns_per_feat: f64,
    /// Active fast backend name (`"avx2"` or `"scalar"`).
    pub fast_backend: String,
    /// 1T fast vs scalar speedup (`scalar_1t_ns / fast_1t_ns`).
    pub simd_speedup_1t: f64,
    /// Parallel scaling speedup (`fast_1t_ns / fast_nt_ns`).
    pub scaling_speedup: f64,
    /// Strict `0`-ULP winner equality between `Scalar` and fast backend.
    pub zero_ulp_scalar_vs_fast: bool,
}

/// Suite 2b: Histogram kernel comparison (`*_f32` vs `*_f64`, and `det_block` / `det_multi_block`).
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct V02HistKernelEntry {
    /// Kernel identifier (e.g. `"dense-u8-contig"`, `"det-multi-block-indexed"`).
    pub kernel: String,
    /// Gradient precision (`"f32"` or `"f64"`).
    pub precision: String,
    /// Rows processed per feature column.
    pub n_rows: usize,
    /// Feature columns processed per timed call.
    pub n_cols: usize,
    /// 1-thread median wall time in milliseconds.
    pub time_1t_ms: f64,
    /// N-thread median wall time in milliseconds.
    pub time_nt_ms: f64,
    /// 1-thread aggregate throughput in million feature-rows per second.
    pub mrows_per_sec_1t: f64,
    /// N-thread aggregate throughput in million feature-rows per second.
    pub mrows_per_sec_nt: f64,
    /// Parallel scaling speedup (`time_1t_ms / time_nt_ms`).
    pub scaling_speedup: f64,
    /// Optional `f64 / f32` 1T wall-time overhead ratio (populated on `"f64"` entries).
    #[serde(skip_serializing_if = "Option::is_none")]
    pub f64_vs_f32_1t_ratio: Option<f64>,
    /// Correctness parity check (`true` when `1T == NT` and `det_multi == det_block+merge`).
    pub parity_ok: bool,
}

/// Suite 2c: `FlatTree::predict_leaf_*` and `visit_leaf_block_seq` entry.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct V02LeafPredictEntry {
    /// Method identifier (`"predict-leaf-f32-loop"`, `"predict-leaf-block-seq-rm"`, etc.).
    pub method: String,
    /// Rows evaluated.
    pub n_rows: usize,
    /// Median wall time in milliseconds.
    pub time_ms: f64,
    /// Latency per row in nanoseconds.
    pub ns_per_row: f64,
    /// Throughput in million rows per second.
    pub mrows_per_sec: f64,
    /// Exact leaf-ID equality against `predict_leaf_f32` reference.
    pub leaf_ids_exact: bool,
}

/// Micro-batch `*_seq_into` vs parallel `*_into` crossover entry (`B in {1, 8, 32, 64}`).
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct V02MicroBatchEntry {
    /// Model family / surface (`"tree-ensemble"`, `"gbdt-model"`, `"rf-exact-honest"`).
    pub surface: String,
    /// Batch size `B`.
    pub batch_size: usize,
    /// Number of trees in the evaluated ensemble.
    pub num_trees: usize,
    /// Pool-free `*_seq_into` median latency per batch in microseconds.
    pub seq_us: f64,
    /// Parallel `*_into` with `1T` pool median latency per batch in microseconds.
    pub pool_1t_us: f64,
    /// Parallel `*_into` with `NT` pool median latency per batch in microseconds.
    pub pool_nt_us: f64,
    /// `seq_into` throughput in million rows per second.
    pub seq_mrows_per_sec: f64,
    /// `NT` pool throughput in million rows per second.
    pub pool_nt_mrows_per_sec: f64,
    /// Ratio `pool_nt_us / seq_us` (`> 1.0` means `seq_into` is faster than `NT` pool).
    pub seq_vs_nt_speedup: f64,
    /// Strict `0`-ULP equality across `seq_into`, `pool_1t`, and `pool_nt`.
    pub zero_ulp_exact: bool,
}

/// Suite 2e: Large-batch `TreeEnsemble::predict_block_into` across `RowMajor` and `ColMajor`
/// packed/strided (`f32` & `f64`) views (M2 LinearSpan tile-transpose & widen guard).
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct V02ColMajorPredictEntry {
    /// View label (e.g. `"row-major-f32"`, `"col-major-f32-packed"`, `"col-major-f32-strided"`,
    /// `"row-major-f64"`, `"col-major-f64-packed"`, `"col-major-f64-strided"`).
    pub view: String,
    /// Evaluation rows.
    pub n_rows: usize,
    /// Feature columns.
    pub n_cols: usize,
    /// Number of trees in the evaluated ensemble.
    pub num_trees: usize,
    /// Column stride (`None` for row-major).
    #[serde(skip_serializing_if = "Option::is_none")]
    pub col_stride: Option<usize>,
    /// 1-thread median wall time in milliseconds.
    pub time_1t_ms: f64,
    /// N-thread median wall time in milliseconds.
    pub time_nt_ms: f64,
    /// 1-thread throughput in million rows per second.
    pub mrows_per_sec_1t: f64,
    /// N-thread throughput in million rows per second.
    pub mrows_per_sec_nt: f64,
    /// Parallel scaling speedup (`time_1t_ms / time_nt_ms`).
    pub scaling_speedup: f64,
    /// Strict `0`-ULP parity (`1T == NT` and exact agreement with `RowMajorView` reference).
    pub zero_ulp_exact: bool,
}

/// Suite 2f: Elementary transcendental math kernels (`kernels::math`) Scalar vs SIMD (`1T` & `NT`).
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct V02MathKernelEntry {
    /// Kernel identifier (`"exp_f64"`, `"ln_f64"`, `"ln_1p_f64"`, `"sigmoid_pair_f64"`).
    pub kernel: String,
    /// Number of `f64` elements processed per timed call.
    pub n_elems: usize,
    /// Active fast backend resolved on this host (`"avx512"`, `"avx2-fma"`, or `"scalar"`).
    pub fast_backend: String,
    /// 1-thread `MathBackend::Scalar` median wall time in milliseconds.
    pub scalar_1t_ms: f64,
    /// 1-thread active fast backend median wall time in milliseconds.
    pub fast_1t_ms: f64,
    /// N-thread active fast backend median wall time in milliseconds.
    pub fast_nt_ms: f64,
    /// 1-thread fast throughput in million values per second.
    pub mvals_per_sec_1t: f64,
    /// N-thread fast throughput in million values per second.
    pub mvals_per_sec_nt: f64,
    /// 1-thread SIMD speedup (`scalar_1t_ms / fast_1t_ms`).
    pub simd_speedup_1t: f64,
    /// Parallel scaling speedup (`fast_1t_ms / fast_nt_ms`).
    pub scaling_speedup: f64,
    /// Strict `0`-ULP equality between `Scalar` and active fast backend.
    pub zero_ulp_scalar_vs_fast: bool,
    /// Strict `0`-ULP equality between `1T` and `NT`.
    pub zero_ulp_1t_vs_nt: bool,
}

/// Aggregated Suite 2 (`kernels`) report.
#[derive(Clone, Debug, Default, PartialEq, Serialize, Deserialize)]
pub struct V02KernelsReport {
    /// `scan_unconstrained_numerical_split` results.
    pub split_scan: Vec<V02SplitScanEntry>,
    /// `*_f32` vs `*_f64` and `det_block`/`det_multi_block` histogram kernel results.
    pub histograms: Vec<V02HistKernelEntry>,
    /// `FlatTree::predict_leaf_*` / `visit_leaf_block_seq` results.
    pub leaf_predict: Vec<V02LeafPredictEntry>,
    /// `TreeEnsemble::*_seq_into` vs parallel micro-batch sweep (`B = 1, 8, 32, 64`).
    pub micro_batch: Vec<V02MicroBatchEntry>,
    /// Large-batch `TreeEnsemble::predict_block_into` across `ColMajorView<f32|f64>` packed & strided.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub col_major_predict: Vec<V02ColMajorPredictEntry>,
    /// Standalone `kernels::math` (`exp`/`ln`/`ln_1p`/`sigmoid_pair`) Scalar vs SIMD throughput.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub math_kernels: Vec<V02MathKernelEntry>,
}

/// Training benchmark entry shared by Suite 3 (`gbdt`) and Suite 4 (`forest`).
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct V02TrainEntry {
    /// Case identifier (e.g. `"gbdt-l2-f64"`, `"rf-reg-exact-honest-f64"`).
    pub case_id: String,
    /// Training rows.
    pub n_rows: usize,
    /// Feature columns.
    pub n_cols: usize,
    /// Fitted tree count.
    pub num_trees: usize,
    /// 1-thread median fit wall time in milliseconds.
    pub fit_1t_ms: f64,
    /// N-thread median fit wall time in milliseconds.
    pub fit_nt_ms: f64,
    /// Parallel fit speedup (`fit_1t_ms / fit_nt_ms`).
    pub scaling_speedup: f64,
    /// Strict `0`-ULP `1T == NT` prediction parity check.
    pub zero_ulp_1t_vs_nt: bool,
    /// Compact diagnostic note (e.g. precision, leaf membership count, or criterion).
    pub detail: String,
}

/// Suite 3c (`gbdt`): `v0.3` Oblivious, Vector-Leaf, Leaf-Matrix, and Range Inference entry.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct V02ObliviousPredictEntry {
    /// Case identifier (e.g. `"oblivious-d6-l2"`, `"oblivious-vl-mc7"`, `"predict-leaf-matrix-into"`).
    pub case_id: String,
    /// Input view layout (`"row-major-f32"` or `"col-major-f32-packed"`).
    pub view: String,
    /// Evaluation row count.
    pub n_rows: usize,
    /// Feature column count.
    pub n_cols: usize,
    /// Number of trees in the evaluated ensemble.
    pub num_trees: usize,
    /// Number of outputs `K` per row.
    pub num_outputs: usize,
    /// 1-thread median inference wall time in milliseconds.
    pub time_1t_ms: f64,
    /// N-thread median inference wall time in milliseconds.
    pub time_nt_ms: f64,
    /// 1-thread throughput in million rows per second.
    pub mrows_per_sec_1t: f64,
    /// N-thread throughput in million rows per second.
    pub mrows_per_sec_nt: f64,
    /// Parallel scaling speedup (`time_1t_ms / time_nt_ms`).
    pub scaling_speedup: f64,
    /// Optional 1T speedup relative to the matched `FlatTree` baseline (`flat_1t / self_1t`).
    #[serde(skip_serializing_if = "Option::is_none")]
    pub speedup_vs_flat_1t: Option<f64>,
    /// Optional NT speedup relative to the matched `FlatTree` baseline (`flat_nt / self_nt`).
    #[serde(skip_serializing_if = "Option::is_none")]
    pub speedup_vs_flat_nt: Option<f64>,
    /// Strict `0`-ULP parity (`seq == pool_nt` and `ColMajor == RowMajor`).
    pub zero_ulp_exact: bool,
}

/// Suite 3 (`gbdt`) report.
#[derive(Clone, Debug, Default, PartialEq, Serialize, Deserialize)]
pub struct V02GbdtReport {
    /// `1T` & `NT` training results for `v0.2.1` GBDT modes/objectives/precisions.
    pub training: Vec<V02TrainEntry>,
    /// `GbdtModel::*_seq_into` vs parallel micro-batch sweep (`B = 1, 8, 32, 64`).
    pub micro_batch: Vec<V02MicroBatchEntry>,
    /// `v0.3` Tier-A GBDT training cases (`Oblivious`, `VectorLeaf`, `Gamma`, `MultiRMSE`,
    /// `MultiQuantile`, `NormalNLL`, `fit_continue` + `with_train_rows`).
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub v03_training: Vec<V02TrainEntry>,
    /// `v0.3` Tier-A inference throughput & speedup entries (`Oblivious` `D=6`/`D=8`, `mc-7`
    /// `VectorLeaf`, `predict_leaf_matrix_into`, `predict_block_with_range_into`).
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub v03_predict: Vec<V02ObliviousPredictEntry>,
}

/// Suite 4b: `ForestLeafMembership` + `SparseKernelWeights` extraction benchmark entry.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct V02KernelWeightsEntry {
    /// Source forest label.
    pub model_id: String,
    /// Number of training rows indexed in `ForestLeafMembership`.
    pub n_train_rows: usize,
    /// Number of query rows evaluated.
    pub n_query_rows: usize,
    /// Total leaves stored across all trees in `ForestLeafMembership`.
    pub total_leaves: usize,
    /// Membership CSR non-zero count.
    pub membership_nnz: usize,
    /// Resulting `SparseKernelWeights` CSR non-zero count.
    pub weights_nnz: usize,
    /// 1-thread `kernel_weights_block_seq` median time in milliseconds.
    pub time_1t_ms: f64,
    /// N-thread `kernel_weights_block_with_pool` median time in milliseconds.
    pub time_nt_ms: f64,
    /// N-thread query throughput in thousand queries per second.
    pub kqueries_per_sec_nt: f64,
    /// Parallel scaling speedup (`time_1t_ms / time_nt_ms`).
    pub scaling_speedup: f64,
    /// Maximum `|sum_i alpha_{q,i} - 1.0|` across all query rows.
    pub max_row_sum_err: f64,
    /// Strict `0`-ULP `1T == NT` equality of CSR structure and weights.
    pub zero_ulp_1t_vs_nt: bool,
}

/// Suite 4e: Deep `d12` Forest `predict_block_into` (`E1` regression guard).
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct V02DeepForestPredictEntry {
    /// View label (`"row-major-f32"`, `"col-major-f32-packed"`).
    pub view: String,
    /// Evaluation rows.
    pub n_rows: usize,
    /// Feature columns.
    pub n_cols: usize,
    /// Number of trees in the fitted deep forest.
    pub num_trees: usize,
    /// Realized maximum depth across the fitted forest (`> 6`).
    pub actual_max_depth: u32,
    /// Mean leaf count per tree.
    pub mean_leaves_per_tree: f64,
    /// 1-thread median predict wall time in milliseconds.
    pub time_1t_ms: f64,
    /// N-thread median predict wall time in milliseconds.
    pub time_nt_ms: f64,
    /// 1-thread throughput in million rows per second.
    pub mrows_per_sec_1t: f64,
    /// N-thread throughput in million rows per second.
    pub mrows_per_sec_nt: f64,
    /// Parallel scaling speedup (`time_1t_ms / time_nt_ms`).
    pub scaling_speedup: f64,
    /// Strict `0`-ULP parity (`seq == 1T == NT` and `ColMajor == RowMajor`).
    pub zero_ulp_exact: bool,
}

/// Suite 4f (`forest`): `SparseKernelWeights::weighted_quantiles_into` benchmark entry.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct V02WeightedQuantilesEntry {
    /// Number of query rows evaluated.
    pub n_query_rows: usize,
    /// Number of quantiles evaluated per query row.
    pub n_alphas: usize,
    /// Non-zero weight entries in the CSR kernel matrix.
    pub weights_nnz: usize,
    /// 1-thread `weighted_quantiles_seq_into` median time in milliseconds.
    pub time_1t_ms: f64,
    /// N-thread `weighted_quantiles_into` median time in milliseconds.
    pub time_nt_ms: f64,
    /// N-thread query throughput in thousand queries per second.
    pub kqueries_per_sec_nt: f64,
    /// Parallel scaling speedup (`time_1t_ms / time_nt_ms`).
    pub scaling_speedup: f64,
    /// Strict `0`-ULP `1T == NT` equality and monotone quantile ordering check.
    pub zero_ulp_1t_vs_nt: bool,
}

/// Suite 4 (`forest`) report.
#[derive(Clone, Debug, Default, PartialEq, Serialize, Deserialize)]
pub struct V02ForestReport {
    /// `1T` & `NT` training results for `Exact`, `Honest`, `Custom`, `f64`, `EntropyLn`.
    pub training: Vec<V02TrainEntry>,
    /// `ForestLeafMembership` + `SparseKernelWeights` extraction results.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub kernel_weights: Option<V02KernelWeightsEntry>,
    /// Forest `*_seq_into` vs parallel micro-batch sweep (`B = 1, 8, 32, 64`).
    pub micro_batch: Vec<V02MicroBatchEntry>,
    /// Multiclass Histogram RF/ET with `~18%` `NaN` missingness and OOB scoring (`K = 7`, M1/M2 guard).
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub multiclass_missing: Vec<V02TrainEntry>,
    /// Deep `d12` Forest `predict_block_into` (`E1` guard).
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub deep_predict: Vec<V02DeepForestPredictEntry>,
    /// `v0.3` Tier-A forest training cases (`Exact ExtraTrees`, `HistogramCustomForestBuilder`,
    /// `SamplingStrategy::Clustered` + `TreeGroupProvenance`).
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub v03_training: Vec<V02TrainEntry>,
    /// `v0.3` `SparseKernelWeights::weighted_quantiles_into` (`1T` vs `NT`) benchmark entry.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub v03_weighted_quantiles: Option<V02WeightedQuantilesEntry>,
}

/// Suite 5c (`shap`): `v0.3` Oblivious & Vector-Leaf TreeSHAP entry.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct V02ShapObliviousEntry {
    /// Case identifier (`"oblivious-d6-scalar"`, `"oblivious-d6-vl-mc7"`, `"flattree-vl-mc7"`).
    pub case_id: String,
    /// Feature dimension `P`.
    pub n_features: usize,
    /// Number of trees in the explained ensemble.
    pub n_trees: usize,
    /// Maximum tree depth.
    pub max_depth: u32,
    /// Number of outputs `K`.
    pub num_outputs: usize,
    /// Number of explained evaluation rows.
    pub n_eval_rows: usize,
    /// 1-thread median Linear TreeSHAP wall time in milliseconds.
    pub time_1t_ms: f64,
    /// N-thread median Linear TreeSHAP wall time in milliseconds.
    pub time_nt_ms: f64,
    /// 1-thread latency per row in microseconds.
    pub us_per_row_1t: f64,
    /// N-thread latency per row in microseconds.
    pub us_per_row_nt: f64,
    /// N-thread throughput in rows per second.
    pub rows_per_sec_nt: f64,
    /// Parallel scaling speedup (`time_1t_ms / time_nt_ms`).
    pub scaling_speedup: f64,
    /// Maximum efficiency residual `max |sum_j phi_{k,j} + bias_k - f_raw_k(x)|`.
    pub max_efficiency_err: f64,
    /// Maximum residual between Linear and PathDependent TreeSHAP.
    pub max_lin_vs_pd_err: f64,
    /// Strict `0`-ULP `1T == NT` determinism verification.
    pub zero_ulp_1t_vs_nt: bool,
}

/// Suite 5b (`shap`): Deep `max_depth > 64` dynamic-quadrature Linear TreeSHAP (`C3` guard).
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct V02ShapDeepLinearEntry {
    /// Feature dimension `P`.
    pub n_features: usize,
    /// Number of trees in the synthetic deep ensemble.
    pub n_trees: usize,
    /// Realized maximum tree depth (`> 64`, exercising `eval_tree_linear_dynamic`).
    pub max_depth: u32,
    /// Number of explained evaluation rows.
    pub n_eval_rows: usize,
    /// 1-thread median wall time in milliseconds.
    pub time_1t_ms: f64,
    /// N-thread median wall time in milliseconds.
    pub time_nt_ms: f64,
    /// 1-thread latency per row in microseconds.
    pub us_per_row_1t: f64,
    /// N-thread latency per row in microseconds.
    pub us_per_row_nt: f64,
    /// N-thread throughput in rows per second.
    pub rows_per_sec_nt: f64,
    /// Parallel scaling speedup (`time_1t_ms / time_nt_ms`).
    pub scaling_speedup: f64,
    /// Maximum efficiency error `max |sum_j phi_j + bias - f_raw(x)|`.
    pub max_efficiency_err: f64,
    /// Strict `0`-ULP `1T == NT` determinism verification.
    pub zero_ulp_1t_vs_nt: bool,
}

/// Suite 5 (`shap`): `TreeShapExplainer::explain_interactions_block_into` entry.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct V02ShapInteractionEntry {
    /// Feature dimension `P` (interaction matrix is `P x P` per row).
    pub n_features: usize,
    /// Number of trees in the explained ensemble.
    pub n_trees: usize,
    /// Maximum tree depth.
    pub max_depth: u32,
    /// Number of explained evaluation rows.
    pub n_eval_rows: usize,
    /// 1-thread median wall time in milliseconds.
    pub time_1t_ms: f64,
    /// N-thread median wall time in milliseconds.
    pub time_nt_ms: f64,
    /// 1-thread latency per row in microseconds.
    pub us_per_row_1t: f64,
    /// N-thread latency per row in microseconds.
    pub us_per_row_nt: f64,
    /// N-thread throughput in rows per second.
    pub rows_per_sec_nt: f64,
    /// Parallel scaling speedup (`time_1t_ms / time_nt_ms`).
    pub scaling_speedup: f64,
    /// Maximum symmetry error `max |Phi[i, j] - Phi[j, i]|`.
    pub max_symmetry_err: f64,
    /// Maximum efficiency error `max |sum_{i,j} Phi[i, j] + bias - f_raw(x)|`.
    pub max_efficiency_err: f64,
    /// Strict `0`-ULP `1T == NT` determinism verification.
    pub zero_ulp_1t_vs_nt: bool,
}

/// Top-level structured report emitted by `arborsum-bench bench-v02`.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct V02BenchReport {
    /// Workspace crate version (`arborsum::VERSION`).
    pub arborsum_version: String,
    /// Selected suite slug.
    pub suite: String,
    /// Effective scale tier slug.
    pub scale: String,
    /// Whether `--smoke` mode was active.
    pub smoke: bool,
    /// Resolved N-thread count.
    pub effective_threads: usize,
    /// Effective repeat count per timed measurement.
    pub repeats: usize,
    /// Busy-wait spin iterations configured on [`ThreadPool`].
    pub spin_iters: u32,
    /// Master PRNG seed.
    pub seed: u64,
    /// Whether AVX2 was detected at runtime.
    pub avx2_available: bool,
    /// Host CPU topology snapshot.
    pub topology: TopologySummary,
    /// Runtime hardware, toolchain, and Git provenance manifest.
    #[serde(default)]
    pub environment: RunEnvironment,
    /// Suite 1 (`binning`) summary, when run.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub binning: Option<V02BinningSummary>,
    /// Suite 2 (`kernels`) summary, when run.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub kernels: Option<V02KernelsReport>,
    /// Suite 3 (`gbdt`) summary, when run.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub gbdt: Option<V02GbdtReport>,
    /// Suite 4 (`forest`) summary, when run.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub forest: Option<V02ForestReport>,
    /// Suite 5 (`shap`) `explain_interactions_block_into` entries, when run.
    pub shap_interactions: Vec<V02ShapInteractionEntry>,
    /// Suite 5b (`shap`) deep `max_depth > 64` dynamic LinearSHAP entries (`C3` guard), when run.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub shap_deep_linear: Vec<V02ShapDeepLinearEntry>,
    /// Suite 5c (`shap`) `v0.3` Oblivious & Vector-Leaf TreeSHAP entries, when run.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub shap_v03_oblivious: Vec<V02ShapObliviousEntry>,
}

// ============================================================================
// Timing & Deterministic Data Helpers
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

/// Deterministic dense matrix generator with mixed continuous scales, `~4%` zeros, and `~2%` NaNs.
struct SyntheticDenseData {
    row_major_f32: Vec<f32>,
    row_major_f64: Vec<f64>,
    y_reg_f32: Vec<f32>,
    y_reg_f64: Vec<f64>,
    y_pos_f32: Vec<f32>,
    y_multiclass_f32: Vec<f32>,
    y_rank_f32: Vec<f32>,
    rank_groups: Vec<u32>,
}

fn generate_dense_data(n_rows: usize, n_cols: usize, seed: u64) -> SyntheticDenseData {
    let mut rng = Xoshiro256PlusPlus::from_seed(seed);
    let total = n_rows * n_cols;
    let mut row_major_f32 = vec![0.0_f32; total];
    let mut row_major_f64 = vec![0.0_f64; total];
    let mut y_reg_f32 = vec![0.0_f32; n_rows];
    let mut y_reg_f64 = vec![0.0_f64; n_rows];
    let mut y_pos_f32 = vec![0.0_f32; n_rows];
    let mut y_multiclass_f32 = vec![0.0_f32; n_rows];
    let mut y_rank_f32 = vec![0.0_f32; n_rows];

    for r in 0..n_rows {
        let base = r * n_cols;
        let mut signal = 0.0_f64;
        for c in 0..n_cols {
            let u = rng.next_f64();
            let val = if u < 0.02 {
                f64::NAN
            } else if u < 0.06 {
                0.0
            } else {
                // Centered continuous value with column-dependent scale.
                let centered = (rng.next_f64() - 0.5) * 4.0;
                centered * (1.0 + 0.1 * (c % 5) as f64)
            };
            row_major_f64[base + c] = val;
            row_major_f32[base + c] = val as f32;
            let clean = if val.is_nan() { 0.0 } else { val };
            if c < 6 {
                let w = match c {
                    0 => 1.8,
                    1 => -1.3,
                    2 => 0.9,
                    3 => -0.6,
                    4 => 0.5,
                    _ => -0.4,
                };
                signal += w * clean;
                if c == 0 {
                    signal += 0.35 * clean * clean;
                }
            }
        }
        let noise = (rng.next_f64() - 0.5) * 0.5;
        let y = signal + noise;
        y_reg_f64[r] = y;
        y_reg_f32[r] = y as f32;
        y_pos_f32[r] = (y.abs() + 1.5) as f32;
        // 4 balanced classes driven by signal quartiles.
        let cls = if y < -1.2 {
            0.0_f32
        } else if y < 0.0 {
            1.0_f32
        } else if y < 1.2 {
            2.0_f32
        } else {
            3.0_f32
        };
        y_multiclass_f32[r] = cls;
        // Integer relevance grades 0..=4 for XeNdcg.
        let rel = ((y + 3.0).clamp(0.0, 4.99)).floor() as f32;
        y_rank_f32[r] = rel;
    }

    let group_sz = 16usize;
    let mut rank_groups = Vec::with_capacity(n_rows.div_ceil(group_sz));
    let mut rem = n_rows;
    while rem > 0 {
        let g = rem.min(group_sz);
        rank_groups.push(g as u32);
        rem -= g;
    }

    SyntheticDenseData {
        row_major_f32,
        row_major_f64,
        y_reg_f32,
        y_reg_f64,
        y_pos_f32,
        y_multiclass_f32,
        y_rank_f32,
        rank_groups,
    }
}

fn transpose_row_to_col_major<T: Copy + Default>(
    row_major: &[T],
    n_rows: usize,
    n_cols: usize,
    col_stride: usize,
) -> Vec<T> {
    let mut out = vec![T::default(); col_stride * n_cols];
    for r in 0..n_rows {
        let row_off = r * n_cols;
        for c in 0..n_cols {
            out[c * col_stride + r] = row_major[row_off + c];
        }
    }
    out
}

fn generate_sparse_csr_f32(
    n_rows: usize,
    n_cols: usize,
    density: f64,
    seed: u64,
) -> (Vec<usize>, Vec<u32>, Vec<f32>) {
    let mut rng = Xoshiro256PlusPlus::from_seed(seed);
    let mut indptr = Vec::with_capacity(n_rows + 1);
    let est_nnz = ((n_rows * n_cols) as f64 * density * 1.1) as usize + 64;
    let mut indices = Vec::with_capacity(est_nnz);
    let mut values = Vec::with_capacity(est_nnz);
    indptr.push(0);
    for _ in 0..n_rows {
        for c in 0..n_cols {
            let u = rng.next_f64();
            if u < density {
                indices.push(c as u32);
                let v = if u < density * 0.05 {
                    f32::NAN
                } else {
                    ((rng.next_f64() - 0.5) * 6.0) as f32
                };
                values.push(v);
            }
        }
        indptr.push(indices.len());
    }
    (indptr, indices, values)
}

// ============================================================================
// Suite 1: Data/Binning (`push_pass1` 1T & NT — Packed/Strided ColMajor, RowMajor, CSR)
// ============================================================================

fn run_binning_suite(
    scale: V02Scale,
    repeats: usize,
    seed: u64,
    pool_1t: &ThreadPool,
    pool_nt: &ThreadPool,
) -> arborsum::Result<V02BinningSummary> {
    let (n_rows, n_cols) = match scale {
        V02Scale::Smoke => (4_000, 32),
        V02Scale::Standard => (65_000, 64),
        V02Scale::Full => (260_000, 64),
    };
    let warmups = usize::from(scale != V02Scale::Smoke);

    let data = generate_dense_data(n_rows, n_cols, seed ^ 0xB1A1_0001);
    let col_stride = n_rows + V02_COL_STRIDE_PAD;
    let col_f32_packed = transpose_row_to_col_major(&data.row_major_f32, n_rows, n_cols, n_rows);
    let col_f32_strided =
        transpose_row_to_col_major(&data.row_major_f32, n_rows, n_cols, col_stride);
    let col_f64_packed = transpose_row_to_col_major(&data.row_major_f64, n_rows, n_cols, n_rows);
    let col_f64_strided =
        transpose_row_to_col_major(&data.row_major_f64, n_rows, n_cols, col_stride);
    let (csr_indptr, csr_indices, csr_values) =
        generate_sparse_csr_f32(n_rows, n_cols, 0.15, seed ^ 0xB1A1_0002);

    let rm_f32 = RowMajorView::try_new(&data.row_major_f32, n_rows, n_cols)?;
    let cm_f32_packed = ColMajorView::try_new(&col_f32_packed, n_rows, n_cols)?;
    let cm_f32_strided =
        ColMajorView::try_new_strided(&col_f32_strided, n_rows, n_cols, col_stride)?;
    let rm_f64 = RowMajorView::try_new(&data.row_major_f64, n_rows, n_cols)?;
    let cm_f64_packed = ColMajorView::try_new(&col_f64_packed, n_rows, n_cols)?;
    let cm_f64_strided =
        ColMajorView::try_new_strided(&col_f64_strided, n_rows, n_cols, col_stride)?;
    let csr_f32 = CsrView::try_new(n_rows, n_cols, &csr_indptr, &csr_indices, &csr_values)?;

    let feature_kinds = vec![FeatureKind::Numerical; n_cols];
    let binning_cfg = BinningConfig::default();
    let det_cfg = DeterminismConfig {
        seed,
        deterministic: true,
        ..DeterminismConfig::default()
    };

    let bench_view = |label: &str,
                      block: RowBlockView<'_>,
                      stride_opt: Option<usize>,
                      ref_counts: Option<(&[usize], &[usize])>|
     -> arborsum::Result<(V02BinningEntry, Vec<usize>, Vec<usize>)> {
        let mut last_missing_1t = Vec::new();
        let mut last_zero_1t = Vec::new();
        let time_1t_ms = time_median_ms(warmups, repeats, || {
            let mut b =
                StreamingRowBlockBuilder::try_new(feature_kinds.clone(), binning_cfg, det_cfg)?;
            b.push_pass1(block, pool_1t)?;
            last_missing_1t = b.global_missing_counts().to_vec();
            last_zero_1t = b.global_zero_counts().to_vec();
            black_box(b.sampled_rows());
            Ok(())
        })?;

        let mut last_missing_nt = Vec::new();
        let mut last_zero_nt = Vec::new();
        let time_nt_ms = time_median_ms(warmups, repeats, || {
            let mut b =
                StreamingRowBlockBuilder::try_new(feature_kinds.clone(), binning_cfg, det_cfg)?;
            b.push_pass1(block, pool_nt)?;
            last_missing_nt = b.global_missing_counts().to_vec();
            last_zero_nt = b.global_zero_counts().to_vec();
            black_box(b.sampled_rows());
            Ok(())
        })?;

        let mut counts_exact = last_missing_1t == last_missing_nt && last_zero_1t == last_zero_nt;
        if let Some((ref_m, ref_z)) = ref_counts {
            counts_exact = counts_exact
                && last_missing_1t.as_slice() == ref_m
                && last_zero_1t.as_slice() == ref_z;
        }
        let cells = (n_rows * n_cols) as f64;
        let entry = V02BinningEntry {
            view: label.to_string(),
            n_rows,
            n_cols,
            col_stride: stride_opt,
            time_1t_ms,
            time_nt_ms,
            mcells_per_sec_1t: safe_ratio(cells, time_1t_ms * 1_000.0),
            mcells_per_sec_nt: safe_ratio(cells, time_nt_ms * 1_000.0),
            scaling_speedup: safe_ratio(time_1t_ms, time_nt_ms),
            counts_exact,
        };
        Ok((entry, last_missing_1t, last_zero_1t))
    };

    let (e_rm_f32, ref_m_f32, ref_z_f32) =
        bench_view("row-major-f32", RowBlockView::from(rm_f32), None, None)?;
    let (e_cm_f32_packed, _, _) = bench_view(
        "col-major-f32-packed",
        RowBlockView::from(cm_f32_packed),
        Some(n_rows),
        Some((&ref_m_f32, &ref_z_f32)),
    )?;
    let (e_cm_f32_strided, _, _) = bench_view(
        "col-major-f32-strided",
        RowBlockView::from(cm_f32_strided),
        Some(col_stride),
        Some((&ref_m_f32, &ref_z_f32)),
    )?;
    let (e_rm_f64, ref_m_f64, ref_z_f64) =
        bench_view("row-major-f64", RowBlockView::from(rm_f64), None, None)?;
    let (e_cm_f64_packed, _, _) = bench_view(
        "col-major-f64-packed",
        RowBlockView::from(cm_f64_packed),
        Some(n_rows),
        Some((&ref_m_f64, &ref_z_f64)),
    )?;
    let (e_cm_f64_strided, _, _) = bench_view(
        "col-major-f64-strided",
        RowBlockView::from(cm_f64_strided),
        Some(col_stride),
        Some((&ref_m_f64, &ref_z_f64)),
    )?;
    let (e_csr_f32, _, _) =
        bench_view("csr-f32-15pct-nnz", RowBlockView::from(csr_f32), None, None)?;

    let col_f32_packed_vs_strided_1t_ratio =
        safe_ratio(e_cm_f32_packed.time_1t_ms, e_cm_f32_strided.time_1t_ms);
    let col_f64_packed_vs_strided_1t_ratio =
        safe_ratio(e_cm_f64_packed.time_1t_ms, e_cm_f64_strided.time_1t_ms);

    Ok(V02BinningSummary {
        entries: vec![
            e_rm_f32,
            e_cm_f32_packed,
            e_cm_f32_strided,
            e_rm_f64,
            e_cm_f64_packed,
            e_cm_f64_strided,
            e_csr_f32,
        ],
        col_f32_packed_vs_strided_1t_ratio,
        col_f64_packed_vs_strided_1t_ratio,
    })
}

// ============================================================================
// Suite 2: Core Kernels (Split Scan, *_f64 Hist, det_block, Leaf Predict, *_seq_into)
// ============================================================================

fn bench_split_scan_kernels(
    scale: V02Scale,
    repeats: usize,
    seed: u64,
    pool_1t: &ThreadPool,
    pool_nt: &ThreadPool,
) -> arborsum::Result<Vec<V02SplitScanEntry>> {
    let (n_features, inner_iters) = match scale {
        V02Scale::Smoke => (32, 8),
        V02Scale::Standard => (64, 128),
        V02Scale::Full => (64, 512),
    };
    let warmups = usize::from(scale != V02Scale::Smoke);
    let fast_backend = if is_avx2_available() {
        KernelBackend::Avx2
    } else {
        KernelBackend::Scalar
    };
    let fast_label = if is_avx2_available() {
        "avx2"
    } else {
        "scalar"
    };

    let mut entries = Vec::with_capacity(2);
    for &k_fin in &[64usize, 255usize] {
        let mut rng = Xoshiro256PlusPlus::from_seed(seed ^ (k_fin as u64) ^ 0x5CA1_0000);
        let mut hists: Vec<Vec<HistBin>> = Vec::with_capacity(n_features);
        let mut counts: Vec<Vec<u32>> = Vec::with_capacity(n_features);
        let mut parents: Vec<(HistBin, u32, f64)> = Vec::with_capacity(n_features);
        let reg_lambda = 1.0_f64;

        for _ in 0..n_features {
            let mut h = Vec::with_capacity(k_fin);
            let mut c = Vec::with_capacity(k_fin);
            let mut sum_g = 0.0_f64;
            let mut sum_h = 0.0_f64;
            let mut sum_c = 0u32;
            for b in 0..k_fin {
                let cnt = if b % 19 == 0 {
                    0u32
                } else {
                    1 + (rng.next_u64() % 40) as u32
                };
                let g = if cnt == 0 {
                    0.0
                } else {
                    (rng.next_f64() - 0.5) * (cnt as f64)
                };
                let hs = if cnt == 0 {
                    0.0
                } else {
                    (0.2 + rng.next_f64()) * (cnt as f64)
                };
                sum_g += g;
                sum_h += hs;
                sum_c = sum_c.saturating_add(cnt);
                h.push(HistBin {
                    sum_grad: g,
                    sum_hess: hs,
                });
                c.push(cnt);
            }
            let p_sum = HistBin {
                sum_grad: sum_g,
                sum_hess: sum_h,
            };
            let p_gain = (sum_g * sum_g) / (sum_h + reg_lambda);
            hists.push(h);
            counts.push(c);
            parents.push((p_sum, sum_c, p_gain));
        }

        // Verify 0-ULP Scalar vs Fast parity across all synthetic features.
        let mut zero_ulp_ok = true;
        for f in 0..n_features {
            let (p_sum, p_cnt, p_gain) = parents[f];
            let w_scalar = scan_unconstrained_numerical_split(
                &hists[f],
                &counts[f],
                k_fin,
                p_sum,
                p_cnt,
                p_gain,
                0.0,
                2,
                1.0,
                reg_lambda,
                KernelBackend::Scalar,
            )?;
            let w_fast = scan_unconstrained_numerical_split(
                &hists[f],
                &counts[f],
                k_fin,
                p_sum,
                p_cnt,
                p_gain,
                0.0,
                2,
                1.0,
                reg_lambda,
                fast_backend,
            )?;
            let eq = match (w_scalar, w_fast) {
                (None, None) => true,
                (Some(a), Some(b)) => {
                    a.threshold_bin == b.threshold_bin
                        && a.gain.to_bits() == b.gain.to_bits()
                        && a.left_sum.sum_grad.to_bits() == b.left_sum.sum_grad.to_bits()
                        && a.left_sum.sum_hess.to_bits() == b.left_sum.sum_hess.to_bits()
                        && a.left_count == b.left_count
                }
                _ => false,
            };
            if !eq {
                zero_ulp_ok = false;
            }
        }

        let mut scratch_1t = PerThreadScratch::try_new_with(pool_1t.num_threads(), |_| 0u64)?;
        let mut scratch_nt = PerThreadScratch::try_new_with(pool_nt.num_threads(), |_| 0u64)?;
        let run_scan_pass = |backend: KernelBackend,
                             pool: &ThreadPool,
                             scratch: &mut PerThreadScratch<u64>|
         -> arborsum::Result<u64> {
            for s in scratch.iter_mut() {
                *s = 0;
            }
            scratch.for_each_dynamic(pool, n_features, 1, |_tid, acc, range| {
                for _ in 0..inner_iters {
                    for f in range.clone() {
                        let (p_sum, p_cnt, p_gain) = parents[f];
                        if let Ok(Some(w)) = scan_unconstrained_numerical_split(
                            &hists[f], &counts[f], k_fin, p_sum, p_cnt, p_gain, 0.0, 2, 1.0,
                            reg_lambda, backend,
                        ) {
                            *acc = acc.wrapping_add(u64::from(w.threshold_bin) ^ w.gain.to_bits());
                        }
                    }
                }
            })?;
            Ok(scratch.iter().copied().fold(0u64, u64::wrapping_add))
        };

        let total_scans = (n_features * inner_iters) as f64;
        let scalar_1t_ms = time_median_ms(warmups, repeats, || {
            black_box(run_scan_pass(
                KernelBackend::Scalar,
                pool_1t,
                &mut scratch_1t,
            )?);
            Ok(())
        })?;
        let fast_1t_ms = time_median_ms(warmups, repeats, || {
            black_box(run_scan_pass(fast_backend, pool_1t, &mut scratch_1t)?);
            Ok(())
        })?;
        let fast_nt_ms = time_median_ms(warmups, repeats, || {
            black_box(run_scan_pass(fast_backend, pool_nt, &mut scratch_nt)?);
            Ok(())
        })?;

        let scalar_1t_ns = (scalar_1t_ms * 1_000_000.0) / total_scans;
        let fast_1t_ns = (fast_1t_ms * 1_000_000.0) / total_scans;
        let fast_nt_ns = (fast_nt_ms * 1_000_000.0) / total_scans;

        entries.push(V02SplitScanEntry {
            k_fin,
            n_features,
            inner_iters,
            scalar_1t_ns_per_feat: scalar_1t_ns,
            fast_1t_ns_per_feat: fast_1t_ns,
            fast_nt_ns_per_feat: fast_nt_ns,
            fast_backend: fast_label.to_string(),
            simd_speedup_1t: safe_ratio(scalar_1t_ns, fast_1t_ns),
            scaling_speedup: safe_ratio(fast_1t_ns, fast_nt_ns),
            zero_ulp_scalar_vs_fast: zero_ulp_ok,
        });
    }
    Ok(entries)
}

struct HistWorkerScratch {
    out_hist: Vec<HistBin>,
    out_counts: Vec<u32>,
    tmp_hist: Vec<HistBin>,
    tmp_counts: Vec<u32>,
    checksum: u64,
}

impl HistWorkerScratch {
    fn new(max_bins: usize) -> Self {
        Self {
            out_hist: vec![HistBin::default(); max_bins],
            out_counts: vec![0u32; max_bins],
            tmp_hist: vec![HistBin::default(); max_bins],
            tmp_counts: vec![0u32; max_bins],
            checksum: 0,
        }
    }
}

fn hist_slice_checksum(hist: &[HistBin], counts: &[u32]) -> u64 {
    let mut acc = 0u64;
    for (h, &c) in hist.iter().zip(counts.iter()) {
        acc = acc
            .rotate_left(7)
            .wrapping_add(h.sum_grad.to_bits() ^ h.sum_hess.to_bits() ^ u64::from(c));
    }
    acc
}

fn bench_hist_and_det_kernels(
    scale: V02Scale,
    repeats: usize,
    seed: u64,
    pool_1t: &ThreadPool,
    pool_nt: &ThreadPool,
) -> arborsum::Result<Vec<V02HistKernelEntry>> {
    let (n_rows, n_cols, inner_iters) = match scale {
        V02Scale::Smoke => (8_192, 8, 1usize),
        V02Scale::Standard => (65_536, 32, 16usize),
        V02Scale::Full => (262_144, 64, 16usize),
    };
    let warmups = usize::from(scale != V02Scale::Smoke);
    let backend = KernelBackend::Auto;

    let mut rng = Xoshiro256PlusPlus::from_seed(seed ^ 0x4157_0001);

    // Prepare gradients in both GradHess (f32) and GradHessF64 (f64) plus indexed permutation.
    let mut grads_f32 = Vec::with_capacity(n_rows);
    let mut grads_f64 = Vec::with_capacity(n_rows);
    for _ in 0..n_rows {
        let g = (rng.next_f64() - 0.5) * 2.0;
        let h = 0.25 + rng.next_f64();
        grads_f32.push(GradHess {
            grad: g as f32,
            hess: h as f32,
        });
        grads_f64.push(GradHessF64 { grad: g, hess: h });
    }

    // Half-leaf indexed subset (pseudo-shuffled ascending subset of 50% rows).
    let n_idx = n_rows / 2;
    let mut indices = Vec::with_capacity(n_idx);
    for i in 0..n_idx {
        indices.push((i * 2) as u32);
    }
    let ordered_f32: Vec<GradHess> = indices.iter().map(|&r| grads_f32[r as usize]).collect();
    let ordered_f64: Vec<GradHessF64> = indices.iter().map(|&r| grads_f64[r as usize]).collect();

    // Build `n_cols` DenseU8 columns, `n_cols` DenseU4 columns, and `n_cols` SparseU8 columns.
    let num_bins_u8: u16 = 255;
    let num_bins_u4: u16 = 15;
    let mut dense_u8_raw = Vec::with_capacity(n_cols);
    let mut dense_u8_cols = Vec::with_capacity(n_cols);
    let mut dense_u4_packed = Vec::with_capacity(n_cols);
    let mut sparse_cols = Vec::with_capacity(n_cols);

    for _ in 0..n_cols {
        let mut bins_u8 = AlignedVec::<u8, 64>::try_with_capacity(n_rows)?;
        let mut packed_u4 = vec![0u8; n_rows.div_ceil(2)];
        let mut sp_rows = AlignedVec::<u32, 64>::try_with_capacity(n_rows / 8 + 16)?;
        let mut sp_bins = AlignedVec::<u8, 64>::try_with_capacity(n_rows / 8 + 16)?;
        for r in 0..n_rows {
            let b8 = (rng.next_u64() % u64::from(num_bins_u8)) as u8;
            bins_u8.try_push(b8)?;
            let b4 = (b8 % (num_bins_u4 as u8)) & 0x0F;
            if r & 1 == 0 {
                packed_u4[r >> 1] |= b4;
            } else {
                packed_u4[r >> 1] |= b4 << 4;
            }
            if rng.next_u64().is_multiple_of(10) {
                sp_rows.try_push(r as u32)?;
                sp_bins.try_push(1 + (b8 % (num_bins_u8 as u8 - 1)))?;
            }
        }
        dense_u8_raw.push(bins_u8.as_slice().to_vec());
        dense_u8_cols.push(FeatureColumn::try_new_dense_u8(bins_u8, num_bins_u8)?);
        dense_u4_packed.push(packed_u4);
        sparse_cols.push(FeatureColumn::try_new_sparse_u8(
            n_rows,
            num_bins_u8,
            sp_rows,
            sp_bins,
            0,
        )?);
    }

    let meta_dense_u8 = FeatureColumnMeta {
        kind: FeatureKind::Numerical,
        num_bins: num_bins_u8,
        default_bin: 0,
        most_freq_bin: 0,
        missing_bin: None,
        has_missing: false,
        is_trivial: false,
        sparse_rate: 0.0,
    };

    // Precompute block totals for sparse and deterministic block kernels.
    let total_f32 = grads_f32.iter().fold(HistBin::default(), |mut acc, g| {
        acc.sum_grad += f64::from(g.grad);
        acc.sum_hess += f64::from(g.hess);
        acc
    });
    let total_f64 = grads_f64.iter().fold(HistBin::default(), |mut acc, g| {
        acc.sum_grad += g.grad;
        acc.sum_hess += g.hess;
        acc
    });
    let compute_block_totals_f32 = |gs: &[GradHess], b_row: usize| -> Vec<HistBin> {
        gs.chunks(b_row)
            .map(|ch| {
                ch.iter().fold(HistBin::default(), |mut acc, g| {
                    acc.sum_grad += f64::from(g.grad);
                    acc.sum_hess += f64::from(g.hess);
                    acc
                })
            })
            .collect()
    };
    let compute_block_totals_f64 = |gs: &[GradHessF64], b_row: usize| -> Vec<HistBin> {
        gs.chunks(b_row)
            .map(|ch| {
                ch.iter().fold(HistBin::default(), |mut acc, g| {
                    acc.sum_grad += g.grad;
                    acc.sum_hess += g.hess;
                    acc
                })
            })
            .collect()
    };
    let bt_contig_f32 = compute_block_totals_f32(&grads_f32, V02_DET_BLOCK_ROWS);
    let bt_contig_f64 = compute_block_totals_f64(&grads_f64, V02_DET_BLOCK_ROWS);
    let bt_idx_f32 = compute_block_totals_f32(&ordered_f32, V02_DET_BLOCK_ROWS);
    let bt_idx_f64 = compute_block_totals_f64(&ordered_f64, V02_DET_BLOCK_ROWS);

    // Verify 0-ULP equivalence: `det_multi_block_contiguous` == per-block `det_block` + `merge_histograms`.
    let verify_det_multi_parity = |use_f64: bool| -> arborsum::Result<bool> {
        let nb = usize::from(num_bins_u8);
        let mut h_multi = vec![HistBin::default(); nb];
        let mut c_multi = vec![0u32; nb];
        let mut tmp_h = vec![HistBin::default(); nb];
        let mut tmp_c = vec![0u32; nb];
        if use_f64 {
            build_column_histogram_det_multi_block_contiguous_f64(
                &dense_u8_cols[0],
                &meta_dense_u8,
                0..n_rows,
                &grads_f64,
                &bt_contig_f64,
                V02_DET_BLOCK_ROWS,
                &mut tmp_h,
                &mut tmp_c,
                &mut h_multi,
                &mut c_multi,
            )?;
        } else {
            build_column_histogram_det_multi_block_contiguous(
                &dense_u8_cols[0],
                &meta_dense_u8,
                0..n_rows,
                &grads_f32,
                &bt_contig_f32,
                V02_DET_BLOCK_ROWS,
                &mut tmp_h,
                &mut tmp_c,
                &mut h_multi,
                &mut c_multi,
            )?;
        }

        let mut h_ref = vec![HistBin::default(); nb];
        let mut c_ref = vec![0u32; nb];
        let mut blk_h = vec![HistBin::default(); nb];
        let mut blk_c = vec![0u32; nb];
        let n_blocks = n_rows.div_ceil(V02_DET_BLOCK_ROWS);
        for blk in 0..n_blocks {
            let start = blk * V02_DET_BLOCK_ROWS;
            let end = (start + V02_DET_BLOCK_ROWS).min(n_rows);
            if use_f64 {
                build_column_histogram_det_block_contiguous_f64(
                    &dense_u8_cols[0],
                    &meta_dense_u8,
                    start..end,
                    &grads_f64[start..end],
                    bt_contig_f64[blk],
                    &mut blk_h,
                    &mut blk_c,
                )?;
            } else {
                build_column_histogram_det_block_contiguous(
                    &dense_u8_cols[0],
                    &meta_dense_u8,
                    start..end,
                    &grads_f32[start..end],
                    bt_contig_f32[blk],
                    &mut blk_h,
                    &mut blk_c,
                )?;
            }
            merge_histograms(&mut h_ref, &mut c_ref, &blk_h, &blk_c, KernelBackend::Auto)?;
        }
        let ok = h_multi.iter().zip(h_ref.iter()).all(|(a, b)| {
            a.sum_grad.to_bits() == b.sum_grad.to_bits()
                && a.sum_hess.to_bits() == b.sum_hess.to_bits()
        }) && c_multi == c_ref;
        Ok(ok)
    };
    let det_f32_ok = verify_det_multi_parity(false)?;
    let det_f64_ok = verify_det_multi_parity(true)?;

    let mut entries = Vec::new();
    let max_bins = 256usize;
    let mut scratch_1t = PerThreadScratch::try_new_with(pool_1t.num_threads(), |_| {
        HistWorkerScratch::new(max_bins)
    })?;
    let mut scratch_nt = PerThreadScratch::try_new_with(pool_nt.num_threads(), |_| {
        HistWorkerScratch::new(max_bins)
    })?;

    macro_rules! bench_hist_case {
        ($name:expr, $prec:expr, $rows:expr, $extra_ok:expr, $f32_ref_ms:expr, $body:expr) => {{
            let run_once = |pool: &ThreadPool,
                            scratch: &mut PerThreadScratch<HistWorkerScratch>|
             -> arborsum::Result<u64> {
                for ws in scratch.iter_mut() {
                    ws.checksum = 0;
                }
                let err_flag = AtomicBool::new(false);
                for _ in 0..inner_iters {
                    scratch.for_each_dynamic(pool, n_cols, 1, |_tid, ws, range| {
                        for c in range {
                            let res: arborsum::Result<usize> = ($body)(c, ws);
                            match res {
                                Ok(nb) => {
                                    let h = hist_slice_checksum(
                                        &ws.out_hist[..nb],
                                        &ws.out_counts[..nb],
                                    );
                                    ws.checksum = ws.checksum.wrapping_add(h);
                                }
                                Err(_) => {
                                    err_flag.store(true, Ordering::Relaxed);
                                }
                            }
                        }
                    })?;
                }
                if err_flag.load(Ordering::Relaxed) {
                    return Err(ArborError::InvalidData {
                        context: "v02_bench::hist_kernel",
                        reason: format!("histogram kernel '{}' returned an error", $name),
                    });
                }
                let total_hash = scratch
                    .iter()
                    .map(|ws| ws.checksum)
                    .fold(0u64, u64::wrapping_add);
                Ok(total_hash)
            };

            let mut hash_1t = 0u64;
            let total_1t_ms = time_median_ms(warmups, repeats, || {
                hash_1t = run_once(pool_1t, &mut scratch_1t)?;
                black_box(hash_1t);
                Ok(())
            })?;
            let mut hash_nt = 0u64;
            let total_nt_ms = time_median_ms(warmups, repeats, || {
                hash_nt = run_once(pool_nt, &mut scratch_nt)?;
                black_box(hash_nt);
                Ok(())
            })?;
            let time_1t_ms = total_1t_ms / (inner_iters as f64);
            let time_nt_ms = total_nt_ms / (inner_iters as f64);

            let total_rows = ($rows * n_cols) as f64;
            let ratio_opt: Option<f64> = $f32_ref_ms.map(|base: f64| safe_ratio(time_1t_ms, base));
            entries.push(V02HistKernelEntry {
                kernel: $name.to_string(),
                precision: $prec.to_string(),
                n_rows: $rows,
                n_cols,
                time_1t_ms,
                time_nt_ms,
                mrows_per_sec_1t: safe_ratio(total_rows, time_1t_ms * 1_000.0),
                mrows_per_sec_nt: safe_ratio(total_rows, time_nt_ms * 1_000.0),
                scaling_speedup: safe_ratio(time_1t_ms, time_nt_ms),
                f64_vs_f32_1t_ratio: ratio_opt,
                parity_ok: $extra_ok && (hash_1t == hash_nt),
            });
            time_1t_ms
        }};
    }

    // 1. dense_u8_contiguous (f32 vs f64)
    let u8c_f32 = bench_hist_case!(
        "dense-u8-contiguous",
        "f32",
        n_rows,
        true,
        None::<f64>,
        |c: usize, ws: &mut HistWorkerScratch| {
            let nb = usize::from(num_bins_u8);
            build_histogram_dense_u8_contiguous(
                &dense_u8_raw[c],
                &grads_f32,
                num_bins_u8,
                &mut ws.out_hist[..nb],
                &mut ws.out_counts[..nb],
                backend,
            )?;
            Ok(nb)
        }
    );
    let _ = bench_hist_case!(
        "dense-u8-contiguous",
        "f64",
        n_rows,
        true,
        Some(u8c_f32),
        |c: usize, ws: &mut HistWorkerScratch| {
            let nb = usize::from(num_bins_u8);
            build_histogram_dense_u8_contiguous_f64(
                &dense_u8_raw[c],
                &grads_f64,
                num_bins_u8,
                &mut ws.out_hist[..nb],
                &mut ws.out_counts[..nb],
                backend,
            )?;
            Ok(nb)
        }
    );

    // 2. dense_u8_indexed (f32 vs f64)
    let u8i_f32 = bench_hist_case!(
        "dense-u8-indexed",
        "f32",
        n_idx,
        true,
        None::<f64>,
        |c: usize, ws: &mut HistWorkerScratch| {
            let nb = usize::from(num_bins_u8);
            build_histogram_dense_u8_indexed(
                &dense_u8_raw[c],
                &indices,
                &ordered_f32,
                num_bins_u8,
                &mut ws.out_hist[..nb],
                &mut ws.out_counts[..nb],
                backend,
            )?;
            Ok(nb)
        }
    );
    let _ = bench_hist_case!(
        "dense-u8-indexed",
        "f64",
        n_idx,
        true,
        Some(u8i_f32),
        |c: usize, ws: &mut HistWorkerScratch| {
            let nb = usize::from(num_bins_u8);
            build_histogram_dense_u8_indexed_f64(
                &dense_u8_raw[c],
                &indices,
                &ordered_f64,
                num_bins_u8,
                &mut ws.out_hist[..nb],
                &mut ws.out_counts[..nb],
                backend,
            )?;
            Ok(nb)
        }
    );

    // 3. dense_u4_contiguous (f32 vs f64)
    let u4c_f32 = bench_hist_case!(
        "dense-u4-contiguous",
        "f32",
        n_rows,
        true,
        None::<f64>,
        |c: usize, ws: &mut HistWorkerScratch| {
            let nb = usize::from(num_bins_u4);
            build_histogram_dense_u4_contiguous(
                &dense_u4_packed[c],
                n_rows,
                0..n_rows,
                &grads_f32,
                num_bins_u4,
                &mut ws.out_hist[..nb],
                &mut ws.out_counts[..nb],
                backend,
            )?;
            Ok(nb)
        }
    );
    let _ = bench_hist_case!(
        "dense-u4-contiguous",
        "f64",
        n_rows,
        true,
        Some(u4c_f32),
        |c: usize, ws: &mut HistWorkerScratch| {
            let nb = usize::from(num_bins_u4);
            build_histogram_dense_u4_contiguous_f64(
                &dense_u4_packed[c],
                n_rows,
                0..n_rows,
                &grads_f64,
                num_bins_u4,
                &mut ws.out_hist[..nb],
                &mut ws.out_counts[..nb],
                backend,
            )?;
            Ok(nb)
        }
    );

    // 4. sparse_contiguous (f32 vs f64)
    let spc_f32 = bench_hist_case!(
        "sparse-u8-contiguous",
        "f32",
        n_rows,
        true,
        None::<f64>,
        |c: usize, ws: &mut HistWorkerScratch| {
            let nb = usize::from(num_bins_u8);
            build_histogram_sparse_contiguous(
                &sparse_cols[c],
                num_bins_u8,
                0..n_rows,
                &grads_f32,
                total_f32,
                &mut ws.out_hist[..nb],
                &mut ws.out_counts[..nb],
            )?;
            Ok(nb)
        }
    );
    let _ = bench_hist_case!(
        "sparse-u8-contiguous",
        "f64",
        n_rows,
        true,
        Some(spc_f32),
        |c: usize, ws: &mut HistWorkerScratch| {
            let nb = usize::from(num_bins_u8);
            build_histogram_sparse_contiguous_f64(
                &sparse_cols[c],
                num_bins_u8,
                0..n_rows,
                &grads_f64,
                total_f64,
                &mut ws.out_hist[..nb],
                &mut ws.out_counts[..nb],
            )?;
            Ok(nb)
        }
    );

    // 5. det_block_contiguous (f32 vs f64)
    let db_f32 = bench_hist_case!(
        "det-block-contiguous",
        "f32",
        n_rows,
        true,
        None::<f64>,
        |c: usize, ws: &mut HistWorkerScratch| {
            let nb = usize::from(num_bins_u8);
            build_column_histogram_det_block_contiguous(
                &dense_u8_cols[c],
                &meta_dense_u8,
                0..n_rows,
                &grads_f32,
                total_f32,
                &mut ws.out_hist[..nb],
                &mut ws.out_counts[..nb],
            )?;
            Ok(nb)
        }
    );
    let _ = bench_hist_case!(
        "det-block-contiguous",
        "f64",
        n_rows,
        true,
        Some(db_f32),
        |c: usize, ws: &mut HistWorkerScratch| {
            let nb = usize::from(num_bins_u8);
            build_column_histogram_det_block_contiguous_f64(
                &dense_u8_cols[c],
                &meta_dense_u8,
                0..n_rows,
                &grads_f64,
                total_f64,
                &mut ws.out_hist[..nb],
                &mut ws.out_counts[..nb],
            )?;
            Ok(nb)
        }
    );

    // 6. det_multi_block_contiguous (f32 vs f64)
    let dmc_f32 = bench_hist_case!(
        "det-multi-block-contiguous",
        "f32",
        n_rows,
        det_f32_ok,
        None::<f64>,
        |c: usize, ws: &mut HistWorkerScratch| {
            let nb = usize::from(num_bins_u8);
            build_column_histogram_det_multi_block_contiguous(
                &dense_u8_cols[c],
                &meta_dense_u8,
                0..n_rows,
                &grads_f32,
                &bt_contig_f32,
                V02_DET_BLOCK_ROWS,
                &mut ws.tmp_hist[..nb],
                &mut ws.tmp_counts[..nb],
                &mut ws.out_hist[..nb],
                &mut ws.out_counts[..nb],
            )?;
            Ok(nb)
        }
    );
    let _ = bench_hist_case!(
        "det-multi-block-contiguous",
        "f64",
        n_rows,
        det_f64_ok,
        Some(dmc_f32),
        |c: usize, ws: &mut HistWorkerScratch| {
            let nb = usize::from(num_bins_u8);
            build_column_histogram_det_multi_block_contiguous_f64(
                &dense_u8_cols[c],
                &meta_dense_u8,
                0..n_rows,
                &grads_f64,
                &bt_contig_f64,
                V02_DET_BLOCK_ROWS,
                &mut ws.tmp_hist[..nb],
                &mut ws.tmp_counts[..nb],
                &mut ws.out_hist[..nb],
                &mut ws.out_counts[..nb],
            )?;
            Ok(nb)
        }
    );

    // 7. det_multi_block_indexed (f32 vs f64)
    let dmi_f32 = bench_hist_case!(
        "det-multi-block-indexed",
        "f32",
        n_idx,
        true,
        None::<f64>,
        |c: usize, ws: &mut HistWorkerScratch| {
            let nb = usize::from(num_bins_u8);
            build_column_histogram_det_multi_block_indexed(
                &dense_u8_cols[c],
                &meta_dense_u8,
                &indices,
                &ordered_f32,
                Some(true),
                &bt_idx_f32,
                V02_DET_BLOCK_ROWS,
                &mut ws.tmp_hist[..nb],
                &mut ws.tmp_counts[..nb],
                &mut ws.out_hist[..nb],
                &mut ws.out_counts[..nb],
            )?;
            Ok(nb)
        }
    );
    let _ = bench_hist_case!(
        "det-multi-block-indexed",
        "f64",
        n_idx,
        true,
        Some(dmi_f32),
        |c: usize, ws: &mut HistWorkerScratch| {
            let nb = usize::from(num_bins_u8);
            build_column_histogram_det_multi_block_indexed_f64(
                &dense_u8_cols[c],
                &meta_dense_u8,
                &indices,
                &ordered_f64,
                Some(true),
                &bt_idx_f64,
                V02_DET_BLOCK_ROWS,
                &mut ws.tmp_hist[..nb],
                &mut ws.tmp_counts[..nb],
                &mut ws.out_hist[..nb],
                &mut ws.out_counts[..nb],
            )?;
            Ok(nb)
        }
    );

    Ok(entries)
}

fn bench_leaf_predict_kernels(
    tree: &FlatTree,
    n_cols: usize,
    scale: V02Scale,
    repeats: usize,
    seed: u64,
) -> arborsum::Result<Vec<V02LeafPredictEntry>> {
    let n_rows = match scale {
        V02Scale::Smoke => 2_048,
        V02Scale::Standard => 32_768,
        V02Scale::Full => 131_072,
    };
    let warmups = usize::from(scale != V02Scale::Smoke);
    let data = generate_dense_data(n_rows, n_cols, seed ^ 0x1EAF_0001);
    let col_f32 = transpose_row_to_col_major(&data.row_major_f32, n_rows, n_cols, n_rows);
    let rm = RowMajorView::try_new(&data.row_major_f32, n_rows, n_cols)?;
    let cm = ColMajorView::try_new(&col_f32, n_rows, n_cols)?;

    let mut ref_leaves = vec![0u32; n_rows];
    let t_row_ms = time_median_ms(warmups, repeats, || {
        for (r, slot) in ref_leaves.iter_mut().enumerate() {
            let row = &data.row_major_f32[r * n_cols..(r + 1) * n_cols];
            *slot = tree.predict_leaf_f32(row)?;
        }
        black_box(&ref_leaves);
        Ok(())
    })?;

    let mut rm_leaves = vec![0u32; n_rows];
    let t_rm_ms = time_median_ms(warmups, repeats, || {
        tree.predict_leaf_block_seq_into(RowBlockView::from(rm), &mut rm_leaves)?;
        black_box(&rm_leaves);
        Ok(())
    })?;

    let mut cm_leaves = vec![0u32; n_rows];
    let t_cm_ms = time_median_ms(warmups, repeats, || {
        tree.predict_leaf_block_seq_into(RowBlockView::from(cm), &mut cm_leaves)?;
        black_box(&cm_leaves);
        Ok(())
    })?;

    let mut visit_leaves = vec![0u32; n_rows];
    let t_visit_ms = time_median_ms(warmups, repeats, || {
        tree.visit_leaf_block_seq(RowBlockView::from(rm), |row_idx, leaf_id| {
            visit_leaves[row_idx] = leaf_id;
        })?;
        black_box(&visit_leaves);
        Ok(())
    })?;

    let make = |method: &str, ms: f64, exact: bool| V02LeafPredictEntry {
        method: method.to_string(),
        n_rows,
        time_ms: ms,
        ns_per_row: (ms * 1_000_000.0) / (n_rows as f64),
        mrows_per_sec: safe_ratio(n_rows as f64, ms * 1_000.0),
        leaf_ids_exact: exact,
    };

    Ok(vec![
        make("predict-leaf-f32-row-loop", t_row_ms, true),
        make(
            "predict-leaf-block-seq-rm",
            t_rm_ms,
            rm_leaves == ref_leaves,
        ),
        make(
            "predict-leaf-block-seq-cm",
            t_cm_ms,
            cm_leaves == ref_leaves,
        ),
        make(
            "visit-leaf-block-seq-rm",
            t_visit_ms,
            visit_leaves == ref_leaves,
        ),
    ])
}

#[allow(clippy::too_many_arguments)]
fn bench_micro_batch_sweep<FSeq, FPar>(
    surface: &str,
    num_trees: usize,
    features_f32: &[f32],
    n_cols: usize,
    scale: V02Scale,
    repeats: usize,
    pool_1t: &ThreadPool,
    pool_nt: &ThreadPool,
    mut pred_seq: FSeq,
    mut pred_par: FPar,
) -> arborsum::Result<Vec<V02MicroBatchEntry>>
where
    FSeq: FnMut(RowMajorView<'_, f32>, &mut [f64]) -> arborsum::Result<()>,
    FPar: FnMut(RowMajorView<'_, f32>, &mut [f64], &ThreadPool) -> arborsum::Result<()>,
{
    let inner_iters = match scale {
        V02Scale::Smoke => 40usize,
        V02Scale::Standard => 400usize,
        V02Scale::Full => 1_200usize,
    };
    let warmups = usize::from(scale != V02Scale::Smoke);

    let mut entries = Vec::with_capacity(V02_MICRO_BATCH_SIZES.len());
    for &b in &V02_MICRO_BATCH_SIZES {
        let slice = &features_f32[..b * n_cols];
        let view = RowMajorView::try_new(slice, b, n_cols)?;
        let mut out_seq = vec![0.0_f64; b];
        let mut out_1t = vec![0.0_f64; b];
        let mut out_nt = vec![0.0_f64; b];

        let seq_ms = time_median_ms(warmups, repeats, || {
            for _ in 0..inner_iters {
                pred_seq(view, &mut out_seq)?;
                black_box(&mut out_seq);
            }
            Ok(())
        })?;
        let p1_ms = time_median_ms(warmups, repeats, || {
            for _ in 0..inner_iters {
                pred_par(view, &mut out_1t, pool_1t)?;
                black_box(&mut out_1t);
            }
            Ok(())
        })?;
        let pnt_ms = time_median_ms(warmups, repeats, || {
            for _ in 0..inner_iters {
                pred_par(view, &mut out_nt, pool_nt)?;
                black_box(&mut out_nt);
            }
            Ok(())
        })?;

        let exact = assert_f64_slice_bit_exact("v02_bench::micro_batch_1t", &out_seq, &out_1t)
            .is_ok()
            && assert_f64_slice_bit_exact("v02_bench::micro_batch_nt", &out_seq, &out_nt).is_ok();
        let seq_us = (seq_ms * 1_000.0) / (inner_iters as f64);
        let pool_1t_us = (p1_ms * 1_000.0) / (inner_iters as f64);
        let pool_nt_us = (pnt_ms * 1_000.0) / (inner_iters as f64);
        entries.push(V02MicroBatchEntry {
            surface: surface.to_string(),
            batch_size: b,
            num_trees,
            seq_us,
            pool_1t_us,
            pool_nt_us,
            seq_mrows_per_sec: safe_ratio(b as f64, seq_us),
            pool_nt_mrows_per_sec: safe_ratio(b as f64, pool_nt_us),
            seq_vs_nt_speedup: safe_ratio(pool_nt_us, seq_us),
            zero_ulp_exact: exact,
        });
    }
    Ok(entries)
}

fn bench_col_major_predict_kernels(
    ensemble: &TreeEnsemble,
    n_cols: usize,
    scale: V02Scale,
    repeats: usize,
    seed: u64,
    pool_1t: &ThreadPool,
    pool_nt: &ThreadPool,
) -> arborsum::Result<Vec<V02ColMajorPredictEntry>> {
    let n_rows = match scale {
        V02Scale::Smoke => 2_048,
        V02Scale::Standard => 32_768,
        V02Scale::Full => 131_072,
    };
    let warmups = usize::from(scale != V02Scale::Smoke);
    let data = generate_dense_data(n_rows, n_cols, seed ^ 0xC01A_0001);
    let col_stride = n_rows + V02_COL_STRIDE_PAD;
    let col_f32_packed = transpose_row_to_col_major(&data.row_major_f32, n_rows, n_cols, n_rows);
    let col_f32_strided =
        transpose_row_to_col_major(&data.row_major_f32, n_rows, n_cols, col_stride);
    let col_f64_packed = transpose_row_to_col_major(&data.row_major_f64, n_rows, n_cols, n_rows);
    let col_f64_strided =
        transpose_row_to_col_major(&data.row_major_f64, n_rows, n_cols, col_stride);

    let rm_f32 = RowMajorView::try_new(&data.row_major_f32, n_rows, n_cols)?;
    let cm_f32_packed = ColMajorView::try_new(&col_f32_packed, n_rows, n_cols)?;
    let cm_f32_strided =
        ColMajorView::try_new_strided(&col_f32_strided, n_rows, n_cols, col_stride)?;
    let rm_f64 = RowMajorView::try_new(&data.row_major_f64, n_rows, n_cols)?;
    let cm_f64_packed = ColMajorView::try_new(&col_f64_packed, n_rows, n_cols)?;
    let cm_f64_strided =
        ColMajorView::try_new_strided(&col_f64_strided, n_rows, n_cols, col_stride)?;

    let mut out_1t = vec![0.0_f64; n_rows];
    let mut out_nt = vec![0.0_f64; n_rows];

    let mut bench_one = |label: &str,
                         block: RowBlockView<'_>,
                         stride_opt: Option<usize>,
                         ref_out: Option<&[f64]>|
     -> arborsum::Result<(V02ColMajorPredictEntry, Vec<f64>)> {
        let time_1t_ms = time_median_ms(warmups, repeats, || {
            ensemble.predict_block_into(block, false, &mut out_1t, pool_1t)?;
            black_box(&out_1t);
            Ok(())
        })?;
        let time_nt_ms = time_median_ms(warmups, repeats, || {
            ensemble.predict_block_into(block, false, &mut out_nt, pool_nt)?;
            black_box(&out_nt);
            Ok(())
        })?;
        let mut exact =
            assert_f64_slice_bit_exact("v02_bench::col_major_predict_1t_nt", &out_1t, &out_nt)
                .is_ok();
        if let Some(reference) = ref_out {
            exact &=
                assert_f64_slice_bit_exact("v02_bench::col_major_predict_ref", &out_nt, reference)
                    .is_ok();
        }
        let entry = V02ColMajorPredictEntry {
            view: label.to_string(),
            n_rows,
            n_cols,
            num_trees: ensemble.num_trees(),
            col_stride: stride_opt,
            time_1t_ms,
            time_nt_ms,
            mrows_per_sec_1t: safe_ratio(n_rows as f64, time_1t_ms * 1_000.0),
            mrows_per_sec_nt: safe_ratio(n_rows as f64, time_nt_ms * 1_000.0),
            scaling_speedup: safe_ratio(time_1t_ms, time_nt_ms),
            zero_ulp_exact: exact,
        };
        Ok((entry, out_nt.clone()))
    };

    let (e_rm32, ref32) = bench_one("row-major-f32", RowBlockView::from(rm_f32), None, None)?;
    let (e_cm32p, _) = bench_one(
        "col-major-f32-packed",
        RowBlockView::from(cm_f32_packed),
        Some(n_rows),
        Some(&ref32),
    )?;
    let (e_cm32s, _) = bench_one(
        "col-major-f32-strided",
        RowBlockView::from(cm_f32_strided),
        Some(col_stride),
        Some(&ref32),
    )?;
    let (e_rm64, ref64) = bench_one("row-major-f64", RowBlockView::from(rm_f64), None, None)?;
    let (e_cm64p, _) = bench_one(
        "col-major-f64-packed",
        RowBlockView::from(cm_f64_packed),
        Some(n_rows),
        Some(&ref64),
    )?;
    let (e_cm64s, _) = bench_one(
        "col-major-f64-strided",
        RowBlockView::from(cm_f64_strided),
        Some(col_stride),
        Some(&ref64),
    )?;

    Ok(vec![e_rm32, e_cm32p, e_cm32s, e_rm64, e_cm64p, e_cm64s])
}

fn bench_math_kernels(
    scale: V02Scale,
    repeats: usize,
    seed: u64,
    pool_nt: &ThreadPool,
) -> arborsum::Result<Vec<V02MathKernelEntry>> {
    let (n_elems, inner_iters) = match scale {
        V02Scale::Smoke => (4_096usize, 2usize),
        V02Scale::Standard => (262_144usize, 4usize),
        V02Scale::Full => (1_048_576usize, 4usize),
    };
    let warmups = usize::from(scale != V02Scale::Smoke);
    let fast_backend_name = if is_avx512_available() {
        "avx512"
    } else if is_avx2_fma_available() {
        "avx2-fma"
    } else {
        "scalar"
    };

    let mut rng = Xoshiro256PlusPlus::from_seed(seed ^ 0x4D41_5448);
    let mut x_exp = vec![0.0_f64; n_elems];
    let mut x_ln = vec![0.0_f64; n_elems];
    let mut x_ln1p = vec![0.0_f64; n_elems];
    let mut x_sig = vec![0.0_f64; n_elems];
    for i in 0..n_elems {
        let u = rng.next_f64();
        x_exp[i] = (u - 0.5) * 40.0; // [-20, 20]
        x_ln[i] = (10.0_f64).powf((u - 0.5) * 20.0); // [1e-10, 1e10]
        x_ln1p[i] = if i % 4 == 0 {
            (u - 0.5) * 1e-6 // near-zero cancellation regime
        } else {
            u * 100.0 - 0.99
        };
        x_sig[i] = (u - 0.5) * 80.0; // [-40, 40]
    }
    // Inject exact adversarial boundary probes at the front of each buffer.
    if n_elems >= 8 {
        x_exp[0..6].copy_from_slice(&[-50.0, -1e-9, -0.0, 0.0, 1e-50, 50.0]);
        x_ln[0..6].copy_from_slice(&[1e-50, 1e-9, 1.0, 1e8, 1e13, 5e-315]);
        x_ln1p[0..6].copy_from_slice(&[-0.999_999, -1e-9, -0.0, 0.0, 1e-50, 1e13]);
        x_sig[0..6].copy_from_slice(&[-500.0, -40.0, -0.0, 0.0, 40.0, 500.0]);
    }

    let nt = pool_nt.num_threads();
    let shard_len = n_elems.div_ceil(nt);
    let mut entries = Vec::with_capacity(4);

    let mut bench_unary = |name: &str,
                           src: &[f64],
                           op: fn(&[f64], &mut [f64], MathBackend) -> arborsum::Result<()>|
     -> arborsum::Result<()> {
        let mut out_scalar = vec![0.0_f64; n_elems];
        let mut out_1t = vec![0.0_f64; n_elems];
        let mut out_shards = PerThreadScratch::try_new_with(nt, |tid| {
            let start = (tid * shard_len).min(n_elems);
            let end = (start + shard_len).min(n_elems);
            vec![0.0_f64; end - start]
        })?;

        let scalar_ms = time_median_ms(warmups, repeats, || {
            for _ in 0..inner_iters {
                op(src, &mut out_scalar, MathBackend::Scalar)?;
                black_box(&out_scalar);
            }
            Ok(())
        })? / (inner_iters as f64);

        let fast_1t_ms = time_median_ms(warmups, repeats, || {
            for _ in 0..inner_iters {
                op(src, &mut out_1t, MathBackend::Auto)?;
                black_box(&out_1t);
            }
            Ok(())
        })? / (inner_iters as f64);

        let fast_nt_ms = time_median_ms(warmups, repeats, || {
            for _ in 0..inner_iters {
                let err_flag = AtomicBool::new(false);
                out_shards.for_each_thread(pool_nt, |tid, dst_shard| {
                    let start = (tid * shard_len).min(n_elems);
                    let end = (start + shard_len).min(n_elems);
                    if start < end && op(&src[start..end], dst_shard, MathBackend::Auto).is_err() {
                        err_flag.store(true, Ordering::Relaxed);
                    }
                })?;
                if err_flag.load(Ordering::Relaxed) {
                    return Err(ArborError::InvalidData {
                        context: "v02_bench::math_kernels",
                        reason: format!("parallel {name} returned error"),
                    });
                }
                black_box(out_shards.iter().next());
            }
            Ok(())
        })? / (inner_iters as f64);

        let zero_sf =
            assert_f64_slice_bit_exact("v02_bench::math_sf", &out_scalar, &out_1t).is_ok();
        let mut zero_1nt = true;
        for (tid, shard) in out_shards.iter().enumerate() {
            let start = (tid * shard_len).min(n_elems);
            let end = (start + shard_len).min(n_elems);
            if assert_f64_slice_bit_exact("v02_bench::math_1nt", &out_1t[start..end], shard)
                .is_err()
            {
                zero_1nt = false;
                break;
            }
        }

        entries.push(V02MathKernelEntry {
            kernel: name.to_string(),
            n_elems,
            fast_backend: fast_backend_name.to_string(),
            scalar_1t_ms: scalar_ms,
            fast_1t_ms,
            fast_nt_ms,
            mvals_per_sec_1t: safe_ratio(n_elems as f64, fast_1t_ms * 1_000.0),
            mvals_per_sec_nt: safe_ratio(n_elems as f64, fast_nt_ms * 1_000.0),
            simd_speedup_1t: safe_ratio(scalar_ms, fast_1t_ms),
            scaling_speedup: safe_ratio(fast_1t_ms, fast_nt_ms),
            zero_ulp_scalar_vs_fast: zero_sf,
            zero_ulp_1t_vs_nt: zero_1nt,
        });
        Ok(())
    };

    bench_unary("exp_f64", &x_exp, exp_f64_into_with_backend)?;
    bench_unary("ln_f64", &x_ln, ln_f64_into_with_backend)?;
    bench_unary("ln_1p_f64", &x_ln1p, ln_1p_f64_into_with_backend)?;

    // 4th kernel: `sigmoid_pair_f64_into` (verifying both p & q 0-ULP + p + q == 1.0).
    {
        let mut p_s = vec![0.0_f64; n_elems];
        let mut q_s = vec![0.0_f64; n_elems];
        let mut p_1 = vec![0.0_f64; n_elems];
        let mut q_1 = vec![0.0_f64; n_elems];
        let mut pq_shards = PerThreadScratch::try_new_with(nt, |tid| {
            let start = (tid * shard_len).min(n_elems);
            let end = (start + shard_len).min(n_elems);
            (vec![0.0_f64; end - start], vec![0.0_f64; end - start])
        })?;

        let scalar_ms = time_median_ms(warmups, repeats, || {
            for _ in 0..inner_iters {
                sigmoid_pair_f64_into(&x_sig, &mut p_s, &mut q_s, MathBackend::Scalar)?;
                black_box((&p_s, &q_s));
            }
            Ok(())
        })? / (inner_iters as f64);

        let fast_1t_ms = time_median_ms(warmups, repeats, || {
            for _ in 0..inner_iters {
                sigmoid_pair_f64_into(&x_sig, &mut p_1, &mut q_1, MathBackend::Auto)?;
                black_box((&p_1, &q_1));
            }
            Ok(())
        })? / (inner_iters as f64);

        let fast_nt_ms = time_median_ms(warmups, repeats, || {
            for _ in 0..inner_iters {
                let err_flag = AtomicBool::new(false);
                pq_shards.for_each_thread(pool_nt, |tid, (p_sh, q_sh)| {
                    let start = (tid * shard_len).min(n_elems);
                    let end = (start + shard_len).min(n_elems);
                    if start < end
                        && sigmoid_pair_f64_into(&x_sig[start..end], p_sh, q_sh, MathBackend::Auto)
                            .is_err()
                    {
                        err_flag.store(true, Ordering::Relaxed);
                    }
                })?;
                if err_flag.load(Ordering::Relaxed) {
                    return Err(ArborError::InvalidData {
                        context: "v02_bench::math_kernels",
                        reason: "parallel sigmoid_pair_f64 returned error".to_string(),
                    });
                }
                black_box(pq_shards.iter().next());
            }
            Ok(())
        })? / (inner_iters as f64);

        let pq_unity = p_1
            .iter()
            .zip(q_1.iter())
            .all(|(&p, &q)| ((p + q) - 1.0).abs() <= 1e-15);
        let zero_sf = pq_unity
            && assert_f64_slice_bit_exact("v02_bench::sig_p_sf", &p_s, &p_1).is_ok()
            && assert_f64_slice_bit_exact("v02_bench::sig_q_sf", &q_s, &q_1).is_ok();
        let mut zero_1nt = true;
        for (tid, (p_sh, q_sh)) in pq_shards.iter().enumerate() {
            let start = (tid * shard_len).min(n_elems);
            let end = (start + shard_len).min(n_elems);
            if assert_f64_slice_bit_exact("v02_bench::sig_p_1nt", &p_1[start..end], p_sh).is_err()
                || assert_f64_slice_bit_exact("v02_bench::sig_q_1nt", &q_1[start..end], q_sh)
                    .is_err()
            {
                zero_1nt = false;
                break;
            }
        }

        entries.push(V02MathKernelEntry {
            kernel: "sigmoid_pair_f64".to_string(),
            n_elems,
            fast_backend: fast_backend_name.to_string(),
            scalar_1t_ms: scalar_ms,
            fast_1t_ms,
            fast_nt_ms,
            mvals_per_sec_1t: safe_ratio(n_elems as f64, fast_1t_ms * 1_000.0),
            mvals_per_sec_nt: safe_ratio(n_elems as f64, fast_nt_ms * 1_000.0),
            simd_speedup_1t: safe_ratio(scalar_ms, fast_1t_ms),
            scaling_speedup: safe_ratio(fast_1t_ms, fast_nt_ms),
            zero_ulp_scalar_vs_fast: zero_sf,
            zero_ulp_1t_vs_nt: zero_1nt,
        });
    }

    Ok(entries)
}

fn run_kernels_suite(
    scale: V02Scale,
    repeats: usize,
    seed: u64,
    pool_1t: &ThreadPool,
    pool_nt: &ThreadPool,
) -> arborsum::Result<V02KernelsReport> {
    let split_scan = bench_split_scan_kernels(scale, repeats, seed, pool_1t, pool_nt)?;
    let histograms = bench_hist_and_det_kernels(scale, repeats, seed, pool_1t, pool_nt)?;

    // Fit a realistic deterministic GBDT ensemble to benchmark leaf routing & TreeEnsemble micro-batches.
    let (fit_rows, n_cols, n_trees) = match scale {
        V02Scale::Smoke => (512, 16, 16u32),
        V02Scale::Standard => (4_096, 32, 64u32),
        V02Scale::Full => (8_192, 32, 64u32),
    };
    let fit_data = generate_dense_data(fit_rows, n_cols, seed ^ 0xE15E_0001);
    let fit_view = RowMajorView::try_new(&fit_data.row_major_f32, fit_rows, n_cols)?;
    let model = GbdtBooster::new(
        BoostingConfig::l2()
            .with_n_estimators(n_trees)
            .with_learning_rate(0.1)
            .with_leaf_wise(31, Some(6))
            .with_threads(pool_nt.num_threads())
            .with_seed(seed)
            .with_deterministic(true),
    )?
    .fit_row_major_f32(fit_view, &fit_data.y_reg_f32)?;

    let ensemble = model.ensemble();
    let first_tree =
        ensemble
            .flat_trees()
            .unwrap()
            .first()
            .ok_or_else(|| ArborError::InvalidData {
                context: "v02_bench::run_kernels_suite",
                reason: "fitted ensemble unexpectedly had 0 trees".to_string(),
            })?;
    let leaf_predict = bench_leaf_predict_kernels(first_tree, n_cols, scale, repeats, seed)?;

    let micro_batch = bench_micro_batch_sweep(
        "tree-ensemble",
        ensemble.num_trees(),
        &fit_data.row_major_f32,
        n_cols,
        scale,
        repeats,
        pool_1t,
        pool_nt,
        |v, out| ensemble.predict_row_major_f32_seq_into(v, false, out),
        |v, out, pool| ensemble.predict_row_major_f32_into(v, false, out, pool),
    )?;

    let col_major_predict =
        bench_col_major_predict_kernels(ensemble, n_cols, scale, repeats, seed, pool_1t, pool_nt)?;
    let math_kernels = bench_math_kernels(scale, repeats, seed, pool_nt)?;

    Ok(V02KernelsReport {
        split_scan,
        histograms,
        leaf_predict,
        micro_batch,
        col_major_predict,
        math_kernels,
    })
}

// ============================================================================
// Suite 3: GBDT (`Rf`, `Dart`, `Mape`, `MulticlassOva`, `XeNdcg`, `F64`, `*_seq_into`)
// ============================================================================

fn run_gbdt_suite(
    scale: V02Scale,
    repeats: usize,
    seed: u64,
    pool_1t: &ThreadPool,
    pool_nt: &ThreadPool,
) -> arborsum::Result<V02GbdtReport> {
    let (n_rows, n_cols, n_est, n_est_ova) = match scale {
        V02Scale::Smoke => (1_024, 16, 8u32, 4u32),
        V02Scale::Standard => (16_384, 32, 24u32, 12u32),
        V02Scale::Full => (65_536, 32, 40u32, 20u32),
    };
    let warmups = usize::from(scale != V02Scale::Smoke);
    let n_threads = pool_nt.num_threads();

    let data = generate_dense_data(n_rows, n_cols, seed ^ 0x6BD7_0001);
    let rm_f32 = RowMajorView::try_new(&data.row_major_f32, n_rows, n_cols)?;
    let rm_f64 = RowMajorView::try_new(&data.row_major_f64, n_rows, n_cols)?;
    let check_rows = n_rows.min(128);
    let check_view_f32 = RowMajorView::try_new(
        &data.row_major_f32[..check_rows * n_cols],
        check_rows,
        n_cols,
    )?;

    let mut training = Vec::with_capacity(7);

    let bench_gbdt_case = |case_id: &str,
                           detail: &str,
                           base_cfg: BoostingConfig,
                           use_f64: bool,
                           targets_f32: &[f32],
                           groups: Option<&[u32]>|
     -> arborsum::Result<(V02TrainEntry, GbdtModel)> {
        let cfg_1t = base_cfg.clone().with_threads(1).with_deterministic(true);
        let cfg_nt = base_cfg.with_threads(n_threads).with_deterministic(true);
        let booster_1t = GbdtBooster::new(cfg_1t)?;
        let booster_nt = GbdtBooster::new(cfg_nt)?;
        let opts = FitOptions {
            groups,
            ..FitOptions::default()
        };

        let mut model_1t: Option<GbdtModel> = None;
        let fit_1t_ms = time_median_ms(warmups, repeats, || {
            let m = if use_f64 {
                booster_1t.fit_row_major_f64_with_options(rm_f64, &data.y_reg_f64, opts)?
            } else {
                booster_1t.fit_row_major_f32_with_options(rm_f32, targets_f32, opts)?
            };
            black_box(m.num_trees());
            model_1t = Some(m);
            Ok(())
        })?;

        let mut model_nt: Option<GbdtModel> = None;
        let fit_nt_ms = time_median_ms(warmups, repeats, || {
            let m = if use_f64 {
                booster_nt.fit_row_major_f64_with_options(rm_f64, &data.y_reg_f64, opts)?
            } else {
                booster_nt.fit_row_major_f32_with_options(rm_f32, targets_f32, opts)?
            };
            black_box(m.num_trees());
            model_nt = Some(m);
            Ok(())
        })?;

        let m1 = model_1t.ok_or_else(|| ArborError::InvalidData {
            context: "v02_bench::gbdt",
            reason: "missing 1T model".to_string(),
        })?;
        let mnt = model_nt.ok_or_else(|| ArborError::InvalidData {
            context: "v02_bench::gbdt",
            reason: "missing NT model".to_string(),
        })?;
        let p1 = m1.predict_row_major_f32(check_view_f32)?;
        let pnt = mnt.predict_row_major_f32(check_view_f32)?;
        let zero_ulp = assert_f64_slice_bit_exact("v02_bench::gbdt", &p1, &pnt).is_ok();

        let entry = V02TrainEntry {
            case_id: case_id.to_string(),
            n_rows,
            n_cols,
            num_trees: mnt.num_trees(),
            fit_1t_ms,
            fit_nt_ms,
            scaling_speedup: safe_ratio(fit_1t_ms, fit_nt_ms),
            zero_ulp_1t_vs_nt: zero_ulp,
            detail: detail.to_string(),
        };
        Ok((entry, mnt))
    };

    // 1. Baseline L2 F32
    let (e_l2_f32, m_base) = bench_gbdt_case(
        "gbdt-l2-f32",
        "Gbdt, L2, GradHessPrecision::F32",
        BoostingConfig::l2()
            .with_n_estimators(n_est)
            .with_learning_rate(0.1)
            .with_leaf_wise(31, Some(6))
            .with_seed(seed),
        false,
        &data.y_reg_f32,
        None,
    )?;
    training.push(e_l2_f32);

    // 2. L2 F64 (`GradHessPrecision::F64` + `f64` targets)
    let (e_l2_f64, _) = bench_gbdt_case(
        "gbdt-l2-f64",
        "Gbdt, L2, GradHessPrecision::F64, f64 targets",
        BoostingConfig::l2()
            .with_n_estimators(n_est)
            .with_learning_rate(0.1)
            .with_leaf_wise(31, Some(6))
            .with_grad_hess_precision(GradHessPrecision::F64)
            .with_seed(seed),
        true,
        &data.y_reg_f32,
        None,
    )?;
    training.push(e_l2_f64);

    // 3. BoostingType::Rf
    let (e_rf, _) = bench_gbdt_case(
        "gbdt-rf-l2",
        "BoostingType::Rf, sub=0.8, col=0.8",
        BoostingConfig::l2()
            .with_rf()
            .with_n_estimators(n_est)
            .with_learning_rate(1.0)
            .with_subsample(0.8)
            .with_colsample_bytree(0.8)
            .with_leaf_wise(31, Some(6))
            .with_seed(seed),
        false,
        &data.y_reg_f32,
        None,
    )?;
    training.push(e_rf);

    // 4. BoostingType::Dart
    let (e_dart, _) = bench_gbdt_case(
        "gbdt-dart-l2",
        "BoostingType::Dart(default)",
        BoostingConfig::l2()
            .with_dart(DartConfig::default())
            .with_n_estimators(n_est)
            .with_learning_rate(0.1)
            .with_leaf_wise(31, Some(6))
            .with_seed(seed),
        false,
        &data.y_reg_f32,
        None,
    )?;
    training.push(e_dart);

    // 5. ObjectiveSpec::Mape
    let (e_mape, _) = bench_gbdt_case(
        "gbdt-mape",
        "ObjectiveSpec::Mape",
        BoostingConfig::mape()
            .with_n_estimators(n_est)
            .with_learning_rate(0.1)
            .with_leaf_wise(31, Some(6))
            .with_seed(seed),
        false,
        &data.y_pos_f32,
        None,
    )?;
    training.push(e_mape);

    // 6. ObjectiveSpec::MulticlassOva (K = 4)
    let (e_ova, _) = bench_gbdt_case(
        "gbdt-multiclass-ova-k4",
        "ObjectiveSpec::MulticlassOva(K=4)",
        BoostingConfig::multiclass_ova(4)
            .with_n_estimators(n_est_ova)
            .with_learning_rate(0.1)
            .with_leaf_wise(31, Some(6))
            .with_seed(seed),
        false,
        &data.y_multiclass_f32,
        None,
    )?;
    training.push(e_ova);

    // 7. ObjectiveSpec::XeNdcg
    let (e_xendcg, _) = bench_gbdt_case(
        "gbdt-xendcg",
        "ObjectiveSpec::XeNdcg(@10, group=16)",
        BoostingConfig::xendcg_at(10)
            .with_n_estimators(n_est)
            .with_learning_rate(0.1)
            .with_leaf_wise(31, Some(6))
            .with_seed(seed),
        false,
        &data.y_rank_f32,
        Some(&data.rank_groups),
    )?;
    training.push(e_xendcg);

    // Micro-batch `GbdtModel::*_seq_into` sweep on baseline model.
    let micro_batch = bench_micro_batch_sweep(
        "gbdt-model",
        m_base.num_trees(),
        &data.row_major_f32,
        n_cols,
        scale,
        repeats,
        pool_1t,
        pool_nt,
        |v, out| m_base.predict_row_major_f32_seq_into(v, false, out),
        |v, out, pool| m_base.predict_row_major_f32_into(v, out, pool),
    )?;

    let (v03_training, v03_predict) = bench_gbdt_v03_suite(scale, repeats, seed, warmups, pool_nt)?;

    Ok(V02GbdtReport {
        training,
        micro_batch,
        v03_training,
        v03_predict,
    })
}

fn bench_gbdt_v03_suite(
    scale: V02Scale,
    repeats: usize,
    seed: u64,
    warmups: usize,
    pool_nt: &ThreadPool,
) -> arborsum::Result<(Vec<V02TrainEntry>, Vec<V02ObliviousPredictEntry>)> {
    let n_threads = pool_nt.num_threads();
    let (n_rows, n_cols, n_est, n_est_mc, n_eval) = match scale {
        V02Scale::Smoke => (1_200usize, 12usize, 10u32, 6u32, 2_000usize),
        V02Scale::Standard => (12_000usize, 20usize, 30u32, 16u32, 40_000usize),
        V02Scale::Full => (24_000usize, 32usize, 50u32, 24u32, 80_000usize),
    };

    let data = generate_dense_data(n_rows, n_cols, seed ^ 0x0300_1111);
    let eval_data = generate_dense_data(n_eval, n_cols, seed ^ 0x0300_2222);
    let rm_tr = RowMajorView::try_new(&data.row_major_f32, n_rows, n_cols)?;
    let rm_ev = RowMajorView::try_new(&eval_data.row_major_f32, n_eval, n_cols)?;
    let cm_ev_buf = transpose_row_to_col_major(&eval_data.row_major_f32, n_eval, n_cols, n_eval);
    let cm_ev = ColMajorView::try_new(&cm_ev_buf, n_eval, n_cols)?;

    // Build 7-class targets and 3-target MultiRMSE matrix deterministically from `data`.
    let mut y_mc7 = vec![0.0_f32; n_rows];
    let mut y_multi3 = vec![0.0_f32; n_rows * 3];
    for r in 0..n_rows {
        let y = f64::from(data.y_reg_f32[r]);
        let cls = (((y + 4.5) / 9.0).clamp(0.0, 0.9999) * 7.0).floor() as u32;
        y_mc7[r] = cls as f32;
        let x0_raw = f64::from(data.row_major_f32[r * n_cols]);
        let x1_raw = f64::from(data.row_major_f32[r * n_cols + 1]);
        let x0 = if x0_raw.is_finite() { x0_raw } else { 0.0 };
        let x1 = if x1_raw.is_finite() { x1_raw } else { 0.0 };
        y_multi3[r * 3] = y as f32;
        y_multi3[r * 3 + 1] = (0.7 * y - 0.6 * x0) as f32;
        y_multi3[r * 3 + 2] = (-0.5 * y + 0.8 * x1) as f32;
    }

    let mut v03_training = Vec::with_capacity(9);
    let mut v03_predict = Vec::with_capacity(14);

    // Helper closure to benchmark 1T & NT training with 0-ULP 1T == NT verification.
    let mut bench_train_case = |case_id: &str,
                                cfg: BoostingConfig,
                                y_tr: &[f32],
                                detail: &str|
     -> arborsum::Result<GbdtModel> {
        let cfg1 = cfg.clone().with_threads(1);
        let cfgnt = cfg.with_threads(n_threads);
        let b1 = GbdtBooster::new(cfg1)?;
        let bnt = GbdtBooster::new(cfgnt)?;

        let mut m1_opt = None;
        let t1 = time_median_ms(warmups, repeats, || {
            let m = b1.fit_row_major_f32(rm_tr, y_tr)?;
            black_box(m.num_trees());
            m1_opt = Some(m);
            Ok(())
        })?;
        let mut mnt_opt = None;
        let tnt = time_median_ms(warmups, repeats, || {
            let m = bnt.fit_row_major_f32(rm_tr, y_tr)?;
            black_box(m.num_trees());
            mnt_opt = Some(m);
            Ok(())
        })?;
        let m1 = m1_opt.ok_or_else(|| ArborError::InvalidData {
            context: "v02_bench::gbdt_v03",
            reason: format!("missing 1T model for {case_id}"),
        })?;
        let mnt = mnt_opt.ok_or_else(|| ArborError::InvalidData {
            context: "v02_bench::gbdt_v03",
            reason: format!("missing NT model for {case_id}"),
        })?;
        let p1 = m1.predict_raw_row_major_f32(rm_tr)?;
        let pnt = mnt.predict_raw_row_major_f32(rm_tr)?;
        let zero_ulp = assert_f64_slice_bit_exact("v02_bench::gbdt_v03", &p1, &pnt).is_ok();
        v03_training.push(V02TrainEntry {
            case_id: case_id.to_string(),
            n_rows,
            n_cols,
            num_trees: mnt.num_trees(),
            fit_1t_ms: t1,
            fit_nt_ms: tnt,
            scaling_speedup: safe_ratio(t1, tnt),
            zero_ulp_1t_vs_nt: zero_ulp,
            detail: detail.to_string(),
        });
        Ok(mnt)
    };

    // 1. Oblivious D=6 & D=8 scalar L2
    let ob_d6 = bench_train_case(
        "oblivious-d6-l2",
        BoostingConfig::l2()
            .with_oblivious(6)
            .with_n_estimators(n_est)
            .with_learning_rate(0.1)
            .with_min_child_samples(10)
            .with_deterministic(true)
            .with_seed(seed ^ 0x0301),
        &data.y_reg_f32,
        "Oblivious(6), L2",
    )?;
    let ob_d8 = bench_train_case(
        "oblivious-d8-l2",
        BoostingConfig::l2()
            .with_oblivious(8)
            .with_n_estimators(n_est)
            .with_learning_rate(0.1)
            .with_min_child_samples(10)
            .with_deterministic(true)
            .with_seed(seed ^ 0x0302),
        &data.y_reg_f32,
        "Oblivious(8), L2",
    )?;

    // 2. Oblivious D=6 VectorLeaf (K=7) & FlatTree LeafWise VectorLeaf (K=7)
    let ob_vl_mc7 = bench_train_case(
        "oblivious-d6-vl-mc7",
        BoostingConfig::multiclass(7)
            .with_oblivious(6)
            .with_multi_output_strategy(MultiOutputStrategy::VectorLeaf)
            .with_n_estimators(n_est_mc)
            .with_learning_rate(0.1)
            .with_min_child_samples(10)
            .with_deterministic(true)
            .with_seed(seed ^ 0x0303),
        &y_mc7,
        "Oblivious(6), VectorLeaf, K=7",
    )?;
    let flat_vl_mc7 = bench_train_case(
        "flattree-vl-mc7",
        BoostingConfig::multiclass(7)
            .with_leaf_wise(31, Some(6))
            .with_multi_output_strategy(MultiOutputStrategy::VectorLeaf)
            .with_n_estimators(n_est_mc)
            .with_learning_rate(0.1)
            .with_min_child_samples(10)
            .with_deterministic(true)
            .with_seed(seed ^ 0x0304),
        &y_mc7,
        "LeafWise(31,d=6), VectorLeaf, K=7",
    )?;

    // 3. New v0.3 Objectives: Gamma, MultiRMSE, MultiQuantile, NormalNLL
    let _gamma_m = bench_train_case(
        "gamma",
        BoostingConfig::gamma()
            .with_leaf_wise(31, Some(6))
            .with_n_estimators(n_est)
            .with_learning_rate(0.1)
            .with_min_child_samples(10)
            .with_deterministic(true)
            .with_seed(seed ^ 0x0305),
        &data.y_pos_f32,
        "ObjectiveSpec::Gamma",
    )?;
    let _mrmse_m = bench_train_case(
        "multi-rmse-k3",
        BoostingConfig::multi_rmse(3)
            .with_leaf_wise(31, Some(6))
            .with_multi_output_strategy(MultiOutputStrategy::VectorLeaf)
            .with_n_estimators(n_est_mc)
            .with_learning_rate(0.1)
            .with_min_child_samples(10)
            .with_deterministic(true)
            .with_seed(seed ^ 0x0306),
        &y_multi3,
        "MultiRMSE(K=3), VectorLeaf",
    )?;
    let _mq_m = bench_train_case(
        "multi-quantile-k3",
        BoostingConfig::multi_quantile(vec![0.1, 0.5, 0.9])
            .with_leaf_wise(31, Some(6))
            .with_multi_output_strategy(MultiOutputStrategy::VectorLeaf)
            .with_n_estimators(n_est_mc)
            .with_learning_rate(0.1)
            .with_min_child_samples(10)
            .with_deterministic(true)
            .with_seed(seed ^ 0x0307),
        &data.y_reg_f32,
        "MultiQuantile([0.1,0.5,0.9]), VectorLeaf",
    )?;
    let _nnll_m = bench_train_case(
        "normal-nll",
        BoostingConfig::normal_nll()
            .with_leaf_wise(31, Some(6))
            .with_multi_output_strategy(MultiOutputStrategy::VectorLeaf)
            .with_n_estimators(n_est)
            .with_learning_rate(0.1)
            .with_min_child_samples(10)
            .with_deterministic(true)
            .with_seed(seed ^ 0x0308),
        &data.y_reg_f32,
        "NormalNLL([mu,log_sigma]), VectorLeaf",
    )?;

    // 4. fit_continue + FitOptions::with_train_rows (half + half == full 0-ULP check)
    {
        let kinds = vec![FeatureKind::Numerical; n_cols];
        let (qds, mappers) = arborsum::QuantizedDataset::from_block(
            RowBlockView::from(rm_tr),
            &kinds,
            &BinningConfig::default(),
            &DeterminismConfig::default(),
            pool_nt,
        )?;
        let sub_n = (n_rows * 4) / 5;
        let train_rows: Vec<u32> = (0..sub_n as u32).collect();
        let half = (n_est / 2).max(2);
        let cont_cfg = BoostingConfig::l2()
            .with_leaf_wise(31, Some(6))
            .with_n_estimators(half)
            .with_learning_rate(0.1)
            .with_min_child_samples(10)
            .with_deterministic(true)
            .with_seed(seed ^ 0x0309);
        let b1 = GbdtBooster::new(cont_cfg.clone().with_threads(1))?;
        let bnt = GbdtBooster::new(cont_cfg.with_threads(n_threads))?;
        let opts = FitOptions::new().with_train_rows(&train_rows);
        let base_m =
            bnt.fit_quantized_with_options(&qds, &mappers, &data.y_reg_f32[..sub_n], opts)?;

        let mut c1_opt = None;
        let t1 = time_median_ms(warmups, repeats, || {
            let m = b1.fit_continue_with_options(
                &base_m,
                &qds,
                &mappers,
                &data.y_reg_f32[..sub_n],
                half,
                opts,
            )?;
            black_box(m.num_trees());
            c1_opt = Some(m);
            Ok(())
        })?;
        let mut cnt_opt = None;
        let tnt = time_median_ms(warmups, repeats, || {
            let m = bnt.fit_continue_with_options(
                &base_m,
                &qds,
                &mappers,
                &data.y_reg_f32[..sub_n],
                half,
                opts,
            )?;
            black_box(m.num_trees());
            cnt_opt = Some(m);
            Ok(())
        })?;
        let c1 = c1_opt.ok_or_else(|| ArborError::InvalidData {
            context: "v02_bench::fit_continue",
            reason: "missing 1T continued model".to_string(),
        })?;
        let cnt = cnt_opt.ok_or_else(|| ArborError::InvalidData {
            context: "v02_bench::fit_continue",
            reason: "missing NT continued model".to_string(),
        })?;
        let full_one_shot = GbdtBooster::new(
            BoostingConfig::l2()
                .with_leaf_wise(31, Some(6))
                .with_n_estimators(half * 2)
                .with_learning_rate(0.1)
                .with_min_child_samples(10)
                .with_deterministic(true)
                .with_seed(seed ^ 0x0309)
                .with_threads(n_threads),
        )?
        .fit_quantized_with_options(&qds, &mappers, &data.y_reg_f32[..sub_n], opts)?;
        let zero_ulp =
            c1.ensemble() == cnt.ensemble() && cnt.ensemble() == full_one_shot.ensemble();
        v03_training.push(V02TrainEntry {
            case_id: "fit-continue-and-subset".to_string(),
            n_rows: sub_n,
            n_cols,
            num_trees: cnt.num_trees(),
            fit_1t_ms: t1,
            fit_nt_ms: tnt,
            scaling_speedup: safe_ratio(t1, tnt),
            zero_ulp_1t_vs_nt: zero_ulp,
            detail: format!("with_train_rows({sub_n}) + fit_continue(+{half}) == one-shot"),
        });
    }

    // 5. Inference comparisons: FlatTree vs Oblivious (D=6, D=8, mc-7 VectorLeaf) on RowMajor & ColMajor
    let flat_d6 = GbdtBooster::new(
        BoostingConfig::l2()
            .with_leaf_wise(64, Some(6))
            .with_n_estimators(n_est)
            .with_learning_rate(0.1)
            .with_min_child_samples(10)
            .with_deterministic(true)
            .with_seed(seed ^ 0x0301)
            .with_threads(n_threads),
    )?
    .fit_row_major_f32(rm_tr, &data.y_reg_f32)?;

    let flat_d8 = GbdtBooster::new(
        BoostingConfig::l2()
            .with_leaf_wise(255, Some(8))
            .with_n_estimators(n_est)
            .with_learning_rate(0.1)
            .with_min_child_samples(10)
            .with_deterministic(true)
            .with_seed(seed ^ 0x0302)
            .with_threads(n_threads),
    )?
    .fit_row_major_f32(rm_tr, &data.y_reg_f32)?;

    let flat_sep_mc7 = GbdtBooster::new(
        BoostingConfig::multiclass(7)
            .with_leaf_wise(64, Some(6))
            .with_n_estimators(n_est_mc)
            .with_learning_rate(0.1)
            .with_min_child_samples(10)
            .with_deterministic(true)
            .with_seed(seed ^ 0x0303)
            .with_threads(n_threads),
    )?
    .fit_row_major_f32(rm_tr, &y_mc7)?;

    let mut bench_predict_pair = |case_id: &str,
                                  model: &GbdtModel,
                                  flat_ref_rm: Option<(f64, f64)>,
                                  flat_ref_cm: Option<(f64, f64)>|
     -> arborsum::Result<((f64, f64), (f64, f64))> {
        let ens = model.ensemble();
        let k_out = ens.num_outputs();
        let mut rm_seq = vec![0.0_f64; n_eval * k_out];
        let mut rm_par = vec![0.0_f64; n_eval * k_out];
        let rm_1t = time_median_ms(warmups, repeats, || {
            ens.predict_block_seq_into(RowBlockView::from(rm_ev), true, &mut rm_seq)?;
            black_box(&rm_seq);
            Ok(())
        })?;
        let rm_nt = time_median_ms(warmups, repeats, || {
            ens.predict_block_into(RowBlockView::from(rm_ev), true, &mut rm_par, pool_nt)?;
            black_box(&rm_par);
            Ok(())
        })?;
        let rm_ok = assert_f64_slice_bit_exact("v02_bench::v03_pred_rm", &rm_seq, &rm_par).is_ok();
        v03_predict.push(V02ObliviousPredictEntry {
            case_id: case_id.to_string(),
            view: "row-major-f32".to_string(),
            n_rows: n_eval,
            n_cols,
            num_trees: ens.num_trees(),
            num_outputs: k_out,
            time_1t_ms: rm_1t,
            time_nt_ms: rm_nt,
            mrows_per_sec_1t: safe_ratio(n_eval as f64, rm_1t * 1_000.0),
            mrows_per_sec_nt: safe_ratio(n_eval as f64, rm_nt * 1_000.0),
            scaling_speedup: safe_ratio(rm_1t, rm_nt),
            speedup_vs_flat_1t: flat_ref_rm.map(|(f1, _)| safe_ratio(f1, rm_1t)),
            speedup_vs_flat_nt: flat_ref_rm.map(|(_, fn_)| safe_ratio(fn_, rm_nt)),
            zero_ulp_exact: rm_ok,
        });

        let mut cm_seq = vec![0.0_f64; n_eval * k_out];
        let mut cm_par = vec![0.0_f64; n_eval * k_out];
        let cm_1t = time_median_ms(warmups, repeats, || {
            ens.predict_block_seq_into(RowBlockView::from(cm_ev), true, &mut cm_seq)?;
            black_box(&cm_seq);
            Ok(())
        })?;
        let cm_nt = time_median_ms(warmups, repeats, || {
            ens.predict_block_into(RowBlockView::from(cm_ev), true, &mut cm_par, pool_nt)?;
            black_box(&cm_par);
            Ok(())
        })?;
        let cm_ok = assert_f64_slice_bit_exact("v02_bench::v03_pred_cm", &cm_seq, &cm_par).is_ok()
            && assert_f64_slice_bit_exact("v02_bench::v03_pred_cm_rm", &rm_seq, &cm_seq).is_ok();
        v03_predict.push(V02ObliviousPredictEntry {
            case_id: case_id.to_string(),
            view: "col-major-f32-packed".to_string(),
            n_rows: n_eval,
            n_cols,
            num_trees: ens.num_trees(),
            num_outputs: k_out,
            time_1t_ms: cm_1t,
            time_nt_ms: cm_nt,
            mrows_per_sec_1t: safe_ratio(n_eval as f64, cm_1t * 1_000.0),
            mrows_per_sec_nt: safe_ratio(n_eval as f64, cm_nt * 1_000.0),
            scaling_speedup: safe_ratio(cm_1t, cm_nt),
            speedup_vs_flat_1t: flat_ref_cm.map(|(f1, _)| safe_ratio(f1, cm_1t)),
            speedup_vs_flat_nt: flat_ref_cm.map(|(_, fn_)| safe_ratio(fn_, cm_nt)),
            zero_ulp_exact: cm_ok,
        });

        Ok(((rm_1t, rm_nt), (cm_1t, cm_nt)))
    };

    let (fd6_rm, fd6_cm) = bench_predict_pair("flat-d6-l2", &flat_d6, None, None)?;
    let _ = bench_predict_pair("oblivious-d6-l2", &ob_d6, Some(fd6_rm), Some(fd6_cm))?;

    let (fd8_rm, fd8_cm) = bench_predict_pair("flat-d8-l2", &flat_d8, None, None)?;
    let _ = bench_predict_pair("oblivious-d8-l2", &ob_d8, Some(fd8_rm), Some(fd8_cm))?;

    let (fmc7_rm, fmc7_cm) = bench_predict_pair("flat-sep-mc7", &flat_sep_mc7, None, None)?;
    let _ = bench_predict_pair("oblivious-vl-mc7", &ob_vl_mc7, Some(fmc7_rm), Some(fmc7_cm))?;
    let _ = bench_predict_pair(
        "flattree-vl-mc7",
        &flat_vl_mc7,
        Some(fmc7_rm),
        Some(fmc7_cm),
    )?;

    // 6. predict_leaf_matrix_into & predict_block_with_range_into (1T seq vs NT pool)
    {
        let n_t = ob_d6.num_trees();
        let mut lm_seq = vec![0u32; n_eval * n_t];
        let mut lm_par = vec![0u32; n_eval * n_t];
        let lm_1t = time_median_ms(warmups, repeats, || {
            ob_d6.predict_leaf_matrix_seq_into(RowBlockView::from(rm_ev), &mut lm_seq)?;
            black_box(&lm_seq);
            Ok(())
        })?;
        let lm_nt = time_median_ms(warmups, repeats, || {
            ob_d6.predict_leaf_matrix_into(RowBlockView::from(rm_ev), &mut lm_par, pool_nt)?;
            black_box(&lm_par);
            Ok(())
        })?;
        v03_predict.push(V02ObliviousPredictEntry {
            case_id: "predict-leaf-matrix-into".to_string(),
            view: "row-major-f32".to_string(),
            n_rows: n_eval,
            n_cols,
            num_trees: n_t,
            num_outputs: 1,
            time_1t_ms: lm_1t,
            time_nt_ms: lm_nt,
            mrows_per_sec_1t: safe_ratio(n_eval as f64, lm_1t * 1_000.0),
            mrows_per_sec_nt: safe_ratio(n_eval as f64, lm_nt * 1_000.0),
            scaling_speedup: safe_ratio(lm_1t, lm_nt),
            speedup_vs_flat_1t: None,
            speedup_vs_flat_nt: None,
            zero_ulp_exact: lm_seq == lm_par,
        });

        let half_t = (n_t / 2).max(1);
        let mut rng_seq = vec![0.0_f64; n_eval];
        let mut rng_par = vec![0.0_f64; n_eval];
        let r_1t = time_median_ms(warmups, repeats, || {
            ob_d6.predict_block_with_range_seq_into(
                RowBlockView::from(rm_ev),
                0..half_t,
                true,
                &mut rng_seq,
            )?;
            black_box(&rng_seq);
            Ok(())
        })?;
        let r_nt = time_median_ms(warmups, repeats, || {
            ob_d6.predict_block_with_range_into(
                RowBlockView::from(rm_ev),
                0..half_t,
                true,
                &mut rng_par,
                pool_nt,
            )?;
            black_box(&rng_par);
            Ok(())
        })?;
        v03_predict.push(V02ObliviousPredictEntry {
            case_id: "predict-block-with-range-into".to_string(),
            view: "row-major-f32".to_string(),
            n_rows: n_eval,
            n_cols,
            num_trees: half_t,
            num_outputs: 1,
            time_1t_ms: r_1t,
            time_nt_ms: r_nt,
            mrows_per_sec_1t: safe_ratio(n_eval as f64, r_1t * 1_000.0),
            mrows_per_sec_nt: safe_ratio(n_eval as f64, r_nt * 1_000.0),
            scaling_speedup: safe_ratio(r_1t, r_nt),
            speedup_vs_flat_1t: None,
            speedup_vs_flat_nt: None,
            zero_ulp_exact: assert_f64_slice_bit_exact("v02_bench::range", &rng_seq, &rng_par)
                .is_ok(),
        });
    }

    Ok((v03_training, v03_predict))
}

// ============================================================================
// Suite 4: Forest (`Exact`, `Honest`, `Custom`, `SparseKernelWeights`, `f64`, `*_seq_into`)
// ============================================================================

/// Lean, zero-allocation MSE variance-reduction custom [`ExactSplitRule`] for benchmarking
/// [`ExactCustomForestBuilder`].
struct BenchMseExactRule<'a> {
    targets: &'a [f64],
}

struct BenchMseScratch {
    sum_y: f64,
    total_w: f64,
}

impl ExactSplitRule for BenchMseExactRule<'_> {
    type Scratch = BenchMseScratch;
    type Error = core::convert::Infallible;

    fn make_scratch(
        &self,
        _max_node_samples: usize,
    ) -> core::result::Result<Self::Scratch, Self::Error> {
        Ok(BenchMseScratch {
            sum_y: 0.0,
            total_w: 0.0,
        })
    }

    fn prepare_node(
        &self,
        node: &NodeSplitContext<'_>,
        scratch: &mut Self::Scratch,
    ) -> core::result::Result<bool, Self::Error> {
        let mut sy = 0.0_f64;
        for (&row_id, &w) in node
            .structure_rows
            .iter()
            .zip(node.structure_weights.iter())
        {
            sy += w * self.targets[row_id as usize];
        }
        scratch.sum_y = sy;
        scratch.total_w = node.total_weight;
        Ok(node.structure_rows.len() >= (node.min_samples_leaf as usize) * 2)
    }

    fn score_feature(
        &self,
        node: &NodeSplitContext<'_>,
        feature: &SortedNumericalFeature<'_>,
        scratch: &mut Self::Scratch,
    ) -> core::result::Result<Option<NumericalSplitChoice>, Self::Error> {
        let min_leaf = node.min_samples_leaf as usize;
        let total_n = node.structure_rows.len();
        let total_w = scratch.total_w;
        let total_y = scratch.sum_y;
        let parent_term = (total_y * total_y) / total_w;

        let mut miss_y = 0.0_f64;
        let mut miss_w = 0.0_f64;
        for &lp in feature.missing_local_positions {
            let idx = lp as usize;
            let w = node.structure_weights[idx];
            miss_w += w;
            miss_y += w * self.targets[node.structure_rows[idx] as usize];
        }
        let miss_n = feature.missing_local_positions.len();

        let mut best: Option<NumericalSplitChoice> = None;
        let mut prefix_y = 0.0_f64;
        let mut prefix_w = 0.0_f64;
        let mut cursor = 0usize;

        for &cut_end_u32 in feature.distinct_cut_ends {
            let cut_end = cut_end_u32 as usize;
            while cursor < cut_end {
                let lp = feature.finite_local_order[cursor] as usize;
                let w = node.structure_weights[lp];
                prefix_w += w;
                prefix_y += w * self.targets[node.structure_rows[lp] as usize];
                cursor += 1;
            }
            // Try routing NaNs right (and left when missing_local_positions non-empty).
            let eval_dir = |miss_left: Option<bool>, best: &mut Option<NumericalSplitChoice>| {
                let (ln, lw, ly) = if miss_left == Some(true) {
                    (cut_end + miss_n, prefix_w + miss_w, prefix_y + miss_y)
                } else {
                    (cut_end, prefix_w, prefix_y)
                };
                let rn = total_n - ln;
                let rw = total_w - lw;
                if ln < min_leaf || rn < min_leaf || lw <= 0.0 || rw <= 0.0 {
                    return;
                }
                let ry = total_y - ly;
                let score = ((ly * ly) / lw + (ry * ry) / rw - parent_term).max(0.0);
                let better = match *best {
                    None => score > 0.0,
                    Some(prev) => score > prev.score,
                };
                if better {
                    *best = Some(NumericalSplitChoice {
                        finite_left_len: cut_end_u32,
                        missing_left: miss_left,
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

fn run_forest_suite(
    scale: V02Scale,
    repeats: usize,
    seed: u64,
    pool_1t: &ThreadPool,
    pool_nt: &ThreadPool,
) -> arborsum::Result<V02ForestReport> {
    let (n_rows, n_cols, n_trees, max_depth, n_queries) = match scale {
        V02Scale::Smoke => (512, 12, 8u32, 6u32, 128usize),
        V02Scale::Standard => (4_096, 16, 32u32, 8u32, 512usize),
        V02Scale::Full => (16_384, 20, 64u32, 10u32, 2_048usize),
    };
    let warmups = usize::from(scale != V02Scale::Smoke);
    let n_threads = pool_nt.num_threads();

    let data = generate_dense_data(n_rows, n_cols, seed ^ 0xF02E_0001);
    let rm_f32 = RowMajorView::try_new(&data.row_major_f32, n_rows, n_cols)?;
    let rm_f64 = RowMajorView::try_new(&data.row_major_f64, n_rows, n_cols)?;
    let check_rows = n_rows.min(128);
    let check_view_f32 = RowMajorView::try_new(
        &data.row_major_f32[..check_rows * n_cols],
        check_rows,
        n_cols,
    )?;

    let mut training = Vec::with_capacity(7);

    // 1. CartRegressor Exact (f64 targets)
    {
        let c1 = CartRegressor::new(
            CartConfig::default()
                .with_split_strategy(SplitStrategy::Exact)
                .with_max_depth(max_depth)
                .with_min_samples_leaf(4)
                .with_threads(1)
                .with_seed(seed),
        )?;
        let cnt = CartRegressor::new(
            CartConfig::default()
                .with_split_strategy(SplitStrategy::Exact)
                .with_max_depth(max_depth)
                .with_min_samples_leaf(4)
                .with_threads(n_threads)
                .with_seed(seed),
        )?;
        let mut m1 = None;
        let t1 = time_median_ms(warmups, repeats, || {
            let m = c1.fit_row_major_f64(rm_f64, &data.y_reg_f64)?;
            black_box(m.ensemble().num_trees());
            m1 = Some(m);
            Ok(())
        })?;
        let mut mnt = None;
        let tnt = time_median_ms(warmups, repeats, || {
            let m = cnt.fit_row_major_f64(rm_f64, &data.y_reg_f64)?;
            black_box(m.ensemble().num_trees());
            mnt = Some(m);
            Ok(())
        })?;
        let p1 = m1
            .as_ref()
            .ok_or_else(|| ArborError::InvalidData {
                context: "v02_bench::forest",
                reason: "missing cart exact 1T".to_string(),
            })?
            .predict_row_major_f32(check_view_f32)?;
        let pnt = mnt
            .as_ref()
            .ok_or_else(|| ArborError::InvalidData {
                context: "v02_bench::forest",
                reason: "missing cart exact NT".to_string(),
            })?
            .predict_row_major_f32(check_view_f32)?;
        training.push(V02TrainEntry {
            case_id: "cart-reg-exact-f64".to_string(),
            n_rows,
            n_cols,
            num_trees: 1,
            fit_1t_ms: t1,
            fit_nt_ms: tnt,
            scaling_speedup: safe_ratio(t1, tnt),
            zero_ulp_1t_vs_nt: assert_f64_slice_bit_exact("v02_bench::forest", &p1, &pnt).is_ok(),
            detail: "SplitStrategy::Exact, f64 targets".to_string(),
        });
    }

    // 2. CartRegressor Histogram (f64 targets, reference)
    {
        let c1 = CartRegressor::new(
            CartConfig::default()
                .with_split_strategy(SplitStrategy::Histogram)
                .with_max_depth(max_depth)
                .with_min_samples_leaf(4)
                .with_threads(1)
                .with_seed(seed),
        )?;
        let cnt = CartRegressor::new(
            CartConfig::default()
                .with_split_strategy(SplitStrategy::Histogram)
                .with_max_depth(max_depth)
                .with_min_samples_leaf(4)
                .with_threads(n_threads)
                .with_seed(seed),
        )?;
        let mut m1 = None;
        let t1 = time_median_ms(warmups, repeats, || {
            let m = c1.fit_row_major_f64(rm_f64, &data.y_reg_f64)?;
            black_box(m.ensemble().num_trees());
            m1 = Some(m);
            Ok(())
        })?;
        let mut mnt = None;
        let tnt = time_median_ms(warmups, repeats, || {
            let m = cnt.fit_row_major_f64(rm_f64, &data.y_reg_f64)?;
            black_box(m.ensemble().num_trees());
            mnt = Some(m);
            Ok(())
        })?;
        let p1 = m1
            .as_ref()
            .ok_or_else(|| ArborError::InvalidData {
                context: "v02_bench::forest",
                reason: "missing cart hist 1T".to_string(),
            })?
            .predict_row_major_f32(check_view_f32)?;
        let pnt = mnt
            .as_ref()
            .ok_or_else(|| ArborError::InvalidData {
                context: "v02_bench::forest",
                reason: "missing cart hist NT".to_string(),
            })?
            .predict_row_major_f32(check_view_f32)?;
        training.push(V02TrainEntry {
            case_id: "cart-reg-hist-f64".to_string(),
            n_rows,
            n_cols,
            num_trees: 1,
            fit_1t_ms: t1,
            fit_nt_ms: tnt,
            scaling_speedup: safe_ratio(t1, tnt),
            zero_ulp_1t_vs_nt: assert_f64_slice_bit_exact("v02_bench::forest", &p1, &pnt).is_ok(),
            detail: "SplitStrategy::Histogram, f64 targets".to_string(),
        });
    }

    // 3 & 4. CartClassifier Exact (Gini and EntropyLn)
    for (case_id, crit, label) in [
        (
            "cart-clf-exact-gini",
            ClassificationCriterion::Gini,
            "Exact, Gini, K=4",
        ),
        (
            "cart-clf-exact-entropy-ln",
            ClassificationCriterion::EntropyLn,
            "Exact, EntropyLn, K=4",
        ),
    ] {
        let c1 = CartClassifier::new(
            CartConfig::default()
                .with_split_strategy(SplitStrategy::Exact)
                .with_max_depth(max_depth)
                .with_min_samples_leaf(4)
                .with_threads(1)
                .with_seed(seed),
            crit,
        )?;
        let cnt = CartClassifier::new(
            CartConfig::default()
                .with_split_strategy(SplitStrategy::Exact)
                .with_max_depth(max_depth)
                .with_min_samples_leaf(4)
                .with_threads(n_threads)
                .with_seed(seed),
            crit,
        )?;
        let mut m1 = None;
        let t1 = time_median_ms(warmups, repeats, || {
            let m = c1.fit_row_major_f32(rm_f32, &data.y_multiclass_f32)?;
            black_box(m.ensemble().num_trees());
            m1 = Some(m);
            Ok(())
        })?;
        let mut mnt = None;
        let tnt = time_median_ms(warmups, repeats, || {
            let m = cnt.fit_row_major_f32(rm_f32, &data.y_multiclass_f32)?;
            black_box(m.ensemble().num_trees());
            mnt = Some(m);
            Ok(())
        })?;
        let p1 = m1
            .as_ref()
            .ok_or_else(|| ArborError::InvalidData {
                context: "v02_bench::forest",
                reason: "missing cart clf 1T".to_string(),
            })?
            .predict_proba_row_major_f32(check_view_f32)?;
        let pnt = mnt
            .as_ref()
            .ok_or_else(|| ArborError::InvalidData {
                context: "v02_bench::forest",
                reason: "missing cart clf NT".to_string(),
            })?
            .predict_proba_row_major_f32(check_view_f32)?;
        training.push(V02TrainEntry {
            case_id: case_id.to_string(),
            n_rows,
            n_cols,
            num_trees: 1,
            fit_1t_ms: t1,
            fit_nt_ms: tnt,
            scaling_speedup: safe_ratio(t1, tnt),
            zero_ulp_1t_vs_nt: assert_f64_slice_bit_exact("v02_bench::forest", &p1, &pnt).is_ok(),
            detail: label.to_string(),
        });
    }

    // 5. RandomForestRegressor Exact + HonestConfig + leaf_membership + f64 targets
    let rf_exact_honest = {
        let base = RandomForestConfig::default()
            .with_n_trees(n_trees)
            .with_split_strategy(SplitStrategy::Exact)
            .with_honesty(HonestConfig::new(0.5))
            .with_leaf_membership(true)
            .with_max_depth(max_depth)
            .with_min_samples_leaf(4)
            .with_max_features(MaxFeatures::Sqrt)
            .with_seed(seed);
        let rf1 = RandomForestRegressor::new(base.with_threads(1))?;
        let rfnt = RandomForestRegressor::new(base.with_threads(n_threads))?;

        let mut m1 = None;
        let t1 = time_median_ms(warmups, repeats, || {
            let m = rf1.fit_row_major_f64(rm_f64, &data.y_reg_f64)?;
            black_box(m.ensemble().num_trees());
            m1 = Some(m);
            Ok(())
        })?;
        let mut mnt = None;
        let tnt = time_median_ms(warmups, repeats, || {
            let m = rfnt.fit_row_major_f64(rm_f64, &data.y_reg_f64)?;
            black_box(m.ensemble().num_trees());
            mnt = Some(m);
            Ok(())
        })?;
        let m1 = m1.ok_or_else(|| ArborError::InvalidData {
            context: "v02_bench::forest",
            reason: "missing rf exact honest 1T".to_string(),
        })?;
        let mnt = mnt.ok_or_else(|| ArborError::InvalidData {
            context: "v02_bench::forest",
            reason: "missing rf exact honest NT".to_string(),
        })?;
        let p1 = m1.predict_row_major_f32(check_view_f32)?;
        let pnt = mnt.predict_row_major_f32(check_view_f32)?;
        training.push(V02TrainEntry {
            case_id: "rf-reg-exact-honest-f64".to_string(),
            n_rows,
            n_cols,
            num_trees: mnt.ensemble().num_trees(),
            fit_1t_ms: t1,
            fit_nt_ms: tnt,
            scaling_speedup: safe_ratio(t1, tnt),
            zero_ulp_1t_vs_nt: assert_f64_slice_bit_exact("v02_bench::forest", &p1, &pnt).is_ok(),
            detail: "Exact, Honest(0.5), leaf_membership, f64".to_string(),
        });
        mnt
    };

    // 6. RandomForestRegressor Histogram + HonestConfig + leaf_membership + f32 targets
    {
        let base = RandomForestConfig::default()
            .with_n_trees(n_trees)
            .with_split_strategy(SplitStrategy::Histogram)
            .with_honesty(HonestConfig::new(0.5))
            .with_leaf_membership(true)
            .with_max_depth(max_depth)
            .with_min_samples_leaf(4)
            .with_max_features(MaxFeatures::Sqrt)
            .with_seed(seed);
        let rf1 = RandomForestRegressor::new(base.with_threads(1))?;
        let rfnt = RandomForestRegressor::new(base.with_threads(n_threads))?;

        let mut m1 = None;
        let t1 = time_median_ms(warmups, repeats, || {
            let m = rf1.fit_row_major_f32(rm_f32, &data.y_reg_f32)?;
            black_box(m.ensemble().num_trees());
            m1 = Some(m);
            Ok(())
        })?;
        let mut mnt = None;
        let tnt = time_median_ms(warmups, repeats, || {
            let m = rfnt.fit_row_major_f32(rm_f32, &data.y_reg_f32)?;
            black_box(m.ensemble().num_trees());
            mnt = Some(m);
            Ok(())
        })?;
        let m1 = m1.ok_or_else(|| ArborError::InvalidData {
            context: "v02_bench::forest",
            reason: "missing rf hist honest 1T".to_string(),
        })?;
        let mnt = mnt.ok_or_else(|| ArborError::InvalidData {
            context: "v02_bench::forest",
            reason: "missing rf hist honest NT".to_string(),
        })?;
        let p1 = m1.predict_row_major_f32(check_view_f32)?;
        let pnt = mnt.predict_row_major_f32(check_view_f32)?;
        training.push(V02TrainEntry {
            case_id: "rf-reg-hist-honest-f32".to_string(),
            n_rows,
            n_cols,
            num_trees: mnt.ensemble().num_trees(),
            fit_1t_ms: t1,
            fit_nt_ms: tnt,
            scaling_speedup: safe_ratio(t1, tnt),
            zero_ulp_1t_vs_nt: assert_f64_slice_bit_exact("v02_bench::forest", &p1, &pnt).is_ok(),
            detail: "Histogram, Honest(0.5), leaf_membership, f32".to_string(),
        });
    }

    // 7. ExactCustomForestBuilder with honest per-tree splits + MSE ExactSplitRule
    {
        let mut rng = Xoshiro256PlusPlus::from_seed(seed ^ 0xC057_0001);
        let half = n_rows / 2;
        let mut perm_bufs: Vec<(Vec<u32>, Vec<u32>)> = Vec::with_capacity(n_trees as usize);
        let mut perm: Vec<u32> = (0..n_rows as u32).collect();
        for _ in 0..n_trees {
            // Deterministic Fisher-Yates shuffle.
            for i in (1..n_rows).rev() {
                let j = (rng.next_u64() as usize) % (i + 1);
                perm.swap(i, j);
            }
            let mut s_rows = perm[..half].to_vec();
            let mut e_rows = perm[half..].to_vec();
            s_rows.sort_unstable();
            e_rows.sort_unstable();
            perm_bufs.push((s_rows, e_rows));
        }
        let sample_splits: Vec<TreeSampleSplit<'_>> = perm_bufs
            .iter()
            .map(|(s, e)| TreeSampleSplit::Honest {
                structure_rows: s.as_slice(),
                estimation_rows: e.as_slice(),
            })
            .collect();

        let rule = BenchMseExactRule {
            targets: &data.y_reg_f64,
        };
        let b1 = ExactCustomForestBuilder::new(n_trees)
            .with_max_depth(max_depth)
            .with_min_samples_leaf(4)
            .with_max_features(MaxFeatures::Sqrt)
            .with_leaf_membership(true)
            .with_threads(1)
            .with_seed(seed);
        let bnt = b1.with_threads(n_threads);

        let mut m1 = None;
        let t1 = time_median_ms(warmups, repeats, || {
            let m = b1
                .fit_block_with_pool(
                    RowBlockView::from(rm_f64),
                    &sample_splits,
                    &rule,
                    None,
                    Some(&data.y_reg_f64),
                    pool_1t,
                )
                .map_err(|err| match err {
                    CustomFitError::Arbor(e) => e,
                    CustomFitError::Rule(never) => match never {},
                })?;
            black_box(m.ensemble().num_trees());
            m1 = Some(m);
            Ok(())
        })?;
        let mut mnt = None;
        let tnt = time_median_ms(warmups, repeats, || {
            let m = bnt
                .fit_block_with_pool(
                    RowBlockView::from(rm_f64),
                    &sample_splits,
                    &rule,
                    None,
                    Some(&data.y_reg_f64),
                    pool_nt,
                )
                .map_err(|err| match err {
                    CustomFitError::Arbor(e) => e,
                    CustomFitError::Rule(never) => match never {},
                })?;
            black_box(m.ensemble().num_trees());
            mnt = Some(m);
            Ok(())
        })?;
        let m1 = m1.ok_or_else(|| ArborError::InvalidData {
            context: "v02_bench::forest",
            reason: "missing custom exact 1T".to_string(),
        })?;
        let mnt = mnt.ok_or_else(|| ArborError::InvalidData {
            context: "v02_bench::forest",
            reason: "missing custom exact NT".to_string(),
        })?;
        let mut p1 = vec![0.0_f64; check_rows];
        let mut pnt = vec![0.0_f64; check_rows];
        m1.predict_row_major_f32_seq_into(check_view_f32, &mut p1)?;
        mnt.predict_row_major_f32_seq_into(check_view_f32, &mut pnt)?;
        training.push(V02TrainEntry {
            case_id: "exact-custom-honest".to_string(),
            n_rows,
            n_cols,
            num_trees: mnt.ensemble().num_trees(),
            fit_1t_ms: t1,
            fit_nt_ms: tnt,
            scaling_speedup: safe_ratio(t1, tnt),
            zero_ulp_1t_vs_nt: assert_f64_slice_bit_exact("v02_bench::forest", &p1, &pnt).is_ok(),
            detail: "ExactCustomForestBuilder, Honest, leaf_membership".to_string(),
        });
    }

    // ForestLeafMembership + SparseKernelWeights extraction (1T seq vs NT pool)
    let membership = rf_exact_honest
        .leaf_membership()
        .ok_or_else(|| ArborError::InvalidData {
            context: "v02_bench::forest",
            reason: "leaf_membership unexpectedly None".to_string(),
        })?;
    let query_data = generate_dense_data(n_queries, n_cols, seed ^ 0xF02E_9999);
    let query_view = RowMajorView::try_new(&query_data.row_major_f32, n_queries, n_cols)?;
    let query_block = RowBlockView::from(query_view);

    let mut kw_1t: Option<SparseKernelWeights> = None;
    let kw_1t_ms = time_median_ms(warmups, repeats, || {
        let kw = rf_exact_honest.kernel_weights_block_seq(query_block)?;
        black_box(kw.nnz());
        kw_1t = Some(kw);
        Ok(())
    })?;
    let mut kw_nt: Option<SparseKernelWeights> = None;
    let kw_nt_ms = time_median_ms(warmups, repeats, || {
        let kw = rf_exact_honest.kernel_weights_block_with_pool(query_block, pool_nt)?;
        black_box(kw.nnz());
        kw_nt = Some(kw);
        Ok(())
    })?;

    let kw1 = kw_1t.ok_or_else(|| ArborError::InvalidData {
        context: "v02_bench::forest",
        reason: "missing 1T SparseKernelWeights".to_string(),
    })?;
    let kwnt = kw_nt.ok_or_else(|| ArborError::InvalidData {
        context: "v02_bench::forest",
        reason: "missing NT SparseKernelWeights".to_string(),
    })?;
    let kw_zero_ulp = kw1.indptr() == kwnt.indptr()
        && kw1.indices() == kwnt.indices()
        && assert_f64_slice_bit_exact("v02_bench::kernel_weights", kw1.values(), kwnt.values())
            .is_ok();
    let mut max_row_sum_err = 0.0_f64;
    for q in 0..kwnt.n_query_rows() {
        let (_, vals) = kwnt.row(q)?;
        let err = (neumaier_sum(vals)? - 1.0).abs();
        if err > max_row_sum_err {
            max_row_sum_err = err;
        }
    }

    let kernel_weights = Some(V02KernelWeightsEntry {
        model_id: "rf-reg-exact-honest-f64".to_string(),
        n_train_rows: membership.n_train_rows(),
        n_query_rows: n_queries,
        total_leaves: membership.total_leaves(),
        membership_nnz: membership.nnz(),
        weights_nnz: kwnt.nnz(),
        time_1t_ms: kw_1t_ms,
        time_nt_ms: kw_nt_ms,
        kqueries_per_sec_nt: safe_ratio(n_queries as f64, kw_nt_ms),
        scaling_speedup: safe_ratio(kw_1t_ms, kw_nt_ms),
        max_row_sum_err,
        zero_ulp_1t_vs_nt: kw_zero_ulp,
    });

    // Forest `*_seq_into` micro-batch predict sweep (`B = 1, 8, 32, 64`).
    let micro_batch = bench_micro_batch_sweep(
        "rf-exact-honest",
        rf_exact_honest.ensemble().num_trees(),
        &query_data.row_major_f32,
        n_cols,
        scale,
        repeats,
        pool_1t,
        pool_nt,
        |v, out| rf_exact_honest.predict_row_major_f32_seq_into(v, out),
        |v, out, pool| rf_exact_honest.predict_block_into(RowBlockView::from(v), out, pool),
    )?;

    // M2 Guard (a): Multiclass Histogram RF & ET with ~18% NaN missingness and OOB (`K = 7`).
    let multiclass_missing =
        bench_forest_multiclass_missing(scale, repeats, seed, n_threads, warmups)?;

    // M2 Guard (c): Deep `d12` Forest `predict_block_into` (`E1` guard, e.g. `5k x 32`, 100t `d12`).
    let deep_predict = bench_forest_deep_predict(scale, repeats, seed, pool_1t, pool_nt, warmups)?;

    // v0.3 Tier-A Forest training & CSR weighted quantiles benchmarks.
    let (v03_training, v03_weighted_quantiles) = bench_forest_v03_suite(
        &data, &kwnt, n_rows, n_cols, n_trees, repeats, seed, warmups, pool_1t, pool_nt,
    )?;

    Ok(V02ForestReport {
        training,
        kernel_weights,
        micro_batch,
        multiclass_missing,
        deep_predict,
        v03_training,
        v03_weighted_quantiles,
    })
}

struct BenchHistMseRule;

impl HistogramSplitRule<()> for BenchHistMseRule {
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

#[allow(clippy::too_many_arguments)]
fn bench_forest_v03_suite(
    data: &SyntheticDenseData,
    kw: &SparseKernelWeights,
    n_rows: usize,
    n_cols: usize,
    n_trees: u32,
    repeats: usize,
    seed: u64,
    warmups: usize,
    pool_1t: &ThreadPool,
    pool_nt: &ThreadPool,
) -> arborsum::Result<(Vec<V02TrainEntry>, Option<V02WeightedQuantilesEntry>)> {
    let n_threads = pool_nt.num_threads();
    let rm_f32 = RowMajorView::try_new(&data.row_major_f32, n_rows, n_cols)?;
    let mut v03_training = Vec::with_capacity(4);

    // 1. Exact ExtraTreesRegressor
    {
        let base = ExtraTreesConfig::default()
            .with_n_trees(n_trees)
            .with_split_strategy(SplitStrategy::Exact)
            .with_max_depth(8)
            .with_min_samples_leaf(4)
            .with_max_features(MaxFeatures::Sqrt)
            .with_seed(seed ^ 0x03F1);
        let m1_cfg = ExtraTreesRegressor::new(base.with_threads(1))?;
        let mnt_cfg = ExtraTreesRegressor::new(base.with_threads(n_threads))?;
        let mut m1_opt = None;
        let t1 = time_median_ms(warmups, repeats, || {
            let m = m1_cfg.fit_row_major_f32(rm_f32, &data.y_reg_f32)?;
            black_box(m.ensemble().num_trees());
            m1_opt = Some(m);
            Ok(())
        })?;
        let mut mnt_opt = None;
        let tnt = time_median_ms(warmups, repeats, || {
            let m = mnt_cfg.fit_row_major_f32(rm_f32, &data.y_reg_f32)?;
            black_box(m.ensemble().num_trees());
            mnt_opt = Some(m);
            Ok(())
        })?;
        let m1 = m1_opt.ok_or_else(|| ArborError::InvalidData {
            context: "v02_bench::forest_v03",
            reason: "missing 1T et-reg-exact".to_string(),
        })?;
        let mnt = mnt_opt.ok_or_else(|| ArborError::InvalidData {
            context: "v02_bench::forest_v03",
            reason: "missing NT et-reg-exact".to_string(),
        })?;
        let p1 = m1.predict_row_major_f32(rm_f32)?;
        let pnt = mnt.predict_row_major_f32(rm_f32)?;
        v03_training.push(V02TrainEntry {
            case_id: "et-reg-exact".to_string(),
            n_rows,
            n_cols,
            num_trees: mnt.ensemble().num_trees(),
            fit_1t_ms: t1,
            fit_nt_ms: tnt,
            scaling_speedup: safe_ratio(t1, tnt),
            zero_ulp_1t_vs_nt: assert_f64_slice_bit_exact("v02_bench::et_reg_exact", &p1, &pnt)
                .is_ok(),
            detail: "SplitStrategy::Exact, O(m) min/max".to_string(),
        });
    }

    // 2. Exact ExtraTreesClassifier
    {
        let base = ExtraTreesConfig::default()
            .with_n_trees(n_trees)
            .with_split_strategy(SplitStrategy::Exact)
            .with_max_depth(8)
            .with_min_samples_leaf(4)
            .with_max_features(MaxFeatures::Sqrt)
            .with_seed(seed ^ 0x03F2);
        let m1_cfg =
            ExtraTreesClassifier::new(base.with_threads(1), ClassificationCriterion::Gini)?;
        let mnt_cfg =
            ExtraTreesClassifier::new(base.with_threads(n_threads), ClassificationCriterion::Gini)?;
        let mut m1_opt = None;
        let t1 = time_median_ms(warmups, repeats, || {
            let m = m1_cfg.fit_row_major_f32(rm_f32, &data.y_multiclass_f32)?;
            black_box(m.ensemble().num_trees());
            m1_opt = Some(m);
            Ok(())
        })?;
        let mut mnt_opt = None;
        let tnt = time_median_ms(warmups, repeats, || {
            let m = mnt_cfg.fit_row_major_f32(rm_f32, &data.y_multiclass_f32)?;
            black_box(m.ensemble().num_trees());
            mnt_opt = Some(m);
            Ok(())
        })?;
        let m1 = m1_opt.ok_or_else(|| ArborError::InvalidData {
            context: "v02_bench::forest_v03",
            reason: "missing 1T et-clf-exact".to_string(),
        })?;
        let mnt = mnt_opt.ok_or_else(|| ArborError::InvalidData {
            context: "v02_bench::forest_v03",
            reason: "missing NT et-clf-exact".to_string(),
        })?;
        let mut p1 = vec![0.0_f64; n_rows * m1.num_classes()];
        let mut pnt = vec![0.0_f64; n_rows * mnt.num_classes()];
        m1.predict_proba_block_into(RowBlockView::from(rm_f32), &mut p1, pool_1t)?;
        mnt.predict_proba_block_into(RowBlockView::from(rm_f32), &mut pnt, pool_nt)?;
        v03_training.push(V02TrainEntry {
            case_id: "et-clf-exact".to_string(),
            n_rows,
            n_cols,
            num_trees: mnt.ensemble().num_trees(),
            fit_1t_ms: t1,
            fit_nt_ms: tnt,
            scaling_speedup: safe_ratio(t1, tnt),
            zero_ulp_1t_vs_nt: assert_f64_slice_bit_exact("v02_bench::et_clf_exact", &p1, &pnt)
                .is_ok(),
            detail: "SplitStrategy::Exact, Gini, K=4".to_string(),
        });
    }

    // 3. HistogramCustomForestBuilder with custom MSE HistogramSplitRule + IdentityRelabeler
    {
        let base = HistogramCustomForestBuilder::new(n_trees)
            .with_max_depth(8)
            .with_min_samples_leaf(4)
            .with_max_features(MaxFeatures::Sqrt)
            .with_leaf_membership(true)
            .with_seed(seed ^ 0x03F3);
        let b1 = base.with_threads(1);
        let bnt = base.with_threads(n_threads);
        let mut m1_opt = None;
        let t1 = time_median_ms(warmups, repeats, || {
            let m = b1
                .fit_block_with_pool(
                    RowBlockView::from(rm_f32),
                    &BenchHistMseRule,
                    &IdentityRelabeler,
                    &(),
                    ForestFitOptions::new(),
                    Some(&data.y_reg_f64),
                    pool_1t,
                )
                .map_err(|e| match e {
                    HistogramCustomFitError::Arbor(a) => a,
                    HistogramCustomFitError::Rule(x) | HistogramCustomFitError::Relabeler(x) => {
                        match x {}
                    }
                })?;
            black_box(m.num_trees());
            m1_opt = Some(m);
            Ok(())
        })?;
        let mut mnt_opt = None;
        let tnt = time_median_ms(warmups, repeats, || {
            let m = bnt
                .fit_block_with_pool(
                    RowBlockView::from(rm_f32),
                    &BenchHistMseRule,
                    &IdentityRelabeler,
                    &(),
                    ForestFitOptions::new(),
                    Some(&data.y_reg_f64),
                    pool_nt,
                )
                .map_err(|e| match e {
                    HistogramCustomFitError::Arbor(a) => a,
                    HistogramCustomFitError::Rule(x) | HistogramCustomFitError::Relabeler(x) => {
                        match x {}
                    }
                })?;
            black_box(m.num_trees());
            mnt_opt = Some(m);
            Ok(())
        })?;
        let m1 = m1_opt.ok_or_else(|| ArborError::InvalidData {
            context: "v02_bench::forest_v03",
            reason: "missing 1T histogram-custom".to_string(),
        })?;
        let mnt = mnt_opt.ok_or_else(|| ArborError::InvalidData {
            context: "v02_bench::forest_v03",
            reason: "missing NT histogram-custom".to_string(),
        })?;
        let mut p1 = vec![0.0_f64; n_rows];
        let mut pnt = vec![0.0_f64; n_rows];
        m1.predict_block_seq_into(RowBlockView::from(rm_f32), &mut p1)?;
        mnt.predict_block_into(RowBlockView::from(rm_f32), &mut pnt, pool_nt)?;
        v03_training.push(V02TrainEntry {
            case_id: "histogram-custom-mse".to_string(),
            n_rows,
            n_cols,
            num_trees: mnt.num_trees(),
            fit_1t_ms: t1,
            fit_nt_ms: tnt,
            scaling_speedup: safe_ratio(t1, tnt),
            zero_ulp_1t_vs_nt: assert_f64_slice_bit_exact("v02_bench::hist_custom", &p1, &pnt)
                .is_ok(),
            detail: "HistogramCustomForestBuilder + IdentityRelabeler".to_string(),
        });
    }

    // 4. SamplingStrategy::Clustered + HonestConfig + paired_group_size + TreeGroupProvenance
    {
        let paired_trees = (n_trees / 2).max(2) * 2;
        let cluster_ids: Vec<u32> = (0..n_rows).map(|r| (r / 8) as u32).collect();
        let strategy = SamplingStrategy::Clustered { cluster_ids };
        let base = RandomForestConfig::default()
            .with_n_trees(paired_trees)
            .with_max_depth(8)
            .with_min_samples_leaf(4)
            .with_max_features(MaxFeatures::Sqrt)
            .with_bootstrap(false)
            .with_max_samples(SubsampleSpec::Fraction(0.5))
            .with_honesty(HonestConfig::new(0.5))
            .with_paired_group_size(2)
            .with_leaf_membership(true)
            .with_seed(seed ^ 0x03F4);
        let m1_cfg = RandomForestRegressor::new(base.with_threads(1))?;
        let mnt_cfg = RandomForestRegressor::new(base.with_threads(n_threads))?;
        let opts = ForestFitOptions::new().with_sampling_strategy(&strategy);
        let mut m1_opt = None;
        let t1 = time_median_ms(warmups, repeats, || {
            let m = m1_cfg.fit_block(RowBlockView::from(rm_f32), &data.y_reg_f32, opts)?;
            black_box(m.ensemble().num_trees());
            m1_opt = Some(m);
            Ok(())
        })?;
        let mut mnt_opt = None;
        let tnt = time_median_ms(warmups, repeats, || {
            let m = mnt_cfg.fit_block(RowBlockView::from(rm_f32), &data.y_reg_f32, opts)?;
            black_box(m.ensemble().num_trees());
            mnt_opt = Some(m);
            Ok(())
        })?;
        let m1 = m1_opt.ok_or_else(|| ArborError::InvalidData {
            context: "v02_bench::forest_v03",
            reason: "missing 1T clustered RF".to_string(),
        })?;
        let mnt = mnt_opt.ok_or_else(|| ArborError::InvalidData {
            context: "v02_bench::forest_v03",
            reason: "missing NT clustered RF".to_string(),
        })?;
        let p1 = m1.predict_row_major_f32(rm_f32)?;
        let pnt = mnt.predict_row_major_f32(rm_f32)?;
        let prov_ok = m1.group_provenance() == mnt.group_provenance()
            && mnt
                .group_provenance()
                .is_some_and(|p| p.n_groups() == (paired_trees as usize) / 2);
        v03_training.push(V02TrainEntry {
            case_id: "rf-clustered-honest-paired".to_string(),
            n_rows,
            n_cols,
            num_trees: mnt.ensemble().num_trees(),
            fit_1t_ms: t1,
            fit_nt_ms: tnt,
            scaling_speedup: safe_ratio(t1, tnt),
            zero_ulp_1t_vs_nt: prov_ok
                && assert_f64_slice_bit_exact("v02_bench::clustered_rf", &p1, &pnt).is_ok(),
            detail: "SamplingStrategy::Clustered, Honest, paired_group_size=2".to_string(),
        });
    }

    // 5. SparseKernelWeights::weighted_quantiles_into (1T seq vs NT pool)
    let alphas = [0.1_f64, 0.5, 0.9];
    let n_q = kw.n_query_rows();
    let mut q_seq = vec![0.0_f64; n_q * alphas.len()];
    let mut q_par = vec![0.0_f64; n_q * alphas.len()];
    let q_1t_ms = time_median_ms(warmups, repeats, || {
        kw.weighted_quantiles_seq_into(&data.y_reg_f64, &alphas, &mut q_seq)?;
        black_box(&q_seq);
        Ok(())
    })?;
    let q_nt_ms = time_median_ms(warmups, repeats, || {
        kw.weighted_quantiles_into(&data.y_reg_f64, &alphas, &mut q_par, pool_nt)?;
        black_box(&q_par);
        Ok(())
    })?;
    let mut monotone_ok = true;
    for r in 0..n_q {
        if !(q_par[r * 3] <= q_par[r * 3 + 1] + 1e-12
            && q_par[r * 3 + 1] <= q_par[r * 3 + 2] + 1e-12)
        {
            monotone_ok = false;
            break;
        }
    }
    let wq_entry = Some(V02WeightedQuantilesEntry {
        n_query_rows: n_q,
        n_alphas: alphas.len(),
        weights_nnz: kw.nnz(),
        time_1t_ms: q_1t_ms,
        time_nt_ms: q_nt_ms,
        kqueries_per_sec_nt: safe_ratio(n_q as f64, q_nt_ms),
        scaling_speedup: safe_ratio(q_1t_ms, q_nt_ms),
        zero_ulp_1t_vs_nt: monotone_ok
            && assert_f64_slice_bit_exact("v02_bench::weighted_quantiles", &q_seq, &q_par).is_ok(),
    });

    Ok((v03_training, wq_entry))
}

fn generate_multiclass_missing_f32(
    n_rows: usize,
    n_cols: usize,
    n_classes: usize,
    nan_rate: f64,
    seed: u64,
) -> (Vec<f32>, Vec<f32>) {
    let mut rng = Xoshiro256PlusPlus::from_seed(seed);
    let mut x = vec![0.0_f32; n_rows * n_cols];
    let mut y = vec![0.0_f32; n_rows];
    for (r, y_slot) in y.iter_mut().enumerate() {
        let base = r * n_cols;
        let mut signal = 0.0_f64;
        for c in 0..n_cols {
            let u = rng.next_f64();
            if u < nan_rate {
                x[base + c] = f32::NAN;
            } else {
                let v = (rng.next_f64() - 0.5) * 4.0;
                x[base + c] = v as f32;
                if c < 6 {
                    let w = match c {
                        0 => 1.7,
                        1 => -1.3,
                        2 => 0.9,
                        3 => -0.7,
                        4 => 0.5,
                        _ => -0.4,
                    };
                    signal += w * v;
                }
            }
        }
        let noise = (rng.next_f64() - 0.5) * 0.4;
        let cls = if r < n_classes {
            r
        } else {
            let norm = ((signal + noise) + 5.5) / 11.0;
            ((norm.clamp(0.0, 0.999_999) * (n_classes as f64)).floor() as usize).min(n_classes - 1)
        };
        *y_slot = cls as f32;
    }
    (x, y)
}

fn bench_forest_multiclass_missing(
    scale: V02Scale,
    repeats: usize,
    seed: u64,
    n_threads: usize,
    warmups: usize,
) -> arborsum::Result<Vec<V02TrainEntry>> {
    const N_CLASSES: usize = 7;
    const NAN_RATE: f64 = 0.18;
    let (n_rows, n_cols, n_trees, max_depth) = match scale {
        V02Scale::Smoke => (512, 16, 8u32, 8u32),
        V02Scale::Standard => (4_096, 20, 32u32, 10u32),
        V02Scale::Full => (16_384, 24, 64u32, 10u32),
    };
    let (x, y) =
        generate_multiclass_missing_f32(n_rows, n_cols, N_CLASSES, NAN_RATE, seed ^ 0xA17C_0007);
    let view = RowMajorView::try_new(&x, n_rows, n_cols)?;
    let check_rows = n_rows.min(128);
    let check_view = RowMajorView::try_new(&x[..check_rows * n_cols], check_rows, n_cols)?;

    let mut entries = Vec::with_capacity(2);

    // 1. RandomForestClassifier Histogram + K=7 + ~18% NaN + OOB
    {
        let base = RandomForestConfig::default()
            .with_n_trees(n_trees)
            .with_split_strategy(SplitStrategy::Histogram)
            .with_max_depth(max_depth)
            .with_min_samples_leaf(3)
            .with_max_features(MaxFeatures::Sqrt)
            .with_oob_score(true)
            .with_seed(seed ^ 0xA17C_0011);
        let rf1 = RandomForestClassifier::new(base.with_threads(1), ClassificationCriterion::Gini)?;
        let rfnt = RandomForestClassifier::new(
            base.with_threads(n_threads),
            ClassificationCriterion::Gini,
        )?;

        let mut m1 = None;
        let t1 = time_median_ms(warmups, repeats, || {
            let m = rf1.fit_row_major_f32(view, &y)?;
            black_box(m.ensemble().num_trees());
            m1 = Some(m);
            Ok(())
        })?;
        let mut mnt = None;
        let tnt = time_median_ms(warmups, repeats, || {
            let m = rfnt.fit_row_major_f32(view, &y)?;
            black_box(m.ensemble().num_trees());
            mnt = Some(m);
            Ok(())
        })?;
        let m1 = m1.ok_or_else(|| ArborError::InvalidData {
            context: "v02_bench::forest_mc_missing",
            reason: "missing rf mc missing 1T".to_string(),
        })?;
        let mnt = mnt.ok_or_else(|| ArborError::InvalidData {
            context: "v02_bench::forest_mc_missing",
            reason: "missing rf mc missing NT".to_string(),
        })?;
        let p1 = m1.predict_proba_row_major_f32(check_view)?;
        let pnt = mnt.predict_proba_row_major_f32(check_view)?;
        let oob_ok = match (m1.oob_decision_function(), mnt.oob_decision_function()) {
            (Some(o1), Some(ont)) => {
                o1.len() == ont.len()
                    && o1
                        .iter()
                        .zip(ont.iter())
                        .all(|(a, b)| a.to_bits() == b.to_bits())
            }
            _ => false,
        };
        let oob_acc = mnt.oob_score().unwrap_or(f64::NAN);
        entries.push(V02TrainEntry {
            case_id: "rf-mc-hist-missing-oob".to_string(),
            n_rows,
            n_cols,
            num_trees: n_trees as usize,
            fit_1t_ms: t1,
            fit_nt_ms: tnt,
            scaling_speedup: safe_ratio(t1, tnt),
            zero_ulp_1t_vs_nt: oob_ok
                && oob_acc.is_finite()
                && assert_f64_slice_bit_exact("v02_bench::rf_mc_missing", &p1, &pnt).is_ok(),
            detail: format!("Histogram, Gini, K={N_CLASSES}, 18% NaN, OOB acc={oob_acc:.3}"),
        });
    }

    // 2. ExtraTreesClassifier Histogram + K=7 + ~18% NaN + OOB
    {
        let base = ExtraTreesConfig::default()
            .with_n_trees(n_trees)
            .with_max_depth(max_depth)
            .with_min_samples_leaf(3)
            .with_max_features(MaxFeatures::Sqrt)
            .with_bootstrap(true)
            .with_oob_score(true)
            .with_seed(seed ^ 0xA17C_0022);
        let et1 = ExtraTreesClassifier::new(base.with_threads(1), ClassificationCriterion::Gini)?;
        let etnt =
            ExtraTreesClassifier::new(base.with_threads(n_threads), ClassificationCriterion::Gini)?;

        let mut m1 = None;
        let t1 = time_median_ms(warmups, repeats, || {
            let m = et1.fit_row_major_f32(view, &y)?;
            black_box(m.ensemble().num_trees());
            m1 = Some(m);
            Ok(())
        })?;
        let mut mnt = None;
        let tnt = time_median_ms(warmups, repeats, || {
            let m = etnt.fit_row_major_f32(view, &y)?;
            black_box(m.ensemble().num_trees());
            mnt = Some(m);
            Ok(())
        })?;
        let m1 = m1.ok_or_else(|| ArborError::InvalidData {
            context: "v02_bench::forest_mc_missing",
            reason: "missing et mc missing 1T".to_string(),
        })?;
        let mnt = mnt.ok_or_else(|| ArborError::InvalidData {
            context: "v02_bench::forest_mc_missing",
            reason: "missing et mc missing NT".to_string(),
        })?;
        let p1 = m1.predict_proba_row_major_f32(check_view)?;
        let pnt = mnt.predict_proba_row_major_f32(check_view)?;
        let oob_ok = match (m1.oob_decision_function(), mnt.oob_decision_function()) {
            (Some(o1), Some(ont)) => {
                o1.len() == ont.len()
                    && o1
                        .iter()
                        .zip(ont.iter())
                        .all(|(a, b)| a.to_bits() == b.to_bits())
            }
            _ => false,
        };
        let oob_acc = mnt.oob_score().unwrap_or(f64::NAN);
        entries.push(V02TrainEntry {
            case_id: "et-mc-hist-missing-oob".to_string(),
            n_rows,
            n_cols,
            num_trees: n_trees as usize,
            fit_1t_ms: t1,
            fit_nt_ms: tnt,
            scaling_speedup: safe_ratio(t1, tnt),
            zero_ulp_1t_vs_nt: oob_ok
                && oob_acc.is_finite()
                && assert_f64_slice_bit_exact("v02_bench::et_mc_missing", &p1, &pnt).is_ok(),
            detail: format!("ExtraTrees Hist, Gini, K={N_CLASSES}, 18% NaN, OOB acc={oob_acc:.3}"),
        });
    }

    Ok(entries)
}

fn bench_forest_deep_predict(
    scale: V02Scale,
    repeats: usize,
    seed: u64,
    pool_1t: &ThreadPool,
    pool_nt: &ThreadPool,
    warmups: usize,
) -> arborsum::Result<Vec<V02DeepForestPredictEntry>> {
    let (fit_rows, eval_rows, n_cols, n_trees, min_leaf) = match scale {
        V02Scale::Smoke => (1_024, 1_024, 16, 16u32, 1u32),
        V02Scale::Standard => (5_000, 5_000, 32, 100u32, 2u32),
        V02Scale::Full => (10_000, 20_000, 32, 100u32, 2u32),
    };
    let fit_data = generate_dense_data(fit_rows, n_cols, seed ^ 0xD120_0001);
    let fit_view = RowMajorView::try_new(&fit_data.row_major_f32, fit_rows, n_cols)?;

    let model = ExtraTreesRegressor::new(
        ExtraTreesConfig::default()
            .with_n_trees(n_trees)
            .with_max_depth(12)
            .with_min_samples_leaf(min_leaf)
            .with_max_features(MaxFeatures::Sqrt)
            .with_threads(pool_nt.num_threads())
            .with_seed(seed ^ 0xD120_0002),
    )?
    .fit_row_major_f32(fit_view, &fit_data.y_reg_f32)?;

    let ensemble = model.ensemble();
    let actual_max_depth = ensemble.max_depth();
    let total_leaves: usize = ensemble
        .flat_trees()
        .unwrap()
        .iter()
        .map(|t| t.num_leaves() as usize)
        .sum();
    let mean_leaves_per_tree = safe_ratio(total_leaves as f64, ensemble.num_trees() as f64);

    let eval_data = generate_dense_data(eval_rows, n_cols, seed ^ 0xD120_0003);
    let eval_cm_f32 =
        transpose_row_to_col_major(&eval_data.row_major_f32, eval_rows, n_cols, eval_rows);
    let rm_view = RowMajorView::try_new(&eval_data.row_major_f32, eval_rows, n_cols)?;
    let cm_view = ColMajorView::try_new(&eval_cm_f32, eval_rows, n_cols)?;

    let mut out_seq = vec![0.0_f64; eval_rows];
    model.predict_row_major_f32_seq_into(rm_view, &mut out_seq)?;

    let mut out_1t = vec![0.0_f64; eval_rows];
    let mut out_nt = vec![0.0_f64; eval_rows];

    let mut bench_view = |label: &str,
                          block: RowBlockView<'_>|
     -> arborsum::Result<V02DeepForestPredictEntry> {
        let time_1t_ms = time_median_ms(warmups, repeats, || {
            model.predict_block_into(block, &mut out_1t, pool_1t)?;
            black_box(&out_1t);
            Ok(())
        })?;
        let time_nt_ms = time_median_ms(warmups, repeats, || {
            model.predict_block_into(block, &mut out_nt, pool_nt)?;
            black_box(&out_nt);
            Ok(())
        })?;
        let exact = assert_f64_slice_bit_exact("v02_bench::deep_forest_seq_1t", &out_seq, &out_1t)
            .is_ok()
            && assert_f64_slice_bit_exact("v02_bench::deep_forest_1t_nt", &out_1t, &out_nt).is_ok();
        Ok(V02DeepForestPredictEntry {
            view: label.to_string(),
            n_rows: eval_rows,
            n_cols,
            num_trees: ensemble.num_trees(),
            actual_max_depth,
            mean_leaves_per_tree,
            time_1t_ms,
            time_nt_ms,
            mrows_per_sec_1t: safe_ratio(eval_rows as f64, time_1t_ms * 1_000.0),
            mrows_per_sec_nt: safe_ratio(eval_rows as f64, time_nt_ms * 1_000.0),
            scaling_speedup: safe_ratio(time_1t_ms, time_nt_ms),
            zero_ulp_exact: exact,
        })
    };

    let e_rm = bench_view("row-major-f32", RowBlockView::from(rm_view))?;
    let e_cm = bench_view("col-major-f32-packed", RowBlockView::from(cm_view))?;
    Ok(vec![e_rm, e_cm])
}

// ============================================================================
// Suite 5: SHAP (`explain_interactions_block_into` 1T & NT)
// ============================================================================

fn run_shap_suite(
    scale: V02Scale,
    repeats: usize,
    seed: u64,
    pool_1t: &ThreadPool,
    pool_nt: &ThreadPool,
) -> arborsum::Result<Vec<V02ShapInteractionEntry>> {
    let (feature_dims, fit_rows, n_trees, max_depth, n_eval_rows): (
        &[usize],
        usize,
        u32,
        u32,
        usize,
    ) = match scale {
        V02Scale::Smoke => (&[8, 16], 512, 8, 5, 16),
        V02Scale::Standard => (&[8, 16, 32], 4_096, 24, 6, 64),
        V02Scale::Full => (&[8, 16, 32], 8_192, 48, 6, 128),
    };
    let warmups = usize::from(scale != V02Scale::Smoke);

    let mut entries = Vec::with_capacity(feature_dims.len());
    for &p in feature_dims {
        let data = generate_dense_data(fit_rows, p, seed ^ (p as u64) ^ 0x54A9_0001);
        let fit_view = RowMajorView::try_new(&data.row_major_f32, fit_rows, p)?;
        let model = GbdtBooster::new(
            BoostingConfig::l2()
                .with_n_estimators(n_trees)
                .with_learning_rate(0.1)
                .with_leaf_wise(31, Some(max_depth))
                .with_threads(pool_nt.num_threads())
                .with_seed(seed)
                .with_deterministic(true),
        )?
        .fit_row_major_f32(fit_view, &data.y_reg_f32)?;

        let explainer = TreeShapExplainer::from_ensemble(model.ensemble())?;
        let eval_slice = &data.row_major_f32[..n_eval_rows * p];
        let eval_view = RowMajorView::try_new(eval_slice, n_eval_rows, p)?;
        let eval_block = RowBlockView::from(eval_view);

        let buf_len = ShapInteractionLayout {
            n_rows: n_eval_rows,
            n_features: p,
            num_outputs: 1,
        }
        .checked_buffer_len()?;
        let mut out_1t = vec![0.0_f64; buf_len];
        let mut out_nt = vec![0.0_f64; buf_len];

        let time_1t_ms = time_median_ms(warmups, repeats, || {
            explainer.explain_interactions_block_into(eval_block, &mut out_1t, pool_1t)?;
            black_box(&out_1t);
            Ok(())
        })?;
        let time_nt_ms = time_median_ms(warmups, repeats, || {
            explainer.explain_interactions_block_into(eval_block, &mut out_nt, pool_nt)?;
            black_box(&out_nt);
            Ok(())
        })?;

        let zero_ulp = assert_f64_slice_bit_exact("v02_bench::shap", &out_1t, &out_nt).is_ok();

        // Check symmetry `|Phi[i, j] - Phi[j, i]|` and efficiency `|sum(Phi) + bias - f_raw(x)|`.
        let mut raw_preds = vec![0.0_f64; n_eval_rows];
        model.predict_raw_row_major_f32_seq_into(eval_view, &mut raw_preds)?;
        let stride = p * p + 1;
        let mut max_sym_err = 0.0_f64;
        let mut max_eff_err = 0.0_f64;
        for (r, &raw_pred) in raw_preds.iter().enumerate() {
            let row_slice = &out_nt[r * stride..(r + 1) * stride];
            let sum_all = neumaier_sum(row_slice)?;
            let eff_err = (sum_all - raw_pred).abs();
            if eff_err > max_eff_err {
                max_eff_err = eff_err;
            }
            for i in 0..p {
                for j in (i + 1)..p {
                    let sym_err = (row_slice[i * p + j] - row_slice[j * p + i]).abs();
                    if sym_err > max_sym_err {
                        max_sym_err = sym_err;
                    }
                }
            }
        }

        let us_1t = (time_1t_ms * 1_000.0) / (n_eval_rows as f64);
        let us_nt = (time_nt_ms * 1_000.0) / (n_eval_rows as f64);
        entries.push(V02ShapInteractionEntry {
            n_features: p,
            n_trees: model.num_trees(),
            max_depth,
            n_eval_rows,
            time_1t_ms,
            time_nt_ms,
            us_per_row_1t: us_1t,
            us_per_row_nt: us_nt,
            rows_per_sec_nt: safe_ratio(n_eval_rows as f64 * 1_000.0, time_nt_ms),
            scaling_speedup: safe_ratio(time_1t_ms, time_nt_ms),
            max_symmetry_err: max_sym_err,
            max_efficiency_err: max_eff_err,
            zero_ulp_1t_vs_nt: zero_ulp,
        });
    }
    Ok(entries)
}

/// Builds a deterministic well-conditioned synthetic [`TreeEnsemble`] whose trees have exact
/// `max_depth == target_depth` (`> 64`) and valid positive cover stats to exercise
/// `eval_tree_linear_dynamic` (`C3` guard).
fn build_deep_dynamic_shap_ensemble(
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

fn run_shap_deep_linear_suite(
    scale: V02Scale,
    repeats: usize,
    seed: u64,
    pool_1t: &ThreadPool,
    pool_nt: &ThreadPool,
) -> arborsum::Result<Vec<V02ShapDeepLinearEntry>> {
    let (depths, n_features, n_trees, n_eval_rows): (&[u32], usize, usize, usize) = match scale {
        V02Scale::Smoke => (&[72], 16, 4, 16),
        V02Scale::Standard => (&[72, 96], 32, 8, 64),
        V02Scale::Full => (&[72, 96], 32, 16, 128),
    };
    let warmups = usize::from(scale != V02Scale::Smoke);

    let mut entries = Vec::with_capacity(depths.len());
    for &depth in depths {
        let ensemble = build_deep_dynamic_shap_ensemble(
            n_features,
            n_trees,
            depth,
            seed ^ u64::from(depth) ^ 0x54D6_0001,
        )?;
        let explainer = TreeShapExplainer::from_ensemble(&ensemble)?;

        let eval_data = generate_dense_data(
            n_eval_rows,
            n_features,
            seed ^ u64::from(depth) ^ 0x54D6_0002,
        );
        let eval_view = RowMajorView::try_new(&eval_data.row_major_f32, n_eval_rows, n_features)?;
        let eval_block = RowBlockView::from(eval_view);

        let stride = n_features + 1;
        let buf_len = n_eval_rows * stride;
        let mut out_1t = vec![0.0_f64; buf_len];
        let mut out_nt = vec![0.0_f64; buf_len];
        let mut ws_1t = explainer.allocate_workspace(pool_1t.num_threads())?;
        let mut ws_nt = explainer.allocate_workspace(pool_nt.num_threads())?;

        let time_1t_ms = time_median_ms(warmups, repeats, || {
            explainer.explain_block_with_workspace_into(
                eval_block,
                &mut out_1t,
                &mut ws_1t,
                pool_1t,
            )?;
            black_box(&out_1t);
            Ok(())
        })?;
        let time_nt_ms = time_median_ms(warmups, repeats, || {
            explainer.explain_block_with_workspace_into(
                eval_block,
                &mut out_nt,
                &mut ws_nt,
                pool_nt,
            )?;
            black_box(&out_nt);
            Ok(())
        })?;

        let zero_ulp =
            assert_f64_slice_bit_exact("v02_bench::shap_deep_linear", &out_1t, &out_nt).is_ok();

        let mut raw_preds = vec![0.0_f64; n_eval_rows];
        ensemble.predict_row_major_f32_seq_into(eval_view, false, &mut raw_preds)?;
        let mut max_eff_err = 0.0_f64;
        for (r, &raw_pred) in raw_preds.iter().enumerate() {
            let row_slice = &out_nt[r * stride..(r + 1) * stride];
            let sum_all = neumaier_sum(row_slice)?;
            let eff_err = (sum_all - raw_pred).abs();
            if eff_err > max_eff_err {
                max_eff_err = eff_err;
            }
        }

        let us_1t = (time_1t_ms * 1_000.0) / (n_eval_rows as f64);
        let us_nt = (time_nt_ms * 1_000.0) / (n_eval_rows as f64);
        entries.push(V02ShapDeepLinearEntry {
            n_features,
            n_trees: ensemble.num_trees(),
            max_depth: ensemble.max_depth(),
            n_eval_rows,
            time_1t_ms,
            time_nt_ms,
            us_per_row_1t: us_1t,
            us_per_row_nt: us_nt,
            rows_per_sec_nt: safe_ratio(n_eval_rows as f64 * 1_000.0, time_nt_ms),
            scaling_speedup: safe_ratio(time_1t_ms, time_nt_ms),
            max_efficiency_err: max_eff_err,
            zero_ulp_1t_vs_nt: zero_ulp,
        });
    }
    Ok(entries)
}

// ============================================================================
// Public Entrypoint & Markdown Renderer
// ============================================================================

/// Executes the Tier-A `v0.2.1` regression benchmark suite and returns a structured report.
pub fn run_v02_bench(cfg: &V02BenchConfig) -> arborsum::Result<V02BenchReport> {
    let topology = CpuTopology::detect();
    let effective_threads = cfg.validate(&topology)?;
    let effective_scale = cfg.effective_scale();
    let repeats = cfg.effective_repeats();

    let pool_1t = ThreadPool::with_spin_iters(1, cfg.spin_iters)?;
    let pool_nt = ThreadPool::with_spin_iters(effective_threads, cfg.spin_iters)?;

    let binning = if cfg.suite.includes_binning() {
        Some(run_binning_suite(
            effective_scale,
            repeats,
            cfg.seed,
            &pool_1t,
            &pool_nt,
        )?)
    } else {
        None
    };

    let kernels = if cfg.suite.includes_kernels() {
        Some(run_kernels_suite(
            effective_scale,
            repeats,
            cfg.seed,
            &pool_1t,
            &pool_nt,
        )?)
    } else {
        None
    };

    let gbdt = if cfg.suite.includes_gbdt() {
        Some(run_gbdt_suite(
            effective_scale,
            repeats,
            cfg.seed,
            &pool_1t,
            &pool_nt,
        )?)
    } else {
        None
    };

    let forest = if cfg.suite.includes_forest() {
        Some(run_forest_suite(
            effective_scale,
            repeats,
            cfg.seed,
            &pool_1t,
            &pool_nt,
        )?)
    } else {
        None
    };

    let shap_interactions = if cfg.suite.includes_shap() {
        run_shap_suite(effective_scale, repeats, cfg.seed, &pool_1t, &pool_nt)?
    } else {
        Vec::new()
    };

    let shap_deep_linear = if cfg.suite.includes_shap() {
        run_shap_deep_linear_suite(effective_scale, repeats, cfg.seed, &pool_1t, &pool_nt)?
    } else {
        Vec::new()
    };

    let shap_v03_oblivious = if cfg.suite.includes_shap() {
        run_shap_v03_oblivious_suite(effective_scale, repeats, cfg.seed, &pool_1t, &pool_nt)?
    } else {
        Vec::new()
    };

    Ok(V02BenchReport {
        arborsum_version: arborsum::VERSION.to_string(),
        suite: cfg.suite.slug().to_string(),
        scale: effective_scale.slug().to_string(),
        smoke: cfg.is_smoke(),
        effective_threads,
        repeats,
        spin_iters: cfg.spin_iters,
        seed: cfg.seed,
        avx2_available: is_avx2_available(),
        topology: TopologySummary::from_topology(&topology),
        environment: RunEnvironment::detect(&topology),
        binning,
        kernels,
        gbdt,
        forest,
        shap_interactions,
        shap_deep_linear,
        shap_v03_oblivious,
    })
}

fn run_shap_v03_oblivious_suite(
    scale: V02Scale,
    repeats: usize,
    seed: u64,
    pool_1t: &ThreadPool,
    pool_nt: &ThreadPool,
) -> arborsum::Result<Vec<V02ShapObliviousEntry>> {
    let warmups = usize::from(scale != V02Scale::Smoke);
    let (n_train, n_eval, n_cols, n_trees) = match scale {
        V02Scale::Smoke => (400usize, 32usize, 10usize, 8u32),
        V02Scale::Standard => (4_000usize, 256usize, 16usize, 32u32),
        V02Scale::Full => (6_000usize, 512usize, 20usize, 48u32),
    };
    let n_threads = pool_nt.num_threads();
    let tr_data = generate_dense_data(n_train, n_cols, seed ^ 0x54A9_0301);
    let ev_data = generate_dense_data(n_eval, n_cols, seed ^ 0x54A9_0302);
    let rm_tr = RowMajorView::try_new(&tr_data.row_major_f32, n_train, n_cols)?;
    let rm_ev = RowMajorView::try_new(&ev_data.row_major_f32, n_eval, n_cols)?;
    let ev_block = RowBlockView::from(rm_ev);

    let mut y_mc7 = vec![0.0_f32; n_train];
    for r in 0..n_train {
        let y = f64::from(tr_data.y_reg_f32[r]);
        y_mc7[r] = ((((y + 4.5) / 9.0).clamp(0.0, 0.9999) * 7.0).floor() as u32) as f32;
    }

    let cases: [(&str, BoostingConfig, &[f32]); 3] = [
        (
            "oblivious-d6-scalar",
            BoostingConfig::l2()
                .with_oblivious(6)
                .with_n_estimators(n_trees)
                .with_learning_rate(0.1)
                .with_min_child_samples(8)
                .with_deterministic(true)
                .with_seed(seed ^ 0x54A9_0311)
                .with_threads(n_threads),
            &tr_data.y_reg_f32,
        ),
        (
            "oblivious-d6-vl-mc7",
            BoostingConfig::multiclass(7)
                .with_oblivious(6)
                .with_multi_output_strategy(MultiOutputStrategy::VectorLeaf)
                .with_n_estimators(n_trees)
                .with_learning_rate(0.1)
                .with_min_child_samples(8)
                .with_deterministic(true)
                .with_seed(seed ^ 0x54A9_0312)
                .with_threads(n_threads),
            &y_mc7,
        ),
        (
            "flattree-vl-mc7",
            BoostingConfig::multiclass(7)
                .with_leaf_wise(31, Some(6))
                .with_multi_output_strategy(MultiOutputStrategy::VectorLeaf)
                .with_n_estimators(n_trees)
                .with_learning_rate(0.1)
                .with_min_child_samples(8)
                .with_deterministic(true)
                .with_seed(seed ^ 0x54A9_0313)
                .with_threads(n_threads),
            &y_mc7,
        ),
    ];

    let mut entries = Vec::with_capacity(cases.len());
    let stride = n_cols + 1;
    for (case_id, cfg, y_tr) in cases {
        let model = GbdtBooster::new(cfg)?.fit_row_major_f32(rm_tr, y_tr)?;
        let ens = model.ensemble();
        let k_out = ens.num_outputs();
        let exp_lin = TreeShapExplainer::new(
            ens,
            TreeShapConfig {
                algorithm: TreeShapAlgorithm::Linear,
                cover_source: CoverSource::Auto,
                parallelism: ParallelismConfig::default(),
            },
        )?;
        let exp_pd = TreeShapExplainer::new(
            ens,
            TreeShapConfig {
                algorithm: TreeShapAlgorithm::PathDependent,
                cover_source: CoverSource::Auto,
                parallelism: ParallelismConfig::default(),
            },
        )?;
        let buf_len = ShapOutputLayout {
            n_rows: n_eval,
            n_features: n_cols,
        }
        .checked_multi_output_buffer_len(k_out)?;
        let mut out_1t = vec![0.0_f64; buf_len];
        let mut out_nt = vec![0.0_f64; buf_len];
        let mut out_pd = vec![0.0_f64; buf_len];

        let time_1t_ms = time_median_ms(warmups, repeats, || {
            exp_lin.explain_block_into(ev_block, &mut out_1t, pool_1t)?;
            black_box(&out_1t);
            Ok(())
        })?;
        let time_nt_ms = time_median_ms(warmups, repeats, || {
            exp_lin.explain_block_into(ev_block, &mut out_nt, pool_nt)?;
            black_box(&out_nt);
            Ok(())
        })?;
        exp_pd.explain_block_into(ev_block, &mut out_pd, pool_nt)?;

        let zero_ulp = assert_f64_slice_bit_exact("v02_bench::shap_v03", &out_1t, &out_nt).is_ok();
        let mut max_lin_vs_pd_err = 0.0_f64;
        for (&a, &b) in out_nt.iter().zip(&out_pd) {
            max_lin_vs_pd_err = max_lin_vs_pd_err.max((a - b).abs());
        }
        let mut raw_preds = vec![0.0_f64; n_eval * k_out];
        ens.predict_block_seq_into(ev_block, true, &mut raw_preds)?;
        let mut max_eff_err = 0.0_f64;
        for r in 0..n_eval {
            for k in 0..k_out {
                let base = (r * k_out + k) * stride;
                let sum_k = neumaier_sum(&out_nt[base..base + stride])?;
                max_eff_err = max_eff_err.max((sum_k - raw_preds[r * k_out + k]).abs());
            }
        }
        entries.push(V02ShapObliviousEntry {
            case_id: case_id.to_string(),
            n_features: n_cols,
            n_trees: ens.num_trees(),
            max_depth: ens.max_depth(),
            num_outputs: k_out,
            n_eval_rows: n_eval,
            time_1t_ms,
            time_nt_ms,
            us_per_row_1t: (time_1t_ms * 1_000.0) / (n_eval as f64),
            us_per_row_nt: (time_nt_ms * 1_000.0) / (n_eval as f64),
            rows_per_sec_nt: safe_ratio(n_eval as f64 * 1_000.0, time_nt_ms),
            scaling_speedup: safe_ratio(time_1t_ms, time_nt_ms),
            max_efficiency_err: max_eff_err,
            max_lin_vs_pd_err,
            zero_ulp_1t_vs_nt: zero_ulp,
        });
    }
    Ok(entries)
}

fn render_micro_batch_table(out: &mut String, entries: &[V02MicroBatchEntry]) {
    let _ = writeln!(
        out,
        "| Surface | Batch `B` | Trees | `seq_into` (us) | Pool 1T (us) | Pool NT (us) | `seq` Mrows/s | `NT` Mrows/s | `NT/seq` Ratio | 0-ULP |"
    );
    let _ = writeln!(
        out,
        "| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | :---: |"
    );
    for e in entries {
        let _ = writeln!(
            out,
            "| `{}` | {} | {} | {:.2} | {:.2} | {:.2} | {:.2} | {:.2} | {:.2}x | {} |",
            e.surface,
            e.batch_size,
            e.num_trees,
            e.seq_us,
            e.pool_1t_us,
            e.pool_nt_us,
            e.seq_mrows_per_sec,
            e.pool_nt_mrows_per_sec,
            e.seq_vs_nt_speedup,
            if e.zero_ulp_exact { "PASS" } else { "FAIL" }
        );
    }
    out.push('\n');
}

/// Renders a [`V02BenchReport`] as GitHub-Flavored Markdown tables.
#[must_use]
pub fn render_v02_bench_markdown(report: &V02BenchReport) -> String {
    let mut out = String::new();
    let _ = writeln!(
        out,
        "# ArborSum Tier-A v0.2.1 Regression Benchmarks (v{})\n",
        report.arborsum_version
    );
    append_environment_markdown(&mut out, &report.environment);
    let _ = writeln!(
        out,
        "- **Config:** suite=`{}`, scale=`{}`, smoke=`{}`, threads=`{}`, repeats=`{}`, spin_iters=`{}`, seed=`{}`, avx2=`{}`\n",
        report.suite,
        report.scale,
        report.smoke,
        report.effective_threads,
        report.repeats,
        report.spin_iters,
        report.seed,
        report.avx2_available,
    );

    if let Some(bin) = &report.binning {
        let _ = writeln!(out, "## Suite 1: Data/Binning (`push_pass1` 1T & NT)\n");
        let _ = writeln!(
            out,
            "- **Packed vs Strided `ColMajorView` 1T ratio:** `f32` = **{:.3}x**, `f64` = **{:.3}x** (`<= 1.05x` guards against Issue #9)\n",
            bin.col_f32_packed_vs_strided_1t_ratio, bin.col_f64_packed_vs_strided_1t_ratio
        );
        let _ = writeln!(
            out,
            "| View | Shape | Stride | 1T (ms) | NT (ms) | 1T Mcells/s | NT Mcells/s | Scaling | Exact |"
        );
        let _ = writeln!(
            out,
            "| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | :---: |"
        );
        for e in &bin.entries {
            let stride = e
                .col_stride
                .map_or_else(|| "-".to_string(), |s| s.to_string());
            let _ = writeln!(
                out,
                "| `{}` | {} x {} | {} | {:.3} | {:.3} | {:.1} | {:.1} | {:.2}x | {} |",
                e.view,
                e.n_rows,
                e.n_cols,
                stride,
                e.time_1t_ms,
                e.time_nt_ms,
                e.mcells_per_sec_1t,
                e.mcells_per_sec_nt,
                e.scaling_speedup,
                if e.counts_exact { "PASS" } else { "FAIL" }
            );
        }
        out.push('\n');
    }

    if let Some(k) = &report.kernels {
        let _ = writeln!(out, "## Suite 2: Core Kernels (1T & NT)\n");

        let _ = writeln!(out, "### 2a. `scan_unconstrained_numerical_split`\n");
        let _ = writeln!(
            out,
            "| `k_fin` | Features | Scalar 1T (ns/feat) | Fast 1T (ns/feat) | Fast NT (ns/feat) | Fast Backend | SIMD 1T | Scaling | 0-ULP |"
        );
        let _ = writeln!(
            out,
            "| ---: | ---: | ---: | ---: | ---: | :--- | ---: | ---: | :---: |"
        );
        for e in &k.split_scan {
            let _ = writeln!(
                out,
                "| {} | {} | {:.1} | {:.1} | {:.1} | `{}` | {:.2}x | {:.2}x | {} |",
                e.k_fin,
                e.n_features,
                e.scalar_1t_ns_per_feat,
                e.fast_1t_ns_per_feat,
                e.fast_nt_ns_per_feat,
                e.fast_backend,
                e.simd_speedup_1t,
                e.scaling_speedup,
                if e.zero_ulp_scalar_vs_fast {
                    "PASS"
                } else {
                    "FAIL"
                }
            );
        }
        out.push('\n');

        let _ = writeln!(
            out,
            "### 2b. `*_f64` & Deterministic Histogram Kernels (`det_block` / `det_multi_block`)\n"
        );
        let _ = writeln!(
            out,
            "| Kernel | Prec | Rows x Cols | 1T (ms) | NT (ms) | 1T Mrows/s | NT Mrows/s | Scaling | f64/f32 1T | Parity |"
        );
        let _ = writeln!(
            out,
            "| :--- | :---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | :---: |"
        );
        for e in &k.histograms {
            let ratio = e
                .f64_vs_f32_1t_ratio
                .map_or_else(|| "-".to_string(), |r| format!("{r:.2}x"));
            let _ = writeln!(
                out,
                "| `{}` | `{}` | {} x {} | {:.3} | {:.3} | {:.1} | {:.1} | {:.2}x | {} | {} |",
                e.kernel,
                e.precision,
                e.n_rows,
                e.n_cols,
                e.time_1t_ms,
                e.time_nt_ms,
                e.mrows_per_sec_1t,
                e.mrows_per_sec_nt,
                e.scaling_speedup,
                ratio,
                if e.parity_ok { "PASS" } else { "FAIL" }
            );
        }
        out.push('\n');

        let _ = writeln!(
            out,
            "### 2c. `FlatTree::predict_leaf_*` & `visit_leaf_block_seq`\n"
        );
        let _ = writeln!(
            out,
            "| Method | Rows | Time (ms) | ns/row | Mrows/s | Leaf IDs Exact |"
        );
        let _ = writeln!(out, "| :--- | ---: | ---: | ---: | ---: | :---: |");
        for e in &k.leaf_predict {
            let _ = writeln!(
                out,
                "| `{}` | {} | {:.3} | {:.1} | {:.2} | {} |",
                e.method,
                e.n_rows,
                e.time_ms,
                e.ns_per_row,
                e.mrows_per_sec,
                if e.leaf_ids_exact { "PASS" } else { "FAIL" }
            );
        }
        out.push('\n');

        let _ = writeln!(
            out,
            "### 2d. `TreeEnsemble::*_seq_into` vs Parallel Micro-Batch Sweep\n"
        );
        render_micro_batch_table(&mut out, &k.micro_batch);

        if !k.col_major_predict.is_empty() {
            let _ = writeln!(
                out,
                "### 2e. Large-Batch `TreeEnsemble::predict_block_into` (`RowMajor` & `ColMajor` Packed/Strided)\n"
            );
            let _ = writeln!(
                out,
                "| View | Shape | Trees | Stride | 1T (ms) | NT (ms) | 1T Mrows/s | NT Mrows/s | Scaling | 0-ULP |"
            );
            let _ = writeln!(
                out,
                "| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | :---: |"
            );
            for e in &k.col_major_predict {
                let stride = e
                    .col_stride
                    .map_or_else(|| "-".to_string(), |s| s.to_string());
                let _ = writeln!(
                    out,
                    "| `{}` | {} x {} | {} | {} | {:.3} | {:.3} | {:.2} | {:.2} | {:.2}x | {} |",
                    e.view,
                    e.n_rows,
                    e.n_cols,
                    e.num_trees,
                    stride,
                    e.time_1t_ms,
                    e.time_nt_ms,
                    e.mrows_per_sec_1t,
                    e.mrows_per_sec_nt,
                    e.scaling_speedup,
                    if e.zero_ulp_exact { "PASS" } else { "FAIL" }
                );
            }
            out.push('\n');
        }

        if !k.math_kernels.is_empty() {
            let _ = writeln!(
                out,
                "### 2f. Elementary Math Kernels (`kernels::math`: Scalar vs SIMD)\n"
            );
            let _ = writeln!(
                out,
                "| Kernel | N | Backend | Scalar 1T (ms) | Fast 1T (ms) | Fast NT (ms) | 1T Mvals/s | NT Mvals/s | SIMD | Scaling | 0-ULP (S==F / 1T==NT) |"
            );
            let _ = writeln!(
                out,
                "| :--- | ---: | :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | :---: |"
            );
            for e in &k.math_kernels {
                let parity = if e.zero_ulp_scalar_vs_fast && e.zero_ulp_1t_vs_nt {
                    "PASS"
                } else {
                    "FAIL"
                };
                let _ = writeln!(
                    out,
                    "| `{}` | {} | `{}` | {:.3} | {:.3} | {:.3} | {:.2} | {:.2} | {:.2}x | {:.2}x | {} |",
                    e.kernel,
                    e.n_elems,
                    e.fast_backend,
                    e.scalar_1t_ms,
                    e.fast_1t_ms,
                    e.fast_nt_ms,
                    e.mvals_per_sec_1t,
                    e.mvals_per_sec_nt,
                    e.simd_speedup_1t,
                    e.scaling_speedup,
                    parity
                );
            }
            out.push('\n');
        }
    }

    if let Some(g) = &report.gbdt {
        let _ = writeln!(out, "## Suite 3: GBDT (1T & NT)\n");
        let _ = writeln!(
            out,
            "| Case | Shape | Trees | 1T (ms) | NT (ms) | Scaling | 0-ULP | Detail |"
        );
        let _ = writeln!(
            out,
            "| :--- | ---: | ---: | ---: | ---: | ---: | :---: | :--- |"
        );
        for e in &g.training {
            let _ = writeln!(
                out,
                "| `{}` | {} x {} | {} | {:.2} | {:.2} | {:.2}x | {} | {} |",
                e.case_id,
                e.n_rows,
                e.n_cols,
                e.num_trees,
                e.fit_1t_ms,
                e.fit_nt_ms,
                e.scaling_speedup,
                if e.zero_ulp_1t_vs_nt { "PASS" } else { "FAIL" },
                e.detail
            );
        }
        out.push('\n');
        let _ = writeln!(
            out,
            "### 3b. `GbdtModel::*_seq_into` Micro-Batch Predict Sweep\n"
        );
        render_micro_batch_table(&mut out, &g.micro_batch);

        if !g.v03_training.is_empty() {
            let _ = writeln!(
                out,
                "### 3c. `v0.3` GBDT Training (`Oblivious`, `VectorLeaf`, New Objectives, `fit_continue`)\n"
            );
            let _ = writeln!(
                out,
                "| Case | Shape | Trees | 1T (ms) | NT (ms) | Scaling | 0-ULP | Detail |"
            );
            let _ = writeln!(
                out,
                "| :--- | ---: | ---: | ---: | ---: | ---: | :---: | :--- |"
            );
            for e in &g.v03_training {
                let _ = writeln!(
                    out,
                    "| `{}` | {} x {} | {} | {:.2} | {:.2} | {:.2}x | {} | {} |",
                    e.case_id,
                    e.n_rows,
                    e.n_cols,
                    e.num_trees,
                    e.fit_1t_ms,
                    e.fit_nt_ms,
                    e.scaling_speedup,
                    if e.zero_ulp_1t_vs_nt { "PASS" } else { "FAIL" },
                    e.detail
                );
            }
            out.push('\n');
        }

        if !g.v03_predict.is_empty() {
            let _ = writeln!(
                out,
                "### 3d. `v0.3` Oblivious, Vector-Leaf, Leaf-Matrix & Range Inference (`1T` & `NT`)\n"
            );
            let _ = writeln!(
                out,
                "| Case | View | Shape | Trees | `K` | 1T (ms) | NT (ms) | 1T Mrows/s | NT Mrows/s | Scaling | vs Flat 1T | vs Flat NT | 0-ULP |"
            );
            let _ = writeln!(
                out,
                "| :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | :---: |"
            );
            for e in &g.v03_predict {
                let s1 = e
                    .speedup_vs_flat_1t
                    .map_or_else(|| "-".to_string(), |v| format!("{v:.2}x"));
                let snt = e
                    .speedup_vs_flat_nt
                    .map_or_else(|| "-".to_string(), |v| format!("{v:.2}x"));
                let _ = writeln!(
                    out,
                    "| `{}` | `{}` | {} x {} | {} | {} | {:.3} | {:.3} | {:.2} | {:.2} | {:.2}x | {} | {} | {} |",
                    e.case_id,
                    e.view,
                    e.n_rows,
                    e.n_cols,
                    e.num_trees,
                    e.num_outputs,
                    e.time_1t_ms,
                    e.time_nt_ms,
                    e.mrows_per_sec_1t,
                    e.mrows_per_sec_nt,
                    e.scaling_speedup,
                    s1,
                    snt,
                    if e.zero_ulp_exact { "PASS" } else { "FAIL" }
                );
            }
            out.push('\n');
        }
    }

    if let Some(f) = &report.forest {
        let _ = writeln!(out, "## Suite 4: Forest (1T & NT)\n");
        let _ = writeln!(
            out,
            "| Case | Shape | Trees | 1T (ms) | NT (ms) | Scaling | 0-ULP | Detail |"
        );
        let _ = writeln!(
            out,
            "| :--- | ---: | ---: | ---: | ---: | ---: | :---: | :--- |"
        );
        for e in &f.training {
            let _ = writeln!(
                out,
                "| `{}` | {} x {} | {} | {:.2} | {:.2} | {:.2}x | {} | {} |",
                e.case_id,
                e.n_rows,
                e.n_cols,
                e.num_trees,
                e.fit_1t_ms,
                e.fit_nt_ms,
                e.scaling_speedup,
                if e.zero_ulp_1t_vs_nt { "PASS" } else { "FAIL" },
                e.detail
            );
        }
        out.push('\n');

        if let Some(kw) = &f.kernel_weights {
            let _ = writeln!(
                out,
                "### 4b. `ForestLeafMembership` + `SparseKernelWeights` Extraction\n"
            );
            let _ = writeln!(
                out,
                "| Model | Train x Query | Leaves | Mem NNZ | Weights NNZ | 1T seq (ms) | NT pool (ms) | NT kq/s | Scaling | Max RowSum Err | 0-ULP |"
            );
            let _ = writeln!(
                out,
                "| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | :---: |"
            );
            let _ = writeln!(
                out,
                "| `{}` | {} x {} | {} | {} | {} | {:.2} | {:.2} | {:.1} | {:.2}x | {:.2e} | {} |\n",
                kw.model_id,
                kw.n_train_rows,
                kw.n_query_rows,
                kw.total_leaves,
                kw.membership_nnz,
                kw.weights_nnz,
                kw.time_1t_ms,
                kw.time_nt_ms,
                kw.kqueries_per_sec_nt,
                kw.scaling_speedup,
                kw.max_row_sum_err,
                if kw.zero_ulp_1t_vs_nt { "PASS" } else { "FAIL" }
            );
        }

        let _ = writeln!(
            out,
            "### 4c. Forest `*_seq_into` Micro-Batch Predict Sweep\n"
        );
        render_micro_batch_table(&mut out, &f.micro_batch);

        if !f.multiclass_missing.is_empty() {
            let _ = writeln!(
                out,
                "### 4d. Multiclass Histogram RF/ET with `~18%` `NaN` & OOB (`K = 7`)\n"
            );
            let _ = writeln!(
                out,
                "| Case | Shape | Trees | 1T (ms) | NT (ms) | Scaling | 0-ULP | Detail |"
            );
            let _ = writeln!(
                out,
                "| :--- | ---: | ---: | ---: | ---: | ---: | :---: | :--- |"
            );
            for e in &f.multiclass_missing {
                let _ = writeln!(
                    out,
                    "| `{}` | {} x {} | {} | {:.2} | {:.2} | {:.2}x | {} | {} |",
                    e.case_id,
                    e.n_rows,
                    e.n_cols,
                    e.num_trees,
                    e.fit_1t_ms,
                    e.fit_nt_ms,
                    e.scaling_speedup,
                    if e.zero_ulp_1t_vs_nt { "PASS" } else { "FAIL" },
                    e.detail
                );
            }
            out.push('\n');
        }

        if !f.deep_predict.is_empty() {
            let _ = writeln!(out, "### 4e. Deep `d12` Forest Predict (`E1` Guard)\n");
            let _ = writeln!(
                out,
                "| View | Shape | Trees | Depth | Mean Leaves | 1T (ms) | NT (ms) | 1T Mrows/s | NT Mrows/s | Scaling | 0-ULP |"
            );
            let _ = writeln!(
                out,
                "| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | :---: |"
            );
            for e in &f.deep_predict {
                let _ = writeln!(
                    out,
                    "| `{}` | {} x {} | {} | {} | {:.1} | {:.3} | {:.3} | {:.2} | {:.2} | {:.2}x | {} |",
                    e.view,
                    e.n_rows,
                    e.n_cols,
                    e.num_trees,
                    e.actual_max_depth,
                    e.mean_leaves_per_tree,
                    e.time_1t_ms,
                    e.time_nt_ms,
                    e.mrows_per_sec_1t,
                    e.mrows_per_sec_nt,
                    e.scaling_speedup,
                    if e.zero_ulp_exact { "PASS" } else { "FAIL" }
                );
            }
            out.push('\n');
        }

        if !f.v03_training.is_empty() {
            let _ = writeln!(
                out,
                "### 4f. `v0.3` Forest Substrate (`Exact ExtraTrees`, `HistogramCustomForestBuilder`, `Clustered` + `TreeGroupProvenance`)\n"
            );
            let _ = writeln!(
                out,
                "| Case | Shape | Trees | 1T (ms) | NT (ms) | Scaling | 0-ULP | Detail |"
            );
            let _ = writeln!(
                out,
                "| :--- | ---: | ---: | ---: | ---: | ---: | :---: | :--- |"
            );
            for e in &f.v03_training {
                let _ = writeln!(
                    out,
                    "| `{}` | {} x {} | {} | {:.2} | {:.2} | {:.2}x | {} | {} |",
                    e.case_id,
                    e.n_rows,
                    e.n_cols,
                    e.num_trees,
                    e.fit_1t_ms,
                    e.fit_nt_ms,
                    e.scaling_speedup,
                    if e.zero_ulp_1t_vs_nt { "PASS" } else { "FAIL" },
                    e.detail
                );
            }
            out.push('\n');
        }

        if let Some(wq) = &f.v03_weighted_quantiles {
            let _ = writeln!(
                out,
                "### 4g. `v0.3` `SparseKernelWeights::weighted_quantiles_into` (`1T` & `NT`)\n"
            );
            let _ = writeln!(
                out,
                "| Queries | Alphas | Weights NNZ | 1T seq (ms) | NT pool (ms) | NT kq/s | Scaling | 0-ULP |"
            );
            let _ = writeln!(
                out,
                "| ---: | ---: | ---: | ---: | ---: | ---: | ---: | :---: |"
            );
            let _ = writeln!(
                out,
                "| {} | {} | {} | {:.3} | {:.3} | {:.1} | {:.2}x | {} |\n",
                wq.n_query_rows,
                wq.n_alphas,
                wq.weights_nnz,
                wq.time_1t_ms,
                wq.time_nt_ms,
                wq.kqueries_per_sec_nt,
                wq.scaling_speedup,
                if wq.zero_ulp_1t_vs_nt { "PASS" } else { "FAIL" }
            );
        }
    }

    if !report.shap_interactions.is_empty()
        || !report.shap_deep_linear.is_empty()
        || !report.shap_v03_oblivious.is_empty()
    {
        let _ = writeln!(
            out,
            "## Suite 5: SHAP (`explain_interactions_block_into` & Deep `d>64` Dynamic LinearSHAP)\n"
        );
        if !report.shap_interactions.is_empty() {
            let _ = writeln!(out, "### 5a. `explain_interactions_block_into` (1T & NT)\n");
            let _ = writeln!(
                out,
                "| Features `P` | Trees | Depth | Rows | 1T (ms) | NT (ms) | 1T us/row | NT us/row | NT rows/s | Scaling | Sym Err | Eff Err | 0-ULP |"
            );
            let _ = writeln!(
                out,
                "| ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | :---: |"
            );
            for e in &report.shap_interactions {
                let _ = writeln!(
                    out,
                    "| {} | {} | {} | {} | {:.2} | {:.2} | {:.1} | {:.1} | {:.1} | {:.2}x | {:.2e} | {:.2e} | {} |",
                    e.n_features,
                    e.n_trees,
                    e.max_depth,
                    e.n_eval_rows,
                    e.time_1t_ms,
                    e.time_nt_ms,
                    e.us_per_row_1t,
                    e.us_per_row_nt,
                    e.rows_per_sec_nt,
                    e.scaling_speedup,
                    e.max_symmetry_err,
                    e.max_efficiency_err,
                    if e.zero_ulp_1t_vs_nt { "PASS" } else { "FAIL" }
                );
            }
            out.push('\n');
        }
        if !report.shap_deep_linear.is_empty() {
            let _ = writeln!(
                out,
                "### 5b. Deep `max_depth > 64` Dynamic LinearSHAP (`C3` Guard)\n"
            );
            let _ = writeln!(
                out,
                "| Features `P` | Trees | Depth | Rows | 1T (ms) | NT (ms) | 1T us/row | NT us/row | NT rows/s | Scaling | Eff Err | 0-ULP |"
            );
            let _ = writeln!(
                out,
                "| ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | :---: |"
            );
            for e in &report.shap_deep_linear {
                let _ = writeln!(
                    out,
                    "| {} | {} | {} | {} | {:.2} | {:.2} | {:.1} | {:.1} | {:.1} | {:.2}x | {:.2e} | {} |",
                    e.n_features,
                    e.n_trees,
                    e.max_depth,
                    e.n_eval_rows,
                    e.time_1t_ms,
                    e.time_nt_ms,
                    e.us_per_row_1t,
                    e.us_per_row_nt,
                    e.rows_per_sec_nt,
                    e.scaling_speedup,
                    e.max_efficiency_err,
                    if e.zero_ulp_1t_vs_nt { "PASS" } else { "FAIL" }
                );
            }
            out.push('\n');
        }
        if !report.shap_v03_oblivious.is_empty() {
            let _ = writeln!(
                out,
                "### 5c. `v0.3` Oblivious & Vector-Leaf TreeSHAP (`1T` & `NT`)\n"
            );
            let _ = writeln!(
                out,
                "| Case | `P` | Trees | Depth | `K` | Rows | 1T (ms) | NT (ms) | 1T us/row | NT us/row | Scaling | Eff Err | Lin vs PD | 0-ULP |"
            );
            let _ = writeln!(
                out,
                "| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | :---: |"
            );
            for e in &report.shap_v03_oblivious {
                let _ = writeln!(
                    out,
                    "| `{}` | {} | {} | {} | {} | {} | {:.2} | {:.2} | {:.1} | {:.1} | {:.2}x | {:.2e} | {:.2e} | {} |",
                    e.case_id,
                    e.n_features,
                    e.n_trees,
                    e.max_depth,
                    e.num_outputs,
                    e.n_eval_rows,
                    e.time_1t_ms,
                    e.time_nt_ms,
                    e.us_per_row_1t,
                    e.us_per_row_nt,
                    e.scaling_speedup,
                    e.max_efficiency_err,
                    e.max_lin_vs_pd_err,
                    if e.zero_ulp_1t_vs_nt { "PASS" } else { "FAIL" }
                );
            }
            out.push('\n');
        }
    }

    out
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn m2_regression_guards_smoke_zero_ulp_and_markdown_roundtrip() {
        let report = run_v02_bench(&V02BenchConfig {
            suite: V02Suite::All,
            scale: V02Scale::Smoke,
            smoke: true,
            threads: Some(2),
            repeats: Some(1),
            ..V02BenchConfig::default()
        })
        .expect("v02 smoke run");

        // Guard (b): Large-batch ColMajorView<f32|f64> packed & strided TreeEnsemble::predict_block_into
        let k = report.kernels.as_ref().expect("kernels suite");
        assert_eq!(k.col_major_predict.len(), 6);
        for e in &k.col_major_predict {
            assert!(e.zero_ulp_exact, "col_major_predict {}", e.view);
            assert!(e.time_1t_ms.is_finite() && e.time_nt_ms.is_finite());
        }
        assert_eq!(k.math_kernels.len(), 4);
        for e in &k.math_kernels {
            assert!(e.zero_ulp_scalar_vs_fast, "math_kernels sf {}", e.kernel);
            assert!(e.zero_ulp_1t_vs_nt, "math_kernels 1nt {}", e.kernel);
            assert!(e.fast_1t_ms.is_finite() && e.fast_nt_ms.is_finite());
        }

        // Guard (a): Multiclass Histogram RF & ET with ~18% NaN & OOB (K = 7)
        let f = report.forest.as_ref().expect("forest suite");
        assert_eq!(f.multiclass_missing.len(), 2);
        assert_eq!(f.multiclass_missing[0].case_id, "rf-mc-hist-missing-oob");
        assert_eq!(f.multiclass_missing[1].case_id, "et-mc-hist-missing-oob");
        for e in &f.multiclass_missing {
            assert!(e.zero_ulp_1t_vs_nt, "multiclass_missing {}", e.case_id);
        }

        // Guard (c): Deep d12 Forest predict (E1 guard)
        assert_eq!(f.deep_predict.len(), 2);
        for e in &f.deep_predict {
            assert!(
                e.actual_max_depth > 6,
                "deep_predict {} depth={}",
                e.view,
                e.actual_max_depth
            );
            assert!(e.zero_ulp_exact, "deep_predict {}", e.view);
        }

        // Guard (d): Deep d>64 dynamic LinearSHAP (C3 guard)
        assert_eq!(report.shap_deep_linear.len(), 1);
        for e in &report.shap_deep_linear {
            assert!(e.max_depth > 64, "expected depth > 64, got {}", e.max_depth);
            assert!(e.zero_ulp_1t_vs_nt, "shap_deep_linear d={}", e.max_depth);
            assert!(
                e.max_efficiency_err < V02_SHAP_EFFICIENCY_TOL,
                "shap_deep_linear d={} eff_err={:e}",
                e.max_depth,
                e.max_efficiency_err
            );
        }

        let json = serde_json::to_string(&report).expect("serialize v02 report");
        let parsed: V02BenchReport = serde_json::from_str(&json).expect("deserialize v02 report");
        assert_eq!(parsed.shap_deep_linear.len(), 1);
        assert_eq!(
            parsed
                .forest
                .as_ref()
                .expect("forest")
                .multiclass_missing
                .len(),
            2
        );
        assert_eq!(
            parsed.forest.as_ref().expect("forest").deep_predict.len(),
            2
        );
        assert_eq!(
            parsed
                .kernels
                .as_ref()
                .expect("kernels")
                .col_major_predict
                .len(),
            6
        );

        let md = render_v02_bench_markdown(&report);
        assert!(md.contains("`col-major-f32-packed`"));
        assert!(md.contains("`col-major-f64-strided`"));
        assert!(md.contains("`rf-mc-hist-missing-oob`"));
        assert!(md.contains("`et-mc-hist-missing-oob`"));
        assert!(md.contains("### 4e. Deep `d12` Forest Predict"));
        assert!(md.contains("### 5b. Deep `max_depth > 64` Dynamic LinearSHAP"));

        // v0.3 Tier-A smoke guards across GBDT, Forest, and SHAP.
        let g = report.gbdt.as_ref().expect("gbdt suite");
        assert_eq!(g.v03_training.len(), 9);
        for e in &g.v03_training {
            assert!(e.zero_ulp_1t_vs_nt, "v03_training {}", e.case_id);
        }
        assert_eq!(g.v03_predict.len(), 16);
        for e in &g.v03_predict {
            assert!(e.zero_ulp_exact, "v03_predict {}/{}", e.case_id, e.view);
        }
        assert_eq!(f.v03_training.len(), 4);
        for e in &f.v03_training {
            assert!(e.zero_ulp_1t_vs_nt, "forest v03_training {}", e.case_id);
        }
        let wq = f
            .v03_weighted_quantiles
            .as_ref()
            .expect("v03_weighted_quantiles");
        assert!(wq.zero_ulp_1t_vs_nt);
        assert_eq!(report.shap_v03_oblivious.len(), 3);
        for e in &report.shap_v03_oblivious {
            assert!(e.zero_ulp_1t_vs_nt, "shap_v03_oblivious {}", e.case_id);
            assert!(e.max_efficiency_err < V02_SHAP_EFFICIENCY_TOL);
            assert!(e.max_lin_vs_pd_err < V02_SHAP_EFFICIENCY_TOL);
        }
        assert!(md.contains("### 3c. `v0.3` GBDT Training"));
        assert!(
            md.contains("### 3d. `v0.3` Oblivious, Vector-Leaf, Leaf-Matrix & Range Inference")
        );
        assert!(md.contains("### 4f. `v0.3` Forest Substrate"));
        assert!(md.contains("### 4g. `v0.3` `SparseKernelWeights::weighted_quantiles_into`"));
        assert!(md.contains("### 5c. `v0.3` Oblivious & Vector-Leaf TreeSHAP"));
    }
}
