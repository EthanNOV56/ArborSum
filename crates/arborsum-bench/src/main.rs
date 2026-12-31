//! Command-line entrypoint for `arborsum-bench`.

#![forbid(unsafe_code)]

use std::path::PathBuf;
use std::process::ExitCode;

use arborsum_bench::complex_bench::{
    ComplexBenchConfig, ComplexScale, DEFAULT_LOAD_SAMPLE_COUNT, DEFAULT_LOAD_SAMPLE_INTERVAL_MS,
    DEFAULT_MAX_AVG_CPU_PCT, DEFAULT_MAX_PEAK_CPU_PCT, DEFAULT_MIN_FREE_RAM_GIB,
    HostLoadThresholds, SMOKE_LOAD_SAMPLE_INTERVAL_MS, parse_scenario_filter,
    render_complex_bench_markdown, run_complex_bench,
};
use arborsum_bench::m1_bench::{
    LeafSchedule, M1BenchConfig, M1Suite, render_m1_bench_markdown, run_m1_bench,
};
use arborsum_bench::m2_bench::{
    M2BackendMode, M2BenchConfig, M2DeterminismMode, M2Scale, M2Suite, render_m2_bench_markdown,
    run_m2_bench, run_m2_perf_worker,
};
use arborsum_bench::m3_bench::{
    M3_NUMERICAL_WORKLOADS, M3BackendMode, M3BenchConfig, M3Scale, M3Suite,
    render_m3_bench_markdown, run_m3_bench, run_m3_perf_worker,
};
use arborsum_bench::m4_bench::{
    M4BackendMode, M4BenchConfig, M4OracleWorkload, M4Scale, M4Suite, render_m4_bench_markdown,
    run_m4_bench, run_m4_perf_worker,
};
use arborsum_bench::m5_bench::{
    M5BenchConfig, M5Scale, M5Suite, render_m5_bench_markdown, run_m5_bench, run_m5_perf_worker,
};
use arborsum_bench::m6_bench::{
    M6BenchConfig, M6Scale, M6Suite, render_m6_bench_markdown, run_m6_bench, run_m6_perf_worker,
};
use arborsum_bench::m7_bench::{
    M7BenchConfig, M7Scale, M7Suite, render_m7_bench_markdown, run_m7_bench, run_m7_perf_worker,
};
use arborsum_bench::oracle::{OracleCompareConfig, run_oracle_compare};
use arborsum_bench::r_rivals_bench::{
    RRivalsBenchConfig, RRivalsScale, RRivalsSuite, render_r_rivals_bench_markdown,
    run_r_rivals_bench,
};
use arborsum_bench::report::{
    render_generate_markdown, render_oracle_compare_markdown, run_generate, write_json_file,
    write_text_file,
};
use arborsum_bench::rivals_bench::{
    RivalsBenchConfig, RivalsScale, RivalsSuite, render_rivals_bench_markdown, run_rivals_bench,
};
use arborsum_bench::rivals_ext_bench::{
    RivalsExtBenchConfig, RivalsExtScale, RivalsExtSuite, render_rivals_ext_bench_markdown,
    run_rivals_ext_bench, run_rivals_ext_scale_worker,
};
use arborsum_bench::v02_bench::{
    V02BenchConfig, V02Scale, V02Suite, render_v02_bench_markdown, run_v02_bench,
};
use arborsum_core::{DEFAULT_SPIN_ITERS, Result, WorkloadKind, WorkloadScale};
use clap::{Args, Parser, Subcommand, ValueEnum};

#[derive(Debug, Parser)]
#[command(
    name = "arborsum-bench",
    version = arborsum::VERSION,
    about = "Synthetic benchmark generator and C++ differential oracle harness for ArborSum"
)]
struct Cli {
    #[command(subcommand)]
    command: Command,
}

#[derive(Debug, Subcommand)]
enum Command {
    /// Generate deterministic synthetic workloads, print checksums/throughput, and optionally write CSVs.
    Generate(GenerateArgs),
    /// Run aligned LightGBM and XGBoost (`xgb_oracle`) differential benchmarks over shared splits.
    OracleCompare(OracleCompareArgs),
    /// Run Milestone M1 parallel barrier, leaf-histogram, false-sharing, and scratch-arena micro-benchmarks.
    #[command(name = "bench-m1")]
    BenchM1(BenchM1Args),
    /// Run Milestone M2 streaming quantization and SIMD/scalar sample partitioning micro-benchmarks.
    #[command(name = "bench-m2")]
    BenchM2(BenchM2Args),
    /// Run Milestone M3 histogram micro-kernels, C++ oracle parity, and CPU inference benchmarks.
    #[command(name = "bench-m3")]
    BenchM3(BenchM3Args),
    /// Run Milestone M4 compression kernels, mode-switching crossover, and flagship C++ oracle benchmarks.
    #[command(name = "bench-m4")]
    BenchM4(BenchM4Args),
    /// Run Milestone M5 categorical parity, 7 new objectives, GOSS, constraints, and early-stopping benchmarks.
    #[command(name = "bench-m5")]
    BenchM5(BenchM5Args),
    /// Run Milestone M6 serialization, live C++ LightGBM/XGBoost interop, inference, and training sprint benchmarks.
    #[command(name = "bench-m6")]
    BenchM6(BenchM6Args),
    /// Run Milestone M7 forest ensemble, TreeSHAP depth scaling, and cross-model explainability benchmarks.
    #[command(name = "bench-m7")]
    BenchM7(BenchM7Args),
    /// Run Tier-A v0.2.1 / v0.3 regression benchmarks across Binning, Core Kernels, GBDT, Forest, and SHAP.
    #[command(name = "bench-v02")]
    BenchV02(BenchV02Args),
    /// Run Complex-Scenario Regression Suite (S1–S10) with mandatory Host-Load Pre-Flight Gate.
    #[command(name = "bench-complex")]
    BenchComplex(BenchComplexArgs),
    /// Run cross-ecosystem parity and 1T/NT speed benchmarks vs LightGBM, XGBoost, CatBoost, scikit-learn, and shap.
    #[command(name = "bench-rivals")]
    BenchRivals(BenchRivalsArgs),
    /// Run cross-ecosystem R random forest, extra-trees, and honest forest benchmarks vs `ranger` and `grf`.
    #[command(name = "bench-r-rivals")]
    BenchRRivals(BenchRRivalsArgs),
    /// Run extended rival benchmarks: 4-regime inference (ONNX/lleaves/Treelite/YDF), real datasets, and large-scale GBDT.
    #[command(name = "bench-rivals-ext")]
    BenchRivalsExt(BenchRivalsExtArgs),
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, ValueEnum)]
enum WorkloadArg {
    /// Run all five canonical workloads.
    All,
    /// Dense numerical regression with informative missingness.
    #[value(name = "dense-reg", alias = "dense-regression")]
    DenseReg,
    /// Dense numerical binary classification.
    #[value(name = "dense-bin", alias = "dense-binary")]
    DenseBin,
    /// Time-ordered streaming quantitative panel.
    #[value(name = "quant-panel", alias = "streaming-quant-panel")]
    QuantPanel,
    /// Wide sparse matrix with mutually-exclusive feature bundles.
    #[value(name = "wide-sparse", alias = "wide-sparse-efb")]
    WideSparse,
    /// Mixed Zipf-skewed categorical and numerical binary classification.
    #[value(name = "cat-rich", alias = "categorical-rich")]
    CatRich,
}

impl WorkloadArg {
    fn resolve(self) -> Vec<WorkloadKind> {
        match self {
            Self::All => WorkloadKind::ALL.to_vec(),
            Self::DenseReg => vec![WorkloadKind::DenseRegression],
            Self::DenseBin => vec![WorkloadKind::DenseBinary],
            Self::QuantPanel => vec![WorkloadKind::StreamingQuantPanel],
            Self::WideSparse => vec![WorkloadKind::WideSparseEfb],
            Self::CatRich => vec![WorkloadKind::CategoricalRich],
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, ValueEnum)]
enum ScaleArg {
    /// Fast smoke scale for CI and quick verification.
    Smoke,
    /// Medium scale for iterative benchmarking.
    Standard,
    /// Full scale for bandwidth, cache, and C++ parity benchmarks.
    Full,
}

impl From<ScaleArg> for WorkloadScale {
    fn from(value: ScaleArg) -> Self {
        match value {
            ScaleArg::Smoke => Self::Smoke,
            ScaleArg::Standard => Self::Standard,
            ScaleArg::Full => Self::Full,
        }
    }
}

impl From<ScaleArg> for M2Scale {
    fn from(value: ScaleArg) -> Self {
        match value {
            ScaleArg::Smoke => Self::Smoke,
            ScaleArg::Standard => Self::Standard,
            ScaleArg::Full => Self::Full,
        }
    }
}

impl From<ScaleArg> for M3Scale {
    fn from(value: ScaleArg) -> Self {
        match value {
            ScaleArg::Smoke => Self::Smoke,
            ScaleArg::Standard => Self::Standard,
            ScaleArg::Full => Self::Full,
        }
    }
}

impl From<ScaleArg> for M4Scale {
    fn from(value: ScaleArg) -> Self {
        match value {
            ScaleArg::Smoke => Self::Smoke,
            ScaleArg::Standard => Self::Standard,
            ScaleArg::Full => Self::Full,
        }
    }
}

impl From<ScaleArg> for M5Scale {
    fn from(value: ScaleArg) -> Self {
        match value {
            ScaleArg::Smoke => Self::Smoke,
            ScaleArg::Standard => Self::Standard,
            ScaleArg::Full => Self::Full,
        }
    }
}

impl From<ScaleArg> for M6Scale {
    fn from(value: ScaleArg) -> Self {
        match value {
            ScaleArg::Smoke => Self::Smoke,
            ScaleArg::Standard => Self::Standard,
            ScaleArg::Full => Self::Full,
        }
    }
}

impl From<ScaleArg> for M7Scale {
    fn from(value: ScaleArg) -> Self {
        match value {
            ScaleArg::Smoke => Self::Smoke,
            ScaleArg::Standard => Self::Standard,
            ScaleArg::Full => Self::Full,
        }
    }
}

impl From<ScaleArg> for V02Scale {
    fn from(value: ScaleArg) -> Self {
        match value {
            ScaleArg::Smoke => Self::Smoke,
            ScaleArg::Standard => Self::Standard,
            ScaleArg::Full => Self::Full,
        }
    }
}

impl From<ScaleArg> for RivalsScale {
    fn from(value: ScaleArg) -> Self {
        match value {
            ScaleArg::Smoke => Self::Smoke,
            ScaleArg::Standard => Self::Standard,
            ScaleArg::Full => Self::Full,
        }
    }
}

impl From<ScaleArg> for RRivalsScale {
    fn from(value: ScaleArg) -> Self {
        match value {
            ScaleArg::Smoke => Self::Smoke,
            ScaleArg::Standard => Self::Standard,
            ScaleArg::Full => Self::Full,
        }
    }
}

impl From<ScaleArg> for RivalsExtScale {
    fn from(value: ScaleArg) -> Self {
        match value {
            ScaleArg::Smoke => Self::Smoke,
            ScaleArg::Standard => Self::Standard,
            ScaleArg::Full => Self::Full,
        }
    }
}

impl From<ScaleArg> for ComplexScale {
    fn from(value: ScaleArg) -> Self {
        match value {
            ScaleArg::Smoke => Self::Smoke,
            ScaleArg::Standard => Self::Standard,
            ScaleArg::Full => Self::Full,
        }
    }
}

#[derive(Debug, Args)]
struct GenerateArgs {
    /// Canonical workload selector.
    #[arg(long, value_enum, default_value_t = WorkloadArg::All)]
    workload: WorkloadArg,
    /// Preset dataset scale tier.
    #[arg(long, value_enum, default_value_t = ScaleArg::Smoke)]
    scale: ScaleArg,
    /// Deterministic PRNG seed.
    #[arg(long, default_value_t = 42)]
    seed: u64,
    /// Optional output directory for materialized headerless CSV files.
    #[arg(long)]
    out_dir: Option<PathBuf>,
    /// Optional path to write structured JSON report.
    #[arg(long)]
    json_out: Option<PathBuf>,
}

#[derive(Debug, Args)]
struct OracleCompareArgs {
    /// Canonical workload selector.
    #[arg(long, value_enum, default_value_t = WorkloadArg::All)]
    workload: WorkloadArg,
    /// Preset dataset scale tier.
    #[arg(long, value_enum, default_value_t = ScaleArg::Smoke)]
    scale: ScaleArg,
    /// Deterministic PRNG seed for dataset generation and oracle runs.
    #[arg(long, default_value_t = 42)]
    seed: u64,
    /// Thread count passed to LightGBM and `xgb_oracle`.
    #[arg(long, default_value_t = 4)]
    threads: usize,
    /// Number of boosting iterations.
    #[arg(long, default_value_t = 50)]
    n_estimators: u32,
    /// Boosting learning rate (`eta`).
    #[arg(long, default_value_t = 0.1)]
    learning_rate: f64,
    /// Maximum leaves per tree (`num_leaves` / `max_leaves`).
    #[arg(long, default_value_t = 31)]
    num_leaves: u32,
    /// Maximum histogram bins per feature.
    #[arg(long, default_value_t = 255)]
    max_bin: u16,
    /// Optional explicit tree depth cap.
    #[arg(long)]
    max_depth: Option<u32>,
    /// LightGBM `min_data_in_leaf` (`1` matches XGBoost's hessian-only eligibility).
    #[arg(long, default_value_t = 1)]
    min_data_in_leaf: u32,
    /// Minimum child hessian sum (`min_sum_hessian_in_leaf` / `min_child_weight`).
    #[arg(long, default_value_t = 1.0)]
    min_child_weight: f64,
    /// L2 leaf weight regularization (`lambda_l2` / `reg_lambda`).
    #[arg(long, default_value_t = 1.0)]
    reg_lambda: f64,
    /// L1 leaf weight regularization (`lambda_l1` / `reg_alpha`).
    #[arg(long, default_value_t = 0.0)]
    reg_alpha: f64,
    /// Minimum split loss reduction (`min_gain_to_split` / `min_split_loss`).
    #[arg(long, default_value_t = 0.0)]
    min_split_gain: f64,
    /// Pass `deterministic=true` to LightGBM.
    #[arg(long, default_value_t = true, action = clap::ArgAction::Set)]
    deterministic: bool,
    /// Also evaluate `xgb_oracle` with `--grow-policy depthwise`.
    #[arg(long, default_value_t = false)]
    include_xgb_depthwise: bool,
    /// Optional CPU list passed to `taskset -c <LIST>` outside `perf stat` (e.g. `0`, `0-5`, `0-15`).
    #[arg(long)]
    pin_cpus: Option<String>,
    /// Optional persistent working directory for CSVs, models, and predictions.
    #[arg(long)]
    work_dir: Option<PathBuf>,
    /// Explicit path to the `lightgbm` executable (overrides `ARBORSUM_LIGHTGBM_BIN` and `PATH`).
    #[arg(long)]
    lightgbm_bin: Option<PathBuf>,
    /// Explicit path to the `xgb_oracle` executable (overrides `ARBORSUM_XGBOOST_BIN` and `PATH`).
    #[arg(long)]
    xgboost_bin: Option<PathBuf>,
    /// Collect Linux `perf stat -x, --no-scale` hardware counters during training.
    #[arg(long, default_value_t = false)]
    perf_stat: bool,
    /// Exit with an error if either LightGBM or `xgb_oracle` cannot be located.
    #[arg(long, default_value_t = false)]
    require_oracles: bool,
    /// Optional path to write structured JSON report.
    #[arg(long)]
    json_out: Option<PathBuf>,
    /// Optional path to write GitHub-Flavored Markdown report.
    #[arg(long)]
    md_out: Option<PathBuf>,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, ValueEnum)]
enum M1SuiteArg {
    /// Run all five Milestone M1 micro-benchmarks.
    #[value(name = "all")]
    All,
    /// Empty fork-join barrier latency.
    #[value(name = "empty-barrier")]
    EmptyBarrier,
    /// Small leaf (64 features x 256 rows) histogram construction.
    #[value(name = "small-leaf")]
    SmallLeaf,
    /// Medium leaf (64 features x 4,096 rows) histogram construction.
    #[value(name = "med-leaf")]
    MedLeaf,
    /// Unpadded vs 128B cache-padded atomic counter contention.
    #[value(name = "false-sharing")]
    FalseSharing,
    /// Fresh per-iteration heap Vecs vs TrainingScratchArena reuse.
    #[value(name = "arena-reuse")]
    ArenaReuse,
}

impl From<M1SuiteArg> for M1Suite {
    fn from(value: M1SuiteArg) -> Self {
        match value {
            M1SuiteArg::All => Self::All,
            M1SuiteArg::EmptyBarrier => Self::EmptyBarrier,
            M1SuiteArg::SmallLeaf => Self::SmallLeaf,
            M1SuiteArg::MedLeaf => Self::MedLeaf,
            M1SuiteArg::FalseSharing => Self::FalseSharing,
            M1SuiteArg::ArenaReuse => Self::ArenaReuse,
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, ValueEnum)]
enum LeafScheduleArg {
    /// Benchmark both static and dynamic schedules.
    #[value(name = "both")]
    Both,
    /// Benchmark balanced static feature scheduling only.
    #[value(name = "static")]
    Static,
    /// Benchmark dynamic work-claiming feature scheduling only.
    #[value(name = "dynamic")]
    Dynamic,
}

impl From<LeafScheduleArg> for LeafSchedule {
    fn from(value: LeafScheduleArg) -> Self {
        match value {
            LeafScheduleArg::Both => Self::Both,
            LeafScheduleArg::Static => Self::Static,
            LeafScheduleArg::Dynamic => Self::Dynamic,
        }
    }
}

#[derive(Debug, Args)]
struct BenchM1Args {
    /// Micro-benchmark suite selector.
    #[arg(long, value_enum, default_value_t = M1SuiteArg::All)]
    suite: M1SuiteArg,
    /// Scheduling policy for leaf-histogram benchmarks (`small-leaf`, `med-leaf`).
    #[arg(long, value_enum, default_value_t = LeafScheduleArg::Both)]
    schedule: LeafScheduleArg,
    /// Explicit thread count (omitted auto-detects L3-coherent cores via `CpuTopology::detect()`).
    #[arg(long)]
    threads: Option<usize>,
    /// Busy-wait spin iterations before OS condition-variable parking.
    #[arg(long, default_value_t = DEFAULT_SPIN_ITERS)]
    spin_iters: u32,
    /// Run fast smoke iteration counts (< 50 ms) for CI and verification.
    #[arg(long, default_value_t = false)]
    smoke: bool,
    /// Optional path to write structured JSON report.
    #[arg(long)]
    json_out: Option<PathBuf>,
    /// Optional path to write GitHub-Flavored Markdown report.
    #[arg(long)]
    md_out: Option<PathBuf>,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, ValueEnum)]
enum M2SuiteArg {
    /// Run all Milestone M2 quantization and partitioning micro-benchmarks.
    #[value(name = "all")]
    All,
    /// Run both dense and wide-sparse CSR streaming quantization benchmarks.
    #[value(name = "streaming-quantize")]
    StreamingQuantize,
    /// Run only the dense row-major streaming quantization benchmark.
    #[value(name = "quantize-dense")]
    QuantizeDense,
    /// Run only the wide-sparse CSR streaming quantization benchmark.
    #[value(name = "quantize-sparse")]
    QuantizeSparse,
    /// Run only the dense u8 AVX2 vs scalar sample partitioning benchmarks.
    #[value(name = "partition-dense")]
    PartitionDense,
    /// Run only the sparse u8 sample partitioning benchmarks.
    #[value(name = "partition-sparse")]
    PartitionSparse,
}

impl From<M2SuiteArg> for M2Suite {
    fn from(value: M2SuiteArg) -> Self {
        match value {
            M2SuiteArg::All => Self::All,
            M2SuiteArg::StreamingQuantize => Self::StreamingQuantize,
            M2SuiteArg::QuantizeDense => Self::QuantizeDense,
            M2SuiteArg::QuantizeSparse => Self::QuantizeSparse,
            M2SuiteArg::PartitionDense => Self::PartitionDense,
            M2SuiteArg::PartitionSparse => Self::PartitionSparse,
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, ValueEnum)]
enum M2DeterminismArg {
    /// Benchmark both `deterministic = true` and `deterministic = false` modes.
    #[value(name = "both")]
    Both,
    /// Benchmark only `deterministic = true` order-preserving mode.
    #[value(name = "true")]
    True,
    /// Benchmark only `deterministic = false` hybrid-locality fast mode.
    #[value(name = "false")]
    False,
}

impl From<M2DeterminismArg> for M2DeterminismMode {
    fn from(value: M2DeterminismArg) -> Self {
        match value {
            M2DeterminismArg::Both => Self::Both,
            M2DeterminismArg::True => Self::True,
            M2DeterminismArg::False => Self::False,
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, ValueEnum)]
enum M2BackendArg {
    /// Benchmark both Scalar and AVX2 backends head-to-head.
    #[value(name = "both")]
    Both,
    /// Benchmark only the safe scalar partition backend.
    #[value(name = "scalar")]
    Scalar,
    /// Benchmark only the AVX2 partition backend.
    #[value(name = "avx2")]
    Avx2,
}

impl From<M2BackendArg> for M2BackendMode {
    fn from(value: M2BackendArg) -> Self {
        match value {
            M2BackendArg::Both => Self::Both,
            M2BackendArg::Scalar => Self::Scalar,
            M2BackendArg::Avx2 => Self::Avx2,
        }
    }
}

#[derive(Debug, Args)]
struct BenchM2Args {
    /// Micro-benchmark suite selector.
    #[arg(long, value_enum, default_value_t = M2SuiteArg::All)]
    suite: M2SuiteArg,
    /// Dataset scale tier (`--smoke` overrides this to `smoke`).
    #[arg(long, value_enum, default_value_t = ScaleArg::Full)]
    scale: ScaleArg,
    /// Explicit thread count (omitted auto-detects L3-coherent cores via `CpuTopology::detect()`).
    #[arg(long)]
    threads: Option<usize>,
    /// Busy-wait spin iterations before OS condition-variable parking.
    #[arg(long, default_value_t = DEFAULT_SPIN_ITERS)]
    spin_iters: u32,
    /// Determinism mode filter for partition benchmarks (`both`, `true`, `false`).
    #[arg(long, value_enum, default_value_t = M2DeterminismArg::Both)]
    deterministic: M2DeterminismArg,
    /// Partition kernel backend filter (`both`, `scalar`, `avx2`).
    #[arg(long, value_enum, default_value_t = M2BackendArg::Both)]
    backend: M2BackendArg,
    /// Run fast smoke dimensions and iteration counts for CI and quick verification.
    #[arg(long, default_value_t = false)]
    smoke: bool,
    /// Collect Linux `perf stat -x, --no-scale` hardware counters for dense partition variants.
    #[arg(long, default_value_t = false)]
    perf_stat: bool,
    /// Optional CPU list passed to `taskset -c <LIST>` outside `perf stat` (e.g. `0`, `0-5`, `0-15`).
    #[arg(long)]
    pin_cpus: Option<String>,
    /// Optional path to write structured JSON report.
    #[arg(long)]
    json_out: Option<PathBuf>,
    /// Optional path to write GitHub-Flavored Markdown report.
    #[arg(long)]
    md_out: Option<PathBuf>,
    /// Internal single-variant worker target used when `--perf-stat` spawns monitored runs.
    #[arg(long, hide = true)]
    perf_worker: Option<String>,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, ValueEnum)]
enum M3SuiteArg {
    /// Run all three Milestone M3 suites (`micro-kernels`, `oracle-parity`, `inference-latency`).
    #[value(name = "all")]
    All,
    /// Run only scalar vs AVX2 and sparse vs dense histogram micro-kernel benchmarks.
    #[value(name = "micro-kernels")]
    MicroKernels,
    /// Run only end-to-end ArborSum vs LightGBM / XGBoost differential parity benchmarks.
    #[value(name = "oracle-parity")]
    OracleParity,
    /// Run only single-row latency and zero-alloc batch CPU inference scaling benchmarks.
    #[value(name = "inference-latency")]
    InferenceLatency,
}

impl From<M3SuiteArg> for M3Suite {
    fn from(value: M3SuiteArg) -> Self {
        match value {
            M3SuiteArg::All => Self::All,
            M3SuiteArg::MicroKernels => Self::MicroKernels,
            M3SuiteArg::OracleParity => Self::OracleParity,
            M3SuiteArg::InferenceLatency => Self::InferenceLatency,
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, ValueEnum)]
enum M3WorkloadArg {
    /// Run all four M3 numerical canonical workloads.
    #[value(name = "all")]
    All,
    /// Dense numerical regression with informative missingness.
    #[value(name = "dense-reg", alias = "dense-regression")]
    DenseReg,
    /// Dense numerical binary classification.
    #[value(name = "dense-bin", alias = "dense-binary")]
    DenseBin,
    /// Time-ordered streaming quantitative panel.
    #[value(name = "quant-panel", alias = "streaming-quant-panel")]
    QuantPanel,
    /// Wide sparse matrix with mutually-exclusive feature bundles.
    #[value(name = "wide-sparse", alias = "wide-sparse-efb")]
    WideSparse,
}

impl M3WorkloadArg {
    fn resolve(self) -> Vec<WorkloadKind> {
        match self {
            Self::All => M3_NUMERICAL_WORKLOADS.to_vec(),
            Self::DenseReg => vec![WorkloadKind::DenseRegression],
            Self::DenseBin => vec![WorkloadKind::DenseBinary],
            Self::QuantPanel => vec![WorkloadKind::StreamingQuantPanel],
            Self::WideSparse => vec![WorkloadKind::WideSparseEfb],
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, ValueEnum)]
enum M3BackendArg {
    /// Benchmark both Scalar and AVX2 histogram kernels head-to-head.
    #[value(name = "both")]
    Both,
    /// Benchmark only the safe scalar histogram kernel backend.
    #[value(name = "scalar")]
    Scalar,
    /// Benchmark only the AVX2 histogram kernel backend.
    #[value(name = "avx2")]
    Avx2,
}

impl From<M3BackendArg> for M3BackendMode {
    fn from(value: M3BackendArg) -> Self {
        match value {
            M3BackendArg::Both => Self::Both,
            M3BackendArg::Scalar => Self::Scalar,
            M3BackendArg::Avx2 => Self::Avx2,
        }
    }
}

#[derive(Debug, Args)]
struct BenchM3Args {
    /// Benchmark suite selector (`all`, `micro-kernels`, `oracle-parity`, `inference-latency`).
    #[arg(long, value_enum, default_value_t = M3SuiteArg::All)]
    suite: M3SuiteArg,
    /// Dataset scale tier (`--smoke` overrides this to `smoke`).
    #[arg(long, value_enum, default_value_t = ScaleArg::Standard)]
    scale: ScaleArg,
    /// Numerical canonical workload selector for `oracle-parity`.
    #[arg(long, value_enum, default_value_t = M3WorkloadArg::All)]
    workload: M3WorkloadArg,
    /// Master deterministic PRNG seed for dataset generation and model training.
    #[arg(long, default_value_t = 42)]
    seed: u64,
    /// Explicit thread count (omitted auto-detects L3-coherent cores via `CpuTopology::detect()`).
    #[arg(long)]
    threads: Option<usize>,
    /// Busy-wait spin iterations before OS condition-variable parking.
    #[arg(long, default_value_t = DEFAULT_SPIN_ITERS)]
    spin_iters: u32,
    /// Micro-kernel backend filter (`both`, `scalar`, `avx2`).
    #[arg(long, value_enum, default_value_t = M3BackendArg::Both)]
    backend: M3BackendArg,
    /// Number of boosting iterations for `oracle-parity`.
    #[arg(long, default_value_t = 50)]
    n_estimators: u32,
    /// Boosting learning rate (`eta`).
    #[arg(long, default_value_t = 0.1)]
    learning_rate: f64,
    /// Maximum leaves per tree (`num_leaves` / `max_leaves`).
    #[arg(long, default_value_t = 31)]
    num_leaves: u32,
    /// Maximum histogram bins per feature.
    #[arg(long, default_value_t = 255)]
    max_bin: u16,
    /// Optional explicit tree depth cap.
    #[arg(long)]
    max_depth: Option<u32>,
    /// Minimum sample count per child leaf (`1` aligns with XGBoost's hessian-only eligibility).
    #[arg(long, default_value_t = 1)]
    min_child_samples: u32,
    /// Minimum child Hessian sum (`min_sum_hessian_in_leaf` / `min_child_weight`).
    #[arg(long, default_value_t = 1.0)]
    min_child_weight: f64,
    /// L2 leaf weight regularization (`lambda_l2` / `reg_lambda`).
    #[arg(long, default_value_t = 1.0)]
    reg_lambda: f64,
    /// L1 leaf weight regularization (`lambda_l1` / `reg_alpha`).
    #[arg(long, default_value_t = 0.0)]
    reg_alpha: f64,
    /// Minimum split loss reduction (`min_gain_to_split` / `min_split_loss`).
    #[arg(long, default_value_t = 0.0)]
    min_split_gain: f64,
    /// Enforce bit-exact `1T == NT` determinism in ArborSum and `deterministic=true` in LightGBM.
    #[arg(long, default_value_t = true, action = clap::ArgAction::Set)]
    deterministic: bool,
    /// Also evaluate `arborsum-depthwise` and `xgboost-depthwise` in `oracle-parity`.
    #[arg(long, default_value_t = false)]
    include_depthwise: bool,
    /// Run fast smoke dimensions, iteration counts, and 50-tree inference for CI and verification.
    #[arg(long, default_value_t = false)]
    smoke: bool,
    /// Collect Linux `perf stat -x, --no-scale` hardware counters during micro-kernel and oracle runs.
    #[arg(long, default_value_t = false)]
    perf_stat: bool,
    /// Optional CPU list passed to `taskset -c <LIST>` outside `perf stat` (e.g. `0`, `0-5`, `0-15`).
    #[arg(long)]
    pin_cpus: Option<String>,
    /// Optional persistent working directory for oracle CSVs, models, and prediction files.
    #[arg(long)]
    work_dir: Option<PathBuf>,
    /// Explicit path to the `lightgbm` executable (overrides `ARBORSUM_LIGHTGBM_BIN` and `PATH`).
    #[arg(long)]
    lightgbm_bin: Option<PathBuf>,
    /// Explicit path to the `xgb_oracle` executable (overrides `ARBORSUM_XGBOOST_BIN` and `PATH`).
    #[arg(long)]
    xgboost_bin: Option<PathBuf>,
    /// Exit with an error if either LightGBM or `xgb_oracle` cannot be located.
    #[arg(long, default_value_t = false)]
    require_oracles: bool,
    /// Optional path to write structured JSON report.
    #[arg(long)]
    json_out: Option<PathBuf>,
    /// Optional path to write GitHub-Flavored Markdown report.
    #[arg(long)]
    md_out: Option<PathBuf>,
    /// Internal single-target worker used when `--perf-stat` spawns monitored subprocesses.
    #[arg(long, hide = true)]
    perf_worker: Option<String>,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, ValueEnum)]
enum M4SuiteArg {
    /// Run all three Milestone M4 suites (`compression-kernels`, `mode-switching`, `oracle-parity`).
    #[value(name = "all")]
    All,
    /// Run only Suite 1 (`DenseU4`/`DenseU16`, `DataPartition` tuning, and `WideSparseEfb` EFB bundling).
    #[value(name = "compression-kernels")]
    CompressionKernels,
    /// Run only Suite 2 (`RowMajorMultiValBin` vs `ColWise` crossover and `WideSparseEfb` cost model).
    #[value(name = "mode-switching")]
    ModeSwitching,
    /// Run only Suite 3 (flagship M4 workloads vs native C++ LightGBM and XGBoost).
    #[value(name = "oracle-parity")]
    OracleParity,
}

impl From<M4SuiteArg> for M4Suite {
    fn from(value: M4SuiteArg) -> Self {
        match value {
            M4SuiteArg::All => Self::All,
            M4SuiteArg::CompressionKernels => Self::CompressionKernels,
            M4SuiteArg::ModeSwitching => Self::ModeSwitching,
            M4SuiteArg::OracleParity => Self::OracleParity,
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, ValueEnum)]
enum M4WorkloadArg {
    /// Run all three flagship Milestone M4 workloads.
    #[value(name = "all")]
    All,
    /// Low-cardinality `<= 16`-bin dense regression highlighting `DenseU4`.
    #[value(name = "dense-u4-lowcard")]
    DenseU4Lowcard,
    /// Wide sparse multi-hot regression highlighting EFB bundling.
    #[value(name = "wide-sparse-efb")]
    WideSparseEfb,
    /// Low-feature high-row dense regression highlighting `RowMajorMultiValBin` + `Auto`.
    #[value(name = "low-feat-high-row")]
    LowFeatHighRow,
}

impl M4WorkloadArg {
    fn resolve(self) -> Vec<M4OracleWorkload> {
        match self {
            Self::All => M4OracleWorkload::ALL.to_vec(),
            Self::DenseU4Lowcard => vec![M4OracleWorkload::DenseU4Lowcard],
            Self::WideSparseEfb => vec![M4OracleWorkload::WideSparseEfb],
            Self::LowFeatHighRow => vec![M4OracleWorkload::LowFeatHighRow],
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, ValueEnum)]
enum M4BackendArg {
    /// Benchmark both Scalar and AVX2 kernels head-to-head.
    #[value(name = "both")]
    Both,
    /// Benchmark only safe Scalar kernels.
    #[value(name = "scalar")]
    Scalar,
    /// Benchmark only AVX2 kernels.
    #[value(name = "avx2")]
    Avx2,
}

impl From<M4BackendArg> for M4BackendMode {
    fn from(value: M4BackendArg) -> Self {
        match value {
            M4BackendArg::Both => Self::Both,
            M4BackendArg::Scalar => Self::Scalar,
            M4BackendArg::Avx2 => Self::Avx2,
        }
    }
}

#[derive(Debug, Args)]
struct BenchM4Args {
    /// Benchmark suite selector (`all`, `compression-kernels`, `mode-switching`, `oracle-parity`).
    #[arg(long, value_enum, default_value_t = M4SuiteArg::All)]
    suite: M4SuiteArg,
    /// Dataset scale tier (`--smoke` overrides this to `smoke`).
    #[arg(long, value_enum, default_value_t = ScaleArg::Full)]
    scale: ScaleArg,
    /// Flagship M4 workload selector for `oracle-parity`.
    #[arg(long, value_enum, default_value_t = M4WorkloadArg::All)]
    workload: M4WorkloadArg,
    /// Master deterministic PRNG seed for dataset generation and model training.
    #[arg(long, default_value_t = 42)]
    seed: u64,
    /// Explicit thread count (omitted auto-detects L3-coherent cores via `CpuTopology::detect()`).
    #[arg(long)]
    threads: Option<usize>,
    /// Measurement repeat count (defaults to `1` in smoke, `3` in standard, `5` in full; `0` rejected).
    #[arg(long)]
    repeats: Option<usize>,
    /// Busy-wait spin iterations before OS condition-variable parking.
    #[arg(long, default_value_t = DEFAULT_SPIN_ITERS)]
    spin_iters: u32,
    /// Micro-kernel backend filter (`both`, `scalar`, `avx2`).
    #[arg(long, value_enum, default_value_t = M4BackendArg::Both)]
    backend: M4BackendArg,
    /// Number of boosting iterations for `oracle-parity` (defaults to `10` smoke, `50` standard, `100` full).
    #[arg(long)]
    n_estimators: Option<u32>,
    /// Boosting learning rate (`eta`).
    #[arg(long, default_value_t = 0.05)]
    learning_rate: f64,
    /// Maximum leaves per tree (`num_leaves` / `max_leaves`).
    #[arg(long, default_value_t = 63)]
    num_leaves: u32,
    /// Enforce bit-exact `1T == NT` determinism within each parallel mode.
    #[arg(long, default_value_t = true, action = clap::ArgAction::Set)]
    deterministic: bool,
    /// Run fast smoke dimensions and iteration counts for CI and verification.
    #[arg(long, default_value_t = false)]
    smoke: bool,
    /// Collect Linux `perf stat -x, --no-scale` hardware counters during kernel and oracle runs.
    #[arg(long, default_value_t = false)]
    perf_stat: bool,
    /// Optional CPU list passed to `taskset -c <LIST>` outside `perf stat` (e.g. `0-5`, `0-5,12-19`).
    #[arg(long)]
    pin_cpus: Option<String>,
    /// Optional persistent working directory for oracle CSVs, models, and prediction files.
    #[arg(long)]
    work_dir: Option<PathBuf>,
    /// Explicit path to the `lightgbm` executable (overrides `ARBORSUM_LIGHTGBM_BIN` and `PATH`).
    #[arg(long)]
    lightgbm_bin: Option<PathBuf>,
    /// Explicit path to the `xgb_oracle` executable (overrides `ARBORSUM_XGBOOST_BIN` and `PATH`).
    #[arg(long)]
    xgboost_bin: Option<PathBuf>,
    /// Exit with an error if either LightGBM or `xgb_oracle` cannot be located.
    #[arg(long, default_value_t = false)]
    require_oracles: bool,
    /// Optional path to write structured JSON report.
    #[arg(long)]
    json_out: Option<PathBuf>,
    /// Optional path to write GitHub-Flavored Markdown report.
    #[arg(long)]
    md_out: Option<PathBuf>,
    /// Internal single-target worker used when `--perf-stat` spawns monitored subprocesses.
    #[arg(long, hide = true)]
    perf_worker: Option<String>,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, ValueEnum)]
enum M5SuiteArg {
    /// Run all three Milestone M5 suites (`categorical-parity`, `objectives-suite`, `constraints-early-stop`).
    #[value(name = "all")]
    All,
    /// Run only Suite 1 (`CategoricalRich` Fisher categorical parity vs LightGBM and XGBoost).
    #[value(name = "categorical-parity")]
    CategoricalParity,
    /// Run only Suite 2 (all 7 new M5 objectives vs LightGBM and XGBoost).
    #[value(name = "objectives-suite")]
    ObjectivesSuite,
    /// Run only Suite 3 (GOSS, monotone & interaction constraints, and incremental early stopping).
    #[value(name = "constraints-early-stop")]
    ConstraintsEarlyStop,
}

impl From<M5SuiteArg> for M5Suite {
    fn from(value: M5SuiteArg) -> Self {
        match value {
            M5SuiteArg::All => Self::All,
            M5SuiteArg::CategoricalParity => Self::CategoricalParity,
            M5SuiteArg::ObjectivesSuite => Self::ObjectivesSuite,
            M5SuiteArg::ConstraintsEarlyStop => Self::ConstraintsEarlyStop,
        }
    }
}

#[derive(Debug, Args)]
struct BenchM5Args {
    /// Benchmark suite selector (`all`, `categorical-parity`, `objectives-suite`, `constraints-early-stop`).
    #[arg(long, value_enum, default_value_t = M5SuiteArg::All)]
    suite: M5SuiteArg,
    /// Dataset scale tier (`--smoke` overrides this to `smoke`).
    #[arg(long, value_enum, default_value_t = ScaleArg::Standard)]
    scale: ScaleArg,
    /// Explicit thread count (omitted auto-detects L3-coherent cores via `CpuTopology::detect()`).
    #[arg(long)]
    threads: Option<usize>,
    /// Measurement repeat count (defaults to `1` in smoke, `3` in standard, `5` in full; `0` rejected).
    #[arg(long)]
    repeats: Option<usize>,
    /// Busy-wait spin iterations before OS condition-variable parking.
    #[arg(long, default_value_t = DEFAULT_SPIN_ITERS)]
    spin_iters: u32,
    /// Number of boosting iterations (defaults to `10` smoke, `50` standard, `100` full; `0` rejected).
    #[arg(long)]
    n_estimators: Option<u32>,
    /// Boosting learning rate (`eta`).
    #[arg(long, default_value_t = 0.1)]
    learning_rate: f64,
    /// Maximum leaves per tree (`num_leaves` / `max_leaves`).
    #[arg(long, default_value_t = 31)]
    num_leaves: u32,
    /// Master deterministic PRNG seed for dataset generation and model training.
    #[arg(long, default_value_t = 42)]
    seed: u64,
    /// Enforce bit-exact `1T == NT` determinism in ArborSum and `deterministic=true` in LightGBM.
    #[arg(long, default_value_t = true, action = clap::ArgAction::Set)]
    deterministic: bool,
    /// Run fast smoke dimensions and iteration counts for CI and verification.
    #[arg(long, default_value_t = false)]
    smoke: bool,
    /// Collect Linux `perf stat -x, --no-scale` hardware counters during benchmark runs.
    #[arg(long, default_value_t = false)]
    perf_stat: bool,
    /// Optional CPU list passed to `taskset -c <LIST>` outside `perf stat` (e.g. `0-5`, `0-15`).
    #[arg(long)]
    pin_cpus: Option<String>,
    /// Optional persistent working directory for oracle CSVs, models, and prediction files.
    #[arg(long)]
    work_dir: Option<PathBuf>,
    /// Explicit path to the `lightgbm` executable (overrides `ARBORSUM_LIGHTGBM_BIN` and `PATH`).
    #[arg(long)]
    lightgbm_bin: Option<PathBuf>,
    /// Explicit path to the `xgb_oracle` executable (overrides `ARBORSUM_XGBOOST_BIN` and `PATH`).
    #[arg(long)]
    xgboost_bin: Option<PathBuf>,
    /// Exit with an error if required LightGBM or `xgb_oracle` binaries cannot be located.
    #[arg(long, default_value_t = false)]
    require_oracles: bool,
    /// Optional path to write structured JSON report.
    #[arg(long)]
    json_out: Option<PathBuf>,
    /// Optional path to write GitHub-Flavored Markdown report.
    #[arg(long)]
    md_out: Option<PathBuf>,
    /// Internal single-target worker used when `--perf-stat` spawns monitored subprocesses.
    #[arg(long, hide = true)]
    perf_worker: Option<String>,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, ValueEnum)]
enum M6SuiteArg {
    /// Run all three Milestone M6 suites (`interop-parity`, `inference-sprint`, `training-sprint`).
    #[value(name = "all")]
    All,
    /// Run only Suite 1 (native `.arbor`/JSON codecs and bidirectional LightGBM/XGBoost interop).
    #[value(name = "interop-parity")]
    InteropParity,
    /// Run only Suite 2 (Hybrid Top-6 `FlatArrayTree`, 8-row ILP, stumps, `ColMajor`/`Csr`, mixed cat).
    #[value(name = "inference-sprint")]
    InferenceSprint,
    /// Run only Suite 3 (hotspot subtraction/histogram micro-kernels and M3/M4/M5 training sprint).
    #[value(name = "training-sprint")]
    TrainingSprint,
}

impl From<M6SuiteArg> for M6Suite {
    fn from(value: M6SuiteArg) -> Self {
        match value {
            M6SuiteArg::All => Self::All,
            M6SuiteArg::InteropParity => Self::InteropParity,
            M6SuiteArg::InferenceSprint => Self::InferenceSprint,
            M6SuiteArg::TrainingSprint => Self::TrainingSprint,
        }
    }
}

#[derive(Debug, Args)]
struct BenchM6Args {
    /// Benchmark suite selector (`all`, `interop-parity`, `inference-sprint`, `training-sprint`).
    #[arg(long, value_enum, default_value_t = M6SuiteArg::All)]
    suite: M6SuiteArg,
    /// Dataset scale tier (`--smoke` overrides this to `smoke`).
    #[arg(long, value_enum, default_value_t = ScaleArg::Standard)]
    scale: ScaleArg,
    /// Explicit thread count (omitted auto-detects L3-coherent cores via `CpuTopology::detect()`).
    #[arg(long)]
    threads: Option<usize>,
    /// Measurement repeat count (defaults to `1` in smoke, `3` in standard, `5` in full; `0` rejected).
    #[arg(long)]
    repeats: Option<usize>,
    /// Busy-wait spin iterations before OS condition-variable parking.
    #[arg(long, default_value_t = DEFAULT_SPIN_ITERS)]
    spin_iters: u32,
    /// Master deterministic PRNG seed for dataset generation and model training.
    #[arg(long, default_value_t = 42)]
    seed: u64,
    /// Run fast smoke dimensions and iteration counts for CI and verification.
    #[arg(long, default_value_t = false)]
    smoke: bool,
    /// Collect Linux `perf stat -x, --no-scale` hardware counters during benchmark runs.
    #[arg(long, default_value_t = false)]
    perf_stat: bool,
    /// Optional CPU list passed to `taskset -c <LIST>` outside `perf stat` (e.g. `0-5`, `0-15`).
    #[arg(long)]
    pin_cpus: Option<String>,
    /// Optional persistent working directory for oracle CSVs, models, and prediction files.
    #[arg(long)]
    work_dir: Option<PathBuf>,
    /// Explicit path to the `lightgbm` executable (overrides `ARBORSUM_LIGHTGBM_BIN` and `PATH`).
    #[arg(long)]
    lightgbm_bin: Option<PathBuf>,
    /// Explicit path to the `xgb_oracle` executable (overrides `ARBORSUM_XGBOOST_BIN` and `PATH`).
    #[arg(long)]
    xgboost_bin: Option<PathBuf>,
    /// Exit with an error if required LightGBM or `xgb_oracle` binaries cannot be located.
    #[arg(long, default_value_t = false)]
    require_oracles: bool,
    /// Optional path to write structured JSON report.
    #[arg(long)]
    json_out: Option<PathBuf>,
    /// Optional path to write GitHub-Flavored Markdown report.
    #[arg(long)]
    md_out: Option<PathBuf>,
    /// Internal single-target worker used when `--perf-stat` spawns monitored subprocesses.
    #[arg(long, hide = true)]
    perf_worker: Option<String>,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, ValueEnum)]
enum M7SuiteArg {
    /// Run all three Milestone M7 suites (`forest`, `shap-scaling`, `cross-model`).
    #[value(name = "all")]
    All,
    /// Run only Suite 1 (`arborsum-forest` throughput, OOB parity, ROC-AUC, and scaling).
    #[value(name = "forest")]
    Forest,
    /// Run only Suite 2 (`O(TLD^2)` Path-Dependent vs `O(TLD)` Linear TreeSHAP depth scaling).
    #[value(name = "shap-scaling")]
    ShapScaling,
    /// Run only Suite 3 (universal `&TreeEnsemble` explainability audit across all model families).
    #[value(name = "cross-model")]
    CrossModel,
}

impl From<M7SuiteArg> for M7Suite {
    fn from(value: M7SuiteArg) -> Self {
        match value {
            M7SuiteArg::All => Self::All,
            M7SuiteArg::Forest => Self::Forest,
            M7SuiteArg::ShapScaling => Self::ShapScaling,
            M7SuiteArg::CrossModel => Self::CrossModel,
        }
    }
}

#[derive(Debug, Args)]
struct BenchM7Args {
    /// Benchmark suite selector (`all`, `forest`, `shap-scaling`, `cross-model`).
    #[arg(long, value_enum, default_value_t = M7SuiteArg::All)]
    suite: M7SuiteArg,
    /// Dataset scale tier (`--smoke` overrides this to `smoke`).
    #[arg(long, value_enum, default_value_t = ScaleArg::Standard)]
    scale: ScaleArg,
    /// Explicit thread count (omitted auto-detects L3-coherent cores via `CpuTopology::detect()`).
    #[arg(long)]
    threads: Option<usize>,
    /// Measurement repeat count (defaults to `1` in smoke, `3` in standard, `5` in full; `0` rejected).
    #[arg(long)]
    repeats: Option<usize>,
    /// Busy-wait spin iterations before OS condition-variable parking.
    #[arg(long, default_value_t = DEFAULT_SPIN_ITERS)]
    spin_iters: u32,
    /// Master deterministic PRNG seed for dataset generation and model training.
    #[arg(long, default_value_t = 42)]
    seed: u64,
    /// Run fast smoke dimensions and iteration counts for CI and verification.
    #[arg(long, default_value_t = false)]
    smoke: bool,
    /// Collect Linux `perf stat -x, --no-scale` hardware counters during benchmark runs.
    #[arg(long, default_value_t = false)]
    perf_stat: bool,
    /// Optional CPU list passed to `taskset -c <LIST>` outside `perf stat` (e.g. `0-5`, `0-15`).
    #[arg(long)]
    pin_cpus: Option<String>,
    /// Optional path to write structured JSON report.
    #[arg(long)]
    json_out: Option<PathBuf>,
    /// Optional path to write GitHub-Flavored Markdown report.
    #[arg(long)]
    md_out: Option<PathBuf>,
    /// Internal single-target worker used when `--perf-stat` spawns monitored subprocesses.
    #[arg(long, hide = true)]
    perf_worker: Option<String>,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, ValueEnum)]
enum V02SuiteArg {
    /// Run all five Tier-A v0.2.1 regression suites (`binning`, `kernels`, `gbdt`, `forest`, `shap`).
    #[value(name = "all")]
    All,
    /// Suite 1: Data/Binning (`ColMajorView` packed/strided, `RowMajorView`, `CsrView` `push_pass1`).
    #[value(name = "binning")]
    Binning,
    /// Suite 2: Core Kernels (split scan, `*_f64`/`det_*` histograms, leaf predict, `*_seq_into`).
    #[value(name = "kernels")]
    Kernels,
    /// Suite 3: GBDT (`Rf`, `Dart`, `Mape`, `MulticlassOva`, `XeNdcg`, `F64`, `*_seq_into`).
    #[value(name = "gbdt")]
    Gbdt,
    /// Suite 4: Forest (`Exact`, `Honest`, `Custom`, `SparseKernelWeights`, `f64`, `*_seq_into`).
    #[value(name = "forest")]
    Forest,
    /// Suite 5: SHAP (`explain_interactions_block_into`).
    #[value(name = "shap")]
    Shap,
}

impl From<V02SuiteArg> for V02Suite {
    fn from(value: V02SuiteArg) -> Self {
        match value {
            V02SuiteArg::All => Self::All,
            V02SuiteArg::Binning => Self::Binning,
            V02SuiteArg::Kernels => Self::Kernels,
            V02SuiteArg::Gbdt => Self::Gbdt,
            V02SuiteArg::Forest => Self::Forest,
            V02SuiteArg::Shap => Self::Shap,
        }
    }
}

#[derive(Debug, Args)]
struct BenchV02Args {
    /// Benchmark suite selector (`all`, `binning`, `kernels`, `gbdt`, `forest`, `shap`).
    #[arg(long, value_enum, default_value_t = V02SuiteArg::All)]
    suite: V02SuiteArg,
    /// Dataset scale tier (`--smoke` overrides this to `smoke`).
    #[arg(long, value_enum, default_value_t = ScaleArg::Standard)]
    scale: ScaleArg,
    /// Explicit thread count (omitted auto-detects L3-coherent cores via `CpuTopology::detect()`).
    #[arg(long)]
    threads: Option<usize>,
    /// Measurement repeat count (defaults to `1` in smoke, `3` in standard, `5` in full; `0` rejected).
    #[arg(long)]
    repeats: Option<usize>,
    /// Busy-wait spin iterations before OS condition-variable parking.
    #[arg(long, default_value_t = DEFAULT_SPIN_ITERS)]
    spin_iters: u32,
    /// Master deterministic PRNG seed.
    #[arg(long, default_value_t = 42)]
    seed: u64,
    /// Run fast smoke dimensions and iteration counts for CI and verification.
    #[arg(long, default_value_t = false)]
    smoke: bool,
    /// Optional path to write structured JSON report.
    #[arg(long)]
    json_out: Option<PathBuf>,
    /// Optional path to write GitHub-Flavored Markdown report.
    #[arg(long)]
    md_out: Option<PathBuf>,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, ValueEnum)]
enum RivalsSuiteArg {
    /// Run all four cross-ecosystem suites (`gbdt`, `forest`, `shap`, `math`).
    #[value(name = "all")]
    All,
    /// Suite 1: GBDT vs LightGBM, XGBoost, CatBoost + imported model exact inference parity.
    #[value(name = "gbdt")]
    Gbdt,
    /// Suite 2: Exact CART parity + RF / ET / IsolationForest vs scikit-learn.
    #[value(name = "forest")]
    Forest,
    /// Suite 3: TreeSHAP & Interactions vs upstream `shap`, LightGBM, XGBoost, and CatBoost.
    #[value(name = "shap")]
    Shap,
    /// Suite 4: Elementary Math Kernels (`kernels::math`) vs NumPy / SciPy.
    #[value(name = "math")]
    Math,
}

impl From<RivalsSuiteArg> for RivalsSuite {
    fn from(value: RivalsSuiteArg) -> Self {
        match value {
            RivalsSuiteArg::All => Self::All,
            RivalsSuiteArg::Gbdt => Self::Gbdt,
            RivalsSuiteArg::Forest => Self::Forest,
            RivalsSuiteArg::Shap => Self::Shap,
            RivalsSuiteArg::Math => Self::Math,
        }
    }
}

#[derive(Debug, Args)]
struct BenchRivalsArgs {
    /// Cross-ecosystem suite selector (`all`, `gbdt`, `forest`, `shap`).
    #[arg(long, value_enum, default_value_t = RivalsSuiteArg::All)]
    suite: RivalsSuiteArg,
    /// Dataset scale tier (`--smoke` overrides this to `smoke`).
    #[arg(long, value_enum, default_value_t = ScaleArg::Standard)]
    scale: ScaleArg,
    /// Explicit N-thread count (omitted auto-detects L3-coherent cores).
    #[arg(long)]
    threads: Option<usize>,
    /// Measurement repeat count (defaults to `1` in smoke, `3` in standard, `5` in full; `0` rejected).
    #[arg(long)]
    repeats: Option<usize>,
    /// Busy-wait spin iterations before OS condition-variable parking.
    #[arg(long, default_value_t = DEFAULT_SPIN_ITERS)]
    spin_iters: u32,
    /// Master deterministic PRNG seed.
    #[arg(long, default_value_t = 42)]
    seed: u64,
    /// Run fast smoke dimensions for CI and quick verification.
    #[arg(long, default_value_t = false)]
    smoke: bool,
    /// Explicit Python interpreter path (overrides `ARBORSUM_BENCH_PYTHON` and `PATH`).
    #[arg(long)]
    python_bin: Option<PathBuf>,
    /// Optional `Rscript` executable path (overrides `ARBORSUM_BENCH_RSCRIPT` and `PATH`).
    #[arg(long)]
    rscript_bin: Option<PathBuf>,
    /// Optional explicit path to `tools/rival_driver.py`.
    #[arg(long)]
    driver_script: Option<PathBuf>,
    /// Optional persistent working directory for binary splits and exported models.
    #[arg(long)]
    work_dir: Option<PathBuf>,
    /// Optional path to write structured JSON report.
    #[arg(long)]
    json_out: Option<PathBuf>,
    /// Optional path to write GitHub-Flavored Markdown report.
    #[arg(long)]
    md_out: Option<PathBuf>,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, ValueEnum)]
enum RRivalsSuiteArg {
    /// Run both Suite 1 (`ranger`) and Suite 2 (`grf`).
    #[value(name = "all")]
    All,
    /// Suite 1: ArborSum (`Hist` & `Exact`) vs R `ranger` (RF & ExtraTrees, Reg/Clf, 8k & 50k).
    #[value(name = "ranger")]
    Ranger,
    /// Suite 2: ArborSum (`HonestConfig` + `SparseKernelWeights`) vs R `grf`.
    #[value(name = "grf")]
    Grf,
}

impl From<RRivalsSuiteArg> for RRivalsSuite {
    fn from(value: RRivalsSuiteArg) -> Self {
        match value {
            RRivalsSuiteArg::All => Self::All,
            RRivalsSuiteArg::Ranger => Self::Ranger,
            RRivalsSuiteArg::Grf => Self::Grf,
        }
    }
}

#[derive(Debug, Args)]
struct BenchRRivalsArgs {
    /// Cross-ecosystem R forest suite selector (`all`, `ranger`, `grf`).
    #[arg(long, value_enum, default_value_t = RRivalsSuiteArg::All)]
    suite: RRivalsSuiteArg,
    /// Dataset scale tier (`--smoke` overrides this to `smoke`).
    #[arg(long, value_enum, default_value_t = ScaleArg::Standard)]
    scale: ScaleArg,
    /// Explicit N-thread count (omitted auto-detects L3-coherent cores).
    #[arg(long)]
    threads: Option<usize>,
    /// Measurement repeat count (defaults to `1` in smoke, `3` in standard, `5` in full; `0` rejected).
    #[arg(long)]
    repeats: Option<usize>,
    /// Busy-wait spin iterations before OS condition-variable parking.
    #[arg(long, default_value_t = DEFAULT_SPIN_ITERS)]
    spin_iters: u32,
    /// Master deterministic PRNG seed.
    #[arg(long, default_value_t = 42)]
    seed: u64,
    /// Run fast smoke dimensions for CI and quick verification.
    #[arg(long, default_value_t = false)]
    smoke: bool,
    /// Explicit `Rscript` executable path (overrides `ARBORSUM_BENCH_RSCRIPT` and `PATH`).
    #[arg(long)]
    rscript_bin: Option<PathBuf>,
    /// Optional R library directory (overrides `ARBORSUM_BENCH_R_LIBS`, prepended to `R_LIBS_USER`).
    #[arg(long)]
    r_libs_dir: Option<PathBuf>,
    /// Optional explicit path to `tools/rival_r_driver.R`.
    #[arg(long)]
    driver_script: Option<PathBuf>,
    /// Optional persistent working directory for binary splits and R outputs.
    #[arg(long)]
    work_dir: Option<PathBuf>,
    /// Optional path to write structured JSON report.
    #[arg(long)]
    json_out: Option<PathBuf>,
    /// Optional path to write GitHub-Flavored Markdown report.
    #[arg(long)]
    md_out: Option<PathBuf>,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, ValueEnum)]
enum RivalsExtSuiteArg {
    /// Run all three extended rival suites (`inference`, `real`, `scale`).
    #[value(name = "all")]
    All,
    /// Suite 1: 4-regime inference comparison vs ONNX/lleaves/Treelite/YDF/LGB/XGB/CB.
    #[value(name = "inference")]
    Inference,
    /// Suite 2: Real-world public datasets (California Housing & Covertype).
    #[value(name = "real")]
    Real,
    /// Suite 3: Large-scale synthetic GBDT scaling (250k x 64 & 1M x 32, det vs non-det).
    #[value(name = "scale")]
    Scale,
}

impl From<RivalsExtSuiteArg> for RivalsExtSuite {
    fn from(value: RivalsExtSuiteArg) -> Self {
        match value {
            RivalsExtSuiteArg::All => Self::All,
            RivalsExtSuiteArg::Inference => Self::Inference,
            RivalsExtSuiteArg::Real => Self::Real,
            RivalsExtSuiteArg::Scale => Self::Scale,
        }
    }
}

#[derive(Debug, Args)]
struct BenchRivalsExtArgs {
    /// Extended rival suite selector (`all`, `inference`, `real`, `scale`).
    #[arg(long, value_enum, default_value_t = RivalsExtSuiteArg::All)]
    suite: RivalsExtSuiteArg,
    /// Dataset scale tier (`--smoke` overrides this to `smoke`).
    #[arg(long, value_enum, default_value_t = ScaleArg::Standard)]
    scale: ScaleArg,
    /// Explicit N-thread count (omitted auto-detects L3-coherent cores).
    #[arg(long)]
    threads: Option<usize>,
    /// Measurement repeat count (defaults to `1` in smoke, `3` in standard, `5` in full; `0` rejected).
    #[arg(long)]
    repeats: Option<usize>,
    /// Busy-wait spin iterations before OS condition-variable parking.
    #[arg(long, default_value_t = DEFAULT_SPIN_ITERS)]
    spin_iters: u32,
    /// Master deterministic PRNG seed.
    #[arg(long, default_value_t = 42)]
    seed: u64,
    /// Run fast smoke dimensions for CI and quick verification.
    #[arg(long, default_value_t = false)]
    smoke: bool,
    /// Explicit Python interpreter path (overrides `ARBORSUM_BENCH_PYTHON` and `PATH`).
    #[arg(long)]
    python_bin: Option<PathBuf>,
    /// Out-of-repo public dataset cache directory (overrides `ARBORSUM_BENCH_DATA_DIR`).
    #[arg(long)]
    data_dir: Option<PathBuf>,
    /// Optional explicit path to `tools/rival_ext_driver.py`.
    #[arg(long)]
    driver_script: Option<PathBuf>,
    /// Optional persistent working directory for binary splits and exported models.
    #[arg(long)]
    work_dir: Option<PathBuf>,
    /// Optional path to write structured JSON report.
    #[arg(long)]
    json_out: Option<PathBuf>,
    /// Optional path to write GitHub-Flavored Markdown report.
    #[arg(long)]
    md_out: Option<PathBuf>,
    /// Internal single-target worker used to measure isolated ArborSum peak RSS in Suite 3.
    #[arg(long, hide = true)]
    scale_worker: Option<String>,
}

#[derive(Debug, Args)]
struct BenchComplexArgs {
    /// Dataset & iteration scale (`--smoke` overrides this to `smoke`).
    #[arg(long, value_enum, default_value_t = ScaleArg::Standard)]
    scale: ScaleArg,
    /// Scenario filter (`all`, `s1`..`s10`, comma-separated e.g. `s1,s5,s9,s10`, or scenario slugs).
    #[arg(long, default_value = "all")]
    scenario: String,
    /// Explicit N-thread count (omitted auto-detects L3-coherent cores via `CpuTopology::detect()`).
    #[arg(long)]
    threads: Option<usize>,
    /// Measurement repeat count (defaults to `1` in smoke, `3` in standard, `5` in full; `0` rejected).
    #[arg(long)]
    repeats: Option<usize>,
    /// Busy-wait spin iterations before OS condition-variable parking.
    #[arg(long, default_value_t = DEFAULT_SPIN_ITERS)]
    spin_iters: u32,
    /// Master deterministic PRNG seed.
    #[arg(long, default_value_t = 42)]
    seed: u64,
    /// Fast functional sanity mode (tiny dimensions, skips long timing; marks `"valid_for_ab": false`).
    #[arg(long, default_value_t = false)]
    smoke: bool,
    /// Bypass host-load abort gate for non-timed diagnostics (unconditionally marks `"valid_for_ab": false`).
    #[arg(long, default_value_t = false)]
    allow_loaded: bool,
    /// Host-load gate: strict upper bound on average host CPU utilization (%).
    #[arg(long, default_value_t = DEFAULT_MAX_AVG_CPU_PCT)]
    max_avg_cpu_pct: f64,
    /// Host-load gate: strict upper bound on peak host CPU utilization (%).
    #[arg(long, default_value_t = DEFAULT_MAX_PEAK_CPU_PCT)]
    max_peak_cpu_pct: f64,
    /// Host-load gate: minimum required available/free physical RAM (GiB).
    #[arg(long, default_value_t = DEFAULT_MIN_FREE_RAM_GIB)]
    min_free_ram_gib: f64,
    /// Host-load gate: number of CPU utilization samples to collect before timed runs.
    #[arg(long, default_value_t = DEFAULT_LOAD_SAMPLE_COUNT)]
    load_samples: usize,
    /// Host-load gate: interval in ms per sample (defaults to `2000` ms timed, `500` ms in `--smoke`).
    #[arg(long)]
    load_interval_ms: Option<u64>,
    /// Optional path to a saved `bench-complex` JSON report for S8 cross-ISA `0`-ULP checksum diffing.
    #[arg(long)]
    compare_isa_json: Option<PathBuf>,
    /// Optional path to write structured JSON report.
    #[arg(long)]
    json_out: Option<PathBuf>,
    /// Optional path to write GitHub-Flavored Markdown report.
    #[arg(long)]
    md_out: Option<PathBuf>,
}

fn run(cli: Cli) -> Result<()> {
    match cli.command {
        Command::Generate(args) => {
            let workloads = args.workload.resolve();
            let report = run_generate(
                &workloads,
                args.scale.into(),
                args.seed,
                args.out_dir.as_deref(),
            )?;
            let md = render_generate_markdown(&report);
            print!("{md}");
            if let Some(json_path) = &args.json_out {
                write_json_file(&report, json_path)?;
            }
            Ok(())
        }
        Command::OracleCompare(args) => {
            let cfg = OracleCompareConfig {
                workloads: args.workload.resolve(),
                scale: args.scale.into(),
                seed: args.seed,
                threads: args.threads,
                n_estimators: args.n_estimators,
                learning_rate: args.learning_rate,
                num_leaves: args.num_leaves,
                max_bin: args.max_bin,
                max_depth: args.max_depth,
                min_data_in_leaf: args.min_data_in_leaf,
                min_child_weight: args.min_child_weight,
                reg_lambda: args.reg_lambda,
                reg_alpha: args.reg_alpha,
                min_split_gain: args.min_split_gain,
                deterministic: args.deterministic,
                train_fraction: 0.8,
                include_xgb_depthwise: args.include_xgb_depthwise,
                pin_cpus: args.pin_cpus,
                work_dir: args.work_dir,
                lightgbm_bin: args.lightgbm_bin,
                xgboost_bin: args.xgboost_bin,
                perf_stat: args.perf_stat,
                require_oracles: args.require_oracles,
            };
            let report = run_oracle_compare(&cfg)?;
            let md = render_oracle_compare_markdown(&report);
            print!("{md}");
            if let Some(md_path) = &args.md_out {
                write_text_file(&md, md_path)?;
            }
            if let Some(json_path) = &args.json_out {
                write_json_file(&report, json_path)?;
            }
            Ok(())
        }
        Command::BenchM1(args) => {
            let cfg = M1BenchConfig {
                suite: args.suite.into(),
                schedule: args.schedule.into(),
                threads: args.threads,
                spin_iters: args.spin_iters,
                smoke: args.smoke,
            };
            let report = run_m1_bench(&cfg)?;
            let md = render_m1_bench_markdown(&report);
            print!("{md}");
            if let Some(md_path) = &args.md_out {
                write_text_file(&md, md_path)?;
            }
            if let Some(json_path) = &args.json_out {
                write_json_file(&report, json_path)?;
            }
            Ok(())
        }
        Command::BenchM2(args) => {
            let cfg = M2BenchConfig {
                suite: args.suite.into(),
                scale: args.scale.into(),
                threads: args.threads,
                spin_iters: args.spin_iters,
                deterministic: args.deterministic.into(),
                backend: args.backend.into(),
                smoke: args.smoke,
                perf_stat: args.perf_stat,
                pin_cpus: args.pin_cpus,
            };
            if let Some(worker_spec) = args.perf_worker {
                return run_m2_perf_worker(&cfg, &worker_spec);
            }
            let report = run_m2_bench(&cfg)?;
            let md = render_m2_bench_markdown(&report);
            print!("{md}");
            if let Some(md_path) = &args.md_out {
                write_text_file(&md, md_path)?;
            }
            if let Some(json_path) = &args.json_out {
                write_json_file(&report, json_path)?;
            }
            Ok(())
        }
        Command::BenchM3(args) => {
            let cfg = M3BenchConfig {
                suite: args.suite.into(),
                scale: args.scale.into(),
                workloads: args.workload.resolve(),
                seed: args.seed,
                threads: args.threads,
                spin_iters: args.spin_iters,
                backend: args.backend.into(),
                smoke: args.smoke,
                n_estimators: args.n_estimators,
                learning_rate: args.learning_rate,
                num_leaves: args.num_leaves,
                max_bin: args.max_bin,
                max_depth: args.max_depth,
                min_child_samples: args.min_child_samples,
                min_child_weight: args.min_child_weight,
                reg_lambda: args.reg_lambda,
                reg_alpha: args.reg_alpha,
                min_split_gain: args.min_split_gain,
                deterministic: args.deterministic,
                include_depthwise: args.include_depthwise,
                train_fraction: 0.8,
                pin_cpus: args.pin_cpus,
                work_dir: args.work_dir,
                lightgbm_bin: args.lightgbm_bin,
                xgboost_bin: args.xgboost_bin,
                perf_stat: args.perf_stat,
                require_oracles: args.require_oracles,
            };
            if let Some(worker_spec) = args.perf_worker {
                return run_m3_perf_worker(&cfg, &worker_spec);
            }
            let report = run_m3_bench(&cfg)?;
            let md = render_m3_bench_markdown(&report);
            print!("{md}");
            if let Some(md_path) = &args.md_out {
                write_text_file(&md, md_path)?;
            }
            if let Some(json_path) = &args.json_out {
                write_json_file(&report, json_path)?;
            }
            Ok(())
        }
        Command::BenchM4(args) => {
            let cfg = M4BenchConfig {
                suite: args.suite.into(),
                scale: args.scale.into(),
                workloads: args.workload.resolve(),
                seed: args.seed,
                threads: args.threads,
                repeats: args.repeats,
                spin_iters: args.spin_iters,
                backend: args.backend.into(),
                smoke: args.smoke,
                n_estimators: args.n_estimators,
                learning_rate: args.learning_rate,
                num_leaves: args.num_leaves,
                deterministic: args.deterministic,
                train_fraction: 0.8,
                pin_cpus: args.pin_cpus,
                work_dir: args.work_dir,
                lightgbm_bin: args.lightgbm_bin,
                xgboost_bin: args.xgboost_bin,
                perf_stat: args.perf_stat,
                require_oracles: args.require_oracles,
            };
            if let Some(worker_spec) = args.perf_worker {
                return run_m4_perf_worker(&cfg, &worker_spec);
            }
            let report = run_m4_bench(&cfg)?;
            let md = render_m4_bench_markdown(&report);
            print!("{md}");
            if let Some(md_path) = &args.md_out {
                write_text_file(&md, md_path)?;
            }
            if let Some(json_path) = &args.json_out {
                write_json_file(&report, json_path)?;
            }
            Ok(())
        }
        Command::BenchM5(args) => {
            let cfg = M5BenchConfig {
                suite: args.suite.into(),
                scale: args.scale.into(),
                seed: args.seed,
                threads: args.threads,
                repeats: args.repeats,
                spin_iters: args.spin_iters,
                n_estimators: args.n_estimators,
                learning_rate: args.learning_rate,
                num_leaves: args.num_leaves,
                deterministic: args.deterministic,
                train_fraction: 0.8,
                smoke: args.smoke,
                perf_stat: args.perf_stat,
                pin_cpus: args.pin_cpus,
                work_dir: args.work_dir,
                lightgbm_bin: args.lightgbm_bin,
                xgboost_bin: args.xgboost_bin,
                require_oracles: args.require_oracles,
            };
            if let Some(worker_spec) = args.perf_worker {
                return run_m5_perf_worker(&cfg, &worker_spec);
            }
            let report = run_m5_bench(&cfg)?;
            let md = render_m5_bench_markdown(&report);
            print!("{md}");
            if let Some(md_path) = &args.md_out {
                write_text_file(&md, md_path)?;
            }
            if let Some(json_path) = &args.json_out {
                write_json_file(&report, json_path)?;
            }
            Ok(())
        }
        Command::BenchM6(args) => {
            let cfg = M6BenchConfig {
                suite: args.suite.into(),
                scale: args.scale.into(),
                threads: args.threads,
                repeats: args.repeats,
                spin_iters: args.spin_iters,
                seed: args.seed,
                smoke: args.smoke,
                perf_stat: args.perf_stat,
                pin_cpus: args.pin_cpus,
                work_dir: args.work_dir,
                lightgbm_bin: args.lightgbm_bin,
                xgboost_bin: args.xgboost_bin,
                require_oracles: args.require_oracles,
                train_fraction: 0.8,
            };
            if let Some(worker_spec) = args.perf_worker {
                return run_m6_perf_worker(&cfg, &worker_spec);
            }
            let report = run_m6_bench(&cfg)?;
            let md = render_m6_bench_markdown(&report);
            print!("{md}");
            if let Some(md_path) = &args.md_out {
                write_text_file(&md, md_path)?;
            }
            if let Some(json_path) = &args.json_out {
                write_json_file(&report, json_path)?;
            }
            Ok(())
        }
        Command::BenchM7(args) => {
            let cfg = M7BenchConfig {
                suite: args.suite.into(),
                scale: args.scale.into(),
                threads: args.threads,
                repeats: args.repeats,
                spin_iters: args.spin_iters,
                seed: args.seed,
                smoke: args.smoke,
                perf_stat: args.perf_stat,
                pin_cpus: args.pin_cpus,
                train_fraction: 0.8,
            };
            if let Some(worker_spec) = args.perf_worker {
                return run_m7_perf_worker(&cfg, &worker_spec);
            }
            let report = run_m7_bench(&cfg)?;
            let md = render_m7_bench_markdown(&report);
            print!("{md}");
            if let Some(md_path) = &args.md_out {
                write_text_file(&md, md_path)?;
            }
            if let Some(json_path) = &args.json_out {
                write_json_file(&report, json_path)?;
            }
            Ok(())
        }
        Command::BenchV02(args) => {
            let cfg = V02BenchConfig {
                suite: args.suite.into(),
                scale: args.scale.into(),
                threads: args.threads,
                repeats: args.repeats,
                spin_iters: args.spin_iters,
                seed: args.seed,
                smoke: args.smoke,
            };
            let report = run_v02_bench(&cfg)?;
            let md = render_v02_bench_markdown(&report);
            print!("{md}");
            if let Some(md_path) = &args.md_out {
                write_text_file(&md, md_path)?;
            }
            if let Some(json_path) = &args.json_out {
                write_json_file(&report, json_path)?;
            }
            Ok(())
        }
        Command::BenchComplex(args) => {
            let scenarios = parse_scenario_filter(&args.scenario)?;
            let scale: ComplexScale = args.scale.into();
            let is_smoke = args.smoke || matches!(scale, ComplexScale::Smoke);
            let sample_interval_ms = args.load_interval_ms.unwrap_or(if is_smoke {
                SMOKE_LOAD_SAMPLE_INTERVAL_MS
            } else {
                DEFAULT_LOAD_SAMPLE_INTERVAL_MS
            });
            let cfg = ComplexBenchConfig {
                scale,
                scenarios,
                threads: args.threads,
                repeats: args.repeats,
                spin_iters: args.spin_iters,
                seed: args.seed,
                smoke: args.smoke,
                allow_loaded: args.allow_loaded,
                load_thresholds: HostLoadThresholds {
                    max_avg_cpu_pct: args.max_avg_cpu_pct,
                    max_peak_cpu_pct: args.max_peak_cpu_pct,
                    min_free_ram_gib: args.min_free_ram_gib,
                    sample_count: args.load_samples,
                    sample_interval_ms,
                },
                compare_isa_json: args.compare_isa_json,
            };
            let report = run_complex_bench(&cfg)?;
            let md = render_complex_bench_markdown(&report);
            print!("{md}");
            if let Some(md_path) = &args.md_out {
                write_text_file(&md, md_path)?;
            }
            if let Some(json_path) = &args.json_out {
                write_json_file(&report, json_path)?;
            }
            Ok(())
        }
        Command::BenchRivals(args) => {
            let cfg = RivalsBenchConfig {
                suite: args.suite.into(),
                scale: args.scale.into(),
                threads: args.threads,
                repeats: args.repeats,
                spin_iters: args.spin_iters,
                seed: args.seed,
                smoke: args.smoke,
                python_bin: args.python_bin,
                rscript_bin: args.rscript_bin,
                driver_script: args.driver_script,
                work_dir: args.work_dir,
            };
            let report = run_rivals_bench(&cfg)?;
            let md = render_rivals_bench_markdown(&report);
            print!("{md}");
            if let Some(md_path) = &args.md_out {
                write_text_file(&md, md_path)?;
            }
            if let Some(json_path) = &args.json_out {
                write_json_file(&report, json_path)?;
            }
            Ok(())
        }
        Command::BenchRRivals(args) => {
            let cfg = RRivalsBenchConfig {
                suite: args.suite.into(),
                scale: args.scale.into(),
                threads: args.threads,
                repeats: args.repeats,
                spin_iters: args.spin_iters,
                seed: args.seed,
                smoke: args.smoke,
                rscript_bin: args.rscript_bin,
                r_libs_dir: args.r_libs_dir,
                driver_script: args.driver_script,
                work_dir: args.work_dir,
            };
            let report = run_r_rivals_bench(&cfg)?;
            let md = render_r_rivals_bench_markdown(&report);
            print!("{md}");
            if let Some(md_path) = &args.md_out {
                write_text_file(&md, md_path)?;
            }
            if let Some(json_path) = &args.json_out {
                write_json_file(&report, json_path)?;
            }
            Ok(())
        }
        Command::BenchRivalsExt(args) => {
            if let Some(spec) = args.scale_worker {
                return run_rivals_ext_scale_worker(&spec);
            }
            let cfg = RivalsExtBenchConfig {
                suite: args.suite.into(),
                scale: args.scale.into(),
                threads: args.threads,
                repeats: args.repeats,
                spin_iters: args.spin_iters,
                seed: args.seed,
                smoke: args.smoke,
                python_bin: args.python_bin,
                data_dir: args.data_dir,
                driver_script: args.driver_script,
                work_dir: args.work_dir,
                isolate_arborsum_scale_rss: true,
            };
            let report = run_rivals_ext_bench(&cfg)?;
            let md = render_rivals_ext_bench_markdown(&report);
            print!("{md}");
            if let Some(md_path) = &args.md_out {
                write_text_file(&md, md_path)?;
            }
            if let Some(json_path) = &args.json_out {
                write_json_file(&report, json_path)?;
            }
            Ok(())
        }
    }
}

fn main() -> ExitCode {
    let cli = Cli::parse();
    match run(cli) {
        Ok(()) => ExitCode::SUCCESS,
        Err(err) => {
            eprintln!("arborsum-bench error: {err}");
            ExitCode::FAILURE
        }
    }
}
