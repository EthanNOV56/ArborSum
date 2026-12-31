//! Benchmark runner, hardware-counter instrumentation, and C++ differential oracle harness
//! for ArborSum.
//!
//! `arborsum-bench` is a non-published development crate (`publish = false`) built entirely
//! in safe Rust (`#![forbid(unsafe_code)]`) for:
//!
//! - [`csv_io`]: Buffered `1 MiB` headerless CSV serialization and strict prediction parsing.
//! - [`env_manifest`]: Zero-`build.rs` runtime hardware, toolchain, and Git provenance manifest.
//! - [`parity`]: `f64` prediction parity diagnostics (`max_abs_diff`, `mean_abs_diff`, `rmse`,
//!   `pearson_r`, exact tie-averaged midrank `spearman_rho`) and ground-truth evaluation metrics.
//! - [`perf`]: Wall-clock timing, peak RSS capture, `taskset` CPU pinning outside `perf stat`,
//!   and Linux hybrid-PMU `perf stat -x, --no-scale` CSV parsing.
//! - [`m1_bench`]: Milestone M1 parallel barrier, leaf-histogram, false-sharing, and
//!   scratch-arena micro-benchmarks (`arborsum-bench bench-m1`).
//! - [`m2_bench`]: Milestone M2 streaming quantization and SIMD/branchless sample partitioning
//!   micro-benchmarks (`arborsum-bench bench-m2`).
//! - [`m3_bench`]: Milestone M3 histogram micro-kernels, C++ oracle parity, and CPU inference
//!   latency benchmarks (`arborsum-bench bench-m3`).
//! - [`m4_bench`]: Milestone M4 compression kernels (`DenseU4`/`DenseU16`/EFB), `RowMajorMultiValBin`
//!   mode-switching crossover, and flagship C++ oracle parity benchmarks (`arborsum-bench bench-m4`).
//! - [`m5_bench`]: Milestone M5 Fisher categoricals, 7 new objectives, GOSS, monotone & interaction
//!   constraints, and incremental `EvalSet` early-stopping benchmarks (`arborsum-bench bench-m5`).
//! - [`m6_bench`]: Milestone M6 zero-dependency `.arbor`/JSON serialization, live bidirectional
//!   LightGBM/XGBoost interop, safe branchless/array-layout inference, and CPU training sprint
//!   benchmarks (`arborsum-bench bench-m6`).
//! - [`m7_bench`]: Milestone M7 `arborsum-forest` throughput/OOB/ROC-AUC, `O(TLD^2)` vs `O(TLD)`
//!   TreeSHAP depth scaling, and universal cross-model explainability benchmarks
//!   (`arborsum-bench bench-m7`).
//! - [`v02_bench`]: Tier-A `v0.2.1` regression benchmarks covering packed/strided `ColMajorView`
//!   `push_pass1`, `scan_unconstrained_numerical_split`, `*_f64` & `det_block`/`det_multi_block`
//!   histograms, leaf routing & `*_seq_into` micro-batch sweeps, GBDT `Rf`/`Dart`/`Mape`/
//!   `MulticlassOva`/`XeNdcg`/`F64`, Forest `Exact`/`Honest`/`Custom`/`SparseKernelWeights`, and
//!   SHAP `explain_interactions_block_into` (`arborsum-bench bench-v02`).
//! - [`complex_bench`]: Mandatory Host-Load Pre-Flight Gate and complex-scenario regression suite
//!   (`S1`–`S10`) covering LLC-exceeding (`>128 MiB`) mixed GBDT, high-class `K=7,20` `VectorLeaf`
//!   plus EFB and `18% NaN`, transcendental objectives, deep (`d=12,16`) & short-slice multiclass
//!   forests, 4-regime inference with power-of-2 stride aliasing and leaf matrix, complex TreeSHAP,
//!   composite streaming/continuation pipeline, cross-ISA `0`-ULP determinism hooks, reusable
//!   cached-pool / outer-Rayon K-fold scaling, and extensible multi-channel / L0 primitives
//!   (`arborsum-bench bench-complex`).
//! - [`rivals_bench`]: Cross-ecosystem parity and `1T`/`NT` speed harness comparing ArborSum
//!   against LightGBM, XGBoost, CatBoost, scikit-learn, and upstream `shap`
//!   (`arborsum-bench bench-rivals`).
//! - [`r_rivals_bench`]: Cross-ecosystem R random forest, extra-trees, and honest forest harness comparing
//!   `arborsum-forest` against R `ranger` (RF & ExtraTrees, Reg/Clf, 8k & 50k) and R `grf`
//!   (Honest `regression_forest` + `SparseKernelWeights` vs `grf::get_forest_weights()`)
//!   (`arborsum-bench bench-r-rivals`).
//! - [`rivals_ext_bench`]: Extended cross-ecosystem rival harness covering 4-regime inference
//!   (ONNX Runtime, `lleaves`, Treelite, YDF, LightGBM, XGBoost, CatBoost), real-world public
//!   datasets (California Housing, Covertype), and large-scale synthetic GBDT scaling
//!   (`arborsum-bench bench-rivals-ext`).
//! - [`oracle`]: OSS-clean binary discovery and aligned LightGBM + `xgb_oracle` benchmarking.
//! - [`report`]: Structured `serde_json` and GitHub-Flavored Markdown report rendering.

#![forbid(unsafe_code)]

pub mod complex_bench;
pub mod csv_io;
pub mod env_manifest;
pub mod m1_bench;
pub mod m2_bench;
pub mod m3_bench;
pub mod m4_bench;
pub mod m5_bench;
pub mod m6_bench;
pub mod m7_bench;
pub mod oracle;
pub mod parity;
pub mod perf;
pub mod r_rivals_bench;
pub mod report;
pub mod rivals_bench;
pub mod rivals_ext_bench;
pub mod v02_bench;
