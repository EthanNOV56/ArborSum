<h1 align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="assets/dark/logo.svg">
    <img src="assets/light/logo.svg" alt="ArborSum" width="480">
  </picture>
</h1>

<p align="center"><em>It all comes down to a leaf.</em></p>

**ArborSum** is a pure-Rust library for tree models. It aims to be a reference implementation for training, inference, and explanation across algorithms and hardware backends. The first backend targets CPUs, with an emphasis on numerical accuracy, predictable memory use, and speed.

Today you can quantize dense, sparse, or row-subset data, train leaf-wise, depth-wise, and symmetric oblivious (`ObliviousTree`) histogram GBDT models — with both separate-tree and multi-output vector-leaf layouts — across sixteen built-in objectives (including `Gamma`, `MultiRMSE`, `MultiQuantile`, and `NormalNLL`) plus a hardened custom objective/metric substrate with `Gbdt`/`Rf`/`Dart` boosting modes, `fit_continue` continuation, zero-copy `with_train_rows`, native `f32`/`f64` targets and gradient precision, Fisher categorical partitioning, GOSS, monotone and interaction constraints, incremental `rtol` early stopping, and pre-flight memory estimation, fit CART, Random Forest, ExtraTrees (both histogram and exact splitters), and continuous Isolation Forest ensembles (honest subsampling, clustered/stratified/paired half-sample `SamplingStrategy`, leaf-membership sparse kernel weights with CSR `weighted_quantiles_into`, custom exact and quantized histogram split builders with `NodeRelabeler`, `Gini`/`Entropy`/`EntropyLn`, exact OOB scoring, node impurities, and MDI importances), compute exact Path-Dependent, Gauss-Legendre Linear, pairwise-interaction, and Interventional TreeSHAP explanations across any greedy or oblivious, scalar or multi-output ensemble, run single-row, batched, leaf-matrix, range-prefix, or pool-free sequential CPU inference, and serialize or exchange models via zero-dependency `.arbor` v3 binary, RFC-8259 JSON v3 (v1/v2 backward-compatible), LightGBM `.txt`, and XGBoost `.json` codecs.

[Documentation](docs/README.md) · [User Guide](docs/user-guide/README.md) · [Benchmarks](docs/BENCHMARKS.md) · [Verification](docs/verification/README.md) · [Architecture](docs/ARCHITECTURE.md) · [Changelog](CHANGELOG.md) · [Engineering guidelines](AGENTS.md) · [Brand assets](assets/README.md)

## A classification tree for the logo

The name comes from *arboretum*, a collection of living trees, with a nod to Rust in Arbo**rS**um. Four leaves frame a [summation sign (Σ)](assets/construction.svg), and their [veins trace different tree models](assets/leaf-models.svg).

Pick a leaf from the logo and answer two questions. For example, the gold leaf has a notched tip and a fan shape. Following **Yes → Yes** takes you to the ginkgo.

<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="assets/dark/classification-tree.svg">
    <img src="assets/light/classification-tree.svg" width="900" alt="A classification tree for the four illustrated leaves. With no tip notch, three leaflets indicate maple and a single blade indicates zelkova. With a notched tip, a fan shape indicates ginkgo and the other shape indicates Chinese tulip tree.">
  </picture>
</p>

<details>
<summary>Follow the same branches in Rust</summary>

This hand-built `FlatTree` illustrates inference on the four drawings. Each row encodes three features in order — notched tip, three leaflets, fan shape. A value of `0.0` follows the left branch and `1.0` follows the right. Each prediction visits only two of the three splits.

```rust
use arborsum::core::{FlatTree, Result, TreeNode};

fn main() -> Result<()> {
    let nodes = [
        TreeNode::numerical_split(0, 0.5, 1, 2, true, 0), // Notched tip?
        TreeNode::numerical_split(1, 0.5, 3, 4, true, 1), // Three leaflets?
        TreeNode::numerical_split(2, 0.5, 5, 6, true, 1), // Fan-shaped?
        TreeNode::leaf(0.0, 0, 2), // Zelkova
        TreeNode::leaf(1.0, 1, 2), // Three-flowered maple
        TreeNode::leaf(2.0, 2, 2), // Chinese tulip tree
        TreeNode::leaf(3.0, 3, 2), // Ginkgo
    ];
    let tree = FlatTree::try_new(3, &nodes, None, vec![])?;

    assert_eq!(tree.predict_leaf_f32(&[0.0, 0.0, 0.0])?, 0);
    assert_eq!(tree.predict_leaf_f32(&[0.0, 1.0, 0.0])?, 1);
    assert_eq!(tree.predict_leaf_f32(&[1.0, 0.0, 0.0])?, 2);
    assert_eq!(tree.predict_leaf_f32(&[1.0, 0.0, 1.0])?, 3);
    Ok(())
}
```

</details>

## Build and test

The workspace uses Rust 2024 and requires Rust 1.89 or later. Run these commands from the repository root.

```sh
cargo build --release
cargo test --workspace
cargo clippy --workspace --all-targets -- -D warnings
```

The default build covers the production crates. The workspace tests also cover the benchmark harness.

## Workspace

[`arborsum-core`](crates/arborsum-core/README.md) uses [LinearSpan](https://github.com/EthanNOV56/LinearSpan) for aligned storage, borrowed dense and CSR views, tile transposition and vector arithmetic. Only `linearspan-core` and `linearspan-blas` enter the default production dependency tree. Both are pure Rust. ArborSum manages thread scheduling itself via a cached adaptive-backoff `ThreadPool` (with an optional, off-by-default `feature = "rayon"` backend for outer-Rayon interoperability).

| Layer | Crate | Current scope |
| --- | --- | --- |
| L0 | [`arborsum-core`](crates/arborsum-core/README.md) | LinearSpan `0.1.6` matrix views and vector operations, portable `CpuTopology` & cached/reusable adaptive-backoff `ThreadPool` (plus opt-in `feature = "rayon"` backend and unified `would_parallelize_*` crossovers), aligned buffers, `FloatSlice`/`GradHessF64`, streaming & subset quantization, zero-alloc quantized column decoders & standalone index partitioning, AVX-512 `vpcompressd` / AVX2 partitioning, AVX2/AVX-512 histograms (incl. general $C$-channel SIMD histograms & sufficient-stat accumulators), L1d-tiled `kernels::math` & isolated L0 `vector_hist`/`forest_hist`/`shap_simd` kernels, `FlatTree` & symmetric `ObliviousTree` IR with vector-leaf slabs, `CompiledPredictPlan` branchless AVX-512 (ZMM `16×16` transpose)/AVX2/scalar inference, leaf-matrix/range routing, memory estimators, and `.arbor` v3/JSON v3/LightGBM/XGBoost codecs |
| L1 | [`arborsum-gbdt`](crates/arborsum-gbdt/README.md) | Histogram GBDT trainer (`LeafWise`/`DepthWise`/`Oblivious`; `SeparateTrees`/`VectorLeaf`; `Gbdt`/`Rf`/`Dart`) with 16 built-in objectives, 17 built-in metrics, `f32`/`f64` targets & `GradHessPrecision`, hardened custom `Objective`/`Metric` substrate, `with_train_rows`, `fit_continue`, Fisher categoricals, GOSS, monotone/interaction constraints, `rtol` early stopping, pre-flight memory estimation, and model serialization/export |
| L1 | [`arborsum-forest`](crates/arborsum-forest/README.md) | Safe-Rust CART, Random Forest, ExtraTrees (histogram & exact splitters, honest subsampling, clustered/stratified/paired `SamplingStrategy`, leaf-membership kernel weights + `weighted_quantiles_into`, custom `ExactSplitRule`, `HistogramCustomForestBuilder` + `NodeRelabeler`, and multi-channel vector-leaf `MultiChannelCustomForestBuilder` + `LeafValueEstimator`, `Gini`/`Entropy`/`EntropyLn`, exact OOB, `node_impurities`, MDI), and continuous raw-float Isolation Forest |
| L1 | [`arborsum-shap`](crates/arborsum-shap/README.md) | Safe-Rust exact Gauss-Legendre Linear (`O(TLD)`), division-free Path-Dependent (`O(TLD^2)`), pairwise interaction, and Interventional TreeSHAP over any greedy `FlatTree` or symmetric `ObliviousTree` (scalar & multi-output vector-leaf) `TreeEnsemble` |
| L2 | [`arborsum`](crates/arborsum/README.md) | Public entry point re-exporting the core, GBDT, forest, and TreeSHAP crates |
| Dev | [`arborsum-bench`](crates/arborsum-bench/src/main.rs) | Synthetic workloads, microbenchmarks, Linux performance counters, Tier-A regression suites (`bench-complex` S1–S10, `bench-v02`), and cross-ecosystem comparisons against LightGBM, XGBoost, CatBoost, scikit-learn, `shap`, ONNX Runtime, `lleaves`, Treelite, and YDF |

### Implementation status

- **M0** established the crate boundaries, configuration checks, deterministic random number generators, five synthetic workloads, and the benchmark harness.
- **M1** added a topology-aware thread pool, cache-aligned storage, and reusable training buffers.
- **M2** added two-pass streaming quantization, dense and CSR input views, and scalar and AVX2 sample partitioning.
- **M3** added [histogram and objective kernels](crates/arborsum-core/src/kernels/mod.rs), [flat trees and ensembles](crates/arborsum-core/src/tree/ir.rs), [tiled CPU inference](crates/arborsum-core/src/tree/predict.rs), and the [`arborsum-gbdt`](crates/arborsum-gbdt/src/lib.rs) leaf-wise and depth-wise trainer.
- **M4** added [4-bit `DenseU4` and 16-bit `DenseU16` columns](crates/arborsum-core/src/dataset/column.rs), [Exclusive Feature Bundling (EFB)](crates/arborsum-core/src/dataset/efb.rs), and [`RowMajorMultiValBin`](crates/arborsum-core/src/dataset/row_major_bin.rs) cost-model switching in [`arborsum-gbdt`](crates/arborsum-gbdt/src/builder.rs).
- **M5** added the full [9-objective suite with exact quantile/median leaf renewal](crates/arborsum-gbdt/src/objective.rs), [Fisher optimal categorical partitioning, monotone and interaction constraints](crates/arborsum-gbdt/src/split.rs), GOSS, [10 built-in `Metric` implementations](crates/arborsum-gbdt/src/metrics.rs), incremental [`EvalSet` early stopping](crates/arborsum-gbdt/src/model.rs), and [`bench-m5`](crates/arborsum-bench/src/m5_bench.rs).
- **M6** added [zero-dependency `.arbor` v1 binary, RFC-8259 JSON, and bidirectional LightGBM `.txt` / XGBoost `.json` codecs](crates/arborsum-core/src/io/mod.rs), [`GbdtModel` serialization](crates/arborsum-gbdt/src/io.rs), branchless `FlatArrayTree<6>` / 8-row ILP / `ColMajor` stack-tile inference, squared-guard AVX2 histogram subtraction, LPT dynamic work-stealing with `O(1)` sparse/constant-leaf skips and EFB profitability guard, and [`bench-m6`](crates/arborsum-bench/src/m6_bench.rs).
- **M7** added `#![forbid(unsafe_code)]` [`arborsum-forest`](crates/arborsum-forest/src/lib.rs) (CART, Random Forest, ExtraTrees with centered MSE / factored Gini & Entropy / OOB / MDI, and continuous raw-float Isolation Forest), `#![forbid(unsafe_code)]` [`arborsum-shap`](crates/arborsum-shap/src/lib.rs) (Gauss-Legendre Linear, division-free Path-Dependent, pairwise interaction, and Interventional TreeSHAP over universal `TreeEnsemble`), unified [`arborsum`](crates/arborsum/src/lib.rs) facade exports, `bench-m7` / `publish-check` release verification, and the [3-pillar documentation architecture](docs/README.md).
- **`v0.2.0`** migrated shared storage/view/vector primitives to LinearSpan `0.1.4`, added native `f64` targets/weights and opt-in `GradHessPrecision::F64`, added GBDT parity objectives (`Mape`, `MulticlassOva`, `XeNdcg`) and boosting modes (`Rf`, `Dart`), added early-stopping `rtol`, `into_ensemble`, pre-flight `estimate_training_memory`/`estimate_training_bytes`, `FlatTree` leaf-ID routing, pool-free sequential prediction across all layouts, honest forests with `ForestLeafMembership`/`SparseKernelWeights`, `SplitStrategy::Exact` and custom `ExactSplitRule` forest builders, `ClassificationCriterion::EntropyLn`, and exact `node_impurities`.
- **`v0.2.1`** accelerated GBDT training, CPU inference, TreeSHAP, and Exact Random Forest without breaking changes: added single-entry AVX2 `_mm256_div_pd` unconstrained numerical split scanning (`scan_unconstrained_numerical_split`), fused lock-free histogram subtraction + split evaluation, native 4-buffer AVX2 `ForceColWise` determinism, 64B `HistWorkUnit` work stealing, parallel 64B-slab score updates, multiclass Softmax cached-`exp` + `wave_reduce_3` scaling, portable Hybrid Top-6 `FlatArrayTree` + sparse tail inference, division-free precomputed TreeSHAP edge quadrature tables with dynamic row tiling (`AUTO_PATH_DEPENDENT_MAX_DEPTH = 1`), and native 4B `f32` columns + packed 8B `(f32, u32)` radix sort + selective presorting in Exact RF.
- **`v0.3.0`** bumped MSRV to Rust `1.89`, upgraded to LinearSpan `0.1.6`, and landed `DEFAULT_SPIN_ITERS = 32_768` cached/reusable adaptive-backoff `ThreadPool` with unified small-work `would_parallelize_*` crossovers and optional `feature = "rayon"` backend (`#26`), portable CPUID/sysfs `CpuTopology`, runtime-dispatched AVX-512 kernels (`kernels::math`, `simd_avx512` + SIMD finite validation, `vpcompressd` partition, `vector_hist` `K_TILE = 4` L1d tiling, `forest_hist`, `shap_simd` with `avx512vpopcntdq`, `16x f32` `predict_avx512` + ZMM `16×16` transpose, `#25`), `CompiledPredictPlan` + Top-3 L1d transpose + `B=1` 4-tree pipeline + Oblivious fused `Softmax`, compact symmetric `ObliviousTree` (`D <= 16`) and cold `FlatTree::leaf_values` vector-leaf IR with `.arbor`/JSON v3 codecs (v1/v2 backward-compatible), parallelized `Oblivious` & `FlatTree` `VectorLeaf` GBDT training (`ParallelClassBatcher`, L2 row-tiled `ColWise`, ping-pong `DoubleIndexBuf`, `LambdaRank` multi-query SIMD), `Gamma` / `MultiRMSE` / `MultiQuantile` / `NormalNLL` objectives & metrics, `with_train_rows`, `fit_continue`, `predict_leaf_matrix*`, `predict_block_with_range*`, hardened custom `Objective`/`Metric` substrate (`#19`), `SplitStrategy::Exact` ExtraTrees, `#21`/`#27` domain-neutral extensible L0/L1 substrates (general $C$-channel SIMD histograms, quantized column decoders, standalone index partitioning, SIMD sufficient-stat accumulators, `NodeRelabeler`, `HistogramCustomForestBuilder`, `MultiChannelCustomForestBuilder` + `LeafValueEstimator`, `SamplingStrategy`, `KernelWeightsWorkspace`, CSR `weighted_quantiles_into`), multi-output/oblivious TreeSHAP with reusable interaction workspaces & barrier-fused `±Inf` validation, and `bench-complex` S1–S10 + cross-ecosystem benchmark harnesses (`bench-v02`, `bench-rivals`, `bench-rivals-ext`, `bench-r-rivals`).

## Development and benchmarks

See [docs/BENCHMARKS.md](docs/BENCHMARKS.md) for measured cross-platform (`x86_64` Linux AVX2 & `x86_64` Windows AVX-512) benchmark results and hardware provenance. The [justfile](justfile) provides shortcuts for local checks and benchmarks. Install [just](https://github.com/casey/just) to use them.

```sh
just --list
just ci
just bench-generate --workload all --scale smoke
just bench-m1 --suite all --smoke --threads 4
just bench-m2 --suite all --smoke --threads 4
just bench-m3 --suite all --smoke --threads 4
just bench-m4 --suite all --smoke --threads 4
just bench-m5 --suite all --smoke --threads 4
just bench-m6 --suite all --smoke --threads 4
just bench-m7 --suite all --smoke --threads 4
just publish-check
```

For live comparisons, put `lightgbm` and [`xgb_oracle`](crates/arborsum-bench/tools/xgb_oracle.cpp) on `PATH`, or set `ARBORSUM_LIGHTGBM_BIN` and `ARBORSUM_XGBOOST_BIN`. The following command requires both executables.

```sh
just bench-oracle --workload all --scale smoke --threads 4 --require-oracles
```

<details>
<summary>More development commands</summary>

| Task | Command |
| --- | --- |
| Format or check formatting | `just fmt`, `just fmt-check` |
| Check or test production crates | `just check-prod`, `just test-prod` |
| Build release or profiling binaries | `just build-prod`, `just build-profiling` |
| Check, test, or lint the workspace | `just check`, `just test`, `just clippy` |
| Build documentation | `just doc` |
| Audit dependencies, check MSRV, or dry-run workspace publishing | `just deny`, `just msrv`, `just publish-check` |
| Check core logic and AVX2/AVX-512 kernels under Miri | `just miri`, `just miri-avx2`, `just miri-avx512` |
| Run the S1–S10 complex-scenario regression suite (with Host-Load Gate) | `cargo run --release -p arborsum-bench -- bench-complex --scale standard` |
| Build the benchmark binary | `just bench-build` |

</details>

## License

ArborSum is available under the [MIT License](LICENSE-MIT) or the [Apache License, Version 2.0](LICENSE-APACHE), at your option.
