# ArborSum Documentation

Welcome to the living documentation for **ArborSum** (`v0.3.0`) — a pure-Rust, CPU-first suite for histogram GBDT, CART/Random Forest/ExtraTrees/Isolation Forest ensembles, exact TreeSHAP interpretability, high-throughput CPU inference, and LightGBM/XGBoost model interoperability.

The documentation is structured into **three pillars**, each serving a distinct audience and engineering purpose:

---

## Pillar 1 — User Guide

Practical tutorials, recipes, and integration patterns for Rust application developers and downstream libraries.

- [**User Guide**](user-guide/README.md) — Crate selection, zero-copy matrix views & two-pass streaming quantization, histogram GBDT (16 objectives, 17 metrics, `Gbdt`/`Rf`/`Dart`, `LeafWise`/`DepthWise`/`Oblivious`, `SeparateTrees`/`VectorLeaf`, `f32`/`f64` targets & gradient precision, custom traits, `with_train_rows`, `fit_continue`, categoricals, GOSS, constraints, `rtol` early stopping, memory estimation), CART / Random Forest / ExtraTrees / Isolation Forest (histogram & exact splitters, honesty, clustered/stratified/paired `SamplingStrategy`, `ForestLeafMembership`, `SparseKernelWeights` + `KernelWeightsWorkspace` + CSR `weighted_quantiles_into`, custom exact & histogram split builders with `NodeRelabeler`, `EntropyLn`, `node_impurities`), exact Linear / Path-Dependent / Interventional / reusable-workspace interaction TreeSHAP, `CompiledPredictPlan` & pool-free sequential inference, and `.arbor` v3 / JSON v3 / LightGBM / XGBoost codecs.
- **Per-Crate Quickstarts:**
  - [`arborsum`](../crates/arborsum/README.md) (L2 facade)
  - [`arborsum-core`](../crates/arborsum-core/README.md) (L0 runtime, storage, kernels, IR, codecs)
  - [`arborsum-gbdt`](../crates/arborsum-gbdt/README.md) (L1 histogram GBDT)
  - [`arborsum-forest`](../crates/arborsum-forest/README.md) (L1 CART, Random Forest, ExtraTrees, Isolation Forest)
  - [`arborsum-shap`](../crates/arborsum-shap/README.md) (L1 Path-Dependent, Linear, & Interventional TreeSHAP)

---

## Pillar 2 — Verification & Benchmarks

Empirical evidence, cross-framework parity matrices, adversarial numerical boundary proofs, and reproducible benchmark commands.

- [**Benchmarks & Hardware Provenance**](BENCHMARKS.md) — Hardware-separated measured `--release` results across `x86_64` Linux AVX2 (cross-ecosystem rivals) and `x86_64` Windows AVX-512 (`bench-complex` S1–S8 Roofline progression & `LinearSpan 0.1.6` A/B).
- [**Verification Overview**](verification/README.md) — Testing gates (`cargo test`, `clippy`, `doc`, `deny`, MSRV 1.89, 3-mode Miri `miri` / `miri-avx2` / `miri-avx512`, zero-allocation allocator audits, 11/11 public-API independent oracles, and `publish-check`).
- [**Cross-Ecosystem Parity**](verification/cross-ecosystem-parity.md) — Live bidirectional LightGBM v4 `.txt` and XGBoost v3.5.0 `.json` prediction parity (`<= 1e-12` / `<= 1e-5` `f32`), 9-objective training convergence parity, Fisher categorical parity, and TreeSHAP axiom proofs.
- [**Adversarial Numerical Boundaries**](verification/adversarial-numerical-boundaries.md) — Documented catalogue of IEEE-754, cancellation, routing, categorical, EFB, quantile-renewal, forest-impurity, and TreeSHAP corner cases neutralized in ArborSum.
- [**Reproducibility Manifest**](verification/reproducibility-manifest.md) — Exact `--release` benchmark tables (measured M5 & M6 results at 6T P-core and 14T hybrid topologies, plus M7 benchmark suite protocol), hardware PMU counters (`perf stat`), and reproduction recipes.

---

## Pillar 3 — Developer Reference

Architectural invariants, Architecture Decision Records (ADRs), per-crate API specifications, and mathematical algorithm references for contributors and downstream systems engineers.

- [**Developer Reference Hub**](developer/README.md)
- **Architecture:**
  - [Top-Level Architecture & Roadmap](ARCHITECTURE.md)
  - [System Architecture Overview](developer/architecture/overview.md)
  - [Verification & Differential Oracle Architecture](developer/architecture/verification-and-oracles.md)
- **Architecture Decision Records (ADRs):**
  - [ADR Index](developer/decisions/README.md)
  - [ADR-001: Pure-Rust Core & Strict `unsafe` Isolation](developer/decisions/ADR-001-zero-dep-core-and-unsafe-isolation.md)
  - [ADR-002: Deterministic Histogram Accumulation, EFB & Cost-Model Switching](developer/decisions/ADR-002-deterministic-histogram-and-efb-architecture.md)
  - [ADR-003: Zero-Dependency Model Interoperability & Universal Flat Tree IR](developer/decisions/ADR-003-zero-dep-interop-and-universal-tree-ir.md)
- **Crate Specifications:**
  - [Specifications Index](developer/specifications/README.md)
  - [`arborsum-core`](developer/specifications/arborsum-core.md) · [`arborsum-gbdt`](developer/specifications/arborsum-gbdt.md) · [`arborsum-forest`](developer/specifications/arborsum-forest.md) · [`arborsum-shap`](developer/specifications/arborsum-shap.md) · [`arborsum`](developer/specifications/arborsum.md)
- **Algorithm References:**
  - [Algorithms Index](developer/algorithms/README.md)
  - [Parallel Runtime, Scratch Arenas & Sample Partitioning](developer/algorithms/parallel-arena-and-partition.md)
  - [Quantization, Exclusive Feature Bundling & Row-Wise Cost Model](developer/algorithms/binning-efb-and-cost-model.md)
  - [Histogram SIMD Kernels & GBDT Objectives / Split Finding](developer/algorithms/histogram-simd-and-gbdt-objectives.md)
  - [Model Interoperability Codecs & Branchless CPU Inference](developer/algorithms/interop-and-branchless-inference.md)
  - [Forest Ensembles, Isolation Forest & Exact TreeSHAP](developer/algorithms/forest-and-treeshap.md)

---

## Governance & Project Links

- [Project Overview](../README.md)
- [Engineering Guidelines](../AGENTS.md)
- [Changelog](../CHANGELOG.md)
- [Brand Assets](../assets/README.md)
