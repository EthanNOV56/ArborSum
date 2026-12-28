# ArborSum Developer Reference

This pillar documents ArborSum's internal system design, architectural trade-offs, per-crate API contracts, and mathematical algorithms for contributors, reviewers, and downstream systems engineers building on `arborsum-core` or L1 crates.

---

## Navigation

### Architecture
- [**System Architecture Overview**](architecture/overview.md) — Acyclic crate topology, data-flow pipelines across training/inference/SHAP, memory-alignment invariants, and `unsafe` isolation boundaries.
- [**Verification & Differential Oracle Architecture**](architecture/verification-and-oracles.md) — Testing hierarchy, scalar-vs-SIMD equivalence, Miri strict-provenance gates, `CountingAllocator` zero-allocation tests, $2^p$ Shapley oracles, and the C++ LightGBM/XGBoost oracle harness.

### Architecture Decision Records (ADRs)
- [**ADR Index**](decisions/README.md)
- [**ADR-001**](decisions/ADR-001-zero-dep-core-and-unsafe-isolation.md) — Pure-Rust Core & Strict `unsafe` Isolation
- [**ADR-002**](decisions/ADR-002-deterministic-histogram-and-efb-architecture.md) — Deterministic Histogram Accumulation, Exclusive Feature Bundling & Row-Wise Cost Model
- [**ADR-003**](decisions/ADR-003-zero-dep-interop-and-universal-tree-ir.md) — Zero-Dependency Model Interoperability & Universal Flat Tree IR

### Crate Specifications
- [**Specifications Index**](specifications/README.md)
- [`arborsum-core`](specifications/arborsum-core.md) (L0)
- [`arborsum-gbdt`](specifications/arborsum-gbdt.md) (L1)
- [`arborsum-forest`](specifications/arborsum-forest.md) (L1)
- [`arborsum-shap`](specifications/arborsum-shap.md) (L1)
- [`arborsum`](specifications/arborsum.md) (L2)

### Algorithm References
- [**Algorithms Index**](algorithms/README.md)
- [Parallel Runtime, Scratch Arenas & Sample Partitioning](algorithms/parallel-arena-and-partition.md)
- [Quantization, Exclusive Feature Bundling & Row-Wise Cost Model](algorithms/binning-efb-and-cost-model.md)
- [Histogram SIMD Kernels & GBDT Objectives / Split Finding](algorithms/histogram-simd-and-gbdt-objectives.md)
- [Model Interoperability Codecs & Branchless CPU Inference](algorithms/interop-and-branchless-inference.md)
- [Forest Ensembles, Isolation Forest & Exact TreeSHAP](algorithms/forest-and-treeshap.md)

### Ecosystem, Roadmap & Benchmarks
- [**Ecosystem Coverage & Competitive Capability Matrix**](ecosystem-coverage.md) — Deduplicated `v0.3.0` capability comparison across 7 domains against XGBoost, LightGBM, CatBoost, scikit-learn, Ranger, GRF, YDF, SHAP, Treelite/FIL/ONNX, and Rust rivals.
- [**Phased Roadmap & Future GPU Architecture**](roadmap.md) — Actionable release plan (`v0.3`–`v1.0`) with crate targets, acceptance gates, and zero-dep L0 preparation for `CubeCL`/CUDA GPU backends.
- [**Benchmark & Numerical Parity Plan**](benchmark-plan.md) — Tiered real-world dataset matrix, `bench-complex` S1–S8 with Host-Load Gate, 4-regime inference benchmarks, Forest/SHAP scaling, 8 synthetic stress regimes, parity tolerances, PMU discipline, and GPU harness design.

---

## Engineering Standards

Before contributing code or modifying unsafe primitives, review [`AGENTS.md`](../../AGENTS.md) and [`docs/ARCHITECTURE.md`](../ARCHITECTURE.md).
