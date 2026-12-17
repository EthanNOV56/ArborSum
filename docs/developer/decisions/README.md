# Architecture Decision Records (ADRs)

This directory records the foundational engineering decisions that define ArborSum's crate boundaries, numerical contracts, performance design, and interoperability model.

| ID | Title | Status | Scope |
| --- | --- | :---: | --- |
| [**ADR-001**](ADR-001-zero-dep-core-and-unsafe-isolation.md) | Zero-Dependency Core & Strict `unsafe` Isolation | Accepted | Workspace, `arborsum-core`, all L1/L2 crates |
| [**ADR-002**](ADR-002-deterministic-histogram-and-efb-architecture.md) | Deterministic Histogram Accumulation, EFB & Cost-Model Switching | Accepted | `arborsum-core` (`dataset`, `kernels`), `arborsum-gbdt` |
| [**ADR-003**](ADR-003-zero-dep-interop-and-universal-tree-ir.md) | Zero-Dependency Model Interoperability & Universal Flat Tree IR | Accepted | `arborsum-core` (`tree`, `io`), `arborsum-gbdt`, `arborsum-forest`, `arborsum-shap` |
