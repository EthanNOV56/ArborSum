# ArborSum

Pure-Rust, CPU-first tree-model workspace targeting numerical rigor, predictable memory behavior, and explicit CPU performance engineering.

## Workspace Topology

ArborSum is organized as an acyclic Cargo workspace (Rust 2024, MSRV 1.88):

| Layer | Crate | Role |
| :--- | :--- | :--- |
| L0 | `crates/arborsum-core` | Structured errors, cache-aligned gradient/histogram primitives, validated configurations, deterministic PRNG (`SplitMix64` / `Xoshiro256PlusPlus`), topology-aware spin-then-park `ThreadPool`, 64B/128B aligned `AlignedVec` & `TrainingScratchArena`, numerically hardened `BinMapper` & two-pass `StreamingRowBlockBuilder`, 64B-aligned `QuantizedDataset`, zero-allocation AVX2/scalar `DataPartition`, and canonical synthetic workloads |
| L1 | `crates/arborsum-gbdt` | Histogram GBDT crate (M0 validated configuration entry point; full trainer in upcoming milestones) |
| L1 | `crates/arborsum-forest` | Tree ensemble crate (M0 validated `ForestConfig`; Phase 2 CART / Random Forest / ExtraTrees / Isolation Forest) |
| L1 | `crates/arborsum-shap` | TreeSHAP crate (M0 checked `ShapOutputLayout`; Phase 2 exact and linear TreeSHAP) |
| L2 | `crates/arborsum` | Public facade crate re-exporting `core`, `gbdt`, `forest`, `shap`, and `VERSION` |
| Dev | `crates/arborsum-bench` | Non-published synthetic workload generator, Linux `perf stat` wrapper, and LightGBM/XGBoost differential oracle harness (plus companion [xgb_oracle.cpp](crates/arborsum-bench/tools/xgb_oracle.cpp)) |

## Current Status (Milestone M2)

- **M0:** Virtual Cargo workspace, zero-dependency `arborsum-core` primitives, strict non-clamping configuration validation, bit-exact deterministic PRNGs, five reproducible synthetic workloads, L1/L2 crate boundaries, and the `arborsum-bench` LightGBM/XGBoost differential oracle harness.
- **M1:** Topology-aware scoped spin-then-park `ThreadPool` (`CpuTopology`, 128B `CachePadded` / 64B `CacheLineAligned`, static & dynamic work-claiming), Strict-Provenance `AlignedVec` and zero-iteration-allocation `TrainingScratchArena` (`HistogramPool`, `DoubleIndexBuf`, `OrderedGradBuf`, `PerThreadScratch`), GitHub Actions CI/release workflows, MSRV 1.88 + Miri Strict-Provenance gates, and `arborsum-bench bench-m1`.
- **M2:** Numerically hardened `BinMapper` (overflow-free 1-ULP midpoint cuts, subnormal preservation, `-0.0` canonicalization, unseen-`NaN` routing without silent `0.0` coercion), deterministic `ReservoirSampler`, two-pass `StreamingRowBlockBuilder`, zero-copy dense/CSR ingestion views & 64B-aligned `QuantizedDataset` (`Trivial`, `DenseU8`, `SparseU8`, `SparseU16`), zero-allocation branchless scalar & runtime-dispatched AVX2 `DataPartition` (verified under `miri-avx2`), and `arborsum-bench bench-m2`.

See [docs/ARCHITECTURE.md](docs/ARCHITECTURE.md) for the full multi-milestone roadmap and [AGENTS.md](AGENTS.md) for engineering invariants and verification gates.

## Development Commands

This repository uses [`just`](https://github.com/casey/just) for common workspace tasks:

```sh
just --list        # Show available recipes
just fmt           # Format all workspace crates
just fmt-check     # Verify formatting without modifying files
just check-prod    # Type-check production crates only (default-members)
just test-prod     # Run tests on production crates only
just build-prod    # Build release artifacts for production crates only
just build-profiling # Build profiling artifacts with DWARF line tables
just check         # Type-check all workspace targets
just test          # Run all workspace unit and integration tests
just clippy        # Run clippy with -D warnings across all targets
just doc           # Build workspace documentation with -D warnings
just deny          # Audit dependencies, licenses, and advisories via cargo-deny
just msrv          # Verify MSRV 1.88 compatibility on production crates
just miri          # Run Miri Strict Provenance checks on arborsum-core logic & unsafe primitives
just miri-avx2     # Run Miri Strict Provenance checks with AVX2 enabled on arborsum-core partition SIMD kernels
just bench-build   # Build optimized release arborsum-bench binary
just bench-generate --workload all --scale smoke
just bench-oracle --workload all --scale smoke --threads 4
just bench-m1 --suite all --smoke --threads 4
just bench-m2 --suite all --smoke --threads 4
just ci            # Run fmt-check, clippy, test, doc, and deny sequentially
```

To enable live C++ baseline comparisons in `bench-oracle`, place `lightgbm` and `xgb_oracle` on `PATH`, set `ARBORSUM_LIGHTGBM_BIN` / `ARBORSUM_XGBOOST_BIN`, or pass `--lightgbm-bin` / `--xgboost-bin`.

## License

Dual-licensed under either:

- MIT License ([LICENSE-MIT](LICENSE-MIT))
- Apache License, Version 2.0 ([LICENSE-APACHE](LICENSE-APACHE))

at your option.
