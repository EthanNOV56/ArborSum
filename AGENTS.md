# AGENTS.md — ArborSum Engineering Guidelines

This document defines the architectural invariants, numerical standards, safety discipline, and verification gates for **ArborSum** (`arborsum`).

> **Scope separation:** This file governs engineering workflow and verification standards. User and architecture documentation lives under [docs/ARCHITECTURE.md](docs/ARCHITECTURE.md).

---

## 1. Engineering Decision Principles

Prioritize **correctness, numerical accuracy, CPU performance, then composability**, in that order.

1. **Caller-first design:** Start from a concrete workload, a reproducible input, and the exact contract (output or explicit error) required. Avoid speculative abstractions, unused traits, or empty scaffolding.
2. **Replace, don't append:** Never leave dead shims, parallel legacy code paths, or uncalled `pub` helpers behind after a refactor.
3. **Strict honesty:** Never claim an unbuilt crate, unverified numerical parity, or unexecuted benchmark as complete. Distinguish measured numbers from estimates.
4. **Explicit failure semantics:** Reject invalid inputs, unsupported configurations, and degenerate states with structured errors rather than silently clamping or producing `NaN`/`inf`.
5. **Portability & anti-overfitting red line (no machine- or benchmark-specific hacking):** Every optimization in library crates must be a principled, first-principles algorithm (e.g., cache-hierarchy tiling, portable/runtime-dispatched SIMD kernels, lock-free synchronization, guided/dynamic load balancing, work-proportional thread sizing) that generalizes across homogeneous servers (`x86_64`/`aarch64`), heterogeneous P/E CPUs, and arbitrary thread counts (`1..N`). Strictly forbid hardcoded host core counts, CPU-model sniffing, benchmark/dataset-shape triggers, or unprincipled single-machine magic constants tuned to a specific development host or benchmark suite.

---

## 2. Workspace & Dependency Invariants

- **Acyclic layers:** `arborsum-core` (L0) -> `arborsum-gbdt` / `arborsum-forest` / `arborsum-shap` (L1) -> `arborsum` (L2) -> `arborsum-bench` (dev). Never introduce upward or cyclic dependencies.
- **Zero heavy core dependencies:** `arborsum-core` must remain pure Rust with zero C/C++ FFI and no mandatory heavyweight dependencies (e.g., `arrow`, `polars`, `pyo3`).
- **Edition:** Rust 2024 across all workspace crates; zero compiler or `clippy` warnings on workspace targets.

---

## 3. Unsafe, SIMD & Concurrency Discipline

ArborSum defaults to safe Rust and permits targeted `unsafe` in performance-critical primitives and hot loops (custom barrier thread pool, 64-byte aligned scratch arenas, SIMD intrinsics, partitioning kernels, and vetted inner loops) under strict rules:

1. **Isolation & justification:** Prefer safe Rust by default (`#![forbid(unsafe_code)]` wherever safe code matches optimal codegen). Targeted `unsafe` is permitted in any performance-critical crate or module (including `arborsum-core::tree::predict` or L1 algorithm crates when justified) **strictly when** all five gates hold:
   - `--release` A/B profiling demonstrates genuine, measurable speedup (never add gratuitous `unsafe` where safe Rust compiles equally fast);
   - `unsafe` is isolated behind `#![deny(unsafe_code)]` with minimal, localized `#[allow(unsafe_code)]`, plus workspace-enforced `unsafe_op_in_unsafe_fn`, `undocumented_unsafe_blocks`, and `multiple_unsafe_ops_per_block`;
   - every `unsafe` block and `unsafe fn` carries a complete `// SAFETY:` proof;
   - an exact safe scalar oracle passes `0`-ULP differential tests; and
   - Miri strict-provenance (and `+avx2` where applicable) passes cleanly.
2. **Explicit `// SAFETY:` proofs:** Every `unsafe` block and `unsafe fn` must document the exact aliasing, alignment, bounds, and memory-ordering invariants that make it sound.
3. **Scalar oracle parity:** Every SIMD or `unsafe` hot kernel must have an independent safe scalar reference implementation tested against it via `0`-ULP differential unit and property tests (including tail lengths, unaligned sizes, and extreme float values), adhering to the Independent-Oracle Rule in §4.
4. **Sanitizer & Miri gate:** Run Miri (strict provenance, plus `+avx2` where applicable) on pure-logic unsafe primitives and AddressSanitizer where applicable before merging unsafe changes.
5. **Zero iteration-loop heap allocations:** Hot training and inference loops must reuse pre-allocated arena buffers rather than allocating per tree or per node.

---

## 4. Numerical Rigor, Independent Oracles & Determinism Invariants

- **Precision split:** Sample-level `(grad, hess)` defaults to `f32` (with opt-in `GradHessPrecision::F64`); histogram accumulators, split gains, leaf values, and score updates accumulate in `f64`.
- **Independent-Oracle Rule (safe & unsafe alike):** Every SIMD/`unsafe` kernel and every safe algorithmic fast-path (e.g., pruning bounds, threshold pre-filters, fused loops, quantized/bundled paths, leaf renewal, exact/histogram splitters) must be differentially verified against an **independent** reference implementation (exact mathematical definition, unpruned naive scan, finite differences, or brute-force enumeration).
  - **No shared shortcuts:** The oracle must **never** call non-trivial pruning, threshold-filtering, early-skip, or approximation helpers shared with the optimized code path (preventing tautological `0`-ULP agreement when both paths share an unsound bound).
  - **Mandatory adversarial numerical vectors:** Differential and property tests must include extreme target/weight scales (`1e-50`, `1e-9`, `1.0`, `1e8`, `1e13`), subnormals, `2^40`-scale row-order vs. bin-bucketed accumulation drift, `NaN`/`±inf`/`±0.0`, constant/all-`NaN` columns, and degenerate ranking groups.
- **No silent cancellation or NaN leaks:** Explicitly test histogram subtraction (`parent - smaller_child`) against exact recomputation on deep trees, extreme sample weights, and the adversarial numerical vectors above.
- **Determinism contract:** Same-thread-count runs must be deterministic by default. Under `deterministic = true`, `1T` and `NT` executions must match bit-for-bit (`0` ULP) within each parallel mode.

---

## 5. Tiered Oracle & Benchmark Policy

Not every `pub` getter or builder warrants a standalone benchmark, but every hot computational path and mathematical contract requires explicit coverage. Classify every `pub` API change into one of three tiers (aligned with [docs/developer/benchmark-plan.md](docs/developer/benchmark-plan.md)):

| Tier | Scope | Required Oracle Gate | Required Benchmark Gate |
| :--- | :--- | :--- | :--- |
| **Tier A (Hot Paths & Core Modes)** | All `unsafe`/SIMD kernels; safe algorithmic fast-paths & pruning filters; every `Objective`, `BoostingType`, `SplitStrategy`, `GradHessPrecision`, and `TreeShapAlgorithm`/interaction mode; all input view layouts (`RowMajor`, packed & strided `ColMajor`, `Csr`); sequential (`*_seq_into`) vs. parallel inference and leaf routing. | **Mandatory on PR:** Independent oracle (§4) + `1T == NT` (`deterministic = true`) and `seq == parallel` (`0`-ULP) parity + adversarial numerical vectors; **Cross-Ecosystem Rival Parity Gate** where mature ecosystem equivalents exist (e.g., LightGBM, XGBoost, CatBoost, scikit-learn, upstream `shap`). | **Mandatory on PR:** Reproducible `--release` benchmark entry in `arborsum-bench` measuring both **`1T` and `NT`** (and micro-batch crossover where applicable), plus **Cross-Ecosystem Rival Speed Gate** (`1T`/`NT`) via portable, out-of-repo-discoverable `arborsum-bench` drivers (no FFI/heavy deps in core crates, no hardcoded local paths). |
| **Tier B (Composite Contracts & Invariants)** | Cross-feature interactions and stateful orchestration (e.g., `L1`/`Quantile`/`Mape` leaf renewal × monotone constraints × `path_smooth`, early stopping with `0`-tree baseline & unexhausted patience, scale equivariance `1e-50..1e13`, `HonestConfig` × custom split rules × OOB/kernel weights, pre-flight memory estimators). | **Mandatory on PR:** Composite property / invariant oracle tests covering boundary & failure modes. | Optional (covered transitively by Tier A end-to-end workloads unless profiling shows regression). |
| **Tier C (Ergonomic Surface)** | Fluent config builders, read-only accessors, `into_ensemble` ownership moves, error display formatting, and L2 `arborsum` facade re-exports. | Unit / smoke / compile-time contract tests. | None. |

---

## 6. Build Budget & Verification Gates

- **Serialize Cargo builds:** Never run concurrent `cargo` builds/tests against the same `target/` directory. Respect local CPU/RAM budgets (`CARGO_BUILD_JOBS=4` for background builds when parallel tasks are active).
- **Pre-commit & PR verification checklist:**
  - `cargo test --workspace` passes with zero warnings.
  - `cargo clippy --workspace --all-targets -- -D warnings` passes cleanly.
  - Every new or modified **Tier A** hot path, kernel, objective, split strategy, view layout, or SHAP mode ships with an **independent oracle** (§4), a **`1T` + `NT` benchmark entry** in `arborsum-bench` (§5), and **cross-ecosystem rival parity & speed verification** (against mature rivals like LightGBM, XGBoost, CatBoost, scikit-learn, or upstream `shap` via portable, out-of-repo-discoverable `arborsum-bench` drivers) wherever an equivalent exists.
  - Unsafe primitives pass scalar-equivalence differential tests and Miri/ASan checks where changed.
  - **Portability & anti-local-hacking audit:** Performance changes contain zero hardcoded host core counts, CPU-model sniffing, benchmark/dataset-shape triggers, or unprincipled single-machine magic constants (§1.5); heuristics are justified by first-principles algorithmic or cache-hierarchy invariants.
  - Benchmark changes report reproducible `--release` timings and hardware-counter observations (`perf stat` when investigating hot paths).
- **OSS hygiene red line:** Never commit machine-local absolute paths, personal notes, credentials, local `[patch]` overrides, or temporary scratch files. Every relative markdown link in `README.md`, `AGENTS.md`, and `docs/**` must point to an existing tracked file.
