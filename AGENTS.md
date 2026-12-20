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
3. **Scalar oracle parity:** Every SIMD or `unsafe` hot kernel must have an exact safe scalar reference implementation tested against it via `0`-ULP differential unit and property tests (including tail lengths, unaligned sizes, and extreme float values).
4. **Sanitizer & Miri gate:** Run Miri (strict provenance, plus `+avx2` where applicable) on pure-logic unsafe primitives and AddressSanitizer where applicable before merging unsafe changes.
5. **Zero iteration-loop heap allocations:** Hot training and inference loops must reuse pre-allocated arena buffers rather than allocating per tree or per node.

---

## 4. Numerical Rigor & Determinism Invariants

- **Precision split:** Sample-level `(grad, hess)` stored as `f32`; histogram accumulators, split gains, leaf values, and score updates accumulated in `f64`.
- **No silent cancellation or NaN leaks:** Explicitly test histogram subtraction (`parent - smaller_child`) against exact recomputation on deep trees, extreme sample weights, constant/all-`NaN`/`±inf`/`±0.0`/subnormal features, and degenerate ranking groups.
- **Determinism contract:** Same-thread-count runs must be deterministic by default. Under `deterministic = true`, 1-thread and N-thread executions must match bit-for-bit.

---

## 5. Build Budget & Verification Gates

- **Serialize Cargo builds:** Never run concurrent `cargo` builds/tests against the same `target/` directory. Respect local CPU/RAM budgets (`CARGO_BUILD_JOBS=4` for background builds when parallel tasks are active).
- **Pre-commit verification checklist:**
  - `cargo test --workspace` passes with zero warnings.
  - `cargo clippy --workspace --all-targets -- -D warnings` passes cleanly.
  - Unsafe primitives pass scalar-equivalence differential tests and Miri/ASan checks where changed.
  - Benchmark changes report reproducible `--release` timings and hardware-counter observations (`perf stat` when investigating hot paths).
- **OSS hygiene red line:** Never commit machine-local absolute paths, personal notes, credentials, local `[patch]` overrides, or temporary scratch files. Every relative markdown link in `README.md`, `AGENTS.md`, and `docs/**` must point to an existing tracked file.
