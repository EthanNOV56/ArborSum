# ADR-001: Zero-Dependency Core & Strict `unsafe` Isolation

- **Status:** Accepted (`v0.1.0`)
- **Scope:** Workspace-wide (`arborsum-core`, `arborsum-gbdt`, `arborsum-forest`, `arborsum-shap`, `arborsum`)

---

## Context

Tree-model libraries in systems languages often accumulate deep transitive dependency graphs (C/C++ FFI wrappers, thread-pool runtimes, serialization frameworks, DataFrame crates) and scatter `unsafe` pointer arithmetic throughout high-level training logic. For downstream Rust libraries embedding tree learners or inference engines, this creates:

1. **Supply-chain & build fragility:** CMake/C++ toolchains, OpenMP runtime conflicts, and frequent transitive SemVer churn.
2. **Auditability gaps:** Soundness bugs become difficult to localize when raw pointers and SIMD intrinsics are mixed into tree-building business logic.
3. **Unpredictable CPU latency:** Generic work-stealing thread pools optimize for coarse task graphs rather than microsecond-scale histogram epochs on small tree leaves, and off-ring low-power cores on hybrid CPUs introduce severe barrier tail latency.

## Decision

1. **Zero external dependencies across all five publishable crates:** `arborsum-core`, `arborsum-gbdt`, `arborsum-forest`, `arborsum-shap`, and `arborsum` have empty `[dependencies]` beyond internal workspace edges (`L0 -> L1 -> L2`). Only the dev-only benchmark harness (`arborsum-bench`, `publish = false`) uses external crates (`clap`, `serde`, `serde_json`).
2. **Strict `unsafe` quarantine:**
   - Every L1 and L2 crate enforces `#![forbid(unsafe_code)]`.
   - `arborsum-core` enforces `#![deny(unsafe_code)]` at crate root, permitting scoped `#[allow(unsafe_code)]` blocks ONLY inside six low-level files:
     1. `crates/arborsum-core/src/arena/aligned_vec.rs` (64-byte aligned heap allocation & strict-provenance pointer management)
     2. `crates/arborsum-core/src/arena/scratch.rs` (disjoint mutable histogram slot & per-thread scratch slice borrows)
     3. `crates/arborsum-core/src/arena/zeroable.rs` (sealed POD zero-initialization trait)
     4. `crates/arborsum-core/src/parallel/pool.rs` (scoped spin-then-park worker dispatch)
     5. `crates/arborsum-core/src/partition/simd_x86.rs` (`x86_64` AVX2 8-wide LUT-compress partitioning)
     6. `crates/arborsum-core/src/kernels/simd_x86.rs` (`x86_64` AVX2 histogram accumulation & squared-guard subtraction)
   - Every remaining module in `arborsum-core` (`binning`, `config`, `dataset`, `error`, `io`, `rng`, `synthetic`, `tree`, `types`, `parallel/padded.rs`, `parallel/topology.rs`, `partition/scalar.rs`, `kernels/histogram.rs`, `kernels/objective.rs`) is 100% safe Rust.
3. **Mandatory soundness gates:** Workspace lints deny `unsafe_op_in_unsafe_fn`, `clippy::undocumented_unsafe_blocks`, and `clippy::multiple_unsafe_ops_per_block`. Every SIMD kernel has a 100% safe scalar oracle tested to `0`-ULP bit identity, and `just miri` / `just miri-avx2` verify strict provenance across all unsafe primitives.

## Consequences

### Positive
- Deterministic, instant `cargo build` with zero C/C++ compilers, zero OpenMP ABI conflicts, and minimal `cargo-deny` surface.
- High-level algorithm crates (`arborsum-gbdt`, `arborsum-forest`, `arborsum-shap`) are guaranteed memory-safe by the Rust compiler (`#![forbid(unsafe_code)]`).
- Topology-aware spin-then-park `ThreadPool` eliminates off-ring E-core barrier stalls and achieves zero heap allocations inside hot loops.

### Trade-Offs
- Core primitives (`SplitMix64`/`Xoshiro256PlusPlus`, CRC-32, RFC-8259 JSON parser/writer, `AlignedVec`, `ThreadPool`) are maintained directly in `arborsum-core` rather than delegated to third-party crates.
- Explicit SIMD acceleration beyond `x86_64` AVX2 (such as `aarch64` NEON) requires adding a dedicated safe-oracle-verified backend file inside `arborsum-core` (portable safe scalar fallback runs everywhere today).
