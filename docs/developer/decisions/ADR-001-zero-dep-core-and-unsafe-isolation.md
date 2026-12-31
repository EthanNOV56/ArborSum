# ADR-001: Pure-Rust Core & Strict `unsafe` Isolation

- **Status:** Accepted in 0.1.0, amended in 0.1.2/0.2.0 for LinearSpan storage/vector kernels, amended in 0.2.1 for audited inner-loop indexing in `tree/predict.rs`, and amended in `0.3.0` for LinearSpan `0.1.6`, isolated L0 runtime-dispatched AVX-512 / L1d-tiled SIMD kernels (including `#25` AVX-512 `vpcompressd` partition & ZMM transpose and `#21`/`#27` general $C$-channel SIMD histograms), and opt-in `feature = "rayon"` (strictly OFF by default; keeping the 13-file L0 unsafe quarantine and all L1/L2 `#![forbid(unsafe_code)]` invariants intact) under the 5-gate policy in `AGENTS.md` §3.
- **Scope:** Workspace-wide (`arborsum-core`, `arborsum-gbdt`, `arborsum-forest`, `arborsum-shap`, `arborsum`)

---

## Context

Tree-model libraries in systems languages often accumulate deep transitive dependency graphs (C/C++ FFI wrappers, thread-pool runtimes, serialization frameworks, DataFrame crates) and scatter `unsafe` pointer arithmetic throughout high-level training logic. For downstream Rust libraries embedding tree learners or inference engines, this creates:

1. **Supply-chain & build fragility:** CMake/C++ toolchains, OpenMP runtime conflicts, and frequent transitive SemVer churn.
2. **Auditability gaps:** Soundness bugs become difficult to localize when raw pointers and SIMD intrinsics are mixed into tree-building business logic.
3. **Unpredictable CPU latency:** Generic work-stealing thread pools optimize for coarse task graphs rather than microsecond-scale histogram epochs on small tree leaves, and off-ring low-power cores on hybrid CPUs introduce severe barrier tail latency.

## Decision

1. **Minimal default dependency graph & optional `feature = "rayon"`:**
   - The default production graph admits only two pure-Rust dependencies through `arborsum-core`: `linearspan-core` (aligned allocation, dense views, structural CSR validation) and `linearspan-blas` (vector kernels and widening transpose). Both use registry releases with no solver or threading dependencies; the original 0.1.0 decision to keep these implementations in-tree is superseded. The benchmark harness retains its own development dependencies.
   - **Optional `feature = "rayon"` (`#26`, strictly OFF by default):** Workspace crates expose an opt-in `rayon` feature (`arborsum-core`: `rayon = ["dep:rayon"]`, forwarded by L1/L2 crates) enabling `ParallelBackend::Rayon` interoperability for applications already running inside an outer `rayon` thread pool. With default features (`--no-default-features` / default), zero `rayon` crates enter the dependency graph. Even when `feature = "rayon"` is enabled, `linearspan-core/rayon` and `linearspan-blas/rayon` are never enabled, and ArborSum's Rayon dispatch layer is 100% safe Rust using recursive binary slot-token splitting over `rayon::join` to preserve strict `PerThreadScratch` disjointness across nested parallelism.
2. **Strict `unsafe` quarantine (13-file L0 cap unchanged):**
   - Every L1 and L2 crate enforces `#![forbid(unsafe_code)]` (including `arborsum-forest`'s multi-channel vector-leaf custom forest engine).
   - `arborsum-core` enforces `#![deny(unsafe_code)]` at crate root, permitting scoped `#[allow(unsafe_code)]` blocks ONLY inside the same 13 audited low-level files (`0` new `unsafe` files added for `#21`/`#25`/`#26`/`#27`; governed by the five gates in [`AGENTS.md`](../../../AGENTS.md) §3, with zero `_mm512_mask_storeu_{pd,epi32}` store-forwarding hazards):
     1. `crates/arborsum-core/src/arena/scratch.rs` (disjoint mutable histogram slot & per-thread scratch slice borrows)
     2. `crates/arborsum-core/src/arena/zeroable.rs` (audited LinearSpan zero-initialization implementations)
     3. `crates/arborsum-core/src/parallel/pool.rs` (scoped adaptive-backoff spin-then-park worker dispatch for the native backend; the cached pool registry and optional `rayon` backend remain safe Rust)
     4. `crates/arborsum-core/src/partition/simd_x86.rs` (`x86_64` AVX-512 STLF-clean `vpcompressd` and AVX2 8-wide LUT-compress partitioning)
     5. `crates/arborsum-core/src/kernels/simd_x86.rs` (`x86_64` AVX2 histogram accumulation, squared-guard subtraction, unconstrained numerical split scanning, and finite validation)
     6. `crates/arborsum-core/src/kernels/simd_avx512.rs` (`x86_64` AVX-512 `8x f64` unconstrained numerical split scanning, merge, guarded subtraction, and finite validation)
     7. `crates/arborsum-core/src/kernels/math.rs` (L1d-tiled `exp_f64`/`ln_f64`/`ln_1p_f64`/fused `sigmoid_pair` AVX2+FMA & AVX-512 elementary math)
     8. `crates/arborsum-core/src/kernels/vector_hist.rs` (isolated L0 multi-output `VectorLeaf` `K_TILE = 4` L1d-tiled histograms, general $C$-channel SIMD histograms, guarded subtract, cell-outer missing-value split scan, and SIMD indexed sufficient-statistic accumulators)
     9. `crates/arborsum-core/src/kernels/forest_hist.rs` (isolated L0 multiclass Random Forest histogram & Gini/Entropy SIMD kernels)
     10. `crates/arborsum-core/src/kernels/shap_simd.rs` (isolated L0 TreeSHAP quadrature, polynomial, and runtime-gated `avx512vpopcntdq` / AVX2 `pshufb` interventional popcount kernels)
     11. `crates/arborsum-core/src/tree/mod.rs` (audited `CompiledPredictPlan` / `predict` module visibility boundary)
     12. `crates/arborsum-core/src/tree/predict.rs` (validated unchecked inner-loop indexing for portable Hybrid Top-6 `FlatArrayTree`, `CompactNodeF32`, `ObliviousTree`, and AVX2 batch inference)
     13. `crates/arborsum-core/src/tree/predict_avx512.rs` (`x86_64` AVX-512 `16x f32` dual-chain `2×8` YMM-gather inference, ZMM `16×16` `f32` transpose + pure-`cm_buf` gather, `16×16` `u32` leaf-matrix transpose, and unmasked width-decomposed tails)
   - Every remaining module in `arborsum-core` (`binning`, `config`, `dataset`, `error`, `io`, `rng`, `synthetic`, `tree/ir.rs`, `types`, `parallel/padded.rs`, `parallel/topology.rs`, `partition/{mod,data_partition,scalar}.rs`, `kernels/histogram.rs`, `kernels/objective.rs`) is 100% safe Rust.
3. **Mandatory soundness gates:** Workspace lints deny `unsafe_op_in_unsafe_fn`, `clippy::undocumented_unsafe_blocks`, and `clippy::multiple_unsafe_ops_per_block`. Every SIMD kernel has an independent safe scalar oracle tested to `0`-ULP (or provable `<= 1.0 ULP` / `<= 1e-14` for FMA/elementary math), and `just miri` / `just miri-avx2` / `just miri-avx512` verify strict provenance across all unsafe primitives.

## Consequences

### Positive
- The build requires no C/C++ compiler or OpenMP runtime.
- High-level algorithm crates (`arborsum-gbdt`, `arborsum-forest`, `arborsum-shap`) are guaranteed memory-safe by the Rust compiler (`#![forbid(unsafe_code)]`).
- Topology-aware spin-then-park `ThreadPool` eliminates off-ring E-core barrier stalls and achieves zero heap allocations inside hot loops.

### Trade-Offs
- Core primitives (`SplitMix64`/`Xoshiro256PlusPlus`, CRC-32, RFC-8259 JSON parser/writer, `ThreadPool`) are maintained directly in `arborsum-core` rather than delegated to third-party crates.
- Explicit SIMD acceleration beyond `x86_64` AVX2 (such as `aarch64` NEON) requires adding a dedicated safe-oracle-verified backend file inside `arborsum-core` (portable safe scalar fallback runs everywhere today).
