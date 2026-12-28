# ArborSum workspace task runner

default:
    @just --list

# Format all workspace crates
fmt:
    cargo fmt --all

# Check formatting across the workspace
fmt-check:
    cargo fmt --all -- --check

# Type-check production crates only (workspace default-members)
check-prod:
    cargo check --all-targets

# Run tests on production crates only (workspace default-members)
test-prod:
    cargo test

# Build optimized release artifacts for production crates only
build-prod:
    cargo build --release

# Build profiling artifacts with DWARF line tables for perf/flamegraphs
build-profiling:
    cargo build --profile profiling

# Type-check all workspace crates (including dev/bench crates)
check:
    cargo check --workspace --all-targets

# Run all workspace unit and integration tests
test:
    cargo test --workspace

# Run all workspace documentation tests
test-doc:
    cargo test --doc --workspace

# Run Clippy across all workspace targets, denying warnings
clippy:
    cargo clippy --workspace --all-targets -- -D warnings

# Build workspace documentation without dependencies, denying warnings
doc:
    RUSTDOCFLAGS="-D warnings" cargo doc --workspace --no-deps

# Audit dependencies, licenses, advisories, and sources with cargo-deny
deny:
    cargo deny check

# Verify MSRV (Rust 1.89) compilation on production crates (workspace default-members)
msrv:
    cargo +1.89 check --all-targets

# Run Miri with strict provenance across arborsum-core library tests (excluding slow safe synthetic/MC tests)
miri:
    MIRIFLAGS="-Zmiri-strict-provenance" cargo +nightly miri test -p arborsum-core --lib -- --skip synthetic:: --skip marsaglia_normal_pair

# Run Miri with strict provenance and AVX2 enabled across arborsum-core partition and histogram SIMD kernels
miri-avx2:
    RUSTFLAGS="-C target-feature=+avx2" MIRIFLAGS="-Zmiri-strict-provenance" cargo +nightly miri test -p arborsum-core --lib -- partition:: kernels::

# Run Miri with strict provenance and AVX-512 enabled across arborsum-core partition, histogram, math, SHAP, and prediction SIMD kernels
miri-avx512:
    RUSTFLAGS="-C target-feature=+avx512f,+avx512dq,+avx512vl,+avx512bw,+avx512vpopcntdq,+fma" MIRIFLAGS="-Zmiri-strict-provenance" cargo +nightly miri test -p arborsum-core --lib -- partition:: kernels:: tree::predict

# Build the optimized release benchmark and differential oracle harness
bench-build:
    cargo build --release -p arborsum-bench

# Generate canonical synthetic datasets (pass CLI flags, e.g. `--workload all --scale smoke`)
bench-generate *args:
    cargo run --release -p arborsum-bench -- generate {{args}}

# Run LightGBM / XGBoost differential oracle comparison (pass CLI flags, e.g. `--scale smoke`)
bench-oracle *args:
    cargo run --release -p arborsum-bench -- oracle-compare {{args}}

# Run Milestone M1 parallel, cache-padding, and scratch-arena micro-benchmarks (pass CLI flags, e.g. `--suite all --smoke`)
bench-m1 *args:
    cargo run --release -p arborsum-bench -- bench-m1 {{args}}

# Run Milestone M2 streaming quantization and AVX2 vs scalar partition micro-benchmarks (pass CLI flags, e.g. `--suite all --smoke`)
bench-m2 *args:
    cargo run --release -p arborsum-bench -- bench-m2 {{args}}

# Run Milestone M3 histogram micro-kernels, C++ oracle parity, and CPU inference benchmarks (pass CLI flags, e.g. `--suite all --smoke`)
bench-m3 *args:
    cargo run --release -p arborsum-bench -- bench-m3 {{args}}

# Run Milestone M4 compression kernels, mode-switching crossover, and flagship C++ oracle benchmarks (pass CLI flags, e.g. `--suite all --smoke`)
bench-m4 *args:
    cargo run --release -p arborsum-bench -- bench-m4 {{args}}

# Run Milestone M5 categorical parity, 7 new objectives, GOSS, constraints, and early-stopping benchmarks (pass CLI flags, e.g. `--suite all --smoke`)
bench-m5 *args:
    cargo run --release -p arborsum-bench -- bench-m5 {{args}}

# Run Milestone M6 serialization, live C++ LightGBM/XGBoost interop, inference, and training sprint benchmarks (pass CLI flags, e.g. `--suite all --smoke`)
bench-m6 *args:
    cargo run --release -p arborsum-bench -- bench-m6 {{args}}

# Run Milestone M7 forest ensemble, TreeSHAP depth scaling, and cross-model explainability benchmarks (pass CLI flags, e.g. `--suite all --smoke`)
bench-m7 *args:
    cargo run --release -p arborsum-bench -- bench-m7 {{args}}

# Run Tier-A v0.2.1 regression benchmarks across Binning, Core Kernels, GBDT, Forest, and SHAP
bench-v02 *args:
    cargo run --release -p arborsum-bench -- bench-v02 {{args}}

# Sync the reproducible uv Python rival environment (pass `--extra ext` for ONNX/lleaves/Treelite/YDF)
bench-py-sync *args:
    uv sync --project crates/arborsum-bench/tools --frozen {{args}}

# Run cross-ecosystem Python rival parity and 1T/NT speed benchmarks (LightGBM, XGBoost, CatBoost, scikit-learn, shap)
bench-rivals *args:
    cargo run --release -p arborsum-bench -- bench-rivals {{args}}

# Run cross-ecosystem R forest rival benchmarks (ranger, grf)
bench-r-rivals *args:
    cargo run --release -p arborsum-bench -- bench-r-rivals {{args}}

# Run extended cross-ecosystem rival benchmarks (4-regime inference, real datasets, large-scale GBDT)
bench-rivals-ext *args:
    cargo run --release -p arborsum-bench -- bench-rivals-ext {{args}}

# Verify topological Crates.io packaging and dry-run publishing across all 5 publishable crates
publish-check:
    cargo package --workspace --list
    cargo publish --dry-run -p arborsum-core
    cargo publish --workspace --dry-run

# Run full local CI verification sequentially
ci: fmt-check clippy test test-doc doc deny
