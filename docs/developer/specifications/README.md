# Crate Specifications

Each specification defines the public module contract, data invariants, thread-safety / determinism guarantees, and explicit `ArborError` rejection rules for one publishable crate in the ArborSum workspace (`v0.1.3` / Unreleased).

| Layer | Crate | Safety | External Deps | Specification |
| :---: | :--- | :---: | :---: | :--- |
| L0 | `arborsum-core` | `#![deny(unsafe_code)]` (5 isolated files) | `linearspan-core`, `linearspan-blas` (`0.1.3`) | [**`arborsum-core.md`**](arborsum-core.md) |
| L1 | `arborsum-gbdt` | `#![forbid(unsafe_code)]` | `arborsum-core` only | [**`arborsum-gbdt.md`**](arborsum-gbdt.md) |
| L1 | `arborsum-forest` | `#![forbid(unsafe_code)]` | `arborsum-core` only | [**`arborsum-forest.md`**](arborsum-forest.md) |
| L1 | `arborsum-shap` | `#![forbid(unsafe_code)]` | `arborsum-core` only | [**`arborsum-shap.md`**](arborsum-shap.md) |
| L2 | `arborsum` | `#![forbid(unsafe_code)]` | workspace crates only | [**`arborsum.md`**](arborsum.md) |

---

## Universal Specification Contracts

Across every crate:
1. **Non-clamping configuration:** Invalid hyperparameters always return `Err(ArborError::InvalidConfig { field, reason })`; values are never silently clamped.
2. **Explicit non-finite rejection:** `±inf` anywhere in features, targets, weights, or inference inputs returns `Err(ArborError::InvalidFloat { context, index, value })` at the lexicographically earliest offending index.
3. **`Send + Sync` model containers:** All fitted models, `QuantizedDataset`, `TreeEnsemble`, `FlatTree`, `ThreadPool`, and SHAP explainers are `Send + Sync` for safe read-only concurrent serving across threads.
4. **Zero-allocation hot-path APIs:** Performance-critical training, partitioning, batch inference, and batch SHAP methods expose pre-allocated workspace / `*_into` variants audited with `CountingAllocator`.
