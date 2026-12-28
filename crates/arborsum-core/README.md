# `arborsum-core`

Foundational L0 primitives for [ArborSum](../../README.md): pure Rust 2024 (`MSRV 1.89`) with `linearspan-core` and `linearspan-blas` `0.1.6`. No native BLAS or C/C++ toolchain is required.

`arborsum-core` supplies the low-level runtime, aligned arenas, quantized dataset storage, SIMD partitioning and histogram kernels, universal flat tree IR, tiled CPU inference engine, and native/cross-framework serialization codecs shared by every ArborSum algorithm crate (`arborsum-gbdt`, `arborsum-forest`, `arborsum-shap`).

## Key Modules

| Module | Responsibility | Safety |
| --- | --- | --- |
| `parallel` | Portable 3-tier `CpuTopology` (Linux sysfs + `x86_64` CPUID SMT/L1d/L2 + fallback), `DEFAULT_SPIN_ITERS = 32_768` adaptive-backoff `ThreadPool`, 64B/128B `CacheLineAligned`/`CachePadded` | Scoped `unsafe` confined to `pool.rs` |
| `arena` | Strict-provenance `AlignedVec<T, 64>`, `HistogramPool`, `DoubleIndexBuf`, `OrderedGradBuf` / `OrderedGradBufF64`, `PerThreadScratch`, `TrainingScratchArena`, and `estimated_bytes` helpers | Scoped `unsafe` confined to `scratch.rs` and `zeroable.rs` |
| `binning` | `canonicalize_f64`, overflow-free `safe_upper_bound_midpoint`, `BinMapper`/`BinMappers`, `ReservoirSampler`, two-pass `StreamingRowBlockBuilder`/`StreamingQuantizer` | 100% safe Rust |
| `dataset` | Zero-copy `RowMajorView`, `ColMajorView`, `CsrView`, `RowBlockView`; polymorphic 64B-aligned `FeatureColumn` (`Trivial`, `DenseU4`, `DenseU8`, `DenseU16`, `SparseU8`, `SparseU16`); deterministic EFB `build_efb_bundles`; `RowMajorMultiValBin`; `QuantizedDataset::estimate_quantization_bytes` | 100% safe Rust |
| `partition` | Zero-allocation branchless scalar and runtime-dispatched AVX2 `DataPartition` (`0`-ULP `Scalar == Avx2`) and `DataPartition::estimated_bytes` | Scoped `unsafe` confined to `simd_x86.rs` |
| `kernels` | LinearSpan `0.1.6` BLAS-1/norm/widening/transpose wrappers (`dot`, `axpy`, `scal`, `vec_add_*`, `scale_into`, `neumaier_sum`, norms, row→col tile transpose), L1d-tiled `math` (`exp`/`ln`/`ln_1p`/`sigmoid_pair`), AVX2/AVX-512 histogram & split-scan kernels (`f32` & `f64`), isolated L0 `vector_hist`, `forest_hist`, and `shap_simd` (`avx512vpopcntdq`) kernels, all 16 objective micro-kernels, regularized weighted quantile solver | Scoped `unsafe` confined to `simd_x86.rs`, `simd_avx512.rs`, `math.rs`, `vector_hist.rs`, `forest_hist.rs`, `shap_simd.rs` |
| `tree` | 32-byte `TreeNode`, cold `TreeNodeStat` & `FlatTree::leaf_values` slab, symmetric `ObliviousTree` (`D <= 16`), homogeneous `TreeEnsemble`, eagerly cached `CompiledPredictPlan` (`OnceLock`, `32 MiB` cap), AVX-512 `16x f32` dual-chain `2×8` YMM-gather & AVX2/scalar inference (Top-3 L1d transpose, `B=1` 4-tree pipeline, Oblivious fused `Softmax`, `16×16` `predict_leaf_matrix*`, `predict_block_with_range*`, zero `_mm512_mask_storeu_{pd,epi32}`), and pool-free `*_seq_into` inference across all layouts | Scoped `unsafe` confined to `mod.rs`, `predict.rs`, and `predict_avx512.rs` |
| `io` | Zero-dependency `.arbor` v3 binary (v1/v2 backward-compatible, IEEE CRC-32 + anti-OOM checks), strict RFC-8259 JSON v3, bidirectional LightGBM v4 `.txt` (including `multiclassova`) and XGBoost v3.5.0 `.json` codecs | 100% safe Rust |
| `config`, `error`, `rng`, `synthetic`, `types` | Non-clamping validated configs (`BoostingType`, `DartConfig`, `GradHessPrecision`), structured `ArborError`, `SplitMix64`/`Xoshiro256PlusPlus`, 5 canonical synthetic workloads, `FloatSlice`/`TargetSlice`/`WeightSlice`/`GradHess`/`GradHessF64`/`HistBin`/`FeatureKind` | 100% safe Rust |

## Quick Example: Quantize, Build a `FlatTree`, Infer, and Round-Trip `.arbor` v1

```rust
use arborsum_core::{
    FlatTree, PostTransform, Result, RowMajorView, ThreadPool, TreeEnsemble, TreeNode,
};

fn main() -> Result<()> {
    let nodes = [
        TreeNode::numerical_split(0, 0.5, 1, 2, true, 0),
        TreeNode::leaf(-1.0, 0, 1),
        TreeNode::leaf(2.0, 1, 1),
    ];
    let tree = FlatTree::try_new(2, &nodes, None, Vec::new())?;
    let ensemble = TreeEnsemble::try_new(2, vec![0.25], PostTransform::Identity, vec![tree])?;

    let bytes = ensemble.to_arbor_bytes();
    let restored = TreeEnsemble::from_arbor_bytes(&bytes)?;
    assert_eq!(ensemble, restored);

    let pool = ThreadPool::new(1)?;
    let batch = [0.2_f32, 9.0, 0.8, -3.0, f32::NAN, 1.0];
    let view = RowMajorView::try_new(&batch, 3, 2)?;
    let preds = restored.predict_block(view.into(), false, &pool)?;
    assert_eq!(preds, vec![-0.75, 2.25, -0.75]);
    Ok(())
}
```

## Documentation

- [Crate Specification (`arborsum-core`)](../../docs/developer/specifications/arborsum-core.md)
- [ADR-001: Pure-Rust Core & Unsafe Isolation](../../docs/developer/decisions/ADR-001-zero-dep-core-and-unsafe-isolation.md)
- [Algorithm Reference: Parallel Runtime, Arenas & Partitioning](../../docs/developer/algorithms/parallel-arena-and-partition.md)
- [Algorithm Reference: Binning, EFB & Cost Model](../../docs/developer/algorithms/binning-efb-and-cost-model.md)
- [Algorithm Reference: Interop & Branchless Inference](../../docs/developer/algorithms/interop-and-branchless-inference.md)
- [Workspace Overview](../../README.md)

## License

Dual-licensed under [MIT](../../LICENSE-MIT) or [Apache-2.0](../../LICENSE-APACHE), at your option.
