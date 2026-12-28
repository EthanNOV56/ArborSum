# `arborsum-shap`

Pure-Rust, `#![forbid(unsafe_code)]` exact TreeSHAP interpretability over any [`arborsum_core::TreeEnsemble`](../arborsum-core/README.md).

Because `arborsum-shap` targets the universal `TreeEnsemble` IR directly, it seamlessly explains ArborSum GBDT models, CART / Random Forest / ExtraTrees / Isolation Forest models, `.arbor`/JSON serialized ensembles, and imported LightGBM `.txt` / XGBoost `.json` models (including numerical, categorical bitset, strict-`<`, zero-as-missing, and right-bitset splits).

## Algorithms

- **Gauss-Legendre Quadrature Linear TreeSHAP (`TreeShapAlgorithm::Linear`, selected under `Auto` for `max_depth >= 2`):** Exact $O(T L \lceil D / 2 \rceil)$ attributions across greedy `FlatTree` and symmetric `ObliviousTree` (scalar & multi-output vector-leaf, including exact `0.5 / 0.5` empty symmetric cells) using positive-weight Gauss-Legendre quadrature on $[0, 1]$ ($\kappa = 1.0$), isolated L0 AVX-512/AVX2 `shap_simd` quadrature kernels, division-free precomputed edge tables, analytically cancelled hot-to-cold divergence edges, odd-stride cache-line tile staging, and barrier-fused `validate_block_no_inf`.
- **Division-Free Path-Dependent TreeSHAP (`TreeShapAlgorithm::PathDependent`, selected under `Auto` for trivial `max_depth <= 1` ensembles):** Exact $O(T L D^2)$ unscaled-polynomial Path-Dependent TreeSHAP (Lundberg et al., 2020) with repeated-feature `UNWIND + EXTEND`, immutable per-depth stack frames, and zero divisions by `zero_fraction`.
- **Conditioned Pairwise SHAP Interactions (`explain_interactions_block*_with_workspace_into`, `explain_interactions_row_f32_into`):** Exact symmetric $p \times p$ interaction matrices $\Phi_{i,j}(x)$ (`0.00e0` symmetry) satisfying $\sum_j \Phi_{i,j}(x) = \phi_i(x)$ and $\phi_0 + \sum_{i,j} \Phi_{i,j}(x) = f_{\text{raw}}(x)$, with zero-allocation reusable interaction workspaces via `allocate_interaction_workspace`.
- **Exact Interventional TreeSHAP & Empirical Background Cover (`InterventionalTreeShapExplainer`, `TreeShapExplainer::from_background_cover`):** `u64` bitmask-batched 64-background-row interventional marginalization with runtime-gated `avx512vpopcntdq` / AVX2 `pshufb` leaf popcount kernels, plus 8-row branchless empirical cover calibration unlocking $O(T L D)$ Linear TreeSHAP on ensembles lacking `TreeNodeStat` / `ObliviousLeafStat` metadata (such as imported XGBoost `.json` models).
- **Zero-Allocation Hot Paths & Checked Layouts:** Pre-allocated per-thread `ShapWorkspace`, reusable interaction workspaces, and overflow-checked `ShapOutputLayout` / `ShapInteractionLayout`.

## Quick Example

```rust
use arborsum_core::{
    FlatTree, LEAF_NODE_INDEX, PostTransform, Result, TreeEnsemble, TreeNode, TreeNodeStat,
};
use arborsum_shap::{TreeShapAlgorithm, TreeShapConfig, TreeShapExplainer};

fn main() -> Result<()> {
    let nodes = [
        TreeNode::numerical_split(0, 0.5, 1, 2, true, 0),
        TreeNode::leaf(-2.0, 0, 1),
        TreeNode::numerical_split(1, 1.0, 3, 4, true, 1),
        TreeNode::leaf(1.0, 1, 2),
        TreeNode::leaf(5.0, 2, 2),
    ];
    let stats = vec![
        TreeNodeStat { sum_hess: 10.0, base_value: 0.0, split_gain: 1.0, sample_count: 10, parent: LEAF_NODE_INDEX },
        TreeNodeStat { sum_hess: 4.0, base_value: -2.0, split_gain: 0.0, sample_count: 4, parent: 0 },
        TreeNodeStat { sum_hess: 6.0, base_value: 0.0, split_gain: 1.0, sample_count: 6, parent: 0 },
        TreeNodeStat { sum_hess: 2.0, base_value: 1.0, split_gain: 0.0, sample_count: 2, parent: 2 },
        TreeNodeStat { sum_hess: 4.0, base_value: 5.0, split_gain: 0.0, sample_count: 4, parent: 2 },
    ];
    let tree = FlatTree::try_new(2, &nodes, Some(stats), Vec::new())?;
    let ensemble = TreeEnsemble::try_new(2, vec![0.5], PostTransform::Identity, vec![tree])?;

    let lin = TreeShapExplainer::from_ensemble(&ensemble)?;
    let pd = TreeShapExplainer::new(
        &ensemble,
        TreeShapConfig::new().with_algorithm(TreeShapAlgorithm::PathDependent),
    )?;

    let row = [0.8_f64, 2.0_f64];
    let phi_lin = lin.explain_row_f64(&row)?;
    let phi_pd = pd.explain_row_f64(&row)?;
    let pred = ensemble.predict_row_raw_f64(&row)?;

    assert!((phi_lin.iter().sum::<f64>() - pred).abs() < 1e-12);
    for (&a, &b) in phi_lin.iter().zip(&phi_pd) {
        assert!((a - b).abs() < 1e-12);
    }
    Ok(())
}
```

## Documentation

- [User Guide](../../docs/user-guide/README.md)
- [Crate Specification (`arborsum-shap`)](../../docs/developer/specifications/arborsum-shap.md)
- [Algorithm Reference: Forests & TreeSHAP](../../docs/developer/algorithms/forest-and-treeshap.md)
- [Adversarial Numerical Boundaries](../../docs/verification/adversarial-numerical-boundaries.md)
- [Workspace Overview](../../README.md)

## License

Dual-licensed under [MIT](../../LICENSE-MIT) or [Apache-2.0](../../LICENSE-APACHE), at your option.
