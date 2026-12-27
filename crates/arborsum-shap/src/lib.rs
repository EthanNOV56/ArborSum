//! Exact Path-Dependent, Gauss-Legendre Linear, and Interventional TreeSHAP interpretability
//! algorithms for ArborSum.
//!
//! `arborsum-shap` is a `#![forbid(unsafe_code)]` L1 crate operating
//! directly on [`arborsum_core::TreeEnsemble`] — supporting both greedy
//! [`arborsum_core::FlatTree`] (scalar `V == 1` and multi-output vector-leaf `V == K >= 2`) and
//! symmetric [`arborsum_core::ObliviousTree`] (`D <= 16`, `V == 1` and `V == K >= 2`, including
//! empty symmetric cells), seamlessly explaining ArborSum GBDT models, CART / Random Forest /
//! ExtraTrees / Isolation Forest models, native `.arbor` / JSON models, and imported LightGBM
//! `.txt` / XGBoost `.json` models.
//!
//! # Algorithms
//! - **Gauss-Legendre Quadrature Linear TreeSHAP** ([`TreeShapAlgorithm::Linear`], selected by
//!   [`TreeShapAlgorithm::Auto`] for `max_depth >= 2`): Exact `O(T * L * ceil(D / 2))` tree
//!   attributions using positive-weight Gauss-Legendre quadrature on `[0, 1]` (`kappa = 1.0`
//!   across all depths, eliminating Vandermonde conditioning blowup), division-free precomputed
//!   edge quadrature tables, analytically cancelled hot-to-cold divergence edges, and dynamic row
//!   tiling for parallel batch explanations.
//! - **Division-Free Path-Dependent TreeSHAP** ([`TreeShapAlgorithm::PathDependent`], selected by
//!   [`TreeShapAlgorithm::Auto`] for trivial `max_depth <= 1` ensembles): Exact `O(T * L * D^2)`
//!   unscaled-polynomial Path-Dependent TreeSHAP (Lundberg et al., 2020) with repeated-feature
//!   `UNWIND + EXTEND`, immutable per-depth stack frames, and zero divisions by `zero_fraction`
//!   (`z_k`).
//! - **Conditioned Pairwise Interactions** ([`TreeShapExplainer::explain_interactions_block_into`],
//!   [`TreeShapExplainer::explain_interactions_block_with_workspace_into`],
//!   [`TreeShapExplainer::allocate_interaction_workspace`]):
//!   Symmetric `p x p` SHAP interaction matrices whose row sums equal main attributions and whose
//!   grand sum plus bias recovers exact raw ensemble predictions, with strictly zero-heap-allocation
//!   workspace execution across all tree geometries.
//! - **Exact Interventional TreeSHAP & Empirical Background Cover**
//!   ([`InterventionalTreeShapExplainer`], [`TreeShapExplainer::from_background_cover`]): Exact
//!   interventional marginalization (`v_x(S) = (1 / M) sum_m f(x_S, z^(m)_{~S})`) and empirical
//!   cover calibration for models without `TreeNodeStat` metadata (such as XGBoost `.json` imports).
//!
//! # Examples
//!
//! ## Exact Linear & Path-Dependent TreeSHAP with Local Accuracy (Efficiency)
//!
//! ```
//! use arborsum_core::{
//!     FlatTree, LEAF_NODE_INDEX, PostTransform, TreeEnsemble, TreeNode, TreeNodeStat,
//! };
//! use arborsum_shap::{TreeShapAlgorithm, TreeShapConfig, TreeShapExplainer};
//!
//! // Two-feature decision tree: if f0 <= 0.5 -> -2.0 else (if f1 <= 1.0 -> 1.0 else 5.0).
//! let nodes = vec![
//!     TreeNode::numerical_split(0, 0.5, 1, 2, true, 0),
//!     TreeNode::leaf(-2.0, 0, 1),
//!     TreeNode::numerical_split(1, 1.0, 3, 4, true, 1),
//!     TreeNode::leaf(1.0, 1, 2),
//!     TreeNode::leaf(5.0, 2, 2),
//! ];
//! let stats = vec![
//!     TreeNodeStat { sum_hess: 10.0, base_value: 0.0, split_gain: 1.0, sample_count: 10, parent: LEAF_NODE_INDEX },
//!     TreeNodeStat { sum_hess: 4.0, base_value: -2.0, split_gain: 0.0, sample_count: 4, parent: 0 },
//!     TreeNodeStat { sum_hess: 6.0, base_value: 0.0, split_gain: 1.0, sample_count: 6, parent: 0 },
//!     TreeNodeStat { sum_hess: 2.0, base_value: 1.0, split_gain: 0.0, sample_count: 2, parent: 2 },
//!     TreeNodeStat { sum_hess: 4.0, base_value: 5.0, split_gain: 0.0, sample_count: 4, parent: 2 },
//! ];
//! let tree = FlatTree::try_new(2, &nodes, Some(stats), Vec::new())?;
//! let ensemble = TreeEnsemble::try_new(2, vec![0.5], PostTransform::Identity, vec![tree])?;
//!
//! let lin = TreeShapExplainer::from_ensemble(&ensemble)?;
//! let pd = TreeShapExplainer::new(
//!     &ensemble,
//!     TreeShapConfig::new().with_algorithm(TreeShapAlgorithm::PathDependent),
//! )?;
//!
//! let row = [0.8_f64, 2.0_f64];
//! let phi_lin = lin.explain_row_f64(&row)?;
//! let phi_pd = pd.explain_row_f64(&row)?;
//! let pred = ensemble.predict_row_raw_f64(&row)?;
//!
//! // Efficiency: phi_0 + phi_1 + bias == raw ensemble prediction.
//! assert!((phi_lin.iter().sum::<f64>() - pred).abs() < 1e-12);
//! // Exact parity between O(TLD) Linear and O(TLD^2) Path-Dependent TreeSHAP.
//! for (&a, &b) in phi_lin.iter().zip(&phi_pd) {
//!     assert!((a - b).abs() < 1e-12);
//! }
//! # Ok::<(), arborsum_core::ArborError>(())
//! ```
//!
//! ## Interventional TreeSHAP & Background Cover Calibration on `stats == None` Models
//!
//! ```
//! use arborsum_core::{
//!     FlatTree, ParallelismConfig, PostTransform, RowMajorView, ThreadPool, TreeEnsemble, TreeNode,
//! };
//! use arborsum_shap::{
//!     InterventionalTreeShapExplainer, TreeShapConfig, TreeShapExplainer,
//! };
//!
//! // Tree with `stats == None` (matching imported XGBoost JSON models).
//! let nodes = vec![
//!     TreeNode::numerical_split(0, 0.0, 1, 2, true, 0),
//!     TreeNode::leaf(-1.5, 0, 1),
//!     TreeNode::leaf(2.5, 1, 1),
//! ];
//! let tree = FlatTree::try_new(2, &nodes, None, Vec::new())?;
//! let ensemble = TreeEnsemble::try_new(2, vec![0.25], PostTransform::Identity, vec![tree])?;
//!
//! let bg_data = [-1.0_f64, 0.0, -0.5, 1.0, 0.5, 2.0, 1.0, 3.0];
//! let bg = RowMajorView::try_new(&bg_data, 4, 2)?;
//!
//! // 1. Exact Interventional TreeSHAP (Lundberg Alg. 3).
//! let int_exp = InterventionalTreeShapExplainer::new(
//!     &ensemble,
//!     bg.into(),
//!     ParallelismConfig { num_threads: Some(1), ..ParallelismConfig::default() },
//! )?;
//! let mut out = [0.0_f64; 3];
//! int_exp.explain_row_f64_into(&[0.75, 42.0], &mut out)?;
//! assert!((out.iter().sum::<f64>() - ensemble.predict_row_raw_f64(&[0.75, 42.0])?).abs() < 1e-12);
//! assert_eq!(out[1], 0.0); // Feature 1 is a dummy feature.
//!
//! // 2. Empirical background cover unlocks O(TLD) Linear TreeSHAP on `stats == None` ensembles.
//! let pool = ThreadPool::new(1)?;
//! let path_exp = TreeShapExplainer::from_background_cover(
//!     &ensemble,
//!     bg.into(),
//!     TreeShapConfig::default().with_threads(1),
//!     &pool,
//! )?;
//! let phi = path_exp.explain_row_f64(&[0.75, 42.0])?;
//! assert!((phi.iter().sum::<f64>() - ensemble.predict_row_raw_f64(&[0.75, 42.0])?).abs() < 1e-12);
//! # Ok::<(), arborsum_core::ArborError>(())
//! ```

#![forbid(unsafe_code)]

mod config;
mod explainer;
mod interventional;
mod linear;
mod path_dependent;
mod routing;

pub use config::{
    CoverSource, ShapInteractionLayout, ShapOutputLayout, TreeShapAlgorithm, TreeShapConfig,
};
pub use explainer::{InterventionalTreeShapExplainer, ShapWorkspace, TreeShapExplainer};
