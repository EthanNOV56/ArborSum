//! Cache-aligned flat decision-tree IR and low-latency CPU inference.
//!
//! This module enforces `#![deny(unsafe_code)]`; `ir.rs` is 100% safe Rust and targeted,
//! audited `#[allow(unsafe_code)]` blocks are confined strictly to validated unchecked inner-loop
//! indexing and runtime-dispatched AVX2 / AVX-512 SIMD kernels in `predict.rs` and
//! `predict_avx512.rs` (verified by `0`-ULP safe scalar oracles and Miri strict-provenance):
//!
//! - [`TreeNode`]: 32-byte `#[repr(C, align(32))]` hot decision-tree node (two nodes per 64-byte
//!   cache line) storing `f64` split thresholds / leaf outputs, forward topological child indices,
//!   and packed routing flags (including M5-ready categorical bitset descriptors).
//! - [`TreeNodeStat`]: Cold per-node training, serialization, and TreeSHAP metadata stored
//!   separately from hot traversal nodes.
//! - [`FlatTree`] & [`TreeEnsemble`]: Validated, cycle-free topological flat trees backed by
//!   64-byte aligned storage with borrowed [`FlatTree::leaf_node_indices`] lookup, atomic leaf
//!   scaling, and [`PostTransform`] link support (`Identity`, `Sigmoid` for `1` or `>= 3`
//!   outputs, `Exp`, `Softmax`).
//! - Single-row, pool-free sequential, checked `FlatTree` leaf-ID routing/visiting over
//!   [`RowBlockView`](crate::dataset::RowBlockView), and zero-allocation 64-row × 32-tree
//!   cache-tiled Hybrid Top-6 `FlatArrayTree` + sparse tail and 4x/8x-unrolled parallel inference
//!   guaranteeing exact `fval <= threshold` parity with
//!   [`NumericalBinMapper`](crate::binning::NumericalBinMapper), unconditional
//!   `NaN -> default_left` routing, deterministic `±inf` rejection, and `0`-ULP bit-exact
//!   `single == seq == batch_1t == batch_nt` identity.

#![deny(unsafe_code)]

mod ir;
mod predict;
#[cfg(target_arch = "x86_64")]
mod predict_avx512;

pub use ir::{
    EnsembleTrees, FlatTree, LEAF_NODE_INDEX, LGB_ZERO_AS_MISSING_THRESHOLD, MAX_OBLIVIOUS_DEPTH,
    NODE_FLAG_CAT_RIGHT_BITSET, NODE_FLAG_CATEGORICAL, NODE_FLAG_DEFAULT_LEFT, NODE_FLAG_IS_LEAF,
    NODE_FLAG_STRICT_LT, NODE_FLAG_ZERO_AS_MISSING, ObliviousLeafStat, ObliviousSplit,
    ObliviousTree, PostTransform, TreeEnsemble, TreeNode, TreeNodeStat,
};
pub use predict::{INFER_ROW_TILE, INFER_TREE_TILE, exp_link_f64};
