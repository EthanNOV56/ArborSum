//! Core L0 primitives for ArborSum.
//!
//! `arborsum-core` provides zero-dependency foundational types shared across all
//! ArborSum algorithm crates:
//!
//! - [`arena`]: 64-byte aligned buffers and zero-allocation training scratch workspaces.
//! - [`binning`]: Numerically hardened bin mappers, deterministic reservoir sampling,
//!   and two-pass streaming row-block quantization.
//! - [`config`]: Strict, non-clamping validated configuration types.
//! - [`dataset`]: Zero-copy validated matrix views and 64-byte aligned quantized datasets.
//! - [`error`]: Structured failure modes ([`ArborError`], [`Result`]).
//! - [`kernels`]: Scalar and AVX2 histogram accumulation, guarded subtraction, and objective
//!   micro-kernels.
//! - [`parallel`]: Topology-aware spin-then-park thread pool and cache-line padding.
//! - [`partition`]: Branchless scalar and AVX2 zero-allocation sample partitioning.
//! - [`rng`]: Bit-exact deterministic PRNGs ([`SplitMix64`], [`Xoshiro256PlusPlus`]).
//! - [`synthetic`]: Five canonical deterministic synthetic benchmark workloads.
//! - [`tree`]: Cache-aligned flat decision-tree IR and zero-allocation tiled CPU inference.
//! - [`types`]: Cache- and SIMD-friendly numeric primitives ([`GradHess`], [`HistBin`],
//!   [`FeatureKind`]).

#![deny(unsafe_code)]

pub mod arena;
pub mod binning;
pub mod config;
pub mod dataset;
pub mod error;
pub mod kernels;
pub mod parallel;
pub mod partition;
pub mod rng;
pub mod synthetic;
pub mod tree;
pub mod types;

pub use arena::{
    AlignedVec, ArenaSpec, DoubleIndexBuf, HistSlotMut, HistSlotRef, HistogramPool, OrderedGradBuf,
    PerThreadScratch, TrainingScratchArena, Zeroable,
};
pub use binning::{
    BinLookup, BinMapper, BinMapperKind, BinMappers, CategoricalBinMapper,
    DEFAULT_STREAMING_BLOCK_ROWS, MAX_DENSE_RESERVOIR_CELLS, NumericalBinMapper, ReservoirSampler,
    StreamingQuantizer, StreamingRowBlockBuilder, canonicalize_f64, safe_upper_bound_midpoint,
};
pub use config::{
    BinningConfig, BoostingConfig, DeterminismConfig, ObjectiveSpec, ParallelMode,
    ParallelismConfig, RegularizationConfig, TreeGrowthConfig, TreeGrowthPolicy,
};
pub use dataset::{
    BundledColumn, ColMajorColsIter, ColMajorView, ColumnChunkWriter, CsrView,
    DEFAULT_MAX_BUNDLE_BINS, EfbBundleSet, EfbSpec, EfbSubFeature, ExecutionGroup, FeatureBundle,
    FeatureColumn, FeatureColumnMeta, FloatElement, INACTIVE_BUNDLE_BIN_SLOT, QuantizedDataset,
    RowBlockView, RowMajorGroupSource, RowMajorMultiValBin, RowMajorStorage,
    RowMajorSubFeatureSpec, RowMajorView, build_efb_bundles, decode_bundle_bin, encode_bundle_bin,
};
pub use error::{ArborError, Result};
pub use kernels::{
    BINARY_INIT_PROB_EPS, BINARY_LOGLOSS_HESS_FLOOR, DENSE_U16_MAX_4BUF_BINS, FeatureHistSlotMeta,
    KernelBackend, LeafHistLayout, SubtractionStatus, binary_logloss_grad_hess_f64,
    binary_logloss_init_score, binary_logloss_sample, build_column_histogram_contiguous,
    build_column_histogram_det_block_contiguous, build_column_histogram_det_block_indexed,
    build_column_histogram_indexed, build_histogram_dense_u4_contiguous,
    build_histogram_dense_u4_indexed, build_histogram_dense_u8_contiguous,
    build_histogram_dense_u8_indexed, build_histogram_dense_u16_contiguous,
    build_histogram_dense_u16_indexed, build_histogram_sparse_contiguous,
    build_histogram_sparse_indexed, compute_binary_logloss_gradients, compute_l2_gradients,
    eval_binary_logloss_raw, eval_l2_mse, gather_ordered_grads, l2_init_score, merge_histograms,
    reconstruct_most_freq_bin_from_hist, sigmoid_f64, sigmoid_pair_f64, subtract_histograms,
    subtract_histograms_in_place, validate_binary_targets, validate_l2_targets, validate_weights,
};
pub use parallel::{
    CacheLineAligned, CachePadded, CpuTopology, DEFAULT_SPIN_ITERS, MAX_POOL_THREADS, ThreadPool,
};
pub use partition::{
    BundledSubFeatureWindow, DataPartition, FeatureSplit, NodeRange, PartitionBackend,
    PartitionColumn, SplitDecision, SplitKind, is_avx2_available,
};
pub use rng::{SplitMix64, Xoshiro256PlusPlus};
pub use synthetic::{CsrMatrix, SyntheticDataset, SyntheticSpec, WorkloadKind, WorkloadScale};
pub use tree::{
    FlatTree, INFER_ROW_TILE, INFER_TREE_TILE, LEAF_NODE_INDEX, NODE_FLAG_CATEGORICAL,
    NODE_FLAG_DEFAULT_LEFT, NODE_FLAG_IS_LEAF, PostTransform, TreeEnsemble, TreeNode, TreeNodeStat,
};
pub use types::{FeatureKind, GradHess, HistBin};
