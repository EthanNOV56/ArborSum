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
//! - [`parallel`]: Topology-aware spin-then-park thread pool and cache-line padding.
//! - [`partition`]: Branchless scalar and AVX2 zero-allocation sample partitioning.
//! - [`rng`]: Bit-exact deterministic PRNGs ([`SplitMix64`], [`Xoshiro256PlusPlus`]).
//! - [`synthetic`]: Five canonical deterministic synthetic benchmark workloads.
//! - [`types`]: Cache- and SIMD-friendly numeric primitives ([`GradHess`], [`HistBin`],
//!   [`FeatureKind`]).

#![deny(unsafe_code)]

pub mod arena;
pub mod binning;
pub mod config;
pub mod dataset;
pub mod error;
pub mod parallel;
pub mod partition;
pub mod rng;
pub mod synthetic;
pub mod types;

pub use arena::{
    AlignedVec, ArenaSpec, DoubleIndexBuf, HistogramPool, OrderedGradBuf, PerThreadScratch,
    TrainingScratchArena, Zeroable,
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
    ColMajorColsIter, ColMajorView, ColumnChunkWriter, CsrView, FeatureColumn, FeatureColumnMeta,
    FloatElement, QuantizedDataset, RowBlockView, RowMajorView,
};
pub use error::{ArborError, Result};
pub use parallel::{
    CacheLineAligned, CachePadded, CpuTopology, DEFAULT_SPIN_ITERS, MAX_POOL_THREADS, ThreadPool,
};
pub use partition::{
    DataPartition, FeatureSplit, NodeRange, PartitionBackend, PartitionColumn, SplitDecision,
    SplitKind, is_avx2_available,
};
pub use rng::{SplitMix64, Xoshiro256PlusPlus};
pub use synthetic::{CsrMatrix, SyntheticDataset, SyntheticSpec, WorkloadKind, WorkloadScale};
pub use types::{FeatureKind, GradHess, HistBin};
