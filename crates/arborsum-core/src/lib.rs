//! Core L0 primitives for ArborSum.
//!
//! `arborsum-core` provides zero-dependency foundational types shared across all
//! ArborSum algorithm crates:
//!
//! - [`arena`]: 64-byte aligned buffers and zero-allocation training scratch workspaces.
//! - [`error`]: Structured failure modes ([`ArborError`], [`Result`]).
//! - [`types`]: Cache- and SIMD-friendly numeric primitives ([`GradHess`], [`HistBin`],
//!   [`FeatureKind`]).
//! - [`config`]: Strict, non-clamping validated configuration types.
//! - [`parallel`]: Topology-aware spin-then-park thread pool and cache-line padding.
//! - [`partition`]: Branchless scalar and AVX2 zero-allocation sample partitioning.
//! - [`rng`]: Bit-exact deterministic PRNGs ([`SplitMix64`], [`Xoshiro256PlusPlus`]).
//! - [`synthetic`]: Five canonical deterministic synthetic benchmark workloads.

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
pub use config::{
    BinningConfig, BoostingConfig, DeterminismConfig, ObjectiveSpec, ParallelMode,
    ParallelismConfig, RegularizationConfig, TreeGrowthConfig, TreeGrowthPolicy,
};
pub use error::{ArborError, Result};
pub use parallel::{
    CacheLineAligned, CachePadded, CpuTopology, DEFAULT_SPIN_ITERS, MAX_POOL_THREADS, ThreadPool,
};
pub use rng::{SplitMix64, Xoshiro256PlusPlus};
pub use synthetic::{CsrMatrix, SyntheticDataset, SyntheticSpec, WorkloadKind, WorkloadScale};
pub use types::{FeatureKind, GradHess, HistBin};
