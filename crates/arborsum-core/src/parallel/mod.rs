//! Topology-aware, spin-then-park parallel runtime primitives.
//!
//! This module provides zero-dependency building blocks for deterministic,
//! low-latency fork-join parallelism on homogeneous and hybrid CPUs:
//!
//! - [`CpuTopology`]: Linux sysfs and process-affinity topology discovery that
//!   excludes off-ring L3-less efficiency cores from automatic thread counts.
//! - [`CachePadded`] and [`CacheLineAligned`]: 128-byte and 64-byte alignment
//!   wrappers that prevent cache-line and spatial-prefetcher false sharing.
//! - [`ThreadPool`]: Scoped, zero-allocation spin-then-park barrier thread pool
//!   supporting balanced static ranges, dynamic work-claiming, and broadcasts.

#![deny(unsafe_code)]

mod padded;
mod pool;
mod topology;

pub use padded::{CacheLineAligned, CachePadded};
pub use pool::{
    DEFAULT_SPIN_ITERS, MAX_POOL_THREADS, ParallelBackend, ThreadPool, in_outer_rayon_worker,
    is_in_parallel_worker,
};
pub use topology::CpuTopology;
