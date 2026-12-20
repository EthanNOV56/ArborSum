//! Cache-line aligned buffers and zero-allocation training scratch workspaces.
//!
//! This module provides:
//! - [`Zeroable`]: Sealed marker trait for plain-old-data types safely initializable from
//!   all-zero bytes.
//! - [`AlignedVec`]: Cache-line aligned contiguous vector (default 64 bytes) with strict
//!   provenance and panic-safe drops.
//! - [`HistogramPool`]: Contiguous 64-byte aligned histogram slot pool with safe disjoint
//!   borrowing for histogram subtraction.
//! - [`DoubleIndexBuf`]: Ping-pong 64-byte aligned sample-index buffers for leaf partitioning.
//! - [`OrderedGradBuf`]: 64-byte aligned leaf gradient gather buffer.
//! - [`PerThreadScratch`]: 128-byte cache-padded per-thread state with scoped parallel
//!   disjoint mutable access.
//! - [`ArenaSpec`] and [`TrainingScratchArena`]: Unified pre-allocated training workspace
//!   delivering zero heap allocations inside hot boosting loops.

#![deny(unsafe_code)]

mod aligned_vec;
mod scratch;
mod zeroable;

pub use aligned_vec::AlignedVec;
pub use scratch::{
    ArenaSpec, DoubleIndexBuf, HistSlotMut, HistSlotRef, HistogramPool, OrderedGradBuf,
    OrderedGradBufF64, OrderedGradBufGeneric, PerThreadScratch, TrainingScratchArena,
};
pub use zeroable::Zeroable;
