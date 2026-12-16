//! Numerically hardened feature quantization, bin mappers, deterministic reservoir sampling,
//! and two-pass streaming dataset construction.
//!
//! This module provides 100% safe Rust primitives for histogram binning:
//! - [`canonicalize_f64`] and [`safe_upper_bound_midpoint`]: IEEE-754 `-0.0 -> +0.0`
//!   canonicalization and overflow-free 1-ULP split-point arithmetic.
//! - [`BinLookup`], [`NumericalBinMapper`], [`CategoricalBinMapper`], [`BinMapperKind`],
//!   [`BinMapper`], and [`BinMappers`]: Per-feature quantizers upholding the universal
//!   `missing_bin = Some(num_bins - 1)` invariant with zero subnormal collapse and explicit
//!   [`BinLookup::UnseenMissing`] inference routing.
//! - [`ReservoirSampler`]: Adaptive dense/sparse Algorithm R reservoir sampler delivering
//!   bit-identical mappers across thread counts, chunk sizes, and dense/CSR formats.
//! - [`StreamingRowBlockBuilder`] and [`StreamingQuantizer`]: Compile-time phase-safe 2-pass
//!   streaming quantization pipeline directly populating 64-byte aligned feature columns without
//!   materializing a full dense `f64` matrix in RAM.

#![deny(unsafe_code)]

mod mapper;
mod math;
mod reservoir;
mod streaming;

pub use mapper::{
    BinLookup, BinMapper, BinMapperKind, BinMappers, CategoricalBinMapper, NumericalBinMapper,
};
pub use math::{canonicalize_f64, safe_upper_bound_midpoint};
pub use reservoir::{MAX_DENSE_RESERVOIR_CELLS, ReservoirSampler};
pub use streaming::{DEFAULT_STREAMING_BLOCK_ROWS, StreamingQuantizer, StreamingRowBlockBuilder};
