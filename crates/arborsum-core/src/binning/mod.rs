//! Numerically hardened feature quantization, bin mappers, and deterministic reservoir sampling.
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

#![deny(unsafe_code)]

mod mapper;
mod math;
mod reservoir;

pub use mapper::{
    BinLookup, BinMapper, BinMapperKind, BinMappers, CategoricalBinMapper, NumericalBinMapper,
};
pub use math::{canonicalize_f64, safe_upper_bound_midpoint};
pub use reservoir::{MAX_DENSE_RESERVOIR_CELLS, ReservoirSampler};
