//! Zero-copy validated matrix views and 64-byte aligned quantized dataset storage.
//!
//! This module provides:
//! - [`column`](mod@column): [`FeatureColumnMeta`], [`ColumnChunkWriter`], and polymorphic
//!   64-byte aligned [`FeatureColumn`] storage (`Trivial`, `DenseU4`, `DenseU8`, `DenseU16`,
//!   `SparseU8`, `SparseU16`).
//! - [`efb`]: Deterministic greedy Exclusive Feature Bundling ([`EfbSpec`], [`FeatureBundle`],
//!   [`BundledColumn`], [`build_efb_bundles`]).
//! - [`quantized`]: Validated [`QuantizedDataset`] container with EFB integration and
//!   [`ExecutionGroup`] execution-unit scheduling.
//! - [`row_major_bin`]: 64-byte aligned [`RowMajorMultiValBin`] table for single-pass
//!   row-parallel histogram construction.
//! - [`views`]: Validated zero-copy [`RowMajorView`], [`ColMajorView`], [`CsrView`]
//!   (with relative `indptr[0]` base offset for `O(1)` zero-copy row slicing), and
//!   [`RowBlockView`].

#![deny(unsafe_code)]

pub mod column;
pub mod efb;
pub mod quantized;
pub mod row_major_bin;
pub mod views;

pub use column::{ColumnChunkWriter, FeatureColumn, FeatureColumnMeta};
pub use efb::{
    BundledColumn, DEFAULT_MAX_BUNDLE_BINS, EfbBundleSet, EfbSpec, EfbSubFeature, FeatureBundle,
    INACTIVE_BUNDLE_BIN_SLOT, build_efb_bundles, decode_bundle_bin, encode_bundle_bin,
};
pub use quantized::{ExecutionGroup, QuantizedDataset};
pub use row_major_bin::{
    RowMajorGroupSource, RowMajorMultiValBin, RowMajorStorage, RowMajorSubFeatureSpec,
};
pub use views::{
    ColMajorColsIter, ColMajorView, CsrView, FloatElement, RowBlockView, RowMajorView,
    check_slice_shape, validate_col_major_no_inf, validate_csr_no_inf, validate_finite_slice_f32,
    validate_finite_slice_f32_with_pool, validate_finite_slice_f64,
    validate_finite_slice_f64_with_pool, validate_row_block_no_inf, validate_row_major_no_inf,
    validate_slice_no_inf, would_parallelize_validate_no_inf,
};
