//! Zero-copy validated matrix views and 64-byte aligned quantized dataset storage.
//!
//! This module provides:
//! - [`views`]: Validated zero-copy [`RowMajorView`], [`ColMajorView`], [`CsrView`]
//!   (with relative `indptr[0]` base offset for `O(1)` zero-copy row slicing), and
//!   [`RowBlockView`].
//! - [`column`](mod@column): [`FeatureColumnMeta`], [`ColumnChunkWriter`], and polymorphic 64-byte aligned
//!   [`FeatureColumn`] storage (`Trivial`, `DenseU8`, `SparseU8`, `SparseU16`).
//! - [`quantized`]: Validated column-major [`QuantizedDataset`] container.

#![deny(unsafe_code)]

pub mod column;
pub mod efb;
pub mod quantized;
pub mod views;

pub mod row_major_bin;

pub use column::{ColumnChunkWriter, FeatureColumn, FeatureColumnMeta};
pub use efb::{
    BundledColumn, DEFAULT_MAX_BUNDLE_BINS, EfbBundleSet, EfbSpec, EfbSubFeature, FeatureBundle,
    INACTIVE_BUNDLE_BIN_SLOT, build_efb_bundles, decode_bundle_bin, encode_bundle_bin,
};
pub use quantized::QuantizedDataset;
pub use views::{
    ColMajorColsIter, ColMajorView, CsrView, FloatElement, RowBlockView, RowMajorView,
};

pub use row_major_bin::{
    RowMajorGroupSource, RowMajorMultiValBin, RowMajorStorage, RowMajorSubFeatureSpec,
};
