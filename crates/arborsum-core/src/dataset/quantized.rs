//! Validated column-major quantized dataset container.

#![deny(unsafe_code)]

use crate::dataset::column::{FeatureColumn, FeatureColumnMeta};
use crate::error::{ArborError, Result};
use crate::types::FeatureKind;

/// Validated column-major quantized tabular dataset (Stage 1A).
///
/// Stores each feature in its optimal 64-byte aligned [`FeatureColumn`] representation
/// (`Trivial`, `DenseU8`, `SparseU8`, or `SparseU16`) alongside its [`FeatureColumnMeta`].
///
/// # M4 (Stage 1B) Extension Plan
/// Future milestones can attach an optional row-major `MultiValBin` cache and Exclusive
/// Feature Bundling (EFB) logical-feature-to-group mappings inside this struct without
/// breaking `column(f)`, `column_meta(f)`, or `bin_at(row, feature)` callers.
#[derive(Clone, Debug, PartialEq)]
pub struct QuantizedDataset {
    n_rows: usize,
    n_features: usize,
    feature_kinds: Vec<FeatureKind>,
    column_meta: Vec<FeatureColumnMeta>,
    columns: Vec<FeatureColumn>,
}

impl QuantizedDataset {
    /// Constructs a validated [`QuantizedDataset`] from column storage and per-feature metadata.
    ///
    /// Enforces:
    /// - `1 <= n_rows <= u32::MAX` and `1 <= columns.len() <= u32::MAX`,
    /// - `columns.len() == column_meta.len()`,
    /// - every [`FeatureColumnMeta`] passes validation,
    /// - every [`FeatureColumn`] has `col.num_rows() == n_rows` and satisfies all storage and
    ///   metadata compatibility invariants.
    pub fn try_new(
        n_rows: usize,
        columns: Vec<FeatureColumn>,
        column_meta: Vec<FeatureColumnMeta>,
    ) -> Result<Self> {
        const CTX: &str = "QuantizedDataset::try_new";
        if n_rows == 0 {
            return Err(ArborError::InvalidData {
                context: CTX,
                reason: "n_rows must be >= 1, got 0".to_string(),
            });
        }
        if u32::try_from(n_rows).is_err() {
            return Err(ArborError::InvalidData {
                context: CTX,
                reason: format!("n_rows ({n_rows}) exceeds u32::MAX"),
            });
        }
        if columns.is_empty() {
            return Err(ArborError::InvalidData {
                context: CTX,
                reason: "columns must be non-empty".to_string(),
            });
        }
        if u32::try_from(columns.len()).is_err() {
            return Err(ArborError::InvalidData {
                context: CTX,
                reason: format!("n_features ({}) exceeds u32::MAX", columns.len()),
            });
        }
        if columns.len() != column_meta.len() {
            return Err(ArborError::ShapeMismatch {
                context: "QuantizedDataset::column_meta",
                expected: columns.len(),
                actual: column_meta.len(),
            });
        }

        for (col, meta) in columns.iter().zip(column_meta.iter()) {
            col.validate_against_meta(n_rows, meta)?;
        }

        let n_features = columns.len();
        let feature_kinds = column_meta.iter().map(|m| m.kind).collect();

        Ok(Self {
            n_rows,
            n_features,
            feature_kinds,
            column_meta,
            columns,
        })
    }

    /// Returns the number of rows in the dataset (`>= 1`).
    #[inline]
    pub const fn n_rows(&self) -> usize {
        self.n_rows
    }

    /// Returns the number of logical features in the dataset (`>= 1`).
    #[inline]
    pub const fn n_features(&self) -> usize {
        self.n_features
    }

    /// Returns the number of non-trivial features (`num_bins >= 2`).
    #[inline]
    pub fn num_non_trivial_features(&self) -> usize {
        self.column_meta.iter().filter(|m| !m.is_trivial).count()
    }

    /// Returns the slice of logical [`FeatureKind`] descriptors of length `n_features`.
    #[inline]
    pub fn feature_kinds(&self) -> &[FeatureKind] {
        &self.feature_kinds
    }

    /// Returns the [`FeatureColumnMeta`] for `feature` (`0..n_features`).
    #[inline]
    pub fn column_meta(&self, feature: usize) -> Result<&FeatureColumnMeta> {
        self.column_meta
            .get(feature)
            .ok_or_else(|| ArborError::InvalidData {
                context: "QuantizedDataset::column_meta",
                reason: format!(
                    "feature index {feature} out of bounds for n_features={}",
                    self.n_features
                ),
            })
    }

    /// Returns the slice of all [`FeatureColumnMeta`] entries of length `n_features`.
    #[inline]
    pub fn column_metas(&self) -> &[FeatureColumnMeta] {
        &self.column_meta
    }

    /// Returns the [`FeatureColumn`] for `feature` (`0..n_features`).
    #[inline]
    pub fn column(&self, feature: usize) -> Result<&FeatureColumn> {
        self.columns
            .get(feature)
            .ok_or_else(|| ArborError::InvalidData {
                context: "QuantizedDataset::column",
                reason: format!(
                    "feature index {feature} out of bounds for n_features={}",
                    self.n_features
                ),
            })
    }

    /// Returns the slice of all [`FeatureColumn`] entries of length `n_features`.
    #[inline]
    pub fn columns(&self) -> &[FeatureColumn] {
        &self.columns
    }

    /// Returns the canonical bin index at `(row, feature)`.
    #[inline]
    pub fn bin_at(&self, row: usize, feature: usize) -> Result<u16> {
        self.column(feature)?.bin_at(row)
    }

    /// Returns exact allocated column payload bytes across all [`FeatureColumn`] buffers.
    #[inline]
    pub fn column_data_bytes(&self) -> usize {
        self.columns.iter().map(FeatureColumn::memory_bytes).sum()
    }

    /// Returns total allocated heap bytes across all [`FeatureColumn`] buffers plus metadata
    /// storage vectors.
    #[inline]
    pub fn memory_bytes(&self) -> usize {
        let col_bytes = self.column_data_bytes();
        let meta_bytes = self.feature_kinds.capacity() * core::mem::size_of::<FeatureKind>()
            + self.column_meta.capacity() * core::mem::size_of::<FeatureColumnMeta>()
            + self.columns.capacity() * core::mem::size_of::<FeatureColumn>();
        col_bytes + meta_bytes
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::arena::AlignedVec;
    use crate::dataset::column::ColumnChunkWriter;

    fn assert_send_sync<T: Send + Sync>() {}

    #[test]
    fn quantized_dataset_is_send_and_sync() {
        assert_send_sync::<QuantizedDataset>();
    }

    #[test]
    fn quantized_dataset_builds_and_queries_mixed_column_layouts() {
        let n_rows = 8;

        // Feature 0: Trivial (0 bytes).
        let meta0 = FeatureColumnMeta {
            kind: FeatureKind::Numerical,
            num_bins: 1,
            default_bin: 0,
            most_freq_bin: 0,
            missing_bin: None,
            has_missing: false,
            is_trivial: true,
            sparse_rate: 1.0,
        };
        let col0 = FeatureColumn::try_new_trivial(n_rows).unwrap();

        // Feature 1: DenseU8.
        let meta1 = FeatureColumnMeta {
            kind: FeatureKind::Numerical,
            num_bins: 6,
            default_bin: 2,
            most_freq_bin: 2,
            missing_bin: Some(5),
            has_missing: true,
            is_trivial: false,
            sparse_rate: 0.375,
        };
        let mut w1 = ColumnChunkWriter::try_new_for_meta(n_rows, &meta1, 0.7).unwrap();
        w1.write_dense_slice(0, &[0, 2, 5, 1, 2, 3, 2, 4]).unwrap();
        let col1 = w1.finish().unwrap();

        // Feature 2: SparseU8 omitting most_freq_bin = 3.
        let meta2 = FeatureColumnMeta {
            kind: FeatureKind::Categorical { cardinality: 12 },
            num_bins: 10,
            default_bin: 3,
            most_freq_bin: 3,
            missing_bin: Some(9),
            has_missing: true,
            is_trivial: false,
            sparse_rate: 0.75,
        };
        let mut w2 = ColumnChunkWriter::try_new_for_meta(n_rows, &meta2, 0.7).unwrap();
        w2.extend_non_default(&[(1, 7), (6, 9)]).unwrap();
        let col2 = w2.finish().unwrap();

        // Feature 3: SparseU16 (num_bins = 300 > 256).
        let meta3 = FeatureColumnMeta {
            kind: FeatureKind::Categorical { cardinality: 500 },
            num_bins: 300,
            default_bin: 0,
            most_freq_bin: 0,
            missing_bin: None,
            has_missing: false,
            is_trivial: false,
            sparse_rate: 0.875,
        };
        let mut w3 = ColumnChunkWriter::try_new_for_meta(n_rows, &meta3, 0.7).unwrap();
        w3.push_non_default(4, 299).unwrap();
        let col3 = w3.finish().unwrap();

        let expected_col_bytes =
            col0.memory_bytes() + col1.memory_bytes() + col2.memory_bytes() + col3.memory_bytes();

        let ds = QuantizedDataset::try_new(
            n_rows,
            vec![col0, col1, col2, col3],
            vec![meta0, meta1, meta2, meta3],
        )
        .unwrap();

        assert_eq!(ds.n_rows(), 8);
        assert_eq!(ds.n_features(), 4);
        assert_eq!(ds.num_non_trivial_features(), 3);
        assert_eq!(
            ds.feature_kinds(),
            &[
                FeatureKind::Numerical,
                FeatureKind::Numerical,
                FeatureKind::Categorical { cardinality: 12 },
                FeatureKind::Categorical { cardinality: 500 },
            ]
        );
        assert_eq!(ds.columns().len(), 4);
        assert_eq!(ds.column_metas().len(), 4);
        assert_eq!(ds.column_meta(2).unwrap(), &meta2);
        assert_eq!(ds.column_data_bytes(), expected_col_bytes);
        assert!(ds.memory_bytes() >= expected_col_bytes);

        // Spot-check bin_at across all layouts.
        assert_eq!(ds.bin_at(3, 0).unwrap(), 0);
        assert_eq!(ds.bin_at(2, 1).unwrap(), 5);
        assert_eq!(ds.bin_at(0, 2).unwrap(), 3);
        assert_eq!(ds.bin_at(1, 2).unwrap(), 7);
        assert_eq!(ds.bin_at(6, 2).unwrap(), 9);
        assert_eq!(ds.bin_at(4, 3).unwrap(), 299);
        assert_eq!(ds.bin_at(5, 3).unwrap(), 0);

        // Out-of-bounds feature & row rejections.
        assert!(matches!(ds.column(4), Err(ArborError::InvalidData { .. })));
        assert!(matches!(
            ds.column_meta(4),
            Err(ArborError::InvalidData { .. })
        ));
        assert!(matches!(
            ds.bin_at(8, 0),
            Err(ArborError::InvalidData { .. })
        ));
        assert!(matches!(
            ds.bin_at(0, 4),
            Err(ArborError::InvalidData { .. })
        ));
    }

    #[test]
    fn quantized_dataset_try_new_rejects_mismatched_and_corrupted_columns() {
        let valid_meta = FeatureColumnMeta {
            kind: FeatureKind::Numerical,
            num_bins: 4,
            default_bin: 0,
            most_freq_bin: 0,
            missing_bin: None,
            has_missing: false,
            is_trivial: false,
            sparse_rate: 0.5,
        };
        let dense4 =
            FeatureColumn::try_new_dense_u8(AlignedVec::try_zeroed(4).unwrap(), 4).unwrap();

        // Zero rows or empty columns.
        assert!(matches!(
            QuantizedDataset::try_new(0, vec![dense4.clone()], vec![valid_meta]),
            Err(ArborError::InvalidData { .. })
        ));
        assert!(matches!(
            QuantizedDataset::try_new(4, vec![], vec![]),
            Err(ArborError::InvalidData { .. })
        ));

        // Columns vs column_meta length mismatch.
        assert!(matches!(
            QuantizedDataset::try_new(4, vec![dense4.clone()], vec![valid_meta, valid_meta]),
            Err(ArborError::ShapeMismatch {
                expected: 1,
                actual: 2,
                ..
            })
        ));

        // Column row-count mismatch against dataset `n_rows`.
        let dense5 =
            FeatureColumn::try_new_dense_u8(AlignedVec::try_zeroed(5).unwrap(), 4).unwrap();
        assert!(matches!(
            QuantizedDataset::try_new(4, vec![dense5], vec![valid_meta]),
            Err(ArborError::ShapeMismatch {
                expected: 4,
                actual: 5,
                ..
            })
        ));

        // Trivial column paired with non-trivial metadata.
        let trivial4 = FeatureColumn::try_new_trivial(4).unwrap();
        assert!(matches!(
            QuantizedDataset::try_new(4, vec![trivial4], vec![valid_meta]),
            Err(ArborError::InvalidData { .. })
        ));

        // Manually constructed SparseU8 bypassing try_new_sparse_u8 with wrong most_freq_bin.
        let bad_sparse = FeatureColumn::SparseU8 {
            num_rows: 4,
            row_indices: AlignedVec::new(),
            bins: AlignedVec::new(),
            most_freq_bin: 1, // differs from valid_meta.most_freq_bin (0)
        };
        assert!(matches!(
            QuantizedDataset::try_new(4, vec![bad_sparse], vec![valid_meta]),
            Err(ArborError::InvalidData { .. })
        ));

        // Manually constructed DenseU8 containing out-of-range bin.
        let mut bad_bins = AlignedVec::<u8, 64>::try_zeroed(4).unwrap();
        bad_bins[3] = 4; // >= num_bins (4)
        let bad_dense = FeatureColumn::DenseU8 { bins: bad_bins };
        assert!(matches!(
            QuantizedDataset::try_new(4, vec![bad_dense], vec![valid_meta]),
            Err(ArborError::InvalidData { .. })
        ));
    }
}
