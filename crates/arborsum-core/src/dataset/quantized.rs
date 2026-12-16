//! Validated column-major quantized dataset container.

#![deny(unsafe_code)]

use crate::binning::{BinMappers, DEFAULT_STREAMING_BLOCK_ROWS, StreamingRowBlockBuilder};
use crate::config::{BinningConfig, DeterminismConfig};
use crate::dataset::column::{FeatureColumn, FeatureColumnMeta};
use crate::dataset::views::{ColMajorView, CsrView, RowBlockView, RowMajorView};
use crate::error::{ArborError, Result};
use crate::parallel::ThreadPool;
use crate::partition::PartitionColumn;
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

    /// Borrows feature `feature` as a zero-copy [`PartitionColumn`] carrying its exact
    /// [`FeatureColumnMeta::num_bins`] bound for [`crate::partition::DataPartition`].
    #[inline]
    pub fn partition_column(&self, feature: usize) -> Result<PartitionColumn<'_>> {
        let col = self.column(feature)?;
        let meta = self.column_meta(feature)?;
        col.as_partition_column_with_bins(meta.num_bins)
    }

    /// Quantizes any zero-copy [`RowBlockView`] into a [`QuantizedDataset`] and fitted
    /// [`BinMappers`] by streaming internal `16,384`-row sub-blocks through
    /// [`StreamingRowBlockBuilder`] without ever materializing a full dense `f64` matrix.
    pub fn from_block(
        view: RowBlockView<'_>,
        feature_kinds: &[FeatureKind],
        binning: &BinningConfig,
        determinism: &DeterminismConfig,
        pool: &ThreadPool,
    ) -> Result<(Self, BinMappers)> {
        if feature_kinds.len() != view.n_cols() {
            return Err(ArborError::ShapeMismatch {
                context: "QuantizedDataset::from_block",
                expected: view.n_cols(),
                actual: feature_kinds.len(),
            });
        }

        let n_rows = view.n_rows();
        let mut builder =
            StreamingRowBlockBuilder::try_new(feature_kinds.to_vec(), *binning, *determinism)?;

        let mut start = 0usize;
        while start < n_rows {
            let end = (start + DEFAULT_STREAMING_BLOCK_ROWS).min(n_rows);
            let sub = view.slice_rows(start..end)?;
            builder.push_pass1(sub, pool)?;
            start = end;
        }

        let mut quantizer = builder.finish_pass1(pool)?;

        let mut start = 0usize;
        while start < n_rows {
            let end = (start + DEFAULT_STREAMING_BLOCK_ROWS).min(n_rows);
            let sub = view.slice_rows(start..end)?;
            quantizer.push_pass2(sub, pool)?;
            start = end;
        }

        quantizer.finish()
    }

    /// Quantizes a validated row-major `f32` matrix view via [`Self::from_block`].
    #[inline]
    pub fn from_row_major_f32(
        view: RowMajorView<'_, f32>,
        feature_kinds: &[FeatureKind],
        binning: &BinningConfig,
        determinism: &DeterminismConfig,
        pool: &ThreadPool,
    ) -> Result<(Self, BinMappers)> {
        Self::from_block(
            RowBlockView::from(view),
            feature_kinds,
            binning,
            determinism,
            pool,
        )
    }

    /// Quantizes a validated row-major `f64` matrix view via [`Self::from_block`].
    #[inline]
    pub fn from_row_major_f64(
        view: RowMajorView<'_, f64>,
        feature_kinds: &[FeatureKind],
        binning: &BinningConfig,
        determinism: &DeterminismConfig,
        pool: &ThreadPool,
    ) -> Result<(Self, BinMappers)> {
        Self::from_block(
            RowBlockView::from(view),
            feature_kinds,
            binning,
            determinism,
            pool,
        )
    }

    /// Quantizes a validated column-major `f32` matrix view via [`Self::from_block`].
    #[inline]
    pub fn from_col_major_f32(
        view: ColMajorView<'_, f32>,
        feature_kinds: &[FeatureKind],
        binning: &BinningConfig,
        determinism: &DeterminismConfig,
        pool: &ThreadPool,
    ) -> Result<(Self, BinMappers)> {
        Self::from_block(
            RowBlockView::from(view),
            feature_kinds,
            binning,
            determinism,
            pool,
        )
    }

    /// Quantizes a validated column-major `f64` matrix view via [`Self::from_block`].
    #[inline]
    pub fn from_col_major_f64(
        view: ColMajorView<'_, f64>,
        feature_kinds: &[FeatureKind],
        binning: &BinningConfig,
        determinism: &DeterminismConfig,
        pool: &ThreadPool,
    ) -> Result<(Self, BinMappers)> {
        Self::from_block(
            RowBlockView::from(view),
            feature_kinds,
            binning,
            determinism,
            pool,
        )
    }

    /// Quantizes a validated CSR `f32` matrix view via [`Self::from_block`].
    #[inline]
    pub fn from_csr_f32(
        view: CsrView<'_, f32>,
        feature_kinds: &[FeatureKind],
        binning: &BinningConfig,
        determinism: &DeterminismConfig,
        pool: &ThreadPool,
    ) -> Result<(Self, BinMappers)> {
        Self::from_block(
            RowBlockView::from(view),
            feature_kinds,
            binning,
            determinism,
            pool,
        )
    }

    /// Quantizes a validated CSR `f64` matrix view via [`Self::from_block`].
    #[inline]
    pub fn from_csr_f64(
        view: CsrView<'_, f64>,
        feature_kinds: &[FeatureKind],
        binning: &BinningConfig,
        determinism: &DeterminismConfig,
        pool: &ThreadPool,
    ) -> Result<(Self, BinMappers)> {
        Self::from_block(
            RowBlockView::from(view),
            feature_kinds,
            binning,
            determinism,
            pool,
        )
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

    #[test]
    fn quantized_dataset_from_views_and_partition_column_bridge() {
        #[cfg(miri)]
        const N: usize = 64;
        #[cfg(not(miri))]
        const N: usize = DEFAULT_STREAMING_BLOCK_ROWS + 517;

        let kinds = [
            FeatureKind::Numerical,
            FeatureKind::Categorical { cardinality: 8 },
        ];
        let mut rm_f32 = Vec::with_capacity(N * 2);
        for r in 0..N {
            rm_f32.push(if r % 20 == 0 {
                f32::NAN
            } else if r % 10 == 0 {
                0.0
            } else {
                ((r % 17) as f32) - 8.0
            });
            rm_f32.push(if r % 15 == 0 {
                0.0
            } else {
                ((r % 5) + 1) as f32
            });
        }
        let rm_f64: Vec<f64> = rm_f32.iter().map(|&v| f64::from(v)).collect();

        let mut cm_f32 = Vec::with_capacity(N * 2);
        let mut cm_f64 = Vec::with_capacity(N * 2);
        for c in 0..2 {
            for r in 0..N {
                cm_f32.push(rm_f32[r * 2 + c]);
                cm_f64.push(rm_f64[r * 2 + c]);
            }
        }

        let mut indptr = Vec::with_capacity(N + 1);
        let mut indices = Vec::new();
        let mut csr_f32_vals = Vec::new();
        let mut csr_f64_vals = Vec::new();
        indptr.push(0);
        for r in 0..N {
            for c in 0..2 {
                let v = rm_f32[r * 2 + c];
                if v.is_nan() || v != 0.0 {
                    indices.push(c as u32);
                    csr_f32_vals.push(v);
                    csr_f64_vals.push(f64::from(v));
                }
            }
            indptr.push(csr_f32_vals.len());
        }

        let binning = BinningConfig {
            max_bin: 32,
            min_data_in_bin: 2,
            subsample_for_bin: 256,
            sparse_threshold: 0.7,
            ..BinningConfig::default()
        };
        let det = DeterminismConfig {
            seed: 77,
            deterministic: true,
            ..DeterminismConfig::default()
        };
        let pool = ThreadPool::new(2).unwrap();

        let (ds_rm32, m_rm32) = QuantizedDataset::from_row_major_f32(
            RowMajorView::try_new(&rm_f32, N, 2).unwrap(),
            &kinds,
            &binning,
            &det,
            &pool,
        )
        .unwrap();
        let (ds_rm64, m_rm64) = QuantizedDataset::from_row_major_f64(
            RowMajorView::try_new(&rm_f64, N, 2).unwrap(),
            &kinds,
            &binning,
            &det,
            &pool,
        )
        .unwrap();
        let (ds_cm32, m_cm32) = QuantizedDataset::from_col_major_f32(
            ColMajorView::try_new(&cm_f32, N, 2).unwrap(),
            &kinds,
            &binning,
            &det,
            &pool,
        )
        .unwrap();
        let (ds_cm64, m_cm64) = QuantizedDataset::from_col_major_f64(
            ColMajorView::try_new(&cm_f64, N, 2).unwrap(),
            &kinds,
            &binning,
            &det,
            &pool,
        )
        .unwrap();
        let (ds_csr32, m_csr32) = QuantizedDataset::from_csr_f32(
            CsrView::try_new(N, 2, &indptr, &indices, &csr_f32_vals).unwrap(),
            &kinds,
            &binning,
            &det,
            &pool,
        )
        .unwrap();
        let (ds_csr64, m_csr64) = QuantizedDataset::from_csr_f64(
            CsrView::try_new(N, 2, &indptr, &indices, &csr_f64_vals).unwrap(),
            &kinds,
            &binning,
            &det,
            &pool,
        )
        .unwrap();

        assert_eq!(m_rm32, m_rm64);
        assert_eq!(m_rm32, m_cm32);
        assert_eq!(m_rm32, m_cm64);
        assert_eq!(m_rm32, m_csr32);
        assert_eq!(m_rm32, m_csr64);

        assert_eq!(ds_rm32, ds_rm64);
        assert_eq!(ds_rm32, ds_cm32);
        assert_eq!(ds_rm32, ds_cm64);
        assert_eq!(ds_rm32, ds_csr32);
        assert_eq!(ds_rm32, ds_csr64);

        let pc0 = ds_rm32.partition_column(0).unwrap();
        assert_eq!(pc0.num_rows(), N);
        assert_eq!(pc0.num_bins(), ds_rm32.column_meta(0).unwrap().num_bins);
        assert!(matches!(
            ds_rm32.partition_column(2),
            Err(ArborError::InvalidData { .. })
        ));

        // Feature-kind length mismatch rejected explicitly.
        assert!(matches!(
            QuantizedDataset::from_row_major_f32(
                RowMajorView::try_new(&rm_f32, N, 2).unwrap(),
                &[FeatureKind::Numerical],
                &binning,
                &det,
                &pool,
            ),
            Err(ArborError::ShapeMismatch {
                expected: 2,
                actual: 1,
                ..
            })
        ));
    }
}
