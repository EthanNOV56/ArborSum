//! Validated column-major quantized dataset container.

#![deny(unsafe_code)]

use crate::binning::{
    BinMappers, DEFAULT_STREAMING_BLOCK_ROWS, MAX_DENSE_RESERVOIR_CELLS, StreamingQuantizer,
    StreamingRowBlockBuilder,
};
use crate::config::{BinningConfig, DeterminismConfig};
use crate::dataset::column::{
    FeatureColumn, FeatureColumnMeta, decode_sparse_rows_into, precheck_rows_and_monotonicity,
};
use crate::dataset::efb::{BundledColumn, EfbSpec, FeatureBundle, build_efb_bundles};
use crate::dataset::row_major_bin::{
    RowMajorGroupSource, RowMajorMultiValBin, RowMajorSubFeatureSpec,
};
use crate::dataset::views::{ColMajorView, CsrView, RowBlockView, RowMajorView};
use crate::error::{ArborError, Result};
use crate::kernels::LeafHistLayout;
use crate::parallel::ThreadPool;
use crate::partition::PartitionColumn;
use crate::types::FeatureKind;

/// Physical column/bundle unit scanned during column-wise or row-major histogram construction.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ExecutionGroup {
    /// Unbundled non-trivial logical feature (`columns[feature]`).
    Single {
        /// Zero-based logical feature index in [`QuantizedDataset`].
        feature: u32,
    },
    /// Multi-feature EFB bundle (`bundles[bundle_id]`).
    Bundle {
        /// Zero-based bundle index in [`QuantizedDataset::bundles`].
        bundle_id: u32,
    },
}

/// Validated column-major quantized tabular dataset (Stage 1B).
///
/// Stores each unbundled feature in its optimal 64-byte aligned [`FeatureColumn`] representation
/// (`Trivial`, `DenseU4`, `DenseU8`, `DenseU16`, `SparseU8`, or `SparseU16`) alongside its
/// [`FeatureColumnMeta`], and stores Exclusive Feature Bundling (EFB) groups in
/// [`FeatureBundle`]s while reclaiming bundled `columns[f]` to zero-byte
/// [`FeatureColumn::Trivial`] placeholders.
#[derive(Clone, Debug, PartialEq)]
pub struct QuantizedDataset {
    n_rows: usize,
    n_features: usize,
    feature_kinds: Vec<FeatureKind>,
    column_meta: Vec<FeatureColumnMeta>,
    columns: Vec<FeatureColumn>,
    bundles: Vec<FeatureBundle>,
    feature_to_bundle: Vec<Option<(u32, u16)>>,
    execution_groups: Vec<ExecutionGroup>,
}

impl QuantizedDataset {
    /// Constructs a validated unbundled [`QuantizedDataset`] from column storage and per-feature
    /// metadata.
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
        Self::try_new_with_bundles(n_rows, columns, column_meta, Vec::new())
    }

    /// Constructs a validated [`QuantizedDataset`] from column storage, per-feature metadata,
    /// and optional Exclusive Feature Bundling [`FeatureBundle`]s.
    ///
    /// Any feature claimed by a bundle in `bundles` has its underlying `columns[f]` storage
    /// reclaimed immediately to [`FeatureColumn::Trivial`] (zero payload bytes), while callers
    /// that already replaced bundled `columns[f]` with `FeatureColumn::Trivial { num_rows: n_rows }`
    /// are also accepted.
    pub fn try_new_with_bundles(
        n_rows: usize,
        mut columns: Vec<FeatureColumn>,
        column_meta: Vec<FeatureColumnMeta>,
        bundles: Vec<FeatureBundle>,
    ) -> Result<Self> {
        const CTX: &str = "QuantizedDataset::try_new_with_bundles";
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
        if u32::try_from(bundles.len()).is_err() {
            return Err(ArborError::InvalidData {
                context: CTX,
                reason: format!("bundles length ({}) exceeds u32::MAX", bundles.len()),
            });
        }

        let n_features = columns.len();
        for meta in &column_meta {
            meta.validate()?;
        }

        let mut feature_to_bundle: Vec<Option<(u32, u16)>> = vec![None; n_features];
        for (bundle_idx, bundle) in bundles.iter().enumerate() {
            let bundle_rows = bundle.num_rows();
            if bundle_rows != n_rows {
                return Err(ArborError::ShapeMismatch {
                    context: CTX,
                    expected: n_rows,
                    actual: bundle_rows,
                });
            }
            let subs = bundle.sub_features();
            if subs.len() < 2 {
                return Err(ArborError::InvalidData {
                    context: CTX,
                    reason: format!(
                        "bundle {bundle_idx} must contain >= 2 sub-features, got {}",
                        subs.len()
                    ),
                });
            }
            if u16::try_from(subs.len()).is_err() {
                return Err(ArborError::InvalidData {
                    context: CTX,
                    reason: format!(
                        "bundle {bundle_idx} sub-feature count ({}) exceeds u16::MAX",
                        subs.len()
                    ),
                });
            }
            // Validate bundle backing column & window header invariants in O(1).
            let _ = bundle.as_partition_column_for_sub(0)?;

            let mut prev_feat: Option<usize> = None;
            let mut bin_cursor = 1usize;
            for (sub_idx, &sub) in subs.iter().enumerate() {
                let feat = sub.feature as usize;
                if feat >= n_features {
                    return Err(ArborError::InvalidData {
                        context: CTX,
                        reason: format!(
                            "bundle {bundle_idx} sub-feature {sub_idx} references feature {feat} out of bounds for n_features={n_features}"
                        ),
                    });
                }
                if let Some(prev) = prev_feat
                    && feat <= prev
                {
                    return Err(ArborError::InvalidData {
                        context: CTX,
                        reason: format!(
                            "bundle {bundle_idx} sub-features are not strictly ascending: {prev} followed by {feat}"
                        ),
                    });
                }
                prev_feat = Some(feat);

                if feature_to_bundle[feat].is_some() {
                    return Err(ArborError::InvalidData {
                        context: CTX,
                        reason: format!("feature {feat} is assigned to multiple EFB bundles"),
                    });
                }

                let meta = &column_meta[feat];
                if meta.is_trivial {
                    return Err(ArborError::InvalidData {
                        context: CTX,
                        reason: format!(
                            "bundle {bundle_idx} cannot contain trivial feature {feat}"
                        ),
                    });
                }
                if sub.num_bins != meta.num_bins || sub.most_freq_bin != meta.most_freq_bin {
                    return Err(ArborError::InvalidData {
                        context: CTX,
                        reason: format!(
                            "bundle {bundle_idx} sub-feature {feat} (num_bins={}, most_freq_bin={}) mismatches column_meta (num_bins={}, most_freq_bin={})",
                            sub.num_bins, sub.most_freq_bin, meta.num_bins, meta.most_freq_bin
                        ),
                    });
                }
                if usize::from(sub.bin_offset) != bin_cursor {
                    return Err(ArborError::InvalidData {
                        context: CTX,
                        reason: format!(
                            "bundle {bundle_idx} sub-feature {feat} has bin_offset={}, expected {bin_cursor}",
                            sub.bin_offset
                        ),
                    });
                }
                bin_cursor = bin_cursor
                    .checked_add(usize::from(sub.num_bins - 1))
                    .ok_or_else(|| ArborError::InvalidData {
                        context: CTX,
                        reason: format!("bundle {bundle_idx} encoded bin cursor overflows usize"),
                    })?;

                feature_to_bundle[feat] = Some((bundle_idx as u32, sub_idx as u16));
            }

            if bin_cursor != usize::from(bundle.total_bins()) {
                return Err(ArborError::InvalidData {
                    context: CTX,
                    reason: format!(
                        "bundle {bundle_idx} sub-features cover {bin_cursor} bins, expected total_bins={}",
                        bundle.total_bins()
                    ),
                });
            }
        }

        for f in 0..n_features {
            if feature_to_bundle[f].is_some() {
                if let FeatureColumn::Trivial { num_rows } = columns[f] {
                    if num_rows != n_rows {
                        return Err(ArborError::ShapeMismatch {
                            context: CTX,
                            expected: n_rows,
                            actual: num_rows,
                        });
                    }
                } else {
                    columns[f].validate_against_meta(n_rows, &column_meta[f])?;
                    // Immediately reclaim unbundled sparse storage now represented by `bundles`.
                    columns[f] = FeatureColumn::Trivial { num_rows: n_rows };
                }
            } else {
                columns[f].validate_against_meta(n_rows, &column_meta[f])?;
            }
        }

        let mut execution_groups = Vec::with_capacity(n_features);
        for (f, meta) in column_meta.iter().enumerate() {
            if !meta.is_trivial && feature_to_bundle[f].is_none() {
                execution_groups.push(ExecutionGroup::Single { feature: f as u32 });
            }
        }
        for bundle_id in 0..bundles.len() {
            execution_groups.push(ExecutionGroup::Bundle {
                bundle_id: bundle_id as u32,
            });
        }

        let feature_kinds = column_meta.iter().map(|m| m.kind).collect();

        Ok(Self {
            n_rows,
            n_features,
            feature_kinds,
            column_meta,
            columns,
            bundles,
            feature_to_bundle,
            execution_groups,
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

    /// Returns the slice of all EFB [`FeatureBundle`]s (empty when EFB is disabled or no
    /// multi-feature bundles were formed).
    #[inline]
    pub fn bundles(&self) -> &[FeatureBundle] {
        &self.bundles
    }

    /// Returns the number of multi-feature EFB bundles stored in this dataset.
    #[inline]
    pub fn num_bundles(&self) -> usize {
        self.bundles.len()
    }

    /// Returns the physical [`ExecutionGroup`]s (ascending unbundled non-trivial features
    /// followed by ascending EFB bundles).
    #[inline]
    pub fn execution_groups(&self) -> &[ExecutionGroup] {
        &self.execution_groups
    }

    /// Returns `Some((bundle_id, sub_idx))` if logical `feature` is stored inside an EFB
    /// [`FeatureBundle`], or `None` if it is stored unbundled or out of bounds.
    #[inline]
    pub fn feature_bundle_location(&self, feature: usize) -> Option<(u32, u16)> {
        self.feature_to_bundle.get(feature).copied().flatten()
    }

    /// Returns the canonical bin index at `(row, feature)`, transparently decoding bundled
    /// sub-features when `feature` resides inside an EFB [`FeatureBundle`].
    #[inline]
    pub fn bin_at(&self, row: usize, feature: usize) -> Result<u16> {
        if feature >= self.n_features {
            return Err(ArborError::InvalidData {
                context: "QuantizedDataset::bin_at",
                reason: format!(
                    "feature index {feature} out of bounds for n_features={}",
                    self.n_features
                ),
            });
        }
        if let Some((bundle_id, sub_idx)) = self.feature_to_bundle[feature] {
            self.bundles[bundle_id as usize].bin_at_sub(row, sub_idx as usize)
        } else {
            self.columns[feature].bin_at(row)
        }
    }

    /// Decodes the canonical quantized bin ID (`0..self.column_meta(feature)?.num_bins`) of
    /// logical `feature` (`0..self.n_features()`) for every row in `rows` into `out_bins`
    /// (`out_bins.len() == rows.len()`) with zero heap allocations.
    ///
    /// Transparently handles all unbundled [`FeatureColumn`] variants (`Trivial`, `DenseU4`,
    /// `DenseU8`, `DenseU16`, `SparseU8`, `SparseU16`) and all EFB [`FeatureBundle`] sub-feature
    /// variants (`BundledColumn::{DenseU8, DenseU16, SparseU8, SparseU16}`). Performs fail-closed
    /// upfront validation so `out_bins` is never partially mutated on error.
    pub fn decode_feature_rows_into(
        &self,
        feature: usize,
        rows: &[u32],
        out_bins: &mut [u16],
    ) -> Result<()> {
        const CTX: &str = "QuantizedDataset::decode_feature_rows_into";
        if feature >= self.n_features {
            return Err(ArborError::InvalidData {
                context: CTX,
                reason: format!(
                    "feature index {feature} out of bounds for dataset with {} features",
                    self.n_features
                ),
            });
        }
        if out_bins.len() != rows.len() {
            return Err(ArborError::ShapeMismatch {
                context: CTX,
                expected: rows.len(),
                actual: out_bins.len(),
            });
        }
        if rows.is_empty() {
            return Ok(());
        }

        let Some((bundle_id, sub_idx)) = self.feature_to_bundle[feature] else {
            return self.columns[feature].decode_rows_into(rows, out_bins);
        };

        let bundle = &self.bundles[bundle_id as usize];
        let sub = bundle.sub_features()[sub_idx as usize];
        let num_rows = self.n_rows;
        let is_non_decreasing = precheck_rows_and_monotonicity(CTX, rows, num_rows)?;

        match bundle.column() {
            BundledColumn::DenseU8 { bins } => {
                let mut lut = [sub.most_freq_bin; 256];
                let span = sub.span();
                let mut local = 0u16;
                while local < span {
                    let eb = usize::from(sub.bin_offset + local);
                    if eb < 256 {
                        lut[eb] = if local < sub.most_freq_bin {
                            local
                        } else {
                            local + 1
                        };
                    }
                    local += 1;
                }
                let src = &bins.as_slice()[..num_rows];
                let m = rows.len();
                let mut i = 0usize;
                while i + 4 <= m {
                    out_bins[i] = lut[usize::from(src[rows[i] as usize])];
                    out_bins[i + 1] = lut[usize::from(src[rows[i + 1] as usize])];
                    out_bins[i + 2] = lut[usize::from(src[rows[i + 2] as usize])];
                    out_bins[i + 3] = lut[usize::from(src[rows[i + 3] as usize])];
                    i += 4;
                }
                while i < m {
                    out_bins[i] = lut[usize::from(src[rows[i] as usize])];
                    i += 1;
                }
            }
            BundledColumn::DenseU16 { bins } => {
                let src = &bins.as_slice()[..num_rows];
                let m = rows.len();
                let mut i = 0usize;
                while i + 4 <= m {
                    out_bins[i] = sub.decode_bin(src[rows[i] as usize]);
                    out_bins[i + 1] = sub.decode_bin(src[rows[i + 1] as usize]);
                    out_bins[i + 2] = sub.decode_bin(src[rows[i + 2] as usize]);
                    out_bins[i + 3] = sub.decode_bin(src[rows[i + 3] as usize]);
                    i += 4;
                }
                while i < m {
                    out_bins[i] = sub.decode_bin(src[rows[i] as usize]);
                    i += 1;
                }
            }
            BundledColumn::SparseU8 {
                row_indices, bins, ..
            } => {
                decode_sparse_rows_into(
                    rows,
                    is_non_decreasing,
                    row_indices.as_slice(),
                    bins.as_slice(),
                    sub.most_freq_bin,
                    |eb| sub.decode_bin(u16::from(eb)),
                    out_bins,
                );
            }
            BundledColumn::SparseU16 {
                row_indices, bins, ..
            } => {
                decode_sparse_rows_into(
                    rows,
                    is_non_decreasing,
                    row_indices.as_slice(),
                    bins.as_slice(),
                    sub.most_freq_bin,
                    |eb| sub.decode_bin(eb),
                    out_bins,
                );
            }
        }
        Ok(())
    }

    /// Returns exact active column payload bytes across all unbundled [`FeatureColumn`] buffers
    /// plus all EFB [`FeatureBundle`] buffers (`0` for trivial and reclaimed bundled slots).
    #[inline]
    pub fn storage_bytes(&self) -> usize {
        let col_bytes: usize = self.columns.iter().map(FeatureColumn::storage_bytes).sum();
        let bundle_bytes: usize = self.bundles.iter().map(FeatureBundle::storage_bytes).sum();
        col_bytes + bundle_bytes
    }

    /// Returns exact allocated column payload bytes across all [`FeatureColumn`] and
    /// [`FeatureBundle`] buffers.
    #[inline]
    pub fn column_data_bytes(&self) -> usize {
        let col_bytes: usize = self.columns.iter().map(FeatureColumn::memory_bytes).sum();
        let bundle_bytes: usize = self.bundles.iter().map(FeatureBundle::memory_bytes).sum();
        col_bytes + bundle_bytes
    }

    /// Returns total allocated heap bytes across all [`FeatureColumn`] and [`FeatureBundle`]
    /// buffers plus metadata storage vectors.
    #[inline]
    pub fn memory_bytes(&self) -> usize {
        let col_bytes = self.column_data_bytes();
        let meta_bytes = self.feature_kinds.capacity() * core::mem::size_of::<FeatureKind>()
            + self.column_meta.capacity() * core::mem::size_of::<FeatureColumnMeta>()
            + self.columns.capacity() * core::mem::size_of::<FeatureColumn>()
            + self.bundles.capacity() * core::mem::size_of::<FeatureBundle>()
            + self.feature_to_bundle.capacity() * core::mem::size_of::<Option<(u32, u16)>>()
            + self.execution_groups.capacity() * core::mem::size_of::<ExecutionGroup>();
        col_bytes + meta_bytes
    }

    /// Estimates pre-flight heap allocation bytes `(reservoir_pass1_bytes, quantized_dataset_bytes)`
    /// for quantizing an `(n_rows, n_features)` dataset under `binning` without allocating.
    pub fn estimate_quantization_bytes(
        n_rows: usize,
        n_features: usize,
        binning: &BinningConfig,
    ) -> Result<(usize, usize)> {
        if n_rows == 0 || u32::try_from(n_rows).is_err() {
            return Err(ArborError::InvalidConfig {
                field: "n_rows",
                reason: format!("must be in 1..={}, got {n_rows}", u32::MAX),
            });
        }
        if n_features == 0 || u32::try_from(n_features).is_err() {
            return Err(ArborError::InvalidConfig {
                field: "n_features",
                reason: format!("must be in 1..={}, got {n_features}", u32::MAX),
            });
        }
        binning.validate()?;

        let s = n_rows.min(binning.subsample_for_bin);
        let feat_vec_overhead =
            n_features
                .checked_mul(24)
                .ok_or_else(|| ArborError::InvalidConfig {
                    field: "n_features",
                    reason: format!(
                        "feature metadata overhead for {n_features} features overflows usize"
                    ),
                })?;

        let reservoir_pass1_bytes = match s.checked_mul(n_features) {
            Some(cells) if cells <= MAX_DENSE_RESERVOIR_CELLS => cells
                .checked_mul(8)
                .and_then(|v| v.checked_add(feat_vec_overhead))
                .ok_or_else(|| ArborError::InvalidConfig {
                    field: "n_rows",
                    reason: "reservoir_pass1_bytes overflows usize".to_string(),
                })?,
            maybe_cells => {
                let dense_cells_f = (s as f64) * (n_features as f64);
                let active_ratio = (1.0 - binning.sparse_threshold).max(0.0);
                let est_non_sparse = (active_ratio * dense_cells_f).ceil();
                let non_sparse_cells =
                    if !est_non_sparse.is_finite() || est_non_sparse >= (usize::MAX as f64) {
                        return Err(ArborError::InvalidConfig {
                            field: "n_rows",
                            reason: "reservoir_pass1_bytes overflows usize".to_string(),
                        });
                    } else {
                        let c = (est_non_sparse as usize).max(s);
                        match maybe_cells {
                            Some(cells) => c.min(cells),
                            None => c,
                        }
                    };
                non_sparse_cells
                    .checked_mul(16)
                    .and_then(|v| v.checked_add(feat_vec_overhead))
                    .ok_or_else(|| ArborError::InvalidConfig {
                        field: "n_rows",
                        reason: "reservoir_pass1_bytes overflows usize".to_string(),
                    })?
            }
        };

        let b_col = if binning.max_bin <= 16 {
            n_rows.div_ceil(2)
        } else if binning.max_bin <= 256 {
            n_rows
        } else {
            n_rows
                .checked_mul(2)
                .ok_or_else(|| ArborError::InvalidConfig {
                    field: "n_rows",
                    reason: format!("DenseU16 column byte size for {n_rows} rows overflows usize"),
                })?
        };
        let mapper_bytes = usize::from(binning.max_bin).checked_mul(8).ok_or_else(|| {
            ArborError::InvalidConfig {
                field: "max_bin",
                reason: "bin mapper byte size overflows usize".to_string(),
            }
        })?;
        let per_col_bytes = b_col
            .checked_add(core::mem::size_of::<FeatureColumnMeta>())
            .and_then(|v| v.checked_add(core::mem::size_of::<FeatureColumn>()))
            .and_then(|v| v.checked_add(mapper_bytes))
            .ok_or_else(|| ArborError::InvalidConfig {
                field: "n_rows",
                reason: "per-column quantized_dataset_bytes overflows usize".to_string(),
            })?;
        let quantized_dataset_bytes =
            n_features
                .checked_mul(per_col_bytes)
                .ok_or_else(|| ArborError::InvalidConfig {
                    field: "n_features",
                    reason: "total quantized_dataset_bytes overflows usize".to_string(),
                })?;

        Ok((reservoir_pass1_bytes, quantized_dataset_bytes))
    }

    /// Borrows feature `feature` as a zero-copy [`PartitionColumn`] carrying its exact
    /// [`FeatureColumnMeta::num_bins`] bound (or [`crate::partition::BundledSubFeatureWindow`]
    /// when EFB-bundled) for [`crate::partition::DataPartition`].
    #[inline]
    pub fn partition_column(&self, feature: usize) -> Result<PartitionColumn<'_>> {
        if feature >= self.n_features {
            return Err(ArborError::InvalidData {
                context: "QuantizedDataset::partition_column",
                reason: format!(
                    "feature index {feature} out of bounds for n_features={}",
                    self.n_features
                ),
            });
        }
        if let Some((bundle_id, sub_idx)) = self.feature_to_bundle[feature] {
            self.bundles[bundle_id as usize].as_partition_column_for_sub(sub_idx as usize)
        } else {
            self.columns[feature].as_partition_column_with_bins(self.column_meta[feature].num_bins)
        }
    }

    /// Builds a [`LeafHistLayout`] ordered by [`Self::execution_groups`] so every unbundled
    /// feature and every EFB bundle's constituent sub-features occupy a contiguous, strictly
    /// ascending range of 16-bin-aligned histogram slots.
    ///
    /// When `self.bundles().is_empty()`, this matches [`LeafHistLayout::from_metas`] identically.
    pub fn build_leaf_hist_layout(&self) -> Result<LeafHistLayout> {
        if self.bundles.is_empty() {
            return LeafHistLayout::from_metas(&self.column_meta);
        }

        let mut order = Vec::with_capacity(self.n_features);
        for &group in &self.execution_groups {
            match group {
                ExecutionGroup::Single { feature } => order.push(feature as usize),
                ExecutionGroup::Bundle { bundle_id } => {
                    for sub in self.bundles[bundle_id as usize].sub_features() {
                        order.push(sub.feature as usize);
                    }
                }
            }
        }
        for (f, meta) in self.column_meta.iter().enumerate() {
            if meta.is_trivial {
                order.push(f);
            }
        }

        LeafHistLayout::from_metas_with_order(&self.column_meta, &order)
    }

    /// Materializes a 64-byte aligned [`RowMajorMultiValBin`] aligned with `layout` across all
    /// [`Self::execution_groups`] in parallel via `pool`.
    pub fn build_row_major_bin(
        &self,
        layout: &LeafHistLayout,
        sparse_threshold: f64,
        pool: &ThreadPool,
    ) -> Result<RowMajorMultiValBin> {
        const CTX: &str = "QuantizedDataset::build_row_major_bin";
        if layout.num_features() != self.n_features {
            return Err(ArborError::ShapeMismatch {
                context: CTX,
                expected: self.n_features,
                actual: layout.num_features(),
            });
        }
        if self.execution_groups.is_empty() {
            return Err(ArborError::InvalidData {
                context: CTX,
                reason: "cannot build RowMajorMultiValBin for dataset with 0 non-trivial features"
                    .to_string(),
            });
        }

        let mut bundle_specs: Vec<Vec<RowMajorSubFeatureSpec>> =
            Vec::with_capacity(self.bundles.len());
        for bundle in &self.bundles {
            let mut specs = Vec::with_capacity(bundle.sub_features().len());
            for &sub in bundle.sub_features() {
                let fm = layout.feature_meta(sub.feature as usize)?;
                if fm.is_trivial || fm.num_bins != sub.num_bins {
                    return Err(ArborError::InvalidData {
                        context: CTX,
                        reason: format!(
                            "LeafHistLayout mismatch for bundled feature {} (layout num_bins={}, is_trivial={}, bundle num_bins={})",
                            sub.feature, fm.num_bins, fm.is_trivial, sub.num_bins
                        ),
                    });
                }
                specs.push(RowMajorSubFeatureSpec {
                    feature: sub.feature,
                    slot_offset: fm.slot_offset,
                    bin_offset: sub.bin_offset,
                    num_bins: sub.num_bins,
                    most_freq_bin: sub.most_freq_bin,
                });
            }
            bundle_specs.push(specs);
        }

        let mut sources: Vec<RowMajorGroupSource<'_>> =
            Vec::with_capacity(self.execution_groups.len());
        for &group in &self.execution_groups {
            match group {
                ExecutionGroup::Single { feature } => {
                    let f = feature as usize;
                    let fm = layout.feature_meta(f)?;
                    let meta = &self.column_meta[f];
                    if fm.is_trivial || fm.num_bins != meta.num_bins {
                        return Err(ArborError::InvalidData {
                            context: CTX,
                            reason: format!(
                                "LeafHistLayout mismatch for feature {f} (layout num_bins={}, is_trivial={}, meta num_bins={})",
                                fm.num_bins, fm.is_trivial, meta.num_bins
                            ),
                        });
                    }
                    let src = match &self.columns[f] {
                        FeatureColumn::DenseU4 {
                            num_rows,
                            packed_bins,
                        } => RowMajorGroupSource::DenseU4 {
                            num_rows: *num_rows,
                            packed_bins: packed_bins.as_slice(),
                            num_bins: meta.num_bins,
                            slot_offset: fm.slot_offset,
                        },
                        FeatureColumn::DenseU8 { bins } => RowMajorGroupSource::DenseU8 {
                            bins: bins.as_slice(),
                            num_bins: meta.num_bins,
                            bundled_subs: None,
                            slot_offset: fm.slot_offset,
                        },
                        FeatureColumn::DenseU16 { bins } => RowMajorGroupSource::DenseU16 {
                            bins: bins.as_slice(),
                            num_bins: meta.num_bins,
                            bundled_subs: None,
                            slot_offset: fm.slot_offset,
                        },
                        FeatureColumn::SparseU8 {
                            num_rows,
                            row_indices,
                            bins,
                            most_freq_bin,
                        } => RowMajorGroupSource::SparseU8 {
                            num_rows: *num_rows,
                            row_indices: row_indices.as_slice(),
                            bins: bins.as_slice(),
                            num_bins: meta.num_bins,
                            unbundled: Some((*most_freq_bin, fm.slot_offset)),
                            bundled_subs: None,
                        },
                        FeatureColumn::SparseU16 {
                            num_rows,
                            row_indices,
                            bins,
                            most_freq_bin,
                        } => RowMajorGroupSource::SparseU16 {
                            num_rows: *num_rows,
                            row_indices: row_indices.as_slice(),
                            bins: bins.as_slice(),
                            num_bins: meta.num_bins,
                            unbundled: Some((*most_freq_bin, fm.slot_offset)),
                            bundled_subs: None,
                        },
                        FeatureColumn::Trivial { .. } => {
                            return Err(ArborError::InvalidData {
                                context: CTX,
                                reason: format!(
                                    "execution group Single({f}) unexpectedly references a Trivial column"
                                ),
                            });
                        }
                    };
                    sources.push(src);
                }
                ExecutionGroup::Bundle { bundle_id } => {
                    let b_id = bundle_id as usize;
                    let bundle = &self.bundles[b_id];
                    let subs = bundle_specs[b_id].as_slice();
                    let src = match bundle.column() {
                        BundledColumn::DenseU8 { bins } => RowMajorGroupSource::DenseU8 {
                            bins: bins.as_slice(),
                            num_bins: bundle.total_bins(),
                            bundled_subs: Some(subs),
                            slot_offset: 0,
                        },
                        BundledColumn::DenseU16 { bins } => RowMajorGroupSource::DenseU16 {
                            bins: bins.as_slice(),
                            num_bins: bundle.total_bins(),
                            bundled_subs: Some(subs),
                            slot_offset: 0,
                        },
                        BundledColumn::SparseU8 {
                            num_rows,
                            row_indices,
                            bins,
                        } => RowMajorGroupSource::SparseU8 {
                            num_rows: *num_rows,
                            row_indices: row_indices.as_slice(),
                            bins: bins.as_slice(),
                            num_bins: bundle.total_bins(),
                            unbundled: None,
                            bundled_subs: Some(subs),
                        },
                        BundledColumn::SparseU16 {
                            num_rows,
                            row_indices,
                            bins,
                        } => RowMajorGroupSource::SparseU16 {
                            num_rows: *num_rows,
                            row_indices: row_indices.as_slice(),
                            bins: bins.as_slice(),
                            num_bins: bundle.total_bins(),
                            unbundled: None,
                            bundled_subs: Some(subs),
                        },
                    };
                    sources.push(src);
                }
            }
        }

        RowMajorMultiValBin::try_from_sources(
            self.n_rows,
            layout.total_padded_bins(),
            &sources,
            sparse_threshold,
            pool,
        )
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

        let quantizer = builder.finish_pass1(pool)?;
        Self::finish_from_quantizer(view, quantizer, binning, pool)
    }

    /// Quantizes any zero-copy [`RowBlockView`] using pre-fitted [`BinMappers`] without refitting
    /// mappers, streaming internal `16,384`-row sub-blocks through [`StreamingQuantizer`] and
    /// applying optional EFB bundling per `binning`.
    ///
    /// Fails closed on feature-count mismatch (`ShapeMismatch`), per-feature [`FeatureKind`]
    /// mismatch (`InvalidData`), invalid `binning` config, `±inf`, invalid categoricals, or
    /// missing values on features fitted without `missing_bin`.
    pub fn from_block_with_mappers(
        view: RowBlockView<'_>,
        feature_kinds: &[FeatureKind],
        mappers: &BinMappers,
        binning: &BinningConfig,
        pool: &ThreadPool,
    ) -> Result<Self> {
        const CTX: &str = "QuantizedDataset::from_block_with_mappers";
        binning.validate()?;
        let n_cols = view.n_cols();
        if feature_kinds.len() != n_cols {
            return Err(ArborError::ShapeMismatch {
                context: CTX,
                expected: n_cols,
                actual: feature_kinds.len(),
            });
        }
        if mappers.len() != n_cols {
            return Err(ArborError::ShapeMismatch {
                context: CTX,
                expected: n_cols,
                actual: mappers.len(),
            });
        }
        for (f, (&expected_kind, mapper)) in feature_kinds
            .iter()
            .zip(mappers.as_slice().iter())
            .enumerate()
        {
            if mapper.feature_kind() != expected_kind {
                return Err(ArborError::InvalidData {
                    context: CTX,
                    reason: format!(
                        "feature {f} kind mismatch: expected {expected_kind:?}, mapper has {:?}",
                        mapper.feature_kind()
                    ),
                });
            }
        }

        let quantizer = StreamingQuantizer::try_from_mappers(
            mappers.clone(),
            view.n_rows(),
            binning.sparse_threshold,
        )?;
        let (dataset, _) = Self::finish_from_quantizer(view, quantizer, binning, pool)?;
        Ok(dataset)
    }

    /// Streams `view` through a ready Pass-2 [`StreamingQuantizer`] and applies optional EFB
    /// bundling.
    fn finish_from_quantizer(
        view: RowBlockView<'_>,
        mut quantizer: StreamingQuantizer,
        binning: &BinningConfig,
        pool: &ThreadPool,
    ) -> Result<(Self, BinMappers)> {
        let n_rows = view.n_rows();
        let mut start = 0usize;
        while start < n_rows {
            let end = (start + DEFAULT_STREAMING_BLOCK_ROWS).min(n_rows);
            let sub = view.slice_rows(start..end)?;
            quantizer.push_pass2(sub, pool)?;
            start = end;
        }

        let (dataset, mappers) = quantizer.finish()?;
        if binning.enable_efb && dataset.n_features >= 2 {
            let efb_spec = EfbSpec::from_binning_config(binning)?;
            let efb_set = build_efb_bundles(
                dataset.n_rows,
                &dataset.columns,
                &dataset.column_meta,
                efb_spec,
                pool,
            )?;
            if !efb_set.bundles.is_empty() {
                let QuantizedDataset {
                    n_rows,
                    mut columns,
                    column_meta,
                    ..
                } = dataset;
                // Immediate memory reclamation: drop bundled sparse AlignedVec allocations.
                for (f, loc) in efb_set.feature_to_bundle.iter().enumerate() {
                    if loc.is_some() {
                        columns[f] = FeatureColumn::Trivial { num_rows: n_rows };
                    }
                }
                let bundled =
                    Self::try_new_with_bundles(n_rows, columns, column_meta, efb_set.bundles)?;
                return Ok((bundled, mappers));
            }
        }
        Ok((dataset, mappers))
    }

    /// Slices the selected `rows` into a new validated [`QuantizedDataset`], preserving all
    /// per-feature metadata, `Trivial`/`DenseU4`/`DenseU8`/`DenseU16`/`SparseU8`/`SparseU16`
    /// column layouts, EFB bundles, and `ExecutionGroup` ordering (enabling `0`-ULP identical
    /// [`RowMajorMultiValBin`] construction).
    ///
    /// Fails closed on empty `rows` or any out-of-bounds row index `>= self.n_rows()`.
    pub fn slice_rows(&self, rows: &[u32]) -> Result<Self> {
        const CTX: &str = "QuantizedDataset::slice_rows";
        if rows.is_empty() {
            return Err(ArborError::InvalidData {
                context: CTX,
                reason: "rows must be non-empty".to_string(),
            });
        }
        if u32::try_from(rows.len()).is_err() {
            return Err(ArborError::InvalidData {
                context: CTX,
                reason: format!("rows.len() ({}) exceeds u32::MAX", rows.len()),
            });
        }

        let mut strictly_ascending = true;
        let mut prev: Option<u32> = None;
        for (pos, &r) in rows.iter().enumerate() {
            if (r as usize) >= self.n_rows {
                return Err(ArborError::InvalidData {
                    context: CTX,
                    reason: format!("rows[{pos}] = {r} out of bounds for n_rows={}", self.n_rows),
                });
            }
            if let Some(p) = prev
                && r <= p
            {
                strictly_ascending = false;
            }
            prev = Some(r);
        }

        let mut sliced_columns = Vec::with_capacity(self.n_features);
        for col in &self.columns {
            sliced_columns.push(col.slice_rows(rows, strictly_ascending)?);
        }
        let mut sliced_bundles = Vec::with_capacity(self.bundles.len());
        for bundle in &self.bundles {
            sliced_bundles.push(bundle.slice_rows(rows, strictly_ascending)?);
        }

        Self::try_new_with_bundles(
            rows.len(),
            sliced_columns,
            self.column_meta.clone(),
            sliced_bundles,
        )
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

    // M4-T14 (dataset layer): QuantizedDataset EFB immediate memory reclamation, transparent
    // `bin_at` & `partition_column` parity, `build_leaf_hist_layout`, and `build_row_major_bin`.
    #[test]
    fn m4_t14_quantized_dataset_efb_reclamation_and_transparent_access() {
        use crate::arena::DoubleIndexBuf;
        use crate::kernels::build_column_histogram_det_block_contiguous;
        use crate::partition::{DataPartition, NodeRange, SplitDecision, SplitKind};
        use crate::types::{GradHess, HistBin};

        #[cfg(miri)]
        let (n_rows, n_blocks, block_width) = (48usize, 2usize, 6usize);
        #[cfg(not(miri))]
        let (n_rows, n_blocks, block_width) = (640usize, 4usize, 12usize);

        let n_dense = 2usize;
        let n_cols = n_dense + n_blocks * block_width;
        let mut features = vec![0.0_f32; n_rows * n_cols];
        for r in 0..n_rows {
            // Dense feature 0 (low-cardinality -> DenseU4) and dense feature 1 (medium -> DenseU8).
            features[r * n_cols] = (r % 8) as f32;
            features[r * n_cols + 1] = ((r * 7) % 31) as f32 - 15.0;
            // Disjoint multi-hot sparse blocks (zero conflicts -> 100% lossless EFB).
            for blk in 0..n_blocks {
                if (r + blk) % 10 != 0 {
                    let active_slot = (r + blk * 3) % block_width;
                    let col = n_dense + blk * block_width + active_slot;
                    features[r * n_cols + col] = (((r * 5 + blk) % 6) + 1) as f32;
                }
            }
        }
        let kinds = vec![FeatureKind::Numerical; n_cols];
        let view = RowMajorView::try_new(&features, n_rows, n_cols).unwrap();

        let binning_unbundled = BinningConfig {
            max_bin: 32,
            min_data_in_bin: 1,
            subsample_for_bin: n_rows,
            enable_efb: false,
            max_efb_conflict_rate: 0.0,
            sparse_threshold: 0.7,
        };
        let binning_efb = BinningConfig {
            enable_efb: true,
            ..binning_unbundled
        };
        let det = DeterminismConfig {
            seed: 42,
            deterministic: true,
            deterministic_row_block_size: 32,
        };
        let pool1 = ThreadPool::new(1).unwrap();
        let pool2 = ThreadPool::new(2).unwrap();

        let (ds_raw, m_raw) =
            QuantizedDataset::from_row_major_f32(view, &kinds, &binning_unbundled, &det, &pool2)
                .unwrap();
        let (ds_efb_1t, m_efb_1t) =
            QuantizedDataset::from_row_major_f32(view, &kinds, &binning_efb, &det, &pool1).unwrap();
        let (ds_efb_2t, m_efb_2t) =
            QuantizedDataset::from_row_major_f32(view, &kinds, &binning_efb, &det, &pool2).unwrap();

        assert_eq!(m_raw, m_efb_1t);
        assert_eq!(m_efb_1t, m_efb_2t);
        assert_eq!(ds_efb_1t, ds_efb_2t);

        assert_eq!(ds_raw.num_bundles(), 0);
        assert!(ds_efb_2t.num_bundles() >= 2);
        assert!(ds_efb_2t.execution_groups().len() < ds_raw.execution_groups().len());

        // Immediate memory reclamation: bundled columns are replaced by 0-byte Trivial placeholders
        // and overall storage_bytes() drops sharply.
        let mut bundled_feats = 0usize;
        for f in 0..n_cols {
            if ds_efb_2t.feature_bundle_location(f).is_some() {
                bundled_feats += 1;
                assert!(
                    ds_efb_2t.column(f).unwrap().is_trivial(),
                    "bundled feature {f} must have its column reclaimed to Trivial"
                );
                assert_eq!(ds_efb_2t.column(f).unwrap().storage_bytes(), 0);
            }
        }
        assert!(bundled_feats >= n_blocks * block_width);
        assert!(
            ds_efb_2t.storage_bytes() * 2 < ds_raw.storage_bytes(),
            "expected sharp EFB storage drop: bundled={} B vs unbundled={} B",
            ds_efb_2t.storage_bytes(),
            ds_raw.storage_bytes()
        );

        // Transparent `bin_at` parity on every (row, feature).
        for r in 0..n_rows {
            for f in 0..n_cols {
                assert_eq!(
                    ds_efb_2t.bin_at(r, f).unwrap(),
                    ds_raw.bin_at(r, f).unwrap(),
                    "bin_at mismatch at row={r} feature={f}"
                );
            }
        }

        // Transparent `partition_column` parity via DataPartition::split across unbundled & bundled.
        let sample_feats = [0usize, 1, n_dense, n_dense + block_width - 1, n_cols - 1];
        for f in sample_feats {
            let meta = ds_efb_2t.column_meta(f).unwrap();
            let dec = SplitDecision {
                kind: SplitKind::Numerical {
                    threshold: meta.num_bins / 2,
                },
                missing_bin: meta.missing_bin,
                default_left: false,
            };
            let mut p_raw = DataPartition::try_new(n_rows, 2).unwrap();
            let mut p_efb = DataPartition::try_new(n_rows, 2).unwrap();
            let mut idx_raw = DoubleIndexBuf::try_new(n_rows).unwrap();
            let mut idx_efb = DoubleIndexBuf::try_new(n_rows).unwrap();
            let range = NodeRange::new(0, n_rows);
            let (lr, rr) = p_raw
                .split(
                    &mut idx_raw,
                    range,
                    ds_raw.partition_column(f).unwrap(),
                    dec,
                    &det,
                    &pool2,
                )
                .unwrap();
            let (le, re) = p_efb
                .split(
                    &mut idx_efb,
                    range,
                    ds_efb_2t.partition_column(f).unwrap(),
                    dec,
                    &det,
                    &pool2,
                )
                .unwrap();
            assert_eq!((le, re), (lr, rr));
            assert_eq!(idx_efb.active(), idx_raw.active());
        }

        // `build_leaf_hist_layout` groups bundled sub-features contiguously and `build_row_major_bin`
        // matches unbundled `build_column_histogram_det_block_contiguous` to 0 ULPs.
        let layout_efb = ds_efb_2t.build_leaf_hist_layout().unwrap();
        for bundle in ds_efb_2t.bundles() {
            let subs = bundle.sub_features();
            for pair in subs.windows(2) {
                let fm0 = layout_efb.feature_meta(pair[0].feature as usize).unwrap();
                let fm1 = layout_efb.feature_meta(pair[1].feature as usize).unwrap();
                assert_eq!(fm0.slot_offset + fm0.padded_bins, fm1.slot_offset);
            }
        }

        let rmb = ds_efb_2t
            .build_row_major_bin(&layout_efb, binning_efb.sparse_threshold, &pool2)
            .unwrap();
        let grads: Vec<GradHess> = (0..n_rows)
            .map(|r| GradHess::new(((r as f32) * 0.13) - 3.5, 1.0 + ((r % 5) as f32) * 0.25))
            .collect();
        let mut total = HistBin::zero();
        for &gh in &grads {
            total.accumulate(gh);
        }
        let mut rm_hist = vec![HistBin::zero(); layout_efb.total_padded_bins()];
        let mut rm_counts = vec![0u32; layout_efb.total_padded_bins()];
        rmb.build_block_contiguous(
            0..n_rows,
            &grads,
            total,
            None,
            None,
            &mut rm_hist,
            &mut rm_counts,
        )
        .unwrap();

        for f in 0..n_cols {
            let fm = layout_efb.feature_meta(f).unwrap();
            let nb = usize::from(fm.num_bins);
            let mut ref_h = vec![HistBin::zero(); nb];
            let mut ref_c = vec![0u32; nb];
            build_column_histogram_det_block_contiguous(
                ds_raw.column(f).unwrap(),
                ds_raw.column_meta(f).unwrap(),
                0..n_rows,
                &grads,
                total,
                &mut ref_h,
                &mut ref_c,
            )
            .unwrap();
            for b in 0..nb {
                let s = fm.slot_offset + b;
                assert_eq!(rm_counts[s], ref_c[b]);
                assert_eq!(rm_hist[s].sum_grad.to_bits(), ref_h[b].sum_grad.to_bits());
                assert_eq!(rm_hist[s].sum_hess.to_bits(), ref_h[b].sum_hess.to_bits());
            }
        }
    }

    #[test]
    fn quantized_dataset_try_new_with_bundles_validation_and_reclamation() {
        let n_rows = 16usize;
        let meta = FeatureColumnMeta {
            kind: FeatureKind::Numerical,
            num_bins: 6,
            default_bin: 0,
            most_freq_bin: 0,
            missing_bin: None,
            has_missing: false,
            is_trivial: false,
            sparse_rate: 0.875,
        };
        let mut w0 = ColumnChunkWriter::try_new_for_meta(n_rows, &meta, 0.7).unwrap();
        w0.extend_non_default(&[(0, 1), (4, 2)]).unwrap();
        let col0 = w0.finish().unwrap();

        let mut w1 = ColumnChunkWriter::try_new_for_meta(n_rows, &meta, 0.7).unwrap();
        w1.extend_non_default(&[(1, 3), (5, 4)]).unwrap();
        let col1 = w1.finish().unwrap();

        let pool = ThreadPool::new(1).unwrap();
        let efb_set = build_efb_bundles(
            n_rows,
            &[col0.clone(), col1.clone()],
            &[meta, meta],
            EfbSpec {
                max_conflict_rate: 0.0,
                sparse_threshold: 0.7,
                max_bundle_bins: 256,
            },
            &pool,
        )
        .unwrap();
        assert_eq!(efb_set.bundles.len(), 1);

        // Passing original unbundled columns to try_new_with_bundles reclaims them immediately.
        let ds = QuantizedDataset::try_new_with_bundles(
            n_rows,
            vec![col0.clone(), col1.clone()],
            vec![meta, meta],
            efb_set.bundles.clone(),
        )
        .unwrap();
        assert!(ds.column(0).unwrap().is_trivial());
        assert!(ds.column(1).unwrap().is_trivial());
        assert_eq!(ds.storage_bytes(), ds.bundles()[0].storage_bytes());
        assert_eq!(ds.bin_at(0, 0).unwrap(), 1);
        assert_eq!(ds.bin_at(5, 1).unwrap(), 4);

        // Duplicate bundle claiming the same features must be rejected.
        let dup_bundles = vec![efb_set.bundles[0].clone(), efb_set.bundles[0].clone()];
        assert!(matches!(
            QuantizedDataset::try_new_with_bundles(
                n_rows,
                vec![col0.clone(), col1.clone()],
                vec![meta, meta],
                dup_bundles,
            ),
            Err(ArborError::InvalidData { .. })
        ));

        // Mismatched metadata (`most_freq_bin` differs from bundle) must be rejected.
        let mut bad_meta = meta;
        bad_meta.most_freq_bin = 1;
        assert!(matches!(
            QuantizedDataset::try_new_with_bundles(
                n_rows,
                vec![
                    FeatureColumn::Trivial { num_rows: n_rows },
                    FeatureColumn::Trivial { num_rows: n_rows },
                ],
                vec![bad_meta, meta],
                efb_set.bundles.clone(),
            ),
            Err(ArborError::InvalidData { .. })
        ));

        // Mismatched n_rows vs bundle.num_rows() must be rejected.
        assert!(matches!(
            QuantizedDataset::try_new_with_bundles(
                n_rows + 1,
                vec![
                    FeatureColumn::Trivial {
                        num_rows: n_rows + 1
                    },
                    FeatureColumn::Trivial {
                        num_rows: n_rows + 1
                    },
                ],
                vec![meta, meta],
                efb_set.bundles,
            ),
            Err(ArborError::ShapeMismatch { .. })
        ));
    }

    #[test]
    fn estimate_quantization_bytes_validation_and_regimes() {
        let bin_u4 = BinningConfig::default().with_max_bin(16);
        let bin_u8 = BinningConfig::default().with_max_bin(255);
        let bin_u16 = BinningConfig::default().with_max_bin(512);

        assert!(QuantizedDataset::estimate_quantization_bytes(0, 10, &bin_u8).is_err());
        assert!(QuantizedDataset::estimate_quantization_bytes(10, 0, &bin_u8).is_err());
        assert!(
            QuantizedDataset::estimate_quantization_bytes(
                10,
                10,
                &BinningConfig::default().with_max_bin(1)
            )
            .is_err()
        );

        let (res_u4, ds_u4) =
            QuantizedDataset::estimate_quantization_bytes(1000, 10, &bin_u4).unwrap();
        let (res_u8, ds_u8) =
            QuantizedDataset::estimate_quantization_bytes(1000, 10, &bin_u8).unwrap();
        let (res_u16, ds_u16) =
            QuantizedDataset::estimate_quantization_bytes(1000, 10, &bin_u16).unwrap();

        assert_eq!(res_u4, 8 * 1000 * 10 + 24 * 10);
        assert_eq!(res_u4, res_u8);
        assert_eq!(res_u8, res_u16);
        assert!(ds_u4 < ds_u8);
        assert!(ds_u8 < ds_u16);

        // Large reservoir exceeding MAX_DENSE_RESERVOIR_CELLS transitions to sparse estimate.
        let (res_large, ds_large) =
            QuantizedDataset::estimate_quantization_bytes(100_000, 100, &bin_u8).unwrap();
        assert!(res_large > 0);
        assert!(ds_large > ds_u8);
    }

    #[test]
    fn issue20_fit_row_subset_and_from_block_with_mappers_zero_ulp_all_layouts() {
        #[cfg(miri)]
        const N_FULL: usize = 48;
        #[cfg(not(miri))]
        const N_FULL: usize = 640;

        let kinds = [
            FeatureKind::Numerical,
            FeatureKind::Numerical,
            FeatureKind::Categorical { cardinality: 16 },
            FeatureKind::Numerical,
        ];
        let n_cols = kinds.len();

        let mut rm_f32 = vec![0.0_f32; N_FULL * n_cols];
        for r in 0..N_FULL {
            // Col 0: continuous with NaN and -0.0
            rm_f32[r * n_cols] = if r % 19 == 0 {
                f32::NAN
            } else if r % 11 == 0 {
                -0.0
            } else {
                ((r as f32) * 0.37).sin() * 100.0
            };
            // Col 1: sparse numerical
            rm_f32[r * n_cols + 1] = if r % 7 == 0 {
                (r % 23) as f32 + 1.0
            } else {
                0.0
            };
            // Col 2: categorical with missing
            rm_f32[r * n_cols + 2] = if r % 29 == 0 {
                f32::NAN
            } else {
                (r % 9) as f32
            };
            // Col 3: constant trivial column
            rm_f32[r * n_cols + 3] = 42.0;
        }
        let rm_f64: Vec<f64> = rm_f32.iter().map(|&v| f64::from(v)).collect();

        // Build ColMajor & CSR representations of the full dataset.
        let mut cm_f32 = Vec::with_capacity(N_FULL * n_cols);
        let mut cm_f64 = Vec::with_capacity(N_FULL * n_cols);
        for c in 0..n_cols {
            for r in 0..N_FULL {
                cm_f32.push(rm_f32[r * n_cols + c]);
                cm_f64.push(rm_f64[r * n_cols + c]);
            }
        }
        let mut indptr = Vec::with_capacity(N_FULL + 1);
        let mut indices = Vec::new();
        let mut csr_f32_vals = Vec::new();
        let mut csr_f64_vals = Vec::new();
        indptr.push(0);
        for r in 0..N_FULL {
            for c in 0..n_cols {
                let v = rm_f32[r * n_cols + c];
                if v.is_nan() || v != 0.0 {
                    indices.push(c as u32);
                    csr_f32_vals.push(v);
                    csr_f64_vals.push(f64::from(v));
                }
            }
            indptr.push(csr_f32_vals.len());
        }

        // Select a non-contiguous strictly ascending row subset (train fold).
        let subset_rows: Vec<u32> = (0..N_FULL as u32).filter(|&r| r % 3 != 1).collect();
        let mut mat_sub_f32 = Vec::with_capacity(subset_rows.len() * n_cols);
        for &r in &subset_rows {
            let start = (r as usize) * n_cols;
            mat_sub_f32.extend_from_slice(&rm_f32[start..start + n_cols]);
        }

        // Exercise both exact fit and reservoir subsampling (`subsample_for_bin < subset_rows.len()`).
        let binning = BinningConfig {
            max_bin: 32,
            min_data_in_bin: 2,
            subsample_for_bin: (subset_rows.len() / 2).max(8),
            enable_efb: true,
            max_efb_conflict_rate: 0.0,
            sparse_threshold: 0.7,
        };
        let det = DeterminismConfig::new()
            .with_seed(1337)
            .with_deterministic(true);
        let pool1 = ThreadPool::new(1).unwrap();
        let pool4 = ThreadPool::new(4).unwrap();

        let sub_view_direct =
            RowMajorView::try_new(&mat_sub_f32, subset_rows.len(), n_cols).unwrap();
        let (ds_direct, m_direct) = QuantizedDataset::from_block(
            RowBlockView::from(sub_view_direct),
            &kinds,
            &binning,
            &det,
            &pool1,
        )
        .unwrap();

        let views: [RowBlockView<'_>; 6] = [
            RowBlockView::from(RowMajorView::try_new(&rm_f32, N_FULL, n_cols).unwrap()),
            RowBlockView::from(RowMajorView::try_new(&rm_f64, N_FULL, n_cols).unwrap()),
            RowBlockView::from(ColMajorView::try_new(&cm_f32, N_FULL, n_cols).unwrap()),
            RowBlockView::from(ColMajorView::try_new(&cm_f64, N_FULL, n_cols).unwrap()),
            RowBlockView::from(
                CsrView::try_new(N_FULL, n_cols, &indptr, &indices, &csr_f32_vals).unwrap(),
            ),
            RowBlockView::from(
                CsrView::try_new(N_FULL, n_cols, &indptr, &indices, &csr_f64_vals).unwrap(),
            ),
        ];

        for (v_idx, &v) in views.iter().enumerate() {
            let m_1t = BinMappers::fit_row_subset(v, &subset_rows, &kinds, &binning, &det, &pool1)
                .unwrap();
            let m_4t = BinMappers::fit_row_subset(v, &subset_rows, &kinds, &binning, &det, &pool4)
                .unwrap();
            assert_eq!(
                m_1t, m_direct,
                "layout {v_idx}: fit_row_subset 1T != direct"
            );
            assert_eq!(
                m_4t, m_direct,
                "layout {v_idx}: fit_row_subset 4T != direct"
            );

            let q_1t =
                QuantizedDataset::from_block_with_mappers(v, &kinds, &m_1t, &binning, &pool1)
                    .unwrap();
            let q_4t =
                QuantizedDataset::from_block_with_mappers(v, &kinds, &m_4t, &binning, &pool4)
                    .unwrap();
            assert_eq!(
                q_1t, q_4t,
                "layout {v_idx}: from_block_with_mappers 1T != 4T"
            );
            assert_eq!(q_1t.n_rows(), N_FULL);
            for (sub_i, &orig_r) in subset_rows.iter().enumerate() {
                for f in 0..n_cols {
                    assert_eq!(
                        q_1t.bin_at(orig_r as usize, f).unwrap(),
                        ds_direct.bin_at(sub_i, f).unwrap()
                    );
                }
            }
        }

        // Verify `±inf` OUTSIDE `subset_rows` does not pollute `fit_row_subset`, while `±inf`
        // INSIDE `subset_rows` is rejected!
        let mut rm_with_outside_inf = rm_f32.clone();
        rm_with_outside_inf[n_cols] = f32::INFINITY; // row 1 is not in subset_rows (1 % 3 == 1)
        let m_outside_inf = BinMappers::fit_row_subset(
            RowBlockView::from(
                RowMajorView::try_new(&rm_with_outside_inf, N_FULL, n_cols).unwrap(),
            ),
            &subset_rows,
            &kinds,
            &binning,
            &det,
            &pool1,
        )
        .unwrap();
        assert_eq!(m_outside_inf, m_direct);

        let mut rm_with_inside_inf = rm_f32.clone();
        rm_with_inside_inf[0] = f32::NEG_INFINITY; // row 0 IS in subset_rows
        assert!(matches!(
            BinMappers::fit_row_subset(
                RowBlockView::from(
                    RowMajorView::try_new(&rm_with_inside_inf, N_FULL, n_cols).unwrap()
                ),
                &subset_rows,
                &kinds,
                &binning,
                &det,
                &pool1,
            ),
            Err(ArborError::InvalidFloat { .. })
        ));

        // Fail-closed validation checks on fit_row_subset and from_block_with_mappers.
        let full_view = RowBlockView::from(RowMajorView::try_new(&rm_f32, N_FULL, n_cols).unwrap());
        assert!(matches!(
            BinMappers::fit_row_subset(full_view, &[], &kinds, &binning, &det, &pool1),
            Err(ArborError::InvalidData { .. })
        ));
        assert!(matches!(
            BinMappers::fit_row_subset(full_view, &[0, 2, 2, 5], &kinds, &binning, &det, &pool1),
            Err(ArborError::InvalidData { .. })
        ));
        assert!(matches!(
            BinMappers::fit_row_subset(full_view, &[0, 5, 3], &kinds, &binning, &det, &pool1),
            Err(ArborError::InvalidData { .. })
        ));
        assert!(matches!(
            BinMappers::fit_row_subset(
                full_view,
                &[0, N_FULL as u32],
                &kinds,
                &binning,
                &det,
                &pool1
            ),
            Err(ArborError::InvalidData { .. })
        ));
        assert!(matches!(
            BinMappers::fit_row_subset(full_view, &[0, 1], &kinds[..2], &binning, &det, &pool1),
            Err(ArborError::ShapeMismatch { .. })
        ));

        // from_block_with_mappers rejects feature count and FeatureKind mismatches.
        assert!(matches!(
            QuantizedDataset::from_block_with_mappers(
                full_view,
                &kinds[..2],
                &m_direct,
                &binning,
                &pool1
            ),
            Err(ArborError::ShapeMismatch { .. })
        ));
        let mut wrong_kinds = kinds;
        wrong_kinds[2] = FeatureKind::Numerical;
        assert!(matches!(
            QuantizedDataset::from_block_with_mappers(
                full_view,
                &wrong_kinds,
                &m_direct,
                &binning,
                &pool1
            ),
            Err(ArborError::InvalidData { .. })
        ));
        wrong_kinds[2] = FeatureKind::Categorical { cardinality: 32 };
        assert!(matches!(
            QuantizedDataset::from_block_with_mappers(
                full_view,
                &wrong_kinds,
                &m_direct,
                &binning,
                &pool1
            ),
            Err(ArborError::InvalidData { .. })
        ));
    }

    #[test]
    fn issue20_slice_rows_zero_ulp_across_u4_u8_u16_sparse_efb_nan_and_row_major_bin() {
        use crate::types::{GradHess, HistBin};

        #[cfg(miri)]
        const N_FULL: usize = 64;
        #[cfg(not(miri))]
        const N_FULL: usize = 512;

        // Schema designed to hit EVERY column & bundle storage variant:
        // col 0: Trivial (constant)
        // col 1: DenseU4 (<= 16 bins, with NaN)
        // col 2: DenseU8 (32 bins, with NaN)
        // col 3: DenseU16 (> 256 bins when not miri)
        // col 4: SparseU8 (unbundled or bundled)
        // col 5..13: 8 mutually-exclusive sparse features -> EFB bundle!
        // col 13: SparseU16 (> 256 bins, >70% zeros)
        let n_cols = 14usize;
        let mut data = vec![0.0_f64; N_FULL * n_cols];
        for r in 0..N_FULL {
            data[r * n_cols] = 7.0; // Trivial
            data[r * n_cols + 1] = if r % 13 == 0 {
                f64::NAN
            } else {
                (r % 8) as f64
            }; // DenseU4 (9 bins <= 16)
            data[r * n_cols + 2] = if r % 17 == 0 {
                f64::NAN
            } else {
                (r % 30) as f64 - 15.0
            }; // DenseU8 (31 bins)
            data[r * n_cols + 3] = (r as f64) * 1.25 - 100.0; // DenseU16 (up to 512 distinct)
            data[r * n_cols + 4] = if r % 5 == 0 {
                ((r % 19) + 1) as f64
            } else {
                0.0
            }; // SparseU8
            // Disjoint one-hot/multi-hot block (cols 5..13) -> lossless EFB bundle
            let active = 5 + (r % 8);
            if r % 9 != 0 {
                data[r * n_cols + active] = ((r % 5) + 1) as f64;
            }
            // SparseU16: 80% zeros, >256 distinct non-zeros when N_FULL == 512
            if r % 5 == 0 {
                data[r * n_cols + 13] = (r as f64) + 1.0;
            }
        }

        let kinds = vec![FeatureKind::Numerical; n_cols];
        let binning = BinningConfig {
            max_bin: 400,
            min_data_in_bin: 1,
            subsample_for_bin: N_FULL,
            enable_efb: true,
            max_efb_conflict_rate: 0.0,
            sparse_threshold: 0.7,
        };
        let det = DeterminismConfig::new()
            .with_seed(99)
            .with_deterministic(true);
        let pool = ThreadPool::new(2).unwrap();

        let full_view = RowBlockView::from(RowMajorView::try_new(&data, N_FULL, n_cols).unwrap());
        let (full_ds, mappers) =
            QuantizedDataset::from_block(full_view, &kinds, &binning, &det, &pool).unwrap();

        assert!(full_ds.column(0).unwrap().is_trivial());
        assert!(full_ds.column(1).unwrap().is_dense_u4());
        assert!(full_ds.column(2).unwrap().is_dense_u8());
        #[cfg(not(miri))]
        assert!(full_ds.column(3).unwrap().is_dense_u16());
        assert!(full_ds.num_bundles() >= 1);

        // Test 3 distinct slice regimes:
        // 1. Odd-length small strictly ascending subset (tests DenseU4 odd-tail + binary-search sparse path)
        // 2. Even-length large strictly ascending subset (tests two-pointer merge sparse path)
        // 3. Unsorted subset with duplicates (tests general binary-search sparse path)
        let small_odd: Vec<u32> = vec![0, 3, 7, 13, 19, 27, 31];
        let large_even: Vec<u32> = (0..N_FULL as u32).filter(|&r| r % 2 == 0).collect();
        let unsorted_dup: Vec<u32> = vec![15, 2, 15, 0, 29, 7, 2];

        for rows in [&small_odd, &large_even, &unsorted_dup] {
            let sliced = full_ds.slice_rows(rows).unwrap();
            assert_eq!(sliced.n_rows(), rows.len());
            assert_eq!(sliced.n_features(), n_cols);
            assert_eq!(sliced.num_bundles(), full_ds.num_bundles());
            assert_eq!(sliced.execution_groups(), full_ds.execution_groups());

            // Materialize the exact raw subset block and quantize directly with the same mappers!
            let mut sub_raw = Vec::with_capacity(rows.len() * n_cols);
            for &r in rows {
                let start = (r as usize) * n_cols;
                sub_raw.extend_from_slice(&data[start..start + n_cols]);
            }
            let sub_view =
                RowBlockView::from(RowMajorView::try_new(&sub_raw, rows.len(), n_cols).unwrap());
            let direct_sub = QuantizedDataset::from_block_with_mappers(
                sub_view, &kinds, &mappers, &binning, &pool,
            )
            .unwrap();

            // Exact bin_at 0-ULP parity across every cell!
            for (i, &orig_r) in rows.iter().enumerate() {
                for f in 0..n_cols {
                    let b_sliced = sliced.bin_at(i, f).unwrap();
                    let b_full = full_ds.bin_at(orig_r as usize, f).unwrap();
                    let b_direct = direct_sub.bin_at(i, f).unwrap();
                    assert_eq!(b_sliced, b_full, "slice vs full mismatch at ({i}, {f})");
                    assert_eq!(b_sliced, b_direct, "slice vs direct mismatch at ({i}, {f})");
                }
            }

            // Exact 0-ULP RowMajorMultiValBin histogram parity!
            let layout_s = sliced.build_leaf_hist_layout().unwrap();
            let layout_d = direct_sub.build_leaf_hist_layout().unwrap();
            let rmb_s = sliced
                .build_row_major_bin(&layout_s, binning.sparse_threshold, &pool)
                .unwrap();
            let rmb_d = direct_sub
                .build_row_major_bin(&layout_d, binning.sparse_threshold, &pool)
                .unwrap();

            let grads: Vec<GradHess> = (0..rows.len())
                .map(|i| GradHess::new((i as f32) * 0.25 - 2.0, 1.0 + (i % 4) as f32 * 0.5))
                .collect();
            let mut total = HistBin::zero();
            for &gh in &grads {
                total.accumulate(gh);
            }
            let mut hs = vec![HistBin::zero(); layout_s.total_padded_bins()];
            let mut cs = vec![0u32; layout_s.total_padded_bins()];
            let mut hd = vec![HistBin::zero(); layout_d.total_padded_bins()];
            let mut cd = vec![0u32; layout_d.total_padded_bins()];
            rmb_s
                .build_block_contiguous(0..rows.len(), &grads, total, None, None, &mut hs, &mut cs)
                .unwrap();
            rmb_d
                .build_block_contiguous(0..rows.len(), &grads, total, None, None, &mut hd, &mut cd)
                .unwrap();

            for f in 0..n_cols {
                let fms = layout_s.feature_meta(f).unwrap();
                let fmd = layout_d.feature_meta(f).unwrap();
                assert_eq!(fms.is_trivial, fmd.is_trivial);
                assert_eq!(fms.num_bins, fmd.num_bins);
                if fms.is_trivial {
                    continue;
                }
                for b in 0..usize::from(fms.num_bins) {
                    assert_eq!(cs[fms.slot_offset + b], cd[fmd.slot_offset + b]);
                    assert_eq!(
                        hs[fms.slot_offset + b].sum_grad.to_bits(),
                        hd[fmd.slot_offset + b].sum_grad.to_bits()
                    );
                    assert_eq!(
                        hs[fms.slot_offset + b].sum_hess.to_bits(),
                        hd[fmd.slot_offset + b].sum_hess.to_bits()
                    );
                }
            }
        }

        // Fail-closed on empty rows and OOB row indices.
        assert!(matches!(
            full_ds.slice_rows(&[]),
            Err(ArborError::InvalidData { .. })
        ));
        assert!(matches!(
            full_ds.slice_rows(&[0, N_FULL as u32]),
            Err(ArborError::InvalidData { .. })
        ));
        assert!(matches!(
            full_ds.slice_rows(&[u32::MAX]),
            Err(ArborError::InvalidData { .. })
        ));
    }

    #[test]
    fn decode_feature_rows_into_and_dense_views_miri_unit() {
        let n = 19usize;
        let mut raw8 = crate::arena::AlignedVec::<u8, 64>::try_zeroed(n).unwrap();
        let mut raw16 = crate::arena::AlignedVec::<u16, 64>::try_zeroed(n).unwrap();
        for i in 0..n {
            raw8.as_mut_slice()[i] = (i % 7) as u8;
            raw16.as_mut_slice()[i] = (i * 19 % 300) as u16;
        }
        let col_triv = FeatureColumn::try_new_trivial(n).unwrap();
        let col_u8 = FeatureColumn::try_new_dense_u8(raw8, 7).unwrap();
        let col_u16 = FeatureColumn::try_new_dense_u16(raw16, 300).unwrap();
        assert!(col_triv.as_dense_u8().is_none());
        assert_eq!(col_u8.as_dense_u8().unwrap().len(), n);
        assert!(col_u8.as_dense_u16().is_none());
        assert_eq!(col_u16.as_dense_u16().unwrap().len(), n);
        assert!(col_u16.as_dense_u8().is_none());

        let meta_t = FeatureColumnMeta {
            kind: FeatureKind::Numerical,
            num_bins: 1,
            default_bin: 0,
            most_freq_bin: 0,
            missing_bin: None,
            has_missing: false,
            is_trivial: true,
            sparse_rate: 1.0,
        };
        let meta_8 = FeatureColumnMeta {
            num_bins: 7,
            is_trivial: false,
            sparse_rate: 0.0,
            ..meta_t
        };
        let meta_16 = FeatureColumnMeta {
            num_bins: 300,
            is_trivial: false,
            sparse_rate: 0.0,
            ..meta_t
        };
        let ds = QuantizedDataset::try_new(
            n,
            vec![col_triv, col_u8, col_u16],
            vec![meta_t, meta_8, meta_16],
        )
        .unwrap();

        let rows = [18u32, 0, 5, 5, 11];
        let mut out = [0xBEEFu16; 5];
        ds.decode_feature_rows_into(1, &rows, &mut out).unwrap();
        for (i, &r) in rows.iter().enumerate() {
            assert_eq!(out[i], (r as usize % 7) as u16);
        }
        ds.decode_feature_rows_into(2, &rows, &mut out).unwrap();
        for (i, &r) in rows.iter().enumerate() {
            assert_eq!(out[i], (r as usize * 19 % 300) as u16);
        }
        let mut sentinel = [0xCAFEu16; 2];
        assert!(matches!(
            ds.decode_feature_rows_into(1, &[0, n as u32], &mut sentinel),
            Err(ArborError::InvalidData { .. })
        ));
        assert_eq!(sentinel, [0xCAFEu16; 2]);
    }
}
