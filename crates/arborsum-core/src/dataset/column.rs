//! Polymorphic 64-byte aligned quantized feature columns and streaming chunk writers.
//!
//! Stage 1A provides four zero-overhead column layouts:
//! - [`FeatureColumn::Trivial`]: 0-byte backing storage for 1-bin constant or all-`NaN` columns.
//! - [`FeatureColumn::DenseU8`]: 1-byte-per-row 64-byte aligned direct canonical bin indices
//!   (no `most_freq_bin -> 0` shift remapping tax).
//! - [`FeatureColumn::SparseU8`] / [`FeatureColumn::SparseU16`]: parallel 64-byte aligned
//!   `(row_indices, bins)` omitting `most_freq_bin` with strictly ascending `u32` row indices
//!   and zero dummy `(255, 0)` gap pollution.

#![deny(unsafe_code)]

use crate::arena::AlignedVec;
use crate::error::{ArborError, Result};
use crate::partition::PartitionColumn;
use crate::types::FeatureKind;

/// Maximum number of bins representable in `u8` (`0..=255`).
const MAX_U8_BINS: u16 = 256;

fn validate_num_rows(context: &'static str, num_rows: usize) -> Result<u32> {
    if num_rows == 0 {
        return Err(ArborError::InvalidData {
            context,
            reason: "num_rows must be >= 1, got 0".to_string(),
        });
    }
    u32::try_from(num_rows).map_err(|_| ArborError::InvalidData {
        context,
        reason: format!("num_rows ({num_rows}) exceeds u32::MAX"),
    })
}

fn validate_u8_num_bins(context: &'static str, num_bins: u16) -> Result<()> {
    if num_bins == 0 || num_bins > MAX_U8_BINS {
        return Err(ArborError::InvalidData {
            context,
            reason: format!(
                "num_bins for 8-bit storage must be in 1..={MAX_U8_BINS}, got {num_bins}"
            ),
        });
    }
    Ok(())
}

fn validate_u16_num_bins(context: &'static str, num_bins: u16) -> Result<()> {
    if num_bins == 0 {
        return Err(ArborError::InvalidData {
            context,
            reason: "num_bins must be >= 1, got 0".to_string(),
        });
    }
    Ok(())
}

trait SparseBinElem: Copy + PartialEq + core::fmt::Display {
    fn to_u16(self) -> u16;
    fn from_validated_u16(bin: u16) -> Self;
}

impl SparseBinElem for u8 {
    #[inline]
    fn to_u16(self) -> u16 {
        u16::from(self)
    }

    #[inline]
    fn from_validated_u16(bin: u16) -> Self {
        bin as u8
    }
}

impl SparseBinElem for u16 {
    #[inline]
    fn to_u16(self) -> u16 {
        self
    }

    #[inline]
    fn from_validated_u16(bin: u16) -> Self {
        bin
    }
}

fn validate_sparse_entries<B: SparseBinElem>(
    context: &'static str,
    num_rows_u32: u32,
    num_bins: u16,
    row_indices: &[u32],
    bins: &[B],
    most_freq_bin: B,
) -> Result<()> {
    if most_freq_bin.to_u16() >= num_bins {
        return Err(ArborError::InvalidData {
            context,
            reason: format!(
                "most_freq_bin ({most_freq_bin}) out of bounds for num_bins={num_bins}"
            ),
        });
    }
    if row_indices.len() != bins.len() {
        return Err(ArborError::ShapeMismatch {
            context,
            expected: row_indices.len(),
            actual: bins.len(),
        });
    }
    let mut prev_row: Option<u32> = None;
    for (idx, (&row, &bin)) in row_indices.iter().zip(bins.iter()).enumerate() {
        if row >= num_rows_u32 {
            return Err(ArborError::InvalidData {
                context,
                reason: format!(
                    "row index {row} at entry {idx} out of bounds for num_rows={num_rows_u32}"
                ),
            });
        }
        if let Some(prev) = prev_row
            && row <= prev
        {
            return Err(ArborError::InvalidData {
                context,
                reason: format!(
                    "row_indices are not strictly ascending at entry {idx}: {prev} followed by {row}"
                ),
            });
        }
        if bin.to_u16() >= num_bins {
            return Err(ArborError::InvalidData {
                context,
                reason: format!(
                    "bin value {bin} at entry {idx} (row {row}) out of bounds for num_bins={num_bins}"
                ),
            });
        }
        if bin == most_freq_bin {
            return Err(ArborError::InvalidData {
                context,
                reason: format!(
                    "sparse entry {idx} (row {row}) stores omitted most_freq_bin ({most_freq_bin})"
                ),
            });
        }
        prev_row = Some(row);
    }
    Ok(())
}

#[inline]
fn sparse_bin_at<B: SparseBinElem>(
    context: &'static str,
    num_rows: usize,
    row_indices: &[u32],
    bins: &[B],
    most_freq_bin: B,
    row: usize,
) -> Result<u16> {
    if row >= num_rows {
        return Err(ArborError::InvalidData {
            context,
            reason: format!("row index {row} out of bounds for num_rows={num_rows}"),
        });
    }
    let target = u32::try_from(row).map_err(|_| ArborError::InvalidData {
        context,
        reason: format!("row index {row} exceeds u32::MAX"),
    })?;
    match row_indices.binary_search(&target) {
        Ok(idx) => bins
            .get(idx)
            .copied()
            .map(SparseBinElem::to_u16)
            .ok_or_else(|| ArborError::InvalidData {
                context,
                reason: format!(
                    "corrupted sparse column: row_indices index {idx} out of bounds for bins len {}",
                    bins.len()
                ),
            }),
        Err(_) => Ok(most_freq_bin.to_u16()),
    }
}

fn write_sparse_dense_slice<B: SparseBinElem>(
    context: &'static str,
    row_offset: usize,
    src_bins: &[u16],
    row_indices: &mut AlignedVec<u32, 64>,
    dst_bins: &mut AlignedVec<B, 64>,
    most_freq_bin: B,
) -> Result<()> {
    let mfb = most_freq_bin.to_u16();
    let mut add_count = 0usize;
    let last_row = row_indices.last().copied();
    for (i, &bin) in src_bins.iter().enumerate() {
        if bin != mfb {
            let row = (row_offset + i) as u32;
            if let Some(prev) = last_row
                && row <= prev
            {
                return Err(ArborError::InvalidData {
                    context,
                    reason: format!(
                        "sparse chunks must be written in strictly ascending row order: {prev} followed by {row}"
                    ),
                });
            }
            add_count += 1;
        }
    }
    if add_count == 0 {
        return Ok(());
    }
    row_indices.try_reserve(add_count)?;
    dst_bins.try_reserve(add_count)?;
    for (i, &bin) in src_bins.iter().enumerate() {
        if bin != mfb {
            row_indices.try_push((row_offset + i) as u32)?;
            dst_bins.try_push(B::from_validated_u16(bin))?;
        }
    }
    Ok(())
}

fn push_sparse_entry<B: SparseBinElem>(
    context: &'static str,
    row: u32,
    bin: u16,
    row_indices: &mut AlignedVec<u32, 64>,
    dst_bins: &mut AlignedVec<B, 64>,
    most_freq_bin: B,
) -> Result<()> {
    if bin == most_freq_bin.to_u16() {
        return Ok(());
    }
    if let Some(&prev) = row_indices.last()
        && row <= prev
    {
        return Err(ArborError::InvalidData {
            context,
            reason: format!("row indices must be strictly ascending: {prev} followed by {row}"),
        });
    }
    row_indices.try_reserve(1)?;
    dst_bins.try_reserve(1)?;
    row_indices.try_push(row)?;
    dst_bins.try_push(B::from_validated_u16(bin))?;
    Ok(())
}

fn extend_sparse_entries<B: SparseBinElem>(
    context: &'static str,
    pairs: &[(u32, u16)],
    row_indices: &mut AlignedVec<u32, 64>,
    dst_bins: &mut AlignedVec<B, 64>,
    most_freq_bin: B,
) -> Result<()> {
    let mfb = most_freq_bin.to_u16();
    let mut prev_row = row_indices.last().copied();
    let mut add_count = 0usize;
    for &(row, bin) in pairs {
        if bin == mfb {
            continue;
        }
        if let Some(prev) = prev_row
            && row <= prev
        {
            return Err(ArborError::InvalidData {
                context,
                reason: format!("row indices must be strictly ascending: {prev} followed by {row}"),
            });
        }
        prev_row = Some(row);
        add_count += 1;
    }
    if add_count == 0 {
        return Ok(());
    }
    row_indices.try_reserve(add_count)?;
    dst_bins.try_reserve(add_count)?;
    for &(row, bin) in pairs {
        if bin != mfb {
            row_indices.try_push(row)?;
            dst_bins.try_push(B::from_validated_u16(bin))?;
        }
    }
    Ok(())
}

/// Per-feature quantization metadata stored alongside [`FeatureColumn`].
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct FeatureColumnMeta {
    /// Logical domain (`Numerical` or `Categorical { cardinality }`).
    pub kind: FeatureKind,
    /// Total number of discrete bins (`1..=65535`; `1` iff `is_trivial`).
    pub num_bins: u16,
    /// Bin index corresponding to numeric `0.0`.
    pub default_bin: u16,
    /// Most frequent bin index (omitted in `SparseU8` / `SparseU16`).
    pub most_freq_bin: u16,
    /// Dedicated missing bin (`Some(num_bins - 1)` when `has_missing`, else `None`).
    pub missing_bin: Option<u16>,
    /// Whether any missing (`NaN` / folded categorical) bin is allocated.
    pub has_missing: bool,
    /// True when the feature carries `<= 1` effective bin and cannot be split.
    pub is_trivial: bool,
    /// Fraction of training rows occupying `most_freq_bin` (`[0.0, 1.0]`).
    pub sparse_rate: f64,
}

impl FeatureColumnMeta {
    /// Returns the number of non-missing domain bins (`num_bins - usize::from(has_missing)`).
    #[inline]
    pub const fn num_non_missing_bins(&self) -> u16 {
        self.num_bins
            .saturating_sub(if self.has_missing { 1 } else { 0 })
    }

    /// Validates all metadata consistency invariants.
    pub fn validate(&self) -> Result<()> {
        const CTX: &str = "FeatureColumnMeta::validate";
        if let FeatureKind::Categorical { cardinality: 0 } = self.kind {
            return Err(ArborError::InvalidData {
                context: CTX,
                reason: "categorical feature cardinality must be >= 1, got 0".to_string(),
            });
        }
        if self.num_bins == 0 {
            return Err(ArborError::InvalidData {
                context: CTX,
                reason: "num_bins must be >= 1, got 0".to_string(),
            });
        }
        if self.is_trivial != (self.num_bins == 1) {
            return Err(ArborError::InvalidData {
                context: CTX,
                reason: format!(
                    "is_trivial ({}) must equal (num_bins == 1) for num_bins={}",
                    self.is_trivial, self.num_bins
                ),
            });
        }
        if self.default_bin >= self.num_bins {
            return Err(ArborError::InvalidData {
                context: CTX,
                reason: format!(
                    "default_bin ({}) out of bounds for num_bins={}",
                    self.default_bin, self.num_bins
                ),
            });
        }
        if self.most_freq_bin >= self.num_bins {
            return Err(ArborError::InvalidData {
                context: CTX,
                reason: format!(
                    "most_freq_bin ({}) out of bounds for num_bins={}",
                    self.most_freq_bin, self.num_bins
                ),
            });
        }
        if self.has_missing {
            let expected = Some(self.num_bins - 1);
            if self.missing_bin != expected {
                return Err(ArborError::InvalidData {
                    context: CTX,
                    reason: format!(
                        "has_missing is true, expected missing_bin={expected:?}, got {:?}",
                        self.missing_bin
                    ),
                });
            }
        } else if self.missing_bin.is_some() {
            return Err(ArborError::InvalidData {
                context: CTX,
                reason: format!(
                    "has_missing is false, expected missing_bin=None, got {:?}",
                    self.missing_bin
                ),
            });
        }
        if !self.sparse_rate.is_finite() || !(0.0..=1.0).contains(&self.sparse_rate) {
            return Err(ArborError::InvalidData {
                context: CTX,
                reason: format!(
                    "sparse_rate must be finite and in [0.0, 1.0], got {}",
                    self.sparse_rate
                ),
            });
        }
        Ok(())
    }
}

/// Column-major 64-byte aligned quantized storage (Stage 1A).
///
/// # M4 (Stage 1B) Extension Plan
/// M4 extends this enum cleanly with `DenseU4` (`<= 16` bins, packed nibbles),
/// `DenseU16` (`> 256` dense bins), and EFB `BundledU8` / `BundledU16` offset-encoded
/// groups without changing M2/M3 [`crate::dataset::QuantizedDataset`] callers.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum FeatureColumn {
    /// Degenerate 1-bin column (constant / all-`NaN`) consuming 0 backing bytes.
    Trivial {
        /// Logical number of rows.
        num_rows: usize,
    },
    /// Dense 1-byte-per-row storage for `num_bins <= 256` (`64`-byte aligned).
    DenseU8 {
        /// Direct canonical bin indices `0..num_bins` of length `num_rows`.
        bins: AlignedVec<u8, 64>,
    },
    /// Sparse 8-bit storage (`num_bins <= 256`), omitting `most_freq_bin`.
    SparseU8 {
        /// Logical number of rows.
        num_rows: usize,
        /// Strictly ascending row indices `0..num_rows` where `bin != most_freq_bin`.
        row_indices: AlignedVec<u32, 64>,
        /// Canonical bin values aligned 1:1 with `row_indices` (none equal to `most_freq_bin`).
        bins: AlignedVec<u8, 64>,
        /// Implicit bin value for all omitted rows.
        most_freq_bin: u8,
    },
    /// Sparse 16-bit storage (`num_bins <= 65535`), omitting `most_freq_bin`
    /// (also serves `num_bins > 256` columns in Stage 1A prior to M4 `DenseU16`).
    SparseU16 {
        /// Logical number of rows.
        num_rows: usize,
        /// Strictly ascending row indices `0..num_rows` where `bin != most_freq_bin`.
        row_indices: AlignedVec<u32, 64>,
        /// Canonical bin values aligned 1:1 with `row_indices` (none equal to `most_freq_bin`).
        bins: AlignedVec<u16, 64>,
        /// Implicit bin value for all omitted rows.
        most_freq_bin: u16,
    },
}

impl FeatureColumn {
    /// Constructs a validated 0-byte [`Self::Trivial`] column.
    pub fn try_new_trivial(num_rows: usize) -> Result<Self> {
        let _ = validate_num_rows("FeatureColumn::try_new_trivial", num_rows)?;
        Ok(Self::Trivial { num_rows })
    }

    /// Constructs a validated 64-byte aligned [`Self::DenseU8`] column.
    pub fn try_new_dense_u8(bins: AlignedVec<u8, 64>, num_bins: u16) -> Result<Self> {
        const CTX: &str = "FeatureColumn::try_new_dense_u8";
        let _ = validate_num_rows(CTX, bins.len())?;
        validate_u8_num_bins(CTX, num_bins)?;
        if num_bins < MAX_U8_BINS {
            for (row, &bin) in bins.iter().enumerate() {
                if u16::from(bin) >= num_bins {
                    return Err(ArborError::InvalidData {
                        context: CTX,
                        reason: format!(
                            "bin value {bin} at row {row} out of bounds for num_bins={num_bins}"
                        ),
                    });
                }
            }
        }
        Ok(Self::DenseU8 { bins })
    }

    /// Constructs a validated 64-byte aligned [`Self::SparseU8`] column.
    pub fn try_new_sparse_u8(
        num_rows: usize,
        num_bins: u16,
        row_indices: AlignedVec<u32, 64>,
        bins: AlignedVec<u8, 64>,
        most_freq_bin: u8,
    ) -> Result<Self> {
        const CTX: &str = "FeatureColumn::try_new_sparse_u8";
        let num_rows_u32 = validate_num_rows(CTX, num_rows)?;
        validate_u8_num_bins(CTX, num_bins)?;
        validate_sparse_entries(
            CTX,
            num_rows_u32,
            num_bins,
            row_indices.as_slice(),
            bins.as_slice(),
            most_freq_bin,
        )?;
        Ok(Self::SparseU8 {
            num_rows,
            row_indices,
            bins,
            most_freq_bin,
        })
    }

    /// Constructs a validated 64-byte aligned [`Self::SparseU16`] column.
    pub fn try_new_sparse_u16(
        num_rows: usize,
        num_bins: u16,
        row_indices: AlignedVec<u32, 64>,
        bins: AlignedVec<u16, 64>,
        most_freq_bin: u16,
    ) -> Result<Self> {
        const CTX: &str = "FeatureColumn::try_new_sparse_u16";
        let num_rows_u32 = validate_num_rows(CTX, num_rows)?;
        validate_u16_num_bins(CTX, num_bins)?;
        validate_sparse_entries(
            CTX,
            num_rows_u32,
            num_bins,
            row_indices.as_slice(),
            bins.as_slice(),
            most_freq_bin,
        )?;
        Ok(Self::SparseU16 {
            num_rows,
            row_indices,
            bins,
            most_freq_bin,
        })
    }

    /// Returns the logical number of rows in this column.
    #[inline]
    pub fn num_rows(&self) -> usize {
        match self {
            Self::Trivial { num_rows }
            | Self::SparseU8 { num_rows, .. }
            | Self::SparseU16 { num_rows, .. } => *num_rows,
            Self::DenseU8 { bins } => bins.len(),
        }
    }

    /// Returns the number of explicitly stored bin entries (`0` for [`Self::Trivial`],
    /// `num_rows` for [`Self::DenseU8`], and stored non-`most_freq_bin` count for sparse).
    #[inline]
    pub fn nnz(&self) -> usize {
        match self {
            Self::Trivial { .. } => 0,
            Self::DenseU8 { bins } | Self::SparseU8 { bins, .. } => bins.len(),
            Self::SparseU16 { bins, .. } => bins.len(),
        }
    }

    /// Returns `true` for [`Self::SparseU8`] and [`Self::SparseU16`].
    #[inline]
    pub const fn is_sparse(&self) -> bool {
        matches!(self, Self::SparseU8 { .. } | Self::SparseU16 { .. })
    }

    /// Returns `true` for [`Self::Trivial`].
    #[inline]
    pub const fn is_trivial(&self) -> bool {
        matches!(self, Self::Trivial { .. })
    }

    /// Returns the canonical bin index at `row` (`O(1)` for trivial/dense, `O(log nnz)` for sparse).
    ///
    /// Returns [`ArborError::InvalidData`] if `row >= self.num_rows()`.
    #[inline]
    pub fn bin_at(&self, row: usize) -> Result<u16> {
        const CTX: &str = "FeatureColumn::bin_at";
        match self {
            Self::Trivial { num_rows } => {
                if row >= *num_rows {
                    return Err(ArborError::InvalidData {
                        context: CTX,
                        reason: format!("row index {row} out of bounds for num_rows={num_rows}"),
                    });
                }
                Ok(0)
            }
            Self::DenseU8 { bins } => {
                bins.get(row)
                    .copied()
                    .map(u16::from)
                    .ok_or_else(|| ArborError::InvalidData {
                        context: CTX,
                        reason: format!(
                            "row index {row} out of bounds for num_rows={}",
                            bins.len()
                        ),
                    })
            }
            Self::SparseU8 {
                num_rows,
                row_indices,
                bins,
                most_freq_bin,
            } => sparse_bin_at(
                CTX,
                *num_rows,
                row_indices.as_slice(),
                bins.as_slice(),
                *most_freq_bin,
                row,
            ),
            Self::SparseU16 {
                num_rows,
                row_indices,
                bins,
                most_freq_bin,
            } => sparse_bin_at(
                CTX,
                *num_rows,
                row_indices.as_slice(),
                bins.as_slice(),
                *most_freq_bin,
                row,
            ),
        }
    }

    /// Returns exact allocated heap payload bytes (`capacity * size_of::<T>()`) across backing
    /// [`AlignedVec`] buffers (`0` for [`Self::Trivial`]).
    #[inline]
    pub fn memory_bytes(&self) -> usize {
        match self {
            Self::Trivial { .. } => 0,
            Self::DenseU8 { bins } => bins.capacity() * core::mem::size_of::<u8>(),
            Self::SparseU8 {
                row_indices, bins, ..
            } => {
                row_indices.capacity() * core::mem::size_of::<u32>()
                    + bins.capacity() * core::mem::size_of::<u8>()
            }
            Self::SparseU16 {
                row_indices, bins, ..
            } => {
                row_indices.capacity() * core::mem::size_of::<u32>()
                    + bins.capacity() * core::mem::size_of::<u16>()
            }
        }
    }

    /// Returns exact active element payload bytes (`len * size_of::<T>()`) across backing
    /// [`AlignedVec`] buffers (`0` for [`Self::Trivial`]).
    #[inline]
    pub fn payload_bytes(&self) -> usize {
        match self {
            Self::Trivial { .. } => 0,
            Self::DenseU8 { bins } => bins.len() * core::mem::size_of::<u8>(),
            Self::SparseU8 {
                row_indices, bins, ..
            } => {
                row_indices.len() * core::mem::size_of::<u32>()
                    + bins.len() * core::mem::size_of::<u8>()
            }
            Self::SparseU16 {
                row_indices, bins, ..
            } => {
                row_indices.len() * core::mem::size_of::<u32>()
                    + bins.len() * core::mem::size_of::<u16>()
            }
        }
    }

    /// Borrows this column as a zero-copy [`PartitionColumn`] using the storage layout's maximum
    /// bin capacity (`1` for [`Self::Trivial`], `256` for [`Self::DenseU8`]/[`Self::SparseU8`],
    /// and `u16::MAX` for [`Self::SparseU16`]).
    ///
    /// To enforce exact per-feature `num_bins` validation against [`FeatureColumnMeta::num_bins`],
    /// use [`Self::as_partition_column_with_bins`] or
    /// [`crate::dataset::QuantizedDataset::partition_column`].
    #[inline]
    pub fn as_partition_column(&self) -> PartitionColumn<'_> {
        match self {
            Self::Trivial { num_rows } => PartitionColumn::Trivial {
                num_rows: *num_rows,
            },
            Self::DenseU8 { bins } => PartitionColumn::DenseU8 {
                bins: bins.as_slice(),
                num_bins: MAX_U8_BINS,
            },
            Self::SparseU8 {
                num_rows,
                row_indices,
                bins,
                most_freq_bin,
            } => PartitionColumn::SparseU8 {
                num_rows: *num_rows,
                num_bins: MAX_U8_BINS,
                row_indices: row_indices.as_slice(),
                bins: bins.as_slice(),
                most_freq_bin: *most_freq_bin,
            },
            Self::SparseU16 {
                num_rows,
                row_indices,
                bins,
                most_freq_bin,
            } => PartitionColumn::SparseU16 {
                num_rows: *num_rows,
                num_bins: u16::MAX,
                row_indices: row_indices.as_slice(),
                bins: bins.as_slice(),
                most_freq_bin: *most_freq_bin,
            },
        }
    }

    /// Borrows this column as a zero-copy [`PartitionColumn`] carrying an explicit validated
    /// `num_bins` upper bound (e.g., from [`FeatureColumnMeta::num_bins`]).
    pub fn as_partition_column_with_bins(&self, num_bins: u16) -> Result<PartitionColumn<'_>> {
        const CTX: &str = "FeatureColumn::as_partition_column_with_bins";
        match self {
            Self::Trivial { num_rows } => {
                if num_bins != 1 {
                    return Err(ArborError::InvalidData {
                        context: CTX,
                        reason: format!("Trivial column requires num_bins == 1, got {num_bins}"),
                    });
                }
                Ok(PartitionColumn::Trivial {
                    num_rows: *num_rows,
                })
            }
            Self::DenseU8 { bins } => {
                validate_u8_num_bins(CTX, num_bins)?;
                Ok(PartitionColumn::DenseU8 {
                    bins: bins.as_slice(),
                    num_bins,
                })
            }
            Self::SparseU8 {
                num_rows,
                row_indices,
                bins,
                most_freq_bin,
            } => {
                validate_u8_num_bins(CTX, num_bins)?;
                if u16::from(*most_freq_bin) >= num_bins {
                    return Err(ArborError::InvalidData {
                        context: CTX,
                        reason: format!(
                            "SparseU8 most_freq_bin ({most_freq_bin}) out of bounds for num_bins={num_bins}"
                        ),
                    });
                }
                Ok(PartitionColumn::SparseU8 {
                    num_rows: *num_rows,
                    num_bins,
                    row_indices: row_indices.as_slice(),
                    bins: bins.as_slice(),
                    most_freq_bin: *most_freq_bin,
                })
            }
            Self::SparseU16 {
                num_rows,
                row_indices,
                bins,
                most_freq_bin,
            } => {
                validate_u16_num_bins(CTX, num_bins)?;
                if *most_freq_bin >= num_bins {
                    return Err(ArborError::InvalidData {
                        context: CTX,
                        reason: format!(
                            "SparseU16 most_freq_bin ({most_freq_bin}) out of bounds for num_bins={num_bins}"
                        ),
                    });
                }
                Ok(PartitionColumn::SparseU16 {
                    num_rows: *num_rows,
                    num_bins,
                    row_indices: row_indices.as_slice(),
                    bins: bins.as_slice(),
                    most_freq_bin: *most_freq_bin,
                })
            }
        }
    }

    /// Validates this column's row count, variant compatibility, and internal storage invariants
    /// against `expected_rows` and `meta`.
    pub(crate) fn validate_against_meta(
        &self,
        expected_rows: usize,
        meta: &FeatureColumnMeta,
    ) -> Result<()> {
        const CTX: &str = "FeatureColumn::validate_against_meta";
        meta.validate()?;
        let expected_rows_u32 = validate_num_rows(CTX, expected_rows)?;
        let actual_rows = self.num_rows();
        if actual_rows != expected_rows {
            return Err(ArborError::ShapeMismatch {
                context: CTX,
                expected: expected_rows,
                actual: actual_rows,
            });
        }
        match self {
            Self::Trivial { .. } => {
                if !meta.is_trivial {
                    return Err(ArborError::InvalidData {
                        context: CTX,
                        reason: format!(
                            "Trivial column requires meta.is_trivial == true (num_bins == 1), got num_bins={}",
                            meta.num_bins
                        ),
                    });
                }
                Ok(())
            }
            Self::DenseU8 { bins } => {
                validate_u8_num_bins(CTX, meta.num_bins)?;
                if meta.num_bins < MAX_U8_BINS {
                    for (row, &bin) in bins.iter().enumerate() {
                        if u16::from(bin) >= meta.num_bins {
                            return Err(ArborError::InvalidData {
                                context: CTX,
                                reason: format!(
                                    "DenseU8 bin value {bin} at row {row} out of bounds for num_bins={}",
                                    meta.num_bins
                                ),
                            });
                        }
                    }
                }
                Ok(())
            }
            Self::SparseU8 {
                row_indices,
                bins,
                most_freq_bin,
                ..
            } => {
                validate_u8_num_bins(CTX, meta.num_bins)?;
                if u16::from(*most_freq_bin) != meta.most_freq_bin {
                    return Err(ArborError::InvalidData {
                        context: CTX,
                        reason: format!(
                            "SparseU8 most_freq_bin ({most_freq_bin}) does not match meta.most_freq_bin ({})",
                            meta.most_freq_bin
                        ),
                    });
                }
                validate_sparse_entries(
                    CTX,
                    expected_rows_u32,
                    meta.num_bins,
                    row_indices.as_slice(),
                    bins.as_slice(),
                    *most_freq_bin,
                )
            }
            Self::SparseU16 {
                row_indices,
                bins,
                most_freq_bin,
                ..
            } => {
                validate_u16_num_bins(CTX, meta.num_bins)?;
                if *most_freq_bin != meta.most_freq_bin {
                    return Err(ArborError::InvalidData {
                        context: CTX,
                        reason: format!(
                            "SparseU16 most_freq_bin ({most_freq_bin}) does not match meta.most_freq_bin ({})",
                            meta.most_freq_bin
                        ),
                    });
                }
                validate_sparse_entries(
                    CTX,
                    expected_rows_u32,
                    meta.num_bins,
                    row_indices.as_slice(),
                    bins.as_slice(),
                    *most_freq_bin,
                )
            }
        }
    }
}

#[derive(Debug)]
enum WriterStorage {
    Trivial,
    DenseU8 {
        bins: AlignedVec<u8, 64>,
    },
    SparseU8 {
        row_indices: AlignedVec<u32, 64>,
        bins: AlignedVec<u8, 64>,
        most_freq_bin: u8,
    },
    SparseU16 {
        row_indices: AlignedVec<u32, 64>,
        bins: AlignedVec<u16, 64>,
        most_freq_bin: u16,
    },
}

/// Streaming chunk builder that selects and populates the optimal 64-byte aligned
/// [`FeatureColumn`] layout (`Trivial`, `DenseU8`, `SparseU8`, or `SparseU16`) for a feature.
///
/// `ColumnChunkWriter` is `Send + Sync`, enabling disjoint per-column parallel quantization
/// without locks or `unsafe` code.
#[derive(Debug)]
pub struct ColumnChunkWriter {
    num_rows: usize,
    meta: FeatureColumnMeta,
    storage: WriterStorage,
}

impl ColumnChunkWriter {
    /// Initializes a chunk writer for `num_rows` rows using `meta` and `sparse_threshold`.
    ///
    /// Layout selection rules:
    /// 1. `meta.is_trivial` -> `Trivial` (0 backing bytes).
    /// 2. `meta.num_bins > 256` -> `SparseU16` (omitting `most_freq_bin`).
    /// 3. `meta.sparse_rate >= sparse_threshold` -> `SparseU8` (omitting `most_freq_bin`).
    /// 4. Otherwise -> `DenseU8` pre-allocated once to `AlignedVec::<u8, 64>::try_zeroed(num_rows)`
    ///    and pre-filled with `meta.most_freq_bin` when non-zero so unwritten rows match sparse
    ///    default semantics polymorphically.
    pub fn try_new_for_meta(
        num_rows: usize,
        meta: &FeatureColumnMeta,
        sparse_threshold: f64,
    ) -> Result<Self> {
        const CTX: &str = "ColumnChunkWriter::try_new_for_meta";
        let _ = validate_num_rows(CTX, num_rows)?;
        meta.validate()?;
        if !sparse_threshold.is_finite() || sparse_threshold <= 0.0 || sparse_threshold > 1.0 {
            return Err(ArborError::InvalidConfig {
                field: "sparse_threshold",
                reason: format!("must be finite and in (0.0, 1.0], got {sparse_threshold}"),
            });
        }

        let est_nnz =
            (((1.0 - meta.sparse_rate).clamp(0.0, 1.0)) * (num_rows as f64)).round() as usize;
        let est_nnz = est_nnz.min(num_rows);

        let storage = if meta.is_trivial {
            WriterStorage::Trivial
        } else if meta.num_bins > MAX_U8_BINS {
            WriterStorage::SparseU16 {
                row_indices: AlignedVec::try_with_capacity(est_nnz)?,
                bins: AlignedVec::try_with_capacity(est_nnz)?,
                most_freq_bin: meta.most_freq_bin,
            }
        } else if meta.sparse_rate >= sparse_threshold {
            WriterStorage::SparseU8 {
                row_indices: AlignedVec::try_with_capacity(est_nnz)?,
                bins: AlignedVec::try_with_capacity(est_nnz)?,
                most_freq_bin: meta.most_freq_bin as u8,
            }
        } else {
            let mut bins = AlignedVec::try_zeroed(num_rows)?;
            if meta.most_freq_bin != 0 {
                bins.as_mut_slice().fill(meta.most_freq_bin as u8);
            }
            WriterStorage::DenseU8 { bins }
        };

        Ok(Self {
            num_rows,
            meta: *meta,
            storage,
        })
    }

    /// Returns the total logical number of rows configured for this writer.
    #[inline]
    pub const fn num_rows(&self) -> usize {
        self.num_rows
    }

    /// Returns the feature metadata associated with this writer.
    #[inline]
    pub const fn meta(&self) -> &FeatureColumnMeta {
        &self.meta
    }

    /// Returns `true` if this writer builds a [`FeatureColumn::Trivial`] column.
    #[inline]
    pub const fn is_trivial(&self) -> bool {
        matches!(self.storage, WriterStorage::Trivial)
    }

    /// Returns `true` if this writer builds a [`FeatureColumn::DenseU8`] column.
    #[inline]
    pub const fn is_dense_u8(&self) -> bool {
        matches!(self.storage, WriterStorage::DenseU8 { .. })
    }

    /// Returns `true` if this writer builds a [`FeatureColumn::SparseU8`] or
    /// [`FeatureColumn::SparseU16`] column.
    #[inline]
    pub const fn is_sparse(&self) -> bool {
        matches!(
            self.storage,
            WriterStorage::SparseU8 { .. } | WriterStorage::SparseU16 { .. }
        )
    }

    /// Borrows a mutable slice over rows `[row_offset .. row_offset + len)` when backed by
    /// `DenseU8`, enabling zero-buffer in-place quantization or `fill(default_bin)` + scatter.
    ///
    /// Returns `Ok(None)` for `Trivial`, `SparseU8`, and `SparseU16` writers.
    pub fn dense_u8_slice_mut(
        &mut self,
        row_offset: usize,
        len: usize,
    ) -> Result<Option<&mut [u8]>> {
        const CTX: &str = "ColumnChunkWriter::dense_u8_slice_mut";
        let end = row_offset
            .checked_add(len)
            .ok_or_else(|| ArborError::InvalidData {
                context: CTX,
                reason: format!("row_offset ({row_offset}) + len ({len}) overflows usize"),
            })?;
        if end > self.num_rows {
            return Err(ArborError::InvalidData {
                context: CTX,
                reason: format!(
                    "row range {row_offset}..{end} out of bounds for num_rows={}",
                    self.num_rows
                ),
            });
        }
        match &mut self.storage {
            WriterStorage::DenseU8 { bins } => Ok(Some(&mut bins.as_mut_slice()[row_offset..end])),
            WriterStorage::Trivial
            | WriterStorage::SparseU8 { .. }
            | WriterStorage::SparseU16 { .. } => Ok(None),
        }
    }

    /// Writes a contiguous dense chunk of canonical bin indices starting at `row_offset`.
    ///
    /// For sparse writers, automatically filters out `most_freq_bin` and enforces strictly
    /// ascending row order across chunks (atomically rejecting invalid input before mutation).
    pub fn write_dense_slice(&mut self, row_offset: usize, bins: &[u16]) -> Result<()> {
        const CTX: &str = "ColumnChunkWriter::write_dense_slice";
        let end = row_offset
            .checked_add(bins.len())
            .ok_or_else(|| ArborError::InvalidData {
                context: CTX,
                reason: format!(
                    "row_offset ({row_offset}) + len ({}) overflows usize",
                    bins.len()
                ),
            })?;
        if end > self.num_rows {
            return Err(ArborError::InvalidData {
                context: CTX,
                reason: format!(
                    "row range {row_offset}..{end} out of bounds for num_rows={}",
                    self.num_rows
                ),
            });
        }

        let num_bins = self.meta.num_bins;
        for (i, &bin) in bins.iter().enumerate() {
            if bin >= num_bins {
                return Err(ArborError::InvalidData {
                    context: CTX,
                    reason: format!(
                        "bin value {bin} at row {} out of bounds for num_bins={num_bins}",
                        row_offset + i
                    ),
                });
            }
        }

        match &mut self.storage {
            WriterStorage::Trivial => Ok(()),
            WriterStorage::DenseU8 { bins: dst } => {
                let slice = &mut dst.as_mut_slice()[row_offset..end];
                for (slot, &bin) in slice.iter_mut().zip(bins.iter()) {
                    *slot = bin as u8;
                }
                Ok(())
            }
            WriterStorage::SparseU8 {
                row_indices,
                bins: dst_bins,
                most_freq_bin,
            } => write_sparse_dense_slice(
                CTX,
                row_offset,
                bins,
                row_indices,
                dst_bins,
                *most_freq_bin,
            ),
            WriterStorage::SparseU16 {
                row_indices,
                bins: dst_bins,
                most_freq_bin,
            } => write_sparse_dense_slice(
                CTX,
                row_offset,
                bins,
                row_indices,
                dst_bins,
                *most_freq_bin,
            ),
        }
    }

    /// Pushes a single `(row, bin)` entry into this writer.
    ///
    /// For sparse writers, entries with `bin == most_freq_bin` are skipped without polluting
    /// storage, and stored entries must arrive in strictly ascending `row` order.
    pub fn push_non_default(&mut self, row: u32, bin: u16) -> Result<()> {
        const CTX: &str = "ColumnChunkWriter::push_non_default";
        let row_usize = row as usize;
        if row_usize >= self.num_rows {
            return Err(ArborError::InvalidData {
                context: CTX,
                reason: format!(
                    "row index {row} out of bounds for num_rows={}",
                    self.num_rows
                ),
            });
        }
        if bin >= self.meta.num_bins {
            return Err(ArborError::InvalidData {
                context: CTX,
                reason: format!(
                    "bin value {bin} at row {row} out of bounds for num_bins={}",
                    self.meta.num_bins
                ),
            });
        }

        match &mut self.storage {
            WriterStorage::Trivial => Ok(()),
            WriterStorage::DenseU8 { bins } => {
                bins[row_usize] = bin as u8;
                Ok(())
            }
            WriterStorage::SparseU8 {
                row_indices,
                bins,
                most_freq_bin,
            } => push_sparse_entry(CTX, row, bin, row_indices, bins, *most_freq_bin),
            WriterStorage::SparseU16 {
                row_indices,
                bins,
                most_freq_bin,
            } => push_sparse_entry(CTX, row, bin, row_indices, bins, *most_freq_bin),
        }
    }

    /// Appends a batch of `(row, bin)` entries with upfront validation and a single reservation.
    ///
    /// Atomically rejects out-of-bounds rows, out-of-bounds bins, or non-ascending sparse rows
    /// before mutating internal buffers.
    pub fn extend_non_default(&mut self, pairs: &[(u32, u16)]) -> Result<()> {
        const CTX: &str = "ColumnChunkWriter::extend_non_default";
        let num_rows = self.num_rows;
        let num_bins = self.meta.num_bins;
        for &(row, bin) in pairs {
            if (row as usize) >= num_rows {
                return Err(ArborError::InvalidData {
                    context: CTX,
                    reason: format!("row index {row} out of bounds for num_rows={num_rows}"),
                });
            }
            if bin >= num_bins {
                return Err(ArborError::InvalidData {
                    context: CTX,
                    reason: format!(
                        "bin value {bin} at row {row} out of bounds for num_bins={num_bins}"
                    ),
                });
            }
        }

        match &mut self.storage {
            WriterStorage::Trivial => Ok(()),
            WriterStorage::DenseU8 { bins } => {
                for &(row, bin) in pairs {
                    bins[row as usize] = bin as u8;
                }
                Ok(())
            }
            WriterStorage::SparseU8 {
                row_indices,
                bins,
                most_freq_bin,
            } => extend_sparse_entries(CTX, pairs, row_indices, bins, *most_freq_bin),
            WriterStorage::SparseU16 {
                row_indices,
                bins,
                most_freq_bin,
            } => extend_sparse_entries(CTX, pairs, row_indices, bins, *most_freq_bin),
        }
    }

    /// Finalizes and validates the built [`FeatureColumn`].
    pub fn finish(self) -> Result<FeatureColumn> {
        match self.storage {
            WriterStorage::Trivial => FeatureColumn::try_new_trivial(self.num_rows),
            WriterStorage::DenseU8 { bins } => {
                FeatureColumn::try_new_dense_u8(bins, self.meta.num_bins)
            }
            WriterStorage::SparseU8 {
                row_indices,
                bins,
                most_freq_bin,
            } => {
                let (row_indices, bins) = compact_sparse_pair(row_indices, bins)?;
                Ok(FeatureColumn::SparseU8 {
                    num_rows: self.num_rows,
                    row_indices,
                    bins,
                    most_freq_bin,
                })
            }
            WriterStorage::SparseU16 {
                row_indices,
                bins,
                most_freq_bin,
            } => {
                let (row_indices, bins) = compact_sparse_pair(row_indices, bins)?;
                Ok(FeatureColumn::SparseU16 {
                    num_rows: self.num_rows,
                    row_indices,
                    bins,
                    most_freq_bin,
                })
            }
        }
    }
}

fn compact_sparse_pair<T: Clone>(
    row_indices: AlignedVec<u32, 64>,
    bins: AlignedVec<T, 64>,
) -> Result<(AlignedVec<u32, 64>, AlignedVec<T, 64>)> {
    if row_indices.is_empty() {
        return Ok((AlignedVec::new(), AlignedVec::new()));
    }
    let compact_rows = if row_indices.capacity() > row_indices.len().saturating_mul(2) {
        row_indices.try_clone()?
    } else {
        row_indices
    };
    let compact_bins = if bins.capacity() > bins.len().saturating_mul(2) {
        bins.try_clone()?
    } else {
        bins
    };
    Ok((compact_rows, compact_bins))
}

#[cfg(test)]
mod tests {
    use super::*;

    fn assert_send_sync<T: Send + Sync>() {}

    fn sample_dense_meta(num_bins: u16, has_missing: bool) -> FeatureColumnMeta {
        FeatureColumnMeta {
            kind: FeatureKind::Numerical,
            num_bins,
            default_bin: 0,
            most_freq_bin: 0,
            missing_bin: if has_missing {
                Some(num_bins - 1)
            } else {
                None
            },
            has_missing,
            is_trivial: num_bins == 1,
            sparse_rate: 0.2,
        }
    }

    #[test]
    fn column_types_are_send_and_sync() {
        assert_send_sync::<FeatureColumnMeta>();
        assert_send_sync::<FeatureColumn>();
        assert_send_sync::<ColumnChunkWriter>();
    }

    #[test]
    fn feature_column_meta_validation_checks_all_invariants() {
        let valid_num = sample_dense_meta(16, true);
        assert!(valid_num.validate().is_ok());
        assert_eq!(valid_num.num_non_missing_bins(), 15);

        let valid_trivial_missing = FeatureColumnMeta {
            kind: FeatureKind::Numerical,
            num_bins: 1,
            default_bin: 0,
            most_freq_bin: 0,
            missing_bin: Some(0),
            has_missing: true,
            is_trivial: true,
            sparse_rate: 1.0,
        };
        assert!(valid_trivial_missing.validate().is_ok());
        assert_eq!(valid_trivial_missing.num_non_missing_bins(), 0);

        let valid_u8_max = FeatureColumnMeta {
            kind: FeatureKind::Categorical { cardinality: 256 },
            num_bins: 256,
            default_bin: 0,
            most_freq_bin: 255,
            missing_bin: Some(255),
            has_missing: true,
            is_trivial: false,
            sparse_rate: 0.85,
        };
        assert!(valid_u8_max.validate().is_ok());

        // Zero categorical cardinality.
        let mut bad = valid_u8_max;
        bad.kind = FeatureKind::Categorical { cardinality: 0 };
        assert!(matches!(
            bad.validate(),
            Err(ArborError::InvalidData { .. })
        ));

        // Zero num_bins.
        let mut bad = valid_num;
        bad.num_bins = 0;
        assert!(matches!(
            bad.validate(),
            Err(ArborError::InvalidData { .. })
        ));

        // Mismatched is_trivial.
        let mut bad = valid_num;
        bad.is_trivial = true;
        assert!(matches!(
            bad.validate(),
            Err(ArborError::InvalidData { .. })
        ));

        // default_bin / most_freq_bin out of bounds.
        let mut bad = valid_num;
        bad.default_bin = 16;
        assert!(matches!(
            bad.validate(),
            Err(ArborError::InvalidData { .. })
        ));

        let mut bad = valid_num;
        bad.most_freq_bin = 16;
        assert!(matches!(
            bad.validate(),
            Err(ArborError::InvalidData { .. })
        ));

        // missing_bin mismatch when has_missing == true or false.
        let mut bad = valid_num;
        bad.missing_bin = Some(0);
        assert!(matches!(
            bad.validate(),
            Err(ArborError::InvalidData { .. })
        ));

        let mut bad = valid_num;
        bad.has_missing = false;
        assert!(matches!(
            bad.validate(),
            Err(ArborError::InvalidData { .. })
        ));

        // Invalid sparse_rate.
        for rate in [-0.01, 1.01, f64::NAN, f64::INFINITY] {
            let mut bad = valid_num;
            bad.sparse_rate = rate;
            assert!(matches!(
                bad.validate(),
                Err(ArborError::InvalidData { .. })
            ));
        }
    }

    #[test]
    fn t11_alignment_zero_byte_trivial_and_ultra_sparse_zero_dummy_pairs() {
        // Trivial column uses exactly 0 bytes.
        let trivial = FeatureColumn::try_new_trivial(1_000_000).unwrap();
        assert_eq!(trivial.num_rows(), 1_000_000);
        assert_eq!(trivial.nnz(), 0);
        assert!(trivial.is_trivial());
        assert!(!trivial.is_sparse());
        assert_eq!(trivial.memory_bytes(), 0);
        assert_eq!(trivial.payload_bytes(), 0);
        assert_eq!(trivial.bin_at(0).unwrap(), 0);
        assert_eq!(trivial.bin_at(999_999).unwrap(), 0);
        assert!(matches!(
            trivial.bin_at(1_000_000),
            Err(ArborError::InvalidData { .. })
        ));

        // DenseU8: 64-byte aligned, stores direct canonical bins including 255 (`num_bins == 256`).
        let mut dense_bins = AlignedVec::<u8, 64>::try_with_capacity(65).unwrap();
        for i in 0..65u8 {
            dense_bins.try_push(if i == 64 { 255 } else { i }).unwrap();
        }
        let dense = FeatureColumn::try_new_dense_u8(dense_bins, 256).unwrap();
        assert_eq!(dense.num_rows(), 65);
        assert_eq!(dense.nnz(), 65);
        assert!(!dense.is_sparse());
        assert_eq!(dense.memory_bytes(), 65);
        assert_eq!(dense.bin_at(0).unwrap(), 0);
        assert_eq!(dense.bin_at(64).unwrap(), 255);
        if let FeatureColumn::DenseU8 { bins } = &dense {
            assert!(bins.as_ptr().addr().is_multiple_of(64));
        } else {
            panic!("expected DenseU8");
        }

        // Ultra-sparse 1,000,000-row column with 2 non-default entries at rows 0 and 999,999:
        // exact nnz == 2, 10 bytes payload, ZERO (255, 0) dummy gap pairs, 64B aligned!
        let mut sp_rows = AlignedVec::<u32, 64>::try_with_capacity(2).unwrap();
        sp_rows.try_push(0).unwrap();
        sp_rows.try_push(999_999).unwrap();
        let mut sp_bins = AlignedVec::<u8, 64>::try_with_capacity(2).unwrap();
        sp_bins.try_push(7).unwrap();
        sp_bins.try_push(254).unwrap();

        let sparse_u8 =
            FeatureColumn::try_new_sparse_u8(1_000_000, 256, sp_rows, sp_bins, 3).unwrap();
        assert_eq!(sparse_u8.num_rows(), 1_000_000);
        assert_eq!(sparse_u8.nnz(), 2);
        assert!(sparse_u8.is_sparse());
        assert_eq!(sparse_u8.memory_bytes(), 10);
        assert_eq!(sparse_u8.payload_bytes(), 10);
        assert_eq!(sparse_u8.bin_at(0).unwrap(), 7);
        assert_eq!(sparse_u8.bin_at(1).unwrap(), 3);
        assert_eq!(sparse_u8.bin_at(500_000).unwrap(), 3);
        assert_eq!(sparse_u8.bin_at(999_998).unwrap(), 3);
        assert_eq!(sparse_u8.bin_at(999_999).unwrap(), 254);
        assert!(matches!(
            sparse_u8.bin_at(1_000_000),
            Err(ArborError::InvalidData { .. })
        ));
        if let FeatureColumn::SparseU8 {
            row_indices, bins, ..
        } = &sparse_u8
        {
            assert!(row_indices.as_ptr().addr().is_multiple_of(64));
            assert!(bins.as_ptr().addr().is_multiple_of(64));
        } else {
            panic!("expected SparseU8");
        }

        // SparseU16: 64-byte aligned with num_bins > 256.
        let mut sp16_rows = AlignedVec::<u32, 64>::try_with_capacity(2).unwrap();
        sp16_rows.try_push(5).unwrap();
        sp16_rows.try_push(10_000).unwrap();
        let mut sp16_bins = AlignedVec::<u16, 64>::try_with_capacity(2).unwrap();
        sp16_bins.try_push(300).unwrap();
        sp16_bins.try_push(4095).unwrap();

        let sparse_u16 =
            FeatureColumn::try_new_sparse_u16(20_000, 4096, sp16_rows, sp16_bins, 512).unwrap();
        assert_eq!(sparse_u16.nnz(), 2);
        assert_eq!(sparse_u16.memory_bytes(), 12); // 2*4 + 2*2
        assert_eq!(sparse_u16.bin_at(0).unwrap(), 512);
        assert_eq!(sparse_u16.bin_at(5).unwrap(), 300);
        assert_eq!(sparse_u16.bin_at(9_999).unwrap(), 512);
        assert_eq!(sparse_u16.bin_at(10_000).unwrap(), 4095);
        assert_eq!(sparse_u16.bin_at(19_999).unwrap(), 512);
        if let FeatureColumn::SparseU16 {
            row_indices, bins, ..
        } = &sparse_u16
        {
            assert!(row_indices.as_ptr().addr().is_multiple_of(64));
            assert!(bins.as_ptr().addr().is_multiple_of(64));
        } else {
            panic!("expected SparseU16");
        }
    }

    #[test]
    fn feature_column_constructors_reject_invalid_invariants() {
        // Trivial with 0 rows.
        assert!(matches!(
            FeatureColumn::try_new_trivial(0),
            Err(ArborError::InvalidData { .. })
        ));

        // DenseU8 with out-of-range bin or num_bins > 256.
        let mut bins = AlignedVec::<u8, 64>::try_zeroed(4).unwrap();
        bins[2] = 5;
        assert!(matches!(
            FeatureColumn::try_new_dense_u8(bins.clone(), 5),
            Err(ArborError::InvalidData { .. })
        ));
        assert!(matches!(
            FeatureColumn::try_new_dense_u8(bins, 257),
            Err(ArborError::InvalidData { .. })
        ));

        // SparseU8 rejecting duplicate row, unsorted row, OOB row, OOB bin, and stored most_freq_bin.
        let mk_rows = |vals: &[u32]| {
            let mut v = AlignedVec::<u32, 64>::try_with_capacity(vals.len()).unwrap();
            for &x in vals {
                v.try_push(x).unwrap();
            }
            v
        };
        let mk_bins8 = |vals: &[u8]| {
            let mut v = AlignedVec::<u8, 64>::try_with_capacity(vals.len()).unwrap();
            for &x in vals {
                v.try_push(x).unwrap();
            }
            v
        };

        // Length mismatch.
        assert!(matches!(
            FeatureColumn::try_new_sparse_u8(10, 8, mk_rows(&[1, 2]), mk_bins8(&[1]), 0),
            Err(ArborError::ShapeMismatch { .. })
        ));
        // Duplicate row.
        assert!(matches!(
            FeatureColumn::try_new_sparse_u8(10, 8, mk_rows(&[2, 2]), mk_bins8(&[1, 3]), 0),
            Err(ArborError::InvalidData { .. })
        ));
        // Unsorted row.
        assert!(matches!(
            FeatureColumn::try_new_sparse_u8(10, 8, mk_rows(&[4, 2]), mk_bins8(&[1, 3]), 0),
            Err(ArborError::InvalidData { .. })
        ));
        // OOB row.
        assert!(matches!(
            FeatureColumn::try_new_sparse_u8(10, 8, mk_rows(&[10]), mk_bins8(&[1]), 0),
            Err(ArborError::InvalidData { .. })
        ));
        // Stored most_freq_bin.
        assert!(matches!(
            FeatureColumn::try_new_sparse_u8(10, 8, mk_rows(&[1]), mk_bins8(&[3]), 3),
            Err(ArborError::InvalidData { .. })
        ));
        // OOB bin.
        assert!(matches!(
            FeatureColumn::try_new_sparse_u8(10, 8, mk_rows(&[1]), mk_bins8(&[8]), 0),
            Err(ArborError::InvalidData { .. })
        ));

        // SparseU16 rejections and empty sparse column.
        let mk_bins16 = |vals: &[u16]| {
            let mut v = AlignedVec::<u16, 64>::try_with_capacity(vals.len()).unwrap();
            for &x in vals {
                v.try_push(x).unwrap();
            }
            v
        };
        assert!(matches!(
            FeatureColumn::try_new_sparse_u16(10, 0, AlignedVec::new(), AlignedVec::new(), 0),
            Err(ArborError::InvalidData { .. })
        ));
        assert!(matches!(
            FeatureColumn::try_new_sparse_u16(10, 300, mk_rows(&[1, 2]), mk_bins16(&[5]), 0),
            Err(ArborError::ShapeMismatch { .. })
        ));
        assert!(matches!(
            FeatureColumn::try_new_sparse_u16(10, 300, mk_rows(&[3, 3]), mk_bins16(&[5, 6]), 0),
            Err(ArborError::InvalidData { .. })
        ));
        assert!(matches!(
            FeatureColumn::try_new_sparse_u16(10, 300, mk_rows(&[1]), mk_bins16(&[299]), 299),
            Err(ArborError::InvalidData { .. })
        ));
        assert!(matches!(
            FeatureColumn::try_new_sparse_u16(10, 300, mk_rows(&[1]), mk_bins16(&[300]), 0),
            Err(ArborError::InvalidData { .. })
        ));
        let empty_sp16 =
            FeatureColumn::try_new_sparse_u16(10, 300, AlignedVec::new(), AlignedVec::new(), 277)
                .unwrap();
        assert_eq!(empty_sp16.nnz(), 0);
        assert_eq!(empty_sp16.memory_bytes(), 0);
        assert_eq!(empty_sp16.bin_at(0).unwrap(), 277);
        assert_eq!(empty_sp16.bin_at(9).unwrap(), 277);
    }

    #[test]
    fn column_chunk_writer_selects_storage_and_builds_all_four_variants() {
        // 1. Trivial.
        let trivial_meta = FeatureColumnMeta {
            kind: FeatureKind::Numerical,
            num_bins: 1,
            default_bin: 0,
            most_freq_bin: 0,
            missing_bin: None,
            has_missing: false,
            is_trivial: true,
            sparse_rate: 1.0,
        };
        let mut w = ColumnChunkWriter::try_new_for_meta(100, &trivial_meta, 0.7).unwrap();
        assert!(w.is_trivial());
        assert!(w.dense_u8_slice_mut(0, 10).unwrap().is_none());
        w.write_dense_slice(0, &[0, 0, 0]).unwrap();
        w.push_non_default(99, 0).unwrap();
        let col = w.finish().unwrap();
        assert_eq!(col, FeatureColumn::Trivial { num_rows: 100 });
        assert_eq!(col.memory_bytes(), 0);

        // 2. DenseU8 preserving direct canonical bins without most_freq_bin -> 0 shift!
        let dense_meta = FeatureColumnMeta {
            kind: FeatureKind::Numerical,
            num_bins: 8,
            default_bin: 4,
            most_freq_bin: 4,
            missing_bin: Some(7),
            has_missing: true,
            is_trivial: false,
            sparse_rate: 0.4,
        };
        let mut w = ColumnChunkWriter::try_new_for_meta(6, &dense_meta, 0.7).unwrap();
        assert!(w.is_dense_u8());
        w.write_dense_slice(0, &[4, 0, 7]).unwrap();
        // Row 3 stays unwritten and inherits `most_freq_bin == 4` without manual pre-filling.
        w.push_non_default(4, 2).unwrap();
        w.extend_non_default(&[(5, 6)]).unwrap();
        let col = w.finish().unwrap();
        assert_eq!(col.bin_at(0).unwrap(), 4);
        assert_eq!(col.bin_at(1).unwrap(), 0);
        assert_eq!(col.bin_at(2).unwrap(), 7);
        assert_eq!(col.bin_at(3).unwrap(), 4);
        assert_eq!(col.bin_at(4).unwrap(), 2);
        assert_eq!(col.bin_at(5).unwrap(), 6);

        // 3. SparseU8 via ultra-sparse streaming chunks (`most_freq_bin != 0`).
        let sparse_u8_meta = FeatureColumnMeta {
            kind: FeatureKind::Numerical,
            num_bins: 16,
            default_bin: 5,
            most_freq_bin: 5,
            missing_bin: Some(15),
            has_missing: true,
            is_trivial: false,
            sparse_rate: 999_998.0 / 1_000_000.0,
        };
        let mut w = ColumnChunkWriter::try_new_for_meta(1_000_000, &sparse_u8_meta, 0.7).unwrap();
        assert!(w.is_sparse());
        w.push_non_default(0, 1).unwrap();
        // Pushing most_freq_bin is silently skipped without polluting storage.
        w.push_non_default(42, 5).unwrap();
        w.extend_non_default(&[(500_000, 5), (999_999, 15)])
            .unwrap();
        let col = w.finish().unwrap();
        assert_eq!(col.nnz(), 2);
        assert_eq!(col.memory_bytes(), 10);
        assert_eq!(col.bin_at(0).unwrap(), 1);
        assert_eq!(col.bin_at(42).unwrap(), 5);
        assert_eq!(col.bin_at(999_999).unwrap(), 15);

        // 4. SparseU16 when num_bins > 256 (even with low sparse_rate).
        let sparse_u16_meta = FeatureColumnMeta {
            kind: FeatureKind::Categorical { cardinality: 1000 },
            num_bins: 500,
            default_bin: 10,
            most_freq_bin: 10,
            missing_bin: Some(499),
            has_missing: true,
            is_trivial: false,
            sparse_rate: 0.25,
        };
        let mut w = ColumnChunkWriter::try_new_for_meta(8, &sparse_u16_meta, 0.7).unwrap();
        assert!(w.is_sparse());
        w.write_dense_slice(0, &[10, 300, 10, 499]).unwrap();
        w.write_dense_slice(4, &[10, 10, 0, 10]).unwrap();
        let col = w.finish().unwrap();
        assert!(matches!(col, FeatureColumn::SparseU16 { .. }));
        assert_eq!(col.nnz(), 3);
        assert_eq!(col.bin_at(0).unwrap(), 10);
        assert_eq!(col.bin_at(1).unwrap(), 300);
        assert_eq!(col.bin_at(3).unwrap(), 499);
        assert_eq!(col.bin_at(6).unwrap(), 0);
    }

    #[test]
    fn column_chunk_writer_atomic_error_semantics_and_compaction() {
        let meta = FeatureColumnMeta {
            kind: FeatureKind::Numerical,
            num_bins: 8,
            default_bin: 0,
            most_freq_bin: 0,
            missing_bin: None,
            has_missing: false,
            is_trivial: false,
            sparse_rate: 0.75,
        };

        // Invalid sparse_threshold rejected with InvalidConfig.
        assert!(matches!(
            ColumnChunkWriter::try_new_for_meta(100, &meta, 0.0),
            Err(ArborError::InvalidConfig {
                field: "sparse_threshold",
                ..
            })
        ));

        let mut w = ColumnChunkWriter::try_new_for_meta(100, &meta, 0.7).unwrap();
        w.push_non_default(10, 2).unwrap();

        // Out-of-order push rejected without corrupting state.
        assert!(matches!(
            w.push_non_default(10, 3),
            Err(ArborError::InvalidData { .. })
        ));
        assert!(matches!(
            w.push_non_default(5, 3),
            Err(ArborError::InvalidData { .. })
        ));

        // Out-of-order batch rejected atomically (entry `(20, 4)` must NOT be persisted!).
        assert!(matches!(
            w.extend_non_default(&[(20, 4), (15, 5)]),
            Err(ArborError::InvalidData { .. })
        ));

        // Out-of-order dense chunk rejected atomically.
        assert!(matches!(
            w.write_dense_slice(5, &[0, 0, 0, 0, 1]),
            Err(ArborError::InvalidData { .. })
        ));

        // Out-of-bounds bin rejected.
        assert!(matches!(
            w.push_non_default(50, 8),
            Err(ArborError::InvalidData { .. })
        ));

        // Final column contains ONLY `(10, 2)` and compacts over-reserved capacity (`25 -> 1`).
        let col = w.finish().unwrap();
        assert_eq!(col.nnz(), 1);
        assert_eq!(col.memory_bytes(), 5);
        assert_eq!(col.bin_at(10).unwrap(), 2);
        assert_eq!(col.bin_at(20).unwrap(), 0);

        // Empty sparse writer compacts to 0 bytes.
        let empty_w = ColumnChunkWriter::try_new_for_meta(100, &meta, 0.7).unwrap();
        let empty_col = empty_w.finish().unwrap();
        assert_eq!(empty_col.nnz(), 0);
        assert_eq!(empty_col.memory_bytes(), 0);
        assert_eq!(empty_col.bin_at(50).unwrap(), 0);

        // DenseU8 finish() catches corrupted out-of-range bin written via dense_u8_slice_mut.
        let dense_meta = sample_dense_meta(4, false);
        let mut dw = ColumnChunkWriter::try_new_for_meta(4, &dense_meta, 0.7).unwrap();
        assert!(matches!(
            dw.dense_u8_slice_mut(usize::MAX, 1),
            Err(ArborError::InvalidData { .. })
        ));
        dw.dense_u8_slice_mut(0, 4).unwrap().unwrap()[2] = 4;
        assert!(matches!(dw.finish(), Err(ArborError::InvalidData { .. })));
    }

    #[test]
    fn column_chunk_writers_support_safe_parallel_disjoint_column_writes() {
        let dense_meta = sample_dense_meta(16, false);
        let sparse_meta = FeatureColumnMeta {
            kind: FeatureKind::Numerical,
            num_bins: 16,
            default_bin: 2,
            most_freq_bin: 2,
            missing_bin: Some(15),
            has_missing: true,
            is_trivial: false,
            sparse_rate: 0.9,
        };
        let mut writers = vec![
            ColumnChunkWriter::try_new_for_meta(32, &dense_meta, 0.7).unwrap(),
            ColumnChunkWriter::try_new_for_meta(32, &sparse_meta, 0.7).unwrap(),
        ];

        let (left, right) = writers.split_at_mut(1);
        std::thread::scope(|s| {
            s.spawn(|| {
                let dst = left[0].dense_u8_slice_mut(0, 32).unwrap().unwrap();
                for (i, slot) in dst.iter_mut().enumerate() {
                    *slot = (i % 16) as u8;
                }
            });
            s.spawn(|| {
                right[0]
                    .extend_non_default(&[(0, 1), (15, 2), (31, 15)])
                    .unwrap();
            });
        });

        let cols: Vec<FeatureColumn> = writers.into_iter().map(|w| w.finish().unwrap()).collect();
        assert_eq!(cols[0].bin_at(17).unwrap(), 1);
        assert_eq!(cols[1].nnz(), 2);
        assert_eq!(cols[1].bin_at(0).unwrap(), 1);
        assert_eq!(cols[1].bin_at(15).unwrap(), 2);
        assert_eq!(cols[1].bin_at(31).unwrap(), 15);
    }

    #[test]
    fn column_chunk_writer_push_and_extend_are_representation_independent_for_nonzero_mfb() {
        let num_rows = 24;
        let meta_u8 = FeatureColumnMeta {
            kind: FeatureKind::Numerical,
            num_bins: 16,
            default_bin: 4,
            most_freq_bin: 4,
            missing_bin: Some(15),
            has_missing: true,
            is_trivial: false,
            sparse_rate: 0.75,
        };
        let meta_u16 = FeatureColumnMeta {
            kind: FeatureKind::Numerical,
            num_bins: 300,
            default_bin: 4,
            most_freq_bin: 4,
            missing_bin: Some(299),
            has_missing: true,
            is_trivial: false,
            sparse_rate: 0.75,
        };

        let mut w_sparse_u8 =
            ColumnChunkWriter::try_new_for_meta(num_rows, &meta_u8, 0.50).unwrap();
        let mut w_dense_u8 = ColumnChunkWriter::try_new_for_meta(num_rows, &meta_u8, 0.99).unwrap();
        let mut w_sparse_u16 =
            ColumnChunkWriter::try_new_for_meta(num_rows, &meta_u16, 0.50).unwrap();

        assert!(w_sparse_u8.is_sparse());
        assert!(w_dense_u8.is_dense_u8());
        assert!(w_sparse_u16.is_sparse());

        // Identical polymorphic writes with ZERO manual `dense_u8_slice_mut` pre-filling.
        for w in [&mut w_sparse_u8, &mut w_dense_u8, &mut w_sparse_u16] {
            w.push_non_default(0, 0).unwrap();
            w.push_non_default(3, 4).unwrap(); // explicit most_freq_bin
            w.push_non_default(7, 11).unwrap();
            w.extend_non_default(&[(10, 4), (14, 1), (19, 15), (23, 2)])
                .unwrap();
        }

        let col_sparse_u8 = w_sparse_u8.finish().unwrap();
        let col_dense_u8 = w_dense_u8.finish().unwrap();
        let col_sparse_u16 = w_sparse_u16.finish().unwrap();

        assert!(matches!(col_sparse_u8, FeatureColumn::SparseU8 { .. }));
        assert!(matches!(col_dense_u8, FeatureColumn::DenseU8 { .. }));
        assert!(matches!(col_sparse_u16, FeatureColumn::SparseU16 { .. }));
        assert_eq!(col_sparse_u8.nnz(), 5);
        assert_eq!(col_sparse_u16.nnz(), 5);

        for row in 0..num_rows {
            let b_su8 = col_sparse_u8.bin_at(row).unwrap();
            let b_du8 = col_dense_u8.bin_at(row).unwrap();
            let b_su16 = col_sparse_u16.bin_at(row).unwrap();
            assert_eq!(b_du8, b_su8, "DenseU8 mismatch at row {row}");
            assert_eq!(b_su16, b_su8, "SparseU16 mismatch at row {row}");
        }
        // Unwritten rows all carry `most_freq_bin == 4`.
        for unwritten in [1, 2, 3, 4, 5, 6, 8, 9, 10, 11, 15, 22] {
            assert_eq!(col_dense_u8.bin_at(unwritten).unwrap(), 4);
        }
    }

    #[test]
    fn feature_column_as_partition_column_bridges_all_layouts() {
        let trivial = FeatureColumn::try_new_trivial(8).unwrap();
        let dense =
            FeatureColumn::try_new_dense_u8(AlignedVec::try_zeroed(8).unwrap(), 12).unwrap();

        let mut ri8 = AlignedVec::new();
        ri8.try_push(2).unwrap();
        let mut b8 = AlignedVec::new();
        b8.try_push(5).unwrap();
        let sparse8 = FeatureColumn::try_new_sparse_u8(8, 12, ri8, b8, 3).unwrap();

        let mut ri16 = AlignedVec::new();
        ri16.try_push(6).unwrap();
        let mut b16 = AlignedVec::new();
        b16.try_push(290).unwrap();
        let sparse16 = FeatureColumn::try_new_sparse_u16(8, 300, ri16, b16, 4).unwrap();

        // Zero-copy default-domain views.
        let pt = trivial.as_partition_column();
        assert_eq!(pt.num_rows(), 8);
        assert_eq!(pt.num_bins(), 1);
        assert!(pt.validate().is_ok());

        let pd = dense.as_partition_column();
        assert_eq!(pd.num_rows(), 8);
        assert_eq!(pd.num_bins(), 256);
        assert!(pd.validate().is_ok());

        let ps8 = sparse8.as_partition_column();
        assert_eq!(ps8.num_rows(), 8);
        assert_eq!(ps8.num_bins(), 256);
        assert!(ps8.validate().is_ok());

        let ps16 = sparse16.as_partition_column();
        assert_eq!(ps16.num_rows(), 8);
        assert_eq!(ps16.num_bins(), u16::MAX);
        assert!(ps16.validate().is_ok());

        // Exact num_bins views & invalid num_bins rejections.
        assert_eq!(
            trivial.as_partition_column_with_bins(1).unwrap().num_bins(),
            1
        );
        assert!(matches!(
            trivial.as_partition_column_with_bins(2),
            Err(ArborError::InvalidData { .. })
        ));
        assert_eq!(
            dense.as_partition_column_with_bins(12).unwrap().num_bins(),
            12
        );
        assert!(matches!(
            dense.as_partition_column_with_bins(257),
            Err(ArborError::InvalidData { .. })
        ));
        assert_eq!(
            sparse8
                .as_partition_column_with_bins(12)
                .unwrap()
                .num_bins(),
            12
        );
        assert!(matches!(
            sparse8.as_partition_column_with_bins(3),
            Err(ArborError::InvalidData { .. })
        ));
        assert_eq!(
            sparse16
                .as_partition_column_with_bins(300)
                .unwrap()
                .num_bins(),
            300
        );
        assert!(matches!(
            sparse16.as_partition_column_with_bins(4),
            Err(ArborError::InvalidData { .. })
        ));
    }
}
