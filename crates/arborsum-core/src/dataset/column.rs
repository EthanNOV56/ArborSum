//! Polymorphic 64-byte aligned quantized feature columns and streaming chunk writers.
//!
//! Stage 1B provides six zero-overhead column layouts:
//! - [`FeatureColumn::Trivial`]: 0-byte backing storage for 1-bin constant or all-`NaN` columns.
//! - [`FeatureColumn::DenseU4`]: 0.5-byte-per-row 64-byte aligned 4-bit nibble-packed storage
//!   for `2..=16` bin dense features (canonical odd-tail zero high-nibble invariant, no leaked
//!   auxiliary merge buffer).
//! - [`FeatureColumn::DenseU8`]: 1-byte-per-row 64-byte aligned direct canonical bin indices
//!   (no `most_freq_bin -> 0` shift remapping tax).
//! - [`FeatureColumn::DenseU16`]: 2-byte-per-row 64-byte aligned direct canonical bin indices
//!   for `257..=65_535` bin dense features.
//! - [`FeatureColumn::SparseU8`] / [`FeatureColumn::SparseU16`]: parallel 64-byte aligned
//!   `(row_indices, bins)` omitting `most_freq_bin` with strictly ascending `u32` row indices
//!   and zero dummy `(255, 0)` gap pollution.

#![deny(unsafe_code)]

use crate::arena::AlignedVec;
use crate::error::{ArborError, Result};
use crate::partition::PartitionColumn;
use crate::types::FeatureKind;

/// Maximum number of bins representable in 4-bit nibble storage (`0..=15`).
const MAX_U4_BINS: u16 = 16;

/// Maximum number of bins representable in `u8` (`0..=255`).
const MAX_U8_BINS: u16 = 256;

/// Single-pass upfront bounds validation (`rid < num_rows`) and non-decreasing monotonicity check
/// guaranteeing zero partial mutation of output buffers on error.
#[inline]
pub(crate) fn precheck_rows_and_monotonicity(
    context: &'static str,
    rows: &[u32],
    num_rows: usize,
) -> Result<bool> {
    let mut is_non_decreasing = true;
    let mut prev = 0u32;
    for (pos, &rid) in rows.iter().enumerate() {
        if (rid as usize) >= num_rows {
            return Err(ArborError::InvalidData {
                context,
                reason: format!(
                    "row index {rid} at rows[{pos}] out of bounds for column with {num_rows} rows"
                ),
            });
        }
        if pos > 0 && rid < prev {
            is_non_decreasing = false;
        }
        prev = rid;
    }
    Ok(is_non_decreasing)
}

/// Zero-allocation adaptive sparse row decoder supporting sorted (`O(log nnz)` empty-window
/// shortcut, ultra-sparse galloping, moderate-sparse two-pointer merge with duplicate-row safety)
/// and unsorted (`binary_search`) query slices.
#[inline]
pub(crate) fn decode_sparse_rows_into<B, F>(
    rows: &[u32],
    is_non_decreasing: bool,
    row_indices: &[u32],
    bins: &[B],
    default_bin: u16,
    decode: F,
    out_bins: &mut [u16],
) where
    B: Copy,
    F: Fn(B) -> u16,
{
    out_bins.fill(default_bin);
    let m = rows.len();
    if row_indices.is_empty() || m == 0 {
        return;
    }
    if is_non_decreasing {
        let lo = row_indices.partition_point(|&sr| sr < rows[0]);
        let hi = lo + row_indices[lo..].partition_point(|&sr| sr <= rows[m - 1]);
        if lo == hi {
            return;
        }
        let span = hi - lo;
        if span.saturating_mul(16) < m {
            let mut cursor = 0usize;
            for sp in lo..hi {
                let sr = row_indices[sp];
                cursor += rows[cursor..].partition_point(|&qr| qr < sr);
                if cursor < m && rows[cursor] == sr {
                    let val = decode(bins[sp]);
                    while cursor < m && rows[cursor] == sr {
                        out_bins[cursor] = val;
                        cursor += 1;
                    }
                }
                if cursor >= m {
                    break;
                }
            }
        } else {
            let mut q = 0usize;
            let mut sp = lo;
            while q < m && sp < hi {
                let qr = rows[q];
                let sr = row_indices[sp];
                if qr < sr {
                    q += 1;
                } else if qr > sr {
                    sp += 1;
                } else {
                    let val = decode(bins[sp]);
                    while q < m && rows[q] == sr {
                        out_bins[q] = val;
                        q += 1;
                    }
                    sp += 1;
                }
            }
        }
    } else {
        for (i, &rid) in rows.iter().enumerate() {
            if let Ok(sp) = row_indices.binary_search(&rid) {
                out_bins[i] = decode(bins[sp]);
            }
        }
    }
}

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

fn validate_u4_num_bins(context: &'static str, num_bins: u16) -> Result<()> {
    if num_bins == 0 || num_bins > MAX_U4_BINS {
        return Err(ArborError::InvalidData {
            context,
            reason: format!(
                "num_bins for 4-bit storage must be in 1..={MAX_U4_BINS}, got {num_bins}"
            ),
        });
    }
    Ok(())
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

fn validate_dense_u4_packed(
    context: &'static str,
    num_rows: usize,
    packed_bins: &[u8],
    num_bins: u16,
) -> Result<()> {
    let _ = validate_num_rows(context, num_rows)?;
    validate_u4_num_bins(context, num_bins)?;
    let expected_bytes = num_rows.div_ceil(2);
    if packed_bins.len() != expected_bytes {
        return Err(ArborError::ShapeMismatch {
            context,
            expected: expected_bytes,
            actual: packed_bins.len(),
        });
    }
    if (num_rows & 1) == 1 {
        let last = packed_bins[expected_bytes - 1];
        if (last >> 4) != 0 {
            return Err(ArborError::InvalidData {
                context,
                reason: format!(
                    "DenseU4 odd-tail unused high nibble must be 0, got byte 0x{last:02x} for num_rows={num_rows}"
                ),
            });
        }
    }
    if num_bins < MAX_U4_BINS {
        let full_pairs = num_rows / 2;
        for (pair_idx, &byte) in packed_bins.iter().take(full_pairs).enumerate() {
            let lo = byte & 0x0F;
            if u16::from(lo) >= num_bins {
                return Err(ArborError::InvalidData {
                    context,
                    reason: format!(
                        "DenseU4 bin value {lo} at row {} out of bounds for num_bins={num_bins}",
                        pair_idx * 2
                    ),
                });
            }
            let hi = byte >> 4;
            if u16::from(hi) >= num_bins {
                return Err(ArborError::InvalidData {
                    context,
                    reason: format!(
                        "DenseU4 bin value {hi} at row {} out of bounds for num_bins={num_bins}",
                        pair_idx * 2 + 1
                    ),
                });
            }
        }
        if (num_rows & 1) == 1 {
            let lo = packed_bins[full_pairs] & 0x0F;
            if u16::from(lo) >= num_bins {
                return Err(ArborError::InvalidData {
                    context,
                    reason: format!(
                        "DenseU4 bin value {lo} at row {} out of bounds for num_bins={num_bins}",
                        num_rows - 1
                    ),
                });
            }
        }
    }
    Ok(())
}

fn validate_dense_u16_bins(context: &'static str, bins: &[u16], num_bins: u16) -> Result<()> {
    let _ = validate_num_rows(context, bins.len())?;
    validate_u16_num_bins(context, num_bins)?;
    for (row, &bin) in bins.iter().enumerate() {
        if bin >= num_bins {
            return Err(ArborError::InvalidData {
                context,
                reason: format!(
                    "DenseU16 bin value {bin} at row {row} out of bounds for num_bins={num_bins}"
                ),
            });
        }
    }
    Ok(())
}

#[inline]
fn set_packed_u4_nibble(packed_bins: &mut [u8], row: usize, bin: u8) {
    let byte = &mut packed_bins[row >> 1];
    let nibble = bin & 0x0F;
    if (row & 1) == 0 {
        *byte = (*byte & 0xF0) | nibble;
    } else {
        *byte = (*byte & 0x0F) | (nibble << 4);
    }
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

fn slice_sparse_column_entries<B: Copy>(
    src_rows: &[u32],
    src_bins: &[B],
    rows: &[u32],
    strictly_ascending: bool,
) -> Result<(AlignedVec<u32, 64>, AlignedVec<B, 64>)> {
    let mut dst_rows = AlignedVec::<u32, 64>::new();
    let mut dst_bins = AlignedVec::<B, 64>::new();
    if src_rows.is_empty() || rows.is_empty() {
        return Ok((dst_rows, dst_bins));
    }
    if strictly_ascending {
        if rows.len().saturating_mul(8) < src_rows.len() {
            let mut sp = 0usize;
            for (new_r, &old_r) in rows.iter().enumerate() {
                if sp >= src_rows.len() {
                    break;
                }
                if src_rows[sp] < old_r {
                    sp += src_rows[sp..].partition_point(|&sr| sr < old_r);
                }
                if sp < src_rows.len() && src_rows[sp] == old_r {
                    dst_rows.try_push(new_r as u32)?;
                    dst_bins.try_push(src_bins[sp])?;
                    sp += 1;
                }
            }
        } else {
            let mut sp = 0usize;
            for (new_r, &old_r) in rows.iter().enumerate() {
                while sp < src_rows.len() && src_rows[sp] < old_r {
                    sp += 1;
                }
                if sp >= src_rows.len() {
                    break;
                }
                if src_rows[sp] == old_r {
                    dst_rows.try_push(new_r as u32)?;
                    dst_bins.try_push(src_bins[sp])?;
                    sp += 1;
                }
            }
        }
    } else {
        for (new_r, &old_r) in rows.iter().enumerate() {
            if let Ok(idx) = src_rows.binary_search(&old_r) {
                dst_rows.try_push(new_r as u32)?;
                dst_bins.try_push(src_bins[idx])?;
            }
        }
    }
    Ok((dst_rows, dst_bins))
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

/// Column-major 64-byte aligned quantized storage (Stage 1B).
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum FeatureColumn {
    /// Degenerate 1-bin column (constant / all-`NaN`) consuming 0 backing bytes.
    Trivial {
        /// Logical number of rows.
        num_rows: usize,
    },
    /// 4-bit nibble-packed column (`0.5` bytes/row) for `2 <= num_bins <= 16` dense features.
    ///
    /// - `packed_bins.len() == num_rows.div_ceil(2)`.
    /// - Even row `r = 2 * k` resides in low nibble `packed_bins[k] & 0x0F`.
    /// - Odd row `r = 2 * k + 1` resides in high nibble `(packed_bins[k] >> 4) & 0x0F`.
    /// - Canonical odd-tail invariant: when `num_rows % 2 == 1`, the unused high nibble
    ///   `(packed_bins[num_rows / 2] >> 4)` is guaranteed to equal `0`.
    DenseU4 {
        /// Logical number of rows.
        num_rows: usize,
        /// 64-byte aligned packed nibbles of length `num_rows.div_ceil(2)`.
        packed_bins: AlignedVec<u8, 64>,
    },
    /// Dense 1-byte-per-row storage for `num_bins <= 256` (`64`-byte aligned).
    DenseU8 {
        /// Direct canonical bin indices `0..num_bins` of length `num_rows`.
        bins: AlignedVec<u8, 64>,
    },
    /// Dense 2-byte-per-row storage for `257 <= num_bins <= 65_535` (`64`-byte aligned).
    DenseU16 {
        /// Direct canonical bin indices `0..num_bins` of length `num_rows`.
        bins: AlignedVec<u16, 64>,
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
    /// Sparse 16-bit storage (`num_bins <= 65535`), omitting `most_freq_bin`.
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

    /// Constructs a validated 64-byte aligned 4-bit packed [`Self::DenseU4`] column.
    ///
    /// Enforces `1 <= num_rows <= u32::MAX`, `1 <= num_bins <= 16`,
    /// `packed_bins.len() == num_rows.div_ceil(2)`, every active nibble `< num_bins`,
    /// and zero unused high nibble when `num_rows` is odd.
    pub fn try_new_dense_u4(
        num_rows: usize,
        packed_bins: AlignedVec<u8, 64>,
        num_bins: u16,
    ) -> Result<Self> {
        const CTX: &str = "FeatureColumn::try_new_dense_u4";
        validate_dense_u4_packed(CTX, num_rows, packed_bins.as_slice(), num_bins)?;
        Ok(Self::DenseU4 {
            num_rows,
            packed_bins,
        })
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

    /// Constructs a validated 64-byte aligned [`Self::DenseU16`] column.
    pub fn try_new_dense_u16(bins: AlignedVec<u16, 64>, num_bins: u16) -> Result<Self> {
        const CTX: &str = "FeatureColumn::try_new_dense_u16";
        validate_dense_u16_bins(CTX, bins.as_slice(), num_bins)?;
        Ok(Self::DenseU16 { bins })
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
            | Self::DenseU4 { num_rows, .. }
            | Self::SparseU8 { num_rows, .. }
            | Self::SparseU16 { num_rows, .. } => *num_rows,
            Self::DenseU8 { bins } => bins.len(),
            Self::DenseU16 { bins } => bins.len(),
        }
    }

    /// Returns the number of explicitly stored bin entries (`0` for [`Self::Trivial`],
    /// `num_rows` for dense variants, and stored non-`most_freq_bin` count for sparse).
    #[inline]
    pub fn nnz(&self) -> usize {
        match self {
            Self::Trivial { .. } => 0,
            Self::DenseU4 { num_rows, .. } => *num_rows,
            Self::DenseU8 { bins } | Self::SparseU8 { bins, .. } => bins.len(),
            Self::DenseU16 { bins } | Self::SparseU16 { bins, .. } => bins.len(),
        }
    }

    /// Returns `true` for [`Self::DenseU4`].
    #[inline]
    pub const fn is_dense_u4(&self) -> bool {
        matches!(self, Self::DenseU4 { .. })
    }

    /// Returns `true` for [`Self::DenseU8`].
    #[inline]
    pub const fn is_dense_u8(&self) -> bool {
        matches!(self, Self::DenseU8 { .. })
    }

    /// Returns `true` for [`Self::DenseU16`].
    #[inline]
    pub const fn is_dense_u16(&self) -> bool {
        matches!(self, Self::DenseU16 { .. })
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

    /// Returns the underlying contiguous `u8` bin slice (`len == self.num_rows()`) when this
    /// column is stored as [`Self::DenseU8`], or `None` for any other variant.
    #[inline]
    pub fn as_dense_u8(&self) -> Option<&[u8]> {
        match self {
            Self::DenseU8 { bins } => Some(bins.as_slice()),
            _ => None,
        }
    }

    /// Returns the underlying contiguous `u16` bin slice (`len == self.num_rows()`) when this
    /// column is stored as [`Self::DenseU16`], or `None` for any other variant.
    #[inline]
    pub fn as_dense_u16(&self) -> Option<&[u16]> {
        match self {
            Self::DenseU16 { bins } => Some(bins.as_slice()),
            _ => None,
        }
    }

    /// Decodes the canonical quantized bin index for every row in `rows` into `out_bins`
    /// (`out_bins.len() == rows.len()`) with zero heap allocations.
    ///
    /// Performs fail-closed upfront validation so `out_bins` is never partially mutated if
    /// `out_bins.len() != rows.len()` or any row index in `rows` is `>= self.num_rows()`.
    pub fn decode_rows_into(&self, rows: &[u32], out_bins: &mut [u16]) -> Result<()> {
        const CTX: &str = "FeatureColumn::decode_rows_into";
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
        let num_rows = self.num_rows();
        let is_non_decreasing = precheck_rows_and_monotonicity(CTX, rows, num_rows)?;

        match self {
            Self::Trivial { .. } => {
                out_bins.fill(0);
            }
            Self::DenseU4 { packed_bins, .. } => {
                let data = packed_bins.as_slice();
                let m = rows.len();
                let mut i = 0usize;
                while i + 4 <= m {
                    let r0 = rows[i] as usize;
                    let r1 = rows[i + 1] as usize;
                    let r2 = rows[i + 2] as usize;
                    let r3 = rows[i + 3] as usize;
                    out_bins[i] = u16::from((data[r0 >> 1] >> ((r0 & 1) << 2)) & 0x0F);
                    out_bins[i + 1] = u16::from((data[r1 >> 1] >> ((r1 & 1) << 2)) & 0x0F);
                    out_bins[i + 2] = u16::from((data[r2 >> 1] >> ((r2 & 1) << 2)) & 0x0F);
                    out_bins[i + 3] = u16::from((data[r3 >> 1] >> ((r3 & 1) << 2)) & 0x0F);
                    i += 4;
                }
                while i < m {
                    let r = rows[i] as usize;
                    out_bins[i] = u16::from((data[r >> 1] >> ((r & 1) << 2)) & 0x0F);
                    i += 1;
                }
            }
            Self::DenseU8 { bins } => {
                let src = &bins.as_slice()[..num_rows];
                let m = rows.len();
                let mut i = 0usize;
                while i + 4 <= m {
                    out_bins[i] = u16::from(src[rows[i] as usize]);
                    out_bins[i + 1] = u16::from(src[rows[i + 1] as usize]);
                    out_bins[i + 2] = u16::from(src[rows[i + 2] as usize]);
                    out_bins[i + 3] = u16::from(src[rows[i + 3] as usize]);
                    i += 4;
                }
                while i < m {
                    out_bins[i] = u16::from(src[rows[i] as usize]);
                    i += 1;
                }
            }
            Self::DenseU16 { bins } => {
                let src = &bins.as_slice()[..num_rows];
                let m = rows.len();
                let mut i = 0usize;
                while i + 4 <= m {
                    out_bins[i] = src[rows[i] as usize];
                    out_bins[i + 1] = src[rows[i + 1] as usize];
                    out_bins[i + 2] = src[rows[i + 2] as usize];
                    out_bins[i + 3] = src[rows[i + 3] as usize];
                    i += 4;
                }
                while i < m {
                    out_bins[i] = src[rows[i] as usize];
                    i += 1;
                }
            }
            Self::SparseU8 {
                row_indices,
                bins,
                most_freq_bin,
                ..
            } => {
                decode_sparse_rows_into(
                    rows,
                    is_non_decreasing,
                    row_indices.as_slice(),
                    bins.as_slice(),
                    u16::from(*most_freq_bin),
                    u16::from,
                    out_bins,
                );
            }
            Self::SparseU16 {
                row_indices,
                bins,
                most_freq_bin,
                ..
            } => {
                decode_sparse_rows_into(
                    rows,
                    is_non_decreasing,
                    row_indices.as_slice(),
                    bins.as_slice(),
                    *most_freq_bin,
                    |b| b,
                    out_bins,
                );
            }
        }
        Ok(())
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
            Self::DenseU4 {
                num_rows,
                packed_bins,
            } => {
                if row >= *num_rows {
                    return Err(ArborError::InvalidData {
                        context: CTX,
                        reason: format!("row index {row} out of bounds for num_rows={num_rows}"),
                    });
                }
                let &byte = packed_bins.get(row >> 1).ok_or_else(|| ArborError::InvalidData {
                    context: CTX,
                    reason: format!(
                        "corrupted DenseU4 column: byte index {} out of bounds for packed_bins len {}",
                        row >> 1,
                        packed_bins.len()
                    ),
                })?;
                Ok(u16::from((byte >> ((row & 1) << 2)) & 0x0F))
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
            Self::DenseU16 { bins } => {
                bins.get(row)
                    .copied()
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

    /// Slices rows `rows` from this column, preserving exact storage layout and alignment.
    ///
    /// Caller must pre-validate that `rows` is non-empty, `rows.len() <= u32::MAX`, and every
    /// index is strictly `< self.num_rows()`.
    pub(crate) fn slice_rows(&self, rows: &[u32], strictly_ascending: bool) -> Result<Self> {
        let m = rows.len();
        match self {
            Self::Trivial { .. } => Ok(Self::Trivial { num_rows: m }),
            Self::DenseU4 { packed_bins, .. } => {
                let src = packed_bins.as_slice();
                let mut dst = AlignedVec::<u8, 64>::try_zeroed(m.div_ceil(2))?;
                let dst_slice = dst.as_mut_slice();
                let mut i = 0usize;
                while i + 1 < m {
                    let r0 = rows[i] as usize;
                    let lo = (src[r0 >> 1] >> ((r0 & 1) << 2)) & 0x0F;
                    let r1 = rows[i + 1] as usize;
                    let hi = (src[r1 >> 1] >> ((r1 & 1) << 2)) & 0x0F;
                    dst_slice[i >> 1] = lo | (hi << 4);
                    i += 2;
                }
                if i < m {
                    let r0 = rows[i] as usize;
                    let lo = (src[r0 >> 1] >> ((r0 & 1) << 2)) & 0x0F;
                    dst_slice[i >> 1] = lo;
                }
                Ok(Self::DenseU4 {
                    num_rows: m,
                    packed_bins: dst,
                })
            }
            Self::DenseU8 { bins } => {
                let src = bins.as_slice();
                let mut dst = AlignedVec::<u8, 64>::try_with_capacity(m)?;
                for &r in rows {
                    dst.try_push(src[r as usize])?;
                }
                Ok(Self::DenseU8 { bins: dst })
            }
            Self::DenseU16 { bins } => {
                let src = bins.as_slice();
                let mut dst = AlignedVec::<u16, 64>::try_with_capacity(m)?;
                for &r in rows {
                    dst.try_push(src[r as usize])?;
                }
                Ok(Self::DenseU16 { bins: dst })
            }
            Self::SparseU8 {
                row_indices,
                bins,
                most_freq_bin,
                ..
            } => {
                let (dst_rows, dst_bins) = slice_sparse_column_entries(
                    row_indices.as_slice(),
                    bins.as_slice(),
                    rows,
                    strictly_ascending,
                )?;
                Ok(Self::SparseU8 {
                    num_rows: m,
                    row_indices: dst_rows,
                    bins: dst_bins,
                    most_freq_bin: *most_freq_bin,
                })
            }
            Self::SparseU16 {
                row_indices,
                bins,
                most_freq_bin,
                ..
            } => {
                let (dst_rows, dst_bins) = slice_sparse_column_entries(
                    row_indices.as_slice(),
                    bins.as_slice(),
                    rows,
                    strictly_ascending,
                )?;
                Ok(Self::SparseU16 {
                    num_rows: m,
                    row_indices: dst_rows,
                    bins: dst_bins,
                    most_freq_bin: *most_freq_bin,
                })
            }
        }
    }

    /// Returns exact allocated heap payload bytes (`capacity * size_of::<T>()`) across backing
    /// [`AlignedVec`] buffers (`0` for [`Self::Trivial`]).
    #[inline]
    pub fn memory_bytes(&self) -> usize {
        match self {
            Self::Trivial { .. } => 0,
            Self::DenseU4 { packed_bins, .. } => {
                packed_bins.capacity() * core::mem::size_of::<u8>()
            }
            Self::DenseU8 { bins } => bins.capacity() * core::mem::size_of::<u8>(),
            Self::DenseU16 { bins } => bins.capacity() * core::mem::size_of::<u16>(),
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
            Self::DenseU4 { packed_bins, .. } => packed_bins.len() * core::mem::size_of::<u8>(),
            Self::DenseU8 { bins } => bins.len() * core::mem::size_of::<u8>(),
            Self::DenseU16 { bins } => bins.len() * core::mem::size_of::<u16>(),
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

    /// Returns active column payload storage bytes (`0` for [`Self::Trivial`],
    /// `num_rows.div_ceil(2)` for [`Self::DenseU4`], `num_rows` for [`Self::DenseU8`],
    /// `2 * num_rows` for [`Self::DenseU16`], and exact non-default index+bin bytes for sparse).
    #[inline]
    pub fn storage_bytes(&self) -> usize {
        self.payload_bytes()
    }

    /// Borrows this column as a zero-copy [`PartitionColumn`] using the storage layout's maximum
    /// bin capacity (`1` for [`Self::Trivial`], `16` for [`Self::DenseU4`], `256` for
    /// [`Self::DenseU8`]/[`Self::SparseU8`], and `u16::MAX` for
    /// [`Self::DenseU16`]/[`Self::SparseU16`]).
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
            Self::DenseU4 {
                num_rows,
                packed_bins,
            } => PartitionColumn::DenseU4 {
                num_rows: *num_rows,
                packed_bins: packed_bins.as_slice(),
                num_bins: MAX_U4_BINS,
            },
            Self::DenseU8 { bins } => PartitionColumn::DenseU8 {
                bins: bins.as_slice(),
                num_bins: MAX_U8_BINS,
            },
            Self::DenseU16 { bins } => PartitionColumn::DenseU16 {
                bins: bins.as_slice(),
                num_bins: u16::MAX,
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
            Self::DenseU4 {
                num_rows,
                packed_bins,
            } => {
                validate_u4_num_bins(CTX, num_bins)?;
                let expected_bytes = num_rows.div_ceil(2);
                if packed_bins.len() != expected_bytes {
                    return Err(ArborError::ShapeMismatch {
                        context: CTX,
                        expected: expected_bytes,
                        actual: packed_bins.len(),
                    });
                }
                Ok(PartitionColumn::DenseU4 {
                    num_rows: *num_rows,
                    packed_bins: packed_bins.as_slice(),
                    num_bins,
                })
            }
            Self::DenseU8 { bins } => {
                validate_u8_num_bins(CTX, num_bins)?;
                Ok(PartitionColumn::DenseU8 {
                    bins: bins.as_slice(),
                    num_bins,
                })
            }
            Self::DenseU16 { bins } => {
                validate_u16_num_bins(CTX, num_bins)?;
                Ok(PartitionColumn::DenseU16 {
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
            Self::DenseU4 {
                num_rows,
                packed_bins,
            } => validate_dense_u4_packed(CTX, *num_rows, packed_bins.as_slice(), meta.num_bins),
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
            Self::DenseU16 { bins } => validate_dense_u16_bins(CTX, bins.as_slice(), meta.num_bins),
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
    DenseU4 {
        packed_bins: AlignedVec<u8, 64>,
    },
    DenseU8 {
        bins: AlignedVec<u8, 64>,
    },
    DenseU16 {
        bins: AlignedVec<u16, 64>,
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
/// [`FeatureColumn`] layout (`Trivial`, `DenseU4`, `DenseU8`, `DenseU16`, `SparseU8`, or
/// `SparseU16`) for a feature.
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
    /// 6-tier layout selection hierarchy:
    /// 1. `meta.is_trivial` (`num_bins == 1`) -> `Trivial` (0 backing bytes).
    /// 2. `meta.sparse_rate >= sparse_threshold && meta.num_bins <= 256` -> `SparseU8`.
    /// 3. `meta.sparse_rate >= sparse_threshold && meta.num_bins > 256` -> `SparseU16`.
    /// 4. `meta.num_bins <= 16` -> `DenseU4` (`0.5` bytes/row, pre-filled with `meta.most_freq_bin`
    ///    while preserving zero unused high nibble on odd `num_rows`).
    /// 5. `17 <= meta.num_bins <= 256` -> `DenseU8` (`1.0` byte/row, pre-filled with
    ///    `meta.most_freq_bin`).
    /// 6. `meta.num_bins > 256` -> `DenseU16` (`2.0` bytes/row, pre-filled with
    ///    `meta.most_freq_bin`).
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
        } else if meta.sparse_rate >= sparse_threshold && meta.num_bins <= MAX_U8_BINS {
            WriterStorage::SparseU8 {
                row_indices: AlignedVec::try_with_capacity(est_nnz)?,
                bins: AlignedVec::try_with_capacity(est_nnz)?,
                most_freq_bin: meta.most_freq_bin as u8,
            }
        } else if meta.sparse_rate >= sparse_threshold {
            WriterStorage::SparseU16 {
                row_indices: AlignedVec::try_with_capacity(est_nnz)?,
                bins: AlignedVec::try_with_capacity(est_nnz)?,
                most_freq_bin: meta.most_freq_bin,
            }
        } else if meta.num_bins <= MAX_U4_BINS {
            let mut packed_bins = AlignedVec::try_zeroed(num_rows.div_ceil(2))?;
            if meta.most_freq_bin != 0 {
                let mfb = meta.most_freq_bin as u8;
                let fill = mfb | (mfb << 4);
                packed_bins.as_mut_slice().fill(fill);
                if (num_rows & 1) == 1 {
                    packed_bins[num_rows >> 1] = mfb;
                }
            }
            WriterStorage::DenseU4 { packed_bins }
        } else if meta.num_bins <= MAX_U8_BINS {
            let mut bins = AlignedVec::try_zeroed(num_rows)?;
            if meta.most_freq_bin != 0 {
                bins.as_mut_slice().fill(meta.most_freq_bin as u8);
            }
            WriterStorage::DenseU8 { bins }
        } else {
            let mut bins = AlignedVec::try_zeroed(num_rows)?;
            if meta.most_freq_bin != 0 {
                bins.as_mut_slice().fill(meta.most_freq_bin);
            }
            WriterStorage::DenseU16 { bins }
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

    /// Returns `true` if this writer builds a [`FeatureColumn::DenseU4`] column.
    #[inline]
    pub const fn is_dense_u4(&self) -> bool {
        matches!(self.storage, WriterStorage::DenseU4 { .. })
    }

    /// Returns `true` if this writer builds a [`FeatureColumn::DenseU8`] column.
    #[inline]
    pub const fn is_dense_u8(&self) -> bool {
        matches!(self.storage, WriterStorage::DenseU8 { .. })
    }

    /// Returns `true` if this writer builds a [`FeatureColumn::DenseU16`] column.
    #[inline]
    pub const fn is_dense_u16(&self) -> bool {
        matches!(self.storage, WriterStorage::DenseU16 { .. })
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

    /// Borrows a mutable packed byte slice covering rows `[row_offset .. row_offset + len)` when
    /// backed by `DenseU4`.
    ///
    /// Requires `row_offset` to be even so no byte is shared with row `row_offset - 1`. Returns
    /// `Ok(None)` for non-`DenseU4` writers.
    pub fn dense_u4_packed_slice_mut(
        &mut self,
        row_offset: usize,
        len: usize,
    ) -> Result<Option<&mut [u8]>> {
        const CTX: &str = "ColumnChunkWriter::dense_u4_packed_slice_mut";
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
        if (row_offset & 1) != 0 {
            return Err(ArborError::InvalidData {
                context: CTX,
                reason: format!("DenseU4 packed slice requires even row_offset, got {row_offset}"),
            });
        }
        match &mut self.storage {
            WriterStorage::DenseU4 { packed_bins } => {
                let byte_start = row_offset >> 1;
                let byte_end = end.div_ceil(2);
                Ok(Some(&mut packed_bins.as_mut_slice()[byte_start..byte_end]))
            }
            WriterStorage::Trivial
            | WriterStorage::DenseU8 { .. }
            | WriterStorage::DenseU16 { .. }
            | WriterStorage::SparseU8 { .. }
            | WriterStorage::SparseU16 { .. } => Ok(None),
        }
    }

    /// Borrows the full packed byte buffer when backed by `DenseU4`.
    #[inline]
    pub(crate) fn dense_u4_packed_bytes_mut(&mut self) -> Option<&mut [u8]> {
        match &mut self.storage {
            WriterStorage::DenseU4 { packed_bins } => Some(packed_bins.as_mut_slice()),
            _ => None,
        }
    }

    /// Writes a single nibble into a `DenseU4` writer while preserving the sibling nibble.
    #[inline]
    pub(crate) fn set_dense_u4_row(&mut self, row: usize, bin: u8) -> Result<()> {
        const CTX: &str = "ColumnChunkWriter::set_dense_u4_row";
        if row >= self.num_rows {
            return Err(ArborError::InvalidData {
                context: CTX,
                reason: format!(
                    "row index {row} out of bounds for num_rows={}",
                    self.num_rows
                ),
            });
        }
        if u16::from(bin) >= self.meta.num_bins {
            return Err(ArborError::InvalidData {
                context: CTX,
                reason: format!(
                    "bin value {bin} at row {row} out of bounds for num_bins={}",
                    self.meta.num_bins
                ),
            });
        }
        if let WriterStorage::DenseU4 { packed_bins } = &mut self.storage {
            set_packed_u4_nibble(packed_bins.as_mut_slice(), row, bin);
        }
        Ok(())
    }

    /// Fills rows `[row_offset .. row_offset + len)` of a `DenseU4` writer with `bin`,
    /// preserving adjacent nibbles outside the target range (including the odd-tail `0` invariant).
    pub(crate) fn fill_dense_u4_range(
        &mut self,
        row_offset: usize,
        len: usize,
        bin: u8,
    ) -> Result<()> {
        const CTX: &str = "ColumnChunkWriter::fill_dense_u4_range";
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
        if u16::from(bin) >= self.meta.num_bins {
            return Err(ArborError::InvalidData {
                context: CTX,
                reason: format!(
                    "bin value {bin} out of bounds for num_bins={}",
                    self.meta.num_bins
                ),
            });
        }
        let WriterStorage::DenseU4 { packed_bins } = &mut self.storage else {
            return Ok(());
        };
        if len == 0 {
            return Ok(());
        }
        let dst = packed_bins.as_mut_slice();
        let mut cur = row_offset;
        if (cur & 1) == 1 {
            set_packed_u4_nibble(dst, cur, bin);
            cur += 1;
        }
        let even_end = end & !1;
        if cur < even_end {
            let fill = (bin & 0x0F) | ((bin & 0x0F) << 4);
            dst[cur >> 1..even_end >> 1].fill(fill);
            cur = even_end;
        }
        if cur < end {
            set_packed_u4_nibble(dst, cur, bin);
        }
        Ok(())
    }

    /// Borrows a mutable slice over rows `[row_offset .. row_offset + len)` when backed by
    /// `DenseU8`, enabling zero-buffer in-place quantization or `fill(default_bin)` + scatter.
    ///
    /// Returns `Ok(None)` for non-`DenseU8` writers.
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
            | WriterStorage::DenseU4 { .. }
            | WriterStorage::DenseU16 { .. }
            | WriterStorage::SparseU8 { .. }
            | WriterStorage::SparseU16 { .. } => Ok(None),
        }
    }

    /// Borrows a mutable slice over rows `[row_offset .. row_offset + len)` when backed by
    /// `DenseU16`, enabling zero-buffer in-place quantization or `fill(default_bin)` + scatter.
    ///
    /// Returns `Ok(None)` for non-`DenseU16` writers.
    pub fn dense_u16_slice_mut(
        &mut self,
        row_offset: usize,
        len: usize,
    ) -> Result<Option<&mut [u16]>> {
        const CTX: &str = "ColumnChunkWriter::dense_u16_slice_mut";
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
            WriterStorage::DenseU16 { bins } => Ok(Some(&mut bins.as_mut_slice()[row_offset..end])),
            WriterStorage::Trivial
            | WriterStorage::DenseU4 { .. }
            | WriterStorage::DenseU8 { .. }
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
            WriterStorage::DenseU4 { packed_bins } => {
                let dst = packed_bins.as_mut_slice();
                let mut idx = 0usize;
                let mut cur_row = row_offset;
                if !bins.is_empty() && (cur_row & 1) == 1 {
                    set_packed_u4_nibble(dst, cur_row, bins[0] as u8);
                    idx = 1;
                    cur_row += 1;
                }
                while idx + 1 < bins.len() {
                    let lo = (bins[idx] as u8) & 0x0F;
                    let hi = (bins[idx + 1] as u8) & 0x0F;
                    dst[cur_row >> 1] = lo | (hi << 4);
                    idx += 2;
                    cur_row += 2;
                }
                if idx < bins.len() {
                    set_packed_u4_nibble(dst, cur_row, bins[idx] as u8);
                }
                Ok(())
            }
            WriterStorage::DenseU8 { bins: dst } => {
                let slice = &mut dst.as_mut_slice()[row_offset..end];
                for (slot, &bin) in slice.iter_mut().zip(bins.iter()) {
                    *slot = bin as u8;
                }
                Ok(())
            }
            WriterStorage::DenseU16 { bins: dst } => {
                dst.as_mut_slice()[row_offset..end].copy_from_slice(bins);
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
            WriterStorage::DenseU4 { packed_bins } => {
                set_packed_u4_nibble(packed_bins.as_mut_slice(), row_usize, bin as u8);
                Ok(())
            }
            WriterStorage::DenseU8 { bins } => {
                bins[row_usize] = bin as u8;
                Ok(())
            }
            WriterStorage::DenseU16 { bins } => {
                bins[row_usize] = bin;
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
            WriterStorage::DenseU4 { packed_bins } => {
                let dst = packed_bins.as_mut_slice();
                for &(row, bin) in pairs {
                    set_packed_u4_nibble(dst, row as usize, bin as u8);
                }
                Ok(())
            }
            WriterStorage::DenseU8 { bins } => {
                for &(row, bin) in pairs {
                    bins[row as usize] = bin as u8;
                }
                Ok(())
            }
            WriterStorage::DenseU16 { bins } => {
                for &(row, bin) in pairs {
                    bins[row as usize] = bin;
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
            WriterStorage::DenseU4 { packed_bins } => {
                FeatureColumn::try_new_dense_u4(self.num_rows, packed_bins, self.meta.num_bins)
            }
            WriterStorage::DenseU8 { bins } => {
                FeatureColumn::try_new_dense_u8(bins, self.meta.num_bins)
            }
            WriterStorage::DenseU16 { bins } => {
                FeatureColumn::try_new_dense_u16(bins, self.meta.num_bins)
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

fn compact_sparse_pair<T>(
    mut row_indices: AlignedVec<u32, 64>,
    mut bins: AlignedVec<T, 64>,
) -> Result<(AlignedVec<u32, 64>, AlignedVec<T, 64>)> {
    if row_indices.is_empty() {
        return Ok((AlignedVec::new(), AlignedVec::new()));
    }
    if row_indices.capacity() > row_indices.len().saturating_mul(2) {
        row_indices.try_shrink_to_fit()?;
    }
    if bins.capacity() > bins.len().saturating_mul(2) {
        bins.try_shrink_to_fit()?;
    }
    Ok((row_indices, bins))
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
    fn column_chunk_writer_selects_storage_and_builds_all_six_variants() {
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
        assert!(w.dense_u4_packed_slice_mut(0, 10).unwrap().is_none());
        assert!(w.dense_u8_slice_mut(0, 10).unwrap().is_none());
        assert!(w.dense_u16_slice_mut(0, 10).unwrap().is_none());
        w.write_dense_slice(0, &[0, 0, 0]).unwrap();
        w.push_non_default(99, 0).unwrap();
        let col = w.finish().unwrap();
        assert_eq!(col, FeatureColumn::Trivial { num_rows: 100 });
        assert_eq!(col.memory_bytes(), 0);
        assert_eq!(col.storage_bytes(), 0);

        // 2. DenseU4 (`2..=16` bins, dense) preserving direct canonical bins without mfb -> 0 shift!
        let dense_u4_meta = FeatureColumnMeta {
            kind: FeatureKind::Numerical,
            num_bins: 8,
            default_bin: 4,
            most_freq_bin: 4,
            missing_bin: Some(7),
            has_missing: true,
            is_trivial: false,
            sparse_rate: 0.4,
        };
        let mut w = ColumnChunkWriter::try_new_for_meta(6, &dense_u4_meta, 0.7).unwrap();
        assert!(w.is_dense_u4());
        w.write_dense_slice(0, &[4, 0, 7]).unwrap();
        // Row 3 stays unwritten and inherits `most_freq_bin == 4` without manual pre-filling.
        w.push_non_default(4, 2).unwrap();
        w.extend_non_default(&[(5, 6)]).unwrap();
        let col = w.finish().unwrap();
        assert!(col.is_dense_u4());
        assert_eq!(col.storage_bytes(), 3);
        assert_eq!(col.memory_bytes(), 3);
        assert_eq!(col.bin_at(0).unwrap(), 4);
        assert_eq!(col.bin_at(1).unwrap(), 0);
        assert_eq!(col.bin_at(2).unwrap(), 7);
        assert_eq!(col.bin_at(3).unwrap(), 4);
        assert_eq!(col.bin_at(4).unwrap(), 2);
        assert_eq!(col.bin_at(5).unwrap(), 6);

        // 3. DenseU8 (`17..=256` bins, dense) preserving direct canonical bins.
        let dense_u8_meta = FeatureColumnMeta {
            kind: FeatureKind::Numerical,
            num_bins: 32,
            default_bin: 12,
            most_freq_bin: 12,
            missing_bin: Some(31),
            has_missing: true,
            is_trivial: false,
            sparse_rate: 0.4,
        };
        let mut w = ColumnChunkWriter::try_new_for_meta(6, &dense_u8_meta, 0.7).unwrap();
        assert!(w.is_dense_u8());
        w.write_dense_slice(0, &[12, 0, 31]).unwrap();
        w.push_non_default(4, 20).unwrap();
        w.extend_non_default(&[(5, 19)]).unwrap();
        let col = w.finish().unwrap();
        assert!(col.is_dense_u8());
        assert_eq!(col.storage_bytes(), 6);
        assert_eq!(col.bin_at(0).unwrap(), 12);
        assert_eq!(col.bin_at(1).unwrap(), 0);
        assert_eq!(col.bin_at(2).unwrap(), 31);
        assert_eq!(col.bin_at(3).unwrap(), 12);
        assert_eq!(col.bin_at(4).unwrap(), 20);
        assert_eq!(col.bin_at(5).unwrap(), 19);

        // 4. DenseU16 (`num_bins > 256` and `sparse_rate < sparse_threshold`).
        let dense_u16_meta = FeatureColumnMeta {
            kind: FeatureKind::Categorical { cardinality: 1000 },
            num_bins: 500,
            default_bin: 10,
            most_freq_bin: 10,
            missing_bin: Some(499),
            has_missing: true,
            is_trivial: false,
            sparse_rate: 0.25,
        };
        let mut w = ColumnChunkWriter::try_new_for_meta(8, &dense_u16_meta, 0.7).unwrap();
        assert!(w.is_dense_u16());
        w.write_dense_slice(0, &[10, 300, 10, 499]).unwrap();
        w.push_non_default(6, 0).unwrap();
        let col = w.finish().unwrap();
        assert!(col.is_dense_u16());
        assert_eq!(col.storage_bytes(), 16);
        assert_eq!(col.bin_at(0).unwrap(), 10);
        assert_eq!(col.bin_at(1).unwrap(), 300);
        assert_eq!(col.bin_at(3).unwrap(), 499);
        assert_eq!(col.bin_at(4).unwrap(), 10);
        assert_eq!(col.bin_at(6).unwrap(), 0);

        // 5. SparseU8 via ultra-sparse streaming chunks (`most_freq_bin != 0`).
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

        // 6. SparseU16 when `num_bins > 256` and `sparse_rate >= sparse_threshold`.
        let sparse_u16_meta = FeatureColumnMeta {
            kind: FeatureKind::Categorical { cardinality: 1000 },
            num_bins: 500,
            default_bin: 10,
            most_freq_bin: 10,
            missing_bin: Some(499),
            has_missing: true,
            is_trivial: false,
            sparse_rate: 0.75,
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

        // DenseU4 finish() catches corrupted nibble written via dense_u4_packed_slice_mut.
        let dense_u4_meta = sample_dense_meta(4, false);
        let mut dw4 = ColumnChunkWriter::try_new_for_meta(5, &dense_u4_meta, 0.7).unwrap();
        assert!(dw4.is_dense_u4());
        assert!(matches!(
            dw4.dense_u4_packed_slice_mut(1, 2),
            Err(ArborError::InvalidData { .. })
        ));
        dw4.dense_u4_packed_slice_mut(0, 5).unwrap().unwrap()[1] = 0x04;
        assert!(matches!(dw4.finish(), Err(ArborError::InvalidData { .. })));

        // DenseU8 finish() catches corrupted out-of-range bin written via dense_u8_slice_mut.
        let dense_u8_meta = sample_dense_meta(32, false);
        let mut dw = ColumnChunkWriter::try_new_for_meta(4, &dense_u8_meta, 0.7).unwrap();
        assert!(dw.is_dense_u8());
        assert!(matches!(
            dw.dense_u8_slice_mut(usize::MAX, 1),
            Err(ArborError::InvalidData { .. })
        ));
        dw.dense_u8_slice_mut(0, 4).unwrap().unwrap()[2] = 32;
        assert!(matches!(dw.finish(), Err(ArborError::InvalidData { .. })));

        // DenseU16 finish() catches corrupted out-of-range bin written via dense_u16_slice_mut.
        let dense_u16_meta = sample_dense_meta(300, false);
        let mut dw16 = ColumnChunkWriter::try_new_for_meta(4, &dense_u16_meta, 0.7).unwrap();
        assert!(dw16.is_dense_u16());
        dw16.dense_u16_slice_mut(0, 4).unwrap().unwrap()[3] = 300;
        assert!(matches!(dw16.finish(), Err(ArborError::InvalidData { .. })));
    }

    #[test]
    fn column_chunk_writers_support_safe_parallel_disjoint_column_writes() {
        let dense_u4_meta = sample_dense_meta(16, false);
        let dense_u8_meta = sample_dense_meta(32, false);
        let dense_u16_meta = sample_dense_meta(300, false);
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
            ColumnChunkWriter::try_new_for_meta(32, &dense_u4_meta, 0.7).unwrap(),
            ColumnChunkWriter::try_new_for_meta(32, &dense_u8_meta, 0.7).unwrap(),
            ColumnChunkWriter::try_new_for_meta(32, &dense_u16_meta, 0.7).unwrap(),
            ColumnChunkWriter::try_new_for_meta(32, &sparse_meta, 0.7).unwrap(),
        ];

        let (w0, rest) = writers.split_at_mut(1);
        let (w1, rest) = rest.split_at_mut(1);
        let (w2, w3) = rest.split_at_mut(1);
        std::thread::scope(|s| {
            s.spawn(|| {
                let dst = w0[0].dense_u4_packed_slice_mut(0, 32).unwrap().unwrap();
                for (pair, slot) in dst.iter_mut().enumerate() {
                    let lo = ((pair * 2) % 16) as u8;
                    let hi = ((pair * 2 + 1) % 16) as u8;
                    *slot = lo | (hi << 4);
                }
            });
            s.spawn(|| {
                let dst = w1[0].dense_u8_slice_mut(0, 32).unwrap().unwrap();
                for (i, slot) in dst.iter_mut().enumerate() {
                    *slot = (i % 32) as u8;
                }
            });
            s.spawn(|| {
                let dst = w2[0].dense_u16_slice_mut(0, 32).unwrap().unwrap();
                for (i, slot) in dst.iter_mut().enumerate() {
                    *slot = (i * 9) as u16;
                }
            });
            s.spawn(|| {
                w3[0]
                    .extend_non_default(&[(0, 1), (15, 2), (31, 15)])
                    .unwrap();
            });
        });

        let cols: Vec<FeatureColumn> = writers.into_iter().map(|w| w.finish().unwrap()).collect();
        assert!(cols[0].is_dense_u4());
        assert_eq!(cols[0].bin_at(17).unwrap(), 1);
        assert!(cols[1].is_dense_u8());
        assert_eq!(cols[1].bin_at(17).unwrap(), 17);
        assert!(cols[2].is_dense_u16());
        assert_eq!(cols[2].bin_at(31).unwrap(), 279);
        assert_eq!(cols[3].nnz(), 2);
        assert_eq!(cols[3].bin_at(0).unwrap(), 1);
        assert_eq!(cols[3].bin_at(15).unwrap(), 2);
        assert_eq!(cols[3].bin_at(31).unwrap(), 15);
    }

    #[test]
    fn column_chunk_writer_push_and_extend_are_representation_independent_for_nonzero_mfb() {
        let num_rows = 25; // odd row count exercises odd-tail zero high nibble on DenseU4 too!
        let meta_u4 = FeatureColumnMeta {
            kind: FeatureKind::Numerical,
            num_bins: 16,
            default_bin: 4,
            most_freq_bin: 4,
            missing_bin: Some(15),
            has_missing: true,
            is_trivial: false,
            sparse_rate: 0.75,
        };
        let meta_u8 = FeatureColumnMeta {
            kind: FeatureKind::Numerical,
            num_bins: 20,
            default_bin: 4,
            most_freq_bin: 4,
            missing_bin: Some(19),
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
            ColumnChunkWriter::try_new_for_meta(num_rows, &meta_u4, 0.50).unwrap();
        let mut w_dense_u4 = ColumnChunkWriter::try_new_for_meta(num_rows, &meta_u4, 0.99).unwrap();
        let mut w_dense_u8 = ColumnChunkWriter::try_new_for_meta(num_rows, &meta_u8, 0.99).unwrap();
        let mut w_dense_u16 =
            ColumnChunkWriter::try_new_for_meta(num_rows, &meta_u16, 0.99).unwrap();
        let mut w_sparse_u16 =
            ColumnChunkWriter::try_new_for_meta(num_rows, &meta_u16, 0.50).unwrap();

        assert!(w_sparse_u8.is_sparse());
        assert!(w_dense_u4.is_dense_u4());
        assert!(w_dense_u8.is_dense_u8());
        assert!(w_dense_u16.is_dense_u16());
        assert!(w_sparse_u16.is_sparse());

        // Identical polymorphic writes with ZERO manual pre-filling.
        for w in [
            &mut w_sparse_u8,
            &mut w_dense_u4,
            &mut w_dense_u8,
            &mut w_dense_u16,
            &mut w_sparse_u16,
        ] {
            w.push_non_default(0, 0).unwrap();
            w.push_non_default(3, 4).unwrap(); // explicit most_freq_bin
            w.push_non_default(7, 11).unwrap();
            w.extend_non_default(&[(10, 4), (14, 1), (19, 15), (23, 2)])
                .unwrap();
        }

        let col_sparse_u8 = w_sparse_u8.finish().unwrap();
        let col_dense_u4 = w_dense_u4.finish().unwrap();
        let col_dense_u8 = w_dense_u8.finish().unwrap();
        let col_dense_u16 = w_dense_u16.finish().unwrap();
        let col_sparse_u16 = w_sparse_u16.finish().unwrap();

        assert!(matches!(col_sparse_u8, FeatureColumn::SparseU8 { .. }));
        assert!(matches!(col_dense_u4, FeatureColumn::DenseU4 { .. }));
        assert!(matches!(col_dense_u8, FeatureColumn::DenseU8 { .. }));
        assert!(matches!(col_dense_u16, FeatureColumn::DenseU16 { .. }));
        assert!(matches!(col_sparse_u16, FeatureColumn::SparseU16 { .. }));
        assert_eq!(col_dense_u4.storage_bytes(), num_rows.div_ceil(2));
        assert_eq!(col_dense_u16.storage_bytes(), num_rows * 2);
        assert_eq!(col_sparse_u8.nnz(), 5);
        assert_eq!(col_sparse_u16.nnz(), 5);

        for row in 0..num_rows {
            let b_su8 = col_sparse_u8.bin_at(row).unwrap();
            let b_du4 = col_dense_u4.bin_at(row).unwrap();
            let b_du8 = col_dense_u8.bin_at(row).unwrap();
            let b_du16 = col_dense_u16.bin_at(row).unwrap();
            let b_su16 = col_sparse_u16.bin_at(row).unwrap();
            assert_eq!(b_du4, b_su8, "DenseU4 mismatch at row {row}");
            assert_eq!(b_du8, b_su8, "DenseU8 mismatch at row {row}");
            assert_eq!(b_du16, b_su8, "DenseU16 mismatch at row {row}");
            assert_eq!(b_su16, b_su8, "SparseU16 mismatch at row {row}");
        }
        // Unwritten rows (including odd tail row 24!) all carry `most_freq_bin == 4`.
        for unwritten in [1, 2, 3, 4, 5, 6, 8, 9, 10, 11, 15, 22, 24] {
            assert_eq!(col_dense_u4.bin_at(unwritten).unwrap(), 4);
            assert_eq!(col_dense_u8.bin_at(unwritten).unwrap(), 4);
            assert_eq!(col_dense_u16.bin_at(unwritten).unwrap(), 4);
        }
    }

    #[test]
    fn m4_t01_dense_u4_and_dense_u16_validation_odd_even_tails_and_layout_selection() {
        // 1. DenseU4 even & odd row counts, `most_freq_bin > 0` with `num_bins == 16` stays DenseU4
        //    with exact `0.5 B/row` (zero leaked aux buffer) and odd-tail high nibble == 0.
        for &n in &[1usize, 2, 3, 15, 16, 17, 127, 128, 129] {
            let meta16 = FeatureColumnMeta {
                kind: FeatureKind::Numerical,
                num_bins: 16,
                default_bin: 7,
                most_freq_bin: 7,
                missing_bin: Some(15),
                has_missing: true,
                is_trivial: false,
                sparse_rate: 0.35,
            };
            let mut w = ColumnChunkWriter::try_new_for_meta(n, &meta16, 0.7).unwrap();
            assert!(w.is_dense_u4(), "num_bins=16 mfb=7 must select DenseU4");
            let vals: Vec<u16> = (0..n).map(|r| ((r * 5 + 3) % 16) as u16).collect();
            // Write across an odd interior split when n > 1.
            let mid = n / 2;
            w.write_dense_slice(0, &vals[..mid]).unwrap();
            w.write_dense_slice(mid, &vals[mid..]).unwrap();
            let col = w.finish().unwrap();
            assert!(col.is_dense_u4());
            assert_eq!(col.num_rows(), n);
            assert_eq!(col.nnz(), n);
            assert_eq!(col.storage_bytes(), n.div_ceil(2));
            assert_eq!(col.memory_bytes(), n.div_ceil(2));
            if let FeatureColumn::DenseU4 { packed_bins, .. } = &col {
                assert!(packed_bins.as_ptr().addr().is_multiple_of(64));
                if n % 2 == 1 {
                    assert_eq!(
                        packed_bins[n / 2] >> 4,
                        0,
                        "odd-tail high nibble must be 0 for n={n}"
                    );
                }
            } else {
                panic!("expected DenseU4");
            }
            for (r, &expected) in vals.iter().enumerate() {
                assert_eq!(col.bin_at(r).unwrap(), expected, "n={n}, row={r}");
            }
            assert!(matches!(col.bin_at(n), Err(ArborError::InvalidData { .. })));
            assert!(col.validate_against_meta(n, &meta16).is_ok());
        }

        // 2. Boundary layout transitions: 16 -> DenseU4, 17 -> DenseU8, 257 & 1024 dense -> DenseU16
        //    vs sparse -> SparseU16.
        let m17 = sample_dense_meta(17, false);
        assert!(
            ColumnChunkWriter::try_new_for_meta(64, &m17, 0.7)
                .unwrap()
                .is_dense_u8()
        );
        for &nb in &[257u16, 1024] {
            let dense_m = sample_dense_meta(nb, false);
            let mut dw = ColumnChunkWriter::try_new_for_meta(65, &dense_m, 0.7).unwrap();
            assert!(dw.is_dense_u16());
            let vals: Vec<u16> = (0..65)
                .map(|r| ((r * 31) % usize::from(nb)) as u16)
                .collect();
            dw.write_dense_slice(0, &vals).unwrap();
            let col = dw.finish().unwrap();
            assert!(col.is_dense_u16());
            assert_eq!(col.storage_bytes(), 65 * 2);
            assert_eq!(col.memory_bytes(), 65 * 2);
            for (r, &expected) in vals.iter().enumerate() {
                assert_eq!(col.bin_at(r).unwrap(), expected);
            }
            if let FeatureColumn::DenseU16 { bins } = &col {
                assert!(bins.as_ptr().addr().is_multiple_of(64));
            }

            let mut sparse_m = dense_m;
            sparse_m.sparse_rate = 0.70;
            let sw = ColumnChunkWriter::try_new_for_meta(65, &sparse_m, 0.7).unwrap();
            assert!(sw.is_sparse());
            assert!(matches!(
                sw.finish().unwrap(),
                FeatureColumn::SparseU16 { .. }
            ));
        }

        // 3. Rejection of malformed DenseU4 & DenseU16 inputs.
        // Nonzero odd-tail high nibble rejected.
        let mut bad_tail = AlignedVec::<u8, 64>::try_zeroed(2).unwrap();
        bad_tail[0] = 0x21;
        bad_tail[1] = 0x10; // row 2 is 0, unused row 3 high nibble is 1!
        assert!(matches!(
            FeatureColumn::try_new_dense_u4(3, bad_tail, 16),
            Err(ArborError::InvalidData { .. })
        ));

        // Nibble >= num_bins rejected (both low and high nibble, and odd last nibble).
        let mut bad_lo = AlignedVec::<u8, 64>::try_zeroed(1).unwrap();
        bad_lo[0] = 0x05;
        assert!(matches!(
            FeatureColumn::try_new_dense_u4(2, bad_lo, 5),
            Err(ArborError::InvalidData { .. })
        ));
        let mut bad_hi = AlignedVec::<u8, 64>::try_zeroed(1).unwrap();
        bad_hi[0] = 0x50;
        assert!(matches!(
            FeatureColumn::try_new_dense_u4(2, bad_hi, 5),
            Err(ArborError::InvalidData { .. })
        ));
        let mut bad_odd_lo = AlignedVec::<u8, 64>::try_zeroed(2).unwrap();
        bad_odd_lo[1] = 0x07;
        assert!(matches!(
            FeatureColumn::try_new_dense_u4(3, bad_odd_lo, 7),
            Err(ArborError::InvalidData { .. })
        ));

        // Wrong packed_bins length -> ShapeMismatch; invalid num_bins -> InvalidData.
        let ok_buf = AlignedVec::<u8, 64>::try_zeroed(2).unwrap();
        assert!(matches!(
            FeatureColumn::try_new_dense_u4(5, ok_buf.clone(), 16),
            Err(ArborError::ShapeMismatch {
                expected: 3,
                actual: 2,
                ..
            })
        ));
        assert!(matches!(
            FeatureColumn::try_new_dense_u4(4, ok_buf.clone(), 0),
            Err(ArborError::InvalidData { .. })
        ));
        assert!(matches!(
            FeatureColumn::try_new_dense_u4(4, ok_buf, 17),
            Err(ArborError::InvalidData { .. })
        ));

        // DenseU16 rejects bin >= num_bins (including u16::MAX when num_bins == u16::MAX!).
        let mut bad_u16 = AlignedVec::<u16, 64>::try_zeroed(4).unwrap();
        bad_u16[2] = u16::MAX;
        assert!(matches!(
            FeatureColumn::try_new_dense_u16(bad_u16, u16::MAX),
            Err(ArborError::InvalidData { .. })
        ));
        assert!(matches!(
            FeatureColumn::try_new_dense_u16(AlignedVec::try_zeroed(4).unwrap(), 0),
            Err(ArborError::InvalidData { .. })
        ));
    }

    #[test]
    fn feature_column_as_partition_column_bridges_all_layouts() {
        let trivial = FeatureColumn::try_new_trivial(8).unwrap();
        let dense4 =
            FeatureColumn::try_new_dense_u4(8, AlignedVec::try_zeroed(4).unwrap(), 12).unwrap();
        let dense =
            FeatureColumn::try_new_dense_u8(AlignedVec::try_zeroed(8).unwrap(), 12).unwrap();
        let dense16 =
            FeatureColumn::try_new_dense_u16(AlignedVec::try_zeroed(8).unwrap(), 300).unwrap();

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

        let pd4 = dense4.as_partition_column();
        assert_eq!(pd4.num_rows(), 8);
        assert_eq!(pd4.num_bins(), 16);
        assert!(pd4.validate().is_ok());

        let pd = dense.as_partition_column();
        assert_eq!(pd.num_rows(), 8);
        assert_eq!(pd.num_bins(), 256);
        assert!(pd.validate().is_ok());

        let pd16 = dense16.as_partition_column();
        assert_eq!(pd16.num_rows(), 8);
        assert_eq!(pd16.num_bins(), u16::MAX);
        assert!(pd16.validate().is_ok());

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
            dense4.as_partition_column_with_bins(12).unwrap().num_bins(),
            12
        );
        assert!(matches!(
            dense4.as_partition_column_with_bins(17),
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
            dense16
                .as_partition_column_with_bins(300)
                .unwrap()
                .num_bins(),
            300
        );
        assert!(matches!(
            dense16.as_partition_column_with_bins(0),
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
