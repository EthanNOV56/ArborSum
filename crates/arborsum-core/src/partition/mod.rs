//! Branchless scalar and runtime-dispatched AVX2 sample partitioning primitives.
//!
//! This module partitions contiguous [`crate::arena::DoubleIndexBuf`] leaf subranges
//! into left and right child subranges with zero heap allocations inside hot training loops:
//!
//! - [`NodeRange`]: Contiguous `[start .. start + len)` slice descriptor in `DoubleIndexBuf::active`.
//! - [`SplitKind`] and [`SplitDecision`]: Exact numerical threshold and categorical bitset split
//!   rules with explicit missing-bin routing.
//! - [`PartitionColumn`]: Zero-copy borrowed dense/sparse quantized column view.
//! - [`PartitionBackend`]: Runtime backend selector (`Auto`, `Scalar`, `Avx2`).
//! - [`DataPartition`]: Reusable zero-allocation sample partitioner supporting both bit-exact
//!   thread-count-invariant (`deterministic = true`) and hybrid-locality fast parallel execution.

#![deny(unsafe_code)]

mod data_partition;
mod scalar;
#[cfg(target_arch = "x86_64")]
mod simd_x86;

use core::ops::Range;

use crate::error::{ArborError, Result};

pub use data_partition::DataPartition;

/// Contiguous `[start .. start + len)` node slice inside [`crate::arena::DoubleIndexBuf::active`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct NodeRange {
    /// Starting offset in [`crate::arena::DoubleIndexBuf::active`].
    pub start: usize,
    /// Number of sample indices belonging to this node.
    pub len: usize,
}

impl NodeRange {
    /// Constructs a new [`NodeRange`] covering `[start .. start + len)`.
    #[inline]
    pub const fn new(start: usize, len: usize) -> Self {
        Self { start, len }
    }

    /// Returns `true` when this node contains zero sample indices.
    #[inline]
    pub const fn is_empty(self) -> bool {
        self.len == 0
    }

    /// Returns the checked exclusive end offset `start + len`, or `None` on overflow.
    #[inline]
    pub const fn checked_end(self) -> Option<usize> {
        self.start.checked_add(self.len)
    }

    /// Returns the exclusive end offset `start + len`.
    #[inline]
    pub const fn end(self) -> usize {
        self.start + self.len
    }

    /// Converts this range into a standard `Range<usize>` (`start .. start + len`).
    #[inline]
    pub const fn as_range(self) -> Range<usize> {
        self.start..self.start + self.len
    }

    /// Validates that `start + len` does not overflow and fits within `num_rows`.
    #[inline]
    pub fn validate(self, num_rows: usize) -> Result<()> {
        let Some(end) = self.checked_end() else {
            return Err(ArborError::InvalidData {
                context: "NodeRange",
                reason: format!(
                    "range start={} len={} overflows usize",
                    self.start, self.len
                ),
            });
        };
        if end > num_rows {
            return Err(ArborError::InvalidData {
                context: "NodeRange",
                reason: format!(
                    "range {}..{} out of bounds for num_rows={num_rows}",
                    self.start, end
                ),
            });
        }
        Ok(())
    }
}

/// Non-missing bin routing rule.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum SplitKind<'a> {
    /// Numerical split: non-missing `bin <= threshold` goes LEFT, `bin > threshold` goes RIGHT.
    Numerical {
        /// Inclusive upper-bound bin index for the left child.
        threshold: u16,
    },
    /// Categorical bitset split: non-missing `bin` goes LEFT iff
    /// `(left_bitset[bin >> 6] >> (bin & 63)) & 1 == 1` (`false` if `(bin >> 6) >= left_bitset.len()`).
    CategoricalBitset {
        /// Packed 64-bit membership words for left-going bins.
        left_bitset: &'a [u64],
    },
}

/// Complete split decision including explicit missing-bin direction.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct SplitDecision<'a> {
    /// Threshold or categorical bitset rule for non-missing bins.
    pub kind: SplitKind<'a>,
    /// Dedicated missing bin (`Some(b)` if feature has missing values, else `None`).
    pub missing_bin: Option<u16>,
    /// Routing direction for `missing_bin` (`true` => LEFT, `false` => RIGHT).
    pub default_left: bool,
}

impl SplitDecision<'_> {
    /// Validates this split decision against a column with `num_bins` discrete bins (`>= 1`).
    pub fn validate(&self, num_bins: u16) -> Result<()> {
        if num_bins == 0 {
            return Err(ArborError::InvalidData {
                context: "SplitDecision::validate",
                reason: "num_bins must be >= 1".to_string(),
            });
        }
        if let Some(mb) = self.missing_bin
            && mb >= num_bins
        {
            return Err(ArborError::InvalidData {
                context: "SplitDecision::validate",
                reason: format!("missing_bin {mb} out of bounds for num_bins={num_bins}"),
            });
        }
        if let SplitKind::Numerical { threshold } = self.kind
            && threshold >= num_bins
        {
            return Err(ArborError::InvalidData {
                context: "SplitDecision::validate",
                reason: format!(
                    "numerical threshold {threshold} out of bounds for num_bins={num_bins}"
                ),
            });
        }
        Ok(())
    }

    /// Evaluates the exact routing direction for a canonical bin index (`true` => LEFT, `false` => RIGHT).
    #[inline]
    pub fn eval_bin(&self, bin: u16) -> bool {
        if self.missing_bin == Some(bin) {
            return self.default_left;
        }
        match self.kind {
            SplitKind::Numerical { threshold } => bin <= threshold,
            SplitKind::CategoricalBitset { left_bitset } => {
                let word_idx = (bin >> 6) as usize;
                let bit_idx = u32::from(bin & 63);
                left_bitset
                    .get(word_idx)
                    .is_some_and(|&w| ((w >> bit_idx) & 1) != 0)
            }
        }
    }

    /// Pre-folds this split decision (numerical or categorical, including missing-bin routing)
    /// into a 256-bit lookup table covering all `u8` bins (`0..=255`).
    #[inline]
    pub(crate) fn build_u8_lut(&self) -> [u64; 4] {
        let mut lut = match self.kind {
            SplitKind::Numerical { threshold } => {
                let th = usize::from(threshold.min(255));
                let mut words = [0u64; 4];
                let count = th + 1;
                let full_words = count / 64;
                let mut w = 0usize;
                while w < full_words {
                    words[w] = u64::MAX;
                    w += 1;
                }
                let rem = count % 64;
                if rem != 0 && w < 4 {
                    words[w] = (1u64 << rem) - 1;
                }
                words
            }
            SplitKind::CategoricalBitset { left_bitset } => [
                left_bitset.first().copied().unwrap_or(0),
                left_bitset.get(1).copied().unwrap_or(0),
                left_bitset.get(2).copied().unwrap_or(0),
                left_bitset.get(3).copied().unwrap_or(0),
            ],
        };

        if let Some(mb) = self.missing_bin
            && mb < 256
        {
            let word_idx = (mb >> 6) as usize;
            let bit = 1u64 << u32::from(mb & 63);
            if self.default_left {
                lut[word_idx] |= bit;
            } else {
                lut[word_idx] &= !bit;
            }
        }
        lut
    }
}

/// Zero-copy borrowed column view partitioned by [`DataPartition`].
#[derive(Clone, Copy, Debug)]
pub enum PartitionColumn<'a> {
    /// Degenerate 1-bin column (`bin == 0` for all `num_rows` rows, 0 backing bytes).
    Trivial {
        /// Logical number of rows.
        num_rows: usize,
    },
    /// Dense 1-byte-per-row column (`bins.len() == num_rows`, `1 <= num_bins <= 256`).
    DenseU8 {
        /// Direct canonical bin indices `0..num_bins` of length `num_rows`.
        bins: &'a [u8],
        /// Total number of discrete bins (`1..=256`).
        num_bins: u16,
    },
    /// Sparse 8-bit column omitting `most_freq_bin` (`row_indices` strictly ascending).
    SparseU8 {
        /// Logical number of rows.
        num_rows: usize,
        /// Total number of discrete bins (`1..=256`).
        num_bins: u16,
        /// Strictly ascending row indices `0..num_rows` where `bin != most_freq_bin`.
        row_indices: &'a [u32],
        /// Canonical bin values aligned 1:1 with `row_indices`.
        bins: &'a [u8],
        /// Implicit bin value for all omitted rows.
        most_freq_bin: u8,
    },
    /// Sparse 16-bit column omitting `most_freq_bin` (`row_indices` strictly ascending).
    SparseU16 {
        /// Logical number of rows.
        num_rows: usize,
        /// Total number of discrete bins (`1..=65535`).
        num_bins: u16,
        /// Strictly ascending row indices `0..num_rows` where `bin != most_freq_bin`.
        row_indices: &'a [u32],
        /// Canonical bin values aligned 1:1 with `row_indices`.
        bins: &'a [u16],
        /// Implicit bin value for all omitted rows.
        most_freq_bin: u16,
    },
}

impl PartitionColumn<'_> {
    /// Logical number of rows represented by this column.
    #[inline]
    pub const fn num_rows(&self) -> usize {
        match *self {
            Self::Trivial { num_rows }
            | Self::SparseU8 { num_rows, .. }
            | Self::SparseU16 { num_rows, .. } => num_rows,
            Self::DenseU8 { bins, .. } => bins.len(),
        }
    }

    /// Total number of discrete bins represented by this column.
    #[inline]
    pub const fn num_bins(&self) -> u16 {
        match *self {
            Self::Trivial { .. } => 1,
            Self::DenseU8 { num_bins, .. }
            | Self::SparseU8 { num_bins, .. }
            | Self::SparseU16 { num_bins, .. } => num_bins,
        }
    }

    /// Validates O(1) structural invariants of this column view.
    pub fn validate(&self) -> Result<()> {
        let num_rows = self.num_rows();
        if num_rows == 0 || u32::try_from(num_rows).is_err() {
            return Err(ArborError::InvalidData {
                context: "PartitionColumn",
                reason: format!("num_rows must be in 1..={}, got {num_rows}", u32::MAX),
            });
        }

        match *self {
            Self::Trivial { .. } => Ok(()),
            Self::DenseU8 { num_bins, .. } => {
                if !(1..=256).contains(&num_bins) {
                    return Err(ArborError::InvalidData {
                        context: "PartitionColumn::DenseU8",
                        reason: format!("num_bins must be in 1..=256, got {num_bins}"),
                    });
                }
                Ok(())
            }
            Self::SparseU8 {
                num_rows,
                num_bins,
                row_indices,
                bins,
                most_freq_bin,
            } => {
                if !(1..=256).contains(&num_bins) {
                    return Err(ArborError::InvalidData {
                        context: "PartitionColumn::SparseU8",
                        reason: format!("num_bins must be in 1..=256, got {num_bins}"),
                    });
                }
                if u16::from(most_freq_bin) >= num_bins {
                    return Err(ArborError::InvalidData {
                        context: "PartitionColumn::SparseU8",
                        reason: format!(
                            "most_freq_bin {most_freq_bin} out of bounds for num_bins={num_bins}"
                        ),
                    });
                }
                if row_indices.len() != bins.len() {
                    return Err(ArborError::ShapeMismatch {
                        context: "PartitionColumn::SparseU8",
                        expected: row_indices.len(),
                        actual: bins.len(),
                    });
                }
                if row_indices.len() > num_rows {
                    return Err(ArborError::InvalidData {
                        context: "PartitionColumn::SparseU8",
                        reason: format!(
                            "sparse entry count {} exceeds num_rows={num_rows}",
                            row_indices.len()
                        ),
                    });
                }
                if let Some(&last) = row_indices.last()
                    && (last as usize) >= num_rows
                {
                    return Err(ArborError::InvalidData {
                        context: "PartitionColumn::SparseU8",
                        reason: format!(
                            "sparse row index {last} out of bounds for num_rows={num_rows}"
                        ),
                    });
                }
                Ok(())
            }
            Self::SparseU16 {
                num_rows,
                num_bins,
                row_indices,
                bins,
                most_freq_bin,
            } => {
                if num_bins == 0 {
                    return Err(ArborError::InvalidData {
                        context: "PartitionColumn::SparseU16",
                        reason: "num_bins must be >= 1".to_string(),
                    });
                }
                if most_freq_bin >= num_bins {
                    return Err(ArborError::InvalidData {
                        context: "PartitionColumn::SparseU16",
                        reason: format!(
                            "most_freq_bin {most_freq_bin} out of bounds for num_bins={num_bins}"
                        ),
                    });
                }
                if row_indices.len() != bins.len() {
                    return Err(ArborError::ShapeMismatch {
                        context: "PartitionColumn::SparseU16",
                        expected: row_indices.len(),
                        actual: bins.len(),
                    });
                }
                if row_indices.len() > num_rows {
                    return Err(ArborError::InvalidData {
                        context: "PartitionColumn::SparseU16",
                        reason: format!(
                            "sparse entry count {} exceeds num_rows={num_rows}",
                            row_indices.len()
                        ),
                    });
                }
                if let Some(&last) = row_indices.last()
                    && (last as usize) >= num_rows
                {
                    return Err(ArborError::InvalidData {
                        context: "PartitionColumn::SparseU16",
                        reason: format!(
                            "sparse row index {last} out of bounds for num_rows={num_rows}"
                        ),
                    });
                }
                Ok(())
            }
        }
    }
}

/// Execution backend selector for sample partitioning kernels.
///
/// Production callers should use [`PartitionBackend::Auto`]. [`PartitionBackend::Scalar`] and
/// [`PartitionBackend::Avx2`] enable direct differential testing and micro-benchmarking.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum PartitionBackend {
    /// Automatically dispatches to the runtime AVX2 kernel on `x86_64` when supported
    /// (and not running under Miri), falling back transparently to the safe scalar kernel.
    #[default]
    Auto,
    /// Forces the 100% safe branchless scalar reference kernel.
    Scalar,
    /// Explicitly requires the `x86_64` AVX2 8-wide LUT-compress kernel.
    ///
    /// Returns [`ArborError::InvalidConfig`] when invoked on targets/runtimes where
    /// [`is_avx2_available`] is `false`.
    Avx2,
}

/// Returns `true` when the runtime CPU supports AVX2 and execution is not under Miri.
#[inline]
pub fn is_avx2_available() -> bool {
    #[cfg(all(target_arch = "x86_64", not(miri)))]
    {
        std::arch::is_x86_feature_detected!("avx2")
    }
    #[cfg(not(all(target_arch = "x86_64", not(miri))))]
    {
        false
    }
}

/// Constructs a structured out-of-bounds sample index error without panicking.
#[cold]
#[inline(never)]
pub(crate) fn oob_index_error(rid: u32, num_rows: usize) -> ArborError {
    ArborError::InvalidData {
        context: "DataPartition",
        reason: format!("sample index {rid} out of bounds for num_rows={num_rows}"),
    }
}

/// Mutable left/right scatter destination buffers and write cursors for Pass-2 block compression.
pub(crate) struct ScatterCursor<'a> {
    pub(crate) left_out: &'a mut [u32],
    pub(crate) n_left: usize,
    pub(crate) right_out: &'a mut [u32],
    pub(crate) n_right: usize,
}

impl<'a> ScatterCursor<'a> {
    #[inline]
    pub(crate) fn new(left_out: &'a mut [u32], right_out: &'a mut [u32]) -> Self {
        Self {
            left_out,
            n_left: 0,
            right_out,
            n_right: 0,
        }
    }
}
