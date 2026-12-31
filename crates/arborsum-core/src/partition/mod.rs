//! Branchless scalar and runtime-dispatched AVX2/AVX-512 sample partitioning primitives.
//!
//! This module partitions contiguous [`crate::arena::DoubleIndexBuf`] leaf subranges
//! into left and right child subranges with zero heap allocations inside hot training loops:
//!
//! - [`NodeRange`]: Contiguous `[start .. start + len)` slice descriptor in `DoubleIndexBuf::active`.
//! - [`SplitKind`] and [`SplitDecision`]: Exact numerical threshold and categorical bitset split
//!   rules with explicit missing-bin routing.
//! - [`PartitionColumn`]: Zero-copy borrowed dense/sparse quantized column view.
//! - [`PartitionBackend`]: Runtime backend selector (`Auto`, `Scalar`, `Avx2`, `Avx512`).
//! - [`DataPartition`]: Reusable zero-allocation sample partitioner supporting both bit-exact
//!   thread-count-invariant (`deterministic = true`) and hybrid-locality fast parallel execution.

#![deny(unsafe_code)]

mod data_partition;
mod scalar;
#[cfg(target_arch = "x86_64")]
mod simd_x86;

use core::ops::Range;

use crate::error::{ArborError, Result};

pub use data_partition::{DataPartition, FeatureSplit};
#[allow(unused_imports)]
pub(crate) use data_partition::{
    ResolvedPartitionBackend, build_column_u8_lut, compress_block_dispatch, eval_block_dispatch,
    resolve_partition_backend,
};
#[allow(unused_imports)]
pub(crate) use scalar::DECISION_BLOCK_ROWS;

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

/// Window descriptor decoding one logical sub-feature inside an EFB `BundledColumn`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct BundledSubFeatureWindow {
    /// Total encoded bins in the parent bundle (`1 + sum(sub.num_bins - 1)`, `<= 65_535`).
    pub total_bundle_bins: u16,
    /// Inclusive starting encoded bin offset for this sub-feature (`>= 1`).
    pub bin_offset: u16,
    /// Logical bin count of this sub-feature (`>= 2`).
    pub num_bins: u16,
    /// Logical `most_freq_bin` omitted by bundle bin `0` (and by other sub-features' ranges).
    pub most_freq_bin: u16,
}

impl BundledSubFeatureWindow {
    /// Validates all structural invariants of this bundled sub-feature window against
    /// `max_bundle_bins` (`256` for 8-bit bundles, `65_535` for 16-bit bundles).
    pub fn validate(&self, max_bundle_bins: u16) -> Result<()> {
        const CTX: &str = "BundledSubFeatureWindow::validate";
        if max_bundle_bins < 2 {
            return Err(ArborError::InvalidData {
                context: CTX,
                reason: format!("max_bundle_bins must be >= 2, got {max_bundle_bins}"),
            });
        }
        if self.num_bins < 2 {
            return Err(ArborError::InvalidData {
                context: CTX,
                reason: format!("sub-feature num_bins must be >= 2, got {}", self.num_bins),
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
        if self.bin_offset == 0 {
            return Err(ArborError::InvalidData {
                context: CTX,
                reason: "bin_offset must be >= 1 (encoded bin 0 is reserved for omitted mfb)"
                    .to_string(),
            });
        }
        if self.total_bundle_bins < 2 || self.total_bundle_bins > max_bundle_bins {
            return Err(ArborError::InvalidData {
                context: CTX,
                reason: format!(
                    "total_bundle_bins ({}) must be in 2..={max_bundle_bins}",
                    self.total_bundle_bins
                ),
            });
        }
        let span = usize::from(self.num_bins - 1);
        let end = usize::from(self.bin_offset) + span;
        if end > usize::from(self.total_bundle_bins) {
            return Err(ArborError::InvalidData {
                context: CTX,
                reason: format!(
                    "sub-feature window [{}..{end}) exceeds total_bundle_bins={}",
                    self.bin_offset, self.total_bundle_bins
                ),
            });
        }
        Ok(())
    }

    /// Branchless `O(1)` decode of bundle-encoded bin `eb` (`0..total_bundle_bins`) to this
    /// sub-feature's canonical logical bin (`0..num_bins`).
    #[inline]
    pub const fn decode_bin(&self, eb: u16) -> u16 {
        let span = self.num_bins.saturating_sub(1);
        let rel = eb.wrapping_sub(self.bin_offset);
        if rel < span {
            rel + (rel >= self.most_freq_bin) as u16
        } else {
            self.most_freq_bin
        }
    }

    /// Pre-folds `decision` over all `0..total_bundle_bins` (`<= 256`) into a 256-bit `[u64; 4]` LUT.
    #[inline]
    pub(crate) fn build_u8_lut(&self, decision: &SplitDecision<'_>) -> [u64; 4] {
        let mut words = [0u64; 4];
        let limit = usize::from(self.total_bundle_bins.min(256));
        let mut eb = 0usize;
        while eb < limit {
            if decision.eval_bin(self.decode_bin(eb as u16)) {
                words[eb >> 6] |= 1u64 << (eb & 63);
            }
            eb += 1;
        }
        words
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
    /// Dense 4-bit nibble-packed column (`packed_bins.len() == num_rows.div_ceil(2)`, `1..=16` bins).
    DenseU4 {
        /// Logical number of rows.
        num_rows: usize,
        /// Packed nibbles: even row `2k` in low nibble, odd row `2k + 1` in high nibble.
        packed_bins: &'a [u8],
        /// Total number of discrete bins (`1..=16`).
        num_bins: u16,
    },
    /// Dense 1-byte-per-row column (`bins.len() == num_rows`, `1 <= num_bins <= 256`).
    DenseU8 {
        /// Direct canonical bin indices `0..num_bins` of length `num_rows`.
        bins: &'a [u8],
        /// Total number of discrete bins (`1..=256`).
        num_bins: u16,
    },
    /// Dense 2-byte-per-row column (`bins.len() == num_rows`, `1 <= num_bins <= 65_535`).
    DenseU16 {
        /// Direct canonical bin indices `0..num_bins` of length `num_rows`.
        bins: &'a [u16],
        /// Total number of discrete bins (`1..=65_535`).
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
    /// EFB dense 8-bit bundle decoded through `window`.
    BundledDenseU8 {
        /// Bundle-encoded bin values `0..window.total_bundle_bins` of length `num_rows`.
        bins: &'a [u8],
        /// Sub-feature decoding window.
        window: BundledSubFeatureWindow,
    },
    /// EFB sparse 8-bit bundle omitting bundle bin `0`, decoded through `window`.
    BundledSparseU8 {
        /// Logical number of rows.
        num_rows: usize,
        /// Strictly ascending row indices `0..num_rows` where encoded bundle bin != `0`.
        row_indices: &'a [u32],
        /// Encoded bundle bins in `1..window.total_bundle_bins`, aligned 1:1 with `row_indices`.
        bins: &'a [u8],
        /// Sub-feature decoding window.
        window: BundledSubFeatureWindow,
    },
    /// EFB dense 16-bit bundle decoded through `window`.
    BundledDenseU16 {
        /// Bundle-encoded bin values `0..window.total_bundle_bins` of length `num_rows`.
        bins: &'a [u16],
        /// Sub-feature decoding window.
        window: BundledSubFeatureWindow,
    },
    /// EFB sparse 16-bit bundle omitting bundle bin `0`, decoded through `window`.
    BundledSparseU16 {
        /// Logical number of rows.
        num_rows: usize,
        /// Strictly ascending row indices `0..num_rows` where encoded bundle bin != `0`.
        row_indices: &'a [u32],
        /// Encoded bundle bins in `1..window.total_bundle_bins`, aligned 1:1 with `row_indices`.
        bins: &'a [u16],
        /// Sub-feature decoding window.
        window: BundledSubFeatureWindow,
    },
}

impl PartitionColumn<'_> {
    /// Logical number of rows represented by this column.
    #[inline]
    pub const fn num_rows(&self) -> usize {
        match *self {
            Self::Trivial { num_rows }
            | Self::DenseU4 { num_rows, .. }
            | Self::SparseU8 { num_rows, .. }
            | Self::SparseU16 { num_rows, .. }
            | Self::BundledSparseU8 { num_rows, .. }
            | Self::BundledSparseU16 { num_rows, .. } => num_rows,
            Self::DenseU8 { bins, .. } | Self::BundledDenseU8 { bins, .. } => bins.len(),
            Self::DenseU16 { bins, .. } | Self::BundledDenseU16 { bins, .. } => bins.len(),
        }
    }

    /// Total number of discrete logical bins represented by this column.
    #[inline]
    pub const fn num_bins(&self) -> u16 {
        match *self {
            Self::Trivial { .. } => 1,
            Self::DenseU4 { num_bins, .. }
            | Self::DenseU8 { num_bins, .. }
            | Self::DenseU16 { num_bins, .. }
            | Self::SparseU8 { num_bins, .. }
            | Self::SparseU16 { num_bins, .. } => num_bins,
            Self::BundledDenseU8 { window, .. }
            | Self::BundledSparseU8 { window, .. }
            | Self::BundledDenseU16 { window, .. }
            | Self::BundledSparseU16 { window, .. } => window.num_bins,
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
            Self::DenseU4 {
                num_rows,
                packed_bins,
                num_bins,
            } => {
                if !(1..=16).contains(&num_bins) {
                    return Err(ArborError::InvalidData {
                        context: "PartitionColumn::DenseU4",
                        reason: format!("num_bins must be in 1..=16, got {num_bins}"),
                    });
                }
                let expected = num_rows.div_ceil(2);
                if packed_bins.len() != expected {
                    return Err(ArborError::ShapeMismatch {
                        context: "PartitionColumn::DenseU4",
                        expected,
                        actual: packed_bins.len(),
                    });
                }
                if (num_rows & 1) == 1 && (packed_bins[expected - 1] >> 4) != 0 {
                    return Err(ArborError::InvalidData {
                        context: "PartitionColumn::DenseU4",
                        reason: format!(
                            "odd-tail unused high nibble must be 0, got 0x{:02x}",
                            packed_bins[expected - 1]
                        ),
                    });
                }
                Ok(())
            }
            Self::DenseU8 { num_bins, .. } => {
                if !(1..=256).contains(&num_bins) {
                    return Err(ArborError::InvalidData {
                        context: "PartitionColumn::DenseU8",
                        reason: format!("num_bins must be in 1..=256, got {num_bins}"),
                    });
                }
                Ok(())
            }
            Self::DenseU16 { num_bins, .. } => {
                if num_bins == 0 {
                    return Err(ArborError::InvalidData {
                        context: "PartitionColumn::DenseU16",
                        reason: "num_bins must be >= 1".to_string(),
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
                validate_sparse_header_view(
                    "PartitionColumn::SparseU8",
                    num_rows,
                    row_indices,
                    bins.len(),
                )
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
                validate_sparse_header_view(
                    "PartitionColumn::SparseU16",
                    num_rows,
                    row_indices,
                    bins.len(),
                )
            }
            Self::BundledDenseU8 { window, .. } => window.validate(256),
            Self::BundledSparseU8 {
                num_rows,
                row_indices,
                bins,
                window,
            } => {
                window.validate(256)?;
                validate_sparse_header_view(
                    "PartitionColumn::BundledSparseU8",
                    num_rows,
                    row_indices,
                    bins.len(),
                )
            }
            Self::BundledDenseU16 { window, .. } => window.validate(u16::MAX),
            Self::BundledSparseU16 {
                num_rows,
                row_indices,
                bins,
                window,
            } => {
                window.validate(u16::MAX)?;
                validate_sparse_header_view(
                    "PartitionColumn::BundledSparseU16",
                    num_rows,
                    row_indices,
                    bins.len(),
                )
            }
        }
    }
}

#[inline]
fn validate_sparse_header_view(
    context: &'static str,
    num_rows: usize,
    row_indices: &[u32],
    bins_len: usize,
) -> Result<()> {
    if row_indices.len() != bins_len {
        return Err(ArborError::ShapeMismatch {
            context,
            expected: row_indices.len(),
            actual: bins_len,
        });
    }
    if row_indices.len() > num_rows {
        return Err(ArborError::InvalidData {
            context,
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
            context,
            reason: format!("sparse row index {last} out of bounds for num_rows={num_rows}"),
        });
    }
    Ok(())
}

/// Execution backend selector for sample partitioning kernels.
///
/// Production callers should use [`PartitionBackend::Auto`]. [`PartitionBackend::Scalar`],
/// [`PartitionBackend::Avx2`], and [`PartitionBackend::Avx512`] enable direct differential
/// testing and micro-benchmarking.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum PartitionBackend {
    /// Automatically dispatches `Avx512 -> Avx2 -> Scalar` on `x86_64`, falling back
    /// transparently to the safe scalar kernel otherwise.
    #[default]
    Auto,
    /// Forces the 100% safe branchless scalar reference kernel.
    Scalar,
    /// Explicitly requires the `x86_64` AVX2 8-wide LUT-compress kernel.
    ///
    /// Returns [`ArborError::InvalidConfig`] when invoked on targets/runtimes where
    /// [`is_avx2_available`] is `false`.
    Avx2,
    /// Explicitly requires the `x86_64` AVX-512 (`F+DQ+VL+BW`) 16-wide `vpcompressd` kernel.
    ///
    /// Returns [`ArborError::InvalidConfig`] when invoked on targets/runtimes where
    /// [`is_partition_avx512_available`] is `false`.
    Avx512,
}

/// Returns `true` when the runtime CPU supports AVX2.
#[inline]
pub fn is_avx2_available() -> bool {
    #[cfg(target_arch = "x86_64")]
    {
        std::arch::is_x86_feature_detected!("avx2")
    }
    #[cfg(not(target_arch = "x86_64"))]
    {
        false
    }
}

/// Returns `true` when the runtime CPU supports `avx512f + avx512dq + avx512vl + avx512bw`
/// required by the 16-wide `vpcompressd` sample partitioning kernels.
#[inline]
pub fn is_partition_avx512_available() -> bool {
    #[cfg(target_arch = "x86_64")]
    {
        std::arch::is_x86_feature_detected!("avx512f")
            && std::arch::is_x86_feature_detected!("avx512dq")
            && std::arch::is_x86_feature_detected!("avx512vl")
            && std::arch::is_x86_feature_detected!("avx512bw")
    }
    #[cfg(not(target_arch = "x86_64"))]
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

/// Zero-allocation atomic-packable evaluation error emitted inside parallel Pass-1 workers.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum PartitionEvalError {
    OobIndex(u32),
    InvalidBin { bin: u16, limit: u16 },
    ZeroBundledSparseBin(u32),
}

impl PartitionEvalError {
    pub(crate) const NO_ERROR_SENTINEL: u64 = u64::MAX;

    #[inline]
    pub(crate) const fn pack_u64(self) -> u64 {
        match self {
            Self::OobIndex(rid) => rid as u64,
            Self::InvalidBin { bin, limit } => (1u64 << 62) | ((limit as u64) << 16) | (bin as u64),
            Self::ZeroBundledSparseBin(rid) => (2u64 << 62) | (rid as u64),
        }
    }

    #[inline]
    pub(crate) const fn unpack_u64(raw: u64) -> Self {
        match raw >> 62 {
            0 => Self::OobIndex(raw as u32),
            1 => Self::InvalidBin {
                bin: (raw & 0xFFFF) as u16,
                limit: ((raw >> 16) & 0xFFFF) as u16,
            },
            _ => Self::ZeroBundledSparseBin(raw as u32),
        }
    }

    #[cold]
    #[inline(never)]
    pub(crate) fn into_arbor_error(self, num_rows: usize) -> ArborError {
        match self {
            Self::OobIndex(rid) => oob_index_error(rid, num_rows),
            Self::InvalidBin { bin, limit } => ArborError::InvalidData {
                context: "DataPartition",
                reason: format!("bin value {bin} out of bounds for num_bins={limit}"),
            },
            Self::ZeroBundledSparseBin(rid) => ArborError::InvalidData {
                context: "DataPartition",
                reason: format!(
                    "bundled sparse entry at row {rid} explicitly stores omitted bundle bin 0"
                ),
            },
        }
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

/// Counts `(n_left, n_right)` (`n_left + n_right == rows.len()`) for `rows` under `column` and
/// `decision` without allocating or mutating any index buffers.
///
/// Uses `left_bits` (`bit == 1` => LEFT, [`SplitDecision::eval_bin`] `== true` => LEFT) across
/// stack-only 512-row decision bitmaps (`eval_block_dispatch` + hardware `popcnt`) for dense
/// columns and `O(log nnz)` sorted windowing + merge for sparse columns.
pub fn count_split_indices(
    rows: &[u32],
    column: PartitionColumn<'_>,
    decision: SplitDecision<'_>,
    backend: PartitionBackend,
) -> Result<(usize, usize)> {
    let resolved = resolve_partition_backend(backend)?;
    column.validate()?;
    decision.validate(column.num_bins())?;
    if rows.is_empty() {
        return Ok((0, 0));
    }

    let num_rows = column.num_rows();
    let is_non_decreasing = scalar::scan_indices_bounds_and_sorted(rows, num_rows)?;

    match column {
        PartitionColumn::Trivial { .. } => {
            return Ok(if decision.eval_bin(0) {
                (rows.len(), 0)
            } else {
                (0, rows.len())
            });
        }
        PartitionColumn::SparseU8 {
            row_indices,
            bins,
            most_freq_bin,
            ..
        } if is_non_decreasing => {
            let mfb_goes_left = decision.eval_bin(u16::from(most_freq_bin));
            return scalar::count_sparse_sorted_scalar(
                rows,
                num_rows,
                row_indices,
                bins,
                mfb_goes_left,
                |_, b| Ok(decision.eval_bin(u16::from(b))),
            );
        }
        PartitionColumn::SparseU16 {
            row_indices,
            bins,
            most_freq_bin,
            ..
        } if is_non_decreasing => {
            let mfb_goes_left = decision.eval_bin(most_freq_bin);
            return scalar::count_sparse_sorted_scalar(
                rows,
                num_rows,
                row_indices,
                bins,
                mfb_goes_left,
                |_, b| Ok(decision.eval_bin(b)),
            );
        }
        PartitionColumn::BundledSparseU8 {
            row_indices,
            bins,
            window,
            ..
        } if is_non_decreasing => {
            let mfb_goes_left = decision.eval_bin(window.most_freq_bin);
            let limit = window.total_bundle_bins;
            let lut = window.build_u8_lut(&decision);
            return scalar::count_sparse_sorted_scalar(
                rows,
                num_rows,
                row_indices,
                bins,
                mfb_goes_left,
                |rid, eb| {
                    if eb == 0 {
                        return Err(PartitionEvalError::ZeroBundledSparseBin(rid));
                    }
                    if u16::from(eb) >= limit {
                        return Err(PartitionEvalError::InvalidBin {
                            bin: u16::from(eb),
                            limit,
                        });
                    }
                    Ok(((lut[(eb >> 6) as usize] >> (eb & 63)) & 1) != 0)
                },
            );
        }
        PartitionColumn::BundledSparseU16 {
            row_indices,
            bins,
            window,
            ..
        } if is_non_decreasing => {
            let mfb_goes_left = decision.eval_bin(window.most_freq_bin);
            let limit = window.total_bundle_bins;
            return scalar::count_sparse_sorted_scalar(
                rows,
                num_rows,
                row_indices,
                bins,
                mfb_goes_left,
                |rid, eb| {
                    if eb == 0 {
                        return Err(PartitionEvalError::ZeroBundledSparseBin(rid));
                    }
                    if eb >= limit {
                        return Err(PartitionEvalError::InvalidBin { bin: eb, limit });
                    }
                    Ok(decision.eval_bin(window.decode_bin(eb)))
                },
            );
        }
        _ => {}
    }

    let lut = build_column_u8_lut(column, decision);
    let mut total_left = 0usize;
    for chunk in rows.chunks(scalar::DECISION_BLOCK_ROWS) {
        let (_left_bits, block_left) = eval_block_dispatch(chunk, column, decision, &lut, resolved)
            .map_err(|e| e.into_arbor_error(num_rows))?;
        total_left += usize::from(block_left);
    }

    Ok((total_left, rows.len() - total_left))
}

/// Stably partitions `rows` into `out_left[..n_left]` and `out_right[..n_right]` according to
/// `column` and `decision` (`SplitDecision::eval_bin(bin) == true` => LEFT) with zero heap
/// allocations, returning `(n_left, n_right)`.
///
/// Preserves the exact relative input order of `rows` within both `out_left[..n_left]` and
/// `out_right[..n_right]`, and produces bit-identical output across `Scalar`, `Avx2`, and `Avx512`.
///
/// Requires `out_left.len() >= n_left` and `out_right.len() >= n_right`, returning
/// [`ArborError::ShapeMismatch`] if either slice is too short. Supports both single-pass
/// `len >= rows.len()` buffers and two-pass exact-sized `scratch.split_at_mut(n_left)` buffers
/// sized via [`count_split_indices`].
pub fn partition_indices_into(
    rows: &[u32],
    column: PartitionColumn<'_>,
    decision: SplitDecision<'_>,
    out_left: &mut [u32],
    out_right: &mut [u32],
    backend: PartitionBackend,
) -> Result<(usize, usize)> {
    const CTX: &str = "partition_indices_into";
    let resolved = resolve_partition_backend(backend)?;
    column.validate()?;
    decision.validate(column.num_bins())?;
    if rows.is_empty() {
        return Ok((0, 0));
    }

    let num_rows = column.num_rows();
    let is_non_decreasing = scalar::scan_indices_bounds_and_sorted(rows, num_rows)?;

    match column {
        PartitionColumn::Trivial { .. } => {
            if decision.eval_bin(0) {
                if out_left.len() < rows.len() {
                    return Err(ArborError::ShapeMismatch {
                        context: CTX,
                        expected: rows.len(),
                        actual: out_left.len(),
                    });
                }
                out_left[..rows.len()].copy_from_slice(rows);
                return Ok((rows.len(), 0));
            }
            if out_right.len() < rows.len() {
                return Err(ArborError::ShapeMismatch {
                    context: CTX,
                    expected: rows.len(),
                    actual: out_right.len(),
                });
            }
            out_right[..rows.len()].copy_from_slice(rows);
            return Ok((0, rows.len()));
        }
        PartitionColumn::SparseU8 {
            row_indices,
            bins,
            most_freq_bin,
            ..
        } if is_non_decreasing => {
            let mfb_goes_left = decision.eval_bin(u16::from(most_freq_bin));
            return scalar::partition_sparse_sorted_into_scalar(
                CTX,
                rows,
                num_rows,
                row_indices,
                bins,
                mfb_goes_left,
                |_, b| Ok(decision.eval_bin(u16::from(b))),
                out_left,
                out_right,
            );
        }
        PartitionColumn::SparseU16 {
            row_indices,
            bins,
            most_freq_bin,
            ..
        } if is_non_decreasing => {
            let mfb_goes_left = decision.eval_bin(most_freq_bin);
            return scalar::partition_sparse_sorted_into_scalar(
                CTX,
                rows,
                num_rows,
                row_indices,
                bins,
                mfb_goes_left,
                |_, b| Ok(decision.eval_bin(b)),
                out_left,
                out_right,
            );
        }
        PartitionColumn::BundledSparseU8 {
            row_indices,
            bins,
            window,
            ..
        } if is_non_decreasing => {
            let mfb_goes_left = decision.eval_bin(window.most_freq_bin);
            let limit = window.total_bundle_bins;
            let lut = window.build_u8_lut(&decision);
            return scalar::partition_sparse_sorted_into_scalar(
                CTX,
                rows,
                num_rows,
                row_indices,
                bins,
                mfb_goes_left,
                |rid, eb| {
                    if eb == 0 {
                        return Err(PartitionEvalError::ZeroBundledSparseBin(rid));
                    }
                    if u16::from(eb) >= limit {
                        return Err(PartitionEvalError::InvalidBin {
                            bin: u16::from(eb),
                            limit,
                        });
                    }
                    Ok(((lut[(eb >> 6) as usize] >> (eb & 63)) & 1) != 0)
                },
                out_left,
                out_right,
            );
        }
        PartitionColumn::BundledSparseU16 {
            row_indices,
            bins,
            window,
            ..
        } if is_non_decreasing => {
            let mfb_goes_left = decision.eval_bin(window.most_freq_bin);
            let limit = window.total_bundle_bins;
            return scalar::partition_sparse_sorted_into_scalar(
                CTX,
                rows,
                num_rows,
                row_indices,
                bins,
                mfb_goes_left,
                |rid, eb| {
                    if eb == 0 {
                        return Err(PartitionEvalError::ZeroBundledSparseBin(rid));
                    }
                    if eb >= limit {
                        return Err(PartitionEvalError::InvalidBin { bin: eb, limit });
                    }
                    Ok(decision.eval_bin(window.decode_bin(eb)))
                },
                out_left,
                out_right,
            );
        }
        _ => {}
    }

    let lut = build_column_u8_lut(column, decision);
    let mut cursor = ScatterCursor::new(out_left, out_right);
    for chunk in rows.chunks(scalar::DECISION_BLOCK_ROWS) {
        let (left_bits, block_left_u16) =
            eval_block_dispatch(chunk, column, decision, &lut, resolved)
                .map_err(|e| e.into_arbor_error(num_rows))?;
        let block_left = usize::from(block_left_u16);
        let block_right = chunk.len() - block_left;
        let need_left = cursor.n_left + block_left;
        if need_left > cursor.left_out.len() {
            return Err(ArborError::ShapeMismatch {
                context: CTX,
                expected: need_left,
                actual: cursor.left_out.len(),
            });
        }
        let need_right = cursor.n_right + block_right;
        if need_right > cursor.right_out.len() {
            return Err(ArborError::ShapeMismatch {
                context: CTX,
                expected: need_right,
                actual: cursor.right_out.len(),
            });
        }
        compress_block_dispatch(chunk, &left_bits, block_left, &mut cursor, resolved);
    }

    Ok((cursor.n_left, cursor.n_right))
}

#[cfg(test)]
mod standalone_tests {
    use super::*;

    #[test]
    fn standalone_count_and_partition_indices_miri_parity() {
        let mut backends = vec![PartitionBackend::Scalar];
        if is_avx2_available() {
            backends.push(PartitionBackend::Avx2);
        }
        if is_partition_avx512_available() {
            backends.push(PartitionBackend::Avx512);
        }

        let bins: Vec<u8> = (0..37).map(|i| (i * 3 % 11) as u8).collect();
        let col = PartitionColumn::DenseU8 {
            bins: &bins,
            num_bins: 11,
        };
        let dec = SplitDecision {
            kind: SplitKind::Numerical { threshold: 5 },
            missing_bin: Some(10),
            default_left: false,
        };
        let rows: Vec<u32> = (0..37u32).rev().collect();
        let (exp_l, exp_r): (Vec<u32>, Vec<u32>) = rows
            .iter()
            .copied()
            .partition(|&r| dec.eval_bin(u16::from(bins[r as usize])));

        for &bk in &backends {
            let (nl, nr) = count_split_indices(&rows, col, dec, bk).unwrap();
            assert_eq!((nl, nr), (exp_l.len(), exp_r.len()));

            let mut scratch = vec![0u32; rows.len()];
            let (l_out, r_out) = scratch.split_at_mut(nl);
            let (pl, pr) = partition_indices_into(&rows, col, dec, l_out, r_out, bk).unwrap();
            assert_eq!((pl, pr), (nl, nr));
            assert_eq!(l_out, exp_l.as_slice());
            assert_eq!(r_out, exp_r.as_slice());
        }
    }
}
