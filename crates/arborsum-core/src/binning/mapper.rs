//! Numerically hardened per-feature bin mappers for numerical and categorical domains.

#![deny(unsafe_code)]

use core::ops::Index;

use crate::binning::math::{canonicalize_f64, safe_upper_bound_midpoint};
use crate::binning::reservoir::ReservoirSampler;
use crate::binning::streaming::{DEFAULT_STREAMING_BLOCK_ROWS, StreamingRowBlockBuilder};
use crate::config::{BinningConfig, DeterminismConfig};
use crate::dataset::{
    ColMajorView, CsrView, FloatElement, RowBlockView, RowMajorView, validate_finite_slice_f64,
};
use crate::error::{ArborError, Result};
use crate::parallel::ThreadPool;
use crate::types::FeatureKind;

/// Maximum observed category ID stored in an $O(1)$ dense lookup array (`2^16`).
const DENSE_CAT_LUT_LIMIT: u32 = 65_536;

/// Sentinel stored in [`CatLookupTable::Dense`] for unmapped category IDs.
///
/// Sound because [`BinningConfig::max_bin`] is `u16` (`<= 65_535`), so every valid bin
/// index satisfies `0 <= bin < num_bins <= 65_535` (`bin <= 65_534 < u16::MAX`).
const UNMAPPED_CAT_BIN: u16 = u16::MAX;

/// Classification of a validated training-time categorical floating-point value.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum CatSampleClass {
    /// `NaN` or finite negative integer (`< 0.0`, after `-0.0 -> +0.0` canonicalization).
    Missing,
    /// Exact category `0` (`+0.0` or `-0.0`).
    Zero,
    /// Valid positive integer category in `1..cardinality`.
    Positive(u32),
}

/// Validates a training-time categorical float value against `0..cardinality`.
///
/// Rejects `±inf` with [`ArborError::InvalidFloat`], and rejects fractional floats or
/// finite values `>= cardinality` with [`ArborError::InvalidData`].
#[inline]
pub(crate) fn validate_categorical_training_value(
    value: f64,
    cardinality: u32,
    context: &'static str,
    index: usize,
) -> Result<CatSampleClass> {
    if value.is_infinite() {
        return Err(ArborError::InvalidFloat {
            context,
            index,
            value,
        });
    }
    let v = canonicalize_f64(value);
    if v.is_nan() {
        return Ok(CatSampleClass::Missing);
    }
    if v.fract() != 0.0 {
        return Err(ArborError::InvalidData {
            context,
            reason: format!("categorical value at index {index} must be an integer, got {v}"),
        });
    }
    if v < 0.0 {
        return Ok(CatSampleClass::Missing);
    }
    if v >= f64::from(cardinality) {
        return Err(ArborError::InvalidData {
            context,
            reason: format!(
                "categorical value at index {index} out of range 0..{cardinality}: got {v}"
            ),
        });
    }
    let code = v as u32;
    if code == 0 {
        Ok(CatSampleClass::Zero)
    } else {
        Ok(CatSampleClass::Positive(code))
    }
}

/// Pre-validated global and reservoir sample summary for fitting a numerical [`BinMapper`].
#[derive(Debug)]
pub(crate) struct NumericalSampleStats<'a> {
    pub(crate) total_rows: usize,
    pub(crate) global_nan_count: usize,
    pub(crate) sampled_rows: usize,
    pub(crate) sampled_nan_count: usize,
    pub(crate) sampled_zero_count: usize,
    pub(crate) sampled_non_zero: &'a mut [f64],
}

/// Global distinct-category coverage summary across the full input stream.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum GlobalCatCoverage {
    /// Every row in the dataset was included in the sample (no subsampling).
    Complete,
    /// Exact count of distinct valid categories observed across all `total_rows`.
    ExactCount(usize),
    /// More than `config.max_bin` distinct valid categories occurred globally.
    Overflowed,
}

/// Pre-validated global and reservoir sample summary for fitting a categorical [`BinMapper`].
#[derive(Debug)]
pub(crate) struct CategoricalSampleStats<'a> {
    pub(crate) cardinality: u32,
    pub(crate) total_rows: usize,
    pub(crate) global_missing_count: usize,
    pub(crate) sampled_rows: usize,
    pub(crate) sampled_missing_count: usize,
    pub(crate) sampled_zero_count: usize,
    pub(crate) sampled_non_zero_cats: &'a mut [u32],
    pub(crate) global_coverage: GlobalCatCoverage,
}

/// Validates a `FeatureKind` domain specification (rejecting categorical `cardinality == 0`).
#[inline]
pub(crate) fn validate_feature_kind(kind: FeatureKind) -> Result<()> {
    if let FeatureKind::Categorical { cardinality: 0 } = kind {
        return Err(ArborError::InvalidConfig {
            field: "cardinality",
            reason: "categorical cardinality must be >= 1, got 0".to_string(),
        });
    }
    Ok(())
}

/// Result of mapping a raw feature value through a [`BinMapper`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum BinLookup {
    /// Maps directly to an allocated bin index in `0..num_bins`
    /// (including `NaN` when `missing_bin == Some(b)`, which returns `BinLookup::Bin(b)`).
    Bin(u16),
    /// Value is missing (`NaN`, or negative/unseen category at inference) on a feature
    /// that had zero missing values during training (`missing_bin == None`).
    ///
    /// Inference routes this sample via the tree split's `default_left` flag rather than
    /// silently coercing `NaN` to `0.0`.
    UnseenMissing,
}

#[inline]
fn f64_eq_with_nan(a: f64, b: f64) -> bool {
    (a.is_nan() && b.is_nan()) || a == b
}

/// Crate-internal pre-unwrapped numerical mapper view eliminating per-cell enum dispatch in Pass 2.
#[derive(Clone, Copy)]
pub(crate) struct NumericalFastMapper<'a> {
    pub upper_bounds: &'a [f64],
    pub missing_bin: Option<u16>,
    pub is_trivial: bool,
}

impl NumericalFastMapper<'_> {
    #[inline]
    pub(crate) fn value_to_bin_training(self, value: f64, index: usize) -> Result<u16> {
        if value.is_infinite() {
            return Err(ArborError::InvalidFloat {
                context: "BinMapper::value_to_bin_training",
                index,
                value,
            });
        }
        if value.is_nan() {
            return self.missing_bin.ok_or_else(|| ArborError::InvalidData {
                context: "BinMapper::value_to_bin_training",
                reason: format!(
                    "encountered NaN at index {index} on feature fitted without missing_bin"
                ),
            });
        }
        if self.is_trivial {
            return Ok(0);
        }
        let v = canonicalize_f64(value);
        Ok(self.upper_bounds.partition_point(|&ub| ub < v) as u16)
    }
}

/// Fitted value-to-bin quantizer for a numerical feature.
#[derive(Clone, Debug)]
pub struct NumericalBinMapper {
    /// Strictly increasing upper bounds of non-missing bins; last entry is `f64::INFINITY`
    /// (empty `Vec` only when the training column was 100% `NaN`).
    upper_bounds: Vec<f64>,
    /// Minimum observed finite value (`f64::NAN` if 100% `NaN` or no finite value sampled).
    min_value: f64,
    /// Maximum observed finite value (`f64::NAN` if 100% `NaN` or no finite value sampled).
    max_value: f64,
}

impl PartialEq for NumericalBinMapper {
    fn eq(&self, other: &Self) -> bool {
        self.upper_bounds == other.upper_bounds
            && f64_eq_with_nan(self.min_value, other.min_value)
            && f64_eq_with_nan(self.max_value, other.max_value)
    }
}

impl NumericalBinMapper {
    /// Strictly increasing upper bounds for non-missing bins (ending with `f64::INFINITY`,
    /// or empty for an all-`NaN` column).
    #[inline]
    pub fn upper_bounds(&self) -> &[f64] {
        &self.upper_bounds
    }

    /// Minimum observed finite training value (`f64::NAN` if no finite value was sampled).
    #[inline]
    pub fn min_value(&self) -> f64 {
        self.min_value
    }

    /// Maximum observed finite training value (`f64::NAN` if no finite value was sampled).
    #[inline]
    pub fn max_value(&self) -> f64 {
        self.max_value
    }
}

/// Compact deterministic category-to-bin lookup table (zero `HashMap` nondeterminism).
#[derive(Clone, Debug, PartialEq, Eq)]
enum CatLookupTable {
    /// $O(1)$ direct array lookup when `max_observed_cat < 65_536`; unmapped entries hold `u16::MAX`.
    Dense(Vec<u16>),
    /// Sorted `(category_id, bin_id)` table binary-searched in $O(\log K)$ when `max_observed_cat >= 65_536`.
    SparseSorted(Vec<(u32, u16)>),
}

impl CatLookupTable {
    fn from_bin_to_category(bin_to_category: &[u32]) -> Self {
        let Some(&max_cat) = bin_to_category.iter().max() else {
            return Self::Dense(Vec::new());
        };
        if max_cat < DENSE_CAT_LUT_LIMIT {
            let mut table = vec![UNMAPPED_CAT_BIN; (max_cat as usize) + 1];
            for (bin, &cat) in bin_to_category.iter().enumerate() {
                let bin_u16 = bin as u16;
                debug_assert!(bin_u16 != UNMAPPED_CAT_BIN);
                table[cat as usize] = bin_u16;
            }
            Self::Dense(table)
        } else {
            let mut pairs: Vec<(u32, u16)> = bin_to_category
                .iter()
                .enumerate()
                .map(|(bin, &cat)| (cat, bin as u16))
                .collect();
            pairs.sort_unstable_by_key(|&(cat, _)| cat);
            Self::SparseSorted(pairs)
        }
    }

    fn try_from_validated_categories(
        bin_to_category: &[u32],
        cardinality: u32,
        context: &'static str,
    ) -> Result<Self> {
        let mut max_cat = 0u32;
        for (bin, &cat) in bin_to_category.iter().enumerate() {
            if cat >= cardinality {
                return Err(ArborError::InvalidData {
                    context,
                    reason: format!(
                        "bin_to_category[{bin}] ({cat}) out of bounds for cardinality {cardinality}"
                    ),
                });
            }
            if cat > max_cat {
                max_cat = cat;
            }
        }
        if bin_to_category.is_empty() {
            return Ok(Self::Dense(Vec::new()));
        }
        if max_cat < DENSE_CAT_LUT_LIMIT {
            let mut table = vec![UNMAPPED_CAT_BIN; (max_cat as usize) + 1];
            for (bin, &cat) in bin_to_category.iter().enumerate() {
                let slot = &mut table[cat as usize];
                if *slot != UNMAPPED_CAT_BIN {
                    return Err(ArborError::InvalidData {
                        context,
                        reason: format!(
                            "duplicate category ID {cat} at bin {bin} (already mapped to bin {})",
                            *slot
                        ),
                    });
                }
                let bin_u16 = bin as u16;
                debug_assert!(bin_u16 != UNMAPPED_CAT_BIN);
                *slot = bin_u16;
            }
            Ok(Self::Dense(table))
        } else {
            let mut pairs: Vec<(u32, u16)> = bin_to_category
                .iter()
                .enumerate()
                .map(|(bin, &cat)| (cat, bin as u16))
                .collect();
            pairs.sort_unstable_by_key(|&(cat, _)| cat);
            for w in pairs.windows(2) {
                if w[0].0 == w[1].0 {
                    return Err(ArborError::InvalidData {
                        context,
                        reason: format!(
                            "duplicate category ID {} mapped to bins {} and {}",
                            w[0].0, w[0].1, w[1].1
                        ),
                    });
                }
            }
            Ok(Self::SparseSorted(pairs))
        }
    }

    #[inline]
    fn get(&self, category: u32) -> Option<u16> {
        match self {
            Self::Dense(table) => table
                .get(category as usize)
                .copied()
                .filter(|&bin| bin != UNMAPPED_CAT_BIN),
            Self::SparseSorted(pairs) => pairs
                .binary_search_by_key(&category, |&(cat, _)| cat)
                .ok()
                .map(|idx| pairs[idx].1),
        }
    }

    #[inline]
    fn is_sparse(&self) -> bool {
        matches!(self, Self::SparseSorted(_))
    }
}

/// Fitted value-to-bin quantizer for an integer-coded categorical feature (`0..cardinality`).
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct CategoricalBinMapper {
    cardinality: u32,
    /// Maps non-missing bin index `b in 0..bin_to_category.len()` back to original category ID.
    bin_to_category: Vec<u32>,
    lookup: CatLookupTable,
}

impl CategoricalBinMapper {
    /// Declared upper bound on valid integer category IDs (`0..cardinality`).
    #[inline]
    pub fn cardinality(&self) -> u32 {
        self.cardinality
    }

    /// Mapping from non-missing bin index `0..len` back to original category ID.
    #[inline]
    pub fn bin_to_category(&self) -> &[u32] {
        &self.bin_to_category
    }

    /// Looks up the assigned non-missing bin for `category`, returning `None` if unmapped.
    #[inline]
    pub fn lookup_category(&self, category: u32) -> Option<u16> {
        self.lookup.get(category)
    }

    /// Returns `true` when this mapper uses the sparse binary-search lookup table
    /// (`max_observed_cat >= 65_536`).
    #[inline]
    pub fn is_sparse_lookup(&self) -> bool {
        self.lookup.is_sparse()
    }
}

/// Domain-specific mapper payload inside [`BinMapper`].
#[derive(Clone, Debug, PartialEq)]
pub enum BinMapperKind {
    /// Continuous / ordinal numerical feature quantizer.
    Numerical(NumericalBinMapper),
    /// Unordered categorical feature quantizer.
    Categorical(CategoricalBinMapper),
}

/// Numerically hardened per-feature bin mapper.
///
/// Upholds the universal bin numbering invariant across both numerical and categorical
/// features:
/// - `1 <= num_bins <= config.max_bin` (`num_bins == 1` iff `is_trivial == true`).
/// - Non-missing domain bins occupy contiguous indices `0..num_non_missing_bins`.
/// - When `has_missing == true`, `missing_bin == Some(num_bins - 1)` is always the final bin.
#[derive(Clone, Debug, PartialEq)]
pub struct BinMapper {
    feature_kind: FeatureKind,
    num_bins: u16,
    default_bin: u16,
    most_freq_bin: u16,
    missing_bin: Option<u16>,
    has_missing: bool,
    is_trivial: bool,
    sparse_rate: f64,
    inner: BinMapperKind,
}

impl BinMapper {
    /// Reconstructs and validates a numerical [`BinMapper`] from serialized fields.
    ///
    /// Rejects invalid bin counts, out-of-range bin indices, inconsistent `is_trivial` flags,
    /// out-of-range or non-finite `sparse_rate`, non-finite or non-increasing interior
    /// `upper_bounds`, missing `+inf` terminal bound, `±inf` min/max values, or inconsistent
    /// `(min_value, max_value)` pairs.
    #[allow(clippy::too_many_arguments)]
    pub fn try_from_numerical_parts(
        num_bins: u16,
        default_bin: u16,
        most_freq_bin: u16,
        has_missing: bool,
        is_trivial: bool,
        sparse_rate: f64,
        mut upper_bounds: Vec<f64>,
        min_value: f64,
        max_value: f64,
    ) -> Result<Self> {
        const CTX: &str = "BinMapper::try_from_numerical_parts";
        let (missing_bin, expected_non_missing, sparse_rate) = validate_common_mapper_parts(
            CTX,
            num_bins,
            default_bin,
            most_freq_bin,
            has_missing,
            is_trivial,
            sparse_rate,
        )?;

        if upper_bounds.len() != expected_non_missing {
            return Err(ArborError::InvalidData {
                context: CTX,
                reason: format!(
                    "upper_bounds length mismatch: expected {expected_non_missing}, got {}",
                    upper_bounds.len()
                ),
            });
        }

        if let Some((last, interior)) = upper_bounds.split_last_mut() {
            validate_finite_slice_f64("BinMapper::upper_bounds", interior)?;
            for ub in interior.iter_mut() {
                *ub = canonicalize_f64(*ub);
            }
            for idx in 1..interior.len() {
                if interior[idx - 1] >= interior[idx] {
                    return Err(ArborError::InvalidData {
                        context: CTX,
                        reason: format!(
                            "upper_bounds must be strictly increasing at index {idx}: {} >= {}",
                            interior[idx - 1],
                            interior[idx]
                        ),
                    });
                }
            }
            if *last != f64::INFINITY {
                return Err(ArborError::InvalidData {
                    context: CTX,
                    reason: format!("final upper_bound must be +inf, got {}", *last),
                });
            }
        }

        if min_value.is_infinite() {
            return Err(ArborError::InvalidFloat {
                context: "BinMapper::min_value",
                index: 0,
                value: min_value,
            });
        }
        if max_value.is_infinite() {
            return Err(ArborError::InvalidFloat {
                context: "BinMapper::max_value",
                index: 1,
                value: max_value,
            });
        }
        let min_value = canonicalize_f64(min_value);
        let max_value = canonicalize_f64(max_value);
        let both_nan = min_value.is_nan() && max_value.is_nan();
        let both_finite_ordered = !upper_bounds.is_empty()
            && min_value.is_finite()
            && max_value.is_finite()
            && min_value <= max_value;
        if !(both_nan || both_finite_ordered) {
            return Err(ArborError::InvalidData {
                context: CTX,
                reason: format!(
                    "invalid (min_value, max_value) pair ({min_value}, {max_value}) for {} non-missing bins",
                    upper_bounds.len()
                ),
            });
        }

        Ok(Self {
            feature_kind: FeatureKind::Numerical,
            num_bins,
            default_bin,
            most_freq_bin,
            missing_bin,
            has_missing,
            is_trivial,
            sparse_rate,
            inner: BinMapperKind::Numerical(NumericalBinMapper {
                upper_bounds,
                min_value,
                max_value,
            }),
        })
    }

    /// Reconstructs and validates a categorical [`BinMapper`] from serialized fields.
    ///
    /// Rejects `cardinality == 0`, invalid bin counts or indices, inconsistent `is_trivial`
    /// flags, invalid `sparse_rate`, mismatched `bin_to_category` length, out-of-range
    /// category IDs (`>= cardinality`), or duplicate category IDs.
    #[allow(clippy::too_many_arguments)]
    pub fn try_from_categorical_parts(
        cardinality: u32,
        num_bins: u16,
        default_bin: u16,
        most_freq_bin: u16,
        has_missing: bool,
        is_trivial: bool,
        sparse_rate: f64,
        bin_to_category: Vec<u32>,
    ) -> Result<Self> {
        const CTX: &str = "BinMapper::try_from_categorical_parts";
        if cardinality == 0 {
            return Err(ArborError::InvalidData {
                context: CTX,
                reason: "categorical cardinality must be >= 1, got 0".to_string(),
            });
        }
        let (missing_bin, expected_non_missing, sparse_rate) = validate_common_mapper_parts(
            CTX,
            num_bins,
            default_bin,
            most_freq_bin,
            has_missing,
            is_trivial,
            sparse_rate,
        )?;
        if bin_to_category.len() != expected_non_missing {
            return Err(ArborError::InvalidData {
                context: CTX,
                reason: format!(
                    "bin_to_category length mismatch: expected {expected_non_missing}, got {}",
                    bin_to_category.len()
                ),
            });
        }
        let lookup =
            CatLookupTable::try_from_validated_categories(&bin_to_category, cardinality, CTX)?;

        Ok(Self {
            feature_kind: FeatureKind::Categorical { cardinality },
            num_bins,
            default_bin,
            most_freq_bin,
            missing_bin,
            has_missing,
            is_trivial,
            sparse_rate,
            inner: BinMapperKind::Categorical(CategoricalBinMapper {
                cardinality,
                bin_to_category,
                lookup,
            }),
        })
    }

    /// Logical feature domain (`Numerical` or `Categorical { cardinality }`).
    #[inline]
    pub fn feature_kind(&self) -> FeatureKind {
        self.feature_kind
    }

    /// Total number of allocated bins (`>= 1`).
    #[inline]
    pub fn num_bins(&self) -> u16 {
        self.num_bins
    }

    /// Number of non-missing domain bins (`num_bins - u16::from(has_missing)`).
    #[inline]
    pub fn num_non_missing_bins(&self) -> u16 {
        self.num_bins - u16::from(self.has_missing)
    }

    /// Bin index corresponding to numeric `0.0` (or `0` when trivial / unmapped non-missing
    /// categorical with zero `0.0` entries).
    #[inline]
    pub fn default_bin(&self) -> u16 {
        self.default_bin
    }

    /// Most frequent bin index (omitted in sparse column representations).
    #[inline]
    pub fn most_freq_bin(&self) -> u16 {
        self.most_freq_bin
    }

    /// Dedicated missing bin (`Some(num_bins - 1)` iff `has_missing`, else `None`).
    #[inline]
    pub fn missing_bin(&self) -> Option<u16> {
        self.missing_bin
    }

    /// Returns `true` if a dedicated missing/other bin is allocated.
    #[inline]
    pub fn has_missing(&self) -> bool {
        self.has_missing
    }

    /// Returns `true` when the feature carries `<= 1` effective bin and cannot be split.
    #[inline]
    pub fn is_trivial(&self) -> bool {
        self.is_trivial
    }

    /// Empirical fraction of samples occupying [`most_freq_bin`](Self::most_freq_bin) in `[0.0, 1.0]`.
    #[inline]
    pub fn sparse_rate(&self) -> f64 {
        self.sparse_rate
    }

    /// Domain-specific mapper payload.
    #[inline]
    pub fn kind(&self) -> &BinMapperKind {
        &self.inner
    }

    /// Returns numerical bin upper bounds when this mapper is numerical, else `None`.
    #[inline]
    pub fn numerical_upper_bounds(&self) -> Option<&[f64]> {
        match &self.inner {
            BinMapperKind::Numerical(num) => Some(&num.upper_bounds),
            BinMapperKind::Categorical(_) => None,
        }
    }

    /// Returns a pre-unwrapped numerical fast-path view for tight Pass-2 quantization loops.
    #[inline]
    pub(crate) fn numerical_fast_mapper(&self) -> Option<NumericalFastMapper<'_>> {
        match &self.inner {
            BinMapperKind::Numerical(num) => Some(NumericalFastMapper {
                upper_bounds: &num.upper_bounds,
                missing_bin: self.missing_bin,
                is_trivial: self.is_trivial,
            }),
            BinMapperKind::Categorical(_) => None,
        }
    }

    /// Returns the original category ID mapped to non-missing `bin` for categorical features.
    #[inline]
    pub fn bin_to_category(&self, bin: u16) -> Option<u32> {
        match &self.inner {
            BinMapperKind::Numerical(_) => None,
            BinMapperKind::Categorical(cat) => cat.bin_to_category.get(usize::from(bin)).copied(),
        }
    }

    /// Maps a raw feature value at inference or general evaluation time.
    ///
    /// - Rejects `±inf` with [`ArborError::InvalidFloat`].
    /// - Canonicalizes `-0.0 -> +0.0` before domain checks (so `-0.0` maps to category `0`
    ///   rather than `< 0.0` missing).
    /// - For categorical features, rejects finite non-integer floats with
    ///   [`ArborError::InvalidData`], and routes `NaN`, finite negative integers, out-of-range
    ///   integers `>= cardinality`, and unseen/folded categories to `Bin(mb)` if
    ///   `missing_bin == Some(mb)` or [`BinLookup::UnseenMissing`] otherwise.
    #[inline]
    pub fn lookup(&self, value: f64) -> Result<BinLookup> {
        if value.is_infinite() {
            return Err(ArborError::InvalidFloat {
                context: "BinMapper::lookup",
                index: 0,
                value,
            });
        }
        let v = canonicalize_f64(value);
        match &self.inner {
            BinMapperKind::Numerical(num) => {
                if v.is_nan() {
                    return Ok(self
                        .missing_bin
                        .map_or(BinLookup::UnseenMissing, BinLookup::Bin));
                }
                if self.is_trivial {
                    return Ok(BinLookup::Bin(0));
                }
                let idx = num.upper_bounds.partition_point(|&ub| ub < v);
                Ok(BinLookup::Bin(idx as u16))
            }
            BinMapperKind::Categorical(cat) => {
                if v.is_nan() {
                    return Ok(self
                        .missing_bin
                        .map_or(BinLookup::UnseenMissing, BinLookup::Bin));
                }
                if v.fract() != 0.0 {
                    return Err(ArborError::InvalidData {
                        context: "BinMapper::lookup",
                        reason: format!("categorical value must be an integer, got {v}"),
                    });
                }
                if v < 0.0 || v >= f64::from(cat.cardinality) {
                    return Ok(self
                        .missing_bin
                        .map_or(BinLookup::UnseenMissing, BinLookup::Bin));
                }
                let code = v as u32;
                match cat.lookup.get(code) {
                    Some(bin) => Ok(BinLookup::Bin(bin)),
                    None => Ok(self
                        .missing_bin
                        .map_or(BinLookup::UnseenMissing, BinLookup::Bin)),
                }
            }
        }
    }

    /// Strict bin extraction requiring every value to map to an allocated bin in `0..num_bins`.
    ///
    /// Returns [`ArborError::InvalidData`] if [`lookup`](Self::lookup) yields
    /// [`BinLookup::UnseenMissing`].
    #[inline]
    pub fn value_to_bin(&self, value: f64) -> Result<u16> {
        match self.lookup(value)? {
            BinLookup::Bin(b) => Ok(b),
            BinLookup::UnseenMissing => Err(ArborError::InvalidData {
                context: "BinMapper::value_to_bin",
                reason: "encountered missing/unseen value on feature fitted without missing_bin; \
                         use lookup() to route via default_left"
                    .to_string(),
            }),
        }
    }

    /// Strict training-time quantization with exact element index reporting and training-domain
    /// validation.
    ///
    /// Unlike [`lookup`](Self::lookup), rejects finite categorical values `>= cardinality` with
    /// [`ArborError::InvalidData`] and reports `index` in [`ArborError::InvalidFloat`] on `±inf`.
    #[inline]
    pub fn value_to_bin_training(&self, value: f64, index: usize) -> Result<u16> {
        match &self.inner {
            BinMapperKind::Numerical(num) => {
                if value.is_infinite() {
                    return Err(ArborError::InvalidFloat {
                        context: "BinMapper::value_to_bin_training",
                        index,
                        value,
                    });
                }
                let v = canonicalize_f64(value);
                if v.is_nan() {
                    return self.missing_bin.ok_or_else(|| ArborError::InvalidData {
                        context: "BinMapper::value_to_bin_training",
                        reason: format!(
                            "encountered NaN at index {index} on feature fitted without missing_bin"
                        ),
                    });
                }
                if self.is_trivial {
                    return Ok(0);
                }
                let idx = num.upper_bounds.partition_point(|&ub| ub < v);
                Ok(idx as u16)
            }
            BinMapperKind::Categorical(cat) => {
                match validate_categorical_training_value(
                    value,
                    cat.cardinality,
                    "BinMapper::value_to_bin_training",
                    index,
                )? {
                    CatSampleClass::Missing => {
                        self.missing_bin.ok_or_else(|| ArborError::InvalidData {
                            context: "BinMapper::value_to_bin_training",
                            reason: format!(
                                "encountered missing category at index {index} on feature fitted \
                                 without missing_bin"
                            ),
                        })
                    }
                    CatSampleClass::Zero => {
                        cat.lookup.get(0).or(self.missing_bin).ok_or_else(|| {
                            ArborError::InvalidData {
                                context: "BinMapper::value_to_bin_training",
                                reason: format!(
                                    "encountered unmapped category 0 at index {index} on feature \
                                 fitted without missing_bin"
                                ),
                            }
                        })
                    }
                    CatSampleClass::Positive(code) => cat
                        .lookup
                        .get(code)
                        .or(self.missing_bin)
                        .ok_or_else(|| ArborError::InvalidData {
                            context: "BinMapper::value_to_bin_training",
                            reason: format!(
                                "encountered unmapped category {code} at index {index} on feature \
                                 fitted without missing_bin"
                            ),
                        }),
                }
            }
        }
    }

    /// Fits a single-feature [`BinMapper`] directly from all rows in `values`.
    ///
    /// Rejects invalid `config`, empty `values`, `±inf` at its exact index, and invalid
    /// categorical inputs (fractional values or values `>= cardinality`).
    pub fn fit_column(values: &[f64], kind: FeatureKind, config: &BinningConfig) -> Result<Self> {
        config.validate()?;
        validate_feature_kind(kind)?;
        if values.is_empty() {
            return Err(ArborError::InvalidData {
                context: "BinMapper::fit_column",
                reason: "cannot fit BinMapper on an empty column".to_string(),
            });
        }
        let total_rows = values.len();
        match kind {
            FeatureKind::Numerical => {
                let mut nan_count = 0usize;
                let mut zero_count = 0usize;
                let mut non_zero = Vec::new();
                for (i, &raw) in values.iter().enumerate() {
                    if raw.is_infinite() {
                        return Err(ArborError::InvalidFloat {
                            context: "BinMapper::fit_column",
                            index: i,
                            value: raw,
                        });
                    }
                    let v = canonicalize_f64(raw);
                    if v.is_nan() {
                        nan_count += 1;
                    } else if v == 0.0 {
                        zero_count += 1;
                    } else {
                        non_zero.push(v);
                    }
                }
                Self::fit_numerical_from_sample(
                    NumericalSampleStats {
                        total_rows,
                        global_nan_count: nan_count,
                        sampled_rows: total_rows,
                        sampled_nan_count: nan_count,
                        sampled_zero_count: zero_count,
                        sampled_non_zero: &mut non_zero,
                    },
                    config,
                )
            }
            FeatureKind::Categorical { cardinality } => {
                let mut missing_count = 0usize;
                let mut zero_count = 0usize;
                let mut non_zero_cats = Vec::new();
                for (i, &raw) in values.iter().enumerate() {
                    match validate_categorical_training_value(
                        raw,
                        cardinality,
                        "BinMapper::fit_column",
                        i,
                    )? {
                        CatSampleClass::Missing => missing_count += 1,
                        CatSampleClass::Zero => zero_count += 1,
                        CatSampleClass::Positive(code) => non_zero_cats.push(code),
                    }
                }
                Self::fit_categorical_from_sample(
                    CategoricalSampleStats {
                        cardinality,
                        total_rows,
                        global_missing_count: missing_count,
                        sampled_rows: total_rows,
                        sampled_missing_count: missing_count,
                        sampled_zero_count: zero_count,
                        sampled_non_zero_cats: &mut non_zero_cats,
                        global_coverage: GlobalCatCoverage::Complete,
                    },
                    config,
                )
            }
        }
    }

    /// Fits a single-feature [`BinMapper`] using [`ReservoirSampler`] when
    /// `values.len() > config.subsample_for_bin` (or exact full fitting otherwise).
    ///
    /// Always validates every row in `values` and tracks exact global missing counts across
    /// all `values.len()` rows.
    pub fn fit_column_sampled(
        values: &[f64],
        kind: FeatureKind,
        config: &BinningConfig,
        seed: u64,
    ) -> Result<Self> {
        config.validate()?;
        validate_feature_kind(kind)?;
        if values.is_empty() {
            return Err(ArborError::InvalidData {
                context: "BinMapper::fit_column_sampled",
                reason: "cannot fit BinMapper on an empty column".to_string(),
            });
        }
        if values.len() <= config.subsample_for_bin {
            return Self::fit_column(values, kind, config);
        }
        let pool = ThreadPool::new(1)?;
        let mut sampler = ReservoirSampler::try_new(vec![kind], *config, seed)?;
        sampler.push_col_major_f64(values, values.len(), 1, &pool)?;
        let mappers = sampler.finish(&pool)?;
        mappers
            .into_iter()
            .next()
            .ok_or_else(|| ArborError::InvalidData {
                context: "BinMapper::fit_column_sampled",
                reason: "reservoir sampler returned 0 mappers".to_string(),
            })
    }

    /// Fits a numerical [`BinMapper`] from pre-validated global counts and sampled non-zero values.
    pub(crate) fn fit_numerical_from_sample(
        stats: NumericalSampleStats<'_>,
        config: &BinningConfig,
    ) -> Result<Self> {
        let NumericalSampleStats {
            total_rows,
            global_nan_count,
            sampled_rows,
            sampled_nan_count,
            sampled_zero_count,
            sampled_non_zero,
        } = stats;
        config.validate()?;
        if total_rows == 0 || sampled_rows == 0 || sampled_rows > total_rows {
            return Err(ArborError::InvalidData {
                context: "BinMapper::fit_numerical_from_sample",
                reason: format!(
                    "invalid row counts: total_rows={total_rows}, sampled_rows={sampled_rows}"
                ),
            });
        }
        if global_nan_count > total_rows || sampled_nan_count > sampled_rows {
            return Err(ArborError::InvalidData {
                context: "BinMapper::fit_numerical_from_sample",
                reason: "NaN count exceeds row count".to_string(),
            });
        }
        let accounted = sampled_non_zero
            .len()
            .checked_add(sampled_zero_count)
            .and_then(|n| n.checked_add(sampled_nan_count));
        if accounted != Some(sampled_rows) {
            return Err(ArborError::InvalidData {
                context: "BinMapper::fit_numerical_from_sample",
                reason: "sampled component counts do not sum to sampled_rows".to_string(),
            });
        }

        let has_missing = global_nan_count > 0;

        // Case 1: 100% NaN dataset.
        if global_nan_count == total_rows {
            return Ok(Self {
                feature_kind: FeatureKind::Numerical,
                num_bins: 1,
                default_bin: 0,
                most_freq_bin: 0,
                missing_bin: Some(0),
                has_missing: true,
                is_trivial: true,
                sparse_rate: 1.0,
                inner: BinMapperKind::Numerical(NumericalBinMapper {
                    upper_bounds: Vec::new(),
                    min_value: f64::NAN,
                    max_value: f64::NAN,
                }),
            });
        }

        // Case 2: Reservoir sampled only NaNs while finite rows exist in the full dataset.
        if sampled_non_zero.is_empty() && sampled_zero_count == 0 {
            let finite_global = total_rows - global_nan_count;
            let (most_freq_bin, sparse_rate) = if global_nan_count >= finite_global {
                (1u16, (global_nan_count as f64) / (total_rows as f64))
            } else {
                (0u16, (finite_global as f64) / (total_rows as f64))
            };
            return Ok(Self {
                feature_kind: FeatureKind::Numerical,
                num_bins: 2,
                default_bin: 0,
                most_freq_bin,
                missing_bin: Some(1),
                has_missing: true,
                is_trivial: false,
                sparse_rate,
                inner: BinMapperKind::Numerical(NumericalBinMapper {
                    upper_bounds: vec![f64::INFINITY],
                    min_value: f64::NAN,
                    max_value: f64::NAN,
                }),
            });
        }

        // Case 3: Extract exact bit-equal sorted (distinct_values, counts) without 1e-35 collapse.
        sampled_non_zero.sort_unstable_by(f64::total_cmp);

        let mut distinct_values = Vec::new();
        let mut counts = Vec::new();
        let mut zero_inserted = sampled_zero_count == 0;

        let mut idx = 0usize;
        while idx < sampled_non_zero.len() {
            let val = sampled_non_zero[idx];
            if !zero_inserted && val > 0.0 {
                distinct_values.push(0.0);
                counts.push(sampled_zero_count);
                zero_inserted = true;
            }
            let bits = val.to_bits();
            let mut run = 1usize;
            while idx + run < sampled_non_zero.len()
                && sampled_non_zero[idx + run].to_bits() == bits
            {
                run += 1;
            }
            distinct_values.push(val);
            counts.push(run);
            idx += run;
        }
        if !zero_inserted {
            distinct_values.push(0.0);
            counts.push(sampled_zero_count);
        }

        let d = distinct_values.len();
        let min_value = distinct_values[0];
        let max_value = distinct_values[d - 1];
        let finite_cnt = sampled_rows - sampled_nan_count;

        let max_finite_bins = usize::from(config.max_bin) - usize::from(has_missing);
        let min_in_bin = config.min_data_in_bin as usize;

        let upper_bounds = compute_numerical_upper_bounds(
            &distinct_values,
            &counts,
            finite_cnt,
            max_finite_bins,
            min_in_bin,
        );

        let num_finite_bins = upper_bounds.len() as u16;
        let num_bins = num_finite_bins + u16::from(has_missing);
        let missing_bin = if has_missing {
            Some(num_bins - 1)
        } else {
            None
        };
        let is_trivial = num_bins <= 1;

        let (default_bin, most_freq_bin, sparse_rate) = if is_trivial {
            (0u16, 0u16, 1.0)
        } else {
            let default_bin = upper_bounds.partition_point(|&ub| ub < 0.0) as u16;
            let mut bin_counts = vec![0usize; usize::from(num_bins)];
            let mut b = 0usize;
            for (&val, &cnt) in distinct_values.iter().zip(&counts) {
                while b + 1 < upper_bounds.len() && val > upper_bounds[b] {
                    b += 1;
                }
                bin_counts[b] += cnt;
            }
            if let Some(mb) = missing_bin {
                bin_counts[usize::from(mb)] = sampled_nan_count;
            }

            let (argmax_bin, max_count) = argmax_smallest_index(&bin_counts);
            let max_rate = (max_count as f64) / (sampled_rows as f64);
            let most_freq_bin =
                if argmax_bin as u16 != default_bin && max_rate < config.sparse_threshold {
                    default_bin
                } else {
                    argmax_bin as u16
                };
            let sparse_rate =
                (bin_counts[usize::from(most_freq_bin)] as f64) / (sampled_rows as f64);
            (default_bin, most_freq_bin, sparse_rate)
        };

        Ok(Self {
            feature_kind: FeatureKind::Numerical,
            num_bins,
            default_bin,
            most_freq_bin,
            missing_bin,
            has_missing,
            is_trivial,
            sparse_rate,
            inner: BinMapperKind::Numerical(NumericalBinMapper {
                upper_bounds,
                min_value,
                max_value,
            }),
        })
    }

    /// Fits a categorical [`BinMapper`] from pre-validated global counts and sampled positive IDs.
    ///
    /// Uses [`GlobalCatCoverage`] so that whenever any valid category present in the full stream
    /// is absent from the reservoir sample, a dedicated `missing_bin` is allocated so Pass-2
    /// quantization never fails on valid rare categories.
    pub(crate) fn fit_categorical_from_sample(
        stats: CategoricalSampleStats<'_>,
        config: &BinningConfig,
    ) -> Result<Self> {
        let CategoricalSampleStats {
            cardinality,
            total_rows,
            global_missing_count,
            sampled_rows,
            sampled_missing_count,
            sampled_zero_count,
            sampled_non_zero_cats,
            global_coverage,
        } = stats;
        config.validate()?;
        validate_feature_kind(FeatureKind::Categorical { cardinality })?;
        if total_rows == 0 || sampled_rows == 0 || sampled_rows > total_rows {
            return Err(ArborError::InvalidData {
                context: "BinMapper::fit_categorical_from_sample",
                reason: format!(
                    "invalid row counts: total_rows={total_rows}, sampled_rows={sampled_rows}"
                ),
            });
        }
        if global_missing_count > total_rows || sampled_missing_count > sampled_rows {
            return Err(ArborError::InvalidData {
                context: "BinMapper::fit_categorical_from_sample",
                reason: "missing count exceeds row count".to_string(),
            });
        }
        let accounted = sampled_non_zero_cats
            .len()
            .checked_add(sampled_zero_count)
            .and_then(|n| n.checked_add(sampled_missing_count));
        if accounted != Some(sampled_rows) {
            return Err(ArborError::InvalidData {
                context: "BinMapper::fit_categorical_from_sample",
                reason: "sampled component counts do not sum to sampled_rows".to_string(),
            });
        }

        // Case 1: All rows missing (or reservoir sampled only missing values).
        if global_missing_count == total_rows
            || (sampled_non_zero_cats.is_empty() && sampled_zero_count == 0)
        {
            return Ok(Self {
                feature_kind: FeatureKind::Categorical { cardinality },
                num_bins: 1,
                default_bin: 0,
                most_freq_bin: 0,
                missing_bin: Some(0),
                has_missing: true,
                is_trivial: true,
                sparse_rate: 1.0,
                inner: BinMapperKind::Categorical(CategoricalBinMapper {
                    cardinality,
                    bin_to_category: Vec::new(),
                    lookup: CatLookupTable::Dense(Vec::new()),
                }),
            });
        }

        // Count frequencies of observed categories in the sample.
        sampled_non_zero_cats.sort_unstable();
        let mut observed: Vec<(u32, usize)> = Vec::new();
        if sampled_zero_count > 0 {
            observed.push((0u32, sampled_zero_count));
        }
        let mut idx = 0usize;
        while idx < sampled_non_zero_cats.len() {
            let cat = sampled_non_zero_cats[idx];
            let mut run = 1usize;
            while idx + run < sampled_non_zero_cats.len() && sampled_non_zero_cats[idx + run] == cat
            {
                run += 1;
            }
            observed.push((cat, run));
            idx += run;
        }

        // Deterministic ordering: count descending, then category ID ascending.
        observed.sort_unstable_by(|&(cat_a, cnt_a), &(cat_b, cnt_b)| {
            cnt_b.cmp(&cnt_a).then_with(|| cat_a.cmp(&cat_b))
        });

        let min_in_bin = config.min_data_in_bin as usize;
        let too_many = observed.len() > usize::from(config.max_bin);
        let has_rare = observed.len() > 1 && observed.iter().any(|&(_, cnt)| cnt < min_in_bin);
        let has_unsampled_global_cat = match global_coverage {
            GlobalCatCoverage::Complete => false,
            GlobalCatCoverage::ExactCount(total_distinct) => total_distinct > observed.len(),
            GlobalCatCoverage::Overflowed => true,
        };
        let has_missing =
            global_missing_count > 0 || too_many || has_rare || has_unsampled_global_cat;

        let (kept_len, missing_bin, bin_counts) = if !has_missing {
            let counts: Vec<usize> = observed.iter().map(|&(_, cnt)| cnt).collect();
            (observed.len(), None, counts)
        } else {
            let max_valid = usize::from(config.max_bin - 1);
            let eligible = observed
                .iter()
                .take_while(|&&(_, cnt)| cnt >= min_in_bin)
                .count();
            let keep_cnt = eligible.max(1).min(max_valid);
            let folded_count: usize = observed[keep_cnt..].iter().map(|&(_, cnt)| cnt).sum();
            let mut counts = Vec::with_capacity(keep_cnt + 1);
            for &(_, cnt) in &observed[..keep_cnt] {
                counts.push(cnt);
            }
            counts.push(sampled_missing_count + folded_count);
            (keep_cnt, Some(keep_cnt as u16), counts)
        };

        let bin_to_category: Vec<u32> = observed[..kept_len].iter().map(|&(cat, _)| cat).collect();
        let lookup = CatLookupTable::from_bin_to_category(&bin_to_category);
        let num_bins = (kept_len as u16) + u16::from(has_missing);
        let is_trivial = num_bins <= 1;

        let (default_bin, most_freq_bin, sparse_rate) = if is_trivial {
            (0u16, 0u16, 1.0)
        } else {
            let cat0_bin = lookup.get(0);
            let default_bin = cat0_bin.unwrap_or_else(|| missing_bin.unwrap_or(0));
            let (argmax_bin, max_count) = argmax_smallest_index(&bin_counts);
            let max_rate = (max_count as f64) / (sampled_rows as f64);
            let most_freq_bin = if cat0_bin.is_some()
                && argmax_bin as u16 != default_bin
                && max_rate < config.sparse_threshold
            {
                default_bin
            } else {
                argmax_bin as u16
            };
            let sparse_rate =
                (bin_counts[usize::from(most_freq_bin)] as f64) / (sampled_rows as f64);
            (default_bin, most_freq_bin, sparse_rate)
        };

        Ok(Self {
            feature_kind: FeatureKind::Categorical { cardinality },
            num_bins,
            default_bin,
            most_freq_bin,
            missing_bin,
            has_missing,
            is_trivial,
            sparse_rate,
            inner: BinMapperKind::Categorical(CategoricalBinMapper {
                cardinality,
                bin_to_category,
                lookup,
            }),
        })
    }
}

/// Validates header invariants shared by numerical and categorical [`BinMapper`] constructors.
fn validate_common_mapper_parts(
    context: &'static str,
    num_bins: u16,
    default_bin: u16,
    most_freq_bin: u16,
    has_missing: bool,
    is_trivial: bool,
    sparse_rate: f64,
) -> Result<(Option<u16>, usize, f64)> {
    if num_bins == 0 {
        return Err(ArborError::InvalidData {
            context,
            reason: "num_bins must be >= 1, got 0".to_string(),
        });
    }
    if default_bin >= num_bins {
        return Err(ArborError::InvalidData {
            context,
            reason: format!("default_bin ({default_bin}) must be < num_bins ({num_bins})"),
        });
    }
    if most_freq_bin >= num_bins {
        return Err(ArborError::InvalidData {
            context,
            reason: format!("most_freq_bin ({most_freq_bin}) must be < num_bins ({num_bins})"),
        });
    }
    let expected_trivial = num_bins <= 1;
    if is_trivial != expected_trivial {
        return Err(ArborError::InvalidData {
            context,
            reason: format!(
                "is_trivial ({is_trivial}) disagrees with num_bins <= 1 ({expected_trivial}) for num_bins={num_bins}"
            ),
        });
    }
    if !sparse_rate.is_finite() {
        return Err(ArborError::InvalidFloat {
            context: "BinMapper::sparse_rate",
            index: 0,
            value: sparse_rate,
        });
    }
    if !(0.0..=1.0).contains(&sparse_rate) {
        return Err(ArborError::InvalidData {
            context,
            reason: format!("sparse_rate must be in [0.0, 1.0], got {sparse_rate}"),
        });
    }
    let missing_bin = if has_missing {
        Some(num_bins - 1)
    } else {
        None
    };
    let expected_non_missing = usize::from(num_bins) - usize::from(has_missing);
    Ok((
        missing_bin,
        expected_non_missing,
        canonicalize_f64(sparse_rate),
    ))
}

/// Computes strictly increasing numerical upper bounds ending in `f64::INFINITY`.
fn compute_numerical_upper_bounds(
    distinct_values: &[f64],
    counts: &[usize],
    finite_cnt: usize,
    max_finite_bins: usize,
    min_in_bin: usize,
) -> Vec<f64> {
    let d = distinct_values.len();
    debug_assert!(d >= 1 && max_finite_bins >= 1 && min_in_bin >= 1);

    if d == 1 || max_finite_bins == 1 || finite_cnt < min_in_bin.saturating_mul(2) {
        return vec![f64::INFINITY];
    }

    if d <= max_finite_bins {
        // Precompute remaining sample count strictly after `i` up to the next standalone
        // value (`counts[j] >= min_in_bin`) so we never strand an avoidable `< min_in_bin`
        // stub immediately before a standalone or heavy-duplicate value.
        let mut rem_before_standalone = vec![0usize; d];
        let mut acc = 0usize;
        for i in (0..d).rev() {
            if counts[i] >= min_in_bin {
                rem_before_standalone[i] = 0;
                acc = 0;
            } else {
                rem_before_standalone[i] = acc;
                acc += counts[i];
            }
        }

        let mut upper_bounds = Vec::with_capacity(d);
        let mut cur_cnt = 0usize;
        let mut seen_cnt = 0usize;
        for i in 0..(d - 1) {
            cur_cnt += counts[i];
            seen_cnt += counts[i];
            let next_is_standalone = counts[i + 1] >= min_in_bin;
            let tail_ok = counts[i] >= min_in_bin
                || next_is_standalone
                || rem_before_standalone[i] >= min_in_bin;
            if cur_cnt >= min_in_bin && (finite_cnt - seen_cnt) >= min_in_bin && tail_ok {
                upper_bounds.push(safe_upper_bound_midpoint(
                    distinct_values[i],
                    distinct_values[i + 1],
                ));
                cur_cnt = 0;
            }
        }
        upper_bounds.push(f64::INFINITY);
        return upper_bounds;
    }

    let target_bins = max_finite_bins.min(finite_cnt / min_in_bin).max(1);
    if target_bins == 1 {
        return vec![f64::INFINITY];
    }

    let init_mean = (finite_cnt as f64) / (target_bins as f64);
    let is_big: Vec<bool> = counts.iter().map(|&c| (c as f64) >= init_mean).collect();
    let big_cnt = is_big.iter().filter(|&&b| b).count();
    let mut rest_bins = target_bins.saturating_sub(big_cnt).max(1);
    let big_total: usize = counts
        .iter()
        .zip(&is_big)
        .filter(|(_, b)| **b)
        .map(|(&c, _)| c)
        .sum();
    let mut rest_cnt = finite_cnt - big_total;
    let mut mean_bin_size = (rest_cnt as f64) / (rest_bins as f64);

    // Precompute sample counts remaining in each contiguous non-big run so we never strand
    // a tiny `< min_in_bin` tail immediately before a heavy-duplicate value.
    let mut rem_in_run = vec![0usize; d];
    let mut has_next_big = vec![false; d];
    let mut acc = 0usize;
    let mut seen_big = false;
    for i in (0..d).rev() {
        if is_big[i] {
            rem_in_run[i] = 0;
            has_next_big[i] = false;
            acc = 0;
            seen_big = true;
        } else {
            rem_in_run[i] = acc;
            has_next_big[i] = seen_big;
            acc += counts[i];
        }
    }

    let mut upper_bounds = Vec::with_capacity(target_bins);
    let mut cur_cnt = 0usize;
    let mut seen_cnt = 0usize;

    for i in 0..(d - 1) {
        cur_cnt += counts[i];
        seen_cnt += counts[i];
        if !is_big[i] {
            rest_cnt -= counts[i];
        }

        let remaining_total = finite_cnt - seen_cnt;
        let before_big_threshold = (mean_bin_size * 0.5).max(min_in_bin as f64);
        let wants_close = if is_big[i] {
            true
        } else if is_big[i + 1] {
            (cur_cnt as f64) >= before_big_threshold
        } else {
            let tail_ok = if has_next_big[i] {
                (rem_in_run[i] as f64) >= before_big_threshold
            } else {
                rem_in_run[i] >= min_in_bin
            };
            (cur_cnt as f64) >= mean_bin_size && tail_ok
        };

        if upper_bounds.len() < target_bins - 1
            && cur_cnt >= min_in_bin
            && remaining_total >= min_in_bin
            && wants_close
        {
            upper_bounds.push(safe_upper_bound_midpoint(
                distinct_values[i],
                distinct_values[i + 1],
            ));
            cur_cnt = 0;
            if !is_big[i] && rest_bins > 1 {
                rest_bins -= 1;
                mean_bin_size = (rest_cnt as f64) / (rest_bins as f64);
            }
        }
    }

    upper_bounds.push(f64::INFINITY);
    upper_bounds
}

/// Returns `(argmax_index, max_value)`, breaking ties deterministically toward the smallest index.
#[inline]
fn argmax_smallest_index(counts: &[usize]) -> (usize, usize) {
    let mut best_idx = 0usize;
    let mut best_val = counts[0];
    for (idx, &val) in counts.iter().enumerate().skip(1) {
        if val > best_val {
            best_val = val;
            best_idx = idx;
        }
    }
    (best_idx, best_val)
}

/// Validated collection of per-feature [`BinMapper`]s for an entire tabular schema.
#[derive(Clone, Debug, PartialEq)]
pub struct BinMappers {
    mappers: Vec<BinMapper>,
}

impl BinMappers {
    /// Creates a validated [`BinMappers`] collection, rejecting an empty feature list.
    pub fn try_new(mappers: Vec<BinMapper>) -> Result<Self> {
        if mappers.is_empty() {
            return Err(ArborError::InvalidData {
                context: "BinMappers::try_new",
                reason: "feature mapper collection must contain at least 1 feature".to_string(),
            });
        }
        Ok(Self { mappers })
    }

    /// Fits per-feature [`BinMappers`] using only the validated, strictly ascending
    /// (deduplicated and ordered) `row_indices` subset of `view`.
    ///
    /// Streams bounded chunks through [`StreamingRowBlockBuilder`] so the fitted mappers are
    /// bit-identical (`0`-ULP) to fitting on a materialized subset block and strictly
    /// deterministic (`1T == NT`) across all `RowBlockView` layouts (`RowMajor`, `ColMajor`,
    /// `Csr`; `f32`/`f64`).
    ///
    /// Fails closed on empty, unsorted, duplicate, or out-of-bounds `row_indices`, on
    /// `feature_kinds.len() != view.n_cols()`, on invalid configs, and on `±inf` or invalid
    /// categorical entries inside the selected rows.
    pub fn fit_row_subset(
        view: RowBlockView<'_>,
        row_indices: &[u32],
        feature_kinds: &[FeatureKind],
        binning: &BinningConfig,
        determinism: &DeterminismConfig,
        pool: &ThreadPool,
    ) -> Result<Self> {
        const CTX: &str = "BinMappers::fit_row_subset";
        let n_cols = view.n_cols();
        let n_rows = view.n_rows();
        if feature_kinds.len() != n_cols {
            return Err(ArborError::ShapeMismatch {
                context: CTX,
                expected: n_cols,
                actual: feature_kinds.len(),
            });
        }
        if row_indices.is_empty() {
            return Err(ArborError::InvalidData {
                context: CTX,
                reason: "row_indices must be non-empty".to_string(),
            });
        }
        let mut prev: Option<u32> = None;
        for (pos, &r) in row_indices.iter().enumerate() {
            if (r as usize) >= n_rows {
                return Err(ArborError::InvalidData {
                    context: CTX,
                    reason: format!("row_indices[{pos}] = {r} out of bounds for n_rows={n_rows}"),
                });
            }
            if let Some(p) = prev
                && r <= p
            {
                return Err(ArborError::InvalidData {
                    context: CTX,
                    reason: format!(
                        "row_indices must be strictly ascending (deduplicated & ordered): \
                         index {} ({p}) followed by index {pos} ({r})",
                        pos - 1
                    ),
                });
            }
            prev = Some(r);
        }

        let mut builder =
            StreamingRowBlockBuilder::try_new(feature_kinds.to_vec(), *binning, *determinism)?;

        match view {
            RowBlockView::RowMajorF32(v) => {
                push_subset_row_major(v, row_indices, &mut builder, pool)?;
            }
            RowBlockView::RowMajorF64(v) => {
                push_subset_row_major(v, row_indices, &mut builder, pool)?;
            }
            RowBlockView::ColMajorF32(v) => {
                push_subset_col_major(v, row_indices, &mut builder, pool)?;
            }
            RowBlockView::ColMajorF64(v) => {
                push_subset_col_major(v, row_indices, &mut builder, pool)?;
            }
            RowBlockView::CsrF32(v) => {
                push_subset_csr(v, row_indices, &mut builder, pool)?;
            }
            RowBlockView::CsrF64(v) => {
                push_subset_csr(v, row_indices, &mut builder, pool)?;
            }
        }

        builder.finish_mappers(pool)
    }

    /// Number of features in this schema (`>= 1`).
    #[inline]
    pub fn len(&self) -> usize {
        self.mappers.len()
    }

    /// Always returns `false` for a valid [`BinMappers`] instance.
    #[inline]
    pub fn is_empty(&self) -> bool {
        self.mappers.is_empty()
    }

    /// Borrows the underlying slice of per-feature mappers.
    #[inline]
    pub fn as_slice(&self) -> &[BinMapper] {
        &self.mappers
    }

    /// Returns the mapper for `feature`, or `None` if out of bounds.
    #[inline]
    pub fn get(&self, feature: usize) -> Option<&BinMapper> {
        self.mappers.get(feature)
    }

    /// Iterates over all per-feature mappers in feature-index order.
    #[inline]
    pub fn iter(&self) -> core::slice::Iter<'_, BinMapper> {
        self.mappers.iter()
    }
}

trait SubsetViewFloat: FloatElement {
    fn wrap_row_major(view: RowMajorView<'_, Self>) -> RowBlockView<'_>;
    fn wrap_col_major(view: ColMajorView<'_, Self>) -> RowBlockView<'_>;
    fn wrap_csr(view: CsrView<'_, Self>) -> RowBlockView<'_>;
}

impl SubsetViewFloat for f32 {
    #[inline]
    fn wrap_row_major(view: RowMajorView<'_, Self>) -> RowBlockView<'_> {
        RowBlockView::RowMajorF32(view)
    }

    #[inline]
    fn wrap_col_major(view: ColMajorView<'_, Self>) -> RowBlockView<'_> {
        RowBlockView::ColMajorF32(view)
    }

    #[inline]
    fn wrap_csr(view: CsrView<'_, Self>) -> RowBlockView<'_> {
        RowBlockView::CsrF32(view)
    }
}

impl SubsetViewFloat for f64 {
    #[inline]
    fn wrap_row_major(view: RowMajorView<'_, Self>) -> RowBlockView<'_> {
        RowBlockView::RowMajorF64(view)
    }

    #[inline]
    fn wrap_col_major(view: ColMajorView<'_, Self>) -> RowBlockView<'_> {
        RowBlockView::ColMajorF64(view)
    }

    #[inline]
    fn wrap_csr(view: CsrView<'_, Self>) -> RowBlockView<'_> {
        RowBlockView::CsrF64(view)
    }
}

/// Streams validated row-index subsets of a [`RowMajorView`] into [`StreamingRowBlockBuilder`]
/// in bounded staging chunks.
fn push_subset_row_major<T: SubsetViewFloat>(
    view: RowMajorView<'_, T>,
    row_indices: &[u32],
    builder: &mut StreamingRowBlockBuilder,
    pool: &ThreadPool,
) -> Result<()> {
    const MAX_STAGED_CELLS: usize = 4_194_304;
    let n_cols = view.n_cols();
    let chunk_rows = DEFAULT_STREAMING_BLOCK_ROWS.min((MAX_STAGED_CELLS / n_cols.max(1)).max(1));
    let data = view.data();
    let mut staged = Vec::<T>::with_capacity(row_indices.len().min(chunk_rows) * n_cols);
    for chunk in row_indices.chunks(chunk_rows) {
        staged.clear();
        for &r in chunk {
            let start = (r as usize) * n_cols;
            staged.extend_from_slice(&data[start..start + n_cols]);
        }
        let sub = RowMajorView::try_new(&staged, chunk.len(), n_cols)?;
        builder.push_pass1(T::wrap_row_major(sub), pool)?;
    }
    Ok(())
}

/// Streams validated row-index subsets of a [`ColMajorView`] into [`StreamingRowBlockBuilder`]
/// in bounded staging chunks.
fn push_subset_col_major<T: SubsetViewFloat>(
    view: ColMajorView<'_, T>,
    row_indices: &[u32],
    builder: &mut StreamingRowBlockBuilder,
    pool: &ThreadPool,
) -> Result<()> {
    const MAX_STAGED_CELLS: usize = 4_194_304;
    let n_cols = view.n_cols();
    let chunk_rows = DEFAULT_STREAMING_BLOCK_ROWS.min((MAX_STAGED_CELLS / n_cols.max(1)).max(1));
    let mut staged = Vec::<T>::with_capacity(row_indices.len().min(chunk_rows) * n_cols);
    for chunk in row_indices.chunks(chunk_rows) {
        staged.clear();
        for col in view.cols_iter() {
            for &r in chunk {
                staged.push(col[r as usize]);
            }
        }
        let sub = ColMajorView::try_new(&staged, chunk.len(), n_cols)?;
        builder.push_pass1(T::wrap_col_major(sub), pool)?;
    }
    Ok(())
}

/// Streams validated row-index subsets of a [`CsrView`] into [`StreamingRowBlockBuilder`] without
/// densifying omitted zero entries.
fn push_subset_csr<T: SubsetViewFloat>(
    view: CsrView<'_, T>,
    row_indices: &[u32],
    builder: &mut StreamingRowBlockBuilder,
    pool: &ThreadPool,
) -> Result<()> {
    let n_cols = view.n_cols();
    let base = view.base_offset();
    let indptr = view.indptr();
    let indices = view.indices();
    let values = view.values();
    let mut sub_indptr = Vec::<usize>::with_capacity(DEFAULT_STREAMING_BLOCK_ROWS + 1);
    let mut sub_indices = Vec::<u32>::new();
    let mut sub_values = Vec::<T>::new();

    for chunk in row_indices.chunks(DEFAULT_STREAMING_BLOCK_ROWS) {
        sub_indptr.clear();
        sub_indices.clear();
        sub_values.clear();
        sub_indptr.push(0);
        for &r in chunk {
            let rr = r as usize;
            let start = indptr[rr] - base;
            let end = indptr[rr + 1] - base;
            sub_indices.extend_from_slice(&indices[start..end]);
            sub_values.extend_from_slice(&values[start..end]);
            sub_indptr.push(sub_values.len());
        }
        let sub = CsrView::try_new(chunk.len(), n_cols, &sub_indptr, &sub_indices, &sub_values)?;
        builder.push_pass1(T::wrap_csr(sub), pool)?;
    }
    Ok(())
}

impl Index<usize> for BinMappers {
    type Output = BinMapper;

    #[inline]
    fn index(&self, index: usize) -> &Self::Output {
        &self.mappers[index]
    }
}

impl<'a> IntoIterator for &'a BinMappers {
    type Item = &'a BinMapper;
    type IntoIter = core::slice::Iter<'a, BinMapper>;

    #[inline]
    fn into_iter(self) -> Self::IntoIter {
        self.iter()
    }
}

impl IntoIterator for BinMappers {
    type Item = BinMapper;
    type IntoIter = std::vec::IntoIter<BinMapper>;

    #[inline]
    fn into_iter(self) -> Self::IntoIter {
        self.mappers.into_iter()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn default_cfg() -> BinningConfig {
        BinningConfig::default()
    }

    #[test]
    fn t01_rejects_infinities_at_start_middle_and_end_numerical_and_categorical() {
        let cfg = default_cfg();
        let kinds = [
            FeatureKind::Numerical,
            FeatureKind::Categorical { cardinality: 16 },
        ];

        for kind in kinds {
            for inf_val in [f64::INFINITY, f64::NEG_INFINITY] {
                for pos in [0usize, 5usize, 9usize] {
                    let mut col = vec![0.0, 1.0, 2.0, 3.0, 4.0, 0.0, 1.0, 2.0, 3.0, 4.0];
                    col[pos] = inf_val;
                    let err = BinMapper::fit_column(&col, kind, &cfg).unwrap_err();
                    match err {
                        ArborError::InvalidFloat { index, value, .. } => {
                            assert_eq!(index, pos);
                            assert_eq!(value, inf_val);
                        }
                        other => panic!("expected InvalidFloat at {pos}, got {other:?}"),
                    }
                }
            }

            let valid = vec![0.0, 0.0, 0.0, 1.0, 1.0, 1.0, 2.0, 2.0, 2.0];
            let mapper = BinMapper::fit_column(&valid, kind, &cfg).unwrap();
            for inf_val in [f64::INFINITY, f64::NEG_INFINITY] {
                assert!(matches!(
                    mapper.lookup(inf_val),
                    Err(ArborError::InvalidFloat { value, .. }) if value == inf_val
                ));
                assert!(matches!(
                    mapper.value_to_bin(inf_val),
                    Err(ArborError::InvalidFloat { value, .. }) if value == inf_val
                ));
                assert!(matches!(
                    mapper.value_to_bin_training(inf_val, 77),
                    Err(ArborError::InvalidFloat { index: 77, value, .. }) if value == inf_val
                ));
            }
        }
    }

    #[test]
    fn t02_negative_zero_canonicalizes_to_positive_zero_numerical_and_categorical() {
        let cfg = default_cfg();

        // Numerical: mixed -0.0 and +0.0 produce identical mapper to all +0.0.
        let pos_num = vec![-2.0, -2.0, -2.0, 0.0, 0.0, 0.0, 0.0, 2.0, 2.0, 2.0];
        let mix_num = vec![-2.0, -2.0, -2.0, -0.0, 0.0, -0.0, 0.0, 2.0, 2.0, 2.0];
        let m_pos = BinMapper::fit_column(&pos_num, FeatureKind::Numerical, &cfg).unwrap();
        let m_mix = BinMapper::fit_column(&mix_num, FeatureKind::Numerical, &cfg).unwrap();
        assert_eq!(m_pos, m_mix);
        assert_eq!(m_mix.value_to_bin(-0.0).unwrap(), m_mix.default_bin());
        assert_eq!(m_mix.value_to_bin(0.0).unwrap(), m_mix.default_bin());
        assert!(!m_mix.has_missing());

        // Categorical: -0.0 MUST map to category 0, never `< 0.0` missing!
        let pos_cat = vec![0.0, 0.0, 0.0, 0.0, 1.0, 1.0, 1.0, 2.0, 2.0, 2.0];
        let mix_cat = vec![-0.0, 0.0, -0.0, 0.0, 1.0, 1.0, 1.0, 2.0, 2.0, 2.0];
        let kind = FeatureKind::Categorical { cardinality: 4 };
        let c_pos = BinMapper::fit_column(&pos_cat, kind, &cfg).unwrap();
        let c_mix = BinMapper::fit_column(&mix_cat, kind, &cfg).unwrap();
        assert_eq!(c_pos, c_mix);
        assert!(!c_mix.has_missing());
        assert_eq!(c_mix.missing_bin(), None);
        assert_eq!(c_mix.value_to_bin(-0.0).unwrap(), c_mix.default_bin());
        assert_eq!(c_mix.value_to_bin(0.0).unwrap(), c_mix.default_bin());
        assert_eq!(c_mix.bin_to_category(c_mix.default_bin()), Some(0));
    }

    #[test]
    fn t03_subnormal_values_preserved_without_1e35_collapse() {
        let cfg = BinningConfig {
            max_bin: 32,
            min_data_in_bin: 3,
            ..default_cfg()
        };
        let min_sub = f64::from_bits(1); // ~5e-324
        let levels = [
            -1e-36, -1e-40, -1e-45, -min_sub, 0.0, min_sub, 1.4e-45, 1e-40, 1e-36,
        ];
        let mut col = Vec::with_capacity(levels.len() * 4);
        for &lv in &levels {
            for _ in 0..4 {
                col.push(lv);
            }
        }

        let mapper = BinMapper::fit_column(&col, FeatureKind::Numerical, &cfg).unwrap();
        assert_eq!(mapper.num_bins(), levels.len() as u16);
        assert!(!mapper.has_missing());
        assert!(!mapper.is_trivial());

        let bins: Vec<u16> = levels
            .iter()
            .map(|&v| mapper.value_to_bin(v).unwrap())
            .collect();
        for w in bins.windows(2) {
            assert!(w[0] < w[1], "subnormal bins collapsed: {bins:?}");
        }
        assert_eq!(bins, (0..levels.len() as u16).collect::<Vec<_>>());
        assert_eq!(mapper.default_bin(), 4);
    }

    #[test]
    fn t05_all_nan_constant_and_single_unique_plus_nan() {
        let cfg = default_cfg();

        // All-NaN numerical.
        let all_nan = vec![f64::NAN; 128];
        let m_nan = BinMapper::fit_column(&all_nan, FeatureKind::Numerical, &cfg).unwrap();
        assert!(m_nan.is_trivial());
        assert_eq!(m_nan.num_bins(), 1);
        assert_eq!(m_nan.num_non_missing_bins(), 0);
        assert!(m_nan.has_missing());
        assert_eq!(m_nan.missing_bin(), Some(0));
        assert_eq!(m_nan.default_bin(), 0);
        assert_eq!(m_nan.most_freq_bin(), 0);
        assert_eq!(m_nan.sparse_rate(), 1.0);
        assert_eq!(m_nan.numerical_upper_bounds(), Some(&[][..]));
        assert_eq!(m_nan.value_to_bin(f64::NAN).unwrap(), 0);
        assert_eq!(m_nan.lookup(12.34).unwrap(), BinLookup::Bin(0));
        assert_eq!(m_nan, m_nan.clone());

        // All-NaN categorical.
        let c_nan =
            BinMapper::fit_column(&all_nan, FeatureKind::Categorical { cardinality: 10 }, &cfg)
                .unwrap();
        assert!(c_nan.is_trivial());
        assert_eq!(c_nan.num_bins(), 1);
        assert_eq!(c_nan.num_non_missing_bins(), 0);
        assert!(c_nan.has_missing());
        assert_eq!(c_nan.missing_bin(), Some(0));
        assert_eq!(c_nan.value_to_bin(f64::NAN).unwrap(), 0);
        assert_eq!(c_nan.value_to_bin(-3.0).unwrap(), 0);
        assert_eq!(c_nan.lookup(5.0).unwrap(), BinLookup::Bin(0));

        // Constant numerical.
        let constant = vec![42.0; 1_000];
        let m_const = BinMapper::fit_column(&constant, FeatureKind::Numerical, &cfg).unwrap();
        assert!(m_const.is_trivial());
        assert_eq!(m_const.num_bins(), 1);
        assert_eq!(m_const.num_non_missing_bins(), 1);
        assert!(!m_const.has_missing());
        assert_eq!(m_const.missing_bin(), None);
        assert_eq!(m_const.sparse_rate(), 1.0);
        assert_eq!(m_const.value_to_bin(42.0).unwrap(), 0);
        assert_eq!(m_const.lookup(f64::NAN).unwrap(), BinLookup::UnseenMissing);

        // Single unique value + NaN.
        let mut single_plus_nan = vec![42.0; 500];
        single_plus_nan.extend(std::iter::repeat_n(f64::NAN, 500));
        let m_spn = BinMapper::fit_column(&single_plus_nan, FeatureKind::Numerical, &cfg).unwrap();
        assert!(!m_spn.is_trivial());
        assert_eq!(m_spn.num_bins(), 2);
        assert_eq!(m_spn.num_non_missing_bins(), 1);
        assert!(m_spn.has_missing());
        assert_eq!(m_spn.missing_bin(), Some(1));
        assert_eq!(m_spn.value_to_bin(42.0).unwrap(), 0);
        assert_eq!(m_spn.value_to_bin(f64::NAN).unwrap(), 1);
    }

    #[test]
    fn t06_heavy_duplicate_99_percent_isolates_zero_and_preserves_tails() {
        let mut col = Vec::with_capacity(10_000);
        for i in 1..=50 {
            col.push(-(i as f64));
        }
        col.extend(std::iter::repeat_n(0.0, 9_900));
        for i in 1..=50 {
            col.push(i as f64);
        }

        // Exercise both D <= max_finite_bins (max_bin = 255) and D > max_finite_bins (max_bin = 16, 4).
        for max_bin in [255u16, 32u16, 16u16, 4u16] {
            let cfg = BinningConfig {
                max_bin,
                min_data_in_bin: 3,
                ..default_cfg()
            };
            let mapper = BinMapper::fit_column(&col, FeatureKind::Numerical, &cfg).unwrap();
            assert!(!mapper.is_trivial());
            assert!(!mapper.has_missing());
            assert!(mapper.num_bins() <= max_bin);

            let zero_bin = mapper.value_to_bin(0.0).unwrap();
            let neg_near = mapper.value_to_bin(-1.0).unwrap();
            let neg_far = mapper.value_to_bin(-50.0).unwrap();
            let pos_near = mapper.value_to_bin(1.0).unwrap();
            let pos_far = mapper.value_to_bin(50.0).unwrap();

            assert!(
                neg_far <= neg_near
                    && neg_near < zero_bin
                    && zero_bin < pos_near
                    && pos_near <= pos_far,
                "max_bin={max_bin}: expected isolated 0.0 bin, got neg=({neg_far},{neg_near}), zero={zero_bin}, pos=({pos_near},{pos_far})"
            );
            assert_eq!(mapper.default_bin(), zero_bin);
            assert_eq!(mapper.most_freq_bin(), zero_bin);
            assert!(
                mapper.sparse_rate() >= 0.98,
                "max_bin={max_bin}: expected sparse_rate >= 0.98, got {}",
                mapper.sparse_rate()
            );
        }
    }

    #[test]
    fn t07_unseen_nan_at_inference_never_coerced_to_zero() {
        let cfg = default_cfg();
        let col: Vec<f64> = (-50..=50).map(f64::from).collect();
        let mapper = BinMapper::fit_column(&col, FeatureKind::Numerical, &cfg).unwrap();
        assert!(!mapper.has_missing());
        assert_eq!(mapper.missing_bin(), None);

        // Inference returns UnseenMissing (routed via default_left, NEVER default_bin).
        assert_eq!(mapper.lookup(f64::NAN).unwrap(), BinLookup::UnseenMissing);
        assert!(matches!(
            mapper.value_to_bin(f64::NAN),
            Err(ArborError::InvalidData { .. })
        ));
        assert!(matches!(
            mapper.value_to_bin_training(f64::NAN, 11),
            Err(ArborError::InvalidData { .. })
        ));
    }

    #[test]
    fn t08_categorical_ordering_tie_breaking_rarity_folding_sparse_lut_and_validation() {
        // 1. Deterministic tie-breaking: equal counts ordered by cat_id ascending.
        let mut tie_col = Vec::new();
        for cat in [7.0, 2.0, 5.0, 0.0] {
            tie_col.extend(std::iter::repeat_n(cat, 10));
        }
        tie_col.extend(std::iter::repeat_n(9.0, 20)); // highest count -> bin 0
        let cfg = BinningConfig {
            max_bin: 16,
            min_data_in_bin: 3,
            ..default_cfg()
        };
        let mapper =
            BinMapper::fit_column(&tie_col, FeatureKind::Categorical { cardinality: 16 }, &cfg)
                .unwrap();
        assert!(!mapper.has_missing());
        assert_eq!(mapper.num_bins(), 5);
        assert_eq!(mapper.bin_to_category(0), Some(9));
        assert_eq!(mapper.bin_to_category(1), Some(0));
        assert_eq!(mapper.bin_to_category(2), Some(2));
        assert_eq!(mapper.bin_to_category(3), Some(5));
        assert_eq!(mapper.bin_to_category(4), Some(7));
        assert_eq!(mapper.default_bin(), 1);
        // Unseen category at inference returns UnseenMissing when has_missing == false.
        assert_eq!(mapper.lookup(12.0).unwrap(), BinLookup::UnseenMissing);
        assert_eq!(mapper.lookup(99.0).unwrap(), BinLookup::UnseenMissing);
        assert_eq!(mapper.lookup(-1.0).unwrap(), BinLookup::UnseenMissing);

        // 2. Rare categories (< min_data_in_bin) & overflow (> max_bin - 1) fold into missing_bin.
        let mut fold_col = Vec::new();
        fold_col.extend(std::iter::repeat_n(3.0, 30));
        fold_col.extend(std::iter::repeat_n(1.0, 20));
        fold_col.extend(std::iter::repeat_n(2.0, 15)); // exceeds max_bin - 1 = 2
        fold_col.extend(std::iter::repeat_n(4.0, 2)); // rare (< 3)
        let small_cfg = BinningConfig {
            max_bin: 3,
            min_data_in_bin: 3,
            ..default_cfg()
        };
        let m_fold = BinMapper::fit_column(
            &fold_col,
            FeatureKind::Categorical { cardinality: 10 },
            &small_cfg,
        )
        .unwrap();
        assert!(m_fold.has_missing());
        assert_eq!(m_fold.num_bins(), 3);
        assert_eq!(m_fold.missing_bin(), Some(2));
        assert_eq!(m_fold.value_to_bin(3.0).unwrap(), 0);
        assert_eq!(m_fold.value_to_bin(1.0).unwrap(), 1);
        assert_eq!(m_fold.value_to_bin(2.0).unwrap(), 2);
        assert_eq!(m_fold.value_to_bin(4.0).unwrap(), 2);
        assert_eq!(m_fold.value_to_bin(-5.0).unwrap(), 2);
        assert_eq!(m_fold.value_to_bin(f64::NAN).unwrap(), 2);
        // Inference routes out-of-range integer >= cardinality to missing_bin.
        assert_eq!(m_fold.lookup(999.0).unwrap(), BinLookup::Bin(2));
        // Training rejects out-of-range integer >= cardinality.
        assert!(matches!(
            m_fold.value_to_bin_training(10.0, 4),
            Err(ArborError::InvalidData { .. })
        ));

        // 3. High-code sparse categories exercise CatLookupTable::SparseSorted.
        let mut sparse_cat_col = Vec::new();
        sparse_cat_col.extend(std::iter::repeat_n(0.0, 12));
        sparse_cat_col.extend(std::iter::repeat_n(500_000.0, 20));
        sparse_cat_col.extend(std::iter::repeat_n(999_999.0, 15));
        let m_sparse = BinMapper::fit_column(
            &sparse_cat_col,
            FeatureKind::Categorical {
                cardinality: 1_000_000,
            },
            &cfg,
        )
        .unwrap();
        match m_sparse.kind() {
            BinMapperKind::Categorical(cat) => {
                assert!(cat.is_sparse_lookup());
                assert_eq!(cat.cardinality(), 1_000_000);
            }
            BinMapperKind::Numerical(_) => panic!("expected categorical mapper"),
        }
        assert_eq!(m_sparse.value_to_bin(500_000.0).unwrap(), 0);
        assert_eq!(m_sparse.value_to_bin(999_999.0).unwrap(), 1);
        assert_eq!(m_sparse.value_to_bin(0.0).unwrap(), 2);
        assert_eq!(
            m_sparse.lookup(123_456.0).unwrap(),
            BinLookup::UnseenMissing
        );

        // 4. Domain errors: fractional floats, out-of-range training codes, cardinality == 0.
        assert!(matches!(
            BinMapper::fit_column(
                &[0.0, 1.5, 2.0],
                FeatureKind::Categorical { cardinality: 5 },
                &cfg
            ),
            Err(ArborError::InvalidData { .. })
        ));
        assert!(matches!(
            BinMapper::fit_column(
                &[0.0, -0.5, 2.0],
                FeatureKind::Categorical { cardinality: 5 },
                &cfg
            ),
            Err(ArborError::InvalidData { .. })
        ));
        assert!(matches!(
            BinMapper::fit_column(
                &[0.0, 5.0, 2.0],
                FeatureKind::Categorical { cardinality: 5 },
                &cfg
            ),
            Err(ArborError::InvalidData { .. })
        ));
        assert!(matches!(
            BinMapper::fit_column(
                &[0.0, 1.0],
                FeatureKind::Categorical { cardinality: 0 },
                &cfg
            ),
            Err(ArborError::InvalidConfig {
                field: "cardinality",
                ..
            })
        ));
        assert!(matches!(
            m_sparse.lookup(1.5),
            Err(ArborError::InvalidData { .. })
        ));
        assert!(matches!(
            m_sparse.lookup(-2.25),
            Err(ArborError::InvalidData { .. })
        ));
    }

    #[test]
    fn numerical_max_bin_and_extreme_values_stay_finite_and_ordered() {
        let cfg = BinningConfig {
            max_bin: 8,
            min_data_in_bin: 1,
            ..default_cfg()
        };
        let vals = [
            -f64::MAX,
            (-f64::MAX).next_up(),
            -1e308,
            -1.0,
            0.0,
            1.0,
            1e308,
            f64::MAX.next_down(),
            f64::MAX,
        ];
        let mut col = Vec::new();
        for &v in &vals {
            col.extend(std::iter::repeat_n(v, 5));
        }
        let mapper = BinMapper::fit_column(&col, FeatureKind::Numerical, &cfg).unwrap();
        assert!(mapper.num_bins() <= 8);
        let bounds = mapper.numerical_upper_bounds().unwrap();
        assert_eq!(bounds.last().copied(), Some(f64::INFINITY));
        for &b in &bounds[..bounds.len() - 1] {
            assert!(b.is_finite(), "interior bound must be finite, got {b}");
        }
        for w in bounds.windows(2) {
            assert!(
                w[0] < w[1],
                "bounds must be strictly increasing: {bounds:?}"
            );
        }
        // Monotonicity of bin lookup across all sorted values.
        let mapped: Vec<u16> = vals
            .iter()
            .map(|&v| mapper.value_to_bin(v).unwrap())
            .collect();
        for w in mapped.windows(2) {
            assert!(w[0] <= w[1]);
        }
    }

    #[test]
    fn bin_mappers_wrapper_enforces_non_empty_and_indexing() {
        assert!(matches!(
            BinMappers::try_new(Vec::new()),
            Err(ArborError::InvalidData { .. })
        ));
        let cfg = default_cfg();
        let m0 =
            BinMapper::fit_column(&[1.0, 2.0, 3.0, 4.0], FeatureKind::Numerical, &cfg).unwrap();
        let m1 = BinMapper::fit_column(
            &[0.0, 0.0, 0.0, 1.0, 1.0, 1.0],
            FeatureKind::Categorical { cardinality: 2 },
            &cfg,
        )
        .unwrap();
        let mappers = BinMappers::try_new(vec![m0.clone(), m1.clone()]).unwrap();
        assert_eq!(mappers.len(), 2);
        assert!(!mappers.is_empty());
        assert_eq!(mappers[0], m0);
        assert_eq!(mappers.get(1), Some(&m1));
        assert_eq!(mappers.get(2), None);
        assert_eq!(mappers.as_slice().len(), 2);
        assert_eq!(mappers.iter().count(), 2);
    }

    #[test]
    fn numerical_reservoir_sampled_only_nans_preserves_two_bins() {
        let cfg = default_cfg();
        let mapper = BinMapper::fit_numerical_from_sample(
            NumericalSampleStats {
                total_rows: 1_000,
                global_nan_count: 950,
                sampled_rows: 10,
                sampled_nan_count: 10,
                sampled_zero_count: 0,
                sampled_non_zero: &mut [],
            },
            &cfg,
        )
        .unwrap();
        assert!(!mapper.is_trivial());
        assert_eq!(mapper.num_bins(), 2);
        assert_eq!(mapper.missing_bin(), Some(1));
        assert_eq!(mapper.most_freq_bin(), 1);
        assert!((mapper.sparse_rate() - 0.95).abs() < 1e-12);
        assert_eq!(mapper.value_to_bin(123.45).unwrap(), 0);
        assert_eq!(mapper.value_to_bin(f64::NAN).unwrap(), 1);
    }

    #[test]
    fn max_bin_two_and_large_min_data_in_bin_boundary_conditions() {
        // max_bin == 2 with numerical + NaN -> 1 finite bin + 1 missing bin.
        let cfg_two = BinningConfig {
            max_bin: 2,
            min_data_in_bin: 1,
            ..default_cfg()
        };
        let col_with_nan = [1.0, 2.0, 3.0, 4.0, f64::NAN];
        let m_num = BinMapper::fit_column(&col_with_nan, FeatureKind::Numerical, &cfg_two).unwrap();
        assert_eq!(m_num.num_bins(), 2);
        assert_eq!(m_num.missing_bin(), Some(1));
        assert_eq!(m_num.value_to_bin(1.0).unwrap(), 0);
        assert_eq!(m_num.value_to_bin(4.0).unwrap(), 0);
        assert_eq!(m_num.value_to_bin(f64::NAN).unwrap(), 1);

        // max_bin == 2 with 3 categories -> top 1 kept, rest folded into missing_bin = Some(1).
        let cat_col = [0.0, 0.0, 0.0, 1.0, 1.0, 2.0];
        let m_cat = BinMapper::fit_column(
            &cat_col,
            FeatureKind::Categorical { cardinality: 3 },
            &cfg_two,
        )
        .unwrap();
        assert_eq!(m_cat.num_bins(), 2);
        assert_eq!(m_cat.missing_bin(), Some(1));
        assert_eq!(m_cat.value_to_bin(0.0).unwrap(), 0);
        assert_eq!(m_cat.value_to_bin(1.0).unwrap(), 1);
        assert_eq!(m_cat.value_to_bin(2.0).unwrap(), 1);

        // min_data_in_bin larger than sample count -> single finite bin without panic.
        let cfg_large_min = BinningConfig {
            max_bin: 16,
            min_data_in_bin: u32::MAX,
            ..default_cfg()
        };
        let m_large_min = BinMapper::fit_column(
            &[1.0, 2.0, 3.0, 4.0],
            FeatureKind::Numerical,
            &cfg_large_min,
        )
        .unwrap();
        assert!(m_large_min.is_trivial());
        assert_eq!(m_large_min.num_bins(), 1);

        // u32::MAX categorical cardinality boundary (u32::MAX - 1 valid, u32::MAX rejected in training).
        let max_cat_kind = FeatureKind::Categorical {
            cardinality: u32::MAX,
        };
        let max_valid = f64::from(u32::MAX - 1);
        let m_u32_max = BinMapper::fit_column(
            &[0.0, 0.0, 0.0, max_valid, max_valid, max_valid],
            max_cat_kind,
            &default_cfg(),
        )
        .unwrap();
        assert_eq!(m_u32_max.value_to_bin(max_valid).unwrap(), 1);
        assert_eq!(
            m_u32_max.lookup(f64::from(u32::MAX)).unwrap(),
            BinLookup::UnseenMissing
        );
        assert!(matches!(
            m_u32_max.value_to_bin_training(f64::from(u32::MAX), 0),
            Err(ArborError::InvalidData { .. })
        ));
    }

    #[test]
    fn m6_try_from_parts_round_trips_and_rejects_invalid_inputs() {
        let cfg = default_cfg();

        // Round-trip fitted numerical (standard, all-NaN, constant, single + NaN).
        let num_cases: Vec<Vec<f64>> = vec![
            vec![-3.0, -3.0, -3.0, 0.0, 0.0, 0.0, 2.5, 2.5, 2.5, f64::NAN],
            vec![f64::NAN; 16],
            vec![7.0; 16],
            vec![1.0, 1.0, 1.0, f64::NAN, f64::NAN],
        ];
        for col in num_cases {
            let orig = BinMapper::fit_column(&col, FeatureKind::Numerical, &cfg).unwrap();
            let BinMapperKind::Numerical(num) = orig.kind() else {
                panic!("expected numerical mapper");
            };
            let rebuilt = BinMapper::try_from_numerical_parts(
                orig.num_bins(),
                orig.default_bin(),
                orig.most_freq_bin(),
                orig.has_missing(),
                orig.is_trivial(),
                orig.sparse_rate(),
                num.upper_bounds().to_vec(),
                num.min_value(),
                num.max_value(),
            )
            .unwrap();
            assert_eq!(rebuilt, orig);
        }

        // Canonicalizes -0.0 in upper_bounds and min/max.
        let canon = BinMapper::try_from_numerical_parts(
            2,
            0,
            0,
            false,
            false,
            0.5,
            vec![-0.0, f64::INFINITY],
            -0.0,
            1.0,
        )
        .unwrap();
        assert_eq!(
            canon.numerical_upper_bounds().unwrap()[0].to_bits(),
            0.0_f64.to_bits()
        );

        // Numerical invalid inputs.
        assert!(matches!(
            BinMapper::try_from_numerical_parts(
                0,
                0,
                0,
                false,
                true,
                1.0,
                vec![],
                f64::NAN,
                f64::NAN
            ),
            Err(ArborError::InvalidData { .. })
        ));
        assert!(matches!(
            BinMapper::try_from_numerical_parts(
                2,
                2,
                0,
                false,
                false,
                0.5,
                vec![0.0, f64::INFINITY],
                -1.0,
                1.0
            ),
            Err(ArborError::InvalidData { .. })
        ));
        assert!(matches!(
            BinMapper::try_from_numerical_parts(
                2,
                0,
                2,
                false,
                false,
                0.5,
                vec![0.0, f64::INFINITY],
                -1.0,
                1.0
            ),
            Err(ArborError::InvalidData { .. })
        ));
        assert!(matches!(
            BinMapper::try_from_numerical_parts(
                2,
                0,
                0,
                false,
                true,
                0.5,
                vec![0.0, f64::INFINITY],
                -1.0,
                1.0
            ),
            Err(ArborError::InvalidData { .. })
        ));
        assert!(matches!(
            BinMapper::try_from_numerical_parts(
                2,
                0,
                0,
                false,
                false,
                f64::NAN,
                vec![0.0, f64::INFINITY],
                -1.0,
                1.0
            ),
            Err(ArborError::InvalidFloat { .. })
        ));
        assert!(matches!(
            BinMapper::try_from_numerical_parts(
                2,
                0,
                0,
                false,
                false,
                1.1,
                vec![0.0, f64::INFINITY],
                -1.0,
                1.0
            ),
            Err(ArborError::InvalidData { .. })
        ));
        // Wrong upper_bounds len, non-increasing, missing +inf, non-finite interior, bad min/max.
        assert!(matches!(
            BinMapper::try_from_numerical_parts(
                2,
                0,
                0,
                false,
                false,
                0.5,
                vec![f64::INFINITY],
                -1.0,
                1.0
            ),
            Err(ArborError::InvalidData { .. })
        ));
        assert!(matches!(
            BinMapper::try_from_numerical_parts(
                3,
                0,
                0,
                false,
                false,
                0.5,
                vec![1.0, 1.0, f64::INFINITY],
                0.0,
                2.0
            ),
            Err(ArborError::InvalidData { .. })
        ));
        assert!(matches!(
            BinMapper::try_from_numerical_parts(
                2,
                0,
                0,
                false,
                false,
                0.5,
                vec![0.0, 1.0],
                -1.0,
                1.0
            ),
            Err(ArborError::InvalidData { .. })
        ));
        assert!(matches!(
            BinMapper::try_from_numerical_parts(
                2,
                0,
                0,
                false,
                false,
                0.5,
                vec![f64::NAN, f64::INFINITY],
                -1.0,
                1.0
            ),
            Err(ArborError::InvalidFloat { .. })
        ));
        assert!(matches!(
            BinMapper::try_from_numerical_parts(
                2,
                0,
                0,
                false,
                false,
                0.5,
                vec![0.0, f64::INFINITY],
                f64::NEG_INFINITY,
                1.0
            ),
            Err(ArborError::InvalidFloat { .. })
        ));
        assert!(matches!(
            BinMapper::try_from_numerical_parts(
                2,
                0,
                0,
                false,
                false,
                0.5,
                vec![0.0, f64::INFINITY],
                2.0,
                1.0
            ),
            Err(ArborError::InvalidData { .. })
        ));
        assert!(matches!(
            BinMapper::try_from_numerical_parts(
                2,
                0,
                0,
                false,
                false,
                0.5,
                vec![0.0, f64::INFINITY],
                f64::NAN,
                1.0
            ),
            Err(ArborError::InvalidData { .. })
        ));

        // Round-trip fitted categorical (dense LUT, sparse LUT, all-NaN).
        let cat_dense = BinMapper::fit_column(
            &[0.0, 0.0, 0.0, 2.0, 2.0, 2.0, 5.0, 5.0, 5.0, f64::NAN],
            FeatureKind::Categorical { cardinality: 8 },
            &cfg,
        )
        .unwrap();
        let cat_sparse = BinMapper::fit_column(
            &[0.0, 0.0, 0.0, 100_000.0, 100_000.0, 100_000.0],
            FeatureKind::Categorical {
                cardinality: 200_000,
            },
            &cfg,
        )
        .unwrap();
        let cat_nan = BinMapper::fit_column(
            &[f64::NAN; 8],
            FeatureKind::Categorical { cardinality: 4 },
            &cfg,
        )
        .unwrap();
        for orig in [cat_dense, cat_sparse, cat_nan] {
            let BinMapperKind::Categorical(cat) = orig.kind() else {
                panic!("expected categorical mapper");
            };
            let rebuilt = BinMapper::try_from_categorical_parts(
                cat.cardinality(),
                orig.num_bins(),
                orig.default_bin(),
                orig.most_freq_bin(),
                orig.has_missing(),
                orig.is_trivial(),
                orig.sparse_rate(),
                cat.bin_to_category().to_vec(),
            )
            .unwrap();
            assert_eq!(rebuilt, orig);
        }

        // Categorical invalid inputs: cardinality 0, out-of-range cat, duplicate cat (dense & sparse), bad len.
        assert!(matches!(
            BinMapper::try_from_categorical_parts(0, 1, 0, 0, true, true, 1.0, vec![]),
            Err(ArborError::InvalidData { .. })
        ));
        assert!(matches!(
            BinMapper::try_from_categorical_parts(4, 2, 0, 0, false, false, 0.5, vec![0, 4]),
            Err(ArborError::InvalidData { .. })
        ));
        assert!(matches!(
            BinMapper::try_from_categorical_parts(4, 2, 0, 0, false, false, 0.5, vec![2, 2]),
            Err(ArborError::InvalidData { .. })
        ));
        assert!(matches!(
            BinMapper::try_from_categorical_parts(
                200_000,
                2,
                0,
                0,
                false,
                false,
                0.5,
                vec![100_000, 100_000]
            ),
            Err(ArborError::InvalidData { .. })
        ));
        assert!(matches!(
            BinMapper::try_from_categorical_parts(4, 2, 0, 0, true, false, 0.5, vec![0, 1]),
            Err(ArborError::InvalidData { .. })
        ));
    }
}
