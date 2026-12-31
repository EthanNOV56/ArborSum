//! Validated zero-copy matrix views for dense and sparse tabular ingestion.
//!
//! All views validate shape, overflow, index-bound, and Compressed Sparse Row (CSR)
//! ordering invariants upfront on construction so downstream binning and quantization
//! passes never panic or silently misinterpret malformed inputs.

#![deny(unsafe_code)]

use core::ops::Range;
use core::sync::atomic::{AtomicU64, AtomicUsize, Ordering};

pub use linearspan_core::Float as FloatElement;
use linearspan_core::{CsrStorage, MatMut, MatRef};

use crate::error::{ArborError, Result};
use crate::kernels::{block_all_finite_f32, block_all_finite_f64};
use crate::parallel::ThreadPool;
use crate::synthetic::CsrMatrix;

/// Block length for SIMD finiteness scanning (`512` native; `32` under Miri).
#[cfg(not(miri))]
const FINITE_BLOCK_LEN: usize = 512;
#[cfg(miri)]
const FINITE_BLOCK_LEN: usize = 32;

/// Minimum slice length for runtime-dispatched AVX2/AVX-512 finiteness scanning.
#[cfg(not(miri))]
const SIMD_FINITE_THRESHOLD: usize = 16_384;
#[cfg(miri)]
const SIMD_FINITE_THRESHOLD: usize = 64;

/// Minimum slice length for parallel earliest-index finiteness scanning when a [`ThreadPool`] is provided.
#[cfg(not(miri))]
const PARALLEL_FINITE_THRESHOLD: usize = 65_536;
#[cfg(miri)]
const PARALLEL_FINITE_THRESHOLD: usize = 128;

/// Minimum block grain per worker in parallel finiteness scanning (`16 * 512 = 8,192` elems native).
#[cfg(not(miri))]
const PARALLEL_FINITE_MIN_BLOCKS: usize = 16;
#[cfg(miri)]
const PARALLEL_FINITE_MIN_BLOCKS: usize = 2;

/// Minimum matrix cells before parallelizing upfront `±inf` validation across [`ThreadPool`].
#[cfg(not(miri))]
const PARALLEL_VALIDATE_CELLS: usize = 16_384;
#[cfg(miri)]
const PARALLEL_VALIDATE_CELLS: usize = 64;

/// Minimum CSR row grain for parallel `±inf` validation.
#[cfg(not(miri))]
const CSR_VALIDATE_MIN_GRAIN: usize = 256;
#[cfg(miri)]
const CSR_VALIDATE_MIN_GRAIN: usize = 16;

/// Computes the dense row-block `min_grain` used by [`validate_row_major_no_inf`] and
/// [`validate_col_major_no_inf`].
#[inline]
const fn dense_validate_min_grain(n_cols: usize) -> usize {
    let cols = if n_cols == 0 { 1 } else { n_cols };
    let raw = PARALLEL_VALIDATE_CELLS / cols;
    #[cfg(not(miri))]
    let (lo, hi) = (64usize, 4096usize);
    #[cfg(miri)]
    let (lo, hi) = (8usize, 32usize);
    if raw < lo {
        lo
    } else if raw > hi {
        hi
    } else {
        raw
    }
}

/// Returns `true` iff [`validate_row_block_no_inf`] would dispatch validation across multiple
/// worker threads when given a multi-thread [`ThreadPool`].
#[inline]
#[must_use]
pub fn would_parallelize_validate_no_inf(view: RowBlockView<'_>) -> bool {
    match view {
        RowBlockView::RowMajorF32(_)
        | RowBlockView::RowMajorF64(_)
        | RowBlockView::ColMajorF32(_)
        | RowBlockView::ColMajorF64(_) => {
            let n_rows = view.n_rows();
            let n_cols = view.n_cols();
            n_rows.saturating_mul(n_cols) >= PARALLEL_VALIDATE_CELLS
                && n_rows > dense_validate_min_grain(n_cols)
        }
        RowBlockView::CsrF32(v) => {
            #[cfg(not(miri))]
            let eligible = v.values().len() >= PARALLEL_VALIDATE_CELLS || v.n_rows() >= 4096;
            #[cfg(miri)]
            let eligible = v.values().len() >= 64 || v.n_rows() >= 32;
            eligible && v.n_rows() > CSR_VALIDATE_MIN_GRAIN
        }
        RowBlockView::CsrF64(v) => {
            #[cfg(not(miri))]
            let eligible = v.values().len() >= PARALLEL_VALIDATE_CELLS || v.n_rows() >= 4096;
            #[cfg(miri)]
            let eligible = v.values().len() >= 64 || v.n_rows() >= 32;
            eligible && v.n_rows() > CSR_VALIDATE_MIN_GRAIN
        }
    }
}

/// Validates that `nrows * ncols` does not overflow `usize` and equals `len`, returning the
/// checked element count `nrows * ncols`.
#[inline]
pub fn check_slice_shape(
    context: &'static str,
    len: usize,
    nrows: usize,
    ncols: usize,
) -> Result<usize> {
    linearspan_core::check_slice_shape(len, nrows, ncols)
        .map_err(|e| ArborError::matrix(context, e))
}

/// Validates that every `f64` entry in `values` is finite (`!is_nan() && !is_infinite()`),
/// returning [`ArborError::InvalidFloat`] at the earliest offending index with its exact value.
///
/// Uses `LinearSpan` directly on small slices (`< 16,384`) and runtime-dispatched AVX2/AVX-512
/// 2-op unsigned integer max-abs block scans on larger slices (`>= 16,384`).
#[inline]
pub fn validate_finite_slice_f64(context: &'static str, values: &[f64]) -> Result<()> {
    validate_finite_slice_f64_with_pool(context, values, None)
}

/// Pool-aware counterpart to [`validate_finite_slice_f64`], parallelizing across `pool` when
/// `values.len() >= 65_536` and `pool.num_threads() > 1` while guaranteeing bit-identical
/// earliest-offending-index reporting (`1T == NT`).
pub fn validate_finite_slice_f64_with_pool(
    context: &'static str,
    values: &[f64],
    pool: Option<&ThreadPool>,
) -> Result<()> {
    if values.len() < SIMD_FINITE_THRESHOLD {
        return linearspan_core::validate_finite_slice_named(context, values).map_err(|error| {
            if let linearspan_core::Error::NonFiniteInput { index, .. } = error {
                return ArborError::InvalidFloat {
                    context,
                    index,
                    value: values[index],
                };
            }
            ArborError::matrix(context, error)
        });
    }

    let num_blocks = values.len().div_ceil(FINITE_BLOCK_LEN);
    if let Some(pool) =
        pool.filter(|p| p.num_threads() > 1 && values.len() >= PARALLEL_FINITE_THRESHOLD)
    {
        let earliest = AtomicUsize::new(usize::MAX);
        pool.for_each_range(num_blocks, PARALLEL_FINITE_MIN_BLOCKS, |blk_range| {
            for b in blk_range {
                let b_start = b * FINITE_BLOCK_LEN;
                if b_start >= earliest.load(Ordering::Relaxed) {
                    break;
                }
                let b_end = (b_start + FINITE_BLOCK_LEN).min(values.len());
                if !block_all_finite_f64(&values[b_start..b_end]) {
                    for (off, &v) in values[b_start..b_end].iter().enumerate() {
                        if !v.is_finite() {
                            earliest.fetch_min(b_start + off, Ordering::Relaxed);
                            return;
                        }
                    }
                }
            }
        });
        let idx = earliest.load(Ordering::Relaxed);
        if idx != usize::MAX {
            return Err(ArborError::InvalidFloat {
                context,
                index: idx,
                value: values[idx],
            });
        }
        return Ok(());
    }

    for b in 0..num_blocks {
        let b_start = b * FINITE_BLOCK_LEN;
        let b_end = (b_start + FINITE_BLOCK_LEN).min(values.len());
        if !block_all_finite_f64(&values[b_start..b_end]) {
            for (off, &v) in values[b_start..b_end].iter().enumerate() {
                if !v.is_finite() {
                    return Err(ArborError::InvalidFloat {
                        context,
                        index: b_start + off,
                        value: v,
                    });
                }
            }
        }
    }
    Ok(())
}

/// Validates that every `f32` entry in `values` is finite (`!is_nan() && !is_infinite()`),
/// returning [`ArborError::InvalidFloat`] at the earliest offending index with its exact value.
///
/// Uses `LinearSpan` directly on small slices (`< 16,384`) and runtime-dispatched AVX2/AVX-512
/// 2-op unsigned integer max-abs block scans on larger slices (`>= 16,384`).
#[inline]
pub fn validate_finite_slice_f32(context: &'static str, values: &[f32]) -> Result<()> {
    validate_finite_slice_f32_with_pool(context, values, None)
}

/// Pool-aware counterpart to [`validate_finite_slice_f32`], parallelizing across `pool` when
/// `values.len() >= 65_536` and `pool.num_threads() > 1` while guaranteeing bit-identical
/// earliest-offending-index reporting (`1T == NT`).
pub fn validate_finite_slice_f32_with_pool(
    context: &'static str,
    values: &[f32],
    pool: Option<&ThreadPool>,
) -> Result<()> {
    if values.len() < SIMD_FINITE_THRESHOLD {
        return linearspan_core::validate_finite_slice_f32_named(context, values).map_err(
            |error| {
                if let linearspan_core::Error::NonFiniteInput { index, .. } = error {
                    return ArborError::InvalidFloat {
                        context,
                        index,
                        value: f64::from(values[index]),
                    };
                }
                ArborError::matrix(context, error)
            },
        );
    }

    let num_blocks = values.len().div_ceil(FINITE_BLOCK_LEN);
    if let Some(pool) =
        pool.filter(|p| p.num_threads() > 1 && values.len() >= PARALLEL_FINITE_THRESHOLD)
    {
        let earliest = AtomicUsize::new(usize::MAX);
        pool.for_each_range(num_blocks, PARALLEL_FINITE_MIN_BLOCKS, |blk_range| {
            for b in blk_range {
                let b_start = b * FINITE_BLOCK_LEN;
                if b_start >= earliest.load(Ordering::Relaxed) {
                    break;
                }
                let b_end = (b_start + FINITE_BLOCK_LEN).min(values.len());
                if !block_all_finite_f32(&values[b_start..b_end]) {
                    for (off, &v) in values[b_start..b_end].iter().enumerate() {
                        if !v.is_finite() {
                            earliest.fetch_min(b_start + off, Ordering::Relaxed);
                            return;
                        }
                    }
                }
            }
        });
        let idx = earliest.load(Ordering::Relaxed);
        if idx != usize::MAX {
            return Err(ArborError::InvalidFloat {
                context,
                index: idx,
                value: f64::from(values[idx]),
            });
        }
        return Ok(());
    }

    for b in 0..num_blocks {
        let b_start = b * FINITE_BLOCK_LEN;
        let b_end = (b_start + FINITE_BLOCK_LEN).min(values.len());
        if !block_all_finite_f32(&values[b_start..b_end]) {
            for (off, &v) in values[b_start..b_end].iter().enumerate() {
                if !v.is_finite() {
                    return Err(ArborError::InvalidFloat {
                        context,
                        index: b_start + off,
                        value: f64::from(v),
                    });
                }
            }
        }
    }
    Ok(())
}

/// Native-width finiteness fast-reject before checking infinity, avoiding `f32 -> f64`
/// widening on finite cells in hot validation loops.
#[inline(always)]
fn is_inf_native<T: FloatElement>(v: T) -> bool {
    !v.is_finite_val() && v.to_f64().is_infinite()
}

/// Validates a single feature row slice for length parity (`expected_len`) and absence of `±inf`.
///
/// `NaN` values are explicitly permitted because tree models treat `NaN` as missing values.
#[inline]
pub fn validate_slice_no_inf<T: FloatElement>(
    row: &[T],
    expected_len: usize,
    context: &'static str,
) -> Result<()> {
    if row.len() != expected_len {
        return Err(ArborError::ShapeMismatch {
            context,
            expected: expected_len,
            actual: row.len(),
        });
    }
    for (col, &raw) in row.iter().enumerate() {
        if is_inf_native(raw) {
            return Err(ArborError::InvalidFloat {
                context,
                index: col,
                value: raw.to_f64(),
            });
        }
    }
    Ok(())
}

/// Packs `(row, col)` (each `< u32::MAX`) into a lexicographically sortable `u64` key strictly
/// less than `u64::MAX`.
#[inline(always)]
fn pack_row_col_key(row: usize, col: usize) -> u64 {
    ((row as u64) << 32) | (col as u64)
}

/// Validates all cells of a [`RowMajorView`] for `±inf`, returning the lexicographically earliest
/// `(row, col)` violation deterministically across `1..=N` threads with zero heap allocations.
///
/// `NaN` values are permitted (missing-value routing).
pub fn validate_row_major_no_inf<T: FloatElement>(
    view: RowMajorView<'_, T>,
    pool: Option<&ThreadPool>,
    context: &'static str,
) -> Result<()> {
    let n_rows = view.n_rows();
    let n_cols = view.n_cols();
    let data = view.data();

    let Some(pool) = pool.filter(|p| {
        p.num_threads() > 1 && n_rows.saturating_mul(n_cols) >= PARALLEL_VALIDATE_CELLS
    }) else {
        for r in 0..n_rows {
            let row_slice = &data[r * n_cols..(r + 1) * n_cols];
            for (c, &raw) in row_slice.iter().enumerate() {
                if is_inf_native(raw) {
                    return Err(ArborError::InvalidFloat {
                        context,
                        index: r.saturating_mul(n_cols).saturating_add(c),
                        value: raw.to_f64(),
                    });
                }
            }
        }
        return Ok(());
    };

    let earliest = AtomicU64::new(u64::MAX);
    let min_grain = dense_validate_min_grain(n_cols);

    pool.for_each_range(n_rows, min_grain, |row_range| {
        for r in row_range {
            if pack_row_col_key(r, 0) >= earliest.load(Ordering::Relaxed) {
                break;
            }
            let row_slice = &data[r * n_cols..(r + 1) * n_cols];
            for (c, &raw) in row_slice.iter().enumerate() {
                if is_inf_native(raw) {
                    earliest.fetch_min(pack_row_col_key(r, c), Ordering::Relaxed);
                    return;
                }
            }
        }
    });

    let best = earliest.load(Ordering::Relaxed);
    if best != u64::MAX {
        let row = (best >> 32) as usize;
        let col = (best & 0xFFFF_FFFF) as usize;
        let val = view.get(row, col)?.to_f64();
        return Err(ArborError::InvalidFloat {
            context,
            index: row.saturating_mul(n_cols).saturating_add(col),
            value: val,
        });
    }
    Ok(())
}

/// Validates all cells of a [`ColMajorView`] for `±inf`, returning the lexicographically earliest
/// `(row, col)` violation deterministically across `1..=N` threads with zero heap allocations.
///
/// `NaN` values are permitted (missing-value routing).
pub fn validate_col_major_no_inf<T: FloatElement>(
    view: ColMajorView<'_, T>,
    pool: Option<&ThreadPool>,
    context: &'static str,
) -> Result<()> {
    let n_rows = view.n_rows();
    let n_cols = view.n_cols();

    let Some(pool) = pool.filter(|p| {
        p.num_threads() > 1 && n_rows.saturating_mul(n_cols) >= PARALLEL_VALIDATE_CELLS
    }) else {
        let mut best_row = n_rows;
        let mut best_col = 0usize;
        let mut best_val = 0.0_f64;
        for c in 0..n_cols {
            if best_row == 0 {
                break;
            }
            let col_slice = view.col_slice(c, 0..best_row)?;
            for (r, &raw) in col_slice.iter().enumerate() {
                if is_inf_native(raw) {
                    best_row = r;
                    best_col = c;
                    best_val = raw.to_f64();
                    break;
                }
            }
        }
        if best_row < n_rows {
            return Err(ArborError::InvalidFloat {
                context,
                index: best_row.saturating_mul(n_cols).saturating_add(best_col),
                value: best_val,
            });
        }
        return Ok(());
    };

    let earliest = AtomicU64::new(u64::MAX);
    let min_grain = dense_validate_min_grain(n_cols);

    pool.for_each_range(n_rows, min_grain, |row_range| {
        let start_r = row_range.start;
        if pack_row_col_key(start_r, 0) >= earliest.load(Ordering::Relaxed) {
            return;
        }
        let mut local_limit = row_range.end - start_r;
        let mut local_best = u64::MAX;
        for c in 0..n_cols {
            if local_limit == 0 {
                break;
            }
            let global_best = earliest.load(Ordering::Relaxed);
            let global_best_row = (global_best >> 32) as usize;
            if global_best != u64::MAX {
                if global_best_row < start_r {
                    break;
                }
                let global_cap = (global_best_row - start_r).saturating_add(1);
                if global_cap < local_limit {
                    local_limit = global_cap;
                }
            }
            if let Ok(col_slice) = view.col_slice(c, start_r..start_r + local_limit) {
                for (off, &raw) in col_slice.iter().enumerate() {
                    if is_inf_native(raw) {
                        let key = pack_row_col_key(start_r + off, c);
                        if key < local_best {
                            local_best = key;
                            local_limit = off;
                        }
                        break;
                    }
                }
            }
        }
        if local_best != u64::MAX {
            earliest.fetch_min(local_best, Ordering::Relaxed);
        }
    });

    let best = earliest.load(Ordering::Relaxed);
    if best != u64::MAX {
        let row = (best >> 32) as usize;
        let col = (best & 0xFFFF_FFFF) as usize;
        let val = view.get(row, col)?.to_f64();
        return Err(ArborError::InvalidFloat {
            context,
            index: row.saturating_mul(n_cols).saturating_add(col),
            value: val,
        });
    }
    Ok(())
}

/// Validates all explicitly stored entries of a [`CsrView`] for `±inf`, returning the
/// lexicographically earliest `(row, col)` violation deterministically across `1..=N` threads
/// with zero heap allocations.
///
/// `NaN` values are permitted (missing-value routing).
pub fn validate_csr_no_inf<T: FloatElement>(
    view: CsrView<'_, T>,
    pool: Option<&ThreadPool>,
    context: &'static str,
) -> Result<()> {
    let n_rows = view.n_rows();
    let n_cols = view.n_cols();
    let base = view.base_offset();
    let indptr = view.indptr();
    let indices = view.indices();
    let values = view.values();

    #[cfg(not(miri))]
    let parallel_eligible = values.len() >= PARALLEL_VALIDATE_CELLS || n_rows >= 4096;
    #[cfg(miri)]
    let parallel_eligible = values.len() >= 64 || n_rows >= 32;

    let Some(pool) = pool.filter(|p| p.num_threads() > 1 && parallel_eligible) else {
        for r in 0..n_rows {
            let start = indptr[r] - base;
            let end = indptr[r + 1] - base;
            for (&col, &raw) in indices[start..end].iter().zip(&values[start..end]) {
                if is_inf_native(raw) {
                    return Err(ArborError::InvalidFloat {
                        context,
                        index: r.saturating_mul(n_cols).saturating_add(col as usize),
                        value: raw.to_f64(),
                    });
                }
            }
        }
        return Ok(());
    };

    let earliest = AtomicU64::new(u64::MAX);
    let min_grain = CSR_VALIDATE_MIN_GRAIN;

    pool.for_each_range(n_rows, min_grain, |row_range| {
        for r in row_range {
            if pack_row_col_key(r, 0) >= earliest.load(Ordering::Relaxed) {
                break;
            }
            let start = indptr[r] - base;
            let end = indptr[r + 1] - base;
            for (&col, &raw) in indices[start..end].iter().zip(&values[start..end]) {
                if is_inf_native(raw) {
                    earliest.fetch_min(pack_row_col_key(r, col as usize), Ordering::Relaxed);
                    return;
                }
            }
        }
    });

    let best = earliest.load(Ordering::Relaxed);
    if best != u64::MAX {
        let row = (best >> 32) as usize;
        let col = (best & 0xFFFF_FFFF) as usize;
        let val = view.get_or_zero(row, col)?;
        return Err(ArborError::InvalidFloat {
            context,
            index: row.saturating_mul(n_cols).saturating_add(col),
            value: val,
        });
    }
    Ok(())
}

/// Validates any [`RowBlockView`] for absence of `±inf`, returning the lexicographically earliest
/// `(row, col)` violation deterministically across `1..=N` threads with zero heap allocations.
///
/// `NaN` values are permitted (missing-value routing).
pub fn validate_row_block_no_inf(
    view: RowBlockView<'_>,
    pool: Option<&ThreadPool>,
    context: &'static str,
) -> Result<()> {
    match view {
        RowBlockView::RowMajorF32(v) => validate_row_major_no_inf(v, pool, context),
        RowBlockView::RowMajorF64(v) => validate_row_major_no_inf(v, pool, context),
        RowBlockView::ColMajorF32(v) => validate_col_major_no_inf(v, pool, context),
        RowBlockView::ColMajorF64(v) => validate_col_major_no_inf(v, pool, context),
        RowBlockView::CsrF32(v) => validate_csr_no_inf(v, pool, context),
        RowBlockView::CsrF64(v) => validate_csr_no_inf(v, pool, context),
    }
}

fn validate_matrix_dims(context: &'static str, n_rows: usize, n_cols: usize) -> Result<()> {
    if n_rows == 0 {
        return Err(ArborError::InvalidData {
            context,
            reason: "n_rows must be >= 1, got 0".to_string(),
        });
    }
    if n_cols == 0 {
        return Err(ArborError::InvalidData {
            context,
            reason: "n_cols must be >= 1, got 0".to_string(),
        });
    }
    if u32::try_from(n_rows).is_err() {
        return Err(ArborError::InvalidData {
            context,
            reason: format!("n_rows ({n_rows}) exceeds u32::MAX"),
        });
    }
    if u32::try_from(n_cols).is_err() {
        return Err(ArborError::InvalidData {
            context,
            reason: format!("n_cols ({n_cols}) exceeds u32::MAX"),
        });
    }
    Ok(())
}

// LinearSpan permits empty subviews. A dataset block must contain a row.
fn require_rows(context: &'static str, range: &Range<usize>) -> Result<()> {
    if range.is_empty() {
        return Err(ArborError::InvalidData {
            context,
            reason: format!("row range {range:?} must be non-empty"),
        });
    }
    Ok(())
}

/// Validated zero-copy row-major matrix view (`data[row * n_cols + col]`).
#[derive(Clone, Copy, Debug)]
pub struct RowMajorView<'a, T: FloatElement>(MatRef<'a, T>);

impl<'a, T: FloatElement> RowMajorView<'a, T> {
    /// Constructs a validated zero-copy row-major view over `data`.
    ///
    /// Rejects zero dimensions, dimensions exceeding `u32::MAX`, `n_rows * n_cols` overflow,
    /// and buffer length mismatches.
    pub fn try_new(data: &'a [T], n_rows: usize, n_cols: usize) -> Result<Self> {
        const CTX: &str = "RowMajorView::try_new";
        validate_matrix_dims(CTX, n_rows, n_cols)?;
        MatRef::from_row_major_slice(data, n_rows, n_cols)
            .map(Self)
            .map_err(|e| ArborError::matrix(CTX, e))
    }

    /// Returns the number of rows (`>= 1`).
    #[inline]
    pub const fn n_rows(&self) -> usize {
        self.0.nrows()
    }

    /// Returns the number of columns (`>= 1`).
    #[inline]
    pub const fn n_cols(&self) -> usize {
        self.0.ncols()
    }

    /// Returns the underlying row-major slice of length `n_rows * n_cols`.
    #[inline]
    pub const fn data(&self) -> &'a [T] {
        self.0.as_storage_slice()
    }

    /// Returns the contiguous slice for `row` (`0..n_rows`).
    #[inline]
    pub fn row(&self, row: usize) -> Result<&'a [T]> {
        self.0
            .row(row)
            .map(MatRef::as_storage_slice)
            .map_err(|e| ArborError::matrix("RowMajorView::row", e))
    }

    /// Returns the element at `(row, col)`.
    #[inline]
    pub fn get(&self, row: usize, col: usize) -> Result<T> {
        self.0.get(row, col).ok_or_else(|| ArborError::InvalidData {
            context: "RowMajorView::get",
            reason: format!(
                "index ({row}, {col}) out of bounds for {:?}",
                self.0.shape()
            ),
        })
    }

    /// Returns an iterator over contiguous row slices of length `n_cols`.
    #[inline]
    pub fn rows_iter(&self) -> core::slice::ChunksExact<'a, T> {
        self.data().chunks_exact(self.n_cols())
    }

    /// Returns a zero-copy sub-view covering the non-empty row range `range`.
    pub fn slice_rows(&self, range: Range<usize>) -> Result<Self> {
        const CTX: &str = "RowMajorView::slice_rows";
        require_rows(CTX, &range)?;
        self.0
            .subrows(range.start, range.len())
            .map(Self)
            .map_err(|e| ArborError::matrix(CTX, e))
    }
}

/// Iterator over contiguous column slices of a [`ColMajorView`], respecting strided row slicing.
#[derive(Clone, Debug)]
pub struct ColMajorColsIter<'a, T: FloatElement> {
    // The final column has no trailing gap in a MatRef storage span.
    chunks: core::slice::Chunks<'a, T>,
    n_rows: usize,
}

impl<'a, T: FloatElement> Iterator for ColMajorColsIter<'a, T> {
    type Item = &'a [T];

    #[inline]
    fn next(&mut self) -> Option<Self::Item> {
        self.chunks.next().map(|col_buf| &col_buf[..self.n_rows])
    }

    #[inline]
    fn size_hint(&self) -> (usize, Option<usize>) {
        self.chunks.size_hint()
    }
}

impl<'a, T: FloatElement> DoubleEndedIterator for ColMajorColsIter<'a, T> {
    #[inline]
    fn next_back(&mut self) -> Option<Self::Item> {
        self.chunks
            .next_back()
            .map(|col_buf| &col_buf[..self.n_rows])
    }
}

impl<'a, T: FloatElement> ExactSizeIterator for ColMajorColsIter<'a, T> {
    #[inline]
    fn len(&self) -> usize {
        self.chunks.len()
    }
}

impl<'a, T: FloatElement> core::iter::FusedIterator for ColMajorColsIter<'a, T> {}

/// Validated zero-copy column-major matrix view (`data[col * col_stride + row]`).
///
/// Supports `O(1)` zero-copy [`ColMajorView::slice_rows`] via a strided [`MatRef`]
/// while keeping each column slice strictly contiguous in memory.
#[derive(Clone, Copy, Debug)]
pub struct ColMajorView<'a, T: FloatElement>(MatRef<'a, T>);

impl<'a, T: FloatElement> ColMajorView<'a, T> {
    /// Constructs a validated zero-copy column-major view over `data`.
    ///
    /// Rejects zero dimensions, dimensions exceeding `u32::MAX`, `n_rows * n_cols` overflow,
    /// and buffer length mismatches.
    pub fn try_new(data: &'a [T], n_rows: usize, n_cols: usize) -> Result<Self> {
        const CTX: &str = "ColMajorView::try_new";
        validate_matrix_dims(CTX, n_rows, n_cols)?;
        MatRef::from_col_major_slice(data, n_rows, n_cols)
            .map(Self)
            .map_err(|e| ArborError::matrix(CTX, e))
    }

    /// Borrows a column-major matrix with unit row stride and optional padding.
    ///
    /// Column `c` starts at `c * col_stride` elements. Columns must not overlap.
    /// Only the logical rows of the last column are required. Any trailing
    /// padding is excluded from the view.
    pub fn try_new_strided(
        data: &'a [T],
        n_rows: usize,
        n_cols: usize,
        col_stride: usize,
    ) -> Result<Self> {
        const CTX: &str = "ColMajorView::try_new_strided";
        validate_matrix_dims(CTX, n_rows, n_cols)?;
        if col_stride < n_rows {
            return Err(ArborError::InvalidData {
                context: CTX,
                reason: format!("col_stride ({col_stride}) must be >= n_rows ({n_rows})"),
            });
        }
        MatRef::from_strided_slice(data, n_rows, n_cols, 1, col_stride)
            .map(Self)
            .map_err(|e| ArborError::matrix(CTX, e))
    }

    /// Returns the number of rows (`>= 1`).
    #[inline]
    pub const fn n_rows(&self) -> usize {
        self.0.nrows()
    }

    /// Returns the number of columns (`>= 1`).
    #[inline]
    pub const fn n_cols(&self) -> usize {
        self.0.ncols()
    }

    /// Returns the element stride between consecutive columns (`>= n_rows`).
    #[inline]
    pub const fn col_stride(&self) -> usize {
        self.0.col_stride()
    }

    /// Returns the flat contiguous column-major slice of length `n_rows * n_cols` if this view
    /// is unstrided (`col_stride == n_rows`), or `None` for row-sliced
    /// strided sub-views.
    #[inline]
    pub const fn contiguous_data(&self) -> Option<&'a [T]> {
        if self.col_stride() == self.n_rows() {
            self.0.try_as_col_major_slice()
        } else {
            None
        }
    }

    #[inline]
    pub(crate) fn matrix(self) -> MatRef<'a, T> {
        self.0
    }

    /// Stage a packed or padded row tile with a single widening transpose.
    pub(crate) fn copy_rows_to_f64(
        &self,
        start: usize,
        count: usize,
        stride: usize,
        out: &mut [f64],
    ) -> Result<()> {
        const CTX: &str = "ColMajorView::copy_rows_to_f64";
        let src = self
            .0
            .subrows(start, count)
            .map_err(|e| ArborError::matrix(CTX, e))?;
        let dst = MatMut::from_strided_slice_mut(out, count, self.n_cols(), stride, 1)
            .map_err(|e| ArborError::matrix(CTX, e))?;
        linearspan_blas::transpose_tile_col_to_row_widening(src, dst)
            .map_err(|e| ArborError::matrix(CTX, e))
    }

    /// Returns the contiguous slice for column `col` (`0..n_cols`).
    #[inline]
    pub fn col(&self, col: usize) -> Result<&'a [T]> {
        self.0
            .col(col)
            .map(MatRef::as_storage_slice)
            .map_err(|e| ArborError::matrix("ColMajorView::col", e))
    }

    /// Returns a contiguous row sub-slice `rows` inside column `col`.
    #[inline]
    pub fn col_slice(&self, col: usize, rows: Range<usize>) -> Result<&'a [T]> {
        self.0
            .col(col)
            .map_err(|e| ArborError::matrix("ColMajorView::col_slice", e))?
            .as_storage_slice()
            .get(rows.clone())
            .ok_or_else(|| ArborError::InvalidData {
                context: "ColMajorView::col_slice",
                reason: format!(
                    "row range {rows:?} out of bounds for n_rows={}",
                    self.n_rows()
                ),
            })
    }

    /// Returns the element at `(row, col)`.
    #[inline]
    pub fn get(&self, row: usize, col: usize) -> Result<T> {
        self.0.get(row, col).ok_or_else(|| ArborError::InvalidData {
            context: "ColMajorView::get",
            reason: format!(
                "index ({row}, {col}) out of bounds for {:?}",
                self.0.shape()
            ),
        })
    }

    /// Returns an iterator over contiguous column slices of length `n_rows`, respecting strided
    /// row slicing.
    #[inline]
    pub fn cols_iter(&self) -> ColMajorColsIter<'a, T> {
        ColMajorColsIter {
            chunks: self.0.as_storage_slice().chunks(self.col_stride()),
            n_rows: self.n_rows(),
        }
    }

    /// Returns an `O(1)` zero-copy strided sub-view covering the non-empty row range `range`.
    pub fn slice_rows(&self, range: Range<usize>) -> Result<Self> {
        const CTX: &str = "ColMajorView::slice_rows";
        require_rows(CTX, &range)?;
        self.0
            .subrows(range.start, range.len())
            .map(Self)
            .map_err(|e| ArborError::matrix(CTX, e))
    }
}

/// Validated zero-copy Compressed Sparse Row (CSR) matrix view where omitted entries denote
/// exact `0.0`.
///
/// Row offsets are interpreted relative to `indptr[0]`: row `r` occupies
/// `(indptr[r] - indptr[0]) .. (indptr[r + 1] - indptr[0])` inside `indices` and `values`.
/// This enables `O(1)` zero-copy, zero-allocation [`CsrView::slice_rows`] even when
/// `indptr[0] > 0`.
#[derive(Clone, Copy, Debug)]
pub struct CsrView<'a, T: FloatElement>(CsrStorage<'a, T>);

impl<'a, T: FloatElement> CsrView<'a, T> {
    /// Constructs a validated zero-copy CSR view.
    ///
    /// Enforces:
    /// - `1 <= n_rows <= u32::MAX` and `1 <= n_cols <= u32::MAX`,
    /// - `indptr.len() == n_rows + 1` and `indices.len() == values.len()`,
    /// - monotonic `indptr[r] <= indptr[r + 1]` and `indptr[n_rows] - indptr[0] == values.len()`,
    /// - strictly increasing column indices `indices[k - 1] < indices[k] < n_cols as u32`
    ///   within every row (rejecting duplicates, unsorted columns, and out-of-bounds indices).
    pub fn try_new(
        n_rows: usize,
        n_cols: usize,
        indptr: &'a [usize],
        indices: &'a [u32],
        values: &'a [T],
    ) -> Result<Self> {
        validate_matrix_dims("CsrView::try_new", n_rows, n_cols)?;
        CsrStorage::new(n_rows, n_cols, indptr, indices, values)
            .map(Self)
            .map_err(|error| {
                // Preserve ArborSum's buffer-specific diagnostics and length precedence.
                // Only inspect malformed inputs here, never rescan a valid CSR block.
                if n_rows.checked_add(1) != Some(indptr.len()) {
                    return ArborError::matrix("CsrView::indptr", error);
                }
                if indices.len() != values.len() {
                    return ArborError::ShapeMismatch {
                        context: "CsrView::indices",
                        expected: values.len(),
                        actual: indices.len(),
                    };
                }
                let context = if matches!(error, linearspan_core::Error::DimensionMismatch { .. }) {
                    "CsrView::values"
                } else if indptr.windows(2).any(|pair| pair[0] > pair[1]) {
                    "CsrView::indptr"
                } else {
                    "CsrView::indices"
                };
                ArborError::matrix(context, error)
            })
    }

    /// Returns the number of rows (`>= 1`).
    #[inline]
    pub const fn n_rows(&self) -> usize {
        self.0.nrows()
    }

    /// Returns the number of columns (`>= 1`).
    #[inline]
    pub const fn n_cols(&self) -> usize {
        self.0.ncols()
    }

    /// Returns the number of explicitly stored entries in this view.
    #[inline]
    pub const fn nnz(&self) -> usize {
        self.0.nnz()
    }

    /// Returns the relative base offset `indptr[0]`.
    #[inline]
    pub const fn base_offset(&self) -> usize {
        self.0.base_offset()
    }

    /// Returns the raw `indptr` slice of length `n_rows + 1`.
    #[inline]
    pub const fn indptr(&self) -> &'a [usize] {
        self.0.indptr()
    }

    /// Returns the explicitly stored column indices aligned 1:1 with [`Self::values`].
    #[inline]
    pub const fn indices(&self) -> &'a [u32] {
        self.0.indices()
    }

    /// Returns the explicitly stored values aligned 1:1 with [`Self::indices`].
    #[inline]
    pub const fn values(&self) -> &'a [T] {
        self.0.values()
    }

    /// Returns the fraction of explicitly stored entries over `n_rows * n_cols`.
    #[inline]
    pub fn density(&self) -> f64 {
        self.nnz() as f64 / (self.n_rows() as f64 * self.n_cols() as f64)
    }

    /// Returns the relative range into `indices()` / `values()` for `row`.
    #[inline]
    pub fn row_range(&self, row: usize) -> Result<Range<usize>> {
        self.0.row_range(row).ok_or_else(|| self.invalid_row(row))
    }

    #[cold]
    fn invalid_row(&self, row: usize) -> ArborError {
        ArborError::InvalidData {
            context: "CsrView::row_range",
            reason: format!("row index {row} out of bounds for n_rows={}", self.n_rows()),
        }
    }

    /// Returns `(col_indices, values)` for all explicitly stored entries in `row`.
    #[inline]
    pub fn row(&self, row: usize) -> Result<(&'a [u32], &'a [T])> {
        self.0.row_entries(row).ok_or_else(|| self.invalid_row(row))
    }

    fn scatter_rows(&self, dst: &mut [f64]) -> Result<()> {
        self.0
            .to_dense_row_major_f64_into(dst)
            .map_err(|e| ArborError::matrix("RowBlockView::copy_to_row_major_f64", e))
    }

    /// Looks up `(row, col)`, returning `Ok(Some(val))` if explicitly stored or `Ok(None)`
    /// if omitted (implicit `0.0`).
    #[inline]
    pub fn get(&self, row: usize, col: usize) -> Result<Option<T>> {
        if col >= self.n_cols() {
            return Err(ArborError::InvalidData {
                context: "CsrView::get",
                reason: format!("col index {col} out of bounds for n_cols={}", self.n_cols()),
            });
        }
        if row >= self.n_rows() {
            return Err(self.invalid_row(row));
        }
        Ok(self.0.get(row, col))
    }

    /// Looks up `(row, col)` as `f64`, returning `0.0` for omitted entries.
    #[inline]
    pub fn get_or_zero(&self, row: usize, col: usize) -> Result<f64> {
        Ok(self.get(row, col)?.map_or(0.0, FloatElement::to_f64))
    }

    /// Returns a zero-copy, zero-allocation sub-view covering the non-empty row range `range`.
    ///
    /// Preserves the sliced `indptr[range.start..=range.end]` verbatim using `indptr[0]`
    /// as the relative base offset for the sub-view.
    pub fn slice_rows(&self, range: Range<usize>) -> Result<Self> {
        const CTX: &str = "CsrView::slice_rows";
        require_rows(CTX, &range)?;
        self.0
            .slice_rows(range)
            .map(Self)
            .map_err(|e| ArborError::matrix(CTX, e))
    }
}

impl<'a> CsrView<'a, f32> {
    /// Borrows a validated zero-copy [`CsrView`] from a [`CsrMatrix`].
    pub fn from_csr_matrix(csr: &'a CsrMatrix) -> Result<Self> {
        Self::try_new(
            csr.n_rows,
            csr.n_cols,
            &csr.indptr,
            &csr.indices,
            &csr.values,
        )
    }
}

impl<'a> TryFrom<&'a CsrMatrix> for CsrView<'a, f32> {
    type Error = ArborError;

    #[inline]
    fn try_from(csr: &'a CsrMatrix) -> Result<Self> {
        Self::from_csr_matrix(csr)
    }
}

impl CsrMatrix {
    /// Borrows a validated zero-copy [`CsrView`] over this sparse matrix.
    #[inline]
    pub fn as_view(&self) -> Result<CsrView<'_, f32>> {
        CsrView::from_csr_matrix(self)
    }
}

/// Polymorphic zero-copy row-block view for streaming ingestion and quantization.
#[derive(Clone, Copy, Debug)]
pub enum RowBlockView<'a> {
    /// Row-major `f32` matrix view.
    RowMajorF32(RowMajorView<'a, f32>),
    /// Row-major `f64` matrix view.
    RowMajorF64(RowMajorView<'a, f64>),
    /// Column-major `f32` matrix view.
    ColMajorF32(ColMajorView<'a, f32>),
    /// Column-major `f64` matrix view.
    ColMajorF64(ColMajorView<'a, f64>),
    /// Compressed Sparse Row `f32` matrix view.
    CsrF32(CsrView<'a, f32>),
    /// Compressed Sparse Row `f64` matrix view.
    CsrF64(CsrView<'a, f64>),
}

impl<'a> RowBlockView<'a> {
    /// Returns the number of rows in this block (`>= 1`).
    #[inline]
    pub const fn n_rows(&self) -> usize {
        match self {
            Self::RowMajorF32(v) => v.n_rows(),
            Self::RowMajorF64(v) => v.n_rows(),
            Self::ColMajorF32(v) => v.n_rows(),
            Self::ColMajorF64(v) => v.n_rows(),
            Self::CsrF32(v) => v.n_rows(),
            Self::CsrF64(v) => v.n_rows(),
        }
    }

    /// Returns the number of columns in this block (`>= 1`).
    #[inline]
    pub const fn n_cols(&self) -> usize {
        match self {
            Self::RowMajorF32(v) => v.n_cols(),
            Self::RowMajorF64(v) => v.n_cols(),
            Self::ColMajorF32(v) => v.n_cols(),
            Self::ColMajorF64(v) => v.n_cols(),
            Self::CsrF32(v) => v.n_cols(),
            Self::CsrF64(v) => v.n_cols(),
        }
    }

    /// Returns `true` if this block is backed by a CSR sparse view.
    #[inline]
    pub const fn is_sparse(&self) -> bool {
        matches!(self, Self::CsrF32(_) | Self::CsrF64(_))
    }

    /// Returns the element at `(row, col)` widened to `f64` (`0.0` for omitted CSR entries).
    #[inline]
    pub fn get_f64(&self, row: usize, col: usize) -> Result<f64> {
        match self {
            Self::RowMajorF32(v) => Ok(v.get(row, col)?.to_f64()),
            Self::RowMajorF64(v) => v.get(row, col),
            Self::ColMajorF32(v) => Ok(v.get(row, col)?.to_f64()),
            Self::ColMajorF64(v) => v.get(row, col),
            Self::CsrF32(v) => v.get_or_zero(row, col),
            Self::CsrF64(v) => v.get_or_zero(row, col),
        }
    }

    /// Copies this block into a packed row-major buffer, widening `f32` and
    /// filling omitted CSR entries with positive zero. Missing values are preserved.
    /// Rejects a destination of any length other than `n_rows * n_cols` before writing.
    pub fn copy_to_row_major_f64(&self, dst: &mut [f64]) -> Result<()> {
        const CTX: &str = "RowBlockView::copy_to_row_major_f64";
        let (rows, cols) = (self.n_rows(), self.n_cols());
        check_slice_shape(CTX, dst.len(), rows, cols)?;
        match self {
            Self::RowMajorF32(v) => linearspan_blas::widen_f32_to_f64(v.data(), dst)
                .map_err(|e| ArborError::matrix(CTX, e))?,
            Self::RowMajorF64(v) => dst.copy_from_slice(v.data()),
            Self::ColMajorF32(v) => v.copy_rows_to_f64(0, rows, cols, dst)?,
            Self::ColMajorF64(v) => v.copy_rows_to_f64(0, rows, cols, dst)?,
            Self::CsrF32(v) => v.scatter_rows(dst)?,
            Self::CsrF64(v) => v.scatter_rows(dst)?,
        }
        Ok(())
    }

    /// Returns an `O(1)` zero-copy sub-block covering the non-empty row range `range`.
    #[inline]
    pub fn slice_rows(&self, range: Range<usize>) -> Result<Self> {
        match self {
            Self::RowMajorF32(v) => Ok(Self::RowMajorF32(v.slice_rows(range)?)),
            Self::RowMajorF64(v) => Ok(Self::RowMajorF64(v.slice_rows(range)?)),
            Self::ColMajorF32(v) => Ok(Self::ColMajorF32(v.slice_rows(range)?)),
            Self::ColMajorF64(v) => Ok(Self::ColMajorF64(v.slice_rows(range)?)),
            Self::CsrF32(v) => Ok(Self::CsrF32(v.slice_rows(range)?)),
            Self::CsrF64(v) => Ok(Self::CsrF64(v.slice_rows(range)?)),
        }
    }
}

impl<'a> From<RowMajorView<'a, f32>> for RowBlockView<'a> {
    #[inline]
    fn from(view: RowMajorView<'a, f32>) -> Self {
        Self::RowMajorF32(view)
    }
}

impl<'a> From<RowMajorView<'a, f64>> for RowBlockView<'a> {
    #[inline]
    fn from(view: RowMajorView<'a, f64>) -> Self {
        Self::RowMajorF64(view)
    }
}

impl<'a> From<ColMajorView<'a, f32>> for RowBlockView<'a> {
    #[inline]
    fn from(view: ColMajorView<'a, f32>) -> Self {
        Self::ColMajorF32(view)
    }
}

impl<'a> From<ColMajorView<'a, f64>> for RowBlockView<'a> {
    #[inline]
    fn from(view: ColMajorView<'a, f64>) -> Self {
        Self::ColMajorF64(view)
    }
}

impl<'a> From<CsrView<'a, f32>> for RowBlockView<'a> {
    #[inline]
    fn from(view: CsrView<'a, f32>) -> Self {
        Self::CsrF32(view)
    }
}

impl<'a> From<CsrView<'a, f64>> for RowBlockView<'a> {
    #[inline]
    fn from(view: CsrView<'a, f64>) -> Self {
        Self::CsrF64(view)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn assert_send_sync<T: Send + Sync>() {}

    #[test]
    fn views_are_send_and_sync() {
        assert_send_sync::<RowMajorView<'_, f32>>();
        assert_send_sync::<RowMajorView<'_, f64>>();
        assert_send_sync::<ColMajorView<'_, f32>>();
        assert_send_sync::<ColMajorView<'_, f64>>();
        assert_send_sync::<ColMajorColsIter<'_, f32>>();
        assert_send_sync::<ColMajorColsIter<'_, f64>>();
        assert_send_sync::<CsrView<'_, f32>>();
        assert_send_sync::<CsrView<'_, f64>>();
        assert_send_sync::<RowBlockView<'_>>();
    }

    #[test]
    fn float_element_preserves_special_and_subnormal_values() {
        let sub_f32 = f32::from_bits(1);
        assert_eq!(sub_f32.to_f64(), f64::from(sub_f32));
        assert!(f32::NAN.to_f64().is_nan());
        assert_eq!(f32::INFINITY.to_f64(), f64::INFINITY);
        assert_eq!(f32::NEG_INFINITY.to_f64(), f64::NEG_INFINITY);
        assert_eq!((-0.0f32).to_f64().to_bits(), (-0.0f64).to_bits());

        let sub_f64 = f64::from_bits(1);
        assert_eq!(sub_f64.to_f64().to_bits(), 1);
        assert!(f64::NAN.to_f64().is_nan());
        assert_eq!((-0.0f64).to_f64().to_bits(), (-0.0f64).to_bits());
    }

    #[test]
    fn row_major_view_validates_dims_overflow_and_shape() {
        let data = [1.0f32, 2.0, 3.0, 4.0, 5.0, 6.0];
        let view = RowMajorView::try_new(&data, 2, 3).unwrap();
        assert_eq!(view.n_rows(), 2);
        assert_eq!(view.n_cols(), 3);
        assert_eq!(view.data(), &data);
        assert_eq!(view.row(0).unwrap(), &[1.0, 2.0, 3.0]);
        assert_eq!(view.row(1).unwrap(), &[4.0, 5.0, 6.0]);
        assert_eq!(view.get(1, 2).unwrap(), 6.0);
        assert_eq!(view.rows_iter().count(), 2);

        // Zero dimensions.
        assert!(matches!(
            RowMajorView::try_new(&[] as &[f32], 0, 3),
            Err(ArborError::InvalidData { .. })
        ));
        assert!(matches!(
            RowMajorView::try_new(&[] as &[f32], 3, 0),
            Err(ArborError::InvalidData { .. })
        ));

        // Overflow and > u32::MAX dimensions.
        assert!(matches!(
            RowMajorView::try_new(&data, usize::MAX, 2),
            Err(ArborError::InvalidData { .. })
        ));
        assert!(matches!(
            RowMajorView::try_new(&data, 2, usize::MAX),
            Err(ArborError::InvalidData { .. })
        ));
        #[cfg(target_pointer_width = "64")]
        {
            assert!(matches!(
                RowMajorView::try_new(&data, (u32::MAX as usize) + 1, 1),
                Err(ArborError::InvalidData { .. })
            ));
            assert!(matches!(
                RowMajorView::try_new(&data, 1, (u32::MAX as usize) + 1),
                Err(ArborError::InvalidData { .. })
            ));
        }

        // Buffer length mismatch.
        assert!(matches!(
            RowMajorView::try_new(&data[..5], 2, 3),
            Err(ArborError::ShapeMismatch {
                expected: 6,
                actual: 5,
                ..
            })
        ));

        // Out-of-bounds accessors.
        assert!(matches!(view.row(2), Err(ArborError::InvalidData { .. })));
        assert!(matches!(
            view.get(2, 0),
            Err(ArborError::InvalidData { .. })
        ));
        assert!(matches!(
            view.get(0, 3),
            Err(ArborError::InvalidData { .. })
        ));
    }

    #[test]
    fn row_major_view_slice_rows_is_zero_copy_and_checked() {
        let data = [10.0f64, 11.0, 20.0, 21.0, 30.0, 31.0, 40.0, 41.0];
        let view = RowMajorView::try_new(&data, 4, 2).unwrap();
        let sub = view.slice_rows(1..3).unwrap();
        assert_eq!(sub.n_rows(), 2);
        assert_eq!(sub.n_cols(), 2);
        assert_eq!(sub.row(0).unwrap(), &[20.0, 21.0]);
        assert_eq!(sub.row(1).unwrap(), &[30.0, 31.0]);
        assert!(core::ptr::eq(sub.data().as_ptr(), &data[2]));

        // Nested slice.
        let nested = sub.slice_rows(1..2).unwrap();
        assert_eq!(nested.n_rows(), 1);
        assert_eq!(nested.row(0).unwrap(), &[30.0, 31.0]);
        assert!(core::ptr::eq(nested.data().as_ptr(), &data[4]));

        // Invalid slices (empty, inverted, OOB).
        assert!(matches!(
            view.slice_rows(2..2),
            Err(ArborError::InvalidData { .. })
        ));
        #[allow(clippy::reversed_empty_ranges)]
        let inverted = view.slice_rows(3..1);
        assert!(matches!(inverted, Err(ArborError::InvalidData { .. })));
        assert!(matches!(
            view.slice_rows(1..5),
            Err(ArborError::InvalidData { .. })
        ));
    }

    #[test]
    fn col_major_view_validates_dims_and_column_access() {
        // 3 rows x 2 cols stored column-major: col0=[1,2,3], col1=[4,5,6].
        let data = [1.0f64, 2.0, 3.0, 4.0, 5.0, 6.0];
        let view = ColMajorView::try_new(&data, 3, 2).unwrap();
        assert_eq!(view.n_rows(), 3);
        assert_eq!(view.n_cols(), 2);
        assert_eq!(view.col_stride(), 3);
        assert_eq!(view.contiguous_data(), Some(&data[..]));
        assert_eq!(view.col(0).unwrap(), &[1.0, 2.0, 3.0]);
        assert_eq!(view.col(1).unwrap(), &[4.0, 5.0, 6.0]);
        assert_eq!(view.col_slice(1, 1..3).unwrap(), &[5.0, 6.0]);
        assert_eq!(view.col_slice(0, 2..2).unwrap(), &[] as &[f64]);
        assert_eq!(view.get(2, 0).unwrap(), 3.0);
        assert_eq!(view.get(1, 1).unwrap(), 5.0);
        assert_eq!(view.cols_iter().len(), 2);
        assert_eq!(
            view.cols_iter().collect::<Vec<_>>(),
            vec![&[1.0, 2.0, 3.0][..], &[4.0, 5.0, 6.0][..]]
        );

        // Validation errors.
        assert!(matches!(
            ColMajorView::try_new(&[] as &[f64], 0, 2),
            Err(ArborError::InvalidData { .. })
        ));
        assert!(matches!(
            ColMajorView::try_new(&[] as &[f64], 2, 0),
            Err(ArborError::InvalidData { .. })
        ));
        assert!(matches!(
            ColMajorView::try_new(&data, usize::MAX, 2),
            Err(ArborError::InvalidData { .. })
        ));
        assert!(matches!(
            ColMajorView::try_new(&data[..4], 3, 2),
            Err(ArborError::ShapeMismatch {
                expected: 6,
                actual: 4,
                ..
            })
        ));
        assert!(matches!(view.col(2), Err(ArborError::InvalidData { .. })));
        assert!(matches!(
            view.get(3, 0),
            Err(ArborError::InvalidData { .. })
        ));
        assert!(matches!(
            view.get(0, 2),
            Err(ArborError::InvalidData { .. })
        ));
        assert!(matches!(
            view.col_slice(2, 0..1),
            Err(ArborError::InvalidData { .. })
        ));
        assert!(matches!(
            view.col_slice(0, 0..4),
            Err(ArborError::InvalidData { .. })
        ));
    }

    #[test]
    fn csr_view_enforces_all_structural_and_ordering_invariants() {
        // Valid 4x5 CSR matrix:
        // row 0: (0, 1.5), (3, -2.0)
        // row 1: empty
        // row 2: (1, NaN), (4, 7.0)
        // row 3: (2, 0.25)
        let indptr = [0usize, 2, 2, 4, 5];
        let indices = [0u32, 3, 1, 4, 2];
        let values = [1.5f32, -2.0, f32::NAN, 7.0, 0.25];

        let view = CsrView::try_new(4, 5, &indptr, &indices, &values).unwrap();
        assert_eq!(view.n_rows(), 4);
        assert_eq!(view.n_cols(), 5);
        assert_eq!(view.nnz(), 5);
        assert_eq!(view.base_offset(), 0);
        assert!((view.density() - 0.25).abs() < 1e-12);
        assert_eq!(view.row(0).unwrap(), (&[0u32, 3][..], &[1.5f32, -2.0][..]));
        assert_eq!(view.row(1).unwrap(), (&[][..], &[][..]));
        assert_eq!(view.get(0, 0).unwrap(), Some(1.5));
        assert_eq!(view.get(0, 1).unwrap(), None);
        assert_eq!(view.get_or_zero(0, 1).unwrap(), 0.0);
        assert!(view.get(2, 1).unwrap().unwrap().is_nan());
        assert!(view.get_or_zero(2, 1).unwrap().is_nan());
        assert_eq!(view.get_or_zero(3, 2).unwrap(), 0.25);

        // Zero rows / cols.
        assert!(matches!(
            CsrView::try_new(0, 5, &[0], &[], &[] as &[f32]),
            Err(ArborError::InvalidData { .. })
        ));
        assert!(matches!(
            CsrView::try_new(1, 0, &[0, 0], &[], &[] as &[f32]),
            Err(ArborError::InvalidData { .. })
        ));

        // Wrong indptr length.
        assert!(matches!(
            CsrView::try_new(4, 5, &[0, 2, 2, 4], &indices, &values),
            Err(ArborError::ShapeMismatch {
                expected: 5,
                actual: 4,
                ..
            })
        ));

        // Mismatched indices/values length.
        assert!(matches!(
            CsrView::try_new(4, 5, &indptr, &indices[..4], &values),
            Err(ArborError::ShapeMismatch {
                expected: 5,
                actual: 4,
                ..
            })
        ));

        // Non-monotonic indptr.
        assert!(matches!(
            CsrView::try_new(2, 5, &[0, 3, 2], &[0, 1], &[1.0f32, 2.0]),
            Err(ArborError::InvalidData { .. })
        ));

        // Span mismatch (indptr[n_rows] - indptr[0] != values.len()).
        assert!(matches!(
            CsrView::try_new(2, 5, &[0, 1, 3], &[0, 1], &[1.0f32, 2.0]),
            Err(ArborError::ShapeMismatch {
                expected: 3,
                actual: 2,
                ..
            })
        ));

        // Unsorted column indices within a row ([3, 1]).
        assert!(matches!(
            CsrView::try_new(1, 5, &[0, 2], &[3, 1], &[1.0f32, 2.0]),
            Err(ArborError::InvalidData { .. })
        ));

        // Duplicate column indices within a row ([2, 2]).
        assert!(matches!(
            CsrView::try_new(1, 5, &[0, 2], &[2, 2], &[1.0f32, 2.0]),
            Err(ArborError::InvalidData { .. })
        ));

        // Out-of-bounds column index (col == n_cols).
        assert!(matches!(
            CsrView::try_new(1, 5, &[0, 1], &[5], &[1.0f32]),
            Err(ArborError::InvalidData { .. })
        ));

        // Out-of-bounds row/col accessors.
        assert!(matches!(view.row(4), Err(ArborError::InvalidData { .. })));
        assert!(matches!(
            view.get(0, 5),
            Err(ArborError::InvalidData { .. })
        ));
    }

    #[test]
    fn csr_view_zero_copy_slice_rows_with_nonzero_indptr_base() {
        let indptr = [100usize, 102, 102, 104, 105];
        let indices = [0u32, 3, 1, 4, 2];
        let values = [1.5f64, -2.0, 4.0, 7.0, 0.25];

        // Direct construction with non-zero base offset `indptr[0] == 100`.
        let full = CsrView::try_new(4, 5, &indptr, &indices, &values).unwrap();
        assert_eq!(full.base_offset(), 100);
        assert_eq!(full.row(0).unwrap(), (&[0u32, 3][..], &[1.5f64, -2.0][..]));
        assert_eq!(full.row(3).unwrap(), (&[2u32][..], &[0.25f64][..]));

        // First slice: rows 1..4 -> base_offset becomes 102, zero allocation / pointer identity.
        let sub = full.slice_rows(1..4).unwrap();
        assert_eq!(sub.n_rows(), 3);
        assert_eq!(sub.n_cols(), 5);
        assert_eq!(sub.nnz(), 3);
        assert_eq!(sub.base_offset(), 102);
        assert!(core::ptr::eq(sub.indptr().as_ptr(), &indptr[1]));
        assert!(core::ptr::eq(sub.indices().as_ptr(), &indices[2]));
        assert!(core::ptr::eq(sub.values().as_ptr(), &values[2]));
        assert_eq!(sub.row(0).unwrap(), (&[][..], &[][..]));
        assert_eq!(sub.row(1).unwrap(), (&[1u32, 4][..], &[4.0, 7.0][..]));
        assert_eq!(sub.row(2).unwrap(), (&[2u32][..], &[0.25][..]));
        assert_eq!(sub.get(1, 4).unwrap(), Some(7.0));
        assert_eq!(sub.get(1, 0).unwrap(), None);

        // Nested slice: rows 1..3 of `sub` (original rows 2..4).
        let nested = sub.slice_rows(1..3).unwrap();
        assert_eq!(nested.n_rows(), 2);
        assert_eq!(nested.nnz(), 3);
        assert_eq!(nested.base_offset(), 102);
        assert_eq!(nested.row(0).unwrap(), (&[1u32, 4][..], &[4.0, 7.0][..]));
        assert_eq!(nested.row(1).unwrap(), (&[2u32][..], &[0.25][..]));

        // Re-validating sliced slices via `CsrView::try_new` also succeeds cleanly.
        let revalidated = CsrView::try_new(
            nested.n_rows(),
            nested.n_cols(),
            nested.indptr(),
            nested.indices(),
            nested.values(),
        )
        .unwrap();
        assert_eq!(revalidated.get(1, 2).unwrap(), Some(0.25));

        // Slice ending at an empty row range.
        let empty_row_slice = full.slice_rows(1..2).unwrap();
        assert_eq!(empty_row_slice.n_rows(), 1);
        assert_eq!(empty_row_slice.nnz(), 0);
        assert_eq!(empty_row_slice.row(0).unwrap(), (&[][..], &[][..]));

        // Invalid slices.
        assert!(matches!(
            full.slice_rows(2..2),
            Err(ArborError::InvalidData { .. })
        ));
        assert!(matches!(
            full.slice_rows(0..5),
            Err(ArborError::InvalidData { .. })
        ));
    }

    #[test]
    fn csr_view_handles_high_base_offset_and_all_zero_matrix() {
        // Near-usize::MAX relative base offset never overflows or underflows.
        let base = usize::MAX - 2;
        let indptr = [base, base + 1, base + 2];
        let indices = [1u32, 0];
        let values = [3.25f64, -1.5];
        let view = CsrView::try_new(2, 3, &indptr, &indices, &values).unwrap();
        assert_eq!(view.base_offset(), base);
        assert_eq!(view.get(0, 1).unwrap(), Some(3.25));
        assert_eq!(view.get(1, 0).unwrap(), Some(-1.5));
        let sub = view.slice_rows(1..2).unwrap();
        assert_eq!(sub.base_offset(), base + 1);
        assert_eq!(sub.row(0).unwrap(), (&[0u32][..], &[-1.5f64][..]));

        // All-zero sparse matrix (0 explicit entries) with non-zero base offset.
        let empty_indptr = [42usize, 42, 42, 42];
        let empty = CsrView::try_new(3, 4, &empty_indptr, &[], &[] as &[f32]).unwrap();
        assert_eq!(empty.nnz(), 0);
        assert_eq!(empty.density(), 0.0);
        assert_eq!(empty.get(2, 3).unwrap(), None);
        assert_eq!(empty.get_or_zero(2, 3).unwrap(), 0.0);
        let empty_sub = empty.slice_rows(1..3).unwrap();
        assert_eq!(empty_sub.n_rows(), 2);
        assert_eq!(empty_sub.nnz(), 0);
    }

    #[test]
    fn csr_matrix_conversions_and_row_block_view_dispatch() {
        let csr = CsrMatrix {
            n_rows: 2,
            n_cols: 3,
            indptr: vec![0, 2, 3],
            indices: vec![0, 2, 1],
            values: vec![1.25, -3.5, 4.0],
        };

        let v1 = csr.as_view().unwrap();
        let v2 = CsrView::try_from(&csr).unwrap();
        let v3 = CsrView::from_csr_matrix(&csr).unwrap();
        assert_eq!(v1.nnz(), 3);
        assert_eq!(v2.get(0, 2).unwrap(), Some(-3.5));
        assert_eq!(v3.get_or_zero(1, 0).unwrap(), 0.0);

        // Corrupted CsrMatrix is rejected cleanly rather than panicking.
        let bad_csr = CsrMatrix {
            n_rows: 1,
            n_cols: 3,
            indptr: vec![0, 2],
            indices: vec![2, 1],
            values: vec![1.0, 2.0],
        };
        assert!(matches!(
            bad_csr.as_view(),
            Err(ArborError::InvalidData { .. })
        ));

        // RowBlockView polymorphic dispatch across all 6 variants.
        let rm_f32 = [1.0f32, 2.0, 3.0, 4.0];
        let rm_f64 = [1.0f64, 2.0, 3.0, 4.0];
        let cm_f32 = [1.0f32, 3.0, 2.0, 4.0];
        let cm_f64 = [1.0f64, 3.0, 2.0, 4.0];
        let csr_f64_indptr = [0usize, 1, 2];
        let csr_f64_indices = [1u32, 0];
        let csr_f64_values = [2.0f64, 3.0];

        let blocks = [
            RowBlockView::from(RowMajorView::try_new(&rm_f32, 2, 2).unwrap()),
            RowBlockView::from(RowMajorView::try_new(&rm_f64, 2, 2).unwrap()),
            RowBlockView::from(ColMajorView::try_new(&cm_f32, 2, 2).unwrap()),
            RowBlockView::from(ColMajorView::try_new(&cm_f64, 2, 2).unwrap()),
        ];
        for blk in blocks {
            assert_eq!(blk.n_rows(), 2);
            assert_eq!(blk.n_cols(), 2);
            assert!(!blk.is_sparse());
            assert_eq!(blk.get_f64(0, 1).unwrap(), 2.0);
            assert_eq!(blk.get_f64(1, 0).unwrap(), 3.0);
        }

        let csr_blk_f32 = RowBlockView::from(v1);
        assert!(csr_blk_f32.is_sparse());
        assert_eq!(csr_blk_f32.n_rows(), 2);
        assert_eq!(csr_blk_f32.n_cols(), 3);
        assert_eq!(csr_blk_f32.get_f64(1, 1).unwrap(), 4.0);
        assert_eq!(csr_blk_f32.get_f64(1, 2).unwrap(), 0.0);

        let csr_blk_f64 = RowBlockView::from(
            CsrView::try_new(2, 2, &csr_f64_indptr, &csr_f64_indices, &csr_f64_values).unwrap(),
        );
        assert!(csr_blk_f64.is_sparse());
        assert_eq!(csr_blk_f64.get_f64(0, 0).unwrap(), 0.0);
        assert_eq!(csr_blk_f64.get_f64(0, 1).unwrap(), 2.0);
        assert_eq!(csr_blk_f64.get_f64(1, 0).unwrap(), 3.0);
    }

    #[test]
    fn borrowed_strided_columns_require_only_the_logical_span() {
        let data = [1_f32, 2., 3., f32::NAN, 4., 5., 6.];
        let v = ColMajorView::try_new_strided(&data, 3, 2, 4).unwrap();
        assert_eq!(v.contiguous_data(), None);
        assert!(core::ptr::eq(v.col(1).unwrap().as_ptr(), &data[4]));
        assert_eq!(v.slice_rows(1..3).unwrap().col(1).unwrap(), &[5., 6.]);
        let contiguous = ColMajorView::try_new_strided(&data, 2, 2, 2).unwrap();
        assert_eq!(contiguous.contiguous_data().unwrap().len(), 4);
        assert!(ColMajorView::try_new_strided(&data[..6], 3, 2, 4).is_err());
        for (n, p, stride) in [
            (0, 2, 3),
            (3, 0, 3),
            (3, 2, 2),
            (3, 2, usize::MAX),
            (1, 3, usize::MAX / 2 + 1),
        ] {
            assert!(ColMajorView::try_new_strided(&data, n, p, stride).is_err());
        }
    }

    #[test]
    fn col_major_view_strided_nested_slice_rows_and_contiguous_data() {
        // 5 rows x 3 cols in column-major layout:
        // col 0: [10, 11, 12, 13, 14]
        // col 1: [20, 21, 22, 23, 24]
        // col 2: [30, 31, 32, 33, 34]
        let data = [
            10.0f64, 11.0, 12.0, 13.0, 14.0, 20.0, 21.0, 22.0, 23.0, 24.0, 30.0, 31.0, 32.0, 33.0,
            34.0,
        ];
        let view = ColMajorView::try_new(&data, 5, 3).unwrap();
        assert_eq!(view.contiguous_data(), Some(&data[..]));

        // Full-range slice stays unstrided and keeps `contiguous_data() == Some(...)`.
        let full = view.slice_rows(0..5).unwrap();
        assert_eq!(full.contiguous_data(), Some(&data[..]));

        // Strided slice: rows 1..4 -> `contiguous_data()` MUST be `None`!
        let sub = view.slice_rows(1..4).unwrap();
        assert_eq!(sub.n_rows(), 3);
        assert_eq!(sub.n_cols(), 3);
        assert_eq!(sub.col_stride(), 5);
        assert_eq!(sub.contiguous_data(), None);
        assert_eq!(sub.col(0).unwrap(), &[11.0, 12.0, 13.0]);
        assert_eq!(sub.col(1).unwrap(), &[21.0, 22.0, 23.0]);
        assert_eq!(sub.col(2).unwrap(), &[31.0, 32.0, 33.0]);
        // Zero-copy pointer identity into original backing slice.
        assert!(core::ptr::eq(sub.col(0).unwrap().as_ptr(), &data[1]));
        assert!(core::ptr::eq(sub.col(2).unwrap().as_ptr(), &data[11]));
        assert_eq!(sub.col_slice(1, 1..3).unwrap(), &[22.0, 23.0]);
        assert_eq!(sub.get(2, 1).unwrap(), 23.0);
        assert_eq!(sub.cols_iter().len(), 3);
        assert_eq!(
            sub.cols_iter().collect::<Vec<_>>(),
            vec![
                &[11.0, 12.0, 13.0][..],
                &[21.0, 22.0, 23.0][..],
                &[31.0, 32.0, 33.0][..],
            ]
        );
        assert_eq!(
            sub.cols_iter().rev().collect::<Vec<_>>(),
            vec![
                &[31.0, 32.0, 33.0][..],
                &[21.0, 22.0, 23.0][..],
                &[11.0, 12.0, 13.0][..],
            ]
        );

        // Nested strided slice: rows 1..3 of `sub` (original rows 2..4).
        let nested = sub.slice_rows(1..3).unwrap();
        assert_eq!(nested.n_rows(), 2);
        assert_eq!(nested.col_stride(), 5);
        assert_eq!(nested.contiguous_data(), None);
        assert_eq!(nested.col(0).unwrap(), &[12.0, 13.0]);
        assert_eq!(nested.col(2).unwrap(), &[32.0, 33.0]);
        assert_eq!(nested.col_slice(0, 1..2).unwrap(), &[13.0]);
        assert_eq!(nested.get(1, 2).unwrap(), 33.0);
        assert!(matches!(
            nested.get(2, 0),
            Err(ArborError::InvalidData { .. })
        ));
        assert!(matches!(
            nested.col_slice(0, 0..3),
            Err(ArborError::InvalidData { .. })
        ));

        // Invalid slices (empty, inverted, OOB).
        assert!(matches!(
            view.slice_rows(2..2),
            Err(ArborError::InvalidData { .. })
        ));
        #[allow(clippy::reversed_empty_ranges)]
        let inverted = view.slice_rows(4..2);
        assert!(matches!(inverted, Err(ArborError::InvalidData { .. })));
        assert!(matches!(
            sub.slice_rows(0..4),
            Err(ArborError::InvalidData { .. })
        ));
    }

    #[test]
    fn widening_tiles_preserve_strided_data_and_leave_padding_untouched() {
        let samples = [
            -0.0_f32,
            0.0,
            f32::from_bits(1),
            f32::MAX,
            f32::NEG_INFINITY,
            f32::NAN,
        ];
        // A non-aligned starting row, short last column and both kinds of tile tail.
        for cols in [1, 3, 4, 8, 9, 129] {
            let data: Vec<_> = samples.into_iter().cycle().take(11 * cols).collect();
            let view = ColMajorView::try_new(&data, 11, cols)
                .unwrap()
                .slice_rows(1..10)
                .unwrap()
                .slice_rows(1..9)
                .unwrap();
            assert!(view.contiguous_data().is_none());
            assert_eq!(
                view.cols_iter().next_back().unwrap().as_ptr(),
                data[11 * (cols - 1) + 2..].as_ptr()
            );
            let stride = linearspan_blas::l1d_tile_row_stride(cols);
            let mut tile = vec![42.0; 7 * stride + 1];
            view.copy_rows_to_f64(1, 7, stride, &mut tile[1..]).unwrap();
            assert_eq!(tile[0], 42.0);
            for (r, row) in tile[1..].chunks_exact(stride).enumerate() {
                for c in 0..cols {
                    let expected = f64::from(data[c * 11 + 3 + r]);
                    if expected.is_nan() {
                        assert!(row[c].is_nan());
                    } else {
                        assert_eq!(row[c].to_bits(), expected.to_bits());
                    }
                }
                assert!(row[cols..].iter().all(|&v| v == 42.0));
            }
        }
    }

    #[test]
    fn row_block_view_slice_rows_parity_across_all_six_variants_and_nesting() {
        // Logical 5x3 matrix with explicit zeros, negatives, and NaN:
        // row 0: [ 1.0,  0.0, -2.0]
        // row 1: [ 0.0,  0.0,  0.0]
        // row 2: [ 3.5,  NaN,  0.0]
        // row 3: [ 0.0, -4.0,  5.0]
        // row 4: [ 6.0,  7.0,  8.0]
        let rm_f64 = [
            1.0f64,
            0.0,
            -2.0,
            0.0,
            0.0,
            0.0,
            3.5,
            f64::NAN,
            0.0,
            0.0,
            -4.0,
            5.0,
            6.0,
            7.0,
            8.0,
        ];
        let rm_f32: Vec<f32> = rm_f64.iter().map(|&v| v as f32).collect();

        let mut cm_f64 = vec![0.0f64; 15];
        for r in 0..5 {
            for c in 0..3 {
                cm_f64[c * 5 + r] = rm_f64[r * 3 + c];
            }
        }
        let cm_f32: Vec<f32> = cm_f64.iter().map(|&v| v as f32).collect();

        let csr_indptr = [10usize, 12, 12, 14, 16, 19];
        let csr_indices = [0u32, 2, 0, 1, 1, 2, 0, 1, 2];
        let csr_vals_f64 = [1.0f64, -2.0, 3.5, f64::NAN, -4.0, 5.0, 6.0, 7.0, 8.0];
        let csr_vals_f32: Vec<f32> = csr_vals_f64.iter().map(|&v| v as f32).collect();

        let blocks = [
            RowBlockView::from(RowMajorView::try_new(&rm_f32, 5, 3).unwrap()),
            RowBlockView::from(RowMajorView::try_new(&rm_f64, 5, 3).unwrap()),
            RowBlockView::from(ColMajorView::try_new(&cm_f32, 5, 3).unwrap()),
            RowBlockView::from(ColMajorView::try_new(&cm_f64, 5, 3).unwrap()),
            RowBlockView::from(
                CsrView::try_new(5, 3, &csr_indptr, &csr_indices, &csr_vals_f32).unwrap(),
            ),
            RowBlockView::from(
                CsrView::try_new(5, 3, &csr_indptr, &csr_indices, &csr_vals_f64).unwrap(),
            ),
        ];

        for blk in blocks {
            // Outer slice: rows 1..5 -> 4 rows.
            let sub = blk.slice_rows(1..5).unwrap();
            assert_eq!(sub.n_rows(), 4);
            assert_eq!(sub.n_cols(), 3);
            let mut packed = [123.0; 12];
            assert!(matches!(
                sub.copy_to_row_major_f64(&mut packed[..11]),
                Err(ArborError::ShapeMismatch {
                    expected: 12,
                    actual: 11,
                    ..
                })
            ));
            assert_eq!(packed, [123.0; 12]);
            sub.copy_to_row_major_f64(&mut packed).unwrap();
            for r in 0..4 {
                for c in 0..3 {
                    let expected = rm_f64[(r + 1) * 3 + c];
                    let actual = sub.get_f64(r, c).unwrap();
                    if expected.is_nan() {
                        assert!(packed[r * 3 + c].is_nan());
                        assert!(actual.is_nan());
                    } else {
                        assert_eq!(packed[r * 3 + c].to_bits(), expected.to_bits());
                        assert_eq!(actual, expected);
                    }
                }
            }

            // Nested slice: rows 1..3 of `sub` -> original rows 2..4.
            let nested = sub.slice_rows(1..3).unwrap();
            assert_eq!(nested.n_rows(), 2);
            assert_eq!(nested.n_cols(), 3);
            assert_eq!(nested.get_f64(0, 0).unwrap(), 3.5);
            assert!(nested.get_f64(0, 1).unwrap().is_nan());
            assert_eq!(nested.get_f64(0, 2).unwrap(), 0.0);
            assert_eq!(nested.get_f64(1, 0).unwrap(), 0.0);
            assert_eq!(nested.get_f64(1, 1).unwrap(), -4.0);
            assert_eq!(nested.get_f64(1, 2).unwrap(), 5.0);

            // Reject empty / OOB slices uniformly across all 6 variants.
            assert!(matches!(
                nested.slice_rows(1..1),
                Err(ArborError::InvalidData { .. })
            ));
            assert!(matches!(
                nested.slice_rows(0..3),
                Err(ArborError::InvalidData { .. })
            ));
        }
    }

    #[test]
    fn finite_and_shape_validation_helpers_preserve_arbor_diagnostics() {
        assert_eq!(check_slice_shape("ctx", 6, 2, 3).unwrap(), 6);
        assert!(matches!(
            check_slice_shape("ctx", 5, 2, 3),
            Err(ArborError::ShapeMismatch {
                context: "ctx",
                expected: 6,
                actual: 5,
            })
        ));
        assert!(matches!(
            check_slice_shape("ctx", 0, usize::MAX, 2),
            Err(ArborError::InvalidData { context: "ctx", .. })
        ));

        validate_finite_slice_f64("scores", &[0.0, -0.0, 1.5]).unwrap();
        let err64 = validate_finite_slice_f64("scores", &[1.0, f64::NAN, f64::INFINITY])
            .expect_err("NaN must fail");
        assert!(matches!(
            err64,
            ArborError::InvalidFloat {
                context: "scores",
                index: 1,
                value,
            } if value.is_nan()
        ));

        validate_finite_slice_f32("targets", &[0.0_f32, -0.0, 2.5]).unwrap();
        let err32 = validate_finite_slice_f32("targets", &[1.0_f32, f32::NEG_INFINITY, f32::NAN])
            .expect_err("-inf must fail");
        assert!(matches!(
            err32,
            ArborError::InvalidFloat {
                context: "targets",
                index: 1,
                value,
            } if value == f64::NEG_INFINITY
        ));

        // NaN-permitting slice validator accepts NaN and rejects +/-inf.
        validate_slice_no_inf(&[1.0_f64, f64::NAN, -0.0], 3, "row").unwrap();
        assert!(matches!(
            validate_slice_no_inf(&[1.0_f32, f32::INFINITY], 2, "row"),
            Err(ArborError::InvalidFloat {
                context: "row",
                index: 1,
                value,
            }) if value == f64::INFINITY
        ));
    }

    #[test]
    fn would_parallelize_validate_no_inf_matches_inner_dispatch_epochs() {
        let pool = ThreadPool::new(4).expect("4T pool");

        #[cfg(not(miri))]
        let shapes: &[(usize, usize)] = &[
            (1, 4),
            (16, 4),
            (32, 1000),
            (64, 256),
            (65, 256),
            (256, 64),
            (300, 64),
        ];
        #[cfg(miri)]
        let shapes: &[(usize, usize)] = &[(1, 4), (8, 8), (16, 8), (32, 4)];

        for &(n_rows, n_cols) in shapes {
            let data = vec![1.0_f32; n_rows * n_cols];
            let rm = RowMajorView::try_new(&data, n_rows, n_cols).unwrap();
            let cm_buf = test_helpers::dense_to_col_major(&data, n_rows, n_cols);
            let cm = ColMajorView::try_new(&cm_buf, n_rows, n_cols).unwrap();
            let (indptr, indices, values) = test_helpers::dense_to_csr(&data, n_rows, n_cols);
            let csr = CsrView::try_new(n_rows, n_cols, &indptr, &indices, &values).unwrap();

            for view in [
                RowBlockView::from(rm),
                RowBlockView::from(cm),
                RowBlockView::from(csr),
            ] {
                let before = pool.debug_dispatched_epoch();
                validate_row_block_no_inf(view, Some(&pool), "test").unwrap();
                let after = pool.debug_dispatched_epoch();
                let dispatched = after > before;
                assert_eq!(
                    would_parallelize_validate_no_inf(view),
                    dispatched,
                    "would_parallelize_validate_no_inf mismatch for {n_rows}x{n_cols}"
                );
            }
        }
    }
}

#[cfg(test)]
pub(crate) mod test_helpers {
    use super::FloatElement;

    /// Converts a row-major dense buffer to unstrided column-major storage.
    pub(crate) fn dense_to_col_major<T: Copy>(
        row_major: &[T],
        n_rows: usize,
        n_cols: usize,
    ) -> Vec<T> {
        let mut out = Vec::with_capacity(n_rows * n_cols);
        for c in 0..n_cols {
            for r in 0..n_rows {
                out.push(row_major[r * n_cols + c]);
            }
        }
        out
    }

    /// Converts a row-major dense buffer to CSR, omitting exact `±0.0` while preserving `NaN` and `±inf`.
    pub(crate) fn dense_to_csr<T: FloatElement>(
        row_major: &[T],
        n_rows: usize,
        n_cols: usize,
    ) -> (Vec<usize>, Vec<u32>, Vec<T>) {
        let mut indptr = Vec::with_capacity(n_rows + 1);
        let mut indices = Vec::new();
        let mut values = Vec::new();
        indptr.push(0);
        for r in 0..n_rows {
            let row = &row_major[r * n_cols..(r + 1) * n_cols];
            for (c, &val) in row.iter().enumerate() {
                let v = val.to_f64();
                if v.is_nan() || v != 0.0 {
                    indices.push(c as u32);
                    values.push(val);
                }
            }
            indptr.push(values.len());
        }
        (indptr, indices, values)
    }
}

#[cfg(test)]
mod finite_simd_tests {
    use super::*;

    #[test]
    fn validate_finite_slice_simd_and_parallel_earliest_index_oracle() {
        let pool_1t = ThreadPool::new(1).unwrap();
        let pool_4t = ThreadPool::new(4).unwrap();
        let n = if cfg!(miri) { 195usize } else { 70_003usize };

        // 1. All finite including extreme scales (`1e-50`, `1e13`, `±0.0`, subnormals, `MAX`/`MIN`).
        let mut f64_ok = vec![1.0_f64; n];
        f64_ok[0] = -0.0;
        f64_ok[1] = f64::from_bits(1);
        f64_ok[2] = 1e-50;
        f64_ok[3] = 1e13;
        f64_ok[4] = f64::MAX;
        f64_ok[5] = f64::MIN;
        f64_ok[n - 1] = f64::from_bits(0x7FEF_FFFF_FFFF_FFFF);
        assert!(validate_finite_slice_f64("ok64", &f64_ok).is_ok());
        assert!(validate_finite_slice_f64_with_pool("ok64", &f64_ok, Some(&pool_1t)).is_ok());
        assert!(validate_finite_slice_f64_with_pool("ok64", &f64_ok, Some(&pool_4t)).is_ok());

        let mut f32_ok = vec![1.0_f32; n];
        f32_ok[0] = -0.0;
        f32_ok[1] = f32::from_bits(1);
        f32_ok[2] = 1e-35;
        f32_ok[3] = 1e13;
        f32_ok[4] = f32::MAX;
        f32_ok[5] = f32::MIN;
        f32_ok[n - 1] = f32::from_bits(0x7F7F_FFFF);
        assert!(validate_finite_slice_f32("ok32", &f32_ok).is_ok());
        assert!(validate_finite_slice_f32_with_pool("ok32", &f32_ok, Some(&pool_1t)).is_ok());
        assert!(validate_finite_slice_f32_with_pool("ok32", &f32_ok, Some(&pool_4t)).is_ok());

        // 2. Adversarial non-finite values at every lane offset, block boundary, and multi-hit pair.
        let bad_f64s: [f64; 5] = [
            f64::INFINITY,
            f64::NEG_INFINITY,
            f64::NAN,
            f64::from_bits(0x7FF0_0000_0000_0001), // low-bit-only sNaN (tests AVX2 upper-dword mask!)
            f64::from_bits(0xFFF8_0000_0000_0001), // negative qNaN
        ];
        let bad_f32s: [f32; 5] = [
            f32::INFINITY,
            f32::NEG_INFINITY,
            f32::NAN,
            f32::from_bits(0x7F80_0001), // sNaN
            f32::from_bits(0xFFC0_0001), // negative qNaN
        ];

        let mut positions = vec![
            0usize,
            1,
            7,
            8,
            15,
            FINITE_BLOCK_LEN - 1,
            FINITE_BLOCK_LEN,
            FINITE_BLOCK_LEN + 1,
            n - 2,
            n - 1,
        ];
        if !cfg!(miri) {
            for lane in 0..16 {
                positions.push(FINITE_BLOCK_LEN * 3 + lane);
            }
        }

        for (k, &pos_a) in positions.iter().enumerate() {
            let v64 = bad_f64s[k % bad_f64s.len()];
            let v32 = bad_f32s[k % bad_f32s.len()];
            let pos_b = (pos_a + FINITE_BLOCK_LEN + 3).min(n - 1);

            let mut s64 = f64_ok.clone();
            s64[pos_a] = v64;
            if pos_b > pos_a {
                s64[pos_b] = f64::NEG_INFINITY;
            }
            for res in [
                validate_finite_slice_f64("bad64", &s64),
                validate_finite_slice_f64_with_pool("bad64", &s64, Some(&pool_1t)),
                validate_finite_slice_f64_with_pool("bad64", &s64, Some(&pool_4t)),
            ] {
                match res {
                    Err(ArborError::InvalidFloat { index, value, .. }) => {
                        assert_eq!(index, pos_a, "f64 earliest index mismatch");
                        assert_eq!(value.is_nan(), v64.is_nan());
                        if !v64.is_nan() {
                            assert_eq!(value.to_bits(), v64.to_bits());
                        }
                    }
                    other => panic!("expected InvalidFloat at {pos_a}, got {other:?}"),
                }
            }

            let mut s32 = f32_ok.clone();
            s32[pos_a] = v32;
            if pos_b > pos_a {
                s32[pos_b] = f32::INFINITY;
            }
            for res in [
                validate_finite_slice_f32("bad32", &s32),
                validate_finite_slice_f32_with_pool("bad32", &s32, Some(&pool_1t)),
                validate_finite_slice_f32_with_pool("bad32", &s32, Some(&pool_4t)),
            ] {
                match res {
                    Err(ArborError::InvalidFloat { index, value, .. }) => {
                        assert_eq!(index, pos_a, "f32 earliest index mismatch");
                        assert_eq!(value.is_nan(), v32.is_nan());
                        if !v32.is_nan() {
                            assert_eq!(value.to_bits(), f64::from(v32).to_bits());
                        }
                    }
                    other => panic!("expected InvalidFloat at {pos_a}, got {other:?}"),
                }
            }
        }
    }
}
