//! Validated zero-copy matrix views for dense and sparse tabular ingestion.
//!
//! All views validate shape, overflow, index-bound, and Compressed Sparse Row (CSR)
//! ordering invariants upfront on construction so downstream binning and quantization
//! passes never panic or silently misinterpret malformed inputs.

#![deny(unsafe_code)]

use core::ops::Range;

use crate::error::{ArborError, Result};
use crate::synthetic::CsrMatrix;

mod private {
    pub trait Sealed {}
}

/// Sealed marker trait for raw floating-point matrix elements (`f32` and `f64`).
pub trait FloatElement: Copy + core::fmt::Debug + Send + Sync + private::Sealed {
    /// Losslessly widens `self` to IEEE-754 `f64` (preserving `NaN`, `±inf`, and subnormals).
    fn to_f64(self) -> f64;
}

impl private::Sealed for f32 {}

impl FloatElement for f32 {
    #[inline]
    fn to_f64(self) -> f64 {
        f64::from(self)
    }
}

impl private::Sealed for f64 {}

impl FloatElement for f64 {
    #[inline]
    fn to_f64(self) -> f64 {
        self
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

fn validate_dense_len(
    context: &'static str,
    data_len: usize,
    n_rows: usize,
    n_cols: usize,
) -> Result<()> {
    validate_matrix_dims(context, n_rows, n_cols)?;
    let expected = n_rows
        .checked_mul(n_cols)
        .ok_or_else(|| ArborError::InvalidData {
            context,
            reason: format!("n_rows ({n_rows}) * n_cols ({n_cols}) overflows usize"),
        })?;
    if data_len != expected {
        return Err(ArborError::ShapeMismatch {
            context,
            expected,
            actual: data_len,
        });
    }
    Ok(())
}

/// Validated zero-copy row-major matrix view (`data[row * n_cols + col]`).
#[derive(Clone, Copy, Debug)]
pub struct RowMajorView<'a, T: FloatElement> {
    data: &'a [T],
    n_rows: usize,
    n_cols: usize,
}

impl<'a, T: FloatElement> RowMajorView<'a, T> {
    /// Constructs a validated zero-copy row-major view over `data`.
    ///
    /// Rejects zero dimensions, dimensions exceeding `u32::MAX`, `n_rows * n_cols` overflow,
    /// and buffer length mismatches.
    pub fn try_new(data: &'a [T], n_rows: usize, n_cols: usize) -> Result<Self> {
        validate_dense_len("RowMajorView::try_new", data.len(), n_rows, n_cols)?;
        Ok(Self {
            data,
            n_rows,
            n_cols,
        })
    }

    /// Returns the number of rows (`>= 1`).
    #[inline]
    pub const fn n_rows(&self) -> usize {
        self.n_rows
    }

    /// Returns the number of columns (`>= 1`).
    #[inline]
    pub const fn n_cols(&self) -> usize {
        self.n_cols
    }

    /// Returns the underlying row-major slice of length `n_rows * n_cols`.
    #[inline]
    pub const fn data(&self) -> &'a [T] {
        self.data
    }

    /// Returns the contiguous slice for `row` (`0..n_rows`).
    #[inline]
    pub fn row(&self, row: usize) -> Result<&'a [T]> {
        if row >= self.n_rows {
            return Err(ArborError::InvalidData {
                context: "RowMajorView::row",
                reason: format!("row index {row} out of bounds for n_rows={}", self.n_rows),
            });
        }
        let start = row * self.n_cols;
        Ok(&self.data[start..start + self.n_cols])
    }

    /// Returns the element at `(row, col)`.
    #[inline]
    pub fn get(&self, row: usize, col: usize) -> Result<T> {
        if row >= self.n_rows {
            return Err(ArborError::InvalidData {
                context: "RowMajorView::get",
                reason: format!("row index {row} out of bounds for n_rows={}", self.n_rows),
            });
        }
        if col >= self.n_cols {
            return Err(ArborError::InvalidData {
                context: "RowMajorView::get",
                reason: format!("col index {col} out of bounds for n_cols={}", self.n_cols),
            });
        }
        Ok(self.data[row * self.n_cols + col])
    }

    /// Returns an iterator over contiguous row slices of length `n_cols`.
    #[inline]
    pub fn rows_iter(&self) -> core::slice::ChunksExact<'a, T> {
        self.data.chunks_exact(self.n_cols)
    }

    /// Returns a zero-copy sub-view covering the non-empty row range `range`.
    pub fn slice_rows(&self, range: Range<usize>) -> Result<Self> {
        if range.start > range.end || range.end > self.n_rows {
            return Err(ArborError::InvalidData {
                context: "RowMajorView::slice_rows",
                reason: format!(
                    "row range {}..{} out of bounds for n_rows={}",
                    range.start, range.end, self.n_rows
                ),
            });
        }
        let sub_rows = range.end - range.start;
        if sub_rows == 0 {
            return Err(ArborError::InvalidData {
                context: "RowMajorView::slice_rows",
                reason: "row slice range must be non-empty".to_string(),
            });
        }
        let start = range.start * self.n_cols;
        let end = range.end * self.n_cols;
        Ok(Self {
            data: &self.data[start..end],
            n_rows: sub_rows,
            n_cols: self.n_cols,
        })
    }
}

/// Iterator over contiguous column slices of a [`ColMajorView`], respecting strided row slicing.
#[derive(Clone, Debug)]
pub struct ColMajorColsIter<'a, T: FloatElement> {
    chunks: core::slice::ChunksExact<'a, T>,
    row_offset: usize,
    n_rows: usize,
}

impl<'a, T: FloatElement> Iterator for ColMajorColsIter<'a, T> {
    type Item = &'a [T];

    #[inline]
    fn next(&mut self) -> Option<Self::Item> {
        self.chunks
            .next()
            .map(|col_buf| &col_buf[self.row_offset..self.row_offset + self.n_rows])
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
            .map(|col_buf| &col_buf[self.row_offset..self.row_offset + self.n_rows])
    }
}

impl<'a, T: FloatElement> ExactSizeIterator for ColMajorColsIter<'a, T> {
    #[inline]
    fn len(&self) -> usize {
        self.chunks.len()
    }
}

impl<'a, T: FloatElement> core::iter::FusedIterator for ColMajorColsIter<'a, T> {}

/// Validated zero-copy column-major matrix view (`data[col * col_stride + row_offset + row]`).
///
/// Supports `O(1)` zero-copy [`ColMajorView::slice_rows`] via strided `(col_stride, row_offset)`
/// indexing while keeping each column slice strictly contiguous in memory.
#[derive(Clone, Copy, Debug)]
pub struct ColMajorView<'a, T: FloatElement> {
    data: &'a [T],
    n_rows: usize,
    n_cols: usize,
    col_stride: usize,
    row_offset: usize,
}

impl<'a, T: FloatElement> ColMajorView<'a, T> {
    /// Constructs a validated zero-copy column-major view over `data`.
    ///
    /// Rejects zero dimensions, dimensions exceeding `u32::MAX`, `n_rows * n_cols` overflow,
    /// and buffer length mismatches.
    pub fn try_new(data: &'a [T], n_rows: usize, n_cols: usize) -> Result<Self> {
        validate_dense_len("ColMajorView::try_new", data.len(), n_rows, n_cols)?;
        Ok(Self {
            data,
            n_rows,
            n_cols,
            col_stride: n_rows,
            row_offset: 0,
        })
    }

    /// Returns the number of rows (`>= 1`).
    #[inline]
    pub const fn n_rows(&self) -> usize {
        self.n_rows
    }

    /// Returns the number of columns (`>= 1`).
    #[inline]
    pub const fn n_cols(&self) -> usize {
        self.n_cols
    }

    /// Returns the element stride between consecutive columns (`>= n_rows`).
    #[inline]
    pub const fn col_stride(&self) -> usize {
        self.col_stride
    }

    /// Returns the flat contiguous column-major slice of length `n_rows * n_cols` if this view
    /// is unstrided (`col_stride == n_rows && row_offset == 0`), or `None` for row-sliced
    /// strided sub-views.
    #[inline]
    pub const fn contiguous_data(&self) -> Option<&'a [T]> {
        if self.col_stride == self.n_rows && self.row_offset == 0 {
            Some(self.data)
        } else {
            None
        }
    }

    /// Returns the contiguous slice for column `col` (`0..n_cols`).
    #[inline]
    pub fn col(&self, col: usize) -> Result<&'a [T]> {
        if col >= self.n_cols {
            return Err(ArborError::InvalidData {
                context: "ColMajorView::col",
                reason: format!("col index {col} out of bounds for n_cols={}", self.n_cols),
            });
        }
        let start = col * self.col_stride + self.row_offset;
        Ok(&self.data[start..start + self.n_rows])
    }

    /// Returns a contiguous row sub-slice `rows` inside column `col`.
    #[inline]
    pub fn col_slice(&self, col: usize, rows: Range<usize>) -> Result<&'a [T]> {
        if col >= self.n_cols {
            return Err(ArborError::InvalidData {
                context: "ColMajorView::col_slice",
                reason: format!("col index {col} out of bounds for n_cols={}", self.n_cols),
            });
        }
        if rows.start > rows.end || rows.end > self.n_rows {
            return Err(ArborError::InvalidData {
                context: "ColMajorView::col_slice",
                reason: format!(
                    "row range {}..{} out of bounds for n_rows={}",
                    rows.start, rows.end, self.n_rows
                ),
            });
        }
        let col_base = col * self.col_stride + self.row_offset;
        Ok(&self.data[col_base + rows.start..col_base + rows.end])
    }

    /// Returns the element at `(row, col)`.
    #[inline]
    pub fn get(&self, row: usize, col: usize) -> Result<T> {
        if row >= self.n_rows {
            return Err(ArborError::InvalidData {
                context: "ColMajorView::get",
                reason: format!("row index {row} out of bounds for n_rows={}", self.n_rows),
            });
        }
        if col >= self.n_cols {
            return Err(ArborError::InvalidData {
                context: "ColMajorView::get",
                reason: format!("col index {col} out of bounds for n_cols={}", self.n_cols),
            });
        }
        Ok(self.data[col * self.col_stride + self.row_offset + row])
    }

    /// Returns an iterator over contiguous column slices of length `n_rows`, respecting strided
    /// row slicing.
    #[inline]
    pub fn cols_iter(&self) -> ColMajorColsIter<'a, T> {
        ColMajorColsIter {
            chunks: self.data.chunks_exact(self.col_stride),
            row_offset: self.row_offset,
            n_rows: self.n_rows,
        }
    }

    /// Returns an `O(1)` zero-copy strided sub-view covering the non-empty row range `range`.
    pub fn slice_rows(&self, range: Range<usize>) -> Result<Self> {
        if range.start > range.end || range.end > self.n_rows {
            return Err(ArborError::InvalidData {
                context: "ColMajorView::slice_rows",
                reason: format!(
                    "row range {}..{} out of bounds for n_rows={}",
                    range.start, range.end, self.n_rows
                ),
            });
        }
        let sub_rows = range.end - range.start;
        if sub_rows == 0 {
            return Err(ArborError::InvalidData {
                context: "ColMajorView::slice_rows",
                reason: "row slice range must be non-empty".to_string(),
            });
        }
        Ok(Self {
            data: self.data,
            n_rows: sub_rows,
            n_cols: self.n_cols,
            col_stride: self.col_stride,
            row_offset: self.row_offset + range.start,
        })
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
pub struct CsrView<'a, T: FloatElement> {
    n_rows: usize,
    n_cols: usize,
    indptr: &'a [usize],
    indices: &'a [u32],
    values: &'a [T],
}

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
        let expected_indptr_len = n_rows
            .checked_add(1)
            .ok_or_else(|| ArborError::InvalidData {
                context: "CsrView::try_new",
                reason: format!("n_rows ({n_rows}) + 1 overflows usize"),
            })?;
        if indptr.len() != expected_indptr_len {
            return Err(ArborError::ShapeMismatch {
                context: "CsrView::indptr",
                expected: expected_indptr_len,
                actual: indptr.len(),
            });
        }
        if indices.len() != values.len() {
            return Err(ArborError::ShapeMismatch {
                context: "CsrView::indices",
                expected: values.len(),
                actual: indices.len(),
            });
        }

        for r in 0..n_rows {
            if indptr[r + 1] < indptr[r] {
                return Err(ArborError::InvalidData {
                    context: "CsrView::indptr",
                    reason: format!(
                        "indptr is not monotonic at row {r}: {} > {}",
                        indptr[r],
                        indptr[r + 1]
                    ),
                });
            }
        }

        let base = indptr[0];
        let span = indptr[n_rows] - base;
        if span != values.len() {
            return Err(ArborError::ShapeMismatch {
                context: "CsrView::values",
                expected: span,
                actual: values.len(),
            });
        }

        let n_cols_u32 = n_cols as u32;
        for r in 0..n_rows {
            let row_start = indptr[r] - base;
            let row_end = indptr[r + 1] - base;
            let mut prev_col: Option<u32> = None;
            for &col in &indices[row_start..row_end] {
                if col >= n_cols_u32 {
                    return Err(ArborError::InvalidData {
                        context: "CsrView::indices",
                        reason: format!(
                            "column index {col} out of bounds for n_cols={n_cols} in row {r}"
                        ),
                    });
                }
                if let Some(prev) = prev_col
                    && col <= prev
                {
                    return Err(ArborError::InvalidData {
                        context: "CsrView::indices",
                        reason: format!(
                            "column indices in row {r} are not strictly increasing: {prev} followed by {col}"
                        ),
                    });
                }
                prev_col = Some(col);
            }
        }

        Ok(Self {
            n_rows,
            n_cols,
            indptr,
            indices,
            values,
        })
    }

    /// Returns the number of rows (`>= 1`).
    #[inline]
    pub const fn n_rows(&self) -> usize {
        self.n_rows
    }

    /// Returns the number of columns (`>= 1`).
    #[inline]
    pub const fn n_cols(&self) -> usize {
        self.n_cols
    }

    /// Returns the number of explicitly stored entries in this view.
    #[inline]
    pub const fn nnz(&self) -> usize {
        self.values.len()
    }

    /// Returns the relative base offset `indptr[0]`.
    #[inline]
    pub const fn base_offset(&self) -> usize {
        self.indptr[0]
    }

    /// Returns the raw `indptr` slice of length `n_rows + 1`.
    #[inline]
    pub const fn indptr(&self) -> &'a [usize] {
        self.indptr
    }

    /// Returns the explicitly stored column indices aligned 1:1 with [`Self::values`].
    #[inline]
    pub const fn indices(&self) -> &'a [u32] {
        self.indices
    }

    /// Returns the explicitly stored values aligned 1:1 with [`Self::indices`].
    #[inline]
    pub const fn values(&self) -> &'a [T] {
        self.values
    }

    /// Returns the fraction of explicitly stored entries over `n_rows * n_cols`.
    #[inline]
    pub fn density(&self) -> f64 {
        (self.values.len() as f64) / ((self.n_rows as f64) * (self.n_cols as f64))
    }

    /// Returns the relative range into `indices()` / `values()` for `row`.
    #[inline]
    pub fn row_range(&self, row: usize) -> Result<Range<usize>> {
        if row >= self.n_rows {
            return Err(ArborError::InvalidData {
                context: "CsrView::row_range",
                reason: format!("row index {row} out of bounds for n_rows={}", self.n_rows),
            });
        }
        let base = self.indptr[0];
        Ok((self.indptr[row] - base)..(self.indptr[row + 1] - base))
    }

    /// Returns `(col_indices, values)` for all explicitly stored entries in `row`.
    #[inline]
    pub fn row(&self, row: usize) -> Result<(&'a [u32], &'a [T])> {
        let range = self.row_range(row)?;
        Ok((&self.indices[range.clone()], &self.values[range]))
    }

    /// Looks up `(row, col)`, returning `Ok(Some(val))` if explicitly stored or `Ok(None)`
    /// if omitted (implicit `0.0`).
    #[inline]
    pub fn get(&self, row: usize, col: usize) -> Result<Option<T>> {
        if col >= self.n_cols {
            return Err(ArborError::InvalidData {
                context: "CsrView::get",
                reason: format!("col index {col} out of bounds for n_cols={}", self.n_cols),
            });
        }
        let (row_cols, row_vals) = self.row(row)?;
        let target = col as u32;
        match row_cols.binary_search(&target) {
            Ok(pos) => Ok(Some(row_vals[pos])),
            Err(_) => Ok(None),
        }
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
        if range.start > range.end || range.end > self.n_rows {
            return Err(ArborError::InvalidData {
                context: "CsrView::slice_rows",
                reason: format!(
                    "row range {}..{} out of bounds for n_rows={}",
                    range.start, range.end, self.n_rows
                ),
            });
        }
        let sub_rows = range.end - range.start;
        if sub_rows == 0 {
            return Err(ArborError::InvalidData {
                context: "CsrView::slice_rows",
                reason: "row slice range must be non-empty".to_string(),
            });
        }
        let base = self.indptr[0];
        let off0 = self.indptr[range.start] - base;
        let off1 = self.indptr[range.end] - base;
        Ok(Self {
            n_rows: sub_rows,
            n_cols: self.n_cols,
            indptr: &self.indptr[range.start..=range.end],
            indices: &self.indices[off0..off1],
            values: &self.values[off0..off1],
        })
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
            for r in 0..4 {
                for c in 0..3 {
                    let expected = rm_f64[(r + 1) * 3 + c];
                    let actual = sub.get_f64(r, c).unwrap();
                    if expected.is_nan() {
                        assert!(actual.is_nan());
                    } else {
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
}
