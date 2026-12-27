//! Exact 6-flag `TreeNode` routing parity, upfront `±inf` validation, zero-copy matrix
//! row readers, bottom-up cover conservation, and overflow-free Beta-Binomial Shapley weights.

use core::sync::atomic::{AtomicUsize, Ordering};

use arborsum_core::{
    ArborError, ColMajorView, FlatTree, FloatElement, MAX_OBLIVIOUS_DEPTH, ObliviousSplit,
    ObliviousTree, Result, RowBlockView, ThreadPool, TreeNode, canonicalize_f64,
    validate_row_block_no_inf, validate_slice_no_inf,
};

/// Internal sealed float trait providing branchless bitwise `±Inf` detection (`true` iff `±Inf`,
/// `false` for all finite numbers and all `NaN`s) that auto-vectorizes cleanly over slices.
pub(crate) trait ShapFloat: FloatElement {
    fn is_inf_bits(self) -> bool;
}

impl ShapFloat for f32 {
    #[inline(always)]
    fn is_inf_bits(self) -> bool {
        (self.to_bits() & 0x7FFF_FFFF) == 0x7F80_0000
    }
}

impl ShapFloat for f64 {
    #[inline(always)]
    fn is_inf_bits(self) -> bool {
        (self.to_bits() & 0x7FFF_FFFF_FFFF_FFFF) == 0x7FF0_0000_0000_0000
    }
}

use crate::config::CoverSource;
use crate::linear::{
    LinearEdgeTables, precompute_linear_edge_tables, precompute_oblivious_linear_edge_tables,
};
use crate::path_dependent::{FastPdTree, build_fast_pd_tree};

/// Zero-copy per-row feature accessor monomorphized across dense and sparse matrix views.
pub(crate) trait RowHandle: Copy {
    fn feature_f64(self, feat: usize) -> f64;
}

impl<T: FloatElement> RowHandle for &[T] {
    #[inline(always)]
    fn feature_f64(self, feat: usize) -> f64 {
        self[feat].to_f64()
    }
}

/// Zero-copy row-major matrix adapter.
pub(crate) struct RowMajorSource<'a, T: ShapFloat> {
    pub data: &'a [T],
    pub n_rows: usize,
    pub n_cols: usize,
}

/// Zero-copy contiguous column-major row handle.
#[derive(Clone, Copy)]
pub(crate) struct ColMajorContigRow<'a, T: ShapFloat> {
    data: &'a [T],
    stride: usize,
    row: usize,
}

impl<T: ShapFloat> RowHandle for ColMajorContigRow<'_, T> {
    #[inline(always)]
    fn feature_f64(self, feat: usize) -> f64 {
        self.data[feat * self.stride + self.row].to_f64()
    }
}

/// Zero-copy contiguous column-major matrix adapter.
pub(crate) struct ColMajorContigSource<'a, T: ShapFloat> {
    pub data: &'a [T],
    pub n_rows: usize,
    pub n_cols: usize,
}

/// Zero-copy strided column-major row handle.
#[derive(Clone, Copy)]
pub(crate) struct ColMajorStridedRow<'a, T: ShapFloat> {
    view: ColMajorView<'a, T>,
    row: usize,
}

impl<T: ShapFloat> RowHandle for ColMajorStridedRow<'_, T> {
    #[inline(always)]
    fn feature_f64(self, feat: usize) -> f64 {
        self.view
            .get(self.row, feat)
            .map_or(0.0, FloatElement::to_f64)
    }
}

/// Zero-copy strided column-major matrix adapter.
pub(crate) struct ColMajorStridedSource<'a, T: ShapFloat> {
    pub view: ColMajorView<'a, T>,
}

/// Zero-copy CSR sparse row handle.
#[derive(Clone, Copy)]
pub(crate) struct CsrRowHandle<'a, T: ShapFloat> {
    cols: &'a [u32],
    vals: &'a [T],
}

impl<T: ShapFloat> RowHandle for CsrRowHandle<'_, T> {
    #[inline(always)]
    fn feature_f64(self, feat: usize) -> f64 {
        let target = feat as u32;
        match self.cols.binary_search(&target) {
            Ok(pos) => self.vals[pos].to_f64(),
            Err(_) => 0.0,
        }
    }
}

/// Zero-copy CSR sparse matrix adapter.
pub(crate) struct CsrSource<'a, T: ShapFloat> {
    pub n_rows: usize,
    pub base: usize,
    pub indptr: &'a [usize],
    pub indices: &'a [u32],
    pub values: &'a [T],
}

/// Matrix abstraction providing `O(1)` zero-allocation [`RowHandle`]s and barrier-fused `±Inf`
/// row-range validation across all columns (including dummy columns and empty ensembles).
pub(crate) trait MatrixRows: Sync {
    type Row<'r>: RowHandle
    where
        Self: 'r;

    fn n_rows(&self) -> usize;
    fn row(&self, r: usize) -> Self::Row<'_>;

    /// Validates all columns in `start_row..end_row` for absence of `±Inf`, updating
    /// `earliest_inf_row` with the smallest failing row index and returning `true` iff every row
    /// in `start_row..end_row` is verified free of `±Inf` (and no strictly earlier row failed).
    fn validate_rows_no_inf(
        &self,
        start_row: usize,
        end_row: usize,
        earliest_inf_row: &AtomicUsize,
    ) -> bool;

    /// Returns the lexicographically earliest `(col, value)` containing `±Inf` in `row`.
    fn first_inf_in_row(&self, row: usize) -> Option<(usize, f64)>;
}

impl<T: ShapFloat> MatrixRows for RowMajorSource<'_, T> {
    type Row<'r>
        = &'r [T]
    where
        Self: 'r;

    #[inline(always)]
    fn n_rows(&self) -> usize {
        self.n_rows
    }

    #[inline(always)]
    fn row(&self, r: usize) -> Self::Row<'_> {
        let start = r * self.n_cols;
        &self.data[start..start + self.n_cols]
    }

    #[inline]
    fn validate_rows_no_inf(
        &self,
        start_row: usize,
        end_row: usize,
        earliest_inf_row: &AtomicUsize,
    ) -> bool {
        for r in start_row..end_row {
            if r >= earliest_inf_row.load(Ordering::Relaxed) {
                return false;
            }
            let start = r * self.n_cols;
            let row_slice = &self.data[start..start + self.n_cols];
            if row_slice.iter().any(|&x| x.is_inf_bits()) {
                earliest_inf_row.fetch_min(r, Ordering::Relaxed);
                return false;
            }
        }
        true
    }

    #[cold]
    fn first_inf_in_row(&self, row: usize) -> Option<(usize, f64)> {
        let start = row * self.n_cols;
        let row_slice = &self.data[start..start + self.n_cols];
        for (col, &v) in row_slice.iter().enumerate() {
            if v.is_inf_bits() {
                return Some((col, v.to_f64()));
            }
        }
        None
    }
}

impl<T: ShapFloat> MatrixRows for ColMajorContigSource<'_, T> {
    type Row<'r>
        = ColMajorContigRow<'r, T>
    where
        Self: 'r;

    #[inline(always)]
    fn n_rows(&self) -> usize {
        self.n_rows
    }

    #[inline(always)]
    fn row(&self, r: usize) -> Self::Row<'_> {
        ColMajorContigRow {
            data: self.data,
            stride: self.n_rows,
            row: r,
        }
    }

    #[inline]
    fn validate_rows_no_inf(
        &self,
        start_row: usize,
        end_row: usize,
        earliest_inf_row: &AtomicUsize,
    ) -> bool {
        let cap = earliest_inf_row.load(Ordering::Relaxed);
        if start_row >= cap {
            return false;
        }
        let mut local_limit = end_row.min(cap) - start_row;
        let mut found = false;
        for c in 0..self.n_cols {
            let col_base = c * self.n_rows + start_row;
            let slice = &self.data[col_base..col_base + local_limit];
            if let Some(off) = slice.iter().position(|&x| x.is_inf_bits()) {
                local_limit = off;
                found = true;
                if local_limit == 0 {
                    break;
                }
            }
        }
        if found {
            earliest_inf_row.fetch_min(start_row + local_limit, Ordering::Relaxed);
            return false;
        }
        end_row <= cap
    }

    #[cold]
    fn first_inf_in_row(&self, row: usize) -> Option<(usize, f64)> {
        for c in 0..self.n_cols {
            let v = self.data[c * self.n_rows + row];
            if v.is_inf_bits() {
                return Some((c, v.to_f64()));
            }
        }
        None
    }
}

impl<T: ShapFloat> MatrixRows for ColMajorStridedSource<'_, T> {
    type Row<'r>
        = ColMajorStridedRow<'r, T>
    where
        Self: 'r;

    #[inline(always)]
    fn n_rows(&self) -> usize {
        self.view.n_rows()
    }

    #[inline(always)]
    fn row(&self, r: usize) -> Self::Row<'_> {
        ColMajorStridedRow {
            view: self.view,
            row: r,
        }
    }

    #[inline]
    fn validate_rows_no_inf(
        &self,
        start_row: usize,
        end_row: usize,
        earliest_inf_row: &AtomicUsize,
    ) -> bool {
        let cap = earliest_inf_row.load(Ordering::Relaxed);
        if start_row >= cap {
            return false;
        }
        let mut local_limit = end_row.min(cap) - start_row;
        let mut found = false;
        let n_cols = self.view.n_cols();
        for c in 0..n_cols {
            if let Ok(slice) = self.view.col_slice(c, start_row..start_row + local_limit)
                && let Some(off) = slice.iter().position(|&x| x.is_inf_bits())
            {
                local_limit = off;
                found = true;
                if local_limit == 0 {
                    break;
                }
            }
        }
        if found {
            earliest_inf_row.fetch_min(start_row + local_limit, Ordering::Relaxed);
            return false;
        }
        end_row <= cap
    }

    #[cold]
    fn first_inf_in_row(&self, row: usize) -> Option<(usize, f64)> {
        let n_cols = self.view.n_cols();
        for c in 0..n_cols {
            if let Ok(v) = self.view.get(row, c)
                && v.is_inf_bits()
            {
                return Some((c, v.to_f64()));
            }
        }
        None
    }
}

impl<T: ShapFloat> MatrixRows for CsrSource<'_, T> {
    type Row<'r>
        = CsrRowHandle<'r, T>
    where
        Self: 'r;

    #[inline(always)]
    fn n_rows(&self) -> usize {
        self.n_rows
    }

    #[inline(always)]
    fn row(&self, r: usize) -> Self::Row<'_> {
        let start = self.indptr[r] - self.base;
        let end = self.indptr[r + 1] - self.base;
        CsrRowHandle {
            cols: &self.indices[start..end],
            vals: &self.values[start..end],
        }
    }

    #[inline]
    fn validate_rows_no_inf(
        &self,
        start_row: usize,
        end_row: usize,
        earliest_inf_row: &AtomicUsize,
    ) -> bool {
        for r in start_row..end_row {
            if r >= earliest_inf_row.load(Ordering::Relaxed) {
                return false;
            }
            let start = self.indptr[r] - self.base;
            let end = self.indptr[r + 1] - self.base;
            if self.values[start..end].iter().any(|&x| x.is_inf_bits()) {
                earliest_inf_row.fetch_min(r, Ordering::Relaxed);
                return false;
            }
        }
        true
    }

    #[cold]
    fn first_inf_in_row(&self, row: usize) -> Option<(usize, f64)> {
        let start = self.indptr[row] - self.base;
        let end = self.indptr[row + 1] - self.base;
        let cols = &self.indices[start..end];
        let vals = &self.values[start..end];
        let mut best: Option<(usize, f64)> = None;
        for (&col_u32, &v) in cols.iter().zip(vals) {
            if v.is_inf_bits() {
                let col = col_u32 as usize;
                match best {
                    None => best = Some((col, v.to_f64())),
                    Some((best_col, _)) if col < best_col => best = Some((col, v.to_f64())),
                    _ => {}
                }
            }
        }
        best
    }
}

/// Cold out-of-line slow path for extended numerical flags and categorical splits so the hot
/// numerical routing path stays compact inside L1i.
#[cold]
#[inline(never)]
fn eval_node_goes_left_slow(node: &TreeNode, cat_bitsets: &[u64], raw_val: f64) -> Result<bool> {
    if !node.is_categorical() {
        let is_missing = raw_val.is_nan()
            || (node.is_zero_as_missing() && raw_val.abs() <= TreeNode::LGB_ZERO_THRESHOLD);
        if is_missing {
            return Ok(node.default_left());
        }
        if node.is_strict_lt() {
            return Ok(raw_val < node.threshold());
        }
        return Ok(raw_val <= node.threshold());
    }

    if raw_val.is_nan() {
        return Ok(node.default_left());
    }
    let v = canonicalize_f64(raw_val);
    if v.fract() != 0.0 {
        return Err(ArborError::InvalidData {
            context: "eval_node_goes_left",
            reason: format!(
                "categorical feature {} requires an integer value, got {v}",
                node.feature
            ),
        });
    }
    if node.is_cat_right_bitset() {
        if v < 0.0 || v > f64::from(u32::MAX) {
            return Ok(true);
        }
        let code = v as u32;
        let word_idx = (code >> 6) as usize;
        let in_right = word_idx < usize::from(node.cat_bitset_words)
            && ((cat_bitsets[(node.cat_bitset_offset as usize) + word_idx] >> (code & 63)) & 1)
                != 0;
        Ok(!in_right)
    } else {
        if v < 0.0 || v > f64::from(u32::MAX) {
            return Ok(node.default_left());
        }
        let code = v as u32;
        let word_idx = (code >> 6) as usize;
        if word_idx >= usize::from(node.cat_bitset_words) {
            Ok(node.default_left())
        } else {
            let word = cat_bitsets[(node.cat_bitset_offset as usize) + word_idx];
            Ok(((word >> (code & 63)) & 1) != 0)
        }
    }
}

/// Evaluates whether a validated (non-infinite) feature value `raw_val` routes to `node.left_child`
/// using all 6 `TreeNode` flags (`IS_LEAF`, `DEFAULT_LEFT`, `CATEGORICAL`, `STRICT_LT`,
/// `ZERO_AS_MISSING`, `CAT_RIGHT_BITSET`) bit-for-bit identically to `TreeEnsemble::predict_*`.
///
/// Returns `Err(ArborError::InvalidData)` iff `node.is_categorical()` and `raw_val` is a finite
/// non-integer float (`canonicalize_f64(raw_val).fract() != 0.0`).
/// Infallible numerical split evaluation for trees with `cat_bitsets.is_empty()` (`!node.is_categorical()`),
/// matching [`eval_node_goes_left_finite`] bit-for-bit without `Result<bool, ArborError>` enum/drop glue.
#[inline(always)]
pub(crate) fn eval_numerical_node_goes_left_finite(node: &TreeNode, raw_val: f64) -> bool {
    if !node.is_zero_as_missing() {
        let cmp = if node.is_strict_lt() {
            raw_val < node.threshold()
        } else {
            raw_val <= node.threshold()
        };
        return cmp | (node.default_left() & raw_val.is_nan());
    }
    let is_missing = raw_val.is_nan() || raw_val.abs() <= TreeNode::LGB_ZERO_THRESHOLD;
    if is_missing {
        node.default_left()
    } else if node.is_strict_lt() {
        raw_val < node.threshold()
    } else {
        raw_val <= node.threshold()
    }
}

#[inline(always)]
pub(crate) fn eval_node_goes_left_finite(
    node: &TreeNode,
    cat_bitsets: &[u64],
    raw_val: f64,
) -> Result<bool> {
    if !node.is_categorical() && !node.is_zero_as_missing() {
        let cmp = if node.is_strict_lt() {
            raw_val < node.threshold()
        } else {
            raw_val <= node.threshold()
        };
        return Ok(cmp | (node.default_left() & raw_val.is_nan()));
    }
    eval_node_goes_left_slow(node, cat_bitsets, raw_val)
}

/// Evaluates whether `raw_val` routes to `node.left_child`, also rejecting `±inf` explicitly.
#[cfg(test)]
#[inline]
pub(crate) fn eval_node_goes_left(
    node: &TreeNode,
    cat_bitsets: &[u64],
    raw_val: f64,
) -> Result<bool> {
    if raw_val.is_infinite() {
        return Err(ArborError::InvalidFloat {
            context: "eval_node_goes_left",
            index: node.feature as usize,
            value: raw_val,
        });
    }
    eval_node_goes_left_finite(node, cat_bitsets, raw_val)
}

/// Cold out-of-line slow path for extended numerical flags and categorical oblivious splits.
#[cold]
#[inline(never)]
fn eval_oblivious_split_goes_left_slow(
    split: &ObliviousSplit,
    cat_bitsets: &[u64],
    raw_val: f64,
) -> Result<bool> {
    if !split.is_categorical() {
        let is_missing = raw_val.is_nan()
            || (split.is_zero_as_missing() && raw_val.abs() <= TreeNode::LGB_ZERO_THRESHOLD);
        if is_missing {
            return Ok(split.default_left());
        }
        if split.is_strict_lt() {
            return Ok(raw_val < split.threshold());
        }
        return Ok(raw_val <= split.threshold());
    }

    if raw_val.is_nan() {
        return Ok(split.default_left());
    }
    let v = canonicalize_f64(raw_val);
    if v.fract() != 0.0 {
        return Err(ArborError::InvalidData {
            context: "eval_oblivious_split_goes_left",
            reason: format!(
                "categorical feature {} requires an integer value, got {v}",
                split.feature
            ),
        });
    }
    if split.is_cat_right_bitset() {
        if v < 0.0 || v > f64::from(u32::MAX) {
            return Ok(true);
        }
        let code = v as u32;
        let word_idx = (code >> 6) as usize;
        let in_right = word_idx < usize::from(split.cat_bitset_words)
            && ((cat_bitsets[(split.cat_bitset_offset as usize) + word_idx] >> (code & 63)) & 1)
                != 0;
        Ok(!in_right)
    } else {
        if v < 0.0 || v > f64::from(u32::MAX) {
            return Ok(split.default_left());
        }
        let code = v as u32;
        let word_idx = (code >> 6) as usize;
        if word_idx >= usize::from(split.cat_bitset_words) {
            Ok(split.default_left())
        } else {
            let word = cat_bitsets[(split.cat_bitset_offset as usize) + word_idx];
            Ok(((word >> (code & 63)) & 1) != 0)
        }
    }
}

/// Evaluates whether a validated (non-infinite) feature value `raw_val` routes left (`bit = 0`)
/// under an [`ObliviousSplit`] using all 5 routing flags (`DEFAULT_LEFT`, `CATEGORICAL`,
/// `STRICT_LT`, `ZERO_AS_MISSING`, `CAT_RIGHT_BITSET`) identically to [`eval_node_goes_left_finite`].
#[inline(always)]
pub(crate) fn eval_oblivious_split_goes_left_finite(
    split: &ObliviousSplit,
    cat_bitsets: &[u64],
    raw_val: f64,
) -> Result<bool> {
    if !split.is_categorical() && !split.is_zero_as_missing() {
        let cmp = if split.is_strict_lt() {
            raw_val < split.threshold()
        } else {
            raw_val <= split.threshold()
        };
        return Ok(cmp | (split.default_left() & raw_val.is_nan()));
    }
    eval_oblivious_split_goes_left_slow(split, cat_bitsets, raw_val)
}

/// Evaluates all `D <= MAX_OBLIVIOUS_DEPTH` oblivious level routing decisions ONCE per row into
/// `level_go_left[0..D]` (`O(D)` hoist eliminating `RowHandle` loads and flag branches inside the
/// implicit binary tree walk).
#[inline]
pub(crate) fn eval_oblivious_levels_goes_left<R: RowHandle>(
    splits: &[ObliviousSplit],
    cat_bitsets: &[u64],
    row: R,
    level_go_left: &mut [bool; MAX_OBLIVIOUS_DEPTH],
) -> Result<()> {
    for (lvl, split) in splits.iter().enumerate() {
        let val = row.feature_f64(split.feature as usize);
        level_go_left[lvl] = eval_oblivious_split_goes_left_finite(split, cat_bitsets, val)?;
    }
    Ok(())
}

/// Routes a validated (non-infinite) row down `tree` to its terminal leaf node index.
#[inline]
pub(crate) fn route_row_to_leaf<R: RowHandle>(tree: &FlatTree, row: R) -> Result<usize> {
    let nodes = tree.nodes();
    let cat_bitsets = tree.cat_bitsets();
    let mut idx = 0usize;
    loop {
        let node = &nodes[idx];
        if node.is_leaf() {
            return Ok(idx);
        }
        let val = row.feature_f64(node.feature as usize);
        let go_left = eval_node_goes_left_finite(node, cat_bitsets, val)?;
        idx = if go_left {
            node.left_child as usize
        } else {
            node.right_child() as usize
        };
    }
}

/// 8-row interleaved branchless numerical leaf-hit counter for pure-numerical [`FlatTree`]s
/// (`!has_cat && !has_zero_as_missing`). Hides dependent node/feature load latency across 8
/// independent lanes and eliminates split-direction branch mispredictions.
fn count_flat_numerical_hits<const STRICT_MODE: u8, M: MatrixRows>(
    nodes: &[TreeNode],
    matrix: &M,
    counts: &mut [u64],
) {
    let n_rows = matrix.n_rows();
    if nodes.is_empty() || nodes[0].is_leaf() {
        if !counts.is_empty() {
            counts[0] += n_rows as u64;
        }
        return;
    }
    let mut r = 0usize;
    while r + 8 <= n_rows {
        let rows = [
            matrix.row(r),
            matrix.row(r + 1),
            matrix.row(r + 2),
            matrix.row(r + 3),
            matrix.row(r + 4),
            matrix.row(r + 5),
            matrix.row(r + 6),
            matrix.row(r + 7),
        ];
        let mut idx = [0usize; 8];
        loop {
            let mut any_internal = false;
            for k in 0..8 {
                let node = &nodes[idx[k]];
                if !node.is_leaf() {
                    any_internal = true;
                    let val = rows[k].feature_f64(node.feature as usize);
                    let cmp = match STRICT_MODE {
                        0 => val <= node.threshold(),
                        1 => val < node.threshold(),
                        _ => {
                            if node.is_strict_lt() {
                                val < node.threshold()
                            } else {
                                val <= node.threshold()
                            }
                        }
                    };
                    let go_left = cmp | (node.default_left() & val.is_nan());
                    idx[k] = if go_left {
                        node.left_child as usize
                    } else {
                        node.right_child() as usize
                    };
                }
            }
            if !any_internal {
                break;
            }
        }
        for &leaf in &idx {
            counts[leaf] += 1;
        }
        r += 8;
    }
    while r < n_rows {
        let row = matrix.row(r);
        let mut idx = 0usize;
        loop {
            let node = &nodes[idx];
            if node.is_leaf() {
                break;
            }
            let val = row.feature_f64(node.feature as usize);
            let cmp = match STRICT_MODE {
                0 => val <= node.threshold(),
                1 => val < node.threshold(),
                _ => {
                    if node.is_strict_lt() {
                        val < node.threshold()
                    } else {
                        val <= node.threshold()
                    }
                }
            };
            let go_left = cmp | (node.default_left() & val.is_nan());
            idx = if go_left {
                node.left_child as usize
            } else {
                node.right_child() as usize
            };
        }
        counts[idx] += 1;
        r += 1;
    }
}

/// Counts leaf hits across all rows of `matrix` for a pure-numerical [`FlatTree`] (`returns true`),
/// or returns `false` if the tree contains categorical or `ZERO_AS_MISSING` splits so callers can
/// fall back to exact row-error-reporting traversal.
pub(crate) fn try_count_flat_numerical_hits<M: MatrixRows>(
    tree: &FlatTree,
    matrix: &M,
    counts: &mut [u64],
) -> bool {
    if !tree.cat_bitsets().is_empty() {
        return false;
    }
    let nodes = tree.nodes();
    let mut any_strict = false;
    let mut any_non_strict = false;
    for node in nodes {
        if !node.is_leaf() {
            if node.is_categorical() || node.is_zero_as_missing() {
                return false;
            }
            if node.is_strict_lt() {
                any_strict = true;
            } else {
                any_non_strict = true;
            }
        }
    }
    if !any_strict {
        count_flat_numerical_hits::<0, M>(nodes, matrix, counts);
    } else if !any_non_strict {
        count_flat_numerical_hits::<1, M>(nodes, matrix, counts);
    } else {
        count_flat_numerical_hits::<2, M>(nodes, matrix, counts);
    }
    true
}

/// Counts leaf hits across all rows of `matrix` for a pure-numerical [`ObliviousTree`]
/// (`returns true`), or returns `false` if any level has categorical or `ZERO_AS_MISSING` flags.
pub(crate) fn try_count_oblivious_numerical_hits<M: MatrixRows>(
    tree: &ObliviousTree,
    matrix: &M,
    counts: &mut [u64],
) -> bool {
    if !tree.cat_bitsets().is_empty() {
        return false;
    }
    let splits = tree.splits();
    for split in splits {
        if split.is_categorical() || split.is_zero_as_missing() {
            return false;
        }
    }
    let n_rows = matrix.n_rows();
    if splits.is_empty() {
        if !counts.is_empty() {
            counts[0] += n_rows as u64;
        }
        return true;
    }
    let mut r = 0usize;
    while r + 8 <= n_rows {
        let rows = [
            matrix.row(r),
            matrix.row(r + 1),
            matrix.row(r + 2),
            matrix.row(r + 3),
            matrix.row(r + 4),
            matrix.row(r + 5),
            matrix.row(r + 6),
            matrix.row(r + 7),
        ];
        let mut idx = [0usize; 8];
        for split in splits {
            let feat = split.feature as usize;
            let thresh = split.threshold();
            let strict_lt = split.is_strict_lt();
            let def_left = split.default_left();
            for k in 0..8 {
                let val = rows[k].feature_f64(feat);
                let cmp = if strict_lt {
                    val < thresh
                } else {
                    val <= thresh
                };
                let go_left = cmp | (def_left & val.is_nan());
                idx[k] = (idx[k] << 1) | usize::from(!go_left);
            }
        }
        for &leaf in &idx {
            counts[leaf] += 1;
        }
        r += 8;
    }
    while r < n_rows {
        let row = matrix.row(r);
        let mut idx = 0usize;
        for split in splits {
            let val = row.feature_f64(split.feature as usize);
            let cmp = if split.is_strict_lt() {
                val < split.threshold()
            } else {
                val <= split.threshold()
            };
            let go_left = cmp | (split.default_left() & val.is_nan());
            idx = (idx << 1) | usize::from(!go_left);
        }
        counts[idx] += 1;
        r += 1;
    }
    true
}

/// Routes a validated (non-infinite) row down an [`ObliviousTree`] in `O(D)` to its MSB-first
/// leaf index `0..(1 << D)`.
#[inline]
pub(crate) fn route_row_to_oblivious_leaf<R: RowHandle>(
    tree: &ObliviousTree,
    row: R,
) -> Result<usize> {
    let splits = tree.splits();
    let cat_bitsets = tree.cat_bitsets();
    let mut idx = 0usize;
    for split in splits {
        let val = row.feature_f64(split.feature as usize);
        let go_left = eval_oblivious_split_goes_left_finite(split, cat_bitsets, val)?;
        idx = (idx << 1) | usize::from(!go_left);
    }
    Ok(idx)
}

/// Validates a single row slice for length parity and absence of `±inf`.
#[inline]
pub(crate) fn validate_single_row_no_inf<T: FloatElement>(
    row: &[T],
    n_features: usize,
    context: &'static str,
) -> Result<()> {
    validate_slice_no_inf(row, n_features, context)
}

/// Validates any [`RowBlockView`] for absence of `±inf` with lexicographically earliest `(row, col)`
/// reporting and zero heap allocations.
#[inline]
pub(crate) fn validate_block_no_inf(
    view: RowBlockView<'_>,
    pool: &ThreadPool,
    context: &'static str,
) -> Result<()> {
    validate_row_block_no_inf(view, Some(pool), context)
}

/// Geometry backing a [`CompiledShapTree`]: either greedy [`FlatTree`] (`V == 1` or `V >= 2`)
/// or compact symmetric [`ObliviousTree`] (`D <= 16`, `V == 1` or `V >= 2`).
#[derive(Clone, Debug)]
pub(crate) enum CompiledTreeKind {
    /// Greedy flat decision tree (`leaf_values` empty when `leaf_dim == 1`, else
    /// `num_leaves * leaf_dim` indexed `[node.leaf_id() as usize * leaf_dim + k]`).
    Flat {
        nodes: Vec<TreeNode>,
        leaf_values: Vec<f64>,
    },
    /// Symmetric (oblivious) decision tree (`depth = D in 0..=16`,
    /// `leaf_values.len() == (1 << D) * leaf_dim`, MSB-first leaf index).
    Oblivious {
        depth: usize,
        splits: Vec<ObliviousSplit>,
        level_local_feat: Vec<u32>,
        leaf_values: Vec<f64>,
    },
}

/// Compiled, cover-conserved decision tree representation optimized for Path-Dependent,
/// Gauss-Legendre Linear, Conditioned Interactions, and Interventional TreeSHAP.
///
/// Internal node split features are compacted into dense local indices `0..local_to_global.len()`
/// so per-worker feature-state arrays remain L1d-resident even on wide (`p = 10,000+`) datasets.
#[derive(Clone, Debug)]
pub(crate) struct CompiledShapTree {
    pub kind: CompiledTreeKind,
    /// Per-leaf output dimensionality (`V == 1` for scalar trees, `V == K >= 2` for vector-leaf).
    pub leaf_dim: usize,
    pub cat_bitsets: Vec<u64>,
    /// Left child cover ratio `C[lc] / C[u]` (exact bottom-up conservation `r_left + r_right == 1`).
    /// Length `nodes.len()` for `Flat`, `num_internal = (1 << D) - 1` for `Oblivious`, or empty
    /// for interventional-only trees.
    pub r_left: Vec<f64>,
    /// Right child cover ratio `C[rc] / C[u]`. Empty for interventional-only trees.
    pub r_right: Vec<f64>,
    /// Dense local feature index `0..local_to_global.len()` per node (`0` for leaves; empty for
    /// `Oblivious`, which uses `level_local_feat`).
    pub local_feat: Vec<u32>,
    /// Sorted unique global feature indices split upon by this tree.
    pub local_to_global: Vec<u32>,
    pub max_depth: usize,
    /// Expected tree raw output per leaf vector lane (`len == leaf_dim`).
    pub expected_values: Vec<f64>,
    /// Precomputed division-free Gauss-Legendre edge quadrature tables (empty for
    /// `max_depth == 0` or interventional-only trees).
    pub linear_tables: LinearEdgeTables,
    /// Pre-flattened pure-numerical hot-node table for fast scalar Path-Dependent TreeSHAP.
    pub fast_pd: FastPdTree,
}

impl CompiledShapTree {
    /// Logical node count (explicit `nodes.len()` for `Flat`, implicit `(1 << (D + 1)) - 1` for
    /// `Oblivious`).
    #[inline]
    pub(crate) fn num_nodes(&self) -> usize {
        match &self.kind {
            CompiledTreeKind::Flat { nodes, .. } => nodes.len(),
            CompiledTreeKind::Oblivious { depth, .. } => (1usize << (depth + 1)) - 1,
        }
    }
}

/// Builds the dense local feature mapping `(local_feat, local_to_global)` for a [`FlatTree`].
pub(crate) fn build_local_feature_map(nodes: &[TreeNode]) -> (Vec<u32>, Vec<u32>) {
    let mut active: Vec<u32> = Vec::new();
    for node in nodes {
        if !node.is_leaf() {
            active.push(node.feature);
        }
    }
    active.sort_unstable();
    active.dedup();

    let mut local_feat = vec![0u32; nodes.len()];
    for (idx, node) in nodes.iter().enumerate() {
        if !node.is_leaf()
            && let Ok(pos) = active.binary_search(&node.feature)
        {
            local_feat[idx] = pos as u32;
        }
    }
    (local_feat, active)
}

/// Builds the dense local feature mapping `(level_local_feat, local_to_global)` for an
/// [`ObliviousTree`].
pub(crate) fn build_oblivious_local_feature_map(splits: &[ObliviousSplit]) -> (Vec<u32>, Vec<u32>) {
    let mut active: Vec<u32> = splits.iter().map(|s| s.feature).collect();
    active.sort_unstable();
    active.dedup();

    let mut level_local_feat = vec![0u32; splits.len()];
    for (lvl, split) in splits.iter().enumerate() {
        if let Ok(pos) = active.binary_search(&split.feature) {
            level_local_feat[lvl] = pos as u32;
        }
    }
    (level_local_feat, active)
}

/// Propagates leaf covers bottom-up (`C[u] = C[lc] + C[rc]`) for a [`FlatTree`] (`V == 1` or
/// `V >= 2`) and derives exact conserved cover ratios `r_left[u] + r_right[u] == 1.0` and tree
/// expected values `sum_l (C[l] / C[0]) * v_{l, k}`.
///
/// For zero-cover internal subtrees (possible under empirical background calibration when a
/// branch received 0 background rows), assigns symmetric `0.5 / 0.5` ratios so shift-invariance
/// and dummy-split cancellation remain exact everywhere while the parent edge entering the dead
/// branch still carries `z_e = 0.0`.
fn compile_with_leaf_covers(
    tree: &FlatTree,
    mut cover: Vec<f64>,
    tree_idx: usize,
    context: &'static str,
) -> Result<CompiledShapTree> {
    let nodes = tree.nodes();
    let n_nodes = nodes.len();
    let leaf_dim = tree.leaf_vector_dim() as usize;
    let mut r_left = vec![0.0_f64; n_nodes];
    let mut r_right = vec![0.0_f64; n_nodes];

    for idx in (0..n_nodes).rev() {
        let node = &nodes[idx];
        if !node.is_leaf() {
            let lc = node.left_child as usize;
            let rc = node.right_child() as usize;
            let c_total = cover[lc] + cover[rc];
            if !c_total.is_finite() {
                return Err(ArborError::InvalidFloat {
                    context,
                    index: idx,
                    value: c_total,
                });
            }
            cover[idx] = c_total;
            if c_total > 0.0 {
                r_left[idx] = cover[lc] / c_total;
                r_right[idx] = cover[rc] / c_total;
            } else {
                r_left[idx] = 0.5;
                r_right[idx] = 0.5;
            }
        }
    }

    let root_cover = cover[0];
    if !(root_cover > 0.0 && root_cover.is_finite()) {
        return Err(ArborError::InvalidData {
            context,
            reason: format!(
                "tree {tree_idx} has non-positive or non-finite root cover ({root_cover})"
            ),
        });
    }

    let mut expected_values = vec![0.0_f64; leaf_dim];
    if leaf_dim == 1 {
        for (idx, node) in nodes.iter().enumerate() {
            if node.is_leaf() && cover[idx] > 0.0 {
                expected_values[0] += (cover[idx] / root_cover) * node.leaf_value();
            }
        }
    } else if let Some(slab) = tree.leaf_values() {
        for (idx, node) in nodes.iter().enumerate() {
            if node.is_leaf() && cover[idx] > 0.0 {
                let w = cover[idx] / root_cover;
                let lid = node.leaf_id() as usize;
                let v_slice = &slab[lid * leaf_dim..(lid + 1) * leaf_dim];
                for k in 0..leaf_dim {
                    expected_values[k] += w * v_slice[k];
                }
            }
        }
    }

    let (local_feat, local_to_global) = build_local_feature_map(nodes);
    let max_depth = tree.max_depth() as usize;
    let linear_tables = precompute_linear_edge_tables(
        nodes,
        &r_left,
        &r_right,
        &local_feat,
        local_to_global.len(),
        max_depth,
    );
    let fast_pd = build_fast_pd_tree(
        nodes,
        &linear_tables.internal_id,
        &r_left,
        &r_right,
        &local_feat,
        local_to_global.len(),
        max_depth,
        leaf_dim,
    );
    let leaf_values = if leaf_dim == 1 {
        Vec::new()
    } else {
        tree.leaf_values().map_or_else(Vec::new, |s| s.to_vec())
    };

    Ok(CompiledShapTree {
        kind: CompiledTreeKind::Flat {
            nodes: nodes.to_vec(),
            leaf_values,
        },
        leaf_dim,
        cat_bitsets: tree.cat_bitsets().to_vec(),
        r_left,
        r_right,
        local_feat,
        local_to_global,
        max_depth,
        expected_values,
        linear_tables,
        fast_pd,
    })
}

/// Propagates leaf covers bottom-up across the implicit complete binary tree of an
/// [`ObliviousTree`] (`D in 0..=16`, `V == 1` or `V >= 2`), applying the exact `0.5 / 0.5`
/// zero-cover invariant on empty symmetric subtrees.
fn compile_oblivious_with_leaf_covers(
    tree: &ObliviousTree,
    cover_leaf: &[f64],
    tree_idx: usize,
    context: &'static str,
) -> Result<CompiledShapTree> {
    let depth = tree.depth();
    let num_leaves = 1usize << depth;
    let num_internal = num_leaves - 1;
    let leaf_dim = tree.leaf_vector_dim() as usize;
    debug_assert_eq!(cover_leaf.len(), num_leaves);

    let mut cover = vec![0.0_f64; num_internal + num_leaves];
    cover[num_internal..].copy_from_slice(cover_leaf);

    let mut r_left = vec![0.0_f64; num_internal];
    let mut r_right = vec![0.0_f64; num_internal];

    for u in (0..num_internal).rev() {
        let c_left = cover[2 * u + 1];
        let c_right = cover[2 * u + 2];
        let c_tot = c_left + c_right;
        if !c_tot.is_finite() {
            return Err(ArborError::InvalidFloat {
                context,
                index: u,
                value: c_tot,
            });
        }
        cover[u] = c_tot;
        if c_tot > 0.0 {
            r_left[u] = c_left / c_tot;
            r_right[u] = c_right / c_tot;
        } else {
            r_left[u] = 0.5;
            r_right[u] = 0.5;
        }
    }

    let root_cover = cover[0];
    if !(root_cover > 0.0 && root_cover.is_finite()) {
        return Err(ArborError::InvalidData {
            context,
            reason: format!(
                "oblivious tree {tree_idx} has non-positive or non-finite root cover ({root_cover})"
            ),
        });
    }

    let lv = tree.leaf_values();
    let mut expected_values = vec![0.0_f64; leaf_dim];
    if depth == 0 {
        expected_values.copy_from_slice(&lv[..leaf_dim]);
    } else {
        for (l, &cl) in cover_leaf.iter().enumerate() {
            if cl > 0.0 {
                let w = cl / root_cover;
                let base = l * leaf_dim;
                for k in 0..leaf_dim {
                    expected_values[k] += w * lv[base + k];
                }
            }
        }
    }

    let (level_local_feat, local_to_global) = build_oblivious_local_feature_map(tree.splits());
    let linear_tables = precompute_oblivious_linear_edge_tables(
        depth,
        &r_left,
        &r_right,
        &level_local_feat,
        local_to_global.len(),
        lv,
    );
    let oblivious_bounded =
        leaf_dim == 1 && depth >= 1 && lv.iter().all(|v| v.is_finite() && v.abs() <= 1e150);

    Ok(CompiledShapTree {
        kind: CompiledTreeKind::Oblivious {
            depth,
            splits: tree.splits().to_vec(),
            level_local_feat,
            leaf_values: lv.to_vec(),
        },
        leaf_dim,
        cat_bitsets: tree.cat_bitsets().to_vec(),
        r_left,
        r_right,
        local_feat: Vec::new(),
        local_to_global,
        max_depth: depth,
        expected_values,
        linear_tables,
        fast_pd: FastPdTree {
            nodes: Vec::new(),
            has_rep: false,
            oblivious_bounded,
        },
    })
}

/// Compiles an [`ObliviousTree`] with `ObliviousLeafStat` metadata into a cover-conserved
/// [`CompiledShapTree`], permitting empty symmetric cells (`sample_count == 0, sum_hess == 0.0`).
pub(crate) fn compile_oblivious_from_stats(
    tree: &ObliviousTree,
    tree_idx: usize,
    cover_source: CoverSource,
) -> Result<CompiledShapTree> {
    const CTX: &str = "TreeShapExplainer::new";
    let Some(stats) = tree.leaf_stats() else {
        return Err(ArborError::InvalidData {
            context: CTX,
            reason: format!(
                "oblivious tree {tree_idx} has leaf_stats == None (missing ObliviousLeafStat metadata); use TreeShapExplainer::from_background_cover or InterventionalTreeShapExplainer::new instead"
            ),
        });
    };

    let num_leaves = 1usize << tree.depth();
    if stats.len() != num_leaves {
        return Err(ArborError::ShapeMismatch {
            context: CTX,
            expected: num_leaves,
            actual: stats.len(),
        });
    }

    let mut total_samples: u64 = 0;
    let mut total_sum_hess = 0.0_f64;
    let mut all_nonempty_pos_hess = true;

    for (l, st) in stats.iter().enumerate() {
        if !st.sum_hess.is_finite() {
            return Err(ArborError::InvalidFloat {
                context: CTX,
                index: l,
                value: st.sum_hess,
            });
        }
        if st.sum_hess < 0.0 {
            return Err(ArborError::InvalidData {
                context: CTX,
                reason: format!(
                    "oblivious tree {tree_idx} leaf {l} has negative sum_hess ({})",
                    st.sum_hess
                ),
            });
        }
        if st.sample_count == 0 && st.sum_hess != 0.0 {
            return Err(ArborError::InvalidData {
                context: CTX,
                reason: format!(
                    "oblivious tree {tree_idx} empty leaf {l} (sample_count == 0) has non-zero sum_hess ({})",
                    st.sum_hess
                ),
            });
        }
        if st.sample_count > 0 && st.sum_hess <= 0.0 {
            all_nonempty_pos_hess = false;
        }
        total_samples = total_samples.saturating_add(u64::from(st.sample_count));
        total_sum_hess += st.sum_hess;
    }

    if total_samples == 0 {
        return Err(ArborError::InvalidData {
            context: CTX,
            reason: format!("oblivious tree {tree_idx} has total sample_count == 0 across leaves"),
        });
    }

    let use_sum_hess = match cover_source {
        CoverSource::Auto => {
            all_nonempty_pos_hess && total_sum_hess > 0.0 && total_sum_hess.is_finite()
        }
        CoverSource::SumHess => {
            if !all_nonempty_pos_hess || !(total_sum_hess > 0.0 && total_sum_hess.is_finite()) {
                return Err(ArborError::InvalidData {
                    context: CTX,
                    reason: format!(
                        "oblivious tree {tree_idx} has a non-empty leaf with non-positive sum_hess or non-finite total sum_hess ({total_sum_hess}) under CoverSource::SumHess; use CoverSource::Auto or CoverSource::SampleCount"
                    ),
                });
            }
            true
        }
        CoverSource::SampleCount => false,
    };

    let mut cover_leaf = vec![0.0_f64; num_leaves];
    for (l, st) in stats.iter().enumerate() {
        cover_leaf[l] = if use_sum_hess {
            st.sum_hess
        } else {
            f64::from(st.sample_count)
        };
    }

    compile_oblivious_with_leaf_covers(tree, &cover_leaf, tree_idx, CTX)
}

/// Compiles an [`ObliviousTree`] using empirical leaf hit counts routed from a background dataset.
pub(crate) fn compile_oblivious_from_leaf_counts(
    tree: &ObliviousTree,
    leaf_counts: &[u64],
    tree_idx: usize,
) -> Result<CompiledShapTree> {
    const CTX: &str = "TreeShapExplainer::from_background_cover";
    let cover_leaf: Vec<f64> = leaf_counts.iter().map(|&c| c as f64).collect();
    compile_oblivious_with_leaf_covers(tree, &cover_leaf, tree_idx, CTX)
}

/// Compiles a [`FlatTree`] with `TreeNodeStat` metadata into a cover-conserved [`CompiledShapTree`].
pub(crate) fn compile_tree_from_stats(
    tree: &FlatTree,
    tree_idx: usize,
    cover_source: CoverSource,
) -> Result<CompiledShapTree> {
    const CTX: &str = "TreeShapExplainer::new";
    let Some(stats) = tree.stats() else {
        return Err(ArborError::InvalidData {
            context: CTX,
            reason: format!(
                "tree {tree_idx} has stats == None (missing TreeNodeStat metadata, e.g. imported XGBoost JSON); use TreeShapExplainer::from_background_cover or InterventionalTreeShapExplainer::new instead"
            ),
        });
    };

    let nodes = tree.nodes();
    let n_nodes = nodes.len();
    let mut leaf_covers = vec![0.0_f64; n_nodes];

    let use_sum_hess = match cover_source {
        CoverSource::Auto => nodes
            .iter()
            .enumerate()
            .filter(|(_, n)| n.is_leaf())
            .all(|(i, _)| stats[i].sum_hess > 0.0 && stats[i].sum_hess.is_finite()),
        CoverSource::SumHess => {
            for (idx, node) in nodes.iter().enumerate() {
                if node.is_leaf() && !(stats[idx].sum_hess > 0.0 && stats[idx].sum_hess.is_finite())
                {
                    return Err(ArborError::InvalidData {
                        context: CTX,
                        reason: format!(
                            "tree {tree_idx} leaf node {idx} has non-positive sum_hess ({}) under CoverSource::SumHess; use CoverSource::Auto or CoverSource::SampleCount",
                            stats[idx].sum_hess
                        ),
                    });
                }
            }
            true
        }
        CoverSource::SampleCount => false,
    };

    for (idx, node) in nodes.iter().enumerate() {
        if node.is_leaf() {
            leaf_covers[idx] = if use_sum_hess {
                stats[idx].sum_hess
            } else {
                f64::from(stats[idx].sample_count)
            };
        }
    }

    compile_with_leaf_covers(tree, leaf_covers, tree_idx, CTX)
}

/// Compiles a [`FlatTree`] using empirical leaf hit counts routed from a background dataset.
pub(crate) fn compile_tree_from_leaf_counts(
    tree: &FlatTree,
    leaf_counts: &[u64],
    tree_idx: usize,
) -> Result<CompiledShapTree> {
    const CTX: &str = "TreeShapExplainer::from_background_cover";
    let nodes = tree.nodes();
    let mut leaf_covers = vec![0.0_f64; nodes.len()];
    for (idx, node) in nodes.iter().enumerate() {
        if node.is_leaf() {
            leaf_covers[idx] = leaf_counts[idx] as f64;
        }
    }
    compile_with_leaf_covers(tree, leaf_covers, tree_idx, CTX)
}

/// Overflow-free exact Beta-Binomial Shapley weight table:
///
/// `W_m(i) = i! * (m - 1 - i)! / m!` for `1 <= m <= max_m` and `0 <= i < m`.
///
/// Stored as a contiguous triangular slice where row `m` occupies
/// `row_offset(m) .. row_offset(m) + m` with `row_offset(m) = m * (m - 1) / 2`.
#[derive(Clone, Debug)]
pub(crate) struct BetaWeightTable {
    max_m: usize,
    weights: Vec<f64>,
    diag_weights: Vec<f64>,
    diag_offsets: Vec<usize>,
}

impl BetaWeightTable {
    /// Builds the exact symmetric table for all `1 <= m <= max_m` without factorial overflow,
    /// plus contiguous diagonal slices `diag_row(rem)[d] = W_{d + rem + 1}(d)` for `O(1)`
    /// zero-gather interventional leaf weight borrows.
    pub(crate) fn new(max_m: usize) -> Self {
        let total = max_m.saturating_mul(max_m.saturating_add(1)) / 2;
        let mut weights = vec![0.0_f64; total];
        for m in 1..=max_m {
            let base = m * (m - 1) / 2;
            let row = &mut weights[base..base + m];
            let mut val = 1.0 / (m as f64);
            row[0] = val;
            row[m - 1] = val;
            let half = (m - 1) / 2;
            for i in 0..half {
                val *= ((i + 1) as f64) / ((m - 1 - i) as f64);
                row[i + 1] = val;
                row[m - 2 - i] = val;
            }
        }
        let mut diag_offsets = Vec::with_capacity(max_m);
        let mut diag_weights = Vec::with_capacity(total);
        for rem in 0..max_m {
            diag_offsets.push(diag_weights.len());
            let len = max_m - rem;
            for d in 0..len {
                let m = d + rem + 1;
                let base = m * (m - 1) / 2;
                diag_weights.push(weights[base + d]);
            }
        }
        Self {
            max_m,
            weights,
            diag_weights,
            diag_offsets,
        }
    }

    /// Returns the weight row `W_m[0..m]` for `1 <= m <= self.max_m`.
    #[inline(always)]
    pub(crate) fn row(&self, m: usize) -> &[f64] {
        debug_assert!(m >= 1 && m <= self.max_m);
        let base = m * (m - 1) / 2;
        &self.weights[base..base + m]
    }

    /// Returns the contiguous diagonal slice `diag_row(rem)[d] == self.row(d + rem + 1)[d]`
    /// for `rem in 0..self.max_m` and `d in 0..(self.max_m - rem)`.
    #[inline(always)]
    pub(crate) fn diag_row(&self, rem: usize) -> &[f64] {
        debug_assert!(rem < self.max_m);
        let start = self.diag_offsets[rem];
        let len = self.max_m - rem;
        &self.diag_weights[start..start + len]
    }
}

#[cfg(test)]
mod tests {
    use arborsum_core::{LEAF_NODE_INDEX, PostTransform, RowMajorView, TreeEnsemble, TreeNodeStat};

    use super::*;

    #[test]
    fn eval_node_goes_left_matches_all_six_tree_node_flags() {
        // 1. Standard numerical (<=)
        let n_le = TreeNode::numerical_split(0, 1.5, 1, 2, true, 0);
        assert!(eval_node_goes_left(&n_le, &[], 1.5).expect("eq"));
        assert!(!eval_node_goes_left(&n_le, &[], 1.500001).expect("gt"));
        assert!(eval_node_goes_left(&n_le, &[], f64::NAN).expect("nan default_left"));
        assert!(matches!(
            eval_node_goes_left(&n_le, &[], f64::INFINITY),
            Err(ArborError::InvalidFloat { .. })
        ));

        // 2. Strict LT (<)
        let n_lt = TreeNode::numerical_split_with_flags(0, 1.5, 1, 2, false, true, false, 0);
        assert!(!eval_node_goes_left(&n_lt, &[], 1.5).expect("strict lt eq"));
        assert!(eval_node_goes_left(&n_lt, &[], 1.499999).expect("strict lt less"));
        assert!(!eval_node_goes_left(&n_lt, &[], f64::NAN).expect("nan default_right"));

        // 3. Zero-as-missing (LightGBM MissingType::Zero)
        let n_zero = TreeNode::numerical_split_with_flags(0, -5.0, 1, 2, true, false, true, 0);
        assert!(eval_node_goes_left(&n_zero, &[], 0.0).expect("0.0 missing -> left"));
        assert!(eval_node_goes_left(&n_zero, &[], -0.0).expect("-0.0 missing -> left"));
        assert!(eval_node_goes_left(&n_zero, &[], 1e-36).expect("tiny missing -> left"));
        assert!(!eval_node_goes_left(&n_zero, &[], 1.0).expect("1.0 > -5.0 -> right"));
        assert!(eval_node_goes_left(&n_zero, &[], -6.0).expect("-6.0 <= -5.0 -> left"));

        // 4. Standard categorical left-bitset
        let cat_bits = [0b0101u64]; // categories 0 and 2 go left
        let n_cat_left = TreeNode::categorical_split(0, 0, 1, 1, 2, false, 0);
        assert!(eval_node_goes_left(&n_cat_left, &cat_bits, 0.0).expect("cat 0"));
        assert!(!eval_node_goes_left(&n_cat_left, &cat_bits, 1.0).expect("cat 1"));
        assert!(eval_node_goes_left(&n_cat_left, &cat_bits, 2.0).expect("cat 2"));
        assert!(!eval_node_goes_left(&n_cat_left, &cat_bits, 99.0).expect("cat oob default right"));
        assert!(!eval_node_goes_left(&n_cat_left, &cat_bits, -1.0).expect("cat neg default right"));
        assert!(!eval_node_goes_left(&n_cat_left, &cat_bits, f64::NAN).expect("cat nan"));
        assert!(matches!(
            eval_node_goes_left(&n_cat_left, &cat_bits, 1.5),
            Err(ArborError::InvalidData { .. })
        ));

        // 5. Extended categorical right-bitset (XGBoost kCategorical)
        let n_cat_right = TreeNode::categorical_split_right_bitset(0, 0, 1, 1, 2, false, 0);
        // categories 0 and 2 are in right-bitset -> go right (false)
        assert!(!eval_node_goes_left(&n_cat_right, &cat_bits, 0.0).expect("right cat 0"));
        assert!(eval_node_goes_left(&n_cat_right, &cat_bits, 1.0).expect("left cat 1"));
        assert!(!eval_node_goes_left(&n_cat_right, &cat_bits, 2.0).expect("right cat 2"));
        // OOB non-NaN integers route LEFT even when default_left == false!
        assert!(eval_node_goes_left(&n_cat_right, &cat_bits, 99.0).expect("oob -> left"));
        assert!(eval_node_goes_left(&n_cat_right, &cat_bits, -3.0).expect("neg -> left"));
        // NaN uses default_left (false)
        assert!(!eval_node_goes_left(&n_cat_right, &cat_bits, f64::NAN).expect("nan -> right"));
    }

    #[test]
    fn bottom_up_cover_conservation_fixes_rounded_internal_weights() {
        // Simulate LightGBM ASCII-rounded internal cover where parent sum_hess (10.0) != lc + rc (10.0003).
        let nodes = vec![
            TreeNode::numerical_split(0, 0.5, 1, 2, true, 0),
            TreeNode::leaf(2.0, 0, 1),
            TreeNode::leaf(8.0, 1, 1),
        ];
        let stats = vec![
            TreeNodeStat {
                sum_hess: 10.0, // drifted internal sum!
                base_value: 5.0,
                split_gain: 1.0,
                sample_count: 10,
                parent: LEAF_NODE_INDEX,
            },
            TreeNodeStat {
                sum_hess: 3.0001,
                base_value: 2.0,
                split_gain: 0.0,
                sample_count: 3,
                parent: 0,
            },
            TreeNodeStat {
                sum_hess: 7.0002,
                base_value: 8.0,
                split_gain: 0.0,
                sample_count: 7,
                parent: 0,
            },
        ];
        let tree = FlatTree::try_new(2, &nodes, Some(stats), Vec::new()).expect("valid tree");
        let compiled = compile_tree_from_stats(&tree, 0, CoverSource::Auto).expect("compile");
        assert!(
            ((compiled.r_left[0] + compiled.r_right[0]) - 1.0).abs() <= f64::EPSILON,
            "conserved ratios must sum to 1.0"
        );
        let expected = (3.0001 * 2.0 + 7.0002 * 8.0) / (3.0001 + 7.0002);
        assert!((compiled.expected_values[0] - expected).abs() < 1e-15);

        // Verify parity against TreeEnsemble::predict_row_f64.
        let ens = TreeEnsemble::try_new(2, vec![0.0], PostTransform::Identity, vec![tree])
            .expect("valid ensemble");
        assert_eq!(ens.predict_row_f64(&[0.2, 0.0]).expect("pred"), 2.0);
    }

    #[test]
    fn beta_weight_table_exact_symmetry_and_high_depth_no_overflow() {
        let table = BetaWeightTable::new(64);
        assert_eq!(table.row(1), &[1.0]);
        assert_eq!(table.row(2), &[0.5, 0.5]);
        assert!((table.row(3)[0] - 1.0 / 3.0).abs() < 1e-15);
        assert!((table.row(3)[1] - 1.0 / 6.0).abs() < 1e-15);
        assert!((table.row(3)[2] - 1.0 / 3.0).abs() < 1e-15);

        for m in 1..=64 {
            let row = table.row(m);
            assert_eq!(row.len(), m);
            for i in 0..m {
                assert!(row[i].is_finite() && row[i] > 0.0);
                assert_eq!(row[i].to_bits(), row[m - 1 - i].to_bits());
            }
        }
    }

    #[test]
    fn validate_block_no_inf_finds_lexicographically_earliest_cell() {
        let mut data = vec![1.0_f64; 100 * 4];
        data[70 * 4 + 3] = f64::INFINITY;
        data[12 * 4 + 2] = f64::NEG_INFINITY;
        data[12 * 4 + 3] = f64::INFINITY;
        let rm = RowMajorView::try_new(&data, 100, 4).expect("rm");
        let pool1 = ThreadPool::new(1).expect("p1");
        let pool4 = ThreadPool::new(4).expect("p4");

        let e1 = validate_block_no_inf(rm.into(), &pool1, "test").expect_err("must reject");
        let e4 = validate_block_no_inf(rm.into(), &pool4, "test").expect_err("must reject");
        assert_eq!(e1, e4);
        assert!(matches!(
            e1,
            ArborError::InvalidFloat {
                index: 50, // 12 * 4 + 2
                value,
                ..
            } if value == f64::NEG_INFINITY
        ));
    }
}
