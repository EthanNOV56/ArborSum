//! Exact 6-flag `TreeNode` routing parity, upfront `±inf` validation, zero-copy matrix
//! row readers, bottom-up cover conservation, and overflow-free Beta-Binomial Shapley weights.

use core::sync::atomic::{AtomicU64, Ordering};

use arborsum_core::{
    ArborError, ColMajorView, CsrView, FlatTree, FloatElement, Result, RowBlockView, RowMajorView,
    ThreadPool, TreeNode, canonicalize_f64,
};

use crate::config::CoverSource;

/// Minimum cell count before parallelizing upfront `±inf` validation across [`ThreadPool`].
#[cfg(not(miri))]
const PARALLEL_VALIDATE_CELLS: usize = 16_384;

/// Reduced parallel validation threshold under Miri.
#[cfg(miri)]
const PARALLEL_VALIDATE_CELLS: usize = 64;

/// Private extension of [`FloatElement`] adding native-width infinity checks.
pub(crate) trait ShapFloat: FloatElement {
    fn is_inf(self) -> bool;
}

impl ShapFloat for f32 {
    #[inline(always)]
    fn is_inf(self) -> bool {
        self.is_infinite()
    }
}

impl ShapFloat for f64 {
    #[inline(always)]
    fn is_inf(self) -> bool {
        self.is_infinite()
    }
}

/// Zero-copy per-row feature accessor monomorphized across dense and sparse matrix views.
pub(crate) trait RowHandle: Copy {
    fn feature_f64(self, feat: usize) -> f64;
}

impl<T: ShapFloat> RowHandle for &[T] {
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

/// Matrix abstraction providing `O(1)` zero-allocation [`RowHandle`]s.
pub(crate) trait MatrixRows: Sync {
    type Row<'r>: RowHandle
    where
        Self: 'r;

    fn n_rows(&self) -> usize;
    fn row(&self, r: usize) -> Self::Row<'_>;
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
}

/// Evaluates whether a validated (non-infinite) feature value `raw_val` routes to `node.left_child`
/// using all 6 `TreeNode` flags (`IS_LEAF`, `DEFAULT_LEFT`, `CATEGORICAL`, `STRICT_LT`,
/// `ZERO_AS_MISSING`, `CAT_RIGHT_BITSET`) bit-for-bit identically to `TreeEnsemble::predict_*`.
///
/// Returns `Err(ArborError::InvalidData)` iff `node.is_categorical()` and `raw_val` is a finite
/// non-integer float (`canonicalize_f64(raw_val).fract() != 0.0`).
#[inline(always)]
pub(crate) fn eval_node_goes_left_finite(
    node: &TreeNode,
    cat_bitsets: &[u64],
    raw_val: f64,
) -> Result<bool> {
    if !node.is_categorical() {
        if !node.has_extended_routing() {
            return Ok((raw_val <= node.threshold()) | (node.default_left() & raw_val.is_nan()));
        }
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

/// Validates a single row slice for length parity and absence of `±inf`.
#[inline]
pub(crate) fn validate_single_row_no_inf<T: ShapFloat>(
    row: &[T],
    n_features: usize,
    context: &'static str,
) -> Result<()> {
    if row.len() != n_features {
        return Err(ArborError::ShapeMismatch {
            context,
            expected: n_features,
            actual: row.len(),
        });
    }
    for (col, &raw) in row.iter().enumerate() {
        if raw.is_inf() {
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
fn validate_row_major_no_inf<T: ShapFloat>(
    view: RowMajorView<'_, T>,
    pool: &ThreadPool,
    context: &'static str,
) -> Result<()> {
    let n_rows = view.n_rows();
    let n_cols = view.n_cols();
    let data = view.data();

    let run_parallel =
        pool.num_threads() > 1 && n_rows.saturating_mul(n_cols) >= PARALLEL_VALIDATE_CELLS;

    if !run_parallel {
        for r in 0..n_rows {
            let row_slice = &data[r * n_cols..(r + 1) * n_cols];
            for (c, &raw) in row_slice.iter().enumerate() {
                if raw.is_inf() {
                    return Err(ArborError::InvalidFloat {
                        context,
                        index: r.saturating_mul(n_cols).saturating_add(c),
                        value: raw.to_f64(),
                    });
                }
            }
        }
        return Ok(());
    }

    let earliest = AtomicU64::new(u64::MAX);
    #[cfg(not(miri))]
    let min_grain = (PARALLEL_VALIDATE_CELLS / n_cols.max(1)).clamp(64, 4096);
    #[cfg(miri)]
    let min_grain = (PARALLEL_VALIDATE_CELLS / n_cols.max(1)).clamp(8, 32);

    pool.for_each_range(n_rows, min_grain, |row_range| {
        for r in row_range {
            if pack_row_col_key(r, 0) >= earliest.load(Ordering::Relaxed) {
                break;
            }
            let row_slice = &data[r * n_cols..(r + 1) * n_cols];
            for (c, &raw) in row_slice.iter().enumerate() {
                if raw.is_inf() {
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
fn validate_col_major_no_inf<T: ShapFloat>(
    view: ColMajorView<'_, T>,
    pool: &ThreadPool,
    context: &'static str,
) -> Result<()> {
    let n_rows = view.n_rows();
    let n_cols = view.n_cols();

    let run_parallel =
        pool.num_threads() > 1 && n_rows.saturating_mul(n_cols) >= PARALLEL_VALIDATE_CELLS;

    if !run_parallel {
        let mut best_row = n_rows;
        let mut best_col = 0usize;
        let mut best_val = 0.0_f64;
        for c in 0..n_cols {
            if best_row == 0 {
                break;
            }
            let col_slice = view.col_slice(c, 0..best_row)?;
            for (r, &raw) in col_slice.iter().enumerate() {
                if raw.is_inf() {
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
    }

    let earliest = AtomicU64::new(u64::MAX);
    #[cfg(not(miri))]
    let min_grain = (PARALLEL_VALIDATE_CELLS / n_cols.max(1)).clamp(64, 4096);
    #[cfg(miri)]
    let min_grain = (PARALLEL_VALIDATE_CELLS / n_cols.max(1)).clamp(8, 32);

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
                    if raw.is_inf() {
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

/// Validates all stored entries of a [`CsrView`] for `±inf`, returning the lexicographically
/// earliest `(row, col)` violation deterministically across `1..=N` threads with zero heap allocs.
fn validate_csr_no_inf<T: ShapFloat>(
    view: CsrView<'_, T>,
    pool: &ThreadPool,
    context: &'static str,
) -> Result<()> {
    let n_rows = view.n_rows();
    let n_cols = view.n_cols();
    let base = view.base_offset();
    let indptr = view.indptr();
    let indices = view.indices();
    let values = view.values();

    #[cfg(not(miri))]
    let run_parallel =
        pool.num_threads() > 1 && (values.len() >= PARALLEL_VALIDATE_CELLS || n_rows >= 4096);
    #[cfg(miri)]
    let run_parallel = pool.num_threads() > 1 && (values.len() >= 64 || n_rows >= 32);

    if !run_parallel {
        for r in 0..n_rows {
            let start = indptr[r] - base;
            let end = indptr[r + 1] - base;
            for (&col, &raw) in indices[start..end].iter().zip(&values[start..end]) {
                if raw.is_inf() {
                    return Err(ArborError::InvalidFloat {
                        context,
                        index: r.saturating_mul(n_cols).saturating_add(col as usize),
                        value: raw.to_f64(),
                    });
                }
            }
        }
        return Ok(());
    }

    let earliest = AtomicU64::new(u64::MAX);
    #[cfg(not(miri))]
    let min_grain = 256usize;
    #[cfg(miri)]
    let min_grain = 16usize;

    pool.for_each_range(n_rows, min_grain, |row_range| {
        for r in row_range {
            if pack_row_col_key(r, 0) >= earliest.load(Ordering::Relaxed) {
                break;
            }
            let start = indptr[r] - base;
            let end = indptr[r + 1] - base;
            for (&col, &raw) in indices[start..end].iter().zip(&values[start..end]) {
                if raw.is_inf() {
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

/// Validates any [`RowBlockView`] for absence of `±inf` with lexicographically earliest `(row, col)`
/// reporting and zero heap allocations.
pub(crate) fn validate_block_no_inf(
    view: RowBlockView<'_>,
    pool: &ThreadPool,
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

/// Compiled, cover-conserved decision tree representation optimized for Path-Dependent,
/// Gauss-Legendre Linear, Conditioned Interactions, and Interventional TreeSHAP.
///
/// Internal node split features are compacted into dense local indices `0..local_to_global.len()`
/// so per-worker feature-state arrays remain L1d-resident even on wide (`p = 10,000+`) datasets.
#[derive(Clone, Debug)]
pub(crate) struct CompiledShapTree {
    pub nodes: Vec<TreeNode>,
    pub cat_bitsets: Vec<u64>,
    /// Left child cover ratio `C[lc] / C[u]` (exact bottom-up conservation `r_left + r_right == 1`).
    /// Empty for interventional-only trees.
    pub r_left: Vec<f64>,
    /// Right child cover ratio `C[rc] / C[u]`. Empty for interventional-only trees.
    pub r_right: Vec<f64>,
    /// Dense local feature index `0..local_to_global.len()` per node (`0` for leaves).
    pub local_feat: Vec<u32>,
    /// Sorted unique global feature indices split upon by this tree.
    pub local_to_global: Vec<u32>,
    pub max_depth: usize,
    pub expected_value: f64,
}

/// Builds the dense local feature mapping `(local_feat, local_to_global)` for a tree.
fn build_local_feature_map(nodes: &[TreeNode]) -> (Vec<u32>, Vec<u32>) {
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

/// Propagates leaf covers bottom-up (`C[u] = C[lc] + C[rc]`) and derives exact conserved cover
/// ratios `r_left[u] + r_right[u] == 1.0` and tree expected value `sum_l (C[l] / C[0]) * v_l`.
///
/// For zero-cover internal subtrees (possible only under empirical background calibration when a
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

    let mut expected_value = 0.0_f64;
    for (idx, node) in nodes.iter().enumerate() {
        if node.is_leaf() && cover[idx] > 0.0 {
            expected_value += (cover[idx] / root_cover) * node.leaf_value();
        }
    }

    let (local_feat, local_to_global) = build_local_feature_map(nodes);

    Ok(CompiledShapTree {
        nodes: nodes.to_vec(),
        cat_bitsets: tree.cat_bitsets().to_vec(),
        r_left,
        r_right,
        local_feat,
        local_to_global,
        max_depth: tree.max_depth() as usize,
        expected_value,
    })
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

/// Compiles a [`FlatTree`] for exact Interventional TreeSHAP (requires no `TreeNodeStat`).
pub(crate) fn compile_tree_for_interventional(tree: &FlatTree) -> CompiledShapTree {
    let nodes = tree.nodes();
    let (local_feat, local_to_global) = build_local_feature_map(nodes);
    CompiledShapTree {
        nodes: nodes.to_vec(),
        cat_bitsets: tree.cat_bitsets().to_vec(),
        r_left: Vec::new(),
        r_right: Vec::new(),
        local_feat,
        local_to_global,
        max_depth: tree.max_depth() as usize,
        expected_value: 0.0,
    }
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
}

impl BetaWeightTable {
    /// Builds the exact symmetric table for all `1 <= m <= max_m` without factorial overflow.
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
        Self { max_m, weights }
    }

    /// Returns the weight row `W_m[0..m]` for `1 <= m <= self.max_m`.
    #[inline(always)]
    pub(crate) fn row(&self, m: usize) -> &[f64] {
        debug_assert!(m >= 1 && m <= self.max_m);
        let base = m * (m - 1) / 2;
        &self.weights[base..base + m]
    }
}

#[cfg(test)]
mod tests {
    use arborsum_core::{LEAF_NODE_INDEX, PostTransform, TreeEnsemble, TreeNodeStat};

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
        assert!((compiled.expected_value - expected).abs() < 1e-15);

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
