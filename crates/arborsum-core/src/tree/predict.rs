//! Exact single-row and zero-allocation cache-tiled parallel CPU tree inference.
//!
//! # Routing & Parity Guarantees
//! - **Numerical splits:** Finite values route left iff `fval <= threshold` in `f64`, matching
//!   [`NumericalBinMapper`](crate::binning::NumericalBinMapper) closed-right `(ub_{b-1}, ub_b]`
//!   bins identically across `-0.0`, `+0.0`, 1-ULP subnormals, and `±f64::MAX`. A threshold of
//!   `f64::INFINITY` routes all finite values left and `NaN` via `default_left`.
//! - **Missing values:** `NaN` unconditionally routes via [`TreeNode::default_left`] (never
//!   silently coerced to `0.0`).
//! - **Non-finite rejection:** `±inf` anywhere in a single row or batch matrix is rejected upfront
//!   with [`ArborError::InvalidFloat`] at the lexicographically earliest `(row, col)` regardless
//!   of thread count.
//! - **Bit-exact determinism (`0` ULP):** Every row accumulates
//!   `(((base_score + tree_0) + tree_1) + ... + tree_{T-1})` in strict sequential tree order,
//!   ensuring single-row, 1-thread batch, and N-thread batch inference are bit-for-bit identical.

#![deny(unsafe_code)]

use core::sync::atomic::{AtomicU64, AtomicUsize, Ordering};
use std::sync::Mutex;

use crate::binning::canonicalize_f64;
use crate::dataset::{ColMajorView, CsrView, FloatElement, RowBlockView, RowMajorView};
use crate::error::{ArborError, Result};
use crate::parallel::ThreadPool;
use crate::tree::ir::{FlatTree, NODE_FLAG_IS_LEAF, PostTransform, TreeEnsemble, TreeNode};

/// Row tile height for cache-tiled batch inference (`64` rows keep output accumulators and
/// active feature slices resident in L1d).
pub const INFER_ROW_TILE: usize = 64;

/// Tree tile width for cache-tiled batch inference (`32` trees keep traversed nodes hot in
/// L1d/L2 across all rows in the active row tile).
pub const INFER_TREE_TILE: usize = 32;

/// Stack-allocated parallel worker slot capacity (zero heap allocations up to this many active
/// threads).
#[cfg(not(miri))]
const MAX_STACK_WORKERS: usize = 256;

/// Reduced stack worker slot capacity under Miri to keep interpreter frames small while
/// remaining zero-allocation for up to 32 threads.
#[cfg(miri)]
const MAX_STACK_WORKERS: usize = 32;

/// Minimum cell count before parallelizing upfront `±inf` validation across [`ThreadPool`].
#[cfg(not(miri))]
const PARALLEL_VALIDATE_CELLS: usize = 16_384;

/// Reduced parallel validation threshold under Miri.
#[cfg(miri)]
const PARALLEL_VALIDATE_CELLS: usize = 64;

/// Minimum `(rows * trees)` work units before parallelizing batch traversal across [`ThreadPool`].
#[cfg(not(miri))]
const PARALLEL_EVAL_WORK: usize = 8_192;

/// Reduced parallel evaluation work threshold under Miri.
#[cfg(miri)]
const PARALLEL_EVAL_WORK: usize = 32;

/// Private extension of [`FloatElement`] adding native-width infinity checks so `f32` validation
/// scans auto-vectorize without widening.
trait InferFloat: FloatElement {
    fn is_inf(self) -> bool;
}

impl InferFloat for f32 {
    #[inline(always)]
    fn is_inf(self) -> bool {
        self.is_infinite()
    }
}

impl InferFloat for f64 {
    #[inline(always)]
    fn is_inf(self) -> bool {
        self.is_infinite()
    }
}

/// Zero-copy per-row feature reader monomorphized over dense row-major, dense column-major,
/// and CSR sparse views.
trait RowHandle: Copy {
    fn feature_f64(self, feat: usize) -> f64;
}

/// Matrix abstraction providing `O(1)` zero-allocation [`RowHandle`]s for tiled batch inference.
trait MatrixRows: Sync {
    type Row<'r>: RowHandle
    where
        Self: 'r;

    fn n_rows(&self) -> usize;
    fn row(&self, r: usize) -> Self::Row<'_>;
}

impl<T: InferFloat> RowHandle for &[T] {
    #[inline(always)]
    fn feature_f64(self, feat: usize) -> f64 {
        self[feat].to_f64()
    }
}

struct RowMajorSource<'a, T: InferFloat> {
    data: &'a [T],
    n_rows: usize,
    n_cols: usize,
}

impl<T: InferFloat> MatrixRows for RowMajorSource<'_, T> {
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

#[derive(Clone, Copy)]
struct ColMajorContigRow<'a, T: InferFloat> {
    data: &'a [T],
    stride: usize,
    row: usize,
}

impl<T: InferFloat> RowHandle for ColMajorContigRow<'_, T> {
    #[inline(always)]
    fn feature_f64(self, feat: usize) -> f64 {
        self.data[feat * self.stride + self.row].to_f64()
    }
}

struct ColMajorContigSource<'a, T: InferFloat> {
    data: &'a [T],
    n_rows: usize,
}

impl<T: InferFloat> MatrixRows for ColMajorContigSource<'_, T> {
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

#[derive(Clone, Copy)]
struct ColMajorStridedRow<'a, T: InferFloat> {
    view: ColMajorView<'a, T>,
    row: usize,
}

impl<T: InferFloat> RowHandle for ColMajorStridedRow<'_, T> {
    #[inline(always)]
    fn feature_f64(self, feat: usize) -> f64 {
        debug_assert!(self.row < self.view.n_rows() && feat < self.view.n_cols());
        self.view
            .get(self.row, feat)
            .map_or(0.0, FloatElement::to_f64)
    }
}

struct ColMajorStridedSource<'a, T: InferFloat> {
    view: ColMajorView<'a, T>,
}

impl<T: InferFloat> MatrixRows for ColMajorStridedSource<'_, T> {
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

#[derive(Clone, Copy)]
struct CsrRowHandle<'a, T: InferFloat> {
    cols: &'a [u32],
    vals: &'a [T],
}

impl<T: InferFloat> RowHandle for CsrRowHandle<'_, T> {
    #[inline(always)]
    fn feature_f64(self, feat: usize) -> f64 {
        let target = feat as u32;
        match self.cols.binary_search(&target) {
            Ok(pos) => self.vals[pos].to_f64(),
            Err(_) => 0.0,
        }
    }
}

struct CsrSource<'a, T: InferFloat> {
    n_rows: usize,
    base: usize,
    indptr: &'a [usize],
    indices: &'a [u32],
    values: &'a [T],
}

impl<T: InferFloat> MatrixRows for CsrSource<'_, T> {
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

/// Overflow- and underflow-free logistic sigmoid `1 / (1 + exp(-x))` in `[0.0, 1.0]`.
#[inline]
fn sigmoid_f64(raw_score: f64) -> f64 {
    if raw_score >= 0.0 {
        1.0 / (1.0 + (-raw_score).exp())
    } else {
        let e = raw_score.exp();
        e / (1.0 + e)
    }
}

/// Overflow-safe exponential inverse link `exp(clamp(raw_margin, -500.0, 500.0))` for log-link
/// GLM objectives (`Poisson`, `Tweedie`), guaranteeing strictly positive finite `f64` outputs.
#[inline]
pub fn exp_link_f64(raw_margin: f64) -> f64 {
    raw_margin.clamp(-500.0, 500.0).exp()
}

/// Overflow-free max-shifted row-wise softmax in place.
#[inline]
fn softmax_in_place(scores: &mut [f64]) {
    let mut max_val = f64::NEG_INFINITY;
    for &s in scores.iter() {
        if s > max_val {
            max_val = s;
        }
    }
    let mut sum = 0.0_f64;
    for s in scores.iter_mut() {
        let e = (*s - max_val).exp();
        *s = e;
        sum += e;
    }
    if sum > 0.0 && sum.is_finite() {
        for s in scores.iter_mut() {
            *s /= sum;
        }
    }
}

/// Applies a scalar (`num_outputs == 1`) post-transform in place across a contiguous slice.
#[inline]
fn apply_post_transform_scalar(post_transform: PostTransform, values: &mut [f64]) {
    match post_transform {
        PostTransform::Identity => {}
        PostTransform::Sigmoid => {
            for v in values.iter_mut() {
                *v = sigmoid_f64(*v);
            }
        }
        PostTransform::Exp => {
            for v in values.iter_mut() {
                *v = exp_link_f64(*v);
            }
        }
        PostTransform::Softmax => {
            debug_assert!(false, "PostTransform::Softmax requires num_outputs >= 3");
        }
    }
}

/// Applies `post_transform` in place to a single output vector of length `num_outputs`.
#[inline]
fn apply_post_transform_row(post_transform: PostTransform, row_out: &mut [f64]) {
    match post_transform {
        PostTransform::Identity => {}
        PostTransform::Sigmoid => {
            for v in row_out.iter_mut() {
                *v = sigmoid_f64(*v);
            }
        }
        PostTransform::Exp => {
            for v in row_out.iter_mut() {
                *v = exp_link_f64(*v);
            }
        }
        PostTransform::Softmax => softmax_in_place(row_out),
    }
}

/// Evaluates one numerical split branchlessly given a non-infinite `val` (`finite` or `NaN`).
///
/// IEEE-754 guarantees `(val <= threshold)` is `false` for `NaN`, and `val.is_nan()` is `false`
/// for all finite values. Because `FlatTree::try_new` rejects `NaN` and `-inf` thresholds (while
/// permitting `+inf` for `{all finite} vs {NaN}` splits), this expression is exact for every
/// finite `f64` (including `-0.0`, `+0.0`, subnormals, `±f64::MAX`) and unconditionally routes
/// `NaN` via `node.default_left()`.
#[inline(always)]
fn step_numerical_val(node: &TreeNode, val: f64) -> usize {
    let go_left = (val <= node.threshold_or_value) | (node.default_left() & val.is_nan());
    if go_left {
        node.left_child as usize
    } else {
        node.right_child_or_leaf_id as usize
    }
}

/// Evaluates one categorical bitset split given a non-infinite `raw_val`, returning `None`
/// iff `raw_val` is a finite non-integer float (`v.fract() != 0.0`).
#[inline]
fn step_categorical_val_fast(node: &TreeNode, cat_bitsets: &[u64], raw_val: f64) -> Option<usize> {
    let go_left = if raw_val.is_nan() {
        node.default_left()
    } else {
        let v = canonicalize_f64(raw_val);
        if v.fract() != 0.0 {
            return None;
        }
        if v < 0.0 || v > f64::from(u32::MAX) {
            node.default_left()
        } else {
            let code = v as u32;
            let word_idx = (code >> 6) as usize;
            if word_idx >= usize::from(node.cat_bitset_words) {
                node.default_left()
            } else {
                let word = cat_bitsets[(node.cat_bitset_offset as usize) + word_idx];
                ((word >> (code & 63)) & 1) != 0
            }
        }
    };
    Some(if go_left {
        node.left_child as usize
    } else {
        node.right_child_or_leaf_id as usize
    })
}

/// Finishes numerical traversal starting from an already-loaded `TreeNode`, returning the leaf node.
#[inline(always)]
fn finish_numerical_leaf<R: RowHandle>(nodes: &[TreeNode], mut node: TreeNode, row: R) -> TreeNode {
    loop {
        if node.is_leaf() {
            return node;
        }
        let next = step_numerical_val(&node, row.feature_f64(node.feature as usize));
        node = nodes[next];
    }
}

/// Traverses a pure-numerical tree for one validated row, returning the terminal leaf value.
#[inline]
fn eval_tree_numerical_1<R: RowHandle>(nodes: &[TreeNode], row: R) -> f64 {
    let mut idx = 0usize;
    loop {
        let node = nodes[idx];
        if node.is_leaf() {
            return node.threshold_or_value;
        }
        idx = step_numerical_val(&node, row.feature_f64(node.feature as usize));
    }
}

/// Traverses a pure-numerical tree for four validated rows simultaneously in lockstep to overlap
/// four independent cache-line pointer chains and branchless `cmov` evaluations in flight.
#[inline]
fn eval_tree_numerical_4<R: RowHandle>(
    nodes: &[TreeNode],
    row0: R,
    row1: R,
    row2: R,
    row3: R,
) -> (f64, f64, f64, f64) {
    let mut i0 = 0usize;
    let mut i1 = 0usize;
    let mut i2 = 0usize;
    let mut i3 = 0usize;

    loop {
        let n0 = nodes[i0];
        let n1 = nodes[i1];
        let n2 = nodes[i2];
        let n3 = nodes[i3];
        if ((n0.flags | n1.flags | n2.flags | n3.flags) & NODE_FLAG_IS_LEAF) != 0 {
            let v0 = finish_numerical_leaf(nodes, n0, row0).threshold_or_value;
            let v1 = finish_numerical_leaf(nodes, n1, row1).threshold_or_value;
            let v2 = finish_numerical_leaf(nodes, n2, row2).threshold_or_value;
            let v3 = finish_numerical_leaf(nodes, n3, row3).threshold_or_value;
            return (v0, v1, v2, v3);
        }
        i0 = step_numerical_val(&n0, row0.feature_f64(n0.feature as usize));
        i1 = step_numerical_val(&n1, row1.feature_f64(n1.feature as usize));
        i2 = step_numerical_val(&n2, row2.feature_f64(n2.feature as usize));
        i3 = step_numerical_val(&n3, row3.feature_f64(n3.feature as usize));
    }
}

/// Traverses a general (numerical + optional categorical) tree for one validated row, returning
/// `Ok(leaf_node)` or `Err((feature, offending_value))` if a categorical split sees a fractional float.
#[inline]
fn eval_tree_general_leaf<R: RowHandle>(
    tree: &FlatTree,
    row: R,
) -> core::result::Result<TreeNode, (u32, f64)> {
    let nodes = tree.nodes();
    if !tree.has_categorical_splits() {
        return Ok(finish_numerical_leaf(nodes, nodes[0], row));
    }
    let cat_bitsets = tree.cat_bitsets();
    let mut idx = 0usize;
    loop {
        let node = nodes[idx];
        if node.is_leaf() {
            return Ok(node);
        }
        let val = row.feature_f64(node.feature as usize);
        if node.is_categorical() {
            match step_categorical_val_fast(&node, cat_bitsets, val) {
                Some(next) => idx = next,
                None => return Err((node.feature, canonicalize_f64(val))),
            }
        } else {
            idx = step_numerical_val(&node, val);
        }
    }
}

/// Validates a single feature row for length parity and absence of `±inf`.
#[inline]
fn validate_single_row<T: InferFloat>(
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
fn validate_row_major_no_inf<T: InferFloat>(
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
fn validate_col_major_no_inf<T: InferFloat>(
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

/// Validates all explicitly stored entries of a [`CsrView`] for `±inf`, returning the
/// lexicographically earliest `(row, col)` violation deterministically across `1..=N` threads
/// with zero heap allocations.
fn validate_csr_no_inf<T: InferFloat>(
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

type OutChunkSlot<'a> = Mutex<Option<(usize, &'a mut [f64])>>;

/// Dispatches `f(row_start, out_chunk)` in parallel across disjoint row-aligned mutable slices
/// of `out` (`out.len() == n_rows * stride`) with zero `unsafe` and zero heap allocations up to
/// `MAX_STACK_WORKERS` active threads.
fn parallel_for_each_row_out<F>(
    pool: &ThreadPool,
    n_rows: usize,
    stride: usize,
    min_grain: usize,
    out: &mut [f64],
    f: F,
) where
    F: Fn(usize, &mut [f64]) + Sync,
{
    debug_assert_eq!(out.len(), n_rows * stride);
    if n_rows == 0 {
        return;
    }
    let grain = min_grain.max(1);
    let max_parts = n_rows.div_ceil(grain);
    let active_threads = pool.num_threads().min(max_parts);
    if active_threads <= 1 {
        f(0, out);
        return;
    }

    let base_rows = n_rows / active_threads;
    let rem_rows = n_rows % active_threads;

    if active_threads <= MAX_STACK_WORKERS {
        let mut slots: [OutChunkSlot<'_>; MAX_STACK_WORKERS] =
            [const { Mutex::new(None) }; MAX_STACK_WORKERS];
        let mut rest = out;
        let mut row_offset = 0usize;
        for (tid, slot) in slots.iter_mut().take(active_threads).enumerate() {
            let chunk_rows = base_rows + usize::from(tid < rem_rows);
            let (head, tail) = rest.split_at_mut(chunk_rows * stride);
            *slot.get_mut().unwrap_or_else(|e| e.into_inner()) = Some((row_offset, head));
            row_offset += chunk_rows;
            rest = tail;
        }
        pool.broadcast(|tid, _| {
            if tid < active_threads {
                let taken = slots[tid].lock().unwrap_or_else(|e| e.into_inner()).take();
                if let Some((start_row, chunk)) = taken {
                    f(start_row, chunk);
                }
            }
        });
    } else {
        let mut slots: Vec<OutChunkSlot<'_>> = Vec::with_capacity(active_threads);
        let mut rest = out;
        let mut row_offset = 0usize;
        for tid in 0..active_threads {
            let chunk_rows = base_rows + usize::from(tid < rem_rows);
            let (head, tail) = rest.split_at_mut(chunk_rows * stride);
            slots.push(Mutex::new(Some((row_offset, head))));
            row_offset += chunk_rows;
            rest = tail;
        }
        pool.broadcast(|tid, _| {
            if let Some(slot) = slots.get(tid) {
                let taken = slot.lock().unwrap_or_else(|e| e.into_inner()).take();
                if let Some((start_row, chunk)) = taken {
                    f(start_row, chunk);
                }
            }
        });
    }
}

/// Evaluates one `<= INFER_ROW_TILE` row tile for a scalar (`num_outputs == 1`), pure-numerical
/// ensemble using 32-tree tiles and 4x row-unrolled lockstep traversal.
#[allow(clippy::too_many_arguments)]
fn eval_tile_scalar_numerical<M: MatrixRows>(
    trees: &[FlatTree],
    base_score: f64,
    post_transform: PostTransform,
    raw_margin: bool,
    matrix: &M,
    row_start: usize,
    tile_out: &mut [f64],
) {
    tile_out.fill(base_score);
    let tile_rows = tile_out.len();
    let full_quads = tile_rows / 4;

    for tree_tile in trees.chunks(INFER_TREE_TILE) {
        for q in 0..full_quads {
            let lr = q * 4;
            let gr = row_start + lr;
            let row0 = matrix.row(gr);
            let row1 = matrix.row(gr + 1);
            let row2 = matrix.row(gr + 2);
            let row3 = matrix.row(gr + 3);

            let mut a0 = tile_out[lr];
            let mut a1 = tile_out[lr + 1];
            let mut a2 = tile_out[lr + 2];
            let mut a3 = tile_out[lr + 3];

            for tree in tree_tile {
                let (v0, v1, v2, v3) = eval_tree_numerical_4(tree.nodes(), row0, row1, row2, row3);
                a0 += v0;
                a1 += v1;
                a2 += v2;
                a3 += v3;
            }

            tile_out[lr] = a0;
            tile_out[lr + 1] = a1;
            tile_out[lr + 2] = a2;
            tile_out[lr + 3] = a3;
        }

        let tail_start = full_quads * 4;
        for (off, out_slot) in tile_out[tail_start..].iter_mut().enumerate() {
            let row = matrix.row(row_start + tail_start + off);
            let mut acc = *out_slot;
            for tree in tree_tile {
                acc += eval_tree_numerical_1(tree.nodes(), row);
            }
            *out_slot = acc;
        }
    }

    if !raw_margin {
        apply_post_transform_scalar(post_transform, tile_out);
    }
}

/// Evaluates one `<= INFER_ROW_TILE` row tile for a multi-output (`num_outputs > 1`),
/// pure-numerical ensemble using 32-tree tiles and 4x row-unrolled lockstep traversal.
#[allow(clippy::too_many_arguments)]
fn eval_tile_multi_numerical<M: MatrixRows>(
    trees: &[FlatTree],
    base_scores: &[f64],
    post_transform: PostTransform,
    raw_margin: bool,
    matrix: &M,
    row_start: usize,
    tile_out: &mut [f64],
) {
    let num_outputs = base_scores.len();
    let tile_rows = tile_out.len() / num_outputs;
    for row_slice in tile_out.chunks_exact_mut(num_outputs) {
        row_slice.copy_from_slice(base_scores);
    }
    let full_quads = tile_rows / 4;

    for (tile_idx, tree_tile) in trees.chunks(INFER_TREE_TILE).enumerate() {
        let tree_base = tile_idx * INFER_TREE_TILE;
        for q in 0..full_quads {
            let lr = q * 4;
            let gr = row_start + lr;
            let row0 = matrix.row(gr);
            let row1 = matrix.row(gr + 1);
            let row2 = matrix.row(gr + 2);
            let row3 = matrix.row(gr + 3);

            let o0 = lr * num_outputs;
            let o1 = (lr + 1) * num_outputs;
            let o2 = (lr + 2) * num_outputs;
            let o3 = (lr + 3) * num_outputs;

            for (local_t, tree) in tree_tile.iter().enumerate() {
                let out_idx = (tree_base + local_t) % num_outputs;
                let (v0, v1, v2, v3) = eval_tree_numerical_4(tree.nodes(), row0, row1, row2, row3);
                tile_out[o0 + out_idx] += v0;
                tile_out[o1 + out_idx] += v1;
                tile_out[o2 + out_idx] += v2;
                tile_out[o3 + out_idx] += v3;
            }
        }

        for lr in (full_quads * 4)..tile_rows {
            let row = matrix.row(row_start + lr);
            let base_off = lr * num_outputs;
            for (local_t, tree) in tree_tile.iter().enumerate() {
                let out_idx = (tree_base + local_t) % num_outputs;
                tile_out[base_off + out_idx] += eval_tree_numerical_1(tree.nodes(), row);
            }
        }
    }

    if !raw_margin {
        for row_slice in tile_out.chunks_exact_mut(num_outputs) {
            apply_post_transform_row(post_transform, row_slice);
        }
    }
}

/// Evaluates a row chunk for an ensemble containing at least one categorical split, recording
/// the earliest failing global row index in `earliest_err_row` without allocating.
#[allow(clippy::too_many_arguments)]
fn eval_chunk_categorical<M: MatrixRows>(
    trees: &[FlatTree],
    base_scores: &[f64],
    post_transform: PostTransform,
    raw_margin: bool,
    matrix: &M,
    chunk_row_start: usize,
    chunk_out: &mut [f64],
    earliest_err_row: &AtomicUsize,
) {
    let num_outputs = base_scores.len();
    for (local_r, row_out) in chunk_out.chunks_exact_mut(num_outputs).enumerate() {
        let gr = chunk_row_start + local_r;
        if gr >= earliest_err_row.load(Ordering::Relaxed) {
            break;
        }
        row_out.copy_from_slice(base_scores);
        let row = matrix.row(gr);
        let mut failed = false;
        for (tree_idx, tree) in trees.iter().enumerate() {
            match eval_tree_general_leaf(tree, row) {
                Ok(leaf) => {
                    row_out[tree_idx % num_outputs] += leaf.threshold_or_value;
                }
                Err(_) => {
                    earliest_err_row.fetch_min(gr, Ordering::Relaxed);
                    failed = true;
                    break;
                }
            }
        }
        if !failed && !raw_margin {
            apply_post_transform_row(post_transform, row_out);
        }
    }
}

impl FlatTree {
    /// Predicts the leaf value for a single `f32` feature row.
    ///
    /// Rejects row length mismatches with [`ArborError::ShapeMismatch`], `±inf` anywhere in
    /// `row` with [`ArborError::InvalidFloat`], and non-integer finite values reaching a
    /// categorical split with [`ArborError::InvalidData`].
    pub fn predict_row_f32(&self, row: &[f32]) -> Result<f64> {
        const CTX: &str = "FlatTree::predict_row_f32";
        validate_single_row(row, self.n_features(), CTX)?;
        let leaf =
            eval_tree_general_leaf(self, row).map_err(|(feat, val)| ArborError::InvalidData {
                context: CTX,
                reason: format!("categorical feature {feat} requires an integer value, got {val}"),
            })?;
        Ok(leaf.leaf_value())
    }

    /// Predicts the leaf value for a single `f64` feature row.
    ///
    /// Rejects row length mismatches with [`ArborError::ShapeMismatch`], `±inf` anywhere in
    /// `row` with [`ArborError::InvalidFloat`], and non-integer finite values reaching a
    /// categorical split with [`ArborError::InvalidData`].
    pub fn predict_row_f64(&self, row: &[f64]) -> Result<f64> {
        const CTX: &str = "FlatTree::predict_row_f64";
        validate_single_row(row, self.n_features(), CTX)?;
        let leaf =
            eval_tree_general_leaf(self, row).map_err(|(feat, val)| ArborError::InvalidData {
                context: CTX,
                reason: format!("categorical feature {feat} requires an integer value, got {val}"),
            })?;
        Ok(leaf.leaf_value())
    }

    /// Returns the dense leaf identifier (`0..self.num_leaves()`) reached by a single `f32` row.
    pub fn predict_leaf_f32(&self, row: &[f32]) -> Result<u32> {
        const CTX: &str = "FlatTree::predict_leaf_f32";
        validate_single_row(row, self.n_features(), CTX)?;
        let leaf =
            eval_tree_general_leaf(self, row).map_err(|(feat, val)| ArborError::InvalidData {
                context: CTX,
                reason: format!("categorical feature {feat} requires an integer value, got {val}"),
            })?;
        Ok(leaf.leaf_id())
    }

    /// Returns the dense leaf identifier (`0..self.num_leaves()`) reached by a single `f64` row.
    pub fn predict_leaf_f64(&self, row: &[f64]) -> Result<u32> {
        const CTX: &str = "FlatTree::predict_leaf_f64";
        validate_single_row(row, self.n_features(), CTX)?;
        let leaf =
            eval_tree_general_leaf(self, row).map_err(|(feat, val)| ArborError::InvalidData {
                context: CTX,
                reason: format!("categorical feature {feat} requires an integer value, got {val}"),
            })?;
        Ok(leaf.leaf_id())
    }
}

impl TreeEnsemble {
    #[inline]
    fn eval_single_row_raw_scalar<T: InferFloat>(
        &self,
        row: &[T],
        context: &'static str,
    ) -> Result<f64> {
        if self.num_outputs() != 1 {
            return Err(ArborError::ShapeMismatch {
                context,
                expected: 1,
                actual: self.num_outputs(),
            });
        }
        validate_single_row(row, self.n_features(), context)?;
        let mut acc = self.base_scores()[0];
        if !self.has_categorical_splits() {
            for tree in self.trees() {
                acc += eval_tree_numerical_1(tree.nodes(), row);
            }
        } else {
            for tree in self.trees() {
                let leaf = eval_tree_general_leaf(tree, row).map_err(|(feat, val)| {
                    ArborError::InvalidData {
                        context,
                        reason: format!(
                            "categorical feature {feat} requires an integer value, got {val}"
                        ),
                    }
                })?;
                acc += leaf.leaf_value();
            }
        }
        Ok(acc)
    }

    #[inline]
    fn eval_single_row_into<T: InferFloat>(
        &self,
        row: &[T],
        raw_margin: bool,
        out: &mut [f64],
        context: &'static str,
    ) -> Result<()> {
        let num_outputs = self.num_outputs();
        if out.len() != num_outputs {
            return Err(ArborError::ShapeMismatch {
                context,
                expected: num_outputs,
                actual: out.len(),
            });
        }
        validate_single_row(row, self.n_features(), context)?;
        out.copy_from_slice(self.base_scores());
        if !self.has_categorical_splits() {
            for (tree_idx, tree) in self.trees().iter().enumerate() {
                out[tree_idx % num_outputs] += eval_tree_numerical_1(tree.nodes(), row);
            }
        } else {
            for (tree_idx, tree) in self.trees().iter().enumerate() {
                let leaf = eval_tree_general_leaf(tree, row).map_err(|(feat, val)| {
                    ArborError::InvalidData {
                        context,
                        reason: format!(
                            "categorical feature {feat} requires an integer value, got {val}"
                        ),
                    }
                })?;
                out[tree_idx % num_outputs] += leaf.leaf_value();
            }
        }
        if !raw_margin {
            apply_post_transform_row(self.post_transform(), out);
        }
        Ok(())
    }

    /// Predicts the raw additive margin for a single `f32` row on a single-output ensemble.
    pub fn predict_row_raw_f32(&self, row: &[f32]) -> Result<f64> {
        self.eval_single_row_raw_scalar(row, "TreeEnsemble::predict_row_raw_f32")
    }

    /// Predicts the raw additive margin for a single `f64` row on a single-output ensemble.
    pub fn predict_row_raw_f64(&self, row: &[f64]) -> Result<f64> {
        self.eval_single_row_raw_scalar(row, "TreeEnsemble::predict_row_raw_f64")
    }

    /// Predicts the post-transformed output for a single `f32` row on a single-output ensemble.
    pub fn predict_row_f32(&self, row: &[f32]) -> Result<f64> {
        let raw = self.eval_single_row_raw_scalar(row, "TreeEnsemble::predict_row_f32")?;
        Ok(match self.post_transform() {
            PostTransform::Identity => raw,
            PostTransform::Sigmoid => sigmoid_f64(raw),
            PostTransform::Exp => exp_link_f64(raw),
            PostTransform::Softmax => raw,
        })
    }

    /// Predicts the post-transformed output for a single `f64` row on a single-output ensemble.
    pub fn predict_row_f64(&self, row: &[f64]) -> Result<f64> {
        let raw = self.eval_single_row_raw_scalar(row, "TreeEnsemble::predict_row_f64")?;
        Ok(match self.post_transform() {
            PostTransform::Identity => raw,
            PostTransform::Sigmoid => sigmoid_f64(raw),
            PostTransform::Exp => exp_link_f64(raw),
            PostTransform::Softmax => raw,
        })
    }

    /// Predicts raw additive margins for a single `f32` row into `out` (`len == num_outputs()`).
    pub fn predict_row_raw_f32_into(&self, row: &[f32], out: &mut [f64]) -> Result<()> {
        self.eval_single_row_into(row, true, out, "TreeEnsemble::predict_row_raw_f32_into")
    }

    /// Predicts raw additive margins for a single `f64` row into `out` (`len == num_outputs()`).
    pub fn predict_row_raw_f64_into(&self, row: &[f64], out: &mut [f64]) -> Result<()> {
        self.eval_single_row_into(row, true, out, "TreeEnsemble::predict_row_raw_f64_into")
    }

    /// Predicts post-transformed outputs for a single `f32` row into `out` (`len == num_outputs()`).
    pub fn predict_row_f32_into(&self, row: &[f32], out: &mut [f64]) -> Result<()> {
        self.eval_single_row_into(row, false, out, "TreeEnsemble::predict_row_f32_into")
    }

    /// Predicts post-transformed outputs for a single `f64` row into `out` (`len == num_outputs()`).
    pub fn predict_row_f64_into(&self, row: &[f64], out: &mut [f64]) -> Result<()> {
        self.eval_single_row_into(row, false, out, "TreeEnsemble::predict_row_f64_into")
    }

    fn validate_batch_shapes(
        &self,
        n_rows: usize,
        n_cols: usize,
        out_len: usize,
        context: &'static str,
    ) -> Result<()> {
        if n_cols != self.n_features() {
            return Err(ArborError::ShapeMismatch {
                context,
                expected: self.n_features(),
                actual: n_cols,
            });
        }
        let expected_out =
            n_rows
                .checked_mul(self.num_outputs())
                .ok_or_else(|| ArborError::InvalidData {
                    context,
                    reason: format!(
                        "n_rows ({n_rows}) * num_outputs ({}) overflows usize",
                        self.num_outputs()
                    ),
                })?;
        if out_len != expected_out {
            return Err(ArborError::ShapeMismatch {
                context,
                expected: expected_out,
                actual: out_len,
            });
        }
        Ok(())
    }

    fn eval_validated_matrix_into<M: MatrixRows>(
        &self,
        matrix: &M,
        raw_margin: bool,
        out: &mut [f64],
        pool: &ThreadPool,
        context: &'static str,
    ) -> Result<()> {
        let n_rows = matrix.n_rows();
        let num_outputs = self.num_outputs();
        let trees = self.trees();
        let base_scores = self.base_scores();
        let post_transform = self.post_transform();

        let n_trees = trees.len().max(1);
        #[cfg(not(miri))]
        let min_grain = if n_rows.saturating_mul(n_trees) < PARALLEL_EVAL_WORK {
            n_rows
        } else {
            (PARALLEL_EVAL_WORK / n_trees).clamp(INFER_ROW_TILE, 256)
        };
        #[cfg(miri)]
        let min_grain = if n_rows.saturating_mul(n_trees) < PARALLEL_EVAL_WORK {
            n_rows
        } else {
            16
        };

        if !self.has_categorical_splits() {
            if num_outputs == 1 {
                let base_score = base_scores[0];
                parallel_for_each_row_out(pool, n_rows, 1, min_grain, out, |chunk_start, chunk| {
                    let mut tile_off = 0usize;
                    while tile_off < chunk.len() {
                        let tile_len = (chunk.len() - tile_off).min(INFER_ROW_TILE);
                        let tile_out = &mut chunk[tile_off..tile_off + tile_len];
                        eval_tile_scalar_numerical(
                            trees,
                            base_score,
                            post_transform,
                            raw_margin,
                            matrix,
                            chunk_start + tile_off,
                            tile_out,
                        );
                        tile_off += tile_len;
                    }
                });
            } else {
                parallel_for_each_row_out(
                    pool,
                    n_rows,
                    num_outputs,
                    min_grain,
                    out,
                    |chunk_start, chunk| {
                        let chunk_rows = chunk.len() / num_outputs;
                        let mut tile_off = 0usize;
                        while tile_off < chunk_rows {
                            let tile_len = (chunk_rows - tile_off).min(INFER_ROW_TILE);
                            let tile_out = &mut chunk
                                [tile_off * num_outputs..(tile_off + tile_len) * num_outputs];
                            eval_tile_multi_numerical(
                                trees,
                                base_scores,
                                post_transform,
                                raw_margin,
                                matrix,
                                chunk_start + tile_off,
                                tile_out,
                            );
                            tile_off += tile_len;
                        }
                    },
                );
            }
            return Ok(());
        }

        let earliest_err_row = AtomicUsize::new(usize::MAX);
        parallel_for_each_row_out(
            pool,
            n_rows,
            num_outputs,
            min_grain,
            out,
            |chunk_start, chunk| {
                eval_chunk_categorical(
                    trees,
                    base_scores,
                    post_transform,
                    raw_margin,
                    matrix,
                    chunk_start,
                    chunk,
                    &earliest_err_row,
                );
            },
        );

        let failed_row = earliest_err_row.load(Ordering::Relaxed);
        if failed_row != usize::MAX {
            let row = matrix.row(failed_row);
            for tree in trees {
                if let Err((feat, val)) = eval_tree_general_leaf(tree, row) {
                    return Err(ArborError::InvalidData {
                        context,
                        reason: format!(
                            "categorical feature {feat} at row {failed_row} requires an integer value, got {val}"
                        ),
                    });
                }
            }
        }
        Ok(())
    }

    fn predict_row_major_generic_into<T: InferFloat>(
        &self,
        view: RowMajorView<'_, T>,
        raw_margin: bool,
        out: &mut [f64],
        pool: &ThreadPool,
        context: &'static str,
    ) -> Result<()> {
        self.validate_batch_shapes(view.n_rows(), view.n_cols(), out.len(), context)?;
        validate_row_major_no_inf(view, pool, context)?;
        let src = RowMajorSource {
            data: view.data(),
            n_rows: view.n_rows(),
            n_cols: view.n_cols(),
        };
        self.eval_validated_matrix_into(&src, raw_margin, out, pool, context)
    }

    fn predict_col_major_generic_into<T: InferFloat>(
        &self,
        view: ColMajorView<'_, T>,
        raw_margin: bool,
        out: &mut [f64],
        pool: &ThreadPool,
        context: &'static str,
    ) -> Result<()> {
        self.validate_batch_shapes(view.n_rows(), view.n_cols(), out.len(), context)?;
        validate_col_major_no_inf(view, pool, context)?;
        if let Some(data) = view.contiguous_data() {
            let src = ColMajorContigSource {
                data,
                n_rows: view.n_rows(),
            };
            self.eval_validated_matrix_into(&src, raw_margin, out, pool, context)
        } else {
            let src = ColMajorStridedSource { view };
            self.eval_validated_matrix_into(&src, raw_margin, out, pool, context)
        }
    }

    fn predict_csr_generic_into<T: InferFloat>(
        &self,
        view: CsrView<'_, T>,
        raw_margin: bool,
        out: &mut [f64],
        pool: &ThreadPool,
        context: &'static str,
    ) -> Result<()> {
        self.validate_batch_shapes(view.n_rows(), view.n_cols(), out.len(), context)?;
        validate_csr_no_inf(view, pool, context)?;
        let src = CsrSource {
            n_rows: view.n_rows(),
            base: view.base_offset(),
            indptr: view.indptr(),
            indices: view.indices(),
            values: view.values(),
        };
        self.eval_validated_matrix_into(&src, raw_margin, out, pool, context)
    }

    /// Zero-allocation, cache-tiled parallel batch inference over a [`RowMajorView`] of `f32`.
    ///
    /// Writes `view.n_rows() * self.num_outputs()` predictions in row-major order into `out`.
    /// On `±inf`, returns [`ArborError::InvalidFloat`] with `index = row * n_cols + col` for the
    /// lexicographically earliest `(row, col)` across all thread counts.
    pub fn predict_row_major_f32_into(
        &self,
        view: RowMajorView<'_, f32>,
        raw_margin: bool,
        out: &mut [f64],
        pool: &ThreadPool,
    ) -> Result<()> {
        self.predict_row_major_generic_into(
            view,
            raw_margin,
            out,
            pool,
            "TreeEnsemble::predict_row_major_f32_into",
        )
    }

    /// Zero-allocation, cache-tiled parallel batch inference over a [`RowMajorView`] of `f64`.
    ///
    /// Writes `view.n_rows() * self.num_outputs()` predictions in row-major order into `out`.
    /// On `±inf`, returns [`ArborError::InvalidFloat`] with `index = row * n_cols + col` for the
    /// lexicographically earliest `(row, col)` across all thread counts.
    pub fn predict_row_major_f64_into(
        &self,
        view: RowMajorView<'_, f64>,
        raw_margin: bool,
        out: &mut [f64],
        pool: &ThreadPool,
    ) -> Result<()> {
        self.predict_row_major_generic_into(
            view,
            raw_margin,
            out,
            pool,
            "TreeEnsemble::predict_row_major_f64_into",
        )
    }

    /// Zero-allocation, cache-tiled parallel batch inference over any [`RowBlockView`]
    /// (`RowMajor`, `ColMajor`, or `Csr`; `f32` or `f64`).
    ///
    /// Writes `view.n_rows() * self.num_outputs()` predictions in row-major order into `out`
    /// with bit-for-bit (`0` ULP) parity against single-row inference across all layouts and
    /// thread counts.
    pub fn predict_block_into(
        &self,
        view: RowBlockView<'_>,
        raw_margin: bool,
        out: &mut [f64],
        pool: &ThreadPool,
    ) -> Result<()> {
        const CTX: &str = "TreeEnsemble::predict_block_into";
        match view {
            RowBlockView::RowMajorF32(v) => {
                self.predict_row_major_generic_into(v, raw_margin, out, pool, CTX)
            }
            RowBlockView::RowMajorF64(v) => {
                self.predict_row_major_generic_into(v, raw_margin, out, pool, CTX)
            }
            RowBlockView::ColMajorF32(v) => {
                self.predict_col_major_generic_into(v, raw_margin, out, pool, CTX)
            }
            RowBlockView::ColMajorF64(v) => {
                self.predict_col_major_generic_into(v, raw_margin, out, pool, CTX)
            }
            RowBlockView::CsrF32(v) => self.predict_csr_generic_into(v, raw_margin, out, pool, CTX),
            RowBlockView::CsrF64(v) => self.predict_csr_generic_into(v, raw_margin, out, pool, CTX),
        }
    }

    /// Convenience allocating wrapper around [`Self::predict_block_into`].
    pub fn predict_block(
        &self,
        view: RowBlockView<'_>,
        raw_margin: bool,
        pool: &ThreadPool,
    ) -> Result<Vec<f64>> {
        const CTX: &str = "TreeEnsemble::predict_block";
        if view.n_cols() != self.n_features() {
            return Err(ArborError::ShapeMismatch {
                context: CTX,
                expected: self.n_features(),
                actual: view.n_cols(),
            });
        }
        let expected_out = view
            .n_rows()
            .checked_mul(self.num_outputs())
            .ok_or_else(|| ArborError::InvalidData {
                context: CTX,
                reason: format!(
                    "n_rows ({}) * num_outputs ({}) overflows usize",
                    view.n_rows(),
                    self.num_outputs()
                ),
            })?;
        let mut out = vec![0.0_f64; expected_out];
        self.predict_block_into(view, raw_margin, &mut out, pool)?;
        Ok(out)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::binning::{BinLookup, BinMapper};
    use crate::config::BinningConfig;
    use crate::rng::Xoshiro256PlusPlus;
    use crate::types::FeatureKind;

    /// Converts a row-major dense buffer to unstrided column-major storage.
    fn dense_to_col_major<T: Copy>(row_major: &[T], n_rows: usize, n_cols: usize) -> Vec<T> {
        let mut out = Vec::with_capacity(n_rows * n_cols);
        for c in 0..n_cols {
            for r in 0..n_rows {
                out.push(row_major[r * n_cols + c]);
            }
        }
        out
    }

    /// Converts a row-major dense buffer to CSR, omitting exact `0.0` (`+0.0` and `-0.0`).
    fn dense_to_csr<T: InferFloat>(
        row_major: &[T],
        n_rows: usize,
        n_cols: usize,
    ) -> (Vec<usize>, Vec<u32>, Vec<T>) {
        let mut indptr = Vec::with_capacity(n_rows + 1);
        let mut indices = Vec::new();
        let mut values = Vec::new();
        indptr.push(0);
        for r in 0..n_rows {
            for c in 0..n_cols {
                let raw = row_major[r * n_cols + c];
                let v = raw.to_f64();
                // Keep NaN, ±inf, and any non-zero finite value; omit exact ±0.0.
                if v.is_nan() || v != 0.0 {
                    indices.push(c as u32);
                    values.push(raw);
                }
            }
            indptr.push(indices.len());
        }
        (indptr, indices, values)
    }

    /// Generates a deterministic random valid topological numerical [`FlatTree`] with varied
    /// depth, thresholds (including occasional `+inf`), and mixed `default_left`.
    fn build_random_numerical_tree(
        rng: &mut Xoshiro256PlusPlus,
        n_features: usize,
        target_leaves: usize,
    ) -> FlatTree {
        if target_leaves <= 1 {
            let val = (rng.next_f64() - 0.5) * 0.4;
            return FlatTree::try_stump(n_features, val, None).unwrap();
        }

        // Grow a small binary tree using an explicit node vector in BFS-topological order.
        struct TempNode {
            is_leaf: bool,
            feature: u32,
            threshold: f64,
            default_left: bool,
            left: usize,
            right: usize,
            leaf_value: f64,
            depth: u32,
        }

        let mut temp = vec![TempNode {
            is_leaf: true,
            feature: 0,
            threshold: 0.0,
            default_left: true,
            left: 0,
            right: 0,
            leaf_value: (rng.next_f64() - 0.5) * 0.2,
            depth: 0,
        }];
        let mut leaves = vec![0usize];

        while leaves.len() < target_leaves {
            let pick_pos = (rng.next_u64() as usize) % leaves.len();
            let node_idx = leaves.swap_remove(pick_pos);
            let left_idx = temp.len();
            let right_idx = left_idx + 1;
            let parent_depth = temp[node_idx].depth;

            let feat = ((rng.next_u64() as usize) % n_features) as u32;
            let default_left = (rng.next_u64() & 1) == 0;
            // Occasionally plant a +inf threshold to exercise finite-vs-NaN splits.
            let threshold = if rng.next_u64().is_multiple_of(17) {
                f64::INFINITY
            } else {
                (rng.next_f64() - 0.5) * 4.0
            };

            temp[node_idx].is_leaf = false;
            temp[node_idx].feature = feat;
            temp[node_idx].threshold = threshold;
            temp[node_idx].default_left = default_left;
            temp[node_idx].left = left_idx;
            temp[node_idx].right = right_idx;

            for _ in 0..2 {
                temp.push(TempNode {
                    is_leaf: true,
                    feature: 0,
                    threshold: 0.0,
                    default_left: true,
                    left: 0,
                    right: 0,
                    leaf_value: (rng.next_f64() - 0.5) * 0.25,
                    depth: parent_depth + 1,
                });
            }
            leaves.push(left_idx);
            leaves.push(right_idx);
        }

        let mut next_leaf_id = 0u32;
        let nodes: Vec<TreeNode> = temp
            .iter()
            .map(|tn| {
                let d = tn.depth.min(u32::from(u8::MAX)) as u8;
                if tn.is_leaf {
                    let id = next_leaf_id;
                    next_leaf_id += 1;
                    TreeNode::leaf(tn.leaf_value, id, d)
                } else {
                    TreeNode::numerical_split(
                        tn.feature,
                        tn.threshold,
                        tn.left as u32,
                        tn.right as u32,
                        tn.default_left,
                        d,
                    )
                }
            })
            .collect();

        FlatTree::try_new(n_features, &nodes, None, Vec::new()).unwrap()
    }

    #[test]
    fn m3_t15_exact_le_parity_with_numerical_bin_mapper_and_pos_inf_threshold() {
        let min_sub = f64::from_bits(1); // ~4.94e-324 (5e-324)
        let two_sub = f64::from_bits(2);
        let mut train_col = vec![
            -f64::MAX,
            -1e100,
            -10.0,
            -1.0,
            -min_sub,
            -0.0,
            0.0,
            min_sub,
            two_sub,
            1e-40,
            1.0 - f64::EPSILON,
            1.0,
            1.0 + f64::EPSILON,
            10.0,
            1e100,
            f64::MAX,
            f64::NAN,
        ];
        let mut rng = Xoshiro256PlusPlus::from_seed(0x004D_3354_3135_u64);
        for _ in 0..200 {
            train_col.push((rng.next_f64() - 0.5) * 100.0);
        }

        let cfg = BinningConfig {
            max_bin: 64,
            min_data_in_bin: 1,
            ..BinningConfig::default()
        };
        let mapper = BinMapper::fit_column(&train_col, FeatureKind::Numerical, &cfg).unwrap();
        let upper_bounds = mapper.numerical_upper_bounds().unwrap();
        assert!(upper_bounds.len() >= 4);
        assert_eq!(*upper_bounds.last().unwrap(), f64::INFINITY);

        // Build deterministic probe set: explicit corner floats + exact boundary neighbors + random floats.
        let mut probes = vec![
            -f64::MAX,
            (-f64::MAX).next_up(),
            -1e100,
            -10.0,
            -1.0,
            -min_sub,
            -0.0,
            0.0,
            min_sub,
            two_sub,
            1e-40,
            1.0_f64.next_down(),
            1.0,
            1.0_f64.next_up(),
            10.0,
            1e100,
            f64::MAX.next_down(),
            f64::MAX,
        ];
        for &ub in upper_bounds {
            if ub.is_finite() {
                probes.push(ub.next_down());
                probes.push(ub);
                probes.push(ub.next_up());
            }
        }

        #[cfg(miri)]
        const RAND_PROBES: usize = 256;
        #[cfg(not(miri))]
        const RAND_PROBES: usize = 10_000;

        for _ in 0..RAND_PROBES {
            let candidate = f64::from_bits(rng.next_u64());
            if candidate.is_finite() {
                probes.push(candidate);
            }
        }

        // Verify iff theorem across every threshold bin (including final ub == +inf).
        #[cfg(miri)]
        let thresh_indices: Vec<usize> = {
            let last = upper_bounds.len() - 1;
            vec![0, 1, last / 2, last - 1, last]
        };
        #[cfg(not(miri))]
        let thresh_indices: Vec<usize> = (0..upper_bounds.len()).collect();

        for t in thresh_indices {
            let thresh = upper_bounds[t];
            for default_left in [true, false] {
                let nodes = [
                    TreeNode::numerical_split(0, thresh, 1, 2, default_left, 0),
                    TreeNode::leaf(-1.0, 0, 1),
                    TreeNode::leaf(1.0, 1, 1),
                ];
                let tree = FlatTree::try_new(1, &nodes, None, Vec::new()).unwrap();

                for &v in &probes {
                    let leaf_id = tree.predict_leaf_f64(&[v]).unwrap();
                    let expected_left = match mapper.lookup(v).unwrap() {
                        BinLookup::Bin(b) => usize::from(b) <= t,
                        BinLookup::UnseenMissing => unreachable!("finite value always maps to bin"),
                    };
                    assert_eq!(
                        leaf_id == 0,
                        expected_left,
                        "mismatch for t={t}, thresh={thresh:e}, v={v:e} (bits=0x{:016x})",
                        v.to_bits()
                    );
                }

                // NaN must ALWAYS route via default_left (even at threshold == +inf).
                let nan_leaf = tree.predict_leaf_f64(&[f64::NAN]).unwrap();
                assert_eq!(nan_leaf == 0, default_left);
                assert_eq!(
                    tree.predict_row_f64(&[f64::NAN]).unwrap(),
                    if default_left { -1.0 } else { 1.0 }
                );
            }
        }
    }

    #[test]
    fn m3_t16_unseen_nan_routing_and_earliest_inf_rejection_across_layouts_and_threads() {
        // 1. Verify NaN is NEVER coerced to 0.0:
        //    - threshold = -1000.0 (0.0 <= -1000.0 is false), default_left = true -> NaN MUST go LEFT!
        //    - threshold = +1000.0 (0.0 <= +1000.0 is true),  default_left = false -> NaN MUST go RIGHT!
        let tree_dl_true = FlatTree::try_new(
            2,
            &[
                TreeNode::numerical_split(0, -1000.0, 1, 2, true, 0),
                TreeNode::leaf(-10.0, 0, 1),
                TreeNode::leaf(10.0, 1, 1),
            ],
            None,
            Vec::new(),
        )
        .unwrap();
        assert_eq!(tree_dl_true.predict_row_f64(&[0.0, 0.0]).unwrap(), 10.0);
        assert_eq!(
            tree_dl_true.predict_row_f64(&[f64::NAN, 0.0]).unwrap(),
            -10.0
        );
        assert_eq!(
            tree_dl_true.predict_row_f32(&[f32::NAN, 0.0]).unwrap(),
            -10.0
        );

        let tree_dl_false = FlatTree::try_new(
            2,
            &[
                TreeNode::numerical_split(0, 1000.0, 1, 2, false, 0),
                TreeNode::leaf(-20.0, 0, 1),
                TreeNode::leaf(20.0, 1, 1),
            ],
            None,
            Vec::new(),
        )
        .unwrap();
        assert_eq!(tree_dl_false.predict_row_f64(&[0.0, 0.0]).unwrap(), -20.0);
        assert_eq!(
            tree_dl_false.predict_row_f64(&[f64::NAN, 0.0]).unwrap(),
            20.0
        );
        assert_eq!(
            tree_dl_false.predict_row_f32(&[f32::NAN, 0.0]).unwrap(),
            20.0
        );

        // Single-row ±inf rejected even in UNUSED feature column (col 1), reporting earliest col.
        let err_single = tree_dl_true
            .predict_row_f64(&[0.0, f64::NEG_INFINITY])
            .unwrap_err();
        assert!(matches!(
            err_single,
            ArborError::InvalidFloat { index: 1, value, .. } if value == f64::NEG_INFINITY
        ));

        // 2. Batch ±inf lexicographically earliest (row, col) across RowMajor, ColMajor, CSR on 1T & 4T.
        #[cfg(miri)]
        const N_ROWS: usize = 48;
        #[cfg(miri)]
        const N_COLS: usize = 8;
        #[cfg(not(miri))]
        const N_ROWS: usize = 512;
        #[cfg(not(miri))]
        const N_COLS: usize = 64;

        // Tree only uses feature 0; plant ±inf in unused & used columns across multiple rows and same row.
        let ens = TreeEnsemble::try_new(
            N_COLS,
            vec![0.0],
            PostTransform::Identity,
            vec![
                FlatTree::try_new(
                    N_COLS,
                    &[
                        TreeNode::numerical_split(0, 0.5, 1, 2, true, 0),
                        TreeNode::leaf(-1.0, 0, 1),
                        TreeNode::leaf(1.0, 1, 1),
                    ],
                    None,
                    Vec::new(),
                )
                .unwrap(),
            ],
        )
        .unwrap();

        let early_row = N_ROWS / 3;
        let late_row = (2 * N_ROWS) / 3;
        let early_col = 2usize;
        let same_row_later_col = N_COLS - 1;

        let mut rm_f64 = vec![0.0_f64; N_ROWS * N_COLS];
        for r in 0..N_ROWS {
            rm_f64[r * N_COLS] = (r as f64) * 0.01;
        }
        // Earliest cell: (early_row, early_col) = -inf
        rm_f64[early_row * N_COLS + early_col] = f64::NEG_INFINITY;
        // Same row, later col: (early_row, same_row_later_col) = +inf
        rm_f64[early_row * N_COLS + same_row_later_col] = f64::INFINITY;
        // Later row, col 0: (late_row, 0) = +inf
        rm_f64[late_row * N_COLS] = f64::INFINITY;

        let rm_f32: Vec<f32> = rm_f64.iter().map(|&v| v as f32).collect();
        let cm_f64 = dense_to_col_major(&rm_f64, N_ROWS, N_COLS);
        let cm_f32 = dense_to_col_major(&rm_f32, N_ROWS, N_COLS);
        let (csr_ip64, csr_idx64, csr_val64) = dense_to_csr(&rm_f64, N_ROWS, N_COLS);
        let (csr_ip32, csr_idx32, csr_val32) = dense_to_csr(&rm_f32, N_ROWS, N_COLS);

        let v_rm64 = RowMajorView::try_new(&rm_f64, N_ROWS, N_COLS).unwrap();
        let v_rm32 = RowMajorView::try_new(&rm_f32, N_ROWS, N_COLS).unwrap();
        let v_cm64 = ColMajorView::try_new(&cm_f64, N_ROWS, N_COLS).unwrap();
        let v_cm32 = ColMajorView::try_new(&cm_f32, N_ROWS, N_COLS).unwrap();
        let v_csr64 = CsrView::try_new(N_ROWS, N_COLS, &csr_ip64, &csr_idx64, &csr_val64).unwrap();
        let v_csr32 = CsrView::try_new(N_ROWS, N_COLS, &csr_ip32, &csr_idx32, &csr_val32).unwrap();

        let expected_idx = early_row * N_COLS + early_col;
        let pool1 = ThreadPool::new(1).unwrap();
        let pool4 = ThreadPool::new(4).unwrap();

        for pool in [&pool1, &pool4] {
            for block in [
                RowBlockView::from(v_rm64),
                RowBlockView::from(v_rm32),
                RowBlockView::from(v_cm64),
                RowBlockView::from(v_cm32),
                RowBlockView::from(v_csr64),
                RowBlockView::from(v_csr32),
            ] {
                let mut out = vec![42.0_f64; N_ROWS];
                let err = ens
                    .predict_block_into(block, false, &mut out, pool)
                    .unwrap_err();
                assert!(
                    matches!(
                        err,
                        ArborError::InvalidFloat { index, value, .. }
                            if index == expected_idx && value == f64::NEG_INFINITY
                    ),
                    "expected InvalidFloat at ({early_row}, {early_col}) -> index={expected_idx}, got {err:?}"
                );
                // Output buffer must remain completely untouched on upfront validation failure.
                assert!(out.iter().all(|&x| x == 42.0_f64));
            }

            // Also verify strided ColMajorView and row-sliced CsrView (indptr[0] > 0).
            let slice_start = 5usize;
            let sliced_rows = N_ROWS - slice_start;
            let expected_sliced_idx = (early_row - slice_start) * N_COLS + early_col;
            for sliced_block in [
                RowBlockView::from(v_cm64.slice_rows(slice_start..N_ROWS).unwrap()),
                RowBlockView::from(v_csr64.slice_rows(slice_start..N_ROWS).unwrap()),
            ] {
                let mut out = vec![99.0_f64; sliced_rows];
                let err = ens
                    .predict_block_into(sliced_block, false, &mut out, pool)
                    .unwrap_err();
                assert!(
                    matches!(
                        err,
                        ArborError::InvalidFloat { index, value, .. }
                            if index == expected_sliced_idx && value == f64::NEG_INFINITY
                    ),
                    "sliced view mismatch: expected {expected_sliced_idx}, got {err:?}"
                );
                assert!(out.iter().all(|&x| x == 99.0_f64));
            }
        }
    }

    /// Asserts 0-ULP bit-exact equality on all native runs and on every non-transcendental path
    /// under Miri. Under Miri, libm `f64::exp()` intentionally injects non-deterministic ±16 ULP
    /// perturbation across calls, so transcendental (`Sigmoid`/`Softmax`) comparisons under Miri
    /// verify tight numerical agreement (`<= 1e-13`) while raw margins remain strictly 0-ULP.
    fn assert_pred_match(got: f64, exp: f64, uses_exp: bool, ctx: &str) {
        #[cfg(not(miri))]
        {
            let _ = uses_exp;
            assert_eq!(
                got.to_bits(),
                exp.to_bits(),
                "{ctx}: got={got:?} (0x{:016x}), exp={exp:?} (0x{:016x})",
                got.to_bits(),
                exp.to_bits()
            );
        }
        #[cfg(miri)]
        {
            if !uses_exp {
                assert_eq!(
                    got.to_bits(),
                    exp.to_bits(),
                    "{ctx}: raw margin must be 0-ULP bit-exact even under Miri"
                );
            } else {
                let diff = (got - exp).abs();
                let tol = 1e-13 * exp.abs().max(1.0);
                assert!(
                    diff <= tol,
                    "{ctx}: transcendental mismatch under Miri: got={got:?}, exp={exp:?}, diff={diff:e}, tol={tol:e}"
                );
            }
        }
    }

    #[test]
    fn m3_t17_batch_vs_single_row_and_1t_nt_bit_exact_parity() {
        #[cfg(miri)]
        const N_TREES: usize = 33;
        #[cfg(miri)]
        const N_ROWS: usize = 67;
        #[cfg(not(miri))]
        const N_TREES: usize = 150;
        #[cfg(not(miri))]
        const N_ROWS: usize = 300;
        const N_COLS: usize = 12;

        let mut rng = Xoshiro256PlusPlus::from_seed(0x004D_3354_3137_u64);
        let mut trees = Vec::with_capacity(N_TREES);
        for t in 0..N_TREES {
            // Mix stumps, shallow, and deeper asymmetric trees across multiple 32-tree tiles.
            #[cfg(miri)]
            let target_leaves = match t % 4 {
                0 => 1,
                1 => 3,
                2 => 4,
                _ => 5,
            };
            #[cfg(not(miri))]
            let target_leaves = match t % 5 {
                0 => 1,
                1 => 4,
                2 => 9,
                3 => 16,
                _ => 23,
            };
            trees.push(build_random_numerical_tree(&mut rng, N_COLS, target_leaves));
        }

        // Generate sparse-ish data with ~50% exact 0.0 (to exercise CSR omission), -0.0, subnormals, and ~10% NaNs.
        let mut rm_f64 = Vec::with_capacity(N_ROWS * N_COLS);
        for _ in 0..(N_ROWS * N_COLS) {
            let draw = rng.next_u64() % 20;
            let val = match draw {
                0..=9 => 0.0,
                10 => -0.0,
                11 => f64::NAN,
                12 => f64::from_bits(1),
                _ => (rng.next_f64() - 0.5) * 6.0,
            };
            rm_f64.push(val);
        }
        let rm_f32: Vec<f32> = rm_f64.iter().map(|&v| v as f32).collect();

        let cm_f64 = dense_to_col_major(&rm_f64, N_ROWS, N_COLS);
        let cm_f32 = dense_to_col_major(&rm_f32, N_ROWS, N_COLS);
        let (ip64, idx64, val64) = dense_to_csr(&rm_f64, N_ROWS, N_COLS);
        let (ip32, idx32, val32) = dense_to_csr(&rm_f32, N_ROWS, N_COLS);

        let v_rm64 = RowMajorView::try_new(&rm_f64, N_ROWS, N_COLS).unwrap();
        let v_rm32 = RowMajorView::try_new(&rm_f32, N_ROWS, N_COLS).unwrap();
        let v_cm64 = ColMajorView::try_new(&cm_f64, N_ROWS, N_COLS).unwrap();
        let v_cm32 = ColMajorView::try_new(&cm_f32, N_ROWS, N_COLS).unwrap();
        let v_csr64 = CsrView::try_new(N_ROWS, N_COLS, &ip64, &idx64, &val64).unwrap();
        let v_csr32 = CsrView::try_new(N_ROWS, N_COLS, &ip32, &idx32, &val32).unwrap();

        #[cfg(miri)]
        let thread_counts = [1usize, 4];
        #[cfg(not(miri))]
        let thread_counts = [1usize, 2, 4, 8];
        let pools: Vec<ThreadPool> = thread_counts
            .iter()
            .map(|&n| ThreadPool::new(n).unwrap())
            .collect();

        #[cfg(miri)]
        let modes = [
            (PostTransform::Identity, true),
            (PostTransform::Sigmoid, false),
        ];
        #[cfg(not(miri))]
        let modes = [
            (PostTransform::Identity, true),
            (PostTransform::Identity, false),
            (PostTransform::Sigmoid, true),
            (PostTransform::Sigmoid, false),
        ];

        for (transform, raw_margin) in modes {
            let ens =
                TreeEnsemble::try_new(N_COLS, vec![-0.375], transform, trees.clone()).unwrap();
            let uses_exp = !raw_margin && transform == PostTransform::Sigmoid;

            // Single-row f64 and f32 golden references.
            let ref_f64: Vec<f64> = (0..N_ROWS)
                .map(|r| {
                    let row = &rm_f64[r * N_COLS..(r + 1) * N_COLS];
                    if raw_margin {
                        ens.predict_row_raw_f64(row).unwrap()
                    } else {
                        ens.predict_row_f64(row).unwrap()
                    }
                })
                .collect();
            let ref_f32: Vec<f64> = (0..N_ROWS)
                .map(|r| {
                    let row = &rm_f32[r * N_COLS..(r + 1) * N_COLS];
                    if raw_margin {
                        ens.predict_row_raw_f32(row).unwrap()
                    } else {
                        ens.predict_row_f32(row).unwrap()
                    }
                })
                .collect();

            for pool in &pools {
                let mut out = vec![0.0_f64; N_ROWS];

                // Direct RowMajorF32 / RowMajorF64 entry points.
                ens.predict_row_major_f32_into(v_rm32, raw_margin, &mut out, pool)
                    .unwrap();
                for (r, (&got, &exp)) in out.iter().zip(&ref_f32).enumerate() {
                    assert_pred_match(
                        got,
                        exp,
                        uses_exp,
                        &format!("RowMajorF32 row={r} threads={}", pool.num_threads()),
                    );
                }

                ens.predict_row_major_f64_into(v_rm64, raw_margin, &mut out, pool)
                    .unwrap();
                for (r, (&got, &exp)) in out.iter().zip(&ref_f64).enumerate() {
                    assert_pred_match(
                        got,
                        exp,
                        uses_exp,
                        &format!("RowMajorF64 row={r} threads={}", pool.num_threads()),
                    );
                }

                // Polymorphic RowBlockView across RowMajor, ColMajor, and CSR (f32 & f64).
                #[cfg(miri)]
                let blocks: [(RowBlockView<'_>, &Vec<f64>); 2] = [
                    (RowBlockView::from(v_cm32), &ref_f32),
                    (RowBlockView::from(v_csr32), &ref_f32),
                ];
                #[cfg(not(miri))]
                let blocks: [(RowBlockView<'_>, &Vec<f64>); 6] = [
                    (RowBlockView::from(v_rm32), &ref_f32),
                    (RowBlockView::from(v_cm32), &ref_f32),
                    (RowBlockView::from(v_csr32), &ref_f32),
                    (RowBlockView::from(v_rm64), &ref_f64),
                    (RowBlockView::from(v_cm64), &ref_f64),
                    (RowBlockView::from(v_csr64), &ref_f64),
                ];

                for (block, expected) in blocks {
                    out.fill(f64::NAN);
                    ens.predict_block_into(block, raw_margin, &mut out, pool)
                        .unwrap();
                    for (r, (&got, &exp)) in out.iter().zip(expected).enumerate() {
                        assert_pred_match(
                            got,
                            exp,
                            uses_exp,
                            &format!("block row={r} threads={}", pool.num_threads()),
                        );
                    }
                }

                // Strided ColMajorView & offset CSR sub-view (non-multiple of 4 & 64).
                let sub_range = 3..(N_ROWS - 2);
                let sub_len = sub_range.len();
                let mut sub_out = vec![0.0_f64; sub_len];
                for sub_block in [
                    RowBlockView::from(v_cm64.slice_rows(sub_range.clone()).unwrap()),
                    RowBlockView::from(v_csr64.slice_rows(sub_range.clone()).unwrap()),
                ] {
                    ens.predict_block_into(sub_block, raw_margin, &mut sub_out, pool)
                        .unwrap();
                    for (i, (&got, &exp)) in
                        sub_out.iter().zip(&ref_f64[sub_range.clone()]).enumerate()
                    {
                        assert_pred_match(got, exp, uses_exp, &format!("sliced row={i}"));
                    }
                }
            }
        }
    }

    #[test]
    fn categorical_bitset_routing_and_error_parity() {
        // 2-word bitset on feature 0: categories {0, 2, 63, 64, 127} route LEFT; all others RIGHT.
        // default_left = false for root, default_left = true for child 2 (1-word bitset on feature 1: {1}).
        let word0 = (1u64 << 0) | (1u64 << 2) | (1u64 << 63);
        let word1 = (1u64 << 0) | (1u64 << 63); // codes 64 and 127
        let word2 = 1u64 << 1; // code 1 on feature 1
        let nodes = vec![
            TreeNode::categorical_split(0, 0, 2, 1, 2, false, 0),
            TreeNode::leaf(10.0, 0, 1),
            TreeNode::categorical_split(1, 2, 1, 3, 4, true, 1),
            TreeNode::leaf(20.0, 1, 2),
            TreeNode::leaf(30.0, 2, 2),
        ];
        let tree = FlatTree::try_new(2, &nodes, None, vec![word0, word1, word2]).unwrap();
        let ens = TreeEnsemble::try_new(2, vec![0.5], PostTransform::Identity, vec![tree.clone()])
            .unwrap();

        let cases: &[([f64; 2], f64, u32)] = &[
            ([0.0, 5.0], 10.0, 0),              // cat 0 in bitset -> left
            ([-0.0, 5.0], 10.0, 0), // -0.0 canonicalized to 0 -> left (NOT negative missing!)
            ([2.0, 5.0], 10.0, 0),  // cat 2 -> left
            ([63.0, 5.0], 10.0, 0), // cat 63 (word0 high bit) -> left
            ([64.0, 5.0], 10.0, 0), // cat 64 (word1 bit 0) -> left
            ([127.0, 5.0], 10.0, 0), // cat 127 (word1 high bit) -> left
            ([1.0, 1.0], 20.0, 1),  // cat 1 -> right, then feat1 cat 1 -> left
            ([1.0, 2.0], 30.0, 2),  // cat 1 -> right, then feat1 cat 2 -> right
            ([128.0, f64::NAN], 20.0, 1), // unseen cat 128 -> default_left=false (right); NaN -> default_left=true (left)
            ([-1.0, -3.0], 20.0, 1),      // negative cat -> default_left
            ([5_000_000_000.0, 99.0], 20.0, 1), // > u32::MAX -> default_left; cat 99 >= 64 -> default_left=true
            ([f64::NAN, 0.0], 30.0, 2),         // NaN -> right; cat 0 not in {1} -> right
        ];

        for &(row, expected_leaf_val, expected_leaf_id) in cases {
            assert_eq!(tree.predict_row_f64(&row).unwrap(), expected_leaf_val);
            assert_eq!(tree.predict_leaf_f64(&row).unwrap(), expected_leaf_id);
            assert_eq!(ens.predict_row_f64(&row).unwrap(), 0.5 + expected_leaf_val);
        }

        // Batch parity across RowMajor, ColMajor, CSR on 1T & 4T (repeat cases to hit multi-thread).
        let n_rows = cases.len() * 6;
        let mut rm = Vec::with_capacity(n_rows * 2);
        let mut expected = Vec::with_capacity(n_rows);
        for i in 0..n_rows {
            let (row, leaf_val, _) = cases[i % cases.len()];
            rm.extend_from_slice(&row);
            expected.push(0.5 + leaf_val);
        }
        let cm = dense_to_col_major(&rm, n_rows, 2);
        let (ip, idx, vals) = dense_to_csr(&rm, n_rows, 2);

        let pool1 = ThreadPool::new(1).unwrap();
        let pool4 = ThreadPool::new(4).unwrap();
        for pool in [&pool1, &pool4] {
            for block in [
                RowBlockView::from(RowMajorView::try_new(&rm, n_rows, 2).unwrap()),
                RowBlockView::from(ColMajorView::try_new(&cm, n_rows, 2).unwrap()),
                RowBlockView::from(CsrView::try_new(n_rows, 2, &ip, &idx, &vals).unwrap()),
            ] {
                let got = ens.predict_block(block, false, pool).unwrap();
                for (r, (&g, &e)) in got.iter().zip(&expected).enumerate() {
                    assert_eq!(g.to_bits(), e.to_bits(), "cat batch mismatch at row {r}");
                }
            }
        }

        // Fractional float reaching categorical node rejected deterministically in single & batch.
        assert!(matches!(
            tree.predict_row_f64(&[1.5, 0.0]),
            Err(ArborError::InvalidData { .. })
        ));
        let mut bad_rm = rm.clone();
        bad_rm[11 * 2] = 2.25;
        bad_rm[37 * 2] = -0.5;
        let bad_view = RowMajorView::try_new(&bad_rm, n_rows, 2).unwrap();
        let err1 = ens
            .predict_block(bad_view.into(), false, &pool1)
            .unwrap_err();
        let err4 = ens
            .predict_block(bad_view.into(), false, &pool4)
            .unwrap_err();
        assert_eq!(err1, err4);
        assert!(matches!(
            err1,
            ArborError::InvalidData { ref reason, .. } if reason.contains("row 11")
        ));
    }

    #[test]
    fn multi_output_softmax_and_empty_ensemble_parity() {
        const N_CLASSES: usize = 3;
        const N_COLS: usize = 6;
        #[cfg(miri)]
        const N_ROWS: usize = 19;
        #[cfg(miri)]
        const TARGET_LEAVES: usize = 3;
        #[cfg(not(miri))]
        const N_ROWS: usize = 135;
        #[cfg(not(miri))]
        const TARGET_LEAVES: usize = 7;

        let mut rng = Xoshiro256PlusPlus::from_seed(0x0053_4F46_544D_4158_u64);
        // 33 (Miri) or 36 (native) trees = multiple rounds x 3 classes (> 1 tree tile of 32).
        #[cfg(miri)]
        const N_TREES: usize = 33;
        #[cfg(not(miri))]
        const N_TREES: usize = 36;
        let trees: Vec<FlatTree> = (0..N_TREES)
            .map(|_| build_random_numerical_tree(&mut rng, N_COLS, TARGET_LEAVES))
            .collect();

        // Large base_scores (+500, +501, +499) verify overflow-free max-shifted softmax.
        let ens = TreeEnsemble::try_new(
            N_COLS,
            vec![500.0, 501.0, 499.0],
            PostTransform::Softmax,
            trees,
        )
        .unwrap();

        // Scalar single-output helpers reject multi-output ensemble.
        assert!(matches!(
            ens.predict_row_f64(&[0.0; N_COLS]),
            Err(ArborError::ShapeMismatch {
                expected: 1,
                actual: 3,
                ..
            })
        ));

        let mut rm = Vec::with_capacity(N_ROWS * N_COLS);
        for _ in 0..(N_ROWS * N_COLS) {
            let v = if rng.next_u64().is_multiple_of(3) {
                0.0
            } else {
                (rng.next_f64() - 0.5) * 4.0
            };
            rm.push(v);
        }
        let cm = dense_to_col_major(&rm, N_ROWS, N_COLS);
        let (ip, idx, vals) = dense_to_csr(&rm, N_ROWS, N_COLS);

        let pool1 = ThreadPool::new(1).unwrap();
        let pool4 = ThreadPool::new(4).unwrap();

        for raw_margin in [true, false] {
            let mut single_ref = vec![0.0_f64; N_ROWS * N_CLASSES];
            for r in 0..N_ROWS {
                let row = &rm[r * N_COLS..(r + 1) * N_COLS];
                let out_slice = &mut single_ref[r * N_CLASSES..(r + 1) * N_CLASSES];
                if raw_margin {
                    ens.predict_row_raw_f64_into(row, out_slice).unwrap();
                } else {
                    ens.predict_row_f64_into(row, out_slice).unwrap();
                    let sum: f64 = out_slice.iter().sum();
                    assert!(
                        (sum - 1.0).abs() < 1e-14,
                        "softmax row {r} sum={sum}, probs={out_slice:?}"
                    );
                    assert!(
                        out_slice
                            .iter()
                            .all(|&p| p.is_finite() && (0.0..=1.0).contains(&p))
                    );
                }
            }

            for pool in [&pool1, &pool4] {
                for block in [
                    RowBlockView::from(RowMajorView::try_new(&rm, N_ROWS, N_COLS).unwrap()),
                    RowBlockView::from(ColMajorView::try_new(&cm, N_ROWS, N_COLS).unwrap()),
                    RowBlockView::from(CsrView::try_new(N_ROWS, N_COLS, &ip, &idx, &vals).unwrap()),
                ] {
                    let got = ens.predict_block(block, raw_margin, pool).unwrap();
                    for (i, (&g, &e)) in got.iter().zip(&single_ref).enumerate() {
                        assert_pred_match(g, e, !raw_margin, &format!("softmax idx={i}"));
                    }
                }
            }
        }

        // Empty (0-tree) ensemble produces exact base_scores / PostTransform(base_scores).
        let empty_sig = TreeEnsemble::try_empty(2, vec![0.0], PostTransform::Sigmoid).unwrap();
        assert_eq!(empty_sig.predict_row_raw_f64(&[1.0, 2.0]).unwrap(), 0.0);
        assert_pred_match(
            empty_sig.predict_row_f64(&[1.0, 2.0]).unwrap(),
            0.5,
            true,
            "empty_sig single",
        );
        let small = RowMajorView::try_new(&[1.0_f64, 2.0, 3.0, 4.0], 2, 2).unwrap();
        let raw_b = empty_sig.predict_block(small.into(), true, &pool1).unwrap();
        let prob_b = empty_sig
            .predict_block(small.into(), false, &pool4)
            .unwrap();
        assert_eq!(raw_b, vec![0.0, 0.0]);
        for (i, &p) in prob_b.iter().enumerate() {
            assert_pred_match(p, 0.5, true, &format!("empty_sig batch {i}"));
        }
    }

    #[test]
    fn extreme_sigmoid_margins_and_shape_mismatches() {
        for (margin, expected_approx) in [
            (-10_000.0, 0.0),
            (-500.0, 0.0),
            (0.0, 0.5),
            (500.0, 1.0),
            (10_000.0, 1.0),
        ] {
            let ens = TreeEnsemble::try_empty(2, vec![margin], PostTransform::Sigmoid).unwrap();
            let p = ens.predict_row_f64(&[0.0, 0.0]).unwrap();
            assert!(p.is_finite() && (0.0..=1.0).contains(&p));
            assert!((p - expected_approx).abs() < 1e-12);
        }

        let ens = TreeEnsemble::try_empty(3, vec![1.0], PostTransform::Identity).unwrap();
        let pool = ThreadPool::new(1).unwrap();

        // Wrong row length.
        assert!(matches!(
            ens.predict_row_f32(&[0.0, 0.0]),
            Err(ArborError::ShapeMismatch {
                expected: 3,
                actual: 2,
                ..
            })
        ));
        assert!(matches!(
            ens.predict_row_f32_into(&[0.0, 0.0, 0.0], &mut [0.0, 0.0]),
            Err(ArborError::ShapeMismatch {
                expected: 1,
                actual: 2,
                ..
            })
        ));

        // Wrong view column count & wrong out slice length.
        let bad_cols = RowMajorView::try_new(&[0.0_f32; 4], 2, 2).unwrap();
        assert!(matches!(
            ens.predict_row_major_f32_into(bad_cols, false, &mut [0.0; 2], &pool),
            Err(ArborError::ShapeMismatch {
                expected: 3,
                actual: 2,
                ..
            })
        ));
        let ok_view = RowMajorView::try_new(&[0.0_f32; 6], 2, 3).unwrap();
        assert!(matches!(
            ens.predict_row_major_f32_into(ok_view, false, &mut [0.0; 3], &pool),
            Err(ArborError::ShapeMismatch {
                expected: 2,
                actual: 3,
                ..
            })
        ));
    }

    // M5-T01
    #[test]
    fn m5_t01_post_transform_exp_extreme_margins_and_batch_parity() {
        // Extreme margin clamping in exp_link_f64: strictly positive and finite everywhere.
        let min_exp = (-500.0_f64).exp();
        let max_exp = 500.0_f64.exp();
        for &margin in &[-10_000.0_f64, -500.0, -5.0, 0.0, 2.5, 500.0, 10_000.0] {
            let v = exp_link_f64(margin);
            assert!(v.is_finite() && v > 0.0, "exp_link_f64({margin}) = {v}");
            let ens = TreeEnsemble::try_empty(2, vec![margin], PostTransform::Exp).unwrap();
            let got = ens.predict_row_f64(&[0.0, 0.0]).unwrap();
            assert_pred_match(got, v, true, &format!("exp empty margin={margin}"));
            let mut buf = [0.0_f64; 1];
            ens.predict_row_f32_into(&[0.0, 0.0], &mut buf).unwrap();
            assert_pred_match(buf[0], v, true, &format!("exp into margin={margin}"));
        }
        assert_pred_match(exp_link_f64(-10_000.0), min_exp, true, "exp lower clamp");
        assert_pred_match(exp_link_f64(10_000.0), max_exp, true, "exp upper clamp");

        // Single-row vs RowMajor / ColMajor / CSR batch parity on 1T & 4T.
        #[cfg(miri)]
        const N_ROWS: usize = 24;
        #[cfg(miri)]
        const N_TREES: usize = 8;
        #[cfg(not(miri))]
        const N_ROWS: usize = 160;
        #[cfg(not(miri))]
        const N_TREES: usize = 40;
        const N_COLS: usize = 6;

        let mut rng = Xoshiro256PlusPlus::from_seed(0x004D_3545_5850_u64);
        let trees: Vec<FlatTree> = (0..N_TREES)
            .map(|t| build_random_numerical_tree(&mut rng, N_COLS, 3 + (t % 5)))
            .collect();
        let ens = TreeEnsemble::try_new(N_COLS, vec![0.4], PostTransform::Exp, trees).unwrap();

        let mut rm_f64 = Vec::with_capacity(N_ROWS * N_COLS);
        for _ in 0..(N_ROWS * N_COLS) {
            let v = if rng.next_u64().is_multiple_of(4) {
                0.0
            } else {
                (rng.next_f64() - 0.5) * 4.0
            };
            rm_f64.push(v);
        }
        let rm_f32: Vec<f32> = rm_f64.iter().map(|&v| v as f32).collect();
        let cm_f64 = dense_to_col_major(&rm_f64, N_ROWS, N_COLS);
        let (ip64, idx64, val64) = dense_to_csr(&rm_f64, N_ROWS, N_COLS);

        let ref_f64: Vec<f64> = (0..N_ROWS)
            .map(|r| {
                ens.predict_row_f64(&rm_f64[r * N_COLS..(r + 1) * N_COLS])
                    .unwrap()
            })
            .collect();
        let ref_f32: Vec<f64> = (0..N_ROWS)
            .map(|r| {
                ens.predict_row_f32(&rm_f32[r * N_COLS..(r + 1) * N_COLS])
                    .unwrap()
            })
            .collect();
        assert!(ref_f64.iter().all(|&v| v.is_finite() && v > 0.0));

        let pool1 = ThreadPool::new(1).unwrap();
        let pool4 = ThreadPool::new(if cfg!(miri) { 2 } else { 4 }).unwrap();

        for pool in [&pool1, &pool4] {
            let got_f32 = ens
                .predict_block(
                    RowBlockView::from(RowMajorView::try_new(&rm_f32, N_ROWS, N_COLS).unwrap()),
                    false,
                    pool,
                )
                .unwrap();
            for (r, (&g, &e)) in got_f32.iter().zip(&ref_f32).enumerate() {
                assert_pred_match(g, e, true, &format!("exp f32 row={r}"));
            }

            for block in [
                RowBlockView::from(RowMajorView::try_new(&rm_f64, N_ROWS, N_COLS).unwrap()),
                RowBlockView::from(ColMajorView::try_new(&cm_f64, N_ROWS, N_COLS).unwrap()),
                RowBlockView::from(
                    CsrView::try_new(N_ROWS, N_COLS, &ip64, &idx64, &val64).unwrap(),
                ),
            ] {
                let got = ens.predict_block(block, false, pool).unwrap();
                for (r, (&g, &e)) in got.iter().zip(&ref_f64).enumerate() {
                    assert_pred_match(g, e, true, &format!("exp f64 row={r}"));
                }
            }
        }
    }
}
