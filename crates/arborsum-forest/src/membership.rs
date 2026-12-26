//! Compact two-level CSR training-leaf membership and sparse kernel weight evaluation.
//!
//! When `leaf_membership == true`, each fitted supervised forest (or custom-rule forest) retains
//! the exact normalized estimation-sample weight $w_{b,\ell,i} > 0$ ($\sum_{i \in \ell} w_{b,\ell,i} = 1$)
//! for every surviving leaf $\ell$ of every logical tree $b$.
//!
//! For any query point $x$, the forest kernel weight assigned to training row $i$ is:
//! $$\alpha_i(x) = \frac{1}{B} \sum_{b=0}^{B-1} w_{b, \ell_b(x), i}, \qquad \sum_{i=0}^{N-1} \alpha_i(x) = 1.$$
//! Batch evaluation uses a per-worker Sparse Accumulator (`SPA`) that routes queries directly over
//! [`RowBlockView`] without row packing, accumulates trees in strict ascending order `0..B` for
//! `0`-ULP `1T == NT == seq` determinism, and clears only touched entries in
//! $O(\text{nnz}_q \log \text{nnz}_q)$.

use std::sync::Mutex;

use arborsum_core::{
    ArborError, CacheLineAligned, CsrView, FlatTree, FloatElement, Result, RowBlockView,
    ThreadPool, TreeEnsemble, canonicalize_f64, validate_row_block_no_inf, validate_slice_no_inf,
};

use crate::impurity::bitset_contains;

/// Maximum stack-allocated worker slots for parallel batch sparse kernel weight evaluation.
const MAX_KERNEL_WORKERS: usize = 64;

/// Minimum `(query_rows * trees)` work before parallelizing batch kernel weight evaluation.
pub(crate) const PARALLEL_KERNEL_MIN_WORK: usize = 1_024;

/// Compact two-level CSR storage of normalized per-leaf training-row weights across a forest.
///
/// For each logical tree `t in 0..n_trees` and dense leaf `leaf_id in 0..num_leaves_in_tree(t)`:
/// - `global_leaf = tree_leaf_offsets[t] + leaf_id`
/// - `start..end = leaf_indptr[global_leaf]..leaf_indptr[global_leaf + 1]`
/// - `train_indices[start..end]` contains strictly ascending training row IDs `0..n_train_rows`
/// - `leaf_weights[start..end]` contains strictly positive weights summing to `1.0`.
#[derive(Clone, Debug, PartialEq)]
pub struct ForestLeafMembership {
    n_trees: usize,
    n_train_rows: usize,
    tree_leaf_offsets: Vec<usize>,
    leaf_indptr: Vec<usize>,
    train_indices: Vec<u32>,
    leaf_weights: Vec<f64>,
}

/// Per-tree intermediate leaf membership assembled during tree compilation.
#[derive(Clone, Debug, Default)]
pub(crate) struct TreeLeafMembership {
    pub leaf_indptr: Vec<usize>,
    pub train_indices: Vec<u32>,
    pub leaf_weights: Vec<f64>,
}

impl TreeLeafMembership {
    /// Builds normalized per-leaf membership from `(est_rows, est_leaf_ids)` pairs.
    ///
    /// Deduplicates repeated bootstrap draws per leaf, drops zero-weight draws whenever the leaf's
    /// total weight is strictly positive, and normalizes weights to sum to `1.0` per leaf
    /// (falling back to draw multiplicity normalization when a root stump has zero total weight).
    pub(crate) fn from_leaf_draws(
        num_leaves: usize,
        est_rows: &[u32],
        est_leaf_ids: &[u32],
        sample_weight: Option<&[f64]>,
    ) -> Self {
        debug_assert_eq!(est_rows.len(), est_leaf_ids.len());
        let mut counts = vec![0usize; num_leaves];
        for &lid in est_leaf_ids {
            counts[lid as usize] += 1;
        }
        let mut offsets = Vec::with_capacity(num_leaves + 1);
        offsets.push(0usize);
        let mut total = 0usize;
        for &c in &counts {
            total += c;
            offsets.push(total);
        }

        let mut cursor = offsets[..num_leaves].to_vec();
        let mut entries: Vec<(u32, f64)> = vec![(0u32, 0.0_f64); total];
        for (&row, &lid) in est_rows.iter().zip(est_leaf_ids.iter()) {
            let l = lid as usize;
            let pos = cursor[l];
            cursor[l] = pos + 1;
            let w = sample_weight.map_or(1.0_f64, |ws| ws[row as usize]);
            entries[pos] = (row, w);
        }

        let mut leaf_indptr = Vec::with_capacity(num_leaves + 1);
        leaf_indptr.push(0usize);
        let mut train_indices = Vec::with_capacity(total);
        let mut leaf_weights = Vec::with_capacity(total);

        for l in 0..num_leaves {
            let slice = &mut entries[offsets[l]..offsets[l + 1]];
            if slice.is_empty() {
                leaf_indptr.push(train_indices.len());
                continue;
            }
            slice.sort_unstable_by_key(|&(r, _)| r);

            let mut w_leaf = 0.0_f64;
            for &(_, w) in slice.iter() {
                w_leaf += w;
            }

            if w_leaf > 0.0 {
                let mut i = 0usize;
                while i < slice.len() {
                    let row = slice[i].0;
                    let mut w_row = slice[i].1;
                    let mut j = i + 1;
                    while j < slice.len() && slice[j].0 == row {
                        w_row += slice[j].1;
                        j += 1;
                    }
                    if w_row > 0.0 {
                        train_indices.push(row);
                        leaf_weights.push(canonicalize_f64(w_row / w_leaf));
                    }
                    i = j;
                }
            } else {
                // Zero-weight root stump fallback: normalize by draw multiplicities.
                let denom = slice.len() as f64;
                let mut i = 0usize;
                while i < slice.len() {
                    let row = slice[i].0;
                    let mut j = i + 1;
                    while j < slice.len() && slice[j].0 == row {
                        j += 1;
                    }
                    let mult = (j - i) as f64;
                    train_indices.push(row);
                    leaf_weights.push(canonicalize_f64(mult / denom));
                    i = j;
                }
            }

            leaf_indptr.push(train_indices.len());
        }

        Self {
            leaf_indptr,
            train_indices,
            leaf_weights,
        }
    }

    /// Builds normalized per-leaf membership directly from contiguous leaf index ranges
    /// `(leaf_id -> active_indices[start..start+len])` without re-routing.
    pub(crate) fn from_contiguous_leaf_ranges(
        leaf_ranges: &[(usize, usize)],
        active_indices: &[u32],
        sample_weight: Option<&[f64]>,
    ) -> Self {
        let num_leaves = leaf_ranges.len();
        let total: usize = leaf_ranges.iter().map(|&(_, len)| len).sum();
        let mut leaf_indptr = Vec::with_capacity(num_leaves + 1);
        leaf_indptr.push(0usize);
        let mut train_indices = Vec::with_capacity(total);
        let mut leaf_weights = Vec::with_capacity(total);
        let mut scratch: Vec<u32> = Vec::new();

        for &(start, len) in leaf_ranges {
            if len == 0 {
                leaf_indptr.push(train_indices.len());
                continue;
            }
            scratch.clear();
            scratch.extend_from_slice(&active_indices[start..start + len]);
            // Ranges are typically already monotone non-decreasing, but sort to guarantee strict invariant.
            scratch.sort_unstable();

            let mut w_leaf = 0.0_f64;
            match sample_weight {
                Some(ws) => {
                    for &r in &scratch {
                        w_leaf += ws[r as usize];
                    }
                }
                None => {
                    w_leaf = len as f64;
                }
            }

            if w_leaf > 0.0 {
                let mut i = 0usize;
                while i < scratch.len() {
                    let row = scratch[i];
                    let mut j = i + 1;
                    while j < scratch.len() && scratch[j] == row {
                        j += 1;
                    }
                    let mult = (j - i) as f64;
                    let w_row = match sample_weight {
                        Some(ws) => mult * ws[row as usize],
                        None => mult,
                    };
                    if w_row > 0.0 {
                        train_indices.push(row);
                        leaf_weights.push(canonicalize_f64(w_row / w_leaf));
                    }
                    i = j;
                }
            } else {
                let denom = len as f64;
                let mut i = 0usize;
                while i < scratch.len() {
                    let row = scratch[i];
                    let mut j = i + 1;
                    while j < scratch.len() && scratch[j] == row {
                        j += 1;
                    }
                    let mult = (j - i) as f64;
                    train_indices.push(row);
                    leaf_weights.push(canonicalize_f64(mult / denom));
                    i = j;
                }
            }

            leaf_indptr.push(train_indices.len());
        }

        Self {
            leaf_indptr,
            train_indices,
            leaf_weights,
        }
    }
}

impl ForestLeafMembership {
    /// Concatenates per-tree leaf memberships in strict ascending `tree_idx` order.
    pub(crate) fn from_trees(n_train_rows: usize, trees: Vec<TreeLeafMembership>) -> Self {
        let n_trees = trees.len();
        let total_leaves: usize = trees
            .iter()
            .map(|t| t.leaf_indptr.len().saturating_sub(1))
            .sum();
        let total_nnz: usize = trees.iter().map(|t| t.train_indices.len()).sum();

        let mut tree_leaf_offsets = Vec::with_capacity(n_trees + 1);
        tree_leaf_offsets.push(0usize);
        let mut leaf_indptr = Vec::with_capacity(total_leaves + 1);
        leaf_indptr.push(0usize);
        let mut train_indices = Vec::with_capacity(total_nnz);
        let mut leaf_weights = Vec::with_capacity(total_nnz);

        let mut leaf_cursor = 0usize;
        let mut nnz_cursor = 0usize;
        for tm in trees {
            let n_l = tm.leaf_indptr.len().saturating_sub(1);
            for &ptr in tm.leaf_indptr.iter().skip(1) {
                leaf_indptr.push(nnz_cursor + ptr);
            }
            train_indices.extend_from_slice(&tm.train_indices);
            leaf_weights.extend_from_slice(&tm.leaf_weights);
            leaf_cursor += n_l;
            nnz_cursor += tm.train_indices.len();
            tree_leaf_offsets.push(leaf_cursor);
        }

        Self {
            n_trees,
            n_train_rows,
            tree_leaf_offsets,
            leaf_indptr,
            train_indices,
            leaf_weights,
        }
    }

    /// Number of logical trees in the forest.
    #[inline]
    pub fn n_trees(&self) -> usize {
        self.n_trees
    }

    /// Number of training rows indexed by this membership structure.
    #[inline]
    pub fn n_train_rows(&self) -> usize {
        self.n_train_rows
    }

    /// Total number of terminal leaves across all logical trees.
    #[inline]
    pub fn total_leaves(&self) -> usize {
        self.leaf_indptr.len().saturating_sub(1)
    }

    /// Total number of stored `(leaf, train_row)` non-zero membership entries.
    #[inline]
    pub fn nnz(&self) -> usize {
        self.train_indices.len()
    }

    /// Returns the number of terminal leaves in logical tree `tree_idx`.
    ///
    /// # Errors
    /// Returns [`ArborError::InvalidData`] if `tree_idx >= self.n_trees()`.
    #[inline]
    pub fn num_leaves_in_tree(&self, tree_idx: usize) -> Result<usize> {
        if tree_idx >= self.n_trees {
            return Err(ArborError::InvalidData {
                context: "ForestLeafMembership::num_leaves_in_tree",
                reason: format!("tree_idx {tree_idx} out of range 0..{}", self.n_trees),
            });
        }
        Ok(self.tree_leaf_offsets[tree_idx + 1] - self.tree_leaf_offsets[tree_idx])
    }

    /// Offset table (`len == n_trees + 1`) mapping `tree_idx` to its slice of `leaf_indptr`.
    #[inline]
    pub fn tree_leaf_offsets(&self) -> &[usize] {
        &self.tree_leaf_offsets
    }

    /// CSR indptr (`len == total_leaves + 1`) indexing into `train_indices` and `leaf_weights`.
    #[inline]
    pub fn leaf_indptr(&self) -> &[usize] {
        &self.leaf_indptr
    }

    /// Flat array of strictly ascending training row IDs per leaf (`len == nnz`).
    #[inline]
    pub fn train_indices(&self) -> &[u32] {
        &self.train_indices
    }

    /// Flat array of strictly positive normalized leaf weights summing to `1.0` per leaf (`len == nnz`).
    #[inline]
    pub fn leaf_weights(&self) -> &[f64] {
        &self.leaf_weights
    }

    /// Returns `(train_indices, leaf_weights)` for `(tree_idx, leaf_id)`.
    ///
    /// # Errors
    /// Returns [`ArborError::InvalidData`] if `tree_idx` or `leaf_id` is out of bounds.
    #[inline]
    pub fn leaf_members(&self, tree_idx: usize, leaf_id: u32) -> Result<(&[u32], &[f64])> {
        if tree_idx >= self.n_trees {
            return Err(ArborError::InvalidData {
                context: "ForestLeafMembership::leaf_members",
                reason: format!("tree_idx {tree_idx} out of range 0..{}", self.n_trees),
            });
        }
        let tree_start = self.tree_leaf_offsets[tree_idx];
        let tree_end = self.tree_leaf_offsets[tree_idx + 1];
        let n_leaves = tree_end - tree_start;
        let lid = leaf_id as usize;
        if lid >= n_leaves {
            return Err(ArborError::InvalidData {
                context: "ForestLeafMembership::leaf_members",
                reason: format!("leaf_id {leaf_id} out of range 0..{n_leaves} for tree {tree_idx}"),
            });
        }
        let g = tree_start + lid;
        let start = self.leaf_indptr[g];
        let end = self.leaf_indptr[g + 1];
        Ok((
            &self.train_indices[start..end],
            &self.leaf_weights[start..end],
        ))
    }

    #[inline]
    fn leaf_members_unchecked(&self, tree_idx: usize, leaf_id: usize) -> (&[u32], &[f64]) {
        let g = self.tree_leaf_offsets[tree_idx] + leaf_id;
        let start = self.leaf_indptr[g];
        let end = self.leaf_indptr[g + 1];
        (
            &self.train_indices[start..end],
            &self.leaf_weights[start..end],
        )
    }
}

/// Sparse CSR matrix of forest kernel weights $\alpha_{q, i} = \alpha_i(x_q)$ of shape
/// `(n_query_rows, n_train_rows)`.
///
/// Every query row has strictly ascending `indices`, strictly positive `values`, and
/// $\sum_i \alpha_{q, i} = 1.0$.
#[derive(Clone, Debug, PartialEq)]
pub struct SparseKernelWeights {
    n_query_rows: usize,
    n_train_rows: usize,
    indptr: Vec<usize>,
    indices: Vec<u32>,
    values: Vec<f64>,
}

impl SparseKernelWeights {
    /// Number of query rows.
    #[inline]
    pub fn n_query_rows(&self) -> usize {
        self.n_query_rows
    }

    /// Number of training columns (`n_train_rows`).
    #[inline]
    pub fn n_train_rows(&self) -> usize {
        self.n_train_rows
    }

    /// Total number of non-zero kernel weights across all query rows.
    #[inline]
    pub fn nnz(&self) -> usize {
        self.indices.len()
    }

    /// CSR row pointer array (`len == n_query_rows + 1`).
    #[inline]
    pub fn indptr(&self) -> &[usize] {
        &self.indptr
    }

    /// CSR column index array (`len == nnz`, strictly ascending per row).
    #[inline]
    pub fn indices(&self) -> &[u32] {
        &self.indices
    }

    /// CSR value array (`len == nnz`, strictly positive, summing to `1.0` per row).
    #[inline]
    pub fn values(&self) -> &[f64] {
        &self.values
    }

    /// Returns `(indices, values)` for query row `query_idx`.
    ///
    /// # Errors
    /// Returns [`ArborError::InvalidData`] if `query_idx >= self.n_query_rows()`.
    #[inline]
    pub fn row(&self, query_idx: usize) -> Result<(&[u32], &[f64])> {
        if query_idx >= self.n_query_rows {
            return Err(ArborError::InvalidData {
                context: "SparseKernelWeights::row",
                reason: format!(
                    "query_idx {query_idx} out of range 0..{}",
                    self.n_query_rows
                ),
            });
        }
        let start = self.indptr[query_idx];
        let end = self.indptr[query_idx + 1];
        Ok((&self.indices[start..end], &self.values[start..end]))
    }

    /// Consumes `self`, returning raw `(indptr, indices, values)` CSR vectors.
    #[inline]
    pub fn into_parts(self) -> (Vec<usize>, Vec<u32>, Vec<f64>) {
        (self.indptr, self.indices, self.values)
    }

    /// Borrows this sparse weight matrix as a zero-copy [`CsrView`].
    ///
    /// # Errors
    /// Propagates any [`ArborError`] from [`CsrView::try_new`] (e.g. if `n_query_rows == 0` or
    /// `n_train_rows == 0`).
    #[inline]
    pub fn as_csr_view(&self) -> Result<CsrView<'_, f64>> {
        CsrView::try_new(
            self.n_query_rows,
            self.n_train_rows,
            &self.indptr,
            &self.indices,
            &self.values,
        )
    }
}

/// Returns [`ArborError::InvalidConfig`] when `leaf_membership` was not enabled during fit.
#[inline]
pub(crate) fn require_leaf_membership(
    membership: Option<&ForestLeafMembership>,
) -> Result<&ForestLeafMembership> {
    membership.ok_or_else(|| ArborError::InvalidConfig {
        field: "leaf_membership",
        reason: "leaf membership was not stored during fit; enable .with_leaf_membership(true)"
            .to_string(),
    })
}

/// Evaluates `tree` down to its dense `leaf_id` assuming the caller already rejected `±inf`.
#[inline]
pub(crate) fn eval_leaf_id_unchecked_inf<F>(
    tree: &FlatTree,
    get_feature: F,
    context: &'static str,
) -> Result<u32>
where
    F: Fn(usize) -> f64,
{
    let nodes = tree.nodes();
    let cat_bitsets = tree.cat_bitsets();
    let mut idx = 0usize;
    loop {
        let node = &nodes[idx];
        if node.is_leaf() {
            return Ok(node.leaf_id());
        }
        let raw_val = get_feature(node.feature as usize);
        let goes_left = if node.is_categorical() {
            if raw_val.is_nan() {
                node.default_left()
            } else {
                let v = canonicalize_f64(raw_val);
                if v.fract() != 0.0 {
                    return Err(ArborError::InvalidData {
                        context,
                        reason: format!(
                            "categorical feature {} requires integer value, got {v}",
                            node.feature
                        ),
                    });
                }
                if v < 0.0 || v > f64::from(u32::MAX) {
                    if node.is_cat_right_bitset() {
                        true
                    } else {
                        node.default_left()
                    }
                } else {
                    let code = v as u32;
                    let word_idx = (code >> 6) as usize;
                    let words = usize::from(node.cat_bitset_words);
                    if node.is_cat_right_bitset() {
                        let in_right = word_idx < words
                            && bitset_contains(
                                &cat_bitsets[node.cat_bitset_offset as usize
                                    ..node.cat_bitset_offset as usize + words],
                                code as usize,
                            );
                        !in_right
                    } else if word_idx >= words {
                        node.default_left()
                    } else {
                        bitset_contains(
                            &cat_bitsets[node.cat_bitset_offset as usize
                                ..node.cat_bitset_offset as usize + words],
                            code as usize,
                        )
                    }
                }
            }
        } else {
            let is_missing = raw_val.is_nan()
                || (node.is_zero_as_missing()
                    && raw_val.abs() <= arborsum_core::TreeNode::LGB_ZERO_THRESHOLD);
            if is_missing {
                node.default_left()
            } else if node.is_strict_lt() {
                raw_val < node.threshold()
            } else {
                raw_val <= node.threshold()
            }
        };
        idx = if goes_left {
            node.left_child as usize
        } else {
            node.right_child() as usize
        };
    }
}

/// Evaluates a single row's dense forest kernel weight vector into `out` (`len == n_train_rows`)
/// with zero heap allocations.
pub(crate) fn eval_kernel_weights_row_into<T: FloatElement>(
    ensemble: &TreeEnsemble,
    trees_stride: usize,
    membership: Option<&ForestLeafMembership>,
    row: &[T],
    out: &mut [f64],
    context: &'static str,
) -> Result<()> {
    let mem = require_leaf_membership(membership)?;
    validate_slice_no_inf(row, ensemble.n_features(), context)?;
    if out.len() != mem.n_train_rows() {
        return Err(ArborError::ShapeMismatch {
            context,
            expected: mem.n_train_rows(),
            actual: out.len(),
        });
    }
    out.fill(0.0);
    let n_trees = mem.n_trees();
    let trees = ensemble
        .flat_trees()
        .ok_or_else(|| ArborError::InvalidData {
            context,
            reason: "ForestLeafMembership requires a FlatTree ensemble".to_string(),
        })?;
    for t in 0..n_trees {
        let lid =
            eval_leaf_id_unchecked_inf(&trees[t * trees_stride], |f| row[f].to_f64(), context)?
                as usize;
        let (rows, weights) = mem.leaf_members_unchecked(t, lid);
        for (&r, &w) in rows.iter().zip(weights.iter()) {
            out[r as usize] += w;
        }
    }
    let denom = n_trees as f64;
    for v in out.iter_mut() {
        if *v != 0.0 {
            *v /= denom;
        }
    }
    Ok(())
}

struct ChunkCsr {
    row_lengths: Vec<usize>,
    indices: Vec<u32>,
    values: Vec<f64>,
}

fn eval_kernel_weights_chunk(
    ensemble: &TreeEnsemble,
    trees_stride: usize,
    mem: &ForestLeafMembership,
    view: RowBlockView<'_>,
    r0: usize,
    chunk_rows: usize,
    context: &'static str,
) -> Result<ChunkCsr> {
    let n_trees = mem.n_trees();
    let n_train = mem.n_train_rows();
    let trees = ensemble
        .flat_trees()
        .ok_or_else(|| ArborError::InvalidData {
            context,
            reason: "ForestLeafMembership requires a FlatTree ensemble".to_string(),
        })?;
    let denom = n_trees as f64;

    let mut acc = vec![0.0_f64; n_train];
    let mut seen = vec![0u8; n_train];
    let mut touched: Vec<u32> = Vec::new();
    let mut row_lengths = Vec::with_capacity(chunk_rows);
    let mut indices = Vec::new();
    let mut values = Vec::new();

    macro_rules! process_query_row {
        ($get_feat:expr) => {{
            for t in 0..n_trees {
                let lid = eval_leaf_id_unchecked_inf(&trees[t * trees_stride], $get_feat, context)?
                    as usize;
                let (rows, weights) = mem.leaf_members_unchecked(t, lid);
                for (&i, &w) in rows.iter().zip(weights.iter()) {
                    let iu = i as usize;
                    if seen[iu] == 0 {
                        seen[iu] = 1;
                        touched.push(i);
                    }
                    acc[iu] += w;
                }
            }
            touched.sort_unstable();
            row_lengths.push(touched.len());
            for &i in &touched {
                let iu = i as usize;
                indices.push(i);
                values.push(acc[iu] / denom);
                acc[iu] = 0.0;
                seen[iu] = 0;
            }
            touched.clear();
        }};
    }

    match view {
        RowBlockView::RowMajorF32(v) => {
            let n_cols = v.n_cols();
            let data = v.data();
            for local_r in 0..chunk_rows {
                let r = r0 + local_r;
                let row = &data[r * n_cols..(r + 1) * n_cols];
                process_query_row!(|f| f64::from(row[f]));
            }
        }
        RowBlockView::RowMajorF64(v) => {
            let n_cols = v.n_cols();
            let data = v.data();
            for local_r in 0..chunk_rows {
                let r = r0 + local_r;
                let row = &data[r * n_cols..(r + 1) * n_cols];
                process_query_row!(|f| row[f]);
            }
        }
        RowBlockView::ColMajorF32(v) => {
            for local_r in 0..chunk_rows {
                let r = r0 + local_r;
                process_query_row!(|f| v.get(r, f).map_or(0.0, FloatElement::to_f64));
            }
        }
        RowBlockView::ColMajorF64(v) => {
            for local_r in 0..chunk_rows {
                let r = r0 + local_r;
                process_query_row!(|f| v.get(r, f).unwrap_or(0.0));
            }
        }
        RowBlockView::CsrF32(v) => {
            for local_r in 0..chunk_rows {
                let r = r0 + local_r;
                let (cols, vals) = v.row(r)?;
                process_query_row!(|f| match cols.binary_search(&(f as u32)) {
                    Ok(pos) => f64::from(vals[pos]),
                    Err(_) => 0.0,
                });
            }
        }
        RowBlockView::CsrF64(v) => {
            for local_r in 0..chunk_rows {
                let r = r0 + local_r;
                let (cols, vals) = v.row(r)?;
                process_query_row!(|f| match cols.binary_search(&(f as u32)) {
                    Ok(pos) => vals[pos],
                    Err(_) => 0.0,
                });
            }
        }
    }

    Ok(ChunkCsr {
        row_lengths,
        indices,
        values,
    })
}

/// Evaluates sparse batch forest kernel weights over any [`RowBlockView`] using per-worker SPA
/// buffers (`pool == None` runs pool-free sequentially on the calling thread; `0`-ULP
/// `1T == NT == seq`).
pub(crate) fn eval_kernel_weights_block(
    ensemble: &TreeEnsemble,
    trees_stride: usize,
    membership: Option<&ForestLeafMembership>,
    view: RowBlockView<'_>,
    pool: Option<&ThreadPool>,
    context: &'static str,
) -> Result<SparseKernelWeights> {
    let mem = require_leaf_membership(membership)?;
    if view.n_cols() != ensemble.n_features() {
        return Err(ArborError::ShapeMismatch {
            context,
            expected: ensemble.n_features(),
            actual: view.n_cols(),
        });
    }
    validate_row_block_no_inf(view, pool, context)?;

    let n_query = view.n_rows();
    let n_train = mem.n_train_rows();
    if n_query == 0 {
        return Ok(SparseKernelWeights {
            n_query_rows: 0,
            n_train_rows: n_train,
            indptr: vec![0usize],
            indices: Vec::new(),
            values: Vec::new(),
        });
    }

    let n_parts = match pool {
        Some(p)
            if p.num_threads() > 1
                && n_query.saturating_mul(mem.n_trees()) >= PARALLEL_KERNEL_MIN_WORK =>
        {
            p.num_threads().min(n_query).min(MAX_KERNEL_WORKERS)
        }
        _ => 1,
    };

    if n_parts <= 1 {
        let chunk =
            eval_kernel_weights_chunk(ensemble, trees_stride, mem, view, 0, n_query, context)?;
        let mut indptr = Vec::with_capacity(n_query + 1);
        indptr.push(0usize);
        let mut cursor = 0usize;
        for len in chunk.row_lengths {
            cursor += len;
            indptr.push(cursor);
        }
        return Ok(SparseKernelWeights {
            n_query_rows: n_query,
            n_train_rows: n_train,
            indptr,
            indices: chunk.indices,
            values: chunk.values,
        });
    }

    let pool = pool.expect("n_parts > 1 requires Some(pool)");
    let chunk_slots: [CacheLineAligned<Mutex<Option<Result<ChunkCsr>>>>; MAX_KERNEL_WORKERS] =
        [const { CacheLineAligned::new(Mutex::new(None)) }; MAX_KERNEL_WORKERS];
    let base = n_query / n_parts;
    let rem = n_query % n_parts;

    pool.broadcast(|tid, _| {
        if tid < n_parts {
            let r0 = tid * base + tid.min(rem);
            let len = base + usize::from(tid < rem);
            let res =
                eval_kernel_weights_chunk(ensemble, trees_stride, mem, view, r0, len, context);
            *chunk_slots[tid]
                .lock()
                .unwrap_or_else(std::sync::PoisonError::into_inner) = Some(res);
        }
    });

    let mut chunks = Vec::with_capacity(n_parts);
    let mut total_nnz = 0usize;
    for slot in chunk_slots.iter().take(n_parts) {
        let res = slot
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .take()
            .ok_or_else(|| ArborError::InvalidData {
                context,
                reason: "missing parallel kernel weight chunk".to_string(),
            })?;
        let chunk = res?;
        total_nnz += chunk.indices.len();
        chunks.push(chunk);
    }

    let mut indptr = Vec::with_capacity(n_query + 1);
    indptr.push(0usize);
    let mut indices = Vec::with_capacity(total_nnz);
    let mut values = Vec::with_capacity(total_nnz);
    let mut cursor = 0usize;
    for chunk in chunks {
        for len in chunk.row_lengths {
            cursor += len;
            indptr.push(cursor);
        }
        indices.extend_from_slice(&chunk.indices);
        values.extend_from_slice(&chunk.values);
    }

    Ok(SparseKernelWeights {
        n_query_rows: n_query,
        n_train_rows: n_train,
        indptr,
        indices,
        values,
    })
}
