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

use core::sync::atomic::{AtomicUsize, Ordering as AtomicOrdering};
use std::sync::Mutex;

use arborsum_core::{
    ArborError, CacheLineAligned, CsrView, FlatTree, FloatElement, PerThreadScratch, Result,
    RowBlockView, RowMajorView, ThreadPool, TreeEnsemble, canonicalize_f64, check_slice_shape,
    validate_row_block_no_inf, validate_slice_no_inf,
};

use crate::impurity::bitset_contains;

/// Maximum stack-allocated worker slots for parallel batch sparse kernel weight evaluation.
const MAX_KERNEL_WORKERS: usize = 64;

/// Minimum `(query_rows * trees)` work before parallelizing batch kernel weight evaluation.
pub(crate) const PARALLEL_KERNEL_MIN_WORK: usize = 1_024;

/// Stack scratch capacity (`16 KiB` per worker) for zero-allocation weighted quantile evaluation.
const STACK_QUANTILE_ROW_CAP: usize = 1_024;

/// Minimum total CSR non-zeros before parallelizing weighted quantile evaluation over `ThreadPool`.
const PARALLEL_QUANTILE_MIN_NNZ: usize = 4_096;

/// Stack-allocated per-worker mutable chunk slot for parallel weighted quantile evaluation.
type QuantileChunkSlot<'a> = CacheLineAligned<Mutex<Option<(usize, usize, &'a mut [f64])>>>;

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
    /// Creates a valid 0-query [`SparseKernelWeights`] (`indptr == [0]`) for `n_train_rows`.
    #[inline]
    pub fn empty(n_train_rows: usize) -> Self {
        Self {
            n_query_rows: 0,
            n_train_rows,
            indptr: vec![0usize],
            indices: Vec::new(),
            values: Vec::new(),
        }
    }

    /// Pre-allocates CSR buffers for up to `max_query_rows` and `max_nnz` non-zeros (`indptr == [0]`).
    #[inline]
    pub fn with_capacity(max_query_rows: usize, max_nnz: usize, n_train_rows: usize) -> Self {
        let mut indptr = Vec::with_capacity(max_query_rows.saturating_add(1));
        indptr.push(0usize);
        Self {
            n_query_rows: 0,
            n_train_rows,
            indptr,
            indices: Vec::with_capacity(max_nnz),
            values: Vec::with_capacity(max_nnz),
        }
    }

    /// Resets to 0 query rows (`indptr == [0]`, `nnz == 0`) while retaining allocated capacities.
    #[inline]
    pub fn clear(&mut self) {
        self.n_query_rows = 0;
        self.indptr.clear();
        self.indptr.push(0usize);
        self.indices.clear();
        self.values.clear();
    }

    /// Constructs a validated [`SparseKernelWeights`] directly from raw CSR buffers.
    ///
    /// Validates `indptr.len() == n_query_rows + 1`, monotone `indptr` ending at `indices.len()`,
    /// `indices.len() == values.len()`, strictly ascending in-bounds column indices per row, and
    /// finite non-negative weights.
    ///
    /// # Errors
    /// Returns [`ArborError`] if any CSR structural or numerical invariant is violated.
    pub fn try_new(
        n_query_rows: usize,
        n_train_rows: usize,
        indptr: Vec<usize>,
        indices: Vec<u32>,
        values: Vec<f64>,
    ) -> Result<Self> {
        const CTX: &str = "SparseKernelWeights::try_new";
        if indptr.len() != n_query_rows.saturating_add(1) {
            return Err(ArborError::ShapeMismatch {
                context: CTX,
                expected: n_query_rows.saturating_add(1),
                actual: indptr.len(),
            });
        }
        if indices.len() != values.len() {
            return Err(ArborError::ShapeMismatch {
                context: CTX,
                expected: indices.len(),
                actual: values.len(),
            });
        }
        if indptr[0] != 0 || indptr[n_query_rows] != indices.len() {
            return Err(ArborError::InvalidData {
                context: CTX,
                reason: format!(
                    "indptr endpoints must be 0 and {} (got {} and {})",
                    indices.len(),
                    indptr[0],
                    indptr[n_query_rows]
                ),
            });
        }
        for q in 0..n_query_rows {
            let start = indptr[q];
            let end = indptr[q + 1];
            if end < start || end > indices.len() {
                return Err(ArborError::InvalidData {
                    context: CTX,
                    reason: format!(
                        "non-monotone or out-of-bounds indptr at row {q}: {start}..{end}"
                    ),
                });
            }
            let mut prev_col: Option<u32> = None;
            for pos in start..end {
                let col = indices[pos];
                if (col as usize) >= n_train_rows {
                    return Err(ArborError::InvalidData {
                        context: CTX,
                        reason: format!(
                            "column index {col} at row {q} out of bounds for n_train_rows={n_train_rows}"
                        ),
                    });
                }
                if let Some(prev) = prev_col
                    && col <= prev
                {
                    return Err(ArborError::InvalidData {
                        context: CTX,
                        reason: format!(
                            "column indices in row {q} must be strictly ascending ({prev} followed by {col})"
                        ),
                    });
                }
                prev_col = Some(col);
                let w = values[pos];
                if !w.is_finite() {
                    return Err(ArborError::InvalidFloat {
                        context: CTX,
                        index: pos,
                        value: w,
                    });
                }
                if w < 0.0 {
                    return Err(ArborError::InvalidData {
                        context: CTX,
                        reason: format!("negative kernel weight {w} at row {q}, pos {pos}"),
                    });
                }
            }
        }
        Ok(Self {
            n_query_rows,
            n_train_rows,
            indptr,
            indices,
            values,
        })
    }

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

    /// Returns the maximum non-zero count across all query rows.
    #[inline]
    pub fn max_row_nnz(&self) -> usize {
        let mut max_nnz = 0usize;
        for q in 0..self.n_query_rows {
            let len = self.indptr[q + 1] - self.indptr[q];
            if len > max_nnz {
                max_nnz = len;
            }
        }
        max_nnz
    }

    /// Evaluates weighted order-statistic quantiles sequentially into row-major `out` of shape
    /// `[n_query_rows, alphas.len()]` with zero heap allocations whenever `max_row_nnz <= 1024`.
    ///
    /// For each query row $q$ with positive-weight entries $\{(i_j, w_j)\}$ and finite training
    /// targets $y$, collapses duplicate $y$ values into strictly ascending values
    /// $v_0 < \dots < v_{u-1}$ with aggregated weights $W_k > 0$ and total weight
    /// $W_{\text{tot}} = \sum_k W_k$ (via Neumaier compensated summation), returning
    /// $Q_q(\alpha) = \min \{ v_k : \sum_{r=0}^k W_r \ge \alpha \cdot W_{\text{tot}} \}$ for
    /// every $\alpha \in \text{alphas}$ (sorted or arbitrary order).
    ///
    /// # Errors
    /// Fails closed on shape mismatch, empty or out-of-`(0, 1)` `alphas`, non-finite `y`,
    /// negative/non-finite weights, or any query row with zero positive total weight.
    pub fn weighted_quantiles_seq_into(
        &self,
        y: &[f64],
        alphas: &[f64],
        out: &mut [f64],
    ) -> Result<()> {
        const CTX: &str = "SparseKernelWeights::weighted_quantiles_seq_into";
        let alphas_sorted = validate_weighted_quantile_inputs(self, y, alphas, out.len(), CTX)?;
        if self.n_query_rows == 0 {
            return Ok(());
        }
        let max_nnz = self.max_row_nnz();
        if max_nnz <= STACK_QUANTILE_ROW_CAP {
            let mut stack_buf = [(0.0_f64, 0.0_f64); STACK_QUANTILE_ROW_CAP];
            eval_weighted_quantiles_chunk(
                self,
                0,
                self.n_query_rows,
                y,
                alphas,
                alphas_sorted,
                out,
                &mut stack_buf[..max_nnz.max(1)],
                CTX,
            )
        } else {
            let mut heap_buf = vec![(0.0_f64, 0.0_f64); max_nnz];
            eval_weighted_quantiles_chunk(
                self,
                0,
                self.n_query_rows,
                y,
                alphas,
                alphas_sorted,
                out,
                &mut heap_buf,
                CTX,
            )
        }
    }

    /// Evaluates weighted order-statistic quantiles in parallel over `pool` into row-major `out`
    /// of shape `[n_query_rows, alphas.len()]`, guaranteed `0`-ULP bit-identical to
    /// [`Self::weighted_quantiles_seq_into`].
    ///
    /// Executes with zero heap allocations whenever `max_row_nnz <= 1024`. For guaranteed zero
    /// heap allocations on arbitrarily wide CSR rows (`max_row_nnz > 1024`), use
    /// [`Self::weighted_quantiles_into_with_workspace`].
    ///
    /// # Errors
    /// Fails closed on shape mismatch, empty or out-of-`(0, 1)` `alphas`, non-finite `y`,
    /// negative/non-finite weights, or any query row with zero positive total weight.
    pub fn weighted_quantiles_into(
        &self,
        y: &[f64],
        alphas: &[f64],
        out: &mut [f64],
        pool: &ThreadPool,
    ) -> Result<()> {
        const CTX: &str = "SparseKernelWeights::weighted_quantiles_into";
        let alphas_sorted = validate_weighted_quantile_inputs(self, y, alphas, out.len(), CTX)?;
        if self.n_query_rows == 0 {
            return Ok(());
        }
        let n_q = self.n_query_rows;
        let q_cols = alphas.len();
        let n_parts = if pool.num_threads() > 1
            && self.nnz().saturating_mul(q_cols.max(1)) >= PARALLEL_QUANTILE_MIN_NNZ
        {
            pool.num_threads().min(n_q).min(MAX_KERNEL_WORKERS)
        } else {
            1
        };

        if n_parts <= 1 {
            return self.weighted_quantiles_seq_into(y, alphas, out);
        }

        let max_nnz = self.max_row_nnz();
        let chunk_slots: [QuantileChunkSlot<'_>; MAX_KERNEL_WORKERS] =
            [const { CacheLineAligned::new(Mutex::new(None)) }; MAX_KERNEL_WORKERS];
        let err_slots: [CacheLineAligned<Mutex<Option<ArborError>>>; MAX_KERNEL_WORKERS] =
            [const { CacheLineAligned::new(Mutex::new(None)) }; MAX_KERNEL_WORKERS];

        let base = n_q / n_parts;
        let rem = n_q % n_parts;
        let mut rest_out = out;
        let mut r0 = 0usize;
        for (tid, slot) in chunk_slots.iter().enumerate().take(n_parts) {
            let len = base + usize::from(tid < rem);
            let (my_out, tail) = rest_out.split_at_mut(len * q_cols);
            rest_out = tail;
            *slot
                .lock()
                .unwrap_or_else(std::sync::PoisonError::into_inner) = Some((r0, len, my_out));
            r0 += len;
        }

        pool.broadcast_up_to(n_parts, |tid, _| {
            let taken = chunk_slots[tid]
                .lock()
                .unwrap_or_else(std::sync::PoisonError::into_inner)
                .take();
            if let Some((start_q, chunk_q, my_out)) = taken {
                let res = if max_nnz <= STACK_QUANTILE_ROW_CAP {
                    let mut stack_buf = [(0.0_f64, 0.0_f64); STACK_QUANTILE_ROW_CAP];
                    eval_weighted_quantiles_chunk(
                        self,
                        start_q,
                        chunk_q,
                        y,
                        alphas,
                        alphas_sorted,
                        my_out,
                        &mut stack_buf[..max_nnz.max(1)],
                        CTX,
                    )
                } else {
                    let mut heap_buf = vec![(0.0_f64, 0.0_f64); max_nnz];
                    eval_weighted_quantiles_chunk(
                        self,
                        start_q,
                        chunk_q,
                        y,
                        alphas,
                        alphas_sorted,
                        my_out,
                        &mut heap_buf,
                        CTX,
                    )
                };
                if let Err(e) = res {
                    *err_slots[tid]
                        .lock()
                        .unwrap_or_else(std::sync::PoisonError::into_inner) = Some(e);
                }
            }
        });

        for slot in err_slots.iter().take(n_parts) {
            if let Some(err) = slot
                .lock()
                .unwrap_or_else(std::sync::PoisonError::into_inner)
                .take()
            {
                return Err(err);
            }
        }
        Ok(())
    }

    /// Evaluates weighted order-statistic quantiles sequentially using a pre-allocated
    /// [`WeightedQuantileWorkspace`], guaranteeing strictly zero heap allocations for any row width.
    ///
    /// # Errors
    /// Fails closed on validation errors or if `workspace.max_row_nnz() < self.max_row_nnz()`.
    pub fn weighted_quantiles_seq_into_with_workspace(
        &self,
        y: &[f64],
        alphas: &[f64],
        out: &mut [f64],
        workspace: &mut WeightedQuantileWorkspace,
    ) -> Result<()> {
        const CTX: &str = "SparseKernelWeights::weighted_quantiles_seq_into_with_workspace";
        let alphas_sorted = validate_weighted_quantile_inputs(self, y, alphas, out.len(), CTX)?;
        if self.n_query_rows == 0 {
            return Ok(());
        }
        let max_nnz = self.max_row_nnz();
        if max_nnz > workspace.max_row_nnz {
            return Err(ArborError::InvalidData {
                context: CTX,
                reason: format!(
                    "row nnz {max_nnz} exceeds pre-allocated WeightedQuantileWorkspace capacity {}",
                    workspace.max_row_nnz
                ),
            });
        }
        let buf = workspace
            .workers
            .iter_mut()
            .next()
            .ok_or_else(|| ArborError::InvalidData {
                context: CTX,
                reason: "WeightedQuantileWorkspace has zero worker slots".to_string(),
            })?;
        eval_weighted_quantiles_chunk(
            self,
            0,
            self.n_query_rows,
            y,
            alphas,
            alphas_sorted,
            out,
            &mut buf[..max_nnz.max(1)],
            CTX,
        )
    }

    /// Evaluates weighted order-statistic quantiles in parallel over `pool` using a pre-allocated
    /// [`WeightedQuantileWorkspace`], guaranteeing strictly zero heap allocations for any row width.
    ///
    /// # Errors
    /// Fails closed on validation errors or if workspace capacity/thread count is insufficient.
    pub fn weighted_quantiles_into_with_workspace(
        &self,
        y: &[f64],
        alphas: &[f64],
        out: &mut [f64],
        workspace: &mut WeightedQuantileWorkspace,
        pool: &ThreadPool,
    ) -> Result<()> {
        const CTX: &str = "SparseKernelWeights::weighted_quantiles_into_with_workspace";
        let alphas_sorted = validate_weighted_quantile_inputs(self, y, alphas, out.len(), CTX)?;
        if self.n_query_rows == 0 {
            return Ok(());
        }
        let max_nnz = self.max_row_nnz();
        if max_nnz > workspace.max_row_nnz {
            return Err(ArborError::InvalidData {
                context: CTX,
                reason: format!(
                    "row nnz {max_nnz} exceeds pre-allocated WeightedQuantileWorkspace capacity {}",
                    workspace.max_row_nnz
                ),
            });
        }
        let n_q = self.n_query_rows;
        let q_cols = alphas.len();
        let n_parts = if pool.num_threads() > 1
            && self.nnz().saturating_mul(q_cols.max(1)) >= PARALLEL_QUANTILE_MIN_NNZ
        {
            pool.num_threads()
                .min(workspace.workers.num_threads())
                .min(n_q)
                .min(MAX_KERNEL_WORKERS)
        } else {
            1
        };
        if n_parts <= 1 {
            return self.weighted_quantiles_seq_into_with_workspace(y, alphas, out, workspace);
        }

        let chunk_slots: [QuantileChunkSlot<'_>; MAX_KERNEL_WORKERS] =
            [const { CacheLineAligned::new(Mutex::new(None)) }; MAX_KERNEL_WORKERS];
        let err_slots: [CacheLineAligned<Mutex<Option<ArborError>>>; MAX_KERNEL_WORKERS] =
            [const { CacheLineAligned::new(Mutex::new(None)) }; MAX_KERNEL_WORKERS];

        let base = n_q / n_parts;
        let rem = n_q % n_parts;
        let mut rest_out = out;
        let mut r0 = 0usize;
        for (tid, slot) in chunk_slots.iter().enumerate().take(n_parts) {
            let len = base + usize::from(tid < rem);
            let (my_out, tail) = rest_out.split_at_mut(len * q_cols);
            rest_out = tail;
            *slot
                .lock()
                .unwrap_or_else(std::sync::PoisonError::into_inner) = Some((r0, len, my_out));
            r0 += len;
        }

        workspace
            .workers
            .for_each_dynamic(pool, n_parts, 1, |_tid, buf, part_range| {
                for pid in part_range {
                    let taken = chunk_slots[pid]
                        .lock()
                        .unwrap_or_else(std::sync::PoisonError::into_inner)
                        .take();
                    if let Some((start_q, chunk_q, my_out)) = taken
                        && let Err(e) = eval_weighted_quantiles_chunk(
                            self,
                            start_q,
                            chunk_q,
                            y,
                            alphas,
                            alphas_sorted,
                            my_out,
                            &mut buf[..max_nnz.max(1)],
                            CTX,
                        )
                    {
                        *err_slots[pid]
                            .lock()
                            .unwrap_or_else(std::sync::PoisonError::into_inner) = Some(e);
                    }
                }
            })?;

        for slot in err_slots.iter().take(n_parts) {
            if let Some(err) = slot
                .lock()
                .unwrap_or_else(std::sync::PoisonError::into_inner)
                .take()
            {
                return Err(err);
            }
        }
        Ok(())
    }

    /// Allocating sequential convenience wrapper returning row-major `[n_query_rows, alphas.len()]`.
    ///
    /// # Errors
    /// Propagates any validation or numerical error from [`Self::weighted_quantiles_seq_into`].
    pub fn weighted_quantiles(&self, y: &[f64], alphas: &[f64]) -> Result<Vec<f64>> {
        let len =
            self.n_query_rows
                .checked_mul(alphas.len())
                .ok_or_else(|| ArborError::InvalidData {
                    context: "SparseKernelWeights::weighted_quantiles",
                    reason: "output buffer length overflowed usize".to_string(),
                })?;
        let mut out = vec![0.0_f64; len];
        self.weighted_quantiles_seq_into(y, alphas, &mut out)?;
        Ok(out)
    }

    /// Allocating parallel convenience wrapper returning row-major `[n_query_rows, alphas.len()]`.
    ///
    /// # Errors
    /// Propagates any validation or numerical error from [`Self::weighted_quantiles_into`].
    pub fn weighted_quantiles_with_pool(
        &self,
        y: &[f64],
        alphas: &[f64],
        pool: &ThreadPool,
    ) -> Result<Vec<f64>> {
        let len =
            self.n_query_rows
                .checked_mul(alphas.len())
                .ok_or_else(|| ArborError::InvalidData {
                    context: "SparseKernelWeights::weighted_quantiles_with_pool",
                    reason: "output buffer length overflowed usize".to_string(),
                })?;
        let mut out = vec![0.0_f64; len];
        self.weighted_quantiles_into(y, alphas, &mut out, pool)?;
        Ok(out)
    }
}

/// Reusable pre-allocated per-worker scratch workspace for guaranteed zero-allocation
/// [`SparseKernelWeights::weighted_quantiles_seq_into_with_workspace`] and
/// [`SparseKernelWeights::weighted_quantiles_into_with_workspace`] on arbitrarily wide CSR rows.
pub struct WeightedQuantileWorkspace {
    max_row_nnz: usize,
    workers: PerThreadScratch<Vec<(f64, f64)>>,
}

impl core::fmt::Debug for WeightedQuantileWorkspace {
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        f.debug_struct("WeightedQuantileWorkspace")
            .field("max_row_nnz", &self.max_row_nnz)
            .field("num_threads", &self.workers.num_threads())
            .finish()
    }
}

impl WeightedQuantileWorkspace {
    /// Pre-allocates per-worker `(value, weight)` sort buffers for up to `max_row_nnz` entries
    /// per CSR row across `max_threads` worker threads.
    ///
    /// # Errors
    /// Returns [`ArborError::InvalidConfig`] if `max_threads == 0`.
    pub fn try_new(max_row_nnz: usize, max_threads: usize) -> Result<Self> {
        if max_threads == 0 {
            return Err(ArborError::InvalidConfig {
                field: "max_threads",
                reason: "must be >= 1, got 0".to_string(),
            });
        }
        let cap = max_row_nnz.max(1);
        let workers =
            PerThreadScratch::try_new_with(max_threads, |_| vec![(0.0_f64, 0.0_f64); cap])?;
        Ok(Self {
            max_row_nnz: cap,
            workers,
        })
    }

    /// Pre-allocated maximum CSR row non-zero capacity supported without reallocation.
    #[inline]
    pub fn max_row_nnz(&self) -> usize {
        self.max_row_nnz
    }
}

fn validate_weighted_quantile_inputs(
    kw: &SparseKernelWeights,
    y: &[f64],
    alphas: &[f64],
    out_len: usize,
    context: &'static str,
) -> Result<bool> {
    if y.len() != kw.n_train_rows {
        return Err(ArborError::ShapeMismatch {
            context,
            expected: kw.n_train_rows,
            actual: y.len(),
        });
    }
    for (idx, &yi) in y.iter().enumerate() {
        if !yi.is_finite() {
            return Err(ArborError::InvalidFloat {
                context,
                index: idx,
                value: yi,
            });
        }
    }
    if alphas.is_empty() {
        return Err(ArborError::InvalidConfig {
            field: "alphas",
            reason: "must be non-empty".to_string(),
        });
    }
    let mut is_sorted = true;
    let mut prev_a = 0.0_f64;
    for (idx, &a) in alphas.iter().enumerate() {
        if !a.is_finite() || a <= 0.0 || a >= 1.0 {
            return Err(ArborError::InvalidConfig {
                field: "alphas",
                reason: format!("alphas[{idx}] must be finite and strictly in (0, 1), got {a}"),
            });
        }
        if idx > 0 && a < prev_a {
            is_sorted = false;
        }
        prev_a = a;
    }
    check_slice_shape(context, out_len, kw.n_query_rows, alphas.len())?;
    Ok(is_sorted)
}

#[allow(clippy::too_many_arguments)]
fn eval_weighted_quantiles_chunk(
    kw: &SparseKernelWeights,
    start_q: usize,
    chunk_q: usize,
    y: &[f64],
    alphas: &[f64],
    alphas_sorted: bool,
    out: &mut [f64],
    pairs: &mut [(f64, f64)],
    context: &'static str,
) -> Result<()> {
    let q_cols = alphas.len();
    for local_q in 0..chunk_q {
        let q = start_q + local_q;
        let row_start = kw.indptr[q];
        let row_end = kw.indptr[q + 1];
        let row_cols = &kw.indices[row_start..row_end];
        let row_vals = &kw.values[row_start..row_end];

        let mut m = 0usize;
        let mut max_w = 0.0_f64;
        for (pos, (&col, &w)) in row_cols.iter().zip(row_vals.iter()).enumerate() {
            if !w.is_finite() {
                return Err(ArborError::InvalidFloat {
                    context,
                    index: row_start + pos,
                    value: w,
                });
            }
            if w < 0.0 {
                return Err(ArborError::InvalidData {
                    context,
                    reason: format!("negative weight {w} in row {q}"),
                });
            }
            if w > 0.0 {
                let yi = canonicalize_f64(y[col as usize]);
                pairs[m] = (yi, w);
                m += 1;
                if w > max_w {
                    max_w = w;
                }
            }
        }
        if m == 0 || max_w <= 0.0 {
            return Err(ArborError::InvalidData {
                context,
                reason: format!("query row {q} has zero positive total weight"),
            });
        }

        // Rescale extreme exponents outside [1e-150, 1e150] so summation cannot overflow or
        // underflow to subnormal zero; standard scales including 1e-50..1e13 stay exact.
        if max_w > 1.0e150 || max_w < 1.0e-150 {
            let inv_max = 1.0 / max_w;
            for p in &mut pairs[..m] {
                p.1 *= inv_max;
            }
        }

        pairs[..m].sort_unstable_by(|a, b| a.0.total_cmp(&b.0));

        // Collapse duplicate y values and compute Neumaier compensated cumulative weights in place.
        let mut u = 0usize;
        let mut cum_sum = 0.0_f64;
        let mut cum_comp = 0.0_f64;
        let mut prev_c = 0.0_f64;
        let mut i = 0usize;
        while i < m {
            let val = pairs[i].0;
            let mut run_sum = pairs[i].1;
            let mut run_comp = 0.0_f64;
            let mut j = i + 1;
            while j < m && pairs[j].0 == val {
                let wj = pairs[j].1;
                let t = run_sum + wj;
                if run_sum.abs() >= wj.abs() {
                    run_comp += (run_sum - t) + wj;
                } else {
                    run_comp += (wj - t) + run_sum;
                }
                run_sum = t;
                j += 1;
            }
            let w_unique = run_sum + run_comp;
            let t = cum_sum + w_unique;
            if cum_sum.abs() >= w_unique.abs() {
                cum_comp += (cum_sum - t) + w_unique;
            } else {
                cum_comp += (w_unique - t) + cum_sum;
            }
            cum_sum = t;
            let c_k = (cum_sum + cum_comp).max(prev_c);
            prev_c = c_k;
            pairs[u] = (val, c_k);
            u += 1;
            i = j;
        }

        let w_tot = pairs[u - 1].1;
        if !w_tot.is_finite() || w_tot <= 0.0 {
            return Err(ArborError::InvalidData {
                context,
                reason: format!("query row {q} produced invalid total weight {w_tot}"),
            });
        }

        let row_out = &mut out[local_q * q_cols..(local_q + 1) * q_cols];
        if alphas_sorted {
            let mut k = 0usize;
            for (ai, &alpha) in alphas.iter().enumerate() {
                let target = alpha * w_tot;
                while k + 1 < u && pairs[k].1 < target {
                    k += 1;
                }
                row_out[ai] = pairs[k].0;
            }
        } else {
            let unique_slice = &pairs[..u];
            for (ai, &alpha) in alphas.iter().enumerate() {
                let target = alpha * w_tot;
                let idx = unique_slice.partition_point(|&(_, c)| c < target);
                row_out[ai] = unique_slice[idx.min(u - 1)].0;
            }
        }
    }
    Ok(())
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

/// Minimum total CSR non-zeros before parallelizing Pass-2 CSR copy & chunk deallocation.
const PARALLEL_CSR_COPY_MIN_NNZ: usize = 8_192;

/// Combined staging-element budget (`4M * 12 B = 48 MiB`) below which every worker slot is
/// equalized to full `total_nnz` (or worst-case `max_query_rows * max_row_nnz_bound`) so
/// arbitrary dynamic work-stealing skew can never trigger `alloc`/`realloc` post-warmup.
const MAX_EQUALIZED_STAGE_ELEMS_TOTAL: usize = 4_194_304;

/// Routes `b_len` query rows starting at `r0` into row-major `leaf_ids[..b_len * n_trees]`.
///
/// For dense row-major inputs with `trees_stride == 1`, delegates to `arborsum-core`'s 8-wide
/// SIMD `predict_leaf_matrix_seq_into` on a zero-copy sub-view so every worker stays L1d-hot
/// while preserving outer dynamic work-stealing across heterogeneous P/E cores.
#[allow(clippy::too_many_arguments)]
fn route_block_leaves(
    ensemble: &TreeEnsemble,
    trees: &[FlatTree],
    trees_stride: usize,
    n_trees: usize,
    view: RowBlockView<'_>,
    r0: usize,
    b_len: usize,
    leaf_ids: &mut [u32],
    context: &'static str,
) -> Result<()> {
    if trees_stride == 1 && ensemble.num_trees() == n_trees {
        match view {
            RowBlockView::RowMajorF32(v) => {
                let n_cols = v.n_cols();
                let sub = RowMajorView::try_new(
                    &v.data()[r0 * n_cols..(r0 + b_len) * n_cols],
                    b_len,
                    n_cols,
                )?;
                return ensemble.predict_leaf_matrix_seq_into(
                    RowBlockView::RowMajorF32(sub),
                    &mut leaf_ids[..b_len * n_trees],
                );
            }
            RowBlockView::RowMajorF64(v) => {
                let n_cols = v.n_cols();
                let sub = RowMajorView::try_new(
                    &v.data()[r0 * n_cols..(r0 + b_len) * n_cols],
                    b_len,
                    n_cols,
                )?;
                return ensemble.predict_leaf_matrix_seq_into(
                    RowBlockView::RowMajorF64(sub),
                    &mut leaf_ids[..b_len * n_trees],
                );
            }
            _ => {}
        }
    }
    route_block_leaves_tree_major(
        trees,
        trees_stride,
        n_trees,
        view,
        r0,
        b_len,
        leaf_ids,
        context,
    )
}

/// Fast numerical-only leaf-ID traversal for `FlatTree`s with no categorical splits (`0`-ULP
/// identical to [`eval_leaf_id_unchecked_inf`]).
#[inline]
fn eval_leaf_id_numerical_unchecked_inf<F>(tree: &FlatTree, get_feature: F) -> u32
where
    F: Fn(usize) -> f64,
{
    let nodes = tree.nodes();
    let mut idx = 0usize;
    loop {
        let node = &nodes[idx];
        if node.is_leaf() {
            return node.leaf_id();
        }
        let raw_val = get_feature(node.feature as usize);
        let is_missing = raw_val.is_nan()
            || (node.is_zero_as_missing()
                && raw_val.abs() <= arborsum_core::TreeNode::LGB_ZERO_THRESHOLD);
        let goes_left = if is_missing {
            node.default_left()
        } else if node.is_strict_lt() {
            raw_val < node.threshold()
        } else {
            raw_val <= node.threshold()
        };
        idx = if goes_left {
            node.left_child as usize
        } else {
            node.right_child() as usize
        };
    }
}

/// Two-level hierarchical bitset Sparse Accumulator (`SPA`) that accumulates weights in strict
/// ascending tree order and emits strictly ascending `(col_idx, weight)` CSR entries without
/// sorting or clearing untouched `acc` entries (`0`-ULP identical to dense accumulation).
struct KernelSpa {
    acc: Vec<f64>,
    seen_l1: Vec<u64>,
    seen_l0: Vec<u64>,
}

impl KernelSpa {
    fn new(n_train: usize) -> Self {
        let n_l1 = n_train.div_ceil(64);
        let n_l0 = n_l1.div_ceil(64);
        Self {
            acc: vec![0.0_f64; n_train],
            seen_l1: vec![0u64; n_l1],
            seen_l0: vec![0u64; n_l0],
        }
    }

    #[inline]
    fn accumulate_row_leaves(&mut self, mem: &ForestLeafMembership, row_leaves: &[u32]) {
        let acc = self.acc.as_mut_slice();
        let seen_l1 = self.seen_l1.as_mut_slice();
        let seen_l0 = self.seen_l0.as_mut_slice();
        for (t, &lid) in row_leaves.iter().enumerate() {
            let (rows, weights) = mem.leaf_members_unchecked(t, lid as usize);
            for (&i, &w) in rows.iter().zip(weights.iter()) {
                let iu = i as usize;
                let w_idx = iu >> 6;
                let bit = 1u64 << (iu & 63);
                let prev = seen_l1[w_idx];
                if (prev & bit) == 0 {
                    if prev == 0 {
                        seen_l0[w_idx >> 6] |= 1u64 << (w_idx & 63);
                    }
                    seen_l1[w_idx] = prev | bit;
                    // `0.0 + w` matches zero-initialized `acc[iu] += w` even for `-0.0`.
                    acc[iu] = 0.0_f64 + w;
                } else {
                    acc[iu] += w;
                }
            }
        }
    }

    #[inline]
    fn emit_sorted_row(
        &mut self,
        denom: f64,
        indices: &mut Vec<u32>,
        values: &mut Vec<f64>,
    ) -> usize {
        let start_nnz = indices.len();
        let acc = self.acc.as_slice();
        let seen_l1 = self.seen_l1.as_mut_slice();
        for (l0_idx, l0_slot) in self.seen_l0.iter_mut().enumerate() {
            let mut l0_bits = *l0_slot;
            if l0_bits == 0 {
                continue;
            }
            *l0_slot = 0;
            let w_base = l0_idx << 6;
            while l0_bits != 0 {
                let tz0 = l0_bits.trailing_zeros() as usize;
                l0_bits &= l0_bits - 1;
                let w_idx = w_base + tz0;
                let mut bits = seen_l1[w_idx];
                seen_l1[w_idx] = 0;
                let col_base = (w_idx << 6) as u32;
                while bits != 0 {
                    let tz1 = bits.trailing_zeros();
                    bits &= bits - 1;
                    let col = col_base + tz1;
                    indices.push(col);
                    values.push(acc[col as usize] / denom);
                }
            }
        }
        indices.len() - start_nnz
    }
}

/// Routes `b_len` query rows starting at `r0` tree-major through `trees[t * trees_stride]`
/// into row-major `leaf_ids[local_r * n_trees + t]` (`len >= b_len * n_trees`).
#[allow(clippy::too_many_arguments)]
fn route_block_leaves_tree_major(
    trees: &[FlatTree],
    trees_stride: usize,
    n_trees: usize,
    view: RowBlockView<'_>,
    r0: usize,
    b_len: usize,
    leaf_ids: &mut [u32],
    context: &'static str,
) -> Result<()> {
    match view {
        RowBlockView::RowMajorF32(v) => {
            let n_cols = v.n_cols();
            let data = v.data();
            for t in 0..n_trees {
                let tree = &trees[t * trees_stride];
                if tree.cat_bitsets().is_empty() {
                    for local_r in 0..b_len {
                        let r = r0 + local_r;
                        let row = &data[r * n_cols..(r + 1) * n_cols];
                        leaf_ids[local_r * n_trees + t] =
                            eval_leaf_id_numerical_unchecked_inf(tree, |f| f64::from(row[f]));
                    }
                } else {
                    for local_r in 0..b_len {
                        let r = r0 + local_r;
                        let row = &data[r * n_cols..(r + 1) * n_cols];
                        leaf_ids[local_r * n_trees + t] =
                            eval_leaf_id_unchecked_inf(tree, |f| f64::from(row[f]), context)?;
                    }
                }
            }
        }
        RowBlockView::RowMajorF64(v) => {
            let n_cols = v.n_cols();
            let data = v.data();
            for t in 0..n_trees {
                let tree = &trees[t * trees_stride];
                if tree.cat_bitsets().is_empty() {
                    for local_r in 0..b_len {
                        let r = r0 + local_r;
                        let row = &data[r * n_cols..(r + 1) * n_cols];
                        leaf_ids[local_r * n_trees + t] =
                            eval_leaf_id_numerical_unchecked_inf(tree, |f| row[f]);
                    }
                } else {
                    for local_r in 0..b_len {
                        let r = r0 + local_r;
                        let row = &data[r * n_cols..(r + 1) * n_cols];
                        leaf_ids[local_r * n_trees + t] =
                            eval_leaf_id_unchecked_inf(tree, |f| row[f], context)?;
                    }
                }
            }
        }
        RowBlockView::ColMajorF32(v) => {
            for t in 0..n_trees {
                let tree = &trees[t * trees_stride];
                if tree.cat_bitsets().is_empty() {
                    for local_r in 0..b_len {
                        let r = r0 + local_r;
                        leaf_ids[local_r * n_trees + t] =
                            eval_leaf_id_numerical_unchecked_inf(tree, |f| {
                                v.get(r, f).map_or(0.0, FloatElement::to_f64)
                            });
                    }
                } else {
                    for local_r in 0..b_len {
                        let r = r0 + local_r;
                        leaf_ids[local_r * n_trees + t] = eval_leaf_id_unchecked_inf(
                            tree,
                            |f| v.get(r, f).map_or(0.0, FloatElement::to_f64),
                            context,
                        )?;
                    }
                }
            }
        }
        RowBlockView::ColMajorF64(v) => {
            for t in 0..n_trees {
                let tree = &trees[t * trees_stride];
                if tree.cat_bitsets().is_empty() {
                    for local_r in 0..b_len {
                        let r = r0 + local_r;
                        leaf_ids[local_r * n_trees + t] =
                            eval_leaf_id_numerical_unchecked_inf(tree, |f| {
                                v.get(r, f).unwrap_or(0.0)
                            });
                    }
                } else {
                    for local_r in 0..b_len {
                        let r = r0 + local_r;
                        leaf_ids[local_r * n_trees + t] = eval_leaf_id_unchecked_inf(
                            tree,
                            |f| v.get(r, f).unwrap_or(0.0),
                            context,
                        )?;
                    }
                }
            }
        }
        RowBlockView::CsrF32(v) => {
            for local_r in 0..b_len {
                let r = r0 + local_r;
                let (cols, vals) = v.row(r)?;
                for t in 0..n_trees {
                    let tree = &trees[t * trees_stride];
                    leaf_ids[local_r * n_trees + t] = eval_leaf_id_unchecked_inf(
                        tree,
                        |f| match cols.binary_search(&(f as u32)) {
                            Ok(pos) => f64::from(vals[pos]),
                            Err(_) => 0.0,
                        },
                        context,
                    )?;
                }
            }
        }
        RowBlockView::CsrF64(v) => {
            for local_r in 0..b_len {
                let r = r0 + local_r;
                let (cols, vals) = v.row(r)?;
                for t in 0..n_trees {
                    let tree = &trees[t * trees_stride];
                    leaf_ids[local_r * n_trees + t] = eval_leaf_id_unchecked_inf(
                        tree,
                        |f| match cols.binary_search(&(f as u32)) {
                            Ok(pos) => vals[pos],
                            Err(_) => 0.0,
                        },
                        context,
                    )?;
                }
            }
        }
    }
    Ok(())
}

#[derive(Clone, Copy, Debug, Default)]
struct ClaimedBlockSpan {
    block_idx: usize,
    row_len_start: usize,
    row_len_count: usize,
    nnz_start: usize,
    nnz_len: usize,
}

#[derive(Clone, Copy, Debug, Default)]
struct BlockLookupEntry {
    worker_tid: usize,
    row_len_start: usize,
    row_len_count: usize,
    nnz_start: usize,
    nnz_len: usize,
    dst_nnz_offset: usize,
}

struct KernelWorkerScratch {
    spa: KernelSpa,
    leaf_buf: Vec<u32>,
    row_lengths: Vec<usize>,
    stage_indices: Vec<u32>,
    stage_values: Vec<f64>,
    claimed: Vec<ClaimedBlockSpan>,
}

/// Reusable pre-allocated per-worker SPA, leaf-ID, and staging workspace for zero-allocation
/// sequential and parallel sparse kernel weight evaluation (`CountingAllocator == 0`).
pub struct KernelWeightsWorkspace {
    n_train_rows: usize,
    n_trees: usize,
    workers: PerThreadScratch<KernelWorkerScratch>,
    block_lookup: Vec<BlockLookupEntry>,
}

impl core::fmt::Debug for KernelWeightsWorkspace {
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        f.debug_struct("KernelWeightsWorkspace")
            .field("n_train_rows", &self.n_train_rows)
            .field("n_trees", &self.n_trees)
            .field("max_threads", &self.workers.num_threads())
            .finish()
    }
}

impl KernelWeightsWorkspace {
    /// Allocates a reusable kernel-weight workspace for `n_train_rows`, `n_trees`, and up to
    /// `max_threads` worker threads with default staging capacities.
    ///
    /// # Errors
    /// Returns [`ArborError::InvalidConfig`] if `n_train_rows == 0`, `n_trees == 0`, or
    /// `max_threads == 0`.
    pub fn try_new(n_train_rows: usize, n_trees: usize, max_threads: usize) -> Result<Self> {
        Self::try_with_capacity(n_train_rows, n_trees, 0, 0, max_threads)
    }

    /// Allocates a reusable kernel-weight workspace pre-sized for up to `max_query_rows` queries
    /// and `max_nnz_per_worker` staged non-zeros per worker across `max_threads` threads.
    ///
    /// # Errors
    /// Returns [`ArborError::InvalidConfig`] if `n_train_rows == 0`, `n_trees == 0`, or
    /// `max_threads == 0`, or if buffer sizing overflows `usize`.
    pub fn try_with_capacity(
        n_train_rows: usize,
        n_trees: usize,
        max_query_rows: usize,
        max_nnz_per_worker: usize,
        max_threads: usize,
    ) -> Result<Self> {
        if n_train_rows == 0 {
            return Err(ArborError::InvalidConfig {
                field: "n_train_rows",
                reason: "must be >= 1, got 0".to_string(),
            });
        }
        if n_trees == 0 {
            return Err(ArborError::InvalidConfig {
                field: "n_trees",
                reason: "must be >= 1, got 0".to_string(),
            });
        }
        if max_threads == 0 {
            return Err(ArborError::InvalidConfig {
                field: "max_threads",
                reason: "must be >= 1, got 0".to_string(),
            });
        }

        let seq_block_cap = (2_097_152 / n_trees.max(1)).clamp(16, 256);
        let par_leaf_len =
            64usize
                .checked_mul(n_trees)
                .ok_or_else(|| ArborError::InvalidConfig {
                    field: "n_trees",
                    reason: "leaf_buf capacity overflowed usize".to_string(),
                })?;
        let seq_leaf_len =
            seq_block_cap
                .checked_mul(n_trees)
                .ok_or_else(|| ArborError::InvalidConfig {
                    field: "n_trees",
                    reason: "sequential leaf_buf capacity overflowed usize".to_string(),
                })?;

        let cap_blocks = max_query_rows
            .div_ceil(64)
            .max(max_threads.saturating_mul(4).saturating_add(4))
            .max(16);

        let workers = PerThreadScratch::try_new_with(max_threads, |tid| {
            let leaf_len = if tid == 0 {
                seq_leaf_len.max(par_leaf_len)
            } else {
                par_leaf_len
            };
            let stage_cap = if max_threads <= 1 {
                0
            } else {
                max_nnz_per_worker
            };
            let row_len_cap = if max_threads <= 1 { 0 } else { max_query_rows };
            let claimed_cap = if max_threads <= 1 { 0 } else { cap_blocks };
            KernelWorkerScratch {
                spa: KernelSpa::new(n_train_rows),
                leaf_buf: vec![0u32; leaf_len],
                row_lengths: Vec::with_capacity(row_len_cap),
                stage_indices: Vec::with_capacity(stage_cap),
                stage_values: Vec::with_capacity(stage_cap),
                claimed: Vec::with_capacity(claimed_cap),
            }
        })?;

        Ok(Self {
            n_train_rows,
            n_trees,
            workers,
            block_lookup: vec![BlockLookupEntry::default(); cap_blocks],
        })
    }

    /// Pre-sizes worker SPA, leaf-routing, block-lookup, and staging buffers from `membership`
    /// (`est_row_nnz = ((membership.nnz() / membership.total_leaves().max(1)) * n_trees).min(n_train_rows)`
    /// + 25% headroom) so even Call #1 runs with zero reallocations on typical query blocks.
    ///
    /// # Errors
    /// Propagates any [`ArborError::InvalidConfig`] from [`Self::try_with_capacity`].
    pub fn try_for_membership(
        membership: &ForestLeafMembership,
        max_query_rows: usize,
        max_threads: usize,
    ) -> Result<Self> {
        let n_train_rows = membership.n_train_rows();
        let n_trees = membership.n_trees();
        let mut max_row_nnz_bound = 0usize;
        for t in 0..n_trees {
            let l_start = membership.tree_leaf_offsets[t];
            let l_end = membership.tree_leaf_offsets[t + 1];
            let mut tree_max = 0usize;
            for g in l_start..l_end {
                let leaf_len = membership.leaf_indptr[g + 1] - membership.leaf_indptr[g];
                if leaf_len > tree_max {
                    tree_max = leaf_len;
                }
            }
            max_row_nnz_bound = max_row_nnz_bound.saturating_add(tree_max).min(n_train_rows);
            if max_row_nnz_bound == n_train_rows {
                break;
            }
        }
        let max_nnz_per_worker = if max_threads <= 1 {
            0
        } else {
            let worst_total_nnz = max_query_rows.saturating_mul(max_row_nnz_bound);
            if worst_total_nnz.saturating_mul(max_threads) <= MAX_EQUALIZED_STAGE_ELEMS_TOTAL {
                worst_total_nnz
            } else {
                let avg_leaf_nnz = membership.nnz().div_ceil(membership.total_leaves().max(1));
                let est_row_nnz = avg_leaf_nnz.saturating_mul(n_trees).min(n_train_rows);
                let est_row_nnz_padded = est_row_nnz
                    .saturating_add(est_row_nnz / 4)
                    .saturating_add(16)
                    .min(max_row_nnz_bound);
                let rows_cap = if max_query_rows <= 512 {
                    max_query_rows
                } else {
                    max_query_rows
                        .div_ceil(max_threads)
                        .saturating_mul(2)
                        .saturating_add(64)
                        .min(max_query_rows)
                };
                rows_cap.saturating_mul(est_row_nnz_padded)
            }
        };
        Self::try_with_capacity(
            n_train_rows,
            n_trees,
            max_query_rows,
            max_nnz_per_worker,
            max_threads,
        )
    }

    /// Number of training rows this workspace is sized for.
    #[inline]
    pub fn n_train_rows(&self) -> usize {
        self.n_train_rows
    }

    /// Number of logical trees this workspace is sized for.
    #[inline]
    pub fn n_trees(&self) -> usize {
        self.n_trees
    }

    /// Maximum worker thread count pre-allocated in this workspace.
    #[inline]
    pub fn max_threads(&self) -> usize {
        self.workers.num_threads()
    }
}

impl ForestLeafMembership {
    /// Evaluates sparse CSR forest kernel weights sequentially into reusable `out` using
    /// pre-allocated `workspace` with zero heap allocations after warmup (or on Call #1 when
    /// sized via [`KernelWeightsWorkspace::try_for_membership`] and
    /// [`SparseKernelWeights::with_capacity`]).
    ///
    /// # Errors
    /// Fails closed before mutating `out` on shape, stride, workspace, or `±inf` input errors;
    /// on mid-traversal errors (e.g. non-integer categorical feature) resets `out` to an empty
    /// valid CSR matrix before returning `Err`.
    pub fn sparse_kernel_weights_seq_into(
        &self,
        ensemble: &TreeEnsemble,
        trees_stride: usize,
        view: RowBlockView<'_>,
        workspace: &mut KernelWeightsWorkspace,
        out: &mut SparseKernelWeights,
    ) -> Result<()> {
        eval_kernel_weights_block_with_workspace_into(
            ensemble,
            trees_stride,
            Some(self),
            view,
            workspace,
            out,
            None,
            "ForestLeafMembership::sparse_kernel_weights_seq_into",
        )
    }

    /// Evaluates sparse CSR forest kernel weights in parallel over `pool` into reusable `out`
    /// using pre-allocated `workspace` with zero heap allocations (`0`-ULP bit-identical to
    /// [`Self::sparse_kernel_weights_seq_into`]).
    ///
    /// # Errors
    /// Fails closed before mutating `out` on shape, stride, workspace, thread-capacity, or `±inf`
    /// input errors; on mid-traversal errors resets `out` to an empty valid CSR matrix before
    /// returning `Err`.
    pub fn sparse_kernel_weights_into(
        &self,
        ensemble: &TreeEnsemble,
        trees_stride: usize,
        view: RowBlockView<'_>,
        workspace: &mut KernelWeightsWorkspace,
        out: &mut SparseKernelWeights,
        pool: &ThreadPool,
    ) -> Result<()> {
        eval_kernel_weights_block_with_workspace_into(
            ensemble,
            trees_stride,
            Some(self),
            view,
            workspace,
            out,
            Some(pool),
            "ForestLeafMembership::sparse_kernel_weights_into",
        )
    }
}

/// Allocates a [`KernelWeightsWorkspace`] from an optional fitted model's leaf membership.
pub(crate) fn allocate_kernel_weights_workspace_for(
    membership: Option<&ForestLeafMembership>,
    max_query_rows: usize,
    max_threads: usize,
) -> Result<KernelWeightsWorkspace> {
    let mem = require_leaf_membership(membership)?;
    KernelWeightsWorkspace::try_for_membership(mem, max_query_rows, max_threads)
}

/// Core safe (`#![forbid(unsafe_code)]`) zero-allocation 2-pass sequential & parallel sparse
/// kernel weight evaluator writing into reusable `out` via `workspace`.
#[allow(clippy::too_many_arguments)]
pub(crate) fn eval_kernel_weights_block_with_workspace_into(
    ensemble: &TreeEnsemble,
    trees_stride: usize,
    membership: Option<&ForestLeafMembership>,
    view: RowBlockView<'_>,
    workspace: &mut KernelWeightsWorkspace,
    out: &mut SparseKernelWeights,
    pool: Option<&ThreadPool>,
    context: &'static str,
) -> Result<()> {
    let mem = require_leaf_membership(membership)?;
    if trees_stride == 0 {
        return Err(ArborError::InvalidConfig {
            field: "trees_stride",
            reason: "must be >= 1, got 0".to_string(),
        });
    }
    if view.n_cols() != ensemble.n_features() {
        return Err(ArborError::ShapeMismatch {
            context,
            expected: ensemble.n_features(),
            actual: view.n_cols(),
        });
    }
    let trees = ensemble
        .flat_trees()
        .ok_or_else(|| ArborError::InvalidData {
            context,
            reason: "ForestLeafMembership requires a FlatTree ensemble".to_string(),
        })?;
    let n_train = mem.n_train_rows();
    let n_trees = mem.n_trees();
    if n_trees > 0
        && (n_trees - 1)
            .checked_mul(trees_stride)
            .is_none_or(|idx| idx >= trees.len())
    {
        return Err(ArborError::ShapeMismatch {
            context,
            expected: (n_trees - 1).saturating_mul(trees_stride).saturating_add(1),
            actual: trees.len(),
        });
    }
    if workspace.n_train_rows != n_train {
        return Err(ArborError::ShapeMismatch {
            context,
            expected: n_train,
            actual: workspace.n_train_rows,
        });
    }
    if workspace.n_trees != n_trees {
        return Err(ArborError::ShapeMismatch {
            context,
            expected: n_trees,
            actual: workspace.n_trees,
        });
    }

    let n_query = view.n_rows();
    let n_parts = match pool {
        Some(p)
            if p.num_threads() > 1
                && n_query.saturating_mul(n_trees) >= PARALLEL_KERNEL_MIN_WORK =>
        {
            p.num_threads().min(n_query).min(MAX_KERNEL_WORKERS)
        }
        _ => 1,
    };
    if workspace.max_threads() < n_parts {
        return Err(ArborError::ShapeMismatch {
            context,
            expected: n_parts,
            actual: workspace.max_threads(),
        });
    }

    validate_row_block_no_inf(view, pool, context)?;

    if n_query == 0 {
        out.clear();
        out.n_train_rows = n_train;
        return Ok(());
    }

    let denom = n_trees as f64;

    if n_parts <= 1 {
        let seq_block_rows = (2_097_152 / n_trees.max(1)).clamp(16, 256).min(n_query);
        let w0 = workspace
            .workers
            .get_mut(0)
            .ok_or_else(|| ArborError::InvalidData {
                context,
                reason: "KernelWeightsWorkspace has zero worker slots".to_string(),
            })?;
        let needed_leaf_len = seq_block_rows * n_trees;
        if w0.leaf_buf.len() < needed_leaf_len {
            w0.leaf_buf.resize(needed_leaf_len, 0);
        }

        let uninitialized_out = out.indices.capacity() == 0 && out.values.capacity() == 0;
        out.n_query_rows = n_query;
        out.n_train_rows = n_train;
        out.indptr.clear();
        if out.indptr.capacity() < n_query + 1 {
            out.indptr.reserve(n_query + 1);
        }
        out.indptr.push(0usize);
        out.indices.clear();
        out.values.clear();

        let mut cursor = 0usize;
        let mut r0 = 0usize;
        while r0 < n_query {
            let b_len = (n_query - r0).min(seq_block_rows);
            if let Err(e) = route_block_leaves(
                ensemble,
                trees,
                trees_stride,
                n_trees,
                view,
                r0,
                b_len,
                &mut w0.leaf_buf,
                context,
            ) {
                out.clear();
                out.n_train_rows = n_train;
                return Err(e);
            }
            for local_r in 0..b_len {
                let row_leaves = &w0.leaf_buf[local_r * n_trees..(local_r + 1) * n_trees];
                w0.spa.accumulate_row_leaves(mem, row_leaves);
                let row_nnz = w0
                    .spa
                    .emit_sorted_row(denom, &mut out.indices, &mut out.values);
                if uninitialized_out && r0 == 0 && local_r == 0 && n_query > 1 {
                    let est = (row_nnz + row_nnz / 4 + 16).saturating_mul(n_query - 1);
                    out.indices.reserve(est);
                    out.values.reserve(est);
                }
                cursor += row_nnz;
                out.indptr.push(cursor);
            }
            r0 += b_len;
        }
        return Ok(());
    }

    let pool = pool.expect("n_parts > 1 requires Some(pool)");
    // 1. SIMD-Aligned Dynamic Grain (`block_rows == 32` on `S4 1024q / 16T`).
    let target_blocks = n_parts.saturating_mul(2);
    let raw_block = (n_query / target_blocks).clamp(1, 64);
    let block_rows = if raw_block >= 16 {
        raw_block & !15
    } else if raw_block >= 8 {
        raw_block & !7
    } else {
        raw_block
    };
    let n_blocks = n_query.div_ceil(block_rows);
    let needed_leaf_len = block_rows * n_trees;

    let eq_workers = if workspace.workers.num_threads() >= pool.num_threads() {
        pool.num_threads()
    } else {
        n_parts
    };
    let mut cap_before = [(0usize, 0usize, 0usize, 0usize); MAX_KERNEL_WORKERS];
    for (tid, w) in workspace.workers.iter_mut().enumerate() {
        w.row_lengths.clear();
        w.stage_indices.clear();
        w.stage_values.clear();
        w.claimed.clear();
        if w.leaf_buf.len() < needed_leaf_len {
            w.leaf_buf.resize(needed_leaf_len, 0);
        }
        if tid < eq_workers && tid < MAX_KERNEL_WORKERS {
            cap_before[tid] = (
                w.claimed.capacity(),
                w.row_lengths.capacity(),
                w.stage_indices.capacity(),
                w.stage_values.capacity(),
            );
        }
    }

    // 2. Lock-Free Pass 1 over `PerThreadScratch<KernelWorkerScratch>`.
    let err_slots: [CacheLineAligned<Mutex<Option<ArborError>>>; MAX_KERNEL_WORKERS] =
        [const { CacheLineAligned::new(Mutex::new(None)) }; MAX_KERNEL_WORKERS];

    let process_block = |w: &mut KernelWorkerScratch, b: usize| -> Result<()> {
        let r0 = b * block_rows;
        let b_len = (n_query - r0).min(block_rows);
        route_block_leaves(
            ensemble,
            trees,
            trees_stride,
            n_trees,
            view,
            r0,
            b_len,
            &mut w.leaf_buf,
            context,
        )?;
        let row_len_start = w.row_lengths.len();
        let nnz_start = w.stage_indices.len();
        for local_r in 0..b_len {
            let row_leaves = &w.leaf_buf[local_r * n_trees..(local_r + 1) * n_trees];
            w.spa.accumulate_row_leaves(mem, row_leaves);
            let row_nnz = w
                .spa
                .emit_sorted_row(denom, &mut w.stage_indices, &mut w.stage_values);
            w.row_lengths.push(row_nnz);
        }
        w.claimed.push(ClaimedBlockSpan {
            block_idx: b,
            row_len_start,
            row_len_count: b_len,
            nnz_start,
            nnz_len: w.stage_indices.len() - nnz_start,
        });
        Ok(())
    };

    if workspace.workers.num_threads() >= pool.num_threads() {
        workspace
            .workers
            .for_each_dynamic(pool, n_blocks, 1, |tid, w, block_range| {
                let err_idx = tid % MAX_KERNEL_WORKERS;
                for b in block_range {
                    if let Err(e) = process_block(w, b) {
                        let mut guard = err_slots[err_idx]
                            .lock()
                            .unwrap_or_else(std::sync::PoisonError::into_inner);
                        if guard.is_none() {
                            *guard = Some(e);
                        }
                        return;
                    }
                }
            })?;
    } else {
        // Handle `n_parts <= workspace.max_threads() < pool.num_threads()` with zero heap allocs.
        type WorkerSlot<'a> = CacheLineAligned<Mutex<Option<&'a mut KernelWorkerScratch>>>;
        let worker_slots: [WorkerSlot<'_>; MAX_KERNEL_WORKERS] =
            [const { CacheLineAligned::new(Mutex::new(None)) }; MAX_KERNEL_WORKERS];
        for (tid, padded) in workspace
            .workers
            .as_padded_mut_slice()
            .iter_mut()
            .enumerate()
            .take(n_parts)
        {
            *worker_slots[tid]
                .lock()
                .unwrap_or_else(std::sync::PoisonError::into_inner) = Some(&mut **padded);
        }
        let next_block = AtomicUsize::new(0);
        pool.broadcast_up_to(n_parts, |tid, _| {
            let taken = worker_slots[tid]
                .lock()
                .unwrap_or_else(std::sync::PoisonError::into_inner)
                .take();
            if let Some(w) = taken {
                loop {
                    let b = next_block.fetch_add(1, AtomicOrdering::Relaxed);
                    if b >= n_blocks {
                        break;
                    }
                    if let Err(e) = process_block(w, b) {
                        let mut guard = err_slots[tid]
                            .lock()
                            .unwrap_or_else(std::sync::PoisonError::into_inner);
                        if guard.is_none() {
                            *guard = Some(e);
                        }
                        return;
                    }
                }
            }
        });
    }

    for slot in &err_slots {
        if let Some(err) = slot
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .take()
        {
            out.clear();
            out.n_train_rows = n_train;
            return Err(err);
        }
    }

    // 3. Prefix Sum & Zero-`memset` Resize.
    if workspace.block_lookup.len() < n_blocks {
        workspace
            .block_lookup
            .resize(n_blocks, BlockLookupEntry::default());
    }
    for (tid, w) in workspace.workers.iter().enumerate() {
        for &span in &w.claimed {
            workspace.block_lookup[span.block_idx] = BlockLookupEntry {
                worker_tid: tid,
                row_len_start: span.row_len_start,
                row_len_count: span.row_len_count,
                nnz_start: span.nnz_start,
                nnz_len: span.nnz_len,
                dst_nnz_offset: 0,
            };
        }
    }

    out.n_query_rows = n_query;
    out.n_train_rows = n_train;
    out.indptr.clear();
    if out.indptr.capacity() < n_query + 1 {
        out.indptr.reserve(n_query + 1);
    }
    out.indptr.push(0usize);

    let mut total_nnz = 0usize;
    let mut max_block_nnz = 0usize;
    for b in 0..n_blocks {
        let entry = &mut workspace.block_lookup[b];
        entry.dst_nnz_offset = total_nnz;
        if entry.nnz_len > max_block_nnz {
            max_block_nnz = entry.nnz_len;
        }
        let w = workspace
            .workers
            .get(entry.worker_tid)
            .ok_or_else(|| ArborError::InvalidData {
                context,
                reason: format!("missing worker slot {} for block {b}", entry.worker_tid),
            })?;
        let row_lens =
            &w.row_lengths[entry.row_len_start..entry.row_len_start + entry.row_len_count];
        for &len in row_lens {
            total_nnz += len;
            out.indptr.push(total_nnz);
        }
    }

    // Resize WITHOUT calling `.clear()` first: when `total_nnz <= prev_len`, `Vec::resize`
    // truncates in O(1) with 0 page faults and 0 bytes `memset`!
    out.indices.resize(total_nnz, 0);
    out.values.resize(total_nnz, 0.0);

    // 4. Zero-Alloc `nnz`-Balanced Pass 2.
    let lookup = &workspace.block_lookup[..n_blocks];
    if total_nnz < PARALLEL_CSR_COPY_MIN_NNZ {
        for e in lookup {
            if e.nnz_len == 0 {
                continue;
            }
            let w = workspace.workers.get(e.worker_tid).expect("valid worker");
            out.indices[e.dst_nnz_offset..e.dst_nnz_offset + e.nnz_len]
                .copy_from_slice(&w.stage_indices[e.nnz_start..e.nnz_start + e.nnz_len]);
            out.values[e.dst_nnz_offset..e.dst_nnz_offset + e.nnz_len]
                .copy_from_slice(&w.stage_values[e.nnz_start..e.nnz_start + e.nnz_len]);
        }
    } else {
        let k_waves = n_parts.min(n_blocks).min(MAX_KERNEL_WORKERS);
        type CopyWaveSlot<'a> =
            CacheLineAligned<Mutex<Option<(usize, usize, &'a mut [u32], &'a mut [f64])>>>;
        let wave_slots: [CopyWaveSlot<'_>; MAX_KERNEL_WORKERS] =
            [const { CacheLineAligned::new(Mutex::new(None)) }; MAX_KERNEL_WORKERS];

        let mut actual_waves = 0usize;
        let mut b_start = 0usize;
        let mut rest_idx = &mut out.indices[..total_nnz];
        let mut rest_val = &mut out.values[..total_nnz];

        for w_idx in 1..=k_waves {
            if b_start >= n_blocks {
                break;
            }
            let b_end = if w_idx == k_waves {
                n_blocks
            } else {
                let target_nnz = (w_idx * total_nnz) / k_waves;
                lookup.partition_point(|e| e.dst_nnz_offset < target_nnz)
            };
            if b_end <= b_start {
                continue;
            }
            let wave_nnz_start = lookup[b_start].dst_nnz_offset;
            let wave_nnz_end = if b_end < n_blocks {
                lookup[b_end].dst_nnz_offset
            } else {
                total_nnz
            };
            let wave_len = wave_nnz_end - wave_nnz_start;
            let (my_idx, tail_idx) = rest_idx.split_at_mut(wave_len);
            let (my_val, tail_val) = rest_val.split_at_mut(wave_len);
            rest_idx = tail_idx;
            rest_val = tail_val;
            *wave_slots[actual_waves]
                .lock()
                .unwrap_or_else(std::sync::PoisonError::into_inner) =
                Some((b_start, b_end, my_idx, my_val));
            actual_waves += 1;
            b_start = b_end;
        }

        let workers_ref = &workspace.workers;
        pool.broadcast_up_to(actual_waves, |tid, _| {
            let taken = wave_slots[tid]
                .lock()
                .unwrap_or_else(std::sync::PoisonError::into_inner)
                .take();
            if let Some((bs, be, dst_idx, dst_val)) = taken {
                let base_off = lookup[bs].dst_nnz_offset;
                for e in &lookup[bs..be] {
                    if e.nnz_len == 0 {
                        continue;
                    }
                    let local_off = e.dst_nnz_offset - base_off;
                    let w = workers_ref.get(e.worker_tid).expect("valid worker");
                    dst_idx[local_off..local_off + e.nnz_len]
                        .copy_from_slice(&w.stage_indices[e.nnz_start..e.nnz_start + e.nnz_len]);
                    dst_val[local_off..local_off + e.nnz_len]
                        .copy_from_slice(&w.stage_values[e.nnz_start..e.nnz_start + e.nnz_len]);
                }
            }
        });
    }

    // 5. If any worker grew during Pass 1 (e.g. warmup on `KernelWeightsWorkspace::try_new` or
    //    a larger query batch), equalize all active worker slots to a uniform high-water mark so
    //    subsequent dynamic work-stealing calls never trigger `alloc`/`realloc` due to skew.
    let mut any_worker_grew = false;
    let mut max_worker_nnz = 0usize;
    for (tid, w) in workspace.workers.iter().enumerate().take(eq_workers) {
        if w.stage_indices.len() > max_worker_nnz {
            max_worker_nnz = w.stage_indices.len();
        }
        if tid < MAX_KERNEL_WORKERS {
            let after = (
                w.claimed.capacity(),
                w.row_lengths.capacity(),
                w.stage_indices.capacity(),
                w.stage_values.capacity(),
            );
            if after != cap_before[tid] {
                any_worker_grew = true;
            }
        } else {
            any_worker_grew = true;
        }
    }
    if any_worker_grew {
        let target_stage_cap =
            if total_nnz.saturating_mul(eq_workers) <= MAX_EQUALIZED_STAGE_ELEMS_TOTAL {
                total_nnz
            } else {
                max_worker_nnz
                    .max(
                        total_nnz
                            .div_ceil(eq_workers)
                            .saturating_mul(2)
                            .saturating_add(max_block_nnz),
                    )
                    .min(total_nnz)
            };
        for w in workspace.workers.iter_mut().take(eq_workers) {
            w.claimed.clear();
            w.row_lengths.clear();
            w.stage_indices.clear();
            w.stage_values.clear();
            if w.claimed.capacity() < n_blocks {
                w.claimed.reserve(n_blocks);
            }
            if w.row_lengths.capacity() < n_query {
                w.row_lengths.reserve(n_query);
            }
            if w.stage_indices.capacity() < target_stage_cap {
                w.stage_indices.reserve(target_stage_cap);
            }
            if w.stage_values.capacity() < target_stage_cap {
                w.stage_values.reserve(target_stage_cap);
            }
        }
    }

    Ok(())
}

/// Evaluates sparse batch forest kernel weights into reusable `out` without requiring an explicit
/// [`KernelWeightsWorkspace`], reusing `out`'s existing CSR allocations.
#[allow(clippy::too_many_arguments)]
pub(crate) fn eval_kernel_weights_block_into(
    ensemble: &TreeEnsemble,
    trees_stride: usize,
    membership: Option<&ForestLeafMembership>,
    view: RowBlockView<'_>,
    out: &mut SparseKernelWeights,
    pool: Option<&ThreadPool>,
    context: &'static str,
) -> Result<()> {
    let mem = require_leaf_membership(membership)?;
    if trees_stride == 0 {
        return Err(ArborError::InvalidConfig {
            field: "trees_stride",
            reason: "must be >= 1, got 0".to_string(),
        });
    }
    if view.n_cols() != ensemble.n_features() {
        return Err(ArborError::ShapeMismatch {
            context,
            expected: ensemble.n_features(),
            actual: view.n_cols(),
        });
    }
    let _ = ensemble
        .flat_trees()
        .ok_or_else(|| ArborError::InvalidData {
            context,
            reason: "ForestLeafMembership requires a FlatTree ensemble".to_string(),
        })?;
    let n_query = view.n_rows();
    let n_trees = mem.n_trees();
    let n_parts = match pool {
        Some(p)
            if p.num_threads() > 1
                && n_query.saturating_mul(n_trees) >= PARALLEL_KERNEL_MIN_WORK =>
        {
            p.num_threads().min(n_query).min(MAX_KERNEL_WORKERS)
        }
        _ => 1,
    };
    let ws_threads = match pool {
        Some(p) if n_parts > 1 => p.num_threads().min(MAX_KERNEL_WORKERS).max(n_parts),
        _ => 1,
    };
    let mut ws = KernelWeightsWorkspace::try_for_membership(mem, n_query, ws_threads)?;
    eval_kernel_weights_block_with_workspace_into(
        ensemble,
        trees_stride,
        Some(mem),
        view,
        &mut ws,
        out,
        pool,
        context,
    )
}

/// Evaluates sparse batch forest kernel weights over any [`RowBlockView`] using per-worker
/// two-level bitset SPA buffers, dynamic work-stealing across query blocks, and parallel Pass-2
/// CSR scatter (`pool == None` runs pool-free sequentially on the calling thread; `0`-ULP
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
    let mut out = SparseKernelWeights::empty(mem.n_train_rows());
    eval_kernel_weights_block_into(
        ensemble,
        trees_stride,
        Some(mem),
        view,
        &mut out,
        pool,
        context,
    )?;
    Ok(out)
}
