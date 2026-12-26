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
    ArborError, CacheLineAligned, CsrView, FlatTree, FloatElement, PerThreadScratch, Result,
    RowBlockView, ThreadPool, TreeEnsemble, canonicalize_f64, check_slice_shape,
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
