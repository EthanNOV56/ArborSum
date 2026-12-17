//! Supervised decision tree and forest models: CART, Random Forest, and ExtraTrees
//! (Regression & Binary/Multiclass Classification).
//!
//! Every fitted model exposes:
//! - Zero-allocation `*_into` batch inference methods alongside allocating convenience wrappers,
//! - `.ensemble() -> &TreeEnsemble` for native `.arbor` / JSON / LightGBM / XGBoost codecs and
//!   direct `arborsum-shap` explainability,
//! - Single-traversal `predict_proba_*` for multiclass ($K \ge 3$) that is **`0`-ULP bit-identical**
//!   to `model.ensemble().predict_block_into(...)` (`M7-Trap-FOR-04`),
//! - `0`-ULP `1T == NT` deterministic training, OOB predictions/scores, and MDI importances.

use core::sync::atomic::{AtomicU64, Ordering};
use std::sync::Mutex;

use arborsum_core::{
    ArborError, BinMappers, BinningConfig, CacheLineAligned, ColMajorView, CsrView,
    DeterminismConfig, FeatureKind, FlatTree, FloatElement, ParallelismConfig, QuantizedDataset,
    Result, RowBlockView, RowMajorView, ThreadPool, TreeEnsemble, canonicalize_f64,
};

use crate::builder::{
    ForestFitOutput, ForestTaskInit, ForestTrainSpec, argmax_class, fit_forest_quantized,
    validate_feature_kinds,
};
use crate::config::{
    CartConfig, ClassificationCriterion, ExtraTreesConfig, ForestFitOptions, MAX_FOREST_DEPTH,
    MaxFeatures, RandomForestConfig,
};
use crate::impurity::{SplitStrategy, bitset_contains};

/// Minimum `(rows * trees)` work units before convenience allocating predict methods spawn a
/// configured thread pool rather than running inline on 1 thread.
const CONVENIENCE_PARALLEL_PREDICT_WORK: usize = 8_192;

/// Minimum matrix cells before parallelizing upfront `±inf` validation across `ThreadPool`.
const PARALLEL_INF_SCAN_CELLS: usize = 16_384;

/// Maximum stack-allocated worker slots for zero-allocation parallel batch inference.
const MAX_INFER_WORKERS: usize = 64;

/// Validates that a [`RowBlockView`] contains zero `±inf` values, returning
/// [`ArborError::InvalidFloat`] at the lexicographically earliest `(row, col)` across all
/// thread counts with zero heap allocations.
pub(crate) fn validate_block_no_inf(
    view: RowBlockView<'_>,
    pool: &ThreadPool,
    context: &'static str,
) -> Result<()> {
    let n_rows = view.n_rows();
    let n_cols = view.n_cols();
    let earliest = AtomicU64::new(u64::MAX);

    let use_parallel =
        pool.num_threads() > 1 && n_rows.saturating_mul(n_cols) >= PARALLEL_INF_SCAN_CELLS;

    match view {
        RowBlockView::RowMajorF32(v) => scan_row_major_inf(v, pool, use_parallel, &earliest),
        RowBlockView::RowMajorF64(v) => scan_row_major_inf(v, pool, use_parallel, &earliest),
        RowBlockView::ColMajorF32(v) => scan_col_major_inf(v, pool, use_parallel, &earliest),
        RowBlockView::ColMajorF64(v) => scan_col_major_inf(v, pool, use_parallel, &earliest),
        RowBlockView::CsrF32(v) => scan_csr_inf(v, pool, use_parallel, &earliest),
        RowBlockView::CsrF64(v) => scan_csr_inf(v, pool, use_parallel, &earliest),
    }

    let min_key = earliest.load(Ordering::Relaxed);
    if min_key != u64::MAX {
        let row = (min_key >> 32) as usize;
        let col = (min_key as u32) as usize;
        let value = view.get_f64(row, col)?;
        return Err(ArborError::InvalidFloat {
            context,
            index: row.saturating_mul(n_cols).saturating_add(col),
            value,
        });
    }
    Ok(())
}

#[inline]
fn pack_row_col(row: usize, col: usize) -> u64 {
    ((row as u64) << 32) | (col as u64)
}

fn scan_row_major_inf<T: FloatElement>(
    view: RowMajorView<'_, T>,
    pool: &ThreadPool,
    use_parallel: bool,
    earliest: &AtomicU64,
) {
    let n_rows = view.n_rows();
    let n_cols = view.n_cols();
    let data = view.data();
    let scan_range = |rows: core::ops::Range<usize>| {
        for r in rows {
            if pack_row_col(r, 0) >= earliest.load(Ordering::Relaxed) {
                return;
            }
            let row_slice = &data[r * n_cols..(r + 1) * n_cols];
            for (c, &val) in row_slice.iter().enumerate() {
                if val.to_f64().is_infinite() {
                    earliest.fetch_min(pack_row_col(r, c), Ordering::Relaxed);
                    return;
                }
            }
        }
    };
    if use_parallel {
        pool.for_each_range(n_rows, 64, scan_range);
    } else {
        scan_range(0..n_rows);
    }
}

fn scan_col_major_inf<T: FloatElement>(
    view: ColMajorView<'_, T>,
    pool: &ThreadPool,
    use_parallel: bool,
    earliest: &AtomicU64,
) {
    let n_rows = view.n_rows();
    let n_cols = view.n_cols();
    let scan_cols = |cols: core::ops::Range<usize>| {
        for c in cols {
            if let Ok(col_slice) = view.col(c) {
                let best_row = (earliest.load(Ordering::Relaxed) >> 32) as usize;
                let limit = if best_row < n_rows {
                    best_row + 1
                } else {
                    n_rows
                };
                for (r, &val) in col_slice.iter().enumerate().take(limit) {
                    if val.to_f64().is_infinite() {
                        earliest.fetch_min(pack_row_col(r, c), Ordering::Relaxed);
                        break;
                    }
                }
            }
        }
    };
    if use_parallel && n_cols > 1 {
        pool.for_each_range(n_cols, 1, scan_cols);
    } else {
        scan_cols(0..n_cols);
    }
}

fn scan_csr_inf<T: FloatElement>(
    view: CsrView<'_, T>,
    pool: &ThreadPool,
    use_parallel: bool,
    earliest: &AtomicU64,
) {
    let n_rows = view.n_rows();
    let scan_range = |rows: core::ops::Range<usize>| {
        for r in rows {
            if pack_row_col(r, 0) >= earliest.load(Ordering::Relaxed) {
                return;
            }
            if let Ok((cols, vals)) = view.row(r) {
                for (&c, &val) in cols.iter().zip(vals.iter()) {
                    if val.to_f64().is_infinite() {
                        earliest.fetch_min(pack_row_col(r, c as usize), Ordering::Relaxed);
                        return;
                    }
                }
            }
        }
    };
    if use_parallel {
        pool.for_each_range(n_rows, 64, scan_range);
    } else {
        scan_range(0..n_rows);
    }
}

/// Validates a single raw row slice for exact feature count and zero `±inf` values.
#[inline]
pub(crate) fn validate_row_no_inf<T: FloatElement>(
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
    for (col, &v) in row.iter().enumerate() {
        let vf = v.to_f64();
        if vf.is_infinite() {
            return Err(ArborError::InvalidFloat {
                context,
                index: col,
                value: vf,
            });
        }
    }
    Ok(())
}

/// Evaluates `tree` down to its terminal `leaf_id` assuming the caller already rejected `±inf`.
#[inline]
fn eval_leaf_id_unchecked_inf<F>(tree: &FlatTree, get_feature: F) -> Result<u32>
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
                        context: "predict_proba",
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

/// Evaluates `view` rows `[r0..r0 + len)` into `out_chunk` (`len * num_classes`) in 1 tree
/// traversal per tree (`K >= 3`), bit-for-bit (`0` ULP) identical to `TreeEnsemble::predict_*`.
#[allow(clippy::too_many_arguments)]
fn eval_multiclass_proba_chunk(
    ensemble: &TreeEnsemble,
    n_trees: usize,
    num_classes: usize,
    tree_leaf_probs: &[f64],
    tree_leaf_prob_offsets: &[usize],
    view: RowBlockView<'_>,
    r0: usize,
    chunk_rows: usize,
    out_chunk: &mut [f64],
) -> Result<()> {
    let trees = ensemble.trees();
    match view {
        RowBlockView::RowMajorF32(v) => {
            let n_cols = v.n_cols();
            let data = v.data();
            for local_r in 0..chunk_rows {
                let row = &data[(r0 + local_r) * n_cols..(r0 + local_r + 1) * n_cols];
                let row_out = &mut out_chunk[local_r * num_classes..(local_r + 1) * num_classes];
                row_out.fill(0.0);
                for t in 0..n_trees {
                    let lid =
                        eval_leaf_id_unchecked_inf(&trees[t * num_classes], |f| f64::from(row[f]))?
                            as usize;
                    let base = tree_leaf_prob_offsets[t] + lid * num_classes;
                    let probs = &tree_leaf_probs[base..base + num_classes];
                    for c in 0..num_classes {
                        row_out[c] += probs[c];
                    }
                }
            }
        }
        RowBlockView::RowMajorF64(v) => {
            let n_cols = v.n_cols();
            let data = v.data();
            for local_r in 0..chunk_rows {
                let row = &data[(r0 + local_r) * n_cols..(r0 + local_r + 1) * n_cols];
                let row_out = &mut out_chunk[local_r * num_classes..(local_r + 1) * num_classes];
                row_out.fill(0.0);
                for t in 0..n_trees {
                    let lid =
                        eval_leaf_id_unchecked_inf(&trees[t * num_classes], |f| row[f])? as usize;
                    let base = tree_leaf_prob_offsets[t] + lid * num_classes;
                    let probs = &tree_leaf_probs[base..base + num_classes];
                    for c in 0..num_classes {
                        row_out[c] += probs[c];
                    }
                }
            }
        }
        RowBlockView::ColMajorF32(v) => {
            for local_r in 0..chunk_rows {
                let r = r0 + local_r;
                let row_out = &mut out_chunk[local_r * num_classes..(local_r + 1) * num_classes];
                row_out.fill(0.0);
                for t in 0..n_trees {
                    let lid = eval_leaf_id_unchecked_inf(&trees[t * num_classes], |f| {
                        v.get(r, f).map_or(0.0, FloatElement::to_f64)
                    })? as usize;
                    let base = tree_leaf_prob_offsets[t] + lid * num_classes;
                    let probs = &tree_leaf_probs[base..base + num_classes];
                    for c in 0..num_classes {
                        row_out[c] += probs[c];
                    }
                }
            }
        }
        RowBlockView::ColMajorF64(v) => {
            for local_r in 0..chunk_rows {
                let r = r0 + local_r;
                let row_out = &mut out_chunk[local_r * num_classes..(local_r + 1) * num_classes];
                row_out.fill(0.0);
                for t in 0..n_trees {
                    let lid = eval_leaf_id_unchecked_inf(&trees[t * num_classes], |f| {
                        v.get(r, f).unwrap_or(0.0)
                    })? as usize;
                    let base = tree_leaf_prob_offsets[t] + lid * num_classes;
                    let probs = &tree_leaf_probs[base..base + num_classes];
                    for c in 0..num_classes {
                        row_out[c] += probs[c];
                    }
                }
            }
        }
        RowBlockView::CsrF32(v) => {
            for local_r in 0..chunk_rows {
                let r = r0 + local_r;
                let (cols, vals) = v.row(r)?;
                let row_out = &mut out_chunk[local_r * num_classes..(local_r + 1) * num_classes];
                row_out.fill(0.0);
                for t in 0..n_trees {
                    let lid = eval_leaf_id_unchecked_inf(&trees[t * num_classes], |f| {
                        match cols.binary_search(&(f as u32)) {
                            Ok(pos) => f64::from(vals[pos]),
                            Err(_) => 0.0,
                        }
                    })? as usize;
                    let base = tree_leaf_prob_offsets[t] + lid * num_classes;
                    let probs = &tree_leaf_probs[base..base + num_classes];
                    for c in 0..num_classes {
                        row_out[c] += probs[c];
                    }
                }
            }
        }
        RowBlockView::CsrF64(v) => {
            for local_r in 0..chunk_rows {
                let r = r0 + local_r;
                let (cols, vals) = v.row(r)?;
                let row_out = &mut out_chunk[local_r * num_classes..(local_r + 1) * num_classes];
                row_out.fill(0.0);
                for t in 0..n_trees {
                    let lid = eval_leaf_id_unchecked_inf(&trees[t * num_classes], |f| {
                        match cols.binary_search(&(f as u32)) {
                            Ok(pos) => vals[pos],
                            Err(_) => 0.0,
                        }
                    })? as usize;
                    let base = tree_leaf_prob_offsets[t] + lid * num_classes;
                    let probs = &tree_leaf_probs[base..base + num_classes];
                    for c in 0..num_classes {
                        row_out[c] += probs[c];
                    }
                }
            }
        }
    }
    Ok(())
}

/// Shared internal state for all fitted classifiers (`Cart`, `RandomForest`, `ExtraTrees`).
#[derive(Clone, Debug)]
struct FittedClassifierCore {
    criterion: ClassificationCriterion,
    num_classes: usize,
    n_trees: usize,
    ensemble: TreeEnsemble,
    bin_mappers: BinMappers,
    feature_importances: Vec<f64>,
    oob_score: Option<f64>,
    oob_decision_function: Option<Vec<f64>>,
    tree_leaf_probs: Vec<f64>,
    tree_leaf_prob_offsets: Vec<usize>,
    parallelism: ParallelismConfig,
}

impl FittedClassifierCore {
    fn from_output(
        criterion: ClassificationCriterion,
        n_trees: usize,
        bin_mappers: BinMappers,
        parallelism: ParallelismConfig,
        output: ForestFitOutput,
    ) -> Self {
        Self {
            criterion,
            num_classes: output.num_classes,
            n_trees,
            ensemble: output.ensemble,
            bin_mappers,
            feature_importances: output.feature_importances,
            oob_score: output.oob_score,
            oob_decision_function: output.oob_predictions,
            tree_leaf_probs: output.tree_leaf_probs,
            tree_leaf_prob_offsets: output.tree_leaf_prob_offsets,
            parallelism,
        }
    }

    #[inline]
    fn n_features(&self) -> usize {
        self.ensemble.n_features()
    }

    fn predict_proba_row_generic_into<T: FloatElement>(
        &self,
        row: &[T],
        out: &mut [f64],
        context: &'static str,
    ) -> Result<()> {
        validate_row_no_inf(row, self.n_features(), context)?;
        if out.len() != self.num_classes {
            return Err(ArborError::ShapeMismatch {
                context,
                expected: self.num_classes,
                actual: out.len(),
            });
        }
        if self.num_classes == 2 {
            // Exact ascending tree accumulation matching `TreeEnsemble::predict_row_*` to 0 ULP.
            let mut p1 = self.ensemble.base_scores()[0];
            for tree in self.ensemble.trees() {
                p1 += eval_tree_leaf_value_unchecked_inf(tree, |f| row[f].to_f64())?;
            }
            out[0] = (1.0 - p1).max(0.0);
            out[1] = p1;
            return Ok(());
        }

        // Multiclass `K >= 3`: 1 traversal per tree, 0-ULP identical to `ensemble()`.
        out.fill(0.0);
        let k = self.num_classes;
        let trees = self.ensemble.trees();
        for t in 0..self.n_trees {
            let lid = eval_leaf_id_unchecked_inf(&trees[t * k], |f| row[f].to_f64())? as usize;
            let base = self.tree_leaf_prob_offsets[t] + lid * k;
            let probs = &self.tree_leaf_probs[base..base + k];
            for c in 0..k {
                out[c] += probs[c];
            }
        }
        Ok(())
    }

    fn predict_proba_block_into(
        &self,
        view: RowBlockView<'_>,
        out: &mut [f64],
        pool: &ThreadPool,
    ) -> Result<()> {
        const CTX: &str = "predict_proba_block_into";
        if view.n_cols() != self.n_features() {
            return Err(ArborError::ShapeMismatch {
                context: CTX,
                expected: self.n_features(),
                actual: view.n_cols(),
            });
        }
        let n_rows = view.n_rows();
        let expected_out =
            n_rows
                .checked_mul(self.num_classes)
                .ok_or_else(|| ArborError::InvalidData {
                    context: CTX,
                    reason: format!(
                        "n_rows ({n_rows}) * num_classes ({}) overflows usize",
                        self.num_classes
                    ),
                })?;
        if out.len() != expected_out {
            return Err(ArborError::ShapeMismatch {
                context: CTX,
                expected: expected_out,
                actual: out.len(),
            });
        }

        if self.num_classes == 2 {
            // Zero-allocation in-place trick: write `p1` into second half `out[n_rows..2*n_rows]`
            // via `TreeEnsemble`'s tiled `FlatArrayTree<6>` / 8-row ILP engine, then expand
            // forward `r = 0..n_rows` into `(1.0 - p1, p1)` without overlap!
            self.ensemble
                .predict_block_into(view, false, &mut out[n_rows..2 * n_rows], pool)?;
            for r in 0..n_rows {
                let p1 = out[n_rows + r];
                out[2 * r] = (1.0 - p1).max(0.0);
                out[2 * r + 1] = p1;
            }
            return Ok(());
        }

        // Multiclass `K >= 3`: upfront parallel `±inf` scan, then zero-allocation parallel
        // 1-traversal-per-tree evaluation (`0`-ULP identical to `self.ensemble()`).
        validate_block_no_inf(view, pool, CTX)?;

        let work = n_rows.saturating_mul(self.n_trees);
        let n_parts = if pool.num_threads() <= 1 || work < CONVENIENCE_PARALLEL_PREDICT_WORK {
            1
        } else {
            pool.num_threads().min(n_rows).min(MAX_INFER_WORKERS)
        };

        if n_parts <= 1 {
            return eval_multiclass_proba_chunk(
                &self.ensemble,
                self.n_trees,
                self.num_classes,
                &self.tree_leaf_probs,
                &self.tree_leaf_prob_offsets,
                view,
                0,
                n_rows,
                out,
            );
        }

        type InferChunkSlot<'s> = CacheLineAligned<Mutex<Option<(usize, usize, &'s mut [f64])>>>;
        let slots: [InferChunkSlot<'_>; MAX_INFER_WORKERS] =
            [const { CacheLineAligned::new(Mutex::new(None)) }; MAX_INFER_WORKERS];
        let base = n_rows / n_parts;
        let rem = n_rows % n_parts;
        let mut rest = out;
        let mut r_cursor = 0usize;
        for (tid, slot) in slots.iter().take(n_parts).enumerate() {
            let len = base + usize::from(tid < rem);
            let (head, tail) = rest.split_at_mut(len * self.num_classes);
            rest = tail;
            *slot
                .lock()
                .unwrap_or_else(std::sync::PoisonError::into_inner) = Some((r_cursor, len, head));
            r_cursor += len;
        }

        let err_slots: [Mutex<Option<(usize, ArborError)>>; MAX_INFER_WORKERS] =
            [const { Mutex::new(None) }; MAX_INFER_WORKERS];
        pool.broadcast(|tid, _| {
            if tid < n_parts
                && let Some((r0, len, chunk)) = slots[tid]
                    .lock()
                    .unwrap_or_else(std::sync::PoisonError::into_inner)
                    .take()
                && let Err(e) = eval_multiclass_proba_chunk(
                    &self.ensemble,
                    self.n_trees,
                    self.num_classes,
                    &self.tree_leaf_probs,
                    &self.tree_leaf_prob_offsets,
                    view,
                    r0,
                    len,
                    chunk,
                )
            {
                *err_slots[tid]
                    .lock()
                    .unwrap_or_else(std::sync::PoisonError::into_inner) = Some((r0, e));
            }
        });

        // Return earliest chunk error deterministically across thread counts.
        let mut best_err: Option<(usize, ArborError)> = None;
        for cell in err_slots.iter().take(n_parts) {
            if let Some((r0, e)) = cell
                .lock()
                .unwrap_or_else(std::sync::PoisonError::into_inner)
                .take()
            {
                let replace = match &best_err {
                    None => true,
                    Some((br, _)) => r0 < *br,
                };
                if replace {
                    best_err = Some((r0, e));
                }
            }
        }
        if let Some((_, err)) = best_err {
            return Err(err);
        }
        Ok(())
    }

    fn predict_proba_block(&self, view: RowBlockView<'_>) -> Result<Vec<f64>> {
        if view.n_cols() != self.n_features() {
            return Err(ArborError::ShapeMismatch {
                context: "predict_proba_block",
                expected: self.n_features(),
                actual: view.n_cols(),
            });
        }
        let len =
            view.n_rows()
                .checked_mul(self.num_classes)
                .ok_or_else(|| ArborError::InvalidData {
                    context: "predict_proba_block",
                    reason: "output buffer length overflows usize".to_string(),
                })?;
        let mut out = vec![0.0_f64; len];
        let work = view.n_rows().saturating_mul(self.n_trees.max(1));
        let pool = if work < CONVENIENCE_PARALLEL_PREDICT_WORK {
            ThreadPool::new(1)?
        } else {
            ThreadPool::from_config(&self.parallelism)?
        };
        self.predict_proba_block_into(view, &mut out, &pool)?;
        Ok(out)
    }

    fn predict_class_row_f32(&self, row: &[f32]) -> Result<u32> {
        if self.num_classes == 2 {
            let mut buf = [0.0_f64; 2];
            self.predict_proba_row_generic_into(row, &mut buf, "predict_class_row_f32")?;
            return Ok(argmax_class(&buf));
        }
        let mut buf = vec![0.0_f64; self.num_classes];
        self.predict_proba_row_generic_into(row, &mut buf, "predict_class_row_f32")?;
        Ok(argmax_class(&buf))
    }

    fn predict_class_row_f64(&self, row: &[f64]) -> Result<u32> {
        if self.num_classes == 2 {
            let mut buf = [0.0_f64; 2];
            self.predict_proba_row_generic_into(row, &mut buf, "predict_class_row_f64")?;
            return Ok(argmax_class(&buf));
        }
        let mut buf = vec![0.0_f64; self.num_classes];
        self.predict_proba_row_generic_into(row, &mut buf, "predict_class_row_f64")?;
        Ok(argmax_class(&buf))
    }

    fn predict_class_block(&self, view: RowBlockView<'_>) -> Result<Vec<u32>> {
        let probs = self.predict_proba_block(view)?;
        let n_rows = view.n_rows();
        let k = self.num_classes;
        let mut classes = Vec::with_capacity(n_rows);
        for r in 0..n_rows {
            classes.push(argmax_class(&probs[r * k..(r + 1) * k]));
        }
        Ok(classes)
    }
}

#[inline]
fn eval_tree_leaf_value_unchecked_inf<F>(tree: &FlatTree, get_feature: F) -> Result<f64>
where
    F: Fn(usize) -> f64,
{
    let nodes = tree.nodes();
    let cat_bitsets = tree.cat_bitsets();
    let mut idx = 0usize;
    loop {
        let node = &nodes[idx];
        if node.is_leaf() {
            return Ok(node.leaf_value());
        }
        let raw_val = get_feature(node.feature as usize);
        let goes_left = if node.is_categorical() {
            if raw_val.is_nan() {
                node.default_left()
            } else {
                let v = canonicalize_f64(raw_val);
                if v.fract() != 0.0 {
                    return Err(ArborError::InvalidData {
                        context: "predict_proba",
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

fn quantize_for_fit(
    view: RowBlockView<'_>,
    options: ForestFitOptions<'_>,
    binning: &BinningConfig,
    determinism: &DeterminismConfig,
    pool: &ThreadPool,
) -> Result<(QuantizedDataset, BinMappers)> {
    let default_kinds;
    let kinds: &[FeatureKind] = match options.feature_kinds {
        Some(k) => {
            validate_feature_kinds(k, view.n_cols())?;
            k
        }
        None => {
            default_kinds = vec![FeatureKind::Numerical; view.n_cols()];
            &default_kinds
        }
    };
    QuantizedDataset::from_block(view, kinds, binning, determinism, pool)
}

fn predict_reg_block_alloc(
    ensemble: &TreeEnsemble,
    parallelism: &ParallelismConfig,
    view: RowBlockView<'_>,
) -> Result<Vec<f64>> {
    let work = view.n_rows().saturating_mul(ensemble.num_trees().max(1));
    let pool = if work < CONVENIENCE_PARALLEL_PREDICT_WORK {
        ThreadPool::new(1)?
    } else {
        ThreadPool::from_config(parallelism)?
    };
    ensemble.predict_block(view, false, &pool)
}

// ============================================================================
// CART Regressor & Classifier
// ============================================================================

/// Standalone Classification and Regression Tree (CART) regressor (Breiman et al. 1984).
#[derive(Clone, Debug)]
pub struct CartRegressor {
    config: CartConfig,
}

impl CartRegressor {
    /// Constructs a validated [`CartRegressor`].
    pub fn new(config: CartConfig) -> Result<Self> {
        config.validate()?;
        Ok(Self { config })
    }

    /// Returns the validated [`CartConfig`].
    #[inline]
    pub fn config(&self) -> &CartConfig {
        &self.config
    }

    /// Quantizes `view` and fits a single CART regression tree.
    pub fn fit_block(
        &self,
        view: RowBlockView<'_>,
        targets: &[f32],
        options: ForestFitOptions<'_>,
    ) -> Result<FittedCartRegressor> {
        let pool = ThreadPool::from_config(&self.config.parallelism)?;
        let (dataset, mappers) = quantize_for_fit(
            view,
            options,
            &self.config.binning,
            &self.config.determinism,
            &pool,
        )?;
        self.fit_quantized_with_pool(&dataset, &mappers, targets, options.sample_weight, &pool)
    }

    /// Fits a CART regression tree from a dense row-major `f32` matrix view.
    pub fn fit_row_major_f32(
        &self,
        view: RowMajorView<'_, f32>,
        targets: &[f32],
    ) -> Result<FittedCartRegressor> {
        self.fit_block(RowBlockView::from(view), targets, ForestFitOptions::new())
    }

    /// Fits a CART regression tree directly from a pre-quantized [`QuantizedDataset`].
    pub fn fit_quantized(
        &self,
        dataset: &QuantizedDataset,
        mappers: &BinMappers,
        targets: &[f32],
        sample_weight: Option<&[f32]>,
    ) -> Result<FittedCartRegressor> {
        let pool = ThreadPool::from_config(&self.config.parallelism)?;
        self.fit_quantized_with_pool(dataset, mappers, targets, sample_weight, &pool)
    }

    fn fit_quantized_with_pool(
        &self,
        dataset: &QuantizedDataset,
        mappers: &BinMappers,
        targets: &[f32],
        sample_weight: Option<&[f32]>,
        pool: &ThreadPool,
    ) -> Result<FittedCartRegressor> {
        let spec = ForestTrainSpec {
            n_trees: 1,
            max_depth: self.config.max_depth.unwrap_or(MAX_FOREST_DEPTH),
            min_samples_split: self.config.min_samples_split,
            min_samples_leaf: self.config.min_samples_leaf,
            max_features: self.config.max_features,
            min_impurity_decrease: self.config.min_impurity_decrease,
            bootstrap: false,
            max_samples: None,
            oob_score: false,
            strategy: SplitStrategy::Best,
            determinism: self.config.determinism,
        };
        let out = fit_forest_quantized(
            dataset,
            mappers,
            targets,
            sample_weight,
            ForestTaskInit::Regression,
            spec,
            pool,
        )?;
        Ok(FittedCartRegressor {
            config: self.config,
            ensemble: out.ensemble,
            bin_mappers: mappers.clone(),
            feature_importances: out.feature_importances,
        })
    }
}

/// Fitted standalone CART regression model.
#[derive(Clone, Debug)]
pub struct FittedCartRegressor {
    config: CartConfig,
    ensemble: TreeEnsemble,
    bin_mappers: BinMappers,
    feature_importances: Vec<f64>,
}

impl FittedCartRegressor {
    /// Returns the configuration used to train this tree.
    #[inline]
    pub fn config(&self) -> &CartConfig {
        &self.config
    }

    /// Returns the underlying 1-tree [`TreeEnsemble`] (`PostTransform::Identity`).
    #[inline]
    pub fn ensemble(&self) -> &TreeEnsemble {
        &self.ensemble
    }

    /// Returns the fitted [`BinMappers`] used during quantization.
    #[inline]
    pub fn bin_mappers(&self) -> &BinMappers {
        &self.bin_mappers
    }

    /// Number of input features expected at inference.
    #[inline]
    pub fn n_features(&self) -> usize {
        self.ensemble.n_features()
    }

    /// Number of fitted trees (always `1`).
    #[inline]
    pub fn num_trees(&self) -> usize {
        self.ensemble.num_trees()
    }

    /// Normalized Mean Decrease in Impurity (MDI) feature importances summing to `1.0`
    /// (or all `0.0` for a stump).
    #[inline]
    pub fn feature_importances(&self) -> &[f64] {
        &self.feature_importances
    }

    /// Predicts a single `f32` row.
    #[inline]
    pub fn predict_row_f32(&self, row: &[f32]) -> Result<f64> {
        self.ensemble.predict_row_f32(row)
    }

    /// Predicts a single `f64` row.
    #[inline]
    pub fn predict_row_f64(&self, row: &[f64]) -> Result<f64> {
        self.ensemble.predict_row_f64(row)
    }

    /// Predicts all rows of `view`, allocating the output vector.
    pub fn predict_block(&self, view: RowBlockView<'_>) -> Result<Vec<f64>> {
        predict_reg_block_alloc(&self.ensemble, &self.config.parallelism, view)
    }

    /// Zero-allocation parallel batch prediction into `out` (`len == view.n_rows()`).
    pub fn predict_block_into(
        &self,
        view: RowBlockView<'_>,
        out: &mut [f64],
        pool: &ThreadPool,
    ) -> Result<()> {
        self.ensemble.predict_block_into(view, false, out, pool)
    }

    /// Convenience wrapper predicting a dense row-major `f32` matrix view.
    pub fn predict_row_major_f32(&self, view: RowMajorView<'_, f32>) -> Result<Vec<f64>> {
        self.predict_block(RowBlockView::from(view))
    }
}

/// Standalone CART classifier supporting binary ($K = 2$) and multiclass ($K \ge 3$) Gini or
/// base-2 Shannon Entropy splitting.
#[derive(Clone, Debug)]
pub struct CartClassifier {
    config: CartConfig,
    criterion: ClassificationCriterion,
}

impl CartClassifier {
    /// Constructs a validated [`CartClassifier`].
    pub fn new(config: CartConfig, criterion: ClassificationCriterion) -> Result<Self> {
        config.validate()?;
        Ok(Self { config, criterion })
    }

    /// Returns the validated [`CartConfig`].
    #[inline]
    pub fn config(&self) -> &CartConfig {
        &self.config
    }

    /// Returns the impurity criterion (`Gini` or `Entropy`).
    #[inline]
    pub fn criterion(&self) -> ClassificationCriterion {
        self.criterion
    }

    /// Quantizes `view` and fits a single CART classification tree.
    pub fn fit_block(
        &self,
        view: RowBlockView<'_>,
        targets: &[f32],
        options: ForestFitOptions<'_>,
    ) -> Result<FittedCartClassifier> {
        let pool = ThreadPool::from_config(&self.config.parallelism)?;
        let (dataset, mappers) = quantize_for_fit(
            view,
            options,
            &self.config.binning,
            &self.config.determinism,
            &pool,
        )?;
        self.fit_quantized_with_pool(&dataset, &mappers, targets, options.sample_weight, &pool)
    }

    /// Fits a CART classification tree from a dense row-major `f32` matrix view.
    pub fn fit_row_major_f32(
        &self,
        view: RowMajorView<'_, f32>,
        targets: &[f32],
    ) -> Result<FittedCartClassifier> {
        self.fit_block(RowBlockView::from(view), targets, ForestFitOptions::new())
    }

    /// Fits a CART classification tree directly from a pre-quantized [`QuantizedDataset`].
    pub fn fit_quantized(
        &self,
        dataset: &QuantizedDataset,
        mappers: &BinMappers,
        targets: &[f32],
        sample_weight: Option<&[f32]>,
    ) -> Result<FittedCartClassifier> {
        let pool = ThreadPool::from_config(&self.config.parallelism)?;
        self.fit_quantized_with_pool(dataset, mappers, targets, sample_weight, &pool)
    }

    fn fit_quantized_with_pool(
        &self,
        dataset: &QuantizedDataset,
        mappers: &BinMappers,
        targets: &[f32],
        sample_weight: Option<&[f32]>,
        pool: &ThreadPool,
    ) -> Result<FittedCartClassifier> {
        let spec = ForestTrainSpec {
            n_trees: 1,
            max_depth: self.config.max_depth.unwrap_or(MAX_FOREST_DEPTH),
            min_samples_split: self.config.min_samples_split,
            min_samples_leaf: self.config.min_samples_leaf,
            max_features: self.config.max_features,
            min_impurity_decrease: self.config.min_impurity_decrease,
            bootstrap: false,
            max_samples: None,
            oob_score: false,
            strategy: SplitStrategy::Best,
            determinism: self.config.determinism,
        };
        let out = fit_forest_quantized(
            dataset,
            mappers,
            targets,
            sample_weight,
            ForestTaskInit::Classification(self.criterion),
            spec,
            pool,
        )?;
        Ok(FittedCartClassifier {
            config: self.config,
            core: FittedClassifierCore::from_output(
                self.criterion,
                1,
                mappers.clone(),
                self.config.parallelism,
                out,
            ),
        })
    }
}

/// Fitted standalone CART classification model.
#[derive(Clone, Debug)]
pub struct FittedCartClassifier {
    config: CartConfig,
    core: FittedClassifierCore,
}

impl FittedCartClassifier {
    /// Returns the configuration used to train this tree.
    #[inline]
    pub fn config(&self) -> &CartConfig {
        &self.config
    }

    /// Returns the impurity criterion (`Gini` or `Entropy`).
    #[inline]
    pub fn criterion(&self) -> ClassificationCriterion {
        self.core.criterion
    }

    /// Number of inferred classes `K >= 2`.
    #[inline]
    pub fn num_classes(&self) -> usize {
        self.core.num_classes
    }

    /// Underlying [`TreeEnsemble`]: `num_outputs == 1` (class-1 probability) for binary `K == 2`,
    /// `num_outputs == K` (class `0..K` probabilities) for multiclass `K >= 3`.
    #[inline]
    pub fn ensemble(&self) -> &TreeEnsemble {
        &self.core.ensemble
    }

    /// Returns the fitted [`BinMappers`].
    #[inline]
    pub fn bin_mappers(&self) -> &BinMappers {
        &self.core.bin_mappers
    }

    /// Number of input features expected at inference.
    #[inline]
    pub fn n_features(&self) -> usize {
        self.core.n_features()
    }

    /// Number of logical decision trees (always `1`).
    #[inline]
    pub fn num_trees(&self) -> usize {
        self.core.n_trees
    }

    /// Normalized MDI feature importances.
    #[inline]
    pub fn feature_importances(&self) -> &[f64] {
        &self.core.feature_importances
    }

    /// Writes `num_classes` class probabilities summing to `1.0` for an `f32` row.
    pub fn predict_proba_row_f32_into(&self, row: &[f32], out: &mut [f64]) -> Result<()> {
        self.core.predict_proba_row_generic_into(
            row,
            out,
            "FittedCartClassifier::predict_proba_row_f32_into",
        )
    }

    /// Writes `num_classes` class probabilities summing to `1.0` for an `f64` row.
    pub fn predict_proba_row_f64_into(&self, row: &[f64], out: &mut [f64]) -> Result<()> {
        self.core.predict_proba_row_generic_into(
            row,
            out,
            "FittedCartClassifier::predict_proba_row_f64_into",
        )
    }

    /// Zero-allocation parallel single-traversal batch probability inference (`0`-ULP identical to
    /// `self.ensemble()`).
    pub fn predict_proba_block_into(
        &self,
        view: RowBlockView<'_>,
        out: &mut [f64],
        pool: &ThreadPool,
    ) -> Result<()> {
        self.core.predict_proba_block_into(view, out, pool)
    }

    /// Predicts row-major `[view.n_rows(), num_classes]` class probabilities.
    pub fn predict_proba_block(&self, view: RowBlockView<'_>) -> Result<Vec<f64>> {
        self.core.predict_proba_block(view)
    }

    /// Predicts row-major `[view.n_rows(), num_classes]` class probabilities for an `f32` matrix.
    pub fn predict_proba_row_major_f32(&self, view: RowMajorView<'_, f32>) -> Result<Vec<f64>> {
        self.core.predict_proba_block(RowBlockView::from(view))
    }

    /// Predicts the argmax class label (`0..num_classes`) for a single `f32` row.
    pub fn predict_class_row_f32(&self, row: &[f32]) -> Result<u32> {
        self.core.predict_class_row_f32(row)
    }

    /// Predicts the argmax class label (`0..num_classes`) for a single `f64` row.
    pub fn predict_class_row_f64(&self, row: &[f64]) -> Result<u32> {
        self.core.predict_class_row_f64(row)
    }

    /// Predicts argmax class labels for every row in `view`.
    pub fn predict_class_block(&self, view: RowBlockView<'_>) -> Result<Vec<u32>> {
        self.core.predict_class_block(view)
    }

    /// Predicts argmax class labels for a row-major `f32` matrix.
    pub fn predict_class_row_major_f32(&self, view: RowMajorView<'_, f32>) -> Result<Vec<u32>> {
        self.core.predict_class_block(RowBlockView::from(view))
    }
}

// ============================================================================
// Random Forest Regressor & Classifier
// ============================================================================

/// Bagged Random Forest regressor (Breiman 2001).
#[derive(Clone, Debug)]
pub struct RandomForestRegressor {
    config: RandomForestConfig,
}

impl RandomForestRegressor {
    /// Constructs a validated [`RandomForestRegressor`].
    pub fn new(config: RandomForestConfig) -> Result<Self> {
        config.validate()?;
        Ok(Self { config })
    }

    /// Returns the validated [`RandomForestConfig`].
    #[inline]
    pub fn config(&self) -> &RandomForestConfig {
        &self.config
    }

    /// Quantizes `view` and fits a Random Forest regressor.
    pub fn fit_block(
        &self,
        view: RowBlockView<'_>,
        targets: &[f32],
        options: ForestFitOptions<'_>,
    ) -> Result<FittedRandomForestRegressor> {
        let pool = ThreadPool::from_config(&self.config.parallelism)?;
        let (dataset, mappers) = quantize_for_fit(
            view,
            options,
            &self.config.binning,
            &self.config.determinism,
            &pool,
        )?;
        self.fit_quantized_with_pool(&dataset, &mappers, targets, options.sample_weight, &pool)
    }

    /// Fits a Random Forest regressor from a dense row-major `f32` matrix view.
    pub fn fit_row_major_f32(
        &self,
        view: RowMajorView<'_, f32>,
        targets: &[f32],
    ) -> Result<FittedRandomForestRegressor> {
        self.fit_block(RowBlockView::from(view), targets, ForestFitOptions::new())
    }

    /// Fits a Random Forest regressor directly from a pre-quantized [`QuantizedDataset`].
    pub fn fit_quantized(
        &self,
        dataset: &QuantizedDataset,
        mappers: &BinMappers,
        targets: &[f32],
        sample_weight: Option<&[f32]>,
    ) -> Result<FittedRandomForestRegressor> {
        let pool = ThreadPool::from_config(&self.config.parallelism)?;
        self.fit_quantized_with_pool(dataset, mappers, targets, sample_weight, &pool)
    }

    fn fit_quantized_with_pool(
        &self,
        dataset: &QuantizedDataset,
        mappers: &BinMappers,
        targets: &[f32],
        sample_weight: Option<&[f32]>,
        pool: &ThreadPool,
    ) -> Result<FittedRandomForestRegressor> {
        let spec = ForestTrainSpec {
            n_trees: self.config.n_trees,
            max_depth: self.config.max_depth.unwrap_or(MAX_FOREST_DEPTH),
            min_samples_split: self.config.min_samples_split,
            min_samples_leaf: self.config.min_samples_leaf,
            max_features: self.config.max_features.unwrap_or(MaxFeatures::All),
            min_impurity_decrease: self.config.min_impurity_decrease,
            bootstrap: self.config.bootstrap,
            max_samples: self.config.max_samples,
            oob_score: self.config.oob_score,
            strategy: SplitStrategy::Best,
            determinism: self.config.determinism,
        };
        let out = fit_forest_quantized(
            dataset,
            mappers,
            targets,
            sample_weight,
            ForestTaskInit::Regression,
            spec,
            pool,
        )?;
        Ok(FittedRandomForestRegressor {
            config: self.config,
            ensemble: out.ensemble,
            bin_mappers: mappers.clone(),
            feature_importances: out.feature_importances,
            oob_score: out.oob_score,
            oob_predictions: out.oob_predictions,
        })
    }
}

/// Fitted Random Forest regression model.
#[derive(Clone, Debug)]
pub struct FittedRandomForestRegressor {
    config: RandomForestConfig,
    ensemble: TreeEnsemble,
    bin_mappers: BinMappers,
    feature_importances: Vec<f64>,
    oob_score: Option<f64>,
    oob_predictions: Option<Vec<f64>>,
}

impl FittedRandomForestRegressor {
    /// Returns the configuration used to train this forest.
    #[inline]
    pub fn config(&self) -> &RandomForestConfig {
        &self.config
    }

    /// Returns the underlying [`TreeEnsemble`] (`PostTransform::Identity`).
    #[inline]
    pub fn ensemble(&self) -> &TreeEnsemble {
        &self.ensemble
    }

    /// Returns the fitted [`BinMappers`].
    #[inline]
    pub fn bin_mappers(&self) -> &BinMappers {
        &self.bin_mappers
    }

    /// Number of input features expected at inference.
    #[inline]
    pub fn n_features(&self) -> usize {
        self.ensemble.n_features()
    }

    /// Number of trees in the forest.
    #[inline]
    pub fn num_trees(&self) -> usize {
        self.ensemble.num_trees()
    }

    /// Normalized MDI feature importances.
    #[inline]
    pub fn feature_importances(&self) -> &[f64] {
        &self.feature_importances
    }

    /// Exact weighted Out-of-Bag $R^2$ score when `oob_score == true`.
    #[inline]
    pub fn oob_score(&self) -> Option<f64> {
        self.oob_score
    }

    /// Per-training-row Out-of-Bag predictions (`f64::NAN` for rows never out-of-bag) when
    /// `oob_score == true`.
    #[inline]
    pub fn oob_predictions(&self) -> Option<&[f64]> {
        self.oob_predictions.as_deref()
    }

    /// Predicts a single `f32` row.
    #[inline]
    pub fn predict_row_f32(&self, row: &[f32]) -> Result<f64> {
        self.ensemble.predict_row_f32(row)
    }

    /// Predicts a single `f64` row.
    #[inline]
    pub fn predict_row_f64(&self, row: &[f64]) -> Result<f64> {
        self.ensemble.predict_row_f64(row)
    }

    /// Predicts all rows of `view`.
    pub fn predict_block(&self, view: RowBlockView<'_>) -> Result<Vec<f64>> {
        predict_reg_block_alloc(&self.ensemble, &self.config.parallelism, view)
    }

    /// Zero-allocation parallel batch prediction into `out` (`len == view.n_rows()`).
    pub fn predict_block_into(
        &self,
        view: RowBlockView<'_>,
        out: &mut [f64],
        pool: &ThreadPool,
    ) -> Result<()> {
        self.ensemble.predict_block_into(view, false, out, pool)
    }

    /// Predicts a dense row-major `f32` matrix view.
    pub fn predict_row_major_f32(&self, view: RowMajorView<'_, f32>) -> Result<Vec<f64>> {
        self.predict_block(RowBlockView::from(view))
    }
}

/// Bagged Random Forest classifier (Breiman 2001) supporting binary ($K = 2$) and multiclass
/// ($K \ge 3$) soft-voting probability ensembles.
#[derive(Clone, Debug)]
pub struct RandomForestClassifier {
    config: RandomForestConfig,
    criterion: ClassificationCriterion,
}

impl RandomForestClassifier {
    /// Constructs a validated [`RandomForestClassifier`].
    pub fn new(config: RandomForestConfig, criterion: ClassificationCriterion) -> Result<Self> {
        config.validate()?;
        Ok(Self { config, criterion })
    }

    /// Returns the validated [`RandomForestConfig`].
    #[inline]
    pub fn config(&self) -> &RandomForestConfig {
        &self.config
    }

    /// Returns the impurity criterion (`Gini` or `Entropy`).
    #[inline]
    pub fn criterion(&self) -> ClassificationCriterion {
        self.criterion
    }

    /// Quantizes `view` and fits a Random Forest classifier.
    pub fn fit_block(
        &self,
        view: RowBlockView<'_>,
        targets: &[f32],
        options: ForestFitOptions<'_>,
    ) -> Result<FittedRandomForestClassifier> {
        let pool = ThreadPool::from_config(&self.config.parallelism)?;
        let (dataset, mappers) = quantize_for_fit(
            view,
            options,
            &self.config.binning,
            &self.config.determinism,
            &pool,
        )?;
        self.fit_quantized_with_pool(&dataset, &mappers, targets, options.sample_weight, &pool)
    }

    /// Fits a Random Forest classifier from a dense row-major `f32` matrix view.
    pub fn fit_row_major_f32(
        &self,
        view: RowMajorView<'_, f32>,
        targets: &[f32],
    ) -> Result<FittedRandomForestClassifier> {
        self.fit_block(RowBlockView::from(view), targets, ForestFitOptions::new())
    }

    /// Fits a Random Forest classifier directly from a pre-quantized [`QuantizedDataset`].
    pub fn fit_quantized(
        &self,
        dataset: &QuantizedDataset,
        mappers: &BinMappers,
        targets: &[f32],
        sample_weight: Option<&[f32]>,
    ) -> Result<FittedRandomForestClassifier> {
        let pool = ThreadPool::from_config(&self.config.parallelism)?;
        self.fit_quantized_with_pool(dataset, mappers, targets, sample_weight, &pool)
    }

    fn fit_quantized_with_pool(
        &self,
        dataset: &QuantizedDataset,
        mappers: &BinMappers,
        targets: &[f32],
        sample_weight: Option<&[f32]>,
        pool: &ThreadPool,
    ) -> Result<FittedRandomForestClassifier> {
        let spec = ForestTrainSpec {
            n_trees: self.config.n_trees,
            max_depth: self.config.max_depth.unwrap_or(MAX_FOREST_DEPTH),
            min_samples_split: self.config.min_samples_split,
            min_samples_leaf: self.config.min_samples_leaf,
            max_features: self.config.max_features.unwrap_or(MaxFeatures::Sqrt),
            min_impurity_decrease: self.config.min_impurity_decrease,
            bootstrap: self.config.bootstrap,
            max_samples: self.config.max_samples,
            oob_score: self.config.oob_score,
            strategy: SplitStrategy::Best,
            determinism: self.config.determinism,
        };
        let out = fit_forest_quantized(
            dataset,
            mappers,
            targets,
            sample_weight,
            ForestTaskInit::Classification(self.criterion),
            spec,
            pool,
        )?;
        Ok(FittedRandomForestClassifier {
            config: self.config,
            core: FittedClassifierCore::from_output(
                self.criterion,
                self.config.n_trees as usize,
                mappers.clone(),
                self.config.parallelism,
                out,
            ),
        })
    }
}

/// Fitted Random Forest classification model.
#[derive(Clone, Debug)]
pub struct FittedRandomForestClassifier {
    config: RandomForestConfig,
    core: FittedClassifierCore,
}

impl FittedRandomForestClassifier {
    /// Returns the configuration used to train this forest.
    #[inline]
    pub fn config(&self) -> &RandomForestConfig {
        &self.config
    }

    /// Returns the impurity criterion (`Gini` or `Entropy`).
    #[inline]
    pub fn criterion(&self) -> ClassificationCriterion {
        self.core.criterion
    }

    /// Number of inferred classes `K >= 2`.
    #[inline]
    pub fn num_classes(&self) -> usize {
        self.core.num_classes
    }

    /// Underlying [`TreeEnsemble`]: `num_outputs == 1` (class-1 probability) for binary `K == 2`,
    /// `num_outputs == K` (class `0..K` probabilities) for multiclass `K >= 3`.
    #[inline]
    pub fn ensemble(&self) -> &TreeEnsemble {
        &self.core.ensemble
    }

    /// Returns the fitted [`BinMappers`].
    #[inline]
    pub fn bin_mappers(&self) -> &BinMappers {
        &self.core.bin_mappers
    }

    /// Number of input features expected at inference.
    #[inline]
    pub fn n_features(&self) -> usize {
        self.core.n_features()
    }

    /// Number of logical trees in the forest.
    #[inline]
    pub fn num_trees(&self) -> usize {
        self.core.n_trees
    }

    /// Normalized MDI feature importances.
    #[inline]
    pub fn feature_importances(&self) -> &[f64] {
        &self.core.feature_importances
    }

    /// Exact weighted Out-of-Bag classification accuracy when `oob_score == true`.
    #[inline]
    pub fn oob_score(&self) -> Option<f64> {
        self.core.oob_score
    }

    /// Row-major `[n_rows, num_classes]` Out-of-Bag class probabilities when `oob_score == true`.
    #[inline]
    pub fn oob_decision_function(&self) -> Option<&[f64]> {
        self.core.oob_decision_function.as_deref()
    }

    /// Writes `num_classes` class probabilities summing to `1.0` into `out` for an `f32` row.
    pub fn predict_proba_row_f32_into(&self, row: &[f32], out: &mut [f64]) -> Result<()> {
        self.core.predict_proba_row_generic_into(
            row,
            out,
            "FittedRandomForestClassifier::predict_proba_row_f32_into",
        )
    }

    /// Writes `num_classes` class probabilities summing to `1.0` into `out` for an `f64` row.
    pub fn predict_proba_row_f64_into(&self, row: &[f64], out: &mut [f64]) -> Result<()> {
        self.core.predict_proba_row_generic_into(
            row,
            out,
            "FittedRandomForestClassifier::predict_proba_row_f64_into",
        )
    }

    /// Zero-allocation parallel single-traversal batch probability inference (`0`-ULP identical to
    /// `self.ensemble()`).
    pub fn predict_proba_block_into(
        &self,
        view: RowBlockView<'_>,
        out: &mut [f64],
        pool: &ThreadPool,
    ) -> Result<()> {
        self.core.predict_proba_block_into(view, out, pool)
    }

    /// Predicts row-major `[view.n_rows(), num_classes]` class probabilities.
    pub fn predict_proba_block(&self, view: RowBlockView<'_>) -> Result<Vec<f64>> {
        self.core.predict_proba_block(view)
    }

    /// Predicts row-major `[view.n_rows(), num_classes]` class probabilities for an `f32` matrix.
    pub fn predict_proba_row_major_f32(&self, view: RowMajorView<'_, f32>) -> Result<Vec<f64>> {
        self.core.predict_proba_block(RowBlockView::from(view))
    }

    /// Predicts the argmax class label for a single `f32` row.
    pub fn predict_class_row_f32(&self, row: &[f32]) -> Result<u32> {
        self.core.predict_class_row_f32(row)
    }

    /// Predicts the argmax class label for a single `f64` row.
    pub fn predict_class_row_f64(&self, row: &[f64]) -> Result<u32> {
        self.core.predict_class_row_f64(row)
    }

    /// Predicts argmax class labels for every row in `view`.
    pub fn predict_class_block(&self, view: RowBlockView<'_>) -> Result<Vec<u32>> {
        self.core.predict_class_block(view)
    }

    /// Predicts argmax class labels for a dense row-major `f32` matrix.
    pub fn predict_class_row_major_f32(&self, view: RowMajorView<'_, f32>) -> Result<Vec<u32>> {
        self.core.predict_class_block(RowBlockView::from(view))
    }
}

// ============================================================================
// ExtraTrees Regressor & Classifier
// ============================================================================

/// Extremely Randomized Trees regressor (Geurts, Ernst & Wehenkel 2006).
#[derive(Clone, Debug)]
pub struct ExtraTreesRegressor {
    config: ExtraTreesConfig,
}

impl ExtraTreesRegressor {
    /// Constructs a validated [`ExtraTreesRegressor`].
    pub fn new(config: ExtraTreesConfig) -> Result<Self> {
        config.validate()?;
        Ok(Self { config })
    }

    /// Returns the validated [`ExtraTreesConfig`].
    #[inline]
    pub fn config(&self) -> &ExtraTreesConfig {
        &self.config
    }

    /// Quantizes `view` and fits an ExtraTrees regressor.
    pub fn fit_block(
        &self,
        view: RowBlockView<'_>,
        targets: &[f32],
        options: ForestFitOptions<'_>,
    ) -> Result<FittedExtraTreesRegressor> {
        let pool = ThreadPool::from_config(&self.config.parallelism)?;
        let (dataset, mappers) = quantize_for_fit(
            view,
            options,
            &self.config.binning,
            &self.config.determinism,
            &pool,
        )?;
        self.fit_quantized_with_pool(&dataset, &mappers, targets, options.sample_weight, &pool)
    }

    /// Fits an ExtraTrees regressor from a dense row-major `f32` matrix view.
    pub fn fit_row_major_f32(
        &self,
        view: RowMajorView<'_, f32>,
        targets: &[f32],
    ) -> Result<FittedExtraTreesRegressor> {
        self.fit_block(RowBlockView::from(view), targets, ForestFitOptions::new())
    }

    /// Fits an ExtraTrees regressor directly from a pre-quantized [`QuantizedDataset`].
    pub fn fit_quantized(
        &self,
        dataset: &QuantizedDataset,
        mappers: &BinMappers,
        targets: &[f32],
        sample_weight: Option<&[f32]>,
    ) -> Result<FittedExtraTreesRegressor> {
        let pool = ThreadPool::from_config(&self.config.parallelism)?;
        self.fit_quantized_with_pool(dataset, mappers, targets, sample_weight, &pool)
    }

    fn fit_quantized_with_pool(
        &self,
        dataset: &QuantizedDataset,
        mappers: &BinMappers,
        targets: &[f32],
        sample_weight: Option<&[f32]>,
        pool: &ThreadPool,
    ) -> Result<FittedExtraTreesRegressor> {
        let spec = ForestTrainSpec {
            n_trees: self.config.n_trees,
            max_depth: self.config.max_depth.unwrap_or(MAX_FOREST_DEPTH),
            min_samples_split: self.config.min_samples_split,
            min_samples_leaf: self.config.min_samples_leaf,
            max_features: self.config.max_features.unwrap_or(MaxFeatures::All),
            min_impurity_decrease: self.config.min_impurity_decrease,
            bootstrap: self.config.bootstrap,
            max_samples: self.config.max_samples,
            oob_score: self.config.oob_score,
            strategy: SplitStrategy::ExtraRandom {
                n_random_splits: self.config.n_random_splits,
            },
            determinism: self.config.determinism,
        };
        let out = fit_forest_quantized(
            dataset,
            mappers,
            targets,
            sample_weight,
            ForestTaskInit::Regression,
            spec,
            pool,
        )?;
        Ok(FittedExtraTreesRegressor {
            config: self.config,
            ensemble: out.ensemble,
            bin_mappers: mappers.clone(),
            feature_importances: out.feature_importances,
            oob_score: out.oob_score,
            oob_predictions: out.oob_predictions,
        })
    }
}

/// Fitted Extremely Randomized Trees regression model.
#[derive(Clone, Debug)]
pub struct FittedExtraTreesRegressor {
    config: ExtraTreesConfig,
    ensemble: TreeEnsemble,
    bin_mappers: BinMappers,
    feature_importances: Vec<f64>,
    oob_score: Option<f64>,
    oob_predictions: Option<Vec<f64>>,
}

impl FittedExtraTreesRegressor {
    /// Returns the configuration used to train this ensemble.
    #[inline]
    pub fn config(&self) -> &ExtraTreesConfig {
        &self.config
    }

    /// Returns the underlying [`TreeEnsemble`] (`PostTransform::Identity`).
    #[inline]
    pub fn ensemble(&self) -> &TreeEnsemble {
        &self.ensemble
    }

    /// Returns the fitted [`BinMappers`].
    #[inline]
    pub fn bin_mappers(&self) -> &BinMappers {
        &self.bin_mappers
    }

    /// Number of input features expected at inference.
    #[inline]
    pub fn n_features(&self) -> usize {
        self.ensemble.n_features()
    }

    /// Number of trees in the ensemble.
    #[inline]
    pub fn num_trees(&self) -> usize {
        self.ensemble.num_trees()
    }

    /// Normalized MDI feature importances.
    #[inline]
    pub fn feature_importances(&self) -> &[f64] {
        &self.feature_importances
    }

    /// Exact weighted Out-of-Bag $R^2$ score when `oob_score == true`.
    #[inline]
    pub fn oob_score(&self) -> Option<f64> {
        self.oob_score
    }

    /// Per-training-row Out-of-Bag predictions when `oob_score == true`.
    #[inline]
    pub fn oob_predictions(&self) -> Option<&[f64]> {
        self.oob_predictions.as_deref()
    }

    /// Predicts a single `f32` row.
    #[inline]
    pub fn predict_row_f32(&self, row: &[f32]) -> Result<f64> {
        self.ensemble.predict_row_f32(row)
    }

    /// Predicts a single `f64` row.
    #[inline]
    pub fn predict_row_f64(&self, row: &[f64]) -> Result<f64> {
        self.ensemble.predict_row_f64(row)
    }

    /// Predicts all rows of `view`.
    pub fn predict_block(&self, view: RowBlockView<'_>) -> Result<Vec<f64>> {
        predict_reg_block_alloc(&self.ensemble, &self.config.parallelism, view)
    }

    /// Zero-allocation parallel batch prediction into `out` (`len == view.n_rows()`).
    pub fn predict_block_into(
        &self,
        view: RowBlockView<'_>,
        out: &mut [f64],
        pool: &ThreadPool,
    ) -> Result<()> {
        self.ensemble.predict_block_into(view, false, out, pool)
    }

    /// Predicts a dense row-major `f32` matrix view.
    pub fn predict_row_major_f32(&self, view: RowMajorView<'_, f32>) -> Result<Vec<f64>> {
        self.predict_block(RowBlockView::from(view))
    }
}

/// Extremely Randomized Trees classifier (Geurts, Ernst & Wehenkel 2006).
#[derive(Clone, Debug)]
pub struct ExtraTreesClassifier {
    config: ExtraTreesConfig,
    criterion: ClassificationCriterion,
}

impl ExtraTreesClassifier {
    /// Constructs a validated [`ExtraTreesClassifier`].
    pub fn new(config: ExtraTreesConfig, criterion: ClassificationCriterion) -> Result<Self> {
        config.validate()?;
        Ok(Self { config, criterion })
    }

    /// Returns the validated [`ExtraTreesConfig`].
    #[inline]
    pub fn config(&self) -> &ExtraTreesConfig {
        &self.config
    }

    /// Returns the impurity criterion (`Gini` or `Entropy`).
    #[inline]
    pub fn criterion(&self) -> ClassificationCriterion {
        self.criterion
    }

    /// Quantizes `view` and fits an ExtraTrees classifier.
    pub fn fit_block(
        &self,
        view: RowBlockView<'_>,
        targets: &[f32],
        options: ForestFitOptions<'_>,
    ) -> Result<FittedExtraTreesClassifier> {
        let pool = ThreadPool::from_config(&self.config.parallelism)?;
        let (dataset, mappers) = quantize_for_fit(
            view,
            options,
            &self.config.binning,
            &self.config.determinism,
            &pool,
        )?;
        self.fit_quantized_with_pool(&dataset, &mappers, targets, options.sample_weight, &pool)
    }

    /// Fits an ExtraTrees classifier from a dense row-major `f32` matrix view.
    pub fn fit_row_major_f32(
        &self,
        view: RowMajorView<'_, f32>,
        targets: &[f32],
    ) -> Result<FittedExtraTreesClassifier> {
        self.fit_block(RowBlockView::from(view), targets, ForestFitOptions::new())
    }

    /// Fits an ExtraTrees classifier directly from a pre-quantized [`QuantizedDataset`].
    pub fn fit_quantized(
        &self,
        dataset: &QuantizedDataset,
        mappers: &BinMappers,
        targets: &[f32],
        sample_weight: Option<&[f32]>,
    ) -> Result<FittedExtraTreesClassifier> {
        let pool = ThreadPool::from_config(&self.config.parallelism)?;
        self.fit_quantized_with_pool(dataset, mappers, targets, sample_weight, &pool)
    }

    fn fit_quantized_with_pool(
        &self,
        dataset: &QuantizedDataset,
        mappers: &BinMappers,
        targets: &[f32],
        sample_weight: Option<&[f32]>,
        pool: &ThreadPool,
    ) -> Result<FittedExtraTreesClassifier> {
        let spec = ForestTrainSpec {
            n_trees: self.config.n_trees,
            max_depth: self.config.max_depth.unwrap_or(MAX_FOREST_DEPTH),
            min_samples_split: self.config.min_samples_split,
            min_samples_leaf: self.config.min_samples_leaf,
            max_features: self.config.max_features.unwrap_or(MaxFeatures::Sqrt),
            min_impurity_decrease: self.config.min_impurity_decrease,
            bootstrap: self.config.bootstrap,
            max_samples: self.config.max_samples,
            oob_score: self.config.oob_score,
            strategy: SplitStrategy::ExtraRandom {
                n_random_splits: self.config.n_random_splits,
            },
            determinism: self.config.determinism,
        };
        let out = fit_forest_quantized(
            dataset,
            mappers,
            targets,
            sample_weight,
            ForestTaskInit::Classification(self.criterion),
            spec,
            pool,
        )?;
        Ok(FittedExtraTreesClassifier {
            config: self.config,
            core: FittedClassifierCore::from_output(
                self.criterion,
                self.config.n_trees as usize,
                mappers.clone(),
                self.config.parallelism,
                out,
            ),
        })
    }
}

/// Fitted Extremely Randomized Trees classification model.
#[derive(Clone, Debug)]
pub struct FittedExtraTreesClassifier {
    config: ExtraTreesConfig,
    core: FittedClassifierCore,
}

impl FittedExtraTreesClassifier {
    /// Returns the configuration used to train this ensemble.
    #[inline]
    pub fn config(&self) -> &ExtraTreesConfig {
        &self.config
    }

    /// Returns the impurity criterion (`Gini` or `Entropy`).
    #[inline]
    pub fn criterion(&self) -> ClassificationCriterion {
        self.core.criterion
    }

    /// Number of inferred classes `K >= 2`.
    #[inline]
    pub fn num_classes(&self) -> usize {
        self.core.num_classes
    }

    /// Underlying [`TreeEnsemble`]: `num_outputs == 1` (class-1 probability) for binary `K == 2`,
    /// `num_outputs == K` (class `0..K` probabilities) for multiclass `K >= 3`.
    #[inline]
    pub fn ensemble(&self) -> &TreeEnsemble {
        &self.core.ensemble
    }

    /// Returns the fitted [`BinMappers`].
    #[inline]
    pub fn bin_mappers(&self) -> &BinMappers {
        &self.core.bin_mappers
    }

    /// Number of input features expected at inference.
    #[inline]
    pub fn n_features(&self) -> usize {
        self.core.n_features()
    }

    /// Number of logical trees in the ensemble.
    #[inline]
    pub fn num_trees(&self) -> usize {
        self.core.n_trees
    }

    /// Normalized MDI feature importances.
    #[inline]
    pub fn feature_importances(&self) -> &[f64] {
        &self.core.feature_importances
    }

    /// Exact weighted Out-of-Bag classification accuracy when `oob_score == true`.
    #[inline]
    pub fn oob_score(&self) -> Option<f64> {
        self.core.oob_score
    }

    /// Row-major `[n_rows, num_classes]` Out-of-Bag class probabilities when `oob_score == true`.
    #[inline]
    pub fn oob_decision_function(&self) -> Option<&[f64]> {
        self.core.oob_decision_function.as_deref()
    }

    /// Writes `num_classes` class probabilities summing to `1.0` into `out` for an `f32` row.
    pub fn predict_proba_row_f32_into(&self, row: &[f32], out: &mut [f64]) -> Result<()> {
        self.core.predict_proba_row_generic_into(
            row,
            out,
            "FittedExtraTreesClassifier::predict_proba_row_f32_into",
        )
    }

    /// Writes `num_classes` class probabilities summing to `1.0` into `out` for an `f64` row.
    pub fn predict_proba_row_f64_into(&self, row: &[f64], out: &mut [f64]) -> Result<()> {
        self.core.predict_proba_row_generic_into(
            row,
            out,
            "FittedExtraTreesClassifier::predict_proba_row_f64_into",
        )
    }

    /// Zero-allocation parallel single-traversal batch probability inference (`0`-ULP identical to
    /// `self.ensemble()`).
    pub fn predict_proba_block_into(
        &self,
        view: RowBlockView<'_>,
        out: &mut [f64],
        pool: &ThreadPool,
    ) -> Result<()> {
        self.core.predict_proba_block_into(view, out, pool)
    }

    /// Predicts row-major `[view.n_rows(), num_classes]` class probabilities.
    pub fn predict_proba_block(&self, view: RowBlockView<'_>) -> Result<Vec<f64>> {
        self.core.predict_proba_block(view)
    }

    /// Predicts row-major `[view.n_rows(), num_classes]` class probabilities for an `f32` matrix.
    pub fn predict_proba_row_major_f32(&self, view: RowMajorView<'_, f32>) -> Result<Vec<f64>> {
        self.core.predict_proba_block(RowBlockView::from(view))
    }

    /// Predicts the argmax class label for a single `f32` row.
    pub fn predict_class_row_f32(&self, row: &[f32]) -> Result<u32> {
        self.core.predict_class_row_f32(row)
    }

    /// Predicts the argmax class label for a single `f64` row.
    pub fn predict_class_row_f64(&self, row: &[f64]) -> Result<u32> {
        self.core.predict_class_row_f64(row)
    }

    /// Predicts argmax class labels for every row in `view`.
    pub fn predict_class_block(&self, view: RowBlockView<'_>) -> Result<Vec<u32>> {
        self.core.predict_class_block(view)
    }

    /// Predicts argmax class labels for a dense row-major `f32` matrix.
    pub fn predict_class_row_major_f32(&self, view: RowMajorView<'_, f32>) -> Result<Vec<u32>> {
        self.core.predict_class_block(RowBlockView::from(view))
    }
}
