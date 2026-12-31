//! Supervised decision tree and forest models: CART, Random Forest, and ExtraTrees
//! (Regression & Binary/Multiclass Classification).
//!
//! Every fitted model exposes:
//! - Zero-allocation parallel `*_into` and pool-free sequential `*_seq_into` batch inference
//!   methods alongside allocating convenience wrappers,
//! - `.ensemble() -> &TreeEnsemble` and consuming `.into_ensemble() -> TreeEnsemble` for native
//!   `.arbor` / JSON / LightGBM / XGBoost codecs and TreeSHAP explainability,
//! - Subtraction-free per-node impurities via `.node_impurities()` and `.tree_node_impurities(t)`,
//! - Optional compact CSR leaf membership and sparse kernel weight evaluation (`leaf_membership`),
//! - Single-traversal `predict_proba_*` for multiclass ($K \ge 3$) that is **`0`-ULP bit-identical**
//!   to `model.ensemble().predict_block_into(...)` (`M7-Trap-FOR-04`),
//! - `0`-ULP `1T == NT` deterministic training, OOB predictions/scores, and MDI importances.

use arborsum_core::{
    ArborError, BinMappers, BinningConfig, ColMajorView, CsrView, DeterminismConfig, FeatureKind,
    FlatTree, FloatElement, ParallelismConfig, QuantizedDataset, Result, RowBlockView,
    RowMajorView, TargetSlice, ThreadPool, TreeEnsemble, WeightSlice, canonicalize_f64,
    check_slice_shape, validate_slice_no_inf,
};

use crate::builder::{
    ForestFitOutput, ForestTaskInit, ForestTrainSpec, argmax_class, fit_forest_quantized,
    validate_feature_kinds,
};
use crate::config::{
    CartConfig, ClassificationCriterion, ExtraTreesConfig, ForestFitOptions, MAX_FOREST_DEPTH,
    MaxFeatures, RandomForestConfig, SplitStrategy,
};
use crate::exact::fit_forest_exact;
use crate::impurity::{CutSelection, bitset_contains};
use crate::membership::{
    ForestLeafMembership, KernelWeightsWorkspace, PARALLEL_KERNEL_MIN_WORK, SparseKernelWeights,
    allocate_kernel_weights_workspace_for, eval_kernel_weights_block,
    eval_kernel_weights_block_into, eval_kernel_weights_block_with_workspace_into,
    eval_kernel_weights_row_into, eval_leaf_id_unchecked_inf,
};
use crate::sampling::{SamplingStrategy, TreeGroupProvenance};

/// Minimum matrix cells per worker thread before a one-shot standalone CART fit spawns
/// additional OS worker threads (`16_384` cells = `64–128 KiB` per worker amortizes OS thread
/// creation/teardown, quantization, and intra-tree barriers across `1..N` cores).
const MIN_CART_ONE_SHOT_CELLS_PER_THREAD: usize = 16_384;

/// Minimum matrix cells per worker thread for a one-shot pre-quantized standalone CART fit
/// (no upfront quantization phase; matches `MIN_HIST_CART_WORK_PER_THREAD`).
const MIN_CART_QUANTIZED_ONE_SHOT_CELLS_PER_THREAD: usize = 32_768;

/// Acquires a work-proportionally sized warm [`ThreadPool`] for standalone single-tree
/// CART convenience entrypoints (`fit_block*`, `fit_quantized*`), respecting nested-worker
/// collapse and avoiding OS thread-spawn/join overhead (`0`-ULP `1T == NT`).
fn cart_one_shot_pool(
    parallelism: &ParallelismConfig,
    n_rows: usize,
    n_cols: usize,
    cells_per_thread: usize,
) -> Result<ThreadPool> {
    let requested = ThreadPool::resolve_effective_threads(parallelism)?;
    let work_cap = n_rows
        .saturating_mul(n_cols)
        .checked_div(cells_per_thread)
        .unwrap_or(1)
        .min(n_cols.max(1))
        .max(1);
    ThreadPool::cached(requested.min(work_cap).max(1))
}

/// Maximum class count using stack scratch during single-row `predict_class_row_*` before falling
/// back to a temporary heap buffer.
const STACK_CLASS_PROBA_CAP: usize = 32;

fn reject_quantized_for_exact(strategy: SplitStrategy) -> Result<()> {
    if strategy == SplitStrategy::Exact {
        return Err(ArborError::InvalidConfig {
            field: "split_strategy",
            reason: "fit_quantized* is incompatible with SplitStrategy::Exact; use fit_block* or SplitStrategy::Histogram".to_string(),
        });
    }
    Ok(())
}

fn slice_tree_impurities<'a>(
    node_impurities: &'a [f64],
    tree_node_offsets: &[usize],
    tree_idx: usize,
) -> Result<&'a [f64]> {
    let n_trees = tree_node_offsets.len().saturating_sub(1);
    if tree_idx >= n_trees {
        return Err(ArborError::InvalidData {
            context: "tree_node_impurities",
            reason: format!("tree_idx {tree_idx} out of range 0..{n_trees}"),
        });
    }
    Ok(&node_impurities[tree_node_offsets[tree_idx]..tree_node_offsets[tree_idx + 1]])
}

/// Shared internal state for all fitted regressors (`Cart`, `RandomForest`, `ExtraTrees`).
#[derive(Clone, Debug)]
struct FittedRegressorCore {
    ensemble: TreeEnsemble,
    bin_mappers: Option<BinMappers>,
    feature_importances: Vec<f64>,
    oob_score: Option<f64>,
    oob_predictions: Option<Vec<f64>>,
    node_impurities: Vec<f64>,
    tree_node_offsets: Vec<usize>,
    leaf_membership: Option<ForestLeafMembership>,
    group_provenance: Option<TreeGroupProvenance>,
    parallelism: ParallelismConfig,
}

impl FittedRegressorCore {
    fn from_output(
        bin_mappers: Option<BinMappers>,
        parallelism: ParallelismConfig,
        output: ForestFitOutput,
    ) -> Self {
        Self {
            ensemble: output.ensemble,
            bin_mappers,
            feature_importances: output.feature_importances,
            oob_score: output.oob_score,
            oob_predictions: output.oob_predictions,
            node_impurities: output.node_impurities,
            tree_node_offsets: output.tree_node_offsets,
            leaf_membership: output.leaf_membership,
            group_provenance: output.group_provenance,
            parallelism,
        }
    }

    fn predict_block(&self, view: RowBlockView<'_>) -> Result<Vec<f64>> {
        if self.parallelism.num_threads == Some(1)
            || !self
                .ensemble
                .would_parallelize_predict(view.n_rows(), 0..self.ensemble.num_trees())
        {
            let mut out = vec![0.0_f64; view.n_rows()];
            self.ensemble
                .predict_block_seq_into(view, false, &mut out)?;
            Ok(out)
        } else {
            let pool = ThreadPool::from_config_cached(&self.parallelism)?;
            self.ensemble.predict_block(view, false, &pool)
        }
    }

    fn kernel_weights_block(
        &self,
        view: RowBlockView<'_>,
        context: &'static str,
    ) -> Result<SparseKernelWeights> {
        let work = view.n_rows().saturating_mul(self.ensemble.num_trees());
        if self.leaf_membership.is_none()
            || view.n_rows() <= 1
            || self.parallelism.num_threads == Some(1)
            || work < PARALLEL_KERNEL_MIN_WORK
        {
            eval_kernel_weights_block(
                &self.ensemble,
                1,
                self.leaf_membership.as_ref(),
                view,
                None,
                context,
            )
        } else {
            let pool = ThreadPool::from_config_cached(&self.parallelism)?;
            eval_kernel_weights_block(
                &self.ensemble,
                1,
                self.leaf_membership.as_ref(),
                view,
                Some(&pool),
                context,
            )
        }
    }
}

/// Shared internal state for all fitted classifiers (`Cart`, `RandomForest`, `ExtraTrees`).
#[derive(Clone, Debug)]
struct FittedClassifierCore {
    criterion: ClassificationCriterion,
    num_classes: usize,
    n_trees: usize,
    ensemble: TreeEnsemble,
    bin_mappers: Option<BinMappers>,
    feature_importances: Vec<f64>,
    oob_score: Option<f64>,
    oob_decision_function: Option<Vec<f64>>,
    tree_leaf_probs: Vec<f64>,
    tree_leaf_prob_offsets: Vec<usize>,
    node_impurities: Vec<f64>,
    tree_node_offsets: Vec<usize>,
    leaf_membership: Option<ForestLeafMembership>,
    group_provenance: Option<TreeGroupProvenance>,
    parallelism: ParallelismConfig,
}

impl FittedClassifierCore {
    fn from_output(
        criterion: ClassificationCriterion,
        n_trees: usize,
        bin_mappers: Option<BinMappers>,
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
            node_impurities: output.node_impurities,
            tree_node_offsets: output.tree_node_offsets,
            leaf_membership: output.leaf_membership,
            group_provenance: output.group_provenance,
            parallelism,
        }
    }

    #[inline]
    fn n_features(&self) -> usize {
        self.ensemble.n_features()
    }

    #[inline]
    fn trees_stride(&self) -> usize {
        if self.num_classes >= 3 {
            self.num_classes
        } else {
            1
        }
    }

    fn predict_proba_row_generic_into<T: FloatElement>(
        &self,
        row: &[T],
        out: &mut [f64],
        context: &'static str,
    ) -> Result<()> {
        validate_slice_no_inf(row, self.n_features(), context)?;
        if out.len() != self.num_classes {
            return Err(ArborError::ShapeMismatch {
                context,
                expected: self.num_classes,
                actual: out.len(),
            });
        }
        if self.num_classes == 2 {
            let mut p1 = self.ensemble.base_scores()[0];
            let trees = self
                .ensemble
                .flat_trees()
                .ok_or_else(|| ArborError::InvalidData {
                    context,
                    reason: "forest classifier requires a FlatTree ensemble".to_string(),
                })?;
            for tree in trees {
                p1 += eval_tree_leaf_value_unchecked_inf(tree, |f| row[f].to_f64())?;
            }
            out[0] = (1.0 - p1).max(0.0);
            out[1] = p1;
            return Ok(());
        }

        out.fill(0.0);
        let k = self.num_classes;
        let trees = self
            .ensemble
            .flat_trees()
            .ok_or_else(|| ArborError::InvalidData {
                context,
                reason: "forest classifier requires a FlatTree ensemble".to_string(),
            })?;
        for t in 0..self.n_trees {
            let lid =
                eval_leaf_id_unchecked_inf(&trees[t * k], |f| row[f].to_f64(), context)? as usize;
            let base = self.tree_leaf_prob_offsets[t] + lid * k;
            let probs = &self.tree_leaf_probs[base..base + k];
            for (dst, &p) in out.iter_mut().zip(probs) {
                *dst += p;
            }
        }
        Ok(())
    }

    fn predict_proba_block_seq_into(&self, view: RowBlockView<'_>, out: &mut [f64]) -> Result<()> {
        const CTX: &str = "predict_proba_block_seq_into";
        if view.n_cols() != self.n_features() {
            return Err(ArborError::ShapeMismatch {
                context: CTX,
                expected: self.n_features(),
                actual: view.n_cols(),
            });
        }
        let n_rows = view.n_rows();
        check_slice_shape(CTX, out.len(), n_rows, self.num_classes)?;

        if self.num_classes == 2 {
            self.ensemble
                .predict_block_seq_into(view, false, &mut out[n_rows..2 * n_rows])?;
            for r in 0..n_rows {
                let p1 = out[n_rows + r];
                out[2 * r] = (1.0 - p1).max(0.0);
                out[2 * r + 1] = p1;
            }
            return Ok(());
        }

        self.ensemble.predict_shared_topology_block_seq_into(
            self.n_trees,
            &self.tree_leaf_probs,
            &self.tree_leaf_prob_offsets,
            false,
            view,
            out,
        )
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
        check_slice_shape(CTX, out.len(), n_rows, self.num_classes)?;

        if self.num_classes == 2 {
            self.ensemble
                .predict_block_into(view, false, &mut out[n_rows..2 * n_rows], pool)?;
            for r in 0..n_rows {
                let p1 = out[n_rows + r];
                out[2 * r] = (1.0 - p1).max(0.0);
                out[2 * r + 1] = p1;
            }
            return Ok(());
        }

        self.ensemble.predict_shared_topology_block_into(
            self.n_trees,
            &self.tree_leaf_probs,
            &self.tree_leaf_prob_offsets,
            false,
            view,
            out,
            pool,
        )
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
        let would_par = if self.num_classes == 2 {
            self.ensemble
                .would_parallelize_predict(view.n_rows(), 0..self.ensemble.num_trees())
        } else {
            self.ensemble
                .would_parallelize_shared_topology(view.n_rows(), self.n_trees)
        };
        if self.parallelism.num_threads == Some(1) || !would_par {
            self.predict_proba_block_seq_into(view, &mut out)?;
        } else {
            let pool = ThreadPool::from_config_cached(&self.parallelism)?;
            self.predict_proba_block_into(view, &mut out, &pool)?;
        }
        Ok(out)
    }

    fn predict_class_row_f32(&self, row: &[f32]) -> Result<u32> {
        if self.num_classes <= STACK_CLASS_PROBA_CAP {
            let mut buf = [0.0_f64; STACK_CLASS_PROBA_CAP];
            let slice = &mut buf[..self.num_classes];
            self.predict_proba_row_generic_into(row, slice, "predict_class_row_f32")?;
            return Ok(argmax_class(slice));
        }
        let mut buf = vec![0.0_f64; self.num_classes];
        self.predict_proba_row_generic_into(row, &mut buf, "predict_class_row_f32")?;
        Ok(argmax_class(&buf))
    }

    fn predict_class_row_f64(&self, row: &[f64]) -> Result<u32> {
        if self.num_classes <= STACK_CLASS_PROBA_CAP {
            let mut buf = [0.0_f64; STACK_CLASS_PROBA_CAP];
            let slice = &mut buf[..self.num_classes];
            self.predict_proba_row_generic_into(row, slice, "predict_class_row_f64")?;
            return Ok(argmax_class(slice));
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

    fn kernel_weights_block(
        &self,
        view: RowBlockView<'_>,
        context: &'static str,
    ) -> Result<SparseKernelWeights> {
        let work = view.n_rows().saturating_mul(self.n_trees);
        if self.leaf_membership.is_none()
            || view.n_rows() <= 1
            || self.parallelism.num_threads == Some(1)
            || work < PARALLEL_KERNEL_MIN_WORK
        {
            eval_kernel_weights_block(
                &self.ensemble,
                self.trees_stride(),
                self.leaf_membership.as_ref(),
                view,
                None,
                context,
            )
        } else {
            let pool = ThreadPool::from_config_cached(&self.parallelism)?;
            eval_kernel_weights_block(
                &self.ensemble,
                self.trees_stride(),
                self.leaf_membership.as_ref(),
                view,
                Some(&pool),
                context,
            )
        }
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

/// Macro generating the common fitted regressor methods delegating cleanly to `self.core`.
macro_rules! impl_fitted_regressor_methods {
    ($ty:ident, $name:literal) => {
        impl $ty {
            /// Returns the underlying [`TreeEnsemble`] (`PostTransform::Identity`).
            #[inline]
            pub fn ensemble(&self) -> &TreeEnsemble {
                &self.core.ensemble
            }

            /// Consumes `self`, returning the underlying [`TreeEnsemble`].
            #[inline]
            pub fn into_ensemble(self) -> TreeEnsemble {
                self.core.ensemble
            }

            /// Returns the fitted [`BinMappers`] (`Some` for `Histogram`, `None` for `Exact`).
            #[inline]
            pub fn bin_mappers(&self) -> Option<&BinMappers> {
                self.core.bin_mappers.as_ref()
            }

            /// Number of input features expected at inference.
            #[inline]
            pub fn n_features(&self) -> usize {
                self.core.ensemble.n_features()
            }

            /// Number of trees in the ensemble.
            #[inline]
            pub fn num_trees(&self) -> usize {
                self.core.ensemble.num_trees()
            }

            /// Normalized Mean Decrease in Impurity (MDI) feature importances summing to `1.0`
            /// (or all `0.0` for stumps).
            #[inline]
            pub fn feature_importances(&self) -> &[f64] {
                &self.core.feature_importances
            }

            /// Flat per-node impurities concatenated across all logical trees, aligned 1:1 with
            /// each tree's BFS `FlatTree::nodes()`.
            #[inline]
            pub fn node_impurities(&self) -> &[f64] {
                &self.core.node_impurities
            }

            /// Returns per-node impurities for logical tree `tree_idx`.
            ///
            /// # Errors
            /// Returns [`ArborError::InvalidData`] if `tree_idx >= self.num_trees()`.
            #[inline]
            pub fn tree_node_impurities(&self, tree_idx: usize) -> Result<&[f64]> {
                slice_tree_impurities(
                    &self.core.node_impurities,
                    &self.core.tree_node_offsets,
                    tree_idx,
                )
            }

            /// Returns compact CSR leaf membership when `leaf_membership == true`.
            #[inline]
            pub fn leaf_membership(&self) -> Option<&ForestLeafMembership> {
                self.core.leaf_membership.as_ref()
            }

            /// Predicts a single `f32` row.
            ///
            /// # Errors
            /// Propagates any shape or invalid-float error.
            #[inline]
            pub fn predict_row_f32(&self, row: &[f32]) -> Result<f64> {
                self.core.ensemble.predict_row_f32(row)
            }

            /// Predicts a single `f64` row.
            ///
            /// # Errors
            /// Propagates any shape or invalid-float error.
            #[inline]
            pub fn predict_row_f64(&self, row: &[f64]) -> Result<f64> {
                self.core.ensemble.predict_row_f64(row)
            }

            /// Predicts all rows of `view`, allocating the output vector.
            ///
            /// # Errors
            /// Propagates any shape, invalid-float, or pool error.
            pub fn predict_block(&self, view: RowBlockView<'_>) -> Result<Vec<f64>> {
                self.core.predict_block(view)
            }

            /// Zero-allocation parallel batch prediction into `out` (`len == view.n_rows()`).
            ///
            /// # Errors
            /// Propagates any shape or invalid-float error.
            pub fn predict_block_into(
                &self,
                view: RowBlockView<'_>,
                out: &mut [f64],
                pool: &ThreadPool,
            ) -> Result<()> {
                self.core
                    .ensemble
                    .predict_block_into(view, false, out, pool)
            }

            /// Pool-free sequential batch prediction over any [`RowBlockView`] into `out`.
            ///
            /// # Errors
            /// Propagates any shape or invalid-float error.
            pub fn predict_block_seq_into(
                &self,
                view: RowBlockView<'_>,
                out: &mut [f64],
            ) -> Result<()> {
                self.core.ensemble.predict_block_seq_into(view, false, out)
            }

            /// Pool-free sequential batch prediction over a dense row-major `f32` matrix view.
            ///
            /// # Errors
            /// Propagates any shape or invalid-float error.
            pub fn predict_row_major_f32_seq_into(
                &self,
                view: RowMajorView<'_, f32>,
                out: &mut [f64],
            ) -> Result<()> {
                self.core
                    .ensemble
                    .predict_row_major_f32_seq_into(view, false, out)
            }

            /// Pool-free sequential batch prediction over a dense row-major `f64` matrix view.
            ///
            /// # Errors
            /// Propagates any shape or invalid-float error.
            pub fn predict_row_major_f64_seq_into(
                &self,
                view: RowMajorView<'_, f64>,
                out: &mut [f64],
            ) -> Result<()> {
                self.core
                    .ensemble
                    .predict_row_major_f64_seq_into(view, false, out)
            }

            /// Pool-free sequential batch prediction over a column-major `f32` matrix view.
            ///
            /// # Errors
            /// Propagates any shape or invalid-float error.
            pub fn predict_col_major_f32_seq_into(
                &self,
                view: ColMajorView<'_, f32>,
                out: &mut [f64],
            ) -> Result<()> {
                self.core
                    .ensemble
                    .predict_col_major_f32_seq_into(view, false, out)
            }

            /// Pool-free sequential batch prediction over a column-major `f64` matrix view.
            ///
            /// # Errors
            /// Propagates any shape or invalid-float error.
            pub fn predict_col_major_f64_seq_into(
                &self,
                view: ColMajorView<'_, f64>,
                out: &mut [f64],
            ) -> Result<()> {
                self.core
                    .ensemble
                    .predict_col_major_f64_seq_into(view, false, out)
            }

            /// Pool-free sequential batch prediction over a CSR `f32` matrix view.
            ///
            /// # Errors
            /// Propagates any shape or invalid-float error.
            pub fn predict_csr_f32_seq_into(
                &self,
                view: CsrView<'_, f32>,
                out: &mut [f64],
            ) -> Result<()> {
                self.core
                    .ensemble
                    .predict_csr_f32_seq_into(view, false, out)
            }

            /// Pool-free sequential batch prediction over a CSR `f64` matrix view.
            ///
            /// # Errors
            /// Propagates any shape or invalid-float error.
            pub fn predict_csr_f64_seq_into(
                &self,
                view: CsrView<'_, f64>,
                out: &mut [f64],
            ) -> Result<()> {
                self.core
                    .ensemble
                    .predict_csr_f64_seq_into(view, false, out)
            }

            /// Convenience wrapper predicting a dense row-major `f32` matrix view.
            ///
            /// # Errors
            /// Propagates any shape, invalid-float, or pool error.
            pub fn predict_row_major_f32(&self, view: RowMajorView<'_, f32>) -> Result<Vec<f64>> {
                self.predict_block(RowBlockView::from(view))
            }

            /// Convenience wrapper predicting a dense row-major `f64` matrix view.
            ///
            /// # Errors
            /// Propagates any shape, invalid-float, or pool error.
            pub fn predict_row_major_f64(&self, view: RowMajorView<'_, f64>) -> Result<Vec<f64>> {
                self.predict_block(RowBlockView::from(view))
            }

            /// Evaluates dense forest kernel weights $\alpha_i(x)$ for an `f32` row into `out`.
            ///
            /// # Errors
            /// Returns [`ArborError::InvalidConfig`] if `leaf_membership == false`, or shape/float errors.
            pub fn kernel_weights_row_f32_into(&self, row: &[f32], out: &mut [f64]) -> Result<()> {
                eval_kernel_weights_row_into(
                    &self.core.ensemble,
                    1,
                    self.core.leaf_membership.as_ref(),
                    row,
                    out,
                    concat!($name, "::kernel_weights_row_f32_into"),
                )
            }

            /// Evaluates dense forest kernel weights $\alpha_i(x)$ for an `f64` row into `out`.
            ///
            /// # Errors
            /// Returns [`ArborError::InvalidConfig`] if `leaf_membership == false`, or shape/float errors.
            pub fn kernel_weights_row_f64_into(&self, row: &[f64], out: &mut [f64]) -> Result<()> {
                eval_kernel_weights_row_into(
                    &self.core.ensemble,
                    1,
                    self.core.leaf_membership.as_ref(),
                    row,
                    out,
                    concat!($name, "::kernel_weights_row_f64_into"),
                )
            }

            /// Evaluates sparse CSR kernel weights for all query rows in `view`.
            ///
            /// # Errors
            /// Returns [`ArborError::InvalidConfig`] if `leaf_membership == false`, or shape/float errors.
            pub fn kernel_weights_block(
                &self,
                view: RowBlockView<'_>,
            ) -> Result<SparseKernelWeights> {
                self.core
                    .kernel_weights_block(view, concat!($name, "::kernel_weights_block"))
            }

            /// Evaluates sparse CSR kernel weights for all query rows in `view` using `pool`.
            ///
            /// # Errors
            /// Returns [`ArborError::InvalidConfig`] if `leaf_membership == false`, or shape/float errors.
            pub fn kernel_weights_block_with_pool(
                &self,
                view: RowBlockView<'_>,
                pool: &ThreadPool,
            ) -> Result<SparseKernelWeights> {
                eval_kernel_weights_block(
                    &self.core.ensemble,
                    1,
                    self.core.leaf_membership.as_ref(),
                    view,
                    Some(pool),
                    concat!($name, "::kernel_weights_block_with_pool"),
                )
            }

            /// Pool-free sequential sparse CSR kernel weight evaluation over `view`.
            ///
            /// # Errors
            /// Returns [`ArborError::InvalidConfig`] if `leaf_membership == false`, or shape/float errors.
            pub fn kernel_weights_block_seq(
                &self,
                view: RowBlockView<'_>,
            ) -> Result<SparseKernelWeights> {
                eval_kernel_weights_block(
                    &self.core.ensemble,
                    1,
                    self.core.leaf_membership.as_ref(),
                    view,
                    None,
                    concat!($name, "::kernel_weights_block_seq"),
                )
            }

            /// Pre-allocates a reusable [`KernelWeightsWorkspace`] sized for this model's leaf
            /// membership, up to `max_query_rows` queries, and `max_threads` worker threads.
            ///
            /// # Errors
            /// Returns [`ArborError::InvalidConfig`] if `leaf_membership == false` or `max_threads == 0`.
            pub fn allocate_kernel_weights_workspace(
                &self,
                max_query_rows: usize,
                max_threads: usize,
            ) -> Result<KernelWeightsWorkspace> {
                allocate_kernel_weights_workspace_for(
                    self.core.leaf_membership.as_ref(),
                    max_query_rows,
                    max_threads,
                )
            }

            /// Evaluates sparse CSR kernel weights into reusable `out` using pre-allocated
            /// `workspace` and `pool` with zero heap allocations.
            ///
            /// # Errors
            /// Fails closed on missing `leaf_membership`, workspace mismatch, shape, or float errors.
            pub fn kernel_weights_block_with_workspace_into(
                &self,
                view: RowBlockView<'_>,
                workspace: &mut KernelWeightsWorkspace,
                out: &mut SparseKernelWeights,
                pool: &ThreadPool,
            ) -> Result<()> {
                eval_kernel_weights_block_with_workspace_into(
                    &self.core.ensemble,
                    1,
                    self.core.leaf_membership.as_ref(),
                    view,
                    workspace,
                    out,
                    Some(pool),
                    concat!($name, "::kernel_weights_block_with_workspace_into"),
                )
            }

            /// Pool-free sequential sparse CSR kernel weight evaluation into reusable `out` using
            /// pre-allocated `workspace` with zero heap allocations.
            ///
            /// # Errors
            /// Fails closed on missing `leaf_membership`, workspace mismatch, shape, or float errors.
            pub fn kernel_weights_block_seq_with_workspace_into(
                &self,
                view: RowBlockView<'_>,
                workspace: &mut KernelWeightsWorkspace,
                out: &mut SparseKernelWeights,
            ) -> Result<()> {
                eval_kernel_weights_block_with_workspace_into(
                    &self.core.ensemble,
                    1,
                    self.core.leaf_membership.as_ref(),
                    view,
                    workspace,
                    out,
                    None,
                    concat!($name, "::kernel_weights_block_seq_with_workspace_into"),
                )
            }

            /// Evaluates sparse CSR kernel weights in parallel over `pool` into reusable `out`
            /// without requiring an explicit [`KernelWeightsWorkspace`].
            ///
            /// # Errors
            /// Fails closed on missing `leaf_membership`, shape, or float errors.
            pub fn kernel_weights_block_into(
                &self,
                view: RowBlockView<'_>,
                out: &mut SparseKernelWeights,
                pool: &ThreadPool,
            ) -> Result<()> {
                eval_kernel_weights_block_into(
                    &self.core.ensemble,
                    1,
                    self.core.leaf_membership.as_ref(),
                    view,
                    out,
                    Some(pool),
                    concat!($name, "::kernel_weights_block_into"),
                )
            }

            /// Pool-free sequential sparse CSR kernel weight evaluation into reusable `out`
            /// without requiring an explicit [`KernelWeightsWorkspace`].
            ///
            /// # Errors
            /// Fails closed on missing `leaf_membership`, shape, or float errors.
            pub fn kernel_weights_block_seq_into(
                &self,
                view: RowBlockView<'_>,
                out: &mut SparseKernelWeights,
            ) -> Result<()> {
                eval_kernel_weights_block_into(
                    &self.core.ensemble,
                    1,
                    self.core.leaf_membership.as_ref(),
                    view,
                    out,
                    None,
                    concat!($name, "::kernel_weights_block_seq_into"),
                )
            }
        }
    };
}

/// Macro generating the common fitted classifier methods delegating cleanly to `self.core`.
macro_rules! impl_fitted_classifier_methods {
    ($ty:ident, $name:literal) => {
        impl $ty {
            /// Returns the impurity criterion (`Gini`, `Entropy`, or `EntropyLn`).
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

            /// Consumes `self`, returning the underlying [`TreeEnsemble`].
            #[inline]
            pub fn into_ensemble(self) -> TreeEnsemble {
                self.core.ensemble
            }

            /// Returns the fitted [`BinMappers`] (`Some` for `Histogram`, `None` for `Exact`).
            #[inline]
            pub fn bin_mappers(&self) -> Option<&BinMappers> {
                self.core.bin_mappers.as_ref()
            }

            /// Number of input features expected at inference.
            #[inline]
            pub fn n_features(&self) -> usize {
                self.core.n_features()
            }

            /// Number of logical decision trees.
            #[inline]
            pub fn num_trees(&self) -> usize {
                self.core.n_trees
            }

            /// Normalized MDI feature importances.
            #[inline]
            pub fn feature_importances(&self) -> &[f64] {
                &self.core.feature_importances
            }

            /// Flat per-node impurities concatenated across all logical trees, aligned 1:1 with
            /// each logical tree's BFS `FlatTree::nodes()`.
            #[inline]
            pub fn node_impurities(&self) -> &[f64] {
                &self.core.node_impurities
            }

            /// Returns per-node impurities for logical tree `tree_idx`.
            ///
            /// # Errors
            /// Returns [`ArborError::InvalidData`] if `tree_idx >= self.num_trees()`.
            #[inline]
            pub fn tree_node_impurities(&self, tree_idx: usize) -> Result<&[f64]> {
                slice_tree_impurities(
                    &self.core.node_impurities,
                    &self.core.tree_node_offsets,
                    tree_idx,
                )
            }

            /// Returns compact CSR leaf membership when `leaf_membership == true`.
            #[inline]
            pub fn leaf_membership(&self) -> Option<&ForestLeafMembership> {
                self.core.leaf_membership.as_ref()
            }

            /// Writes `num_classes` class probabilities summing to `1.0` for an `f32` row.
            ///
            /// # Errors
            /// Propagates any shape or invalid-float error.
            pub fn predict_proba_row_f32_into(&self, row: &[f32], out: &mut [f64]) -> Result<()> {
                self.core.predict_proba_row_generic_into(
                    row,
                    out,
                    concat!($name, "::predict_proba_row_f32_into"),
                )
            }

            /// Writes `num_classes` class probabilities summing to `1.0` for an `f64` row.
            ///
            /// # Errors
            /// Propagates any shape or invalid-float error.
            pub fn predict_proba_row_f64_into(&self, row: &[f64], out: &mut [f64]) -> Result<()> {
                self.core.predict_proba_row_generic_into(
                    row,
                    out,
                    concat!($name, "::predict_proba_row_f64_into"),
                )
            }

            /// Zero-allocation parallel single-traversal batch probability inference (`0`-ULP
            /// identical to `self.ensemble()`).
            ///
            /// # Errors
            /// Propagates any shape or invalid-float error.
            pub fn predict_proba_block_into(
                &self,
                view: RowBlockView<'_>,
                out: &mut [f64],
                pool: &ThreadPool,
            ) -> Result<()> {
                self.core.predict_proba_block_into(view, out, pool)
            }

            /// Pool-free sequential single-traversal batch probability inference over any
            /// [`RowBlockView`] into `out`.
            ///
            /// # Errors
            /// Propagates any shape or invalid-float error.
            pub fn predict_proba_block_seq_into(
                &self,
                view: RowBlockView<'_>,
                out: &mut [f64],
            ) -> Result<()> {
                self.core.predict_proba_block_seq_into(view, out)
            }

            /// Pool-free sequential batch probability inference over a row-major `f32` matrix view.
            ///
            /// # Errors
            /// Propagates any shape or invalid-float error.
            pub fn predict_proba_row_major_f32_seq_into(
                &self,
                view: RowMajorView<'_, f32>,
                out: &mut [f64],
            ) -> Result<()> {
                self.core
                    .predict_proba_block_seq_into(RowBlockView::from(view), out)
            }

            /// Pool-free sequential batch probability inference over a row-major `f64` matrix view.
            ///
            /// # Errors
            /// Propagates any shape or invalid-float error.
            pub fn predict_proba_row_major_f64_seq_into(
                &self,
                view: RowMajorView<'_, f64>,
                out: &mut [f64],
            ) -> Result<()> {
                self.core
                    .predict_proba_block_seq_into(RowBlockView::from(view), out)
            }

            /// Pool-free sequential batch probability inference over a column-major `f32` matrix view.
            ///
            /// # Errors
            /// Propagates any shape or invalid-float error.
            pub fn predict_proba_col_major_f32_seq_into(
                &self,
                view: ColMajorView<'_, f32>,
                out: &mut [f64],
            ) -> Result<()> {
                self.core
                    .predict_proba_block_seq_into(RowBlockView::from(view), out)
            }

            /// Pool-free sequential batch probability inference over a column-major `f64` matrix view.
            ///
            /// # Errors
            /// Propagates any shape or invalid-float error.
            pub fn predict_proba_col_major_f64_seq_into(
                &self,
                view: ColMajorView<'_, f64>,
                out: &mut [f64],
            ) -> Result<()> {
                self.core
                    .predict_proba_block_seq_into(RowBlockView::from(view), out)
            }

            /// Pool-free sequential batch probability inference over a CSR `f32` matrix view.
            ///
            /// # Errors
            /// Propagates any shape or invalid-float error.
            pub fn predict_proba_csr_f32_seq_into(
                &self,
                view: CsrView<'_, f32>,
                out: &mut [f64],
            ) -> Result<()> {
                self.core
                    .predict_proba_block_seq_into(RowBlockView::from(view), out)
            }

            /// Pool-free sequential batch probability inference over a CSR `f64` matrix view.
            ///
            /// # Errors
            /// Propagates any shape or invalid-float error.
            pub fn predict_proba_csr_f64_seq_into(
                &self,
                view: CsrView<'_, f64>,
                out: &mut [f64],
            ) -> Result<()> {
                self.core
                    .predict_proba_block_seq_into(RowBlockView::from(view), out)
            }

            /// Predicts row-major `[view.n_rows(), num_classes]` class probabilities.
            ///
            /// # Errors
            /// Propagates any shape, invalid-float, or pool error.
            pub fn predict_proba_block(&self, view: RowBlockView<'_>) -> Result<Vec<f64>> {
                self.core.predict_proba_block(view)
            }

            /// Predicts row-major `[view.n_rows(), num_classes]` class probabilities for an `f32` matrix.
            ///
            /// # Errors
            /// Propagates any shape, invalid-float, or pool error.
            pub fn predict_proba_row_major_f32(
                &self,
                view: RowMajorView<'_, f32>,
            ) -> Result<Vec<f64>> {
                self.core.predict_proba_block(RowBlockView::from(view))
            }

            /// Predicts row-major `[view.n_rows(), num_classes]` class probabilities for an `f64` matrix.
            ///
            /// # Errors
            /// Propagates any shape, invalid-float, or pool error.
            pub fn predict_proba_row_major_f64(
                &self,
                view: RowMajorView<'_, f64>,
            ) -> Result<Vec<f64>> {
                self.core.predict_proba_block(RowBlockView::from(view))
            }

            /// Predicts the argmax class label (`0..num_classes`) for a single `f32` row.
            ///
            /// # Errors
            /// Propagates any shape or invalid-float error.
            pub fn predict_class_row_f32(&self, row: &[f32]) -> Result<u32> {
                self.core.predict_class_row_f32(row)
            }

            /// Predicts the argmax class label (`0..num_classes`) for a single `f64` row.
            ///
            /// # Errors
            /// Propagates any shape or invalid-float error.
            pub fn predict_class_row_f64(&self, row: &[f64]) -> Result<u32> {
                self.core.predict_class_row_f64(row)
            }

            /// Predicts argmax class labels for every row in `view`.
            ///
            /// # Errors
            /// Propagates any shape, invalid-float, or pool error.
            pub fn predict_class_block(&self, view: RowBlockView<'_>) -> Result<Vec<u32>> {
                self.core.predict_class_block(view)
            }

            /// Predicts argmax class labels for a row-major `f32` matrix.
            ///
            /// # Errors
            /// Propagates any shape, invalid-float, or pool error.
            pub fn predict_class_row_major_f32(
                &self,
                view: RowMajorView<'_, f32>,
            ) -> Result<Vec<u32>> {
                self.core.predict_class_block(RowBlockView::from(view))
            }

            /// Predicts argmax class labels for a row-major `f64` matrix.
            ///
            /// # Errors
            /// Propagates any shape, invalid-float, or pool error.
            pub fn predict_class_row_major_f64(
                &self,
                view: RowMajorView<'_, f64>,
            ) -> Result<Vec<u32>> {
                self.core.predict_class_block(RowBlockView::from(view))
            }

            /// Evaluates dense forest kernel weights $\alpha_i(x)$ for an `f32` row into `out`.
            ///
            /// # Errors
            /// Returns [`ArborError::InvalidConfig`] if `leaf_membership == false`, or shape/float errors.
            pub fn kernel_weights_row_f32_into(&self, row: &[f32], out: &mut [f64]) -> Result<()> {
                eval_kernel_weights_row_into(
                    &self.core.ensemble,
                    self.core.trees_stride(),
                    self.core.leaf_membership.as_ref(),
                    row,
                    out,
                    concat!($name, "::kernel_weights_row_f32_into"),
                )
            }

            /// Evaluates dense forest kernel weights $\alpha_i(x)$ for an `f64` row into `out`.
            ///
            /// # Errors
            /// Returns [`ArborError::InvalidConfig`] if `leaf_membership == false`, or shape/float errors.
            pub fn kernel_weights_row_f64_into(&self, row: &[f64], out: &mut [f64]) -> Result<()> {
                eval_kernel_weights_row_into(
                    &self.core.ensemble,
                    self.core.trees_stride(),
                    self.core.leaf_membership.as_ref(),
                    row,
                    out,
                    concat!($name, "::kernel_weights_row_f64_into"),
                )
            }

            /// Evaluates sparse CSR kernel weights for all query rows in `view`.
            ///
            /// # Errors
            /// Returns [`ArborError::InvalidConfig`] if `leaf_membership == false`, or shape/float errors.
            pub fn kernel_weights_block(
                &self,
                view: RowBlockView<'_>,
            ) -> Result<SparseKernelWeights> {
                self.core
                    .kernel_weights_block(view, concat!($name, "::kernel_weights_block"))
            }

            /// Evaluates sparse CSR kernel weights for all query rows in `view` using `pool`.
            ///
            /// # Errors
            /// Returns [`ArborError::InvalidConfig`] if `leaf_membership == false`, or shape/float errors.
            pub fn kernel_weights_block_with_pool(
                &self,
                view: RowBlockView<'_>,
                pool: &ThreadPool,
            ) -> Result<SparseKernelWeights> {
                eval_kernel_weights_block(
                    &self.core.ensemble,
                    self.core.trees_stride(),
                    self.core.leaf_membership.as_ref(),
                    view,
                    Some(pool),
                    concat!($name, "::kernel_weights_block_with_pool"),
                )
            }

            /// Pool-free sequential sparse CSR kernel weight evaluation over `view`.
            ///
            /// # Errors
            /// Returns [`ArborError::InvalidConfig`] if `leaf_membership == false`, or shape/float errors.
            pub fn kernel_weights_block_seq(
                &self,
                view: RowBlockView<'_>,
            ) -> Result<SparseKernelWeights> {
                eval_kernel_weights_block(
                    &self.core.ensemble,
                    self.core.trees_stride(),
                    self.core.leaf_membership.as_ref(),
                    view,
                    None,
                    concat!($name, "::kernel_weights_block_seq"),
                )
            }

            /// Pre-allocates a reusable [`KernelWeightsWorkspace`] sized for this model's leaf
            /// membership, up to `max_query_rows` queries, and `max_threads` worker threads.
            ///
            /// # Errors
            /// Returns [`ArborError::InvalidConfig`] if `leaf_membership == false` or `max_threads == 0`.
            pub fn allocate_kernel_weights_workspace(
                &self,
                max_query_rows: usize,
                max_threads: usize,
            ) -> Result<KernelWeightsWorkspace> {
                allocate_kernel_weights_workspace_for(
                    self.core.leaf_membership.as_ref(),
                    max_query_rows,
                    max_threads,
                )
            }

            /// Evaluates sparse CSR kernel weights into reusable `out` using pre-allocated
            /// `workspace` and `pool` with zero heap allocations.
            ///
            /// # Errors
            /// Fails closed on missing `leaf_membership`, workspace mismatch, shape, or float errors.
            pub fn kernel_weights_block_with_workspace_into(
                &self,
                view: RowBlockView<'_>,
                workspace: &mut KernelWeightsWorkspace,
                out: &mut SparseKernelWeights,
                pool: &ThreadPool,
            ) -> Result<()> {
                eval_kernel_weights_block_with_workspace_into(
                    &self.core.ensemble,
                    self.core.trees_stride(),
                    self.core.leaf_membership.as_ref(),
                    view,
                    workspace,
                    out,
                    Some(pool),
                    concat!($name, "::kernel_weights_block_with_workspace_into"),
                )
            }

            /// Pool-free sequential sparse CSR kernel weight evaluation into reusable `out` using
            /// pre-allocated `workspace` with zero heap allocations.
            ///
            /// # Errors
            /// Fails closed on missing `leaf_membership`, workspace mismatch, shape, or float errors.
            pub fn kernel_weights_block_seq_with_workspace_into(
                &self,
                view: RowBlockView<'_>,
                workspace: &mut KernelWeightsWorkspace,
                out: &mut SparseKernelWeights,
            ) -> Result<()> {
                eval_kernel_weights_block_with_workspace_into(
                    &self.core.ensemble,
                    self.core.trees_stride(),
                    self.core.leaf_membership.as_ref(),
                    view,
                    workspace,
                    out,
                    None,
                    concat!($name, "::kernel_weights_block_seq_with_workspace_into"),
                )
            }

            /// Evaluates sparse CSR kernel weights in parallel over `pool` into reusable `out`
            /// without requiring an explicit [`KernelWeightsWorkspace`].
            ///
            /// # Errors
            /// Fails closed on missing `leaf_membership`, shape, or float errors.
            pub fn kernel_weights_block_into(
                &self,
                view: RowBlockView<'_>,
                out: &mut SparseKernelWeights,
                pool: &ThreadPool,
            ) -> Result<()> {
                eval_kernel_weights_block_into(
                    &self.core.ensemble,
                    self.core.trees_stride(),
                    self.core.leaf_membership.as_ref(),
                    view,
                    out,
                    Some(pool),
                    concat!($name, "::kernel_weights_block_into"),
                )
            }

            /// Pool-free sequential sparse CSR kernel weight evaluation into reusable `out`
            /// without requiring an explicit [`KernelWeightsWorkspace`].
            ///
            /// # Errors
            /// Fails closed on missing `leaf_membership`, shape, or float errors.
            pub fn kernel_weights_block_seq_into(
                &self,
                view: RowBlockView<'_>,
                out: &mut SparseKernelWeights,
            ) -> Result<()> {
                eval_kernel_weights_block_into(
                    &self.core.ensemble,
                    self.core.trees_stride(),
                    self.core.leaf_membership.as_ref(),
                    view,
                    out,
                    None,
                    concat!($name, "::kernel_weights_block_seq_into"),
                )
            }
        }
    };
}

/// Macro generating the symmetric `f32`/`f64`/`FloatSlice` and `*_with_pool` training entrypoints
/// on all 6 supervised trainers.
macro_rules! impl_supervised_trainer_entrypoints {
    ($trainer:ident, $fitted:ident, cart) => {
        impl_supervised_trainer_entrypoints!(
            @inner $trainer,
            $fitted,
            |cfg: &ParallelismConfig, n_rows: usize, n_cols: usize| {
                cart_one_shot_pool(cfg, n_rows, n_cols, MIN_CART_ONE_SHOT_CELLS_PER_THREAD)
            },
            |cfg: &ParallelismConfig, n_rows: usize, n_cols: usize| {
                cart_one_shot_pool(cfg, n_rows, n_cols, MIN_CART_QUANTIZED_ONE_SHOT_CELLS_PER_THREAD)
            }
        );
    };
    ($trainer:ident, $fitted:ident, forest) => {
        impl_supervised_trainer_entrypoints!(
            @inner $trainer,
            $fitted,
            |cfg: &ParallelismConfig, _n_rows: usize, _n_cols: usize| {
                ThreadPool::from_config_cached(cfg)
            },
            |cfg: &ParallelismConfig, _n_rows: usize, _n_cols: usize| {
                ThreadPool::from_config_cached(cfg)
            }
        );
    };
    (@inner $trainer:ident, $fitted:ident, $block_pool:expr, $quant_pool:expr) => {
        impl $trainer {
            /// Fits from `view` with `f32` targets using the trainer's configured thread pool.
            ///
            /// # Errors
            /// Returns [`ArborError`] on invalid data, targets, weights, or configuration.
            pub fn fit_block(
                &self,
                view: RowBlockView<'_>,
                targets: &[f32],
                options: ForestFitOptions<'_>,
            ) -> Result<$fitted> {
                let pool = ($block_pool)(&self.config.parallelism, view.n_rows(), view.n_cols())?;
                self.fit_block_with_pool(view, targets, options, &pool)
            }

            /// Fits from `view` with `f32` targets using an existing [`ThreadPool`].
            ///
            /// # Errors
            /// Returns [`ArborError`] on invalid data, targets, weights, or configuration.
            pub fn fit_block_with_pool(
                &self,
                view: RowBlockView<'_>,
                targets: &[f32],
                options: ForestFitOptions<'_>,
                pool: &ThreadPool,
            ) -> Result<$fitted> {
                self.fit_block_targets_with_pool(
                    view,
                    TargetSlice::from_f32(targets),
                    options,
                    pool,
                )
            }

            /// Fits from `view` with native `f64` targets using the trainer's configured thread pool.
            ///
            /// # Errors
            /// Returns [`ArborError`] on invalid data, targets, weights, or configuration.
            pub fn fit_block_f64(
                &self,
                view: RowBlockView<'_>,
                targets: &[f64],
                options: ForestFitOptions<'_>,
            ) -> Result<$fitted> {
                let pool = ($block_pool)(&self.config.parallelism, view.n_rows(), view.n_cols())?;
                self.fit_block_f64_with_pool(view, targets, options, &pool)
            }

            /// Fits from `view` with native `f64` targets using an existing [`ThreadPool`].
            ///
            /// # Errors
            /// Returns [`ArborError`] on invalid data, targets, weights, or configuration.
            pub fn fit_block_f64_with_pool(
                &self,
                view: RowBlockView<'_>,
                targets: &[f64],
                options: ForestFitOptions<'_>,
                pool: &ThreadPool,
            ) -> Result<$fitted> {
                self.fit_block_targets_with_pool(
                    view,
                    TargetSlice::from_f64(targets),
                    options,
                    pool,
                )
            }

            /// Fits from a dense row-major `f32` matrix view with `f32` targets.
            ///
            /// # Errors
            /// Propagates any error from [`Self::fit_block`].
            pub fn fit_row_major_f32(
                &self,
                view: RowMajorView<'_, f32>,
                targets: &[f32],
            ) -> Result<$fitted> {
                self.fit_block(RowBlockView::from(view), targets, ForestFitOptions::new())
            }

            /// Fits from a dense row-major `f64` matrix view with native `f64` targets.
            ///
            /// # Errors
            /// Propagates any error from [`Self::fit_block_f64`].
            pub fn fit_row_major_f64(
                &self,
                view: RowMajorView<'_, f64>,
                targets: &[f64],
            ) -> Result<$fitted> {
                self.fit_block_f64(RowBlockView::from(view), targets, ForestFitOptions::new())
            }

            /// Fits directly from a pre-quantized [`QuantizedDataset`] with `f32` targets and
            /// optional `f32` sample weights.
            ///
            /// # Errors
            /// Returns [`ArborError::InvalidConfig`] if `split_strategy == SplitStrategy::Exact`,
            /// or any data/validation error.
            pub fn fit_quantized(
                &self,
                dataset: &QuantizedDataset,
                mappers: &BinMappers,
                targets: &[f32],
                sample_weight: Option<&[f32]>,
            ) -> Result<$fitted> {
                let pool = ($quant_pool)(
                    &self.config.parallelism,
                    dataset.n_rows(),
                    dataset.n_features(),
                )?;
                self.fit_quantized_with_pool(dataset, mappers, targets, sample_weight, &pool)
            }

            /// Fits directly from a pre-quantized [`QuantizedDataset`] with `f32` targets using an
            /// existing [`ThreadPool`].
            ///
            /// # Errors
            /// Returns [`ArborError::InvalidConfig`] if `split_strategy == SplitStrategy::Exact`,
            /// or any data/validation error.
            pub fn fit_quantized_with_pool(
                &self,
                dataset: &QuantizedDataset,
                mappers: &BinMappers,
                targets: &[f32],
                sample_weight: Option<&[f32]>,
                pool: &ThreadPool,
            ) -> Result<$fitted> {
                self.fit_quantized_targets_with_pool(
                    dataset,
                    mappers,
                    TargetSlice::from_f32(targets),
                    sample_weight.map(WeightSlice::from_f32),
                    pool,
                )
            }

            /// Fits directly from a pre-quantized [`QuantizedDataset`] with native `f64` targets
            /// and optional `f64` sample weights.
            ///
            /// # Errors
            /// Returns [`ArborError::InvalidConfig`] if `split_strategy == SplitStrategy::Exact`,
            /// or any data/validation error.
            pub fn fit_quantized_f64(
                &self,
                dataset: &QuantizedDataset,
                mappers: &BinMappers,
                targets: &[f64],
                sample_weight: Option<&[f64]>,
            ) -> Result<$fitted> {
                let pool = ($quant_pool)(
                    &self.config.parallelism,
                    dataset.n_rows(),
                    dataset.n_features(),
                )?;
                self.fit_quantized_f64_with_pool(dataset, mappers, targets, sample_weight, &pool)
            }

            /// Fits directly from a pre-quantized [`QuantizedDataset`] with native `f64` targets
            /// using an existing [`ThreadPool`].
            ///
            /// # Errors
            /// Returns [`ArborError::InvalidConfig`] if `split_strategy == SplitStrategy::Exact`,
            /// or any data/validation error.
            pub fn fit_quantized_f64_with_pool(
                &self,
                dataset: &QuantizedDataset,
                mappers: &BinMappers,
                targets: &[f64],
                sample_weight: Option<&[f64]>,
                pool: &ThreadPool,
            ) -> Result<$fitted> {
                self.fit_quantized_targets_with_pool(
                    dataset,
                    mappers,
                    TargetSlice::from_f64(targets),
                    sample_weight.map(WeightSlice::from_f64),
                    pool,
                )
            }
        }
    };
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
    ///
    /// # Errors
    /// Returns [`ArborError::InvalidConfig`] if `config.validate()` fails.
    pub fn new(config: CartConfig) -> Result<Self> {
        config.validate()?;
        Ok(Self { config })
    }

    /// Returns the validated [`CartConfig`].
    #[inline]
    pub fn config(&self) -> &CartConfig {
        &self.config
    }

    fn train_spec(&self) -> ForestTrainSpec {
        ForestTrainSpec {
            n_trees: 1,
            max_depth: self.config.max_depth.unwrap_or(MAX_FOREST_DEPTH),
            min_samples_split: self.config.min_samples_split,
            min_samples_leaf: self.config.min_samples_leaf,
            max_features: self.config.max_features,
            min_impurity_decrease: self.config.min_impurity_decrease,
            bootstrap: false,
            max_samples: None,
            oob_score: false,
            cut_selection: CutSelection::Best,
            grad_hess_precision: self.config.grad_hess_precision,
            honesty: self.config.honesty,
            paired_group_size: None,
            leaf_membership: self.config.leaf_membership,
            soft_binary_targets: false,
            zero_gain_balanced_tiebreak: self.config.zero_gain_balanced_tiebreak,
            determinism: self.config.determinism,
        }
    }

    /// Fits a CART regression tree from `view` and a borrowed [`TargetSlice`] using `pool`.
    ///
    /// # Errors
    /// Returns [`ArborError`] on invalid data, targets, weights, or configuration.
    pub fn fit_block_targets_with_pool(
        &self,
        view: RowBlockView<'_>,
        targets: TargetSlice<'_>,
        options: ForestFitOptions<'_>,
        pool: &ThreadPool,
    ) -> Result<FittedCartRegressor> {
        match self.config.split_strategy {
            SplitStrategy::Histogram => {
                let (dataset, mappers) = quantize_for_fit(
                    view,
                    options,
                    &self.config.binning,
                    &self.config.determinism,
                    pool,
                )?;
                let out = fit_forest_quantized(
                    &dataset,
                    &mappers,
                    targets,
                    options.sample_weight,
                    options.sampling_strategy,
                    ForestTaskInit::Regression,
                    self.train_spec(),
                    pool,
                )?;
                Ok(FittedCartRegressor {
                    config: self.config,
                    core: FittedRegressorCore::from_output(
                        Some(mappers),
                        self.config.parallelism,
                        out,
                    ),
                })
            }
            SplitStrategy::Exact => {
                let out = fit_forest_exact(
                    view,
                    options.feature_kinds,
                    targets,
                    options.sample_weight,
                    options.sampling_strategy,
                    ForestTaskInit::Regression,
                    self.train_spec(),
                    pool,
                )?;
                Ok(FittedCartRegressor {
                    config: self.config,
                    core: FittedRegressorCore::from_output(None, self.config.parallelism, out),
                })
            }
        }
    }

    /// Fits a CART regression tree from a pre-quantized [`QuantizedDataset`] and [`TargetSlice`]
    /// using `pool`.
    ///
    /// # Errors
    /// Returns [`ArborError::InvalidConfig`] if `split_strategy == SplitStrategy::Exact`, or any
    /// data/validation error.
    pub fn fit_quantized_targets_with_pool(
        &self,
        dataset: &QuantizedDataset,
        mappers: &BinMappers,
        targets: TargetSlice<'_>,
        sample_weight: Option<WeightSlice<'_>>,
        pool: &ThreadPool,
    ) -> Result<FittedCartRegressor> {
        reject_quantized_for_exact(self.config.split_strategy)?;
        let out = fit_forest_quantized(
            dataset,
            mappers,
            targets,
            sample_weight,
            None,
            ForestTaskInit::Regression,
            self.train_spec(),
            pool,
        )?;
        Ok(FittedCartRegressor {
            config: self.config,
            core: FittedRegressorCore::from_output(
                Some(mappers.clone()),
                self.config.parallelism,
                out,
            ),
        })
    }
}

impl_supervised_trainer_entrypoints!(CartRegressor, FittedCartRegressor, cart);

/// Fitted standalone CART regression model.
#[derive(Clone, Debug)]
pub struct FittedCartRegressor {
    config: CartConfig,
    core: FittedRegressorCore,
}

impl FittedCartRegressor {
    /// Returns the configuration used to train this tree.
    #[inline]
    pub fn config(&self) -> &CartConfig {
        &self.config
    }
}

impl_fitted_regressor_methods!(FittedCartRegressor, "FittedCartRegressor");

/// Standalone CART classifier supporting binary ($K = 2$) and multiclass ($K \ge 3$) Gini,
/// base-2 Shannon Entropy, and natural-log Entropy splitting.
#[derive(Clone, Debug)]
pub struct CartClassifier {
    config: CartConfig,
    criterion: ClassificationCriterion,
}

impl CartClassifier {
    /// Constructs a validated [`CartClassifier`].
    ///
    /// # Errors
    /// Returns [`ArborError::InvalidConfig`] if `config.validate()` fails.
    pub fn new(config: CartConfig, criterion: ClassificationCriterion) -> Result<Self> {
        config.validate()?;
        Ok(Self { config, criterion })
    }

    /// Returns the validated [`CartConfig`].
    #[inline]
    pub fn config(&self) -> &CartConfig {
        &self.config
    }

    /// Returns the impurity criterion (`Gini`, `Entropy`, or `EntropyLn`).
    #[inline]
    pub fn criterion(&self) -> ClassificationCriterion {
        self.criterion
    }

    fn train_spec(&self) -> ForestTrainSpec {
        ForestTrainSpec {
            n_trees: 1,
            max_depth: self.config.max_depth.unwrap_or(MAX_FOREST_DEPTH),
            min_samples_split: self.config.min_samples_split,
            min_samples_leaf: self.config.min_samples_leaf,
            max_features: self.config.max_features,
            min_impurity_decrease: self.config.min_impurity_decrease,
            bootstrap: false,
            max_samples: None,
            oob_score: false,
            cut_selection: CutSelection::Best,
            grad_hess_precision: self.config.grad_hess_precision,
            honesty: self.config.honesty,
            paired_group_size: None,
            leaf_membership: self.config.leaf_membership,
            soft_binary_targets: self.config.soft_binary_targets,
            zero_gain_balanced_tiebreak: self.config.zero_gain_balanced_tiebreak,
            determinism: self.config.determinism,
        }
    }

    /// Fits a CART classification tree from `view` and a borrowed [`TargetSlice`] using `pool`.
    ///
    /// # Errors
    /// Returns [`ArborError`] on invalid data, targets, weights, or configuration.
    pub fn fit_block_targets_with_pool(
        &self,
        view: RowBlockView<'_>,
        targets: TargetSlice<'_>,
        options: ForestFitOptions<'_>,
        pool: &ThreadPool,
    ) -> Result<FittedCartClassifier> {
        match self.config.split_strategy {
            SplitStrategy::Histogram => {
                let (dataset, mappers) = quantize_for_fit(
                    view,
                    options,
                    &self.config.binning,
                    &self.config.determinism,
                    pool,
                )?;
                let out = fit_forest_quantized(
                    &dataset,
                    &mappers,
                    targets,
                    options.sample_weight,
                    options.sampling_strategy,
                    ForestTaskInit::Classification(self.criterion),
                    self.train_spec(),
                    pool,
                )?;
                Ok(FittedCartClassifier {
                    config: self.config,
                    core: FittedClassifierCore::from_output(
                        self.criterion,
                        1,
                        Some(mappers),
                        self.config.parallelism,
                        out,
                    ),
                })
            }
            SplitStrategy::Exact => {
                let out = fit_forest_exact(
                    view,
                    options.feature_kinds,
                    targets,
                    options.sample_weight,
                    options.sampling_strategy,
                    ForestTaskInit::Classification(self.criterion),
                    self.train_spec(),
                    pool,
                )?;
                Ok(FittedCartClassifier {
                    config: self.config,
                    core: FittedClassifierCore::from_output(
                        self.criterion,
                        1,
                        None,
                        self.config.parallelism,
                        out,
                    ),
                })
            }
        }
    }

    /// Fits a CART classification tree from a pre-quantized [`QuantizedDataset`] and
    /// [`TargetSlice`] using `pool`.
    ///
    /// # Errors
    /// Returns [`ArborError::InvalidConfig`] if `split_strategy == SplitStrategy::Exact`, or any
    /// data/validation error.
    pub fn fit_quantized_targets_with_pool(
        &self,
        dataset: &QuantizedDataset,
        mappers: &BinMappers,
        targets: TargetSlice<'_>,
        sample_weight: Option<WeightSlice<'_>>,
        pool: &ThreadPool,
    ) -> Result<FittedCartClassifier> {
        reject_quantized_for_exact(self.config.split_strategy)?;
        let out = fit_forest_quantized(
            dataset,
            mappers,
            targets,
            sample_weight,
            None,
            ForestTaskInit::Classification(self.criterion),
            self.train_spec(),
            pool,
        )?;
        Ok(FittedCartClassifier {
            config: self.config,
            core: FittedClassifierCore::from_output(
                self.criterion,
                1,
                Some(mappers.clone()),
                self.config.parallelism,
                out,
            ),
        })
    }
}

impl_supervised_trainer_entrypoints!(CartClassifier, FittedCartClassifier, cart);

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
}

impl_fitted_classifier_methods!(FittedCartClassifier, "FittedCartClassifier");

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
    ///
    /// # Errors
    /// Returns [`ArborError::InvalidConfig`] if `config.validate()` fails.
    pub fn new(config: RandomForestConfig) -> Result<Self> {
        config.validate()?;
        Ok(Self { config })
    }

    /// Returns the validated [`RandomForestConfig`].
    #[inline]
    pub fn config(&self) -> &RandomForestConfig {
        &self.config
    }

    fn train_spec(&self) -> ForestTrainSpec {
        ForestTrainSpec {
            n_trees: self.config.n_trees,
            max_depth: self.config.max_depth.unwrap_or(MAX_FOREST_DEPTH),
            min_samples_split: self.config.min_samples_split,
            min_samples_leaf: self.config.min_samples_leaf,
            max_features: self.config.max_features.unwrap_or(MaxFeatures::All),
            min_impurity_decrease: self.config.min_impurity_decrease,
            bootstrap: self.config.bootstrap,
            max_samples: self.config.max_samples,
            oob_score: self.config.oob_score,
            cut_selection: CutSelection::Best,
            grad_hess_precision: self.config.grad_hess_precision,
            honesty: self.config.honesty,
            paired_group_size: self.config.paired_group_size,
            leaf_membership: self.config.leaf_membership,
            soft_binary_targets: false,
            zero_gain_balanced_tiebreak: self.config.zero_gain_balanced_tiebreak,
            determinism: self.config.determinism,
        }
    }

    /// Fits a Random Forest regressor from `view` and a borrowed [`TargetSlice`] using `pool`.
    ///
    /// # Errors
    /// Returns [`ArborError`] on invalid data, targets, weights, or configuration.
    pub fn fit_block_targets_with_pool(
        &self,
        view: RowBlockView<'_>,
        targets: TargetSlice<'_>,
        options: ForestFitOptions<'_>,
        pool: &ThreadPool,
    ) -> Result<FittedRandomForestRegressor> {
        match self.config.split_strategy {
            SplitStrategy::Histogram => {
                let (dataset, mappers) = quantize_for_fit(
                    view,
                    options,
                    &self.config.binning,
                    &self.config.determinism,
                    pool,
                )?;
                self.fit_quantized_targets_with_sampling_pool(
                    &dataset,
                    &mappers,
                    targets,
                    options.sample_weight,
                    options.sampling_strategy,
                    pool,
                )
            }
            SplitStrategy::Exact => {
                let out = fit_forest_exact(
                    view,
                    options.feature_kinds,
                    targets,
                    options.sample_weight,
                    options.sampling_strategy,
                    ForestTaskInit::Regression,
                    self.train_spec(),
                    pool,
                )?;
                Ok(FittedRandomForestRegressor {
                    config: self.config,
                    core: FittedRegressorCore::from_output(None, self.config.parallelism, out),
                })
            }
        }
    }

    /// Fits a Random Forest regressor from a pre-quantized [`QuantizedDataset`] and
    /// [`TargetSlice`] using `pool`.
    ///
    /// # Errors
    /// Returns [`ArborError::InvalidConfig`] if `split_strategy == SplitStrategy::Exact`, or any
    /// data/validation error.
    pub fn fit_quantized_targets_with_pool(
        &self,
        dataset: &QuantizedDataset,
        mappers: &BinMappers,
        targets: TargetSlice<'_>,
        sample_weight: Option<WeightSlice<'_>>,
        pool: &ThreadPool,
    ) -> Result<FittedRandomForestRegressor> {
        self.fit_quantized_targets_with_sampling_pool(
            dataset,
            mappers,
            targets,
            sample_weight,
            None,
            pool,
        )
    }

    /// Fits a Random Forest regressor from a pre-quantized [`QuantizedDataset`] with an explicit
    /// [`SamplingStrategy`] using `pool`.
    ///
    /// # Errors
    /// Returns [`ArborError::InvalidConfig`] if `split_strategy == SplitStrategy::Exact`, or any
    /// data/validation error.
    pub fn fit_quantized_targets_with_sampling_pool(
        &self,
        dataset: &QuantizedDataset,
        mappers: &BinMappers,
        targets: TargetSlice<'_>,
        sample_weight: Option<WeightSlice<'_>>,
        sampling_strategy: Option<&SamplingStrategy>,
        pool: &ThreadPool,
    ) -> Result<FittedRandomForestRegressor> {
        reject_quantized_for_exact(self.config.split_strategy)?;
        let out = fit_forest_quantized(
            dataset,
            mappers,
            targets,
            sample_weight,
            sampling_strategy,
            ForestTaskInit::Regression,
            self.train_spec(),
            pool,
        )?;
        Ok(FittedRandomForestRegressor {
            config: self.config,
            core: FittedRegressorCore::from_output(
                Some(mappers.clone()),
                self.config.parallelism,
                out,
            ),
        })
    }
}

impl_supervised_trainer_entrypoints!(RandomForestRegressor, FittedRandomForestRegressor, forest);

/// Fitted Random Forest regression model.
#[derive(Clone, Debug)]
pub struct FittedRandomForestRegressor {
    config: RandomForestConfig,
    core: FittedRegressorCore,
}

impl FittedRandomForestRegressor {
    /// Returns the configuration used to train this forest.
    #[inline]
    pub fn config(&self) -> &RandomForestConfig {
        &self.config
    }

    /// Exact weighted Out-of-Bag $R^2$ score when `oob_score == true` (`Some(f64::NAN)` if zero
    /// training rows were ever out-of-bag).
    #[inline]
    pub fn oob_score(&self) -> Option<f64> {
        self.core.oob_score
    }

    /// Per-training-row Out-of-Bag predictions (`f64::NAN` for rows never out-of-bag) when
    /// `oob_score == true`.
    #[inline]
    pub fn oob_predictions(&self) -> Option<&[f64]> {
        self.core.oob_predictions.as_deref()
    }

    /// Returns paired half-sample group provenance when `paired_group_size` was enabled.
    #[inline]
    pub fn group_provenance(&self) -> Option<&TreeGroupProvenance> {
        self.core.group_provenance.as_ref()
    }
}

impl_fitted_regressor_methods!(FittedRandomForestRegressor, "FittedRandomForestRegressor");

/// Bagged Random Forest classifier (Breiman 2001) supporting binary ($K = 2$) and multiclass
/// ($K \ge 3$) soft-voting probability ensembles.
#[derive(Clone, Debug)]
pub struct RandomForestClassifier {
    config: RandomForestConfig,
    criterion: ClassificationCriterion,
}

impl RandomForestClassifier {
    /// Constructs a validated [`RandomForestClassifier`].
    ///
    /// # Errors
    /// Returns [`ArborError::InvalidConfig`] if `config.validate()` fails.
    pub fn new(config: RandomForestConfig, criterion: ClassificationCriterion) -> Result<Self> {
        config.validate()?;
        Ok(Self { config, criterion })
    }

    /// Returns the validated [`RandomForestConfig`].
    #[inline]
    pub fn config(&self) -> &RandomForestConfig {
        &self.config
    }

    /// Returns the impurity criterion (`Gini`, `Entropy`, or `EntropyLn`).
    #[inline]
    pub fn criterion(&self) -> ClassificationCriterion {
        self.criterion
    }

    fn train_spec(&self) -> ForestTrainSpec {
        ForestTrainSpec {
            n_trees: self.config.n_trees,
            max_depth: self.config.max_depth.unwrap_or(MAX_FOREST_DEPTH),
            min_samples_split: self.config.min_samples_split,
            min_samples_leaf: self.config.min_samples_leaf,
            max_features: self.config.max_features.unwrap_or(MaxFeatures::Sqrt),
            min_impurity_decrease: self.config.min_impurity_decrease,
            bootstrap: self.config.bootstrap,
            max_samples: self.config.max_samples,
            oob_score: self.config.oob_score,
            cut_selection: CutSelection::Best,
            grad_hess_precision: self.config.grad_hess_precision,
            honesty: self.config.honesty,
            paired_group_size: self.config.paired_group_size,
            leaf_membership: self.config.leaf_membership,
            soft_binary_targets: self.config.soft_binary_targets,
            zero_gain_balanced_tiebreak: self.config.zero_gain_balanced_tiebreak,
            determinism: self.config.determinism,
        }
    }

    /// Fits a Random Forest classifier from `view` and a borrowed [`TargetSlice`] using `pool`.
    ///
    /// # Errors
    /// Returns [`ArborError`] on invalid data, targets, weights, or configuration.
    pub fn fit_block_targets_with_pool(
        &self,
        view: RowBlockView<'_>,
        targets: TargetSlice<'_>,
        options: ForestFitOptions<'_>,
        pool: &ThreadPool,
    ) -> Result<FittedRandomForestClassifier> {
        match self.config.split_strategy {
            SplitStrategy::Histogram => {
                let (dataset, mappers) = quantize_for_fit(
                    view,
                    options,
                    &self.config.binning,
                    &self.config.determinism,
                    pool,
                )?;
                self.fit_quantized_targets_with_sampling_pool(
                    &dataset,
                    &mappers,
                    targets,
                    options.sample_weight,
                    options.sampling_strategy,
                    pool,
                )
            }
            SplitStrategy::Exact => {
                let out = fit_forest_exact(
                    view,
                    options.feature_kinds,
                    targets,
                    options.sample_weight,
                    options.sampling_strategy,
                    ForestTaskInit::Classification(self.criterion),
                    self.train_spec(),
                    pool,
                )?;
                Ok(FittedRandomForestClassifier {
                    config: self.config,
                    core: FittedClassifierCore::from_output(
                        self.criterion,
                        self.config.n_trees as usize,
                        None,
                        self.config.parallelism,
                        out,
                    ),
                })
            }
        }
    }

    /// Fits a Random Forest classifier from a pre-quantized [`QuantizedDataset`] and
    /// [`TargetSlice`] using `pool`.
    ///
    /// # Errors
    /// Returns [`ArborError::InvalidConfig`] if `split_strategy == SplitStrategy::Exact`, or any
    /// data/validation error.
    pub fn fit_quantized_targets_with_pool(
        &self,
        dataset: &QuantizedDataset,
        mappers: &BinMappers,
        targets: TargetSlice<'_>,
        sample_weight: Option<WeightSlice<'_>>,
        pool: &ThreadPool,
    ) -> Result<FittedRandomForestClassifier> {
        self.fit_quantized_targets_with_sampling_pool(
            dataset,
            mappers,
            targets,
            sample_weight,
            None,
            pool,
        )
    }

    /// Fits a Random Forest classifier from a pre-quantized [`QuantizedDataset`] with an explicit
    /// [`SamplingStrategy`] using `pool`.
    ///
    /// # Errors
    /// Returns [`ArborError::InvalidConfig`] if `split_strategy == SplitStrategy::Exact`, or any
    /// data/validation error.
    pub fn fit_quantized_targets_with_sampling_pool(
        &self,
        dataset: &QuantizedDataset,
        mappers: &BinMappers,
        targets: TargetSlice<'_>,
        sample_weight: Option<WeightSlice<'_>>,
        sampling_strategy: Option<&SamplingStrategy>,
        pool: &ThreadPool,
    ) -> Result<FittedRandomForestClassifier> {
        reject_quantized_for_exact(self.config.split_strategy)?;
        let out = fit_forest_quantized(
            dataset,
            mappers,
            targets,
            sample_weight,
            sampling_strategy,
            ForestTaskInit::Classification(self.criterion),
            self.train_spec(),
            pool,
        )?;
        Ok(FittedRandomForestClassifier {
            config: self.config,
            core: FittedClassifierCore::from_output(
                self.criterion,
                self.config.n_trees as usize,
                Some(mappers.clone()),
                self.config.parallelism,
                out,
            ),
        })
    }
}

impl_supervised_trainer_entrypoints!(RandomForestClassifier, FittedRandomForestClassifier, forest);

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

    /// Exact weighted Out-of-Bag classification accuracy when `oob_score == true`
    /// (`Some(f64::NAN)` if zero training rows were ever out-of-bag).
    #[inline]
    pub fn oob_score(&self) -> Option<f64> {
        self.core.oob_score
    }

    /// Row-major `[n_rows, num_classes]` Out-of-Bag class probabilities when `oob_score == true`.
    #[inline]
    pub fn oob_decision_function(&self) -> Option<&[f64]> {
        self.core.oob_decision_function.as_deref()
    }

    /// Returns paired half-sample group provenance when `paired_group_size` was enabled.
    #[inline]
    pub fn group_provenance(&self) -> Option<&TreeGroupProvenance> {
        self.core.group_provenance.as_ref()
    }
}

impl_fitted_classifier_methods!(FittedRandomForestClassifier, "FittedRandomForestClassifier");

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
    ///
    /// # Errors
    /// Returns [`ArborError::InvalidConfig`] if `config.validate()` fails.
    pub fn new(config: ExtraTreesConfig) -> Result<Self> {
        config.validate()?;
        Ok(Self { config })
    }

    /// Returns the validated [`ExtraTreesConfig`].
    #[inline]
    pub fn config(&self) -> &ExtraTreesConfig {
        &self.config
    }

    fn train_spec(&self) -> ForestTrainSpec {
        ForestTrainSpec {
            n_trees: self.config.n_trees,
            max_depth: self.config.max_depth.unwrap_or(MAX_FOREST_DEPTH),
            min_samples_split: self.config.min_samples_split,
            min_samples_leaf: self.config.min_samples_leaf,
            max_features: self.config.max_features.unwrap_or(MaxFeatures::All),
            min_impurity_decrease: self.config.min_impurity_decrease,
            bootstrap: self.config.bootstrap,
            max_samples: self.config.max_samples,
            oob_score: self.config.oob_score,
            cut_selection: CutSelection::ExtraRandom {
                n_random_splits: self.config.n_random_splits,
            },
            grad_hess_precision: self.config.grad_hess_precision,
            honesty: self.config.honesty,
            paired_group_size: self.config.paired_group_size,
            leaf_membership: self.config.leaf_membership,
            soft_binary_targets: false,
            zero_gain_balanced_tiebreak: false,
            determinism: self.config.determinism,
        }
    }

    /// Fits an ExtraTrees regressor from `view` and a borrowed [`TargetSlice`] using `pool`.
    ///
    /// # Errors
    /// Returns [`ArborError`] on invalid data, targets, weights, or configuration.
    pub fn fit_block_targets_with_pool(
        &self,
        view: RowBlockView<'_>,
        targets: TargetSlice<'_>,
        options: ForestFitOptions<'_>,
        pool: &ThreadPool,
    ) -> Result<FittedExtraTreesRegressor> {
        match self.config.split_strategy {
            SplitStrategy::Histogram => {
                let (dataset, mappers) = quantize_for_fit(
                    view,
                    options,
                    &self.config.binning,
                    &self.config.determinism,
                    pool,
                )?;
                self.fit_quantized_targets_with_sampling_pool(
                    &dataset,
                    &mappers,
                    targets,
                    options.sample_weight,
                    options.sampling_strategy,
                    pool,
                )
            }
            SplitStrategy::Exact => {
                let out = fit_forest_exact(
                    view,
                    options.feature_kinds,
                    targets,
                    options.sample_weight,
                    options.sampling_strategy,
                    ForestTaskInit::Regression,
                    self.train_spec(),
                    pool,
                )?;
                Ok(FittedExtraTreesRegressor {
                    config: self.config,
                    core: FittedRegressorCore::from_output(None, self.config.parallelism, out),
                })
            }
        }
    }

    /// Fits an ExtraTrees regressor from a pre-quantized [`QuantizedDataset`] and [`TargetSlice`]
    /// using `pool`.
    ///
    /// # Errors
    /// Returns [`ArborError::InvalidConfig`] if `split_strategy == SplitStrategy::Exact`, or any
    /// data/validation error.
    pub fn fit_quantized_targets_with_pool(
        &self,
        dataset: &QuantizedDataset,
        mappers: &BinMappers,
        targets: TargetSlice<'_>,
        sample_weight: Option<WeightSlice<'_>>,
        pool: &ThreadPool,
    ) -> Result<FittedExtraTreesRegressor> {
        self.fit_quantized_targets_with_sampling_pool(
            dataset,
            mappers,
            targets,
            sample_weight,
            None,
            pool,
        )
    }

    /// Fits an ExtraTrees regressor from a pre-quantized [`QuantizedDataset`] with an explicit
    /// [`SamplingStrategy`] using `pool`.
    ///
    /// # Errors
    /// Returns [`ArborError::InvalidConfig`] if `split_strategy == SplitStrategy::Exact`, or any
    /// data/validation error.
    pub fn fit_quantized_targets_with_sampling_pool(
        &self,
        dataset: &QuantizedDataset,
        mappers: &BinMappers,
        targets: TargetSlice<'_>,
        sample_weight: Option<WeightSlice<'_>>,
        sampling_strategy: Option<&SamplingStrategy>,
        pool: &ThreadPool,
    ) -> Result<FittedExtraTreesRegressor> {
        reject_quantized_for_exact(self.config.split_strategy)?;
        let out = fit_forest_quantized(
            dataset,
            mappers,
            targets,
            sample_weight,
            sampling_strategy,
            ForestTaskInit::Regression,
            self.train_spec(),
            pool,
        )?;
        Ok(FittedExtraTreesRegressor {
            config: self.config,
            core: FittedRegressorCore::from_output(
                Some(mappers.clone()),
                self.config.parallelism,
                out,
            ),
        })
    }
}

impl_supervised_trainer_entrypoints!(ExtraTreesRegressor, FittedExtraTreesRegressor, forest);

/// Fitted Extremely Randomized Trees regression model.
#[derive(Clone, Debug)]
pub struct FittedExtraTreesRegressor {
    config: ExtraTreesConfig,
    core: FittedRegressorCore,
}

impl FittedExtraTreesRegressor {
    /// Returns the configuration used to train this ensemble.
    #[inline]
    pub fn config(&self) -> &ExtraTreesConfig {
        &self.config
    }

    /// Exact weighted Out-of-Bag $R^2$ score when `oob_score == true`.
    #[inline]
    pub fn oob_score(&self) -> Option<f64> {
        self.core.oob_score
    }

    /// Per-training-row Out-of-Bag predictions when `oob_score == true`.
    #[inline]
    pub fn oob_predictions(&self) -> Option<&[f64]> {
        self.core.oob_predictions.as_deref()
    }

    /// Returns paired half-sample group provenance when `paired_group_size` was enabled.
    #[inline]
    pub fn group_provenance(&self) -> Option<&TreeGroupProvenance> {
        self.core.group_provenance.as_ref()
    }
}

impl_fitted_regressor_methods!(FittedExtraTreesRegressor, "FittedExtraTreesRegressor");

/// Extremely Randomized Trees classifier (Geurts, Ernst & Wehenkel 2006).
#[derive(Clone, Debug)]
pub struct ExtraTreesClassifier {
    config: ExtraTreesConfig,
    criterion: ClassificationCriterion,
}

impl ExtraTreesClassifier {
    /// Constructs a validated [`ExtraTreesClassifier`].
    ///
    /// # Errors
    /// Returns [`ArborError::InvalidConfig`] if `config.validate()` fails.
    pub fn new(config: ExtraTreesConfig, criterion: ClassificationCriterion) -> Result<Self> {
        config.validate()?;
        Ok(Self { config, criterion })
    }

    /// Returns the validated [`ExtraTreesConfig`].
    #[inline]
    pub fn config(&self) -> &ExtraTreesConfig {
        &self.config
    }

    /// Returns the impurity criterion (`Gini`, `Entropy`, or `EntropyLn`).
    #[inline]
    pub fn criterion(&self) -> ClassificationCriterion {
        self.criterion
    }

    fn train_spec(&self) -> ForestTrainSpec {
        ForestTrainSpec {
            n_trees: self.config.n_trees,
            max_depth: self.config.max_depth.unwrap_or(MAX_FOREST_DEPTH),
            min_samples_split: self.config.min_samples_split,
            min_samples_leaf: self.config.min_samples_leaf,
            max_features: self.config.max_features.unwrap_or(MaxFeatures::Sqrt),
            min_impurity_decrease: self.config.min_impurity_decrease,
            bootstrap: self.config.bootstrap,
            max_samples: self.config.max_samples,
            oob_score: self.config.oob_score,
            cut_selection: CutSelection::ExtraRandom {
                n_random_splits: self.config.n_random_splits,
            },
            grad_hess_precision: self.config.grad_hess_precision,
            honesty: self.config.honesty,
            paired_group_size: self.config.paired_group_size,
            leaf_membership: self.config.leaf_membership,
            soft_binary_targets: self.config.soft_binary_targets,
            zero_gain_balanced_tiebreak: false,
            determinism: self.config.determinism,
        }
    }

    /// Fits an ExtraTrees classifier from `view` and a borrowed [`TargetSlice`] using `pool`.
    ///
    /// # Errors
    /// Returns [`ArborError`] on invalid data, targets, weights, or configuration.
    pub fn fit_block_targets_with_pool(
        &self,
        view: RowBlockView<'_>,
        targets: TargetSlice<'_>,
        options: ForestFitOptions<'_>,
        pool: &ThreadPool,
    ) -> Result<FittedExtraTreesClassifier> {
        match self.config.split_strategy {
            SplitStrategy::Histogram => {
                let (dataset, mappers) = quantize_for_fit(
                    view,
                    options,
                    &self.config.binning,
                    &self.config.determinism,
                    pool,
                )?;
                self.fit_quantized_targets_with_sampling_pool(
                    &dataset,
                    &mappers,
                    targets,
                    options.sample_weight,
                    options.sampling_strategy,
                    pool,
                )
            }
            SplitStrategy::Exact => {
                let out = fit_forest_exact(
                    view,
                    options.feature_kinds,
                    targets,
                    options.sample_weight,
                    options.sampling_strategy,
                    ForestTaskInit::Classification(self.criterion),
                    self.train_spec(),
                    pool,
                )?;
                Ok(FittedExtraTreesClassifier {
                    config: self.config,
                    core: FittedClassifierCore::from_output(
                        self.criterion,
                        self.config.n_trees as usize,
                        None,
                        self.config.parallelism,
                        out,
                    ),
                })
            }
        }
    }

    /// Fits an ExtraTrees classifier from a pre-quantized [`QuantizedDataset`] and [`TargetSlice`]
    /// using `pool`.
    ///
    /// # Errors
    /// Returns [`ArborError::InvalidConfig`] if `split_strategy == SplitStrategy::Exact`, or any
    /// data/validation error.
    pub fn fit_quantized_targets_with_pool(
        &self,
        dataset: &QuantizedDataset,
        mappers: &BinMappers,
        targets: TargetSlice<'_>,
        sample_weight: Option<WeightSlice<'_>>,
        pool: &ThreadPool,
    ) -> Result<FittedExtraTreesClassifier> {
        self.fit_quantized_targets_with_sampling_pool(
            dataset,
            mappers,
            targets,
            sample_weight,
            None,
            pool,
        )
    }

    /// Fits an ExtraTrees classifier from a pre-quantized [`QuantizedDataset`] with an explicit
    /// [`SamplingStrategy`] using `pool`.
    ///
    /// # Errors
    /// Returns [`ArborError::InvalidConfig`] if `split_strategy == SplitStrategy::Exact`, or any
    /// data/validation error.
    pub fn fit_quantized_targets_with_sampling_pool(
        &self,
        dataset: &QuantizedDataset,
        mappers: &BinMappers,
        targets: TargetSlice<'_>,
        sample_weight: Option<WeightSlice<'_>>,
        sampling_strategy: Option<&SamplingStrategy>,
        pool: &ThreadPool,
    ) -> Result<FittedExtraTreesClassifier> {
        reject_quantized_for_exact(self.config.split_strategy)?;
        let out = fit_forest_quantized(
            dataset,
            mappers,
            targets,
            sample_weight,
            sampling_strategy,
            ForestTaskInit::Classification(self.criterion),
            self.train_spec(),
            pool,
        )?;
        Ok(FittedExtraTreesClassifier {
            config: self.config,
            core: FittedClassifierCore::from_output(
                self.criterion,
                self.config.n_trees as usize,
                Some(mappers.clone()),
                self.config.parallelism,
                out,
            ),
        })
    }
}

impl_supervised_trainer_entrypoints!(ExtraTreesClassifier, FittedExtraTreesClassifier, forest);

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

    /// Returns paired half-sample group provenance when `paired_group_size` was enabled.
    #[inline]
    pub fn group_provenance(&self) -> Option<&TreeGroupProvenance> {
        self.core.group_provenance.as_ref()
    }
}

impl_fitted_classifier_methods!(FittedExtraTreesClassifier, "FittedExtraTreesClassifier");
