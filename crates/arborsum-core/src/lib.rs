//! Core L0 primitives for ArborSum.
//!
//! `arborsum-core` provides LinearSpan-backed storage and numeric primitives shared across all
//! ArborSum algorithm crates:
//!
//! - [`arena`]: 64-byte aligned buffers and zero-allocation training scratch workspaces.
//! - [`binning`]: Numerically hardened bin mappers, deterministic reservoir sampling,
//!   and two-pass streaming row-block quantization.
//! - [`config`]: Strict, non-clamping validated configuration types.
//! - [`dataset`]: Zero-copy validated matrix views and 64-byte aligned quantized datasets.
//! - [`error`]: Structured failure modes ([`ArborError`], [`Result`]).
//! - [`io`]: Zero-dependency `.arbor` v1 binary, strict RFC-8259 JSON, and LightGBM/XGBoost codecs.
//! - [`kernels`]: Scalar and AVX2 histogram accumulation, guarded subtraction, unconstrained
//!   numerical split scanning, and objective micro-kernels.
//! - [`parallel`]: Topology-aware spin-then-park thread pool and cache-line padding.
//! - [`partition`]: Branchless scalar and AVX2 zero-allocation sample partitioning.
//! - [`rng`]: Bit-exact deterministic PRNGs ([`SplitMix64`], [`Xoshiro256PlusPlus`]).
//! - [`synthetic`]: Five canonical deterministic synthetic benchmark workloads.
//! - [`tree`]: Cache-aligned flat decision-tree IR and zero-allocation Hybrid Top-6 + sparse
//!   tail tiled CPU inference.
//! - [`types`]: Cache- and SIMD-friendly numeric primitives ([`GradHess`], [`HistBin`],
//!   [`FeatureKind`]).

#![deny(unsafe_code)]

pub mod arena;
pub mod binning;
pub mod config;
pub mod dataset;
pub mod error;
pub mod io;
pub mod kernels;
pub mod parallel;
pub mod partition;
pub mod rng;
pub mod synthetic;
pub mod tree;
pub mod types;

pub use arena::{
    AlignedVec, ArenaSpec, DoubleIndexBuf, HistSlotMut, HistSlotRef, HistogramPool, OrderedGradBuf,
    OrderedGradBufF64, OrderedGradBufGeneric, PerThreadScratch, TrainingScratchArena, Zeroable,
};
pub use binning::{
    BinLookup, BinMapper, BinMapperKind, BinMappers, CategoricalBinMapper,
    DEFAULT_STREAMING_BLOCK_ROWS, MAX_DENSE_RESERVOIR_CELLS, NumericalBinMapper, ReservoirSampler,
    StreamingQuantizer, StreamingRowBlockBuilder, canonicalize_f64, safe_upper_bound_midpoint,
};
pub use config::{
    BinningConfig, BoostingConfig, BoostingType, DartConfig, DeterminismConfig, GossConfig,
    GradHessPrecision, MultiOutputStrategy, ObjectiveSpec, ParallelMode, ParallelismConfig,
    RegularizationConfig, TreeGrowthConfig, TreeGrowthPolicy,
};
pub use dataset::{
    BundledColumn, ColMajorColsIter, ColMajorView, ColumnChunkWriter, CsrView,
    DEFAULT_MAX_BUNDLE_BINS, EfbBundleSet, EfbSpec, EfbSubFeature, ExecutionGroup, FeatureBundle,
    FeatureColumn, FeatureColumnMeta, FloatElement, INACTIVE_BUNDLE_BIN_SLOT, QuantizedDataset,
    RowBlockView, RowMajorGroupSource, RowMajorMultiValBin, RowMajorStorage,
    RowMajorSubFeatureSpec, RowMajorView, build_efb_bundles, check_slice_shape, decode_bundle_bin,
    encode_bundle_bin, validate_col_major_no_inf, validate_csr_no_inf, validate_finite_slice_f32,
    validate_finite_slice_f32_with_pool, validate_finite_slice_f64,
    validate_finite_slice_f64_with_pool, validate_row_block_no_inf, validate_row_major_no_inf,
    validate_slice_no_inf, would_parallelize_validate_no_inf,
};
pub use error::{ArborError, Result};
pub use kernels::{
    BINARY_INIT_PROB_EPS, BINARY_LOGLOSS_HESS_FLOOR, ChannelSample, DENSE_U16_MAX_4BUF_BINS,
    FeatureHistSlotMeta, FixedGlSimdRule, GLM_HESS_FLOOR, KernelBackend, LAMBDARANK_MAX_RELEVANCE,
    LAMBDARANK_SIGMA, LIN_SIMD_FLAG_DEFAULT_LEFT, LIN_SIMD_FLAG_LEFT_Z_ZERO,
    LIN_SIMD_FLAG_RIGHT_Z_ZERO, LIN_SIMD_FLAG_STRICT_LT, LambdaRankScratch, LeafHistLayout,
    LinearSimdNode, MATH_TILE_LEN, MULTICLASS_INIT_PROB_EPS, MathBackend, ObliviousLinearSimdView,
    POISSON_SCORE_CLAMP, QuantileRenewalParams, ShapFeatureCond, SplitSufficientStatsF64,
    SubtractionStatus, SufficientStatsF64, TWEEDIE_SCORE_CLAMP, UnconstrainedSplitWinner,
    VectorUnconstrainedSplitWinner, accum_channel_bundle_raw_contiguous,
    accum_channel_bundle_raw_indexed, accum_vector_bundle_raw_contiguous,
    accum_vector_bundle_raw_indexed, accumulate_indexed_sums_f64, accumulate_leaf_stats_by_id_f64,
    accumulate_oblivious_cell_unconstrained_gains, accumulate_split_stats_f64,
    binary_logloss_grad_hess_f64, binary_logloss_init_score, binary_logloss_init_score_slice,
    binary_logloss_sample, build_channel_bundle_histograms_contiguous,
    build_channel_bundle_histograms_indexed, build_channel_bundle_subfeature_histogram_indexed,
    build_channel_column_histogram_contiguous, build_channel_column_histogram_indexed,
    build_column_histogram_contiguous, build_column_histogram_contiguous_f64,
    build_column_histogram_det_block_contiguous, build_column_histogram_det_block_contiguous_f64,
    build_column_histogram_det_block_indexed, build_column_histogram_det_block_indexed_f64,
    build_column_histogram_det_multi_block_contiguous,
    build_column_histogram_det_multi_block_contiguous_f64,
    build_column_histogram_det_multi_block_indexed,
    build_column_histogram_det_multi_block_indexed_f64, build_column_histogram_indexed,
    build_column_histogram_indexed_f64, build_histogram_dense_u4_contiguous,
    build_histogram_dense_u4_contiguous_f64, build_histogram_dense_u4_indexed,
    build_histogram_dense_u4_indexed_f64, build_histogram_dense_u8_contiguous,
    build_histogram_dense_u8_contiguous_f64, build_histogram_dense_u8_indexed,
    build_histogram_dense_u8_indexed_f64, build_histogram_dense_u16_contiguous,
    build_histogram_dense_u16_contiguous_f64, build_histogram_dense_u16_indexed,
    build_histogram_dense_u16_indexed_f64, build_histogram_sparse_contiguous,
    build_histogram_sparse_contiguous_f64, build_histogram_sparse_indexed,
    build_histogram_sparse_indexed_f64, build_vector_column_histogram_contiguous,
    build_vector_column_histogram_indexed, compute_binary_logloss_gradients,
    compute_binary_logloss_gradients_slice, compute_huber_gradients, compute_huber_gradients_slice,
    compute_l1_gradients, compute_l1_gradients_slice, compute_l2_gradients,
    compute_l2_gradients_slice, compute_lambdarank_gradients, compute_lambdarank_gradients_slice,
    compute_lambdarank_gradients_with_scratch, compute_lambdarank_gradients_with_scratch_slice,
    compute_mape_gradients, compute_multiclass_ova_gradients,
    compute_multiclass_ova_gradients_for_class, compute_multiclass_softmax_gradients,
    compute_multiclass_softmax_gradients_for_class,
    compute_multiclass_softmax_gradients_for_class_slice,
    compute_multiclass_softmax_gradients_slice, compute_poisson_gradients,
    compute_poisson_gradients_slice, compute_quantile_gradients, compute_quantile_gradients_slice,
    compute_tweedie_gradients, compute_tweedie_gradients_slice, compute_xendcg_gradients,
    compute_xendcg_gradients_with_scratch, eval_binary_logloss_raw, eval_binary_logloss_raw_slice,
    eval_huber_loss, eval_huber_loss_slice, eval_l1_mae, eval_l1_mae_slice, eval_l2_mse,
    eval_l2_mse_slice, eval_lambdarank_ndcg_loss, eval_lambdarank_ndcg_loss_with_scratch,
    eval_linear_hot_interactions_simd, eval_linear_hot_tree_simd, eval_mape_loss,
    eval_multiclass_ova_loss, eval_multiclass_softmax_loss, eval_multiclass_softmax_loss_slice,
    eval_ndcg_loss, eval_ndcg_loss_with_scratch, eval_oblivious_linear_vec_simd, eval_poisson_loss,
    eval_poisson_loss_slice, eval_quantile_loss, eval_quantile_loss_slice, eval_tweedie_loss,
    eval_tweedie_loss_slice, exp_clamped_scaled_f64_into, exp_f64, exp_f64_into,
    exp_f64_into_with_backend, exp_shifted_f64_into, finalize_interactions_matrix_simd,
    gather_channel_values_indexed, gather_ordered_grads, gather_ordered_grads_f64,
    gather_vector_grads_indexed, huber_grad_hess_f64, huber_init_score, huber_init_score_slice,
    huber_loss_sample, is_avx2_fma_available, is_avx512_available, is_shap_avx2_fma_available,
    l1_grad_hess_f64, l1_init_score, l1_init_score_slice, l1_loss_sample, l2_init_score,
    l2_init_score_slice, lambdarank_discount_f64, lambdarank_gain_f64, ln_1p_f64, ln_1p_f64_into,
    ln_1p_f64_into_with_backend, ln_f64, ln_f64_into, ln_f64_into_with_backend, mape_grad_hess_f64,
    mape_init_score, mape_loss_sample, merge_channel_histograms_in_place, merge_histograms,
    merge_vector_histograms_in_place, multiclass_ova_init_scores, multiclass_ova_loss_sample,
    multiclass_softmax_init_scores, multiclass_softmax_init_scores_slice,
    multiclass_softmax_loss_sample, multiclass_softmax_row_grad_hess_f64,
    pack_channel_values_interleaved, pack_vector_grads_interleaved,
    pd_accumulate_unwound_leaf_scalar, pd_accumulate_unwound_leaf_vec, pd_fused_leaf_weights,
    pd_poly_extend_cold, pd_poly_extend_hot, pd_poly_unwind_single, poisson_grad_hess_f64,
    poisson_init_score, poisson_init_score_slice, poisson_loss_sample, quantile_grad_hess_f64,
    quantile_init_score, quantile_init_score_slice, quantile_loss_sample,
    reconstruct_channel_most_freq_bin, reconstruct_most_freq_bin_from_hist,
    reconstruct_vector_most_freq_bin, resolve_shap_backend, scan_unconstrained_numerical_split,
    scan_vector_unconstrained_numerical_split, shap_inter_propagate_ancestors,
    shap_quad_add_in_place, shap_quad_dot_checked, shap_quad_hadamard_into, shap_quad_scale_into,
    shap_quad_scale_mul_into, shap_vec_contract_quad_add, shap_vec_outer_init, sigmoid_f64,
    sigmoid_pair_f64, sigmoid_pair_f64_into, solve_regularized_weighted_quantile_in_place,
    subtract_channel_histograms, subtract_channel_histograms_in_place, subtract_histograms,
    subtract_histograms_in_place, subtract_vector_histograms, subtract_vector_histograms_in_place,
    sum_channel_values_contiguous, sum_channel_values_indexed, sum_vector_grads_contiguous,
    sum_vector_grads_indexed, tweedie_grad_hess_f64, tweedie_init_score, tweedie_init_score_slice,
    tweedie_loss_sample, validate_binary_targets, validate_binary_targets_slice,
    validate_l2_targets, validate_l2_targets_slice, validate_lambdarank_query_weights,
    validate_lambdarank_query_weights_slice, validate_lambdarank_targets_and_groups,
    validate_lambdarank_targets_and_groups_slice, validate_multiclass_targets,
    validate_multiclass_targets_slice, validate_non_negative_targets,
    validate_non_negative_targets_slice, validate_weights, validate_weights_slice,
    weighted_mean_f64_deterministic, xendcg_query_rng,
};
pub use parallel::{
    CacheLineAligned, CachePadded, CpuTopology, DEFAULT_SPIN_ITERS, MAX_POOL_THREADS,
    ParallelBackend, ThreadPool, in_outer_rayon_worker, is_in_parallel_worker,
};
pub use partition::{
    BundledSubFeatureWindow, DataPartition, FeatureSplit, NodeRange, PartitionBackend,
    PartitionColumn, SplitDecision, SplitKind, count_split_indices, is_avx2_available,
    is_partition_avx512_available, partition_indices_into,
};
pub use rng::{SplitMix64, Xoshiro256PlusPlus};
pub use synthetic::{CsrMatrix, SyntheticDataset, SyntheticSpec, WorkloadKind, WorkloadScale};
pub use tree::{
    EnsembleTrees, FlatTree, INFER_ROW_TILE, INFER_TREE_TILE, LEAF_NODE_INDEX, MAX_OBLIVIOUS_DEPTH,
    NODE_FLAG_CATEGORICAL, NODE_FLAG_DEFAULT_LEFT, NODE_FLAG_IS_LEAF, ObliviousLeafStat,
    ObliviousSplit, ObliviousTree, PostTransform, TreeEnsemble, TreeNode, TreeNodeStat,
    exp_link_f64,
};
pub use types::{
    FeatureKind, FloatSlice, FloatSliceIter, GradHess, GradHessF64, GradSample, HistBin,
    TargetSlice, WeightSlice,
};
