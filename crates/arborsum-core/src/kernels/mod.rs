//! Vector operations and numerically hardened histogram and objective micro-kernels.
//!
//! This module provides:
//! - LinearSpan-backed vector, norm, widening, and blocked tile-transpose kernels
//!   ([`dot`], [`dot_f32`], [`axpy`], [`scal`], [`vec_add_in_place`], [`vec_sub_in_place`],
//!   [`vec_add_into`], [`vec_sub_into`], [`scale_into`], [`hadamard_mul_into`],
//!   [`widen_f32_to_f64`], [`l2_norm`], [`l1_norm`], [`inf_norm`], [`l2_diff_norm`],
//!   [`linf_diff_norm`], [`argmax_abs`], [`neumaier_sum`], [`transpose_row_to_col`],
//!   [`transpose_row_to_col_widening`]).
//! - [`histogram`]: Cache-line-isolated [`LeafHistLayout`], zero-allocation parallel leaf
//!   gradient gathering, 4-buffer stack-unrolled dense and 3-tier sparse histogram builders
//!   with `0`-ULP `Scalar == Avx2` bit identity, vectorized histogram merge, 3-trigger
//!   cancellation-guarded subtraction, and single-entry AVX2 unconstrained numerical split
//!   scanning ([`scan_unconstrained_numerical_split`]).
//! - [`objective`]: Overflow- and cancellation-free objective micro-kernels (`L2`, `L1`, `Huber`,
//!   `Quantile`, `Poisson`, `Tweedie`, `BinaryLogLoss`, `MulticlassSoftmax`, `LambdaRank`),
//!   exact zero-allocation regularized weighted quantile/median leaf solver, deterministic
//!   fixed-block init-score / metric reductions, and zero-allocation parallel gradient evaluation.

#![deny(unsafe_code)]

pub mod forest_hist;
pub mod histogram;
pub mod math;
pub mod objective;
pub mod shap_simd;
#[cfg(target_arch = "x86_64")]
mod simd_avx512;
#[cfg(target_arch = "x86_64")]
mod simd_x86;
pub mod vector_hist;

pub use linearspan_blas::scal;
pub use linearspan_core::{inf_norm, l1_norm, l2_norm};

use linearspan_core::{MatMut, MatRef};

use crate::dataset::FloatElement;
use crate::{ArborError, Result};

#[cold]
fn map_binary_f64_error(
    context: &'static str,
    first_name: &str,
    first_context: &'static str,
    first: &[f64],
    second_context: &'static str,
    second: &[f64],
    error: linearspan_core::Error,
) -> ArborError {
    if let linearspan_core::Error::NonFiniteInput { name, index } = error {
        let (ctx, value) = if name == first_name {
            (first_context, first[index])
        } else {
            (second_context, second[index])
        };
        return ArborError::InvalidFloat {
            context: ctx,
            index,
            value,
        };
    }
    ArborError::matrix(context, error)
}

/// Compute a fixed-order inner product for TreeSHAP weights and coefficients.
/// LinearSpan retries an overflowing reduction on finite inputs with exact arithmetic
/// and preserves IEEE-754 gradual underflow on subnormal/tiny products (`1e-50..1e-200`).
#[inline]
pub fn dot(x: &[f64], y: &[f64]) -> Result<f64> {
    linearspan_blas::dot_gradual(x, y).map_err(|error| {
        map_binary_f64_error(
            "kernels::dot",
            "a",
            "kernels::dot(x)",
            x,
            "kernels::dot(y)",
            y,
            error,
        )
    })
}

/// Fast runtime-dispatched finiteness check over a block of `f32` values (`true` iff every
/// element is finite: `!is_nan() && !is_infinite()`).
#[inline]
pub(crate) fn block_all_finite_f32(values: &[f32]) -> bool {
    #[cfg(target_arch = "x86_64")]
    {
        if is_avx512_available() {
            return simd_avx512::block_all_finite_f32_avx512(values);
        }
        if std::arch::is_x86_feature_detected!("avx2") {
            return simd_x86::block_all_finite_f32_avx2(values);
        }
    }
    values.iter().all(|&v| v.is_finite())
}

/// Fast runtime-dispatched finiteness check over a block of `f64` values (`true` iff every
/// element is finite: `!is_nan() && !is_infinite()`).
#[inline]
pub(crate) fn block_all_finite_f64(values: &[f64]) -> bool {
    #[cfg(target_arch = "x86_64")]
    {
        if is_avx512_available() {
            return simd_avx512::block_all_finite_f64_avx512(values);
        }
        if std::arch::is_x86_feature_detected!("avx2") {
            return simd_x86::block_all_finite_f64_avx2(values);
        }
    }
    values.iter().all(|&v| v.is_finite())
}

/// Compute a widening `f32 -> f64` inner product with 4-way ordered accumulators.
#[inline]
pub fn dot_f32(x: &[f32], y: &[f32]) -> Result<f64> {
    linearspan_blas::dot_f32(x, y).map_err(|error| {
        if let linearspan_core::Error::NonFiniteInput { name, index } = error {
            let (context, value) = if name == "a" {
                ("kernels::dot_f32(x)", f64::from(x[index]))
            } else {
                ("kernels::dot_f32(y)", f64::from(y[index]))
            };
            return ArborError::InvalidFloat {
                context,
                index,
                value,
            };
        }
        ArborError::matrix("kernels::dot_f32", error)
    })
}

/// Accumulate `y += alpha * x` with one fused multiply-add per entry.
/// Length mismatches leave `y` unchanged.
#[inline]
pub fn axpy(alpha: f64, x: &[f64], y: &mut [f64]) -> Result<()> {
    linearspan_blas::axpy(alpha, x, y).map_err(|error| ArborError::matrix("kernels::axpy", error))
}

/// Add `rhs` into `dst` elementwise (`dst[i] += rhs[i]`) using exact IEEE-754 addition.
#[inline]
pub fn vec_add_in_place(dst: &mut [f64], rhs: &[f64]) -> Result<()> {
    linearspan_blas::vec_add_in_place(dst, rhs).map_err(|error| {
        map_binary_f64_error(
            "kernels::vec_add_in_place",
            "dst",
            "kernels::vec_add_in_place(dst)",
            dst,
            "kernels::vec_add_in_place(rhs)",
            rhs,
            error,
        )
    })
}

/// Subtract `rhs` from `dst` elementwise (`dst[i] -= rhs[i]`) using exact IEEE-754 subtraction.
#[inline]
pub fn vec_sub_in_place(dst: &mut [f64], rhs: &[f64]) -> Result<()> {
    linearspan_blas::vec_sub_in_place(dst, rhs).map_err(|error| {
        map_binary_f64_error(
            "kernels::vec_sub_in_place",
            "dst",
            "kernels::vec_sub_in_place(dst)",
            dst,
            "kernels::vec_sub_in_place(rhs)",
            rhs,
            error,
        )
    })
}

/// Write `dst[i] = a[i] + b[i]` using exact IEEE-754 addition without mutating `a` or `b`.
#[inline]
pub fn vec_add_into(dst: &mut [f64], a: &[f64], b: &[f64]) -> Result<()> {
    linearspan_blas::vec_add_into(dst, a, b).map_err(|error| {
        map_binary_f64_error(
            "kernels::vec_add_into",
            "a",
            "kernels::vec_add_into(a)",
            a,
            "kernels::vec_add_into(b)",
            b,
            error,
        )
    })
}

/// Write `dst[i] = a[i] - b[i]` using exact IEEE-754 subtraction without mutating `a` or `b`.
#[inline]
pub fn vec_sub_into(dst: &mut [f64], a: &[f64], b: &[f64]) -> Result<()> {
    linearspan_blas::vec_sub_into(dst, a, b).map_err(|error| {
        map_binary_f64_error(
            "kernels::vec_sub_into",
            "a",
            "kernels::vec_sub_into(a)",
            a,
            "kernels::vec_sub_into(b)",
            b,
            error,
        )
    })
}

/// Write `dst[i] = alpha * x[i]` with upfront finiteness and overflow validation.
#[inline]
pub fn scale_into(dst: &mut [f64], alpha: f64, x: &[f64]) -> Result<()> {
    linearspan_blas::scale_into(dst, alpha, x).map_err(|error| {
        if let linearspan_core::Error::NonFiniteInput { name, index } = error {
            let (context, value) = if name == "alpha" {
                ("kernels::scale_into(alpha)", alpha)
            } else {
                ("kernels::scale_into(x)", x[index])
            };
            return ArborError::InvalidFloat {
                context,
                index,
                value,
            };
        }
        ArborError::matrix("kernels::scale_into", error)
    })
}

/// Write the elementwise Hadamard product `dst[i] = a[i] * b[i]`.
#[inline]
pub fn hadamard_mul_into(dst: &mut [f64], a: &[f64], b: &[f64]) -> Result<()> {
    linearspan_blas::hadamard_mul_into(dst, a, b).map_err(|error| {
        map_binary_f64_error(
            "kernels::hadamard_mul_into",
            "a",
            "kernels::hadamard_mul_into(a)",
            a,
            "kernels::hadamard_mul_into(b)",
            b,
            error,
        )
    })
}

/// Widen every `f32` entry of `src` into `dst` as `f64` (`dst[i] = f64::from(src[i])`).
#[inline]
pub fn widen_f32_to_f64(src: &[f32], dst: &mut [f64]) -> Result<()> {
    linearspan_blas::widen_f32_to_f64(src, dst)
        .map_err(|error| ArborError::matrix("kernels::widen_f32_to_f64", error))
}

/// Compute the overflow-safe Euclidean distance `||a - b||_2`.
#[inline]
pub fn l2_diff_norm(a: &[f64], b: &[f64]) -> Result<f64> {
    linearspan_core::l2_diff_norm(a, b).map_err(|error| {
        map_binary_f64_error(
            "kernels::l2_diff_norm",
            "a",
            "kernels::l2_diff_norm(a)",
            a,
            "kernels::l2_diff_norm(b)",
            b,
            error,
        )
    })
}

/// Compute the Chebyshev distance `||a - b||_inf = max_i |a[i] - b[i]|`.
#[inline]
pub fn linf_diff_norm(a: &[f64], b: &[f64]) -> Result<f64> {
    linearspan_core::linf_diff_norm(a, b).map_err(|error| {
        map_binary_f64_error(
            "kernels::linf_diff_norm",
            "a",
            "kernels::linf_diff_norm(a)",
            a,
            "kernels::linf_diff_norm(b)",
            b,
            error,
        )
    })
}

/// Return the earliest index maximizing `|x[i]|`, or `Ok(None)` if `x` is empty.
#[inline]
pub fn argmax_abs(x: &[f64]) -> Result<Option<usize>> {
    linearspan_blas::argmax_abs(x).map_err(|error| {
        if let linearspan_core::Error::NonFiniteInput { index, .. } = error {
            return ArborError::InvalidFloat {
                context: "kernels::argmax_abs",
                index,
                value: x[index],
            };
        }
        ArborError::matrix("kernels::argmax_abs", error)
    })
}

/// Compute a Neumaier compensated sum over `values` with exact fallback on high cancellation.
#[inline]
pub fn neumaier_sum(values: &[f64]) -> Result<f64> {
    linearspan_core::neumaier_sum(values).map_err(|error| {
        if let linearspan_core::Error::NonFiniteInput { index, .. } = error {
            return ArborError::InvalidFloat {
                context: "kernels::neumaier_sum",
                index,
                value: values[index],
            };
        }
        ArborError::matrix("kernels::neumaier_sum", error)
    })
}

/// Blocked row-major to column-major transpose of an `(n_rows, n_cols)` slice (`dst[c * n_rows + r] = src[r * n_cols + c]`).
pub fn transpose_row_to_col<T: FloatElement>(
    src: &[T],
    n_rows: usize,
    n_cols: usize,
    dst: &mut [T],
) -> Result<()> {
    const CTX: &str = "kernels::transpose_row_to_col";
    let src_mat = MatRef::from_row_major_slice(src, n_rows, n_cols)
        .map_err(|e| ArborError::matrix(CTX, e))?;
    let dst_mat = MatMut::from_col_major_slice_mut(dst, n_rows, n_cols)
        .map_err(|e| ArborError::matrix(CTX, e))?;
    linearspan_blas::transpose_tile_row_to_col(src_mat, dst_mat)
        .map_err(|e| ArborError::matrix(CTX, e))
}

/// Blocked widening row-major to column-major transpose of an `(n_rows, n_cols)` slice into `f64`.
pub fn transpose_row_to_col_widening<T: FloatElement>(
    src: &[T],
    n_rows: usize,
    n_cols: usize,
    dst: &mut [f64],
) -> Result<()> {
    const CTX: &str = "kernels::transpose_row_to_col_widening";
    let src_mat = MatRef::from_row_major_slice(src, n_rows, n_cols)
        .map_err(|e| ArborError::matrix(CTX, e))?;
    let dst_mat = MatMut::from_col_major_slice_mut(dst, n_rows, n_cols)
        .map_err(|e| ArborError::matrix(CTX, e))?;
    linearspan_blas::transpose_tile_row_to_col_widening(src_mat, dst_mat)
        .map_err(|e| ArborError::matrix(CTX, e))
}

pub use forest_hist::{
    ForestClassificationCriterion, ForestNumericalFallbackWinner, ForestNumericalSplitScanResult,
    ForestNumericalSplitWinner, build_forest_bundle_subfeature_class_hist_contiguous,
    build_forest_bundle_subfeature_class_hist_indexed, build_forest_column_class_hist_contiguous,
    build_forest_column_class_hist_indexed, gather_forest_class_samples_indexed,
    reconstruct_forest_class_most_freq_bin, scan_forest_multiclass_numerical_split,
    subtract_forest_class_histograms_in_place,
};
pub use histogram::{
    DENSE_U16_MAX_4BUF_BINS, FeatureHistSlotMeta, KernelBackend, LeafHistLayout, SubtractionStatus,
    UnconstrainedSplitWinner, build_column_histogram_contiguous,
    build_column_histogram_contiguous_f64, build_column_histogram_det_block_contiguous,
    build_column_histogram_det_block_contiguous_f64, build_column_histogram_det_block_indexed,
    build_column_histogram_det_block_indexed_f64,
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
    build_histogram_sparse_indexed_f64, gather_ordered_grads, gather_ordered_grads_f64,
    is_avx512_available, merge_histograms, reconstruct_most_freq_bin_from_hist,
    scan_unconstrained_numerical_split, subtract_histograms, subtract_histograms_in_place,
};
pub use math::{
    MATH_TILE_LEN, MathBackend, exp_clamped_scaled_f64_into, exp_f64, exp_f64_into,
    exp_f64_into_with_backend, exp_shifted_f64_into, is_avx2_fma_available, ln_1p_f64,
    ln_1p_f64_into, ln_1p_f64_into_with_backend, ln_f64, ln_f64_into, ln_f64_into_with_backend,
    sigmoid_pair_f64_into,
};
pub use objective::{
    BINARY_INIT_PROB_EPS, BINARY_LOGLOSS_HESS_FLOOR, GLM_HESS_FLOOR, LAMBDARANK_MAX_RELEVANCE,
    LAMBDARANK_SIGMA, LambdaRankScratch, MULTICLASS_INIT_PROB_EPS, POISSON_SCORE_CLAMP,
    QuantileRenewalParams, TWEEDIE_SCORE_CLAMP, binary_logloss_grad_hess_f64,
    binary_logloss_init_score, binary_logloss_init_score_slice, binary_logloss_sample,
    compute_binary_logloss_gradients, compute_binary_logloss_gradients_slice,
    compute_huber_gradients, compute_huber_gradients_slice, compute_l1_gradients,
    compute_l1_gradients_slice, compute_l2_gradients, compute_l2_gradients_slice,
    compute_lambdarank_gradients, compute_lambdarank_gradients_slice,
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
    eval_mape_loss, eval_multiclass_ova_loss, eval_multiclass_softmax_loss,
    eval_multiclass_softmax_loss_slice, eval_ndcg_loss, eval_ndcg_loss_with_scratch,
    eval_poisson_loss, eval_poisson_loss_slice, eval_quantile_loss, eval_quantile_loss_slice,
    eval_tweedie_loss, eval_tweedie_loss_slice, huber_grad_hess_f64, huber_init_score,
    huber_init_score_slice, huber_loss_sample, l1_grad_hess_f64, l1_init_score,
    l1_init_score_slice, l1_loss_sample, l2_init_score, l2_init_score_slice,
    lambdarank_discount_f64, lambdarank_gain_f64, mape_grad_hess_f64, mape_init_score,
    mape_loss_sample, multiclass_ova_init_scores, multiclass_ova_loss_sample,
    multiclass_softmax_init_scores, multiclass_softmax_init_scores_slice,
    multiclass_softmax_loss_sample, multiclass_softmax_row_grad_hess_f64, poisson_grad_hess_f64,
    poisson_init_score, poisson_init_score_slice, poisson_loss_sample, quantile_grad_hess_f64,
    quantile_init_score, quantile_init_score_slice, quantile_loss_sample, sigmoid_f64,
    sigmoid_pair_f64, solve_regularized_weighted_quantile_in_place, tweedie_grad_hess_f64,
    tweedie_init_score, tweedie_init_score_slice, tweedie_loss_sample, validate_binary_targets,
    validate_binary_targets_slice, validate_l2_targets, validate_l2_targets_slice,
    validate_lambdarank_query_weights, validate_lambdarank_query_weights_slice,
    validate_lambdarank_targets_and_groups, validate_lambdarank_targets_and_groups_slice,
    validate_multiclass_targets, validate_multiclass_targets_slice, validate_non_negative_targets,
    validate_non_negative_targets_slice, validate_weights, validate_weights_slice,
    weighted_mean_f64_deterministic, xendcg_query_rng,
};
pub use shap_simd::{
    FixedGlSimdRule, LIN_SIMD_FLAG_DEFAULT_LEFT, LIN_SIMD_FLAG_LEFT_Z_ZERO,
    LIN_SIMD_FLAG_RIGHT_Z_ZERO, LIN_SIMD_FLAG_STRICT_LT, LinearSimdNode, ObliviousLinearSimdView,
    ShapFeatureCond, eval_linear_hot_interactions_simd, eval_linear_hot_tree_simd,
    eval_oblivious_linear_vec_simd, finalize_interactions_matrix_simd, is_shap_avx2_fma_available,
    pd_accumulate_unwound_leaf_scalar, pd_accumulate_unwound_leaf_vec, pd_fused_leaf_weights,
    pd_poly_extend_cold, pd_poly_extend_hot, pd_poly_unwind_single, resolve_shap_backend,
    shap_inter_propagate_ancestors, shap_quad_add_in_place, shap_quad_dot_checked,
    shap_quad_hadamard_into, shap_quad_scale_into, shap_quad_scale_mul_into,
    shap_vec_contract_quad_add, shap_vec_outer_init,
};
pub use vector_hist::{
    ChannelSample, SplitSufficientStatsF64, SufficientStatsF64, VectorUnconstrainedSplitWinner,
    accum_channel_bundle_raw_contiguous, accum_channel_bundle_raw_indexed,
    accum_vector_bundle_raw_contiguous, accum_vector_bundle_raw_indexed,
    accumulate_indexed_sums_f64, accumulate_leaf_stats_by_id_f64,
    accumulate_oblivious_cell_unconstrained_gains, accumulate_split_stats_f64,
    build_channel_bundle_histograms_contiguous, build_channel_bundle_histograms_indexed,
    build_channel_bundle_subfeature_histogram_indexed, build_channel_column_histogram_contiguous,
    build_channel_column_histogram_indexed, build_vector_column_histogram_contiguous,
    build_vector_column_histogram_indexed, gather_channel_values_indexed,
    gather_vector_grads_indexed, merge_channel_histograms_in_place,
    merge_vector_histograms_in_place, pack_channel_values_interleaved,
    pack_vector_grads_interleaved, reconstruct_channel_most_freq_bin,
    reconstruct_vector_most_freq_bin, scan_vector_unconstrained_numerical_split,
    subtract_channel_histograms, subtract_channel_histograms_in_place, subtract_vector_histograms,
    subtract_vector_histograms_in_place, sum_channel_values_contiguous, sum_channel_values_indexed,
    sum_vector_grads_contiguous, sum_vector_grads_indexed,
};

#[cfg(test)]
mod vector_tests {
    use super::*;

    #[test]
    fn vector_kernels_match_scalar_fma_order_across_unaligned_tails() {
        let mut rng = crate::Xoshiro256PlusPlus::from_seed(0x519);
        let x: Vec<_> = (0..67).map(|_| rng.next_f64() - 0.5).collect();
        let mut y: Vec<_> = (0..67).map(|_| rng.next_f64() - 0.5).collect();
        for n in 0..=65 {
            let a = &x[1..1 + n];
            let b = &mut y[2..2 + n];
            let mut lanes = [0.0; 4];
            let mut tail = 0.0;
            for i in 0..n {
                if i < n / 4 * 4 {
                    lanes[i % 4] = a[i].mul_add(b[i], lanes[i % 4]);
                } else {
                    tail = a[i].mul_add(b[i], tail);
                }
            }
            let expected = ((lanes[0] + lanes[1]) + (lanes[2] + lanes[3])) + tail;
            assert_eq!(dot(a, b).unwrap().to_bits(), expected.to_bits());
            let old = b.to_vec();
            axpy(0.3, a, b).unwrap();
            scal(0.75, b);
            for i in 0..n {
                assert_eq!(
                    b[i].to_bits(),
                    (0.3_f64.mul_add(a[i], old[i]) * 0.75).to_bits()
                );
            }
        }
    }

    #[test]
    fn vector_failures_have_arbor_diagnostics_and_exact_retry_is_used() {
        let mut y = [1.0, 2.0];
        assert!(matches!(
            axpy(1.0, &[1.0], &mut y),
            Err(ArborError::ShapeMismatch { .. })
        ));
        assert_eq!(y, [1.0, 2.0]);
        assert!(matches!(
            dot(&y, &[1.0, f64::INFINITY]),
            Err(ArborError::InvalidFloat {
                index: 1,
                value: f64::INFINITY,
                ..
            })
        ));
        assert_eq!(
            dot(&[f64::MAX, f64::MAX, 3.0], &[2.0, -2.0, 1.0]).unwrap(),
            3.0
        );
        assert!(matches!(
            dot(&[f64::MAX], &[2.0]),
            Err(ArborError::InvalidData { .. })
        ));

        // Verify new 0.1.3 vector, norm, widening, and transpose wrappers.
        let mut dst = [1.0, 2.0, 3.0];
        vec_add_in_place(&mut dst, &[10.0, 20.0, 30.0]).unwrap();
        assert_eq!(dst, [11.0, 22.0, 33.0]);
        vec_sub_in_place(&mut dst, &[1.0, 2.0, 3.0]).unwrap();
        assert_eq!(dst, [10.0, 20.0, 30.0]);

        let mut out = [0.0; 3];
        vec_add_into(&mut out, &[1.0, 2.0, 3.0], &[4.0, 5.0, 6.0]).unwrap();
        assert_eq!(out, [5.0, 7.0, 9.0]);
        vec_sub_into(&mut out, &[5.0, 7.0, 9.0], &[1.0, 2.0, 3.0]).unwrap();
        assert_eq!(out, [4.0, 5.0, 6.0]);
        scale_into(&mut out, 2.5, &[2.0, -4.0, 6.0]).unwrap();
        assert_eq!(out, [5.0, -10.0, 15.0]);
        hadamard_mul_into(&mut out, &[2.0, 3.0, 4.0], &[5.0, -2.0, 0.5]).unwrap();
        assert_eq!(out, [10.0, -6.0, 2.0]);

        assert_eq!(argmax_abs(&[1.0, -4.0, 4.0]).unwrap(), Some(1));
        assert_eq!(l1_norm(&[1.0, -2.5, 3.5]), 7.0);
        assert_eq!(inf_norm(&[1.0, -7.5, 3.5]), 7.5);
        assert_eq!(l2_diff_norm(&[1.0, 5.0], &[4.0, 1.0]).unwrap(), 5.0);
        assert_eq!(linf_diff_norm(&[1.0, 5.0], &[4.0, 1.0]).unwrap(), 4.0);
        assert_eq!(dot_f32(&[2.0_f32, -3.0], &[4.0_f32, 5.0]).unwrap(), -7.0);
        assert_eq!(neumaier_sum(&[1e20, 1.0, -1e20]).unwrap(), 1.0);

        let mut widened = [0.0_f64; 3];
        widen_f32_to_f64(&[1.5_f32, -2.25, 0.0], &mut widened).unwrap();
        assert_eq!(widened, [1.5, -2.25, 0.0]);

        let mut cm_f32 = [0.0_f32; 6];
        let mut cm_f64 = [0.0_f64; 6];
        transpose_row_to_col(&[1.0_f32, 2.0, 3.0, 4.0, 5.0, 6.0], 2, 3, &mut cm_f32).unwrap();
        transpose_row_to_col_widening(&[1.0_f32, 2.0, 3.0, 4.0, 5.0, 6.0], 2, 3, &mut cm_f64)
            .unwrap();
        assert_eq!(cm_f32, [1.0, 4.0, 2.0, 5.0, 3.0, 6.0]);
        assert_eq!(cm_f64, [1.0, 4.0, 2.0, 5.0, 3.0, 6.0]);

        // Verify non-finite value recovery into ArborError::InvalidFloat.
        assert!(matches!(
            vec_add_into(&mut out, &[1.0, 2.0, 3.0], &[1.0, f64::NEG_INFINITY, 3.0]),
            Err(ArborError::InvalidFloat {
                context: "kernels::vec_add_into(b)",
                index: 1,
                value,
            }) if value == f64::NEG_INFINITY
        ));
        assert!(matches!(
            scale_into(&mut out, f64::NAN, &[1.0, 2.0, 3.0]),
            Err(ArborError::InvalidFloat {
                context: "kernels::scale_into(alpha)",
                index: 0,
                value,
            }) if value.is_nan()
        ));
    }

    #[test]
    fn dot_gradual_underflow_and_overflow_cancellation_len_600() {
        let n = 600usize;
        // 1e-50 scale: normal product sum = 600 * 1e-100.
        let v50 = vec![1e-50_f64; n];
        let d50 = dot(&v50, &v50).expect("1e-50 dot must succeed");
        assert!(d50.is_finite() && d50 > 0.0);
        assert!((d50 - 600e-100).abs() <= 1e-112);

        // 1e-160 scale: each product 1e-320 is subnormal, sum 6e-318 is subnormal (must not error!).
        let v160 = vec![1e-160_f64; n];
        let d160 = dot(&v160, &v160).expect("1e-160 subnormal dot must succeed under dot_gradual");
        assert!(d160.is_finite() && d160 > 0.0);

        // 1e-200 scale: products underflow to +0.0 cleanly under IEEE-754 gradual underflow.
        let v200 = vec![1e-200_f64; n];
        let d200 = dot(&v200, &v200).expect("1e-200 gradual-underflow dot must return +0.0");
        assert_eq!(d200.to_bits(), 0.0_f64.to_bits());

        // Large-length overflow cancellation replay still recovers exact finite sum.
        let mut a = vec![1.0_f64; n];
        let mut b = vec![1.0_f64; n];
        a[0] = f64::MAX;
        b[0] = 2.0;
        a[1] = f64::MAX;
        b[1] = -2.0;
        assert_eq!(dot(&a, &b).unwrap(), (n - 2) as f64);
    }
}
