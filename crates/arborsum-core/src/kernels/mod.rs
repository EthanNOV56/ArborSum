//! Vector operations and numerically hardened histogram and objective micro-kernels.
//!
//! This module provides:
//! - [`dot`], [`axpy`] and [`scal`]: LinearSpan vector kernels for TreeSHAP and forests.
//! - [`histogram`]: Cache-line-isolated [`LeafHistLayout`], zero-allocation parallel leaf
//!   gradient gathering, 4-buffer stack-unrolled dense and 3-tier sparse histogram builders
//!   with `0`-ULP `Scalar == Avx2` bit identity, vectorized histogram merge, and 3-trigger
//!   cancellation-guarded subtraction.
//! - [`objective`]: Overflow- and cancellation-free objective micro-kernels (`L2`, `L1`, `Huber`,
//!   `Quantile`, `Poisson`, `Tweedie`, `BinaryLogLoss`, `MulticlassSoftmax`, `LambdaRank`),
//!   exact zero-allocation regularized weighted quantile/median leaf solver, deterministic
//!   fixed-block init-score / metric reductions, and zero-allocation parallel gradient evaluation.

#![deny(unsafe_code)]

pub mod histogram;
pub mod objective;
#[cfg(target_arch = "x86_64")]
mod simd_x86;

pub use linearspan_blas::scal;

use crate::{ArborError, Result};

/// Compute a fixed-order inner product for TreeSHAP weights and coefficients.
/// LinearSpan retries an overflowing reduction on finite inputs with exact arithmetic.
#[inline]
pub fn dot(x: &[f64], y: &[f64]) -> Result<f64> {
    linearspan_blas::dot(x, y).map_err(|error| {
        if let linearspan_core::Error::NonFiniteInput { index, .. } = error {
            // LinearSpan checks the first operand before the second.
            let (context, value) = if !x[index].is_finite() {
                ("kernels::dot(x)", x[index])
            } else {
                ("kernels::dot(y)", y[index])
            };
            return ArborError::InvalidFloat {
                context,
                index,
                value,
            };
        }
        ArborError::matrix("kernels::dot", error)
    })
}

/// Accumulate `y += alpha * x` with one fused multiply-add per entry.
/// Length mismatches leave `y` unchanged.
#[inline]
pub fn axpy(alpha: f64, x: &[f64], y: &mut [f64]) -> Result<()> {
    linearspan_blas::axpy(alpha, x, y).map_err(|error| ArborError::matrix("kernels::axpy", error))
}

pub use histogram::{
    DENSE_U16_MAX_4BUF_BINS, FeatureHistSlotMeta, KernelBackend, LeafHistLayout, SubtractionStatus,
    build_column_histogram_contiguous, build_column_histogram_det_block_contiguous,
    build_column_histogram_det_block_indexed, build_column_histogram_indexed,
    build_histogram_dense_u4_contiguous, build_histogram_dense_u4_indexed,
    build_histogram_dense_u8_contiguous, build_histogram_dense_u8_indexed,
    build_histogram_dense_u16_contiguous, build_histogram_dense_u16_indexed,
    build_histogram_sparse_contiguous, build_histogram_sparse_indexed, gather_ordered_grads,
    merge_histograms, reconstruct_most_freq_bin_from_hist, subtract_histograms,
    subtract_histograms_in_place,
};
pub use objective::{
    BINARY_INIT_PROB_EPS, BINARY_LOGLOSS_HESS_FLOOR, GLM_HESS_FLOOR, LAMBDARANK_MAX_RELEVANCE,
    LAMBDARANK_SIGMA, LambdaRankScratch, MULTICLASS_INIT_PROB_EPS, POISSON_SCORE_CLAMP,
    QuantileRenewalParams, TWEEDIE_SCORE_CLAMP, binary_logloss_grad_hess_f64,
    binary_logloss_init_score, binary_logloss_sample, compute_binary_logloss_gradients,
    compute_huber_gradients, compute_l1_gradients, compute_l2_gradients,
    compute_lambdarank_gradients, compute_lambdarank_gradients_with_scratch,
    compute_multiclass_softmax_gradients, compute_multiclass_softmax_gradients_for_class,
    compute_poisson_gradients, compute_quantile_gradients, compute_tweedie_gradients,
    eval_binary_logloss_raw, eval_huber_loss, eval_l1_mae, eval_l2_mse, eval_lambdarank_ndcg_loss,
    eval_lambdarank_ndcg_loss_with_scratch, eval_multiclass_softmax_loss, eval_poisson_loss,
    eval_quantile_loss, eval_tweedie_loss, huber_grad_hess_f64, huber_init_score,
    huber_loss_sample, l1_grad_hess_f64, l1_init_score, l1_loss_sample, l2_init_score,
    lambdarank_discount_f64, lambdarank_gain_f64, multiclass_softmax_init_scores,
    multiclass_softmax_loss_sample, multiclass_softmax_row_grad_hess_f64, poisson_grad_hess_f64,
    poisson_init_score, poisson_loss_sample, quantile_grad_hess_f64, quantile_init_score,
    quantile_loss_sample, sigmoid_f64, sigmoid_pair_f64,
    solve_regularized_weighted_quantile_in_place, tweedie_grad_hess_f64, tweedie_init_score,
    tweedie_loss_sample, validate_binary_targets, validate_l2_targets,
    validate_lambdarank_query_weights, validate_lambdarank_targets_and_groups,
    validate_multiclass_targets, validate_non_negative_targets, validate_weights,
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
    }
}
