//! Numerically hardened scalar and AVX2 histogram and objective micro-kernels.
//!
//! This module provides:
//! - [`histogram`]: Cache-line-isolated [`LeafHistLayout`], zero-allocation parallel leaf
//!   gradient gathering, 4-buffer stack-unrolled dense and 3-tier sparse histogram builders
//!   with `0`-ULP `Scalar == Avx2` bit identity, vectorized histogram merge, and 3-trigger
//!   cancellation-guarded subtraction.
//! - [`objective`]: Overflow- and cancellation-free L2 and binary log-loss scalar primitives,
//!   deterministic fixed-block init-score / metric reductions, and zero-allocation parallel
//!   gradient evaluation.

#![deny(unsafe_code)]

pub mod histogram;
pub mod objective;
#[cfg(target_arch = "x86_64")]
mod simd_x86;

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
    BINARY_INIT_PROB_EPS, BINARY_LOGLOSS_HESS_FLOOR, binary_logloss_grad_hess_f64,
    binary_logloss_init_score, binary_logloss_sample, compute_binary_logloss_gradients,
    compute_l2_gradients, eval_binary_logloss_raw, eval_l2_mse, l2_init_score, sigmoid_f64,
    sigmoid_pair_f64, validate_binary_targets, validate_l2_targets, validate_weights,
};
