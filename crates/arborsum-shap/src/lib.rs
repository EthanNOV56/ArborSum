//! TreeSHAP interpretability algorithms for ArborSum.
//!
//! `arborsum-shap` is a safe-Rust L1 crate for Exact TreeSHAP and Linear TreeSHAP
//! over ArborSum's flat tree IR. Full TreeSHAP explainers are scheduled for
//! Phase 2; Milestone M0 establishes the crate boundary and checked output
//! buffer sizing via [`ShapOutputLayout`].

#![forbid(unsafe_code)]

use arborsum_core::{ArborError, Result};

/// Output buffer geometry for per-sample SHAP feature attributions plus bias term.
///
/// Each row stores `n_features` feature attributions followed by 1 trailing
/// expected-value (bias) column, totaling `n_rows * (n_features + 1)` elements.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct ShapOutputLayout {
    /// Number of input samples (`>= 1`).
    pub n_rows: usize,
    /// Number of input features (`>= 1`).
    pub n_features: usize,
}

impl ShapOutputLayout {
    /// Computes the required output element count `n_rows * (n_features + 1)` with
    /// explicit zero and arithmetic overflow validation.
    pub fn checked_buffer_len(&self) -> Result<usize> {
        if self.n_rows == 0 {
            return Err(ArborError::InvalidConfig {
                field: "n_rows",
                reason: "must be >= 1, got 0".to_string(),
            });
        }
        if self.n_features == 0 {
            return Err(ArborError::InvalidConfig {
                field: "n_features",
                reason: "must be >= 1, got 0".to_string(),
            });
        }
        let cols_with_bias =
            self.n_features
                .checked_add(1)
                .ok_or_else(|| ArborError::InvalidConfig {
                    field: "n_features",
                    reason: format!("n_features ({}) + 1 overflows usize", self.n_features),
                })?;
        self.n_rows
            .checked_mul(cols_with_bias)
            .ok_or_else(|| ArborError::InvalidConfig {
                field: "n_rows",
                reason: format!(
                    "n_rows ({}) * (n_features + 1) ({cols_with_bias}) overflows usize",
                    self.n_rows
                ),
            })
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn checked_buffer_len_includes_bias_column() {
        let layout = ShapOutputLayout {
            n_rows: 100,
            n_features: 10,
        };
        assert_eq!(layout.checked_buffer_len().expect("valid layout"), 1_100);
    }

    #[test]
    fn checked_buffer_len_rejects_zero_dimensions() {
        let zero_rows = ShapOutputLayout {
            n_rows: 0,
            n_features: 8,
        };
        assert!(matches!(
            zero_rows.checked_buffer_len(),
            Err(ArborError::InvalidConfig {
                field: "n_rows",
                ..
            })
        ));

        let zero_features = ShapOutputLayout {
            n_rows: 8,
            n_features: 0,
        };
        assert!(matches!(
            zero_features.checked_buffer_len(),
            Err(ArborError::InvalidConfig {
                field: "n_features",
                ..
            })
        ));
    }

    #[test]
    fn checked_buffer_len_rejects_addition_and_multiplication_overflow() {
        let add_overflow = ShapOutputLayout {
            n_rows: 1,
            n_features: usize::MAX,
        };
        assert!(matches!(
            add_overflow.checked_buffer_len(),
            Err(ArborError::InvalidConfig {
                field: "n_features",
                ..
            })
        ));

        let mul_overflow = ShapOutputLayout {
            n_rows: usize::MAX / 2 + 1,
            n_features: 2,
        };
        assert!(matches!(
            mul_overflow.checked_buffer_len(),
            Err(ArborError::InvalidConfig {
                field: "n_rows",
                ..
            })
        ));
    }
}
