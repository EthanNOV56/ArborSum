//! Validated configuration and output buffer geometry for `arborsum-shap`.

use arborsum_core::{ArborError, MAX_POOL_THREADS, ParallelMode, ParallelismConfig, Result};

/// Output buffer geometry for per-sample SHAP feature attributions plus trailing bias column.
///
/// For `num_outputs == K >= 1`, row `r` and output `k in 0..K` occupy the contiguous slice
/// `base .. base + (n_features + 1)` where `base = (r * K + k) * (n_features + 1)`:
/// - `out[base + j] = phi_{j, k}(x_r)` for `j in 0..n_features`,
/// - `out[base + n_features] = expected_values[k]` (`phi_{0, k}`).
///
/// Together they satisfy `out[base .. base + n_features + 1].iter().sum::<f64>() == f_raw_k(x_r)`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct ShapOutputLayout {
    /// Number of input samples (`>= 1`).
    pub n_rows: usize,
    /// Number of input features (`>= 1`).
    pub n_features: usize,
}

impl ShapOutputLayout {
    /// Computes the single-output element count `n_rows * (n_features + 1)` with explicit
    /// zero-dimension and arithmetic overflow validation.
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

    /// Computes the multi-output element count `n_rows * num_outputs * (n_features + 1)` with
    /// explicit zero-dimension and arithmetic overflow validation.
    pub fn checked_multi_output_buffer_len(&self, num_outputs: usize) -> Result<usize> {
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
        if num_outputs == 0 {
            return Err(ArborError::InvalidConfig {
                field: "num_outputs",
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
        let per_row =
            num_outputs
                .checked_mul(cols_with_bias)
                .ok_or_else(|| ArborError::InvalidConfig {
                    field: "num_outputs",
                    reason: format!(
                        "num_outputs ({num_outputs}) * (n_features + 1) ({cols_with_bias}) overflows usize"
                    ),
                })?;
        self.n_rows
            .checked_mul(per_row)
            .ok_or_else(|| ArborError::InvalidConfig {
                field: "n_rows",
                reason: format!(
                    "n_rows ({}) * num_outputs * (n_features + 1) ({per_row}) overflows usize",
                    self.n_rows
                ),
            })
    }
}

/// Output buffer geometry for per-sample SHAP pairwise interaction matrices plus trailing bias term.
///
/// For `num_outputs == K >= 1`, sample `r` and output `k in 0..K` occupy the contiguous slice
/// `base .. base + (p * p + 1)` where `p = n_features` and `base = (r * K + k) * (p * p + 1)`:
/// - `out[base + i * p + j] = Phi_{i, j, k}(x_r)` for `i, j in 0..p` (symmetric: `Phi_{i, j} == Phi_{j, i}`),
/// - `out[base + p * p] = expected_values[k]` (`phi_{0, k}`).
///
/// Row sums recover main attributions (`sum_j Phi_{i, j, k} == phi_{i, k}`) and total
/// sum plus bias recovers the raw ensemble prediction (`phi_{0, k} + sum_{i, j} Phi_{i, j, k} == f_raw_k(x_r)`).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct ShapInteractionLayout {
    /// Number of input samples (`>= 1`).
    pub n_rows: usize,
    /// Number of input features (`>= 1`).
    pub n_features: usize,
    /// Number of ensemble outputs (`>= 1`).
    pub num_outputs: usize,
}

impl ShapInteractionLayout {
    /// Computes the required output element count `n_rows * num_outputs * (n_features * n_features + 1)`
    /// with explicit zero-dimension and arithmetic overflow validation.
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
        if self.num_outputs == 0 {
            return Err(ArborError::InvalidConfig {
                field: "num_outputs",
                reason: "must be >= 1, got 0".to_string(),
            });
        }
        let p_sq = self
            .n_features
            .checked_mul(self.n_features)
            .ok_or_else(|| ArborError::InvalidConfig {
                field: "n_features",
                reason: format!("n_features ({}) squared overflows usize", self.n_features),
            })?;
        let per_output = p_sq
            .checked_add(1)
            .ok_or_else(|| ArborError::InvalidConfig {
                field: "n_features",
                reason: format!("n_features^2 ({p_sq}) + 1 overflows usize"),
            })?;
        let per_row =
            self.num_outputs
                .checked_mul(per_output)
                .ok_or_else(|| ArborError::InvalidConfig {
                    field: "num_outputs",
                    reason: format!(
                        "num_outputs ({}) * (n_features^2 + 1) ({per_output}) overflows usize",
                        self.num_outputs
                    ),
                })?;
        self.n_rows
            .checked_mul(per_row)
            .ok_or_else(|| ArborError::InvalidConfig {
                field: "n_rows",
                reason: format!(
                    "n_rows ({}) * num_outputs * (n_features^2 + 1) ({per_row}) overflows usize",
                    self.n_rows
                ),
            })
    }
}

/// TreeSHAP algorithm selector.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum TreeShapAlgorithm {
    /// Automatically selects [`Self::PathDependent`] for trivial ensembles (`max_depth <= 1`)
    /// and `O(T * L * ceil(D / 2))` Gauss-Legendre [`Self::Linear`] TreeSHAP for `max_depth >= 2`.
    #[default]
    Auto,
    /// Exact `O(T * L * ceil(D / 2))` Gauss-Legendre Quadrature Linear TreeSHAP (`kappa = 1.0`).
    Linear,
    /// Exact `O(T * L * D^2)` division-free unscaled-polynomial Path-Dependent TreeSHAP
    /// (Lundberg et al., Nature Machine Intelligence 2020).
    PathDependent,
}

/// Node cover weight source for Path-Dependent and Gauss-Legendre Linear TreeSHAP.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum CoverSource {
    /// Selects `TreeNodeStat::sum_hess` per tree when all leaves in that tree have strictly
    /// positive finite `sum_hess > 0.0`, falling back to `TreeNodeStat::sample_count` otherwise.
    #[default]
    Auto,
    /// Requires strictly positive `TreeNodeStat::sum_hess > 0.0` on every leaf of every tree.
    SumHess,
    /// Uses exact integer `TreeNodeStat::sample_count` (`>= 1`) on every leaf.
    SampleCount,
}

/// Validated configuration for [`crate::TreeShapExplainer`].
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct TreeShapConfig {
    /// TreeSHAP algorithm (`Auto` -> `PathDependent` for `max_depth <= 1`, `Linear` otherwise;
    /// or explicit `Linear` / `PathDependent`).
    pub algorithm: TreeShapAlgorithm,
    /// Leaf cover weight source used to reconstruct conserved internal covers bottom-up.
    pub cover_source: CoverSource,
    /// Thread-pool configuration used by allocating batch convenience methods.
    pub parallelism: ParallelismConfig,
}

impl TreeShapConfig {
    /// Creates a default [`TreeShapConfig`] (`Auto`, `CoverSource::Auto`, auto threads).
    #[inline]
    pub const fn new() -> Self {
        Self {
            algorithm: TreeShapAlgorithm::Auto,
            cover_source: CoverSource::Auto,
            parallelism: ParallelismConfig {
                num_threads: None,
                mode: ParallelMode::Auto,
            },
        }
    }

    /// Selects the TreeSHAP algorithm (`Auto`, `Linear`, or `PathDependent`).
    #[inline]
    pub const fn with_algorithm(mut self, algorithm: TreeShapAlgorithm) -> Self {
        self.algorithm = algorithm;
        self
    }

    /// Selects the node cover weight source (`Auto`, `SumHess`, or `SampleCount`).
    #[inline]
    pub const fn with_cover_source(mut self, cover_source: CoverSource) -> Self {
        self.cover_source = cover_source;
        self
    }

    /// Sets an explicit thread count (`>= 1`, `<= MAX_POOL_THREADS`) on [`Self::parallelism`].
    #[inline]
    pub const fn with_threads(mut self, num_threads: usize) -> Self {
        self.parallelism.num_threads = Some(num_threads);
        self
    }

    /// Replaces the full [`ParallelismConfig`] on this configuration.
    #[inline]
    pub const fn with_parallelism(mut self, parallelism: ParallelismConfig) -> Self {
        self.parallelism = parallelism;
        self
    }

    /// Validates all configuration invariants without clamping invalid user inputs.
    pub fn validate(&self) -> Result<()> {
        validate_parallelism(&self.parallelism)
    }
}

/// Validates [`ParallelismConfig`] without clamping (`0` and `> MAX_POOL_THREADS` are rejected).
pub(crate) fn validate_parallelism(parallelism: &ParallelismConfig) -> Result<()> {
    parallelism.validate()?;
    if let Some(n) = parallelism.num_threads
        && n > MAX_POOL_THREADS
    {
        return Err(ArborError::InvalidConfig {
            field: "num_threads",
            reason: format!("must be <= {MAX_POOL_THREADS}, got {n}"),
        });
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn output_layout_single_and_multi_output_validation() {
        let layout = ShapOutputLayout {
            n_rows: 100,
            n_features: 10,
        };
        assert_eq!(layout.checked_buffer_len().expect("valid single"), 1_100);
        assert_eq!(
            layout
                .checked_multi_output_buffer_len(4)
                .expect("valid multi"),
            4_400
        );

        assert!(matches!(
            ShapOutputLayout {
                n_rows: 0,
                n_features: 8
            }
            .checked_buffer_len(),
            Err(ArborError::InvalidConfig {
                field: "n_rows",
                ..
            })
        ));
        assert!(matches!(
            ShapOutputLayout {
                n_rows: 8,
                n_features: 0
            }
            .checked_buffer_len(),
            Err(ArborError::InvalidConfig {
                field: "n_features",
                ..
            })
        ));
        assert!(matches!(
            layout.checked_multi_output_buffer_len(0),
            Err(ArborError::InvalidConfig {
                field: "num_outputs",
                ..
            })
        ));
        assert!(matches!(
            ShapOutputLayout {
                n_rows: 1,
                n_features: usize::MAX
            }
            .checked_multi_output_buffer_len(1),
            Err(ArborError::InvalidConfig {
                field: "n_features",
                ..
            })
        ));
        assert!(matches!(
            ShapOutputLayout {
                n_rows: 1,
                n_features: 4
            }
            .checked_multi_output_buffer_len(usize::MAX / 2 + 1),
            Err(ArborError::InvalidConfig {
                field: "num_outputs",
                ..
            })
        ));
        assert!(matches!(
            ShapOutputLayout {
                n_rows: usize::MAX / 2 + 1,
                n_features: 2
            }
            .checked_multi_output_buffer_len(1),
            Err(ArborError::InvalidConfig {
                field: "n_rows",
                ..
            })
        ));
    }

    #[test]
    fn interaction_layout_validation_and_overflow() {
        let layout = ShapInteractionLayout {
            n_rows: 10,
            n_features: 4,
            num_outputs: 3,
        };
        assert_eq!(layout.checked_buffer_len().expect("valid"), 10 * 3 * 17);

        assert!(matches!(
            ShapInteractionLayout {
                n_rows: 0,
                n_features: 4,
                num_outputs: 1
            }
            .checked_buffer_len(),
            Err(ArborError::InvalidConfig {
                field: "n_rows",
                ..
            })
        ));
        assert!(matches!(
            ShapInteractionLayout {
                n_rows: 4,
                n_features: 0,
                num_outputs: 1
            }
            .checked_buffer_len(),
            Err(ArborError::InvalidConfig {
                field: "n_features",
                ..
            })
        ));
        assert!(matches!(
            ShapInteractionLayout {
                n_rows: 4,
                n_features: 4,
                num_outputs: 0
            }
            .checked_buffer_len(),
            Err(ArborError::InvalidConfig {
                field: "num_outputs",
                ..
            })
        ));
        assert!(matches!(
            ShapInteractionLayout {
                n_rows: 1,
                n_features: usize::MAX,
                num_outputs: 1
            }
            .checked_buffer_len(),
            Err(ArborError::InvalidConfig {
                field: "n_features",
                ..
            })
        ));
        assert!(matches!(
            ShapInteractionLayout {
                n_rows: usize::MAX / 2 + 1,
                n_features: 2,
                num_outputs: 1
            }
            .checked_buffer_len(),
            Err(ArborError::InvalidConfig {
                field: "n_rows",
                ..
            })
        ));
    }

    #[test]
    fn tree_shap_config_fluent_builders_and_validation() {
        let cfg = TreeShapConfig::new()
            .with_algorithm(TreeShapAlgorithm::PathDependent)
            .with_cover_source(CoverSource::SampleCount)
            .with_threads(4);
        assert_eq!(cfg.algorithm, TreeShapAlgorithm::PathDependent);
        assert_eq!(cfg.cover_source, CoverSource::SampleCount);
        assert_eq!(cfg.parallelism.num_threads, Some(4));
        assert!(cfg.validate().is_ok());

        let custom_par = ParallelismConfig {
            num_threads: Some(2),
            mode: ParallelMode::ForceRowWise,
        };
        let cfg2 = TreeShapConfig::default().with_parallelism(custom_par);
        assert_eq!(cfg2.parallelism, custom_par);
        assert!(cfg2.validate().is_ok());

        let zero_threads = TreeShapConfig::default().with_threads(0);
        assert!(matches!(
            zero_threads.validate(),
            Err(ArborError::InvalidConfig {
                field: "num_threads",
                ..
            })
        ));

        let too_many_threads = TreeShapConfig::default().with_threads(MAX_POOL_THREADS + 1);
        assert!(matches!(
            too_many_threads.validate(),
            Err(ArborError::InvalidConfig {
                field: "num_threads",
                ..
            })
        ));
    }
}
