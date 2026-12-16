//! Tree ensemble algorithms (CART, Random Forest, ExtraTrees, Isolation Forest) for ArborSum.
//!
//! `arborsum-forest` is a safe-Rust L1 crate sharing `arborsum-core` quantized
//! storage, partitioning, and inference primitives. Full tree ensemble trainers
//! are scheduled for Phase 2; Milestone M0 establishes the crate boundary and
//! validated [`ForestConfig`].

#![forbid(unsafe_code)]

use arborsum_core::{ArborError, DeterminismConfig, ParallelismConfig, Result};

/// Maximum supported tree depth for forest ensembles.
pub const MAX_FOREST_DEPTH: u32 = 64;

/// Validated configuration for tree ensemble training.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct ForestConfig {
    /// Number of trees in the ensemble (`>= 1`).
    pub n_trees: u32,
    /// Optional maximum depth per tree (`1..=64` when specified).
    pub max_depth: Option<u32>,
    /// Minimum number of samples required in each leaf (`>= 1`).
    pub min_samples_leaf: u32,
    /// Optional number of candidate features sampled per split (`>= 1` when specified).
    pub max_features: Option<usize>,
    /// Parallel thread-pool settings.
    pub parallelism: ParallelismConfig,
    /// Seed and determinism settings.
    pub determinism: DeterminismConfig,
}

impl Default for ForestConfig {
    fn default() -> Self {
        Self {
            n_trees: 100,
            max_depth: None,
            min_samples_leaf: 1,
            max_features: None,
            parallelism: ParallelismConfig::default(),
            determinism: DeterminismConfig::default(),
        }
    }
}

impl ForestConfig {
    /// Validates all forest configuration invariants without clamping.
    pub fn validate(&self) -> Result<()> {
        if self.n_trees == 0 {
            return Err(ArborError::InvalidConfig {
                field: "n_trees",
                reason: "must be >= 1, got 0".to_string(),
            });
        }
        if let Some(d) = self.max_depth
            && !(1..=MAX_FOREST_DEPTH).contains(&d)
        {
            return Err(ArborError::InvalidConfig {
                field: "max_depth",
                reason: format!("must be in 1..={MAX_FOREST_DEPTH}, got {d}"),
            });
        }
        if self.min_samples_leaf == 0 {
            return Err(ArborError::InvalidConfig {
                field: "min_samples_leaf",
                reason: "must be >= 1, got 0".to_string(),
            });
        }
        if let Some(0) = self.max_features {
            return Err(ArborError::InvalidConfig {
                field: "max_features",
                reason: "must be >= 1 when specified".to_string(),
            });
        }
        self.parallelism.validate()?;
        self.determinism.validate()?;
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn default_forest_config_is_valid() {
        assert!(ForestConfig::default().validate().is_ok());

        let custom = ForestConfig {
            n_trees: 50,
            max_depth: Some(12),
            min_samples_leaf: 5,
            max_features: Some(8),
            parallelism: ParallelismConfig {
                num_threads: Some(4),
                ..ParallelismConfig::default()
            },
            determinism: DeterminismConfig {
                seed: 7,
                deterministic: true,
                deterministic_row_block_size: 1024,
            },
        };
        assert!(custom.validate().is_ok());
    }

    #[test]
    fn forest_config_rejects_invalid_fields() {
        let zero_trees = ForestConfig {
            n_trees: 0,
            ..ForestConfig::default()
        };
        assert!(matches!(
            zero_trees.validate(),
            Err(ArborError::InvalidConfig {
                field: "n_trees",
                ..
            })
        ));

        for bad_depth in [0, MAX_FOREST_DEPTH + 1] {
            let cfg = ForestConfig {
                max_depth: Some(bad_depth),
                ..ForestConfig::default()
            };
            assert!(matches!(
                cfg.validate(),
                Err(ArborError::InvalidConfig {
                    field: "max_depth",
                    ..
                })
            ));
        }

        let zero_leaf = ForestConfig {
            min_samples_leaf: 0,
            ..ForestConfig::default()
        };
        assert!(matches!(
            zero_leaf.validate(),
            Err(ArborError::InvalidConfig {
                field: "min_samples_leaf",
                ..
            })
        ));

        let zero_feats = ForestConfig {
            max_features: Some(0),
            ..ForestConfig::default()
        };
        assert!(matches!(
            zero_feats.validate(),
            Err(ArborError::InvalidConfig {
                field: "max_features",
                ..
            })
        ));

        let bad_threads = ForestConfig {
            parallelism: ParallelismConfig {
                num_threads: Some(0),
                ..ParallelismConfig::default()
            },
            ..ForestConfig::default()
        };
        assert!(matches!(
            bad_threads.validate(),
            Err(ArborError::InvalidConfig {
                field: "num_threads",
                ..
            })
        ));
    }
}
