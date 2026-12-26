//! Zero-dependency `.arbor` v3 binary, strict RFC-8259 JSON v3, and LightGBM/XGBoost export codecs
//! for [`GbdtModel`] (preserving `0`-ULP backward-compatible decode of `v1` and `v2` payloads).
//!
//! All code in this module is 100% safe Rust (`#![forbid(unsafe_code)]`) with zero external
//! dependencies:
//!
//! - **`.arbor` v3 binary:** Reuses `arborsum_core::io::{encode_arbor_with_gbdt_section,
//!   decode_arbor_with_gbdt_section}` with Section 3 `"GBDT"` metadata (`GBDT_SECTION_VERSION = 3`,
//!   backward-compatible with `v1` and `v2` on decode) encoding the full [`BoostingConfig`]
//!   (including `TreeGrowthPolicy::Oblivious`, `MultiOutputStrategy`, and `v0.3` objectives),
//!   [`BinMappers`], feature importances, training/validation metric history, and early-stopping
//!   metadata (`0`-ULP bit-exact IEEE-754 round-trip, IEEE CRC-32 protected, anti-OOM
//!   bounds-checked). Files written by [`GbdtModel::to_arbor_bytes`] can also be loaded directly
//!   by [`arborsum_core::tree::TreeEnsemble::from_arbor_bytes`].
//! - **Strict RFC-8259 JSON (`version = 3`):** Reuses `arborsum_core::io::json`
//!   (`MAX_JSON_DEPTH = 64`, `0`-ULP shortest round-trip `f64`, lossless 16-hex `u64` seeds &
//!   cat bitsets, explicit `null` / `has_pos_inf_bound` encoding for `BinMapper` sentinels;
//!   `v1` and `v2` payloads remain backward-compatible on decode).
//! - **Cross-framework export:** Direct [`GbdtModel::to_lightgbm_text`] and
//!   [`GbdtModel::to_xgboost_json`] delegates to [`arborsum_core::tree::TreeEnsemble`]
//!   (lossless scalar `ObliviousTree` export; fail-closed on vector-leaf ensembles).

#![forbid(unsafe_code)]

use core::fmt::Write as _;
use std::path::Path;

use arborsum_core::binning::{BinMapper, BinMapperKind, BinMappers};
use arborsum_core::config::{
    BinningConfig, BoostingConfig, BoostingType, DartConfig, DeterminismConfig, GossConfig,
    GradHessPrecision, MultiOutputStrategy, ObjectiveSpec, ParallelMode, ParallelismConfig,
    RegularizationConfig, TreeGrowthConfig, TreeGrowthPolicy,
};
use arborsum_core::error::{ArborError, Result};
use arborsum_core::io::{
    BinaryReader, BinaryWriter, JsonNumber, JsonValue, decode_arbor_with_gbdt_section,
    encode_arbor_with_gbdt_section, parse_json, tree_ensemble_from_json_value, write_json_f64,
    write_json_str, write_tree_ensemble_json,
};

use crate::metrics::TrainingMetric;
use crate::model::GbdtModel;

/// Section 3 `"GBDT"` binary sub-format version (`3`; `v1` and `v2` payloads remain
/// backward-compatible on decode).
pub const GBDT_SECTION_VERSION: u16 = 3;

const GBDT_SECTION_VERSION_V1: u16 = 1;
const GBDT_SECTION_VERSION_V2: u16 = 2;

/// Format tag emitted in native [`GbdtModel`] RFC-8259 JSON root objects.
pub const GBDT_MODEL_JSON_FORMAT: &str = "arborsum.gbdt_model.v1";

/// Format version emitted in native [`GbdtModel`] RFC-8259 JSON root objects (`3`; `v1` and `v2`
/// JSON payloads remain backward-compatible on decode).
pub const GBDT_MODEL_JSON_VERSION: u32 = 3;

const GBDT_MODEL_JSON_VERSION_V1: u32 = 1;
const GBDT_MODEL_JSON_VERSION_V2: u32 = 2;

const BIN_CTX_DECODE: &str = "GbdtModel::from_arbor_bytes";
const JSON_CTX_ENCODE: &str = "GbdtModel::to_json_string";
const JSON_CTX_DECODE: &str = "GbdtModel::from_json_str";

const MAPPER_FLAG_HAS_MISSING: u8 = 0x01;
const MAPPER_FLAG_IS_TRIVIAL: u8 = 0x02;
const MAPPER_FLAGS_KNOWN_MASK: u8 = MAPPER_FLAG_HAS_MISSING | MAPPER_FLAG_IS_TRIVIAL;

/// Minimum serialized byte size of a single `TrainingMetric` binary record (`u32 + u8 + f64`).
const SERIALIZED_METRIC_BYTES: usize = 4 + 1 + 8;

/// Minimum serialized byte size of one `BinMapper` binary record
/// (`kind: u8 + num_bins: u16 + default: u16 + mfb: u16 + flags: u8 + sparse_rate: f64 + 8`).
const MIN_MAPPER_RECORD_BYTES: usize = 1 + 2 + 2 + 2 + 1 + 8 + 8;

// ============================================================================
// Canonical Metric Tag Mapping (Zero-Leak `&'static str`)
// ============================================================================

#[inline]
fn metric_name_to_tag(name: &str) -> u8 {
    match name {
        "l2_mse" => 0,
        "l1" => 1,
        "huber" => 2,
        "quantile" => 3,
        "poisson" => 4,
        "tweedie" => 5,
        "binary_logloss" => 6,
        "multi_logloss" => 7,
        "ndcg" => 8,
        "rmse" => 9,
        "poisson_deviance" => 10,
        "tweedie_deviance" => 11,
        "auc" => 12,
        "l2" => 13,
        "multiclass_softmax" => 14,
        "lambdarank" => 15,
        "mape" => 16,
        "multiclass_ova" => 17,
        "multi_error" => 18,
        "xendcg" => 19,
        "gamma" => 20,
        "gamma_deviance" => 21,
        "multi_rmse" => 22,
        "multi_quantile" => 23,
        "multi_pinball" => 24,
        "normal_nll" => 25,
        _ => 255,
    }
}

#[inline]
fn metric_tag_to_name(tag: u8, context: &'static str) -> Result<&'static str> {
    match tag {
        0 => Ok("l2_mse"),
        1 => Ok("l1"),
        2 => Ok("huber"),
        3 => Ok("quantile"),
        4 => Ok("poisson"),
        5 => Ok("tweedie"),
        6 => Ok("binary_logloss"),
        7 => Ok("multi_logloss"),
        8 => Ok("ndcg"),
        9 => Ok("rmse"),
        10 => Ok("poisson_deviance"),
        11 => Ok("tweedie_deviance"),
        12 => Ok("auc"),
        13 => Ok("l2"),
        14 => Ok("multiclass_softmax"),
        15 => Ok("lambdarank"),
        16 => Ok("mape"),
        17 => Ok("multiclass_ova"),
        18 => Ok("multi_error"),
        19 => Ok("xendcg"),
        20 => Ok("gamma"),
        21 => Ok("gamma_deviance"),
        22 => Ok("multi_rmse"),
        23 => Ok("multi_quantile"),
        24 => Ok("multi_pinball"),
        25 => Ok("normal_nll"),
        255 => Ok("custom"),
        other => Err(ArborError::InvalidData {
            context,
            reason: format!("unknown metric_tag {other} in GBDT metadata"),
        }),
    }
}

#[inline]
fn canonical_metric_name(name: &str) -> &'static str {
    match name {
        "l2_mse" => "l2_mse",
        "l1" => "l1",
        "huber" => "huber",
        "quantile" => "quantile",
        "poisson" => "poisson",
        "tweedie" => "tweedie",
        "binary_logloss" => "binary_logloss",
        "multi_logloss" => "multi_logloss",
        "ndcg" => "ndcg",
        "rmse" => "rmse",
        "poisson_deviance" => "poisson_deviance",
        "tweedie_deviance" => "tweedie_deviance",
        "auc" => "auc",
        "l2" => "l2",
        "multiclass_softmax" => "multiclass_softmax",
        "lambdarank" => "lambdarank",
        "mape" => "mape",
        "multiclass_ova" => "multiclass_ova",
        "multi_error" => "multi_error",
        "xendcg" => "xendcg",
        "gamma" => "gamma",
        "gamma_deviance" => "gamma_deviance",
        "multi_rmse" => "multi_rmse",
        "multi_quantile" => "multi_quantile",
        "multi_pinball" => "multi_pinball",
        "normal_nll" => "normal_nll",
        _ => "custom",
    }
}

#[inline]
fn metric_name_from_json_str(name: &str) -> Result<&'static str> {
    match name {
        "l2_mse" => Ok("l2_mse"),
        "l1" => Ok("l1"),
        "huber" => Ok("huber"),
        "quantile" => Ok("quantile"),
        "poisson" => Ok("poisson"),
        "tweedie" => Ok("tweedie"),
        "binary_logloss" => Ok("binary_logloss"),
        "multi_logloss" => Ok("multi_logloss"),
        "ndcg" => Ok("ndcg"),
        "rmse" => Ok("rmse"),
        "poisson_deviance" => Ok("poisson_deviance"),
        "tweedie_deviance" => Ok("tweedie_deviance"),
        "auc" => Ok("auc"),
        "l2" => Ok("l2"),
        "multiclass_softmax" => Ok("multiclass_softmax"),
        "lambdarank" => Ok("lambdarank"),
        "mape" => Ok("mape"),
        "multiclass_ova" => Ok("multiclass_ova"),
        "multi_error" => Ok("multi_error"),
        "xendcg" => Ok("xendcg"),
        "gamma" => Ok("gamma"),
        "gamma_deviance" => Ok("gamma_deviance"),
        "multi_rmse" => Ok("multi_rmse"),
        "multi_quantile" => Ok("multi_quantile"),
        "multi_pinball" => Ok("multi_pinball"),
        "normal_nll" => Ok("normal_nll"),
        "custom" => Ok("custom"),
        other => Err(ArborError::InvalidData {
            context: JSON_CTX_DECODE,
            reason: format!("unknown metric_name '{other}' in GbdtModel JSON"),
        }),
    }
}

// ============================================================================
// Binary Section 3 ("GBDT") Codec
// ============================================================================

#[inline]
fn read_bool(r: &mut BinaryReader<'_>, field: &str) -> Result<bool> {
    match r.read_u8()? {
        0 => Ok(false),
        1 => Ok(true),
        other => Err(ArborError::InvalidData {
            context: BIN_CTX_DECODE,
            reason: format!("invalid boolean byte 0x{other:02x} for '{field}'"),
        }),
    }
}

#[inline]
fn read_usize_from_u64(r: &mut BinaryReader<'_>, field: &str) -> Result<usize> {
    let raw = r.read_u64()?;
    usize::try_from(raw).map_err(|_| ArborError::InvalidData {
        context: BIN_CTX_DECODE,
        reason: format!("field '{field}' value {raw} overflows usize"),
    })
}

#[inline]
fn read_usize_from_u32(r: &mut BinaryReader<'_>, field: &str) -> Result<usize> {
    let raw = r.read_u32()?;
    usize::try_from(raw).map_err(|_| ArborError::InvalidData {
        context: BIN_CTX_DECODE,
        reason: format!("field '{field}' value {raw} overflows usize"),
    })
}

#[inline]
fn require_checked_mul(
    r: &BinaryReader<'_>,
    count: usize,
    elem_bytes: usize,
    field: &str,
) -> Result<()> {
    let need = count
        .checked_mul(elem_bytes)
        .ok_or_else(|| ArborError::InvalidData {
            context: BIN_CTX_DECODE,
            reason: format!("field '{field}' byte length overflows usize (count={count})"),
        })?;
    r.require_remaining(need)
}

fn write_boosting_config_binary(w: &mut BinaryWriter, cfg: &BoostingConfig) {
    // 1. ObjectiveSpec
    match &cfg.objective {
        ObjectiveSpec::L2 => w.write_u8(0),
        ObjectiveSpec::L1 => w.write_u8(1),
        ObjectiveSpec::Huber { delta } => {
            w.write_u8(2);
            w.write_f64(*delta);
        }
        ObjectiveSpec::Quantile { alpha } => {
            w.write_u8(3);
            w.write_f64(*alpha);
        }
        ObjectiveSpec::Poisson { max_delta_step } => {
            w.write_u8(4);
            w.write_f64(*max_delta_step);
        }
        ObjectiveSpec::Tweedie { variance_power } => {
            w.write_u8(5);
            w.write_f64(*variance_power);
        }
        ObjectiveSpec::BinaryLogLoss => w.write_u8(6),
        ObjectiveSpec::MulticlassSoftmax { num_classes } => {
            w.write_u8(7);
            w.write_u32(*num_classes);
        }
        ObjectiveSpec::LambdaRank { ndcg_truncation } => {
            w.write_u8(8);
            w.write_u32(*ndcg_truncation);
        }
        ObjectiveSpec::Mape => w.write_u8(9),
        ObjectiveSpec::MulticlassOva { num_classes } => {
            w.write_u8(10);
            w.write_u32(*num_classes);
        }
        ObjectiveSpec::XeNdcg { ndcg_truncation } => {
            w.write_u8(11);
            match *ndcg_truncation {
                None => w.write_u8(0),
                Some(k) => {
                    w.write_u8(1);
                    w.write_u32(k);
                }
            }
        }
        ObjectiveSpec::Gamma => w.write_u8(12),
        ObjectiveSpec::MultiRMSE { num_targets } => {
            w.write_u8(13);
            w.write_u64(*num_targets as u64);
        }
        ObjectiveSpec::MultiQuantile { alphas } => {
            w.write_u8(14);
            w.write_u32(alphas.len() as u32);
            for &a in alphas {
                w.write_f64(a);
            }
        }
        ObjectiveSpec::NormalNLL => w.write_u8(15),
    }

    // 2. Scalar boosting hyperparameters
    w.write_u32(cfg.n_estimators);
    w.write_f64(cfg.learning_rate);
    w.write_f64(cfg.subsample);
    w.write_f64(cfg.colsample_bytree);
    w.write_f64(cfg.colsample_bynode);

    // 3. BinningConfig
    w.write_u16(cfg.binning.max_bin);
    w.write_u32(cfg.binning.min_data_in_bin);
    w.write_u64(cfg.binning.subsample_for_bin as u64);
    w.write_u8(u8::from(cfg.binning.enable_efb));
    w.write_f64(cfg.binning.max_efb_conflict_rate);
    w.write_f64(cfg.binning.sparse_threshold);

    // 4. TreeGrowthConfig
    match cfg.growth.policy {
        TreeGrowthPolicy::LeafWise {
            num_leaves,
            max_depth,
        } => {
            w.write_u8(0);
            w.write_u32(num_leaves);
            match max_depth {
                None => w.write_u8(0),
                Some(d) => {
                    w.write_u8(1);
                    w.write_u32(d);
                }
            }
        }
        TreeGrowthPolicy::DepthWise {
            max_depth,
            max_leaves,
        } => {
            w.write_u8(1);
            w.write_u32(max_depth);
            match max_leaves {
                None => w.write_u8(0),
                Some(l) => {
                    w.write_u8(1);
                    w.write_u32(l);
                }
            }
        }
        TreeGrowthPolicy::Oblivious { depth } => {
            w.write_u8(2);
            w.write_u32(depth as u32);
        }
    }
    w.write_u32(cfg.growth.min_child_samples);
    w.write_f64(cfg.growth.min_child_weight);
    w.write_f64(cfg.growth.min_split_gain);

    // 5. RegularizationConfig
    w.write_f64(cfg.regularization.reg_alpha);
    w.write_f64(cfg.regularization.reg_lambda);
    match cfg.regularization.max_delta_step {
        None => w.write_u8(0),
        Some(step) => {
            w.write_u8(1);
            w.write_f64(step);
        }
    }
    w.write_f64(cfg.regularization.path_smooth);
    w.write_f64(cfg.regularization.cat_l2);
    w.write_f64(cfg.regularization.cat_smooth);
    w.write_u32(cfg.regularization.max_cat_to_onehot);
    w.write_u32(cfg.regularization.min_data_per_group);
    w.write_u32(cfg.regularization.max_cat_threshold);

    // 6. ParallelismConfig
    match cfg.parallelism.num_threads {
        None => w.write_u8(0),
        Some(t) => {
            w.write_u8(1);
            w.write_u64(t as u64);
        }
    }
    let mode_tag = match cfg.parallelism.mode {
        ParallelMode::Auto => 0u8,
        ParallelMode::ForceColWise => 1u8,
        ParallelMode::ForceRowWise => 2u8,
    };
    w.write_u8(mode_tag);

    // 7. DeterminismConfig
    w.write_u64(cfg.determinism.seed);
    w.write_u8(u8::from(cfg.determinism.deterministic));
    w.write_u64(cfg.determinism.deterministic_row_block_size as u64);

    // 8. Optional GOSS
    match cfg.goss {
        None => w.write_u8(0),
        Some(g) => {
            w.write_u8(1);
            w.write_f64(g.top_rate);
            w.write_f64(g.other_rate);
        }
    }

    // 9. Optional monotone_constraints
    match &cfg.monotone_constraints {
        None => w.write_u8(0),
        Some(mc) => {
            w.write_u8(1);
            w.write_u32(mc.len() as u32);
            for &c in mc {
                w.write_u8(c as u8);
            }
        }
    }

    // 10. Optional interaction_constraints
    match &cfg.interaction_constraints {
        None => w.write_u8(0),
        Some(ic) => {
            w.write_u8(1);
            w.write_u32(ic.len() as u32);
            for group in ic {
                w.write_u32(group.len() as u32);
                for &feat in group {
                    w.write_u32(feat as u32);
                }
            }
        }
    }

    // 11. Optional early_stopping_rounds
    match cfg.early_stopping_rounds {
        None => w.write_u8(0),
        Some(rounds) => {
            w.write_u8(1);
            w.write_u32(rounds);
        }
    }

    // 12. BoostingType (v2)
    match cfg.boosting {
        BoostingType::Gbdt => w.write_u8(0),
        BoostingType::Rf => w.write_u8(1),
        BoostingType::Dart(d) => {
            w.write_u8(2);
            w.write_f64(d.drop_rate);
            match d.max_drop {
                None => w.write_u8(0),
                Some(k) => {
                    w.write_u8(1);
                    w.write_u32(k);
                }
            }
            w.write_f64(d.skip_drop);
            w.write_u8(u8::from(d.uniform_drop));
            w.write_u8(u8::from(d.xgboost_dart_mode));
            match d.drop_seed {
                None => w.write_u8(0),
                Some(s) => {
                    w.write_u8(1);
                    w.write_u64(s);
                }
            }
        }
    }

    // 13. GradHessPrecision (v2)
    match cfg.grad_hess_precision {
        GradHessPrecision::F32 => w.write_u8(0),
        GradHessPrecision::F64 => w.write_u8(1),
    }

    // 14. MultiOutputStrategy (v3)
    match cfg.multi_output_strategy {
        MultiOutputStrategy::SeparateTrees => w.write_u8(0),
        MultiOutputStrategy::VectorLeaf => w.write_u8(1),
    }
}

fn read_boosting_config_binary(
    r: &mut BinaryReader<'_>,
    sec_version: u16,
) -> Result<BoostingConfig> {
    let objective = match r.read_u8()? {
        0 => ObjectiveSpec::L2,
        1 => ObjectiveSpec::L1,
        2 => ObjectiveSpec::Huber {
            delta: r.read_f64()?,
        },
        3 => ObjectiveSpec::Quantile {
            alpha: r.read_f64()?,
        },
        4 => ObjectiveSpec::Poisson {
            max_delta_step: r.read_f64()?,
        },
        5 => ObjectiveSpec::Tweedie {
            variance_power: r.read_f64()?,
        },
        6 => ObjectiveSpec::BinaryLogLoss,
        7 => ObjectiveSpec::MulticlassSoftmax {
            num_classes: r.read_u32()?,
        },
        8 => ObjectiveSpec::LambdaRank {
            ndcg_truncation: r.read_u32()?,
        },
        9 if sec_version >= GBDT_SECTION_VERSION_V2 => ObjectiveSpec::Mape,
        10 if sec_version >= GBDT_SECTION_VERSION_V2 => ObjectiveSpec::MulticlassOva {
            num_classes: r.read_u32()?,
        },
        11 if sec_version >= GBDT_SECTION_VERSION_V2 => {
            let ndcg_truncation = if read_bool(r, "objective.xendcg.has_ndcg_truncation")? {
                Some(r.read_u32()?)
            } else {
                None
            };
            ObjectiveSpec::XeNdcg { ndcg_truncation }
        }
        12 if sec_version >= GBDT_SECTION_VERSION => ObjectiveSpec::Gamma,
        13 if sec_version >= GBDT_SECTION_VERSION => ObjectiveSpec::MultiRMSE {
            num_targets: read_usize_from_u64(r, "objective.multi_rmse.num_targets")?,
        },
        14 if sec_version >= GBDT_SECTION_VERSION => {
            let len = read_usize_from_u32(r, "objective.multi_quantile.alphas.len")?;
            require_checked_mul(r, len, 8, "objective.multi_quantile.alphas")?;
            let mut alphas = Vec::with_capacity(len);
            for _ in 0..len {
                alphas.push(r.read_f64()?);
            }
            ObjectiveSpec::MultiQuantile { alphas }
        }
        15 if sec_version >= GBDT_SECTION_VERSION => ObjectiveSpec::NormalNLL,
        other => {
            return Err(ArborError::InvalidData {
                context: BIN_CTX_DECODE,
                reason: format!("unknown objective tag {other}"),
            });
        }
    };

    let n_estimators = r.read_u32()?;
    let learning_rate = r.read_f64()?;
    let subsample = r.read_f64()?;
    let colsample_bytree = r.read_f64()?;
    let colsample_bynode = r.read_f64()?;

    let binning = BinningConfig {
        max_bin: r.read_u16()?,
        min_data_in_bin: r.read_u32()?,
        subsample_for_bin: read_usize_from_u64(r, "binning.subsample_for_bin")?,
        enable_efb: read_bool(r, "binning.enable_efb")?,
        max_efb_conflict_rate: r.read_f64()?,
        sparse_threshold: r.read_f64()?,
    };

    let policy = match r.read_u8()? {
        0 => {
            let num_leaves = r.read_u32()?;
            let max_depth = if read_bool(r, "growth.leaf_wise.has_max_depth")? {
                Some(r.read_u32()?)
            } else {
                None
            };
            TreeGrowthPolicy::LeafWise {
                num_leaves,
                max_depth,
            }
        }
        1 => {
            let max_depth = r.read_u32()?;
            let max_leaves = if read_bool(r, "growth.depth_wise.has_max_leaves")? {
                Some(r.read_u32()?)
            } else {
                None
            };
            TreeGrowthPolicy::DepthWise {
                max_depth,
                max_leaves,
            }
        }
        2 if sec_version >= GBDT_SECTION_VERSION => TreeGrowthPolicy::Oblivious {
            depth: read_usize_from_u32(r, "growth.oblivious.depth")?,
        },
        other => {
            return Err(ArborError::InvalidData {
                context: BIN_CTX_DECODE,
                reason: format!("unknown TreeGrowthPolicy tag {other}"),
            });
        }
    };

    let growth = TreeGrowthConfig {
        policy,
        min_child_samples: r.read_u32()?,
        min_child_weight: r.read_f64()?,
        min_split_gain: r.read_f64()?,
    };

    let reg_alpha = r.read_f64()?;
    let reg_lambda = r.read_f64()?;
    let max_delta_step = if read_bool(r, "regularization.has_max_delta_step")? {
        Some(r.read_f64()?)
    } else {
        None
    };
    let regularization = RegularizationConfig {
        reg_alpha,
        reg_lambda,
        max_delta_step,
        path_smooth: r.read_f64()?,
        cat_l2: r.read_f64()?,
        cat_smooth: r.read_f64()?,
        max_cat_to_onehot: r.read_u32()?,
        min_data_per_group: r.read_u32()?,
        max_cat_threshold: r.read_u32()?,
    };

    let num_threads = if read_bool(r, "parallelism.has_num_threads")? {
        Some(read_usize_from_u64(r, "parallelism.num_threads")?)
    } else {
        None
    };
    let mode = match r.read_u8()? {
        0 => ParallelMode::Auto,
        1 => ParallelMode::ForceColWise,
        2 => ParallelMode::ForceRowWise,
        other => {
            return Err(ArborError::InvalidData {
                context: BIN_CTX_DECODE,
                reason: format!("unknown ParallelMode tag {other}"),
            });
        }
    };
    let parallelism = ParallelismConfig { num_threads, mode };

    let determinism = DeterminismConfig {
        seed: r.read_u64()?,
        deterministic: read_bool(r, "determinism.deterministic")?,
        deterministic_row_block_size: read_usize_from_u64(
            r,
            "determinism.deterministic_row_block_size",
        )?,
    };

    let goss = if read_bool(r, "has_goss")? {
        Some(GossConfig {
            top_rate: r.read_f64()?,
            other_rate: r.read_f64()?,
        })
    } else {
        None
    };

    let monotone_constraints = if read_bool(r, "has_monotone_constraints")? {
        let len = read_usize_from_u32(r, "monotone_constraints.len")?;
        r.require_remaining(len)?;
        let raw = r.read_bytes(len)?;
        let mut mc = Vec::with_capacity(len);
        for &b in raw {
            mc.push(b as i8);
        }
        Some(mc)
    } else {
        None
    };

    let interaction_constraints = if read_bool(r, "has_interaction_constraints")? {
        let n_groups = read_usize_from_u32(r, "interaction_constraints.len")?;
        require_checked_mul(r, n_groups, 4, "interaction_constraints")?;
        let mut groups = Vec::with_capacity(n_groups);
        for _ in 0..n_groups {
            let g_len = read_usize_from_u32(r, "interaction_constraints.group.len")?;
            require_checked_mul(r, g_len, 4, "interaction_constraints.group")?;
            let mut g = Vec::with_capacity(g_len);
            for _ in 0..g_len {
                g.push(read_usize_from_u32(r, "interaction_constraints.feature")?);
            }
            groups.push(g);
        }
        Some(groups)
    } else {
        None
    };

    let early_stopping_rounds = if read_bool(r, "has_early_stopping_rounds")? {
        Some(r.read_u32()?)
    } else {
        None
    };

    let (boosting, grad_hess_precision) = if sec_version >= GBDT_SECTION_VERSION_V2 {
        let boosting = match r.read_u8()? {
            0 => BoostingType::Gbdt,
            1 => BoostingType::Rf,
            2 => {
                let drop_rate = r.read_f64()?;
                let max_drop = if read_bool(r, "boosting.dart.has_max_drop")? {
                    Some(r.read_u32()?)
                } else {
                    None
                };
                let skip_drop = r.read_f64()?;
                let uniform_drop = read_bool(r, "boosting.dart.uniform_drop")?;
                let xgboost_dart_mode = read_bool(r, "boosting.dart.xgboost_dart_mode")?;
                let drop_seed = if read_bool(r, "boosting.dart.has_drop_seed")? {
                    Some(r.read_u64()?)
                } else {
                    None
                };
                BoostingType::Dart(DartConfig {
                    drop_rate,
                    max_drop,
                    skip_drop,
                    uniform_drop,
                    xgboost_dart_mode,
                    drop_seed,
                })
            }
            other => {
                return Err(ArborError::InvalidData {
                    context: BIN_CTX_DECODE,
                    reason: format!("unknown BoostingType tag {other}"),
                });
            }
        };
        let grad_hess_precision = match r.read_u8()? {
            0 => GradHessPrecision::F32,
            1 => GradHessPrecision::F64,
            other => {
                return Err(ArborError::InvalidData {
                    context: BIN_CTX_DECODE,
                    reason: format!("unknown GradHessPrecision tag {other}"),
                });
            }
        };
        (boosting, grad_hess_precision)
    } else {
        (BoostingType::Gbdt, GradHessPrecision::F32)
    };

    let multi_output_strategy = if sec_version >= GBDT_SECTION_VERSION {
        match r.read_u8()? {
            0 => MultiOutputStrategy::SeparateTrees,
            1 => MultiOutputStrategy::VectorLeaf,
            other => {
                return Err(ArborError::InvalidData {
                    context: BIN_CTX_DECODE,
                    reason: format!("unknown MultiOutputStrategy tag {other}"),
                });
            }
        }
    } else {
        MultiOutputStrategy::SeparateTrees
    };

    let cfg = BoostingConfig {
        objective,
        n_estimators,
        learning_rate,
        subsample,
        colsample_bytree,
        colsample_bynode,
        binning,
        growth,
        regularization,
        parallelism,
        determinism,
        goss,
        monotone_constraints,
        interaction_constraints,
        early_stopping_rounds,
        boosting,
        grad_hess_precision,
        multi_output_strategy,
    };
    cfg.validate()?;
    Ok(cfg)
}

fn write_bin_mappers_binary(w: &mut BinaryWriter, mappers: &BinMappers) {
    w.write_u32(mappers.len() as u32);
    for mapper in mappers.iter() {
        let flags = if mapper.has_missing() {
            MAPPER_FLAG_HAS_MISSING
        } else {
            0
        } | if mapper.is_trivial() {
            MAPPER_FLAG_IS_TRIVIAL
        } else {
            0
        };
        match mapper.kind() {
            BinMapperKind::Numerical(num) => {
                w.write_u8(0);
                w.write_u16(mapper.num_bins());
                w.write_u16(mapper.default_bin());
                w.write_u16(mapper.most_freq_bin());
                w.write_u8(flags);
                w.write_f64(mapper.sparse_rate());
                let ubs = num.upper_bounds();
                w.write_u32(ubs.len() as u32);
                for &ub in ubs {
                    w.write_f64(ub);
                }
                w.write_f64(num.min_value());
                w.write_f64(num.max_value());
            }
            BinMapperKind::Categorical(cat) => {
                w.write_u8(1);
                w.write_u16(mapper.num_bins());
                w.write_u16(mapper.default_bin());
                w.write_u16(mapper.most_freq_bin());
                w.write_u8(flags);
                w.write_f64(mapper.sparse_rate());
                w.write_u32(cat.cardinality());
                let btc = cat.bin_to_category();
                w.write_u32(btc.len() as u32);
                for &c in btc {
                    w.write_u32(c);
                }
            }
        }
    }
}

fn read_bin_mappers_binary(
    r: &mut BinaryReader<'_>,
    expected_n_features: usize,
) -> Result<BinMappers> {
    let n_mappers = read_usize_from_u32(r, "mappers.len")?;
    if n_mappers != expected_n_features {
        return Err(ArborError::ShapeMismatch {
            context: "GbdtModel::mappers",
            expected: expected_n_features,
            actual: n_mappers,
        });
    }
    require_checked_mul(r, n_mappers, MIN_MAPPER_RECORD_BYTES, "mappers")?;
    let mut mappers = Vec::with_capacity(n_mappers);
    for idx in 0..n_mappers {
        let kind_tag = r.read_u8()?;
        let num_bins = r.read_u16()?;
        let default_bin = r.read_u16()?;
        let most_freq_bin = r.read_u16()?;
        let flags = r.read_u8()?;
        if (flags & !MAPPER_FLAGS_KNOWN_MASK) != 0 {
            return Err(ArborError::InvalidData {
                context: BIN_CTX_DECODE,
                reason: format!("mapper[{idx}] has unknown flags 0x{flags:02x}"),
            });
        }
        let has_missing = (flags & MAPPER_FLAG_HAS_MISSING) != 0;
        let is_trivial = (flags & MAPPER_FLAG_IS_TRIVIAL) != 0;
        let sparse_rate = r.read_f64()?;

        let mapper = match kind_tag {
            0 => {
                let ub_len = read_usize_from_u32(r, "mapper.upper_bounds.len")?;
                require_checked_mul(r, ub_len, 8, "mapper.upper_bounds")?;
                let mut upper_bounds = Vec::with_capacity(ub_len);
                for _ in 0..ub_len {
                    upper_bounds.push(r.read_f64()?);
                }
                let min_value = r.read_f64()?;
                let max_value = r.read_f64()?;
                BinMapper::try_from_numerical_parts(
                    num_bins,
                    default_bin,
                    most_freq_bin,
                    has_missing,
                    is_trivial,
                    sparse_rate,
                    upper_bounds,
                    min_value,
                    max_value,
                )?
            }
            1 => {
                let cardinality = r.read_u32()?;
                let btc_len = read_usize_from_u32(r, "mapper.bin_to_category.len")?;
                require_checked_mul(r, btc_len, 4, "mapper.bin_to_category")?;
                let mut bin_to_category = Vec::with_capacity(btc_len);
                for _ in 0..btc_len {
                    bin_to_category.push(r.read_u32()?);
                }
                BinMapper::try_from_categorical_parts(
                    cardinality,
                    num_bins,
                    default_bin,
                    most_freq_bin,
                    has_missing,
                    is_trivial,
                    sparse_rate,
                    bin_to_category,
                )?
            }
            other => {
                return Err(ArborError::InvalidData {
                    context: BIN_CTX_DECODE,
                    reason: format!("mapper[{idx}] has unknown kind tag {other}"),
                });
            }
        };
        mappers.push(mapper);
    }
    BinMappers::try_new(mappers)
}

fn write_metrics_binary(w: &mut BinaryWriter, metrics: &[TrainingMetric]) {
    w.write_u32(metrics.len() as u32);
    for m in metrics {
        w.write_u32(m.iteration as u32);
        w.write_u8(metric_name_to_tag(m.metric_name));
        w.write_f64(m.loss);
    }
}

fn read_metrics_binary(r: &mut BinaryReader<'_>, field: &str) -> Result<Vec<TrainingMetric>> {
    let len = read_usize_from_u32(r, field)?;
    require_checked_mul(r, len, SERIALIZED_METRIC_BYTES, field)?;
    let mut out = Vec::with_capacity(len);
    for _ in 0..len {
        let iteration = read_usize_from_u32(r, field)?;
        let tag = r.read_u8()?;
        let metric_name = metric_tag_to_name(tag, BIN_CTX_DECODE)?;
        let loss = r.read_f64()?;
        out.push(TrainingMetric {
            iteration,
            metric_name,
            loss,
        });
    }
    Ok(out)
}

fn encode_gbdt_section_body(model: &GbdtModel) -> Vec<u8> {
    let mut w = BinaryWriter::new();
    w.write_u16(GBDT_SECTION_VERSION);
    write_boosting_config_binary(&mut w, model.config());
    write_bin_mappers_binary(&mut w, model.mappers());

    for &split_cnt in model.feature_importance_split() {
        w.write_u64(split_cnt);
    }
    for &gain_sum in model.feature_importance_gain() {
        w.write_f64(gain_sum);
    }

    write_metrics_binary(&mut w, model.training_metrics());
    write_metrics_binary(&mut w, model.eval_metrics());

    match model.best_iteration() {
        None => w.write_u8(0),
        Some(iter) => {
            w.write_u8(1);
            w.write_u32(iter as u32);
        }
    }
    match model.best_score() {
        None => w.write_u8(0),
        Some(score) => {
            w.write_u8(1);
            w.write_f64(score);
        }
    }
    w.into_vec()
}

// ============================================================================
// Native RFC-8259 JSON Codec ("arborsum.gbdt_model.v1")
// ============================================================================

#[inline]
fn write_json_u64_exact(out: &mut String, val: u64) {
    if val <= i64::MAX as u64 {
        let _ = write!(out, "{val}");
    } else {
        let _ = write!(out, "\"{val:016x}\"");
    }
}

fn parse_json_u64_exact(val: &JsonValue, field: &str) -> Result<u64> {
    if let Some(n) = val.as_u64() {
        return Ok(n);
    }
    if let Some(s) = val.as_str()
        && s.len() == 16
        && s.bytes().all(|b| b.is_ascii_hexdigit())
    {
        return u64::from_str_radix(s, 16).map_err(|_| ArborError::InvalidData {
            context: JSON_CTX_DECODE,
            reason: format!("invalid 16-char hex u64 '{s}' for field '{field}'"),
        });
    }
    Err(ArborError::InvalidData {
        context: JSON_CTX_DECODE,
        reason: format!("field '{field}' must be a non-negative integer or 16-char hex u64"),
    })
}

fn req_field<'a>(obj: &'a JsonValue, key: &str) -> Result<&'a JsonValue> {
    obj.get(key).ok_or_else(|| ArborError::InvalidData {
        context: JSON_CTX_DECODE,
        reason: format!("missing required field '{key}'"),
    })
}

fn req_obj<'a>(obj: &'a JsonValue, key: &str) -> Result<&'a JsonValue> {
    let v = req_field(obj, key)?;
    if v.as_object().is_none() {
        return Err(ArborError::InvalidData {
            context: JSON_CTX_DECODE,
            reason: format!("field '{key}' must be a JSON object"),
        });
    }
    Ok(v)
}

fn req_arr<'a>(obj: &'a JsonValue, key: &str) -> Result<&'a [JsonValue]> {
    req_field(obj, key)?
        .as_array()
        .ok_or_else(|| ArborError::InvalidData {
            context: JSON_CTX_DECODE,
            reason: format!("field '{key}' must be a JSON array"),
        })
}

fn req_str<'a>(obj: &'a JsonValue, key: &str) -> Result<&'a str> {
    req_field(obj, key)?
        .as_str()
        .ok_or_else(|| ArborError::InvalidData {
            context: JSON_CTX_DECODE,
            reason: format!("field '{key}' must be a JSON string"),
        })
}

fn req_bool(obj: &JsonValue, key: &str) -> Result<bool> {
    req_field(obj, key)?
        .as_bool()
        .ok_or_else(|| ArborError::InvalidData {
            context: JSON_CTX_DECODE,
            reason: format!("field '{key}' must be a JSON boolean"),
        })
}

fn req_f64(obj: &JsonValue, key: &str) -> Result<f64> {
    req_field(obj, key)?
        .as_f64()
        .ok_or_else(|| ArborError::InvalidData {
            context: JSON_CTX_DECODE,
            reason: format!("field '{key}' must be a finite JSON number"),
        })
}

fn req_u16(obj: &JsonValue, key: &str) -> Result<u16> {
    req_field(obj, key)?
        .as_number()
        .and_then(JsonNumber::as_u16)
        .ok_or_else(|| ArborError::InvalidData {
            context: JSON_CTX_DECODE,
            reason: format!("field '{key}' must be a valid u16 integer"),
        })
}

fn req_u32(obj: &JsonValue, key: &str) -> Result<u32> {
    req_field(obj, key)?
        .as_number()
        .and_then(JsonNumber::as_u32)
        .ok_or_else(|| ArborError::InvalidData {
            context: JSON_CTX_DECODE,
            reason: format!("field '{key}' must be a valid u32 integer"),
        })
}

fn req_usize_exact(obj: &JsonValue, key: &str) -> Result<usize> {
    let raw = parse_json_u64_exact(req_field(obj, key)?, key)?;
    usize::try_from(raw).map_err(|_| ArborError::InvalidData {
        context: JSON_CTX_DECODE,
        reason: format!("field '{key}' value {raw} overflows usize"),
    })
}

fn req_opt_u32(obj: &JsonValue, key: &str) -> Result<Option<u32>> {
    let v = req_field(obj, key)?;
    if v.is_null() {
        return Ok(None);
    }
    v.as_number()
        .and_then(JsonNumber::as_u32)
        .map(Some)
        .ok_or_else(|| ArborError::InvalidData {
            context: JSON_CTX_DECODE,
            reason: format!("field '{key}' must be null or a valid u32 integer"),
        })
}

fn req_opt_usize(obj: &JsonValue, key: &str) -> Result<Option<usize>> {
    let v = req_field(obj, key)?;
    if v.is_null() {
        return Ok(None);
    }
    let raw = parse_json_u64_exact(v, key)?;
    usize::try_from(raw)
        .map(Some)
        .map_err(|_| ArborError::InvalidData {
            context: JSON_CTX_DECODE,
            reason: format!("field '{key}' value {raw} overflows usize"),
        })
}

fn req_opt_f64(obj: &JsonValue, key: &str) -> Result<Option<f64>> {
    let v = req_field(obj, key)?;
    if v.is_null() {
        return Ok(None);
    }
    v.as_f64().map(Some).ok_or_else(|| ArborError::InvalidData {
        context: JSON_CTX_DECODE,
        reason: format!("field '{key}' must be null or a finite JSON number"),
    })
}

fn write_boosting_config_json(out: &mut String, cfg: &BoostingConfig) -> Result<()> {
    out.push_str("{\"objective\":");
    match &cfg.objective {
        ObjectiveSpec::L2 => out.push_str("{\"kind\":\"l2\"}"),
        ObjectiveSpec::L1 => out.push_str("{\"kind\":\"l1\"}"),
        ObjectiveSpec::Huber { delta } => {
            out.push_str("{\"kind\":\"huber\",\"delta\":");
            write_json_f64(out, *delta, JSON_CTX_ENCODE)?;
            out.push('}');
        }
        ObjectiveSpec::Quantile { alpha } => {
            out.push_str("{\"kind\":\"quantile\",\"alpha\":");
            write_json_f64(out, *alpha, JSON_CTX_ENCODE)?;
            out.push('}');
        }
        ObjectiveSpec::Poisson { max_delta_step } => {
            out.push_str("{\"kind\":\"poisson\",\"max_delta_step\":");
            write_json_f64(out, *max_delta_step, JSON_CTX_ENCODE)?;
            out.push('}');
        }
        ObjectiveSpec::Tweedie { variance_power } => {
            out.push_str("{\"kind\":\"tweedie\",\"variance_power\":");
            write_json_f64(out, *variance_power, JSON_CTX_ENCODE)?;
            out.push('}');
        }
        ObjectiveSpec::BinaryLogLoss => out.push_str("{\"kind\":\"binary_logloss\"}"),
        ObjectiveSpec::MulticlassSoftmax { num_classes } => {
            let _ = write!(
                out,
                "{{\"kind\":\"multiclass_softmax\",\"num_classes\":{num_classes}}}"
            );
        }
        ObjectiveSpec::LambdaRank { ndcg_truncation } => {
            let _ = write!(
                out,
                "{{\"kind\":\"lambdarank\",\"ndcg_truncation\":{ndcg_truncation}}}"
            );
        }
        ObjectiveSpec::Mape => out.push_str("{\"kind\":\"mape\"}"),
        ObjectiveSpec::MulticlassOva { num_classes } => {
            let _ = write!(
                out,
                "{{\"kind\":\"multiclass_ova\",\"num_classes\":{num_classes}}}"
            );
        }
        ObjectiveSpec::XeNdcg { ndcg_truncation } => {
            out.push_str("{\"kind\":\"xendcg\",\"ndcg_truncation\":");
            match *ndcg_truncation {
                None => out.push_str("null}"),
                Some(k) => {
                    let _ = write!(out, "{k}}}");
                }
            }
        }
        ObjectiveSpec::Gamma => out.push_str("{\"kind\":\"gamma\"}"),
        ObjectiveSpec::MultiRMSE { num_targets } => {
            let _ = write!(
                out,
                "{{\"kind\":\"multi_rmse\",\"num_targets\":{num_targets}}}"
            );
        }
        ObjectiveSpec::MultiQuantile { alphas } => {
            out.push_str("{\"kind\":\"multi_quantile\",\"alphas\":[");
            for (idx, &a) in alphas.iter().enumerate() {
                if idx > 0 {
                    out.push(',');
                }
                write_json_f64(out, a, JSON_CTX_ENCODE)?;
            }
            out.push_str("]}");
        }
        ObjectiveSpec::NormalNLL => out.push_str("{\"kind\":\"normal_nll\"}"),
    }

    let _ = write!(
        out,
        ",\"n_estimators\":{},\"learning_rate\":",
        cfg.n_estimators
    );
    write_json_f64(out, cfg.learning_rate, JSON_CTX_ENCODE)?;
    out.push_str(",\"subsample\":");
    write_json_f64(out, cfg.subsample, JSON_CTX_ENCODE)?;
    out.push_str(",\"colsample_bytree\":");
    write_json_f64(out, cfg.colsample_bytree, JSON_CTX_ENCODE)?;
    out.push_str(",\"colsample_bynode\":");
    write_json_f64(out, cfg.colsample_bynode, JSON_CTX_ENCODE)?;

    // BinningConfig
    let _ = write!(
        out,
        ",\"binning\":{{\"max_bin\":{},\"min_data_in_bin\":{},\"subsample_for_bin\":",
        cfg.binning.max_bin, cfg.binning.min_data_in_bin
    );
    write_json_u64_exact(out, cfg.binning.subsample_for_bin as u64);
    let _ = write!(
        out,
        ",\"enable_efb\":{},\"max_efb_conflict_rate\":",
        cfg.binning.enable_efb
    );
    write_json_f64(out, cfg.binning.max_efb_conflict_rate, JSON_CTX_ENCODE)?;
    out.push_str(",\"sparse_threshold\":");
    write_json_f64(out, cfg.binning.sparse_threshold, JSON_CTX_ENCODE)?;
    out.push('}');

    // TreeGrowthConfig
    out.push_str(",\"growth\":{\"policy\":");
    match cfg.growth.policy {
        TreeGrowthPolicy::LeafWise {
            num_leaves,
            max_depth,
        } => {
            let _ = write!(
                out,
                "{{\"kind\":\"leaf_wise\",\"num_leaves\":{num_leaves},\"max_depth\":"
            );
            match max_depth {
                None => out.push_str("null}"),
                Some(d) => {
                    let _ = write!(out, "{d}}}");
                }
            }
        }
        TreeGrowthPolicy::DepthWise {
            max_depth,
            max_leaves,
        } => {
            let _ = write!(
                out,
                "{{\"kind\":\"depth_wise\",\"max_depth\":{max_depth},\"max_leaves\":"
            );
            match max_leaves {
                None => out.push_str("null}"),
                Some(l) => {
                    let _ = write!(out, "{l}}}");
                }
            }
        }
        TreeGrowthPolicy::Oblivious { depth } => {
            let _ = write!(out, "{{\"kind\":\"oblivious\",\"depth\":{depth}}}");
        }
    }
    let _ = write!(
        out,
        ",\"min_child_samples\":{},\"min_child_weight\":",
        cfg.growth.min_child_samples
    );
    write_json_f64(out, cfg.growth.min_child_weight, JSON_CTX_ENCODE)?;
    out.push_str(",\"min_split_gain\":");
    write_json_f64(out, cfg.growth.min_split_gain, JSON_CTX_ENCODE)?;
    out.push('}');

    // RegularizationConfig
    out.push_str(",\"regularization\":{\"reg_alpha\":");
    write_json_f64(out, cfg.regularization.reg_alpha, JSON_CTX_ENCODE)?;
    out.push_str(",\"reg_lambda\":");
    write_json_f64(out, cfg.regularization.reg_lambda, JSON_CTX_ENCODE)?;
    out.push_str(",\"max_delta_step\":");
    match cfg.regularization.max_delta_step {
        None => out.push_str("null"),
        Some(step) => write_json_f64(out, step, JSON_CTX_ENCODE)?,
    }
    out.push_str(",\"path_smooth\":");
    write_json_f64(out, cfg.regularization.path_smooth, JSON_CTX_ENCODE)?;
    out.push_str(",\"cat_l2\":");
    write_json_f64(out, cfg.regularization.cat_l2, JSON_CTX_ENCODE)?;
    out.push_str(",\"cat_smooth\":");
    write_json_f64(out, cfg.regularization.cat_smooth, JSON_CTX_ENCODE)?;
    let _ = write!(
        out,
        ",\"max_cat_to_onehot\":{},\"min_data_per_group\":{},\"max_cat_threshold\":{}}}",
        cfg.regularization.max_cat_to_onehot,
        cfg.regularization.min_data_per_group,
        cfg.regularization.max_cat_threshold
    );

    // ParallelismConfig
    out.push_str(",\"parallelism\":{\"num_threads\":");
    match cfg.parallelism.num_threads {
        None => out.push_str("null"),
        Some(t) => write_json_u64_exact(out, t as u64),
    }
    out.push_str(",\"mode\":");
    let mode_str = match cfg.parallelism.mode {
        ParallelMode::Auto => "auto",
        ParallelMode::ForceColWise => "force_col_wise",
        ParallelMode::ForceRowWise => "force_row_wise",
    };
    write_json_str(out, mode_str);
    out.push('}');

    // DeterminismConfig (`seed` always 16-char hex for lossless 64-bit round-trip)
    let _ = write!(
        out,
        ",\"determinism\":{{\"seed\":\"{:016x}\",\"deterministic\":{},\"deterministic_row_block_size\":",
        cfg.determinism.seed, cfg.determinism.deterministic
    );
    write_json_u64_exact(out, cfg.determinism.deterministic_row_block_size as u64);
    out.push('}');

    // Optional GOSS
    out.push_str(",\"goss\":");
    match cfg.goss {
        None => out.push_str("null"),
        Some(g) => {
            out.push_str("{\"top_rate\":");
            write_json_f64(out, g.top_rate, JSON_CTX_ENCODE)?;
            out.push_str(",\"other_rate\":");
            write_json_f64(out, g.other_rate, JSON_CTX_ENCODE)?;
            out.push('}');
        }
    }

    // Optional monotone_constraints
    out.push_str(",\"monotone_constraints\":");
    match &cfg.monotone_constraints {
        None => out.push_str("null"),
        Some(mc) => {
            out.push('[');
            for (idx, &c) in mc.iter().enumerate() {
                if idx > 0 {
                    out.push(',');
                }
                let _ = write!(out, "{c}");
            }
            out.push(']');
        }
    }

    // Optional interaction_constraints
    out.push_str(",\"interaction_constraints\":");
    match &cfg.interaction_constraints {
        None => out.push_str("null"),
        Some(ic) => {
            out.push('[');
            for (g_idx, group) in ic.iter().enumerate() {
                if g_idx > 0 {
                    out.push(',');
                }
                out.push('[');
                for (f_idx, &f) in group.iter().enumerate() {
                    if f_idx > 0 {
                        out.push(',');
                    }
                    let _ = write!(out, "{f}");
                }
                out.push(']');
            }
            out.push(']');
        }
    }

    // Optional early_stopping_rounds
    out.push_str(",\"early_stopping_rounds\":");
    match cfg.early_stopping_rounds {
        None => out.push_str("null"),
        Some(rounds) => {
            let _ = write!(out, "{rounds}");
        }
    }

    // BoostingType
    out.push_str(",\"boosting\":");
    match cfg.boosting {
        BoostingType::Gbdt => out.push_str("{\"kind\":\"gbdt\"}"),
        BoostingType::Rf => out.push_str("{\"kind\":\"rf\"}"),
        BoostingType::Dart(d) => {
            out.push_str("{\"kind\":\"dart\",\"drop_rate\":");
            write_json_f64(out, d.drop_rate, JSON_CTX_ENCODE)?;
            out.push_str(",\"max_drop\":");
            match d.max_drop {
                None => out.push_str("null"),
                Some(k) => {
                    let _ = write!(out, "{k}");
                }
            }
            out.push_str(",\"skip_drop\":");
            write_json_f64(out, d.skip_drop, JSON_CTX_ENCODE)?;
            let _ = write!(
                out,
                ",\"uniform_drop\":{},\"xgboost_dart_mode\":{},\"drop_seed\":",
                d.uniform_drop, d.xgboost_dart_mode
            );
            match d.drop_seed {
                None => out.push_str("null"),
                Some(seed) => {
                    let _ = write!(out, "\"{seed:016x}\"");
                }
            }
            out.push('}');
        }
    }

    // GradHessPrecision
    out.push_str(",\"grad_hess_precision\":");
    let prec_str = match cfg.grad_hess_precision {
        GradHessPrecision::F32 => "f32",
        GradHessPrecision::F64 => "f64",
    };
    write_json_str(out, prec_str);

    // MultiOutputStrategy (v3)
    out.push_str(",\"multi_output_strategy\":");
    let mos_str = match cfg.multi_output_strategy {
        MultiOutputStrategy::SeparateTrees => "separate_trees",
        MultiOutputStrategy::VectorLeaf => "vector_leaf",
    };
    write_json_str(out, mos_str);

    out.push('}');
    Ok(())
}

fn parse_boosting_config_json(val: &JsonValue) -> Result<BoostingConfig> {
    let obj_val = req_obj(val, "objective")?;
    let objective = match req_str(obj_val, "kind")? {
        "l2" => ObjectiveSpec::L2,
        "l1" => ObjectiveSpec::L1,
        "mape" => ObjectiveSpec::Mape,
        "huber" => ObjectiveSpec::Huber {
            delta: req_f64(obj_val, "delta")?,
        },
        "quantile" => ObjectiveSpec::Quantile {
            alpha: req_f64(obj_val, "alpha")?,
        },
        "poisson" => ObjectiveSpec::Poisson {
            max_delta_step: req_f64(obj_val, "max_delta_step")?,
        },
        "tweedie" => ObjectiveSpec::Tweedie {
            variance_power: req_f64(obj_val, "variance_power")?,
        },
        "gamma" => ObjectiveSpec::Gamma,
        "binary_logloss" => ObjectiveSpec::BinaryLogLoss,
        "multiclass_softmax" => ObjectiveSpec::MulticlassSoftmax {
            num_classes: req_u32(obj_val, "num_classes")?,
        },
        "multiclass_ova" => ObjectiveSpec::MulticlassOva {
            num_classes: req_u32(obj_val, "num_classes")?,
        },
        "multi_rmse" => ObjectiveSpec::MultiRMSE {
            num_targets: req_usize_exact(obj_val, "num_targets")?,
        },
        "multi_quantile" => {
            let alphas_arr = req_arr(obj_val, "alphas")?;
            let mut alphas = Vec::with_capacity(alphas_arr.len());
            for (idx, item) in alphas_arr.iter().enumerate() {
                let a = item.as_f64().ok_or_else(|| ArborError::InvalidData {
                    context: JSON_CTX_DECODE,
                    reason: format!("objective.alphas[{idx}] must be a finite JSON number"),
                })?;
                alphas.push(a);
            }
            ObjectiveSpec::MultiQuantile { alphas }
        }
        "normal_nll" => ObjectiveSpec::NormalNLL,
        "lambdarank" => ObjectiveSpec::LambdaRank {
            ndcg_truncation: req_u32(obj_val, "ndcg_truncation")?,
        },
        "xendcg" => ObjectiveSpec::XeNdcg {
            ndcg_truncation: req_opt_u32(obj_val, "ndcg_truncation")?,
        },
        other => {
            return Err(ArborError::InvalidData {
                context: JSON_CTX_DECODE,
                reason: format!("unknown objective.kind '{other}'"),
            });
        }
    };

    let n_estimators = req_u32(val, "n_estimators")?;
    let learning_rate = req_f64(val, "learning_rate")?;
    let subsample = req_f64(val, "subsample")?;
    let colsample_bytree = req_f64(val, "colsample_bytree")?;
    let colsample_bynode = req_f64(val, "colsample_bynode")?;

    let bin_val = req_obj(val, "binning")?;
    let binning = BinningConfig {
        max_bin: req_u16(bin_val, "max_bin")?,
        min_data_in_bin: req_u32(bin_val, "min_data_in_bin")?,
        subsample_for_bin: req_usize_exact(bin_val, "subsample_for_bin")?,
        enable_efb: req_bool(bin_val, "enable_efb")?,
        max_efb_conflict_rate: req_f64(bin_val, "max_efb_conflict_rate")?,
        sparse_threshold: req_f64(bin_val, "sparse_threshold")?,
    };

    let growth_val = req_obj(val, "growth")?;
    let pol_val = req_obj(growth_val, "policy")?;
    let policy = match req_str(pol_val, "kind")? {
        "leaf_wise" => TreeGrowthPolicy::LeafWise {
            num_leaves: req_u32(pol_val, "num_leaves")?,
            max_depth: req_opt_u32(pol_val, "max_depth")?,
        },
        "depth_wise" => TreeGrowthPolicy::DepthWise {
            max_depth: req_u32(pol_val, "max_depth")?,
            max_leaves: req_opt_u32(pol_val, "max_leaves")?,
        },
        "oblivious" => TreeGrowthPolicy::Oblivious {
            depth: req_usize_exact(pol_val, "depth")?,
        },
        other => {
            return Err(ArborError::InvalidData {
                context: JSON_CTX_DECODE,
                reason: format!("unknown growth.policy.kind '{other}'"),
            });
        }
    };
    let growth = TreeGrowthConfig {
        policy,
        min_child_samples: req_u32(growth_val, "min_child_samples")?,
        min_child_weight: req_f64(growth_val, "min_child_weight")?,
        min_split_gain: req_f64(growth_val, "min_split_gain")?,
    };

    let reg_val = req_obj(val, "regularization")?;
    let regularization = RegularizationConfig {
        reg_alpha: req_f64(reg_val, "reg_alpha")?,
        reg_lambda: req_f64(reg_val, "reg_lambda")?,
        max_delta_step: req_opt_f64(reg_val, "max_delta_step")?,
        path_smooth: req_f64(reg_val, "path_smooth")?,
        cat_l2: req_f64(reg_val, "cat_l2")?,
        cat_smooth: req_f64(reg_val, "cat_smooth")?,
        max_cat_to_onehot: req_u32(reg_val, "max_cat_to_onehot")?,
        min_data_per_group: req_u32(reg_val, "min_data_per_group")?,
        max_cat_threshold: req_u32(reg_val, "max_cat_threshold")?,
    };

    let par_val = req_obj(val, "parallelism")?;
    let mode = match req_str(par_val, "mode")? {
        "auto" => ParallelMode::Auto,
        "force_col_wise" => ParallelMode::ForceColWise,
        "force_row_wise" => ParallelMode::ForceRowWise,
        other => {
            return Err(ArborError::InvalidData {
                context: JSON_CTX_DECODE,
                reason: format!("unknown parallelism.mode '{other}'"),
            });
        }
    };
    let parallelism = ParallelismConfig {
        num_threads: req_opt_usize(par_val, "num_threads")?,
        mode,
    };

    let det_val = req_obj(val, "determinism")?;
    let determinism = DeterminismConfig {
        seed: parse_json_u64_exact(req_field(det_val, "seed")?, "determinism.seed")?,
        deterministic: req_bool(det_val, "deterministic")?,
        deterministic_row_block_size: req_usize_exact(det_val, "deterministic_row_block_size")?,
    };

    let goss_field = req_field(val, "goss")?;
    let goss = if goss_field.is_null() {
        None
    } else {
        if goss_field.as_object().is_none() {
            return Err(ArborError::InvalidData {
                context: JSON_CTX_DECODE,
                reason: "field 'goss' must be null or an object".to_string(),
            });
        }
        Some(GossConfig {
            top_rate: req_f64(goss_field, "top_rate")?,
            other_rate: req_f64(goss_field, "other_rate")?,
        })
    };

    let mc_field = req_field(val, "monotone_constraints")?;
    let monotone_constraints = if mc_field.is_null() {
        None
    } else {
        let arr = mc_field.as_array().ok_or_else(|| ArborError::InvalidData {
            context: JSON_CTX_DECODE,
            reason: "field 'monotone_constraints' must be null or an array".to_string(),
        })?;
        let mut mc = Vec::with_capacity(arr.len());
        for (idx, item) in arr.iter().enumerate() {
            let v = item.as_i64().ok_or_else(|| ArborError::InvalidData {
                context: JSON_CTX_DECODE,
                reason: format!("monotone_constraints[{idx}] must be an integer"),
            })?;
            let c = i8::try_from(v).map_err(|_| ArborError::InvalidData {
                context: JSON_CTX_DECODE,
                reason: format!("monotone_constraints[{idx}] value {v} out of i8 range"),
            })?;
            mc.push(c);
        }
        Some(mc)
    };

    let ic_field = req_field(val, "interaction_constraints")?;
    let interaction_constraints = if ic_field.is_null() {
        None
    } else {
        let groups_arr = ic_field.as_array().ok_or_else(|| ArborError::InvalidData {
            context: JSON_CTX_DECODE,
            reason: "field 'interaction_constraints' must be null or an array".to_string(),
        })?;
        let mut groups = Vec::with_capacity(groups_arr.len());
        for (g_idx, g_val) in groups_arr.iter().enumerate() {
            let feats = g_val.as_array().ok_or_else(|| ArborError::InvalidData {
                context: JSON_CTX_DECODE,
                reason: format!("interaction_constraints[{g_idx}] must be an array"),
            })?;
            let mut g = Vec::with_capacity(feats.len());
            for (f_idx, f_val) in feats.iter().enumerate() {
                let f = f_val
                    .as_number()
                    .and_then(JsonNumber::as_usize)
                    .ok_or_else(|| ArborError::InvalidData {
                        context: JSON_CTX_DECODE,
                        reason: format!(
                            "interaction_constraints[{g_idx}][{f_idx}] must be a non-negative integer"
                        ),
                    })?;
                g.push(f);
            }
            groups.push(g);
        }
        Some(groups)
    };

    let early_stopping_rounds = req_opt_u32(val, "early_stopping_rounds")?;

    // Optional backward-compatible `boosting` (defaults to `Gbdt` when omitted in v1 JSON).
    let boosting = match val.get("boosting") {
        None => BoostingType::Gbdt,
        Some(b_val) => {
            if b_val.as_object().is_none() {
                return Err(ArborError::InvalidData {
                    context: JSON_CTX_DECODE,
                    reason: "field 'boosting' must be a JSON object".to_string(),
                });
            }
            match req_str(b_val, "kind")? {
                "gbdt" => BoostingType::Gbdt,
                "rf" => BoostingType::Rf,
                "dart" => {
                    let drop_rate = req_f64(b_val, "drop_rate")?;
                    let max_drop = req_opt_u32(b_val, "max_drop")?;
                    let skip_drop = req_f64(b_val, "skip_drop")?;
                    let uniform_drop = req_bool(b_val, "uniform_drop")?;
                    let xgboost_dart_mode = req_bool(b_val, "xgboost_dart_mode")?;
                    let seed_val = req_field(b_val, "drop_seed")?;
                    let drop_seed = if seed_val.is_null() {
                        None
                    } else {
                        Some(parse_json_u64_exact(seed_val, "boosting.drop_seed")?)
                    };
                    BoostingType::Dart(DartConfig {
                        drop_rate,
                        max_drop,
                        skip_drop,
                        uniform_drop,
                        xgboost_dart_mode,
                        drop_seed,
                    })
                }
                other => {
                    return Err(ArborError::InvalidData {
                        context: JSON_CTX_DECODE,
                        reason: format!("unknown boosting.kind '{other}'"),
                    });
                }
            }
        }
    };

    // Optional backward-compatible `grad_hess_precision` (defaults to `F32` when omitted).
    let grad_hess_precision = match val.get("grad_hess_precision") {
        None => GradHessPrecision::F32,
        Some(p_val) => match p_val.as_str() {
            Some("f32") => GradHessPrecision::F32,
            Some("f64") => GradHessPrecision::F64,
            Some(other) => {
                return Err(ArborError::InvalidData {
                    context: JSON_CTX_DECODE,
                    reason: format!("unknown grad_hess_precision '{other}'"),
                });
            }
            None => {
                return Err(ArborError::InvalidData {
                    context: JSON_CTX_DECODE,
                    reason: "field 'grad_hess_precision' must be a JSON string".to_string(),
                });
            }
        },
    };

    // Optional backward-compatible `multi_output_strategy` (defaults to `SeparateTrees` in v1/v2).
    let multi_output_strategy = match val.get("multi_output_strategy") {
        None => MultiOutputStrategy::SeparateTrees,
        Some(mos_val) => match mos_val.as_str() {
            Some("separate_trees") => MultiOutputStrategy::SeparateTrees,
            Some("vector_leaf") => MultiOutputStrategy::VectorLeaf,
            Some(other) => {
                return Err(ArborError::InvalidData {
                    context: JSON_CTX_DECODE,
                    reason: format!("unknown multi_output_strategy '{other}'"),
                });
            }
            None => {
                return Err(ArborError::InvalidData {
                    context: JSON_CTX_DECODE,
                    reason: "field 'multi_output_strategy' must be a JSON string".to_string(),
                });
            }
        },
    };

    // Validate optional `rtol` if supplied in external/forward JSON payloads (defaults to 0.0).
    if let Some(rtol_val) = val.get("rtol") {
        let rtol = rtol_val.as_f64().ok_or_else(|| ArborError::InvalidData {
            context: JSON_CTX_DECODE,
            reason: "field 'rtol' must be a finite JSON number".to_string(),
        })?;
        if rtol < 0.0 {
            return Err(ArborError::InvalidData {
                context: JSON_CTX_DECODE,
                reason: format!("field 'rtol' must be >= 0.0, got {rtol}"),
            });
        }
    }

    let cfg = BoostingConfig {
        objective,
        n_estimators,
        learning_rate,
        subsample,
        colsample_bytree,
        colsample_bynode,
        binning,
        growth,
        regularization,
        parallelism,
        determinism,
        goss,
        monotone_constraints,
        interaction_constraints,
        early_stopping_rounds,
        boosting,
        grad_hess_precision,
        multi_output_strategy,
    };
    cfg.validate()?;
    Ok(cfg)
}

fn write_bin_mappers_json(out: &mut String, mappers: &BinMappers) -> Result<()> {
    out.push('[');
    for (idx, mapper) in mappers.iter().enumerate() {
        if idx > 0 {
            out.push(',');
        }
        match mapper.kind() {
            BinMapperKind::Numerical(num) => {
                let _ = write!(
                    out,
                    "{{\"kind\":\"numerical\",\"num_bins\":{},\"default_bin\":{},\"most_freq_bin\":{},\"has_missing\":{},\"is_trivial\":{},\"sparse_rate\":",
                    mapper.num_bins(),
                    mapper.default_bin(),
                    mapper.most_freq_bin(),
                    mapper.has_missing(),
                    mapper.is_trivial()
                );
                write_json_f64(out, mapper.sparse_rate(), JSON_CTX_ENCODE)?;
                let ubs = num.upper_bounds();
                let (has_pos_inf_bound, interior) = match ubs.split_last() {
                    Some((&last, rest)) if last == f64::INFINITY => (true, rest),
                    None => (false, &[][..]),
                    Some((&other, _)) => {
                        return Err(ArborError::InvalidData {
                            context: JSON_CTX_ENCODE,
                            reason: format!(
                                "numerical mapper[{idx}] final upper_bound must be +inf, got {other}"
                            ),
                        });
                    }
                };
                out.push_str(",\"upper_bounds\":[");
                for (u_idx, &ub) in interior.iter().enumerate() {
                    if u_idx > 0 {
                        out.push(',');
                    }
                    write_json_f64(out, ub, JSON_CTX_ENCODE)?;
                }
                let _ = write!(
                    out,
                    "],\"has_pos_inf_bound\":{has_pos_inf_bound},\"min_value\":"
                );
                if num.min_value().is_nan() {
                    out.push_str("null");
                } else {
                    write_json_f64(out, num.min_value(), JSON_CTX_ENCODE)?;
                }
                out.push_str(",\"max_value\":");
                if num.max_value().is_nan() {
                    out.push_str("null");
                } else {
                    write_json_f64(out, num.max_value(), JSON_CTX_ENCODE)?;
                }
                out.push('}');
            }
            BinMapperKind::Categorical(cat) => {
                let _ = write!(
                    out,
                    "{{\"kind\":\"categorical\",\"cardinality\":{},\"num_bins\":{},\"default_bin\":{},\"most_freq_bin\":{},\"has_missing\":{},\"is_trivial\":{},\"sparse_rate\":",
                    cat.cardinality(),
                    mapper.num_bins(),
                    mapper.default_bin(),
                    mapper.most_freq_bin(),
                    mapper.has_missing(),
                    mapper.is_trivial()
                );
                write_json_f64(out, mapper.sparse_rate(), JSON_CTX_ENCODE)?;
                out.push_str(",\"bin_to_category\":[");
                for (b_idx, &cat_id) in cat.bin_to_category().iter().enumerate() {
                    if b_idx > 0 {
                        out.push(',');
                    }
                    let _ = write!(out, "{cat_id}");
                }
                out.push_str("]}");
            }
        }
    }
    out.push(']');
    Ok(())
}

fn parse_bin_mappers_json(arr: &[JsonValue]) -> Result<BinMappers> {
    let mut mappers = Vec::with_capacity(arr.len());
    for (idx, item) in arr.iter().enumerate() {
        if item.as_object().is_none() {
            return Err(ArborError::InvalidData {
                context: JSON_CTX_DECODE,
                reason: format!("mappers[{idx}] must be a JSON object"),
            });
        }
        let kind = req_str(item, "kind")?;
        let num_bins = req_u16(item, "num_bins")?;
        let default_bin = req_u16(item, "default_bin")?;
        let most_freq_bin = req_u16(item, "most_freq_bin")?;
        let has_missing = req_bool(item, "has_missing")?;
        let is_trivial = req_bool(item, "is_trivial")?;
        let sparse_rate = req_f64(item, "sparse_rate")?;

        let mapper = match kind {
            "numerical" => {
                let ub_arr = req_arr(item, "upper_bounds")?;
                let has_pos_inf_bound = req_bool(item, "has_pos_inf_bound")?;
                if !has_pos_inf_bound && !ub_arr.is_empty() {
                    return Err(ArborError::InvalidData {
                        context: JSON_CTX_DECODE,
                        reason: format!(
                            "mappers[{idx}] has non-empty upper_bounds with has_pos_inf_bound=false"
                        ),
                    });
                }
                let mut upper_bounds =
                    Vec::with_capacity(ub_arr.len() + usize::from(has_pos_inf_bound));
                for (u_idx, uv) in ub_arr.iter().enumerate() {
                    let v = uv.as_f64().ok_or_else(|| ArborError::InvalidData {
                        context: JSON_CTX_DECODE,
                        reason: format!(
                            "mappers[{idx}].upper_bounds[{u_idx}] must be a finite number"
                        ),
                    })?;
                    upper_bounds.push(v);
                }
                if has_pos_inf_bound {
                    upper_bounds.push(f64::INFINITY);
                }
                let min_value = req_opt_f64(item, "min_value")?.unwrap_or(f64::NAN);
                let max_value = req_opt_f64(item, "max_value")?.unwrap_or(f64::NAN);
                BinMapper::try_from_numerical_parts(
                    num_bins,
                    default_bin,
                    most_freq_bin,
                    has_missing,
                    is_trivial,
                    sparse_rate,
                    upper_bounds,
                    min_value,
                    max_value,
                )?
            }
            "categorical" => {
                let cardinality = req_u32(item, "cardinality")?;
                let btc_arr = req_arr(item, "bin_to_category")?;
                let mut bin_to_category = Vec::with_capacity(btc_arr.len());
                for (b_idx, bv) in btc_arr.iter().enumerate() {
                    let c = bv.as_number().and_then(JsonNumber::as_u32).ok_or_else(|| {
                        ArborError::InvalidData {
                            context: JSON_CTX_DECODE,
                            reason: format!(
                                "mappers[{idx}].bin_to_category[{b_idx}] must be a u32 integer"
                            ),
                        }
                    })?;
                    bin_to_category.push(c);
                }
                BinMapper::try_from_categorical_parts(
                    cardinality,
                    num_bins,
                    default_bin,
                    most_freq_bin,
                    has_missing,
                    is_trivial,
                    sparse_rate,
                    bin_to_category,
                )?
            }
            other => {
                return Err(ArborError::InvalidData {
                    context: JSON_CTX_DECODE,
                    reason: format!("mappers[{idx}] has unknown kind '{other}'"),
                });
            }
        };
        mappers.push(mapper);
    }
    BinMappers::try_new(mappers)
}

fn write_metrics_json(out: &mut String, metrics: &[TrainingMetric]) -> Result<()> {
    out.push('[');
    for (idx, m) in metrics.iter().enumerate() {
        if idx > 0 {
            out.push(',');
        }
        let _ = write!(out, "{{\"iteration\":{},\"metric_name\":", m.iteration);
        write_json_str(out, canonical_metric_name(m.metric_name));
        out.push_str(",\"loss\":");
        write_json_f64(out, m.loss, JSON_CTX_ENCODE)?;
        out.push('}');
    }
    out.push(']');
    Ok(())
}

fn parse_metrics_json(arr: &[JsonValue], field: &str) -> Result<Vec<TrainingMetric>> {
    let mut out = Vec::with_capacity(arr.len());
    for (idx, item) in arr.iter().enumerate() {
        if item.as_object().is_none() {
            return Err(ArborError::InvalidData {
                context: JSON_CTX_DECODE,
                reason: format!("{field}[{idx}] must be a JSON object"),
            });
        }
        let iteration = req_usize_exact(item, "iteration")?;
        let metric_name = metric_name_from_json_str(req_str(item, "metric_name")?)?;
        let loss = req_f64(item, "loss")?;
        out.push(TrainingMetric {
            iteration,
            metric_name,
            loss,
        });
    }
    Ok(out)
}

// ============================================================================
// Public GbdtModel Serialization & Cross-Framework Export API
// ============================================================================

impl GbdtModel {
    /// Serializes the complete [`GbdtModel`] (`BoostingConfig`,
    /// [`arborsum_core::tree::TreeEnsemble`], [`BinMappers`], feature importances,
    /// training/validation metrics, and early-stopping state) into compact `.arbor` v1
    /// little-endian binary bytes with IEEE CRC-32 integrity protection (`0` ULP).
    pub fn to_arbor_bytes(&self) -> Vec<u8> {
        let sec3 = encode_gbdt_section_body(self);
        encode_arbor_with_gbdt_section(self.ensemble(), Some(&sec3))
    }

    /// Reconstructs and validates a complete [`GbdtModel`] from `.arbor` v1 binary bytes.
    ///
    /// Rejects truncated streams, invalid magic/versions/flags, CRC-32 mismatches, missing
    /// Section 3 `"GBDT"` metadata, OOM-crafted counts, and any structural or numerical violation
    /// with [`ArborError::InvalidData`], [`ArborError::InvalidFloat`], or
    /// [`ArborError::ShapeMismatch`].
    pub fn from_arbor_bytes(bytes: &[u8]) -> Result<Self> {
        let (ensemble, sec3_opt) = decode_arbor_with_gbdt_section(bytes)?;
        let sec3_bytes = sec3_opt.ok_or_else(|| ArborError::InvalidData {
            context: BIN_CTX_DECODE,
            reason:
                "missing Section 3 GBDT metadata (input contains only a TreeEnsemble; use TreeEnsemble::from_arbor_bytes)"
                    .to_string(),
        })?;

        let mut r = BinaryReader::new(sec3_bytes, BIN_CTX_DECODE);
        let sec_version = r.read_u16()?;
        if sec_version != GBDT_SECTION_VERSION_V1
            && sec_version != GBDT_SECTION_VERSION_V2
            && sec_version != GBDT_SECTION_VERSION
        {
            return Err(ArborError::InvalidData {
                context: BIN_CTX_DECODE,
                reason: format!(
                    "unsupported Section 3 GBDT version {sec_version}, expected {GBDT_SECTION_VERSION_V1}, {GBDT_SECTION_VERSION_V2}, or {GBDT_SECTION_VERSION}"
                ),
            });
        }

        let config = read_boosting_config_binary(&mut r, sec_version)?;
        let n_features = ensemble.n_features();
        let mappers = read_bin_mappers_binary(&mut r, n_features)?;

        require_checked_mul(&r, n_features, 8, "feature_importance_split")?;
        let mut feature_importance_split = Vec::with_capacity(n_features);
        for _ in 0..n_features {
            feature_importance_split.push(r.read_u64()?);
        }

        require_checked_mul(&r, n_features, 8, "feature_importance_gain")?;
        let mut feature_importance_gain = Vec::with_capacity(n_features);
        for _ in 0..n_features {
            feature_importance_gain.push(r.read_f64()?);
        }

        let training_metrics = read_metrics_binary(&mut r, "training_metrics")?;
        let eval_metrics = read_metrics_binary(&mut r, "eval_metrics")?;

        let best_iteration = if read_bool(&mut r, "has_best_iteration")? {
            Some(read_usize_from_u32(&mut r, "best_iteration")?)
        } else {
            None
        };
        let best_score = if read_bool(&mut r, "has_best_score")? {
            Some(r.read_f64()?)
        } else {
            None
        };

        r.ensure_exhausted()?;

        Self::from_validated_parts(
            config,
            ensemble,
            mappers,
            feature_importance_split,
            feature_importance_gain,
            training_metrics,
            eval_metrics,
            best_iteration,
            best_score,
        )
    }

    /// Writes `.arbor` v1 binary bytes for this [`GbdtModel`] to `path`.
    pub fn save_arbor<P: AsRef<Path>>(&self, path: P) -> Result<()> {
        std::fs::write(path, self.to_arbor_bytes()).map_err(|err| ArborError::Io {
            context: "GbdtModel::save_arbor",
            message: err.to_string(),
        })
    }

    /// Reads and validates a complete [`GbdtModel`] from a `.arbor` v1 binary file at `path`.
    pub fn load_arbor<P: AsRef<Path>>(path: P) -> Result<Self> {
        let bytes = std::fs::read(path).map_err(|err| ArborError::Io {
            context: "GbdtModel::load_arbor",
            message: err.to_string(),
        })?;
        Self::from_arbor_bytes(&bytes)
    }

    /// Serializes the complete [`GbdtModel`] to strict RFC-8259 JSON
    /// (`"arborsum.gbdt_model.v1"`, `0`-ULP `f64` round-trip).
    pub fn to_json_string(&self) -> Result<String> {
        let mut out = String::new();
        out.push_str("{\"format\":");
        write_json_str(&mut out, GBDT_MODEL_JSON_FORMAT);
        let _ = write!(out, ",\"version\":{GBDT_MODEL_JSON_VERSION},\"config\":");
        write_boosting_config_json(&mut out, self.config())?;

        out.push_str(",\"ensemble\":");
        write_tree_ensemble_json(&mut out, self.ensemble())?;

        out.push_str(",\"mappers\":");
        write_bin_mappers_json(&mut out, self.mappers())?;

        out.push_str(",\"feature_importance_split\":[");
        for (idx, &cnt) in self.feature_importance_split().iter().enumerate() {
            if idx > 0 {
                out.push(',');
            }
            write_json_u64_exact(&mut out, cnt);
        }

        out.push_str("],\"feature_importance_gain\":[");
        for (idx, &gain) in self.feature_importance_gain().iter().enumerate() {
            if idx > 0 {
                out.push(',');
            }
            write_json_f64(&mut out, gain, JSON_CTX_ENCODE)?;
        }

        out.push_str("],\"training_metrics\":");
        write_metrics_json(&mut out, self.training_metrics())?;

        out.push_str(",\"eval_metrics\":");
        write_metrics_json(&mut out, self.eval_metrics())?;

        out.push_str(",\"best_iteration\":");
        match self.best_iteration() {
            None => out.push_str("null"),
            Some(iter) => write_json_u64_exact(&mut out, iter as u64),
        }

        out.push_str(",\"best_score\":");
        match self.best_score() {
            None => out.push_str("null"),
            Some(score) => write_json_f64(&mut out, score, JSON_CTX_ENCODE)?,
        }

        out.push('}');
        Ok(out)
    }

    /// Parses and validates a complete [`GbdtModel`] from a strict RFC-8259 JSON string
    /// (`"arborsum.gbdt_model.v1"`).
    pub fn from_json_str(json: &str) -> Result<Self> {
        let root = parse_json(json)?;
        if root.as_object().is_none() {
            return Err(ArborError::InvalidData {
                context: JSON_CTX_DECODE,
                reason: "root JSON value must be an object".to_string(),
            });
        }

        let format = req_str(&root, "format")?;
        if format != GBDT_MODEL_JSON_FORMAT {
            return Err(ArborError::InvalidData {
                context: JSON_CTX_DECODE,
                reason: format!(
                    "unexpected format '{format}', expected '{GBDT_MODEL_JSON_FORMAT}'"
                ),
            });
        }
        let version = req_u32(&root, "version")?;
        if version != GBDT_MODEL_JSON_VERSION_V1
            && version != GBDT_MODEL_JSON_VERSION_V2
            && version != GBDT_MODEL_JSON_VERSION
        {
            return Err(ArborError::InvalidData {
                context: JSON_CTX_DECODE,
                reason: format!(
                    "unsupported JSON version {version}, expected {GBDT_MODEL_JSON_VERSION_V1}, {GBDT_MODEL_JSON_VERSION_V2}, or {GBDT_MODEL_JSON_VERSION}"
                ),
            });
        }

        let config = parse_boosting_config_json(req_obj(&root, "config")?)?;
        let ensemble = tree_ensemble_from_json_value(req_obj(&root, "ensemble")?)?;
        let mappers = parse_bin_mappers_json(req_arr(&root, "mappers")?)?;

        let split_arr = req_arr(&root, "feature_importance_split")?;
        let mut feature_importance_split = Vec::with_capacity(split_arr.len());
        for (idx, item) in split_arr.iter().enumerate() {
            feature_importance_split.push(parse_json_u64_exact(
                item,
                if idx == 0 {
                    "feature_importance_split[0]"
                } else {
                    "feature_importance_split"
                },
            )?);
        }

        let gain_arr = req_arr(&root, "feature_importance_gain")?;
        let mut feature_importance_gain = Vec::with_capacity(gain_arr.len());
        for (idx, item) in gain_arr.iter().enumerate() {
            let g = item.as_f64().ok_or_else(|| ArborError::InvalidData {
                context: JSON_CTX_DECODE,
                reason: format!("feature_importance_gain[{idx}] must be a finite number"),
            })?;
            feature_importance_gain.push(g);
        }

        let training_metrics =
            parse_metrics_json(req_arr(&root, "training_metrics")?, "training_metrics")?;
        let eval_metrics = parse_metrics_json(req_arr(&root, "eval_metrics")?, "eval_metrics")?;
        let best_iteration = req_opt_usize(&root, "best_iteration")?;
        let best_score = req_opt_f64(&root, "best_score")?;

        Self::from_validated_parts(
            config,
            ensemble,
            mappers,
            feature_importance_split,
            feature_importance_gain,
            training_metrics,
            eval_metrics,
            best_iteration,
            best_score,
        )
    }

    /// Writes strict RFC-8259 JSON (`"arborsum.gbdt_model.v1"`) for this [`GbdtModel`] to `path`.
    pub fn save_json<P: AsRef<Path>>(&self, path: P) -> Result<()> {
        let json = self.to_json_string()?;
        std::fs::write(path, json).map_err(|err| ArborError::Io {
            context: "GbdtModel::save_json",
            message: err.to_string(),
        })
    }

    /// Reads and validates a complete [`GbdtModel`] from a strict RFC-8259 JSON file at `path`.
    pub fn load_json<P: AsRef<Path>>(path: P) -> Result<Self> {
        let json = std::fs::read_to_string(path).map_err(|err| ArborError::Io {
            context: "GbdtModel::load_json",
            message: err.to_string(),
        })?;
        Self::from_json_str(&json)
    }

    /// Exports the underlying [`arborsum_core::tree::TreeEnsemble`] to LightGBM `v4` text model
    /// format (`.txt`).
    pub fn to_lightgbm_text(&self) -> Result<String> {
        self.ensemble().to_lightgbm_text()
    }

    /// Exports the underlying [`arborsum_core::tree::TreeEnsemble`] to XGBoost `v3.5.0` JSON
    /// model format (`.json`).
    pub fn to_xgboost_json(&self) -> Result<String> {
        self.ensemble().to_xgboost_json()
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::metrics::BinaryAuc;
    use crate::model::{EvalSet, FitOptions, GbdtBooster};
    use arborsum_core::dataset::RowMajorView;
    use arborsum_core::io::crc32_ieee;
    use arborsum_core::parallel::ThreadPool;
    use arborsum_core::rng::Xoshiro256PlusPlus;
    use arborsum_core::synthetic::{SyntheticDataset, SyntheticSpec, WorkloadKind, WorkloadScale};
    use arborsum_core::tree::TreeEnsemble;
    use arborsum_core::types::FeatureKind;

    fn assert_models_bit_exact(orig: &GbdtModel, dec: &GbdtModel, label: &str) {
        assert_eq!(dec, orig, "{label}: GbdtModel PartialEq mismatch");
        assert_eq!(dec.config(), orig.config(), "{label}: config mismatch");
        assert_eq!(dec.mappers(), orig.mappers(), "{label}: mappers mismatch");
        assert_eq!(
            dec.feature_importance_split(),
            orig.feature_importance_split(),
            "{label}: split importance mismatch"
        );
        for (i, (&a, &b)) in orig
            .feature_importance_gain()
            .iter()
            .zip(dec.feature_importance_gain())
            .enumerate()
        {
            assert_eq!(
                a.to_bits(),
                b.to_bits(),
                "{label}: gain importance[{i}] bit mismatch"
            );
        }
        for (i, (a, b)) in orig
            .training_metrics()
            .iter()
            .zip(dec.training_metrics())
            .enumerate()
        {
            assert_eq!(a.iteration, b.iteration);
            assert_eq!(a.metric_name, b.metric_name);
            assert_eq!(
                a.loss.to_bits(),
                b.loss.to_bits(),
                "{label}: training_metrics[{i}] bit mismatch"
            );
        }
        for (i, (a, b)) in orig
            .eval_metrics()
            .iter()
            .zip(dec.eval_metrics())
            .enumerate()
        {
            assert_eq!(a.iteration, b.iteration);
            assert_eq!(a.metric_name, b.metric_name);
            assert_eq!(
                a.loss.to_bits(),
                b.loss.to_bits(),
                "{label}: eval_metrics[{i}] bit mismatch"
            );
        }
        assert_eq!(dec.best_iteration(), orig.best_iteration());
        match (orig.best_score(), dec.best_score()) {
            (None, None) => {}
            (Some(a), Some(b)) => assert_eq!(a.to_bits(), b.to_bits(), "{label}: best_score bits"),
            _ => panic!("{label}: best_score presence mismatch"),
        }
        for (i, (&a, &b)) in orig
            .ensemble()
            .base_scores()
            .iter()
            .zip(dec.ensemble().base_scores())
            .enumerate()
        {
            assert_eq!(a.to_bits(), b.to_bits(), "{label}: base_score[{i}] bits");
        }
        for (t_idx, (ta, tb)) in orig
            .ensemble()
            .flat_trees()
            .unwrap()
            .iter()
            .zip(dec.ensemble().flat_trees().unwrap())
            .enumerate()
        {
            for (n_idx, (na, nb)) in ta.nodes().iter().zip(tb.nodes()).enumerate() {
                assert_eq!(
                    na.threshold_or_value.to_bits(),
                    nb.threshold_or_value.to_bits(),
                    "{label}: tree {t_idx} node {n_idx} threshold_or_value bits"
                );
            }
        }
    }

    // M6-T20: GbdtModel .arbor binary & RFC-8259 JSON 0-ULP round-trip across the 9 M5
    // objectives (Wave 2 objectives and v2/v1 compatibility are covered in the tests below)
    // + categorical features + all-NaN column + GOSS + monotone/interaction constraints
    // + early stopping + TreeEnsemble::from_arbor_bytes skip + adversarial corruption/OOM checks.
    #[test]
    fn m6_t20_gbdt_model_arbor_and_json_round_trip_all_objectives_cat_and_early_stopping() {
        let pool = ThreadPool::new(2).unwrap();

        // Build mixed numerical + categorical + all-NaN dataset (240 rows × 8 features).
        let n_rows = 240usize;
        let n_cols = 8usize;
        let mut rng = Xoshiro256PlusPlus::from_seed(0x004D_3654_3230_u64);
        let mut x = vec![0.0_f32; n_rows * n_cols];
        let mut y_reg = vec![0.0_f32; n_rows];
        let mut y_pos = vec![0.0_f32; n_rows];
        let mut y_bin = vec![0.0_f32; n_rows];
        let mut y_mc = vec![0.0_f32; n_rows];
        let mut y_rank = vec![0.0_f32; n_rows];
        let kinds = [
            FeatureKind::Numerical,
            FeatureKind::Numerical,
            FeatureKind::Numerical,
            FeatureKind::Numerical, // 100% NaN column -> upper_bounds = [], min/max = NaN
            FeatureKind::Categorical { cardinality: 6 },
            FeatureKind::Categorical { cardinality: 10 },
            FeatureKind::Numerical,
            FeatureKind::Numerical,
        ];

        for r in 0..n_rows {
            let f0 = (rng.next_f64() - 0.5) * 4.0;
            let f1 = if r % 11 == 0 {
                f64::NAN
            } else {
                (rng.next_f64() - 0.5) * 4.0
            };
            let f2 = (r % 7) as f64 - 3.0;
            let f4 = if r % 19 == 0 {
                f64::NAN
            } else {
                (r % 6) as f64
            };
            let f5 = ((r * 3 + 1) % 10) as f64;
            let f6 = (rng.next_f64() - 0.5) * 2.0;
            let f7 = if r % 5 == 0 {
                0.0
            } else {
                rng.next_f64() * 3.0
            };

            let base = r * n_cols;
            x[base] = f0 as f32;
            x[base + 1] = f1 as f32;
            x[base + 2] = f2 as f32;
            x[base + 3] = f32::NAN;
            x[base + 4] = f4 as f32;
            x[base + 5] = f5 as f32;
            x[base + 6] = f6 as f32;
            x[base + 7] = f7 as f32;

            let cat_sig = if (r % 6) < 3 { 1.2 } else { -1.1 };
            let signal = 0.8 * f0 - 0.5 * f2 + cat_sig + 0.3 * f6;
            y_reg[r] = signal as f32;
            y_pos[r] = (signal.clamp(-2.0, 2.0) * 0.4).exp() as f32;
            y_bin[r] = if signal > 0.0 { 1.0 } else { 0.0 };
            y_mc[r] = if signal < -1.0 {
                0.0
            } else if signal < 0.0 {
                1.0
            } else if signal < 1.0 {
                2.0
            } else {
                3.0
            };
            y_rank[r] = if signal < -1.0 {
                0.0
            } else if signal < 0.0 {
                1.0
            } else if signal < 1.0 {
                2.0
            } else {
                3.0
            };
        }

        let train_rows = 180usize;
        let val_rows = n_rows - train_rows;
        let train_view =
            RowMajorView::try_new(&x[..train_rows * n_cols], train_rows, n_cols).unwrap();
        let val_view = RowMajorView::try_new(&x[train_rows * n_cols..], val_rows, n_cols).unwrap();
        let rank_groups_train = vec![15u32; train_rows / 15];
        let rank_groups_val = vec![15u32; val_rows / 15];

        struct ObjCase<'a> {
            label: &'a str,
            objective: ObjectiveSpec,
            ty: &'a [f32],
            vy: &'a [f32],
            is_rank: bool,
        }

        let all_objectives = [
            ObjCase {
                label: "L2",
                objective: ObjectiveSpec::L2,
                ty: &y_reg[..train_rows],
                vy: &y_reg[train_rows..],
                is_rank: false,
            },
            ObjCase {
                label: "L1",
                objective: ObjectiveSpec::L1,
                ty: &y_reg[..train_rows],
                vy: &y_reg[train_rows..],
                is_rank: false,
            },
            ObjCase {
                label: "Huber",
                objective: ObjectiveSpec::Huber { delta: 1.25 },
                ty: &y_reg[..train_rows],
                vy: &y_reg[train_rows..],
                is_rank: false,
            },
            ObjCase {
                label: "Quantile",
                objective: ObjectiveSpec::Quantile { alpha: 0.75 },
                ty: &y_reg[..train_rows],
                vy: &y_reg[train_rows..],
                is_rank: false,
            },
            ObjCase {
                label: "Poisson",
                objective: ObjectiveSpec::Poisson {
                    max_delta_step: 0.7,
                },
                ty: &y_pos[..train_rows],
                vy: &y_pos[train_rows..],
                is_rank: false,
            },
            ObjCase {
                label: "Tweedie",
                objective: ObjectiveSpec::Tweedie {
                    variance_power: 1.5,
                },
                ty: &y_pos[..train_rows],
                vy: &y_pos[train_rows..],
                is_rank: false,
            },
            ObjCase {
                label: "BinaryLogLoss",
                objective: ObjectiveSpec::BinaryLogLoss,
                ty: &y_bin[..train_rows],
                vy: &y_bin[train_rows..],
                is_rank: false,
            },
            ObjCase {
                label: "MulticlassSoftmax",
                objective: ObjectiveSpec::MulticlassSoftmax { num_classes: 4 },
                ty: &y_mc[..train_rows],
                vy: &y_mc[train_rows..],
                is_rank: false,
            },
            ObjCase {
                label: "LambdaRank",
                objective: ObjectiveSpec::LambdaRank { ndcg_truncation: 5 },
                ty: &y_rank[..train_rows],
                vy: &y_rank[train_rows..],
                is_rank: true,
            },
        ];

        for (idx, case) in all_objectives.iter().enumerate() {
            let label = case.label;
            let objective = case.objective.clone();
            let ty = case.ty;
            let vy = case.vy;
            let is_rank = case.is_rank;
            let mut cfg = BoostingConfig {
                objective: objective.clone(),
                n_estimators: 8,
                learning_rate: 0.15,
                colsample_bytree: 0.9,
                colsample_bynode: 0.9,
                early_stopping_rounds: Some(4),
                ..BoostingConfig::default()
            };
            // Exercise high-bit seed > i64::MAX for lossless 64-bit JSON round-trip.
            cfg.determinism.seed = 0xDEAD_BEEF_CAFE_0000_u64 + (idx as u64);
            cfg.determinism.deterministic = true;
            cfg.determinism.deterministic_row_block_size = 64;
            cfg.growth.min_child_samples = 4;
            cfg.growth.policy = if idx % 2 == 0 {
                TreeGrowthPolicy::LeafWise {
                    num_leaves: 7,
                    max_depth: Some(4),
                }
            } else {
                TreeGrowthPolicy::DepthWise {
                    max_depth: 3,
                    max_leaves: Some(8),
                }
            };
            cfg.regularization.reg_alpha = 0.05;
            cfg.regularization.reg_lambda = 1.5;
            cfg.regularization.path_smooth = 0.25;
            cfg.parallelism.num_threads = Some(2);
            cfg.parallelism.mode = match idx % 3 {
                0 => ParallelMode::Auto,
                1 => ParallelMode::ForceColWise,
                _ => ParallelMode::ForceRowWise,
            };
            // Exercise GOSS, monotone_constraints, and interaction_constraints on subsets.
            if matches!(objective, ObjectiveSpec::L2 | ObjectiveSpec::BinaryLogLoss) {
                cfg.goss = Some(GossConfig {
                    top_rate: 0.3,
                    other_rate: 0.2,
                });
                cfg.monotone_constraints = Some(vec![1, 0, -1, 0, 0, 0, 0, 0]);
                cfg.interaction_constraints = Some(vec![vec![0, 1, 2, 3], vec![4, 5, 6, 7]]);
            }

            let mut eval_set = EvalSet::from_row_major_f32(val_view, vy);
            if is_rank {
                eval_set = eval_set.with_groups(&rank_groups_val);
            } else if matches!(objective, ObjectiveSpec::BinaryLogLoss) {
                eval_set = eval_set.with_metric(&BinaryAuc);
            }
            let mut opts = FitOptions::new()
                .with_feature_kinds(&kinds)
                .with_eval_set(eval_set);
            if is_rank {
                opts = opts.with_groups(&rank_groups_train);
            }

            let model = GbdtBooster::new(cfg)
                .unwrap()
                .fit_block_with_pool(train_view.into(), ty, opts, &pool)
                .unwrap();

            assert!(model.best_iteration().is_some());
            assert!(model.best_score().is_some());
            assert!(!model.eval_metrics().is_empty());

            // 1. .arbor v1 binary round-trip (`0` ULP).
            let arbor_bytes = model.to_arbor_bytes();
            let from_bin = GbdtModel::from_arbor_bytes(&arbor_bytes).unwrap();
            assert_models_bit_exact(&model, &from_bin, &format!("{label} binary"));

            // TreeEnsemble::from_arbor_bytes cleanly loads the ensemble from GbdtModel .arbor bytes.
            let ens_only = TreeEnsemble::from_arbor_bytes(&arbor_bytes).unwrap();
            assert_eq!(&ens_only, model.ensemble());

            // 2. Native RFC-8259 JSON round-trip (`0` ULP).
            let json_str = model.to_json_string().unwrap();
            let from_json = GbdtModel::from_json_str(&json_str).unwrap();
            assert_models_bit_exact(&model, &from_json, &format!("{label} json"));

            // 3. Prediction 0-ULP parity across original, binary-reloaded, and JSON-reloaded models.
            let p_orig = model.predict_row_major_f32(val_view).unwrap();
            let p_bin = from_bin.predict_row_major_f32(val_view).unwrap();
            let p_json = from_json.predict_row_major_f32(val_view).unwrap();
            for (i, ((&o, &b), &j)) in p_orig.iter().zip(&p_bin).zip(&p_json).enumerate() {
                assert_eq!(o.to_bits(), b.to_bits(), "{label}: bin pred[{i}] bits");
                assert_eq!(o.to_bits(), j.to_bits(), "{label}: json pred[{i}] bits");
            }
        }

        // 4. Filesystem save_arbor/load_arbor & save_json/load_json round-trip + error rejection.
        let base_cfg = BoostingConfig {
            objective: ObjectiveSpec::L2,
            n_estimators: 4,
            ..BoostingConfig::default()
        };
        let simple_model = GbdtBooster::new(base_cfg)
            .unwrap()
            .fit_block_with_pool(
                train_view.into(),
                &y_reg[..train_rows],
                FitOptions::new().with_feature_kinds(&kinds),
                &pool,
            )
            .unwrap();
        let pid = std::process::id();
        let bin_path = std::env::temp_dir().join(format!("arborsum_m6_t20_{pid}.arbor"));
        let json_path = std::env::temp_dir().join(format!("arborsum_m6_t20_{pid}.json"));
        simple_model.save_arbor(&bin_path).unwrap();
        simple_model.save_json(&json_path).unwrap();
        let loaded_bin = GbdtModel::load_arbor(&bin_path).unwrap();
        let loaded_json = GbdtModel::load_json(&json_path).unwrap();
        let _ = std::fs::remove_file(&bin_path);
        let _ = std::fs::remove_file(&json_path);
        assert_models_bit_exact(&simple_model, &loaded_bin, "fs arbor");
        assert_models_bit_exact(&simple_model, &loaded_json, "fs json");

        // 5. Adversarial checks:
        //    - Pure TreeEnsemble .arbor bytes rejected by GbdtModel::from_arbor_bytes.
        let ens_only_bytes = simple_model.ensemble().to_arbor_bytes();
        assert!(matches!(
            GbdtModel::from_arbor_bytes(&ens_only_bytes),
            Err(ArborError::InvalidData { .. })
        ));
        //    - Bit-flip inside Section 3 fails CRC-32 gate.
        let mut full_bytes = simple_model.to_arbor_bytes();
        let flip_idx = full_bytes.len() - 12;
        full_bytes[flip_idx] ^= 0x01;
        assert!(matches!(
            GbdtModel::from_arbor_bytes(&full_bytes),
            Err(ArborError::InvalidData { .. })
        ));
        //    - Crafted Section 3 with valid CRC-32 and OOM-bomb metric count fails without OOM.
        let mut bomb_sec3 = BinaryWriter::new();
        bomb_sec3.write_u16(GBDT_SECTION_VERSION);
        write_boosting_config_binary(&mut bomb_sec3, simple_model.config());
        bomb_sec3.write_u32(simple_model.n_features() as u32);
        // Truncate right before mapper payloads with valid CRC-32:
        let bomb_bytes =
            encode_arbor_with_gbdt_section(simple_model.ensemble(), Some(bomb_sec3.as_slice()));
        assert!(matches!(
            GbdtModel::from_arbor_bytes(&bomb_bytes),
            Err(ArborError::InvalidData { .. })
        ));
        //    - Unknown Section 3 sub-version with valid CRC-32 fails cleanly.
        let mut bad_ver = encode_gbdt_section_body(&simple_model);
        bad_ver[0] = 99;
        let bad_ver_bytes = encode_arbor_with_gbdt_section(simple_model.ensemble(), Some(&bad_ver));
        assert!(matches!(
            GbdtModel::from_arbor_bytes(&bad_ver_bytes),
            Err(ArborError::InvalidData { .. })
        ));
        //    - Trailing byte inside Section 3 with valid CRC-32 fails ensure_exhausted.
        let mut trailing_sec3 = encode_gbdt_section_body(&simple_model);
        trailing_sec3.push(0xAA);
        let trailing_bytes =
            encode_arbor_with_gbdt_section(simple_model.ensemble(), Some(&trailing_sec3));
        assert!(matches!(
            GbdtModel::from_arbor_bytes(&trailing_bytes),
            Err(ArborError::InvalidData { .. })
        ));
        //    - Corrupted CRC trailer fails.
        let mut bad_crc = simple_model.to_arbor_bytes();
        let body_len = bad_crc.len() - 4;
        let wrong_crc = crc32_ieee(&bad_crc[..body_len]) ^ 0xFFFF_FFFF;
        bad_crc[body_len..].copy_from_slice(&wrong_crc.to_le_bytes());
        assert!(matches!(
            GbdtModel::from_arbor_bytes(&bad_crc),
            Err(ArborError::InvalidData { .. })
        ));
        //    - Invalid JSON format/version/metric_name rejected.
        let json_str = simple_model.to_json_string().unwrap();
        assert!(matches!(
            GbdtModel::from_json_str(&json_str.replace(GBDT_MODEL_JSON_FORMAT, "bad.format")),
            Err(ArborError::InvalidData { .. })
        ));
        assert!(matches!(
            GbdtModel::from_json_str(&json_str.replace("\"l2_mse\"", "\"not_a_real_metric\"")),
            Err(ArborError::InvalidData { .. })
        ));
    }

    // M6-T22: Bidirectional self-interop round-trip (`GbdtModel -> LightGBM .txt -> TreeEnsemble`
    // and `GbdtModel -> XGBoost .json -> TreeEnsemble`) across L2, BinaryLogLoss, Poisson, and
    // MulticlassSoftmax with numerical + categorical + NaN features.
    #[test]
    fn m6_t22_bidirectional_self_interop_lightgbm_and_xgboost_round_trip() {
        let pool = ThreadPool::new(2).unwrap();
        let ds = SyntheticDataset::generate(&SyntheticSpec {
            kind: WorkloadKind::CategoricalRich,
            scale: WorkloadScale::Smoke,
            n_rows: 600,
            n_cols: 12,
            seed: 6022,
        })
        .unwrap();

        let n_rows = ds.n_rows;
        let n_cols = ds.n_cols;
        let train_rows = 450usize;
        let test_rows = n_rows - train_rows;

        // Inject NaNs into numerical & categorical columns to verify missing-value interop parity.
        let mut features = ds.features.clone();
        for r in 0..n_rows {
            if r % 13 == 0 {
                features[r * n_cols] = f32::NAN;
            }
            if r % 17 == 0 {
                for (c, k) in ds.feature_kinds.iter().enumerate() {
                    if matches!(k, FeatureKind::Categorical { .. }) {
                        features[r * n_cols + c] = f32::NAN;
                        break;
                    }
                }
            }
        }
        let train_view =
            RowMajorView::try_new(&features[..train_rows * n_cols], train_rows, n_cols).unwrap();
        let test_view =
            RowMajorView::try_new(&features[train_rows * n_cols..], test_rows, n_cols).unwrap();
        let test_f64: Vec<f64> = features[train_rows * n_cols..]
            .iter()
            .map(|&v| f64::from(v))
            .collect();
        let test_view_f64 = RowMajorView::try_new(&test_f64, test_rows, n_cols).unwrap();

        // Synthesize targets for L2, BinaryLogLoss, Poisson, and MulticlassSoftmax (K=3).
        let y_l2: Vec<f32> = (0..n_rows)
            .map(|r| {
                let b = ds.targets[r];
                let x0 = if features[r * n_cols].is_nan() {
                    0.0
                } else {
                    features[r * n_cols]
                };
                2.5 * b + 0.4 * x0 - 1.0
            })
            .collect();
        let y_bin = ds.targets.clone();
        let y_pois: Vec<f32> = y_l2.iter().map(|&v| (v.clamp(-1.5, 1.5)).exp()).collect();
        let y_mc: Vec<f32> = (0..n_rows)
            .map(|r| {
                let v = y_l2[r];
                if v < -0.2 {
                    0.0
                } else if v < 1.2 {
                    1.0
                } else {
                    2.0
                }
            })
            .collect();

        let cases: [(&str, ObjectiveSpec, &[f32]); 4] = [
            ("L2", ObjectiveSpec::L2, &y_l2),
            ("BinaryLogLoss", ObjectiveSpec::BinaryLogLoss, &y_bin),
            (
                "Poisson",
                ObjectiveSpec::Poisson {
                    max_delta_step: 0.7,
                },
                &y_pois,
            ),
            (
                "MulticlassSoftmax",
                ObjectiveSpec::MulticlassSoftmax { num_classes: 3 },
                &y_mc,
            ),
        ];

        for (label, objective, targets) in cases {
            let mut cfg = BoostingConfig {
                objective,
                n_estimators: 10,
                learning_rate: 0.12,
                ..BoostingConfig::default()
            };
            cfg.growth.policy = TreeGrowthPolicy::LeafWise {
                num_leaves: 9,
                max_depth: Some(4),
            };
            cfg.growth.min_child_samples = 6;
            cfg.regularization.reg_lambda = 1.0;
            cfg.parallelism.num_threads = Some(2);
            cfg.determinism.deterministic = true;

            let model = GbdtBooster::new(cfg)
                .unwrap()
                .fit_block_with_pool(
                    train_view.into(),
                    &targets[..train_rows],
                    FitOptions::new().with_feature_kinds(&ds.feature_kinds),
                    &pool,
                )
                .unwrap();
            assert!(
                model.ensemble().has_categorical_splits(),
                "{label}: expected categorical splits in trained model"
            );

            // 1. LightGBM .txt export -> re-import -> 0-ULP parity on f64 test view!
            let lgb_txt = model.to_lightgbm_text().unwrap();
            let lgb_ens = TreeEnsemble::from_lightgbm_text(&lgb_txt).unwrap();
            assert_eq!(lgb_ens.n_features(), model.n_features());
            assert_eq!(lgb_ens.num_outputs(), model.num_outputs());
            assert_eq!(lgb_ens.post_transform(), model.ensemble().post_transform());

            let native_raw_f64 = model
                .ensemble()
                .predict_block(test_view_f64.into(), true, &pool)
                .unwrap();
            let lgb_raw_f64 = lgb_ens
                .predict_block(test_view_f64.into(), true, &pool)
                .unwrap();
            let native_pred_f64 = model
                .ensemble()
                .predict_block(test_view_f64.into(), false, &pool)
                .unwrap();
            let lgb_pred_f64 = lgb_ens
                .predict_block(test_view_f64.into(), false, &pool)
                .unwrap();

            for (i, (&n, &l)) in native_raw_f64.iter().zip(&lgb_raw_f64).enumerate() {
                assert_eq!(
                    n.to_bits(),
                    l.to_bits(),
                    "{label}: LightGBM .txt raw[{i}] 0-ULP mismatch: native={n:?} vs lgb={l:?}"
                );
            }
            for (i, (&n, &l)) in native_pred_f64.iter().zip(&lgb_pred_f64).enumerate() {
                assert_eq!(
                    n.to_bits(),
                    l.to_bits(),
                    "{label}: LightGBM .txt pred[{i}] 0-ULP mismatch: native={n:?} vs lgb={l:?}"
                );
            }

            // 2. XGBoost .json export -> re-import -> 0 leaf-routing mismatches on f32 test rows
            //    and tight f32-quantized prediction parity!
            let xgb_json = model.to_xgboost_json().unwrap();
            let xgb_ens = TreeEnsemble::from_xgboost_json(&xgb_json).unwrap();
            assert_eq!(xgb_ens.n_features(), model.n_features());
            assert_eq!(xgb_ens.num_outputs(), model.num_outputs());
            assert_eq!(xgb_ens.post_transform(), model.ensemble().post_transform());
            assert_eq!(xgb_ens.num_trees(), model.num_trees());

            // Verify 0 leaf-routing disagreements on every tree and every f32 test row!
            // (On f32 inputs, `<= tau_f64` converts via provably exact `f32::next_up()` to `< cond_f32`.)
            for r in 0..test_rows {
                let row = &features[(train_rows + r) * n_cols..(train_rows + r + 1) * n_cols];
                for (t_idx, (t_nat, t_xgb)) in model
                    .ensemble()
                    .flat_trees()
                    .unwrap()
                    .iter()
                    .zip(xgb_ens.flat_trees().unwrap())
                    .enumerate()
                {
                    let leaf_nat = t_nat.predict_row_f32(row).unwrap();
                    let leaf_xgb = t_xgb.predict_row_f32(row).unwrap();
                    let expected_xgb_leaf = f64::from(leaf_nat as f32);
                    assert_eq!(
                        leaf_xgb.to_bits(),
                        expected_xgb_leaf.to_bits(),
                        "{label}: XGBoost leaf routing mismatch at row {r} tree {t_idx}: nat={leaf_nat} (f32={expected_xgb_leaf}) vs xgb={leaf_xgb}"
                    );
                }
            }

            let native_pred_f32 = model
                .ensemble()
                .predict_block(test_view.into(), false, &pool)
                .unwrap();
            let xgb_pred_f32 = xgb_ens
                .predict_block(test_view.into(), false, &pool)
                .unwrap();
            let mut max_abs_diff = 0.0_f64;
            for (&n, &x_val) in native_pred_f32.iter().zip(&xgb_pred_f32) {
                let d = (n - x_val).abs();
                if d > max_abs_diff {
                    max_abs_diff = d;
                }
            }
            assert!(
                max_abs_diff <= 1e-5,
                "{label}: XGBoost .json max_abs_diff={max_abs_diff:e} exceeded 1e-5"
            );
        }
    }

    #[test]
    fn wave2b_binary_and_json_v1_backward_compat_and_v2_round_trip() {
        let n_rows = 80usize;
        let n_cols = 2usize;
        let mut x = vec![0.0_f64; n_rows * n_cols];
        let mut y_reg = vec![0.0_f64; n_rows];
        let mut y_mc = vec![0.0_f64; n_rows];
        let mut y_rank = vec![0.0_f64; n_rows];
        for r in 0..n_rows {
            let f0 = (r as f64) / (n_rows as f64) - 0.5;
            let f1 = ((r * 7) % 13) as f64 / 13.0 - 0.5;
            x[r * n_cols] = f0;
            x[r * n_cols + 1] = f1;
            y_reg[r] = 2.5 * f0 - 1.2 * f1 + 0.3;
            y_mc[r] = (r % 4) as f64;
            y_rank[r] = (r % 4) as f64;
        }
        let view = RowMajorView::try_new(&x, n_rows, n_cols).unwrap();
        let groups = vec![10_u32; n_rows / 10];

        // 1. Construct a genuine v1 binary Section 3 payload (`sec_version == 1`, omitting v2
        //    `boosting` and `grad_hess_precision` fields) and verify clean decode to Gbdt + F32.
        let base_cfg = BoostingConfig::l2()
            .with_n_estimators(4)
            .with_min_child_samples(4)
            .with_threads(1)
            .with_deterministic(true);
        let base_model = GbdtBooster::new(base_cfg)
            .unwrap()
            .fit_row_major_f64(view, &y_reg)
            .unwrap();

        let mut v3_cfg_bytes = BinaryWriter::new();
        write_boosting_config_binary(&mut v3_cfg_bytes, base_model.config());
        // Strip the trailing 3 v2/v3 bytes (`BoostingType::Gbdt` + `GradHessPrecision::F32` +
        // `MultiOutputStrategy::SeparateTrees`) to construct a genuine v1 payload.
        let v1_cfg_slice = &v3_cfg_bytes.as_slice()[..v3_cfg_bytes.as_slice().len() - 3];
        let mut v1_sec3 = BinaryWriter::new();
        v1_sec3.write_u16(GBDT_SECTION_VERSION_V1);
        v1_sec3.write_bytes(v1_cfg_slice);
        write_bin_mappers_binary(&mut v1_sec3, base_model.mappers());
        for &c in base_model.feature_importance_split() {
            v1_sec3.write_u64(c);
        }
        for &g in base_model.feature_importance_gain() {
            v1_sec3.write_f64(g);
        }
        write_metrics_binary(&mut v1_sec3, base_model.training_metrics());
        write_metrics_binary(&mut v1_sec3, base_model.eval_metrics());
        v1_sec3.write_u8(0); // best_iteration = None
        v1_sec3.write_u8(0); // best_score = None

        let v1_bytes =
            encode_arbor_with_gbdt_section(base_model.ensemble(), Some(v1_sec3.as_slice()));
        let decoded_v1 = GbdtModel::from_arbor_bytes(&v1_bytes).unwrap();
        assert_eq!(decoded_v1, base_model);
        assert_eq!(decoded_v1.config().boosting, BoostingType::Gbdt);
        assert_eq!(
            decoded_v1.config().grad_hess_precision,
            GradHessPrecision::F32
        );
        assert_eq!(
            decoded_v1.config().multi_output_strategy,
            MultiOutputStrategy::SeparateTrees
        );

        // 1b. Construct a genuine v2 binary Section 3 payload (`sec_version == 2`, stripping only
        //     the trailing v3 `MultiOutputStrategy` byte) and verify clean decode.
        let v2_cfg_slice = &v3_cfg_bytes.as_slice()[..v3_cfg_bytes.as_slice().len() - 1];
        let mut v2_sec3 = BinaryWriter::new();
        v2_sec3.write_u16(GBDT_SECTION_VERSION_V2);
        v2_sec3.write_bytes(v2_cfg_slice);
        write_bin_mappers_binary(&mut v2_sec3, base_model.mappers());
        for &c in base_model.feature_importance_split() {
            v2_sec3.write_u64(c);
        }
        for &g in base_model.feature_importance_gain() {
            v2_sec3.write_f64(g);
        }
        write_metrics_binary(&mut v2_sec3, base_model.training_metrics());
        write_metrics_binary(&mut v2_sec3, base_model.eval_metrics());
        v2_sec3.write_u8(0);
        v2_sec3.write_u8(0);
        let v2_bytes =
            encode_arbor_with_gbdt_section(base_model.ensemble(), Some(v2_sec3.as_slice()));
        let decoded_v2 = GbdtModel::from_arbor_bytes(&v2_bytes).unwrap();
        assert_eq!(decoded_v2, base_model);

        // 2. Construct genuine v1 and v2 JSON payloads and verify backward-compatible decode.
        let v3_json = base_model.to_json_string().unwrap();
        let v2_json = v3_json
            .replacen("\"version\":3,", "\"version\":2,", 1)
            .replace(",\"multi_output_strategy\":\"separate_trees\"", "");
        let decoded_v2_json = GbdtModel::from_json_str(&v2_json).unwrap();
        assert_eq!(decoded_v2_json, base_model);

        let v1_json = v2_json
            .replacen("\"version\":2,", "\"version\":1,", 1)
            .replace(",\"boosting\":{\"kind\":\"gbdt\"}", "")
            .replace(",\"grad_hess_precision\":\"f32\"", "");
        let decoded_v1_json = GbdtModel::from_json_str(&v1_json).unwrap();
        assert_eq!(decoded_v1_json, base_model);

        // Reject invalid `grad_hess_precision`, `boosting.kind`, `multi_output_strategy`,
        // negative `rtol`, and unsupported `version: 4` in JSON.
        assert!(matches!(
            GbdtModel::from_json_str(&v3_json.replace("\"f32\"", "\"bf16\"")),
            Err(ArborError::InvalidData { .. })
        ));
        assert!(matches!(
            GbdtModel::from_json_str(&v3_json.replace("\"kind\":\"gbdt\"", "\"kind\":\"unknown\"")),
            Err(ArborError::InvalidData { .. })
        ));
        assert!(matches!(
            GbdtModel::from_json_str(
                &v3_json.replace("\"separate_trees\"", "\"unknown_strategy\"")
            ),
            Err(ArborError::InvalidData { .. })
        ));
        assert!(matches!(
            GbdtModel::from_json_str(&v3_json.replace(
                "\"grad_hess_precision\":\"f32\"",
                "\"grad_hess_precision\":\"f32\",\"rtol\":-0.1"
            )),
            Err(ArborError::InvalidData { .. })
        ));
        assert!(matches!(
            GbdtModel::from_json_str(&v3_json.replacen("\"version\":3,", "\"version\":4,", 1)),
            Err(ArborError::InvalidData { .. })
        ));

        // 3. Full v2 binary + JSON 0-ULP round-trip across F64, Mape, MulticlassOva, XeNdcg
        //    (None & Some), Rf, and Dart (with drop_seed & max_drop = None).
        type RoundTripCase<'a> = (BoostingConfig, &'a [f64], Option<&'a [u32]>);
        let configs: Vec<RoundTripCase<'_>> = vec![
            (
                BoostingConfig::mape()
                    .with_n_estimators(4)
                    .with_min_child_samples(4)
                    .with_grad_hess_precision(GradHessPrecision::F64)
                    .with_threads(1),
                &y_reg,
                None,
            ),
            (
                BoostingConfig::multiclass_ova(4)
                    .with_n_estimators(4)
                    .with_min_child_samples(4)
                    .with_grad_hess_precision(GradHessPrecision::F64)
                    .with_threads(1),
                &y_mc,
                None,
            ),
            (
                BoostingConfig::xendcg()
                    .with_n_estimators(3)
                    .with_min_child_samples(4)
                    .with_threads(1),
                &y_rank,
                Some(&groups),
            ),
            (
                BoostingConfig::xendcg_at(5)
                    .with_n_estimators(3)
                    .with_min_child_samples(4)
                    .with_grad_hess_precision(GradHessPrecision::F64)
                    .with_threads(1),
                &y_rank,
                Some(&groups),
            ),
            (
                BoostingConfig::l2()
                    .with_rf()
                    .with_subsample(0.75)
                    .with_n_estimators(4)
                    .with_min_child_samples(4)
                    .with_threads(1),
                &y_reg,
                None,
            ),
            (
                BoostingConfig::l2()
                    .with_dart(
                        DartConfig::new()
                            .with_drop_rate(0.3)
                            .with_max_drop(None)
                            .with_skip_drop(0.0)
                            .with_uniform_drop(true)
                            .with_xgboost_dart_mode(true)
                            .with_drop_seed(Some(0xDEAD_BEEF_CAFE_BABE)),
                    )
                    .with_n_estimators(5)
                    .with_min_child_samples(4)
                    .with_grad_hess_precision(GradHessPrecision::F64)
                    .with_threads(1),
                &y_reg,
                None,
            ),
        ];

        for (cfg, y_slice, grps) in configs {
            let mut opts = FitOptions::new();
            if let Some(g) = grps {
                opts = opts.with_groups(g);
            }
            let model = GbdtBooster::new(cfg)
                .unwrap()
                .fit_row_major_f64_with_options(view, y_slice, opts)
                .unwrap();
            let bin = model.to_arbor_bytes();
            let from_bin = GbdtModel::from_arbor_bytes(&bin).unwrap();
            assert_eq!(from_bin, model);

            let js = model.to_json_string().unwrap();
            let from_js = GbdtModel::from_json_str(&js).unwrap();
            assert_eq!(from_js, model);
        }
    }
}
