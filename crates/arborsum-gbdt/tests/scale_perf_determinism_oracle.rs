//! Independent-oracle and `0`-ULP `1T == 2T == 4T == 14T` determinism tests covering:
//! 1. `O(m)` `select_nth_unstable_by` quantile/median leaf-renewal fast path vs. an independent
//!    naive full-sort + coalesce reference oracle across adversarial duplicate, tie, subnormal,
//!    `±0.0`, and extreme-scale (`1e-50..1e13`) vectors;
//! 2. Covertype-like `54`-column (`10` dense + `44` one-hot binary EFB `SparseU8` + `DenseU8`
//!    bundles) `K = 7` `MulticlassSoftmax` `Auto`/`ColWise` dispatch, memory estimation, and
//!    `0`-ULP `1T..14T` determinism;
//! 3. Wide `P = 64` paged reservoir Pass-1/Pass-2 format & thread invariance (`RowMajor ==
//!    ColMajor == Csr`, `1T == 4T == 14T`) and `L2` `0`-ULP `1T..14T` determinism; and
//! 4. Parallel zero-allocation terminal-leaf renewal for `Quantile(0.9)`, `L1`, and `Mape`
//!    (including multi-wave `> 64` leaves, `reg_alpha > 0.0`, `path_smooth`, monotone constraints,
//!    subsampling, and extreme target scales).

use arborsum_core::binning::ReservoirSampler;
use arborsum_core::config::{
    BinningConfig, BoostingConfig, DeterminismConfig, ObjectiveSpec, ParallelMode,
};
use arborsum_core::dataset::{ColMajorView, CsrView, QuantizedDataset, RowMajorView};
use arborsum_core::kernels::{QuantileRenewalParams, solve_regularized_weighted_quantile_in_place};
use arborsum_core::parallel::ThreadPool;
use arborsum_core::rng::Xoshiro256PlusPlus;
use arborsum_core::types::FeatureKind;
use arborsum_gbdt::{
    FitOptions, GbdtBooster, GbdtModel, GbdtWorkspace, estimate_quantized_training_memory,
};

fn assert_bits_eq(a: &[f64], b: &[f64], ctx: &str) {
    assert_eq!(a.len(), b.len(), "{ctx}: slice length mismatch");
    for (i, (&x, &y)) in a.iter().zip(b.iter()).enumerate() {
        assert_eq!(
            x.to_bits(),
            y.to_bits(),
            "{ctx}: 0-ULP mismatch at index {i}: {x} ({:#x}) vs {y} ({:#x})",
            x.to_bits(),
            y.to_bits()
        );
    }
}

/// Independent brute-force full-sort + coalesce reference oracle for unregularized (`reg_alpha = 0`,
/// `reg_lambda = 0`) weighted quantile renewal with box/step clamping.
///
/// Shares zero helper functions with `solve_regularized_weighted_quantile_in_place`.
fn independent_full_sort_quantile_oracle(
    raw_pairs: &[(f64, f64)],
    loss_scale: f64,
    alpha: f64,
    max_delta_step: Option<f64>,
    min_bound: f64,
    max_bound: f64,
) -> f64 {
    let mut active: Vec<(f64, f64)> = Vec::new();
    let mut sum_w = 0.0_f64;
    for &(r, w) in raw_pairs {
        if w > 0.0 {
            let rc = if r == 0.0 { 0.0 } else { r };
            active.push((rc, loss_scale * w));
            sum_w += w;
        }
    }
    let finalize = |w_raw: f64| -> f64 {
        let clamped = match max_delta_step {
            Some(m) => w_raw.clamp(-m, m),
            None => w_raw,
        };
        let boxed = clamped.clamp(min_bound, max_bound);
        if boxed == 0.0 { 0.0 } else { boxed }
    };
    if active.is_empty() || sum_w == 0.0 {
        return finalize(0.0);
    }

    active.sort_by(|a, b| a.0.total_cmp(&b.0).then_with(|| a.1.total_cmp(&b.1)));
    let mut coalesced: Vec<(f64, f64)> = Vec::with_capacity(active.len());
    for (x, jump) in active {
        if let Some(last) = coalesced.last_mut()
            && last.0 == x
        {
            last.1 += jump;
        } else {
            coalesced.push((x, jump));
        }
    }

    let threshold = loss_scale * alpha * sum_w;
    let tie_tol = 1e-12 * threshold;
    let mut s_prev = 0.0_f64;
    let mut sol = coalesced[coalesced.len() - 1].0;
    for k in 0..coalesced.len() {
        let (x_k, jump_k) = coalesced[k];
        let s_after = s_prev + jump_k;
        if (s_after - threshold).abs() <= tie_tol && k + 1 < coalesced.len() {
            let x_next = coalesced[k + 1].0;
            sol = (1.0 - alpha) * x_k + alpha * x_next;
            break;
        }
        if s_after >= threshold {
            sol = x_k;
            break;
        }
        s_prev = s_after;
    }
    finalize(sol)
}

#[test]
fn quantile_o_n_selection_matches_independent_full_sort_oracle_zero_ulp() {
    let mut rng = Xoshiro256PlusPlus::from_seed(0x09A1_711E_0001);
    let scales = [1e-50_f64, 1e-9, 1.0, 1e8, 1e13];
    let alphas = [0.05_f64, 0.1, 0.25, 0.5, 0.75, 0.9, 0.95, 0.137];
    let sizes = [1usize, 2, 3, 4, 7, 8, 10, 16, 17, 20, 31, 53, 64, 100];
    let weight_modes = [1.0_f64, 0.5, 2.0, 1024.0, 0.3];

    // 1. Randomized + heavy-duplicate + tie + scale sweep.
    for &scale in &scales {
        for &n in &sizes {
            for &alpha in &alphas {
                for &w_val in &weight_modes {
                    for &loss_scale in &[1.0_f64, 2.0] {
                        // Mix continuous, quantized duplicate plateaus, ±0.0, and zero-weight slots.
                        let mut pairs = Vec::with_capacity(n + 2);
                        let bucket_mod = (n / 3).max(1);
                        for i in 0..n {
                            let r = match i % 5 {
                                0 => -0.0,
                                1 => 0.0,
                                2 => ((rng.next_u64() as usize % bucket_mod) as f64 - 2.0) * scale,
                                _ => (rng.next_f64() * 8.0 - 4.0) * scale,
                            };
                            let w = if i % 11 == 3 { 0.0 } else { w_val };
                            pairs.push((r, w));
                        }

                        let params = QuantileRenewalParams {
                            loss_scale,
                            alpha,
                            leaf_sample_count: n,
                            reg_alpha: 0.0,
                            reg_lambda: 0.0,
                            path_smooth: 0.0,
                            parent_weight: None,
                            max_delta_step: Some(2.5 * scale),
                            min_bound: -3.0 * scale,
                            max_bound: 3.0 * scale,
                        };
                        let expected = independent_full_sort_quantile_oracle(
                            &pairs,
                            loss_scale,
                            alpha,
                            params.max_delta_step,
                            params.min_bound,
                            params.max_bound,
                        );
                        let mut work = pairs.clone();
                        let actual =
                            solve_regularized_weighted_quantile_in_place(&mut work, n, params)
                                .unwrap();
                        assert_eq!(
                            actual.to_bits(),
                            expected.to_bits(),
                            "0-ULP mismatch (scale={scale:e}, n={n}, alpha={alpha}, w={w_val}, c={loss_scale}): actual={actual} vs expected={expected}"
                        );
                    }
                }
            }
        }
    }

    // 2. Explicit adversarial subnormal & duplicate-boundary tie vectors.
    let sub1 = f64::from_bits(1);
    let sub2 = f64::from_bits(2);
    let sub9 = f64::from_bits(9);
    let explicit_vectors: &[&[f64]] = &[
        &[-0.0, 0.0, -0.0, 0.0],
        &[sub9, sub1, -0.0, -sub2, sub1, sub2],
        &[1.0, 2.0, 2.0, 5.0],
        &[2.0, 2.0, 4.0, 5.0],
        &[1.0, 2.0, 4.0, 4.0],
        &[7.0, 7.0, 7.0, 7.0, 7.0],
    ];
    for (v_idx, &vec_r) in explicit_vectors.iter().enumerate() {
        for &alpha in &[0.25_f64, 0.5, 0.75, 0.9] {
            let pairs: Vec<(f64, f64)> = vec_r.iter().map(|&r| (r, 1.0)).collect();
            let params = QuantileRenewalParams::unregularized(1.0, alpha);
            let expected = independent_full_sort_quantile_oracle(
                &pairs,
                1.0,
                alpha,
                None,
                f64::NEG_INFINITY,
                f64::INFINITY,
            );
            let mut work = pairs.clone();
            let actual =
                solve_regularized_weighted_quantile_in_place(&mut work, pairs.len(), params)
                    .unwrap();
            assert_eq!(
                actual.to_bits(),
                expected.to_bits(),
                "adversarial vector {v_idx} alpha={alpha}: {actual} vs {expected}"
            );
        }
    }
}

#[test]
fn covertype_like_54col_44binary_efb_multiclass_k7_zero_ulp_1t_to_14t() {
    // Mirrors Covertype schema geometry: 5_000 rows (>= ROW_WISE_AUTO_MIN_ROWS = 4_096),
    // 10 dense continuous columns + 4 mutually-exclusive wilderness binary one-hots +
    // 40 mutually-exclusive soil-type binary one-hots = 54 features, K = 7 MulticlassSoftmax.
    let n_rows = 5_000usize;
    let n_cols = 54usize;
    let mut rng = Xoshiro256PlusPlus::from_seed(0xC07E_779E_5407);
    let mut x = vec![0.0_f32; n_rows * n_cols];
    let mut y = vec![0.0_f32; n_rows];

    for r in 0..n_rows {
        let row = &mut x[r * n_cols..(r + 1) * n_cols];
        let mut score = 0.0_f64;
        for (c, slot) in row.iter_mut().take(10).enumerate() {
            let v = (rng.next_f64() * 10.0 - 5.0) as f32;
            *slot = v;
            score += f64::from(v) * ((c as f64) * 0.12 - 0.4);
        }
        let wild = (rng.next_u64() % 4) as usize;
        row[10 + wild] = 1.0;
        let soil = (rng.next_u64() % 40) as usize;
        row[14 + soil] = 1.0;
        score += (wild as f64) * 0.7 + ((soil % 7) as f64) * 0.45;
        let cls = (score.rem_euclid(7.0).floor() as u32).min(6);
        y[r] = cls as f32;
    }

    let view = RowMajorView::try_new(&x, n_rows, n_cols).unwrap();
    let kinds = vec![FeatureKind::Numerical; n_cols];
    let det = DeterminismConfig {
        seed: 2026,
        deterministic: true,
        deterministic_row_block_size: 1024,
    };

    let pool1 = ThreadPool::new(1).unwrap();
    let pool2 = ThreadPool::new(2).unwrap();
    let pool4 = ThreadPool::new(4).unwrap();
    let pool14 = ThreadPool::new(14).unwrap();
    let pools = [(1usize, &pool1), (2, &pool2), (4, &pool4), (14, &pool14)];

    let (qds, mappers) = QuantizedDataset::from_row_major_f32(
        view,
        &kinds,
        &BinningConfig::default(),
        &det,
        &pool14,
    )
    .unwrap();
    assert!(
        qds.num_bundles() >= 2 && qds.execution_groups().len() <= 20,
        "expected EFB to bundle 44 one-hot columns into <= 20 execution groups, got bundles={} groups={}",
        qds.num_bundles(),
        qds.execution_groups().len()
    );

    // `ParallelMode::Auto` must NOT materialize dead `RowMajorMultiValBin` on 54 logical features!
    for deterministic in [true, false] {
        let mut cfg_check = BoostingConfig::multiclass(7)
            .with_n_estimators(3)
            .with_threads(14)
            .with_parallel_mode(ParallelMode::Auto)
            .with_deterministic(deterministic);
        cfg_check.determinism.seed = 2026;
        let ws = GbdtWorkspace::try_new(&cfg_check, &qds, &mappers, &pool14).unwrap();
        assert!(
            !ws.has_row_major_bin(),
            "Auto (det={deterministic}) must not materialize dead RowMajorMultiValBin on 54-col EFB dataset"
        );
        let mem = estimate_quantized_training_memory(&qds, &cfg_check).unwrap();
        assert_eq!(mem.row_major_bin_bytes, 0);
    }

    let mut auto_1t_preds: Option<Vec<f64>> = None;
    let mut col_1t_preds: Option<Vec<f64>> = None;

    for mode in [
        ParallelMode::Auto,
        ParallelMode::ForceColWise,
        ParallelMode::ForceRowWise,
    ] {
        let mut ref_model: Option<GbdtModel> = None;
        let mut ref_preds: Option<Vec<f64>> = None;

        for &(nt, pool) in &pools {
            let mut cfg = BoostingConfig::multiclass(7)
                .with_n_estimators(4)
                .with_learning_rate(0.15)
                .with_leaf_wise(23, Some(6))
                .with_min_child_samples(20)
                .with_reg_lambda(1.0)
                .with_threads(nt)
                .with_parallel_mode(mode)
                .with_deterministic(true);
            cfg.determinism = det;

            let model = GbdtBooster::new(cfg)
                .unwrap()
                .fit_quantized_with_pool(&qds, &mappers, &y, FitOptions::default(), pool)
                .unwrap();
            let preds = model.predict_row_major_f32(view).unwrap();

            if let (Some(m0), Some(p0)) = (&ref_model, &ref_preds) {
                assert_eq!(
                    m0.ensemble(),
                    model.ensemble(),
                    "Covertype-like K=7 {mode:?}: 1T != {nt}T ensemble"
                );
                assert_bits_eq(
                    p0,
                    &preds,
                    &format!("Covertype-like K=7 {mode:?}: 1T vs {nt}T preds"),
                );
            } else {
                if mode == ParallelMode::Auto {
                    auto_1t_preds = Some(preds.clone());
                } else if mode == ParallelMode::ForceColWise {
                    col_1t_preds = Some(preds.clone());
                }
                ref_model = Some(model);
                ref_preds = Some(preds);
            }
        }
    }

    // `auto_row_wise_family == false` invariant: `Auto` must match `ForceColWise` to 0 ULPs!
    assert_bits_eq(
        auto_1t_preds.as_ref().unwrap(),
        col_1t_preds.as_ref().unwrap(),
        "Covertype-like K=7: Auto vs ForceColWise 0-ULP family parity",
    );

    // Same-thread-count determinism under `deterministic = false` (`14T` run A == `14T` run B).
    let mut cfg_nondet = BoostingConfig::multiclass(7)
        .with_n_estimators(4)
        .with_learning_rate(0.15)
        .with_leaf_wise(23, Some(6))
        .with_min_child_samples(20)
        .with_threads(14)
        .with_deterministic(false)
        .with_seed(2026);
    cfg_nondet.determinism.deterministic_row_block_size = 1024;
    let nd_a = GbdtBooster::new(cfg_nondet.clone())
        .unwrap()
        .fit_quantized_with_pool(&qds, &mappers, &y, FitOptions::default(), &pool14)
        .unwrap();
    let nd_b = GbdtBooster::new(cfg_nondet)
        .unwrap()
        .fit_quantized_with_pool(&qds, &mappers, &y, FitOptions::default(), &pool14)
        .unwrap();
    assert_eq!(nd_a.ensemble(), nd_b.ensemble());
}

#[test]
fn two_stripe_70k_rows_col_wise_det_1t_to_14t_and_unbundled_vs_lossless_efb_zero_ulp() {
    // Directly exercises `build_two_stripe_col_wise` (`leaf_rows >= 65_536` and
    // `bytes_per_slot_raw <= 131_072`) under `deterministic = true` on a 70_000 x 54
    // Covertype-like schema (10 dense continuous + 44 mutually-exclusive binary one-hots),
    // verifying BOTH `0`-ULP `1T == 4T == 14T` AND `0`-ULP `Unbundled == Lossless EFB` across
    // `ParallelMode::Auto` and `ParallelMode::ForceColWise`.
    let n_rows = 70_000usize;
    let n_cols = 54usize;
    let mut rng = Xoshiro256PlusPlus::from_seed(0x7000_5400_257E);
    let mut x = vec![0.0_f32; n_rows * n_cols];
    let mut y = vec![0.0_f32; n_rows];

    for r in 0..n_rows {
        let row = &mut x[r * n_cols..(r + 1) * n_cols];
        let mut s = 0.0_f64;
        for (c, slot) in row.iter_mut().take(10).enumerate() {
            let v = (rng.next_f64() * 8.0 - 4.0) as f32;
            *slot = v;
            s += f64::from(v) * ((c as f64) * 0.15 - 0.5);
        }
        let wild = (rng.next_u64() % 4) as usize;
        row[10 + wild] = 1.0;
        let soil = (rng.next_u64() % 40) as usize;
        row[14 + soil] = 1.0;
        s += (wild as f64) * 0.9 - ((soil % 5) as f64) * 0.35;
        y[r] = s as f32;
    }

    let view = RowMajorView::try_new(&x, n_rows, n_cols).unwrap();
    let eval_view = RowMajorView::try_new(&x[..512 * n_cols], 512, n_cols).unwrap();
    let kinds = vec![FeatureKind::Numerical; n_cols];
    let det = DeterminismConfig {
        seed: 2026,
        deterministic: true,
        deterministic_row_block_size: 2048,
    };

    let pool1 = ThreadPool::new(1).unwrap();
    let pool4 = ThreadPool::new(4).unwrap();
    let pool14 = ThreadPool::new(14).unwrap();
    let pools = [(1usize, &pool1), (4, &pool4), (14, &pool14)];

    let mut bin_lossless_efb = BinningConfig::new();
    bin_lossless_efb.enable_efb = true;
    bin_lossless_efb.max_efb_conflict_rate = 0.0;

    let mut bin_unbundled = BinningConfig::new();
    bin_unbundled.enable_efb = false;

    let (qds_efb, mappers_efb) =
        QuantizedDataset::from_row_major_f32(view, &kinds, &bin_lossless_efb, &det, &pool14)
            .unwrap();
    let (qds_unb, mappers_unb) =
        QuantizedDataset::from_row_major_f32(view, &kinds, &bin_unbundled, &det, &pool14).unwrap();
    assert!(qds_efb.num_bundles() >= 2 && qds_efb.execution_groups().len() <= 20);
    assert_eq!(qds_unb.num_bundles(), 0);
    assert_eq!(qds_unb.execution_groups().len(), n_cols);

    let mut ref_ensemble: Option<GbdtModel> = None;
    let mut ref_preds: Option<Vec<f64>> = None;

    for (label, qds, mappers) in [
        ("lossless-efb", &qds_efb, &mappers_efb),
        ("unbundled", &qds_unb, &mappers_unb),
    ] {
        for mode in [ParallelMode::Auto, ParallelMode::ForceColWise] {
            for &(nt, pool) in &pools {
                let mut cfg = BoostingConfig::l2()
                    .with_n_estimators(2)
                    .with_learning_rate(0.1)
                    .with_leaf_wise(15, Some(5))
                    .with_min_child_samples(20)
                    .with_threads(nt)
                    .with_parallel_mode(mode)
                    .with_deterministic(true);
                cfg.determinism = det;

                let model = GbdtBooster::new(cfg)
                    .unwrap()
                    .fit_quantized_with_pool(qds, mappers, &y, FitOptions::default(), pool)
                    .unwrap();
                let preds = model.predict_row_major_f32(eval_view).unwrap();

                if let (Some(m0), Some(p0)) = (&ref_ensemble, &ref_preds) {
                    assert_eq!(
                        m0.ensemble(),
                        model.ensemble(),
                        "70k 2-stripe ({label}, {mode:?}, {nt}T): ensemble diverged from 1T lossless-efb"
                    );
                    assert_bits_eq(
                        p0,
                        &preds,
                        &format!("70k 2-stripe ({label}, {mode:?}, {nt}T): preds 0-ULP"),
                    );
                } else {
                    ref_ensemble = Some(model);
                    ref_preds = Some(preds);
                }
            }
        }
    }
}

#[test]
fn wide_64col_paged_reservoir_formats_and_l2_zero_ulp_1t_to_14t() {
    // 1. Force `ReservoirSampler::is_sparse_storage() == true` (`subsample_for_bin = 70_000`,
    //    `70_000 * 64 = 4,480,000 > MAX_DENSE_RESERVOIR_CELLS = 4,194,304`) across both dense
    //    (>50% non-zero -> Dense pages) and sparse (<50% non-zero -> Sparse pages + Algorithm R
    //    compaction) streams, verifying `RowMajor == ColMajor == Csr` and `1T == 14T`.
    let n_cols = 64usize;
    let n_rows = 1_200usize;
    let mut rng = Xoshiro256PlusPlus::from_seed(0x64C0_1122_3344);
    let kinds: Vec<FeatureKind> = (0..n_cols)
        .map(|c| {
            if c % 16 == 15 {
                FeatureKind::Categorical { cardinality: 16 }
            } else {
                FeatureKind::Numerical
            }
        })
        .collect();

    let pool1 = ThreadPool::new(1).unwrap();
    let pool4 = ThreadPool::new(4).unwrap();
    let pool14 = ThreadPool::new(14).unwrap();

    for sparse_data in [false, true] {
        let mut x_rm = vec![0.0_f32; n_rows * n_cols];
        let mut x_cm = vec![0.0_f32; n_rows * n_cols];
        let mut indptr = Vec::with_capacity(n_rows + 1);
        let mut indices = Vec::new();
        let mut values = Vec::new();
        indptr.push(0);

        for r in 0..n_rows {
            for c in 0..n_cols {
                let v = match kinds[c] {
                    FeatureKind::Categorical { cardinality } => {
                        if sparse_data && (r + c) % 5 != 0 {
                            0.0
                        } else if (r + c) % 31 == 0 {
                            -1.0
                        } else {
                            (rng.next_u64() % u64::from(cardinality)) as f32
                        }
                    }
                    FeatureKind::Numerical => {
                        if sparse_data && (r * 7 + c) % 6 != 0 {
                            0.0
                        } else if (r + c) % 29 == 0 {
                            f32::NAN
                        } else if (r + c) % 19 == 0 {
                            -0.0
                        } else {
                            ((rng.next_f64() - 0.5) * 20.0) as f32
                        }
                    }
                };
                x_rm[r * n_cols + c] = v;
                x_cm[c * n_rows + r] = v;
                if v.is_nan() || v != 0.0 {
                    indices.push(c as u32);
                    values.push(v);
                }
            }
            indptr.push(values.len());
        }

        let binning = BinningConfig {
            subsample_for_bin: 70_000,
            ..BinningConfig::default()
        };
        let mut s_rm_1 = ReservoirSampler::try_new(kinds.clone(), binning, 99).unwrap();
        assert!(s_rm_1.is_sparse_storage());
        // Push in multi-chunk strips to exercise page growth & multi-block updates.
        s_rm_1
            .push_row_major_f32(&x_rm[..500 * n_cols], 500, n_cols, &pool1)
            .unwrap();
        s_rm_1
            .push_row_major_f32(&x_rm[500 * n_cols..], n_rows - 500, n_cols, &pool1)
            .unwrap();
        let m_rm_1 = s_rm_1.finish(&pool1).unwrap();

        let mut s_rm_14 = ReservoirSampler::try_new(kinds.clone(), binning, 99).unwrap();
        s_rm_14
            .push_row_major_f32(&x_rm, n_rows, n_cols, &pool14)
            .unwrap();
        let m_rm_14 = s_rm_14.finish(&pool14).unwrap();
        assert_eq!(m_rm_1, m_rm_14, "sparse_data={sparse_data}: RM 1T != 14T");

        let mut s_cm_14 = ReservoirSampler::try_new(kinds.clone(), binning, 99).unwrap();
        s_cm_14
            .push_col_major_f32(&x_cm, n_rows, n_cols, &pool14)
            .unwrap();
        let m_cm_14 = s_cm_14.finish(&pool14).unwrap();
        assert_eq!(m_rm_1, m_cm_14, "sparse_data={sparse_data}: RM != CM");

        let mut s_csr_14 = ReservoirSampler::try_new(kinds.clone(), binning, 99).unwrap();
        s_csr_14
            .push_csr_f32(n_rows, n_cols, &indptr, &indices, &values, &pool14)
            .unwrap();
        let m_csr_14 = s_csr_14.finish(&pool14).unwrap();
        assert_eq!(m_rm_1, m_csr_14, "sparse_data={sparse_data}: RM != CSR");

        // Full 2-pass QuantizedDataset equivalence across RowMajor, ColMajor, and Csr (`1T == 14T`).
        let det = DeterminismConfig {
            seed: 99,
            deterministic: true,
            deterministic_row_block_size: 256,
        };
        let rm_view = RowMajorView::try_new(&x_rm, n_rows, n_cols).unwrap();
        let cm_view = ColMajorView::try_new(&x_cm, n_rows, n_cols).unwrap();
        let csr_view = CsrView::try_new(n_rows, n_cols, &indptr, &indices, &values).unwrap();
        let (ds_rm_1, map_1) =
            QuantizedDataset::from_row_major_f32(rm_view, &kinds, &binning, &det, &pool1).unwrap();
        let (ds_rm_14, map_14) =
            QuantizedDataset::from_row_major_f32(rm_view, &kinds, &binning, &det, &pool14).unwrap();
        let (ds_cm_14, map_cm) =
            QuantizedDataset::from_col_major_f32(cm_view, &kinds, &binning, &det, &pool14).unwrap();
        let (ds_csr_14, map_csr) =
            QuantizedDataset::from_csr_f32(csr_view, &kinds, &binning, &det, &pool14).unwrap();
        assert_eq!(map_1, map_14);
        assert_eq!(map_1, map_cm);
        assert_eq!(map_1, map_csr);
        assert_eq!(ds_rm_1.columns(), ds_rm_14.columns());
        assert_eq!(ds_rm_1.columns(), ds_cm_14.columns());
        assert_eq!(ds_rm_1.columns(), ds_csr_14.columns());
    }

    // 2. Also verify Algorithm R overwrite + tombstone compaction when `subsample_for_bin` is
    //    smaller than `n_rows` in `SparseRow` mode (tested via small dense -> CSR transition).
    let small_bin = BinningConfig {
        subsample_for_bin: 128,
        ..BinningConfig::default()
    };
    let mut x_dense = vec![0.0_f32; 900 * n_cols];
    let mut y_l2 = vec![0.0_f32; 900];
    for r in 0..900 {
        let mut s = 0.0_f64;
        for c in 0..n_cols {
            let v = match kinds[c] {
                FeatureKind::Categorical { cardinality } => {
                    (rng.next_u64() % u64::from(cardinality)) as f32
                }
                FeatureKind::Numerical => (rng.next_f64() * 4.0 - 2.0) as f32,
            };
            x_dense[r * n_cols + c] = v;
            s += f64::from(v) * if c % 2 == 0 { 0.25 } else { -0.2 };
        }
        y_l2[r] = s as f32;
    }
    let rm_view = RowMajorView::try_new(&x_dense, 900, n_cols).unwrap();
    let det = DeterminismConfig {
        seed: 5150,
        deterministic: true,
        deterministic_row_block_size: 256,
    };
    let (qds, mappers) =
        QuantizedDataset::from_row_major_f32(rm_view, &kinds, &small_bin, &det, &pool14).unwrap();

    let mut ref_preds: Option<Vec<f64>> = None;
    for (nt, pool) in [(1usize, &pool1), (4, &pool4), (14, &pool14)] {
        let mut cfg = BoostingConfig::l2()
            .with_n_estimators(8)
            .with_learning_rate(0.12)
            .with_leaf_wise(31, None)
            .with_min_child_samples(10)
            .with_threads(nt)
            .with_deterministic(true);
        cfg.determinism = det;
        let model = GbdtBooster::new(cfg)
            .unwrap()
            .fit_quantized_with_pool(&qds, &mappers, &y_l2, FitOptions::default(), pool)
            .unwrap();
        let preds = model.predict_row_major_f32(rm_view).unwrap();
        if let Some(p0) = &ref_preds {
            assert_bits_eq(p0, &preds, &format!("P=64 L2 1T vs {nt}T preds"));
        } else {
            ref_preds = Some(preds);
        }
    }
}

#[test]
fn quantile_and_l1_parallel_leaf_renewal_zero_ulp_1t_to_14t_across_scales() {
    // `n_rows = 3_200 >= 1_024`, `n_cols = 8` (California Housing width): exercises parallel
    // zero-allocation terminal-leaf renewal across single-wave (`31` leaves), multi-wave
    // (`75 > 64` leaves), `reg_alpha > 0.0`, `subsample < 1.0`, `path_smooth` + monotone
    // parent-first renewal, and extreme target scales (`1e-12`, `1.0`, `1e9`).
    let n_rows = 3_200usize;
    let n_cols = 8usize;
    let mut rng = Xoshiro256PlusPlus::from_seed(0xCA11_0900_2026);
    let mut x = vec![0.0_f32; n_rows * n_cols];
    let mut base_y = vec![0.0_f64; n_rows];

    for r in 0..n_rows {
        let mut s = 0.0_f64;
        for c in 0..n_cols {
            let v = (rng.next_f64() * 6.0 - 3.0) as f32;
            x[r * n_cols + c] = v;
            let coef = if c == 0 {
                0.8
            } else if c == 1 {
                -0.6
            } else {
                0.25
            };
            s += f64::from(v) * coef;
        }
        // Asymmetric skew + quantized ties so 0.9 quantile differs non-trivially from median.
        let noise = ((r % 17) as f64 - 5.0) * 0.15;
        base_y[r] = s + noise;
    }

    let view = RowMajorView::try_new(&x, n_rows, n_cols).unwrap();
    let kinds = vec![FeatureKind::Numerical; n_cols];
    let det = DeterminismConfig {
        seed: 9090,
        deterministic: true,
        deterministic_row_block_size: 512,
    };

    let pool1 = ThreadPool::new(1).unwrap();
    let pool2 = ThreadPool::new(2).unwrap();
    let pool4 = ThreadPool::new(4).unwrap();
    let pool14 = ThreadPool::new(14).unwrap();
    let pools = [(1usize, &pool1), (2, &pool2), (4, &pool4), (14, &pool14)];

    let (qds, mappers) = QuantizedDataset::from_row_major_f32(
        view,
        &kinds,
        &BinningConfig::default(),
        &det,
        &pool14,
    )
    .unwrap();

    // Case A: Unweighted Quantile(0.9) (31 leaves & 75 leaves > 64 multi-wave) + L1 + Mape across scales.
    for &(label, obj, num_leaves, reg_alpha, subsample, scale) in &[
        (
            "q90-31leaves-scale1",
            ObjectiveSpec::Quantile { alpha: 0.9 },
            31u32,
            0.0_f64,
            1.0_f64,
            1.0_f64,
        ),
        (
            "q90-75leaves-multiwave",
            ObjectiveSpec::Quantile { alpha: 0.9 },
            75u32,
            0.0_f64,
            1.0_f64,
            1.0_f64,
        ),
        (
            "q90-reg_alpha-multiwave",
            ObjectiveSpec::Quantile { alpha: 0.9 },
            31u32,
            0.5_f64,
            1.0_f64,
            1.0_f64,
        ),
        (
            "q10-subsample-scale1e9",
            ObjectiveSpec::Quantile { alpha: 0.1 },
            31u32,
            0.0_f64,
            0.8_f64,
            1e9_f64,
        ),
        (
            "l1-scale1e-12",
            ObjectiveSpec::L1,
            31u32,
            0.0_f64,
            1.0_f64,
            1e-12_f64,
        ),
        (
            "mape-31leaves",
            ObjectiveSpec::Mape,
            31u32,
            0.0_f64,
            1.0_f64,
            10.0_f64,
        ),
    ] {
        let y_scaled: Vec<f64> = base_y.iter().map(|&v| v * scale).collect();
        let mut ref_model: Option<GbdtModel> = None;
        let mut ref_preds: Option<Vec<f64>> = None;

        for &(nt, pool) in &pools {
            let mut cfg = BoostingConfig::default()
                .with_objective(obj)
                .with_n_estimators(10)
                .with_learning_rate(0.1)
                .with_leaf_wise(num_leaves, None)
                .with_min_child_samples(15)
                .with_reg_alpha(reg_alpha)
                .with_reg_lambda(1.0)
                .with_threads(nt)
                .with_deterministic(true);
            cfg.subsample = subsample;
            cfg.determinism = det;

            let model = GbdtBooster::new(cfg)
                .unwrap()
                .fit_quantized_f64_with_pool(&qds, &mappers, &y_scaled, FitOptions::default(), pool)
                .unwrap();
            let preds = model.predict_row_major_f32(view).unwrap();
            if let (Some(m0), Some(p0)) = (&ref_model, &ref_preds) {
                assert_eq!(m0.ensemble(), model.ensemble(), "{label}: 1T != {nt}T");
                assert_bits_eq(p0, &preds, &format!("{label}: 1T vs {nt}T preds"));
            } else {
                ref_model = Some(model);
                ref_preds = Some(preds);
            }
        }
    }

    // Case B: Monotone constraints + `path_smooth > 0.0` (internal-node parent-first path).
    let mut mono = vec![0i8; n_cols];
    mono[0] = 1;
    mono[1] = -1;
    let y_f32: Vec<f32> = base_y.iter().map(|&v| v as f32).collect();
    let mut ref_mono: Option<Vec<f64>> = None;
    for &(nt, pool) in &[(1usize, &pool1), (14, &pool14)] {
        let mut cfg = BoostingConfig::quantile(0.9)
            .with_n_estimators(8)
            .with_learning_rate(0.1)
            .with_leaf_wise(23, Some(5))
            .with_min_child_samples(20)
            .with_path_smooth(5.0)
            .with_threads(nt)
            .with_deterministic(true);
        cfg.monotone_constraints = Some(mono.clone());
        cfg.determinism = det;
        let model = GbdtBooster::new(cfg)
            .unwrap()
            .fit_quantized_with_pool(&qds, &mappers, &y_f32, FitOptions::default(), pool)
            .unwrap();
        let preds = model.predict_row_major_f32(view).unwrap();
        if let Some(p0) = &ref_mono {
            assert_bits_eq(p0, &preds, "q90 monotone+path_smooth 1T vs 14T");
        } else {
            ref_mono = Some(preds);
        }
    }
}
