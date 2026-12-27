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
use arborsum_core::kernels::{
    LambdaRankScratch, QuantileRenewalParams, compute_lambdarank_gradients_with_scratch_slice,
    compute_poisson_gradients_slice, eval_ndcg_loss_with_scratch, eval_poisson_loss_slice,
    solve_regularized_weighted_quantile_in_place,
};
use arborsum_core::parallel::ThreadPool;
use arborsum_core::rng::Xoshiro256PlusPlus;
use arborsum_core::types::{FeatureKind, FloatSlice, GradHessF64};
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
    for (label, obj, num_leaves, reg_alpha, subsample, scale) in [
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
                .with_objective(obj.clone())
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

/// Independent naive `f64` reference oracle for clamped log-link Poisson loss, gradient, and
/// Hessian (shares zero helpers with `arborsum_core::kernels::objective`).
fn independent_poisson_sample_oracle(y: f64, score: f64) -> (f64, f64, f64) {
    const CLAMP: f64 = 50.0;
    const HESS_FLOOR: f64 = 1e-16;
    let fc = score.clamp(-CLAMP, CLAMP);
    let mu = fc.exp();
    let loss = mu - y * fc;
    let grad = mu - y;
    let hess = if mu > HESS_FLOOR { mu } else { HESS_FLOOR };
    (loss, grad, hess)
}

#[test]
fn poisson_independent_oracle_adversarial_scales_and_1t_4t_14t_zero_ulp() {
    let pool1 = ThreadPool::new(1).unwrap();
    let pool4 = ThreadPool::new(4).unwrap();
    let pool14 = ThreadPool::new(14).unwrap();
    let det = DeterminismConfig {
        seed: 7070,
        deterministic: true,
        deterministic_row_block_size: 256,
    };

    // 1. Direct kernel oracle: constant-score plateaus (exercising adjacent-score exp cache),
    //    clamped margins (±19, ±50, ±500), ±0.0, zero weights, and extreme target/weight scales.
    let mut rng = Xoshiro256PlusPlus::from_seed(0x9015_5011_0001);
    let n = 4_096usize;
    let mut scores = Vec::with_capacity(n);
    for i in 0..n {
        let s = match i {
            0..=511 => 1.25_f64, // long constant plateau (iter-0 uniform score pattern)
            512..=519 => -0.0_f64,
            520..=527 => 0.0_f64,
            528 => -19.0,
            529 => 19.0,
            530 => -200.0,
            531 => 200.0,
            532 => -1000.0,
            533 => 1000.0,
            534..=600 => -18.5,
            _ if i % 7 == 0 => scores[i - 1], // short repeated runs
            _ => rng.next_f64() * 26.0 - 13.0,
        };
        scores.push(s);
    }

    for &scale in &[1e-50_f64, 1e-9, 1.0, 1e8, 1e13] {
        let targets: Vec<f64> = (0..n)
            .map(|i| match i % 5 {
                0 => 0.0,
                1 => -0.0,
                _ => (rng.next_f64() * 5.0) * scale,
            })
            .collect();
        let weights: Vec<f64> = (0..n)
            .map(|i| {
                if i % 13 == 0 {
                    0.0
                } else {
                    0.25 + rng.next_f64() * 3.0
                }
            })
            .collect();

        // Unweighted: independent oracle + 0-ULP 1T == 4T == 14T.
        let mut gh1 = vec![GradHessF64::default(); n];
        let mut gh4 = vec![GradHessF64::default(); n];
        let mut gh14 = vec![GradHessF64::default(); n];
        compute_poisson_gradients_slice(&scores, FloatSlice::F64(&targets), None, &mut gh1, &pool1)
            .unwrap();
        compute_poisson_gradients_slice(&scores, FloatSlice::F64(&targets), None, &mut gh4, &pool4)
            .unwrap();
        compute_poisson_gradients_slice(
            &scores,
            FloatSlice::F64(&targets),
            None,
            &mut gh14,
            &pool14,
        )
        .unwrap();

        for i in 0..n {
            let (sg, sh) = arborsum_core::poisson_grad_hess_f64(targets[i], scores[i]);
            assert_eq!(
                gh1[i].grad.to_bits(),
                sg.to_bits(),
                "0-ULP batch==scalar grad scale={scale:e} i={i}"
            );
            assert_eq!(
                gh1[i].hess.to_bits(),
                sh.to_bits(),
                "0-ULP batch==scalar hess scale={scale:e} i={i}"
            );
            let (_, og, oh) = independent_poisson_sample_oracle(targets[i], scores[i]);
            let mu_ulp = (oh.next_up() - oh).max(f64::from_bits(1));
            assert!(
                (gh1[i].grad - og).abs() <= 2.0 * mu_ulp,
                "grad vs libm oracle mismatch scale={scale:e} i={i}: got {} vs {og} (mu_ulp={mu_ulp:e})",
                gh1[i].grad
            );
            assert!(
                gh1[i].hess.to_bits().abs_diff(oh.to_bits()) <= 1,
                "hess vs libm oracle mismatch scale={scale:e} i={i}: got {} vs {oh}",
                gh1[i].hess
            );
            assert_eq!(gh1[i].grad.to_bits(), gh4[i].grad.to_bits());
            assert_eq!(gh1[i].hess.to_bits(), gh4[i].hess.to_bits());
            assert_eq!(gh1[i].grad.to_bits(), gh14[i].grad.to_bits());
            assert_eq!(gh1[i].hess.to_bits(), gh14[i].hess.to_bits());

            // Central finite-difference verification on interior moderate-scale points.
            if scale == 1.0 && scores[i].abs() < 8.0 && i < 640 && i % 17 == 0 {
                let h1 = 1e-6;
                let (lp, _, _) = independent_poisson_sample_oracle(targets[i], scores[i] + h1);
                let (lm, _, _) = independent_poisson_sample_oracle(targets[i], scores[i] - h1);
                let fd_g = (lp - lm) / (2.0 * h1);
                let h2 = 1e-4;
                let (lp2, _, _) = independent_poisson_sample_oracle(targets[i], scores[i] + h2);
                let (lm2, _, _) = independent_poisson_sample_oracle(targets[i], scores[i] - h2);
                let (l0, _, _) = independent_poisson_sample_oracle(targets[i], scores[i]);
                let fd_h = (lp2 - 2.0 * l0 + lm2) / (h2 * h2);
                assert!(
                    (gh1[i].grad - fd_g).abs() <= 1e-7 * (1.0 + gh1[i].grad.abs()),
                    "finite-diff grad mismatch at i={i}: {} vs {fd_g}",
                    gh1[i].grad
                );
                assert!(
                    (gh1[i].hess - fd_h).abs() <= 1e-6 * (1.0 + gh1[i].hess.abs()),
                    "finite-diff hess mismatch at i={i}: {} vs {fd_h}",
                    gh1[i].hess
                );
            }
        }

        let loss1 = eval_poisson_loss_slice(&scores, FloatSlice::F64(&targets), None, &det, &pool1)
            .unwrap();
        let loss4 = eval_poisson_loss_slice(&scores, FloatSlice::F64(&targets), None, &det, &pool4)
            .unwrap();
        let loss14 =
            eval_poisson_loss_slice(&scores, FloatSlice::F64(&targets), None, &det, &pool14)
                .unwrap();
        assert_eq!(loss1.to_bits(), loss4.to_bits());
        assert_eq!(loss1.to_bits(), loss14.to_bits());

        // Weighted: independent oracle + 0-ULP 1T == 14T.
        let mut wgh1 = vec![GradHessF64::default(); n];
        let mut wgh14 = vec![GradHessF64::default(); n];
        compute_poisson_gradients_slice(
            &scores,
            FloatSlice::F64(&targets),
            Some(FloatSlice::F64(&weights)),
            &mut wgh1,
            &pool1,
        )
        .unwrap();
        compute_poisson_gradients_slice(
            &scores,
            FloatSlice::F64(&targets),
            Some(FloatSlice::F64(&weights)),
            &mut wgh14,
            &pool14,
        )
        .unwrap();
        for i in 0..n {
            if weights[i] == 0.0 {
                assert_eq!(wgh1[i].grad.to_bits(), 0.0_f64.to_bits());
                assert_eq!(wgh1[i].hess.to_bits(), 0.0_f64.to_bits());
            } else {
                let (sg, sh) = arborsum_core::poisson_grad_hess_f64(targets[i], scores[i]);
                assert_eq!(wgh1[i].grad.to_bits(), (sg * weights[i]).to_bits());
                assert_eq!(wgh1[i].hess.to_bits(), (sh * weights[i]).to_bits());
                let (_, og, oh) = independent_poisson_sample_oracle(targets[i], scores[i]);
                let w_og = og * weights[i];
                let w_oh = oh * weights[i];
                let w_mu_ulp = (w_oh.next_up() - w_oh).max(f64::from_bits(1));
                assert!((wgh1[i].grad - w_og).abs() <= 2.0 * w_mu_ulp);
                assert!(wgh1[i].hess.to_bits().abs_diff(w_oh.to_bits()) <= 2);
            }
            assert_eq!(wgh1[i].grad.to_bits(), wgh14[i].grad.to_bits());
            assert_eq!(wgh1[i].hess.to_bits(), wgh14[i].hess.to_bits());
        }
        let wloss1 = eval_poisson_loss_slice(
            &scores,
            FloatSlice::F64(&targets),
            Some(FloatSlice::F64(&weights)),
            &det,
            &pool1,
        )
        .unwrap();
        let wloss14 = eval_poisson_loss_slice(
            &scores,
            FloatSlice::F64(&targets),
            Some(FloatSlice::F64(&weights)),
            &det,
            &pool14,
        )
        .unwrap();
        assert_eq!(wloss1.to_bits(), wloss14.to_bits());
    }

    // 2. End-to-end Poisson GBDT (exercises fast 4-wide `max_delta_step = Some(0.7)` numerical
    //    split scanner, including 2^40-scale outlier sample weights + Auto/ColWise/RowWise 0-ULP).
    let n_rows = 2_400usize;
    let n_cols = 12usize;
    let mut x = vec![0.0_f32; n_rows * n_cols];
    let mut y = vec![0.0_f32; n_rows];
    let mut extreme_w = vec![1.0_f64; n_rows];
    for r in 0..n_rows {
        let mut lin = 0.0_f64;
        for c in 0..n_cols {
            let v = (rng.next_f64() * 4.0 - 2.0) as f32;
            x[r * n_cols + c] = v;
            lin += f64::from(v) * if c % 3 == 0 { 0.35 } else { -0.18 };
        }
        y[r] = (lin.clamp(-3.0, 3.0).exp() * (0.5 + rng.next_f64())) as f32;
        if r == 7 || r == 513 {
            extreme_w[r] = 1.0e12; // triggers 2^20 cancellation fallback in right_sum_guarded
        }
    }
    let view = RowMajorView::try_new(&x, n_rows, n_cols).unwrap();
    let kinds = vec![FeatureKind::Numerical; n_cols];
    let (qds, mappers) = QuantizedDataset::from_row_major_f32(
        view,
        &kinds,
        &BinningConfig::default(),
        &det,
        &pool14,
    )
    .unwrap();

    for mode in [
        ParallelMode::Auto,
        ParallelMode::ForceColWise,
        ParallelMode::ForceRowWise,
    ] {
        let mut ref_model: Option<GbdtModel> = None;
        let mut ref_preds: Option<Vec<f64>> = None;
        for &(nt, pool) in &[(1usize, &pool1), (4, &pool4), (14, &pool14)] {
            let mut cfg = BoostingConfig::poisson(0.7)
                .with_n_estimators(12)
                .with_learning_rate(0.1)
                .with_leaf_wise(31, Some(6))
                .with_min_child_samples(10)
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
                    "Poisson {mode:?} 1T != {nt}T"
                );
                assert_bits_eq(p0, &preds, &format!("Poisson {mode:?} 1T vs {nt}T preds"));
            } else {
                ref_model = Some(model);
                ref_preds = Some(preds);
            }
        }
    }

    // Extreme 2^40-scale weight cancellation check under Poisson `max_delta_step`: 1T == 14T.
    let y64: Vec<f64> = y.iter().map(|&v| f64::from(v)).collect();
    let mut cfg_w = BoostingConfig::poisson(0.7)
        .with_n_estimators(6)
        .with_learning_rate(0.1)
        .with_leaf_wise(15, Some(5))
        .with_min_child_samples(5)
        .with_threads(1)
        .with_deterministic(true);
    cfg_w.determinism = det;
    let m_w1 = GbdtBooster::new(cfg_w.clone())
        .unwrap()
        .fit_quantized_f64_with_pool(
            &qds,
            &mappers,
            &y64,
            FitOptions::default().with_sample_weight_f64(&extreme_w),
            &pool1,
        )
        .unwrap();
    cfg_w.parallelism.num_threads = Some(14);
    let m_w14 = GbdtBooster::new(cfg_w)
        .unwrap()
        .fit_quantized_f64_with_pool(
            &qds,
            &mappers,
            &y64,
            FitOptions::default().with_sample_weight_f64(&extreme_w),
            &pool14,
        )
        .unwrap();
    assert_eq!(m_w1.ensemble(), m_w14.ensemble());
}

/// Independent brute-force `O(m^2)` pairwise LambdaRank + NDCG@K oracle sharing zero helpers
/// with `arborsum_core::kernels::objective`.
fn independent_lambdarank_query_oracle(
    q_scores: &[f64],
    q_rels: &[u32],
    w_q: f64,
    ndcg_cut: usize,
) -> (Vec<(f64, f64)>, f64) {
    let m = q_scores.len();
    let mut sorted_rels = q_rels.to_vec();
    sorted_rels.sort_unstable_by(|a, b| b.cmp(a));
    let limit = m.min(ndcg_cut);
    let gain = |r: u32| -> f64 { ((1u64 << r) - 1) as f64 };
    let disc = |rank: usize| -> f64 { 1.0 / ((rank + 2) as f64).log2() };
    let mut idcg = 0.0_f64;
    for (r, &rel) in sorted_rels.iter().take(limit).enumerate() {
        if rel > 0 {
            idcg += gain(rel) * disc(r);
        }
    }

    let mut order: Vec<usize> = (0..m).collect();
    order.sort_by(|&a, &b| q_scores[b].total_cmp(&q_scores[a]).then_with(|| a.cmp(&b)));

    let ndcg = if idcg <= 0.0 {
        1.0
    } else {
        let mut dcg = 0.0_f64;
        for (r, &idx) in order.iter().take(limit).enumerate() {
            if q_rels[idx] > 0 {
                dcg += gain(q_rels[idx]) * disc(r);
            }
        }
        (dcg / idcg).clamp(0.0, 1.0)
    };

    let min_rel = *q_rels.iter().min().unwrap_or(&0);
    let max_rel = *q_rels.iter().max().unwrap_or(&0);
    if m <= 1 || min_rel == max_rel || idcg <= 0.0 {
        return (vec![(0.0, 0.0); m], ndcg);
    }

    let has_spread = q_scores[order[0]] > q_scores[order[m - 1]];
    let mut g = vec![0.0_f64; m];
    let mut h = vec![0.0_f64; m];
    let mut sum_lambdas = 0.0_f64;
    for (r_a, &a) in order.iter().enumerate().take(limit) {
        for (r_b, &b) in order.iter().enumerate().take(m).skip(r_a + 1) {
            if q_rels[a] == q_rels[b] {
                continue;
            }
            let (hi, lo) = if q_rels[a] > q_rels[b] {
                (a, b)
            } else {
                (b, a)
            };
            let delta_ndcg =
                (gain(q_rels[hi]) - gain(q_rels[lo])) * (disc(r_a) - disc(r_b)).abs() / idcg;
            let raw_ds = q_scores[hi] - q_scores[lo];
            let eff = if has_spread {
                delta_ndcg / (0.01 + raw_ds.abs())
            } else {
                delta_ndcg
            };
            // Cancellation-free sigmoid (p, 1-p).
            let (p, q) = if raw_ds >= 0.0 {
                let e = (-raw_ds).exp();
                (1.0 / (1.0 + e), e / (1.0 + e))
            } else {
                let e = raw_ds.exp();
                (e / (1.0 + e), 1.0 / (1.0 + e))
            };
            let lam = -q * eff;
            let curv = (p * q).max(1e-16) * eff;
            g[hi] += lam;
            g[lo] -= lam;
            h[hi] += curv;
            h[lo] += curv;
            sum_lambdas += 2.0 * lam.abs();
        }
    }
    let norm = if sum_lambdas > 0.0 {
        (sum_lambdas.ln_1p() / sum_lambdas) / core::f64::consts::LN_2
    } else {
        1.0 / core::f64::consts::LN_2
    };
    let out = (0..m)
        .map(|i| {
            if w_q == 0.0 {
                (0.0, 0.0)
            } else {
                (g[i] * norm * w_q, h[i] * norm * w_q)
            }
        })
        .collect();
    (out, ndcg)
}

#[test]
fn lambdarank_uneven_groups_independent_oracle_and_1t_4t_14t_zero_ulp() {
    let pool1 = ThreadPool::new(1).unwrap();
    let pool4 = ThreadPool::new(4).unwrap();
    let pool14 = ThreadPool::new(14).unwrap();
    let det = DeterminismConfig {
        seed: 8080,
        deterministic: true,
        deterministic_row_block_size: 256,
    };

    // Highly uneven group sizes spanning 1..130 rows across 80 queries (> MAX_PARALLEL_SLOTS = 64)
    // including degenerate 1-row, all-zero, all-equal, score-tie, and zero-weight queries.
    let size_pattern: [u32; 10] = [1, 2, 3, 7, 15, 20, 32, 65, 130, 5];
    let mut groups = Vec::with_capacity(80);
    for q in 0..80usize {
        groups.push(size_pattern[q % size_pattern.len()]);
    }
    let total_rows: usize = groups.iter().map(|&g| g as usize).sum();

    let mut rng = Xoshiro256PlusPlus::from_seed(0x1A1B_DA9A_0080);
    let mut scores = Vec::with_capacity(total_rows);
    let mut targets_f64 = Vec::with_capacity(total_rows);
    let mut targets_f32 = Vec::with_capacity(total_rows);
    let mut weights_f64 = Vec::with_capacity(total_rows);

    for (q, &g) in groups.iter().enumerate() {
        let m = g as usize;
        let w_q = if q % 19 == 0 {
            0.0
        } else {
            0.5 + (q % 5) as f64 * 0.75
        };
        for j in 0..m {
            let rel: u32 = match q % 11 {
                0 => 0, // all-zero relevance group
                1 => 3, // all-equal positive relevance group
                _ => (rng.next_u64() % 5) as u32,
            };
            let s = match q % 7 {
                0 => 0.5,                                   // constant-score tie group (no score spread)
                _ if j % 4 == 0 => ((j / 4) as f64) * 0.25, // partial ties
                _ => rng.next_f64() * 8.0 - 4.0,
            };
            scores.push(s);
            targets_f64.push(f64::from(rel));
            targets_f32.push(rel as f32);
            weights_f64.push(w_q);
        }
    }

    let ndcg_cut = 10u32;
    let mut scratch1 = LambdaRankScratch::try_from_groups(&groups, 1).unwrap();
    let mut scratch4 = LambdaRankScratch::try_from_groups(&groups, 4).unwrap();
    let mut scratch14 = LambdaRankScratch::try_from_groups(&groups, 14).unwrap();
    let mut gh1 = vec![GradHessF64::default(); total_rows];
    let mut gh4 = vec![GradHessF64::default(); total_rows];
    let mut gh14 = vec![GradHessF64::default(); total_rows];

    compute_lambdarank_gradients_with_scratch_slice(
        &scores,
        FloatSlice::F64(&targets_f64),
        Some(FloatSlice::F64(&weights_f64)),
        &groups,
        ndcg_cut,
        &mut gh1,
        &mut scratch1,
        &pool1,
    )
    .unwrap();
    compute_lambdarank_gradients_with_scratch_slice(
        &scores,
        FloatSlice::F64(&targets_f64),
        Some(FloatSlice::F64(&weights_f64)),
        &groups,
        ndcg_cut,
        &mut gh4,
        &mut scratch4,
        &pool4,
    )
    .unwrap();
    compute_lambdarank_gradients_with_scratch_slice(
        &scores,
        FloatSlice::F64(&targets_f64),
        Some(FloatSlice::F64(&weights_f64)),
        &groups,
        ndcg_cut,
        &mut gh14,
        &mut scratch14,
        &pool14,
    )
    .unwrap();

    // 1. Compare every row against independent brute-force oracle AND check 0-ULP 1T == 4T == 14T.
    let mut offset = 0usize;
    let mut oracle_w_ndcg = 0.0_f64;
    let mut oracle_w = 0.0_f64;
    for &g in &groups {
        let m = g as usize;
        let q_rels: Vec<u32> = targets_f64[offset..offset + m]
            .iter()
            .map(|&v| v as u32)
            .collect();
        let w_q = weights_f64[offset];
        let (expected_gh, q_ndcg) = independent_lambdarank_query_oracle(
            &scores[offset..offset + m],
            &q_rels,
            w_q,
            ndcg_cut as usize,
        );
        if w_q > 0.0 {
            oracle_w_ndcg += w_q * q_ndcg;
            oracle_w += w_q;
        }
        for (j, &(eg, eh)) in expected_gh.iter().enumerate().take(m) {
            let idx = offset + j;
            assert!(
                (gh1[idx].grad - eg).abs() <= 1e-12 * (1.0 + eg.abs()),
                "LambdaRank grad oracle mismatch at row {idx}: {} vs {eg}",
                gh1[idx].grad
            );
            assert!(
                (gh1[idx].hess - eh).abs() <= 1e-12 * (1.0 + eh.abs()),
                "LambdaRank hess oracle mismatch at row {idx}: {} vs {eh}",
                gh1[idx].hess
            );
            assert_eq!(gh1[idx].grad.to_bits(), gh4[idx].grad.to_bits());
            assert_eq!(gh1[idx].hess.to_bits(), gh4[idx].hess.to_bits());
            assert_eq!(gh1[idx].grad.to_bits(), gh14[idx].grad.to_bits());
            assert_eq!(gh1[idx].hess.to_bits(), gh14[idx].hess.to_bits());
        }
        offset += m;
    }

    // 2. Multi-block parallel NDCG loss oracle + 0-ULP 1T == 4T == 14T.
    let oracle_loss = (1.0 - oracle_w_ndcg / oracle_w).clamp(0.0, 1.0);
    let loss1 = eval_ndcg_loss_with_scratch(
        &scores,
        FloatSlice::F64(&targets_f64),
        Some(FloatSlice::F64(&weights_f64)),
        &groups,
        Some(ndcg_cut),
        &det,
        &mut scratch1,
        &pool1,
    )
    .unwrap();
    let loss4 = eval_ndcg_loss_with_scratch(
        &scores,
        FloatSlice::F64(&targets_f64),
        Some(FloatSlice::F64(&weights_f64)),
        &groups,
        Some(ndcg_cut),
        &det,
        &mut scratch4,
        &pool4,
    )
    .unwrap();
    let loss14 = eval_ndcg_loss_with_scratch(
        &scores,
        FloatSlice::F64(&targets_f64),
        Some(FloatSlice::F64(&weights_f64)),
        &groups,
        Some(ndcg_cut),
        &det,
        &mut scratch14,
        &pool14,
    )
    .unwrap();
    assert!(
        (loss1 - oracle_loss).abs() <= 1e-12,
        "NDCG loss oracle mismatch: {loss1} vs {oracle_loss}"
    );
    assert_eq!(loss1.to_bits(), loss4.to_bits());
    assert_eq!(loss1.to_bits(), loss14.to_bits());

    // 3. End-to-end LambdaRank GBDT fit on uneven groups: 0-ULP 1T == 4T == 14T.
    let n_cols = 10usize;
    let mut x = vec![0.0_f32; total_rows * n_cols];
    for r in 0..total_rows {
        let rel = f64::from(targets_f32[r]);
        for c in 0..n_cols {
            let signal = if c < 3 { rel * 0.45 } else { 0.0 };
            x[r * n_cols + c] = (signal + rng.next_f64() * 2.0 - 1.0) as f32;
        }
    }
    let view = RowMajorView::try_new(&x, total_rows, n_cols).unwrap();
    let kinds = vec![FeatureKind::Numerical; n_cols];
    let (qds, mappers) = QuantizedDataset::from_row_major_f32(
        view,
        &kinds,
        &BinningConfig::default(),
        &det,
        &pool14,
    )
    .unwrap();

    let mut ref_model: Option<GbdtModel> = None;
    let mut ref_preds: Option<Vec<f64>> = None;
    for &(nt, pool) in &[(1usize, &pool1), (4, &pool4), (14, &pool14)] {
        let mut cfg = BoostingConfig::lambdarank(ndcg_cut)
            .with_n_estimators(8)
            .with_learning_rate(0.1)
            .with_leaf_wise(23, Some(5))
            .with_min_child_samples(10)
            .with_threads(nt)
            .with_deterministic(true);
        cfg.determinism = det;
        let model = GbdtBooster::new(cfg)
            .unwrap()
            .fit_quantized_with_pool(
                &qds,
                &mappers,
                &targets_f32,
                FitOptions::default().with_groups(&groups),
                pool,
            )
            .unwrap();
        let preds = model.predict_row_major_f32(view).unwrap();
        if let (Some(m0), Some(p0)) = (&ref_model, &ref_preds) {
            assert_eq!(
                m0.ensemble(),
                model.ensemble(),
                "LambdaRank uneven groups 1T != {nt}T"
            );
            assert_bits_eq(
                p0,
                &preds,
                &format!("LambdaRank uneven groups 1T vs {nt}T preds"),
            );
            let l0: Vec<f64> = m0.training_metrics().iter().map(|m| m.loss).collect();
            let ln: Vec<f64> = model.training_metrics().iter().map(|m| m.loss).collect();
            assert_bits_eq(
                &l0,
                &ln,
                &format!("LambdaRank uneven groups 1T vs {nt}T loss history"),
            );
        } else {
            ref_model = Some(model);
            ref_preds = Some(preds);
        }
    }
}

#[test]
fn force_row_wise_det_multiclass_k4_zero_ulp_1t_4t_14t_and_col_wise_parity() {
    // Exercises multi-wave `build_det_multi_block_row_wise` + single-write parallel
    // `merge_wave_into_slot` on K=4 MulticlassSoftmax and MulticlassOva across narrow and
    // moderate widths, subsampling, colsampling, and 40 blocks/leaf (1T == 4T == 6T == 14T).
    let n_rows = 4_800usize;
    let n_cols = 14usize;
    let mut rng = Xoshiro256PlusPlus::from_seed(0xE704_C400_4800);
    let mut x = vec![0.0_f32; n_rows * n_cols];
    let mut y = vec![0.0_f32; n_rows];

    for r in 0..n_rows {
        let mut acc = 0.0_f64;
        for c in 0..n_cols {
            let v = (rng.next_f64() * 6.0 - 3.0) as f32;
            x[r * n_cols + c] = v;
            acc += f64::from(v) * if c % 2 == 0 { 0.3 } else { -0.25 };
        }
        y[r] = (acc.rem_euclid(4.0).floor() as u32).min(3) as f32;
    }

    let view = RowMajorView::try_new(&x, n_rows, n_cols).unwrap();
    let kinds = vec![FeatureKind::Numerical; n_cols];
    let det = DeterminismConfig {
        seed: 4444,
        deterministic: true,
        // 4_800 / 128 = 38 fixed blocks per root leaf -> multiple waves at 1T, 4T, 6T, and 14T!
        deterministic_row_block_size: 128,
    };

    let pool1 = ThreadPool::new(1).unwrap();
    let pool4 = ThreadPool::new(4).unwrap();
    let pool6 = ThreadPool::new(6).unwrap();
    let pool14 = ThreadPool::new(14).unwrap();
    let pools = [(1usize, &pool1), (4, &pool4), (6, &pool6), (14, &pool14)];

    let (qds, mappers) = QuantizedDataset::from_row_major_f32(
        view,
        &kinds,
        &BinningConfig::default(),
        &det,
        &pool14,
    )
    .unwrap();

    for (label, obj, subsample, colsample) in [
        (
            "softmax-k4-full",
            ObjectiveSpec::MulticlassSoftmax { num_classes: 4 },
            1.0_f64,
            1.0_f64,
        ),
        (
            "softmax-k4-sub-col",
            ObjectiveSpec::MulticlassSoftmax { num_classes: 4 },
            0.85_f64,
            0.75_f64,
        ),
        (
            "ova-k4-full",
            ObjectiveSpec::MulticlassOva { num_classes: 4 },
            1.0_f64,
            1.0_f64,
        ),
    ] {
        let mut ref_model: Option<GbdtModel> = None;
        let mut ref_preds: Option<Vec<f64>> = None;

        for &(nt, pool) in &pools {
            let mut cfg = BoostingConfig::default()
                .with_objective(obj.clone())
                .with_n_estimators(5)
                .with_learning_rate(0.15)
                .with_leaf_wise(23, Some(5))
                .with_min_child_samples(15)
                .with_reg_lambda(1.0)
                .with_threads(nt)
                .with_parallel_mode(ParallelMode::ForceRowWise)
                .with_deterministic(true);
            cfg.subsample = subsample;
            cfg.colsample_bytree = colsample;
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
                    "ForceRowWise det=true {label}: 1T != {nt}T"
                );
                assert_bits_eq(
                    p0,
                    &preds,
                    &format!("ForceRowWise det=true {label}: 1T vs {nt}T preds"),
                );
            } else {
                ref_model = Some(model);
                ref_preds = Some(preds);
            }
        }

        // Cross-check `Auto` (`auto_row_wise_family == true` for 4_800 rows x 14 cols) matches
        // `ForceRowWise` to 0 ULPs across `1T` and `14T`!
        let mut cfg_auto = BoostingConfig::default()
            .with_objective(obj)
            .with_n_estimators(5)
            .with_learning_rate(0.15)
            .with_leaf_wise(23, Some(5))
            .with_min_child_samples(15)
            .with_reg_lambda(1.0)
            .with_threads(14)
            .with_parallel_mode(ParallelMode::Auto)
            .with_deterministic(true);
        cfg_auto.subsample = subsample;
        cfg_auto.colsample_bytree = colsample;
        cfg_auto.determinism = det;
        let m_auto = GbdtBooster::new(cfg_auto)
            .unwrap()
            .fit_quantized_with_pool(&qds, &mappers, &y, FitOptions::default(), &pool14)
            .unwrap();
        assert_eq!(
            ref_model.as_ref().unwrap().ensemble(),
            m_auto.ensemble(),
            "ForceRowWise vs Auto det=true {label}: 0-ULP family parity"
        );
    }
}

#[test]
fn four_stripe_col_wise_140k_det_1t_to_14t_and_nondet_parity() {
    // Exercises 4-stripe `ColWise` (`leaf_rows >= 131_072`, `bytes_per_slot_raw <= 131_072`)
    // across `1T == 4T == 14T` `0`-ULP determinism, `Unbundled == Lossless EFB` `0`-ULP parity,
    // and `deterministic = false` parity vs `deterministic = true`.
    let n_rows = 140_000usize;
    let n_dense = 6usize;
    let n_onehot = 10usize;
    let n_cols = n_dense + n_onehot;
    let mut rng = Xoshiro256PlusPlus::from_seed(0x4574_1400_0001);
    let mut x = vec![0.0_f32; n_rows * n_cols];
    let mut y = vec![0.0_f32; n_rows];

    for (r, yr) in y.iter_mut().enumerate() {
        let base = r * n_cols;
        let mut s = 0.0_f64;
        for c in 0..n_dense {
            let v = (rng.next_f64() * 4.0 - 2.0) as f32;
            x[base + c] = v;
            s += f64::from(v) * if c % 2 == 0 { 0.8 } else { -0.5 };
        }
        let oh = (rng.next_u64() as usize) % n_onehot;
        x[base + n_dense + oh] = 1.0;
        s += (oh as f64) * 0.15;
        *yr = if s > 0.4 { 1.0 } else { 0.0 };
    }

    let view = RowMajorView::try_new(&x, n_rows, n_cols).unwrap();
    let kinds = vec![FeatureKind::Numerical; n_cols];
    let det = DeterminismConfig {
        seed: 202604,
        deterministic: true,
        deterministic_row_block_size: 2048,
    };
    let pool1 = ThreadPool::new(1).unwrap();
    let pool4 = ThreadPool::new(4).unwrap();
    let pool14 = ThreadPool::new(14).unwrap();

    let binning_efb = BinningConfig {
        max_bin: 127,
        enable_efb: true,
        max_efb_conflict_rate: 0.0,
        ..BinningConfig::default()
    };
    let binning_unbundled = BinningConfig {
        enable_efb: false,
        ..binning_efb
    };
    let (ds_efb, map_efb) =
        QuantizedDataset::from_row_major_f32(view, &kinds, &binning_efb, &det, &pool14).unwrap();
    assert!(ds_efb.num_bundles() >= 1, "expected lossless EFB bundle");
    let (ds_unb, map_unb) =
        QuantizedDataset::from_row_major_f32(view, &kinds, &binning_unbundled, &det, &pool14)
            .unwrap();

    let make_cfg = |nt: usize, deterministic: bool| {
        let mut cfg = BoostingConfig::binary()
            .with_n_estimators(3)
            .with_learning_rate(0.1)
            .with_leaf_wise(15, Some(5))
            .with_min_child_samples(20)
            .with_reg_lambda(1.0)
            .with_threads(nt)
            .with_parallel_mode(ParallelMode::Auto)
            .with_deterministic(deterministic);
        cfg.determinism.seed = det.seed;
        cfg.determinism.deterministic_row_block_size = det.deterministic_row_block_size;
        cfg
    };

    let m_1t = GbdtBooster::new(make_cfg(1, true))
        .unwrap()
        .fit_quantized_with_pool(&ds_efb, &map_efb, &y, FitOptions::default(), &pool1)
        .unwrap();
    let m_4t = GbdtBooster::new(make_cfg(4, true))
        .unwrap()
        .fit_quantized_with_pool(&ds_efb, &map_efb, &y, FitOptions::default(), &pool4)
        .unwrap();
    let m_14t = GbdtBooster::new(make_cfg(14, true))
        .unwrap()
        .fit_quantized_with_pool(&ds_efb, &map_efb, &y, FitOptions::default(), &pool14)
        .unwrap();
    let m_unb = GbdtBooster::new(make_cfg(14, true))
        .unwrap()
        .fit_quantized_with_pool(&ds_unb, &map_unb, &y, FitOptions::default(), &pool14)
        .unwrap();
    let m_nondet = GbdtBooster::new(make_cfg(14, false))
        .unwrap()
        .fit_quantized_with_pool(&ds_efb, &map_efb, &y, FitOptions::default(), &pool14)
        .unwrap();

    assert_eq!(m_1t.ensemble(), m_4t.ensemble(), "4-stripe 1T != 4T");
    assert_eq!(m_1t.ensemble(), m_14t.ensemble(), "4-stripe 1T != 14T");
    assert_eq!(
        m_1t.ensemble(),
        m_unb.ensemble(),
        "4-stripe Lossless EFB != Unbundled"
    );
    let p_det = m_14t.predict_row_major_f32(view).unwrap();
    let p_nondet = m_nondet.predict_row_major_f32(view).unwrap();
    let max_diff = p_det
        .iter()
        .zip(p_nondet.iter())
        .map(|(a, b)| (a - b).abs())
        .fold(0.0_f64, f64::max);
    assert!(
        max_diff <= 1e-10,
        "4-stripe det vs nondet max_diff={max_diff:.3e} exceeds 1e-10"
    );
}

#[test]
fn parallel_class_batcher_multiclass_zero_ulp_1t_4t_14t_and_eval_set_parity() {
    // Exercises `ParallelClassBatcher` + fused single-barrier `K`-class score updates across
    // `MulticlassSoftmax(4)` and `MulticlassOva(4)` on `10_000 x 20` (`auto_row_wise_family ==
    // false` 4-buffer AVX2 ColWise) with `eval_set` and both full-bag and subsampled runs.
    let n_train = 10_000usize;
    let n_val = 1_000usize;
    let n_cols = 20usize;
    let mut rng = Xoshiro256PlusPlus::from_seed(0xC1A5_5004_1000);
    let mut make_split = |n: usize| -> (Vec<f32>, Vec<f32>) {
        let mut x = vec![0.0_f32; n * n_cols];
        let mut y = vec![0.0_f32; n];
        for (r, yr) in y.iter_mut().enumerate() {
            let base = r * n_cols;
            let mut s = 0.0_f64;
            for c in 0..n_cols {
                let v = (rng.next_f64() * 4.0 - 2.0) as f32;
                x[base + c] = v;
                if c < 4 {
                    s += f64::from(v) * if c % 2 == 0 { 1.1 } else { -0.9 };
                }
            }
            *yr = if s < -1.2 {
                0.0
            } else if s < 0.0 {
                1.0
            } else if s < 1.2 {
                2.0
            } else {
                3.0
            };
        }
        (x, y)
    };
    let (x_tr, y_tr) = make_split(n_train);
    let (x_va, y_va) = make_split(n_val);
    let rm_tr = RowMajorView::try_new(&x_tr, n_train, n_cols).unwrap();
    let rm_va = RowMajorView::try_new(&x_va, n_val, n_cols).unwrap();
    let kinds = vec![FeatureKind::Numerical; n_cols];
    let det = DeterminismConfig {
        seed: 7777,
        deterministic: true,
        deterministic_row_block_size: 2048,
    };
    let pool1 = ThreadPool::new(1).unwrap();
    let pool4 = ThreadPool::new(4).unwrap();
    let pool14 = ThreadPool::new(14).unwrap();

    let (qds, mappers) = QuantizedDataset::from_row_major_f32(
        rm_tr,
        &kinds,
        &BinningConfig::default(),
        &det,
        &pool14,
    )
    .unwrap();

    for (label, obj, subsample) in [
        (
            "softmax-k4-full",
            ObjectiveSpec::MulticlassSoftmax { num_classes: 4 },
            1.0_f64,
        ),
        (
            "softmax-k4-sub08",
            ObjectiveSpec::MulticlassSoftmax { num_classes: 4 },
            0.8_f64,
        ),
        (
            "ova-k4-full",
            ObjectiveSpec::MulticlassOva { num_classes: 4 },
            1.0_f64,
        ),
    ] {
        let mut ref_m: Option<GbdtModel> = None;
        let mut ref_p: Option<Vec<f64>> = None;
        for (nt, pool) in [(1usize, &pool1), (4, &pool4), (14, &pool14)] {
            let mut cfg = BoostingConfig::default()
                .with_objective(obj.clone())
                .with_n_estimators(6)
                .with_learning_rate(0.1)
                .with_leaf_wise(31, Some(6))
                .with_min_child_samples(20)
                .with_reg_lambda(1.0)
                .with_threads(nt)
                .with_parallel_mode(ParallelMode::Auto)
                .with_deterministic(true);
            cfg.subsample = subsample;
            cfg.determinism = det;

            let opts = FitOptions {
                eval_set: Some(arborsum_gbdt::EvalSet::from_row_major_f32(rm_va, &y_va)),
                ..FitOptions::default()
            };
            let m = GbdtBooster::new(cfg)
                .unwrap()
                .fit_quantized_with_pool(&qds, &mappers, &y_tr, opts, pool)
                .unwrap();
            let p = m.predict_row_major_f32(rm_va).unwrap();
            if let (Some(m0), Some(p0)) = (&ref_m, &ref_p) {
                assert_eq!(m0.ensemble(), m.ensemble(), "{label}: 1T != {nt}T ensemble");
                assert_bits_eq(p0, &p, &format!("{label}: 1T != {nt}T val preds"));
                assert_eq!(
                    m0.feature_importance_split(),
                    m.feature_importance_split(),
                    "{label}: 1T != {nt}T split importance"
                );
                assert_bits_eq(
                    m0.feature_importance_gain(),
                    m.feature_importance_gain(),
                    &format!("{label}: 1T != {nt}T gain importance"),
                );
                let em0: Vec<f64> = m0.eval_metrics().iter().map(|e| e.loss).collect();
                let em: Vec<f64> = m.eval_metrics().iter().map(|e| e.loss).collect();
                assert_bits_eq(&em0, &em, &format!("{label}: 1T != {nt}T eval_metrics"));
            } else {
                ref_m = Some(m);
                ref_p = Some(p);
            }
        }
    }
}

#[test]
fn wp6b_row_tiled_col_wise_and_ping_pong_zero_ulp_1t_4t_16t_and_efb_parity() {
    use arborsum_core::config::GradHessPrecision;

    // 1. Mixed DenseU4 / DenseU8 / DenseU16 (max_bins=300) / SparseU8 / EFB one-hots / Categorical
    //    with ~18% NaNs and N = 20_480 (> DET_COL_ROW_TILE = 16_384).
    let n_rows = 20_480usize;
    let n_cols = 40usize;
    let mut rng = Xoshiro256PlusPlus::from_seed(0x6B3A_2048_0040);
    let mut x = vec![0.0_f32; n_rows * n_cols];
    let mut y = vec![0.0_f32; n_rows];
    let mut kinds = vec![FeatureKind::Numerical; n_cols];
    kinds[38] = FeatureKind::Categorical { cardinality: 12 };
    kinds[39] = FeatureKind::Categorical { cardinality: 8 };

    for r in 0..n_rows {
        let row = &mut x[r * n_cols..(r + 1) * n_cols];
        let mut signal = 0.0_f64;
        // Cols 0..4: DenseU4 (10 discrete levels + occasional NaN).
        for (c, cell) in row.iter_mut().enumerate().take(4) {
            if rng.next_u64() % 100 < 18 {
                *cell = f32::NAN;
            } else {
                let v = (rng.next_u64() % 10) as f32;
                *cell = v;
                signal += f64::from(v) * 0.15 * if c % 2 == 0 { 1.0 } else { -1.0 };
            }
        }
        // Cols 4..12: DenseU8 / DenseU16 continuous with ~18% NaN.
        for (c, cell) in row.iter_mut().enumerate().take(12).skip(4) {
            if rng.next_u64() % 100 < 18 {
                *cell = f32::NAN;
            } else {
                let v = (rng.next_f64() * 20.0 - 10.0) as f32;
                *cell = v;
                signal += f64::from(v) * (0.25 - 0.03 * (c as f64));
            }
        }
        // Cols 12..18: SparseU8 (> 90% zero).
        for cell in row.iter_mut().take(18).skip(12) {
            if rng.next_u64() % 16 < 1 {
                let v = (rng.next_f64() * 5.0 + 0.5) as f32;
                *cell = v;
                signal += f64::from(v) * 0.4;
            }
        }
        // Cols 18..38: 20 mutually-exclusive one-hot columns (bundled into dense EFB bundles).
        let oh_a = (rng.next_u64() % 10) as usize;
        row[18 + oh_a] = 1.0;
        let oh_b = (rng.next_u64() % 10) as usize;
        row[28 + oh_b] = 1.0;
        signal += (oh_a as f64) * 0.11 - (oh_b as f64) * 0.09;
        // Cols 38..40: Categorical.
        let cat0 = (rng.next_u64() % 12) as f32;
        let cat1 = (rng.next_u64() % 8) as f32;
        row[38] = cat0;
        row[39] = cat1;
        signal += if cat0 < 5.0 { 0.8 } else { -0.5 } + f64::from(cat1) * 0.1;
        y[r] = (signal + (rng.next_f64() - 0.5) * 0.5) as f32;
    }

    let view = RowMajorView::try_new(&x, n_rows, n_cols).unwrap();
    let det = DeterminismConfig {
        seed: 202_661,
        deterministic: true,
        deterministic_row_block_size: 2048,
    };
    let pool1 = ThreadPool::new(1).unwrap();
    let pool4 = ThreadPool::new(4).unwrap();
    let pool16 = ThreadPool::new(16).unwrap();

    let bin_unbundled = BinningConfig {
        max_bin: 300,
        enable_efb: false,
        ..BinningConfig::default()
    };
    let bin_efb = BinningConfig {
        enable_efb: true,
        max_efb_conflict_rate: 0.0,
        ..bin_unbundled
    };

    let (qds_unb, map_unb) =
        QuantizedDataset::from_row_major_f32(view, &kinds, &bin_unbundled, &det, &pool4).unwrap();
    let (qds_efb, map_efb) =
        QuantizedDataset::from_row_major_f32(view, &kinds, &bin_efb, &det, &pool4).unwrap();

    for (label, mode, precision, subsample) in [
        (
            "colwise-f32-full",
            ParallelMode::ForceColWise,
            GradHessPrecision::F32,
            1.0_f64,
        ),
        (
            "colwise-f32-sub75",
            ParallelMode::ForceColWise,
            GradHessPrecision::F32,
            0.75_f64,
        ),
        (
            "auto-f64-full",
            ParallelMode::Auto,
            GradHessPrecision::F64,
            1.0_f64,
        ),
    ] {
        let mut ref_unb_m: Option<GbdtModel> = None;
        let mut ref_unb_p: Option<Vec<f64>> = None;
        for (nt, pool) in [(1usize, &pool1), (4, &pool4), (16, &pool16)] {
            let mut cfg = BoostingConfig::default()
                .with_objective(ObjectiveSpec::L2)
                .with_n_estimators(3)
                .with_learning_rate(0.1)
                .with_leaf_wise(31, Some(6))
                .with_min_child_samples(20)
                .with_reg_lambda(1.0)
                .with_threads(nt)
                .with_parallel_mode(mode)
                .with_grad_hess_precision(precision)
                .with_deterministic(true);
            cfg.subsample = subsample;
            cfg.determinism = det;

            let m_unb = GbdtBooster::new(cfg.clone())
                .unwrap()
                .fit_quantized_with_pool(&qds_unb, &map_unb, &y, FitOptions::default(), pool)
                .unwrap();
            let p_unb = m_unb.predict_row_major_f32(view).unwrap();

            let m_efb = GbdtBooster::new(cfg)
                .unwrap()
                .fit_quantized_with_pool(&qds_efb, &map_efb, &y, FitOptions::default(), pool)
                .unwrap();
            let p_efb = m_efb.predict_row_major_f32(view).unwrap();

            // 0-ULP Unbundled == Lossless EFB at N = 20_480 > 16_384!
            assert_eq!(
                m_unb.ensemble(),
                m_efb.ensemble(),
                "{label} ({nt}T): Unbundled != Lossless EFB ensemble"
            );
            assert_bits_eq(
                &p_unb,
                &p_efb,
                &format!("{label} ({nt}T): Unbundled != Lossless EFB preds"),
            );

            if let (Some(m0), Some(p0)) = (&ref_unb_m, &ref_unb_p) {
                assert_eq!(
                    m0.ensemble(),
                    m_unb.ensemble(),
                    "{label}: 1T != {nt}T ensemble"
                );
                assert_bits_eq(p0, &p_unb, &format!("{label}: 1T != {nt}T preds"));
            } else {
                ref_unb_m = Some(m_unb);
                ref_unb_p = Some(p_unb);
            }
        }
    }

    // 2. Wide P = 72 (> 256 KiB slot) at N = 20_480 directly exercising `build_row_tiled_col_wise`
    //    in BOTH `deterministic = true` (1T == 4T == 16T) and `deterministic = false` (same-T 0-ULP).
    let n_wide_cols = 72usize;
    let mut x_wide = vec![0.0_f32; n_rows * n_wide_cols];
    let mut y_wide = vec![0.0_f32; n_rows];
    for (r, y_slot) in y_wide.iter_mut().enumerate().take(n_rows) {
        let base = r * n_wide_cols;
        let mut s = 0.0_f64;
        for c in 0..n_wide_cols {
            let v = (rng.next_f64() * 12.0 - 6.0) as f32;
            x_wide[base + c] = v;
            if c < 8 {
                s += f64::from(v) * if c % 2 == 0 { 0.3 } else { -0.25 };
            }
        }
        *y_slot = s as f32;
    }
    let wide_view = RowMajorView::try_new(&x_wide, n_rows, n_wide_cols).unwrap();
    let wide_kinds = vec![FeatureKind::Numerical; n_wide_cols];
    let (qds_wide, map_wide) = QuantizedDataset::from_row_major_f32(
        wide_view,
        &wide_kinds,
        &BinningConfig::default(),
        &det,
        &pool4,
    )
    .unwrap();

    let mut det_ref: Option<Vec<f64>> = None;
    for (nt, pool) in [(1usize, &pool1), (4, &pool4), (16, &pool16)] {
        let mut cfg = BoostingConfig::default()
            .with_objective(ObjectiveSpec::L2)
            .with_n_estimators(3)
            .with_learning_rate(0.1)
            .with_leaf_wise(15, Some(5))
            .with_min_child_samples(20)
            .with_threads(nt)
            .with_parallel_mode(ParallelMode::Auto)
            .with_deterministic(true);
        cfg.determinism = det;
        let m = GbdtBooster::new(cfg)
            .unwrap()
            .fit_quantized_with_pool(&qds_wide, &map_wide, &y_wide, FitOptions::default(), pool)
            .unwrap();
        let p = m.predict_row_major_f32(wide_view).unwrap();
        if let Some(p0) = &det_ref {
            assert_bits_eq(p0, &p, &format!("wide72 row-tiled det: 1T != {nt}T"));
        } else {
            det_ref = Some(p);
        }
    }

    // Non-deterministic mode: same-thread-count 0-ULP determinism + close numerical parity to det.
    for (nt, pool) in [(4usize, &pool4), (16, &pool16)] {
        let mut cfg = BoostingConfig::default()
            .with_objective(ObjectiveSpec::L2)
            .with_n_estimators(3)
            .with_learning_rate(0.1)
            .with_leaf_wise(15, Some(5))
            .with_min_child_samples(20)
            .with_threads(nt)
            .with_parallel_mode(ParallelMode::ForceColWise)
            .with_deterministic(false);
        cfg.determinism.seed = det.seed;
        cfg.determinism.deterministic_row_block_size = det.deterministic_row_block_size;

        let m_a = GbdtBooster::new(cfg.clone())
            .unwrap()
            .fit_quantized_with_pool(&qds_wide, &map_wide, &y_wide, FitOptions::default(), pool)
            .unwrap();
        let m_b = GbdtBooster::new(cfg)
            .unwrap()
            .fit_quantized_with_pool(&qds_wide, &map_wide, &y_wide, FitOptions::default(), pool)
            .unwrap();
        let p_a = m_a.predict_row_major_f32(wide_view).unwrap();
        let p_b = m_b.predict_row_major_f32(wide_view).unwrap();
        assert_bits_eq(&p_a, &p_b, &format!("wide72 row-tiled nondet {nt}T repeat"));
        let max_diff = p_a
            .iter()
            .zip(det_ref.as_ref().unwrap().iter())
            .map(|(a, b)| (a - b).abs())
            .fold(0.0_f64, f64::max);
        assert!(
            max_diff < 1e-8,
            "wide72 row-tiled nondet {nt}T diverged from det: max_diff={max_diff:.3e}"
        );
    }
}

#[test]
fn wp6b_vector_leaf_k20_two_stripe_and_k_tile_independent_oracle_zero_ulp() {
    use arborsum_core::config::{GradHessPrecision, MultiOutputStrategy};
    use arborsum_core::types::{GradHess, HistBin};
    use arborsum_gbdt::TrainingTargets;

    // Exercises S2 (`k20-flattree-vl`):
    // - N = 5_000, P = 20 (> VECTOR_TWO_STRIPE_MAX_FEATS = 16), K = 20 outputs -> exercises
    //   single-pass L0 SIMD + `most_freq_bin`-skip `build_vector_exec_group` directly without
    //   redundant 2-stripe slot doubling.
    // - Mixed DenseU4, DenseU8, DenseU16 (max_bins=300), SparseU8, and Categorical columns.
    let n_rows = 5_000usize;
    let n_cols = 20usize;
    let k_out = 20usize;
    let mut rng = Xoshiro256PlusPlus::from_seed(0x6B20_F1A7_5000);
    let mut x = vec![0.0_f32; n_rows * n_cols];
    let mut y = vec![0.0_f32; n_rows * k_out];
    let mut kinds = vec![FeatureKind::Numerical; n_cols];
    kinds[18] = FeatureKind::Categorical { cardinality: 10 };
    kinds[19] = FeatureKind::Categorical { cardinality: 6 };

    for r in 0..n_rows {
        let row = &mut x[r * n_cols..(r + 1) * n_cols];
        for cell in row.iter_mut().take(4) {
            *cell = (rng.next_u64() % 12) as f32; // DenseU4
        }
        for cell in row.iter_mut().take(14).skip(4) {
            *cell = (rng.next_f64() * 10.0 - 5.0) as f32; // DenseU8 / DenseU16
        }
        for cell in row.iter_mut().take(18).skip(14) {
            if rng.next_u64() % 14 < 1 {
                *cell = (rng.next_f64() * 4.0 + 1.0) as f32; // SparseU8
            }
        }
        row[18] = (rng.next_u64() % 10) as f32;
        row[19] = (rng.next_u64() % 6) as f32;
        let base_s = f64::from(row[4]) * 0.7 - f64::from(row[5]) * 0.5 + f64::from(row[0]) * 0.2;
        for k in 0..k_out {
            let phase = (k as f64 + 1.0) * 0.17;
            y[r * k_out + k] = (base_s * phase.cos() + f64::from(row[6]) * phase.sin()) as f32;
        }
    }

    let view = RowMajorView::try_new(&x, n_rows, n_cols).unwrap();
    let det = DeterminismConfig {
        seed: 202_620,
        deterministic: true,
        deterministic_row_block_size: 1024,
    };
    let pool1 = ThreadPool::new(1).unwrap();
    let pool4 = ThreadPool::new(4).unwrap();
    let pool16 = ThreadPool::new(16).unwrap();

    let bin_cfg = BinningConfig {
        max_bin: 300,
        ..BinningConfig::default()
    };
    let (qds, mappers) =
        QuantizedDataset::from_row_major_f32(view, &kinds, &bin_cfg, &det, &pool4).unwrap();

    // 1. Independent scalar single-pass channel-by-channel oracle for 1-stump (2-leaf) MultiRMSE
    //    tree: shares ZERO histogram, SIMD, or split-scan code with `builder.rs`!
    let mut cfg_stump = BoostingConfig::default()
        .with_objective(ObjectiveSpec::MultiRMSE { num_targets: k_out })
        .with_multi_output_strategy(MultiOutputStrategy::VectorLeaf)
        .with_n_estimators(1)
        .with_learning_rate(1.0)
        .with_leaf_wise(2, Some(1))
        .with_min_child_samples(20)
        .with_reg_lambda(1.0)
        .with_threads(4)
        .with_deterministic(true);
    cfg_stump.determinism = det;

    let mut ws = GbdtWorkspace::try_new(&cfg_stump, &qds, &mappers, &pool4).unwrap();
    let targets = TrainingTargets::new(&y);
    ws.init_scores_vec_from_targets(&targets, None, &pool4)
        .unwrap();
    let init_scores = ws.scores().to_vec();
    let mut tree_buf =
        arborsum_gbdt::CompiledTreeBuffer::with_capacities_and_leaf_dim(8, 4, k_out as u32);
    ws.build_next_tree_into_buffer(0, 0, &qds, &mappers, &targets, &pool4, &mut tree_buf)
        .unwrap();

    // Independent oracle: compute MultiRmse f32 gradients `g = init - y, h = 1.0`, build exact
    // single-pass histograms for every numerical feature via naive nested loops, and find best split.
    let b_row = det.deterministic_row_block_size;
    let num_blocks = n_rows.div_ceil(b_row);
    let mut oracle_gh = vec![GradHess::default(); n_rows * k_out];
    let mut root_sums = vec![HistBin::zero(); k_out];
    for r in 0..n_rows {
        for k in 0..k_out {
            let g = (init_scores[r * k_out + k] - f64::from(y[r * k_out + k])) as f32;
            let gh = GradHess::new(g, 1.0_f32);
            oracle_gh[r * k_out + k] = gh;
        }
    }
    for blk in 0..num_blocks {
        let s = blk * b_row;
        let e = (s + b_row).min(n_rows);
        for k in 0..k_out {
            let mut bsum = HistBin::zero();
            for r in s..e {
                let gh = oracle_gh[r * k_out + k];
                bsum.sum_grad += f64::from(gh.grad);
                bsum.sum_hess += f64::from(gh.hess);
            }
            root_sums[k].sum_grad += bsum.sum_grad;
            root_sums[k].sum_hess += bsum.sum_hess;
        }
    }
    let lambda = 1.0_f64;
    let root_obj: f64 = root_sums
        .iter()
        .map(|s| (s.sum_grad * s.sum_grad) / (s.sum_hess + lambda))
        .sum();
    let mut oracle_best_gain = 0.0_f64;
    let mut oracle_best_feat = usize::MAX;
    let mut oracle_best_thr = 0u16;
    for f in 0..18 {
        let meta = &qds.column_metas()[f];
        let nb = usize::from(meta.num_bins);
        let mut h0 = vec![HistBin::zero(); nb * k_out];
        let mut c0 = vec![0u32; nb];
        for r in 0..n_rows {
            let b = usize::from(qds.bin_at(r, f).unwrap());
            c0[b] += 1;
            for k in 0..k_out {
                let gh = oracle_gh[r * k_out + k];
                h0[b * k_out + k].sum_grad += f64::from(gh.grad);
                h0[b * k_out + k].sum_hess += f64::from(gh.hess);
            }
        }
        let mut left_cnt = 0u32;
        let mut left_sum = vec![HistBin::zero(); k_out];
        for b in 0..nb.saturating_sub(1) {
            left_cnt += c0[b];
            let right_cnt = (n_rows as u32) - left_cnt;
            for k in 0..k_out {
                left_sum[k].sum_grad += h0[b * k_out + k].sum_grad;
                left_sum[k].sum_hess += h0[b * k_out + k].sum_hess;
            }
            if left_cnt < 20 || right_cnt < 20 {
                continue;
            }
            let mut gain_num = 0.0_f64;
            for k in 0..k_out {
                let lg = left_sum[k].sum_grad;
                let lh = left_sum[k].sum_hess;
                let rg = root_sums[k].sum_grad - lg;
                let rh = root_sums[k].sum_hess - lh;
                gain_num += (lg * lg) / (lh + lambda) + (rg * rg) / (rh + lambda);
            }
            let gain = 0.5 * (gain_num - root_obj);
            if gain > oracle_best_gain {
                oracle_best_gain = gain;
                oracle_best_feat = f;
                oracle_best_thr = b as u16;
            }
        }
    }
    let root_node = tree_buf.nodes[0];
    assert_eq!(
        root_node.feature as usize, oracle_best_feat,
        "K=20 VectorLeaf stump split feature != independent 2-stripe scalar oracle"
    );
    let actual_thr_f64 = root_node.threshold();
    let oracle_thr_f64 = mappers
        .get(oracle_best_feat)
        .unwrap()
        .numerical_upper_bounds()
        .unwrap()[usize::from(oracle_best_thr)];
    assert_eq!(
        actual_thr_f64.to_bits(),
        oracle_thr_f64.to_bits(),
        "K=20 VectorLeaf stump threshold != independent 2-stripe scalar oracle"
    );

    // 2. Full multi-tree 0-ULP 1T == 4T == 16T across F32/F64 & full/subsampled + nondet repeat.
    for (label, precision, subsample) in [
        ("vl-k20-f32-full", GradHessPrecision::F32, 1.0_f64),
        ("vl-k20-f32-sub80", GradHessPrecision::F32, 0.8_f64),
        ("vl-k20-f64-full", GradHessPrecision::F64, 1.0_f64),
    ] {
        let mut ref_scores: Option<Vec<f64>> = None;
        for (nt, pool) in [(1usize, &pool1), (4, &pool4), (16, &pool16)] {
            let mut cfg = BoostingConfig::default()
                .with_objective(ObjectiveSpec::MultiRMSE { num_targets: k_out })
                .with_multi_output_strategy(MultiOutputStrategy::VectorLeaf)
                .with_n_estimators(4)
                .with_learning_rate(0.1)
                .with_leaf_wise(15, Some(5))
                .with_min_child_samples(20)
                .with_reg_lambda(1.0)
                .with_threads(nt)
                .with_grad_hess_precision(precision)
                .with_deterministic(true);
            cfg.subsample = subsample;
            cfg.determinism = det;

            let mut w = GbdtWorkspace::try_new(&cfg, &qds, &mappers, pool).unwrap();
            w.init_scores_vec_from_targets(&targets, None, pool)
                .unwrap();
            let mut buf = arborsum_gbdt::CompiledTreeBuffer::with_capacities_and_leaf_dim(
                32,
                4,
                k_out as u32,
            );
            for iter in 0..4 {
                w.build_next_tree_into_buffer(iter, 0, &qds, &mappers, &targets, pool, &mut buf)
                    .unwrap();
            }
            let sc = w.scores().to_vec();
            assert!(
                sc.iter().all(|v| v.is_finite()),
                "{label} ({nt}T): non-finite score"
            );
            if let Some(s0) = &ref_scores {
                assert_bits_eq(s0, &sc, &format!("{label}: 1T != {nt}T scores"));
            } else {
                ref_scores = Some(sc);
            }
        }
    }
    // 3. Narrow high-row (`N = 32_768 >= VECTOR_TWO_STRIPE_MIN_ROWS`, `P = 8 <= 16`)
    //    `VectorLeaf` 2-stripe LPT sub-striping: verify `0`-ULP `1T == 4T == 16T`.
    let n2_rows = 32_768usize;
    let n2_cols = 8usize;
    let k2_out = 3usize;
    let mut x2 = vec![0.0_f32; n2_rows * n2_cols];
    let mut y2 = vec![0.0_f32; n2_rows * k2_out];
    for r in 0..n2_rows {
        let row = &mut x2[r * n2_cols..(r + 1) * n2_cols];
        for cell in row.iter_mut() {
            *cell = (rng.next_f64() * 8.0 - 4.0) as f32;
        }
        let s = f64::from(row[0]) * 0.6 - f64::from(row[1]) * 0.4 + f64::from(row[2]) * 0.2;
        for k in 0..k2_out {
            y2[r * k2_out + k] = (s * (k as f64 + 1.0) * 0.35) as f32;
        }
    }
    let view2 = RowMajorView::try_new(&x2, n2_rows, n2_cols).unwrap();
    let kinds2 = vec![FeatureKind::Numerical; n2_cols];
    let (qds2, mappers2) = QuantizedDataset::from_row_major_f32(
        view2,
        &kinds2,
        &BinningConfig::default(),
        &det,
        &pool4,
    )
    .unwrap();
    let targets2 = TrainingTargets::new(&y2);
    let mut ref_narrow_2stripe: Option<Vec<f64>> = None;
    for (nt, pool) in [(1usize, &pool1), (4, &pool4), (16, &pool16)] {
        let mut cfg2 = BoostingConfig::default()
            .with_objective(ObjectiveSpec::MultiRMSE {
                num_targets: k2_out,
            })
            .with_multi_output_strategy(MultiOutputStrategy::VectorLeaf)
            .with_n_estimators(2)
            .with_learning_rate(0.1)
            .with_leaf_wise(7, Some(3))
            .with_min_child_samples(20)
            .with_reg_lambda(1.0)
            .with_threads(nt)
            .with_deterministic(true);
        cfg2.determinism = det;

        let mut w2 = GbdtWorkspace::try_new(&cfg2, &qds2, &mappers2, pool).unwrap();
        w2.init_scores_vec_from_targets(&targets2, None, pool)
            .unwrap();
        let mut buf2 =
            arborsum_gbdt::CompiledTreeBuffer::with_capacities_and_leaf_dim(16, 4, k2_out as u32);
        for iter in 0..2 {
            w2.build_next_tree_into_buffer(iter, 0, &qds2, &mappers2, &targets2, pool, &mut buf2)
                .unwrap();
        }
        let sc2 = w2.scores().to_vec();
        assert!(sc2.iter().all(|v| v.is_finite()));
        if let Some(s0) = &ref_narrow_2stripe {
            assert_bits_eq(s0, &sc2, &format!("vl-narrow-2stripe-32k: 1T != {nt}T"));
        } else {
            ref_narrow_2stripe = Some(sc2);
        }
    }
}

#[test]
fn wp6b_gamma_unified_two_stripe_10k_zero_ulp_1t_4t_16t_and_adversarial_scales() {
    // 1. S3 Gamma workload: N = 10_000, P = 24 (L2-resident single-pass ColWise with full SMT
    //    threads and ping-pong partition; `70k` 2-stripe ColWise is covered in
    //    `two_stripe_70k_rows_col_wise_det_1t_to_14t_and_unbundled_vs_lossless_efb_zero_ulp`).
    let n_rows = 10_000usize;
    let n_cols = 24usize;
    let mut rng = Xoshiro256PlusPlus::from_seed(0x6B3B_6A44_1000);
    let mut x = vec![0.0_f32; n_rows * n_cols];
    let mut y = vec![0.0_f32; n_rows];

    for (r, y_slot) in y.iter_mut().enumerate().take(n_rows) {
        let base = r * n_cols;
        let mut eta = 0.0_f64;
        for c in 0..n_cols {
            let v = (rng.next_f64() * 4.0 - 2.0) as f32;
            x[base + c] = v;
            if c < 6 {
                eta += f64::from(v) * if c % 2 == 0 { 0.25 } else { -0.2 };
            }
        }
        let mu = eta.clamp(-3.0, 3.0).exp();
        let jitter = 0.7 + 0.6 * rng.next_f64();
        *y_slot = (mu * jitter).max(1e-3) as f32;
    }

    let view = RowMajorView::try_new(&x, n_rows, n_cols).unwrap();
    let kinds = vec![FeatureKind::Numerical; n_cols];
    let det = DeterminismConfig {
        seed: 202_633,
        deterministic: true,
        deterministic_row_block_size: 2048,
    };
    let pool1 = ThreadPool::new(1).unwrap();
    let pool4 = ThreadPool::new(4).unwrap();
    let pool16 = ThreadPool::new(16).unwrap();

    let (qds, mappers) =
        QuantizedDataset::from_row_major_f32(view, &kinds, &BinningConfig::default(), &det, &pool4)
            .unwrap();

    for (label, subsample) in [("gamma-10k-full", 1.0_f64), ("gamma-10k-sub80", 0.8_f64)] {
        let mut ref_m: Option<GbdtModel> = None;
        let mut ref_p: Option<Vec<f64>> = None;
        for (nt, pool) in [(1usize, &pool1), (4, &pool4), (16, &pool16)] {
            let mut cfg = BoostingConfig::default()
                .with_objective(ObjectiveSpec::Gamma)
                .with_n_estimators(5)
                .with_learning_rate(0.08)
                .with_leaf_wise(31, Some(6))
                .with_min_child_samples(20)
                .with_reg_lambda(1.0)
                .with_threads(nt)
                .with_parallel_mode(ParallelMode::Auto)
                .with_deterministic(true);
            cfg.subsample = subsample;
            cfg.determinism = det;

            let m = GbdtBooster::new(cfg)
                .unwrap()
                .fit_quantized_with_pool(&qds, &mappers, &y, FitOptions::default(), pool)
                .unwrap();
            let p = m.predict_row_major_f32(view).unwrap();
            assert!(
                p.iter().all(|v| v.is_finite() && *v > 0.0),
                "{label} ({nt}T): non-finite or non-positive Gamma prediction"
            );
            if let (Some(m0), Some(p0)) = (&ref_m, &ref_p) {
                assert_eq!(m0.ensemble(), m.ensemble(), "{label}: 1T != {nt}T ensemble");
                assert_bits_eq(p0, &p, &format!("{label}: 1T != {nt}T preds"));
            } else {
                ref_m = Some(m);
                ref_p = Some(p);
            }
        }

        // Non-deterministic same-thread-count 0-ULP determinism.
        let mut cfg_nd = BoostingConfig::default()
            .with_objective(ObjectiveSpec::Gamma)
            .with_n_estimators(5)
            .with_learning_rate(0.08)
            .with_leaf_wise(31, Some(6))
            .with_min_child_samples(20)
            .with_reg_lambda(1.0)
            .with_threads(16)
            .with_parallel_mode(ParallelMode::Auto)
            .with_deterministic(false);
        cfg_nd.subsample = subsample;
        cfg_nd.determinism.seed = det.seed;
        cfg_nd.determinism.deterministic_row_block_size = det.deterministic_row_block_size;
        let m_nd1 = GbdtBooster::new(cfg_nd.clone())
            .unwrap()
            .fit_quantized_with_pool(&qds, &mappers, &y, FitOptions::default(), &pool16)
            .unwrap();
        let m_nd2 = GbdtBooster::new(cfg_nd)
            .unwrap()
            .fit_quantized_with_pool(&qds, &mappers, &y, FitOptions::default(), &pool16)
            .unwrap();
        assert_bits_eq(
            &m_nd1.predict_row_major_f32(view).unwrap(),
            &m_nd2.predict_row_major_f32(view).unwrap(),
            &format!("{label}: nondet 16T repeat"),
        );
    }

    // 2. Adversarial numerical scales (1e-50, 1e-9, 1.0, 1e8, 1e13, ±2^40 cancellation, ±0.0,
    //    subnormals, constant & all-NaN columns) on L2 across 1T == 4T == 16T.
    let adv_n = 1_024usize;
    let adv_p = 12usize;
    let mut adv_x = vec![0.0_f32; adv_n * adv_p];
    for r in 0..adv_n {
        let row = &mut adv_x[r * adv_p..(r + 1) * adv_p];
        row[0] = f32::NAN; // all-NaN column
        row[1] = 42.0; // constant column
        row[2] = if r % 2 == 0 { -0.0 } else { 0.0 };
        row[3] = f32::from_bits(1 + (r as u32 % 7)); // subnormals
        for cell in row.iter_mut().take(adv_p).skip(4) {
            *cell = if rng.next_u64() % 10 < 1 {
                f32::NAN
            } else {
                (rng.next_f64() * 6.0 - 3.0) as f32
            };
        }
    }
    let adv_view = RowMajorView::try_new(&adv_x, adv_n, adv_p).unwrap();
    let adv_kinds = vec![FeatureKind::Numerical; adv_p];
    let adv_det = DeterminismConfig {
        seed: 9001,
        deterministic: true,
        deterministic_row_block_size: 256,
    };
    let (adv_qds, adv_map) = QuantizedDataset::from_row_major_f32(
        adv_view,
        &adv_kinds,
        &BinningConfig::default(),
        &adv_det,
        &pool4,
    )
    .unwrap();

    for &scale in &[1e-50_f64, 1e-9, 1.0, 1e8, 1e13] {
        let mut adv_y = vec![0.0_f64; adv_n];
        for (r, slot) in adv_y.iter_mut().enumerate() {
            let base = if r == 0 {
                (1u64 << 40) as f64
            } else if r == 1 {
                -((1u64 << 40) as f64)
            } else {
                (r as f64 % 11.0) - 5.0
            };
            *slot = if scale >= 1e8 {
                ((r as f64 % 11.0) - 5.0) * scale
            } else {
                base * scale
            };
        }
        let targets = arborsum_gbdt::TrainingTargets::new_f64(&adv_y);
        let mut ref_sc: Option<Vec<f64>> = None;
        for (nt, pool) in [(1usize, &pool1), (4, &pool4), (16, &pool16)] {
            let mut cfg = BoostingConfig::default()
                .with_objective(ObjectiveSpec::L2)
                .with_n_estimators(3)
                .with_learning_rate(0.1)
                .with_leaf_wise(15, Some(4))
                .with_min_child_samples(8)
                .with_threads(nt)
                .with_grad_hess_precision(arborsum_core::config::GradHessPrecision::F64)
                .with_deterministic(true);
            cfg.determinism = adv_det;
            let mut ws = GbdtWorkspace::try_new(&cfg, &adv_qds, &adv_map, pool).unwrap();
            ws.init_scores_from_targets(&targets, None, pool).unwrap();
            let mut buf = arborsum_gbdt::CompiledTreeBuffer::with_max_leaves(32);
            for iter in 0..3 {
                ws.build_next_tree_into_buffer(
                    iter, 0, &adv_qds, &adv_map, &targets, pool, &mut buf,
                )
                .unwrap();
            }
            let sc = ws.scores().to_vec();
            assert!(
                sc.iter().all(|v| v.is_finite()),
                "adversarial scale {scale:e} ({nt}T): non-finite score"
            );
            if let Some(s0) = &ref_sc {
                assert_bits_eq(
                    s0,
                    &sc,
                    &format!("adversarial scale {scale:e}: 1T != {nt}T"),
                );
            } else {
                ref_sc = Some(sc);
            }
        }
    }
}
