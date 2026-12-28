//! Unified v0.3 Wave C2a independent oracle & adversarial verification suite:
//!
//! 1. Central finite-difference verification (`<= 1e-7`) for `Gamma`, `MultiRMSE`,
//!    `MultiQuantile`, and `NormalNLL`, including adversarial `1e-50..1e13` scales,
//!    exact zero-variance `NormalNLL`, fail-closed `y <= 0` for `Gamma`, and `0`-ULP `1T == NT`.
//! 2. Standalone independent brute-force oblivious level-split oracle (ZERO histograms,
//!    ZERO EFB, ZERO `parent - smaller` subtraction, ZERO shared split helpers) verifying
//!    scalar (`K = 1`) and vector-leaf (`K = 3, 4, 7`) oblivious trees with empty cells,
//!    numerical + `NaN` + categorical (`<= max_cat_to_onehot` and Fisher), `l1`/`l2`/
//!    `max_delta_step`/`path_smooth`, `monotone_constraints`, `interaction_constraints`,
//!    EFB on vs off, and `2^20` cancellation-triggering `1e12` outlier sample weights.
//! 3. Independent vector-leaf `FlatTree` oracle (`LeafWise`/`DepthWise`) across `MultiRMSE`,
//!    `MultiQuantile`, `NormalNLL`, and `MulticlassSoftmax`, verifying prediction parity
//!    and `update_quantized_scores_for_last_tree`.
//! 4. Custom `Objective` / `Metric` core substrate hooks (`target_cols`, `validate_config`,
//!    `row_indices`, `ObjectiveScratch`, `EvalScratch`) with zero-allocation hot loops.
//! 5. Strict `0`-ULP `1T == 4T == 14T` determinism and `CountingAllocator == 0` hot-loop
//!    verification across `Oblivious` + `VectorLeaf` + `MultiQuantile` + `NormalNLL` +
//!    custom stateful objectives/metrics.

use core::alloc::{GlobalAlloc, Layout};
use core::sync::atomic::{AtomicBool, AtomicUsize, Ordering};
use std::alloc::System;
use std::sync::RwLock;

use arborsum_core::binning::{BinMapperKind, BinMappers};
use arborsum_core::config::{
    BinningConfig, BoostingConfig, BoostingType, DeterminismConfig, GradHessPrecision,
    MultiOutputStrategy, ObjectiveSpec, ParallelMode, ParallelismConfig, RegularizationConfig,
    TreeGrowthConfig, TreeGrowthPolicy,
};
use arborsum_core::dataset::{QuantizedDataset, RowBlockView, RowMajorView};
use arborsum_core::error::{ArborError, Result};
use arborsum_core::kernels::objective::{
    GAMMA_SCORE_CLAMP, HALF_LN_2PI, NORMAL_NLL_LOG_SIGMA_HESS_FLOOR, NORMAL_NLL_LOG_SIGMA_MAX,
    NORMAL_NLL_LOG_SIGMA_MIN, NORMAL_NLL_MU_HESS_FLOOR, gamma_loss_sample,
    normal_nll_grad_hess_f64, normal_nll_loss_sample,
};
use arborsum_core::parallel::ThreadPool;
use arborsum_core::rng::SplitMix64;
use arborsum_core::tree::{ObliviousTree, PostTransform, TreeEnsemble};
use arborsum_core::types::{FeatureKind, GradHess, GradHessF64, HistBin};
use arborsum_gbdt::{
    CompiledObliviousTreeBuffer, CompiledTreeBuffer, EvalScratch, EvalSet, EvalTargets, FitOptions,
    GammaDeviance, GammaObjective, GbdtBooster, GbdtWorkspace, LeafRenewalContext, Metric,
    MultiPinball, MultiQuantileObjective, MultiRmse, MultiRmseObjective, NormalNll,
    NormalNllObjective, Objective, ObjectiveScratch, QuantileObjective, TrainingTargets,
};

struct CountingAllocator;

static TRACKING: AtomicBool = AtomicBool::new(false);
static ALLOC_CALLS: AtomicUsize = AtomicUsize::new(0);
static REALLOC_CALLS: AtomicUsize = AtomicUsize::new(0);
/// Coordinates normal parallel tests (`read()`) with global allocation counting (`write()`),
/// ensuring zero cross-test interference while still capturing all worker-thread allocations.
static TEST_PHASE_LOCK: RwLock<()> = RwLock::new(());

// SAFETY: Every method delegates directly to `std::alloc::System` with identical arguments
// after updating lock-free atomic counters.
unsafe impl GlobalAlloc for CountingAllocator {
    unsafe fn alloc(&self, layout: Layout) -> *mut u8 {
        if TRACKING.load(Ordering::Relaxed) {
            ALLOC_CALLS.fetch_add(1, Ordering::Relaxed);
        }
        // SAFETY: Caller upholds the `GlobalAlloc::alloc` contract for `layout`.
        unsafe { System.alloc(layout) }
    }

    unsafe fn dealloc(&self, ptr: *mut u8, layout: Layout) {
        // SAFETY: Caller upholds the `GlobalAlloc::dealloc` contract for `(ptr, layout)`.
        unsafe { System.dealloc(ptr, layout) }
    }

    unsafe fn alloc_zeroed(&self, layout: Layout) -> *mut u8 {
        if TRACKING.load(Ordering::Relaxed) {
            ALLOC_CALLS.fetch_add(1, Ordering::Relaxed);
        }
        // SAFETY: Caller upholds the `GlobalAlloc::alloc_zeroed` contract for `layout`.
        unsafe { System.alloc_zeroed(layout) }
    }

    unsafe fn realloc(&self, ptr: *mut u8, layout: Layout, new_size: usize) -> *mut u8 {
        if TRACKING.load(Ordering::Relaxed) {
            REALLOC_CALLS.fetch_add(1, Ordering::Relaxed);
        }
        // SAFETY: Caller upholds the `GlobalAlloc::realloc` contract for `(ptr, layout, new_size)`.
        unsafe { System.realloc(ptr, layout, new_size) }
    }
}

#[global_allocator]
static GLOBAL: CountingAllocator = CountingAllocator;

#[inline]
fn next_unit_f64(rng: &mut SplitMix64) -> f64 {
    ((rng.next_u64() >> 11) as f64) * (1.0 / ((1u64 << 53) as f64))
}

fn det_cfg(seed: u64) -> DeterminismConfig {
    DeterminismConfig {
        seed,
        deterministic: true,
        deterministic_row_block_size: 64,
    }
}

fn assert_slice_bits_eq(label: &str, a: &[f64], b: &[f64]) {
    assert_eq!(a.len(), b.len(), "{label}: length mismatch");
    for (i, (&x, &y)) in a.iter().zip(b.iter()).enumerate() {
        assert_eq!(
            x.to_bits(),
            y.to_bits(),
            "{label}[{i}]: bit mismatch {x:?} vs {y:?}"
        );
    }
}

fn assert_gh_bits_eq(label: &str, a: &[GradHess], b: &[GradHess]) {
    assert_eq!(a.len(), b.len(), "{label}: length mismatch");
    for (i, (&x, &y)) in a.iter().zip(b.iter()).enumerate() {
        assert_eq!(
            (x.grad.to_bits(), x.hess.to_bits()),
            (y.grad.to_bits(), y.hess.to_bits()),
            "{label}[{i}]: bit mismatch {x:?} vs {y:?}"
        );
    }
}

fn assert_gh64_bits_eq(label: &str, a: &[GradHessF64], b: &[GradHessF64]) {
    assert_eq!(a.len(), b.len(), "{label}: length mismatch");
    for (i, (&x, &y)) in a.iter().zip(b.iter()).enumerate() {
        assert_eq!(
            (x.grad.to_bits(), x.hess.to_bits()),
            (y.grad.to_bits(), y.hess.to_bits()),
            "{label}[{i}]: bit mismatch {x:?} vs {y:?}"
        );
    }
}

// ============================================================================
// 1. Gamma + GammaDeviance: FD (<= 1e-7), fail-closed y <= 0, 1T == NT
// ============================================================================

#[test]
fn gamma_objective_and_metric_fd_validation_and_determinism() {
    let _guard = TEST_PHASE_LOCK.read().unwrap_or_else(|e| e.into_inner());
    let pool1 = ThreadPool::new(1).unwrap();
    let pool4 = ThreadPool::new(4).unwrap();
    let det = det_cfg(101);
    let obj = GammaObjective;
    let metric = GammaDeviance;

    assert_eq!(obj.target_cols(), 1);
    assert_eq!(obj.num_outputs(), 1);
    assert_eq!(obj.post_transform(), PostTransform::Exp);
    assert_eq!(metric.target_cols(), 1);

    // Fail-closed y <= 0 / NaN / inf rejection on BOTH Objective and Metric.
    for bad_y in [0.0_f64, -0.0, -1e-9, -5.0, f64::NAN, f64::INFINITY] {
        let y = [1.0, bad_y, 2.0];
        let scores = [0.1, 0.2, 0.3];
        let tt = TrainingTargets::new_f64(&y);
        assert!(
            obj.validate_targets(&tt, 3).is_err(),
            "GammaObjective must reject y={bad_y:?}"
        );
        let et = EvalTargets::new_f64(&y);
        assert!(
            metric.evaluate(&scores, &et, &pool1).is_err(),
            "GammaDeviance must reject y={bad_y:?}"
        );
    }

    // Central finite-difference check (<= 1e-7) across interior scores and weights (incl w=0).
    let y = [0.25_f64, 1.5, 12.0, 0.01, 4.75, 100.0, 3.2, 0.5];
    let w = [1.0_f64, 2.5, 0.0, 0.75, 3.0, 0.1, 1.25, 4.0];
    let scores = [-3.0_f64, 0.4, 2.5, -4.5, 1.2, 4.1, 0.0, -0.8];
    let tt = TrainingTargets::new_f64(&y).with_weights_f64(&w);
    obj.validate_targets(&tt, y.len()).unwrap();

    let mut gh64_1 = vec![GradHessF64::default(); y.len()];
    let mut gh64_4 = vec![GradHessF64::default(); y.len()];
    let mut gh32_1 = vec![GradHess::default(); y.len()];
    let mut gh32_4 = vec![GradHess::default(); y.len()];
    obj.compute_all_gradients_f64(&scores, &tt, &mut gh64_1, &pool1)
        .unwrap();
    obj.compute_all_gradients_f64(&scores, &tt, &mut gh64_4, &pool4)
        .unwrap();
    obj.compute_all_gradients(&scores, &tt, &mut gh32_1, &pool1)
        .unwrap();
    obj.compute_all_gradients(&scores, &tt, &mut gh32_4, &pool4)
        .unwrap();
    assert_gh64_bits_eq("gamma gh64 1T==4T", &gh64_1, &gh64_4);
    assert_gh_bits_eq("gamma gh32 1T==4T", &gh32_1, &gh32_4);

    let eps_g = 1e-6_f64;
    let eps_h = 1e-4_f64;
    for i in 0..y.len() {
        if w[i] == 0.0 {
            assert_eq!(gh64_1[i].grad, 0.0);
            assert_eq!(gh64_1[i].hess, 0.0);
            assert_eq!(gh32_1[i].grad, 0.0);
            assert_eq!(gh32_1[i].hess, 0.0);
            continue;
        }
        let lp = w[i] * gamma_loss_sample(y[i], scores[i] + eps_g);
        let lm = w[i] * gamma_loss_sample(y[i], scores[i] - eps_g);
        let fd_g = (lp - lm) / (2.0 * eps_g);

        let l0 = w[i] * gamma_loss_sample(y[i], scores[i]);
        let lph = w[i] * gamma_loss_sample(y[i], scores[i] + eps_h);
        let lmh = w[i] * gamma_loss_sample(y[i], scores[i] - eps_h);
        let fd_h = (lph - 2.0 * l0 + lmh) / (eps_h * eps_h);

        let g_err = (gh64_1[i].grad - fd_g).abs();
        let h_err = (gh64_1[i].hess - fd_h).abs();
        assert!(
            g_err <= 1e-7 * gh64_1[i].grad.abs().max(1.0),
            "gamma fd_g[{i}]: got {} vs fd {} (err={g_err})",
            gh64_1[i].grad,
            fd_g
        );
        assert!(
            h_err <= 1e-7 * gh64_1[i].hess.abs().max(1.0),
            "gamma fd_h[{i}]: got {} vs fd {} (err={h_err})",
            gh64_1[i].hess,
            fd_h
        );
    }

    // Extreme score clamping safety (`|f| > GAMMA_SCORE_CLAMP`) must remain finite with no NaN.
    let ext_scores = [-100.0, -GAMMA_SCORE_CLAMP, GAMMA_SCORE_CLAMP, 100.0];
    let ext_y = [1.0, 2.0, 3.0, 4.0];
    let ext_tt = TrainingTargets::new_f64(&ext_y);
    let mut ext_gh = vec![GradHessF64::default(); 4];
    obj.compute_all_gradients_f64(&ext_scores, &ext_tt, &mut ext_gh, &pool1)
        .unwrap();
    for (i, gh) in ext_gh.iter().enumerate() {
        assert!(
            gh.grad.is_finite() && gh.hess.is_finite() && gh.hess > 0.0,
            "gamma extreme score[{i}] non-finite: {gh:?}"
        );
    }

    // Exact init_scores == ln(weighted_mean(y)) + 1T == 4T.
    let init1 = obj.init_scores(&tt, &det, &pool1).unwrap();
    let init4 = obj.init_scores(&tt, &det, &pool4).unwrap();
    assert_slice_bits_eq("gamma init 1T==4T", &init1, &init4);
    let sum_wy: f64 = y.iter().zip(w.iter()).map(|(&yi, &wi)| yi * wi).sum();
    let sum_w: f64 = w.iter().sum();
    assert!((init1[0] - (sum_wy / sum_w).ln()).abs() <= 1e-14);

    // Exact 0.0 deviance when f_i = ln(y_i), plus 1T == 4T on general scores.
    let exact_scores: Vec<f64> = y.iter().map(|&yi| yi.ln()).collect();
    let et = EvalTargets::new_f64(&y).with_weights_f64(&w);
    let dev_exact = metric.evaluate(&exact_scores, &et, &pool1).unwrap();
    assert!(
        dev_exact.abs() <= 1e-14,
        "exact gamma deviance = {dev_exact}"
    );
    let dev1 = metric.evaluate(&scores, &et, &pool1).unwrap();
    let dev4 = metric.evaluate(&scores, &et, &pool4).unwrap();
    assert_eq!(dev1.to_bits(), dev4.to_bits());
    let loss1 = obj.eval_loss(&scores, &tt, &det, &pool1).unwrap();
    let loss4 = obj.eval_loss(&scores, &tt, &det, &pool4).unwrap();
    assert_eq!(loss1.to_bits(), loss4.to_bits());

    // Adversarial scales 1e-50..1e13 in F64.
    for &scale in &[1e-50_f64, 1e-9, 1.0, 1e8, 1e13] {
        let ys = [scale, 2.0 * scale, 0.5 * scale, 3.0 * scale];
        let tts = TrainingTargets::new_f64(&ys);
        let init_s = obj.init_scores(&tts, &det, &pool1).unwrap();
        assert!(init_s[0].is_finite(), "gamma init scale={scale}");
        let sc = vec![init_s[0]; ys.len()];
        let mut ghs = vec![GradHessF64::default(); ys.len()];
        obj.compute_all_gradients_f64(&sc, &tts, &mut ghs, &pool1)
            .unwrap();
        assert!(ghs.iter().all(|g| g.grad.is_finite() && g.hess.is_finite()));
    }
}

// ============================================================================
// 2. MultiRMSE + MultiRmse: FD (<= 1e-7), 0-ULP scalar L2 parity, 1T == NT
// ============================================================================

#[test]
fn multi_rmse_objective_and_metric_fd_and_determinism() {
    let _guard = TEST_PHASE_LOCK.read().unwrap_or_else(|e| e.into_inner());
    let pool1 = ThreadPool::new(1).unwrap();
    let pool4 = ThreadPool::new(4).unwrap();
    let det = det_cfg(202);
    let k = 3usize;
    let n = 64usize;
    let obj = MultiRmseObjective::try_new(k).unwrap();
    let metric = MultiRmse::new(k).unwrap();

    assert_eq!(obj.target_cols(), k);
    assert_eq!(obj.num_outputs(), k);
    assert_eq!(metric.target_cols(), k);
    assert!(MultiRmseObjective::try_new(0).is_err());
    assert!(MultiRmseObjective::try_new(1).is_err());

    let mut rng = SplitMix64::new(202);
    let mut y = vec![0.0_f64; n * k];
    let mut scores = vec![0.0_f64; n * k];
    let mut w = vec![0.0_f64; n];
    for i in 0..n {
        w[i] = if i % 7 == 0 {
            0.0
        } else {
            0.2 + 3.0 * next_unit_f64(&mut rng)
        };
        for c in 0..k {
            y[i * k + c] = (next_unit_f64(&mut rng) - 0.5) * 20.0;
            scores[i * k + c] = (next_unit_f64(&mut rng) - 0.5) * 20.0;
        }
    }

    // Wrong target length must fail closed.
    let bad_tt = TrainingTargets::new_f64(&y[..n]);
    assert!(obj.validate_targets(&bad_tt, n).is_err());

    let tt = TrainingTargets::new_f64(&y).with_weights_f64(&w);
    obj.validate_targets(&tt, n).unwrap();

    let init1 = obj.init_scores(&tt, &det, &pool1).unwrap();
    let init4 = obj.init_scores(&tt, &det, &pool4).unwrap();
    assert_slice_bits_eq("multi_rmse init 1T==4T", &init1, &init4);

    let mut gh64_1 = vec![GradHessF64::default(); n * k];
    let mut gh64_4 = vec![GradHessF64::default(); n * k];
    obj.compute_all_gradients_f64(&scores, &tt, &mut gh64_1, &pool1)
        .unwrap();
    obj.compute_all_gradients_f64(&scores, &tt, &mut gh64_4, &pool4)
        .unwrap();
    assert_gh64_bits_eq("multi_rmse gh64 1T==4T", &gh64_1, &gh64_4);

    // Central FD on total potential Phi(F) = sum_i w_i * 0.5 * sum_c (f_{i,c} - y_{i,c})^2.
    let eps = 1e-6_f64;
    let eps_h = 1e-2_f64;
    for i in 0..12 {
        for c in 0..k {
            let gh = gh64_1[c * n + i];
            if w[i] == 0.0 {
                assert_eq!(gh.grad, 0.0);
                assert_eq!(gh.hess, 0.0);
                continue;
            }
            let f0 = scores[i * k + c];
            let yi = y[i * k + c];
            let loss = |f: f64| 0.5 * w[i] * (f - yi) * (f - yi);
            let fd_g = (loss(f0 + eps) - loss(f0 - eps)) / (2.0 * eps);
            let fd_h = (loss(f0 + eps_h) - 2.0 * loss(f0) + loss(f0 - eps_h)) / (eps_h * eps_h);
            assert!((gh.grad - fd_g).abs() <= 1e-7 * gh.grad.abs().max(1.0));
            assert!((gh.hess - fd_h).abs() <= 1e-7 * gh.hess.abs().max(1.0));
        }
    }

    // Metric oracle: sqrt( (1 / (K * sum_w)) * sum_i w_i * sum_c (f_{i,c} - y_{i,c})^2 ).
    let et = EvalTargets::new_f64(&y).with_weights_f64(&w);
    let m1 = metric.evaluate(&scores, &et, &pool1).unwrap();
    let m4 = metric.evaluate(&scores, &et, &pool4).unwrap();
    assert_eq!(m1.to_bits(), m4.to_bits());
    let sum_w: f64 = w.iter().sum();
    let mut sse = 0.0_f64;
    for i in 0..n {
        for c in 0..k {
            let d = scores[i * k + c] - y[i * k + c];
            sse += w[i] * d * d;
        }
    }
    let expected_rmse = (sse / (k as f64 * sum_w)).sqrt();
    assert!((m1 - expected_rmse).abs() <= 1e-12 * expected_rmse.max(1.0));

    // Extreme scales 1e-50..1e13 in F64.
    for &scale in &[1e-50_f64, 1e-9, 1.0, 1e8, 1e13] {
        let ys = [scale, -2.0 * scale, 0.5 * scale, 3.0 * scale, scale, -scale];
        let tts = TrainingTargets::new_f64(&ys);
        let inits = obj.init_scores(&tts, &det, &pool1).unwrap();
        assert!(inits.iter().all(|v| v.is_finite()));
    }
}

// ============================================================================
// 3. MultiQuantile + MultiPinball: FD, 0-ULP Quantile parity, Leaf Renewal
// ============================================================================

/// Standalone independent brute-force regularized weighted quantile oracle (no shared helpers!).
#[allow(clippy::too_many_arguments)]
fn independent_weighted_quantile_oracle(
    residuals: &[f64],
    weights: &[f64],
    alpha: f64,
    reg_alpha: f64,
    path_smooth: f64,
    parent_weight: Option<f64>,
    max_delta_step: Option<f64>,
    min_bound: f64,
    max_bound: f64,
) -> f64 {
    let m = residuals.len();
    let mut pairs: Vec<(f64, f64)> = residuals
        .iter()
        .zip(weights.iter())
        .filter(|&(_, &w)| w > 0.0)
        .map(|(&r, &w)| (r, w))
        .collect();
    let w_raw = if pairs.is_empty() {
        0.0
    } else {
        if reg_alpha > 0.0 {
            pairs.push((0.0, reg_alpha));
        }
        pairs.sort_by(|a, b| a.0.total_cmp(&b.0));
        // Coalesce exact equal values.
        let mut uniq: Vec<(f64, f64)> = Vec::new();
        for (r, w) in pairs {
            if let Some(last) = uniq.last_mut()
                && last.0 == r
            {
                last.1 += w;
                continue;
            }
            uniq.push((r, w));
        }
        let sum_w: f64 = uniq.iter().map(|&(_, w)| w).sum();
        let target = alpha * sum_w;
        let mut cum = 0.0_f64;
        let mut ans = uniq.last().unwrap().0;
        for idx in 0..uniq.len() {
            cum += uniq[idx].1;
            if idx + 1 < uniq.len() && (cum - target).abs() <= 1e-12 * target {
                if reg_alpha > 0.0 && uniq[idx].0 <= 0.0 && 0.0 <= uniq[idx + 1].0 {
                    ans = 0.0;
                } else {
                    ans = (1.0 - alpha) * uniq[idx].0 + alpha * uniq[idx + 1].0;
                }
                break;
            }
            if cum >= target {
                ans = uniq[idx].0;
                break;
            }
        }
        ans
    };
    let mut w = w_raw;
    if let Some(mds) = max_delta_step
        && mds > 0.0
    {
        w = w.clamp(-mds, mds);
    }
    if path_smooth > 0.0
        && let Some(pw) = parent_weight
    {
        let n = m as f64;
        w = (n * w + path_smooth * pw) / (n + path_smooth);
    }
    w = w.clamp(min_bound, max_bound);
    if w == 0.0 { 0.0 } else { w }
}

#[test]
fn multi_quantile_objective_metric_fd_renewal_and_determinism() {
    let _guard = TEST_PHASE_LOCK.read().unwrap_or_else(|e| e.into_inner());
    let pool1 = ThreadPool::new(1).unwrap();
    let pool4 = ThreadPool::new(4).unwrap();
    let det = det_cfg(303);

    // Validation rejections: empty, non-ascending, duplicate, out-of-range.
    assert!(MultiQuantileObjective::try_new(vec![]).is_err());
    assert!(MultiQuantileObjective::try_new(vec![0.0, 0.5]).is_err());
    assert!(MultiQuantileObjective::try_new(vec![0.5, 1.0]).is_err());
    assert!(MultiQuantileObjective::try_new(vec![0.5, 0.5]).is_err());
    assert!(MultiQuantileObjective::try_new(vec![0.8, 0.2]).is_err());
    assert!(MultiQuantileObjective::try_new(vec![0.2, f64::NAN]).is_err());

    let alphas = vec![0.1, 0.5, 0.9];
    let k = alphas.len();
    let n = 48usize;
    let obj = MultiQuantileObjective::try_new(alphas.clone()).unwrap();
    let metric = MultiPinball::new(alphas.clone()).unwrap();
    assert_eq!(obj.target_cols(), 1);
    assert_eq!(obj.num_outputs(), k);
    assert_eq!(metric.target_cols(), 1);

    let mut rng = SplitMix64::new(303);
    let mut y = vec![0.0_f64; n];
    let mut scores = vec![0.0_f64; n * k];
    let mut w = vec![0.0_f64; n];
    for i in 0..n {
        y[i] = (next_unit_f64(&mut rng) - 0.5) * 10.0;
        w[i] = if i % 8 == 0 {
            0.0
        } else {
            0.3 + 2.0 * next_unit_f64(&mut rng)
        };
        for c in 0..k {
            // Keep strictly away from kink except explicit kink at i == 1, c == 1.
            let delta = if i == 1 && c == 1 {
                0.0
            } else if (i + c) % 2 == 0 {
                0.5 + next_unit_f64(&mut rng)
            } else {
                -(0.5 + next_unit_f64(&mut rng))
            };
            scores[i * k + c] = y[i] + delta;
        }
    }

    let tt = TrainingTargets::new_f64(&y).with_weights_f64(&w);
    let init1 = obj.init_scores(&tt, &det, &pool1).unwrap();
    let init4 = obj.init_scores(&tt, &det, &pool4).unwrap();
    assert_slice_bits_eq("multi_quantile init 1T==4T", &init1, &init4);

    // 0-ULP parity vs K standalone QuantileObjective instances!
    let mut gh64_1 = vec![GradHessF64::default(); n * k];
    let mut gh64_4 = vec![GradHessF64::default(); n * k];
    obj.compute_all_gradients_f64(&scores, &tt, &mut gh64_1, &pool1)
        .unwrap();
    obj.compute_all_gradients_f64(&scores, &tt, &mut gh64_4, &pool4)
        .unwrap();
    assert_gh64_bits_eq("multi_quantile gh64 1T==4T", &gh64_1, &gh64_4);

    for (c, &alpha) in alphas.iter().enumerate() {
        let q_single = QuantileObjective::try_new(alpha).unwrap();
        let q_init = q_single.init_scores(&tt, &det, &pool1).unwrap();
        assert_eq!(
            init1[c].to_bits(),
            q_init[0].to_bits(),
            "multi_quantile init[{c}] vs standalone Quantile"
        );
        let col_scores: Vec<f64> = (0..n).map(|i| scores[i * k + c]).collect();
        let mut q_gh = vec![GradHessF64::default(); n];
        q_single
            .compute_all_gradients_f64(&col_scores, &tt, &mut q_gh, &pool1)
            .unwrap();
        assert_gh64_bits_eq(
            "multi_quantile grad vs standalone Quantile",
            &gh64_1[c * n..(c + 1) * n],
            &q_gh,
        );
    }

    // Central FD at non-kink points (<= 1e-7) + exact kink check at i == 1, c == 1.
    assert_eq!(gh64_1[n + 1].grad, 0.0);
    assert_eq!(gh64_1[n + 1].hess, w[1]);
    let eps = 1e-6_f64;
    let pinball = |alpha: f64, r: f64| {
        if r >= 0.0 {
            alpha * r
        } else {
            (alpha - 1.0) * r
        }
    };
    for i in 0..16 {
        for (c, &alpha) in alphas.iter().enumerate() {
            if w[i] == 0.0 || (i == 1 && c == 1) {
                continue;
            }
            let f0 = scores[i * k + c];
            let fd_g = (w[i] * pinball(alpha, y[i] - (f0 + eps))
                - w[i] * pinball(alpha, y[i] - (f0 - eps)))
                / (2.0 * eps);
            let got = gh64_1[c * n + i].grad;
            assert!(
                (got - fd_g).abs() <= 1e-7 * got.abs().max(1.0),
                "multi_quantile fd[{i},{c}]: got {got} vs {fd_g}"
            );
        }
    }

    // Independent weighted quantile leaf renewal oracle across duplicates, l1, path_smooth,
    // bounds, empty oblivious cell (m == 0), and extreme 1e-50..1e13 scales!
    let leaf_rows: [u32; 7] = [0, 1, 2, 3, 4, 5, 6];
    let reg = RegularizationConfig {
        reg_alpha: 0.5,
        reg_lambda: 2.0,
        path_smooth: 3.0,
        max_delta_step: Some(4.0),
        ..RegularizationConfig::default()
    };
    let mut scratch = vec![(0.0_f64, 0.0_f64); leaf_rows.len() + 2];
    for (c, &alpha) in alphas.iter().enumerate() {
        let ctx = LeafRenewalContext {
            leaf_rows: &leaf_rows,
            scores: &scores,
            targets: &tt,
            goss_multipliers: None,
            regularization: &reg,
            parent_weight: Some(0.25),
            min_bound: -3.5,
            max_bound: 3.5,
            output_idx: c,
            num_outputs: k,
        };
        let got = obj.renew_leaf_value(0.0, &ctx, &mut scratch).unwrap();
        let res: Vec<f64> = leaf_rows
            .iter()
            .map(|&r| y[r as usize] - scores[r as usize * k + c])
            .collect();
        let wts: Vec<f64> = leaf_rows.iter().map(|&r| w[r as usize]).collect();
        let expected = independent_weighted_quantile_oracle(
            &res,
            &wts,
            alpha,
            reg.reg_alpha,
            reg.path_smooth,
            Some(0.25),
            reg.max_delta_step,
            -3.5,
            3.5,
        );
        assert!(
            (got - expected).abs() <= 1e-12,
            "renewal[{c}]: got {got} vs oracle {expected}"
        );

        // Empty oblivious cell (`leaf_rows = &[]`): zero NaNs, blends with parent_weight!
        let empty_ctx = LeafRenewalContext {
            leaf_rows: &[],
            ..ctx
        };
        let got_empty = obj.renew_leaf_value(0.0, &empty_ctx, &mut scratch).unwrap();
        let exp_empty = independent_weighted_quantile_oracle(
            &[],
            &[],
            alpha,
            reg.reg_alpha,
            reg.path_smooth,
            Some(0.25),
            reg.max_delta_step,
            -3.5,
            3.5,
        );
        assert!(got_empty.is_finite());
        assert!((got_empty - exp_empty).abs() <= 1e-14);
    }

    // Adversarial scales 1e-50..1e13 for leaf renewal (unregularized scale equivariance).
    let unreg = RegularizationConfig {
        reg_alpha: 0.0,
        reg_lambda: 1.0,
        path_smooth: 0.0,
        max_delta_step: None,
        ..RegularizationConfig::default()
    };
    for &scale in &[1e-50_f64, 1e-9, 1.0, 1e8, 1e13] {
        let ys = [1.0 * scale, 2.0 * scale, 3.0 * scale, 4.0 * scale];
        let scs = vec![0.0_f64; ys.len() * k];
        let tts = TrainingTargets::new_f64(&ys);
        let rows = [0u32, 1, 2, 3];
        let mut scr = vec![(0.0_f64, 0.0_f64); 8];
        for c in 0..k {
            let ctx = LeafRenewalContext {
                leaf_rows: &rows,
                scores: &scs,
                targets: &tts,
                goss_multipliers: None,
                regularization: &unreg,
                parent_weight: None,
                min_bound: f64::NEG_INFINITY,
                max_bound: f64::INFINITY,
                output_idx: c,
                num_outputs: k,
            };
            let v = obj.renew_leaf_value(0.0, &ctx, &mut scr).unwrap();
            assert!(v.is_finite(), "scale={scale} c={c} non-finite");
        }
    }

    // MultiPinball metric exact oracle + 1T == 4T.
    let et = EvalTargets::new_f64(&y).with_weights_f64(&w);
    let m1 = metric.evaluate(&scores, &et, &pool1).unwrap();
    let m4 = metric.evaluate(&scores, &et, &pool4).unwrap();
    assert_eq!(m1.to_bits(), m4.to_bits());
    let loss1 = obj.eval_loss(&scores, &tt, &det, &pool1).unwrap();
    let loss4 = obj.eval_loss(&scores, &tt, &det, &pool4).unwrap();
    assert_eq!(loss1.to_bits(), loss4.to_bits());
    assert!((m1 - loss1).abs() <= 1e-14);
}

// ============================================================================
// 4. NormalNLL + NormalNll: FD (<= 1e-7), clamping, Hessian floors, 1e-50..1e13
// ============================================================================

#[test]
fn normal_nll_objective_metric_fd_stability_and_determinism() {
    let _guard = TEST_PHASE_LOCK.read().unwrap_or_else(|e| e.into_inner());
    let pool1 = ThreadPool::new(1).unwrap();
    let pool4 = ThreadPool::new(4).unwrap();
    let det = det_cfg(404);
    let obj = NormalNllObjective;
    let metric = NormalNll;

    assert_eq!(obj.target_cols(), 1);
    assert_eq!(obj.num_outputs(), 2);
    assert_eq!(obj.post_transform(), PostTransform::Identity);
    assert_eq!(metric.target_cols(), 1);

    // Interior points spanning small |z| (triggers NORMAL_NLL_LOG_SIGMA_HESS_FLOOR) and large |z|.
    let y = [1.5_f64, -2.0, 0.0, 10.0, -5.0, 3.3, 0.5, -0.25];
    let w = [1.0_f64, 2.5, 0.0, 0.5, 3.0, 1.5, 0.75, 2.0];
    // Row-major `[mu_i, log_sigma_i]`.
    let scores = [
        1.501, 0.2, // tiny |z| -> triggers log_sigma hessian floor
        -0.5, 0.8, // moderate |z|
        0.1, -0.3, // w == 0
        7.0, 1.1, // larger |z|
        -9.5, -0.5, // large |z|
        3.3, 0.0, // exact z == 0 -> triggers log_sigma hessian floor
        -1.2, 2.0, 1.0, -1.5,
    ];
    let tt = TrainingTargets::new_f64(&y).with_weights_f64(&w);
    let mut gh64_1 = vec![GradHessF64::default(); y.len() * 2];
    let mut gh64_4 = vec![GradHessF64::default(); y.len() * 2];
    let mut gh32_1 = vec![GradHess::default(); y.len() * 2];
    let mut gh32_4 = vec![GradHess::default(); y.len() * 2];
    obj.compute_all_gradients_f64(&scores, &tt, &mut gh64_1, &pool1)
        .unwrap();
    obj.compute_all_gradients_f64(&scores, &tt, &mut gh64_4, &pool4)
        .unwrap();
    obj.compute_all_gradients(&scores, &tt, &mut gh32_1, &pool1)
        .unwrap();
    obj.compute_all_gradients(&scores, &tt, &mut gh32_4, &pool4)
        .unwrap();
    assert_gh64_bits_eq("normal_nll gh64 1T==4T", &gh64_1, &gh64_4);
    assert_gh_bits_eq("normal_nll gh32 1T==4T", &gh32_1, &gh32_4);

    let eps_g = 1e-6_f64;
    let eps_h_mu = 1e-3_f64;
    let eps_h_s = 1e-4_f64;
    let n = y.len();
    for i in 0..n {
        let gh_mu = gh64_1[i];
        let gh_ls = gh64_1[n + i];
        if w[i] == 0.0 {
            assert_eq!(gh_mu.grad, 0.0);
            assert_eq!(gh_mu.hess, 0.0);
            assert_eq!(gh_ls.grad, 0.0);
            assert_eq!(gh_ls.hess, 0.0);
            continue;
        }
        let mu = scores[2 * i];
        let s = scores[2 * i + 1];
        let l0 = normal_nll_loss_sample(y[i], mu, s);
        let fd_g_mu = (normal_nll_loss_sample(y[i], mu + eps_g, s)
            - normal_nll_loss_sample(y[i], mu - eps_g, s))
            / (2.0 * eps_g);
        let fd_g_s = (normal_nll_loss_sample(y[i], mu, s + eps_g)
            - normal_nll_loss_sample(y[i], mu, s - eps_g))
            / (2.0 * eps_g);
        let fd_h_mu = (normal_nll_loss_sample(y[i], mu + eps_h_mu, s) - 2.0 * l0
            + normal_nll_loss_sample(y[i], mu - eps_h_mu, s))
            / (eps_h_mu * eps_h_mu);
        let fd_h_s = (normal_nll_loss_sample(y[i], mu, s + eps_h_s) - 2.0 * l0
            + normal_nll_loss_sample(y[i], mu, s - eps_h_s))
            / (eps_h_s * eps_h_s);

        let g_mu_raw = gh_mu.grad / w[i];
        let h_mu_raw = gh_mu.hess / w[i];
        let g_s_raw = gh_ls.grad / w[i];
        let h_s_raw = gh_ls.hess / w[i];

        assert!((g_mu_raw - fd_g_mu).abs() <= 1e-7 * g_mu_raw.abs().max(1.0));
        assert!((g_s_raw - fd_g_s).abs() <= 1e-7 * g_s_raw.abs().max(1.0));
        assert!(
            (h_mu_raw - fd_h_mu.max(NORMAL_NLL_MU_HESS_FLOOR)).abs()
                <= 1e-7 * h_mu_raw.abs().max(1.0)
        );
        assert!(
            (h_s_raw - fd_h_s.max(NORMAL_NLL_LOG_SIGMA_HESS_FLOOR)).abs()
                <= 1e-7 * h_s_raw.abs().max(1.0)
        );
        let z = (mu - y[i]) * (-s).exp();
        if z.abs() > 1.0 {
            assert!((h_s_raw - fd_h_s).abs() <= 1e-7 * h_s_raw.abs().max(1.0));
        } else {
            assert_eq!(h_s_raw.to_bits(), 2.0_f64.to_bits());
        }
    }

    // Explicit Fisher-Observed majorizing curvature & global monotone descent theorem:
    // For |z| <= 1.0, h_s == 2.0 (0 ULP); for every z, unregularized step `-g_s / h_s`
    // satisfies `normal_nll_loss_sample(y, mu, s - g_s / h_s) <= normal_nll_loss_sample(y, mu, s)`.
    assert_eq!(NORMAL_NLL_LOG_SIGMA_HESS_FLOOR.to_bits(), 2.0_f64.to_bits());
    for &s in &[-3.0_f64, -0.5, 0.0, 0.7, 2.5] {
        let sigma = s.exp();
        for &z_mag in &[0.0_f64, 1e-8, 0.1, 0.5, 0.99, 1.0, 1.5, 5.0, 50.0] {
            for &sign in &[-1.0_f64, 1.0] {
                let z = sign * z_mag;
                let mu = 1.25_f64;
                let y_val = mu - z * sigma;
                let ((_g_mu, _h_mu), (g_s_raw, h_s_raw)) = normal_nll_grad_hess_f64(y_val, mu, s);
                if z_mag <= 1.0 {
                    assert_eq!(
                        h_s_raw.to_bits(),
                        2.0_f64.to_bits(),
                        "expected Fisher floor 2.0 for z={z}, s={s}, got {h_s_raw}"
                    );
                } else {
                    assert!(
                        (h_s_raw - 2.0 * z * z).abs() <= 1e-12 * h_s_raw,
                        "expected observed 2*z^2 for z={z}, s={s}, got {h_s_raw}"
                    );
                }
                let step = -g_s_raw / h_s_raw;
                let l_before = normal_nll_loss_sample(y_val, mu, s);
                let l_after = normal_nll_loss_sample(y_val, mu, s + step);
                assert!(
                    l_after <= l_before + 1e-15,
                    "global monotone descent violated at z={z}, s={s}: {l_after} > {l_before}"
                );
                if (z * z - 1.0).abs() > 1e-12 {
                    assert!(
                        l_after < l_before,
                        "expected strict descent at z={z}, s={s}: {l_after} >= {l_before}"
                    );
                }
            }
        }
    }

    // Exact zero-variance constant target (`y == c`): init == [c, -15.0], bounded finite steps!
    let const_y = [42.25_f64; 16];
    let const_tt = TrainingTargets::new_f64(&const_y);
    let const_init = obj.init_scores(&const_tt, &det, &pool1).unwrap();
    assert_eq!(const_init[0], 42.25);
    assert_eq!(const_init[1], NORMAL_NLL_LOG_SIGMA_MIN);
    let mut const_scores = Vec::with_capacity(32);
    for _ in 0..16 {
        const_scores.push(const_init[0]);
        const_scores.push(const_init[1]);
    }
    let mut const_gh32 = vec![GradHess::default(); 32];
    obj.compute_all_gradients(&const_scores, &const_tt, &mut const_gh32, &pool1)
        .unwrap();
    for i in 0..16 {
        assert_eq!(const_gh32[i].grad, 0.0);
        assert!(const_gh32[i].hess.is_finite() && const_gh32[i].hess > 0.0);
        assert_eq!(const_gh32[16 + i].grad, 1.0);
        assert!((const_gh32[16 + i].hess as f64 - NORMAL_NLL_LOG_SIGMA_HESS_FLOOR).abs() <= 1e-7);
    }

    // Clamping outside [-15, 15] stays finite & non-trapping.
    let clamp_y = [0.0, 1.0];
    let clamp_sc = [0.0, 25.0, 0.0, -25.0];
    let clamp_tt = TrainingTargets::new_f64(&clamp_y);
    let mut clamp_gh = vec![GradHessF64::default(); 4];
    obj.compute_all_gradients_f64(&clamp_sc, &clamp_tt, &mut clamp_gh, &pool1)
        .unwrap();
    assert!(clamp_gh[2].grad > 0.0, "s > +15 with r=0 must push s down");
    assert!(clamp_gh[3].grad < 0.0, "s < -15 with |r|=1 must push s up");

    // Adversarial scales `1e-50..1e13` + subnormals under BOTH F32 and F64!
    for &scale in &[f64::MIN_POSITIVE * 0.25, 1e-50, 1e-9, 1.0, 1e8, 1e13] {
        let ys = [-scale, 0.0, scale, 2.0 * scale];
        let tts = TrainingTargets::new_f64(&ys);
        let inits = obj.init_scores(&tts, &det, &pool1).unwrap();
        assert!(inits[0].is_finite());
        assert!(
            inits[1] >= NORMAL_NLL_LOG_SIGMA_MIN && inits[1] <= NORMAL_NLL_LOG_SIGMA_MAX,
            "scale={scale}: log_sigma0={}",
            inits[1]
        );
        let mut sc = Vec::with_capacity(ys.len() * 2);
        for _ in 0..ys.len() {
            sc.push(inits[0]);
            sc.push(inits[1]);
        }
        let mut g32 = vec![GradHess::default(); ys.len() * 2];
        let mut g64 = vec![GradHessF64::default(); ys.len() * 2];
        obj.compute_all_gradients(&sc, &tts, &mut g32, &pool1)
            .unwrap();
        obj.compute_all_gradients_f64(&sc, &tts, &mut g64, &pool1)
            .unwrap();
        assert!(
            g32.iter()
                .all(|g| g.grad.is_finite() && g.hess.is_finite() && g.hess > 0.0)
        );
        assert!(
            g64.iter()
                .all(|g| g.grad.is_finite() && g.hess.is_finite() && g.hess > 0.0)
        );
    }

    // NormalNll metric exact match + 1T == 4T.
    let et = EvalTargets::new_f64(&y).with_weights_f64(&w);
    let m1 = metric.evaluate(&scores, &et, &pool1).unwrap();
    let m4 = metric.evaluate(&scores, &et, &pool4).unwrap();
    assert_eq!(m1.to_bits(), m4.to_bits());
    let loss1 = obj.eval_loss(&scores, &tt, &det, &pool1).unwrap();
    let loss4 = obj.eval_loss(&scores, &tt, &det, &pool4).unwrap();
    assert_eq!(loss1.to_bits(), loss4.to_bits());
    assert!((m1 - loss1).abs() <= 1e-14);
    let sum_w: f64 = w.iter().sum();
    let mut ref_nll = 0.0_f64;
    for i in 0..n {
        let sc = scores[2 * i + 1].clamp(NORMAL_NLL_LOG_SIGMA_MIN, NORMAL_NLL_LOG_SIGMA_MAX);
        let z = (scores[2 * i] - y[i]) * (-sc).exp();
        ref_nll += w[i] * (HALF_LN_2PI + sc + 0.5 * z * z);
    }
    assert!((m1 - ref_nll / sum_w).abs() <= 1e-12);
}

// ============================================================================
// 5. Independent Brute-Force Oblivious Level-Split Oracle (ZERO shared helpers!)
// ============================================================================

#[derive(Clone, Debug)]
struct OracleLevelSplit {
    feature: usize,
    is_categorical: bool,
    threshold_bin: u16,
    cat_left_bins: Vec<u16>,
    default_left: bool,
    gain: f64,
}

#[derive(Clone, Debug)]
struct OracleObliviousResult {
    splits: Vec<OracleLevelSplit>,
    leaf_values: Vec<f64>,
    leaf_counts: Vec<u32>,
    leaf_sum_hess: Vec<f64>,
}

fn oracle_canonicalize_zero(x: f64) -> f64 {
    if x == 0.0 { 0.0 } else { x }
}

fn oracle_soft_threshold(g: f64, alpha: f64) -> f64 {
    if g > alpha {
        g - alpha
    } else if g < -alpha {
        g + alpha
    } else {
        0.0
    }
}

fn oracle_leaf_weight(
    sum: HistBin,
    n: u32,
    reg: &RegularizationConfig,
    parent_weight: Option<f64>,
    min_b: f64,
    max_b: f64,
) -> f64 {
    if n == 0 || !sum.sum_grad.is_finite() || !sum.sum_hess.is_finite() {
        return oracle_canonicalize_zero(0.0_f64.clamp(min_b, max_b));
    }
    let denom = sum.sum_hess + reg.reg_lambda;
    let mut w = if denom <= 0.0 {
        0.0
    } else {
        -oracle_soft_threshold(sum.sum_grad, reg.reg_alpha) / denom
    };
    if let Some(mds) = reg.max_delta_step
        && mds > 0.0
    {
        w = w.clamp(-mds, mds);
    }
    if reg.path_smooth > 0.0
        && let Some(pw) = parent_weight
    {
        let nf = f64::from(n);
        w = (nf * w + reg.path_smooth * pw) / (nf + reg.path_smooth);
    }
    oracle_canonicalize_zero(w.clamp(min_b, max_b))
}

fn oracle_leaf_gain(sum: HistBin, reg: &RegularizationConfig, w: f64) -> f64 {
    let denom = sum.sum_hess + reg.reg_lambda;
    let val = -2.0 * (sum.sum_grad * w + 0.5 * denom * w * w + reg.reg_alpha * w.abs());
    if val.is_finite() {
        oracle_canonicalize_zero(val)
    } else {
        0.0
    }
}

fn oracle_propagate_bounds(
    min_b: f64,
    max_b: f64,
    mono_sign: i8,
    wl: f64,
    wr: f64,
) -> ((f64, f64), (f64, f64)) {
    if mono_sign == 0 {
        return ((min_b, max_b), (min_b, max_b));
    }
    let mid = (0.5 * (wl + wr)).clamp(min_b, max_b);
    if mono_sign == 1 {
        ((min_b, max_b.min(mid)), (min_b.max(mid), max_b))
    } else {
        ((min_b.max(mid), max_b), (min_b, max_b.min(mid)))
    }
}

fn oracle_eval_bin_goes_left(
    bin: u16,
    is_cat: bool,
    threshold_bin: u16,
    cat_left_bins: &[u16],
    missing_bin: Option<u16>,
    default_left: bool,
) -> bool {
    if missing_bin == Some(bin) {
        return default_left;
    }
    if is_cat {
        cat_left_bins.contains(&bin)
    } else {
        bin <= threshold_bin
    }
}

/// Independent brute-force oblivious level-split oracle (ZERO histograms, ZERO EFB,
/// ZERO `parent - smaller` subtraction, ZERO shared split helpers!).
#[allow(clippy::too_many_arguments)]
fn brute_force_oblivious_tree_oracle(
    dataset: &QuantizedDataset,
    grads_f64: &[GradHessF64], // class-major `k * n_rows + row`
    k_outputs: usize,
    target_depth: usize,
    growth: &TreeGrowthConfig,
    reg: &RegularizationConfig,
    shrinkage: f64,
    monotone_constraints: &[i8],
    interaction_groups: Option<&[Vec<usize>]>,
) -> OracleObliviousResult {
    let n_rows = dataset.n_rows();
    let n_features = dataset.n_features();
    let mut cells: Vec<Vec<usize>> = vec![(0..n_rows).collect()];

    // Root exact sums & weights.
    let mut cell_sums = vec![HistBin::zero(); k_outputs];
    for &r in &cells[0] {
        for k in 0..k_outputs {
            let g = grads_f64[k * n_rows + r];
            cell_sums[k].sum_grad += g.grad;
            cell_sums[k].sum_hess += g.hess;
        }
    }
    let mut cell_weights: Vec<f64> = (0..k_outputs)
        .map(|k| {
            oracle_leaf_weight(
                cell_sums[k],
                n_rows as u32,
                reg,
                None,
                f64::NEG_INFINITY,
                f64::INFINITY,
            )
        })
        .collect();
    let mut cell_bounds: Vec<(f64, f64)> = vec![(f64::NEG_INFINITY, f64::INFINITY); k_outputs];
    let mut path_features: Vec<usize> = Vec::new();
    let mut splits: Vec<OracleLevelSplit> = Vec::new();

    for _level in 0..target_depth {
        let num_cells = cells.len();
        let mut best: Option<(OracleLevelSplit, usize)> = None; // (split, cut_rank)

        for feat in 0..n_features {
            let meta = dataset.column_meta(feat).unwrap();
            if meta.is_trivial || meta.num_bins < 2 {
                continue;
            }
            // Interaction constraint check: every path feature + `feat` must share at least one group.
            if let Some(groups) = interaction_groups
                && !path_features.is_empty()
            {
                let allowed = path_features.contains(&feat)
                    || groups.iter().any(|g| {
                        g.contains(&feat) && path_features.iter().all(|pf| g.contains(pf))
                    });
                if !allowed {
                    continue;
                }
            }

            let is_cat = matches!(meta.kind, FeatureKind::Categorical { .. });
            let eff_min_samples = if is_cat {
                growth.min_child_samples.max(reg.min_data_per_group)
            } else {
                growth.min_child_samples
            };
            let eff_reg = if is_cat {
                RegularizationConfig {
                    reg_lambda: reg.reg_lambda + reg.cat_l2,
                    ..*reg
                }
            } else {
                *reg
            };
            let mono_sign = if is_cat {
                0
            } else {
                monotone_constraints.get(feat).copied().unwrap_or(0)
            };

            // Baseline J_parent(c, k).
            let mut j_parent = vec![0.0_f64; num_cells * k_outputs];
            let mut sum_abs_jp = 0.0_f64;
            for (c, cell) in cells.iter().enumerate() {
                let nc = cell.len() as u32;
                if nc == 0 {
                    continue;
                }
                for k in 0..k_outputs {
                    let ck = c * k_outputs + k;
                    let (bmin, bmax) = cell_bounds[ck];
                    let unconstrained_local = eff_reg.max_delta_step.is_none()
                        && eff_reg.path_smooth == 0.0
                        && !bmin.is_finite()
                        && !bmax.is_finite();
                    let w_eval = if unconstrained_local || (is_cat && reg.cat_l2 > 0.0) {
                        oracle_leaf_weight(cell_sums[ck], nc, &eff_reg, None, bmin, bmax)
                    } else {
                        cell_weights[ck]
                    };
                    let jp = oracle_leaf_gain(cell_sums[ck], &eff_reg, w_eval);
                    j_parent[ck] = jp;
                    sum_abs_jp += jp.abs();
                }
            }
            let gain_threshold = growth.min_split_gain.max(64.0 * f64::EPSILON * sum_abs_jp);

            let num_bins = usize::from(meta.num_bins);
            let missing_bin = meta.missing_bin;
            let k_fin = if missing_bin.is_some() {
                num_bins - 1
            } else {
                num_bins
            };

            // Count missing across level directly from raw quantized bins.
            let mut level_miss_cnt = 0u32;
            if let Some(mb) = missing_bin {
                for cell in &cells {
                    for &r in cell {
                        if dataset.bin_at(r, feat).unwrap() == mb {
                            level_miss_cnt += 1;
                        }
                    }
                }
            }

            // Build list of candidate `(threshold_bin, cat_left_bins, default_left, cut_rank)`.
            let mut candidates: Vec<(u16, Vec<u16>, bool, usize)> = Vec::new();
            if !is_cat {
                if level_miss_cnt == 0 {
                    for t in 0..k_fin.saturating_sub(1) {
                        let mut nl_tot = 0u32;
                        let mut nr_tot = 0u32;
                        for cell in &cells {
                            for &r in cell {
                                if dataset.bin_at(r, feat).unwrap() <= t as u16 {
                                    nl_tot += 1;
                                } else {
                                    nr_tot += 1;
                                }
                            }
                        }
                        candidates.push((t as u16, Vec::new(), nl_tot >= nr_tot, t));
                    }
                } else {
                    for t in 0..k_fin.saturating_sub(1) {
                        candidates.push((t as u16, Vec::new(), true, t));
                        candidates.push((t as u16, Vec::new(), false, t));
                    }
                    if k_fin > 0 {
                        candidates.push(((k_fin - 1) as u16, Vec::new(), false, k_fin - 1));
                    }
                }
            } else {
                let mut bin_counts = vec![0u32; k_fin];
                let mut bin_g = vec![0.0_f64; k_fin * k_outputs];
                let mut bin_h = vec![0.0_f64; k_fin * k_outputs];
                for cell in &cells {
                    for &r in cell {
                        let b = dataset.bin_at(r, feat).unwrap();
                        if missing_bin == Some(b) {
                            continue;
                        }
                        let bu = usize::from(b);
                        bin_counts[bu] += 1;
                        for k in 0..k_outputs {
                            let gh = grads_f64[k * n_rows + r];
                            bin_g[bu * k_outputs + k] += gh.grad;
                            bin_h[bu * k_outputs + k] += gh.hess;
                        }
                    }
                }
                let active_bins: Vec<u16> = (0..k_fin)
                    .filter(|&b| bin_counts[b] > 0)
                    .map(|b| b as u16)
                    .collect();
                if active_bins.len() <= reg.max_cat_to_onehot as usize {
                    for &b in &active_bins {
                        candidates.push((b, vec![b], false, usize::from(b)));
                        if level_miss_cnt > 0 {
                            candidates.push((b, vec![b], true, usize::from(b)));
                        }
                    }
                    if level_miss_cnt > 0 && !active_bins.is_empty() {
                        candidates.push((u16::MAX, active_bins.clone(), false, k_fin));
                    }
                } else {
                    let mut best_k = 0usize;
                    let mut best_score = f64::NEG_INFINITY;
                    for k in 0..k_outputs {
                        let mut sc = 0.0_f64;
                        for &b in &active_bins {
                            let bu = usize::from(b);
                            let g = bin_g[bu * k_outputs + k];
                            let h = bin_h[bu * k_outputs + k];
                            let d = h + reg.cat_smooth;
                            if d > 0.0 {
                                sc += (g * g) / d;
                            }
                        }
                        if sc > best_score {
                            best_score = sc;
                            best_k = k;
                        }
                    }
                    let mut sorted_bins: Vec<(f64, u16)> = active_bins
                        .iter()
                        .map(|&b| {
                            let bu = usize::from(b);
                            let g = bin_g[bu * k_outputs + best_k];
                            let h = bin_h[bu * k_outputs + best_k];
                            let r = oracle_canonicalize_zero(g / (h + reg.cat_smooth).max(1e-30));
                            (r, b)
                        })
                        .collect();
                    sorted_bins.sort_by(|a, b| a.0.total_cmp(&b.0).then_with(|| a.1.cmp(&b.1)));
                    let max_cuts = (sorted_bins.len() - 1).min(32);
                    for cut in 0..max_cuts {
                        let left_set: Vec<u16> = sorted_bins[..=cut].iter().map(|x| x.1).collect();
                        if level_miss_cnt == 0 {
                            candidates.push((cut as u16, left_set, false, cut));
                        } else {
                            candidates.push((cut as u16, left_set.clone(), true, cut));
                            candidates.push((cut as u16, left_set, false, cut));
                        }
                    }
                    if level_miss_cnt > 0 {
                        let all_fin: Vec<u16> = sorted_bins.iter().map(|x| x.1).collect();
                        candidates.push((u16::MAX, all_fin, false, max_cuts));
                    }
                }
            }

            // Evaluate every candidate directly from raw rows!
            for (tbin, cat_left, dl, cut_rank) in candidates {
                let mut total_nl = 0u32;
                let mut total_nr = 0u32;
                let mut total_gain = 0.0_f64;
                let mut at_least_one = false;

                for (c, cell) in cells.iter().enumerate() {
                    let nc = cell.len() as u32;
                    if nc == 0 {
                        continue;
                    }
                    let mut nl = 0u32;
                    let mut nr = 0u32;
                    let mut sl = vec![HistBin::zero(); k_outputs];
                    let mut sr = vec![HistBin::zero(); k_outputs];
                    for &r in cell {
                        let b = dataset.bin_at(r, feat).unwrap();
                        let goes_left =
                            oracle_eval_bin_goes_left(b, is_cat, tbin, &cat_left, missing_bin, dl);
                        if goes_left {
                            nl += 1;
                            for k in 0..k_outputs {
                                let gh = grads_f64[k * n_rows + r];
                                sl[k].sum_grad += gh.grad;
                                sl[k].sum_hess += gh.hess;
                            }
                        } else {
                            nr += 1;
                            for k in 0..k_outputs {
                                let gh = grads_f64[k * n_rows + r];
                                sr[k].sum_grad += gh.grad;
                                sr[k].sum_hess += gh.hess;
                            }
                        }
                    }
                    total_nl += nl;
                    total_nr += nr;
                    if nl < eff_min_samples || nr < eff_min_samples {
                        continue;
                    }
                    for k in 0..k_outputs {
                        if sl[k].sum_hess <= 0.0
                            || sr[k].sum_hess <= 0.0
                            || sl[k].sum_hess < growth.min_child_weight
                            || sr[k].sum_hess < growth.min_child_weight
                        {
                            continue;
                        }
                        let ck = c * k_outputs + k;
                        let (bmin, bmax) = cell_bounds[ck];
                        let pw = cell_weights[ck];
                        let wl = oracle_leaf_weight(sl[k], nl, &eff_reg, Some(pw), bmin, bmax);
                        let wr = oracle_leaf_weight(sr[k], nr, &eff_reg, Some(pw), bmin, bmax);
                        let violated = (mono_sign == 1 && wl > wr) || (mono_sign == -1 && wl < wr);
                        if violated {
                            let w_pool = oracle_leaf_weight(
                                cell_sums[ck],
                                nc,
                                &eff_reg,
                                Some(pw),
                                bmin,
                                bmax,
                            );
                            let dg = oracle_leaf_gain(sl[k], &eff_reg, w_pool)
                                + oracle_leaf_gain(sr[k], &eff_reg, w_pool)
                                - j_parent[ck];
                            total_gain += dg;
                        } else {
                            at_least_one = true;
                            let dg = oracle_leaf_gain(sl[k], &eff_reg, wl)
                                + oracle_leaf_gain(sr[k], &eff_reg, wr)
                                - j_parent[ck];
                            total_gain += dg;
                        }
                    }
                }

                if !at_least_one
                    || total_nl < eff_min_samples
                    || total_nr < eff_min_samples
                    || !total_gain.is_finite()
                    || total_gain <= gain_threshold
                {
                    continue;
                }

                let cand = OracleLevelSplit {
                    feature: feat,
                    is_categorical: is_cat,
                    threshold_bin: tbin,
                    cat_left_bins: cat_left,
                    default_left: dl,
                    gain: total_gain,
                };
                let is_better = match &best {
                    None => true,
                    Some((cur, cur_rank)) => match cand.gain.total_cmp(&cur.gain) {
                        core::cmp::Ordering::Greater => true,
                        core::cmp::Ordering::Less => false,
                        core::cmp::Ordering::Equal => {
                            (cand.feature, cut_rank, !cand.default_left)
                                < (cur.feature, *cur_rank, !cur.default_left)
                        }
                    },
                };
                if is_better {
                    best = Some((cand, cut_rank));
                }
            }
        }

        let Some((win, _)) = best else {
            break;
        };
        let meta = dataset.column_meta(win.feature).unwrap();
        let eff_reg = if win.is_categorical {
            RegularizationConfig {
                reg_lambda: reg.reg_lambda + reg.cat_l2,
                ..*reg
            }
        } else {
            *reg
        };
        let mono_sign = if win.is_categorical {
            0
        } else {
            monotone_constraints.get(win.feature).copied().unwrap_or(0)
        };
        let eff_min_samples = if win.is_categorical {
            growth.min_child_samples.max(reg.min_data_per_group)
        } else {
            growth.min_child_samples
        };

        let mut next_cells = Vec::with_capacity(num_cells * 2);
        let mut next_sums = vec![HistBin::zero(); num_cells * 2 * k_outputs];
        let mut next_weights = vec![0.0_f64; num_cells * 2 * k_outputs];
        let mut next_bounds = vec![(f64::NEG_INFINITY, f64::INFINITY); num_cells * 2 * k_outputs];

        for (c, cell) in cells.iter().enumerate() {
            let mut l_rows = Vec::new();
            let mut r_rows = Vec::new();
            for &r in cell {
                let b = dataset.bin_at(r, win.feature).unwrap();
                if oracle_eval_bin_goes_left(
                    b,
                    win.is_categorical,
                    win.threshold_bin,
                    &win.cat_left_bins,
                    meta.missing_bin,
                    win.default_left,
                ) {
                    l_rows.push(r);
                } else {
                    r_rows.push(r);
                }
            }
            let nl = l_rows.len() as u32;
            let nr = r_rows.len() as u32;
            let np = cell.len() as u32;
            let l_idx = 2 * c;
            let r_idx = 2 * c + 1;

            for &r in &l_rows {
                for k in 0..k_outputs {
                    let g = grads_f64[k * n_rows + r];
                    next_sums[l_idx * k_outputs + k].sum_grad += g.grad;
                    next_sums[l_idx * k_outputs + k].sum_hess += g.hess;
                }
            }
            for &r in &r_rows {
                for k in 0..k_outputs {
                    let g = grads_f64[k * n_rows + r];
                    next_sums[r_idx * k_outputs + k].sum_grad += g.grad;
                    next_sums[r_idx * k_outputs + k].sum_hess += g.hess;
                }
            }

            for k in 0..k_outputs {
                let pk = c * k_outputs + k;
                let lk = l_idx * k_outputs + k;
                let rk = r_idx * k_outputs + k;
                let pw = cell_weights[pk];
                let (bmin, bmax) = cell_bounds[pk];

                if np == 0 {
                    next_weights[lk] = pw;
                    next_weights[rk] = pw;
                    next_bounds[lk] = (bmin, bmax);
                    next_bounds[rk] = (bmin, bmax);
                } else {
                    let sl = next_sums[lk];
                    let sr = next_sums[rk];
                    let child_inadmissible = nl == 0
                        || nr == 0
                        || nl < eff_min_samples
                        || nr < eff_min_samples
                        || !sl.sum_grad.is_finite()
                        || !sl.sum_hess.is_finite()
                        || !sr.sum_grad.is_finite()
                        || !sr.sum_hess.is_finite()
                        || sl.sum_hess <= 0.0
                        || sr.sum_hess <= 0.0
                        || sl.sum_hess < growth.min_child_weight
                        || sr.sum_hess < growth.min_child_weight;
                    if child_inadmissible {
                        let ps = cell_sums[pk];
                        let w_pool = if np >= eff_min_samples.max(1)
                            && ps.sum_grad.is_finite()
                            && ps.sum_hess.is_finite()
                            && ps.sum_hess > 0.0
                            && ps.sum_hess >= growth.min_child_weight
                        {
                            oracle_leaf_weight(ps, np, &eff_reg, Some(pw), bmin, bmax)
                        } else {
                            oracle_canonicalize_zero(pw.clamp(bmin, bmax))
                        };
                        let (bl, br) =
                            oracle_propagate_bounds(bmin, bmax, mono_sign, w_pool, w_pool);
                        next_weights[lk] = w_pool;
                        next_weights[rk] = w_pool;
                        next_bounds[lk] = bl;
                        next_bounds[rk] = br;
                    } else {
                        let mut wl = oracle_leaf_weight(sl, nl, &eff_reg, Some(pw), bmin, bmax);
                        let mut wr = oracle_leaf_weight(sr, nr, &eff_reg, Some(pw), bmin, bmax);
                        if (mono_sign == 1 && wl > wr) || (mono_sign == -1 && wl < wr) {
                            let wp = oracle_leaf_weight(
                                cell_sums[pk],
                                np,
                                &eff_reg,
                                Some(pw),
                                bmin,
                                bmax,
                            );
                            wl = wp;
                            wr = wp;
                        }
                        let (bl, br) = oracle_propagate_bounds(bmin, bmax, mono_sign, wl, wr);
                        next_weights[lk] = wl;
                        next_weights[rk] = wr;
                        next_bounds[lk] = bl;
                        next_bounds[rk] = br;
                    }
                }
            }

            next_cells.push(l_rows);
            next_cells.push(r_rows);
        }

        path_features.push(win.feature);
        splits.push(win);
        cells = next_cells;
        cell_sums = next_sums;
        cell_weights = next_weights;
        cell_bounds = next_bounds;
    }

    let leaf_values: Vec<f64> = cell_weights
        .iter()
        .map(|&w| oracle_canonicalize_zero(w * shrinkage))
        .collect();
    let leaf_counts: Vec<u32> = cells.iter().map(|c| c.len() as u32).collect();
    let leaf_sum_hess: Vec<f64> = (0..cells.len())
        .map(|l| {
            if cells[l].is_empty() {
                0.0
            } else {
                (0..k_outputs)
                    .map(|k| cell_sums[l * k_outputs + k].sum_hess.max(0.0))
                    .sum()
            }
        })
        .collect();

    OracleObliviousResult {
        splits,
        leaf_values,
        leaf_counts,
        leaf_sum_hess,
    }
}

fn verify_oblivious_tree_against_oracle(
    label: &str,
    tree: &ObliviousTree,
    oracle: &OracleObliviousResult,
    mappers: &BinMappers,
    tol: f64,
    gain_abs_tol: f64,
) {
    assert_eq!(
        tree.depth(),
        oracle.splits.len(),
        "{label}: depth mismatch (got {}, oracle {})",
        tree.depth(),
        oracle.splits.len()
    );
    let gains = tree
        .level_split_gains()
        .expect("compiled oblivious tree must populate level_split_gains");
    for (lvl, (got, exp)) in tree.splits().iter().zip(oracle.splits.iter()).enumerate() {
        assert_eq!(
            got.feature() as usize,
            exp.feature,
            "{label} level {lvl}: feature mismatch"
        );
        assert_eq!(
            got.is_categorical(),
            exp.is_categorical,
            "{label} level {lvl}: categorical flag mismatch"
        );
        assert_eq!(
            got.default_left(),
            exp.default_left,
            "{label} level {lvl}: default_left mismatch"
        );
        if !exp.is_categorical {
            let BinMapperKind::Numerical(nm) = mappers[exp.feature].kind() else {
                panic!("expected numerical mapper");
            };
            let exp_thresh = nm.upper_bounds()[usize::from(exp.threshold_bin)];
            assert_eq!(
                got.threshold().to_bits(),
                exp_thresh.to_bits(),
                "{label} level {lvl}: threshold mismatch"
            );
        }
        let g_gain = gains[lvl];
        let allowed_gain_err = (tol * exp.gain.abs().max(1.0)).max(gain_abs_tol);
        assert!(
            (g_gain - exp.gain).abs() <= allowed_gain_err,
            "{label} level {lvl}: gain mismatch got {g_gain} vs oracle {} (allowed={allowed_gain_err}) feat={} tb={} dl={}",
            exp.gain,
            exp.feature,
            exp.threshold_bin,
            exp.default_left
        );
    }
    assert_eq!(tree.leaf_values().len(), oracle.leaf_values.len());
    for (i, (&g, &e)) in tree
        .leaf_values()
        .iter()
        .zip(oracle.leaf_values.iter())
        .enumerate()
    {
        assert!(
            (g - e).abs() <= tol * e.abs().max(1.0),
            "{label} leaf[{i}]: got {g} vs oracle {e}"
        );
    }
    let stats = tree
        .leaf_stats()
        .expect("compiled oblivious tree must populate leaf_stats");
    for (l, stat) in stats.iter().enumerate() {
        assert_eq!(
            stat.sample_count, oracle.leaf_counts[l],
            "{label} leaf[{l}] count mismatch"
        );
        assert!(
            (stat.sum_hess - oracle.leaf_sum_hess[l]).abs()
                <= tol * oracle.leaf_sum_hess[l].abs().max(1.0),
            "{label} leaf[{l}] sum_hess mismatch: got {} vs {}",
            stat.sum_hess,
            oracle.leaf_sum_hess[l]
        );
    }
}

#[test]
fn independent_bruteforce_oblivious_level_split_oracle_scalar_and_vector() {
    let _guard = TEST_PHASE_LOCK.read().unwrap_or_else(|e| e.into_inner());
    let pool1 = ThreadPool::new(1).unwrap();
    let pool4 = ThreadPool::new(4).unwrap();
    let det = det_cfg(505);

    // Mixed dataset: 4 numerical (with NaNs + mutually exclusive sparse pair for EFB),
    // 1 low-card categorical (<= max_cat_to_onehot), 1 high-card categorical (Fisher > 4),
    // and 2 correlated binary features that create guaranteed empty symmetric cells!
    let n_rows = 320usize;
    let n_cols = 8usize;
    let mut rng = SplitMix64::new(505);
    let mut features = vec![0.0_f32; n_rows * n_cols];
    for r in 0..n_rows {
        let x0 = (next_unit_f64(&mut rng) * 6.0 - 3.0) as f32;
        let x1 = if r % 11 == 0 {
            f32::NAN
        } else {
            (next_unit_f64(&mut rng) * 4.0 - 2.0) as f32
        };
        let f2 = if x0 > 0.5 { 1.0_f32 } else { 0.0_f32 };
        let f3 = if x0 > -0.2 { 1.0_f32 } else { 0.0_f32 };
        let cat_low = if r % 19 == 0 {
            f32::NAN
        } else {
            (r % 3) as f32
        };
        let cat_hi = if r % 23 == 0 {
            f32::NAN
        } else {
            (r % 8) as f32
        };
        let sp0 = if r % 5 == 0 {
            (next_unit_f64(&mut rng) * 5.0 + 1.0) as f32
        } else {
            0.0_f32
        };
        let sp1 = if r % 5 == 1 {
            (next_unit_f64(&mut rng) * 5.0 + 1.0) as f32
        } else {
            0.0_f32
        };
        let row = &mut features[r * n_cols..(r + 1) * n_cols];
        row[0] = x0;
        row[1] = x1;
        row[2] = f2;
        row[3] = f3;
        row[4] = cat_low;
        row[5] = cat_hi;
        row[6] = sp0;
        row[7] = sp1;
    }
    let cat_kind = FeatureKind::Categorical { cardinality: 16 };
    let kinds = [
        FeatureKind::Numerical,
        FeatureKind::Numerical,
        FeatureKind::Numerical,
        FeatureKind::Numerical,
        cat_kind,
        cat_kind,
        FeatureKind::Numerical,
        FeatureKind::Numerical,
    ];

    let binning_no_efb = BinningConfig {
        max_bin: 32,
        min_data_in_bin: 2,
        enable_efb: false,
        ..BinningConfig::default()
    };
    let binning_efb = BinningConfig {
        max_bin: 32,
        min_data_in_bin: 2,
        enable_efb: true,
        max_efb_conflict_rate: 0.0,
        ..BinningConfig::default()
    };

    let view = RowMajorView::try_new(&features, n_rows, n_cols).unwrap();
    let (ds_no_efb, mappers) =
        QuantizedDataset::from_row_major_f32(view, &kinds, &binning_no_efb, &det, &pool4).unwrap();
    let (ds_efb, mappers_efb) =
        QuantizedDataset::from_row_major_f32(view, &kinds, &binning_efb, &det, &pool4).unwrap();

    // --- Case A: Scalar K=1 (L2) with l1, l2, max_delta_step, path_smooth, empty cells, cat + NaN ---
    let mut y_scalar = vec![0.0_f64; n_rows];
    for r in 0..n_rows {
        let x0 = features[r * n_cols] as f64;
        let c5 = if features[r * n_cols + 5].is_nan() {
            0.0
        } else {
            features[r * n_cols + 5] as f64
        };
        y_scalar[r] = 2.0 * x0
            + 0.7 * (c5 - 3.5)
            + if features[r * n_cols + 2] > 0.5 {
                3.0
            } else {
                -1.0
            };
    }
    let reg_a = RegularizationConfig {
        reg_alpha: 0.3,
        reg_lambda: 1.5,
        max_delta_step: Some(2.5),
        path_smooth: 1.0,
        cat_l2: 2.0,
        cat_smooth: 5.0,
        max_cat_to_onehot: 4,
        min_data_per_group: 4,
        ..RegularizationConfig::default()
    };
    let cfg_a = BoostingConfig {
        objective: ObjectiveSpec::L2,
        n_estimators: 2,
        learning_rate: 0.25,
        growth: TreeGrowthConfig {
            policy: TreeGrowthPolicy::Oblivious { depth: 4 },
            min_child_samples: 3,
            min_child_weight: 0.1,
            min_split_gain: 0.0,
        },
        regularization: reg_a,
        grad_hess_precision: GradHessPrecision::F64,
        determinism: det,
        parallelism: ParallelismConfig {
            num_threads: Some(4),
            mode: ParallelMode::ForceColWise,
        },
        ..BoostingConfig::default()
    };
    let tt_a = TrainingTargets::new_f64(&y_scalar);
    let mut ws_a = GbdtWorkspace::try_new(&cfg_a, &ds_no_efb, &mappers, &pool4).unwrap();
    let base_a = ws_a
        .init_scores_vec_from_targets(&tt_a, None, &pool4)
        .unwrap();
    ws_a.prepare_iteration_gradients(0, &tt_a, &pool4).unwrap();
    let grads_a: Vec<GradHessF64> = y_scalar
        .iter()
        .map(|&yi| GradHessF64 {
            grad: base_a[0] - yi,
            hess: 1.0,
        })
        .collect();
    let oracle_a = brute_force_oblivious_tree_oracle(
        &ds_no_efb,
        &grads_a,
        1,
        4,
        &cfg_a.growth,
        &reg_a,
        cfg_a.learning_rate,
        &[],
        None,
    );
    let mut buf_a = CompiledObliviousTreeBuffer::with_capacities(4, 1, 16);
    let tree_a = ws_a
        .build_next_oblivious_tree(0, 0, &ds_no_efb, &mappers, &tt_a, &pool4, &mut buf_a)
        .unwrap();
    assert!(
        tree_a
            .leaf_stats()
            .unwrap()
            .iter()
            .any(|s| s.sample_count == 0),
        "test dataset must exercise empty symmetric cells"
    );
    verify_oblivious_tree_against_oracle("scalar K=1 L2", &tree_a, &oracle_a, &mappers, 1e-11, 0.0);

    // Verify TreeEnsemble::from_oblivious matches workspace.scores() to <= 1e-12!
    let ens_a = TreeEnsemble::from_oblivious(
        n_cols,
        base_a.clone(),
        PostTransform::Identity,
        1,
        vec![tree_a.clone()],
    )
    .unwrap();
    let mut preds_a = vec![0.0_f64; n_rows];
    ens_a
        .predict_block_into(RowBlockView::RowMajorF32(view), true, &mut preds_a, &pool1)
        .unwrap();
    for (r, &pred) in preds_a.iter().enumerate() {
        assert!(
            (pred - ws_a.scores()[r]).abs() <= 1e-12,
            "scalar oblivious pred mismatch at row {r}: {pred} vs {}",
            ws_a.scores()[r]
        );
    }

    // --- Case B: Vector-Leaf K=3 MultiRMSE (EFB off vs EFB on) + 2^20 cancellation 1e12 weights ---
    let k_b = 3usize;
    let mut y_vec = vec![0.0_f64; n_rows * k_b];
    let mut w_cancel = vec![1.0_f64; n_rows];
    w_cancel[3] = 1e12;
    w_cancel[47] = 1e12;
    for r in 0..n_rows {
        let x0 = features[r * n_cols] as f64;
        let x6 = features[r * n_cols + 6] as f64;
        let x7 = features[r * n_cols + 7] as f64;
        y_vec[r * k_b] = 1.5 * x0 + x6;
        y_vec[r * k_b + 1] = -2.0 * x0 + 0.5 * x7;
        y_vec[r * k_b + 2] = x0 * x0 - 1.0 + (r % 8) as f64 * 0.4;
    }
    let cfg_b = BoostingConfig {
        objective: ObjectiveSpec::MultiRMSE { num_targets: k_b },
        multi_output_strategy: MultiOutputStrategy::VectorLeaf,
        n_estimators: 2,
        learning_rate: 0.2,
        growth: TreeGrowthConfig {
            policy: TreeGrowthPolicy::Oblivious { depth: 4 },
            min_child_samples: 3,
            min_child_weight: 0.1,
            min_split_gain: 0.0,
        },
        regularization: RegularizationConfig {
            reg_lambda: 1.0,
            ..RegularizationConfig::default()
        },
        grad_hess_precision: GradHessPrecision::F64,
        determinism: det,
        parallelism: ParallelismConfig {
            num_threads: Some(4),
            mode: ParallelMode::ForceColWise,
        },
        ..BoostingConfig::default()
    };
    let tt_b = TrainingTargets::new_f64(&y_vec).with_weights_f64(&w_cancel);
    let tt_b_unit = TrainingTargets::new_f64(&y_vec);
    for (tag, ds, mp, use_cancel_w, gain_abs_tol) in [
        (
            "vector K=3 MultiRMSE (no EFB, unit weights)",
            &ds_no_efb,
            &mappers,
            false,
            0.0,
        ),
        (
            "vector K=3 MultiRMSE (EFB on, unit weights)",
            &ds_efb,
            &mappers_efb,
            false,
            0.0,
        ),
        (
            "vector K=3 MultiRMSE (no EFB, 1e12 cancellation weights)",
            &ds_no_efb,
            &mappers,
            true,
            0.05, // <= 5e-14 relative to J_parent ~ 1e12
        ),
        (
            "vector K=3 MultiRMSE (EFB on, 1e12 cancellation weights)",
            &ds_efb,
            &mappers_efb,
            true,
            0.05, // <= 5e-14 relative to J_parent ~ 1e12
        ),
    ] {
        let tt_cur = if use_cancel_w { &tt_b } else { &tt_b_unit };
        let mut ws = GbdtWorkspace::try_new(&cfg_b, ds, mp, &pool4).unwrap();
        let base = ws
            .init_scores_vec_from_targets(tt_cur, None, &pool4)
            .unwrap();
        ws.prepare_iteration_gradients(0, tt_cur, &pool4).unwrap();
        let mut grads = vec![GradHessF64::default(); n_rows * k_b];
        for r in 0..n_rows {
            let wr = if use_cancel_w { w_cancel[r] } else { 1.0 };
            for k in 0..k_b {
                grads[k * n_rows + r] = GradHessF64 {
                    grad: wr * (base[k] - y_vec[r * k_b + k]),
                    hess: wr,
                };
            }
        }
        let oracle = brute_force_oblivious_tree_oracle(
            ds,
            &grads,
            k_b,
            4,
            &cfg_b.growth,
            &cfg_b.regularization,
            cfg_b.learning_rate,
            &[],
            None,
        );
        let mut buf = CompiledObliviousTreeBuffer::with_capacities(4, k_b as u32, 16);
        let tree = ws
            .build_next_oblivious_tree(0, 0, ds, mp, tt_cur, &pool4, &mut buf)
            .unwrap();
        verify_oblivious_tree_against_oracle(tag, &tree, &oracle, mp, 1e-11, gain_abs_tol);

        let ens = TreeEnsemble::from_oblivious(
            n_cols,
            base,
            PostTransform::Identity,
            k_b as u32,
            vec![tree],
        )
        .unwrap();
        let mut preds = vec![0.0_f64; n_rows * k_b];
        ens.predict_block_into(RowBlockView::RowMajorF32(view), true, &mut preds, &pool1)
            .unwrap();
        for (idx, &pred) in preds.iter().enumerate() {
            assert!(
                (pred - ws.scores()[idx]).abs() <= 1e-11,
                "{tag}: pred mismatch at {idx}: {pred} vs {}",
                ws.scores()[idx]
            );
        }
    }

    // --- Case C: Vector-Leaf K=7 MulticlassSoftmax ---
    let k_c = 7usize;
    let y_mc: Vec<f64> = (0..n_rows).map(|r| (r % k_c) as f64).collect();
    let cfg_c = BoostingConfig {
        objective: ObjectiveSpec::MulticlassSoftmax {
            num_classes: k_c as u32,
        },
        multi_output_strategy: MultiOutputStrategy::VectorLeaf,
        n_estimators: 2,
        learning_rate: 0.15,
        growth: TreeGrowthConfig {
            policy: TreeGrowthPolicy::Oblivious { depth: 4 },
            min_child_samples: 4,
            min_child_weight: 0.01,
            min_split_gain: 0.0,
        },
        grad_hess_precision: GradHessPrecision::F64,
        determinism: det,
        parallelism: ParallelismConfig {
            num_threads: Some(4),
            mode: ParallelMode::ForceColWise,
        },
        ..BoostingConfig::default()
    };
    let tt_c = TrainingTargets::new_f64(&y_mc);
    let mut ws_c = GbdtWorkspace::try_new(&cfg_c, &ds_no_efb, &mappers, &pool4).unwrap();
    let base_c = ws_c
        .init_scores_vec_from_targets(&tt_c, None, &pool4)
        .unwrap();
    ws_c.prepare_iteration_gradients(0, &tt_c, &pool4).unwrap();
    let mut grads_c = vec![GradHessF64::default(); n_rows * k_c];
    arborsum_gbdt::MulticlassSoftmaxObjective::try_new(k_c as u32)
        .unwrap()
        .compute_all_gradients_f64(ws_c.scores(), &tt_c, &mut grads_c, &pool4)
        .unwrap();
    let oracle_c = brute_force_oblivious_tree_oracle(
        &ds_no_efb,
        &grads_c,
        k_c,
        4,
        &cfg_c.growth,
        &cfg_c.regularization,
        cfg_c.learning_rate,
        &[],
        None,
    );
    let mut buf_c = CompiledObliviousTreeBuffer::with_capacities(4, k_c as u32, 16);
    let tree_c = ws_c
        .build_next_oblivious_tree(0, 0, &ds_no_efb, &mappers, &tt_c, &pool4, &mut buf_c)
        .unwrap();
    verify_oblivious_tree_against_oracle(
        "vector K=7 MulticlassSoftmax",
        &tree_c,
        &oracle_c,
        &mappers,
        1e-11,
        0.0,
    );

    // --- Case D: Monotone Constraints (+1 on f0, -1 on f1) + Multi-Cell Isotonic Pooling ---
    let mono = vec![1i8, -1, 0, 0, 0, 0, 0, 0];
    let cfg_d = BoostingConfig {
        monotone_constraints: Some(mono.clone()),
        ..cfg_a.clone()
    };
    let mut ws_d = GbdtWorkspace::try_new(&cfg_d, &ds_no_efb, &mappers, &pool4).unwrap();
    ws_d.init_scores_vec_from_targets(&tt_a, None, &pool4)
        .unwrap();
    ws_d.prepare_iteration_gradients(0, &tt_a, &pool4).unwrap();
    let oracle_d = brute_force_oblivious_tree_oracle(
        &ds_no_efb,
        &grads_a,
        1,
        4,
        &cfg_d.growth,
        &cfg_d.regularization,
        cfg_d.learning_rate,
        &mono,
        None,
    );
    let mut buf_d = CompiledObliviousTreeBuffer::with_capacities(4, 1, 16);
    let tree_d = ws_d
        .build_next_oblivious_tree(0, 0, &ds_no_efb, &mappers, &tt_a, &pool4, &mut buf_d)
        .unwrap();
    verify_oblivious_tree_against_oracle(
        "oblivious monotone constraints",
        &tree_d,
        &oracle_d,
        &mappers,
        1e-11,
        0.0,
    );
    let depth_d = tree_d.depth();
    for (lvl, sp) in tree_d.splits().iter().enumerate() {
        let sign = mono[sp.feature() as usize];
        if sign == 0 {
            continue;
        }
        let bit = 1usize << (depth_d - 1 - lvl);
        for leaf in 0..(1usize << depth_d) {
            if (leaf & bit) == 0 {
                let wl = tree_d.leaf_values()[leaf];
                let wr = tree_d.leaf_values()[leaf | bit];
                if sign == 1 {
                    assert!(wl <= wr + 1e-12, "monotone +1 violated: {wl} > {wr}");
                } else {
                    assert!(wl >= wr - 1e-12, "monotone -1 violated: {wl} < {wr}");
                }
            }
        }
    }

    // --- Case E: Whole-Path Interaction Constraints ([[0, 1], [2, 3, 5]]) ---
    let groups = vec![vec![0usize, 1], vec![2, 3, 5]];
    let cfg_e = BoostingConfig {
        interaction_constraints: Some(groups.clone()),
        ..cfg_a.clone()
    };
    let mut ws_e = GbdtWorkspace::try_new(&cfg_e, &ds_no_efb, &mappers, &pool4).unwrap();
    ws_e.init_scores_vec_from_targets(&tt_a, None, &pool4)
        .unwrap();
    ws_e.prepare_iteration_gradients(0, &tt_a, &pool4).unwrap();
    let oracle_e = brute_force_oblivious_tree_oracle(
        &ds_no_efb,
        &grads_a,
        1,
        4,
        &cfg_e.growth,
        &cfg_e.regularization,
        cfg_e.learning_rate,
        &[],
        Some(&groups),
    );
    let mut buf_e = CompiledObliviousTreeBuffer::with_capacities(4, 1, 16);
    let tree_e = ws_e
        .build_next_oblivious_tree(0, 0, &ds_no_efb, &mappers, &tt_a, &pool4, &mut buf_e)
        .unwrap();
    verify_oblivious_tree_against_oracle(
        "oblivious interaction constraints",
        &tree_e,
        &oracle_e,
        &mappers,
        1e-11,
        0.0,
    );
    let used_feats: Vec<usize> = tree_e
        .splits()
        .iter()
        .map(|s| s.feature() as usize)
        .collect();
    if used_feats.len() > 1 {
        let same_group = groups
            .iter()
            .any(|g| used_feats.iter().all(|f| g.contains(f)));
        assert!(
            same_group,
            "interaction constraint violated: splits={used_feats:?}, groups={groups:?}"
        );
    }

    // Also verify `base_c` produces matching oblivious ensemble predictions for K=7!
    let ens_c = TreeEnsemble::from_oblivious(
        n_cols,
        base_c,
        PostTransform::Softmax,
        k_c as u32,
        vec![tree_c],
    )
    .unwrap();
    let mut preds_c = vec![0.0_f64; n_rows * k_c];
    ens_c
        .predict_block_into(RowBlockView::RowMajorF32(view), true, &mut preds_c, &pool1)
        .unwrap();
    for (idx, &pred) in preds_c.iter().enumerate() {
        assert!((pred - ws_c.scores()[idx]).abs() <= 1e-12);
    }
}

// ============================================================================
// 6. Vector-Leaf FlatTree & Oblivious MultiQuantile / NormalNLL / Softmax
// ============================================================================

#[test]
fn vector_leaf_flattree_and_oblivious_all_v03_objectives() {
    let _guard = TEST_PHASE_LOCK.read().unwrap_or_else(|e| e.into_inner());
    let pool4 = ThreadPool::new(4).unwrap();
    let det = det_cfg(606);

    let n_rows = 240usize;
    let n_cols = 6usize;
    let mut rng = SplitMix64::new(606);
    let mut features = vec![0.0_f32; n_rows * n_cols];
    for r in 0..n_rows {
        for c in 0..n_cols {
            features[r * n_cols + c] = (next_unit_f64(&mut rng) * 4.0 - 2.0) as f32;
        }
    }
    let kinds = [FeatureKind::Numerical; 6];
    let view = RowMajorView::try_new(&features, n_rows, n_cols).unwrap();
    let (ds, mappers) = QuantizedDataset::from_row_major_f32(
        view,
        &kinds,
        &BinningConfig {
            max_bin: 32,
            min_data_in_bin: 2,
            ..BinningConfig::default()
        },
        &det,
        &pool4,
    )
    .unwrap();

    // --- 6A: MultiRMSE FlatTree VectorLeaf (LeafWise & DepthWise) vs TreeEnsemble + val update ---
    let k_mr = 3usize;
    let mut y_mr = vec![0.0_f64; n_rows * k_mr];
    for r in 0..n_rows {
        let x0 = features[r * n_cols] as f64;
        let x1 = features[r * n_cols + 1] as f64;
        y_mr[r * k_mr] = 2.0 * x0 - x1;
        y_mr[r * k_mr + 1] = -1.5 * x0 + 2.5 * x1;
        y_mr[r * k_mr + 2] = x0 * x1;
    }
    let tt_mr = TrainingTargets::new_f64(&y_mr);
    for policy in [
        TreeGrowthPolicy::LeafWise {
            num_leaves: 8,
            max_depth: Some(4),
        },
        TreeGrowthPolicy::DepthWise {
            max_depth: 3,
            max_leaves: None,
        },
    ] {
        let cfg = BoostingConfig {
            objective: ObjectiveSpec::MultiRMSE { num_targets: k_mr },
            multi_output_strategy: MultiOutputStrategy::VectorLeaf,
            n_estimators: 6,
            learning_rate: 0.2,
            growth: TreeGrowthConfig {
                policy,
                min_child_samples: 5,
                min_child_weight: 0.1,
                min_split_gain: 0.0,
            },
            determinism: det,
            parallelism: ParallelismConfig {
                num_threads: Some(4),
                mode: ParallelMode::ForceColWise,
            },
            ..BoostingConfig::default()
        };
        let mut ws = GbdtWorkspace::try_new(&cfg, &ds, &mappers, &pool4).unwrap();
        let base = ws
            .init_scores_vec_from_targets(&tt_mr, None, &pool4)
            .unwrap();
        let obj = MultiRmseObjective::try_new(k_mr).unwrap();
        let loss0 = obj.eval_loss(ws.scores(), &tt_mr, &det, &pool4).unwrap();
        let mut buf = CompiledTreeBuffer::with_capacities_and_leaf_dim(31, 16, k_mr as u32);
        let mut trees = Vec::new();
        let mut val_scores = Vec::with_capacity(n_rows * k_mr);
        for _ in 0..n_rows {
            val_scores.extend_from_slice(&base);
        }
        for iter in 0..cfg.n_estimators as usize {
            ws.prepare_iteration_gradients(iter, &tt_mr, &pool4)
                .unwrap();
            let tree = ws
                .build_next_tree(iter, 0, &ds, &mappers, &tt_mr, &pool4, &mut buf)
                .unwrap();
            assert_eq!(tree.leaf_vector_dim(), k_mr as u32);
            ws.update_quantized_scores_for_last_tree(&ds, 0, &mut val_scores, &pool4)
                .unwrap();
            trees.push(tree);
        }
        let loss_end = obj.eval_loss(ws.scores(), &tt_mr, &det, &pool4).unwrap();
        assert!(
            loss_end < loss0 * 0.5,
            "MultiRMSE FlatTree VectorLeaf did not converge: {loss0} -> {loss_end}"
        );
        let ens = TreeEnsemble::try_new_with_leaf_dim(
            n_cols,
            base,
            PostTransform::Identity,
            k_mr as u32,
            trees,
        )
        .unwrap();
        let mut preds = vec![0.0_f64; n_rows * k_mr];
        ens.predict_block_into(RowBlockView::RowMajorF32(view), true, &mut preds, &pool4)
            .unwrap();
        for idx in 0..preds.len() {
            assert!((preds[idx] - ws.scores()[idx]).abs() <= 1e-11);
            assert!((val_scores[idx] - ws.scores()[idx]).abs() <= 1e-11);
        }
    }

    // --- 6B: MultiQuantile (FlatTree VectorLeaf AND Oblivious VectorLeaf) ---
    let mut y_mq = vec![0.0_f64; n_rows];
    for r in 0..n_rows {
        let x0 = features[r * n_cols] as f64;
        let noise = (next_unit_f64(&mut rng) - 0.5) * (1.0 + x0.abs());
        y_mq[r] = 3.0 * x0 + noise;
    }
    let tt_mq = TrainingTargets::new_f64(&y_mq);
    let mq_alphas = vec![0.1, 0.5, 0.9];
    let mq_obj = MultiQuantileObjective::try_new(mq_alphas.clone()).unwrap();

    // FlatTree VectorLeaf MultiQuantile: loss decreases & predictions match ensemble!
    let cfg_mq_flat = BoostingConfig {
        objective: ObjectiveSpec::MultiQuantile {
            alphas: mq_alphas.clone(),
        },
        multi_output_strategy: MultiOutputStrategy::VectorLeaf,
        n_estimators: 8,
        learning_rate: 0.2,
        growth: TreeGrowthConfig {
            policy: TreeGrowthPolicy::LeafWise {
                num_leaves: 8,
                max_depth: Some(4),
            },
            min_child_samples: 5,
            min_child_weight: 0.1,
            min_split_gain: 0.0,
        },
        determinism: det,
        parallelism: ParallelismConfig {
            num_threads: Some(4),
            mode: ParallelMode::ForceColWise,
        },
        ..BoostingConfig::default()
    };
    let mut ws_mq_flat = GbdtWorkspace::try_new(&cfg_mq_flat, &ds, &mappers, &pool4).unwrap();
    let base_mq = ws_mq_flat
        .init_scores_vec_from_targets(&tt_mq, None, &pool4)
        .unwrap();
    let mq_loss0 = mq_obj
        .eval_loss(ws_mq_flat.scores(), &tt_mq, &det, &pool4)
        .unwrap();
    let mut buf_mq = CompiledTreeBuffer::with_capacities_and_leaf_dim(31, 16, 3);
    let mut trees_mq = Vec::new();
    for iter in 0..cfg_mq_flat.n_estimators as usize {
        ws_mq_flat
            .prepare_iteration_gradients(iter, &tt_mq, &pool4)
            .unwrap();
        let tree = ws_mq_flat
            .build_next_tree(iter, 0, &ds, &mappers, &tt_mq, &pool4, &mut buf_mq)
            .unwrap();
        trees_mq.push(tree);
    }
    let mq_loss_end = mq_obj
        .eval_loss(ws_mq_flat.scores(), &tt_mq, &det, &pool4)
        .unwrap();
    assert!(
        mq_loss_end < mq_loss0 * 0.65,
        "MultiQuantile FlatTree VectorLeaf failed to converge: {mq_loss0} -> {mq_loss_end}"
    );
    let ens_mq =
        TreeEnsemble::try_new_with_leaf_dim(n_cols, base_mq, PostTransform::Identity, 3, trees_mq)
            .unwrap();
    let mut preds_mq = vec![0.0_f64; n_rows * 3];
    ens_mq
        .predict_block_into(RowBlockView::RowMajorF32(view), true, &mut preds_mq, &pool4)
        .unwrap();
    for (idx, &pred) in preds_mq.iter().enumerate() {
        assert!((pred - ws_mq_flat.scores()[idx]).abs() <= 1e-11);
    }

    // Oblivious VectorLeaf MultiQuantile: loss decreases & predictions match ensemble + val update!
    let cfg_mq_ob = BoostingConfig {
        growth: TreeGrowthConfig {
            policy: TreeGrowthPolicy::Oblivious { depth: 4 },
            min_child_samples: 5,
            min_child_weight: 0.1,
            min_split_gain: 0.0,
        },
        ..cfg_mq_flat.clone()
    };
    let mut ws_mq_ob = GbdtWorkspace::try_new(&cfg_mq_ob, &ds, &mappers, &pool4).unwrap();
    let base_mq_ob = ws_mq_ob
        .init_scores_vec_from_targets(&tt_mq, None, &pool4)
        .unwrap();
    let mq_ob_loss0 = mq_obj
        .eval_loss(ws_mq_ob.scores(), &tt_mq, &det, &pool4)
        .unwrap();
    let mut buf_mq_ob = CompiledObliviousTreeBuffer::with_capacities(4, 3, 16);
    let mut ob_trees_mq = Vec::new();
    let mut val_mq_ob = Vec::with_capacity(n_rows * 3);
    for _ in 0..n_rows {
        val_mq_ob.extend_from_slice(&base_mq_ob);
    }
    for iter in 0..cfg_mq_ob.n_estimators as usize {
        ws_mq_ob
            .prepare_iteration_gradients(iter, &tt_mq, &pool4)
            .unwrap();
        let tree = ws_mq_ob
            .build_next_oblivious_tree(iter, 0, &ds, &mappers, &tt_mq, &pool4, &mut buf_mq_ob)
            .unwrap();
        ws_mq_ob
            .update_quantized_scores_for_last_tree(&ds, 0, &mut val_mq_ob, &pool4)
            .unwrap();
        ob_trees_mq.push(tree);
    }
    let mq_ob_loss_end = mq_obj
        .eval_loss(ws_mq_ob.scores(), &tt_mq, &det, &pool4)
        .unwrap();
    assert!(
        mq_ob_loss_end < mq_ob_loss0 * 0.65,
        "MultiQuantile Oblivious VectorLeaf failed to converge: {mq_ob_loss0} -> {mq_ob_loss_end}"
    );
    let ens_mq_ob =
        TreeEnsemble::from_oblivious(n_cols, base_mq_ob, PostTransform::Identity, 3, ob_trees_mq)
            .unwrap();
    let mut preds_mq_ob = vec![0.0_f64; n_rows * 3];
    ens_mq_ob
        .predict_block_into(
            RowBlockView::RowMajorF32(view),
            true,
            &mut preds_mq_ob,
            &pool4,
        )
        .unwrap();
    for idx in 0..preds_mq_ob.len() {
        assert!((preds_mq_ob[idx] - ws_mq_ob.scores()[idx]).abs() <= 1e-11);
        assert!((val_mq_ob[idx] - ws_mq_ob.scores()[idx]).abs() <= 1e-11);
    }

    // --- 6C: NormalNLL (FlatTree VectorLeaf AND Oblivious VectorLeaf) ---
    let nn_obj = NormalNllObjective;
    for is_oblivious in [false, true] {
        let policy = if is_oblivious {
            TreeGrowthPolicy::Oblivious { depth: 4 }
        } else {
            TreeGrowthPolicy::LeafWise {
                num_leaves: 8,
                max_depth: Some(4),
            }
        };
        let cfg_nn = BoostingConfig {
            objective: ObjectiveSpec::NormalNLL,
            multi_output_strategy: MultiOutputStrategy::VectorLeaf,
            n_estimators: 12,
            learning_rate: 0.1,
            growth: TreeGrowthConfig {
                policy,
                min_child_samples: 8,
                min_child_weight: 0.01,
                min_split_gain: 0.0,
            },
            regularization: RegularizationConfig {
                reg_lambda: 2.0,
                max_delta_step: Some(1.0),
                ..RegularizationConfig::default()
            },
            determinism: det,
            parallelism: ParallelismConfig {
                num_threads: Some(4),
                mode: ParallelMode::ForceColWise,
            },
            ..BoostingConfig::default()
        };
        let mut ws_nn = GbdtWorkspace::try_new(&cfg_nn, &ds, &mappers, &pool4).unwrap();
        ws_nn
            .init_scores_vec_from_targets(&tt_mq, None, &pool4)
            .unwrap();
        let nll0 = nn_obj
            .eval_loss(ws_nn.scores(), &tt_mq, &det, &pool4)
            .unwrap();
        if is_oblivious {
            let mut buf = CompiledObliviousTreeBuffer::with_capacities(4, 2, 16);
            for iter in 0..cfg_nn.n_estimators as usize {
                ws_nn
                    .prepare_iteration_gradients(iter, &tt_mq, &pool4)
                    .unwrap();
                let _ = ws_nn
                    .build_next_oblivious_tree(iter, 0, &ds, &mappers, &tt_mq, &pool4, &mut buf)
                    .unwrap();
            }
        } else {
            let mut buf = CompiledTreeBuffer::with_capacities_and_leaf_dim(31, 16, 2);
            for iter in 0..cfg_nn.n_estimators as usize {
                ws_nn
                    .prepare_iteration_gradients(iter, &tt_mq, &pool4)
                    .unwrap();
                let _ = ws_nn
                    .build_next_tree(iter, 0, &ds, &mappers, &tt_mq, &pool4, &mut buf)
                    .unwrap();
            }
        }
        let nll_end = nn_obj
            .eval_loss(ws_nn.scores(), &tt_mq, &det, &pool4)
            .unwrap();
        assert!(
            nll_end.is_finite() && nll_end < nll0 - 0.1,
            "NormalNLL (oblivious={is_oblivious}) failed to reduce NLL: {nll0} -> {nll_end}"
        );
    }

    // --- 6D: MulticlassSoftmax FlatTree VectorLeaf parity ---
    let y_mc4: Vec<f64> = (0..n_rows)
        .map(|r| {
            let x0 = features[r * n_cols];
            let x1 = features[r * n_cols + 1];
            match (x0 >= 0.0, x1 >= 0.0) {
                (false, false) => 0.0,
                (false, true) => 1.0,
                (true, false) => 2.0,
                (true, true) => 3.0,
            }
        })
        .collect();
    let tt_mc4 = TrainingTargets::new_f64(&y_mc4);
    let cfg_mc4 = BoostingConfig {
        objective: ObjectiveSpec::MulticlassSoftmax { num_classes: 4 },
        multi_output_strategy: MultiOutputStrategy::VectorLeaf,
        n_estimators: 5,
        learning_rate: 0.2,
        growth: TreeGrowthConfig {
            policy: TreeGrowthPolicy::LeafWise {
                num_leaves: 8,
                max_depth: Some(4),
            },
            min_child_samples: 5,
            min_child_weight: 0.01,
            min_split_gain: 0.0,
        },
        determinism: det,
        parallelism: ParallelismConfig {
            num_threads: Some(4),
            mode: ParallelMode::ForceColWise,
        },
        ..BoostingConfig::default()
    };
    let mut ws_mc4 = GbdtWorkspace::try_new(&cfg_mc4, &ds, &mappers, &pool4).unwrap();
    let base_mc4 = ws_mc4
        .init_scores_vec_from_targets(&tt_mc4, None, &pool4)
        .unwrap();
    let mut buf_mc4 = CompiledTreeBuffer::with_capacities_and_leaf_dim(31, 16, 4);
    let mut trees_mc4 = Vec::new();
    for iter in 0..cfg_mc4.n_estimators as usize {
        ws_mc4
            .prepare_iteration_gradients(iter, &tt_mc4, &pool4)
            .unwrap();
        trees_mc4.push(
            ws_mc4
                .build_next_tree(iter, 0, &ds, &mappers, &tt_mc4, &pool4, &mut buf_mc4)
                .unwrap(),
        );
    }
    let ens_mc4 =
        TreeEnsemble::try_new_with_leaf_dim(n_cols, base_mc4, PostTransform::Softmax, 4, trees_mc4)
            .unwrap();
    let mut preds_mc4 = vec![0.0_f64; n_rows * 4];
    ens_mc4
        .predict_block_into(
            RowBlockView::RowMajorF32(view),
            true,
            &mut preds_mc4,
            &pool4,
        )
        .unwrap();
    for (idx, &pred) in preds_mc4.iter().enumerate() {
        assert!((pred - ws_mc4.scores()[idx]).abs() <= 1e-11);
    }
}

// ============================================================================
// 7. Custom Objective / Metric Substrate Hooks (#19): target_cols,
//    validate_config, row_indices, ObjectiveScratch, EvalScratch
// ============================================================================

/// Stateful sorting custom 2-target objective exercising every `#19` hook with zero
/// per-iteration heap allocations!
#[derive(Debug)]
struct CustomAuxPairObjective {
    aux_scale: Vec<f64>,
}

impl Objective for CustomAuxPairObjective {
    fn name(&self) -> &'static str {
        "custom_aux_pair"
    }

    fn default_metric_name(&self) -> &'static str {
        "custom_aux_pair_metric"
    }

    fn post_transform(&self) -> PostTransform {
        PostTransform::Identity
    }

    fn num_outputs(&self) -> usize {
        2
    }

    fn target_cols(&self) -> usize {
        2
    }

    fn validate_config(&self, config: &BoostingConfig) -> Result<()> {
        if matches!(config.boosting, BoostingType::Rf) {
            return Err(ArborError::InvalidConfig {
                field: "boosting",
                reason: "custom_aux_pair rejects Random Forest mode".to_string(),
            });
        }
        Ok(())
    }

    fn validate_targets(&self, data: &TrainingTargets<'_>, n_rows: usize) -> Result<()> {
        if data.targets.len() != n_rows * 2 {
            return Err(ArborError::ShapeMismatch {
                context: "CustomAuxPairObjective::validate_targets",
                expected: n_rows * 2,
                actual: data.targets.len(),
            });
        }
        if let Some(ri) = data.row_indices
            && ri.len() != n_rows
        {
            return Err(ArborError::ShapeMismatch {
                context: "CustomAuxPairObjective::row_indices",
                expected: n_rows,
                actual: ri.len(),
            });
        }
        Ok(())
    }

    fn init_scores(
        &self,
        _data: &TrainingTargets<'_>,
        _determinism: &DeterminismConfig,
        _pool: &ThreadPool,
    ) -> Result<Vec<f64>> {
        Ok(vec![0.0, 0.0])
    }

    fn prepare_scratch(&self, n_rows: usize, scratch: &mut ObjectiveScratch) {
        scratch.ensure_f64_len(n_rows);
        scratch.ensure_u32_len(n_rows);
    }

    fn compute_gradients(
        &self,
        scores: &[f64],
        data: &TrainingTargets<'_>,
        output_idx: usize,
        out_gh: &mut [GradHess],
        pool: &ThreadPool,
    ) -> Result<()> {
        let n_rows = data.targets.len() / 2;
        let mut all = vec![GradHess::default(); n_rows * 2];
        self.compute_all_gradients(scores, data, &mut all, pool)?;
        out_gh.copy_from_slice(&all[output_idx * n_rows..(output_idx + 1) * n_rows]);
        Ok(())
    }

    fn compute_all_gradients(
        &self,
        scores: &[f64],
        data: &TrainingTargets<'_>,
        out_gh: &mut [GradHess],
        pool: &ThreadPool,
    ) -> Result<()> {
        let mut local = ObjectiveScratch::new();
        self.prepare_scratch(data.targets.len() / 2, &mut local);
        self.compute_all_gradients_with_scratch(scores, data, out_gh, &mut local, pool)
    }

    fn compute_all_gradients_with_scratch(
        &self,
        scores: &[f64],
        data: &TrainingTargets<'_>,
        out_gh: &mut [GradHess],
        scratch: &mut ObjectiveScratch,
        _pool: &ThreadPool,
    ) -> Result<()> {
        let n_rows = data.targets.len() / 2;
        let row_indices = data.row_indices.ok_or_else(|| ArborError::InvalidData {
            context: "CustomAuxPairObjective",
            reason: "expected row_indices to be propagated".to_string(),
        })?;
        for i in 0..n_rows {
            scratch.u32_buf[i] = i as u32;
            scratch.f64_buf[i] = scores[i * 2];
        }
        let s_f64 = &scratch.f64_buf[..n_rows];
        scratch.u32_buf[..n_rows]
            .sort_unstable_by(|&a, &b| s_f64[a as usize].total_cmp(&s_f64[b as usize]));
        for (rank, &i_u32) in scratch.u32_buf[..n_rows].iter().enumerate() {
            let i = i_u32 as usize;
            let aux = self.aux_scale[row_indices[i] as usize];
            let weight = aux * (1.0 + (rank as f64) / (n_rows as f64));
            let y0 = data.targets.at_f64(i * 2);
            let y1 = data.targets.at_f64(i * 2 + 1);
            out_gh[i] = GradHess {
                grad: (weight * (scores[i * 2] - y0)) as f32,
                hess: weight as f32,
            };
            out_gh[n_rows + i] = GradHess {
                grad: (weight * (scores[i * 2 + 1] - y1)) as f32,
                hess: weight as f32,
            };
        }
        Ok(())
    }

    fn eval_loss(
        &self,
        scores: &[f64],
        data: &TrainingTargets<'_>,
        _determinism: &DeterminismConfig,
        _pool: &ThreadPool,
    ) -> Result<f64> {
        let n_rows = data.targets.len() / 2;
        let mut s = 0.0_f64;
        for i in 0..n_rows {
            let d0 = scores[i * 2] - data.targets.at_f64(i * 2);
            let d1 = scores[i * 2 + 1] - data.targets.at_f64(i * 2 + 1);
            s += 0.5 * (d0 * d0 + d1 * d1);
        }
        Ok(s / (n_rows as f64))
    }
}

#[derive(Debug)]
struct CustomAuxPairMetric {
    aux_scale: Vec<f64>,
}

impl Metric for CustomAuxPairMetric {
    fn name(&self) -> &'static str {
        "custom_aux_pair_metric"
    }

    fn higher_is_better(&self) -> bool {
        false
    }

    fn target_cols(&self) -> usize {
        2
    }

    fn validate_targets(&self, data: &EvalTargets<'_>, n_rows: usize) -> Result<()> {
        if data.targets.len() != n_rows * 2 {
            return Err(ArborError::ShapeMismatch {
                context: "CustomAuxPairMetric::validate_targets",
                expected: n_rows * 2,
                actual: data.targets.len(),
            });
        }
        Ok(())
    }

    fn prepare_eval_scratch(&self, n_rows: usize, scratch: &mut EvalScratch) {
        scratch.ensure_f64_len(n_rows);
        scratch.ensure_order_len(n_rows);
    }

    fn evaluate(
        &self,
        scores: &[f64],
        targets: &EvalTargets<'_>,
        pool: &ThreadPool,
    ) -> Result<f64> {
        let mut scratch = EvalScratch::new();
        self.prepare_eval_scratch(targets.targets.len() / 2, &mut scratch);
        self.evaluate_with_eval_scratch(scores, targets, &mut scratch, pool)
    }

    fn evaluate_with_eval_scratch(
        &self,
        scores: &[f64],
        targets: &EvalTargets<'_>,
        scratch: &mut EvalScratch,
        _pool: &ThreadPool,
    ) -> Result<f64> {
        let n_rows = targets.targets.len() / 2;
        let ri = targets.row_indices.ok_or_else(|| ArborError::InvalidData {
            context: "CustomAuxPairMetric",
            reason: "expected EvalTargets::row_indices".to_string(),
        })?;
        for i in 0..n_rows {
            let d0 = scores[i * 2] - targets.targets.at_f64(i * 2);
            let d1 = scores[i * 2 + 1] - targets.targets.at_f64(i * 2 + 1);
            scratch.f64_buf[i] = self.aux_scale[ri[i] as usize] * (d0 * d0 + d1 * d1);
            scratch.order_buf[i] = i as u32;
        }
        let vals = &scratch.f64_buf[..n_rows];
        scratch.order_buf[..n_rows]
            .sort_unstable_by(|&a, &b| vals[a as usize].total_cmp(&vals[b as usize]));
        let sum: f64 = scratch.order_buf[..n_rows]
            .iter()
            .map(|&idx| scratch.f64_buf[idx as usize])
            .sum();
        Ok(sum / (n_rows as f64))
    }
}

#[test]
fn custom_objective_and_metric_substrate_hooks_contract() {
    let _guard = TEST_PHASE_LOCK.read().unwrap_or_else(|e| e.into_inner());
    let pool = ThreadPool::new(2).unwrap();
    let det = det_cfg(707);

    let n_rows = 64usize;
    let n_cols = 4usize;
    let mut rng = SplitMix64::new(707);
    let features: Vec<f32> = (0..n_rows * n_cols)
        .map(|_| (next_unit_f64(&mut rng) * 2.0 - 1.0) as f32)
        .collect();
    let kinds = [FeatureKind::Numerical; 4];
    let (ds, mappers) = QuantizedDataset::from_row_major_f32(
        RowMajorView::try_new(&features, n_rows, n_cols).unwrap(),
        &kinds,
        &BinningConfig {
            max_bin: 16,
            min_data_in_bin: 2,
            ..BinningConfig::default()
        },
        &det,
        &pool,
    )
    .unwrap();

    let aux_scale: Vec<f64> = (0..n_rows * 2)
        .map(|i| 0.5 + (i % 5) as f64 * 0.25)
        .collect();
    let row_indices: Vec<u32> = (0..n_rows).map(|i| (i * 2) as u32).collect();
    let y: Vec<f64> = (0..n_rows * 2)
        .map(|i| (next_unit_f64(&mut rng) - 0.5) * 4.0 + (i % 2) as f64)
        .collect();
    let obj = CustomAuxPairObjective {
        aux_scale: aux_scale.clone(),
    };
    let metric = CustomAuxPairMetric { aux_scale };

    // validate_config rejects RF upfront!
    let rf_cfg = BoostingConfig {
        boosting: BoostingType::Rf,
        multi_output_strategy: MultiOutputStrategy::VectorLeaf,
        ..BoostingConfig::default()
    };
    assert!(GbdtWorkspace::try_new_for_objective(&rf_cfg, &obj, &ds, &mappers, &pool).is_err());

    // Valid GBDT Oblivious VectorLeaf run using custom objective + row_indices + ObjectiveScratch.
    let cfg = BoostingConfig {
        multi_output_strategy: MultiOutputStrategy::VectorLeaf,
        n_estimators: 4,
        learning_rate: 0.2,
        growth: TreeGrowthConfig {
            policy: TreeGrowthPolicy::Oblivious { depth: 3 },
            min_child_samples: 3,
            min_child_weight: 0.01,
            min_split_gain: 0.0,
        },
        determinism: det,
        parallelism: ParallelismConfig {
            num_threads: Some(2),
            mode: ParallelMode::ForceColWise,
        },
        ..BoostingConfig::default()
    };
    let mut ws = GbdtWorkspace::try_new_for_objective(&cfg, &obj, &ds, &mappers, &pool).unwrap();
    let tt = TrainingTargets::new_f64(&y).with_row_indices(&row_indices);
    let et = EvalTargets::new_f64(&y).with_row_indices(&row_indices);
    ws.init_scores_with_objective(&obj, &tt, None, &pool)
        .unwrap();

    let mut eval_scratch = EvalScratch::new();
    metric.prepare_eval_scratch(n_rows, &mut eval_scratch);
    let m0 = metric
        .evaluate_with_eval_scratch(ws.scores(), &et, &mut eval_scratch, &pool)
        .unwrap();

    let mut buf = CompiledObliviousTreeBuffer::with_capacities(3, 2, 16);
    for iter in 0..4 {
        ws.prepare_iteration_gradients_with_objective(iter, &obj, &tt, &pool)
            .unwrap();
        ws.build_next_oblivious_tree_with_objective_into_buffer(
            iter, 0, &obj, &ds, &mappers, &tt, &pool, &mut buf,
        )
        .unwrap();
    }
    let m_end = metric
        .evaluate_with_eval_scratch(ws.scores(), &et, &mut eval_scratch, &pool)
        .unwrap();
    assert!(
        m_end < m0,
        "custom objective did not improve metric: {m0} -> {m_end}"
    );
}

// ============================================================================
// 8. 0-ULP 1T == 4T == 14T Determinism + CountingAllocator == 0 Hot-Loop Gate
// ============================================================================

#[test]
fn zero_ulp_determinism_1t_4t_14t_and_zero_alloc_hot_loop() {
    // Exclusive lock guarantees no other test thread allocates during `TRACKING = true`.
    let _write_guard = TEST_PHASE_LOCK.write().unwrap_or_else(|e| e.into_inner());

    let pool1 = ThreadPool::new(1).unwrap();
    let pool4 = ThreadPool::new(4).unwrap();
    let pool14 = ThreadPool::new(14).unwrap();
    // Warm up worker thread TLS state prior to CountingAllocator tracking.
    pool1.broadcast(|_, _| {});
    pool4.broadcast(|_, _| {});
    pool14.broadcast(|_, _| {});

    let det = det_cfg(808);
    let n_rows = 600usize;
    let n_cols = 14usize;
    let mut rng = SplitMix64::new(808);
    let mut features = vec![0.0_f32; n_rows * n_cols];
    for r in 0..n_rows {
        for c in 0..n_cols {
            features[r * n_cols + c] = if c == 12 {
                (r % 5) as f32
            } else if c == 13 {
                (r % 9) as f32
            } else if r % 29 == c && c >= 2 {
                f32::NAN
            } else {
                (next_unit_f64(&mut rng) * 6.0 - 3.0) as f32
            };
        }
    }
    let mut kinds = [FeatureKind::Numerical; 14];
    let cat_kind = FeatureKind::Categorical { cardinality: 16 };
    kinds[12] = cat_kind;
    kinds[13] = cat_kind;

    let binning = BinningConfig {
        max_bin: 32,
        min_data_in_bin: 2,
        enable_efb: true,
        ..BinningConfig::default()
    };
    let (ds, mappers) = QuantizedDataset::from_row_major_f32(
        RowMajorView::try_new(&features, n_rows, n_cols).unwrap(),
        &kinds,
        &binning,
        &det,
        &pool4,
    )
    .unwrap();

    // Targets for each scenario.
    let y_reg: Vec<f64> = (0..n_rows)
        .map(|r| 2.0 * (features[r * n_cols] as f64) - (features[r * n_cols + 1] as f64))
        .collect();
    let y_gamma: Vec<f64> = y_reg.iter().map(|&v| (0.25 * v).exp() + 0.1).collect();
    let y_mc7: Vec<f64> = (0..n_rows).map(|r| (r % 7) as f64).collect();
    let mut y_mr3 = Vec::with_capacity(n_rows * 3);
    for (r, &yr) in y_reg.iter().enumerate() {
        y_mr3.push(yr);
        y_mr3.push(-0.5 * yr + 1.0);
        y_mr3.push((r % 5) as f64);
    }

    struct DetScenario<'a> {
        label: &'static str,
        objective: ObjectiveSpec,
        strategy: MultiOutputStrategy,
        policy: TreeGrowthPolicy,
        targets: &'a [f64],
        leaf_dim: u32,
        is_oblivious: bool,
    }

    let scenarios = [
        DetScenario {
            label: "Oblivious D=6 Scalar L2",
            objective: ObjectiveSpec::L2,
            strategy: MultiOutputStrategy::default(),
            policy: TreeGrowthPolicy::Oblivious { depth: 6 },
            targets: &y_reg,
            leaf_dim: 1,
            is_oblivious: true,
        },
        DetScenario {
            label: "Oblivious D=4 Scalar Gamma",
            objective: ObjectiveSpec::Gamma,
            strategy: MultiOutputStrategy::default(),
            policy: TreeGrowthPolicy::Oblivious { depth: 4 },
            targets: &y_gamma,
            leaf_dim: 1,
            is_oblivious: true,
        },
        DetScenario {
            label: "Oblivious D=6 VectorLeaf MulticlassSoftmax K=7",
            objective: ObjectiveSpec::MulticlassSoftmax { num_classes: 7 },
            strategy: MultiOutputStrategy::VectorLeaf,
            policy: TreeGrowthPolicy::Oblivious { depth: 6 },
            targets: &y_mc7,
            leaf_dim: 7,
            is_oblivious: true,
        },
        DetScenario {
            label: "Oblivious D=5 VectorLeaf MultiQuantile K=3",
            objective: ObjectiveSpec::MultiQuantile {
                alphas: vec![0.1, 0.5, 0.9],
            },
            strategy: MultiOutputStrategy::VectorLeaf,
            policy: TreeGrowthPolicy::Oblivious { depth: 5 },
            targets: &y_reg,
            leaf_dim: 3,
            is_oblivious: true,
        },
        DetScenario {
            label: "Oblivious D=5 VectorLeaf NormalNLL K=2",
            objective: ObjectiveSpec::NormalNLL,
            strategy: MultiOutputStrategy::VectorLeaf,
            policy: TreeGrowthPolicy::Oblivious { depth: 5 },
            targets: &y_reg,
            leaf_dim: 2,
            is_oblivious: true,
        },
        DetScenario {
            label: "FlatTree LeafWise VectorLeaf MultiRMSE K=3",
            objective: ObjectiveSpec::MultiRMSE { num_targets: 3 },
            strategy: MultiOutputStrategy::VectorLeaf,
            policy: TreeGrowthPolicy::LeafWise {
                num_leaves: 15,
                max_depth: Some(5),
            },
            targets: &y_mr3,
            leaf_dim: 3,
            is_oblivious: false,
        },
        DetScenario {
            label: "FlatTree DepthWise VectorLeaf MultiQuantile K=3",
            objective: ObjectiveSpec::MultiQuantile {
                alphas: vec![0.1, 0.5, 0.9],
            },
            strategy: MultiOutputStrategy::VectorLeaf,
            policy: TreeGrowthPolicy::DepthWise {
                max_depth: 4,
                max_leaves: None,
            },
            targets: &y_reg,
            leaf_dim: 3,
            is_oblivious: false,
        },
    ];

    const NUM_ITERS: usize = 5;

    for sc in &scenarios {
        let make_cfg = |nt: usize| BoostingConfig {
            objective: sc.objective.clone(),
            multi_output_strategy: sc.strategy,
            n_estimators: NUM_ITERS as u32,
            learning_rate: 0.15,
            subsample: 0.85,
            colsample_bytree: 0.85,
            colsample_bynode: 0.85,
            growth: TreeGrowthConfig {
                policy: sc.policy,
                min_child_samples: 4,
                min_child_weight: 0.01,
                min_split_gain: 0.0,
            },
            determinism: det,
            parallelism: ParallelismConfig {
                num_threads: Some(nt),
                mode: ParallelMode::ForceColWise,
            },
            ..BoostingConfig::default()
        };

        let tt = TrainingTargets::new_f64(sc.targets);

        let run_and_capture = |nt: usize, pool: &ThreadPool, check_zero_alloc: bool| -> Vec<f64> {
            let cfg = make_cfg(nt);
            let mut ws = GbdtWorkspace::try_new(&cfg, &ds, &mappers, pool).unwrap();
            ws.init_scores_vec_from_targets(&tt, None, pool).unwrap();

            if sc.is_oblivious {
                let d = match sc.policy {
                    TreeGrowthPolicy::Oblivious { depth } => depth,
                    _ => unreachable!(),
                };
                let mut ob_buf = CompiledObliviousTreeBuffer::with_capacities(d, sc.leaf_dim, 64);
                if check_zero_alloc {
                    ALLOC_CALLS.store(0, Ordering::SeqCst);
                    REALLOC_CALLS.store(0, Ordering::SeqCst);
                    TRACKING.store(true, Ordering::SeqCst);
                }
                for iter in 0..NUM_ITERS {
                    ws.prepare_iteration_gradients(iter, &tt, pool).unwrap();
                    ws.build_next_oblivious_tree_into_buffer(
                        iter,
                        0,
                        &ds,
                        &mappers,
                        &tt,
                        pool,
                        &mut ob_buf,
                    )
                    .unwrap();
                }
                if check_zero_alloc {
                    TRACKING.store(false, Ordering::SeqCst);
                    let a = ALLOC_CALLS.load(Ordering::SeqCst);
                    let r = REALLOC_CALLS.load(Ordering::SeqCst);
                    assert_eq!(
                        (a, r),
                        (0, 0),
                        "{} ({nt}T): expected 0 heap allocations in hot loop, got alloc={a}, realloc={r}",
                        sc.label
                    );
                }
            } else {
                let mut ft_buf =
                    CompiledTreeBuffer::with_capacities_and_leaf_dim(63, 64, sc.leaf_dim);
                if check_zero_alloc {
                    ALLOC_CALLS.store(0, Ordering::SeqCst);
                    REALLOC_CALLS.store(0, Ordering::SeqCst);
                    TRACKING.store(true, Ordering::SeqCst);
                }
                for iter in 0..NUM_ITERS {
                    ws.prepare_iteration_gradients(iter, &tt, pool).unwrap();
                    ws.build_next_tree_into_buffer(iter, 0, &ds, &mappers, &tt, pool, &mut ft_buf)
                        .unwrap();
                }
                if check_zero_alloc {
                    TRACKING.store(false, Ordering::SeqCst);
                    let a = ALLOC_CALLS.load(Ordering::SeqCst);
                    let r = REALLOC_CALLS.load(Ordering::SeqCst);
                    assert_eq!(
                        (a, r),
                        (0, 0),
                        "{} ({nt}T): expected 0 heap allocations in hot loop, got alloc={a}, realloc={r}",
                        sc.label
                    );
                }
            }
            ws.scores().to_vec()
        };

        let s1 = run_and_capture(1, &pool1, false);
        let s4 = run_and_capture(4, &pool4, true);
        let s14 = run_and_capture(14, &pool14, false);
        assert_slice_bits_eq(&format!("{} 1T==4T", sc.label), &s1, &s4);
        assert_slice_bits_eq(&format!("{} 1T==14T", sc.label), &s1, &s14);
    }

    // Zero-alloc verification for Custom stateful sorting Objective (`ObjectiveScratch`) + Metric (`EvalScratch`).
    let aux_scale: Vec<f64> = (0..n_rows).map(|i| 0.5 + (i % 7) as f64 * 0.2).collect();
    let row_indices: Vec<u32> = (0..n_rows as u32).collect();
    let y_pair: Vec<f64> = (0..n_rows * 2).map(|i| (i % 11) as f64 * 0.3).collect();
    let custom_obj = CustomAuxPairObjective {
        aux_scale: aux_scale.clone(),
    };
    let custom_metric = CustomAuxPairMetric { aux_scale };
    let custom_cfg = BoostingConfig {
        multi_output_strategy: MultiOutputStrategy::VectorLeaf,
        n_estimators: NUM_ITERS as u32,
        learning_rate: 0.15,
        growth: TreeGrowthConfig {
            policy: TreeGrowthPolicy::Oblivious { depth: 4 },
            min_child_samples: 4,
            min_child_weight: 0.01,
            min_split_gain: 0.0,
        },
        determinism: det,
        parallelism: ParallelismConfig {
            num_threads: Some(4),
            mode: ParallelMode::ForceColWise,
        },
        ..BoostingConfig::default()
    };
    let mut custom_ws =
        GbdtWorkspace::try_new_for_objective(&custom_cfg, &custom_obj, &ds, &mappers, &pool4)
            .unwrap();
    let custom_tt = TrainingTargets::new_f64(&y_pair).with_row_indices(&row_indices);
    let custom_et = EvalTargets::new_f64(&y_pair).with_row_indices(&row_indices);
    custom_ws
        .init_scores_with_objective(&custom_obj, &custom_tt, None, &pool4)
        .unwrap();
    let mut custom_buf = CompiledObliviousTreeBuffer::with_capacities(4, 2, 64);
    let mut eval_scratch = EvalScratch::new();
    custom_metric.prepare_eval_scratch(n_rows, &mut eval_scratch);

    ALLOC_CALLS.store(0, Ordering::SeqCst);
    REALLOC_CALLS.store(0, Ordering::SeqCst);
    TRACKING.store(true, Ordering::SeqCst);
    for iter in 0..NUM_ITERS {
        custom_ws
            .prepare_iteration_gradients_with_objective(iter, &custom_obj, &custom_tt, &pool4)
            .unwrap();
        custom_ws
            .build_next_oblivious_tree_with_objective_into_buffer(
                iter,
                0,
                &custom_obj,
                &ds,
                &mappers,
                &custom_tt,
                &pool4,
                &mut custom_buf,
            )
            .unwrap();
        let _ = custom_metric
            .evaluate_with_eval_scratch(custom_ws.scores(), &custom_et, &mut eval_scratch, &pool4)
            .unwrap();
    }
    TRACKING.store(false, Ordering::SeqCst);
    let ca = ALLOC_CALLS.load(Ordering::SeqCst);
    let cr = REALLOC_CALLS.load(Ordering::SeqCst);
    assert_eq!(
        (ca, cr),
        (0, 0),
        "custom ObjectiveScratch/EvalScratch hot loop allocated: alloc={ca}, realloc={cr}"
    );
}

#[test]
fn independent_bruteforce_vector_flattree_root_split_oracle_numerical_and_categorical() {
    let _guard = TEST_PHASE_LOCK.read().unwrap_or_else(|e| e.into_inner());
    let pool4 = ThreadPool::new(4).unwrap();
    let det = det_cfg(909);

    let n_rows = 240usize;
    let n_cols = 4usize;
    let mut rng = SplitMix64::new(909);
    let mut features = vec![0.0_f32; n_rows * n_cols];
    for r in 0..n_rows {
        let x0 = if r % 17 == 0 {
            f32::NAN
        } else {
            (next_unit_f64(&mut rng) * 4.0 - 2.0) as f32
        };
        let x1 = (next_unit_f64(&mut rng) * 4.0 - 2.0) as f32;
        let c2 = if r % 19 == 0 {
            f32::NAN
        } else {
            (r % 3) as f32
        };
        let c3 = if r % 23 == 0 {
            f32::NAN
        } else {
            (r % 7) as f32
        };
        features[r * n_cols] = x0;
        features[r * n_cols + 1] = x1;
        features[r * n_cols + 2] = c2;
        features[r * n_cols + 3] = c3;
    }
    let cat_kind = FeatureKind::Categorical { cardinality: 16 };
    let kinds = [
        FeatureKind::Numerical,
        FeatureKind::Numerical,
        cat_kind,
        cat_kind,
    ];
    let (ds, mappers) = QuantizedDataset::from_row_major_f32(
        RowMajorView::try_new(&features, n_rows, n_cols).unwrap(),
        &kinds,
        &BinningConfig {
            max_bin: 32,
            min_data_in_bin: 2,
            enable_efb: false,
            ..BinningConfig::default()
        },
        &det,
        &pool4,
    )
    .unwrap();

    // Target strongly driven by high-cardinality categorical `c3` AND numerical `x0`!
    let k = 3usize;
    let mut y = vec![0.0_f64; n_rows * k];
    for r in 0..n_rows {
        let c3 = if features[r * n_cols + 3].is_nan() {
            0.0
        } else {
            features[r * n_cols + 3] as f64
        };
        let x1 = features[r * n_cols + 1] as f64;
        y[r * k] = if c3 >= 4.0 { 4.0 } else { -2.0 } + 0.3 * x1;
        y[r * k + 1] = -0.8 * c3 + 0.5 * x1;
        y[r * k + 2] = (c3 - 3.0) * (c3 - 3.0) - 4.0;
    }
    let tt = TrainingTargets::new_f64(&y);
    let reg = RegularizationConfig {
        reg_alpha: 0.2,
        reg_lambda: 1.5,
        cat_l2: 2.0,
        cat_smooth: 4.0,
        max_cat_to_onehot: 4,
        min_data_per_group: 4,
        ..RegularizationConfig::default()
    };
    let cfg = BoostingConfig {
        objective: ObjectiveSpec::MultiRMSE { num_targets: k },
        multi_output_strategy: MultiOutputStrategy::VectorLeaf,
        n_estimators: 1,
        learning_rate: 0.25,
        growth: TreeGrowthConfig {
            policy: TreeGrowthPolicy::DepthWise {
                max_depth: 1,
                max_leaves: Some(2),
            },
            min_child_samples: 4,
            min_child_weight: 0.1,
            min_split_gain: 0.0,
        },
        regularization: reg,
        grad_hess_precision: GradHessPrecision::F64,
        determinism: det,
        parallelism: ParallelismConfig {
            num_threads: Some(4),
            mode: ParallelMode::ForceColWise,
        },
        ..BoostingConfig::default()
    };

    let mut ws = GbdtWorkspace::try_new(&cfg, &ds, &mappers, &pool4).unwrap();
    let base = ws.init_scores_vec_from_targets(&tt, None, &pool4).unwrap();
    ws.prepare_iteration_gradients(0, &tt, &pool4).unwrap();
    let mut buf = CompiledTreeBuffer::with_capacities_and_leaf_dim(3, 16, k as u32);
    let flat_tree = ws
        .build_next_tree(0, 0, &ds, &mappers, &tt, &pool4, &mut buf)
        .unwrap();

    // At depth 1 (root split only), FlatTree VectorLeaf MUST match the independent brute-force
    // depth-1 oblivious oracle to <= 1e-11 (same feature, split, gain, and both vector leaves!).
    let mut grads = vec![GradHessF64::default(); n_rows * k];
    for r in 0..n_rows {
        for c in 0..k {
            grads[c * n_rows + r] = GradHessF64 {
                grad: base[c] - y[r * k + c],
                hess: 1.0,
            };
        }
    }
    let oracle = brute_force_oblivious_tree_oracle(
        &ds,
        &grads,
        k,
        1,
        &cfg.growth,
        &reg,
        cfg.learning_rate,
        &[],
        None,
    );
    assert_eq!(oracle.splits.len(), 1);
    let root = flat_tree.nodes()[0];
    assert!(!root.is_leaf());
    assert_eq!(root.feature as usize, oracle.splits[0].feature);
    assert_eq!(root.is_categorical(), oracle.splits[0].is_categorical);
    assert_eq!(root.default_left(), oracle.splits[0].default_left);
    let root_gain = flat_tree.stats().unwrap()[0].split_gain;
    assert!(
        (root_gain - oracle.splits[0].gain).abs() <= 1e-11 * oracle.splits[0].gain.abs().max(1.0),
        "vector FlatTree root gain {root_gain} vs oracle {}",
        oracle.splits[0].gain
    );
    let lv = flat_tree.leaf_values().unwrap();
    assert_eq!(lv.len(), 2 * k);
    for idx in 0..2 * k {
        assert!(
            (lv[idx] - oracle.leaf_values[idx]).abs()
                <= 1e-11 * oracle.leaf_values[idx].abs().max(1.0),
            "vector FlatTree leaf[{idx}]: got {} vs oracle {}",
            lv[idx],
            oracle.leaf_values[idx]
        );
    }
}

fn sample_standard_normal(rng: &mut SplitMix64) -> f64 {
    let u1 = ((rng.next_u64() >> 11) as f64 * (1.0 / ((1u64 << 53) as f64))).max(1e-15);
    let u2 = (rng.next_u64() >> 11) as f64 * (1.0 / ((1u64 << 53) as f64));
    (-2.0 * u1.ln()).sqrt() * (2.0 * core::f64::consts::PI * u2).cos()
}

fn mean_normal_nll(y: &[f64], raw_preds: &[f64]) -> f64 {
    let n = y.len();
    assert_eq!(raw_preds.len(), 2 * n);
    let mut sum = 0.0_f64;
    for i in 0..n {
        sum += normal_nll_loss_sample(y[i], raw_preds[2 * i], raw_preds[2 * i + 1]);
    }
    sum / (n as f64)
}

#[test]
fn normal_nll_oblivious_vector_leaf_matches_separate_trees_and_scale_equivariance() {
    let _guard = TEST_PHASE_LOCK.read().unwrap();
    let n_train = 4_000usize;
    let n_test = 1_000usize;
    let n_total = n_train + n_test;
    let n_cols = 6usize;

    let mut rng = SplitMix64::new(0x24B0_BEEF_CAFE_0001);
    let mut x_all = vec![0.0_f32; n_total * n_cols];
    let mut y_homo = vec![0.0_f64; n_total];
    let mut y_hetero = vec![0.0_f64; n_total];
    for r in 0..n_total {
        for c in 0..n_cols {
            let u = ((rng.next_u64() >> 11) as f64 * (1.0 / ((1u64 << 53) as f64))) * 2.0 - 1.0;
            x_all[r * n_cols + c] = u as f32;
        }
        let x0 = x_all[r * n_cols] as f64;
        let x1 = x_all[r * n_cols + 1] as f64;
        let x2 = x_all[r * n_cols + 2] as f64;
        let signal = 1.8 * x0 + 0.35 * x0 * x0 - 1.4 * x1 + 0.9 * x2.sin();
        let eps_h = sample_standard_normal(&mut rng);
        let eps_v = sample_standard_normal(&mut rng);
        y_homo[r] = signal + 0.35 * eps_h;
        let sigma_x = (-1.2 + 0.8 * x0).exp();
        y_hetero[r] = signal + sigma_x * eps_v;
    }

    let x_train = RowMajorView::try_new(&x_all[..n_train * n_cols], n_train, n_cols).unwrap();
    let x_test = RowMajorView::try_new(&x_all[n_train * n_cols..], n_test, n_cols).unwrap();
    let y_homo_train = &y_homo[..n_train];
    let y_homo_test = &y_homo[n_train..];
    let y_hetero_train = &y_hetero[..n_train];
    let y_hetero_test = &y_hetero[n_train..];

    let base_reg = RegularizationConfig {
        reg_lambda: 1.0,
        ..RegularizationConfig::default()
    };
    let det_1t = DeterminismConfig {
        deterministic: true,
        ..DeterminismConfig::default()
    };

    // 1. Homoscedastic parity: Oblivious(6) VectorLeaf vs SeparateTrees (`<= SeparateTrees + 0.015`).
    let cfg_ob_vl = BoostingConfig {
        objective: ObjectiveSpec::NormalNLL,
        multi_output_strategy: MultiOutputStrategy::VectorLeaf,
        n_estimators: 80,
        learning_rate: 0.1,
        growth: TreeGrowthConfig {
            policy: TreeGrowthPolicy::Oblivious { depth: 6 },
            min_child_samples: 20,
            min_child_weight: 1.0,
            min_split_gain: 0.0,
        },
        regularization: base_reg,
        determinism: det_1t,
        parallelism: ParallelismConfig {
            num_threads: Some(4),
            mode: ParallelMode::Auto,
        },
        ..BoostingConfig::default()
    };
    let mut cfg_ob_sep = cfg_ob_vl.clone();
    cfg_ob_sep.multi_output_strategy = MultiOutputStrategy::SeparateTrees;
    let mut cfg_lw_sep = cfg_ob_sep.clone();
    cfg_lw_sep.growth.policy = TreeGrowthPolicy::LeafWise {
        num_leaves: 64,
        max_depth: Some(6),
    };

    let model_ob_vl = GbdtBooster::new(cfg_ob_vl.clone())
        .unwrap()
        .fit_block_f64(RowBlockView::RowMajorF32(x_train), y_homo_train)
        .unwrap();
    let model_ob_sep = GbdtBooster::new(cfg_ob_sep)
        .unwrap()
        .fit_block_f64(RowBlockView::RowMajorF32(x_train), y_homo_train)
        .unwrap();
    let model_lw_sep = GbdtBooster::new(cfg_lw_sep)
        .unwrap()
        .fit_block_f64(RowBlockView::RowMajorF32(x_train), y_homo_train)
        .unwrap();

    let mut pred_ob_vl = vec![0.0_f64; 2 * n_test];
    let mut pred_ob_sep = vec![0.0_f64; 2 * n_test];
    let mut pred_lw_sep = vec![0.0_f64; 2 * n_test];
    let pool4 = ThreadPool::new(4).unwrap();
    model_ob_vl
        .ensemble()
        .predict_block_into(
            RowBlockView::RowMajorF32(x_test),
            true,
            &mut pred_ob_vl,
            &pool4,
        )
        .unwrap();
    model_ob_sep
        .ensemble()
        .predict_block_into(
            RowBlockView::RowMajorF32(x_test),
            true,
            &mut pred_ob_sep,
            &pool4,
        )
        .unwrap();
    model_lw_sep
        .ensemble()
        .predict_block_into(
            RowBlockView::RowMajorF32(x_test),
            true,
            &mut pred_lw_sep,
            &pool4,
        )
        .unwrap();

    let nll_ob_vl = mean_normal_nll(y_homo_test, &pred_ob_vl);
    let nll_ob_sep = mean_normal_nll(y_homo_test, &pred_ob_sep);
    let nll_lw_sep = mean_normal_nll(y_homo_test, &pred_lw_sep);
    eprintln!(
        "NormalNLL homoscedastic test NLL: Oblivious(6) VectorLeaf={nll_ob_vl:.6}, \
         Oblivious(6) SeparateTrees={nll_ob_sep:.6}, LeafWise SeparateTrees={nll_lw_sep:.6}"
    );
    assert!(
        nll_ob_vl <= nll_ob_sep + 0.015,
        "Oblivious(6) VectorLeaf test NLL ({nll_ob_vl:.6}) exceeded Oblivious SeparateTrees ({nll_ob_sep:.6}) + 0.015"
    );
    assert!(
        nll_ob_vl <= nll_lw_sep + 0.015,
        "Oblivious(6) VectorLeaf test NLL ({nll_ob_vl:.6}) exceeded LeafWise SeparateTrees ({nll_lw_sep:.6}) + 0.015"
    );

    // 2. Heteroscedastic: Oblivious(6) VectorLeaf must recover spatially varying log_sigma(x)
    // and beat constant-sigma homoscedastic baseline by >= 0.20 nats!
    let model_het = GbdtBooster::new(cfg_ob_vl.clone())
        .unwrap()
        .fit_block_f64(RowBlockView::RowMajorF32(x_train), y_hetero_train)
        .unwrap();
    let mut pred_het_train = vec![0.0_f64; 2 * n_train];
    let mut pred_het_test = vec![0.0_f64; 2 * n_test];
    model_het
        .ensemble()
        .predict_block_into(
            RowBlockView::RowMajorF32(x_train),
            true,
            &mut pred_het_train,
            &pool4,
        )
        .unwrap();
    model_het
        .ensemble()
        .predict_block_into(
            RowBlockView::RowMajorF32(x_test),
            true,
            &mut pred_het_test,
            &pool4,
        )
        .unwrap();
    let nll_het = mean_normal_nll(y_hetero_test, &pred_het_test);
    // Constant-sigma baseline using the fitted mu(x) and global residual MLE variance on train.
    let train_mse: f64 = (0..n_train)
        .map(|i| {
            let r = pred_het_train[2 * i] - y_hetero_train[i];
            r * r
        })
        .sum::<f64>()
        / (n_train as f64);
    let const_log_sigma = 0.5 * train_mse.max(1e-30).ln();
    let mut pred_const_sigma = pred_het_test.clone();
    for i in 0..n_test {
        pred_const_sigma[2 * i + 1] = const_log_sigma;
    }
    let nll_const_sigma = mean_normal_nll(y_hetero_test, &pred_const_sigma);
    eprintln!(
        "NormalNLL heteroscedastic test NLL: Oblivious(6) VectorLeaf={nll_het:.6}, \
         const-sigma baseline={nll_const_sigma:.6} (gain={:.6} nats)",
        nll_const_sigma - nll_het
    );
    assert!(
        nll_het + 0.20 <= nll_const_sigma,
        "Heteroscedastic Oblivious(6) VectorLeaf ({nll_het:.6}) failed to beat const-sigma baseline ({nll_const_sigma:.6}) by >= 0.20 nats"
    );

    // 3. 0-ULP 1T == 4T determinism on NormalNLL Oblivious(6) VectorLeaf.
    let mut cfg_1t = cfg_ob_vl.clone();
    cfg_1t.n_estimators = 12;
    cfg_1t.parallelism.num_threads = Some(1);
    let mut cfg_4t = cfg_1t.clone();
    cfg_4t.parallelism.num_threads = Some(4);
    let m1 = GbdtBooster::new(cfg_1t)
        .unwrap()
        .fit_block_f64(RowBlockView::RowMajorF32(x_train), y_hetero_train)
        .unwrap();
    let m4 = GbdtBooster::new(cfg_4t)
        .unwrap()
        .fit_block_f64(RowBlockView::RowMajorF32(x_train), y_hetero_train)
        .unwrap();
    let pool1 = ThreadPool::new(1).unwrap();
    let mut p1 = vec![0.0_f64; 2 * n_test];
    let mut p4 = vec![0.0_f64; 2 * n_test];
    m1.ensemble()
        .predict_block_into(RowBlockView::RowMajorF32(x_test), true, &mut p1, &pool1)
        .unwrap();
    m4.ensemble()
        .predict_block_into(RowBlockView::RowMajorF32(x_test), true, &mut p4, &pool4)
        .unwrap();
    for i in 0..p1.len() {
        assert_eq!(
            p1[i].to_bits(),
            p4[i].to_bits(),
            "NormalNLL Oblivious(6) VectorLeaf 1T != 4T at idx {i}: {} vs {}",
            p1[i],
            p4[i]
        );
    }

    // 4. Finite non-NaN convergence across adversarial target scales `1e-50..1e13`.
    let n_sc = 256usize;
    let x_sc = RowMajorView::try_new(&x_all[..n_sc * n_cols], n_sc, n_cols).unwrap();
    for &scale in &[1e-50_f64, 1e-9, 1.0, 1e8, 1e13] {
        let y_sc: Vec<f64> = y_homo[..n_sc].iter().map(|&v| v * scale).collect();
        let mut cfg_sc = cfg_ob_vl.clone();
        cfg_sc.n_estimators = 8;
        cfg_sc.growth.min_child_samples = 8;
        cfg_sc.growth.min_child_weight = 1e-30;
        let m_sc = GbdtBooster::new(cfg_sc)
            .unwrap()
            .fit_block_f64(RowBlockView::RowMajorF32(x_sc), &y_sc)
            .unwrap();
        let mut p_sc = vec![0.0_f64; 2 * n_sc];
        m_sc.ensemble()
            .predict_block_into(RowBlockView::RowMajorF32(x_sc), true, &mut p_sc, &pool4)
            .unwrap();
        assert!(
            p_sc.iter().all(|v| v.is_finite()),
            "non-finite prediction at scale={scale}"
        );
    }
}

#[test]
fn oblivious_depth_8_pool_cells_gt_64_and_branch2_bundle_det_parity() {
    let _guard = TEST_PHASE_LOCK.read().unwrap();
    let pool1 = ThreadPool::new(1).unwrap();
    let pool4 = ThreadPool::new(4).unwrap();

    // Regression test A: Oblivious(8) (`pool_cells = 128 > 64`) with `n_rows = 20_000`
    // (`>= DET_STRIPE_MIN_ROWS`) and `G_act = 1` -> at level 5 (`num_cells = 32`),
    // `next_scratch_slot` exceeds 64 (former OOB panic in `slot_info`/`slot_list`).
    let n_rows = 20_000usize;
    let mut x1 = vec![0.0_f32; n_rows];
    let mut y1 = vec![0.0_f64; n_rows];
    for r in 0..n_rows {
        let v = ((r * 97 + 13) % 1000) as f32 / 1000.0;
        x1[r] = v;
        y1[r] = (v as f64 - 0.5).powi(2) * 4.0 + (v as f64 * 12.0).sin();
    }
    let view1 = RowMajorView::try_new(&x1, n_rows, 1).unwrap();
    let cfg_d8_det_1t = BoostingConfig {
        objective: ObjectiveSpec::L2,
        n_estimators: 3,
        learning_rate: 0.1,
        growth: TreeGrowthConfig {
            policy: TreeGrowthPolicy::Oblivious { depth: 8 },
            min_child_samples: 4,
            min_child_weight: 1e-3,
            min_split_gain: 0.0,
        },
        determinism: DeterminismConfig {
            deterministic: true,
            ..DeterminismConfig::default()
        },
        parallelism: ParallelismConfig {
            num_threads: Some(1),
            mode: ParallelMode::Auto,
        },
        ..BoostingConfig::default()
    };
    let mut cfg_d8_det_4t = cfg_d8_det_1t.clone();
    cfg_d8_det_4t.parallelism.num_threads = Some(4);
    let mut cfg_d8_nondet_4t = cfg_d8_det_4t.clone();
    cfg_d8_nondet_4t.determinism.deterministic = false;

    let m_d8_1t = GbdtBooster::new(cfg_d8_det_1t)
        .unwrap()
        .fit_block_f64(RowBlockView::RowMajorF32(view1), &y1)
        .unwrap();
    let m_d8_4t = GbdtBooster::new(cfg_d8_det_4t)
        .unwrap()
        .fit_block_f64(RowBlockView::RowMajorF32(view1), &y1)
        .unwrap();
    let m_d8_nondet = GbdtBooster::new(cfg_d8_nondet_4t)
        .unwrap()
        .fit_block_f64(RowBlockView::RowMajorF32(view1), &y1)
        .unwrap();

    let mut p_d8_1t = vec![0.0_f64; n_rows];
    let mut p_d8_4t = vec![0.0_f64; n_rows];
    let mut p_d8_nondet = vec![0.0_f64; n_rows];
    m_d8_1t
        .ensemble()
        .predict_block_into(RowBlockView::RowMajorF32(view1), true, &mut p_d8_1t, &pool1)
        .unwrap();
    m_d8_4t
        .ensemble()
        .predict_block_into(RowBlockView::RowMajorF32(view1), true, &mut p_d8_4t, &pool4)
        .unwrap();
    m_d8_nondet
        .ensemble()
        .predict_block_into(
            RowBlockView::RowMajorF32(view1),
            true,
            &mut p_d8_nondet,
            &pool4,
        )
        .unwrap();
    for i in 0..n_rows {
        assert_eq!(
            p_d8_1t[i].to_bits(),
            p_d8_4t[i].to_bits(),
            "Oblivious(8) det 1T != 4T at row {i}"
        );
        assert!(p_d8_nondet[i].is_finite());
    }

    // Regression test B: EFB Bundle + Sparse + Dense features on `n_rows = 20_000` with
    // `Oblivious(6)` `VectorLeaf` (`K = 3`), verifying `0`-ULP `1T == 4T` determinism across
    // Branch 1, Branch 2 (Bundle parallelization at `level = d - 1`), Branch 3, LPT density
    // weights, and 2-pass sub-striped `partition_level_cells`.
    let n_cols = 8usize;
    let k = 3usize;
    let mut xb = vec![0.0_f32; n_rows * n_cols];
    let mut yb = vec![0.0_f64; n_rows * k];
    for r in 0..n_rows {
        let d0 = ((r * 31 + 7) % 200) as f32 / 200.0;
        let d1 = ((r * 53 + 11) % 200) as f32 / 200.0;
        xb[r * n_cols] = d0;
        xb[r * n_cols + 1] = d1;
        // Columns 2..=5: mutually exclusive sparse one-hot columns -> packed into EFB Bundle!
        let active_oh = r % 20;
        if active_oh < 4 {
            xb[r * n_cols + 2 + active_oh] = 1.0;
        }
        // Column 6: 5% NNZ standalone sparse column
        if r % 20 == 7 {
            xb[r * n_cols + 6] = ((r % 13) + 1) as f32;
        }
        // Column 7: dense
        xb[r * n_cols + 7] = ((r * 19) % 100) as f32 / 100.0;

        let oh_sig = if active_oh < 4 {
            (active_oh as f64 + 1.0) * 0.5
        } else {
            0.0
        };
        yb[r * k] = 2.0 * d0 as f64 - 1.5 * d1 as f64 + oh_sig;
        yb[r * k + 1] = -d0 as f64 + 2.2 * d1 as f64 - 0.7 * oh_sig;
        yb[r * k + 2] = (d0 * d1) as f64 + 0.3 * xb[r * n_cols + 6] as f64;
    }
    let view_b = RowMajorView::try_new(&xb, n_rows, n_cols).unwrap();
    let cfg_b_1t = BoostingConfig {
        objective: ObjectiveSpec::MultiRMSE { num_targets: k },
        multi_output_strategy: MultiOutputStrategy::VectorLeaf,
        n_estimators: 3,
        learning_rate: 0.15,
        growth: TreeGrowthConfig {
            policy: TreeGrowthPolicy::Oblivious { depth: 6 },
            min_child_samples: 10,
            min_child_weight: 1e-3,
            min_split_gain: 0.0,
        },
        binning: BinningConfig {
            enable_efb: true,
            ..BinningConfig::default()
        },
        determinism: DeterminismConfig {
            deterministic: true,
            ..DeterminismConfig::default()
        },
        parallelism: ParallelismConfig {
            num_threads: Some(1),
            mode: ParallelMode::Auto,
        },
        ..BoostingConfig::default()
    };
    let mut cfg_b_4t = cfg_b_1t.clone();
    cfg_b_4t.parallelism.num_threads = Some(4);
    let mut cfg_b_nondet = cfg_b_4t.clone();
    cfg_b_nondet.determinism.deterministic = false;

    let mb1 = GbdtBooster::new(cfg_b_1t)
        .unwrap()
        .fit_block_f64(RowBlockView::RowMajorF32(view_b), &yb)
        .unwrap();
    let mb4 = GbdtBooster::new(cfg_b_4t)
        .unwrap()
        .fit_block_f64(RowBlockView::RowMajorF32(view_b), &yb)
        .unwrap();
    let mb_nd = GbdtBooster::new(cfg_b_nondet)
        .unwrap()
        .fit_block_f64(RowBlockView::RowMajorF32(view_b), &yb)
        .unwrap();

    let mut pb1 = vec![0.0_f64; n_rows * k];
    let mut pb4 = vec![0.0_f64; n_rows * k];
    let mut pb_nd = vec![0.0_f64; n_rows * k];
    mb1.ensemble()
        .predict_block_into(RowBlockView::RowMajorF32(view_b), true, &mut pb1, &pool1)
        .unwrap();
    mb4.ensemble()
        .predict_block_into(RowBlockView::RowMajorF32(view_b), true, &mut pb4, &pool4)
        .unwrap();
    mb_nd
        .ensemble()
        .predict_block_into(RowBlockView::RowMajorF32(view_b), true, &mut pb_nd, &pool4)
        .unwrap();
    for i in 0..pb1.len() {
        assert_eq!(
            pb1[i].to_bits(),
            pb4[i].to_bits(),
            "Oblivious(6) Bundle VectorLeaf det 1T != 4T at idx {i}"
        );
        assert!(pb_nd[i].is_finite());
        assert!(
            (pb1[i] - pb_nd[i]).abs() <= 1e-6 * pb1[i].abs().max(1.0),
            "Oblivious(6) Bundle VectorLeaf nondet diverged at idx {i}: {} vs {}",
            pb1[i],
            pb_nd[i]
        );
    }
}

/// Generates a deterministic S2-like dataset with `n_dense` columns containing `18% NaN` plus
/// `n_sparse` mutually exclusive sparse columns grouped in 4-wide EFB blocks.
fn make_nan18_efb_dataset(
    n_rows: usize,
    n_eval: usize,
    n_dense: usize,
    n_sparse: usize,
    seed: u64,
) -> (Vec<f32>, Vec<f32>, Vec<f64>, Vec<f64>) {
    let n_cols = n_dense + n_sparse;
    let total = n_rows + n_eval;
    let mut rng = SplitMix64::new(seed);
    let mut x = vec![0.0_f32; total * n_cols];
    let mut sig = vec![0.0_f64; total];
    let n_groups = n_sparse / 4;
    for (r, sig_slot) in sig.iter_mut().enumerate() {
        let base = r * n_cols;
        let mut s = 0.0_f64;
        for c in 0..n_dense {
            if next_unit_f64(&mut rng) < 0.18 {
                x[base + c] = f32::NAN;
            } else {
                let v = (next_unit_f64(&mut rng) - 0.5) * 4.0;
                x[base + c] = v as f32;
                if c < 6 {
                    s += if (c & 1) == 0 { 1.1 * v } else { -0.9 * v };
                }
            }
        }
        for g in 0..n_groups {
            if next_unit_f64(&mut rng) < 0.30 {
                let sub = (rng.next_u64() as usize) & 3;
                let col = n_dense + g * 4 + sub;
                let v = (next_unit_f64(&mut rng) * 2.0 + 0.2) as f32;
                x[base + col] = v;
                if g < 2 {
                    s += 0.5 * f64::from(v) * ((sub as f64) - 1.5);
                }
            }
        }
        *sig_slot = s + (next_unit_f64(&mut rng) - 0.5) * 0.4;
    }
    let x_tr = x[..n_rows * n_cols].to_vec();
    let x_ev = x[n_rows * n_cols..].to_vec();
    let s_tr = sig[..n_rows].to_vec();
    let s_ev = sig[n_rows..].to_vec();
    (x_tr, x_ev, s_tr, s_ev)
}

fn make_multiclass_labels_from_signal(sig: &[f64], k: usize) -> Vec<f32> {
    sig.iter()
        .enumerate()
        .map(|(i, &s)| {
            if i < k {
                i as f32
            } else {
                let norm = ((s + 6.0) / 12.0).clamp(0.0, 0.999_999);
                ((norm * (k as f64)).floor() as usize).min(k - 1) as f32
            }
        })
        .collect()
}

#[test]
fn oblivious_separate_trees_zero_ulp_1t_2t_7t_16t_k3_k7_k20_nan18_efb() {
    let _guard = TEST_PHASE_LOCK.read().unwrap_or_else(|e| e.into_inner());
    let n_rows = 2_400usize;
    let n_eval = 256usize;
    let n_dense = 12usize;
    let n_sparse = 12usize;
    let n_cols = n_dense + n_sparse;
    let (x_tr, x_ev, sig_tr, sig_ev) =
        make_nan18_efb_dataset(n_rows, n_eval, n_dense, n_sparse, 0x5206_0001);
    let view_tr = RowMajorView::try_new(&x_tr, n_rows, n_cols).unwrap();
    let view_ev = RowMajorView::try_new(&x_ev, n_eval, n_cols).unwrap();
    let kinds = vec![FeatureKind::Numerical; n_cols];
    let binning = BinningConfig::default().with_efb(true);

    let pool1 = ThreadPool::new(1).unwrap();
    let pool2 = ThreadPool::new(2).unwrap();
    let pool7 = ThreadPool::new(7).unwrap();
    let pool16 = ThreadPool::new(16).unwrap();

    let (qds, mappers) = QuantizedDataset::from_block(
        RowBlockView::from(view_tr),
        &kinds,
        &binning,
        &DeterminismConfig::default(),
        &pool7,
    )
    .unwrap();
    assert!(
        qds.num_bundles() > 0,
        "expected EFB bundles on 18% NaN + sparse dataset"
    );

    // 1. 0-ULP 1T == 2T == 7T == 16T (`det=true`) across K in {3, 7, 20} `Oblivious(6) SeparateTrees`.
    for &k in &[3usize, 7usize, 20usize] {
        let y_tr = make_multiclass_labels_from_signal(&sig_tr, k);
        let y_ev = make_multiclass_labels_from_signal(&sig_ev, k);
        let make_cfg = |threads: usize| {
            BoostingConfig::multiclass(k as u32)
                .with_multi_output_strategy(MultiOutputStrategy::SeparateTrees)
                .with_oblivious(6)
                .with_n_estimators(4)
                .with_learning_rate(0.15)
                .with_min_child_samples(8)
                .with_efb(true)
                .with_deterministic(true)
                .with_threads(threads)
                .with_seed(0x5206_0100 ^ (k as u64))
        };

        let fit_and_pred = |threads: usize, pool: &ThreadPool| {
            let booster = GbdtBooster::new(make_cfg(threads)).unwrap();
            let opts = if k == 7 {
                FitOptions::new()
                    .with_eval_set(EvalSet::from_block(RowBlockView::from(view_ev), &y_ev))
            } else {
                FitOptions::new()
            };
            let model = booster
                .fit_quantized_with_pool(&qds, &mappers, &y_tr, opts, pool)
                .unwrap();
            let mut raw = vec![0.0_f64; n_eval * k];
            model
                .predict_raw_block_into(RowBlockView::from(view_ev), &mut raw, pool)
                .unwrap();
            let splits = model.feature_importance_split().to_vec();
            let gains = model.feature_importance_gain().to_vec();
            let history: Vec<f64> = model.eval_metrics().iter().map(|m| m.loss).collect();
            (raw, splits, gains, history)
        };

        let (raw1, sp1, gn1, h1) = fit_and_pred(1, &pool1);
        for (label, threads, pool) in [("2T", 2, &pool2), ("7T", 7, &pool7), ("16T", 16, &pool16)] {
            let (raw_n, sp_n, gn_n, h_n) = fit_and_pred(threads, pool);
            assert_slice_bits_eq(
                &format!("K={k} Oblivious Sep raw 1T=={label}"),
                &raw1,
                &raw_n,
            );
            assert_eq!(sp1, sp_n, "K={k} Oblivious Sep split counts 1T!={label}");
            assert_slice_bits_eq(
                &format!("K={k} Oblivious Sep gains 1T=={label}"),
                &gn1,
                &gn_n,
            );
            assert_slice_bits_eq(
                &format!("K={k} Oblivious Sep eval_history 1T=={label}"),
                &h1,
                &h_n,
            );
        }
    }

    // 2. Branch-1 `det_stripe_eligible` (`n_rows = 18_000 >= DET_STRIPE_MIN_ROWS`) exercising
    // `accum_scalar_exec_group_raw_f32` and `accum_scalar_exec_group_raw_f64` at `level == 0`
    // AND gated 2-pass sub-striped vs 1-pass `partition_level_cells` across `1T == 2T == 7T == 16T`.
    let n_large = 18_000usize;
    let (xl_tr, xl_ev, sl_tr, _) = make_nan18_efb_dataset(n_large, 128, 8, 8, 0x5206_0200);
    let view_l_tr = RowMajorView::try_new(&xl_tr, n_large, 16).unwrap();
    let view_l_ev = RowMajorView::try_new(&xl_ev, 128, 16).unwrap();
    let kinds_l = vec![FeatureKind::Numerical; 16];
    let (qds_l, mappers_l) = QuantizedDataset::from_block(
        RowBlockView::from(view_l_tr),
        &kinds_l,
        &binning,
        &DeterminismConfig::default(),
        &pool7,
    )
    .unwrap();
    assert!(qds_l.num_bundles() > 0);
    let yl_tr = make_multiclass_labels_from_signal(&sl_tr, 3);
    for &prec in &[GradHessPrecision::F32, GradHessPrecision::F64] {
        let make_l_cfg = |threads: usize| {
            let mut cfg = BoostingConfig::multiclass(3)
                .with_multi_output_strategy(MultiOutputStrategy::SeparateTrees)
                .with_oblivious(5)
                .with_n_estimators(2)
                .with_learning_rate(0.15)
                .with_min_child_samples(10)
                .with_efb(true)
                .with_deterministic(true)
                .with_threads(threads)
                .with_seed(0x5206_0300);
            cfg.grad_hess_precision = prec;
            cfg
        };
        let m1 = GbdtBooster::new(make_l_cfg(1))
            .unwrap()
            .fit_quantized_with_pool(&qds_l, &mappers_l, &yl_tr, FitOptions::new(), &pool1)
            .unwrap();
        let mut p1 = vec![0.0_f64; 128 * 3];
        m1.predict_raw_block_into(RowBlockView::from(view_l_ev), &mut p1, &pool1)
            .unwrap();
        for (label, threads, pool) in [("2T", 2, &pool2), ("7T", 7, &pool7), ("16T", 16, &pool16)] {
            let mn = GbdtBooster::new(make_l_cfg(threads))
                .unwrap()
                .fit_quantized_with_pool(&qds_l, &mappers_l, &yl_tr, FitOptions::new(), pool)
                .unwrap();
            let mut pn = vec![0.0_f64; 128 * 3];
            mn.predict_raw_block_into(RowBlockView::from(view_l_ev), &mut pn, pool)
                .unwrap();
            assert_slice_bits_eq(
                &format!("Branch1 {prec:?} K=3 Oblivious Sep 1T=={label}"),
                &p1,
                &pn,
            );
        }
    }
}

#[test]
fn oblivious_separate_trees_parallel_class_batcher_zero_alloc_hot_loop() {
    let _write_guard = TEST_PHASE_LOCK.write().unwrap_or_else(|e| e.into_inner());
    let n_rows = 2_048usize;
    let n_dense = 8usize;
    let n_sparse = 8usize;
    let n_cols = n_dense + n_sparse;
    let k = 7usize;
    let (x_tr, _, sig_tr, _) = make_nan18_efb_dataset(n_rows, 0, n_dense, n_sparse, 0x5206_0400);
    let view_tr = RowMajorView::try_new(&x_tr, n_rows, n_cols).unwrap();
    let kinds = vec![FeatureKind::Numerical; n_cols];
    let binning = BinningConfig::default().with_efb(true);
    let pool1 = ThreadPool::new(1).unwrap();
    let pool16 = ThreadPool::new(16).unwrap();
    // Synchronize newly spawned worker threads past runtime TLS startup before zero-alloc checks.
    pool16.broadcast(|_, _| {});
    let (qds, mappers) = QuantizedDataset::from_block(
        RowBlockView::from(view_tr),
        &kinds,
        &binning,
        &DeterminismConfig::default(),
        &pool16,
    )
    .unwrap();
    assert!(qds.num_bundles() > 0);
    let y_tr = make_multiclass_labels_from_signal(&sig_tr, k);
    let targets = TrainingTargets::new(&y_tr);

    let cfg_16t = BoostingConfig::multiclass(k as u32)
        .with_multi_output_strategy(MultiOutputStrategy::SeparateTrees)
        .with_oblivious(6)
        .with_n_estimators(4)
        .with_learning_rate(0.1)
        .with_min_child_samples(8)
        .with_efb(true)
        .with_deterministic(true)
        .with_threads(16)
        .with_seed(0x5206_0500);
    let mut cfg_1t = cfg_16t.clone();
    cfg_1t.parallelism.num_threads = Some(1);

    let mut ws1 = GbdtWorkspace::try_new(&cfg_1t, &qds, &mappers, &pool1).unwrap();
    let mut ws16 = GbdtWorkspace::try_new(&cfg_16t, &qds, &mappers, &pool16).unwrap();
    ws1.init_scores_vec_from_targets(&targets, None, &pool1)
        .unwrap();
    ws16.init_scores_vec_from_targets(&targets, None, &pool16)
        .unwrap();
    let mut buf1 = ws1.allocate_oblivious_tree_buffer();
    let mut buf16 = ws16.allocate_oblivious_tree_buffer();

    // Warm up round 0 so TLS active-pool state is initialized prior to zero-alloc measurement.
    for c in 0..k {
        ws1.build_next_oblivious_tree_into_buffer(
            0, c, &qds, &mappers, &targets, &pool1, &mut buf1,
        )
        .unwrap();
        ws16.build_next_oblivious_tree_into_buffer(
            0, c, &qds, &mappers, &targets, &pool16, &mut buf16,
        )
        .unwrap();
    }
    assert_slice_bits_eq(
        "Oblivious Sep K=7 round 0 scores 1T==16T",
        ws1.scores(),
        ws16.scores(),
    );

    ALLOC_CALLS.store(0, Ordering::SeqCst);
    REALLOC_CALLS.store(0, Ordering::SeqCst);
    TRACKING.store(true, Ordering::SeqCst);
    for iter in 1..4 {
        for c in 0..k {
            ws16.build_next_oblivious_tree_into_buffer(
                iter, c, &qds, &mappers, &targets, &pool16, &mut buf16,
            )
            .unwrap();
        }
    }
    TRACKING.store(false, Ordering::SeqCst);
    let allocs = ALLOC_CALLS.load(Ordering::SeqCst);
    let reallocs = REALLOC_CALLS.load(Ordering::SeqCst);
    assert_eq!(
        allocs + reallocs,
        0,
        "Oblivious SeparateTrees ParallelClassBatcher hot loop performed heap allocations \
         (alloc={allocs}, realloc={reallocs})"
    );

    for iter in 1..4 {
        for c in 0..k {
            ws1.build_next_oblivious_tree_into_buffer(
                iter, c, &qds, &mappers, &targets, &pool1, &mut buf1,
            )
            .unwrap();
        }
    }
    assert_slice_bits_eq(
        "Oblivious Sep K=7 round 1..4 scores 1T==16T",
        ws1.scores(),
        ws16.scores(),
    );
}

// ============================================================================
// WP-6B-1: Oblivious VectorLeaf + NaN Fused SIMD Split-Scan & 2^40 Cancellation Fix
// ============================================================================

#[test]
fn wp6b1_oblivious_vector_nan18_oracle_cancellation_and_determinism() {
    let _guard = TEST_PHASE_LOCK.read().unwrap_or_else(|e| e.into_inner());
    let pool1 = ThreadPool::new(1).unwrap();
    let pool4 = ThreadPool::new(4).unwrap();
    let pool14 = ThreadPool::new(14).unwrap();
    let det = det_cfg(0x6B01_A001);

    // Dataset featuring:
    // - cols 0..3: continuous numerical columns with ~18% NaN
    // - col 4: single-finite-value + NaN column (`k_fin == 1, nb == 2`)
    // - col 5: all-NaN column (`is_trivial`, 0 finite bins)
    // - col 6: continuous numerical column with 18% NaN carrying a `+2^40`-weighted missing row
    let n_rows = 240usize;
    let n_cols = 7usize;
    let mut rng = SplitMix64::new(0x6B01_A002);
    let mut x = vec![0.0_f32; n_rows * n_cols];
    for r in 0..n_rows {
        let row = &mut x[r * n_cols..(r + 1) * n_cols];
        for cell in row.iter_mut().take(4) {
            *cell = if next_unit_f64(&mut rng) < 0.18 {
                f32::NAN
            } else {
                ((next_unit_f64(&mut rng) - 0.5) * 6.0) as f32
            };
        }
        // Single-finite-value + NaN (`k_fin == 1, nb == 2`)
        row[4] = if r % 4 == 0 { f32::NAN } else { 1.0_f32 };
        // All-NaN column
        row[5] = f32::NAN;
        // Numerical column with explicit missing row at r == 0 (for 2^40 outlier test) + 18% NaN
        row[6] = if r == 0 || next_unit_f64(&mut rng) < 0.18 {
            f32::NAN
        } else {
            ((next_unit_f64(&mut rng) - 0.5) * 8.0) as f32
        };
    }

    let kinds = vec![FeatureKind::Numerical; n_cols];
    let binning = BinningConfig {
        max_bin: 32,
        min_data_in_bin: 2,
        enable_efb: false,
        ..BinningConfig::default()
    };
    let view = RowMajorView::try_new(&x, n_rows, n_cols).unwrap();
    let (ds, mappers) =
        QuantizedDataset::from_row_major_f32(view, &kinds, &binning, &det, &pool4).unwrap();
    assert_eq!(
        ds.column_meta(4).unwrap().num_non_missing_bins(),
        1,
        "col 4 must be single-finite-bin + NaN (k_fin == 1)"
    );
    assert!(ds.column_meta(4).unwrap().has_missing);

    // 1. End-to-end Oblivious(6) vs standalone `brute_force_oblivious_tree_oracle` across
    //    K in {1, 2, 3, 4, 7, 20} (unconstrained fast path with 18% NaN, k_fin==1, all-NaN)
    //    AND 0-ULP `1T == 4T == 14T` (`deterministic = true`).
    for &k in &[1usize, 2, 3, 4, 7, 20] {
        let mut y = vec![0.0_f64; n_rows * k];
        for r in 0..n_rows {
            let x0 = if x[r * n_cols].is_nan() {
                1.5
            } else {
                f64::from(x[r * n_cols])
            };
            let x1 = if x[r * n_cols + 1].is_nan() {
                -2.0
            } else {
                f64::from(x[r * n_cols + 1])
            };
            let x4_miss = if x[r * n_cols + 4].is_nan() {
                2.5
            } else {
                -0.5
            };
            for ch in 0..k {
                let phase = ((ch + 1) as f64) * 0.37;
                y[r * k + ch] = (phase.cos() * x0 + phase.sin() * x1)
                    + (if ch % 2 == 0 { x4_miss } else { -0.5 * x4_miss });
            }
        }
        let objective = if k == 1 {
            ObjectiveSpec::L2
        } else {
            ObjectiveSpec::MultiRMSE { num_targets: k }
        };
        let make_cfg = |threads: usize, depth: usize| BoostingConfig {
            objective: objective.clone(),
            multi_output_strategy: MultiOutputStrategy::VectorLeaf,
            n_estimators: 2,
            learning_rate: 0.2,
            growth: TreeGrowthConfig {
                policy: TreeGrowthPolicy::Oblivious { depth },
                min_child_samples: 3,
                min_child_weight: 0.1,
                min_split_gain: 0.0,
            },
            regularization: RegularizationConfig {
                reg_lambda: 1.0,
                ..RegularizationConfig::default()
            },
            grad_hess_precision: GradHessPrecision::F64,
            determinism: det,
            parallelism: ParallelismConfig {
                num_threads: Some(threads),
                mode: ParallelMode::Auto,
            },
            ..BoostingConfig::default()
        };

        let tt = TrainingTargets::new_f64(&y);
        let cfg_4t = make_cfg(4, 6);
        let mut ws4 = GbdtWorkspace::try_new(&cfg_4t, &ds, &mappers, &pool4).unwrap();
        let base = ws4.init_scores_vec_from_targets(&tt, None, &pool4).unwrap();
        ws4.prepare_iteration_gradients(0, &tt, &pool4).unwrap();
        let mut grads_cm = vec![GradHessF64::default(); n_rows * k];
        for ch in 0..k {
            for r in 0..n_rows {
                grads_cm[ch * n_rows + r] = GradHessF64 {
                    grad: base[ch] - y[r * k + ch],
                    hess: 1.0,
                };
            }
        }
        let oracle = brute_force_oblivious_tree_oracle(
            &ds,
            &grads_cm,
            k,
            6,
            &cfg_4t.growth,
            &cfg_4t.regularization,
            cfg_4t.learning_rate,
            &[],
            None,
        );
        let mut buf4 = CompiledObliviousTreeBuffer::with_capacities(6, k as u32, 0);
        let tree4 = ws4
            .build_next_oblivious_tree(0, 0, &ds, &mappers, &tt, &pool4, &mut buf4)
            .unwrap();
        verify_oblivious_tree_against_oracle(
            &format!("WP-6B-1 unconstrained 18%-NaN K={k}"),
            &tree4,
            &oracle,
            &mappers,
            1e-11,
            0.0,
        );

        // Strict `0`-ULP `1T == 4T == 14T` determinism across 2 boosting rounds.
        let cfg_1t = make_cfg(1, 6);
        let cfg_14t = make_cfg(14, 6);
        let mut ws1 = GbdtWorkspace::try_new(&cfg_1t, &ds, &mappers, &pool1).unwrap();
        let mut ws14 = GbdtWorkspace::try_new(&cfg_14t, &ds, &mappers, &pool14).unwrap();
        ws1.init_scores_vec_from_targets(&tt, None, &pool1).unwrap();
        ws14.init_scores_vec_from_targets(&tt, None, &pool14)
            .unwrap();
        let mut buf1 = ws1.allocate_oblivious_tree_buffer();
        let mut buf14 = ws14.allocate_oblivious_tree_buffer();
        ws1.build_next_oblivious_tree_into_buffer(0, 0, &ds, &mappers, &tt, &pool1, &mut buf1)
            .unwrap();
        ws14.build_next_oblivious_tree_into_buffer(0, 0, &ds, &mappers, &tt, &pool14, &mut buf14)
            .unwrap();
        ws1.build_next_oblivious_tree_into_buffer(1, 0, &ds, &mappers, &tt, &pool1, &mut buf1)
            .unwrap();
        ws4.build_next_oblivious_tree_into_buffer(1, 0, &ds, &mappers, &tt, &pool4, &mut buf4)
            .unwrap();
        ws14.build_next_oblivious_tree_into_buffer(1, 0, &ds, &mappers, &tt, &pool14, &mut buf14)
            .unwrap();
        assert_slice_bits_eq(
            &format!("WP-6B-1 K={k} Oblivious(6) NaN18 1T==4T"),
            ws1.scores(),
            ws4.scores(),
        );
        assert_slice_bits_eq(
            &format!("WP-6B-1 K={k} Oblivious(6) NaN18 1T==14T"),
            ws1.scores(),
            ws14.scores(),
        );
    }

    // 2. Single-finite-bin + NaN boundary cut (`k_fin == 1, nb == 2`) isolated dataset:
    //    only col 4 has signal, verifying `{all finite} vs {NaN}` (`t = 0, default_left = false`)
    //    wins cleanly and matches `brute_force_oblivious_tree_oracle`.
    {
        let k = 7usize;
        let x_single: Vec<f32> = (0..n_rows)
            .map(|r| if r % 3 == 0 { f32::NAN } else { 2.0_f32 })
            .collect();
        let v_single = RowMajorView::try_new(&x_single, n_rows, 1).unwrap();
        let (ds_s, map_s) = QuantizedDataset::from_row_major_f32(
            v_single,
            &[FeatureKind::Numerical],
            &binning,
            &det,
            &pool4,
        )
        .unwrap();
        assert_eq!(ds_s.column_meta(0).unwrap().num_non_missing_bins(), 1);
        assert!(ds_s.column_meta(0).unwrap().has_missing);

        let mut y_s = vec![0.0_f64; n_rows * k];
        for r in 0..n_rows {
            let val = if r % 3 == 0 { 5.0 } else { -2.5 };
            for ch in 0..k {
                y_s[r * k + ch] = val * ((ch + 1) as f64);
            }
        }
        let cfg_s = BoostingConfig {
            objective: ObjectiveSpec::MultiRMSE { num_targets: k },
            multi_output_strategy: MultiOutputStrategy::VectorLeaf,
            n_estimators: 1,
            learning_rate: 0.25,
            growth: TreeGrowthConfig {
                policy: TreeGrowthPolicy::Oblivious { depth: 2 },
                min_child_samples: 3,
                min_child_weight: 0.1,
                min_split_gain: 0.0,
            },
            regularization: RegularizationConfig {
                reg_lambda: 1.0,
                ..RegularizationConfig::default()
            },
            grad_hess_precision: GradHessPrecision::F64,
            determinism: det,
            parallelism: ParallelismConfig {
                num_threads: Some(4),
                mode: ParallelMode::Auto,
            },
            ..BoostingConfig::default()
        };
        let tt_s = TrainingTargets::new_f64(&y_s);
        let mut ws_s = GbdtWorkspace::try_new(&cfg_s, &ds_s, &map_s, &pool4).unwrap();
        let base_s = ws_s
            .init_scores_vec_from_targets(&tt_s, None, &pool4)
            .unwrap();
        ws_s.prepare_iteration_gradients(0, &tt_s, &pool4).unwrap();
        let mut grads_s = vec![GradHessF64::default(); n_rows * k];
        for ch in 0..k {
            for r in 0..n_rows {
                grads_s[ch * n_rows + r] = GradHessF64 {
                    grad: base_s[ch] - y_s[r * k + ch],
                    hess: 1.0,
                };
            }
        }
        let oracle_s = brute_force_oblivious_tree_oracle(
            &ds_s,
            &grads_s,
            k,
            2,
            &cfg_s.growth,
            &cfg_s.regularization,
            cfg_s.learning_rate,
            &[],
            None,
        );
        let mut buf_s = CompiledObliviousTreeBuffer::with_capacities(2, k as u32, 0);
        let tree_s = ws_s
            .build_next_oblivious_tree(0, 0, &ds_s, &map_s, &tt_s, &pool4, &mut buf_s)
            .unwrap();
        assert_eq!(tree_s.depth(), 1);
        assert!(!tree_s.splits()[0].default_left());
        verify_oblivious_tree_against_oracle(
            "WP-6B-1 k_fin==1 boundary K=7",
            &tree_s,
            &oracle_s,
            &map_s,
            1e-11,
            0.0,
        );
    }

    // 3. `+2^40` missing-row weight outlier: verifies BOTH the new unconstrained L0 fast path AND
    //    the constrained fallback (`L1`, `path_smooth`, `max_delta_step`, `monotone_constraints`)
    //    match `brute_force_oblivious_tree_oracle` with zero `+mb - mb` finite prefix erasure!
    {
        let k = 7usize;
        let big_w = (1u64 << 40) as f64;
        let mut w_out = vec![1.0_f64; n_rows];
        w_out[0] = big_w; // row 0 is NaN on col 6!
        let mut y_out = vec![0.0_f64; n_rows * k];
        for r in 0..n_rows {
            let v6 = if x[r * n_cols + 6].is_nan() {
                0.75
            } else {
                f64::from(x[r * n_cols + 6])
            };
            for ch in 0..k {
                // Strong clean finite signal on col 6 (`v6 > 0`) plus a huge outlier on missing row 0.
                y_out[r * k + ch] = if r == 0 {
                    2.0 + (ch as f64) * 0.1
                } else {
                    (if v6 > 0.0 { 1.5 } else { -1.5 }) * ((ch as f64) * 0.25 + 1.0)
                };
            }
        }
        let tt_out = TrainingTargets::new_f64(&y_out).with_weights_f64(&w_out);

        let configs: [(&str, RegularizationConfig, Vec<i8>); 2] = [
            (
                "WP-6B-1 2^40-missing unconstrained K=7",
                RegularizationConfig {
                    reg_lambda: 1.0,
                    ..RegularizationConfig::default()
                },
                Vec::new(),
            ),
            (
                "WP-6B-1 2^40-missing constrained L1+smooth+mds+mono K=7",
                RegularizationConfig {
                    reg_alpha: 0.25,
                    reg_lambda: 1.5,
                    path_smooth: 2.0,
                    max_delta_step: Some(3.0),
                    ..RegularizationConfig::default()
                },
                vec![0, 0, 0, 0, 0, 0, 1],
            ),
        ];

        for (label, reg_c, mono_c) in configs {
            let mut cfg_c = BoostingConfig {
                objective: ObjectiveSpec::MultiRMSE { num_targets: k },
                multi_output_strategy: MultiOutputStrategy::VectorLeaf,
                n_estimators: 1,
                learning_rate: 0.2,
                growth: TreeGrowthConfig {
                    policy: TreeGrowthPolicy::Oblivious { depth: 4 },
                    min_child_samples: 3,
                    min_child_weight: 0.1,
                    min_split_gain: 0.0,
                },
                regularization: reg_c,
                grad_hess_precision: GradHessPrecision::F64,
                determinism: det,
                parallelism: ParallelismConfig {
                    num_threads: Some(4),
                    mode: ParallelMode::Auto,
                },
                ..BoostingConfig::default()
            };
            if !mono_c.is_empty() {
                cfg_c.monotone_constraints = Some(mono_c.clone());
            }
            let mut ws_c = GbdtWorkspace::try_new(&cfg_c, &ds, &mappers, &pool4).unwrap();
            let base_c = ws_c
                .init_scores_vec_from_targets(&tt_out, None, &pool4)
                .unwrap();
            ws_c.prepare_iteration_gradients(0, &tt_out, &pool4)
                .unwrap();
            let mut grads_c = vec![GradHessF64::default(); n_rows * k];
            for ch in 0..k {
                for r in 0..n_rows {
                    grads_c[ch * n_rows + r] = GradHessF64 {
                        grad: w_out[r] * (base_c[ch] - y_out[r * k + ch]),
                        hess: w_out[r],
                    };
                }
            }
            let oracle_c = brute_force_oblivious_tree_oracle(
                &ds,
                &grads_c,
                k,
                4,
                &cfg_c.growth,
                &cfg_c.regularization,
                cfg_c.learning_rate,
                &mono_c,
                None,
            );
            let mut buf_c = CompiledObliviousTreeBuffer::with_capacities(4, k as u32, 0);
            let tree_c = ws_c
                .build_next_oblivious_tree(0, 0, &ds, &mappers, &tt_out, &pool4, &mut buf_c)
                .unwrap();
            verify_oblivious_tree_against_oracle(label, &tree_c, &oracle_c, &mappers, 1e-9, 1e-6);
        }
    }
}

#[test]
fn wp6b1_oblivious_vector_nan18_zero_alloc_hot_loop() {
    let _write_guard = TEST_PHASE_LOCK.write().unwrap_or_else(|e| e.into_inner());
    let n_rows = 1_024usize;
    let n_dense = 8usize;
    let n_sparse = 4usize;
    let n_cols = n_dense + n_sparse;
    let (x_tr, _, sig_tr, _) = make_nan18_efb_dataset(n_rows, 0, n_dense, n_sparse, 0x6B01_B001);
    let view_tr = RowMajorView::try_new(&x_tr, n_rows, n_cols).unwrap();
    let kinds = vec![FeatureKind::Numerical; n_cols];
    let binning = BinningConfig::default().with_efb(true);
    let pool4 = ThreadPool::new(4).unwrap();
    // Synchronize newly spawned worker threads past runtime TLS startup before zero-alloc checks.
    pool4.broadcast(|_, _| {});
    let (qds, mappers) = QuantizedDataset::from_block(
        RowBlockView::from(view_tr),
        &kinds,
        &binning,
        &DeterminismConfig::default(),
        &pool4,
    )
    .unwrap();

    for &k in &[7usize, 20usize] {
        let y_tr = make_multiclass_labels_from_signal(&sig_tr, k);
        let targets = TrainingTargets::new(&y_tr);
        let cfg = BoostingConfig::multiclass(k as u32)
            .with_multi_output_strategy(MultiOutputStrategy::VectorLeaf)
            .with_oblivious(6)
            .with_n_estimators(4)
            .with_learning_rate(0.1)
            .with_min_child_samples(8)
            .with_efb(true)
            .with_deterministic(true)
            .with_threads(4)
            .with_seed(0x6B01_B100 ^ (k as u64));

        let mut ws = GbdtWorkspace::try_new(&cfg, &qds, &mappers, &pool4).unwrap();
        ws.init_scores_vec_from_targets(&targets, None, &pool4)
            .unwrap();
        let mut buf = ws.allocate_oblivious_tree_buffer();

        // Warm up round 0 before enabling strict zero-allocation tracking.
        ws.build_next_oblivious_tree_into_buffer(0, 0, &qds, &mappers, &targets, &pool4, &mut buf)
            .unwrap();

        ALLOC_CALLS.store(0, Ordering::SeqCst);
        REALLOC_CALLS.store(0, Ordering::SeqCst);
        TRACKING.store(true, Ordering::SeqCst);
        for iter in 1..4 {
            ws.build_next_oblivious_tree_into_buffer(
                iter, 0, &qds, &mappers, &targets, &pool4, &mut buf,
            )
            .unwrap();
        }
        TRACKING.store(false, Ordering::SeqCst);
        let allocs = ALLOC_CALLS.load(Ordering::SeqCst);
        let reallocs = REALLOC_CALLS.load(Ordering::SeqCst);
        assert_eq!(
            allocs + reallocs,
            0,
            "WP-6B-1 Oblivious(6) VectorLeaf NaN18 K={k} hot loop allocated (alloc={allocs}, realloc={reallocs})"
        );
    }
}
