//! Independent analytical, central finite-difference, adversarial boundary, `1T == NT`
//! determinism, and zero-allocation (`CountingAllocator == 0`) oracle tests for `LambdaRank`
//! (exact `1x` diagonal Hessian + Burges inverse score-gap weighting + cancellation-free
//! per-query `log2(1 + S) / S` normalization).

use core::alloc::{GlobalAlloc, Layout};
use core::sync::atomic::{AtomicBool, AtomicUsize, Ordering};
use std::alloc::System;

use arborsum_core::kernels::{
    GLM_HESS_FLOOR, LAMBDARANK_SIGMA, LambdaRankScratch, compute_lambdarank_gradients_slice,
    compute_lambdarank_gradients_with_scratch_slice,
};
use arborsum_core::parallel::ThreadPool;
use arborsum_core::rng::Xoshiro256PlusPlus;
use arborsum_core::types::{FloatSlice, GradHess, GradHessF64};

struct CountingAllocator;

static TRACKING: AtomicBool = AtomicBool::new(false);
static ALLOC_CALLS: AtomicUsize = AtomicUsize::new(0);
static REALLOC_CALLS: AtomicUsize = AtomicUsize::new(0);
/// Serializes tests in this binary so concurrent tests cannot trigger `CountingAllocator`
/// while the zero-allocation gate has `TRACKING` enabled.
static SERIAL_TEST_GUARD: std::sync::Mutex<()> = std::sync::Mutex::new(());

// SAFETY: Delegates directly to `std::alloc::System` with identical arguments after updating
// lock-free atomic counters.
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

// ============================================================================
// Independent From-Scratch Mathematical Oracle (Zero Shared Kernel Helpers)
// ============================================================================

fn oracle_gain(rel: u32) -> f64 {
    ((1u64 << rel) - 1) as f64
}

fn oracle_discount(rank: usize) -> f64 {
    1.0 / ((rank + 2) as f64).log2()
}

fn oracle_idcg(rels: &[u32], ndcg_cut: usize) -> f64 {
    let mut sorted = rels.to_vec();
    sorted.sort_unstable_by(|a, b| b.cmp(a));
    let mut idcg = 0.0_f64;
    for (r, &rel) in sorted.iter().take(ndcg_cut).enumerate() {
        idcg += oracle_gain(rel) * oracle_discount(r);
    }
    idcg
}

fn oracle_sigmoid_pair(x: f64) -> (f64, f64) {
    if x >= 0.0 {
        let e = (-x).exp();
        (1.0 / (1.0 + e), e / (1.0 + e))
    } else {
        let e = x.exp();
        (e / (1.0 + e), 1.0 / (1.0 + e))
    }
}

fn oracle_softplus_neg(x: f64) -> f64 {
    // ln(1 + exp(-x))
    if x >= 0.0 {
        (-x).exp().ln_1p()
    } else {
        -x + x.exp().ln_1p()
    }
}

/// Frozen stop-gradient Burges pair weights `(h, l, W_hl)` for a single query at base `scores`.
fn oracle_frozen_pairs(
    base_scores: &[f64],
    rels: &[u32],
    w_q: f64,
    ndcg_cut: usize,
) -> Vec<(usize, usize, f64)> {
    let m = base_scores.len();
    if m <= 1 || w_q == 0.0 {
        return Vec::new();
    }
    let min_rel = rels.iter().copied().min().unwrap_or(0);
    let max_rel = rels.iter().copied().max().unwrap_or(0);
    let idcg = oracle_idcg(rels, ndcg_cut);
    if min_rel == max_rel || idcg <= 0.0 {
        return Vec::new();
    }

    let mut order: Vec<usize> = (0..m).collect();
    order.sort_by(|&a, &b| {
        base_scores[b]
            .total_cmp(&base_scores[a])
            .then_with(|| a.cmp(&b))
    });
    let has_spread = base_scores[order[0]] > base_scores[order[m - 1]];

    let mut raw_pairs = Vec::new();
    let mut sum_lambdas = 0.0_f64;
    for ra in 0..m.min(ndcg_cut) {
        let a = order[ra];
        let ya = rels[a];
        for (rb, &b) in order.iter().enumerate().take(m).skip(ra + 1) {
            let yb = rels[b];
            if ya == yb {
                continue;
            }
            let (h, l, yh, yl) = if ya > yb {
                (a, b, ya, yb)
            } else {
                (b, a, yb, ya)
            };
            let delta_ndcg = (oracle_gain(yh) - oracle_gain(yl))
                * (oracle_discount(ra) - oracle_discount(rb)).abs()
                / idcg;
            let raw_ds = base_scores[h] - base_scores[l];
            let delta_eff = if has_spread {
                delta_ndcg / (0.01 + raw_ds.abs())
            } else {
                delta_ndcg
            };
            let (_, q0) = oracle_sigmoid_pair(LAMBDARANK_SIGMA * raw_ds);
            sum_lambdas += 2.0 * (LAMBDARANK_SIGMA * q0 * delta_eff);
            raw_pairs.push((h, l, delta_eff));
        }
    }

    let gamma_q = if sum_lambdas > 0.0 {
        (sum_lambdas.ln_1p() / sum_lambdas) / core::f64::consts::LN_2
    } else {
        1.0 / core::f64::consts::LN_2
    };

    raw_pairs
        .into_iter()
        .map(|(h, l, delta_eff)| (h, l, w_q * gamma_q * delta_eff))
        .collect()
}

/// Independent brute-force analytical LambdaRank oracle returning exact `(grad, hess)` per doc.
fn oracle_lambdarank_query(
    scores: &[f64],
    rels: &[u32],
    w_q: f64,
    ndcg_cut: usize,
) -> Vec<(f64, f64)> {
    let m = scores.len();
    let pairs = oracle_frozen_pairs(scores, rels, w_q, ndcg_cut);
    let mut g = vec![0.0_f64; m];
    let mut h_out = vec![0.0_f64; m];
    for (h, l, w_hl) in pairs {
        let (p, q) = oracle_sigmoid_pair(LAMBDARANK_SIGMA * (scores[h] - scores[l]));
        let lam = -LAMBDARANK_SIGMA * q * w_hl;
        let curv = LAMBDARANK_SIGMA * LAMBDARANK_SIGMA * (p * q).max(GLM_HESS_FLOOR) * w_hl;
        g[h] += lam;
        g[l] -= lam;
        h_out[h] += curv;
        h_out[l] += curv;
    }
    g.into_iter().zip(h_out).collect()
}

/// Local tangent surrogate potential `Phi_{s^(0)}(s) = sum W_hl(s^(0)) * ln(1 + exp(-sigma*(s_h - s_l)))`.
fn eval_frozen_potential(s: &[f64], frozen_pairs: &[(usize, usize, f64)]) -> f64 {
    frozen_pairs
        .iter()
        .map(|&(h, l, w_hl)| w_hl * oracle_softplus_neg(LAMBDARANK_SIGMA * (s[h] - s[l])))
        .sum()
}

// ============================================================================
// Gate 1: Local Tangent Surrogate Potential Central FD (`f32 <= 1e-6`, `f64 <= 1e-10`)
// ============================================================================

#[test]
fn lambdarank_local_tangent_surrogate_central_fd_f32_and_f64() {
    let _guard = SERIAL_TEST_GUARD.lock().unwrap_or_else(|e| e.into_inner());
    let pool = ThreadPool::new(1).unwrap();

    struct FdScenario {
        name: &'static str,
        scores: Vec<f64>,
        rels: Vec<u32>,
        groups: Vec<u32>,
        weights: Vec<f64>,
    }

    // Three scenarios:
    //  (a) Distinct per-query scores (has_score_spread == true)
    //  (b) Tied all-zero scores (has_score_spread == false, round 0)
    //  (c) Partially tied scores with non-zero spread (has_score_spread == true)
    let scenarios = [
        FdScenario {
            name: "distinct_scores",
            scores: vec![
                0.35, -0.80, 1.45, 0.05, -1.25, 0.70, 1.15, -0.45, 0.25, 0.90,
            ],
            rels: vec![3, 0, 2, 1, 0, 4, 1, 0, 2, 3],
            groups: vec![6, 4],
            weights: vec![1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 2.5, 2.5, 2.5, 2.5],
        },
        FdScenario {
            name: "tied_zero_scores",
            scores: vec![0.0; 9],
            rels: vec![2, 0, 3, 1, 0, 1, 4, 0, 2],
            groups: vec![5, 4],
            weights: vec![1.75, 1.75, 1.75, 1.75, 1.75, 0.4, 0.4, 0.4, 0.4],
        },
        FdScenario {
            name: "partial_ties_with_spread",
            scores: vec![0.5, 0.5, -0.5, 0.5, -0.5, 1.2, 1.2, -0.3],
            rels: vec![3, 1, 2, 0, 4, 0, 2, 1],
            groups: vec![5, 3],
            weights: vec![3.0, 3.0, 3.0, 3.0, 3.0, 0.75, 0.75, 0.75],
        },
    ];

    for scenario in &scenarios {
        let name = scenario.name;
        let scores = &scenario.scores;
        let rels = &scenario.rels;
        let groups = &scenario.groups;
        let weights_f64 = &scenario.weights;
        let targets_f64: Vec<f64> = rels.iter().map(|&r| f64::from(r)).collect();
        let targets_f32: Vec<f32> = rels.iter().map(|&r| r as f32).collect();
        let weights_f32: Vec<f32> = weights_f64.iter().map(|&w| w as f32).collect();

        for &ndcg_k in &[1u32, 3, 5, 10, 30] {
            for weighted in [false, true] {
                let mut gh64 = vec![GradHessF64::default(); scores.len()];
                compute_lambdarank_gradients_slice(
                    scores,
                    FloatSlice::F64(&targets_f64),
                    weighted.then_some(FloatSlice::F64(weights_f64)),
                    groups,
                    ndcg_k,
                    &mut gh64,
                    &pool,
                )
                .unwrap();

                let mut gh32 = vec![GradHess::default(); scores.len()];
                compute_lambdarank_gradients_slice(
                    scores,
                    FloatSlice::F32(&targets_f32),
                    weighted.then_some(FloatSlice::F32(&weights_f32)),
                    groups,
                    ndcg_k,
                    &mut gh32,
                    &pool,
                )
                .unwrap();

                let mut offset = 0usize;
                for (q_idx, &g_u32) in groups.iter().enumerate() {
                    let m = g_u32 as usize;
                    let q_scores = &scores[offset..offset + m];
                    let q_rels = &rels[offset..offset + m];
                    let w_q = if weighted { weights_f64[offset] } else { 1.0 };

                    let frozen = oracle_frozen_pairs(q_scores, q_rels, w_q, ndcg_k as usize);
                    let analytical =
                        oracle_lambdarank_query(q_scores, q_rels, w_q, ndcg_k as usize);

                    // High-order central stencils on `Phi_{s^(0)}(s)` for f64 <= 1e-10 on BOTH
                    // 1st (4th-order 5-point) & 2nd (6th-order 7-point) derivatives.
                    let hg = 1e-3_f64;
                    let hh = 3e-2_f64;

                    let mut g_sum_64 = 0.0_f64;
                    let mut g_sum_32 = 0.0_f64;

                    for j in 0..m {
                        let mut s_p1 = q_scores.to_vec();
                        let mut s_m1 = q_scores.to_vec();
                        let mut s_p2 = q_scores.to_vec();
                        let mut s_m2 = q_scores.to_vec();
                        s_p1[j] += hg;
                        s_m1[j] -= hg;
                        s_p2[j] += 2.0 * hg;
                        s_m2[j] -= 2.0 * hg;
                        let fd_g = (-eval_frozen_potential(&s_p2, &frozen)
                            + 8.0 * eval_frozen_potential(&s_p1, &frozen)
                            - 8.0 * eval_frozen_potential(&s_m1, &frozen)
                            + eval_frozen_potential(&s_m2, &frozen))
                            / (12.0 * hg);

                        let mut h_p1 = q_scores.to_vec();
                        let mut h_m1 = q_scores.to_vec();
                        let mut h_p2 = q_scores.to_vec();
                        let mut h_m2 = q_scores.to_vec();
                        let mut h_p3 = q_scores.to_vec();
                        let mut h_m3 = q_scores.to_vec();
                        h_p1[j] += hh;
                        h_m1[j] -= hh;
                        h_p2[j] += 2.0 * hh;
                        h_m2[j] -= 2.0 * hh;
                        h_p3[j] += 3.0 * hh;
                        h_m3[j] -= 3.0 * hh;
                        let f0 = eval_frozen_potential(q_scores, &frozen);
                        let fd_h = (2.0 * eval_frozen_potential(&h_m3, &frozen)
                            - 27.0 * eval_frozen_potential(&h_m2, &frozen)
                            + 270.0 * eval_frozen_potential(&h_m1, &frozen)
                            - 490.0 * f0
                            + 270.0 * eval_frozen_potential(&h_p1, &frozen)
                            - 27.0 * eval_frozen_potential(&h_p2, &frozen)
                            + 2.0 * eval_frozen_potential(&h_p3, &frozen))
                            / (180.0 * hh * hh);

                        let idx = offset + j;
                        let (ana_g, ana_h) = analytical[j];

                        // Analytical exact parity (f64 <= 1e-13).
                        assert!(
                            (gh64[idx].grad - ana_g).abs() <= 1e-13,
                            "{name} q={q_idx} k={ndcg_k} w={weighted} j={j} f64 analytical grad: got {} vs {ana_g}",
                            gh64[idx].grad
                        );
                        assert!(
                            (gh64[idx].hess - ana_h).abs() <= 1e-13,
                            "{name} q={q_idx} k={ndcg_k} w={weighted} j={j} f64 analytical hess: got {} vs {ana_h}",
                            gh64[idx].hess
                        );

                        // Central FD gate: f64 <= 1e-10 (BOTH grad 1x AND hess 1x directly!).
                        assert!(
                            (gh64[idx].grad - fd_g).abs() <= 1e-10,
                            "{name} q={q_idx} k={ndcg_k} w={weighted} j={j} f64 FD grad: got {} vs {fd_g}",
                            gh64[idx].grad
                        );
                        assert!(
                            (gh64[idx].hess - fd_h).abs() <= 1e-10,
                            "{name} q={q_idx} k={ndcg_k} w={weighted} j={j} f64 FD hess: got {} vs {fd_h}",
                            gh64[idx].hess
                        );

                        // Central FD gate: f32 <= 1e-6 (BOTH grad 1x AND hess 1x directly!).
                        assert!(
                            (f64::from(gh32[idx].grad) - fd_g).abs() <= 1e-6,
                            "{name} q={q_idx} k={ndcg_k} w={weighted} j={j} f32 FD grad: got {} vs {fd_g}",
                            gh32[idx].grad
                        );
                        assert!(
                            (f64::from(gh32[idx].hess) - fd_h).abs() <= 1e-6,
                            "{name} q={q_idx} k={ndcg_k} w={weighted} j={j} f32 FD hess: got {} vs {fd_h}",
                            gh32[idx].hess
                        );

                        g_sum_64 += gh64[idx].grad;
                        g_sum_32 += f64::from(gh32[idx].grad);
                    }

                    // Per-query zero-sum gradient identity.
                    assert!(
                        g_sum_64.abs() <= 1e-14,
                        "{name} q={q_idx} k={ndcg_k} w={weighted} f64 zero-sum violated: {g_sum_64:e}"
                    );
                    assert!(
                        g_sum_32.abs() <= 1e-6,
                        "{name} q={q_idx} k={ndcg_k} w={weighted} f32 zero-sum violated: {g_sum_32:e}"
                    );

                    offset += m;
                }
            }
        }
    }
}

// ============================================================================
// Gate 2: Adversarial Numerical Vectors, Extreme Saturation, Degenerate Groups,
//         Top-K Truncation, Extreme Weights, and Subnormal `sum_lambdas`
// ============================================================================

#[test]
fn lambdarank_extreme_saturation_subnormal_ln1p_and_degenerate_groups() {
    let _guard = SERIAL_TEST_GUARD.lock().unwrap_or_else(|e| e.into_inner());
    let pool = ThreadPool::new(1).unwrap();

    // 1. Extreme score saturation: Δs ∈ {45.0, 100.0, 735.0 (subnormal), 744.0 (deep subnormal), 1000.0, 1e150}
    //    Tested in BOTH well-ordered (s_h - s_l = +Δs) and mis-ordered (s_h - s_l = -Δs) regimes!
    let deltas = [45.0_f64, 100.0, 735.0, 744.0, 1000.0, 1e150];
    for &ds in &deltas {
        for &sign in &[1.0_f64, -1.0_f64] {
            let scores = [sign * ds, 0.0];
            let targets_f64 = [3.0_f64, 0.0];
            let targets_f32 = [3.0_f32, 0.0];
            let groups = [2u32];

            let mut gh64 = [GradHessF64::default(); 2];
            compute_lambdarank_gradients_slice(
                &scores,
                FloatSlice::F64(&targets_f64),
                None,
                &groups,
                10,
                &mut gh64,
                &pool,
            )
            .unwrap();

            let mut gh32 = [GradHess::default(); 2];
            compute_lambdarank_gradients_slice(
                &scores,
                FloatSlice::F32(&targets_f32),
                None,
                &groups,
                10,
                &mut gh32,
                &pool,
            )
            .unwrap();

            let expected = oracle_lambdarank_query(&scores, &[3, 0], 1.0, 10);

            for i in 0..2 {
                assert!(
                    gh64[i].grad.is_finite() && gh64[i].hess.is_finite(),
                    "f64 non-finite at ds={ds:e} sign={sign}: {:?}",
                    gh64[i]
                );
                assert!(
                    gh32[i].grad.is_finite() && gh32[i].hess.is_finite(),
                    "f32 non-finite at ds={ds:e} sign={sign}: {:?}",
                    gh32[i]
                );
                // GLM_HESS_FLOOR keeps f64 hess strictly positive even at Δs = 1e150!
                assert!(
                    gh64[i].hess > 0.0,
                    "f64 hess must stay > 0 via GLM_HESS_FLOOR at ds={ds:e} sign={sign}, got {}",
                    gh64[i].hess
                );
                if ds <= 1000.0 {
                    assert!(
                        gh32[i].hess > 0.0,
                        "f32 hess must stay > 0 at ds={ds:e} sign={sign}, got {}",
                        gh32[i].hess
                    );
                }
                let rel_tol = expected[i].1.abs().max(1.0) * 1e-13;
                assert!(
                    (gh64[i].grad - expected[i].0).abs() <= expected[i].0.abs().max(1e-300) * 1e-13,
                    "f64 grad mismatch at ds={ds:e} sign={sign}: got {:e} vs {:e}",
                    gh64[i].grad,
                    expected[i].0
                );
                assert!(
                    (gh64[i].hess - expected[i].1).abs() <= rel_tol,
                    "f64 hess mismatch at ds={ds:e} sign={sign}: got {:e} vs {:e}",
                    gh64[i].hess,
                    expected[i].1
                );
            }
            // Zero-sum holds strictly even under extreme saturation.
            assert_eq!(gh64[0].grad + gh64[1].grad, 0.0);

            // Specifically check subnormal `sum_lambdas` (Δs = +735.0 -> exp(-735) ~ 3.7e-320):
            // naive `(1.0 + S).log2() / S` would cancel to 0.0; `ln_1p` gives exact `1 / ln(2)`.
            if ds == 735.0 && sign == 1.0 {
                let d_ndcg = (oracle_gain(3) - oracle_gain(0))
                    * (oracle_discount(0) - oracle_discount(1))
                    / oracle_idcg(&[3, 0], 10);
                let d_eff = d_ndcg / (0.01 + 735.0);
                let expected_h = GLM_HESS_FLOOR * d_eff / core::f64::consts::LN_2;
                assert!(
                    (gh64[0].hess - expected_h).abs() / expected_h < 1e-13,
                    "subnormal sum_lambdas norm_factor must equal 1/ln(2): got {:e} vs {:e}",
                    gh64[0].hess,
                    expected_h
                );
            }
        }
    }

    // 2. Extreme query weight scales (1e-50, 1e-9, 1.0, 1e8, 1e13) in f64 scale linearly.
    let base_scores = [0.4_f64, -0.7, 1.1, 0.2];
    let base_targets = [2.0_f64, 0.0, 3.0, 1.0];
    let mut gh_unit = [GradHessF64::default(); 4];
    compute_lambdarank_gradients_slice(
        &base_scores,
        FloatSlice::F64(&base_targets),
        None,
        &[4],
        10,
        &mut gh_unit,
        &pool,
    )
    .unwrap();
    for &w in &[1e-50_f64, 1e-9, 1.0, 1e8, 1e13] {
        let ws = [w; 4];
        let mut gh_w = [GradHessF64::default(); 4];
        compute_lambdarank_gradients_slice(
            &base_scores,
            FloatSlice::F64(&base_targets),
            Some(FloatSlice::F64(&ws)),
            &[4],
            10,
            &mut gh_w,
            &pool,
        )
        .unwrap();
        for i in 0..4 {
            assert!(gh_w[i].grad.is_finite() && gh_w[i].hess.is_finite());
            let eg = gh_unit[i].grad * w;
            let eh = gh_unit[i].hess * w;
            assert!(
                (gh_w[i].grad - eg).abs() <= eg.abs().max(1e-300) * 1e-14,
                "weight scale w={w:e} grad mismatch: got {:e} vs {:e}",
                gh_w[i].grad,
                eg
            );
            assert!(
                (gh_w[i].hess - eh).abs() <= eh.abs().max(1e-300) * 1e-14,
                "weight scale w={w:e} hess mismatch: got {:e} vs {:e}",
                gh_w[i].hess,
                eh
            );
        }
    }

    // 3. Degenerate groups (m=1, all-equal, all-zero, w_q=0.0) & top-K excluded docs emit bit-exact (+0.0, +0.0).
    let deg_scores = [
        0.5_f64, // q0: m=1
        1.0, -1.0, 0.2, // q1: all-equal relevance
        2.0, -0.5, 0.0, // q2: all-zero relevance
        0.9, -0.4, 0.1, // q3: w_q = 0.0
        5.0, 4.0, 3.0, 2.0, 1.0, 0.0, // q4: K=2 top-K truncation (docs 2 and 5 excluded)
    ];
    let deg_targets = [
        2.0_f64, // q0
        3.0, 3.0, 3.0, // q1
        0.0, 0.0, 0.0, // q2
        3.0, 0.0, 1.0, // q3
        2.0, 2.0, 2.0, 0.0, 1.0, 2.0, // q4
    ];
    let deg_weights = [
        1.0_f64, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 0.0, 0.0, 0.0, 1.5, 1.5, 1.5, 1.5, 1.5, 1.5,
    ];
    let deg_groups = [1u32, 3, 3, 3, 6];
    let mut gh64 = vec![GradHessF64::new(77.0, 77.0); deg_scores.len()];
    compute_lambdarank_gradients_slice(
        &deg_scores,
        FloatSlice::F64(&deg_targets),
        Some(FloatSlice::F64(&deg_weights)),
        &deg_groups,
        2,
        &mut gh64,
        &pool,
    )
    .unwrap();

    // Rows 0..10 (all degenerate/zero-weight) + rows 12 and 15 (top-K excluded in q4) must be bit-exact (+0.0, +0.0).
    for idx in (0..10).chain([12usize, 15]) {
        assert_eq!(
            gh64[idx].grad.to_bits(),
            0.0_f64.to_bits(),
            "row {idx} grad"
        );
        assert_eq!(
            gh64[idx].hess.to_bits(),
            0.0_f64.to_bits(),
            "row {idx} hess"
        );
    }
    // Docs 0, 1, 3, 4 of q4 (rows 10, 11, 13, 14) are active.
    assert!(gh64[10].grad < 0.0 && gh64[10].hess > 0.0);
    assert!(gh64[11].grad < 0.0 && gh64[11].hess > 0.0);
    assert!(gh64[13].grad > 0.0 && gh64[13].hess > 0.0);
    assert!(gh64[14].grad > 0.0 && gh64[14].hess > 0.0);
}

// ============================================================================
// Gate 3: 0-ULP `1T == NT` Determinism + `CountingAllocator == 0` Hot-Loop Check
// ============================================================================

#[test]
fn lambdarank_zero_ulp_1t_nt_and_zero_hot_loop_allocations() {
    let _guard = SERIAL_TEST_GUARD.lock().unwrap_or_else(|e| e.into_inner());
    let pool1 = ThreadPool::new(1).unwrap();
    let pool4 = ThreadPool::new(if cfg!(miri) { 2 } else { 4 }).unwrap();
    // Warm up worker thread TLS before measuring allocations.
    pool1.broadcast(|_, _| {});
    pool4.broadcast(|_, _| {});

    #[cfg(not(miri))]
    let n_queries = 96usize;
    #[cfg(miri)]
    let n_queries = 12usize;

    let mut rng = Xoshiro256PlusPlus::from_seed(0xA4B0_5011);
    let mut groups = Vec::with_capacity(n_queries);
    let mut scores = Vec::new();
    let mut targets_f64 = Vec::new();
    let mut targets_f32 = Vec::new();
    let mut weights_f64 = Vec::new();
    let mut weights_f32 = Vec::new();

    for q in 0..n_queries {
        let m = match q % 6 {
            0 => 1u32,
            1 => 2,
            2 => 5,
            3 => 10,
            4 => 20,
            _ => 15,
        };
        groups.push(m);
        let w_q = if q % 9 == 0 {
            0.0_f64
        } else {
            0.25 * (1 + (q % 5)) as f64
        };
        let all_equal_score = q % 7 == 0;
        let all_zero_rel = q % 8 == 0;
        for _ in 0..m {
            let rel = if all_zero_rel {
                0u32
            } else {
                (rng.next_u64() % 5) as u32
            };
            let s = if all_equal_score {
                0.0
            } else {
                (rng.next_f64() - 0.5) * 8.0
            };
            scores.push(s);
            targets_f64.push(f64::from(rel));
            targets_f32.push(rel as f32);
            weights_f64.push(w_q);
            weights_f32.push(w_q as f32);
        }
    }

    let n = scores.len();
    let mut scratch1 = LambdaRankScratch::try_from_groups(&groups, 1).unwrap();
    let mut scratch4 = LambdaRankScratch::try_from_groups(&groups, pool4.num_threads()).unwrap();
    let mut gh32_1 = vec![GradHess::default(); n];
    let mut gh32_4 = vec![GradHess::default(); n];
    let mut gh64_1 = vec![GradHessF64::default(); n];
    let mut gh64_4 = vec![GradHessF64::default(); n];

    // Measure hot-loop allocations across repeated calls on BOTH 1T and 4T, f32 and f64.
    ALLOC_CALLS.store(0, Ordering::SeqCst);
    REALLOC_CALLS.store(0, Ordering::SeqCst);
    TRACKING.store(true, Ordering::SeqCst);

    for _ in 0..3 {
        compute_lambdarank_gradients_with_scratch_slice(
            &scores,
            FloatSlice::F32(&targets_f32),
            Some(FloatSlice::F32(&weights_f32)),
            &groups,
            30,
            &mut gh32_1,
            &mut scratch1,
            &pool1,
        )
        .unwrap();
        compute_lambdarank_gradients_with_scratch_slice(
            &scores,
            FloatSlice::F32(&targets_f32),
            Some(FloatSlice::F32(&weights_f32)),
            &groups,
            30,
            &mut gh32_4,
            &mut scratch4,
            &pool4,
        )
        .unwrap();
        compute_lambdarank_gradients_with_scratch_slice(
            &scores,
            FloatSlice::F64(&targets_f64),
            Some(FloatSlice::F64(&weights_f64)),
            &groups,
            30,
            &mut gh64_1,
            &mut scratch1,
            &pool1,
        )
        .unwrap();
        compute_lambdarank_gradients_with_scratch_slice(
            &scores,
            FloatSlice::F64(&targets_f64),
            Some(FloatSlice::F64(&weights_f64)),
            &groups,
            30,
            &mut gh64_4,
            &mut scratch4,
            &pool4,
        )
        .unwrap();
    }

    TRACKING.store(false, Ordering::SeqCst);
    let allocs = ALLOC_CALLS.load(Ordering::SeqCst);
    let reallocs = REALLOC_CALLS.load(Ordering::SeqCst);
    assert_eq!(
        allocs, 0,
        "LambdaRank hot loop must perform 0 heap allocations, saw {allocs}"
    );
    assert_eq!(
        reallocs, 0,
        "LambdaRank hot loop must perform 0 heap reallocations, saw {reallocs}"
    );

    // 0-ULP 1T == NT determinism for both GradHess (f32) and GradHessF64 (f64).
    for i in 0..n {
        assert_eq!(
            gh32_1[i].grad.to_bits(),
            gh32_4[i].grad.to_bits(),
            "f32 1T==NT grad mismatch at row {i}"
        );
        assert_eq!(
            gh32_1[i].hess.to_bits(),
            gh32_4[i].hess.to_bits(),
            "f32 1T==NT hess mismatch at row {i}"
        );
        assert_eq!(
            gh64_1[i].grad.to_bits(),
            gh64_4[i].grad.to_bits(),
            "f64 1T==NT grad mismatch at row {i}"
        );
        assert_eq!(
            gh64_1[i].hess.to_bits(),
            gh64_4[i].hess.to_bits(),
            "f64 1T==NT hess mismatch at row {i}"
        );
    }
}

// ============================================================================
// Gate 4: High-Work Parallel Dispatch (`max_group_len <= 64` 2 chunks/worker
//         AND `max_group_len > 64` 4 chunks/worker + multi-tile scratch reuse),
//         0-ULP `1T == 4T == 8T`, Independent Oracle Parity, and 0 Heap Allocs
// ============================================================================

#[test]
fn lambdarank_parallel_work_gating_short_and_long_groups_zero_ulp_zero_alloc() {
    let _guard = SERIAL_TEST_GUARD.lock().unwrap_or_else(|e| e.into_inner());
    let pool1 = ThreadPool::new(1).unwrap();
    let pool4 = ThreadPool::new(if cfg!(miri) { 2 } else { 4 }).unwrap();
    let pool8 = ThreadPool::new(if cfg!(miri) { 2 } else { 8 }).unwrap();
    pool1.broadcast(|_, _| {});
    pool4.broadcast(|_, _| {});
    pool8.broadcast(|_, _| {});

    struct Regime {
        name: &'static str,
        groups: Vec<u32>,
        ndcg_cut: u32,
    }

    // Regime A: `max_group_len = 20 <= 64` (2 chunks/worker) with `total_work > 75_000`
    //           (waking up to 8 workers under `total_work / 8_192`).
    // Regime B: `max_group_len = 80 > 64` (4 chunks/worker) with `total_work > 90_000`
    //           and queries emitting > 64 pairs (multiple `LAMBDARANK_PAIR_TILE` flushes
    //           reusing hoisted `LambdaRankThreadScratch::pair_tiles` across queries).
    #[cfg(not(miri))]
    let regimes = [
        Regime {
            name: "short_groups_le_64",
            groups: (0..600)
                .map(|q| match q % 6 {
                    0 => 1u32,
                    1 => 4,
                    2 => 8,
                    3 => 12,
                    4 => 16,
                    _ => 20,
                })
                .collect(),
            ndcg_cut: 30,
        },
        Regime {
            name: "long_groups_gt_64",
            groups: (0..64)
                .map(|q| match q % 5 {
                    0 => 1u32,
                    1 => 12,
                    2 => 64,
                    3 => 65,
                    _ => 80,
                })
                .collect(),
            ndcg_cut: 30,
        },
    ];
    #[cfg(miri)]
    let regimes = [
        Regime {
            name: "short_groups_le_64",
            groups: vec![1, 4, 8, 12, 16, 20, 10, 6],
            ndcg_cut: 10,
        },
        Regime {
            name: "long_groups_gt_64",
            groups: vec![1, 8, 65, 10, 12, 4, 66, 8],
            ndcg_cut: 10,
        },
    ];

    let mut rng = Xoshiro256PlusPlus::from_seed(0xC0DE_6A04);
    for regime in &regimes {
        let groups = &regime.groups;
        let mut scores = Vec::new();
        let mut rels = Vec::new();
        let mut targets_f64 = Vec::new();
        let mut targets_f32 = Vec::new();
        let mut weights_f64 = Vec::new();
        let mut weights_f32 = Vec::new();

        for (q, &m) in groups.iter().enumerate() {
            let w_q = if q % 11 == 0 {
                0.0_f64
            } else {
                0.5 * (1 + (q % 4)) as f64
            };
            let all_tied = q % 9 == 0;
            let all_zero = q % 13 == 0;
            for _ in 0..m {
                let rel = if all_zero {
                    0u32
                } else {
                    (rng.next_u64() % 5) as u32
                };
                let s = if all_tied {
                    0.25
                } else {
                    (rng.next_f64() - 0.5) * 10.0
                };
                scores.push(s);
                rels.push(rel);
                targets_f64.push(f64::from(rel));
                targets_f32.push(rel as f32);
                weights_f64.push(w_q);
                weights_f32.push(w_q as f32);
            }
        }

        let n = scores.len();
        let mut scratch1 = LambdaRankScratch::try_from_groups(groups, 1).unwrap();
        let mut scratch4 = LambdaRankScratch::try_from_groups(groups, pool4.num_threads()).unwrap();
        let mut scratch8 = LambdaRankScratch::try_from_groups(groups, pool8.num_threads()).unwrap();

        let mut gh32_1 = vec![GradHess::default(); n];
        let mut gh32_4 = vec![GradHess::default(); n];
        let mut gh32_8 = vec![GradHess::default(); n];
        let mut gh64_1 = vec![GradHessF64::default(); n];
        let mut gh64_4 = vec![GradHessF64::default(); n];
        let mut gh64_8 = vec![GradHessF64::default(); n];

        ALLOC_CALLS.store(0, Ordering::SeqCst);
        REALLOC_CALLS.store(0, Ordering::SeqCst);
        TRACKING.store(true, Ordering::SeqCst);

        for _ in 0..2 {
            compute_lambdarank_gradients_with_scratch_slice(
                &scores,
                FloatSlice::F32(&targets_f32),
                Some(FloatSlice::F32(&weights_f32)),
                groups,
                regime.ndcg_cut,
                &mut gh32_1,
                &mut scratch1,
                &pool1,
            )
            .unwrap();
            compute_lambdarank_gradients_with_scratch_slice(
                &scores,
                FloatSlice::F32(&targets_f32),
                Some(FloatSlice::F32(&weights_f32)),
                groups,
                regime.ndcg_cut,
                &mut gh32_4,
                &mut scratch4,
                &pool4,
            )
            .unwrap();
            compute_lambdarank_gradients_with_scratch_slice(
                &scores,
                FloatSlice::F32(&targets_f32),
                Some(FloatSlice::F32(&weights_f32)),
                groups,
                regime.ndcg_cut,
                &mut gh32_8,
                &mut scratch8,
                &pool8,
            )
            .unwrap();
            compute_lambdarank_gradients_with_scratch_slice(
                &scores,
                FloatSlice::F64(&targets_f64),
                Some(FloatSlice::F64(&weights_f64)),
                groups,
                regime.ndcg_cut,
                &mut gh64_1,
                &mut scratch1,
                &pool1,
            )
            .unwrap();
            compute_lambdarank_gradients_with_scratch_slice(
                &scores,
                FloatSlice::F64(&targets_f64),
                Some(FloatSlice::F64(&weights_f64)),
                groups,
                regime.ndcg_cut,
                &mut gh64_4,
                &mut scratch4,
                &pool4,
            )
            .unwrap();
            compute_lambdarank_gradients_with_scratch_slice(
                &scores,
                FloatSlice::F64(&targets_f64),
                Some(FloatSlice::F64(&weights_f64)),
                groups,
                regime.ndcg_cut,
                &mut gh64_8,
                &mut scratch8,
                &pool8,
            )
            .unwrap();
        }

        TRACKING.store(false, Ordering::SeqCst);
        assert_eq!(
            ALLOC_CALLS.load(Ordering::SeqCst),
            0,
            "{}: expected 0 heap allocs",
            regime.name
        );
        assert_eq!(
            REALLOC_CALLS.load(Ordering::SeqCst),
            0,
            "{}: expected 0 heap reallocs",
            regime.name
        );

        // 0-ULP 1T == 4T == 8T bit-identity for both f32 and f64.
        for i in 0..n {
            assert_eq!(
                gh32_1[i].grad.to_bits(),
                gh32_4[i].grad.to_bits(),
                "{}: f32 1T==4T grad mismatch at row {i}",
                regime.name
            );
            assert_eq!(
                gh32_1[i].hess.to_bits(),
                gh32_4[i].hess.to_bits(),
                "{}: f32 1T==4T hess mismatch at row {i}",
                regime.name
            );
            assert_eq!(
                gh32_1[i].grad.to_bits(),
                gh32_8[i].grad.to_bits(),
                "{}: f32 1T==8T grad mismatch at row {i}",
                regime.name
            );
            assert_eq!(
                gh32_1[i].hess.to_bits(),
                gh32_8[i].hess.to_bits(),
                "{}: f32 1T==8T hess mismatch at row {i}",
                regime.name
            );
            assert_eq!(
                gh64_1[i].grad.to_bits(),
                gh64_4[i].grad.to_bits(),
                "{}: f64 1T==4T grad mismatch at row {i}",
                regime.name
            );
            assert_eq!(
                gh64_1[i].hess.to_bits(),
                gh64_4[i].hess.to_bits(),
                "{}: f64 1T==4T hess mismatch at row {i}",
                regime.name
            );
            assert_eq!(
                gh64_1[i].grad.to_bits(),
                gh64_8[i].grad.to_bits(),
                "{}: f64 1T==8T grad mismatch at row {i}",
                regime.name
            );
            assert_eq!(
                gh64_1[i].hess.to_bits(),
                gh64_8[i].hess.to_bits(),
                "{}: f64 1T==8T hess mismatch at row {i}",
                regime.name
            );
        }

        // Independent analytical oracle verification on the first 15 queries (covering both
        // short, 64, 65, 80-doc multi-tile, zero-weight, tied-score, and all-zero queries).
        let mut offset = 0usize;
        for (q_idx, &g_u32) in groups.iter().take(15).enumerate() {
            let m = g_u32 as usize;
            let expected = oracle_lambdarank_query(
                &scores[offset..offset + m],
                &rels[offset..offset + m],
                weights_f64[offset],
                regime.ndcg_cut as usize,
            );
            for (j, &(eg, eh)) in expected.iter().enumerate() {
                let idx = offset + j;
                assert!(
                    (gh64_8[idx].grad - eg).abs() <= eg.abs().max(1.0) * 1e-13,
                    "{} q={q_idx} j={j} oracle grad mismatch: got {:e} vs {:e}",
                    regime.name,
                    gh64_8[idx].grad,
                    eg
                );
                assert!(
                    (gh64_8[idx].hess - eh).abs() <= eh.abs().max(1.0) * 1e-13,
                    "{} q={q_idx} j={j} oracle hess mismatch: got {:e} vs {:e}",
                    regime.name,
                    gh64_8[idx].hess,
                    eh
                );
            }
            offset += m;
        }
    }
}
