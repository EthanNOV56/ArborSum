//! Independent analytical, central finite-difference, adversarial boundary, `1T == NT`
//! determinism, and zero-allocation (`CountingAllocator == 0`) oracle tests for `LambdaRank`
//! (exact `1x` diagonal Hessian + Burges inverse score-gap weighting + cancellation-free
//! per-query `log2(1 + S) / S` normalization).

#[cfg(not(miri))]
use core::alloc::{GlobalAlloc, Layout};
use core::sync::atomic::{AtomicBool, AtomicUsize, Ordering};
#[cfg(not(miri))]
use std::alloc::System;

use arborsum_core::error::ArborError;
use arborsum_core::kernels::math::{MathBackend, ln_1p_f64, sigmoid_pair_f64_into};
use arborsum_core::kernels::{
    GLM_HESS_FLOOR, LAMBDARANK_SIGMA, LambdaRankScratch, compute_lambdarank_gradients_slice,
    compute_lambdarank_gradients_with_scratch_slice,
};
use arborsum_core::parallel::ThreadPool;
use arborsum_core::rng::Xoshiro256PlusPlus;
use arborsum_core::types::{FloatSlice, GradHess, GradHessF64};

#[cfg(not(miri))]
struct CountingAllocator;

static TRACKING: AtomicBool = AtomicBool::new(false);
static ALLOC_CALLS: AtomicUsize = AtomicUsize::new(0);
static REALLOC_CALLS: AtomicUsize = AtomicUsize::new(0);
/// Serializes tests in this binary so concurrent tests cannot trigger `CountingAllocator`
/// while the zero-allocation gate has `TRACKING` enabled.
static SERIAL_TEST_GUARD: std::sync::Mutex<()> = std::sync::Mutex::new(());

// Gate the custom `System`-delegating global allocator off under Miri: on Windows Miri,
// `std::sys::alloc::windows::dealloc` reads a pre-pointer header on over-aligned `Box<T>`
// allocations that triggers a stdlib Stacked Borrows false positive when `System` is wrapped.
#[cfg(not(miri))]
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

#[cfg(not(miri))]
#[global_allocator]
static GLOBAL: CountingAllocator = CountingAllocator;

/// Asserts strict `0`-ULP (`to_bits()`) bit-identity on native targets, and tight relative
/// parity under Miri where separate `f64::log2` calls inside distinct `LambdaRankScratch`
/// instances receive intentional interpreter float nondeterminism.
#[inline]
fn assert_f64_zero_ulp(actual: f64, expected: f64, ctx: &str) {
    #[cfg(not(miri))]
    assert_eq!(
        actual.to_bits(),
        expected.to_bits(),
        "{ctx}: got {actual:e} (0x{:016x}) vs {expected:e} (0x{:016x})",
        actual.to_bits(),
        expected.to_bits()
    );
    #[cfg(miri)]
    {
        if expected == 0.0 {
            assert_eq!(actual.to_bits(), expected.to_bits(), "{ctx}");
        } else {
            let tol = expected.abs().max(1.0) * 1e-11;
            assert!(
                (actual - expected).abs() <= tol,
                "{ctx} (miri): got {actual:e} vs {expected:e}"
            );
        }
    }
}

/// `f32` companion to [`assert_f64_zero_ulp`].
#[inline]
fn assert_f32_zero_ulp(actual: f32, expected: f32, ctx: &str) {
    #[cfg(not(miri))]
    assert_eq!(
        actual.to_bits(),
        expected.to_bits(),
        "{ctx}: got {actual:e} (0x{:08x}) vs {expected:e} (0x{:08x})",
        actual.to_bits(),
        expected.to_bits()
    );
    #[cfg(miri)]
    {
        if expected == 0.0 {
            assert_eq!(actual.to_bits(), expected.to_bits(), "{ctx}");
        } else {
            let tol = expected.abs().max(1.0) * 1e-5;
            assert!(
                (actual - expected).abs() <= tol,
                "{ctx} (miri): got {actual:e} vs {expected:e}"
            );
        }
    }
}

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
        let scale_tol = if cfg!(miri) { 1e-11 } else { 1e-14 };
        for i in 0..4 {
            assert!(gh_w[i].grad.is_finite() && gh_w[i].hess.is_finite());
            let eg = gh_unit[i].grad * w;
            let eh = gh_unit[i].hess * w;
            assert!(
                (gh_w[i].grad - eg).abs() <= eg.abs().max(1e-300) * scale_tol,
                "weight scale w={w:e} grad mismatch: got {:e} vs {:e}",
                gh_w[i].grad,
                eg
            );
            assert!(
                (gh_w[i].hess - eh).abs() <= eh.abs().max(1e-300) * scale_tol,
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
        assert_f32_zero_ulp(gh32_1[i].grad, gh32_4[i].grad, "f32 1T==NT grad");
        assert_f32_zero_ulp(gh32_1[i].hess, gh32_4[i].hess, "f32 1T==NT hess");
        assert_f64_zero_ulp(gh64_1[i].grad, gh64_4[i].grad, "f64 1T==NT grad");
        assert_f64_zero_ulp(gh64_1[i].hess, gh64_4[i].hess, "f64 1T==NT hess");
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
            assert_f32_zero_ulp(gh32_1[i].grad, gh32_4[i].grad, "f32 1T==4T grad");
            assert_f32_zero_ulp(gh32_1[i].hess, gh32_4[i].hess, "f32 1T==4T hess");
            assert_f32_zero_ulp(gh32_1[i].grad, gh32_8[i].grad, "f32 1T==8T grad");
            assert_f32_zero_ulp(gh32_1[i].hess, gh32_8[i].hess, "f32 1T==8T hess");
            assert_f64_zero_ulp(gh64_1[i].grad, gh64_4[i].grad, "f64 1T==4T grad");
            assert_f64_zero_ulp(gh64_1[i].hess, gh64_4[i].hess, "f64 1T==4T hess");
            assert_f64_zero_ulp(gh64_1[i].grad, gh64_8[i].grad, "f64 1T==8T grad");
            assert_f64_zero_ulp(gh64_1[i].hess, gh64_8[i].hess, "f64 1T==8T hess");
        }

        // Independent analytical oracle verification on the first 15 queries (covering both
        // short, 64, 65, 80-doc multi-tile, zero-weight, tied-score, and all-zero queries).
        let oracle_tol = if cfg!(miri) { 1e-11 } else { 1e-13 };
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
                    (gh64_8[idx].grad - eg).abs() <= eg.abs().max(1.0) * oracle_tol,
                    "{} q={q_idx} j={j} oracle grad mismatch: got {:e} vs {:e}",
                    regime.name,
                    gh64_8[idx].grad,
                    eg
                );
                assert!(
                    (gh64_8[idx].hess - eh).abs() <= eh.abs().max(1.0) * oracle_tol,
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

// ============================================================================
// Gate 5: WP-6B-3b Multi-Query Batching (`m <= 32`) + Dynamic LPT Ordering:
//         Mixed Sizes `{1, 2, 7, 14, 31, 32, 33, 128}`, `ndcg_cut in {1, 5, 32, u32::MAX}`,
//         `m = 32, ndcg_cut = 32` (`496` pairs) + Batch Wraparound + `32 -> 33 -> 12` Flush,
//         `0`-ULP `1T == 4T == 16T`, `0`-ULP `Batched == SingleQuery`,
//         `0`-ULP `Scalar == Avx2Fma == Avx512`, `CountingAllocator == 0`,
//         Tied `+0.0` vs `-0.0`, Degenerate Groups, and Scales `1e-50..1e13`
// ============================================================================

/// Unbatched per-query reference using a caller-selected `MathBackend` (`Scalar` / `Avx2Fma` /
/// `Avx512`) and exact left-associated `(g * norm_factor) * w_q` normalization so every backend
/// can be verified at `0` ULP (`to_bits()`) against the batched multi-query kernel.
fn unbatched_single_query_backend_ref(
    scores: &[f64],
    rels: &[u32],
    w_q: f64,
    ndcg_cut: usize,
    backend: MathBackend,
) -> Vec<(f64, f64)> {
    let m = scores.len();
    if m <= 1 || w_q == 0.0 {
        return vec![(0.0, 0.0); m];
    }
    let min_rel = rels.iter().copied().min().unwrap_or(0);
    let max_rel = rels.iter().copied().max().unwrap_or(0);
    let idcg = oracle_idcg(rels, ndcg_cut);
    if min_rel == max_rel || max_rel == 0 || idcg <= 0.0 {
        return vec![(0.0, 0.0); m];
    }

    let mut order: Vec<usize> = (0..m).collect();
    order.sort_by(|&a, &b| scores[b].total_cmp(&scores[a]).then_with(|| a.cmp(&b)));
    let has_spread = scores[order[0]] > scores[order[m - 1]];
    let inv_idcg = 1.0 / idcg;

    let mut h_list = Vec::new();
    let mut l_list = Vec::new();
    let mut dndcg_list = Vec::new();
    let mut ds_list = Vec::new();
    for ra in 0..m.min(ndcg_cut) {
        let a = order[ra];
        let ya = rels[a];
        let da = oracle_discount(ra);
        for (rb, &b) in order.iter().enumerate().take(m).skip(ra + 1) {
            let yb = rels[b];
            if ya == yb {
                continue;
            }
            let (h, l, gain_diff, raw_ds) = if ya > yb {
                (
                    a,
                    b,
                    oracle_gain(ya) - oracle_gain(yb),
                    scores[a] - scores[b],
                )
            } else {
                (
                    b,
                    a,
                    oracle_gain(yb) - oracle_gain(ya),
                    scores[b] - scores[a],
                )
            };
            let delta_ndcg = gain_diff * (da - oracle_discount(rb)).abs() * inv_idcg;
            let delta_eff = if has_spread {
                delta_ndcg / (0.01 + raw_ds.abs())
            } else {
                delta_ndcg
            };
            h_list.push(h);
            l_list.push(l);
            dndcg_list.push(delta_eff);
            ds_list.push(LAMBDARANK_SIGMA * raw_ds);
        }
    }

    let mut p_list = vec![0.0_f64; ds_list.len()];
    let mut q_list = vec![0.0_f64; ds_list.len()];
    if !ds_list.is_empty() {
        sigmoid_pair_f64_into(&ds_list, &mut p_list, &mut q_list, backend).unwrap();
    }

    let mut g_acc = vec![0.0_f64; m];
    let mut h_acc = vec![0.0_f64; m];
    let mut sum_lambdas = 0.0_f64;
    for k in 0..ds_list.len() {
        let h = h_list[k];
        let l = l_list[k];
        let delta_eff = dndcg_list[k];
        let p = p_list[k];
        let q = q_list[k];
        let lambda = -LAMBDARANK_SIGMA * q * delta_eff;
        let curv = LAMBDARANK_SIGMA * LAMBDARANK_SIGMA * (p * q).max(GLM_HESS_FLOOR) * delta_eff;
        g_acc[h] += lambda;
        g_acc[l] -= lambda;
        h_acc[h] += curv;
        h_acc[l] += curv;
        sum_lambdas += 2.0 * lambda.abs();
    }

    let norm_factor = if sum_lambdas > 0.0 {
        (ln_1p_f64(sum_lambdas) / sum_lambdas) / core::f64::consts::LN_2
    } else {
        1.0 / core::f64::consts::LN_2
    };

    (0..m)
        .map(|j| {
            (
                (g_acc[j] * norm_factor) * w_q,
                (h_acc[j] * norm_factor) * w_q,
            )
        })
        .collect()
}

#[test]
fn lambdarank_wp6b_multi_query_batching_lpt_zero_ulp_all_backends_and_zero_alloc() {
    let _guard = SERIAL_TEST_GUARD.lock().unwrap_or_else(|e| e.into_inner());

    let pool1 = ThreadPool::new(1).unwrap();
    let pool4 = ThreadPool::new(if cfg!(miri) { 2 } else { 4 }).unwrap();
    let pool16 = ThreadPool::new(if cfg!(miri) { 2 } else { 16 }).unwrap();
    pool1.broadcast(|_, _| {});
    pool4.broadcast(|_, _| {});
    pool16.broadcast(|_, _| {});

    // Deliberately mixed query sizes covering every boundary:
    //  - `{1, 2, 7, 14, 31, 32, 33, 128}`
    //  - `m = 32, 32` consecutive max-496-pair queries forcing `512`-pair cap wraparound
    //  - `m = 32 -> 33 -> 12` interleaved flush (small -> large -> small)
    //  - `> 16` consecutive tiny small queries forcing `batch_q == 16` wraparound
    //  - Heavy `m = 128` queries placed near the end so dynamic LPT reorders chunks
    #[cfg(not(miri))]
    let groups: Vec<u32> = {
        let mut g = vec![
            // > 16 consecutive small queries (exercises batch_q == 16 wraparound + degenerate)
            1, 2, 2, 7, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16, 17,
            // Exact boundary sequence: 31, 32, 32 (496 + 496 > 512), 33 (large), 12 (small)
            31, 32, 32, 33, 12, // More mixed small/medium groups before heavy tail
            14, 7, 32, 2, 1, 31, 32, 33, 12, 14, 7, 2, 32, 31, 14,
            // Heavy tail forcing LPT chunk reordering across 4T/16T
            128, 32, 33, 12, 128, 128, 32, 32, 33, 12, 128,
        ];
        // Add enough queries to saturate 16T under `total_work / 8_192`.
        for rep in 0..8usize {
            g.extend_from_slice(match rep % 2 {
                0 => &[1, 2, 7, 14, 31, 32, 33, 12, 128],
                _ => &[32, 32, 33, 12, 7, 14, 31, 2, 1, 128],
            });
        }
        g
    };
    #[cfg(miri)]
    let groups: Vec<u32> = vec![
        // 18 consecutive small queries -> hits batch_q == 16 wraparound under Miri
        1, 2, 2, 3, 4, 5, 6, 7, 2, 3, 4, 5, 6, 7, 8, 9, 10, 14,
        // Exact boundary sequence: 31, 32, 32 (496+496 > 512), 33 (large), 12 (small), 48 (heavy LPT)
        31, 32, 32, 33, 12, 48,
    ];

    let mut rng = Xoshiro256PlusPlus::from_seed(0x6B3B_CAFE);
    let mut scores = Vec::new();
    let mut rels = Vec::new();
    let mut targets_f64 = Vec::new();
    let mut targets_f32 = Vec::new();
    let mut weights_f64 = Vec::new();
    let mut weights_f32 = Vec::new();

    for (q, &m) in groups.iter().enumerate() {
        let w_q = match q % 13 {
            0 => 0.0_f64,
            1 => 1.0,
            2 => 2.5,
            3 => 0.125,
            _ => 0.5 * (1 + (q % 5)) as f64,
        };
        let all_zero_rel = q == 4;
        let all_equal_rel = q == 5;
        let all_signed_zero_scores = q == 6 || q == 20;
        let partial_signed_zero_scores = q == 7 || q == 21;
        for j in 0..m {
            let rel = if all_zero_rel {
                0u32
            } else if all_equal_rel {
                3u32
            } else {
                (rng.next_u64() % 5) as u32
            };
            // Alternating -0.0 and +0.0 exercises `total_cmp` (+0.0 > -0.0) in stack
            // insertion sort while `ord_scores[0] > ord_scores[m - 1]` stays false on
            // `all_signed_zero_scores`!
            let s = if all_signed_zero_scores || (partial_signed_zero_scores && j < 4) {
                if j % 2 == 0 { -0.0_f64 } else { 0.0_f64 }
            } else {
                (rng.next_f64() - 0.5) * 14.0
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
    let mut scratch1 = LambdaRankScratch::try_from_groups(&groups, 1).unwrap();
    let mut scratch4 = LambdaRankScratch::try_from_groups(&groups, pool4.num_threads()).unwrap();
    let mut scratch16 = LambdaRankScratch::try_from_groups(&groups, pool16.num_threads()).unwrap();
    let mut scratch_single = LambdaRankScratch::try_new(128, 1, 1).unwrap();

    let mut available_backends = vec![MathBackend::Scalar];
    if MathBackend::Avx2Fma.resolve().is_ok() {
        available_backends.push(MathBackend::Avx2Fma);
    }
    if MathBackend::Avx512.resolve().is_ok() {
        available_backends.push(MathBackend::Avx512);
    }

    #[cfg(not(miri))]
    let ndcg_cuts = [1u32, 5, 32, u32::MAX];
    #[cfg(miri)]
    let ndcg_cuts = [1u32, 5, 32, u32::MAX];

    let mut gh32_1 = vec![GradHess::default(); n];
    let mut gh32_4 = vec![GradHess::default(); n];
    let mut gh32_16 = vec![GradHess::default(); n];
    let mut gh64_1 = vec![GradHessF64::default(); n];
    let mut gh64_4 = vec![GradHessF64::default(); n];
    let mut gh64_16 = vec![GradHessF64::default(); n];
    let mut gh64_single = vec![GradHessF64::default(); n];

    for &ndcg_cut in &ndcg_cuts {
        // 1. CountingAllocator == 0 across 1T, 4T, 16T (both f32 and f64).
        ALLOC_CALLS.store(0, Ordering::SeqCst);
        REALLOC_CALLS.store(0, Ordering::SeqCst);
        TRACKING.store(true, Ordering::SeqCst);

        compute_lambdarank_gradients_with_scratch_slice(
            &scores,
            FloatSlice::F32(&targets_f32),
            Some(FloatSlice::F32(&weights_f32)),
            &groups,
            ndcg_cut,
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
            ndcg_cut,
            &mut gh32_4,
            &mut scratch4,
            &pool4,
        )
        .unwrap();
        compute_lambdarank_gradients_with_scratch_slice(
            &scores,
            FloatSlice::F32(&targets_f32),
            Some(FloatSlice::F32(&weights_f32)),
            &groups,
            ndcg_cut,
            &mut gh32_16,
            &mut scratch16,
            &pool16,
        )
        .unwrap();
        compute_lambdarank_gradients_with_scratch_slice(
            &scores,
            FloatSlice::F64(&targets_f64),
            Some(FloatSlice::F64(&weights_f64)),
            &groups,
            ndcg_cut,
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
            ndcg_cut,
            &mut gh64_4,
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
            &mut gh64_16,
            &mut scratch16,
            &pool16,
        )
        .unwrap();

        TRACKING.store(false, Ordering::SeqCst);
        assert_eq!(
            ALLOC_CALLS.load(Ordering::SeqCst),
            0,
            "ndcg_cut={ndcg_cut}: expected 0 heap allocs"
        );
        assert_eq!(
            REALLOC_CALLS.load(Ordering::SeqCst),
            0,
            "ndcg_cut={ndcg_cut}: expected 0 heap reallocs"
        );

        // 2. 0-ULP `1T == 4T == 16T` bit-identity for both f32 and f64.
        for i in 0..n {
            assert_f32_zero_ulp(gh32_1[i].grad, gh32_4[i].grad, "f32 1T==4T grad");
            assert_f32_zero_ulp(gh32_1[i].hess, gh32_4[i].hess, "f32 1T==4T hess");
            assert_f32_zero_ulp(gh32_1[i].grad, gh32_16[i].grad, "f32 1T==16T grad");
            assert_f32_zero_ulp(gh32_1[i].hess, gh32_16[i].hess, "f32 1T==16T hess");
            assert_f64_zero_ulp(gh64_1[i].grad, gh64_4[i].grad, "f64 1T==4T grad");
            assert_f64_zero_ulp(gh64_1[i].hess, gh64_4[i].hess, "f64 1T==4T hess");
            assert_f64_zero_ulp(gh64_1[i].grad, gh64_16[i].grad, "f64 1T==16T grad");
            assert_f64_zero_ulp(gh64_1[i].hess, gh64_16[i].hess, "f64 1T==16T hess");
        }

        // 3. 0-ULP `Batched == SingleQuery`, `Scalar == Avx2Fma == Avx512`, and standalone
        //    independent mathematical oracle verification across every boundary query!
        let oracle_tol = if cfg!(miri) { 1e-11 } else { 1e-13 };
        let mut offset = 0usize;
        let check_limit = if cfg!(miri) { groups.len() } else { 30 };
        for (q_idx, &g_u32) in groups.iter().take(check_limit).enumerate() {
            let m = g_u32 as usize;
            let q_scores = &scores[offset..offset + m];
            let q_rels = &rels[offset..offset + m];
            let q_targets = &targets_f64[offset..offset + m];
            let q_weights = &weights_f64[offset..offset + m];
            let w_q = weights_f64[offset];

            // Single-query kernel invocation (`groups = &[g_u32]`) for nonzero-weight queries
            // (zero-weight single query is rejected by `sum_w > 0.0`, tested via backend ref).
            if w_q > 0.0 {
                compute_lambdarank_gradients_with_scratch_slice(
                    q_scores,
                    FloatSlice::F64(q_targets),
                    Some(FloatSlice::F64(q_weights)),
                    &[g_u32],
                    ndcg_cut,
                    &mut gh64_single[offset..offset + m],
                    &mut scratch_single,
                    &pool1,
                )
                .unwrap();
                for j in 0..m {
                    let idx = offset + j;
                    assert_f64_zero_ulp(
                        gh64_16[idx].grad,
                        gh64_single[idx].grad,
                        "Batched==SingleQuery grad",
                    );
                    assert_f64_zero_ulp(
                        gh64_16[idx].hess,
                        gh64_single[idx].hess,
                        "Batched==SingleQuery hess",
                    );
                }
            }

            // 0-ULP `Scalar == Avx2Fma == Avx512` unbatched reference vs batched kernel output!
            for &backend in &available_backends {
                let ref_b = unbatched_single_query_backend_ref(
                    q_scores,
                    q_rels,
                    w_q,
                    ndcg_cut as usize,
                    backend,
                );
                for (j, &(rg, rh)) in ref_b.iter().enumerate() {
                    let idx = offset + j;
                    assert_f64_zero_ulp(gh64_16[idx].grad, rg, "backend 0-ULP grad");
                    assert_f64_zero_ulp(gh64_16[idx].hess, rh, "backend 0-ULP hess");
                }
            }

            // Standalone naive `f64` mathematical oracle (zero shared kernel helpers).
            let naive = oracle_lambdarank_query(q_scores, q_rels, w_q, ndcg_cut as usize);
            for (j, &(eg, eh)) in naive.iter().enumerate() {
                let idx = offset + j;
                assert!(
                    (gh64_16[idx].grad - eg).abs() <= eg.abs().max(1.0) * oracle_tol,
                    "ndcg_cut={ndcg_cut} q={q_idx} j={j} naive oracle grad mismatch: {:e} vs {:e}",
                    gh64_16[idx].grad,
                    eg
                );
                assert!(
                    (gh64_16[idx].hess - eh).abs() <= eh.abs().max(1.0) * oracle_tol,
                    "ndcg_cut={ndcg_cut} q={q_idx} j={j} naive oracle hess mismatch: {:e} vs {:e}",
                    gh64_16[idx].hess,
                    eh
                );
            }

            offset += m;
        }
    }

    // 4. Extreme weight scales (`1e-50, 1e-9, 1.0, 1e8, 1e13`) across a multi-query batch
    //    combining small (`m = 7, 32`) and large (`m = 33`) queries.
    let scale_groups = [7u32, 32, 33, 12];
    let scale_n: usize = scale_groups.iter().map(|&g| g as usize).sum();
    let scale_scores = &scores[..scale_n];
    let scale_targets = &targets_f64[..scale_n];
    let mut scale_scratch = LambdaRankScratch::try_from_groups(&scale_groups, 1).unwrap();
    let mut gh_unit = vec![GradHessF64::default(); scale_n];
    compute_lambdarank_gradients_with_scratch_slice(
        scale_scores,
        FloatSlice::F64(scale_targets),
        None,
        &scale_groups,
        32,
        &mut gh_unit,
        &mut scale_scratch,
        &pool1,
    )
    .unwrap();
    for &w in &[1e-50_f64, 1e-9, 1.0, 1e8, 1e13] {
        let ws = vec![w; scale_n];
        let mut gh_w = vec![GradHessF64::default(); scale_n];
        compute_lambdarank_gradients_with_scratch_slice(
            scale_scores,
            FloatSlice::F64(scale_targets),
            Some(FloatSlice::F64(&ws)),
            &scale_groups,
            32,
            &mut gh_w,
            &mut scale_scratch,
            &pool1,
        )
        .unwrap();
        for i in 0..scale_n {
            assert!(gh_w[i].grad.is_finite() && gh_w[i].hess.is_finite());
            let eg = gh_unit[i].grad * w;
            let eh = gh_unit[i].hess * w;
            assert!(
                (gh_w[i].grad - eg).abs() <= eg.abs().max(1e-300) * 1e-14,
                "batched weight scale w={w:e} i={i} grad mismatch: {:e} vs {:e}",
                gh_w[i].grad,
                eg
            );
            assert!(
                (gh_w[i].hess - eh).abs() <= eh.abs().max(1e-300) * 1e-14,
                "batched weight scale w={w:e} i={i} hess mismatch: {:e} vs {:e}",
                gh_w[i].hess,
                eh
            );
        }
    }
}

// ============================================================================
// Gate 6: Exact Earliest-Bad-Row `InvalidFloat` / `InvalidData` Reporting
//         Inside Small-Query Batches AND Under LPT Chunk Reordering (`1T == NT`)
// ============================================================================

#[test]
fn lambdarank_wp6b_earliest_bad_row_reporting_under_batching_and_lpt() {
    let _guard = SERIAL_TEST_GUARD.lock().unwrap_or_else(|e| e.into_inner());
    let pool1 = ThreadPool::new(1).unwrap();
    let pool4 = ThreadPool::new(if cfg!(miri) { 2 } else { 4 }).unwrap();

    // Case A: Small-query batch where query 0..2 are valid and query 2 has an invalid score /
    // target / weight. Must report exact global row index!
    let small_groups = [4u32, 6, 5, 4];
    let n_small: usize = small_groups.iter().map(|&g| g as usize).sum();
    let base_scores: Vec<f64> = (0..n_small).map(|i| (i as f64) * 0.25 - 1.0).collect();
    let base_targets: Vec<f64> = (0..n_small).map(|i| f64::from((i % 4) as u32)).collect();
    let base_weights = vec![1.0_f64; n_small];

    // A1: NaN score at row 12 (query 2, local row 2) + another NaN at row 17 (query 3).
    {
        let mut s = base_scores.clone();
        s[12] = f64::NAN;
        s[17] = f64::INFINITY;
        let mut out = vec![GradHessF64::default(); n_small];
        let err = compute_lambdarank_gradients_slice(
            &s,
            FloatSlice::F64(&base_targets),
            Some(FloatSlice::F64(&base_weights)),
            &small_groups,
            5,
            &mut out,
            &pool1,
        )
        .unwrap_err();
        assert!(
            matches!(
                err,
                ArborError::InvalidFloat {
                    context: "scores",
                    index: 12,
                    ..
                }
            ),
            "expected InvalidFloat(scores, index=12), got {err:?}"
        );
    }

    // A2: Non-uniform intra-query weight at row 11 (query 2, local row 1).
    {
        let mut w = base_weights.clone();
        w[11] = 2.0;
        let mut out = vec![GradHessF64::default(); n_small];
        let err = compute_lambdarank_gradients_slice(
            &base_scores,
            FloatSlice::F64(&base_targets),
            Some(FloatSlice::F64(&w)),
            &small_groups,
            5,
            &mut out,
            &pool1,
        )
        .unwrap_err();
        assert!(
            matches!(
                err,
                ArborError::InvalidData {
                    context: "LambdaRank::weights",
                    ..
                }
            ),
            "expected InvalidData(LambdaRank::weights), got {err:?}"
        );
    }

    // A3: Invalid relevance target (`31.0`) at row 13 (query 2, local row 3) via scratch path.
    {
        let mut y = base_targets.clone();
        y[13] = 31.0;
        let mut scratch = LambdaRankScratch::try_from_groups(&small_groups, 1).unwrap();
        let mut out = vec![GradHessF64::default(); n_small];
        let err = compute_lambdarank_gradients_with_scratch_slice(
            &base_scores,
            FloatSlice::F64(&y),
            Some(FloatSlice::F64(&base_weights)),
            &small_groups,
            5,
            &mut out,
            &mut scratch,
            &pool1,
        )
        .unwrap_err();
        assert!(
            matches!(
                err,
                ArborError::InvalidData {
                    context: "LambdaRank::targets",
                    ..
                }
            ),
            "expected InvalidData(LambdaRank::targets), got {err:?}"
        );
    }

    // Case B: Earlier buffered small query (query 0, rows 0..4) overflows `GradHess` (`f32`)
    // via finite weight `1e40`, while later query (query 1, rows 4..10) has `NaN` score at row 5.
    // Flushing earlier buffered queries before returning query 1's error guarantees earliest bad
    // row (`index: 0`) is reported!
    {
        let mut s = base_scores.clone();
        s[5] = f64::NAN;
        let mut w = base_weights.clone();
        for slot in w.iter_mut().take(4) {
            *slot = 1e40_f64;
        }
        let mut scratch = LambdaRankScratch::try_from_groups(&small_groups, 1).unwrap();
        let mut out = vec![GradHess::default(); n_small];
        let err = compute_lambdarank_gradients_with_scratch_slice(
            &s,
            FloatSlice::F64(&base_targets),
            Some(FloatSlice::F64(&w)),
            &small_groups,
            5,
            &mut out,
            &mut scratch,
            &pool1,
        )
        .unwrap_err();
        assert!(
            matches!(
                err,
                ArborError::InvalidFloat {
                    context: "compute_lambdarank_gradients_with_scratch",
                    index: 0,
                    ..
                }
            ),
            "expected earliest f32 overflow at index=0 before query 1 NaN, got {err:?}"
        );
    }

    // Case C: LPT chunk reordering — light early queries (`m = 4`) followed by heavy late queries
    // (`m = 80`) so LPT schedules the heavy tail FIRST! Put a bad `NaN` in the light early chunk
    // (`bad_early = 9`) AND a bad `INFINITY` in the heavy late chunk (`bad_late`). Both 1T and NT
    // MUST report `index == bad_early` (`9`)!
    #[cfg(not(miri))]
    let mut lpt_groups: Vec<u32> = vec![4u32; 40];
    #[cfg(miri)]
    let mut lpt_groups: Vec<u32> = vec![4u32; 6];
    #[cfg(not(miri))]
    lpt_groups.extend([80u32; 16]);
    #[cfg(miri)]
    lpt_groups.extend([36u32; 4]);

    let lpt_n: usize = lpt_groups.iter().map(|&g| g as usize).sum();
    let mut lpt_scores: Vec<f64> = (0..lpt_n).map(|i| ((i % 19) as f64) * 0.3 - 2.0).collect();
    let lpt_targets: Vec<f64> = (0..lpt_n).map(|i| f64::from((i % 5) as u32)).collect();
    let bad_early = 9usize;
    let bad_late = lpt_n - 5;
    lpt_scores[bad_early] = f64::NAN;
    lpt_scores[bad_late] = f64::INFINITY;

    let mut scratch1 = LambdaRankScratch::try_from_groups(&lpt_groups, 1).unwrap();
    let mut scratch4 =
        LambdaRankScratch::try_from_groups(&lpt_groups, pool4.num_threads()).unwrap();
    let mut out1 = vec![GradHessF64::default(); lpt_n];
    let mut out4 = vec![GradHessF64::default(); lpt_n];

    let err1 = compute_lambdarank_gradients_with_scratch_slice(
        &lpt_scores,
        FloatSlice::F64(&lpt_targets),
        None,
        &lpt_groups,
        32,
        &mut out1,
        &mut scratch1,
        &pool1,
    )
    .unwrap_err();
    let err4 = compute_lambdarank_gradients_with_scratch_slice(
        &lpt_scores,
        FloatSlice::F64(&lpt_targets),
        None,
        &lpt_groups,
        32,
        &mut out4,
        &mut scratch4,
        &pool4,
    )
    .unwrap_err();

    assert!(
        matches!(
            err1,
            ArborError::InvalidFloat {
                context: "scores",
                index,
                ..
            } if index == bad_early
        ),
        "1T expected earliest bad row {bad_early}, got {err1:?}"
    );
    assert!(
        matches!(
            err4,
            ArborError::InvalidFloat {
                context: "scores",
                index,
                ..
            } if index == bad_early
        ),
        "NT under LPT expected earliest bad row {bad_early}, got {err4:?}"
    );
}
