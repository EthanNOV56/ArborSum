//! Independent scalar & `2^p` coalition oracle suite for `arborsum_core::kernels::shap_simd`.
//!
//! Covers:
//! - **P0 Gap #1:** Direct independent scalar oracle + `Scalar == Avx2 == Avx512` differential
//!   verification for `shap_vec_outer_init` (`0`-ULP) and `shap_vec_contract_quad_add`
//!   (`0`-ULP for `NQ == 1`, `<= 1e-14` rel for FMA-fused `NQ >= 2`) across `(NQ, K)` tails
//!   (`NQ in {1,2,3,4,5,7,8,9,16}`, `K in {1,2,3,4,5,7,8,9,15}`), extreme scales
//!   (`1e-50..1e13` + subnormals), overflow-cancellation recovery (zero double-add), and
//!   non-finite / shape-mismatch `Err` paths.
//! - **P1 Gap #4:** Adversarial extreme leaf/value scales (`1e-50, 1e-9, 1.0, 1e8, 1e13`,
//!   `f64::MIN_POSITIVE`, subnormals) across `eval_linear_hot_tree_simd`,
//!   `eval_oblivious_linear_vec_simd`, `pd_*`, `eval_linear_hot_interactions_simd`,
//!   `shap_inter_propagate_ancestors`, and `finalize_interactions_matrix_simd` against
//!   independent pure-math & `O(2^p)` coalition enumeration oracles (ZERO shared helpers).
//!
//! Designed to execute cleanly under 3-mode Miri strict-provenance (`default`, `+avx2,+fma`,
//! `+avx512f,+avx512dq,+avx512vl`) with `#[cfg(miri)]` iteration gating.

use arborsum_core::kernels::{
    FixedGlSimdRule, KernelBackend, LIN_SIMD_FLAG_DEFAULT_LEFT, LIN_SIMD_FLAG_LEFT_Z_ZERO,
    LIN_SIMD_FLAG_RIGHT_Z_ZERO, LIN_SIMD_FLAG_STRICT_LT, LinearSimdNode, ObliviousLinearSimdView,
    ShapFeatureCond, eval_linear_hot_interactions_simd, eval_linear_hot_tree_simd,
    eval_oblivious_linear_vec_simd, finalize_interactions_matrix_simd, is_avx512_available,
    is_shap_avx2_fma_available, pd_accumulate_unwound_leaf_scalar, pd_accumulate_unwound_leaf_vec,
    pd_fused_leaf_weights, pd_poly_extend_cold, pd_poly_extend_hot, pd_poly_unwind_single,
    shap_inter_propagate_ancestors, shap_vec_contract_quad_add, shap_vec_outer_init,
};
use arborsum_core::{ArborError, Xoshiro256PlusPlus};

const ADVERSARIAL_SCALES: &[f64] = if cfg!(miri) {
    &[1e-50, 1.0, 1e13, f64::from_bits(1)]
} else {
    &[
        1e-50,
        1e-9,
        1.0,
        1e8,
        1e13,
        f64::MIN_POSITIVE,
        f64::from_bits(1) * 1024.0,
        f64::from_bits(1),
    ]
};

fn available_backends() -> Vec<KernelBackend> {
    let mut out = vec![KernelBackend::Scalar];
    if is_shap_avx2_fma_available() {
        out.push(KernelBackend::Avx2);
    }
    if is_avx512_available() {
        out.push(KernelBackend::Avx512);
    }
    out
}

#[inline]
fn rel_tol(scale_ref: f64, rel: f64) -> f64 {
    if scale_ref.abs() < f64::MIN_POSITIVE {
        // Subnormal inputs have < 53 bits of significand under IEEE-754 gradual underflow;
        // allow up to 64 subnormal ULPs across multi-level products while still checking
        // finite outputs and exact 0-ULP cross-ISA identity on non-FMA kernels.
        64.0 * f64::from_bits(1)
    } else {
        (rel * scale_ref.abs()).max(4.0 * f64::from_bits(1))
    }
}

fn factorial(n: usize) -> f64 {
    let mut acc = 1.0_f64;
    for i in 2..=n {
        acc *= i as f64;
    }
    acc
}

/// Independent Gauss-Legendre rule construction on `[0, 1]` (zero shared constants).
const fn make_gl_rule<const HALF: usize, const FULL: usize>(
    u_half: [f64; HALF],
    w_half: [f64; HALF],
) -> FixedGlSimdRule<FULL> {
    let mut u = [0.0_f64; FULL];
    let mut one_minus_u = [0.0_f64; FULL];
    let mut neg_inv_one_minus_u = [0.0_f64; FULL];
    let mut w = [0.0_f64; FULL];
    let mut i = 0usize;
    while i < HALF {
        let u_lo = u_half[i];
        let u_hi = 1.0 - u_lo;
        let wi = w_half[i];
        u[i] = u_lo;
        one_minus_u[i] = u_hi;
        neg_inv_one_minus_u[i] = -1.0 / u_hi;
        w[i] = wi;
        let m = FULL - 1 - i;
        u[m] = u_hi;
        one_minus_u[m] = u_lo;
        neg_inv_one_minus_u[m] = -1.0 / u_lo;
        w[m] = wi;
        i += 1;
    }
    FixedGlSimdRule {
        u,
        one_minus_u,
        neg_inv_one_minus_u,
        w,
    }
}

const ORACLE_GL_1: FixedGlSimdRule<1> = FixedGlSimdRule {
    u: [0.5],
    one_minus_u: [0.5],
    neg_inv_one_minus_u: [-2.0],
    w: [1.0],
};

const ORACLE_GL_2: FixedGlSimdRule<2> = make_gl_rule([0.211_324_865_405_187_1], [0.5]);

const ORACLE_GL_4: FixedGlSimdRule<4> = make_gl_rule(
    [0.069_431_844_202_973_71, 0.330_009_478_207_571_87],
    [0.173_927_422_568_726_92, 0.326_072_577_431_273_05],
);

const ORACLE_GL_8: FixedGlSimdRule<8> = make_gl_rule(
    [
        0.019_855_071_751_231_884,
        0.101_666_761_293_186_64,
        0.237_233_795_041_835_5,
        0.408_282_678_752_175_1,
    ],
    [
        0.050_614_268_145_188_13,
        0.111_190_517_226_687_24,
        0.156_853_322_938_943_64,
        0.181_341_891_689_181,
    ],
);

// ============================================================================
// P0 Gap #1: `shap_vec_outer_init` & `shap_vec_contract_quad_add` Oracles
// ============================================================================

#[test]
fn shap_vec_outer_init_independent_oracle_all_tails_and_scales() {
    let backends = available_backends();
    let mut rng = Xoshiro256PlusPlus::from_seed(0x007E_A110);

    let nq_list: &[usize] = if cfg!(miri) {
        &[1, 2, 3, 4, 7, 8, 9]
    } else {
        &[1, 2, 3, 4, 5, 7, 8, 9, 16]
    };
    let k_list: &[usize] = &[1, 2, 3, 4, 5, 7, 8, 9, 15];

    // 1. Exhaustive (NQ, K) tail grid: 0-ULP vs independent pure-scalar outer product AND across ISAs.
    for &nq in nq_list {
        for &k_dim in k_list {
            let p_scaled: Vec<f64> = (0..nq).map(|_| rng.next_f64() * 4.0 - 2.0).collect();
            let v_leaf: Vec<f64> = (0..k_dim).map(|_| rng.next_f64() * 6.0 - 3.0).collect();

            let mut oracle = vec![0.0_f64; nq * k_dim];
            for q in 0..nq {
                for k in 0..k_dim {
                    oracle[q * k_dim + k] = p_scaled[q] * v_leaf[k];
                }
            }

            // Include sentinel padding beyond `nq * k_dim` to prove strict provenance / no OOB writes.
            let sentinel = f64::from_bits(0xDEAD_BEEF_CAFE_0001);
            for &backend in &backends {
                let mut out = vec![sentinel; nq * k_dim + 8];
                shap_vec_outer_init(&p_scaled, &v_leaf, nq, k_dim, &mut out, backend);
                for idx in 0..nq * k_dim {
                    assert_eq!(
                        out[idx].to_bits(),
                        oracle[idx].to_bits(),
                        "shap_vec_outer_init 0-ULP mismatch nq={nq} k_dim={k_dim} backend={backend:?} idx={idx}"
                    );
                }
                for pad in 0..8 {
                    assert_eq!(
                        out[nq * k_dim + pad].to_bits(),
                        sentinel.to_bits(),
                        "sentinel overwritten at pad={pad} nq={nq} k_dim={k_dim} backend={backend:?}"
                    );
                }
            }
        }
    }

    // 2. Zero-dimension no-op safety.
    for &backend in &backends {
        let mut sentinel_buf = [42.0_f64; 4];
        shap_vec_outer_init(&[], &[1.0, 2.0], 0, 2, &mut sentinel_buf, backend);
        shap_vec_outer_init(&[1.0, 2.0], &[], 2, 0, &mut sentinel_buf, backend);
        assert_eq!(sentinel_buf, [42.0_f64; 4]);
    }

    // 3. Adversarial extreme scales (1e-50..1e13, subnormals, +-0.0).
    for &scale in ADVERSARIAL_SCALES {
        for &k_dim in &[1usize, 2, 3, 4, 7, 9, 15] {
            let nq = 5usize;
            let p_scaled = [1.0, -0.5, 0.0, -0.0, 0.25];
            let v_leaf: Vec<f64> = (0..k_dim)
                .map(|k| {
                    let sign = if k % 2 == 0 { 1.0 } else { -1.0 };
                    sign * scale * (1.0 + 0.125 * (k as f64))
                })
                .collect();
            let mut oracle = vec![0.0_f64; nq * k_dim];
            for q in 0..nq {
                for k in 0..k_dim {
                    oracle[q * k_dim + k] = p_scaled[q] * v_leaf[k];
                }
            }
            for &backend in &backends {
                let mut out = vec![0.0_f64; nq * k_dim];
                shap_vec_outer_init(&p_scaled, &v_leaf, nq, k_dim, &mut out, backend);
                for idx in 0..nq * k_dim {
                    assert_eq!(
                        out[idx].to_bits(),
                        oracle[idx].to_bits(),
                        "outer_init scale={scale:e} k_dim={k_dim} backend={backend:?} idx={idx}"
                    );
                }
            }
        }
    }
}

#[test]
fn shap_vec_contract_quad_add_oracle_tails_scales_overflow_and_err_paths() {
    let backends = available_backends();
    let mut rng = Xoshiro256PlusPlus::from_seed(0xC047_8AC7);

    let nq_list: &[usize] = if cfg!(miri) {
        &[1, 2, 3, 4, 7, 8, 9]
    } else {
        &[1, 2, 3, 4, 5, 7, 8, 9, 16]
    };
    let k_list: &[usize] = &[1, 2, 3, 4, 5, 7, 8, 9, 15];

    // 1. Exhaustive (NQ, K) tail grid with non-zero initial `phi_k` and trailing sentinel guard.
    let sentinel = f64::from_bits(0xDEAD_BEEF_CAFE_0002);
    for &nq in nq_list {
        for &k_dim in k_list {
            let delta: Vec<f64> = (0..nq).map(|_| rng.next_f64() * 2.0 - 1.0).collect();
            let b_qk: Vec<f64> = (0..nq * k_dim)
                .map(|_| rng.next_f64() * 4.0 - 2.0)
                .collect();
            let phi_init: Vec<f64> = (0..k_dim).map(|_| rng.next_f64() * 2.0 - 1.0).collect();

            // Pure independent scalar oracle (no FMA, exact mathematical definition).
            let mut oracle = phi_init.clone();
            let mut mag_bound = vec![0.0_f64; k_dim];
            for k in 0..k_dim {
                let mut sum = 0.0_f64;
                let mut abs_sum = phi_init[k].abs();
                for q in 0..nq {
                    let prod = delta[q] * b_qk[q * k_dim + k];
                    sum += prod;
                    abs_sum += prod.abs();
                }
                oracle[k] += sum;
                mag_bound[k] = abs_sum;
            }

            let mut scalar_res = phi_init.clone();
            shap_vec_contract_quad_add(
                &delta,
                &b_qk,
                nq,
                k_dim,
                &mut scalar_res,
                KernelBackend::Scalar,
            )
            .unwrap();

            for &backend in &backends {
                let mut phi = vec![sentinel; k_dim + 8];
                phi[..k_dim].copy_from_slice(&phi_init);
                shap_vec_contract_quad_add(&delta, &b_qk, nq, k_dim, &mut phi, backend).unwrap();

                for k in 0..k_dim {
                    if nq == 1 {
                        assert_eq!(
                            phi[k].to_bits(),
                            oracle[k].to_bits(),
                            "nq=1 must be 0-ULP k_dim={k_dim} backend={backend:?} k={k}"
                        );
                    } else {
                        let tol = rel_tol(mag_bound[k], 1e-14);
                        assert!(
                            (phi[k] - oracle[k]).abs() <= tol,
                            "oracle mismatch nq={nq} k_dim={k_dim} backend={backend:?} k={k}: got {}, oracle {}, tol={tol:e}",
                            phi[k],
                            oracle[k]
                        );
                        assert!(
                            (phi[k] - scalar_res[k]).abs() <= tol,
                            "ISA mismatch nq={nq} k_dim={k_dim} backend={backend:?} k={k}: got {}, scalar {}",
                            phi[k],
                            scalar_res[k]
                        );
                    }
                }
                for pad in 0..8 {
                    assert_eq!(
                        phi[k_dim + pad].to_bits(),
                        sentinel.to_bits(),
                        "sentinel overwritten nq={nq} k_dim={k_dim} backend={backend:?}"
                    );
                }
            }
        }
    }

    // 2. Adversarial extreme scales (1e-50..1e13, MIN_POSITIVE, subnormals).
    for &scale in ADVERSARIAL_SCALES {
        for &k_dim in &[1usize, 2, 3, 4, 7, 9, 15] {
            let nq = 7usize;
            let delta = [0.5, -0.25, 0.75, -0.125, 0.375, -0.5, 0.25];
            let mut b_qk = vec![0.0_f64; nq * k_dim];
            for q in 0..nq {
                for k in 0..k_dim {
                    let sign = if (q + k) % 2 == 0 { 1.0 } else { -1.0 };
                    b_qk[q * k_dim + k] = sign * scale * (1.0 + 0.0625 * ((q + k) as f64));
                }
            }
            let phi_init: Vec<f64> = (0..k_dim).map(|k| scale * (k as f64) * 0.1).collect();
            let mut oracle = phi_init.clone();
            let mut mag = vec![0.0_f64; k_dim];
            for k in 0..k_dim {
                let mut acc = 0.0_f64;
                let mut ab = phi_init[k].abs();
                for q in 0..nq {
                    let p = delta[q] * b_qk[q * k_dim + k];
                    acc += p;
                    ab += p.abs();
                }
                oracle[k] += acc;
                mag[k] = ab;
            }
            for &backend in &backends {
                let mut phi = phi_init.clone();
                shap_vec_contract_quad_add(&delta, &b_qk, nq, k_dim, &mut phi, backend).unwrap();
                for k in 0..k_dim {
                    assert!(phi[k].is_finite(), "non-finite at scale={scale:e}");
                    let tol = rel_tol(mag[k], 1e-14);
                    assert!(
                        (phi[k] - oracle[k]).abs() <= tol,
                        "scale={scale:e} k_dim={k_dim} backend={backend:?} k={k}: {} vs {}",
                        phi[k],
                        oracle[k]
                    );
                }
            }
        }
    }

    // 3. Overflow-cancellation cold fallback recovery: verify exact recovery AND zero double-adding
    //    of preceding/succeeding channels across ALL K specializations (1, 2, 3, 4, 5, 7, 8, 9, 15)
    //    and every failing-channel position (k=0, middle, SIMD-stripe boundary, tail k_dim-1),
    //    plus `nq = 65` (> 64 stack buffer, exercising the heap fallback path).
    let overflow_k_list: &[usize] = if cfg!(miri) {
        &[1, 2, 3, 4, 5, 7, 9, 15]
    } else {
        &[1, 2, 3, 4, 5, 7, 8, 9, 15]
    };
    for &k_dim in overflow_k_list {
        let mut bad_positions = vec![0usize, k_dim - 1];
        if k_dim > 2 {
            bad_positions.push(k_dim / 2);
        }
        if k_dim > 4 {
            bad_positions.push(4);
        }
        bad_positions.sort_unstable();
        bad_positions.dedup();

        for &bad_k in &bad_positions {
            let nq = 3usize;
            let delta = [f64::MAX, f64::MAX, 1.0];
            let mut b_qk = vec![0.0_f64; nq * k_dim];
            let phi_init: Vec<f64> = (0..k_dim).map(|k| 10.0 + (k as f64)).collect();
            let mut expected = phi_init.clone();
            for k in 0..k_dim {
                if k == bad_k {
                    // Triggers intermediate +inf + -inf = NaN on fast path; exact dot == 3.5 + k.
                    b_qk[k] = 2.0;
                    b_qk[k_dim + k] = -2.0;
                    b_qk[2 * k_dim + k] = 3.5 + (k as f64);
                    expected[k] += 3.5 + (k as f64);
                } else {
                    // Safe finite channels: `f64::MAX * 0 + f64::MAX * 0 + 1.0 * (k+1)`.
                    b_qk[k] = 0.0;
                    b_qk[k_dim + k] = 0.0;
                    b_qk[2 * k_dim + k] = (k + 1) as f64;
                    expected[k] += (k + 1) as f64;
                }
            }
            for &backend in &backends {
                let mut phi = phi_init.clone();
                shap_vec_contract_quad_add(&delta, &b_qk, nq, k_dim, &mut phi, backend).unwrap();
                for k in 0..k_dim {
                    assert_eq!(
                        phi[k].to_bits(),
                        expected[k].to_bits(),
                        "overflow retry mismatch (possible double-add!) k_dim={k_dim} bad_k={bad_k} backend={backend:?} k={k}: got {}, expected {}",
                        phi[k],
                        expected[k]
                    );
                }
            }
        }
    }

    // Heap-fallback path (`nq = 65 > 64`) on overflow recovery:
    {
        let nq = 65usize;
        let k_dim = 5usize;
        let mut delta = vec![0.0_f64; nq];
        delta[0] = f64::MAX;
        delta[1] = f64::MAX;
        delta[64] = 1.0;
        let mut b_qk = vec![0.0_f64; nq * k_dim];
        for k in 0..k_dim {
            if k == 3 {
                b_qk[k] = 2.0;
                b_qk[k_dim + k] = -2.0;
            }
            b_qk[64 * k_dim + k] = (k as f64) + 1.25;
        }
        for &backend in &backends {
            let mut phi = vec![5.0_f64; k_dim];
            shap_vec_contract_quad_add(&delta, &b_qk, nq, k_dim, &mut phi, backend).unwrap();
            for (k, &v) in phi.iter().enumerate() {
                assert_eq!(v.to_bits(), (5.0 + (k as f64) + 1.25).to_bits());
            }
        }
    }

    // 4. Non-finite & unrecoverable overflow `Err` paths across all backends & K tails.
    for &k_dim in &[1usize, 2, 3, 4, 5, 7, 9] {
        let nq = 3usize;
        for &bad_val in &[f64::NAN, f64::INFINITY, f64::NEG_INFINITY] {
            // (a) Non-finite in `delta` (first and last position):
            for &bad_q in &[0usize, nq - 1] {
                let mut delta = vec![1.0_f64; nq];
                delta[bad_q] = bad_val;
                let b_qk = vec![1.0_f64; nq * k_dim];
                for &backend in &backends {
                    let mut phi = vec![7.0_f64; k_dim];
                    let err =
                        shap_vec_contract_quad_add(&delta, &b_qk, nq, k_dim, &mut phi, backend);
                    assert!(
                        matches!(err, Err(ArborError::InvalidFloat { index, .. }) if index == bad_q),
                        "expected InvalidFloat at delta[{bad_q}]={bad_val} k_dim={k_dim} backend={backend:?}, got {err:?}"
                    );
                    // Because channel 0 fails immediately, `phi` is completely untouched!
                    assert_eq!(phi, vec![7.0_f64; k_dim]);
                }
            }

            // (b) Non-finite in `b_qk` at channel 0 and tail channel `k_dim - 1`:
            for &bad_k in &[0usize, k_dim - 1] {
                let delta = [1.0, 0.0, -1.0]; // includes 0.0 * inf -> NaN!
                let mut b_qk = vec![1.0_f64; nq * k_dim];
                b_qk[k_dim + bad_k] = bad_val; // q = 1
                for &backend in &backends {
                    let mut phi = vec![3.0_f64; k_dim];
                    let err =
                        shap_vec_contract_quad_add(&delta, &b_qk, nq, k_dim, &mut phi, backend);
                    assert!(
                        matches!(err, Err(ArborError::InvalidFloat { index: 1, .. })),
                        "expected InvalidFloat at b_qk[q=1,k={bad_k}]={bad_val} k_dim={k_dim} backend={backend:?}, got {err:?}"
                    );
                    if bad_k == 0 {
                        assert_eq!(phi, vec![3.0_f64; k_dim]);
                    }
                }
            }
        }

        // (c) True unrecoverable overflow (`f64::MAX * 2.0 + f64::MAX * 2.0`): must return `Err`.
        {
            let delta = [f64::MAX, f64::MAX];
            let mut b_qk = vec![0.0_f64; 2 * k_dim];
            b_qk[k_dim - 1] = 2.0;
            b_qk[k_dim + k_dim - 1] = 2.0;
            for &backend in &backends {
                let mut phi = vec![1.0_f64; k_dim];
                let res = shap_vec_contract_quad_add(&delta, &b_qk, 2, k_dim, &mut phi, backend);
                assert!(
                    res.is_err(),
                    "true overflow must fail closed for k_dim={k_dim} backend={backend:?}, got {res:?}"
                );
            }
        }

        // (d) `nq == 1` non-finite and overflow rejection:
        {
            for &backend in &backends {
                let mut phi = vec![2.0_f64; k_dim];
                let mut b_nan = vec![1.0_f64; k_dim];
                b_nan[k_dim - 1] = f64::NAN;
                assert!(matches!(
                    shap_vec_contract_quad_add(&[1.0], &b_nan, 1, k_dim, &mut phi, backend),
                    Err(ArborError::InvalidFloat { .. })
                ));

                let mut phi2 = vec![2.0_f64; k_dim];
                assert!(matches!(
                    shap_vec_contract_quad_add(
                        &[f64::INFINITY],
                        &vec![0.0; k_dim],
                        1,
                        k_dim,
                        &mut phi2,
                        backend
                    ),
                    Err(ArborError::InvalidFloat { .. })
                ));
                assert_eq!(phi2, vec![2.0_f64; k_dim]);
            }
        }
    }

    // 5. Fail-closed `ShapeMismatch` errors leave `phi_k` bit-for-bit untouched.
    for &backend in &backends {
        let mut phi = vec![11.0_f64, 22.0, 33.0];
        let orig = phi.clone();
        assert!(matches!(
            shap_vec_contract_quad_add(&[1.0], &[1.0; 6], 2, 3, &mut phi, backend),
            Err(ArborError::ShapeMismatch { .. })
        ));
        assert_eq!(phi, orig);
        assert!(matches!(
            shap_vec_contract_quad_add(&[1.0, 2.0], &[1.0; 5], 2, 3, &mut phi, backend),
            Err(ArborError::ShapeMismatch { .. })
        ));
        assert_eq!(phi, orig);
        let mut short_phi = vec![9.0_f64, 8.0];
        assert!(matches!(
            shap_vec_contract_quad_add(&[1.0, 2.0], &[1.0; 6], 2, 3, &mut short_phi, backend),
            Err(ArborError::ShapeMismatch { .. })
        ));
        assert_eq!(short_phi, vec![9.0_f64, 8.0]);
    }
}

// ============================================================================
// P1 Gap #4: Adversarial Extreme Leaf Scales Across All `shap_simd` Kernels
// ============================================================================

/// Standalone independent `O(2^p)` coalition oracle for a pure-numerical `LinearSimdNode<NQ>` tree.
fn oracle_2p_hot_tree<const NQ: usize>(
    nodes: &[LinearSimdNode<NQ>],
    x_global: &[f64],
) -> (f64, Vec<f64>, Vec<f64>) {
    let p = x_global.len();
    assert!(p <= 8);
    let n_masks = 1usize << p;

    fn eval_coalition<const NQ: usize>(
        nodes: &[LinearSimdNode<NQ>],
        x: &[f64],
        mask: usize,
        id: usize,
    ) -> f64 {
        let n = &nodes[id];
        let f = n.feature as usize;
        let eval_child = |dir: usize| -> f64 {
            if n.child[dir] == u32::MAX {
                n.leaf_val[dir]
            } else {
                eval_coalition(nodes, x, mask, n.child[dir] as usize)
            }
        };
        if ((mask >> f) & 1) != 0 {
            let go_left = if x[f].is_nan() {
                (n.flags & LIN_SIMD_FLAG_DEFAULT_LEFT) != 0
            } else if (n.flags & LIN_SIMD_FLAG_STRICT_LT) != 0 {
                x[f] < n.threshold
            } else {
                x[f] <= n.threshold
            };
            eval_child(usize::from(!go_left))
        } else {
            n.r_child[0] * eval_child(0) + n.r_child[1] * eval_child(1)
        }
    }

    let mut v = vec![0.0_f64; n_masks];
    for (mask, slot) in v.iter_mut().enumerate() {
        *slot = eval_coalition(nodes, x_global, mask, 0);
    }
    let bias = v[0];
    let fact_p = factorial(p);
    let fact_pm1 = if p >= 1 { factorial(p - 1) } else { 1.0 };

    let mut phi = vec![0.0_f64; p];
    for (i, slot) in phi.iter_mut().enumerate() {
        let bi = 1usize << i;
        let mut sum = 0.0_f64;
        for mask in 0..n_masks {
            if (mask & bi) == 0 {
                let s = mask.count_ones() as usize;
                let w = factorial(s) * factorial(p - 1 - s) / fact_p;
                sum += w * (v[mask | bi] - v[mask]);
            }
        }
        *slot = sum;
    }

    let mut inter = vec![0.0_f64; p * p];
    for i in 0..p {
        let mut off = 0.0_f64;
        for j in 0..p {
            if i == j {
                continue;
            }
            let bi = 1usize << i;
            let bj = 1usize << j;
            let mut sum = 0.0_f64;
            for mask in 0..n_masks {
                if (mask & (bi | bj)) == 0 {
                    let s = mask.count_ones() as usize;
                    let w = factorial(s) * factorial(p - 2 - s) / (2.0 * fact_pm1);
                    let d = v[mask | bi | bj] - v[mask | bi] - v[mask | bj] + v[mask];
                    sum += w * d;
                }
            }
            inter[i * p + j] = sum;
            off += sum;
        }
        inter[i * p + i] = phi[i] - off;
    }
    (bias, phi, inter)
}

struct SyntheticHotTree<const NQ: usize> {
    nodes: Vec<LinearSimdNode<NQ>>,
    subtree_mask: Vec<u64>,
    rep_cold_quad: Vec<f64>,
    self_nested_mask: u64,
    local_to_global: Vec<u32>,
}

fn build_scaled_hot_tree<const NQ: usize>(
    depth: usize,
    n_active: usize,
    rule: &FixedGlSimdRule<NQ>,
    seed: u64,
    leaf_scale: f64,
) -> SyntheticHotTree<NQ> {
    let mut rng = Xoshiro256PlusPlus::from_seed(seed);
    #[derive(Clone)]
    struct RawNode {
        feat: u32,
        lf: u16,
        thr: f64,
        strict_lt: bool,
        default_left: bool,
        r_l: f64,
        r_r: f64,
        child_l: u32,
        child_r: u32,
        leaf_l: f64,
        leaf_r: f64,
    }
    let local_to_global: Vec<u32> = (0..n_active as u32).collect();
    let mut raw: Vec<RawNode> = Vec::new();

    #[allow(clippy::too_many_arguments)]
    fn build_rec(
        lvl: usize,
        max_depth: usize,
        n_active: usize,
        rng: &mut Xoshiro256PlusPlus,
        leaf_scale: f64,
        raw: &mut Vec<RawNode>,
    ) -> u32 {
        let id = raw.len() as u32;
        let lf = ((rng.next_u64() as usize) % n_active) as u16;
        let thr = rng.next_f64() * 2.0 - 1.0;
        let strict_lt = (rng.next_u64() & 1) != 0;
        let default_left = (rng.next_u64() & 1) != 0;
        let r_l = if rng.next_u64().is_multiple_of(9) {
            0.0
        } else {
            0.2 + 0.6 * rng.next_f64()
        };
        let r_r = 1.0 - r_l;
        let leaf_l = (rng.next_f64() * 3.0 - 1.5) * leaf_scale;
        let leaf_r = (rng.next_f64() * 3.0 - 1.5) * leaf_scale;
        raw.push(RawNode {
            feat: u32::from(lf),
            lf,
            thr,
            strict_lt,
            default_left,
            r_l,
            r_r,
            child_l: u32::MAX,
            child_r: u32::MAX,
            leaf_l,
            leaf_r,
        });
        if lvl + 1 < max_depth {
            let expand_both = lvl < 2;
            let go_l = expand_both || (rng.next_u64() & 1) == 0;
            let go_r = expand_both || !go_l;
            if go_l {
                let cl = build_rec(lvl + 1, max_depth, n_active, rng, leaf_scale, raw);
                raw[id as usize].child_l = cl;
            }
            if go_r {
                let cr = build_rec(lvl + 1, max_depth, n_active, rng, leaf_scale, raw);
                raw[id as usize].child_r = cr;
            }
        }
        id
    }

    let _ = build_rec(0, depth, n_active, &mut rng, leaf_scale, &mut raw);
    let n_int = raw.len();
    let mut nodes = vec![
        LinearSimdNode::<NQ> {
            threshold: 0.0,
            r_child: [0.0; 2],
            leaf_val: [0.0; 2],
            hot_p_mult: [[0.0; NQ]; 2],
            hot_delta: [[0.0; NQ]; 2],
            child: [u32::MAX; 2],
            feature: 0,
            rep_offset: u32::MAX,
            local_feat: 0,
            flags: 0,
        };
        n_int
    ];
    let mut rep_cold_quad = Vec::new();
    let mut feat_z = vec![1.0_f64; n_active];

    fn fill<const NQ: usize>(
        id: usize,
        raw: &[RawNode],
        rule: &FixedGlSimdRule<NQ>,
        feat_z: &mut [f64],
        nodes: &mut [LinearSimdNode<NQ>],
        rep_cold_quad: &mut Vec<f64>,
    ) {
        let rn = &raw[id];
        let lf = usize::from(rn.lf);
        let saved_z = feat_z[lf];
        let mut rep_off = u32::MAX;
        if saved_z != 1.0 {
            rep_off = rep_cold_quad.len() as u32;
            rep_cold_quad.push(saved_z);
            for q in 0..NQ {
                let gp = rule.one_minus_u[q] * saved_z + rule.u[q];
                rep_cold_quad.push(rule.one_minus_u[q] / gp);
            }
            for q in 0..NQ {
                let gp = rule.one_minus_u[q] * saved_z + rule.u[q];
                rep_cold_quad.push(-1.0 / (rule.one_minus_u[q] * gp));
            }
        }
        let mut flags = 0u8;
        if rn.default_left {
            flags |= LIN_SIMD_FLAG_DEFAULT_LEFT;
        }
        if rn.strict_lt {
            flags |= LIN_SIMD_FLAG_STRICT_LT;
        }
        let zs = [rn.r_l, rn.r_r];
        let mut hot_p_mult = [[0.0_f64; NQ]; 2];
        let mut hot_delta = [[0.0_f64; NQ]; 2];
        for (dir, &z_e) in zs.iter().enumerate() {
            let z_new = saved_z * z_e;
            if z_new == 0.0 {
                flags |= if dir == 0 {
                    LIN_SIMD_FLAG_LEFT_Z_ZERO
                } else {
                    LIN_SIMD_FLAG_RIGHT_Z_ZERO
                };
            }
            if saved_z == 1.0 {
                for q in 0..NQ {
                    let gn = rule.one_minus_u[q] * z_e + rule.u[q];
                    hot_p_mult[dir][q] = gn;
                    hot_delta[dir][q] = (1.0 - z_e) / gn;
                }
            } else {
                let num = saved_z * (1.0 - z_e);
                for q in 0..NQ {
                    let gp = rule.one_minus_u[q] * saved_z + rule.u[q];
                    let gn = rule.one_minus_u[q] * z_new + rule.u[q];
                    hot_p_mult[dir][q] = gn / gp;
                    hot_delta[dir][q] = num / (gn * gp);
                }
            }
        }
        nodes[id] = LinearSimdNode {
            threshold: rn.thr,
            r_child: zs,
            leaf_val: [rn.leaf_l, rn.leaf_r],
            hot_p_mult,
            hot_delta,
            child: [rn.child_l, rn.child_r],
            feature: rn.feat,
            rep_offset: rep_off,
            local_feat: rn.lf,
            flags,
        };
        if rn.child_l != u32::MAX {
            feat_z[lf] = saved_z * rn.r_l;
            fill(rn.child_l as usize, raw, rule, feat_z, nodes, rep_cold_quad);
            feat_z[lf] = saved_z;
        }
        if rn.child_r != u32::MAX {
            feat_z[lf] = saved_z * rn.r_r;
            fill(rn.child_r as usize, raw, rule, feat_z, nodes, rep_cold_quad);
            feat_z[lf] = saved_z;
        }
    }

    fill(0, &raw, rule, &mut feat_z, &mut nodes, &mut rep_cold_quad);

    let mut subtree_mask = vec![0u64; n_int];
    let mut self_nested_mask = 0u64;
    for id in (0..n_int).rev() {
        let mut u = 0u64;
        if nodes[id].child[0] != u32::MAX {
            u |= subtree_mask[nodes[id].child[0] as usize];
        }
        if nodes[id].child[1] != u32::MAX {
            u |= subtree_mask[nodes[id].child[1] as usize];
        }
        let bit = 1u64 << nodes[id].local_feat;
        if (u & bit) != 0 {
            self_nested_mask |= bit;
        }
        subtree_mask[id] = bit | u;
    }

    SyntheticHotTree {
        nodes,
        subtree_mask,
        rep_cold_quad,
        self_nested_mask,
        local_to_global,
    }
}

#[test]
fn hot_tree_and_interactions_adversarial_extreme_scales() {
    let backends = available_backends();

    fn check_scale_nq<const NQ: usize>(
        depth: usize,
        rule: &FixedGlSimdRule<NQ>,
        backends: &[KernelBackend],
        seed: u64,
    ) {
        let p = 5usize;
        let n_active = 4usize; // feature 4 is dummy
        let active_feats: [u32; 4] = [0, 1, 2, 3];
        let row = [-0.3, 0.45, f64::NAN, -0.7, 99.0];

        for &scale in ADVERSARIAL_SCALES {
            let tree = build_scaled_hot_tree::<NQ>(depth, n_active, rule, seed, scale);
            let (bias, oracle_phi, oracle_inter) = oracle_2p_hot_tree(&tree.nodes, &row);
            let tol = rel_tol(scale.max(bias.abs()), 1e-11);

            // 1. `eval_linear_hot_tree_simd`: 0-ULP across ISAs + 2^p oracle match.
            let mut ref_phi = vec![0.0_f64; p];
            eval_linear_hot_tree_simd::<NQ>(
                &tree.nodes,
                &tree.rep_cold_quad,
                tree.self_nested_mask,
                rule,
                &row[..n_active],
                false,
                &mut ref_phi,
                KernelBackend::Scalar,
            );
            for i in 0..p {
                assert!(ref_phi[i].is_finite());
                assert!(
                    (ref_phi[i] - oracle_phi[i]).abs() <= tol,
                    "hot tree NQ={NQ} scale={scale:e} i={i}: {} vs {}",
                    ref_phi[i],
                    oracle_phi[i]
                );
            }
            assert_eq!(ref_phi[p - 1].to_bits(), 0);
            for &backend in backends {
                let mut got = vec![0.0_f64; p];
                eval_linear_hot_tree_simd::<NQ>(
                    &tree.nodes,
                    &tree.rep_cold_quad,
                    tree.self_nested_mask,
                    rule,
                    &row[..n_active],
                    false,
                    &mut got,
                    backend,
                );
                for i in 0..p {
                    assert_eq!(
                        got[i].to_bits(),
                        ref_phi[i].to_bits(),
                        "hot tree 0-ULP mismatch NQ={NQ} scale={scale:e} backend={backend:?} i={i}"
                    );
                }
            }

            // 2. `eval_linear_hot_interactions_simd` + `finalize_interactions_matrix_simd`:
            //    0-ULP pre-finalize across ISAs, bit-exact symmetry, exact +0.0 dummy, 2^p parity.
            let n_int = tree.nodes.len();
            let mut ref_main = vec![0.0_f64; p];
            let mut ref_raw_out = vec![0.0_f64; p * p];
            {
                let mut hdc = vec![0u8; n_int];
                let mut foc = vec![0u64; n_int];
                let mut pc = vec![0.0_f64; n_int * NQ];
                eval_linear_hot_interactions_simd::<NQ>(
                    &tree.nodes,
                    &tree.subtree_mask,
                    &tree.rep_cold_quad,
                    tree.self_nested_mask,
                    &tree.local_to_global,
                    rule,
                    &row[..n_active],
                    p,
                    &mut hdc,
                    &mut foc,
                    &mut pc,
                    &mut ref_main,
                    &mut ref_raw_out,
                    KernelBackend::Scalar,
                );
            }
            for &backend in backends {
                let mut hdc = vec![0u8; n_int];
                let mut foc = vec![0u64; n_int];
                let mut pc = vec![0.0_f64; n_int * NQ];
                let mut main_k = vec![0.0_f64; p];
                let mut out_k = vec![0.0_f64; p * p];
                eval_linear_hot_interactions_simd::<NQ>(
                    &tree.nodes,
                    &tree.subtree_mask,
                    &tree.rep_cold_quad,
                    tree.self_nested_mask,
                    &tree.local_to_global,
                    rule,
                    &row[..n_active],
                    p,
                    &mut hdc,
                    &mut foc,
                    &mut pc,
                    &mut main_k,
                    &mut out_k,
                    backend,
                );
                for idx in 0..p {
                    assert_eq!(
                        main_k[idx].to_bits(),
                        ref_main[idx].to_bits(),
                        "hot inter main 0-ULP mismatch NQ={NQ} scale={scale:e} backend={backend:?}"
                    );
                }
                for idx in 0..p * p {
                    assert_eq!(
                        out_k[idx].to_bits(),
                        ref_raw_out[idx].to_bits(),
                        "hot inter raw out 0-ULP mismatch NQ={NQ} scale={scale:e} backend={backend:?}"
                    );
                }
                finalize_interactions_matrix_simd(&active_feats, p, &main_k, &mut out_k, backend);
                for i in 0..p {
                    for j in 0..p {
                        assert!(out_k[i * p + j].is_finite());
                        assert_eq!(
                            out_k[i * p + j].to_bits(),
                            out_k[j * p + i].to_bits(),
                            "bit-exact symmetry violated NQ={NQ} scale={scale:e} backend={backend:?}"
                        );
                        if i == p - 1 || j == p - 1 {
                            assert_eq!(out_k[i * p + j].to_bits(), 0);
                        }
                        assert!(
                            (out_k[i * p + j] - oracle_inter[i * p + j]).abs() <= tol,
                            "inter vs 2^p NQ={NQ} scale={scale:e} ({i},{j}): {} vs {}",
                            out_k[i * p + j],
                            oracle_inter[i * p + j]
                        );
                    }
                }
            }
        }
    }

    if cfg!(miri) {
        check_scale_nq::<4>(5, &ORACLE_GL_4, &backends, 0xE404);
        check_scale_nq::<8>(7, &ORACLE_GL_8, &backends, 0xE808);
    } else {
        check_scale_nq::<1>(2, &ORACLE_GL_1, &backends, 0xE101);
        check_scale_nq::<2>(4, &ORACLE_GL_2, &backends, 0xE202);
        check_scale_nq::<4>(6, &ORACLE_GL_4, &backends, 0xE404);
        check_scale_nq::<8>(8, &ORACLE_GL_8, &backends, 0xE808);
    }
}

#[test]
fn oblivious_vec_adversarial_extreme_scales_and_2p_oracle() {
    let backends = available_backends();
    let mut rng = Xoshiro256PlusPlus::from_seed(0x0B1E_CA1E);

    let depths: &[usize] = if cfg!(miri) { &[3] } else { &[2, 3, 5] };
    let ks: &[usize] = if cfg!(miri) {
        &[3, 7]
    } else {
        &[2, 3, 4, 7, 9]
    };

    for &depth in depths {
        let nq = match depth {
            0..=2 => 1,
            3..=4 => 2,
            5..=8 => 4,
            _ => 8,
        };
        let (gl_u, gl_omu): (&[f64], &[f64]) = match nq {
            1 => (&ORACLE_GL_1.u, &ORACLE_GL_1.one_minus_u),
            2 => (&ORACLE_GL_2.u, &ORACLE_GL_2.one_minus_u),
            4 => (&ORACLE_GL_4.u, &ORACLE_GL_4.one_minus_u),
            _ => (&ORACLE_GL_8.u, &ORACLE_GL_8.one_minus_u),
        };
        let num_leaves = 1usize << depth;
        let num_internal = num_leaves - 1;
        let u_t = 3usize;
        let level_local_feat: Vec<u32> = (0..depth)
            .map(|lvl| if lvl == 2 { 0 } else { (lvl % u_t) as u32 })
            .collect();

        let mut cover = vec![0.0_f64; num_internal + num_leaves];
        for l in 0..num_leaves {
            cover[num_internal + l] = if l % 4 == 1 && l + 1 < num_leaves {
                0.0
            } else {
                1.0 + 8.0 * rng.next_f64()
            };
        }
        let mut r_left = vec![0.0_f64; num_internal];
        let mut r_right = vec![0.0_f64; num_internal];
        for u in (0..num_internal).rev() {
            let ct = cover[2 * u + 1] + cover[2 * u + 2];
            cover[u] = ct;
            if ct > 0.0 {
                r_left[u] = cover[2 * u + 1] / ct;
                r_right[u] = cover[2 * u + 2] / ct;
            } else {
                r_left[u] = 0.5;
                r_right[u] = 0.5;
            }
        }

        let mut node_flags = vec![0u8; num_internal];
        let mut hot_quad = vec![0.0_f64; num_internal * 4 * nq];
        let mut rep_offset = vec![u32::MAX; num_internal];
        let mut rep_cold_quad = Vec::new();
        let mut feat_z = [1.0_f64; 16];
        #[allow(clippy::too_many_arguments)]
        fn fill_ov(
            u: usize,
            lvl: usize,
            depth: usize,
            nq: usize,
            gl_u: &[f64],
            gl_omu: &[f64],
            llf: &[u32],
            r_left: &[f64],
            r_right: &[f64],
            feat_z: &mut [f64; 16],
            node_flags: &mut [u8],
            hot_quad: &mut [f64],
            rep_offset: &mut [u32],
            rep_cold_quad: &mut Vec<f64>,
        ) {
            let lf = llf[lvl] as usize;
            let saved_z = feat_z[lf];
            if saved_z != 1.0 {
                rep_offset[u] = rep_cold_quad.len() as u32;
                rep_cold_quad.push(saved_z);
                for q in 0..nq {
                    let gp = gl_omu[q] * saved_z + gl_u[q];
                    rep_cold_quad.push(gl_omu[q] / gp);
                }
                for q in 0..nq {
                    let gp = gl_omu[q] * saved_z + gl_u[q];
                    rep_cold_quad.push(-1.0 / (gl_omu[q] * gp));
                }
            }
            for (dir, &ze) in [r_left[u], r_right[u]].iter().enumerate() {
                let zn = saved_z * ze;
                if zn == 0.0 {
                    node_flags[u] |= 1u8 << dir;
                }
                let base = (u * 2 + dir) * (2 * nq);
                if saved_z == 1.0 {
                    for q in 0..nq {
                        let gn = gl_omu[q] * ze + gl_u[q];
                        hot_quad[base + q] = gn;
                        hot_quad[base + nq + q] = (1.0 - ze) / gn;
                    }
                } else {
                    let num = saved_z * (1.0 - ze);
                    for q in 0..nq {
                        let gp = gl_omu[q] * saved_z + gl_u[q];
                        let gn = gl_omu[q] * zn + gl_u[q];
                        hot_quad[base + q] = gn / gp;
                        hot_quad[base + nq + q] = num / (gn * gp);
                    }
                }
            }
            if lvl + 1 < depth {
                feat_z[lf] = saved_z * r_left[u];
                fill_ov(
                    2 * u + 1,
                    lvl + 1,
                    depth,
                    nq,
                    gl_u,
                    gl_omu,
                    llf,
                    r_left,
                    r_right,
                    feat_z,
                    node_flags,
                    hot_quad,
                    rep_offset,
                    rep_cold_quad,
                );
                feat_z[lf] = saved_z * r_right[u];
                fill_ov(
                    2 * u + 2,
                    lvl + 1,
                    depth,
                    nq,
                    gl_u,
                    gl_omu,
                    llf,
                    r_left,
                    r_right,
                    feat_z,
                    node_flags,
                    hot_quad,
                    rep_offset,
                    rep_cold_quad,
                );
                feat_z[lf] = saved_z;
            }
        }
        fill_ov(
            0,
            0,
            depth,
            nq,
            gl_u,
            gl_omu,
            &level_local_feat,
            &r_left,
            &r_right,
            &mut feat_z,
            &mut node_flags,
            &mut hot_quad,
            &mut rep_offset,
            &mut rep_cold_quad,
        );

        let mut level_go_left = [false; 16];
        for (i, slot) in level_go_left.iter_mut().take(depth).enumerate() {
            *slot = i % 2 == 0;
        }

        for &scale in ADVERSARIAL_SCALES {
            for &k_dim in ks {
                let leaf_values: Vec<f64> = (0..num_leaves * k_dim)
                    .map(|idx| {
                        let sign = if idx % 3 == 0 { -1.0 } else { 1.0 };
                        sign * scale * (0.5 + 0.25 * ((idx % 7) as f64))
                    })
                    .collect();
                let view = ObliviousLinearSimdView {
                    depth,
                    level_local_feat: &level_local_feat,
                    leaf_values: &leaf_values,
                    r_left: &r_left,
                    r_right: &r_right,
                    node_flags: &node_flags,
                    hot_quad: &hot_quad,
                    rep_offset: &rep_offset,
                    rep_cold_quad: &rep_cold_quad,
                };

                // Independent 2^{u_t} coalition enumeration oracle:
                let n_masks = 1usize << u_t;
                let mut v_coal = vec![0.0_f64; n_masks * k_dim];
                #[allow(clippy::too_many_arguments)]
                fn eval_ov_coal(
                    depth: usize,
                    num_internal: usize,
                    llf: &[u32],
                    go_l: &[bool; 16],
                    rl: &[f64],
                    rr: &[f64],
                    leaves: &[f64],
                    k_dim: usize,
                    mask: usize,
                    lvl: usize,
                    u: usize,
                    out: &mut [f64],
                ) {
                    if lvl == depth {
                        let lid = u - num_internal;
                        out.copy_from_slice(&leaves[lid * k_dim..(lid + 1) * k_dim]);
                        return;
                    }
                    let f = llf[lvl] as usize;
                    if ((mask >> f) & 1) != 0 {
                        let cu = if go_l[lvl] { 2 * u + 1 } else { 2 * u + 2 };
                        eval_ov_coal(
                            depth,
                            num_internal,
                            llf,
                            go_l,
                            rl,
                            rr,
                            leaves,
                            k_dim,
                            mask,
                            lvl + 1,
                            cu,
                            out,
                        );
                    } else {
                        let mut lv = vec![0.0_f64; k_dim];
                        let mut rv = vec![0.0_f64; k_dim];
                        eval_ov_coal(
                            depth,
                            num_internal,
                            llf,
                            go_l,
                            rl,
                            rr,
                            leaves,
                            k_dim,
                            mask,
                            lvl + 1,
                            2 * u + 1,
                            &mut lv,
                        );
                        eval_ov_coal(
                            depth,
                            num_internal,
                            llf,
                            go_l,
                            rl,
                            rr,
                            leaves,
                            k_dim,
                            mask,
                            lvl + 1,
                            2 * u + 2,
                            &mut rv,
                        );
                        for k in 0..k_dim {
                            out[k] = rl[u] * lv[k] + rr[u] * rv[k];
                        }
                    }
                }
                for mask in 0..n_masks {
                    eval_ov_coal(
                        depth,
                        num_internal,
                        &level_local_feat,
                        &level_go_left,
                        &r_left,
                        &r_right,
                        &leaf_values,
                        k_dim,
                        mask,
                        0,
                        0,
                        &mut v_coal[mask * k_dim..(mask + 1) * k_dim],
                    );
                }
                let fact_u = factorial(u_t);
                let mut oracle_phi = vec![0.0_f64; u_t * k_dim];
                for i in 0..u_t {
                    let bi = 1usize << i;
                    for mask in 0..n_masks {
                        if (mask & bi) == 0 {
                            let s = mask.count_ones() as usize;
                            let w = factorial(s) * factorial(u_t - 1 - s) / fact_u;
                            for k in 0..k_dim {
                                oracle_phi[i * k_dim + k] += w
                                    * (v_coal[(mask | bi) * k_dim + k] - v_coal[mask * k_dim + k]);
                            }
                        }
                    }
                }

                let mut b_scratch = vec![0.0_f64; (depth + 2) * nq * k_dim];
                let mut scalar_phi = vec![0.0_f64; u_t * k_dim];
                eval_oblivious_linear_vec_simd(
                    &view,
                    k_dim,
                    &level_go_left,
                    ShapFeatureCond::None,
                    &mut b_scratch,
                    &mut scalar_phi,
                    KernelBackend::Scalar,
                )
                .unwrap();

                let tol_2p = rel_tol(scale, 1e-11);
                let tol_isa = rel_tol(scale, 1e-13);
                for &backend in &backends {
                    let mut got = vec![0.0_f64; u_t * k_dim];
                    eval_oblivious_linear_vec_simd(
                        &view,
                        k_dim,
                        &level_go_left,
                        ShapFeatureCond::None,
                        &mut b_scratch,
                        &mut got,
                        backend,
                    )
                    .unwrap();
                    for idx in 0..u_t * k_dim {
                        assert!(got[idx].is_finite());
                        assert!(
                            (got[idx] - oracle_phi[idx]).abs() <= tol_2p,
                            "oblivious VL depth={depth} K={k_dim} scale={scale:e} backend={backend:?} idx={idx}: {} vs {}",
                            got[idx],
                            oracle_phi[idx]
                        );
                        assert!(
                            (got[idx] - scalar_phi[idx]).abs() <= tol_isa,
                            "oblivious VL ISA diff depth={depth} K={k_dim} scale={scale:e} backend={backend:?} idx={idx}"
                        );
                    }
                }
            }
        }
    }
}

#[test]
fn pd_primitives_and_interaction_helpers_adversarial_extreme_scales() {
    let backends = available_backends();
    let mut rng = Xoshiro256PlusPlus::from_seed(0x9D5C_A1E0);

    let m_list: &[usize] = if cfg!(miri) {
        &[4, 9]
    } else {
        &[1, 4, 8, 9, 13]
    };
    let k_list: &[usize] = if cfg!(miri) {
        &[3, 7]
    } else {
        &[2, 3, 4, 7, 9]
    };

    // 1. All 6 `pd_*` primitives under extreme scales `1e-50..1e13` + subnormals against independent pure math.
    for &scale in ADVERSARIAL_SCALES {
        for &m in m_list {
            let c_in: Vec<f64> = (0..=m)
                .map(|i| (if i % 2 == 0 { 1.0 } else { -0.75 }) * (0.2 + 0.1 * (i as f64)))
                .collect();
            let w_next: Vec<f64> = (0..=m).map(|i| (0.1 + 0.05 * (i as f64)) * scale).collect();
            let z_e = 0.37_f64;
            let a = 1.25_f64;
            let b = -0.625_f64;

            // Independent pure-math polynomial & unwind oracles:
            let mut oracle_hot = vec![0.0_f64; m + 2];
            oracle_hot[0] = z_e * c_in[0];
            for i in 1..=m {
                oracle_hot[i] = z_e * c_in[i] + c_in[i - 1];
            }
            oracle_hot[m + 1] = c_in[m];

            let mut oracle_cold = vec![0.0_f64; m + 2];
            for i in 0..=m {
                oracle_cold[i] = z_e * c_in[i];
            }
            oracle_cold[m + 1] = 0.0;

            let mut oracle_unw = vec![0.0_f64; m];
            oracle_unw[m - 1] = c_in[m];
            for i in (0..m - 1).rev() {
                oracle_unw[i] = c_in[i + 1] - z_e * oracle_unw[i + 1];
            }

            let mut oracle_weff = vec![0.0_f64; m];
            let mut oracle_du = 0.0_f64;
            let mut oracle_ds = 0.0_f64;
            for i in 0..m {
                oracle_weff[i] = a * w_next[i] + b * w_next[i + 1];
                oracle_du += w_next[i] * c_in[i];
                oracle_ds += w_next[i + 1] * c_in[i];
            }
            oracle_du += w_next[m] * c_in[m];

            let path_feat: Vec<u32> = (0..m as u32).collect();
            let path_z: Vec<f64> = (0..m)
                .map(|i| 0.1 + 0.8 * ((i as f64) / (m as f64)))
                .collect();
            let hot_mask: u64 = ((1u64 << m) - 1) & 0x5B5B_5B5B_5B5B_5B5B;
            let s_cold = -0.25 * scale;
            let leaf_scale = 2.25 * scale;

            // Independent pure-math unwind + dot oracle for scalar & vector leaf accumulation:
            let mut oracle_phi_sc = vec![0.0_f64; m];
            let mut u_k_vals = vec![0.0_f64; m];
            for k in 0..m {
                if ((hot_mask >> k) & 1) != 0 {
                    let zk = path_z[k];
                    let mut q_val = c_in[m];
                    let mut dot_val = w_next[m - 1] * q_val;
                    for i in (0..m - 1).rev() {
                        q_val = c_in[i + 1] - zk * q_val;
                        dot_val += w_next[i] * q_val;
                    }
                    let u_k = (1.0 - zk) * dot_val;
                    u_k_vals[k] = u_k;
                    oracle_phi_sc[k] = leaf_scale * u_k;
                } else {
                    u_k_vals[k] = -0.25;
                    oracle_phi_sc[k] = s_cold;
                }
            }

            let tol_unit = rel_tol(1.0, 1e-13);
            let tol_scaled = rel_tol(scale, 1e-12);
            let tol_leaf = rel_tol(scale * scale.max(1.0), 1e-12);

            for &backend in &backends {
                let mut got_hot = vec![0.0; m + 2];
                let mut got_cold = vec![0.0; m + 2];
                let mut got_unw = vec![0.0; m];
                let mut got_weff = vec![0.0; m];
                pd_poly_extend_hot(&c_in, m, z_e, &mut got_hot, backend);
                pd_poly_extend_cold(&c_in, m, z_e, &mut got_cold, backend);
                pd_poly_unwind_single(&c_in, m, z_e, &mut got_unw, backend);
                let (got_du, got_ds) =
                    pd_fused_leaf_weights(&w_next, &c_in, m, a, b, true, &mut got_weff, backend);

                for i in 0..=m + 1 {
                    assert!((got_hot[i] - oracle_hot[i]).abs() <= tol_unit);
                    assert_eq!(got_cold[i].to_bits(), oracle_cold[i].to_bits());
                }
                for i in 0..m {
                    assert!((got_unw[i] - oracle_unw[i]).abs() <= tol_unit);
                    assert!(got_weff[i].is_finite());
                    assert!((got_weff[i] - oracle_weff[i]).abs() <= tol_scaled);
                }
                assert!(got_du.is_finite() && got_ds.is_finite());
                assert!((got_du - oracle_du).abs() <= tol_scaled);
                assert!((got_ds - oracle_ds).abs() <= tol_scaled);

                let mut got_phi_sc = vec![0.0_f64; m];
                // Keep weights O(1) when scaling `leaf_scale` so subnormal*subnormal doesn't underflow to 0.
                let unit_w: Vec<f64> = (0..m).map(|i| 0.1 + 0.05 * (i as f64)).collect();
                let mut oracle_phi_sc_unit_w = vec![0.0_f64; m];
                for k in 0..m {
                    if ((hot_mask >> k) & 1) != 0 {
                        let zk = path_z[k];
                        let mut q_val = c_in[m];
                        let mut dot_val = unit_w[m - 1] * q_val;
                        for i in (0..m - 1).rev() {
                            q_val = c_in[i + 1] - zk * q_val;
                            dot_val += unit_w[i] * q_val;
                        }
                        oracle_phi_sc_unit_w[k] = leaf_scale * (1.0 - zk) * dot_val;
                    } else {
                        oracle_phi_sc_unit_w[k] = s_cold;
                    }
                }
                pd_accumulate_unwound_leaf_scalar(
                    m,
                    hot_mask,
                    s_cold,
                    leaf_scale,
                    &path_feat,
                    &path_z,
                    &unit_w,
                    &c_in,
                    &mut got_phi_sc,
                    backend,
                );
                for k in 0..m {
                    assert!(got_phi_sc[k].is_finite());
                    assert!(
                        (got_phi_sc[k] - oracle_phi_sc_unit_w[k]).abs() <= tol_leaf,
                        "pd_scalar m={m} scale={scale:e} backend={backend:?} k={k}: {} vs {}",
                        got_phi_sc[k],
                        oracle_phi_sc_unit_w[k]
                    );
                }

                for &k_dim in k_list {
                    let v_leaf: Vec<f64> = (0..k_dim)
                        .map(|j| {
                            scale
                                * (if j % 2 == 0 { 1.5 } else { -1.25 })
                                * (1.0 + 0.1 * (j as f64))
                        })
                        .collect();
                    let u_cold = -0.35_f64;
                    let mut oracle_vl = vec![0.0_f64; m * k_dim];
                    for k in 0..m {
                        let coeff = if ((hot_mask >> k) & 1) != 0 {
                            let zk = path_z[k];
                            let mut q_val = c_in[m];
                            let mut dot_val = unit_w[m - 1] * q_val;
                            for i in (0..m - 1).rev() {
                                q_val = c_in[i + 1] - zk * q_val;
                                dot_val += unit_w[i] * q_val;
                            }
                            (1.0 - zk) * dot_val
                        } else {
                            u_cold
                        };
                        for j in 0..k_dim {
                            oracle_vl[k * k_dim + j] = coeff * v_leaf[j];
                        }
                    }
                    let mut got_vl = vec![0.0_f64; m * k_dim];
                    pd_accumulate_unwound_leaf_vec(
                        m,
                        hot_mask,
                        u_cold,
                        &path_feat,
                        &path_z,
                        &unit_w,
                        &c_in,
                        &v_leaf,
                        k_dim,
                        &mut got_vl,
                        backend,
                    );
                    for idx in 0..m * k_dim {
                        assert!(got_vl[idx].is_finite());
                        assert!(
                            (got_vl[idx] - oracle_vl[idx]).abs() <= tol_scaled,
                            "pd_vec m={m} K={k_dim} scale={scale:e} backend={backend:?} idx={idx}: {} vs {}",
                            got_vl[idx],
                            oracle_vl[idx]
                        );
                    }
                }
            }
            let _ = (&oracle_phi_sc, &u_k_vals);
        }
    }

    // 2. `shap_inter_propagate_ancestors` across extreme scales & non-finite rejection.
    let prop_nqs: &[usize] = if cfg!(miri) {
        &[4, 8, 16]
    } else {
        &[1, 2, 4, 8, 9, 16]
    };
    for &scale in ADVERSARIAL_SCALES {
        for &nq in prop_nqs {
            let p = 10usize;
            let anc_len = 6usize;
            let anc_gf: Vec<usize> = (0..anc_len).collect();
            let anc_delta: Vec<f64> = (0..anc_len * nq)
                .map(|_| rng.next_f64() * 2.0 - 1.0)
                .collect();
            let d_b: Vec<f64> = (0..nq)
                .map(|_| (rng.next_f64() * 2.0 - 1.0) * scale)
                .collect();
            let gf = 8usize;

            let mut oracle_out = vec![0.0_f64; p * p];
            for i in 0..anc_len {
                let mut dot = 0.0_f64;
                for q in 0..nq {
                    dot += anc_delta[i * nq + q] * d_b[q];
                }
                let gi = anc_gf[i];
                oracle_out[gi * p + gf] += dot;
                oracle_out[gf * p + gi] += dot;
            }
            let tol = rel_tol(scale * (nq as f64), 1e-13);

            for &backend in &backends {
                let mut got = vec![0.0_f64; p * p];
                assert!(shap_inter_propagate_ancestors(
                    &anc_gf, &anc_delta, anc_len, &d_b, nq, gf, p, &mut got, backend,
                ));
                for idx in 0..p * p {
                    assert!(got[idx].is_finite());
                    assert!(
                        (got[idx] - oracle_out[idx]).abs() <= tol,
                        "propagate_ancestors nq={nq} scale={scale:e} backend={backend:?} idx={idx}"
                    );
                }
            }
        }
    }
    // Non-finite input in `shap_inter_propagate_ancestors` returns `false` on all backends:
    for &nq in &[4usize, 8, 16] {
        let p = 6usize;
        let anc_gf = [0usize, 1, 2, 3, 4];
        let mut anc_delta = vec![1.0_f64; 5 * nq];
        anc_delta[4 * nq + nq - 1] = f64::NAN;
        let d_b = vec![1.0_f64; nq];
        for &backend in &backends {
            let mut out = vec![0.0_f64; p * p];
            assert!(!shap_inter_propagate_ancestors(
                &anc_gf, &anc_delta, 5, &d_b, nq, 5, p, &mut out, backend,
            ));
        }
    }

    // 3. `finalize_interactions_matrix_simd` under extreme scales `1e-50..1e13` + subnormals
    //    across dense & sparse active sets (`p in {7, 8, 9, 17}`).
    let p_list: &[usize] = if cfg!(miri) {
        &[8, 9]
    } else {
        &[1, 7, 8, 9, 17]
    };
    for &scale in ADVERSARIAL_SCALES {
        for &p in p_list {
            let active: Vec<u32> = if p >= 2 {
                (0..(p - 1) as u32).collect()
            } else {
                vec![0]
            };
            let mut base = vec![0.0_f64; p * p];
            let mut main_k = vec![0.0_f64; p];
            for &gi_u in &active {
                let gi = gi_u as usize;
                main_k[gi] = (rng.next_f64() * 2.0 - 1.0) * scale;
                for &gj_u in &active {
                    let gj = gj_u as usize;
                    if gi != gj {
                        base[gi * p + gj] = if (gi + gj).is_multiple_of(7) {
                            -0.0
                        } else {
                            (rng.next_f64() * 2.0 - 1.0) * scale
                        };
                    }
                }
            }

            // Independent pure-scalar symmetrize + diagonal oracle:
            let mut oracle = base.clone();
            for i in 0..p {
                for j in (i + 1)..p {
                    let s = 0.5 * (oracle[i * p + j] + oracle[j * p + i]) + 0.0;
                    oracle[i * p + j] = s;
                    oracle[j * p + i] = s;
                }
            }
            for &gi_u in &active {
                let gi = gi_u as usize;
                let mut off = 0.0_f64;
                for j in 0..p {
                    if j != gi {
                        off += oracle[gi * p + j];
                    }
                }
                oracle[gi * p + gi] = (main_k[gi] - off) + 0.0;
            }
            let tol = rel_tol(scale * (p as f64), 1e-13);

            for &backend in &backends {
                let mut got = base.clone();
                finalize_interactions_matrix_simd(&active, p, &main_k, &mut got, backend);
                for i in 0..p {
                    for j in 0..p {
                        assert!(got[i * p + j].is_finite());
                        assert_eq!(
                            got[i * p + j].to_bits(),
                            got[j * p + i].to_bits(),
                            "finalize symmetry failed p={p} scale={scale:e} backend={backend:?}"
                        );
                        if i != j {
                            // Off-diagonals are 0-ULP identical across all ISAs.
                            assert_eq!(
                                got[i * p + j].to_bits(),
                                oracle[i * p + j].to_bits(),
                                "finalize off-diag 0-ULP failed p={p} scale={scale:e} backend={backend:?}"
                            );
                        } else {
                            assert!(
                                (got[i * p + j] - oracle[i * p + j]).abs() <= tol,
                                "finalize diag mismatch p={p} scale={scale:e} backend={backend:?}"
                            );
                        }
                        if p >= 2 && (i == p - 1 || j == p - 1) {
                            assert_eq!(got[i * p + j].to_bits(), 0);
                        }
                    }
                }
            }
        }
    }
}
