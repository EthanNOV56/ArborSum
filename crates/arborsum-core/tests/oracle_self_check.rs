//! Independent brute-force `f64` oracle and adversarial self-check suite for `arborsum-core`.
//!
//! Coverage:
//! 1. `scan_unconstrained_numerical_split`: completely independent unpruned prefix/suffix `f64`
//!    oracle (zero shared pruning/subtraction helpers) vs `Scalar`, `Auto`, `Avx2`, and `Avx512`
//!    (when available), across adversarial scales (`1e-50`, `1e-9`, `1e8`, `1e13`), `2^40`
//!    accumulation drift / cancellation, subnormals, `NaN`, `±inf`, `±0.0`, ties, and SIMD tail
//!    lengths.
//! 2. Histogram builders (`build_histogram_*`, `*_f64`, `build_column_histogram_*`, `det_block*`,
//!    `det_multi_block*`, `merge_histograms`, `subtract_histograms*`) across `GradHess` &
//!    `GradHessF64`, all 6 column encodings, and explicit `KernelBackend::{Scalar, Auto, Avx2,
//!    Avx512}` `0`-ULP parity: exact ascending-order `f64` accumulation oracle across `Trivial`,
//!    `DenseU4`, `DenseU8`, `DenseU16`, `SparseU8`, `SparseU16`, contiguous & indexed (sorted +
//!    unsorted), extreme scales, subnormals, `±0.0`, and `2^40` cancellation drift.
//! 3. `Mape`, `MulticlassOva`, and `XeNdcg` objective kernels: independent analytical, weighted
//!    median optimality, central finite-difference, and dense $m \times m$ log-space Neumann
//!    matrix-multiply oracles, including extreme scores/scales and `1T == NT` determinism.
//! 4. `FlatTree::predict_leaf_*` and `visit_leaf_block_seq`: independent scalar tree walker across
//!    numerical, categorical, missing (`NaN`), single-leaf, and deep trees over all 6
//!    `RowBlockView` formats (including strided `ColMajorView` with `±inf`/`NaN` poison padding).
//! 5. Packed + strided `ColMajorView` (`f32` & `f64`) streaming quantization parity against
//!    `RowMajorView` and `CsrView` across multi-block `StreamingRowBlockBuilder` /
//!    `StreamingQuantizer`, `1T` & `4T`, mixed numerical/categorical, adversarial floats, and
//!    poisoned stride padding.

use arborsum_core::{
    AlignedVec, ArborError, BinningConfig, ColMajorView, CsrView, DeterminismConfig, FeatureColumn,
    FeatureColumnMeta, FeatureKind, FlatTree, FloatSlice, GLM_HESS_FLOOR, GradHess, GradHessF64,
    HistBin, KernelBackend, LEAF_NODE_INDEX, LambdaRankScratch, QuantizedDataset, RowBlockView,
    RowMajorView, StreamingRowBlockBuilder, ThreadPool, TreeNode, UnconstrainedSplitWinner,
    Xoshiro256PlusPlus, build_column_histogram_contiguous, build_column_histogram_contiguous_f64,
    build_column_histogram_det_block_contiguous, build_column_histogram_det_block_contiguous_f64,
    build_column_histogram_det_block_indexed, build_column_histogram_det_block_indexed_f64,
    build_column_histogram_det_multi_block_contiguous,
    build_column_histogram_det_multi_block_contiguous_f64,
    build_column_histogram_det_multi_block_indexed,
    build_column_histogram_det_multi_block_indexed_f64, build_column_histogram_indexed,
    build_column_histogram_indexed_f64, build_histogram_dense_u4_contiguous,
    build_histogram_dense_u4_contiguous_f64, build_histogram_dense_u4_indexed,
    build_histogram_dense_u4_indexed_f64, build_histogram_dense_u8_contiguous,
    build_histogram_dense_u8_contiguous_f64, build_histogram_dense_u8_indexed,
    build_histogram_dense_u8_indexed_f64, build_histogram_dense_u16_contiguous,
    build_histogram_dense_u16_contiguous_f64, build_histogram_dense_u16_indexed,
    build_histogram_dense_u16_indexed_f64, build_histogram_sparse_contiguous,
    build_histogram_sparse_contiguous_f64, build_histogram_sparse_indexed,
    build_histogram_sparse_indexed_f64, compute_mape_gradients, compute_multiclass_ova_gradients,
    compute_multiclass_ova_gradients_for_class, compute_xendcg_gradients,
    compute_xendcg_gradients_with_scratch, eval_mape_loss, eval_multiclass_ova_loss,
    is_avx2_available, is_avx512_available, mape_grad_hess_f64, mape_init_score, mape_loss_sample,
    merge_histograms, multiclass_ova_init_scores, multiclass_ova_loss_sample,
    scan_unconstrained_numerical_split, subtract_histograms, subtract_histograms_in_place,
    xendcg_query_rng,
};

// ============================================================================
// 1. Independent Unpruned Oracle for `scan_unconstrained_numerical_split`
// ============================================================================

/// Completely independent brute-force `f64` oracle:
/// - Never subtracts from `parent_sum` (computes exact left prefix `0..=t` AND exact right suffix
///   `(t + 1)..k_fin` independently for every threshold `t`).
/// - Never uses any pruning or skip helpers from `arborsum-core`.
#[allow(clippy::too_many_arguments)]
fn brute_force_unconstrained_split_oracle(
    hist: &[HistBin],
    counts: &[u32],
    k_fin: usize,
    parent_gain: f64,
    gain_threshold: f64,
    min_child_samples: u32,
    min_child_weight: f64,
    reg_lambda: f64,
) -> Option<UnconstrainedSplitWinner> {
    if k_fin <= 1 || k_fin > usize::from(u16::MAX) + 1 {
        return None;
    }
    let min_samples = min_child_samples.max(1);
    let mut best: Option<UnconstrainedSplitWinner> = None;

    for t in 0..(k_fin - 1) {
        let mut l_cnt: u64 = 0;
        let mut lg = 0.0_f64;
        let mut lh = 0.0_f64;
        for b in 0..=t {
            l_cnt += u64::from(counts[b]);
            lg += hist[b].sum_grad;
            lh += hist[b].sum_hess;
        }

        let mut r_cnt: u64 = 0;
        let mut rg = 0.0_f64;
        let mut rh = 0.0_f64;
        for b in (t + 1)..k_fin {
            r_cnt += u64::from(counts[b]);
            rg += hist[b].sum_grad;
            rh += hist[b].sum_hess;
        }

        if l_cnt < u64::from(min_samples) || r_cnt < u64::from(min_samples) {
            continue;
        }
        if !(lg.is_finite() && lh.is_finite() && lh > 0.0 && lh >= min_child_weight) {
            continue;
        }
        if !(rg.is_finite() && rh.is_finite() && rh > 0.0 && rh >= min_child_weight) {
            continue;
        }

        let ld = lh + reg_lambda;
        let rd = rh + reg_lambda;
        if !(ld.is_finite() && ld > 0.0 && rd.is_finite() && rd > 0.0) {
            continue;
        }

        let wl = -lg / ld;
        let wr = -rg / rd;
        if !(wl.is_finite() && wr.is_finite()) {
            continue;
        }

        let gain = (lg * lg) / ld + (rg * rg) / rd - parent_gain;
        if !gain.is_finite()
            || gain.partial_cmp(&gain_threshold) != Some(std::cmp::Ordering::Greater)
        {
            continue;
        }

        let is_better = match &best {
            None => true,
            Some(prev) => gain > prev.gain,
        };
        if is_better {
            best = Some(UnconstrainedSplitWinner {
                gain,
                threshold_bin: t as u16,
                left_count: l_cnt as u32,
                left_sum: HistBin {
                    sum_grad: lg,
                    sum_hess: lh,
                },
                right_sum: HistBin {
                    sum_grad: rg,
                    sum_hess: rh,
                },
            });
        }
    }

    best
}

fn assert_split_winner_parity(
    label: &str,
    actual: Option<UnconstrainedSplitWinner>,
    oracle: Option<UnconstrainedSplitWinner>,
    rel_tol: f64,
) {
    match (actual, oracle) {
        (None, None) => {}
        (Some(a), Some(o)) => {
            assert_eq!(
                a.threshold_bin, o.threshold_bin,
                "{label}: threshold_bin mismatch (actual={a:?}, oracle={o:?})"
            );
            assert_eq!(
                a.left_count, o.left_count,
                "{label}: left_count mismatch (actual={a:?}, oracle={o:?})"
            );
            let scale = a.gain.abs().max(o.gain.abs()).max(1e-300);
            assert!(
                (a.gain - o.gain).abs() <= rel_tol * scale,
                "{label}: gain mismatch: actual={} oracle={} diff={} (tol={})",
                a.gain,
                o.gain,
                (a.gain - o.gain).abs(),
                rel_tol * scale
            );
        }
        (a, o) => panic!("{label}: Some/None mismatch: actual={a:?}, oracle={o:?}"),
    }
}

fn assert_split_winner_bit_exact(
    label: &str,
    a: Option<UnconstrainedSplitWinner>,
    b: Option<UnconstrainedSplitWinner>,
) {
    match (a, b) {
        (None, None) => {}
        (Some(x), Some(y)) => {
            assert_eq!(x.threshold_bin, y.threshold_bin, "{label}: threshold_bin");
            assert_eq!(x.left_count, y.left_count, "{label}: left_count");
            assert_eq!(x.gain.to_bits(), y.gain.to_bits(), "{label}: gain bits");
            assert_eq!(
                x.left_sum.sum_grad.to_bits(),
                y.left_sum.sum_grad.to_bits(),
                "{label}: left_sum.sum_grad bits"
            );
            assert_eq!(
                x.left_sum.sum_hess.to_bits(),
                y.left_sum.sum_hess.to_bits(),
                "{label}: left_sum.sum_hess bits"
            );
            assert_eq!(
                x.right_sum.sum_grad.to_bits(),
                y.right_sum.sum_grad.to_bits(),
                "{label}: right_sum.sum_grad bits"
            );
            assert_eq!(
                x.right_sum.sum_hess.to_bits(),
                y.right_sum.sum_hess.to_bits(),
                "{label}: right_sum.sum_hess bits"
            );
        }
        (x, y) => panic!("{label}: Some/None mismatch: a={x:?}, b={y:?}"),
    }
}

#[test]
fn oracle_scan_unconstrained_numerical_split_adversarial_and_backends() {
    let mut backends = vec![KernelBackend::Scalar, KernelBackend::Auto];
    if is_avx2_available() {
        backends.push(KernelBackend::Avx2);
    }
    if is_avx512_available() {
        backends.push(KernelBackend::Avx512);
    }

    // (A) Sweep scales including extreme magnitudes and subnormals, and AVX2 tail lengths.
    let scales = [
        1e-50_f64,
        1e-9,
        1.0,
        1e8,
        1e13,
        f64::MIN_POSITIVE * 0.25, // subnormal
    ];
    let k_fins = [0usize, 1, 2, 3, 5, 7, 16, 17, 63, 256, 300];
    let mut rng = Xoshiro256PlusPlus::from_seed(0x5CA1_E001);

    for &scale in &scales {
        for &k_fin in &k_fins {
            let mut hist = vec![HistBin::default(); k_fin];
            let mut counts = vec![0u32; k_fin];
            let mut parent_g = 0.0_f64;
            let mut parent_h = 0.0_f64;
            let mut parent_cnt = 0u32;

            for b in 0..k_fin {
                // Sparse empty bins mixed with populated bins and +/-0.0
                if b % 5 == 2 {
                    hist[b] = HistBin {
                        sum_grad: -0.0,
                        sum_hess: 0.0,
                    };
                    continue;
                }
                let c = (rng.next_u64() % 5 + 1) as u32;
                let g = (rng.next_f64() * 2.0 - 1.0) * scale;
                let h = (rng.next_f64() * 0.9 + 0.1) * scale;
                hist[b] = HistBin {
                    sum_grad: g,
                    sum_hess: h,
                };
                counts[b] = c;
                parent_g += g;
                parent_h += h;
                parent_cnt += c;
            }

            let reg_lambda = 1e-3 * scale;
            let parent_gain = if parent_h + reg_lambda > 0.0 {
                (parent_g * parent_g) / (parent_h + reg_lambda)
            } else {
                0.0
            };
            let min_child_samples = 2;
            let min_child_weight = 0.0;
            let gain_threshold = 0.0;

            let oracle = brute_force_unconstrained_split_oracle(
                &hist,
                &counts,
                k_fin,
                parent_gain,
                gain_threshold,
                min_child_samples,
                min_child_weight,
                reg_lambda,
            );

            let scalar = scan_unconstrained_numerical_split(
                &hist,
                &counts,
                k_fin,
                HistBin {
                    sum_grad: parent_g,
                    sum_hess: parent_h,
                },
                parent_cnt,
                parent_gain,
                gain_threshold,
                min_child_samples,
                min_child_weight,
                reg_lambda,
                KernelBackend::Scalar,
            )
            .expect("scalar scan");

            assert_split_winner_parity(
                &format!("scale={scale:e} k_fin={k_fin}"),
                scalar,
                oracle,
                1e-11,
            );

            for &be in &backends[1..] {
                let res = scan_unconstrained_numerical_split(
                    &hist,
                    &counts,
                    k_fin,
                    HistBin {
                        sum_grad: parent_g,
                        sum_hess: parent_h,
                    },
                    parent_cnt,
                    parent_gain,
                    gain_threshold,
                    min_child_samples,
                    min_child_weight,
                    reg_lambda,
                    be,
                )
                .expect("backend scan");
                assert_split_winner_bit_exact(
                    &format!("backend parity {be:?} scale={scale:e} k_fin={k_fin}"),
                    scalar,
                    res,
                );
            }
        }
    }

    // (B) 2^40 accumulation drift & catastrophic right-child cancellation trap:
    // Bins 0..2 hold huge cancelling gradients (+2^40, -2^40), while remaining bins hold O(1)
    // signal. Furthermore, simulate parent_sum coming from row-order summation with slight drift
    // relative to bin-order summation!
    {
        let huge = (1u64 << 40) as f64;
        let hist = vec![
            HistBin {
                sum_grad: huge,
                sum_hess: huge,
            },
            HistBin {
                sum_grad: -huge,
                sum_hess: 1.0,
            },
            HistBin {
                sum_grad: 0.5,
                sum_hess: 1.0,
            },
            HistBin {
                sum_grad: -4.0,
                sum_hess: 2.0,
            },
            HistBin {
                sum_grad: 5.5,
                sum_hess: 2.0,
            },
            HistBin {
                sum_grad: -2.0,
                sum_hess: 1.0,
            },
        ];
        let counts = vec![10u32, 10, 4, 4, 4, 4];
        // Deliberately perturb parent_sum by 2^40 * 1e-15 (row-order drift)
        let exact_g: f64 = hist.iter().map(|b| b.sum_grad).sum();
        let exact_h: f64 = hist.iter().map(|b| b.sum_hess).sum();
        let drifted_parent = HistBin {
            sum_grad: exact_g + 1.0e-3,
            sum_hess: exact_h + 1.0e-3,
        };
        let parent_cnt: u32 = counts.iter().sum();
        let reg_lambda = 1.0;
        let parent_gain = (drifted_parent.sum_grad * drifted_parent.sum_grad)
            / (drifted_parent.sum_hess + reg_lambda);

        let oracle = brute_force_unconstrained_split_oracle(
            &hist,
            &counts,
            hist.len(),
            parent_gain,
            0.0,
            2,
            0.5,
            reg_lambda,
        );
        let scalar = scan_unconstrained_numerical_split(
            &hist,
            &counts,
            hist.len(),
            drifted_parent,
            parent_cnt,
            parent_gain,
            0.0,
            2,
            0.5,
            reg_lambda,
            KernelBackend::Scalar,
        )
        .expect("2^40 drift scalar");
        assert!(oracle.is_some(), "2^40 drift must still find valid split");
        assert_split_winner_parity("2^40 cancellation drift", scalar, oracle, 1e-9);
        for &be in &backends[1..] {
            let res = scan_unconstrained_numerical_split(
                &hist,
                &counts,
                hist.len(),
                drifted_parent,
                parent_cnt,
                parent_gain,
                0.0,
                2,
                0.5,
                reg_lambda,
                be,
            )
            .expect("2^40 drift backend");
            assert_split_winner_bit_exact("2^40 drift backend parity", scalar, res);
        }
    }

    // (B2) Deep 256-bin cancellation trap with reg_lambda = 0.0 and winning split near bin 240
    {
        let huge = (1u64 << 45) as f64;
        let k_fin = 256usize;
        let mut hist = vec![HistBin::default(); k_fin];
        let mut counts = vec![0u32; k_fin];
        hist[0] = HistBin {
            sum_grad: huge,
            sum_hess: huge,
        };
        counts[0] = 1; // min_child_samples=2 forbids splitting between bin 0 and bin 1!
        hist[1] = HistBin {
            sum_grad: -huge,
            sum_hess: 1.0,
        };
        counts[1] = 1;
        for b in 2..k_fin {
            let g = if b <= 240 { -1.5 } else { 25.0 };
            hist[b] = HistBin {
                sum_grad: g,
                sum_hess: 1.0,
            };
            counts[b] = 2;
        }
        let exact_g: f64 = hist.iter().map(|b| b.sum_grad).sum();
        let exact_h: f64 = hist.iter().map(|b| b.sum_hess).sum();
        let drifted = HistBin {
            sum_grad: exact_g - 0.125,
            sum_hess: exact_h + 0.25,
        };
        let parent_cnt: u32 = counts.iter().sum();
        let parent_gain = (drifted.sum_grad * drifted.sum_grad) / drifted.sum_hess;
        let oracle = brute_force_unconstrained_split_oracle(
            &hist,
            &counts,
            k_fin,
            parent_gain,
            0.0,
            2,
            1e-12,
            0.0,
        );
        let scalar = scan_unconstrained_numerical_split(
            &hist,
            &counts,
            k_fin,
            drifted,
            parent_cnt,
            parent_gain,
            0.0,
            2,
            1e-12,
            0.0,
            KernelBackend::Scalar,
        )
        .expect("256-bin cancellation scalar");
        assert!(oracle.is_some());
        assert_eq!(oracle.expect("256-bin oracle").threshold_bin, 240);
        assert_split_winner_parity("256-bin 2^45 cancellation", scalar, oracle, 1e-8);
        for &be in &backends[1..] {
            let res = scan_unconstrained_numerical_split(
                &hist,
                &counts,
                k_fin,
                drifted,
                parent_cnt,
                parent_gain,
                0.0,
                2,
                1e-12,
                0.0,
                be,
            )
            .expect("256-bin cancellation backend");
            assert_split_winner_bit_exact("256-bin 2^45 backend parity", scalar, res);
        }
    }

    // (C) Tie-breaking (gain DESC, threshold_bin ASC) and NaN / +/-inf resilience.
    {
        // Symmetric histogram: threshold 0 and threshold 2 yield identical gain; threshold 0 must win.
        let hist = vec![
            HistBin {
                sum_grad: -10.0,
                sum_hess: 4.0,
            },
            HistBin {
                sum_grad: 0.0,
                sum_hess: 0.0,
            },
            HistBin {
                sum_grad: 0.0,
                sum_hess: 0.0,
            },
            HistBin {
                sum_grad: 10.0,
                sum_hess: 4.0,
            },
        ];
        let counts = vec![4u32, 0, 0, 4];
        let parent = HistBin {
            sum_grad: 0.0,
            sum_hess: 8.0,
        };
        let oracle =
            brute_force_unconstrained_split_oracle(&hist, &counts, 4, 0.0, 0.0, 2, 1.0, 1.0);
        let scalar = scan_unconstrained_numerical_split(
            &hist,
            &counts,
            4,
            parent,
            8,
            0.0,
            0.0,
            2,
            1.0,
            1.0,
            KernelBackend::Scalar,
        )
        .expect("tie scan");
        assert_eq!(oracle.expect("tie oracle").threshold_bin, 0);
        assert_split_winner_bit_exact("tie-break exact", scalar, oracle);

        // NaN & +/-inf in bins / parent_sum / gain_threshold must never panic or return NaN gain.
        let bad_hist = vec![
            HistBin {
                sum_grad: f64::NAN,
                sum_hess: 2.0,
            },
            HistBin {
                sum_grad: f64::INFINITY,
                sum_hess: 2.0,
            },
            HistBin {
                sum_grad: f64::NEG_INFINITY,
                sum_hess: 2.0,
            },
            HistBin {
                sum_grad: 1.0,
                sum_hess: 2.0,
            },
        ];
        let bad_counts = vec![2u32, 2, 2, 2];
        for &be in &backends {
            let res = scan_unconstrained_numerical_split(
                &bad_hist,
                &bad_counts,
                4,
                HistBin {
                    sum_grad: f64::NAN,
                    sum_hess: 8.0,
                },
                8,
                0.0,
                0.0,
                1,
                0.0,
                1.0,
                be,
            )
            .expect("nan/inf scan should not error");
            assert!(res.is_none(), "NaN/inf bins must produce no winner");
        }
    }
}

// ============================================================================
// 2. Independent Brute-Force Oracle for `*_f64`, `det_block`, `det_multi_block`
// ============================================================================

fn brute_force_hist_f64_oracle(
    bins: &[u16],
    indices: &[u32],
    grads_for_pos: &[GradHessF64],
    num_bins: usize,
) -> (Vec<HistBin>, Vec<u32>) {
    let mut h = vec![HistBin::default(); num_bins];
    let mut c = vec![0u32; num_bins];
    for (&row, &gh) in indices.iter().zip(grads_for_pos.iter()) {
        let b = usize::from(bins[row as usize]);
        h[b].sum_grad += gh.grad;
        h[b].sum_hess += gh.hess;
        c[b] += 1;
    }
    (h, c)
}

fn brute_force_det_multi_block_oracle_f64(
    bins: &[u16],
    indices: &[u32],
    grads_for_pos: &[GradHessF64],
    num_bins: usize,
    b_row: usize,
    most_freq_bin: Option<u16>,
) -> (Vec<HistBin>, Vec<u32>, Vec<HistBin>) {
    let mut final_h = vec![HistBin::default(); num_bins];
    let mut final_c = vec![0u32; num_bins];
    let mut block_totals = Vec::new();
    let mut pos = 0usize;
    while pos < indices.len() {
        let end = (pos + b_row).min(indices.len());
        let mut blk_h = vec![HistBin::default(); num_bins];
        let mut blk_c = vec![0u32; num_bins];
        let mut blk_tot = HistBin::default();
        for p in pos..end {
            let row = indices[p] as usize;
            let b = usize::from(bins[row]);
            let gh = grads_for_pos[p];
            blk_tot.sum_grad += gh.grad;
            blk_tot.sum_hess += gh.hess;
            if most_freq_bin != Some(b as u16) {
                blk_h[b].sum_grad += gh.grad;
                blk_h[b].sum_hess += gh.hess;
                blk_c[b] += 1;
            }
        }
        if let Some(mfb) = most_freq_bin {
            let mfb_u = usize::from(mfb);
            let mut non_mfb_g = 0.0_f64;
            let mut non_mfb_h = 0.0_f64;
            let mut non_mfb_c = 0u32;
            for b in 0..num_bins {
                if b != mfb_u {
                    non_mfb_g += blk_h[b].sum_grad;
                    non_mfb_h += blk_h[b].sum_hess;
                    non_mfb_c += blk_c[b];
                }
            }
            blk_h[mfb_u] = HistBin {
                sum_grad: blk_tot.sum_grad - non_mfb_g,
                sum_hess: blk_tot.sum_hess - non_mfb_h,
            };
            blk_c[mfb_u] = (end - pos) as u32 - non_mfb_c;
        }
        for b in 0..num_bins {
            final_h[b].sum_grad += blk_h[b].sum_grad;
            final_h[b].sum_hess += blk_h[b].sum_hess;
            final_c[b] += blk_c[b];
        }
        block_totals.push(blk_tot);
        pos = end;
    }
    (final_h, final_c, block_totals)
}

fn make_aligned<T: Copy>(slice: &[T]) -> AlignedVec<T, 64> {
    let mut v = AlignedVec::<T, 64>::try_with_capacity(slice.len()).expect("aligned vec");
    for &x in slice {
        v.try_push(x).expect("aligned push");
    }
    v
}

fn assert_hist_close(
    label: &str,
    actual_h: &[HistBin],
    actual_c: &[u32],
    oracle_h: &[HistBin],
    oracle_c: &[u32],
    rel_tol: f64,
) {
    assert_eq!(actual_c, oracle_c, "{label}: counts mismatch");
    assert_eq!(actual_h.len(), oracle_h.len(), "{label}: hist len mismatch");
    for (b, (a, o)) in actual_h.iter().zip(oracle_h.iter()).enumerate() {
        let g_scale = a.sum_grad.abs().max(o.sum_grad.abs()).max(1e-300);
        let h_scale = a.sum_hess.abs().max(o.sum_hess.abs()).max(1e-300);
        assert!(
            (a.sum_grad - o.sum_grad).abs() <= rel_tol * g_scale,
            "{label}: bin {b} grad mismatch: actual={} oracle={}",
            a.sum_grad,
            o.sum_grad
        );
        assert!(
            (a.sum_hess - o.sum_hess).abs() <= rel_tol * h_scale,
            "{label}: bin {b} hess mismatch: actual={} oracle={}",
            a.sum_hess,
            o.sum_hess
        );
    }
}

fn assert_hist_bit_exact(
    label: &str,
    actual_h: &[HistBin],
    actual_c: &[u32],
    oracle_h: &[HistBin],
    oracle_c: &[u32],
) {
    assert_eq!(actual_c, oracle_c, "{label}: counts mismatch");
    for (b, (a, o)) in actual_h.iter().zip(oracle_h.iter()).enumerate() {
        assert_eq!(
            a.sum_grad.to_bits(),
            o.sum_grad.to_bits(),
            "{label}: bin {b} sum_grad bits: {} vs {}",
            a.sum_grad,
            o.sum_grad
        );
        assert_eq!(
            a.sum_hess.to_bits(),
            o.sum_hess.to_bits(),
            "{label}: bin {b} sum_hess bits: {} vs {}",
            a.sum_hess,
            o.sum_hess
        );
    }
}

#[test]
fn oracle_histogram_f64_and_det_block_kernels_all_storage_types() {
    let n_rows = 257usize; // odd count to stress u4 half-byte tail + multi-block tails
    let mut rng = Xoshiro256PlusPlus::from_seed(0x4157_0F64);

    // Adversarial GradHessF64 array mixing 1e-50, 1e-9, 1e8, 1e13, 2^40, subnormals, +/-0.0
    let mut grads_f64 = Vec::with_capacity(n_rows);
    let mut grads_f32 = Vec::with_capacity(n_rows);
    let adversarial_scales = [
        1e-50_f64,
        1e-9,
        1.0,
        1e8,
        1e13,
        f64::MIN_POSITIVE * 0.5, // subnormal (would flush to 0 in f32!)
    ];
    for r in 0..n_rows {
        let (g, h) = if r % 23 == 0 {
            (-0.0_f64, 0.0_f64)
        } else {
            let s = adversarial_scales[r % adversarial_scales.len()];
            let g = (rng.next_f64() * 2.0 - 1.0) * s;
            let h = (rng.next_f64() + 0.1) * s;
            (g, h)
        };
        grads_f64.push(GradHessF64 { grad: g, hess: h });
        grads_f32.push(GradHess {
            grad: g as f32,
            hess: h as f32,
        });
    }

    // Build sorted and unsorted index subsets
    let sorted_indices: Vec<u32> = (0..n_rows as u32).filter(|&i| i % 3 != 1).collect();
    let mut unsorted_indices = sorted_indices.clone();
    unsorted_indices.reverse();
    let ordered_f64_sorted: Vec<GradHessF64> = sorted_indices
        .iter()
        .map(|&r| grads_f64[r as usize])
        .collect();
    let ordered_f64_unsorted: Vec<GradHessF64> = unsorted_indices
        .iter()
        .map(|&r| grads_f64[r as usize])
        .collect();
    let ordered_f32_sorted: Vec<GradHess> = sorted_indices
        .iter()
        .map(|&r| grads_f32[r as usize])
        .collect();

    // 1) DenseU4 (13 bins)
    let num_bins_u4 = 13u16;
    let u4_bins: Vec<u16> = (0..n_rows).map(|r| ((r * 7 + 3) % 13) as u16).collect();
    let mut packed = vec![0u8; n_rows.div_ceil(2)];
    for (r, &b) in u4_bins.iter().enumerate() {
        if r & 1 == 0 {
            packed[r >> 1] |= (b as u8) & 0x0F;
        } else {
            packed[r >> 1] |= ((b as u8) & 0x0F) << 4;
        }
    }
    let col_u4 = FeatureColumn::try_new_dense_u4(n_rows, make_aligned(&packed), num_bins_u4)
        .expect("dense u4");
    let meta_u4 = FeatureColumnMeta {
        kind: FeatureKind::Numerical,
        num_bins: num_bins_u4,
        default_bin: 0,
        most_freq_bin: 0,
        missing_bin: None,
        has_missing: false,
        is_trivial: false,
        sparse_rate: 1.0 / 13.0,
    };

    // 2) DenseU8 (197 bins)
    let num_bins_u8 = 197u16;
    let u8_bins_u16: Vec<u16> = (0..n_rows).map(|r| ((r * 31 + 5) % 197) as u16).collect();
    let u8_raw: Vec<u8> = u8_bins_u16.iter().map(|&b| b as u8).collect();
    let col_u8 =
        FeatureColumn::try_new_dense_u8(make_aligned(&u8_raw), num_bins_u8).expect("dense u8");
    let meta_u8 = FeatureColumnMeta {
        kind: FeatureKind::Numerical,
        num_bins: num_bins_u8,
        default_bin: 0,
        most_freq_bin: 0,
        missing_bin: None,
        has_missing: false,
        is_trivial: false,
        sparse_rate: 0.05,
    };

    // 3) DenseU16 (311 bins)
    let num_bins_u16 = 311u16;
    let u16_bins: Vec<u16> = (0..n_rows).map(|r| ((r * 53 + 11) % 311) as u16).collect();
    let col_u16 =
        FeatureColumn::try_new_dense_u16(make_aligned(&u16_bins), num_bins_u16).expect("dense u16");
    let meta_u16 = FeatureColumnMeta {
        kind: FeatureKind::Numerical,
        num_bins: num_bins_u16,
        default_bin: 0,
        most_freq_bin: 0,
        missing_bin: None,
        has_missing: false,
        is_trivial: false,
        sparse_rate: 0.05,
    };

    // 4) SparseU8 (64 bins, mfb = 7)
    let num_bins_su8 = 64u16;
    let mfb_su8 = 7u8;
    let mut su8_bins = vec![u16::from(mfb_su8); n_rows];
    let mut su8_rows = Vec::new();
    let mut su8_vals = Vec::new();
    for r in (0..n_rows).step_by(9) {
        let b = ((r / 9) % 63) as u8;
        let b = if b >= mfb_su8 { b + 1 } else { b };
        su8_bins[r] = u16::from(b);
        su8_rows.push(r as u32);
        su8_vals.push(b);
    }
    let col_su8 = FeatureColumn::try_new_sparse_u8(
        n_rows,
        num_bins_su8,
        make_aligned(&su8_rows),
        make_aligned(&su8_vals),
        mfb_su8,
    )
    .expect("sparse u8");
    let meta_su8 = FeatureColumnMeta {
        kind: FeatureKind::Numerical,
        num_bins: num_bins_su8,
        default_bin: u16::from(mfb_su8),
        most_freq_bin: u16::from(mfb_su8),
        missing_bin: None,
        has_missing: false,
        is_trivial: false,
        sparse_rate: 0.88,
    };

    // 5) SparseU16 (320 bins, mfb = 290)
    let num_bins_su16 = 320u16;
    let mfb_su16 = 290u16;
    let mut su16_bins = vec![mfb_su16; n_rows];
    let mut su16_rows = Vec::new();
    let mut su16_vals = Vec::new();
    for r in (0..n_rows).step_by(11) {
        let mut b = ((r / 11) * 17 % 319) as u16;
        if b >= mfb_su16 {
            b += 1;
        }
        su16_bins[r] = b;
        su16_rows.push(r as u32);
        su16_vals.push(b);
    }
    let col_su16 = FeatureColumn::try_new_sparse_u16(
        n_rows,
        num_bins_su16,
        make_aligned(&su16_rows),
        make_aligned(&su16_vals),
        mfb_su16,
    )
    .expect("sparse u16");
    let meta_su16 = FeatureColumnMeta {
        kind: FeatureKind::Numerical,
        num_bins: num_bins_su16,
        default_bin: mfb_su16,
        most_freq_bin: mfb_su16,
        missing_bin: None,
        has_missing: false,
        is_trivial: false,
        sparse_rate: 0.90,
    };

    // 6) Trivial column (1 bin)
    let col_triv = FeatureColumn::try_new_trivial(n_rows).expect("trivial");
    let meta_triv = FeatureColumnMeta {
        kind: FeatureKind::Numerical,
        num_bins: 1,
        default_bin: 0,
        most_freq_bin: 0,
        missing_bin: None,
        has_missing: false,
        is_trivial: true,
        sparse_rate: 1.0,
    };
    let triv_bins = vec![0u16; n_rows];

    // Direct dense/sparse *_f64 primitive kernel parity against brute-force oracle
    let all_rows: Vec<u32> = (0..n_rows as u32).collect();
    let total_all = HistBin {
        sum_grad: grads_f64.iter().map(|g| g.grad).sum(),
        sum_hess: grads_f64.iter().map(|g| g.hess).sum(),
    };
    let total_sorted = HistBin {
        sum_grad: ordered_f64_sorted.iter().map(|g| g.grad).sum(),
        sum_hess: ordered_f64_sorted.iter().map(|g| g.hess).sum(),
    };
    let total_unsorted = HistBin {
        sum_grad: ordered_f64_unsorted.iter().map(|g| g.grad).sum(),
        sum_hess: ordered_f64_unsorted.iter().map(|g| g.hess).sum(),
    };

    // Direct u4/u8/u16/sparse *_f64 calls
    {
        let (o_h, o_c) = brute_force_hist_f64_oracle(&u4_bins, &all_rows, &grads_f64, 13);
        let mut h = vec![HistBin::default(); 13];
        let mut c = vec![0u32; 13];
        build_histogram_dense_u4_contiguous_f64(
            &packed,
            n_rows,
            0..n_rows,
            &grads_f64,
            13,
            &mut h,
            &mut c,
            KernelBackend::Auto,
        )
        .expect("u4 contig f64");
        assert_hist_close("u4_contig_f64", &h, &c, &o_h, &o_c, 1e-11);

        let (o_hi, o_ci) =
            brute_force_hist_f64_oracle(&u4_bins, &sorted_indices, &ordered_f64_sorted, 13);
        build_histogram_dense_u4_indexed_f64(
            &packed,
            n_rows,
            &sorted_indices,
            &ordered_f64_sorted,
            13,
            &mut h,
            &mut c,
            KernelBackend::Auto,
        )
        .expect("u4 idx f64");
        assert_hist_close("u4_idx_f64", &h, &c, &o_hi, &o_ci, 1e-11);
    }
    {
        let (o_h, o_c) = brute_force_hist_f64_oracle(&u8_bins_u16, &all_rows, &grads_f64, 197);
        let mut h = vec![HistBin::default(); 197];
        let mut c = vec![0u32; 197];
        build_histogram_dense_u8_contiguous_f64(
            &u8_raw,
            &grads_f64,
            197,
            &mut h,
            &mut c,
            KernelBackend::Auto,
        )
        .expect("u8 contig f64");
        assert_hist_close("u8_contig_f64", &h, &c, &o_h, &o_c, 1e-11);

        let (o_hi, o_ci) =
            brute_force_hist_f64_oracle(&u8_bins_u16, &sorted_indices, &ordered_f64_sorted, 197);
        build_histogram_dense_u8_indexed_f64(
            &u8_raw,
            &sorted_indices,
            &ordered_f64_sorted,
            197,
            &mut h,
            &mut c,
            KernelBackend::Auto,
        )
        .expect("u8 idx f64");
        assert_hist_close("u8_idx_f64", &h, &c, &o_hi, &o_ci, 1e-11);
    }
    {
        let (o_h, o_c) = brute_force_hist_f64_oracle(&u16_bins, &all_rows, &grads_f64, 311);
        let mut h = vec![HistBin::default(); 311];
        let mut c = vec![0u32; 311];
        build_histogram_dense_u16_contiguous_f64(
            &u16_bins,
            0..n_rows,
            &grads_f64,
            311,
            &mut h,
            &mut c,
            KernelBackend::Auto,
        )
        .expect("u16 contig f64");
        assert_hist_close("u16_contig_f64", &h, &c, &o_h, &o_c, 1e-11);

        let (o_hi, o_ci) =
            brute_force_hist_f64_oracle(&u16_bins, &sorted_indices, &ordered_f64_sorted, 311);
        build_histogram_dense_u16_indexed_f64(
            &u16_bins,
            &sorted_indices,
            &ordered_f64_sorted,
            311,
            &mut h,
            &mut c,
            KernelBackend::Auto,
        )
        .expect("u16 idx f64");
        assert_hist_close("u16_idx_f64", &h, &c, &o_hi, &o_ci, 1e-11);
    }
    {
        let (o_h, o_c) = brute_force_hist_f64_oracle(&su8_bins, &all_rows, &grads_f64, 64);
        let mut h = vec![HistBin::default(); 64];
        let mut c = vec![0u32; 64];
        build_histogram_sparse_contiguous_f64(
            &col_su8,
            64,
            0..n_rows,
            &grads_f64,
            total_all,
            &mut h,
            &mut c,
        )
        .expect("sparse u8 contig f64");
        // For sparse columns, non-mfb bins match direct oracle bit-exactly, while mfb is
        // reconstructed via `total_all - sum(non_mfb)`, which matches `o_h[mfb]` within
        // floating-point rounding of `sum(|grad|)`.
        let sum_abs_g: f64 = grads_f64.iter().map(|g| g.grad.abs()).sum();
        let sum_abs_h: f64 = grads_f64.iter().map(|g| g.hess.abs()).sum();
        assert_eq!(c, o_c, "sparse_u8_contig_f64 counts");
        let mut non_mfb_g = 0.0_f64;
        let mut non_mfb_h = 0.0_f64;
        for b in 0..64 {
            if b != usize::from(mfb_su8) {
                assert_eq!(h[b].sum_grad.to_bits(), o_h[b].sum_grad.to_bits());
                assert_eq!(h[b].sum_hess.to_bits(), o_h[b].sum_hess.to_bits());
                non_mfb_g += o_h[b].sum_grad;
                non_mfb_h += o_h[b].sum_hess;
            }
        }
        let mfb = usize::from(mfb_su8);
        assert_eq!(
            h[mfb].sum_grad.to_bits(),
            (total_all.sum_grad - non_mfb_g).to_bits()
        );
        assert_eq!(
            h[mfb].sum_hess.to_bits(),
            (total_all.sum_hess - non_mfb_h).to_bits()
        );
        assert!((h[mfb].sum_grad - o_h[mfb].sum_grad).abs() <= 1e-13 * sum_abs_g);
        assert!((h[mfb].sum_hess - o_h[mfb].sum_hess).abs() <= 1e-13 * sum_abs_h);

        let (o_hi, o_ci) =
            brute_force_hist_f64_oracle(&su8_bins, &unsorted_indices, &ordered_f64_unsorted, 64);
        build_histogram_sparse_indexed_f64(
            &col_su8,
            64,
            &unsorted_indices,
            &ordered_f64_unsorted,
            Some(false),
            total_unsorted,
            &mut h,
            &mut c,
        )
        .expect("sparse u8 idx unsorted f64");
        // For unsorted indices, sparse_indexed uses direct per-row lookup without subtraction,
        // so ALL bins (including `mfb`) match the direct brute-force oracle bit-exactly (0-ULP)!
        assert_hist_bit_exact("sparse_u8_idx_unsorted_f64", &h, &c, &o_hi, &o_ci);
    }

    // Check `build_column_histogram_*_f64`, `det_block_*`, and `det_multi_block_*` across ALL 6 column kinds
    type HistColCase<'a> = (
        &'a str,
        &'a FeatureColumn,
        &'a FeatureColumnMeta,
        &'a [u16],
        Option<u16>,
    );
    let cases: [HistColCase<'_>; 6] = [
        ("DenseU4", &col_u4, &meta_u4, &u4_bins, None),
        ("DenseU8", &col_u8, &meta_u8, &u8_bins_u16, None),
        ("DenseU16", &col_u16, &meta_u16, &u16_bins, None),
        (
            "SparseU8",
            &col_su8,
            &meta_su8,
            &su8_bins,
            Some(u16::from(mfb_su8)),
        ),
        (
            "SparseU16",
            &col_su16,
            &meta_su16,
            &su16_bins,
            Some(mfb_su16),
        ),
        ("Trivial", &col_triv, &meta_triv, &triv_bins, Some(0)),
    ];

    let assert_sparse_or_trivial_h = |label: &str,
                                      h: &[HistBin],
                                      o_h: &[HistBin],
                                      leaf_total: HistBin,
                                      mfb: u16,
                                      sum_abs_g: f64,
                                      sum_abs_h: f64| {
        let mfb_u = usize::from(mfb);
        if h.len() == 1 {
            // Trivial column stores leaf_total directly in bin 0
            assert_eq!(
                h[0].sum_grad.to_bits(),
                leaf_total.sum_grad.to_bits(),
                "{label}: trivial sum_grad != leaf_total"
            );
            assert_eq!(
                h[0].sum_hess.to_bits(),
                leaf_total.sum_hess.to_bits(),
                "{label}: trivial sum_hess != leaf_total"
            );
            assert!((h[0].sum_grad - o_h[0].sum_grad).abs() <= 1e-13 * sum_abs_g);
            assert!((h[0].sum_hess - o_h[0].sum_hess).abs() <= 1e-13 * sum_abs_h);
            return;
        }
        let mut non_mfb_g = 0.0_f64;
        let mut non_mfb_h = 0.0_f64;
        for b in 0..h.len() {
            if b != mfb_u {
                assert_eq!(
                    h[b].sum_grad.to_bits(),
                    o_h[b].sum_grad.to_bits(),
                    "{label}: non-mfb bin {b} sum_grad mismatch"
                );
                assert_eq!(
                    h[b].sum_hess.to_bits(),
                    o_h[b].sum_hess.to_bits(),
                    "{label}: non-mfb bin {b} sum_hess mismatch"
                );
                non_mfb_g += o_h[b].sum_grad;
                non_mfb_h += o_h[b].sum_hess;
            }
        }
        assert_eq!(
            h[mfb_u].sum_grad.to_bits(),
            (leaf_total.sum_grad - non_mfb_g).to_bits(),
            "{label}: mfb sum_grad != leaf_total - non_mfb"
        );
        assert_eq!(
            h[mfb_u].sum_hess.to_bits(),
            (leaf_total.sum_hess - non_mfb_h).to_bits(),
            "{label}: mfb sum_hess != leaf_total - non_mfb"
        );
        assert!(
            (h[mfb_u].sum_grad - o_h[mfb_u].sum_grad).abs() <= 1e-13 * sum_abs_g,
            "{label}: mfb sum_grad drifted from direct oracle"
        );
        assert!(
            (h[mfb_u].sum_hess - o_h[mfb_u].sum_hess).abs() <= 1e-13 * sum_abs_h,
            "{label}: mfb sum_hess drifted from direct oracle"
        );
    };

    let sum_abs_g_all: f64 = grads_f64.iter().map(|g| g.grad.abs()).sum();
    let sum_abs_h_all: f64 = grads_f64.iter().map(|g| g.hess.abs()).sum();
    let sum_abs_g_sorted: f64 = ordered_f64_sorted.iter().map(|g| g.grad.abs()).sum();
    let sum_abs_h_sorted: f64 = ordered_f64_sorted.iter().map(|g| g.hess.abs()).sum();

    for (name, col, meta, bins, sparse_mfb) in cases {
        let nb = usize::from(meta.num_bins);
        let mut h = vec![HistBin::default(); nb];
        let mut c = vec![0u32; nb];
        let mut tmp_h = vec![HistBin::default(); nb];
        let mut tmp_c = vec![0u32; nb];

        // 1) build_column_histogram_contiguous_f64 & indexed_f64
        build_column_histogram_contiguous_f64(
            col,
            meta,
            0..n_rows,
            &grads_f64,
            total_all,
            &mut h,
            &mut c,
            KernelBackend::Auto,
        )
        .expect("col contig f64");
        let (o_h, o_c) = brute_force_hist_f64_oracle(bins, &all_rows, &grads_f64, nb);
        assert_eq!(c, o_c, "{name} col_contig_f64 counts");
        if let Some(mfb) = sparse_mfb {
            assert_sparse_or_trivial_h(
                &format!("{name} col_contig_f64"),
                &h,
                &o_h,
                total_all,
                mfb,
                sum_abs_g_all,
                sum_abs_h_all,
            );
        } else {
            assert_hist_close(&format!("{name} col_contig_f64"), &h, &c, &o_h, &o_c, 1e-11);
        }

        build_column_histogram_indexed_f64(
            col,
            meta,
            &sorted_indices,
            &ordered_f64_sorted,
            Some(true),
            total_sorted,
            &mut h,
            &mut c,
            KernelBackend::Auto,
        )
        .expect("col idx f64");
        let (o_hi, o_ci) =
            brute_force_hist_f64_oracle(bins, &sorted_indices, &ordered_f64_sorted, nb);
        assert_eq!(c, o_ci, "{name} col_idx_f64 counts");
        if let Some(mfb) = sparse_mfb {
            assert_sparse_or_trivial_h(
                &format!("{name} col_idx_f64"),
                &h,
                &o_hi,
                total_sorted,
                mfb,
                sum_abs_g_sorted,
                sum_abs_h_sorted,
            );
        } else {
            assert_hist_close(&format!("{name} col_idx_f64"), &h, &c, &o_hi, &o_ci, 1e-11);
        }

        // 2) det_block_contiguous_f64 & det_block_indexed_f64 must match exact 1-block oracle BIT-EXACTLY (0-ULP)!
        let (o_blk_h, o_blk_c, blk_tot_vec) = brute_force_det_multi_block_oracle_f64(
            bins, &all_rows, &grads_f64, nb, n_rows, sparse_mfb,
        );
        build_column_histogram_det_block_contiguous_f64(
            col,
            meta,
            0..n_rows,
            &grads_f64,
            blk_tot_vec[0],
            &mut h,
            &mut c,
        )
        .expect("det_block contig f64");
        assert_hist_bit_exact(
            &format!("{name} det_block_contig_f64"),
            &h,
            &c,
            &o_blk_h,
            &o_blk_c,
        );

        let (o_iblk_h, o_iblk_c, iblk_tot_vec) = brute_force_det_multi_block_oracle_f64(
            bins,
            &unsorted_indices,
            &ordered_f64_unsorted,
            nb,
            unsorted_indices.len(),
            sparse_mfb,
        );
        build_column_histogram_det_block_indexed_f64(
            col,
            meta,
            &unsorted_indices,
            &ordered_f64_unsorted,
            Some(false),
            iblk_tot_vec[0],
            &mut h,
            &mut c,
        )
        .expect("det_block idx f64");
        assert_hist_bit_exact(
            &format!("{name} det_block_idx_f64"),
            &h,
            &c,
            &o_iblk_h,
            &o_iblk_c,
        );

        // 3) det_multi_block_contiguous_f64 & det_multi_block_indexed_f64 with b_row = 37 (non-divisor!)
        let b_row = 37usize;
        let (o_mb_h, o_mb_c, mb_tots) = brute_force_det_multi_block_oracle_f64(
            bins, &all_rows, &grads_f64, nb, b_row, sparse_mfb,
        );
        build_column_histogram_det_multi_block_contiguous_f64(
            col,
            meta,
            0..n_rows,
            &grads_f64,
            &mb_tots,
            b_row,
            &mut tmp_h,
            &mut tmp_c,
            &mut h,
            &mut c,
        )
        .expect("det_multi_block contig f64");
        assert_hist_bit_exact(
            &format!("{name} det_multi_block_contig_f64"),
            &h,
            &c,
            &o_mb_h,
            &o_mb_c,
        );

        let (o_imb_h, o_imb_c, imb_tots) = brute_force_det_multi_block_oracle_f64(
            bins,
            &sorted_indices,
            &ordered_f64_sorted,
            nb,
            b_row,
            sparse_mfb,
        );
        build_column_histogram_det_multi_block_indexed_f64(
            col,
            meta,
            &sorted_indices,
            &ordered_f64_sorted,
            Some(true),
            &imb_tots,
            b_row,
            &mut tmp_h,
            &mut tmp_c,
            &mut h,
            &mut c,
        )
        .expect("det_multi_block idx f64");
        assert_hist_bit_exact(
            &format!("{name} det_multi_block_idx_f64"),
            &h,
            &c,
            &o_imb_h,
            &o_imb_c,
        );

        // 4) Also check GradHess (f32) det_block + det_multi_block against exact widened-f32 oracle (0-ULP!)
        let grads_f32_as_f64: Vec<GradHessF64> = grads_f32
            .iter()
            .map(|g| GradHessF64 {
                grad: f64::from(g.grad),
                hess: f64::from(g.hess),
            })
            .collect();
        let ordered_f32_as_f64: Vec<GradHessF64> = ordered_f32_sorted
            .iter()
            .map(|g| GradHessF64 {
                grad: f64::from(g.grad),
                hess: f64::from(g.hess),
            })
            .collect();

        let (o32_h, o32_c, t32) = brute_force_det_multi_block_oracle_f64(
            bins,
            &all_rows,
            &grads_f32_as_f64,
            nb,
            n_rows,
            sparse_mfb,
        );
        build_column_histogram_det_block_contiguous(
            col,
            meta,
            0..n_rows,
            &grads_f32,
            t32[0],
            &mut h,
            &mut c,
        )
        .expect("det_block contig f32");
        assert_hist_bit_exact(
            &format!("{name} det_block_contig_f32"),
            &h,
            &c,
            &o32_h,
            &o32_c,
        );

        let (o32_ih, o32_ic, t32_i) = brute_force_det_multi_block_oracle_f64(
            bins,
            &sorted_indices,
            &ordered_f32_as_f64,
            nb,
            sorted_indices.len(),
            sparse_mfb,
        );
        build_column_histogram_det_block_indexed(
            col,
            meta,
            &sorted_indices,
            &ordered_f32_sorted,
            Some(true),
            t32_i[0],
            &mut h,
            &mut c,
        )
        .expect("det_block idx f32");
        assert_hist_bit_exact(
            &format!("{name} det_block_idx_f32"),
            &h,
            &c,
            &o32_ih,
            &o32_ic,
        );

        let (o32_mb_h, o32_mb_c, t32_mb) = brute_force_det_multi_block_oracle_f64(
            bins,
            &all_rows,
            &grads_f32_as_f64,
            nb,
            b_row,
            sparse_mfb,
        );
        build_column_histogram_det_multi_block_contiguous(
            col,
            meta,
            0..n_rows,
            &grads_f32,
            &t32_mb,
            b_row,
            &mut tmp_h,
            &mut tmp_c,
            &mut h,
            &mut c,
        )
        .expect("det_multi_block contig f32");
        assert_hist_bit_exact(
            &format!("{name} det_multi_block_contig_f32"),
            &h,
            &c,
            &o32_mb_h,
            &o32_mb_c,
        );

        let (o32_imb_h, o32_imb_c, t32_imb) = brute_force_det_multi_block_oracle_f64(
            bins,
            &sorted_indices,
            &ordered_f32_as_f64,
            nb,
            b_row,
            sparse_mfb,
        );
        build_column_histogram_det_multi_block_indexed(
            col,
            meta,
            &sorted_indices,
            &ordered_f32_sorted,
            Some(true),
            &t32_imb,
            b_row,
            &mut tmp_h,
            &mut tmp_c,
            &mut h,
            &mut c,
        )
        .expect("det_multi_block idx f32");
        assert_hist_bit_exact(
            &format!("{name} det_multi_block_idx_f32"),
            &h,
            &c,
            &o32_imb_h,
            &o32_imb_c,
        );
    }

    // Verify F64 precision preservation beyond f32: subnormal & 1e13 + 1.0
    {
        let bins_tiny = [0u8, 0u8, 1u8, 1u8];
        let sub = f64::MIN_POSITIVE * 0.25;
        let g64 = [
            GradHessF64 {
                grad: 1e13,
                hess: sub,
            },
            GradHessF64 {
                grad: 1.0,
                hess: sub,
            },
            GradHessF64 {
                grad: 1e-50,
                hess: 1e-50,
            },
            GradHessF64 {
                grad: 2e-50,
                hess: 3e-50,
            },
        ];
        let mut h = vec![HistBin::default(); 2];
        let mut c = vec![0u32; 2];
        build_histogram_dense_u8_contiguous_f64(
            &bins_tiny,
            &g64,
            2,
            &mut h,
            &mut c,
            KernelBackend::Scalar,
        )
        .expect("f64 precision hist");
        assert_eq!(h[0].sum_grad, 1e13 + 1.0);
        assert_eq!(h[0].sum_hess, 2.0 * sub);
        assert_eq!(h[1].sum_grad, 3e-50);
        assert_eq!(h[1].sum_hess, 4e-50);
    }

    // 5) Explicit KernelBackend::{Scalar, Auto, Avx2, Avx512} 0-ULP sweep across ALL
    //    `build_histogram_*` (`f32` & `f64`), `build_column_histogram_*` (`f32` & `f64`),
    //    `merge_histograms`, `subtract_histograms`, `subtract_histograms_in_place` entry points,
    //    covering both single-buffer (`n = 257`) and 4-buffer unrolled (`n = 1103`) regimes!
    let mut backends = vec![KernelBackend::Scalar, KernelBackend::Auto];
    if is_avx2_available() {
        backends.push(KernelBackend::Avx2);
    }
    if is_avx512_available() {
        backends.push(KernelBackend::Avx512);
    }

    let n_large = 1103usize; // > 4 * 256 so 4-buffer stack unrolling is exercised!
    let grads_lg_f64: Vec<GradHessF64> = (0..n_large).map(|r| grads_f64[r % n_rows]).collect();
    let grads_lg_f32: Vec<GradHess> = (0..n_large).map(|r| grads_f32[r % n_rows]).collect();
    let idx_lg: Vec<u32> = (0..n_large as u32).filter(|&i| i % 5 != 2).collect();
    let mut idx_lg_unsorted = idx_lg.clone();
    idx_lg_unsorted.reverse();
    let ord_lg_f64: Vec<GradHessF64> = idx_lg.iter().map(|&r| grads_lg_f64[r as usize]).collect();
    let ord_lg_f32: Vec<GradHess> = idx_lg.iter().map(|&r| grads_lg_f32[r as usize]).collect();
    let ord_lg_u_f64: Vec<GradHessF64> = idx_lg_unsorted
        .iter()
        .map(|&r| grads_lg_f64[r as usize])
        .collect();
    let ord_lg_u_f32: Vec<GradHess> = idx_lg_unsorted
        .iter()
        .map(|&r| grads_lg_f32[r as usize])
        .collect();

    let u4_lg_bins: Vec<u16> = (0..n_large).map(|r| ((r * 7 + 3) % 13) as u16).collect();
    let mut packed_lg = vec![0u8; n_large.div_ceil(2)];
    for (r, &b) in u4_lg_bins.iter().enumerate() {
        if r & 1 == 0 {
            packed_lg[r >> 1] |= (b as u8) & 0x0F;
        } else {
            packed_lg[r >> 1] |= ((b as u8) & 0x0F) << 4;
        }
    }
    let u8_lg_raw: Vec<u8> = (0..n_large).map(|r| ((r * 31 + 5) % 197) as u8).collect();
    let u16_lg_raw: Vec<u16> = (0..n_large).map(|r| ((r * 53 + 11) % 311) as u16).collect();
    let col_u4_lg = FeatureColumn::try_new_dense_u4(n_large, make_aligned(&packed_lg), 13).unwrap();
    let col_u8_lg = FeatureColumn::try_new_dense_u8(make_aligned(&u8_lg_raw), 197).unwrap();
    let col_u16_lg = FeatureColumn::try_new_dense_u16(make_aligned(&u16_lg_raw), 311).unwrap();

    let mut su8_lg_rows = Vec::new();
    let mut su8_lg_vals = Vec::new();
    for r in (0..n_large).step_by(9) {
        let mut b = ((r / 9) % 63) as u8;
        if b >= mfb_su8 {
            b += 1;
        }
        su8_lg_rows.push(r as u32);
        su8_lg_vals.push(b);
    }
    let col_su8_lg = FeatureColumn::try_new_sparse_u8(
        n_large,
        64,
        make_aligned(&su8_lg_rows),
        make_aligned(&su8_lg_vals),
        mfb_su8,
    )
    .unwrap();

    let tot_lg_f64 = HistBin {
        sum_grad: grads_lg_f64.iter().map(|g| g.grad).sum(),
        sum_hess: grads_lg_f64.iter().map(|g| g.hess).sum(),
    };
    let tot_lg_f32 = HistBin {
        sum_grad: grads_lg_f32.iter().map(|g| f64::from(g.grad)).sum(),
        sum_hess: grads_lg_f32.iter().map(|g| f64::from(g.hess)).sum(),
    };
    let tot_lg_ord_f64 = HistBin {
        sum_grad: ord_lg_f64.iter().map(|g| g.grad).sum(),
        sum_hess: ord_lg_f64.iter().map(|g| g.hess).sum(),
    };
    let tot_lg_ord_f32 = HistBin {
        sum_grad: ord_lg_f32.iter().map(|g| f64::from(g.grad)).sum(),
        sum_hess: ord_lg_f32.iter().map(|g| f64::from(g.hess)).sum(),
    };

    // DenseU4 (f32 & f64, contiguous & indexed)
    {
        let (mut rs, mut cs) = (vec![HistBin::zero(); 13], vec![0u32; 13]);
        build_histogram_dense_u4_contiguous(
            &packed_lg,
            n_large,
            0..n_large,
            &grads_lg_f32,
            13,
            &mut rs,
            &mut cs,
            KernelBackend::Scalar,
        )
        .unwrap();
        let (mut rsi, mut csi) = (vec![HistBin::zero(); 13], vec![0u32; 13]);
        build_histogram_dense_u4_indexed(
            &packed_lg,
            n_large,
            &idx_lg_unsorted,
            &ord_lg_u_f32,
            13,
            &mut rsi,
            &mut csi,
            KernelBackend::Scalar,
        )
        .unwrap();
        let (mut rs64, mut cs64) = (vec![HistBin::zero(); 13], vec![0u32; 13]);
        build_histogram_dense_u4_contiguous_f64(
            &packed_lg,
            n_large,
            0..n_large,
            &grads_lg_f64,
            13,
            &mut rs64,
            &mut cs64,
            KernelBackend::Scalar,
        )
        .unwrap();
        let (mut rsi64, mut csi64) = (vec![HistBin::zero(); 13], vec![0u32; 13]);
        build_histogram_dense_u4_indexed_f64(
            &packed_lg,
            n_large,
            &idx_lg_unsorted,
            &ord_lg_u_f64,
            13,
            &mut rsi64,
            &mut csi64,
            KernelBackend::Scalar,
        )
        .unwrap();
        for &bk in &backends[1..] {
            let (mut h, mut c) = (vec![HistBin::zero(); 13], vec![0u32; 13]);
            build_histogram_dense_u4_contiguous(
                &packed_lg,
                n_large,
                0..n_large,
                &grads_lg_f32,
                13,
                &mut h,
                &mut c,
                bk,
            )
            .unwrap();
            assert_hist_bit_exact(&format!("u4_contig_f32 {bk:?}"), &h, &c, &rs, &cs);

            build_histogram_dense_u4_indexed(
                &packed_lg,
                n_large,
                &idx_lg_unsorted,
                &ord_lg_u_f32,
                13,
                &mut h,
                &mut c,
                bk,
            )
            .unwrap();
            assert_hist_bit_exact(&format!("u4_idx_f32 {bk:?}"), &h, &c, &rsi, &csi);

            build_histogram_dense_u4_contiguous_f64(
                &packed_lg,
                n_large,
                0..n_large,
                &grads_lg_f64,
                13,
                &mut h,
                &mut c,
                bk,
            )
            .unwrap();
            assert_hist_bit_exact(&format!("u4_contig_f64 {bk:?}"), &h, &c, &rs64, &cs64);

            build_histogram_dense_u4_indexed_f64(
                &packed_lg,
                n_large,
                &idx_lg_unsorted,
                &ord_lg_u_f64,
                13,
                &mut h,
                &mut c,
                bk,
            )
            .unwrap();
            assert_hist_bit_exact(&format!("u4_idx_f64 {bk:?}"), &h, &c, &rsi64, &csi64);
        }
    }

    // DenseU8 (f32 & f64, contiguous & indexed)
    {
        let (mut rs, mut cs) = (vec![HistBin::zero(); 197], vec![0u32; 197]);
        build_histogram_dense_u8_contiguous(
            &u8_lg_raw,
            &grads_lg_f32,
            197,
            &mut rs,
            &mut cs,
            KernelBackend::Scalar,
        )
        .unwrap();
        let (mut rsi, mut csi) = (vec![HistBin::zero(); 197], vec![0u32; 197]);
        build_histogram_dense_u8_indexed(
            &u8_lg_raw,
            &idx_lg,
            &ord_lg_f32,
            197,
            &mut rsi,
            &mut csi,
            KernelBackend::Scalar,
        )
        .unwrap();
        let (mut rs64, mut cs64) = (vec![HistBin::zero(); 197], vec![0u32; 197]);
        build_histogram_dense_u8_contiguous_f64(
            &u8_lg_raw,
            &grads_lg_f64,
            197,
            &mut rs64,
            &mut cs64,
            KernelBackend::Scalar,
        )
        .unwrap();
        let (mut rsi64, mut csi64) = (vec![HistBin::zero(); 197], vec![0u32; 197]);
        build_histogram_dense_u8_indexed_f64(
            &u8_lg_raw,
            &idx_lg,
            &ord_lg_f64,
            197,
            &mut rsi64,
            &mut csi64,
            KernelBackend::Scalar,
        )
        .unwrap();
        for &bk in &backends[1..] {
            let (mut h, mut c) = (vec![HistBin::zero(); 197], vec![0u32; 197]);
            build_histogram_dense_u8_contiguous(&u8_lg_raw, &grads_lg_f32, 197, &mut h, &mut c, bk)
                .unwrap();
            assert_hist_bit_exact(&format!("u8_contig_f32 {bk:?}"), &h, &c, &rs, &cs);

            build_histogram_dense_u8_indexed(
                &u8_lg_raw,
                &idx_lg,
                &ord_lg_f32,
                197,
                &mut h,
                &mut c,
                bk,
            )
            .unwrap();
            assert_hist_bit_exact(&format!("u8_idx_f32 {bk:?}"), &h, &c, &rsi, &csi);

            build_histogram_dense_u8_contiguous_f64(
                &u8_lg_raw,
                &grads_lg_f64,
                197,
                &mut h,
                &mut c,
                bk,
            )
            .unwrap();
            assert_hist_bit_exact(&format!("u8_contig_f64 {bk:?}"), &h, &c, &rs64, &cs64);

            build_histogram_dense_u8_indexed_f64(
                &u8_lg_raw,
                &idx_lg,
                &ord_lg_f64,
                197,
                &mut h,
                &mut c,
                bk,
            )
            .unwrap();
            assert_hist_bit_exact(&format!("u8_idx_f64 {bk:?}"), &h, &c, &rsi64, &csi64);
        }
    }

    // DenseU16 (f32 & f64, contiguous & indexed)
    {
        let (mut rs, mut cs) = (vec![HistBin::zero(); 311], vec![0u32; 311]);
        build_histogram_dense_u16_contiguous(
            &u16_lg_raw,
            0..n_large,
            &grads_lg_f32,
            311,
            &mut rs,
            &mut cs,
            KernelBackend::Scalar,
        )
        .unwrap();
        let (mut rsi, mut csi) = (vec![HistBin::zero(); 311], vec![0u32; 311]);
        build_histogram_dense_u16_indexed(
            &u16_lg_raw,
            &idx_lg,
            &ord_lg_f32,
            311,
            &mut rsi,
            &mut csi,
            KernelBackend::Scalar,
        )
        .unwrap();
        let (mut rs64, mut cs64) = (vec![HistBin::zero(); 311], vec![0u32; 311]);
        build_histogram_dense_u16_contiguous_f64(
            &u16_lg_raw,
            0..n_large,
            &grads_lg_f64,
            311,
            &mut rs64,
            &mut cs64,
            KernelBackend::Scalar,
        )
        .unwrap();
        let (mut rsi64, mut csi64) = (vec![HistBin::zero(); 311], vec![0u32; 311]);
        build_histogram_dense_u16_indexed_f64(
            &u16_lg_raw,
            &idx_lg,
            &ord_lg_f64,
            311,
            &mut rsi64,
            &mut csi64,
            KernelBackend::Scalar,
        )
        .unwrap();
        for &bk in &backends[1..] {
            let (mut h, mut c) = (vec![HistBin::zero(); 311], vec![0u32; 311]);
            build_histogram_dense_u16_contiguous(
                &u16_lg_raw,
                0..n_large,
                &grads_lg_f32,
                311,
                &mut h,
                &mut c,
                bk,
            )
            .unwrap();
            assert_hist_bit_exact(&format!("u16_contig_f32 {bk:?}"), &h, &c, &rs, &cs);

            build_histogram_dense_u16_indexed(
                &u16_lg_raw,
                &idx_lg,
                &ord_lg_f32,
                311,
                &mut h,
                &mut c,
                bk,
            )
            .unwrap();
            assert_hist_bit_exact(&format!("u16_idx_f32 {bk:?}"), &h, &c, &rsi, &csi);

            build_histogram_dense_u16_contiguous_f64(
                &u16_lg_raw,
                0..n_large,
                &grads_lg_f64,
                311,
                &mut h,
                &mut c,
                bk,
            )
            .unwrap();
            assert_hist_bit_exact(&format!("u16_contig_f64 {bk:?}"), &h, &c, &rs64, &cs64);

            build_histogram_dense_u16_indexed_f64(
                &u16_lg_raw,
                &idx_lg,
                &ord_lg_f64,
                311,
                &mut h,
                &mut c,
                bk,
            )
            .unwrap();
            assert_hist_bit_exact(&format!("u16_idx_f64 {bk:?}"), &h, &c, &rsi64, &csi64);
        }
    }

    // Sparse f32 direct entry points + build_column_histogram_{contiguous,indexed}[_f64] across all backends
    {
        let (mut sh, mut sc) = (vec![HistBin::zero(); 64], vec![0u32; 64]);
        build_histogram_sparse_contiguous(
            &col_su8_lg,
            64,
            0..n_large,
            &grads_lg_f32,
            tot_lg_f32,
            &mut sh,
            &mut sc,
        )
        .unwrap();
        let (mut shi, mut sci) = (vec![HistBin::zero(); 64], vec![0u32; 64]);
        build_histogram_sparse_indexed(
            &col_su8_lg,
            64,
            &idx_lg,
            &ord_lg_f32,
            Some(true),
            tot_lg_ord_f32,
            &mut shi,
            &mut sci,
        )
        .unwrap();
        assert_eq!(sc.iter().sum::<u32>(), n_large as u32);
        assert_eq!(sci.iter().sum::<u32>(), idx_lg.len() as u32);
    }

    let lg_cols: [(&str, &FeatureColumn, &FeatureColumnMeta); 4] = [
        ("DenseU4-lg", &col_u4_lg, &meta_u4),
        ("DenseU8-lg", &col_u8_lg, &meta_u8),
        ("DenseU16-lg", &col_u16_lg, &meta_u16),
        ("SparseU8-lg", &col_su8_lg, &meta_su8),
    ];
    for (name, col, meta) in lg_cols {
        let nb = usize::from(meta.num_bins);
        let (mut rc32, mut cc32) = (vec![HistBin::zero(); nb], vec![0u32; nb]);
        build_column_histogram_contiguous(
            col,
            meta,
            0..n_large,
            &grads_lg_f32,
            tot_lg_f32,
            &mut rc32,
            &mut cc32,
            KernelBackend::Scalar,
        )
        .unwrap();
        let (mut ri32, mut ci32) = (vec![HistBin::zero(); nb], vec![0u32; nb]);
        build_column_histogram_indexed(
            col,
            meta,
            &idx_lg,
            &ord_lg_f32,
            Some(true),
            tot_lg_ord_f32,
            &mut ri32,
            &mut ci32,
            KernelBackend::Scalar,
        )
        .unwrap();
        let (mut rc64, mut cc64) = (vec![HistBin::zero(); nb], vec![0u32; nb]);
        build_column_histogram_contiguous_f64(
            col,
            meta,
            0..n_large,
            &grads_lg_f64,
            tot_lg_f64,
            &mut rc64,
            &mut cc64,
            KernelBackend::Scalar,
        )
        .unwrap();
        let (mut ri64, mut ci64) = (vec![HistBin::zero(); nb], vec![0u32; nb]);
        build_column_histogram_indexed_f64(
            col,
            meta,
            &idx_lg,
            &ord_lg_f64,
            Some(true),
            tot_lg_ord_f64,
            &mut ri64,
            &mut ci64,
            KernelBackend::Scalar,
        )
        .unwrap();

        for &bk in &backends[1..] {
            let (mut h, mut c) = (vec![HistBin::zero(); nb], vec![0u32; nb]);
            build_column_histogram_contiguous(
                col,
                meta,
                0..n_large,
                &grads_lg_f32,
                tot_lg_f32,
                &mut h,
                &mut c,
                bk,
            )
            .unwrap();
            assert_hist_bit_exact(
                &format!("{name} col_contig_f32 {bk:?}"),
                &h,
                &c,
                &rc32,
                &cc32,
            );

            build_column_histogram_indexed(
                col,
                meta,
                &idx_lg,
                &ord_lg_f32,
                Some(true),
                tot_lg_ord_f32,
                &mut h,
                &mut c,
                bk,
            )
            .unwrap();
            assert_hist_bit_exact(&format!("{name} col_idx_f32 {bk:?}"), &h, &c, &ri32, &ci32);

            build_column_histogram_contiguous_f64(
                col,
                meta,
                0..n_large,
                &grads_lg_f64,
                tot_lg_f64,
                &mut h,
                &mut c,
                bk,
            )
            .unwrap();
            assert_hist_bit_exact(
                &format!("{name} col_contig_f64 {bk:?}"),
                &h,
                &c,
                &rc64,
                &cc64,
            );

            build_column_histogram_indexed_f64(
                col,
                meta,
                &idx_lg,
                &ord_lg_f64,
                Some(true),
                tot_lg_ord_f64,
                &mut h,
                &mut c,
                bk,
            )
            .unwrap();
            assert_hist_bit_exact(&format!("{name} col_idx_f64 {bk:?}"), &h, &c, &ri64, &ci64);
        }
    }

    // merge_histograms, subtract_histograms, subtract_histograms_in_place 0-ULP across all backends
    {
        let nb = 67usize;
        let a_h: Vec<HistBin> = (0..nb)
            .map(|b| HistBin {
                sum_grad: (b as f64 - 30.0) * 1.25,
                sum_hess: (b as f64) + 2.0,
            })
            .collect();
        let b_h: Vec<HistBin> = (0..nb)
            .map(|b| HistBin {
                sum_grad: (b as f64 - 10.0) * 0.5,
                sum_hess: (b as f64) * 0.4 + 0.5,
            })
            .collect();
        let a_c: Vec<u32> = (0..nb).map(|b| (b as u32) + 5).collect();
        let b_c: Vec<u32> = (0..nb).map(|b| (b as u32) / 2 + 2).collect();

        let (mut m_ref, mut mc_ref) = (a_h.clone(), a_c.clone());
        merge_histograms(&mut m_ref, &mut mc_ref, &b_h, &b_c, KernelBackend::Scalar).unwrap();
        let (mut s_ref, mut sc_ref) = (vec![HistBin::zero(); nb], vec![0u32; nb]);
        let st_ref = subtract_histograms(
            &m_ref,
            &mc_ref,
            &b_h,
            &b_c,
            &mut s_ref,
            &mut sc_ref,
            KernelBackend::Scalar,
        )
        .unwrap();

        for &bk in &backends[1..] {
            let (mut m, mut mc) = (a_h.clone(), a_c.clone());
            merge_histograms(&mut m, &mut mc, &b_h, &b_c, bk).unwrap();
            assert_hist_bit_exact(
                &format!("merge_histograms {bk:?}"),
                &m,
                &mc,
                &m_ref,
                &mc_ref,
            );

            let (mut s, mut sc) = (vec![HistBin::zero(); nb], vec![0u32; nb]);
            let st = subtract_histograms(&m, &mc, &b_h, &b_c, &mut s, &mut sc, bk).unwrap();
            assert_eq!(st, st_ref);
            assert_hist_bit_exact(
                &format!("subtract_histograms {bk:?}"),
                &s,
                &sc,
                &s_ref,
                &sc_ref,
            );

            let (mut sip, mut scip) = (m.clone(), mc.clone());
            let st_ip = subtract_histograms_in_place(&mut sip, &mut scip, &b_h, &b_c, bk).unwrap();
            assert_eq!(st_ip, st_ref);
            assert_hist_bit_exact(
                &format!("subtract_histograms_in_place {bk:?}"),
                &sip,
                &scip,
                &s_ref,
                &sc_ref,
            );
        }
    }
}

// ============================================================================
// 3. Independent Oracles for `Mape`, `MulticlassOva`, and `XeNdcg` Kernels
// ============================================================================

#[test]
fn oracle_mape_kernels_fd_optimality_and_determinism() {
    let pool1 = ThreadPool::new(1).expect("pool1");
    let pool4 = ThreadPool::new(4).expect("pool4");
    let det = DeterminismConfig::default();

    // Central finite-difference check across adversarial magnitudes including subnormals & +/-0.0
    let test_points = [
        (0.0_f64, 0.25_f64),
        (-0.0, -0.5),
        (1e-50, 2e-50),
        (f64::MIN_POSITIVE * 0.5, 1e-9),
        (1e-9, -1e-9),
        (-1e8, 2e8),
        (1e13, 1.0001e13),
        (3.5, -2.25),
    ];
    for &(y, f) in &test_points {
        let loss = mape_loss_sample(y, f);
        let expected_loss = (f - y).abs() / y.abs().max(1.0);
        assert!(
            (loss - expected_loss).abs() <= 1e-14 * expected_loss.max(1e-300),
            "mape_loss_sample mismatch for y={y:e}, f={f:e}"
        );
        let (g, h) = mape_grad_hess_f64(y, f);
        assert_eq!(h, 1.0);
        if (f - y).abs() > 1e-12 {
            let step_scale = f.abs().max(y.abs()).max(1.0);
            let eps = (step_scale * 1e-6).min((f - y).abs() * 0.25);
            let fd = (mape_loss_sample(y, f + eps) - mape_loss_sample(y, f - eps)) / (2.0 * eps);
            assert!(
                (g - fd).abs() <= 1e-7 * g.abs().max(1e-12),
                "mape FD mismatch at y={y:e}, f={f:e}: g={g:e} fd={fd:e}"
            );
        }
    }

    // Batch gradient + loss + init_score optimality oracle across scales & weights
    let targets = vec![
        -1e13_f64, -1e8, -2.5, -1e-9, -0.0, 0.0, 1e-50, 0.4, 3.0, 1e8, 1e13,
    ];
    let weights = vec![0.5_f64, 2.0, 1.5, 3.0, 0.25, 1.0, 4.0, 0.75, 2.5, 1.25, 0.5];
    let scores = vec![
        -0.5e13_f64,
        0.0,
        -2.5,
        1.0,
        0.1,
        -0.1,
        2e-50,
        0.8,
        1.5,
        2e8,
        0.9e13,
    ];

    let init = mape_init_score(
        FloatSlice::F64(&targets),
        Some(FloatSlice::F64(&weights)),
        &det,
        &pool1,
    )
    .expect("mape init");
    let init4 = mape_init_score(
        FloatSlice::F64(&targets),
        Some(FloatSlice::F64(&weights)),
        &det,
        &pool4,
    )
    .expect("mape init 4T");
    assert_eq!(init.to_bits(), init4.to_bits(), "mape_init_score 1T == 4T");

    // Verify optimality: init must achieve <= loss at every target candidate and +/- perturbations
    let brute_mape = |c: f64| -> f64 {
        let mut num = 0.0_f64;
        let mut den = 0.0_f64;
        for (&y, &w) in targets.iter().zip(&weights) {
            num += w * (c - y).abs() / y.abs().max(1.0);
            den += w;
        }
        num / den
    };
    let loss_at_init = brute_mape(init);
    for &cand in &targets {
        assert!(
            loss_at_init <= brute_mape(cand) + 1e-12 * loss_at_init.max(1.0),
            "mape_init_score ({init}) did not minimize MAPE loss vs candidate {cand}"
        );
    }
    for delta in [-1e-3, 1e-3, -1.0, 1.0] {
        assert!(
            loss_at_init <= brute_mape(init + delta) + 1e-12 * loss_at_init.max(1.0),
            "mape_init_score ({init}) beaten by perturbation {delta}"
        );
    }

    // Batch gradients (GradHessF64 & GradHess) & 1T == 4T
    let mut gh1_f64 = vec![GradHessF64::default(); targets.len()];
    let mut gh4_f64 = vec![GradHessF64::default(); targets.len()];
    compute_mape_gradients(
        &scores,
        FloatSlice::F64(&targets),
        Some(FloatSlice::F64(&weights)),
        &mut gh1_f64,
        &pool1,
    )
    .expect("mape grads 1T");
    compute_mape_gradients(
        &scores,
        FloatSlice::F64(&targets),
        Some(FloatSlice::F64(&weights)),
        &mut gh4_f64,
        &pool4,
    )
    .expect("mape grads 4T");
    for i in 0..targets.len() {
        assert_eq!(gh1_f64[i].grad.to_bits(), gh4_f64[i].grad.to_bits());
        assert_eq!(gh1_f64[i].hess.to_bits(), gh4_f64[i].hess.to_bits());
        let (eg, eh) = mape_grad_hess_f64(targets[i], scores[i]);
        assert_eq!(gh1_f64[i].grad.to_bits(), (eg * weights[i]).to_bits());
        assert_eq!(gh1_f64[i].hess.to_bits(), (eh * weights[i]).to_bits());
    }

    let mut gh1_f32 = vec![GradHess::default(); targets.len()];
    compute_mape_gradients(
        &scores,
        FloatSlice::F64(&targets),
        Some(FloatSlice::F64(&weights)),
        &mut gh1_f32,
        &pool1,
    )
    .expect("mape grads f32");
    for i in 0..targets.len() {
        assert_eq!(gh1_f32[i].grad, gh1_f64[i].grad as f32);
        assert_eq!(gh1_f32[i].hess, gh1_f64[i].hess as f32);
    }

    let eval1 = eval_mape_loss(
        &scores,
        FloatSlice::F64(&targets),
        Some(FloatSlice::F64(&weights)),
        &det,
        &pool1,
    )
    .expect("eval mape 1T");
    let eval4 = eval_mape_loss(
        &scores,
        FloatSlice::F64(&targets),
        Some(FloatSlice::F64(&weights)),
        &det,
        &pool4,
    )
    .expect("eval mape 4T");
    assert_eq!(eval1.to_bits(), eval4.to_bits());
    let expected_eval: f64 = scores
        .iter()
        .zip(&targets)
        .zip(&weights)
        .map(|((&s, &y), &w)| w * ((s - y).abs() / y.abs().max(1.0)))
        .sum::<f64>()
        / weights.iter().sum::<f64>();
    assert!((eval1 - expected_eval).abs() <= 1e-13 * expected_eval.max(1.0));
}

#[test]
fn oracle_multiclass_ova_kernels_fd_optimality_and_determinism() {
    let pool1 = ThreadPool::new(1).expect("pool1");
    let pool4 = ThreadPool::new(4).expect("pool4");
    let det = DeterminismConfig::default();
    let k = 4u32;
    let ku = k as usize;
    let n = 64usize;

    let mut rng = Xoshiro256PlusPlus::from_seed(0x0FA0_1234);
    let mut targets = Vec::with_capacity(n);
    let mut weights = Vec::with_capacity(n);
    let mut scores = Vec::with_capacity(n * ku);

    for r in 0..n {
        targets.push((r % ku) as f64);
        weights.push(0.25 + rng.next_f64() * 3.0);
        for c in 0..ku {
            let s = match (r, c) {
                (0, 0) => 500.0,
                (0, 1) => -500.0,
                (1, 0) => -0.0,
                (1, 1) => 0.0,
                _ => (rng.next_f64() * 2.0 - 1.0) * 6.0,
            };
            scores.push(s);
        }
    }

    // Independent per-sample OVA loss + finite-difference 1st & 2nd derivative check
    let brute_ova_loss_row = |row_s: &[f64], true_cls: usize| -> f64 {
        row_s
            .iter()
            .enumerate()
            .map(|(c, &s)| {
                let z = if c == true_cls { 1.0 } else { 0.0 };
                // Exact numerically stable binary logloss: max(s, 0) - z*s + ln(1 + exp(-|s|))
                s.max(0.0) - z * s + (-s.abs()).exp().ln_1p()
            })
            .sum()
    };

    for r in 0..8 {
        let row_s = &scores[r * ku..(r + 1) * ku];
        let tc = targets[r] as usize;
        let actual = multiclass_ova_loss_sample(row_s, tc);
        let expected = brute_ova_loss_row(row_s, tc);
        assert!(
            (actual - expected).abs() <= 1e-13 * expected.max(1.0),
            "row {r} ova loss mismatch: actual={actual} expected={expected}"
        );
    }

    // Init scores optimality: logit(p_c)
    let init1 = multiclass_ova_init_scores(
        FloatSlice::F64(&targets),
        Some(FloatSlice::F64(&weights)),
        k,
        &det,
        &pool1,
    )
    .expect("ova init 1T");
    let init4 = multiclass_ova_init_scores(
        FloatSlice::F64(&targets),
        Some(FloatSlice::F64(&weights)),
        k,
        &det,
        &pool4,
    )
    .expect("ova init 4T");
    assert_eq!(init1.len(), ku);
    for c in 0..ku {
        assert_eq!(init1[c].to_bits(), init4[c].to_bits());
        let w_pos: f64 = targets
            .iter()
            .zip(&weights)
            .filter(|&(&y, _)| y as usize == c)
            .map(|(_, &w)| w)
            .sum();
        let w_tot: f64 = weights.iter().sum();
        let p = w_pos / w_tot;
        let expected_logit = (p / (1.0 - p)).ln();
        assert!(
            (init1[c] - expected_logit).abs() <= 1e-13,
            "class {c} init logit mismatch: {} vs {}",
            init1[c],
            expected_logit
        );
    }

    // Full + per-class gradients (GradHessF64) vs independent analytical + FD oracle + 1T == 4T
    let mut gh1 = vec![GradHessF64::default(); n * ku];
    let mut gh4 = vec![GradHessF64::default(); n * ku];
    compute_multiclass_ova_gradients(
        &scores,
        FloatSlice::F64(&targets),
        Some(FloatSlice::F64(&weights)),
        k,
        &mut gh1,
        &pool1,
    )
    .expect("ova grads 1T");
    compute_multiclass_ova_gradients(
        &scores,
        FloatSlice::F64(&targets),
        Some(FloatSlice::F64(&weights)),
        k,
        &mut gh4,
        &pool4,
    )
    .expect("ova grads 4T");
    for i in 0..gh1.len() {
        assert_eq!(gh1[i].grad.to_bits(), gh4[i].grad.to_bits());
        assert_eq!(gh1[i].hess.to_bits(), gh4[i].hess.to_bits());
    }

    for c in 0..ku {
        let mut class_gh = vec![GradHessF64::default(); n];
        compute_multiclass_ova_gradients_for_class(
            &scores,
            FloatSlice::F64(&targets),
            Some(FloatSlice::F64(&weights)),
            k,
            c,
            &mut class_gh,
            &pool4,
        )
        .expect("ova grads for class");
        for r in 0..n {
            // Output layout for `compute_multiclass_ova_gradients` is row-major [r * K + c] or class-major?
            // Let's verify against exact formula!
            let s = scores[r * ku + c];
            let z = if targets[r] as usize == c { 1.0 } else { 0.0 };
            let p = if s >= 0.0 {
                1.0 / (1.0 + (-s).exp())
            } else {
                let e = s.exp();
                e / (1.0 + e)
            };
            let w = weights[r];
            let exp_g = w * (p - z);
            let exp_h = w * (p * (1.0 - p)).max(arborsum_core::BINARY_LOGLOSS_HESS_FLOOR);

            // Check class-major or row-major consistency between full & per-class
            assert!(
                (class_gh[r].grad - exp_g).abs() <= 1e-13 * exp_g.abs().max(1.0),
                "class_gh[{r}] grad mismatch: {} vs {exp_g}",
                class_gh[r].grad
            );
            assert!(
                (class_gh[r].hess - exp_h).abs() <= 1e-13 * exp_h.abs().max(1.0),
                "class_gh[{r}] hess mismatch: {} vs {exp_h}",
                class_gh[r].hess
            );
            assert_eq!(
                class_gh[r].grad.to_bits(),
                gh1[c * n + r].grad.to_bits(),
                "full (class-major) vs per-class grad bits mismatch at r={r}, c={c}"
            );
            assert_eq!(
                class_gh[r].hess.to_bits(),
                gh1[c * n + r].hess.to_bits(),
                "full (class-major) vs per-class hess bits mismatch at r={r}, c={c}"
            );

            // Finite-difference check on moderate rows
            if (2..6).contains(&r) {
                let eps = 1e-5;
                let mut row_p = scores[r * ku..(r + 1) * ku].to_vec();
                let mut row_m = row_p.clone();
                row_p[c] += eps;
                row_m[c] -= eps;
                let tc = targets[r] as usize;
                let l0 = brute_ova_loss_row(&scores[r * ku..(r + 1) * ku], tc);
                let lp = brute_ova_loss_row(&row_p, tc);
                let lm = brute_ova_loss_row(&row_m, tc);
                let fd_g = w * (lp - lm) / (2.0 * eps);
                let fd_h = w * (lp - 2.0 * l0 + lm) / (eps * eps);
                assert!((class_gh[r].grad - fd_g).abs() <= 1e-6 * w);
                if p * (1.0 - p) > arborsum_core::BINARY_LOGLOSS_HESS_FLOOR * 10.0 {
                    assert!((class_gh[r].hess - fd_h).abs() <= 1e-4 * w);
                }
            }
        }
    }

    let loss1 = eval_multiclass_ova_loss(
        &scores,
        FloatSlice::F64(&targets),
        Some(FloatSlice::F64(&weights)),
        k,
        &det,
        &pool1,
    )
    .expect("eval ova 1T");
    let loss4 = eval_multiclass_ova_loss(
        &scores,
        FloatSlice::F64(&targets),
        Some(FloatSlice::F64(&weights)),
        k,
        &det,
        &pool4,
    )
    .expect("eval ova 4T");
    assert_eq!(loss1.to_bits(), loss4.to_bits());
    let brute_total: f64 = (0..n)
        .map(|r| {
            weights[r] * brute_ova_loss_row(&scores[r * ku..(r + 1) * ku], targets[r] as usize)
        })
        .sum::<f64>()
        / weights.iter().sum::<f64>();
    assert!((loss1 - brute_total).abs() <= 1e-13 * brute_total.max(1.0));
}

/// Independent $O(m^2)$ dense log-space Neumann-matrix oracle for XE-NDCG:
/// Forms $T_{ij} = \exp(s_i - \log\sum_{k \ne j} \exp(s_k))$ for $i \ne j$, $0$ for $i = j$,
/// and evaluates $g = (I + T + T^2) t^{(1)}$ directly via matrix-vector multiplication.
fn brute_force_xendcg_query_oracle(
    q_scores: &[f64],
    q_targets: &[f64],
    w_q: f64,
    seed: u64,
    iter_idx: u64,
    query_idx: u64,
) -> Vec<(f64, f64)> {
    let m = q_scores.len();
    let min_rel = q_targets.iter().copied().fold(f64::INFINITY, f64::min);
    let max_rel = q_targets.iter().copied().fold(f64::NEG_INFINITY, f64::max);
    if m <= 1 || min_rel == max_rel || w_q == 0.0 {
        return vec![(0.0, 0.0); m];
    }

    let s_max = q_scores.iter().copied().fold(f64::NEG_INFINITY, f64::max);
    let log_z = s_max
        + q_scores
            .iter()
            .map(|&s| (s - s_max).exp())
            .sum::<f64>()
            .ln();

    // Softmax rho_j and (1 - rho_j) computed stably in log-space
    let rho: Vec<f64> = q_scores.iter().map(|&s| (s - log_z).exp()).collect();
    let log_z_minus_j: Vec<f64> = (0..m)
        .map(|j| {
            let sm = q_scores
                .iter()
                .enumerate()
                .filter(|&(k, _)| k != j)
                .map(|(_, &s)| s)
                .fold(f64::NEG_INFINITY, f64::max);
            sm + q_scores
                .iter()
                .enumerate()
                .filter(|&(k, _)| k != j)
                .map(|(_, &s)| (s - sm).exp())
                .sum::<f64>()
                .ln()
        })
        .collect();

    // Stateless query RNG draws gamma_j in [0, 1)
    let mut rng = xendcg_query_rng(seed, iter_idx, query_idx);
    let mut phi = vec![0.0_f64; m];
    let mut s_phi = 0.0_f64;
    for j in 0..m {
        let gamma = rng.next_f64();
        let rel = q_targets[j] as u32;
        phi[j] = ((1u64 << rel) as f64) - gamma;
        s_phi += phi[j];
    }

    let t1: Vec<f64> = (0..m).map(|j| rho[j] - phi[j] / s_phi).collect();

    // Build dense m x m matrix T where T[i][j] = exp(s_i - log_z_minus_j[j]) for i != j
    let mut t_mat = vec![vec![0.0_f64; m]; m];
    for i in 0..m {
        for j in 0..m {
            if i != j {
                t_mat[i][j] = (q_scores[i] - log_z_minus_j[j]).exp();
            }
        }
    }

    let matvec = |v: &[f64]| -> Vec<f64> {
        (0..m)
            .map(|i| (0..m).map(|j| t_mat[i][j] * v[j]).sum::<f64>())
            .collect()
    };

    let t2 = matvec(&t1);
    let t3 = matvec(&t2);

    (0..m)
        .map(|j| {
            let g = t1[j] + t2[j] + t3[j];
            // 1 - rho_j = exp(log_z_minus_j[j] - log_z)
            let one_minus_rho = (log_z_minus_j[j] - log_z).exp();
            let h = (rho[j] * one_minus_rho).max(GLM_HESS_FLOOR);
            (g * w_q, h * w_q)
        })
        .collect()
}

#[test]
fn oracle_xendcg_kernels_dense_neumann_extreme_gaps_and_determinism() {
    let pool1 = ThreadPool::new(1).expect("pool1");
    let pool4 = ThreadPool::new(4).expect("pool4");

    // Mix of normal queries, extreme score gap (> 800, forcing tail-shift underflow path),
    // single-doc degenerate query, constant-relevance query, and zero-weight query.
    let groups = vec![5u32, 4, 1, 3, 4, 6];
    let n: usize = groups.iter().map(|&g| g as usize).sum();
    let scores = vec![
        // Q0: moderate scores
        0.5, -1.2, 2.3, 0.0, -0.4,
        // Q1: extreme score gap s_max - s_second = 900.0 (exp(-900) == 0.0!)
        900.0, 0.0, -0.5, 0.25, // Q2: single doc (degenerate -> 0)
        1.5,  // Q3: constant relevance (degenerate -> 0)
        0.1, 0.2, 0.3, // Q4: zero query weight (degenerate -> 0)
        1.0, 2.0, -1.0, 0.5, // Q5: negative extreme & +/-0.0
        -500.0, -500.5, -501.0, -0.0, 0.0, 1.0,
    ];
    let targets = vec![
        3.0, 0.0, 4.0, 1.0, 2.0, // Q0
        2.0, 0.0, 3.0, 1.0, // Q1
        2.0, // Q2
        2.0, 2.0, 2.0, // Q3
        0.0, 1.0, 2.0, 3.0, // Q4
        0.0, 1.0, 0.0, 4.0, 2.0, 3.0, // Q5
    ];
    let weights = vec![
        1.5, 1.5, 1.5, 1.5, 1.5, // Q0
        2.0, 2.0, 2.0, 2.0, // Q1
        1.0, // Q2
        3.0, 3.0, 3.0, // Q3
        0.0, 0.0, 0.0, 0.0, // Q4
        0.75, 0.75, 0.75, 0.75, 0.75, 0.75, // Q5
    ];
    assert_eq!(scores.len(), n);

    let seed = 0xDEAD_BEEF_CAFE;
    let iter_idx = 7u64;

    let mut gh1 = vec![GradHessF64::default(); n];
    let mut gh4 = vec![GradHessF64::default(); n];
    let mut scratch1 = LambdaRankScratch::try_new(groups.len(), 6, 1).expect("scratch1");
    let mut scratch4 = LambdaRankScratch::try_new(groups.len(), 6, 4).expect("scratch4");

    compute_xendcg_gradients_with_scratch(
        &scores,
        FloatSlice::F64(&targets),
        Some(FloatSlice::F64(&weights)),
        &groups,
        seed,
        iter_idx,
        &mut gh1,
        &mut scratch1,
        &pool1,
    )
    .expect("xendcg 1T");
    compute_xendcg_gradients_with_scratch(
        &scores,
        FloatSlice::F64(&targets),
        Some(FloatSlice::F64(&weights)),
        &groups,
        seed,
        iter_idx,
        &mut gh4,
        &mut scratch4,
        &pool4,
    )
    .expect("xendcg 4T");

    let mut gh_alloc = vec![GradHessF64::default(); n];
    compute_xendcg_gradients(
        &scores,
        FloatSlice::F64(&targets),
        Some(FloatSlice::F64(&weights)),
        &groups,
        seed,
        iter_idx,
        &mut gh_alloc,
        &pool4,
    )
    .expect("xendcg alloc");

    for i in 0..n {
        assert_eq!(
            gh1[i].grad.to_bits(),
            gh4[i].grad.to_bits(),
            "xendcg 1T==4T grad"
        );
        assert_eq!(
            gh1[i].hess.to_bits(),
            gh4[i].hess.to_bits(),
            "xendcg 1T==4T hess"
        );
        assert_eq!(
            gh1[i].grad.to_bits(),
            gh_alloc[i].grad.to_bits(),
            "xendcg scratch==alloc"
        );
        assert_eq!(
            gh1[i].hess.to_bits(),
            gh_alloc[i].hess.to_bits(),
            "xendcg scratch==alloc"
        );
    }

    // Compare each query against independent dense Neumann matrix oracle + zero-sum invariant
    let mut offset = 0usize;
    for (q_idx, &glen) in groups.iter().enumerate() {
        let m = glen as usize;
        let oracle = brute_force_xendcg_query_oracle(
            &scores[offset..offset + m],
            &targets[offset..offset + m],
            weights[offset],
            seed,
            iter_idx,
            q_idx as u64,
        );
        let mut grad_sum = 0.0_f64;
        for j in 0..m {
            let act = gh1[offset + j];
            let (og, oh) = oracle[j];
            assert!(act.grad.is_finite() && act.hess.is_finite());
            assert!(
                (act.grad - og).abs() <= 1e-12 * og.abs().max(1.0),
                "Q{q_idx}[{j}] grad mismatch: actual={} oracle={og}",
                act.grad
            );
            assert!(
                (act.hess - oh).abs() <= 1e-12 * oh.abs().max(1.0),
                "Q{q_idx}[{j}] hess mismatch: actual={} oracle={oh}",
                act.hess
            );
            grad_sum += act.grad;
        }
        assert!(
            grad_sum.abs() <= 1e-12,
            "Q{q_idx} zero-sum <g, 1> invariant violated: sum={grad_sum:e}"
        );
        offset += m;
    }
}

// ============================================================================
// 4. Independent Scalar Tree-Walker Oracle for `predict_leaf_*` & `visit_leaf_block_seq`
// ============================================================================

fn brute_force_walk_leaf_id(tree: &FlatTree, row: &[f64]) -> u32 {
    let nodes = tree.nodes();
    let bitsets = tree.cat_bitsets();
    let mut idx = 0usize;
    loop {
        let node = &nodes[idx];
        if node.is_leaf() {
            return node.leaf_id();
        }
        let val = row[node.feature as usize];
        let go_left = if val.is_nan() {
            node.default_left()
        } else if node.is_categorical() {
            let cat = val as i64;
            if cat < 0 {
                false
            } else {
                let c = cat as usize;
                let word = c / 64;
                let bit = c % 64;
                let start = node.cat_bitset_offset as usize;
                let len = node.cat_bitset_words as usize;
                if word < len {
                    (bitsets[start + word] & (1u64 << bit)) != 0
                } else {
                    false
                }
            }
        } else {
            val <= node.threshold_or_value
        };
        idx = if go_left {
            node.left_child as usize
        } else {
            node.right_child_or_leaf_id as usize
        };
    }
}

#[test]
fn oracle_predict_leaf_and_visit_leaf_block_seq_all_views_and_poison_stride() {
    // Tree 1: mixed numerical + categorical + NaN routing (default_left true & false) + subnormal threshold
    let sub_thresh = f64::MIN_POSITIVE * 0.5;
    let nodes = vec![
        // 0: f0 <= 0.0 (default_left = true) -> left 1, right 2
        TreeNode::numerical_split(0, 0.0, 1, 2, true, 0),
        // 1: f1 categorical in {1, 3} (bitset word 0b1010 = 10, default_left = false) -> left 3, right 4
        TreeNode::categorical_split(1, 0, 1, 3, 4, false, 1),
        // 2: f2 <= sub_thresh (default_left = false) -> left 5, right 6
        TreeNode::numerical_split(2, sub_thresh, 5, 6, false, 1),
        TreeNode::leaf(-10.0, 0, 2),
        TreeNode::leaf(-2.0, 1, 2),
        TreeNode::leaf(3.0, 2, 2),
        TreeNode::leaf(9.0, 3, 2),
    ];
    let mixed_tree = FlatTree::try_new(3, &nodes, None, vec![0b1010_u64]).expect("mixed tree");

    // Tree 2: pure numerical tree (exercises numerical fast-path in visit_validated_leaf_matrix_seq)
    let num_nodes = vec![
        TreeNode::numerical_split(0, 1e-50, 1, 2, false, 0),
        TreeNode::numerical_split(2, -1e8, 3, 4, true, 1),
        TreeNode::leaf(5.0, 2, 1),
        TreeNode::leaf(1.0, 0, 2),
        TreeNode::leaf(2.0, 1, 2),
    ];
    let num_tree = FlatTree::try_new(3, &num_nodes, None, Vec::new()).expect("num tree");

    // Tree 3: single-leaf tree (max_depth == 0 fast path)
    let leaf_only_tree =
        FlatTree::try_new(3, &[TreeNode::leaf(42.0, 0, 0)], None, Vec::new()).expect("leaf tree");

    // Build adversarial dataset (n_rows = 12, n_cols = 3)
    let rows_f64: Vec<[f64; 3]> = vec![
        [-0.0, 1.0, 0.0],
        [0.0, 2.0, sub_thresh],
        [f64::NAN, 3.0, 1e13],
        [f64::NAN, f64::NAN, 1e-50],
        [1e-50, 0.0, sub_thresh * 0.5],
        [1e8, 1.0, sub_thresh * 2.0],
        [1e13, 3.0, f64::NAN],
        [-1e13, 0.0, -1e9],
        [-1e-50, 1.0, -1e8],
        [0.0, 0.0, 0.0],
        [2.0, 0.0, -2e8],
        [f64::MIN_POSITIVE * 0.25, 3.0, 0.0],
    ];
    let n_rows = rows_f64.len();
    let n_cols = 3usize;
    let rm_f64_data: Vec<f64> = rows_f64.iter().flat_map(|r| *r).collect();
    let rm_f32_data: Vec<f32> = rm_f64_data.iter().map(|&v| v as f32).collect();

    // Packed ColMajor (f64 & f32)
    let mut cm_f64_packed = vec![0.0_f64; n_rows * n_cols];
    let mut cm_f32_packed = vec![0.0_f32; n_rows * n_cols];
    for c in 0..n_cols {
        for r in 0..n_rows {
            cm_f64_packed[c * n_rows + r] = rows_f64[r][c];
            cm_f32_packed[c * n_rows + r] = rows_f64[r][c] as f32;
        }
    }

    // Strided ColMajor with +/-inf & NaN poison in padding slots!
    let stride = n_rows + 5;
    let mut cm_f64_strided = vec![f64::INFINITY; stride * n_cols];
    let mut cm_f32_strided = vec![f32::NEG_INFINITY; stride * n_cols];
    for c in 0..n_cols {
        for r in 0..n_rows {
            cm_f64_strided[c * stride + r] = rows_f64[r][c];
            cm_f32_strided[c * stride + r] = rows_f64[r][c] as f32;
        }
        // Mix -inf and NaN in stride padding
        cm_f64_strided[c * stride + n_rows] = f64::NEG_INFINITY;
        cm_f64_strided[c * stride + n_rows + 1] = f64::NAN;
        cm_f32_strided[c * stride + n_rows] = f32::INFINITY;
        cm_f32_strided[c * stride + n_rows + 1] = f32::NAN;
    }

    // CSR (omitting exact 0.0 entries)
    let mut indptr = vec![0usize; n_rows + 1];
    let mut indices = Vec::new();
    let mut vals_f64 = Vec::new();
    let mut vals_f32 = Vec::new();
    for (r, row) in rows_f64.iter().enumerate() {
        for (c, &v) in row.iter().enumerate() {
            if v != 0.0 || v.is_nan() {
                indices.push(c as u32);
                vals_f64.push(v);
                vals_f32.push(v as f32);
            }
        }
        indptr[r + 1] = indices.len();
    }

    let rm_f64 = RowMajorView::try_new(&rm_f64_data, n_rows, n_cols).expect("rm_f64");
    let rm_f32 = RowMajorView::try_new(&rm_f32_data, n_rows, n_cols).expect("rm_f32");
    let cm_f64_p = ColMajorView::try_new(&cm_f64_packed, n_rows, n_cols).expect("cm_f64_p");
    let cm_f32_p = ColMajorView::try_new(&cm_f32_packed, n_rows, n_cols).expect("cm_f32_p");
    let cm_f64_s =
        ColMajorView::try_new_strided(&cm_f64_strided, n_rows, n_cols, stride).expect("cm_f64_s");
    let cm_f32_s =
        ColMajorView::try_new_strided(&cm_f32_strided, n_rows, n_cols, stride).expect("cm_f32_s");
    let csr_f64 = CsrView::try_new(n_rows, n_cols, &indptr, &indices, &vals_f64).expect("csr_f64");
    let csr_f32 = CsrView::try_new(n_rows, n_cols, &indptr, &indices, &vals_f32).expect("csr_f32");

    for (tname, tree) in [
        ("mixed", &mixed_tree),
        ("numerical", &num_tree),
        ("leaf_only", &leaf_only_tree),
    ] {
        let oracle_f64: Vec<u32> = rows_f64
            .iter()
            .map(|r| brute_force_walk_leaf_id(tree, r))
            .collect();
        let oracle_f32: Vec<u32> = rows_f64
            .iter()
            .map(|r| {
                let r32_as_f64 = [
                    f64::from(r[0] as f32),
                    f64::from(r[1] as f32),
                    f64::from(r[2] as f32),
                ];
                brute_force_walk_leaf_id(tree, &r32_as_f64)
            })
            .collect();

        // Single-row APIs
        for r in 0..n_rows {
            assert_eq!(
                tree.predict_leaf_f64(&rows_f64[r]).expect("leaf_f64"),
                oracle_f64[r],
                "{tname}: predict_leaf_f64 row {r}"
            );
            let r32 = [
                rows_f64[r][0] as f32,
                rows_f64[r][1] as f32,
                rows_f64[r][2] as f32,
            ];
            assert_eq!(
                tree.predict_leaf_f32(&r32).expect("leaf_f32"),
                oracle_f32[r],
                "{tname}: predict_leaf_f32 row {r}"
            );
        }

        // All 8 views (6 RowBlockView variants including packed + strided ColMajor)
        let f64_views: [(&str, RowBlockView<'_>); 4] = [
            ("RowMajorF64", rm_f64.into()),
            ("ColMajorF64_packed", cm_f64_p.into()),
            ("ColMajorF64_strided", cm_f64_s.into()),
            ("CsrF64", csr_f64.into()),
        ];
        for (vname, view) in f64_views {
            let mut out = vec![LEAF_NODE_INDEX; n_rows];
            tree.predict_leaf_block_seq_into(view, &mut out)
                .expect("predict_leaf_block_seq_into");
            assert_eq!(
                out, oracle_f64,
                "{tname}/{vname} predict_leaf_block_seq_into"
            );

            let mut visited = Vec::with_capacity(n_rows);
            tree.visit_leaf_block_seq(view, |row_idx, leaf_id| visited.push((row_idx, leaf_id)))
                .expect("visit_leaf_block_seq");
            let expected_visits: Vec<(usize, u32)> =
                oracle_f64.iter().copied().enumerate().collect();
            assert_eq!(
                visited, expected_visits,
                "{tname}/{vname} visit_leaf_block_seq"
            );
        }

        let f32_views: [(&str, RowBlockView<'_>); 4] = [
            ("RowMajorF32", rm_f32.into()),
            ("ColMajorF32_packed", cm_f32_p.into()),
            ("ColMajorF32_strided", cm_f32_s.into()),
            ("CsrF32", csr_f32.into()),
        ];
        for (vname, view) in f32_views {
            let mut out = vec![LEAF_NODE_INDEX; n_rows];
            tree.predict_leaf_block_seq_into(view, &mut out)
                .expect("predict_leaf_block_seq_into f32");
            assert_eq!(
                out, oracle_f32,
                "{tname}/{vname} predict_leaf_block_seq_into"
            );

            let mut visited = Vec::with_capacity(n_rows);
            tree.visit_leaf_block_seq(view, |row_idx, leaf_id| visited.push((row_idx, leaf_id)))
                .expect("visit_leaf_block_seq f32");
            let expected_visits: Vec<(usize, u32)> =
                oracle_f32.iter().copied().enumerate().collect();
            assert_eq!(
                visited, expected_visits,
                "{tname}/{vname} visit_leaf_block_seq"
            );
        }
    }

    // +/-inf in logical data must fail upfront leaving `out` untouched and invoking `visitor` 0 times
    let bad_data = [0.0_f64, 1.0, 2.0, f64::INFINITY, 1.0, 0.0];
    let bad_view = RowMajorView::try_new(&bad_data, 2, 3).expect("bad_view");
    let mut sentinel_out = vec![999u32, 888u32];
    let err = mixed_tree.predict_leaf_block_seq_into(bad_view.into(), &mut sentinel_out);
    assert!(matches!(err, Err(ArborError::InvalidFloat { .. })));
    assert_eq!(sentinel_out, vec![999u32, 888u32]);

    let mut visit_calls = 0usize;
    let err_v = mixed_tree.visit_leaf_block_seq(bad_view.into(), |_, _| visit_calls += 1);
    assert!(matches!(err_v, Err(ArborError::InvalidFloat { .. })));
    assert_eq!(visit_calls, 0);
}

// ============================================================================
// 5. Packed & Strided `ColMajorView` Streaming Quantization Parity vs `RowMajorView`
// ============================================================================

fn stream_quantize_blocks(
    blocks: &[RowBlockView<'_>],
    kinds: &[FeatureKind],
    binning: BinningConfig,
    det: DeterminismConfig,
    pool: &ThreadPool,
) -> (QuantizedDataset, arborsum_core::BinMappers) {
    let mut p1 = StreamingRowBlockBuilder::try_new(kinds.to_vec(), binning, det).expect("p1");
    for &b in blocks {
        p1.push_pass1(b, pool).expect("push_pass1");
    }
    let mut p2 = p1.finish_pass1(pool).expect("finish_pass1");
    for &b in blocks {
        p2.push_pass2(b, pool).expect("push_pass2");
    }
    p2.finish().expect("finish_pass2")
}

#[test]
fn oracle_col_major_packed_and_strided_streaming_quantization_parity() {
    let pool1 = ThreadPool::new(1).expect("pool1");
    let pool4 = ThreadPool::new(4).expect("pool4");
    let n_rows = 310usize;
    let n_cols = 5usize;
    let kinds = vec![
        FeatureKind::Numerical, // col 0: dense adversarial scales + subnormals + NaN + +/-0.0
        FeatureKind::Numerical, // col 1: sparse (90% zero)
        FeatureKind::Categorical { cardinality: 6 }, // col 2: categorical + NaN
        FeatureKind::Numerical, // col 3: constant (trivial)
        FeatureKind::Numerical, // col 4: wide dynamic range 1e-50..1e13
    ];

    let mut rng = Xoshiro256PlusPlus::from_seed(0xC01A_4A01);
    let mut rm_f64 = vec![0.0_f64; n_rows * n_cols];
    let mut rm_f32 = vec![0.0_f32; n_rows * n_cols];

    for r in 0..n_rows {
        let c0 = match r % 19 {
            0 => f64::NAN,
            1 => -0.0,
            2 => 0.0,
            3 => f64::MIN_POSITIVE * 0.25,
            4 => 1e-50,
            5 => -1e-9,
            6 => 1e8,
            7 => -1e13,
            _ => (rng.next_f64() * 2.0 - 1.0) * 100.0,
        };
        let c1 = if r % 10 == 0 {
            (r as f64) * 0.5 + 1.0
        } else if r % 20 == 5 {
            -0.0
        } else {
            0.0
        };
        let c2 = if r % 17 == 0 {
            f64::NAN
        } else {
            (r % 6) as f64
        };
        let c3 = 7.25_f64;
        let c4 = match r % 7 {
            0 => -1e13,
            1 => -1e-50,
            2 => 0.0,
            3 => 1e-9,
            4 => 1e-50,
            5 => 1e8,
            _ => 1e13,
        };

        let row = [c0, c1, c2, c3, c4];
        for c in 0..n_cols {
            rm_f64[r * n_cols + c] = row[c];
            rm_f32[r * n_cols + c] = row[c] as f32;
        }
    }

    // Build packed ColMajor & strided ColMajor (with +/-inf poison in padding!) for BOTH f64 and f32
    let mut cm_f64_packed = vec![0.0_f64; n_rows * n_cols];
    let mut cm_f32_packed = vec![0.0_f32; n_rows * n_cols];
    let full_stride = n_rows + 13;
    let mut cm_f64_strided = vec![f64::INFINITY; full_stride * n_cols];
    let mut cm_f32_strided = vec![f32::NEG_INFINITY; full_stride * n_cols];
    for c in 0..n_cols {
        for r in 0..n_rows {
            let v64 = rm_f64[r * n_cols + c];
            let v32 = rm_f32[r * n_cols + c];
            cm_f64_packed[c * n_rows + r] = v64;
            cm_f32_packed[c * n_rows + r] = v32;
            cm_f64_strided[c * full_stride + r] = v64;
            cm_f32_strided[c * full_stride + r] = v32;
        }
        cm_f64_strided[c * full_stride + n_rows] = f64::NEG_INFINITY;
        cm_f64_strided[c * full_stride + n_rows + 1] = f64::NAN;
        cm_f32_strided[c * full_stride + n_rows] = f32::INFINITY;
        cm_f32_strided[c * full_stride + n_rows + 1] = f32::NAN;
    }

    let binning = BinningConfig {
        max_bin: 32,
        subsample_for_bin: 128,
        min_data_in_bin: 3,
        sparse_threshold: 0.7,
        ..BinningConfig::default()
    };
    let det = DeterminismConfig {
        deterministic: true,
        seed: 0xB1A5_7777,
        ..DeterminismConfig::default()
    };

    // Split into 3 uneven row blocks: 0..73, 73..211, 211..310
    let splits = [0..73usize, 73..211, 211..n_rows];

    // --- F64 streaming parity: RowMajor vs ColMajor packed vs ColMajor strided (1T & 4T) ---
    {
        let rm_full = RowMajorView::try_new(&rm_f64, n_rows, n_cols).expect("rm_f64");
        let cm_p_full = ColMajorView::try_new(&cm_f64_packed, n_rows, n_cols).expect("cm_p");
        let cm_s_full = ColMajorView::try_new_strided(&cm_f64_strided, n_rows, n_cols, full_stride)
            .expect("cm_s");

        // Packed per-block ColMajor (each block itself has col_stride == block_rows)
        let mut packed_block_bufs: Vec<Vec<f64>> = Vec::new();
        for range in &splits {
            let br = range.len();
            let mut buf = vec![0.0_f64; br * n_cols];
            for c in 0..n_cols {
                for (i, r) in range.clone().enumerate() {
                    buf[c * br + i] = rm_f64[r * n_cols + c];
                }
            }
            packed_block_bufs.push(buf);
        }

        let rm_blocks: Vec<RowBlockView<'_>> = splits
            .iter()
            .map(|rg| rm_full.slice_rows(rg.clone()).expect("rm slice").into())
            .collect();
        let cm_packed_blocks: Vec<RowBlockView<'_>> = splits
            .iter()
            .enumerate()
            .map(|(idx, rg)| {
                ColMajorView::try_new(&packed_block_bufs[idx], rg.len(), n_cols)
                    .expect("cm packed block")
                    .into()
            })
            .collect();
        // Slicing a packed ColMajorView yields a strided ColMajorView; slicing the poisoned strided one also yields strided!
        let cm_sliced_blocks: Vec<RowBlockView<'_>> = splits
            .iter()
            .map(|rg| cm_p_full.slice_rows(rg.clone()).expect("cm_p slice").into())
            .collect();
        let cm_poison_strided_blocks: Vec<RowBlockView<'_>> = splits
            .iter()
            .map(|rg| cm_s_full.slice_rows(rg.clone()).expect("cm_s slice").into())
            .collect();

        let (ds_rm_1, map_rm_1) = stream_quantize_blocks(&rm_blocks, &kinds, binning, det, &pool1);
        let (ds_rm_4, map_rm_4) = stream_quantize_blocks(&rm_blocks, &kinds, binning, det, &pool4);
        let (ds_cmp_1, map_cmp_1) =
            stream_quantize_blocks(&cm_packed_blocks, &kinds, binning, det, &pool1);
        let (ds_cmp_4, map_cmp_4) =
            stream_quantize_blocks(&cm_packed_blocks, &kinds, binning, det, &pool4);
        let (ds_cms_4, map_cms_4) =
            stream_quantize_blocks(&cm_sliced_blocks, &kinds, binning, det, &pool4);
        let (ds_cmps_1, map_cmps_1) =
            stream_quantize_blocks(&cm_poison_strided_blocks, &kinds, binning, det, &pool1);
        let (ds_cmps_4, map_cmps_4) =
            stream_quantize_blocks(&cm_poison_strided_blocks, &kinds, binning, det, &pool4);

        for (label, ds, mappers) in [
            ("f64 rm 4T", &ds_rm_4, &map_rm_4),
            ("f64 col_packed 1T", &ds_cmp_1, &map_cmp_1),
            ("f64 col_packed 4T", &ds_cmp_4, &map_cmp_4),
            ("f64 col_sliced 4T", &ds_cms_4, &map_cms_4),
            ("f64 col_poison_strided 1T", &ds_cmps_1, &map_cmps_1),
            ("f64 col_poison_strided 4T", &ds_cmps_4, &map_cmps_4),
        ] {
            assert_eq!(
                mappers, &map_rm_1,
                "{label}: BinMappers mismatch vs RowMajor 1T"
            );
            assert_eq!(
                ds, &ds_rm_1,
                "{label}: QuantizedDataset mismatch vs RowMajor 1T"
            );
            for r in 0..n_rows {
                for c in 0..n_cols {
                    assert_eq!(
                        ds.bin_at(r, c).expect("bin_at"),
                        ds_rm_1.bin_at(r, c).expect("bin_at"),
                        "{label}: bin_at({r}, {c}) mismatch"
                    );
                }
            }
        }
    }

    // --- F32 streaming parity: RowMajor vs ColMajor packed vs ColMajor strided (1T & 4T) ---
    {
        let rm_full = RowMajorView::try_new(&rm_f32, n_rows, n_cols).expect("rm_f32");
        let cm_s_full = ColMajorView::try_new_strided(&cm_f32_strided, n_rows, n_cols, full_stride)
            .expect("cm_s_f32");

        let mut packed_block_bufs: Vec<Vec<f32>> = Vec::new();
        for range in &splits {
            let br = range.len();
            let mut buf = vec![0.0_f32; br * n_cols];
            for c in 0..n_cols {
                for (i, r) in range.clone().enumerate() {
                    buf[c * br + i] = rm_f32[r * n_cols + c];
                }
            }
            packed_block_bufs.push(buf);
        }

        let rm_blocks: Vec<RowBlockView<'_>> = splits
            .iter()
            .map(|rg| rm_full.slice_rows(rg.clone()).expect("rm32 slice").into())
            .collect();
        let cm_packed_blocks: Vec<RowBlockView<'_>> = splits
            .iter()
            .enumerate()
            .map(|(idx, rg)| {
                ColMajorView::try_new(&packed_block_bufs[idx], rg.len(), n_cols)
                    .expect("cm32 packed block")
                    .into()
            })
            .collect();
        let cm_strided_blocks: Vec<RowBlockView<'_>> = splits
            .iter()
            .map(|rg| {
                cm_s_full
                    .slice_rows(rg.clone())
                    .expect("cm32_s slice")
                    .into()
            })
            .collect();

        let (ds_rm_1, map_rm_1) = stream_quantize_blocks(&rm_blocks, &kinds, binning, det, &pool1);
        let (ds_cmp_1, map_cmp_1) =
            stream_quantize_blocks(&cm_packed_blocks, &kinds, binning, det, &pool1);
        let (ds_cmp_4, map_cmp_4) =
            stream_quantize_blocks(&cm_packed_blocks, &kinds, binning, det, &pool4);
        let (ds_cms_1, map_cms_1) =
            stream_quantize_blocks(&cm_strided_blocks, &kinds, binning, det, &pool1);
        let (ds_cms_4, map_cms_4) =
            stream_quantize_blocks(&cm_strided_blocks, &kinds, binning, det, &pool4);

        for (label, ds, mappers) in [
            ("f32 col_packed 1T", &ds_cmp_1, &map_cmp_1),
            ("f32 col_packed 4T", &ds_cmp_4, &map_cmp_4),
            ("f32 col_poison_strided 1T", &ds_cms_1, &map_cms_1),
            ("f32 col_poison_strided 4T", &ds_cms_4, &map_cms_4),
        ] {
            assert_eq!(
                mappers, &map_rm_1,
                "{label}: BinMappers mismatch vs RowMajor 1T"
            );
            assert_eq!(
                ds, &ds_rm_1,
                "{label}: QuantizedDataset mismatch vs RowMajor 1T"
            );
        }
    }
}
