//! Independent unpruned naive `f64` oracle suite for ALL 14 `pub fn`s in
//! `arborsum_core::kernels::vector_hist` (`AGENTS.md` §4 Independent-Oracle Rule).
//!
//! Zero helpers are shared with production code:
//! - Column & bundle accumulation oracles materialize logical dense per-row bins and sum directly
//!   in `f64`.
//! - Fixed-block sum oracles independently partition `0..len` into `block_size.max(32)` chunks.
//! - Subtraction & sparse MFB reconstruction oracles evaluate the exact `.sqrt()` 3-trigger
//!   cancellation predicate directly.
//! - Split-scan and oblivious cell-gain oracles compute exact unpruned left prefixes and exact
//!   unpruned right suffixes from scratch with zero subtraction and zero carry-forward caching.
//!
//! Coverage:
//! - All 14 `pub fn`s in `kernels::vector_hist`
//! - Both `GradHess` (`f32`) AND `GradHessF64` (`f64`) across every generic kernel
//! - All 6 `FeatureColumn` encodings (`Trivial`, `DenseU4`, `DenseU8`, `DenseU16`, `SparseU8`,
//!   `SparseU16`) and all 4 `BundledColumn` encodings (`DenseU8`, `DenseU16`, `SparseU8`,
//!   `SparseU16`), contiguous (including odd non-zero start offsets) & indexed (sorted + unsorted)
//! - Mandatory adversarial numerical vectors (`1e-50`, `1e-9`, `1.0`, `1e8`, `1e13`, subnormals,
//!   `±0.0`, `+2^40 / 1.0 / -2^40` drift, `NaN`, `±inf`)
//! - `0`-ULP IEEE-754 bit-exact parity across `Scalar`, `Auto`, `Avx2`, and `Avx512`.

use arborsum_core::kernels::vector_hist::accumulate_oblivious_cell_unconstrained_gains_with_missing;
use arborsum_core::{
    AlignedVec, ArborError, BundledColumn, FeatureColumn, FeatureColumnMeta, FeatureKind, GradHess,
    GradHessF64, GradSample, HistBin, INACTIVE_BUNDLE_BIN_SLOT, KernelBackend, SubtractionStatus,
    VectorUnconstrainedSplitWinner, Xoshiro256PlusPlus, accum_vector_bundle_raw_contiguous,
    accum_vector_bundle_raw_indexed, accumulate_oblivious_cell_unconstrained_gains,
    build_vector_column_histogram_contiguous, build_vector_column_histogram_indexed,
    gather_vector_grads_indexed, merge_vector_histograms_in_place, pack_vector_grads_interleaved,
    reconstruct_vector_most_freq_bin, scan_vector_unconstrained_numerical_split,
    subtract_vector_histograms, subtract_vector_histograms_in_place, sum_vector_grads_contiguous,
    sum_vector_grads_indexed,
};

fn available_backends() -> Vec<KernelBackend> {
    let mut out = vec![KernelBackend::Scalar, KernelBackend::Auto];
    if KernelBackend::Avx2.resolve().is_ok() {
        out.push(KernelBackend::Avx2);
    }
    if KernelBackend::Avx512.resolve().is_ok() {
        out.push(KernelBackend::Avx512);
    }
    out
}

fn make_aligned<T: Copy>(src: &[T]) -> AlignedVec<T, 64> {
    let mut v = AlignedVec::<T, 64>::try_with_capacity(src.len()).expect("aligned vec");
    for &x in src {
        v.try_push(x).expect("aligned push");
    }
    v
}

fn assert_hist_bit_exact(actual: &[HistBin], expected: &[HistBin], ctx: &str) {
    assert_eq!(actual.len(), expected.len(), "{ctx}: len mismatch");
    for (i, (a, e)) in actual.iter().zip(expected.iter()).enumerate() {
        assert_eq!(
            a.sum_grad.to_bits(),
            e.sum_grad.to_bits(),
            "{ctx}[{i}].sum_grad bits: got={:?} exp={:?}",
            a.sum_grad,
            e.sum_grad
        );
        assert_eq!(
            a.sum_hess.to_bits(),
            e.sum_hess.to_bits(),
            "{ctx}[{i}].sum_hess bits: got={:?} exp={:?}",
            a.sum_hess,
            e.sum_hess
        );
    }
}

fn make_meta(num_bins: u16, most_freq_bin: u16, has_missing: bool) -> FeatureColumnMeta {
    FeatureColumnMeta {
        kind: FeatureKind::Numerical,
        num_bins,
        default_bin: most_freq_bin,
        most_freq_bin,
        missing_bin: has_missing.then_some(num_bins.saturating_sub(1)),
        has_missing,
        is_trivial: num_bins <= 1,
        sparse_rate: 0.0,
    }
}

// ============================================================================
// Completely Independent Unpruned Naive f64 Oracles (ZERO Shared Helpers)
// ============================================================================

fn oracle_pack_naive<G: GradSample>(class_major: &[G], n_rows: usize, k_outputs: usize) -> Vec<G> {
    let mut out = vec![G::default(); n_rows * k_outputs];
    for r in 0..n_rows {
        for k in 0..k_outputs {
            out[r * k_outputs + k] = class_major[k * n_rows + r];
        }
    }
    out
}

fn oracle_gather_naive<G: GradSample>(row_gh: &[G], indices: &[u32], k_outputs: usize) -> Vec<G> {
    let mut out = vec![G::default(); indices.len() * k_outputs];
    for (pos, &r) in indices.iter().enumerate() {
        for k in 0..k_outputs {
            out[pos * k_outputs + k] = row_gh[(r as usize) * k_outputs + k];
        }
    }
    out
}

fn oracle_sum_fixed_block_naive<G: GradSample>(
    ordered_gh: &[G],
    len: usize,
    k_outputs: usize,
    block_size: usize,
) -> Vec<HistBin> {
    let mut out = vec![HistBin::zero(); k_outputs];
    if len == 0 {
        return out;
    }
    let bs = block_size.max(32);
    let mut start = 0usize;
    while start < len {
        let end = (start + bs).min(len);
        let mut blk = vec![HistBin::zero(); k_outputs];
        for pos in start..end {
            for k in 0..k_outputs {
                let (g, h) = ordered_gh[pos * k_outputs + k].to_f64_pair();
                blk[k].sum_grad += g;
                blk[k].sum_hess += h;
            }
        }
        for k in 0..k_outputs {
            out[k].sum_grad += blk[k].sum_grad;
            out[k].sum_hess += blk[k].sum_hess;
        }
        start = end;
    }
    out
}

fn oracle_exact_cancelled(parent: HistBin, sibling: HistBin, diff: HistBin) -> bool {
    let dg = diff.sum_grad;
    let dh = diff.sum_hess;
    !dg.is_finite()
        || !dh.is_finite()
        || dh < 0.0
        || (parent.sum_hess > 0.0 && parent.sum_hess > 1_048_576.0 * dh)
        || parent.sum_grad.abs().max(sibling.sum_grad.abs())
            > 1_048_576.0 * dg.abs().max(dh.max(0.0).sqrt())
}

fn oracle_reconstruct_mfb_naive(
    hist: &[HistBin],
    counts: &[u32],
    nb: usize,
    mfb: usize,
    k_outputs: usize,
    cell_sums: &[HistBin],
    cell_count: u32,
) -> (SubtractionStatus, Vec<HistBin>, Vec<u32>) {
    let mut out_h = hist[..nb * k_outputs].to_vec();
    let mut out_c = counts[..nb].to_vec();
    let mut other_cnt = 0u64;
    for (b, &c) in counts.iter().enumerate().take(nb) {
        if b != mfb {
            other_cnt += u64::from(c);
        }
    }
    if other_cnt > u64::from(cell_count) {
        return (SubtractionStatus::NeedsRecompute, out_h, out_c);
    }
    let mfb_cnt = cell_count - other_cnt as u32;
    out_c[mfb] = mfb_cnt;
    if mfb_cnt == 0 {
        for k in 0..k_outputs {
            out_h[mfb * k_outputs + k] = HistBin::zero();
        }
        return (SubtractionStatus::Exact, out_h, out_c);
    }
    for k in 0..k_outputs {
        let mut other = HistBin::zero();
        for (b, &c) in counts.iter().enumerate().take(nb) {
            if b != mfb && c > 0 {
                other.sum_grad += hist[b * k_outputs + k].sum_grad;
                other.sum_hess += hist[b * k_outputs + k].sum_hess;
            }
        }
        let p = cell_sums[k];
        let diff = HistBin {
            sum_grad: p.sum_grad - other.sum_grad,
            sum_hess: p.sum_hess - other.sum_hess,
        };
        if oracle_exact_cancelled(p, other, diff) {
            return (SubtractionStatus::NeedsRecompute, out_h, out_c);
        }
        out_h[mfb * k_outputs + k] = diff;
    }
    (SubtractionStatus::Exact, out_h, out_c)
}

fn oracle_accum_rows_naive<G: GradSample>(
    dense_bins: &[usize],
    rows: &[usize],
    ordered_gh: &[G],
    nb: usize,
    k_outputs: usize,
    skip_bin: Option<usize>,
) -> (Vec<HistBin>, Vec<u32>) {
    let mut hist = vec![HistBin::zero(); nb * k_outputs];
    let mut counts = vec![0u32; nb];
    for (pos, &r) in rows.iter().enumerate() {
        let b = dense_bins[r];
        if skip_bin == Some(b) {
            continue;
        }
        counts[b] += 1;
        for k in 0..k_outputs {
            let (g, h) = ordered_gh[pos * k_outputs + k].to_f64_pair();
            hist[b * k_outputs + k].sum_grad += g;
            hist[b * k_outputs + k].sum_hess += h;
        }
    }
    (hist, counts)
}

fn oracle_accum_bundle_naive<G: GradSample>(
    dense_bundle_bins: &[Option<usize>],
    rows: &[usize],
    ordered_gh: &[G],
    lut: &[u32],
    slot_len: usize,
    k_outputs: usize,
) -> (Vec<HistBin>, Vec<u32>) {
    let mut hist = vec![HistBin::zero(); slot_len * k_outputs];
    let mut counts = vec![0u32; slot_len];
    for (pos, &r) in rows.iter().enumerate() {
        if let Some(bb) = dense_bundle_bins[r] {
            let slot = lut[bb];
            if slot != INACTIVE_BUNDLE_BIN_SLOT {
                let s = slot as usize;
                counts[s] += 1;
                for k in 0..k_outputs {
                    let (g, h) = ordered_gh[pos * k_outputs + k].to_f64_pair();
                    hist[s * k_outputs + k].sum_grad += g;
                    hist[s * k_outputs + k].sum_hess += h;
                }
            }
        }
    }
    (hist, counts)
}

fn oracle_merge_naive(
    dst_bins: &[HistBin],
    dst_counts: &[u32],
    src_bins: &[HistBin],
    src_counts: &[u32],
    nb: usize,
    k_outputs: usize,
) -> Option<(Vec<HistBin>, Vec<u32>)> {
    let mut out_c = vec![0u32; nb];
    for b in 0..nb {
        out_c[b] = dst_counts[b].checked_add(src_counts[b])?;
    }
    let mut out_b = vec![HistBin::zero(); nb * k_outputs];
    for i in 0..(nb * k_outputs) {
        out_b[i] = HistBin {
            sum_grad: dst_bins[i].sum_grad + src_bins[i].sum_grad,
            sum_hess: dst_bins[i].sum_hess + src_bins[i].sum_hess,
        };
    }
    Some((out_b, out_c))
}

fn oracle_subtract_naive(
    parent_bins: &[HistBin],
    parent_counts: &[u32],
    built_bins: &[HistBin],
    built_counts: &[u32],
    nb: usize,
    k_outputs: usize,
) -> (SubtractionStatus, Vec<HistBin>, Vec<u32>) {
    let mut out_b = vec![HistBin::zero(); nb * k_outputs];
    let mut out_c = vec![0u32; nb];
    for b in 0..nb {
        let Some(dc) = parent_counts[b].checked_sub(built_counts[b]) else {
            return (SubtractionStatus::NeedsRecompute, out_b, out_c);
        };
        out_c[b] = dc;
        if dc > 0 {
            for k in 0..k_outputs {
                let p = parent_bins[b * k_outputs + k];
                let s = built_bins[b * k_outputs + k];
                let diff = HistBin {
                    sum_grad: p.sum_grad - s.sum_grad,
                    sum_hess: p.sum_hess - s.sum_hess,
                };
                if oracle_exact_cancelled(p, s, diff) {
                    return (SubtractionStatus::NeedsRecompute, out_b, out_c);
                }
                out_b[b * k_outputs + k] = diff;
            }
        }
    }
    (SubtractionStatus::Exact, out_b, out_c)
}

#[allow(clippy::too_many_arguments)]
fn oracle_scan_unconstrained_naive(
    hist: &[HistBin],
    counts: &[u32],
    nb: usize,
    k_fin: usize,
    has_missing: bool,
    k_outputs: usize,
    parent_gains: &[f64],
    parent_count: u32,
    gain_threshold: f64,
    min_child_samples: u32,
    min_child_weight: f64,
    reg_lambda: f64,
) -> Option<VectorUnconstrainedSplitWinner> {
    let eff_min = min_child_samples.max(1);
    if nb <= 1 || k_fin == 0 || parent_count < eff_min.saturating_mul(2) {
        return None;
    }
    let miss_bin = has_missing.then_some(nb - 1);
    let miss_cnt = miss_bin.map_or(0, |mb| counts[mb]);
    let total_fin = parent_count.saturating_sub(miss_cnt);

    let mut best_gain = gain_threshold;
    let mut best: Option<VectorUnconstrainedSplitWinner> = None;

    let mut eval = |tb: u16,
                    default_left: bool,
                    lc: u32,
                    rc: u32,
                    l_end: usize,
                    l_miss: bool,
                    r_start: usize,
                    r_miss: bool| {
        if lc < eff_min || rc < eff_min {
            return;
        }
        let mut total = 0.0_f64;
        let mut any = false;
        for k in 0..k_outputs {
            let mut lg = 0.0_f64;
            let mut lh = 0.0_f64;
            for b in 0..=l_end {
                if counts[b] > 0 {
                    lg += hist[b * k_outputs + k].sum_grad;
                    lh += hist[b * k_outputs + k].sum_hess;
                }
            }
            if l_miss && let Some(mb) = miss_bin {
                lg += hist[mb * k_outputs + k].sum_grad;
                lh += hist[mb * k_outputs + k].sum_hess;
            }
            let mut rg = 0.0_f64;
            let mut rh = 0.0_f64;
            for b in r_start..k_fin {
                if counts[b] > 0 {
                    rg += hist[b * k_outputs + k].sum_grad;
                    rh += hist[b * k_outputs + k].sum_hess;
                }
            }
            if r_miss && let Some(mb) = miss_bin {
                rg += hist[mb * k_outputs + k].sum_grad;
                rh += hist[mb * k_outputs + k].sum_hess;
            }
            if !lg.is_finite()
                || !lh.is_finite()
                || !rg.is_finite()
                || !rh.is_finite()
                || lh <= 0.0
                || rh <= 0.0
                || lh < min_child_weight
                || rh < min_child_weight
            {
                continue;
            }
            let dl = lh + reg_lambda;
            let dr = rh + reg_lambda;
            if dl <= 0.0 || dr <= 0.0 {
                continue;
            }
            if (dl < 1e-150 && !(-lg / dl).is_finite()) || (dr < 1e-150 && !(-rg / dr).is_finite())
            {
                continue;
            }
            total += (lg * lg) / dl + (rg * rg) / dr - parent_gains[k];
            any = true;
        }
        if any && total.is_finite() && total > best_gain {
            best_gain = total;
            best = Some(VectorUnconstrainedSplitWinner {
                gain: total,
                threshold_bin: tb,
                default_left,
                left_count: lc,
                right_count: rc,
            });
        }
    };

    let mut fin_l = 0u32;
    if miss_cnt == 0 {
        for (t, &c) in counts.iter().enumerate().take(k_fin.saturating_sub(1)) {
            if c == 0 {
                continue;
            }
            fin_l = fin_l.saturating_add(c);
            let Some(rc) = parent_count.checked_sub(fin_l) else {
                break;
            };
            eval(t as u16, fin_l >= rc, fin_l, rc, t, false, t + 1, false);
        }
    } else {
        for (t, &c) in counts.iter().enumerate().take(k_fin.saturating_sub(1)) {
            if c == 0 {
                continue;
            }
            fin_l = fin_l.saturating_add(c);
            if fin_l == 0 || fin_l >= total_fin {
                continue;
            }
            let lc_dl = fin_l.saturating_add(miss_cnt);
            if let Some(rc_dl) = parent_count.checked_sub(lc_dl) {
                eval(t as u16, true, lc_dl, rc_dl, t, true, t + 1, false);
            }
            if let Some(rc_dr) = parent_count.checked_sub(fin_l) {
                eval(t as u16, false, fin_l, rc_dr, t, false, t + 1, true);
            }
        }
        if total_fin > 0 {
            let last_fin = k_fin - 1;
            fin_l = fin_l.saturating_add(counts[last_fin]);
            if fin_l > 0 {
                eval(
                    last_fin as u16,
                    false,
                    fin_l,
                    miss_cnt,
                    last_fin,
                    false,
                    k_fin,
                    true,
                );
            }
        }
    }
    best
}

#[allow(clippy::too_many_arguments)]
fn oracle_oblivious_cell_naive(
    c_bin: &[HistBin],
    c_cnt: &[u32],
    level_bin_cnt: &[u32],
    k_fin: usize,
    k_outputs: usize,
    cell_count: u32,
    parent_gains: &[f64],
    min_child_samples: u32,
    min_child_weight: f64,
    reg_lambda: f64,
    init_gains: &[f64],
    init_any: &[u8],
) -> (Vec<f64>, Vec<u8>) {
    let n_cuts = k_fin.saturating_sub(1);
    let mut gains = init_gains[..n_cuts].to_vec();
    let mut any = init_any[..n_cuts].to_vec();
    let eff_min = min_child_samples.max(1);
    if n_cuts == 0 || cell_count < eff_min.saturating_mul(2) {
        return (gains, any);
    }
    for t in 0..n_cuts {
        if c_cnt[t] == 0 && level_bin_cnt[t] == 0 {
            continue;
        }
        let nl: u32 = c_cnt[..=t].iter().copied().sum();
        let Some(nr) = cell_count.checked_sub(nl) else {
            continue;
        };
        if nl < eff_min || nr < eff_min {
            continue;
        }
        let mut any_k = false;
        let mut acc = gains[t];
        for k in 0..k_outputs {
            let mut lg = 0.0_f64;
            let mut lh = 0.0_f64;
            for b in 0..=t {
                if c_cnt[b] > 0 {
                    lg += c_bin[b * k_outputs + k].sum_grad;
                    lh += c_bin[b * k_outputs + k].sum_hess;
                }
            }
            let mut rg = 0.0_f64;
            let mut rh = 0.0_f64;
            for b in (t + 1)..k_fin {
                if c_cnt[b] > 0 {
                    rg += c_bin[b * k_outputs + k].sum_grad;
                    rh += c_bin[b * k_outputs + k].sum_hess;
                }
            }
            if !lg.is_finite()
                || !lh.is_finite()
                || !rg.is_finite()
                || !rh.is_finite()
                || lh <= 0.0
                || rh <= 0.0
                || lh < min_child_weight
                || rh < min_child_weight
            {
                continue;
            }
            let dl = lh + reg_lambda;
            let dr = rh + reg_lambda;
            if dl <= 0.0 || dr <= 0.0 {
                continue;
            }
            if (dl < 1e-150 && !(-lg / dl).is_finite()) || (dr < 1e-150 && !(-rg / dr).is_finite())
            {
                continue;
            }
            acc += (lg * lg) / dl + (rg * rg) / dr - parent_gains[k];
            any_k = true;
        }
        if any_k {
            any[t] = 1;
            gains[t] = acc;
        }
    }
    (gains, any)
}

fn gen_adversarial_gh_f64(
    rng: &mut Xoshiro256PlusPlus,
    len: usize,
    scale: f64,
) -> Vec<GradHessF64> {
    (0..len)
        .map(|i| {
            if i % 19 == 0 {
                GradHessF64::new(-0.0, 0.0)
            } else {
                GradHessF64::new(
                    (rng.next_f64() * 2.0 - 1.0) * scale,
                    (rng.next_f64() * 0.9 + 0.1) * scale,
                )
            }
        })
        .collect()
}

fn gen_adversarial_gh_f32(rng: &mut Xoshiro256PlusPlus, len: usize, scale: f64) -> Vec<GradHess> {
    (0..len)
        .map(|i| {
            if i % 19 == 0 {
                GradHess::new(-0.0, 0.0)
            } else {
                GradHess::new(
                    ((rng.next_f64() * 2.0 - 1.0) * scale) as f32,
                    ((rng.next_f64() * 0.9 + 0.1) * scale) as f32,
                )
            }
        })
        .collect()
}

// ============================================================================
// 1. pack / gather / sum_contiguous / sum_indexed — BOTH GradHess & GradHessF64
// ============================================================================

#[test]
fn oracle_pack_gather_sum_f32_and_f64_adversarial() {
    let mut rng = Xoshiro256PlusPlus::from_seed(0x706A_0001);
    let backends = available_backends();

    #[cfg(not(miri))]
    let ks = [1usize, 2, 3, 4, 5, 7, 8, 9, 15, 20];
    #[cfg(miri)]
    let ks = [1usize, 2, 3, 4, 7, 9];

    #[cfg(not(miri))]
    let ns = [0usize, 1, 3, 7, 17, 33, 65];
    #[cfg(miri)]
    let ns = [0usize, 1, 3, 7, 33];

    let f64_scales = [
        1e-50_f64,
        1e-9,
        1.0,
        1e8,
        1e13,
        f64::MIN_POSITIVE * 0.25, // subnormal preserved in GradHessF64
    ];

    for (si, &scale) in f64_scales.iter().enumerate() {
        for &k in &ks {
            let n = ns[(si + k) % ns.len()];
            let cm_f64 = gen_adversarial_gh_f64(&mut rng, n * k, scale);
            let exp_pack_f64 = oracle_pack_naive(&cm_f64, n, k);

            for &bk in &backends {
                let mut out = vec![GradHessF64::default(); n * k];
                pack_vector_grads_interleaved(&cm_f64, n, k, &mut out, bk).unwrap();
                assert_eq!(
                    out, exp_pack_f64,
                    "pack f64 scale={scale:e} K={k} n={n} {bk:?}"
                );
            }

            let idxs: Vec<u32> = (0..n as u32).rev().collect();
            let exp_gath_f64 = oracle_gather_naive(&exp_pack_f64, &idxs, k);
            for &bk in &backends {
                let mut out = vec![GradHessF64::default(); n * k];
                gather_vector_grads_indexed(&exp_pack_f64, &idxs, k, &mut out, bk).unwrap();
                assert_eq!(
                    out, exp_gath_f64,
                    "gather f64 scale={scale:e} K={k} n={n} {bk:?}"
                );
            }

            // Independent fixed-block sum oracle for both contiguous and indexed (GradHessF64)
            let exp_sc = oracle_sum_fixed_block_naive(&exp_pack_f64, n, k, 32);
            let exp_si = oracle_sum_fixed_block_naive(&exp_gath_f64, n, k, 32);
            for &bk in &backends {
                let mut sc = vec![HistBin::zero(); k];
                sum_vector_grads_contiguous(&exp_pack_f64, n, k, 32, &mut sc, bk).unwrap();
                assert_hist_bit_exact(
                    &sc,
                    &exp_sc,
                    &format!("sum_contig f64 scale={scale:e} K={k} n={n} {bk:?}"),
                );

                let mut si_out = vec![HistBin::zero(); k];
                sum_vector_grads_indexed(&exp_pack_f64, &idxs, k, 32, &mut si_out, bk).unwrap();
                assert_hist_bit_exact(
                    &si_out,
                    &exp_si,
                    &format!("sum_indexed f64 scale={scale:e} K={k} n={n} {bk:?}"),
                );
            }

            // Same full check for GradHess (f32) on representable f32 scales
            let f32_scale = if scale < 1e-30 {
                1e-9
            } else if scale > 1e10 {
                1e8
            } else {
                scale
            };
            let cm_f32 = gen_adversarial_gh_f32(&mut rng, n * k, f32_scale);
            let exp_pack_f32 = oracle_pack_naive(&cm_f32, n, k);
            let exp_gath_f32 = oracle_gather_naive(&exp_pack_f32, &idxs, k);
            let exp_sc32 = oracle_sum_fixed_block_naive(&exp_pack_f32, n, k, 32);
            let exp_si32 = oracle_sum_fixed_block_naive(&exp_gath_f32, n, k, 32);
            for &bk in &backends {
                let mut p_out = vec![GradHess::default(); n * k];
                pack_vector_grads_interleaved(&cm_f32, n, k, &mut p_out, bk).unwrap();
                assert_eq!(p_out, exp_pack_f32, "pack f32 K={k} n={n} {bk:?}");

                let mut g_out = vec![GradHess::default(); n * k];
                gather_vector_grads_indexed(&exp_pack_f32, &idxs, k, &mut g_out, bk).unwrap();
                assert_eq!(g_out, exp_gath_f32, "gather f32 K={k} n={n} {bk:?}");

                let mut sc = vec![HistBin::zero(); k];
                sum_vector_grads_contiguous(&exp_pack_f32, n, k, 32, &mut sc, bk).unwrap();
                assert_hist_bit_exact(
                    &sc,
                    &exp_sc32,
                    &format!("sum_contig f32 K={k} n={n} {bk:?}"),
                );

                let mut si_out = vec![HistBin::zero(); k];
                sum_vector_grads_indexed(&exp_pack_f32, &idxs, k, 32, &mut si_out, bk).unwrap();
                assert_hist_bit_exact(
                    &si_out,
                    &exp_si32,
                    &format!("sum_indexed f32 K={k} n={n} {bk:?}"),
                );
            }
        }
    }

    // Explicit +2^40 / 1.0 / -2^40 drift test on sum_vector_grads_{contiguous,indexed} (GradHessF64)
    let big = (1u64 << 40) as f64;
    let k = 7usize;
    let n = 67usize;
    let mut drift_gh = vec![GradHessF64::new(0.0, 1.0); n * k];
    for r in 0..n {
        for ch in 0..k {
            let g = match (r + ch) % 3 {
                0 => big,
                1 => 1.0,
                _ => -big,
            };
            drift_gh[r * k + ch] = GradHessF64::new(g, 1.0);
        }
    }
    let perm: Vec<u32> = (0..n as u32).rev().collect();
    let gath_drift = oracle_gather_naive(&drift_gh, &perm, k);
    let exp_dc = oracle_sum_fixed_block_naive(&drift_gh, n, k, 32);
    let exp_di = oracle_sum_fixed_block_naive(&gath_drift, n, k, 32);
    for &bk in &backends {
        let mut sc = vec![HistBin::zero(); k];
        sum_vector_grads_contiguous(&drift_gh, n, k, 32, &mut sc, bk).unwrap();
        assert_hist_bit_exact(&sc, &exp_dc, &format!("sum_contig 2^40 drift {bk:?}"));

        let mut si = vec![HistBin::zero(); k];
        sum_vector_grads_indexed(&drift_gh, &perm, k, 32, &mut si, bk).unwrap();
        assert_hist_bit_exact(&si, &exp_di, &format!("sum_indexed 2^40 drift {bk:?}"));
    }
}

// ============================================================================
// 2. build_vector_column_histogram_{contiguous,indexed} — ALL 6 FeatureColumn
//    variants x BOTH GradHess & GradHessF64 x adversarial scales + 2^40 sparse fallback
// ============================================================================

#[test]
fn oracle_build_vector_column_all_6_encodings_f32_and_f64_adversarial() {
    let mut rng = Xoshiro256PlusPlus::from_seed(0x706A_0002);
    let backends = available_backends();

    #[cfg(not(miri))]
    let ks = [1usize, 2, 3, 4, 7, 8, 9, 17];
    #[cfg(miri)]
    let ks = [1usize, 2, 4, 7, 9];

    let total_rows = 41usize;
    let start_off = 3usize; // odd non-zero start offset to stress DenseU4 nibble alignment
    let end_off = total_rows - 2;
    let contig_rows: Vec<usize> = (start_off..end_off).collect();
    let sorted_idx: Vec<u32> = (0..total_rows as u32).filter(|r| r % 3 != 1).collect();
    let mut unsorted_idx = sorted_idx.clone();
    unsorted_idx.reverse();
    let sorted_rows: Vec<usize> = sorted_idx.iter().map(|&r| r as usize).collect();
    let unsorted_rows: Vec<usize> = unsorted_idx.iter().map(|&r| r as usize).collect();

    // Build all 6 FeatureColumn variants + their materialized dense ground truth
    // (1) Trivial
    let col_triv = FeatureColumn::try_new_trivial(total_rows).unwrap();
    let meta_triv = make_meta(1, 0, false);
    let dense_triv = vec![0usize; total_rows];

    // (2) DenseU4 (nb = 13)
    let nb4 = 13usize;
    let dense_u4: Vec<usize> = (0..total_rows).map(|r| (r * 5 + 3) % nb4).collect();
    let mut packed = vec![0u8; total_rows.div_ceil(2)];
    for (r, &b) in dense_u4.iter().enumerate() {
        if r & 1 == 0 {
            packed[r >> 1] |= (b as u8) & 0x0F;
        } else {
            packed[r >> 1] |= ((b as u8) & 0x0F) << 4;
        }
    }
    let col_u4 =
        FeatureColumn::try_new_dense_u4(total_rows, make_aligned(&packed), nb4 as u16).unwrap();
    let meta_u4 = make_meta(nb4 as u16, 0, false);

    // (3) DenseU8 (nb = 37)
    let nb8 = 37usize;
    let dense_u8: Vec<usize> = (0..total_rows).map(|r| (r * 11 + 7) % nb8).collect();
    let raw_u8: Vec<u8> = dense_u8.iter().map(|&b| b as u8).collect();
    let col_u8 = FeatureColumn::try_new_dense_u8(make_aligned(&raw_u8), nb8 as u16).unwrap();
    let meta_u8 = make_meta(nb8 as u16, 0, false);

    // (4) DenseU16 (nb = 300 native, 29 under Miri)
    #[cfg(not(miri))]
    let nb16 = 300usize;
    #[cfg(miri)]
    let nb16 = 29usize;
    let dense_u16: Vec<usize> = (0..total_rows).map(|r| (r * 23 + 5) % nb16).collect();
    let raw_u16: Vec<u16> = dense_u16.iter().map(|&b| b as u16).collect();
    let col_u16 = FeatureColumn::try_new_dense_u16(make_aligned(&raw_u16), nb16 as u16).unwrap();
    let meta_u16 = make_meta(nb16 as u16, 0, false);

    // (5) SparseU8 (nb = 31, mfb = 5)
    let nb_sp8 = 31usize;
    let mfb8 = 5usize;
    let mut dense_sp8 = vec![mfb8; total_rows];
    let mut sp8_rows = Vec::new();
    let mut sp8_vals = Vec::new();
    for (r, slot) in dense_sp8.iter_mut().enumerate() {
        if r % 4 == 1 {
            let mut b = (r * 7 + 2) % nb_sp8;
            if b == mfb8 {
                b = (b + 1) % nb_sp8;
            }
            *slot = b;
            sp8_rows.push(r as u32);
            sp8_vals.push(b as u8);
        }
    }
    let col_sp8 = FeatureColumn::try_new_sparse_u8(
        total_rows,
        nb_sp8 as u16,
        make_aligned(&sp8_rows),
        make_aligned(&sp8_vals),
        mfb8 as u8,
    )
    .unwrap();
    let meta_sp8 = make_meta(nb_sp8 as u16, mfb8 as u16, false);

    // (6) SparseU16 (nb = 290 native / 35 Miri, mfb = 11)
    #[cfg(not(miri))]
    let nb_sp16 = 290usize;
    #[cfg(miri)]
    let nb_sp16 = 35usize;
    let mfb16 = 11usize;
    let mut dense_sp16 = vec![mfb16; total_rows];
    let mut sp16_rows = Vec::new();
    let mut sp16_vals = Vec::new();
    for (r, slot) in dense_sp16.iter_mut().enumerate() {
        if r % 5 == 2 {
            let mut b = (r * 13 + 3) % nb_sp16;
            if b == mfb16 {
                b = (b + 1) % nb_sp16;
            }
            *slot = b;
            sp16_rows.push(r as u32);
            sp16_vals.push(b as u16);
        }
    }
    let col_sp16 = FeatureColumn::try_new_sparse_u16(
        total_rows,
        nb_sp16 as u16,
        make_aligned(&sp16_rows),
        make_aligned(&sp16_vals),
        mfb16 as u16,
    )
    .unwrap();
    let meta_sp16 = make_meta(nb_sp16 as u16, mfb16 as u16, false);

    type VectorColCase<'a> = (
        &'a str,
        &'a FeatureColumn,
        &'a FeatureColumnMeta,
        &'a [usize],
        Option<usize>,
    );
    let columns: [VectorColCase<'_>; 6] = [
        ("Trivial", &col_triv, &meta_triv, &dense_triv, None),
        ("DenseU4", &col_u4, &meta_u4, &dense_u4, None),
        ("DenseU8", &col_u8, &meta_u8, &dense_u8, None),
        ("DenseU16", &col_u16, &meta_u16, &dense_u16, None),
        ("SparseU8", &col_sp8, &meta_sp8, &dense_sp8, Some(mfb8)),
        ("SparseU16", &col_sp16, &meta_sp16, &dense_sp16, Some(mfb16)),
    ];

    let scales = [1e-50_f64, 1e-9, 1.0, 1e8, 1e13, f64::MIN_POSITIVE * 0.5];

    for (ki, &k) in ks.iter().enumerate() {
        let scale = scales[ki % scales.len()];
        let gh_contig_f64 = gen_adversarial_gh_f64(&mut rng, contig_rows.len() * k, scale);
        let gh_sorted_f64 = gen_adversarial_gh_f64(&mut rng, sorted_rows.len() * k, scale);
        let gh_unsorted_f64 = gen_adversarial_gh_f64(&mut rng, unsorted_rows.len() * k, scale);
        let csums_contig_f64 =
            oracle_sum_fixed_block_naive(&gh_contig_f64, contig_rows.len(), k, 32);
        let csums_sorted_f64 =
            oracle_sum_fixed_block_naive(&gh_sorted_f64, sorted_rows.len(), k, 32);
        let csums_unsorted_f64 =
            oracle_sum_fixed_block_naive(&gh_unsorted_f64, unsorted_rows.len(), k, 32);

        let f32_scale = scale.clamp(1e-9, 1e8);
        let gh_contig_f32 = gen_adversarial_gh_f32(&mut rng, contig_rows.len() * k, f32_scale);
        let gh_sorted_f32 = gen_adversarial_gh_f32(&mut rng, sorted_rows.len() * k, f32_scale);
        let csums_contig_f32 =
            oracle_sum_fixed_block_naive(&gh_contig_f32, contig_rows.len(), k, 32);
        let csums_sorted_f32 =
            oracle_sum_fixed_block_naive(&gh_sorted_f32, sorted_rows.len(), k, 32);

        for &(name, col, meta, dense_bins, sparse_mfb) in &columns {
            let nb = usize::from(meta.num_bins);

            // Helper checking one (ordered_gh, rows, cell_sums) case against independent naive oracle
            let verify_case = |label: &str,
                               h: &[HistBin],
                               c: &[u32],
                               naive_h: &[HistBin],
                               naive_c: &[u32],
                               cell_sums: &[HistBin],
                               reconstruct: bool,
                               n_rows: usize| {
                if name == "Trivial" {
                    assert_eq!(c[0], n_rows as u32, "{label}: trivial count");
                    if reconstruct {
                        assert_hist_bit_exact(&h[..k], cell_sums, &format!("{label}: trivial mfb"));
                    } else {
                        assert_hist_bit_exact(
                            &h[..k],
                            &vec![HistBin::zero(); k],
                            &format!("{label}: trivial raw"),
                        );
                    }
                    return;
                }
                if let Some(mfb) = sparse_mfb {
                    if !reconstruct {
                        // Raw mode: non-mfb exact, mfb stays zero
                        let mut exp_h = naive_h.to_vec();
                        let mut exp_c = naive_c.to_vec();
                        exp_c[mfb] = 0;
                        for ch in 0..k {
                            exp_h[mfb * k + ch] = HistBin::zero();
                        }
                        assert_eq!(c, exp_c.as_slice(), "{label}: raw counts");
                        assert_hist_bit_exact(h, &exp_h, &format!("{label}: raw hist"));
                    } else {
                        let mut raw_h = naive_h.to_vec();
                        let mut raw_c = naive_c.to_vec();
                        raw_c[mfb] = 0;
                        for ch in 0..k {
                            raw_h[mfb * k + ch] = HistBin::zero();
                        }
                        let (st, rec_h, rec_c) = oracle_reconstruct_mfb_naive(
                            &raw_h,
                            &raw_c,
                            nb,
                            mfb,
                            k,
                            cell_sums,
                            n_rows as u32,
                        );
                        if st == SubtractionStatus::Exact {
                            assert_eq!(c, rec_c.as_slice(), "{label}: sparse exact counts");
                            assert_hist_bit_exact(h, &rec_h, &format!("{label}: sparse exact"));
                        } else {
                            // Cancellation fallback -> exact direct naive scan!
                            assert_eq!(c, naive_c, "{label}: sparse fallback counts");
                            assert_hist_bit_exact(h, naive_h, &format!("{label}: sparse fallback"));
                        }
                    }
                } else {
                    assert_eq!(c, naive_c, "{label}: dense counts");
                    assert_hist_bit_exact(h, naive_h, &format!("{label}: dense hist"));
                }
            };

            let (naive_c64_h, naive_c64_c) =
                oracle_accum_rows_naive(dense_bins, &contig_rows, &gh_contig_f64, nb, k, None);
            let (naive_s64_h, naive_s64_c) =
                oracle_accum_rows_naive(dense_bins, &sorted_rows, &gh_sorted_f64, nb, k, None);
            let (naive_u64_h, naive_u64_c) =
                oracle_accum_rows_naive(dense_bins, &unsorted_rows, &gh_unsorted_f64, nb, k, None);
            let (naive_c32_h, naive_c32_c) =
                oracle_accum_rows_naive(dense_bins, &contig_rows, &gh_contig_f32, nb, k, None);
            let (naive_s32_h, naive_s32_c) =
                oracle_accum_rows_naive(dense_bins, &sorted_rows, &gh_sorted_f32, nb, k, None);

            for &reconstruct in &[true, false] {
                for &bk in &backends {
                    let mut h = vec![HistBin::zero(); nb * k];
                    let mut c = vec![0u32; nb];

                    // GradHessF64 contiguous
                    build_vector_column_histogram_contiguous(
                        col,
                        meta,
                        start_off..end_off,
                        &gh_contig_f64,
                        k,
                        &csums_contig_f64,
                        reconstruct,
                        &mut h,
                        &mut c,
                        bk,
                    )
                    .unwrap();
                    verify_case(
                        &format!("{name} f64 contig rec={reconstruct} K={k} {bk:?}"),
                        &h,
                        &c,
                        &naive_c64_h,
                        &naive_c64_c,
                        &csums_contig_f64,
                        reconstruct,
                        contig_rows.len(),
                    );

                    // GradHessF64 indexed (sorted)
                    build_vector_column_histogram_indexed(
                        col,
                        meta,
                        &sorted_idx,
                        true,
                        &gh_sorted_f64,
                        k,
                        &csums_sorted_f64,
                        reconstruct,
                        &mut h,
                        &mut c,
                        bk,
                    )
                    .unwrap();
                    verify_case(
                        &format!("{name} f64 idx-sorted rec={reconstruct} K={k} {bk:?}"),
                        &h,
                        &c,
                        &naive_s64_h,
                        &naive_s64_c,
                        &csums_sorted_f64,
                        reconstruct,
                        sorted_rows.len(),
                    );

                    // GradHessF64 indexed (unsorted)
                    build_vector_column_histogram_indexed(
                        col,
                        meta,
                        &unsorted_idx,
                        false,
                        &gh_unsorted_f64,
                        k,
                        &csums_unsorted_f64,
                        reconstruct,
                        &mut h,
                        &mut c,
                        bk,
                    )
                    .unwrap();
                    verify_case(
                        &format!("{name} f64 idx-unsorted rec={reconstruct} K={k} {bk:?}"),
                        &h,
                        &c,
                        &naive_u64_h,
                        &naive_u64_c,
                        &csums_unsorted_f64,
                        reconstruct,
                        unsorted_rows.len(),
                    );

                    // GradHess (f32) contiguous & indexed
                    if reconstruct {
                        build_vector_column_histogram_contiguous(
                            col,
                            meta,
                            start_off..end_off,
                            &gh_contig_f32,
                            k,
                            &csums_contig_f32,
                            true,
                            &mut h,
                            &mut c,
                            bk,
                        )
                        .unwrap();
                        verify_case(
                            &format!("{name} f32 contig K={k} {bk:?}"),
                            &h,
                            &c,
                            &naive_c32_h,
                            &naive_c32_c,
                            &csums_contig_f32,
                            true,
                            contig_rows.len(),
                        );

                        build_vector_column_histogram_indexed(
                            col,
                            meta,
                            &sorted_idx,
                            true,
                            &gh_sorted_f32,
                            k,
                            &csums_sorted_f32,
                            true,
                            &mut h,
                            &mut c,
                            bk,
                        )
                        .unwrap();
                        verify_case(
                            &format!("{name} f32 idx-sorted K={k} {bk:?}"),
                            &h,
                            &c,
                            &naive_s32_h,
                            &naive_s32_c,
                            &csums_sorted_f32,
                            true,
                            sorted_rows.len(),
                        );
                    }
                }
            }
        }
    }

    // Explicit 2^40 cancellation direct-recompute fallback test on SparseU8 & SparseU16 (GradHessF64):
    // Non-mfb bin carries +2^40, mfb carries O(1) -> subtraction triggers NeedsRecompute ->
    // fallback MUST produce exact naive mfb (0-ULP)!
    let big = (1u64 << 40) as f64;
    let k = 7usize;
    let mut drift_gh = vec![GradHessF64::new(0.25, 1.0); total_rows * k];
    // Row 1 is non-mfb in SparseU8; row 2 is non-mfb in SparseU16
    drift_gh[k] = GradHessF64::new(big, 1.0);
    drift_gh[2 * k] = GradHessF64::new(big, 1.0);
    let all_rows: Vec<usize> = (0..total_rows).collect();
    let all_idx: Vec<u32> = (0..total_rows as u32).collect();
    let drift_cell_sums = oracle_sum_fixed_block_naive(&drift_gh, total_rows, k, 32);

    for (name, col, meta, dense_bins) in [
        ("SparseU8-2^40", &col_sp8, &meta_sp8, &dense_sp8),
        ("SparseU16-2^40", &col_sp16, &meta_sp16, &dense_sp16),
    ] {
        let nb = usize::from(meta.num_bins);
        let (exp_h, exp_c) = oracle_accum_rows_naive(dense_bins, &all_rows, &drift_gh, nb, k, None);
        for &bk in &backends {
            let mut h = vec![HistBin::zero(); nb * k];
            let mut c = vec![0u32; nb];
            build_vector_column_histogram_contiguous(
                col,
                meta,
                0..total_rows,
                &drift_gh,
                k,
                &drift_cell_sums,
                true,
                &mut h,
                &mut c,
                bk,
            )
            .unwrap();
            assert_eq!(c, exp_c, "{name} contig counts {bk:?}");
            assert_hist_bit_exact(&h, &exp_h, &format!("{name} contig fallback {bk:?}"));

            build_vector_column_histogram_indexed(
                col,
                meta,
                &all_idx,
                true,
                &drift_gh,
                k,
                &drift_cell_sums,
                true,
                &mut h,
                &mut c,
                bk,
            )
            .unwrap();
            assert_eq!(c, exp_c, "{name} indexed counts {bk:?}");
            assert_hist_bit_exact(&h, &exp_h, &format!("{name} indexed fallback {bk:?}"));
        }
    }
}

// ============================================================================
// 3. accum_vector_bundle_raw_{contiguous,indexed} — ALL 4 BundledColumn variants
//    (DenseU8, DenseU16, SparseU8, SparseU16) x BOTH GradHess & GradHessF64
// ============================================================================

#[test]
fn oracle_accum_vector_bundle_all_4_variants_f32_and_f64_adversarial() {
    let mut rng = Xoshiro256PlusPlus::from_seed(0x706A_0003);
    let backends = available_backends();

    #[cfg(not(miri))]
    let ks = [1usize, 2, 3, 4, 7, 8, 9, 17];
    #[cfg(miri)]
    let ks = [1usize, 2, 4, 7, 9];

    let total_rows = 43usize;
    let start_off = 5usize;
    let end_off = total_rows - 3;
    let contig_rows: Vec<usize> = (start_off..end_off).collect();
    let sorted_idx: Vec<u32> = (0..total_rows as u32).filter(|r| r % 4 != 2).collect();
    let mut unsorted_idx = sorted_idx.clone();
    unsorted_idx.reverse();
    let sorted_rows: Vec<usize> = sorted_idx.iter().map(|&r| r as usize).collect();
    let unsorted_rows: Vec<usize> = unsorted_idx.iter().map(|&r| r as usize).collect();

    let slot_len = 23usize;
    let lut_len = 280usize;
    let mut lut = vec![INACTIVE_BUNDLE_BIN_SLOT; lut_len];
    for (bb, slot) in lut.iter_mut().enumerate().skip(1) {
        if bb % 3 != 0 {
            *slot = ((bb * 5) % slot_len) as u32;
        }
    }

    // (1) BundledColumn::DenseU8
    let b_d8_raw: Vec<u8> = (0..total_rows).map(|r| ((r * 13 + 1) % 64) as u8).collect();
    let b_d8_dense: Vec<Option<usize>> = b_d8_raw.iter().map(|&b| Some(usize::from(b))).collect();
    let col_d8 = BundledColumn::DenseU8 {
        bins: make_aligned(&b_d8_raw),
    };

    // (2) BundledColumn::DenseU16 (exercises > 255 bundle bins!)
    let b_d16_raw: Vec<u16> = (0..total_rows)
        .map(|r| ((r * 29 + 7) % lut_len) as u16)
        .collect();
    let b_d16_dense: Vec<Option<usize>> = b_d16_raw.iter().map(|&b| Some(usize::from(b))).collect();
    let col_d16 = BundledColumn::DenseU16 {
        bins: make_aligned(&b_d16_raw),
    };

    // (3) BundledColumn::SparseU8
    let mut sp8_rows = Vec::new();
    let mut sp8_vals = Vec::new();
    let mut b_sp8_dense = vec![None; total_rows];
    for (r, slot) in b_sp8_dense.iter_mut().enumerate() {
        if r % 3 == 0 {
            let bb = ((r * 7 + 1) % 64).max(1);
            sp8_rows.push(r as u32);
            sp8_vals.push(bb as u8);
            *slot = Some(bb);
        }
    }
    let col_sp8 = BundledColumn::SparseU8 {
        num_rows: total_rows,
        row_indices: make_aligned(&sp8_rows),
        bins: make_aligned(&sp8_vals),
    };

    // (4) BundledColumn::SparseU16
    let mut sp16_rows = Vec::new();
    let mut sp16_vals = Vec::new();
    let mut b_sp16_dense = vec![None; total_rows];
    for (r, slot) in b_sp16_dense.iter_mut().enumerate() {
        if r % 4 == 1 {
            let bb = ((r * 37 + 5) % lut_len).max(1);
            sp16_rows.push(r as u32);
            sp16_vals.push(bb as u16);
            *slot = Some(bb);
        }
    }
    let col_sp16 = BundledColumn::SparseU16 {
        num_rows: total_rows,
        row_indices: make_aligned(&sp16_rows),
        bins: make_aligned(&sp16_vals),
    };

    let bundles: [(&str, &BundledColumn, &[Option<usize>]); 4] = [
        ("DenseU8", &col_d8, &b_d8_dense),
        ("DenseU16", &col_d16, &b_d16_dense),
        ("SparseU8", &col_sp8, &b_sp8_dense),
        ("SparseU16", &col_sp16, &b_sp16_dense),
    ];
    let scales = [1e-50_f64, 1e-9, 1.0, 1e8, 1e13, f64::MIN_POSITIVE * 0.5];

    for (ki, &k) in ks.iter().enumerate() {
        let scale = scales[ki % scales.len()];
        let gh_c64 = gen_adversarial_gh_f64(&mut rng, contig_rows.len() * k, scale);
        let gh_s64 = gen_adversarial_gh_f64(&mut rng, sorted_rows.len() * k, scale);
        let gh_u64 = gen_adversarial_gh_f64(&mut rng, unsorted_rows.len() * k, scale);

        let f32_scale = scale.clamp(1e-9, 1e8);
        let gh_c32 = gen_adversarial_gh_f32(&mut rng, contig_rows.len() * k, f32_scale);
        let gh_s32 = gen_adversarial_gh_f32(&mut rng, sorted_rows.len() * k, f32_scale);
        let gh_u32 = gen_adversarial_gh_f32(&mut rng, unsorted_rows.len() * k, f32_scale);

        for &(name, bcol, dense) in &bundles {
            let (exp_c64_h, exp_c64_c) =
                oracle_accum_bundle_naive(dense, &contig_rows, &gh_c64, &lut, slot_len, k);
            let (exp_s64_h, exp_s64_c) =
                oracle_accum_bundle_naive(dense, &sorted_rows, &gh_s64, &lut, slot_len, k);
            let (exp_u64_h, exp_u64_c) =
                oracle_accum_bundle_naive(dense, &unsorted_rows, &gh_u64, &lut, slot_len, k);
            let (exp_c32_h, exp_c32_c) =
                oracle_accum_bundle_naive(dense, &contig_rows, &gh_c32, &lut, slot_len, k);
            let (exp_s32_h, exp_s32_c) =
                oracle_accum_bundle_naive(dense, &sorted_rows, &gh_s32, &lut, slot_len, k);
            let (exp_u32_h, exp_u32_c) =
                oracle_accum_bundle_naive(dense, &unsorted_rows, &gh_u32, &lut, slot_len, k);

            for &bk in &backends {
                let mut h = vec![HistBin::zero(); slot_len * k];
                let mut c = vec![0u32; slot_len];

                // GradHessF64 contiguous, indexed sorted, indexed unsorted
                accum_vector_bundle_raw_contiguous(
                    bcol,
                    start_off..end_off,
                    &gh_c64,
                    k,
                    &lut,
                    slot_len,
                    &mut h,
                    &mut c,
                    bk,
                )
                .unwrap();
                assert_eq!(c, exp_c64_c);
                assert_hist_bit_exact(
                    &h,
                    &exp_c64_h,
                    &format!("bundle {name} f64 contig K={k} {bk:?}"),
                );

                accum_vector_bundle_raw_indexed(
                    bcol,
                    &sorted_idx,
                    true,
                    &gh_s64,
                    k,
                    &lut,
                    slot_len,
                    &mut h,
                    &mut c,
                    bk,
                )
                .unwrap();
                assert_eq!(c, exp_s64_c);
                assert_hist_bit_exact(
                    &h,
                    &exp_s64_h,
                    &format!("bundle {name} f64 sorted K={k} {bk:?}"),
                );

                accum_vector_bundle_raw_indexed(
                    bcol,
                    &unsorted_idx,
                    false,
                    &gh_u64,
                    k,
                    &lut,
                    slot_len,
                    &mut h,
                    &mut c,
                    bk,
                )
                .unwrap();
                assert_eq!(c, exp_u64_c);
                assert_hist_bit_exact(
                    &h,
                    &exp_u64_h,
                    &format!("bundle {name} f64 unsorted K={k} {bk:?}"),
                );

                // GradHess (f32) contiguous, indexed sorted, indexed unsorted
                accum_vector_bundle_raw_contiguous(
                    bcol,
                    start_off..end_off,
                    &gh_c32,
                    k,
                    &lut,
                    slot_len,
                    &mut h,
                    &mut c,
                    bk,
                )
                .unwrap();
                assert_eq!(c, exp_c32_c);
                assert_hist_bit_exact(
                    &h,
                    &exp_c32_h,
                    &format!("bundle {name} f32 contig K={k} {bk:?}"),
                );

                accum_vector_bundle_raw_indexed(
                    bcol,
                    &sorted_idx,
                    true,
                    &gh_s32,
                    k,
                    &lut,
                    slot_len,
                    &mut h,
                    &mut c,
                    bk,
                )
                .unwrap();
                assert_eq!(c, exp_s32_c);
                assert_hist_bit_exact(
                    &h,
                    &exp_s32_h,
                    &format!("bundle {name} f32 sorted K={k} {bk:?}"),
                );

                accum_vector_bundle_raw_indexed(
                    bcol,
                    &unsorted_idx,
                    false,
                    &gh_u32,
                    k,
                    &lut,
                    slot_len,
                    &mut h,
                    &mut c,
                    bk,
                )
                .unwrap();
                assert_eq!(c, exp_u32_c);
                assert_hist_bit_exact(
                    &h,
                    &exp_u32_h,
                    &format!("bundle {name} f32 unsorted K={k} {bk:?}"),
                );
            }
        }
    }
}

// ============================================================================
// 4. reconstruct_vector_most_freq_bin, merge, subtract (out-of-place & in-place)
// ============================================================================

#[test]
fn oracle_reconstruct_merge_subtract_adversarial_and_mixed_channel() {
    let mut rng = Xoshiro256PlusPlus::from_seed(0x706A_0004);
    let backends = available_backends();

    #[cfg(not(miri))]
    let ks = [1usize, 2, 3, 4, 5, 7, 8, 9, 15, 20];
    #[cfg(miri)]
    let ks = [1usize, 2, 4, 7, 9];

    let scales = [
        1e-50_f64,
        1e-9,
        1.0,
        1e8,
        1e13,
        f64::from_bits(1),
        0.0,
        -0.0,
    ];

    for (ki, &k) in ks.iter().enumerate() {
        let scale = scales[ki % scales.len()];
        let nb = 17usize;
        let mfb = 6usize;

        let mut p_bins = vec![HistBin::zero(); nb * k];
        let mut b_bins = vec![HistBin::zero(); nb * k];
        let mut p_cnt = vec![0u32; nb];
        let mut b_cnt = vec![0u32; nb];
        for bin in 0..nb {
            let cb = if bin % 4 == 0 { 0 } else { (bin as u32) + 2 };
            let cp = if bin % 4 == 0 {
                0
            } else if bin % 3 == 0 {
                cb
            } else {
                cb + 3
            };
            b_cnt[bin] = cb;
            p_cnt[bin] = cp;
            for ch in 0..k {
                let sg = (rng.next_f64() * 2.0 - 1.0) * scale;
                let sh = (rng.next_f64() + 0.5) * scale.abs();
                let dg = (rng.next_f64() * 2.0 - 1.0) * scale;
                let dh = (rng.next_f64() + 0.5) * scale.abs();
                b_bins[bin * k + ch] = HistBin {
                    sum_grad: sg,
                    sum_hess: sh,
                };
                p_bins[bin * k + ch] = HistBin {
                    sum_grad: sg + dg,
                    sum_hess: sh + dh,
                };
            }
        }

        // Merge oracle
        let (exp_mb, exp_mc) = oracle_merge_naive(&p_bins, &p_cnt, &b_bins, &b_cnt, nb, k).unwrap();
        for &bk in &backends {
            let mut mb = p_bins.clone();
            let mut mc = p_cnt.clone();
            merge_vector_histograms_in_place(&mut mb, &mut mc, &b_bins, &b_cnt, nb, k, bk).unwrap();
            assert_eq!(mc, exp_mc, "merge counts K={k} {bk:?}");
            assert_hist_bit_exact(&mb, &exp_mb, &format!("merge bins K={k} {bk:?}"));
        }

        // Subtract (out-of-place & in-place) oracle
        let (exp_st, exp_sb, exp_sc) =
            oracle_subtract_naive(&p_bins, &p_cnt, &b_bins, &b_cnt, nb, k);
        for &bk in &backends {
            let mut ob = vec![HistBin::zero(); nb * k];
            let mut oc = vec![0u32; nb];
            let st = subtract_vector_histograms(
                &p_bins, &p_cnt, &b_bins, &b_cnt, nb, k, &mut ob, &mut oc, bk,
            )
            .unwrap();
            assert_eq!(st, exp_st, "subtract status K={k} scale={scale:e} {bk:?}");
            if exp_st == SubtractionStatus::Exact {
                assert_eq!(oc, exp_sc);
                assert_hist_bit_exact(&ob, &exp_sb, &format!("subtract K={k} {bk:?}"));
            }

            let mut iob = p_bins.clone();
            let mut ioc = p_cnt.clone();
            let st_ip =
                subtract_vector_histograms_in_place(&mut iob, &mut ioc, &b_bins, &b_cnt, nb, k, bk)
                    .unwrap();
            assert_eq!(st_ip, exp_st, "subtract_ip status K={k} {bk:?}");
            if exp_st == SubtractionStatus::Exact {
                assert_eq!(ioc, exp_sc);
                assert_hist_bit_exact(&iob, &exp_sb, &format!("subtract_ip K={k} {bk:?}"));
            }
        }

        // reconstruct_vector_most_freq_bin oracle (non-zero mfb, zero mfb, underflow)
        let mut cell_sums = vec![HistBin::zero(); k];
        let mut cell_cnt = 0u32;
        for b in 0..nb {
            if b != mfb {
                cell_cnt += p_cnt[b];
                if p_cnt[b] > 0 {
                    for ch in 0..k {
                        cell_sums[ch].sum_grad += p_bins[b * k + ch].sum_grad;
                        cell_sums[ch].sum_hess += p_bins[b * k + ch].sum_hess;
                    }
                }
            }
        }
        let mut cell_sums_plus = cell_sums.clone();
        for bin in cell_sums_plus.iter_mut().take(k) {
            bin.sum_grad += 0.75 * scale;
            bin.sum_hess += 1.25 * scale.abs();
        }
        let (exp_rst, exp_rh, exp_rc) = oracle_reconstruct_mfb_naive(
            &p_bins,
            &p_cnt,
            nb,
            mfb,
            k,
            &cell_sums_plus,
            cell_cnt + 4,
        );
        for &bk in &backends {
            let mut h = p_bins.clone();
            let mut c = p_cnt.clone();
            let st = reconstruct_vector_most_freq_bin(
                &mut h,
                &mut c,
                nb,
                mfb,
                k,
                &cell_sums_plus,
                cell_cnt + 4,
                bk,
            )
            .unwrap();
            assert_eq!(st, exp_rst, "reconstruct K={k} scale={scale:e} {bk:?}");
            if exp_rst == SubtractionStatus::Exact {
                assert_eq!(c, exp_rc);
                assert_hist_bit_exact(&h, &exp_rh, &format!("reconstruct K={k} {bk:?}"));
            }

            // mfb_cnt == 0 must zero mfb slot cleanly
            let mut hz = p_bins.clone();
            let mut cz = p_cnt.clone();
            let stz = reconstruct_vector_most_freq_bin(
                &mut hz, &mut cz, nb, mfb, k, &cell_sums, cell_cnt, bk,
            )
            .unwrap();
            assert_eq!(stz, SubtractionStatus::Exact);
            assert_eq!(cz[mfb], 0);
            for ch in 0..k {
                assert_eq!(hz[mfb * k + ch].sum_grad.to_bits(), 0);
                assert_eq!(hz[mfb * k + ch].sum_hess.to_bits(), 0);
            }

            // Underflow (`other_cnt > cell_count`) -> NeedsRecompute
            if cell_cnt > 0 {
                let mut hu = p_bins.clone();
                let mut cu = p_cnt.clone();
                let stu = reconstruct_vector_most_freq_bin(
                    &mut hu,
                    &mut cu,
                    nb,
                    mfb,
                    k,
                    &cell_sums,
                    cell_cnt - 1,
                    bk,
                )
                .unwrap();
                assert_eq!(stu, SubtractionStatus::NeedsRecompute);
            }
        }
    }

    // Merge overflow must leave destination untouched across all backends
    let k = 7usize;
    let nb = 9usize;
    let a_bins = vec![
        HistBin {
            sum_grad: 1.5,
            sum_hess: 2.5,
        };
        nb * k
    ];
    let b_bins = vec![
        HistBin {
            sum_grad: -0.5,
            sum_hess: 1.0,
        };
        nb * k
    ];
    let mut a_cnt = vec![5u32; nb];
    let mut b_cnt = vec![7u32; nb];
    a_cnt[nb - 1] = u32::MAX - 3;
    b_cnt[nb - 1] = 10;
    for &bk in &backends {
        let mut db = a_bins.clone();
        let mut dc = a_cnt.clone();
        let err = merge_vector_histograms_in_place(&mut db, &mut dc, &b_bins, &b_cnt, nb, k, bk)
            .unwrap_err();
        assert!(matches!(err, ArborError::InvalidData { .. }));
        assert_eq!(dc, a_cnt);
        assert_hist_bit_exact(&db, &a_bins, &format!("merge overflow rollback {bk:?}"));
    }
}

// ============================================================================
// 5. scan_vector_unconstrained_numerical_split & accumulate_oblivious_cell_unconstrained_gains
//    against completely unpruned prefix+suffix oracles across adversarial scales & 2^40 drift
// ============================================================================

#[test]
fn oracle_scan_and_oblivious_cell_adversarial_scales_and_2_40_drift() {
    let mut rng = Xoshiro256PlusPlus::from_seed(0x706A_0005);
    let backends = available_backends();

    #[cfg(not(miri))]
    let ks = [1usize, 2, 3, 4, 5, 7, 8, 9, 15, 20, 35];
    #[cfg(miri)]
    let ks = [1usize, 2, 4, 7, 9, 35];

    let scales = [
        1e-50_f64,
        1e-9,
        1.0,
        1e8,
        1e13,
        f64::MIN_POSITIVE * 0.5, // subnormal
    ];

    for (si, &scale) in scales.iter().enumerate() {
        for &k in &ks {
            let has_missing = (si + k).is_multiple_of(2);
            let k_fin = 17usize;
            let nb = k_fin + usize::from(has_missing);
            let mut hist = vec![HistBin::zero(); nb * k];
            let mut counts = vec![0u32; nb];
            let mut parent_sums = vec![HistBin::zero(); k];
            let mut parent_count = 0u32;

            for b in 0..k_fin {
                if b % 4 == 2 {
                    // Empty bin with +/-0.0
                    for ch in 0..k {
                        hist[b * k + ch] = HistBin {
                            sum_grad: -0.0,
                            sum_hess: 0.0,
                        };
                    }
                    continue;
                }
                let c = ((rng.next_u64() % 5) + 2) as u32;
                counts[b] = c;
                parent_count += c;
                for ch in 0..k {
                    let g = (rng.next_f64() * 2.0 - 1.0) * scale;
                    let h = (rng.next_f64() * 0.9 + 0.1) * scale;
                    hist[b * k + ch] = HistBin {
                        sum_grad: g,
                        sum_hess: h,
                    };
                    parent_sums[ch].sum_grad += g;
                    parent_sums[ch].sum_hess += h;
                }
            }
            if has_missing {
                let mc = 4u32;
                counts[nb - 1] = mc;
                parent_count += mc;
                for ch in 0..k {
                    let g = (rng.next_f64() * 2.0 - 1.0) * scale;
                    let h = (rng.next_f64() * 0.9 + 0.1) * scale;
                    hist[(nb - 1) * k + ch] = HistBin {
                        sum_grad: g,
                        sum_hess: h,
                    };
                    parent_sums[ch].sum_grad += g;
                    parent_sums[ch].sum_hess += h;
                }
            }
            let reg_lambda = 1e-2 * scale;
            let parent_gains: Vec<f64> = parent_sums
                .iter()
                .map(|p| {
                    let d = p.sum_hess + reg_lambda;
                    if d > 0.0 {
                        (p.sum_grad * p.sum_grad) / d
                    } else {
                        0.0
                    }
                })
                .collect();

            // (A) scan_vector_unconstrained_numerical_split
            let oracle_win = oracle_scan_unconstrained_naive(
                &hist,
                &counts,
                nb,
                k_fin,
                has_missing,
                k,
                &parent_gains,
                parent_count,
                0.0,
                2,
                0.0,
                reg_lambda,
            );
            let scalar_win = scan_vector_unconstrained_numerical_split(
                &hist,
                &counts,
                nb,
                k_fin,
                has_missing,
                k,
                &parent_sums,
                &parent_gains,
                parent_count,
                0.0,
                2,
                0.0,
                reg_lambda,
                KernelBackend::Scalar,
            )
            .unwrap();
            assert_eq!(scalar_win.is_some(), oracle_win.is_some());
            if let (Some(s), Some(o)) = (scalar_win, oracle_win) {
                assert_eq!(
                    s.threshold_bin, o.threshold_bin,
                    "scan tb scale={scale:e} K={k}"
                );
                assert_eq!(
                    s.default_left, o.default_left,
                    "scan dl scale={scale:e} K={k}"
                );
                assert_eq!(s.left_count, o.left_count);
                assert_eq!(s.right_count, o.right_count);
                let tol = 1e-10 * s.gain.abs().max(o.gain.abs()).max(1e-300);
                assert!(
                    (s.gain - o.gain).abs() <= tol,
                    "scan gain scale={scale:e} K={k}: s={} o={}",
                    s.gain,
                    o.gain
                );
            }
            for &bk in &backends[1..] {
                let got = scan_vector_unconstrained_numerical_split(
                    &hist,
                    &counts,
                    nb,
                    k_fin,
                    has_missing,
                    k,
                    &parent_sums,
                    &parent_gains,
                    parent_count,
                    0.0,
                    2,
                    0.0,
                    reg_lambda,
                    bk,
                )
                .unwrap();
                assert_eq!(got.is_some(), scalar_win.is_some());
                if let (Some(g), Some(s)) = (got, scalar_win) {
                    assert_eq!(
                        g.gain.to_bits(),
                        s.gain.to_bits(),
                        "scan 0-ULP K={k} {bk:?}"
                    );
                    assert_eq!(g.threshold_bin, s.threshold_bin);
                    assert_eq!(g.default_left, s.default_left);
                    assert_eq!(g.left_count, s.left_count);
                    assert_eq!(g.right_count, s.right_count);
                }
            }

            // (B) accumulate_oblivious_cell_unconstrained_gains (finite bins only + pre-seeded gains!)
            if !has_missing {
                let n_cuts = k_fin - 1;
                let mut lvl_cnt = vec![1u32; n_cuts];
                lvl_cnt[1] = 0; // global empty bin
                let init_gains: Vec<f64> =
                    (0..n_cuts).map(|t| (t as f64) * 0.125 * scale).collect();
                let mut init_any = vec![0u8; n_cuts];
                init_any[0] = 1;

                let (oracle_bg, oracle_any) = oracle_oblivious_cell_naive(
                    &hist,
                    &counts,
                    &lvl_cnt,
                    k_fin,
                    k,
                    parent_count,
                    &parent_gains,
                    2,
                    0.0,
                    reg_lambda,
                    &init_gains,
                    &init_any,
                );
                let mut ref_bg = init_gains.clone();
                let mut ref_any = init_any.clone();
                accumulate_oblivious_cell_unconstrained_gains(
                    &hist,
                    &counts,
                    &lvl_cnt,
                    k_fin,
                    k,
                    parent_count,
                    &parent_sums,
                    &parent_gains,
                    2,
                    0.0,
                    reg_lambda,
                    &mut ref_bg,
                    &mut ref_any,
                    KernelBackend::Scalar,
                )
                .unwrap();
                assert_eq!(ref_any, oracle_any, "oblivious any scale={scale:e} K={k}");
                for t in 0..n_cuts {
                    let tol = 1e-10 * ref_bg[t].abs().max(oracle_bg[t].abs()).max(1e-300);
                    assert!(
                        (ref_bg[t] - oracle_bg[t]).abs() <= tol,
                        "oblivious gain scale={scale:e} K={k} t={t}: got={} oracle={}",
                        ref_bg[t],
                        oracle_bg[t]
                    );
                }
                for &bk in &backends[1..] {
                    let mut bg = init_gains.clone();
                    let mut any = init_any.clone();
                    accumulate_oblivious_cell_unconstrained_gains(
                        &hist,
                        &counts,
                        &lvl_cnt,
                        k_fin,
                        k,
                        parent_count,
                        &parent_sums,
                        &parent_gains,
                        2,
                        0.0,
                        reg_lambda,
                        &mut bg,
                        &mut any,
                        bk,
                    )
                    .unwrap();
                    assert_eq!(any, ref_any, "oblivious 0-ULP any K={k} {bk:?}");
                    for t in 0..n_cuts {
                        assert_eq!(
                            bg[t].to_bits(),
                            ref_bg[t].to_bits(),
                            "oblivious 0-ULP gain K={k} t={t} {bk:?}"
                        );
                    }
                }
            }
        }
    }

    // Mandatory +2^40 / 1.0 / -2^40 cancellation drift + NaN/inf resilience on oblivious cell scan
    let big = (1u64 << 40) as f64;
    let k = 7usize;
    let k_fin = 8usize;
    let n_cuts = k_fin - 1;
    let mut c_bin = vec![HistBin::zero(); k_fin * k];
    let c_cnt = vec![2u32, 2, 0, 2, 2, 0, 2, 2];
    let lvl_cnt = vec![1u32; n_cuts];
    let vals = [big, -big, 0.0, 1.0, -3.5, 0.0, 2.25, -0.75];
    let mut p_sums = vec![HistBin::zero(); k];
    let cell_count: u32 = c_cnt.iter().sum();
    for b in 0..k_fin {
        for ch in 0..k {
            let g = if ch == 3 { vals[b] } else { (b as f64) - 3.0 };
            let h = if c_cnt[b] > 0 { 1.0 } else { 0.0 };
            c_bin[b * k + ch] = HistBin {
                sum_grad: g,
                sum_hess: h,
            };
            if c_cnt[b] > 0 {
                p_sums[ch].sum_grad += g;
                p_sums[ch].sum_hess += h;
            }
        }
    }
    let p_gains: Vec<f64> = p_sums
        .iter()
        .map(|p| (p.sum_grad * p.sum_grad) / (p.sum_hess + 1.0))
        .collect();
    let zeros_g = vec![0.0; n_cuts];
    let zeros_a = vec![0u8; n_cuts];
    let (oracle_bg, oracle_any) = oracle_oblivious_cell_naive(
        &c_bin, &c_cnt, &lvl_cnt, k_fin, k, cell_count, &p_gains, 2, 0.0, 1.0, &zeros_g, &zeros_a,
    );
    let mut ref_bg = vec![0.0; n_cuts];
    let mut ref_any = vec![0u8; n_cuts];
    accumulate_oblivious_cell_unconstrained_gains(
        &c_bin,
        &c_cnt,
        &lvl_cnt,
        k_fin,
        k,
        cell_count,
        &p_sums,
        &p_gains,
        2,
        0.0,
        1.0,
        &mut ref_bg,
        &mut ref_any,
        KernelBackend::Scalar,
    )
    .unwrap();
    assert_eq!(ref_any, oracle_any);
    for t in 0..n_cuts {
        assert_eq!(
            ref_bg[t].to_bits(),
            oracle_bg[t].to_bits(),
            "oblivious 2^40 drift exact suffix mismatch at t={t}"
        );
    }
    for &bk in &backends[1..] {
        let mut bg = vec![0.0; n_cuts];
        let mut any = vec![0u8; n_cuts];
        accumulate_oblivious_cell_unconstrained_gains(
            &c_bin, &c_cnt, &lvl_cnt, k_fin, k, cell_count, &p_sums, &p_gains, 2, 0.0, 1.0,
            &mut bg, &mut any, bk,
        )
        .unwrap();
        assert_eq!(any, oracle_any);
        for t in 0..n_cuts {
            assert_eq!(
                bg[t].to_bits(),
                ref_bg[t].to_bits(),
                "oblivious 2^40 {bk:?} t={t}"
            );
        }
    }

    // NaN / +/-inf inputs must never poison valid channels or emit NaN gains
    let mut bad_hist = vec![
        HistBin {
            sum_grad: 1.0,
            sum_hess: 1.0,
        };
        4 * 3
    ];
    bad_hist[0] = HistBin {
        sum_grad: f64::NAN,
        sum_hess: 1.0,
    };
    bad_hist[4] = HistBin {
        sum_grad: f64::INFINITY,
        sum_hess: 1.0,
    };
    bad_hist[8] = HistBin {
        sum_grad: f64::NEG_INFINITY,
        sum_hess: 1.0,
    };
    let bad_cnt = [2u32; 4];
    let bad_ps = [
        HistBin {
            sum_grad: f64::NAN,
            sum_hess: 4.0,
        },
        HistBin {
            sum_grad: f64::INFINITY,
            sum_hess: 4.0,
        },
        HistBin {
            sum_grad: f64::NEG_INFINITY,
            sum_hess: 4.0,
        },
    ];
    let bad_pg = [0.0; 3];
    for &bk in &backends {
        let win = scan_vector_unconstrained_numerical_split(
            &bad_hist, &bad_cnt, 4, 4, false, 3, &bad_ps, &bad_pg, 8, 0.0, 1, 0.0, 1.0, bk,
        )
        .unwrap();
        assert!(
            win.is_none(),
            "all-nonfinite channels must return None on {bk:?}"
        );

        let mut bg = vec![0.0; 3];
        let mut any = vec![0u8; 3];
        accumulate_oblivious_cell_unconstrained_gains(
            &bad_hist, &bad_cnt, &[1; 3], 4, 3, 8, &bad_ps, &bad_pg, 1, 0.0, 1.0, &mut bg,
            &mut any, bk,
        )
        .unwrap();
        assert_eq!(any, vec![0u8; 3]);
        assert!(bg.iter().all(|v| v.to_bits() == 0));
    }
}

// ============================================================================
// 6. WP-6B-1: accumulate_oblivious_cell_unconstrained_gains_with_missing
//    Independent raw-f64 brute-force multi-cell oracle (ZERO shared helpers,
//    both .sqrt() guarded 0-ULP bit-exact mode & pure unsubtracted suffix mode)
// ============================================================================

/// Completely standalone multi-cell raw-`f64` oracle for
/// [`accumulate_oblivious_cell_unconstrained_gains_with_missing`].
///
/// Zero helpers are shared with production code: no `HistBin::subtract`, no
/// `check_bin_cancellation`, and no `have_cached` carry-forward shortcut.
/// - When `use_guarded_subtraction == true`: evaluates `diff = parent - left` with the exact
///   `.sqrt()` 3-trigger guard (`oracle_exact_cancelled`), verifying **`0`-ULP `to_bits()` parity**
///   against `Scalar`/`Auto`/`Avx2`/`Avx512` on every `bin_gains_{dl,dr}[t]` and
///   `bin_split_any_{dl,dr}[t]`.
/// - When `use_guarded_subtraction == false`: sums left prefixes and right suffixes purely from
///   scratch with ZERO subtraction, verifying cancellation immunity on `+2^40 / 1.0 / -2^40` and
///   `+2^40`-in-`missing_bin` adversarial vectors.
#[allow(clippy::too_many_arguments)]
fn oracle_oblivious_level_with_missing_bruteforce(
    cells_bin: &[Vec<HistBin>],
    cells_cnt: &[Vec<u32>],
    cells_parent_sums: &[Vec<HistBin>],
    cells_parent_gains: &[Vec<f64>],
    cells_count: &[u32],
    level_bin_cnt: &[u32],
    k_fin: usize,
    k_outputs: usize,
    min_child_samples: u32,
    min_child_weight: f64,
    reg_lambda: f64,
    init_dl: &[f64],
    init_any_dl: &[u8],
    init_dr: &[f64],
    init_any_dr: &[u8],
    use_guarded_subtraction: bool,
) -> (Vec<f64>, Vec<u8>, Vec<f64>, Vec<u8>) {
    let n_cuts = k_fin.saturating_sub(1);
    let mut gains_dl = init_dl[..n_cuts].to_vec();
    let mut any_dl = init_any_dl[..n_cuts].to_vec();
    let mut gains_dr = init_dr[..k_fin].to_vec();
    let mut any_dr = init_any_dr[..k_fin].to_vec();
    let eff_min = min_child_samples.max(1);
    if k_fin == 0 {
        return (gains_dl, any_dl, gains_dr, any_dr);
    }
    let mb = k_fin;

    let eval_chan = |lg: f64, lh: f64, rg: f64, rh: f64, pg: f64| -> Option<f64> {
        if !lg.is_finite()
            || !lh.is_finite()
            || !rg.is_finite()
            || !rh.is_finite()
            || lh <= 0.0
            || rh <= 0.0
            || lh < min_child_weight
            || rh < min_child_weight
        {
            return None;
        }
        let dl = lh + reg_lambda;
        let dr = rh + reg_lambda;
        if dl <= 0.0 || dr <= 0.0 {
            return None;
        }
        if (dl < 1e-150 && !(-lg / dl).is_finite()) || (dr < 1e-150 && !(-rg / dr).is_finite()) {
            return None;
        }
        Some((lg * lg) / dl + (rg * rg) / dr - pg)
    };

    for c in 0..cells_bin.len() {
        let cell_count = cells_count[c];
        if cell_count < eff_min.saturating_mul(2) {
            continue;
        }
        let c_bin = &cells_bin[c];
        let c_cnt = &cells_cnt[c];
        let p_sums = &cells_parent_sums[c];
        let p_gains = &cells_parent_gains[c];
        let c_miss_cnt = c_cnt[mb];

        // Interior cuts `t in 0..n_cuts`.
        for t in 0..n_cuts {
            if c_cnt[t] == 0 && level_bin_cnt[t] == 0 {
                continue;
            }
            let fin_nl: u32 = c_cnt[..=t].iter().copied().sum();

            // Direction 1: `default_left = true`.
            let nl_dl = fin_nl.saturating_add(c_miss_cnt);
            if nl_dl >= eff_min
                && cell_count
                    .checked_sub(nl_dl)
                    .is_some_and(|nr_dl| nr_dl >= eff_min)
            {
                let mut any_k = false;
                let mut acc = gains_dl[t];
                for k in 0..k_outputs {
                    let mut lg = 0.0_f64;
                    let mut lh = 0.0_f64;
                    for b in 0..=t {
                        if c_cnt[b] > 0 {
                            lg += c_bin[b * k_outputs + k].sum_grad;
                            lh += c_bin[b * k_outputs + k].sum_hess;
                        }
                    }
                    if c_miss_cnt > 0 {
                        lg += c_bin[mb * k_outputs + k].sum_grad;
                        lh += c_bin[mb * k_outputs + k].sum_hess;
                    }
                    let (rg, rh) = if use_guarded_subtraction {
                        let p = p_sums[k];
                        let l_bin = HistBin {
                            sum_grad: lg,
                            sum_hess: lh,
                        };
                        let diff = HistBin {
                            sum_grad: p.sum_grad - lg,
                            sum_hess: p.sum_hess - lh,
                        };
                        if !oracle_exact_cancelled(p, l_bin, diff) {
                            (diff.sum_grad, diff.sum_hess)
                        } else {
                            let mut sg = 0.0_f64;
                            let mut sh = 0.0_f64;
                            for b in (t + 1)..k_fin {
                                if c_cnt[b] > 0 {
                                    sg += c_bin[b * k_outputs + k].sum_grad;
                                    sh += c_bin[b * k_outputs + k].sum_hess;
                                }
                            }
                            (sg, sh)
                        }
                    } else {
                        let mut sg = 0.0_f64;
                        let mut sh = 0.0_f64;
                        for b in (t + 1)..k_fin {
                            if c_cnt[b] > 0 {
                                sg += c_bin[b * k_outputs + k].sum_grad;
                                sh += c_bin[b * k_outputs + k].sum_hess;
                            }
                        }
                        (sg, sh)
                    };
                    if let Some(dg) = eval_chan(lg, lh, rg, rh, p_gains[k]) {
                        acc += dg;
                        any_k = true;
                    }
                }
                if any_k {
                    any_dl[t] = 1;
                    gains_dl[t] = acc;
                }
            }

            // Direction 2: `default_left = false`.
            if fin_nl >= eff_min
                && cell_count
                    .checked_sub(fin_nl)
                    .is_some_and(|nr_dr| nr_dr >= eff_min)
            {
                let mut any_k = false;
                let mut acc = gains_dr[t];
                for k in 0..k_outputs {
                    let mut lg = 0.0_f64;
                    let mut lh = 0.0_f64;
                    for b in 0..=t {
                        if c_cnt[b] > 0 {
                            lg += c_bin[b * k_outputs + k].sum_grad;
                            lh += c_bin[b * k_outputs + k].sum_hess;
                        }
                    }
                    let (rg, rh) = if use_guarded_subtraction {
                        let p = p_sums[k];
                        let l_bin = HistBin {
                            sum_grad: lg,
                            sum_hess: lh,
                        };
                        let diff = HistBin {
                            sum_grad: p.sum_grad - lg,
                            sum_hess: p.sum_hess - lh,
                        };
                        if !oracle_exact_cancelled(p, l_bin, diff) {
                            (diff.sum_grad, diff.sum_hess)
                        } else {
                            let mut sg = 0.0_f64;
                            let mut sh = 0.0_f64;
                            for b in (t + 1)..k_fin {
                                if c_cnt[b] > 0 {
                                    sg += c_bin[b * k_outputs + k].sum_grad;
                                    sh += c_bin[b * k_outputs + k].sum_hess;
                                }
                            }
                            if c_miss_cnt > 0 {
                                sg += c_bin[mb * k_outputs + k].sum_grad;
                                sh += c_bin[mb * k_outputs + k].sum_hess;
                            }
                            (sg, sh)
                        }
                    } else {
                        let mut sg = 0.0_f64;
                        let mut sh = 0.0_f64;
                        for b in (t + 1)..k_fin {
                            if c_cnt[b] > 0 {
                                sg += c_bin[b * k_outputs + k].sum_grad;
                                sh += c_bin[b * k_outputs + k].sum_hess;
                            }
                        }
                        if c_miss_cnt > 0 {
                            sg += c_bin[mb * k_outputs + k].sum_grad;
                            sh += c_bin[mb * k_outputs + k].sum_hess;
                        }
                        (sg, sh)
                    };
                    if let Some(dg) = eval_chan(lg, lh, rg, rh, p_gains[k]) {
                        acc += dg;
                        any_k = true;
                    }
                }
                if any_k {
                    any_dr[t] = 1;
                    gains_dr[t] = acc;
                }
            }
        }

        // Boundary `{all finite} vs {NaN}` cut (`last_fin = k_fin - 1`, `default_left = false`).
        let last_fin = k_fin - 1;
        let fin_nl: u32 = c_cnt[..k_fin].iter().copied().sum();
        if fin_nl >= eff_min
            && cell_count
                .checked_sub(fin_nl)
                .is_some_and(|nr| nr >= eff_min)
        {
            let mut any_k = false;
            let mut acc = gains_dr[last_fin];
            for k in 0..k_outputs {
                let mut lg = 0.0_f64;
                let mut lh = 0.0_f64;
                for b in 0..k_fin {
                    if c_cnt[b] > 0 {
                        lg += c_bin[b * k_outputs + k].sum_grad;
                        lh += c_bin[b * k_outputs + k].sum_hess;
                    }
                }
                let rg = c_bin[mb * k_outputs + k].sum_grad;
                let rh = c_bin[mb * k_outputs + k].sum_hess;
                if let Some(dg) = eval_chan(lg, lh, rg, rh, p_gains[k]) {
                    acc += dg;
                    any_k = true;
                }
            }
            if any_k {
                any_dr[last_fin] = 1;
                gains_dr[last_fin] = acc;
            }
        }
    }

    (gains_dl, any_dl, gains_dr, any_dr)
}

#[allow(clippy::too_many_arguments)]
fn assert_oblivious_with_missing_matches_oracle(
    label: &str,
    cells_bin: &[Vec<HistBin>],
    cells_cnt: &[Vec<u32>],
    cells_parent_sums: &[Vec<HistBin>],
    cells_parent_gains: &[Vec<f64>],
    cells_count: &[u32],
    level_bin_cnt: &[u32],
    k_fin: usize,
    k_outputs: usize,
    min_child_samples: u32,
    min_child_weight: f64,
    reg_lambda: f64,
    init_dl: &[f64],
    init_any_dl: &[u8],
    init_dr: &[f64],
    init_any_dr: &[u8],
    backends: &[KernelBackend],
    check_unsubtracted_tol: Option<f64>,
) {
    let n_cuts = k_fin.saturating_sub(1);
    let (oracle_dl, oracle_any_dl, oracle_dr, oracle_any_dr) =
        oracle_oblivious_level_with_missing_bruteforce(
            cells_bin,
            cells_cnt,
            cells_parent_sums,
            cells_parent_gains,
            cells_count,
            level_bin_cnt,
            k_fin,
            k_outputs,
            min_child_samples,
            min_child_weight,
            reg_lambda,
            init_dl,
            init_any_dl,
            init_dr,
            init_any_dr,
            true,
        );

    for &bk in backends {
        let mut dl = init_dl[..n_cuts].to_vec();
        let mut any_dl = init_any_dl[..n_cuts].to_vec();
        let mut dr = init_dr[..k_fin].to_vec();
        let mut any_dr = init_any_dr[..k_fin].to_vec();
        for c in 0..cells_bin.len() {
            accumulate_oblivious_cell_unconstrained_gains_with_missing(
                &cells_bin[c],
                &cells_cnt[c],
                level_bin_cnt,
                k_fin,
                k_outputs,
                cells_count[c],
                &cells_parent_sums[c],
                &cells_parent_gains[c],
                min_child_samples,
                min_child_weight,
                reg_lambda,
                &mut dl,
                &mut any_dl,
                &mut dr,
                &mut any_dr,
                bk,
            )
            .unwrap();
        }
        assert_eq!(any_dl, oracle_any_dl, "{label} any_dl mismatch on {bk:?}");
        assert_eq!(any_dr, oracle_any_dr, "{label} any_dr mismatch on {bk:?}");
        for t in 0..n_cuts {
            assert_eq!(
                dl[t].to_bits(),
                oracle_dl[t].to_bits(),
                "{label} 0-ULP dl[{t}] mismatch on {bk:?}: got={} oracle={}",
                dl[t],
                oracle_dl[t]
            );
        }
        for t in 0..k_fin {
            assert_eq!(
                dr[t].to_bits(),
                oracle_dr[t].to_bits(),
                "{label} 0-ULP dr[{t}] mismatch on {bk:?}: got={} oracle={}",
                dr[t],
                oracle_dr[t]
            );
        }
    }

    if let Some(rel_tol) = check_unsubtracted_tol {
        let (pure_dl, pure_any_dl, pure_dr, pure_any_dr) =
            oracle_oblivious_level_with_missing_bruteforce(
                cells_bin,
                cells_cnt,
                cells_parent_sums,
                cells_parent_gains,
                cells_count,
                level_bin_cnt,
                k_fin,
                k_outputs,
                min_child_samples,
                min_child_weight,
                reg_lambda,
                init_dl,
                init_any_dl,
                init_dr,
                init_any_dr,
                false,
            );
        assert_eq!(
            oracle_any_dl, pure_any_dl,
            "{label} guarded vs unsubtracted any_dl mismatch"
        );
        assert_eq!(
            oracle_any_dr, pure_any_dr,
            "{label} guarded vs unsubtracted any_dr mismatch"
        );
        for t in 0..n_cuts {
            let tol = rel_tol * oracle_dl[t].abs().max(pure_dl[t].abs()).max(1e-300);
            assert!(
                (oracle_dl[t] - pure_dl[t]).abs() <= tol,
                "{label} unsubtracted dl[{t}] drift: guarded={} pure={} tol={tol:e}",
                oracle_dl[t],
                pure_dl[t]
            );
        }
        for t in 0..k_fin {
            let tol = rel_tol * oracle_dr[t].abs().max(pure_dr[t].abs()).max(1e-300);
            assert!(
                (oracle_dr[t] - pure_dr[t]).abs() <= tol,
                "{label} unsubtracted dr[{t}] drift: guarded={} pure={} tol={tol:e}",
                oracle_dr[t],
                pure_dr[t]
            );
        }
    }
}

#[test]
fn oracle_oblivious_with_missing_sweep_cells_k_and_k_fin_zero_ulp() {
    let mut rng = Xoshiro256PlusPlus::from_seed(0x6B01_0001);
    let backends = available_backends();

    #[cfg(not(miri))]
    let ks = [1usize, 2, 3, 4, 5, 7, 8, 9, 15, 20, 35];
    #[cfg(miri)]
    let ks = [1usize, 2, 3, 4, 5, 7, 9, 12];

    #[cfg(not(miri))]
    let cell_counts = [1usize, 8, 32];
    #[cfg(miri)]
    let cell_counts = [1usize, 3];

    #[cfg(not(miri))]
    let k_fins = [1usize, 2, 5, 19, 64];
    #[cfg(miri)]
    let k_fins = [1usize, 2, 5, 11];

    for (ki, &k) in ks.iter().enumerate() {
        for (ci, &n_cells) in cell_counts.iter().enumerate() {
            for (fi, &k_fin) in k_fins.iter().enumerate() {
                // Under Miri, keep full coverage of every K, every k_fin, and multi-cell
                // combinations while avoiding redundant cartesian repeats.
                #[cfg(miri)]
                if ci > 0 && (ki + fi) % 2 == 1 {
                    continue;
                }
                let _ = (ki, ci, fi);

                let nb = k_fin + 1;
                let n_cuts = k_fin - 1;
                let mut cells_bin = Vec::with_capacity(n_cells);
                let mut cells_cnt = Vec::with_capacity(n_cells);
                let mut cells_ps = Vec::with_capacity(n_cells);
                let mut cells_pg = Vec::with_capacity(n_cells);
                let mut cells_n = Vec::with_capacity(n_cells);
                let mut level_bin_cnt = vec![0u32; n_cuts];
                let reg_lambda = 1.0_f64;

                for c in 0..n_cells {
                    let mut c_bin = vec![HistBin::zero(); nb * k];
                    let mut c_cnt = vec![0u32; nb];
                    let mut p_sums = vec![HistBin::zero(); k];
                    let mut cell_n = 0u32;

                    // Mix cell regimes:
                    // - cell 0: ~18% NaN
                    // - cell % 5 == 1: NaN-free (`c_miss_cnt == 0`)
                    // - cell % 5 == 2: all-NaN (`c_fin_cnt == 0`)
                    // - others: ~18% NaN with sparse finite holes
                    let all_nan_cell = n_cells > 1 && c % 5 == 2;
                    let nan_free_cell = n_cells > 1 && c % 5 == 1;

                    if !all_nan_cell {
                        for b in 0..k_fin {
                            // Leave occasional global empty bins and per-cell holes.
                            if k_fin >= 5 && b == k_fin / 2 {
                                continue;
                            }
                            if k_fin >= 5 && ((b + c) % 4 == 1) {
                                continue;
                            }
                            let cnt = ((rng.next_u64() % 6) + 2) as u32;
                            c_cnt[b] = cnt;
                            cell_n += cnt;
                            if b < n_cuts {
                                level_bin_cnt[b] = level_bin_cnt[b].saturating_add(cnt);
                            }
                            for ch in 0..k {
                                let g = (rng.next_f64() * 2.0 - 1.0) * 3.0;
                                let h = rng.next_f64() * 1.5 + 0.25;
                                c_bin[b * k + ch] = HistBin {
                                    sum_grad: g,
                                    sum_hess: h,
                                };
                                p_sums[ch].sum_grad += g;
                                p_sums[ch].sum_hess += h;
                            }
                        }
                    }

                    if !nan_free_cell {
                        // ~18% NaN (or >= 3 samples so boundary / dl / dr are active).
                        let mc = if all_nan_cell {
                            8u32
                        } else {
                            (cell_n / 5).max(3)
                        };
                        c_cnt[k_fin] = mc;
                        cell_n += mc;
                        for ch in 0..k {
                            let g = (rng.next_f64() * 2.0 - 1.0) * 3.0;
                            let h = rng.next_f64() * 1.5 + 0.25;
                            c_bin[k_fin * k + ch] = HistBin {
                                sum_grad: g,
                                sum_hess: h,
                            };
                            p_sums[ch].sum_grad += g;
                            p_sums[ch].sum_hess += h;
                        }
                    }

                    let p_gains: Vec<f64> = p_sums
                        .iter()
                        .map(|p| (p.sum_grad * p.sum_grad) / (p.sum_hess + reg_lambda))
                        .collect();
                    cells_bin.push(c_bin);
                    cells_cnt.push(c_cnt);
                    cells_ps.push(p_sums);
                    cells_pg.push(p_gains);
                    cells_n.push(cell_n);
                }

                let init_dl: Vec<f64> = (0..n_cuts).map(|t| (t as f64) * 0.0625).collect();
                let init_any_dl = vec![0u8; n_cuts];
                let init_dr: Vec<f64> = (0..k_fin).map(|t| (t as f64) * 0.03125).collect();
                let init_any_dr = vec![0u8; k_fin];

                assert_oblivious_with_missing_matches_oracle(
                    &format!("sweep K={k} cells={n_cells} k_fin={k_fin}"),
                    &cells_bin,
                    &cells_cnt,
                    &cells_ps,
                    &cells_pg,
                    &cells_n,
                    &level_bin_cnt,
                    k_fin,
                    k,
                    2,
                    1e-3,
                    reg_lambda,
                    &init_dl,
                    &init_any_dl,
                    &init_dr,
                    &init_any_dr,
                    &backends,
                    Some(1e-10),
                );
            }
        }
    }
}

#[test]
fn oracle_oblivious_with_missing_traps_cancellation_scales_and_errors() {
    let mut rng = Xoshiro256PlusPlus::from_seed(0x6B01_0002);
    let backends = available_backends();
    let big = (1u64 << 40) as f64;

    // 1. All-NaN entire level (`c_fin_cnt == 0` in every cell) -> zero splits emitted.
    for &k in &[1usize, 4, 7, 20] {
        let k_fin = 5usize;
        let nb = k_fin + 1;
        let n_cuts = k_fin - 1;
        let mut c_bin = vec![HistBin::zero(); nb * k];
        let mut c_cnt = vec![0u32; nb];
        c_cnt[k_fin] = 10;
        let mut p_sums = vec![HistBin::zero(); k];
        for ch in 0..k {
            c_bin[k_fin * k + ch] = HistBin {
                sum_grad: 2.5,
                sum_hess: 1.5,
            };
            p_sums[ch] = c_bin[k_fin * k + ch];
        }
        let p_gains: Vec<f64> = p_sums
            .iter()
            .map(|p| (p.sum_grad * p.sum_grad) / (p.sum_hess + 1.0))
            .collect();
        assert_oblivious_with_missing_matches_oracle(
            &format!("all-NaN level K={k}"),
            &[c_bin],
            &[c_cnt],
            &[p_sums],
            &[p_gains],
            &[10],
            &vec![1u32; n_cuts],
            k_fin,
            k,
            2,
            0.0,
            1.0,
            &vec![0.0; n_cuts],
            &vec![0u8; n_cuts],
            &vec![0.0; k_fin],
            &vec![0u8; k_fin],
            &backends,
            Some(0.0),
        );
    }

    // 2. Single-finite-bin + NaN (`k_fin == 1, nb == 2`) where boundary `t = 0, dr` MUST fire!
    for &k in &[1usize, 2, 3, 4, 7, 20] {
        let mut c_bin = vec![HistBin::zero(); 2 * k];
        let c_cnt = vec![6u32, 5u32];
        let mut p_sums = vec![HistBin::zero(); k];
        for ch in 0..k {
            c_bin[ch] = HistBin {
                sum_grad: 4.0 + ch as f64,
                sum_hess: 2.0,
            };
            c_bin[k + ch] = HistBin {
                sum_grad: -3.5 - ch as f64,
                sum_hess: 1.5,
            };
            p_sums[ch] = HistBin {
                sum_grad: c_bin[ch].sum_grad + c_bin[k + ch].sum_grad,
                sum_hess: c_bin[ch].sum_hess + c_bin[k + ch].sum_hess,
            };
        }
        let p_gains: Vec<f64> = p_sums
            .iter()
            .map(|p| (p.sum_grad * p.sum_grad) / (p.sum_hess + 1.0))
            .collect();
        let mut dr = vec![0.0_f64; 1];
        let mut any_dr = vec![0u8; 1];
        accumulate_oblivious_cell_unconstrained_gains_with_missing(
            &c_bin,
            &c_cnt,
            &[],
            1,
            k,
            11,
            &p_sums,
            &p_gains,
            2,
            0.0,
            1.0,
            &mut [],
            &mut [],
            &mut dr,
            &mut any_dr,
            KernelBackend::Scalar,
        )
        .unwrap();
        assert_eq!(any_dr, vec![1u8], "k_fin==1 boundary must fire for K={k}");
        assert!(dr[0] > 0.0, "k_fin==1 boundary gain must be > 0 for K={k}");
        assert_oblivious_with_missing_matches_oracle(
            &format!("k_fin==1 boundary K={k}"),
            &[c_bin],
            &[c_cnt],
            &[p_sums],
            &[p_gains],
            &[11],
            &[],
            1,
            k,
            2,
            0.0,
            1.0,
            &[],
            &[],
            &[0.0],
            &[0],
            &backends,
            Some(0.0),
        );
    }

    // 3. Trap A (leading empty bins `c_cnt[0]==0, c_cnt[1]==0` with `level_bin_cnt>0` &
    //    `c_miss_cnt >= eff_min`), Trap B (`fin_nl == c_fin_cnt` `dr`-valid before `n_cuts`),
    //    and multi-hole carry-forward across packed flush lengths `1..=8`.
    for &k in &[1usize, 2, 3, 4, 7, 12] {
        for run_len in 1usize..=8 {
            // Layout: [0: empty (Trap A), 1: empty (Trap A cache), 2..2+run_len: active,
            //          2+run_len: empty hole, 3+run_len: active (reaches c_fin_cnt -> Trap B),
            //          4+run_len: empty (Trap B cache), 5+run_len: empty (last_fin)]
            let k_fin = 6 + run_len;
            let nb = k_fin + 1;
            let n_cuts = k_fin - 1;
            let mut c_bin = vec![HistBin::zero(); nb * k];
            let mut c_cnt = vec![0u32; nb];
            let lvl_cnt = vec![1u32; n_cuts];
            let mut p_sums = vec![HistBin::zero(); k];
            let mut cell_n = 0u32;

            for b in 2..(2 + run_len) {
                c_cnt[b] = 2;
                cell_n += 2;
                for ch in 0..k {
                    let g = (rng.next_f64() - 0.5) * 5.0;
                    let h = rng.next_f64() + 0.5;
                    c_bin[b * k + ch] = HistBin {
                        sum_grad: g,
                        sum_hess: h,
                    };
                    p_sums[ch].sum_grad += g;
                    p_sums[ch].sum_hess += h;
                }
            }
            let b_trap_b = 3 + run_len;
            c_cnt[b_trap_b] = 2;
            cell_n += 2;
            for ch in 0..k {
                let g = (rng.next_f64() - 0.5) * 5.0;
                let h = rng.next_f64() + 0.5;
                c_bin[b_trap_b * k + ch] = HistBin {
                    sum_grad: g,
                    sum_hess: h,
                };
                p_sums[ch].sum_grad += g;
                p_sums[ch].sum_hess += h;
            }
            c_cnt[k_fin] = 4; // >= eff_min_samples = 2 -> activates BOTH Trap A & Trap B!
            cell_n += 4;
            for ch in 0..k {
                let g = (rng.next_f64() - 0.5) * 5.0;
                let h = rng.next_f64() + 0.5;
                c_bin[k_fin * k + ch] = HistBin {
                    sum_grad: g,
                    sum_hess: h,
                };
                p_sums[ch].sum_grad += g;
                p_sums[ch].sum_hess += h;
            }
            let p_gains: Vec<f64> = p_sums
                .iter()
                .map(|p| (p.sum_grad * p.sum_grad) / (p.sum_hess + 1.0))
                .collect();

            assert_oblivious_with_missing_matches_oracle(
                &format!("TrapA+TrapB+holes K={k} run_len={run_len}"),
                &[c_bin],
                &[c_cnt],
                &[p_sums],
                &[p_gains],
                &[cell_n],
                &lvl_cnt,
                k_fin,
                k,
                2,
                0.0,
                1.0,
                &vec![0.0; n_cuts],
                &vec![0u8; n_cuts],
                &vec![0.0; k_fin],
                &vec![0u8; k_fin],
                &backends,
                Some(1e-10),
            );
        }
    }

    // 4. Adversarial cancellation:
    //    (A) `+2^40 / 1.0 / -2^40` in finite bins
    //    (B) `+2^40` in `missing_bin` with `1.0` in finite bins (directly proves no `+mb - mb` drift!)
    //    (C) Single-channel `k_bad` outlier in `K = 7` and `K = 20`
    #[cfg(not(miri))]
    let cancel_ks = [1usize, 2, 4, 7, 20];
    #[cfg(miri)]
    let cancel_ks = [1usize, 4, 7, 12];

    for &k in &cancel_ks {
        let k_fin = 8usize;
        let nb = k_fin + 1;
        let n_cuts = k_fin - 1;
        let c_cnt = vec![2u32, 2, 0, 2, 2, 0, 2, 2, 3];
        let lvl_cnt = vec![1u32; n_cuts];
        let cell_n: u32 = c_cnt.iter().sum();

        for &mode in &["finite_2_40", "missing_2_40"] {
            let mut c_bin = vec![HistBin::zero(); nb * k];
            let mut p_sums = vec![HistBin::zero(); k];
            let k_bad = k / 2;
            let fin_vals = [big, -big, 0.0, 1.0, -3.5, 0.0, 2.25, -0.75];
            for b in 0..k_fin {
                for ch in 0..k {
                    let g = if mode == "finite_2_40" && ch == k_bad {
                        fin_vals[b]
                    } else if mode == "missing_2_40" && ch == k_bad {
                        if c_cnt[b] > 0 { 1.0 } else { 0.0 }
                    } else if c_cnt[b] > 0 {
                        (b as f64) - 3.0
                    } else {
                        0.0
                    };
                    let h = if c_cnt[b] > 0 { 1.0 } else { 0.0 };
                    c_bin[b * k + ch] = HistBin {
                        sum_grad: g,
                        sum_hess: h,
                    };
                    if c_cnt[b] > 0 {
                        p_sums[ch].sum_grad += g;
                        p_sums[ch].sum_hess += h;
                    }
                }
            }
            for ch in 0..k {
                let g = if mode == "missing_2_40" && ch == k_bad {
                    big
                } else {
                    -1.25
                };
                let h = 1.5;
                c_bin[k_fin * k + ch] = HistBin {
                    sum_grad: g,
                    sum_hess: h,
                };
                p_sums[ch].sum_grad += g;
                p_sums[ch].sum_hess += h;
            }
            let p_gains: Vec<f64> = p_sums
                .iter()
                .map(|p| (p.sum_grad * p.sum_grad) / (p.sum_hess + 1.0))
                .collect();

            assert_oblivious_with_missing_matches_oracle(
                &format!("cancel {mode} K={k} k_bad={k_bad}"),
                &[c_bin],
                std::slice::from_ref(&c_cnt),
                &[p_sums],
                &[p_gains],
                &[cell_n],
                &lvl_cnt,
                k_fin,
                k,
                2,
                0.0,
                1.0,
                &vec![0.0; n_cuts],
                &vec![0u8; n_cuts],
                &vec![0.0; k_fin],
                &vec![0u8; k_fin],
                &backends,
                Some(1e-10),
            );
        }
    }

    // 5. Extreme numerical scales (`1e-50`, `1e-9`, `1.0`, `1e8`, `1e13`), subnormal
    //    `f64::MIN_POSITIVE * 0.25` (`dl < 1e-150` guard), `±0.0`, and `NaN`/`±Inf` rejection.
    let scales = [1e-50_f64, 1e-9, 1.0, 1e8, 1e13, f64::MIN_POSITIVE * 0.25];
    for &scale in &scales {
        for &k in &[1usize, 4, 7, 12] {
            let k_fin = 6usize;
            let nb = k_fin + 1;
            let n_cuts = k_fin - 1;
            let c_cnt = vec![2u32, 0, 2, 2, 2, 2, 3];
            let lvl_cnt = vec![1u32; n_cuts];
            let cell_n: u32 = c_cnt.iter().sum();
            let mut c_bin = vec![HistBin::zero(); nb * k];
            let mut p_sums = vec![HistBin::zero(); k];
            for b in 0..nb {
                for ch in 0..k {
                    if c_cnt[b] == 0 {
                        c_bin[b * k + ch] = HistBin {
                            sum_grad: -0.0,
                            sum_hess: 0.0,
                        };
                    } else {
                        let g = (rng.next_f64() * 2.0 - 1.0) * scale;
                        let h = (rng.next_f64() * 0.9 + 0.1) * scale;
                        c_bin[b * k + ch] = HistBin {
                            sum_grad: g,
                            sum_hess: h,
                        };
                        p_sums[ch].sum_grad += g;
                        p_sums[ch].sum_hess += h;
                    }
                }
            }
            let reg_lambda = if scale < 1e-150 { 0.0 } else { 1e-2 * scale };
            let p_gains: Vec<f64> = p_sums
                .iter()
                .map(|p| {
                    let d = p.sum_hess + reg_lambda;
                    if d > 0.0 && (-p.sum_grad / d).is_finite() {
                        (p.sum_grad * p.sum_grad) / d
                    } else {
                        0.0
                    }
                })
                .collect();
            assert_oblivious_with_missing_matches_oracle(
                &format!("scale={scale:e} K={k}"),
                &[c_bin],
                &[c_cnt],
                &[p_sums],
                &[p_gains],
                &[cell_n],
                &lvl_cnt,
                k_fin,
                k,
                2,
                0.0,
                reg_lambda,
                &vec![0.0; n_cuts],
                &vec![0u8; n_cuts],
                &vec![0.0; k_fin],
                &vec![0u8; k_fin],
                &backends,
                Some(1e-10),
            );
        }
    }

    // NaN / +/-Inf channels must be cleanly skipped without emitting NaN or poisoning valid channels.
    let k = 4usize;
    let k_fin = 4usize;
    let nb = k_fin + 1;
    let n_cuts = k_fin - 1;
    let mut bad_bin = vec![
        HistBin {
            sum_grad: 1.5,
            sum_hess: 1.0,
        };
        nb * k
    ];
    bad_bin[0].sum_grad = f64::NAN;
    bad_bin[k + 1].sum_grad = f64::INFINITY;
    bad_bin[2 * k + 2].sum_grad = f64::NEG_INFINITY;
    let bad_cnt = vec![2u32; nb];
    let bad_ps = vec![
        HistBin {
            sum_grad: f64::NAN,
            sum_hess: 5.0,
        },
        HistBin {
            sum_grad: f64::INFINITY,
            sum_hess: 5.0,
        },
        HistBin {
            sum_grad: f64::NEG_INFINITY,
            sum_hess: 5.0,
        },
        HistBin {
            sum_grad: 7.5,
            sum_hess: 5.0,
        },
    ];
    let bad_pg = vec![0.0, 0.0, 0.0, (7.5 * 7.5) / 6.0];
    assert_oblivious_with_missing_matches_oracle(
        "nonfinite channel isolation K=4",
        &[bad_bin],
        &[bad_cnt],
        &[bad_ps],
        &[bad_pg],
        &[10],
        &vec![1u32; n_cuts],
        k_fin,
        k,
        2,
        0.0,
        1.0,
        &vec![0.0; n_cuts],
        &vec![0u8; n_cuts],
        &vec![0.0; k_fin],
        &vec![0u8; k_fin],
        &backends,
        None,
    );

    // 6. Shape-mismatch & validation contract tests.
    let ps3 = [HistBin::zero(); 3];
    let pg3 = [0.0; 3];
    let hb_ok = vec![HistBin::zero(); 4 * 3];
    let cnt_ok = vec![1u32; 4];
    let lvl_ok = vec![1u32; 2];
    let mut dl_ok = vec![0.0; 2];
    let mut any_dl_ok = vec![0u8; 2];
    let mut dr_ok = vec![0.0; 3];
    let mut any_dr_ok = vec![0u8; 3];

    // k_outputs == 0 -> InvalidConfig
    assert!(matches!(
        accumulate_oblivious_cell_unconstrained_gains_with_missing(
            &hb_ok,
            &cnt_ok,
            &lvl_ok,
            3,
            0,
            4,
            &ps3,
            &pg3,
            1,
            0.0,
            1.0,
            &mut dl_ok,
            &mut any_dl_ok,
            &mut dr_ok,
            &mut any_dr_ok,
            KernelBackend::Scalar,
        ),
        Err(ArborError::InvalidConfig {
            field: "k_outputs",
            ..
        })
    ));

    // k_fin == 0 -> Ok(()) after checking parent_sums & parent_gains
    assert!(
        accumulate_oblivious_cell_unconstrained_gains_with_missing(
            &[],
            &[],
            &[],
            0,
            3,
            0,
            &ps3,
            &pg3,
            1,
            0.0,
            1.0,
            &mut [],
            &mut [],
            &mut [],
            &mut [],
            KernelBackend::Scalar,
        )
        .is_ok()
    );
    assert!(matches!(
        accumulate_oblivious_cell_unconstrained_gains_with_missing(
            &[],
            &[],
            &[],
            0,
            3,
            0,
            &ps3[..2],
            &pg3,
            1,
            0.0,
            1.0,
            &mut [],
            &mut [],
            &mut [],
            &mut [],
            KernelBackend::Scalar,
        ),
        Err(ArborError::ShapeMismatch { .. })
    ));
    assert!(matches!(
        accumulate_oblivious_cell_unconstrained_gains_with_missing(
            &[],
            &[],
            &[],
            0,
            3,
            0,
            &ps3,
            &pg3[..2],
            1,
            0.0,
            1.0,
            &mut [],
            &mut [],
            &mut [],
            &mut [],
            KernelBackend::Scalar,
        ),
        Err(ArborError::ShapeMismatch { .. })
    ));

    // k_fin + 1 overflow -> InvalidData
    assert!(matches!(
        accumulate_oblivious_cell_unconstrained_gains_with_missing(
            &hb_ok,
            &cnt_ok,
            &lvl_ok,
            usize::MAX,
            3,
            4,
            &ps3,
            &pg3,
            1,
            0.0,
            1.0,
            &mut dl_ok,
            &mut any_dl_ok,
            &mut dr_ok,
            &mut any_dr_ok,
            KernelBackend::Scalar,
        ),
        Err(ArborError::InvalidData { .. })
    ));

    // Short c_bin, c_cnt, level_bin_cnt, bin_gains_dl, bin_split_any_dl, bin_gains_dr, bin_split_any_dr
    assert!(matches!(
        accumulate_oblivious_cell_unconstrained_gains_with_missing(
            &hb_ok[..11],
            &cnt_ok,
            &lvl_ok,
            3,
            3,
            4,
            &ps3,
            &pg3,
            1,
            0.0,
            1.0,
            &mut dl_ok,
            &mut any_dl_ok,
            &mut dr_ok,
            &mut any_dr_ok,
            KernelBackend::Scalar,
        ),
        Err(ArborError::ShapeMismatch { .. })
    ));
    assert!(matches!(
        accumulate_oblivious_cell_unconstrained_gains_with_missing(
            &hb_ok,
            &cnt_ok[..3],
            &lvl_ok,
            3,
            3,
            4,
            &ps3,
            &pg3,
            1,
            0.0,
            1.0,
            &mut dl_ok,
            &mut any_dl_ok,
            &mut dr_ok,
            &mut any_dr_ok,
            KernelBackend::Scalar,
        ),
        Err(ArborError::ShapeMismatch { .. })
    ));
    assert!(matches!(
        accumulate_oblivious_cell_unconstrained_gains_with_missing(
            &hb_ok,
            &cnt_ok,
            &lvl_ok[..1],
            3,
            3,
            4,
            &ps3,
            &pg3,
            1,
            0.0,
            1.0,
            &mut dl_ok,
            &mut any_dl_ok,
            &mut dr_ok,
            &mut any_dr_ok,
            KernelBackend::Scalar,
        ),
        Err(ArborError::ShapeMismatch { .. })
    ));
    assert!(matches!(
        accumulate_oblivious_cell_unconstrained_gains_with_missing(
            &hb_ok,
            &cnt_ok,
            &lvl_ok,
            3,
            3,
            4,
            &ps3,
            &pg3,
            1,
            0.0,
            1.0,
            &mut dl_ok[..1],
            &mut any_dl_ok,
            &mut dr_ok,
            &mut any_dr_ok,
            KernelBackend::Scalar,
        ),
        Err(ArborError::ShapeMismatch { .. })
    ));
    assert!(matches!(
        accumulate_oblivious_cell_unconstrained_gains_with_missing(
            &hb_ok,
            &cnt_ok,
            &lvl_ok,
            3,
            3,
            4,
            &ps3,
            &pg3,
            1,
            0.0,
            1.0,
            &mut dl_ok,
            &mut any_dl_ok[..1],
            &mut dr_ok,
            &mut any_dr_ok,
            KernelBackend::Scalar,
        ),
        Err(ArborError::ShapeMismatch { .. })
    ));
    assert!(matches!(
        accumulate_oblivious_cell_unconstrained_gains_with_missing(
            &hb_ok,
            &cnt_ok,
            &lvl_ok,
            3,
            3,
            4,
            &ps3,
            &pg3,
            1,
            0.0,
            1.0,
            &mut dl_ok,
            &mut any_dl_ok,
            &mut dr_ok[..2],
            &mut any_dr_ok,
            KernelBackend::Scalar,
        ),
        Err(ArborError::ShapeMismatch { .. })
    ));
    assert!(matches!(
        accumulate_oblivious_cell_unconstrained_gains_with_missing(
            &hb_ok,
            &cnt_ok,
            &lvl_ok,
            3,
            3,
            4,
            &ps3,
            &pg3,
            1,
            0.0,
            1.0,
            &mut dl_ok,
            &mut any_dl_ok,
            &mut dr_ok,
            &mut any_dr_ok[..2],
            KernelBackend::Scalar,
        ),
        Err(ArborError::ShapeMismatch { .. })
    ));
}
