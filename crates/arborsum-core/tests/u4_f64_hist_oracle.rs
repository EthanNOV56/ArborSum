//! Independent reference oracle and adversarial differential tests for `DenseU4` `f64`/`f32`
//! 4-buffer and deterministic 1-buffer (`det_block`) histogram kernels.
//!
//! Strictly obeys AGENTS.md §4 (zero shared helpers with `arborsum_core::kernels::histogram`).

use arborsum_core::arena::AlignedVec;
use arborsum_core::dataset::{FeatureColumn, FeatureColumnMeta};
use arborsum_core::error::ArborError;
use arborsum_core::kernels::histogram::{
    KernelBackend, build_column_histogram_det_block_contiguous,
    build_column_histogram_det_block_contiguous_f64, build_column_histogram_det_block_indexed,
    build_column_histogram_det_block_indexed_f64, build_histogram_dense_u4_contiguous,
    build_histogram_dense_u4_contiguous_f64, build_histogram_dense_u4_indexed,
    build_histogram_dense_u4_indexed_f64,
};
use arborsum_core::types::{FeatureKind, GradHess, GradHessF64, HistBin};

/// Completely independent nibble reader (`row` even => low 4 bits, `row` odd => high 4 bits).
fn oracle_read_u4(packed: &[u8], row: usize) -> u8 {
    let byte = packed[row / 2];
    if row.is_multiple_of(2) {
        byte & 0x0F
    } else {
        (byte >> 4) & 0x0F
    }
}

/// Independent mathematical reference oracle for 4-buffer / 1-buffer `DenseU4` contiguous accumulation.
fn oracle_u4_contiguous_f64(
    packed: &[u8],
    start: usize,
    end: usize,
    grads: &[GradHessF64],
    num_bins: u16,
) -> Result<(Vec<HistBin>, Vec<u32>), (usize, u16)> {
    let nb = usize::from(num_bins);
    let n = end - start;
    let threshold = (4 * nb).max(64);
    let mut out_h = vec![HistBin::zero(); nb];
    let mut out_c = vec![0u32; nb];

    if n >= threshold {
        let mut h_lanes = [
            vec![HistBin::zero(); nb],
            vec![HistBin::zero(); nb],
            vec![HistBin::zero(); nb],
            vec![HistBin::zero(); nb],
        ];
        let mut c_lanes = [
            vec![0u32; nb],
            vec![0u32; nb],
            vec![0u32; nb],
            vec![0u32; nb],
        ];
        let full = (n / 4) * 4;
        for (pos, gh) in grads[..full].iter().enumerate() {
            let b = u16::from(oracle_read_u4(packed, start + pos));
            if b >= num_bins {
                return Err((pos, b));
            }
            let lane = pos % 4;
            let idx = usize::from(b);
            h_lanes[lane][idx].sum_grad += gh.grad;
            h_lanes[lane][idx].sum_hess += gh.hess;
            c_lanes[lane][idx] += 1;
        }
        for bin in 0..nb {
            let g = ((h_lanes[0][bin].sum_grad + h_lanes[1][bin].sum_grad)
                + h_lanes[2][bin].sum_grad)
                + h_lanes[3][bin].sum_grad;
            let h = ((h_lanes[0][bin].sum_hess + h_lanes[1][bin].sum_hess)
                + h_lanes[2][bin].sum_hess)
                + h_lanes[3][bin].sum_hess;
            out_h[bin] = HistBin {
                sum_grad: g,
                sum_hess: h,
            };
            out_c[bin] = c_lanes[0][bin] + c_lanes[1][bin] + c_lanes[2][bin] + c_lanes[3][bin];
        }
        for (k, gh) in grads[full..n].iter().enumerate() {
            let pos = full + k;
            let b = u16::from(oracle_read_u4(packed, start + pos));
            if b >= num_bins {
                return Err((pos, b));
            }
            let idx = usize::from(b);
            out_h[idx].sum_grad += gh.grad;
            out_h[idx].sum_hess += gh.hess;
            out_c[idx] += 1;
        }
    } else {
        for (pos, gh) in grads[..n].iter().enumerate() {
            let b = u16::from(oracle_read_u4(packed, start + pos));
            if b >= num_bins {
                return Err((pos, b));
            }
            let idx = usize::from(b);
            out_h[idx].sum_grad += gh.grad;
            out_h[idx].sum_hess += gh.hess;
            out_c[idx] += 1;
        }
    }
    Ok((out_h, out_c))
}

#[derive(Debug, PartialEq, Eq)]
enum OracleIdxErr {
    Oob(u32),
    BadBin(usize, u16),
}

/// Independent mathematical reference oracle for 4-buffer / 1-buffer `DenseU4` indexed accumulation.
fn oracle_u4_indexed_f64(
    packed: &[u8],
    num_rows: usize,
    indices: &[u32],
    grads: &[GradHessF64],
    num_bins: u16,
) -> Result<(Vec<HistBin>, Vec<u32>), OracleIdxErr> {
    let nb = usize::from(num_bins);
    let n = indices.len();
    let threshold = (4 * nb).max(64);
    let mut out_h = vec![HistBin::zero(); nb];
    let mut out_c = vec![0u32; nb];

    if n >= threshold {
        let mut h_lanes = [
            vec![HistBin::zero(); nb],
            vec![HistBin::zero(); nb],
            vec![HistBin::zero(); nb],
            vec![HistBin::zero(); nb],
        ];
        let mut c_lanes = [
            vec![0u32; nb],
            vec![0u32; nb],
            vec![0u32; nb],
            vec![0u32; nb],
        ];
        let full = (n / 4) * 4;
        for pos in 0..full {
            let rid = indices[pos];
            if (rid as usize) >= num_rows {
                return Err(OracleIdxErr::Oob(rid));
            }
            let b = u16::from(oracle_read_u4(packed, rid as usize));
            if b >= num_bins {
                return Err(OracleIdxErr::BadBin(pos, b));
            }
            let lane = pos % 4;
            let idx = usize::from(b);
            h_lanes[lane][idx].sum_grad += grads[pos].grad;
            h_lanes[lane][idx].sum_hess += grads[pos].hess;
            c_lanes[lane][idx] += 1;
        }
        for bin in 0..nb {
            let g = ((h_lanes[0][bin].sum_grad + h_lanes[1][bin].sum_grad)
                + h_lanes[2][bin].sum_grad)
                + h_lanes[3][bin].sum_grad;
            let h = ((h_lanes[0][bin].sum_hess + h_lanes[1][bin].sum_hess)
                + h_lanes[2][bin].sum_hess)
                + h_lanes[3][bin].sum_hess;
            out_h[bin] = HistBin {
                sum_grad: g,
                sum_hess: h,
            };
            out_c[bin] = c_lanes[0][bin] + c_lanes[1][bin] + c_lanes[2][bin] + c_lanes[3][bin];
        }
        for pos in full..n {
            let rid = indices[pos];
            if (rid as usize) >= num_rows {
                return Err(OracleIdxErr::Oob(rid));
            }
            let b = u16::from(oracle_read_u4(packed, rid as usize));
            if b >= num_bins {
                return Err(OracleIdxErr::BadBin(pos, b));
            }
            let idx = usize::from(b);
            out_h[idx].sum_grad += grads[pos].grad;
            out_h[idx].sum_hess += grads[pos].hess;
            out_c[idx] += 1;
        }
    } else {
        for pos in 0..n {
            let rid = indices[pos];
            if (rid as usize) >= num_rows {
                return Err(OracleIdxErr::Oob(rid));
            }
            let b = u16::from(oracle_read_u4(packed, rid as usize));
            if b >= num_bins {
                return Err(OracleIdxErr::BadBin(pos, b));
            }
            let idx = usize::from(b);
            out_h[idx].sum_grad += grads[pos].grad;
            out_h[idx].sum_hess += grads[pos].hess;
            out_c[idx] += 1;
        }
    }
    Ok((out_h, out_c))
}

fn assert_hist_zero_ulp(
    actual_h: &[HistBin],
    actual_c: &[u32],
    ref_h: &[HistBin],
    ref_c: &[u32],
    ctx: &str,
) {
    assert_eq!(actual_c, ref_c, "{ctx}: count mismatch");
    assert_eq!(actual_h.len(), ref_h.len(), "{ctx}: hist len mismatch");
    for (b, (a, r)) in actual_h.iter().zip(ref_h.iter()).enumerate() {
        let g_ok = (a.sum_grad.is_nan() && r.sum_grad.is_nan())
            || a.sum_grad.to_bits() == r.sum_grad.to_bits();
        let h_ok = (a.sum_hess.is_nan() && r.sum_hess.is_nan())
            || a.sum_hess.to_bits() == r.sum_hess.to_bits();
        assert!(
            g_ok && h_ok,
            "{ctx}: bin {b} 0-ULP mismatch: actual=({:e} [{:#x}], {:e} [{:#x}]) vs ref=({:e} [{:#x}], {:e} [{:#x}])",
            a.sum_grad,
            a.sum_grad.to_bits(),
            a.sum_hess,
            a.sum_hess.to_bits(),
            r.sum_grad,
            r.sum_grad.to_bits(),
            r.sum_hess,
            r.sum_hess.to_bits(),
        );
    }
}

fn pack_nibbles(bins: &[u8]) -> Vec<u8> {
    let mut out = vec![0u8; bins.len().div_ceil(2)];
    for (r, &b) in bins.iter().enumerate() {
        if r.is_multiple_of(2) {
            out[r / 2] |= b & 0x0F;
        } else {
            out[r / 2] |= (b & 0x0F) << 4;
        }
    }
    out
}

fn next_u64(state: &mut u64) -> u64 {
    *state = state.wrapping_add(0x9E37_79B9_7F4A_7C15);
    let mut z = *state;
    z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
    z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
    z ^ (z >> 31)
}

#[test]
fn dense_u4_f64_and_f32_zero_ulp_independent_oracle_across_alignments_tails_and_scales() {
    let num_rows = 161usize; // odd num_rows exercises odd-tail high-nibble == 0 invariant
    let mut seed = 0x51A0_2026_u64;

    #[cfg(not(miri))]
    let num_bins_list: &[u16] = &[1, 2, 5, 8, 13, 15, 16];
    #[cfg(miri)]
    let num_bins_list: &[u16] = &[1, 7, 15, 16];

    #[cfg(not(miri))]
    let starts: &[usize] = &[0, 1, 2, 3, 7, 8, 15, 16];
    #[cfg(miri)]
    let starts: &[usize] = &[0, 1, 2, 7];

    #[cfg(not(miri))]
    let lengths: &[usize] = &[
        0, 1, 2, 3, 4, 5, 7, 8, 9, 15, 31, 62, 63, 64, 65, 66, 67, 68, 69, 71, 72, 73, 75, 76, 79,
        80, 97, 128, 133, 137,
    ];
    #[cfg(miri)]
    let lengths: &[usize] = &[0, 1, 2, 3, 17, 63, 64, 65, 68, 71, 72, 75, 79];

    // Mandatory adversarial scales from AGENTS.md §4 + 2^40 drift + subnormals.
    let scales: &[f64] = &[
        1e-50,
        1e-9,
        1.0,
        1e8,
        1e13,
        f64::MIN_POSITIVE * 0.25,
        1_099_511_627_776.0, // 2^40
    ];

    for &num_bins in num_bins_list {
        let mut raw_bins = Vec::with_capacity(num_rows);
        for r in 0..num_rows {
            let b = if num_bins == 1 {
                0
            } else {
                (next_u64(&mut seed) % u64::from(num_bins)) as u8
            };
            raw_bins.push(b);
            let _ = r;
        }
        let packed = pack_nibbles(&raw_bins);

        for &scale in scales {
            let mut grads_all = Vec::with_capacity(num_rows);
            let mut grads_f32_all = Vec::with_capacity(num_rows);
            for r in 0..num_rows {
                let u = ((next_u64(&mut seed) >> 11) as f64) * (1.0 / ((1u64 << 53) as f64)) - 0.5;
                let v = ((next_u64(&mut seed) >> 11) as f64) * (1.0 / ((1u64 << 53) as f64));
                // Mix 2^40 outlier + O(1) increments to catch any accumulation-order drift at 0 ULP!
                let g = if scale == 1_099_511_627_776.0 && r.is_multiple_of(7) {
                    scale + u
                } else if scale == 1_099_511_627_776.0 {
                    u * 3.0
                } else {
                    u * scale
                };
                let h = if scale == 1_099_511_627_776.0 && r.is_multiple_of(11) {
                    scale + v
                } else if scale == 1_099_511_627_776.0 {
                    0.125 + v
                } else {
                    (0.25 + v) * scale
                };
                grads_all.push(GradHessF64::new(g, h));
                let g32 = (u * 4.0) as f32;
                let h32 = (0.25 + v) as f32;
                grads_f32_all.push(GradHess::new(g32, h32));
            }

            let nb = usize::from(num_bins);
            let mut out_h = vec![HistBin::zero(); nb];
            let mut out_c = vec![0u32; nb];
            let mut out_h_f32_s = vec![HistBin::zero(); nb];
            let mut out_c_f32_s = vec![0u32; nb];
            let mut out_h_f32_a = vec![HistBin::zero(); nb];
            let mut out_c_f32_a = vec![0u32; nb];

            for &start in starts {
                for &len in lengths {
                    if start + len > num_rows {
                        continue;
                    }
                    let end = start + len;
                    let g_slice = &grads_all[start..end];
                    let (ref_h, ref_c) =
                        oracle_u4_contiguous_f64(&packed, start, end, g_slice, num_bins).unwrap();

                    build_histogram_dense_u4_contiguous_f64(
                        &packed,
                        num_rows,
                        start..end,
                        g_slice,
                        num_bins,
                        &mut out_h,
                        &mut out_c,
                        KernelBackend::Auto,
                    )
                    .unwrap();
                    assert_hist_zero_ulp(
                        &out_h,
                        &out_c,
                        &ref_h,
                        &ref_c,
                        &format!("u4_contig_f64 nb={num_bins} scale={scale:e} {start}..{end}"),
                    );

                    // Also verify f32 Scalar == Auto (Avx2) == widened-f64 oracle at 0 ULP.
                    let g32_slice = &grads_f32_all[start..end];
                    let g32_as_f64: Vec<GradHessF64> =
                        g32_slice.iter().copied().map(GradHessF64::from).collect();
                    let (ref_h32, ref_c32) =
                        oracle_u4_contiguous_f64(&packed, start, end, &g32_as_f64, num_bins)
                            .unwrap();
                    build_histogram_dense_u4_contiguous(
                        &packed,
                        num_rows,
                        start..end,
                        g32_slice,
                        num_bins,
                        &mut out_h_f32_s,
                        &mut out_c_f32_s,
                        KernelBackend::Scalar,
                    )
                    .unwrap();
                    build_histogram_dense_u4_contiguous(
                        &packed,
                        num_rows,
                        start..end,
                        g32_slice,
                        num_bins,
                        &mut out_h_f32_a,
                        &mut out_c_f32_a,
                        KernelBackend::Auto,
                    )
                    .unwrap();
                    assert_hist_zero_ulp(
                        &out_h_f32_s,
                        &out_c_f32_s,
                        &ref_h32,
                        &ref_c32,
                        "u4_f32_scalar",
                    );
                    assert_hist_zero_ulp(
                        &out_h_f32_a,
                        &out_c_f32_a,
                        &ref_h32,
                        &ref_c32,
                        "u4_f32_auto",
                    );
                }
            }

            // Indexed f64 & f32 parity across all lengths.
            for &len in lengths {
                if len > num_rows {
                    continue;
                }
                let indices: Vec<u32> = (0..len)
                    .map(|i| ((i * 37 + 13) % num_rows) as u32)
                    .collect();
                let ord_f64: Vec<GradHessF64> =
                    indices.iter().map(|&r| grads_all[r as usize]).collect();
                let (ref_h, ref_c) =
                    oracle_u4_indexed_f64(&packed, num_rows, &indices, &ord_f64, num_bins).unwrap();

                build_histogram_dense_u4_indexed_f64(
                    &packed,
                    num_rows,
                    &indices,
                    &ord_f64,
                    num_bins,
                    &mut out_h,
                    &mut out_c,
                    KernelBackend::Auto,
                )
                .unwrap();
                assert_hist_zero_ulp(
                    &out_h,
                    &out_c,
                    &ref_h,
                    &ref_c,
                    &format!("u4_idx_f64 nb={num_bins} scale={scale:e} len={len}"),
                );

                let ord_f32: Vec<GradHess> =
                    indices.iter().map(|&r| grads_f32_all[r as usize]).collect();
                let ord_f32_w: Vec<GradHessF64> =
                    ord_f32.iter().copied().map(GradHessF64::from).collect();
                let (ref_h32, ref_c32) =
                    oracle_u4_indexed_f64(&packed, num_rows, &indices, &ord_f32_w, num_bins)
                        .unwrap();
                build_histogram_dense_u4_indexed(
                    &packed,
                    num_rows,
                    &indices,
                    &ord_f32,
                    num_bins,
                    &mut out_h_f32_s,
                    &mut out_c_f32_s,
                    KernelBackend::Scalar,
                )
                .unwrap();
                build_histogram_dense_u4_indexed(
                    &packed,
                    num_rows,
                    &indices,
                    &ord_f32,
                    num_bins,
                    &mut out_h_f32_a,
                    &mut out_c_f32_a,
                    KernelBackend::Auto,
                )
                .unwrap();
                assert_hist_zero_ulp(
                    &out_h_f32_s,
                    &out_c_f32_s,
                    &ref_h32,
                    &ref_c32,
                    "u4_idx_f32_s",
                );
                assert_hist_zero_ulp(
                    &out_h_f32_a,
                    &out_c_f32_a,
                    &ref_h32,
                    &ref_c32,
                    "u4_idx_f32_a",
                );
            }
        }
    }
}

#[test]
fn dense_u4_f64_non_finite_signed_zero_and_earliest_error_precedence() {
    let num_rows = 80usize;
    let num_bins = 11u16;
    let raw_bins: Vec<u8> = (0..num_rows).map(|r| (r % 11) as u8).collect();
    let packed = pack_nibbles(&raw_bins);

    // 1. Adversarial non-finite (`NaN`, `±inf`) & signed zero (`±0.0`) values match oracle.
    let special_vals = [
        0.0_f64,
        -0.0_f64,
        5e-324_f64,
        f64::INFINITY,
        f64::NEG_INFINITY,
        f64::NAN,
        1.0,
        -1.0,
    ];
    let grads: Vec<GradHessF64> = (0..num_rows)
        .map(|i| {
            GradHessF64::new(
                special_vals[i % special_vals.len()],
                special_vals[(i * 3 + 1) % special_vals.len()],
            )
        })
        .collect();
    let nb = usize::from(num_bins);
    let mut out_h = vec![HistBin::zero(); nb];
    let mut out_c = vec![0u32; nb];
    let (ref_h, ref_c) = oracle_u4_contiguous_f64(&packed, 1, 77, &grads[1..77], num_bins).unwrap();
    build_histogram_dense_u4_contiguous_f64(
        &packed,
        num_rows,
        1..77,
        &grads[1..77],
        num_bins,
        &mut out_h,
        &mut out_c,
        KernelBackend::Auto,
    )
    .unwrap();
    assert_hist_zero_ulp(&out_h, &out_c, &ref_h, &ref_c, "special_floats_odd_start");

    // 2. Earliest invalid-bin position across even/odd start, 8-row SWAR, 4-row quad, tail, and <64 small path.
    let finite_grads = vec![GradHessF64::new(1.0, 0.5); num_rows];
    for &(start, len) in &[
        (0usize, 75usize),
        (1usize, 75usize),
        (0usize, 19usize),
        (1usize, 19usize),
    ] {
        for bad_pos in [0usize, 1, 2, 3, 4, 7, 8, 15, len / 2, len - 2, len - 1] {
            if bad_pos >= len {
                continue;
            }
            let mut bad_bins = raw_bins.clone();
            bad_bins[start + bad_pos] = 14; // >= num_bins (11)
            if bad_pos + 1 < len {
                bad_bins[start + bad_pos + 1] = 15; // later invalid bin must NOT win
            }
            let bad_packed = pack_nibbles(&bad_bins);
            let err = build_histogram_dense_u4_contiguous_f64(
                &bad_packed,
                num_rows,
                start..start + len,
                &finite_grads[..len],
                num_bins,
                &mut out_h,
                &mut out_c,
                KernelBackend::Auto,
            )
            .unwrap_err();
            let msg = err.to_string();
            assert!(
                matches!(err, ArborError::InvalidData { .. })
                    && msg.contains(&format!("position {bad_pos}")),
                "expected earliest invalid bin at position {bad_pos} for {start}..{}, got: {msg}",
                start + len
            );
        }
    }

    // 3. Indexed precedence: earlier invalid bin at k=0 MUST beat later OOB row at k=2,
    //    and earlier OOB row at k=1 MUST beat later invalid bin at k=3.
    let mut mixed_bins = raw_bins;
    mixed_bins[5] = 13; // invalid for num_bins = 11
    let mixed_packed = pack_nibbles(&mixed_bins);
    for &len in &[12usize, 68usize] {
        let mut indices = vec![0u32; len];
        indices[4] = 5; // invalid bin at pos 4
        indices[6] = 999; // OOB row at pos 6
        let err_a = build_histogram_dense_u4_indexed_f64(
            &mixed_packed,
            num_rows,
            &indices,
            &finite_grads[..len],
            num_bins,
            &mut out_h,
            &mut out_c,
            KernelBackend::Auto,
        )
        .unwrap_err();
        assert!(
            err_a.to_string().contains("position 4"),
            "invalid bin at pos 4 must precede OOB at pos 6 (len={len}), got: {err_a}"
        );

        let mut indices_b = vec![0u32; len];
        indices_b[5] = 888; // OOB row at pos 5
        indices_b[7] = 5; // invalid bin at pos 7
        let err_b = build_histogram_dense_u4_indexed_f64(
            &mixed_packed,
            num_rows,
            &indices_b,
            &finite_grads[..len],
            num_bins,
            &mut out_h,
            &mut out_c,
            KernelBackend::Auto,
        )
        .unwrap_err();
        assert!(
            err_b.to_string().contains("sample index 888"),
            "OOB at pos 5 must precede invalid bin at pos 7 (len={len}), got: {err_b}"
        );
    }
}

#[test]
fn det_block_u4_u8_u16_four_way_unroll_matches_naive_one_buffer_zero_ulp() {
    let n = 77usize;
    let mut seed = 0xDE7B_10C4_u64;
    let grads_f64: Vec<GradHessF64> = (0..n)
        .map(|i| {
            let u = ((next_u64(&mut seed) >> 11) as f64) * (1.0 / ((1u64 << 53) as f64)) - 0.5;
            let g = if i.is_multiple_of(5) {
                1_099_511_627_776.0 + u
            } else {
                u * 7.0
            };
            GradHessF64::new(g, 0.5 + u.abs())
        })
        .collect();
    let grads_f32: Vec<GradHess> = grads_f64.iter().map(|g| g.to_f32_lossy()).collect();

    let raw_u4: Vec<u8> = (0..n).map(|i| ((i * 7 + 3) % 13) as u8).collect();
    let raw_u8: Vec<u8> = (0..n).map(|i| ((i * 19 + 5) % 31) as u8).collect();
    let raw_u16: Vec<u16> = (0..n).map(|i| ((i * 29 + 11) % 300) as u16).collect();

    let mut av_u4 = AlignedVec::<u8, 64>::try_with_capacity(n.div_ceil(2)).unwrap();
    for b in pack_nibbles(&raw_u4) {
        av_u4.try_push(b).unwrap();
    }
    let mut av_u8 = AlignedVec::<u8, 64>::try_with_capacity(n).unwrap();
    for &b in &raw_u8 {
        av_u8.try_push(b).unwrap();
    }
    let mut av_u16 = AlignedVec::<u16, 64>::try_with_capacity(n).unwrap();
    for &b in &raw_u16 {
        av_u16.try_push(b).unwrap();
    }

    let col_u4 = FeatureColumn::try_new_dense_u4(n, av_u4, 13).unwrap();
    let col_u8 = FeatureColumn::try_new_dense_u8(av_u8, 31).unwrap();
    let col_u16 = FeatureColumn::try_new_dense_u16(av_u16, 300).unwrap();

    let make_meta = |nb: u16| FeatureColumnMeta {
        kind: FeatureKind::Numerical,
        num_bins: nb,
        default_bin: 0,
        most_freq_bin: 0,
        missing_bin: None,
        has_missing: false,
        is_trivial: false,
        sparse_rate: 0.0,
    };

    let cases: [(&FeatureColumn, FeatureColumnMeta, Vec<usize>); 3] = [
        (
            &col_u4,
            make_meta(13),
            raw_u4.iter().map(|&b| usize::from(b)).collect(),
        ),
        (
            &col_u8,
            make_meta(31),
            raw_u8.iter().map(|&b| usize::from(b)).collect(),
        ),
        (
            &col_u16,
            make_meta(300),
            raw_u16.iter().map(|&b| usize::from(b)).collect(),
        ),
    ];

    for (col, meta, bins_usize) in &cases {
        let nb = usize::from(meta.num_bins);
        for &(start, end) in &[(0usize, n), (1usize, n - 2), (2usize, 19), (3usize, 4)] {
            let mut ref_h64 = vec![HistBin::zero(); nb];
            let mut ref_h32 = vec![HistBin::zero(); nb];
            let mut ref_c = vec![0u32; nb];
            for r in start..end {
                let idx = bins_usize[r];
                ref_h64[idx].sum_grad += grads_f64[r].grad;
                ref_h64[idx].sum_hess += grads_f64[r].hess;
                ref_h32[idx].sum_grad += f64::from(grads_f32[r].grad);
                ref_h32[idx].sum_hess += f64::from(grads_f32[r].hess);
                ref_c[idx] += 1;
            }

            let mut out_h = vec![HistBin::zero(); nb];
            let mut out_c = vec![0u32; nb];
            build_column_histogram_det_block_contiguous_f64(
                col,
                meta,
                start..end,
                &grads_f64[start..end],
                HistBin::zero(),
                &mut out_h,
                &mut out_c,
            )
            .unwrap();
            assert_hist_zero_ulp(&out_h, &out_c, &ref_h64, &ref_c, "det_block_contig_f64");

            build_column_histogram_det_block_contiguous(
                col,
                meta,
                start..end,
                &grads_f32[start..end],
                HistBin::zero(),
                &mut out_h,
                &mut out_c,
            )
            .unwrap();
            assert_hist_zero_ulp(&out_h, &out_c, &ref_h32, &ref_c, "det_block_contig_f32");
        }

        let indices: Vec<u32> = (0..53).map(|i| ((i * 23 + 7) % n) as u32).collect();
        let ord_64: Vec<GradHessF64> = indices.iter().map(|&r| grads_f64[r as usize]).collect();
        let ord_32: Vec<GradHess> = indices.iter().map(|&r| grads_f32[r as usize]).collect();
        let mut ref_h64 = vec![HistBin::zero(); nb];
        let mut ref_h32 = vec![HistBin::zero(); nb];
        let mut ref_c = vec![0u32; nb];
        for (pos, &rid) in indices.iter().enumerate() {
            let idx = bins_usize[rid as usize];
            ref_h64[idx].sum_grad += ord_64[pos].grad;
            ref_h64[idx].sum_hess += ord_64[pos].hess;
            ref_h32[idx].sum_grad += f64::from(ord_32[pos].grad);
            ref_h32[idx].sum_hess += f64::from(ord_32[pos].hess);
            ref_c[idx] += 1;
        }
        let mut out_h = vec![HistBin::zero(); nb];
        let mut out_c = vec![0u32; nb];
        build_column_histogram_det_block_indexed_f64(
            col,
            meta,
            &indices,
            &ord_64,
            None,
            HistBin::zero(),
            &mut out_h,
            &mut out_c,
        )
        .unwrap();
        assert_hist_zero_ulp(&out_h, &out_c, &ref_h64, &ref_c, "det_block_idx_f64");

        build_column_histogram_det_block_indexed(
            col,
            meta,
            &indices,
            &ord_32,
            None,
            HistBin::zero(),
            &mut out_h,
            &mut out_c,
        )
        .unwrap();
        assert_hist_zero_ulp(&out_h, &out_c, &ref_h32, &ref_c, "det_block_idx_f32");
    }
}
