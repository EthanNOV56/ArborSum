//! Safe branchless scalar reference kernels for dense and sparse sample partitioning.

#![deny(unsafe_code)]

use crate::error::Result;
use crate::partition::{PartitionEvalError, ScatterCursor, SplitDecision, oob_index_error};

/// Number of sample rows per 64-byte decision bitmap block (`8 * 64 = 512`).
pub(crate) const DECISION_BLOCK_ROWS: usize = 512;

/// Validates that every index in `indices` is strictly less than `num_rows`, returning
/// `Ok(is_non_decreasing)` or a zero-allocation [`PartitionEvalError::OobIndex`].
#[inline]
pub(crate) fn scan_indices_bounds_and_sorted_eval(
    indices: &[u32],
    num_rows: usize,
) -> core::result::Result<bool, PartitionEvalError> {
    let Some(&first) = indices.first() else {
        return Ok(true);
    };
    let limit = num_rows as u32;
    if first >= limit {
        return Err(PartitionEvalError::OobIndex(first));
    }

    let mut prev = first;
    let mut non_decreasing = true;
    let mut max_rid = first;
    for &rid in &indices[1..] {
        non_decreasing &= rid >= prev;
        if rid > max_rid {
            max_rid = rid;
        }
        prev = rid;
    }

    if max_rid >= limit {
        for &rid in indices {
            if rid >= limit {
                return Err(PartitionEvalError::OobIndex(rid));
            }
        }
    }

    Ok(non_decreasing)
}

/// Validates that every index in `indices` is strictly less than `num_rows`, and returns
/// `true` iff `indices` is monotonically non-decreasing (`indices[i] <= indices[i + 1]`).
#[inline]
pub(crate) fn scan_indices_bounds_and_sorted(indices: &[u32], num_rows: usize) -> Result<bool> {
    scan_indices_bounds_and_sorted_eval(indices, num_rows).map_err(|e| e.into_arbor_error(num_rows))
}

/// Safe branchless scalar single-pass in-place-left / scratch-right partition for `DenseU8`.
///
/// Writes left-child indices in exact relative order into `active[0..n_left]` and right-child
/// indices in exact relative order into `right_scratch[0..n_right]`, returning `(n_left, n_right)`.
/// Caller guarantees `right_scratch.len() >= active.len()`.
#[inline]
pub(crate) fn partition_dense_u8_inplace_left_scalar(
    active: &mut [u32],
    right_scratch: &mut [u32],
    bins: &[u8],
    decision: SplitDecision<'_>,
) -> Result<(usize, usize)> {
    let lut = decision.build_u8_lut();
    let cnt = active.len();
    let num_rows = bins.len();
    let mut n_left = 0usize;
    let mut n_right = 0usize;

    for i in 0..cnt {
        let rid = active[i];
        let Some(&b) = bins.get(rid as usize) else {
            return Err(oob_index_error(rid, num_rows));
        };
        let go_left = ((lut[(b >> 6) as usize] >> (b & 63)) & 1) as usize;
        // `n_left <= i < cnt` and `n_right = i - n_left < cnt <= right_scratch.len()`,
        // so neither write aliases unread `active[i + 1..]` nor exceeds slice bounds.
        active[n_left] = rid;
        right_scratch[n_right] = rid;
        n_left += go_left;
        n_right += 1 - go_left;
    }

    Ok((n_left, n_right))
}

/// Safe branchless scalar single-pass in-place-left / scratch-right partition for `BundledDenseU8`
/// (pre-folded 256-bit LUT with `bin < limit_bins` validation).
#[inline]
pub(crate) fn partition_dense_u8_lut_inplace_left_scalar(
    active: &mut [u32],
    right_scratch: &mut [u32],
    bins: &[u8],
    lut: &[u64; 4],
    limit_bins: u16,
) -> Result<(usize, usize)> {
    let cnt = active.len();
    let num_rows = bins.len();
    let mut n_left = 0usize;
    let mut n_right = 0usize;

    for i in 0..cnt {
        let rid = active[i];
        let Some(&b) = bins.get(rid as usize) else {
            return Err(oob_index_error(rid, num_rows));
        };
        if u16::from(b) >= limit_bins {
            return Err(PartitionEvalError::InvalidBin {
                bin: u16::from(b),
                limit: limit_bins,
            }
            .into_arbor_error(num_rows));
        }
        let go_left = ((lut[(b >> 6) as usize] >> (b & 63)) & 1) as usize;
        active[n_left] = rid;
        right_scratch[n_right] = rid;
        n_left += go_left;
        n_right += 1 - go_left;
    }

    Ok((n_left, n_right))
}

/// Evaluates a `DenseU8` decision bitmap for a block of `<= 512` sample indices using the
/// safe branchless scalar oracle.
///
/// Returns `(words, left_count)` where bit `k` of `words[k / 64]` is `1` iff `indices[k]`
/// goes left. Trailing bits beyond `indices.len()` are guaranteed `0`.
#[inline]
pub(crate) fn eval_dense_u8_block_scalar(
    indices: &[u32],
    bins: &[u8],
    lut: &[u64; 4],
) -> core::result::Result<([u64; 8], u16), PartitionEvalError> {
    let mut words = [0u64; 8];
    let mut left_count = 0u32;

    for (w_idx, chunk) in indices.chunks(64).enumerate() {
        let mut word = 0u64;
        for (bit_idx, &rid) in chunk.iter().enumerate() {
            let Some(&b) = bins.get(rid as usize) else {
                return Err(PartitionEvalError::OobIndex(rid));
            };
            let go_left = (lut[(b >> 6) as usize] >> (b & 63)) & 1;
            word |= go_left << bit_idx;
        }
        words[w_idx] = word;
        left_count += word.count_ones();
    }

    Ok((words, left_count as u16))
}

/// Evaluates a `BundledDenseU8` decision bitmap for a block of `<= 512` sample indices with
/// explicit `bin < limit_bins` validation.
#[inline]
pub(crate) fn eval_dense_u8_lut_block_scalar(
    indices: &[u32],
    bins: &[u8],
    lut: &[u64; 4],
    limit_bins: u16,
) -> core::result::Result<([u64; 8], u16), PartitionEvalError> {
    let mut words = [0u64; 8];
    let mut left_count = 0u32;

    for (w_idx, chunk) in indices.chunks(64).enumerate() {
        let mut word = 0u64;
        for (bit_idx, &rid) in chunk.iter().enumerate() {
            let Some(&b) = bins.get(rid as usize) else {
                return Err(PartitionEvalError::OobIndex(rid));
            };
            if u16::from(b) >= limit_bins {
                return Err(PartitionEvalError::InvalidBin {
                    bin: u16::from(b),
                    limit: limit_bins,
                });
            }
            let go_left = (lut[(b >> 6) as usize] >> (b & 63)) & 1;
            word |= go_left << bit_idx;
        }
        words[w_idx] = word;
        left_count += word.count_ones();
    }

    Ok((words, left_count as u16))
}

#[inline]
pub(crate) fn build_u4_bitmask(num_bins: u16, decision: SplitDecision<'_>) -> u16 {
    let mut mask = 0u16;
    let mut b = 0u16;
    while b < num_bins {
        if decision.eval_bin(b) {
            mask |= 1u16 << b;
        }
        b += 1;
    }
    mask
}

/// Safe branchless scalar single-pass in-place-left / scratch-right partition for `DenseU4`.
#[inline]
pub(crate) fn partition_dense_u4_inplace_left_scalar(
    active: &mut [u32],
    right_scratch: &mut [u32],
    num_rows: usize,
    packed_bins: &[u8],
    num_bins: u16,
    decision: SplitDecision<'_>,
) -> Result<(usize, usize)> {
    let lut16 = build_u4_bitmask(num_bins, decision);
    let cnt = active.len();
    let mut n_left = 0usize;
    let mut n_right = 0usize;

    for i in 0..cnt {
        let rid = active[i];
        let r = rid as usize;
        if r >= num_rows {
            return Err(oob_index_error(rid, num_rows));
        }
        let b = (packed_bins[r >> 1] >> ((r & 1) << 2)) & 0x0F;
        if u16::from(b) >= num_bins {
            return Err(PartitionEvalError::InvalidBin {
                bin: u16::from(b),
                limit: num_bins,
            }
            .into_arbor_error(num_rows));
        }
        let go_left = usize::from((lut16 >> b) & 1);
        active[n_left] = rid;
        right_scratch[n_right] = rid;
        n_left += go_left;
        n_right += 1 - go_left;
    }

    Ok((n_left, n_right))
}

/// Evaluates a `DenseU4` decision bitmap for a block of `<= 512` sample indices.
#[inline]
pub(crate) fn eval_dense_u4_block_scalar(
    indices: &[u32],
    num_rows: usize,
    packed_bins: &[u8],
    num_bins: u16,
    decision: SplitDecision<'_>,
) -> core::result::Result<([u64; 8], u16), PartitionEvalError> {
    let lut16 = build_u4_bitmask(num_bins, decision);
    let mut words = [0u64; 8];
    let mut left_count = 0u32;

    for (w_idx, chunk) in indices.chunks(64).enumerate() {
        let mut word = 0u64;
        for (bit_idx, &rid) in chunk.iter().enumerate() {
            let r = rid as usize;
            if r >= num_rows {
                return Err(PartitionEvalError::OobIndex(rid));
            }
            let b = (packed_bins[r >> 1] >> ((r & 1) << 2)) & 0x0F;
            if u16::from(b) >= num_bins {
                return Err(PartitionEvalError::InvalidBin {
                    bin: u16::from(b),
                    limit: num_bins,
                });
            }
            let go_left = u64::from((lut16 >> b) & 1);
            word |= go_left << bit_idx;
        }
        words[w_idx] = word;
        left_count += word.count_ones();
    }

    Ok((words, left_count as u16))
}

/// Safe branchless scalar single-pass in-place-left / scratch-right partition for `DenseU16`
/// and `BundledDenseU16`.
#[inline]
pub(crate) fn partition_dense_u16_inplace_left_scalar<F>(
    active: &mut [u32],
    right_scratch: &mut [u32],
    bins: &[u16],
    limit_bins: u16,
    eval_bin: F,
) -> Result<(usize, usize)>
where
    F: Fn(u16) -> bool,
{
    let cnt = active.len();
    let num_rows = bins.len();
    let mut n_left = 0usize;
    let mut n_right = 0usize;

    for i in 0..cnt {
        let rid = active[i];
        let Some(&b) = bins.get(rid as usize) else {
            return Err(oob_index_error(rid, num_rows));
        };
        if b >= limit_bins {
            return Err(PartitionEvalError::InvalidBin {
                bin: b,
                limit: limit_bins,
            }
            .into_arbor_error(num_rows));
        }
        let go_left = usize::from(eval_bin(b));
        active[n_left] = rid;
        right_scratch[n_right] = rid;
        n_left += go_left;
        n_right += 1 - go_left;
    }

    Ok((n_left, n_right))
}

/// Evaluates a `DenseU16` or `BundledDenseU16` decision bitmap for a block of `<= 512` rows.
#[inline]
pub(crate) fn eval_dense_u16_block_scalar<F>(
    indices: &[u32],
    bins: &[u16],
    limit_bins: u16,
    eval_bin: F,
) -> core::result::Result<([u64; 8], u16), PartitionEvalError>
where
    F: Fn(u16) -> bool,
{
    let mut words = [0u64; 8];
    let mut left_count = 0u32;

    for (w_idx, chunk) in indices.chunks(64).enumerate() {
        let mut word = 0u64;
        for (bit_idx, &rid) in chunk.iter().enumerate() {
            let Some(&b) = bins.get(rid as usize) else {
                return Err(PartitionEvalError::OobIndex(rid));
            };
            if b >= limit_bins {
                return Err(PartitionEvalError::InvalidBin {
                    bin: b,
                    limit: limit_bins,
                });
            }
            word |= u64::from(eval_bin(b)) << bit_idx;
        }
        words[w_idx] = word;
        left_count += word.count_ones();
    }

    Ok((words, left_count as u16))
}

/// Compresses `indices` (length `<= 512`) into `dst` according to `words` using the safe
/// branchless scalar oracle.
///
/// Handles exact-sized `dst.left_out` and `dst.right_out` slices safely without out-of-bounds
/// speculative tail overwrites.
#[inline]
pub(crate) fn compress_block_from_bitmap_scalar(
    indices: &[u32],
    words: &[u64; 8],
    block_left: usize,
    dst: &mut ScatterCursor<'_>,
) {
    let k = indices.len();
    if k == 0 {
        return;
    }
    if block_left == k {
        dst.left_out[dst.n_left..dst.n_left + k].copy_from_slice(indices);
        dst.n_left += k;
        return;
    }
    if block_left == 0 {
        dst.right_out[dst.n_right..dst.n_right + k].copy_from_slice(indices);
        dst.n_right += k;
        return;
    }

    let mut l = dst.n_left;
    let mut r = dst.n_right;
    let left_cap = dst.left_out.len();
    let right_cap = dst.right_out.len();

    for (w_idx, chunk) in indices.chunks(64).enumerate() {
        let word = words[w_idx];
        let chunk_len = chunk.len();
        if word == 0 {
            dst.right_out[r..r + chunk_len].copy_from_slice(chunk);
            r += chunk_len;
            continue;
        }
        if chunk_len == 64 && word == u64::MAX {
            dst.left_out[l..l + 64].copy_from_slice(chunk);
            l += 64;
            continue;
        }

        let mut bits = word;
        let mut idx = 0usize;
        // Branchless overwrite while both output slices have at least 1 spare slot.
        while idx < chunk_len && l < left_cap && r < right_cap {
            let rid = chunk[idx];
            let go_left = (bits & 1) as usize;
            dst.left_out[l] = rid;
            dst.right_out[r] = rid;
            l += go_left;
            r += 1 - go_left;
            bits >>= 1;
            idx += 1;
        }
        // Exact tail once either side has filled its pre-computed exact quota.
        while idx < chunk_len {
            let rid = chunk[idx];
            if (bits & 1) != 0 {
                dst.left_out[l] = rid;
                l += 1;
            } else {
                dst.right_out[r] = rid;
                r += 1;
            }
            bits >>= 1;
            idx += 1;
        }
    }

    dst.n_left = l;
    dst.n_right = r;
}

/// Fills a 512-bit decision block bitmap with `len` ones (`all_left == true`) or zeros.
#[inline]
fn uniform_block_bitmap(len: usize, all_left: bool) -> ([u64; 8], u16) {
    if !all_left || len == 0 {
        return ([0u64; 8], 0);
    }
    let mut words = [0u64; 8];
    let full = len / 64;
    let mut w = 0usize;
    while w < full {
        words[w] = u64::MAX;
        w += 1;
    }
    let rem = len % 64;
    if rem != 0 && w < 8 {
        words[w] = (1u64 << rem) - 1;
    }
    (words, len as u16)
}

/// Sets bit `pos` (`0..512`) inside an 8-word decision bitmap when `go_left` is `true`.
#[inline]
fn set_bitmap_bit(words: &mut [u64; 8], pos: usize, go_left: bool) {
    let mask = u64::from(go_left) << (pos & 63);
    words[pos >> 6] |= mask;
}

/// Sets a contiguous range `[start..end)` of bits inside an 8-word decision bitmap to `1`.
#[inline]
fn set_bitmap_range(words: &mut [u64; 8], start: usize, end: usize) {
    if start >= end {
        return;
    }
    let first_w = start >> 6;
    let last_w = (end - 1) >> 6;
    let start_bit = start & 63;
    let end_bit = ((end - 1) & 63) + 1;
    let end_mask = if end_bit == 64 {
        u64::MAX
    } else {
        (1u64 << end_bit) - 1
    };

    if first_w == last_w {
        words[first_w] |= end_mask & (!0u64 << start_bit);
    } else {
        words[first_w] |= !0u64 << start_bit;
        for word in &mut words[(first_w + 1)..last_w] {
            *word = u64::MAX;
        }
        words[last_w] |= end_mask;
    }
}

/// Generic safe sparse single-pass in-place-left / scratch-right partition for `u8` and `u16`
/// unbundled and EFB-bundled sparse columns.
///
/// Supports:
/// - `O(log nnz)` `lo == hi` zero-write fast path when sorted indices fall entirely in omitted gaps.
/// - Galloping run-copy (`m * 16 < k`) for ultra-sparse leaves.
/// - Branch-free outer-nonzero bulk run-copy (`m * 16 >= k`) for moderately sparse leaves.
/// - Exact `binary_search` fallback for unsorted/shuffled index slices (never silently misclassifies).
///
/// Returns `Ok((n_left, n_right, modified_in_place))`: when `modified_in_place == false`,
/// `active` already holds the exact partitioned order (all-left or all-right) and the caller
/// needs zero copy-back from `right_scratch`.
#[inline]
#[allow(clippy::too_many_arguments)]
pub(crate) fn partition_sparse_inplace_left_scalar<B, F>(
    active: &mut [u32],
    right_scratch: &mut [u32],
    num_rows: usize,
    row_indices: &[u32],
    bins: &[B],
    mfb_goes_left: bool,
    eval_stored: F,
) -> Result<(usize, usize, bool)>
where
    B: Copy,
    F: Fn(u32, B) -> core::result::Result<bool, PartitionEvalError>,
{
    let k = active.len();
    if k == 0 {
        return Ok((0, 0, false));
    }

    let is_sorted = scan_indices_bounds_and_sorted(active, num_rows)?;

    if row_indices.is_empty() {
        return if mfb_goes_left {
            Ok((k, 0, false))
        } else {
            Ok((0, k, false))
        };
    }

    if is_sorted {
        let first_rid = active[0];
        let last_rid = active[k - 1];
        let lo = row_indices.partition_point(|&r| r < first_rid);
        let hi = lo + row_indices[lo..].partition_point(|&r| r <= last_rid);

        // Omitted-block zero-touch bypass: every row in this leaf has omitted `most_freq_bin`.
        if lo == hi {
            return if mfb_goes_left {
                Ok((k, 0, false))
            } else {
                Ok((0, k, false))
            };
        }

        let m = hi - lo;
        let mut n_left = 0usize;
        let mut n_right = 0usize;

        if m.saturating_mul(16) < k {
            // Ultra-sparse galloping run-copy.
            let mut cursor = 0usize;
            for (&sp_row, &sp_bin) in row_indices[lo..hi].iter().zip(&bins[lo..hi]) {
                let hit = cursor + active[cursor..].partition_point(|&r| r < sp_row);
                let run_len = hit - cursor;
                if run_len > 0 {
                    if mfb_goes_left {
                        if n_left != cursor {
                            active.copy_within(cursor..hit, n_left);
                        }
                        n_left += run_len;
                    } else {
                        right_scratch[n_right..n_right + run_len]
                            .copy_from_slice(&active[cursor..hit]);
                        n_right += run_len;
                    }
                }
                cursor = hit;
                if cursor < k && active[cursor] == sp_row {
                    let go_left =
                        eval_stored(sp_row, sp_bin).map_err(|e| e.into_arbor_error(num_rows))?;
                    while cursor < k && active[cursor] == sp_row {
                        if go_left {
                            active[n_left] = sp_row;
                            n_left += 1;
                        } else {
                            right_scratch[n_right] = sp_row;
                            n_right += 1;
                        }
                        cursor += 1;
                    }
                }
            }
            // Trailing default run after final sparse entry in `[lo..hi)`.
            let tail_len = k - cursor;
            if tail_len > 0 {
                if mfb_goes_left {
                    if n_left != cursor {
                        active.copy_within(cursor..k, n_left);
                    }
                    n_left += tail_len;
                } else {
                    right_scratch[n_right..n_right + tail_len].copy_from_slice(&active[cursor..k]);
                    n_right += tail_len;
                }
            }
        } else {
            // Moderate-sparse outer-nonzero bulk run-copy (eliminates per-row branch misses).
            let mut i = 0usize;
            for (&sp_row, &sp_bin) in row_indices[lo..hi].iter().zip(&bins[lo..hi]) {
                let run_start = i;
                while i < k && active[i] < sp_row {
                    i += 1;
                }
                let run_len = i - run_start;
                if run_len > 0 {
                    if mfb_goes_left {
                        if n_left != run_start {
                            active.copy_within(run_start..i, n_left);
                        }
                        n_left += run_len;
                    } else {
                        right_scratch[n_right..n_right + run_len]
                            .copy_from_slice(&active[run_start..i]);
                        n_right += run_len;
                    }
                }
                if i < k && active[i] == sp_row {
                    let go_left =
                        eval_stored(sp_row, sp_bin).map_err(|e| e.into_arbor_error(num_rows))?;
                    while i < k && active[i] == sp_row {
                        if go_left {
                            active[n_left] = sp_row;
                            n_left += 1;
                        } else {
                            right_scratch[n_right] = sp_row;
                            n_right += 1;
                        }
                        i += 1;
                    }
                }
                if i >= k {
                    break;
                }
            }
            let tail_len = k - i;
            if tail_len > 0 {
                if mfb_goes_left {
                    if n_left != i {
                        active.copy_within(i..k, n_left);
                    }
                    n_left += tail_len;
                } else {
                    right_scratch[n_right..n_right + tail_len].copy_from_slice(&active[i..k]);
                    n_right += tail_len;
                }
            }
        }

        return Ok((n_left, n_right, true));
    }

    // Unsorted fallback: exact O(k log nnz) binary search per sample index.
    let mut n_left = 0usize;
    let mut n_right = 0usize;
    for i in 0..k {
        let rid = active[i];
        let go_left = match row_indices.binary_search(&rid) {
            Ok(pos) => eval_stored(rid, bins[pos]).map_err(|e| e.into_arbor_error(num_rows))?,
            Err(_) => mfb_goes_left,
        };
        let gl = usize::from(go_left);
        active[n_left] = rid;
        right_scratch[n_right] = rid;
        n_left += gl;
        n_right += 1 - gl;
    }
    Ok((n_left, n_right, true))
}

/// Evaluates a `<= 512`-row sparse decision bitmap block for parallel Pass 1.
///
/// Mirrors [`partition_sparse_inplace_left_scalar`] across sorted (`lo == hi`, galloping,
/// outer-nonzero bulk run-copy) and unsorted (`binary_search`) index slices with 100% parity.
#[inline]
#[allow(clippy::too_many_arguments)]
pub(crate) fn eval_sparse_block_scalar<B, F>(
    indices: &[u32],
    num_rows: usize,
    row_indices: &[u32],
    bins: &[B],
    mfb_goes_left: bool,
    eval_stored: F,
) -> core::result::Result<([u64; 8], u16), PartitionEvalError>
where
    B: Copy,
    F: Fn(u32, B) -> core::result::Result<bool, PartitionEvalError>,
{
    let k = indices.len();
    if k == 0 {
        return Ok(([0u64; 8], 0));
    }

    let is_sorted = scan_indices_bounds_and_sorted_eval(indices, num_rows)?;

    if row_indices.is_empty() {
        return Ok(uniform_block_bitmap(k, mfb_goes_left));
    }

    if is_sorted {
        let first_rid = indices[0];
        let last_rid = indices[k - 1];
        let lo = row_indices.partition_point(|&r| r < first_rid);
        let hi = lo + row_indices[lo..].partition_point(|&r| r <= last_rid);

        if lo == hi {
            return Ok(uniform_block_bitmap(k, mfb_goes_left));
        }

        let m = hi - lo;
        let mut words = [0u64; 8];
        let mut left_count = 0usize;

        if m.saturating_mul(16) < k {
            let mut cursor = 0usize;
            for (&sp_row, &sp_bin) in row_indices[lo..hi].iter().zip(&bins[lo..hi]) {
                let hit = cursor + indices[cursor..].partition_point(|&r| r < sp_row);
                if hit > cursor && mfb_goes_left {
                    set_bitmap_range(&mut words, cursor, hit);
                    left_count += hit - cursor;
                }
                cursor = hit;
                if cursor < k && indices[cursor] == sp_row {
                    let go_left = eval_stored(sp_row, sp_bin)?;
                    while cursor < k && indices[cursor] == sp_row {
                        if go_left {
                            set_bitmap_bit(&mut words, cursor, true);
                            left_count += 1;
                        }
                        cursor += 1;
                    }
                }
            }
            if cursor < k && mfb_goes_left {
                set_bitmap_range(&mut words, cursor, k);
                left_count += k - cursor;
            }
        } else {
            // Moderate-sparse outer-nonzero bulk range fill.
            let mut i = 0usize;
            for (&sp_row, &sp_bin) in row_indices[lo..hi].iter().zip(&bins[lo..hi]) {
                let run_start = i;
                while i < k && indices[i] < sp_row {
                    i += 1;
                }
                if i > run_start && mfb_goes_left {
                    set_bitmap_range(&mut words, run_start, i);
                    left_count += i - run_start;
                }
                if i < k && indices[i] == sp_row {
                    let go_left = eval_stored(sp_row, sp_bin)?;
                    while i < k && indices[i] == sp_row {
                        if go_left {
                            set_bitmap_bit(&mut words, i, true);
                            left_count += 1;
                        }
                        i += 1;
                    }
                }
                if i >= k {
                    break;
                }
            }
            if i < k && mfb_goes_left {
                set_bitmap_range(&mut words, i, k);
                left_count += k - i;
            }
        }

        return Ok((words, left_count as u16));
    }

    let mut words = [0u64; 8];
    let mut left_count = 0usize;
    for (pos, &rid) in indices.iter().enumerate() {
        let go_left = match row_indices.binary_search(&rid) {
            Ok(p) => eval_stored(rid, bins[p])?,
            Err(_) => mfb_goes_left,
        };
        if go_left {
            set_bitmap_bit(&mut words, pos, true);
            left_count += 1;
        }
    }
    Ok((words, left_count as u16))
}

/// Counts `(n_left, n_right)` for a pre-validated monotonically non-decreasing `rows` slice over a
/// sparse or bundled-sparse column (`eval_stored` returns `true` => LEFT, `false` => RIGHT).
#[inline]
pub(crate) fn count_sparse_sorted_scalar<B, F>(
    rows: &[u32],
    num_rows: usize,
    row_indices: &[u32],
    bins: &[B],
    mfb_goes_left: bool,
    eval_stored: F,
) -> Result<(usize, usize)>
where
    B: Copy,
    F: Fn(u32, B) -> core::result::Result<bool, PartitionEvalError>,
{
    let k = rows.len();
    if k == 0 {
        return Ok((0, 0));
    }
    if row_indices.is_empty() {
        return Ok(if mfb_goes_left { (k, 0) } else { (0, k) });
    }
    let lo = row_indices.partition_point(|&r| r < rows[0]);
    let hi = lo + row_indices[lo..].partition_point(|&r| r <= rows[k - 1]);
    if lo == hi {
        return Ok(if mfb_goes_left { (k, 0) } else { (0, k) });
    }

    let m = hi - lo;
    let mut n_left = 0usize;
    if m.saturating_mul(16) < k {
        let mut cursor = 0usize;
        for (&sp_row, &sp_bin) in row_indices[lo..hi].iter().zip(&bins[lo..hi]) {
            let hit = cursor + rows[cursor..].partition_point(|&r| r < sp_row);
            if mfb_goes_left {
                n_left += hit - cursor;
            }
            cursor = hit;
            if cursor < k && rows[cursor] == sp_row {
                let go_left =
                    eval_stored(sp_row, sp_bin).map_err(|e| e.into_arbor_error(num_rows))?;
                let mut dup = 0usize;
                while cursor < k && rows[cursor] == sp_row {
                    dup += 1;
                    cursor += 1;
                }
                if go_left {
                    n_left += dup;
                }
            }
            if cursor >= k {
                break;
            }
        }
        if mfb_goes_left {
            n_left += k - cursor;
        }
    } else {
        let mut i = 0usize;
        for (&sp_row, &sp_bin) in row_indices[lo..hi].iter().zip(&bins[lo..hi]) {
            let run_start = i;
            while i < k && rows[i] < sp_row {
                i += 1;
            }
            if mfb_goes_left {
                n_left += i - run_start;
            }
            if i < k && rows[i] == sp_row {
                let go_left =
                    eval_stored(sp_row, sp_bin).map_err(|e| e.into_arbor_error(num_rows))?;
                let mut dup = 0usize;
                while i < k && rows[i] == sp_row {
                    dup += 1;
                    i += 1;
                }
                if go_left {
                    n_left += dup;
                }
            }
            if i >= k {
                break;
            }
        }
        if mfb_goes_left {
            n_left += k - i;
        }
    }

    Ok((n_left, k - n_left))
}

/// Stably partitions a pre-validated monotonically non-decreasing `rows` slice over a sparse or
/// bundled-sparse column into `out_left` / `out_right`, verifying slice capacity before writing.
#[inline]
#[allow(clippy::too_many_arguments)]
pub(crate) fn partition_sparse_sorted_into_scalar<B, F>(
    context: &'static str,
    rows: &[u32],
    num_rows: usize,
    row_indices: &[u32],
    bins: &[B],
    mfb_goes_left: bool,
    eval_stored: F,
    out_left: &mut [u32],
    out_right: &mut [u32],
) -> Result<(usize, usize)>
where
    B: Copy,
    F: Fn(u32, B) -> core::result::Result<bool, PartitionEvalError>,
{
    let k = rows.len();
    if k == 0 {
        return Ok((0, 0));
    }

    let copy_all =
        |go_left: bool, out_l: &mut [u32], out_r: &mut [u32]| -> Result<(usize, usize)> {
            if go_left {
                if out_l.len() < k {
                    return Err(crate::error::ArborError::ShapeMismatch {
                        context,
                        expected: k,
                        actual: out_l.len(),
                    });
                }
                out_l[..k].copy_from_slice(rows);
                Ok((k, 0))
            } else {
                if out_r.len() < k {
                    return Err(crate::error::ArborError::ShapeMismatch {
                        context,
                        expected: k,
                        actual: out_r.len(),
                    });
                }
                out_r[..k].copy_from_slice(rows);
                Ok((0, k))
            }
        };

    if row_indices.is_empty() {
        return copy_all(mfb_goes_left, out_left, out_right);
    }
    let lo = row_indices.partition_point(|&r| r < rows[0]);
    let hi = lo + row_indices[lo..].partition_point(|&r| r <= rows[k - 1]);
    if lo == hi {
        return copy_all(mfb_goes_left, out_left, out_right);
    }

    let m = hi - lo;
    let mut n_left = 0usize;
    let mut n_right = 0usize;

    let emit_slice = |go_left: bool,
                      src: &[u32],
                      out_l: &mut [u32],
                      out_r: &mut [u32],
                      nl: &mut usize,
                      nr: &mut usize|
     -> Result<()> {
        let len = src.len();
        if len == 0 {
            return Ok(());
        }
        if go_left {
            let need = *nl + len;
            if need > out_l.len() {
                return Err(crate::error::ArborError::ShapeMismatch {
                    context,
                    expected: need,
                    actual: out_l.len(),
                });
            }
            out_l[*nl..need].copy_from_slice(src);
            *nl = need;
        } else {
            let need = *nr + len;
            if need > out_r.len() {
                return Err(crate::error::ArborError::ShapeMismatch {
                    context,
                    expected: need,
                    actual: out_r.len(),
                });
            }
            out_r[*nr..need].copy_from_slice(src);
            *nr = need;
        }
        Ok(())
    };

    if m.saturating_mul(16) < k {
        let mut cursor = 0usize;
        for (&sp_row, &sp_bin) in row_indices[lo..hi].iter().zip(&bins[lo..hi]) {
            let hit = cursor + rows[cursor..].partition_point(|&r| r < sp_row);
            emit_slice(
                mfb_goes_left,
                &rows[cursor..hit],
                out_left,
                out_right,
                &mut n_left,
                &mut n_right,
            )?;
            cursor = hit;
            if cursor < k && rows[cursor] == sp_row {
                let go_left =
                    eval_stored(sp_row, sp_bin).map_err(|e| e.into_arbor_error(num_rows))?;
                let dup_start = cursor;
                while cursor < k && rows[cursor] == sp_row {
                    cursor += 1;
                }
                emit_slice(
                    go_left,
                    &rows[dup_start..cursor],
                    out_left,
                    out_right,
                    &mut n_left,
                    &mut n_right,
                )?;
            }
            if cursor >= k {
                break;
            }
        }
        emit_slice(
            mfb_goes_left,
            &rows[cursor..k],
            out_left,
            out_right,
            &mut n_left,
            &mut n_right,
        )?;
    } else {
        let mut i = 0usize;
        for (&sp_row, &sp_bin) in row_indices[lo..hi].iter().zip(&bins[lo..hi]) {
            let run_start = i;
            while i < k && rows[i] < sp_row {
                i += 1;
            }
            emit_slice(
                mfb_goes_left,
                &rows[run_start..i],
                out_left,
                out_right,
                &mut n_left,
                &mut n_right,
            )?;
            if i < k && rows[i] == sp_row {
                let go_left =
                    eval_stored(sp_row, sp_bin).map_err(|e| e.into_arbor_error(num_rows))?;
                let dup_start = i;
                while i < k && rows[i] == sp_row {
                    i += 1;
                }
                emit_slice(
                    go_left,
                    &rows[dup_start..i],
                    out_left,
                    out_right,
                    &mut n_left,
                    &mut n_right,
                )?;
            }
            if i >= k {
                break;
            }
        }
        emit_slice(
            mfb_goes_left,
            &rows[i..k],
            out_left,
            out_right,
            &mut n_left,
            &mut n_right,
        )?;
    }

    Ok((n_left, n_right))
}
